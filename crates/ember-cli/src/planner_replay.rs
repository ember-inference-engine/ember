//! Offline replay of a production planner ledger (step 2).
//!
//! The live scheduler records every input it reads before a planner decision.
//! This tool reconstructs those inputs into the exact types the scheduler uses
//! and runs the shipping selector again. A decision is proved only when the
//! complete selected partition is identical (group kinds, shape indices, masks,
//! lengths and concentration surplus bits).
//!
//! The reader is strict: empty files, malformed rows, sequence gaps, missing
//! headers/ends, unclosed rounds, decisions without a choice, unknown kinds and
//! duplicate decision links all fail. Outcome records are never fed to a
//! selector; they are compared only after the replay has produced its own plan.

use crate::mtp_cohort::round::{GroupKind, WaveInput, WaveLane, WaveShape, MAX_DEPTHS};
use crate::planner_ledger::select::{MtpCandidate, MtpDecisionInput, MtpSelect};
use crate::planner_ledger::wave::{
    self, WaveChoiceRecord, WaveGroupRecord, WaveInputRecord, WaveRole,
};
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

mod attempts;
#[path = "planner_ledger/select_replay.rs"]
mod select_replay;

const SCHEMA: u64 = 1;

const KNOWN_KINDS: &[&str] = &[
    "header",
    "end",
    "round_begin",
    "round_finish",
    "wave_input",
    "wave_choice",
    "mtp_input",
    "mtp_candidate",
    "mtp_select",
    "stage",
    "launch",
    "outcome",
    "terminal",
    "fence",
    "retry",
    "demote",
    "cost_sample",
    "selected",
];

#[derive(Debug, Deserialize)]
struct Envelope {
    seq: u64,
    #[serde(default)]
    elapsed_ns: u64,
    kind: String,
    data: Value,
}

#[derive(Debug, Deserialize)]
struct HeaderData {
    schema: u64,
    rank: u32,
    world_size: u32,
    boot_id: String,
    binary_sha256: String,
    main: String,
    tree: String,
    package_content_id: String,
    catalogue: Vec<CatalogueGraph>,
    adaptive: bool,
    draft_tokens: usize,
    max_verification_tokens: usize,
    alpha_bits: u64,
    wide: bool,
    c4: bool,
    mask_limit: usize,
    crowded_pricing: bool,
    host_staged_engram: bool,
}

#[derive(Debug, Deserialize)]
struct CatalogueGraph {
    name: String,
    batch: usize,
    width: usize,
    packed: usize,
    drafts: usize,
    device_prefix: bool,
}

#[derive(Debug, Deserialize)]
struct OutcomeRecord {
    #[serde(default)]
    decision_id: Option<u64>,
    #[serde(default)]
    role: Option<String>,
    #[serde(default)]
    group: Option<u64>,
    #[serde(default)]
    selected_graph: Option<String>,
    #[serde(default)]
    executed_graph: Option<String>,
    #[serde(default)]
    kind: String,
    #[serde(default)]
    result: String,
    #[serde(default)]
    refusal: Option<String>,
    #[serde(default)]
    attempt: u64,
}

#[derive(Clone, Debug)]
struct ExpectedGroup {
    kind: String,
    selected: Option<String>,
}

/// A decision id encodes its source rank in the high 16 bits and a per-rank
/// sequence in the low 48. Rank 0's fixture ids (7) remain unchanged.
const SOURCE_SHIFT: u32 = 48;

fn source_rank(decision_id: u64) -> u32 {
    (decision_id >> SOURCE_SHIFT) as u32
}

struct DeferredOutcome {
    path: PathBuf,
    line: usize,
    outcome: OutcomeRecord,
}

struct DecisionInfo {
    serial_graph: Option<String>,
    groups: usize,
}

/// Selections are world-voted: a follower executes the leader's decision id,
/// not a decision priced from its own inputs. The map therefore spans the
/// directory's streams. Outcomes are deferred until every stream's choices are
/// known, so read order and pipeline staging cannot hide a linkage.
#[derive(Default)]
struct Shared {
    groups: BTreeMap<(u64, u8, u64), ExpectedGroup>,
    decisions: BTreeMap<(u64, u8), DecisionInfo>,
    outcomes: Vec<DeferredOutcome>,
    present: BTreeSet<u32>,
    all_ranks: bool,
    partial_links: usize,
}

impl Shared {
    fn new(all_ranks: bool) -> Self {
        Self {
            all_ranks,
            ..Self::default()
        }
    }

    fn register_decision(
        &mut self,
        stream_rank: u32,
        decision_id: u64,
        role: WaveRole,
        groups: usize,
        serial_graph: Option<String>,
    ) -> Result<()> {
        ensure!(
            source_rank(decision_id) == stream_rank,
            "decision {} originates on rank {}, not stream rank {}",
            decision_id,
            source_rank(decision_id),
            stream_rank
        );
        let key = (decision_id, role_key(role));
        ensure!(
            self.decisions
                .insert(
                    key,
                    DecisionInfo {
                        groups,
                        serial_graph
                    }
                )
                .is_none(),
            "duplicate decision {decision_id} {role:?} on rank {stream_rank}"
        );
        Ok(())
    }

    fn register(
        &mut self,
        stream_rank: u32,
        decision_id: u64,
        role: WaveRole,
        group: u64,
        kind: String,
        selected: Option<String>,
    ) -> Result<()> {
        let key = (decision_id, role_key(role), group);
        if let Some(previous) = self.groups.get(&key) {
            ensure!(
                previous.kind == kind && previous.selected == selected,
                "decision {} {:?} group {} recorded differently across streams: {:?}/{:?} vs {:?}/{:?}",
                decision_id,
                role,
                group,
                previous.kind,
                previous.selected,
                kind,
                selected
            );
            return Ok(());
        }
        let source = source_rank(decision_id);
        if source != stream_rank && !self.present.contains(&source) {
            ensure!(
                !self.all_ranks,
                "decision {} source rank {} is absent from this --all-ranks ledger",
                decision_id,
                source
            );
            self.partial_links += 1;
            return Ok(());
        }
        ensure!(
            source == stream_rank,
            "decision {} source rank {} was not registered before its mirror on rank {}",
            decision_id,
            source,
            stream_rank
        );
        self.groups.insert(key, ExpectedGroup { kind, selected });
        Ok(())
    }

    fn defer(&mut self, path: &Path, line: usize, outcome: OutcomeRecord) {
        self.outcomes.push(DeferredOutcome {
            path: path.to_owned(),
            line,
            outcome,
        });
    }

    fn finish(self) -> Result<usize> {
        let Shared {
            groups,
            decisions,
            outcomes,
            present,
            all_ranks,
            partial_links,
        } = self;
        let mut partial = partial_links;
        for deferred in outcomes {
            let outcome = deferred.outcome;
            let Some(decision_id) = outcome.decision_id else {
                continue;
            };
            let Some(role) = outcome.role.as_deref() else {
                bail!(
                    "{}:{}: outcome attempt {} names decision {} without its role",
                    deferred.path.display(),
                    deferred.line,
                    outcome.attempt,
                    decision_id
                );
            };
            let role = match role {
                "primary" => WaveRole::Primary,
                "shadow" => bail!(
                    "{}:{}: shadow decision {} was executed",
                    deferred.path.display(),
                    deferred.line,
                    decision_id
                ),
                other => bail!(
                    "{}:{}: unknown execution role {:?}",
                    deferred.path.display(),
                    deferred.line,
                    other
                ),
            };
            ensure!(
                outcome
                    .executed_graph
                    .as_deref()
                    .is_some_and(|graph| !graph.is_empty()),
                "{}:{}: outcome attempt {} names decision {} without an executed graph",
                deferred.path.display(),
                deferred.line,
                outcome.attempt,
                decision_id
            );
            let source = source_rank(decision_id);
            let decision = decisions.get(&(decision_id, role_key(role)));
            let Some(group) = outcome.group else {
                match decision {
                    Some(decision) if decision.groups == 0 => {
                        if let Some(graph) = &decision.serial_graph {
                            ensure!(
                                outcome.selected_graph.as_ref() == Some(graph),
                                "{}:{}: decision {} serial selected_graph {:?} differs from {}",
                                deferred.path.display(), deferred.line, decision_id,
                                outcome.selected_graph, graph
                            );
                        }
                    }
                    Some(decision) => bail!(
                        "{}:{}: decision {} {:?} has {} group(s), but its outcome omitted the group ordinal",
                        deferred.path.display(),
                        deferred.line,
                        decision_id,
                        role,
                        decision.groups
                    ),
                    None if !all_ranks && !present.contains(&source) && outcome.kind == "single" => {
                        partial += 1;
                    }
                    None => bail!(
                        "{}:{}: ungrouped outcome attempt {} names unknown decision {} {:?}",
                        deferred.path.display(),
                        deferred.line,
                        outcome.attempt,
                        decision_id,
                        role
                    ),
                }
                continue;
            };
            if decision.is_none() {
                if !all_ranks && !present.contains(&source) {
                    partial += 1;
                    continue;
                }
                bail!(
                    "{}:{}: outcome attempt {} names unknown decision {} {:?}",
                    deferred.path.display(),
                    deferred.line,
                    outcome.attempt,
                    decision_id,
                    role
                );
            }
            let key = (decision_id, role_key(role), group);
            let Some(expected) = groups.get(&key) else {
                bail!(
                    "{}:{}: outcome attempt {} names decision {} {:?} group {}, but no recorded selected group has that identity",
                    deferred.path.display(),
                    deferred.line,
                    outcome.attempt,
                    decision_id,
                    role,
                    group
                );
            };
            if let Some(selected) = expected.selected.as_deref() {
                ensure!(
                    outcome.selected_graph.as_deref() == Some(selected),
                    "{}:{}: decision {} {:?} group {} selected_graph {:?} does not match the ledger plan {:?}",
                    deferred.path.display(),
                    deferred.line,
                    decision_id,
                    role,
                    group,
                    outcome.selected_graph,
                    selected
                );
            } else {
                ensure!(
                    outcome.kind == "dense" || outcome.kind == "single",
                    "{}:{}: decision {} {:?} group {} expected dense, got {:?}",
                    deferred.path.display(),
                    deferred.line,
                    decision_id,
                    role,
                    group,
                    outcome.kind
                );
            }
            if matches!(outcome.result.as_str(), "refused" | "error") {
                ensure!(
                    outcome.refusal.is_some(),
                    "{}:{}: {} outcome has no refusal reason",
                    deferred.path.display(),
                    deferred.line,
                    outcome.result
                );
            }
        }
        Ok(partial)
    }
}

fn role_key(role: WaveRole) -> u8 {
    match role {
        WaveRole::Primary => 0,
        WaveRole::Shadow => 1,
    }
}

struct PendingWave {
    record: WaveInputRecord,
    line: usize,
}

struct PendingMtp {
    record: MtpDecisionInput,
    line: usize,
}

struct StreamState {
    path: PathBuf,
    header: Option<HeaderData>,
    seq_next: u64,
    saw_end: bool,
    open_round: bool,
    pending_wave: Option<PendingWave>,
    pending_mtp: Option<PendingMtp>,
    records: usize,
    decisions: usize,
    primary: usize,
    shadow: usize,
    outcomes: usize,
    retired: usize,
}

impl StreamState {
    fn new(path: PathBuf) -> Self {
        Self {
            path,
            header: None,
            seq_next: 0,
            saw_end: false,
            open_round: false,
            pending_wave: None,
            pending_mtp: None,
            records: 0,
            decisions: 0,
            primary: 0,
            shadow: 0,
            outcomes: 0,
            retired: 0,
        }
    }

    fn header(&self) -> &HeaderData {
        self.header.as_ref().expect("validated header")
    }

    fn push_wave_input(&mut self, record: WaveInputRecord, line: usize) -> Result<()> {
        ensure!(
            source_rank(record.decision_id) == self.header().rank,
            "{}:{}: wave_input decision {} originates on rank {}, not this rank {}",
            self.path.display(),
            line,
            record.decision_id,
            source_rank(record.decision_id),
            self.header().rank
        );
        ensure!(
            self.pending_wave.is_none(),
            "{}:{}: wave_input {} has no wave_choice",
            self.path.display(),
            line,
            record.decision_id
        );
        ensure!(
            self.pending_mtp.is_none(),
            "{}:{}: wave_input inside an unclosed mtp_input",
            self.path.display(),
            line
        );
        validate_wave_input(self.header(), &record).with_context(|| {
            format!(
                "{}:{}: wave_input {}",
                self.path.display(),
                line,
                record.decision_id
            )
        })?;
        self.pending_wave = Some(PendingWave { record, line });
        Ok(())
    }

    fn finish_wave_choice(
        &mut self,
        shared: &mut Shared,
        line: usize,
        choice: WaveChoiceRecord,
        replay: bool,
    ) -> Result<()> {
        let pending = self.pending_wave.take().with_context(|| {
            format!(
                "{}:{}: wave_choice without wave_input",
                self.path.display(),
                line
            )
        })?;
        ensure!(
            pending.record.decision_id == choice.decision_id && pending.record.role == choice.role,
            "{}:{}: wave_choice ({}, {:?}) does not close wave_input ({}, {:?}) from line {}",
            self.path.display(),
            line,
            choice.decision_id,
            choice.role,
            pending.record.decision_id,
            pending.record.role,
            pending.line
        );
        let route = wave::route(
            pending.record.routing.c4,
            pending.record.routing.wide,
            pending.record.routing.priced,
        );
        ensure!(
            pending.record.route == route,
            "{}:{}: decision {} {:?} recorded route {:?} but the gate facts route {:?}",
            self.path.display(),
            line,
            choice.decision_id,
            choice.role,
            pending.record.route,
            route
        );
        ensure!(
            choice.route == route,
            "{}:{}: decision {} {:?} choice route {:?} but the gate facts route {:?}",
            self.path.display(),
            line,
            choice.decision_id,
            choice.role,
            choice.route,
            route
        );
        ensure!(
            choice.site == pending.record.site,
            "{}:{}: decision {} {:?} site changed from {:?} to {:?}",
            self.path.display(),
            line,
            choice.decision_id,
            choice.role,
            pending.record.site,
            choice.site
        );
        let stream_rank = self.header().rank;
        let groups = replay_wave_decision(self.header(), &pending.record, &choice, replay)
            .with_context(|| {
                format!(
                    "{}:{}: decision {} {:?}",
                    self.path.display(),
                    line,
                    choice.decision_id,
                    choice.role
                )
            })?;
        for (index, group) in groups.iter().enumerate() {
            shared.register(
                stream_rank,
                choice.decision_id,
                choice.role,
                index as u64,
                group.kind.clone(),
                group.selected.clone(),
            )?;
        }
        shared.register_decision(
            stream_rank,
            choice.decision_id,
            choice.role,
            groups.len(),
            None,
        )?;
        self.decisions += 1;
        match choice.role {
            WaveRole::Primary => self.primary += 1,
            WaveRole::Shadow => self.shadow += 1,
        }
        Ok(())
    }

    fn push_mtp_input(&mut self, record: MtpDecisionInput, line: usize) -> Result<()> {
        ensure!(
            source_rank(record.decision_id) == self.header().rank,
            "{}:{}: mtp_input decision {} originates on rank {}, not this rank {}",
            self.path.display(),
            line,
            record.decision_id,
            source_rank(record.decision_id),
            self.header().rank
        );
        ensure!(
            self.pending_mtp.is_none(),
            "{}:{}: mtp_input {} has no mtp_select",
            self.path.display(),
            line,
            record.decision_id
        );
        ensure!(
            self.pending_wave.is_none(),
            "{}:{}: mtp_input inside an unclosed wave_input",
            self.path.display(),
            line
        );
        self.pending_mtp = Some(PendingMtp { record, line });
        Ok(())
    }

    fn finish_mtp_select(
        &mut self,
        shared: &mut Shared,
        line: usize,
        recorded: MtpSelect,
    ) -> Result<()> {
        let pending = self.pending_mtp.take().with_context(|| {
            format!(
                "{}:{}: mtp_select without mtp_input",
                self.path.display(),
                line
            )
        })?;
        ensure!(
            pending.record.decision_id == recorded.decision_id,
            "{}:{}: mtp_select {} does not close mtp_input {} from line {}",
            self.path.display(),
            line,
            recorded.decision_id,
            pending.record.decision_id,
            pending.line
        );
        ensure!(
            pending.record.site == recorded.site,
            "{}:{}: decision {} site changed from {:?} to {:?}",
            self.path.display(),
            line,
            recorded.decision_id,
            pending.record.site,
            recorded.site
        );
        let stream_rank = self.header().rank;
        validate_mtp_route(&pending.record).with_context(|| {
            format!(
                "{}:{}: decision {}",
                self.path.display(),
                line,
                recorded.decision_id
            )
        })?;
        let replayed = select_replay::replay_select(&pending.record).with_context(|| {
            format!(
                "{}:{}: decision {}",
                self.path.display(),
                line,
                recorded.decision_id
            )
        })?;
        ensure!(
            replayed == recorded,
            "{}:{}: decision {} {:?} replayed differently\n  ledger: {}\n  replay: {}",
            self.path.display(),
            line,
            recorded.decision_id,
            recorded.branch,
            serde_json::to_string(&recorded)?,
            serde_json::to_string(&replayed)?
        );
        let group_count = recorded.plan.as_ref().map_or(0, |plan| plan.groups.len());
        if let Some(plan) = &recorded.plan {
            for (index, group) in plan.groups.iter().enumerate() {
                shared.register(
                    stream_rank,
                    recorded.decision_id,
                    WaveRole::Primary,
                    index as u64,
                    group.kind.clone(),
                    group.graph.clone(),
                )?;
            }
        }
        shared.register_decision(
            stream_rank,
            recorded.decision_id,
            WaveRole::Primary,
            group_count,
            recorded.plan.and_then(|plan| plan.graph),
        )?;
        self.decisions += 1;
        self.primary += 1;
        Ok(())
    }

    fn note_outcome(&mut self, shared: &mut Shared, line: usize, outcome: OutcomeRecord) {
        self.outcomes += 1;
        shared.defer(&self.path, line, outcome);
    }

    fn finish(self, open_attempts: Vec<u64>) -> Result<StreamSummary> {
        ensure!(
            self.header.is_some(),
            "{}: empty ledger",
            self.path.display()
        );
        ensure!(
            self.saw_end,
            "{}: truncated ledger: no end record",
            self.path.display()
        );
        ensure!(
            self.pending_wave.is_none(),
            "{}: truncated decision: wave_input has no wave_choice",
            self.path.display()
        );
        ensure!(
            self.pending_mtp.is_none(),
            "{}: truncated decision: mtp_input has no mtp_select",
            self.path.display()
        );
        ensure!(
            !self.open_round,
            "{}: truncated round: round_begin has no round_finish",
            self.path.display()
        );
        let header = self.header();
        let rank = header.rank;
        let world_size = header.world_size;
        let boot_id = header.boot_id.clone();
        let binary_sha256 = header.binary_sha256.clone();
        let main = header.main.clone();
        let tree = header.tree.clone();
        let package_content_id = header.package_content_id.clone();
        Ok(StreamSummary {
            path: self.path,
            rank,
            world_size,
            boot_id,
            binary_sha256,
            main,
            tree,
            package_content_id,
            records: self.records,
            decisions: self.decisions,
            primary: self.primary,
            shadow: self.shadow,
            outcomes: self.outcomes,
            open_attempts,
            retired: self.retired,
        })
    }
}

#[derive(Debug, Serialize)]
pub(crate) struct StreamSummary {
    pub(crate) path: PathBuf,
    pub(crate) rank: u32,
    pub(crate) world_size: u32,
    pub(crate) boot_id: String,
    pub(crate) binary_sha256: String,
    pub(crate) main: String,
    pub(crate) tree: String,
    pub(crate) package_content_id: String,
    pub(crate) records: usize,
    pub(crate) decisions: usize,
    pub(crate) primary: usize,
    pub(crate) shadow: usize,
    pub(crate) outcomes: usize,
    pub(crate) open_attempts: Vec<u64>,
    /// Factual retirements. Omitted when zero so a capture that predates
    /// `terminal` rows keeps its original JSON byte for byte; a capture that
    /// records them enumerates the observed count.
    #[serde(skip_serializing_if = "is_zero")]
    pub(crate) retired: usize,
}

fn is_zero(value: &usize) -> bool {
    *value == 0
}

#[derive(Debug, Serialize)]
pub(crate) struct ReplayReport {
    pub(crate) classification: &'static str,
    pub(crate) partial_links: usize,
    pub(crate) streams: Vec<StreamSummary>,
    pub(crate) decisions: usize,
    pub(crate) primary: usize,
    pub(crate) shadow: usize,
    pub(crate) outcomes: usize,
}

pub(crate) fn run(
    ledger: &Path,
    rank: Option<u32>,
    all_ranks: bool,
    json_out: bool,
    allow_open_attempts: bool,
) -> Result<()> {
    let report = replay_with_outcome_policy(ledger, rank, all_ranks, allow_open_attempts)?;
    if json_out {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "planner replay: OK {}: {} decision(s) ({} primary, {} shadow), {} outcome record(s) in {} stream(s)",
            if all_ranks {
                "all ranks".to_string()
            } else {
                format!("rank {}", rank.unwrap_or(0))
            },
            report.decisions,
            report.primary,
            report.shadow,
            report.outcomes,
            report.streams.len()
        );
        println!(
            "  classification: {} (not a card, launch or throughput result)",
            report.classification
        );
        if report.partial_links > 0 {
            println!(
                "  partial: {} externally originated execution link(s) unverifiable",
                report.partial_links
            );
        }
        for stream in &report.streams {
            println!(
                "  rank {} (world {}): {} decision(s), {} record(s), {}",
                stream.rank,
                stream.world_size,
                stream.decisions,
                stream.records,
                stream.path.display()
            );
            if !stream.open_attempts.is_empty() {
                println!(
                    "    no terminal outcome for attempts {:?}",
                    stream.open_attempts
                );
            }
            if stream.retired > 0 {
                println!(
                    "    {} queued attempt(s) retired without a token outcome",
                    stream.retired
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn replay(ledger: &Path, rank: Option<u32>, all_ranks: bool) -> Result<ReplayReport> {
    replay_with_outcome_policy(ledger, rank, all_ranks, false)
}

fn replay_with_outcome_policy(
    ledger: &Path,
    rank: Option<u32>,
    all_ranks: bool,
    allow_open_attempts: bool,
) -> Result<ReplayReport> {
    let (files, expected) = discover(ledger)?;
    ensure!(!files.is_empty(), "{}: no ledger streams", ledger.display());
    let selected = rank.unwrap_or(0);
    let mut shared = Shared::new(all_ranks);
    for stream_rank in expected.iter().flatten() {
        shared.present.insert(*stream_rank);
    }
    let mut summaries = Vec::with_capacity(files.len());
    for (path, expected_rank) in files.iter().zip(expected.iter()) {
        let replay_stream =
            all_ranks || expected_rank.is_none() || *expected_rank == Some(selected);
        summaries.push(read_stream(
            path,
            replay_stream,
            *expected_rank,
            &mut shared,
            allow_open_attempts,
        )?);
    }
    let partial_links = shared.finish()?;
    ensure!(
        !all_ranks || partial_links == 0,
        "{}: --all-ranks cannot pass with {partial_links} externally unverifiable link(s)",
        ledger.display()
    );
    summaries.sort_by_key(|stream| stream.rank);
    let world_size = summaries[0].world_size;
    for stream in &summaries {
        ensure!(
            stream.world_size == world_size,
            "{}: world_size {} disagrees with rank {}'s {}",
            stream.path.display(),
            stream.world_size,
            summaries[0].rank,
            world_size
        );
        ensure!(
            stream.boot_id == summaries[0].boot_id
                && stream.binary_sha256 == summaries[0].binary_sha256
                && stream.main == summaries[0].main
                && stream.tree == summaries[0].tree
                && stream.package_content_id == summaries[0].package_content_id,
            "{}: boot/binary/tree/package identity differs from {}",
            stream.path.display(),
            summaries[0].path.display()
        );
    }
    for (position, stream) in summaries.iter().enumerate() {
        ensure!(
            summaries[..position]
                .iter()
                .all(|other| other.rank != stream.rank),
            "{}: duplicate rank {}",
            stream.path.display(),
            stream.rank
        );
    }
    if all_ranks || rank.is_none() {
        ensure!(
            summaries.len() == world_size as usize,
            "{}: {} rank stream(s) for world_size {}",
            ledger.display(),
            summaries.len(),
            world_size
        );
        for (position, stream) in summaries.iter().enumerate() {
            ensure!(
                stream.rank == position as u32,
                "{}: rank {} is out of order",
                stream.path.display(),
                stream.rank
            );
        }
    }
    if rank.is_none() && !all_ranks {
        ensure!(
            summaries.iter().any(|stream| stream.rank == 0),
            "{}: no rank-0 stream; pass --rank to replay another rank",
            ledger.display()
        );
    }
    let chosen: Vec<&StreamSummary> = if all_ranks {
        summaries.iter().collect()
    } else {
        vec![summaries
            .iter()
            .find(|stream| stream.rank == selected)
            .with_context(|| {
                format!(
                    "{}: no rank-{selected} stream (found ranks {:?})",
                    ledger.display(),
                    summaries
                        .iter()
                        .map(|stream| stream.rank)
                        .collect::<Vec<_>>()
                )
            })?]
    };
    let decisions: usize = chosen.iter().map(|stream| stream.decisions).sum();
    ensure!(
        decisions > 0 || (!all_ranks && partial_links > 0),
        "{}: empty ledger: no decisions",
        ledger.display()
    );
    Ok(ReplayReport {
        classification: if partial_links > 0 {
            "partial decision replay; externally originated execution links are unverifiable; not a card, launch or throughput result"
        } else if summaries
            .iter()
            .any(|stream| !stream.open_attempts.is_empty())
        {
            "decision replay only; incomplete execution evidence: launches without terminal outcomes"
        } else if summaries.iter().any(|stream| stream.retired > 0) {
            "decision replay only; factual retirements recorded; not a card, launch or throughput result"
        } else {
            "decision replay only; synthetic/selection and boot qualification are separate"
        },
        partial_links,
        decisions,
        primary: chosen.iter().map(|stream| stream.primary).sum(),
        shadow: chosen.iter().map(|stream| stream.shadow).sum(),
        outcomes: chosen.iter().map(|stream| stream.outcomes).sum(),
        streams: summaries,
    })
}

fn discover(ledger: &Path) -> Result<(Vec<PathBuf>, Vec<Option<u32>>)> {
    if ledger.is_file() {
        return Ok((vec![ledger.to_owned()], vec![None]));
    }
    ensure!(
        ledger.is_dir(),
        "{}: ledger path is neither a file nor a directory",
        ledger.display()
    );
    let mut streams: Vec<(u32, PathBuf)> = Vec::new();
    for entry in ledger
        .read_dir()
        .with_context(|| format!("reading ledger directory {}", ledger.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        let Some(rest) = name.strip_prefix("rank-") else {
            continue;
        };
        let Some(number) = rest.strip_suffix(".jsonl") else {
            continue;
        };
        let rank: u32 = number
            .parse()
            .with_context(|| format!("{}: rank suffix is not a u32", path.display()))?;
        streams.push((rank, path));
    }
    ensure!(
        !streams.is_empty(),
        "{}: no rank-*.jsonl streams",
        ledger.display()
    );
    streams.sort_by_key(|(rank, _)| *rank);
    for (position, (rank, path)) in streams.iter().enumerate() {
        ensure!(
            *rank == position as u32,
            "{}: rank streams are not contiguous from 0",
            path.display()
        );
    }
    Ok((
        streams.iter().map(|(_, path)| path.clone()).collect(),
        streams.iter().map(|(rank, _)| Some(*rank)).collect(),
    ))
}

/// Zero-allocation validator confirming a JSON value is an object without
/// building a `serde_json::Value` DOM.
struct ObjectOnly;

impl<'de> Deserialize<'de> for ObjectOnly {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = ObjectOnly;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a JSON object")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                while map
                    .next_entry::<serde::de::IgnoredAny, serde::de::IgnoredAny>()?
                    .is_some()
                {}
                Ok(ObjectOnly)
            }
        }
        deserializer.deserialize_map(V)
    }
}

#[derive(Deserialize)]
struct EndPayload {
    records_before_end: u64,
    #[allow(dead_code)]
    rounds: u64,
    #[allow(dead_code)]
    event_ns: u64,
}

#[derive(Deserialize)]
struct RoundFinishPayload {
    #[allow(dead_code)]
    success: bool,
    #[serde(default)]
    census_minute: attempts::PresentOption<u64>,
}

enum FastEvent {
    Header(Box<HeaderData>),
    End(EndPayload),
    RoundBegin,
    RoundFinish,
    WaveInput(Box<WaveInputRecord>),
    WaveChoice(Box<WaveChoiceRecord>),
    MtpInput(Box<MtpDecisionInput>),
    MtpCandidate,
    MtpSelect(Box<MtpSelect>),
    Launch(Box<attempts::TypedLaunch>),
    Outcome(Box<attempts::TypedOutcome>),
    ObjectOnly,
}

/// Single-pass streaming envelope deserializer: parses `data` directly into the
/// typed event payload whenever `seq`/`kind`/preconditions match the normal
/// stream order, avoiding the `serde_json::Value` DOM and second `from_value`
/// pass completely. Any malformed, out-of-order-key, or precondition-violating
/// row returns `Err` so `read_stream` falls back to the exact `Envelope` DOM
/// validator with identical error messages and precedence.
struct FastEnvelopeSeed {
    expected_seq: u64,
    saw_end: bool,
    has_header: bool,
    open_round: bool,
    has_pending_mtp: bool,
}

impl<'de> serde::de::DeserializeSeed<'de> for FastEnvelopeSeed {
    type Value = FastEvent;

    fn deserialize<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<Self::Value, D::Error> {
        struct V(FastEnvelopeSeed);
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = FastEvent;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a planner ledger envelope")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                use serde::de::Error;
                let mut seq: Option<u64> = None;
                let mut kind_buf: Option<std::borrow::Cow<'de, str>> = None;
                let mut event: Option<FastEvent> = None;
                while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
                    match key.as_ref() {
                        "seq" => {
                            let got = map.next_value::<u64>()?;
                            if got != self.0.expected_seq || self.0.saw_end {
                                return Err(A::Error::custom("fallback"));
                            }
                            seq = Some(got);
                        }
                        "elapsed_ns" => {
                            let _ = map.next_value::<u64>()?;
                        }
                        "kind" => {
                            kind_buf = Some(map.next_value::<std::borrow::Cow<'de, str>>()?);
                        }
                        "data" => {
                            let Some(kind) = kind_buf.as_deref() else {
                                return Err(A::Error::custom("fallback"));
                            };
                            if self.0.saw_end {
                                return Err(A::Error::custom("fallback"));
                            }
                            let parsed = match kind {
                                "header" => {
                                    if self.0.expected_seq != 0 || self.0.has_header {
                                        return Err(A::Error::custom("fallback"));
                                    }
                                    FastEvent::Header(Box::new(map.next_value::<HeaderData>()?))
                                }
                                "end" => {
                                    if !self.0.has_header {
                                        return Err(A::Error::custom("fallback"));
                                    }
                                    FastEvent::End(map.next_value::<EndPayload>()?)
                                }
                                "round_begin" => {
                                    if !self.0.has_header || self.0.open_round {
                                        return Err(A::Error::custom("fallback"));
                                    }
                                    let _ = map.next_value::<ObjectOnly>()?;
                                    FastEvent::RoundBegin
                                }
                                "round_finish" => {
                                    if !self.0.open_round {
                                        return Err(A::Error::custom("fallback"));
                                    }
                                    let rf = map.next_value::<RoundFinishPayload>()?;
                                    if !rf.census_minute.is_present() {
                                        return Err(A::Error::custom("fallback"));
                                    }
                                    FastEvent::RoundFinish
                                }
                                "wave_input" => {
                                    if !self.0.has_header {
                                        return Err(A::Error::custom("fallback"));
                                    }
                                    FastEvent::WaveInput(Box::new(
                                        map.next_value::<WaveInputRecord>()?,
                                    ))
                                }
                                "wave_choice" => FastEvent::WaveChoice(Box::new(
                                    map.next_value::<WaveChoiceRecord>()?,
                                )),
                                "mtp_input" => {
                                    if !self.0.has_header {
                                        return Err(A::Error::custom("fallback"));
                                    }
                                    FastEvent::MtpInput(Box::new(
                                        map.next_value::<MtpDecisionInput>()?,
                                    ))
                                }
                                "mtp_candidate" => {
                                    if !self.0.has_pending_mtp {
                                        return Err(A::Error::custom("fallback"));
                                    }
                                    let _ = map.next_value::<MtpCandidate>()?;
                                    FastEvent::MtpCandidate
                                }
                                "mtp_select" => {
                                    FastEvent::MtpSelect(Box::new(map.next_value::<MtpSelect>()?))
                                }
                                "launch" => {
                                    if !self.0.has_header {
                                        return Err(A::Error::custom("fallback"));
                                    }
                                    let row = map
                                        .next_value::<attempts::RawTypedLaunch>()?
                                        .into_typed()
                                        .ok_or_else(|| A::Error::custom("fallback"))?;
                                    FastEvent::Launch(Box::new(row))
                                }
                                "outcome" => {
                                    let row = map
                                        .next_value::<attempts::RawTypedOutcome>()?
                                        .into_typed()
                                        .ok_or_else(|| A::Error::custom("fallback"))?;
                                    FastEvent::Outcome(Box::new(row))
                                }
                                "stage" | "fence" | "retry" | "demote" | "cost_sample"
                                | "selected" => {
                                    if !self.0.has_header {
                                        return Err(A::Error::custom("fallback"));
                                    }
                                    let _ = map.next_value::<ObjectOnly>()?;
                                    FastEvent::ObjectOnly
                                }
                                _ => return Err(A::Error::custom("fallback")),
                            };
                            event = Some(parsed);
                        }
                        _ => {
                            let _ = map.next_value::<serde::de::IgnoredAny>()?;
                        }
                    }
                }
                if seq != Some(self.0.expected_seq) {
                    return Err(A::Error::custom("fallback"));
                }
                event.ok_or_else(|| A::Error::custom("fallback"))
            }
        }
        deserializer.deserialize_map(V(self))
    }
}

fn read_stream(
    path: &Path,
    replay: bool,
    expected_rank: Option<u32>,
    shared: &mut Shared,
    allow_open_attempts: bool,
) -> Result<StreamSummary> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut state = StreamState::new(path.to_owned());
    let mut attempts = attempts::Attempts::default();
    let mut reader = BufReader::with_capacity(256 << 10, file);
    let mut line = String::new();
    let mut number = 0usize;
    loop {
        line.clear();
        let read = reader
            .read_line(&mut line)
            .with_context(|| format!("{}: reading line {}", path.display(), number + 1))?;
        if read == 0 {
            break;
        }
        number += 1;
        ensure!(
            line.ends_with('\n'),
            "{}:{}: partial final line (no newline)",
            path.display(),
            number
        );
        let text = line.strip_suffix('\n').unwrap_or(&line);
        let text = text.strip_suffix('\r').unwrap_or(text);
        ensure!(
            !text.trim().is_empty(),
            "{}:{}: blank JSONL row",
            path.display(),
            number
        );
        let fast_seed = FastEnvelopeSeed {
            expected_seq: state.seq_next,
            saw_end: state.saw_end,
            has_header: state.header.is_some(),
            open_round: state.open_round,
            has_pending_mtp: state.pending_mtp.is_some(),
        };
        let mut de = serde_json::Deserializer::from_str(text);
        if let Ok(event) = serde::de::DeserializeSeed::deserialize(fast_seed, &mut de)
            .and_then(|ev| de.end().map(|()| ev))
        {
            let seq = state.seq_next;
            state.seq_next += 1;
            state.records += 1;
            match event {
                FastEvent::Header(header) => {
                    validate_header(&header)?;
                    if let Some(expected_rank) = expected_rank {
                        ensure!(
                            header.rank == expected_rank,
                            "{}:{}: filename rank {} does not match header rank {}",
                            path.display(),
                            number,
                            expected_rank,
                            header.rank
                        );
                    }
                    ensure!(
                        header.world_size > 0 && header.rank < header.world_size,
                        "{}:{}: rank {} outside world_size {}",
                        path.display(),
                        number,
                        header.rank,
                        header.world_size
                    );
                    shared.present.insert(header.rank);
                    state.header = Some(*header);
                }
                FastEvent::End(end) => {
                    ensure!(
                        end.records_before_end == seq,
                        "{}:{}: end says {} records before it, header says {}",
                        path.display(),
                        number,
                        end.records_before_end,
                        seq
                    );
                    state.saw_end = true;
                }
                FastEvent::RoundBegin => state.open_round = true,
                FastEvent::RoundFinish => state.open_round = false,
                FastEvent::WaveInput(record) => state.push_wave_input(*record, number)?,
                FastEvent::WaveChoice(choice) => {
                    state.finish_wave_choice(shared, number, *choice, replay)?
                }
                FastEvent::MtpInput(record) => state.push_mtp_input(*record, number)?,
                FastEvent::MtpCandidate => {}
                FastEvent::MtpSelect(select) => state.finish_mtp_select(shared, number, *select)?,
                FastEvent::Launch(row) => {
                    attempts
                        .launch_typed(*row)
                        .with_context(|| format!("{}:{number}", path.display()))?;
                }
                FastEvent::Outcome(row) => {
                    attempts
                        .outcome_typed(&row)
                        .with_context(|| format!("{}:{number}", path.display()))?;
                    let outcome = OutcomeRecord {
                        decision_id: row.identity.decision_id,
                        role: row.identity.role,
                        group: row.identity.group,
                        selected_graph: row.identity.selected_graph,
                        executed_graph: row.identity.executed_graph,
                        kind: row.identity.kind,
                        result: row.result,
                        refusal: row.refusal,
                        attempt: row.attempt,
                    };
                    state.note_outcome(shared, number, outcome);
                }
                FastEvent::ObjectOnly => {}
            }
            continue;
        }
        let envelope: Envelope = serde_json::from_str(text)
            .with_context(|| format!("{}:{}: malformed envelope", path.display(), number))?;
        ensure!(
            envelope.seq == state.seq_next,
            "{}:{}: sequence gap: expected {} got {}",
            path.display(),
            number,
            state.seq_next,
            envelope.seq
        );
        state.seq_next += 1;
        ensure!(
            !state.saw_end,
            "{}:{}: record after end",
            path.display(),
            number
        );
        ensure!(
            KNOWN_KINDS.contains(&envelope.kind.as_str()),
            "{}:{}: unknown event kind {:?}",
            path.display(),
            number,
            envelope.kind
        );
        let _ = envelope.elapsed_ns;
        state.records += 1;
        match envelope.kind.as_str() {
            "header" => {
                ensure!(
                    envelope.seq == 0,
                    "{}:{}: header is not seq 0",
                    path.display(),
                    number
                );
                ensure!(
                    state.header.is_none(),
                    "{}:{}: duplicate header",
                    path.display(),
                    number
                );
                let header: HeaderData = serde_json::from_value(envelope.data)
                    .with_context(|| format!("{}:{}: malformed header", path.display(), number))?;
                validate_header(&header)?;
                if let Some(expected_rank) = expected_rank {
                    ensure!(
                        header.rank == expected_rank,
                        "{}:{}: filename rank {} does not match header rank {}",
                        path.display(),
                        number,
                        expected_rank,
                        header.rank
                    );
                }
                ensure!(
                    header.world_size > 0 && header.rank < header.world_size,
                    "{}:{}: rank {} outside world_size {}",
                    path.display(),
                    number,
                    header.rank,
                    header.world_size
                );
                shared.present.insert(header.rank);
                state.header = Some(header);
            }
            "end" => {
                ensure!(
                    state.header.is_some(),
                    "{}:{}: end before header",
                    path.display(),
                    number
                );
                let before = envelope
                    .data
                    .get("records_before_end")
                    .and_then(Value::as_u64)
                    .context("end.records_before_end is not u64")?;
                ensure!(
                    before == envelope.seq,
                    "{}:{}: end says {} records before it, header says {}",
                    path.display(),
                    number,
                    before,
                    envelope.seq
                );
                ensure!(
                    envelope
                        .data
                        .get("rounds")
                        .and_then(Value::as_u64)
                        .is_some(),
                    "{}:{}: end.rounds missing",
                    path.display(),
                    number
                );
                ensure!(
                    envelope
                        .data
                        .get("event_ns")
                        .and_then(Value::as_u64)
                        .is_some(),
                    "{}:{}: end.event_ns missing",
                    path.display(),
                    number
                );
                state.saw_end = true;
            }
            "round_begin" => {
                ensure!(
                    state.header.is_some(),
                    "{}:{}: event before header",
                    path.display(),
                    number
                );
                ensure!(
                    !state.open_round,
                    "{}:{}: nested round_begin",
                    path.display(),
                    number
                );
                ensure!(
                    envelope.data.is_object(),
                    "{}:{}: round_begin data is not an object",
                    path.display(),
                    number
                );
                state.open_round = true;
            }
            "round_finish" => {
                ensure!(
                    state.open_round,
                    "{}:{}: round_finish without round_begin",
                    path.display(),
                    number
                );
                ensure!(
                    envelope
                        .data
                        .get("success")
                        .and_then(Value::as_bool)
                        .is_some(),
                    "{}:{}: round_finish.success missing",
                    path.display(),
                    number
                );
                ensure!(
                    envelope
                        .data
                        .get("census_minute")
                        .is_some_and(|minute| minute.is_null() || minute.as_u64().is_some()),
                    "{}:{}: round_finish.census_minute missing",
                    path.display(),
                    number
                );
                state.open_round = false;
            }
            "wave_input" => {
                ensure!(
                    state.header.is_some(),
                    "{}:{}: event before header",
                    path.display(),
                    number
                );
                let record: WaveInputRecord =
                    serde_json::from_value(envelope.data).with_context(|| {
                        format!("{}:{}: malformed wave_input", path.display(), number)
                    })?;
                state.push_wave_input(record, number)?;
            }
            "wave_choice" => {
                let choice: WaveChoiceRecord =
                    serde_json::from_value(envelope.data).with_context(|| {
                        format!("{}:{}: malformed wave_choice", path.display(), number)
                    })?;
                state.finish_wave_choice(shared, number, choice, replay)?;
            }
            "mtp_input" => {
                ensure!(
                    state.header.is_some(),
                    "{}:{}: event before header",
                    path.display(),
                    number
                );
                let record: MtpDecisionInput =
                    serde_json::from_value(envelope.data).with_context(|| {
                        format!("{}:{}: malformed mtp_input", path.display(), number)
                    })?;
                state.push_mtp_input(record, number)?;
            }
            "mtp_candidate" => {
                ensure!(
                    state.pending_mtp.is_some(),
                    "{}:{}: mtp_candidate outside mtp_input",
                    path.display(),
                    number
                );
                let _: MtpCandidate = serde_json::from_value(envelope.data).with_context(|| {
                    format!("{}:{}: malformed mtp_candidate", path.display(), number)
                })?;
            }
            "mtp_select" => {
                let select: MtpSelect =
                    serde_json::from_value(envelope.data).with_context(|| {
                        format!("{}:{}: malformed mtp_select", path.display(), number)
                    })?;
                state.finish_mtp_select(shared, number, select)?;
            }
            "outcome" => {
                attempts
                    .outcome(&envelope.data)
                    .with_context(|| format!("{}:{number}", path.display()))?;
                let outcome: OutcomeRecord = serde_json::from_value(envelope.data)
                    .with_context(|| format!("{}:{}: malformed outcome", path.display(), number))?;
                state.note_outcome(shared, number, outcome);
            }
            "terminal" => {
                ensure!(
                    state.header.is_some(),
                    "{}:{}: terminal before header",
                    path.display(),
                    number
                );
                attempts
                    .terminal(&envelope.data)
                    .with_context(|| format!("{}:{number}", path.display()))?;
            }
            "launch" => {
                ensure!(state.header.is_some(), "launch before header");
                attempts
                    .launch(envelope.data)
                    .with_context(|| format!("{}:{number}", path.display()))?;
            }
            "stage" | "fence" | "retry" | "demote" | "cost_sample" | "selected" => {
                ensure!(
                    state.header.is_some(),
                    "{}:{}: event before header",
                    path.display(),
                    number
                );
                ensure!(
                    envelope.data.is_object(),
                    "{}:{}: {} data is not an object",
                    path.display(),
                    number,
                    envelope.kind
                );
            }
            other => bail!(
                "{}:{}: unhandled event kind {:?}",
                path.display(),
                number,
                other
            ),
        }
    }
    let closed = attempts
        .finish(allow_open_attempts)
        .with_context(|| format!("{}:{number}", path.display()))?;
    state.retired = closed.retired;
    state.finish(closed.open)
}

fn validate_header(header: &HeaderData) -> Result<()> {
    ensure!(
        header.schema == SCHEMA,
        "schema {} is not {SCHEMA}",
        header.schema
    );
    ensure!(!header.boot_id.is_empty(), "boot_id is empty");
    ensure!(
        is_hex(&header.binary_sha256, 32),
        "binary_sha256 is not 32-byte hex"
    );
    ensure!(is_hex(&header.main, 20), "main is not a 20-byte revision");
    ensure!(is_hex(&header.tree, 20), "tree is not a 20-byte revision");
    ensure!(
        !header.package_content_id.is_empty(),
        "package_content_id is empty"
    );
    ensure!(!header.catalogue.is_empty(), "catalogue is empty");
    ensure!(
        header.draft_tokens <= MAX_DEPTHS,
        "draft_tokens exceeds the ABI depth"
    );
    ensure!(header.mask_limit > 0, "mask_limit is zero");
    let _ = (
        header.adaptive,
        header.max_verification_tokens,
        header.alpha_bits,
        header.wide,
        header.c4,
        header.crowded_pricing,
        header.host_staged_engram,
    );
    Ok(())
}

fn is_hex(value: &str, bytes: usize) -> bool {
    value.len() == bytes * 2 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn validate_wave_input(header: &HeaderData, input: &WaveInputRecord) -> Result<()> {
    ensure!(
        input.routing.live_lanes == input.lanes.len(),
        "routing.live_lanes {} != lanes {}",
        input.routing.live_lanes,
        input.lanes.len()
    );
    ensure!(!input.lanes.is_empty(), "empty wave");
    ensure!(
        input.routing.budget == input.policy.max_verification_tokens,
        "routing budget {} != policy budget {}",
        input.routing.budget,
        input.policy.max_verification_tokens
    );
    ensure!(
        input.policy.max_width <= crate::mtp_serve::MAX_SPECULATIVE_WIDTH,
        "policy max_width {} exceeds the ABI width",
        input.policy.max_width
    );
    ensure!(
        input.shapes.len() == header.catalogue.len(),
        "wave shapes {} != header catalogue {}",
        input.shapes.len(),
        header.catalogue.len()
    );
    let pricing = input.pricing.as_ref();
    ensure!(
        pricing.is_some() == input.routing.priced,
        "routing.priced {} but pricing snapshot is {}",
        input.routing.priced,
        if pricing.is_some() {
            "present"
        } else {
            "absent"
        }
    );
    if input.role == WaveRole::Shadow {
        ensure!(
            pricing.is_none(),
            "a shadow role carries a pricing snapshot"
        );
    }
    for (position, lane) in input.lanes.iter().enumerate() {
        ensure!(
            lane.position == position,
            "lane position {position} is {}",
            lane.position
        );
        ensure!(lane.ceiling > 0, "lane {position} has no legal transition");
        ensure!(lane.slot >= 0, "lane {position} has a negative slot");
        ensure!(
            lane.generation >= 0,
            "lane {position} has a negative generation"
        );
        ensure!(
            (1..=MAX_DEPTHS).contains(&lane.forecast_bits.len()),
            "lane {position} forecast length {} outside 1..={MAX_DEPTHS}",
            lane.forecast_bits.len()
        );
        ensure!(
            (1..=MAX_DEPTHS).contains(&lane.survival_bits.len()),
            "lane {position} survival length {} outside 1..={MAX_DEPTHS}",
            lane.survival_bits.len()
        );
    }
    for (position, shape) in input.shapes.iter().enumerate() {
        ensure!(
            shape.index == position,
            "shape index {position} is {}",
            shape.index
        );
        ensure!(
            shape.reject_reason.is_some() != shape.launchable,
            "shape {position}: reject_reason/launchable disagree"
        );
        if !shape.launchable {
            ensure!(
                shape.measured_us.is_none() && shape.samples == 0 && shape.seeded_from.is_none(),
                "shape {position} is rejected but carries a measured wall, samples or a seed"
            );
        }
        // A seed copies one measured neighbour's own wall (`mtp_cohort/seed.rs`):
        // the source is another launchable shape, unseeded, with the same price.
        if let Some(from) = shape.seeded_from {
            let source = input.shapes.get(from);
            ensure!(
                from != position
                    && source.is_some_and(|source| {
                        source.launchable
                            && source.seeded_from.is_none()
                            && source.measured_us.is_some()
                            && source.measured_us == shape.measured_us
                    }),
                "shape {position} is seeded from {from}, which is not a measured neighbour \
                 carrying its price"
            );
        }
    }
    let expected_dense = input.lanes.len() + 1;
    let mut counts_inline = [0u8; 65];
    let mut counts_heap = if expected_dense > counts_inline.len() {
        vec![0usize; expected_dense]
    } else {
        Vec::new()
    };
    let mut first_out_of_range = None;
    for dense in &input.dense {
        if dense.lanes <= input.lanes.len() {
            if counts_heap.is_empty() {
                counts_inline[dense.lanes] = counts_inline[dense.lanes].saturating_add(1);
            } else {
                counts_heap[dense.lanes] += 1;
            }
        } else if first_out_of_range.is_none() {
            first_out_of_range = Some(dense.lanes);
        }
    }
    for lane in 0..=input.lanes.len() {
        let count = if counts_heap.is_empty() {
            counts_inline[lane] as usize
        } else {
            counts_heap[lane]
        };
        ensure!(count == 1, "dense[{lane}] is not recorded exactly once");
    }
    if let Some(lanes) = first_out_of_range {
        bail!("dense record names lane count {lanes}");
    }
    Ok(())
}

/// Rebuild the exact arrays supplied to the wave selector. Recorded effective
/// curves are witnesses, not inputs, except on ineligible lanes (no profile).
fn lane_curves(
    lane: &wave::WaveLaneRecord,
    pricing: Option<&crate::mtp_serve::crowded::Pricing>,
    prior: &[u64],
) -> Result<[Vec<f64>; 2]> {
    use crate::mtp_serve::AcceptanceProfile;
    let position = lane.position;
    if !lane.speculable {
        return Ok([&lane.forecast_bits, &lane.survival_bits]
            .map(|bits| bits.iter().copied().map(f64::from_bits).collect()));
    }
    let restore = |snapshot: &Option<_>, name| {
        snapshot
            .as_ref()
            .map(AcceptanceProfile::from_snapshot)
            .with_context(|| format!("lane {position}: missing raw {name} profile"))
    };
    let curve = |profile: &AcceptanceProfile, len: usize| -> Vec<f64> {
        let mut depths = profile.curve_iter();
        (0..len).map(|_| depths.next().unwrap_or(0.0)).collect()
    };
    let survival = curve(
        &restore(&lane.survival_profile, "survival")?,
        lane.survival_bits.len(),
    );
    let raw = restore(&lane.forecast_profile, "forecast")?;
    let forecast_len = lane.forecast_bits.len();
    let forecast = if let Some(pricing) = pricing {
        pricing.correct(
            lane.slot as usize,
            lane.generation,
            forecast_len,
            None,
            |depth| {
                if raw.rounds() == 0 {
                    prior.get(depth).copied().map(f64::from_bits).unwrap_or(0.0)
                } else {
                    raw.mean_at(depth)
                }
            },
        )
    } else if lane.calibration.survival_rounds > 0 && lane.calibration.forecast_rounds == 0 {
        survival.clone()
    } else {
        curve(&raw, forecast_len)
    };
    for (field, derived, recorded) in [
        ("survival_bits", &survival, &lane.survival_bits),
        ("forecast_bits", &forecast, &lane.forecast_bits),
    ] {
        for (depth, (value, &bits)) in derived.iter().zip(recorded).enumerate() {
            ensure!(
                value.to_bits() == bits,
                "lane {position} {field}[{depth}]: recorded {bits:#x}, derived {:#x}",
                value.to_bits()
            );
        }
    }
    Ok([forecast, survival])
}

fn validate_mtp_route(input: &MtpDecisionInput) -> Result<()> {
    let route = &input.route;
    ensure!(!route.branch.is_empty(), "empty route branch");
    ensure!(!input.site.is_empty(), "empty site");
    ensure!(
        route.live <= input.lanes.len(),
        "route.live {} exceeds the recorded lanes {}",
        route.live,
        input.lanes.len()
    );
    ensure!(
        route.sidecar.len() == input.lanes.len(),
        "route.sidecar has {} entries for {} lanes",
        route.sidecar.len(),
        input.lanes.len()
    );
    ensure!(
        route
            .pinned
            .iter()
            .all(|pin| (*pin as usize) < input.lanes.len()),
        "route.pinned names a lane outside the wave"
    );
    let site_ok = match route.branch.as_str() {
        "one_lane" => input.site == "one_lane",
        "legacy" | "legacy_decision" | "legacy_packed" | "legacy_width_one" => {
            input.site == "legacy"
        }
        _ => true,
    };
    ensure!(
        site_ok,
        "route branch {:?} does not match site {:?}",
        route.branch,
        input.site
    );
    match route.branch.as_str() {
        "legacy_decision" => {
            ensure!(route.live >= 2, "legacy decision with {} lanes", route.live);
            ensure!(
                route.live <= route.mask_limit,
                "legacy decision above the mask limit"
            );
            ensure!(
                input.policy.adaptive,
                "legacy decision on a non-adaptive policy"
            );
            ensure!(
                input.policy.draft_tokens > 0,
                "legacy decision with no drafts"
            );
            ensure!(
                !route.no_sidecar,
                "legacy decision with a lane without a sidecar"
            );
        }
        "deterministic" | "deterministic_cover" => {
            ensure!(
                route.deterministic,
                "deterministic branch without the deterministic gate"
            );
        }
        "one_lane" => ensure!(
            route.live == 1,
            "one_lane branch with {} live lanes",
            route.live
        ),
        "legacy_packed" | "legacy_width_one" => {
            ensure!(input.policy.draft_tokens > 0, "packed route with no drafts");
            ensure!(
                !route.no_sidecar,
                "packed route with a lane without a sidecar"
            );
        }
        "dense_only" => {}
        other => bail!("unknown non-wave planner branch {other:?}"),
    }
    if let Some(prior_pin) = route.prior_pin {
        ensure!(
            prior_pin <= MAX_DEPTHS as u32,
            "prior pin {prior_pin} is not a rung"
        );
    }
    Ok(())
}

#[derive(Clone, Debug)]
struct ReplayedGroup {
    kind: String,
    selected: Option<String>,
}

fn replay_wave_decision(
    header: &HeaderData,
    record: &WaveInputRecord,
    choice: &WaveChoiceRecord,
    replay: bool,
) -> Result<Vec<ReplayedGroup>> {
    let recorded = validate_wave_choice(header, record, choice)?;
    let pricing = record
        .pricing
        .as_ref()
        .map(|snapshot| snapshot.to_pricing());
    let curves = record
        .lanes
        .iter()
        .map(|lane| lane_curves(lane, pricing.as_ref(), &record.calibration.prior_bits))
        .collect::<Result<Vec<_>>>()?;
    if !replay {
        return Ok(recorded);
    }
    let lanes: Vec<WaveLane<'_>> = record
        .lanes
        .iter()
        .enumerate()
        .map(|(position, lane)| WaveLane {
            ceiling: lane.ceiling,
            forecast: &curves[position][0],
            survival: &curves[position][1],
            skipped: lane.skipped,
            width_one: lane.width_one,
            speculable: lane.speculable,
        })
        .collect();
    let shapes: Vec<WaveShape> = record
        .shapes
        .iter()
        .enumerate()
        .map(|(position, shape)| {
            if shape.launchable {
                let catalogue = &header.catalogue[position];
                WaveShape {
                    batch: catalogue.batch,
                    width: catalogue.width,
                    packed: catalogue.packed,
                    drafts: catalogue.drafts,
                    device_prefix: catalogue.device_prefix,
                    measured_us: shape.measured_us,
                    samples: shape.samples,
                    seeded_from: shape.seeded_from,
                }
            } else {
                WaveShape {
                    batch: 0,
                    width: 0,
                    packed: 0,
                    drafts: 0,
                    device_prefix: false,
                    measured_us: None,
                    samples: 0,
                    seeded_from: None,
                }
            }
        })
        .collect();
    let dense_us: Vec<Option<u64>> = (0..=record.lanes.len())
        .map(|lane| {
            record
                .dense
                .iter()
                .find(|dense| dense.lanes == lane)
                .and_then(|dense| dense.us)
        })
        .collect();
    let input = WaveInput {
        pricing: pricing.as_ref(),
        lanes: &lanes,
        shapes: &shapes,
        dense_us: &dense_us,
        allow_dense_complement: record.policy.allow_dense_complement,
        alpha: f64::from_bits(record.policy.alpha_bits),
        output_token_value: f64::from_bits(record.policy.output_token_value_bits),
        decode_age_price: f64::from_bits(record.policy.decode_age_price_bits),
        force_after: record.routing.force_after,
    };
    let route = wave::route(
        record.routing.c4,
        record.routing.wide,
        record.routing.priced,
    );
    let actual = wave::decide(route, &input, record.routing.budget);
    let plan = match (&choice.groups, actual) {
        (None, None) => return Ok(recorded),
        (None, Some(plan)) => bail!(
            "recorded no plan but the selector returned {} group(s)",
            plan.groups.len()
        ),
        (Some(_), None) => bail!("recorded a plan but the selector returned none"),
        (Some(_), Some(plan)) => plan,
    };
    let groups = choice.groups.as_ref().expect("checked above");
    ensure!(
        groups.len() == plan.groups.len(),
        "group count {} != replayed {}",
        groups.len(),
        plan.groups.len()
    );
    for (index, (expected, actual)) in groups.iter().zip(&plan.groups).enumerate() {
        let kind = match actual.kind {
            GroupKind::Dense => "dense",
            GroupKind::WidthOne => "width_one",
            GroupKind::Packed => "packed",
        };
        ensure!(
            expected.kind == kind,
            "group {index}: recorded kind {:?} but selector chose {:?}",
            expected.kind,
            kind
        );
        ensure!(
            expected.shape == actual.shape,
            "group {index}: recorded shape {:?} but selector chose {:?}",
            expected.shape,
            actual.shape
        );
        ensure!(
            expected.mask == actual.mask,
            "group {index}: recorded mask {:#x} but selector chose {:#x}",
            expected.mask,
            actual.mask
        );
        ensure!(
            expected.lengths == actual.lengths,
            "group {index}: recorded lengths {:?} but selector chose {:?}",
            expected.lengths,
            actual.lengths
        );
        ensure!(
            expected.surplus_bits == actual.surplus.to_bits(),
            "group {index}: recorded surplus bits {:#x} but selector chose {:#x}",
            expected.surplus_bits,
            actual.surplus.to_bits()
        );
    }
    Ok(recorded)
}

fn validate_wave_choice(
    header: &HeaderData,
    record: &WaveInputRecord,
    choice: &WaveChoiceRecord,
) -> Result<Vec<ReplayedGroup>> {
    let Some(groups) = &choice.groups else {
        ensure!(!choice.submitted, "empty choice is marked submitted");
        let reason = choice
            .reason
            .as_deref()
            .context("empty choice has no stable reason")?;
        ensure!(
            reason == "no_legal_plan" || reason.starts_with("no_legal_plan:"),
            "empty choice reason {reason:?} is not the no_legal_plan code"
        );
        return Ok(Vec::new());
    };
    ensure!(choice.submitted, "a non-empty choice is marked unsubmitted");
    ensure!(
        choice.reason.is_none(),
        "a selected plan carries a reason {:?}",
        choice.reason
    );
    ensure!(!groups.is_empty(), "empty group list");
    ensure!(
        record.lanes.len() <= crate::mtp_cohort::round::MAX_WAVE_LANES,
        "selected wave exceeds its LaneMask capacity"
    );
    let mut covered = crate::mtp_cohort::LaneMask::EMPTY;
    let mut replayed = Vec::with_capacity(groups.len());
    for (index, group) in groups.iter().enumerate() {
        ensure!(
            group.ordinal == index,
            "group {index} ordinal is {}",
            group.ordinal
        );
        validate_wave_group(header, record, index, group)?;
        ensure!(
            group.submitted == (group.kind != "dense"),
            "group {index}: submitted flag disagrees with kind {:?}",
            group.kind
        );
        ensure!(!covered.intersects(group.mask), "overlapping group {index}");
        covered |= group.mask;
        replayed.push(ReplayedGroup {
            kind: group.kind.clone(),
            selected: group
                .shape
                .map(|shape| header.catalogue[shape].name.clone()),
        });
    }
    ensure!(
        covered.count_ones() as usize == record.lanes.len(),
        "recorded mask is not a complete partition"
    );
    Ok(replayed)
}

fn validate_wave_group(
    header: &HeaderData,
    record: &WaveInputRecord,
    index: usize,
    group: &WaveGroupRecord,
) -> Result<()> {
    ensure!(!group.mask.is_empty(), "group {index}: empty mask");
    let allowed = crate::mtp_cohort::LaneMask::all(record.lanes.len());
    ensure!(
        (group.mask & !allowed).is_empty(),
        "group {index}: mask has a lane outside the wave"
    );
    ensure!(
        group.lengths.len() == record.lanes.len(),
        "group {index}: lengths {} != lanes {}",
        group.lengths.len(),
        record.lanes.len()
    );
    for lane in 0..record.lanes.len() {
        let masked = group.mask.contains(lane);
        let length = group.lengths[lane];
        if masked {
            ensure!(
                length > 0,
                "group {index}: masked lane {lane} has zero length"
            );
            ensure!(
                length <= MAX_DEPTHS + 1,
                "group {index}: lane {lane} length {length} exceeds the ABI depth"
            );
            if group.kind == "dense" {
                ensure!(
                    length == 1,
                    "group {index}: dense lane {lane} length {length} != 1"
                );
            }
        } else {
            ensure!(
                length == 0,
                "group {index}: unmasked lane {lane} has length {length}"
            );
        }
    }
    match group.kind.as_str() {
        "dense" => ensure!(group.shape.is_none(), "group {index}: dense has a shape"),
        "width_one" | "packed" => {
            let shape = group
                .shape
                .context(format!("group {index}: {} has no shape", group.kind))?;
            ensure!(
                shape < record.shapes.len(),
                "group {index}: shape {shape} outside the catalogue"
            );
            ensure!(
                record.shapes[shape].launchable,
                "group {index}: selected shape {shape} is not launchable"
            );
            let candidate = &header.catalogue[shape];
            if group.kind == "width_one" {
                ensure!(
                    candidate.width == 1,
                    "group {index}: width-one group names width {}",
                    candidate.width
                );
            } else {
                ensure!(
                    (2..=crate::mtp_serve::MAX_SPECULATIVE_WIDTH).contains(&candidate.width),
                    "group {index}: packed group names width {}",
                    candidate.width
                );
            }
        }
        other => bail!("group {index}: unknown kind {other:?}"),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "ember-planner-replay-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn envelope(seq: u64, kind: &str, data: Value) -> String {
        serde_json::json!({"seq": seq, "elapsed_ns": seq, "kind": kind, "data": data}).to_string()
    }

    fn header(rank: u32, world_size: u32) -> Value {
        json!({
            "schema": 1,
            "rank": rank,
            "world_size": world_size,
            "boot_id": "test-boot",
            "binary_sha256": "0".repeat(64),
            "main": "1".repeat(40),
            "tree": "2".repeat(40),
            "package_content_id": "test",
            "catalogue": [{
                "name": "decode4",
                "batch": 4,
                "drafts": 0,
                "width": 1,
                "packed": 4,
                "device_prefix": false
            }],
            "adaptive": true,
            "draft_tokens": 7,
            "max_verification_tokens": 0,
            "alpha_bits": 1.0f64.to_bits(),
            "wide": false,
            "c4": false,
            "mask_limit": 32,
            "crowded_pricing": false,
            "host_staged_engram": false
        })
    }

    fn lane() -> Value {
        let curve: Vec<u64> = vec![0.5f64.to_bits(); MAX_DEPTHS];
        let profile = json!({
            "prefixes": vec![json!({
                "mean_bits": 0.5f64.to_bits(), "weight_bits": 2.0f64.to_bits(), "observed_at": 0
            }); MAX_DEPTHS],
            "rounds": 0
        });
        json!({
            "position": 0,
            "slot": 0,
            "generation": 0,
            "ceiling": 1,
            "skipped": 0,
            "width_one": false,
            "speculable": true,
            "generated": null,
            "remaining": null,
            "context_left": null,
            "width_one_graph": false,
            "host_stop": false,
            "grammar": false,
            "force_width_one": false,
            "forecast_bits": curve,
            "survival_bits": curve,
            "forecast_profile": profile,
            "survival_profile": profile,
            "calibration": {
                "prior_used": false,
                "forecast_rounds": 0,
                "survival_rounds": 0,
                "corrected": false
            }
        })
    }

    fn shape() -> Value {
        json!({
            "index": 0,
            "launchable": true,
            "reject_reason": null,
            "measured_us": 500,
            "samples": 9
        })
    }

    fn costs() -> Value {
        serde_json::to_value(
            crate::mtp_serve::RoundCosts::new().snapshot_at(std::time::Instant::now()),
        )
        .unwrap()
    }

    fn wave_input() -> Value {
        json!({
            "decision_id": 7,
            "role": "primary",
            "site": "plan",
            "route": "round",
            "routing": {
                "live_lanes": 1,
                "c4": false,
                "wide": false,
                "priced": false,
                "budget": 0,
                "force_after": 8
            },
            "lanes": [lane()],
            "shapes": [shape()],
            "dense": [
                {"lanes": 0, "us": null, "source": "none", "window": null},
                {"lanes": 1, "us": null, "source": "none", "window": null}
            ],
            "policy": {
                "alpha_bits": 1.0f64.to_bits(),
                "output_token_value_bits": 64.0f64.to_bits(),
                "decode_age_price_bits": 0.1f64.to_bits(),
                "allow_dense_complement": true,
                "max_verification_tokens": 0,
                "max_width": 8
            },
            "calibration": {
                "prior_source": "population",
                "population_observed": false,
                "prior_bits": []
            },
            "costs": costs(),
            "pricing": null
        })
    }

    fn wave_choice() -> Value {
        json!({
            "decision_id": 7,
            "role": "primary",
            "site": "plan",
            "route": "round",
            "generation": 0,
            "step": null,
            "groups": [{
                "ordinal": 0,
                "kind": "width_one",
                "shape": 0,
                "mask": 1,
                "lengths": [1],
                "surplus_bits": 1.0f64.to_bits(),
                "submitted": true,
                "slots": [0],
                "generations": [0]
            }],
            "submitted": true,
            "reason": null
        })
    }

    fn launch() -> Value {
        json!({
            "attempt": 1,
            "decision_id": 7,
            "role": "primary",
            "group": 0,
            "selected_graph": "decode4",
            "executed_graph": "decode4",
            "kind": "width_one",
            "sequence": 11, "round": 1, "step": 1, "stage": null, "mask": [0],
            "mask_bits": 1, "lengths": [1], "slots": [0], "generations": [0],
            "submitted": 1, "build": false
        })
    }

    fn outcome() -> Value {
        let mut row = launch();
        row["result"] = json!("success");
        row
    }

    fn queued_launch() -> Value {
        let mut row = launch();
        row["queued"] = json!(true);
        row
    }

    fn terminal() -> Value {
        let mut row = queued_launch();
        row["disposition"] = json!("retired");
        row["reason"] = json!("lane_ended");
        row
    }

    #[test]
    fn an_identical_graph_does_not_hide_a_changed_mask() {
        let mut pending = attempts::Attempts::default();
        pending.launch(launch()).unwrap();
        let mut wrong = outcome();
        wrong["mask"] = json!([1]);
        assert!(pending
            .outcome(&wrong)
            .unwrap_err()
            .to_string()
            .contains("mask"));
    }

    fn write_stream(dir: &Path, rank: u32, records: &[String]) -> PathBuf {
        let path = dir.join(format!("rank-{rank}.jsonl"));
        fs::write(&path, records.join("\n") + "\n").unwrap();
        path
    }

    fn valid_stream(dir: &Path, rank: u32) -> PathBuf {
        write_stream(
            dir,
            rank,
            &[
                envelope(0, "header", header(rank, 1)),
                envelope(1, "round_begin", json!({})),
                envelope(2, "wave_input", wave_input()),
                envelope(3, "wave_choice", wave_choice()),
                envelope(4, "launch", launch()),
                envelope(5, "outcome", outcome()),
                envelope(
                    6,
                    "round_finish",
                    json!({"success": true, "census_minute": null}),
                ),
                envelope(
                    7,
                    "end",
                    json!({"records_before_end": 7, "rounds": 1, "event_ns": 0}),
                ),
            ],
        )
    }

    #[test]
    fn replays_a_recorded_decision() {
        let dir = temp_dir("ok");
        valid_stream(&dir, 0);
        let report = replay(&dir, None, false).unwrap();
        assert_eq!(report.decisions, 1);
        assert_eq!(report.primary, 1);
        assert_eq!(report.shadow, 0);
        assert_eq!(report.outcomes, 1);
        let value = serde_json::to_value(&report).unwrap();
        assert!(
            value["streams"][0].get("retired").is_none(),
            "zero retirements stay out of the original JSON shape: {value}"
        );
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn recorded_curve_cannot_stand_in_for_missing_or_different_history() {
        let mut record: wave::WaveLaneRecord = serde_json::from_value(lane()).unwrap();
        record.forecast_bits[0] = 0.0f64.to_bits();
        let err = lane_curves(&record, None, &[]).unwrap_err();
        assert!(err.to_string().contains("forecast_bits[0]"));
        record.survival_profile = None;
        let err = lane_curves(&record, None, &[]).unwrap_err();
        assert!(err.to_string().contains("missing raw survival profile"));
    }

    #[test]
    fn missing_terminal_is_reported_separately_from_a_matching_choice() {
        let dir = temp_dir("pending-successor");
        let mut rows = [
            envelope(0, "header", header(0, 1)),
            envelope(1, "wave_input", wave_input()),
            envelope(2, "wave_choice", wave_choice()),
            envelope(3, "launch", launch()),
            envelope(
                4,
                "end",
                json!({"records_before_end": 4, "rounds": 0, "event_ns": 0}),
            ),
        ];
        write_stream(&dir, 0, &rows);
        assert!(format!("{:#}", replay(&dir, None, true).unwrap_err()).contains("no terminal"));
        let err = replay_with_outcome_policy(&dir, None, true, true).unwrap_err();
        assert!(format!("{err:#}").contains("non-queued launch 1"));
        let mut successor = launch();
        successor["queued"] = json!(true);
        rows[3] = envelope(3, "launch", successor);
        write_stream(&dir, 0, &rows);
        let report = replay_with_outcome_policy(&dir, None, true, true).unwrap();
        assert_eq!(report.decisions, 1);
        assert_eq!(report.outcomes, 0);
        assert_eq!(report.streams[0].open_attempts, [1]);
        fs::remove_dir_all(dir).unwrap();
    }

    fn terminated_stream(dir: &Path, launch_row: Value, terminal_row: Value) -> PathBuf {
        write_stream(
            dir,
            0,
            &[
                envelope(0, "header", header(0, 1)),
                envelope(1, "wave_input", wave_input()),
                envelope(2, "wave_choice", wave_choice()),
                envelope(3, "launch", launch_row),
                envelope(4, "terminal", terminal_row),
                envelope(
                    5,
                    "end",
                    json!({"records_before_end": 5, "rounds": 0, "event_ns": 0}),
                ),
            ],
        )
    }

    #[test]
    fn a_recorded_retirement_closes_a_queued_launch_without_an_outcome() {
        let dir = temp_dir("recorded-retirement");
        let path = terminated_stream(&dir, queued_launch(), terminal());
        let report = replay(&path, None, false).unwrap();
        assert_eq!(report.decisions, 1);
        assert_eq!(report.outcomes, 0);
        assert!(report.streams[0].open_attempts.is_empty());
        assert_eq!(report.streams[0].retired, 1);
        assert!(
            report.classification.contains("factual retirements"),
            "{}",
            report.classification
        );
        let value = serde_json::to_value(&report).unwrap();
        assert_eq!(
            value["streams"][0]["retired"], 1,
            "a capture with terminal rows enumerates the count: {value}"
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_retirement_must_match_its_launch_and_carry_no_outcome_fields() {
        let dir = temp_dir("bad-retirement");
        let mut changed = terminal();
        changed["mask"] = json!([1]);
        let path = terminated_stream(&dir, queued_launch(), changed);
        let error = format!("{:#}", replay(&path, None, false).unwrap_err());
        assert!(error.contains("changed launch mask"), "{error}");

        let mut yield_row = terminal();
        yield_row["lanes"] = json!([]);
        let path = terminated_stream(&dir, queued_launch(), yield_row);
        let error = format!("{:#}", replay(&path, None, false).unwrap_err());
        assert!(error.contains("outcome field lanes"), "{error}");

        let mut result = terminal();
        result["result"] = json!("success");
        let path = terminated_stream(&dir, queued_launch(), result);
        let error = format!("{:#}", replay(&path, None, false).unwrap_err());
        assert!(error.contains("outcome field result"), "{error}");

        let mut disposition = terminal();
        disposition["disposition"] = json!("success");
        let path = terminated_stream(&dir, queued_launch(), disposition);
        let error = format!("{:#}", replay(&path, None, false).unwrap_err());
        assert!(error.contains("not retired"), "{error}");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_retirement_needs_an_open_queued_launch() {
        let dir = temp_dir("retirement-owner");
        let path = terminated_stream(&dir, launch(), terminal());
        let error = format!("{:#}", replay(&path, None, false).unwrap_err());
        assert!(error.contains("non-queued launch"), "{error}");

        write_stream(
            &dir,
            0,
            &[
                envelope(0, "header", header(0, 1)),
                envelope(1, "wave_input", wave_input()),
                envelope(2, "wave_choice", wave_choice()),
                envelope(3, "terminal", terminal()),
                envelope(
                    4,
                    "end",
                    json!({"records_before_end": 4, "rounds": 0, "event_ns": 0}),
                ),
            ],
        );
        let error = format!("{:#}", replay(&dir, None, false).unwrap_err());
        assert!(error.contains("has no open launch"), "{error}");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_duplicate_terminal_is_rejected() {
        let dir = temp_dir("duplicate-retirement");
        write_stream(
            &dir,
            0,
            &[
                envelope(0, "header", header(0, 1)),
                envelope(1, "wave_input", wave_input()),
                envelope(2, "wave_choice", wave_choice()),
                envelope(3, "launch", queued_launch()),
                envelope(4, "terminal", terminal()),
                envelope(5, "terminal", terminal()),
                envelope(
                    6,
                    "end",
                    json!({"records_before_end": 6, "rounds": 0, "event_ns": 0}),
                ),
            ],
        );
        let error = format!("{:#}", replay(&dir, None, false).unwrap_err());
        assert!(
            error.contains("terminal 1 has no open launch"),
            "the second retirement has no owner: {error}"
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn rejects_empty_missing_header_and_unknown_kind() {
        let dir = temp_dir("empty");
        assert!(replay(&dir, None, false).is_err());
        let path = dir.join("rank-0.jsonl");
        fs::write(&path, "").unwrap();
        assert!(replay(&path, None, false).is_err());
        let path = write_stream(
            &dir,
            0,
            &[
                envelope(0, "header", header(0, 1)),
                envelope(1, "mystery", json!({})),
                envelope(
                    2,
                    "end",
                    json!({"records_before_end": 2, "rounds": 0, "event_ns": 0}),
                ),
            ],
        );
        assert!(replay(&path, None, false).is_err());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn rejects_a_gap_a_missing_end_and_a_missing_choice() {
        let dir = temp_dir("gaps");
        let path = write_stream(
            &dir,
            0,
            &[
                envelope(0, "header", header(0, 1)),
                envelope(2, "round_begin", json!({})),
                envelope(
                    3,
                    "end",
                    json!({"records_before_end": 3, "rounds": 0, "event_ns": 0}),
                ),
            ],
        );
        assert!(replay(&path, None, false).is_err());
        let path = write_stream(
            &dir,
            0,
            &[
                envelope(0, "header", header(0, 1)),
                envelope(1, "round_begin", json!({})),
                envelope(2, "wave_input", wave_input()),
                envelope(
                    3,
                    "end",
                    json!({"records_before_end": 3, "rounds": 0, "event_ns": 0}),
                ),
            ],
        );
        assert!(replay(&path, None, false).is_err());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn rejects_a_wrong_route_label_even_when_the_choice_matches_it() {
        let dir = temp_dir("route");
        let mut input = wave_input();
        input["route"] = json!("wide");
        let mut choice = wave_choice();
        choice["route"] = json!("wide");
        let path = write_stream(
            &dir,
            0,
            &[
                envelope(0, "header", header(0, 1)),
                envelope(1, "wave_input", input),
                envelope(2, "wave_choice", choice),
                envelope(3, "outcome", outcome()),
                envelope(
                    4,
                    "end",
                    json!({"records_before_end": 4, "rounds": 0, "event_ns": 0}),
                ),
            ],
        );
        let error = format!("{:#}", replay(&path, None, false).unwrap_err());
        assert!(error.contains("gate facts route"), "{error}");
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn rejects_a_divergent_selected_group() {
        let dir = temp_dir("divergent");
        let mut choice = wave_choice();
        choice["groups"][0]["lengths"] = json!([2]);
        let path = write_stream(
            &dir,
            0,
            &[
                envelope(0, "header", header(0, 1)),
                envelope(1, "wave_input", wave_input()),
                envelope(2, "wave_choice", choice),
                envelope(3, "outcome", outcome()),
                envelope(
                    4,
                    "end",
                    json!({"records_before_end": 4, "rounds": 0, "event_ns": 0}),
                ),
            ],
        );
        let error = format!("{:#}", replay(&path, None, false).unwrap_err());
        assert!(error.contains("selector chose"), "{error}");
        let _ = fs::remove_dir_all(dir);
    }

    /// `seeded_from` is a selector input: a rung priced from its neighbour
    /// never unlocks the dense complement (`round::consider_packed_shape`).
    /// Four one-token lanes, a measured B1 rung at 150 µs and a B2 rung seeded
    /// from it. Read as B2's own measurement, the same wall would let B2 demote
    /// lanes and the selector picks a different partition. The recorded seeded
    /// decision must replay, and the same record without its seed must not.
    #[test]
    fn a_seeded_rung_replays_only_with_its_seed() {
        let mut header = header(0, 1);
        header["catalogue"] = json!([
            {"name": "speculative4x1", "batch": 4, "drafts": 0, "width": 1, "packed": 4,
             "device_prefix": false},
            {"name": "packed-speculative1x8-drafts7-tokens8", "batch": 1, "drafts": 7,
             "width": 8, "packed": 8, "device_prefix": true},
            {"name": "packed-speculative2x8-drafts7-tokens16", "batch": 2, "drafts": 7,
             "width": 8, "packed": 16, "device_prefix": true}
        ]);
        let header: HeaderData = serde_json::from_value(header).unwrap();
        let mut input = wave_input();
        input["routing"]["live_lanes"] = json!(4);
        input["lanes"] = json!((0..4)
            .map(|position| {
                let mut lane = lane();
                lane["position"] = json!(position);
                lane["slot"] = json!(position);
                lane
            })
            .collect::<Vec<_>>());
        input["shapes"] = json!([
            {"index": 0, "launchable": true, "reject_reason": null, "measured_us": 10_000,
             "samples": 3},
            {"index": 1, "launchable": true, "reject_reason": null, "measured_us": 150,
             "samples": 3},
            {"index": 2, "launchable": true, "reject_reason": null, "measured_us": 150,
             "samples": 0, "seeded_from": 1}
        ]);
        input["dense"] = json!([0, 30, 50, 120, 400]
            .iter()
            .enumerate()
            .map(|(lanes, us)| json!({
                "lanes": lanes,
                "us": (lanes > 0).then_some(us),
                "source": if lanes > 0 { "measured" } else { "none" },
                "window": null
            }))
            .collect::<Vec<_>>());
        let seeded: WaveInputRecord = serde_json::from_value(input.clone()).unwrap();
        validate_wave_input(&header, &seeded).unwrap();

        // Record what the writer would: the selector's plan on the seeded input.
        let curves = seeded
            .lanes
            .iter()
            .map(|lane| lane_curves(lane, None, &[]).unwrap())
            .collect::<Vec<_>>();
        let lanes: Vec<WaveLane<'_>> = seeded
            .lanes
            .iter()
            .zip(&curves)
            .map(|(lane, curves)| WaveLane {
                ceiling: lane.ceiling,
                forecast: &curves[0],
                survival: &curves[1],
                skipped: lane.skipped,
                width_one: lane.width_one,
                speculable: lane.speculable,
            })
            .collect();
        let shapes: Vec<WaveShape> = header
            .catalogue
            .iter()
            .zip(&seeded.shapes)
            .map(|(graph, shape)| WaveShape {
                batch: graph.batch,
                width: graph.width,
                packed: graph.packed,
                drafts: graph.drafts,
                device_prefix: graph.device_prefix,
                measured_us: shape.measured_us,
                samples: shape.samples,
                seeded_from: shape.seeded_from,
            })
            .collect();
        let plan = wave::decide(
            wave::route(false, false, false),
            &WaveInput {
                pricing: None,
                lanes: &lanes,
                shapes: &shapes,
                dense_us: &[None, Some(30), Some(50), Some(120), Some(400)],
                allow_dense_complement: true,
                alpha: 1.0,
                output_token_value: 64.0,
                decode_age_price: 0.1,
                force_after: 8,
            },
            0,
        )
        .expect("a complete partition");
        let choice: WaveChoiceRecord = serde_json::from_value(json!({
            "decision_id": 7,
            "role": "primary",
            "site": "plan",
            "route": "round",
            "generation": 0,
            "step": null,
            "groups": plan.groups.iter().enumerate().map(|(ordinal, group)| {
                let kind = match group.kind {
                    GroupKind::Dense => "dense",
                    GroupKind::WidthOne => "width_one",
                    GroupKind::Packed => "packed",
                };
                let lanes: Vec<usize> = (0..4).filter(|&lane| group.mask.contains(lane)).collect();
                json!({
                    "ordinal": ordinal,
                    "kind": kind,
                    "shape": group.shape,
                    "mask": group.mask,
                    "lengths": group.lengths,
                    "surplus_bits": group.surplus.to_bits(),
                    "submitted": kind != "dense",
                    "slots": lanes,
                    "generations": vec![0; lanes.len()]
                })
            }).collect::<Vec<_>>(),
            "submitted": true,
            "reason": null
        }))
        .unwrap();
        replay_wave_decision(&header, &seeded, &choice, true).unwrap();

        let mut unseeded = input;
        unseeded["shapes"][2]["seeded_from"] = Value::Null;
        let unseeded: WaveInputRecord = serde_json::from_value(unseeded).unwrap();
        let error = format!(
            "{:#}",
            replay_wave_decision(&header, &unseeded, &choice, true).unwrap_err()
        );
        assert!(error.contains("selector chose"), "{error}");
    }

    #[test]
    fn rejects_a_decision_that_is_only_a_label() {
        let dir = temp_dir("label");
        let path = write_stream(
            &dir,
            0,
            &[
                envelope(0, "header", header(0, 1)),
                envelope(
                    1,
                    "wave_input",
                    json!({"decision_id": 1, "role": "primary"}),
                ),
                envelope(2, "wave_choice", wave_choice()),
                envelope(
                    3,
                    "end",
                    json!({"records_before_end": 3, "rounds": 0, "event_ns": 0}),
                ),
            ],
        );
        assert!(replay(&path, None, false).is_err());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn rejects_rank_metadata_that_disagrees_with_its_file() {
        let dir = temp_dir("rank");
        write_stream(
            &dir,
            1,
            &[
                envelope(0, "header", header(0, 2)),
                envelope(
                    1,
                    "end",
                    json!({"records_before_end": 1, "rounds": 0, "event_ns": 0}),
                ),
            ],
        );
        assert!(replay(&dir, None, false).is_err());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn rejects_a_missing_last_rank_and_a_lone_world_file() {
        let dir = temp_dir("missing-rank");
        write_stream(
            &dir,
            0,
            &[
                envelope(0, "header", header(0, 2)),
                envelope(1, "round_begin", json!({})),
                envelope(2, "wave_input", wave_input()),
                envelope(3, "wave_choice", wave_choice()),
                envelope(4, "launch", launch()),
                envelope(5, "outcome", outcome()),
                envelope(
                    6,
                    "round_finish",
                    json!({"success": true, "census_minute": null}),
                ),
                envelope(
                    7,
                    "end",
                    json!({"records_before_end": 7, "rounds": 1, "event_ns": 0}),
                ),
            ],
        );
        let error = format!("{:#}", replay(&dir, None, false).unwrap_err());
        assert!(error.contains("rank stream"), "{error}");
        let path = dir.join("rank-0.jsonl");
        assert!(replay(&path, None, true).is_err());
        // An explicit rank is the targeted, deliberately partial form.
        assert!(replay(&path, Some(0), false).is_ok());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn rejects_mixed_boot_identity_across_ranks() {
        let dir = temp_dir("mixed-boot");
        write_stream(
            &dir,
            0,
            &[
                envelope(0, "header", header(0, 2)),
                envelope(
                    1,
                    "end",
                    json!({"records_before_end": 1, "rounds": 0, "event_ns": 0}),
                ),
            ],
        );
        let mut other = header(1, 2);
        other["boot_id"] = json!("other-boot");
        write_stream(
            &dir,
            1,
            &[
                envelope(0, "header", other),
                envelope(
                    1,
                    "end",
                    json!({"records_before_end": 1, "rounds": 0, "event_ns": 0}),
                ),
            ],
        );
        let error = format!("{:#}", replay(&dir, None, true).unwrap_err());
        assert!(error.contains("identity differs"), "{error}");
        let _ = fs::remove_dir_all(dir);
    }

    fn write_tp_pair(dir: &Path, executed: &str) -> (PathBuf, PathBuf) {
        let leader = write_stream(
            dir,
            0,
            &[
                envelope(0, "header", header(0, 2)),
                envelope(1, "wave_input", wave_input()),
                envelope(2, "wave_choice", wave_choice()),
                envelope(
                    3,
                    "end",
                    json!({"records_before_end": 3, "rounds": 0, "event_ns": 0}),
                ),
            ],
        );
        let mut launch = launch();
        launch["selected_graph"] = json!("decode4");
        launch["executed_graph"] = json!(executed);
        let mut outcome = outcome();
        outcome["selected_graph"] = json!("decode4");
        outcome["executed_graph"] = json!(executed);
        let follower = write_stream(
            dir,
            1,
            &[
                envelope(0, "header", header(1, 2)),
                envelope(1, "launch", launch),
                envelope(2, "outcome", outcome),
                envelope(
                    3,
                    "end",
                    json!({"records_before_end": 3, "rounds": 0, "event_ns": 0}),
                ),
            ],
        );
        (leader, follower)
    }

    #[test]
    fn a_follower_executes_the_leaders_decision_and_a_changed_group_fails() {
        let dir = temp_dir("tp-link");
        write_tp_pair(&dir, "decode4");
        let report = replay(&dir, None, true).unwrap();
        assert_eq!(report.decisions, 1);
        assert_eq!(report.partial_links, 0);
        let _ = fs::remove_dir_all(&dir);

        let dir = temp_dir("tp-changed");
        let (leader, follower) = write_tp_pair(&dir, "decode4");
        // Both launch and outcome agree on a different selected graph; the
        // attempt checker accepts the redirect, but the leader's selected
        // group does not.
        let text = fs::read_to_string(&follower).unwrap();
        let changed = text
            .lines()
            .map(|line| {
                let mut row: Value = serde_json::from_str(line).unwrap();
                if row["kind"] == "launch" || row["kind"] == "outcome" {
                    row["data"]["selected_graph"] = json!("decode3");
                }
                row.to_string()
            })
            .collect::<Vec<_>>()
            .join("\n")
            + "\n";
        fs::write(&follower, changed).unwrap();
        let error = format!("{:#}", replay(&dir, None, false).unwrap_err());
        assert!(error.contains("selected_graph"), "{error}");
        let _ = fs::remove_dir_all(&dir);
        let _ = leader;
    }

    #[test]
    fn a_lone_follower_file_is_partial_and_never_an_all_ranks_pass() {
        let dir = temp_dir("tp-partial");
        let path = write_stream(
            &dir,
            1,
            &[
                envelope(0, "header", header(1, 2)),
                envelope(1, "launch", launch()),
                envelope(2, "outcome", outcome()),
                envelope(
                    3,
                    "end",
                    json!({"records_before_end": 3, "rounds": 0, "event_ns": 0}),
                ),
            ],
        );
        let report = replay(&path, Some(1), false).unwrap();
        assert_eq!(report.decisions, 0);
        assert_eq!(report.partial_links, 1);
        assert!(report.classification.contains("partial"));
        assert!(replay(&path, None, true).is_err());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn a_shadow_choice_is_never_an_executed_choice() {
        let dir = temp_dir("tp-shadow");
        let mut input = wave_input();
        input["role"] = json!("shadow");
        let mut choice = wave_choice();
        choice["role"] = json!("shadow");
        let mut launch = launch();
        launch["role"] = json!("shadow");
        let mut outcome = outcome();
        outcome["role"] = json!("shadow");
        write_stream(
            &dir,
            0,
            &[
                envelope(0, "header", header(0, 2)),
                envelope(1, "wave_input", input),
                envelope(2, "wave_choice", choice),
                envelope(
                    3,
                    "end",
                    json!({"records_before_end": 3, "rounds": 0, "event_ns": 0}),
                ),
            ],
        );
        write_stream(
            &dir,
            1,
            &[
                envelope(0, "header", header(1, 2)),
                envelope(1, "launch", launch),
                envelope(2, "outcome", outcome),
                envelope(
                    3,
                    "end",
                    json!({"records_before_end": 3, "rounds": 0, "event_ns": 0}),
                ),
            ],
        );
        let error = format!("{:#}", replay(&dir, None, false).unwrap_err());
        assert!(error.contains("shadow decision"), "{error}");
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn streaming_fast_envelope_matches_reordered_dom_and_preserves_error_precedence() {
        // 1. Reordered JSON keys (`data` before `kind`, exercising DOM fallback)
        //    must yield the exact same ReplayReport fields as standard key order
        //    (streaming fast path).
        let dir_fast = temp_dir("pr37-fast");
        let dir_dom = temp_dir("pr37-dom");
        let events: Vec<(u64, &str, Value)> = vec![
            (0, "header", header(0, 1)),
            (1, "round_begin", json!({"round": 1})),
            (2, "wave_input", wave_input()),
            (3, "wave_choice", wave_choice()),
            (4, "stage", json!({"graph": "decode4"})),
            (5, "launch", launch()),
            (6, "outcome", outcome()),
            (7, "launch", {
                let mut l = queued_launch();
                l["attempt"] = json!(2);
                l
            }),
            (8, "terminal", {
                let mut t = terminal();
                t["attempt"] = json!(2);
                t
            }),
            (
                9,
                "round_finish",
                json!({"success": true, "census_minute": null}),
            ),
            (
                10,
                "end",
                json!({"records_before_end": 10, "rounds": 1, "event_ns": 100}),
            ),
        ];
        let fast_rows: Vec<String> = events
            .iter()
            .map(|(seq, kind, data)| envelope(*seq, kind, data.clone()))
            .collect();
        let dom_rows: Vec<String> = events
            .iter()
            .map(|(seq, kind, data)| {
                format!(
                    "{{\"data\":{},\"kind\":{},\"seq\":{seq},\"elapsed_ns\":0}}",
                    serde_json::to_string(data).unwrap(),
                    serde_json::to_string(kind).unwrap()
                )
            })
            .collect();
        write_stream(&dir_fast, 0, &fast_rows);
        write_stream(&dir_dom, 0, &dom_rows);

        let mut r_fast = replay(&dir_fast, None, false).unwrap();
        let mut r_dom = replay(&dir_dom, None, false).unwrap();
        r_fast.streams[0].path = PathBuf::from("rank-0.jsonl");
        r_dom.streams[0].path = PathBuf::from("rank-0.jsonl");
        assert_eq!(
            serde_json::to_string(&r_fast).unwrap(),
            serde_json::to_string(&r_dom).unwrap()
        );
        assert_eq!(r_fast.streams[0].retired, 1);

        // 2. Missing required `stage` key (vs explicit `null`) falls back cleanly
        //    and reports `launch 1 has no stage`.
        let dir_miss = temp_dir("pr37-missing-stage");
        let mut bad_launch = launch();
        bad_launch.as_object_mut().unwrap().remove("stage");
        write_stream(
            &dir_miss,
            0,
            &[
                envelope(0, "header", header(0, 1)),
                envelope(1, "round_begin", json!({"round": 1})),
                envelope(2, "wave_input", wave_input()),
                envelope(3, "wave_choice", wave_choice()),
                envelope(4, "launch", bad_launch),
                envelope(5, "outcome", outcome()),
                envelope(
                    6,
                    "end",
                    json!({"records_before_end": 6, "rounds": 1, "event_ns": 0}),
                ),
            ],
        );
        let err = format!("{:#}", replay(&dir_miss, None, false).unwrap_err());
        assert!(err.contains("launch 1 has no stage"), "{err}");

        // 3. Missing `census_minute` on `round_finish` (vs explicit `null`)
        //    also falls back cleanly and reports `round_finish.census_minute missing`.
        let dir_rf = temp_dir("pr37-missing-census");
        write_stream(
            &dir_rf,
            0,
            &[
                envelope(0, "header", header(0, 1)),
                envelope(1, "round_begin", json!({"round": 1})),
                envelope(2, "round_finish", json!({"success": true})),
                envelope(
                    3,
                    "end",
                    json!({"records_before_end": 3, "rounds": 1, "event_ns": 0}),
                ),
            ],
        );
        let rf_err = format!("{:#}", replay(&dir_rf, None, false).unwrap_err());
        assert!(
            rf_err.contains("round_finish.census_minute missing"),
            "{rf_err}"
        );

        let _ = fs::remove_dir_all(dir_fast);
        let _ = fs::remove_dir_all(dir_dom);
        let _ = fs::remove_dir_all(dir_miss);
        let _ = fs::remove_dir_all(dir_rf);
    }
}
