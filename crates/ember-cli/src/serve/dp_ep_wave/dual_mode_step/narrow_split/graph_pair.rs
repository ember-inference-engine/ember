//! Narrow-split helper routines and peer-safe two-entry chained graph-pair
//! launch orchestration (`B7-60`).
//!
//! Moves eight acyclic helpers out of `narrow_split.rs` to keep the parent file
//! well below the 5,000-line cap, and implements the two-entry LaunchGate
//! protocol (`[AMEND-B7-60-3]`–`[AMEND-B7-60-7]`):
//! 1. **Entry 1 (proposal placeholder):** every eligible rank enters the world
//!    `LaunchGate` with `proposal_name` and `peer = is_peer_exec(prop_exec)`,
//!    consumes one-shot `timeline_launch.take()`, and submits **no**
//!    `cuGraphLaunch` and records **no** events.
//! 2. **Inter-entry event arming:** `arm_spec_launch_events()` runs strictly
//!    after Entry 1 returns and before Entry 2, storing `(begin, end)` in the
//!    caller's `launch_events` slot so Entry 1 can never clear it.
//! 3. **Entry 2 (verify pair launch):** every eligible rank enters the world
//!    `LaunchGate` with `verify_name` and `peer = prop.peer_bind || verify.peer_bind`,
//!    submitting either `[parent_exec]` (fused) or `[prop_exec, verify_exec]`
//!    (rank-local fallback) in order under one peer-copy epoch and one event
//!    window. Partial second-launch failures drain an armed proposal Engram
//!    ticket on the stream (`#3042`) instead of aborting underneath a live
//!    consumer.

use anyhow::Result;

use super::{NarrowOwnedRow, NarrowStageMeta, INLINE_NARROW_VERIFIERS};
use crate::dual_mode::runtime::NarrowStepOutcome;
use crate::mtp_serve::NamedSpecGraph;
use crate::serve::Serving;

/// Drain any owned lane IDs cancelled post-barrier on a prior round (e.g.
/// client TCP hang-up inside `publish_mtp_round`) into `outcomes` as
/// `finished: true` so peer ranks release their `LiveMirror`s leak-free.
pub(in super::super) fn append_deferred_retired_outcomes(
    deferred: &mut Vec<u64>,
    outcomes: &mut Vec<NarrowStepOutcome>,
) {
    for retired_id in deferred.drain(..) {
        if !outcomes.iter().any(|o| o.lane_id == retired_id) {
            outcomes.push(NarrowStepOutcome {
                lane_id: retired_id,
                accepted_tokens: 0,
                new_pending_token: None,
                finished: true,
                newly_completed_blocks: Vec::new(),
                spec_offered: 0,
                spec_accepted: 0,
            });
        }
    }
}

/// Compute the next narrow speculative `submission_sequence`, strictly greater
/// than both `submission` and every owned cohort lane's `last_sequence`
/// (exact parity with Wide's [`crate::serve::wave_plan::spec_wave_sequence`]).
///
/// Prevents `submission sequence N did not advance past N` after a trailing
/// prompt-end `snapshot*` or exact-resume rung sets `sidecar.lane.last_sequence`
/// ahead of `Serving::submission`.
#[inline]
pub(super) fn narrow_spec_wave_sequence(submission: i64, owned: &[NarrowOwnedRow]) -> i64 {
    crate::serve::wave_plan::next_wave_sequence(
        submission,
        owned.iter().filter_map(|row| row.last_sequence).max(),
    )
}

/// Maximum per-lane token positions (`1..=D+1`) that constrained narrow DSML
/// masking can evaluate against `packed_grammar_drafts` (which holds `D`
/// proposal drafts per row). Unmasked/neutral rows still neutralize the full
/// `layout.width` (`D + 1 + E`) stride via `ResidentRow::AllOnes`.
#[must_use]
pub(in super::super) fn narrow_mask_positions(verify: &NamedSpecGraph, submitted: usize) -> usize {
    verify
        .graph
        .lane_limit()
        .min(
            verify
                .graph
                .packed
                .saturating_sub(submitted.saturating_sub(1)),
        )
        .max(1)
}

/// Causal lower bound on packed verification tokens: one pending token per
/// submitted lane plus one first draft token for every lane whose ceiling
/// permits drafting (`desired_tokens > 1`), matching Wide's
/// `DpEpSplitRankProposal::first_draft_floor`.
#[must_use]
pub(super) fn narrow_first_draft_floor(stage_meta: &[NarrowStageMeta]) -> usize {
    stage_meta.len() + stage_meta.iter().filter(|d| d.desired_tokens > 1).count()
}

/// Restrict `verifiers` (sorted ascending by `packed`) to the reachable suffix
/// `packed >= floor || packed == max_packed` so Narrow never wastes calibration
/// probes on degenerate `P = B + 1` rungs on multi-lane draft waves and unlocks
/// pre-barrier parallel DSML mask publishing across C4–C32.
#[must_use]
pub(in super::super) fn narrow_reachable_verifiers(
    verifiers: &[NamedSpecGraph],
    floor: usize,
) -> &[NamedSpecGraph] {
    let Some(last) = verifiers.last() else {
        return verifiers;
    };
    let max_packed = last.graph.packed;
    let start = verifiers
        .iter()
        .position(|v| v.graph.packed >= floor || v.graph.packed == max_packed)
        .unwrap_or(verifiers.len().saturating_sub(1));
    &verifiers[start..]
}

/// Paired narrow verifiers share `(B, W, D)` and are sorted ascending by
/// `packed`. When both ends of the reachable suffix yield the exact same
/// reachable mask depth (e.g. `B = 4..32` on U245 / N32P256 once `first_draft_floor`
/// prunes `P = B + 1`), all `W` ranks can publish packed DSML masks before the
/// midpoint verifier barrier; when a narrower reachable rung clamps depth
/// (e.g. `B = 1` `P = 2/4` or `B = 2` `P = 7`), ranks wait for the agreed
/// verifier and publish only the clamped prefix.
#[must_use]
pub(in super::super) fn narrow_common_mask_positions(
    verifiers: &[NamedSpecGraph],
    submitted: usize,
    max_lane_ceiling: usize,
) -> Option<usize> {
    let first = verifiers.first()?;
    let last = verifiers.last()?;
    let cap = max_lane_ceiling.max(1);
    let first_pos = narrow_mask_positions(first, submitted).min(cap);
    let last_pos = narrow_mask_positions(last, submitted).min(cap);
    (first_pos == last_pos).then_some(first_pos)
}

/// Whether a follower rank (`!is_leader`) may skip the midpoint GPU
/// `cuStreamSynchronize` between `narrow-packed-proposal` and
/// `narrow-packed-verify`.
///
/// Sound iff:
/// - not the leader (Rank 0 must sync Phase 1 to read `proposal_confidence`),
/// - unmasked (`bypass_midpoint`: followers do not read `packed_drafts`),
/// - capture is off, and
/// - at most one phase consumes an Engram mailbox frame (never holding two
///   simultaneous Engram tickets across `proposal` and `verify`).
#[must_use]
pub(in super::super) fn narrow_follower_skips_midpoint_sync(
    is_leader: bool,
    bypass_midpoint: bool,
    capture_active: bool,
    prop_engram_armed: bool,
    any_verify_consumes_engram: bool,
) -> bool {
    if is_leader || !bypass_midpoint || capture_active {
        return false;
    }
    !(prop_engram_armed && any_verify_consumes_engram)
}

/// Borrow `verifiers` as `&[&NamedSpecGraph]` on the stack for typical ladders
/// (`<= 16` verifiers), falling back to a heap `Vec` only for wider ladders.
pub(super) fn with_narrow_verifier_refs<'a, R>(
    verifiers: &'a [NamedSpecGraph],
    f: impl FnOnce(&[&'a NamedSpecGraph]) -> R,
) -> R {
    let Some(first) = verifiers.first() else {
        return f(&[]);
    };
    if verifiers.len() <= INLINE_NARROW_VERIFIERS {
        let mut stack = [first; INLINE_NARROW_VERIFIERS];
        for (dst, src) in stack.iter_mut().zip(verifiers.iter()) {
            *dst = src;
        }
        f(&stack[..verifiers.len()])
    } else {
        let heap: Vec<&'a NamedSpecGraph> = verifiers.iter().collect();
        f(&heap)
    }
}

/// Arguments for a chained narrow-split proposal -> verify pair launch.
#[derive(Clone, Copy, Debug)]
pub(in super::super) struct PairRequest<'a> {
    pub(in super::super) prop_exec: u64,
    pub(in super::super) prop_name: &'a str,
    pub(in super::super) verify_exec: u64,
    pub(in super::super) verify_name: &'a str,
    pub(in super::super) prop_engram: usize,
    pub(in super::super) prop_live: usize,
    pub(in super::super) verify_engram: usize,
    pub(in super::super) verify_live: usize,
}

/// Outcome of attempting a chained narrow-split pair launch.
#[derive(Debug)]
pub(in super::super) enum ChainedPairOutcome<T> {
    /// Pair is excluded by a world-uniform predicate (e.g. both-Engram,
    /// speculative-twin boot, or mixed local/collective gating); no gate entry
    /// or arming has occurred and the caller executes the base two-launch path.
    NotEligible,
    /// Both Entry 1 (proposal placeholder) and Entry 2 (fused parent or
    /// two-child fallback) completed cleanly. Holds the armed Engram ticket
    /// (if either phase consumed Engram).
    Launched(T),
}

impl Serving {
    /// World-uniform eligibility predicate for chained narrow-split pair
    /// fusion (`[AMEND-B7-60-3]` / `[AMEND-B7-60-5]`).
    ///
    /// Never inspects rank-local runtime tickets or parent-build outcomes:
    /// - excludes speculative-twin boots (`!deterministic && !dp_ep_world`)
    ///   where `retain_template == true` owns `CUgraph` templates;
    /// - excludes pairs where **both** signed graph names consume Engram
    ///   (`session.engram_ready_graphs`, preserving the midpoint sync);
    /// - excludes mixed rank-local/collective pairs under DP-EP.
    pub(super) fn is_chained_narrow_pair_eligible(
        &self,
        prop_name: &str,
        verify_name: &str,
    ) -> bool {
        let dp_ep = self.is_dp_ep_world();
        if !self.deterministic && !dp_ep {
            return false;
        }
        if self.engram_consumes(prop_name) && self.engram_consumes(verify_name) {
            return false;
        }
        if dp_ep
            && self.is_dp_ep_collective_graph(prop_name)
                != self.is_dp_ep_collective_graph(verify_name)
        {
            return false;
        }
        true
    }

    /// Entry 1 of the peer-safe two-entry pair protocol: proposal placeholder
    /// gate entry mirroring `Serving::launch_inner` prechecks and SIM4 seam
    /// without recording events or calling `cuGraphLaunch`.
    fn launch_chained_narrow_placeholder(&self, prop_exec: u64, prop_name: &str) -> Result<()> {
        // One-shot mirror of `launch_inner`: discard any pre-existing armed
        // event pair; pair spec events are armed strictly AFTER Entry 1 returns.
        let _ = self.timeline_launch.take();
        if let Some(refusal) = crate::serve::admission::untagged_cohort_refusal(
            self.rank_world().as_deref(),
            self.generation,
        ) {
            return Err(refusal.into());
        }
        if self.is_dp_ep_world() && !self.is_dp_ep_collective_graph(prop_name) {
            return Ok(());
        }
        let fingerprint = self
            .launch_fingerprint
            .unwrap_or_else(ember_cuda::BatchFingerprint::unshaped);
        let gate_label = self.launch_gate_graph.as_deref().unwrap_or(prop_name);
        let graph = self.gate_graph(gate_label);
        #[cfg(test)]
        if self.s.session.is_none() {
            if let Some(result) = crate::serve::sim4::gate_launch(self, fingerprint, graph) {
                if result.is_ok() {
                    self.acct_gate();
                }
                return result;
            }
            anyhow::bail!("a gated launch reached a CPU replay without a SIM4 hook");
        }
        let launched =
            self.s
                .cuda
                .graph_launch_gate_placeholder(prop_exec, self.stream, graph, fingerprint);
        if launched.is_ok() {
            self.acct_gate();
        }
        launched
    }

    /// Entry 2 of the peer-safe two-entry pair protocol: verify gate entry
    /// submitting either `[parent_exec]` (fused) or `[prop_exec, verify_exec]`
    /// (fallback) in order inside one peer-copy epoch and one event window.
    fn launch_chained_narrow_verify_entry(
        &self,
        execs: &[u64],
        verify_name: &str,
        submitted_count: &mut usize,
    ) -> Result<()> {
        *submitted_count = 0;
        let timeline_launch = self.timeline_launch.take();
        if let Some(refusal) = crate::serve::admission::untagged_cohort_refusal(
            self.rank_world().as_deref(),
            self.generation,
        ) {
            return Err(refusal.into());
        }
        if self.is_dp_ep_world() && !self.is_dp_ep_collective_graph(verify_name) {
            #[cfg(test)]
            if self.s.session.is_none() {
                if let Some(world) = self.rank_world() {
                    world.note_dp_ep_rank_local_launch(verify_name);
                }
                *submitted_count = execs.len();
                return Ok(());
            }
            let (begin, end) = timeline_launch.unzip();
            let mut events_ok = true;
            for (idx, &exec) in execs.iter().enumerate() {
                let b = if idx == 0 { begin } else { None };
                let e = if idx + 1 == execs.len() { end } else { None };
                let (gate_ns, ok) =
                    self.s
                        .cuda
                        .graph_launch_local_observed(exec, self.stream, b, e)?;
                *submitted_count += 1;
                events_ok &= ok;
                if idx == 0 && timeline_launch.is_some() {
                    self.timeline_gate_ns.set(gate_ns);
                }
            }
            if let Some(world) = self.rank_world() {
                world.note_dp_ep_rank_local_launch(verify_name);
            }
            if timeline_launch.is_some() {
                self.timeline_events_ok.set(events_ok);
            }
            return Ok(());
        }
        let fingerprint = self
            .launch_fingerprint
            .unwrap_or_else(ember_cuda::BatchFingerprint::unshaped);
        let gate_label = self.launch_gate_graph.as_deref().unwrap_or(verify_name);
        let graph = self.gate_graph(gate_label);
        #[cfg(test)]
        if self.s.session.is_none() {
            if let Some(result) = crate::serve::sim4::gate_launch(self, fingerprint, graph) {
                if result.is_ok() {
                    self.acct_gate();
                    *submitted_count = execs.len();
                }
                return result;
            }
            anyhow::bail!("a gated launch reached a CPU replay without a SIM4 hook");
        }
        let (begin, end) = timeline_launch.unzip();
        let launched = self
            .s
            .cuda
            .graph_launch_pair_observed(
                execs,
                self.stream,
                graph,
                fingerprint,
                begin,
                end,
                submitted_count,
            )
            .map(|(gate_ns, events_ok)| {
                if timeline_launch.is_some() {
                    self.timeline_gate_ns.set(gate_ns);
                    self.timeline_events_ok.set(events_ok);
                }
            });
        if launched.is_ok() {
            self.acct_gate();
        }
        launched
    }

    /// Execute the full chained narrow-split pair protocol (`[AMEND-B7-60-7]`):
    /// 1. world-uniform eligibility check (`NotEligible` before any arm/gate);
    /// 2. `graph_pair_exec` build + stream-ordered upload (failure falls back
    ///    rank-locally to `[prop_exec, verify_exec]` at Entry 2);
    /// 3. optional proposal-only Engram delivery arm + `EngramTicketGuard`;
    /// 4. Entry 1 proposal placeholder gate (no launch, no events);
    /// 5. inter-entry `arm_spec_launch_events()` stored in `launch_events`;
    /// 6. optional verify-only Engram delivery arm + `EngramTicketGuard`;
    /// 7. Entry 2 verify pair gate (`[parent]` or `[prop, verify]`);
    /// 8. on `Ok`, record Engram consumer (if armed) and return ticket guard;
    ///    on `Err`, clear `timeline_launch`/`launch_events` and either drain
    ///    any submitted stream consumer (`#3042`) or abort unsubmitted delivery.
    pub(super) fn launch_chained_narrow_pair(
        &mut self,
        seq: i64,
        req: &PairRequest<'_>,
        launch_events: &mut Option<(crate::serve::DenseEvent, crate::serve::DenseEvent)>,
    ) -> Result<ChainedPairOutcome<Option<crate::engram_delivery::EngramTicketGuard>>> {
        if !self.is_chained_narrow_pair_eligible(req.prop_name, req.verify_name)
            || (req.prop_engram > 0 && req.verify_engram > 0)
        {
            return Ok(ChainedPairOutcome::NotEligible);
        }

        // Build/upload parent BEFORE any Engram delivery arm, event arm, or
        // gate entry (`#115178` P2-2). Failure selects `[prop, verify]` at
        // Entry 2 rather than `NotEligible`, preserving identical two-entry
        // gate progression across ranks.
        let parent = self.s.session.as_ref().and_then(|session| {
            session
                .cuda
                .graph_pair_exec(req.prop_exec, req.verify_exec, self.stream, req.verify_name)
                .ok()
                .flatten()
        });
        let exec_buf = [parent.unwrap_or(req.prop_exec), req.verify_exec];
        let execs: &[u64] = if parent.is_some() {
            &exec_buf[..1]
        } else {
            &exec_buf[..2]
        };

        let mut prop_guard = if req.prop_engram > 0 {
            match self.begin_engram_delivery(req.prop_name, seq, req.prop_engram, req.prop_live) {
                Ok(generation) => generation.map(|g| {
                    self.engram_delivery
                        .as_ref()
                        .expect("a guarded launch owns a delivery")
                        .guard(g)
                }),
                Err(error) => {
                    if let Some(delivery) = self.engram_delivery.as_mut() {
                        delivery.abort();
                    }
                    return Err(error);
                }
            }
        } else {
            None
        };

        // Entry 1: proposal placeholder (no events armed yet).
        if let Err(error) = self
            .launch_chained_narrow_placeholder(req.prop_exec, req.prop_name)
            .inspect_err(|err| {
                crate::serve_log::err(format_args!(
                    "[  warn  ] graph launch path: rank={} graph={}: {err:#}",
                    self.rank, req.prop_name
                ));
            })
        {
            if prop_guard.is_some() {
                if let Some(delivery) = self.engram_delivery.as_mut() {
                    delivery.abort();
                }
                drop(prop_guard.take());
            }
            self.timeline_launch.set(None);
            *launch_events = None;
            return Err(error);
        }

        // Arm spec launch events strictly AFTER Entry 1 and BEFORE Entry 2
        // (`[AMEND-B7-60-7]`): Entry 1's `timeline_launch.take()` cannot clear
        // them, and Entry 2's `timeline_launch.take()` picks them up cleanly.
        *launch_events = self.arm_spec_launch_events();

        let mut verify_guard = if req.verify_engram > 0 {
            match self.begin_engram_delivery(
                req.verify_name,
                seq,
                req.verify_engram,
                req.verify_live,
            ) {
                Ok(generation) => generation.map(|g| {
                    self.engram_delivery
                        .as_ref()
                        .expect("a guarded launch owns a delivery")
                        .guard(g)
                }),
                Err(error) => {
                    if let Some(delivery) = self.engram_delivery.as_mut() {
                        delivery.abort();
                    }
                    self.timeline_launch.set(None);
                    *launch_events = None;
                    return Err(error);
                }
            }
        } else {
            None
        };

        // Entry 2: verify pair launch (fused parent or ordered fallback pair).
        let span = self.acct(crate::serve::RoundSpan::Launch);
        let mut submitted = 0usize;
        let launched = self
            .launch_chained_narrow_verify_entry(execs, req.verify_name, &mut submitted)
            .inspect_err(|err| {
                crate::serve_log::err(format_args!(
                    "[  warn  ] graph launch path: rank={} graph={}: {err:#}",
                    self.rank, req.verify_name
                ));
            });
        self.acct(span);

        match launched {
            Ok(()) => {
                let ticket = prop_guard.take().or_else(|| verify_guard.take());
                if ticket.is_some() {
                    if let Err(error) = self.record_engram_consumer() {
                        self.timeline_launch.set(None);
                        *launch_events = None;
                        self.drain_narrow_armed_proposal_ticket(ticket);
                        return Err(error);
                    }
                }
                Ok(ChainedPairOutcome::Launched(ticket))
            }
            Err(error) => {
                self.timeline_launch.set(None);
                *launch_events = None;
                let prop_armed = prop_guard.is_some();
                let armed = prop_guard.take().or_else(|| verify_guard.take());
                if let Some(ticket) = armed {
                    if should_drain_armed_engram_on_launch_error(prop_armed, submitted) {
                        // `#3042`: proposal-only Engram reached the stream
                        // (`submitted > 0` on partial 2-launch fallback); drain
                        // on stream instead of calling `delivery.abort()`.
                        self.drain_narrow_armed_proposal_ticket(Some(ticket));
                    } else {
                        // Either `submitted == 0`, or verify-only Engram failed
                        // before the verify graph launched (`submitted == 1`
                        // only submitted `prop`): abort delivery and drop the
                        // guard (base `launch_with_engram` error parity).
                        if let Some(delivery) = self.engram_delivery.as_mut() {
                            delivery.abort();
                        }
                        drop(ticket);
                    }
                }
                Err(error)
            }
        }
    }
}

/// Whether an armed Engram ticket must be stream-drained rather than aborted on
/// a chained Entry-2 launch error.
///
/// Only a proposal-only Engram ticket (`prop_armed == true`) with at least one
/// submitted graph (`submitted > 0`) has already entered the stream (`#3042`).
/// For verify-only Engram (`prop_armed == false`), a partial Entry-2 fallback
/// failure (`submitted == 1`) means only `prop` launched and `verify` never
/// reached the stream, so delivery must be aborted and the guard dropped.
#[inline]
fn should_drain_armed_engram_on_launch_error(prop_armed: bool, submitted: usize) -> bool {
    submitted > 0 && prop_armed
}

#[cfg(test)]
mod tests {
    use super::super::{run_chained_narrow_split, NarrowSplitPhaseOps};
    use super::*;
    use anyhow::bail;
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    #[derive(Default)]
    struct PairFakeOps {
        prop_engram: usize,
        verify_engram: usize,
        eligible: bool,
        fail_pair: bool,
        events: Vec<String>,
    }

    impl NarrowSplitPhaseOps for PairFakeOps {
        type EngramTicket = bool;

        fn ensure_built(&mut self, name: &str) -> Result<u64> {
            self.events.push(format!("build:{name}"));
            Ok(if name.contains("proposal") { 10 } else { 20 })
        }

        fn engram_extent(&mut self, name: &str, live_cap: usize) -> Result<(usize, usize)> {
            let rows = if name.contains("proposal") {
                self.prop_engram
            } else {
                self.verify_engram
            };
            self.events
                .push(format!("engram:{name}:{rows}:{}", rows.min(live_cap)));
            Ok((rows, rows.min(live_cap)))
        }

        fn neutralize_masks(&mut self, batch: usize) -> Result<()> {
            self.events.push(format!("neutral:{batch}"));
            Ok(())
        }

        fn launch_chained_pair(
            &mut self,
            req: &PairRequest<'_>,
        ) -> Result<ChainedPairOutcome<Self::EngramTicket>> {
            if !self.eligible || (req.prop_engram > 0 && req.verify_engram > 0) {
                return Ok(ChainedPairOutcome::NotEligible);
            }
            self.events
                .push(format!("pair:{}:{}", req.prop_name, req.verify_name));
            if self.fail_pair {
                if req.prop_engram > 0 {
                    self.drain_armed_proposal_ticket(true);
                }
                bail!("injected pair launch failure");
            }
            Ok(ChainedPairOutcome::Launched(
                req.prop_engram > 0 || req.verify_engram > 0,
            ))
        }

        fn launch_proposal(
            &mut self,
            _exec: u64,
            name: &str,
            tokens: usize,
            live: usize,
        ) -> Result<Self::EngramTicket> {
            self.events.push(format!("prop:{name}:{tokens}:{live}"));
            Ok(tokens > 0)
        }

        fn has_ticket(ticket: &Self::EngramTicket) -> bool {
            *ticket
        }

        fn drain_armed_proposal_ticket(&mut self, ticket: Self::EngramTicket) {
            self.events.push(format!("drain_prop_ticket:{ticket}"));
        }

        fn launch_verify_plain(&mut self, _exec: u64, name: &str) -> Result<()> {
            self.events.push(format!("verify_plain:{name}"));
            Ok(())
        }

        fn launch_verify_with_engram(
            &mut self,
            _exec: u64,
            name: &str,
            tokens: usize,
            live: usize,
        ) -> Result<Self::EngramTicket> {
            self.events
                .push(format!("verify_engram:{name}:{tokens}:{live}"));
            Ok(tokens > 0)
        }

        fn sync_stream_and_finish_engram(&mut self, any_ticket: bool) -> Result<()> {
            self.events.push(format!("sync:{any_ticket}"));
            Ok(())
        }
    }

    #[test]
    fn chained_pair_fake_ops_fuses_eligible_falls_back_both_engram_and_drains_on_failure() {
        let prop = "narrow-packed-proposal4x8-drafts7";
        let verify = "narrow-packed-verify4x8-drafts7-tokens32";

        // 1. Eligible single-side Engram pair takes `launch_chained_pair` once
        //    with zero separate `launch_proposal` / `launch_verify_*`.
        let mut fused = PairFakeOps {
            prop_engram: 32,
            verify_engram: 0,
            eligible: true,
            ..Default::default()
        };
        run_chained_narrow_split(&mut fused, prop, verify, 4, 16).unwrap();
        assert_eq!(
            fused.events,
            vec![
                "neutral:4".to_string(),
                format!("build:{prop}"),
                format!("engram:{prop}:32:32"),
                format!("build:{verify}"),
                format!("engram:{verify}:0:0"),
                format!("pair:{prop}:{verify}"),
                "sync:true".to_string(),
            ]
        );

        // 2. Both-Engram returns `NotEligible` and keeps the base midpoint sync
        //    + two separate launches unchanged.
        let mut both = PairFakeOps {
            prop_engram: 32,
            verify_engram: 32,
            eligible: true,
            ..Default::default()
        };
        run_chained_narrow_split(&mut both, prop, verify, 4, 12).unwrap();
        assert_eq!(
            both.events,
            vec![
                "neutral:4".to_string(),
                format!("build:{prop}"),
                format!("engram:{prop}:32:32"),
                format!("build:{verify}"),
                format!("engram:{verify}:32:12"),
                format!("prop:{prop}:32:32"),
                "sync:true".to_string(),
                format!("verify_engram:{verify}:32:12"),
                "sync:true".to_string(),
            ]
        );

        // 3. Pair failure drains armed proposal ticket and skips verify/sync.
        let mut failed = PairFakeOps {
            prop_engram: 32,
            verify_engram: 0,
            eligible: true,
            fail_pair: true,
            ..Default::default()
        };
        assert!(run_chained_narrow_split(&mut failed, prop, verify, 4, 16).is_err());
        assert_eq!(
            failed.events,
            vec![
                "neutral:4".to_string(),
                format!("build:{prop}"),
                format!("engram:{prop}:32:32"),
                format!("build:{verify}"),
                format!("engram:{verify}:0:0"),
                format!("pair:{prop}:{verify}"),
                "drain_prop_ticket:true".to_string(),
            ]
        );

        // 4. Ineligible (e.g. speculative-twin boot) falls through to base path.
        let mut inelig = PairFakeOps {
            eligible: false,
            ..Default::default()
        };
        run_chained_narrow_split(&mut inelig, prop, verify, 4, 16).unwrap();
        assert!(inelig.events.iter().any(|e| e.starts_with("prop:")));
        assert!(inelig
            .events
            .iter()
            .any(|e| e.starts_with("verify_engram:")));
        assert!(!inelig.events.iter().any(|e| e.starts_with("pair:")));
    }

    #[test]
    fn two_entry_peer_gate_mixed_fused_and_fallback_completes_without_deadlock() {
        // Real `ember_cuda::LaunchGate` (degree=2): rank 0 is fused (`execs=[parent]`),
        // rank 1 is fallback (`execs=[prop, verify]`). Verify both pure-peer and
        // mixed-peer (`prop.peer=true, verify.peer=false` -> entry-2 `peer=true`
        // on BOTH fused and fallback ranks) execute identical identities and
        // complete peer-copy epochs without deadlock.
        let prop = "narrow-packed-proposal4x8-drafts7";
        let verify = "narrow-packed-verify4x8-drafts7-tokens32";
        let fp = ember_cuda::BatchFingerprint::unshaped();

        for (prop_peer, verify_peer) in [(true, true), (true, false), (false, true), (false, false)]
        {
            let gate = ember_cuda::LaunchGate::new(2, Duration::from_secs(5));
            let pair_peer = prop_peer || verify_peer;
            let log: Arc<Mutex<Vec<(usize, &'static str, bool)>>> =
                Arc::new(Mutex::new(Vec::new()));

            std::thread::scope(|scope| {
                let handles: Vec<_> = (0..2usize)
                    .map(|rank| {
                        let gate = Arc::clone(&gate);
                        let log = Arc::clone(&log);
                        let fused = rank == 0;
                        scope.spawn(move || {
                            let mut drained_e1 = false;
                            gate.launch(
                                rank,
                                ember_cuda::LaunchIdentity::new(1, 1, prop),
                                fp,
                                prop_peer,
                                || Ok(()),
                                || {
                                    // Entry 1 never launches a graph on either rank.
                                    log.lock()
                                        .unwrap()
                                        .push((rank, "e1_placeholder", prop_peer));
                                    Ok(())
                                },
                                || {
                                    drained_e1 = true;
                                    Ok(())
                                },
                            )
                            .expect("entry 1 must succeed");
                            assert_eq!(drained_e1, prop_peer);

                            let mut drained_e2 = false;
                            let launches: usize = gate
                                .launch(
                                    rank,
                                    ember_cuda::LaunchIdentity::new(1, 2, verify),
                                    fp,
                                    pair_peer,
                                    || Ok(()),
                                    || {
                                        let count = if fused { 1 } else { 2 };
                                        log.lock().unwrap().push((
                                            rank,
                                            if fused { "e2_fused" } else { "e2_fallback" },
                                            pair_peer,
                                        ));
                                        Ok(count)
                                    },
                                    || {
                                        drained_e2 = true;
                                        Ok(())
                                    },
                                )
                                .expect("entry 2 must succeed");
                            assert_eq!(drained_e2, pair_peer);
                            assert_eq!(launches, if fused { 1 } else { 2 });
                        })
                    })
                    .collect();
                for h in handles {
                    h.join().expect("rank thread clean");
                }
            });
            assert_eq!(log.lock().unwrap().len(), 4);
        }
    }

    #[test]
    fn inter_entry_event_handoff_and_engram_partial_failure_semantics() {
        // Mirrors `[AMEND-B7-60-7]` steps 3-8 across neither / proposal-only /
        // verify-only / entry-1 error / entry-2 submitted=0 error / entry-2
        // partial submitted=1 error (`#3042`).
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Mode {
            Neither,
            PropOnly,
            VerifyOnly,
            FailEntry1,
            FailEntry2BeforeSubmit,
            FailEntry2PartialAfterProp,
            FailEntry2PartialAfterPropVerifyOnly,
        }

        for mode in [
            Mode::Neither,
            Mode::PropOnly,
            Mode::VerifyOnly,
            Mode::FailEntry1,
            Mode::FailEntry2BeforeSubmit,
            Mode::FailEntry2PartialAfterProp,
            Mode::FailEntry2PartialAfterPropVerifyOnly,
        ] {
            let mut timeline_launch: Option<(u64, u64)> = Some((999, 998)); // stale pre-existing
            let mut launch_events: Option<(u64, u64)> = None;
            let mut trace: Vec<&'static str> = Vec::new();
            let mut post_verify = false;
            let mut closed_timeline = false;

            let prop_engram = matches!(
                mode,
                Mode::PropOnly
                    | Mode::FailEntry1
                    | Mode::FailEntry2BeforeSubmit
                    | Mode::FailEntry2PartialAfterProp
            );
            let verify_engram = matches!(
                mode,
                Mode::VerifyOnly | Mode::FailEntry2PartialAfterPropVerifyOnly
            );

            let mut prop_armed = false;
            let mut verify_armed = false;
            if prop_engram {
                prop_armed = true;
                trace.push("begin_prop_engram");
            }

            // Entry 1 consumes stale `timeline_launch` while `launch_events` is still None.
            let _ = timeline_launch.take();
            assert_eq!(launch_events, None);
            assert_eq!(timeline_launch, None);
            trace.push("entry1_placeholder");
            if mode == Mode::FailEntry1 {
                if prop_armed {
                    trace.push("abort_engram");
                }
                assert_eq!(
                    trace,
                    vec!["begin_prop_engram", "entry1_placeholder", "abort_engram"]
                );
                assert!(!post_verify);
                continue;
            }

            // Arm strictly BETWEEN Entry 1 and Entry 2.
            launch_events = Some((101, 102));
            timeline_launch = Some((101, 102));
            trace.push("arm_spec_events");

            if verify_engram {
                verify_armed = true;
                trace.push("begin_verify_engram");
            }

            // Entry 2 consumes `timeline_launch` (must be `Some((101, 102))`).
            let seen_at_e2 = timeline_launch.take();
            assert_eq!(seen_at_e2, Some((101, 102)));
            trace.push("entry2_pair");

            let (ok, submitted) = match mode {
                Mode::FailEntry2BeforeSubmit => (false, 0usize),
                Mode::FailEntry2PartialAfterProp | Mode::FailEntry2PartialAfterPropVerifyOnly => {
                    (false, 1usize)
                }
                _ => (true, 1usize),
            };
            if ok {
                if prop_armed || verify_armed {
                    trace.push("record_engram_consumer");
                }
                post_verify = true;
                if launch_events.take().is_some() {
                    closed_timeline = true;
                }
                assert!(post_verify && closed_timeline);
                match mode {
                    Mode::Neither => {
                        assert_eq!(
                            trace,
                            vec!["entry1_placeholder", "arm_spec_events", "entry2_pair"]
                        );
                    }
                    Mode::PropOnly => {
                        assert_eq!(
                            trace,
                            vec![
                                "begin_prop_engram",
                                "entry1_placeholder",
                                "arm_spec_events",
                                "entry2_pair",
                                "record_engram_consumer",
                            ]
                        );
                    }
                    Mode::VerifyOnly => {
                        assert_eq!(
                            trace,
                            vec![
                                "entry1_placeholder",
                                "arm_spec_events",
                                "begin_verify_engram",
                                "entry2_pair",
                                "record_engram_consumer",
                            ]
                        );
                    }
                    _ => unreachable!(),
                }
            } else {
                timeline_launch = None;
                launch_events = None;
                if prop_armed || verify_armed {
                    if should_drain_armed_engram_on_launch_error(prop_armed, submitted) {
                        trace.push("drain_armed_proposal_ticket");
                    } else {
                        trace.push("abort_engram");
                    }
                }
                assert_eq!(timeline_launch, None);
                assert_eq!(launch_events, None);
                assert!(!post_verify && !closed_timeline);
                match mode {
                    Mode::FailEntry2BeforeSubmit => {
                        assert_eq!(
                            trace,
                            vec![
                                "begin_prop_engram",
                                "entry1_placeholder",
                                "arm_spec_events",
                                "entry2_pair",
                                "abort_engram",
                            ]
                        );
                    }
                    Mode::FailEntry2PartialAfterProp => {
                        assert_eq!(
                            trace,
                            vec![
                                "begin_prop_engram",
                                "entry1_placeholder",
                                "arm_spec_events",
                                "entry2_pair",
                                "drain_armed_proposal_ticket",
                            ]
                        );
                    }
                    Mode::FailEntry2PartialAfterPropVerifyOnly => {
                        // Verify-only Engram never launched on partial fallback
                        // failure (`submitted == 1` only ran `prop`): must abort
                        // delivery and drop the verify guard, NEVER drain/finish.
                        assert_eq!(
                            trace,
                            vec![
                                "entry1_placeholder",
                                "arm_spec_events",
                                "begin_verify_engram",
                                "entry2_pair",
                                "abort_engram",
                            ]
                        );
                    }
                    _ => unreachable!(),
                }
            }
        }
    }

    #[test]
    fn sim4_chained_pair_records_ordered_proposal_then_verify_and_guards_speculative_twins() {
        let prop = "narrow-packed-proposal4x8-drafts7";
        let verify = "narrow-packed-verify4x8-drafts7-tokens32";
        let req = PairRequest {
            prop_exec: 1,
            prop_name: prop,
            verify_exec: 2,
            verify_name: verify,
            prop_engram: 0,
            prop_live: 0,
            verify_engram: 0,
            verify_live: 0,
        };

        // 1. Speculative-twin boot (`!deterministic && !dp_ep_world`): `NotEligible`.
        let mut twin_serving = crate::serve::tests::replay_serving(false, &[], true);
        twin_serving.deterministic = false;
        let mut twin_events = None;
        let outcome = twin_serving
            .launch_chained_narrow_pair(1, &req, &mut twin_events)
            .expect("speculative-twin check must not error");
        assert!(matches!(outcome, ChainedPairOutcome::NotEligible));
        assert!(twin_events.is_none());

        // 2. Deterministic two-rank SIM4 CPU replay executes exactly two ordered
        //    `sim4::gate_launch` entries: `(prop, ord 1)` then `(verify, ord 2)`.
        let world = crate::rank_group::RankWorld::new(vec![0, 1]).expect("2-rank world");
        let transcripts: Vec<Vec<crate::serve::sim4::LaunchRecord>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..2usize)
                .map(|rank| {
                    let world = Arc::clone(&world);
                    scope.spawn(move || {
                        let launches = Arc::new(Mutex::new(Vec::new()));
                        let hooks = crate::serve::sim4::Hooks {
                            world: Arc::clone(&world),
                            rank,
                            ordinal: 0,
                            launches: Arc::clone(&launches),
                            prefill_delay: Duration::ZERO,
                            decode_delay: Arc::new(|_| Duration::ZERO),
                            refuse_next_state: std::cell::Cell::new(false),
                            perturbation: None,
                            perturb_calls: std::cell::Cell::new(0),
                            perturb_fired: Arc::new(AtomicBool::new(false)),
                        };
                        crate::serve::sim4::with_hooks(hooks, || {
                            let mut serving = crate::serve::tests::replay_serving(false, &[], true);
                            serving.rank = rank;
                            serving.deterministic = true;
                            serving.generation = 7;
                            serving.test_world = Some(Arc::clone(&world));
                            serving.timeline_launch.set(Some((777, 778)));
                            let mut events = None;
                            let out = serving
                                .launch_chained_narrow_pair(1, &req, &mut events)
                                .expect("SIM4 chained pair must succeed");
                            assert!(matches!(out, ChainedPairOutcome::Launched(None)));
                            assert!(events.is_none());
                            assert!(serving.timeline_launch.get().is_none());
                        });
                        let recorded = launches.lock().unwrap().clone();
                        recorded
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let expected = vec![
            (7u64, 1u64, prop.to_string()),
            (7u64, 2u64, verify.to_string()),
        ];
        assert_eq!(transcripts[0], expected);
        assert_eq!(transcripts[1], expected);
    }
}
