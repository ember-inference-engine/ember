//! #998 "SESSION-CACHE EVICTION vs upstream #665": do one-shot prompts and
//! long scans evict agent sessions that come back, and what does that cost?
//!
//! The ladder's 40 seeded real-agent traces (`exact_continue_ladder::SEEDED`)
//! run as `S` open sessions on the card's cache geometry: the
//! `--exact-continue --reply-continue` MTP boot, 256 package rows plus the
//! overflow tier (256 device rows by default, optionally pinned-host rows
//! above them), and the gb202 TP4 pool of 100,727 pages
//! (`receipts/card-block-18/chain-timing-on/server.log`, `KV pool.`).
//! Each wave serves the next `LANES` open sessions one turn each, round-robin,
//! so a session comes back after `S / LANES` waves; a finished session is
//! replaced by a fresh instance of the next trace. Instances share the
//! harness preamble (the first turn's shared head) and nothing past it,
//! replies included (`instance_ids`). A scan arm adds, every wave, either
//! one-shot requests that share the preamble (a fresh instance's first turn,
//! reply leaf kept, never sent again) or cold documents that share nothing
//! (a trace's last prompt moved wholly into a fresh id range).
//!
//! Admission, store, merge, ring, overflow and page eviction are the serving
//! path; only the device is stubbed. The clock advances `WAVE_MS` per wave
//! (`cache_now_override`) so the 60 s active window sees model time. The host
//! tier cannot run without a device: every entry that leaves the device cache
//! is pushed into a FIFO model of it (`HostModel`, oldest image dropped
//! first, per-rank budget) and a returning turn's loss is split into what
//! that model still holds and what is prefilled cold.
//! `cargo test -p ember-cli --release scan_eviction_report -- --ignored --nocapture`.
use super::exact_continue_ladder::{
    admit_turn, boot_for, finish_turn, instance_ids, trace_inputs, trace_reply_streams, SEEDED,
};
use super::snapshot_overflow::install_overflow;
use super::*;
use std::collections::{BTreeMap, HashMap, VecDeque};

/// The gb202 TP4 card's pool: `KV pool. 100727 pages x 128 tokens`.
const CARD_PAGES: usize = 100_727;
/// Package snapshot rows (`257..=512`) and the default overflow tier's
/// device rows.
const CARD_ROWS: i64 = 256;
const OVERFLOW_ROWS: i64 = 256;
/// One row copy between a package row and a pinned host row, per rank:
/// 3,043,840 B at the measured 27.1 GB/s pinned link (docs/history/361) [D].
const HOST_COPY_S: f64 = 3_043_840.0 / 27.1e9;
/// Concurrent lanes per wave (the ladder's widest level).
const LANES: usize = 32;
/// Model time per wave: a median agent turn decodes 235 tokens
/// (`trace-stats`, completion p50) at ~53 tok/s per lane at C32
/// (1,706 tok/s / 32, #1199's plain-boot card) [D].
const WAVE_MS: u64 = 5_000;
/// Instance id ranges (`instance_ids` shifts by 17 bits; below 2^15 the
/// moved ids stay inside `u32`): sessions take `1..ONE_SHOT_BASE`, one-shot
/// and cold-scan requests cycle through the rest.
const ONE_SHOT_BASE: u32 = 1 << 14;
const INSTANCE_LIMIT: u32 = 1 << 15;
/// Host image bytes per token per rank: 94,635,520 B for the 103,000-token
/// park (docs/runbooks/paced-host-restore.md) [D].
const HOST_BYTES_PER_TOKEN: u64 = 919;
/// The tier's per-rank budget: the 64 GiB world cap over four ranks, when
/// half of `MemAvailable` is at least that [INFERENCE].
const HOST_RANK_BYTES: u64 = 16 << 30;
/// Cold prefill, tokens per second (docs/1078-small-chunk.md) [M].
const COLD_TOK_S: f64 = 28_443.0;
/// A loaded host return: 987 ms for 103,014 tokens on the pressure card
/// (docs/runbooks/paced-host-restore.md) [M], per token.
const HOST_S_PER_TOKEN: f64 = 0.987 / 103_014.0;

/// The traces as the reply boot renders them and each turn's fed reply.
struct Workload {
    traces: Vec<Vec<ChatInput>>,
    replies: Vec<Vec<Option<Vec<u32>>>>,
    /// The traces, longest last prompt first: the cold scan's documents.
    by_length: Vec<usize>,
}

impl Workload {
    fn load() -> Self {
        let (boot, _) = boot_for(true, true, true);
        let traces: Vec<Vec<ChatInput>> = SEEDED.iter().map(|id| trace_inputs(&boot, id)).collect();
        for (id, turns) in SEEDED.iter().zip(&traces) {
            assert!(
                turns[0].shared_head && turns[0].session_boundary.is_multiple_of(128),
                "{id}: a first turn names the page-aligned shared head"
            );
        }
        let replies = trace_reply_streams(&boot, &SEEDED, &traces, false);
        let mut by_length: Vec<usize> = (0..traces.len()).collect();
        by_length.sort_by_key(|&trace| {
            std::cmp::Reverse(traces[trace].last().expect("a turn").ids.len())
        });
        Workload {
            traces,
            replies,
            by_length,
        }
    }

    /// Where an instance's own ids start: its first turn's shared head.
    fn head(&self, trace: usize) -> usize {
        self.traces[trace][0].session_boundary
    }
}

/// One open session: its trace, id range and the spans its last turn left.
#[derive(Clone)]
struct Session {
    trace: usize,
    instance: u32,
    turn: usize,
    /// `max(restored, stored)` at the last turn: the exact checkpoint.
    kept_exact: usize,
    /// The last turn's decode-end reply leaf (0: none kept).
    kept_reply: usize,
}

/// What a scan wave adds.
#[derive(Clone, Copy, Debug)]
enum Scan {
    None,
    /// One-shot requests that share the harness preamble.
    Preamble(usize),
    /// Cold documents that share nothing.
    Cold(usize),
}

/// One arm of the report.
#[derive(Clone, Copy)]
struct Arm {
    sessions: usize,
    scan: Scan,
    pages: usize,
    /// Overflow rows: the tier's device rows and its pinned-host rows.
    device: i64,
    host: i64,
}

/// The host tier as a FIFO of parked images: `(instance, span, bytes)`.
struct HostModel {
    budget: u64,
    used: u64,
    images: VecDeque<(u32, usize, u64)>,
}

impl HostModel {
    fn park(&mut self, instance: u32, span: usize) {
        let bytes = span as u64 * HOST_BYTES_PER_TOKEN;
        if instance == 0 || bytes > self.budget {
            return;
        }
        self.images.push_back((instance, span, bytes));
        self.used += bytes;
        while self.used > self.budget {
            let (_, _, dropped) = self.images.pop_front().expect("an image over budget");
            self.used -= dropped;
        }
    }

    /// The longest parked image of `instance` no longer than `upto`.
    fn best(&self, instance: u32, upto: usize) -> usize {
        self.images
            .iter()
            .filter(|(owner, span, _)| *owner == instance && *span <= upto)
            .map(|(_, span, _)| *span)
            .max()
            .unwrap_or(0)
    }
}

/// The resident entries by store sequence: what a step's departures were.
fn resident(serving: &Serving) -> HashMap<u64, (u32, usize)> {
    serving
        .cached
        .iter()
        .map(|entry| {
            let instance = entry.key.prefix.tokens.last().map_or(0, |id| id >> 17);
            (entry.seq, (instance, entry.key.span()))
        })
        .collect()
}

/// Park every entry that left the device since `before` (merged interiors
/// included: their span is still resident, so they only spend host budget).
fn park_departures(
    serving: &Serving,
    before: &mut HashMap<u64, (u32, usize)>,
    host: &mut HostModel,
) {
    let now = resident(serving);
    let mut gone: Vec<(u64, (u32, usize))> = before
        .iter()
        .filter(|(seq, _)| !now.contains_key(seq))
        .map(|(seq, value)| (*seq, *value))
        .collect();
    gone.sort_unstable_by_key(|(seq, _)| *seq);
    for (_, (instance, span)) in gone {
        host.park(instance, span);
    }
    *before = now;
}

/// One arm's account of the measured returning turns.
#[derive(Default)]
struct Report {
    returning: usize,
    prompt: u64,
    cached: u64,
    /// Turns that restored less than their session left, and those tokens,
    /// split into the exact checkpoint and the reply leaf past it.
    lost_turns: usize,
    lost_exact: u64,
    lost_reply: u64,
    /// Of the lost tokens, what the host model still held.
    host: u64,
    first_turns: usize,
    first_cached: u64,
    one_shots: usize,
    refused: usize,
    evictions: BTreeMap<&'static str, u64>,
    resident: usize,
    min_free: usize,
    /// Measured returning turns that restored, by the source row's home:
    /// package ring, overflow device row, overflow host row.
    restored_from: [usize; 3],
    /// Host-row copies in the measured window: demotions into a host row,
    /// reply leaves stored into one, restores out of one.
    host_copies: u64,
    /// Overflow-tier host rows held at the end.
    resident_host: i64,
}

impl Report {
    fn cold(&self) -> u64 {
        self.lost_exact + self.lost_reply - self.host
    }
}

/// One request of a wave: what it sends and how its outcome is tallied.
struct Play {
    ids: Vec<u32>,
    trace: usize,
    turn: usize,
    reply: Option<Vec<u32>>,
    /// The open session's index (`None`: a scan request).
    session: Option<usize>,
}

struct Run<'a> {
    work: &'a Workload,
    serving: Serving,
    pool: PagePool,
    host: HostModel,
    before: HashMap<u64, (u32, usize)>,
    clock: u64,
    next_trace: usize,
    next_session: u32,
    next_shot: u32,
    /// Reply leaves stored straight into a host row so far.
    host_stores: u64,
}

impl<'a> Run<'a> {
    fn new(work: &'a Workload, arm: Arm) -> Self {
        let pages = arm.pages;
        let (mut serving, _) = boot_for(true, true, true);
        serving.slot_hi = CARD_ROWS;
        install_overflow(&mut serving, arm.device, arm.host);
        serving
            .prefix_boot
            .as_mut()
            .expect("trace boot")
            .capacity_pages = Some(pages as u64);
        serving.backed = Some(BackedPages {
            pages: pages as u64,
            page_bytes: 113_920,
        });
        let pool = PagePool::new(pages);
        serving.kv_pool = Some(pool.clone());
        serving.cache_now_override = Some(1);
        Run {
            work,
            serving,
            pool,
            host: HostModel {
                budget: HOST_RANK_BYTES,
                used: 0,
                images: VecDeque::new(),
            },
            before: HashMap::new(),
            clock: 1,
            next_trace: 0,
            next_session: 1,
            next_shot: ONE_SHOT_BASE,
            host_stores: 0,
        }
    }

    /// The home of a restore's source row: 0 package, 1 overflow device
    /// row, 2 overflow host row.
    fn home(&self, slot: i64) -> usize {
        match self.serving.overflow.as_ref() {
            Some(tier) if tier.is_host(slot) => 2,
            Some(tier) if tier.is_virtual(slot) => 1,
            _ => 0,
        }
    }

    /// Count the reply leaves that landed in a host row since the last
    /// departure pass (new store sequences only: a demotion keeps its
    /// entry's sequence and is counted by the tier's gauge).
    fn count_host_stores(&mut self) {
        let Some(tier) = self.serving.overflow.as_ref() else {
            return;
        };
        self.host_stores += self
            .serving
            .cached
            .iter()
            .filter(|entry| !self.before.contains_key(&entry.seq) && tier.is_host(entry.slot))
            .count() as u64;
    }

    fn fresh_session(&mut self) -> Session {
        let trace = self.next_trace % self.work.traces.len();
        self.next_trace += 1;
        let instance = self.next_session;
        self.next_session += 1;
        assert!(instance < ONE_SHOT_BASE, "the session id range");
        Session {
            trace,
            instance,
            turn: 0,
            kept_exact: 0,
            kept_reply: 0,
        }
    }

    fn shot_instance(&mut self) -> u32 {
        let instance = self.next_shot;
        self.next_shot = if instance + 1 >= INSTANCE_LIMIT {
            ONE_SHOT_BASE
        } else {
            instance + 1
        };
        instance
    }

    fn session_play(&self, open: &[Session], index: usize) -> Play {
        let session = &open[index];
        let work = self.work;
        let head = work.head(session.trace);
        Play {
            ids: instance_ids(
                &work.traces[session.trace][session.turn].ids,
                head,
                session.instance,
            ),
            trace: session.trace,
            turn: session.turn,
            reply: work.replies[session.trace][session.turn]
                .as_ref()
                .map(|g| instance_ids(g, 0, session.instance)),
            session: Some(index),
        }
    }

    fn scan_plays(&mut self, scan: Scan, wave: usize) -> Vec<Play> {
        let work = self.work;
        match scan {
            Scan::None => Vec::new(),
            Scan::Preamble(count) => (0..count)
                .map(|at| {
                    let trace = (wave * count + at) % work.traces.len();
                    let instance = self.shot_instance();
                    Play {
                        ids: instance_ids(&work.traces[trace][0].ids, work.head(trace), instance),
                        trace,
                        turn: 0,
                        reply: work.replies[trace][0]
                            .as_ref()
                            .map(|g| instance_ids(g, 0, instance)),
                        session: None,
                    }
                })
                .collect(),
            Scan::Cold(count) => (0..count)
                .map(|at| {
                    let trace = work.by_length[(wave * count + at) % 8];
                    let turn = work.traces[trace].len() - 1;
                    let instance = self.shot_instance();
                    Play {
                        ids: instance_ids(&work.traces[trace][turn].ids, 0, instance),
                        trace,
                        turn,
                        reply: None,
                        session: None,
                    }
                })
                .collect(),
        }
    }

    /// Admit every play, then finish each, as a wave does. Returns per play
    /// (`None`: refused) the restored span, the stored span, the reply end
    /// and the restore source's home ([`Run::home`]; `None`: no restore).
    #[allow(clippy::type_complexity)]
    fn wave(&mut self, plays: &[Play]) -> Vec<Option<(usize, usize, usize, Option<usize>)>> {
        let cohort = plays.len();
        let work = self.work;
        let mut admitted = Vec::with_capacity(cohort);
        for play in plays {
            let input = &work.traces[play.trace][play.turn];
            admitted.push(admit_turn(&mut self.serving, input, &play.ids, cohort).ok());
            self.count_host_stores();
            park_departures(&self.serving, &mut self.before, &mut self.host);
        }
        let mut out = Vec::with_capacity(cohort);
        for (play, admission) in plays.iter().zip(admitted) {
            let Some(admission) = admission else {
                out.push(None);
                continue;
            };
            let home =
                (admission.resume.prefix_len > 0).then(|| self.home(admission.resume.prefix_slot));
            let input = &work.traces[play.trace][play.turn];
            let played = finish_turn(
                &mut self.serving,
                &self.pool,
                input,
                &play.ids,
                admission,
                true,
                play.reply.as_deref(),
                true,
                cohort,
            );
            self.count_host_stores();
            park_departures(&self.serving, &mut self.before, &mut self.host);
            out.push(Some((played.cached, played.store, played.reply_end, home)));
        }
        self.clock += WAVE_MS;
        self.serving.cache_now_override = Some(self.clock);
        out
    }
}

/// Run one arm: warm until every open session has played twice, then
/// measure `measured` returning turns.
fn run_arm(work: &Workload, arm: Arm, measured: usize) -> Report {
    let mut run = Run::new(work, arm);
    let mut open: Vec<Session> = (0..arm.sessions).map(|_| run.fresh_session()).collect();
    let warm_waves = 2 * arm.sessions.div_ceil(LANES) + 4;
    let mut report = Report {
        min_free: usize::MAX,
        ..Report::default()
    };
    let mut start: Option<BTreeMap<&'static str, u64>> = None;
    // Host copies at the window's start: demotions into a host row and reply
    // stores into one.
    let host_writes = |run: &Run| {
        run.host_stores
            + run
                .serving
                .overflow_gauge()
                .map_or(0, |gauge| gauge.host_demotions)
    };
    let mut writes_start = 0u64;
    let mut cursor = 0usize;
    let mut wave = 0usize;
    while report.returning < measured {
        let measuring = wave >= warm_waves;
        if measuring && start.is_none() {
            start = Some(run.serving.prefix_hook.metrics().row_evictions);
            writes_start = host_writes(&run);
        }
        let width = LANES.min(open.len());
        let mut plays: Vec<Play> = (0..width)
            .map(|at| run.session_play(&open, (cursor + at) % open.len()))
            .collect();
        cursor = (cursor + width) % open.len();
        plays.extend(run.scan_plays(arm.scan, wave));
        let outcomes = run.wave(&plays);
        report.min_free = report.min_free.min(run.pool.free_pages());
        for (play, outcome) in plays.iter().zip(outcomes) {
            if measuring {
                if let Some((_, _, _, Some(2))) = outcome {
                    report.host_copies += 1;
                }
            }
            let Some(index) = play.session else {
                if measuring {
                    report.one_shots += 1;
                    report.refused += usize::from(outcome.is_none());
                }
                continue;
            };
            let session = &mut open[index];
            let len = play.ids.len();
            let Some((cached, store, reply_end, home)) = outcome else {
                if measuring {
                    report.refused += 1;
                }
                *session = run.fresh_session();
                continue;
            };
            if measuring {
                if session.turn == 0 {
                    report.first_turns += 1;
                    report.first_cached += cached as u64;
                } else {
                    if let Some(home) = home {
                        report.restored_from[home] += 1;
                    }
                    let exact = session.kept_exact.min(len);
                    let reply = session.kept_reply.min(len);
                    let expected = exact.max(reply);
                    report.returning += 1;
                    report.prompt += len as u64;
                    report.cached += cached as u64;
                    if cached < expected {
                        report.lost_turns += 1;
                        report.lost_exact += exact.saturating_sub(cached) as u64;
                        report.lost_reply += (expected - exact.max(cached)) as u64;
                        let parked = run.host.best(session.instance, expected);
                        report.host += parked.saturating_sub(cached) as u64;
                    }
                }
            }
            session.kept_exact = cached.max(store);
            session.kept_reply = reply_end;
            session.turn += 1;
            if session.turn >= work.traces[session.trace].len() {
                *session = run.fresh_session();
            }
        }
        wave += 1;
    }
    let end = run.serving.prefix_hook.metrics().row_evictions;
    let start = start.unwrap_or_default();
    report.evictions = end
        .iter()
        .map(|(kind, count)| (*kind, count - start.get(kind).copied().unwrap_or(0)))
        .collect();
    report.resident = run.serving.cached.len();
    report.host_copies += host_writes(&run) - writes_start;
    report.resident_host = run
        .serving
        .overflow_gauge()
        .map_or(0, |gauge| gauge.resident_host);
    report
}

fn scan_label(scan: Scan) -> String {
    match scan {
        Scan::None => "none".to_string(),
        Scan::Preamble(count) => format!("{count} one-shot/wave"),
        Scan::Cold(count) => format!("{count} cold doc/wave"),
    }
}

fn print_report(arm: Arm, report: &Report) {
    let evictions = report
        .evictions
        .iter()
        .map(|(kind, count)| format!("{kind}={count}"))
        .collect::<Vec<_>>()
        .join(" ");
    println!(
        "| {} | {} | {} | {} | {:.1}% | {} | {} | {} | {} | {} | {:.1} | {:.1} | {} | {} | {} | {} \
         | {}+{} | {}/{}/{} | {} | {:.2} | {} |",
        arm.sessions,
        scan_label(arm.scan),
        arm.pages,
        report.returning,
        100.0 * report.cached as f64 / report.prompt.max(1) as f64,
        report.lost_turns,
        report.lost_exact,
        report.lost_reply,
        report.host,
        report.cold(),
        report.cold() as f64 / COLD_TOK_S,
        report.host as f64 * HOST_S_PER_TOKEN + report.cold() as f64 / COLD_TOK_S,
        report.refused,
        report.resident,
        report.min_free,
        evictions,
        arm.device,
        arm.host,
        report.restored_from[0],
        report.restored_from[1],
        report.restored_from[2],
        report.host_copies,
        report.host_copies as f64 * HOST_COPY_S,
        report.resident_host,
    );
}

/// The report: a session sweep with no scan, then scans over a fitting load.
/// `EMBER_SCAN_ARMS` (`sessions:scan:pages:device+host`, comma-separated;
/// scan `none`, `pN` or `cN`; pages default to the card's, the overflow rows
/// to 256 device rows and no host rows) replaces the default grid;
/// `EMBER_SCAN_TURNS` the measured returning turns per arm.
#[test]
#[ignore = "report: replays agent sessions under scans on the card's cache geometry"]
fn scan_eviction_report() {
    let work = Workload::load();
    let measured: usize = std::env::var("EMBER_SCAN_TURNS")
        .ok()
        .map_or(1_500, |turns| turns.parse().expect("EMBER_SCAN_TURNS"));
    let arms: Vec<Arm> = match std::env::var("EMBER_SCAN_ARMS") {
        Ok(spec) => spec
            .split(',')
            .map(|arm| {
                let parts: Vec<&str> = arm.split(':').collect();
                let scan = match parts[1] {
                    "none" => Scan::None,
                    p if p.starts_with('p') => Scan::Preamble(p[1..].parse().expect("pN")),
                    c if c.starts_with('c') => Scan::Cold(c[1..].parse().expect("cN")),
                    other => panic!("scan {other}"),
                };
                let (device, host) = parts.get(3).map_or((OVERFLOW_ROWS, 0), |rows| {
                    let (device, host) = rows.split_once('+').expect("device+host");
                    (
                        device.parse().expect("device rows"),
                        host.parse().expect("host rows"),
                    )
                });
                Arm {
                    sessions: parts[0].parse().expect("sessions"),
                    scan,
                    pages: parts
                        .get(2)
                        .map_or(CARD_PAGES, |p| p.parse().expect("pages")),
                    device,
                    host,
                }
            })
            .collect(),
        Err(_) => {
            let mut arms: Vec<Arm> = [32usize, 64, 128, 256, 384, 512]
                .into_iter()
                .map(|sessions| Arm {
                    sessions,
                    scan: Scan::None,
                    pages: CARD_PAGES,
                    device: OVERFLOW_ROWS,
                    host: 0,
                })
                .collect();
            for scan in [
                Scan::Preamble(8),
                Scan::Preamble(32),
                Scan::Cold(1),
                Scan::Cold(4),
            ] {
                arms.push(Arm {
                    sessions: 128,
                    scan,
                    pages: CARD_PAGES,
                    device: OVERFLOW_ROWS,
                    host: 0,
                });
            }
            arms
        }
    };
    println!(
        "| sessions | scan | pages | returning turns | cached | lost turns | lost exact tok | \
         lost reply tok | host-held tok | cold tok | cold s | s w/ host | refused | resident | \
         min free pages | row evictions | overflow rows dev+host | restores pkg/dev/host | \
         host-row copies | host copy s/rank | host rows held |"
    );
    println!(
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---:|---:|---:|"
    );
    for arm in arms {
        let report = run_arm(&work, arm, measured);
        print_report(arm, &report);
    }
}

/// Breakdown of resident entries at the end of a C128-C512 ratio arm, split by
/// role and row home (`[hot, dev_overflow, host_overflow]`).
#[derive(Default)]
struct ResidentBreakdown {
    head: [usize; 3],
    branch_root: [usize; 3],
    interior_unhit: [usize; 3],
    interior_hit: [usize; 3],
    exact_leaf: [usize; 3],
    reply_leaf: [usize; 3],
}

impl ResidentBreakdown {
    fn of(serving: &Serving) -> Self {
        let mut out = Self::default();
        let parents = crate::serve::cache::slots_with_children(&serving.cached);
        let heads: std::collections::HashSet<i64> = serving
            .cached
            .iter()
            .filter(|e| e.is_head())
            .map(|e| e.slot)
            .collect();
        for entry in &serving.cached {
            let home = match serving.overflow.as_ref() {
                Some(tier) if tier.is_host(entry.slot) => 2,
                Some(tier) if tier.is_virtual(entry.slot) => 1,
                _ => 0,
            };
            if entry.is_reply() {
                out.reply_leaf[home] += 1;
            } else if entry.is_head() {
                out.head[home] += 1;
            } else if !parents.contains(&entry.slot) {
                out.exact_leaf[home] += 1;
            } else if entry.parent_slot().is_some_and(|p| heads.contains(&p)) {
                out.branch_root[home] += 1;
            } else if entry.was_hit() {
                out.interior_hit[home] += 1;
            } else {
                out.interior_unhit[home] += 1;
            }
        }
        out
    }

    fn fmt_home(&self, h: usize) -> String {
        format!(
            "H{}/R{}/Iu{}/Ih{}/El{}/Rl{}",
            self.head[h],
            self.branch_root[h],
            self.interior_unhit[h],
            self.interior_hit[h],
            self.exact_leaf[h],
            self.reply_leaf[h],
        )
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RatioMode {
    /// Unique session instances, client echoes model's own generated reply.
    Own,
    /// Unique session instances, client echoes recorded reply (reply leaf misses).
    Rec,
    /// Shared 40-trace pool (`--replicate` matched ladder, recorded reply).
    Rep,
}

impl RatioMode {
    fn label(self) -> &'static str {
        match self {
            Self::Own => "own",
            Self::Rec => "rec",
            Self::Rep => "rep",
        }
    }

    fn parse(s: &str) -> Self {
        match s {
            "own" => Self::Own,
            "rec" => Self::Rec,
            "rep" => Self::Rep,
            other => panic!("unknown ratio mode {other}"),
        }
    }
}

#[derive(Clone, Copy)]
struct RatioArm {
    mode: RatioMode,
    max_batch: usize,
    lanes: usize,
    sessions: usize,
    hot_rows: i64,
    device: i64,
    host: i64,
    pages: usize,
    scan: Scan,
    abi6: bool,
}

fn run_ratio_arm(work: &Workload, arm: RatioArm, warm_turns_per_session: usize, measured: usize) {
    let t0 = std::time::Instant::now();
    let (mut serving, _) = boot_for(true, true, true);
    if arm.abi6 {
        serving.mtp_catalog = Some(crate::serve::sim4::SimWideSpec::rehearsal().catalogue);
    }
    serving.max_batch = arm.max_batch;
    serving.state_block_rows = 1;
    let slot_lo = arm.max_batch as i64 + 1;
    let slot_hi = slot_lo + arm.hot_rows - 1;
    serving.slot_lo = slot_lo;
    serving.slot_hi = slot_hi;
    serving.snapshot_row_lo = slot_lo;
    serving.next_slot = slot_lo;
    if arm.device > 0 || arm.host > 0 {
        install_overflow(&mut serving, arm.device, arm.host);
    }
    serving
        .prefix_boot
        .as_mut()
        .expect("trace boot")
        .capacity_pages = Some(arm.pages as u64);
    serving.backed = Some(BackedPages {
        pages: arm.pages as u64,
        page_bytes: 8_704,
    });
    let pool = PagePool::new(arm.pages);
    serving.kv_pool = Some(pool.clone());
    serving.cache_now_override = Some(1);

    let mut run = Run {
        work,
        serving,
        pool,
        host: HostModel {
            budget: HOST_RANK_BYTES,
            used: 0,
            images: VecDeque::new(),
        },
        before: HashMap::new(),
        clock: 1,
        next_trace: 0,
        next_session: 1,
        next_shot: ONE_SHOT_BASE,
        host_stores: 0,
    };

    let make_session = |run: &mut Run<'_>| -> Session {
        let mut s = run.fresh_session();
        if arm.mode == RatioMode::Rep {
            s.instance = 0;
        }
        s
    };

    let mut open: Vec<Session> = (0..arm.sessions).map(|_| make_session(&mut run)).collect();
    let warm_waves = warm_turns_per_session * arm.sessions.div_ceil(arm.lanes.max(1)) + 4;
    let mut returning = 0usize;
    let mut prompt = 0u64;
    let mut cached_tok = 0u64;
    let mut lost_turns = 0usize;
    let mut lost_exact = 0u64;
    let mut lost_reply = 0u64;
    let mut reply_hits = 0usize;
    let mut reply_expected = 0usize;
    let mut reply_stored_miss = 0usize;
    let mut refused = 0usize;
    let mut restores = [0usize; 3];
    let mut min_free = usize::MAX;
    let mut start_demotions = 0u64;
    let mut start_host_demotions = 0u64;
    let mut start_host_stores = 0u64;
    let mut start_evicted_exact = 0u64;
    let mut start_scratch = 0u64;
    let mut start_reply_evicted_ring = 0u64;
    let mut started = false;
    let mut cursor = 0usize;
    let mut wave = 0usize;
    // In `Rec` / `Rep`, recorded prompt diverges from generated reply by shifting reply ids.
    const GEN_REPLY_BIT: u32 = 1 << 30;

    while returning < measured {
        let measuring = wave >= warm_waves;
        if measuring && !started {
            started = true;
            if let Some(g) = run.serving.overflow_gauge() {
                start_demotions = g.demotions;
                start_host_demotions = g.host_demotions;
                start_evicted_exact = g.evicted_exact;
                start_scratch = g.scratch_admissions;
            }
            start_host_stores = run.host_stores;
            start_reply_evicted_ring = run
                .serving
                .prefix_hook
                .metrics()
                .reply_evictions
                .get("ring")
                .copied()
                .unwrap_or(0);
        }
        let width = arm.lanes.min(open.len());
        let mut plays: Vec<Play> = (0..width)
            .map(|at| {
                let idx = (cursor + at) % open.len();
                let s = &open[idx];
                let head = work.head(s.trace);
                let raw_ids = &work.traces[s.trace][s.turn].ids;
                let ids = if s.instance == 0 {
                    raw_ids.as_ref().clone()
                } else {
                    instance_ids(raw_ids, head, s.instance)
                };
                let reply = work.replies[s.trace][s.turn].as_ref().map(|g| {
                    let mut out = if s.instance == 0 {
                        g.clone()
                    } else {
                        instance_ids(g, 0, s.instance)
                    };
                    if arm.mode != RatioMode::Own {
                        for tok in &mut out {
                            *tok |= GEN_REPLY_BIT;
                        }
                    }
                    out
                });
                Play {
                    ids,
                    trace: s.trace,
                    turn: s.turn,
                    reply,
                    session: Some(idx),
                }
            })
            .collect();
        cursor = (cursor + width) % open.len();
        plays.extend(run.scan_plays(arm.scan, wave));
        let outcomes = run.wave(&plays);
        min_free = min_free.min(run.pool.free_pages());
        for (play, outcome) in plays.iter().zip(outcomes) {
            let Some(index) = play.session else {
                if measuring && outcome.is_none() {
                    refused += 1;
                }
                continue;
            };
            let session = &mut open[index];
            let len = play.ids.len();
            let Some((cached, store, reply_end, home)) = outcome else {
                if measuring {
                    refused += 1;
                }
                *session = make_session(&mut run);
                continue;
            };
            if measuring {
                if play.reply.is_some() && reply_end == 0 && arm.mode == RatioMode::Own {
                    reply_stored_miss += 1;
                }
                if session.turn > 0 {
                    if let Some(h) = home {
                        restores[h] += 1;
                    }
                    let exact = session.kept_exact.min(len);
                    let reply = if arm.mode == RatioMode::Own {
                        session.kept_reply.min(len)
                    } else {
                        0
                    };
                    let expected = exact.max(reply);
                    returning += 1;
                    prompt += len as u64;
                    cached_tok += cached as u64;
                    if reply > exact {
                        reply_expected += 1;
                        if cached >= reply {
                            reply_hits += 1;
                        }
                    }
                    if cached < expected {
                        lost_turns += 1;
                        lost_exact += exact.saturating_sub(cached) as u64;
                        lost_reply += (expected - exact.max(cached)) as u64;
                    }
                }
            }
            session.kept_exact = cached.max(store);
            session.kept_reply = reply_end;
            session.turn += 1;
            if session.turn >= work.traces[session.trace].len() {
                *session = make_session(&mut run);
            }
        }
        wave += 1;
        if wave > warm_waves + measured.saturating_mul(4).max(200) {
            break;
        }
    }

    let g = run.serving.overflow_gauge();
    let demotions = g.as_ref().map_or(0, |x| x.demotions - start_demotions);
    let host_dem = g
        .as_ref()
        .map_or(0, |x| x.host_demotions - start_host_demotions);
    let dev_dem = demotions.saturating_sub(host_dem);
    let host_rep_stores = run.host_stores - start_host_stores;
    let host_copies = host_dem + host_rep_stores + restores[2] as u64;
    let ev_exact = g
        .as_ref()
        .map_or(0, |x| x.evicted_exact - start_evicted_exact);
    let scratch = g
        .as_ref()
        .map_or(0, |x| x.scratch_admissions - start_scratch);
    let rep_ev_ring = run
        .serving
        .prefix_hook
        .metrics()
        .reply_evictions
        .get("ring")
        .copied()
        .unwrap_or(0)
        - start_reply_evicted_ring;
    let bd = ResidentBreakdown::of(&run.serving);
    let uncached_per_turn = prompt.saturating_sub(cached_tok) as f64 / returning.max(1) as f64;
    let cached_pct = 100.0 * cached_tok as f64 / prompt.max(1) as f64;
    let host_ms_per_turn = (host_copies as f64 * HOST_COPY_S * 1000.0) / returning.max(1) as f64;
    println!(
        "| {} | B{}({}x) | {} | {} | {} | {} | {}+{}+{} | {} | {:.2}% | {:.1} | {} | {} | {} | \
         {}/{} | {} | {} | {} | {}/{}/{} | {}/{} | {} | {} ({:.3}) | {} | {} | {} | {} | {} | {} | {} | {:.0} |",
        arm.mode.label(),
        arm.max_batch,
        arm.hot_rows / arm.max_batch as i64,
        arm.lanes,
        arm.sessions,
        scan_label(arm.scan),
        arm.pages,
        arm.hot_rows,
        arm.device,
        arm.host,
        returning,
        cached_pct,
        uncached_per_turn,
        lost_turns,
        lost_exact,
        lost_reply,
        reply_hits,
        reply_expected,
        reply_stored_miss,
        refused,
        scratch,
        restores[0],
        restores[1],
        restores[2],
        dev_dem,
        host_dem,
        host_rep_stores,
        host_copies,
        host_ms_per_turn,
        run.serving.cached.len(),
        min_free,
        ev_exact,
        rep_ev_ring,
        bd.fmt_home(0),
        bd.fmt_home(1),
        bd.fmt_home(2),
        t0.elapsed().as_secs_f64() * 1000.0,
    );
}

/// Steady-state C128-C512 per-rank snapshot ratio report (577 = 64+512 vs 641 = 128+512).
/// Spec via `EMBER_RATIO_ARMS`: comma-separated
/// `mode:max_batch:lanes:sessions:hot+dev+host:pages:scan[:abi6]`
/// (`EMBER_RATIO_WARM` default 6 turns/session, `EMBER_RATIO_TURNS` default 2000).
#[test]
#[ignore = "report: C128-C512 snapshot-rows-per-live-lane steady-state measurement"]
fn c512_snapshot_ratio_report() {
    let work = Workload::load();
    let warm: usize = std::env::var("EMBER_RATIO_WARM")
        .ok()
        .map_or(6, |v| v.parse().expect("EMBER_RATIO_WARM"));
    let measured: usize = std::env::var("EMBER_RATIO_TURNS")
        .ok()
        .map_or(2_000, |v| v.parse().expect("EMBER_RATIO_TURNS"));
    let parse_scan = |s: &str| match s {
        "none" => Scan::None,
        p if p.starts_with('p') => Scan::Preamble(p[1..].parse().expect("pN")),
        c if c.starts_with('c') => Scan::Cold(c[1..].parse().expect("cN")),
        other => panic!("scan {other}"),
    };
    let arms: Vec<RatioArm> = match std::env::var("EMBER_RATIO_ARMS") {
        Ok(spec) => spec
            .split(',')
            .filter(|s| !s.trim().is_empty())
            .map(|entry| {
                let p: Vec<&str> = entry.trim().split(':').collect();
                let rows: Vec<i64> = p[4]
                    .split('+')
                    .map(|x| x.parse().expect("hot+dev+host"))
                    .collect();
                RatioArm {
                    mode: RatioMode::parse(p[0]),
                    max_batch: p[1].parse().expect("max_batch"),
                    lanes: p[2].parse().expect("lanes"),
                    sessions: p[3].parse().expect("sessions"),
                    hot_rows: rows[0],
                    device: rows[1],
                    host: rows[2],
                    pages: p[5].parse().expect("pages"),
                    scan: parse_scan(p[6]),
                    abi6: p.get(7).is_none_or(|v| *v != "noabi6"),
                }
            })
            .collect(),
        Err(_) => vec![
            // Raw 512 hot ring (no overflow): C128 (32/card), C256 (64/card), C512 (128/card)
            RatioArm {
                mode: RatioMode::Own,
                max_batch: 64,
                lanes: 32,
                sessions: 32,
                hot_rows: 512,
                device: 0,
                host: 0,
                pages: 78_400,
                scan: Scan::None,
                abi6: true,
            },
            RatioArm {
                mode: RatioMode::Own,
                max_batch: 64,
                lanes: 64,
                sessions: 64,
                hot_rows: 512,
                device: 0,
                host: 0,
                pages: 78_400,
                scan: Scan::None,
                abi6: true,
            },
            RatioArm {
                mode: RatioMode::Own,
                max_batch: 128,
                lanes: 128,
                sessions: 128,
                hot_rows: 512,
                device: 0,
                host: 0,
                pages: 78_400,
                scan: Scan::None,
                abi6: true,
            },
            // Device overflow only (511+256+0 — before deferred host pin lands or host clamped)
            RatioArm {
                mode: RatioMode::Own,
                max_batch: 64,
                lanes: 64,
                sessions: 64,
                hot_rows: 512,
                device: 256,
                host: 0,
                pages: 78_400,
                scan: Scan::None,
                abi6: true,
            },
            RatioArm {
                mode: RatioMode::Own,
                max_batch: 128,
                lanes: 128,
                sessions: 128,
                hot_rows: 512,
                device: 256,
                host: 0,
                pages: 78_400,
                scan: Scan::None,
                abi6: true,
            },
            RatioArm {
                mode: RatioMode::Own,
                max_batch: 128,
                lanes: 128,
                sessions: 256,
                hot_rows: 512,
                device: 256,
                host: 0,
                pages: 78_400,
                scan: Scan::None,
                abi6: true,
            },
            // Production default (511+256+2560): C256 (64) vs C512 (128), open sessions sweep
            RatioArm {
                mode: RatioMode::Own,
                max_batch: 64,
                lanes: 64,
                sessions: 64,
                hot_rows: 512,
                device: 256,
                host: 2560,
                pages: 78_400,
                scan: Scan::None,
                abi6: true,
            },
            RatioArm {
                mode: RatioMode::Own,
                max_batch: 128,
                lanes: 128,
                sessions: 128,
                hot_rows: 512,
                device: 256,
                host: 2560,
                pages: 78_400,
                scan: Scan::None,
                abi6: true,
            },
            RatioArm {
                mode: RatioMode::Own,
                max_batch: 128,
                lanes: 128,
                sessions: 256,
                hot_rows: 512,
                device: 256,
                host: 2560,
                pages: 78_400,
                scan: Scan::None,
                abi6: true,
            },
            RatioArm {
                mode: RatioMode::Own,
                max_batch: 128,
                lanes: 128,
                sessions: 384,
                hot_rows: 512,
                device: 256,
                host: 2560,
                pages: 78_400,
                scan: Scan::None,
                abi6: true,
            },
            RatioArm {
                mode: RatioMode::Own,
                max_batch: 128,
                lanes: 128,
                sessions: 512,
                hot_rows: 512,
                device: 256,
                host: 2560,
                pages: 78_400,
                scan: Scan::None,
                abi6: true,
            },
            RatioArm {
                mode: RatioMode::Own,
                max_batch: 128,
                lanes: 128,
                sessions: 128,
                hot_rows: 512,
                device: 256,
                host: 2560,
                pages: 78_400,
                scan: Scan::Preamble(32),
                abi6: true,
            },
            RatioArm {
                mode: RatioMode::Own,
                max_batch: 128,
                lanes: 128,
                sessions: 256,
                hot_rows: 512,
                device: 256,
                host: 2560,
                pages: 78_400,
                scan: Scan::Preamble(32),
                abi6: true,
            },
            // Unique sessions, recorded replies (open_sessions.py shape)
            RatioArm {
                mode: RatioMode::Rec,
                max_batch: 128,
                lanes: 128,
                sessions: 128,
                hot_rows: 512,
                device: 256,
                host: 0,
                pages: 78_400,
                scan: Scan::None,
                abi6: true,
            },
            RatioArm {
                mode: RatioMode::Rec,
                max_batch: 128,
                lanes: 128,
                sessions: 256,
                hot_rows: 512,
                device: 256,
                host: 0,
                pages: 78_400,
                scan: Scan::None,
                abi6: true,
            },
            RatioArm {
                mode: RatioMode::Rec,
                max_batch: 128,
                lanes: 128,
                sessions: 512,
                hot_rows: 512,
                device: 256,
                host: 2560,
                pages: 78_400,
                scan: Scan::None,
                abi6: true,
            },
            // Matched replicated ladder (--replicate shape)
            RatioArm {
                mode: RatioMode::Rep,
                max_batch: 64,
                lanes: 64,
                sessions: 64,
                hot_rows: 512,
                device: 256,
                host: 2560,
                pages: 78_400,
                scan: Scan::None,
                abi6: true,
            },
            RatioArm {
                mode: RatioMode::Rep,
                max_batch: 128,
                lanes: 128,
                sessions: 128,
                hot_rows: 512,
                device: 256,
                host: 2560,
                pages: 78_400,
                scan: Scan::None,
                abi6: true,
            },
            RatioArm {
                mode: RatioMode::Rep,
                max_batch: 128,
                lanes: 128,
                sessions: 128,
                hot_rows: 512,
                device: 256,
                host: 0,
                pages: 78_400,
                scan: Scan::None,
                abi6: true,
            },
        ],
    };
    println!(
        "| mode | pkg | lanes | sess | scan | pages | hot+dev+host | ret | cached% | uncached/t | \
         lost | lost_ex | lost_rep | rep_hit | rep_skip | ref | scr | rest p/d/h | dem d/h | \
         h_rstore | h_copy (ms/t) | res | min_free | ev_ex | rep_ev | hot_bd | dev_bd | host_bd | wall_ms |"
    );
    println!("|{}|", vec!["---"; 29].join("|"));
    for arm in arms {
        run_ratio_arm(&work, arm, warm, measured);
    }
}

/// Steady-state salted `--replicate` matched-ladder report at C512 (128 live
/// lanes/rank, 164 unique salted traces/rank wrapping back to turn 0, recorded
/// prompts diverging from generated replies). Exercises both
/// `publish_early_prefill_prefix` (immediate release of unused `snapshot_slot`
/// on exact full-prompt hits) and full-overflow interior fold ordering across
/// `512+256+{2560,1024,512,0}`.
#[test]
#[ignore = "report: C512 salted replicated matched-ladder exact-hit and overflow policy"]
fn c512_salted_replay_report() {
    let work = Workload::load();
    let sessions: usize = std::env::var("EMBER_SALTED_SESSIONS")
        .ok()
        .map_or(164, |v| v.parse().expect("EMBER_SALTED_SESSIONS"));
    let lanes: usize = std::env::var("EMBER_SALTED_LANES")
        .ok()
        .map_or(128, |v| v.parse().expect("EMBER_SALTED_LANES"));
    let host_tiers: Vec<i64> = match std::env::var("EMBER_SALTED_HOSTS") {
        Ok(spec) => spec
            .split(',')
            .filter(|s| !s.trim().is_empty())
            .map(|x| x.trim().parse().expect("host rows"))
            .collect(),
        Err(_) => vec![2560, 1024, 512, 0],
    };
    const GEN_REPLY_BIT: u32 = 1 << 30;
    println!(
        "| label | hot+dev+host | early_rel | turns | exact_hits | misses | miss% | cached% | \
         uncached/t | peak_resv | rest p/d/h | dem d/h | h_rstore | h_copy | res | ev_ex | \
         rep_ev | wall_ms |"
    );
    println!("|{}|", vec!["---"; 18].join("|"));
    for &host in &host_tiers {
        for early_rel in [false, true] {
            let t0 = std::time::Instant::now();
            let (mut serving, _) = boot_for(true, true, true);
            serving.mtp_catalog = Some(crate::serve::sim4::SimWideSpec::rehearsal().catalogue);
            serving.max_batch = lanes;
            serving.state_block_rows = 1;
            let slot_lo = lanes as i64 + 1;
            let slot_hi = slot_lo + 512 - 1;
            serving.slot_lo = slot_lo;
            serving.slot_hi = slot_hi;
            serving.snapshot_row_lo = slot_lo;
            serving.next_slot = slot_lo;
            install_overflow(&mut serving, 256, host);
            serving
                .prefix_boot
                .as_mut()
                .expect("trace boot")
                .capacity_pages = Some(78_400);
            serving.backed = Some(BackedPages {
                pages: 78_400,
                page_bytes: 8_704,
            });
            let pool = PagePool::new(78_400);
            serving.kv_pool = Some(pool.clone());
            serving.cache_now_override = Some(1);
            let mut run = Run {
                work: &work,
                serving,
                pool,
                host: HostModel {
                    budget: HOST_RANK_BYTES,
                    used: 0,
                    images: VecDeque::new(),
                },
                before: HashMap::new(),
                clock: 1,
                next_trace: 0,
                next_session: 1,
                next_shot: ONE_SHOT_BASE,
                host_stores: 0,
            };
            // Fixed salted pool (each of the `sessions` replicas keeps its salt
            // across passes, matching `ladder.py --strict --replicate`).
            let fixed: Vec<(usize, u32)> = (0..sessions)
                .map(|_| {
                    let s = run.fresh_session();
                    (s.trace, s.instance)
                })
                .collect();
            let total_pass_turns: usize = fixed.iter().map(|&(t, _)| work.traces[t].len()).sum();
            let mut turn_idx = vec![0usize; sessions];
            let mut cursor = 0usize;
            let mut turns = 0usize;
            let mut exact_hits = 0usize;
            let mut misses = 0usize;
            let mut prompt_tok = 0u64;
            let mut cached_tok = 0u64;
            let mut peak_resv = 0usize;
            let mut restores = [0usize; 3];
            let mut start_dem = 0u64;
            let mut start_hdem = 0u64;
            let mut start_hstore = 0u64;
            let mut start_ev_ex = 0u64;
            let mut start_rep_ev = 0u64;
            // Pass 0: full warm (plus one replay wave so every turn has `was_hit` warmed
            // identically to a 2-pass replay steady state); Pass 1: measured replay pass.
            let mut played_total = 0usize;
            let warm_target = total_pass_turns;
            let mut started = false;
            while turns < total_pass_turns {
                let measuring = played_total >= warm_target;
                if measuring && !started {
                    started = true;
                    if let Some(g) = run.serving.overflow_gauge() {
                        start_dem = g.demotions;
                        start_hdem = g.host_demotions;
                        start_ev_ex = g.evicted_exact;
                    }
                    start_hstore = run.host_stores;
                    start_rep_ev = run
                        .serving
                        .prefix_hook
                        .metrics()
                        .reply_evictions
                        .get("ring")
                        .copied()
                        .unwrap_or(0);
                }
                let width = lanes.min(sessions);
                let mut batch = Vec::with_capacity(width);
                for at in 0..width {
                    let sidx = (cursor + at) % sessions;
                    let (trace, instance) = fixed[sidx];
                    let turn = turn_idx[sidx];
                    let head = work.head(trace);
                    let raw = &work.traces[trace][turn].ids;
                    let ids = instance_ids(raw, head, instance);
                    let reply = work.replies[trace][turn].as_ref().map(|g| {
                        let mut out = instance_ids(g, 0, instance);
                        for tok in &mut out {
                            *tok |= GEN_REPLY_BIT;
                        }
                        out
                    });
                    batch.push((sidx, trace, turn, ids, reply));
                }
                cursor = (cursor + width) % sessions;
                // Stagger admission + immediate post-resume early release to model
                // continuous decode overlap (128 lanes decoding simultaneously).
                let mut inflight = Vec::with_capacity(width);
                for (slot_i, &(_, trace, turn, ref ids, _)) in batch.iter().enumerate() {
                    let input = &work.traces[trace][turn];
                    let mut adm = admit_turn(&mut run.serving, input, ids, width).ok();
                    run.count_host_stores();
                    park_departures(&run.serving, &mut run.before, &mut run.host);
                    if early_rel {
                        if let Some(a) = adm.as_mut() {
                            if a.resume.prefix_len == ids.len() {
                                let mut dummy = test_live(pair().0);
                                dummy.slot = slot_i as i64;
                                dummy.ids = ids.clone().into();
                                dummy.resume = a.resume;
                                dummy.prefix_ticket = a.ticket.take();
                                dummy.cache_boundary = 0;
                                dummy.pool_lease = run.pool.lease(1).ok();
                                dummy.state_arm = StateArm::Speculative;
                                let _ = run.serving.publish_early_prefill_prefix(&mut dummy);
                                if dummy.early_prefix_slot.is_some() {
                                    // `snapshot_slot` freed and `ticket` closed; finish_turn will
                                    // unpin `prefix_slot` without touching a reused `snapshot_slot`.
                                    a.resume.snapshot_slot = i64::MIN;
                                } else {
                                    a.ticket = dummy.prefix_ticket.take();
                                }
                            }
                        }
                    }
                    if measuring {
                        peak_resv = peak_resv.max(run.serving.reserved_snapshots.len());
                    }
                    inflight.push(adm);
                }
                for ((sidx, trace, turn, ids, reply), adm) in batch.into_iter().zip(inflight) {
                    let input = &work.traces[trace][turn];
                    if let Some(adm) = adm {
                        let home =
                            (adm.resume.prefix_len > 0).then(|| run.home(adm.resume.prefix_slot));
                        let cached = adm.resume.prefix_len;
                        let _ = finish_turn(
                            &mut run.serving,
                            &run.pool,
                            input,
                            &ids,
                            adm,
                            true,
                            reply.as_deref(),
                            true,
                            width,
                        );
                        run.count_host_stores();
                        park_departures(&run.serving, &mut run.before, &mut run.host);
                        if measuring && turns < total_pass_turns {
                            turns += 1;
                            prompt_tok += ids.len() as u64;
                            cached_tok += cached as u64;
                            if cached == ids.len() {
                                exact_hits += 1;
                            } else {
                                misses += 1;
                            }
                            if let Some(h) = home {
                                restores[h] += 1;
                            }
                        }
                    }
                    played_total += 1;
                    turn_idx[sidx] = (turn + 1) % work.traces[trace].len();
                }
                run.clock += WAVE_MS;
                run.serving.cache_now_override = Some(run.clock);
            }
            let g = run.serving.overflow_gauge().expect("overflow");
            let dem = g.demotions - start_dem;
            let hdem = g.host_demotions - start_hdem;
            let ddem = dem.saturating_sub(hdem);
            let hstore = run.host_stores - start_hstore;
            let hcopy = hdem + hstore + restores[2] as u64;
            let ev_ex = g.evicted_exact - start_ev_ex;
            let rep_ev = run
                .serving
                .prefix_hook
                .metrics()
                .reply_evictions
                .get("ring")
                .copied()
                .unwrap_or(0)
                - start_rep_ev;
            println!(
                "| salted-{sessions} | 512+256+{host} | {} | {turns} | {exact_hits} | {misses} | \
                 {:.1}% | {:.2}% | {:.1} | {peak_resv} | {}/{}/{} | {ddem}/{hdem} | {hstore} | \
                 {hcopy} | {} | {ev_ex} | {rep_ev} | {:.0} |",
                if early_rel { "on" } else { "off" },
                100.0 * misses as f64 / turns.max(1) as f64,
                100.0 * cached_tok as f64 / prompt_tok.max(1) as f64,
                prompt_tok.saturating_sub(cached_tok) as f64 / turns.max(1) as f64,
                restores[0],
                restores[1],
                restores[2],
                run.serving.cached.len(),
                t0.elapsed().as_secs_f64() * 1000.0,
            );
        }
    }
}
