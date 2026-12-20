use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::serve::Serving;

/// One gated entry a rank executed, in order: `(generation, ordinal, graph)`.
pub(crate) type LaunchRecord = (u64, u64, String);

/// The six named rank-local inputs the divergence fuzzer perturbs.
///
/// Each name is one read the production path makes on a rank thread. The
/// fuzzer changes exactly one of them, on exactly one rank, at one call of
/// the named seam; the step plan, the launch gate and the world front stay
/// production.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RankLocalInput {
    /// The sampled-token read at a decode step: the fail-closed `-1`.
    SampledToken,
    /// A decode readback that holds no token for the step.
    DecodeReadback,
    /// The front's pending-join counter, sampled before the boundary.
    PendingJoins,
    /// A page-growth/pool fact in the boundary report.
    PageGrowth,
    /// A session-cache lookup result at admission.
    CacheLookup,
    /// The rank's clock against a settle deadline.
    ClockDeadline,
}

impl RankLocalInput {
    pub(crate) const ALL: [Self; 6] = [
        Self::SampledToken,
        Self::DecodeReadback,
        Self::PendingJoins,
        Self::PageGrowth,
        Self::CacheLookup,
        Self::ClockDeadline,
    ];

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::SampledToken => "sampled-token",
            Self::DecodeReadback => "decode-readback",
            Self::PendingJoins => "pending-joins",
            Self::PageGrowth => "page-growth",
            Self::CacheLookup => "cache-lookup",
            Self::ClockDeadline => "clock-deadline",
        }
    }
}

/// One fuzzer injection: a named rank-local input, its rank and 1-based
/// ordinal. For the clock, `at` is the step-board round whose progress
/// deadline the rank observes, independent of the number of condvar wakes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Perturbation {
    pub input: RankLocalInput,
    pub rank: usize,
    pub at: u64,
}

/// The state one rank thread installs for the simulator.
pub(crate) struct Hooks {
    pub world: Arc<crate::rank_group::RankWorld>,
    pub rank: usize,
    /// This rank's next launch-gate ordinal. Every gated entry (a vote or a
    /// launch) advances it, exactly like `Cuda`'s lifetime counter.
    pub ordinal: u64,
    /// The ordered gated entries this rank executed.
    pub launches: Arc<Mutex<Vec<LaunchRecord>>>,
    /// Wall-clock pause per prefill launch, already speed-scaled.
    pub prefill_delay: Duration,
    /// Wall-clock pause per decode launch, already speed-scaled.
    pub decode_delay: Arc<dyn Fn(usize) -> Duration + Send + Sync>,
    /// Refuse the next restore row this rank reads (the replay's one-rank
    /// refusal). Set by [`arm_refusal`] and consumed once.
    pub refuse_next_state: std::cell::Cell<bool>,
    /// The fuzzer's one rank-local perturbation, or `None` for a normal
    /// replay. Only the targeted rank installs it.
    pub perturbation: Option<Perturbation>,
    /// Invocations of the perturbation's named seam on this rank.
    pub perturb_calls: std::cell::Cell<u64>,
    /// Whether the perturbation fired (shared by all four ranks).
    pub perturb_fired: Arc<AtomicBool>,
}

/// Whether the completion-header fault was consumed by the production MTP
/// read. One simulator world at a time; see `Sim_LOCK` in `sim`.
static COMPLETION_FAULT_FIRED: AtomicBool = AtomicBool::new(false);

thread_local! {
    static HOOKS: RefCell<Option<Hooks>> = const { RefCell::new(None) };
    // The cost probe measures the gate without charging for its SIM4 transcript.
    static QUIET_LAUNCH_LOG: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    // The prefill graphs this rank drove, `(slot, graph)` in order. A CPU
    // replay's prefill rung is not a gated launch, so the gate transcript
    // does not carry it.
    static PREFILL_LOG: RefCell<Vec<(i64, String)>> = const { RefCell::new(Vec::new()) };
    // The graph whose state-transfer completion-header read this rank
    // answers with the typed device-copy exhaustion, once. Armed on the
    // rank thread before its dispatch loop; the production MTP read calls
    // [`maybe_completion_unsettled`].
    static COMPLETION_READ_FAULT: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// Arm this rank thread's completion-header readback exhaustion: the next
/// state-transfer row for `graph` returns the same typed
/// [`crate::session::readback::Unsettled`] a device copy that never landed
/// returns. The CPU replay has no `Session`, so this is the one seam that
/// stands in for `read_record_header_at`'s failed read. Consumed once.
pub(crate) fn arm_completion_unsettled(graph: &str) {
    COMPLETION_FAULT_FIRED.store(false, Ordering::SeqCst);
    COMPLETION_READ_FAULT.with(|fault| {
        *fault.borrow_mut() = Some(graph.to_string());
    });
}

/// The injected readback error for this graph, if this rank was armed.
pub(crate) fn maybe_completion_unsettled(graph: &str) -> Option<anyhow::Error> {
    COMPLETION_READ_FAULT.with(|fault| {
        let mut fault = fault.borrow_mut();
        let matches = fault.as_deref() == Some(graph);
        if matches {
            *fault = None;
            COMPLETION_FAULT_FIRED.store(true, Ordering::SeqCst);
        }
        matches.then(|| {
            anyhow::Error::new(crate::session::readback::Unsettled {
                site: crate::session::readback::Site::CompletionHeader,
                copies: crate::session::RECOPY_LIMIT + 1,
                unlanded: 144,
                disagreements: 0,
            })
        })
    })
}

/// Whether the armed completion-header fault was consumed.
pub(crate) fn completion_fault_fired() -> bool {
    COMPLETION_FAULT_FIRED.load(Ordering::SeqCst)
}

/// Record one replayed prefill launch on a simulator rank thread.
pub(crate) fn note_prefill(slot: i64, graph: &str) {
    if active() {
        PREFILL_LOG.with(|log| log.borrow_mut().push((slot, graph.to_string())));
    }
}

/// This rank thread's prefill launches so far, emptying the log.
pub(crate) fn take_prefill_log() -> Vec<(i64, String)> {
    PREFILL_LOG.with(|log| std::mem::take(&mut *log.borrow_mut()))
}

struct HooksReset {
    previous: Option<Hooks>,
}

impl Drop for HooksReset {
    fn drop(&mut self) {
        let previous = self.previous.take();
        HOOKS.with(|slot| {
            slot.replace(previous);
        });
    }
}

/// Run `body` on this thread with the simulator hooks installed.
pub(crate) fn with_hooks<R>(hooks: Hooks, body: impl FnOnce() -> R) -> R {
    let previous = HOOKS.with(|slot| slot.replace(Some(hooks)));
    let _reset = HooksReset { previous };
    body()
}

struct QuietLaunchesReset(bool);

impl Drop for QuietLaunchesReset {
    fn drop(&mut self) {
        QUIET_LAUNCH_LOG.with(|quiet| quiet.set(self.0));
    }
}

/// Run `body` on this thread with the per-entry launch log disabled.
pub(crate) fn with_quiet_launches<R>(body: impl FnOnce() -> R) -> R {
    let previous = QUIET_LAUNCH_LOG.with(|quiet| quiet.replace(true));
    let _reset = QuietLaunchesReset(previous);
    body()
}

pub(crate) fn active() -> bool {
    HOOKS.with(|slot| slot.borrow().is_some())
}

/// The real launch-gate entry for one vote or graph launch, or `None`
/// when this thread is not a simulator rank (the pre-existing CPU replay
/// no-op).
pub(crate) fn gate_launch(
    serving: &Serving,
    fingerprint: ember_cuda::BatchFingerprint,
    graph: &str,
) -> Option<anyhow::Result<()>> {
    gate_entry(serving, fingerprint, graph)
}

fn gate_entry(
    serving: &Serving,
    fingerprint: ember_cuda::BatchFingerprint,
    graph: &str,
) -> Option<anyhow::Result<()>> {
    HOOKS.with(|slot| {
        let mut borrowed = slot.borrow_mut();
        let hooks = borrowed.as_mut()?;
        hooks.ordinal = hooks.ordinal.saturating_add(1);
        let identity = ember_cuda::LaunchIdentity::new(serving.generation, hooks.ordinal, graph);
        if !QUIET_LAUNCH_LOG.with(std::cell::Cell::get) {
            hooks.launches.lock().expect("sim4 launch log").push((
                serving.generation,
                hooks.ordinal,
                graph.to_string(),
            ));
        }
        let rank = hooks.rank;
        Some(hooks.world.gate().wait(rank, identity, fingerprint))
    })
}

/// The gate ordinal the next gated entry on this thread will carry.
///
/// The pre-staging agreement names the ordinal its dense decision will
/// enter the raw gate with. Production reads the device's lifetime
/// counter without consuming it; a CPU replay reads the simulator's own
/// counter, and a fixture with no simulator boots the first entry.
pub(crate) fn next_gate_ordinal() -> u64 {
    HOOKS.with(|slot| {
        slot.borrow()
            .as_ref()
            .map_or(1, |hooks| hooks.ordinal.saturating_add(1))
    })
}

/// Arm one rank's pre-staging divergence: its next agreement call swaps
/// its installed exact plan for the world's all-dense plan.
pub(crate) fn arm_decode_divergence() {
    DIVERGE_ONCE.with(|once| once.set(true));
}

/// Arm this rank's next lone-lane pipelining intent. The CPU replay always
/// refuses the one-lane pipeline (`QueueRefusal::CpuReplay`); production
/// decides it from rank-local facts, so a world can split on it (#998
/// c53032: rank 0 pipelined, rank 2 serial).
pub(crate) fn arm_pipeline_intent(pipeline: bool) {
    PIPELINE_ONCE.with(|once| once.set(Some(pipeline)));
}

/// The pipelining intent this rank votes: the armed one-shot, else `local`.
pub(crate) fn pipeline_intent(local: bool) -> bool {
    PIPELINE_ONCE.with(|once| once.take()).unwrap_or(local)
}

/// Let this thread's CPU replay reach the pipeline refusal's later checks
/// instead of stopping at `QueueRefusal::CpuReplay`, so a test can read
/// the refusal production would vote (#998). Never staged: the replay
/// still has no device to queue on.
pub(crate) fn set_replay_votes_pipeline(on: bool) {
    REPLAY_VOTES_PIPELINE.with(|cell| cell.set(on));
}

/// Whether [`set_replay_votes_pipeline`] is on for this thread.
pub(crate) fn replay_votes_pipeline() -> bool {
    REPLAY_VOTES_PIPELINE.with(std::cell::Cell::get)
}

thread_local! {
    /// This thread's one-shot divergence armed by the matrix.
    static DIVERGE_ONCE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// This thread's one-shot pipelining intent.
    static PIPELINE_ONCE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// This thread's replay reaches the full pipeline refusal.
    static REPLAY_VOTES_PIPELINE: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// The world's own all-dense plan for the installed boundary decision: a
/// valid executable decision with no speculative graph, covering every
/// planned lane. The agreement sees one rank with this intent and the
/// others' speculative intent over the same dense inputs.
fn diverge_to_dense(serving: &mut Serving) {
    if let Some(wide) = &mut serving.wide_round {
        assert!(wide.groups.iter().any(|group| group.spec.is_some()));
        let dense = Arc::make_mut(wide);
        dense.groups = vec![crate::serve::mtp::CohortGroup {
            kind: crate::serve::CohortKind::Dense,
            lanes: (0..dense.lanes.len()).collect(),
            spec: None,
        }];
        dense.priced = false;
    } else if let Some(legacy) = &mut serving.legacy_round {
        assert!(legacy.plan.is_some());
        let dense = Arc::make_mut(legacy);
        dense.kind = crate::serve::LegacyKind::Dense;
        dense.plan = None;
    } else {
        panic!("expected an installed speculative decision");
    }
}

/// The matrix's pre-staging fault seam: on the armed rank's next agreement
/// call, replace its installed exact decision with the all-dense plan.
pub(crate) fn before_decode_agreement(serving: &mut Serving, _live: &[crate::serve::Live]) {
    if DIVERGE_ONCE.with(|once| once.replace(false)) {
        diverge_to_dense(serving);
    }
}

/// `SIM4_TRACE_STORE=1` prints each session-cache store's inputs, for
/// diagnosing why a replay turn did not advance the cached span.
pub(crate) fn trace_store(
    ids: usize,
    boundary: usize,
    session_boundary: usize,
    snapshot_slot: i64,
    resident: usize,
) {
    if std::env::var_os("SIM4_TRACE_STORE").is_none() {
        return;
    }
    eprintln!(
        "[ sim4 store ] prompt {ids} boundary {boundary} session_boundary {} \
         snapshot {snapshot_slot} resident {resident}",
        session_boundary
    );
}

/// The first token a scripted prefill publishes for `slot`.
pub(crate) fn prefill_token(slot: i64) -> Option<u32> {
    HOOKS.with(|slot_hooks| {
        slot_hooks.borrow().as_ref()?;
        Some(sim_token(slot, 0))
    })
}

/// A deterministic non-special token: printable ASCII, so the real
/// tokenizer renders it and a cross-rank body comparison sees the same
/// text on every rank (the slot and step are identical across ranks).
pub(crate) fn sim_token(slot: i64, step: usize) -> u32 {
    // The replay tokenizer maps 0x61..=0x7a (a-z) to ids 66..=91; a letter
    // round-trips through decode/encode, so a client that echoes the answer
    // reproduces the same ids and the session cache can store the span.
    let mixed = (slot as u32)
        .wrapping_mul(37)
        .wrapping_add((step as u32).wrapping_mul(11));
    66 + mixed % 26
}

/// The sampled token for one lane's decode step.
pub(crate) fn decode_token(slot: i64, step: usize) -> u32 {
    sim_token(slot, step)
}

/// Arm a one-rank refusal: the next restore row this rank reads is
/// corrupt, so the world retires that lane on every rank at the next plan.
pub(crate) fn arm_refusal() {
    HOOKS.with(|slot_hooks| {
        if let Some(hooks) = slot_hooks.borrow().as_ref() {
            hooks.refuse_next_state.set(true);
        }
    });
}

/// Corrupt one restore completion row when this rank is armed. `kind` is
/// the graph's contract kind; only a restore is refused.
pub(crate) fn maybe_refused_row(
    kind: u64,
    row: ember_core::completion::RecordHeader,
) -> ember_core::completion::RecordHeader {
    HOOKS.with(|slot_hooks| {
        let borrowed = slot_hooks.borrow();
        let Some(hooks) = borrowed.as_ref() else {
            return row;
        };
        if kind != crate::contract_stage::kind::RESTORE || !hooks.refuse_next_state.get() {
            return row;
        }
        hooks.refuse_next_state.set(false);
        ember_core::completion::RecordHeader {
            generation: row.generation.wrapping_add(1),
            ..row
        }
    })
}

/// Count one invocation of `input`'s seam on this thread and report whether
/// this invocation is the configured injection. A non-target rank or a
/// different input name never consumes the ordinal.
fn injection_fires(hooks: &Hooks, input: RankLocalInput) -> bool {
    let Some(perturbation) = hooks.perturbation else {
        return false;
    };
    if perturbation.input != input || perturbation.rank != hooks.rank {
        return false;
    }
    let call = hooks.perturb_calls.get().saturating_add(1);
    hooks.perturb_calls.set(call);
    if call != perturbation.at {
        return false;
    }
    hooks.perturb_fired.store(true, Ordering::SeqCst);
    true
}

/// `sampled-token`: make this rank's sampled-token read reach the
/// fail-closed `-1` sentinel at the configured decode step. The production
/// settle, the reduced-cohort vote and every later step are unchanged.
pub(crate) fn maybe_settle_lane(live: &mut [crate::serve::Live]) {
    if live.is_empty() {
        return;
    }
    HOOKS.with(|slot| {
        let borrowed = slot.borrow();
        let Some(hooks) = borrowed.as_ref() else {
            return;
        };
        if !injection_fires(hooks, RankLocalInput::SampledToken) {
            return;
        }
        if let Some(lane) = live.last_mut() {
            lane.pending = -1;
        }
    });
}

/// `decode-readback`: make this rank's readback publish no token at the
/// configured decode step. The production publication tail fails that lane
/// on this rank alone.
pub(crate) fn maybe_stale_publication(sampled: &mut [i64]) {
    if sampled.is_empty() {
        return;
    }
    HOOKS.with(|slot| {
        let borrowed = slot.borrow();
        let Some(hooks) = borrowed.as_ref() else {
            return;
        };
        if !injection_fires(hooks, RankLocalInput::DecodeReadback) {
            return;
        }
        if let Some(token) = sampled.last_mut() {
            *token = -1;
        }
    });
}

/// `pending-joins`: make this rank's sample of the front's pending-join
/// counter read one higher than the shared counter at the configured
/// boundary. The counter itself is not mutated.
pub(crate) fn sample_pending_joins(raw: usize) -> usize {
    HOOKS.with(|slot| {
        let borrowed = slot.borrow();
        let Some(hooks) = borrowed.as_ref() else {
            return raw;
        };
        if injection_fires(hooks, RankLocalInput::PendingJoins) {
            raw.saturating_add(1)
        } else {
            raw
        }
    })
}

/// `page-growth`: report one live lane as unfundable by this rank's pool
/// at the configured boundary. The step plan sees the fact and retires the
/// lane on every rank like any other `PoolExhausted` report.
pub(crate) fn maybe_force_pool_exhausted(
    exhausted: &mut std::collections::BTreeSet<i64>,
    live: &[crate::serve::Live],
) {
    let Some(slot) = live
        .iter()
        .rev()
        .find(|lane| !lane.done && !lane.stopped)
        .map(|lane| lane.slot)
    else {
        return;
    };
    HOOKS.with(|slot_hooks| {
        let borrowed = slot_hooks.borrow();
        let Some(hooks) = borrowed.as_ref() else {
            return;
        };
        if injection_fires(hooks, RankLocalInput::PageGrowth) {
            exhausted.insert(slot);
        }
    });
}

/// `cache-lookup`: make this rank's session-cache lookup return a miss at
/// the configured plan-allowed hit, ignoring the hit the plan allowed. A
/// request the plan already refused is not a lookup result.
pub(crate) fn cache_lookup_allows_hit(allow_hit: bool) -> bool {
    if !allow_hit {
        return false;
    }
    HOOKS.with(|slot| {
        let borrowed = slot.borrow();
        let Some(hooks) = borrowed.as_ref() else {
            return allow_hit;
        };
        !injection_fires(hooks, RankLocalInput::CacheLookup)
    })
}

/// Whether this replay's perturbation needs the production
/// `request_pending_token` sentinel path even though the scripted workload
/// does not declare the buffer. The two decode inputs are the only ones
/// that read it.
pub(crate) fn pending_sentinel_enabled() -> bool {
    HOOKS.with(|slot| {
        slot.borrow().as_ref().is_some_and(|hooks| {
            matches!(
                hooks.perturbation.map(|case| case.input),
                Some(RankLocalInput::SampledToken | RankLocalInput::DecodeReadback)
            )
        })
    })
}

/// Pause for one prefill launch (the injected 270 ms at the replay speed).
pub(crate) fn sleep_prefill() {
    let delay = HOOKS.with(|slot| slot.borrow().as_ref().map(|h| h.prefill_delay));
    if let Some(delay) = delay {
        if !delay.is_zero() {
            std::thread::sleep(delay);
        }
    }
}

/// Pause for one decode launch of `width` lanes (6-23 ms at the replay
/// speed).
pub(crate) fn sleep_decode(width: usize) {
    let delay = HOOKS.with(|slot| {
        slot.borrow()
            .as_ref()
            .map(|hooks| (hooks.decode_delay)(width))
    });
    if let Some(delay) = delay {
        if !delay.is_zero() {
            std::thread::sleep(delay);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_hooks(world: &Arc<crate::rank_group::RankWorld>, ordinal: u64) -> Hooks {
        Hooks {
            world: Arc::clone(world),
            rank: 0,
            ordinal,
            launches: Arc::new(Mutex::new(Vec::new())),
            prefill_delay: Duration::ZERO,
            decode_delay: Arc::new(|_| Duration::ZERO),
            refuse_next_state: std::cell::Cell::new(false),
            perturbation: None,
            perturb_calls: std::cell::Cell::new(0),
            perturb_fired: Arc::new(AtomicBool::new(false)),
        }
    }

    #[test]
    fn with_hooks_restores_previous_state_when_body_panics() {
        let world = Arc::new(crate::rank_group::RankWorld::new(vec![0]).expect("world"));
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            with_hooks(test_hooks(&world, 9), || {
                assert!(active(), "hooks are installed for the body");
                panic!("expected test unwind");
            });
        }));
        assert!(panicked.is_err(), "the body must unwind through with_hooks");
        assert!(!active(), "a panicking body left simulator hooks installed");
        assert_eq!(
            next_gate_ordinal(),
            1,
            "the stale hooks' ordinal leaked to the next fixture"
        );
    }

    #[test]
    fn with_quiet_launches_restores_the_previous_flag_when_body_panics() {
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            with_quiet_launches(|| {
                assert!(QUIET_LAUNCH_LOG.with(std::cell::Cell::get));
                panic!("expected test unwind");
            });
        }));
        assert!(
            panicked.is_err(),
            "the body must unwind through with_quiet_launches"
        );
        assert!(
            !QUIET_LAUNCH_LOG.with(std::cell::Cell::get),
            "a panicking body left the launch log quiet"
        );
    }
}
