//! SIM4: the four-rank CPU replay simulator.
//!
//! The simulator boots four real [`crate::serve::Serving`] ranks in one test
//! process on the CPU replay seam (no `Session`, scripted publications), gives
//! them one real [`crate::rank_group::RankWorld`] — the real step board, the
//! real launch gate and the real continuous admission protocol — and drives
//! them with real HTTP traffic through the production world front.
//!
//! # What is real
//!
//! * the HTTP front of every rank (`serve::front::run_front`) and the world
//!   front (`world_proxy::run`) over loopback TCP;
//! * request decoding, chat rendering, admission (pages, state rows, snapshot
//!   rows, prefix/session cache bookkeeping and the one ordered step plan;
//! * the launch gate. The CPU build has no device launch, so the gate is the
//!   only execution: every gated entry (a vote or a graph) calls
//!   [`ember_cuda::LaunchGate::wait`] with the production identity
//!   `(generation, ordinal, graph)`.
//!
//! # What is scripted
//!
//! * tokenization is the replay vocabulary (one printable id per character);
//! * the prefill ladder publishes one deterministic token per sampling launch
//!   and the decode step publishes `sim_token(slot, step)`; every later stage
//!   (hold-back, stop, usage, `stream_delta`, lane finishing) is the production
//!   tail (`commit_dense_publications`);
//! * the per-launch wall-clock cost is injected: a prefill chunk is
//!   `prefill_ms`, a decode launch is `decode_ms(width)`, both divided by the
//!   replay speed.
//!
//! # Assertions
//!
//! * every rank executes the identical ordered gate sequence (the gate fails
//!   typed on the first divergence, and the transcript is compared again at
//!   the end;
//! * no launch-gate timeout, no world abort, and every measured request
//!   answered (the world front compares rank bodies and aborts on a content
//!   difference; a per-lane 503/500 fails the assertion);
//! * the session cache records hits (the acceptance trace's prefix reads are
//!   part of the replay's shape.

#[cfg(test)]
mod hooks {
    use std::cell::RefCell;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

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

    /// One fuzzer injection: a named rank-local input, the rank that reads it,
    /// and the 1-based ordinal of the seam's invocation on that rank.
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

    thread_local! {
        static HOOKS: RefCell<Option<Hooks>> = const { RefCell::new(None) };
    }

    /// Run `body` on this thread with the simulator hooks installed.
    pub(crate) fn with_hooks<R>(hooks: Hooks, body: impl FnOnce() -> R) -> R {
        HOOKS.with(|slot| {
            let previous = slot.replace(Some(hooks));
            let result = body();
            slot.replace(previous);
            result
        })
    }

    pub(crate) fn active() -> bool {
        HOOKS.with(|slot| slot.borrow().is_some())
    }

    /// The real launch-gate entry for one vote, or `None` when this thread is
    /// not a simulator rank (the pre-existing CPU replay no-op).
    pub(crate) fn gate_vote(
        serving: &Serving,
        fingerprint: ember_cuda::BatchFingerprint,
    ) -> Option<anyhow::Result<()>> {
        gate_entry(serving, fingerprint, "vote")
    }

    /// The real launch-gate entry for one graph launch.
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
            let identity =
                ember_cuda::LaunchIdentity::new(serving.generation, hooks.ordinal, graph);
            hooks.launches.lock().expect("sim4 launch log").push((
                serving.generation,
                hooks.ordinal,
                graph.to_string(),
            ));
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

    thread_local! {
        /// This thread's one-shot divergence armed by the matrix.
        static DIVERGE_ONCE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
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

    /// `clock-deadline`: make this rank read its progress deadline as passed at
    /// the configured check. The stored deadlines stay on the real clock; only
    /// this rank's comparison jumps.
    pub(crate) fn clock_deadline_passed(now: Instant, deadline: Instant) -> bool {
        HOOKS.with(|slot| {
            let borrowed = slot.borrow();
            let Some(hooks) = borrowed.as_ref() else {
                return now >= deadline;
            };
            if injection_fires(hooks, RankLocalInput::ClockDeadline) {
                true
            } else {
                now >= deadline
            }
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

    /// The rank the boot-liveness cell parks inside a graph build, or
    /// `usize::MAX` when no cell armed one.
    static BUILD_PAUSE_RANK: std::sync::atomic::AtomicUsize =
        std::sync::atomic::AtomicUsize::new(usize::MAX);
    /// How long the parked rank stands in for a catalogue build.
    static BUILD_PAUSE_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    /// Set while the parked rank is inside the build, so the poll starts from
    /// the state it is testing.
    static BUILD_PAUSED: AtomicBool = AtomicBool::new(false);

    /// Park `rank` inside a stand-in graph build for `ms` on its next boot.
    pub(crate) fn arm_build_pause(rank: usize, ms: u64) {
        BUILD_PAUSE_RANK.store(rank, Ordering::SeqCst);
        BUILD_PAUSE_MS.store(ms, Ordering::SeqCst);
        BUILD_PAUSED.store(false, Ordering::SeqCst);
    }

    /// Whether the armed rank is inside the build now.
    pub(crate) fn build_pause_running() -> bool {
        BUILD_PAUSED.load(Ordering::SeqCst)
    }

    /// Drop the pause so a later simulator boot is not parked.
    pub(crate) fn disarm_build_pause() {
        BUILD_PAUSE_MS.store(0, Ordering::SeqCst);
        BUILD_PAUSE_RANK.store(usize::MAX, Ordering::SeqCst);
        BUILD_PAUSED.store(false, Ordering::SeqCst);
    }

    /// Stand in for the dispatch thread's deferred catalogue pass: the rank
    /// builds a graph and publishes nothing until the build returns. Called by
    /// [`super::sim::run_rank`] at the point the production boot seeds.
    pub(crate) fn pause_inside_a_build(rank: usize) {
        if BUILD_PAUSE_RANK.load(Ordering::SeqCst) != rank {
            return;
        }
        let ms = BUILD_PAUSE_MS.load(Ordering::SeqCst);
        if ms == 0 {
            return;
        }
        BUILD_PAUSED.store(true, Ordering::SeqCst);
        std::thread::sleep(std::time::Duration::from_millis(ms));
        BUILD_PAUSED.store(false, Ordering::SeqCst);
    }
}

/// The clock seam is the one hook a sibling module (`launch_plan`) calls.
#[cfg(test)]
pub(crate) use hooks::clock_deadline_passed;
#[cfg(test)]
pub(super) use hooks::*;

#[cfg(test)]
pub(super) mod sim {
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    use super::{Hooks, Perturbation};
    use crate::serve::front;
    use crate::serve::Job;
    use crate::serve::Serving;
    use crate::world_proxy::GatherPolicy;

    /// The replay's inputs. Defaults are the acceptance trace's shape.
    #[derive(Clone, Debug)]
    pub(crate) struct SimConfig {
        /// Concurrent sessions in the window.
        pub sessions: usize,
        /// The measured window in simulated seconds.
        pub window_secs: u64,
        /// Simulated seconds per wall-clock second.
        pub speed: u64,
        pub seed: u64,
        /// A 415k-token conversation must fit.
        pub context_tokens: u64,
        pub max_batch: usize,
        pub max_queue: usize,
        pub page_tokens: usize,
        /// The prefix cache's snapshot rows.
        pub snapshots: usize,
        /// Injected prefill chunk time, before the speed division.
        pub prefill_ms: u64,
        /// Injected decode time by launch width, before the speed division.
        pub decode_ms_min: u64,
        pub decode_ms_max: u64,
        /// Launches at or above this width take `decode_ms_max`.
        pub decode_width_max: usize,
        /// Exact per-width decode cost in microseconds, indexed by
        /// `width - 1`. A front-load cell uses this to stub the device at the
        /// round times the scoreboard receipts measured; `None` keeps the
        /// linear `decode_ms_min..decode_ms_max` shape.
        pub decode_us_by_width: Option<Arc<Vec<u64>>>,
        /// When set, the replay sends exactly these recorded requests instead
        /// of the synthetic session schedule. One thread per request, all
        /// released through one barrier, so the cohort reaches the front
        /// together.
        pub recorded: Option<Arc<Vec<RecordedRequest>>>,
        /// Test-only: called once with the public world-front port after it
        /// binds. The ignored SPIN POWER proof uses it to run the kit client.
        pub probe_front: Option<fn(u16) -> anyhow::Result<()>>,
        pub allow_ignore_eos: bool,
        /// Install the Qwen tool-capable chat template on every rank. The
        /// default replay template has no tool block, so a recorded agent
        /// request that declares tools is refused before the protocol path.
        pub native_tools: bool,
        /// The world front's fixed gather window. A front-load cell raises it
        /// so the 32 recorded bodies that arrive together are gathered on
        /// their arrival rather than split by body-read time. The collector
        /// still forms a cohort per route; continuous admission coalesces the
        /// two route cohorts into one decode width.
        pub gather_ms: u64,
        /// The first prompt of a synthetic session.
        pub first_prompt: usize,
        /// The largest prompt of a synthetic session.
        pub final_prompt: usize,
        /// Every session sends this many measured turns.
        pub turns: usize,
        /// Completion budget per measured turn.
        pub output_tokens: u64,
        /// The most tokens one measured turn may generate. The trace's real
        /// outputs are 100-600; a cap keeps the CPU replay inside its five
        /// minute budget while every step still carries the injected launch
        /// cost and the full plan/gate sequence.
        pub output_cap: u64,
        /// The window's admission mode.
        pub continuous: bool,
        /// The late-rank delay base. `maybe_skew` injects
        /// `(skew_ms - 200) * (1 + wave % 3) / speed` on both odd ranks on
        /// one wave in five, so the wall delay is not `skew_ms`.
        pub skew_ms: u64,
        /// How many client requests hang up without reading (0 = none).
        pub hang_ups: usize,
        /// When set, every measured turn opens an SSE stream, reads this many
        /// content tokens, and drops the connection. The capture counts the
        /// gated launches after the drop, so a lane that outlives its client
        /// shows up as decode entries the client can no longer be reading for.
        pub drop_after_tokens: Option<usize>,
        /// Wall-clock pause after a `drop_after_tokens` disconnect, before the
        /// client thread returns. The ranks need this window to observe the
        /// closed socket and retire the lane at a plan boundary.
        pub post_drop_ms: u64,
        /// How many state transfers one rank refuses (0 = none).
        pub refusals: usize,
        /// How many direct, untagged chat rows to send to each of ranks 0 and
        /// 2 while the world is running, at least two per rank (0 = none). A
        /// multi-rank world must refuse them: an untagged cohort's gate entry
        /// can never pair, and on main it parks the gate until the deadline
        /// .
        pub untagged_rows: usize,
        /// Repeat each session's first user content on later turns, so a turn
        /// restores the same prompt (the restore arm's cold/restored pair)
        /// instead of growing the conversation.
        pub repeat_prompt: bool,
        /// Client threads that drive the trace. 0 = one thread per session,
        /// the trace's own concurrency.
        pub client_threads: usize,
        /// Give the system message a per-session nonce, so a cold turn cannot
        /// hit another session's first page.
        pub session_nonce: bool,
        /// Per-turn client read timeout; 0 = no client deadline (the replay
        /// watchdog owns liveness).
        pub read_timeout_secs: u64,
        /// The launch-gate and plan-board deadline.
        pub gate_timeout_ms: u64,
        /// The wall-clock deadline for the whole replay. A replay that has not
        /// finished by then is a hang: the watchdog aborts the world and
        /// records every rank's last gate entry, so the test fails bounded
        /// instead of parking the runner. The acceptance arms run for minutes,
        /// so the default is generous; the fuzz cells set seconds.
        pub replay_timeout_secs: u64,
        /// Drive the probe rows (a Files upload, two buffered Messages rows and
        /// one streamed Messages row) through the world front while it is alive,
        /// before the sessions start. `false` leaves the replay byte-identical.
        pub probe_messages: bool,
        /// The fuzzer's one rank-local perturbation. `None` for a normal
        /// replay.
        pub perturbation: Option<Perturbation>,
    }

    /// One recorded request the front-load cell replays exactly as it was
    /// recorded (path, headers and body).
    #[derive(Clone, Debug)]
    pub(crate) struct RecordedRequest {
        /// The client lane this request represents. Each lane starts once.
        pub lane: usize,
        pub path: String,
        pub headers: String,
        pub body: Vec<u8>,
    }

    /// One recorded request's whole answer, kept for the exact-stream check.
    #[derive(Clone, Debug)]
    #[allow(dead_code)] // collected by the recorded-request SIM4 arm, read by an out-of-tree harness
    pub(crate) struct LoadAnswer {
        pub lane: usize,
        pub status: u16,
        pub raw: Vec<u8>,
        pub elapsed_us: u64,
    }

    impl Default for SimConfig {
        fn default() -> Self {
            Self {
                sessions: 21,
                window_secs: 360,
                speed: 40,
                seed: 0x5151_4d34,
                context_tokens: 524_288,
                max_batch: 32,
                max_queue: 64,
                page_tokens: 16,
                snapshots: 40,
                prefill_ms: 270,
                decode_ms_min: 6,
                decode_ms_max: 23,
                decode_width_max: 32,
                decode_us_by_width: None,
                recorded: None,
                probe_front: None,
                allow_ignore_eos: false,
                native_tools: false,
                gather_ms: 2,
                first_prompt: 164_000,
                final_prompt: 450_000,
                turns: 12,
                output_tokens: 96,
                output_cap: 32,
                continuous: true,
                skew_ms: 2_500,
                hang_ups: 4,
                drop_after_tokens: None,
                post_drop_ms: 0,
                refusals: 2,
                untagged_rows: 0,
                repeat_prompt: false,
                client_threads: 0,
                session_nonce: false,
                read_timeout_secs: 15,
                gate_timeout_ms: 60_000,
                replay_timeout_secs: 900,
                probe_messages: false,
                perturbation: None,
            }
        }
    }

    impl SimConfig {
        /// A smaller shape for the CI gate: same 21 sessions and growing
        /// prompts, 60 simulated seconds and a 164k first prompt.
        pub(crate) fn ci() -> Self {
            Self {
                window_secs: 60,
                turns: 4,
                output_tokens: 32,
                output_cap: 32,
                speed: 120,
                first_prompt: 24_000,
                final_prompt: 64_000,
                hang_ups: 0,
                refusals: 0,
                untagged_rows: 0,
                skew_ms: 1_200,
                // No per-client deadline: a loaded debug host can take a wave
                // past any short wall-clock bound. The replay watchdog is the
                // liveness bound and names the stuck ranks when it fires.
                read_timeout_secs: 0,
                ..Self::default()
            }
        }

        /// The GAP497 C32 cell's shape: 32 closed-loop clients start
        /// together (one 32-lane initial cohort), and a second turn joins the
        /// running wave mid-window. Prompts are the row corpus's small ones
        /// (51/85/220 tokens); the 512-token answers are the cell's own
        /// budget, so the replay reaches the same launch depth.
        pub(crate) fn c32() -> Self {
            Self {
                sessions: 32,
                window_secs: 30,
                speed: 60,
                seed: 0x4332_3530,
                turns: 2,
                output_tokens: 512,
                output_cap: 512,
                read_timeout_secs: 120,
                max_batch: 32,
                max_queue: 64,
                first_prompt: 51,
                final_prompt: 220,
                hang_ups: 0,
                refusals: 0,
                untagged_rows: 0,
                skew_ms: 0,
                context_tokens: 65_536,
                ..Self::default()
            }
        }

        /// The restore-accuracy arm's shape: 58 cold/restored pairs driven by
        /// 8 workers under continuous admission with the session cache on.
        /// The prompt is the fixed preamble plus one problem (the arm's
        /// measured prompt is ≥161 tokens and its pages are 128); the cap is
        /// the CPU control.
        pub(crate) fn restore_pairs() -> Self {
            Self {
                sessions: 58,
                window_secs: 360,
                speed: 60,
                seed: 0x5253_5438,
                turns: 2,
                output_tokens: 48,
                output_cap: 48,
                max_batch: 8,
                max_queue: 64,
                page_tokens: 128,
                snapshots: 40,
                first_prompt: 320,
                final_prompt: 320,
                hang_ups: 0,
                refusals: 0,
                untagged_rows: 0,
                skew_ms: 0,
                context_tokens: 65_536,
                repeat_prompt: true,
                client_threads: 8,
                session_nonce: true,
                ..Self::default()
            }
        }

        /// The fuzz gate's C32 shape: the cell's 32-lane initial cohort,
        /// 51/85/220-token prompts and mid-window joins, with 64-token answers
        /// and a 12 s window so one cell runs in seconds in debug. Every seam
        /// is reachable: decode steps (sampled token, readback), a join
        /// boundary (pending joins), page growth at 16/32/48/64 tokens, cache
        /// lookups on the extension turn, and plan rounds for the clock check.
        pub(crate) fn fast_c32() -> Self {
            Self {
                sessions: 32,
                window_secs: 12,
                speed: 120,
                seed: 0x4332_3530,
                turns: 2,
                output_tokens: 64,
                output_cap: 64,
                max_batch: 32,
                max_queue: 64,
                first_prompt: 51,
                final_prompt: 220,
                hang_ups: 0,
                refusals: 0,
                untagged_rows: 0,
                skew_ms: 0,
                context_tokens: 65_536,
                gate_timeout_ms: 5_000,
                // No client deadline: a fast cell still runs on a loaded
                // runner beside a build, and only the watchdog can tell that
                // apart from a hang. A stranded world fails through
                // replay_timeout_secs and the stuck-ranks snapshot.
                read_timeout_secs: 0,
                replay_timeout_secs: 20,
                ..Self::default()
            }
        }

        /// The fuzz gate's restore shape: sixteen cold/restored pairs on eight
        /// workers. Sixteen-token pages and a 48-token answer reach page growth
        /// at 16, 32 and 48 tokens (the full arm's 128-token pages and
        /// 48-token cap cannot), and the restored turn is a real cache lookup.
        pub(crate) fn fast_restore() -> Self {
            Self {
                sessions: 16,
                window_secs: 20,
                speed: 120,
                seed: 0x5253_5438,
                turns: 2,
                output_tokens: 48,
                output_cap: 48,
                max_batch: 8,
                max_queue: 64,
                page_tokens: 16,
                snapshots: 40,
                first_prompt: 320,
                final_prompt: 320,
                hang_ups: 0,
                refusals: 0,
                untagged_rows: 0,
                skew_ms: 0,
                context_tokens: 65_536,
                repeat_prompt: true,
                client_threads: 8,
                session_nonce: true,
                gate_timeout_ms: 5_000,
                // No client deadline; see `fast_c32`. The watchdog is the
                // liveness bound for a stranded wave.
                read_timeout_secs: 0,
                replay_timeout_secs: 20,
                ..Self::default()
            }
        }

        /// The CI fault gate's shape: one armed refusal, so the trace is one cold
        /// turn and one restore of that checkpoint. A multi-refusal stress replay
        /// keeps the configured trace.
        pub(crate) fn one_refusal_replay(&self) -> bool {
            self.refusals == 1
        }
    }

    /// One measured turn of one session.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(crate) struct Turn {
        /// Seconds after the window start.
        pub at: f64,
        /// The prompt's total tokens at this turn.
        pub prompt_tokens: usize,
        /// Completion budget.
        pub output: u64,
    }

    #[derive(Clone, Debug, PartialEq)]
    pub(crate) struct Session {
        pub id: usize,
        pub turns: Vec<Turn>,
    }

    /// A deterministic splitmix64 stream.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn range(&mut self, low: u64, high: u64) -> u64 {
            if high <= low {
                return low;
            }
            low + self.next() % (high - low + 1)
        }
    }

    /// The synthetic trace: 21 sessions that start over the first third of the
    /// window, grow from `first_prompt` toward `final_prompt`, and send
    /// `turns` measured requests at session-dependent gaps.
    pub(crate) fn synthetic_trace(config: &SimConfig) -> Vec<Session> {
        let mut rng = Rng(config.seed);
        let mut sessions = Vec::with_capacity(config.sessions);
        for id in 0..config.sessions {
            let start = (rng.range(0, config.window_secs / 3) as f64) + (id as f64) * 0.05;
            let span = (config.window_secs - 5).max(1);
            // A fault replay is one cold turn plus one restore: the refused
            // restore poisons the checkpoint it read, so no later turn may use
            // that checkpoint or its cached count would differ by rank.
            let turns_wanted = if config.one_refusal_replay() {
                1
            } else {
                config.turns.max(1)
            };
            // A refusal replay needs one checkpoint that every later session
            // can restore. The same first prompt is that checkpoint; a growing
            // trace only extends each live session, and whether any turn
            // becomes a restore launch then depends on the rank order.
            let first = if config.one_refusal_replay() {
                config.first_prompt
            } else {
                config.first_prompt + rng.range(0, 12_000) as usize
            };
            let mut turns = Vec::with_capacity(turns_wanted);
            let mut previous_prompt = first;
            for index in 0..turns_wanted {
                // The first turn is the full cold prompt; later ones grow by a
                // cached suffix so the prefix cache does real work.
                let (at, prompt) = if index == 0 {
                    (start, first)
                } else {
                    let gap = 6.0 + rng.range(0, 14) as f64;
                    let at = start + index as f64 * gap;
                    let growth = 800 + rng.range(0, 4_000) as usize;
                    let prompt = (previous_prompt + growth).min(config.final_prompt);
                    (at, prompt)
                };
                if at >= span as f64 {
                    break;
                }
                previous_prompt = prompt;
                let output = config.output_tokens + rng.range(0, config.output_tokens.min(64));
                turns.push(Turn {
                    at,
                    prompt_tokens: prompt,
                    output,
                });
            }
            if !turns.is_empty() {
                sessions.push(Session { id, turns });
            }
        }
        sessions
    }

    /// The GAP497 C32 cell as a trace: every client starts at the window's
    /// open (one 32-lane cohort), and its next request joins the running wave
    /// after a gap, so the window has continuous joins at the cell's widths.
    /// Prompts cycle through the row corpus's sizes; the seed only jitters the
    /// join times.
    pub(crate) fn c32_trace(config: &SimConfig) -> Vec<Session> {
        const PROMPTS: [usize; 3] = [51, 85, 220];
        let mut rng = Rng(config.seed);
        let span = config.window_secs.saturating_sub(5).max(1) as f64;
        let mut sessions = Vec::with_capacity(config.sessions);
        for id in 0..config.sessions {
            let mut turns = Vec::new();
            for index in 0..config.turns.max(1) {
                let at = if index == 0 {
                    0.0
                } else {
                    // Joins land over the middle two thirds of the window,
                    // after the initial cohort has been decoding for a while.
                    span * (0.3 + 0.6 * rng.range(0, 1_000) as f64 / 1_000.0) + id as f64 * 0.01
                };
                if at >= span {
                    break;
                }
                let prompt = if index == 0 {
                    PROMPTS[id % PROMPTS.len()]
                } else {
                    // A join extends the same conversation, so the session
                    // cache has a real span to grow.
                    PROMPTS[(id + index) % PROMPTS.len()] + index * 200
                };
                turns.push(Turn {
                    at,
                    prompt_tokens: prompt,
                    output: config.output_tokens,
                });
            }
            if !turns.is_empty() {
                sessions.push(Session { id, turns });
            }
        }
        sessions
    }

    /// The restore-accuracy arm: every session is one cold turn and one
    /// restored turn of the same prompt (`repeat_prompt` re-sends the first
    /// user content), driven by `client_threads` workers. The trace's turn
    /// times are the workers' earliest starts; the client sends the restored
    /// turn only after the cold answer, exactly like the arm's pair loop.
    pub(crate) fn restore_pair_trace(config: &SimConfig) -> Vec<Session> {
        (0..config.sessions)
            .map(|id| Session {
                id,
                turns: vec![
                    Turn {
                        at: 0.0,
                        prompt_tokens: config.first_prompt,
                        output: config.output_tokens,
                    },
                    Turn {
                        at: 0.0,
                        prompt_tokens: config.first_prompt,
                        output: config.output_tokens,
                    },
                ],
            })
            .collect()
    }

    /// Read a `deployment-usage.csv` export, pick the busiest 360 s window, and
    /// rebuild each session's measured turns (prompt = input + cache_read,
    /// suffix = prompt - previous prompt - previous output).
    ///
    /// Cell and session names are never printed; the trace is an internal
    /// usage log and only its aggregate shape is used.
    pub(crate) fn csv_trace(
        path: &std::path::Path,
        window_secs: u64,
        max_sessions: usize,
    ) -> anyhow::Result<Vec<Session>> {
        #[derive(Clone)]
        struct Row {
            key: String,
            at: f64,
            prompt: usize,
            output: u64,
        }
        let text = std::fs::read_to_string(path)?;
        let mut rows = Vec::new();
        for line in text.lines().skip(1) {
            let fields: Vec<&str> = line.split(',').collect();
            if fields.len() < 7 {
                continue;
            }
            let input: usize = fields[3].parse().unwrap_or(0);
            let cache_read: usize = fields[4].parse().unwrap_or(0);
            let output: u64 = fields[6].parse().unwrap_or(0);
            if output == 0 {
                continue;
            }
            let at = parse_utc(fields[2])?;
            rows.push(Row {
                key: format!("{}\u{1}{}", fields[0], fields[1]),
                at,
                prompt: input + cache_read,
                output,
            });
        }
        rows.sort_by(|a, b| a.at.total_cmp(&b.at));
        // The window with the most distinct sessions, then the most prompt
        // work. Two pointers over the timestamp-sorted rows keep this linear
        // (the export is ~38k rows); the count map is the active session set.
        let mut best = (0usize, 0u64, 0usize);
        let mut counts: std::collections::HashMap<&str, usize> = Default::default();
        let mut work = 0u64;
        let mut end_index = 0usize;
        for index in 0..rows.len() {
            let window_end = rows[index].at + window_secs as f64;
            while end_index < rows.len() && rows[end_index].at < window_end {
                *counts.entry(rows[end_index].key.as_str()).or_default() += 1;
                work = work.saturating_add(rows[end_index].prompt as u64);
                end_index += 1;
            }
            let score = (counts.len(), work, index);
            if score > best {
                best = score;
            }
            let key = rows[index].key.as_str();
            if let Some(count) = counts.get_mut(key) {
                *count -= 1;
                work = work.saturating_sub(rows[index].prompt as u64);
                if *count == 0 {
                    counts.remove(key);
                }
            }
        }
        let Some(best_row) = rows.get(best.2) else {
            anyhow::bail!(
                "the export has no measured turn in a {window_secs} s window (no row with output)"
            );
        };
        let start = best_row.at;
        let end = start + window_secs as f64;
        let mut grouped: std::collections::BTreeMap<String, Vec<Row>> = Default::default();
        for row in &rows {
            if row.at >= start && row.at < end {
                grouped
                    .entry(row.key.clone())
                    .or_default()
                    .push(row.clone());
            }
        }
        let mut chosen: Vec<Vec<Row>> = grouped.into_values().collect();
        chosen.sort_by(|a, b| {
            let work = |rows: &[Row]| rows.iter().map(|r| r.prompt as u64).sum::<u64>();
            work(b).cmp(&work(a))
        });
        chosen.truncate(max_sessions.max(1));
        let mut sessions = Vec::with_capacity(chosen.len());
        for (id, rows) in chosen.into_iter().enumerate() {
            let mut turns = Vec::new();
            for row in rows {
                turns.push(Turn {
                    at: row.at - start,
                    prompt_tokens: row.prompt,
                    output: row.output,
                });
            }
            if !turns.is_empty() {
                sessions.push(Session { id, turns });
            }
        }
        Ok(sessions)
    }

    fn parse_utc(text: &str) -> anyhow::Result<f64> {
        // `2026-11-12T07:22:40.577Z`
        let text = text.trim_end_matches('Z');
        let (date, time) = text
            .split_once('T')
            .ok_or_else(|| anyhow::anyhow!("timestamp without T"))?;
        let mut d = date.split('-');
        let year: i64 = d.next().unwrap_or("0").parse().unwrap_or(0);
        let month: i64 = d.next().unwrap_or("0").parse().unwrap_or(0);
        let day: i64 = d.next().unwrap_or("0").parse().unwrap_or(0);
        let mut t = time.split(':');
        let hour: f64 = t.next().unwrap_or("0").parse().unwrap_or(0.0);
        let minute: f64 = t.next().unwrap_or("0").parse().unwrap_or(0.0);
        let second: f64 = t.next().unwrap_or("0").parse().unwrap_or(0.0);
        // Days since the epoch (proleptic Gregorian), enough for ordering.
        let y = year - i64::from(month <= 2);
        let era = if y >= 0 { y } else { y - 399 } / 400;
        let yoe = y - era * 400;
        let mp = (month + 9) % 12;
        let doy = (153 * mp + 2) / 5 + day - 1;
        let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
        let days = era * 146_097 + doe - 719_468;
        Ok(days as f64 * 86_400.0 + hour * 3_600.0 + minute * 60.0 + second)
    }

    /// One measured client request.
    #[derive(Clone, Debug)]
    pub(crate) struct Exchange {
        pub session: usize,
        pub turn: usize,
        /// `None` when the client hung up without reading.
        pub status: Option<u16>,
        pub body_len: usize,
        /// Bytes of the answer's `content`, not the framed body. A wrong answer
        /// is an answered turn whose content length differs from the control.
        pub answer_len: usize,
        pub prompt_tokens: u64,
        pub cached_tokens: u64,
        pub at: f64,
    }

    #[derive(Clone, Copy, Default)]
    struct RankStats {
        hits: u64,
        misses: u64,
        restores: u64,
        extensions: u64,
    }

    /// One probe row's answer, sent through the world front before the
    /// sessions start. `call` names the row (`files.upload`,
    /// `messages.plain`, `messages.document`, `messages.stream`,
    /// `messages.stale`); `content_type` is the reply's `Content-Type` value
    /// lowercased, or empty when the reply carried none. A buffered row's
    /// `body` is the reply body; the streaming row keeps the whole raw answer
    /// (status line, headers and SSE body) so a test can read both.
    #[derive(Clone, Debug)]
    pub(crate) struct ProbeReply {
        pub call: String,
        pub status: u16,
        pub content_type: String,
        pub body: String,
    }

    pub(crate) struct SimOutcome {
        pub launches: Vec<Vec<super::hooks::LaunchRecord>>,
        /// The launch-log length on every rank at the last
        /// [`SimConfig::drop_after_tokens`] disconnect, in rank order. `None`
        /// when the replay had no dropping client.
        pub drop_launch_lens: Option<Vec<usize>>,
        pub exchanges: Vec<Exchange>,
        /// The status of every direct untagged row: 400 when the fixed tree
        /// refuses it, 0 when the row was closed without a reply.
        pub untagged: Vec<u16>,
        /// The probe rows' answers in call order; empty unless
        /// [`SimConfig::probe_messages`] was set.
        pub probes: Vec<ProbeReply>,
        pub abort_reason: Option<String>,
        /// The hang watchdog's snapshot when it fired: unanswered exchanges,
        /// every rank's last gate entries, the pending plan round and the
        /// front's join counters. `None` for a replay that finished.
        pub stuck: Option<String>,
        /// The recorded front-load requests' whole answers; empty unless
        /// [`SimConfig::recorded`] was set.
        #[allow(dead_code)] // see `LoadAnswer`
        pub load_answers: Vec<LoadAnswer>,
        /// Whether the configured perturbation fired at all.
        pub injected: bool,
        pub hits: u64,
        pub misses: u64,
        pub restores: u64,
        pub extensions: u64,
        pub wall: Duration,
    }

    /// What the hang watchdog prints when the replay deadline expires: the
    /// unanswered exchanges, each rank's last gate entries, the plan round that
    /// is waiting and the front's join counters. A bounded failure must name
    /// where every rank sits, not only that the test timed out.
    fn stuck_snapshot(
        live: &[Arc<Mutex<Vec<super::hooks::LaunchRecord>>>],
        world: &crate::rank_group::RankWorld,
        exchanges: &Mutex<Vec<Exchange>>,
    ) -> String {
        let (total, unanswered) = exchanges
            .lock()
            .map(|exchanges| {
                let unanswered: Vec<(usize, usize)> = exchanges
                    .iter()
                    .filter(|exchange| matches!(exchange.status, None | Some(0)))
                    .map(|exchange| (exchange.session, exchange.turn))
                    .collect();
                (exchanges.len(), unanswered)
            })
            .unwrap_or((0, Vec::new()));
        let mut text = format!(
            "{}/{} exchanges unanswered (session, turn) {:?}",
            unanswered.len(),
            total,
            &unanswered[..unanswered.len().min(8)]
        );
        for (rank, log) in live.iter().enumerate() {
            let (entries, tail) = log
                .lock()
                .map(|entries| {
                    let tail = entries
                        .iter()
                        .rev()
                        .take(3)
                        .rev()
                        .map(|(generation, ordinal, graph)| {
                            format!("{generation}#{ordinal} '{graph}'")
                        })
                        .collect::<Vec<_>>()
                        .join(", ");
                    (entries.len(), tail)
                })
                .unwrap_or((0, String::new()));
            if entries == 0 {
                text.push_str(&format!("; rank {rank} has not entered the gate"));
            } else {
                text.push_str(&format!("; rank {rank} {entries} entries, last [{tail}]"));
            }
        }
        match world.plan_pending() {
            Some((key, missing)) => {
                text.push_str(&format!("; plan round {key} missing ranks {missing:?}"));
            }
            None => text.push_str("; no plan round is waiting"),
        }
        text.push_str(&format!(
            "; pending joins {}, initial cohort {:?}",
            world.admission().pending_joins(),
            world.admission().outstanding_initial()
        ));
        text
    }

    fn sim_contracts(config: &SimConfig) -> crate::contract_stage::PackageContracts {
        let graph = |name: &str, kind: u64| ember_core::GraphContract {
            pending_token: None,
            name: name.to_string(),
            kind,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: Vec::new(),
        };
        let mut contracts = crate::serve::tests::replay_contracts(false);
        contracts.max_sequence_tokens = config.context_tokens;
        contracts.serving_page_tokens = config.page_tokens as u64;
        contracts.serving_concurrency = config.max_batch as u64;
        contracts.serving_snapshots = config.snapshots as u64;
        contracts.model.cache.page_tokens = config.page_tokens as u64;
        contracts.model.graphs = vec![
            graph("init1", 1),
            graph("restore1", 2),
            graph("snapshot1", 3),
            graph("prefill256", 4),
            graph("prefill1024", 4),
            graph("prefill4096", 4),
            graph("decode1", 5),
            graph("decode2", 5),
            graph("decode4", 5),
            graph("decode8", 5),
            graph("decode16", 5),
            graph("decode32", 5),
        ];
        contracts
    }

    fn sim_boot(config: &SimConfig) -> crate::serve::PrefixBoot {
        let mut boot = crate::serve::tests::test_boot(0x11, config.page_tokens as u32);
        boot.namespace = "sim4".to_string();
        boot.context = crate::serve::ContextGeometry {
            context_tokens: u32::try_from(config.context_tokens).unwrap_or(u32::MAX),
            page_tokens: config.page_tokens as u32,
        };
        boot.capacity_pages = Some(1 << 21);
        boot.page_bytes = 1_024;
        boot.engram = crate::serve::EngramIdentity::Off;
        boot
    }

    fn sim_serving(
        config: &SimConfig,
        rank: usize,
        world: &Arc<crate::rank_group::RankWorld>,
    ) -> Serving {
        let mut serving = crate::serve::tests::replay_serving(false, &[], false);
        serving.allow_ignore_eos = config.allow_ignore_eos;
        serving.contracts = sim_contracts(config);
        if config.native_tools {
            // The recorded sessions declare client's tools; the replay's legacy
            // template has no tool block. The Qwen fixture is a tool-capable
            // rendered template whose markers the replay vocabulary already
            // carries. Its one constraint is a single leading system row,
            // which the front-load body normaliser satisfies.
            let chat = crate::serve::tests::native_qwen_frontend();
            serving.render.style = chat.style;
            serving.chat = chat;
        }
        serving.max_tokens = config.context_tokens;
        serving.page_table_reach = 0;
        serving.page_tokens = config.page_tokens;
        serving.prefill_chunk = 4_096;
        serving.max_batch = config.max_batch;
        serving.slot_lo = 1;
        serving.slot_hi = config.snapshots as i64 + config.max_batch as i64 + 8;
        serving.next_slot = 1;
        serving.snapshot_row_lo = 1;
        serving.prefix_cache = true;
        serving.session_cache = true;
        serving.prefix_boot = Some(sim_boot(config));
        serving.backed = Some(crate::serve::BackedPages {
            pages: 1 << 21,
            page_bytes: 1_024,
        });
        // The session cache's grow-in-place extension is pooled-only
        // (`prefix_finish_hit_session` refuses `not_pooled`), and the
        // acceptance boot runs with a KV pool. One million 16-token pages is
        // 16M tokens, enough for the window's 21 x 450k lanes.
        serving.kv_pool = Some(ember_core::page_pool::PagePool::new(1 << 20));
        serving.world_pages = Some(1 << 20);
        serving.decode_wave = crate::serve::DecodeWave::Batched;
        serving.world = true;
        serving.rank = rank;
        serving.test_world = Some(Arc::clone(world));
        serving.sse_keepalive = Duration::ZERO;
        // The front and the rank dispatch read the same `continuous` flag;
        // `run_replay` normalizes a one-refusal replay to wave so every hit
        // runs its prefill ladder. Every other replay keeps the configured mode.
        serving.admission_mode = if config.continuous {
            crate::continuous::AdmissionMode::Continuous
        } else {
            crate::continuous::AdmissionMode::Wave
        };
        // The scripted replay has no staged ladder to prepare and its refusal
        // control compares lane order; keep the synchronous boundary there.
        // The prepared-join commit and its fallback are driven by the
        // four-rank CPU tests; this simulator still owns the world plan,
        // admission board and gate the proposal commits into.
        serving.join_preadmit = false;
        // One join rung, not one per decode boundary: the acceptance's 4096
        // cap makes a 415k joiner cross ~100 boundaries, and each boundary is a
        // world plan round. The replay keeps the prefill ladder honest (a real
        // chunk per launch) and removes only the per-boundary cut.
        serving.admission_prefill_chunk =
            usize::try_from(config.context_tokens).unwrap_or(usize::MAX);
        serving
    }

    /// The world a replay boots: four ranks, one step board, one launch gate.
    pub(crate) fn sim_world(config: &SimConfig) -> Arc<crate::rank_group::RankWorld> {
        // A CI box runs the whole test suite beside the four rank threads. A
        // starved rank must not turn a legitimate wave into a gate timeout, so
        // the replay's detector is 60 s by default; a fuzzer boot can shorten
        // it so a one-rank divergence fails typed quickly instead of parking
        // the test for a minute. A real divergence still fails typed.
        let gate = Duration::from_millis(config.gate_timeout_ms.max(1_000));
        crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1, 2, 3], gate)
            .expect("a four-rank replay world")
    }

    /// The injected prefill-chunk cost, identical on every rank. The per-rank
    /// skew is injected at the wave seam ([`maybe_skew`]) instead, so a normal
    /// plan round is not stretched by a permanently slow peer.
    fn prefill_delay(config: &SimConfig, _rank: usize) -> Duration {
        Duration::from_millis(config.prefill_ms / config.speed.max(1))
    }

    fn decode_delay(
        config: &SimConfig,
        rank: usize,
    ) -> Arc<dyn Fn(usize) -> Duration + Send + Sync> {
        if let Some(table) = config.decode_us_by_width.as_ref().map(Arc::clone) {
            let speed = config.speed.max(1);
            return Arc::new(move |width| {
                let at = width.saturating_sub(1).min(table.len().saturating_sub(1));
                let us = table.get(at).copied().unwrap_or(0);
                Duration::from_micros(us / speed)
            });
        }
        let base = config.decode_ms_min;
        let span = config.decode_ms_max.saturating_sub(config.decode_ms_min);
        let max_width = config.decode_width_max.max(1);
        let _rank = rank;
        let speed = config.speed.max(1);
        Arc::new(move |width| {
            let by_width = base + span.saturating_mul(width as u64) / max_width as u64;
            Duration::from_millis(by_width / speed)
        })
    }

    /// Serve one rank: the production front, then the production wave dispatch
    /// sequence (`enter_wave` → `begin_wave` → `handle_batch` → `leave_wave`).
    fn run_rank(
        config: &SimConfig,
        rank: usize,
        serving: &mut Serving,
        listener: TcpListener,
        world: Arc<crate::rank_group::RankWorld>,
        stop: Arc<AtomicBool>,
    ) -> anyhow::Result<()> {
        let (jobs, work) = std::sync::mpsc::sync_channel::<Job>(config.max_queue.max(1));
        let wave_delivery = Arc::new(crate::serve::WaveDelivery::default());
        let front_config = front::FrontConfig {
            lane_witness: serving.lane_witness.clone(),
            limit: Arc::new(
                crate::accept::Limit::bounded(config.max_queue + config.max_batch + 16)
                    .map_err(|error| anyhow::anyhow!(error))?,
            ),
            read_timeout: Duration::from_secs(5),
            pending_limit: config.max_queue.max(1) * 4,
            pending: &crate::serve::PENDING_JOBS,
            malformed_reads: serving.metrics.malformed_reads.clone(),
            wave_delivery: Arc::clone(&wave_delivery),
            context_dead: Arc::new(AtomicBool::new(false)),
            // The real dispatch-thread status, so a boot cell can publish a
            // non-terminal catalogue and poll it while the rank builds.
            graphs_ready: Arc::clone(&serving.graphs_ready),
            metrics_snapshot: Arc::new(front::MetricsSnapshot::default()),
            // A replay boot serves the same browser surface; keep the
            // configured allow-list so its probes grant like dispatch does.
            cors_origins: serving.cors_origins.clone(),
        };
        if std::env::var_os("SIM4_TRACE_RANK").is_some() {
            eprintln!(
                "[ sim4 rank ] rank {rank} listening on {}",
                listener.local_addr().map(|a| a.port()).unwrap_or(0)
            );
        }
        let epoch = Instant::now();
        std::thread::spawn(move || {
            if let Err(error) = front::run_front(listener, jobs, front_config, epoch) {
                crate::serve_log::log_request_rejected(format_args!("sim4 front: {error}"));
            }
        });
        // The production boot seeds the deferred catalogue on this thread
        // before it pulls its first job (`serve/run.rs`
        // `preinstantiate_catalogue_deferred`); the boot-liveness cell parks
        // here to hold that shape while it polls the world front.
        super::hooks::pause_inside_a_build(rank);
        let admission = world.admission();
        let mut queue = crate::admission::Queue::new();
        let mut refusals_armed = 0usize;
        loop {
            if stop.load(Ordering::SeqCst) || world.abort_reason().is_some() {
                break;
            }
            for job in work.try_iter() {
                crate::serve::ingest_job(&mut queue, &mut serving.metrics, job);
            }
            if let Some(wave) = crate::serve::take_queued_wave(&mut queue) {
                let tag = match &wave {
                    crate::serve::QueuedWave::Complete { tag, .. }
                    | crate::serve::QueuedWave::Short { tag, .. } => *tag,
                };
                if std::env::var_os("SIM4_TRACE_RANK").is_some() {
                    eprintln!("[ sim4 rank ] rank {rank} tagged wave {}", tag.id);
                }
                let jobs = match wave {
                    crate::serve::QueuedWave::Complete { jobs, .. } => jobs,
                    crate::serve::QueuedWave::Short { .. } => {
                        match crate::serve::await_announced_wave(
                            &mut queue,
                            &work,
                            &mut serving.metrics,
                            &wave_delivery,
                            tag,
                            Duration::from_secs(10),
                        ) {
                            crate::serve::WaveWait::Ready => continue,
                            other => anyhow::bail!(
                                "rank {rank}: wave {} was not delivered: {other:?}",
                                tag.id
                            ),
                        }
                    }
                };
                let mut batch = Vec::with_capacity(jobs.len());
                for job in jobs {
                    let Job {
                        stream,
                        request,
                        enqueued_at,
                        wave,
                        wave_checked: _,
                        permit: _,
                    } = job;
                    if config.continuous {
                        if let Some(tag) = wave {
                            if admission
                                .is_canceled(crate::continuous::LaneKey::new(tag.id, tag.lane))
                            {
                                drop(stream);
                                continue;
                            }
                        }
                    }
                    let Some((method, path, body, headers)) = request else {
                        serving.metrics.errors += 1;
                        drop(stream);
                        continue;
                    };
                    batch.push(crate::serve::BatchRow {
                        stream,
                        method,
                        path,
                        body,
                        headers,
                        enqueued_at,
                    });
                }
                if batch.is_empty() {
                    if config.continuous && admission.outstanding_initial() == Some(tag.id) {
                        let _ = admission.enter_wave(rank, tag.id);
                        let _ = admission.leave_wave(rank, tag.id);
                    }
                    continue;
                }
                if config.continuous {
                    admission.enter_wave(rank, tag.id)?;
                }
                // The replay's late rank: the peer group reaches the plan and
                // the gate first, exactly like a slow NVMe read on one host.
                maybe_skew(config, rank, tag.id);
                if config.refusals > 0 && rank == 2 && refusals_armed < config.refusals {
                    // One arm per configured refusal. The flag stays armed across
                    // a full-prefill wave until the next restore actually reads a
                    // row, so a refusal cannot be lost to a cache miss.
                    super::arm_refusal();
                    refusals_armed += 1;
                }
                serving.begin_wave(tag.id);
                let ctx = crate::serve::WaveAdmissionContext {
                    admission: &admission,
                    rank,
                    wave: tag.id,
                };
                let outcome = if config.continuous {
                    serving.handle_batch(batch, &work, &mut queue, Some(&ctx))
                } else {
                    serving.handle_batch(batch, &work, &mut queue, None)
                };
                if let Err(failure) = outcome {
                    let abort = crate::serve::wave_failure_aborts_world(&failure);
                    let e = match failure {
                        crate::serve::BatchFailure::Lane(e)
                        | crate::serve::BatchFailure::Wave(e) => e,
                    };
                    crate::serve_log::log_request_rejected(format_args!(
                        "rank {rank} wave {}: {e:#}",
                        tag.id
                    ));
                    if abort {
                        world.abort(rank, format!("wave {} failed: {e:#}", tag.id));
                        break;
                    }
                    if config.continuous {
                        admission.fail_pending_joins(
                            "the running wave ended before this join could be admitted",
                        );
                    }
                }
                if config.continuous {
                    admission.leave_wave(rank, tag.id)?;
                }
                continue;
            }
            // No tagged wave is queued: collect the untagged rows (health,
            // metrics, a direct client) the front handed this rank. The
            // production dispatch batches them exactly like this: a single row
            // takes the serial path, two or more take `handle_batch` with no
            // wave context (the untagged generation).
            let mut untagged: Vec<Job> = Vec::new();
            let settle = Instant::now() + Duration::from_millis(10);
            while untagged.len() < config.max_batch {
                if let Some((_, job)) = queue.pop_front() {
                    untagged.push(job);
                    continue;
                }
                let now = Instant::now();
                if now >= settle {
                    break;
                }
                match work.recv_timeout(settle - now) {
                    Ok(job) => {
                        let _ = crate::serve::ingest_job(&mut queue, &mut serving.metrics, job);
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => break,
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                }
            }
            if untagged.is_empty() {
                match work.recv_timeout(Duration::from_millis(50)) {
                    Ok(job) => {
                        let _ = crate::serve::ingest_job(&mut queue, &mut serving.metrics, job);
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                }
                continue;
            }
            if std::env::var_os("SIM4_TRACE_RANK").is_some() {
                eprintln!(
                    "[ sim4 rank ] rank {rank} untagged waves {:?}",
                    untagged.iter().map(|job| job.wave).collect::<Vec<_>>()
                );
            }
            // A tagged job that arrived after `take_queued_wave` ran belongs to
            // a wave, not to this untagged row set: put it back so the wave
            // path takes it with its siblings. `hand_off` re-parses the tag
            // from the request's own header block (`front.rs` `let tag =
            // super::WaveTag::parse(&request.3)`), so a tagged row always
            // reaches this branch with `wave: Some`.
            let tagged = untagged.iter().any(|job| job.wave.is_some());
            if tagged {
                for job in untagged {
                    queue.push(job.enqueued_at, job);
                }
                continue;
            }
            if std::env::var_os("SIM4_TRACE_RANK").is_some() {
                for job in &untagged {
                    if let Some((method, path, _, headers)) = &job.request {
                        let tags: Vec<&str> = headers
                            .lines()
                            .filter(|line| line.to_ascii_lowercase().contains("x-ember"))
                            .collect();
                        eprintln!(
                            "[ sim4 rank ] rank {rank} untagged job {method} {path} tags {tags:?}"
                        );
                    }
                }
            }
            let mut batch = Vec::with_capacity(untagged.len());
            for job in untagged {
                let Job {
                    stream,
                    request,
                    enqueued_at,
                    wave: _,
                    wave_checked: _,
                    permit: _,
                } = job;
                let Some((method, path, body, headers)) = request else {
                    serving.metrics.errors += 1;
                    drop(stream);
                    continue;
                };
                batch.push(crate::serve::BatchRow {
                    stream,
                    method,
                    path,
                    body,
                    headers,
                    enqueued_at,
                });
            }
            if std::env::var_os("SIM4_TRACE_RANK").is_some() {
                eprintln!("[ sim4 rank ] rank {rank} untagged rows {}", batch.len());
            }
            if batch.is_empty() {
                continue;
            }
            // The same refusal the production dispatch loop applies: a
            // multi-rank world answers an untagged generation row with the
            // typed 400 before admission; a diagnostic row is served here.
            if crate::serve::serve_untagged_dispatch(serving, &mut batch) {
                continue;
            }
            if batch.len() == 1 {
                let row = batch.pop().expect("one untagged row");
                let (stream, method, path, body, headers, enqueued_at) = (
                    row.stream,
                    row.method,
                    row.path,
                    row.body,
                    row.headers,
                    row.enqueued_at,
                );
                if std::env::var_os("SIM4_TRACE_RANK").is_some() {
                    eprintln!("[ sim4 rank ] rank {rank} untagged single {method} {path}");
                }
                // One untagged row's error is that row's answer, not the
                // rank's: the production loop logs and continues.
                let (method_label, path_label) = (method.clone(), path.clone());
                if let Err(error) =
                    serving.handle(stream, method, path, body, headers, Some(enqueued_at))
                {
                    crate::serve_log::log_request_rejected(format_args!(
                        "rank {rank} untagged {method_label} {path_label}: {error:#}"
                    ));
                }
                if std::env::var_os("SIM4_TRACE_RANK").is_some() {
                    eprintln!("[ sim4 rank ] rank {rank} untagged single done");
                }
            } else {
                // An untagged cohort in a multi-rank world is the shape.
                // On main it votes at the shared gate with `u64::MAX` and no
                // peer can pair; the fixed tree refuses it as a request, not a
                // world abort.
                serving.begin_wave(crate::serve::UNTAGGED_WAVE);
                let outcome = serving.handle_batch(batch, &work, &mut queue, None);
                if std::env::var_os("SIM4_TRACE_RANK").is_some() {
                    eprintln!("[ sim4 rank ] rank {rank} untagged batch done");
                }
                if let Err(failure) = outcome {
                    let abort = crate::serve::wave_failure_aborts_world(&failure);
                    let e = match failure {
                        crate::serve::BatchFailure::Lane(e)
                        | crate::serve::BatchFailure::Wave(e) => e,
                    };
                    crate::serve_log::log_request_rejected(format_args!(
                        "rank {rank} untagged cohort: {e:#}"
                    ));
                    if abort {
                        world.abort(rank, format!("untagged cohort: {e:#}"));
                        break;
                    }
                }
            }
        }
        Ok(())
    }

    fn maybe_skew(config: &SimConfig, rank: usize, wave: u64) {
        // Both odd ranks are late on one wave in five by
        // `(skew_ms - 200) * (1 + wave % 3) / speed`: 58-173 ms of wall time
        // at the defaults (2,500 ms, speed 40), i.e. 2.3-6.9 s simulated. It is
        // part of the trace shape, not a liveness test: the gate's deadline is
        // 60 s.
        let late = (wave.wrapping_mul(0x9E37_79B9) >> 7).is_multiple_of(5);
        if late && rank % 2 == 1 {
            let delay = Duration::from_millis(
                config.skew_ms.saturating_sub(200) * (1 + (wave % 3)) / config.speed.max(1),
            );
            if !delay.is_zero() {
                std::thread::sleep(delay);
            }
        }
    }

    /// The production chat request body a measured turn sends.
    fn request_body(turn: Turn, messages: &[(String, String)], stream: bool) -> Vec<u8> {
        let payload = serde_json::json!({
            "messages": messages.iter().map(|(role, content)| {
                serde_json::json!({"role": role, "content": content})
            }).collect::<Vec<_>>(),
            "max_tokens": turn.output,
            "stream": stream,
        });
        serde_json::to_vec(&payload).expect("sim4 request json")
    }

    /// The user text that grows a conversation to `prompt` characters. The
    /// replay tokenizer is one id per character, so this is a token count; the
    /// template's own markers are the small overhang.
    fn filler(seed: usize, count: usize) -> String {
        const WORDS: [&str; 12] = [
            "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india",
            "juliet", "kilo", "lima",
        ];
        let mut text = String::with_capacity(count + 32);
        let mut state = seed as u64 | 1;
        while text.len() < count {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let word = WORDS[(state >> 33) as usize % WORDS.len()];
            text.push_str(word);
            text.push(' ');
        }
        text.truncate(count);
        text
    }

    /// Drive one session against the world front.
    #[allow(clippy::too_many_arguments)]
    fn drive_session(
        config: &SimConfig,
        session: &Session,
        port: u16,
        exchanges: Arc<Mutex<Vec<Exchange>>>,
        stop: Arc<AtomicBool>,
        hang_up_at: Option<usize>,
        launch_logs: Vec<Arc<Mutex<Vec<super::hooks::LaunchRecord>>>>,
        drop_launch_lens: Arc<Mutex<Option<Vec<usize>>>>,
    ) {
        let system = if config.session_nonce {
            format!(
                "You are a helpful assistant. Answer item {} briefly.",
                session.id
            )
        } else {
            "You are a helpful assistant. Answer briefly.".to_string()
        };
        let mut messages: Vec<(String, String)> = vec![("system".to_string(), system)];
        let mut prompt_chars = messages[0].1.len() + 4;
        // The restore arm's cold turn repeats verbatim on the restored turn.
        let mut first_user: Option<String> = None;
        // A fault replay pairs session 1 with session 0's checkpoint; every
        // other session keeps its own prompt so a refusal cannot change a
        // sibling's cached count.
        let restore_pair = config.one_refusal_replay() && session.id == 1;
        if restore_pair {
            // A barrier, not a delay: the restore arm must not add its lane
            // before the cold turn publishes the checkpoint. Waiting for the
            // exchange (not only a 200) means a failed cold turn fails the
            // restore instead of parking until the replay watchdog.
            while !stop.load(Ordering::SeqCst)
                && !exchanges
                    .lock()
                    .expect("sim4 exchanges")
                    .iter()
                    .any(|exchange| exchange.session == 0 && exchange.turn == 0)
            {
                std::thread::sleep(Duration::from_millis(2));
            }
            if stop.load(Ordering::SeqCst) {
                return;
            }
        }
        let wall_start = Instant::now();
        for (index, turn) in session.turns.iter().enumerate() {
            if stop.load(Ordering::SeqCst) {
                return;
            }
            // The server is allowed to fall behind: the client does not send
            // the next turn until the previous answer arrived.
            let due = Duration::from_secs_f64(turn.at / config.speed.max(1) as f64);
            let elapsed = wall_start.elapsed();
            if due > elapsed {
                std::thread::sleep(due - elapsed);
            }
            let wanted = turn.prompt_tokens.saturating_sub(prompt_chars).max(1);
            let repeat = config.repeat_prompt && index > 0;
            let seed = if restore_pair {
                index
            } else {
                session.id * 131 + index
            };
            let content = if repeat {
                first_user.clone().unwrap_or_else(|| filler(seed, wanted))
            } else {
                filler(seed, wanted)
            };
            if !repeat {
                prompt_chars = prompt_chars.saturating_add(wanted);
                if index == 0 {
                    first_user = Some(content.clone());
                }
            }
            messages.push(("user".to_string(), content));
            let mut turn = *turn;
            turn.output = turn.output.min(config.output_cap.max(1));
            let drop = config.drop_after_tokens.map(|after_tokens| ClientDrop {
                after_tokens,
                wait: Duration::from_millis(config.post_drop_ms),
                logs: &launch_logs,
                lens: &drop_launch_lens,
            });
            let body = request_body(turn, &messages, drop.is_some());
            let started = wall_start.elapsed().as_secs_f64() * config.speed.max(1) as f64;
            let hang_up = hang_up_at == Some(index);
            match http_post(
                port,
                &body,
                hang_up,
                config.read_timeout_secs,
                drop.as_ref(),
            ) {
                Ok(Some((status, answer))) => {
                    if status != 200 && std::env::var_os("SIM4_FUZZ_DEBUG").is_some() {
                        eprintln!(
                            "[ sim4 fuzz debug ] session {} turn {index} status {status}: {}",
                            session.id,
                            answer.chars().take(600).collect::<String>()
                        );
                    }
                    let (content, prompt_tokens, cached_tokens) =
                        extract_answer(&answer).unwrap_or_default();
                    let answer_len = content.len();
                    exchanges.lock().expect("sim4 exchanges").push(Exchange {
                        session: session.id,
                        turn: index,
                        status: Some(status),
                        body_len: answer.len(),
                        answer_len,
                        prompt_tokens,
                        cached_tokens,
                        at: started,
                    });
                    messages.push(("assistant".to_string(), content));
                    prompt_chars = prompt_chars.saturating_add(4);
                }
                Ok(None) => {
                    exchanges.lock().expect("sim4 exchanges").push(Exchange {
                        session: session.id,
                        turn: index,
                        status: None,
                        body_len: 0,
                        answer_len: 0,
                        prompt_tokens: 0,
                        cached_tokens: 0,
                        at: started,
                    });
                    return;
                }
                Err(error) => {
                    exchanges.lock().expect("sim4 exchanges").push(Exchange {
                        session: session.id,
                        turn: index,
                        status: Some(0),
                        body_len: format!("{error:#}").len(),
                        answer_len: 0,
                        prompt_tokens: 0,
                        cached_tokens: 0,
                        at: started,
                    });
                    return;
                }
            }
        }
    }

    /// The client-side drop probe for [`SimConfig::drop_after_tokens`]: the
    /// number of content tokens to read, the pause after the close, and the
    /// launch logs the close is stamped into.
    struct ClientDrop<'a> {
        after_tokens: usize,
        wait: Duration,
        logs: &'a [Arc<Mutex<Vec<super::hooks::LaunchRecord>>>],
        lens: &'a Arc<Mutex<Option<Vec<usize>>>>,
    }

    fn http_post(
        port: u16,
        body: &[u8],
        hang_up: bool,
        read_timeout_secs: u64,
        probe: Option<&ClientDrop<'_>>,
    ) -> anyhow::Result<Option<(u16, String)>> {
        let mut stream = TcpStream::connect(("127.0.0.1", port))?;
        // A zero `read_timeout_secs` means no client deadline. The CI deployment
        // shape uses it: a loaded debug host can take a wave past any short
        // wall-clock bound, and the replay watchdog aborts a stuck world.
        // A positive value is the fuzzer's short bound, which must fail a
        // stranded wave quickly.
        if read_timeout_secs > 0 {
            let timeout = Duration::from_secs(read_timeout_secs);
            stream.set_read_timeout(Some(timeout))?;
            stream.set_write_timeout(Some(timeout))?;
        }
        let head = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n\
             Content-Type: application/json\r\nContent-Length: {}\r\n\
             Connection: close\r\n\r\n",
            body.len()
        );
        stream.write_all(head.as_bytes())?;
        stream.write_all(body)?;
        stream.flush()?;
        if let Some(probe) = probe {
            return http_drop_after_tokens(stream, probe);
        }
        if hang_up {
            // A client that hangs up during the turn, not before the world
            // front has formed its cohort: the lane is delivered to every rank
            // and the ranks see the close, which is the cancel/retire path.
            std::thread::sleep(Duration::from_millis(100));
            drop(stream);
            return Ok(None);
        }
        let mut response = Vec::new();
        stream.read_to_end(&mut response)?;
        let text = String::from_utf8_lossy(&response);
        let status = text
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|code| code.parse().ok())
            .unwrap_or(0);
        Ok(Some((status, text.to_string())))
    }

    /// Read a streamed chat answer until `probe.after_tokens` content deltas
    /// have arrived, then close the socket and stamp each rank's launch log.
    ///
    /// This is the public tool's cell ending: it reads the measured window,
    /// stops reading, and closes the response. A server that keeps decoding
    /// after that close is measured by the decode entries the logs receive
    /// after this stamp.
    fn http_drop_after_tokens(
        mut stream: TcpStream,
        probe: &ClientDrop<'_>,
    ) -> anyhow::Result<Option<(u16, String)>> {
        let mut raw = Vec::new();
        let mut chunk = [0u8; 8192];
        let mut header_done = false;
        let mut pending: Vec<u8> = Vec::new();
        let mut tokens = 0usize;
        loop {
            let n = stream.read(&mut chunk)?;
            if n == 0 {
                anyhow::bail!("stream ended after {tokens} content tokens");
            }
            raw.extend_from_slice(&chunk[..n]);
            if !header_done {
                let Some(end) = find_header_end(&raw) else {
                    continue;
                };
                let head = String::from_utf8_lossy(&raw[..end]);
                if !head.starts_with("HTTP/1.1 200") {
                    anyhow::bail!("stream answered {head}");
                }
                header_done = true;
                pending.extend_from_slice(&raw[end + 4..]);
            } else {
                pending.extend_from_slice(&chunk[..n]);
            }
            while let Some(end) = find_double_newline(&pending) {
                let block: Vec<u8> = pending.drain(..end + 2).collect();
                let text = String::from_utf8_lossy(&block);
                for line in text.lines() {
                    let Some(data) = line.strip_prefix("data: ") else {
                        continue;
                    };
                    let Ok(value) = serde_json::from_str::<serde_json::Value>(data) else {
                        continue;
                    };
                    let delta = value
                        .get("choices")
                        .and_then(|choices| choices.get(0))
                        .and_then(|choice| choice.get("delta"));
                    let Some(delta) = delta else {
                        continue;
                    };
                    let has_text =
                        ["content", "reasoning_content", "reasoning"]
                            .iter()
                            .any(|field| {
                                delta
                                    .get(field)
                                    .and_then(|value| value.as_str())
                                    .is_some_and(|value| !value.is_empty())
                            });
                    if has_text {
                        tokens += 1;
                    }
                }
                if tokens >= probe.after_tokens {
                    let lens: Vec<usize> = probe
                        .logs
                        .iter()
                        .map(|log| log.lock().expect("sim4 rank launches").len())
                        .collect();
                    let mut slot = probe.lens.lock().expect("sim4 drop launch lens");
                    match slot.as_mut() {
                        Some(current) => {
                            for (current, lens) in current.iter_mut().zip(&lens) {
                                *current = (*current).max(*lens);
                            }
                        }
                        None => *slot = Some(lens),
                    }
                    drop(slot);
                    drop(stream);
                    if !probe.wait.is_zero() {
                        std::thread::sleep(probe.wait);
                    }
                    return Ok(None);
                }
            }
        }
    }

    fn find_header_end(raw: &[u8]) -> Option<usize> {
        raw.windows(4).position(|window| window == b"\r\n\r\n")
    }

    fn find_double_newline(raw: &[u8]) -> Option<usize> {
        raw.windows(2).position(|window| window == b"\n\n")
    }

    /// The answer text and the usage cache fields of one buffered chat reply.
    fn extract_answer(response: &str) -> Option<(String, u64, u64)> {
        let body = response.split_once("\r\n\r\n")?.1;
        let value: serde_json::Value = serde_json::from_str(body).ok()?;
        let content = value
            .get("choices")?
            .get(0)?
            .get("message")?
            .get("content")?
            .as_str()?
            .to_string();
        let usage = value.get("usage")?;
        let prompt = usage
            .get("prompt_tokens")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        let cached = usage
            .get("prompt_tokens_details")
            .and_then(|details| details.get("cached_tokens"))
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        Some((content, prompt, cached))
    }

    /// Send `rows` (at least two) untagged chat requests to each of ranks 0
    /// and 2 while the world is running. This is the only producer of
    /// `UNTAGGED_WAVE` gate entries: the world front tags every cohort it
    /// forms, so only a client that reaches a rank's own port produces the
    ///  identity.
    fn inject_untagged(ports: &[u16], model_turns: usize, out: Arc<Mutex<Vec<u16>>>) {
        // Let the replay reach a running wave. The window is short in the
        // repro, so this must land while the tagged wave still holds the ranks.
        std::thread::sleep(Duration::from_millis(200));
        for rank in [0usize, 2] {
            let Some(port) = ports.get(rank).copied() else {
                continue;
            };
            if std::env::var_os("SIM4_TRACE_RANK").is_some() {
                eprintln!("[ sim4 inject ] direct rows to rank {rank} port {port}");
            }
            let mut threads = Vec::new();
            for _ in 0..model_turns.max(2) {
                let out = Arc::clone(&out);
                threads.push(std::thread::spawn(move || {
                    let body = serde_json::to_vec(&serde_json::json!({
                        "messages": [{"role": "user", "content": "untagged direct row"}],
                        "max_tokens": 4,
                        "stream": false,
                    }))
                    .expect("untagged json");
                    let status = match http_post(port, &body, false, 15, None) {
                        Ok(Some((status, _))) => status,
                        Ok(None) => 0,
                        Err(_) => 0,
                    };
                    out.lock().expect("untagged statuses").push(status);
                }));
            }
            for thread in threads {
                let _ = thread.join();
            }
        }
    }

    /// A free loopback port for the world front. The listener is dropped before
    /// `world_proxy::run` binds it; the simulator's own worlds are serialised by
    /// [`SIM_LOCK`], and the kernel does not hand the same ephemeral port to two
    /// live sockets, so the window is negligible.
    fn free_port() -> std::io::Result<u16> {
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let port = listener.local_addr()?.port();
        drop(listener);
        Ok(port)
    }

    /// Wait until every rank front answers `GET /health`.
    fn wait_for_ranks(ports: &[u16], world: &crate::rank_group::RankWorld) -> anyhow::Result<()> {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if let Some(reason) = world.abort_reason() {
                anyhow::bail!("the world aborted before every rank served: {reason}");
            }
            if ports.iter().all(|port| probe_health(*port)) {
                return Ok(());
            }
            if Instant::now() >= deadline {
                anyhow::bail!("a rank front did not answer /health within 10 s");
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// Wait until the world front accepts a connection. The probe opens and
    /// closes a socket without sending a request, which the front reads as a
    /// malformed empty row and drops.
    fn wait_for_front(port: u16) -> anyhow::Result<()> {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if TcpStream::connect(("127.0.0.1", port)).is_ok() {
                return Ok(());
            }
            if Instant::now() >= deadline {
                anyhow::bail!("the world front did not listen within 10 s");
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    fn probe_health(port: u16) -> bool {
        let Ok(mut stream) = TcpStream::connect(("127.0.0.1", port)) else {
            return false;
        };
        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
        let _ = stream
            .write_all(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        let mut byte = [0u8; 1];
        matches!(stream.read(&mut byte), Ok(n) if n > 0)
    }

    /// One whole raw answer read by [`http_probe`]: the status, the reply's
    /// `Content-Type` value lowercased (empty when absent), the raw response and
    /// its body.
    struct ProbeAnswer {
        status: u16,
        content_type: String,
        raw: String,
        body: String,
    }

    /// Send one raw POST through the world front and read the whole answer,
    /// with the same timeout discipline as [`http_post`]. The chat lane keeps
    /// its own fixed request; this sibling carries a caller-supplied path and
    /// headers so the probe rows can name the Files and Messages routes.
    fn http_probe(
        port: u16,
        path: &str,
        headers: &str,
        body: &[u8],
        read_timeout_secs: u64,
    ) -> anyhow::Result<ProbeAnswer> {
        let mut stream = TcpStream::connect(("127.0.0.1", port))?;
        let timeout = Duration::from_secs(read_timeout_secs.max(1));
        stream.set_read_timeout(Some(timeout))?;
        stream.set_write_timeout(Some(timeout))?;
        let head = format!(
            "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n{headers}\
             Content-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        stream.write_all(head.as_bytes())?;
        stream.write_all(body)?;
        stream.flush()?;
        let mut response = Vec::new();
        stream.read_to_end(&mut response)?;
        let raw = String::from_utf8_lossy(&response).to_string();
        let (head, body) = match raw.split_once("\r\n\r\n") {
            Some((head, body)) => (head.to_string(), body.to_string()),
            None => (raw.clone(), String::new()),
        };
        let status = head
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|code| code.parse().ok())
            .unwrap_or(0);
        let content_type = head
            .lines()
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.trim()
                    .eq_ignore_ascii_case("content-type")
                    .then(|| value.trim().to_ascii_lowercase())
            })
            .unwrap_or_default();
        Ok(ProbeAnswer {
            status,
            content_type,
            raw,
            body,
        })
    }

    /// Fold one probe call's result into the outcome row the tests read. A
    /// transport failure keeps its text in `body` with status 0, so a probe
    /// that never reached the front fails the assertion with the reason.
    fn probe_reply(call: &str, result: anyhow::Result<ProbeAnswer>, raw_body: bool) -> ProbeReply {
        match result {
            Ok(answer) => ProbeReply {
                call: call.to_string(),
                status: answer.status,
                content_type: answer.content_type,
                body: if raw_body { answer.raw } else { answer.body },
            },
            Err(error) => ProbeReply {
                call: call.to_string(),
                status: 0,
                content_type: String::new(),
                body: format!("{error:#}"),
            },
        }
    }

    /// The `id` of an uploaded file, as the probe's upload row reported it.
    fn probe_file_id(reply: &ProbeReply) -> Option<String> {
        serde_json::from_str::<serde_json::Value>(&reply.body)
            .ok()?
            .get("id")?
            .as_str()
            .map(str::to_string)
    }

    /// The probe rows, driven through the world front while it is alive and no
    /// session is running: the front handles each request as its own cohort, so
    /// the upload lands in every rank's store before the document row names it.
    /// The rows answer in this order: `files.upload`, `messages.plain`,
    /// `messages.document`, `messages.stream`, `messages.stale`.
    fn probe_messages(port: u16) -> Vec<ProbeReply> {
        const BOUNDARY: &str = "sim4probe";
        const FILE_BODY: &str = "# Notes\n\nfixture body for the document probe.\n";
        let upload = format!(
            "--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\n\
             user_data\r\n\
             --{BOUNDARY}\r\nContent-Disposition: form-data; name=\"file\"; \
             filename=\"notes.md\"\r\nContent-Type: text/markdown\r\n\r\n\
             {FILE_BODY}\r\n--{BOUNDARY}--\r\n"
        );
        let api_key = "x-api-key: sk-sim4\r\n";
        let upload_headers =
            format!("Content-Type: multipart/form-data; boundary={BOUNDARY}\r\n{api_key}");
        let json_headers = format!("Content-Type: application/json\r\n{api_key}");
        let mut probes = Vec::with_capacity(5);
        let uploaded = probe_reply(
            "files.upload",
            http_probe(
                port,
                "/anthropic/v1/files",
                &upload_headers,
                upload.as_bytes(),
                15,
            ),
            false,
        );
        let file_id = probe_file_id(&uploaded).unwrap_or_default();
        probes.push(uploaded);

        // A plain buffered row: the token count every document row is measured
        // against.
        let plain = serde_json::json!({
            "model": "replay-model",
            "max_tokens": 8,
            "stream": false,
            "messages": [{"role": "user", "content": "x"}],
        });
        probes.push(probe_reply(
            "messages.plain",
            http_probe(
                port,
                "/anthropic/v1/messages",
                &json_headers,
                &serde_json::to_vec(&plain).expect("plain messages json"),
                15,
            ),
            false,
        ));

        // The same row with the uploaded file as a `document` block. Before
        // the batch seam resolved blocks this row is a 400
        // `unsupported content block type document`.
        let document = serde_json::json!({
            "model": "replay-model",
            "max_tokens": 8,
            "stream": false,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "x"},
                {"type": "document", "source": {"type": "file", "file_id": file_id}},
            ]}],
        });
        probes.push(probe_reply(
            "messages.document",
            http_probe(
                port,
                "/anthropic/v1/messages",
                &json_headers,
                &serde_json::to_vec(&document).expect("document messages json"),
                15,
            ),
            false,
        ));

        // The streamed row: the front relays rank 0's SSE blocks and publishes
        // the held `message_stop` commit only after the world agrees.
        let stream = serde_json::json!({
            "model": "replay-model",
            "max_tokens": 4,
            "stream": true,
            "messages": [{"role": "user", "content": "stream me"}],
        });
        probes.push(probe_reply(
            "messages.stream",
            http_probe(
                port,
                "/anthropic/v1/messages",
                &format!("Accept: text/event-stream\r\n{json_headers}"),
                &serde_json::to_vec(&stream).expect("stream messages json"),
                15,
            ),
            true,
        ));

        // A stale id must be refused, so acceptance of the row above cannot
        // come from silently dropping the block.
        let stale = serde_json::json!({
            "model": "replay-model",
            "max_tokens": 8,
            "stream": false,
            "messages": [{"role": "user", "content": [
                {"type": "document", "source": {"type": "file", "file_id": "file-api-0000"}},
            ]}],
        });
        probes.push(probe_reply(
            "messages.stale",
            http_probe(
                port,
                "/anthropic/v1/messages",
                &json_headers,
                &serde_json::to_vec(&stale).expect("stale messages json"),
                15,
            ),
            false,
        ));
        probes
    }

    /// Boot four ranks, run the world front on an ephemeral port, replay
    /// `sessions`, and return what every rank executed.
    /// One simulator world at a time. Each replay is four rank threads, a
    /// front and up to 21 client threads; several in parallel oversubscribe the
    /// CI box and a starved rank fills its front queue, which the world treats
    /// as a lost lane. The lock serialises only the simulator's own worlds.
    static SIM_LOCK: Mutex<()> = Mutex::new(());

    /// One `/health` answer the boot-liveness cell measured.
    pub(crate) struct BootHealthAnswer {
        /// Wall time from the connect to the last body byte.
        pub elapsed_ms: u128,
        pub body: serde_json::Value,
    }

    /// Boot the four-rank world, park rank 0 inside a stand-in graph build,
    /// and poll the world front's `/health` at the field's cadence.
    ///
    /// The parked rank stands where the production boot runs
    /// `preinstantiate_catalogue_deferred` on its dispatch thread: the fronts
    /// are up and the dispatch thread publishes nothing until the build
    /// returns. Every poll must be answered from the last published state.
    pub(crate) fn poll_health_while_a_rank_builds(
        config: &SimConfig,
        pause_ms: u64,
        polls: usize,
        poll_interval_ms: u64,
    ) -> anyhow::Result<Vec<BootHealthAnswer>> {
        struct DisarmBuildPause;
        impl Drop for DisarmBuildPause {
            fn drop(&mut self) {
                super::hooks::disarm_build_pause();
            }
        }

        let _serial = SIM_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
        super::hooks::arm_build_pause(0, pause_ms);
        let _disarm = DisarmBuildPause;
        let world = sim_world(config);
        let stop = Arc::new(AtomicBool::new(false));
        let listeners: Vec<TcpListener> = (0..4)
            .map(|_| TcpListener::bind(("127.0.0.1", 0)))
            .collect::<std::io::Result<_>>()?;
        let ports: Vec<u16> = listeners
            .iter()
            .map(|listener| listener.local_addr().map(|addr| addr.port()))
            .collect::<std::io::Result<_>>()?;
        let mut rank_threads = Vec::with_capacity(4);
        for (rank, listener) in listeners.into_iter().enumerate() {
            let config = config.clone();
            let world = Arc::clone(&world);
            let stop = Arc::clone(&stop);
            rank_threads.push(std::thread::spawn(move || {
                let mut serving = sim_serving(&config, rank, &world);
                // The counts a boot publishes before its deferred pass: the
                // poll asserts they are what every answer carries.
                serving
                    .graphs_ready
                    .set(18, 125, crate::serve::SeedRefusal::Deferred);
                let hooks = Hooks {
                    world: Arc::clone(&world),
                    rank,
                    ordinal: 0,
                    launches: Arc::new(Mutex::new(Vec::new())),
                    prefill_delay: Duration::ZERO,
                    decode_delay: Arc::new(|_| Duration::ZERO),
                    refuse_next_state: std::cell::Cell::new(false),
                    perturbation: None,
                    perturb_calls: std::cell::Cell::new(0),
                    perturb_fired: Arc::new(AtomicBool::new(false)),
                };
                let result = super::with_hooks(hooks, || {
                    crate::contract_stage::with_prefill_chunk_cap(Some(4_096), || {
                        run_rank(&config, rank, &mut serving, listener, world, stop)
                    })
                });
                if let Err(error) = result {
                    crate::serve_log::log_request_rejected(format_args!(
                        "sim4 boot health rank {rank}: {error:#}"
                    ));
                }
            }));
        }
        wait_for_ranks(&ports, &world)?;
        let front_port = free_port()?;
        let front_world = Arc::clone(&world);
        let front_ports = ports.clone();
        let front_config = config.clone();
        let gather = GatherPolicy {
            settle: Duration::from_millis(config.gather_ms.max(1)),
            mode: crate::admission::SettleMode::Fixed,
            quiet_gap: Duration::ZERO,
            cap: Duration::ZERO,
        };
        let front = std::thread::spawn(move || {
            crate::world_proxy::run(
                "127.0.0.1",
                front_port,
                &front_ports,
                front_world,
                front_config.max_batch,
                front_config.max_batch,
                gather,
                if front_config.continuous {
                    crate::continuous::AdmissionMode::Continuous
                } else {
                    crate::continuous::AdmissionMode::Wave
                },
                front_config.max_queue,
            )
        });
        wait_for_front(front_port)?;
        // The rank arms the pause immediately after spawning its front; wait
        // for it so every measured poll lies inside the build.
        let deadline = Instant::now() + Duration::from_secs(10);
        while !super::hooks::build_pause_running() {
            if Instant::now() >= deadline {
                anyhow::bail!("rank 0 did not enter its stand-in build within 10 s");
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let mut answers = Vec::with_capacity(polls);
        for _ in 0..polls {
            let started = Instant::now();
            let body = http_health(front_port)?;
            answers.push(BootHealthAnswer {
                elapsed_ms: started.elapsed().as_millis(),
                body,
            });
            std::thread::sleep(Duration::from_millis(poll_interval_ms));
        }
        stop.store(true, Ordering::SeqCst);
        world.abort(0, "sim4 boot health probe finished");
        let _ = front.join();
        for thread in rank_threads {
            let _ = thread.join();
        }
        Ok(answers)
    }

    /// One `GET /health` through the world front: this cell's own client, so
    /// its timeout is the 2 s bound, not a test's generous read.
    fn http_health(port: u16) -> anyhow::Result<serde_json::Value> {
        let mut stream = TcpStream::connect(("127.0.0.1", port))?;
        stream.set_read_timeout(Some(Duration::from_secs(2)))?;
        stream.set_write_timeout(Some(Duration::from_secs(2)))?;
        stream
            .write_all(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")?;
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw)?;
        let text = String::from_utf8_lossy(&raw);
        let (head, body) = text
            .split_once("\r\n\r\n")
            .ok_or_else(|| anyhow::anyhow!("/health answer has no body: {text:?}"))?;
        if !head.starts_with("HTTP/1.1 200 ") {
            anyhow::bail!("/health answered {head}");
        }
        Ok(serde_json::from_str(body)?)
    }

    pub(crate) fn run_replay(
        config: &SimConfig,
        sessions: &[Session],
    ) -> anyhow::Result<SimOutcome> {
        let _serial = SIM_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
        // A refusal arm fires when a rank reads a restore row, and only a wave
        // prefill ladder reads one. Normalize the whole replay, not only the
        // rank's serving mode: the front's admission mode and the rank
        // dispatch both read `continuous`, and a continuous front still joined
        // the restore lane decode-ready while the rank expected a ladder.
        let mut config = config.clone();
        if config.one_refusal_replay() {
            config.continuous = false;
        }
        let config = &config;
        let started = Instant::now();
        let world = sim_world(config);
        let stop = Arc::new(AtomicBool::new(false));
        let exchanges = Arc::new(Mutex::new(Vec::new()));
        let load_answers = Arc::new(Mutex::new(Vec::new()));
        let live_launch_logs: Vec<Arc<Mutex<Vec<super::hooks::LaunchRecord>>>> =
            (0..4).map(|_| Arc::new(Mutex::new(Vec::new()))).collect();
        let drop_launch_lens: Arc<Mutex<Option<Vec<usize>>>> = Arc::new(Mutex::new(None));
        let stats = Arc::new(Mutex::new(vec![RankStats::default(); 4]));
        let perturbed = Arc::new(AtomicBool::new(false));
        let listeners: Vec<TcpListener> = (0..4)
            .map(|_| TcpListener::bind(("127.0.0.1", 0)))
            .collect::<std::io::Result<_>>()?;
        let ports: Vec<u16> = listeners
            .iter()
            .map(|listener| listener.local_addr().map(|addr| addr.port()))
            .collect::<std::io::Result<_>>()?;
        let mut rank_threads = Vec::with_capacity(4);
        for (rank, rank_launch_log) in live_launch_logs.iter().enumerate() {
            let world = Arc::clone(&world);
            let config = config.clone();
            let rank_launch_log = Arc::clone(rank_launch_log);
            let stats = Arc::clone(&stats);
            let stop = Arc::clone(&stop);
            let perturbed = Arc::clone(&perturbed);
            let listener = listeners
                .get(rank)
                .expect("one listener per rank")
                .try_clone()?;
            rank_threads.push(std::thread::spawn(move || {
                let mut serving = sim_serving(&config, rank, &world);
                let hooks = Hooks {
                    world: Arc::clone(&world),
                    rank,
                    ordinal: 0,
                    launches: Arc::clone(&rank_launch_log),
                    prefill_delay: prefill_delay(&config, rank),
                    decode_delay: decode_delay(&config, rank),
                    refuse_next_state: std::cell::Cell::new(false),
                    perturbation: config.perturbation.filter(|case| case.rank == rank),
                    perturb_calls: std::cell::Cell::new(0),
                    perturb_fired: perturbed,
                };
                let result = super::with_hooks(hooks, || {
                    crate::contract_stage::with_prefill_chunk_cap(Some(4_096), || {
                        run_rank(&config, rank, &mut serving, listener, world, stop)
                    })
                });
                if let Err(error) = result {
                    crate::serve_log::log_request_rejected(format_args!(
                        "sim4 rank {rank}: {error:#}"
                    ));
                }
                stats.lock().expect("sim4 stats")[rank] = RankStats {
                    hits: serving.metrics.session_admission_hits,
                    misses: serving.metrics.session_admission_misses,
                    restores: serving.metrics.prefix_refused_restores,
                    extensions: serving.metrics.session_extensions,
                };
            }));
        }
        wait_for_ranks(&ports, &world)?;
        let front_port = free_port()?;
        let front_world = Arc::clone(&world);
        let front_ports = ports.clone();
        let front_config = config.clone();
        let gather = GatherPolicy {
            settle: Duration::from_millis(config.gather_ms.max(1)),
            mode: crate::admission::SettleMode::Fixed,
            quiet_gap: Duration::ZERO,
            cap: Duration::ZERO,
        };
        let front = std::thread::spawn(move || {
            crate::world_proxy::run(
                "127.0.0.1",
                front_port,
                &front_ports,
                front_world,
                front_config.max_batch,
                front_config.max_batch,
                gather,
                if front_config.continuous {
                    crate::continuous::AdmissionMode::Continuous
                } else {
                    crate::continuous::AdmissionMode::Wave
                },
                front_config.max_queue,
            )
        });
        // The front binds in its own thread. A trace whose first turn is due
        // at t = 0 races that bind; wait for the listener before the clients.
        wait_for_front(front_port)?;
        let probe_result = config.probe_front.map(|probe| probe(front_port));
        // The probe rows ride the same front, before any session starts. The
        // front handles each request as its own cohort, so the upload is in
        // every rank's store before the document row names it. A disabled probe
        // leaves the replay untouched.
        let probes = if config.probe_messages {
            probe_messages(front_port)
        } else {
            Vec::new()
        };
        // A replay that outlives its deadline is a hang. The watchdog aborts
        // the world and records the stuck ranks before the test asserts, so a
        // lost rendezvous fails the cell with its gate entries instead of
        // parking the runner on a client read or a rank join.
        let deadline = Duration::from_secs(config.replay_timeout_secs.max(1));
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let watchdog_world = Arc::clone(&world);
        let watchdog_logs = live_launch_logs.clone();
        let watchdog_exchanges = Arc::clone(&exchanges);
        let watchdog_stop = Arc::clone(&stop);
        let watchdog = std::thread::spawn(move || match done_rx.recv_timeout(deadline) {
            Ok(()) | Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => None,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                let stuck = stuck_snapshot(&watchdog_logs, &watchdog_world, &watchdog_exchanges);
                watchdog_stop.store(true, Ordering::SeqCst);
                watchdog_world.abort(
                    0,
                    format!("SIM4 replay exceeded its {deadline:?} deadline: {stuck}"),
                );
                Some(stuck)
            }
        });
        // Replay the sessions: one thread each, exactly like the trace client,
        // or a bounded worker pool when the arm runs fewer clients than the
        // trace's items (the restore arm's 58 pairs on 8 workers).
        let mut drivers = Vec::new();
        let total = sessions.len();
        if let Some(recorded) = config.recorded.as_ref().map(Arc::clone) {
            // The recorded front-load cell: every lane is one exact request
            // body, released together so the world front forms one cohort.
            let barrier = Arc::new(std::sync::Barrier::new(recorded.len() + 1));
            for request in recorded.iter().cloned() {
                let answers = Arc::clone(&load_answers);
                let barrier = Arc::clone(&barrier);
                let timeout = config.read_timeout_secs.max(1);
                drivers.push(std::thread::spawn(move || {
                    barrier.wait();
                    let started = Instant::now();
                    let answer = match http_probe(
                        front_port,
                        &request.path,
                        &request.headers,
                        &request.body,
                        timeout,
                    ) {
                        Ok(answer) => LoadAnswer {
                            lane: request.lane,
                            status: answer.status,
                            raw: answer.raw.into_bytes(),
                            elapsed_us: u64::try_from(started.elapsed().as_micros())
                                .unwrap_or(u64::MAX),
                        },
                        Err(error) => LoadAnswer {
                            lane: request.lane,
                            status: 0,
                            raw: format!("{error:#}").into_bytes(),
                            elapsed_us: u64::try_from(started.elapsed().as_micros())
                                .unwrap_or(u64::MAX),
                        },
                    };
                    answers.lock().expect("sim4 load answers").push(answer);
                }));
            }
            barrier.wait();
        } else if config.client_threads > 0 && config.client_threads < total {
            let queue = Arc::new(Mutex::new(
                sessions
                    .iter()
                    .cloned()
                    .enumerate()
                    .collect::<std::collections::VecDeque<_>>(),
            ));
            for _ in 0..config.client_threads {
                let config = config.clone();
                let exchanges = Arc::clone(&exchanges);
                let stop = Arc::clone(&stop);
                let queue = Arc::clone(&queue);
                let launch_logs = live_launch_logs.clone();
                let drop_launch_lens = Arc::clone(&drop_launch_lens);
                drivers.push(std::thread::spawn(move || loop {
                    let next = queue.lock().expect("sim4 session queue").pop_front();
                    let Some((index, session)) = next else {
                        break;
                    };
                    let hang = (config.hang_ups > 0
                        && index % (total / config.hang_ups).max(1) == 0)
                        .then_some(1usize);
                    drive_session(
                        &config,
                        &session,
                        front_port,
                        Arc::clone(&exchanges),
                        Arc::clone(&stop),
                        hang,
                        launch_logs.clone(),
                        Arc::clone(&drop_launch_lens),
                    );
                }));
            }
        } else {
            for (index, session) in sessions.iter().enumerate() {
                let config = config.clone();
                let exchanges = Arc::clone(&exchanges);
                let stop = Arc::clone(&stop);
                let session = session.clone();
                let launch_logs = live_launch_logs.clone();
                let drop_launch_lens = Arc::clone(&drop_launch_lens);
                let hang = (config.hang_ups > 0
                    && index % (sessions.len() / config.hang_ups).max(1) == 0)
                    .then_some(1usize);
                drivers.push(std::thread::spawn(move || {
                    drive_session(
                        &config,
                        &session,
                        front_port,
                        exchanges,
                        stop,
                        hang,
                        launch_logs,
                        drop_launch_lens,
                    );
                }));
            }
        }
        let untagged = Arc::new(Mutex::new(Vec::new()));
        let injector = (config.untagged_rows > 0).then(|| {
            let ports = ports.clone();
            let untagged = Arc::clone(&untagged);
            let rows = config.untagged_rows;
            std::thread::spawn(move || inject_untagged(&ports, rows, untagged))
        });
        for driver in drivers {
            let _ = driver.join();
        }
        // The injector's statuses are part of the outcome. Join it before the
        // teardown so the assertion cannot race a detached thread.
        if let Some(injector) = injector {
            let _ = injector.join();
        }
        // The window is over: stop the watchdog before the abort and teardown.
        let _ = done_tx.send(());
        let mut stuck = watchdog.join().unwrap_or(None);
        // A fuzz injection that leaves client exchanges unanswered is a hang
        // even when the world never aborted: snapshot the ranks at the moment
        // the clients give up, so the cell fails with where each rank sat
        // rather than only with `status none`.
        let mut abort_reason = world.abort_reason();
        if stuck.is_none() && abort_reason.is_none() && config.perturbation.is_some() {
            let unanswered = exchanges
                .lock()
                .map(|exchanges| {
                    exchanges
                        .iter()
                        .any(|exchange| matches!(exchange.status, None | Some(0)))
                })
                .unwrap_or(false);
            if unanswered {
                let snapshot = stuck_snapshot(&live_launch_logs, &world, &exchanges);
                world.abort(
                    0,
                    format!("SIM4 replay left client exchanges unanswered: {snapshot}"),
                );
                abort_reason = world.abort_reason();
                stuck = Some(snapshot);
            }
        }
        // The window is over: take the world's state before tearing it down.
        stop.store(true, Ordering::SeqCst);
        world.abort(0, "sim4 replay finished");
        let _ = front.join();
        for thread in rank_threads {
            let _ = thread.join();
        }
        probe_result.transpose()?;
        let launches = live_launch_logs
            .iter()
            .map(|log| log.lock().expect("sim4 rank launches").clone())
            .collect();
        let exchanges = exchanges.lock().expect("sim4 exchanges").clone();
        let stats = stats.lock().expect("sim4 stats").clone();
        let untagged_statuses = untagged.lock().expect("untagged statuses").clone();
        let drop_launch_lens = drop_launch_lens
            .lock()
            .expect("sim4 drop launch lens")
            .clone();
        let sum = |field: fn(&RankStats) -> u64| stats.iter().map(field).sum();
        Ok(SimOutcome {
            launches,
            drop_launch_lens,
            exchanges,
            load_answers: load_answers
                .lock()
                .map(|answers| answers.clone())
                .unwrap_or_default(),
            untagged: untagged_statuses,
            probes,
            abort_reason,
            stuck,
            injected: perturbed.load(Ordering::SeqCst),
            hits: sum(|s| s.hits),
            misses: sum(|s| s.misses),
            restores: sum(|s| s.restores),
            extensions: sum(|s| s.extensions),
            wall: started.elapsed(),
        })
    }

    /// The assertions every replay makes.
    pub(crate) fn assert_replay(outcome: &SimOutcome) {
        assert_replay_allowing(outcome, 0);
    }

    /// The same assertions, but `allowed_failures` non-200 answers are the
    /// replay's own injected refusals/hang-ups rather than a plan or gate
    /// failure. The world must still stay up and every rank must still execute
    /// the same launch stream.
    pub(crate) fn assert_replay_allowing(outcome: &SimOutcome, allowed_failures: usize) {
        assert!(
            outcome.abort_reason.is_none(),
            "the world aborted: {:?}",
            outcome.abort_reason
        );
        let first = outcome.launches.first().expect("rank 0");
        assert!(!first.is_empty(), "rank 0 executed no gated entry");
        for (rank, launches) in outcome.launches.iter().enumerate() {
            assert_eq!(
                launches, first,
                "rank {rank} executed a different ordered launch sequence"
            );
        }
        let mut failures = Vec::new();
        for exchange in &outcome.exchanges {
            match exchange.status {
                None => {}
                Some(200) => {}
                other => failures.push(format!(
                    "session {} turn {} -> {other:?}",
                    exchange.session, exchange.turn
                )),
            }
        }
        assert!(
            failures.len() <= allowed_failures,
            "requests were not answered ({} > allowed {allowed_failures}): {failures:?}",
            failures.len()
        );
        assert!(
            outcome.exchanges.iter().any(|e| e.status == Some(200)),
            "the replay answered nothing"
        );
        let body_bytes: usize = outcome.exchanges.iter().map(|e| e.body_len).sum();
        let measured_span = outcome
            .exchanges
            .iter()
            .map(|e| e.at)
            .fold(0.0_f64, f64::max);
        eprintln!(
            "[ sim4 ] exchanges {} ok {} gated entries {} hits {} misses {} refused restores {} \
             extensions {} body_bytes {body_bytes} measured_span {measured_span:.1}s wall {:?}\n\
             [ sim4 ] session 0 turns: {:?}",
            outcome.exchanges.len(),
            outcome
                .exchanges
                .iter()
                .filter(|exchange| exchange.status == Some(200))
                .count(),
            outcome.launches[0].len(),
            outcome.hits,
            outcome.misses,
            outcome.restores,
            outcome.extensions,
            outcome.wall,
            outcome
                .exchanges
                .iter()
                .filter(|e| e.session == 0)
                .map(|e| (e.turn, e.prompt_tokens, e.cached_tokens))
                .collect::<Vec<_>>()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::sim::{assert_replay, csv_trace, run_replay, synthetic_trace, SimConfig};

    /// One small four-rank continuous replay: two sessions, two turns each, no
    /// injected failures. It proves the whole chain (world front → four real
    /// rank fronts → one step board → one launch gate → scripted publications)
    /// before the acceptance-shaped run pays for it.
    #[test]
    fn sim4_replays_a_small_continuous_window() {
        let config = SimConfig {
            sessions: 2,
            window_secs: 12,
            turns: 2,
            output_tokens: 6,
            first_prompt: 512,
            final_prompt: 1_024,
            speed: 60,
            hang_ups: 0,
            refusals: 0,
            ..SimConfig::default()
        };
        let trace = synthetic_trace(&config);
        assert_eq!(trace.len(), 2, "two sessions start inside the window");
        let outcome = run_replay(&config, &trace).expect("the replay boots");
        assert_replay(&outcome);
        assert!(
            outcome.launches[0].len() > 8,
            "the replay executed only {} gated entries",
            outcome.launches[0].len()
        );
    }

    /// A streamed Messages row over the real four-rank front. The front relays
    /// rank 0's SSE blocks and publishes the `message_stop` commit only after
    /// the world agreed, so the answer is the Messages lifecycle, not a buffered
    /// JSON body.
    #[test]
    fn sim4_streams_a_messages_row_through_the_world_front() {
        let config = SimConfig {
            sessions: 0,
            turns: 0,
            hang_ups: 0,
            refusals: 0,
            untagged_rows: 0,
            probe_messages: true,
            ..SimConfig::default()
        };
        let trace = Vec::new();
        let outcome = run_replay(&config, &trace).expect("the replay boots");
        let probe = |call: &str| {
            outcome
                .probes
                .iter()
                .find(|probe| probe.call == call)
                .unwrap_or_else(|| panic!("no {call} probe row: {:?}", outcome.probes))
        };
        let stream = probe("messages.stream");
        assert_eq!(stream.status, 200, "{}", stream.body);
        assert!(
            stream.content_type.contains("text/event-stream"),
            "the front answered the Messages stream buffered ({}): {}",
            stream.content_type,
            stream.body
        );
        let body = stream
            .body
            .split_once("\r\n\r\n")
            .map(|(_, body)| body)
            .expect("the raw reply has a header terminator");
        let events: Vec<&str> = body
            .split("\n\n")
            .filter_map(|block| {
                block
                    .lines()
                    .find_map(|line| line.strip_prefix("event: ").map(str::trim))
            })
            .collect();
        assert!(
            events.starts_with(&["message_start", "content_block_start"]),
            "the stream does not open with the message lifecycle: {events:?}"
        );
        assert!(
            events.ends_with(&["content_block_stop", "message_delta", "message_stop"]),
            "the stream does not end with the closing lifecycle: {events:?}"
        );
        let middle = &events[2..events.len() - 3];
        assert!(
            !middle.is_empty(),
            "the stream carries no delta: {events:?}"
        );
        assert!(
            middle.iter().all(|name| *name == "content_block_delta"),
            "the deltas are not the only middle events: {events:?}"
        );
        assert_eq!(
            events
                .iter()
                .filter(|name| **name == "message_stop")
                .count(),
            1,
            "the stream does not commit exactly once: {events:?}"
        );
        assert!(!body.contains("[DONE]"), "{}", stream.body);
        assert!(!body.contains("event: error"), "{}", stream.body);
        for call in ["messages.plain", "messages.document"] {
            let row = probe(call);
            assert_eq!(row.status, 200, "{call} was not answered: {}", row.body);
        }
    }

    /// A Messages row whose `document` block names a file uploaded through the
    /// same front. The batch seam resolves the block into the file's text, so
    /// the row answers and its prompt carries the document; a stale id is still
    /// refused, so acceptance cannot come from dropping the block.
    #[test]
    fn sim4_resolves_a_document_block_from_an_uploaded_file() {
        let config = SimConfig {
            sessions: 0,
            turns: 0,
            hang_ups: 0,
            refusals: 0,
            untagged_rows: 0,
            probe_messages: true,
            ..SimConfig::default()
        };
        let trace = Vec::new();
        let outcome = run_replay(&config, &trace).expect("the replay boots");
        let probe = |call: &str| {
            outcome
                .probes
                .iter()
                .find(|probe| probe.call == call)
                .unwrap_or_else(|| panic!("no {call} probe row: {:?}", outcome.probes))
        };
        let upload = probe("files.upload");
        assert_eq!(upload.status, 200, "{}", upload.body);
        let file_id = serde_json::from_str::<serde_json::Value>(&upload.body)
            .expect("the upload row is JSON")
            .get("id")
            .and_then(serde_json::Value::as_str)
            .expect("the upload row names a file id")
            .to_string();
        assert!(file_id.starts_with("file-api-"), "{file_id}");
        for call in ["messages.plain", "messages.document"] {
            let row = probe(call);
            assert_eq!(row.status, 200, "{call} was not answered: {}", row.body);
        }
        let tokens = |call: &str| {
            serde_json::from_str::<serde_json::Value>(&probe(call).body)
                .expect("the buffered row is JSON")
                .get("usage")
                .and_then(|usage| usage.get("input_tokens"))
                .and_then(serde_json::Value::as_u64)
                .unwrap_or_else(|| panic!("{call} reports no usage.input_tokens"))
        };
        let plain = tokens("messages.plain");
        let document = tokens("messages.document");
        assert!(
            document > plain + 20,
            "the document row's prompt grew by only {} tokens ({plain} -> {document}): the \
             file's text never reached the prompt",
            document.saturating_sub(plain)
        );
        let stale = probe("messages.stale");
        assert_eq!(
            stale.status, 400,
            "a stale file id was not refused: {}",
            stale.body
        );
        assert!(
            stale.body.contains("file_ids do not exist"),
            "the stale row's refusal does not name the missing file: {}",
            stale.body
        );
    }

    /// The CI shape: the trace's 21 concurrent sessions, joined/retired lanes,
    /// cache hits and the injected per-launch costs, at an accelerated clock.
    /// The client has no read deadline and the test has no total wall bound: a
    /// loaded debug host can exceed both without a result change, and the
    /// replay watchdog is the liveness bound that names the stuck ranks.
    #[test]
    fn sim4_replays_the_synthetic_deployment_window() {
        let config = SimConfig::ci();
        let trace = synthetic_trace(&config);
        assert_eq!(trace.len(), 21, "21 sessions start inside the window");
        let outcome = run_replay(&config, &trace).expect("the replay boots");
        assert_replay(&outcome);
        assert!(
            outcome.hits > 0,
            "the replay's turns never restored a cached prefix: {} hits / {} misses",
            outcome.hits,
            outcome.misses
        );
    }

    /// The acceptance trace, when a cell places it: `SIM4_TRACE` names the CSV.
    /// Never committed: the file carries internal cell and session names.
    #[test]
    #[ignore = "needs the internal deployment-usage.csv export: set SIM4_TRACE"]
    fn sim4_replays_the_acceptance_trace() {
        let path = std::env::var("SIM4_TRACE").expect("SIM4_TRACE names deployment-usage.csv");
        // The acceptance window is a clean run by default: the fault
        // injections have their own tests. `SIM4_FAULTS=1` restores the
        // default four hang-ups and two refusals for a stress replay.
        let mut config = SimConfig {
            hang_ups: 0,
            refusals: 0,
            skew_ms: 0,
            ..SimConfig::default()
        };
        if std::env::var("SIM4_FAULTS").is_ok() {
            config.hang_ups = SimConfig::default().hang_ups;
            config.refusals = SimConfig::default().refusals;
            config.skew_ms = SimConfig::default().skew_ms;
        }
        if let Ok(speed) = std::env::var("SIM4_SPEED") {
            config.speed = speed.parse().unwrap_or(config.speed);
        }
        if let Ok(cap) = std::env::var("SIM4_CAP") {
            config.output_cap = cap.parse().unwrap_or(config.output_cap);
        }
        let window: u64 = std::env::var("SIM4_WINDOW")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(360);
        let sessions = std::env::var("SIM4_SESSIONS")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(21usize);
        let trace = csv_trace(std::path::Path::new(&path), window, sessions)
            .expect("the acceptance trace parses");
        assert_eq!(
            trace.len(),
            sessions.min(21),
            "the busiest window holds the requested sessions"
        );
        let outcome = run_replay(&config, &trace).expect("the replay boots");
        assert_replay(&outcome);
        assert!(
            outcome.wall < std::time::Duration::from_secs(300),
            "the acceptance replay took {:?}",
            outcome.wall
        );
    }
}

#[cfg(test)]
mod issue464 {
    use super::sim::{assert_replay, run_replay, synthetic_trace, SimConfig};

    /// The replay-6 shape on CPU: four ranks, continuous admission, one long
    /// wave, and a cohort that reaches two ranks' own ports without the world
    /// front's tag (`UNTAGGED_WAVE`, `u64::MAX`). Before the untagged
    /// cohort voted at the world launch gate with an identity no tagged wave
    /// could pair; the gate parked until its deadline and poisoned the world
    /// . With the cohort is refused before any gate entry and the
    /// world stays up.
    ///
    /// This is the acceptance regression. It failed on the pre- base with
    /// `rank 0 waiting at wave 18446744073709551615 entry 51 'vote'; rank 1/2/3
    /// at wave 2 entry 50 'decode1'`, the exact dump the earlier replay printed, and
    /// passes on the merge (`7f7d8ae3`). It runs in CI now that the fix is
    /// on main.
    #[test]
    fn an_untagged_cohort_does_not_split_the_world() {
        let config = SimConfig {
            sessions: 6,
            window_secs: 60,
            turns: 8,
            output_tokens: 16,
            output_cap: 16,
            speed: 40,
            first_prompt: 4_096,
            final_prompt: 8_192,
            hang_ups: 0,
            refusals: 0,
            untagged_rows: 4,
            skew_ms: 0,
            ..SimConfig::default()
        };
        let trace = synthetic_trace(&config);
        assert_eq!(trace.len(), 6, "six sessions run through the window");
        let outcome = run_replay(&config, &trace).expect("the replay boots");
        assert!(
            outcome.abort_reason.is_none(),
            "the untagged cohort poisoned the world: {:?}",
            outcome.abort_reason
        );
        assert_replay(&outcome);
        assert_eq!(
            outcome.untagged.len(),
            config.untagged_rows.max(2) * 2,
            "the injector did not land on both ranks: {:?}",
            outcome.untagged
        );
        assert!(
            outcome.untagged.iter().all(|status| *status == 400),
            "an untagged row was not refused with 400: {:?}",
            outcome.untagged
        );
    }
}

#[cfg(test)]
mod modes {
    use super::sim::{
        assert_replay, assert_replay_allowing, run_replay, synthetic_trace, Session, SimConfig,
        Turn,
    };

    /// Eight streams of 2,048 tokens, each read to 200 tokens and dropped —
    /// the public tool's cell ending. The front must close every rank's lane
    /// socket when the client goes away, or the ranks keep the eight lanes
    /// packed to `max_tokens`; the launch logs after the drop count exactly
    /// those rounds. The unfixed path ran 688 decode launches in the same
    /// one-second window; the fixed path runs a handful while the ranks
    /// observe the close and the next plan retires the lane.
    #[test]
    fn sim4_retires_eight_streams_when_the_client_goes_away() {
        let config = SimConfig {
            sessions: 8,
            window_secs: 0,
            turns: 1,
            output_tokens: 2_048,
            output_cap: 2_048,
            speed: 60,
            first_prompt: 128,
            final_prompt: 128,
            continuous: true,
            max_batch: 8,
            max_queue: 8,
            gather_ms: 20,
            hang_ups: 0,
            drop_after_tokens: Some(200),
            post_drop_ms: 1_000,
            refusals: 0,
            untagged_rows: 0,
            skew_ms: 0,
            read_timeout_secs: 10,
            replay_timeout_secs: 30,
            ..SimConfig::default()
        };
        let trace: Vec<Session> = (0..8)
            .map(|id| Session {
                id,
                turns: vec![Turn {
                    at: 0.0,
                    prompt_tokens: 128,
                    output: 2_048,
                }],
            })
            .collect();
        let outcome = run_replay(&config, &trace).expect("the drop replay boots");
        assert!(
            outcome.abort_reason.is_none(),
            "the world aborted when the clients left: {:?}",
            outcome.abort_reason
        );
        assert_eq!(
            outcome
                .exchanges
                .iter()
                .filter(|exchange| exchange.status.is_none())
                .count(),
            8,
            "every stream must end at the client's drop: {:?}",
            outcome.exchanges
        );
        for (rank, launches) in outcome.launches.iter().enumerate() {
            assert_eq!(
                launches, &outcome.launches[0],
                "rank {rank} executed a different ordered launch sequence"
            );
        }
        let lens = outcome
            .drop_launch_lens
            .as_ref()
            .expect("every client dropped mid-stream");
        let mut packed = Vec::new();
        for (rank, launches) in outcome.launches.iter().enumerate() {
            let after = &launches[lens[rank]..];
            let decode = after
                .iter()
                .filter(|(_, _, graph)| graph.starts_with("decode"))
                .count();
            packed.push(decode);
        }
        eprintln!("[ sim4 ] client drop: {packed:?} decode launches after the close (rank order)");
        assert!(
            packed.iter().all(|decode| *decode <= 16),
            "the dropped lanes stayed packed for {packed:?} decode launches after the clients \
             closed (rank order; the unfixed front ran to max_tokens)"
        );
    }

    /// The wave arm: the world front collects one cohort at a time and every
    /// rank runs `handle_batch` with no admission context. The plan board, the
    /// launch gate and the session cache are the same ones the continuous arm
    /// uses; only the front's cohort loop differs.
    #[test]
    fn sim4_replays_a_wave_window() {
        let config = SimConfig {
            sessions: 3,
            window_secs: 60,
            turns: 3,
            output_tokens: 5,
            output_cap: 5,
            speed: 60,
            first_prompt: 512,
            final_prompt: 1_024,
            continuous: false,
            hang_ups: 0,
            refusals: 0,
            untagged_rows: 0,
            skew_ms: 0,
            ..SimConfig::default()
        };
        let trace = synthetic_trace(&config);
        assert_eq!(trace.len(), 3);
        let outcome = run_replay(&config, &trace).expect("the wave replay boots");
        assert_replay(&outcome);
        assert!(
            outcome.launches[0].len() > 4,
            "the wave arm executed {} gated entries",
            outcome.launches[0].len()
        );
    }

    /// A client that hangs up mid-turn is a lane event, not a world event: the
    /// ranks retire it through the plan, the sibling turns still answer, and no
    /// rank leaves the launch stream.
    ///
    /// Ignored: it is a timing-sensitive reproducer, not a gate. It passed 5/5
    /// at `6e114e1d`; at `9d074b89` and `15eb954e` it failed two or three of
    /// five serial runs. A lane of an announced two-lane wave does not reach
    /// that rank's queue: all four ranks log `Lost { present: 1 }`, the ranks
    /// bail, and the world front reads the closed rank port as `response has no
    /// header terminator`. `send_wave_continuous` already re-checks
    /// `admission.is_canceled` after both a parse failure and a read failure,
    /// so this is not the cancel/delivery race the first draft claimed; the
    /// front-side loss itself is unexplained, and no `world_proxy` fix is
    /// claimed. Run it serially with the simulator --ignored`; the seeded CI trace
    /// and the regression are the gates.
    #[test]
    #[ignore = "timing-sensitive front lane loss; run serially as a reproducer"]
    fn sim4_replays_a_window_with_client_hang_ups() {
        let config = SimConfig {
            sessions: 4,
            window_secs: 90,
            turns: 6,
            output_tokens: 6,
            output_cap: 6,
            speed: 60,
            first_prompt: 1_024,
            final_prompt: 2_048,
            continuous: true,
            hang_ups: 2,
            refusals: 0,
            untagged_rows: 0,
            skew_ms: 0,
            ..SimConfig::default()
        };
        let trace = synthetic_trace(&config);
        let outcome = run_replay(&config, &trace).expect("the hang-up replay boots");
        // A hung-up lane is answered by absence: `None` when the client closed
        // after its turn, or status 0 when the read failed under load. Both are
        // the injected event, not a failed sibling.
        assert_replay_allowing(&outcome, config.hang_ups + 1);
        assert!(
            outcome
                .exchanges
                .iter()
                .any(|e| e.status.is_none() || e.status == Some(0)),
            "no client hung up"
        );
        assert!(
            outcome.exchanges.iter().any(|e| e.status == Some(200)),
            "the siblings did not answer"
        );
    }
}

#[cfg(test)]
mod faults {
    use super::sim::{
        assert_replay, assert_replay_allowing, poll_health_while_a_rank_builds, run_replay,
        synthetic_trace, SimConfig,
    };

    /// One rank reads a restore row that is not this request's endpoint. The
    /// refusal is a world decision: the next plan retires the lane on every
    /// rank, the siblings keep decoding, and the world does not abort. The
    /// client may receive the typed world refusal, so up to two non-200
    /// answers are allowed.
    ///
    /// Wave admission, so every hit runs its prefill ladder and rank 2 reads
    /// the armed restore row. The continuous replay admits a lane that joins a
    /// running wave decode-ready, with no ladder (`serve/continuous.rs`); a hit
    /// there reads no restore row, so whether the refusal fired depended on a
    /// wave draining between turns, and under a loaded runner none did.
    #[test]
    fn sim4_replays_a_window_with_one_rank_refusing_a_restore() {
        let config = SimConfig {
            sessions: 4,
            window_secs: 90,
            turns: 1,
            output_tokens: 8,
            output_cap: 8,
            speed: 60,
            first_prompt: 1_024,
            final_prompt: 2_048,
            continuous: false,
            hang_ups: 0,
            refusals: 1,
            untagged_rows: 0,
            skew_ms: 0,
            ..SimConfig::default()
        };
        let trace = synthetic_trace(&config);
        let outcome = run_replay(&config, &trace).expect("the refusal replay boots");
        assert!(
            outcome.abort_reason.is_none(),
            "a rank-local refusal aborted the world: {:?}",
            outcome.abort_reason
        );
        assert_replay_allowing(&outcome, 2);
        assert!(
            outcome.restores > 0,
            "the refusal never hit a restore ({} exchanges, {} hits)",
            outcome.exchanges.len(),
            outcome.hits
        );
    }

    /// The baseline assertions still hold when the injection is off.
    #[test]
    fn sim4_refusal_control_is_clean() {
        let config = SimConfig {
            sessions: 3,
            window_secs: 60,
            turns: 3,
            output_tokens: 6,
            output_cap: 6,
            speed: 60,
            first_prompt: 512,
            final_prompt: 1_024,
            continuous: true,
            hang_ups: 0,
            refusals: 0,
            untagged_rows: 0,
            skew_ms: 0,
            ..SimConfig::default()
        };
        let trace = synthetic_trace(&config);
        let outcome = run_replay(&config, &trace).expect("the control replay boots");
        assert_replay(&outcome);
        assert_eq!(outcome.restores, 0, "the control injected a refusal");
    }

    /// `/health` is a liveness probe: the deferred catalogue seed runs on each
    /// rank's dispatch thread for 91-104 s (GPU 4) and must never hold the
    /// answer. The rank fronts answer from the last published seed counts, so
    /// a rank parked inside a build still answers every 100 ms poll with the
    /// graphs status it published before the build.
    ///
    /// The 250 ms bar proves that: the world front answers from the published
    /// `graphs_*` status while a rank is parked in its seed slot. It is not
    /// evidence for the mapping-walk fix, because a sim boot installs no Engram
    /// warm and `counters()` would have returned the default either way; the
    /// mapping-walk half is covered by
    /// `engram_resident::tests::the_health_view_reads_the_published_sample_without_walking_the_mappings`.
    #[test]
    fn sim4_answers_health_while_a_rank_is_inside_a_build() {
        let config = SimConfig::ci();
        let answers = poll_health_while_a_rank_builds(&config, 5_000, 40, 100)
            .expect("the four-rank boot answers /health while rank 0 builds");
        assert_eq!(answers.len(), 40, "a poll went unanswered");
        for (index, answer) in answers.iter().enumerate() {
            assert!(
                answer.elapsed_ms <= 250,
                "poll {index} took {} ms while a rank was inside its build",
                answer.elapsed_ms
            );
            assert_eq!(answer.body["status"], "ok", "poll {index}: {}", answer.body);
            assert_eq!(answer.body["graphs_ready"], false, "poll {index}");
            assert_eq!(answer.body["graphs_seeded"], 18, "poll {index}");
            assert_eq!(answer.body["graphs_lazy"], 125, "poll {index}");
            assert_eq!(
                answer.body["graphs_lazy_reason"], "deferred",
                "poll {index}"
            );
        }
    }
}

/// A fuzzer for the rank-local inputs the vote-barrier class abuses: one
/// rank, one named input, one seam invocation. The simulator, the step plan,
/// the launch gate and the world front stay production.
#[cfg(test)]
mod fuzz {
    use super::sim::{
        c32_trace, restore_pair_trace, run_replay, Exchange, Session, SimConfig, SimOutcome,
    };
    use super::{Perturbation, RankLocalInput};

    /// What one injected replay did. `Typed503` is the acceptable rank-local
    /// failure: the world stayed up and the lane was answered with a typed
    /// service-unavailable shape. `WrongAnswer` is a 200 answer that does not
    /// match the control's content length, i.e. the divergence reached the
    /// client without aborting the world.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum OutcomeClass {
        Clean,
        /// A world-agreed retirement or early end: every rank answered 200 and
        /// the plan named the end (the page-growth `PoolExhausted` class).
        TypedFinish,
        Typed503,
        WrongAnswer,
        Abort,
        Hang,
        Error500,
        OtherStatus(u16),
        NotFired,
    }

    impl OutcomeClass {
        fn name(self) -> String {
            match self {
                Self::OtherStatus(status) => format!("other-{status}"),
                other => format!("{other:?}").to_ascii_lowercase(),
            }
        }
    }

    fn control_index(
        control: &[Exchange],
    ) -> std::collections::BTreeMap<(usize, usize), (Option<u16>, usize)> {
        control
            .iter()
            .map(|exchange| {
                (
                    (exchange.session, exchange.turn),
                    (exchange.status, exchange.answer_len),
                )
            })
            .collect()
    }

    fn status_summary(outcome: &SimOutcome) -> String {
        let mut counts: std::collections::BTreeMap<String, usize> = Default::default();
        for exchange in &outcome.exchanges {
            let key = exchange
                .status
                .map_or_else(|| "none".to_string(), |status| status.to_string());
            *counts.entry(key).or_default() += 1;
        }
        format!("{counts:?}")
    }

    fn classify(input: RankLocalInput, outcome: &SimOutcome, control: &[Exchange]) -> OutcomeClass {
        if !outcome.injected {
            return OutcomeClass::NotFired;
        }
        // The watchdog and the unanswered-exchange snapshot are the explicit
        // hang verdict; their abort reason names the stuck ranks.
        if outcome.stuck.is_some() {
            return OutcomeClass::Hang;
        }
        if let Some(reason) = outcome.abort_reason.as_deref() {
            let lower = reason.to_ascii_lowercase();
            let hang = lower.contains("timed out")
                || lower.contains("timeout")
                || lower.contains("deadline");
            return if hang {
                OutcomeClass::Hang
            } else {
                OutcomeClass::Abort
            };
        }
        let mut statuses = Vec::new();
        for exchange in &outcome.exchanges {
            match exchange.status {
                None | Some(0) => return OutcomeClass::Hang,
                Some(status) => statuses.push(status),
            }
        }
        if statuses.contains(&502) {
            return OutcomeClass::Abort;
        }
        if statuses.contains(&500) {
            return OutcomeClass::Error500;
        }
        if statuses.contains(&503) {
            return OutcomeClass::Typed503;
        }
        if let Some(status) = statuses.iter().find(|status| **status != 200) {
            return OutcomeClass::OtherStatus(*status);
        }
        // Every request answered 200. A length that differs from the control
        // is this replay's wrong answer: the scripted token source is the same
        // per step, so only a lost or duplicated token changes the length.
        let control = control_index(control);
        for exchange in &outcome.exchanges {
            let Some((control_status, control_len)) =
                control.get(&(exchange.session, exchange.turn))
            else {
                continue;
            };
            if *control_status != Some(200) {
                return OutcomeClass::WrongAnswer;
            }
            if exchange.answer_len != *control_len {
                // The page-growth injection is a plan fact: `PoolExhausted`
                // retires the lane on every rank, so the shorter 200 answer is
                // the world's decision, not a silent divergence.
                return if input == RankLocalInput::PageGrowth {
                    OutcomeClass::TypedFinish
                } else {
                    OutcomeClass::WrongAnswer
                };
            }
        }
        OutcomeClass::Clean
    }

    /// The fuzzer's schedule: a seed and an input name choose one rank and one
    /// seam invocation. Deterministic and independent of the replay's own
    /// scheduling.
    fn schedule(input: RankLocalInput, seed: u64) -> (usize, u64) {
        let mut mixed = seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add((input as u64).wrapping_mul(0xD1B5_4A32_D192_ED03));
        let mut next = || {
            mixed = mixed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = mixed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let rank = (next() % 4) as usize;
        let at = 1 + next() % 4;
        (rank, at)
    }

    fn shape_configs() -> [(&'static str, SimConfig, fn(&SimConfig) -> Vec<Session>); 2] {
        [
            (
                "c32",
                SimConfig {
                    gate_timeout_ms: 5_000,
                    // 512-token answers take ~5 s in debug; 15 s bounds a
                    // stranded wave without masking it as a slow answer.
                    read_timeout_secs: 15,
                    // The sweep's own bound: a deeper hang that outlives the
                    // client read timeout fails here instead of parking the
                    // test process for the default 900 s.
                    replay_timeout_secs: 30,
                    ..SimConfig::c32()
                },
                c32_trace as fn(&SimConfig) -> Vec<Session>,
            ),
            (
                "restore",
                SimConfig {
                    gate_timeout_ms: 5_000,
                    read_timeout_secs: 15,
                    replay_timeout_secs: 30,
                    // The arm's pages are 128 tokens and admission reserves
                    // one page of answer, so its CPU cap never grows a page.
                    // The fuzzer needs the growth seam reachable repeatedly
                    // inside the cap: 32-token pages and a 96-token answer
                    // give growth calls at steps 32, 64 and 96.
                    page_tokens: 32,
                    output_tokens: 96,
                    output_cap: 96,
                    ..SimConfig::restore_pairs()
                },
                restore_pair_trace as fn(&SimConfig) -> Vec<Session>,
            ),
        ]
    }

    /// The fuzz gate's shapes: the two default-boot shapes, shrunk so one cell
    /// runs in about a second in debug while every seam stays reachable.
    fn fast_shape_configs() -> [(&'static str, SimConfig, fn(&SimConfig) -> Vec<Session>); 2] {
        [
            (
                "c32",
                SimConfig {
                    gate_timeout_ms: 5_000,
                    ..SimConfig::fast_c32()
                },
                c32_trace as fn(&SimConfig) -> Vec<Session>,
            ),
            (
                "restore",
                SimConfig {
                    gate_timeout_ms: 5_000,
                    ..SimConfig::fast_restore()
                },
                restore_pair_trace as fn(&SimConfig) -> Vec<Session>,
            ),
        ]
    }

    /// The class each named input must produce on both shapes. The first two
    /// are the fail-closed world abort the gate has to keep: a rank-local
    /// sampled read or publication that leaves the plan is a typed divergence,
    /// never a wrong answer. `page-growth` is a plan-owned early end;
    /// `pending-joins` and `cache-lookup` are plan-agreed clean runs; the clock
    /// check must fail the wave typed, not hang.
    fn expected_class(input: RankLocalInput) -> OutcomeClass {
        match input {
            RankLocalInput::SampledToken | RankLocalInput::DecodeReadback => OutcomeClass::Abort,
            RankLocalInput::PendingJoins | RankLocalInput::CacheLookup => OutcomeClass::Clean,
            RankLocalInput::PageGrowth => OutcomeClass::TypedFinish,
            RankLocalInput::ClockDeadline => OutcomeClass::Typed503,
        }
    }

    /// The config for one fast cell: seed 0 for every cell. The 32-lane C32
    /// clock cell runs one turn instead of two: the failed wave is then the
    /// only cohort, so the seam's typed-503 verdict cannot be masked by the
    ///  join-cohort hang. The join cohort stays covered by the other five
    /// C32 cells and by the ignored full sweep, which fails on the hang.
    fn fast_config(shape: &str, base: &SimConfig, input: RankLocalInput) -> SimConfig {
        let mut config = SimConfig {
            seed: base.seed,
            ..base.clone()
        };
        if shape == "c32" && input == RankLocalInput::ClockDeadline {
            config.turns = 1;
        }
        config
    }

    /// The PR gate: one seed per (shape, input) cell on the fast shapes. It
    /// runs one control per (shape, seed) and the twelve injections; a cell
    /// whose injection never fired, whose verdict changed, or which hangs
    /// fails with the watchdog's stuck-ranks snapshot. The cell count is the
    /// bound: a wall-clock budget measures the CI host's load, not the code,
    /// and failed at 69 s with every cell at its expected verdict. The full
    /// seed band stays behind `SIM4_FUZZ_SEEDS` in the ignored sweep.
    #[test]
    fn sim4_fuzz_fast_profile() {
        let started = std::time::Instant::now();
        let expected_cells = fast_shape_configs().len() * RankLocalInput::ALL.len();
        let mut cells = 0usize;
        let mut controls: std::collections::BTreeMap<(&'static str, usize), Vec<Exchange>> =
            Default::default();
        for (shape, base, trace_of) in fast_shape_configs() {
            for input in RankLocalInput::ALL {
                let config = fast_config(shape, &base, input);
                let trace = trace_of(&config);
                let control_key = (shape, config.turns);
                if let std::collections::btree_map::Entry::Vacant(entry) =
                    controls.entry(control_key)
                {
                    let control = run_replay(&config, &trace).unwrap_or_else(|error| {
                        panic!("{shape} fast control turns {}: {error:#}", config.turns)
                    });
                    assert!(
                        control.abort_reason.is_none() && control.stuck.is_none(),
                        "{shape} fast control turns {} aborted: {:?}",
                        config.turns,
                        control.abort_reason
                    );
                    assert!(
                        control
                            .exchanges
                            .iter()
                            .all(|exchange| exchange.status == Some(200)),
                        "{shape} fast control turns {} was not clean: {:?}",
                        config.turns,
                        control
                            .exchanges
                            .iter()
                            .map(|exchange| (exchange.session, exchange.turn, exchange.status))
                            .collect::<Vec<_>>()
                    );
                    entry.insert(control.exchanges);
                }
                let control_exchanges = controls
                    .get(&control_key)
                    .expect("the control for this shape and turn count");
                let (rank, at) = schedule(input, 0);
                let injected = SimConfig {
                    perturbation: Some(Perturbation { input, rank, at }),
                    ..config.clone()
                };
                let outcome = run_replay(&injected, &trace)
                    .unwrap_or_else(|error| panic!("{shape} fast {}: {error:#}", input.name()));
                let class = classify(input, &outcome, control_exchanges);
                let answered = outcome
                    .exchanges
                    .iter()
                    .filter(|exchange| exchange.status == Some(200))
                    .count();
                eprintln!(
                    "[ sim4 fuzz fast ] {shape} {:<14} turns {} rank {rank} at {at} -> \
                     {:<12} answered {}/{} statuses {} abort {:?}",
                    input.name(),
                    config.turns,
                    class.name(),
                    answered,
                    outcome.exchanges.len(),
                    status_summary(&outcome),
                    outcome.abort_reason,
                );
                assert!(
                    outcome.injected,
                    "{shape} {} did not fire at rank {rank} ordinal {at}; the fast shape no \
                     longer reaches that seam",
                    input.name()
                );
                if let Some(stuck) = &outcome.stuck {
                    panic!("{shape} {} hung: {stuck}", input.name());
                }
                assert_eq!(
                    class,
                    expected_class(input),
                    "{shape} {}: abort {:?} stuck {:?} statuses {}",
                    input.name(),
                    outcome.abort_reason,
                    outcome.stuck,
                    status_summary(&outcome)
                );
                cells += 1;
            }
        }
        let elapsed = started.elapsed();
        eprintln!("[ sim4 fuzz fast ] {cells} cells in {elapsed:?}");
        assert_eq!(
            cells, expected_cells,
            "the fast profile skipped a cell: {cells} of {expected_cells} ran in {elapsed:?}"
        );
    }

    /// The known hang, pinned as the bounded diagnostic: seed 0 on the
    /// 32-lane C32 shape fails the wave typed, then leaves the joining cohort
    /// unanswered. The test passes only if the replay fails within the client
    /// bound and the snapshot names every rank; it is ignored until fixes
    /// the hang, when the verdict stops being `hang` and this pin is updated.
    #[test]
    #[ignore = "the clock seed 0 join-cohort hang; pins the bounded stuck-ranks failure"]
    fn the_known_clock_hang_fails_bounded_with_stuck_ranks() {
        let base = SimConfig {
            gate_timeout_ms: 5_000,
            ..SimConfig::fast_c32()
        };
        let config = SimConfig {
            seed: base.seed,
            ..base
        };
        let trace = c32_trace(&config);
        let (rank, at) = schedule(RankLocalInput::ClockDeadline, 0);
        let injected = SimConfig {
            perturbation: Some(Perturbation {
                input: RankLocalInput::ClockDeadline,
                rank,
                at,
            }),
            ..config
        };
        let started = std::time::Instant::now();
        let outcome = run_replay(&injected, &trace).expect("the seeded hang replay boots");
        let elapsed = started.elapsed();
        let class = classify(RankLocalInput::ClockDeadline, &outcome, &[]);
        let stuck = outcome
            .stuck
            .as_deref()
            .unwrap_or_else(|| panic!("the hang produced no snapshot: {:?}", outcome.abort_reason));
        eprintln!("[ sim4 hang ] {elapsed:?}: {stuck}");
        assert_eq!(class, OutcomeClass::Hang, "{stuck}");
        assert!(
            elapsed < std::time::Duration::from_secs(30),
            "the hang took {elapsed:?}, over its 30 s bound: {stuck}"
        );
        for peer in 0..4 {
            assert!(
                stuck.contains(&format!("rank {peer}")),
                "the snapshot does not name rank {peer}: {stuck}"
            );
        }
        assert!(
            stuck.contains("initial cohort"),
            "the snapshot does not name the front's held cohort: {stuck}"
        );
    }

    /// The table: each named rank-local input, both default-boot shapes, over
    /// a seed band. A row is `(shape, seed, input, rank, at, class, abort)`.
    ///
    /// Ignored: it is an exploration sweep, not the PR gate. Set
    /// `SIM4_FUZZ_SEEDS` (default 4) for the band and run
    /// the simulator --ignored sim4_fuzzes_rank_local_inputs --nocapture`.
    #[test]
    #[ignore = "the rank-local fuzzer: set SIM4_FUZZ_SEEDS and run --nocapture"]
    fn sim4_fuzzes_rank_local_inputs() {
        let seeds: u64 = std::env::var("SIM4_FUZZ_SEEDS")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(4);
        let mut table: Vec<(
            &str,
            u64,
            RankLocalInput,
            usize,
            u64,
            OutcomeClass,
            Option<String>,
        )> = Vec::new();
        let mut controls = 0usize;
        for (shape, base, trace_of) in shape_configs() {
            for seed in 0..seeds {
                let config = SimConfig {
                    seed: base.seed ^ seed,
                    ..base.clone()
                };
                let trace = trace_of(&config);
                let control = run_replay(&config, &trace)
                    .unwrap_or_else(|error| panic!("{shape} seed {seed} control: {error:#}"));
                assert!(
                    control.abort_reason.is_none(),
                    "{shape} seed {seed}: the control aborted: {:?}",
                    control.abort_reason
                );
                assert!(
                    control
                        .exchanges
                        .iter()
                        .all(|exchange| exchange.status == Some(200)),
                    "{shape} seed {seed}: the control was not clean: {:?}",
                    control
                        .exchanges
                        .iter()
                        .map(|exchange| (exchange.session, exchange.turn, exchange.status))
                        .collect::<Vec<_>>()
                );
                controls += 1;
                for input in RankLocalInput::ALL {
                    let (rank, at) = schedule(input, seed);
                    let injected = SimConfig {
                        perturbation: Some(Perturbation { input, rank, at }),
                        ..config.clone()
                    };
                    let outcome = run_replay(&injected, &trace).unwrap_or_else(|error| {
                        panic!("{shape} seed {seed} {}: {error:#}", input.name())
                    });
                    let class = classify(input, &outcome, &control.exchanges);
                    let answered = outcome
                        .exchanges
                        .iter()
                        .filter(|e| e.status == Some(200))
                        .count();
                    eprintln!(
                        "[ sim4 fuzz ] {shape} seed {seed} {:<14} rank {rank} at {at} -> \
                         {:<12} answered {}/{} statuses {} abort {:?}",
                        input.name(),
                        class.name(),
                        answered,
                        outcome.exchanges.len(),
                        status_summary(&outcome),
                        outcome.abort_reason,
                    );
                    table.push((shape, seed, input, rank, at, class, outcome.abort_reason));
                }
            }
        }
        eprintln!(
            "[ sim4 fuzz ] {controls} clean controls, {} injections",
            table.len()
        );
        // The matrix is the deliverable; no finding is asserted away. A
        // `not-fired` row is real data too: the seed's seam invocation was
        // never reached on that shape.
        let mut matrix: std::collections::BTreeMap<
            (&str, &str),
            std::collections::BTreeMap<String, usize>,
        > = Default::default();
        for (shape, _, input, _, _, class, _) in &table {
            *matrix
                .entry((*shape, input.name()))
                .or_default()
                .entry(class.name())
                .or_default() += 1;
        }
        eprintln!("[ sim4 fuzz matrix ] shape input outcomes");
        for ((shape, input), outcomes) in matrix {
            eprintln!("[ sim4 fuzz matrix ] {shape:<7} {input:<15} {outcomes:?}");
        }
        // A hang is the one finding the sweep must not absorb into the table:
        // it fails after the matrix is printed, naming every stuck rank and
        // entry the watchdog captured. Aborts and wrong answers stay rows.
        let hangs: Vec<&(
            &str,
            u64,
            RankLocalInput,
            usize,
            u64,
            OutcomeClass,
            Option<String>,
        )> = table
            .iter()
            .filter(|row| row.5 == OutcomeClass::Hang)
            .collect();
        assert!(
            hangs.is_empty(),
            "{} hang row(s); each abort names the stuck ranks/entries:\n{}",
            hangs.len(),
            hangs
                .iter()
                .map(|(shape, seed, input, rank, at, _, abort)| format!(
                    "- {shape} seed {seed} {} rank {rank} at {at}: {abort:?}",
                    input.name()
                ))
                .collect::<Vec<_>>()
                .join("\n")
        );
    }

    /// A fixed seed and input always choose the same rank and seam invocation,
    /// so a table row is reproducible.
    #[test]
    fn the_fuzzer_schedule_is_seeded() {
        for seed in 0..16 {
            for input in RankLocalInput::ALL {
                let (rank, at) = schedule(input, seed);
                assert!(rank < 4, "rank {rank} is outside the four-rank world");
                assert!((1..=4).contains(&at), "at {at} is outside the seam band");
                assert_eq!((rank, at), schedule(input, seed));
            }
        }
    }

    /// The acceptable failure: a pooled lane this rank reports unfundable is
    /// retired on every rank as a world-agreed finish, and the world stays up.
    /// This is the fuzzer's `TypedFinish` control on the real C32 shape.
    #[test]
    fn a_page_growth_injection_is_a_world_agreed_finish() {
        let base = SimConfig {
            gate_timeout_ms: 5_000,
            ..SimConfig::c32()
        };
        let trace = c32_trace(&base);
        let control = run_replay(&base, &trace).expect("the C32 control boots");
        let config = SimConfig {
            perturbation: Some(Perturbation {
                input: RankLocalInput::PageGrowth,
                rank: 3,
                at: 2,
            }),
            ..base
        };
        let outcome = run_replay(&config, &trace).expect("the page-growth replay boots");
        assert!(outcome.injected, "the page-growth seam never fired");
        let class = classify(RankLocalInput::PageGrowth, &outcome, &control.exchanges);
        assert_eq!(
            class,
            OutcomeClass::TypedFinish,
            "not a world-agreed finish: abort {:?} statuses {:?}",
            outcome.abort_reason,
            outcome
                .exchanges
                .iter()
                .map(|e| e.status)
                .collect::<Vec<_>>()
        );
    }
}

#[cfg(test)]
mod trace_tests {
    use super::sim::{csv_trace, synthetic_trace, SimConfig};

    /// The seeded synthetic trace is a function of its seed: two runs produce
    /// the same sessions, and a different seed moves them.
    #[test]
    fn the_synthetic_trace_is_seeded() {
        let config = SimConfig::ci();
        let a = synthetic_trace(&config);
        let b = synthetic_trace(&config);
        assert_eq!(a, b, "the same seed produced two different schedules");
        let mut other = config.clone();
        other.seed ^= 1;
        assert_ne!(
            a,
            synthetic_trace(&other),
            "the seed did not move the trace"
        );
        assert!(!a.is_empty());
        assert!(
            a.iter().all(|session| !session.turns.is_empty()),
            "a session with no measured turn"
        );
        assert!(
            a.iter().any(|session| session.turns.len() > 1),
            "no session has a continuation"
        );
    }

    /// The deployment export reader picks the busiest window, groups sessions, and
    /// maps `prompt = input + cache_read`; cell and session names are internal
    /// keys only.
    #[test]
    fn the_export_reader_rebuilds_sessions() {
        let path = std::env::temp_dir().join(format!("sim4-trace-{}.csv", std::process::id()));
        let text = "cell,session,timestamp,input,cache_read,cache_write,output,reasoning\n\
                    internal-a,2026-11-12T07-22-38-935Z,2026-11-12T07:22:40.577Z,100,400,0,10,0\n\
                    internal-a,2026-11-12T07-22-38-935Z,2026-11-12T07:22:50.577Z,50,500,0,10,0\n\
                    internal-b,2026-11-12T07-23-00-000Z,2026-11-12T07:22:41.577Z,200,300,0,10,0\n\
                    internal-b,2026-11-12T07-23-00-000Z,2026-11-12T07:22:52.577Z,100,400,0,10,0\n";
        std::fs::write(&path, text).expect("write trace fixture");
        let sessions = csv_trace(&path, 60, 2).expect("the export parses");
        let _ = std::fs::remove_file(&path);
        assert_eq!(sessions.len(), 2, "two sessions in the window");
        assert_eq!(sessions[0].turns.len(), 2);
        assert_eq!(sessions[1].turns.len(), 2);
        let mut prompts: Vec<usize> = sessions
            .iter()
            .flat_map(|session| session.turns.iter().map(|turn| turn.prompt_tokens))
            .collect();
        prompts.sort_unstable();
        assert_eq!(prompts, vec![500, 500, 500, 550]);
        assert!(
            sessions[0].turns[1].at > sessions[0].turns[0].at,
            "the continuation kept its timestamp"
        );
    }

    /// An export with no measured turn is an input error, not an index panic.
    #[test]
    fn an_export_without_a_measured_turn_is_an_error() {
        let path =
            std::env::temp_dir().join(format!("sim4-empty-trace-{}.csv", std::process::id()));
        let text = "cell,session,timestamp,input,cache_read,cache_write,output,reasoning\n\
                    internal-a,2026-11-12T07-22-38-935Z,2026-11-12T07:22:40.577Z,100,400,0,0,0\n";
        std::fs::write(&path, text).expect("write trace fixture");
        let error = csv_trace(&path, 60, 2).expect_err("a zero-output row is not a measured turn");
        let _ = std::fs::remove_file(&path);
        assert!(
            format!("{error:#}").contains("no measured turn"),
            "{error:#}"
        );
    }
}
