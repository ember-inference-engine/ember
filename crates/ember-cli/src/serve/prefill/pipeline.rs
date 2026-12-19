//! Depth-2 event-fenced multi-chunk prefill pipelining.
//!
//! A whole-ladder multi-chunk prefill (e.g. `init` followed by `N` chunks of
//! `prefill4096` and a final sampling prefill) previously executed
//! `cuStreamSynchronize` after every single chunk before staging and launching
//! chunk `k + 1`. Each sync opened a full host-side round-trip bubble between
//! chunks (staging pack, H2D submit, TP4 `LaunchGate` rendezvous, and graph
//! launch) on the GPU critical path.
//!
//! Because all prefill H2D staging copies and graph launches execute on the
//! same serving stream (`self.stream`), CUDA FIFO stream ordering guarantees
//! that `H2D(k + 1)` and `Graph(k + 1)` execute strictly after `Graph(k)` and
//! its completion event `end_k` on the device. Depth-2 pipelining therefore
//! needs only:
//!
//! 1. **Double-bank pinned staging** (`prefill_upload` + `prefill_upload_alt`),
//!    swapped when deferring chunk `k` so chunk `k + 1` packs into idle host
//!    memory while chunk `k` executes on GPU. Bank `k` is released only after
//!    `wait_event_watched(&end_k)` proves `Graph(k)` complete.
//! 2. **Existing `arm_spec_launch_events` event pairs** (`begin_k`, `end_k`),
//!    already recorded on `self.stream` around every prefill launch.
//! 3. **Strict `STAGING_FRAMES == 2` Engram frame bound**: chunk `k` owns
//!    Engram frame `f` (`tickets = [T_k(f)]`), `prefetch_prefill_lookahead(k+1)`
//!    arms `k + 1` into `1 - f` (`tickets = [T_k(f), T_{k+1}(1-f)]`), chunk
//!    `k + 1` launches, and immediately after launching `k + 1` (while `k + 1`
//!    runs on GPU) chunk `k` retires via `wait_event_watched(&end_k)` and
//!    `finish_engram_delivery()` — popping `T_k(f)` and proving frame `f` idle
//!    *before* `prefetch_prefill_lookahead(k + 2)` arms frame `f`.

use std::time::Instant;

use super::super::mtp::wave_upload::PageableUploadOwner;
use super::super::DenseEvent;
use crate::engram_delivery::EngramTicketGuard;

/// All conditions gating whether whole-ladder prefill rung `k` may defer its
/// drain into rung `k + 1` via depth-2 event-fenced pipelining.
///
/// Every condition must hold for pipelining to engage; if any condition fails,
/// rung `k` takes the legacy synchronous `sync_stream_watched` path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PrefillPipelineEligibility {
    /// `--deterministic` disables pipelining and preserves single-rung sync.
    pub(crate) deterministic: bool,
    /// Production device session (`self.s.session.is_some()`); CPU scripted
    /// replays stay on the synchronous replay path.
    pub(crate) has_session: bool,
    /// Only whole-ladder prefill runs (`state.whole_ladder == true`) pipeline;
    /// chunk-stepped continuous joiners yield after one rung.
    pub(crate) whole_ladder: bool,
    /// `EMBER_STATE_WRITE` requires a host-visible sync between rungs.
    pub(crate) state_write_enabled: bool,
    /// Strictly another rung (`k + 1 < reports.len()`) follows in this ladder.
    pub(crate) has_next_rung: bool,
    /// Sampling rungs (`sample`, `is_sampling_launch`, or MTP `last_prefill`)
    /// must drain synchronously so publication and admission reads observe
    /// completed completion rows.
    pub(crate) is_sampling: bool,
    /// State-transfer rungs (`init`, `restore`, `snapshot`) must drain
    /// synchronously so their completion header is validated before any
    /// following rung reads or re-plans state.
    pub(crate) is_state_transfer: bool,
    /// A valid `(begin_k, end_k)` event pair was recorded on `self.stream`.
    pub(crate) has_events: bool,
    /// Alternate pinned upload bank (`prefill_upload_alt`) is currently clean
    /// (not left unsynced by an earlier failed drain).
    pub(crate) alt_upload_unsynced: bool,
    /// Engram is active for rung `k + 1` (`engram_full && engram_consumes`)
    /// yet rung `k + 1` was not armed as `PrearmedEngram::Staged`; falling back
    /// to the captured mailbox handshake requires draining rung `k` first so
    /// the shared mailbox ring word cannot race rung `k`'s device hash.
    pub(crate) next_engram_unarmed: bool,
    /// Shutdown has been requested; drain promptly rather than queueing more
    /// async work.
    pub(crate) shutdown_requested: bool,
    /// Caller-specific overlap blocker (e.g. a refused restore lane running in
    /// lockstep, or a dense sampling successor that must stage explicit
    /// per-request logprob buffers via synchronous H2D).
    pub(crate) next_blocks_overlap: bool,
}

/// Pure predicate deciding whether rung `k` may defer its drain into `k + 1`.
#[inline]
pub(crate) fn can_pipeline_prefill_rung(e: &PrefillPipelineEligibility) -> bool {
    !e.deterministic
        && e.has_session
        && e.whole_ladder
        && !e.state_write_enabled
        && e.has_next_rung
        && !e.is_sampling
        && !e.is_state_transfer
        && e.has_events
        && !e.alt_upload_unsynced
        && !e.next_engram_unarmed
        && !e.shutdown_requested
        && !e.next_blocks_overlap
}

/// Depth-2 pipelining and Engram-lookahead mode for one rung inside either a
/// whole-ladder drain or a contiguous multi-turn boundary slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SliceTurnPlan {
    /// Whether this rung may defer its drain into `k + 1` via depth-2
    /// event-fenced pipelining. Always `false` on the last turn of a boundary
    /// slice so no prefill DMA or Engram frame outlives the boundary into a
    /// decode step.
    pub(crate) allow_pipeline: bool,
    /// Whether `prefetch_prefill_lookahead` for `k + 1` selects the `Staged`
    /// arm (`true` when `k + 1` launches immediately next with no intervening
    /// decode step) or the `Deferred` arm (`false` on the last turn of a
    /// boundary slice, because a decode step runs before the next boundary).
    pub(crate) arm_staged_engram: bool,
}

impl SliceTurnPlan {
    /// Mode for a single serial rung (`prefill_launch`): never pipelines,
    /// preserves the lane's own `whole_ladder` flag for Engram lookahead.
    #[inline]
    pub(crate) const fn serial(whole_ladder: bool) -> Self {
        Self {
            allow_pipeline: false,
            arm_staged_engram: whole_ladder,
        }
    }

    /// Mode for a whole-ladder drain (`drain_dense_whole_ladder`).
    #[inline]
    pub(crate) const fn whole_ladder(whole_ladder: bool) -> Self {
        Self {
            allow_pipeline: whole_ladder,
            arm_staged_engram: whole_ladder,
        }
    }
}

/// Choose the pipelining and Engram-lookahead mode for turn `turn_idx` inside
/// a contiguous `slice_len`-turn planned prefill slice for one lane.
///
/// Only strictly interior turns (`turn_idx + 1 < slice_len`) whose immediate
/// successor turn matches `reports[k + 1]` may pipeline and arm `Staged`
/// Engram; the terminal turn of the slice (and any turn whose successor window
/// moved) drains synchronously and arms `Deferred` Engram for the next
/// boundary.
#[inline]
pub(crate) fn plan_slice_turn(
    turn_idx: usize,
    slice_len: usize,
    next_turn_matches_next_report: bool,
) -> SliceTurnPlan {
    let interior = turn_idx + 1 < slice_len && next_turn_matches_next_report;
    SliceTurnPlan {
        allow_pipeline: interior,
        arm_staged_engram: interior,
    }
}

/// Next Engram-consuming rung metadata (`graph`, `sequence`, `prompt_start`,
/// `prompt_end`) for Deferred lookahead arming.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct NextEngramRung {
    pub(crate) graph: String,
    pub(crate) sequence: i64,
    pub(crate) start: usize,
    pub(crate) end: usize,
}

/// Inputs deciding whether rung `k` should arm the next consuming rung's
/// CPU-only `Deferred` Engram host gather **before** entering
/// `launch_with_engram*`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PrelaunchEngramDecisionInput {
    /// Target executable uses cross-rank peer-copy (`#1236`), so
    /// `LaunchGate::launch` synchronously drains the GPU before returning.
    pub(crate) peer_exec: bool,
    /// No earlier depth-2 pipelined rung (`k - 1`) is still in flight.
    pub(crate) no_pending_rung: bool,
    /// Caller wants `Staged` (`true`) vs `Deferred` (`false`) lookahead for `k + 1`.
    pub(crate) arm_staged_engram: bool,
    /// Lane is healthy (not a refused restore running lockstep to retirement).
    pub(crate) accept_admission: bool,
    /// Rung `k` consumes Engram rows (`engram_tokens > 0`).
    pub(crate) current_consumes_engram: bool,
    /// Rung `k` already owns a prearmed Engram gather (`Gathered` queued ahead
    /// on the FIFO prefetch worker or `Staged` already resident on GPU), so
    /// queueing the next rung's host gather cannot contend with a synchronous
    /// mailbox gather for `k`.
    pub(crate) current_has_prearmed: bool,
    /// `state.prearmed` is currently empty after `take_prearmed_engram`
    /// (always true when `current_consumes_engram`; false on `init*`/`restore*`/
    /// `snapshot*` when admission or an earlier rung already prearmed the next
    /// consuming rung).
    pub(crate) state_prearmed_empty: bool,
    /// A subsequent Engram-consuming rung exists in `reports[k + 1..]`.
    pub(crate) has_next_engram_rung: bool,
}

/// Decide whether to arm the next consuming rung's CPU-only `Deferred` Engram
/// host gather before launching rung `k`:
/// - On an Engram-consuming rung (`current_consumes_engram == true`) that
///   already holds `prearmed`, arm before launch whenever `k` is a `#1236`
///   peer-copy graph (whose `LaunchGate::launch` blocks until GPU completion)
///   or the caller already selected `Deferred` (`!arm_staged_engram`).
///   Preserves `Staged` depth-2 pipelining on non-peer-copy whole ladders.
/// - On a non-consuming rung (`init*`/`restore*`/`snapshot*`,
///   `current_consumes_engram == false`) whose `state.prearmed` slot is empty
///   (e.g. after `C > 8` admission `PREFETCH_POOL_SLOTS` overflow or
///   post-refusal re-staging), arm `Deferred` for the next consuming rung
///   before launch: `Deferred` never touches the `Staged` ticket FIFO, and
///   `k` issues zero Engram DRAM traffic.
#[inline]
pub(crate) fn should_prelaunch_deferred_engram(input: &PrelaunchEngramDecisionInput) -> bool {
    if !input.no_pending_rung
        || !input.accept_admission
        || !input.has_next_engram_rung
        || !input.state_prearmed_empty
    {
        return false;
    }
    if input.current_consumes_engram {
        input.current_has_prearmed && (input.peer_exec || !input.arm_staged_engram)
    } else {
        input.peer_exec || !input.arm_staged_engram
    }
}

/// Effective `arm_staged_engram` flag for post-launch `prepare_next`: on a
/// `#1236` peer-copy graph, `LaunchGate::launch` has already synchronously
/// drained rung `k` before returning, so post-launch lookahead arms `Deferred`
/// (async background host gather) rather than blocking on `Staged` staging
/// while GPUs sit idle.
#[inline]
pub(crate) fn post_launch_arm_staged_engram(arm_staged_engram: bool, peer_exec: bool) -> bool {
    arm_staged_engram && !peer_exec
}

/// Pure scan locating the next Engram-consuming rung in `reports[k + 1..]`,
/// skipping intermediate non-consuming rungs (e.g. `snapshot1` checkpoints) so
/// `Deferred` host gathers overlap with the full prefill rung ahead of a
/// sub-millisecond `snapshot1`.
pub(crate) fn next_deferred_engram_rung_with(
    reports: &[crate::contract_stage::Report],
    k: usize,
    consumes: impl Fn(&str) -> bool,
) -> Option<NextEngramRung> {
    let tail = reports.get(k.saturating_add(1)..)?;
    let offset = super::super::Serving::first_engram_rung(tail, consumes)?;
    let next = &tail[offset];
    Some(NextEngramRung {
        graph: next.graph.clone(),
        sequence: next.sequence,
        start: next.prompt_start,
        end: next.prompt_end,
    })
}

impl super::super::Serving {
    /// Locate the next Engram-consuming rung in `reports[k + 1..]`, scanning
    /// past intermediate non-consuming rungs (e.g. `snapshot1` checkpoints) so
    /// `Deferred` host gathers overlap with the full prefill rung ahead of a
    /// sub-millisecond `snapshot1`.
    pub(crate) fn next_deferred_engram_rung(
        &self,
        reports: &[crate::contract_stage::Report],
        k: usize,
    ) -> Option<NextEngramRung> {
        if self.engram_delivery.is_none() || !self.engram_full() {
            return None;
        }
        next_deferred_engram_rung_with(reports, k, |graph| self.engram_consumes(graph))
    }

    /// Best-effort pre-launch `Deferred` Engram host gather for native MTP and
    /// dense prefill rungs (`Refs #2516, #2479`).
    ///
    /// Returns `Ok(true)` iff `state_prearmed` was armed here (so the caller
    /// skips duplicate post-launch lookahead and drops `state_prearmed` on
    /// launch error). Returns `Ok(false)` when ineligible or when
    /// `PREFETCH_POOL_SLOTS` is momentarily full (allowing post-launch
    /// `prepare_next` to retry once `complete_prefetch` frees rung `k`'s slot).
    pub(crate) fn try_prelaunch_deferred_engram_lookahead(
        &mut self,
        ids: &[u32],
        next_engram: Option<&NextEngramRung>,
        input: PrelaunchEngramDecisionInput,
        state_prearmed: &mut Option<super::super::PrearmedEngram>,
    ) -> anyhow::Result<bool> {
        if !should_prelaunch_deferred_engram(&input) {
            return Ok(false);
        }
        let Some(next) = next_engram else {
            return Ok(false);
        };
        self.prefetch_prefill_lookahead(
            ids,
            &next.graph,
            next.sequence,
            next.start,
            next.end,
            false,
            state_prearmed,
        )?;
        Ok(state_prearmed.is_some())
    }

    /// Post-launch fallback lookahead for native MTP and dense prefill rungs:
    /// - Skips if `prelaunched_lookahead` already armed `state_prearmed` before
    ///   launch, or if the current rung did not arm an Engram ticket
    ///   (`!current_armed`) or the lane is retiring (`!accept_admission`).
    /// - Uses `Staged` only when `post_launch_arm_staged_engram(arm_staged_engram, peer_exec)`
    ///   is true (non-peer-copy whole ladder / interior slice), targeting the
    ///   immediate `next_rung` (`reports[k + 1]`).
    /// - Otherwise arms `Deferred` for `next_deferred_engram` (scanning past
    ///   intermediate `snapshot*` checkpoints and retrying after a pre-launch
    ///   `PREFETCH_POOL_SLOTS` overflow once `complete_prefetch` releases rung
    ///   `k`'s slot).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn arm_post_launch_engram_lookahead(
        &mut self,
        ids: &[u32],
        next_rung: Option<&NextEngramRung>,
        next_deferred_engram: Option<&NextEngramRung>,
        prelaunched_lookahead: bool,
        current_armed: bool,
        accept_admission: bool,
        arm_staged_engram: bool,
        peer_exec: bool,
        state_prearmed: &mut Option<super::super::PrearmedEngram>,
    ) -> anyhow::Result<()> {
        if prelaunched_lookahead || !current_armed || !accept_admission {
            return Ok(());
        }
        let arm_staged = post_launch_arm_staged_engram(arm_staged_engram, peer_exec);
        let target = if arm_staged {
            next_rung
        } else {
            next_deferred_engram
        };
        let Some(next) = target else {
            return Ok(());
        };
        self.prefetch_prefill_lookahead(
            ids,
            &next.graph,
            next.sequence,
            next.start,
            next.end,
            arm_staged,
            state_prearmed,
        )
    }
}

/// Fail-closed check for whether `graph` is a state-transfer rung (`init`,
/// `restore`, or `snapshot`). Unknown graph names also return `true` so they
/// never skip synchronous draining.
#[inline]
pub(crate) fn is_state_transfer_graph(graphs: &[ember_core::GraphContract], graph: &str) -> bool {
    use crate::contract_stage::kind;
    let Some(contract) = graphs.iter().find(|contract| contract.name == graph) else {
        return true;
    };
    matches!(contract.kind, kind::INIT | kind::RESTORE | kind::SNAPSHOT)
}

/// Deferred non-sampling, non-state-transfer MTP prefill rung `k` executing on
/// `self.stream` while rung `k + 1` stages and launches behind it.
pub(crate) struct PendingMtpRung {
    pub(crate) k: usize,
    pub(crate) graph: String,
    pub(crate) prompt_start: usize,
    pub(crate) prompt_end: usize,
    pub(crate) tokens: usize,
    pub(crate) record: Option<(usize, i64)>,
    pub(crate) launch_began: Instant,
    pub(crate) perf_started: Instant,
    pub(crate) pref_stage: Option<Instant>,
    pub(crate) rung_began: Option<Instant>,
    pub(crate) frame_us: u64,
    pub(crate) copy_us: u64,
    pub(crate) build_us: u64,
    pub(crate) launch_us: u64,
    pub(crate) gate_us: u64,
    pub(crate) begin_event: DenseEvent,
    pub(crate) end_event: DenseEvent,
    pub(crate) engram_guard: Option<EngramTicketGuard>,
}

/// Deferred non-sampling, non-state-transfer dense prefill rung `k` executing
/// on `self.stream` while rung `k + 1` stages and launches behind it.
pub(crate) struct PendingDenseRung {
    pub(crate) k: usize,
    pub(crate) graph: String,
    pub(crate) prompt_start: usize,
    pub(crate) prompt_end: usize,
    pub(crate) tokens: usize,
    pub(crate) record: Option<(usize, i64)>,
    pub(crate) launch_began: Instant,
    pub(crate) perf_started: Instant,
    pub(crate) pref_stage: Option<Instant>,
    pub(crate) rung_began: Option<Instant>,
    pub(crate) frame_us: u64,
    pub(crate) copy_us: u64,
    pub(crate) build_us: u64,
    pub(crate) launch_us: u64,
    pub(crate) gate_us: u64,
    pub(crate) begin_event: DenseEvent,
    pub(crate) end_event: DenseEvent,
    pub(crate) engram_guard: Option<EngramTicketGuard>,
    pub(crate) staged_owner: PageableUploadOwner,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct RungSpec {
        name: &'static str,
        is_sampling: bool,
        is_state_transfer: bool,
        consumes_engram: bool,
        has_events: bool,
        prefetch_succeeds: bool,
        fail_stage: bool,
        fail_launch: bool,
        fail_wait_event: bool,
        fail_engram_finish: bool,
        fail_next_prepare: bool,
        fail_stream_sync: bool,
    }

    impl RungSpec {
        fn prefill(name: &'static str) -> Self {
            Self {
                name,
                is_sampling: false,
                is_state_transfer: false,
                consumes_engram: true,
                has_events: true,
                prefetch_succeeds: true,
                fail_stage: false,
                fail_launch: false,
                fail_wait_event: false,
                fail_engram_finish: false,
                fail_next_prepare: false,
                fail_stream_sync: false,
            }
        }

        fn init() -> Self {
            Self {
                name: "init",
                is_sampling: false,
                is_state_transfer: true,
                consumes_engram: false,
                ..Self::prefill("init")
            }
        }

        fn snapshot() -> Self {
            Self {
                name: "snapshot",
                is_sampling: false,
                is_state_transfer: true,
                consumes_engram: false,
                ..Self::prefill("snapshot")
            }
        }

        fn sampling(name: &'static str) -> Self {
            Self {
                name,
                is_sampling: true,
                is_state_transfer: false,
                consumes_engram: true,
                ..Self::prefill(name)
            }
        }
    }

    #[derive(Clone, Copy, Debug)]
    struct SimConfig {
        deterministic: bool,
        has_session: bool,
        whole_ladder: bool,
        state_write_enabled: bool,
        engram_full: bool,
        shutdown_requested: bool,
        next_blocks_overlap: bool,
    }

    impl Default for SimConfig {
        fn default() -> Self {
            Self {
                deterministic: false,
                has_session: true,
                whole_ladder: true,
                state_write_enabled: false,
                engram_full: true,
                shutdown_requested: false,
                next_blocks_overlap: false,
            }
        }
    }

    #[derive(Clone, Copy, Debug)]
    struct PendingSim {
        k: usize,
        event_id: usize,
        armed_engram: bool,
        fail_wait_event: bool,
        fail_engram_finish: bool,
    }

    /// Faithful simulation of the production depth-2 pipeline driver, tracking:
    /// - double-bank upload `unsynced` state & bank-overwrite violations,
    /// - `STAGING_FRAMES == 2` Engram FIFO tickets & frame-collision violations,
    /// - `cuStreamSynchronize` vs `cuEventSynchronize` counts,
    /// - strict rung-order retirement & `retired_timeline_end` provenance,
    /// - `#563` unsynced-bank preservation when recovery drains fail.
    #[derive(Debug, Default)]
    struct SimDevice {
        bank_unsynced: [bool; 2],
        active_bank: usize,
        bank_overwrite_violations: usize,
        engram_next_frame: usize,
        engram_tickets: VecDeque<(usize, usize)>, // (rung_k, frame)
        engram_max_in_flight: usize,
        engram_frame_collisions: usize,
        engram_aborts: usize,
        prearmed: Option<(usize, usize)>, // (rung_k, frame)
        stream_syncs: usize,
        event_syncs: usize,
        retired_order: Vec<usize>,
        retired_timeline_end: Option<usize>,
        timeline_windows: Vec<(usize, Option<usize>)>, // (k, prev_end)
        used_banks: Vec<usize>,
        trace: Vec<String>,
    }

    impl SimDevice {
        fn alt_bank(&self) -> usize {
            1 - self.active_bank
        }

        fn swap_banks(&mut self) {
            self.active_bank = 1 - self.active_bank;
        }

        fn arm_engram(&mut self, k: usize) -> usize {
            let frame = self.engram_next_frame;
            self.engram_next_frame = (self.engram_next_frame + 1) % 2;
            if self.engram_tickets.iter().any(|&(_, f)| f == frame) {
                self.engram_frame_collisions += 1;
            }
            self.engram_tickets.push_back((k, frame));
            self.engram_max_in_flight = self.engram_max_in_flight.max(self.engram_tickets.len());
            frame
        }

        fn finish_engram(&mut self, expected_k: usize, fail: bool) -> Result<(), String> {
            let popped = self.engram_tickets.pop_front();
            assert_eq!(
                popped.map(|(k, _)| k),
                Some(expected_k),
                "Engram FIFO out of order: expected rung {expected_k}, got {popped:?}"
            );
            if fail {
                Err(format!("engram finish failure at rung {expected_k}"))
            } else {
                Ok(())
            }
        }

        fn drop_prearmed(&mut self) {
            if let Some((k, _)) = self.prearmed.take() {
                if let Some(pos) = self.engram_tickets.iter().position(|&(rk, _)| rk == k) {
                    self.engram_tickets.remove(pos);
                    self.engram_aborts += 1;
                }
            }
        }

        fn sync_stream(&mut self, fail: bool) -> Result<(), String> {
            self.stream_syncs += 1;
            if fail {
                Err("stream sync failure".to_string())
            } else {
                Ok(())
            }
        }

        fn wait_event(&mut self, k: usize, fail: bool) -> Result<(), String> {
            self.event_syncs += 1;
            self.trace.push(format!("event_sync({k})"));
            if fail {
                Err(format!("event wait failure at rung {k}"))
            } else {
                Ok(())
            }
        }

        fn run_ladder(&mut self, rungs: &[RungSpec], cfg: SimConfig) -> Result<(), String> {
            // Admission arm: first Engram-consuming rung before init/restore.
            if cfg.engram_full {
                if let Some(first) = rungs.iter().position(|r| r.consumes_engram) {
                    if rungs[first].prefetch_succeeds {
                        let frame = self.arm_engram(first);
                        self.prearmed = Some((first, frame));
                        self.trace.push(format!("prefetch({first})"));
                    }
                }
            }

            let mut pending: Option<PendingSim> = None;

            for (k, rung) in rungs.iter().enumerate() {
                // Stage into active bank.
                if self.bank_unsynced[self.active_bank] {
                    self.bank_overwrite_violations += 1;
                }
                self.used_banks.push(self.active_bank);
                self.bank_unsynced[self.active_bank] = true;
                self.trace
                    .push(format!("stage({k},bank={})", self.active_bank));

                if rung.fail_stage || rung.fail_launch {
                    let err = if rung.fail_stage {
                        format!("stage failure at rung {k}")
                    } else {
                        format!("launch failure at rung {k}")
                    };
                    // Abort pending + settle abandoned current bank.
                    let drained =
                        !cfg.shutdown_requested && self.sync_stream(rung.fail_stream_sync).is_ok();
                    if drained {
                        self.bank_unsynced[self.active_bank] = false;
                        if pending.is_some() {
                            self.bank_unsynced[self.alt_bank()] = false;
                        }
                    }
                    self.retired_timeline_end = None;
                    if let Some(prev) = pending.take() {
                        if prev.armed_engram {
                            let _ = self.finish_engram(prev.k, false);
                        }
                    }
                    self.drop_prearmed();
                    return Err(err);
                }

                // Consume prearmed or arm captured mailbox on launch.
                let armed_k = if cfg.engram_full && rung.consumes_engram {
                    if let Some((pk, _)) = self.prearmed.take() {
                        assert_eq!(pk, k, "prearmed mismatch: expected {k}, got {pk}");
                    } else {
                        let _ = self.arm_engram(k);
                    }
                    true
                } else {
                    false
                };
                self.trace.push(format!("launch({k})"));

                // Immediately after launching k, retire pending(k-1) while k runs on GPU.
                if let Some(prev) = pending.take() {
                    let waited = self.wait_event(prev.k, prev.fail_wait_event);
                    if let Err(err) = waited {
                        // Leave alt bank unsynced (#563), pop prev ticket, then drain launched k.
                        self.retired_timeline_end = None;
                        if prev.armed_engram {
                            let _ = self.finish_engram(prev.k, false);
                        }
                        if !cfg.shutdown_requested
                            && self.sync_stream(rung.fail_stream_sync).is_ok()
                        {
                            self.bank_unsynced[self.active_bank] = false;
                        }
                        if armed_k {
                            let _ = self.finish_engram(k, false);
                        }
                        return Err(err);
                    }
                    // Proven complete: release alt bank and finish prev's Engram ticket.
                    self.bank_unsynced[self.alt_bank()] = false;
                    let finished = if prev.armed_engram {
                        self.finish_engram(prev.k, prev.fail_engram_finish)
                    } else {
                        Ok(())
                    };
                    if let Err(err) = finished {
                        self.retired_timeline_end = None;
                        if !cfg.shutdown_requested
                            && self.sync_stream(rung.fail_stream_sync).is_ok()
                        {
                            self.bank_unsynced[self.active_bank] = false;
                        }
                        if armed_k {
                            let _ = self.finish_engram(k, false);
                        }
                        return Err(err);
                    }
                    self.timeline_windows
                        .push((prev.k, self.retired_timeline_end));
                    self.retired_timeline_end = Some(prev.event_id);
                    self.retired_order.push(prev.k);
                    self.trace.push(format!("retire({}):pipe", prev.k));
                }

                if !rung.has_events {
                    self.retired_timeline_end = None;
                }

                // Overlap ensure_built(k+1) and prefetch(k+1) now that prev's frame is idle.
                let next_rung = rungs.get(k + 1);
                let prepare_res: Result<(), String> = if rung.fail_next_prepare {
                    Err(format!("next-rung prepare failure after rung {k}"))
                } else {
                    if let Some(next) = next_rung {
                        if armed_k
                            && cfg.engram_full
                            && next.consumes_engram
                            && next.prefetch_succeeds
                        {
                            let frame = self.arm_engram(k + 1);
                            self.prearmed = Some((k + 1, frame));
                            self.trace.push(format!("prefetch({})", k + 1));
                        }
                    }
                    Ok(())
                };

                if let Err(err) = prepare_res {
                    if !cfg.shutdown_requested && self.sync_stream(rung.fail_stream_sync).is_ok() {
                        self.bank_unsynced[self.active_bank] = false;
                    }
                    self.retired_timeline_end = None;
                    if armed_k {
                        let _ = self.finish_engram(k, false);
                    }
                    self.drop_prearmed();
                    return Err(err);
                }

                let next_engram_unarmed = next_rung.is_some_and(|next| {
                    cfg.engram_full && next.consumes_engram && self.prearmed.is_none()
                });
                let eligibility = PrefillPipelineEligibility {
                    deterministic: cfg.deterministic,
                    has_session: cfg.has_session,
                    whole_ladder: cfg.whole_ladder,
                    state_write_enabled: cfg.state_write_enabled,
                    has_next_rung: next_rung.is_some(),
                    is_sampling: rung.is_sampling,
                    is_state_transfer: rung.is_state_transfer,
                    has_events: rung.has_events,
                    alt_upload_unsynced: self.bank_unsynced[self.alt_bank()],
                    next_engram_unarmed,
                    shutdown_requested: cfg.shutdown_requested,
                    next_blocks_overlap: cfg.next_blocks_overlap,
                };

                if can_pipeline_prefill_rung(&eligibility) {
                    self.swap_banks();
                    pending = Some(PendingSim {
                        k,
                        event_id: k + 100,
                        armed_engram: armed_k,
                        fail_wait_event: rung.fail_wait_event,
                        fail_engram_finish: rung.fail_engram_finish,
                    });
                } else {
                    let synced = self.sync_stream(rung.fail_stream_sync);
                    if synced.is_ok() {
                        self.bank_unsynced[self.active_bank] = false;
                    }
                    let finished = if armed_k {
                        self.finish_engram(k, rung.fail_engram_finish)
                    } else {
                        Ok(())
                    };
                    synced?;
                    finished?;
                    if rung.has_events {
                        self.timeline_windows.push((k, self.retired_timeline_end));
                        self.retired_timeline_end = Some(k + 100);
                    }
                    self.retired_order.push(k);
                    self.trace.push(format!("retire({k}):sync"));
                }
            }

            assert!(
                pending.is_none(),
                "final rung must always drain synchronously"
            );
            Ok(())
        }
    }

    fn fnv1a_u64(values: &[usize]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &v in values {
            for b in (v as u64).to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        }
        h
    }

    #[test]
    fn ten_chunk_ladder_drops_stream_syncs_from_10_to_2_with_exact_engram_bound() {
        let mut rungs = vec![RungSpec::init()];
        for _ in 0..8 {
            rungs.push(RungSpec::prefill("prefill4096"));
        }
        rungs.push(RungSpec::sampling("prefill1024"));

        let mut piped = SimDevice::default();
        piped
            .run_ladder(&rungs, SimConfig::default())
            .expect("pipelined ladder");

        let mut sync_base = SimDevice::default();
        sync_base
            .run_ladder(
                &rungs,
                SimConfig {
                    deterministic: true,
                    ..SimConfig::default()
                },
            )
            .expect("sync ladder");

        assert_eq!(sync_base.stream_syncs, 10);
        assert_eq!(sync_base.event_syncs, 0);
        assert_eq!(
            piped.stream_syncs, 2,
            "only init and final sampling rung sync"
        );
        assert_eq!(
            piped.event_syncs, 8,
            "all 8 intermediate chunks retire via event sync"
        );
        assert_eq!(piped.bank_overwrite_violations, 0);
        assert_eq!(piped.engram_frame_collisions, 0);
        assert!(
            piped.engram_max_in_flight <= 2,
            "STAGING_FRAMES == 2 bound violated: {}",
            piped.engram_max_in_flight
        );
        assert!(piped.engram_tickets.is_empty());
        assert_eq!(piped.bank_unsynced, [false, false]);
        assert_eq!(piped.retired_order, sync_base.retired_order);
        assert_eq!(
            fnv1a_u64(&piped.retired_order),
            fnv1a_u64(&sync_base.retired_order)
        );
        assert_eq!(piped.timeline_windows, sync_base.timeline_windows);
        // Verify event_sync(k) ALWAYS follows launch(k+1) and precedes prefetch(k+2).
        for k in 1..=8 {
            let launch_next = piped
                .trace
                .iter()
                .position(|s| s == &format!("launch({})", k + 1))
                .expect("launch(k+1)");
            let ev_k = piped
                .trace
                .iter()
                .position(|s| s == &format!("event_sync({k})"))
                .expect("event_sync(k)");
            assert!(
                launch_next < ev_k,
                "rung {k} must retire AFTER launch({})",
                k + 1
            );
            if k + 2 < rungs.len() {
                let pf_next2 = piped
                    .trace
                    .iter()
                    .position(|s| s == &format!("prefetch({})", k + 2))
                    .expect("prefetch(k+2)");
                assert!(
                    ev_k < pf_next2,
                    "rung {k} must retire BEFORE prefetch({}) to respect STAGING_FRAMES==2",
                    k + 2
                );
            }
        }
    }

    #[test]
    fn forty_one_rung_164k_ladder_drops_stream_syncs_from_41_to_2() {
        let mut rungs = vec![RungSpec::init()];
        for _ in 0..39 {
            rungs.push(RungSpec::prefill("prefill4096"));
        }
        rungs.push(RungSpec::sampling("prefill4096"));

        let mut piped = SimDevice::default();
        piped
            .run_ladder(&rungs, SimConfig::default())
            .expect("164k ladder");

        assert_eq!(piped.stream_syncs, 2);
        assert_eq!(piped.event_syncs, 39);
        assert_eq!(piped.bank_overwrite_violations, 0);
        assert_eq!(piped.engram_frame_collisions, 0);
        assert_eq!(piped.engram_max_in_flight, 2);
        assert_eq!(piped.retired_order, (0..41).collect::<Vec<_>>());
    }

    #[test]
    fn mid_ladder_snapshot_drains_synchronously_and_resumes_pipelining() {
        let rungs = vec![
            RungSpec::init(),
            RungSpec::prefill("prefill4096"),
            RungSpec::prefill("prefill4096"),
            RungSpec::snapshot(),
            RungSpec::prefill("prefill4096"),
            RungSpec::sampling("prefill1024"),
        ];
        let mut piped = SimDevice::default();
        piped
            .run_ladder(&rungs, SimConfig::default())
            .expect("snapshot ladder");

        // init (sync), p1 (piped -> p2), p2 (piped -> snapshot), snapshot (sync), p4 (piped -> sample), sample (sync)
        assert_eq!(piped.stream_syncs, 3);
        assert_eq!(piped.event_syncs, 3);
        assert_eq!(piped.bank_overwrite_violations, 0);
        assert_eq!(piped.engram_frame_collisions, 0);
        assert!(piped.engram_max_in_flight <= 2);
        assert_eq!(piped.retired_order, vec![0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn every_eligibility_gate_disables_pipelining_cleanly() {
        let base = PrefillPipelineEligibility {
            deterministic: false,
            has_session: true,
            whole_ladder: true,
            state_write_enabled: false,
            has_next_rung: true,
            is_sampling: false,
            is_state_transfer: false,
            has_events: true,
            alt_upload_unsynced: false,
            next_engram_unarmed: false,
            shutdown_requested: false,
            next_blocks_overlap: false,
        };
        assert!(can_pipeline_prefill_rung(&base));

        let cases = [
            PrefillPipelineEligibility {
                deterministic: true,
                ..base
            },
            PrefillPipelineEligibility {
                has_session: false,
                ..base
            },
            PrefillPipelineEligibility {
                whole_ladder: false,
                ..base
            },
            PrefillPipelineEligibility {
                state_write_enabled: true,
                ..base
            },
            PrefillPipelineEligibility {
                has_next_rung: false,
                ..base
            },
            PrefillPipelineEligibility {
                is_sampling: true,
                ..base
            },
            PrefillPipelineEligibility {
                is_state_transfer: true,
                ..base
            },
            PrefillPipelineEligibility {
                has_events: false,
                ..base
            },
            PrefillPipelineEligibility {
                alt_upload_unsynced: true,
                ..base
            },
            PrefillPipelineEligibility {
                next_engram_unarmed: true,
                ..base
            },
            PrefillPipelineEligibility {
                shutdown_requested: true,
                ..base
            },
            PrefillPipelineEligibility {
                next_blocks_overlap: true,
                ..base
            },
        ];
        for (idx, case) in cases.iter().enumerate() {
            assert!(
                !can_pipeline_prefill_rung(case),
                "gate #{idx} failed to disable pipelining"
            );
        }
    }

    #[test]
    fn unarmed_engram_successor_falls_back_to_sync_before_mailbox_launch() {
        let mut p2 = RungSpec::prefill("prefill4096");
        p2.prefetch_succeeds = false;
        let rungs = vec![
            RungSpec::init(),
            RungSpec::prefill("prefill4096"),
            p2,
            RungSpec::prefill("prefill4096"),
            RungSpec::sampling("prefill1024"),
        ];
        let mut piped = SimDevice::default();
        piped
            .run_ladder(&rungs, SimConfig::default())
            .expect("fallback ladder");

        // Rung 1 sees rung 2 unarmed -> rung 1 drains synchronously (extra sync).
        // Rung 2 launches via mailbox, prefetches rung 3 -> rung 2 pipelines into rung 3.
        assert_eq!(piped.stream_syncs, 3);
        assert_eq!(piped.event_syncs, 2);
        assert_eq!(piped.engram_frame_collisions, 0);
        assert_eq!(piped.retired_order, vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn pre_launch_error_on_next_rung_drains_both_banks_and_aborts_prearmed() {
        let mut p2 = RungSpec::prefill("prefill4096");
        p2.fail_stage = true;
        let rungs = vec![
            RungSpec::init(),
            RungSpec::prefill("prefill4096"),
            p2,
            RungSpec::sampling("prefill1024"),
        ];
        let mut piped = SimDevice::default();
        let err = piped.run_ladder(&rungs, SimConfig::default()).unwrap_err();
        assert!(err.contains("stage failure at rung 2"));
        assert_eq!(piped.bank_unsynced, [false, false], "drained both banks");
        assert!(
            piped.engram_tickets.is_empty(),
            "popped rung 1 and aborted prearmed rung 2"
        );
        assert_eq!(piped.engram_aborts, 1);
    }

    #[test]
    fn pre_launch_error_with_failed_recovery_drain_leaves_both_banks_unsynced_563() {
        let mut p2 = RungSpec::prefill("prefill4096");
        p2.fail_launch = true;
        p2.fail_stream_sync = true;
        let rungs = vec![
            RungSpec::init(),
            RungSpec::prefill("prefill4096"),
            p2,
            RungSpec::sampling("prefill1024"),
        ];
        let mut piped = SimDevice::default();
        let err = piped.run_ladder(&rungs, SimConfig::default()).unwrap_err();
        assert!(err.contains("launch failure at rung 2"));
        assert_eq!(
            piped.bank_unsynced,
            [true, true],
            "#563: failed drain must keep both banks marked unsynced so Drop leaks pinned arenas"
        );
        assert!(piped.engram_tickets.is_empty());
    }

    #[test]
    fn wait_event_error_after_launching_next_rung_drains_next_and_keeps_prev_bank_unsynced() {
        let mut p1 = RungSpec::prefill("prefill4096");
        p1.fail_wait_event = true;
        let rungs = vec![
            RungSpec::init(),
            p1,
            RungSpec::prefill("prefill4096"),
            RungSpec::sampling("prefill1024"),
        ];
        let mut piped = SimDevice::default();
        let err = piped.run_ladder(&rungs, SimConfig::default()).unwrap_err();
        assert!(err.contains("event wait failure at rung 1"));
        assert!(
            piped.bank_unsynced[piped.alt_bank()],
            "#563: unproven prev bank stays unsynced"
        );
        assert!(
            !piped.bank_unsynced[piped.active_bank],
            "active bank drained cleanly after settling launched rung 2"
        );
        assert!(
            piped.engram_tickets.is_empty(),
            "both rung 1 and launched rung 2 tickets popped in FIFO order"
        );
    }

    #[test]
    fn engram_finish_error_on_prev_drains_launched_next_rung_cleanly() {
        let mut p1 = RungSpec::prefill("prefill4096");
        p1.fail_engram_finish = true;
        let rungs = vec![
            RungSpec::init(),
            p1,
            RungSpec::prefill("prefill4096"),
            RungSpec::sampling("prefill1024"),
        ];
        let mut piped = SimDevice::default();
        let err = piped.run_ladder(&rungs, SimConfig::default()).unwrap_err();
        assert!(err.contains("engram finish failure at rung 1"));
        assert_eq!(piped.bank_unsynced, [false, false]);
        assert!(piped.engram_tickets.is_empty());
    }

    #[test]
    fn next_prepare_error_after_prev_retires_drains_current_rung() {
        let mut p2 = RungSpec::prefill("prefill4096");
        p2.fail_next_prepare = true;
        let rungs = vec![
            RungSpec::init(),
            RungSpec::prefill("prefill4096"),
            p2,
            RungSpec::sampling("prefill1024"),
        ];
        let mut piped = SimDevice::default();
        let err = piped.run_ladder(&rungs, SimConfig::default()).unwrap_err();
        assert!(err.contains("next-rung prepare failure after rung 2"));
        assert_eq!(piped.retired_order, vec![0, 1]);
        assert_eq!(piped.bank_unsynced, [false, false]);
        assert!(piped.engram_tickets.is_empty());
    }

    #[test]
    fn missing_events_on_current_rung_does_not_clobber_prev_retired_timeline_end() {
        let mut p2 = RungSpec::prefill("prefill4096");
        p2.has_events = false;
        let rungs = vec![
            RungSpec::init(),
            RungSpec::prefill("prefill4096"),
            p2,
            RungSpec::sampling("prefill1024"),
        ];
        let mut piped = SimDevice::default();
        piped
            .run_ladder(&rungs, SimConfig::default())
            .expect("missing events ladder");
        // Rung 1 must still observe rung 0's end event (100) before rung 2 clears retired_timeline_end!
        assert_eq!(piped.timeline_windows[0], (0, None));
        assert_eq!(piped.timeline_windows[1], (1, Some(100)));
        // Rung 3 observes None because rung 2 had no events.
        assert_eq!(piped.timeline_windows[2], (3, None));
    }

    #[test]
    fn state_transfer_graph_detection_is_fail_closed() {
        use crate::contract_stage::kind;
        let graph = |name: &str, k: u64| ember_core::GraphContract {
            name: name.to_string(),
            kind: k,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            pending_token: None,
            inputs: Vec::new(),
        };
        let contracts = vec![
            graph("init", kind::INIT),
            graph("restore", kind::RESTORE),
            graph("snapshot", kind::SNAPSHOT),
            graph("prefill4096", kind::PREFILL),
        ];
        assert!(is_state_transfer_graph(&contracts, "init"));
        assert!(is_state_transfer_graph(&contracts, "restore"));
        assert!(is_state_transfer_graph(&contracts, "snapshot"));
        assert!(!is_state_transfer_graph(&contracts, "prefill4096"));
        assert!(is_state_transfer_graph(&contracts, "unknown_graph"));
    }

    #[test]
    fn plan_slice_turn_pipelines_only_matched_interior_turns_and_defers_terminal_engram() {
        assert_eq!(
            SliceTurnPlan::serial(false),
            SliceTurnPlan {
                allow_pipeline: false,
                arm_staged_engram: false,
            }
        );
        assert_eq!(
            SliceTurnPlan::serial(true),
            SliceTurnPlan {
                allow_pipeline: false,
                arm_staged_engram: true,
            }
        );
        assert_eq!(
            SliceTurnPlan::whole_ladder(true),
            SliceTurnPlan {
                allow_pipeline: true,
                arm_staged_engram: true,
            }
        );
        // Single-turn slice never pipelines and keeps Deferred Engram.
        assert_eq!(plan_slice_turn(0, 1, true), SliceTurnPlan::serial(false));
        // 4-turn matched slice: turns 0..3 pipeline + arm Staged; turn 3 drains + arms Deferred.
        for t in 0..3 {
            assert_eq!(
                plan_slice_turn(t, 4, true),
                SliceTurnPlan {
                    allow_pipeline: true,
                    arm_staged_engram: true,
                }
            );
        }
        assert_eq!(plan_slice_turn(3, 4, true), SliceTurnPlan::serial(false));
        // Mismatched successor window forces synchronous drain before next turn.
        assert_eq!(plan_slice_turn(1, 4, false), SliceTurnPlan::serial(false));
    }

    #[test]
    fn boundary_slice_then_drained_tail_pipelines_without_engram_or_bank_collision() {
        // 8-rung ladder split across:
        // - Boundary 1 (non-drained 4-turn slice): [0:init, 1:p2048, 2:p2048, 3:p2048]
        // - Intervening decode round (requires 0 active Engram frames & both banks synced)
        // - Boundary 2 (drained tail after peers finish): [4:p2048, 5:p2048, 6:p2048, 7:sampling]
        let slice_rungs = [
            RungSpec::init(),
            RungSpec::prefill("prefill2048"),
            RungSpec::prefill("prefill2048"),
            RungSpec::prefill("prefill2048"),
        ];
        let drained_rungs = [
            RungSpec::prefill("prefill2048"),
            RungSpec::prefill("prefill2048"),
            RungSpec::prefill("prefill2048"),
            RungSpec::sampling("prefill2048"),
        ];

        // 1) Boundary 1 slice: interior turns 0..3 use allow_pipeline=true; terminal turn 3
        //    drains synchronously and leaves zero active Engram frames for decode.
        let mut dev = SimDevice::default();
        let mut pending: Option<PendingSim> = None;
        for (k, rung) in slice_rungs.iter().enumerate() {
            let mode = plan_slice_turn(k, slice_rungs.len(), true);
            assert!(!dev.bank_unsynced[dev.active_bank]);
            dev.bank_unsynced[dev.active_bank] = true;
            let armed_k = if rung.consumes_engram {
                if let Some((pk, _)) = dev.prearmed.take() {
                    assert_eq!(pk, k);
                } else {
                    let _ = dev.arm_engram(k);
                }
                true
            } else {
                false
            };
            if let Some(prev) = pending.take() {
                dev.wait_event(prev.k, false).unwrap();
                dev.bank_unsynced[dev.alt_bank()] = false;
                if prev.armed_engram {
                    dev.finish_engram(prev.k, false).unwrap();
                }
                dev.retired_order.push(prev.k);
            }
            if mode.arm_staged_engram
                && armed_k
                && slice_rungs.get(k + 1).is_some_and(|n| n.consumes_engram)
            {
                let f = dev.arm_engram(k + 1);
                dev.prearmed = Some((k + 1, f));
            }
            let eligibility = PrefillPipelineEligibility {
                deterministic: false,
                has_session: true,
                whole_ladder: mode.allow_pipeline,
                state_write_enabled: false,
                has_next_rung: k + 1 < slice_rungs.len(),
                is_sampling: rung.is_sampling,
                is_state_transfer: rung.is_state_transfer,
                has_events: rung.has_events,
                alt_upload_unsynced: dev.bank_unsynced[dev.alt_bank()],
                next_engram_unarmed: mode.allow_pipeline && dev.prearmed.is_none(),
                shutdown_requested: false,
                next_blocks_overlap: false,
            };
            if can_pipeline_prefill_rung(&eligibility) {
                dev.swap_banks();
                pending = Some(PendingSim {
                    k,
                    event_id: k + 100,
                    armed_engram: armed_k,
                    fail_wait_event: false,
                    fail_engram_finish: false,
                });
            } else {
                dev.sync_stream(false).unwrap();
                dev.bank_unsynced[dev.active_bank] = false;
                if armed_k {
                    dev.finish_engram(k, false).unwrap();
                }
                dev.retired_order.push(k);
            }
        }
        assert!(
            pending.is_none(),
            "terminal slice turn must drain synchronously"
        );
        assert_eq!(
            dev.bank_unsynced,
            [false, false],
            "both upload banks idle for decode"
        );
        assert!(
            dev.engram_tickets.is_empty(),
            "zero active Engram frames during decode"
        );
        assert!(
            dev.prearmed.is_none(),
            "next boundary rung stays Deferred, not Staged"
        );
        assert_eq!(
            dev.stream_syncs, 2,
            "only init + terminal slice rung sync the stream"
        );
        assert_eq!(
            dev.event_syncs, 2,
            "rungs 1 and 2 pipelined via event syncs"
        );
        assert_eq!(dev.retired_order, vec![0, 1, 2, 3]);

        // 2) Active decoders finish -> Boundary 2 enters drained tail with whole_ladder restored.
        dev.retired_order.clear();
        dev.run_ladder(&drained_rungs, SimConfig::default())
            .expect("drained tail pipelines cleanly");
        assert_eq!(dev.bank_overwrite_violations, 0);
        assert_eq!(dev.engram_frame_collisions, 0);
        assert!(dev.engram_max_in_flight <= 2);
        assert_eq!(
            dev.stream_syncs, 3,
            "only sampling final rung adds 1 stream sync (3 total vs 8 serial)"
        );
        assert_eq!(
            dev.event_syncs, 5,
            "5 interior prefill chunks pipelined across both boundaries"
        );
        assert_eq!(dev.retired_order, vec![0, 1, 2, 3]);
    }

    #[test]
    fn prelaunch_deferred_engram_matrix_covers_peer_copy_staged_init_and_refusal() {
        let base = PrelaunchEngramDecisionInput {
            peer_exec: true,
            no_pending_rung: true,
            arm_staged_engram: false,
            accept_admission: true,
            current_consumes_engram: true,
            current_has_prearmed: true,
            state_prearmed_empty: true,
            has_next_engram_rung: true,
        };

        // 1. Wide DP-EP (`peer_exec=true, arm_staged=false`) prearmed chunk arms before LaunchGate.
        assert!(should_prelaunch_deferred_engram(&base));

        // 2. Whole-ladder TP4 peer-copy (`peer_exec=true, arm_staged=true`) prearmed chunk
        //    also arms Deferred before LaunchGate's synchronous `#1236 drain_graph()`.
        assert!(should_prelaunch_deferred_engram(
            &PrelaunchEngramDecisionInput {
                arm_staged_engram: true,
                ..base
            }
        ));
        assert!(!post_launch_arm_staged_engram(true, true));

        // 3. Single-GPU / NVLink non-peer-copy whole-ladder (`peer_exec=false, arm_staged=true`)
        //    preserves depth-2 `Staged` pipelining untouched.
        assert!(!should_prelaunch_deferred_engram(
            &PrelaunchEngramDecisionInput {
                peer_exec: false,
                arm_staged_engram: true,
                ..base
            }
        ));
        assert!(post_launch_arm_staged_engram(true, false));

        // 4. Chunk-stepped non-peer-copy (`peer_exec=false, arm_staged=false`) gets early Deferred.
        assert!(should_prelaunch_deferred_engram(
            &PrelaunchEngramDecisionInput {
                peer_exec: false,
                arm_staged_engram: false,
                ..base
            }
        ));
        assert!(!post_launch_arm_staged_engram(false, false));

        // 5. Cold mailbox consuming rung (`current_has_prearmed=false`) stays post-launch
        //    so it never contends for DRAM bandwidth with rung `k`'s mailbox gather.
        assert!(!should_prelaunch_deferred_engram(
            &PrelaunchEngramDecisionInput {
                current_has_prearmed: false,
                ..base
            }
        ));

        // 6. Non-consuming `init*`/`restore*`/`snapshot*` (`current_consumes_engram=false`)
        //    rescues chunk 0 / post-snapshot chunk when `state.prearmed` is empty
        //    (e.g. `C > 8` admission pool overflow), without touching an existing arm.
        let non_consuming = PrelaunchEngramDecisionInput {
            peer_exec: false,
            arm_staged_engram: false,
            current_consumes_engram: false,
            current_has_prearmed: false,
            state_prearmed_empty: true,
            ..base
        };
        assert!(should_prelaunch_deferred_engram(&non_consuming));
        assert!(!should_prelaunch_deferred_engram(
            &PrelaunchEngramDecisionInput {
                state_prearmed_empty: false,
                ..non_consuming
            }
        ));
        // Non-peer-copy whole-ladder `init` stays unchanged (`arm_staged=true, peer_exec=false`).
        assert!(!should_prelaunch_deferred_engram(
            &PrelaunchEngramDecisionInput {
                arm_staged_engram: true,
                ..non_consuming
            }
        ));

        // 7. Fail-closed guards: in-flight pending rung, refused restore, or final rung.
        assert!(!should_prelaunch_deferred_engram(
            &PrelaunchEngramDecisionInput {
                no_pending_rung: false,
                ..base
            }
        ));
        assert!(!should_prelaunch_deferred_engram(
            &PrelaunchEngramDecisionInput {
                accept_admission: false,
                ..base
            }
        ));
        assert!(!should_prelaunch_deferred_engram(
            &PrelaunchEngramDecisionInput {
                has_next_engram_rung: false,
                ..base
            }
        ));
    }

    #[test]
    fn next_deferred_engram_rung_scans_past_intermediate_snapshot_and_skips_trailing_snapshot() {
        use crate::contract_stage::Report;

        let consumes = |g: &str| g == "prefill4096" || g == "terminal_prefill2048";

        let rep = |graph: &str, sequence: i64, start: usize, end: usize| Report {
            graph: graph.to_string(),
            bytes: 0,
            skipped: Vec::new(),
            sample: graph.starts_with("terminal"),
            pending_input: false,
            prompt_start: start,
            prompt_end: end,
            frame: 0,
            sequence,
            boundary: None,
        };
        let reports = vec![
            rep("init1", 1, 0, 0),
            rep("prefill4096", 2, 0, 4096),
            rep("snapshot1", 3, 0, 0),
            rep("prefill4096", 4, 4096, 8192),
            rep("terminal_prefill2048", 5, 8192, 10240),
            rep("snapshot1", 6, 0, 0),
        ];

        // From `init1` (0): next consuming rung is chunk 0 (`prefill4096`, seq 2, 0..4096).
        assert_eq!(
            next_deferred_engram_rung_with(&reports, 0, consumes),
            Some(NextEngramRung {
                graph: "prefill4096".to_string(),
                sequence: 2,
                start: 0,
                end: 4096,
            })
        );
        // From chunk 0 (1): scans past intermediate `snapshot1` (2) to chunk 1 (3)!
        assert_eq!(
            next_deferred_engram_rung_with(&reports, 1, consumes),
            Some(NextEngramRung {
                graph: "prefill4096".to_string(),
                sequence: 4,
                start: 4096,
                end: 8192,
            })
        );
        // From intermediate `snapshot1` (2): targets chunk 1 (3).
        assert_eq!(
            next_deferred_engram_rung_with(&reports, 2, consumes),
            Some(NextEngramRung {
                graph: "prefill4096".to_string(),
                sequence: 4,
                start: 4096,
                end: 8192,
            })
        );
        // From chunk 1 (3): targets terminal chunk (4).
        assert_eq!(
            next_deferred_engram_rung_with(&reports, 3, consumes),
            Some(NextEngramRung {
                graph: "terminal_prefill2048".to_string(),
                sequence: 5,
                start: 8192,
                end: 10240,
            })
        );
        // From terminal chunk (4) followed only by trailing `snapshot1` (5): None.
        assert_eq!(next_deferred_engram_rung_with(&reports, 4, consumes), None);
        assert_eq!(next_deferred_engram_rung_with(&reports, 5, consumes), None);

        // Without `engram_delivery` (or non-full session), `Serving::next_deferred_engram_rung`
        // always returns None.
        let mut serving = crate::serve::tests::replay_serving(false, &[], false);
        assert_eq!(serving.next_deferred_engram_rung(&reports, 0), None);
        serving.engram_delivery = Some(crate::engram_delivery::MailboxDelivery::empty_for_test());
        assert_eq!(serving.next_deferred_engram_rung(&reports, 0), None);
    }

    #[test]
    fn peer_copy_ladder_overlaps_all_chunks_and_intermediate_snapshot_and_retries_pool_full() {
        // Simulate a 6-rung ladder `[init1, prefill4096, snapshot1, prefill4096,
        // terminal_prefill2048, snapshot1]` on a `#1236` peer-copy DP-EP world where
        // admission overflowed `PREFETCH_POOL_SLOTS` (`state_prearmed = None` at rung 0).
        // Verify:
        // 1) `init1` rescues chunk 0 BEFORE launch (zero mailbox fallback on chunk 0!).
        // 2) Chunk 0 overlaps chunk 1 ACROSS intermediate `snapshot1` BEFORE `LaunchGate` drain.
        // 3) Intermediate `snapshot1` preserves chunk 1's existing arm untouched.
        // 4) When `PREFETCH_POOL_SLOTS` is full pre-launch on chunk 1, pre-launch returns
        //    `false`, `complete_prefetch` frees chunk 1's slot, and post-launch retry arms
        //    the terminal chunk cleanly!
        #[derive(Clone, Copy)]
        struct Rung {
            consumes: bool,
            pool_full_before_complete: bool,
        }
        let ladder = [
            Rung {
                consumes: false,
                pool_full_before_complete: false,
            }, // 0: init1
            Rung {
                consumes: true,
                pool_full_before_complete: false,
            }, // 1: prefill4096 (0..4096)
            Rung {
                consumes: false,
                pool_full_before_complete: false,
            }, // 2: snapshot1
            Rung {
                consumes: true,
                pool_full_before_complete: true,
            }, // 3: prefill4096 (4096..8192) — pool full before complete_prefetch!
            Rung {
                consumes: true,
                pool_full_before_complete: false,
            }, // 4: terminal_prefill2048
            Rung {
                consumes: false,
                pool_full_before_complete: false,
            }, // 5: trailing snapshot1
        ];
        let next_consuming = |k: usize| -> Option<usize> {
            ((k + 1)..ladder.len()).find(|&idx| ladder[idx].consumes)
        };

        let mut state_prearmed: Option<usize> = None; // admission pool-overflowed
        let mut prelaunched_events: Vec<(usize, usize)> = Vec::new();
        let mut postlaunch_retries: Vec<(usize, usize)> = Vec::new();
        let mut mailbox_fallbacks: Vec<usize> = Vec::new();

        for (k, rung) in ladder.iter().enumerate() {
            let next_engram = next_consuming(k);
            let prearmed = if rung.consumes {
                state_prearmed.take().filter(|&target| target == k)
            } else {
                None
            };
            let input = PrelaunchEngramDecisionInput {
                peer_exec: rung.consumes,
                no_pending_rung: true,
                arm_staged_engram: false,
                accept_admission: true,
                current_consumes_engram: rung.consumes,
                current_has_prearmed: prearmed.is_some(),
                state_prearmed_empty: state_prearmed.is_none(),
                has_next_engram_rung: next_engram.is_some(),
            };
            let prelaunched = if should_prelaunch_deferred_engram(&input) {
                if !rung.pool_full_before_complete {
                    let target = next_engram.unwrap();
                    state_prearmed = Some(target);
                    prelaunched_events.push((k, target));
                    true
                } else {
                    // Pool momentarily full before `complete_prefetch` frees slot `k`.
                    false
                }
            } else {
                false
            };

            // Launch rung `k`: `complete_prefetch` frees slot `k` (if prearmed).
            if rung.consumes && prearmed.is_none() {
                mailbox_fallbacks.push(k);
            }
            let current_armed = rung.consumes;

            // Post-launch fallback retries when `prelaunched == false` (pool-full case).
            if !prelaunched && current_armed {
                if let Some(target) = next_engram {
                    state_prearmed = Some(target);
                    postlaunch_retries.push((k, target));
                }
            }
        }

        assert!(
            mailbox_fallbacks.is_empty(),
            "zero synchronous mailbox fallbacks across entire ladder: {mailbox_fallbacks:?}"
        );
        assert_eq!(
            prelaunched_events,
            vec![(0, 1), (1, 3)],
            "init1 rescues chunk 0 and chunk 0 overlaps chunk 1 across snapshot1"
        );
        assert_eq!(
            postlaunch_retries,
            vec![(3, 4)],
            "pool-full pre-launch cleanly retries post-launch after complete_prefetch frees slot"
        );
        assert!(
            state_prearmed.is_none(),
            "trailing snapshot leaves zero leaked prearm slots"
        );
    }
}
