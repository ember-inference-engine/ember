//! Pending-token seed address resolution, device staging, and `WidenImmediate`
//! flush helpers for dual-mode (`CommitWideToNarrow` / `WidenImmediate`).
//!
//! Phase-2c `restore*` executes `_admission_finish`, which resets device
//! `request_pending_token[slot] = -1`. Seeding device memory inside the
//! Phase-2c pipelined burst (and again as defense-in-depth inside
//! `WidenImmediate` while `epoch.narrow_slots_by_lane` is still intact) keeps
//! restored live slots from ever entering a post-widen Wide decode step at
//! `-1` (`RoundFault::Device { code: 32 }`).

use anyhow::{Context, Result};

use super::{DualModeEpochState, DualModeLoopControl};
use crate::serve::lanes::Live;
use crate::serve::Serving;

/// Derive the byte span (`slots * 8`) of `request_pending_token` from its
/// declared shape (`shape[0] * 8`), matching `session.rs`
/// `StagingIndex::pending_page`.
#[cfg(test)]
pub(super) fn pending_page_bytes_from_shape(shape: &[u64]) -> Option<usize> {
    let slots = usize::try_from(shape.first().copied().unwrap_or(0)).ok()?;
    slots.checked_mul(8).filter(|&bytes| bytes > 0)
}

/// Resolve the device VA for `request_pending_token[slot]` against a
/// shape-bounded `(base_va, byte_len)` span, failing closed whenever the
/// scheduler-backed buffer is absent, `slot` is negative, the 8-byte word
/// exceeds `byte_len`, or `base_va + off` overflows.
pub(super) fn resolve_pending_seed_va(
    pending_page: Option<(u64, usize)>,
    slot: i64,
    rank: usize,
) -> Result<u64> {
    let (base_va, bytes) = pending_page.ok_or_else(|| {
        anyhow::anyhow!(
            "rank {rank} cannot write request_pending_token seed for slot {slot}: \
             package exposes no scheduler-backed request_pending_token buffer"
        )
    })?;
    let off = u64::try_from(slot)
        .ok()
        .and_then(|s| s.checked_mul(8))
        .filter(|&off| off.checked_add(8).is_some_and(|end| end <= bytes as u64))
        .ok_or_else(|| {
            anyhow::anyhow!(
                "rank {rank} pending_token slot {slot} out of range for \
                 request_pending_token ({} slots / {bytes} bytes)",
                bytes / 8
            )
        })?;
    base_va.checked_add(off).ok_or_else(|| {
        anyhow::anyhow!(
            "rank {rank} pending_token slot {slot} address overflow at base {base_va:#x}"
        )
    })
}

/// Resolve and encode every `(slot, tok)` pending-token seed against the live
/// session's scheduler-backed `request_pending_token` span.
///
/// Fails closed if `session.staging.pending_page` is `None` or any `slot` is
/// out of range.
pub(super) fn stage_pending_token_seeds(
    session: &crate::Session,
    rank: usize,
    seeds: &[(i64, u32)],
) -> Result<Vec<(u64, [u8; 8])>> {
    let mut staged = Vec::with_capacity(seeds.len());
    for &(slot, tok) in seeds {
        let va = resolve_pending_seed_va(session.staging.pending_page, slot, rank)?;
        debug_assert_eq!(
            crate::session::pending_word_address(session, slot),
            Some(va)
        );
        staged.push((va, i64::from(tok).to_le_bytes()));
    }
    Ok(staged)
}

impl Serving {
    /// Write `request_pending_token[slot] = tok` directly on `self.stream` for
    /// every `(slot, tok)` pair and synchronize `self.stream` before returning.
    ///
    /// Used on the `WidenImmediate` defense-in-depth flush and as the fallback
    /// path when Phase-2c restores cannot run inside the pipelined burst.
    /// Fails closed whenever a live session has no scheduler-backed
    /// `request_pending_token` buffer or any slot is out of range.
    pub(super) fn write_pending_token_seeds(
        &mut self,
        #[allow(unused_variables)] epoch: &mut DualModeEpochState,
        seeds: &[(i64, u32)],
    ) -> Result<usize> {
        if seeds.is_empty() {
            return Ok(0);
        }
        if let Some(session) = self.s.session.as_ref() {
            let staged = stage_pending_token_seeds(session, self.rank, seeds)?;
            let mut enqueued = false;
            let mut enqueue_err: Option<anyhow::Error> = None;
            for (va, bytes) in &staged {
                if let Err(err) = session.cuda.copy_htod_async(self.stream, *va, bytes) {
                    enqueue_err = Some(err.context(format!(
                        "rank {} write request_pending_token seed at {va:#x}",
                        self.rank
                    )));
                    break;
                }
                enqueued = true;
            }
            if enqueued {
                // Keep `staged` alive across `stream_sync` even if a later
                // `copy_htod_async` errored, because earlier async copies still
                // read from `staged`.
                let sync_res = session.cuda.stream_sync(self.stream);
                if let Some(err) = enqueue_err {
                    return Err(err);
                }
                sync_res.with_context(|| {
                    format!(
                        "rank {} sync stream after request_pending_token seed writes",
                        self.rank
                    )
                })?;
            } else if let Some(err) = enqueue_err {
                return Err(err);
            }
            #[cfg(test)]
            epoch.flushed_pending_seeds.extend_from_slice(seeds);
            return Ok(staged.len());
        }
        #[cfg(test)]
        {
            if let Some(plan) = self.plan_override.as_ref() {
                if let Some(buf) = plan
                    .buffers
                    .iter()
                    .find(|b| b.name == "request_pending_token")
                {
                    let page = pending_page_bytes_from_shape(&buf.shape)
                        .map(|bytes| (buf.offset.unwrap_or(0), bytes));
                    for &(slot, _) in seeds {
                        resolve_pending_seed_va(page, slot, self.rank)?;
                    }
                }
            }
            epoch.flushed_pending_seeds.extend_from_slice(seeds);
        }
        Ok(0)
    }

    /// Defense-in-depth flush executed inside `WidenImmediate` BEFORE clearing
    /// `epoch.narrow_slots_by_lane` and `epoch.pending_seed_by_lane`: resolves
    /// each live owned lane's narrow slot from `epoch.narrow_slots_by_lane`
    /// (failing closed if missing or divergent from `lane.slot`) and writes
    /// `request_pending_token[narrow_slot]` for any seed never consumed by a
    /// Narrow decode round.
    pub(super) fn flush_unconsumed_pending_seeds_for_widen(
        &mut self,
        epoch: &mut DualModeEpochState,
        lives: &[Live],
    ) -> Result<usize> {
        if epoch.pending_seed_by_lane.is_empty() {
            return Ok(0);
        }
        let mut seeds: Vec<(i64, u32)> = Vec::with_capacity(epoch.pending_seed_by_lane.len());
        for lane in lives {
            if lane.done {
                continue;
            }
            let lid = crate::dual_mode::live::dual_mode_lane_id(self.rank, lane.lane_uid);
            if let Some(&tok) = epoch.pending_seed_by_lane.get(&lid) {
                let narrow_slot =
                    epoch
                        .narrow_slots_by_lane
                        .get(&lid)
                        .copied()
                        .ok_or_else(|| {
                            anyhow::anyhow!(
                                "rank {} lane {lid:#x} has unconsumed pending_token seed {tok} \
                             without a narrow_slots_by_lane entry at WidenImmediate",
                                self.rank
                            )
                        })?;
                let narrow_slot_i64 = i64::try_from(narrow_slot).with_context(|| {
                    format!(
                        "rank {} lane {lid:#x} narrow_slot {narrow_slot} overflows i64",
                        self.rank
                    )
                })?;
                anyhow::ensure!(
                    lane.slot == narrow_slot_i64,
                    "rank {} lane {lid:#x} slot mismatch at WidenImmediate: \
                     lane.slot={} != narrow_slots_by_lane={narrow_slot_i64}",
                    self.rank,
                    lane.slot
                );
                seeds.push((narrow_slot_i64, tok));
            }
        }
        self.write_pending_token_seeds(epoch, &seeds)
    }

    /// Execute `DualModeStepDecision::WidenImmediate`: zero-copy `Narrow -> Wide`
    /// transition (`0 B, 0 ms`).
    ///
    /// Harvests completed whole KV blocks from sibling `LiveMirror`s into
    /// `self.peer_block_cache`, flushes any unconsumed Phase-2c pending token
    /// seeds while `epoch.narrow_slots_by_lane` is still populated, clears
    /// narrow epoch tables, and drains deferred local `init*`/`restore*` rungs.
    pub(super) fn apply_widen_immediate(
        &mut self,
        epoch: &mut DualModeEpochState,
        lives: &mut [Live],
    ) -> Result<DualModeLoopControl> {
        self.wave_resident.invalidate();
        self.clear_all_mirrors(epoch, true);
        epoch.sharded_kv_lanes.clear();
        self.flush_unconsumed_pending_seeds_for_widen(epoch, lives)?;
        epoch.narrow_slots_by_lane.clear();
        epoch.enrolled_lanes.clear();
        epoch.mirrored_lanes.clear();
        epoch.pending_seed_by_lane.clear();
        epoch.narrow_mask_cache.clear();
        epoch.seen_retired_seq = epoch.dual_mode.retired_mirror_seq();
        epoch.deferred_retired_lanes.clear();
        self.advance_dp_ep_local_rungs(lives)?;
        self.sync_submission_past_live_lanes(lives);
        Ok(DualModeLoopControl::RunWideStep)
    }
}
