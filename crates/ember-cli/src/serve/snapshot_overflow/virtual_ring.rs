//! Host-backed virtual snapshot ring & launch-time transfer staging (Refs #2479).
//!
//! On wide ABI-6 boots backed by pinned host-DRAM overflow rows (`host_rows > 0`),
//! the physical GPU snapshot ring shrinks to 33 rows (32 hot + 1 carved transfer
//! row). Concurrency <= 32 (including 100% of C1–C16 chained Narrow TP4 traffic
//! even under worst-case single-rank skew) still allocates physical hot GPU rows
//! first. When all 32 physical hot rows are occupied or reserved under
//! C128..C2048 wide concurrency, excess admissions seamlessly reserve virtual
//! host-backed overflow rows instead of answering `503 snapshot_capacity`.
//!
//! Because signed `restore*` and `snapshot*` CUDA graphs require physical
//! `state_pool` row indices, any virtual `prefix_slot` or `snapshot_slot` is
//! staged against the carved physical transfer row `T` at staging time, and the
//! serving loop enqueues stream-ordered `overflow_copy` on `self.stream` at
//! launch time:
//! - `HtoD` (`Pool(T) <- Overflow(virtual_src)`) strictly before `restore*`;
//! - `DtoH` (`Overflow(virtual_dst) <- Pool(T)`) strictly after `snapshot*`.
//!
//! Because every `HtoD`, graph launch, and `DtoH` shares one FIFO CUDA stream
//! (`self.stream`), multi-lane `run_one_local_state_burst` sweeps stay strictly
//! race-free with a single `cuStreamSynchronize` and zero `FrameWrite` patching.

use super::*;

/// Deferred launch-time overflow transfer plan for one staged prefill ladder.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct VirtualTransferPlan {
    /// `(virtual_src, transfer_row)` for the ladder's `RESTORE` rung when
    /// staged via the carved physical transfer row (instead of a per-lane
    /// physical destination row materialized at staging time).
    pub(crate) restore: Option<(i64, i64)>,
    /// Up to two `(boundary, virtual_dst, transfer_row)` entries for `SNAPSHOT`
    /// rungs. Single-checkpoint ladders set `boundary = 0` at index 0 (matching
    /// any snapshot rung); dual-checkpoint ladders store exact boundaries at
    /// indices 0 and 1.
    pub(crate) snapshots: [Option<(usize, i64, i64)>; 2],
}

impl VirtualTransferPlan {
    /// Resolve `(virtual_dst, transfer_row)` for a `SNAPSHOT` rung targeting
    /// `boundary`, if that snapshot writes a virtual overflow destination.
    #[must_use]
    pub(crate) fn snapshot_for(&self, boundary: Option<usize>) -> Option<(i64, i64)> {
        if let Some(target_boundary) = boundary {
            for entry in self.snapshots.into_iter().flatten() {
                if entry.0 != 0 && entry.0 == target_boundary {
                    return Some((entry.1, entry.2));
                }
            }
        }
        for entry in self.snapshots.into_iter().flatten() {
            if entry.0 == 0 {
                return Some((entry.1, entry.2));
            }
        }
        None
    }

    #[inline]
    #[must_use]
    pub(crate) const fn is_empty(&self) -> bool {
        self.restore.is_none() && self.snapshots[0].is_none() && self.snapshots[1].is_none()
    }

    /// Resolve `(virtual_restore, virtual_snapshot)` for one rung with O(1)
    /// fast-path skip when this ladder carries no virtual transfers.
    #[must_use]
    pub(crate) fn resolve_for_graph(
        &self,
        graphs: &[ember_core::GraphContract],
        graph_name: &str,
        boundary: Option<usize>,
    ) -> (Option<(i64, i64)>, Option<(i64, i64)>) {
        if self.is_empty() {
            return (None, None);
        }
        let Some(kind) = graphs.iter().find(|g| g.name == graph_name).map(|g| g.kind) else {
            return (None, None);
        };
        match kind {
            crate::contract_stage::kind::RESTORE => (self.restore, None),
            crate::contract_stage::kind::SNAPSHOT => (None, self.snapshot_for(boundary)),
            _ => (None, None),
        }
    }
}

impl Serving {
    /// The carved physical transfer row (`slot_hi + 1`) when `SnapshotOverflow`
    /// is active with at least one transfer row.
    pub(crate) fn overflow_transfer_row(&self) -> Option<i64> {
        self.overflow
            .as_ref()
            .and_then(SnapshotOverflow::transfer_row)
    }

    /// Whether this boot may allocate virtual overflow rows directly as
    /// admission `snapshot_slot` destinations when the physical GPU hot ring
    /// is saturated.
    ///
    /// Strictly gated on ABI-6 (`snapshot_scratch_width().is_none()`) with an
    /// active overflow tier carrying a carved physical transfer row:
    /// - Enabled whenever pinned host overflow rows are live (`host_rows > 0`).
    /// - Also enabled as a fail-safe onto device overflow rows (`rows > 0`) if
    ///   the physical hot ring is narrower than `max_batch` (e.g. explicit
    ///   small `--snapshot-rows` or a deferred host-pin fallback), so a wide
    ///   boot with device overflow rows can spill via `DtoD` through the carved
    ///   transfer row rather than stranding on a shrunk ring.
    /// - Dense/ABI-4 boots (which hold per-lane scratch rows) and unshrunk
    ///   device-only boots (`host_rows == 0 && hot_rows >= max_batch`) fail
    ///   closed.
    pub(crate) fn overflow_virtual_destinations_enabled(&self) -> bool {
        if self.snapshot_scratch_width().is_some() {
            return false;
        }
        let Some(tier) = self.overflow.as_ref() else {
            return false;
        };
        if tier.transfer_row().is_none() {
            return false;
        }
        if tier.host_rows() > 0 {
            return true;
        }
        let hot_rows = usize::try_from(self.slot_hi.saturating_sub(self.slot_lo).saturating_add(1))
            .unwrap_or(0);
        tier.rows() > 0
            && self.max_batch >= crate::serve::kv_boot::AUTO_SNAPSHOT_CAP_MIN_BATCH
            && hot_rows < self.max_batch
    }

    /// Whether `slot` is a storable checkpoint row — either a physical hot GPU
    /// ring row or a virtual row of this boot's overflow tier.
    pub(crate) fn snapshot_row_storable(&self, slot: i64) -> bool {
        self.snapshot_row_in_ring(slot) || self.overflow_virtual(slot)
    }

    /// Escalate deferred post-Engram host-row pinning if virtual admissions are
    /// consuming the boot-seed host slice while the remaining host slabs have
    /// not landed yet.
    fn maybe_raise_virtual_host_pin_pressure(&self) {
        let Some(tier) = self.overflow.as_ref() else {
            return;
        };
        if tier.deferred.is_none() {
            return;
        }
        let hot_cap = self
            .slot_hi
            .checked_sub(self.slot_lo)
            .and_then(|span| span.checked_add(1))
            .and_then(|n| usize::try_from(n).ok())
            .unwrap_or(0);
        let live_ovf_cap = usize::try_from(tier.rows().max(0)).unwrap_or(0);
        let cap = hot_cap.saturating_add(live_ovf_cap);
        let used = self
            .cached
            .len()
            .saturating_add(self.reserved_snapshots.len());
        raise_host_pin_pressure(host_pin_pressure(HOST_PIN_PACED_LOCAL_LANES + 1, used, cap));
    }

    /// Allocate and reserve a virtual overflow row as an ABI-6 admission's
    /// `snapshot_slot` when every physical hot GPU ring row is currently
    /// reserved or pinned.
    ///
    /// Prefers free pinned host rows (`device_rows..rows`) so the small
    /// on-device overflow buffer stays available for fast reply leaves and
    /// demotions, falling back to free device overflow rows, then interior
    /// merging / LRU idle virtual victim retirement before returning `None`.
    pub(crate) fn alloc_virtual_snapshot_slot(&mut self) -> Option<i64> {
        if !self.overflow_virtual_destinations_enabled() {
            return None;
        }
        let (rows, device_rows, first, rows_u64, device_rows_u64, synced) = {
            let tier = self.overflow.as_ref()?;
            let rows = usize::try_from(tier.rows).ok()?;
            let device_rows = usize::try_from(tier.device_rows).ok()?;
            let first = tier.base + 1;
            let synced = tier.sync_cache.is_occupancy_synced(
                &self.cached,
                self.slot_lo,
                self.slot_hi,
                first,
                tier.rows,
                tier.device_rows,
            );
            (
                rows,
                device_rows,
                first,
                tier.rows as u64,
                tier.device_rows as u64,
                synced,
            )
        };

        // O(words) fast path when the epoch-synced occupancy bitset proves a
        // free virtual row exists.
        if synced {
            let free_idx = {
                let tier = self.overflow.as_ref()?;
                first_clear_excluding_reserved(
                    &tier.sync_cache.ovf_occupied,
                    device_rows,
                    rows,
                    first,
                    &self.reserved_snapshots,
                )
                .or_else(|| {
                    first_clear_excluding_reserved(
                        &tier.sync_cache.ovf_occupied,
                        0,
                        device_rows,
                        first,
                        &self.reserved_snapshots,
                    )
                })
            };
            if let Some(idx) = free_idx {
                let slot = first + idx as i64;
                self.reserved_snapshots.insert(slot);
                self.maybe_raise_virtual_host_pin_pressure();
                return Some(slot);
            }
        }

        // Unsynced or full-tier path: single reverse pass over `self.cached`
        // collecting occupancy, mergeable interiors, and LRU idle victim.
        let hot_lo = self.slot_lo;
        let hot_hi = self.slot_hi;
        let hot_span = hot_hi
            .checked_sub(hot_lo)
            .and_then(|d| d.checked_add(1))
            .and_then(|s| usize::try_from(s).ok())
            .unwrap_or(0);
        let hot_span_u64 = hot_span as u64;
        let ovf_words = rows.div_ceil(64);
        let hot_words = hot_span.div_ceil(64);

        let (free_idx, has_unhit_interior, has_interior, has_duplicate_ovf, victim) = {
            let cached = &self.cached;
            let reserved = &self.reserved_snapshots;
            let tier = self.overflow.as_mut()?;
            let tier_rows = tier.rows;
            let tier_device_rows = tier.device_rows;
            tier.scan_scratch.prepare_demote(ovf_words);
            if !synced {
                tier.sync_cache
                    .prepare_rebuild(ovf_words, hot_words, cached.len());
            } else {
                OverflowScratch::clear_and_resize(
                    &mut tier.scan_scratch.mergeable_exact,
                    ovf_words,
                );
            }

            let mut has_duplicate_ovf = false;
            let mut saw_reply = false;
            let mut need_rescan = false;
            let mut best_unhit_exact: Option<(usize, (u64, u64, i64))> = None;
            let mut best_reply: Option<(usize, (u64, u64, i64))> = None;
            let mut best_hit_exact: Option<(usize, (bool, u64, u64, i64))> = None;

            {
                let (front, back) = cached.as_slices();
                let front_len = front.len();
                let par_words = tier.scan_scratch.parents.as_mut_slice();
                let ex_par_words = tier.scan_scratch.exact_parents.as_mut_slice();
                let merge_words = tier.scan_scratch.mergeable_exact.as_mut_slice();
                let unhit_merge_words = tier.scan_scratch.unhit_mergeable_exact.as_mut_slice();
                let mut seen_bits = synced.then(|| OverflowBitset::new(rows));

                let mut visit = |index: usize, entry: &CachedPrefix| {
                    let (parent, is_reply) = match entry.link {
                        Some(link) => (link.parent, link.reply),
                        None => (None, false),
                    };
                    if !synced
                        && parent.is_none()
                        && entry.is_head()
                        && tier.sync_cache.known_head_len < tier.sync_cache.known_heads.len()
                    {
                        tier.sync_cache.known_heads[tier.sync_cache.known_head_len] = entry.slot;
                        tier.sync_cache.known_head_len += 1;
                    }
                    if let Some(parent) = parent {
                        let po = parent.wrapping_sub(first) as u64;
                        if po < rows_u64 {
                            let pi = po as usize;
                            bit_set(par_words, pi);
                            if !is_reply {
                                bit_set(ex_par_words, pi);
                            }
                            let already_seen = match seen_bits.as_ref() {
                                Some(bits) => bit_contains(bits.words(), pi),
                                None => bit_contains(&tier.sync_cache.ovf_occupied, pi),
                            };
                            if already_seen {
                                need_rescan = true;
                            }
                        } else if !synced {
                            let ph = parent.wrapping_sub(hot_lo) as u64;
                            if ph < hot_span_u64 {
                                let pi = ph as usize;
                                bit_set(&mut tier.sync_cache.hot_parents, pi);
                                if !is_reply {
                                    bit_set(&mut tier.sync_cache.hot_exact_parents, pi);
                                }
                            }
                        }
                    }
                    let orel = entry.slot.wrapping_sub(first) as u64;
                    if orel < rows_u64 {
                        let oi = orel as usize;
                        if let Some(bits) = seen_bits.as_mut() {
                            if bit_test_and_set(bits.words_mut(), oi) {
                                has_duplicate_ovf = true;
                            }
                        } else if bit_test_and_set(&mut tier.sync_cache.ovf_occupied, oi) {
                            has_duplicate_ovf = true;
                            tier.sync_cache.has_duplicate_ovf = true;
                        } else {
                            tier.sync_cache.ovf_resident_total += 1;
                            if orel >= device_rows_u64 {
                                tier.sync_cache.ovf_resident_host += 1;
                            }
                        }
                        if is_reply {
                            saw_reply = true;
                            if !synced {
                                tier.sync_cache.ovf_resident_replies += 1;
                            }
                        }
                        if !entry.in_use {
                            if !is_reply
                                && parent.is_some()
                                && entry.shared_readers == 0
                                && !entry.row_reuse_inflight
                                && !entry.poisoned
                                && entry.lease.is_some()
                            {
                                bit_set(merge_words, oi);
                                if !entry.was_hit() && !entry.is_shared_or_forked() {
                                    bit_set(unhit_merge_words, oi);
                                }
                            }
                            let key = (entry.last_used, entry.seq, entry.slot);
                            if !bit_contains(par_words, oi) {
                                if is_reply {
                                    if best_reply.is_none_or(|(_, best_key)| key <= best_key) {
                                        best_reply = Some((index, key));
                                    }
                                } else if entry.shared_readers == 0 {
                                    if !entry.was_hit()
                                        && !entry.is_reused()
                                        && !entry.is_shared_or_forked()
                                    {
                                        if best_unhit_exact
                                            .is_none_or(|(_, best_key)| key <= best_key)
                                        {
                                            best_unhit_exact = Some((index, key));
                                        }
                                    } else {
                                        let hit_key = (
                                            entry.is_shared_or_forked(),
                                            entry.last_used,
                                            entry.seq,
                                            entry.slot,
                                        );
                                        if best_hit_exact
                                            .is_none_or(|(_, best_key)| hit_key <= best_key)
                                        {
                                            best_hit_exact = Some((index, hit_key));
                                        }
                                    }
                                }
                            }
                        }
                    } else if !synced {
                        let hrel = entry.slot.wrapping_sub(hot_lo) as u64;
                        if hrel < hot_span_u64 {
                            let hi = hrel as usize;
                            if bit_test_and_set(&mut tier.sync_cache.hot_occupied, hi) {
                                tier.sync_cache.has_duplicate_hot = true;
                            }
                            tier.sync_cache.push_hot_rebuild(index);
                        }
                    }
                };
                for (i, entry) in back.iter().enumerate().rev() {
                    visit(front_len + i, entry);
                }
                for (i, entry) in front.iter().enumerate().rev() {
                    visit(i, entry);
                }
                if !synced {
                    tier.sync_cache.finish_rebuild(
                        cached,
                        hot_lo,
                        hot_hi,
                        first,
                        tier_rows,
                        tier_device_rows,
                    );
                }
            }

            let free_idx = if synced {
                None
            } else {
                first_clear_excluding_reserved(
                    &tier.sync_cache.ovf_occupied,
                    device_rows,
                    rows,
                    first,
                    reserved,
                )
                .or_else(|| {
                    first_clear_excluding_reserved(
                        &tier.sync_cache.ovf_occupied,
                        0,
                        device_rows,
                        first,
                        reserved,
                    )
                })
            };
            let has_unhit_interior = words_intersect(
                &tier.scan_scratch.exact_parents,
                &tier.scan_scratch.unhit_mergeable_exact,
            );
            let has_interior = words_intersect(
                &tier.scan_scratch.exact_parents,
                &tier.scan_scratch.mergeable_exact,
            );
            let victim = if free_idx.is_some() {
                None
            } else if !need_rescan {
                if saw_reply {
                    best_unhit_exact
                        .map(|(idx, _)| idx)
                        .or_else(|| best_reply.map(|(idx, _)| idx))
                        .or_else(|| best_hit_exact.map(|(idx, _)| idx))
                } else {
                    match (best_unhit_exact, best_hit_exact) {
                        (Some((ai, ak)), Some((bi, (b_shared, b_lu, b_seq, b_slot)))) => {
                            if !b_shared && ((b_lu, b_seq, b_slot), bi) < (ak, ai) {
                                Some(bi)
                            } else {
                                Some(ai)
                            }
                        }
                        (Some((ai, _)), None) => Some(ai),
                        (None, Some((bi, _))) => Some(bi),
                        (None, None) => None,
                    }
                }
            } else {
                Self::find_overflow_victim_in(
                    cached,
                    &tier.scan_scratch.parents,
                    rows_u64,
                    first,
                    true,
                    saw_reply,
                )
            };
            (
                free_idx,
                has_unhit_interior,
                has_interior,
                has_duplicate_ovf,
                victim,
            )
        };

        if let Some(idx) = free_idx {
            let slot = first + idx as i64;
            self.reserved_snapshots.insert(slot);
            self.maybe_raise_virtual_host_pin_pressure();
            return Some(slot);
        }

        let last = first + rows as i64 - 1;
        let reclaimed = if has_unhit_interior {
            self.merge_interior_for_room(
                first,
                last,
                |_| true,
                crate::serve::cache::InteriorReclaimOptions {
                    only_unhit_private: true,
                    allow_private_branch_root: false,
                },
                "overflow",
            )
        } else {
            None
        }
        .or_else(|| {
            victim.and_then(|v| {
                self.retire_overflow_victim(v, has_duplicate_ovf)
                    .map(|(slot, _)| slot)
            })
        })
        .or_else(|| {
            has_interior
                .then(|| {
                    self.merge_interior_for_room(
                        first,
                        last,
                        |_| true,
                        crate::serve::cache::InteriorReclaimOptions {
                            only_unhit_private: false,
                            allow_private_branch_root: true,
                        },
                        "overflow",
                    )
                })
                .flatten()
        });

        let slot = reclaimed?;
        self.reserved_snapshots.insert(slot);
        self.maybe_raise_virtual_host_pin_pressure();
        Some(slot)
    }

    /// Opportunistically reserve one strictly-free virtual overflow row without
    /// evicting any cached entry (requiring at least two free virtual rows so
    /// dual-checkpointing never starves single-checkpoint admissions).
    pub(crate) fn reserve_opportunistic_virtual_snapshot_slot(
        &mut self,
        exclude_slot: i64,
    ) -> Option<i64> {
        if !self.overflow_virtual_destinations_enabled() {
            return None;
        }
        let tier = self.overflow.as_ref()?;
        let rows = usize::try_from(tier.rows).ok()?;
        let device_rows = usize::try_from(tier.device_rows).ok()?;
        let first = tier.base + 1;
        let synced = tier.sync_cache.is_occupancy_synced(
            &self.cached,
            self.slot_lo,
            self.slot_hi,
            first,
            tier.rows,
            tier.device_rows,
        );
        let mut owned_bits = (!synced).then(|| {
            let mut bits = OverflowBitset::new(rows);
            self.fill_overflow_bitset(bits.words_mut(), first, tier.rows as u64, true);
            bits
        });
        let occ_words = match owned_bits.as_mut() {
            Some(bits) => bits.words(),
            None => &tier.sync_cache.ovf_occupied,
        };
        let mut found: Option<i64> = None;
        let mut free_count = 0usize;
        // Scan host rows first, then device rows, checking occupancy + reserved + exclude_slot.
        for idx in (device_rows..rows).chain(0..device_rows) {
            if bit_contains(occ_words, idx) {
                continue;
            }
            let slot = first + idx as i64;
            if slot == exclude_slot || self.reserved_snapshots.contains(&slot) {
                continue;
            }
            free_count += 1;
            if found.is_none() {
                found = Some(slot);
            }
            if free_count >= 2 {
                break;
            }
        }
        if free_count < 2 {
            return None;
        }
        let selected = found?;
        self.reserved_snapshots.insert(selected);
        self.maybe_raise_virtual_host_pin_pressure();
        Some(selected)
    }

    /// Translate a staged single-checkpoint `Resume` so every virtual overflow
    /// `prefix_slot` and/or `snapshot_slot` references a valid physical
    /// `state_pool` row in the compiled graph frame, returning any deferred
    /// launch-time `HtoD`/`DtoH` transfers to run on `self.stream`.
    ///
    /// - When `snapshot_slot` is a physical hot ring row, preserves the
    ///   existing staging-time [`Self::stage_overflow_restore`] path verbatim
    ///   (including Narrow `materialized_restore` coordination).
    /// - When `snapshot_slot` is a virtual overflow row, rewrites
    ///   `staged.snapshot_slot` to the carved physical transfer row `T` (so
    ///   `snapshot*` writes `state_pool[T]` and launch time immediately copies
    ///   `Overflow(virtual_dst) <- Pool(T)`), and if `prefix_slot` is also
    ///   virtual, rewrites `staged.prefix_slot` to `T` and defers `HtoD`
    ///   (`Pool(T) <- Overflow(virtual_src)`) to launch time strictly ahead of
    ///   `restore*` so concurrent staging across a wide burst never clobbers `T`.
    pub(crate) fn stage_overflow_transfers(
        &mut self,
        staged: &mut crate::contract_stage::Resume,
    ) -> Result<VirtualTransferPlan> {
        let mut plan = VirtualTransferPlan::default();
        let dst_virtual = self.overflow_virtual(staged.snapshot_slot);
        if !dst_virtual {
            self.stage_overflow_restore(staged);
            return Ok(plan);
        }
        let Some(transfer) = self.overflow_transfer_row() else {
            anyhow::bail!(
                "virtual overflow snapshot destination {} requires a carved transfer row",
                staged.snapshot_slot
            );
        };
        let virtual_dst = staged.snapshot_slot;
        plan.snapshots[0] = Some((0, virtual_dst, transfer));
        staged.snapshot_slot = transfer;
        if staged.prefix_len > 0 && self.overflow_virtual(staged.prefix_slot) {
            let virtual_src = staged.prefix_slot;
            plan.restore = Some((virtual_src, transfer));
            staged.prefix_slot = transfer;
        }
        Ok(plan)
    }

    /// Translate a dual-checkpoint ladder's `(staged_resume, spec)` for virtual
    /// overflow restore and/or primary/secondary snapshot slots.
    ///
    /// Returns `(plan, physical_snapshot_slots)`: `spec` keeps its distinct
    /// logical IDs for `DualCheckpointSpec::validate`, while
    /// `stage_dual_checkpoint_ladder_compiled_with_slots` writes the physical
    /// `(primary_out, secondary_out)` into `StageCtx`.
    pub(crate) fn stage_dual_checkpoint_overflow_transfers(
        &mut self,
        staged_resume: &mut crate::contract_stage::Resume,
        spec: crate::contract_stage::dual_checkpoint::DualCheckpointSpec,
    ) -> Result<(VirtualTransferPlan, Option<(i64, i64)>)> {
        let mut plan = VirtualTransferPlan::default();
        let primary_virtual = self.overflow_virtual(spec.primary_slot);
        let secondary_virtual = self.overflow_virtual(spec.secondary_slot);
        let prefix_virtual =
            staged_resume.prefix_len > 0 && self.overflow_virtual(staged_resume.prefix_slot);
        if !primary_virtual && !secondary_virtual && !prefix_virtual {
            return Ok((plan, None));
        }
        let Some(transfer) = self.overflow_transfer_row() else {
            if !primary_virtual && !secondary_virtual {
                self.stage_overflow_restore(staged_resume);
                return Ok((plan, None));
            }
            anyhow::bail!(
                "virtual dual-checkpoint snapshot destination(s) ({}, {}) require a carved \
                 transfer row",
                spec.primary_slot,
                spec.secondary_slot
            );
        };
        let mut idx = 0usize;
        if primary_virtual {
            plan.snapshots[idx] = Some((spec.primary_boundary, spec.primary_slot, transfer));
            idx += 1;
        }
        if secondary_virtual {
            plan.snapshots[idx] = Some((spec.secondary_boundary, spec.secondary_slot, transfer));
        }
        if prefix_virtual {
            plan.restore = Some((staged_resume.prefix_slot, transfer));
            staged_resume.prefix_slot = transfer;
        }
        let primary_out = if primary_virtual {
            transfer
        } else {
            spec.primary_slot
        };
        let secondary_out = if secondary_virtual {
            transfer
        } else {
            spec.secondary_slot
        };
        Ok((
            plan,
            (primary_virtual || secondary_virtual).then_some((primary_out, secondary_out)),
        ))
    }

    /// Enqueue the launch-time `HtoD` (or `DtoD`) copy from virtual overflow
    /// row `virtual_src` into the carved physical transfer row `transfer_row`
    /// on `self.stream` immediately before launching a `kind::RESTORE` graph,
    /// and credit the overflow restore counters.
    pub(crate) fn enqueue_virtual_overflow_restore(
        &mut self,
        virtual_src: i64,
        transfer_row: i64,
    ) -> Result<()> {
        debug_assert!(
            self.overflow
                .as_ref()
                .is_some_and(SnapshotOverflow::scratch_available),
            "transfer row {transfer_row} must be idle during prefill restore staging"
        );
        self.overflow_copy(RowAt::Pool(transfer_row), RowAt::Overflow(virtual_src))?;
        let reply = match self
            .resident_chain_index
            .try_find_slot_deque_index(&self.cached, virtual_src)
        {
            Some(Some(idx)) => self.cached[idx].is_reply(),
            Some(None) => false,
            None => self
                .cached
                .iter()
                .any(|entry| entry.slot == virtual_src && entry.is_reply()),
        };
        if let Some(tier) = self.overflow.as_mut() {
            if reply {
                tier.restores_reply += 1;
            } else {
                tier.restores_exact += 1;
            }
            if tier.is_host(virtual_src) {
                tier.host_restores += 1;
            }
        }
        Ok(())
    }

    /// Enqueue the launch-time `DtoH` (or `DtoD`) copy from the carved physical
    /// transfer row `transfer_row` into virtual overflow row `virtual_dst` on
    /// `self.stream` immediately after launching a `kind::SNAPSHOT` graph.
    pub(crate) fn enqueue_virtual_overflow_snapshot(
        &self,
        virtual_dst: i64,
        transfer_row: i64,
    ) -> Result<()> {
        debug_assert!(
            self.overflow
                .as_ref()
                .is_some_and(SnapshotOverflow::scratch_available),
            "transfer row {transfer_row} must be idle during prefill snapshot staging"
        );
        self.overflow_copy(RowAt::Overflow(virtual_dst), RowAt::Pool(transfer_row))
    }
}
