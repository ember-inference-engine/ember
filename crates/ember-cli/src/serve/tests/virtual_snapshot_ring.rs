//! Host-backed virtual snapshot ring, launch-time transfer staging, uniform-stride
//! boot-seed + deferred host slab append, and unreachable `narrow-*32*` graph
//! pruning tests (`Refs #2479`, `Refs #2516`).

use super::reply_continue::{prompt, reply_continue_serving};
use super::snapshot_overflow::{install_overflow, ROW_BYTES};
use super::*;
use crate::serve::kv_boot::{
    auto_snapshot_rows_cap_with_host_overflow, boot_seed_host_overflow_rows,
    AUTO_VIRTUAL_SNAPSHOT_RING_ROWS, HOST_BACKED_DEVICE_OVERFLOW_ROWS,
};
use crate::serve::ladder::narrow_graph_batch_capacity;
use crate::serve::snapshot_overflow::{host_slab_plan_with_stride, SnapshotOverflow};
use std::cell::RefCell;
use std::rc::Rc;

const PAGE: usize = 128;
const POOL_VA: u64 = 0x100_0000;
const TIER_VA: u64 = 0x200_0000;
const HOST_VA: u64 = 0x300_0000;

struct VirtualRowModel {
    spaces: [(u64, RefCell<Vec<u8>>); 3],
    device_rows: i64,
    copies: RefCell<Vec<(u64, u64, usize)>>,
}

impl VirtualRowModel {
    fn new(pool_rows: i64, device_rows: i64, host_rows: i64) -> Self {
        let stride = ROW_BYTES as usize;
        let space = |rows: i64| RefCell::new(vec![0u8; rows as usize * stride]);
        Self {
            spaces: [
                (POOL_VA, space(pool_rows)),
                (TIER_VA, space(device_rows)),
                (HOST_VA, space(host_rows)),
            ],
            device_rows,
            copies: RefCell::new(Vec::new()),
        }
    }

    fn fill_pool(&self, row: i64, byte: u8) {
        let stride = ROW_BYTES as usize;
        let at = row as usize * stride;
        self.spaces[0].1.borrow_mut()[at..at + stride].fill(byte);
    }

    fn pool_row(&self, row: i64) -> Vec<u8> {
        let stride = ROW_BYTES as usize;
        let at = row as usize * stride;
        self.spaces[0].1.borrow()[at..at + stride].to_vec()
    }

    fn fill_virtual(&self, slot: i64, base: i64, byte: u8) {
        let stride = ROW_BYTES as usize;
        let index = slot - base - 1;
        let (space, offset_rows) = if index < self.device_rows {
            (&self.spaces[1].1, index)
        } else {
            (&self.spaces[2].1, index - self.device_rows)
        };
        let at = offset_rows as usize * stride;
        space.borrow_mut()[at..at + stride].fill(byte);
    }

    fn virtual_row(&self, slot: i64, base: i64) -> Vec<u8> {
        let stride = ROW_BYTES as usize;
        let index = slot - base - 1;
        let (space, offset_rows) = if index < self.device_rows {
            (&self.spaces[1].1, index)
        } else {
            (&self.spaces[2].1, index - self.device_rows)
        };
        let at = offset_rows as usize * stride;
        space.borrow()[at..at + stride].to_vec()
    }

    fn copy_count(&self) -> usize {
        self.copies.borrow().len()
    }

    fn locate(&self, addr: u64, bytes: usize) -> anyhow::Result<(usize, usize)> {
        for (idx, (base, space)) in self.spaces.iter().enumerate() {
            if let Some(at) = addr.checked_sub(*base) {
                if at as usize + bytes <= space.borrow().len() {
                    return Ok((idx, at as usize));
                }
            }
        }
        anyhow::bail!("address {addr:#x} (+{bytes}) outside modelled spaces")
    }
}

impl RowCopyProbe for VirtualRowModel {
    fn pool_base(&self) -> u64 {
        POOL_VA
    }

    fn copy_row(&self, dst: u64, src: u64, bytes: usize) -> anyhow::Result<()> {
        self.copies.borrow_mut().push((dst, src, bytes));
        let (dst_space, dst_at) = self.locate(dst, bytes)?;
        let (src_space, src_at) = self.locate(src, bytes)?;
        if dst_space == src_space {
            self.spaces[dst_space]
                .1
                .borrow_mut()
                .copy_within(src_at..src_at + bytes, dst_at);
        } else {
            let from = self.spaces[src_space].1.borrow();
            let mut to = self.spaces[dst_space].1.borrow_mut();
            to[dst_at..dst_at + bytes].copy_from_slice(&from[src_at..src_at + bytes]);
        }
        Ok(())
    }
}

/// Boot an ABI-6 `Serving` with `max_batch`, `physical_ring_rows` GPU snapshot
/// rows (e.g. `32` = `31` hot + `1` transfer), `device_ovf` device overflow
/// rows, and `host_ovf` pinned host overflow rows backed by `VirtualRowModel`.
fn abi6_virtual_ring_serving(
    max_batch: usize,
    physical_ring_rows: u64,
    device_ovf: i64,
    host_ovf: i64,
) -> (Serving, i64, Rc<VirtualRowModel>) {
    let mut serving = reply_continue_serving();
    let wide = crate::serve::sim4::SimWideSpec::rehearsal();
    let execution = wide.catalogue.execution_rows();
    assert!(wide.catalogue.abi6());
    wide.install(&mut serving);
    serving.max_batch = max_batch;
    serving.state_block_rows = execution as i64;
    let (lo, hi) =
        snapshot_ring_for_boot(true, physical_ring_rows, max_batch, Some(execution)).unwrap();
    serving.slot_lo = lo;
    serving.slot_hi = hi;
    serving.snapshot_row_lo = lo;
    serving.next_slot = lo;
    let transfer = install_overflow(&mut serving, device_ovf, host_ovf);
    assert_eq!(transfer, hi);
    assert_eq!(serving.slot_hi, hi - 1);
    let model = Rc::new(VirtualRowModel::new(transfer + 1, device_ovf, host_ovf));
    serving.row_copy_probe = Some(model.clone());
    if let Some(tier) = serving.overflow.as_mut() {
        tier.attach_va(TIER_VA);
        if host_ovf > 0 {
            tier.attach_host_va(HOST_VA);
        }
    }
    serving.contracts.model.graphs.push(transfer_graph(
        "restore1",
        crate::contract_stage::kind::RESTORE,
    ));
    serving.contracts.model.graphs.push(transfer_graph(
        "snapshot1",
        crate::contract_stage::kind::SNAPSHOT,
    ));
    (serving, transfer, model)
}

#[test]
fn c1024_and_c2048_virtual_snapshot_ring_admits_full_batch_plus_simultaneous_restores_with_zero_503(
) {
    const DSV41_ROW: u64 = 3_043_840;
    const SLAB_TARGET: u64 = 64 << 20;

    for (max_batch, total_host) in [(256usize, 4_096u64), (512usize, 8_192u64)] {
        let ring_rows = auto_snapshot_rows_cap_with_host_overflow(
            2_048,
            0,
            max_batch,
            Some(8),
            true,
            total_host,
        );
        assert_eq!(ring_rows, AUTO_VIRTUAL_SNAPSHOT_RING_ROWS);
        let seed_host = boot_seed_host_overflow_rows(total_host, max_batch, DSV41_ROW, SLAB_TARGET);
        let (mut serving, transfer, _model) = abi6_virtual_ring_serving(
            max_batch,
            ring_rows,
            HOST_BACKED_DEVICE_OVERFLOW_ROWS as i64,
            seed_host as i64,
        );
        assert!(serving.overflow_virtual_destinations_enabled());

        // Phase 1: full cold burst of `max_batch` simultaneous admissions.
        // First 32 take physical GPU hot rows (covering 100% of C1-C16 chained
        // Narrow traffic = 2 * 16 = 32 rows even under worst-case single-rank
        // skew); excess spill seamlessly into virtual host rows with zero 503.
        let mut allocated = Vec::with_capacity(max_batch);
        let mut physical_count = 0usize;
        let mut virtual_host_count = 0usize;
        for lane in 0..max_batch {
            let ids = prompt(PAGE);
            let row = serving
                .fresh_snapshot_slot(&[], lane, &ids, 8, 0)
                .unwrap_or_else(|_| panic!("max_batch={max_batch} lane={lane} hit 503"));
            assert!(serving.reserved_snapshots.contains(&row));
            assert!(
                serving.snapshot_row_storable(row),
                "allocated slot {row} must be storable"
            );
            if serving.snapshot_row_in_ring(row) {
                physical_count += 1;
            } else {
                assert!(
                    serving.overflow.as_ref().unwrap().is_host(row),
                    "virtual overflow destinations prefer host rows before device rows"
                );
                virtual_host_count += 1;
            }
            allocated.push(row);
        }
        assert_eq!(
            physical_count, 32,
            "first 32 concurrent lanes stay on physical GPU hot rows"
        );
        assert_eq!(virtual_host_count, max_batch - 32);
        assert_eq!(
            allocated
                .iter()
                .copied()
                .collect::<std::collections::BTreeSet<_>>()
                .len(),
            max_batch,
            "all {max_batch} simultaneous destinations are distinct"
        );
        assert!(
            !allocated.contains(&transfer),
            "carved transfer row {transfer} must never be handed out as a destination"
        );

        // Phase 2: simulate `#2479 c140468`'s worst-case cold C1024/C2048 wave:
        // all `max_batch` lanes simultaneously pin a `prefix_slot` source (held
        // in `allocated`) AND allocate a fresh `snapshot_slot` destination
        // (`2 * max_batch` live snapshot rows simultaneously) BEFORE deferred
        // post-Engram host slabs even arrive!
        let mut destinations = Vec::with_capacity(max_batch);
        for lane in 0..max_batch {
            let ids = prompt(PAGE);
            let dst = serving.alloc_slot_for(&[], &ids, 8, 0).unwrap_or_else(|| {
                panic!(
                    "max_batch={max_batch} lane={lane} hit 503 under 2x simultaneous restore load"
                )
            });
            assert!(serving.reserved_snapshots.contains(&dst));
            assert!(serving.snapshot_row_storable(dst));
            destinations.push(dst);
        }
        let mut all = allocated;
        all.extend(destinations);
        assert_eq!(
            all.iter()
                .copied()
                .collect::<std::collections::BTreeSet<_>>()
                .len(),
            2 * max_batch,
            "all 2 * max_batch simultaneous prefix+snapshot rows are disjoint"
        );
    }
}

#[test]
fn virtual_transfer_plan_stages_carved_transfer_row_and_executes_exact_htod_dtoh_bytes() {
    let (mut serving, transfer, model) = abi6_virtual_ring_serving(64, 32, 2, 64);
    let device_rows = 2i64;
    let v_src_a = transfer + device_rows + 1;
    let v_dst_a = transfer + device_rows + 2;
    let v_src_b = transfer + device_rows + 3;
    let v_dst_b = transfer + device_rows + 4;
    model.fill_virtual(v_src_a, transfer, 0xA1);
    model.fill_virtual(v_src_b, transfer, 0xB2);

    // Stage BOTH lanes concurrently before either launches.
    let mut resume_a = crate::contract_stage::Resume {
        prefix_len: PAGE,
        prefix_slot: v_src_a,
        snapshot_slot: v_dst_a,
        generation: 1,
        page_base: 0,
    };
    let mut resume_b = crate::contract_stage::Resume {
        prefix_len: PAGE,
        prefix_slot: v_src_b,
        snapshot_slot: v_dst_b,
        generation: 2,
        page_base: 0,
    };
    let plan_a = serving
        .stage_overflow_transfers(&mut resume_a)
        .expect("stage virtual lane A");
    let plan_b = serving
        .stage_overflow_transfers(&mut resume_b)
        .expect("stage virtual lane B");

    // Both CUDA graph resumes target the carved physical transfer row — never
    // a virtual ID — and ZERO copies ran at staging time (no cross-lane clobber).
    assert_eq!(resume_a.prefix_slot, transfer);
    assert_eq!(resume_a.snapshot_slot, transfer);
    assert_eq!(resume_b.prefix_slot, transfer);
    assert_eq!(resume_b.snapshot_slot, transfer);
    assert_eq!(plan_a.restore, Some((v_src_a, transfer)));
    assert_eq!(plan_a.snapshot_for(Some(PAGE)), Some((v_dst_a, transfer)));
    assert_eq!(plan_b.restore, Some((v_src_b, transfer)));
    assert_eq!(plan_b.snapshot_for(Some(PAGE)), Some((v_dst_b, transfer)));
    assert_eq!(
        model.copy_count(),
        0,
        "staging must defer HtoD/DtoH to stream-ordered launch time"
    );

    // Launch lane A: HtoD -> restore1 -> snapshot1 -> DtoH.
    let (v_restore_a, v_snap_a) =
        plan_a.resolve_for_graph(&serving.contracts.model.graphs, "restore1", None);
    assert_eq!(v_restore_a, Some((v_src_a, transfer)));
    assert_eq!(v_snap_a, None);
    serving
        .enqueue_virtual_overflow_restore(v_src_a, transfer)
        .expect("lane A HtoD");
    assert_eq!(
        model.pool_row(transfer),
        vec![0xA1; ROW_BYTES as usize],
        "lane A HtoD placed lane A's exact bytes into carved transfer row"
    );
    // Simulate `snapshot1` writing lane A's new state into transfer row `T`.
    model.fill_pool(transfer, 0xA9);
    let (v_restore_a2, v_snap_a2) =
        plan_a.resolve_for_graph(&serving.contracts.model.graphs, "snapshot1", Some(PAGE));
    assert_eq!(v_restore_a2, None);
    assert_eq!(v_snap_a2, Some((v_dst_a, transfer)));
    serving
        .enqueue_virtual_overflow_snapshot(v_dst_a, transfer)
        .expect("lane A DtoH");
    assert_eq!(
        model.virtual_row(v_dst_a, transfer),
        vec![0xA9; ROW_BYTES as usize]
    );

    // Launch lane B on the exact same transfer row `T`: lane B's bytes are
    // intact and land in `v_dst_b` without disturbing `v_dst_a`.
    serving
        .enqueue_virtual_overflow_restore(v_src_b, transfer)
        .expect("lane B HtoD");
    assert_eq!(model.pool_row(transfer), vec![0xB2; ROW_BYTES as usize]);
    model.fill_pool(transfer, 0xB9);
    serving
        .enqueue_virtual_overflow_snapshot(v_dst_b, transfer)
        .expect("lane B DtoH");
    assert_eq!(
        model.virtual_row(v_dst_b, transfer),
        vec![0xB9; ROW_BYTES as usize]
    );
    assert_eq!(
        model.virtual_row(v_dst_a, transfer),
        vec![0xA9; ROW_BYTES as usize],
        "lane B DtoH must not overwrite lane A's virtual destination"
    );
}

#[test]
fn virtual_overflow_tier_saturation_retires_lru_idle_virtual_victim_instead_of_503() {
    // Tiny ring: 4 physical rows (3 hot + 1 transfer) + 1 device + 4 host = 8 total.
    let (mut serving, transfer, _model) = abi6_virtual_ring_serving(16, 4, 1, 4);
    let ids = prompt(PAGE);
    // Reserve all 3 physical hot rows so allocations must come from virtual overflow.
    for lane in 0..3 {
        let row = serving.fresh_snapshot_slot(&[], lane, &ids, 8, 0).unwrap();
        assert!(serving.snapshot_row_in_ring(row));
    }
    // Fill all 5 overflow rows (4 host + 1 device) with idle cached entries;
    // make `v_oldest` strictly the LRU entry (`last_used = 10`).
    let mut overflow_slots = Vec::new();
    for i in 0..5 {
        let slot = serving
            .fresh_snapshot_slot(&[], 3 + i, &ids, 8, 0)
            .expect("free overflow slot");
        assert!(serving.overflow.as_ref().unwrap().is_virtual(slot));
        serving.reserved_snapshots.remove(&slot);
        let mut entry = cached(&[7u32 + i as u32; PAGE], slot, 0, 1);
        entry.in_use = false;
        entry.last_used = 10 + i as u64;
        serving.cached.push_back(entry);
        overflow_slots.push(slot);
    }
    let lru_slot = overflow_slots[0];
    // Mark all other overflow entries pinned (`in_use = true`) except `lru_slot`
    // and `overflow_slots[1]`, then verify the next allocation reclaims `lru_slot`
    // rather than answering `503 snapshot_capacity`.
    for entry in &mut serving.cached {
        if entry.slot != lru_slot && entry.slot != overflow_slots[1] {
            entry.in_use = true;
        }
    }
    let reclaimed = serving
        .fresh_snapshot_slot(&[], 9, &ids, 8, 0)
        .expect("must retire LRU idle virtual victim instead of 503");
    assert_eq!(reclaimed, lru_slot);
    assert!(serving.reserved_snapshots.contains(&reclaimed));
    assert!(
        serving.cached.iter().all(|e| e.slot != lru_slot),
        "retired LRU virtual victim must be removed from cache"
    );
    assert_ne!(reclaimed, transfer);
}

#[test]
fn dual_checkpoint_with_virtual_primary_and_secondary_slots_validates_and_copies_both() {
    let (mut serving, transfer, model) = abi6_virtual_ring_serving(64, 4, 2, 16);
    let ids = prompt(PAGE * 2);
    // Saturate all 3 physical hot GPU rows so both primary and opportunistic
    // secondary slots allocate distinct virtual host overflow rows.
    for lane in 0..3 {
        let row = serving.fresh_snapshot_slot(&[], lane, &ids, 8, 0).unwrap();
        assert!(serving.snapshot_row_in_ring(row));
    }
    let primary_slot = serving
        .fresh_snapshot_slot(&[], 3, &ids, 8, 0)
        .expect("virtual primary slot");
    let secondary_slot = serving
        .reserve_opportunistic_secondary_snapshot_slot(primary_slot)
        .expect("virtual opportunistic secondary slot");
    assert_ne!(primary_slot, secondary_slot);
    assert!(serving.overflow.as_ref().unwrap().is_virtual(primary_slot));
    assert!(serving
        .overflow
        .as_ref()
        .unwrap()
        .is_virtual(secondary_slot));
    assert!(serving.snapshot_row_storable(primary_slot));
    assert!(serving.snapshot_row_storable(secondary_slot));

    let v_src = serving
        .fresh_snapshot_slot(&[], 4, &ids, 8, 0)
        .expect("virtual source slot");
    model.fill_virtual(v_src, transfer, 0x55);

    let mut resume = crate::contract_stage::Resume {
        prefix_len: PAGE,
        prefix_slot: v_src,
        snapshot_slot: primary_slot,
        generation: 7,
        page_base: 0,
    };
    let spec = crate::contract_stage::dual_checkpoint::DualCheckpointSpec {
        prefix_len: PAGE,
        primary_boundary: PAGE * 2,
        primary_slot,
        secondary_boundary: PAGE * 4,
        secondary_slot,
    };
    let (plan, physical_slots) = serving
        .stage_dual_checkpoint_overflow_transfers(&mut resume, spec)
        .expect("stage dual-checkpoint virtual slots");
    assert_eq!(resume.prefix_slot, transfer);
    assert_eq!(physical_slots, Some((transfer, transfer)));
    assert_eq!(plan.restore, Some((v_src, transfer)));
    assert_eq!(
        plan.snapshot_for(Some(PAGE * 2)),
        Some((primary_slot, transfer))
    );
    assert_eq!(
        plan.snapshot_for(Some(PAGE * 4)),
        Some((secondary_slot, transfer))
    );

    // Execute restore + boundary-1 snapshot + boundary-2 snapshot through `T`.
    serving
        .enqueue_virtual_overflow_restore(v_src, transfer)
        .expect("dual-checkpoint HtoD");
    assert_eq!(model.pool_row(transfer), vec![0x55; ROW_BYTES as usize]);

    model.fill_pool(transfer, 0xC1);
    let (_, snap1) =
        plan.resolve_for_graph(&serving.contracts.model.graphs, "snapshot1", Some(PAGE * 2));
    let (dst1, xfer1) = snap1.expect("primary snapshot transfer");
    serving
        .enqueue_virtual_overflow_snapshot(dst1, xfer1)
        .expect("primary DtoH");

    model.fill_pool(transfer, 0xC2);
    let (_, snap2) =
        plan.resolve_for_graph(&serving.contracts.model.graphs, "snapshot1", Some(PAGE * 4));
    let (dst2, xfer2) = snap2.expect("secondary snapshot transfer");
    serving
        .enqueue_virtual_overflow_snapshot(dst2, xfer2)
        .expect("secondary DtoH");

    assert_eq!(
        model.virtual_row(primary_slot, transfer),
        vec![0xC1; ROW_BYTES as usize]
    );
    assert_eq!(
        model.virtual_row(secondary_slot, transfer),
        vec![0xC2; ROW_BYTES as usize]
    );
}

#[test]
fn boot_seed_host_slabs_append_deferred_slabs_with_exact_uniform_stride_and_short_tail() {
    const ROW: u64 = 4096;
    const STRIDE: u64 = 22;
    let base = 512i64;
    let mk_slabs = |counts: &[u64]| -> Vec<(u64, ember_cuda::Pinned)> {
        counts
            .iter()
            .map(|&rows| {
                let pinned = ember_cuda::PreparedHostSlab::allocate_thp((rows * ROW) as usize)
                    .expect("alloc thp slab")
                    .register_mapped()
                    .expect("register mapped");
                (rows, pinned)
            })
            .collect()
    };

    // Case 1: 44 boot-seed rows (2 x 22) + 71 deferred rows (3 x 22 + 5 tail) = 115 total.
    let mut tier = SnapshotOverflow::new(2, 2, base, &[], ROW).expect("tier");
    let seed_counts = [STRIDE, STRIDE];
    let seed_slabs = mk_slabs(&seed_counts);
    let seed_addrs: Vec<u64> = seed_slabs.iter().map(|(_, p)| p.as_ptr() as u64).collect();
    tier.adopt_host_slabs(44, STRIDE, seed_slabs)
        .expect("attach boot-seed host slabs");
    assert_eq!((tier.rows(), tier.host_rows()), (46, 44));

    // Tag every boot-seed row via its mapped slab pointer before appending deferred slabs.
    for row_idx in 0..44u64 {
        let slot = base + 2 + 1 + row_idx as i64;
        let expected_va = seed_addrs[(row_idx / STRIDE) as usize] + (row_idx % STRIDE) * ROW;
        assert_eq!(tier.row_va(slot), Some(expected_va));
        // SAFETY: `expected_va` points into `tier`'s owned mapped slab for `ROW` bytes.
        let slice = unsafe { std::slice::from_raw_parts_mut(expected_va as *mut u8, ROW as usize) };
        slice[0] = (row_idx as u8).wrapping_add(1);
        slice[ROW as usize - 1] = 0xEE;
    }

    // Mismatched stride must fail atomically leaving all 44 boot-seed rows intact.
    let bad = mk_slabs(&[16, 16]);
    assert!(tier.adopt_host_slabs(32, 16, bad).is_err());
    assert_eq!((tier.rows(), tier.host_rows()), (46, 44));

    // Append deferred slabs with exact uniform stride 22 + 5-row tail.
    let (rem_stride, rem_counts) = host_slab_plan_with_stride(71, ROW, STRIDE * ROW, Some(STRIDE));
    assert_eq!(rem_stride, STRIDE);
    assert_eq!(rem_counts, vec![22, 22, 22, 5]);
    let deferred_slabs = mk_slabs(&rem_counts);
    let mut all_addrs = seed_addrs;
    all_addrs.extend(deferred_slabs.iter().map(|(_, p)| p.as_ptr() as u64));
    tier.adopt_host_slabs(71, rem_stride, deferred_slabs)
        .expect("append deferred slabs");
    assert_eq!((tier.rows(), tier.host_rows()), (117, 115));

    // Tag all 71 newly appended rows and verify EVERY row (0..115) resolves to exact VA & bytes.
    for row_idx in 44..115u64 {
        let slot = base + 2 + 1 + row_idx as i64;
        let expected_va = all_addrs[(row_idx / STRIDE) as usize] + (row_idx % STRIDE) * ROW;
        assert_eq!(tier.row_va(slot), Some(expected_va));
        // SAFETY: `expected_va` points into `tier`'s owned mapped slab for `ROW` bytes.
        let slice = unsafe { std::slice::from_raw_parts_mut(expected_va as *mut u8, ROW as usize) };
        slice[0] = (row_idx as u8).wrapping_add(1);
        slice[ROW as usize - 1] = 0xAA;
    }
    for row_idx in 0..115u64 {
        let slot = base + 2 + 1 + row_idx as i64;
        let expected_va = all_addrs[(row_idx / STRIDE) as usize] + (row_idx % STRIDE) * ROW;
        assert_eq!(tier.row_va(slot), Some(expected_va));
        // SAFETY: `expected_va` points into `tier`'s owned mapped slab for `ROW` bytes.
        let slice = unsafe { std::slice::from_raw_parts(expected_va as *const u8, ROW as usize) };
        assert_eq!(slice[0], (row_idx as u8).wrapping_add(1));
        assert_eq!(
            slice[ROW as usize - 1],
            if row_idx < 44 { 0xEE } else { 0xAA }
        );
    }

    // Cannot append again after the non-full 5-row trailing slab.
    assert!(tier.adopt_host_slabs(22, STRIDE, mk_slabs(&[22])).is_err());
    assert_eq!((tier.rows(), tier.host_rows()), (117, 115));

    // Case 2: short single-slab deferred tail (< STRIDE, e.g. 44 seed + 7 tail).
    let mut tier2 = SnapshotOverflow::new(2, 2, base, &[], ROW).expect("tier2");
    tier2
        .adopt_host_slabs(44, STRIDE, mk_slabs(&[STRIDE, STRIDE]))
        .expect("seed tier2");
    let (tail_stride, tail_counts) = host_slab_plan_with_stride(7, ROW, STRIDE * ROW, Some(STRIDE));
    assert_eq!(tail_stride, STRIDE);
    assert_eq!(tail_counts, vec![7]);
    tier2
        .adopt_host_slabs(7, tail_stride, mk_slabs(&tail_counts))
        .expect("append single short tail slab");
    assert_eq!((tier2.rows(), tier2.host_rows()), (53, 51));
}

#[test]
fn virtual_destinations_fail_closed_on_dense_abi4_and_unshrunk_device_only_overflow() {
    // 1. Dense / ABI-4 boot with host rows: fail closed (keeps scratch rows).
    let mut dense = reply_continue_serving();
    assert!(dense.snapshot_scratch_width().is_some());
    install_overflow(&mut dense, 2, 64);
    assert!(
        !dense.overflow_virtual_destinations_enabled(),
        "dense/ABI-4 boot must never enable virtual destinations"
    );

    // 2. ABI-6 boot with unshrunk physical ring (`hot_rows >= max_batch`) and
    // device-only overflow (`host_rows == 0`): fail closed (preserves legacy
    // physical-ring behavior).
    let (abi6_unshrunk_dev_only, _, _) = abi6_virtual_ring_serving(64, 96, 8, 0);
    assert!(
        !abi6_unshrunk_dev_only.overflow_virtual_destinations_enabled(),
        "unshrunk ABI-6 boot with host_rows == 0 must fail closed"
    );

    // 3. ABI-6 boot with a shrunk physical ring (`hot_rows < max_batch`) and
    // device-only overflow (`host_rows == 0`, `device_rows > 0`): enabled as a
    // fail-safe so device overflow rows back excess destinations via DtoD
    // through the carved transfer row instead of hitting 503 at row 33.
    let (mut abi6_shrunk_dev_only, transfer_dev, _) = abi6_virtual_ring_serving(64, 33, 40, 0);
    assert!(
        abi6_shrunk_dev_only.overflow_virtual_destinations_enabled(),
        "shrunk ABI-6 ring with device overflow rows must enable DtoD virtual fallback"
    );
    let ids = prompt(PAGE);
    let mut seen = std::collections::BTreeSet::new();
    for lane in 0..64 {
        let slot = abi6_shrunk_dev_only
            .fresh_snapshot_slot(&[], lane, &ids, 8, 0)
            .unwrap_or_else(|_| {
                panic!("shrunk ring device-overflow fallback hit 503 at lane {lane}")
            });
        assert_ne!(slot, transfer_dev);
        assert!(seen.insert(slot));
    }

    // 4. ABI-6 boot with `host_rows > 0` but no carved transfer row: fail closed,
    // AND `stage_overflow_transfers` / `stage_dual_checkpoint_overflow_transfers`
    // must return Err rather than leaving an untranslated virtual ID.
    let (mut abi6_no_xfer, transfer, _) = abi6_virtual_ring_serving(64, 33, 2, 64);
    abi6_no_xfer.overflow = Some(
        SnapshotOverflow::new(2, 2, transfer, &[], ROW_BYTES)
            .and_then(|t| t.with_host_rows(64))
            .expect("tier without transfer row"),
    );
    assert!(
        !abi6_no_xfer.overflow_virtual_destinations_enabled(),
        "ABI-6 boot without carved transfer row must fail closed"
    );
    let virtual_dst = transfer + 3;
    let mut bad_resume = crate::contract_stage::Resume {
        prefix_len: PAGE,
        prefix_slot: virtual_dst,
        snapshot_slot: virtual_dst,
        generation: 1,
        page_base: 0,
    };
    assert!(
        abi6_no_xfer
            .stage_overflow_transfers(&mut bad_resume)
            .is_err(),
        "virtual snapshot destination without transfer row must fail closed with Err"
    );
    let bad_spec = crate::contract_stage::dual_checkpoint::DualCheckpointSpec {
        prefix_len: PAGE,
        primary_boundary: PAGE * 2,
        primary_slot: virtual_dst,
        secondary_boundary: PAGE * 4,
        secondary_slot: virtual_dst + 1,
    };
    assert!(
        abi6_no_xfer
            .stage_dual_checkpoint_overflow_transfers(&mut bad_resume, bad_spec)
            .is_err(),
        "virtual dual-checkpoint destination without transfer row must fail closed with Err"
    );
}

#[test]
fn c16_chained_narrow_skew_stays_100_percent_physical_and_tiny_ring_dual_checkpoint_falls_back() {
    // 1. Worst-case C16 Narrow single-rank skew: 16 chained lanes simultaneously
    // pinning 16 physical `prefix_slot` sources + allocating 16 fresh physical
    // `snapshot_slot` destinations = 32 physical hot rows. With
    // `AUTO_VIRTUAL_SNAPSHOT_RING_ROWS = 33` (32 hot + 1 transfer), all 32
    // rows stay 100% physical on-GPU with zero virtual spills.
    let (mut serving, _transfer, _model) =
        abi6_virtual_ring_serving(256, AUTO_VIRTUAL_SNAPSHOT_RING_ROWS, 2, 64);
    let ids = prompt(PAGE);
    for lane in 0..32 {
        let slot = serving
            .fresh_snapshot_slot(&[], lane, &ids, 8, 0)
            .unwrap_or_else(|_| panic!("C16 chained lane slot {lane} failed"));
        assert!(
            serving.snapshot_row_in_ring(slot),
            "slot {lane} ({slot}) must stay physical on-GPU for C16 Narrow skew"
        );
    }

    // 2. Tiny physical ring (`ring_size == 1` hot row + 1 carved transfer row)
    // still falls through to virtual overflow for opportunistic dual-checkpoint
    // secondary slot reservation (`dual_checkpoint.rs`).
    let (mut tiny, _, _) = abi6_virtual_ring_serving(64, 2, 2, 16);
    assert_eq!(tiny.slot_hi - tiny.slot_lo + 1, 1);
    let primary = tiny
        .fresh_snapshot_slot(&[], 0, &ids, 8, 0)
        .expect("primary slot");
    let secondary = tiny
        .reserve_opportunistic_secondary_snapshot_slot(primary)
        .expect("tiny physical ring must fall back to virtual opportunistic secondary slot");
    assert_ne!(primary, secondary);
    assert!(tiny.overflow.as_ref().unwrap().is_virtual(secondary));
}

#[test]
fn catalogue_seed_plan_prunes_unreachable_narrow_32_graphs_on_dp4_ep4_n32_and_keeps_n24() {
    use crate::contract_stage::kind;
    use ember_core::ParallelismContract;

    // Verify helper covers every narrow graph naming family.
    assert_eq!(
        narrow_graph_batch_capacity("packed-verify32x16-drafts5-tokens512"),
        Some(32)
    );
    assert_eq!(
        narrow_graph_batch_capacity("packed-proposal32x6-drafts5"),
        Some(32)
    );
    assert_eq!(narrow_graph_batch_capacity("speculative32x1"), Some(32));
    assert_eq!(narrow_graph_batch_capacity("resume32"), Some(32));
    assert_eq!(
        narrow_graph_batch_capacity("packed-terminal-prefill-b16-w1024-p4096"),
        Some(16)
    );
    assert_eq!(
        narrow_graph_batch_capacity("packed-terminal-prefill-b32-w1024-p4096"),
        Some(32)
    );
    assert_eq!(
        narrow_graph_batch_capacity("packed_prefill24x4096"),
        Some(24)
    );
    assert_eq!(narrow_graph_batch_capacity("prefill4096"), None);
    assert_eq!(narrow_graph_batch_capacity("terminal_prefill4096"), None);

    let mut abi6_inputs: Vec<ember_core::ContractInput> = crate::mtp_serve::REQUIRED_INPUTS
        .iter()
        .filter(|r| {
            !matches!(
                r.buffer,
                "query_lengths"
                    | "draft_page_tables"
                    | "copy_grammar_mask"
                    | "copy_grammar_mask_count"
            )
        })
        .map(|r| ember_core::ContractInput {
            name: r.buffer.to_string(),
            source: r.source,
            indexing: r.indexing,
            value_offset: 0,
            padding: r.padding,
            tensor: None,
        })
        .collect();
    abi6_inputs.push(ember_core::ContractInput {
        name: "speculative_prefix_limits".into(),
        source: 40,
        indexing: 2,
        value_offset: 0,
        padding: 0,
        tensor: None,
    });
    let mk_spec = |name: &str| ember_core::GraphContract {
        name: name.to_string(),
        kind: kind::SPECULATIVE,
        state_rows_per_request: 8,
        draft_cursor_lag: Some(0),
        pending_token: None,
        inputs: abi6_inputs.clone(),
    };

    let build_serving_with_narrow_lanes = |narrow_lanes: usize| -> Serving {
        let contract = ParallelismContract::dp_ep(
            4,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpExpertLayout::Interleaved,
            false,
        )
        .expect("dp4-ep4")
        .with_dp_ep_narrow_lanes(narrow_lanes)
        .expect("narrow lanes");
        let world = crate::rank_group::RankWorld::with_gate_timeout(
            vec![0, 1, 2, 3],
            std::time::Duration::from_secs(5),
        )
        .expect("4-rank world");
        world
            .install_parallelism(contract)
            .expect("install parallelism");

        let mut serving = replay_serving(false, &[], false);
        serving.world = true;
        serving.test_world = Some(world);
        serving.mtp = true;
        serving.mtp_split_enabled = true;
        serving.contracts.model.version = 6;
        serving.contracts.model.vocabulary = 129_280;
        serving.contracts.model.cache = ember_core::contract::CacheContract {
            page_tokens: 128,
            page_tables: vec![ember_core::contract::PageTableView {
                buffer: "page_tables".into(),
                page_offset: 0,
            }],
            regions: 1,
        };

        let unreachable_n32 = [
            "narrow-packed-verify32x16-drafts5-tokens512",
            "narrow-packed-verify32x16-drafts5-tokens192",
            "narrow-packed-verify32x16-drafts5-tokens128",
            "narrow-packed-verify32x16-drafts5-tokens96",
            "narrow-packed-verify32x16-drafts5-tokens64",
            "narrow-speculative32x1",
            "narrow-packed-proposal32x6-drafts5",
        ];
        let reachable_n16_n24 = [
            "narrow-packed-verify16x16-drafts5-tokens256",
            "narrow-packed-proposal16x6-drafts5",
            "narrow-speculative16x1",
            "narrow-packed-verify24x16-drafts5-tokens256",
            "narrow-packed-proposal24x6-drafts5",
            "narrow-speculative24x1",
        ];
        let cp4_spec = [
            "cp4_packed-proposal4x6-drafts5",
            "cp4_packed-verify4x16-drafts5-tokens64",
        ];
        let wide_spec = [
            "packed-verify256x16-drafts5-tokens512",
            "packed-proposal256x6-drafts5",
            "speculative256x1",
        ];

        let mut graphs = vec![
            transfer_graph("prefill4096", kind::PREFILL),
            transfer_graph("narrow-prefill4096", kind::PREFILL),
            transfer_graph("narrow-terminal_prefill4096", kind::TERMINAL_PREFILL),
            transfer_graph(
                "narrow-packed-terminal-prefill-b16-w1024-p4096",
                kind::TERMINAL_PREFILL,
            ),
            transfer_graph("narrow-resume16", kind::RESUME),
            transfer_graph("narrow-resume24", kind::RESUME),
            transfer_graph("narrow-resume32", kind::RESUME),
            transfer_graph("resume256", kind::RESUME),
        ];
        for name in unreachable_n32
            .into_iter()
            .chain(reachable_n16_n24)
            .chain(cp4_spec)
            .chain(wide_spec)
        {
            graphs.push(mk_spec(name));
        }

        serving.contracts.model.graphs = graphs;
        let narrow_cat =
            match crate::mtp_serve::SpeculativeCatalog::classify_narrow(&serving.contracts.model) {
                crate::mtp_serve::PackageEligibility::Eligible(cat) => cat,
                other => panic!("expected narrow catalog eligible, got {other:?}"),
            };
        let wide_cat =
            match crate::mtp_serve::SpeculativeCatalog::classify(&serving.contracts.model) {
                crate::mtp_serve::PackageEligibility::Eligible(cat) => cat,
                other => panic!("expected wide catalog eligible, got {other:?}"),
            };
        let cp_cat = match crate::mtp_serve::SpeculativeCatalog::classify_cp_decode(
            &serving.contracts.model,
            4,
        ) {
            crate::mtp_serve::PackageEligibility::Eligible(cat) => cat,
            other => panic!("expected cp4 catalog eligible, got {other:?}"),
        };
        serving.narrow_mtp_catalog = Some(narrow_cat);
        serving.mtp_catalog = Some(wide_cat);
        serving.cp_decode_mtp_catalog = Some(cp_cat);
        serving
    };

    // On DP4-EP4 `n32`, `DualModePolicy::from_contract` caps `leave_above_lanes = 16`,
    // so all 8 `narrow-*32*` (and `narrow-*24*`) graphs are pruned from the boot seed
    // plan while `narrow-*16*`, `narrow-prefill*`, `cp4_*`, and wide graphs remain.
    let n32_serving = build_serving_with_narrow_lanes(32);
    let n32_names: std::collections::BTreeSet<String> = n32_serving
        .catalogue_seed_plan()
        .into_iter()
        .map(|s| s.name)
        .collect();
    for pruned in [
        "narrow-packed-verify32x16-drafts5-tokens512",
        "narrow-packed-verify32x16-drafts5-tokens192",
        "narrow-packed-verify32x16-drafts5-tokens128",
        "narrow-packed-verify32x16-drafts5-tokens96",
        "narrow-packed-verify32x16-drafts5-tokens64",
        "narrow-speculative32x1",
        "narrow-packed-proposal32x6-drafts5",
        "narrow-resume32",
    ] {
        assert!(
            !n32_names.contains(pruned),
            "unreachable {pruned} must be pruned on DP4-EP4 n32 (leave_above_lanes=16)"
        );
    }
    for kept in [
        "narrow-packed-verify16x16-drafts5-tokens256",
        "narrow-packed-proposal16x6-drafts5",
        "narrow-speculative16x1",
        "narrow-resume16",
        "narrow-prefill4096",
        "narrow-terminal_prefill4096",
        "narrow-packed-terminal-prefill-b16-w1024-p4096",
        "cp4_packed-verify4x16-drafts5-tokens64",
        "packed-verify256x16-drafts5-tokens512",
        "resume256",
    ] {
        assert!(
            n32_names.contains(kept),
            "reachable {kept} must remain in catalogue_seed_plan on DP4-EP4 n32"
        );
    }

    // On DP4-EP4 `n24`, `DualModePolicy::from_contract` preserves `leave_above_lanes = 24`,
    // so `narrow-*24*` graphs stay seeded while `narrow-*32*` stay pruned.
    let n24_serving = build_serving_with_narrow_lanes(24);
    let n24_names: std::collections::BTreeSet<String> = n24_serving
        .catalogue_seed_plan()
        .into_iter()
        .map(|s| s.name)
        .collect();
    for kept_24 in [
        "narrow-packed-verify24x16-drafts5-tokens256",
        "narrow-packed-proposal24x6-drafts5",
        "narrow-speculative24x1",
        "narrow-resume24",
    ] {
        assert!(
            n24_names.contains(kept_24),
            "reachable {kept_24} must remain on DP4-EP4 n24 (leave_above_lanes=24)"
        );
    }
    assert!(!n24_names.contains("narrow-resume32"));
}
