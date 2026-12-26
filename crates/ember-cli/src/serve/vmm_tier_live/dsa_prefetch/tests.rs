use anyhow::{bail, Result};
use ember_core::{KvHygiene, PageAllocPolicy, PagePool, PageTier};

use super::super::{
    append_vmm_metrics_json_fields, append_vmm_metrics_text, insert_vmm_metrics_json,
};
use super::*;
use crate::session::vmm_controller::{
    auto_dsa_staging_ring_pages, VmmTierRuntime, VmmTierRuntimeConfig,
};
use crate::session::vmm_migrate::{DsaPrefetchConfig, VmmCopyBackend};
use crate::session::vmm_tier::VmmPlaneDescriptor;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamOp {
    Copy(u64),
    EventRecord(u64, u64),
    StreamWait(u64, u64),
    StreamSync(u64),
}

#[derive(Default)]
struct RecordingCopyBackend {
    next_event: u64,
    copies: Vec<(u64, u64, u64, usize)>,
    waits: Vec<(u64, u64)>,
    records: Vec<(u64, u64)>,
    ops: Vec<StreamOp>,
    stream_syncs: Vec<u64>,
    event_ready: bool,
    fail_on_copy_index: Option<usize>,
}

impl RecordingCopyBackend {
    fn new() -> Self {
        Self {
            next_event: 100,
            event_ready: true,
            ..Self::default()
        }
    }
}

impl VmmCopyBackend for RecordingCopyBackend {
    fn copy_dtod_async(
        &mut self,
        stream: u64,
        dst_va: u64,
        src_va: u64,
        bytes: usize,
    ) -> Result<()> {
        if self.fail_on_copy_index == Some(self.copies.len()) {
            bail!("injected DMA copy failure at op {}", self.copies.len());
        }
        self.copies.push((stream, dst_va, src_va, bytes));
        self.ops.push(StreamOp::Copy(stream));
        Ok(())
    }

    fn event_create_disable_timing(&mut self) -> Result<u64> {
        self.next_event += 1;
        Ok(self.next_event)
    }

    fn event_record(&mut self, event: u64, stream: u64) -> Result<()> {
        self.records.push((event, stream));
        self.ops.push(StreamOp::EventRecord(event, stream));
        Ok(())
    }

    fn event_query(&mut self, _event: u64) -> Result<bool> {
        Ok(self.event_ready)
    }

    fn event_sync(&mut self, _event: u64) -> Result<()> {
        Ok(())
    }

    fn event_destroy(&mut self, _event: u64) -> Result<()> {
        Ok(())
    }

    fn stream_wait_event(&mut self, stream: u64, event: u64) -> Result<()> {
        self.waits.push((stream, event));
        self.ops.push(StreamOp::StreamWait(stream, event));
        Ok(())
    }

    fn stream_sync(&mut self, stream: u64) -> Result<()> {
        self.stream_syncs.push(stream);
        self.ops.push(StreamOp::StreamSync(stream));
        Ok(())
    }
}

fn mock_dsv41_planes(vram_pages: u64, host_pages: u64) -> Vec<VmmPlaneDescriptor> {
    let total = vram_pages + host_pages;
    vec![
        // Latent plane (migrated / staged over PCIe).
        VmmPlaneDescriptor {
            name: "cache.layer0.latent".to_owned(),
            va: 0x1_0000_0000,
            page_bytes: 4_096,
            total_pages: total,
            pinned_in_vram: false,
            vmm_vram_bytes: vram_pages * 4_096,
            vmm_host_chunk_bytes: host_pages * 4_096,
        },
        // Pinned DSA index plane (stays 100% in GDDR7; 0 B PCIe transfer!).
        VmmPlaneDescriptor {
            name: "cache.layer0.index_page".to_owned(),
            va: 0x2_0000_0000,
            page_bytes: 2_048,
            total_pages: total,
            pinned_in_vram: true,
            vmm_vram_bytes: 0,
            vmm_host_chunk_bytes: 0,
        },
    ]
}

fn build_runtime(
    vram_pages: usize,
    host_pages: usize,
    staging_ring_pages: usize,
    prefetch: DsaPrefetchConfig,
) -> (PagePool, VmmTierRuntime) {
    let pool = PagePool::with_tiers(
        vram_pages,
        host_pages,
        KvHygiene::ReuseAsync,
        PageAllocPolicy::Buddy,
    );
    let cfg = VmmTierRuntimeConfig {
        staging_ring_pages,
        prefetch,
        ..VmmTierRuntimeConfig::default()
    };
    let planes = mock_dsv41_planes(vram_pages as u64, host_pages as u64);
    let rt = VmmTierRuntime::new_mock(
        planes,
        vram_pages as u64,
        host_pages as u64,
        0xC091,
        Some(&pool),
        cfg,
    )
    .expect("build mock VmmTierRuntime");
    (pool, rt)
}

#[test]
fn auto_staging_ring_sizing_scales_safely_and_disables_small_pools() {
    assert_eq!(auto_dsa_staging_ring_pages(80_539, 0), 0);
    assert_eq!(auto_dsa_staging_ring_pages(256, 1_024), 0);
    assert_eq!(auto_dsa_staging_ring_pages(2_048, 32), 0);
    // Small production pool: clamped to min 64 pages.
    assert_eq!(auto_dsa_staging_ring_pages(1_024, 2_048), 64);
    // Mid-size pool: 1% of 20,000 = 200 pages.
    assert_eq!(auto_dsa_staging_ring_pages(20_000, 50_000), 200);
    // RTX PRO 6000 production geometry (80,539 GDDR7 + 272,839 Host-VMM): capped at 512 pages.
    assert_eq!(auto_dsa_staging_ring_pages(80_539, 272_839), 512);
    // Never exceeds host_vmm_pages.
    assert_eq!(auto_dsa_staging_ring_pages(80_539, 100), 100);
}

#[test]
fn shared_prefix_and_interactive_lanes_outrank_cold_background_pages() {
    let mut prefetcher = DsaWavePrefetcher::new(DsaWavePrefetchPolicy {
        sink_pages: 1,
        recent_tail_pages: 2,
        max_dsa_topk_pages_per_lane: 4,
        max_candidates_per_wave: 4,
        interactive_weight_boost: 4,
    });
    let vram_boundary = 64u64;

    // Interactive lane has explicit DSA top-k hit on 105 and recency tail 106.
    // Three background lanes all share Host-VMM prefix sink page 90.
    // One background lane has unshared cold recency page 120.
    let lanes = [
        DsaLanePrefetchInput {
            lane_uid: 1,
            is_interactive: true,
            kv_pages: &[0, 1, 106],
            dsa_selected_pages: &[105],
        },
        DsaLanePrefetchInput {
            lane_uid: 2,
            is_interactive: false,
            kv_pages: &[90, 91, 92, 120],
            dsa_selected_pages: &[],
        },
        DsaLanePrefetchInput {
            lane_uid: 3,
            is_interactive: false,
            kv_pages: &[90, 93, 94],
            dsa_selected_pages: &[],
        },
        DsaLanePrefetchInput {
            lane_uid: 4,
            is_interactive: false,
            kv_pages: &[90, 95, 96],
            dsa_selected_pages: &[],
        },
    ];

    let (selected, unique_host) = prefetcher.collect_wave_candidates(vram_boundary, &lanes);
    // Middle interior page 91 is never scanned, and shared sink page 90 is
    // counted once across all 3 background lanes -> 9 unique candidates.
    assert_eq!(unique_host, 9);
    assert_eq!(selected.len(), 4);
    // Rank #1: interactive DSA top-k hit (64 * 4 = 256).
    assert_eq!(selected[0], 105);
    // Rank #2: interactive recency tail ((24 + 2) * 4 = 104).
    assert_eq!(selected[1], 106);
    // Rank #3: shared sink page 90 referenced by 3 lanes (16 * 3 = 48) beats single-lane pages.
    assert_eq!(selected[2], 90);
    // VRAM pages (< 64) are strictly excluded.
    assert!(selected.iter().all(|&pid| pid >= vram_boundary));
    assert_eq!(prefetcher.candidate_score_and_refs(90), Some((48, 3)));
    // Middle interior page 91 was skipped without full-table scanning.
    assert_eq!(prefetcher.candidate_score_and_refs(91), None);
}

#[test]
fn wave_prefetch_stages_latent_only_fences_compute_stream_and_remaps_page_table() {
    let (pool, mut rt) = build_runtime(64, 128, 8, DsaPrefetchConfig::default());
    let mut prefetcher = DsaWavePrefetcher::default();
    let mut backend = RecordingCopyBackend::new();

    let logical_pages = [0u64, 5, 64, 65, 90, 91];
    let lanes = [DsaLanePrefetchInput {
        lane_uid: 11,
        is_interactive: true,
        kv_pages: &logical_pages,
        dsa_selected_pages: &[64, 90],
    }];

    let compute_stream = 0x5555u64;
    let out = prefetcher
        .step_wave_prefetch(&mut rt, &lanes, Some(compute_stream), &mut backend)
        .expect("step_wave_prefetch succeeds");

    assert!(out.active);
    assert_eq!(out.step_id, 1);
    assert_eq!(out.staged_pages, 4);
    assert_eq!(out.staging_ring_hits, 0);
    // Only the non-pinned latent plane (4,096 B/page) is copied; index_page = 0 B!
    assert_eq!(out.pcie_prefetch_bytes, 4 * 4_096);
    assert!(!backend.copies.is_empty());
    assert!(backend.copies.iter().all(|c| c.0 == 0xC091));
    // Compute stream ordered behind copy event with zero host sync.
    assert_eq!(backend.waits.len(), 1);
    assert_eq!(backend.waits[0].0, compute_stream);
    assert!(backend.stream_syncs.is_empty());
    assert_eq!(rt.staging_ring_resident_count(), 4);

    // Remap logical page table: all 4 Host-VMM pages redirect onto GDDR7 staging pages (< 64)!
    let mut staged = Vec::new();
    let (vram_direct, remapped, unremapped) =
        prefetcher.remap_page_table_into(&rt, &logical_pages, &mut staged);
    assert_eq!((vram_direct, remapped, unremapped), (2, 4, 0));
    assert_eq!(staged.len(), logical_pages.len());
    assert!(staged.iter().all(|&pid| pid < 64));

    // Record wave completion on compute_stream so unreferenced pages can retire immediately.
    let compute_ev = prefetcher
        .record_compute_wave_fence(&mut rt, compute_stream, &mut backend)
        .expect("record_compute_wave_fence succeeds")
        .expect("event recorded");
    assert!(backend.records.contains(&(compute_ev, compute_stream)));

    // Releasing finished lanes' unreferenced pages frees their staging slots cleanly.
    let (freed, deferred) = prefetcher
        .on_lanes_finished(&mut rt, &pool, &[64, 90], &mut backend)
        .expect("on_lanes_finished succeeds");
    assert_eq!((freed, deferred), (2, 0));
    assert_eq!(rt.staging_ring_resident_count(), 2);
    assert_eq!(prefetcher.stats().total_invalidated_pages, 2);
}

#[test]
fn repeated_dsa_hits_hit_staging_ring_at_zero_pcie_and_trigger_permanent_promotion_candidates() {
    let prefetch_cfg = DsaPrefetchConfig {
        promote_hit_streak: 3,
        ..DsaPrefetchConfig::default()
    };
    let (_pool, mut rt) = build_runtime(64, 128, 8, prefetch_cfg);
    let mut prefetcher = DsaWavePrefetcher::default();
    let mut backend = RecordingCopyBackend::new();

    let lanes = [DsaLanePrefetchInput {
        lane_uid: 7,
        is_interactive: false,
        kv_pages: &[0, 70, 71],
        dsa_selected_pages: &[70],
    }];

    // Step 1: cold miss -> stages 70 and 71 over PCIe.
    let r1 = prefetcher
        .step_wave_prefetch(&mut rt, &lanes, Some(99), &mut backend)
        .unwrap();
    assert_eq!(r1.staged_pages, 2);
    assert_eq!(r1.staging_ring_hits, 0);
    assert!(r1.promote_candidates.is_empty());
    let copies_after_r1 = backend.copies.len();

    // Step 2: 100% staging ring hit -> 0 B PCIe, 0 new copies, streak = 2.
    let r2 = prefetcher
        .step_wave_prefetch(&mut rt, &lanes, Some(99), &mut backend)
        .unwrap();
    assert_eq!(r2.staged_pages, 0);
    assert_eq!(r2.staging_ring_hits, 2);
    assert_eq!(r2.pcie_prefetch_bytes, 0);
    assert_eq!(backend.copies.len(), copies_after_r1);
    assert_eq!(rt.staged_hit_streak(70), 2);
    assert!(r2.promote_candidates.is_empty());

    // Step 3: streak hits 3 -> both persistently hot Host-VMM pages flagged for permanent promotion!
    let r3 = prefetcher
        .step_wave_prefetch(&mut rt, &lanes, Some(99), &mut backend)
        .unwrap();
    assert_eq!(r3.staged_pages, 0);
    assert_eq!(r3.staging_ring_hits, 2);
    assert_eq!(r3.promote_candidates, vec![70, 71]);
    assert_eq!(prefetcher.stats().total_promote_signals, 2);
}

#[test]
fn pcie_budget_cap_bounds_per_step_transfer_and_rolls_back_cleanly_on_dma_error() {
    // Tight budget: 1 us @ 10 GB/s = 10,000 bytes -> fits at most 2 latent pages (8,192 B).
    let tight_cfg = DsaPrefetchConfig {
        max_prefetch_us: 1,
        pcie_bw_gb_s: 10.0,
        promote_hit_streak: 4,
    };
    let (_pool, mut rt) = build_runtime(64, 128, 8, tight_cfg);
    let mut prefetcher = DsaWavePrefetcher::default();
    let mut backend = RecordingCopyBackend::new();

    let lanes = [DsaLanePrefetchInput {
        lane_uid: 22,
        is_interactive: true,
        kv_pages: &[80, 81, 82, 83],
        dsa_selected_pages: &[80, 81, 82, 83],
    }];

    let out = prefetcher
        .step_wave_prefetch(&mut rt, &lanes, Some(77), &mut backend)
        .unwrap();
    assert_eq!(out.staged_pages, 2);
    assert_eq!(out.skipped_over_budget_pages, 2);
    assert_eq!(out.pcie_prefetch_bytes, 2 * 4_096);

    // Inject DMA error on next wave targeting pages 90, 91: ring must roll back cleanly!
    backend.fail_on_copy_index = Some(backend.copies.len());
    let fail_lanes = [DsaLanePrefetchInput {
        lane_uid: 23,
        is_interactive: false,
        kv_pages: &[90, 91],
        dsa_selected_pages: &[90, 91],
    }];
    let err = prefetcher.step_wave_prefetch(&mut rt, &fail_lanes, Some(77), &mut backend);
    assert!(err.is_err());
    assert!(rt.lookup_staged_vram_page(90).is_none());
    assert!(rt.lookup_staged_vram_page(91).is_none());
    assert_eq!(rt.metrics().snapshot().dsa_prefetch_failures, 1);
}

#[test]
fn metrics_export_emits_dsa_series_when_active_and_stays_silent_when_idle() {
    let (_pool, mut rt) = build_runtime(64, 128, 8, DsaPrefetchConfig::default());
    let idle_snap = rt.metrics().snapshot();
    assert!(!idle_snap.has_dsa_activity());

    let mut idle_prom = String::new();
    append_vmm_metrics_text(&mut idle_prom, idle_snap);
    assert!(!idle_prom.contains("ember_vmm_tier_dsa_"));

    let mut idle_json = String::from("{");
    append_vmm_metrics_json_fields(&mut idle_json, false, idle_snap);
    idle_json.push('}');
    assert!(!idle_json.contains("ember_vmm_tier_dsa_"));

    // Run one prefetch pass so DSA counters become non-zero.
    let mut prefetcher = DsaWavePrefetcher::default();
    let mut backend = RecordingCopyBackend::new();
    let lanes = [DsaLanePrefetchInput {
        lane_uid: 3,
        is_interactive: false,
        kv_pages: &[1, 75, 76],
        dsa_selected_pages: &[75],
    }];
    prefetcher
        .step_wave_prefetch(&mut rt, &lanes, Some(5), &mut backend)
        .unwrap();

    let active_snap = rt.metrics().snapshot();
    assert!(active_snap.has_dsa_activity());
    assert_eq!(active_snap.dsa_staged_pages, 2);

    let mut prom = String::new();
    append_vmm_metrics_text(&mut prom, active_snap);
    assert!(prom.contains("ember_vmm_tier_dsa_staged_pages_total 2\n"));
    assert!(prom.contains("ember_vmm_tier_dsa_prefetch_pcie_bytes_total 8192\n"));

    let mut json_str = String::from("{");
    append_vmm_metrics_json_fields(&mut json_str, false, active_snap);
    json_str.push('}');
    let parsed: serde_json::Value = serde_json::from_str(&json_str).expect("valid metrics JSON");
    assert_eq!(parsed["ember_vmm_tier_dsa_staged_pages_total"], 2);
    assert_eq!(parsed["ember_vmm_tier_dsa_prefetch_pcie_bytes_total"], 8192);

    let mut val = serde_json::json!({});
    insert_vmm_metrics_json(&mut val, active_snap);
    assert_eq!(val["ember_vmm_tier_dsa_staged_pages_total"], 2);
    assert_eq!(
        val["ember_vmm_tier_dsa_dense_reload_bytes_avoided_total"],
        0
    );
}

#[test]
fn reverse_hazard_fence_orders_copy_stream_after_prior_compute_wave_before_eviction() {
    // Tiny 2-slot ring so Wave 2 and Wave 3 must evict Wave 1/Wave 2 slots.
    let (_pool, mut rt) = build_runtime(64, 128, 2, DsaPrefetchConfig::default());
    let mut prefetcher = DsaWavePrefetcher::default();
    let mut backend = RecordingCopyBackend::new();
    let copy_stream = 0xC091u64;
    let compute_stream = 0x7777u64;

    // Wave 1: stages 64, 65 into slots S0, S1; orders compute_stream behind copy_ev1.
    let w1 = [DsaLanePrefetchInput {
        lane_uid: 1,
        is_interactive: true,
        kv_pages: &[64, 65],
        dsa_selected_pages: &[],
    }];
    let o1 = prefetcher
        .step_wave_prefetch(&mut rt, &w1, Some(compute_stream), &mut backend)
        .unwrap();
    assert_eq!(o1.staged_pages, 2);

    // Explicit post-wave fence on compute_stream.
    let compute_ev = prefetcher
        .record_compute_wave_fence(&mut rt, compute_stream, &mut backend)
        .unwrap()
        .expect("compute_done_event recorded");
    let ops_before_w2 = backend.ops.len();

    // Wave 2: stages 66, 67, evicting BOTH slots S0 and S1.
    let w2 = [DsaLanePrefetchInput {
        lane_uid: 1,
        is_interactive: true,
        kv_pages: &[66, 67],
        dsa_selected_pages: &[],
    }];
    let o2 = prefetcher
        .step_wave_prefetch(&mut rt, &w2, Some(compute_stream), &mut backend)
        .unwrap();
    assert_eq!(o2.staged_pages, 2);
    let w2_ops = &backend.ops[ops_before_w2..];
    let reverse_wait_idx = w2_ops
        .iter()
        .position(|&op| op == StreamOp::StreamWait(copy_stream, compute_ev))
        .expect("Wave 2 must fence copy_stream behind Wave 1 compute_done_event");
    let first_copy_idx = w2_ops
        .iter()
        .position(|&op| op == StreamOp::Copy(copy_stream))
        .expect("Wave 2 must issue copies on copy_stream");
    let forward_wait_idx = w2_ops
        .iter()
        .position(|&op| matches!(op, StreamOp::StreamWait(s, _) if s == compute_stream))
        .expect("Wave 2 must fence compute_stream behind copy_event");
    assert!(
        reverse_wait_idx < first_copy_idx && first_copy_idx < forward_wait_idx,
        "exact GPU barrier order violated: {w2_ops:?}"
    );
    assert!(backend.stream_syncs.is_empty());

    // Wave 3 WITHOUT explicit record_compute_wave_fence: runtime automatically
    // records compute_done_event on prev compute_stream and fences copy_stream!
    let ops_before_w3 = backend.ops.len();
    let w3 = [DsaLanePrefetchInput {
        lane_uid: 1,
        is_interactive: true,
        kv_pages: &[68, 69],
        dsa_selected_pages: &[],
    }];
    let o3 = prefetcher
        .step_wave_prefetch(&mut rt, &w3, Some(compute_stream), &mut backend)
        .unwrap();
    assert_eq!(o3.staged_pages, 2);
    let w3_ops = &backend.ops[ops_before_w3..];
    let rec_idx = w3_ops
        .iter()
        .position(|&op| op == StreamOp::EventRecord(compute_ev, compute_stream))
        .expect("Wave 3 must auto-record compute_done_event on exposed compute_stream");
    let wait_idx = w3_ops
        .iter()
        .position(|&op| op == StreamOp::StreamWait(copy_stream, compute_ev))
        .expect("Wave 3 must fence copy_stream behind auto-recorded compute_done_event");
    let copy_idx = w3_ops
        .iter()
        .position(|&op| op == StreamOp::Copy(copy_stream))
        .expect("Wave 3 must copy on copy_stream");
    assert!(
        rec_idx < wait_idx && wait_idx < copy_idx,
        "implicit reverse fence order violated: {w3_ops:?}"
    );
    assert!(backend.stream_syncs.is_empty());
}

#[test]
fn bounded_window_scan_deduplicates_per_lane_and_avoids_batch_inflated_dense_bytes() {
    let (_pool, mut rt) = build_runtime(64, 1_536, 16, DsaPrefetchConfig::default());
    let mut prefetcher = DsaWavePrefetcher::default();
    let mut backend = RecordingCopyBackend::new();

    // Build a 1,024-page KV table whose sink [0..2] are shared Host-VMM pages 90, 91,
    // whose middle [2..1016] are 1,014 interior Host-VMM pages (must NOT be scanned),
    // and whose tail [1016..1024] are VRAM pages (< 64).
    let mut kv_table = vec![0u64; 1_024];
    kv_table[0] = 90;
    kv_table[1] = 91;
    for (idx, slot) in kv_table[2..1_016].iter_mut().enumerate() {
        *slot = 200 + idx as u64;
    }
    for (idx, slot) in kv_table[1_016..1_024].iter_mut().enumerate() {
        *slot = idx as u64;
    }
    // Duplicate page 90 across sink AND multiple repeated DSA top-k entries in each lane.
    let dup_topk = [90u64, 90, 91, 90];
    let lanes: Vec<DsaLanePrefetchInput<'_>> = (0..64u64)
        .map(|uid| DsaLanePrefetchInput {
            lane_uid: uid,
            is_interactive: false,
            kv_pages: &kv_table,
            dsa_selected_pages: &dup_topk,
        })
        .collect();

    // Wave 1: cold miss on the 2 unique shared Host-VMM candidates (90, 91).
    let o1 = prefetcher
        .step_wave_prefetch(&mut rt, &lanes, Some(0x99), &mut backend)
        .unwrap();
    assert_eq!(o1.unique_host_vmm_candidates, 2);
    assert_eq!(o1.submitted_candidates, 2);
    assert_eq!(o1.staged_pages, 2);
    // Exact per-lane deduplication: 64 lanes, NOT 64*4=256 lane_refs or double-scored top-k!
    assert_eq!(
        prefetcher.candidate_score_and_refs(90),
        Some((64 * (SCORE_SINK_PAGE + SCORE_DSA_TOPK), 64))
    );
    assert_eq!(
        prefetcher.candidate_score_and_refs(91),
        Some((64 * (SCORE_SINK_PAGE + SCORE_DSA_TOPK), 64))
    );
    // Interior middle pages were never scanned.
    assert_eq!(prefetcher.candidate_score_and_refs(200), None);
    assert_eq!(o1.dense_reload_bytes_avoided, 0);

    // Wave 2: 100% ring hit across all 64 lanes -> dense_reload_bytes_avoided is
    // strictly 2 * 4,096 B (unique candidates), NEVER 64x inflated!
    let o2 = prefetcher
        .step_wave_prefetch(&mut rt, &lanes, Some(0x99), &mut backend)
        .unwrap();
    assert_eq!(o2.staging_ring_hits, 2);
    assert_eq!(o2.pcie_prefetch_bytes, 0);
    assert_eq!(o2.dense_reload_bytes_avoided, 2 * 4_096);
}

#[test]
fn on_lanes_finished_preserves_shared_pool_pages_and_defers_until_compute_wave_completes() {
    let (pool, mut rt) = build_runtime(64, 128, 8, DsaPrefetchConfig::default());
    let mut prefetcher = DsaWavePrefetcher::default();
    let mut backend = RecordingCopyBackend::new();
    let compute_stream = 0x4242u64;

    // Shared-prefix / CoW Host-VMM lease stays live across sibling lanes;
    // private Host-VMM lease will be dropped when one lane finishes.
    let shared_lease = pool.lease_in_tier(PageTier::HostVmm, 1).unwrap();
    let private_lease = pool.lease_in_tier(PageTier::HostVmm, 1).unwrap();
    let shared_pid = shared_lease.pages()[0];
    let private_pid = private_lease.pages()[0];

    let lanes = [DsaLanePrefetchInput {
        lane_uid: 1,
        is_interactive: true,
        kv_pages: &[shared_pid, private_pid],
        dsa_selected_pages: &[],
    }];
    let o1 = prefetcher
        .step_wave_prefetch(&mut rt, &lanes, Some(compute_stream), &mut backend)
        .unwrap();
    assert_eq!(o1.staged_pages, 2);
    assert_eq!(rt.staging_ring_resident_count(), 2);

    // Lane finishes: its private lease is returned to PagePool (tag == 0),
    // while `shared_lease` remains live for concurrent sibling lanes (tag != 0).
    drop(private_lease);

    // Compute wave is still running on GPU (not yet fenced / not ready).
    backend.event_ready = false;
    let (freed_now, deferred) = prefetcher
        .on_lanes_finished(&mut rt, &pool, &[shared_pid, private_pid], &mut backend)
        .unwrap();
    // Shared page is strictly preserved; unreferenced private page is deferred!
    assert_eq!((freed_now, deferred), (0, 1));
    assert!(
        rt.lookup_staged_vram_page(shared_pid).is_some(),
        "shared Host-VMM page still leased by sibling must stay warm in staging ring"
    );
    assert!(
        rt.lookup_staged_vram_page(private_pid).is_none(),
        "deferred unreferenced page must be hidden from new page-table remaps"
    );
    assert_eq!(
        rt.staging_ring_resident_count(),
        2,
        "physical staging slot must remain protected until compute_stream completes"
    );
    assert_eq!(rt.pending_dsa_invalidations_count(), 1);

    // Record wave completion while GPU is still executing -> poll still holds slot.
    prefetcher
        .record_compute_wave_fence(&mut rt, compute_stream, &mut backend)
        .unwrap();
    assert_eq!(
        prefetcher
            .poll_deferred_invalidations(&mut rt, &mut backend)
            .unwrap(),
        0
    );
    assert_eq!(rt.staging_ring_resident_count(), 2);

    // Once GPU compute wave completes, poll frees ONLY `private_pid` and preserves `shared_pid`.
    backend.event_ready = true;
    assert_eq!(
        prefetcher
            .poll_deferred_invalidations(&mut rt, &mut backend)
            .unwrap(),
        1
    );
    assert_eq!(rt.staging_ring_resident_count(), 1);
    assert_eq!(rt.pending_dsa_invalidations_count(), 0);
    assert!(rt.lookup_staged_vram_page(shared_pid).is_some());
    assert!(rt.lookup_staged_vram_page(private_pid).is_none());

    // Keep shared_lease alive through assertion.
    drop(shared_lease);
}

#[test]
fn tight_pcie_budget_and_ring_capacity_stage_higher_priority_high_pid_interactive_pages_first() {
    // Tight budget: 1 us @ 10 GB/s = 10,000 bytes -> fits at most 2 latent pages (8,192 B).
    let tight_cfg = DsaPrefetchConfig {
        max_prefetch_us: 1,
        pcie_bw_gb_s: 10.0,
        promote_hit_streak: 4,
    };
    let (_pool, mut rt) = build_runtime(64, 192, 8, tight_cfg);
    let mut prefetcher = DsaWavePrefetcher::default();
    let mut backend = RecordingCopyBackend::new();

    // Background lanes hold low-numbered Host-VMM pages (70..73), while the
    // Interactive lane holds high-numbered Host-VMM pages (180 top-k, 181 tail).
    let lanes = [
        DsaLanePrefetchInput {
            lane_uid: 1,
            is_interactive: false,
            kv_pages: &[70, 71, 72, 73],
            dsa_selected_pages: &[],
        },
        DsaLanePrefetchInput {
            lane_uid: 2,
            is_interactive: true,
            kv_pages: &[0, 181],
            dsa_selected_pages: &[180],
        },
    ];

    let out = prefetcher
        .step_wave_prefetch(&mut rt, &lanes, Some(42), &mut backend)
        .unwrap();
    assert_eq!(out.staged_pages, 2);
    assert_eq!(out.skipped_over_budget_pages, 4);
    assert!(
        rt.lookup_staged_vram_page(180).is_some(),
        "Interactive DSA top-k page 180 must be staged despite higher physical page ID"
    );
    assert!(
        rt.lookup_staged_vram_page(181).is_some(),
        "Interactive recency tail page 181 must be staged before low-PID background pages"
    );
    for bg_pid in 70..=73 {
        assert!(
            rt.lookup_staged_vram_page(bg_pid).is_none(),
            "low-priority background page {bg_pid} must not starve Interactive pages"
        );
    }

    // Also verify tight staging-ring capacity (2 slots, generous PCIe budget):
    // Interactive pages 180 and 181 must win both slots over low-PID background pages.
    let (_pool2, mut small_rt) = build_runtime(64, 192, 2, DsaPrefetchConfig::default());
    let mut prefetcher2 = DsaWavePrefetcher::default();
    let mut backend2 = RecordingCopyBackend::new();
    let out2 = prefetcher2
        .step_wave_prefetch(&mut small_rt, &lanes, Some(43), &mut backend2)
        .unwrap();
    assert_eq!(out2.staged_pages, 2);
    assert_eq!(out2.skipped_over_budget_pages, 4);
    assert!(small_rt.lookup_staged_vram_page(180).is_some());
    assert!(small_rt.lookup_staged_vram_page(181).is_some());
    for bg_pid in 70..=73 {
        assert!(small_rt.lookup_staged_vram_page(bg_pid).is_none());
    }
}
