//! Calibrated hardware timing, boot geometry, and speculative yield models
//! for 4x RTX PRO 6000 Blackwell serving DP4-EP4 DSV41 packages (`477b27bd`,
//! Export 1f `c35134c9`, and off-card C1024 / C2048 projections).
//!
//! Every constant here represents hardware / model physics measured on the
//! cards (per-shape CUDA graph device/wall times, prefill bandwidth, Narrow
//! TP4-EP4 step speed, boot VRAM geometry, and speculative draft confidence
//! mixture), NOT scheduler or cache policy outcomes. Scheduler, routing,
//! prefix-cache, eviction, pioneer-gating, reply-backoff, and overflow
//! decisions come exclusively from Ember's live Rust production code.

use crate::mtp_serve::split_depth::SplitLaneInput;

/// Package `477b27bd` wide DP-EP batch buckets (`health-ready.json`).
pub(crate) const WIDE_BATCH_BUCKETS: &[usize] = &[1, 2, 4, 6, 8, 12, 16, 24, 32, 64, 96, 128];

/// Export 1f / Ignition canonical wide DP-EP batch buckets up to `512/rank` (`C2048`).
pub(crate) const CANONICAL_WIDE_BATCH_BUCKETS: &[usize] =
    &[1, 2, 4, 6, 8, 16, 32, 64, 128, 256, 512];

/// Default hardware calibration profile name.
pub(crate) const DEFAULT_HARDWARE_PROFILE: &str = "dsv41-477b27bd-240w";

/// Export 1f (`c35134c9`, 128/rank, 240 W) measured profile name.
pub(crate) const EXPORT1F_240W_PROFILE: &str = "dsv41-export1f-240w";
/// Export 1f (`c35134c9`, 128/rank, 450 W) reference profile name (`c117254` 1.737x scaling).
pub(crate) const EXPORT1F_450W_PROFILE: &str = "dsv41-export1f-450w";
/// C1024 (`256/rank`, 240 W) off-card projection anchored to Export 1f `c35134c9`.
pub(crate) const C1024_240W_PROFILE: &str = "dsv41-c1024-240w";
/// C2048 (`512/rank`, 240 W) off-card projection anchored to Export 1f `c35134c9`.
pub(crate) const C2048_240W_PROFILE: &str = "dsv41-c2048-240w";
/// C2048 (`512/rank`, 450 W) off-card projection (`c117254` 1.737x scaling).
pub(crate) const C2048_450W_PROFILE: &str = "dsv41-c2048-450w";

/// Legacy pre-`#2184` post-graph VRAM reserve margin (`256 MiB`) embedded in
/// historical `base_cache_margin` calibrations (`477b27bd` and `export1f`).
pub(crate) const LEGACY_POST_GRAPH_MARGIN: u64 = 256 << 20;
/// Measured VMM plane-granule rounding allowance (`29 MiB`) above the post-graph
/// reserve margin (`256 MiB + 29 MiB = 285 MiB`).
pub(crate) const VMM_PLANE_GRANULE_MARGIN: u64 = 29 << 20;

/// All supported hardware calibration profile names.
pub(crate) const KNOWN_HARDWARE_PROFILES: &[&str] = &[
    DEFAULT_HARDWARE_PROFILE,
    EXPORT1F_240W_PROFILE,
    EXPORT1F_450W_PROFILE,
    C1024_240W_PROFILE,
    C2048_240W_PROFILE,
    C2048_450W_PROFILE,
];

/// Per-rank bytes reclaimed when dropping the embedded Narrow TP4 catalog (`narrow=0`),
/// matching `dp_ep_narrow_weights_bytes + dp_ep_narrow_collective_bytes` on DSV41 (`1.602 GiB`).
pub(crate) const NARROW_CATALOG_VRAM_BYTES: u64 = 1_720_134_000;

/// Per-rank VRAM added by `--draft-head-quantization mxfp8` (wide-only vs dual-catalog).
pub(crate) const DRAFT_HEAD_MXFP8_WIDE_BYTES: u64 = 708_669_604; // ~0.66 GiB
pub(crate) const DRAFT_HEAD_MXFP8_DUAL_BYTES: u64 = 891_205_714; // ~0.83 GiB

/// Per-rank `SplitProposalStorage.probabilities` + `packed_grammar_mask` byte stride
/// per `(batch_slot, draft_depth)` on DSV41 (`129,280 * 4 + 4,040 * 4 = 533,280 B`).
pub(crate) const SPLIT_STORAGE_BYTES_PER_LANE_DRAFT: u64 = 129_280 * 4 + 4_040 * 4;

/// Host/GPU sync latency saved by `#2181` split-chain midpoint elision
/// (`cuStreamSynchronize` + `proposal_confidence` D2H + world barrier) on
/// settled/single-candidate split waves (microseconds).
pub(crate) const SPLIT_MIDPOINT_ELISION_US: u64 = 800;

/// Which calibrated timing/bucket family a hardware profile uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TimingFamily {
    Legacy477b27bd,
    Export1f,
}

/// Hardware profile describing GPU boot geometry and measured graph timings.
#[derive(Debug, Clone)]
pub(crate) struct HardwareProfile {
    pub(crate) name: &'static str,
    pub(crate) family: TimingFamily,
    pub(crate) world_size: usize,
    pub(crate) default_max_batch: usize,
    pub(crate) default_declared_snapshots: u64,
    pub(crate) default_spec_token_capacity: usize,
    pub(crate) default_split_drafts: usize,
    pub(crate) default_ep_hetero_recv_tokens: usize,
    /// Timing scale factor (`1.0` at 240 W; `0.5757` at 450 W per `c117254`).
    pub(crate) time_scale: f64,
    pub(crate) page_tokens: usize,
    pub(crate) page_bytes: u64,
    pub(crate) row_bytes: u64,
    /// Per-rank free VRAM (bytes) after loading weights + modules + graphs,
    /// before mapping state and KV planes (from `c115117` / `c112814` / Export 1f
    /// `c117176` boot logs).
    pub(crate) post_graph_free_vram: [u64; 4],
    /// Base post-plane VRAM margin held by `map_boot_cache_planes` (~278 MiB).
    pub(crate) base_cache_margin: u64,
    /// Declared host overflow rows floor (`DEFAULT_HOST_OVERFLOW_ROWS = 2560`).
    #[allow(dead_code)]
    pub(crate) host_overflow_rows: i64,
    /// Per-rank active prefill rate at 20k context (tokens / second / rank).
    pub(crate) prefill_tok_per_s_per_rank: f64,
    /// Fixed prefill launch overhead (microseconds) for active (`tokens > 0`) prefill.
    pub(crate) prefill_launch_base_us: f64,
    /// Exact-hit rank-local `resume` launch duration (microseconds) when `tokens == 0`.
    pub(crate) resume_only_dev_us: u64,
    /// Per-lane per-round steady wide host overhead (microseconds, post-#2141).
    pub(crate) steady_host_us_per_lane: f64,
    /// Extra per-round host/barrier overhead when `#2141` steady-wide skip is inactive.
    pub(crate) unskipped_dual_mode_base_us: f64,
    pub(crate) unskipped_dual_mode_us_per_cached: f64,
    /// Host + sync cost for one actually stored reply snapshot row (microseconds).
    pub(crate) reply_store_us: u64,
    /// Host PCIe copy cost per host-overflow demotion or restore (microseconds).
    pub(crate) host_overflow_copy_us: u64,
    /// Context KV-scan cost per lane per 1k cached context tokens (microseconds).
    pub(crate) prefill_kv_scan_us_per_kctx_lane: f64,
}

impl HardwareProfile {
    /// Resolve a calibrated hardware profile by CLI name.
    pub(crate) fn from_name(name: &str) -> anyhow::Result<Self> {
        match name {
            DEFAULT_HARDWARE_PROFILE => Ok(Self::dsv41_477b27bd_240w()),
            EXPORT1F_240W_PROFILE => Ok(Self::dsv41_export1f_240w()),
            EXPORT1F_450W_PROFILE => Ok(Self::dsv41_export1f_450w()),
            C1024_240W_PROFILE => Ok(Self::dsv41_c1024_240w()),
            C2048_240W_PROFILE => Ok(Self::dsv41_c2048_240w()),
            C2048_450W_PROFILE => Ok(Self::dsv41_c2048_450w()),
            other => anyhow::bail!(
                "unknown --hardware-profile {other:?} (known profiles: {})",
                KNOWN_HARDWARE_PROFILES.join(", ")
            ),
        }
    }

    /// Measured 4x RTX PRO 6000 (240 W) profile for package `477b27bd`.
    pub(crate) fn dsv41_477b27bd_240w() -> Self {
        let state_rows: u64 = 1153;
        let row_bytes: u64 = 3_043_840;
        let state_pool_bytes = state_rows * row_bytes;
        let base_cache_margin: u64 = LEGACY_POST_GRAPH_MARGIN + VMM_PLANE_GRANULE_MARGIN; // ~0.278 GiB base headroom
        let page_bytes: u64 = 113_920;
        // Exact pre-plane free VRAM reproducing measured `477b27bd` boot capacities:
        //   pre-#2138  (reserve = 0):                [72_022, 72_611, 72_629, 72_629] -> sum 289,891 (`c112814`)
        //   post-#2138 (reserve = 779,223,040 B):    [65_181, 65_771, 65_789, 65_789] -> sum 262,530 (`c115117` total)
        let r0_free = base_cache_margin + state_pool_bytes + 72_022 * page_bytes;
        let r1_free = base_cache_margin + state_pool_bytes + 72_611 * page_bytes + 16_384;
        let r2_free = base_cache_margin + state_pool_bytes + 72_629 * page_bytes + 16_384;
        let r3_free = base_cache_margin + state_pool_bytes + 72_629 * page_bytes + 16_384;
        Self {
            name: DEFAULT_HARDWARE_PROFILE,
            family: TimingFamily::Legacy477b27bd,
            world_size: 4,
            default_max_batch: 128,
            default_declared_snapshots: 1_024,
            default_spec_token_capacity: 512,
            default_split_drafts: 7,
            default_ep_hetero_recv_tokens: 8_192,
            time_scale: 1.0,
            page_tokens: 128,
            page_bytes,
            row_bytes,
            post_graph_free_vram: [r0_free, r1_free, r2_free, r3_free],
            base_cache_margin,
            host_overflow_rows: 2_560,
            prefill_tok_per_s_per_rank: 16_000.0,
            prefill_launch_base_us: 3_500.0,
            resume_only_dev_us: 480,
            steady_host_us_per_lane: 48.0,
            unskipped_dual_mode_base_us: 1_800.0,
            unskipped_dual_mode_us_per_cached: 7.5,
            reply_store_us: 600,
            host_overflow_copy_us: 350,
            prefill_kv_scan_us_per_kctx_lane: 1_550.0,
        }
    }

    /// Measured 4x RTX PRO 6000 (240 W) profile for Export 1f (`c35134c9`, 128/rank).
    ///
    /// Boot VRAM reproduces Ember `c117176` measured KV pools `[78_344, 78_344, 78_362, 78_362]`
    /// (`313,412` fleet pages) with `1,024` snapshots and `252` device overflow rows.
    pub(crate) fn dsv41_export1f_240w() -> Self {
        let row_bytes: u64 = 3_043_840;
        let state_pool_bytes = 1_153 * row_bytes;
        let base_cache_margin: u64 = LEGACY_POST_GRAPH_MARGIN + VMM_PLANE_GRANULE_MARGIN;
        let reserve: u64 = 256 * row_bytes; // 779,223,040 B (post-#2138 reserve)
        let page_bytes: u64 = 113_920;
        let r01_free = base_cache_margin + reserve + state_pool_bytes + 78_344 * page_bytes;
        let r23_free = base_cache_margin + reserve + state_pool_bytes + 78_362 * page_bytes;
        Self {
            name: EXPORT1F_240W_PROFILE,
            family: TimingFamily::Export1f,
            world_size: 4,
            default_max_batch: 128,
            default_declared_snapshots: 1_024,
            default_spec_token_capacity: 1_024,
            default_split_drafts: 7,
            default_ep_hetero_recv_tokens: 8_192,
            time_scale: 1.0,
            page_tokens: 128,
            page_bytes,
            row_bytes,
            post_graph_free_vram: [r01_free, r01_free, r23_free, r23_free],
            base_cache_margin,
            host_overflow_rows: 2_560,
            prefill_tok_per_s_per_rank: 17_500.0,
            prefill_launch_base_us: 3_200.0,
            resume_only_dev_us: 450,
            steady_host_us_per_lane: 44.0,
            unskipped_dual_mode_base_us: 1_800.0,
            unskipped_dual_mode_us_per_cached: 7.5,
            reply_store_us: 600,
            host_overflow_copy_us: 350,
            prefill_kv_scan_us_per_kctx_lane: 1_450.0,
        }
    }

    /// Export 1f (`c35134c9`) 450 W reference profile (`116.82 / 202.93 = 0.5757` round scale).
    pub(crate) fn dsv41_export1f_450w() -> Self {
        let mut p = Self::dsv41_export1f_240w();
        p.name = EXPORT1F_450W_PROFILE;
        p.time_scale = 116.82 / 202.93;
        p.prefill_tok_per_s_per_rank /= p.time_scale;
        p.prefill_kv_scan_us_per_kctx_lane *= p.time_scale;
        p
    }

    /// Off-card C1024 (`256/rank`, `cap=2048`, `h=12288`, `snapshots=2048`, 240 W) profile.
    ///
    /// Subtracts the exact `ignition` planner fixed weight/split-storage/draft-EP delta
    /// (`+0.535 GiB` = `574,451,712 B`) plus `+32 MiB` extra `B=256` graph executables from
    /// Export 1f's measured `post_graph_free_vram`; live state rows (`257`) and snapshots are
    /// deducted dynamically inside [`Self::rank_boot_capacity_for`].
    pub(crate) fn dsv41_c1024_240w() -> Self {
        let mut p = Self::dsv41_export1f_240w();
        let fixed_delta: u64 = 574_451_712 + (32 << 20);
        for free in &mut p.post_graph_free_vram {
            *free = free.saturating_sub(fixed_delta);
        }
        p.name = C1024_240W_PROFILE;
        p.default_max_batch = 256;
        p.default_declared_snapshots = 2_048;
        p.default_spec_token_capacity = 2_048;
        p.default_ep_hetero_recv_tokens = 12_288;
        p
    }

    /// Off-card C2048 (`512/rank`, `cap=2048`, `h=12288`, `snapshots=1826`, 240 W) profile.
    ///
    /// Subtracts the exact `ignition` planner fixed weight/split-storage/draft-EP delta
    /// (`79.368 - 77.762 = +1.606 GiB` = `1,724,429,312 B`) plus `+80 MiB` extra `B=256/512`
    /// graph executables from Export 1f's measured `post_graph_free_vram`.
    pub(crate) fn dsv41_c2048_240w() -> Self {
        let mut p = Self::dsv41_export1f_240w();
        let fixed_delta: u64 = 1_724_429_312 + (80 << 20);
        for free in &mut p.post_graph_free_vram {
            *free = free.saturating_sub(fixed_delta);
        }
        p.name = C2048_240W_PROFILE;
        p.default_max_batch = 512;
        p.default_declared_snapshots = 1_826;
        p.default_spec_token_capacity = 2_048;
        p.default_ep_hetero_recv_tokens = 12_288;
        p
    }

    /// Off-card C2048 (`512/rank`) 450 W reference projection.
    pub(crate) fn dsv41_c2048_450w() -> Self {
        let mut p = Self::dsv41_c2048_240w();
        p.name = C2048_450W_PROFILE;
        p.time_scale = 116.82 / 202.93;
        p.prefill_tok_per_s_per_rank /= p.time_scale;
        p.prefill_kv_scan_us_per_kctx_lane *= p.time_scale;
        p
    }

    /// Wide batch buckets supported by this profile up to `max_batch`.
    pub(crate) fn wide_batch_buckets(&self, max_batch: usize) -> Vec<usize> {
        let base = match self.family {
            TimingFamily::Legacy477b27bd => WIDE_BATCH_BUCKETS,
            TimingFamily::Export1f => CANONICAL_WIDE_BATCH_BUCKETS,
        };
        let mut out: Vec<usize> = base.iter().copied().filter(|&b| b <= max_batch).collect();
        if out.is_empty() {
            out.push(max_batch.max(1));
        }
        out
    }

    /// Smallest wide batch bucket `>= lanes` capped to `max_batch`.
    pub(crate) fn cover_wide_batch(&self, lanes: usize, max_batch: usize) -> usize {
        let base = match self.family {
            TimingFamily::Legacy477b27bd => WIDE_BATCH_BUCKETS,
            TimingFamily::Export1f => CANONICAL_WIDE_BATCH_BUCKETS,
        };
        let want = lanes.max(1);
        base.iter()
            .copied()
            .filter(|&b| b <= max_batch)
            .find(|&b| b >= want)
            .unwrap_or_else(|| {
                base.iter()
                    .copied()
                    .rfind(|&b| b <= max_batch)
                    .unwrap_or(max_batch.max(1))
            })
    }

    /// Signed split-verify `packed` rungs for `batch` given `(token_capacity, split_drafts)`.
    pub(crate) fn wide_verify_packeds_for(
        &self,
        batch: usize,
        token_capacity: usize,
        split_drafts: usize,
    ) -> Vec<usize> {
        if self.family == TimingFamily::Legacy477b27bd && token_capacity == 512 && split_drafts == 7
        {
            return wide_verify_packeds_for_batch(batch).to_vec();
        }
        let raw: &[usize] = match batch {
            1 => &[2, 3, 4, 5, 6, 8, 12, 16],
            2 => &[4, 5, 6, 8, 10, 12, 16, 24, 32],
            4 => &[6, 8, 10, 12, 16, 20, 24, 32, 48, 64],
            6 => &[12, 16, 20, 24, 32, 39, 48, 64, 96],
            8 => &[12, 16, 20, 24, 32, 39, 48, 64, 96, 128],
            12 => &[18, 24, 32, 48, 64, 96, 128, 192],
            16 => &[24, 32, 39, 48, 64, 78, 96, 128, 192, 256],
            24 => &[36, 48, 64, 96, 128, 192, 256, 384],
            32 => &[48, 64, 78, 96, 128, 157, 192, 256, 384, 512],
            64 => &[96, 128, 192, 256, 384, 512, 768, 1_024],
            96 => &[144, 192, 256, 384, 512, 768, 1_024, 1_536],
            128 => &[192, 256, 384, 512, 768, 1_024, 1_536, 2_048],
            256 => &[384, 512, 768, 1_024, 1_536, 2_048, 3_072, 4_096],
            512 => &[768, 1_024, 1_536, 2_048, 3_072, 4_096],
            _ => &[768, 1_024, 1_536, 2_048, 3_072, 4_096],
        };
        let upper = token_capacity.min(batch.saturating_mul(split_drafts.saturating_add(1)));
        let mut out: Vec<usize> = raw.iter().copied().filter(|&p| p <= upper).collect();
        if out.is_empty() {
            out.push(upper.max(batch + 1));
        }
        out
    }

    /// Compute `(kv_pages, device_overflow_rows)` for `rank` using Ember's real
    /// `snapshot_overflow::overflow_device_reserve_bytes` and `overflow_rows`
    /// under the profile's default boot geometry (preserves exact `477b27bd` tests).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn rank_boot_capacity(
        &self,
        rank: usize,
        reserve_overflow_vram: bool,
    ) -> (usize, i64) {
        self.rank_boot_capacity_for(
            rank,
            self.default_max_batch,
            self.default_declared_snapshots,
            reserve_overflow_vram,
            self.default_split_drafts,
            true,
            false,
        )
    }

    /// Compute `(kv_pages, device_overflow_rows)` for `rank` with explicit
    /// `(max_batch, effective_snapshots, split_drafts, has_narrow_catalog, draft_head_mxfp8)`
    /// using legacy pre-`#2184` 256-row device overflow reserve & 256 MiB post-graph margin.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rank_boot_capacity_for(
        &self,
        rank: usize,
        max_batch: usize,
        effective_snapshots: u64,
        reserve_overflow_vram: bool,
        split_drafts: usize,
        has_narrow_catalog: bool,
        draft_head_mxfp8: bool,
    ) -> (usize, i64) {
        self.rank_boot_capacity_with_vram_reclaim(
            rank,
            max_batch,
            effective_snapshots,
            reserve_overflow_vram,
            0,
            false,
            split_drafts,
            has_narrow_catalog,
            draft_head_mxfp8,
        )
    }

    /// Compute `(kv_pages, device_overflow_rows)` for `rank` modeling `#2184`'s
    /// full production boot geometry when enabled:
    /// - `host_rows > 0`: calls [`crate::serve::kv_boot::device_overflow_reserve_bytes_for_boot`]
    ///   and [`crate::serve::kv_boot::device_overflow_rows_for_boot`] so pinned
    ///   host-backed boots reserve `16` GPU device overflow rows (`~46.4 MiB`)
    ///   instead of `256` (`~742 MiB`), returning `~696.7 MiB/GPU` (`~6,412` KV
    ///   pages/GPU) directly to the KV pool.
    /// - `post_graph_margin_reclaim`: models `POST_GRAPH_FREE_MARGIN` trimming
    ///   from legacy `256 MiB` down to [`crate::session::POST_GRAPH_FREE_MARGIN`]
    ///   (`96 MiB`, reclaiming `160 MiB/GPU` = `~1,472` KV pages/GPU while keeping
    ///   the `~29 MiB` VMM plane-granule rounding allowance).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rank_boot_capacity_with_vram_reclaim(
        &self,
        rank: usize,
        max_batch: usize,
        effective_snapshots: u64,
        reserve_overflow_vram: bool,
        host_rows: u64,
        post_graph_margin_reclaim: bool,
        split_drafts: usize,
        has_narrow_catalog: bool,
        draft_head_mxfp8: bool,
    ) -> (usize, i64) {
        let mut free = self.post_graph_free_vram[rank % 4];
        // Reclaim SplitProposalStorage + packed_grammar_mask VRAM when using shallow split drafts.
        if split_drafts < self.default_split_drafts {
            let saved_drafts = (self.default_split_drafts - split_drafts) as u64;
            let saved = saved_drafts
                .saturating_mul(max_batch as u64)
                .saturating_mul(SPLIT_STORAGE_BYTES_PER_LANE_DRAFT);
            free = free.saturating_add(saved);
        }
        // Reclaim narrow catalog weights + TP4 IPC slabs when `--dp-ep-narrow-max-fleet-concurrency 0`.
        if !has_narrow_catalog && self.family == TimingFamily::Export1f {
            free = free.saturating_add(NARROW_CATALOG_VRAM_BYTES);
        }
        // Charge MXFP8 draft-head quantized weights when modeled.
        if draft_head_mxfp8 {
            let cost = if has_narrow_catalog {
                DRAFT_HEAD_MXFP8_DUAL_BYTES
            } else {
                DRAFT_HEAD_MXFP8_WIDE_BYTES
            };
            free = free.saturating_sub(cost);
        }
        let effective_margin = if post_graph_margin_reclaim {
            const {
                assert!(
                    crate::session::POST_GRAPH_FREE_MARGIN <= LEGACY_POST_GRAPH_MARGIN,
                    "session::POST_GRAPH_FREE_MARGIN exceeds LEGACY_POST_GRAPH_MARGIN; recalibrate HardwareProfile::base_cache_margin",
                );
            }
            assert!(
                self.base_cache_margin >= LEGACY_POST_GRAPH_MARGIN,
                "HardwareProfile `{}` base_cache_margin ({}) is below LEGACY_POST_GRAPH_MARGIN ({LEGACY_POST_GRAPH_MARGIN}); recalibrate margin reclaim",
                self.name,
                self.base_cache_margin,
            );
            let granule_allowance = self.base_cache_margin - LEGACY_POST_GRAPH_MARGIN;
            crate::session::POST_GRAPH_FREE_MARGIN + granule_allowance
        } else {
            self.base_cache_margin
        };
        let reserve = if reserve_overflow_vram {
            if host_rows > 0 {
                crate::serve::kv_boot::device_overflow_reserve_bytes_for_boot(
                    true,
                    Some(self.row_bytes),
                    Some(free),
                    effective_margin,
                    host_rows,
                )
            } else {
                crate::serve::snapshot_overflow::overflow_device_reserve_bytes(
                    true,
                    Some(self.row_bytes),
                    Some(free),
                    effective_margin,
                )
            }
        } else {
            0
        };
        let state_rows = 1u64
            .saturating_add(max_batch as u64)
            .saturating_add(effective_snapshots);
        let state_pool_bytes = state_rows.saturating_mul(self.row_bytes);
        let kv_budget = free
            .saturating_sub(effective_margin)
            .saturating_sub(reserve)
            .saturating_sub(state_pool_bytes);
        let kv_pages = (kv_budget / self.page_bytes) as usize;
        let target_dev_rows = crate::serve::kv_boot::device_overflow_rows_for_boot(
            crate::serve::snapshot_overflow::DEFAULT_SNAPSHOT_OVERFLOW_ROWS,
            host_rows,
        );
        let post_plane_room = if reserve_overflow_vram {
            if host_rows > 0 {
                // Production `cache_boot.rs:781-788` allocates up to `target_dev_rows`
                // (16) out of the reserved host-backed device room directly.
                reserve
            } else {
                reserve.saturating_sub(4 * self.row_bytes)
            }
        } else {
            0
        };
        let dev_rows = crate::serve::snapshot_overflow::overflow_rows(
            target_dev_rows,
            self.row_bytes,
            Some(post_plane_room),
        ) as i64;
        (kv_pages.max(16), dev_rows.max(1))
    }

    /// Measured wide split-speculative `(verify_dev_us, total_wall_us)` for
    /// `(batch, packed, split_drafts, draft_head_mxfp8)`.
    pub(crate) fn wide_split_step_us_for(
        &self,
        batch: usize,
        packed: usize,
        split_drafts: usize,
        draft_head_mxfp8: bool,
    ) -> (u64, u64) {
        let (dev_ms, mut prop_ms): (f64, f64) = match self.family {
            TimingFamily::Legacy477b27bd => self.legacy_477b27bd_split_ms(batch, packed),
            TimingFamily::Export1f => self.export1f_split_ms(batch, packed, split_drafts),
        };
        if self.family == TimingFamily::Legacy477b27bd && split_drafts < 7 {
            let base = 2.8;
            prop_ms = base + (prop_ms - base).max(0.0) * (split_drafts as f64 / 7.0);
        }
        if draft_head_mxfp8 {
            // RTX 5090 / SM120 measured BF16 -> MXFP8 draft_head saving (c117260):
            // -4.46 ms at M=896 (B=128, d=7), -8.13 ms at M=1792 (B=256, d=7) -> ~4.75 us/token.
            let draft_tokens = (batch * split_drafts) as f64;
            let saving_ms = 0.00455 * draft_tokens;
            prop_ms = (prop_ms - saving_ms).max(3.5);
        }
        let dev_scaled = dev_ms * self.time_scale;
        let prop_scaled = prop_ms * self.time_scale;
        let dev_us = (dev_scaled * 1_000.0).round() as u64;
        let wall_us = ((dev_scaled + prop_scaled) * 1_000.0).round() as u64;
        (dev_us, wall_us)
    }

    /// Convenience wrapper matching original signature for legacy `477b27bd` callers.
    #[allow(dead_code)]
    pub(crate) fn wide_split_step_us(&self, batch: usize, packed: usize) -> (u64, u64) {
        self.wide_split_step_us_for(batch, packed, self.default_split_drafts, false)
    }

    fn legacy_477b27bd_split_ms(&self, batch: usize, packed: usize) -> (f64, f64) {
        match (batch, packed) {
            (128, 257) => (132.3, 27.5),
            (128, 363) => (159.6, 26.1),
            (128, 512) => (189.3, 27.8),
            (96, 147) => (104.9, 20.8),
            (96, 223) => (125.0, 20.2),
            (96, 338) => (154.1, 20.9),
            (96, 512) => (186.4, 21.5),
            (64, 84) => (80.5, 13.9),
            (64, 109) => (90.2, 13.7),
            (64, 182) => (110.9, 14.4),
            (64, 305) => (142.3, 15.6),
            (64, 395) => (159.3, 15.5),
            (64, 512) => (172.1, 15.5),
            (32, 55) => (66.1, 9.5),
            (32, 92) => (82.5, 9.4),
            (32, 153) => (101.7, 9.7),
            (32, 256) => (113.4, 9.8),
            (24, 42) => (60.7, 7.8),
            (24, 69) => (74.5, 8.0),
            (24, 115) => (88.3, 8.2),
            (24, 192) => (97.1, 8.2),
            (16, 28) => (50.1, 6.5),
            (16, 36) => (56.7, 6.6),
            (16, 47) => (61.8, 6.4),
            (16, 78) => (76.2, 6.6),
            (16, 128) => (79.0, 6.7),
            (12, 21) => (40.9, 5.5),
            (12, 35) => (54.5, 5.4),
            (12, 58) => (64.8, 5.7),
            (12, 96) => (67.5, 6.1),
            (8, 64) => (54.9, 4.1),
            (1, 8) => (16.0, 2.0),
            _ => {
                let b = batch as f64;
                let p = packed as f64;
                let dev = (26.0 + 0.36 * b + 0.22 * p).max(14.0);
                let prop = 2.8 + 0.19 * b;
                (dev, prop)
            }
        }
    }

    /// Export 1f 240 W per-shape steady-state window table (`c117176` `ember-c{128,256,512}`
    /// rank-0 measured window Prometheus receipts) + physics extrapolation for `B=256, 512`.
    fn export1f_split_ms(&self, batch: usize, packed: usize, split_drafts: usize) -> (f64, f64) {
        let d_scale = (split_drafts.clamp(1, 7) as f64) / 7.0;
        let scale_prop = |prop_d7: f64| -> f64 {
            let base = 3.70;
            base + (prop_d7 - base).max(0.0) * d_scale
        };
        match (batch, packed) {
            // Exact Export 1f 240 W steady-state 20k-ctx window shapes (c117176):
            (128, 192) => (98.86, scale_prop(24.35)),
            (128, 256) => (106.43, scale_prop(24.35)),
            (128, 384) => (153.39, scale_prop(23.57)),
            (128, 512) => (183.02, scale_prop(24.32)),
            (128, 768) => (239.97, scale_prop(26.03)),
            (128, 1_024) => (297.36, scale_prop(24.25)),
            (64, 96) => (79.58, scale_prop(13.75)),
            (64, 128) => (84.78, scale_prop(13.75)),
            (64, 192) => (99.26, scale_prop(13.73)),
            (64, 256) => (114.38, scale_prop(14.07)),
            (64, 384) => (146.81, scale_prop(14.31)),
            (64, 512) => (184.41, scale_prop(14.55)),
            (32, 48) => (55.35, scale_prop(8.73)),
            (32, 64) => (60.25, scale_prop(9.15)),
            (32, 78) => (67.40, scale_prop(8.73)),
            (32, 96) => (80.62, scale_prop(8.84)),
            (32, 128) => (87.35, scale_prop(8.71)),
            (32, 157) => (91.54, scale_prop(8.82)),
            (32, 192) => (94.76, scale_prop(9.09)),
            (32, 256) => (114.48, scale_prop(9.03)),
            (16, 24) => (43.03, scale_prop(5.45)),
            (16, 39) => (50.56, scale_prop(5.33)),
            (16, 78) => (67.35, scale_prop(9.92)),
            (16, 128) => (64.08, scale_prop(7.50)),
            _ => {
                // Physics law fitted to Export 1f 240 W steady-state 20k-ctx window shapes
                // (`B in {32, 64, 128}`, `P in 128..=1024`; linear slope 0.2233 ms/tok
                // measured across P=512 -> 768 -> 1024; proposal R^2 = 0.9999 across B=32,64,128):
                //   dev_ms  = 61.5 + 0.040 * B + 0.224 * P
                //   prop_ms =  3.70 + 0.02304 * B * split_drafts
                let b = batch as f64;
                let p = packed as f64;
                let dev = (61.5 + 0.040 * b + 0.224 * p).max(14.0);
                let prop = 3.70 + 0.02304 * b * (split_drafts.clamp(1, 7) as f64);
                (dev, prop)
            }
        }
    }

    /// Measured width-1 standalone / hetero-rider decode floor `(dev_us, wall_us)`
    /// for batch bucket `batch` (`b{B}w1p{B}`).
    pub(crate) fn wide_width_one_floor_us(&self, batch: usize) -> (u64, u64) {
        let dev_ms: f64 = match (self.family, batch) {
            (TimingFamily::Legacy477b27bd, 1..=4) => 115.0,
            (TimingFamily::Legacy477b27bd, 5..=8) => 119.0,
            (TimingFamily::Legacy477b27bd, 9..=12) => 123.0,
            (TimingFamily::Legacy477b27bd, 13..=16) => 130.0,
            (TimingFamily::Legacy477b27bd, 17..=24) => 135.0,
            (TimingFamily::Legacy477b27bd, 25..=32) => 135.5,
            (TimingFamily::Legacy477b27bd, 33..=64) => 138.0,
            (TimingFamily::Legacy477b27bd, 65..=96) => 145.0,
            (TimingFamily::Legacy477b27bd, _) => 135.0,
            // Export 1f 240 W width-1 standalone decode (`P = B`, no split proposal):
            // follows `61.5 + 0.040 * B + 0.224 * B = 61.5 + 0.264 * B` for B >= 64.
            (TimingFamily::Export1f, 1..=32) => 70.0,
            (TimingFamily::Export1f, 33..=64) => 78.4,
            (TimingFamily::Export1f, 65..=128) => 95.3,
            (TimingFamily::Export1f, 129..=256) => 129.1,
            (TimingFamily::Export1f, _) => 196.7,
        };
        let dev_us = (dev_ms * self.time_scale * 1_000.0).round() as u64;
        let pad_us = if self.family == TimingFamily::Legacy477b27bd {
            500
        } else {
            1_500
        };
        (dev_us, dev_us + pad_us)
    }

    /// Active prefill step `(dev_us, wall_us)` on one rank processing `lanes`
    /// packed lanes / `tokens` uncached tokens at mean prefix context `avg_ctx_tokens`.
    pub(crate) fn prefill_step_us(
        &self,
        lanes: usize,
        tokens: usize,
        avg_ctx_tokens: usize,
    ) -> (u64, u64) {
        if tokens == 0 {
            return (self.resume_only_dev_us, self.resume_only_dev_us + 40);
        }
        let ctx_k = (avg_ctx_tokens as f64) / 1_000.0;
        let tok_us = (tokens as f64) * (1_000_000.0 / self.prefill_tok_per_s_per_rank);
        let kv_scan_us = (lanes.max(1) as f64) * ctx_k * self.prefill_kv_scan_us_per_kctx_lane;
        let dev_us = (self.prefill_launch_base_us + tok_us + kv_scan_us).round() as u64;
        (dev_us, dev_us + 400)
    }

    /// Calibrated prefill step `(dev_us, wall_us)` distinguishing `EncoderOnly`
    /// non-terminal chunks (`prefill4096` / `prefill2048`, `#2182`) from
    /// `FullMainOnly` `terminal_prefill*` chunks.
    ///
    /// On DSV41 240 W (`#2182` `FINDINGS-encoder-4096-usability-2026-12-12.md`),
    /// `EncoderOnly` skips the decoder/LM-head suffix and a `4096`-token chunk
    /// amortizes fixed MoE weight-read overhead across 2x as many tokens as
    /// `2048`-token chunks (~12% per-token throughput improvement at 4096).
    pub(crate) fn prefill_step_us_for_kind(
        &self,
        lanes: usize,
        tokens: usize,
        avg_ctx_tokens: usize,
        is_encoder_only: bool,
    ) -> (u64, u64) {
        if tokens == 0 || !is_encoder_only {
            return self.prefill_step_us(lanes, tokens, avg_ctx_tokens);
        }
        let ctx_k = (avg_ctx_tokens as f64) / 1_000.0;
        // EncoderOnly omits LM-head / sampling suffix (~6% faster) and >=3072-token
        // chunks amortize MoE weight reads over larger GEMM M (~8% additional gain).
        let rate_scale = if tokens >= 3_072 { 1.14 } else { 1.06 };
        let tok_us =
            (tokens as f64) * (1_000_000.0 / (self.prefill_tok_per_s_per_rank * rate_scale));
        let kv_scan_us = (lanes.max(1) as f64) * ctx_k * self.prefill_kv_scan_us_per_kctx_lane;
        let dev_us = (self.prefill_launch_base_us * 0.88 + tok_us + kv_scan_us).round() as u64;
        (dev_us, dev_us + 400)
    }

    /// Host-DRAM KV-page H2D restore latency (microseconds) for `pages` restored
    /// on one rank via PCIe Gen5 x16 striped DMA (`~32 GB/s` effective = `~3.56 us/page`
    /// at `113,920 B/page`, matching `#2185` striped host transfer + `150 us` launch/metadata).
    pub(crate) fn host_kv_restore_us(&self, pages: usize) -> u64 {
        if pages == 0 {
            return 0;
        }
        let bytes = (pages as f64) * (self.page_bytes as f64);
        // 32 GB/s per-rank effective pinned H2D bandwidth.
        let dma_us = bytes / 32_000.0;
        (150.0 + dma_us).round() as u64
    }

    /// Narrow TP4-EP4 decode step `(dev_us, wall_us)` for `fleet_lanes` (`<= 32`)
    /// verifying `total_rows` across all 4 GPUs (TP4 attention + EP4 MoE).
    pub(crate) fn narrow_decode_step_us(
        &self,
        fleet_lanes: usize,
        total_rows: usize,
    ) -> (u64, u64) {
        let l = fleet_lanes.max(1) as f64;
        let r = total_rows.max(fleet_lanes) as f64;
        let dev_ms = (14.0 + 1.25 * l + 0.10 * r) * self.time_scale;
        let wall_ms = dev_ms + (3.0 + 0.12 * l) * self.time_scale;
        (
            (dev_ms * 1_000.0).round() as u64,
            (wall_ms * 1_000.0).round() as u64,
        )
    }

    /// Narrow TP4-EP4 prefill step `(dev_us, wall_us)` (4x attention split).
    pub(crate) fn narrow_prefill_step_us(
        &self,
        lanes: usize,
        tokens: usize,
        avg_ctx_tokens: usize,
    ) -> (u64, u64) {
        if tokens == 0 {
            return (350, 400);
        }
        let (wide_dev, _) = self.prefill_step_us(lanes, tokens, avg_ctx_tokens);
        let dev = ((wide_dev as f64) * 0.45).round().max(4_000.0) as u64;
        (dev, dev + 400)
    }
}

/// Signed split-verify `packed` rungs declared by package `477b27bd` for each
/// wide batch bucket `B` (extracted from the 5-run receipt shape inventory).
pub(crate) fn wide_verify_packeds_for_batch(batch: usize) -> &'static [usize] {
    match batch {
        1 => &[2, 4, 6, 8],
        2 => &[4, 8, 12, 16],
        4 => &[8, 12, 16, 24, 32],
        6 => &[12, 16, 24, 32, 48],
        8 => &[16, 24, 32, 48, 64],
        12 => &[21, 35, 58, 96],
        16 => &[28, 36, 47, 78, 128],
        24 => &[42, 69, 115, 192],
        32 => &[55, 92, 153, 256],
        64 => &[84, 109, 182, 305, 395, 512],
        96 => &[147, 223, 338, 512],
        128 => &[257, 363, 512],
        _ => &[257, 363, 512],
    }
}

/// Smallest wide batch bucket `>= lanes` (legacy `477b27bd` helper).
#[allow(dead_code)]
pub(crate) fn cover_wide_batch(lanes: usize) -> usize {
    WIDE_BATCH_BUCKETS
        .iter()
        .copied()
        .find(|&b| b >= lanes.max(1))
        .unwrap_or(128)
}

/// Deterministic fast PRNG (`xorshift64*`) for reproducible speculative draft
/// confidence and acceptance sampling.
#[derive(Debug, Clone)]
pub(crate) struct SimRng {
    state: u64,
}

impl SimRng {
    pub(crate) fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9e37_79b9_7f4a_7c15,
        }
    }

    #[inline]
    pub(crate) fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    #[inline]
    pub(crate) fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Sample a realistic 7-draft confidence vector for one decoding lane on DSV41
/// agentic traces.
pub(crate) fn sample_lane_confidences(rng: &mut SimRng, round_bias: f64, out: &mut [f32; 7]) {
    let u = rng.next_f64();
    let base: f64 = if u < 0.44 {
        0.945 + 0.045 * rng.next_f64()
    } else if u < 0.72 {
        0.74 + 0.16 * rng.next_f64()
    } else {
        0.30 + 0.30 * rng.next_f64()
    };
    let p = (base + round_bias).clamp(0.15, 0.992);
    for (d, slot) in out.iter_mut().enumerate() {
        let decay = 1.0 - 0.015 * (d as f64);
        *slot = (p * decay).clamp(0.05, 0.995) as f32;
    }
}

/// Waterfill row allocation across a rank's speculative lanes given verifier
/// token capacity `packed` and each lane's `(ceiling, confidence)`.
pub(crate) fn allocate_waterfill_rows(lanes: &[SplitLaneInput<'_>], packed: usize) -> Vec<usize> {
    let n = lanes.len();
    let mut rows = vec![1usize; n];
    if n == 0 || packed <= n {
        return rows;
    }
    let budget = packed - n;
    let mut cands: Vec<(f32, usize)> = Vec::with_capacity(n * 7);
    for (idx, lane) in lanes.iter().enumerate() {
        let max_drafts = lane.ceiling.saturating_sub(1).min(lane.confidence.len());
        let mut surv = 1.0f32;
        for &c in lane.confidence.iter().take(max_drafts) {
            surv *= c.clamp(0.0, 1.0);
            cands.push((surv, idx));
        }
    }
    cands.sort_by(|a, b| b.0.total_cmp(&a.0));
    for &(_, idx) in cands.iter().take(budget) {
        rows[idx] += 1;
    }
    rows
}

/// Sample committed tokens (`1..=allocated_rows`) for one lane verifying
/// `allocated_rows` rows (1 target token + `allocated_rows - 1` drafts).
pub(crate) fn sample_committed_tokens(
    rng: &mut SimRng,
    allocated_rows: usize,
    confidence: &[f32],
    remaining_tokens: usize,
) -> usize {
    let mut committed = 1usize;
    let drafts = allocated_rows.saturating_sub(1).min(confidence.len());
    for &c in confidence.iter().take(drafts) {
        if rng.next_f64() < f64::from(c) {
            committed += 1;
        } else {
            break;
        }
    }
    committed.min(remaining_tokens.max(1))
}

/// Host Prompt+Self Suffix Automaton Phase-2 lookup + H2D staging overhead
/// (microseconds) calibrated from `#2365` release CPU A/B (`329.8 us / 256 lanes`
/// = `1.29 us/lane` + `12 us` pinned PCIe H2D staging for `11.3 KiB`).
#[inline]
pub(crate) fn hybrid_sa_host_overhead_us(lanes: usize) -> u64 {
    if lanes == 0 {
        return 0;
    }
    ((lanes as f64) * 1.30 + 12.0).round() as u64
}

/// Per-step conditional hazard at SA tail offset `step` (`0`-indexed) with mild
/// depth decay matching DSpark's per-step decay law. Respects the full validated
/// `0.0..=0.995` domain (including `0.0` = zero acceptance).
#[inline]
pub(crate) fn sa_step_hazard(base_hazard: f64, step: usize) -> f64 {
    (base_hazard * (1.0 - 0.01 * (step as f64))).clamp(0.0, 0.995)
}

/// Exact two-regime (`DSpark[1..D]` + discounted `Prompt+Self SA[D+1..D+E]`)
/// expected-token rung curve `(expected_at, delta_e)` across candidate `packeds`
/// for `DpEpSplitWorldController` packed-budget election.
pub(crate) fn hybrid_causal_rung_matrix(
    dspark_confs: &[[f32; 7]],
    ceilings: &[usize],
    sa_triggers: &[bool],
    dspark_drafts: usize,
    sa_ext_depth: usize,
    sa_hazard: f64,
    packeds: &[usize],
) -> (
    [f64; crate::mtp_serve::dp_ep_split_depth::MAX_DP_EP_SPLIT_RUNGS],
    [f64; crate::mtp_serve::dp_ep_split_depth::MAX_DP_EP_SPLIT_PAIRS],
) {
    use crate::mtp_serve::dp_ep_split_depth::{
        pair_index, MAX_DP_EP_SPLIT_PAIRS, MAX_DP_EP_SPLIT_RUNGS,
    };

    let mut expected_at = [0.0f64; MAX_DP_EP_SPLIT_RUNGS];
    let mut delta_e_mat = [0.0f64; MAX_DP_EP_SPLIT_PAIRS];
    let n = dspark_confs.len();
    let rung_count = packeds.len().min(MAX_DP_EP_SPLIT_RUNGS);
    if n == 0 || rung_count == 0 {
        return (expected_at, delta_e_mat);
    }
    let max_ext = sa_ext_depth.min(15usize.saturating_sub(dspark_drafts));
    let mut gains: Vec<f64> = Vec::with_capacity(n * (dspark_drafts + max_ext));
    for i in 0..n {
        let max_drafts = ceilings[i].saturating_sub(1).min(dspark_drafts + max_ext);
        let mut surv = 1.0f64;
        for &c in dspark_confs[i].iter().take(dspark_drafts.min(max_drafts)) {
            surv *= f64::from(c.clamp(0.0, 1.0));
            gains.push(surv);
        }
        if sa_triggers.get(i).copied().unwrap_or(false) && max_drafts > dspark_drafts {
            let tail = max_drafts - dspark_drafts;
            for step in 0..tail {
                surv *= sa_step_hazard(sa_hazard, step);
                gains.push(surv);
            }
        }
    }
    gains.sort_by(|a, b| b.total_cmp(a));
    let mut prefix = Vec::with_capacity(gains.len() + 1);
    prefix.push(0.0f64);
    let mut acc = 0.0f64;
    for g in gains {
        acc += g;
        prefix.push(acc);
    }
    for (k, &p) in packeds.iter().take(rung_count).enumerate() {
        let extra = p.saturating_sub(n).min(prefix.len() - 1);
        expected_at[k] = (n as f64) + prefix[extra];
    }
    for a in 0..rung_count {
        for b in (a + 1)..rung_count {
            delta_e_mat[pair_index(a, b)] = (expected_at[b] - expected_at[a]).max(0.0);
        }
    }
    (expected_at, delta_e_mat)
}

/// Exact two-regime packed-budget waterfill returning `(dspark_rows, sa_rows)`
/// per lane strictly within `packed` total tokens.
///
/// Matches `dp_ep_spec_policy/hybrid.rs` (`#2365`) and `PreparedSplitVerifyRound`
/// (`recipes#197`): SA tail step `j` is discounted by `h_dspark^D` and only
/// granted to lanes that first win all `dspark_drafts` probabilistic drafts.
pub(crate) fn allocate_hybrid_sa_rows(
    dspark_confs: &[[f32; 7]],
    ceilings: &[usize],
    sa_triggers: &[bool],
    dspark_drafts: usize,
    sa_ext_depth: usize,
    sa_hazard: f64,
    packed: usize,
) -> (Vec<usize>, Vec<usize>) {
    let n = dspark_confs.len();
    let mut dspark_rows = vec![1usize; n];
    let mut sa_rows = vec![0usize; n];
    if n == 0 || packed <= n {
        return (dspark_rows, sa_rows);
    }
    let budget = packed - n;
    let max_ext = sa_ext_depth.min(15usize.saturating_sub(dspark_drafts));
    let mut cands: Vec<(f64, usize, bool)> = Vec::with_capacity(n * (dspark_drafts + max_ext));
    for i in 0..n {
        let max_drafts = ceilings[i].saturating_sub(1).min(dspark_drafts + max_ext);
        let mut surv = 1.0f64;
        for &c in dspark_confs[i].iter().take(dspark_drafts.min(max_drafts)) {
            surv *= f64::from(c.clamp(0.0, 1.0));
            cands.push((surv, i, false));
        }
        if sa_triggers.get(i).copied().unwrap_or(false) && max_drafts > dspark_drafts {
            let tail = max_drafts - dspark_drafts;
            for step in 0..tail {
                surv *= sa_step_hazard(sa_hazard, step);
                cands.push((surv, i, true));
            }
        }
    }
    cands.sort_by(|a, b| b.0.total_cmp(&a.0));
    for &(_, idx, is_sa) in cands.iter().take(budget) {
        if is_sa {
            sa_rows[idx] += 1;
        } else {
            dspark_rows[idx] += 1;
        }
    }
    // Enforce causal prefix invariant: a lane can only verify SA tail rows if it
    // was granted the full DSpark probabilistic prefix.
    for i in 0..n {
        if dspark_rows[i] < dspark_drafts + 1 {
            sa_rows[i] = 0;
        }
    }
    (dspark_rows, sa_rows)
}

/// Sample committed tokens for one hybrid `DSpark[1..D] + Point-Mass SA[D+1..D+E]`
/// lane. SA tail drafts are only reached if all `dspark_drafts` accept.
pub(crate) fn sample_hybrid_committed_tokens(
    rng: &mut SimRng,
    dspark_rows: usize,
    sa_rows: usize,
    dspark_conf: &[f32],
    sa_hazard: f64,
    remaining_tokens: usize,
) -> usize {
    let mut committed = 1usize;
    let dspark_drafts = dspark_rows.saturating_sub(1).min(dspark_conf.len());
    let mut all_dspark_accepted = true;
    for &c in dspark_conf.iter().take(dspark_drafts) {
        if rng.next_f64() < f64::from(c) {
            committed += 1;
        } else {
            all_dspark_accepted = false;
            break;
        }
    }
    if all_dspark_accepted && sa_rows > 0 {
        for step in 0..sa_rows {
            if rng.next_f64() < sa_step_hazard(sa_hazard, step) {
                committed += 1;
            } else {
                break;
            }
        }
    }
    committed.min(remaining_tokens.max(1))
}

/// Sample committed tokens for a Low-C Narrow multi-branch tree lane (`W <= 16`)
/// combining primary `DSpark + SA tail` with zero-DraftProbs root runner-up fork
/// and root SA branch (matching `TreeSpeculationTopology::wide_root_straggler_tree`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn sample_narrow_tree_committed_tokens(
    rng: &mut SimRng,
    dspark_rows: usize,
    sa_rows: usize,
    has_runner_up_fork: bool,
    root_sa_nodes: usize,
    dspark_conf: &[f32],
    sa_hazard: f64,
    remaining_tokens: usize,
) -> usize {
    let dspark_drafts = dspark_rows.saturating_sub(1).min(dspark_conf.len());
    if dspark_drafts == 0 {
        return 1;
    }
    let p0 = f64::from(dspark_conf[0].clamp(0.0, 1.0));
    if rng.next_f64() < p0 {
        // Primary DSpark branch accepted at depth 0; continue down primary chain + SA tail.
        let mut committed = 2usize;
        let mut all_dspark_accepted = true;
        for &c in dspark_conf.iter().skip(1).take(dspark_drafts - 1) {
            if rng.next_f64() < f64::from(c) {
                committed += 1;
            } else {
                all_dspark_accepted = false;
                break;
            }
        }
        if all_dspark_accepted && sa_rows > 0 {
            for step in 0..sa_rows {
                if rng.next_f64() < sa_step_hazard(sa_hazard, step) {
                    committed += 1;
                } else {
                    break;
                }
            }
        }
        return committed.min(remaining_tokens.max(1));
    }
    // Primary depth-0 draft rejected: sequential residual conditioning over
    // deterministic point-mass sibling forks (0 B extra DraftProbs).
    let rem_mass = (1.0 - p0).max(0.0);
    if has_runner_up_fork && rem_mass > 1e-6 {
        // Runner-up top-2 token captures ~30% of the residual mass after top-1 rejection.
        let p_runner_up = 0.30;
        if rng.next_f64() < p_runner_up {
            // Runner-up accepted (+1 draft) plus its bonus token (+1) -> 2 tokens committed.
            return 2usize.min(remaining_tokens.max(1));
        }
    }
    if root_sa_nodes > 0 && rem_mass > 1e-6 {
        // Root SA sibling branch tested against remaining residual mass.
        let p_sa_root = (sa_hazard * 0.45).clamp(0.05, 0.85);
        if rng.next_f64() < p_sa_root {
            let mut committed = 2usize; // root SA token + bonus
            for step in 1..root_sa_nodes {
                if rng.next_f64() < sa_step_hazard(sa_hazard, step) {
                    committed += 1;
                } else {
                    break;
                }
            }
            return committed.min(remaining_tokens.max(1));
        }
    }
    1
}
