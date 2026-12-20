//! World-level coordinator for Row 8 CP sharded-KV decode (`CP4-EP4` / `CP2-EP4`,
//! `--dp-ep-cp-sharded-kv-decode`, `Refs #2479`).
//!
//! Coordinates page-striped `1 / W` KV sharding across `W` ranks (`owner(g) = g % W`,
//! `local_col(g) = g / W`, `PAGE_TOKENS = 128`) inside dual-mode Narrow serving:
//!
//! 1. **Zero-copy `0 ms` entry (`EnterShardedKvDecode`):** once decode-ready
//!    long-context Narrow lanes reach `min_context_tokens` (default `4,096` tok
//!    on legacy non-SA packages, `49,152` tok on SA-extended packages, or under
//!    tight single-rank KV headroom once `>= W * page_tokens`), each rank
//!    retains only `[pages[g] for g if g % W == rank]` and immediately releases
//!    the `(W - 1) / W` non-owned pages back to its local `PagePool`.
//! 2. **Owner-only decode page growth:** crossing logical page boundary `g` leases
//!    1 physical page ONLY on rank `g % W` (`0` pages leased on the other `W - 1`
//!    ranks), keeping shard skew `<= 1` page.
//! 3. **Homogeneous `cp{G}_*` graph selection:** selects `cp4_packed-proposal*` +
//!    `cp4_packed-verify*` (including SA-16), `cp4_speculative*x1`, or `cp4_decode*`
//!    whenever all active decode lanes are sharded and fit declared capacities.
//! 4. **Zero-recompute BAR1 P2P reassembly (`ReassembleShardedKv`):** intercepts
//!    every `WidenImmediate` transition (or non-shardable cohort merge) BEFORE
//!    mirrors are dropped so `owner_rank` (or all `W` ranks when staying in
//!    unsharded Narrow) copies missing `(W - 1) / W` canonical pages over BAR1
//!    P2P, waits at a world barrier, and restores full `[0..P)` page tables with
//!    zero recompute and zero wave faults.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{ensure, Result};
use serde_json::Value;

use crate::launch_plan::{PlanBoard, ProgressClock};

use super::live::{
    DualModeLaneReport, DualModeRankReport, DualModeStepDecision, NarrowCohortSlot,
    NarrowSplitMenuEntry,
};

/// Default prompt/context token threshold at which long-context Narrow lanes
/// automatically enter `1 / W` sharded-KV decode on legacy non-SA packages
/// (`32` pages = `8` pages/rank at `PAGE_TOKENS = 128`).
pub(crate) const DEFAULT_SHARDED_KV_MIN_CONTEXT_TOKENS: usize = 4_096;

/// Default prompt/context token threshold for SA-extended DP4-EP4 + Narrow TP4
/// packages (`384` pages = `96` pages/rank at `PAGE_TOKENS = 128`). Keeps
/// typical 18k–42k multi-turn agentic prompts on zero-AllGather replicated
/// Narrow TP4 while automatically engaging Row 8 CP4 sharded-KV decode at
/// `>= 49,152` tokens (`48 Ki`, covering 64k/128k+ long-context requests) and
/// earlier under tight single-rank KV headroom via `kv_pressure_tight`.
pub(crate) const SA_EXTENDED_SHARDED_KV_MIN_CONTEXT_TOKENS: usize = 49_152;

/// Compute how many local shard pages rank `rank` owns out of `logical_pages`
/// total logical pages under page-striped `owner(g) = g % group_size` sharding.
///
/// Exact match with PR 1 `PreparedBatch` (`(total_pages + W - 1 - rank) // W`):
/// `sum_{r=0..W-1} sharded_local_page_count(P, W, r) == P` for every `P >= 0`,
/// and `max_r - min_r <= 1`.
#[inline]
#[must_use]
pub(crate) fn sharded_local_page_count(
    logical_pages: usize,
    group_size: usize,
    rank: usize,
) -> usize {
    if group_size <= 1 {
        return logical_pages;
    }
    if rank >= group_size {
        return 0;
    }
    logical_pages
        .saturating_add(group_size - 1)
        .saturating_sub(rank)
        / group_size
}

/// Owning shard rank `0..group_size` for logical page `logical_page`.
#[inline]
#[must_use]
pub(crate) const fn sharded_page_owner(logical_page: usize, group_size: usize) -> usize {
    if group_size <= 1 {
        0
    } else {
        logical_page % group_size
    }
}

/// Local column index inside the owning rank's sharded `page_tables[slot]` row.
#[inline]
#[must_use]
pub(crate) const fn sharded_local_col(logical_page: usize, group_size: usize) -> usize {
    if group_size <= 1 {
        logical_page
    } else {
        logical_page / group_size
    }
}

/// Canonical global logical page index corresponding to `local_col` on `rank`.
#[inline]
#[must_use]
pub(crate) const fn sharded_logical_page(
    local_col: usize,
    group_size: usize,
    rank: usize,
) -> usize {
    if group_size <= 1 {
        local_col
    } else {
        local_col.saturating_mul(group_size).saturating_add(rank)
    }
}

/// Minimum context length for CP sharded-KV decode, clamped at least
/// `group_size * page_tokens` so every rank holds `>= 1` physical page.
#[must_use]
pub(crate) fn sharded_kv_min_context_tokens(group_size: usize, page_tokens: usize) -> usize {
    sharded_kv_min_context_tokens_for_package(group_size, page_tokens, false)
}

/// Minimum context length for CP sharded-KV decode selected from the package's
/// signed SA capability: legacy non-SA packages retain `4,096` tokens, while
/// SA-extended packages use `49,152` tokens (`48 Ki`), both clamped at least
/// `group_size * page_tokens`.
#[must_use]
pub(crate) fn sharded_kv_min_context_tokens_for_package(
    group_size: usize,
    page_tokens: usize,
    sa_extended: bool,
) -> usize {
    let min_floor = group_size.max(2).saturating_mul(page_tokens.max(1));
    let base = if sa_extended {
        SA_EXTENDED_SHARDED_KV_MIN_CONTEXT_TOKENS
    } else {
        DEFAULT_SHARDED_KV_MIN_CONTEXT_TOKENS
    };
    base.max(min_floor)
}

/// Static menu of signed `cp{G}_*` sharded-KV decode and speculative graphs
/// available on this boot (identical across all `W` ranks).
#[derive(Clone, Debug, Default)]
pub(crate) struct CpShardedKvGraphMenu {
    pub(crate) enabled: bool,
    pub(crate) group_size: usize,
    pub(crate) capacities: Vec<usize>,
    pub(crate) min_context_tokens: usize,
    /// Single-rank unsharded `page_table` column reach (`0` = unbounded in
    /// synthetic tests). Sharded lanes exceeding this limit cannot fit back
    /// onto a single rank without GPU `PreparedBatch` error 32, so Narrow/Wide
    /// reassembly is held until they drain.
    pub(crate) single_rank_page_table_width: usize,
    pub(crate) split_pairs: Vec<NarrowSplitMenuEntry>,
    pub(crate) width1_graphs: Vec<(usize, String)>,
    pub(crate) dense_graphs: Vec<(usize, String)>,
}

impl CpShardedKvGraphMenu {
    /// True when sharded-KV decode is enabled and declares at least one
    /// runnable `cp{G}_*` decode or speculative graph for `group_size >= 2`.
    #[must_use]
    pub(crate) fn is_usable(&self) -> bool {
        self.enabled
            && self.group_size >= 2
            && !self.capacities.is_empty()
            && (!self.split_pairs.is_empty()
                || !self.width1_graphs.is_empty()
                || !self.dense_graphs.is_empty())
    }

    /// Maximum concurrent decode cohort size covered by declared `cp{G}_*` graphs.
    #[must_use]
    pub(crate) fn max_batch(&self) -> usize {
        self.capacities.iter().copied().max().unwrap_or(0)
    }

    /// Pick the narrowest covering split `(proposal, verify)` pair for `lanes`
    /// and `desired_tokens`.
    #[must_use]
    pub(crate) fn select_split(
        &self,
        lanes: usize,
        desired_tokens: usize,
    ) -> Option<&NarrowSplitMenuEntry> {
        let wanted = lanes.max(1);
        let mut best_cover: Option<(
            (usize, bool, usize, std::cmp::Reverse<usize>, &str),
            &NarrowSplitMenuEntry,
        )> = None;
        for e in &self.split_pairs {
            if e.batch >= wanted {
                let covers = e.packed >= desired_tokens;
                let key = (
                    e.batch,
                    !covers,
                    if covers {
                        e.packed
                    } else {
                        usize::MAX - e.packed
                    },
                    std::cmp::Reverse(e.width),
                    e.verify_graph.as_str(),
                );
                if best_cover.is_none_or(|(cur_key, _)| key < cur_key) {
                    best_cover = Some((key, e));
                }
            }
        }
        best_cover.map(|(_, e)| e)
    }

    /// Pick the narrowest covering width-1 speculative graph (`cp4_speculative{B}x1`).
    #[must_use]
    pub(crate) fn select_width1(&self, lanes: usize) -> Option<&str> {
        let wanted = lanes.max(1);
        self.width1_graphs
            .iter()
            .filter(|(b, _)| *b >= wanted)
            .min_by_key(|(b, name)| (*b, name.as_str()))
            .map(|(_, name)| name.as_str())
    }

    /// Pick the narrowest covering dense decode graph (`cp4_decode{B}`).
    #[must_use]
    pub(crate) fn select_dense(&self, lanes: usize) -> Option<&str> {
        let wanted = lanes.max(1);
        self.dense_graphs
            .iter()
            .filter(|(b, _)| *b >= wanted)
            .min_by_key(|(b, name)| (*b, name.as_str()))
            .map(|(_, name)| name.as_str())
    }
}

#[cfg(test)]
mod sharded_drain_tests {
    use super::*;

    fn sharded_lane(
        lane_id: u64,
        narrow_slot: usize,
        consumed_tokens: usize,
        is_spec: bool,
        masked: bool,
    ) -> DualModeLaneReport {
        DualModeLaneReport {
            lane_id,
            owner_rank: 0,
            slot: narrow_slot,
            narrow_slot: Some(narrow_slot),
            generation: 1,
            consumed_tokens,
            pending_token: Some(42),
            penalties_active: false,
            sampling: None,
            budget: 1024,
            eos_count: 1,
            grammar_mask: masked.then(|| Arc::from(vec![0xFFFF_FFFFu32].into_boxed_slice())),
            is_prefill: false,
            next_narrow_prefill: None,
            next_narrow_resume: None,
            next_wide_prefill_graph: None,
            mirrored_on_peers: true,
            is_spec_ready: is_spec,
            is_dense_ready: !is_spec,
            spec_ceiling: 6,
            width_one: false,
            mask: None,
            block_digests: Arc::from([]),
            page_ids: Vec::new(),
        }
    }

    fn split_entry(batch: usize) -> NarrowSplitMenuEntry {
        NarrowSplitMenuEntry {
            batch,
            proposal_width: 6,
            width: 16,
            drafts: 5,
            packed: batch * 16,
            proposal_graph: format!("cp4_packed-proposal{batch}x6-drafts5"),
            verify_graph: format!("cp4_packed-verify{batch}x16-drafts5-tokens{}", batch * 16),
        }
    }

    #[test]
    fn infeasible_reassembly_drains_widest_covering_spec_subcohort_instead_of_falling_through() {
        let coord = CpShardedKvCoordinator::new(4, Duration::from_secs(5), None);
        coord.install_menu(CpShardedKvGraphMenu {
            enabled: true,
            group_size: 4,
            capacities: vec![1, 2, 4],
            min_context_tokens: 49_152,
            single_rank_page_table_width: 512,
            split_pairs: vec![split_entry(1), split_entry(2)],
            width1_graphs: Vec::new(),
            dense_graphs: vec![(4, "cp4_decode4".to_string())],
        });

        // 3 already-sharded 128k lanes (> 512 single-rank pages -> reassembly infeasible),
        // while split_pairs only covers up to batch 2 (menu.max_batch() == 4 from dense).
        let lanes: Vec<DualModeLaneReport> = (0..5)
            .map(|i| sharded_lane(10 + i as u64, i, 128_000, true, false))
            .collect();
        coord.mark_entered(&[10, 11, 12, 13, 14]);

        let three: Vec<&DualModeLaneReport> = lanes[..3].iter().collect();
        let action3 =
            coord.plan_decode_step(&[], 4, 128, &three, 3, 0, 18, false, false, false, false);
        match action3 {
            Some(CpShardedDecodeAction::RunSpec {
                verify_graph,
                cohort,
                ..
            }) => {
                assert_eq!(verify_graph, "cp4_packed-verify2x16-drafts5-tokens32");
                let ids: Vec<u64> = cohort.iter().map(|c| c.lane_id).collect();
                assert_eq!(ids, vec![10, 11]);
            }
            other => panic!("expected RunSpec sub-cohort of 2 sharded lanes, got {other:?}"),
        }

        // 5 already-sharded 128k lanes (> menu.max_batch() == 4) also drain a valid
        // covering sub-cohort instead of returning None into unsharded Narrow.
        let five: Vec<&DualModeLaneReport> = lanes.iter().collect();
        let action5 =
            coord.plan_decode_step(&[], 4, 128, &five, 5, 0, 30, false, false, false, false);
        match action5 {
            Some(CpShardedDecodeAction::RunSpec {
                verify_graph,
                cohort,
                ..
            }) => {
                assert_eq!(verify_graph, "cp4_packed-verify2x16-drafts5-tokens32");
                let ids: Vec<u64> = cohort.iter().map(|c| c.lane_id).collect();
                assert_eq!(ids, vec![10, 11]);
            }
            other => panic!("expected RunSpec sub-cohort for 5 sharded lanes, got {other:?}"),
        }
    }

    #[test]
    fn infeasible_reassembly_drains_widest_covering_dense_subcohort_when_dense_max_lt_active() {
        let coord = CpShardedKvCoordinator::new(4, Duration::from_secs(5), None);
        coord.install_menu(CpShardedKvGraphMenu {
            enabled: true,
            group_size: 4,
            capacities: vec![1, 2, 4],
            min_context_tokens: 49_152,
            single_rank_page_table_width: 512,
            split_pairs: vec![split_entry(4)],
            width1_graphs: Vec::new(),
            dense_graphs: vec![(2, "cp4_decode2".to_string())],
        });

        let lanes: Vec<DualModeLaneReport> = (0..3)
            .map(|i| sharded_lane(20 + i as u64, i, 128_000, false, false))
            .collect();
        coord.mark_entered(&[20, 21, 22]);
        let refs: Vec<&DualModeLaneReport> = lanes.iter().collect();

        let action = coord.plan_decode_step(&[], 4, 128, &refs, 0, 3, 0, true, false, false, false);
        match action {
            Some(CpShardedDecodeAction::RunDecode { graph, cohort }) => {
                assert_eq!(graph, "cp4_decode2");
                let ids: Vec<u64> = cohort.iter().map(|c| c.lane_id).collect();
                assert_eq!(ids, vec![20, 21]);
            }
            other => panic!("expected RunDecode sub-cohort of 2 sharded lanes, got {other:?}"),
        }
    }

    #[test]
    fn infeasible_reassembly_skips_leading_masked_lane_to_drain_unmasked_sharded_lanes_on_width1_menu(
    ) {
        let coord = CpShardedKvCoordinator::new(4, Duration::from_secs(5), None);
        coord.install_menu(CpShardedKvGraphMenu {
            enabled: true,
            group_size: 4,
            capacities: vec![1, 2],
            min_context_tokens: 49_152,
            single_rank_page_table_width: 512,
            split_pairs: Vec::new(),
            width1_graphs: vec![(2, "cp4_speculative2x1".to_string())],
            dense_graphs: Vec::new(),
        });

        let masked = sharded_lane(30, 0, 128_000, true, true);
        let unmasked = sharded_lane(31, 1, 128_000, true, false);
        coord.mark_entered(&[30, 31]);

        let action = coord.plan_decode_step(
            &[],
            4,
            128,
            &[&masked, &unmasked],
            2,
            0,
            12,
            false,
            true,
            false,
            false,
        );
        match action {
            Some(CpShardedDecodeAction::RunSpec {
                proposal_graph,
                verify_graph,
                cohort,
                ..
            }) => {
                assert_eq!(proposal_graph, None);
                assert_eq!(verify_graph, "cp4_speculative2x1");
                let ids: Vec<u64> = cohort.iter().map(|c| c.lane_id).collect();
                assert_eq!(ids, vec![31]);
            }
            other => panic!("expected unmasked sharded lane to drain on width1, got {other:?}"),
        }
    }
}

/// Action selected by [`CpShardedKvCoordinator::plan_decode_step`] for a
/// decode-ready Narrow cohort.
#[derive(Clone, Debug)]
pub(crate) enum CpShardedDecodeAction {
    /// Zero-copy drop of `(W - 1) / W` non-owned pages on the named lanes so
    /// the cohort enters homogeneous `cp{G}_*` sharded-KV decode.
    Enter {
        group_size: usize,
        /// `(lane_id, canonical_logical_pages)` agreed identically across all `W` ranks.
        entries: Vec<(u64, usize)>,
    },
    /// Execute one lockstep `cp{G}_*` speculative wave (split or width-1).
    RunSpec {
        proposal_graph: Option<String>,
        verify_graph: String,
        cohort: Vec<NarrowCohortSlot>,
        total_rows: usize,
        bypass_midpoint: bool,
    },
    /// Execute one lockstep `cp{G}_decode*` dense wave.
    RunDecode {
        graph: String,
        cohort: Vec<NarrowCohortSlot>,
    },
    /// Reassemble currently sharded lanes back to replicated Narrow pages via
    /// BAR1 P2P because the current cohort cannot execute homogeneously under
    /// `cp{G}_*`.
    ReassembleForNarrow { lane_ids: Vec<u64> },
}

/// Per-rank shard page inventory published before BAR1 P2P reassembly.
#[derive(Clone, Debug, Default)]
pub(crate) struct ShardedKvLanePages {
    pub(crate) lane_id: u64,
    pub(crate) owner_rank: usize,
    pub(crate) group_size: usize,
    pub(crate) logical_pages: usize,
    pub(crate) local_pages: Vec<u32>,
}

/// Per-rank page-exchange report submitted to [`CpShardedKvCoordinator::exchange_pages`].
#[derive(Clone, Debug, Default)]
pub(crate) struct ShardedKvPageExchangeReport {
    pub(crate) rank: usize,
    pub(crate) lanes: Vec<ShardedKvLanePages>,
}

/// World-merged per-lane shard page map delivered identically to all `W` ranks.
#[derive(Clone, Debug, Default)]
pub(crate) struct ShardedKvPageExchangeBatch {
    /// `lane_id -> (owner_rank, logical_pages, rank -> local_pages)`.
    pub(crate) lanes: BTreeMap<u64, (usize, usize, BTreeMap<usize, Vec<u32>>)>,
}

impl ShardedKvPageExchangeBatch {
    /// Resolve `(src_rank, src_phys_page)` for `logical_page` of `lane_id`.
    #[must_use]
    pub(crate) fn locate_page(
        &self,
        lane_id: u64,
        logical_page: usize,
        group_size: usize,
    ) -> Option<(usize, u32)> {
        let (_, _, by_rank) = self.lanes.get(&lane_id)?;
        let owner = sharded_page_owner(logical_page, group_size);
        let col = sharded_local_col(logical_page, group_size);
        let phys = by_rank.get(&owner)?.get(col).copied()?;
        Some((owner, phys))
    }
}

fn merge_page_exchange(reports: &[ShardedKvPageExchangeReport]) -> ShardedKvPageExchangeBatch {
    let mut raw: BTreeMap<u64, (usize, usize, usize, BTreeMap<usize, Vec<u32>>)> = BTreeMap::new();
    for r in reports {
        for entry in &r.lanes {
            let slot = raw.entry(entry.lane_id).or_insert_with(|| {
                (
                    entry.owner_rank,
                    entry.group_size.max(1),
                    entry.logical_pages,
                    BTreeMap::new(),
                )
            });
            slot.2 = slot.2.min(entry.logical_pages);
            slot.3.insert(r.rank, entry.local_pages.clone());
        }
    }
    let mut lanes = BTreeMap::new();
    for (lane_id, (owner_rank, group_size, min_logical, by_rank)) in raw {
        // Reassemble the largest contiguous logical page prefix backed across
        // all `group_size` shard ranks so an unpopulated lookahead page that
        // triggered OOM on one rank can never abort BAR1 P2P reassembly.
        let mut contiguous = 0usize;
        while contiguous < min_logical {
            let owner = sharded_page_owner(contiguous, group_size);
            let col = sharded_local_col(contiguous, group_size);
            if by_rank.get(&owner).is_some_and(|v| col < v.len()) {
                contiguous += 1;
            } else {
                break;
            }
        }
        lanes.insert(lane_id, (owner_rank, contiguous, by_rank));
    }
    ShardedKvPageExchangeBatch { lanes }
}

/// Per-rank completion report for the post-DMA reassembly barrier.
#[derive(Clone, Debug, Default)]
pub(crate) struct ShardedKvReassemblyDoneReport {
    pub(crate) rank: usize,
    pub(crate) ok: bool,
    pub(crate) error: Option<String>,
}

/// World-merged completion batch ensuring followers never drop shard pages
/// before every destination rank finishes `stream_sync(p2p_stream)`.
#[derive(Clone, Debug, Default)]
pub(crate) struct ShardedKvReassemblyDoneBatch {
    pub(crate) all_ok: bool,
    pub(crate) first_error: Option<(usize, String)>,
}

fn merge_reassembly_done(
    reports: &[ShardedKvReassemblyDoneReport],
) -> ShardedKvReassemblyDoneBatch {
    let mut all_ok = true;
    let mut first_error = None;
    for r in reports {
        if !r.ok {
            all_ok = false;
            if first_error.is_none() {
                first_error = Some((
                    r.rank,
                    r.error
                        .clone()
                        .unwrap_or_else(|| "sharded-KV reassembly failed".to_string()),
                ));
            }
        }
    }
    ShardedKvReassemblyDoneBatch {
        all_ok,
        first_error,
    }
}

/// Point-in-time CP sharded-KV decode telemetry snapshot serialized into `/health`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ShardedKvHealthSnapshot {
    pub(crate) enabled: bool,
    pub(crate) group_size: usize,
    pub(crate) capacities: Vec<usize>,
    pub(crate) min_context_tokens: usize,
    pub(crate) active_sharded_lanes: usize,
    pub(crate) entries: u64,
    pub(crate) pages_freed_on_entry: u64,
    pub(crate) decode_steps: u64,
    pub(crate) spec_steps: u64,
    pub(crate) owner_only_growth_allocs: u64,
    pub(crate) owner_only_growth_skips: u64,
    pub(crate) reassemblies: u64,
    pub(crate) reassembly_p2p_bytes: u64,
}

impl ShardedKvHealthSnapshot {
    #[must_use]
    pub(crate) fn to_json(&self) -> Value {
        serde_json::json!({
            "enabled": self.enabled,
            "group_size": self.group_size,
            "capacities": self.capacities,
            "min_context_tokens": self.min_context_tokens,
            "active_sharded_lanes": self.active_sharded_lanes,
            "entries": self.entries,
            "pages_freed_on_entry": self.pages_freed_on_entry,
            "decode_steps": self.decode_steps,
            "spec_steps": self.spec_steps,
            "owner_only_growth_allocs": self.owner_only_growth_allocs,
            "owner_only_growth_skips": self.owner_only_growth_skips,
            "reassemblies": self.reassemblies,
            "reassembly_p2p_bytes": self.reassembly_p2p_bytes,
        })
    }
}

#[repr(align(64))]
struct PaddedKey(AtomicU64);

#[derive(Default)]
struct ShardedKvInner {
    menu: Option<Arc<CpShardedKvGraphMenu>>,
    active_lanes: BTreeSet<u64>,
}

/// Process-wide CP sharded-KV decode coordinator attached to [`super::runtime::DualModeWorldState`].
pub(crate) struct CpShardedKvCoordinator {
    enabled: AtomicBool,
    active_count: AtomicUsize,
    menu_max_batch: AtomicUsize,
    menu_group_size: AtomicUsize,
    menu_min_context_tokens: AtomicUsize,
    entries: AtomicU64,
    pages_freed_on_entry: AtomicU64,
    decode_steps: AtomicU64,
    spec_steps: AtomicU64,
    owner_only_growth_allocs: AtomicU64,
    owner_only_growth_skips: AtomicU64,
    reassemblies: AtomicU64,
    reassembly_p2p_bytes: AtomicU64,
    inner: Mutex<ShardedKvInner>,
    page_exchange_board: Arc<PlanBoard<ShardedKvPageExchangeReport, ShardedKvPageExchangeBatch>>,
    page_exchange_keys: Vec<PaddedKey>,
    done_board: Arc<PlanBoard<ShardedKvReassemblyDoneReport, ShardedKvReassemblyDoneBatch>>,
    done_keys: Vec<PaddedKey>,
}

impl CpShardedKvCoordinator {
    #[must_use]
    pub(crate) fn new(
        world_size: usize,
        timeout: Duration,
        progress: Option<Arc<ProgressClock>>,
    ) -> Self {
        let degree = world_size.max(1);
        let make_keys = || {
            (0..degree)
                .map(|_| PaddedKey(AtomicU64::new(0)))
                .collect::<Vec<_>>()
        };
        Self {
            enabled: AtomicBool::new(false),
            active_count: AtomicUsize::new(0),
            menu_max_batch: AtomicUsize::new(0),
            menu_group_size: AtomicUsize::new(0),
            menu_min_context_tokens: AtomicUsize::new(0),
            entries: AtomicU64::new(0),
            pages_freed_on_entry: AtomicU64::new(0),
            decode_steps: AtomicU64::new(0),
            spec_steps: AtomicU64::new(0),
            owner_only_growth_allocs: AtomicU64::new(0),
            owner_only_growth_skips: AtomicU64::new(0),
            reassemblies: AtomicU64::new(0),
            reassembly_p2p_bytes: AtomicU64::new(0),
            inner: Mutex::new(ShardedKvInner::default()),
            page_exchange_board: PlanBoard::with_progress(
                degree,
                timeout,
                merge_page_exchange,
                progress.clone(),
            ),
            page_exchange_keys: make_keys(),
            done_board: PlanBoard::with_progress(degree, timeout, merge_reassembly_done, progress),
            done_keys: make_keys(),
        }
    }

    pub(crate) fn abort(&self, reason: String) {
        self.page_exchange_board.abort(reason.clone());
        self.done_board.abort(reason);
    }

    /// Install the static `cp{G}_*` graph menu built from the signed package.
    pub(crate) fn install_menu(&self, menu: CpShardedKvGraphMenu) {
        let usable = menu.is_usable();
        let max_batch = if usable { menu.max_batch() } else { 0 };
        let group_size = if usable { menu.group_size } else { 0 };
        let min_context_tokens = if usable { menu.min_context_tokens } else { 0 };
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.menu = Some(Arc::new(menu));
        self.menu_max_batch.store(max_batch, Ordering::Release);
        self.menu_group_size.store(group_size, Ordering::Release);
        self.menu_min_context_tokens
            .store(min_context_tokens, Ordering::Release);
        self.enabled.store(usable, Ordering::Release);
    }

    /// Lock-free check whether CP sharded-KV decode is enabled on this boot.
    #[inline]
    #[must_use]
    pub(crate) fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Acquire)
    }

    /// Lock-free check whether at least one lane is currently sharded.
    #[inline]
    #[must_use]
    pub(crate) fn has_active_lanes(&self) -> bool {
        self.active_count.load(Ordering::Acquire) > 0
    }

    #[must_use]
    pub(crate) fn menu(&self) -> Option<Arc<CpShardedKvGraphMenu>> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .menu
            .clone()
    }

    /// Return the sorted active sharded lane IDs if non-empty.
    #[must_use]
    pub(crate) fn active_lanes_if_nonempty(&self) -> Option<Vec<u64>> {
        if !self.has_active_lanes() {
            return None;
        }
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (!guard.active_lanes.is_empty()).then(|| guard.active_lanes.iter().copied().collect())
    }

    /// Retain only sharded lanes that are still alive in `all_lanes` without
    /// heap-allocating a `BTreeSet` on steady Narrow decode rounds.
    pub(crate) fn prune_to_live_lanes(&self, all_lanes: &[&DualModeLaneReport]) {
        if !self.has_active_lanes() {
            return;
        }
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .active_lanes
            .retain(|id| all_lanes.iter().any(|l| l.lane_id == *id));
        self.active_count
            .store(guard.active_lanes.len(), Ordering::Release);
    }

    /// Retain only sharded lanes that are still alive in `live_ids`.
    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn prune_to_live(&self, live_ids: &BTreeSet<u64>) {
        if !self.has_active_lanes() {
            return;
        }
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.active_lanes.retain(|id| live_ids.contains(id));
        self.active_count
            .store(guard.active_lanes.len(), Ordering::Release);
    }

    /// Remove a single retired/finished lane ID.
    pub(crate) fn remove_lane(&self, lane_id: u64) {
        if !self.has_active_lanes() {
            return;
        }
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.active_lanes.remove(&lane_id) {
            self.active_count
                .store(guard.active_lanes.len(), Ordering::Release);
        }
    }

    /// Clear all active sharded lanes (used on epoch `Done` or post-reassembly).
    pub(crate) fn clear_active_lanes(&self) {
        if !self.has_active_lanes() {
            return;
        }
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.active_lanes.clear();
        self.active_count.store(0, Ordering::Release);
    }

    /// Mark `lane_ids` as sharded once `EnterShardedKvDecode` is decided.
    pub(crate) fn mark_entered(&self, lane_ids: &[u64]) {
        if lane_ids.is_empty() {
            return;
        }
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for &id in lane_ids {
            guard.active_lanes.insert(id);
        }
        self.active_count
            .store(guard.active_lanes.len(), Ordering::Release);
    }

    /// Mark `lane_ids` as unsharded after BAR1 P2P reassembly succeeds.
    pub(crate) fn mark_reassembled(&self, lane_ids: &[u64]) {
        if lane_ids.is_empty() {
            return;
        }
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for &id in lane_ids {
            guard.active_lanes.remove(&id);
        }
        self.active_count
            .store(guard.active_lanes.len(), Ordering::Release);
    }

    pub(crate) fn record_entry_freed_pages(&self, lanes_entered: u64, pages_freed: u64) {
        if lanes_entered > 0 {
            self.entries.fetch_add(lanes_entered, Ordering::Relaxed);
        }
        if pages_freed > 0 {
            self.pages_freed_on_entry
                .fetch_add(pages_freed, Ordering::Relaxed);
        }
    }

    pub(crate) fn record_step(&self, is_spec: bool) {
        if is_spec {
            self.spec_steps.fetch_add(1, Ordering::Relaxed);
        } else {
            self.decode_steps.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(crate) fn record_growth(&self, allocated_pages: u64, skipped_ranks: u64) {
        if allocated_pages > 0 {
            self.owner_only_growth_allocs
                .fetch_add(allocated_pages, Ordering::Relaxed);
        }
        if skipped_ranks > 0 {
            self.owner_only_growth_skips
                .fetch_add(skipped_ranks, Ordering::Relaxed);
        }
    }

    pub(crate) fn record_reassembly(&self, p2p_bytes: u64) {
        self.reassemblies.fetch_add(1, Ordering::Relaxed);
        if p2p_bytes > 0 {
            self.reassembly_p2p_bytes
                .fetch_add(p2p_bytes, Ordering::Relaxed);
        }
    }

    pub(crate) fn record_reassembly_bytes(&self, p2p_bytes: u64) {
        if p2p_bytes > 0 {
            self.reassembly_p2p_bytes
                .fetch_add(p2p_bytes, Ordering::Relaxed);
        }
    }

    /// Abortable lockstep page-ID exchange barrier before BAR1 P2P reassembly.
    pub(crate) fn exchange_pages(
        &self,
        rank: usize,
        report: ShardedKvPageExchangeReport,
    ) -> Result<Arc<ShardedKvPageExchangeBatch>> {
        ensure!(
            rank < self.page_exchange_keys.len(),
            "rank {rank} outside sharded-KV page_exchange_keys {}",
            self.page_exchange_keys.len()
        );
        let key = self.page_exchange_keys[rank]
            .0
            .fetch_add(1, Ordering::Relaxed)
            .saturating_add(1);
        self.page_exchange_board.report(rank, key, report)
    }

    /// Abortable lockstep post-DMA barrier ensuring followers keep shard pages
    /// pinned until every destination rank finishes `stream_sync(p2p_stream)`.
    ///
    /// Atomically clears `lane_ids` from the coordinator's active set on
    /// `batch.all_ok` so every rank observes `has_active_lanes() == false`
    /// identically upon exiting the barrier.
    pub(crate) fn exchange_reassembly_done(
        &self,
        rank: usize,
        lane_ids: &[u64],
        report: ShardedKvReassemblyDoneReport,
    ) -> Result<Arc<ShardedKvReassemblyDoneBatch>> {
        ensure!(
            rank < self.done_keys.len(),
            "rank {rank} outside sharded-KV done_keys {}",
            self.done_keys.len()
        );
        let key = self.done_keys[rank]
            .0
            .fetch_add(1, Ordering::Relaxed)
            .saturating_add(1);
        let batch = self.done_board.report(rank, key, report)?;
        if batch.all_ok {
            self.mark_reassembled(lane_ids);
        }
        Ok(batch)
    }

    /// True when every active sharded lane in `reports` can physically fit back
    /// onto a single rank's `page_table_width` and target rank(s) have enough
    /// `free_pages + reclaimable_pages` to allocate the missing `(W - 1) / W`
    /// reassembly pages without OOM or GPU `PreparedBatch` error 32.
    #[must_use]
    pub(crate) fn reassembly_is_feasible(
        &self,
        reports: &[DualModeRankReport],
        world_size: usize,
        page_tokens: usize,
        widen_only: bool,
    ) -> bool {
        if !self.has_active_lanes() || world_size < 2 {
            return true;
        }
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.active_lanes.is_empty() {
            return true;
        }
        let Some(menu) = guard.menu.as_deref() else {
            return true;
        };
        let group_size = menu.group_size.max(2);
        let single_rank_limit = menu.single_rank_page_table_width;
        let pt = page_tokens.max(1);
        let mut needed_on_rank = vec![0usize; world_size];
        for r in reports {
            for l in &r.lanes {
                if !guard.active_lanes.contains(&l.lane_id) {
                    continue;
                }
                let p = reassembly_logical_pages(reports, l, pt, group_size);
                if single_rank_limit > 0 && p > single_rank_limit {
                    return false;
                }
                if widen_only {
                    if l.owner_rank < world_size {
                        let local = sharded_local_page_count(p, group_size, l.owner_rank);
                        needed_on_rank[l.owner_rank] =
                            needed_on_rank[l.owner_rank].saturating_add(p.saturating_sub(local));
                    }
                } else {
                    for (rank_idx, need) in needed_on_rank
                        .iter_mut()
                        .enumerate()
                        .take(group_size.min(world_size))
                    {
                        let local = sharded_local_page_count(p, group_size, rank_idx);
                        *need = need.saturating_add(p.saturating_sub(local));
                    }
                }
            }
        }
        for r in reports {
            if r.rank < needed_on_rank.len() && needed_on_rank[r.rank] > 0 {
                let avail = r.free_pages.saturating_add(r.reclaimable_pages);
                if avail < needed_on_rank[r.rank] {
                    return false;
                }
            }
        }
        true
    }

    /// Effective per-rank KV footprint for Narrow's `kv_budget_exceeded` check.
    ///
    /// When sharded-KV decode is enabled and every active lane in `reports` is
    /// enrolled, mirrored, decode-ready, within `max_batch`, and shardable
    /// (`consumed_tokens >= W * page_tokens`), entering `EnterShardedKvDecode`
    /// on this step drops `(W - 1) / W` pages on every rank at `0 ms`. Subtracting
    /// the pages that will be freed on entry prevents Narrow from firing
    /// `KvBudgetExceedsNarrowCap` right before sharding unlocks `W×` KV capacity.
    #[must_use]
    pub(crate) fn effective_narrow_fleet_pages(
        &self,
        reports: &[DualModeRankReport],
        world_size: usize,
        page_tokens: usize,
        total_joins: usize,
        active_fleet_pages: usize,
    ) -> usize {
        if !self.is_enabled() || world_size < 2 || total_joins > 0 {
            return active_fleet_pages;
        }
        let max_batch = self.menu_max_batch.load(Ordering::Acquire);
        let group_size = self.menu_group_size.load(Ordering::Acquire);
        if max_batch == 0 || group_size != world_size {
            return active_fleet_pages;
        }
        let pt = page_tokens.max(1);
        let min_shardable_tokens = group_size.saturating_mul(pt);
        if !self.has_active_lanes() {
            let mut total_lanes = 0usize;
            let mut any_spec = false;
            let mut any_dense = false;
            for r in reports {
                if r.deferred_joins > 0 || r.sharded_kv_host_vmm_blocked {
                    return active_fleet_pages;
                }
                for l in &r.lanes {
                    if l.is_prefill
                        || l.next_narrow_prefill.is_some()
                        || l.next_narrow_resume.is_some()
                        || l.narrow_slot.is_none()
                        || !l.mirrored_on_peers
                        || (!l.is_spec_ready && !l.is_dense_ready)
                        || l.consumed_tokens < min_shardable_tokens
                    {
                        return active_fleet_pages;
                    }
                    any_spec |= l.is_spec_ready;
                    any_dense |= l.is_dense_ready;
                    total_lanes += 1;
                    if total_lanes > max_batch || (any_spec && any_dense) {
                        return active_fleet_pages;
                    }
                }
            }
            return if total_lanes == 0 {
                active_fleet_pages
            } else {
                active_fleet_pages.div_ceil(world_size)
            };
        }
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(menu) = guard.menu.as_deref() else {
            return active_fleet_pages;
        };
        if !menu.is_usable() || menu.group_size != world_size {
            return active_fleet_pages;
        }
        let mut total_lanes = 0usize;
        let mut any_spec = false;
        let mut any_dense = false;
        let mut freed_on_entry = 0usize;
        for r in reports {
            if r.deferred_joins > 0 || r.sharded_kv_host_vmm_blocked {
                return active_fleet_pages;
            }
            for l in &r.lanes {
                if l.is_prefill
                    || l.next_narrow_prefill.is_some()
                    || l.next_narrow_resume.is_some()
                    || l.narrow_slot.is_none()
                    || !l.mirrored_on_peers
                    || (!l.is_spec_ready && !l.is_dense_ready)
                    || l.consumed_tokens < min_shardable_tokens
                {
                    return active_fleet_pages;
                }
                any_spec |= l.is_spec_ready;
                any_dense |= l.is_dense_ready;
                total_lanes += 1;
                if !guard.active_lanes.contains(&l.lane_id) {
                    let lane_pages = l.consumed_tokens.div_ceil(pt);
                    let sharded_pages = lane_pages.div_ceil(world_size);
                    freed_on_entry =
                        freed_on_entry.saturating_add(lane_pages.saturating_sub(sharded_pages));
                }
            }
        }
        if total_lanes == 0 || total_lanes > menu.max_batch() || (any_spec && any_dense) {
            return active_fleet_pages;
        }
        if guard.active_lanes.is_empty() {
            active_fleet_pages.div_ceil(world_size)
        } else {
            active_fleet_pages.saturating_sub(freed_on_entry)
        }
    }

    /// Intercept any `WidenImmediate` decision while one or more lanes still
    /// hold `1 / W` sharded KV pages, scheduling `ReassembleShardedKv` first so
    /// `owner_rank` restores canonical full `[0..P)` pages over BAR1 P2P before
    /// followers drop their mirrors.
    #[must_use]
    pub(crate) fn maybe_intercept_widen(
        &self,
        decision: DualModeStepDecision,
    ) -> DualModeStepDecision {
        if let DualModeStepDecision::WidenImmediate {
            generation,
            world_step,
            reason,
            ..
        } = &decision
        {
            if let Some(lane_ids) = self.active_lanes_if_nonempty() {
                return DualModeStepDecision::ReassembleShardedKv {
                    generation: *generation,
                    world_step: *world_step,
                    lane_ids,
                    widen_only: true,
                    then_widen_reason: Some(*reason),
                };
            }
        }
        if matches!(decision, DualModeStepDecision::Done { .. }) {
            self.clear_active_lanes();
        }
        decision
    }

    /// Decide whether a Narrow decode-ready cohort should enter sharded-KV
    /// decode, execute a `cp{G}_*` graph, reassemble back to replicated Narrow,
    /// or continue on unsharded `narrow-*` graphs (`None`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn plan_decode_step(
        &self,
        reports: &[DualModeRankReport],
        world_size: usize,
        page_tokens: usize,
        all_lanes: &[&DualModeLaneReport],
        spec_ready_count: usize,
        dense_ready_count: usize,
        desired_tokens: usize,
        all_width_one_raw: bool,
        any_masked: bool,
        kv_pressure_tight: bool,
        host_vmm_blocked: bool,
    ) -> Option<CpShardedDecodeAction> {
        if !self.is_enabled() && !self.has_active_lanes() {
            return None;
        }
        let is_spec_cohort = spec_ready_count > 0;
        let ready_count = if is_spec_cohort {
            spec_ready_count
        } else {
            dense_ready_count
        };
        if ready_count == 0 {
            return None;
        }
        let pt = page_tokens.max(1);
        if !self.has_active_lanes() {
            // Lock-free, zero-allocation fast exit for steady unsharded Narrow
            // decode steps: skip mutex lock, `ready_lanes` / `unsharded_entries`
            // Vecs, and graph-name `String` clones whenever the cohort is not
            // eligible to enter `cp{G}_*` sharded-KV decode on this step.
            if host_vmm_blocked || !self.is_enabled() {
                return None;
            }
            let max_batch = self.menu_max_batch.load(Ordering::Acquire);
            let group_size = self.menu_group_size.load(Ordering::Acquire);
            if max_batch == 0 || group_size != world_size {
                return None;
            }
            let min_shardable_tokens = group_size.saturating_mul(pt);
            let min_context_tokens = self.menu_min_context_tokens.load(Ordering::Acquire);
            let mut ready_len = 0usize;
            let mut triggers = kv_pressure_tight;
            for &l in all_lanes {
                let ready = if is_spec_cohort {
                    l.is_spec_ready
                } else {
                    l.is_dense_ready
                };
                if ready && l.narrow_slot.is_some() {
                    if !l.mirrored_on_peers || l.consumed_tokens < min_shardable_tokens {
                        return None;
                    }
                    ready_len += 1;
                    if ready_len > max_batch {
                        return None;
                    }
                    if !triggers && l.consumed_tokens >= min_context_tokens {
                        triggers = true;
                    }
                }
            }
            if ready_len == 0 || !triggers {
                return None;
            }
        }
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let active_lanes = &guard.active_lanes;
        let menu = guard.menu.as_deref();
        let Some(menu) = menu.filter(|m| m.is_usable() && m.group_size == world_size) else {
            return (!active_lanes.is_empty()).then(|| {
                CpShardedDecodeAction::ReassembleForNarrow {
                    lane_ids: active_lanes.iter().copied().collect(),
                }
            });
        };

        let min_shardable_tokens = menu.group_size.saturating_mul(pt);
        let mut ready_lanes: Vec<&DualModeLaneReport> = Vec::with_capacity(ready_count);
        for &l in all_lanes {
            let ready = if is_spec_cohort {
                l.is_spec_ready
            } else {
                l.is_dense_ready
            };
            if ready && l.narrow_slot.is_some() {
                ready_lanes.push(l);
            }
        }
        if ready_lanes.is_empty() {
            return None;
        }

        let select_covering =
            |count: usize, cohort_desired: usize, cohort_w1: bool, cohort_masked: bool| {
                let covering_spec: Option<(Option<&str>, &str, usize)> = if is_spec_cohort {
                    let all_width_one = !cohort_masked && cohort_w1;
                    if all_width_one {
                        menu.select_width1(count)
                            .map(|g| (None, g, 1usize))
                            .or_else(|| {
                                menu.select_split(count, cohort_desired).map(|s| {
                                    let cap = if s.proposal_width > 0 {
                                        s.proposal_width
                                    } else {
                                        s.width
                                    };
                                    (
                                        Some(s.proposal_graph.as_str()),
                                        s.verify_graph.as_str(),
                                        cap,
                                    )
                                })
                            })
                    } else {
                        menu.select_split(count, cohort_desired)
                            .map(|s| {
                                let cap = if s.proposal_width > 0 {
                                    s.proposal_width
                                } else {
                                    s.width
                                };
                                (
                                    Some(s.proposal_graph.as_str()),
                                    s.verify_graph.as_str(),
                                    cap,
                                )
                            })
                            .or_else(|| {
                                (!cohort_masked)
                                    .then(|| menu.select_width1(count))
                                    .flatten()
                                    .map(|g| (None, g, 1usize))
                            })
                    }
                } else {
                    None
                };
                let covering_dense: Option<&str> = (!is_spec_cohort)
                    .then(|| menu.select_dense(count))
                    .flatten();
                (covering_spec, covering_dense)
            };

        let within_cap = ready_lanes.len() <= menu.max_batch();
        let all_mirrored = ready_lanes.iter().all(|l| l.mirrored_on_peers);
        let all_shardable_len = ready_lanes
            .iter()
            .all(|l| l.consumed_tokens >= min_shardable_tokens);
        let any_triggers_sharding = ready_lanes
            .iter()
            .any(|l| l.consumed_tokens >= menu.min_context_tokens)
            || kv_pressure_tight;

        let (mut covering_spec, mut covering_dense) = select_covering(
            ready_lanes.len(),
            desired_tokens,
            all_width_one_raw,
            any_masked,
        );
        let has_covering_graph = if is_spec_cohort {
            covering_spec.is_some()
        } else {
            covering_dense.is_some()
        };

        let any_ready_sharded = ready_lanes
            .iter()
            .any(|l| active_lanes.contains(&l.lane_id));
        let any_unsharded = ready_lanes
            .iter()
            .any(|l| !active_lanes.contains(&l.lane_id));

        if host_vmm_blocked
            || !within_cap
            || !all_mirrored
            || !all_shardable_len
            || !has_covering_graph
        {
            if any_ready_sharded {
                // Check whether full Narrow reassembly fits every rank's VRAM and
                // single-rank `page_table_width`; if infeasible (e.g. `> 1x`
                // single-rank context), keep draining ONLY the already-sharded
                // lanes on `cp{G}_*` instead of forcing an impossible OOM/error-32.
                let to_reassemble: Vec<u64> = ready_lanes
                    .iter()
                    .filter(|l| active_lanes.contains(&l.lane_id))
                    .map(|l| l.lane_id)
                    .collect();
                let single_rank_limit = menu.single_rank_page_table_width;
                let mut needed_on_rank = vec![0usize; world_size];
                let mut narrow_reassembly_ok = true;
                for l in &ready_lanes {
                    if !active_lanes.contains(&l.lane_id) {
                        continue;
                    }
                    let p = reassembly_logical_pages(reports, l, pt, menu.group_size);
                    if single_rank_limit > 0 && p > single_rank_limit {
                        narrow_reassembly_ok = false;
                        break;
                    }
                    for (rank_idx, need) in needed_on_rank
                        .iter_mut()
                        .enumerate()
                        .take(menu.group_size.min(world_size))
                    {
                        let local = sharded_local_page_count(p, menu.group_size, rank_idx);
                        *need = need.saturating_add(p.saturating_sub(local));
                    }
                }
                if narrow_reassembly_ok {
                    for r in reports {
                        if r.rank < needed_on_rank.len() && needed_on_rank[r.rank] > 0 {
                            let avail = r.free_pages.saturating_add(r.reclaimable_pages);
                            if avail < needed_on_rank[r.rank] {
                                narrow_reassembly_ok = false;
                                break;
                            }
                        }
                    }
                }
                if narrow_reassembly_ok {
                    return Some(CpShardedDecodeAction::ReassembleForNarrow {
                        lane_ids: to_reassemble,
                    });
                }
                ready_lanes.retain(|l| active_lanes.contains(&l.lane_id) && l.mirrored_on_peers);
                if ready_lanes.is_empty() {
                    return None;
                }
                let pick_sharded_slice = |lanes: &[&DualModeLaneReport]| {
                    let sharded_desired: usize = lanes
                        .iter()
                        .map(|l| {
                            if l.width_one {
                                1
                            } else {
                                l.spec_ceiling.max(1)
                            }
                        })
                        .sum();
                    let sharded_w1 = lanes.iter().all(|l| l.width_one);
                    let sharded_masked = lanes
                        .iter()
                        .any(|l| l.grammar_mask.is_some() || l.mask.is_some());
                    select_covering(lanes.len(), sharded_desired, sharded_w1, sharded_masked)
                };
                let max_take = ready_lanes.len().min(menu.max_batch());
                let mut selected_len = 0usize;
                for take in (1..=max_take).rev() {
                    let (spec_cov, dense_cov) = pick_sharded_slice(&ready_lanes[..take]);
                    let has_cov = if is_spec_cohort {
                        spec_cov.is_some()
                    } else {
                        dense_cov.is_some()
                    };
                    if has_cov {
                        covering_spec = spec_cov;
                        covering_dense = dense_cov;
                        selected_len = take;
                        break;
                    }
                }
                if selected_len > 0 {
                    ready_lanes.truncate(selected_len);
                } else if is_spec_cohort {
                    // When a leading masked sharded lane has no covering split
                    // graph (e.g. a width-1-only menu), drain unmasked sharded
                    // lanes on `cp{G}_*` instead of returning `None` into
                    // unsharded Narrow on `1 / W` page tables.
                    ready_lanes.retain(|l| l.grammar_mask.is_none() && l.mask.is_none());
                    let unmasked_max = ready_lanes.len().min(menu.max_batch());
                    for take in (1..=unmasked_max).rev() {
                        let (spec_cov, dense_cov) = pick_sharded_slice(&ready_lanes[..take]);
                        if spec_cov.is_some() {
                            covering_spec = spec_cov;
                            covering_dense = dense_cov;
                            selected_len = take;
                            break;
                        }
                    }
                    if selected_len > 0 {
                        ready_lanes.truncate(selected_len);
                    } else {
                        return None;
                    }
                } else {
                    return None;
                }
            } else {
                return None;
            }
        } else if any_unsharded {
            if any_ready_sharded || any_triggers_sharding {
                let entries: Vec<(u64, usize)> = ready_lanes
                    .iter()
                    .filter(|l| !active_lanes.contains(&l.lane_id))
                    .map(|l| {
                        (
                            l.lane_id,
                            l.consumed_tokens.div_ceil(pt).max(menu.group_size),
                        )
                    })
                    .collect();
                return Some(CpShardedDecodeAction::Enter {
                    group_size: menu.group_size,
                    entries,
                });
            }
            return None;
        }

        // All ready lanes are already sharded and covered by a `cp{G}_*` graph!
        if is_spec_cohort {
            let (proposal_graph, verify_graph, phase1_cap) = covering_spec?;
            let is_w1 = proposal_graph.is_none();
            let mut cohort = Vec::with_capacity(ready_lanes.len());
            let mut total_rows = 0usize;
            let mut bypass_midpoint = true;
            for l in &ready_lanes {
                let Some(ns) = l.narrow_slot else {
                    continue;
                };
                let desired = if is_w1 || l.width_one {
                    1
                } else {
                    l.spec_ceiling.min(phase1_cap).max(1)
                };
                total_rows += desired;
                if !is_w1 && l.mask.is_some() {
                    bypass_midpoint = false;
                }
                cohort.push(NarrowCohortSlot {
                    lane_id: l.lane_id,
                    owner_rank: l.owner_rank,
                    narrow_slot: ns,
                    desired_tokens: desired,
                    width_one: is_w1 || l.width_one,
                    mask: if is_w1 { None } else { l.mask.clone() },
                });
            }
            Some(CpShardedDecodeAction::RunSpec {
                proposal_graph: proposal_graph.map(str::to_owned),
                verify_graph: verify_graph.to_owned(),
                cohort,
                total_rows,
                bypass_midpoint,
            })
        } else {
            let graph = covering_dense?;
            let cohort = ready_lanes
                .iter()
                .filter_map(|l| {
                    l.narrow_slot.map(|ns| NarrowCohortSlot {
                        lane_id: l.lane_id,
                        owner_rank: l.owner_rank,
                        narrow_slot: ns,
                        desired_tokens: 1,
                        width_one: true,
                        mask: None,
                    })
                })
                .collect();
            Some(CpShardedDecodeAction::RunDecode {
                graph: graph.to_owned(),
                cohort,
            })
        }
    }

    /// Snapshot sharded-KV decode configuration and counters for `/health`.
    #[must_use]
    pub(crate) fn health_snapshot(&self) -> Option<ShardedKvHealthSnapshot> {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let menu = guard.menu.as_deref()?;
        Some(ShardedKvHealthSnapshot {
            enabled: menu.is_usable(),
            group_size: menu.group_size,
            capacities: menu.capacities.clone(),
            min_context_tokens: menu.min_context_tokens,
            active_sharded_lanes: guard.active_lanes.len(),
            entries: self.entries.load(Ordering::Relaxed),
            pages_freed_on_entry: self.pages_freed_on_entry.load(Ordering::Relaxed),
            decode_steps: self.decode_steps.load(Ordering::Relaxed),
            spec_steps: self.spec_steps.load(Ordering::Relaxed),
            owner_only_growth_allocs: self.owner_only_growth_allocs.load(Ordering::Relaxed),
            owner_only_growth_skips: self.owner_only_growth_skips.load(Ordering::Relaxed),
            reassemblies: self.reassemblies.load(Ordering::Relaxed),
            reassembly_p2p_bytes: self.reassembly_p2p_bytes.load(Ordering::Relaxed),
        })
    }
}

/// Actual page count to reassemble for `lane`: production reports carry the
/// grown sharded `state.logical_pages` (consumed + decode/MTP lookahead), while
/// synthetic reports without an active sharded state fall back to consumed pages.
fn reassembly_logical_pages(
    reports: &[DualModeRankReport],
    lane: &DualModeLaneReport,
    page_tokens: usize,
    group_size: usize,
) -> usize {
    reports
        .iter()
        .filter_map(|r| r.sharded_logical_pages.get(&lane.lane_id).copied())
        .max()
        .unwrap_or_else(|| lane.consumed_tokens.div_ceil(page_tokens.max(1)))
        .max(group_size)
}

#[cfg(test)]
mod default_threshold_tests {
    use super::*;
    use std::sync::Arc;
    use std::time::Duration;

    fn make_cp4_menu(sa_extended: bool) -> CpShardedKvGraphMenu {
        CpShardedKvGraphMenu {
            enabled: true,
            group_size: 4,
            capacities: vec![1, 2, 4],
            min_context_tokens: sharded_kv_min_context_tokens_for_package(4, 128, sa_extended),
            single_rank_page_table_width: 0,
            split_pairs: vec![NarrowSplitMenuEntry {
                batch: 1,
                proposal_width: 6,
                width: 16,
                drafts: 5,
                packed: 16,
                proposal_graph: "cp4_packed-proposal1x6-drafts5".to_string(),
                verify_graph: "cp4_packed-verify1x16-drafts5-tokens16".to_string(),
            }],
            width1_graphs: vec![(1, "cp4_speculative1x1".to_string())],
            dense_graphs: vec![(1, "cp4_decode1".to_string())],
        }
    }

    fn make_lane_report(consumed_tokens: usize) -> DualModeLaneReport {
        DualModeLaneReport {
            lane_id: 1,
            owner_rank: 0,
            slot: 0,
            narrow_slot: Some(0),
            generation: 1,
            consumed_tokens,
            pending_token: Some(42),
            penalties_active: false,
            sampling: None,
            budget: 1024,
            eos_count: 1,
            grammar_mask: None,
            is_prefill: false,
            next_narrow_prefill: None,
            next_narrow_resume: None,
            next_wide_prefill_graph: None,
            mirrored_on_peers: true,
            is_spec_ready: true,
            is_dense_ready: false,
            spec_ceiling: 6,
            width_one: false,
            mask: None,
            block_digests: Arc::from([]),
            page_ids: Vec::new(),
        }
    }

    #[test]
    fn default_sharded_kv_threshold_keeps_agentic_34k_on_replicated_narrow_and_triggers_64k() {
        // Non-SA legacy packages keep the exact 4,096-token default (Class A isolation).
        assert_eq!(sharded_kv_min_context_tokens(4, 128), 4_096);
        assert_eq!(
            sharded_kv_min_context_tokens_for_package(4, 128, false),
            4_096
        );
        let non_sa = CpShardedKvCoordinator::new(4, Duration::from_secs(5), None);
        non_sa.install_menu(make_cp4_menu(false));
        let lane_8k = make_lane_report(8_192);
        let lanes_8k = [&lane_8k];
        assert!(
            matches!(
                non_sa.plan_decode_step(
                    &[],
                    4,
                    128,
                    &lanes_8k,
                    1,
                    0,
                    6,
                    false,
                    false,
                    false,
                    false
                ),
                Some(CpShardedDecodeAction::Enter { group_size: 4, .. })
            ),
            "non-SA package must keep legacy 4,096-token entry threshold"
        );

        // SA-extended packages use 49,152 (48 Ki) tokens with the same floor clamp.
        let threshold = sharded_kv_min_context_tokens_for_package(4, 128, true);
        assert_eq!(threshold, 49_152);
        assert_eq!(
            sharded_kv_min_context_tokens_for_package(4, 32_768, true),
            131_072
        );

        let coord = CpShardedKvCoordinator::new(4, Duration::from_secs(5), None);
        coord.install_menu(make_cp4_menu(true));

        // 33,662-token real agentic trace with healthy KV headroom stays on
        // zero-AllGather replicated Narrow TP4 (None -> no sharded entry).
        let lane_34k = make_lane_report(33_662);
        let lanes_34k = [&lane_34k];
        assert!(
            coord
                .plan_decode_step(&[], 4, 128, &lanes_34k, 1, 0, 6, false, false, false, false)
                .is_none(),
            "33,662-token lane without KV pressure must stay on replicated Narrow"
        );

        // Under tight single-rank KV headroom (`kv_pressure_tight == true`),
        // the same 33,662-token lane still enters Row 8 CP4 sharded-KV decode.
        assert!(
            matches!(
                coord.plan_decode_step(&[], 4, 128, &lanes_34k, 1, 0, 6, false, false, true, false),
                Some(CpShardedDecodeAction::Enter { group_size: 4, .. })
            ),
            "33,662-token lane must enter CP4 sharded-KV decode under KV pressure"
        );

        // Fresh coordinator: 49,152-token (48 Ki), 64k, and 128k lanes enter
        // Row 8 CP4 sharded-KV decode automatically even without KV pressure.
        for ctx in [49_152usize, 64_000, 130_850] {
            let fresh = CpShardedKvCoordinator::new(4, Duration::from_secs(5), None);
            fresh.install_menu(make_cp4_menu(true));
            let lane = make_lane_report(ctx);
            let lanes = [&lane];
            assert!(
                matches!(
                    fresh.plan_decode_step(
                        &[],
                        4,
                        128,
                        &lanes,
                        1,
                        0,
                        6,
                        false,
                        false,
                        false,
                        false
                    ),
                    Some(CpShardedDecodeAction::Enter { group_size: 4, .. })
                ),
                "{ctx}-token lane must automatically enter CP4 sharded-KV decode"
            );
        }
    }

    #[test]
    fn reassembly_feasibility_prices_sharded_logical_pages_with_lookahead() {
        const PT: usize = 128;
        let coord = CpShardedKvCoordinator::new(4, Duration::from_secs(5), None);
        let mut menu = make_cp4_menu(true);
        menu.single_rank_page_table_width = 128;
        coord.install_menu(menu.clone());

        let make_reports = |lane: &DualModeLaneReport,
                            free: usize,
                            logical: Option<usize>|
         -> Vec<DualModeRankReport> {
            (0..4)
                .map(|rank| {
                    let mut report = DualModeRankReport {
                        rank,
                        free_pages: free,
                        ..Default::default()
                    };
                    if rank == 0 {
                        report.lanes.push(lane.clone());
                    }
                    if let Some(pages) = logical {
                        report.sharded_logical_pages.insert(lane.lane_id, pages);
                    }
                    report
                })
                .collect()
        };

        // Real `grow_sharded_kv_pages` advances logical_pages from 128 to 129
        // for 6 tokens of MTP lookahead; reassembly must price 129 > width 128.
        let lane = make_lane_report(128 * PT);
        coord.mark_entered(&[lane.lane_id]);
        let with_lookahead = make_reports(&lane, 1024, Some(129));
        let consumed_only = make_reports(&lane, 1024, None);
        assert!(
            !coord.reassembly_is_feasible(&with_lookahead, 4, PT, true),
            "lookahead logical_pages=129 must hold widen against page_table_width=128"
        );
        assert!(
            coord.reassembly_is_feasible(&consumed_only, 4, PT, true),
            "control: consumed-only 128 pages would wrongly allow the widen"
        );
        let lanes = [&lane];
        assert!(
            matches!(
                coord.plan_decode_step(
                    &with_lookahead,
                    4,
                    PT,
                    &lanes,
                    1,
                    0,
                    6,
                    false,
                    false,
                    false,
                    true
                ),
                Some(CpShardedDecodeAction::RunSpec { .. })
            ),
            "full-Narrow reassembly feasibility must also price logical_pages=129"
        );
        assert!(
            matches!(
                coord.plan_decode_step(
                    &consumed_only,
                    4,
                    PT,
                    &lanes,
                    1,
                    0,
                    6,
                    false,
                    false,
                    false,
                    true
                ),
                Some(CpShardedDecodeAction::ReassembleForNarrow { .. })
            ),
            "control: consumed-only 128 pages would wrongly force full reassembly"
        );

        // Headroom: consumed 129 pages needs 96 peer pages on rank 0, while the
        // grown logical 130 page (owned by rank 1) needs 97 > 96 free.
        menu.single_rank_page_table_width = 0;
        coord.install_menu(menu);
        let mut lane129 = make_lane_report(129 * PT);
        lane129.lane_id = lane.lane_id;
        let headroom_with_lookahead = make_reports(&lane129, 96, Some(130));
        let headroom_consumed_only = make_reports(&lane129, 96, None);
        assert!(
            !coord.reassembly_is_feasible(&headroom_with_lookahead, 4, PT, true),
            "lookahead logical_pages=130 must fail 96-page headroom"
        );
        assert!(
            coord.reassembly_is_feasible(&headroom_consumed_only, 4, PT, true),
            "control: consumed-only 129 pages fits 96-page headroom"
        );
    }

    #[test]
    fn sharded_kv_lock_free_fast_paths_match_full_evaluation_across_entry_active_and_reinstall() {
        let coord = CpShardedKvCoordinator::new(4, Duration::from_secs(5), None);
        let mut menu = make_cp4_menu(true);
        menu.capacities = vec![1, 2, 4];
        coord.install_menu(menu.clone());

        // 1. Over-capacity unsharded cohort (`C5 > max_batch=4`): lock-free
        //    `effective_narrow_fleet_pages` returns full pages and `plan_decode_step`
        //    returns `None` even when context exceeds `min_context_tokens`.
        let five_lanes: Vec<DualModeLaneReport> = (0..5)
            .map(|i| {
                let mut l = make_lane_report(64_000);
                l.lane_id = 100 + i as u64;
                l.narrow_slot = Some(i);
                l
            })
            .collect();
        let five_refs: Vec<&DualModeLaneReport> = five_lanes.iter().collect();
        let r0 = DualModeRankReport {
            lanes: five_lanes.clone(),
            ..Default::default()
        };
        let reps_five = [
            r0,
            DualModeRankReport::default(),
            DualModeRankReport::default(),
            DualModeRankReport::default(),
        ];
        assert_eq!(
            coord.effective_narrow_fleet_pages(&reps_five, 4, 128, 0, 2000),
            2000,
            "C5 > max_batch=4 must not discount fleet pages"
        );
        assert!(
            coord
                .plan_decode_step(
                    &reps_five, 4, 128, &five_refs, 5, 0, 30, false, false, true, false
                )
                .is_none(),
            "C5 > max_batch=4 must bypass sharded-KV entry"
        );

        // 2. Active sharded lane + `prune_to_live_lanes`: retains live IDs and
        //    drops departed ones without `BTreeSet` allocation.
        let l_keep = five_lanes[0].clone();
        let l_drop_id = 999u64;
        coord.mark_entered(&[l_keep.lane_id, l_drop_id]);
        assert!(coord.has_active_lanes());
        coord.prune_to_live_lanes(&[&l_keep]);
        assert_eq!(
            coord.active_lanes_if_nonempty(),
            Some(vec![l_keep.lane_id]),
            "prune_to_live_lanes must keep live sharded lanes and drop retired ones"
        );

        // Active sharded lane runs `RunSpec` on steady decode without allocating
        // `unsharded_entries`.
        let action =
            coord.plan_decode_step(&[], 4, 128, &[&l_keep], 1, 0, 6, false, false, false, false);
        assert!(
            matches!(action, Some(CpShardedDecodeAction::RunSpec { .. })),
            "already-sharded lane must run RunSpec directly, got {action:?}"
        );

        // Pruning empty live slice clears active count back to 0.
        coord.prune_to_live_lanes(&[]);
        assert!(!coord.has_active_lanes());

        // 3. Re-installing a disabled menu clears lock-free atomics immediately.
        let mut disabled = menu;
        disabled.enabled = false;
        coord.install_menu(disabled);
        assert!(!coord.is_enabled());
        assert!(coord
            .plan_decode_step(&[], 4, 128, &[&l_keep], 1, 0, 6, false, false, true, false)
            .is_none());
    }
}
