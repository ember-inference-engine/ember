//! Live dual-mode serving execution inside `handle_dp_ep_wave`
//! (`TP-Attention + EP-MoE` narrow <-> `DP-Attention + EP-MoE` wide;
//! `david/ember#998`).
//!
//! Keeps `serve/dp_ep_wave.rs` below the 5,000-line file-size limit and
//! strictly opt-in (Class A: reached ONLY when `world.dual_mode().is_some()`).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use anyhow::{bail, Context, Result};

use super::*;
use crate::dual_mode::digest_cache::DualModeDigestCache;
use crate::dual_mode::live::{
    dual_mode_lane_id, DualModeLaneReport, DualModeOutcomeReport, DualModeRankReport,
    DualModeStepDecision, NarrowCohortSlot, NarrowGraphMenu, NarrowJoinAnnouncement,
    NarrowJoinAssignment, NarrowSamplerMeta, NarrowSplitMenuEntry, Phase2SyncReport,
};
use crate::dual_mode::peer_block_cache::PinnedBlockSource;
use crate::dual_mode::runtime::{DualModeWorldState, NarrowStepOutcome};
#[cfg(test)]
use crate::dual_mode::transfer::PeerCopyBackend;
use crate::dual_mode::transfer::{
    coalesce_local_page_copies, coalesce_peer_page_copies, LiveCommitLane, PinnedPeerBlock,
    ResolvedPageCopy,
};
use crate::dual_mode::{ExecutionMode, WideToNarrowPlan};
use crate::session_cache::BlockDigest;

mod dcp_sharded;
mod dispatch;
mod narrow_cp4_tail;
mod narrow_join_refusal;
mod narrow_packed_prefill;
mod narrow_pipeline;
mod narrow_prefill_chain;
mod narrow_resume;
mod narrow_split;
mod pending_seed;
mod transfer_index;
pub(crate) mod wide_rebalance;

use narrow_pipeline::RankLocalStateOp;
pub(super) use transfer_index::unique_active_lane_pages;
use transfer_index::{
    fast_u64_map, BoundBlockSet, FastU64Map, LivePhysicalSlotIndex, TransferRowBatchCache,
    TRANSFER_RING_DENSE_LIMIT,
};

/// Control decision returned by [`Serving::dual_mode_step_turn`] to the main
/// `handle_dp_ep_wave` loop.
pub(super) enum DualModeLoopControl {
    /// Exit the wave epoch cleanly (`Done`).
    BreakDone,
    /// Step already executed in Narrow mode or transition; continue loop.
    ContinueLoop,
    /// Proceed into this iteration's normal Wide DP4-EP4 step (`dp_ep_agree_step`).
    RunWideStep,
}

/// Lightweight follower-rank mirror of a live request owned by another rank
/// while the fleet executes in [`ExecutionMode::Narrow`].
pub(in crate::serve) struct LiveMirror {
    pub(in crate::serve) state_slot: i64,
    pub(in crate::serve) generation: i64,
    pub(in crate::serve) ids: Arc<Vec<u32>>,
    pub(in crate::serve) sampling: ember_core::stage::Sampling,
    pub(in crate::serve) budget: u32,
    pub(in crate::serve) eos_count: usize,
    pub(in crate::serve) consumed_tokens: usize,
    pub(in crate::serve) pending_token: i64,
    pub(in crate::serve) pages: Vec<i32>,
    /// 1:1 aligned with `pages`: `Some(lease)` when this mirror exclusively
    /// owns that physical page from `kv_pool`; `None` for shared cached binds
    /// or non-pooled CPU tests. Enables zero-copy whole-block harvesting into
    /// `Serving::peer_block_cache` on clean finish or `WidenImmediate`.
    pub(in crate::serve) page_leases: Vec<Option<ember_core::PageLease>>,
    /// Reader pins acquired for `PeerCachedPageBind` entries backing this
    /// mirror's prefix pages (either `CachedPrefix` or `DualModePeerBlockCache`);
    /// released on mirror retirement, `WidenImmediate`, or abort.
    pub(in crate::serve) pinned_blocks: Vec<PinnedBlockSource>,
    /// Whole-block digests of the prompt (`0..(ids.len() / page_tokens)`)
    /// supplied at `NarrowJoin` so `block_digests` populates incrementally as
    /// narrow prefill rungs complete.
    pub(in crate::serve) prompt_blocks: Arc<[BlockDigest]>,
    pub(in crate::serve) block_digests: Vec<BlockDigest>,
    pub(in crate::serve) grammar_mask: Option<Arc<[u32]>>,
}

/// Per-rank in-flight overlapped Phase-1 P2P mirror state.
pub(super) struct RankPhase1Mirror {
    pub(super) pinned_blocks: Vec<(PinnedPeerBlock, PinnedBlockSource)>,
    pub(super) allocated_phase1: Vec<(
        ResolvedPageCopy,
        Option<BlockDigest>,
        Option<ember_core::PageLease>,
    )>,
    pub(super) phase1_bytes: u64,
    pub(super) event_recorded: bool,
}

/// Compact fingerprint of `Serving::cached` head/tail state.
pub(super) type CachedHeadSig = (
    usize,
    u64,
    Option<(i64, usize, bool)>,
    Option<(i64, usize, bool)>,
);

/// Per-rank state owned for the lifetime of one dual-mode epoch inside
/// `handle_dp_ep_wave`.
pub(in crate::serve) struct DualModeEpochState {
    pub(super) dual_mode: Arc<DualModeWorldState>,
    pub(in crate::serve) narrow_slots_by_lane: BTreeMap<u64, usize>,
    pub(in crate::serve) enrolled_lanes: BTreeSet<u64>,
    pub(in crate::serve) mirrored_lanes: BTreeSet<u64>,
    pub(in crate::serve) mirrors: BTreeMap<u64, LiveMirror>,
    pub(super) sharded_kv_lanes: BTreeMap<u64, dcp_sharded::ShardedKvLaneState>,
    /// Deferred chunk-0 and chain-boundary Engram lookahead arms for follower
    /// `LiveMirror`s indexed by `lane_id`, enabling 4-rank coalesced
    /// `SharedEngramGather` on every Narrow prefill chain entry.
    pub(super) mirror_prearmed: BTreeMap<u64, PrearmedEngram>,
    /// Restored narrow slots whose device `request_pending_token[slot]` must be
    /// seeded once on the first post-restore narrow speculative launch (`restore*`
    /// leaves `request_pending_token` at `-1`).
    pub(super) pending_seed_by_lane: BTreeMap<u64, u32>,
    #[cfg(test)]
    pub(super) flushed_pending_seeds: Vec<(i64, u32)>,
    /// Owned lanes cancelled after `exchange_outcomes` (e.g. client TCP hang-up
    /// inside post-barrier `publish_mtp_round`), emitted as `finished: true` on
    /// the next outcome exchange so peer ranks release their `LiveMirror`s.
    pub(super) deferred_retired_lanes: Vec<u64>,
    pub(super) phase1: Option<RankPhase1Mirror>,
    pub(super) p2p_stream: Option<u64>,
    pub(super) phase1_event: Option<u64>,
    pub(super) narrow_menu: Arc<NarrowGraphMenu>,
    pub(in crate::serve) digests: DualModeDigestCache,
    /// Last `DualModeWorldState::retired_mirror_seq` already applied to
    /// `self.mirrors` on this rank.
    pub(super) seen_retired_seq: u64,
    /// Last `cached_head_sig` synced into `DualModeWorldState` parked checkpoints.
    pub(super) last_synced_cached_sig: Option<CachedHeadSig>,
    /// Cached narrow DSML mask snapshots keyed by `(slot, generation, committed_len)`
    /// to avoid cloning `MaskLane` / `NativeParser` on non-advancing rounds.
    pub(super) narrow_mask_cache:
        BTreeMap<u64, (i64, i64, usize, Option<Arc<crate::serve::MaskLane>>)>,
    /// Reusable completion-table / pending-word readback scratch buffers for
    /// `run_narrow_spec_step`.
    pub(super) narrow_read_table: Vec<u8>,
    pub(super) narrow_read_pending: Vec<i64>,
    /// Exact zero-alloc cache of `(slot, in_use, parent_slot, lease_len)` ->
    /// `idle_cached_reclaimable_pages()` so steady Narrow decode waves skip
    /// per-step `HashMap` allocation when `self.cached` has not mutated.
    pub(super) reclaimable_sig: Vec<(i64, bool, Option<i64>, usize)>,
    pub(super) reclaimable_cached: usize,
    pub(super) reclaimable_valid: bool,
    /// Pin changes and TTL expiry do not mutate the cached ring.
    reclaimable_pins:
        Option<Arc<std::collections::HashSet<crate::serve::continuations::AnchorPinKey>>>,
    /// Last `(ring_id, reclaim or full generation, vmm_page_swap_epoch, vram_limit)`
    /// verified by `cached_idle_reclaimable_pages`, enabling an O(1) steady-step skip
    /// without scanning `self.cached`.
    pub(super) reclaimable_ring_key: Option<(u64, u64, u64, Option<u32>)>,
    /// Last `vmm_migration_epoch()` synced into `DualModeWorldState`'s parked
    /// checkpoint index (includes settled-promotion `parked_resync_epoch` bumps
    /// without invalidating `epoch.digests`'s page-swap index).
    pub(super) last_synced_vmm_parked_epoch: u64,
    /// Cached maximum split verifier width across `narrow_menu.split_pairs`,
    /// avoiding a per-step linear scan of `narrow_menu.split_pairs` on every
    /// `build_dual_mode_report` and `apply_mirror_outcomes`.
    pub(super) narrow_max_split_width: usize,
    /// Wall duration (µs) of the most recent `build_dual_mode_report` +
    /// `agree_step` boundary, forwarded into Rank 0's narrow
    /// `SplitDepthController::extra_host_us` for parity with TP4's
    /// `plan_board_wait_us`.
    pub(super) last_step_agree_us: u64,
}

impl DualModeEpochState {
    #[inline]
    #[must_use]
    pub(super) fn lookahead_tokens(&self, policy_draft_tokens: usize) -> usize {
        policy_draft_tokens
            .saturating_add(1)
            .max(self.narrow_max_split_width)
            .max(1)
    }

    #[cfg(test)]
    pub(in crate::serve) fn new(
        dual_mode: Arc<DualModeWorldState>,
        narrow_menu: NarrowGraphMenu,
    ) -> Self {
        Self::with_digests(dual_mode, narrow_menu, DualModeDigestCache::default())
    }

    pub(in crate::serve) fn with_digests(
        dual_mode: Arc<DualModeWorldState>,
        narrow_menu: NarrowGraphMenu,
        mut digests: DualModeDigestCache,
    ) -> Self {
        digests.clear_lanes();
        let seen_retired_seq = dual_mode.retired_mirror_seq();
        let narrow_max_split_width = narrow_menu
            .split_pairs
            .iter()
            .map(|e| e.width)
            .max()
            .unwrap_or(0);
        Self {
            dual_mode,
            narrow_slots_by_lane: BTreeMap::new(),
            enrolled_lanes: BTreeSet::new(),
            mirrored_lanes: BTreeSet::new(),
            mirrors: BTreeMap::new(),
            sharded_kv_lanes: BTreeMap::new(),
            mirror_prearmed: BTreeMap::new(),
            pending_seed_by_lane: BTreeMap::new(),
            #[cfg(test)]
            flushed_pending_seeds: Vec::new(),
            deferred_retired_lanes: Vec::new(),
            phase1: None,
            p2p_stream: None,
            phase1_event: None,
            narrow_menu: Arc::new(narrow_menu),
            digests,
            seen_retired_seq,
            last_synced_cached_sig: None,
            narrow_mask_cache: BTreeMap::new(),
            narrow_read_table: Vec::new(),
            narrow_read_pending: Vec::new(),
            reclaimable_sig: Vec::new(),
            reclaimable_cached: 0,
            reclaimable_valid: false,
            reclaimable_pins: None,
            reclaimable_ring_key: None,
            last_synced_vmm_parked_epoch: 0,
            narrow_max_split_width,
            last_step_agree_us: 0,
        }
    }

    pub(super) fn cleanup_cuda_handles(&mut self, cuda: &ember_cuda::Cuda) {
        if let Some(ev) = self.phase1_event.take() {
            let _ = cuda.event_destroy(ev);
        }
        if let Some(st) = self.p2p_stream.take() {
            let _ = cuda.stream_destroy(st);
        }
    }
}

/// Chunk cap a re-staged narrow prefill ladder keeps.
///
/// `narrow_max` is the widest declared serial `narrow-*` prefill rung (`None`
/// when the package embeds none, which keeps the previous uncapped behavior).
/// `staged_chunk` is the widest window the admission staged; it identifies
/// which cap that admission used because both caps and the prompt bound it.
fn narrow_prefill_chunk(
    narrow_max: Option<usize>,
    admission_chunk: usize,
    boot_chunk: usize,
    staged_chunk: usize,
) -> Option<usize> {
    let narrow_max = narrow_max?;
    let admission = admission_chunk.max(1);
    let boot = boot_chunk.max(1);
    let chunk = if staged_chunk > admission {
        boot
    } else {
        admission
    };
    Some(narrow_max.min(chunk))
}

/// Remaining output token budget for a live lane (`>= 1`) so Phase-2c
/// `restore*` on both relocated owners and mirrored peers stages the exact
/// remaining `admission_max_new_tokens`.
pub(in crate::serve) fn lane_remaining_budget(lane: &Live) -> u32 {
    lane.mtp
        .as_ref()
        .map_or_else(
            || lane.budget.saturating_sub(lane.generated as u32),
            |s| {
                u32::try_from(s.limits.max_new_tokens.saturating_sub(s.lane.generated))
                    .unwrap_or(u32::MAX)
            },
        )
        .max(1)
}

/// Whether a lane's resolved sampling block enables repetition, presence, or
/// frequency penalties and therefore depends on the per-slot token histogram
/// (`admission_histogram`, ValueSource 28).
#[inline]
pub(super) fn sampling_has_active_penalties(sampling: &ember_core::stage::Sampling) -> bool {
    sampling.has_active_penalties()
}

/// Device-visible `admission_eos_count` matching a live lane's `EosPolicy`
/// (`0` when `ignore_eos` or `min_tokens > generated`, else `default_eos_count`).
pub(in crate::serve) fn lane_device_eos_count(lane: &Live, default_eos_count: usize) -> usize {
    if let Some(sidecar) = lane.mtp.as_ref() {
        if sidecar.limits.eos.ignore_eos || sidecar.limits.eos.min_tokens > sidecar.lane.generated {
            0
        } else {
            sidecar.limits.eos_ids.len()
        }
    } else if lane.eos.ignore_eos || lane.eos.min_tokens > lane.generated {
        0
    } else {
        default_eos_count
    }
}

/// Rebase an owner's MTP sidecar after Phase-2c `restore*` resets the
/// destination slot's device `generated` counter to `0`, advances its device
/// `Generation[slot]` epoch to `new_generation`, and stages
/// `admission_max_new_tokens = remaining_budget`.
///
/// Preserves cumulative billing (`usage`), published content (`text`),
/// `consumed`, `pending`, `stop_strings`, and `last_sequence` while keeping
/// `record.generated - lane.generated == record.emitted` and
/// `record.generation == lane.generation` exact so the first post-restore
/// narrow round never faults with `RoundFault::GeneratedDelta` or
/// `RoundFault::Generation`.
pub(in crate::serve) fn rebase_sidecar_after_restore(
    sidecar: &mut crate::mtp_serve::ServingLane,
    remaining_budget: usize,
    new_generation: i64,
) {
    let prior_generated = sidecar.lane.generated;
    sidecar.lane.generation = new_generation;
    sidecar.lane.generated = 0;
    sidecar.limits.max_new_tokens = remaining_budget.max(1);
    sidecar.limits.eos.min_tokens = sidecar
        .limits
        .eos
        .min_tokens
        .saturating_sub(prior_generated);
}

/// Detect a landed device-side `restore*` refusal (`status == 3` with this
/// exact launch's `generation` and `sequence`) on the initial completion read
/// so fail-soft diagnostic callers (e.g. Gate G0.5 Probe 1b) avoid eight
/// pointless stale-readback recopies.
pub(in crate::serve) fn restore_header_fast_device_refusal(
    first: &Result<ember_core::completion::RecordHeader>,
    generation: i64,
    seq: i64,
) -> Option<(i64, i64)> {
    let Ok(hdr) = first else {
        return None;
    };
    (hdr.generation == generation && hdr.sequence == seq && hdr.status == 3)
        .then_some((hdr.status, hdr.error))
}

/// Dispatch one P2P copy op either through the real CUDA driver (`Cuda::copy_peer_async`)
/// or through an installed `MockVramPeerBackend` in CPU 4-rank tests.
fn run_peer_copy_op(
    serving: &Serving,
    dm: &DualModeWorldState,
    stream: u64,
    dst_va: u64,
    dst_ctx: u64,
    src_va: u64,
    src_ctx: u64,
    bytes: usize,
) -> Result<()> {
    #[cfg(test)]
    if let Some(mock) = dm.test_backend() {
        return mock.copy_peer_async(
            serving.rank,
            stream,
            dst_va,
            dst_ctx,
            src_va,
            src_ctx,
            bytes,
        );
    }
    let _ = dm;
    if serving.s.session.is_none() {
        return Ok(());
    }
    serving
        .s
        .cuda
        .copy_peer_async(stream, dst_va, dst_ctx, src_va, src_ctx, bytes)
}

/// Dispatch one intra-rank D2D copy either through `Cuda::copy_dtod_async`
/// or through an installed `MockVramPeerBackend` in CPU 4-rank tests.
fn run_local_dtod_op(
    serving: &Serving,
    dm: &DualModeWorldState,
    stream: u64,
    dst_va: u64,
    src_va: u64,
    bytes: usize,
) -> Result<()> {
    #[cfg(test)]
    if let Some(mock) = dm.test_backend() {
        return mock.copy_dtod_async(serving.rank, stream, dst_va, src_va, bytes);
    }
    let _ = dm;
    if serving.s.session.is_none() {
        return Ok(());
    }
    serving
        .s
        .cuda
        .copy_dtod_async(stream, dst_va, src_va, bytes)
}

impl Serving {
    /// Whether a single-lane prefill graph is complete (`FullMainOnly`: runs
    /// all 40 main MoE layers, e.g. `prefill128`, `prefill256`,
    /// `terminal_prefill512..4096`, or `narrow-terminal_prefill*`) vs
    /// encoder-only (`EncoderOnly`: stops at the YOCO boundary).
    #[cfg(test)]
    pub(crate) fn dp_ep_prefill_is_complete(&self, graph: &str) -> bool {
        self.dp_ep_graph_index().resolve(graph).is_complete_prefill
    }

    /// Cheapest declared wide zero-live fallback graphs for heterogeneous
    /// `FullMainOnly` and `EncoderOnly` steps respectively (strictly excluding
    /// embedded `narrow-*` graphs so wide boots never elect a narrow graph).
    pub(in crate::serve) fn dp_ep_zero_live_graphs(&self) -> (Option<Arc<str>>, Option<Arc<str>>) {
        let graph_index = self.dp_ep_graph_index();
        let full_main = graph_index
            .dense_decode_graph(1)
            .map(Arc::<str>::from)
            .or_else(|| {
                self.dp_ep_spec_width_one_graph_for(1)
                    .map(|g| Arc::<str>::from(g.name.as_str()))
            })
            .or_else(|| graph_index.wide_zero_live_prefill_full().cloned());
        let encoder_only = graph_index.wide_zero_live_encoder().cloned();
        (full_main, encoder_only)
    }

    /// Cheapest declared wide two-strip (`cap >= min_tokens && cap % 2 == 0`)
    /// zero-live fallback graphs for two-strip TBO heterogeneous `FullMainOnly`
    /// and `EncoderOnly` steps respectively.
    pub(in crate::serve) fn dp_ep_zero_live_two_strip_graphs(
        &self,
        min_tokens: usize,
    ) -> (Option<Arc<str>>, Option<Arc<str>>) {
        if min_tokens == 0 {
            return (None, None);
        }
        let graph_index = self.dp_ep_graph_index();
        (
            graph_index.wide_zero_live_prefill_two_strip(true, min_tokens),
            graph_index.wide_zero_live_prefill_two_strip(false, min_tokens),
        )
    }

    /// Publish this rank's non-poisoned `self.cached` session checkpoints into
    /// `DualModeWorldState` so returning multi-turn prompts arriving on any
    /// rank in Narrow mode can hydrate single-rank Wide checkpoints over P2P.
    pub(in crate::serve) fn cached_head_sig(&self) -> CachedHeadSig {
        (
            self.cached.len(),
            self.prefix_seq,
            self.cached
                .front()
                .map(|e| (e.slot, e.key.prefix.tokens.len(), e.poisoned)),
            self.cached
                .back()
                .map(|e| (e.slot, e.key.prefix.tokens.len(), e.poisoned)),
        )
    }

    pub(in crate::serve) fn sync_parked_checkpoints_to_dual_mode(
        &self,
        epoch: &mut DualModeEpochState,
    ) {
        self.sync_parked_checkpoints_inner(epoch, true);
    }

    /// Publish this rank's parked checkpoints into `DualModeWorldState`'s
    /// authoritative per-rank cache and prune retired Narrow published heads
    /// without duplicating `epoch.digests.refresh_entries_versioned`.
    ///
    /// Every live reader of `epoch.digests`'s cached block index
    /// (`build_dual_mode_report`, Phase-1/Phase-2b mirroring,
    /// `apply_narrow_joins`, `try_wide_rebalance_step`, and `cp_warm_hydrate`)
    /// refreshes `epoch.digests` on demand via `refresh_cached_with_peer*`.
    /// Skipping the eager rebuild here avoids scanning and rebuilding
    /// `epoch.digests` on every `wide_cached_changed` Wide step while keeping
    /// `epoch.digests.vmm_tier_state()` synchronized in O(1).
    pub(in crate::serve) fn sync_parked_checkpoints_published_only(
        &self,
        epoch: &mut DualModeEpochState,
    ) {
        self.sync_parked_checkpoints_inner(epoch, false);
    }

    fn sync_parked_checkpoints_inner(
        &self,
        epoch: &mut DualModeEpochState,
        refresh_epoch_digests: bool,
    ) {
        let page_tokens = self.page_tokens.max(1);
        let sig = self.cached_head_sig();
        let vmm_limit = self.vmm_vram_page_limit();
        let vmm_page_epoch = self.vmm_page_swap_epoch();
        let vmm_parked_epoch = self.vmm_migration_epoch();
        let ring_key = (self.cached.ring_id(), self.cached.digest_epoch());
        epoch.digests.sync_vmm_tier_state(vmm_limit, vmm_page_epoch);
        if refresh_epoch_digests {
            let _ = epoch
                .digests
                .refresh_entries_versioned(&self.cached, ring_key, page_tokens);
        }
        let overflow_epoch = self.poll_wide_parked_overflow_epoch();
        epoch
            .dual_mode
            .sync_rank_wide_parked_checkpoints_with_sources(
                self.rank,
                sig,
                ring_key,
                &self.cached,
                page_tokens,
                self.mtp,
                vmm_limit,
                vmm_parked_epoch,
                overflow_epoch,
                |slot| self.wide_parked_snapshot_source(slot),
                crate::dual_mode::runtime::ParkedCheckpointSyncMode::Incremental,
            );
        epoch.last_synced_cached_sig = Some(sig);
        epoch.last_synced_vmm_parked_epoch = vmm_parked_epoch;
        // O(1) residency lookups via `ResidentChainIndex`; the lazy
        // `LivePhysicalSlotIndex` fallback is built only when the index is
        // unsynced or has duplicate slots.
        let mut fallback_index: Option<LivePhysicalSlotIndex> = None;
        epoch
            .dual_mode
            .prune_narrow_published_heads(self.rank, |slot| {
                self.narrow_published_head_resident(slot, &mut fallback_index)
            });
    }

    /// Build the static menu of embedded `narrow-*` speculative and dense decode
    /// graphs declared by this dual-mode package.
    pub(in crate::serve) fn build_narrow_graph_menu(&self) -> NarrowGraphMenu {
        let mut split_pairs = Vec::new();
        let mut width1_graphs = Vec::new();
        if let Some(cat) = self.narrow_mtp_catalog.as_ref() {
            let plan = self.s.session.as_ref().map(|s| &s.plan);
            #[cfg(test)]
            let plan = self.plan_override.as_ref().or(plan);
            let split_requires_packed_mask = plan.is_some_and(|plan| {
                plan.buffers
                    .iter()
                    .any(|buffer| buffer.name == "packed_grammar_mask")
            });
            // Never launch split verifiers that read the zero-initialized
            // `packed_grammar_mask` buffer when packed masks are inactive;
            // fall back cleanly to width-1 narrow graphs or Wide fused
            // execution instead of `device error 1`.
            let allow_split = self.packed_masks.is_some() || !split_requires_packed_mask;
            let max_packed = self.mtp_policy.max_verification_tokens;
            if allow_split {
                for verify in cat.split_verifiers() {
                    if max_packed > 0 && verify.graph.packed > max_packed {
                        continue;
                    }
                    if let Some(proposal) = cat
                        .split_proposals()
                        .iter()
                        .find(|p| narrow_split_proposal_matches_verify(p.graph, verify.graph))
                    {
                        split_pairs.push(NarrowSplitMenuEntry {
                            batch: verify.graph.batch,
                            proposal_width: proposal.graph.width,
                            width: verify.graph.width,
                            drafts: verify.graph.drafts,
                            packed: verify.graph.packed,
                            proposal_graph: proposal.name.clone(),
                            verify_graph: verify.name.clone(),
                        });
                    }
                }
            }
            for g in cat.graphs() {
                if g.graph.width == 1 {
                    width1_graphs.push((g.graph.batch, g.name.clone()));
                }
            }
        }
        let mut dense_graphs = Vec::new();
        let mut resume_graphs = Vec::new();
        let mut has_narrow_prefill = false;
        for g in &self.contracts.model.graphs {
            let Some(tail) = ember_core::strip_narrow_graph_prefix(&g.name) else {
                continue;
            };
            if g.kind == crate::contract_stage::kind::DECODE {
                let width = crate::decode_batch::graph_width(tail)
                    .map_or_else(|| parse_prefill_capacity(tail), |w| w as usize);
                if width > 0 {
                    dense_graphs.push((width, g.name.clone()));
                }
            } else if g.kind == crate::contract_stage::kind::RESUME {
                let width = tail
                    .strip_prefix("resume")
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(0);
                if width > 0 {
                    resume_graphs.push((width, g.name.clone()));
                }
            } else if crate::contract_stage::kind::is_prefill(g.kind)
                && !crate::prefill_policy::is_packed_prefill(tail)
            {
                has_narrow_prefill = true;
            }
        }
        resume_graphs.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let prefill_batches = if self.prefill_batch == crate::prefill_batch::PrefillBatch::Off {
            Vec::new()
        } else if self.contracts.model.graphs.is_empty() {
            self.narrow_prefill_batches.clone()
        } else {
            self.narrow_prefill_batches
                .iter()
                .filter(|bg| {
                    self.contracts.model.graphs.iter().any(|g| {
                        g.name == bg.name && crate::contract_stage::kind::is_prefill(g.kind)
                    })
                })
                .cloned()
                .collect()
        };
        let prefill_shared_sampling = !prefill_batches.is_empty()
            && crate::serve::packed_prefill::packed_graphs_bind_shared_sampling(
                &prefill_batches,
                &self.contracts.model.graphs,
            );
        let resume_shared_sampling = resume_graphs.iter().any(|(_, name)| {
            self.contracts
                .model
                .graphs
                .iter()
                .find(|g| g.name == *name)
                .is_some_and(crate::contract_stage::has_shared_sampling_input)
        });
        NarrowGraphMenu {
            split_pairs,
            width1_graphs,
            dense_graphs,
            resume_graphs,
            resume_shared_sampling,
            prefill_batches,
            prefill_batch_require: self.prefill_batch
                == crate::prefill_batch::PrefillBatch::Require,
            prefill_shared_sampling,
            has_narrow_prefill,
        }
    }

    /// Maximum chunk capacity supported by declared non-packed, non-piped
    /// `narrow-prefill*` / `narrow-terminal_prefill*` graphs. Used to clamp
    /// owner prefill ladders staged for Narrow mode so no chunk exceeds narrow
    /// graph capacity (avoiding `prefill8192-pipe` overflow on narrow 4096 caps).
    pub(super) fn narrow_max_prefill_chunk(&self) -> Option<usize> {
        self.dp_ep_graph_index().narrow_max_prefill_chunk()
    }

    /// Select the narrowest declared `narrow-prefill*` / `narrow-terminal_prefill*`
    /// graph covering `tokens` (preferring complete ladder prefills when `is_final`
    /// is true and encoder-only twins otherwise). Returns `None` if no declared
    /// narrow graph has capacity `>= tokens` rather than overflowing a smaller graph.
    #[cfg(test)]
    pub(super) fn narrow_prefill_graph_for(
        &self,
        tokens: usize,
        is_final: bool,
        no_mtp: bool,
    ) -> Option<String> {
        self.dp_ep_graph_index()
            .narrow_prefill_graph_for(tokens, is_final, no_mtp)
            .map(str::to_owned)
    }

    /// Release all cached reader pins and epoch-local CUDA handles owned by a
    /// `DualModeEpochState`, preserving `Serving`'s boot-allocated P2P handles.
    pub(super) fn cleanup_dual_mode_epoch(&mut self, epoch: &mut DualModeEpochState) {
        self.drain_async_wide_peer_hydration_blocking();
        epoch.dual_mode.clear_rank_narrow_pioneers(self.rank);
        if let Some(p1) = epoch.phase1.take() {
            let _ = self.abort_rank_phase1_local(epoch, p1);
        } else {
            self.release_phase1_source_hold();
        }
        self.clear_all_mirrors(epoch, false);
        if epoch.p2p_stream == self.dual_mode_p2p_stream {
            epoch.p2p_stream = None;
        }
        if epoch.phase1_event == self.dual_mode_phase1_event {
            epoch.phase1_event = None;
        }
        if let Some(session) = self.s.session.as_ref() {
            epoch.cleanup_cuda_handles(&session.cuda);
        }
    }

    fn finish_prefill_early_publication(&mut self, lives: &mut [Live], has_dual_mode: bool) {
        self.publish_early_prefill_prefixes(lives);
        if has_dual_mode {
            return;
        }
        for lane in lives.iter_mut() {
            if lane.shared_head_pioneer.is_some()
                && (lane.early_prefix_slot.is_some()
                    || (lane.prefill.is_none() && lane.mtp_prefill.is_none()))
            {
                lane.shared_head_pioneer = None;
            }
        }
    }

    /// Sync any newly published cold shared-head pioneer checkpoint into
    /// `DualModeWorldState` *before* advertising `note_narrow_published_head`
    /// and reconciling `rank`'s active fleet pioneer claims so sibling ranks
    /// immediately observe the parked checkpoint on `NarrowJoin`.
    pub(super) fn reconcile_narrow_pioneer_publications(
        &self,
        epoch: &mut DualModeEpochState,
        lives: &mut [Live],
    ) {
        // No pioneer means no possible live claim. Still reconcile an
        // empty set so a departed lane cannot strand its owner's bit.
        let Some(first) = lives
            .iter()
            .position(|lane| lane.shared_head_pioneer.is_some())
        else {
            epoch
                .dual_mode
                .sync_rank_narrow_pioneers(self.rank, std::iter::empty());
            return;
        };
        let lives = &mut lives[first..];
        let any_ready = lives.iter().any(|lane| {
            lane.shared_head_pioneer.is_some()
                && (lane.early_prefix_slot.is_some()
                    || (lane.prefill.is_none() && lane.mtp_prefill.is_none()))
        });
        if any_ready {
            self.sync_parked_checkpoints_if_dirty(epoch);
            for lane in lives.iter_mut() {
                if lane.early_prefix_slot.is_some()
                    || (lane.prefill.is_none() && lane.mtp_prefill.is_none())
                {
                    if let Some(key) = lane.shared_head_pioneer.take() {
                        if let Some(slot) = lane.early_prefix_slot {
                            if !self.overflow_virtual(slot)
                                && self.cached_slot_covers(slot, key.boundary)
                            {
                                epoch.dual_mode.note_narrow_published_head(
                                    self.rank,
                                    slot,
                                    key.as_narrow_key(),
                                );
                            }
                        }
                    }
                }
            }
        }
        epoch.dual_mode.sync_rank_narrow_pioneers(
            self.rank,
            lives.iter().filter_map(|l| {
                l.active_shared_head_pioneer()
                    .map(SharedHeadKey::as_narrow_key)
            }),
        );
    }

    /// Advance leading rank-local maintenance rungs (`init*`/`restore*`/
    /// `snapshot*`/`resume*`), deferring newly admitted unenrolled lanes (and
    /// mirrored exact-resume lanes awaiting lockstep `narrow-resume*`) while
    /// executing in [`ExecutionMode::Narrow`].
    pub(super) fn advance_dp_ep_local_rungs_for_mode(
        &mut self,
        lives: &mut Vec<Live>,
        dual_epoch: Option<&DualModeEpochState>,
    ) -> Result<()> {
        if !lives
            .iter()
            .any(|l| !l.done && (l.prefill.is_some() || l.mtp_prefill.is_some()))
        {
            self.finish_prefill_early_publication(lives, dual_epoch.is_some());
            if dual_epoch.is_some() {
                self.sync_submission_past_live_lanes(lives);
            }
            return Ok(());
        }
        let Some(de) = dual_epoch.filter(|de| de.dual_mode.active_mode() == ExecutionMode::Narrow)
        else {
            let res = self.advance_dp_ep_local_rungs(lives);
            if res.is_ok() {
                self.finish_prefill_early_publication(lives, dual_epoch.is_some());
            }
            if dual_epoch.is_some() {
                self.sync_submission_past_live_lanes(lives);
            }
            return res;
        };
        let has_narrow_resume = !de.narrow_menu.resume_graphs.is_empty();
        let mut deferred = Vec::new();
        let mut enrolled = Vec::with_capacity(lives.len());
        for lane in std::mem::take(lives) {
            let lid = dual_mode_lane_id(self.rank, lane.lane_uid);
            let defer_unenrolled = !lane.done && !de.enrolled_lanes.contains(&lid);
            let defer_narrow_resume = !lane.done
                && has_narrow_resume
                && de.mirrored_lanes.contains(&lid)
                && self.next_rung_is_resume(&lane);
            if defer_unenrolled || defer_narrow_resume {
                deferred.push(lane);
            } else {
                enrolled.push(lane);
            }
        }
        let res = self.advance_dp_ep_local_rungs(&mut enrolled);
        enrolled.extend(deferred);
        *lives = enrolled;
        if res.is_ok() {
            self.finish_prefill_early_publication(lives, true);
        }
        self.sync_submission_past_live_lanes(lives);
        res
    }

    /// Keep `self.submission` at or above every live lane's committed MTP
    /// `last_sequence` after rank-local `advance_dp_ep_local_rungs` drains a
    /// trailing prompt-end `snapshot*` or exact-resume `resume*` rung (which
    /// stages its own ladder `report.sequence` ahead of `self.submission`).
    #[inline]
    fn sync_submission_past_live_lanes(&mut self, lives: &[Live]) {
        for lane in lives {
            if !lane.done {
                if let Some(last_seq) = lane.mtp.as_ref().and_then(|s| s.lane.last_sequence) {
                    self.submission = self.submission.max(last_seq);
                }
            }
        }
    }

    /// Ensure every follower `LiveMirror` holds enough leased physical KV pages
    /// for its next speculative/decode launch (`consumed_tokens + lookahead`)
    /// BEFORE launching on GPU. Returns `true` if `self.kv_pool` is exhausted
    /// so the world coordinator can widen cleanly (`WidenImmediate`, 0 B, 0 ms).
    pub(in crate::serve) fn grow_narrow_mirror_pages(
        &mut self,
        epoch: &mut DualModeEpochState,
    ) -> bool {
        if epoch.mirrors.is_empty() {
            return false;
        }
        let page_tokens = self.page_tokens.max(1);
        let lookahead = epoch.lookahead_tokens(self.mtp_policy.draft_tokens);
        let mut fallback_page = 900u32;
        for (&lid, mirror) in &mut epoch.mirrors {
            if epoch.sharded_kv_lanes.contains_key(&lid) {
                continue;
            }
            let needed = mirror
                .consumed_tokens
                .saturating_add(lookahead)
                .div_ceil(page_tokens)
                .max(1);
            let missing = needed.saturating_sub(mirror.pages.len());
            if missing > 0 {
                match self.alloc_rank_mirror_pages_for_write(missing, &mut fallback_page) {
                    Ok(added) => {
                        for (pid, lease) in added {
                            mirror.pages.push(pid as i32);
                            mirror.page_leases.push(lease);
                        }
                    }
                    Err(_) => return true,
                }
            }
        }
        false
    }

    /// Chunk cap for a re-staged narrow prefill ladder.
    ///
    /// The admission that staged this lane already chose its chunk: the boot
    /// `--prefill-chunk` for the initial wave, `--admission-prefill-chunk` for a
    /// continuous join. Re-staging exists to move the lane onto its narrow slot,
    /// not to re-cut the ladder, so keep the admission's chunk and clamp it to
    /// the widest declared serial `narrow-*` prefill rung (no launch may exceed
    /// a graph the package signed).
    ///
    /// A ladder whose widest staged window is larger than the join cap came
    /// from the boot chunk (the initial wave); a narrower or equal one came
    /// from the join cap. Windows are bounded by both the cap and the prompt,
    /// so a short initial-wave prompt classified as a join re-cuts to the same
    /// rung under either cap.
    fn narrow_prefill_cap(&self, staged_chunk: usize) -> Option<usize> {
        narrow_prefill_chunk(
            self.narrow_max_prefill_chunk(),
            self.admission_prefill_chunk,
            usize::try_from(self.prefill_chunk).unwrap_or(usize::MAX),
            staged_chunk,
        )
    }

    /// Re-stage an unenrolled owner lane's prefill ladder for its assigned
    /// `(narrow_slot, narrow_generation)` with the admission's chunk (or the
    /// boot chunk for the initial wave) clamped to declared `narrow-*` prefill
    /// graphs, clearing any prior provisional wide frames.
    fn restage_owner_lane_for_narrow(
        &mut self,
        lane: &mut Live,
        narrow_slot: usize,
        narrow_generation: i64,
        hydrated_prefix: Option<(usize, usize)>,
        materialized_overflow_restore: Option<(i64, i64)>,
        cohort: usize,
        arm_engram: bool,
    ) -> Result<()> {
        let old_slot = lane.slot;
        let old_gen = lane.resume.generation;
        let ns = narrow_slot as i64;
        if let Some(mask) = lane.packed_mask_mut() {
            mask.move_slot_with_generation(old_slot, old_gen, ns, narrow_generation)?;
        }
        lane.slot = ns;
        lane.state_slot = self.live_state_slot(ns);
        lane.sink.set_slot(ns);
        lane.resume.generation = narrow_generation;
        let cross_rank_hydrated = hydrated_prefix.is_some();
        if let Some((hit_tokens, prefix_row)) = hydrated_prefix {
            lane.resume.prefix_len = hit_tokens;
            lane.resume.prefix_slot = prefix_row as i64;
            // A cold `shared_head` local miss withheld `exact_end_ok` only so
            // it would checkpoint the shared head before private prompt ends.
            // Once cross-rank hydration supplies at least `session_boundary`,
            // the shared head is already resident in the fleet, so clear the
            // stale `cold_shared_head` flag and — when `--reply-continue`
            // withheld `exact_end_ok` — restore `exact_end_ok` to stage a
            // genuine prompt-end `snapshot*` into `lane.resume.snapshot_slot`.
            self.promote_hydrated_shared_head_lane(lane, hit_tokens);
        }
        // The admission already chose this lane's chunk; re-stage onto the
        // narrow slot with that chunk (clamped by the narrow rung capacity)
        // instead of widening every narrow ladder to the package maximum.
        let staged_chunk = lane
            .mtp_prefill
            .as_ref()
            .map(|state| state.reports.as_slice())
            .or_else(|| lane.prefill.as_ref().map(|state| state.reports.as_slice()))
            .into_iter()
            .flatten()
            .map(|report| report.prompt_end.saturating_sub(report.prompt_start))
            .max()
            .unwrap_or(0);
        // Drop provisional wide prefill state (no rung has launched yet) and
        // re-stage with `(narrow_slot, narrow_generation)` and the chosen cap.
        self.release_dual_checkpoint(lane);
        let _ = lane.prefill.take();
        let _ = lane.mtp_prefill.take();
        let cap = self.narrow_prefill_cap(staged_chunk);
        self.set_overflow_materialized_restore(materialized_overflow_restore);
        let stage_res = if arm_engram {
            self.prefill_begin_with_cap(lane, cap, cohort)
        } else {
            match cap {
                Some(cap) => crate::contract_stage::with_prefill_chunk_cap(Some(cap), || {
                    self.prefill_stage_ladder(lane, cohort)
                }),
                None => self.prefill_stage_ladder(lane, cohort),
            }
        };
        self.set_overflow_materialized_restore(None);
        let _ = stage_res?;
        // Hard ownership invariant (david/ember#998): on cross-rank hydration,
        // `lane.resume.prefix_slot` is a transient transfer row that will be
        // zeroed and released while `lane.resume.snapshot_slot` has NOT been
        // written by any `snapshot*` rung yet. Never let `cache_boundary`
        // inherit `hit_tokens` from `stage_mtp_ladder` or a pre-stage bump; it
        // may only rise when an actual `snapshot*` rung writes `snapshot_slot`
        // (covering both MTP and dense arms).
        if cross_rank_hydrated {
            lane.cache_boundary = 0;
            if let Some(st) = lane.mtp_prefill.as_mut() {
                st.cache_boundary = 0;
            }
        }
        Ok(())
    }

    /// Rank-local INIT uses the final capacity, not the ladder's twin key.
    pub(in crate::serve) fn rank_local_init_graph_name(&self) -> Option<&str> {
        self.contracts
            .model
            .graphs
            .iter()
            .filter(|g| {
                g.kind == crate::contract_stage::kind::INIT
                    && !ember_core::is_narrow_graph_name(&g.name)
            })
            .min_by_key(|g| (parse_prefill_capacity(&g.name), g.name.as_str()))
            .map(|g| g.name.as_str())
    }

    /// Smallest declared non-narrow `snapshot*` graph name, if any.
    pub(in crate::serve) fn rank_local_snapshot_graph_name(&self) -> Option<String> {
        self.contracts
            .model
            .graphs
            .iter()
            .filter(|g| {
                g.kind == crate::contract_stage::kind::SNAPSHOT
                    && !ember_core::is_narrow_graph_name(&g.name)
            })
            .min_by_key(|g| {
                let cap = g
                    .name
                    .strip_prefix("snapshot")
                    .and_then(|tail| tail.parse::<usize>().ok())
                    .unwrap_or(usize::MAX);
                (cap, g.name.as_str())
            })
            .map(|g| g.name.clone())
    }

    fn reclaim_transfer_snapshot_row(
        &mut self,
        ring_lo: i64,
        ring_hi: i64,
        mut is_alias_safe: impl FnMut(i64) -> bool,
        mut is_usable: impl FnMut(i64) -> bool,
    ) -> (Option<i64>, bool) {
        let mut chosen = None;
        let mut cached_mutated = false;

        // 1. With `--snapshot-overflow` active, demote the LRU idle exact
        //    checkpoint inside `[ring_lo..=ring_hi]` (even when it is a parent
        //    of an overflow reply leaf or child turn) into a virtual overflow
        //    row and rekey its children — zero cache loss.
        let before_demote = self.cached.len();
        if let Some(demoted_row) = self.demote_for_room_in(ring_lo, ring_hi, &mut is_usable) {
            cached_mutated = true;
            if !self.reserved_snapshots.contains(&demoted_row)
                && !self.cached.iter().any(|e| e.slot == demoted_row)
                && is_alias_safe(demoted_row)
            {
                chosen = Some(demoted_row);
            }
        } else if self.cached.len() != before_demote {
            cached_mutated = true;
        }

        // 2. Fallback when overflow is off, full/unavailable, aliased, or only
        //    hot reply leaves exist: run the full safe ring-reclamation
        //    hierarchy strictly within `[ring_lo..=ring_hi]`.
        if chosen.is_none() {
            let before = self.cached.len();
            let mut cursor = ring_lo;
            let mut released = Vec::new();
            let mut victims = Vec::new();
            let pins = self.pinned_anchor_protected_slots();
            let reclaimed = crate::serve::pages::allocate_snapshot_slot_where_releasing(
                ring_lo,
                ring_hi,
                &mut cursor,
                &mut self.cached,
                &mut self.reserved_snapshots,
                |row| !pins.as_ref().is_some_and(|set| set.contains(&row)) && is_usable(row),
                &mut released,
                &mut victims,
            );
            let removed = before.saturating_sub(self.cached.len());
            if !victims.is_empty() || !released.is_empty() || removed > 0 {
                cached_mutated = true;
            }
            self.note_reply_releases(&victims, "ring");
            self.note_reply_releases(&released, "ring");
            self.park_policy_victims(&mut victims);
            self.clear_released_entries_caused(victims, "dual-mode-transfer");
            self.clear_released_entries_caused(released, "dual-mode-transfer");
            if removed > 0 {
                self.prefix_hook.invalidated(removed as u64);
            }
            chosen = reclaimed;
        }
        (chosen, cached_mutated)
    }

    /// Allocate one conflict-free temporary snapshot-ring row in
    /// `self.slot_lo..=self.slot_hi` strictly above all live execution rows
    /// (`>= live_state_slot(max_batch)`), below `state_pool_rows`, and
    /// disjoint from `self.reserved_snapshots`, `self.cached`, and every
    /// protected KV page's snapshot alias range.
    ///
    /// Inserts the chosen row into `self.reserved_snapshots`; callers MUST pair
    /// with [`Self::release_dual_mode_transfer_snapshot_rows`] on every exit path.
    pub(super) fn alloc_dual_mode_transfer_snapshot_row(
        &mut self,
        lives: &[Live],
        epoch: &mut DualModeEpochState,
        extra_pages: &[u32],
        state_pool_rows: Option<usize>,
    ) -> Result<usize> {
        self.alloc_dual_mode_transfer_snapshot_row_with_cache(
            lives,
            epoch,
            extra_pages,
            state_pool_rows,
            None,
        )
    }

    /// Batch-amortized entry point for [`Self::alloc_dual_mode_transfer_snapshot_row`].
    /// Reuses pre-indexed dense bitsets across consecutive free-row allocations
    /// in Phase 2a/2b and invalidates automatically on any cache mutation.
    fn alloc_dual_mode_transfer_snapshot_row_with_cache(
        &mut self,
        lives: &[Live],
        epoch: &mut DualModeEpochState,
        extra_pages: &[u32],
        state_pool_rows: Option<usize>,
        batch_cache: Option<&mut Option<TransferRowBatchCache>>,
    ) -> Result<usize> {
        anyhow::ensure!(
            self.has_snapshot_ring(),
            "dual-mode snapshot-sealed transfer requires an active snapshot ring [{}..={}]",
            self.slot_lo,
            self.slot_hi
        );
        let live_end = self.live_state_slot(self.max_batch as i64);
        let ring_lo = self.slot_lo.max(live_end);
        let ring_hi = match state_pool_rows {
            Some(rows) if rows > 0 => self.slot_hi.min((rows - 1) as i64),
            _ => self.slot_hi,
        };
        anyhow::ensure!(
            ring_lo > 0 && ring_lo <= ring_hi,
            "dual-mode transfer snapshot ring [{ring_lo}..={ring_hi}] is empty \
             (slot_lo={}, slot_hi={}, live_end={live_end}, state_pool_rows={state_pool_rows:?})",
            self.slot_lo,
            self.slot_hi
        );

        let ring_span = usize::try_from(ring_hi - ring_lo + 1).unwrap_or(usize::MAX);
        let (chosen, cached_mutated) = if ring_span <= TRANSFER_RING_DENSE_LIMIT {
            let mut local_cache: Option<TransferRowBatchCache> = None;
            let cache_slot = batch_cache.unwrap_or(&mut local_cache);
            let found = {
                let cache = match &mut *cache_slot {
                    Some(c) if c.ring_lo == ring_lo && c.ring_hi == ring_hi => {
                        #[cfg(debug_assertions)]
                        debug_assert_eq!(
                            self.reserved_snapshots.len(),
                            c.expected_reserved_len,
                            "TransferRowBatchCache reused across out-of-band reserved_snapshots \
                             mutation (e.g. release_dual_mode_transfer_snapshot_rows); clear \
                             batch_cache = None before allocating again"
                        );
                        c
                    }
                    slot => {
                        *slot = Some(self.build_transfer_row_batch_cache(
                            ring_lo,
                            ring_hi,
                            ring_span,
                            lives,
                            epoch,
                            extra_pages,
                        ));
                        slot.as_mut().expect("just initialized")
                    }
                };
                cache
                    .unavailable
                    .first_clear_from(cache.next_free_word, cache.ring_span)
                    .map(|rel| {
                        cache.unavailable.set(rel);
                        cache.next_free_word = rel >> 6;
                        #[cfg(debug_assertions)]
                        {
                            cache.expected_reserved_len += 1;
                        }
                        ring_lo + rel as i64
                    })
            };
            if let Some(row) = found {
                (Some(row), false)
            } else {
                let taken = cache_slot.take().expect("initialized above");
                let span_u64 = taken.ring_span as u64;
                self.reclaim_transfer_snapshot_row(
                    ring_lo,
                    ring_hi,
                    |row| {
                        let rel = row.wrapping_sub(ring_lo) as u64;
                        rel >= span_u64 || !taken.alias_unsafe.contains(rel as usize)
                    },
                    |row| {
                        let rel = row.wrapping_sub(ring_lo) as u64;
                        rel >= span_u64
                            || (!taken.pinned.contains(rel as usize)
                                && !taken.alias_unsafe.contains(rel as usize))
                    },
                )
            }
        } else {
            if let Some(slot) = batch_cache {
                *slot = None;
            }
            let has_aliases = !self.snapshot_pages.iter().all(std::ops::Range::is_empty);
            let alias_guard = has_aliases.then(|| {
                let protected = self.collect_transfer_protected_pages(lives, epoch, extra_pages);
                (self.snapshot_row_lo, self.snapshot_pages.clone(), protected)
            });
            let row_alias_safe = |row: i64| match &alias_guard {
                Some((row_lo, aliases, protected)) => {
                    match crate::serve::pages::snapshot_alias_at(*row_lo, aliases, row) {
                        Some(alias) => protected.range(alias.start..alias.end).next().is_none(),
                        None => true,
                    }
                }
                None => true,
            };
            let mut occupied = BTreeSet::new();
            let mut pinned = BTreeSet::new();
            for entry in &self.cached {
                if entry.slot >= ring_lo && entry.slot <= ring_hi {
                    occupied.insert(entry.slot);
                    if entry.in_use || entry.shared_readers > 0 || entry.row_reuse_inflight {
                        pinned.insert(entry.slot);
                    }
                }
            }
            if let Some(row) = (ring_lo..=ring_hi).find(|&row| {
                !self.reserved_snapshots.contains(&row)
                    && !occupied.contains(&row)
                    && row_alias_safe(row)
            }) {
                (Some(row), false)
            } else {
                self.reclaim_transfer_snapshot_row(ring_lo, ring_hi, row_alias_safe, |row| {
                    !pinned.contains(&row) && row_alias_safe(row)
                })
            }
        };

        if cached_mutated {
            self.sync_parked_checkpoints_to_dual_mode(epoch);
        }

        // Recompute `protected_pages=` from live post-reclaim state (rather than a stale
        // pre-reclaim `alias_guard` snapshot) so exhaustion diagnostics reflect the active
        // protected set after any reclaim attempt; identical to pre-reclaim when nothing
        // was reclaimed.
        let row = chosen.with_context(|| {
            let protected_count = self
                .collect_transfer_protected_pages(lives, epoch, extra_pages)
                .len();
            format!(
                "no conflict-free transfer snapshot row available in [{ring_lo}..={ring_hi}] \
                 (reserved={}, cached={}, protected_pages={protected_count})",
                self.reserved_snapshots.len(),
                self.cached.len(),
            )
        })?;
        self.reserved_snapshots.insert(row);
        usize::try_from(row).context("transfer snapshot row overflows usize")
    }

    /// Release temporary snapshot-ring rows previously reserved by
    /// [`Self::alloc_dual_mode_transfer_snapshot_row`].
    ///
    /// Callers holding a [`TransferRowBatchCache`] must clear (`batch_cache = None`)
    /// or drop it before calling [`Self::alloc_dual_mode_transfer_snapshot_row_with_cache`]
    /// again so released rows are visible to subsequent allocations.
    pub(super) fn release_dual_mode_transfer_snapshot_rows(&mut self, rows: &[usize]) {
        for &row in rows {
            if let Ok(row_i64) = i64::try_from(row) {
                self.reserved_snapshots.remove(&row_i64);
            }
        }
    }

    /// Execute one rank-local `init*` graph on this rank to reset a live
    /// execution slot (`state_slot = live_state_slot(slot)`) and seed
    /// GPU-internal per-slot admission/sampler tables (`eos_count = 0` when
    /// `ignore_eos` or `min_tokens > 0` suppresses device-side EOS).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_rank_local_init(
        &mut self,
        slot: i64,
        state_slot: i64,
        generation: i64,
        pages: &[i32],
        sampling: &ember_core::stage::Sampling,
        budget: u32,
        grammar_mask: Option<&[u32]>,
        eos_count: usize,
    ) -> Result<()> {
        self.execute_rank_local_init_with_prompt(
            slot,
            state_slot,
            generation,
            pages,
            &[],
            sampling,
            budget,
            grammar_mask,
            eos_count,
        )
    }

    /// Variant of [`Self::execute_rank_local_init`] carrying `prompt` tokens
    /// so `init*`'s `PromptHistogram` (`admission_histogram`) matches Wide
    /// admission (`contract_stage/plan.rs`) when sampling penalties are active.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_rank_local_init_with_prompt(
        &mut self,
        slot: i64,
        state_slot: i64,
        generation: i64,
        pages: &[i32],
        prompt: &[u32],
        sampling: &ember_core::stage::Sampling,
        budget: u32,
        grammar_mask: Option<&[u32]>,
        eos_count: usize,
    ) -> Result<()> {
        let init_name = self
            .rank_local_init_graph_name()
            .context("dual-mode rank-local init requires a declared init* graph")?
            .to_owned();
        #[cfg(test)]
        if self.s.session.is_none() {
            self.submission = self.submission.saturating_add(1);
            self.record_slot_epoch(slot, generation);
            return self.launch(0, &init_name);
        }
        self.submission = self.submission.saturating_add(1);
        let seq = self.submission;
        let planned = {
            let (graph_idx, compiled) = self
                .wide_stage
                .graph_stage(&self.contracts, &self.s.plan, &init_name)
                .with_context(|| format!("init graph {init_name:?} missing from contract"))?;
            let contract = &self.contracts.model.graphs[graph_idx];
            let ctx = narrow_pipeline::build_rank_local_init_ctx(
                &self.s.plan,
                contract,
                &self.contracts.model.cache,
                &self.eos,
                self.state_block_rows,
                slot,
                state_slot,
                generation,
                seq,
                pages,
                prompt,
                sampling,
                budget,
                grammar_mask,
                eos_count,
            );
            compiled.plan_local_state(contract, &self.s.plan, &ctx)
        };
        if let Some(reason) = planned.capacity_refused() {
            bail!("dual-mode rank-local init {init_name}: {reason}");
        }
        let mut writes = planned.writes;
        if !planned.grammar_mask {
            self.append_local_admission_grammar_writes(&mut writes, grammar_mask);
        }
        let exec = self.ensure_built(&init_name, false, None, None)?;
        let page_table = narrow_pipeline::rank_local_page_table_arg(&writes, slot, pages);
        let enqueued = !writes.is_empty() || page_table.is_some();
        let mut staged = match self.enqueue_local_stage_writes_opt_page_table(
            &writes,
            page_table,
            None,
            "dual-mode init",
        ) {
            Ok(owner) => owner,
            Err((mut owner, err)) => {
                self.settle_abandoned_prefill_upload(&mut owner, enqueued);
                return Err(err);
            }
        };
        let saved_fp = self.launch_fingerprint.take();
        let saved_gate = self.launch_gate_graph.take();
        let res = (|| -> Result<()> {
            let _ticket = self.launch_with_engram(exec, &init_name, seq, 0, 0)?;
            self.wave_resident
                .invalidate_sampling_grammar_mask_slot(&self.s.staging, slot);
            self.s.cuda.stream_sync(self.stream)?;
            Ok(())
        })();
        self.launch_fingerprint = saved_fp;
        self.launch_gate_graph = saved_gate;
        if res.is_ok() {
            staged.mark_drained();
            self.prefill_upload.synced();
            self.wave_resident.commit_admission_synced();
            self.record_slot_epoch(slot, generation);
        } else {
            self.wave_resident.invalidate();
            self.settle_abandoned_prefill_upload(&mut staged, enqueued);
        }
        res
    }

    /// Execute Phase-2a rank-local `snapshot*` (`src_state_slot` -> `dst_snapshot_slot`)
    /// to seal a live slot's SWA continuation state, DSpark draft state, Engram
    /// history, and any partial tail KV page (`consumed % page_tokens != 0`) into a
    /// single snapshot-ring row (`3.04 MB` on DSV4.1) while leaving `slot` intact.
    ///
    /// Reads the completion record header from
    /// `completion_frame(&self.s.plan, seq)` and fails closed on device `status == 3`
    /// as well as any [`state_transfer_refusal`] mismatch.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_rank_local_snapshot(
        &mut self,
        slot: i64,
        src_state_slot: i64,
        dst_snapshot_slot: i64,
        generation: i64,
        consumed: usize,
        expected_generated: usize,
        pages: &[i32],
        sampling: &ember_core::stage::Sampling,
        budget: u32,
        eos_count: usize,
    ) -> Result<()> {
        let snap_name = self
            .rank_local_snapshot_graph_name()
            .context("dual-mode Phase-2a state seal requires a declared snapshot* graph")?;
        #[cfg(test)]
        if self.s.session.is_none() {
            self.submission = self.submission.saturating_add(1);
            return self.launch(0, &snap_name);
        }
        self.submission = self.submission.saturating_add(1);
        let seq = self.submission;
        let (planned, frame_idx) = {
            let (graph_idx, compiled) = self
                .wide_stage
                .graph_stage(&self.contracts, &self.s.plan, &snap_name)
                .with_context(|| format!("snapshot graph {snap_name:?} missing from contract"))?;
            let contract = &self.contracts.model.graphs[graph_idx];
            let ctx = narrow_pipeline::build_rank_local_snapshot_ctx(
                &self.s.plan,
                contract,
                &self.contracts.model.cache,
                &self.eos,
                self.state_block_rows,
                slot,
                src_state_slot,
                dst_snapshot_slot,
                generation,
                seq,
                consumed,
                pages,
                sampling,
                budget,
                eos_count,
            );
            (
                compiled.plan_local_state(contract, &self.s.plan, &ctx),
                compiled.completion_frame(seq),
            )
        };
        if let Some(reason) = planned.capacity_refused() {
            bail!("dual-mode Phase-2a snapshot {snap_name}: {reason}");
        }
        let exec = self.ensure_built(&snap_name, false, None, None)?;
        let page_table = narrow_pipeline::rank_local_page_table_arg(&planned.writes, slot, pages);
        let enqueued = !planned.writes.is_empty() || page_table.is_some();
        let mut staged = match self.enqueue_local_stage_writes_opt_page_table(
            &planned.writes,
            page_table,
            None,
            "dual-mode Phase-2a snapshot",
        ) {
            Ok(owner) => owner,
            Err((mut owner, err)) => {
                self.settle_abandoned_prefill_upload(&mut owner, enqueued);
                return Err(err);
            }
        };
        let saved_fp = self.launch_fingerprint.take();
        let saved_gate = self.launch_gate_graph.take();
        let res = (|| -> Result<()> {
            let _ticket = self.launch_with_engram(exec, &snap_name, seq, 0, 0)?;
            let _ = self
                .wave_ahead
                .enqueue_transfer_header(&self.s, self.stream, frame_idx, slot);
            let sync_res = self.s.cuda.stream_sync(self.stream);
            self.wave_ahead.transfer_header_passed(sync_res.is_ok());
            sync_res?;
            self.wave_resident.commit_admission_synced();
            let resume = crate::contract_stage::Resume {
                prefix_len: 0,
                prefix_slot: -1,
                snapshot_slot: dst_snapshot_slot,
                generation,
                page_base: 0,
            };
            let facts = ember_core::completion::StateTransferFacts {
                generation,
                sequence: seq,
                consumed: consumed as i64,
                generated: expected_generated as i64,
            };
            let header = narrow_pipeline::settle_dual_mode_transfer_header(
                &self.s,
                self.rank,
                self.stream,
                "Phase-2a",
                &snap_name,
                crate::contract_stage::kind::SNAPSHOT,
                frame_idx,
                slot,
                &resume,
                facts,
                false,
                true,
                self.wave_ahead.take_transfer_header(),
            )?;
            // `state_transfer_refusal` defers `status == 3` on `SNAPSHOT` to the
            // prefill retry seam; fail closed here because a migration snapshot
            // has no retry seam (matching `serve/reply_continue.rs`).
            if header.status == 3 {
                bail!(
                    "dual-mode Phase-2a {snap_name} refused slot {slot} \
                     (src_state_slot={src_state_slot}, dst_snapshot_slot={dst_snapshot_slot}, \
                     consumed={consumed}): device status 3, {}",
                    header.error_detail()
                );
            }
            if let Some(refusal) = state_transfer_refusal(
                crate::contract_stage::kind::SNAPSHOT,
                &resume,
                &header,
                facts,
            ) {
                bail!(
                    "dual-mode Phase-2a {snap_name} refused slot {slot} \
                     (src_state_slot={src_state_slot}, dst_snapshot_slot={dst_snapshot_slot}, \
                     consumed={consumed}): {refusal}"
                );
            }
            Ok(())
        })();
        self.launch_fingerprint = saved_fp;
        self.launch_gate_graph = saved_gate;
        if res.is_ok() {
            staged.mark_drained();
            self.prefill_upload.synced();
        } else {
            self.settle_abandoned_prefill_upload(&mut staged, enqueued);
        }
        res
    }

    /// Execute Phase-2c rank-local `restore*` (`prefix_slot` -> `state_slot`) to
    /// hydrate a migrated or checkpoint-hydrated live slot (`SWA` + `DSpark`
    /// draft state + Engram history + partial tail KV page + per-slot sampler
    /// tables) from a snapshot-sealed ring row (`prefix_slot != state_slot`).
    ///
    /// Reads the completion record header from
    /// `completion_frame(&self.s.plan, seq)` (fixing two-frame completion tables
    /// on both even and odd submission sequences) and validates fail-closed via
    /// [`settle_state_transfer_row`] and [`state_transfer_refusal`]. When
    /// `fast_device_refusal` is set (fail-soft diagnostic probes), a landed
    /// `status == 3` header matching `(generation, seq)` returns immediately
    /// without eight stale-readback recopies.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_rank_local_restore(
        &mut self,
        slot: i64,
        state_slot: i64,
        prefix_slot: i64,
        generation: i64,
        consumed: usize,
        pages: &[i32],
        sampling: &ember_core::stage::Sampling,
        budget: u32,
        grammar_mask: Option<&[u32]>,
        eos_count: usize,
        fast_device_refusal: bool,
    ) -> Result<()> {
        self.execute_rank_local_restore_with_prompt(
            slot,
            state_slot,
            prefix_slot,
            generation,
            consumed,
            pages,
            &[],
            sampling,
            budget,
            grammar_mask,
            eos_count,
            fast_device_refusal,
        )
    }

    /// Variant of [`Self::execute_rank_local_restore`] carrying `prompt` tokens
    /// so `restore*`'s `PromptHistogram` (`admission_histogram`) matches Wide
    /// admission (`contract_stage/plan.rs`) when sampling penalties are active.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_rank_local_restore_with_prompt(
        &mut self,
        slot: i64,
        state_slot: i64,
        prefix_slot: i64,
        generation: i64,
        consumed: usize,
        pages: &[i32],
        prompt: &[u32],
        sampling: &ember_core::stage::Sampling,
        budget: u32,
        grammar_mask: Option<&[u32]>,
        eos_count: usize,
        fast_device_refusal: bool,
    ) -> Result<()> {
        self.execute_rank_local_restore_collect_refusal(
            slot,
            state_slot,
            prefix_slot,
            generation,
            consumed,
            pages,
            prompt,
            sampling,
            budget,
            grammar_mask,
            eos_count,
            fast_device_refusal,
            None,
        )
    }

    /// Collect this rank's dual-mode report for the current step boundary.
    pub(in crate::serve) fn build_dual_mode_report(
        &self,
        epoch: &mut DualModeEpochState,
        lives: &mut [Live],
        deferred_joins: usize,
        continuous: bool,
        mirror_kv_exhausted: bool,
        retired_lanes: Vec<u64>,
    ) -> Result<DualModeRankReport> {
        #[inline]
        fn empty_block_digests() -> Arc<[BlockDigest]> {
            static EMPTY: std::sync::OnceLock<Arc<[BlockDigest]>> = std::sync::OnceLock::new();
            Arc::clone(EMPTY.get_or_init(|| Arc::from([])))
        }

        let mode = epoch.dual_mode.active_mode();
        let page_tokens = self.page_tokens.max(1);
        let vram_limit = self.vmm_vram_page_limit();
        let lookahead_tokens = epoch.lookahead_tokens(self.mtp_policy.draft_tokens);
        // Single-pass scan over `lives`: counts active owned lanes, pending
        // host returns, Wide-only admission flags (`cache_bypass`, `had_images`,
        // Wide-only DSML mask overlay), fast pooled active pages, and Narrow
        // prefill/decode presence so steady Narrow decode steps skip extra
        // `lives` and `epoch.mirrors` scans.
        let mut local_active = 0usize;
        let mut pending_host_returns = 0usize;
        let mut mask_requires_wide = false;
        let mut fast_wide_pages = 0usize;
        let mut any_local_prefill = false;
        let mut any_local_decode_ready = false;
        let narrow_split_empty = epoch.narrow_menu.split_pairs.is_empty();
        for l in lives.iter() {
            if l.done {
                continue;
            }
            if !mask_requires_wide
                && (l.cache_bypass()
                    || l.had_images
                    || !self.narrow_mtp_lane_sampling_supported(l)
                    || l.packed_mask().is_some_and(|mask| {
                        narrow_split_empty
                            || lane_is_dense_ready(l)
                            || (!lane_is_spec_ready(l) && mask.needs_prefill_overlay())
                    }))
            {
                mask_requires_wide = true;
            }
            if l.host_return_pending() {
                pending_host_returns = pending_host_returns.saturating_add(1);
            } else {
                local_active += 1;
                if mode == ExecutionMode::Wide {
                    fast_wide_pages = fast_wide_pages.saturating_add(if l.pool_lease.is_some() {
                        l.pages.len()
                    } else {
                        l.pages.iter().filter(|&&p| p >= 0).count()
                    });
                } else {
                    if !any_local_prefill && next_prefill_report(l).is_some() {
                        any_local_prefill = true;
                    }
                    if !any_local_decode_ready && (lane_is_spec_ready(l) || lane_is_dense_ready(l))
                    {
                        any_local_decode_ready = true;
                    }
                }
            }
        }
        let enter_max_lanes = epoch.dual_mode.enter_max_lanes();
        // When `mode == Wide` and `local_active > enter_max_lanes`, fleet
        // `observed_lanes >= local_active > enter_max_lanes` unconditionally,
        // so `DualModeController::observe` short-circuits on line 1 (`Stay(Wide)`
        // or `AbortNarrowMirror`) without reading any `DualModeLaneReport`,
        // `kv_budget_exceeded`, or `reclaimable_pages` idle cache scan.
        let elide_wide_lanes = mode == ExecutionMode::Wide && local_active > enter_max_lanes;
        let want_wide_details = mode == ExecutionMode::Wide
            && !elide_wide_lanes
            && epoch.dual_mode.needs_wide_transition_snapshot();
        let mut lanes = if elide_wide_lanes {
            Vec::new()
        } else {
            Vec::with_capacity(local_active)
        };
        let mut new_joins = Vec::new();
        let mut owned_prefill_work = Vec::new();
        let track_prefill_burst = mode == ExecutionMode::Narrow || local_active <= enter_max_lanes;
        let prefill_chunk_tokens = if track_prefill_burst {
            self.narrow_max_prefill_chunk()
                .unwrap_or_else(|| usize::try_from(self.prefill_chunk).unwrap_or(0))
        } else {
            0
        };
        let mut active_pages = if elide_wide_lanes { fast_wide_pages } else { 0 };
        let mut needs_overflow_sync = false;

        if !elide_wide_lanes {
            let state_pool_rows = epoch
                .dual_mode
                .peer_memory_table()
                .and_then(|m| m.rank_memory(self.rank).map(|r| r.state_pool.rows));
            let narrow_graph_index =
                (mode == ExecutionMode::Narrow).then(|| self.dp_ep_graph_index());
            let have_mirrored = !epoch.mirrored_lanes.is_empty();
            let have_narrow_slots = !epoch.narrow_slots_by_lane.is_empty();
            let hold_sharded_possible = !epoch.sharded_kv_lanes.is_empty()
                || epoch.dual_mode.cp_sharded_kv().has_active_lanes();
            let narrow_cp4_cap = (mode == ExecutionMode::Narrow
                && any_local_prefill
                && (any_local_decode_ready
                    || epoch.mirrors.values().any(|m| {
                        m.budget > 0 && (m.pending_token >= 0 || m.consumed_tokens >= m.ids.len())
                    })))
            .then_some(narrow_prefill_chain::NARROW_ACTIVE_DECODE_CP4_MAX_TOKENS);

            for lane in &mut *lives {
                if lane.done || lane.host_return_pending() {
                    continue;
                }
                let lane_id = dual_mode_lane_id(self.rank, lane.lane_uid);
                let active_lane_pages = if lane.pool_lease.is_some() {
                    lane.pages.len()
                } else {
                    lane.pages.iter().filter(|&&p| p >= 0).count()
                };
                active_pages = active_pages.saturating_add(active_lane_pages);

                if mode == ExecutionMode::Narrow
                    && !epoch.enrolled_lanes.contains(&lane_id)
                    && !lane.cache_bypass()
                    && !lane.had_images
                    && self.narrow_mtp_lane_sampling_supported(lane)
                {
                    let graph_index = narrow_graph_index
                        .as_deref()
                        .expect("narrow mode holds graph index");
                    let owner_local_prefix_len = lane.resume.prefix_len;
                    let owner_exact_resume = owner_local_prefix_len > 0
                        && owner_local_prefix_len >= lane.ids.len()
                        && (lane.mtp_prefill.as_ref().is_some_and(|st| {
                            st.reports
                                .iter()
                                .any(|r| graph_index.is_resume_rung(&r.graph))
                        }) || lane.prefill.as_ref().is_some_and(|st| {
                            st.reports
                                .iter()
                                .any(|r| graph_index.is_resume_rung(&r.graph))
                        }));
                    let has_narrow_resume = !epoch.narrow_menu.resume_graphs.is_empty();
                    let mut owner_overflow_failed = false;
                    let owner_local_snapshot_row = if owner_local_prefix_len == 0
                        || (owner_exact_resume && !has_narrow_resume)
                    {
                        None
                    } else if self.overflow_virtual(lane.resume.prefix_slot) {
                        // `--snapshot-overflow`: virtual rows sit above `state_pool.rows`
                        // and cannot be P2P-read by peers or handed to Phase-2c `restore*`.
                        // Materialize into the lane's reserved physical destination ring
                        // row (`lane.resume.snapshot_slot`) and sync `self.stream` before
                        // `agree_step` releases peer ranks.
                        let dst = lane.resume.snapshot_slot;
                        let dst_physical = self.snapshot_row_in_ring(dst)
                            && !self.overflow_virtual(dst)
                            && usize::try_from(dst)
                                .ok()
                                .is_some_and(|row| state_pool_rows.is_none_or(|rows| row < rows));
                        if dst_physical {
                            match self.overflow_copy(
                                crate::serve::snapshot_overflow::RowAt::Pool(dst),
                                crate::serve::snapshot_overflow::RowAt::Overflow(
                                    lane.resume.prefix_slot,
                                ),
                            ) {
                                Ok(()) => {
                                    needs_overflow_sync = true;
                                    usize::try_from(dst).ok()
                                }
                                Err(error) => {
                                    serve_err!(
                                        "[  warn  ] Overflow. dual-mode narrow join could not \
                                     materialize virtual row {} into physical row {dst}: \
                                     {error:#}; widening cleanly",
                                        lane.resume.prefix_slot
                                    );
                                    owner_overflow_failed = true;
                                    None
                                }
                            }
                        } else {
                            owner_overflow_failed = true;
                            None
                        }
                    } else {
                        usize::try_from(lane.resume.prefix_slot)
                            .ok()
                            .filter(|&row| state_pool_rows.is_none_or(|rows| row < rows))
                    };
                    if owner_local_prefix_len > 0
                        && (!owner_exact_resume || has_narrow_resume)
                        && owner_local_snapshot_row.is_none()
                        && self.has_snapshot_ring()
                    {
                        owner_overflow_failed = true;
                    }
                    // Start the asynchronous restore before hashing the prompt
                    // and copying its mask. Neither reads the destination row.
                    let prompt_blocks = epoch.digests.lane_block_digests_seeded_with_salt(
                        lane_id,
                        &lane.ids,
                        &[],
                        lane.ids.len() / page_tokens,
                        page_tokens,
                        &self.cached,
                        lane.resume.prefix_slot,
                        lane.cache_salt,
                    );
                    let grammar_mask = lane
                        .grammar
                        .as_ref()
                        .map(|g| Arc::from(g.launch_mask().to_vec().into_boxed_slice()));
                    let owner_local_prefix_pages =
                        if owner_local_prefix_len > 0 && !owner_overflow_failed {
                            let whole = owner_local_prefix_len / page_tokens;
                            let pages: Vec<u32> = lane
                                .pages
                                .iter()
                                .filter_map(|&p| u32::try_from(p).ok())
                                .take(whole)
                                .take_while(|&pid| vram_limit.is_none_or(|limit| pid < limit))
                                .collect();
                            if pages.len() == whole {
                                pages
                            } else {
                                Vec::new()
                            }
                        } else {
                            Vec::new()
                        };
                    let staged_max_chunk = lane
                        .mtp_prefill
                        .as_ref()
                        .map(|state| state.reports.as_slice())
                        .or_else(|| lane.prefill.as_ref().map(|state| state.reports.as_slice()))
                        .into_iter()
                        .flatten()
                        .map(|report| report.prompt_end.saturating_sub(report.prompt_start))
                        .max()
                        .unwrap_or(0);
                    if staged_max_chunk > self.admission_prefill_chunk.max(1) {
                        epoch.dual_mode.mark_narrow_join_boot_chunk(lane_id);
                    }
                    new_joins.push(NarrowJoinAnnouncement {
                        lane_id,
                        owner_rank: self.rank,
                        owner_local_slot: usize::try_from(lane.slot).unwrap_or(0),
                        generation: lane.resume.generation,
                        prompt_tokens: Arc::clone(&lane.ids),
                        prompt_blocks,
                        owner_local_prefix_len,
                        owner_local_snapshot_row,
                        owner_local_prefix_pages,
                        owner_exact_resume,
                        sampling: lane.sampling.clone(),
                        budget: lane_remaining_budget(lane),
                        eos_count: lane_device_eos_count(lane, self.eos.len()),
                        penalties_active: sampling_has_active_penalties(&lane.sampling),
                        is_mtp: lane.mtp.is_some() || lane.mtp_prefill.is_some(),
                        has_narrow_prefill: epoch.narrow_menu.has_narrow_prefill,
                        grammar_mask,
                    });
                    continue;
                }

                let consumed_tokens = lane
                    .mtp
                    .as_ref()
                    .map_or_else(
                        || lane.ids.len().saturating_add(lane.generated),
                        |s| s.lane.consumed,
                    )
                    .max(1);
                let mirrored_on_peers = have_mirrored && epoch.mirrored_lanes.contains(&lane_id);
                // Steady Narrow and steady Wide rounds never read transfer metadata
                // (`sampling`, `page_ids`, `block_digests`, or `grammar_mask` —
                // steady VP masks travel on `DualModeOutcomeReport`), so only
                // populate them on Wide transition boundaries, un-mirrored Narrow
                // lanes, or shared-sampling packed prefill.
                let need_transfer_meta = match mode {
                    ExecutionMode::Wide => want_wide_details,
                    ExecutionMode::Narrow => !mirrored_on_peers,
                };
                let (block_digests, page_ids) = if need_transfer_meta {
                    let whole_blocks = consumed_tokens / page_tokens;
                    let digests = epoch.digests.lane_block_digests_seeded_with_salt(
                        lane_id,
                        &lane.ids,
                        &lane.out,
                        whole_blocks,
                        page_tokens,
                        &self.cached,
                        lane.resume.prefix_slot,
                        lane.cache_salt,
                    );
                    let needed_pages = consumed_tokens.div_ceil(page_tokens);
                    let mut pids: Vec<u32> = Vec::with_capacity(needed_pages);
                    let mut lane_has_host_vmm = false;
                    for &p in &lane.pages {
                        if let Ok(pid) = u32::try_from(p) {
                            if vram_limit.is_some_and(|limit| pid >= limit) {
                                lane_has_host_vmm = true;
                                break;
                            }
                            pids.push(pid);
                            if pids.len() == needed_pages {
                                break;
                            }
                        }
                    }
                    if lane_has_host_vmm {
                        pids.clear();
                        mask_requires_wide = true;
                    } else if self.kv_pool.is_none() {
                        while pids.len() < needed_pages {
                            pids.push(pids.len() as u32);
                        }
                    }
                    (digests, pids)
                } else {
                    (empty_block_digests(), Vec::new())
                };

                let next_prefill = next_prefill_report(lane);
                let pending_narrow_resume = mode == ExecutionMode::Narrow
                    && !epoch.narrow_menu.resume_graphs.is_empty()
                    && mirrored_on_peers
                    && next_prefill.is_some_and(|(rep, _)| {
                        narrow_graph_index
                            .as_deref()
                            .expect("narrow mode holds graph index")
                            .is_resume_rung(&rep.graph)
                    });
                let is_prefill = next_prefill.is_some() && !pending_narrow_resume;
                if track_prefill_burst && is_prefill {
                    if let Some((rep, _)) = next_prefill {
                        let is_resume = mode == ExecutionMode::Wide
                            && self.dp_ep_graph_index().is_resume_rung(&rep.graph);
                        if !is_resume {
                            let remaining = lane.ids.len().saturating_sub(rep.prompt_start);
                            if remaining > 0 {
                                owned_prefill_work.push(
                                    crate::dual_mode::prefill_burst::OwnedPrefillWork {
                                        uncached_tail_hash:
                                            crate::dual_mode::prefill_burst::hash_uncached_tail(
                                                &lane.ids,
                                                rep.prompt_start,
                                            ),
                                        uncached_tokens: remaining,
                                    },
                                );
                            }
                        }
                    }
                }
                let (next_narrow_prefill, next_narrow_resume, next_wide_prefill_graph) =
                    if let Some(graph_index) = narrow_graph_index.as_deref() {
                        match next_prefill {
                            Some((_, is_mtp)) if pending_narrow_resume => {
                                (None, Some(is_mtp), None)
                            }
                            Some((rep, is_mtp)) => self
                                .build_next_narrow_prefill_rung_with_cp4_cap(
                                    graph_index,
                                    lane,
                                    is_mtp,
                                    rep,
                                    narrow_cp4_cap,
                                ),
                            None => (None, None, None),
                        }
                    } else {
                        (None, None, None)
                    };
                let need_prefill_sampling = next_narrow_prefill.as_ref().is_some_and(|r| {
                    r.packable && r.sample && epoch.narrow_menu.prefill_shared_sampling
                }) || (next_narrow_resume.is_some()
                    && epoch.narrow_menu.resume_shared_sampling);
                let sampling =
                    (need_transfer_meta || need_prefill_sampling).then(|| lane.sampling.clone());
                let spec_ready = lane_is_spec_ready(lane);
                let dense_ready = lane_is_dense_ready(lane);
                let spec_ceiling = lane.mtp.as_ref().map_or(1, |s| {
                    let rem = s.lane.remaining(&s.limits);
                    rem.min(self.mtp_policy.draft_tokens.saturating_add(1))
                        .max(1)
                });
                let width_one = lane.mtp.as_ref().is_some_and(|s| s.width_one());
                let pending_token = lane
                    .mtp
                    .as_ref()
                    .and_then(|s| s.lane.pending)
                    .or_else(|| u32::try_from(lane.pending).ok());

                let grammar_mask = if need_transfer_meta {
                    lane.grammar
                        .as_ref()
                        .map(|g| Arc::from(g.launch_mask().to_vec().into_boxed_slice()))
                } else {
                    None
                };
                // When active CP4 sharded-KV lanes exist on the fleet,
                // `hold_sharded_widen` may keep Narrow active even if another
                // lane on this rank sets `mask_requires_wide = true`; retain
                // O(1)-cached DSML masks on enrolled `spec_ready` lanes
                // (`WidenImmediate` ignores per-lane masks if reassembly is
                // feasible).
                let retain_mask_for_sharded_hold =
                    hold_sharded_possible && epoch.narrow_slots_by_lane.contains_key(&lane_id);
                let mask = if mode == ExecutionMode::Narrow
                    && spec_ready
                    && (!mask_requires_wide || retain_mask_for_sharded_hold)
                {
                    self.narrow_mask_snapshot_cached(epoch, lane_id, lane)?
                } else {
                    None
                };
                lanes.push(DualModeLaneReport {
                    lane_id,
                    owner_rank: self.rank,
                    slot: usize::try_from(lane.slot).unwrap_or(0),
                    narrow_slot: if have_narrow_slots {
                        epoch.narrow_slots_by_lane.get(&lane_id).copied()
                    } else {
                        None
                    },
                    generation: lane.resume.generation,
                    consumed_tokens,
                    pending_token,
                    penalties_active: sampling_has_active_penalties(&lane.sampling),
                    sampling,
                    budget: lane_remaining_budget(lane),
                    eos_count: lane_device_eos_count(lane, self.eos.len()),
                    grammar_mask,
                    is_prefill,
                    next_narrow_prefill,
                    next_narrow_resume,
                    next_wide_prefill_graph,
                    mirrored_on_peers,
                    is_spec_ready: spec_ready,
                    is_dense_ready: dense_ready,
                    spec_ceiling,
                    width_one,
                    mask,
                    block_digests,
                    page_ids,
                });
            }
        }

        let (free_pages, reclaimable_pages, pages_per_rank, host_vmm_in_use) =
            match self.kv_pool.as_ref() {
                Some(pool) => {
                    let (cap, free, host_used) = if pool.has_host_vmm_tier() {
                        let ts = pool.tier_stats();
                        (ts.vram_capacity.max(1), ts.vram_free, ts.host_vmm_in_use)
                    } else {
                        (pool.capacity().max(1), pool.free_pages(), 0)
                    };
                    let peer_reclaim = self.peer_block_cache.reclaimable_pages();
                    // In steady Wide mode (not entering Narrow), `decide_dual_mode_step`
                    // only tests `free_pages + reclaimable_pages >= 1 + min_free_pages_per_peer`
                    // when `active_lanes <= enter_max_lanes`. Skip the `self.cached`
                    // scan whenever `elide_wide_lanes` holds or raw free + O(1)
                    // peer-cache headroom already clears that threshold.
                    let wide_headroom_clear = elide_wide_lanes
                        || (mode == ExecutionMode::Wide
                            && !want_wide_details
                            && free.saturating_add(peer_reclaim)
                                >= epoch
                                    .dual_mode
                                    .policy()
                                    .min_free_pages_per_peer
                                    .saturating_add(1));
                    let reclaimable = if wide_headroom_clear {
                        peer_reclaim
                    } else {
                        peer_reclaim.saturating_add(epoch.cached_idle_reclaimable_pages(self))
                    };
                    (free, reclaimable, cap, host_used)
                }
                None => (16_384, 0, 16_384, 0),
            };
        let dm_policy = epoch.dual_mode.policy();
        if !elide_wide_lanes
            && dm_policy.kv_budget_exceeded(
                active_pages.saturating_mul(dm_policy.world_size.max(1)),
                pages_per_rank,
            )
        {
            active_pages = unique_active_lane_pages(lives);
        }
        // KV headroom and page-ID dedup above use host metadata, not snapshot
        // bytes. Fence all successful row copies together before sampling phase
        // readiness or making the physical rows visible to peers via agree_step.
        if needs_overflow_sync && self.s.session.is_some() {
            self.s.cuda.stream_sync(self.stream)?;
        }
        let phase1_ready = match epoch.phase1.as_ref() {
            Some(p1) if p1.event_recorded => match (self.s.session.is_some(), epoch.phase1_event) {
                (true, Some(ev)) => self.s.cuda.event_query(ev).unwrap_or(false),
                _ => true,
            },
            _ => false,
        };
        let cached_blocks = if mode == ExecutionMode::Narrow || want_wide_details {
            self.sync_epoch_digests_vmm_state(epoch);
            epoch.digests.refresh_cached_with_peer_versioned(
                &self.cached,
                (self.cached.ring_id(), self.cached.digest_epoch()),
                &self.peer_block_cache,
                page_tokens,
            )
        } else {
            epoch.digests.empty_blocks()
        };

        let owned_lane_count = if elide_wide_lanes {
            local_active
        } else {
            lanes.len()
        };
        // `sharded_kv_host_vmm_blocked` is only consumed in `ExecutionMode::Narrow`
        // when CP sharded-KV decode is enabled or already active. Skipping it in
        // Wide mode (and whenever `host_vmm_in_use == 0`) eliminates O(B * pages)
        // page-table sweeps on every Wide and VRAM-resident Narrow step.
        let sharded_kv_host_vmm_blocked = if mode == ExecutionMode::Narrow
            && (epoch.dual_mode.cp_sharded_kv().is_enabled()
                || epoch.dual_mode.cp_sharded_kv().has_active_lanes())
        {
            self.any_narrow_lane_blocks_sharded_kv_with_vmm(
                host_vmm_in_use,
                vram_limit,
                epoch,
                lives,
            )
        } else {
            false
        };
        let sharded_logical_pages = epoch
            .sharded_kv_lanes
            .iter()
            .map(|(&lane_id, st)| (lane_id, st.logical_pages))
            .collect();
        Ok(DualModeRankReport {
            generation: self.generation,
            world_step: 0,
            rank: self.rank,
            lanes,
            owned_lane_count,
            new_joins,
            retired_lanes,
            active_pages,
            free_pages,
            reclaimable_pages,
            pages_per_rank,
            page_tokens,
            lookahead_tokens,
            slot_capacity: self.max_batch.max(1),
            deferred_joins,
            continuous,
            phase1_ready,
            submission: self.submission,
            cached_blocks,
            narrow_menu: Arc::clone(&epoch.narrow_menu),
            mask_requires_wide,
            mirror_kv_exhausted,
            sharded_kv_host_vmm_blocked,
            sharded_kv_exhausted_lanes: Vec::new(),
            sharded_logical_pages,
            exact_resume_enabled: self.full_hit_allowed(),
            pending_host_returns,
            owned_prefill_work,
            prefill_chunk_tokens,
            epoch_sync: None,
            dual_mode: None,
        })
    }

    /// Release any orphaned follower `LiveMirror`s whose owners retired outside
    /// `run_narrow_spec_step` / `run_narrow_decode_step`. Steady steps perform
    /// a single lock-free atomic check.
    pub(in crate::serve) fn prune_retired_mirrors(&mut self, epoch: &mut DualModeEpochState) {
        let cur_seq = epoch.dual_mode.retired_mirror_seq();
        if cur_seq == epoch.seen_retired_seq {
            return;
        }
        let (latest, retired) = epoch
            .dual_mode
            .retired_narrow_lanes_since(epoch.seen_retired_seq);
        epoch.seen_retired_seq = latest;
        let mut alias_index = None;
        for lid in retired {
            epoch.mirror_prearmed.remove(&lid);
            if let Some(mirror) = epoch.mirrors.remove(&lid) {
                self.harvest_retired_mirror_auto(epoch, lid, mirror, &mut alias_index);
            }
            if epoch.sharded_kv_lanes.remove(&lid).is_some() {
                epoch.dual_mode.cp_sharded_kv().remove_lane(lid);
            }
            epoch.pending_seed_by_lane.remove(&lid);
        }
    }

    /// Execute one iteration of the dual-mode state machine inside
    /// `handle_dp_ep_wave` (only called when `world.dual_mode().is_some()`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dual_mode_step_turn(
        &mut self,
        world: &RankWorld,
        epoch: &mut DualModeEpochState,
        lives: &mut Vec<Live>,
        deferred_joins_len: usize,
        continuous: bool,
        trace_step: &mut i64,
        first_error: &mut Option<anyhow::Error>,
        work: &Receiver<Job>,
        queue: &mut crate::admission::Queue<Job>,
    ) -> Result<DualModeLoopControl> {
        // Drain any pending rank-local maintenance rungs (`init*`, `restore*`,
        // `snapshot*`, `resume*`) for enrolled lanes before reporting collective
        // work (unenrolled Narrow joins wait for `NarrowJoin` to assign globally
        // disjoint `narrow_slot`s so provisional slots never clobber mirrors).
        self.advance_dp_ep_local_rungs_for_mode(lives, Some(epoch))?;
        self.reconcile_narrow_pioneer_publications(epoch, lives);
        if epoch.digests.vmm_tier_state()
            != (self.vmm_vram_page_limit(), self.vmm_page_swap_epoch())
            || epoch.last_synced_vmm_parked_epoch != self.vmm_migration_epoch()
        {
            self.sync_parked_checkpoints_published_only(epoch);
        } else {
            self.sync_parked_checkpoints_if_dirty(epoch);
        }
        let retired_lanes = self.prune_retired_dual_mode_lanes(epoch, lives);

        // Grow follower `LiveMirror` KV page leases BEFORE staging any Narrow
        // speculative or decode round (`consumed + lookahead`), signaling
        // `mirror_kv_exhausted` for unsharded Narrow mirrors and retiring any
        // OOM sharded-KV lanes cleanly (`finish_reason = "length"`) rather than
        // triggering an impossible OOM-widen reassembly.
        let (mirror_kv_exhausted, sharded_kv_exhausted_lanes) =
            if epoch.dual_mode.active_mode() == ExecutionMode::Narrow {
                (
                    self.grow_narrow_mirror_pages(epoch),
                    self.grow_sharded_kv_pages(epoch, lives),
                )
            } else {
                (false, Vec::new())
            };

        let t_step_agree = std::time::Instant::now();
        let mut report = self
            .build_dual_mode_report(
                epoch,
                lives,
                deferred_joins_len,
                continuous,
                mirror_kv_exhausted,
                retired_lanes,
            )
            .inspect_err(|e| {
                world.abort_in_wave(
                    self.rank,
                    self.generation,
                    format!("narrow mask report: {e:#}"),
                );
            })?;
        report.sharded_kv_exhausted_lanes = sharded_kv_exhausted_lanes;
        self.settle_vmm_promotions_for_dual_mode_report(&report, world)?;
        let decision = epoch
            .dual_mode
            .agree_step(self.rank, report, world.dp_ep_epoch_sync())?;
        epoch.last_step_agree_us =
            u64::try_from(t_step_agree.elapsed().as_micros()).unwrap_or(u64::MAX);
        // Sync `self.submission` to the world max folded inside `agree_step` so
        // any asymmetric rank-local `snapshot*` executed before this step never
        // desyncs `seq` / `completion_frame` on the next Narrow collective.
        self.submission = self.submission.max(epoch.dual_mode.world_submission());
        self.prune_retired_mirrors(epoch);

        // Any deferred narrow streaming publication is handed off inside the
        // next `NarrowSpeculative` launch shadow. Settle owed and in-flight
        // batches before decisions that write/block, and *after* lockstep
        // state transitions (`EnterShardedKvDecode`, `ReassembleShardedKv`,
        // `CommitWideToNarrow`, `NarrowMirrorSingleLane`) so a post-`agree_step`
        // `BrokenPipe` (`lane.done = true`) cannot abort the world mid-transition.
        let pub_timing = dispatch::owed_publication_timing(decision.as_ref());
        if pub_timing == dispatch::OwedPublicationTiming::BeforeDecision {
            self.settle_narrow_owed_publications(epoch, lives)
                .inspect_err(|e| {
                    world.abort_in_wave(
                        self.rank,
                        self.generation,
                        format!("narrow publication settle: {e:#}"),
                    );
                })?;
        }

        let narrow_phase = match decision.as_ref() {
            DualModeStepDecision::NarrowPackedPrefill { .. }
            | DualModeStepDecision::NarrowPrefill { .. }
            | DualModeStepDecision::NarrowWidePrefill { .. } => {
                Some(crate::serve::phase_metrics::PhaseKind::Prefill)
            }
            DualModeStepDecision::NarrowSpeculative { .. }
            | DualModeStepDecision::NarrowDecode { .. } => {
                Some(crate::serve::phase_metrics::PhaseKind::Decode)
            }
            _ => None,
        };
        self.dp_ep_narrow_step_stall(decision.as_ref(), narrow_phase.is_some());
        let step_began = narrow_phase.map(|_| std::time::Instant::now());
        let res = self.apply_dual_mode_step_decision(
            world,
            epoch,
            decision.as_ref(),
            lives,
            trace_step,
            first_error,
            work,
            queue,
        );
        if let Ok(control) = &res {
            if pub_timing == dispatch::OwedPublicationTiming::AfterDecision {
                let settle_res = if matches!(control, DualModeLoopControl::RunWideStep) {
                    let r = self.settle_owed_publications(lives);
                    if r.is_ok() {
                        self.sweep_done_lanes(lives, first_error);
                    }
                    r
                } else {
                    self.settle_narrow_owed_publications(epoch, lives)
                };
                settle_res.inspect_err(|e| {
                    world.abort_in_wave(
                        self.rank,
                        self.generation,
                        format!("narrow publication settle: {e:#}"),
                    );
                })?;
            }
            if let (Some(phase), Some(began)) = (narrow_phase, step_began) {
                let elapsed_us = u64::try_from(began.elapsed().as_micros()).unwrap_or(u64::MAX);
                self.metrics.phase.record_step(
                    crate::serve::phase_metrics::PhaseExecMode::Narrow,
                    phase,
                    elapsed_us,
                );
                self.mark_dp_ep_step_finished();
            }
        }
        res
    }

    fn ensure_p2p_stream_and_event(
        &mut self,
        epoch: &mut DualModeEpochState,
    ) -> Result<(u64, u64)> {
        self.drain_async_wide_peer_hydration_blocking();
        if self.s.session.is_none() {
            return Ok((0, 0));
        }
        let stream = match self.dual_mode_p2p_stream {
            Some(st) => st,
            None => {
                let st = self.s.cuda.stream_create()?;
                self.dual_mode_p2p_stream = Some(st);
                st
            }
        };
        let event = match self.dual_mode_phase1_event {
            Some(ev) => ev,
            None => {
                let ev = self.s.cuda.event_create_disable_timing()?;
                self.dual_mode_phase1_event = Some(ev);
                ev
            }
        };
        epoch.p2p_stream = Some(stream);
        epoch.phase1_event = Some(event);
        Ok((stream, event))
    }

    /// Per-rank Phase-1 background P2P mirror: pins cached blocks, allocates
    /// local peer pages, and issues coalesced per-plane `cuMemcpyPeerAsync` on
    /// this rank's dedicated `p2p_stream`.
    fn begin_rank_phase1(
        &mut self,
        epoch: &mut DualModeEpochState,
        plan: Arc<WideToNarrowPlan>,
    ) -> Result<RankPhase1Mirror> {
        self.drain_pending_async_reply_if_needed();
        let (p2p_stream, phase1_event) = self.ensure_p2p_stream_and_event(epoch)?;
        let my_rank = self.rank;
        let memory = epoch.dual_mode.peer_memory_table();
        let mut pinned_blocks = Vec::new();
        let mut allocated_phase1: Vec<(
            ResolvedPageCopy,
            Option<BlockDigest>,
            Option<ember_core::PageLease>,
        )> = Vec::new();
        let mut fallback_page = 1u32;

        // Arm owner-rank source-page lifetime protection BEFORE any follower
        // page allocation can trigger on-demand cache eviction, so no physical
        // KV page read asynchronously by a peer's `p2p_stream` can be cleared
        // or reclaimed until every peer has synchronized.
        self.arm_phase1_source_hold(&plan);

        let build_res = (|| -> Result<RankPhase1Mirror> {
            self.sync_epoch_digests_vmm_state(epoch);
            let _ = epoch.digests.refresh_cached_with_peer_versioned(
                &self.cached,
                (self.cached.ring_id(), self.cached.digest_epoch()),
                &self.peer_block_cache,
                self.page_tokens.max(1),
            );
            let mut last_slot_hint: Option<(i64, usize)> = None;
            for bind in &plan.phase1_cached_page_binds {
                if bind.dst_rank != my_rank {
                    continue;
                }
                if let Some((phys, pin_src)) = self.pin_dual_mode_block_with_slot_hint(
                    epoch,
                    bind.block_digest,
                    &mut last_slot_hint,
                ) {
                    pinned_blocks.push((
                        PinnedPeerBlock {
                            lane_id: bind.lane_id,
                            dst_rank: my_rank,
                            block_index: bind.block_index,
                            block_digest: bind.block_digest,
                            phys_page_id: phys,
                        },
                        pin_src,
                    ));
                }
            }

            let mut my_copies = Vec::new();
            for (idx, copy) in plan.phase1_page_copies.iter().enumerate() {
                if copy.dst_rank != my_rank {
                    continue;
                }
                let (dst_page_id, lease) = self.alloc_rank_mirror_page(&mut fallback_page)?;
                let resolved = ResolvedPageCopy {
                    lane_id: copy.lane_id,
                    src_rank: copy.src_rank,
                    dst_rank: my_rank,
                    block_index: copy.block_index,
                    src_page_id: copy.src_page_id,
                    dst_page_id,
                };
                let digest = plan.phase1_page_copy_digests.get(idx).copied();
                my_copies.push(resolved);
                allocated_phase1.push((resolved, digest, lease));
            }

            let mut phase1_bytes = 0u64;
            if let Some(ref mem) = memory {
                let ops = coalesce_peer_page_copies(&my_copies, mem)?;
                for op in &ops {
                    run_peer_copy_op(
                        self,
                        &epoch.dual_mode,
                        p2p_stream,
                        op.dst_va,
                        op.dst_ctx,
                        op.src_va,
                        op.src_ctx,
                        op.bytes,
                    )?;
                    phase1_bytes = phase1_bytes.saturating_add(op.bytes as u64);
                }
            }
            if self.s.session.is_some() && phase1_event != 0 {
                self.s.cuda.event_record(phase1_event, p2p_stream)?;
            }

            Ok(RankPhase1Mirror {
                pinned_blocks: std::mem::take(&mut pinned_blocks),
                allocated_phase1: std::mem::take(&mut allocated_phase1),
                phase1_bytes,
                event_recorded: true,
            })
        })();
        if build_res.is_err() {
            if self.s.session.is_some() && p2p_stream != 0 {
                let _ = self.s.cuda.stream_sync(p2p_stream);
            }
            drop(allocated_phase1);
            let pins: Vec<PinnedBlockSource> =
                pinned_blocks.into_iter().map(|(_, src)| src).collect();
            self.release_pinned_blocks(&pins);
            self.release_phase1_source_hold();
        }
        build_res
    }

    /// Quiesced per-rank Phase-2a snapshot-sealed state capture, abortable world
    /// barrier, Phase-2b delta whole-page & 1-row snapshot P2P, Barrier 2,
    /// Phase-2c rank-local `restore*` (`prefix_slot = tx_snap_row != state_slot`),
    /// relocated-owner sidecar reconciliation, post-restore pending-token seed
    /// registration, and Barrier 3 submission-sequence synchronization.
    fn commit_rank_phase2(
        &mut self,
        epoch: &mut DualModeEpochState,
        p1: Option<RankPhase1Mirror>,
        plan: &WideToNarrowPlan,
        live_lanes: &[LiveCommitLane],
        sampler_meta: &[NarrowSamplerMeta],
        lives: &mut [Live],
    ) -> Result<()> {
        self.drain_async_wide_peer_hydration_blocking();
        self.drain_pending_async_reply_if_needed();
        let my_rank = self.rank;
        let page_tokens = self.page_tokens.max(1);
        let memory = epoch.dual_mode.peer_memory_table();
        let dm = Arc::clone(&epoch.dual_mode);
        let state_pool_rows = memory
            .as_ref()
            .and_then(|m| m.rank_memory(my_rank))
            .map(|r| r.state_pool.rows);

        let has_restore =
            crate::contract_stage::restore_graph_name(&self.contracts.model).is_some();
        let has_snapshot = self.rank_local_snapshot_graph_name().is_some();
        let use_snapshot_sealed = has_snapshot && has_restore && self.has_snapshot_ring();
        // Until the event wait succeeds, only a direct P2P drain protects
        // the mirror destinations on a setup error.
        let recorded = p1.as_ref().is_some_and(|h| h.event_recorded);
        let mut pending_stream = epoch
            .p2p_stream
            .filter(|_| recorded && self.s.session.is_some());
        let mut live_by_id: FastU64Map<&LiveCommitLane> = fast_u64_map(live_lanes.len());
        for lane in live_lanes {
            live_by_id.insert(lane.lane_id, lane);
        }
        let live_idx_by_lane_id = dcp_sharded::build_agreed_live_index(my_rank, lives);

        // Partition Phase-1 leases/pins into surviving vs retired lanes. Hold
        // retired leases until `self.stream` has synced after `phase1_event` so
        // no in-flight Phase-1 DMA destination page can be recycled early, and
        // pass every Phase-1 page ID to Phase-2a snapshot-row alias checking.
        let mut surviving_pinned: Vec<(PinnedPeerBlock, PinnedBlockSource)> = Vec::new();
        let mut surviving_phase1: Vec<(ResolvedPageCopy, Option<ember_core::PageLease>)> =
            Vec::new();
        let mut retired_phase1_leases: Vec<ember_core::PageLease> = Vec::new();
        let mut retired_phase1_pins: Vec<PinnedBlockSource> = Vec::new();
        let mut phase1_protected_pages: Vec<u32> = Vec::new();
        let mut p1_bytes = 0u64;
        if let Some(handle) = p1 {
            p1_bytes = handle.phase1_bytes;
            for (pin, pin_src) in handle.pinned_blocks {
                if live_by_id.contains_key(&pin.lane_id) {
                    phase1_protected_pages.push(pin.phys_page_id);
                    surviving_pinned.push((pin, pin_src));
                } else {
                    retired_phase1_pins.push(pin_src);
                }
            }
            for (copy, _digest, lease) in handle.allocated_phase1 {
                phase1_protected_pages.push(copy.dst_page_id);
                if live_by_id.contains_key(&copy.lane_id) {
                    surviving_phase1.push((copy, lease));
                } else if let Some(l) = lease {
                    retired_phase1_leases.push(l);
                }
            }
        }

        let mut reserved_tx_rows: Vec<usize> = Vec::new();
        let phase2_res = (|| -> Result<()> {
            // Keep setup failures inside the same cleanup boundary as
            // Phase 2a so no pin or lease escapes the stream fence.
            if self.s.session.is_some() {
                if has_restore && !use_snapshot_sealed {
                    bail!(
                        "dual-mode live Wide -> Narrow migration requires a declared snapshot* graph and \
                         active snapshot ring [{}..={}] because restore* refuses raw live-row copies",
                        self.slot_lo,
                        self.slot_hi
                    );
                }
                if recorded {
                    let event = epoch.phase1_event.context("missing Phase-1 mirror event")?;
                    self.s.cuda.stream_wait_event(self.stream, event)?;
                }
                pending_stream = Some(self.stream);
            }
            let mut my_published_snap_rows: Vec<(u64, usize)> = Vec::new();
            let mut local_restore_snap_rows: FastU64Map<usize> = fast_u64_map(live_by_id.len());

            if use_snapshot_sealed {
                // Phase 2a: seal every owned migrating lane that either mirrors to
                // peers, relocates locally, or runs Phase-2c owner `restore*` into a
                // conflict-free snapshot-ring transfer row (`3.04 MB`, packing SWA,
                // DSpark draft state, Engram history, and any partial tail KV page).
                let mut lanes_needing_snapshot: BTreeSet<u64> = BTreeSet::new();
                for copy in &plan.phase2_state_copies {
                    if copy.src_rank == my_rank && live_by_id.contains_key(&copy.lane_id) {
                        lanes_needing_snapshot.insert(copy.lane_id);
                    }
                }
                for mv in &plan.local_slot_moves {
                    if mv.rank == my_rank
                        && mv.from_slot != mv.to_slot
                        && live_by_id.contains_key(&mv.lane_id)
                    {
                        lanes_needing_snapshot.insert(mv.lane_id);
                    }
                }
                for sr in &plan.phase2_sampler_restores {
                    if sr.rank == my_rank
                        && live_by_id
                            .get(&sr.lane_id)
                            .is_some_and(|l| l.owner_rank == my_rank)
                    {
                        lanes_needing_snapshot.insert(sr.lane_id);
                    }
                }

                let mut phase2a_snapshots: Vec<RankLocalStateOp> =
                    Vec::with_capacity(lanes_needing_snapshot.len());
                #[cfg(test)]
                let mut phase2a_mock_dtods: Vec<(i64, usize)> = Vec::new();
                let mut phase2a_tx_cache: Option<TransferRowBatchCache> = None;
                for lane_id in lanes_needing_snapshot {
                    let Some(live) = live_by_id.get(&lane_id) else {
                        continue;
                    };
                    let owner_tx_snap_row = self.alloc_dual_mode_transfer_snapshot_row_with_cache(
                        lives,
                        epoch,
                        &phase1_protected_pages,
                        state_pool_rows,
                        Some(&mut phase2a_tx_cache),
                    )?;
                    reserved_tx_rows.push(owner_tx_snap_row);

                    let (
                        old_slot,
                        old_state_slot,
                        generation,
                        expected_generated,
                        pages,
                        sampling,
                        budget,
                        eos_count,
                    ) = {
                        let lane = live_idx_by_lane_id
                            .get(&lane_id)
                            .map(|&idx| &lives[idx])
                            .with_context(|| {
                                format!(
                                    "rank {my_rank} missing owned lane {lane_id} during Phase-2a snapshot"
                                )
                            })?;
                        (
                            lane.slot,
                            lane.state_slot,
                            lane.resume.generation,
                            lane.mtp
                                .as_ref()
                                .map_or(lane.generated, |s| s.lane.generated),
                            lane.pages.clone(),
                            lane.sampling.clone(),
                            lane.budget,
                            lane_device_eos_count(lane, self.eos.len()),
                        )
                    };

                    phase2a_snapshots.push(RankLocalStateOp::Snapshot {
                        slot: old_slot,
                        src_state_slot: old_state_slot,
                        dst_snapshot_slot: owner_tx_snap_row as i64,
                        generation,
                        consumed: live.consumed_tokens,
                        expected_generated,
                        pages,
                        sampling,
                        budget,
                        eos_count,
                    });
                    #[cfg(test)]
                    phase2a_mock_dtods.push((old_state_slot, owner_tx_snap_row));

                    my_published_snap_rows.push((lane_id, owner_tx_snap_row));
                    // Retain every Phase-2a owner snapshot row for Phase-2c local
                    // `restore*` on BOTH relocated and in-place owner slots so
                    // owner and peer Philox RNG counters enter Narrow mode aligned.
                    local_restore_snap_rows.insert(lane_id, owner_tx_snap_row);
                }
                // Pipeline all owned Phase-2a `snapshot*` seals on this rank
                // behind ONE `cuStreamSynchronize` + overlapped header read-aheads.
                self.execute_rank_local_state_burst(&phase2a_snapshots)?;
                #[cfg(test)]
                if self.s.session.is_none() {
                    if let Some(ref mem) = memory {
                        for (old_state_slot, owner_tx_snap_row) in phase2a_mock_dtods {
                            let src_row = usize::try_from(old_state_slot)
                                .context("old_state_slot negative")?;
                            let (src_va, _, row_bytes) = mem.state_row_va(my_rank, src_row)?;
                            let (dst_va, _, _) = mem.state_row_va(my_rank, owner_tx_snap_row)?;
                            run_local_dtod_op(self, &dm, self.stream, dst_va, src_va, row_bytes)?;
                        }
                    }
                }

                // Relocate colliding owner metadata/histograms after `snapshot*` has
                // captured the original live slot; Phase-2c `restore*` populates the
                // destination live state row from `owner_tx_snap_row != dst_state_slot`.
                for mv in &plan.local_slot_moves {
                    if mv.rank != my_rank {
                        continue;
                    }
                    let Some(live) = live_by_id.get(&mv.lane_id) else {
                        continue;
                    };
                    if live.penalties_active {
                        if let Some(ref mem) = memory {
                            if let Some((h_src, _, h_bytes)) =
                                mem.histogram_row_va(my_rank, mv.from_slot)?
                            {
                                let (h_dst, _, _) = mem
                                    .histogram_row_va(my_rank, mv.to_slot)?
                                    .expect("histogram_pool present");
                                run_local_dtod_op(self, &dm, self.stream, h_dst, h_src, h_bytes)?;
                            }
                        }
                    }
                    if let Some(&idx) = live_idx_by_lane_id.get(&mv.lane_id) {
                        let lane = &mut lives[idx];
                        let to_i64 = mv.to_slot as i64;
                        let old_slot = lane.slot;
                        let old_gen = lane.resume.generation;
                        if let Some(mask) = lane.packed_mask_mut() {
                            mask.move_slot(old_slot, to_i64, old_gen)?;
                        }
                        lane.slot = to_i64;
                        lane.state_slot = self.live_state_slot(to_i64);
                        lane.sink.set_slot(to_i64);
                    }
                }
            } else {
                // Legacy fallback for minimal non-CUDA test fixtures without `snapshot*`/`restore*`.
                for mv in &plan.local_slot_moves {
                    if mv.rank != my_rank {
                        continue;
                    }
                    let Some(live) = live_by_id.get(&mv.lane_id) else {
                        continue;
                    };
                    if let Some(ref mem) = memory {
                        let (src_va, _, row_bytes) =
                            mem.live_state_row_va(my_rank, mv.from_slot)?;
                        let (dst_va, _, _) = mem.live_state_row_va(my_rank, mv.to_slot)?;
                        run_local_dtod_op(self, &dm, self.stream, dst_va, src_va, row_bytes)?;
                        if live.penalties_active {
                            if let Some((h_src, _, h_bytes)) =
                                mem.histogram_row_va(my_rank, mv.from_slot)?
                            {
                                let (h_dst, _, _) = mem
                                    .histogram_row_va(my_rank, mv.to_slot)?
                                    .expect("histogram_pool present");
                                run_local_dtod_op(self, &dm, self.stream, h_dst, h_src, h_bytes)?;
                            }
                        }
                    }
                    if let Some(&idx) = live_idx_by_lane_id.get(&mv.lane_id) {
                        let lane = &mut lives[idx];
                        let to_i64 = mv.to_slot as i64;
                        let old_slot = lane.slot;
                        let old_gen = lane.resume.generation;
                        if let Some(mask) = lane.packed_mask_mut() {
                            mask.move_slot(old_slot, to_i64, old_gen)?;
                        }
                        lane.slot = to_i64;
                        lane.state_slot = self.live_state_slot(to_i64);
                        lane.sink.set_slot(to_i64);
                    }
                }
            }

            if self.s.session.is_some() {
                self.s.cuda.stream_sync(self.stream)?;
            }
            pending_stream = None;
            retired_phase1_leases.clear();
            self.release_pinned_blocks(&retired_phase1_pins);
            retired_phase1_pins.clear();

            // Barrier 1: publish Phase-2a owner snapshot-ring rows before ANY peer P2P read.
            let owner_snap_rows: BTreeMap<u64, usize> = if use_snapshot_sealed {
                let sync1 = dm.exchange_phase2_sync(
                    my_rank,
                    Phase2SyncReport {
                        snapshot_rows: my_published_snap_rows,
                        max_submission: self.submission,
                        ..Default::default()
                    },
                )?;
                sync1.snapshot_rows.clone()
            } else {
                dm.world_barrier(my_rank)?;
                BTreeMap::new()
            };
            // Every peer rank synced `self.stream` (ordered behind `phase1_event`)
            // before Barrier 1, so Phase-1 source pages on `self.rank` can now be
            // released cleanly before Phase-2b allocations run.
            self.release_phase1_source_hold();

            // Phase 2b: pull any newly crossed whole pages (+ allocate a fresh tail
            // destination page when snapshot-sealed, since `snapshot*` already packed
            // the partial tail page into the 3.04 MB continuation row) + 1-row state P2P.
            let mut bound_blocks = BoundBlockSet::with_lane_capacity(live_by_id.len());
            for (p, _) in &surviving_pinned {
                bound_blocks.insert(p.lane_id, p.block_index);
            }
            for (c, _) in &surviving_phase1 {
                bound_blocks.insert(c.lane_id, c.block_index);
            }
            // When `CommitWideToNarrow` folded a sub-threshold newcomer into a
            // re-planned commit, pin any warm peer-cached prefix blocks declared
            // for that lane before falling back to Phase-2b P2P delta copies.
            let needs_extra_cache_binds = plan.phase1_cached_page_binds.iter().any(|b| {
                b.dst_rank == my_rank
                    && live_by_id.contains_key(&b.lane_id)
                    && !bound_blocks.contains(b.lane_id, b.block_index)
            });
            if needs_extra_cache_binds {
                self.sync_epoch_digests_vmm_state(epoch);
                let _ = epoch.digests.refresh_cached_with_peer_versioned(
                    &self.cached,
                    (self.cached.ring_id(), self.cached.digest_epoch()),
                    &self.peer_block_cache,
                    page_tokens,
                );
                let mut last_slot_hint: Option<(i64, usize)> = None;
                for bind in &plan.phase1_cached_page_binds {
                    if bind.dst_rank != my_rank
                        || !live_by_id.contains_key(&bind.lane_id)
                        || bound_blocks.contains(bind.lane_id, bind.block_index)
                    {
                        continue;
                    }
                    if let Some((phys, pin_src)) = self.pin_dual_mode_block_with_slot_hint(
                        epoch,
                        bind.block_digest,
                        &mut last_slot_hint,
                    ) {
                        bound_blocks.insert(bind.lane_id, bind.block_index);
                        surviving_pinned.push((
                            PinnedPeerBlock {
                                lane_id: bind.lane_id,
                                dst_rank: my_rank,
                                block_index: bind.block_index,
                                block_digest: bind.block_digest,
                                phys_page_id: phys,
                            },
                            pin_src,
                        ));
                    }
                }
            }

            let mut delta_allocs: Vec<(ResolvedPageCopy, Option<ember_core::PageLease>)> =
                Vec::new();
            let mut unpacked_tail_allocs: Vec<(u64, usize, u32, Option<ember_core::PageLease>)> =
                Vec::new();
            let mut fallback_page = 100u32;
            let mut peer_live_lanes: Vec<(u64, &LiveCommitLane)> = live_by_id
                .iter()
                .filter(|(_, live)| live.owner_rank != my_rank)
                .map(|(&lane_id, &live)| (lane_id, live))
                .collect();
            peer_live_lanes.sort_unstable_by_key(|&(lane_id, _)| lane_id);
            for (lane_id, live) in peer_live_lanes {
                let total_pages = live.consumed_tokens.div_ceil(page_tokens);
                let whole_blocks = live.consumed_tokens / page_tokens;
                let copy_limit = if use_snapshot_sealed {
                    whole_blocks
                } else {
                    total_pages
                };
                for block_index in 0..copy_limit {
                    if bound_blocks.contains(lane_id, block_index) {
                        continue;
                    }
                    let Some(&src_page_id) = live.page_ids.get(block_index) else {
                        bail!(
                            "CommitWideToNarrow missing src_page_id for lane {lane_id} block {block_index} (page_ids len {})",
                            live.page_ids.len()
                        );
                    };
                    let (dst_page_id, lease) = self.alloc_rank_mirror_page(&mut fallback_page)?;
                    delta_allocs.push((
                        ResolvedPageCopy {
                            lane_id,
                            src_rank: live.owner_rank,
                            dst_rank: my_rank,
                            block_index,
                            src_page_id,
                            dst_page_id,
                        },
                        lease,
                    ));
                }
                for block_index in copy_limit..total_pages {
                    if bound_blocks.contains(lane_id, block_index) {
                        continue;
                    }
                    let (dst_page_id, lease) =
                        self.alloc_rank_mirror_page_for_write(&mut fallback_page)?;
                    unpacked_tail_allocs.push((lane_id, block_index, dst_page_id, lease));
                }
            }

            let mut peer_extra_pages: Vec<u32> = Vec::new();
            for (p, _) in &surviving_pinned {
                peer_extra_pages.push(p.phys_page_id);
            }
            for (c, _) in surviving_phase1.iter().chain(delta_allocs.iter()) {
                peer_extra_pages.push(c.dst_page_id);
            }
            for &(_, _, pid, _) in &unpacked_tail_allocs {
                peer_extra_pages.push(pid);
            }

            let mut phase2b_bytes = 0u64;
            if let Some(ref mem) = memory {
                let delta_copies: Vec<ResolvedPageCopy> =
                    delta_allocs.iter().map(|(c, _)| *c).collect();
                let ops = coalesce_peer_page_copies(&delta_copies, mem)?;
                for op in &ops {
                    run_peer_copy_op(
                        self,
                        &dm,
                        self.stream,
                        op.dst_va,
                        op.dst_ctx,
                        op.src_va,
                        op.src_ctx,
                        op.bytes,
                    )?;
                    phase2b_bytes = phase2b_bytes.saturating_add(op.bytes as u64);
                }

                let mut phase2b_tx_cache: Option<TransferRowBatchCache> = None;
                for copy in &plan.phase2_state_copies {
                    if copy.dst_rank != my_rank {
                        continue;
                    }
                    let Some(live) = live_by_id.get(&copy.lane_id) else {
                        continue;
                    };
                    if use_snapshot_sealed {
                        let owner_snap_row = owner_snap_rows
                            .get(&copy.lane_id)
                            .copied()
                            .with_context(|| {
                                format!(
                                    "rank {my_rank} missing Phase-2a snapshot row for lane {}",
                                    copy.lane_id
                                )
                            })?;
                        let peer_tx_snap_row = self
                            .alloc_dual_mode_transfer_snapshot_row_with_cache(
                                lives,
                                epoch,
                                &peer_extra_pages,
                                state_pool_rows,
                                Some(&mut phase2b_tx_cache),
                            )?;
                        reserved_tx_rows.push(peer_tx_snap_row);
                        let (src_va, src_ctx, row_bytes) =
                            mem.state_row_va(copy.src_rank, owner_snap_row)?;
                        let (dst_va, dst_ctx, _) = mem.state_row_va(my_rank, peer_tx_snap_row)?;
                        run_peer_copy_op(
                            self,
                            &dm,
                            self.stream,
                            dst_va,
                            dst_ctx,
                            src_va,
                            src_ctx,
                            row_bytes,
                        )?;
                        phase2b_bytes = phase2b_bytes.saturating_add(row_bytes as u64);
                        local_restore_snap_rows.insert(copy.lane_id, peer_tx_snap_row);
                    } else {
                        let (src_va, src_ctx, row_bytes) =
                            mem.live_state_row_va(copy.src_rank, copy.src_slot)?;
                        let (dst_va, dst_ctx, _) = mem.live_state_row_va(my_rank, copy.dst_slot)?;
                        run_peer_copy_op(
                            self,
                            &dm,
                            self.stream,
                            dst_va,
                            dst_ctx,
                            src_va,
                            src_ctx,
                            row_bytes,
                        )?;
                        phase2b_bytes = phase2b_bytes.saturating_add(row_bytes as u64);
                    }

                    if live.penalties_active {
                        if let Some((h_src, h_src_ctx, h_bytes)) =
                            mem.histogram_row_va(copy.src_rank, copy.src_slot)?
                        {
                            let (h_dst, h_dst_ctx, _) = mem
                                .histogram_row_va(my_rank, copy.dst_slot)?
                                .expect("histogram_pool present");
                            run_peer_copy_op(
                                self,
                                &dm,
                                self.stream,
                                h_dst,
                                h_dst_ctx,
                                h_src,
                                h_src_ctx,
                                h_bytes,
                            )?;
                            phase2b_bytes = phase2b_bytes.saturating_add(h_bytes as u64);
                        }
                    }
                }
            } else if use_snapshot_sealed {
                let mut phase2b_tx_cache: Option<TransferRowBatchCache> = None;
                for copy in &plan.phase2_state_copies {
                    if copy.dst_rank != my_rank || !live_by_id.contains_key(&copy.lane_id) {
                        continue;
                    }
                    let peer_tx_snap_row = self.alloc_dual_mode_transfer_snapshot_row_with_cache(
                        lives,
                        epoch,
                        &peer_extra_pages,
                        state_pool_rows,
                        Some(&mut phase2b_tx_cache),
                    )?;
                    reserved_tx_rows.push(peer_tx_snap_row);
                    local_restore_snap_rows.insert(copy.lane_id, peer_tx_snap_row);
                }
            }
            if self.s.session.is_some() {
                self.s.cuda.stream_sync(self.stream)?;
            }
            dm.record_p2p_bytes(p1_bytes.saturating_add(phase2b_bytes));

            // Barrier 2: ensure every peer has finished P2P-reading every owner's
            // `owner_tx_snap_row` before any rank runs Phase 2c or releases rows.
            if use_snapshot_sealed {
                dm.world_barrier(my_rank)?;
            }

            // Assemble peer `LiveMirror`s and update local owner `narrow_slots_by_lane`.
            type PeerPageSlot = Option<(u32, Option<ember_core::PageLease>)>;
            let mut peer_pages_by_lane: FastU64Map<Vec<PeerPageSlot>> =
                fast_u64_map(live_by_id.len());
            let mut peer_pins_by_lane: FastU64Map<Vec<PinnedBlockSource>> =
                fast_u64_map(live_by_id.len());
            let insert_peer_page =
                |map: &mut FastU64Map<Vec<PeerPageSlot>>,
                 lane_id: u64,
                 block_index: usize,
                 val: (u32, Option<ember_core::PageLease>)| {
                    let slots = map.entry(lane_id).or_default();
                    if block_index >= slots.len() {
                        slots.resize_with(block_index + 1, || None);
                    }
                    slots[block_index] = Some(val);
                };
            for (p, pin_src) in surviving_pinned.drain(..) {
                insert_peer_page(
                    &mut peer_pages_by_lane,
                    p.lane_id,
                    p.block_index,
                    (p.phys_page_id, None),
                );
                peer_pins_by_lane
                    .entry(p.lane_id)
                    .or_default()
                    .push(pin_src);
            }
            for (c, lease) in surviving_phase1.drain(..).chain(delta_allocs.into_iter()) {
                insert_peer_page(
                    &mut peer_pages_by_lane,
                    c.lane_id,
                    c.block_index,
                    (c.dst_page_id, lease),
                );
            }
            for (lane_id, block_index, pid, lease) in unpacked_tail_allocs {
                insert_peer_page(&mut peer_pages_by_lane, lane_id, block_index, (pid, lease));
            }

            let mut sampler_meta_by_lane: FastU64Map<&NarrowSamplerMeta> =
                fast_u64_map(sampler_meta.len());
            for meta in sampler_meta {
                sampler_meta_by_lane.entry(meta.lane_id).or_insert(meta);
            }
            let mut cursor_by_lane: FastU64Map<usize> = fast_u64_map(plan.cursors.len());
            for cursor in &plan.cursors {
                let Some(live) = live_by_id.get(&cursor.lane_id) else {
                    continue;
                };
                cursor_by_lane.insert(cursor.lane_id, cursor.narrow_slot);
                if cursor.owner_rank == my_rank {
                    epoch
                        .narrow_slots_by_lane
                        .insert(cursor.lane_id, cursor.narrow_slot);
                    epoch.enrolled_lanes.insert(cursor.lane_id);
                    epoch.mirrored_lanes.insert(cursor.lane_id);
                } else {
                    let total_pages = live.consumed_tokens.div_ceil(page_tokens);
                    let mut page_slots = peer_pages_by_lane
                        .remove(&cursor.lane_id)
                        .unwrap_or_default();
                    let mut pages = Vec::with_capacity(total_pages);
                    let mut page_leases = Vec::with_capacity(total_pages);
                    for b in 0..total_pages {
                        let (pid, lease) = page_slots
                            .get_mut(b)
                            .and_then(Option::take)
                            .unwrap_or((0, None));
                        pages.push(pid as i32);
                        page_leases.push(lease);
                    }
                    let pinned_blocks = peer_pins_by_lane
                        .remove(&cursor.lane_id)
                        .unwrap_or_default();
                    let meta = sampler_meta_by_lane.get(&cursor.lane_id).copied();
                    let sampling = meta.map(|m| m.sampling.clone()).unwrap_or_default();
                    let budget = meta.map_or(1, |m| m.budget);
                    let eos_count = meta.map_or(self.eos.len(), |m| m.eos_count);
                    let grammar_mask = meta.and_then(|m| m.grammar_mask.clone());
                    let state_slot = self.live_state_slot(cursor.narrow_slot as i64);
                    let generation = meta
                        .map(|m| m.generation)
                        .filter(|&g| g > 0)
                        .unwrap_or_else(|| dm.alloc_slot_epoch(cursor.narrow_slot as i64, 0));
                    self.insert_mirror(
                        epoch,
                        cursor.lane_id,
                        LiveMirror {
                            state_slot,
                            generation,
                            ids: Arc::new(Vec::new()),
                            sampling,
                            budget,
                            eos_count,
                            consumed_tokens: live.consumed_tokens,
                            pending_token: live.pending_token.map_or(-1, i64::from),
                            pages,
                            page_leases,
                            pinned_blocks,
                            prompt_blocks: Arc::from([]),
                            block_digests: live.block_digests.to_vec(),
                            grammar_mask,
                        },
                    );
                }
            }
            for (_, leftover_pins) in peer_pins_by_lane {
                self.release_pinned_blocks(&leftover_pins);
            }

            // Phase 2c: stream-pipelined rank-local `restore*` burst
            // (`prefix_slot = tx_snap_row != state_slot`) across every peer
            // mirror AND every owner slot (relocated and in-place) behind ONE
            // `cuStreamSynchronize` + overlapped header read-aheads.
            if has_restore {
                let mut phase2c_restores: Vec<RankLocalStateOp> = Vec::new();
                #[cfg(test)]
                let mut phase2c_mock_dtods: Vec<(i64, i64)> = Vec::new();
                let mut phase2c_pending_seeds: Vec<(u64, i64, u32)> = Vec::new();
                let mut phase2c_width_one_armed: Vec<(i64, i64)> = Vec::new();

                for sr in &plan.phase2_sampler_restores {
                    if sr.rank != my_rank {
                        continue;
                    }
                    let Some(live) = live_by_id.get(&sr.lane_id) else {
                        continue;
                    };
                    let narrow_slot = cursor_by_lane
                        .get(&sr.lane_id)
                        .copied()
                        .unwrap_or(sr.narrow_slot);
                    let state_slot = self.live_state_slot(narrow_slot as i64);
                    let prefix_slot = if use_snapshot_sealed {
                        let row = local_restore_snap_rows
                            .get(&sr.lane_id)
                            .copied()
                            .with_context(|| {
                                format!(
                                    "rank {my_rank} missing local transfer snapshot row for Phase-2c restore of lane {}",
                                    sr.lane_id
                                )
                            })?;
                        let row_i64 =
                            i64::try_from(row).context("transfer snapshot row overflows i64")?;
                        anyhow::ensure!(
                            row_i64 != state_slot,
                            "Phase-2c restore prefix_slot {row_i64} must differ from destination state_slot {state_slot}"
                        );
                        row_i64
                    } else {
                        state_slot
                    };

                    let meta = sampler_meta_by_lane.get(&sr.lane_id).copied();
                    if live.owner_rank == my_rank {
                        let restore_args = live_idx_by_lane_id
                            .get(&sr.lane_id)
                            .map(|&idx| &mut lives[idx])
                            .map(|lane| -> Result<_> {
                                let old_gen = lane.resume.generation;
                                let restored_gen = meta
                                    .map(|m| m.generation)
                                    .filter(|&g| g > old_gen)
                                    .unwrap_or_else(|| {
                                        dm.alloc_slot_epoch(narrow_slot as i64, old_gen)
                                    });
                                let remaining_budget = lane_remaining_budget(lane);
                                let old_slot = lane.slot;
                                if let Some(mask) = lane.packed_mask_mut() {
                                    mask.move_slot_with_generation(
                                        old_slot,
                                        old_gen,
                                        narrow_slot as i64,
                                        restored_gen,
                                    )?;
                                }
                                lane.resume.generation = restored_gen;
                                if let Some(sidecar) = lane.mtp.as_mut() {
                                    rebase_sidecar_after_restore(
                                        sidecar,
                                        remaining_budget as usize,
                                        restored_gen,
                                    );
                                }
                                // Non-MTP dense lanes keep cumulative `lane.generated` unchanged
                                // across restore, so `lane.eos.min_tokens` stays cumulative too
                                // (matching `wide_rebalance.rs` and avoiding double-subtraction
                                // in `lane_device_eos_count` and `dense.rs` host EOS gating).
                                let eos_count = lane_device_eos_count(lane, self.eos.len());
                                let pending_tok = lane
                                    .mtp
                                    .as_ref()
                                    .and_then(|s| s.lane.pending)
                                    .or_else(|| u32::try_from(lane.pending).ok())
                                    .or(live.pending_token);
                                let (mask, arm_w1) = self.dual_mode_owner_admission_grammar(lane);
                                Ok((
                                    lane.pages.clone(),
                                    lane.sampling.clone(),
                                    remaining_budget,
                                    eos_count,
                                    restored_gen,
                                    (mask, arm_w1),
                                    pending_tok,
                                ))
                            })
                            .transpose()?;
                        if let Some((
                            pages,
                            sampling,
                            remaining_budget,
                            eos_count,
                            generation,
                            (mask, arm_w1),
                            pending_tok,
                        )) = restore_args
                        {
                            self.record_slot_epoch(narrow_slot as i64, generation);
                            phase2c_restores.push(RankLocalStateOp::Restore {
                                slot: narrow_slot as i64,
                                state_slot,
                                prefix_slot,
                                generation,
                                consumed: live.consumed_tokens,
                                pages,
                                // Phase-2a/2b already moved/copied `histogram_pool` for
                                // mid-reply Wide->Narrow flips; peer `NarrowSamplerMeta`
                                // does not carry full token histories yet.
                                prompt: None,
                                sampling,
                                budget: remaining_budget,
                                grammar_mask: mask,
                                eos_count,
                            });
                            if arm_w1 {
                                phase2c_width_one_armed.push((narrow_slot as i64, generation));
                            }
                            #[cfg(test)]
                            phase2c_mock_dtods.push((prefix_slot, state_slot));
                            if let Some(tok) = pending_tok {
                                phase2c_pending_seeds.push((sr.lane_id, narrow_slot as i64, tok));
                            }
                        }
                    } else if let Some(mirror) = epoch.mirrors.get(&sr.lane_id) {
                        let generation = mirror.generation;
                        let pending_tok = u32::try_from(mirror.pending_token).ok();
                        self.record_slot_epoch(narrow_slot as i64, generation);
                        phase2c_restores.push(RankLocalStateOp::Restore {
                            slot: narrow_slot as i64,
                            state_slot,
                            prefix_slot,
                            generation,
                            consumed: live.consumed_tokens,
                            pages: mirror.pages.clone(),
                            prompt: None,
                            sampling: mirror.sampling.clone(),
                            budget: mirror.budget,
                            grammar_mask: mirror.grammar_mask.as_ref().map(|m| m.to_vec()),
                            eos_count: mirror.eos_count,
                        });
                        #[cfg(test)]
                        phase2c_mock_dtods.push((prefix_slot, state_slot));
                        if let Some(tok) = pending_tok {
                            phase2c_pending_seeds.push((sr.lane_id, narrow_slot as i64, tok));
                        }
                    }
                }

                let phase2c_slot_seeds: Vec<(i64, u32)> = phase2c_pending_seeds
                    .iter()
                    .map(|&(_, slot, tok)| (slot, tok))
                    .collect();
                self.execute_rank_local_state_burst_with_pending_seeds(
                    epoch,
                    &phase2c_restores,
                    &phase2c_slot_seeds,
                )?;
                self.note_dual_mode_width_one_armed(&phase2c_width_one_armed);
                #[cfg(test)]
                if self.s.session.is_none() && use_snapshot_sealed {
                    if let Some(ref mem) = memory {
                        for (prefix_slot, state_slot) in phase2c_mock_dtods {
                            let p_row =
                                usize::try_from(prefix_slot).context("prefix_slot negative")?;
                            let dst_row =
                                usize::try_from(state_slot).context("state_slot negative")?;
                            let (s_va, _, row_bytes) = mem.state_row_va(my_rank, p_row)?;
                            let (d_va, _, _) = mem.state_row_va(my_rank, dst_row)?;
                            run_local_dtod_op(self, &dm, self.stream, d_va, s_va, row_bytes)?;
                        }
                    }
                }
                for (lane_id, _, tok) in phase2c_pending_seeds {
                    epoch.pending_seed_by_lane.insert(lane_id, tok);
                }
            }

            // Barrier 3: synchronize `self.submission` across all `W` ranks after
            // asymmetric rank-local `snapshot*` / `restore*` counts so every rank
            // enters narrow lockstep on the exact same `seq` and completion frame.
            if use_snapshot_sealed {
                let sync3 = dm.exchange_phase2_sync(
                    my_rank,
                    Phase2SyncReport {
                        snapshot_rows: Vec::new(),
                        max_submission: self.submission,
                        ..Default::default()
                    },
                )?;
                self.submission = self.submission.max(sync3.max_submission);
            }

            Ok(())
        })();
        if let Err(err) = &phase2_res {
            dm.abort(format!("Phase-2 commit failed: {err:#}"));
            let drain = pending_stream.map_or(Ok(()), |st| self.s.cuda.stream_sync(st));
            // A local drain cannot replace Barrier 1. If it never completed,
            // outgoing pages may still be read even after our stream stops.
            if drain.is_err() || self.phase1_source_hold.is_active() {
                if let Some(pool) = &self.kv_pool {
                    pool.freeze();
                }
                self.abandoned_launch = true;
                self.context_dead = true;
            }
            drain.with_context(|| format!("draining failed Phase-2 setup ({err:#})"))?;
        }
        drop(retired_phase1_leases);
        if !retired_phase1_pins.is_empty() {
            self.release_pinned_blocks(&retired_phase1_pins);
        }
        if !surviving_pinned.is_empty() {
            let unconsumed: Vec<PinnedBlockSource> =
                surviving_pinned.drain(..).map(|(_, s)| s).collect();
            self.release_pinned_blocks(&unconsumed);
        }
        drop(surviving_phase1);
        self.release_dual_mode_transfer_snapshot_rows(&reserved_tx_rows);
        phase2_res
    }

    /// Enroll newly arrived narrow lanes across all `W` ranks:
    /// - On `owner_rank`: binds globally disjoint `(narrow_slot, narrow_generation)`,
    ///   hydrates any cross-rank parked checkpoint directly into `lane.pages` +
    ///   `restore*`, re-stages the owner's prefill ladder capped to declared
    ///   `narrow-*` capacities, and runs rank-local `init*`/`restore*` (or
    ///   `restore*`+`resume*` for full-hit exact resumes ahead of step 2c mirror).
    /// - On sibling ranks: creates `LiveMirror` with pre-launch KV lookahead,
    ///   pins `PeerCachedPageBind` entries via `claim_reader()`, hydrates any
    ///   owner-local or cross-rank checkpoint via snapshot-ring P2P + `restore*`,
    ///   or runs rank-local `init*` with `narrow_generation`.
    pub(in crate::serve) fn apply_narrow_joins(
        &mut self,
        epoch: &mut DualModeEpochState,
        assignments: &[NarrowJoinAssignment],
        lives: &mut [Live],
    ) -> Result<()> {
        self.drain_pending_async_reply_if_needed();
        let my_rank = self.rank;
        let page_tokens = self.page_tokens.max(1);
        let lookahead = narrow_lookahead_tokens(self.mtp_policy.draft_tokens, &epoch.narrow_menu);
        let memory = epoch.dual_mode.peer_memory_table();
        let state_pool_rows = memory
            .as_ref()
            .and_then(|m| m.rank_memory(my_rank))
            .map(|r| r.state_pool.rows);
        let dm = Arc::clone(&epoch.dual_mode);
        let has_restore =
            crate::contract_stage::restore_graph_name(&self.contracts.model).is_some();
        let has_init = self.contracts.model.graphs.iter().any(|g| {
            g.kind == crate::contract_stage::kind::INIT
                && !ember_core::is_narrow_graph_name(&g.name)
        });
        let use_snapshot_ring_hydration = has_restore && self.has_snapshot_ring();
        let mut fallback_page = 500u32;

        // Pre-pin every local `PeerCachedPageBind` block and every local
        // `source_rank == my_rank` parked checkpoint across the entire join
        // batch BEFORE any `alloc_rank_mirror_page` can trigger on-demand
        // eviction of unpinned `peer_block_cache` / `self.cached` entries!
        self.sync_epoch_digests_vmm_state(epoch);
        let _ = epoch.digests.refresh_cached_with_peer_versioned(
            &self.cached,
            (self.cached.ring_id(), self.cached.digest_epoch()),
            &self.peer_block_cache,
            page_tokens,
        );
        let mut owner_live_idx: FastU64Map<usize> = fast_u64_map(lives.len());
        for (idx, lane) in lives.iter().enumerate() {
            if !lane.done {
                owner_live_idx
                    .entry(dual_mode_lane_id(my_rank, lane.lane_uid))
                    .or_insert(idx);
            }
        }
        let mut source_pinned_slots: Vec<i64> = Vec::new();
        let mut source_reserved_rows: Vec<usize> = Vec::new();
        let mut pre_pinned: Vec<Vec<(usize, u32, Option<PinnedBlockSource>)>> =
            Vec::with_capacity(assignments.len());
        let mut all_reserved_tx_rows: Vec<usize> = Vec::new();
        let mut owner_retained_hyd_slots: Vec<i64> = Vec::new();
        let mut all_owner_d2d_pins: Vec<PinnedBlockSource> = Vec::new();
        let mut batch_extra_pages: Vec<u32> = Vec::new();
        let mut wave_dedup = narrow_resume::NarrowJoinWaveDedup::default();
        let mut stream_needs_drain = false;

        let joins_res = (|| -> Result<()> {
            for assign in assignments {
                pre_pinned.push(Vec::new());
                let binds = pre_pinned.last_mut().expect("just pushed binds vec");
                self.pre_pin_narrow_join_assignment(
                    epoch,
                    assign,
                    &mut source_pinned_slots,
                    &mut source_reserved_rows,
                    binds,
                )?;
            }
            let initial_narrow_wave = epoch.mirrors.is_empty() && epoch.enrolled_lanes.is_empty();
            let join_cp4_cap = self.narrow_join_active_decode_cp4_cap(epoch, lives);
            let mut join_engram_prearms: Vec<narrow_packed_prefill::NarrowJoinEngramTarget> =
                Vec::with_capacity(assignments.len());
            let mut join_burst =
                narrow_join_refusal::NarrowJoinBurstState::with_capacity(assignments.len());
            let mut wave_retained_heads: std::collections::HashSet<(usize, u64, bool, bool)> =
                std::collections::HashSet::new();

            for (assign_idx, assign) in assignments.iter().enumerate() {
                let ann = &assign.announcement;
                let narrow_slot = assign.narrow_slot;
                let narrow_gen = assign.narrow_generation;
                let state_slot = self.live_state_slot(narrow_slot as i64);
                let mut mirror_pinned_blocks: Vec<PinnedBlockSource> = Vec::new();
                let assign_binds = std::mem::take(&mut pre_pinned[assign_idx]);
                self.record_slot_epoch(narrow_slot as i64, narrow_gen);
                join_burst.assign_meta.insert(
                    narrow_slot,
                    narrow_join_refusal::NarrowJoinAssignMeta {
                        assign_idx,
                        lane_id: ann.lane_id,
                        owner_rank: ann.owner_rank,
                        owner_live_idx: None,
                        prev_local_prefix_len: 0,
                        prev_local_prefix_slot: -1,
                        source_rank: assign.hydration.as_ref().map(|h| h.source_rank),
                        src_snapshot_row: assign.hydration_src_snapshot_row,
                        checkpoint_id: assign
                            .hydration
                            .as_ref()
                            .filter(|h| h.source_rank != ann.owner_rank)
                            .map(|h| h.checkpoint_id),
                        has_narrow_prefill: ann.has_narrow_prefill,
                    },
                );

                let assign_res = (|| -> Result<()> {
                    let mut hydrated_pages: Vec<i32> = Vec::new();
                    let mut hydrated_leases: Vec<Option<ember_core::PageLease>> = Vec::new();
                    let mut hydrated_tokens = 0usize;
                    let mut hydrated_prefix_row: Option<usize> = None;

                    if let Some(ref hyd) = assign.hydration {
                        let mut my_copies = Vec::new();
                        let mut owner_local_binds: Vec<(usize, u32)> = Vec::new();
                        let mut page_by_block: BTreeMap<
                            usize,
                            (u32, Option<ember_core::PageLease>),
                        > = BTreeMap::new();
                        let (owner_lane_pages, owner_local_whole): (Vec<i32>, usize) =
                            if ann.owner_rank == my_rank {
                                owner_live_idx
                                    .get(&ann.lane_id)
                                    .copied()
                                    .filter(|&idx| !lives[idx].done)
                                    .or_else(|| {
                                        lives.iter().position(|l| {
                                            !l.done
                                                && dual_mode_lane_id(my_rank, l.lane_uid)
                                                    == ann.lane_id
                                        })
                                    })
                                    .map(|idx| {
                                        let l = &lives[idx];
                                        (l.pages.clone(), l.resume.prefix_len / page_tokens)
                                    })
                                    .unwrap_or_default()
                            } else {
                                (Vec::new(), 0)
                            };
                        for (block_index, phys, pin_src) in assign_binds {
                            if ann.owner_rank == my_rank {
                                if let Some(pin) = pin_src {
                                    all_owner_d2d_pins.push(pin);
                                }
                                // Preserve read-only shared `CachedPrefix` pages for
                                // `0..owner_local_whole` when upgrading from a shorter local hit.
                                if block_index < owner_local_whole {
                                    continue;
                                }
                                owner_local_binds.push((block_index, phys));
                                let dst_pid = owner_lane_pages
                                    .get(block_index)
                                    .copied()
                                    .and_then(|p| u32::try_from(p).ok())
                                    .with_context(|| {
                                        format!(
                                            "rank {my_rank} owner lane {} missing destination KV \
                                             page for cached block {block_index}",
                                            ann.lane_id
                                        )
                                    })?;
                                page_by_block.insert(block_index, (dst_pid, None));
                            } else {
                                page_by_block.insert(block_index, (phys, None));
                                if let Some(pin) = pin_src {
                                    mirror_pinned_blocks.push(pin);
                                }
                            }
                        }
                        self.plan_narrow_join_page_copies(
                            ann,
                            &hyd.page_copies,
                            &owner_lane_pages,
                            owner_local_whole,
                            memory.is_some(),
                            &mut wave_dedup,
                            narrow_resume::NarrowJoinCopyLists {
                                local_copy_binds: &mut owner_local_binds,
                                peer_copies: &mut my_copies,
                                page_by_block: &mut page_by_block,
                                mirror_pinned_blocks: &mut mirror_pinned_blocks,
                                fallback_page: &mut fallback_page,
                            },
                        )?;
                        batch_extra_pages.extend(page_by_block.values().map(|&(pid, _)| pid));
                        let mut hyd_bytes = 0u64;
                        if let Some(ref mem) = memory {
                            // On owner rank, D2D-copy locally cached blocks into `lane.pages`
                            // using contiguous run coalescing so `lane.pool_lease` cleanly owns
                            // every non-shared page without per-page driver overhead.
                            let local_pairs: Vec<(u32, u32)> = owner_local_binds
                                .into_iter()
                                .filter_map(|(block_index, src_pid)| {
                                    page_by_block
                                        .get(&block_index)
                                        .map(|&(dst_pid, _)| (src_pid, dst_pid))
                                })
                                .collect();
                            for op in coalesce_local_page_copies(&local_pairs, my_rank, mem)? {
                                stream_needs_drain = true;
                                run_local_dtod_op(
                                    self,
                                    &dm,
                                    self.stream,
                                    op.dst_va,
                                    op.src_va,
                                    op.bytes,
                                )?;
                            }
                            let ops = coalesce_peer_page_copies(&my_copies, mem)?;
                            for op in &ops {
                                stream_needs_drain = true;
                                run_peer_copy_op(
                                    self,
                                    &dm,
                                    self.stream,
                                    op.dst_va,
                                    op.dst_ctx,
                                    op.src_va,
                                    op.src_ctx,
                                    op.bytes,
                                )?;
                                hyd_bytes = hyd_bytes.saturating_add(op.bytes as u64);
                            }
                            wave_dedup.commit_assignment_copies();
                        }
                        if hyd.snapshot_copies > 0 || hyd.source_rank == my_rank {
                            if let Some(src_row) = assign.hydration_src_snapshot_row {
                                if hyd.source_rank == my_rank {
                                    hydrated_prefix_row = Some(src_row);
                                } else if let Some(cached_tx_row) = use_snapshot_ring_hydration
                                    .then(|| wave_dedup.tx_snap_row(hyd.source_rank, src_row))
                                    .flatten()
                                {
                                    hydrated_prefix_row = Some(cached_tx_row);
                                } else if use_snapshot_ring_hydration {
                                    let peer_tx_snap_row = match self
                                        .alloc_dual_mode_transfer_snapshot_row(
                                            lives,
                                            epoch,
                                            &batch_extra_pages,
                                            state_pool_rows,
                                        ) {
                                        Ok(row) => row,
                                        Err(_) if !all_reserved_tx_rows.is_empty() => {
                                            self.flush_narrow_join_ops(
                                                &mut join_burst,
                                                &mut stream_needs_drain,
                                                &dm,
                                                memory.as_ref(),
                                                use_snapshot_ring_hydration,
                                            )?;
                                            self.release_dual_mode_transfer_snapshot_rows(
                                                &all_reserved_tx_rows,
                                            );
                                            all_reserved_tx_rows.clear();
                                            wave_dedup.clear_tx_snap_rows();
                                            self.alloc_dual_mode_transfer_snapshot_row(
                                                lives,
                                                epoch,
                                                &batch_extra_pages,
                                                state_pool_rows,
                                            )?
                                        }
                                        Err(err) => return Err(err),
                                    };
                                    all_reserved_tx_rows.push(peer_tx_snap_row);
                                    if let Some(ref mem) = memory {
                                        let (s_va, s_ctx, row_bytes) =
                                            mem.state_row_va(hyd.source_rank, src_row)?;
                                        let (d_va, d_ctx, _) =
                                            mem.state_row_va(my_rank, peer_tx_snap_row)?;
                                        stream_needs_drain = true;
                                        run_peer_copy_op(
                                            self,
                                            &dm,
                                            self.stream,
                                            d_va,
                                            d_ctx,
                                            s_va,
                                            s_ctx,
                                            row_bytes,
                                        )?;
                                        hyd_bytes = hyd_bytes.saturating_add(row_bytes as u64);
                                    }
                                    wave_dedup.record_tx_snap_row(
                                        hyd.source_rank,
                                        src_row,
                                        peer_tx_snap_row,
                                    );
                                    hydrated_prefix_row = Some(peer_tx_snap_row);
                                } else if self.s.session.is_some() {
                                    bail!(
                                        "dual-mode checkpoint hydration requires an active snapshot \
                                         ring [{}..={}] because restore* refuses prefix_slot == state_slot",
                                        self.slot_lo,
                                        self.slot_hi
                                    );
                                } else {
                                    if let Some(ref mem) = memory {
                                        let (s_va, s_ctx, row_bytes) =
                                            mem.state_row_va(hyd.source_rank, src_row)?;
                                        let (d_va, d_ctx, _) =
                                            mem.live_state_row_va(my_rank, narrow_slot)?;
                                        stream_needs_drain = true;
                                        run_peer_copy_op(
                                            self,
                                            &dm,
                                            self.stream,
                                            d_va,
                                            d_ctx,
                                            s_va,
                                            s_ctx,
                                            row_bytes,
                                        )?;
                                        hyd_bytes = hyd_bytes.saturating_add(row_bytes as u64);
                                    }
                                    hydrated_prefix_row = Some(src_row);
                                }
                            }
                        }
                        if hyd_bytes > 0
                            && my_rank == (hyd.source_rank + 1) % self.world_degree_or_one()
                        {
                            dm.record_checkpoint_hydration(hyd_bytes);
                        } else if hyd_bytes > 0 {
                            dm.record_p2p_bytes(hyd_bytes);
                        }
                        if ann.owner_rank != my_rank {
                            for b in 0..hyd.hit_blocks {
                                let (pid, lease) = page_by_block.remove(&b).with_context(|| {
                                    format!(
                                        "rank {my_rank} missing hydrated KV block {b}/{} for \
                                         narrow mirror lane {}",
                                        hyd.hit_blocks, ann.lane_id
                                    )
                                })?;
                                hydrated_pages.push(pid as i32);
                                hydrated_leases.push(lease);
                            }
                        } else if hyd.source_rank != my_rank {
                            for b in owner_local_whole..hyd.hit_blocks {
                                anyhow::ensure!(
                                    page_by_block.contains_key(&b),
                                    "rank {my_rank} missing cross-rank hydrated KV block {b}/{} \
                                     for owner lane {}",
                                    hyd.hit_blocks,
                                    ann.lane_id
                                );
                            }
                        }
                        hydrated_tokens = hyd.hit_tokens;
                    } else if !assign_binds.is_empty() {
                        let unused: Vec<PinnedBlockSource> =
                            assign_binds.into_iter().filter_map(|(_, _, p)| p).collect();
                        self.release_pinned_blocks(&unused);
                    }

                    let use_narrow_resume = !epoch.narrow_menu.resume_graphs.is_empty()
                        && has_restore
                        && hydrated_tokens > 0
                        && hydrated_tokens == ann.prompt_tokens.len()
                        && hydrated_prefix_row.is_some();

                    if ann.owner_rank == my_rank {
                        epoch.narrow_slots_by_lane.insert(ann.lane_id, narrow_slot);
                        epoch.enrolled_lanes.insert(ann.lane_id);
                        if use_narrow_resume || (ann.has_narrow_prefill && !ann.owner_exact_resume)
                        {
                            epoch.mirrored_lanes.insert(ann.lane_id);
                        }
                        let cohort = lives.len().max(1);
                        let owner_idx = owner_live_idx
                            .get(&ann.lane_id)
                            .copied()
                            .filter(|&idx| !lives[idx].done)
                            .or_else(|| {
                                lives.iter().position(|l| {
                                    !l.done && dual_mode_lane_id(my_rank, l.lane_uid) == ann.lane_id
                                })
                            });
                        if let Some(idx) = owner_idx {
                            let cross_rank_hydrated = assign
                                .hydration
                                .as_ref()
                                .is_some_and(|h| h.source_rank != my_rank)
                                && hydrated_tokens > 0;
                            let hydrated_prefix = if cross_rank_hydrated {
                                hydrated_prefix_row.map(|row| (hydrated_tokens, row))
                            } else {
                                None
                            };
                            let materialized_overflow_restore = if !cross_rank_hydrated
                                && self.overflow_virtual(lives[idx].resume.prefix_slot)
                            {
                                hydrated_prefix_row
                                    .and_then(|row| i64::try_from(row).ok())
                                    .filter(|&row| row == lives[idx].resume.snapshot_slot)
                                    .map(|dst| (lives[idx].resume.prefix_slot, dst))
                            } else {
                                None
                            };
                            let prev_local_prefix_len = lives[idx].resume.prefix_len;
                            let prev_local_prefix_slot = if prev_local_prefix_len > 0 {
                                lives[idx].resume.prefix_slot
                            } else {
                                0
                            };
                            let local_prefix_slot_before =
                                (prev_local_prefix_len > 0).then_some(prev_local_prefix_slot);
                            if let Some(meta) = join_burst.assign_meta.get_mut(&narrow_slot) {
                                meta.owner_live_idx = Some(idx);
                                meta.prev_local_prefix_len = prev_local_prefix_len;
                                meta.prev_local_prefix_slot = prev_local_prefix_slot;
                            }
                            let sync_narrow_prearm = !use_narrow_resume
                                && !ann.owner_exact_resume
                                && ann.has_narrow_prefill;
                            self.restage_owner_lane_for_narrow(
                                &mut lives[idx],
                                narrow_slot,
                                narrow_gen,
                                hydrated_prefix,
                                materialized_overflow_restore,
                                cohort,
                                !sync_narrow_prearm,
                            )?;
                            if sync_narrow_prearm {
                                join_engram_prearms.push(
                                    narrow_packed_prefill::NarrowJoinEngramTarget::Owner {
                                        lane_id: ann.lane_id,
                                        narrow_slot,
                                        lane_idx: idx,
                                    },
                                );
                            }
                            if !use_narrow_resume
                                && (ann.owner_exact_resume || !ann.has_narrow_prefill)
                            {
                                // Legacy exact resume (`restore*` + wide `resume*`) or minimal
                                // wide-prefill package: drain rank-local rungs now that `lane.slot`
                                // is globally disjoint `narrow_slot`.
                                let local_res =
                                    self.advance_dp_ep_local_rungs(&mut lives[idx..=idx]);
                                if cross_rank_hydrated {
                                    let req = &mut lives[idx].per_request;
                                    req.peer_hydrated = true;
                                    req.hydrated_cached_tokens =
                                        req.hydrated_cached_tokens.max(hydrated_tokens);
                                    lives[idx].resume.prefix_len = prev_local_prefix_len;
                                    lives[idx].resume.prefix_slot = prev_local_prefix_slot;
                                    if let Some(st) = lives[idx].mtp_prefill.as_mut() {
                                        st.resume.prefix_len = prev_local_prefix_len;
                                        st.resume.prefix_slot = prev_local_prefix_slot;
                                    }
                                }
                                local_res?;
                            } else if hydrated_tokens > 0
                                && has_restore
                                && hydrated_prefix_row.is_some()
                            {
                                let prefix_slot = if use_snapshot_ring_hydration {
                                    let row = hydrated_prefix_row.with_context(|| {
                                        format!(
                                            "rank {my_rank} missing snapshot-ring row for owner \
                                             hydration of lane {}",
                                            ann.lane_id
                                        )
                                    })?;
                                    let row_i64 = i64::try_from(row)
                                        .context("owner hydration snapshot row overflows i64")?;
                                    anyhow::ensure!(
                                        row_i64 != state_slot,
                                        "owner hydration prefix_slot {row_i64} must differ from state_slot {state_slot}"
                                    );
                                    row_i64
                                } else {
                                    state_slot
                                };
                                let (pages, prompt, sampling, budget, eos_count) = {
                                    let lane = &lives[idx];
                                    (
                                        lane.pages.clone(),
                                        sampling_has_active_penalties(&lane.sampling)
                                            .then(|| Arc::clone(&lane.ids)),
                                        lane.sampling.clone(),
                                        lane_remaining_budget(lane),
                                        lane_device_eos_count(lane, self.eos.len()),
                                    )
                                };
                                let (mask, arm_w1) =
                                    self.dual_mode_owner_admission_grammar(&lives[idx]);
                                if cross_rank_hydrated {
                                    let req = &mut lives[idx].per_request;
                                    req.peer_hydrated = true;
                                    req.hydrated_cached_tokens =
                                        req.hydrated_cached_tokens.max(hydrated_tokens);
                                    lives[idx].resume.prefix_len = prev_local_prefix_len;
                                    lives[idx].resume.prefix_slot = prev_local_prefix_slot;
                                    if let Some(st) = lives[idx].mtp_prefill.as_mut() {
                                        st.resume.prefix_len = prev_local_prefix_len;
                                        st.resume.prefix_slot = prev_local_prefix_slot;
                                    }
                                }
                                let hydrated_snap_slot = if cross_rank_hydrated && use_narrow_resume
                                {
                                    self.hydrated_exact_resume_snapshot_slot(
                                        &lives[idx],
                                        state_slot,
                                        prefix_slot,
                                        local_prefix_slot_before,
                                        hydrated_tokens,
                                    )
                                    .map(|slot| (slot, false))
                                } else if cross_rank_hydrated && prev_local_prefix_len == 0 {
                                    self.try_alloc_hydrated_partial_prefix_snapshot_slot(
                                        &lives[idx],
                                        state_slot,
                                        prefix_slot,
                                        local_prefix_slot_before,
                                        hydrated_tokens,
                                        state_pool_rows,
                                        &mut wave_retained_heads,
                                    )
                                    .map(|slot| (slot, true))
                                } else {
                                    None
                                };
                                join_burst.pending_join_ops.push(RankLocalStateOp::Restore {
                                    slot: narrow_slot as i64,
                                    state_slot,
                                    prefix_slot,
                                    generation: narrow_gen,
                                    consumed: hydrated_tokens,
                                    pages: pages.clone(),
                                    prompt,
                                    sampling: sampling.clone(),
                                    budget,
                                    grammar_mask: mask,
                                    eos_count,
                                });
                                if arm_w1 {
                                    join_burst.owner_width_one_armed.push((
                                        narrow_slot,
                                        narrow_slot as i64,
                                        narrow_gen,
                                    ));
                                }
                                join_burst.owner_skip_indices.push((narrow_slot, idx));
                                #[cfg(test)]
                                join_burst.join_mock_dtods.push((
                                    narrow_slot,
                                    prefix_slot,
                                    state_slot,
                                ));
                                if let Some((snap_slot, is_partial)) = hydrated_snap_slot {
                                    join_burst
                                        .pending_join_ops
                                        .push(RankLocalStateOp::Snapshot {
                                            slot: narrow_slot as i64,
                                            src_state_slot: state_slot,
                                            dst_snapshot_slot: snap_slot,
                                            generation: narrow_gen,
                                            consumed: hydrated_tokens,
                                            expected_generated: 0,
                                            pages,
                                            sampling,
                                            budget,
                                            eos_count,
                                        });
                                    if is_partial {
                                        owner_retained_hyd_slots.push(snap_slot);
                                        join_burst.owner_hydrated_partial_checkpoints.push((
                                            narrow_slot,
                                            idx,
                                            snap_slot,
                                            hydrated_tokens,
                                        ));
                                    } else {
                                        join_burst.owner_hydrated_checkpoints.push((
                                            narrow_slot,
                                            idx,
                                            hydrated_tokens,
                                        ));
                                    }
                                    #[cfg(test)]
                                    join_burst.join_mock_dtods.push((
                                        narrow_slot,
                                        state_slot,
                                        snap_slot,
                                    ));
                                }
                            } else if has_init {
                                let (pages, prompt, sampling, budget, eos_count) = {
                                    let lane = &lives[idx];
                                    (
                                        lane.pages.clone(),
                                        sampling_has_active_penalties(&lane.sampling)
                                            .then(|| Arc::clone(&lane.ids)),
                                        lane.sampling.clone(),
                                        lane_remaining_budget(lane),
                                        lane_device_eos_count(lane, self.eos.len()),
                                    )
                                };
                                let (mask, arm_w1) =
                                    self.dual_mode_owner_admission_grammar(&lives[idx]);
                                join_burst.pending_join_ops.push(RankLocalStateOp::Init {
                                    slot: narrow_slot as i64,
                                    state_slot,
                                    generation: narrow_gen,
                                    pages,
                                    prompt,
                                    sampling,
                                    budget,
                                    grammar_mask: mask,
                                    eos_count,
                                });
                                if arm_w1 {
                                    join_burst.owner_width_one_armed.push((
                                        narrow_slot,
                                        narrow_slot as i64,
                                        narrow_gen,
                                    ));
                                }
                                join_burst.owner_skip_indices.push((narrow_slot, idx));
                            }
                        }
                    } else if use_narrow_resume || !ann.owner_exact_resume {
                        let total_pages = ann
                            .prompt_tokens
                            .len()
                            .saturating_add(lookahead)
                            .div_ceil(page_tokens)
                            .max(1);
                        let mut pages = hydrated_pages;
                        let mut page_leases = hydrated_leases;
                        let missing = total_pages.saturating_sub(pages.len());
                        for (pid, lease) in
                            self.alloc_rank_mirror_pages_for_write(missing, &mut fallback_page)?
                        {
                            pages.push(pid as i32);
                            page_leases.push(lease);
                        }
                        if use_narrow_resume || ann.has_narrow_prefill {
                            if hydrated_tokens > 0 && has_restore && hydrated_prefix_row.is_some() {
                                let prefix_slot = if use_snapshot_ring_hydration {
                                    let row = hydrated_prefix_row.with_context(|| {
                                        format!(
                                            "rank {my_rank} missing snapshot-ring row for checkpoint \
                                             hydration of lane {}",
                                            ann.lane_id
                                        )
                                    })?;
                                    let row_i64 = i64::try_from(row)
                                        .context("hydration snapshot row overflows i64")?;
                                    anyhow::ensure!(
                                        row_i64 != state_slot,
                                        "hydration restore prefix_slot {row_i64} must differ from state_slot {state_slot}"
                                    );
                                    row_i64
                                } else {
                                    state_slot
                                };
                                join_burst.pending_join_ops.push(RankLocalStateOp::Restore {
                                    slot: narrow_slot as i64,
                                    state_slot,
                                    prefix_slot,
                                    generation: narrow_gen,
                                    consumed: hydrated_tokens,
                                    pages: pages.clone(),
                                    prompt: sampling_has_active_penalties(&ann.sampling)
                                        .then(|| Arc::clone(&ann.prompt_tokens)),
                                    sampling: ann.sampling.clone(),
                                    budget: ann.budget,
                                    grammar_mask: ann.grammar_mask.as_ref().map(|m| m.to_vec()),
                                    eos_count: ann.eos_count,
                                });
                                #[cfg(test)]
                                join_burst.join_mock_dtods.push((
                                    narrow_slot,
                                    prefix_slot,
                                    state_slot,
                                ));
                            } else if has_init {
                                join_burst.pending_join_ops.push(RankLocalStateOp::Init {
                                    slot: narrow_slot as i64,
                                    state_slot,
                                    generation: narrow_gen,
                                    pages: pages.clone(),
                                    prompt: sampling_has_active_penalties(&ann.sampling)
                                        .then(|| Arc::clone(&ann.prompt_tokens)),
                                    sampling: ann.sampling.clone(),
                                    budget: ann.budget,
                                    grammar_mask: ann.grammar_mask.as_ref().map(|m| m.to_vec()),
                                    eos_count: ann.eos_count,
                                });
                            }
                        }
                        let initial_blocks =
                            (hydrated_tokens / page_tokens).min(ann.prompt_blocks.len());
                        let pinned = std::mem::take(&mut mirror_pinned_blocks);
                        if !use_narrow_resume && !ann.owner_exact_resume && ann.has_narrow_prefill {
                            let use_boot_chunk =
                                initial_narrow_wave || dm.narrow_join_uses_boot_chunk(ann.lane_id);
                            if let Some((graph, start, end)) = self
                                .predict_mirror_first_narrow_rung_with_cp4_cap(
                                    ann.prompt_tokens.len(),
                                    hydrated_tokens,
                                    use_boot_chunk,
                                    ann.is_mtp,
                                    join_cp4_cap,
                                )
                            {
                                join_engram_prearms.push(
                                    narrow_packed_prefill::NarrowJoinEngramTarget::Mirror {
                                        lane_id: ann.lane_id,
                                        owner_rank: ann.owner_rank,
                                        narrow_slot,
                                        ids: Arc::clone(&ann.prompt_tokens),
                                        graph,
                                        start,
                                        end,
                                        is_mtp: ann.is_mtp,
                                    },
                                );
                            }
                        }
                        self.insert_mirror(
                            epoch,
                            ann.lane_id,
                            LiveMirror {
                                state_slot,
                                generation: narrow_gen,
                                ids: Arc::clone(&ann.prompt_tokens),
                                sampling: ann.sampling.clone(),
                                budget: ann.budget,
                                eos_count: ann.eos_count,
                                consumed_tokens: hydrated_tokens,
                                pending_token: -1,
                                pages,
                                page_leases,
                                pinned_blocks: pinned,
                                prompt_blocks: Arc::clone(&ann.prompt_blocks),
                                block_digests: ann.prompt_blocks[..initial_blocks].to_vec(),
                                grammar_mask: ann.grammar_mask.clone(),
                            },
                        );
                        wave_dedup.record_inserted_mirror(ann.lane_id);
                    }
                    Ok(())
                })();
                wave_dedup.clear_pending_copies();
                if !mirror_pinned_blocks.is_empty() {
                    self.release_pinned_blocks(&mirror_pinned_blocks);
                }
                assign_res?;
            }

            // Arm chunk-0 Deferred Engram prefetches symmetrically across owner
            // and all `W - 1` follower ranks right before rank-local `init*`/
            // `restore*` and `exchange_phase2_sync` (packing into one single
            // `PrefetchSlot` when a multi-lane `narrow-packed_prefill*` burst
            // joins together, or coalescing 4->1 per-lane otherwise).
            self.prearm_narrow_join_engrams(
                epoch,
                lives,
                join_engram_prearms,
                initial_narrow_wave,
                join_cp4_cap,
            )?;

            // Execute all queued `init*`/`restore*` launches behind FIFO-ordered
            // P2P/D2D copies on `self.stream` with ONE single `cuStreamSynchronize`,
            // isolating any refused `restore*` without aborting the world.
            self.flush_narrow_join_ops(
                &mut join_burst,
                &mut stream_needs_drain,
                &dm,
                memory.as_ref(),
                use_snapshot_ring_hydration,
            )?;

            // Synchronize `self.submission` and refused `restore*` slots across
            // all `W` ranks, release source pins, commit non-refused lanes, and
            // recover any refused `restore*` slots via lockstep cold `init*`.
            self.finalize_narrow_join_sync_and_recover(
                epoch,
                &dm,
                assignments,
                lives,
                join_burst,
                has_init,
                &mut fallback_page,
                &mut all_owner_d2d_pins,
                &mut all_reserved_tx_rows,
                &mut owner_retained_hyd_slots,
                &mut source_pinned_slots,
                &mut source_reserved_rows,
            )
        })();
        if stream_needs_drain && self.s.session.is_some() && !super::shutdown::requested() {
            let _ = self.s.cuda.stream_sync(self.stream);
        }
        if joins_res.is_err() {
            wave_dedup.rollback_on_error(self, epoch);
        }
        if !all_owner_d2d_pins.is_empty() {
            self.release_pinned_blocks(&all_owner_d2d_pins);
        }
        self.release_dual_mode_transfer_snapshot_rows(&all_reserved_tx_rows);
        for slot in owner_retained_hyd_slots {
            self.reserved_snapshots.remove(&slot);
        }
        for binds in pre_pinned {
            if !binds.is_empty() {
                let unused: Vec<PinnedBlockSource> =
                    binds.into_iter().filter_map(|(_, _, p)| p).collect();
                self.release_pinned_blocks(&unused);
            }
        }
        if !source_pinned_slots.is_empty() {
            self.release_cached_pins(&source_pinned_slots);
        }
        if !source_reserved_rows.is_empty() {
            self.release_dual_mode_transfer_snapshot_rows(&source_reserved_rows);
        }
        joins_res
    }

    fn world_degree_or_one(&self) -> usize {
        self.rank_world_ref().map_or(1, |w| w.degree().max(1))
    }

    /// Execute one lockstep narrow dense decode step (`narrow-decode*`) across
    /// all `W` ranks.
    #[allow(clippy::too_many_arguments)]
    fn run_narrow_decode_step(
        &mut self,
        epoch: &mut DualModeEpochState,
        lives: &mut Vec<Live>,
        graph: &str,
        cohort: &[NarrowCohortSlot],
        fingerprint: ember_cuda::BatchFingerprint,
        trace_step: i64,
        first_error: &mut Option<anyhow::Error>,
    ) -> Result<()> {
        self.launch_gate_graph = None;
        self.launch_fingerprint = Some(fingerprint);
        let mut my_outcomes = Vec::new();
        let mut my_masks = Vec::new();

        #[cfg(test)]
        if self.s.session.is_none() {
            crate::serve::sim4::sleep_decode(cohort.len());
            self.launch(0, graph)?;
            let my_ids: BTreeSet<u64> = cohort
                .iter()
                .filter(|c| c.owner_rank == self.rank)
                .map(|c| c.lane_id)
                .collect();
            let mut ready = Vec::new();
            let mut waiting = Vec::new();
            for lane in std::mem::take(lives) {
                let lid = dual_mode_lane_id(self.rank, lane.lane_uid);
                if !lane.done && my_ids.contains(&lid) {
                    ready.push(lane);
                } else {
                    waiting.push(lane);
                }
            }
            let mut finished_lanes = Vec::new();
            if !ready.is_empty() {
                let sampled: Vec<i64> = ready
                    .iter()
                    .map(|lane| {
                        crate::serve::sim4::decode_token(lane.slot, lane.steps as usize) as i64
                    })
                    .collect();
                let terminal = vec![false; ready.len()];
                let commit = vec![true; ready.len()];
                let finished =
                    self.commit_dense_publications(&mut ready, &sampled, &terminal, None, &commit)?;
                for lane in ready.iter().chain(finished.iter()) {
                    let lid = dual_mode_lane_id(self.rank, lane.lane_uid);
                    my_outcomes.push(NarrowStepOutcome {
                        lane_id: lid,
                        accepted_tokens: 1,
                        new_pending_token: u32::try_from(lane.pending).ok(),
                        finished: lane.done,
                        newly_completed_blocks: Vec::new(),
                        spec_offered: 0,
                        spec_accepted: 0,
                    });
                    my_masks.push((lid, None));
                }
                finished_lanes = finished;
            }
            ready.extend(waiting);
            *lives = ready;
            narrow_split::append_deferred_retired_outcomes(
                &mut epoch.deferred_retired_lanes,
                &mut my_outcomes,
            );
            let batch = epoch.dual_mode.exchange_outcomes(
                self.rank,
                DualModeOutcomeReport {
                    rank: self.rank,
                    outcomes: my_outcomes,
                    grammar_masks: my_masks,
                    max_submission: self.submission,
                },
            )?;
            self.submission = self.submission.max(batch.max_submission);
            self.apply_mirror_outcomes(epoch, &batch);
            for done_lane in finished_lanes {
                if let Some(held) = self.finish_lane(done_lane, first_error) {
                    lives.push(held);
                }
            }
            self.sweep_done_lanes(lives, first_error);
            return Ok(());
        }

        let (stage_lanes_owned, sampling_ref, max_budget) =
            self.collect_narrow_cohort_stage_data(epoch, lives, cohort)?;
        let token_holders: Vec<[u32; 1]> = stage_lanes_owned
            .iter()
            .map(|d| [u32::try_from(d.pending).unwrap_or(0)])
            .collect();
        let stage_lanes: Vec<ember_core::stage_contract::Lane<'_>> = stage_lanes_owned
            .iter()
            .zip(token_holders.iter())
            .map(|(d, toks)| ember_core::stage_contract::Lane {
                slot: d.narrow_slot as i64,
                generation: d.generation,
                consumed: d.consumed as i64,
                pending: d.pending,
                tokens: toks.as_slice(),
                pages: d.pages,
                state_slot: d.state_slot,
                seed: d.seed,
                top_k: d.top_k,
                sample: true,
                eos_count: d.eos_count.min(self.eos.len()),
            })
            .collect();
        let mut extra_writes = Vec::new();
        for item in cohort {
            if let Some(&pending_tok) = epoch.pending_seed_by_lane.get(&item.lane_id) {
                if let Some(write) = crate::serve::waves::forced_pending_token_write(
                    &self.s.plan,
                    0,
                    item.narrow_slot as i64,
                    pending_tok,
                ) {
                    extra_writes.push(write);
                }
            }
        }
        if let Some(words) = self
            .grammar
            .as_ref()
            .map(|b| b.mask_words)
            .filter(|&w| w > 0)
        {
            let live_idx: Option<FastU64Map<usize>> = (lives.len() > 8 && cohort.len() > 4)
                .then(|| dcp_sharded::build_agreed_live_index(self.rank, lives));
            for item in cohort {
                let maybe_mask: Option<&[u32]> = if item.owner_rank == self.rank {
                    let lane = match live_idx.as_ref() {
                        Some(m) => m.get(&item.lane_id).map(|&idx| &lives[idx]),
                        None => dcp_sharded::find_owned_lane_for_agreed_step(
                            self.rank,
                            lives,
                            item.lane_id,
                        ),
                    };
                    lane.and_then(|l| l.grammar.as_ref())
                        .map(|g| g.launch_mask())
                } else {
                    epoch
                        .mirrors
                        .get(&item.lane_id)
                        .and_then(|m| m.grammar_mask.as_deref())
                };
                if let Some(mask) = maybe_mask {
                    extra_writes.push(crate::grammar_serve::mask_write(
                        0,
                        item.narrow_slot,
                        words,
                        mask,
                    ));
                }
            }
        }
        let decode_seq = self.launch_narrow_cohort_graph(
            graph,
            &stage_lanes,
            &sampling_ref,
            max_budget,
            &extra_writes,
            true,
        )?;
        for item in cohort {
            epoch.pending_seed_by_lane.remove(&item.lane_id);
        }
        let decode_frame = ember_core::stage_contract::completion_frame(&self.s.plan, decode_seq);
        let my_ids: BTreeSet<u64> = cohort
            .iter()
            .filter(|c| c.owner_rank == self.rank)
            .map(|c| c.lane_id)
            .collect();
        let page_tokens = self.page_tokens.max(1);
        let mut ready = Vec::new();
        let mut waiting = Vec::new();
        for lane in std::mem::take(lives) {
            let lid = dual_mode_lane_id(self.rank, lane.lane_uid);
            if !lane.done && my_ids.contains(&lid) {
                ready.push(lane);
            } else {
                waiting.push(lane);
            }
        }
        let mut finished_lanes = Vec::new();
        if !ready.is_empty() {
            let before_blocks: Vec<(u64, usize)> = ready
                .iter()
                .map(|lane| {
                    (
                        dual_mode_lane_id(self.rank, lane.lane_uid),
                        lane.ids.len().saturating_add(lane.generated) / page_tokens,
                    )
                })
                .collect();
            let mut sampled = Vec::with_capacity(ready.len());
            let mut terminal = Vec::with_capacity(ready.len());
            for lane in &ready {
                let allow_recovery = std::cell::Cell::new(self.stream != 0);
                let hdr = crate::session::readback::read_record_header_on_stream_or_ahead(
                    &self.s,
                    decode_frame,
                    lane.slot,
                    self.rank,
                    self.stream,
                    &allow_recovery,
                    None,
                )?;
                sampled.push(hdr.sampled);
                terminal.push(hdr.status == 2);
            }
            let commit = vec![true; ready.len()];
            let finished =
                self.commit_dense_publications(&mut ready, &sampled, &terminal, None, &commit)?;
            let before_map: Option<FastU64Map<usize>> = (before_blocks.len() > 8).then(|| {
                let mut m = fast_u64_map(before_blocks.len());
                for &(id, b) in &before_blocks {
                    m.entry(id).or_insert(b);
                }
                m
            });
            for lane in ready.iter().chain(finished.iter()) {
                let lid = dual_mode_lane_id(self.rank, lane.lane_uid);
                let prev_b = match before_map.as_ref() {
                    Some(m) => m.get(&lid).copied().unwrap_or(0),
                    None => before_blocks
                        .iter()
                        .find(|(id, _)| *id == lid)
                        .map_or(0, |(_, b)| *b),
                };
                let after_b = lane.ids.len().saturating_add(lane.generated) / page_tokens;
                let newly_completed_blocks = epoch.digests.newly_completed_lane_blocks_with_salt(
                    lid,
                    &lane.ids,
                    &lane.out,
                    prev_b,
                    after_b,
                    page_tokens,
                    lane.cache_salt,
                );
                let mask = lane
                    .grammar
                    .as_ref()
                    .map(|g| Arc::from(g.launch_mask().to_vec().into_boxed_slice()));
                my_outcomes.push(NarrowStepOutcome {
                    lane_id: lid,
                    accepted_tokens: 1,
                    new_pending_token: u32::try_from(lane.pending).ok(),
                    finished: lane.done,
                    newly_completed_blocks,
                    spec_offered: 0,
                    spec_accepted: 0,
                });
                my_masks.push((lid, mask));
            }
            finished_lanes = finished;
        }
        ready.extend(waiting);
        *lives = ready;
        let _ = trace_step;
        narrow_split::append_deferred_retired_outcomes(
            &mut epoch.deferred_retired_lanes,
            &mut my_outcomes,
        );

        let batch = epoch.dual_mode.exchange_outcomes(
            self.rank,
            DualModeOutcomeReport {
                rank: self.rank,
                outcomes: my_outcomes,
                grammar_masks: my_masks,
                max_submission: self.submission,
            },
        )?;
        self.submission = self.submission.max(batch.max_submission);
        self.apply_mirror_outcomes(epoch, &batch);
        // Finalize completed owner lanes (SSE close + reply snapshot) AFTER
        // `exchange_outcomes` so sibling GPUs never stall at the lockstep
        // barrier waiting on owner reply-snapshot GPU sync or TCP flush;
        // `world_submission` folded on the next `agree_step` resyncs `seq`.
        for done_lane in finished_lanes {
            if let Some(held) = self.finish_lane(done_lane, first_error) {
                lives.push(held);
            }
        }
        self.sweep_done_lanes(lives, first_error);
        Ok(())
    }

    fn collect_narrow_cohort_stage_data<'a>(
        &self,
        epoch: &'a DualModeEpochState,
        lives: &'a [Live],
        cohort: &[NarrowCohortSlot],
    ) -> Result<(Vec<NarrowStageRow<'a>>, ember_core::stage::Sampling, u32)> {
        let mut rows = Vec::with_capacity(cohort.len());
        let mut sampling_ref = ember_core::stage::Sampling::default();
        let mut max_budget = 1u32;
        let live_idx: Option<FastU64Map<usize>> = (lives.len() > 8 && cohort.len() > 4)
            .then(|| dcp_sharded::build_agreed_live_index(self.rank, lives));
        for (idx, item) in cohort.iter().enumerate() {
            if item.owner_rank == self.rank {
                let lane = match live_idx.as_ref() {
                    Some(m) => m.get(&item.lane_id).map(|&i| &lives[i]),
                    None => {
                        dcp_sharded::find_owned_lane_for_agreed_step(self.rank, lives, item.lane_id)
                    }
                }
                .with_context(|| {
                    format!(
                        "rank {} missing owned lane {} for narrow cohort",
                        self.rank, item.lane_id
                    )
                })?;
                if idx == 0 {
                    sampling_ref = lane.sampling.clone();
                }
                max_budget = max_budget.max(lane_remaining_budget(lane));
                let consumed = lane.mtp.as_ref().map_or_else(
                    || lane.ids.len().saturating_add(lane.generated),
                    |s| s.lane.consumed,
                );
                let pending = lane
                    .mtp
                    .as_ref()
                    .and_then(|s| s.lane.pending.map(i64::from))
                    .unwrap_or(lane.pending);
                rows.push(NarrowStageRow {
                    narrow_slot: item.narrow_slot,
                    state_slot: lane.state_slot,
                    generation: lane.resume.generation,
                    consumed,
                    pending,
                    desired_tokens: item.desired_tokens,
                    pages: lane.pages.as_slice(),
                    seed: lane.sampling.seed,
                    top_k: lane.sampling.top_k,
                    eos_count: lane_device_eos_count(lane, self.eos.len()),
                });
            } else {
                let mirror = epoch.mirrors.get(&item.lane_id).with_context(|| {
                    format!(
                        "rank {} missing LiveMirror {} for narrow cohort",
                        self.rank, item.lane_id
                    )
                })?;
                if idx == 0 {
                    sampling_ref = mirror.sampling.clone();
                }
                max_budget = max_budget.max(mirror.budget);
                rows.push(NarrowStageRow {
                    narrow_slot: item.narrow_slot,
                    state_slot: mirror.state_slot,
                    generation: mirror.generation,
                    consumed: mirror.consumed_tokens,
                    pending: mirror.pending_token,
                    desired_tokens: item.desired_tokens,
                    pages: mirror.pages.as_slice(),
                    seed: mirror.sampling.seed,
                    top_k: mirror.sampling.top_k,
                    eos_count: mirror.eos_count,
                });
            }
        }
        Ok((rows, sampling_ref, max_budget))
    }

    fn launch_narrow_cohort_graph(
        &mut self,
        graph: &str,
        lanes: &[ember_core::stage_contract::Lane<'_>],
        sampling: &ember_core::stage::Sampling,
        max_budget: u32,
        extra_writes: &[ember_core::frame::FrameWrite],
        sync_after: bool,
    ) -> Result<i64> {
        self.submission = self.submission.saturating_add(1);
        let seq = self.submission;
        let first_slot = lanes.first().map_or(0, |l| l.slot);
        let first_gen = lanes.first().map_or(1, |l| l.generation);
        let first_state = lanes.first().map_or(1, |l| l.state_slot);
        let first_consumed = lanes.first().map_or(0, |l| l.consumed);
        let first_pending = lanes.first().map_or(-1, |l| l.pending);
        let first_pages = lanes.first().map_or(&[][..], |l| l.pages);
        let first_eos = lanes.first().map_or(self.eos.len(), |l| l.eos_count);
        let planned = {
            let (graph_idx, compiled) = self
                .wide_stage
                .graph_stage(&self.contracts, &self.s.plan, graph)
                .with_context(|| format!("narrow graph {graph:?} missing from contract"))?;
            let contract = &self.contracts.model.graphs[graph_idx];
            let ctx = ember_core::stage_contract::StageCtx {
                slot: first_slot,
                generation: first_gen,
                seq,
                tokens: &[],
                prompt: &[],
                positions_start: 0,
                consumed: first_consumed,
                snapshot_consumed: first_consumed,
                pending: first_pending,
                pages: first_pages,
                state_slot: first_state,
                execution_rows: contract
                    .state_rows_per_request
                    .max(u64::try_from(self.state_block_rows.max(1)).unwrap_or(1)),
                snapshot_slot: first_state,
                prefix_slot: -1,
                concurrency: lanes.len().max(1) as u64,
                lanes,
                compact_request_rows: false,
                padded_submission_rows: true,
                cache: Some(&self.contracts.model.cache),
                image: None,
                images: &[],
                feature_slot: -1,
                feature_offset: 0,
                image_token: ember_core::stage::IMAGE_TOKEN,
                audio: None,
                audio_feature_slot: -1,
                audio_feature_offset: 0,
                audio_token: 0,
                sampling,
                max_new_tokens: max_budget.max(1),
                eos_ids: &self.eos,
                eos_count: first_eos.min(self.eos.len()),
                sample: true,
                grammar: None,
            };
            compiled.plan_graph_skip_resident_masks(
                contract,
                &self.s.plan,
                &ctx,
                0,
                ember_core::stage_contract::SlotMask::EMPTY,
            )
        };
        if let Some(reason) = planned.capacity_refused() {
            bail!("narrow cohort graph {graph}: {reason}");
        }
        let write_refs: Vec<&ember_core::frame::FrameWrite> =
            planned.writes.iter().chain(extra_writes.iter()).collect();
        let exec = self.ensure_built(graph, false, None, None)?;
        let total_live: usize = lanes.iter().map(|l| l.tokens.len().max(1)).sum();
        let (engram_tokens, engram_live) = if self.engram_full() && self.engram_consumes(graph) {
            (self.engram_rows_for(graph)?, total_live)
        } else {
            (0, 0)
        };
        let enqueued = !write_refs.is_empty();
        let mut staged = match self.enqueue_prefill_writes(&write_refs, None, "narrow cohort") {
            Ok(owner) => owner,
            Err((mut owner, err)) => {
                self.settle_abandoned_prefill_upload(&mut owner, enqueued);
                return Err(err);
            }
        };
        let wall_began = std::time::Instant::now();
        let launch_events = self.arm_spec_launch_events();
        let res = (|| -> Result<()> {
            let ticket = self.launch_with_engram(exec, graph, seq, engram_tokens, engram_live)?;
            if sync_after {
                let sync_res = self.s.cuda.stream_sync(self.stream);
                let final_res = if ticket.is_some() {
                    self.finish_engram_after(sync_res)
                } else {
                    sync_res
                };
                drop(ticket);
                final_res
            } else {
                drop(ticket);
                Ok(())
            }
        })();
        match res {
            Ok(()) => {
                if sync_after {
                    staged.mark_drained();
                    self.prefill_upload.synced();
                } else {
                    // Keep upload drained cleanly before returning so host buffers stay valid.
                    let _ = self.s.cuda.stream_sync(self.stream);
                    staged.mark_drained();
                    self.prefill_upload.synced();
                }
                self.finish_narrow_dense_timeline(launch_events, lanes.len(), wall_began, true);
                Ok(seq)
            }
            Err(err) => {
                self.finish_narrow_dense_timeline(launch_events, lanes.len(), wall_began, false);
                self.settle_abandoned_prefill_upload(&mut staged, enqueued);
                Err(err)
            }
        }
    }

    /// Apply merged post-step `NarrowStepOutcome`s and updated VP grammar masks
    /// to every local `LiveMirror`, populating completed prompt + decode block
    /// digests, growing local `PagePool` leases with lookahead, and harvesting
    /// completed whole blocks into `self.peer_block_cache` on clean retirement.
    pub(in crate::serve) fn apply_mirror_outcomes(
        &mut self,
        epoch: &mut DualModeEpochState,
        batch: &crate::dual_mode::live::DualModeOutcomeBatch,
    ) {
        let page_tokens = self.page_tokens.max(1);
        let lookahead = epoch.lookahead_tokens(self.mtp_policy.draft_tokens);
        let mut fallback_page = 900u32;
        let mut alias_index = None;
        for outcome in &batch.outcomes {
            if outcome.finished {
                epoch
                    .dual_mode
                    .clear_narrow_join_boot_chunk(outcome.lane_id);
                epoch.mirror_prearmed.remove(&outcome.lane_id);
                if let Some(mut mirror) = epoch.mirrors.remove(&outcome.lane_id) {
                    mirror.consumed_tokens = mirror
                        .consumed_tokens
                        .saturating_add(outcome.accepted_tokens);
                    advance_mirror_block_digests(
                        &mut mirror,
                        &outcome.newly_completed_blocks,
                        page_tokens,
                    );
                    self.harvest_retired_mirror_auto(
                        epoch,
                        outcome.lane_id,
                        mirror,
                        &mut alias_index,
                    );
                }
                if epoch.sharded_kv_lanes.remove(&outcome.lane_id).is_some() {
                    epoch.dual_mode.cp_sharded_kv().remove_lane(outcome.lane_id);
                }
                epoch.narrow_slots_by_lane.remove(&outcome.lane_id);
                epoch.enrolled_lanes.remove(&outcome.lane_id);
                epoch.mirrored_lanes.remove(&outcome.lane_id);
                epoch.pending_seed_by_lane.remove(&outcome.lane_id);
                continue;
            }
            let consumed_after = if let Some(mirror) = epoch.mirrors.get_mut(&outcome.lane_id) {
                mirror.consumed_tokens = mirror
                    .consumed_tokens
                    .saturating_add(outcome.accepted_tokens);
                if let Some(tok) = outcome.new_pending_token {
                    mirror.pending_token = i64::from(tok);
                }
                advance_mirror_block_digests(mirror, &outcome.newly_completed_blocks, page_tokens);
                Some(mirror.consumed_tokens)
            } else {
                None
            };
            if let Some(consumed_tokens) = consumed_after {
                self.grow_mirror_after_outcome(
                    epoch,
                    outcome.lane_id,
                    consumed_tokens,
                    lookahead,
                    &mut fallback_page,
                );
            }
        }
        for (lane_id, mask) in &batch.grammar_masks {
            if let Some(mirror) = epoch.mirrors.get_mut(lane_id) {
                mirror.grammar_mask = mask.clone();
            }
        }
    }
}

fn advance_mirror_block_digests(
    mirror: &mut LiveMirror,
    newly_completed_blocks: &[BlockDigest],
    page_tokens: usize,
) {
    let prompt_target = (mirror.consumed_tokens / page_tokens).min(mirror.prompt_blocks.len());
    if mirror.block_digests.len() < prompt_target {
        mirror
            .block_digests
            .extend_from_slice(&mirror.prompt_blocks[mirror.block_digests.len()..prompt_target]);
    }
    if !newly_completed_blocks.is_empty() {
        mirror
            .block_digests
            .extend_from_slice(newly_completed_blocks);
    }
}

struct NarrowStageRow<'a> {
    narrow_slot: usize,
    state_slot: i64,
    generation: i64,
    consumed: usize,
    pending: i64,
    #[cfg_attr(not(test), allow(dead_code))]
    desired_tokens: usize,
    pages: &'a [i32],
    seed: u64,
    top_k: i32,
    eos_count: usize,
}

/// Conservative, world-identical lower bound on fleet-wide live decode/spec
/// lanes from the just-agreed [`DpEpStepDecision`].
pub(in crate::serve) fn wide_decision_fleet_lane_lower_bound(
    decision: &crate::rank_group::DpEpStepDecision,
    max_spec_width: usize,
) -> usize {
    match decision.kind {
        DpEpStepKind::Speculative if decision.fleet_live_lanes > 0 => decision.fleet_live_lanes,
        DpEpStepKind::Speculative => {
            let width = max_spec_width.max(1);
            decision
                .local_live_tokens
                .iter()
                .map(|&toks| toks / width)
                .sum()
        }
        DpEpStepKind::Decode if decision.fleet_live_lanes > 0 => decision.fleet_live_lanes,
        DpEpStepKind::Decode => decision.local_live_tokens.iter().sum(),
        DpEpStepKind::Prefill
        | DpEpStepKind::PackedPrefill
        | DpEpStepKind::HeteroMain
        | DpEpStepKind::HeteroSplit => decision.fleet_live_lanes,
        _ => 0,
    }
}

/// Shared steady-wide dual-mode turn skip predicate used by both live
/// [`can_skip_steady_wide_dual_mode_turn`] and `serve::trace_sim`.
#[inline]
pub(in crate::serve) fn can_skip_steady_wide_dual_mode(
    active_mode: ExecutionMode,
    mirror_in_flight: bool,
    enter_max_lanes: usize,
    prev_wide_fleet_lanes: usize,
) -> bool {
    active_mode == ExecutionMode::Wide
        && !mirror_in_flight
        && prev_wide_fleet_lanes > enter_max_lanes.saturating_add(enter_max_lanes / 2)
}

/// Whether all `W` ranks in a steady Wide DP-EP epoch may skip the dual-mode
/// `agree_step` barrier and per-round parked-checkpoint sync on this step.
#[inline]
pub(in crate::serve) fn can_skip_steady_wide_dual_mode_turn(
    epoch: &DualModeEpochState,
    prev_wide_fleet_lanes: usize,
) -> bool {
    can_skip_steady_wide_dual_mode(
        epoch.dual_mode.active_mode(),
        epoch.dual_mode.mirror_in_flight(),
        epoch.dual_mode.enter_max_lanes(),
        prev_wide_fleet_lanes,
    )
}

pub(in crate::serve) use narrow_split::narrow_split_helpers::{
    narrow_lookahead_tokens, narrow_split_proposal_matches_verify,
};

#[cfg(test)]
mod dual_mode_step_tests;
#[cfg(test)]
mod eos_count_tests;
#[cfg(test)]
mod pending_seed_tests;
#[cfg(test)]
mod perf_tests;
#[cfg(test)]
mod phase1_safety_tests;
