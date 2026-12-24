//! The boot catalogue seed: the plan, both tiers and the per-graph build;
//! moved out of `ladder.rs` unchanged.
use super::*;
use crate::session::seed_profile;

struct UnverifiedSeed {
    key: String,
    exec: u64,
    uploaded: bool,
}

/// Free memory a boot graph-seeding pass keeps when the boot starts with less
/// than `PLANE_FREE_MARGIN - CATALOGUE_SEED_FLOOR` (1.5 GiB) above the
/// allocator margin.
///
/// The plane mapper's free-memory clamp sizes the cache so
/// [`crate::session::PLANE_FREE_MARGIN`] (2 GiB) remains once the phantom
/// snapshot-pool double charge was removed (`b4f652752`). Charging that same
/// 2 GiB margin again left `free - margin <= 0`, refusing every boot ladder and
/// all 235/273 graphs on the unified dual-mode DP4-EP4 packages (`#2008`
/// c104853, c105020). PR `#2057` lowered the floor to `PLANE_FREE_MARGIN / 2`
/// (1 GiB), which covers the 120-graph wave-2 package (~0.59 GiB at DSV41's
/// measured ~4.95 MiB/graph, `#603` c33254), but caps a 2 GiB clamped boot at
/// <= 1.0 GiB total (~0.5 GiB for off-thread `PreinstBudget` after its 512 MiB
/// parallel cushion) — short of the 235-graph C256 (~1.14-1.30 GiB) and
/// 273-graph C512 (~1.32-1.46 GiB) dual-mode catalogues.
///
/// Keeping `PLANE_FREE_MARGIN / 4` (512 MiB) gives a clamped boot a 1.5 GiB
/// seed budget (~1.0 GiB parallel `PreinstBudget`) while still enforcing a hard
/// 512 MiB driver reserve via per-graph `cuMemGetInfo` probing inside the
/// 256 MiB safety band and LIFO rollback after `stream_sync`. Smaller packages
/// stop as soon as their catalogue finishes and keep the rest free.
pub(super) const CATALOGUE_SEED_FLOOR: u64 = crate::session::PLANE_FREE_MARGIN / 4;

/// Effective free-memory margin charged by one boot graph-seeding pass.
///
/// Replaces the original `free_before <= margin` step (`#2057`) with a
/// continuous, piecewise-linear clamp so both the effective margin and the
/// usable budget `free_before - catalogue_seed_margin(free_before, margin)` are
/// monotonically non-decreasing in `free_before`. KV plane granularity rounding
/// plus `SnapshotOverflow`'s `(room / row_bytes).max(1)` allocation routinely
/// leave `free_before` a few MiB above `margin` (`margin + room % row_bytes`),
/// where a step at `margin` collapsed usable budget from 1 GiB down to 1 MiB.
///
/// - `free_before <= floor`: returns `free_before` (0 budget, immediate skip).
/// - `floor <= free_before <= margin`: returns `floor` (budget `free - floor`).
/// - `margin <= free_before <= 2 * margin - floor`: keeps a flat
///   `margin - floor` (1.5 GiB) seed budget while smoothly restoring `margin`.
/// - `free_before >= 2 * margin - floor` (3.5 GiB): returns `margin` (2 GiB),
///   byte-identical to an unclamped boot.
pub(crate) fn catalogue_seed_margin(free_before: u64, margin: u64) -> u64 {
    let floor = CATALOGUE_SEED_FLOOR.min(margin);
    let reserve = margin.saturating_sub(floor);
    free_before
        .saturating_sub(reserve)
        .clamp(floor, margin)
        .min(free_before)
}

/// Effective free-memory margin charged by one boot graph-seeding pass.
///
/// Post-cache boots (`allow_clamped_floor == true`) apply
/// [`catalogue_seed_margin`] so a clamped boot sitting near `PLANE_FREE_MARGIN`
/// still seeds its full catalogue down to [`CATALOGUE_SEED_FLOOR`]. Pre-cache
/// boots (`allow_clamped_floor == false`) enforce `margin` strictly because
/// `margin` (`pre_cache_seed_margin`) already reserves post-graph headroom plus
/// the state/snapshot pools and minimum KV cache.
pub(crate) fn effective_boot_seed_margin(
    free_before: u64,
    margin: u64,
    allow_clamped_floor: bool,
) -> u64 {
    if allow_clamped_floor {
        catalogue_seed_margin(free_before, margin)
    } else {
        margin
    }
}

pub(super) struct SeedPassState {
    ledger: SeedLedger,
    margin: u64,
    seeded: usize,
    short: usize,
    local: Option<SeedRefusal>,
    exhausted: bool,
    measured: [bool; 7],
    uploaded: usize,
    upload_us: u64,
    pending_uploads: bool,
    unverified: Vec<UnverifiedSeed>,
    quarantined_unmapped: std::collections::BTreeSet<String>,
}

impl SeedPassState {
    pub(super) fn new(free_before: u64, margin: u64) -> Self {
        Self {
            ledger: SeedLedger::new(free_before, margin),
            margin,
            seeded: 0,
            short: 0,
            local: None,
            exhausted: false,
            measured: [false; 7],
            uploaded: 0,
            upload_us: 0,
            pending_uploads: false,
            unverified: Vec::new(),
            quarantined_unmapped: std::collections::BTreeSet::new(),
        }
    }

    fn note_unmapped_quarantine(&mut self, name: &str, unmapped_count: usize) {
        if self.quarantined_unmapped.insert(name.to_string()) {
            serve_err!(
                "[  warn  ] Graph quarantine.  {name}: skipping instantiation \
                 ({unmapped_count} unmapped reservation argument(s))"
            );
        }
    }

    /// Whether at least one single-node graph estimate fits above the pass margin.
    pub(super) fn has_min_headroom(&self) -> bool {
        self.ledger.fits(GRAPH_BYTES_PER_NODE)
    }

    /// Account for the unvisited tail when a fresh live probe confirmed no
    /// further non-empty graph can fit above `self.margin`.
    pub(super) fn note_exhausted_remaining(&mut self, remaining: usize) {
        if self.exhausted && remaining > 0 {
            self.short += remaining;
        }
    }

    fn note_load_err(&mut self, name: &str, detail: &str) {
        serve_err!(
            "[  warn  ] Graph seed.  {name} could not be loaded ({detail}); \
             keeping it lazy"
        );
        self.local = Some(
            self.local
                .unwrap_or(SeedRefusal::Deferred)
                .worse(SeedRefusal::Build),
        );
    }
}

/// Abstract CUDA operations for one catalogue seed pass so the production loop
/// and CPU tests drive the exact same async-upload, headroom-gated probe, and
/// LIFO rollback state machine.
pub(super) trait CatalogueSeedDevice {
    fn build(&mut self) -> Result<u64>;
    fn upload_async(&mut self, exec: u64) -> Result<()>;
    fn stream_sync(&mut self) -> Result<()>;
    fn mem_info(&mut self) -> Result<u64>;
    fn destroy_exec(&mut self, exec: u64) -> Result<()>;
    fn insert_built(&mut self, key: String, exec: u64);
    fn remove_built(&mut self, key: &str);
    fn inc_graph_uploads(&mut self);
    fn dec_graph_uploads(&mut self);
}

fn drain_pending_uploads(dev: &mut impl CatalogueSeedDevice, state: &mut SeedPassState) {
    if !state.pending_uploads {
        return;
    }
    let started = std::time::Instant::now();
    if let Err(error) = seed_profile::measure("upload_sync", None, || dev.stream_sync()) {
        serve_err!(
            "[  warn  ] Graph upload.  stream sync after async upload failed ({error:#}); \
             affected launches fall back to lazy upload"
        );
    }
    state.upload_us = state
        .upload_us
        .saturating_add(u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX));
    state.pending_uploads = false;
}

/// Synchronize any in-flight async uploads, read live free VRAM, and roll back
/// unverified seeded graphs LIFO if the allocator margin was breached.
pub(super) fn verify_catalogue_margin(
    dev: &mut impl CatalogueSeedDevice,
    state: &mut SeedPassState,
    context_name: &str,
) -> Option<u64> {
    drain_pending_uploads(dev, state);
    let mut free_after = match seed_profile::measure("mem_info", None, || dev.mem_info()) {
        Ok(free) => free,
        Err(error) => {
            serve_err!(
                "[  warn  ] Graph seed.  free-memory probe failed after {context_name} \
                 ({error}); keeping the rest lazy"
            );
            state.local = Some(
                state
                    .local
                    .unwrap_or(SeedRefusal::Deferred)
                    .worse(SeedRefusal::Probe),
            );
            state.unverified.clear();
            return None;
        }
    };
    if let Err(refusal) = crate::decode_ladder::fits_after(free_after, state.margin, state.seeded) {
        serve_err!(
            "[  warn  ] Graph seed.  {}; rolling back {} unverified graph(s) through {context_name}",
            refusal.reason(state.margin),
            state.unverified.len()
        );
        while let Some(entry) = state.unverified.pop() {
            dev.remove_built(&entry.key);
            if let Err(error) = dev.destroy_exec(entry.exec) {
                serve_err!("[  warn  ] Graph seed.  graph_exec_destroy failed: {error}");
            }
            state.seeded = state.seeded.saturating_sub(1);
            state.short += 1;
            if entry.uploaded {
                dev.dec_graph_uploads();
                state.uploaded = state.uploaded.saturating_sub(1);
            }
            if let Ok(free) = seed_profile::measure("mem_info", None, || dev.mem_info()) {
                free_after = free;
                if crate::decode_ladder::fits_after(free_after, state.margin, state.seeded).is_ok()
                {
                    break;
                }
            }
        }
        state.unverified.clear();
        state.ledger.rebase(free_after);
        state.local = Some(
            state
                .local
                .unwrap_or(SeedRefusal::Deferred)
                .worse(SeedRefusal::Memory),
        );
        return None;
    }
    state.unverified.clear();
    state.ledger.rebase(free_after);
    Some(free_after)
}

/// Price, instantiate, enqueue async upload, and account for one catalogue
/// seed through [`CatalogueSeedDevice`]. Returns `false` when the tier pass
/// must stop early (probe failure or margin rollback).
pub(super) fn seed_one_with(
    dev: &mut impl CatalogueSeedDevice,
    seed: &CatalogueSeed,
    nodes: usize,
    state: &mut SeedPassState,
) -> bool {
    let estimate = catalogue_graph_bytes(nodes);
    let force_measure = !state.measured[seed.priority as usize];
    // Rebase before a family's anchor graph when earlier unprobed graphs exist
    // so the anchor log reports this graph's exact resident delta alone and
    // checks `fits` against freshly probed VRAM.
    if force_measure
        && state.ledger.unprobed_count() > 0
        && verify_catalogue_margin(dev, state, &seed.name).is_none()
    {
        return false;
    }
    if !state.ledger.fits(estimate) {
        // A later, smaller graph may still fit: never refuse the whole run
        // because one rung is too wide, unless a fresh live probe shows less
        // than one node's estimate remains above the margin.
        state.short += 1;
        state.local = Some(
            state
                .local
                .unwrap_or(SeedRefusal::Deferred)
                .worse(SeedRefusal::Memory),
        );
        if state.ledger.unprobed_count() == 0 && !state.has_min_headroom() {
            state.exhausted = true;
            return false;
        }
        return true;
    }
    let free_at_entry = state.ledger.last_probed_free();
    let exec = match seed_profile::measure("build", Some(&seed.name), || dev.build()) {
        Ok(exec) => exec,
        Err(error) => {
            serve_err!(
                "[  warn  ] Graph seed.  {} could not be instantiated ({error:#}); \
                 keeping it lazy",
                seed.name
            );
            state.local = Some(
                state
                    .local
                    .unwrap_or(SeedRefusal::Deferred)
                    .worse(SeedRefusal::Build),
            );
            return true;
        }
    };
    // A graph executable is uploaded to the device by its first
    // `cuGraphLaunch`, not by instantiation. Enqueue the upload asynchronously
    // on `self.stream` so GPU DMA overlaps with CPU instantiation of the next
    // graph, synchronizing only at memory-probe boundaries and tier end.
    let mut uploaded_now = false;
    if uploads_at_boot(seed.priority) {
        let upload_started = std::time::Instant::now();
        match seed_profile::measure("upload_enqueue", None, || dev.upload_async(exec)) {
            Ok(()) => {
                uploaded_now = true;
                state.pending_uploads = true;
            }
            Err(error) => serve_err!(
                "[  warn  ] Graph upload.  {} could not be uploaded ({error:#}); its \
                 first launch pays the lazy upload",
                seed.name
            ),
        }
        state.upload_us = state.upload_us.saturating_add(
            u64::try_from(upload_started.elapsed().as_micros()).unwrap_or(u64::MAX),
        );
    }
    dev.insert_built(seed.key.clone(), exec);
    state.seeded += 1;
    if uploaded_now {
        dev.inc_graph_uploads();
        state.uploaded += 1;
    }
    state.unverified.push(UnverifiedSeed {
        key: seed.key.clone(),
        exec,
        uploaded: uploaded_now,
    });
    state.ledger.charge_unprobed(estimate);
    if !state.ledger.needs_probe(estimate, force_measure) {
        return true;
    }
    let Some(free_after) = verify_catalogue_margin(dev, state, &seed.name) else {
        return false;
    };
    // One measured anchor per family is the receipt the GPU ticket reads back;
    // the loop does not print 130 resident deltas.
    if force_measure {
        state.measured[seed.priority as usize] = true;
        serve_out!(
            "[    OK    ] Graph seed.  {} family: {} ({} nodes) is {:.2} MiB resident \
             (free {:.1} -> {:.1} MiB)",
            seed.priority.label(),
            seed.name,
            nodes,
            free_at_entry.saturating_sub(free_after) as f64 / (1024.0 * 1024.0),
            free_at_entry as f64 / (1024.0 * 1024.0),
            free_after as f64 / (1024.0 * 1024.0),
        );
    }
    true
}

/// Batch-lane capacity of a multi-lane `narrow-*` logical graph tail
/// (after [`ember_core::strip_narrow_graph_prefix`]), or `None` for
/// single-lane graphs (`prefill*`, `terminal_prefill*`, `init*`, etc.).
///
/// Used by [`Serving::catalogue_seed_plan`] to skip `narrow-*` captures whose
/// batch capacity exceeds the active [`crate::dual_mode::DualModePolicy::leave_above_lanes`]
/// ceiling (for example, the 8 `narrow-*32*` graphs on 4+-rank `n32` DP4-EP4
/// boots where Narrow mode widens above 16 lanes).
pub(crate) fn narrow_graph_batch_capacity(tail: &str) -> Option<usize> {
    if let Some(split) = ember_core::mtp::SplitSpecGraph::from_name(tail) {
        return Some(split.graph.batch);
    }
    if let Some(spec) = ember_core::mtp::SpecGraph::from_name(tail) {
        return Some(spec.batch);
    }
    if let Some(rest) = tail.strip_prefix("resume") {
        return rest.parse::<usize>().ok().filter(|&b| b > 0);
    }
    if crate::prefill_policy::is_packed_prefill(tail) {
        if let Some(rest) = tail
            .strip_prefix("packed-terminal-prefill-b")
            .or_else(|| tail.strip_prefix("packed-prefill-b"))
        {
            return rest
                .split('-')
                .next()
                .and_then(|b| b.parse::<usize>().ok())
                .filter(|&b| b > 0);
        }
        if let Some(rest) = tail
            .strip_prefix("terminal_packed_prefill")
            .or_else(|| tail.strip_prefix("packed_prefill"))
        {
            return rest
                .split_once('x')
                .and_then(|(b, _)| b.parse::<usize>().ok())
                .filter(|&b| b > 0);
        }
    }
    None
}

impl Serving {
    /// One executable the boot needs for a graph the catalogue declares and a
    /// request can name, under the exact `built` key its launch reads.
    ///
    /// Pure: [`Self::catalogue_seed_plan`] computes this set without a device,
    /// so a CPU test can compare it against the names the request ladders
    /// produce. `deferred` marks tier two: the graphs seeded after `/health`
    /// answers. Tier one is the state rungs a first turn names and the 4k
    /// rung; the other state widths, `resume*`, the other prefill rungs,
    /// vision/audio and every speculative shape are deferred (`graphs_ready`
    /// stays false until tier two is done).
    pub(crate) fn catalogue_seed_plan(&self) -> Vec<CatalogueSeed> {
        use crate::contract_stage::kind;
        let mut seeds: Vec<CatalogueSeed> = Vec::new();
        let mut keys: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
        let mut add = |seed: CatalogueSeed| {
            if keys.insert(seed.key.clone()) {
                seeds.push(seed);
            }
        };
        // The first tier is the state rungs a first turn can name and the 4k
        // rung a long prompt's opening chunk names; it runs before the listener
        // accepts, so `/health` 200 means those are resident and its counts are
        // honest about the rest. Every other request-nameable graph - the other
        // state widths, `resume*`, the other prefill rungs (both lane shapes),
        // vision/audio and every speculative shape - is tier two and seeds
        // after `/health`, on the dispatch thread and before its first job.
        //
        // Only the named state rungs stay in tier one: a package declares a
        // twin per batch width, and seeding all of them cost more than the
        // `/health` budget. Keep rank-local alternatives deferred when their
        // suffix ordering differs from the ordinary ladder's twin key.
        //
        // Keep every complete speculative graph on an MTP boot; split phases
        // also need executables, but only if this boot can dispatch them.
        //
        // An image request stages its prefill with the lane kernel off
        // (`run_contract` passes `images.is_empty()` to the selector), so a
        // prefill rung has a second reachable key on a package that declares a
        // vision tower. A package without one refuses the image before any
        // launch, so the second shape is not seeded there.
        let graphs = &self.contracts.model.graphs;
        let inits = first_turn_inits(graphs);
        let snapshot = crate::contract_stage::lane_snapshot_graph(&self.contracts);
        let restore = crate::contract_stage::restore_graph_name(&self.contracts.model);
        let local_init = self.rank_local_init_graph_name();
        let local_snapshot = self.rank_local_snapshot_graph_name();
        let serves_images = graphs.iter().any(|graph| graph.kind == kind::VISION);
        // The speculative catalog is `(batch, width)`-sorted; keep that order
        // inside each speculative band (the one-lane family first) so a
        // narrow wave's rungs cannot sit behind a wider capture's by name.
        let dual_mode_enabled = match self.rank_world_ref() {
            Some(w) => w.parallelism().supports_narrow_mode(),
            None => self.narrow_mtp_catalog.is_some(),
        };
        // Respect the active `DualModePolicy::leave_above_lanes` ceiling when
        // seeding `narrow-*` graphs: on 4+-rank `n32` DP4-EP4 boots, the
        // policy widens immediately above 16 lanes, making `narrow-*32*`
        // captures strictly unreachable at runtime. Skipping them keeps
        // `graphs_ready == true` (`graphs_lazy == 0`) while reclaiming ~28 MiB
        // of GPU graph memory per rank back into the KV pool (`Refs #2479`).
        let effective_narrow_max_lanes: Option<usize> = self.rank_world_ref().and_then(|w| {
            w.dual_mode()
                .map(|dm| dm.policy().leave_above_lanes)
                .or_else(|| {
                    crate::dual_mode::DualModePolicy::from_contract(&w.parallelism())
                        .map(|policy| policy.leave_above_lanes)
                })
        });
        // Rank the embedded narrow (low-concurrency C1..C32) catalog ahead of
        // the wide catalog on dual-mode boots so first-request latency shapes
        // stay resident ahead of the widest captures if a future catalogue ever
        // reaches `CATALOGUE_SEED_FLOOR`.
        let mut catalog_rank: std::collections::BTreeMap<&str, u32> =
            std::collections::BTreeMap::new();
        if dual_mode_enabled {
            if let Some(narrow_catalog) = self.narrow_mtp_catalog.as_ref() {
                for (index, named) in narrow_catalog.boot_graphs(true).enumerate() {
                    catalog_rank.insert(named.name.as_str(), index as u32);
                }
            }
            if let Some(cp_catalog) = self.cp_decode_mtp_catalog.as_ref() {
                let base = catalog_rank.len() as u32;
                for (index, named) in cp_catalog.boot_graphs(true).enumerate() {
                    catalog_rank
                        .entry(named.name.as_str())
                        .or_insert(base + index as u32);
                }
            }
        }
        if let Some(catalog) = self.mtp_catalog.as_ref() {
            let base = catalog_rank.len() as u32;
            for (index, named) in catalog
                .boot_graphs(self.mtp_split_enabled || self.packed_masks.is_some())
                .enumerate()
            {
                catalog_rank.insert(named.name.as_str(), base + index as u32);
            }
        }
        let spec_start: std::collections::BTreeSet<String> = if self.mtp_catalog.is_some() {
            self.speculative_ladder().into_iter().collect()
        } else {
            Default::default()
        };
        for graph in graphs {
            let narrow_only_tail = ember_core::strip_narrow_graph_prefix(&graph.name);
            let cp_tail =
                ember_core::strip_cp_decode_graph_prefix(&graph.name).map(|(_, tail)| tail);
            let narrow_tail = narrow_only_tail.or(cp_tail);
            if let Some(tail) = narrow_only_tail {
                if !dual_mode_enabled {
                    continue;
                }
                if let Some(max_lanes) = effective_narrow_max_lanes {
                    if narrow_graph_batch_capacity(tail).is_some_and(|batch| batch > max_lanes) {
                        continue;
                    }
                }
            } else if cp_tail.is_some() {
                if !dual_mode_enabled {
                    continue;
                }
            } else if !ember_core::is_served_graph_name(&graph.name) {
                continue;
            }
            let logical_name = narrow_tail.unwrap_or(&graph.name);
            match graph.kind {
                // The decode widths are seeded by `preinstantiate_decode_ladder`
                // under the position-bucket keys a decode launch reads; a bare
                // `decodeN` key is never looked up.
                kind::DECODE => continue,
                kind::SPECULATIVE => {
                    // A dense boot (or a package the MTP preflight refused) has
                    // no catalog and never launches one of these. A kind-8
                    // graph outside the catalog is present/not used (recipes
                    // #49's copy rounds): never instantiate or seed it.
                    let Some(&rank) = catalog_rank.get(graph.name.as_str()) else {
                        continue;
                    };
                    let priority =
                        seed_priority(logical_name, graph.kind, spec_start.contains(&graph.name));
                    let mut seed = self.catalogue_seed(&graph.name, false, true, priority);
                    seed.catalog_rank = Some(rank);
                    add(seed);
                }
                _ if crate::prefill_policy::prefill_rung_tail(logical_name).is_some() => {
                    // A terminal export's encoder-only twins are launched by
                    // the text deferral (`contract_stage::defer_to_terminal`)
                    // but never by an image or audio ladder.
                    let complete = if narrow_tail.is_some() {
                        crate::contract_stage::is_narrow_ladder_prefill(graphs, graph)
                    } else {
                        crate::contract_stage::is_ladder_prefill(graphs, graph)
                    };
                    let lane = narrow_tail.is_none()
                        && lane_prefill_selected(self.lane_attn_available, true, &graph.name);
                    // The 4k rung, not every prefill rung: the rest are what
                    // moved the pre-`/health` seed past the boot budget.
                    let deferred = narrow_tail.is_some() || name_width(logical_name) != Some(4096);
                    add(self.catalogue_seed(&graph.name, lane, deferred, SeedPriority::Prefill));
                    if serves_images && complete && narrow_tail.is_none() {
                        add(self.catalogue_seed(
                            &graph.name,
                            false,
                            deferred,
                            SeedPriority::Prefill,
                        ));
                    }
                }
                _ => {
                    let first_turn = match graph.kind {
                        kind::INIT => inits.contains(&graph.name),
                        kind::SNAPSHOT => snapshot.as_deref() == Some(graph.name.as_str()),
                        kind::RESTORE => restore.as_deref() == Some(graph.name.as_str()),
                        _ => false,
                    };
                    // Wide state transfers run per lane, even in a burst.
                    // Narrow and CP graphs retain their existing policy gates.
                    if !first_turn && narrow_tail.is_none() {
                        let reachable = match graph.kind {
                            kind::INIT => local_init == Some(logical_name),
                            kind::SNAPSHOT => local_snapshot.as_deref() == Some(logical_name),
                            kind::RESTORE => false,
                            _ => true,
                        };
                        if !reachable {
                            continue;
                        }
                    }
                    let priority = seed_priority(logical_name, graph.kind, false);
                    add(self.catalogue_seed(&graph.name, false, !first_turn, priority));
                }
            }
        }
        // A stable sort keeps the lane shape before the image shape of the same
        // prefill rung; the priority is what the budget walk needs.
        seeds.sort_by(|left, right| left.order_key().cmp(&right.order_key()));
        seeds
    }

    /// One catalogue seed for `name` under the launch shape the boot takes.
    fn catalogue_seed(
        &self,
        name: &str,
        lane_attn: bool,
        deferred: bool,
        priority: SeedPriority,
    ) -> CatalogueSeed {
        let (key, patch_gemv) = self.graph_key(name, lane_attn, None, None);
        CatalogueSeed {
            name: name.to_string(),
            lane_attn,
            key,
            patch_gemv,
            deferred,
            priority,
            prefill_width: if priority == SeedPriority::Prefill {
                name_width(name)
            } else {
                None
            },
            catalog_rank: None,
        }
    }

    /// Seed the first tier of the catalogue: the state rungs a first short turn
    /// names and the 4k rung a long prompt's opening chunk names. Runs before
    /// the listener accepts, so `/health` 200 means those are resident. The
    /// plan is in budget order ([`CatalogueSeed::order_key`]), so a margin that
    /// fits only part of it still keeps the state rungs and `prefill4096`.
    /// Everything else is [`Self::preinstantiate_catalogue_deferred`].
    pub(crate) fn preinstantiate_catalogue(&mut self) {
        self.seed_catalogue_with_margin(false, crate::session::PLANE_FREE_MARGIN, true);
    }

    /// [`Self::preinstantiate_catalogue`] with an explicit free-memory margin.
    /// Pre-cache boots pass `allow_clamped_floor = false` so graph seeding
    /// never consumes memory reserved for the state pool and minimum KV cache.
    pub(crate) fn preinstantiate_catalogue_with_margin(
        &mut self,
        margin: u64,
        allow_clamped_floor: bool,
    ) {
        self.seed_catalogue_with_margin(false, margin, allow_clamped_floor);
    }

    /// Seed the second tier after `/health` answers: the other state widths,
    /// `resume*`, every other prefill rung (both lane shapes), vision/audio
    /// and every speculative shape. The pass walks
    /// [`CatalogueSeed::order_key`], so the one-lane speculative family the
    /// controller opens with, `resume*` and the remaining state widths are
    /// resident before the shapes a first request is less likely to name; the
    /// vision tower and audio buckets are last. The dispatch loop runs this
    /// before its first job, so a request that arrives during the pass queues
    /// instead of building a graph; `graphs_ready` is recomputed from the
    /// catalogue's lazy count when the pass ends. A graph the memory margin
    /// left out still builds on the request path exactly as on main.
    pub(crate) fn preinstantiate_catalogue_deferred(&mut self) {
        self.seed_catalogue_with_margin(true, crate::session::PLANE_FREE_MARGIN, true);
    }

    /// [`Self::preinstantiate_catalogue_deferred`] with an explicit free-memory
    /// margin.
    pub(crate) fn preinstantiate_catalogue_deferred_with_margin(
        &mut self,
        margin: u64,
        allow_clamped_floor: bool,
    ) {
        self.seed_catalogue_with_margin(true, margin, allow_clamped_floor);
    }

    pub(super) fn seed_catalogue_with_margin(
        &mut self,
        deferred: bool,
        margin: u64,
        allow_clamped_floor: bool,
    ) {
        let plan = self.catalogue_seed_plan();
        let pending: Vec<CatalogueSeed> = plan
            .iter()
            .filter(|seed| seed.deferred == deferred && !self.built.contains_key(&seed.key))
            .cloned()
            .collect();
        if pending.is_empty() {
            self.finish_catalogue_tier(
                &plan,
                deferred,
                0,
                None,
                None,
                None,
                std::time::Instant::now(),
            );
            return;
        }
        let free_before = match self.s.cuda.mem_info() {
            Ok((free, _total)) => free,
            Err(error) => {
                serve_err!(
                    "[  warn  ] Graph seed.  CUDA free-memory probe failed ({error}); keeping \
                     {} graph(s) lazy",
                    pending.len()
                );
                self.finish_catalogue_tier(
                    &plan,
                    deferred,
                    0,
                    None,
                    None,
                    Some(SeedRefusal::Probe),
                    std::time::Instant::now(),
                );
                return;
            }
        };
        let seed_margin = effective_boot_seed_margin(free_before, margin, allow_clamped_floor);
        if seed_margin != margin {
            const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
            let tier = if deferred { "tier 2" } else { "tier 1" };
            serve_err!(
                "[  NOTE  ] Graph seed.  {tier} starts with {:.2} GiB free (inside the {:.2} GiB \
                 reserve band above the {:.2} GiB allocator margin); seeding against a {:.2} GiB \
                 floor so requests do not build the catalogue",
                free_before as f64 / GIB,
                margin.saturating_sub(CATALOGUE_SEED_FLOOR.min(margin)) as f64 / GIB,
                margin as f64 / GIB,
                seed_margin as f64 / GIB,
            );
        }
        let mut state = SeedPassState::new(free_before, seed_margin);
        let started = std::time::Instant::now();
        let _profile = if deferred {
            seed_profile::Tier::start(self.rank, self.mtp_split_enabled)
        } else {
            None
        };
        if !state.has_min_headroom() {
            // Zero headroom above `seed_margin`: skip metadata parse, rank
            // LowerPlan, worker spawn, and Payload-2 template construction
            // instead of decoding every pending graph only to refuse it.
            state.short = pending.len();
            state.local = Some(SeedRefusal::Memory);
            state.exhausted = true;
        } else {
            let windows = crate::session::graph_batch::plan_seed_windows(
                &pending,
                |seed| seed.name.as_str(),
                crate::session::graph_batch::SEED_PREFETCH_WINDOW,
            );
            let man_raw = std::sync::Arc::clone(&self.s.man_raw);
            match self.s.pkg.metadata_of(&man_raw) {
                Err(error) => {
                    // Metadata parse failure affects every seed uniformly, matching
                    // the legacy per-seed `load_graph_for_launch` error path.
                    for seed in &pending {
                        if crate::serve::shutdown::requested() {
                            break;
                        }
                        state.note_load_err(&seed.name, &error.to_string());
                    }
                }
                Ok(meta) => {
                    let p2_for_prefetch = if self.s.overlay.is_none() {
                        self.s.pkg.payload2_shared()
                    } else {
                        None
                    };
                    if let Some(p2) = p2_for_prefetch {
                        self.seed_catalogue_payload2_pipelined(
                            &meta, &p2, &pending, &windows, &mut state,
                        );
                    } else {
                        self.seed_catalogue_batched(&meta, &pending, &windows, &mut state);
                    }
                }
            }
        }
        // Drain any remaining asynchronous graph uploads on `self.stream` and
        // verify the final free-memory margin before `/health` or dispatch
        // resumes.
        if !state.unverified.is_empty() || state.pending_uploads {
            let mut drain_dev = ServingCatalogueDevice {
                serving: self,
                build_target: None,
                destroyer: None,
            };
            let _ = verify_catalogue_margin(&mut drain_dev, &mut state, "tier end");
        }
        if state.uploaded > 0 {
            serve_out!(
                "[    OK    ] Graph upload.  {} boot graph(s) uploaded to the device in \
                 {:.2}s ({} this boot); first prefill/speculative launches are device hits",
                state.uploaded,
                state.upload_us as f64 / 1_000_000.0,
                self.graph_uploads,
            );
        }
        if state.short > 0 {
            serve_err!(
                "[  warn  ] Graph seed.  {} graph(s) did not fit above the {:.2} GiB allocator \
                 margin; keeping them lazy",
                state.short,
                seed_margin as f64 / (1024.0 * 1024.0 * 1024.0),
            );
        }
        let free_after = state.ledger.last_probed_free();
        if !state.quarantined_unmapped.is_empty() {
            self.metrics.quarantined_unmapped_graphs.fetch_add(
                state.quarantined_unmapped.len() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
        }
        let pruned_any = self.apply_unmapped_graph_quarantine(&mut state);
        let final_plan = if pruned_any {
            self.catalogue_seed_plan()
        } else {
            plan
        };
        self.finish_catalogue_tier(
            &final_plan,
            deferred,
            state.seeded,
            Some(free_before),
            Some(free_after),
            state.local,
            started,
        );
    }

    /// Prune quarantined redundant split-verifier graphs from the active
    /// speculative catalogs so no planner or DP-EP step report ever selects a
    /// graph whose rank-argument audit reported unmapped reservation pointers.
    ///
    /// Any quarantined graph that is not a redundant split verifier (e.g. a
    /// prefill/state graph or the sole verifier for a proposal rung) is left
    /// unpruned and marks the tier with [`SeedRefusal::Build`] so boot fails
    /// closed instead of claiming `graphs_ready`.
    fn apply_unmapped_graph_quarantine(&mut self, state: &mut SeedPassState) -> bool {
        if state.quarantined_unmapped.is_empty() {
            return false;
        }
        let mut pruned: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
        for catalog in [
            self.mtp_catalog.as_mut(),
            self.narrow_mtp_catalog.as_mut(),
            self.cp_decode_mtp_catalog.as_mut(),
        ]
        .into_iter()
        .flatten()
        {
            for name in catalog.prune_redundant_split_verifiers(&state.quarantined_unmapped) {
                pruned.insert(name);
            }
        }
        if !pruned.is_empty() {
            let names: Vec<&str> = pruned.iter().map(String::as_str).collect();
            serve_err!(
                "[  warn  ] Graph quarantine.  pruned {} redundant split-verify graph(s) \
                 with unmapped reservation args: [{}]",
                names.len(),
                names.join(", "),
            );
        }
        let unprunable: Vec<&str> = state
            .quarantined_unmapped
            .iter()
            .filter(|name| !pruned.contains(name.as_str()))
            .map(String::as_str)
            .collect();
        if !unprunable.is_empty() {
            serve_err!(
                "[  ERR   ] Graph quarantine.  {} required graph(s) carry unmapped \
                 reservation args and cannot be pruned safely: [{}]",
                unprunable.len(),
                unprunable.join(", "),
            );
            state.local = Some(
                state
                    .local
                    .unwrap_or(SeedRefusal::Deferred)
                    .worse(SeedRefusal::Build),
            );
        }
        !pruned.is_empty()
    }

    /// Streaming Payload-2 catalogue seeder: overlaps a persistent bounded pool
    /// of CPU resource-decompress + protobuf-parse + rank-lowering workers with
    /// GPU `cuGraphInstantiate` / `cuGraphUpload`, delivering graph 0 as soon
    /// as it completes without an 8-graph cold-start or per-window barrier.
    fn seed_catalogue_payload2_pipelined(
        &mut self,
        meta: &ember_core::Metadata<'_>,
        p2: &std::sync::Arc<ember_core::Payload2>,
        pending: &[CatalogueSeed],
        windows: &[crate::session::graph_batch::SeedWindow],
        state: &mut SeedPassState,
    ) {
        use crate::session::graph_batch::{
            emit_rank_audit, plan_seed_runs, prefetch_worker_budget,
            stream_payload2_graphs_prebuilt, PrefetchedSeedGraph, RunPrebuildPlan,
            SEED_GRAPH_BUILD_INFLIGHT, SEED_STREAM_INFLIGHT,
        };
        use crate::session::graph_parallel::{
            with_async_graph_destroyer, ParallelGraphBuildContext, PreinstBudget,
        };
        use std::sync::atomic::{AtomicBool, Ordering};

        // Check rank authentication and build `LowerPlan` once before spawning
        // background prefetch; fall back cleanly to synchronous batched loading
        // if rank preflight or plan construction refuses.
        let pk = self.s.pk;
        let mut rank_ctx = self.s.rank_ctx.take();
        let rank_u32 = match rank_ctx.as_ref() {
            Some(ctx) => match u32::try_from(ctx.rank) {
                Ok(r) => match self.s.pkg.prepare_rank_read(meta, &pk, ctx.rank) {
                    Ok(()) => Some(r),
                    Err(_) => {
                        self.s.rank_ctx = rank_ctx;
                        self.seed_catalogue_batched(meta, pending, windows, state);
                        return;
                    }
                },
                Err(_) => {
                    self.s.rank_ctx = rank_ctx;
                    self.seed_catalogue_batched(meta, pending, windows, state);
                    return;
                }
            },
            None => None,
        };
        let mut own_audits = rank_ctx
            .as_mut()
            .map(|ctx| std::mem::take(&mut ctx.own_audits))
            .unwrap_or_default();
        let lower_plan = match rank_ctx.as_ref() {
            Some(ctx) => {
                let lower_ctx = ember_core::rank::LowerContext::new(
                    ctx.rank,
                    &ctx.directory,
                    &ctx.rank_zero,
                    &ctx.schedule,
                    &ctx.tensors,
                );
                match ember_core::rank::LowerPlan::new(&lower_ctx) {
                    Ok(plan) => Some(plan),
                    Err(_) => {
                        if let Some(mut ctx) = rank_ctx {
                            ctx.own_audits = own_audits;
                            self.s.rank_ctx = Some(ctx);
                        }
                        self.seed_catalogue_batched(meta, pending, windows, state);
                        return;
                    }
                }
            }
            None => None,
        };

        let runs = plan_seed_runs(pending, |seed| seed.name.as_str());
        let run_names: Vec<&str> = runs.iter().map(|r| r.name.as_str()).collect();
        // Identify the first run of each unmeasured priority family and keep an
        // `SEED_GRAPH_BUILD_INFLIGHT`-wide template-only isolation buffer past
        // every anchor so worker `cuGraphInstantiateWithFlags` allocations
        // never land inside an anchor's `mem_info` delta.
        let mut family_seen = state.measured;
        let mut anchor_runs: Vec<usize> = Vec::new();
        for (run_idx, run) in runs.iter().enumerate() {
            let mut has_anchor = false;
            for seed in &pending[run.start..run.end] {
                let p = seed.priority as usize;
                if !family_seen[p] {
                    family_seen[p] = true;
                    has_anchor = true;
                }
            }
            if has_anchor {
                anchor_runs.push(run_idx);
            }
        }
        let workers = prefetch_worker_budget();
        let isolation_window = SEED_GRAPH_BUILD_INFLIGHT.max(workers);
        let allow_inst_run = |run_idx: usize| -> bool {
            !anchor_runs
                .iter()
                .any(|&anchor| run_idx >= anchor && run_idx <= anchor + isolation_window)
        };
        let run_plans: Vec<RunPrebuildPlan> = runs
            .iter()
            .enumerate()
            .map(|(run_idx, r)| {
                let slice = &pending[r.start..r.end];
                if slice.iter().any(|s| s.patch_gemv) {
                    RunPrebuildPlan::Skip
                } else if slice.len() == 1 {
                    RunPrebuildPlan::Single {
                        lane_attn: slice[0].lane_attn,
                        allow_instantiate: allow_inst_run(run_idx),
                    }
                } else {
                    let allow_inst = allow_inst_run(run_idx);
                    RunPrebuildPlan::Multi(
                        slice.iter().map(|s| (s.lane_attn, allow_inst)).collect(),
                    )
                }
            })
            .collect();
        let cuda_owner = std::rc::Rc::clone(&self.s.cuda);
        let graph_ctx = cuda_owner.boot_graph_context();
        let parallel_ctx =
            if graph_ctx.is_some() && run_plans.iter().any(RunPrebuildPlan::is_enabled) {
                ParallelGraphBuildContext::try_new(&mut self.s, &run_names)
            } else {
                None
            };
        let prebuilt = graph_ctx.zip(parallel_ctx.as_ref());
        let preinst_budget = PreinstBudget::new(state.ledger.last_probed_free(), state.margin);
        let max_inflight = if prebuilt.is_some() {
            SEED_GRAPH_BUILD_INFLIGHT
        } else {
            SEED_STREAM_INFLIGHT
        };
        let cancel = AtomicBool::new(false);
        let destroyer_ctx = if prebuilt.is_some() { graph_ctx } else { None };
        with_async_graph_destroyer(destroyer_ctx, |destroyer| {
            stream_payload2_graphs_prebuilt(
                p2.as_ref(),
                rank_u32,
                lower_plan.as_ref(),
                &run_names,
                &run_plans,
                prebuilt,
                Some((&preinst_budget, &catalogue_graph_bytes)),
                &cancel,
                workers,
                max_inflight,
                |run_idx, prefetched, wait| {
                    if let Some((wait_start, wait_elapsed)) = wait {
                        seed_profile::record("load_exposed", None, wait_start, wait_elapsed);
                    }
                    if crate::serve::shutdown::requested() {
                        cancel.store(true, Ordering::Release);
                        return false;
                    }
                    let run = &runs[run_idx];
                    let mut stopped_at: Option<usize> = None;
                    let ok = match prefetched {
                        PrefetchedSeedGraph::Prebuilt(ready) => {
                            let seed = &pending[run.start];
                            if crate::serve::shutdown::requested() {
                                cancel.store(true, Ordering::Release);
                                return false;
                            }
                            emit_rank_audit(&mut own_audits, &seed.name, ready.audit.as_ref());
                            let unmapped = ready.audit.as_ref().map_or(0, |a| a.unmapped_count());
                            if unmapped > 0 {
                                state.note_unmapped_quarantine(&seed.name, unmapped);
                                drop(ready.result);
                                true
                            } else {
                                let seeded = self.seed_one_prebuilt_catalogue_graph(
                                    seed,
                                    ready.counts.0,
                                    ready.result,
                                    destroyer,
                                    state,
                                );
                                if !seeded {
                                    stopped_at = Some(run.start + 1);
                                }
                                seeded
                            }
                        }
                        PrefetchedSeedGraph::PrebuiltBatch { audit, items } => {
                            let unmapped = audit.as_ref().map_or(0, |a| a.unmapped_count());
                            let mut keep_going = true;
                            for (offset, (seed, ready)) in
                                pending[run.start..run.end].iter().zip(items).enumerate()
                            {
                                if crate::serve::shutdown::requested() {
                                    keep_going = false;
                                    break;
                                }
                                emit_rank_audit(&mut own_audits, &seed.name, audit.as_ref());
                                if unmapped > 0 {
                                    state.note_unmapped_quarantine(&seed.name, unmapped);
                                    drop(ready.result);
                                    continue;
                                }
                                if !self.seed_one_prebuilt_catalogue_graph(
                                    seed,
                                    ready.counts.0,
                                    ready.result,
                                    destroyer,
                                    state,
                                ) {
                                    stopped_at = Some(run.start + offset + 1);
                                    keep_going = false;
                                    break;
                                }
                            }
                            keep_going
                        }
                        PrefetchedSeedGraph::Ready(loaded) => {
                            let unmapped = loaded.audit.as_ref().map_or(0, |a| a.unmapped_count());
                            let mut keep_going = true;
                            for (offset, seed) in pending[run.start..run.end].iter().enumerate() {
                                if crate::serve::shutdown::requested() {
                                    keep_going = false;
                                    break;
                                }
                                emit_rank_audit(&mut own_audits, &seed.name, loaded.audit.as_ref());
                                if unmapped > 0 {
                                    state.note_unmapped_quarantine(&seed.name, unmapped);
                                    continue;
                                }
                                if !self.seed_one_catalogue_graph(seed, &loaded.graph, state) {
                                    stopped_at = Some(run.start + offset + 1);
                                    keep_going = false;
                                    break;
                                }
                            }
                            keep_going
                        }
                        PrefetchedSeedGraph::NeedsFallback => {
                            let clock = seed_profile::start();
                            let loaded = match (rank_u32, lower_plan.as_ref()) {
                                (Some(r), Some(plan)) => self
                                    .s
                                    .pkg
                                    .graph_for_rank(
                                        meta,
                                        &pk,
                                        self.namespace,
                                        r as usize,
                                        &run.name,
                                    )
                                    .map_err(|e| e.to_string())
                                    .and_then(|rg| plan.lower(&rg).map_err(|e| e.to_string()))
                                    .map(|lg| (std::sync::Arc::new(lg.graph), Some(lg.own_audit))),
                                _ => self
                                    .s
                                    .pkg
                                    .graph(meta, &pk, self.namespace, &run.name)
                                    .map(|g| (std::sync::Arc::new(g), None))
                                    .map_err(|e| e.to_string()),
                            };
                            seed_profile::finish(clock, "load_fallback", None);
                            let mut keep_going = true;
                            match &loaded {
                                Ok((graph, audit)) => {
                                    let unmapped = audit.as_ref().map_or(0, |a| a.unmapped_count());
                                    for (offset, seed) in
                                        pending[run.start..run.end].iter().enumerate()
                                    {
                                        if crate::serve::shutdown::requested() {
                                            keep_going = false;
                                            break;
                                        }
                                        emit_rank_audit(
                                            &mut own_audits,
                                            &seed.name,
                                            audit.as_ref(),
                                        );
                                        if unmapped > 0 {
                                            state.note_unmapped_quarantine(&seed.name, unmapped);
                                            continue;
                                        }
                                        if !self.seed_one_catalogue_graph(seed, graph, state) {
                                            stopped_at = Some(run.start + offset + 1);
                                            keep_going = false;
                                            break;
                                        }
                                    }
                                }
                                Err(msg) => {
                                    for seed in &pending[run.start..run.end] {
                                        if crate::serve::shutdown::requested() {
                                            keep_going = false;
                                            break;
                                        }
                                        state.note_load_err(&seed.name, msg);
                                    }
                                }
                            }
                            keep_going
                        }
                        PrefetchedSeedGraph::Err(error) => {
                            let msg = format!("{error:#}");
                            let mut keep_going = true;
                            for seed in &pending[run.start..run.end] {
                                if crate::serve::shutdown::requested() {
                                    keep_going = false;
                                    break;
                                }
                                state.note_load_err(&seed.name, &msg);
                            }
                            keep_going
                        }
                    };
                    if state.ledger.unprobed_count() == 0 {
                        preinst_budget.rebase(state.ledger.last_probed_free(), state.margin);
                    }
                    if !ok {
                        if let Some(next_idx) = stopped_at {
                            state.note_exhausted_remaining(pending.len().saturating_sub(next_idx));
                        }
                        cancel.store(true, Ordering::Release);
                    }
                    ok
                },
            );
        });
        if let Some(pctx) = parallel_ctx {
            pctx.merge_into_session(&mut self.s);
        }
        drop(lower_plan);
        if let Some(mut ctx) = rank_ctx {
            ctx.own_audits = own_audits;
            self.s.rank_ctx = Some(ctx);
        }
    }

    /// Windowed parallel catalogue seeder for format-4/6 packages and sessions
    /// carrying an experimental overlay, reusing one parsed [`Metadata`] across
    /// every window.
    fn seed_catalogue_batched(
        &mut self,
        meta: &ember_core::Metadata<'_>,
        pending: &[CatalogueSeed],
        windows: &[crate::session::graph_batch::SeedWindow],
        state: &mut SeedPassState,
    ) {
        for win in windows {
            if crate::serve::shutdown::requested() {
                break;
            }
            let unique_refs: Vec<&str> = win.unique_names.iter().map(String::as_str).collect();
            let clock = seed_profile::start();
            let loaded = crate::session::graph_batch::load_graphs_for_launch_batch_with_meta(
                &mut self.s,
                meta,
                &unique_refs,
                self.namespace,
            );
            seed_profile::finish(clock, "load_batched", None);
            let mut stop = false;
            for (local_idx, seed) in pending[win.start..win.end].iter().enumerate() {
                if crate::serve::shutdown::requested() {
                    stop = true;
                    break;
                }
                let u = win.seed_to_unique[local_idx];
                match &loaded[u] {
                    Ok(loaded_graph) => {
                        crate::session::graph_batch::record_session_audit(
                            &mut self.s,
                            &seed.name,
                            loaded_graph.audit.as_ref(),
                        );
                        let unmapped = loaded_graph
                            .audit
                            .as_ref()
                            .map_or(0, |a| a.unmapped_count());
                        if unmapped > 0 {
                            state.note_unmapped_quarantine(&seed.name, unmapped);
                            continue;
                        }
                        if !self.seed_one_catalogue_graph(seed, &loaded_graph.graph, state) {
                            state.note_exhausted_remaining(
                                pending.len().saturating_sub(win.start + local_idx + 1),
                            );
                            stop = true;
                            break;
                        }
                    }
                    Err(error) => {
                        state.note_load_err(&seed.name, &format!("{error:#}"));
                    }
                }
            }
            if stop {
                break;
            }
        }
    }

    /// Price, instantiate, upload, and account for one loaded catalogue seed.
    /// Returns `false` when the tier pass must stop early (probe failure or
    /// post-build memory margin rollback).
    fn seed_one_catalogue_graph(
        &mut self,
        seed: &CatalogueSeed,
        graph: &ember_core::Graph,
        state: &mut SeedPassState,
    ) -> bool {
        let (nodes, _edges, _binds, _meta) = graph.counts();
        let mut dev = ServingCatalogueDevice {
            serving: self,
            build_target: Some(CatalogueBuildInput::Loaded(seed, graph)),
            destroyer: None,
        };
        seed_one_with(&mut dev, seed, nodes, state)
    }

    /// Price, finalize, upload, and account for one catalogue seed whose
    /// `CUgraph` template or `CUgraphExec` was already constructed on a worker
    /// thread. Returns `false` when the tier pass must stop early.
    fn seed_one_prebuilt_catalogue_graph<'b>(
        &mut self,
        seed: &CatalogueSeed,
        nodes: usize,
        result: std::result::Result<
            crate::session::graph_parallel::OwnedPrebuiltGraph<'b>,
            Box<crate::session::graph_parallel::PrebuiltBuildError>,
        >,
        destroyer: Option<&crate::session::graph_parallel::AsyncGraphDestroyer>,
        state: &mut SeedPassState,
    ) -> bool {
        let mut dev = ServingCatalogueDevice {
            serving: self,
            build_target: Some(CatalogueBuildInput::Prebuilt(result)),
            destroyer,
        };
        seed_one_with(&mut dev, seed, nodes, state)
    }

    /// Record a tier's outcome and print the one summary line.
    ///
    /// `graphs_ready` is derived from the catalogue's lazy count, not stored:
    /// the report and `/health` cannot claim ready while a plan entry is absent
    /// from `built`. `local` is this tier's first refusal; the reason carried
    /// forward from an earlier tier wins when it is the more serious one.
    fn finish_catalogue_tier(
        &mut self,
        plan: &[CatalogueSeed],
        deferred: bool,
        seeded: usize,
        free_before: Option<u64>,
        free_after: Option<u64>,
        local: Option<SeedRefusal>,
        started: std::time::Instant,
    ) {
        const MIB: f64 = 1024.0 * 1024.0;
        const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
        let total = plan.len() as u64;
        let built = plan
            .iter()
            .filter(|seed| self.built.contains_key(&seed.key))
            .count() as u64;
        let lazy = total - built;
        let reason = if lazy == 0 {
            SeedRefusal::Deferred
        } else {
            self.graphs_ready
                .reason()
                .worse(local.unwrap_or(SeedRefusal::Deferred))
        };
        self.graphs_ready.set(built, lazy, reason);
        let memory = match (free_before, free_after) {
            (Some(before), Some(after)) => format!(
                "; {:.1} MiB resident (free {:.2} -> {:.2} GiB)",
                before.saturating_sub(after) as f64 / MIB,
                before as f64 / GIB,
                after as f64 / GIB,
            ),
            _ => String::new(),
        };
        let report = self.graphs_ready.report();
        serve_out!(
            "{}",
            crate::serve::catalogue_seed_line(
                if deferred { "tier 2" } else { "tier 1" },
                seeded,
                report,
                &memory,
                started.elapsed().as_secs_f32(),
            )
        );
    }

    /// Instantiate one catalogue seed under the shape its key names, from the
    /// handle the pricing pass loaded.
    fn build_catalogue_seed(
        &mut self,
        seed: &CatalogueSeed,
        graph: &ember_core::Graph,
    ) -> Result<u64> {
        crate::build_loaded_graph_named(
            &mut self.s,
            graph,
            &seed.name,
            seed.lane_attn,
            None,
            seed.patch_gemv,
            None,
        )
    }
}

enum CatalogueBuildInput<'b> {
    Loaded(&'b CatalogueSeed, &'b ember_core::Graph),
    Prebuilt(
        std::result::Result<
            crate::session::graph_parallel::OwnedPrebuiltGraph<'b>,
            Box<crate::session::graph_parallel::PrebuiltBuildError>,
        >,
    ),
}

struct ServingCatalogueDevice<'a, 'b, 'c> {
    serving: &'a mut Serving,
    build_target: Option<CatalogueBuildInput<'b>>,
    destroyer: Option<&'c crate::session::graph_parallel::AsyncGraphDestroyer>,
}

impl CatalogueSeedDevice for ServingCatalogueDevice<'_, '_, '_> {
    fn build(&mut self) -> Result<u64> {
        match self
            .build_target
            .take()
            .expect("build_target must be set before build")
        {
            CatalogueBuildInput::Loaded(seed, graph) => {
                self.serving.build_catalogue_seed(seed, graph)
            }
            CatalogueBuildInput::Prebuilt(res) => {
                crate::session::graph_parallel::finalize_prebuilt_graph(
                    &mut self.serving.s,
                    res,
                    false,
                    self.destroyer,
                )
                .map(|(exec, _)| exec)
            }
        }
    }

    fn upload_async(&mut self, exec: u64) -> Result<()> {
        self.serving
            .s
            .cuda
            .graph_upload_async(exec, self.serving.stream)
    }

    fn stream_sync(&mut self) -> Result<()> {
        self.serving.s.cuda.stream_sync(self.serving.stream)
    }

    fn mem_info(&mut self) -> Result<u64> {
        self.serving.s.cuda.mem_info().map(|(free, _total)| free)
    }

    fn destroy_exec(&mut self, exec: u64) -> Result<()> {
        self.serving.s.cuda.graph_exec_destroy(exec)
    }

    fn insert_built(&mut self, key: String, exec: u64) {
        self.serving.built.insert(key, exec);
    }

    fn remove_built(&mut self, key: &str) {
        self.serving.built.remove(key);
    }

    fn inc_graph_uploads(&mut self) {
        self.serving.graph_uploads += 1;
    }

    fn dec_graph_uploads(&mut self) {
        self.serving.graph_uploads = self.serving.graph_uploads.saturating_sub(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    struct FakeCatalogueDevice {
        free_vram: u64,
        next_exec: u64,
        next_cost: u64,
        costs: HashMap<u64, u64>,
        built: HashMap<String, u64>,
        in_flight_uploads: Vec<u64>,
        graph_uploads: u64,
        upload_calls: usize,
        sync_calls: usize,
        mem_info_calls: usize,
        destroy_calls: usize,
        fail_upload_at: Option<usize>,
        fail_mem_info_at: Option<usize>,
        external_drop_at_build: Option<(usize, u64)>,
        build_calls: usize,
    }

    impl FakeCatalogueDevice {
        fn new(free_vram: u64) -> Self {
            Self {
                free_vram,
                next_exec: 1,
                next_cost: 0,
                costs: HashMap::new(),
                built: HashMap::new(),
                in_flight_uploads: Vec::new(),
                graph_uploads: 0,
                upload_calls: 0,
                sync_calls: 0,
                mem_info_calls: 0,
                destroy_calls: 0,
                fail_upload_at: None,
                fail_mem_info_at: None,
                external_drop_at_build: None,
                build_calls: 0,
            }
        }
    }

    impl CatalogueSeedDevice for FakeCatalogueDevice {
        fn build(&mut self) -> Result<u64> {
            self.build_calls += 1;
            if let Some((at, drop_bytes)) = self.external_drop_at_build {
                if self.build_calls == at {
                    self.free_vram = self.free_vram.saturating_sub(drop_bytes);
                }
            }
            let exec = self.next_exec;
            self.next_exec += 1;
            let cost = self.next_cost;
            self.free_vram = self.free_vram.saturating_sub(cost);
            self.costs.insert(exec, cost);
            Ok(exec)
        }

        fn upload_async(&mut self, exec: u64) -> Result<()> {
            self.upload_calls += 1;
            if self.fail_upload_at == Some(self.upload_calls) {
                anyhow::bail!("injected async graph upload error");
            }
            self.in_flight_uploads.push(exec);
            Ok(())
        }

        fn stream_sync(&mut self) -> Result<()> {
            self.sync_calls += 1;
            self.in_flight_uploads.clear();
            Ok(())
        }

        fn mem_info(&mut self) -> Result<u64> {
            self.mem_info_calls += 1;
            if self.fail_mem_info_at == Some(self.mem_info_calls) {
                anyhow::bail!("injected cuMemGetInfo failure");
            }
            Ok(self.free_vram)
        }

        fn destroy_exec(&mut self, exec: u64) -> Result<()> {
            assert!(
                !self.in_flight_uploads.contains(&exec),
                "stream_sync must complete before destroying an uploaded CUgraphExec"
            );
            self.destroy_calls += 1;
            if let Some(cost) = self.costs.remove(&exec) {
                self.free_vram = self.free_vram.saturating_add(cost);
            }
            Ok(())
        }

        fn insert_built(&mut self, key: String, exec: u64) {
            self.built.insert(key, exec);
        }

        fn remove_built(&mut self, key: &str) {
            self.built.remove(key);
        }

        fn inc_graph_uploads(&mut self) {
            self.graph_uploads += 1;
        }

        fn dec_graph_uploads(&mut self) {
            self.graph_uploads = self.graph_uploads.saturating_sub(1);
        }
    }

    fn synthetic_seed(name: &str, priority: SeedPriority) -> CatalogueSeed {
        CatalogueSeed {
            name: name.to_string(),
            lane_attn: false,
            key: name.to_string(),
            patch_gemv: false,
            deferred: true,
            priority,
            prefill_width: (priority == SeedPriority::Prefill).then_some(512),
            catalog_rank: None,
        }
    }

    #[test]
    fn seed_profile_observes_the_same_keys_uploads_and_margin_probes() {
        fn pass() -> FakeCatalogueDevice {
            let free = 8u64 << 30;
            let mut dev = FakeCatalogueDevice::new(free);
            let mut state = SeedPassState::new(free, 2u64 << 30);
            for (name, priority) in [
                ("prefill512", SeedPriority::Prefill),
                ("packed-proposal1x8-drafts7", SeedPriority::SpecStart),
                ("packed-verify1x8-drafts7-tokens2", SeedPriority::SpecStart),
                (
                    "packed-speculative1x8-drafts7-tokens2",
                    SeedPriority::Speculative,
                ),
            ] {
                assert!(seed_one_with(
                    &mut dev,
                    &synthetic_seed(name, priority),
                    512,
                    &mut state
                ));
            }
            assert_eq!(state.seeded, 4);
            assert!(state.unverified.is_empty() && !state.pending_uploads);
            dev
        }

        let control = pass();
        let calls = seed_profile::count_calls(|| {
            let traced = pass();
            assert_eq!(traced.built, control.built);
            assert_eq!(
                (
                    traced.build_calls,
                    traced.upload_calls,
                    traced.sync_calls,
                    traced.mem_info_calls
                ),
                (
                    control.build_calls,
                    control.upload_calls,
                    control.sync_calls,
                    control.mem_info_calls
                )
            );
        });
        for family in ["prefill", "proposal", "verify", "complete-spec"] {
            assert_eq!(calls[&("build", family)], 1);
        }
        assert_eq!(calls[&("upload_enqueue", "all")], control.upload_calls);
        assert_eq!(calls[&("upload_sync", "all")], control.sync_calls);
        assert_eq!(calls[&("mem_info", "all")], control.mem_info_calls);
    }

    #[test]
    fn ample_vram_catalogue_pass_pipelines_async_uploads_and_batches_mem_info() {
        let margin = 2u64 << 30;
        let free_before = 12u64 << 30;
        let mut dev = FakeCatalogueDevice::new(free_before);
        let mut state = SeedPassState::new(free_before, margin);

        let mut plan = Vec::new();
        for i in 0..4 {
            plan.push((
                synthetic_seed(&format!("init_{i}"), SeedPriority::State),
                16,
                1 << 20,
            ));
        }
        for i in 0..16 {
            plan.push((
                synthetic_seed(&format!("prefill_{i}"), SeedPriority::Prefill),
                1024,
                8 << 20,
            ));
        }
        for i in 0..8 {
            plan.push((
                synthetic_seed(&format!("spec_start_{i}"), SeedPriority::SpecStart),
                512,
                4 << 20,
            ));
        }
        for i in 0..90 {
            plan.push((
                synthetic_seed(&format!("spec_rest_{i}"), SeedPriority::Speculative),
                512,
                4 << 20,
            ));
        }
        for i in 0..12 {
            plan.push((
                synthetic_seed(&format!("vision_{i}"), SeedPriority::Media),
                256,
                2 << 20,
            ));
        }

        for (seed, nodes, actual_cost) in &plan {
            dev.next_cost = *actual_cost;
            assert!(seed_one_with(&mut dev, seed, *nodes, &mut state));
        }
        if !state.unverified.is_empty() || state.pending_uploads {
            assert!(verify_catalogue_margin(&mut dev, &mut state, "tier end").is_some());
        }

        assert_eq!(state.seeded, 130);
        assert_eq!(dev.built.len(), 130);
        // Prefill (16) + SpecStart (8) + Speculative (90) = 114 async uploads;
        // State (4) and Media (12) skip boot upload.
        assert_eq!(state.uploaded, 114);
        assert_eq!(dev.graph_uploads, 114);
        assert_eq!(dev.upload_calls, 114);
        assert!(dev.in_flight_uploads.is_empty());
        // 114 async uploads synchronize only at batched probe boundaries (<= 16
        // syncs vs 114 legacy per-graph or first-launch lazy upload stalls).
        assert!(
            dev.sync_calls <= 16,
            "expected batched async upload syncs <= 16, got {}",
            dev.sync_calls
        );
        // 130 graphs probe only at family boundaries, every 16 graphs, and tier
        // end — far below the legacy 130 per-graph cuMemGetInfo calls.
        assert!(
            dev.mem_info_calls <= 20,
            "expected batched probes <= 20, got {}",
            dev.mem_info_calls
        );
        assert_eq!(state.short, 0);
        assert_eq!(state.local, None);
        assert_eq!(state.ledger.last_probed_free(), dev.free_vram);
        assert!(state.measured[SeedPriority::State as usize]);
        assert!(state.measured[SeedPriority::Prefill as usize]);
        assert!(state.measured[SeedPriority::SpecStart as usize]);
        assert!(state.measured[SeedPriority::Speculative as usize]);
        assert!(state.measured[SeedPriority::Media as usize]);
    }

    #[test]
    fn external_vram_drop_drains_async_uploads_before_lifo_rollback() {
        let margin = 2u64 << 30;
        let free_before = 4u64 << 30; // 2 GiB headroom above margin
        let mut dev = FakeCatalogueDevice::new(free_before);
        // On build #5 (inside an unprobed prefill batch), an external process
        // consumes 2.1 GiB so the batch breaches `margin` at the next probe.
        dev.external_drop_at_build = Some((5, (2u64 << 30) + (100 << 20)));
        let mut state = SeedPassState::new(free_before, margin);

        let mut stopped = false;
        for i in 0..8 {
            let seed = synthetic_seed(&format!("prefill_{i}"), SeedPriority::Prefill);
            dev.next_cost = 32 << 20;
            if !seed_one_with(&mut dev, &seed, 1024, &mut state) {
                stopped = true;
                break;
            }
        }
        if !stopped && (!state.unverified.is_empty() || state.pending_uploads) {
            let _ = verify_catalogue_margin(&mut dev, &mut state, "tier end");
        }

        // `FakeCatalogueDevice::destroy_exec` asserts `in_flight_uploads` was
        // already drained by `stream_sync` before any `CUgraphExec` destroy.
        assert!(dev.destroy_calls > 0);
        assert!(dev.in_flight_uploads.is_empty());
        assert_eq!(state.local, Some(SeedRefusal::Memory));
        // Anchor graph #0 was verified before the drop and remains built.
        assert!(dev.built.contains_key("prefill_0"));
        assert_eq!(state.seeded, dev.built.len());
        assert_eq!(state.uploaded as u64, dev.graph_uploads);
        assert_eq!(state.short, dev.destroy_calls);
    }

    #[test]
    fn headroom_band_probes_every_graph_and_errors_degrade_cleanly() {
        let margin = 2u64 << 30;
        // Start inside the 256 MiB safety band: every single graph must probe.
        let free_before = margin + (128 << 20);
        let mut dev = FakeCatalogueDevice::new(free_before);
        dev.fail_upload_at = Some(2);
        let mut state = SeedPassState::new(free_before, margin);

        for i in 0..4 {
            let seed = synthetic_seed(&format!("prefill_{i}"), SeedPriority::Prefill);
            dev.next_cost = 16 << 20;
            assert!(seed_one_with(&mut dev, &seed, 512, &mut state));
        }
        assert_eq!(
            dev.mem_info_calls, 4,
            "every graph inside safety band probes"
        );
        assert_eq!(state.seeded, 4);
        // Upload #2 failed and degraded cleanly to lazy upload; 3 uploads succeeded.
        assert_eq!(state.uploaded, 3);
        assert_eq!(dev.graph_uploads, 3);

        // Next graph hits an injected mem_info failure: stops with Probe refusal
        // while keeping the freshly built graph resident.
        dev.fail_mem_info_at = Some(5);
        let seed4 = synthetic_seed("prefill_4", SeedPriority::Prefill);
        dev.next_cost = 16 << 20;
        assert!(!seed_one_with(&mut dev, &seed4, 512, &mut state));
        assert_eq!(state.local, Some(SeedRefusal::Probe));
        assert_eq!(state.seeded, 5);
        assert!(dev.built.contains_key("prefill_4"));
    }

    #[test]
    fn seed_pass_margin_is_monotonic_and_restores_full_margin_with_headroom() {
        let margin = 2u64 << 30;
        let floor = CATALOGUE_SEED_FLOOR;
        assert_eq!(floor, 512 << 20);
        let reserve = margin - floor; // 1.5 GiB

        // At or below floor: zero usable budget.
        assert_eq!(catalogue_seed_margin(0, margin), 0);
        assert_eq!(catalogue_seed_margin(256 << 20, margin), 256 << 20);
        assert_eq!(catalogue_seed_margin(floor, margin), floor);

        // Between floor and margin: pinned at floor.
        assert_eq!(catalogue_seed_margin(1 << 30, margin), floor);
        assert_eq!(catalogue_seed_margin(margin - (16 << 20), margin), floor);
        assert_eq!(catalogue_seed_margin(margin, margin), floor);

        // Just above margin (KV rounding / overflow remainder): no cliff; budget
        // stays flat at `margin - floor` instead of dropping to 1 MiB.
        assert_eq!(
            catalogue_seed_margin(margin + (1 << 20), margin),
            floor + (1 << 20)
        );
        assert_eq!(catalogue_seed_margin(2560 << 20, margin), 1024 << 20);
        assert_eq!(catalogue_seed_margin(3 << 30, margin), 1536 << 20);

        // At and above `2 * margin - floor` (3.5 GiB): full 2 GiB margin held.
        assert_eq!(catalogue_seed_margin(margin + reserve, margin), margin);
        assert_eq!(catalogue_seed_margin(4 << 30, margin), margin);
        assert_eq!(catalogue_seed_margin(12 << 30, margin), margin);

        // Both the effective margin and usable budget `free - margin_eff` are
        // monotonically non-decreasing across the entire range.
        let mut prev_m = 0u64;
        let mut prev_b = 0u64;
        for mib in (0u64..=8192).step_by(17) {
            let free = mib << 20;
            let eff = catalogue_seed_margin(free, margin);
            let budget = free - eff;
            assert!(eff <= free, "margin {eff} must not exceed free {free}");
            assert!(eff <= margin, "margin {eff} must not exceed {margin}");
            assert!(
                eff >= prev_m,
                "margin dropped at {mib} MiB: {prev_m} -> {eff}"
            );
            assert!(
                budget >= prev_b,
                "budget dropped at {mib} MiB: {prev_b} -> {budget}"
            );
            prev_m = eff;
            prev_b = budget;
        }

        // Degenerate / smaller custom margins never panic or exceed `margin`.
        assert_eq!(catalogue_seed_margin(1 << 30, 0), 0);
        assert_eq!(catalogue_seed_margin(1 << 30, 256 << 20), 256 << 20);
        assert_eq!(catalogue_seed_margin(128 << 20, 256 << 20), 128 << 20);
    }

    /// Dual-mode unified DP4-EP4 packages (235 graphs on C256, 273 graphs on
    /// C512) scale to ~1.16-1.35 GiB resident at DSV41's measured ~4.95 MiB
    /// mean (`#603` c33254). Verify every graph seeds with zero lazy tail at
    /// `2.0 GiB`, `2.0 GiB - 16 MiB` (post-overflow row), and `2.0 GiB + 2 MiB`
    /// (where `#2057`'s step rule dropped budget to 2 MiB), and that
    /// `PreinstBudget` doubles its off-thread instantiation window.
    #[test]
    fn clamped_dp4_ep4_235_and_273_graph_catalogues_seed_completely_without_cliff() {
        use crate::session::graph_parallel::PreinstBudget;

        let margin = 2u64 << 30;
        let legacy_2057_margin = |free: u64| -> u64 {
            if free <= margin {
                (margin / 2).min(free)
            } else {
                margin
            }
        };

        // Construct realistic DSV41-cost catalogues: 62 prefills + state + narrow
        // and wide speculative graphs averaging ~5.0 MiB/graph (235 -> 1,180 MiB,
        // 273 -> 1,370 MiB).
        let build_plan = |total_spec_wide: usize| -> Vec<(CatalogueSeed, usize, u64)> {
            let mut plan = Vec::new();
            for i in 0..9 {
                plan.push((
                    synthetic_seed(&format!("narrow-init{i}"), SeedPriority::State),
                    16,
                    0,
                ));
            }
            for i in 0..13 {
                plan.push((
                    synthetic_seed(&format!("init{i}"), SeedPriority::State),
                    16,
                    0,
                ));
            }
            for i in 0..31 {
                plan.push((
                    synthetic_seed(&format!("narrow-prefill{i}"), SeedPriority::Prefill),
                    2400,
                    9 << 20,
                ));
                plan.push((
                    synthetic_seed(&format!("prefill{i}"), SeedPriority::Prefill),
                    2400,
                    9 << 20,
                ));
            }
            for i in 0..53 {
                plan.push((
                    synthetic_seed(&format!("narrow-spec{i}"), SeedPriority::Speculative),
                    1200,
                    4 << 20,
                ));
            }
            for i in 0..total_spec_wide {
                plan.push((
                    synthetic_seed(&format!("wide-spec{i}"), SeedPriority::Speculative),
                    1200,
                    4 << 20,
                ));
            }
            plan
        };

        let c256 = build_plan(98); // 9+13+62+53+98 = 235 graphs, 1,162 MiB
        let c512 = build_plan(136); // 9+13+62+53+136 = 273 graphs, 1,314 MiB
        assert_eq!(c256.len(), 235);
        assert_eq!(c512.len(), 273);

        for (label, plan) in [("c256-235", &c256), ("c512-273", &c512)] {
            for free_before in [margin - (16 << 20), margin, margin + (2 << 20)] {
                let eff = catalogue_seed_margin(free_before, margin);
                let mut dev = FakeCatalogueDevice::new(free_before);
                let mut state = SeedPassState::new(free_before, eff);
                for (seed, nodes, cost) in plan {
                    dev.next_cost = *cost;
                    assert!(
                        seed_one_with(&mut dev, seed, *nodes, &mut state),
                        "{label} stopped early at free={free_before}"
                    );
                }
                if !state.unverified.is_empty() || state.pending_uploads {
                    assert!(verify_catalogue_margin(&mut dev, &mut state, "tier end").is_some());
                }
                assert_eq!(state.seeded, plan.len(), "{label} at free={free_before}");
                assert_eq!(state.short, 0, "{label} at free={free_before}");
                assert_eq!(state.local, None, "{label} at free={free_before}");
                assert!(dev.free_vram >= CATALOGUE_SEED_FLOOR);

                // Control: the #2057 1 GiB step rule leaves a lazy tail on every
                // one of these boots (and refuses nearly every graph at +2 MiB).
                let old_m = legacy_2057_margin(free_before);
                let mut old_dev = FakeCatalogueDevice::new(free_before);
                let mut old_state = SeedPassState::new(free_before, old_m);
                for (seed, nodes, cost) in plan {
                    old_dev.next_cost = *cost;
                    if !seed_one_with(&mut old_dev, seed, *nodes, &mut old_state) {
                        break;
                    }
                }
                if !old_state.unverified.is_empty() || old_state.pending_uploads {
                    let _ = verify_catalogue_margin(&mut old_dev, &mut old_state, "tier end");
                }
                assert!(
                    old_state.seeded < plan.len(),
                    "legacy #2057 rule should leave {label} partial at free={free_before}"
                );
                if free_before == margin + (2 << 20) {
                    // At +2 MiB above margin, legacy PreinstBudget had zero room.
                    let old_pb = PreinstBudget::new(free_before, old_m);
                    assert!(!old_pb.try_reserve(1));
                    let new_pb = PreinstBudget::new(free_before, eff);
                    assert!(new_pb.try_reserve(1000 << 20));
                }
            }
        }
    }

    /// The clamp's post-condition is `free == PLANE_FREE_MARGIN`; the seed pass
    /// used to charge that margin a second time and refuse every graph, which is
    /// how the wave-2 DP4-EP4 boot published `graphs_lazy=120,
    /// graphs_lazy_reason=memory` and paid the catalogue build in its first turn.
    #[test]
    fn a_pass_starting_at_the_allocator_margin_still_seeds_the_catalogue() {
        let margin = 2u64 << 30;
        let free_before = margin;
        let mut dev = FakeCatalogueDevice::new(free_before);
        let mut state = SeedPassState::new(free_before, catalogue_seed_margin(free_before, margin));

        for (name, priority, nodes, cost) in [
            ("init1", SeedPriority::State, 16, 64 << 10),
            ("init8", SeedPriority::State, 16, 64 << 10),
            ("prefill4096", SeedPriority::Prefill, 3500, 14 << 20),
            (
                "packed-proposal1x8-drafts7",
                SeedPriority::SpecStart,
                1800,
                8 << 20,
            ),
            (
                "packed-speculative1x8-drafts7-tokens2",
                SeedPriority::Speculative,
                1800,
                8 << 20,
            ),
        ] {
            dev.next_cost = cost;
            assert!(seed_one_with(
                &mut dev,
                &synthetic_seed(name, priority),
                nodes,
                &mut state
            ));
        }
        if !state.unverified.is_empty() || state.pending_uploads {
            assert!(verify_catalogue_margin(&mut dev, &mut state, "tier end").is_some());
        }

        assert_eq!(state.seeded, 5);
        assert_eq!(state.short, 0);
        assert_eq!(state.local, None);
        assert_eq!(dev.built.len(), 5);
        assert!(state.ledger.last_probed_free() >= CATALOGUE_SEED_FLOOR);
    }

    /// At `free == margin` (zero headroom), not even a 1-node graph fits:
    /// `has_min_headroom` is false and `seed_one_with` returns `false` on the
    /// first graph with `exhausted = true` so the caller cancels background
    /// template builds immediately instead of scanning the whole catalogue.
    #[test]
    fn the_full_margin_at_the_same_free_memory_refuses_every_graph() {
        let margin = 2u64 << 30;
        let mut dev = FakeCatalogueDevice::new(margin);
        let mut state = SeedPassState::new(margin, margin);
        assert!(!state.has_min_headroom());
        dev.next_cost = 64 << 10;

        assert!(!seed_one_with(
            &mut dev,
            &synthetic_seed("init1", SeedPriority::State),
            16,
            &mut state
        ));
        assert!(state.exhausted);
        assert_eq!(state.seeded, 0);
        assert_eq!(state.short, 1);
        assert_eq!(state.local, Some(SeedRefusal::Memory));
        assert!(dev.built.is_empty());
    }

    /// Partial headroom below a wide prefill graph must NOT trigger exhaustion:
    /// `seed_one_with` returns `true` so a subsequent smaller state graph fits.
    #[test]
    fn partial_headroom_skips_wide_graph_and_still_seeds_smaller_graph() {
        let margin = 512u64 << 20;
        let free_before = margin + (128 << 10);
        let mut dev = FakeCatalogueDevice::new(free_before);
        let mut state = SeedPassState::new(free_before, margin);
        assert!(state.has_min_headroom());

        dev.next_cost = 14 << 20;
        assert!(seed_one_with(
            &mut dev,
            &synthetic_seed("prefill4096", SeedPriority::Prefill),
            4000,
            &mut state
        ));
        assert!(!state.exhausted);
        assert_eq!(state.short, 1);
        assert_eq!(state.seeded, 0);

        dev.next_cost = 64 << 10;
        assert!(seed_one_with(
            &mut dev,
            &synthetic_seed("init1", SeedPriority::State),
            16,
            &mut state
        ));
        assert!(!state.exhausted);
        assert_eq!(state.seeded, 1);
        assert_eq!(state.short, 1);
        assert!(dev.built.contains_key("init1"));
    }

    /// Landing exactly on `seed_margin` mid-pass sets `exhausted` on the next
    /// refusal so workers stop early while `note_exhausted_remaining` preserves
    /// exact `short` count parity (`seeded + short == total`).
    #[test]
    fn mid_pass_exact_floor_hit_exhausts_with_short_count_parity() {
        let margin = 512u64 << 20;
        let total = 40usize;
        let cost = 16u64 << 20;
        let free_before = margin + 5 * cost; // room for exactly 5 graphs
        let mut dev = FakeCatalogueDevice::new(free_before);
        let mut state = SeedPassState::new(free_before, margin);
        let mut visited = 0usize;
        for i in 0..total {
            visited += 1;
            dev.next_cost = cost;
            let seed = synthetic_seed(&format!("spec_{i}"), SeedPriority::Speculative);
            if !seed_one_with(&mut dev, &seed, 1024, &mut state) {
                state.note_exhausted_remaining(total - (i + 1));
                break;
            }
        }
        assert!(state.exhausted);
        assert_eq!(state.seeded, 5);
        assert_eq!(visited, 6, "must stop right after the first floor refusal");
        assert_eq!(state.short, total - 5);
        assert_eq!(state.local, Some(SeedRefusal::Memory));
        assert_eq!(dev.free_vram, margin);
    }

    /// On a clamped dual-mode boot (including `margin + 2 MiB` post-rounding),
    /// the four pre-catalogue boot ladders (`decode`, `restore`, `joiner`,
    /// `speculative`) all pass their `FIRST_GRAPH_FLOOR` pre-check, while a
    /// boot at `CATALOGUE_SEED_FLOOR` refuses cleanly before prefetching.
    #[test]
    fn boot_ladders_fit_on_clamped_and_post_rounding_boots() {
        let base_margin = 2u64 << 30;
        for free_before in [
            base_margin - (16 << 20),
            base_margin,
            base_margin + (2 << 20),
        ] {
            let eff = catalogue_seed_margin(free_before, base_margin);
            for (name, rungs) in [
                ("decode", 6usize),
                ("restore", 1),
                ("joiner", 4),
                ("speculative", 8),
            ] {
                let mut budget = LadderBudget::new(free_before, eff);
                assert!(
                    budget
                        .check_before(0, 1, rungs, || Ok::<_, anyhow::Error>(free_before))
                        .is_ok(),
                    "{name} ({rungs} rungs) should fit at free={free_before} with margin={eff}"
                );
            }
        }
        let at_floor = CATALOGUE_SEED_FLOOR;
        let eff = catalogue_seed_margin(at_floor, base_margin);
        let mut exhausted = LadderBudget::new(at_floor, eff);
        assert!(matches!(
            exhausted.check_before(0, 1, 1, || Ok::<_, anyhow::Error>(at_floor)),
            Err(LadderProbeErr::Refusal(_))
        ));
    }

    /// Dual-mode `catalogue_seed_plan` puts the embedded `narrow-*` speculative
    /// catalog ahead of the wide catalog while preserving the exact same key set.
    #[test]
    fn dual_mode_seed_plan_ranks_narrow_speculative_graphs_before_wide() {
        const RAW: &[u8] = include_bytes!("../../../../../fixtures/gb202-manifest.bin");
        let meta = ember_core::Metadata::parse(RAW, u64::MAX).expect("gb202 manifest");
        let mut model = meta.model_contract().expect("gb202 model contract");
        let wide_cat = match crate::mtp_serve::SpeculativeCatalog::classify(&model) {
            crate::mtp_serve::PackageEligibility::Eligible(cat) => cat,
            other => panic!("expected wide gb202 catalog to be Eligible, got {other:?}"),
        };
        let mut narrow_graphs = Vec::new();
        for g in model
            .graphs
            .iter()
            .filter(|g| g.kind == crate::contract_stage::kind::SPECULATIVE)
            .take(4)
        {
            let mut ng = g.clone();
            ng.name = format!("{}{}", ember_core::NARROW_GRAPH_PREFIX, g.name);
            narrow_graphs.push(ng);
        }
        let mut narrow_model = model.clone();
        narrow_model.graphs = narrow_graphs.clone();
        let narrow_cat = match crate::mtp_serve::SpeculativeCatalog::classify_narrow(&narrow_model)
        {
            crate::mtp_serve::PackageEligibility::Eligible(cat) => cat,
            other => panic!("expected synthetic narrow catalog to be Eligible, got {other:?}"),
        };
        model.graphs.extend(narrow_graphs);

        let mut serving = crate::serve::tests::replay_serving(false, &[], false);
        serving.contracts.model = model;
        serving.mtp = true;
        serving.mtp_catalog = Some(wide_cat);
        serving.narrow_mtp_catalog = Some(narrow_cat);

        let plan = serving.catalogue_seed_plan();
        let spec_band: Vec<&str> = plan
            .iter()
            .filter(|s| s.priority == SeedPriority::Speculative)
            .map(|s| s.name.as_str())
            .collect();
        let last_narrow = spec_band
            .iter()
            .rposition(|name| ember_core::is_narrow_graph_name(name))
            .expect("narrow speculative graphs present in plan");
        let first_wide = spec_band
            .iter()
            .position(|name| !ember_core::is_narrow_graph_name(name))
            .expect("wide speculative graphs present in plan");
        assert!(
            last_narrow < first_wide,
            "all narrow speculative graphs must precede wide ones (last_narrow={last_narrow}, first_wide={first_wide})"
        );
    }

    /// Pre-cache boots pass `allow_clamped_floor = false` with `margin =
    /// pre_cache_seed_margin(...)` (state pool + post-graph headroom + min KV).
    /// Even if free memory sits near that margin (well above the 512 MiB
    /// `CATALOGUE_SEED_FLOOR`), `effective_boot_seed_margin` must keep `margin`
    /// verbatim and graph seeding must stop strictly at `margin` rather than
    /// dipping to the post-cache floor and crowding out the state pool or KV
    /// cache.
    #[test]
    fn pre_cache_catalogue_seed_respects_reserved_state_and_kv_margin() {
        let reserved_state_and_headroom = (2 << 30) + (64 << 20);
        let free_before = reserved_state_and_headroom + (20 << 20);
        assert_eq!(
            effective_boot_seed_margin(free_before, reserved_state_and_headroom, false),
            reserved_state_and_headroom
        );
        assert!(
            effective_boot_seed_margin(free_before, reserved_state_and_headroom, true)
                < reserved_state_and_headroom,
            "post-cache floor clamping dips below margin when allow_clamped_floor is true"
        );
        let mut dev = FakeCatalogueDevice::new(free_before);
        let mut state = SeedPassState::new(free_before, reserved_state_and_headroom);

        dev.next_cost = 12 << 20;
        assert!(seed_one_with(
            &mut dev,
            &synthetic_seed("init1", SeedPriority::State),
            16,
            &mut state
        ));
        // Second 12 MiB graph would drop free memory 4 MiB below the reserved
        // pre-cache margin (even though ~2.06 GiB > 512 MiB CATALOGUE_SEED_FLOOR),
        // so it must be rolled back and refused.
        dev.next_cost = 12 << 20;
        assert!(seed_one_with(
            &mut dev,
            &synthetic_seed("prefill4096", SeedPriority::Prefill),
            3500,
            &mut state
        ));
        assert_eq!(state.seeded, 1);
        assert_eq!(state.short, 1);
        assert_eq!(state.local, Some(SeedRefusal::Memory));
        assert!(dev.free_vram >= reserved_state_and_headroom);
    }

    #[test]
    fn catalogue_seed_plan_defers_served_packed_terminal_prefill_and_gates_narrow_on_dual_mode() {
        use crate::contract_stage::kind;
        use crate::serve::tests::{replay_serving, transfer_graph};
        let mut serving = replay_serving(false, &[], false);
        serving.contracts.model.graphs = vec![
            transfer_graph("prefill4096", kind::PREFILL),
            transfer_graph("terminal_prefill512", kind::TERMINAL_PREFILL),
            transfer_graph(
                "packed-terminal-prefill-b4-w128-p512",
                kind::TERMINAL_PREFILL,
            ),
            transfer_graph("packed-prefill-b2-w2048-p4096", kind::PREFILL),
            transfer_graph(
                "narrow-packed-terminal-prefill-b4-w128-p512",
                kind::TERMINAL_PREFILL,
            ),
            transfer_graph("narrow-packed-prefill-b2-w2048-p4096", kind::PREFILL),
        ];
        let plan = serving.catalogue_seed_plan();
        assert!(plan.iter().any(|s| s.name == "prefill4096"));
        assert!(plan.iter().any(|s| s.name == "terminal_prefill512"));
        for wide_name in [
            "packed-terminal-prefill-b4-w128-p512",
            "packed-prefill-b2-w2048-p4096",
        ] {
            let wide_packed = plan
                .iter()
                .find(|s| s.name == wide_name)
                .unwrap_or_else(|| panic!("served {wide_name} must enter catalogue_seed_plan"));
            assert!(
                wide_packed.deferred,
                "compact {wide_name} must be deferred so it does not delay pre-/health boot"
            );
        }
        for narrow_name in [
            "narrow-packed-terminal-prefill-b4-w128-p512",
            "narrow-packed-prefill-b2-w2048-p4096",
        ] {
            assert!(
                plan.iter().all(|s| s.name != narrow_name),
                "{narrow_name} must stay excluded when dual-mode is disabled"
            );
        }
    }

    #[test]
    fn unmapped_graph_quarantine_prunes_redundant_split_verifiers_and_fails_closed_on_required() {
        use crate::contract_stage::kind;
        use crate::serve::tests::{replay_serving, transfer_graph};
        use ember_core::ContractInput;

        const RAW: &[u8] = include_bytes!("../../../../../fixtures/gb202-manifest.bin");
        let meta = ember_core::Metadata::parse(RAW, u64::MAX).expect("gb202 manifest");
        let mut model = meta.model_contract().expect("gb202 model contract");
        let mut template = model
            .graphs
            .iter()
            .find(|g| g.kind == kind::SPECULATIVE && !g.inputs.is_empty())
            .expect("gb202 manifest must include a speculative graph")
            .clone();
        template
            .inputs
            .retain(|input| matches!(input.source, 15 | 2 | 3 | 4 | 6 | 29));
        template.inputs.push(ContractInput {
            name: "page_tables".to_string(),
            source: 14,
            indexing: 3,
            value_offset: 0,
            padding: 0,
            tensor: None,
        });
        template.inputs.push(ContractInput {
            name: ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER.to_string(),
            source: ember_core::contract::SPECULATIVE_PREFIX_LIMIT,
            indexing: 2,
            value_offset: 0,
            padding: 0,
            tensor: None,
        });
        template.state_rows_per_request = 16;

        let spec_names = [
            "speculative1x1",
            "packed-proposal1x6-drafts5",
            "packed-verify1x16-drafts5-tokens6",
            "packed-proposal64x6-drafts5",
            "packed-verify64x16-drafts5-tokens384",
            "packed-proposal128x6-drafts5",
            "packed-verify128x16-drafts5-tokens512",
            "packed-verify128x16-drafts5-tokens768",
            "packed-verify128x16-drafts5-tokens1536",
            "packed-proposal256x6-drafts5",
            "packed-verify256x16-drafts5-tokens768",
            "packed-verify256x16-drafts5-tokens1024",
            "packed-verify256x16-drafts5-tokens1536",
        ];
        model.graphs = vec![transfer_graph("prefill4096", kind::PREFILL)];
        for name in spec_names {
            let mut g = template.clone();
            g.name = name.to_string();
            model.graphs.push(g);
        }
        let catalog = match crate::mtp_serve::SpeculativeCatalog::classify(&model) {
            crate::mtp_serve::PackageEligibility::Eligible(cat) => cat,
            other => panic!("expected synthetic SA-16 split catalog to be Eligible, got {other:?}"),
        };
        assert_eq!(catalog.split_verifiers().len(), 8);
        assert_eq!(catalog.sa_extension_depth(), 10);

        let mut serving = replay_serving(false, &[], false);
        serving.contracts.model = model;
        serving.mtp = true;
        serving.mtp_split_enabled = true;
        serving.mtp_catalog = Some(catalog);

        // 1. Quarantining redundant tokens1536 verifiers prunes ONLY those two
        //    graphs, keeps tokens768/tokens1024, preserves SA depth, removes
        //    them from catalogue_seed_plan, and leaves state.local == None.
        let mut state = SeedPassState::new(4 << 30, 512 << 20);
        state.note_unmapped_quarantine("packed-verify128x16-drafts5-tokens1536", 86);
        state.note_unmapped_quarantine("packed-verify256x16-drafts5-tokens1536", 86);
        assert!(serving.apply_unmapped_graph_quarantine(&mut state));
        assert_eq!(state.local, None);

        let cat = serving.mtp_catalog.as_ref().expect("catalog remains live");
        assert_eq!(cat.split_verifiers().len(), 6);
        assert_eq!(cat.sa_extension_depth(), 10);
        assert!(cat
            .graph_ref_by_name("packed-verify128x16-drafts5-tokens1536")
            .is_none());
        assert!(cat
            .graph_ref_by_name("packed-verify256x16-drafts5-tokens1536")
            .is_none());
        assert!(cat
            .graph_ref_by_name("packed-verify128x16-drafts5-tokens768")
            .is_some());
        assert!(cat
            .graph_ref_by_name("packed-verify256x16-drafts5-tokens1024")
            .is_some());
        assert!(cat
            .dp_ep_verifier_rows()
            .iter()
            .all(|v| !v.name.ends_with("tokens1536")));
        let prop256 = cat
            .split_proposal_for(256, 16, 5)
            .expect("proposal256 remains paired");
        let v256: Vec<&str> = cat
            .split_verifiers_for(prop256, 0, 0)
            .into_iter()
            .map(|v| v.name.as_str())
            .collect();
        assert_eq!(
            v256,
            vec![
                "packed-verify256x16-drafts5-tokens768",
                "packed-verify256x16-drafts5-tokens1024",
            ]
        );
        let (slice256, _) = cat
            .split_verifiers_slice_for(prop256, 0, 0)
            .expect("indexed slice rebuilt");
        assert_eq!(slice256.len(), 2);
        let pruned_plan = serving.catalogue_seed_plan();
        assert!(pruned_plan.iter().all(|s| !s.name.ends_with("tokens1536")));

        // 2. Quarantining the SOLE verifier for a proposal rung or a required
        //    non-split graph must NOT drop it and must fail closed via Build.
        let mut sole_state = SeedPassState::new(4 << 30, 512 << 20);
        sole_state.note_unmapped_quarantine("packed-verify64x16-drafts5-tokens384", 4);
        sole_state.note_unmapped_quarantine("prefill4096", 2);
        assert!(!serving.apply_unmapped_graph_quarantine(&mut sole_state));
        assert_eq!(sole_state.local, Some(SeedRefusal::Build));
        assert!(serving
            .mtp_catalog
            .as_ref()
            .unwrap()
            .graph_ref_by_name("packed-verify64x16-drafts5-tokens384")
            .is_some());
    }
}
