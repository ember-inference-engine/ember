//! The boot catalogue seed: the plan, both tiers and the per-graph build;
//! moved out of `ladder.rs` unchanged.
use super::*;

struct SeedPassState {
    ledger: SeedLedger,
    margin: u64,
    seeded: usize,
    short: usize,
    local: Option<SeedRefusal>,
    measured: [bool; 7],
    uploaded: usize,
    upload_us: u64,
}

impl SeedPassState {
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
        // `/health` budget. [`first_turn_inits`] and [`smallest_twin_name`] are
        // the same choices the request ladders make.
        //
        // A speculative graph is only launched on an `--mtp` boot. The tier-two
        // pass still seeds every one the catalog holds, at the exact keys a
        // wave or a lone probe reads.
        //
        // An image request stages its prefill with the lane kernel off
        // (`run_contract` passes `images.is_empty()` to the selector), so a
        // prefill rung has a second reachable key on a package that declares a
        // vision tower. A package without one refuses the image before any
        // launch, so the second shape is not seeded there.
        let graphs = &self.contracts.model.graphs;
        let inits = first_turn_inits(graphs);
        let snapshot = smallest_twin_name(graphs, kind::SNAPSHOT);
        let restore = smallest_twin_name(graphs, kind::RESTORE);
        let serves_images = graphs.iter().any(|graph| graph.kind == kind::VISION);
        // The speculative catalog is `(batch, width)`-sorted; keep that order
        // inside each speculative band (the one-lane family first) so a
        // narrow wave's rungs cannot sit behind a wider capture's by name.
        let catalog_rank: std::collections::BTreeMap<String, u32> = self
            .mtp_catalog
            .as_ref()
            .map(|catalog| {
                catalog
                    .all_graphs()
                    .enumerate()
                    .map(|(index, named)| (named.name.clone(), index as u32))
                    .collect()
            })
            .unwrap_or_default();
        let spec_start: std::collections::BTreeSet<String> = if self.mtp_catalog.is_some() {
            self.speculative_ladder().into_iter().collect()
        } else {
            Default::default()
        };
        for graph in graphs {
            match graph.kind {
                // The decode widths are seeded by `preinstantiate_decode_ladder`
                // under the position-bucket keys a decode launch reads; a bare
                // `decodeN` key is never looked up.
                kind::DECODE => continue,
                kind::SPECULATIVE => {
                    let Some(catalog) = self.mtp_catalog.as_ref() else {
                        continue;
                    };
                    if !catalog.all_graphs().any(|named| named.name == graph.name) {
                        continue;
                    }
                    let priority =
                        seed_priority(&graph.name, graph.kind, spec_start.contains(&graph.name));
                    add(self.catalogue_seed(&graph.name, false, true, priority));
                }
                _ if crate::prefill_policy::prefill_rung_tail(&graph.name).is_some() => {
                    // A terminal export's encoder-only twins are launched by
                    // the text deferral (`contract_stage::defer_to_terminal`)
                    // but never by an image or audio ladder.
                    let complete = crate::contract_stage::is_ladder_prefill(graphs, graph);
                    let lane = lane_prefill_selected(self.lane_attn_available, true, &graph.name);
                    // The 4k rung, not every prefill rung: the rest are what
                    // moved the pre-`/health` seed past the boot budget.
                    let deferred = name_width(&graph.name) != Some(4096);
                    add(self.catalogue_seed(&graph.name, lane, deferred, SeedPriority::Prefill));
                    if serves_images && complete {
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
                    let priority = seed_priority(&graph.name, graph.kind, false);
                    add(self.catalogue_seed(&graph.name, false, !first_turn, priority));
                }
            }
        }
        for seed in &mut seeds {
            seed.catalog_rank = catalog_rank.get(&seed.name).copied();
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
        self.seed_catalogue(false);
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
        self.seed_catalogue(true);
    }

    pub(super) fn seed_catalogue(&mut self, deferred: bool) {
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
        let margin = crate::session::PLANE_FREE_MARGIN;
        let mut state = SeedPassState {
            ledger: SeedLedger::new(free_before, margin),
            margin,
            seeded: 0,
            short: 0,
            local: None,
            measured: [false; 7],
            uploaded: 0,
            upload_us: 0,
        };
        let started = std::time::Instant::now();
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
                if let Some(p2) = self.s.pkg.payload2_shared() {
                    self.seed_catalogue_payload2_pipelined(
                        &meta, &p2, &pending, &windows, &mut state,
                    );
                } else {
                    self.seed_catalogue_batched(&meta, &pending, &windows, &mut state);
                }
            }
        }
        if state.uploaded > 0 {
            serve_out!(
                "[    OK    ] Graph upload.  {} prefill graph(s) uploaded to the device in \
                 {:.2}s ({} this boot); the first prefill launch is a device hit",
                state.uploaded,
                state.upload_us as f64 / 1_000_000.0,
                self.graph_uploads,
            );
        }
        if state.short > 0 {
            serve_err!(
                "[  warn  ] Graph seed.  {} graph(s) did not fit above the {:.1} GiB allocator \
                 margin; keeping them lazy",
                state.short,
                margin as f64 / (1024.0 * 1024.0 * 1024.0),
            );
        }
        let free_after = self.s.cuda.mem_info().map_or(free_before, |(free, _)| free);
        self.finish_catalogue_tier(
            &plan,
            deferred,
            state.seeded,
            Some(free_before),
            Some(free_after),
            state.local,
            started,
        );
    }

    /// Pipelined Payload-2 catalogue seeder: overlaps parallel CPU resource
    /// decompression, protobuf parsing, and rank lowering of window `k + 1`
    /// with GPU `cuGraphInstantiate` / `cuGraphUpload` of window `k`.
    fn seed_catalogue_payload2_pipelined(
        &mut self,
        meta: &ember_core::Metadata<'_>,
        p2: &std::sync::Arc<ember_core::Payload2>,
        pending: &[CatalogueSeed],
        windows: &[crate::session::graph_batch::SeedWindow],
        state: &mut SeedPassState,
    ) {
        use crate::session::graph_batch::{
            emit_rank_audit, prefetch_payload2_window, prefetch_worker_budget, PrefetchedGraph,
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

        let workers = prefetch_worker_budget();
        let cancel = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let spawn_next = |win_idx: usize| -> Option<
                std::thread::ScopedJoinHandle<'_, Vec<PrefetchedGraph>>,
            > {
                let win = windows.get(win_idx)?;
                if cancel.load(Ordering::Acquire) || crate::serve::shutdown::requested() {
                    return None;
                }
                let names = &win.unique_names;
                let p2_ref = p2.as_ref();
                let cancel_ref = &cancel;
                let plan_ref = lower_plan.as_ref();
                std::thread::Builder::new()
                    .name("ember-graph-prefetch".into())
                    .spawn_scoped(scope, move || {
                        prefetch_payload2_window(
                            p2_ref, rank_u32, plan_ref, names, cancel_ref, workers,
                        )
                    })
                    .ok()
            };
            let mut in_flight = spawn_next(0);
            for (win_idx, win) in windows.iter().enumerate() {
                if crate::serve::shutdown::requested() {
                    cancel.store(true, Ordering::Release);
                    break;
                }
                let current = match in_flight.take() {
                    Some(handle) => handle.join().unwrap_or_else(|_| {
                        (0..win.unique_names.len())
                            .map(|_| {
                                PrefetchedGraph::Err(anyhow::anyhow!(
                                    "graph prefetch worker panicked"
                                ))
                            })
                            .collect()
                    }),
                    None => prefetch_payload2_window(
                        p2.as_ref(),
                        rank_u32,
                        lower_plan.as_ref(),
                        &win.unique_names,
                        &cancel,
                        workers,
                    ),
                };
                if current.len() != win.unique_names.len() {
                    cancel.store(true, Ordering::Release);
                    break;
                }
                // Kick off window `win_idx + 1` in the background while the
                // CUDA thread instantiates and uploads window `win_idx`.
                in_flight = spawn_next(win_idx + 1);

                type FallbackEntry = std::result::Result<
                    (
                        std::sync::Arc<ember_core::Graph>,
                        Option<ember_core::rank::OwnArgumentAudit>,
                    ),
                    String,
                >;
                let mut fallback_cache: Vec<Option<FallbackEntry>> =
                    (0..win.unique_names.len()).map(|_| None).collect();
                let mut stop = false;
                for (local_idx, seed) in pending[win.start..win.end].iter().enumerate() {
                    if crate::serve::shutdown::requested() {
                        cancel.store(true, Ordering::Release);
                        stop = true;
                        break;
                    }
                    let u = win.seed_to_unique[local_idx];
                    match &current[u] {
                        PrefetchedGraph::Ready(loaded) => {
                            emit_rank_audit(&mut own_audits, &seed.name, loaded.audit.as_ref());
                            if !self.seed_one_catalogue_graph(seed, &loaded.graph, state) {
                                cancel.store(true, Ordering::Release);
                                stop = true;
                                break;
                            }
                        }
                        PrefetchedGraph::NeedsFallback => {
                            let entry = fallback_cache[u].get_or_insert_with(|| {
                                match (rank_u32, lower_plan.as_ref()) {
                                    (Some(r), Some(plan)) => self
                                        .s
                                        .pkg
                                        .graph_for_rank(
                                            meta,
                                            &pk,
                                            self.namespace,
                                            r as usize,
                                            &seed.name,
                                        )
                                        .map_err(|e| e.to_string())
                                        .and_then(|rg| plan.lower(&rg).map_err(|e| e.to_string()))
                                        .map(|lg| {
                                            (std::sync::Arc::new(lg.graph), Some(lg.own_audit))
                                        }),
                                    _ => self
                                        .s
                                        .pkg
                                        .graph(meta, &pk, self.namespace, &seed.name)
                                        .map(|g| (std::sync::Arc::new(g), None))
                                        .map_err(|e| e.to_string()),
                                }
                            });
                            match entry {
                                Ok((graph, audit)) => {
                                    emit_rank_audit(&mut own_audits, &seed.name, audit.as_ref());
                                    if !self.seed_one_catalogue_graph(seed, graph, state) {
                                        cancel.store(true, Ordering::Release);
                                        stop = true;
                                        break;
                                    }
                                }
                                Err(msg) => state.note_load_err(&seed.name, msg),
                            }
                        }
                        PrefetchedGraph::Err(error) => {
                            state.note_load_err(&seed.name, &format!("{error:#}"));
                        }
                    }
                }
                if stop {
                    break;
                }
            }
            cancel.store(true, Ordering::Release);
            if let Some(handle) = in_flight.take() {
                let _ = handle.join();
            }
        });
        drop(lower_plan);
        if let Some(mut ctx) = rank_ctx {
            ctx.own_audits = own_audits;
            self.s.rank_ctx = Some(ctx);
        }
    }

    /// Windowed parallel catalogue seeder for format-4/6 packages,
    /// reusing one parsed [`Metadata`] across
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
            let loaded = crate::session::graph_batch::load_graphs_for_launch_batch_with_meta(
                &mut self.s,
                meta,
                &unique_refs,
                self.namespace,
            );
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
                        if !self.seed_one_catalogue_graph(seed, &loaded_graph.graph, state) {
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
        let estimate = catalogue_graph_bytes(nodes);
        if !state.ledger.fits(estimate) {
            // A later, smaller graph may still fit: never refuse the whole
            // run because one rung is too wide.
            state.short += 1;
            state.local = Some(
                state
                    .local
                    .unwrap_or(SeedRefusal::Deferred)
                    .worse(SeedRefusal::Memory),
            );
            return true;
        }
        let free_at_entry = state.ledger.free;
        let exec = match self.build_catalogue_seed(seed, graph) {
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
        // `cuGraphLaunch`, not by instantiation. On the piped 164k package
        // that upload is the first request's first prefill window; pay it
        // here, in the seed pass before the first dispatch job: the 4k rung
        // before `/health`, every other prefill rung in the tier-two pass
        // after it. The upload runs before the free-memory probe so the
        // ledger sees the executable's device bytes; a refusal falls back
        // to the old lazy upload instead of failing the boot.
        let mut uploaded_now = false;
        let mut upload_this_us = 0u64;
        if uploads_at_boot(seed.priority) {
            let upload_started = std::time::Instant::now();
            match self.s.cuda.graph_upload(exec, self.stream) {
                Ok(()) => uploaded_now = true,
                Err(error) => serve_err!(
                    "[  warn  ] Graph upload.  {} could not be uploaded ({error:#}); its \
                     first launch pays the lazy upload",
                    seed.name
                ),
            }
            upload_this_us =
                u64::try_from(upload_started.elapsed().as_micros()).unwrap_or(u64::MAX);
        }
        self.built.insert(seed.key.clone(), exec);
        state.seeded += 1;
        let free_after = match self.s.cuda.mem_info() {
            Ok((free, _total)) => free,
            Err(error) => {
                serve_err!(
                    "[  warn  ] Graph seed.  free-memory probe failed after {} ({error}); \
                     keeping the rest lazy",
                    seed.name
                );
                state.local = Some(
                    state
                        .local
                        .unwrap_or(SeedRefusal::Deferred)
                        .worse(SeedRefusal::Probe),
                );
                // The graph stays built; count its upload before stopping.
                if uploaded_now {
                    self.graph_uploads += 1;
                    state.uploaded += 1;
                    state.upload_us = state.upload_us.saturating_add(upload_this_us);
                }
                return false;
            }
        };
        if let Err(refusal) =
            crate::decode_ladder::fits_after(free_after, state.margin, state.seeded)
        {
            serve_err!(
                "[  warn  ] Graph seed.  {}; rolling back {}",
                refusal.reason(state.margin),
                seed.name
            );
            self.built.remove(&seed.key);
            if let Err(error) = self.s.cuda.graph_exec_destroy(exec) {
                serve_err!("[  warn  ] Graph seed.  graph_exec_destroy failed: {error}");
            }
            state.seeded -= 1;
            state.short += 1;
            state.local = Some(
                state
                    .local
                    .unwrap_or(SeedRefusal::Deferred)
                    .worse(SeedRefusal::Memory),
            );
            return false;
        }
        // The graph is resident, so count its upload now. A graph rolled
        // back above is destroyed, and its first launch builds and uploads
        // inside the request.
        if uploaded_now {
            self.graph_uploads += 1;
            state.uploaded += 1;
            state.upload_us = state.upload_us.saturating_add(upload_this_us);
        }
        // One measured anchor per family is the receipt the GPU ticket
        // reads back; the loop does not print 130 resident deltas.
        if !state.measured[seed.priority as usize] {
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
        state.ledger.rebase(free_after);
        true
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
