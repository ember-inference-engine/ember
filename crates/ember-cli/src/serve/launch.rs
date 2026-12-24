//! Graph launch, decode step/ready/replay, the dense wave/fanout and fence; moved out of `serve.rs` unchanged (wave 0).
use super::*;
impl Serving {
    /// Enqueue one graph with the current wave fingerprint and launch identity.
    ///
    /// Single-path requests carry no wave fingerprint and keep the gate's
    /// unshaped default; a batched wave carries its admitted shape on every
    /// launch from prefill through decode. `graph` is the package's graph name,
    /// so a barrier that pairs unlike launches names both.
    pub(crate) fn launch(&self, exec: u64, graph: &str) -> Result<()> {
        // A heterogeneous wave can use one gate label for different local
        // executables. Report the package name, not that label, and leave the
        // typed error intact for wave recovery. CUDA may report an older fault.
        self.launch_inner(exec, graph).inspect_err(|error| {
            crate::serve_log::err(format_args!(
                "[  warn  ] graph launch path: rank={} graph={graph}: {error:#}",
                self.rank
            ));
        })
    }

    fn launch_inner(&self, exec: u64, graph: &str) -> Result<()> {
        // Consume any armed `(begin, end)` timeline event handles one-shot on
        // entry so a forgotten clear (or an early refusal/error exit) can never
        // leave destroyed `CUevent` handles behind for a later un-armed launch.
        let timeline_launch = self.timeline_launch.take();
        // The gate's identity includes the generation, so an untagged launch is
        // the same un-pairable entry a vote would be. Refuse it before the gate;
        // the dispatch seam answers the cohort typed, so this only fires if a
        // future path reaches the world's launch stream untagged.
        if let Some(refusal) =
            untagged_cohort_refusal(self.rank_world().as_deref(), self.generation)
        {
            return Err(refusal.into());
        }
        // Under DP-Attention + EP-MoE, maintenance and resume graphs (`init*`,
        // `restore*`, `snapshot*`, `resume*`) carry `runtime=None` and bind no
        // peer memory or EP collective. Launch them ungated on the owner rank
        // so idle sibling ranks are never forced into the world `LaunchGate`
        // (and fail closed inside `ember_cuda` if an exec ever bound peer VA).
        if self.is_dp_ep_world() && !self.is_dp_ep_collective_graph(graph) {
            return self.launch_dp_ep_rank_local(exec, graph, timeline_launch);
        }
        let fingerprint = self
            .launch_fingerprint
            .unwrap_or_else(BatchFingerprint::unshaped);
        let gate_label = self.launch_gate_graph.as_deref().unwrap_or(graph);
        let graph = self.gate_graph(gate_label);
        // SIM4: a CPU replay has no device launch, so the real launch gate is
        // the only execution. The hook records the ordered graph list and the
        // gate fails typed on any rank whose list diverges.
        #[cfg(test)]
        if self.s.session.is_none() {
            if let Some(result) = crate::serve::sim4::gate_launch(self, fingerprint, graph) {
                if result.is_ok() {
                    self.acct_gate();
                }
                return result;
            }
            anyhow::bail!("a gated launch reached a CPU replay without a SIM4 hook");
        }
        // The event pair is armed on every CUDA launch for the always-on
        // device/wall account; `timeline_launch` carries it, so this branch is
        // taken on the shipped path too. A sampled dense step
        // (`EMBER_STEP_TIMELINE`) or profiled prefill rung
        // (`EMBER_PROFILE_PREFILL`) adds its own diagnostic record and reads
        // the same pair. The driver records `begin` after the gate releases
        // (so the rank wait is not inside the graph window) and `end` after
        // the launch; the gate wait comes back as a host duration.
        let launched = if let Some((begin, end)) = timeline_launch {
            self.s
                .cuda
                .graph_launch_shaped_observed(
                    exec,
                    self.stream,
                    graph,
                    fingerprint,
                    Some(begin),
                    Some(end),
                )
                .map(|(gate_ns, events_ok)| {
                    self.timeline_gate_ns.set(gate_ns);
                    self.timeline_events_ok.set(events_ok);
                })
        } else {
            self.s
                .cuda
                .graph_launch_shaped(exec, self.stream, graph, fingerprint)
        };
        if launched.is_ok() {
            self.acct_gate();
        }
        launched
    }

    /// Launch one non-collective DP-EP maintenance/resume graph strictly on
    /// this rank without entering the world [`LaunchGate`].
    fn launch_dp_ep_rank_local(
        &self,
        exec: u64,
        graph: &str,
        timeline_launch: Option<(u64, u64)>,
    ) -> Result<()> {
        #[cfg(test)]
        if self.s.session.is_none() {
            if let Some(world) = self.rank_world_ref() {
                world.note_dp_ep_rank_local_launch(graph);
            }
            return Ok(());
        }
        let launched = if let Some((begin, end)) = timeline_launch {
            self.s
                .cuda
                .graph_launch_local_observed(exec, self.stream, Some(begin), Some(end))
                .map(|(gate_ns, events_ok)| {
                    self.timeline_gate_ns.set(gate_ns);
                    self.timeline_events_ok.set(events_ok);
                })
        } else {
            self.s.cuda.graph_launch_local(exec, self.stream)
        };
        if launched.is_ok() {
            if let Some(world) = self.rank_world_ref() {
                world.note_dp_ep_rank_local_launch(graph);
            }
        }
        launched
    }

    /// Test-only: raise one real SIGINT when the scripted ladder reaches
    /// [`Self::scripted_sigint_at_step`], then wait until the production
    /// handler records it.
    ///
    /// A wave publishes its first client byte before its first decode step, so
    /// a reader thread that raises on that byte races the whole wave: the
    /// monitor thread may not set the flag before the last step (measured: a
    /// 64-step scripted wave completes in ~15 ms, and the same child stops or
    /// completes depending on scheduling). Raising inside the step the test
    /// names, and waiting for `shutdown::requested()`, makes the stop arrive at
    /// a known boundary.
    #[cfg(test)]
    pub(crate) fn raise_scripted_sigint(&mut self, step: u32) {
        if self.scripted_sigint_at_step != Some(step) || !shutdown::installed() {
            return;
        }
        self.scripted_sigint_at_step = None;
        // SAFETY: `raise(3)` sends SIGINT to this process and touches no
        // memory; the child installed the production handler, and the
        // `installed()` check keeps a test that did not from taking the default
        // disposition (which would kill the test process).
        unsafe {
            libc::raise(libc::SIGINT);
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while !shutdown::requested() {
            assert!(
                std::time::Instant::now() < deadline,
                "the SIGINT handler did not record the stop"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// Run one decode step for every live lane and return the lanes that finished.
    ///
    /// Physical request slots are stable across the whole wave. A lane's position
    /// in this vector is not its slot: completed lanes leave holes, and a
    /// replacement may take one, so both the request-row readback and the staged
    /// page/state row use `Live::slot`.
    pub(crate) fn decode_step(
        &mut self,
        live: &mut Vec<Live>,
        trace_step: i64,
    ) -> Result<Vec<Live>> {
        // A CPU replay with the boundary-loop opt-in has no device to stage or
        // launch a decode step. The scripted ladder publishes one token per
        // boundary and ends a lane at its budget, so a test can drive the real
        // boundary loop — admission, the step plan, retirement and the
        // deferred drain — without a package. Production never sets it.
        #[cfg(test)]
        if self.scripted_decode {
            // The scripted step emits the device seam's width metric and trace.
            // Only an opted-in replay uses its synthetic duration for calibration.
            let lanes = live.len();
            let mut done = Vec::new();
            let mut keep = Vec::with_capacity(live.len());
            for mut lane in std::mem::take(live) {
                lane.per_request
                    .note_width(u16::try_from(lanes).unwrap_or(u16::MAX));
                lane.steps = lane.steps.saturating_add(1);
                #[cfg(test)]
                self.raise_scripted_sigint(lane.steps);
                if lane.steps >= lane.budget.max(1) {
                    lane.done = true;
                    done.push(lane);
                } else {
                    keep.push(lane);
                }
            }
            *live = keep;
            if lanes > 0 {
                self.observe_dense_step(lanes, trace_step, self.scripted_dense_us, None);
            }
            return Ok(done);
        }
        // A lane that reached this step holding the sampler's fail-closed `-1`
        // has no next input. Settle it before the step votes, stages or
        // prefetches: staging `-1` as a token is what aborted the world
        // (`decode_batch`) and closed every sibling. A grammar lane completes
        // with `stop`; a plain lane is failed with `sampling_no_publication`.
        // A prefetched step that still names a settled lane is drained next
        // (the drain waits on its event); that lane is not in the reduced set,
        // so its row is never read or committed, and the eventual
        // `finish_lane` runs only after the launch is complete.
        //
        // SIM4: a configured replay can make one rank's sampled-token read
        // reach the fail-closed sentinel while its peers read the token. The
        // settle, its vote and every later step are the production code.
        #[cfg(test)]
        crate::serve::sim4::maybe_settle_lane(live);
        let mut settled = self.settle_unpublished_decode_lanes(live);
        // A pooled lane that consumed its reserved page grows here, before the
        // cohort votes: a lane the pool cannot fund ends at length exactly like
        // an unpublished one, and its removal changes the voted launch shape.
        let span = self.acct(RoundSpan::Pages);
        settled.extend(self.grow_decode_pages(live));
        self.acct(RoundSpan::Vote);
        // The split changes the cohort and therefore the launch shape. Vote it
        // before the drain can prefetch a successor: the prefetch launches
        // under `launch_fingerprint`, and leaving the old N-lane value there
        // launches N-1 rows under an N-lane fingerprint the gate cannot
        // compare. A peer that did not settle the same lane votes its old shape
        // and the mismatch fails closed before either rank launches the
        // reduced cohort. Voting even when this rank has no prefetch keeps a
        // rank that settled its whole cohort from leaving quietly while a peer
        // still holds lanes.
        if !settled.is_empty() {
            if let Err(error) = self.vote_settled_cohort(live) {
                // The settled lanes keep their typed failure; put them back so
                // the wave abort answers them and returns their leases.
                live.append(&mut settled);
                return Err(error);
            }
        }
        self.acct(span);
        let outcome = if let Some(inflight) = &self.dense_inflight {
            self.drain_prefetched_step(live, trace_step, inflight.slots.len())
        } else if live.is_empty() {
            Ok(Vec::new())
        } else {
            self.decode_step_ready(live, trace_step)
        };
        match outcome {
            Ok(done) => {
                settled.extend(done);
                Ok(settled)
            }
            Err(error) => {
                // The wave is abandoned with every lane still in `live`; put
                // the settled lanes back so `decode_or_abandon` answers and
                // releases them too. They kept their typed failure, so the
                // wave error cannot overwrite the specific cause.
                live.append(&mut settled);
                Err(error)
            }
        }
    }

    /// Time a successor's drain only for the step trace or the leader's opt-in
    /// calibration. Its width belongs to the launch, not the surviving lanes.
    fn drain_prefetched_step(
        &mut self,
        live: &mut Vec<Live>,
        trace_step: i64,
        lanes: usize,
    ) -> Result<Vec<Live>> {
        self.acct_taint();
        let timed = lanes > 0
            && ((self.mtp_calibration.is_some() && self.is_leader())
                || crate::serve_log::trace_batch_enabled());
        let began = timed.then(std::time::Instant::now);
        let done = self.drain_dense_inflight(live, trace_step, false)?;
        if lanes > 0 {
            let elapsed = began.map_or(0, |t| {
                u64::try_from(t.elapsed().as_micros()).unwrap_or(u64::MAX)
            });
            self.observe_dense_step(lanes, trace_step, elapsed, None);
        }
        Ok(done)
    }

    /// Lanes whose sampler left the fail-closed `-1` sentinel, split out of the
    /// live set and finished here.
    ///
    /// This is the decode-side counterpart of [`settle_sampled_prefill`]. The
    /// package must declare `request_pending_token`: without it `-1` is not a
    /// publication sentinel and the legacy readback is unchanged. A grammar
    /// lane with no publication has completed its grammar (the all-`-inf` mask
    /// is that lane's normal end) and finishes with `stop`; every other lane
    /// gets the typed [`SamplingNoPublication`]. Neither aborts the cohort.
    pub(crate) fn settle_unpublished_decode_lanes(&self, live: &mut Vec<Live>) -> Vec<Live> {
        if live.iter().all(|lane| lane.pending >= 0) {
            return Vec::new();
        }
        if !pending_sentinel_enabled()
            && !self
                .load_plan()
                .buffers
                .iter()
                .any(|buffer| buffer.name == "request_pending_token")
        {
            return Vec::new();
        }
        let mut settled = Vec::new();
        let mut keep = Vec::with_capacity(live.len());
        for mut lane in std::mem::take(live) {
            if lane.pending >= 0 {
                keep.push(lane);
                continue;
            }
            if grammar_completed_without_token(true, lane.pending, lane.grammar.is_some()) {
                if let Some(grammar) = lane.grammar.as_mut() {
                    grammar.complete = true;
                }
                lane.stopped = true;
            } else {
                lane.failure = Some(anyhow::Error::new(SamplingNoPublication::decode(lane.slot)));
            }
            lane.done = true;
            settled.push(lane);
        }
        *live = keep;
        settled
    }

    /// Number of KV pool pages currently held by idle (unpinned, no pinned
    /// descendant) `SessionCache` entries that [`Self::evict_idle_prefixes_until`]
    /// can immediately reclaim on demand.
    ///
    /// Explicitly pinned Brain Anchors (`#2658`) and their ancestor chain are
    /// excluded: eviction is forbidden from dropping them, so they are not
    /// reclaimable headroom for Wide P2P / CP warm hydration or admission.
    pub(crate) fn idle_cached_reclaimable_pages(&self) -> usize {
        let now_ms = self.cache_now_ms();
        let pinned_anchors = self.continuations.snapshot_pinned_anchors(now_ms);
        idle_cached_reclaimable_pages_with_pinned_anchors(&self.cached, pinned_anchors.as_deref())
    }

    /// On a Two-Tier Host-NUMA VMM pool, reclaim unpinned physical VRAM pages
    /// ahead of `HostVmm` spill when `vram_free < want_free`: first from
    /// unpinned `peer_block_cache` mirror blocks (zero PCIe bytes), then by
    /// demoting cold idle `SessionCache` VRAM pages to `HostVmm` when host
    /// tier headroom exists, and finally falling through to
    /// [`Self::evict_idle_prefixes_until`] if total pool free pages still fall
    /// short of `want_free`.
    ///
    /// On single-tier pure-VRAM pools, delegates directly to
    /// [`Self::evict_idle_prefixes_until`] only when `free_pages() < want_free`.
    #[inline]
    pub(crate) fn ensure_live_kv_headroom(&mut self, want_free: usize) {
        let Some(pool) = self.kv_pool.as_ref() else {
            return;
        };
        if pool.has_host_vmm_tier() {
            let mut ts = pool.tier_stats();
            if ts.vram_free >= want_free {
                return;
            }
            if !self.peer_block_cache.is_empty() {
                let need = want_free.saturating_sub(ts.vram_free);
                if self
                    .peer_block_cache
                    .evict_unpinned_vram(need, ts.vram_capacity as u64)
                    > 0
                {
                    ts = pool.tier_stats();
                    if ts.vram_free >= want_free {
                        return;
                    }
                }
            }
            if ts.host_vmm_free > 0 || ts.host_vmm_in_use > 0 {
                self.reclaim_vram_to_host_vmm(want_free);
            }
            if self
                .kv_pool
                .as_ref()
                .is_some_and(|p| p.free_pages() < want_free)
            {
                self.evict_idle_prefixes_until(want_free);
            }
        } else if pool.free_pages() < want_free {
            self.evict_idle_prefixes_until(want_free);
        }
    }

    /// Evict idle cached prefixes, least recently used first, until the pool
    /// has at least `want_free` free pages or no unpinned entry remains.
    ///
    /// A pinned entry is a live request's restore source and a running request
    /// is never preempted: only `!entry.in_use` entries are considered. Any
    /// unpinned dual-mode follower `peer_block_cache` pages are reclaimed first
    /// (preserving `SessionCache` checkpoints and snapshot rows for Wide bursts).
    /// The evicted entry's lease returns its pages as it drops, so the next
    /// `free_pages()` call sees them.
    pub(crate) fn evict_idle_prefixes_until(&mut self, want_free: usize) -> usize {
        if let Some(pool) = self.kv_pool.as_ref() {
            if pool.has_host_vmm_tier() && !self.peer_block_cache.is_empty() {
                let ts = pool.tier_stats();
                if let Some(need) = want_free.checked_sub(ts.vram_free).filter(|&n| n > 0) {
                    let _ = self
                        .peer_block_cache
                        .evict_unpinned_vram(need, ts.vram_capacity as u64);
                }
            }
            if let Some(need) = want_free.checked_sub(pool.free_pages()).filter(|&n| n > 0) {
                let _ = self.peer_block_cache.evict_unpinned(need);
            }
        }
        let mut evicted = 0;
        let now_ms = self.cache_now_ms();
        let pinned_anchors = self.continuations.snapshot_pinned_anchors(now_ms);
        while let Some(free) = self.kv_pool.as_ref().map(PagePool::free_pages) {
            let Some(need) = want_free.checked_sub(free).filter(|&n| n > 0) else {
                break;
            };
            let (preparked_buf, preparked_len) = self.host_tier.preparked_seqs();
            let evict_ctx = EvictionContext::new(
                &preparked_buf[..preparked_len],
                Some(&self.host_tier.prefix_hits),
            )
            .with_pinned_anchors(pinned_anchors.as_deref());
            match take_idle_victims_for_pages_with(&mut self.cached, need, now_ms, &evict_ctx) {
                Some(mut removed) => {
                    if removed.is_empty() {
                        break;
                    }
                    let count = removed.len();
                    for _ in 0..count {
                        self.prefix_hook.evicted();
                    }
                    self.note_reply_releases(&removed, "idle");
                    // Copy the idle victims (and, for chains, their flattened
                    // ancestors) before the leases return their pages.
                    self.park_policy_victims(&mut removed);
                    self.host_tier.prune_prefix_hits(&removed);
                    self.clear_released_entries_sequential_caused(removed, "idle");
                    evicted += count;
                }
                None => {
                    // Synthetic duplicate-slot fallback: keep exact single-victim semantics.
                    let Some(index) = idle_victim_index_with(&self.cached, now_ms, &evict_ctx)
                    else {
                        break;
                    };
                    let slot = self.cached[index].slot;
                    let mut removed =
                        take_with_descendants(&mut self.cached, |entry| entry.slot == slot);
                    self.prefix_hook.evicted();
                    self.note_reply_releases(&removed, "idle");
                    self.park_policy_victims(&mut removed);
                    self.host_tier.prune_prefix_hits(&removed);
                    self.clear_released_entries_caused(removed, "idle");
                    evicted += 1;
                }
            }
        }
        evicted
    }

    /// Evict the coldest idle `HostVmm`-resident prefix chains until their
    /// dropped leases free at least `need_host_vmm_pages` Host-NUMA VMM pages
    /// (or no eligible idle `HostVmm` chain remains), strictly protecting
    /// pure-VRAM chains, active/shared/rewriting entries, and `excluded_slots`.
    /// Returns the exact evicted `CachedPrefix::slot` IDs so callers can
    /// incrementally retire them from `wide_parked_sync` in `O(k)` without an
    /// `O(N)` full rebuild.
    ///
    /// Calls `fence_before_drop(self, &evicted_slots)` before parking or
    /// dropping any evicted lease so `compute_stream` is ordered behind any
    /// unsettled `copy_stream` demotion write targeting the evicted slots
    /// (while settled cold L2 victims emit zero `cuStreamWaitEvent` calls).
    pub(crate) fn evict_idle_host_vmm_pages_with_fence_slots<F>(
        &mut self,
        need_host_vmm_pages: usize,
        excluded_slots: &[i64],
        mut fence_before_drop: F,
    ) -> Vec<i64>
    where
        F: FnMut(&mut Self, &[i64]),
    {
        if need_host_vmm_pages == 0 || self.cached.is_empty() {
            return Vec::new();
        }
        let Some((vram_boundary, total_capacity)) = self
            .kv_pool
            .as_ref()
            .filter(|p| p.has_host_vmm_tier())
            .map(|p| {
                let ts = p.tier_stats();
                (
                    ts.vram_capacity as u64,
                    ts.vram_capacity.saturating_add(ts.host_vmm_capacity) as u64,
                )
            })
        else {
            return Vec::new();
        };
        let now_ms = self.cache_now_ms();
        let pinned_anchors = self.continuations.snapshot_pinned_anchors(now_ms);
        let (preparked_buf, preparked_len) = self.host_tier.preparked_seqs();
        let evict_ctx = EvictionContext::new(
            &preparked_buf[..preparked_len],
            Some(&self.host_tier.prefix_hits),
        )
        .with_pinned_anchors(pinned_anchors.as_deref());
        let Some(mut removed) = take_idle_host_vmm_victims_for_pages_with(
            &mut self.cached,
            need_host_vmm_pages,
            vram_boundary,
            total_capacity,
            excluded_slots,
            now_ms,
            &evict_ctx,
        ) else {
            return Vec::new();
        };
        if removed.is_empty() {
            return Vec::new();
        }
        let evicted_slots: Vec<i64> = removed.iter().map(|e| e.slot).collect();
        fence_before_drop(self, &evicted_slots);
        for _ in 0..evicted_slots.len() {
            self.prefix_hook.evicted();
        }
        self.note_reply_releases(&removed, "idle");
        // Promote any already shadow-preparked L2 victims in O(1) without ever
        // running synchronous double-PCIe D2H gathers (`HostVmm -> GPU -> Host`)
        // on the critical serving thread during VMM maintenance / hit promotion.
        self.promote_preparked_policy_victims(&mut removed);
        self.host_tier.prune_prefix_hits(&removed);
        self.clear_released_entries_sequential_caused(removed, "idle");
        evicted_slots
    }
}
impl Serving {
    pub(crate) fn decode_step_ready(
        &mut self,
        live: &mut Vec<Live>,
        trace_step: i64,
    ) -> Result<Vec<Live>> {
        // Diagnostic seam for the M8 failure-injection receipt: one decode step
        // of a multi-lane wave fails before any device work, exercising
        // `decode_or_abandon` and every lease/pin/reservation release path.
        // Unset (the default) changes nothing.
        static FORCED_WAVE_FAILURE: std::sync::atomic::AtomicBool =
            std::sync::atomic::AtomicBool::new(false);
        static FAIL_DECODE_WAVE_ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if live.len() > 1
            && *FAIL_DECODE_WAVE_ENV.get_or_init(|| std::env::var("EMBER_FAIL_DECODE_WAVE").is_ok())
            && !FORCED_WAVE_FAILURE.swap(true, std::sync::atomic::Ordering::SeqCst)
        {
            anyhow::bail!("forced decode-step failure (EMBER_FAIL_DECODE_WAVE)");
        }
        // A lookahead launch is already on the stream. Drain it before choosing
        // any other step: its lanes advanced one token and their rows must be
        // committed before the step votes or prices another shape.
        if let Some(inflight) = &self.dense_inflight {
            // The prefetch is world-planned (`StepPlan::prefetch`), so every
            // rank drains the same rows. A carried decode partition was priced
            // before those tokens; every rank drops it here and takes the next
            // boundary's plan rather than re-checking post-commit ceilings
            // rank by rank.
            self.legacy_round = None;
            self.wide_round = None;
            return self.drain_prefetched_step(live, trace_step, inflight.slots.len());
        }
        // A speculative round is already on the stream behind the one the
        // previous step read. It is this lane's next round on every rank that
        // voted it; a boundary that left no such lane drops it unread.
        if let Some(queued) = &self.spec_queue.round {
            let slot = live
                .first()
                .map(|lane| usize::try_from(lane.slot).unwrap_or(usize::MAX));
            if live.len() == 1 && queued.slots.first().copied() == slot {
                // The round was launched before this boundary's plan existed.
                // A plan that asks for the fallback board would have that
                // board's round replaced by one it never priced, so the step
                // fails typed and the abort fences both rounds. The boundary
                // admits no join behind a queued round, so no plan asks.
                if self.fallback_round {
                    anyhow::bail!(
                        "step {trace_step}: the boundary plan asks for the fallback board, but \
                         {} is already queued for slot {}; refusing to commit a round that \
                         board did not price",
                        queued.graph,
                        live[0].slot
                    );
                }
                self.legacy_round = None;
                self.wide_round = None;
                return self.decode_queued_step(live, trace_step);
            }
            // The round is drained unread and closes no cycle: the next
            // completion wait would span two boundaries (round_account.rs).
            self.acct_taint();
            self.discard_queued_round("boundary_mismatch");
        }
        // A boundary that reported joiners or a retirement cannot know the
        // decode set its step will launch. The world plan says so with one
        // flag (never a rank-local match), and every rank enters the same
        // fallback board round here, before the fingerprint vote and any
        // decode launch. The fallback installs its cover/prefetch/wide
        // decision for the actual lanes, so the vote and the Cover executor
        // below read the real rows.
        if self.fallback_round {
            self.fallback_round = false;
            let step = self.current_plan.as_ref().map_or(0, |plan| plan.step);
            self.submit_fallback_plan(live, step)?;
        }
        self.plan_masked_cover(live)?;
        self.acct(RoundSpan::StageAgree);
        #[cfg(test)]
        crate::serve::sim4::before_decode_agreement(self, live);
        let spec_step = wave_runs_spec(live);
        let pipeline_refusal = spec_step
            .then(|| self.spec_pipeline_refusal(live))
            .flatten();
        let pipeline = spec_step && pipeline_refusal.is_none();
        #[cfg(test)]
        let pipeline = spec_step && crate::serve::sim4::pipeline_intent(pipeline);
        self.spec_queue.pipeline_refusal = pipeline_refusal;
        // The live set can shrink (a lane finished) or grow (continuous
        // admission) between steps. Vote the new lane count and launch plan
        // before any launch of this step, so a rank whose set diverged fails
        // typed at the gate instead of launching a different number of graphs.
        let fingerprint = self.wave_fingerprint(live)?;
        let degraded = self.agree_decode_before_staging(live, trace_step, fingerprint, pipeline)?;
        self.acct(RoundSpan::Vote);
        if self.launch_fingerprint != Some(fingerprint) {
            self.vote_wave(fingerprint)?;
            self.launch_fingerprint = Some(fingerprint);
        }
        self.acct(RoundSpan::Prelude);
        if let Some(reason) = degraded {
            // Every rank stamps its lanes: the request record is published by
            // whichever rank answers the request, and the reason is the
            // world's verdict, the same on each.
            for lane in live.iter_mut() {
                lane.per_request.note_gate_degrade(reason);
            }
            // Do not launch a successor priced for the discarded state.
            let done = self.decode_dense_wave(live, trace_step, false)?;
            if self.is_leader() {
                record_gate_degrade(&mut self.metrics, reason);
            }
            return Ok(done);
        }
        #[cfg(test)]
        if self.scripted.is_some() && crate::serve::sim4::active() {
            // A carried speculative plan (wide, legacy or lone-lane) is the
            // production host decision; the SIM4 executor commits it through
            // the same mtp_batch transaction with a scripted completion table.
            // A dense step falls through to the existing scripted dense path.
            if let Some(result) = crate::serve::sim4::decode_spec_replay(self, live, trace_step) {
                return result;
            }
            return self.decode_replay_step(live, trace_step);
        }
        // Consume the agreed partition once. The executor checks its live
        // rows before it stages the first group.
        if let Some(wide) = self.wide_round.take() {
            return self.decode_cohort_plan(live, trace_step, &wide);
        }
        if let Some(legacy) = self.legacy_round.take() {
            return self.decode_legacy_round(live, trace_step, &legacy);
        }
        if self
            .current_plan
            .as_ref()
            .is_some_and(|plan| plan.masked_decode)
            && live.len() >= 2
        {
            // The agreed mask plan had no executable exact round at this
            // boundary (its leader could not price the actual lanes). Fail
            // closed before a launch: a rank-local dense/guard fallback would
            // either split the world or silently demote every sidecar.
            anyhow::bail!(
                "the world plan named no exact masked decode round for {} live lanes",
                live.len()
            );
        }
        // A lone sidecar lane keeps its arm ([::wave_runs_spec], #609 comment
        // 27049); under the mask its round is the plan's `spec_round`, never a
        // rank-local re-price. Every multi-lane decision above came from the
        // world plan: the leader's complete wide partition or its `< 8`-lane
        // legacy round. A follower never re-runs `cohort_step`.
        if wave_runs_spec(live) {
            // Under the mask every lone-lane speculative launch is the round
            // the plan named. No carried round means the leader had no legal
            // one; a rank that planned its own substitute here would launch a
            // graph the world did not name. Fail the step typed before any
            // staging.
            if self
                .current_plan
                .as_ref()
                .is_some_and(|plan| plan.masked_decode)
                && self.spec_round.is_none()
            {
                anyhow::bail!("the world plan named no lone-lane speculative round");
            }
            return self.decode_spec_wave(live, trace_step, false, pipeline);
        }
        // Mask off (or a single dense lane): the unchanged dense path.
        self.decode_dense_wave(live, trace_step, true)
    }

    /// SIM4: one scripted dense decode step at the production publication tail.
    ///
    /// The device launch is replaced by the real launch gate (the only thing a
    /// CPU replay can execute) plus a deterministic sampled token; every later
    /// step — hold-back, stop handling, usage, `stream_delta`, lane finishing —
    /// is the production [`Self::commit_dense_publications`] tail. The groups
    /// come from the step plan when it names the cover, so a rank that prices a
    /// different decomposition is caught at the gate or by the body comparator.
    #[cfg(test)]
    pub(crate) fn decode_replay_step(
        &mut self,
        live: &mut Vec<Live>,
        _trace_step: i64,
    ) -> Result<Vec<Live>> {
        if live.is_empty() {
            return Ok(Vec::new());
        }
        // Steady single-group fast path: operate directly in-place on `live`
        // with stack-buffered row arrays (up to 64 lanes), avoiding moving the
        // entire `Vec<Live>` four times and allocating seven temporary vectors
        // per rank per step.
        if self.planned_single_width(live) == Some(live.len()) {
            let launched_lanes = live.len();
            let timed = host_trace::armed() || self.step_log.is_some();
            let started = timed.then(std::time::Instant::now);
            let graph = self.dense_step_graph(launched_lanes, Some(launched_lanes))?;
            let plan_us = started.map_or(0u64, |t| t.elapsed().as_micros() as u64);
            let t_gate = timed.then(std::time::Instant::now);
            self.launch(0, &graph)?;
            let gate_us = t_gate.map_or(0u64, |t| t.elapsed().as_micros() as u64);
            let t_sync = timed.then(std::time::Instant::now);
            crate::serve::sim4::sleep_decode(launched_lanes);
            let sync_us = t_sync.map_or(0u64, |t| t.elapsed().as_micros() as u64);
            const INLINE_REPLAY: usize = 64;
            let mut sampled_stack = [0i64; INLINE_REPLAY];
            let terminal_stack = [false; INLINE_REPLAY];
            let commit_stack = [true; INLINE_REPLAY];
            let mut sampled_heap: Vec<i64>;
            let terminal_heap: Vec<bool>;
            let commit_heap: Vec<bool>;
            let (sampled, terminal, commit): (&mut [i64], &[bool], &[bool]) = if launched_lanes
                <= INLINE_REPLAY
            {
                for (dst, lane) in sampled_stack[..launched_lanes].iter_mut().zip(live.iter()) {
                    *dst = crate::serve::sim4::decode_token(lane.slot, lane.steps as usize) as i64;
                }
                (
                    &mut sampled_stack[..launched_lanes],
                    &terminal_stack[..launched_lanes],
                    &commit_stack[..launched_lanes],
                )
            } else {
                sampled_heap = live
                    .iter()
                    .map(|lane| {
                        crate::serve::sim4::decode_token(lane.slot, lane.steps as usize) as i64
                    })
                    .collect();
                terminal_heap = vec![false; launched_lanes];
                commit_heap = vec![true; launched_lanes];
                (&mut sampled_heap, &terminal_heap, &commit_heap)
            };
            #[cfg(test)]
            crate::serve::sim4::maybe_stale_publication(sampled);
            host_trace::begin_publication();
            let t_commit = timed.then(std::time::Instant::now);
            let finished = self.commit_dense_publications(live, sampled, terminal, None, commit)?;
            let commit_us = t_commit.map_or(0u64, |t| t.elapsed().as_micros() as u64);
            let (publication_us, sink_us) = host_trace::publication_totals();
            let sample = host_trace::RoundSample {
                rank: self.rank,
                lanes: launched_lanes,
                plan_us,
                stage_us: 0,
                build_us: 0,
                gate_us,
                sync_us,
                read_us: 0,
                commit_us,
                publication_us,
                sink_us,
                cpu_us: 0,
            };
            host_trace::record(sample.clone());
            if let Some(log) = self.step_log.as_mut() {
                log.record(
                    &crate::profile::StepRec {
                        step: 0,
                        lanes: sample.lanes,
                        plan_us: sample.plan_us,
                        stage_us: sample.stage_us,
                        build_us: sample.build_us,
                        launch_us: sample.gate_us,
                        sync_us: sample.sync_us,
                        read_us: sample.read_us,
                        commit_us: sample.commit_us,
                        total_us: 0,
                        ..crate::profile::StepRec::default()
                    }
                    .close(),
                );
            }
            self.observe_dense_step(launched_lanes, _trace_step, sample.total_us(), None);
            return Ok(finished);
        }
        let widths = self.planned_groups(live).unwrap_or_else(|| {
            decode_graph_groups_with(
                &self.contracts.model,
                live.len(),
                self.decode_wave,
                &self.decode_exclude,
            )
        });
        let mut slots: Vec<Option<Live>> = std::mem::take(live).into_iter().map(Some).collect();
        let mut done = Vec::new();
        let mut start = 0usize;
        for width in widths {
            let end = (start + width).min(slots.len());
            if start >= end {
                break;
            }
            let indices: Vec<usize> = (start..end).collect();
            start = end;
            let mut group: Vec<Live> = indices
                .iter()
                .filter_map(|index| slots[*index].take())
                .collect();
            if group.is_empty() {
                continue;
            }
            let timed = host_trace::armed() || self.step_log.is_some();
            let started = timed.then(std::time::Instant::now);
            // A failure anywhere below must put the whole cohort back in
            // `live`: the wave abort (`decode_or_abandon` -> `abandon_wave`) is
            // what answers every client and returns its page lease, prefix
            // ticket and snapshot reservation. Returning through `?` with the
            // wave still moved out dropped the lanes unanswered and leaked
            // their admissions. `decode_dense_fanout` restores the same way.
            let graph = match self.dense_step_graph(group.len(), Some(group.len())) {
                Ok(graph) => graph,
                Err(error) => {
                    restore_replay_group(&mut slots, &indices, group, done, live);
                    return Err(error);
                }
            };
            let plan_us = started.map_or(0u64, |t| t.elapsed().as_micros() as u64);
            let t_gate = timed.then(std::time::Instant::now);
            if let Err(error) = self.launch(0, &graph) {
                restore_replay_group(&mut slots, &indices, group, done, live);
                return Err(error);
            }
            let gate_us = t_gate.map_or(0u64, |t| t.elapsed().as_micros() as u64);
            let t_sync = timed.then(std::time::Instant::now);
            crate::serve::sim4::sleep_decode(group.len());
            let sync_us = t_sync.map_or(0u64, |t| t.elapsed().as_micros() as u64);
            let mut sampled: Vec<i64> = group
                .iter()
                .map(|lane| crate::serve::sim4::decode_token(lane.slot, lane.steps as usize) as i64)
                .collect();
            // SIM4: a configured replay can model one rank's readback holding
            // no token for this step. The publication tail below is production.
            #[cfg(test)]
            crate::serve::sim4::maybe_stale_publication(&mut sampled);
            let terminal = vec![false; group.len()];
            let commit = vec![true; group.len()];
            // The commit tail keeps only the lanes it did not finish. Record
            // the launch's own width, not the survivors.
            let launched_lanes = group.len();
            host_trace::begin_publication();
            let t_commit = timed.then(std::time::Instant::now);
            let finished = match self
                .commit_dense_publications(&mut group, &sampled, &terminal, None, &commit)
            {
                Ok(finished) => finished,
                Err(error) => {
                    restore_replay_group(&mut slots, &indices, group, done, live);
                    return Err(error);
                }
            };
            let commit_us = t_commit.map_or(0u64, |t| t.elapsed().as_micros() as u64);
            let (publication_us, sink_us) = host_trace::publication_totals();
            let sample = host_trace::RoundSample {
                rank: self.rank,
                lanes: launched_lanes,
                plan_us,
                stage_us: 0,
                build_us: 0,
                gate_us,
                sync_us,
                read_us: 0,
                commit_us,
                publication_us,
                sink_us,
                cpu_us: 0,
            };
            host_trace::record(sample.clone());
            if let Some(log) = self.step_log.as_mut() {
                log.record(
                    &crate::profile::StepRec {
                        step: 0,
                        lanes: sample.lanes,
                        plan_us: sample.plan_us,
                        stage_us: sample.stage_us,
                        build_us: sample.build_us,
                        launch_us: sample.gate_us,
                        sync_us: sample.sync_us,
                        read_us: sample.read_us,
                        commit_us: sample.commit_us,
                        total_us: 0,
                        ..crate::profile::StepRec::default()
                    }
                    .close(),
                );
            }
            // The scripted launch stands in for the device one, so it emits the
            // same G0 sample and `[ step ]` line the device seams do. Without
            // it the SIM4 replay could not pin `ember_decode_lanes` or the
            // per-request width the CPU wave loop reports.
            self.observe_dense_step(launched_lanes, _trace_step, sample.total_us(), None);
            done.extend(finished);
            for (index, lane) in indices.into_iter().zip(group) {
                slots[index] = Some(lane);
            }
        }
        *live = slots.into_iter().flatten().collect();
        Ok(done)
    }

    /// Record the step's width and trace regardless of whether it prices the arm.
    /// A fresh dense-wave launch supplies its build/steady kind, as on the
    /// default path. Other steps (prefetch drains in production) contribute
    /// to the leader's window only with a calibration store. It samples every
    /// width but persists only the one-lane window.
    pub(crate) fn observe_dense_step(
        &mut self,
        lanes: usize,
        trace_step: i64,
        elapsed_us: u64,
        launch_kind: Option<crate::mtp_serve::RoundKind>,
    ) {
        // A dense step is one round that commits one token per lane, so the
        // same width/output pair a speculative round records applies.
        record_decode_round(&mut self.metrics, lanes, lanes, elapsed_us);
        let wave = self.current_plan.as_ref().map_or(0, |plan| plan.generation);
        crate::serve_log::trace_dense_step(self.rank, wave, trace_step, lanes, elapsed_us);
        if lanes > 0 {
            let applied_kind = launch_kind.unwrap_or(crate::mtp_serve::RoundKind::Steady);
            crate::serve::mtp::executor_ledger::cost_sample(
                "dense",
                None,
                u64::try_from(trace_step).ok(),
                lanes,
                lanes,
                0,
                0,
                elapsed_us,
                applied_kind,
                self.is_leader() && (launch_kind.is_some() || self.mtp_calibration.is_some()),
            );
        }
        if lanes > 0 && self.is_leader() {
            let kind = match launch_kind {
                Some(kind) => kind,
                None if self.mtp_calibration.is_some() => crate::mtp_serve::RoundKind::Steady,
                None => return,
            };
            self.mtp_costs.observe_dense(lanes, elapsed_us, kind);
            self.record_mtp_calibration();
        }
    }

    /// Close one drained launch's sampled step timeline.
    ///
    /// Runs once per drained dense launch, sampled or not: the stride is
    /// advanced here, and the launch's end event is retired for the next
    /// step's idle gap. The event pair is read after the drain's wait, so both
    /// events have completed. A launch whose events were never armed (the
    /// switch off) takes the `take()` and returns; that is the whole off-cost
    /// on the drain path.
    ///
    /// The width is `inflight.slots.len()`, the launch's own row set, not the
    /// drain's current `live` vector: a wave-end drain passes `&mut Vec::new()`
    /// and a prefetched successor may have outlived lanes that settled before
    /// it was drained. Those rows still ran in the graph being timed.
    /// Gap flag for the per-step device timeline. Uses `EMBER_STEP_TIMELINE`'s
    /// shared flag when the explicit stride override is active, and `Serving`'s
    /// always-on flag otherwise.
    pub(crate) fn timeline_gap_flag(&self) -> std::sync::Arc<std::sync::atomic::AtomicBool> {
        self.step_timeline.as_ref().map_or_else(
            || std::sync::Arc::clone(&self.timeline_gap),
            |s| s.gap_flag(),
        )
    }

    /// Invalidate the previous drained step's end event and mark a gap so the
    /// next step reports `idle_ns: None` instead of spanning unobserved GPU work.
    pub(crate) fn mark_timeline_gap(&mut self) {
        self.retired_timeline_end = None;
        self.timeline_gap_flag()
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// Record the drained dense step's always-on device timeline and
    /// device/wall account (`ember_step_device_seconds`,
    /// `ember_step_idle_seconds`, `ember_step_collective_wait_seconds`, and
    /// `device_perf`) using one read of the already-armed CUDA event pair.
    pub(crate) fn finish_step_timeline(&mut self, inflight: &mut DenseInflight) {
        let Some(step) = inflight.timeline.take() else {
            // Event creation failed in `launch_dense_step` (it warns once and
            // serves on the plain path). Advance any explicit stride and mark a
            // gap so the next sample does not span this unobserved graph.
            if let Some(switch) = self.step_timeline.as_mut() {
                switch.next_step();
            }
            self.mark_timeline_gap();
            return;
        };
        // Every drained dense launch advances any explicit stride, including
        // one whose events were lost (`N` is every Nth step, not every Nth
        // readable step). When `EMBER_STEP_TIMELINE` is unset, every completed
        // step records into `/metrics` at zero extra CUDA cost.
        let sampled = match self.step_timeline.as_mut() {
            Some(switch) => switch.next_step(),
            None => Some(0),
        };
        let Some((begin, end, gate_ns, events_ok)) = step.finish() else {
            return;
        };
        if !events_ok {
            // One event of the pair was not recorded: no window can be read.
            // The next sample must not measure an idle gap from this step.
            self.mark_timeline_gap();
            if let Some(switch) = self.step_timeline.as_mut() {
                switch.note_event_error();
            }
            return;
        }
        // Single read of the already-armed event pair feeds both `device_perf`
        // and the per-step `/metrics` histograms before moving `retired_timeline_end`.
        let Some((device_ns, raw_idle_ns)) = self.read_device_window_ns(&begin, &end) else {
            self.mark_timeline_gap();
            return;
        };
        let device_us = device_ns.saturating_add(500) / 1_000;
        let wait_us = raw_idle_ns.unwrap_or(0).saturating_add(500) / 1_000;
        let wall_us = self
            .take_dense_launch_started(inflight.sequence)
            .map_or(0, |started| {
                u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX)
            });
        let lanes = if self.round_lanes == 0 {
            inflight.slots.len()
        } else {
            self.round_lanes
        };
        self.record_round_perf(lanes, Shape::Dense, wall_us, device_us, wait_us);
        let Some(step) = sampled else {
            // Unsampled steps under `EMBER_STEP_TIMELINE=N` (N > 1) hand their
            // end event to the next sampled step's idle gap.
            if let Some(prev) = self.retired_timeline_end.replace(end) {
                self.retire_event(prev);
            }
            self.retire_event(begin);
            return;
        };
        // The idle gap is previous completion -> this begin, both device
        // timestamps. It is skipped when the previous launch was armed and then
        // dropped without a drain: its end event no longer exists, and a gap
        // that spans an unobserved step is worse than no gap.
        let gap = self
            .timeline_gap_flag()
            .swap(false, std::sync::atomic::Ordering::Relaxed);
        let idle_ns = if gap { None } else { raw_idle_ns };
        if let Some(prev) = self.retired_timeline_end.replace(end) {
            self.retire_event(prev);
        }
        self.retire_event(begin);
        let sample = crate::step_timeline::StepSample {
            step,
            lanes: inflight.slots.len(),
            // `begin` is recorded after the gate releases, so the window is
            // the graph's own execution and the gate wait lives in `idle_ns`.
            device_ns,
            idle_ns,
            gate_ns,
        };
        record_step_sample(&mut self.metrics, &sample);
    }

    /// Arm the launch's event pair for the always-on device/wall account and,
    /// when enabled, the step profile and sampled step timeline. The pair is
    /// leased from the speculative timing pool, which reuses a completed
    /// round's handles. `None` only when an event cannot be leased or created;
    /// an observation that cannot be taken never fails the round.
    ///
    /// `Serving::launch` reads the pair through `timeline_launch`: the begin
    /// event is recorded after the world gate releases, so the window is the
    /// graph's own execution and the gate wait comes back separately.
    pub(crate) fn arm_spec_launch_events(&mut self) -> Option<(DenseEvent, DenseEvent)> {
        self.timeline_gate_ns.set(0);
        self.timeline_events_ok.set(false);
        let pool = self.spec_timeline_pool()?;
        let begin = DenseEvent::new_pooled(self.s.cuda.clone(), pool.clone()).ok()?;
        let end = DenseEvent::new_pooled(self.s.cuda.clone(), pool).ok()?;
        self.timeline_launch
            .set(Some((begin.handle(), end.handle())));
        Some((begin, end))
    }

    /// The speculative launch bracket's pool, allocated on the first arm. A
    /// CPU replay has no device event to create, so it arms nothing.
    fn spec_timeline_pool(&mut self) -> Option<Rc<TimelineEventPool>> {
        self.s.session.as_ref()?;
        if self.spec_timeline_event_pool.is_none() {
            self.spec_timeline_event_pool = Some(TimelineEventPool::new(self.s.cuda.clone()));
        }
        self.spec_timeline_event_pool.clone()
    }

    /// Whether a diagnostic wants the post-wait wake probe. The event pair is
    /// always armed for the device/wall account, but the probe records a third
    /// event and spins up to 1 ms; a shipped boot must not pay it.
    pub(crate) fn wants_wake_probe(&self) -> bool {
        self.step_log.is_some() || self.step_timeline.is_some()
    }

    /// Read the host's reaction lag off the device clock after a completion
    /// wait returned: record a fresh event on the stream the wait drained (the
    /// readback stream when `behind`, a successor already queued; otherwise
    /// the serving stream) and measure the launch's `end` event to that wake.
    ///
    /// `end` is timing-enabled and retires when the graph completes, so the
    /// window is the wait's overshoot plus the host work this round did between
    /// the launch and the wait that outlasted the graph (and, for a queued
    /// successor, the completion copy the wait is ordered behind). The stream
    /// is already drained, so the wake lands within microseconds; the bounded
    /// spin only covers a driver that has not retired the record yet. A CPU
    /// replay, an unarmed or unrecorded pair, a failed wait, a
    /// create/record/query failure and a bound overrun all answer `None`: an
    /// observation that cannot be taken never fails the round.
    pub(crate) fn wake_after_wait(
        &self,
        events: Option<&(DenseEvent, DenseEvent)>,
        events_ok: bool,
        behind: bool,
    ) -> Option<u64> {
        let (_, end) = events?;
        if !events_ok || self.s.session.is_none() {
            return None;
        }
        let stream = if behind {
            self.readback_stream
        } else {
            self.stream
        };
        let wake = DenseEvent::new(self.s.cuda.clone()).ok()?;
        wake.record(stream).ok()?;
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(1);
        loop {
            match wake.query() {
                Ok(true) => break,
                Ok(false) if std::time::Instant::now() < deadline => std::hint::spin_loop(),
                _ => return None,
            }
        }
        Some(wake.elapsed_since(end)? / 1_000)
    }

    /// Close one speculative or Narrow dense launch's window into both the
    /// always-on step timeline histograms and the device/wall account using a
    /// single read of the already-armed event pair.
    pub(crate) fn close_spec_timeline(
        &mut self,
        begin: DenseEvent,
        end: DenseEvent,
        gate_ns: u64,
        events_ok: bool,
        lanes: usize,
        shape: Shape,
    ) {
        // The window is read once before the retired end is replaced: the wait
        // endpoint is the previous round's retired end. Recycle is gated on a
        // readable window so a pair whose elapsed query failed is destroyed
        // rather than handed to the next launch.
        let window_ns = if events_ok {
            self.read_device_window_ns(&begin, &end)
        } else {
            None
        };
        if let Some((device_ns, idle_ns)) = window_ns {
            self.note_pending_perf(
                shape,
                lanes,
                device_ns.saturating_add(500) / 1_000,
                idle_ns.unwrap_or(0).saturating_add(500) / 1_000,
            );
        }
        let sampled = match self.step_timeline.as_mut() {
            Some(switch) => switch.next_step(),
            None => Some(0),
        };
        if !events_ok {
            self.mark_timeline_gap();
            if let Some(switch) = self.step_timeline.as_mut() {
                switch.note_event_error();
            }
            return;
        }
        let Some((device_ns, raw_idle_ns)) = window_ns else {
            self.mark_timeline_gap();
            return;
        };
        let Some(step) = sampled else {
            self.retire_spec_timeline(begin, end, true);
            return;
        };
        let gap = self
            .timeline_gap_flag()
            .swap(false, std::sync::atomic::Ordering::Relaxed);
        let idle_ns = if gap { None } else { raw_idle_ns };
        self.retire_spec_timeline(begin, end, true);
        let sample = crate::step_timeline::StepSample {
            step,
            lanes,
            device_ns,
            idle_ns,
            gate_ns,
        };
        record_step_sample(&mut self.metrics, &sample);
    }

    /// Close a completed Narrow dense cohort launch (`launch_narrow_cohort_graph`)
    /// into both `close_spec_timeline` and `record_pending_perf`, or invalidate
    /// the timeline gap on failure / unarmed event pair.
    pub(crate) fn finish_narrow_dense_timeline(
        &mut self,
        launch_events: Option<(DenseEvent, DenseEvent)>,
        lanes: usize,
        wall_began: std::time::Instant,
        ok: bool,
    ) {
        self.timeline_launch.set(None);
        if ok {
            if let Some((begin, end)) = launch_events {
                let gate_ns = self.timeline_gate_ns.get();
                let events_ok = self.timeline_events_ok.get();
                self.close_spec_timeline(
                    begin,
                    end,
                    gate_ns,
                    events_ok,
                    lanes.max(1),
                    Shape::Dense,
                );
                let wall_us = u64::try_from(wall_began.elapsed().as_micros()).unwrap_or(u64::MAX);
                self.record_pending_perf(wall_us);
            } else {
                self.mark_timeline_gap();
            }
        } else {
            self.mark_timeline_gap();
        }
    }

    /// Retire a speculative round's end event and, when `recycle` proves the
    /// round's wait and elapsed reads completed, return the begin and the
    /// previous end to the timing pool. On the fail-closed arm both are
    /// destroyed; the end still becomes the next wait's endpoint.
    fn retire_spec_timeline(&mut self, mut begin: DenseEvent, end: DenseEvent, recycle: bool) {
        let mut previous = self.retired_timeline_end.take();
        self.retired_timeline_end = Some(end);
        if recycle {
            begin.recycle();
            if let Some(previous) = previous.as_mut() {
                previous.recycle();
            }
        }
    }

    /// Run this step's dense work under the configured wave scheduler.
    ///
    /// `per-lane` decomposes a multi-lane wave into one `decode1` launch per
    /// lane, highest physical slot first (Flare's dense arm runs slot 1 before
    /// slot 0). `padded` keeps one launch per step, orders the cohort by
    /// ascending physical slot, and lets the capture's padded rows cover the
    /// dead tail (Flare's dense policy). `batched` keeps the exact-width
    /// `decodeN` groups; `serial` never reaches here with more than one lane.
    pub(crate) fn decode_dense_wave(
        &mut self,
        live: &mut Vec<Live>,
        trace_step: i64,
        lookahead: bool,
    ) -> Result<Vec<Live>> {
        // A package with no dense decode graphs steps these lanes on the
        // speculative catalog at width one (docs/design/mtp-only-packages.md).
        anyhow::ensure!(
            !live.iter().any(Live::needs_packed_mask),
            "dense dispatch bypasses a packed DSML verifier"
        );
        if !self.dense_decode {
            let reason = self.wave_cover_reason(live);
            self.note_cover_reason(reason);
            return self.decode_width_one_cover(live, trace_step);
        }
        #[cfg(test)]
        if self.scripted.is_some() && crate::serve::sim4::active() {
            return self.decode_replay_step(live, trace_step);
        }
        self.decode_dense_wave_with(live, trace_step, lookahead, false)
    }

    /// One dense group of a carried wide partition: the true dense path, but
    /// priced and staged for exactly this group's rows.
    ///
    /// The boundary's cover names the whole live wave, so it cannot describe a
    /// dense subset the wide planner took out (a lane with no sidecar, or a
    /// measured demotion). This path therefore uses the boot's local cover for
    /// the group's row count — the same rank-independent table on every rank —
    /// and never a planned successor; every wide group runs once.
    pub(crate) fn decode_dense_wave_group(
        &mut self,
        live: &mut Vec<Live>,
        trace_step: i64,
    ) -> Result<Vec<Live>> {
        anyhow::ensure!(
            !live.iter().any(Live::needs_packed_mask),
            "dense group bypasses a packed DSML verifier"
        );
        if !self.dense_decode {
            self.note_cover_reason("dense_group");
            return self.decode_width_one_cover(live, trace_step);
        }
        self.decode_dense_wave_with(live, trace_step, false, true)
    }

    fn decode_dense_wave_with(
        &mut self,
        live: &mut Vec<Live>,
        trace_step: i64,
        lookahead: bool,
        local_cover: bool,
    ) -> Result<Vec<Live>> {
        // A dense step is device work between two speculative rounds: the next
        // round inherits no device-idle window across it, so neither end of
        // that gap may be priced as one. Reset only the speculative cache so
        // consecutive dense decode steps keep their own `DenseResident` shadow.
        self.wave_resident.invalidate_for_dense();
        self.spec_ready_at = None;
        self.acct_taint();
        // Time the whole dense step for the dense-fallback policy. A failed
        // step is not a cost sample; an empty wave has no rate.
        let lanes = live.len();
        let began = std::time::Instant::now();
        let builds_before = self.graph_builds;
        let result = self.decode_dense_wave_inner(live, trace_step, lookahead, local_cover);
        let elapsed = u64::try_from(began.elapsed().as_micros()).unwrap_or(u64::MAX);
        if result.is_ok() && lanes > 0 {
            // Fresh launches price the policy even without a calibration store.
            // Keep graph builds out of the steady window.
            let kind = crate::mtp_serve::RoundKind::from_builds(
                self.graph_builds.saturating_sub(builds_before),
            );
            self.observe_dense_step(lanes, trace_step, elapsed, Some(kind));
        }
        result
    }

    pub(crate) fn decode_dense_wave_inner(
        &mut self,
        live: &mut Vec<Live>,
        trace_step: i64,
        lookahead: bool,
        local_cover: bool,
    ) -> Result<Vec<Live>> {
        // A deferred speculative publication is made before the dense arm
        // demotes the sidecar it reads and appends dense tokens to `out`.
        self.settle_owed_publications(live)?;
        // A dense step is device work between two speculative rounds; its
        // fence (if any) is counted separately from a speculative round's.
        self.spec_boundary_waits = SpecBoundaryWaits::default();
        // A dense step must never run over a speculative successor staged
        // during the previous round: the successor's H2D copies on the
        // staging stream write the same input planes this launch reads
        // (`query_lengths`, the state and page rows, `sample_enabled` and the
        // completion `frame_index`), and the serving stream does not wait for
        // them. Fence them first; this is the point a demoted lane's armed
        // successor is released. The plan prepared in that speculative
        // window priced a lane that no longer exists, so drop it and let the
        // next boundary take a fresh board round.
        if self.spec_staged.is_some() {
            self.abandon_staged_spec_round()?;
            self.prepared_step_plan = None;
            self.spec_round = None;
        }
        // A lane that meets a second lane takes the dense arm for the rest of
        // its request. Rebase its absolute position before any launch stages
        // it, and drop the sidecar the dense commits never advance.
        demote_dense_wave(live);
        if self.decode_wave.per_lane() && live.len() > 1 {
            return self.decode_dense_fanout(live, trace_step);
        }
        if self.decode_wave.cover() {
            // Ascending physical-slot order, like a padded launch: the cover's
            // decomposition partitions this order, so the staged rows and the
            // gate fingerprint do not depend on admission order.
            live.sort_by_key(|lane| lane.slot);
            if !local_cover {
                if let Some(width) = self.dense_single_cover_width(live)? {
                    return self.decode_dense_step(live, trace_step, lookahead, Some(width));
                }
            }
            // The step plan carries the shape the leader's table chose; a
            // follower executes it verbatim. Only a boot with no step plan
            // prices locally (the single path). A plan that does not name a
            // staged row is a typed step failure, never a local re-pricing.
            // A dense group of a wide partition is a subset the full-wave
            // cover cannot name, so it prices its own row count from the same
            // rank-independent boot table.
            let launches = if local_cover {
                self.cover_launches(live.len())
            } else {
                self.dense_cover_launches(live)?
            };
            if launches.is_empty() {
                if decode_widths(&self.contracts.model)
                    .iter()
                    .any(|width| *width >= live.len())
                {
                    anyhow::bail!(
                        "every captured decode width covering {} live rows is excluded; \
                         clear --decode-exclude-widths or lower the wave width",
                        live.len()
                    );
                }
                anyhow::bail!(
                    "no captured decode width covers {} live rows; \
                     lower --max-batch or the wave width",
                    live.len()
                );
            }
            if let [one] = launches.as_slice() {
                return self.decode_dense_step(live, trace_step, lookahead, Some(one.width));
            }
            return self.decode_dense_groups(live, &launches, trace_step);
        }
        if self.decode_wave.padded() {
            // Flare's `materialize` walks the chosen cohort mask in ascending
            // bit order (`policy.rs:1164-1184`), so the padded launch stages
            // rows in ascending physical-slot order too.
            live.sort_by_key(|lane| lane.slot);
        }
        if !local_cover {
            if let Some(width) = self.planned_single_width(live) {
                let covering = self.decode_wave.padded().then_some(width);
                return self.decode_dense_step(live, trace_step, lookahead, covering);
            }
        }
        // The step plan names the cover every rank launches. The local policy
        // only fills in when no plan was installed (the single path) or when
        // the row set is a dense group of a wide partition (never a full-wave
        // cover); a divergent cost table therefore cannot choose a different
        // width on one rank.
        let sizes = if local_cover {
            decode_graph_groups_with(
                &self.contracts.model,
                live.len(),
                self.decode_wave,
                &self.decode_exclude,
            )
        } else {
            self.planned_groups(live).unwrap_or_else(|| {
                decode_graph_groups_with(
                    &self.contracts.model,
                    live.len(),
                    self.decode_wave,
                    &self.decode_exclude,
                )
            })
        };
        if self.decode_wave.padded() {
            let Some(&width) = sizes.first() else {
                if decode_widths(&self.contracts.model)
                    .iter()
                    .any(|width| *width >= live.len())
                {
                    anyhow::bail!(
                        "every captured decode width covering {} live rows is excluded; \
                         clear --decode-exclude-widths or lower the wave width",
                        live.len()
                    );
                }
                anyhow::bail!(
                    "no captured decode width covers {} live rows; \
                     lower --max-batch or the wave width",
                    live.len()
                );
            };
            // Both padded policies always choose exactly one covering launch;
            // pass that width so a wider graph is not re-selected by live count.
            return self.decode_dense_step(live, trace_step, lookahead, Some(width));
        }
        if sizes.len() <= 1 {
            return self.decode_dense_step(live, trace_step, lookahead, None);
        }
        let launches: Vec<crate::decode_cover::CoverLaunch> = sizes
            .iter()
            .map(|&width| crate::decode_cover::CoverLaunch { width, live: width })
            .collect();
        self.decode_dense_groups(live, &launches, trace_step)
    }

    /// One `decode1` launch per live lane, in descending physical slot order.
    ///
    /// Each lane is staged as if it were the only request in the wave: its own
    /// `slot` fills `row_slot_ids[0]`, and its own `state_slot` and page table
    /// are written at compact row 0 (`request_state_rows[0]`,
    /// `page_tables[0]`). The signed one-row graph addresses those buffers at
    /// row 0, whatever the lane's physical slot is, so staging the blocks at
    /// the physical slot makes every lane read the previously launched lane's
    /// state. The lanes are launched one after another on the serving stream;
    /// "fan-out" is the wave admitting several lanes, not several CUDA streams.
    pub(crate) fn decode_dense_fanout(
        &mut self,
        live: &mut Vec<Live>,
        trace_step: i64,
    ) -> Result<Vec<Live>> {
        let order = fanout_order(&live.iter().map(|lane| lane.slot).collect::<Vec<_>>());
        let mut lanes: Vec<Option<Live>> = std::mem::take(live).into_iter().map(Some).collect();
        let mut done = Vec::new();
        for index in order {
            let Some(lane) = lanes[index].take() else {
                continue;
            };
            let mut one = vec![lane];
            match self.decode_dense_step(&mut one, trace_step, false, None) {
                Ok(finished) => {
                    done.extend(finished);
                    if let Some(survivor) = one.pop() {
                        lanes[index] = Some(survivor);
                    }
                }
                Err(error) => {
                    // A failed lane must go back with every unprocessed sibling
                    // and every lane this step already finished: the wave abort
                    // answers each client and releases each lease/pin.
                    if let Some(failed) = one.pop() {
                        lanes[index] = Some(failed);
                    }
                    let mut restored: Vec<Live> = lanes.into_iter().flatten().collect();
                    restored.extend(done);
                    *live = restored;
                    return Err(error);
                }
            }
        }
        *live = lanes.into_iter().flatten().collect();
        Ok(done)
    }

    /// The decode step used by the wave driver. On failure, drain every launch
    /// this step left on the serving stream before `decode_or_abandon` returns
    /// the lanes' leases (H2): a `?` inside the drain skips its own cleanup and
    /// the prefetch/then-current launch may still write the pages.
    pub(crate) fn decode_step_and_fence(
        &mut self,
        live: &mut Vec<Live>,
        trace_step: i64,
    ) -> Result<Vec<Live>> {
        // The world round's record starts before the step can move or finish a
        // lane; its per-lane rows are filled by the commit seams below.
        self.acct(RoundSpan::Ready);
        self.begin_world_round(live, trace_step);
        // A step that follows a boundary plan can take a decode launch (and,
        // on a prefetched stream, a drain) before the next boundary. Publish
        // liveness before the launch: a peer waiting for this rank's next
        // report must not read the launch as a dead rank.
        self.note_plan_progress();
        let outcome = self.decode_step(live, trace_step);
        self.acct(RoundSpan::Settle);
        // The line closes before the failure fences: they drain a launch the
        // failed step left on the stream, which is not this round's span.
        self.finish_world_round(outcome.is_ok());
        match outcome {
            Ok(done) => Ok(done),
            Err(error) => {
                // Every fence in one: the dense inflight, a queued
                // speculative round with the round it was launched behind
                // (both waited on, both records dropped, the delivery
                // aborted).
                self.fence_all_inflight();
                if !shutdown::requested() {
                    if let Err(sync) = self.sync_serving_stream_at(
                        "launch fence drain",
                        super::stall::RoundShape::default(),
                    ) {
                        serve_err!(
                            "[  warn  ] decode abort could not drain the serving stream: \
                             {sync:#}"
                        );
                        self.context_dead = true;
                    }
                }
                // Any launch this failed step left armed (including one that
                // never reached the prefetch) belongs to the abandoned wave.
                // Clear its ticket now; no later `finish` will consume it.
                self.abort_engram();
                Err(error)
            }
        }
    }
}

impl Serving {
    /// The page count a live lane's next launch can touch.
    ///
    /// A dense lane keeps the pre-#567 horizon exactly
    /// (`ids.len() + steps + 1`): it publishes at most one token per step, so
    /// `steps` already names the position of the token the next launch writes.
    /// (`generated` runs one ahead of `steps` in production because the
    /// admission token is committed during prefill; funding it too takes one
    /// extra page per dense lane and stops `pooled_lane_grows_page` refusing
    /// the successor prefetch at a page boundary.)
    ///
    /// A speculative lane needs both terms. `steps` advances once per **round**
    /// while one round commits up to the catalogue width, so only `generated`
    /// names the committed token position; `reserved` is the width the next
    /// launch may occupy past it: the catalogue's widest captured round
    /// (`max_width`, drafts included). Funding only `steps + 1` left the round's
    /// page-table tail `-1`, which the device reads as page 0 or refuses
    /// (`docs/188`). The draft view adds no second term: `draft_page_tables` is
    /// this same id list at `page_offset = 1`.
    pub(crate) fn lane_pages_needed(&self, lane: &Live) -> usize {
        self.lane_pages_needed_for(lane, 1)
    }

    /// [`Self::lane_pages_needed`] for a horizon of `steps` decode steps.
    ///
    /// A dense lane advances one token per step; a speculative lane may advance
    /// its catalogue width per round, the same `reserved` term the single-step
    /// horizon uses. The lone-lane successor pre-fund uses a two-step horizon.
    pub(crate) fn lane_pages_needed_for(&self, lane: &Live, steps: u64) -> usize {
        let committed = lane_committed(lane);
        let reserved = if lane.mtp.is_some() {
            self.mtp_catalog
                .as_ref()
                .map_or(1, |catalog| catalog.max_width())
                .max(
                    self.narrow_mtp_catalog
                        .as_ref()
                        .map_or(1, |catalog| catalog.max_width()),
                )
                .max(
                    self.cp_decode_mtp_catalog
                        .as_ref()
                        .map_or(1, |catalog| catalog.max_width()),
                )
        } else {
            1
        };
        let steps = usize::try_from(steps.max(1)).unwrap_or(usize::MAX);
        let horizon = committed.saturating_add(reserved.saturating_mul(steps.saturating_sub(1)));
        pages_through(
            self.page_tokens,
            lane.ids
                .len()
                .saturating_add(horizon)
                .saturating_add(reserved),
        )
    }

    /// Whether the package declares the sampler's `-1` publication sentinel.
    pub(crate) fn pending_sentinel_declared(&self) -> bool {
        self.load_plan()
            .buffers
            .iter()
            .any(|buffer| buffer.name == "request_pending_token")
    }

    /// Whether planned decode page growth funds this lane.
    ///
    /// A lane the plan will retire for a client event or a local failure, and
    /// a lane whose sampler left the `-1` sentinel, does not decode this
    /// boundary. A client-gone lane is done, except one a pending window plan
    /// holds ([`Self::hold_window_hangup`]): that lane may still launch with
    /// its peers at this boundary, so it is funded exactly as they fund it.
    pub(crate) fn decode_lane_fundable(lane: &Live, settled_sentinel: bool) -> bool {
        if lane.pool_lease.is_none() || lane.done || lane.stopped || lane.failure.is_some() {
            return false;
        }
        !(settled_sentinel && lane.pending < 0)
    }

    /// Grow every pooled lane whose next token crossed a page boundary.
    ///
    /// This is the single-request arm (completions, media, towers, deferred
    /// rows), which has no step plan. A batched wave grows at its boundary in
    /// [`Self::grow_planned_decode_pages`] so the set of lanes to end is a
    /// world decision; by the time this hook runs there, every planned lane
    /// already owns its page and `missing` is zero.
    ///
    /// Admission reserved the prompt plus one page of answer; decoding grows in
    /// whole pages at boundaries, so a lane asks for
    /// `lane_pages_needed(lane) - pages.len()` pages here. The appended ids
    /// extend the lane's `page_table` row, which `launch_dense_step` stages from
    /// `pages` at the next launch. A lane the pool cannot fund (after
    /// idle-prefix eviction) ends at length and is returned to the caller; its
    /// siblings keep decoding.
    pub(crate) fn grow_decode_pages(&mut self, live: &mut Vec<Live>) -> Vec<Live> {
        let mut ended = Vec::new();
        if self.kv_pool.is_none() {
            return ended;
        }
        let mut index = 0;
        while index < live.len() {
            let lane = &live[index];
            if lane.pool_lease.is_none()
                || lane.done
                || lane.stopped
                || lane.host_return_pending()
                || lane.sharded_kv_active
            {
                index += 1;
                continue;
            }
            let consumed = lane.ids.len().saturating_add(lane_committed(lane));
            let target = self.lane_pages_needed(lane);
            let missing = target.saturating_sub(lane.pages.len());
            if missing == 0 {
                index += 1;
                continue;
            }
            self.evict_idle_prefixes_until(missing);
            let last_page = live[index]
                .pages
                .last()
                .and_then(|&id| u64::try_from(id).ok());
            let grown = self
                .kv_pool
                .as_ref()
                .expect("pooled decode has a pool")
                .lease_after(last_page, missing);
            if let Ok(mut lease) = grown {
                self.clear_lease_pages(&mut lease);
                let ids: Vec<i32> = lease.pages().iter().map(|page| *page as i32).collect();
                let slot = live[index].slot;
                let appended = live[index]
                    .pool_lease
                    .as_mut()
                    .map(|pool_lease| pool_lease.append(&mut lease));
                match appended {
                    Some(Ok(())) => {
                        live[index].pages.extend_from_slice(&ids);
                        index += 1;
                        continue;
                    }
                    Some(Err(error)) => {
                        serve_err!(
                            "[  warn  ] KV pool. lane slot {slot} could not grow its \
                             lease: {error}"
                        );
                    }
                    None => {}
                }
            }
            // A refused lease and a refused append both end this lane; the
            // freshly leased tail (if any) drops and returns its pages.
            let mut lane = live.remove(index);
            lane.done = true;
            lane.stopped = false;
            lane.finish_detail = Some("kv_pool_pages_exhausted");
            serve_err!(
                "[  warn  ] KV pool. lane slot {} ends at length: no free page for token {} \
                 (pool {} pages)",
                lane.slot,
                consumed.saturating_add(1),
                self.kv_pool.as_ref().map_or(0, |pool| pool.capacity())
            );
            ended.push(lane);
        }
        ended
    }

    /// Lease `missing` fresh pages into `lane`'s growable pool lease and
    /// extend the frame's page row by the appended suffix. The ordinary
    /// boundary growth and the lone C1 successor pre-fund share this path, so
    /// the page hygiene exists once. `false` means the pool refused the lease
    /// or the append failed; the caller decides whether that retires the lane.
    pub(crate) fn grow_pooled_lane_lease(&mut self, lane: &mut Live, missing: usize) -> bool {
        let slot = lane.slot;
        let Some(pool) = self.kv_pool.as_ref() else {
            return false;
        };
        let last_page = lane.pages.last().and_then(|&id| u64::try_from(id).ok());
        let Ok(mut lease) = pool.lease_after(last_page, missing) else {
            return false;
        };
        self.clear_lease_pages(&mut lease);
        let Some(owner) = lane.pool_lease.as_mut() else {
            return false;
        };
        // A restored prefix can be in the frame row but owned by another lease.
        let before = owner.len();
        if let Err(error) = owner.append(&mut lease) {
            serve_err!("[  warn  ] KV pool. lane slot {slot} could not grow its lease: {error}");
            return false;
        }
        lane.pages
            .extend(owner.pages()[before..].iter().map(|&page| page as i32));
        true
    }

    /// Lease the pages every live pooled lane needs before the step plan.
    ///
    /// Returns the slots this rank cannot fund after idle-prefix eviction. The
    /// caller reports them in its [`crate::launch_plan::LaneReport`]; the plan
    /// ends those lanes on **every** rank at this boundary
    /// ([`crate::launch_plan::RetireReason::PoolExhausted`]). The successful
    /// leases are appended here, so the page-table row the step launches is
    /// already complete on every rank the plan keeps.
    ///
    /// The eviction runs with `self.cached` live, which is why growth belongs
    /// at this seam: inside `decode_step` the cache is moved out for the
    /// wave-abandon path, so a growth-time eviction there could never take an
    /// entry. Lanes that will settle before the step (the sampler's `-1`
    /// sentinel), and lanes the plan will retire for a client event or a local
    /// failure, are skipped: growing them would evict idle prefixes no launch
    /// needs.
    ///
    /// The target is [`Self::lane_pages_needed`]: the prompt plus the committed
    /// position plus the width the next launch may occupy. A dense lane occupies
    /// one token per step and keeps its pre-#567 horizon; a speculative lane
    /// reserves the catalogue's widest captured round, because `steps` counts
    /// rounds while one round commits up to `max_width` tokens (#567 review,
    /// docs/442 §4.3). The dense successor prefetch is still funded by refusal
    /// instead: `dense_lookahead_refusal` keeps the serial order at the boundary
    /// whose successor would need a page this hook has not grown
    /// (`pooled_lane_grows_page`), so no launch stages a short row and this
    /// hook does not have to grow a page early.
    pub(crate) fn grow_planned_decode_pages(
        &mut self,
        live: &mut [Live],
    ) -> std::collections::BTreeSet<i64> {
        let mut exhausted = std::collections::BTreeSet::new();
        if self.kv_pool.is_none() {
            return exhausted;
        }
        // Page growth happens after the world's decode boundary and before
        // the step plan. A wave that needs idle-prefix eviction is doing real
        // work while its peers wait for the report, so publish it here.
        self.note_plan_progress();
        // A lane whose sampler left `-1` settles at `decode_step`; a package
        // without `request_pending_token` does not use that sentinel.
        let settled_sentinel = self.pending_sentinel_declared();
        let mut needs: Vec<(usize, usize)> = Vec::new();
        for (index, lane) in live.iter().enumerate() {
            if !Self::decode_lane_fundable(lane, settled_sentinel) {
                continue;
            }
            let target = self.lane_pages_needed(lane);
            let missing = target.saturating_sub(lane.pages.len());
            if missing > 0 {
                needs.push((index, missing));
            }
        }
        if needs.is_empty() {
            return exhausted;
        }
        let wanted = needs
            .iter()
            .fold(0usize, |sum, &(_, missing)| sum.saturating_add(missing));
        // Reclaim unpinned VRAM `peer_block_cache` ahead of `HostVmm` spill on
        // Two-Tier VMM pools, then evict idle prefixes only if total free pages
        // still cannot fund `wanted`.
        self.ensure_live_kv_headroom(wanted);
        for (index, missing) in needs {
            let slot = live[index].slot;
            if !self.grow_pooled_lane_lease(&mut live[index], missing) {
                exhausted.insert(slot);
            }
        }
        // SIM4: a configured replay can report one live lane as unfundable by
        // this rank's pool. The plan retires it on every rank as usual.
        #[cfg(test)]
        crate::serve::sim4::maybe_force_pool_exhausted(&mut exhausted, live);
        exhausted
    }
}

/// Put a replayed decode step's lanes back into `live` before returning its
/// error.
///
/// [`Serving::decode_replay_step`] moves the whole wave into slot options so
/// it can run one planned group at a time. A failure must restore every lane
/// it moved - the in-flight group and the untouched siblings - because the
/// wave abort (`decode_or_abandon` -> `abandon_wave`) is what answers each
/// client and returns its page lease, prefix ticket and snapshot reservation.
/// The production fanout path ([`Serving::decode_dense_fanout`]) restores the
/// same set for the same reason.
#[cfg(test)]
fn restore_replay_group(
    slots: &mut [Option<Live>],
    indices: &[usize],
    group: Vec<Live>,
    done: Vec<Live>,
    live: &mut Vec<Live>,
) {
    for (index, lane) in indices.iter().copied().zip(group) {
        slots[index] = Some(lane);
    }
    let mut restored: Vec<Live> = slots.iter_mut().filter_map(Option::take).collect();
    // A lane this same step already finished is still the wave's: its client
    // has not been answered and its admission has not been released.
    restored.extend(done);
    *live = restored;
}
