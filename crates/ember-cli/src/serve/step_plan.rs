//! Cover/plan report/submit, retirement, restore/demote and begin/vote wave; moved out of `serve.rs` unchanged (wave 0).
use super::*;

thread_local! {
    /// Reusable per-thread scratch buffer for collecting and sorting physical
    /// lane slots across `wave_fingerprint`, `build_planned_cover`,
    /// `dense_single_cover_width`, and `planned_cover_launches`. Eliminates
    /// per-step heap allocations for arbitrary cohort widths (`C64..C2048+`)
    /// with zero `unsafe` and zero stack zero-fill.
    static SLOT_SCRATCH: std::cell::RefCell<Vec<i64>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn fill_lane_slots(buf: &mut Vec<i64>, lives: &[Live], joining: &[Live], sort: bool) {
    buf.clear();
    let total = lives.len().saturating_add(joining.len());
    if buf.capacity() < total {
        buf.reserve(total - buf.len());
    }
    let mut sorted = true;
    let mut prev = i64::MIN;
    for lane in lives {
        let s = lane.slot;
        if !buf.is_empty() && s < prev {
            sorted = false;
        }
        prev = s;
        buf.push(s);
    }
    for lane in joining {
        let s = lane.slot;
        if !buf.is_empty() && s < prev {
            sorted = false;
        }
        prev = s;
        buf.push(s);
    }
    if sort && !sorted {
        buf.sort_unstable();
    }
}

fn with_lane_slots<R>(
    lives: &[Live],
    joining: &[Live],
    sort: bool,
    f: impl FnOnce(&[i64]) -> R,
) -> R {
    const INLINE_SMALL: usize = 32;
    let total = lives.len().saturating_add(joining.len());
    if total <= INLINE_SMALL {
        let mut stack = [0i64; INLINE_SMALL];
        let mut len = 0usize;
        let mut sorted = true;
        let mut prev = i64::MIN;
        for lane in lives {
            let s = lane.slot;
            if len > 0 && s < prev {
                sorted = false;
            }
            prev = s;
            stack[len] = s;
            len += 1;
        }
        for lane in joining {
            let s = lane.slot;
            if len > 0 && s < prev {
                sorted = false;
            }
            prev = s;
            stack[len] = s;
            len += 1;
        }
        if sort && !sorted {
            stack[..len].sort_unstable();
        }
        return f(&stack[..len]);
    }
    SLOT_SCRATCH.with(|cell| {
        if let Ok(mut buf) = cell.try_borrow_mut() {
            fill_lane_slots(&mut buf, lives, joining, sort);
            f(&buf)
        } else {
            let mut buf = Vec::new();
            fill_lane_slots(&mut buf, lives, joining, sort);
            f(&buf)
        }
    })
}

/// Whether `live` is strictly ascending in physical slot order, matches the
/// concatenation of `cover`'s non-empty, width-valid groups in exact order,
/// and also equals `plan_slots` slice-for-slice.
fn exact_cover_matches_live_and_slots(
    cover: &[crate::launch_plan::CoverGroup],
    live: &[Live],
    plan_slots: &[i64],
) -> bool {
    if cover.is_empty() || plan_slots.len() != live.len() {
        return false;
    }
    let mut pos = 0usize;
    let mut prev = i64::MIN;
    for group in cover {
        let g = group.slots.as_slice();
        let end = pos.saturating_add(g.len());
        if g.is_empty() || group.width < g.len() || end > live.len() || &plan_slots[pos..end] != g {
            return false;
        }
        for (&planned, lane) in g.iter().zip(&live[pos..end]) {
            let s = lane.slot;
            if s != planned || (pos > 0 && s <= prev) {
                return false;
            }
            prev = s;
            pos += 1;
        }
    }
    pos == live.len()
}

/// Whether `live` is strictly ascending in physical slot order and matches the
/// concatenation of `cover`'s non-empty, width-valid groups in exact order.
fn exact_cover_matches_live(cover: &[crate::launch_plan::CoverGroup], live: &[Live]) -> bool {
    if cover.is_empty() {
        return false;
    }
    let mut pos = 0usize;
    let mut prev = i64::MIN;
    for group in cover {
        let g = group.slots.as_slice();
        if g.is_empty() || group.width < g.len() || pos.saturating_add(g.len()) > live.len() {
            return false;
        }
        for (&planned, lane) in g.iter().zip(&live[pos..pos + g.len()]) {
            let s = lane.slot;
            if s != planned || (pos > 0 && s <= prev) {
                return false;
            }
            prev = s;
            pos += 1;
        }
    }
    pos == live.len()
}

/// Whether `lives` followed by `joining` matches `expected` slot-for-slot,
/// requiring non-decreasing slot order when `require_sorted` is set.
fn direct_slots_match(
    lives: &[Live],
    joining: &[Live],
    expected: &[i64],
    require_sorted: bool,
) -> bool {
    if lives.len().saturating_add(joining.len()) != expected.len() {
        return false;
    }
    let mut prev = i64::MIN;
    let mut first = true;
    for (&exp, lane) in expected.iter().zip(lives.iter().chain(joining)) {
        let s = lane.slot;
        if s != exp || (require_sorted && !first && s < prev) {
            return false;
        }
        prev = s;
        first = false;
    }
    true
}

/// Whether `prev` (a previously published `DenseFallbackPolicy` with
/// `require_arm_window == true` and `measured_spec_rate == rate`) matches all
/// fields of `cur` so its `Arc` can be reused without cloning.
fn dense_fallback_policy_matches_priced(
    cur: &crate::mtp_serve::DenseFallbackPolicy,
    prev: &crate::mtp_serve::DenseFallbackPolicy,
    rate: Option<f32>,
) -> bool {
    let crate::mtp_serve::DenseFallbackPolicy {
        spec,
        dense,
        dense_seeded,
        margin,
        measured_spec_rate: _,
        require_arm_window: _,
        probe_interval,
        requests_since_probe,
        dense_skips,
        cohort_mask_limit,
        wide_cohort,
        c4_policy,
    } = cur;
    prev.require_arm_window
        && prev.measured_spec_rate == rate
        && prev.dense_seeded == *dense_seeded
        && prev.margin == *margin
        && prev.probe_interval == *probe_interval
        && prev.requests_since_probe == *requests_since_probe
        && prev.dense_skips == *dense_skips
        && prev.cohort_mask_limit == *cohort_mask_limit
        && prev.wide_cohort == *wide_cohort
        && prev.c4_policy == *c4_policy
        && prev.spec == *spec
        && prev.dense == *dense
}

/// The next step's plan, submitted while the current speculative round is on
/// the device.
///
/// The host-boundary redesign runs the board rendezvous and the plan decision
/// in the round's own device window. That is legal because the report the plan
/// decides from is boundary state, not the round's outcome: lane membership,
/// pages, prefixes and arms are fixed before the launch, while the timing
/// tables and acceptance are allowed to lag one round. The plan is installed
/// when it is prepared so the successor's own round plan reads the installed
/// world tables; the next boundary consumes it without a second rendezvous.
///
/// The record is kept only while the facts it was decided from still hold.
/// [`Serving::submit_step_plan`] uses it when the step, generation, live slots
/// and page-exhaustion set match, and otherwise drops it and submits a fresh
/// board round. A dropped projection costs one plan, never a different plan:
/// the board key it consumed was read by every rank at prepare time, so the
/// next key is the next step on every rank. If a rank cannot reach the
/// prepare, it also does not consume that key; the world then asks for
/// different keys and the board aborts the wave typed rather than pairing two
/// cohorts. The path fails closed; it does not fall back to a local plan.
pub(crate) struct PreparedStepPlan {
    pub(crate) plan: std::sync::Arc<crate::launch_plan::StepPlan>,
    pub(crate) step: u64,
    pub(crate) generation: u64,
    /// Live physical slots, in admission order, that the report priced.
    pub(crate) slots: Vec<i64>,
    /// The page-exhaustion decision the report carried.
    pub(crate) pool_exhausted: std::collections::BTreeSet<i64>,
    /// `Some` when the wide round's device window agreed this plan. Such a
    /// plan was **not** installed when it was decided; the boundary installs
    /// it only if it is usable.
    pub(crate) window: Option<WindowBoard>,
}

/// The window board that agreed a wide round's successor plan: its wall time
/// and its rendezvous split. The boundary that uses the plan reports them as
/// the board that decided its round.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct WindowBoard {
    pub(crate) plan_us: u64,
    pub(crate) wait_us: u64,
    pub(crate) wake_us: u64,
}

impl Serving {
    /// The package's decode graph for this many lanes: the smallest declared
    /// `decodeN` with `N >= lanes`, else the largest. A `decode1` walk bakes one
    /// lane; running it with `live_rows > 1` leaves every lane after the first
    /// uncomputed, which showed up as a lane repeating its first token.
    pub(crate) fn decode_graph_for(&self, lanes: usize) -> Option<String> {
        decode_graph_for(&self.contracts.model, lanes)
    }

    /// The graph a prefetched dense step launches. A padded policy uses the
    /// covering width from [`padded_launch_graph`], which ignores
    /// `--decode-exclude-widths`; the cover prefetches its single-launch cover
    /// (a decomposition has no one graph to enqueue ahead of the step, so the
    /// prefetch is skipped); every other wave uses the exact-lane lookup.
    pub(crate) fn dense_prelaunch_graph(&self, lanes: usize) -> Option<String> {
        if self.decode_wave.cover() {
            let one = self.cover_plan(lanes).single()?;
            return decode_graph_for(&self.contracts.model, one.width);
        }
        if !self.decode_wave.padded() {
            return self.decode_graph_for(lanes);
        }
        padded_launch_graph(
            &self.contracts.model,
            lanes,
            self.decode_wave,
            &self.decode_exclude,
        )
    }

    /// Stack-first cover plan for `lanes` live rows from the current cost table.
    pub(crate) fn cover_plan(&self, lanes: usize) -> crate::decode_cover::CoverPlan {
        cover_plan_with(
            &self.contracts.model,
            lanes,
            &self.decode_exclude,
            &self.decode_costs,
        )
    }

    /// The cover launches for `lanes` live rows from the current cost table.
    pub(crate) fn cover_launches(&self, lanes: usize) -> Vec<crate::decode_cover::CoverLaunch> {
        self.cover_plan(lanes).into_vec()
    }

    /// The world gate's batch fingerprint for `lives` live rows.
    ///
    /// It carries the facts the launch plan depends on: the total lane count,
    /// the dense launch group list the package's `decodeN` ladder selects, and
    /// the physical request slots the wave stages. Two ranks that admit 32 and
    /// 31 lanes therefore compute different fingerprints even when both are
    /// legal batches, and two ranks that hold the same *count* over different
    /// slots (one lane replaced by another) are different shapes too — the
    /// slot set is what decides which request row a launch writes, not the
    /// lane count.
    pub(crate) fn wave_fingerprint(&self, lives: &[Live]) -> Result<BatchFingerprint> {
        let lanes = lives.len();
        // Zero-copy fast path for steady `DecodeWave::Cover` waves: when
        // `lives` matches the installed plan's strictly-ascending cover and
        // `plan.lanes` slice in exact order, hash `plan.lanes` directly without
        // copying slots into scratch memory or re-running `visit_cover_launches`.
        if self.decode_wave.cover() {
            if let Some(plan) = self.current_plan.as_ref() {
                let plan_slots = plan.lanes.as_slice();
                if exact_cover_matches_live_and_slots(plan.cover.as_slice(), lives, plan_slots) {
                    let mut hasher = ember_cuda::BatchGroupHasher::new();
                    for group in plan.cover.as_slice() {
                        hasher.push(group.width);
                    }
                    if hasher.count() > 0 {
                        return Ok(hasher.finish_with_slots(lanes, plan_slots));
                    }
                }
            }
        }
        with_lane_slots(lives, &[], true, |slots| {
            // A per-lane wave launches `decode1` once per lane; vote that shape so
            // the gate compares the plan the rank will actually run, not the
            // `decodeN` ladder the batched arm would have used.
            if self.decode_wave.per_lane() {
                let mut hasher = ember_cuda::BatchGroupHasher::new();
                for _ in 0..lanes {
                    hasher.push(1);
                }
                return Ok(hasher.finish_with_slots(lanes, slots));
            }

            if self.decode_wave.cover() {
                if let Some(plan) = self.current_plan.as_ref() {
                    let mut hasher = ember_cuda::BatchGroupHasher::new();
                    plan.visit_cover_launches(slots, |launch| hasher.push(launch.width))?;
                    if hasher.count() > 0 {
                        return Ok(hasher.finish_with_slots(lanes, slots));
                    }
                }
                // Only a boot with no step plan prices here: the admission vote
                // before the first plan of a wave, and a single-path request. The
                // table is the seed table, so this vote is a boot-time constant on
                // every rank.
                let plan = self.cover_plan(lanes);
                let mut hasher = ember_cuda::BatchGroupHasher::new();
                for launch in plan.as_slice() {
                    hasher.push(launch.width);
                }
                return Ok(hasher.finish_with_slots(lanes, slots));
            }

            if let Some(plan) = self.current_plan.as_ref() {
                if !plan.cover.is_empty() {
                    if self.decode_wave.padded() {
                        if plan.cover.len() == 1 {
                            return Ok(BatchFingerprint::new_with_slots(
                                lanes,
                                &[plan.cover[0].width],
                                slots,
                            ));
                        }
                    } else if plan.cover.iter().map(|g| g.width).sum::<usize>() == lanes {
                        let mut hasher = ember_cuda::BatchGroupHasher::new();
                        for group in &plan.cover {
                            hasher.push(group.width);
                        }
                        return Ok(hasher.finish_with_slots(lanes, slots));
                    }
                }
            }

            let groups = decode_graph_groups_buf(
                &self.contracts.model,
                lanes,
                self.decode_wave,
                &self.decode_exclude,
            );
            Ok(BatchFingerprint::new_with_slots(
                lanes,
                groups.as_slice(),
                slots,
            ))
        })
    }

    /// Whether this rank owns the timing-derived inputs of a step.
    ///
    /// Dense/speculative costs and acceptance are measured from launches, and
    /// a launch's wall time is rank-local. Only rank 0 observes; every rank
    /// receives the leader's table in the step plan (`docs/400`).
    pub(crate) fn is_leader(&self) -> bool {
        self.rank == 0
    }

    /// The cover this rank would launch for `lives` (plus the joining lanes a
    /// cover must also name), as the plan's groups. Empty for `serial`/`per-lane`,
    /// where each lane is its own launch and the policy is boot-wide.
    ///
    /// `cover` names widths *and* rows: one padded group per launch the cost
    /// table chose, so a `decode16` over 5 live rows reports `width 16` with 5
    /// slots and a decomposition reports its exact groups. A joining lane can
    /// finish its prefill inside this boundary and take part in the decode; it
    /// is in the report's lane set, so the cover names it too and the plan does
    /// not have to fall back to a rank-local shape for it. `plan_cover` keeps
    /// the leader's list after the lane/retire decision, and
    /// `StepPlan::cover_launches` is what the decode path stages — a follower's
    /// local table never decides a gated launch.
    #[cfg(test)]
    pub(crate) fn planned_cover(
        &self,
        lives: &[Live],
        joining: &[Live],
    ) -> crate::launch_plan::SharedSlice<crate::launch_plan::CoverGroup> {
        self.build_planned_cover(lives, joining, None, None)
    }

    fn planned_cover_with_reused(
        &mut self,
        lives: &[Live],
        joining: &[Live],
        reused_cover: Option<crate::decode_cover::CoverPlan>,
    ) -> crate::launch_plan::SharedSlice<crate::launch_plan::CoverGroup> {
        let mut cache = self.cached_single_cover.take();
        let result = self.build_planned_cover(lives, joining, reused_cover, Some(&mut cache));
        self.cached_single_cover = cache;
        result
    }

    fn build_planned_cover(
        &self,
        lives: &[Live],
        joining: &[Live],
        reused_cover: Option<crate::decode_cover::CoverPlan>,
        mut single_cache: Option<
            &mut Option<(
                usize,
                crate::launch_plan::SharedSlice<crate::launch_plan::CoverGroup>,
            )>,
        >,
    ) -> crate::launch_plan::SharedSlice<crate::launch_plan::CoverGroup> {
        use crate::launch_plan::{CoverGroup, SharedSlice};
        if lives.is_empty() && joining.is_empty()
            || !matches!(
                self.decode_wave,
                DecodeWave::Batched | DecodeWave::Padded | DecodeWave::Cover
            )
        {
            return SharedSlice::empty();
        }
        let include_joining = self.decode_wave.cover();
        let joining_slice: &[Live] = if include_joining { joining } else { &[] };
        let cap = lives.len() + joining_slice.len();
        let sort_slots = self.decode_wave.padded() || self.decode_wave.cover();
        let prev_cover = self.current_plan.as_ref().map(|p| &p.cover);

        let finish_single = |width: usize,
                             cache: &mut Option<&mut Option<(usize, SharedSlice<CoverGroup>)>>|
         -> SharedSlice<CoverGroup> {
            // Fast zero-copy check when `lives + joining_slice` already matches
            // the cached single-group slots in order.
            if let Some(Some((cached_width, cached_cover))) = cache.as_deref() {
                if *cached_width == width
                    && cached_cover.len() == 1
                    && direct_slots_match(
                        lives,
                        joining_slice,
                        cached_cover[0].slots.as_slice(),
                        sort_slots,
                    )
                {
                    return cached_cover.clone();
                }
            }
            with_lane_slots(lives, joining_slice, sort_slots, |slots| {
                if let Some(Some((cached_width, cached_cover))) = cache.as_deref() {
                    if *cached_width == width
                        && cached_cover.len() == 1
                        && cached_cover[0].slots.as_slice() == slots
                    {
                        return cached_cover.clone();
                    }
                }
                let cover = SharedSlice::from([CoverGroup {
                    slots: SharedSlice::from(slots),
                    width,
                }]);
                if let Some(slot) = cache.as_deref_mut() {
                    *slot = Some((width, cover.clone()));
                }
                cover
            })
        };

        if self.decode_wave.cover() {
            let plan = reused_cover.unwrap_or_else(|| self.cover_plan(cap));
            if let Some(one) = plan.single() {
                return if one.live == cap {
                    finish_single(one.width, &mut single_cache)
                } else {
                    SharedSlice::empty()
                };
            }
            let launches = plan.as_slice();
            if launches.iter().map(|launch| launch.live).sum::<usize>() != cap {
                return SharedSlice::empty();
            }
            // Reuse `current_plan.cover` on steady multi-group waves (C128..C2048)
            // to avoid allocating one `Arc<[i64]>` per group + `Arc<[CoverGroup]>`
            // on every step.
            if let Some(prev) = prev_cover.filter(|c| c.len() == launches.len()) {
                let mut offset = 0usize;
                let mut prev_slot = i64::MIN;
                let mut first = true;
                let mut direct_hit = true;
                if joining_slice.is_empty() {
                    'groups_live: for (group, launch) in prev.iter().zip(launches) {
                        let g = group.slots.as_slice();
                        let end = offset.saturating_add(g.len());
                        if group.width != launch.width
                            || g.len() != launch.live
                            || end > lives.len()
                        {
                            direct_hit = false;
                            break;
                        }
                        for (&exp, lane) in g.iter().zip(&lives[offset..end]) {
                            let s = lane.slot;
                            if s != exp || (!first && s < prev_slot) {
                                direct_hit = false;
                                break 'groups_live;
                            }
                            prev_slot = s;
                            first = false;
                        }
                        offset = end;
                    }
                } else {
                    'groups_join: for (group, launch) in prev.iter().zip(launches) {
                        if group.width != launch.width || group.slots.len() != launch.live {
                            direct_hit = false;
                            break;
                        }
                        for &exp in group.slots.as_slice() {
                            let s = if offset < lives.len() {
                                lives[offset].slot
                            } else {
                                joining_slice[offset - lives.len()].slot
                            };
                            if s != exp || (!first && s < prev_slot) {
                                direct_hit = false;
                                break 'groups_join;
                            }
                            prev_slot = s;
                            first = false;
                            offset += 1;
                        }
                    }
                }
                if direct_hit {
                    return prev.clone();
                }
            }
            return with_lane_slots(lives, joining_slice, true, |slots| {
                if let Some(prev) = prev_cover.filter(|c| c.len() == launches.len()) {
                    let mut start = 0usize;
                    let matches = prev.iter().zip(launches).all(|(group, launch)| {
                        let end = start.saturating_add(launch.live);
                        let ok = group.width == launch.width
                            && group.slots.as_slice() == &slots[start..end];
                        start = end;
                        ok
                    });
                    if matches {
                        return prev.clone();
                    }
                }
                let mut cover = Vec::with_capacity(launches.len());
                let mut start = 0usize;
                for launch in launches {
                    let end = start.saturating_add(launch.live);
                    cover.push(CoverGroup {
                        slots: SharedSlice::from(&slots[start..end]),
                        width: launch.width,
                    });
                    start = end;
                }
                SharedSlice::from(cover)
            });
        }
        let sizes = decode_graph_groups_buf(
            &self.contracts.model,
            lives.len(),
            self.decode_wave,
            &self.decode_exclude,
        );
        let sizes = sizes.as_slice();
        if self.decode_wave.padded() {
            let Some(&width) = sizes.first() else {
                return SharedSlice::empty();
            };
            return finish_single(width, &mut single_cache);
        }
        if let [only] = sizes {
            return if *only == cap {
                finish_single(*only, &mut single_cache)
            } else {
                SharedSlice::empty()
            };
        }
        if sizes.iter().sum::<usize>() != cap {
            return SharedSlice::empty();
        }
        with_lane_slots(lives, joining_slice, false, |slots| {
            if let Some(prev) = prev_cover.filter(|c| c.len() == sizes.len()) {
                let mut start = 0usize;
                let matches = prev.iter().zip(sizes).all(|(group, &width)| {
                    let end = start.saturating_add(width);
                    let ok = group.width == width && group.slots.as_slice() == &slots[start..end];
                    start = end;
                    ok
                });
                if matches {
                    return prev.clone();
                }
            }
            let mut cover = Vec::with_capacity(sizes.len());
            let mut start = 0usize;
            for &width in sizes {
                let end = start.saturating_add(width);
                cover.push(CoverGroup {
                    slots: SharedSlice::from(&slots[start..end]),
                    width,
                });
                start = end;
            }
            SharedSlice::from(cover)
        })
    }

    /// Build this rank's step report. Every field is either a world input the
    /// plan will AND/min, or a leader-only timing table.
    ///
    /// `prices_prefill` is true only for a report submitted **before** the
    /// prefills it prices (the wave start). A boundary report is submitted
    /// after its joiners' prefills, so it prices none.
    pub(crate) fn plan_report(
        &mut self,
        lives: &[Live],
        joining: &[Live],
        step: u64,
        prices_prefill: bool,
        pool_exhausted: &std::collections::BTreeSet<i64>,
    ) -> crate::launch_plan::StepReport {
        use crate::launch_plan::{LaneReport, StepReport};
        crate::planner_ledger::select::note_context(
            self.rank as u32,
            step as i64,
            self.generation as i64,
            0,
        );
        // plan_step reads timing inputs and `cover` only from reports[0]. In a
        // rank world that is rank 0; without a board even a nonzero external
        // rank submits a one-element slice and owns its local plan.
        let reports_prices = !self.world || self.is_leader();
        let has_exhausted = !pool_exhausted.is_empty();
        // A lane this rank cannot fund takes no successor launch and is not
        // prefetched: the plan ends it (on every rank) at this boundary.
        // Gate behind O(1) boot/session preconditions before collecting
        // eligible lanes (on stack up to 128 lanes), checking lane rules, or
        // scanning `model.graphs`.
        let mut reused_cover: Option<crate::decode_cover::CoverPlan> = None;
        let (prefetch_allowed, prefetch_graph) = if !lives.is_empty()
            && self.dense_lookahead_boot_possible()
        {
            const INLINE_ELIGIBLE: usize = 512;
            let mut stack = [std::mem::MaybeUninit::<&Live>::uninit(); INLINE_ELIGIBLE];
            let mut heap: Vec<&Live> = Vec::new();
            let eligible: &[&Live] = if lives.len() <= INLINE_ELIGIBLE {
                let mut len = 0usize;
                for lane in lives {
                    if dense_lane_survives_next(lane)
                        && (!has_exhausted || !pool_exhausted.contains(&lane.slot))
                    {
                        stack[len].write(lane);
                        len += 1;
                    }
                }
                // SAFETY: `len <= lives.len() <= INLINE_ELIGIBLE` and every
                // element in `0..len` was initialized via `MaybeUninit::write`.
                unsafe { std::slice::from_raw_parts(stack.as_ptr().cast::<&Live>(), len) }
            } else {
                heap.reserve(lives.len());
                for lane in lives {
                    if dense_lane_survives_next(lane)
                        && (!has_exhausted || !pool_exhausted.contains(&lane.slot))
                    {
                        heap.push(lane);
                    }
                }
                &heap
            };
            if !eligible.is_empty() && self.dense_lookahead_lanes_possible(eligible) {
                if self.decode_wave.cover() {
                    let cp = self.cover_plan(eligible.len());
                    let single_width = cp.single().map(|one| one.width);
                    if reports_prices && eligible.len() == lives.len() && joining.is_empty() {
                        reused_cover = Some(cp);
                    }
                    if let Some(width) = single_width {
                        if let Some(graph) = decode_graph_name_for(&self.contracts.model, width) {
                            if self.dense_lookahead_graph_possible(eligible.len(), graph, true) {
                                (true, Some(graph))
                            } else {
                                (false, None)
                            }
                        } else {
                            (false, None)
                        }
                    } else {
                        (false, None)
                    }
                } else {
                    let graph = if !self.decode_wave.padded() {
                        decode_graph_name_for(&self.contracts.model, eligible.len())
                    } else {
                        padded_launch_graph_name(
                            &self.contracts.model,
                            eligible.len(),
                            self.decode_wave,
                            &self.decode_exclude,
                        )
                    };
                    if let Some(graph) = graph {
                        if self.dense_lookahead_graph_possible(
                            eligible.len(),
                            graph,
                            self.decode_wave.padded(),
                        ) {
                            (true, Some(graph))
                        } else {
                            (false, None)
                        }
                    } else {
                        (false, None)
                    }
                }
            } else {
                (false, None)
            }
        } else {
            (false, None)
        };
        let prefetch_graph = prefetch_graph.map(|graph| {
            if let Some(cached) = &self.cached_prefetch_graph {
                if cached.as_ref() == graph {
                    return std::sync::Arc::clone(cached);
                }
            }
            let arc: std::sync::Arc<str> = std::sync::Arc::from(graph);
            self.cached_prefetch_graph = Some(std::sync::Arc::clone(&arc));
            arc
        });
        let arm_cohort = (lives.len() + joining.len()).max(1);
        // A report that prices a prefill chooses the arm those prefills run:
        // the leader's table, steered by the probe cadence. A report that
        // prices none is a decode step, and its aggregate arm is the floor of
        // the lanes' own arms. The per-lane truth is reported in each
        // `LaneReport`: `live.mtp` is the sidecar the lane's own prefill
        // installed, and the speculative rounds read the state block that
        // prefill wrote, so a dense-prefilled lane is `Dense` and a
        // spec-prefilled lane is `Speculative` even when a dense joiner makes
        // the cohort mixed (`docs/440` §0.3). No lane may inherit an arm from
        // the measured tables that its prefill did not write.
        // A cohort whose sampling the catalog's captured speculative sampler
        // cannot run is priced dense before the prefills are staged. Only a
        // prefill-pricing report scans the lanes; a decode step reads the
        // sidecars its prefills installed. A mixed cohort keeps the policy arm
        // for its compatible lanes and names the filtered lane dense in
        // `lane_arm`, so routing never penalises a speculative sibling.
        let all_prefills_filtered = prices_prefill
            && !lives.is_empty()
            && !lives
                .iter()
                .any(|lane| self.mtp_sampling_supported(&lane.sampling));
        let (arm, arm_reason) = if all_prefills_filtered {
            (
                Some(crate::mtp_serve::SpecArm::Dense),
                Some(crate::mtp_serve::ArmReason::NotEligible),
            )
        } else if prices_prefill && self.speculative_only() {
            // No dense arm exists to price or probe
            // (docs/design/mtp-only-packages.md).
            (
                Some(crate::mtp_serve::SpecArm::Speculative),
                Some(crate::mtp_serve::ArmReason::SpeculativeOnly),
            )
        } else if prices_prefill {
            match self.arm_for(arm_cohort).map(|(mut arm, mut reason)| {
                // Only a wave-start report precedes the prefills it prices, so
                // only it may charge the cadence; a follower never probes and
                // the leader's pick travels in the plan.
                if self.is_leader() {
                    if let Some(sample) = self.mtp_costs.take_probe(arm_cohort, arm) {
                        arm = sample;
                        reason = match sample {
                            crate::mtp_serve::SpecArm::Speculative => {
                                crate::mtp_serve::ArmReason::ProbeSpeculative
                            }
                            crate::mtp_serve::SpecArm::Dense => {
                                crate::mtp_serve::ArmReason::ProbeDense
                            }
                        };
                    }
                }
                (arm, reason)
            }) {
                Some((arm, reason)) => (Some(arm), Some(reason)),
                None => (None, None),
            }
        } else if self.mtp_catalog.is_some() {
            // The decode lanes were already prefilled. Their sidecars are the
            // one fact that says which arm their state block was written for;
            // the measured tables price a *future* prefill, not this step.
            // `Dense` unless the step is one lone sidecar lane.
            let speculative = wave_runs_spec(lives);
            (
                Some(if speculative {
                    crate::mtp_serve::SpecArm::Speculative
                } else {
                    crate::mtp_serve::SpecArm::Dense
                }),
                Some(crate::mtp_serve::ArmReason::Prefilled),
            )
        } else {
            (None, None)
        };
        // What each lane's own launch will run. A report that prices a prefill
        // says what arm those prefills take; a decode report reads the sidecar
        // its prefill installed, and a joining lane has already been prefilled
        // when its boundary report is submitted, so its sidecar is the fact.
        let lane_arm = |lane: &Live| {
            if self.mtp_catalog.is_none() {
                None
            } else if prices_prefill {
                // A prefill-pricing report names each lane's own arm: the
                // catalog sampler-filtered lane is staged dense even when the
                // rest of the cohort is speculative.
                if arm == Some(crate::mtp_serve::SpecArm::Speculative)
                    && !self.mtp_sampling_supported(&lane.sampling)
                {
                    Some(crate::mtp_serve::SpecArm::Dense)
                } else {
                    arm
                }
            } else {
                // A staged MTP ladder was selected through the speculative
                // branch of `prefill_stage_ladder`; its sidecar is installed
                // when the last rung runs. Reporting it dense here would let a
                // restored join's first decode step inherit the dense floor
                // and never launch a speculative round. `state_arm` keeps the
                // prefill fact after `demote_dense_wave` drops the sidecar for
                // the decode arm: the lane runs dense but its state block is
                // still the speculative prefill's.
                Some(
                    if lane.mtp.is_some()
                        || lane.mtp_prefill.is_some()
                        || lane.state_arm == StateArm::Speculative
                    {
                        crate::mtp_serve::SpecArm::Speculative
                    } else {
                        crate::mtp_serve::SpecArm::Dense
                    },
                )
            }
        };
        // The MTP state a staged ladder will restore, in the shape the plan
        // agrees across ranks.
        let mtp_state = |lane: &Live| {
            lane.mtp_prefill.as_ref().map(|state| {
                let (start, end) = state
                    .reports
                    .get(state.next)
                    .map(|report| (report.prompt_start, report.prompt_end))
                    .unwrap_or((state.prompt_len, state.prompt_len));
                crate::launch_plan::MtpState {
                    state_slot: state.state_slot,
                    execution_rows: state.execution_rows,
                    engram_rows: state.engram_rows.get(state.next).copied().unwrap_or(0),
                    positions: (start, end),
                }
            })
        };
        // The ladder's own span, which the plan adjusted before staging. A
        // completed lane keeps the admission field (the two agree for a dense
        // restore).
        let lane_prefix = |lane: &Live| {
            lane.mtp_prefill
                .as_ref()
                .map_or(lane.resume.prefix_len, |state| state.resume.prefix_len)
        };
        // Every rank publishes its ordered wide-lane facts so the plan can
        // vote the partition on identical order, identity and ceilings, not on
        // the leader's set alone. A joiner is not in this decode set: the plan
        // asks for one fallback round after the ladder lands, and that round
        // reports the actual lanes. A prefill-pricing report publishes the
        // boot's mask mode but no wide facts (it runs no decode step).
        let mask_limit = if self.mtp_catalog.is_some()
            && self.mtp_policy.adaptive
            && self.mtp_policy.draft_tokens != 0
        {
            self.mtp_costs.cohort_mask_limit
        } else {
            0
        };
        // Include a lone lane: every rank must admit the leader's carried
        // speculative length before staging. Above the carried range no mask
        // vote is needed.
        let build_wide = (1..=mask_limit).contains(&lives.len()) && !prices_prefill;
        let mut wide_lanes = if build_wide {
            Vec::with_capacity(lives.len())
        } else {
            Vec::new()
        };
        let mut ready_decode = 0usize;
        let mut all_healthy = true;
        let mut restore_refused = std::collections::BTreeSet::new();
        let mut checkpoints_refused = std::collections::BTreeSet::new();
        let total_lanes_cap = lives.len() + joining.len();
        let mut lanes = if total_lanes_cap > crate::launch_plan::INLINE_SLOT_MAP_CAP {
            let mut raw = Vec::with_capacity(total_lanes_cap);
            let mut prev_slot = i64::MIN;
            let mut strictly_sorted = true;
            for (i, lane) in lives.iter().enumerate() {
                let slot = lane.slot;
                if i > 0 && slot <= prev_slot {
                    strictly_sorted = false;
                }
                prev_slot = slot;
                let exhausted = has_exhausted && pool_exhausted.contains(&slot);
                ready_decode += usize::from(!lane.done && lane.pending >= 0);
                all_healthy &= !lane.gone && !lane.done && lane.failure.is_none();
                if lane.sink.holds(LaneFact::RestoreRefused) {
                    restore_refused.insert(slot);
                }
                if lane.sink.holds(LaneFact::CheckpointRefused) {
                    checkpoints_refused.insert(slot);
                }
                raw.push((
                    slot,
                    LaneReport {
                        live: true,
                        retire: lane.gone,
                        lost: lane.failure.is_some(),
                        finished: lane.done,
                        pool_exhausted: exhausted,
                        prefix_len: lane_prefix(lane),
                        prefetch: prefetch_allowed && !exhausted && dense_lane_survives_next(lane),
                        arm: lane_arm(lane),
                        cut_span: lane.cut_checkpoint_span(),
                    },
                ));
                if build_wide {
                    wide_lanes.push(crate::launch_plan::WideLaneReport {
                        slot,
                        generation: super::mtp::cohort_generation(lane),
                        speculable: lane.mtp.is_some(),
                        width_one: lane
                            .mtp
                            .as_ref()
                            .is_some_and(crate::mtp_serve::ServingLane::width_one_graph),
                        ceiling: super::mtp::cohort_lane_ceiling(lane, &self.mtp_policy),
                    });
                }
            }
            crate::launch_plan::SlotMap::from_vec_last_wins(raw, strictly_sorted)
        } else {
            let mut lanes = crate::launch_plan::SlotMap::default();
            for lane in lives {
                let slot = lane.slot;
                let exhausted = has_exhausted && pool_exhausted.contains(&slot);
                ready_decode += usize::from(!lane.done && lane.pending >= 0);
                all_healthy &= !lane.gone && !lane.done && lane.failure.is_none();
                if lane.sink.holds(LaneFact::RestoreRefused) {
                    restore_refused.insert(slot);
                }
                if lane.sink.holds(LaneFact::CheckpointRefused) {
                    checkpoints_refused.insert(slot);
                }
                lanes.insert(
                    slot,
                    LaneReport {
                        live: true,
                        retire: lane.gone,
                        lost: lane.failure.is_some(),
                        finished: lane.done,
                        pool_exhausted: exhausted,
                        prefix_len: lane_prefix(lane),
                        prefetch: prefetch_allowed && !exhausted && dense_lane_survives_next(lane),
                        arm: lane_arm(lane),
                        cut_span: lane.cut_checkpoint_span(),
                    },
                );
                if build_wide {
                    wide_lanes.push(crate::launch_plan::WideLaneReport {
                        slot,
                        generation: super::mtp::cohort_generation(lane),
                        speculable: lane.mtp.is_some(),
                        width_one: lane
                            .mtp
                            .as_ref()
                            .is_some_and(crate::mtp_serve::ServingLane::width_one_graph),
                        ceiling: super::mtp::cohort_lane_ceiling(lane, &self.mtp_policy),
                    });
                }
            }
            lanes
        };
        // A joining lane is not in this decode step yet, but its presence (and
        // a disconnect it already observed) must be world-agreed now: the plan
        // either keeps prefilling it on every rank or retires it on every rank.
        if !joining.is_empty() {
            lanes.extend_vacant_unsorted(joining.iter().map(|lane| {
                if lane.sink.holds(LaneFact::RestoreRefused) {
                    restore_refused.insert(lane.slot);
                }
                if lane.sink.holds(LaneFact::CheckpointRefused) {
                    checkpoints_refused.insert(lane.slot);
                }
                (
                    lane.slot,
                    LaneReport {
                        live: true,
                        retire: lane.gone,
                        lost: lane.failure.is_some(),
                        finished: lane.done,
                        // A joining lane is still prefilling on its admission lease;
                        // growth starts at the boundary after it enters the decode set.
                        pool_exhausted: false,
                        prefix_len: lane_prefix(lane),
                        prefetch: false,
                        arm: lane_arm(lane),
                        cut_span: lane.cut_checkpoint_span(),
                    },
                )
            }));
        }
        let (costs, round_costs, acceptance) = if self.mtp_catalog.is_some() && reports_prices {
            let prev_plan = self.current_plan.as_deref();
            let rate = if self.mtp_round_costs.has_arm_spec_candidate() {
                self.mtp_round_costs
                    .arm_spec_rate_at(std::time::Instant::now())
            } else {
                None
            };
            let costs_arc = match prev_plan.and_then(|p| p.costs.as_ref()) {
                Some(prev) if dense_fallback_policy_matches_priced(&self.mtp_costs, prev, rate) => {
                    std::sync::Arc::clone(prev)
                }
                _ => {
                    let mut priced = self.mtp_costs.clone();
                    priced.measured_spec_rate = rate;
                    priced.require_arm_window = true;
                    std::sync::Arc::new(priced)
                }
            };
            let round_costs_arc = match prev_plan.and_then(|p| p.round_costs.as_ref()) {
                Some(prev) if **prev == self.measured_round_costs => std::sync::Arc::clone(prev),
                _ => std::sync::Arc::new(self.measured_round_costs.clone()),
            };
            (
                Some(costs_arc),
                Some(round_costs_arc),
                Some(self.mtp_acceptance),
            )
        } else {
            (None, None, None)
        };
        // A wave-start report is the only one that precedes the prefills it
        // prices, so it is the step-0 report: it also carries the restore each
        // lane actually reserved. The plan decides the restore from those
        // reservations in the same round that plans step 0, so admission never
        // takes a second, differently keyed rendezvous.
        //
        // Every later boundary report carries the lanes **it admitted**, for
        // the same reason: a joining lane's reservation is the input the plan
        // agrees on (or demotes), and its ladder is already staged from it. A
        // missing entry would read as a miss and demote a world-wide hit.
        let admission = {
            let mut report = crate::launch_plan::AdmissionReport::default();
            // Physical slots survive sibling retirement. Only admissions are
            // voted: a normal decode boundary adds no host-tier work.
            let wave = if prices_prefill { lives } else { &[] };
            for lane in wave.iter().chain(joining) {
                let key = crate::launch_plan::LaneKey::new(self.generation, lane.slot as usize);
                let prefix = lane_prefix(lane);
                report.hits.insert(key, (prefix > 0).then_some(prefix));
                if let Some(origin) = lane.host_origin.filter(|_| prefix > 0) {
                    report.host_origins.insert(key, origin);
                }
                report.mtp.insert(key, mtp_state(lane));
            }
            report
        };
        // A joining lane's next rung is the unit the step plan prices. The
        // report carries the whole prompt and the restored span so the leader
        // can classify the lane and name the exact window every rank stages;
        // an empty ladder is `next: None` and the plan only decides that the
        // lane is ready.
        let mut prefill = std::collections::BTreeMap::new();
        for lane in joining {
            // One staging shape for both ladders: a dense `PrefillState` and a
            // staged MTP ladder each expose the next rung's absolute window.
            // An MTP lane that already completed its ladder has no staged
            // state and reports `launched` from its sidecar's install.
            let window = |report: &crate::contract_stage::Report| {
                let tokens = report.prompt_end.saturating_sub(report.prompt_start);
                crate::launch_plan::PrefillWindow {
                    start: report.prompt_start,
                    end: report.prompt_end,
                    cost_us: crate::continuous::prefill_launch_cost_us(tokens),
                }
            };
            // Dense and MTP ladders name the rungs behind the next one, so the
            // plan can order a slice of consecutive rungs. Both run through
            // the same `prefill_joiner_turns` slice executor.
            let mut ahead = [None; crate::launch_plan::PREFILL_AHEAD_RUNGS];
            let mut fill_ahead = |reports: &[crate::contract_stage::Report], next: usize| {
                for (slot, report) in ahead.iter_mut().zip(reports.iter().skip(next + 1)) {
                    *slot = Some(window(report));
                }
            };
            let (next, launched) = if let Some(state) = lane.mtp_prefill.as_ref() {
                fill_ahead(&state.reports, state.next);
                (state.reports.get(state.next).map(window), state.next)
            } else {
                if let Some(state) = lane.prefill.as_ref() {
                    fill_ahead(&state.reports, state.next);
                }
                (
                    lane.prefill
                        .as_ref()
                        .and_then(|state| state.reports.get(state.next))
                        .map(window),
                    lane.prefill.as_ref().map_or(0, |state| state.next) + lane.mtp_launches,
                )
            };
            prefill.insert(
                lane.slot,
                crate::launch_plan::PrefillReport {
                    prompt_len: lane.ids.len(),
                    prefix_len: lane_prefix(lane),
                    next,
                    ahead,
                    launched,
                    mtp: mtp_state(lane),
                    held: lane.holds_world_fact(),
                    waited_us: u64::try_from(lane.started.elapsed().as_micros())
                        .unwrap_or(u64::MAX),
                    host_origin: lane.host_origin,
                    // The rank owns the ticket; the tier's O(1) progress is
                    // the only readiness fact. A ticket that disappeared is
                    // `Failed` and votes the lane to the miss path; `Ready`
                    // still publishes nothing until the all-rank plan says so.
                    host_restore: if !lane.host_return_pending() {
                        crate::launch_plan::HostRestorePhase::None
                    } else {
                        match self.host_restore_pending_for(lane.slot) {
                            None => crate::launch_plan::HostRestorePhase::Failed,
                            Some((uploaded, total)) if uploaded >= total => {
                                crate::launch_plan::HostRestorePhase::Ready
                            }
                            Some(_) => crate::launch_plan::HostRestorePhase::Pending,
                        }
                    },
                },
            );
        }
        let wide = build_wide.then_some(crate::launch_plan::WideReport { lanes: wide_lanes });
        // The legacy decision covers the lanes below the boot's wide-planning
        // floor (the historical `< 8` rule, five-to-seven disabled by the
        // default cap; four is wide on eligible official C4 boots); a lone lane's
        // round is `spec_round`, validated against the same ordered facts.
        let wide_min = self.wide_planning_floor(mask_limit, lives);
        let legacy_round = if self.is_leader()
            && wide.is_some()
            && lives.len() >= 2
            && lives.len() < wide_min
            && joining.is_empty()
        {
            self.legacy_round_plan(lives, std::time::Instant::now())
                .map(std::sync::Arc::new)
        } else {
            None
        };
        let wide_width = (wide_min..=mask_limit).contains(&lives.len());
        let cover = if reports_prices {
            self.planned_cover_with_reused(lives, joining, reused_cover)
        } else {
            crate::launch_plan::SharedSlice::empty()
        };
        StepReport {
            generation: self.generation,
            step,
            lanes,
            prefetch_allowed,
            prefetch_graph,
            cover,
            costs,
            round_costs,
            spec_round: self.spec_report_round(lives, joining),
            wide_round: (self.is_leader()
                && wide.is_some()
                && wide_width
                && joining.is_empty()
                && !has_exhausted
                && all_healthy)
                .then(|| {
                    self.projected_wide
                        .as_ref()
                        .filter(|(generation, next, plan)| {
                            *generation == self.generation && *next == step && plan.matches(lives)
                        })
                        .map(|(_, _, plan)| std::sync::Arc::clone(plan))
                        .or_else(|| self.wide_cohort_plan(lives).map(std::sync::Arc::new))
                })
                .flatten(),
            legacy_round,
            wide,
            fallback_round: false,
            mask_limit,
            ready_decode: if prices_prefill && joining.is_empty() {
                0 // These rows still have to prefill.
            } else {
                ready_decode
            },
            prefill_priced: prices_prefill,
            acceptance,
            backing_pages: self.backed_pages(),
            free_pages: self.kv_pool.as_ref().map(|pool| pool.free_pages()),
            arm,
            arm_reason,
            arm_cohort: Some(arm_cohort),
            admission,
            // The facts travel with the lane, not in a serving-wide slot-keyed
            // set: a lane that leaves before the plan cannot retire the next
            // request that reuses its slot.
            restore_refused,
            checkpoints_refused,
            prefill,
            prefill_costs: if reports_prices && !self.deterministic {
                self.prefill_rung_costs.snapshot()
            } else {
                crate::launch_plan::PrefillRungCosts::default()
            },
        }
    }

    /// The one speculative round the leader will stage at this step.
    ///
    /// Only the leader decides it, from its live table (`measured_round_costs`)
    /// and the lane's own state; the plan carries the graph, width and lengths
    /// to every rank, so a follower's table or sidecar cannot name a different
    /// rung. This is the **decision**, not the staged path's eligibility: a
    /// frame the boot probe found outcome-dependent, a lane pinned to width
    /// one, and a lane whose widest rung does not fit its remaining budget all
    /// still have a legal round the grouped serial path runs. Only a lane the
    /// planner has no legal round for (a finished lane, a joiner, no captured
    /// shape) returns `None`; the mask then fails closed before a rank prices
    /// its own substitute. The pipeline checks the frame and pin facts
    /// separately in [`Self::spec_pipeline_round_refusal`].
    fn spec_report_round(
        &self,
        lives: &[Live],
        joining: &[Live],
    ) -> Option<crate::mtp_serve::RoundPlan> {
        if !self.is_leader() || !joining.is_empty() || lives.len() != 1 {
            return None;
        }
        let lane = &lives[0];
        if lane.gone || lane.done || lane.failure.is_some() {
            return None;
        }
        let catalog = self.mtp_catalog.as_ref()?;
        self.spec_round_plan_for(catalog, lane, &self.measured_round_costs)
            .ok()
    }

    /// Keep the last world rendezvous's wait split for the next speculative
    /// round's step record, and carve it out of the round account's current
    /// span. A single-rank boot has no board and reads `(0, 0)`.
    fn note_plan_wait(&mut self) {
        let (wait, wake) = match self.rank_world() {
            Some(world) => world.plan_wait_us(self.rank),
            None => (0, 0),
        };
        self.plan_board_wait_us = wait;
        self.plan_board_wake_us = wake;
        let split = (wait.saturating_mul(1_000), wake.saturating_mul(1_000));
        self.acct_split(RoundSpan::PlanWait, RoundSpan::PlanWake, split);
    }

    /// Submit this rank's report and install the world's plan. One rendezvous
    /// per step inside a world; the pure planner on a single rank.
    pub(crate) fn submit_step_plan(
        &mut self,
        lives: &[Live],
        joining: &[Live],
        step: u64,
        prefill: bool,
        pool_exhausted: &std::collections::BTreeSet<i64>,
    ) -> Result<std::sync::Arc<crate::launch_plan::StepPlan>> {
        // The speculative round staged its successor's plan while the round was
        // on the device. Install that one when the facts it priced still hold:
        // same step, same wave, same ordered live slots, same page-exhaustion
        // decision, and no joiner (a joiner was not in the report). Anything
        // else drops the projection and takes a fresh board round; every rank
        // read the projection's key at prepare time, so the fresh round still
        // uses the next key on every rank. That holds only while the verdict
        // is the same on every rank: a rank that installs the plan takes no
        // key, so a fact one rank observes before its peers (a client
        // hang-up) must not change it (`hold_window_hangup`).
        let prices_prefill = prefill && joining.is_empty();
        self.spec_prepared_step_used = false;
        if !prices_prefill && joining.is_empty() {
            if let Some(prepared) = self.prepared_step_plan.take() {
                let slots_match = prepared.slots.len() == lives.len()
                    && prepared
                        .slots
                        .iter()
                        .zip(lives)
                        .all(|(&slot, lane)| slot == lane.slot);
                let usable = prepared.step == step
                    && prepared.generation == self.generation
                    && slots_match
                    && prepared.pool_exhausted == *pool_exhausted
                    && prepared.plan.step == step
                    // The plan priced its round from the lane state before the
                    // previous round committed; a round the commit has made
                    // too long must be re-priced by a fresh board. The plan
                    // can carry a round with no staged frame, so the check
                    // reads the plan, not only `spec_staged`.
                    && self.prepared_step_plan_fits(&prepared.plan, lives);
                if usable {
                    if let Some(window) = prepared.window {
                        // The wide window decided this plan without
                        // installing it; install it now, exactly as the fresh
                        // board below would have, and report the window board
                        // as the rendezvous that decided this round.
                        self.projected_wide = None;
                        self.planned_prefill_slots.clear();
                        self.install_step_plan(&prepared.plan);
                        self.plan_board_wait_us = window.wait_us;
                        self.plan_board_wake_us = window.wake_us;
                        self.window_plan_us = window.plan_us;
                    }
                    // A one-lane plan: `prepare_step_plan` installed this plan
                    // and its tables when it decided it; re-installing would
                    // print the plan trace twice and re-broadcast nothing. The
                    // stager took the plan's lone-lane round to stage the
                    // successor while the previous round was on the device;
                    // this boundary must name it again, or the masked
                    // lone-lane guard reads no carried round and aborts the
                    // world.
                    self.spec_round = prepared.plan.spec_round.clone();
                    self.spec_prepared_step_used = true;
                    return Ok(prepared.plan);
                }
                if super::trace_plan_enabled() {
                    let slots: Vec<i64> = lives.iter().map(|lane| lane.slot).collect();
                    serve_out!(
                        "[  plan  ] rank {} discarded the prepared step {} for step {} \
                         (wave {} slots {:?} exhausted {:?})",
                        self.rank,
                        prepared.step,
                        step,
                        self.generation,
                        slots,
                        pool_exhausted,
                    );
                }
            }
        }
        // One ordered plan stream per wave: a cohort no front tagged would take
        // a plan key the tagged wave never reaches, and the board (which keys
        // rounds by ordinal only) would pair two different cohorts. Refuse it
        // before the key is consumed.
        if let Some(refusal) =
            untagged_cohort_refusal(self.rank_world().as_deref(), self.generation)
        {
            return Err(refusal.into());
        }
        // Only a plan submitted before a prefill can price that prefill, and
        // the wave-start report is the only one: it names the slots it prices.
        // A boundary plan is submitted after its joiners' prefills, so it
        // prices none and must not let a later request inherit its arm from a
        // reused slot.
        let report = self.plan_report(lives, joining, step, prices_prefill, pool_exhausted);
        self.projected_wide = None;
        if prices_prefill {
            self.planned_prefill_slots.clear();
            self.planned_prefill_slots
                .extend(lives.iter().map(|lane| lane.slot));
        } else if !self.planned_prefill_slots.is_empty() {
            self.planned_prefill_slots.clear();
        }
        self.plan_seq = self.plan_seq.wrapping_add(1);
        let key = self.plan_seq;
        let plan = match self.rank_world() {
            Some(world) => world.plan_step(self.rank, key, report)?,
            None => std::sync::Arc::new(crate::launch_plan::plan_step(&[report])),
        };
        self.note_plan_wait();
        self.window_plan_us = 0;
        // The decision is shared, so every rank sees the same typed refusal.
        // Fail the step before any launch rather than install a plan whose
        // cover the decode path would have to price locally.
        if let Some(failure) = plan.failure.clone() {
            return Err(anyhow::Error::new(failure).context(format!("launch plan step {step}")));
        }
        self.install_step_plan(&plan);
        Ok(plan)
    }

    /// Submit the one fallback plan round the boundary plan asks for.
    ///
    /// A report cannot know the decode set its step will launch when it
    /// carries joiners or a retirement (a joiner can land its last rung in
    /// this boundary, and a retired lane is gone before the decode), or when
    /// it is a wave-start report that priced prefills. Rather than trim the
    /// already-priced partition (an unpriced graph/length change) or let each
    /// rank re-price locally, every rank enters this round at the plan's
    /// flag. The leader prices the **actual** lanes at the instant each
    /// decision freezes; the plan carries that partition verbatim.
    ///
    /// A changing boundary can skip this board if enough rows are already
    /// decoding to rule out any narrow outcome. The fallback report itself
    /// cannot request another round.
    pub(crate) fn submit_fallback_plan(
        &mut self,
        lives: &[Live],
        step: u64,
    ) -> Result<std::sync::Arc<crate::launch_plan::StepPlan>> {
        if let Some(refusal) =
            untagged_cohort_refusal(self.rank_world().as_deref(), self.generation)
        {
            return Err(refusal.into());
        }
        let mut report =
            self.plan_report(lives, &[], step, false, &std::collections::BTreeSet::new());
        report.fallback_round = true;
        self.plan_seq = self.plan_seq.wrapping_add(1);
        let key = self.plan_seq;
        let plan = match self.rank_world() {
            Some(world) => world.plan_step(self.rank, key, report)?,
            None => std::sync::Arc::new(crate::launch_plan::plan_step(&[report])),
        };
        self.note_plan_wait();
        if let Some(failure) = plan.failure.clone() {
            return Err(
                anyhow::Error::new(failure).context(format!("fallback launch plan step {step}"))
            );
        }
        // The fallback plan's cover/prefetch/wide decision is for the actual
        // post-join/post-retire rows, so it must be the plan the decode path,
        // `wave_fingerprint` and the dense Cover executor read. Install it
        // fully before the decode launch.
        self.install_step_plan(&plan);
        self.fallback_round = false;
        Ok(plan)
    }

    /// Submit the next step's plan while the current speculative round runs,
    /// and install it for that successor's own round plan.
    ///
    /// The report is boundary state — membership, prefixes, arms, pages — not
    /// this round's completion record, so it can be decided without waiting
    /// for the sync. The timing tables and acceptance it carries are the
    /// leader's last broadcast, which lags this round by one step; that is the
    /// same lag the board already has, and the next fresh board round carries
    /// the new sample.
    ///
    /// The projection covers exactly `lives`; it cannot include an unobserved
    /// admission. A membership change discards it. Preparing the CPU plan
    /// does not authorize an upload to a frame the current launch still reads.
    pub(crate) fn prepare_step_plan(
        &mut self,
        lives: &[Live],
        step: u64,
        pool_exhausted: &std::collections::BTreeSet<i64>,
    ) -> Result<std::sync::Arc<crate::launch_plan::StepPlan>> {
        let plan = self.board_step_plan(lives, step, pool_exhausted, false)?;
        self.note_plan_wait();
        if let Some(failure) = plan.failure.clone() {
            return Err(anyhow::Error::new(failure).context(format!("launch plan step {step}")));
        }
        self.install_step_plan(&plan);
        self.planned_prefill_slots.clear();
        if self.spec_inflight {
            self.spec_boundary_prepares = self.spec_boundary_prepares.saturating_add(1);
        }
        self.spec_prepared_step_used = false;
        self.prepared_step_plan = Some(PreparedStepPlan {
            plan: std::sync::Arc::clone(&plan),
            step,
            generation: self.generation,
            slots: lives.iter().map(|lane| lane.slot).collect(),
            pool_exhausted: pool_exhausted.clone(),
            window: None,
        });
        Ok(plan)
    }

    /// One successor board round for `lives` at `step`, keyed by the next
    /// plan ordinal: the decision only, neither installed nor kept. Both the
    /// one-lane prepare and the wide window board take it.
    ///
    /// `device_window` marks the leader's wide partition as priced in the
    /// running round's device window, as main's projection is
    /// (`mark_device_window_plan`): the wide window board sets it, so a round
    /// that executes its plan counts as a device-window round.
    pub(crate) fn board_step_plan(
        &mut self,
        lives: &[Live],
        step: u64,
        pool_exhausted: &std::collections::BTreeSet<i64>,
        device_window: bool,
    ) -> Result<std::sync::Arc<crate::launch_plan::StepPlan>> {
        if let Some(refusal) =
            untagged_cohort_refusal(self.rank_world().as_deref(), self.generation)
        {
            return Err(refusal.into());
        }
        let mut report = self.plan_report(lives, &[], step, false, pool_exhausted);
        if device_window {
            report.wide_round = report.wide_round.map(|wide| {
                std::sync::Arc::new(crate::serve::planner_summary::mark_device_window_plan(
                    std::sync::Arc::unwrap_or_clone(wide),
                ))
            });
        }
        self.plan_seq = self.plan_seq.wrapping_add(1);
        let key = self.plan_seq;
        Ok(match self.rank_world() {
            Some(world) => world.plan_step(self.rank, key, report)?,
            None => std::sync::Arc::new(crate::launch_plan::plan_step(&[report])),
        })
    }

    /// Install the world-agreed tables and plan the decode path reads.
    fn install_step_plan(&mut self, plan: &std::sync::Arc<crate::launch_plan::StepPlan>) {
        if let Some(costs) = &plan.costs {
            if self.mtp_costs != **costs {
                self.mtp_costs = (**costs).clone();
            }
        }
        if let Some(round_costs) = &plan.round_costs {
            if self.mtp_round_costs != **round_costs {
                self.mtp_round_costs = (**round_costs).clone();
            }
        }
        self.spec_round = plan.spec_round.clone();
        // The wide partition is a one-step decision carried by the plan; a
        // plan that names none clears the previous boundary's.
        self.wide_round = plan.wide_round.clone();
        self.legacy_round = plan.legacy_round.clone();
        self.fallback_round = plan.fallback_round;
        if let Some(acceptance) = plan.acceptance {
            self.mtp_acceptance = acceptance;
        }
        if super::trace_plan_enabled() {
            // The plan is the ordered launch list a receipt reads: graph names,
            // rows, checkpoints and the successor. Printed once per rank so a
            // divergence is visible as four different lines, not as a gate
            // timeout.
            let launches = plan.launches(|width| decode_graph_for(&self.contracts.model, width));
            serve_out!(
                "[  plan  ] rank {} wave {} step {} lanes {:?} prefixes {:?} retire {:?} \
                 arm {:?} arms {:?} reason {} launches {launches:?} work {:?}",
                self.rank,
                plan.generation,
                plan.step,
                plan.lanes,
                plan.prefixes,
                plan.retire,
                plan.arm,
                plan.arms,
                plan.arm_reason
                    .map_or("none", crate::mtp_serve::ArmReason::as_str),
                plan.work,
            );
        }
        self.current_plan = Some(std::sync::Arc::clone(plan));
    }

    /// Gather the wave's client state, then submit step 0.
    ///
    /// The order is the invariant: `start_batch_streams` commits each SSE
    /// header and observes a client that already hung up. That `gone` fact is
    /// a report input, so the step-0 plan can retire the lane on every rank
    /// before any rank stages its prefill. Submitting the plan first let the
    /// gone rank skip the lane's ladder while its peers ran `init1`/`restore1`
    /// and the suffix; the peers then waited at a launch gate the gone rank
    /// would never reach (the replay-5 split).
    pub(crate) fn submit_wave_step_zero(
        &mut self,
        lives: &mut [Live],
    ) -> Result<std::sync::Arc<crate::launch_plan::StepPlan>> {
        start_batch_streams(lives, self.sse_keepalive);
        self.submit_step_plan(lives, &[], 0, true, &std::collections::BTreeSet::new())
    }

    /// End every lane the plan retired at this boundary. A lane is retired
    /// when it is not in the plan's live set (one rank finished or lost it) or
    /// when a rank reported a client event for it. The callback runs before
    /// the step's launches, so no rank launches a shape another cannot pair.
    ///
    /// This applies with a prefetch in flight too. The in-flight launch was
    /// emitted under the previous plan and cannot be undone, but a lane it
    /// names is fenced by `finish_lane` (`fence_prefetch_naming` waits on that
    /// launch's event before the lane's pages are returned), and every launch
    /// ordered by *this* plan already excludes the lane. Deferring the
    /// on `dense_inflight.is_none()` kept a lane one rank lost alive
    /// on its peers for the whole steady state, because a prefetch is in flight
    /// on every step: the plan's cover was then rejected and the gate aborted
    /// the world.
    ///
    /// A lane one rank lost is answered with the typed `lane_retired` frame on
    /// every rank that still holds it, including the rank whose lane already
    /// carries its own local failure. That failure is the faulting rank's
    /// cause, not the world's answer: answering it here while the peers answer
    /// the retirement made the world front abort on unequal bytes (the
    /// packed-round width refusal answered `internal_error` on one rank and
    /// `lane_retired` on its peers). The cause is logged once and replaced by
    /// the rank-independent terminal. A lane **every** rank lost keeps its own
    /// typed refusal: there is no survivor to answer for the world, and a
    /// deterministic refusal (a grammar, sampling or device code) is the code
    /// the client must see.
    ///
    /// A lane whose restore/init row one rank refused is retired on every rank
    /// with the rank-independent [`WorldRestoreRefused`]; the refused rank ran
    /// the same suffix launches its peers ran but published none of their
    /// output. A lane the pool could not fund is ended at length on every rank
    /// with `ember.finish_detail: "kv_pool_pages_exhausted"`; its siblings keep
    /// decoding. A client event is none of these: there is no one to answer, so
    /// the lane finalizes without a terminal error.
    pub(crate) fn retire_planned_lanes(
        &mut self,
        lanes: &mut Vec<Live>,
        first_error: &mut Option<anyhow::Error>,
        plan: &crate::launch_plan::StepPlan,
    ) {
        // Steady-state fast path: when the step plan retires nothing and
        // launches every live lane, skip allocating a replacement `Vec<Live>`
        // and moving ~55 KiB of `Live` state per rank. Check the common
        // exact-order match linearly before falling back to per-lane binary
        // search.
        if plan.retire.is_empty()
            && ((lanes.len() == plan.lanes.len()
                && lanes
                    .iter()
                    .zip(plan.lanes.as_slice())
                    .all(|(lane, &slot)| lane.slot == slot))
                || lanes.iter().all(|lane| plan.launches_lane(lane.slot)))
        {
            return;
        }
        let mut keep = Vec::with_capacity(lanes.len());
        for mut lane in std::mem::take(lanes) {
            if plan.retires(lane.slot) || !plan.launches_lane(lane.slot) {
                match plan.retire_reason(lane.slot) {
                    Some(crate::launch_plan::RetireReason::Lost) => {
                        if let Some(cause) = lane.failure.take() {
                            // A failed page-tag check is an ownership break,
                            // not a client failure: the source entry may name
                            // bytes another lease now owns. `finish_lane_inner`
                            // performs this invalidation when it answers the
                            // failure; replacing the failure must not skip it.
                            if cause.downcast_ref::<PageTagMismatch>().is_some() {
                                if let Some(slot) = lane.active_prefix_slot() {
                                    self.invalidate_prefix_entry(slot, "a page-tag mismatch");
                                }
                            }
                            serve_err!(
                                "[  warn  ] request: lane slot {} was lost on this rank; the \
                                 world's step-boundary retirement replaces {cause:#}",
                                lane.slot
                            );
                        }
                        lane.failure = Some(anyhow::Error::new(LaneRetired::new(lane.slot)));
                    }
                    // Every rank lost the lane locally: there is no surviving
                    // rank to answer for the world. Keep this rank's own typed
                    // refusal so its code reaches the client; a loss reported
                    // without a cause has nothing to answer with, so give it
                    // the typed retirement rather than a truncated success.
                    Some(crate::launch_plan::RetireReason::Failed) => {
                        if lane.failure.is_none() {
                            lane.failure = Some(anyhow::Error::new(LaneRetired::new(lane.slot)));
                        }
                    }
                    // One rank read its restore/init row back as another
                    // request's. The refusing rank kept its ladder lockstep and
                    // suppressed the refused state's output, but a suffix rung
                    // on that state can still leave a lane-local failure (a
                    // sampler that published nothing, for example). The world
                    // decision is the answer: it replaces any such local
                    // failure, so every rank writes the same terminal bytes.
                    Some(crate::launch_plan::RetireReason::RestoreRefused) => {
                        lane.failure =
                            Some(anyhow::Error::new(WorldRestoreRefused { slot: lane.slot }));
                        // The world refused this lane's restore, so the
                        // checkpoint it read cannot stay advertised on any
                        // rank. Losing it on the refusing rank alone would let
                        // that rank report a shorter surviving ancestor while
                        // its peers report the longer hit; the plan requires
                        // equal spans. Invalidate the chain everywhere. The
                        // entry is pinned by this lane, so the whole chain is
                        // poisoned now and removed when the lane releases.
                        self.invalidate_prefix_entry(
                            lane.resume.prefix_slot,
                            "the world refused the lane's restore",
                        );
                    }
                    // The world's pool could not fund this lane's next page.
                    // done-not-stopped is the renderer's "length" arm; the
                    // detail names the cause on the buffered and SSE bodies.
                    Some(crate::launch_plan::RetireReason::PoolExhausted)
                        if lane.failure.is_none() =>
                    {
                        lane.stopped = false;
                        lane.finish_detail = Some("kv_pool_pages_exhausted");
                        self.metrics.kv_pool_growth_ended =
                            self.metrics.kv_pool_growth_ended.saturating_add(1);
                        serve_err!(
                            "[  warn  ] KV pool. lane slot {} ends at length: the world cannot \
                             fund its next page ({} pages leased on this rank)",
                            lane.slot,
                            lane.pages.len()
                        );
                    }
                    // The plan's client event is world-wide: the request has no
                    // reader left, on every rank. The rank that observed the
                    // hang-up writes nothing; a peer that did not observe it
                    // used to write a truncated success tail, and the world
                    // front compared those bytes as a lane divergence. Mark the
                    // lane gone so the finalizer suppresses the tail on every
                    // rank, exactly like the observing rank.
                    Some(crate::launch_plan::RetireReason::Client) => {
                        lane.gone = true;
                        lane.cache_boundary = 0;
                    }
                    Some(crate::launch_plan::RetireReason::ClientWithCheckpoint(span)) => {
                        lane.gone = true;
                        if lane.cache_boundary != span {
                            lane.cache_boundary = 0;
                        }
                    }
                    _ => {}
                }
                // The plan is the authority for this lane: whatever rank-local
                // fact it carried has now been applied (a retirement cannot be
                // carried past this point), so the finalizer may write the one
                // rank-independent answer.
                lane.sink.release_all();
                lane.done = true;
                if let Some(held) = self.finish_lane(lane, first_error) {
                    keep.push(held);
                }
            } else {
                keep.push(lane);
            }
        }
        *lanes = keep;
    }

    /// Apply the step plan's checkpoint decision and clear the refusals it
    /// already carries.
    ///
    /// The reporting rank dropped its own `cache_boundary` when it read the
    /// refused row; every other rank drops it here, at the next ordered step
    /// plan, before the lane's finalizer can publish the entry. The metric is
    /// counted once per rank: a rank that already suppressed locally has a
    /// zero boundary and is skipped. A refused snapshot that moved a reuse
    /// hit's own row also poisons that entry here, but the poison path holds
    /// its lease while the lane still reads it: the entry is dropped only when
    /// the lane releases, so no page returns to the pool under a live launch.
    pub(crate) fn apply_planned_refusals(
        &mut self,
        plan: &crate::launch_plan::StepPlan,
        lives: &mut [Live],
        joining: &mut [Live],
    ) {
        for &slot in &plan.checkpoints_refused {
            for lane in lives.iter_mut().chain(joining.iter_mut()) {
                if lane.slot != slot {
                    continue;
                }
                // Every rank clears the boundary the plan suppressed, not only
                // the rank that read the refused row. That rank already dropped
                // its own boundary and counted the refusal when it observed it;
                // a peer still names it and counts it here, once.
                let peer_named_it = lane.cache_boundary != 0;
                lane.cache_boundary = 0;
                self.release_dual_checkpoint(lane);
                // A peer refused the split snapshot that may have written this
                // hit's own row. Mark the entry unusable on this rank too, in
                // the same step plan, so no admission can select it. The
                // invalidation only poisons it while the lane still holds a
                // read lease (`invalidate_prefix_entry`): dropping the entry
                // here would return its prefix pages to the pool under a live
                // launch and zero the tag the next decode checks. The lane's
                // release retires the poisoned entry.
                if lane.resume.prefix_len > 0 {
                    self.invalidate_reused_row(
                        lane.resume.prefix_slot,
                        lane.resume.snapshot_slot,
                        "a peer refused the split snapshot writing its reused row",
                    );
                }
                lane.sink.release(LaneFact::CheckpointRefused);
                if peer_named_it {
                    self.metrics.prefix_refused_snapshots =
                        self.metrics.prefix_refused_snapshots.saturating_add(1);
                    let total = self.metrics.prefix_refused_snapshots;
                    self.note_prefix_refusal(format!(
                        "[  warn  ] Prefix.  lane {slot} suppressed its snapshot checkpoint \
                         because a peer refused one; no rank stores it \
                         (ember_prefix_refused_snapshots_total={total})"
                    ));
                }
            }
        }
        // A restore refusal is a retirement: the plan has spoken, so the lane
        // is released to write its one rank-independent terminal frame in
        // `retire_planned_lanes`. The boundary is dropped here as well so a
        // finalizer reached later can never store the refused snapshot.
        for &slot in &plan.restore_refused {
            for lane in lives
                .iter_mut()
                .chain(joining.iter_mut())
                .filter(|lane| lane.slot == slot)
            {
                lane.cache_boundary = 0;
                self.release_dual_checkpoint(lane);
                lane.sink.release(LaneFact::RestoreRefused);
            }
        }
    }

    /// Zero-allocation fast check for the steady single-group planned cover.
    ///
    /// Returns `Some(width)` when the installed step plan names a single cover
    /// group covering `live` in exact slot order (matching [`Self::planned_groups`]
    /// returning a 1-element slice `[width]`). Returns `None` for multi-group
    /// covers, mismatches, or missing plans so the caller falls through to the
    /// general path.
    pub(crate) fn planned_single_width(&self, live: &[Live]) -> Option<usize> {
        let plan = self.current_plan.as_ref()?;
        let [group] = plan.cover.as_slice() else {
            return None;
        };
        if group.slots.len() != live.len()
            || !group
                .slots
                .iter()
                .zip(live)
                .all(|(&slot, lane)| slot == lane.slot)
        {
            return None;
        }
        if self.decode_wave.padded() || group.width == live.len() {
            Some(group.width)
        } else {
            None
        }
    }

    /// Zero-allocation fast check for a single-launch cover step under
    /// `DecodeWave::Cover`.
    ///
    /// Returns `Ok(Some(width))` when the installed plan (or local boot cover
    /// table when no plan exists) yields a single launch covering all of `live`,
    /// `Ok(None)` when multiple launches (or empty) are needed, or `Err` on a
    /// typed [`crate::launch_plan::CoverFailure`].
    pub(crate) fn dense_single_cover_width(
        &self,
        live: &[Live],
    ) -> Result<Option<usize>, crate::launch_plan::CoverFailure> {
        let Some(plan) = self.current_plan.as_ref() else {
            let cp = self.cover_plan(live.len());
            return Ok(cp.single().map(|one| one.width));
        };
        if exact_cover_matches_live(plan.cover.as_slice(), live) {
            return Ok((plan.cover.len() == 1).then_some(plan.cover[0].width));
        }
        with_lane_slots(live, &[], true, |slots| {
            let mut count = 0usize;
            let mut first_width = 0usize;
            plan.visit_cover_launches(slots, |launch| {
                if count == 0 {
                    first_width = launch.width;
                }
                count += 1;
            })?;
            Ok((count == 1).then_some(first_width))
        })
    }

    /// The plan's cover, when it partitions the current live set in the order
    /// the decode path stages it. `None` keeps the local policy's groups.
    pub(crate) fn planned_groups(&self, live: &[Live]) -> Option<Vec<usize>> {
        let plan = self.current_plan.as_ref()?;
        if plan.cover.is_empty() {
            return None;
        }
        let planned_eq = plan
            .cover
            .iter()
            .flat_map(|group| group.slots.iter().copied())
            .eq(live.iter().map(|lane| lane.slot));
        if !planned_eq {
            return None;
        }
        if self.decode_wave.padded() {
            return plan.cover.first().map(|group| vec![group.width]);
        }
        let groups = plan.groups();
        (groups.iter().sum::<usize>() == live.len()).then_some(groups)
    }

    /// The plan's cover as launch records for this rank's staged rows.
    ///
    /// The cover path stages ascending physical slots. `None` means this rank
    /// has no step plan (the single path); a plan that exists but whose cover
    /// does not name a staged row is [`CoverFailure`], not a local re-pricing.
    pub(crate) fn planned_cover_launches(
        &self,
        live: &[Live],
    ) -> Option<Result<Vec<crate::decode_cover::CoverLaunch>, crate::launch_plan::CoverFailure>>
    {
        let plan = self.current_plan.as_ref()?;
        if exact_cover_matches_live(plan.cover.as_slice(), live) {
            return Some(Ok(plan
                .cover
                .iter()
                .map(|group| crate::decode_cover::CoverLaunch {
                    width: group.width,
                    live: group.slots.len(),
                })
                .collect()));
        }
        Some(with_lane_slots(live, &[], true, |slots| {
            plan.cover_launches(slots)
        }))
    }

    /// The cover launches the dense decode path stages for `live`.
    ///
    /// One function, so the plan and the boot table are never read from two
    /// places: a plan names the rows and widths, and only a boot with no step
    /// plan (the single path) prices the seed table. A plan whose cover does
    /// not name a staged row fails the step typed instead of falling back to
    /// this rank's table.
    pub(crate) fn dense_cover_launches(
        &self,
        live: &[Live],
    ) -> Result<Vec<crate::decode_cover::CoverLaunch>, crate::launch_plan::CoverFailure> {
        match self.planned_cover_launches(live) {
            Some(planned) => planned,
            None => Ok(self.cover_launches(live.len())),
        }
    }

    /// The installed world, or the one a four-rank test injected.
    ///
    /// Production reads the process-global `rank_group::installed()` exactly as
    /// before. The test seam exists because a four-rank serving test cannot
    /// install that singleton without changing every other test in the binary.
    pub(crate) fn rank_world(&self) -> Option<std::sync::Arc<crate::rank_group::RankWorld>> {
        self.rank_world_ref().cloned()
    }

    pub(super) fn rank_world_ref(&self) -> Option<&std::sync::Arc<crate::rank_group::RankWorld>> {
        #[cfg(test)]
        if let Some(world) = &self.test_world {
            return Some(world);
        }
        crate::rank_group::installed_ref()
    }

    /// Publish this rank's liveness at a plan-boundary-visible seam.
    ///
    /// A rank that is admitting or prefilling a large cohort cannot submit its
    /// step/admission report; the plan board now waits for progress rather
    /// than a clock. Every call proves this rank is alive, so its peers keep
    /// the boundary open instead of failing the wave after 30 s. A rank that
    /// stops calling this (a dead device, a panicked thread) is what the
    /// no-progress bound still catches.
    pub(crate) fn note_plan_progress(&self) {
        if let Some(world) = self.rank_world() {
            world.progress(self.rank);
        }
    }

    /// Apply one state-transfer launch's verdict to the lane.
    ///
    /// A local boot (or a one-device world) keeps the rank-local decision:
    /// a recoverable static-slice restore refills, every other refusal ends
    /// the lane. A cross-rank world carries the refusal in this rank's **next
    /// step report** instead of taking a second rendezvous:
    ///
    /// * an init/restore refusal does **not** stop this rank's ladder. The
    ///   rank keeps running exactly the launches the current plan names, so
    ///   its launch sequence stays lockstep with its peers, and records
    ///   [`LaneFact::RestoreRefused`] on the lane's sink. That hold gates
    ///   every client-visible route the lane has (delta, final body, terminal
    ///   error, completion choice and usage), so the remaining rungs stage and
    ///   launch but publish nothing. The fact is a field of the lane, and the
    ///   next step plan retires the lane on every rank with
    ///   [`crate::launch_plan::RetireReason::RestoreRefused`]. No rank decodes
    ///   or publishes the refused state, the siblings keep their own steps,
    ///   and the world refusal wins over any suffix-local failure the refused
    ///   state produced.
    /// * a snapshot refusal drops this rank's checkpoint boundary immediately
    ///   and reports the lane. The next step plan suppresses the checkpoint on
    ///   every rank before the lane's finalizer, so `prefix_store` cannot
    ///   publish an entry a peer refused; the ladder continues and the turn
    ///   loses its checkpoint, not its answer (docs/405 §1.6). The entry a
    ///   reuse hit moved is poisoned, but its lease is held: the lane may
    ///   still decode from its pages, and the entry is dropped only when the
    ///   lane's release retires it.
    ///
    /// Both decisions travel in the step plan every rank already enters. There
    /// is no admission board a rank can reach before or after a peer's step
    /// round, and no rank-local refusal can change the launch sequence.
    pub(crate) fn apply_state_transfer_decision(
        &mut self,
        live: &mut Live,
        cohort: usize,
        report: &crate::contract_stage::Report,
        kind: u64,
        refusal: Option<StateTransferRefusal>,
    ) -> Result<TransferDecision> {
        let cross_rank = self
            .rank_world()
            .is_some_and(|world| world.degree() > 1 && !world.parallelism().is_dp_ep());
        if let Some(refusal) = refusal {
            if !self.world || !cross_rank {
                let action = self.refuse_batch_state_transfer(live, report, kind, refusal)?;
                if action == BatchTransferAction::Replan {
                    // Re-stage after the decision, outside this launch's state:
                    // a refusal ends the old ladder and the replacement starts
                    // at token 0.
                    self.prefill_stage_ladder(live, cohort)?;
                }
                return Ok(TransferDecision::Stop);
            }
        }
        if self.world && cross_rank {
            if kind == crate::contract_stage::kind::SNAPSHOT {
                if let Some(refusal) = refusal {
                    // A checkpoint no rank may store. `0` is the existing
                    // "this turn has no checkpoint" boundary: neither
                    // `prefix_store` nor the hit extension can name the row.
                    // A later accepted snapshot may set a fresh boundary.
                    live.cache_boundary = 0;
                    self.release_dual_checkpoint(live);
                    // A reuse hit's split snapshot may have rewritten the
                    // entry's own row. Mark the entry unusable now, but do not
                    // release its pages: the lane keeps decoding from its
                    // staged prefix pages, and `invalidate_prefix_entry`
                    // poisons a live reader instead of dropping its lease. The
                    // next step plan carries the same invalidation to every
                    // peer; each lane's release retires the poisoned entry
                    // when the lane ends.
                    if live.resume.prefix_len > 0 {
                        self.invalidate_reused_row(
                            live.resume.prefix_slot,
                            live.resume.snapshot_slot,
                            "a split snapshot writing its reused row was refused",
                        );
                    }
                    live.sink.hold(LaneFact::CheckpointRefused);
                    self.metrics.prefix_refused_snapshots =
                        self.metrics.prefix_refused_snapshots.saturating_add(1);
                    let total = self.metrics.prefix_refused_snapshots;
                    self.note_prefix_refusal(format!(
                        "[  warn  ] Prefix.  lane {} refused a snapshot checkpoint: \
                         {refusal}; the next step plan suppresses it on every rank \
                         (ember_prefix_refused_snapshots_total={total})",
                        live.slot
                    ));
                }
                return Ok(TransferDecision::Continue);
            }
            if let Some(refusal) = refusal {
                // The lane's state is not this request's, but the launch
                // sequence is: stopping here would make this rank skip a rung
                // its peers run (the gate then times out at the suffix). Keep
                // the ladder lockstep, publish nothing from the refused state
                // (the sink's hold gates every route), and let the next step
                // plan retire the lane on every rank.
                if live.sink.hold(LaneFact::RestoreRefused) {
                    let logged_restore =
                        kind == crate::contract_stage::kind::RESTORE && live.resume.prefix_len > 0;
                    if live.resume.prefix_len > 0 {
                        self.metrics.prefix_refused_restores += 1;
                        if logged_restore {
                            self.note_wide_restore_refusal(live, &report.graph, false, &refusal);
                        }
                        self.invalidate_prefix_entry(
                            live.resume.prefix_slot,
                            "refused restore completion record",
                        );
                    }
                    if !logged_restore {
                        let what = if kind == crate::contract_stage::kind::INIT {
                            "init"
                        } else {
                            "restore"
                        };
                        serve_err!(
                            "[  warn  ] Prefix.  lane {} refused a {what} state transfer: \
                             {refusal}; the next step plan retires the lane on every rank \
                             (ember_prefix_refused_restores_total={})",
                            live.slot,
                            self.metrics.prefix_refused_restores
                        );
                    }
                }
                return Ok(TransferDecision::Continue);
            }
        }
        Ok(TransferDecision::Continue)
    }

    /// Write one refused-checkpoint line, retaining it for a CPU test.
    pub(crate) fn note_prefix_refusal(&mut self, line: String) {
        #[cfg(test)]
        self.prefix_refusal_log.push(line.clone());
        serve_err!("{line}");
    }

    /// Count one world miss: a join's reserved hit this rank demoted to a full
    /// prefill because the world did not agree on the span.
    ///
    /// This is the session cache's silent performance cliff. It is a
    /// transition, counted where the demotion actually runs
    /// ([`Self::demote_wave_hit`] and [`Self::apply_planned_restage`] after a
    /// successful [`Self::restage_demoted_join`]), not where a plan names it: a
    /// lane a rank never named is retired `Lost` and never prefills, and a
    /// re-stage deferred by the in-flight dense step keeps the same decision on
    /// two boundaries. Counting the plan would count both twice (#475 review
    /// 3286). One boot-log line every [`SESSION_WORLD_MISS_LOG_EVERY`]
    /// occurrences keeps the default log quiet while a one-shot replay still
    /// reports the total.
    pub(crate) fn note_world_miss(&mut self, slot: i64) {
        let before = self.metrics.session_world_misses;
        self.metrics.session_world_misses = before.saturating_add(1);
        let total = self.metrics.session_world_misses;
        crate::serve_log::trace_world_miss(self.rank, self.generation, slot, total);
        // One line per N occurrences, even when one wave crosses more than one
        // boundary: compare the bucket before and after this join's count.
        if total / SESSION_WORLD_MISS_LOG_EVERY != before / SESSION_WORLD_MISS_LOG_EVERY {
            serve_out!(
                "[ session ] world miss: 1 request that a rank could restore ran a full \
                 prefill because the world did not agree (total {total} world misses)"
            );
        }
    }

    /// Apply the admission plan to the lanes this rank admitted: a lane the
    /// world refused is demoted to a fresh miss before any prefill launch.
    /// Every rank executes the resulting restore, not the one its own cache
    /// offered.
    pub(crate) fn apply_wave_restore(
        &mut self,
        mut lives: Vec<Live>,
        plan: &crate::launch_plan::AdmissionPlan,
    ) -> std::result::Result<Vec<Live>, (anyhow::Error, Vec<Live>)> {
        use crate::launch_plan::LaneKey;
        let mut index = 0usize;
        while index < lives.len() {
            // A demoted hit takes a fresh admission and a full page window;
            // publish it per lane before the next plan round can wait.
            self.note_plan_progress();
            let slot = lives[index].slot;
            // The plan's key is the physical slot, which survives the
            // step-0 retirement of a sibling; the vector position does not.
            let decision = plan.restore(LaneKey::new(self.generation, slot as usize));
            let current =
                (lives[index].resume.prefix_len > 0).then_some(lives[index].resume.prefix_len);
            match (decision, current) {
                (Some(Some(len)), Some(current)) if len == current => {
                    index += 1;
                }
                (Some(Some(len)), None) => {
                    // The plan may only name a restore every rank reserved. A
                    // rank without it is a planning bug, and launching either
                    // ladder would corrupt the world: fail typed before any
                    // prefill.
                    let error = anyhow::anyhow!(
                        "the admission plan ordered a {len}-token restore for lane {slot} \
                         but this rank reserved none"
                    );
                    return Err((error, lives));
                }
                (None | Some(None), None) => {
                    index += 1;
                }
                (None | Some(None) | Some(Some(_)), Some(_)) => {
                    let lane = lives.remove(index);
                    match self.demote_wave_hit(lane, &mut lives) {
                        Ok(lane) => {
                            lives.insert(index, lane);
                            index += 1;
                        }
                        Err(error) => return Err((error, lives)),
                    }
                }
            }
        }
        Ok(lives)
    }

    pub(super) fn abandon_world_restore(&mut self, lane: &mut Live) {
        if lane.host_return_pending() {
            // A deferred return owns no resident entry to unpin. The host tier
            // holds its lease, row and image; abort only this lane's ticket,
            // then clear the provisional identity so the miss admission that
            // follows cannot be mistaken for the refused hit. Nothing was
            // published, so no reader can name these bytes.
            self.host_restore_abort_for(lane.slot);
            lane.host_origin = None;
            lane.resume.prefix_len = 0;
            lane.resume.prefix_slot = 0;
            lane.resume.snapshot_slot = 0;
            return;
        }
        if lane.host_origin.take().is_some() {
            // A local upload is not a world publication. Do not let this row
            // suppress the all-rank cold store as an already resident equal
            // span. Invalidation waits for the last reader to release it.
            self.invalidate_prefix_entry(
                lane.resume.prefix_slot,
                "ranks disagreed on host restore",
            );
        }
        self.prefix_abandon_prelaunch_lane(
            lane.slot,
            lane.prefix_ticket.take(),
            lane.resume.prefix_slot,
            lane.resume.snapshot_slot,
        );
    }

    /// Turn a reserved hit into the miss every rank will run: return the source
    /// pin and the snapshot row, take a fresh admission with `allow_hit=false`
    /// and lease the fresh window. Called before any prefill launch, so no
    /// device state has read the old restore.
    ///
    /// The fresh admission is keyed by the lane's **physical slot** (`lane.slot`),
    /// not by its position in `lives`: retirement leaves holes, and the epoch
    /// this admission issues must advance the row the device gates, never a
    /// sibling's (docs/384).
    pub(crate) fn demote_wave_hit(
        &mut self,
        mut lane: Live,
        siblings: &mut [Live],
    ) -> Result<Live> {
        let slot = lane.slot as usize;
        self.abandon_world_restore(&mut lane);
        let page_base = lane.resume.page_base;
        let admission = self
            .prefix_admit(
                PrefixRoute::ChatCompletions,
                siblings,
                slot,
                &lane.ids,
                lane.budget,
                lane.streaming,
                lane.reasoning_expected,
                &[],
                false,
                PrefixOwnership::Batch {
                    lane: slot,
                    max_batch: self.max_batch,
                    page_rebinding_measured: true,
                },
                page_base,
                false,
            )
            .map_err(|PrefixNoRow| anyhow::Error::new(SnapshotCapacity))?;
        lane.resume = admission.resume;
        lane.checkpoint_arm = admission.checkpoint_arm;
        lane.host_origin = admission.host_origin;
        lane.prefill_cohort = 1;
        lane.prefix_ticket = admission.ticket;
        lane.per_request.cache_owner = self
            .cache_events
            .adopt_admission(lane.per_request.cache_owner, admission.cache_owner);
        lane.prefix_view = admission.view;
        lane.cache_boundary = 0;
        lane.prefix_tag = 0;
        lane.pages.clear();
        lane.pool_lease = None;
        if self.kv_pool.is_none() {
            let ceiling = self.lane_page_ceiling(slot);
            if let Err(error) =
                self.lease_admission(siblings, &lane.ids, lane.budget, &mut lane.resume, ceiling)
            {
                self.prefix_abandon_prelaunch_lane(
                    lane.slot,
                    lane.prefix_ticket.take(),
                    lane.resume.prefix_slot,
                    lane.resume.snapshot_slot,
                );
                return Err(error);
            }
        }
        self.note_world_miss(lane.slot);
        Ok(lane)
    }

    /// Name the wave every following gated launch belongs to.
    ///
    /// The gate compares this generation with the peers' at every barrier, so a
    /// rank that is still in wave N when a peer has moved to wave N+1 fails
    /// typed instead of pairing the two. Untagged dispatches (a direct client
    /// on a rank's own port) use [`UNTAGGED_WAVE`]: every rank that serves such
    /// a request carries the same generation, so the ordinal still separates
    /// them.
    pub(crate) fn begin_wave(&mut self, generation: u64) {
        crate::planner_ledger::fleet::begin_wave(generation);
        // The wave names every gated launch and every step plan key. A plan
        // from the previous wave is not valid for the new one.
        self.wave_resident.invalidate();
        self.generation = generation;
        self.acct_taint();
        self.current_plan = None;
        // A new wave has no previous round to inherit a decode gap from.
        if let Some(trace) = self.round_trace.as_mut() {
            trace.reset();
        }
        // A launch's graph is consumed by its drain; a fenced launch's entry
        // would otherwise outlive the wave it was named for.
        self.dense_launch_graphs.clear();
        // A wave that aborted between a read and its commit leaves the
        // post-sync guard half-open. The next wave starts a fresh round.
        self.spec_post_sync_tail = PostSyncTail::default();
        self.spec_next_step = None;
        self.spec_prepared_step_used = false;
        // No launch in this wave will run a successor staged for the previous
        // one. Fence it here: the armed Engram ticket must leave the delivery
        // FIFO head and the serving stream must be ordered after its queued
        // H2D copies before the new wave stages anything over those planes.
        self.abandon_prepared_successor();
        // A fenced successor's host bytes outlive the copies a previous wave
        // queued. Reap the ones the staging event proves consumed; the rest
        // stay owned until a later boundary or the drop.
        self.reap_fenced_specs();
        // A round the previous wave's plan named is not valid for this one;
        // the new wave's step-0 plan names its own (or none).
        self.spec_round = None;
        self.wide_round = None;
        self.legacy_round = None;
        self.fallback_round = false;
        self.projected_wide = None;
        // A refused row belongs to the lane that read it. A wave starts with
        // fresh lanes, so its step-0 report cannot inherit a previous wave's
        // fact: the facts live on the `Live`, not in a serving-wide set.
        // An armed fault-injection skew counts this wave's gated entries.
        self.gate_entries.set(0);
        // A CPU replay has no world and no launch gate; the same call is a
        // no-op on a real context without a gate attached.
        #[cfg(test)]
        if self.s.session.is_none() {
            return;
        }
        self.s.cuda.set_launch_generation(generation);
    }

    /// Vote on one wave's admitted/refused set at the world gate before any
    /// launch. Every rank calls this exactly once per wave; a rank that refused
    /// or admitted a different cohort votes a different fingerprint and gets the
    /// typed `ShapeMismatch` immediately. A rank that skips the vote (or makes
    /// one its peers do not) shifts its launch ordinal and gets the typed
    /// `IdentityMismatch` at the next barrier. Outside a world the gate is
    /// absent and this is a no-op.
    pub(crate) fn vote_wave(&mut self, fingerprint: BatchFingerprint) -> Result<()> {
        // A cohort no front tagged has no peers in the world's ordered launch
        // stream: its vote can never pair, and the gate parks until the
        // deadline and poisons every rank (replay 6, #464). Refuse before any
        // entry, on every boot, so the decision is testable without a device.
        if let Some(refusal) =
            untagged_cohort_refusal(self.rank_world().as_deref(), self.generation)
        {
            return Err(refusal.into());
        }
        let graph = self.gate_graph("vote");
        // A CPU replay has no world and no launch gate; the same call is a no-op
        // on a real context without a gate attached. SIM4 installs a
        // thread-local hook so the replay drives the real gate and records the
        // vote in the rank's ordered launch sequence.
        #[cfg(test)]
        if self.s.session.is_none() {
            if let Some(result) = crate::serve::sim4::gate_launch(self, fingerprint, graph) {
                if result.is_ok() {
                    self.acct_gate();
                }
                return result;
            }
            return Ok(());
        }
        let voted = self.s.cuda.wait_launch_gate(graph, fingerprint);
        if voted.is_ok() {
            self.acct_gate();
        }
        voted
    }

    /// Vote the cohort a settlement leaves behind before the step can launch.
    ///
    /// [`Self::decode_step_ready`] votes a changed live set before its first
    /// launch, but the prefetched path returns into
    /// [`Self::drain_dense_inflight`] before that vote, and the drain's
    /// successor prefetch launches under `launch_fingerprint`. Without this, a
    /// rank-local `-1` settles one lane and then prefetches N-1 rows under the
    /// old N-lane fingerprint: a peer that still holds the lane prefetches N
    /// rows under the same fingerprint, so the gate sees one shape while the
    /// ranks run different cohorts.
    pub(crate) fn vote_settled_cohort(&mut self, live: &[Live]) -> Result<()> {
        let fingerprint = self.wave_fingerprint(live)?;
        if self.launch_fingerprint != Some(fingerprint) {
            self.vote_wave(fingerprint)?;
            self.launch_fingerprint = Some(fingerprint);
        }
        Ok(())
    }

    /// Vote a pre-cohort failure before returning it. A rank that fails before
    /// the admission vote must still meet its peers at the gate: if they
    /// admitted a cohort, the refused(0) shape is a typed mismatch and the world
    /// fails closed instead of leaving them to wait out the launch deadline.
    /// If every rank failed the same way, the refusal vote releases and the
    /// failure stays lane-local.
    pub(crate) fn fail_before_wave_admission(&mut self, error: anyhow::Error) -> BatchFailure {
        match self.vote_wave(BatchFingerprint::refused(0)) {
            Ok(()) => BatchFailure::Lane(error),
            Err(gate) => BatchFailure::Wave(gate.context(format!(
                "a peer reached wave admission while this rank failed first: {error:#}"
            ))),
        }
    }
}

#[cfg(test)]
mod step_plan_opt_tests {
    use super::*;
    use crate::launch_plan::plan_step;

    fn dense_wave_lanes(count: i64) -> Vec<Live> {
        (0..count)
            .map(|slot| {
                let (conn, _client) = tests::pair();
                let mut lane = tests::test_live(conn);
                lane.slot = slot;
                lane.ids = Arc::new(vec![1]);
                lane.steps = 0;
                lane.budget = 4096;
                lane.pending = 0;
                lane.streaming = false;
                lane
            })
            .collect()
    }

    #[test]
    fn follower_plan_report_skips_cover_without_changing_world_step_plan() {
        let mut leader = tests::replay_serving(false, &[], false);
        leader.world = true;
        leader.rank = 0;
        leader.decode_wave = DecodeWave::Cover;
        leader.contracts.model = tests::lookahead_model();
        leader.test_lookahead_session = Some((2, true));

        let mut follower = tests::replay_serving(false, &[], false);
        follower.world = true;
        follower.rank = 1;
        follower.decode_wave = DecodeWave::Cover;
        follower.contracts.model = tests::lookahead_model();
        follower.test_lookahead_session = Some((2, true));

        let leader_lanes = dense_wave_lanes(8);
        let follower_lanes = dense_wave_lanes(8);
        let empty = std::collections::BTreeSet::new();

        let leader_report = leader.plan_report(&leader_lanes, &[], 5, false, &empty);
        let follower_report = follower.plan_report(&follower_lanes, &[], 5, false, &empty);
        assert_eq!(leader_report.cover.len(), 1);
        assert_eq!(leader_report.cover[0].width, 8);
        assert!(
            follower_report.cover.is_empty(),
            "TP followers skip computing cover because plan_step only reads leader.cover"
        );
        assert!(leader_report.prefetch_allowed);
        assert!(follower_report.prefetch_allowed);
        assert_eq!(leader_report.prefetch_graph.as_deref(), Some("decode8"));
        assert_eq!(follower_report.prefetch_graph.as_deref(), Some("decode8"));

        let mut follower_with_cover = follower_report.clone();
        follower_with_cover.cover = follower.planned_cover(&follower_lanes, &[]);
        assert_eq!(
            plan_step(&[leader_report.clone(), follower_report]),
            plan_step(&[leader_report, follower_with_cover]),
        );
    }

    #[test]
    fn device_pending_page_does_not_hide_host_token_inputs() {
        let lanes = dense_wave_lanes(4);
        let refs: Vec<&Live> = lanes.iter().collect();
        for (source, allowed) in [(7, false), (8, false), (9, false), (10, true)] {
            let mut serving = tests::replay_serving(false, &[], false);
            serving.contracts.model = tests::lookahead_model();
            serving.decode_wave = DecodeWave::Cover;
            serving.test_lookahead_session = Some((2, true));
            let graph = serving
                .contracts
                .model
                .graphs
                .iter_mut()
                .find(|g| g.name == "decode4")
                .unwrap();
            graph.inputs.push(ember_core::ContractInput {
                name: "submission_input".into(),
                source,
                indexing: 0,
                value_offset: 0,
                padding: 0,
                tensor: None,
            });
            assert!(crate::contract_stage::consumes_pending_page(graph));
            assert_eq!(serving.dense_lookahead_possible(&refs, "decode4"), allowed);
            assert_eq!(
                serving.dense_lookahead_possible_slice(&lanes, "decode4"),
                allowed
            );
            assert_eq!(
                serving.dense_lookahead_refusal(&refs, "decode4"),
                (!allowed).then_some("the decode graph hosts the pending token as an input")
            );
            let report = serving.plan_report(&lanes, &[], 5, false, &Default::default());
            assert_eq!(report.prefetch_allowed, allowed);
            assert_eq!(
                report.prefetch_graph.as_deref(),
                allowed.then_some("decode4")
            );
        }
    }

    #[test]
    fn lookahead_possible_matches_refusal_across_modes_and_refusals() {
        let mut serving = tests::replay_serving(false, &[], false);
        serving.contracts.model = tests::lookahead_model();
        serving.decode_wave = DecodeWave::Cover;
        serving.test_lookahead_session = Some((2, true));

        let lanes = dense_wave_lanes(4);
        let refs: Vec<&Live> = lanes.iter().collect();
        assert_eq!(
            serving.dense_lookahead_possible(&refs, "decode4"),
            serving.dense_lookahead_refusal(&refs, "decode4").is_none()
        );
        assert!(serving.dense_lookahead_possible(&refs, "decode4"));

        // Deterministic boot denies lookahead even though refusal is None.
        serving.deterministic = true;
        assert!(!serving.dense_host_preview_allowed());
        assert!(!serving.dense_lookahead_possible(&refs, "decode4"));
        serving.deterministic = false;

        // Join active refuses both.
        serving.admission_join_active = true;
        assert!(!serving.dense_host_preview_allowed());
        assert_eq!(
            serving.dense_lookahead_refusal(&refs, "decode4"),
            Some("a continuous join is pending or prefilling")
        );
        assert!(!serving.dense_lookahead_possible(&refs, "decode4"));
        serving.admission_join_active = false;

        // Host planning is legal even when device lookahead would clobber
        // the only completion row or cannot select the next frame.
        serving.test_lookahead_session = Some((1, true));
        assert!(serving.dense_host_preview_allowed());
        assert_eq!(
            serving.dense_lookahead_refusal(&refs, "decode4"),
            Some("the completion table has one frame")
        );
        assert!(!serving.dense_lookahead_possible(&refs, "decode4"));
        serving.test_lookahead_session = Some((2, false));
        assert!(serving.dense_host_preview_allowed());
        assert_eq!(
            serving.dense_lookahead_refusal(&refs, "decode4"),
            Some("no frame_index buffer")
        );
        assert!(!serving.dense_lookahead_possible(&refs, "decode4"));
        serving.test_lookahead_session = Some((2, true));

        // Unknown graph refuses both.
        assert_eq!(
            serving.dense_lookahead_refusal(&refs, "decode999"),
            Some("the graph has no contract")
        );
        assert!(!serving.dense_lookahead_possible(&refs, "decode999"));
    }

    #[test]
    fn planned_groups_and_cover_launches_match_unsorted_and_sorted_waves() {
        let mut serving = tests::replay_serving(false, &[], false);
        serving.decode_wave = DecodeWave::Cover;
        serving.contracts.model = tests::lookahead_model();
        let mut lanes = dense_wave_lanes(4);
        let empty = std::collections::BTreeSet::new();
        let report = serving.plan_report(&lanes, &[], 1, false, &empty);
        let plan = std::sync::Arc::new(plan_step(&[report]));
        serving.current_plan = Some(plan);

        assert_eq!(serving.planned_groups(&lanes), Some(vec![4]));
        assert_eq!(
            serving.planned_cover_launches(&lanes),
            Some(Ok(vec![crate::decode_cover::CoverLaunch {
                width: 4,
                live: 4
            }]))
        );

        // Reversing live order must fail planned_groups (admission order changed)
        // while planned_cover_launches sorts slots back to ascending order.
        lanes.reverse();
        assert_eq!(serving.planned_groups(&lanes), None);
        assert_eq!(
            serving.planned_cover_launches(&lanes),
            Some(Ok(vec![crate::decode_cover::CoverLaunch {
                width: 4,
                live: 4
            }]))
        );
    }

    #[test]
    fn single_width_fast_paths_and_cached_plan_report_match_full_paths() {
        let mut serving = tests::replay_serving(false, &[], false);
        serving.decode_wave = DecodeWave::Cover;
        serving.contracts.model = tests::lookahead_model();
        let mut lanes = dense_wave_lanes(4);
        let empty = std::collections::BTreeSet::new();

        // Repeated steady plan_report calls reuse the cached single-group
        // cover Arc and prefetch graph Arc.
        let r1 = serving.plan_report(&lanes, &[], 1, false, &empty);
        let r2 = serving.plan_report(&lanes, &[], 2, false, &empty);
        assert!(
            r1.cover.ptr_eq(&r2.cover),
            "steady leader plan_report must reuse cached single-group cover Arc"
        );
        let plan = std::sync::Arc::new(plan_step(&[r1]));
        serving.current_plan = Some(plan);

        // Single-group exact match: zero-alloc single-width helpers match full paths.
        assert_eq!(serving.planned_single_width(&lanes), Some(4));
        assert_eq!(serving.planned_groups(&lanes), Some(vec![4]));
        assert_eq!(serving.dense_single_cover_width(&lanes).unwrap(), Some(4));
        assert_eq!(
            serving.dense_cover_launches(&lanes).unwrap(),
            vec![crate::decode_cover::CoverLaunch { width: 4, live: 4 }]
        );

        // Reversed admission order: planned_single_width returns None just like
        // planned_groups, while dense_single_cover_width sorts slots and still matches.
        lanes.reverse();
        assert_eq!(serving.planned_single_width(&lanes), None);
        assert_eq!(serving.planned_groups(&lanes), None);
        assert_eq!(serving.dense_single_cover_width(&lanes).unwrap(), Some(4));
        assert_eq!(
            serving.dense_cover_launches(&lanes).unwrap(),
            vec![crate::decode_cover::CoverLaunch { width: 4, live: 4 }]
        );

        // Multi-group cover: both single-width helpers return None so callers
        // fall through to the multi-group path.
        lanes.reverse();
        let multi_plan = std::sync::Arc::new(crate::launch_plan::StepPlan {
            cover: vec![
                crate::launch_plan::CoverGroup {
                    slots: vec![0, 1].into(),
                    width: 2,
                },
                crate::launch_plan::CoverGroup {
                    slots: vec![2, 3].into(),
                    width: 2,
                },
            ]
            .into(),
            ..crate::launch_plan::StepPlan::default()
        });
        serving.current_plan = Some(multi_plan);
        assert_eq!(serving.planned_single_width(&lanes), None);
        assert_eq!(serving.planned_groups(&lanes), Some(vec![2, 2]));
        assert_eq!(serving.dense_single_cover_width(&lanes).unwrap(), None);
        assert_eq!(
            serving.dense_cover_launches(&lanes).unwrap(),
            vec![
                crate::decode_cover::CoverLaunch { width: 2, live: 2 },
                crate::decode_cover::CoverLaunch { width: 2, live: 2 },
            ]
        );
    }

    #[test]
    fn slot_map_from_unsorted_and_extend_vacant_match_btree_oracle() {
        use crate::launch_plan::{SlotMap, INLINE_SLOT_MAP_CAP};
        use std::collections::BTreeMap;

        let mut x: u64 = 0x517c_c1b7_2722_0a95;
        let mut next_u64 = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };

        // 1. Sizes across empty, inline (<=32), spill (33), C512 (128), C2048 (512), >1024 (1100)
        //    under sorted, reversed, churned, duplicate, and extreme-i64 patterns.
        let patterns: Vec<(Vec<(i64, usize)>, Vec<(i64, usize)>)> = vec![
            (vec![], vec![]),
            (vec![], vec![(5, 1), (2, 2), (5, 3), (2, 4)]),
            (
                vec![(i64::MIN, 1), (0, 2), (i64::MAX, 3)],
                vec![(i64::MIN, 9), (-1, 4), (i64::MAX, 8)],
            ),
            (
                (0..INLINE_SLOT_MAP_CAP as i64)
                    .rev()
                    .map(|k| (k, k as usize))
                    .collect(),
                vec![],
            ),
            (
                (0..=INLINE_SLOT_MAP_CAP as i64)
                    .rev()
                    .map(|k| (k, k as usize * 3))
                    .collect(),
                (20..40).map(|k| (k, 9999)).collect(),
            ),
            (
                (0..512i64)
                    .map(|i| (((i * 197 + 13) % 512), i as usize))
                    .collect(),
                (480..544i64)
                    .map(|i| (((i * 37) % 600), 10_000 + i as usize))
                    .collect(),
            ),
            // Exceeds UNIQUE_BITS (1024) + contains duplicates in both live & joining.
            (
                (0..1100usize)
                    .map(|i| ((next_u64() % 1050) as i64 - 10, i))
                    .collect(),
                (0..200usize)
                    .map(|i| ((next_u64() % 1150) as i64 - 20, 50_000 + i))
                    .collect(),
            ),
            // Strictly ascending live + strictly ascending higher joining fast path.
            (
                (0..128i64).map(|k| (k, k as usize)).collect(),
                (128..160i64).map(|k| (k, k as usize + 1000)).collect(),
            ),
        ];

        for (live_entries, join_entries) in patterns {
            let mut oracle: BTreeMap<i64, usize> = BTreeMap::new();
            for &(k, v) in &live_entries {
                oracle.insert(k, v);
            }
            for &(k, v) in &join_entries {
                oracle.entry(k).or_insert(v);
            }

            let cap = live_entries.len() + join_entries.len();
            let mut map = SlotMap::from_unsorted_with_capacity(cap, live_entries.iter().copied());
            if cap <= INLINE_SLOT_MAP_CAP {
                assert!(map.is_inline(), "cap {cap} should stay inline");
            }
            map.extend_vacant_unsorted(join_entries.iter().copied());

            let got: Vec<(i64, usize)> = map.iter().map(|(&k, &v)| (k, v)).collect();
            let exp: Vec<(i64, usize)> = oracle.into_iter().collect();
            assert_eq!(got, exp);
            assert!(got.windows(2).all(|w| w[0].0 < w[1].0));
        }
    }

    #[test]
    fn wide_multi_group_cover_reuse_and_validation_match_reference() {
        let mut serving = tests::replay_serving(false, &[], false);
        serving.world = true;
        serving.rank = 0;
        serving.decode_wave = DecodeWave::Cover;
        serving.contracts.model = tests::lookahead_model();
        serving.test_lookahead_session = Some((2, true));

        let empty = std::collections::BTreeSet::new();
        // L = 128 exceeds the old INLINE=64 cliff and uses multi-group cover on lookahead_model.
        let mut lanes = dense_wave_lanes(128);
        let r1 = serving.plan_report(&lanes, &[], 1, false, &empty);
        let p1 = std::sync::Arc::new(plan_step(std::slice::from_ref(&r1)));
        serving.install_step_plan(&p1);

        let r2 = serving.plan_report(&lanes, &[], 2, false, &empty);
        assert!(
            r1.cover.ptr_eq(&r2.cover),
            "steady multi-group leader plan_report must reuse current_plan.cover Arc"
        );
        let fp_sorted = serving.wave_fingerprint(&lanes).unwrap();
        let single_sorted = serving.dense_single_cover_width(&lanes).unwrap();
        let launches_sorted = serving.planned_cover_launches(&lanes).unwrap().unwrap();
        assert_eq!(
            single_sorted,
            (launches_sorted.len() == 1).then(|| launches_sorted[0].width)
        );
        assert_eq!(
            launches_sorted.iter().map(|l| l.live).sum::<usize>(),
            lanes.len()
        );

        // Churned admission order must produce identical cover Arc, fingerprint, and launches.
        lanes.reverse();
        let r3 = serving.plan_report(&lanes, &[], 3, false, &empty);
        assert!(
            r1.cover.ptr_eq(&r3.cover),
            "churned multi-group leader plan_report with same slot set must reuse cover Arc"
        );
        assert_eq!(serving.wave_fingerprint(&lanes).unwrap(), fp_sorted);
        assert_eq!(
            serving.dense_single_cover_width(&lanes).unwrap(),
            single_sorted
        );
        assert_eq!(
            serving.planned_cover_launches(&lanes).unwrap().unwrap(),
            launches_sorted
        );

        // Trimmed subset (retiring one lane) must still validate via fallback path.
        lanes.pop();
        let trimmed = serving.planned_cover_launches(&lanes).unwrap().unwrap();
        assert_eq!(trimmed.iter().map(|l| l.live).sum::<usize>(), 127);

        // Unplanned slot must still fail closed with CoverFailure::UnplannedRow.
        lanes[0].slot = 9999;
        assert_eq!(
            serving.dense_single_cover_width(&lanes),
            Err(crate::launch_plan::CoverFailure::UnplannedRow { slot: 9999 })
        );
    }

    #[test]
    fn mtp_costs_and_round_costs_reuse_arc_until_mutated() {
        let mut leader = tests::replay_serving(false, &[], false);
        leader.world = true;
        leader.rank = 0;
        leader.decode_wave = DecodeWave::Cover;
        leader.contracts.model = tests::lookahead_model();
        leader.mtp_catalog = Some(crate::serve::sim4::SimWideSpec::rehearsal().catalogue);
        leader
            .mtp_costs
            .observe_dense(4, 2_500, crate::mtp_serve::RoundKind::Steady);

        let mut follower = tests::replay_serving(false, &[], false);
        follower.world = true;
        follower.rank = 1;
        follower.decode_wave = DecodeWave::Cover;
        follower.contracts.model = tests::lookahead_model();
        follower.mtp_catalog = Some(crate::serve::sim4::SimWideSpec::rehearsal().catalogue);

        let lanes = dense_wave_lanes(4);
        let empty = std::collections::BTreeSet::new();

        let rl1 = leader.plan_report(&lanes, &[], 1, false, &empty);
        let rf1 = follower.plan_report(&lanes, &[], 1, false, &empty);
        let p1 = std::sync::Arc::new(plan_step(&[rl1, rf1]));
        leader.install_step_plan(&p1);
        follower.install_step_plan(&p1);

        // Steady step 2: nothing changed -> both Arcs must be pointer-identical.
        let rl2 = leader.plan_report(&lanes, &[], 2, false, &empty);
        assert!(std::sync::Arc::ptr_eq(
            rl2.costs.as_ref().unwrap(),
            p1.costs.as_ref().unwrap()
        ));
        assert!(std::sync::Arc::ptr_eq(
            rl2.round_costs.as_ref().unwrap(),
            p1.round_costs.as_ref().unwrap()
        ));
        let rf2 = follower.plan_report(&lanes, &[], 2, false, &empty);
        let p2 = std::sync::Arc::new(plan_step(&[rl2, rf2]));
        leader.install_step_plan(&p2);
        follower.install_step_plan(&p2);
        assert_eq!(follower.mtp_costs, leader.mtp_costs);
        assert_eq!(follower.mtp_round_costs, leader.mtp_round_costs);

        // Mutate leader's mtp_costs and measured_round_costs -> fresh Arcs must be published.
        leader
            .mtp_costs
            .observe_dense(8, 3_000, crate::mtp_serve::RoundKind::Steady);
        leader.measured_round_costs.rounds += 1;
        let rl3 = leader.plan_report(&lanes, &[], 3, false, &empty);
        assert!(!std::sync::Arc::ptr_eq(
            rl3.costs.as_ref().unwrap(),
            p2.costs.as_ref().unwrap()
        ));
        assert!(!std::sync::Arc::ptr_eq(
            rl3.round_costs.as_ref().unwrap(),
            p2.round_costs.as_ref().unwrap()
        ));
        assert_eq!(
            **rl3.costs.as_ref().unwrap(),
            leader.mtp_costs.with_width_model(&leader.mtp_round_costs)
        );
        assert_eq!(
            **rl3.round_costs.as_ref().unwrap(),
            leader.measured_round_costs
        );
        let rf3 = follower.plan_report(&lanes, &[], 3, false, &empty);
        let p3 = std::sync::Arc::new(plan_step(&[rl3, rf3]));
        leader.install_step_plan(&p3);
        follower.install_step_plan(&p3);
        assert_eq!(follower.mtp_costs, leader.mtp_costs);
        assert_eq!(follower.mtp_round_costs, leader.mtp_round_costs);
    }
}
