//! `launch_dense_step`, prefetch/drain and `commit_dense_publications`; moved out of `serve.rs` unchanged (wave 0).
use super::*;

/// The round trace keeps one metadata entry per dense launch until its drain.
/// A failed sequence can leave an entry behind, so cap the map; normal traffic
/// holds at most the current step's launches and their predecessor.
const MAX_DENSE_LAUNCH_TRACE: usize = 64;

mod prepared;
mod resident;
#[cfg(test)]
use resident::can_skip_plan_grammar_masks;
pub(crate) use resident::DenseResident;
use resident::{
    is_dense_resident_eligible, pack_dense_step_from_raw, DenseRawMeta, DenseWriteSource,
    ZERO_STAGING_PAGE,
};
#[cfg(test)]
use resident::{
    pack_dense_step_into_arena, vmm_has_aliased_staging, DenseArenaSink, DensePendingOp,
    DenseResidentValue,
};

impl Live {
    pub(super) fn dense_input_row(
        &self,
        committed_steps: u32,
        extra_steps: u32,
    ) -> crate::contract_stage::BatchLane {
        crate::contract_stage::BatchLane {
            slot: self.slot,
            state_slot: self.state_slot,
            generation: self.resume.generation,
            consumed: self.ids.len() as i64 + i64::from(committed_steps) + i64::from(extra_steps),
            pending: self.pending,
            tokens: vec![self.pending.max(0) as u32],
            pages: self.pages.clone(),
            sampling: self.sampling.clone(),
            budget: self.budget,
        }
    }

    pub(super) fn dense_input_row_ref<'a>(
        &'a self,
        committed_steps: u32,
        extra_steps: u32,
        token: &'a [u32; 1],
    ) -> crate::contract_stage::BatchLaneRef<'a> {
        crate::contract_stage::BatchLaneRef {
            slot: self.slot,
            state_slot: self.state_slot,
            generation: self.resume.generation,
            consumed: self.ids.len() as i64 + i64::from(committed_steps) + i64::from(extra_steps),
            pending: self.pending,
            tokens: token,
            pages: &self.pages,
            sampling: &self.sampling,
            budget: self.budget,
        }
    }
}

// A device pending page does not exclude an additional host token input.
// On decode even PromptToken (7) reads lane.pending, just like PendingToken
// (8) and PromptAndPendingToken (9). A successor cannot know that token yet.
fn hosts_decode_token(contract: &ember_core::GraphContract) -> bool {
    contract
        .inputs
        .iter()
        .any(|input| matches!(input.source, 7..=9))
}

impl Serving {
    // Pure host planning never touches a completion row. Only an actual
    // successor launch needs a second frame and an addressable frame index.
    #[inline]
    pub(super) fn dense_host_preview_allowed(&self) -> bool {
        !self.deterministic && !self.admission_join_active && self.logits_dump.is_none()
    }

    /// O(1) boot/wave preconditions for a prefetched dense step, evaluated
    /// before collecting eligible lanes or scanning `model.graphs`.
    #[inline]
    pub(crate) fn dense_lookahead_boot_possible(&self) -> bool {
        if !self.dense_host_preview_allowed() {
            return false;
        }
        let (has_session, frames, frame_index) = self.lookahead_completion_facts();
        has_session && frame_index && frames.is_some_and(|count| count >= 2)
    }

    /// Lane-only preconditions for a prefetched dense step, evaluated before
    /// selecting a decode graph or running `cover_plan`.
    pub(crate) fn dense_lookahead_lanes_possible(&self, live: &[&Live]) -> bool {
        if live.is_empty() || wave_runs_spec(live) {
            return false;
        }
        let check_pool = self.kv_pool.is_some();
        let page = self.page_tokens.max(1);
        for &lane in live {
            if lane.logprobs.is_some()
                || lane.grammar.is_some()
                || (check_pool && lane_grows_page(lane, page))
            {
                return false;
            }
        }
        true
    }

    /// Graph-side preconditions for a prefetched dense step. `known_single_launch`
    /// skips recomputing `planned_decode_launches` when the caller already knows
    /// the policy stages one launch (e.g. a single-launch `cover` or `padded`
    /// selection).
    pub(crate) fn dense_lookahead_graph_possible(
        &self,
        lanes: usize,
        graph: &str,
        known_single_launch: bool,
    ) -> bool {
        if !known_single_launch
            && planned_decode_launches(
                self.decode_wave,
                &self.contracts.model,
                lanes,
                &self.decode_exclude,
                &self.decode_costs,
            ) > 1
        {
            return false;
        }
        let Some(contract) = self
            .contracts
            .model
            .graphs
            .iter()
            .find(|contract| contract.name == graph)
        else {
            return false;
        };
        contract.pending_token.as_deref() == Some("request_pending_token")
            && crate::contract_stage::consumes_pending_page(contract)
            && !hosts_decode_token(contract)
    }

    /// Whether the dense path can launch the next step before committing this
    /// one. It requires a package whose decode graph takes its next token from
    /// the device's pending page (so the host does not stage the token), a
    /// double-buffered completion table (so the prefetched launch cannot
    /// overwrite the rows being committed), and lanes whose state is wholly
    /// host-independent between steps (no logprob, grammar or speculative
    /// sidecar).
    pub(crate) fn dense_lookahead_possible(&self, live: &[&Live], graph: &str) -> bool {
        // Deterministic run: a prefetched step overlaps staging with the
        // previous launch. That is timing, not arithmetic, but the diagnostic
        // mode removes every overlap so a divergence is the graph's.
        self.dense_lookahead_boot_possible()
            && self.dense_lookahead_lanes_possible(live)
            && self.dense_lookahead_graph_possible(live.len(), graph, false)
    }

    /// Zero-allocation slice counterpart to [`Self::dense_lookahead_possible`].
    pub(crate) fn dense_lookahead_possible_slice(&self, live: &[Live], graph: &str) -> bool {
        if !self.dense_lookahead_boot_possible() || live.is_empty() || wave_runs_spec(live) {
            return false;
        }
        let check_pool = self.kv_pool.is_some();
        let page = self.page_tokens.max(1);
        for lane in live {
            if lane.logprobs.is_some()
                || lane.grammar.is_some()
                || (check_pool && lane_grows_page(lane, page))
            {
                return false;
            }
        }
        self.dense_lookahead_graph_possible(live.len(), graph, false)
    }

    /// The session facts the dense-lookahead verdict reads: whether this boot
    /// has a CUDA session and, when it does, the completion table's frame
    /// count and whether the plan exposes `frame_index`.
    ///
    /// A CPU replay has no device, so the four-rank agreement tests substitute
    /// the two package facts a device would publish (`test_lookahead_session`).
    /// Production reads the loaded plan and has no override.
    pub(crate) fn lookahead_completion_facts(&self) -> (bool, Option<usize>, bool) {
        #[cfg(test)]
        if let Some((frames, frame_index)) = self.test_lookahead_session {
            return (true, Some(frames), frame_index);
        }
        if self.s.session.is_none() {
            return (false, None, false);
        }
        (
            true,
            self.s.staging.record_layout.map(|layout| layout.frames()),
            self.s.staging.frame_index_va.is_some(),
        )
    }

    /// The first fact that rules out a prefetched dense step, or `None` when it
    /// is allowed. Kept separate so the hot predicate stays a bare verdict and
    /// a test can name the refusing fact directly.
    ///
    /// One lane is a valid wave: the successor's row fits the other completion
    /// frame and its input token is the device pending page, so the predicate
    /// must not require a companion lane. Requiring one made a lone active
    /// sequence run `stage -> launch -> sync -> readback -> commit -> next
    /// plan` with no overlap at all.
    #[cfg(test)]
    pub(crate) fn dense_lookahead_refusal(
        &self,
        live: &[&Live],
        graph: &str,
    ) -> Option<&'static str> {
        // A pooled lane grows its page table at a boundary whose next token
        // crosses a page the lane does not own yet. A prefetched successor is
        // launched before that boundary grows the table, so it would launch a
        // shorter page row than the lane needs — and the successor writes one
        // token further than this step, so the rule reads its token. The
        // growth is a host-known fact about this lane set (the same
        // `pages_through` rule `grow_planned_decode_pages` applies), so only
        // the boundaries that actually grow are refused: a lane crosses its
        // page boundary once per `page_tokens` steps, and refusing every step
        // cost the whole successor overlap under the session cache's auto-paged
        // pool — continuous admission's steady state after the flip
        // (`docs/491`).
        if self.kv_pool.is_some() && pooled_lane_grows_page(live, self.page_tokens) {
            return Some("a pooled lane grows its page table at this boundary");
        }
        // Check facts in the exact precedence order of `dense_lookahead_verdict`,
        // skipping `planned_decode_launches` and `model.graphs` scans whenever an
        // earlier precondition already refuses.
        if live.is_empty() {
            return Some("no live lane");
        }
        if self.admission_join_active {
            return Some("a continuous join is pending or prefilling");
        }
        let (has_session, frames, frame_index) = self.lookahead_completion_facts();
        if !has_session {
            return Some("no CUDA session");
        }
        if self.logits_dump.is_some() {
            return Some("the logits dump reads the stream");
        }
        // A lookahead launch is one graph. A lane count that the configured
        // policy stages as several launches must keep that ladder:
        // prefetching one wider graph would change the per-token launch
        // count (#257). This is the policy's launch count, not the
        // exact-width ladder's: a `cover` boot stages one padded launch for
        // 31 rows, and the prefetched successor stages the same graph.
        if planned_decode_launches(
            self.decode_wave,
            &self.contracts.model,
            live.len(),
            &self.decode_exclude,
            &self.decode_costs,
        ) > 1
        {
            return Some("the decode policy stages more than one launch");
        }
        if live.iter().any(|lane| lane.logprobs.is_some()) {
            return Some("a lane requests logprobs");
        }
        if live.iter().any(|lane| lane.grammar.is_some()) {
            return Some("a lane has a grammar");
        }
        // Only the step that runs the speculative arm refuses the
        // successor: a sidecar lane inside a dense wave is staged by the
        // dense step like any other lane, so the prefetch is still its
        // successor (#609 comment 27049: the 15-lane mixed round's
        // prefetch share fell 482/517 → 294/516 and it cost 22.12 ms
        // against 17.34 ms).
        if wave_runs_spec(live) {
            return Some("a lane has an MTP sidecar");
        }
        let Some(contract) = self
            .contracts
            .model
            .graphs
            .iter()
            .find(|contract| contract.name == graph)
        else {
            return Some("the graph has no contract");
        };
        let Some(frames) = frames else {
            return Some("no completion_records layout");
        };
        if frames < 2 {
            return Some("the completion table has one frame");
        }
        if !frame_index {
            return Some("no frame_index buffer");
        }
        if contract.pending_token.as_deref() != Some("request_pending_token") {
            return Some("the decode graph has no pending-token state view");
        }
        if !crate::contract_stage::consumes_pending_page(contract) {
            return Some("the decode graph does not consume the pending page");
        }
        if hosts_decode_token(contract) {
            return Some("the decode graph hosts the pending token as an input");
        }
        None
    }

    /// The two ownership tags a dense row must still see when it is committed:
    /// the pinned cache entry's lease tag for the restored prefix half, and the
    /// lane's own suffix lease tag. A miss has no prefix half (0). Captured at
    /// launch, before the device reads a page; a later re-lease changes the
    /// pool's tag and makes the row fail the read-time check.
    pub(crate) fn dense_row_tags(&self, lane: &Live) -> (u64, u64) {
        // Both tags are lane-local: `stage_batch` captured the entry's epoch
        // when it verified the staged list, and the suffix lease carries its
        // own. Looking the entry up here would fail during a wave decode,
        // whose driver momentarily moves `cached` into `decode_or_abandon`:
        // every hit would then capture tag 0 for its prefix half and fail its
        // own commit. The pinned entry cannot be re-leased or extended while
        // this lane reads it, so the captured tag is the launch's tag.
        let lease = lane.pool_lease.as_ref().map(PageLease::tag).unwrap_or(0);
        (lane.prefix_tag, lease)
    }

    /// The per-row state for the owned step, or `None` when this group must
    /// keep the signed graph's kernels.
    ///
    /// A `decodeN` graph's declared width is a hard bound and the step never
    /// widens it: a lone `decode4` serving three lanes stays on the package's
    /// kernels. The rows themselves are the stager's own inputs (physical
    /// slot + consumed position); a negative or repeated slot is a staging
    /// invariant violation and refuses the step rather than launching a frame
    /// the stager could not have meant.
    pub(crate) fn owned_decode_rows_refs(
        &mut self,
        graph: &str,
        lanes: &[crate::contract_stage::BatchLaneRef<'_>],
    ) -> Result<Option<Vec<crate::decode_batch::Row>>> {
        if !self.decode_step.ember() {
            return Ok(None);
        }
        let refusal = match crate::decode_batch::graph_width(graph) {
            None => format!("{graph} is not a decodeN graph"),
            Some(width) if width as usize != lanes.len() => format!(
                "{graph} declares {width} row(s) but this group has {}",
                lanes.len()
            ),
            Some(_) => {
                let rows = crate::decode_batch::rows_for_lane_refs(lanes)
                    .map_err(|refusal| anyhow::anyhow!("decode step rows: {}", refusal.reason()))?;
                return Ok(Some(rows));
            }
        };
        if self.decode_step_refusals.insert(graph.to_string()) {
            serve_err!("[  warn  ] Decode step.  {graph} keeps the package's kernels: {refusal}");
        }
        Ok(None)
    }

    /// Copy `request_pending_token` into the rank's device scratch on the
    /// serving stream, before the successor prefetch is staged. Returns whether
    /// a snapshot was taken (the package declares the page).
    fn begin_pending_snapshot(&mut self) -> Result<bool> {
        #[cfg(test)]
        if self.pending_snapshot_probe.is_some() {
            return Ok(true);
        }
        let scratch = match &mut self.pending_page_scratch {
            Some(scratch) => scratch,
            empty @ None => {
                let Some((source, bytes)) = crate::session::pending_page_span(&self.s) else {
                    return Ok(false);
                };
                empty.insert(PendingPageScratch {
                    source,
                    buf: ember_cuda::DeviceBuffer::new(bytes)?,
                    event: DenseEvent::new(self.s.cuda.clone())?,
                })
            }
        };
        self.s.cuda.copy_dtod_async(
            self.stream,
            scratch.buf.as_ptr(),
            scratch.source,
            scratch.buf.byte_len(),
        )?;
        self.s
            .cuda
            .event_record(scratch.event.handle(), self.stream)?;
        Ok(true)
    }

    /// Read the scratch only after the event recorded behind the device copy.
    /// The copy precedes the successor on the serving stream, so this wait does
    /// not include the successor's graph.
    pub(crate) fn read_pending_snapshot(&self) -> Result<Vec<i64>> {
        #[cfg(test)]
        if let Some((event, page)) = self.pending_snapshot_probe.as_ref() {
            self.wait_event_watched(
                "pending snapshot probe",
                event,
                super::stall::RoundShape::default(),
            )?;
            return Ok(page.clone());
        }
        let scratch = self
            .pending_page_scratch
            .as_ref()
            .context("missing pending-page snapshot")?;
        self.wait_event_watched(
            "pending snapshot event",
            &scratch.event,
            super::stall::RoundShape::default(),
        )?;
        let mut words = vec![0i64; scratch.buf.byte_len() / 8];
        // SAFETY: the span is slots * 8 bytes, all bit patterns are valid i64s,
        // and the synchronous copy releases its exclusive slice before decoding.
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(
                words.as_mut_ptr().cast::<u8>(),
                std::mem::size_of_val(words.as_slice()),
            )
        };
        self.s
            .readback()
            .read(
                crate::session::readback::Site::DensePendingSnapshot,
                bytes,
                scratch.buf.as_ptr(),
            )
            .context("read the pending-page snapshot")?;
        #[cfg(target_endian = "big")]
        words
            .iter_mut()
            .for_each(|word| *word = i64::from_le(*word));
        Ok(words)
    }

    /// Stage one decode launch for `live` (whose rows are its physical slots)
    /// and enqueue it on the serving stream. The caller owns the sync and the
    /// commit; this function returns the per-step identity the readback needs.
    ///
    /// `extra_steps` is 0 for the step whose lane state is current and 1 for a
    /// prefetched step: that lane will have committed one more token by the
    /// time the launch runs. `frame` writes the completion table's live frame
    /// before the launch; alternating it is what keeps a prefetched step's rows
    /// from overwriting the rows still being committed. `completion_event`
    /// records the event a later drain waits on; the synchronous path waits on
    /// the stream instead and skips the event entirely.
    pub(crate) fn launch_dense_step(
        &mut self,
        live: &[&Live],
        graph: &str,
        trace_step: i64,
        extra_steps: u32,
        sequence: i64,
        asynchronous: bool,
        completion_event: bool,
    ) -> Result<(DenseInflight, bool)> {
        debug_assert!(!live.is_empty(), "a dense launch needs at least one lane");
        let round_started = std::time::Instant::now();
        // Capture the ownership tag of every row's pages now, on the host,
        // before the launch can read them. A hit has two owners: the pinned
        // cache entry for its restored prefix half and the lane's own suffix
        // lease. A miss has only the lane lease (the prefix tag stays 0). The
        // drain compares these against the pool before committing a row, so a
        // page re-leased after this launch is a typed mismatch, never a
        // coherent-looking token read from another request's KV.
        let (prefix_tags, lease_tags): (Vec<u64>, Vec<u64>) =
            live.iter().map(|lane| self.dense_row_tags(lane)).unzip();
        let builds_before = self.graph_builds;
        // `EMBER_PROFILE_STEPS`: one clock per phase, taken only when a timeline
        // was requested. The default path reads no clock here (profile.rs).
        let timed = self.step_log.is_some();
        let clock = move || {
            if timed {
                Some(std::time::Instant::now())
            } else {
                None
            }
        };
        let since =
            |t: Option<std::time::Instant>| t.map_or(0u64, |t| t.elapsed().as_micros() as u64);
        let t_plan = clock();
        const INLINE_LANES: usize = 256;
        let mut stack_tokens = [[0u32; 1]; INLINE_LANES];
        let heap_tokens: Vec<[u32; 1]>;
        let pending_tokens: &[[u32; 1]] = if live.len() <= INLINE_LANES {
            for (dst, lane) in stack_tokens.iter_mut().zip(live) {
                *dst = [lane.pending.max(0) as u32];
            }
            &stack_tokens[..live.len()]
        } else {
            heap_tokens = live
                .iter()
                .map(|lane| [lane.pending.max(0) as u32])
                .collect();
            &heap_tokens
        };
        let mut stack_lanes =
            [live[0].dense_input_row_ref(live[0].steps, extra_steps, &pending_tokens[0]);
                INLINE_LANES];
        let heap_lanes: Vec<crate::contract_stage::BatchLaneRef<'_>>;
        let lanes: &[crate::contract_stage::BatchLaneRef<'_>] = if live.len() <= INLINE_LANES {
            for ((dst, lane), token) in stack_lanes.iter_mut().zip(live).zip(pending_tokens).skip(1)
            {
                *dst = lane.dense_input_row_ref(lane.steps, extra_steps, token);
            }
            &stack_lanes[..live.len()]
        } else {
            heap_lanes = live
                .iter()
                .zip(pending_tokens)
                .map(|(lane, token)| lane.dense_input_row_ref(lane.steps, extra_steps, token))
                .collect();
            &heap_lanes
        };
        // A per-lane `decode1` has one compact submission row, so the staged
        // `request_state_rows[0]` value is the only thing that can select the
        // lane's live state: the producer's rows are one-based
        // (`_save_hidden` refuses slot 0). Refuse a launch that would stage a
        // zero-based or otherwise mis-assigned row instead of reading the
        // null row.
        if self.decode_wave.per_lane() && lanes.len() == 1 {
            let lane = &lanes[0];
            let expected = self.live_state_slot(lane.slot);
            anyhow::ensure!(
                lane.state_slot == expected,
                "per-lane decode at slot {} stages state row {}; the producer contract is {}",
                lane.slot,
                lane.state_slot,
                expected
            );
        }
        // One shared sampling/budget pair per launch. That is correct on both
        // package shapes ember serves: a decode graph that binds no sampling
        // input stages nothing here (each lane's init admission carries its own
        // settings), and one that does bind them was refused at admission - and
        // again by `decode_batch` - unless every lane agreed.
        let sampling = &live[0].sampling;
        let budget = live[0].budget;
        // A per-lane `decode1` launch is one compact submission row, but the
        // signed graph selects every per-request block through `row_slot_ids`
        // and indexes `request_state_rows`, `page_tables` and the grammar mask
        // by that physical slot. Official Flare stages lane 1 at row 1 (offset
        // 64 / 32768 / 16160) and lane 0 at row 0, so match that layout in both
        // wave modes. `CompactRow0` is retained only for the contrast test.
        let staging = crate::contract_stage::DecodeStaging::PhysicalSlot;
        // A padded launch stages the capture's whole request capacity and fills
        // the dead tail with the package's binding padding. `padded` always did;
        // the cover does it exactly when its launch is wider than this group, so
        // an exact-width launch keeps the batched arm's live-only staging. The
        // dead rows are masked by `row_slot_ids = -1`, `sample_enabled = 0` and
        // the scalar `live_rows = live.len()`; see `contract_stage::decode_batch`.
        // A grammar lane's mask is RequestRow-indexed, like its token and
        // pages: stage it at the lane's physical slot, not its position in
        // this launch, so a sub-wave (8,9) or a hole (0,2) cannot overwrite
        // or leave stale the first group's rows. Pass `skip_grammar_slots` to
        // `plan_graph` so unconstrained `sampling_grammar_mask` rows (up to
        // 517-993 KiB/step) are never allocated and discarded in `fr.writes`.
        let words = self.grammar.as_ref().map_or(0, |boot| boot.mask_words);
        let (padded_rows, skip_grammar_slots) =
            prepared::dense_frame_shape(self, graph, live.len());
        // The DP-EP dense step can prepare the next host frame during its GPU
        // window (prepared.rs). A hit skips only the CPU frame build; every
        // staging, resident-packing and launch step below is unchanged.
        let prepared_hit = if extra_steps == 0
            && self.dense_resident.prepared.is_some()
            && self.dense_lookahead_graph_possible(lanes.len(), graph, true)
        {
            prepared::take_prepared_for_launch(
                &mut self.dense_resident.prepared,
                self.generation,
                graph,
                lanes,
                sampling,
                budget,
                &self.eos,
                sequence,
                padded_rows,
                skip_grammar_slots,
            )
        } else {
            if extra_steps != 0 {
                self.dense_resident.prepared = None;
            }
            None
        };
        let (mut fr, report) = match prepared_hit {
            Some(hit) => hit,
            None => {
                let compiled =
                    self.dense_resident
                        .compiled_graph(graph, &self.contracts, &self.s.plan)?;
                crate::contract_stage::decode_batch_compiled_refs_skip_grammar(
                    compiled,
                    &self.contracts,
                    &self.s.plan,
                    graph,
                    lanes,
                    sampling,
                    budget,
                    &self.eos,
                    sequence,
                    staging,
                    padded_rows,
                    skip_grammar_slots,
                )?
            }
        };
        let plan_us = since(t_plan);
        let t_stage = clock();
        if self.logprob_geometry.is_some() {
            fn make_requested<'a>(row: usize, l: &'a Live) -> RequestedLane<'a> {
                RequestedLane {
                    lane: row,
                    slot: l.slot as usize,
                    generation: l.resume.generation,
                    sequence: None,
                    request: l.logprobs.as_ref(),
                    max_tokens: l
                        .logprobs
                        .as_ref()
                        .map(|_| (l.budget as usize).saturating_sub(l.out.len())),
                }
            }
            let mut stack_requested = [make_requested(0, live[0]); INLINE_LANES];
            let heap_requested: Vec<RequestedLane<'_>>;
            let requested: &[RequestedLane<'_>] = if live.len() <= INLINE_LANES {
                for (dst, (row, l)) in stack_requested
                    .iter_mut()
                    .zip(live.iter().enumerate())
                    .skip(1)
                {
                    *dst = make_requested(row, l);
                }
                &stack_requested[..live.len()]
            } else {
                heap_requested = live
                    .iter()
                    .enumerate()
                    .map(|(row, l)| make_requested(row, l))
                    .collect();
                &heap_requested
            };
            crate::logprobs_live::stage_requests(
                &mut self.s,
                self.logprob_geometry.as_ref(),
                requested,
            )?;
        }
        let stage_us = since(t_stage);
        let t_build = clock();
        // The phase-5 owned step takes the same per-row slots and absolute
        // positions the stager just wrote: `row_slot_ids` is compact (one
        // physical slot per row) and `page_tables` is addressed by that slot.
        // A graph whose declared width differs from this group keeps the
        // package's kernels; the seam never widens a graph.
        let owned_rows = self.owned_decode_rows_refs(graph, lanes)?;
        // M22: the split plan is built for the wave's last attention position.
        // A live lane's consumed = prompt + accepted tokens, and it may still
        // accept `budget` more, so prompt + budget bounds every position this
        // graph will ever attend. The position is bucketed and the actual live
        // row count is in the key, so the cache is bounded while a short request
        // keeps the few-split plan measured fastest for it. A dense launch puts
        // one lane on each row, so it plans the same request on an `--mtp` boot
        // as on a default one. The owned step owns the same split/fold nodes,
        // so M22 stays off when it runs.
        let decode = (owned_rows.is_none() && self.decode_attn.ember())
            .then(|| self.dense_wave_request(live));
        let exec = self.ensure_built(graph, false, decode, owned_rows.as_deref())?;
        let build_us = since(t_build);
        // Stage all writes through a leased locked `RoundUploadArena` with
        // asynchronous HtoD copies on `self.stream`, for both prefetched
        // (`asynchronous == true`) and non-prefetched (`asynchronous == false`)
        // dense launches. Moving ownership of the arena into `DenseInflight`
        // keeps every source alive until the completion wait proves the copies
        // landed (or leaks it on stop/error under #563).
        self.dense_resident
            .prepare_for_step(self.wave_resident.non_dense_epoch(), self.submission);
        self.wave_resident.invalidate_for_dense();
        let grammar_byte_len = words * 4;
        let mut grammar_stack: [(u64, Option<&[u32]>); INLINE_LANES] = [(0, None); INLINE_LANES];
        let mut grammar_heap: Vec<(u64, Option<&[u32]>)> = Vec::new();
        let mut grammar_count = 0usize;
        if words > 0 {
            for lane in live {
                let offset = (lane.slot as usize * grammar_byte_len) as u64;
                let va = self.s.staging.scheduler_staging_va(
                    "sampling_grammar_mask",
                    offset,
                    grammar_byte_len,
                )?;
                let row = (va, lane.grammar.as_ref().map(|g| g.launch_mask()));
                if live.len() <= INLINE_LANES {
                    grammar_stack[grammar_count] = row;
                    grammar_count += 1;
                } else {
                    grammar_heap.push(row);
                }
            }
        }
        let grammar_rows: &[(u64, Option<&[u32]>)] = if live.len() <= INLINE_LANES {
            &grammar_stack[..grammar_count]
        } else {
            &grammar_heap
        };

        self.dense_resident.raw_scratch.clear();
        for (idx, w) in fr.writes.iter().enumerate() {
            if w.launch != 0 {
                continue;
            }
            if words > 0 && w.buffer == "sampling_grammar_mask" {
                continue;
            }
            let va = self.s.staging.staging_va(w)?;
            let len = w.data.as_ref().map_or(w.len, Vec::len);
            if len == 0 {
                continue;
            }
            self.dense_resident.raw_scratch.push(DenseRawMeta {
                va,
                len,
                eligible: is_dense_resident_eligible(&w.buffer),
                label: "dense_frame",
                source: DenseWriteSource::FrameWrite(idx),
            });
        }
        if grammar_byte_len > 0 {
            for (idx, &(va, _)) in grammar_rows.iter().enumerate() {
                self.dense_resident.raw_scratch.push(DenseRawMeta {
                    va,
                    len: grammar_byte_len,
                    eligible: true,
                    label: "sampling_grammar_mask",
                    source: DenseWriteSource::GrammarRow(idx),
                });
            }
        }
        let leased_arena = if !self.dense_resident.raw_scratch.is_empty() {
            self.dense_upload_arenas.pop().or_else(|| {
                if self.dense_upload_arena_failed {
                    return None;
                }
                match crate::session::RoundUploadArena::new(256 << 10) {
                    Ok(arena) => Some(arena),
                    Err(_) => {
                        self.dense_upload_arena_failed = true;
                        None
                    }
                }
            })
        } else {
            None
        };
        let mut staged: Option<DenseStaged> = None;
        let mut commit_dense_resident = false;
        if let Some(mut arena) = leased_arena {
            let allow_elide = !super::state_write_enabled();
            let write_count = match pack_dense_step_from_raw(
                &mut self.dense_resident,
                |idx| &fr.writes[idx],
                grammar_rows,
                allow_elide,
                &mut arena,
            ) {
                Ok(n) => n,
                Err(error) => {
                    self.dense_resident.invalidate();
                    self.return_dense_upload_arena(arena);
                    return Err(error);
                }
            };
            if write_count == 0 {
                self.return_dense_upload_arena(arena);
                commit_dense_resident = allow_elide;
            } else {
                let mut copy_err = None;
                for &(va, offset, len, label) in &self.dense_resident.coalesced_copies {
                    if let Err(error) = self
                        .s
                        .cuda
                        .copy_htod_async(self.stream, va, arena.get(offset, len))
                        .with_context(|| format!("batch staging {label} at {va:#x}"))
                    {
                        copy_err = Some(error);
                        break;
                    }
                }
                if let Some(error) = copy_err {
                    self.drain_and_retire_dense_staged(Some(DenseStaged::arena(
                        arena,
                        write_count,
                    )));
                    return Err(error);
                }
                staged = Some(DenseStaged::arena(arena, write_count));
                commit_dense_resident = allow_elide;
            }
        } else if asynchronous {
            self.dense_resident.invalidate();
            if words > 0 {
                stage_batch_grammar_refs(&mut fr, live, words);
            }
            for write in &mut fr.writes {
                if write.data.is_none() && write.len > ZERO_STAGING_PAGE.len() {
                    write.data = Some(vec![0u8; write.len]);
                }
            }
            // Resolve every VA before issuing the first async copy so a
            // resolution error never drops `fr` with an earlier copy in flight.
            let copy_err = {
                let block = fr.block(0);
                let mut resolved: Vec<(u64, &ember_core::frame::FrameWrite)> =
                    Vec::with_capacity(block.len());
                for w in block {
                    resolved.push((self.s.staging.staging_va(w)?, w));
                }
                let mut failed = None;
                for (va, w) in resolved {
                    let data: &[u8] = match w.data.as_deref() {
                        Some(bytes) => bytes,
                        None => &ZERO_STAGING_PAGE[..w.len],
                    };
                    if let Err(error) = self
                        .s
                        .cuda
                        .copy_htod_async(self.stream, va, data)
                        .with_context(|| format!("batch staging {} at {va:#x}", w.buffer))
                    {
                        failed = Some(error);
                        break;
                    }
                }
                failed
            };
            let frame_staged = DenseStaged::frame(fr);
            if let Some(error) = copy_err {
                self.drain_and_retire_dense_staged(Some(frame_staged));
                return Err(error);
            }
            staged = Some(frame_staged);
        } else {
            self.dense_resident.invalidate();
            for meta in &self.dense_resident.raw_scratch {
                let DenseWriteSource::FrameWrite(idx) = meta.source else {
                    continue;
                };
                let w = &fr.writes[idx];
                let va = meta.va;
                let len = meta.len;
                let data: &[u8] = match w.data.as_deref() {
                    Some(bytes) => bytes,
                    None if len <= ZERO_STAGING_PAGE.len() => &ZERO_STAGING_PAGE[..len],
                    None => {
                        if self.dense_zero_buf.len() < len {
                            self.dense_zero_buf.resize(len, 0);
                        }
                        &self.dense_zero_buf[..len]
                    }
                };
                self.s
                    .cuda
                    .copy_htod(va, data)
                    .with_context(|| format!("batch staging {} at {va:#x}", w.buffer))?;
            }
            if !grammar_rows.is_empty() {
                if self.dense_disabled_grammar_mask.len() < grammar_byte_len {
                    self.dense_disabled_grammar_mask
                        .resize(grammar_byte_len, 0xFF);
                }
                let mut mask_scratch: Vec<u8> = Vec::new();
                for &(va, mask) in grammar_rows {
                    let data: &[u8] = match mask {
                        Some(m) => {
                            mask_scratch.clear();
                            mask_scratch.reserve(grammar_byte_len);
                            for &word in m {
                                mask_scratch.extend_from_slice(&word.to_le_bytes());
                            }
                            &mask_scratch
                        }
                        None => &self.dense_disabled_grammar_mask[..grammar_byte_len],
                    };
                    self.s.cuda.copy_htod(va, data).with_context(|| {
                        format!("batch staging sampling_grammar_mask at {va:#x}")
                    })?;
                }
            }
        }
        self.submission = sequence;
        if self.trace_batch {
            serve_out!(
                "[ batch ] step {trace_step} graph {graph} id {} lanes {} slots {:?} state {:?} \
                 consumed {:?} pending {:?} frame {:?}{}",
                self.contracts
                    .model
                    .graphs
                    .iter()
                    .position(|candidate| candidate.name == graph)
                    .unwrap_or(usize::MAX),
                live.len(),
                lanes.iter().map(|l| l.slot).collect::<Vec<_>>(),
                lanes.iter().map(|l| l.state_slot).collect::<Vec<_>>(),
                lanes.iter().map(|l| l.consumed).collect::<Vec<_>>(),
                lanes.iter().map(|l| l.pending).collect::<Vec<_>>(),
                report.frame,
                if extra_steps == 0 { "" } else { " (prefetch)" }
            );
        }
        let t_launch = clock();
        let engram_tokens = if self.engram_full() && self.engram_consumes(graph) {
            match self.engram_rows_for(graph) {
                Ok(tokens) => tokens,
                Err(error) => {
                    self.drain_and_retire_dense_staged(staged);
                    return Err(error);
                }
            }
        } else {
            0
        };
        let engram_live = if engram_tokens == 0 {
            0
        } else {
            live.len().min(engram_tokens)
        };
        // The always-on device/wall account arms two events around every dense
        // launch; the sampled step timeline reuses the same pair when it is on.
        // Creation/recording failures never fail the step: an observation that
        // cannot be taken is skipped, not served.
        let mut timeline = None;
        self.timeline_launch.set(None);
        match self.acquire_event_pair() {
            Some((begin, end)) => {
                self.timeline_launch
                    .set(Some((begin.handle(), end.handle())));
                self.timeline_events_ok.set(true);
                self.timeline_gate_ns.set(0);
                timeline = Some((begin, end));
            }
            None => {
                if let Some(switch) = self.step_timeline.as_mut() {
                    switch.note_event_error();
                }
            }
        }
        let engram =
            match self.launch_with_engram(exec, graph, sequence, engram_tokens, engram_live) {
                Ok(ticket) => {
                    self.timeline_launch.set(None);
                    ticket
                }
                Err(error) => {
                    self.timeline_launch.set(None);
                    // The launch may have faulted after the graph was
                    // enqueued (a failed Engram consumer record); the next
                    // idle gap must not span that unobserved graph.
                    self.timeline_gap_flag()
                        .store(true, std::sync::atomic::Ordering::Relaxed);
                    self.drain_and_retire_dense_staged(staged);
                    return Err(error);
                }
            };
        let timeline = timeline.map(|(begin, end)| DenseTimelineStep {
            begin: Some(begin),
            end: Some(end),
            gate_ns: self.timeline_gate_ns.get(),
            events_ok: self.timeline_events_ok.get(),
            gap: Some(self.timeline_gap_flag()),
        });
        let launch_us = since(t_launch);
        // The event is the boundary the readback drains on. Recording it after
        // the launch is what lets the next prefetch sit behind this step on the
        // same stream without the drain waiting for it too. Reuse pooled CUDA
        // events from `event_pool` instead of creating/destroying one per step.
        let event = if completion_event {
            // A failure after the launch is armed must not leave its ticket:
            // `engram` is a local here, so `?` drops it and its guard aborts
            // the delivery. Also fence any queued async staging before return.
            let event = match self.event_pool.pop() {
                Some(ev) => ev,
                None => match DenseEvent::new(self.s.cuda.clone()) {
                    Ok(ev) => ev,
                    Err(error) => {
                        self.drain_and_retire_dense_staged(staged);
                        return Err(error);
                    }
                },
            };
            if let Err(error) = event.record(self.stream) {
                self.drain_and_retire_dense_staged(staged);
                return Err(error);
            }
            Some(event)
        } else {
            None
        };
        if self
            .round_trace
            .as_ref()
            .is_some_and(WorldRoundTrace::active)
        {
            // The graph is enqueued and its drain boundary is armed. Name the
            // launch by the sequence the drain will report; `pad` is the
            // graph's declared width minus its real rows (a dead row whether
            // or not the host staged a padded tail), 0 when the name declares
            // no width. A failure above returns before this, so a launch that
            // cannot be drained leaves no map entry.
            let rows = live.len();
            let graph_width =
                crate::decode_batch::graph_width(graph).map_or(0, |width| width as usize);
            let pad = graph_width.saturating_sub(rows);
            self.dense_launch_graphs.insert(
                sequence,
                DenseLaunchTrace {
                    graph: graph.to_string(),
                    rows,
                    pad,
                },
            );
            while self.dense_launch_graphs.len() > MAX_DENSE_LAUNCH_TRACE {
                let Some(oldest) = self.dense_launch_graphs.keys().next().copied() else {
                    break;
                };
                if oldest == sequence {
                    break;
                }
                self.dense_launch_graphs.remove(&oldest);
            }
            self.note_round_launch(sequence, graph, rows, pad);
        }
        let _ = crate::serve::mtp::executor_ledger::launch_dense(
            graph,
            sequence,
            u64::try_from(trace_step).ok(),
            crate::serve::mtp::executor_ledger::next_round(),
            live,
            self.graph_builds > builds_before,
            build_us,
            plan_us,
            stage_us,
            launch_us,
            asynchronous,
        );
        if commit_dense_resident {
            self.dense_resident.commit_pending(
                self.wave_resident.non_dense_epoch(),
                sequence,
                staged.as_ref().and_then(DenseStaged::arena_ref),
            );
        }
        let inflight = DenseInflight {
            sequence,
            frame: report.frame,
            slots: live.iter().map(|lane| lane.slot).collect(),
            generations: live.iter().map(|lane| lane.resume.generation).collect(),
            prefix_tags,
            lease_tags,
            event,
            timeline,
            engram,
            staged,
            plan_us,
            stage_us,
            build_us,
            launch_us,
        };
        self.note_dense_launch_started(sequence, round_started);
        Ok((inflight, report.pending_input))
    }

    /// Enqueue the successor dense step for the lanes predicted to survive
    /// this one, *before* this step's readback and commit.
    ///
    /// The launch is staged asynchronously behind the current step on the
    /// serving stream, so it executes while the host reads and commits the
    /// current step. That is the whole low-load fix: a lone active lane now
    /// has its next launch enqueued at the same point as the current launch,
    /// with no readback between them. `dense_lane_survives_next` excludes a
    /// lane that may finish here; H1 still fences the prefetch if a lane
    /// finishes anyway.
    pub(crate) fn prefetch_dense_successors(
        &mut self,
        live: &[Live],
        trace_step: i64,
    ) -> Result<()> {
        #[cfg(test)]
        if FAIL_DENSE_PREFETCH.with(std::cell::Cell::get) {
            anyhow::bail!("injected dense prefetch failure");
        }
        let Some(plan) = self.current_plan.as_ref().map(std::sync::Arc::clone) else {
            return self.prefetch_dense_successors_local(live, trace_step);
        };
        // The plan's successor is the only decision here. Both the package
        // verdict and every lane's survival were reported by every rank and
        // ANDed by the plan; a rank that cannot stage the same graph and rows
        // removes the launch for all of them.
        let Some(prefetch) = plan.prefetch.clone() else {
            return Ok(());
        };
        let eligible: Vec<&Live> = live
            .iter()
            .filter(|lane| prefetch.slots.contains(&lane.slot))
            .collect();
        if eligible.is_empty() || eligible.len() != prefetch.slots.len() {
            return Ok(());
        }
        let graph = prefetch.graph;
        // The plan's graph was chosen from the world lane count. The exact
        // graph fact is still asserted before staging: a launch that does not
        // consume the pending page advances device state and would be
        // discarded after the fact.
        let consumes_pending = self
            .contracts
            .model
            .graphs
            .iter()
            .find(|contract| contract.name.as_str() == graph.as_ref())
            .is_some_and(crate::contract_stage::consumes_pending_page);
        anyhow::ensure!(
            consumes_pending,
            "prefetch graph {graph} does not consume the pending page"
        );
        let (inflight, pending_input) = self.launch_dense_step(
            &eligible,
            &graph,
            trace_step,
            1,
            self.submission + 1,
            true,
            true,
        )?;
        anyhow::ensure!(
            pending_input,
            "prefetch launch for {graph} staged without the pending page"
        );
        self.dense_inflight = Some(inflight);
        Ok(())
    }

    /// The pre-plan prefetch rule for a direct request. Kept for the single
    /// path, which has no world and therefore no plan to agree with.
    pub(crate) fn prefetch_dense_successors_local(
        &mut self,
        live: &[Live],
        trace_step: i64,
    ) -> Result<()> {
        let eligible: Vec<&Live> = live
            .iter()
            .filter(|lane| dense_lane_survives_next(lane))
            .collect();
        if eligible.is_empty() {
            return Ok(());
        }
        let Some(graph) = self.dense_prelaunch_graph(eligible.len()) else {
            return Ok(());
        };
        if !self.dense_lookahead_possible(&eligible, &graph) {
            return Ok(());
        }
        // The verdict already requires `consumes_pending_page`, but assert the
        // exact graph fact before staging: a launch that does not consume the
        // page advances device state and would be discarded after the fact.
        let consumes_pending = self
            .contracts
            .model
            .graphs
            .iter()
            .find(|contract| contract.name == graph)
            .is_some_and(crate::contract_stage::consumes_pending_page);
        anyhow::ensure!(
            consumes_pending,
            "prefetch graph {graph} does not consume the pending page"
        );
        let (inflight, pending_input) = self.launch_dense_step(
            &eligible,
            &graph,
            trace_step,
            1,
            self.submission + 1,
            true,
            true,
        )?;
        anyhow::ensure!(
            pending_input,
            "prefetch launch for {graph} staged without the pending page"
        );
        self.dense_inflight = Some(inflight);
        Ok(())
    }

    /// Read the completion rows of an inflight launch from the frame it was
    /// staged with. The frame selector has already advanced (the prefetched
    /// launch wrote the other frame), so this cannot use the device's current
    /// `frame_index`; the row is matched by the launch's `submission_sequence`
    /// as well, which rejects a later launch's row on the same slot. A copy
    /// with a row that fails that match is copied again
    /// ([`crate::session::settle_read`]) before the row is refused.
    pub(crate) fn read_inflight_rows(
        &mut self,
        inflight: &DenseInflight,
        live: &[Live],
        row_map: &DenseRowMap,
    ) -> Result<Vec<Option<(Vec<u32>, i64)>>> {
        let Some(event) = inflight.event.as_ref() else {
            anyhow::bail!("an inflight dense step has no completion event");
        };
        let copy = || {
            crate::session::read_completion_table_async_frame(
                &self.s,
                self.readback_stream,
                event.handle(),
                Some(inflight.frame),
            )
        };
        let stale = |(layout, raw): &(ember_core::completion::RecordLayout, Vec<u8>)| {
            if inflight.frame >= layout.frames() {
                return 0;
            }
            live.iter()
                .filter_map(|lane| row_map.row_for(lane))
                .filter(|&row| {
                    usize::try_from(inflight.slots[row]).is_ok_and(|slot| {
                        !crate::session::step_row_is(
                            raw,
                            layout,
                            inflight.frame,
                            slot,
                            inflight.generations[row],
                            inflight.sequence,
                        )
                    })
                })
                .count()
        };
        let (layout, raw) = crate::session::settle_read("dense-inflight", copy()?, stale, copy)?;
        if inflight.frame >= layout.frames() {
            anyhow::bail!(
                "completion table has {} frame(s); inflight row names frame {}",
                layout.frames(),
                inflight.frame
            );
        }
        let mut rows = Vec::with_capacity(live.len());
        for lane in live {
            let Some(row) = row_map.row_for(lane) else {
                rows.push(None);
                continue;
            };
            let slot = usize::try_from(inflight.slots[row]).map_err(|_| {
                anyhow::anyhow!(
                    "inflight decode row for slot {} is not a table index",
                    inflight.slots[row]
                )
            })?;
            let header = ember_core::completion::read_header(&raw, &layout, inflight.frame, slot)
                .map_err(|e| {
                anyhow::anyhow!(
                    "inflight decode row for slot {} (frame {}) is unreadable: {e}",
                    inflight.slots[row],
                    inflight.frame
                )
            })?;
            if header.sequence != inflight.sequence {
                anyhow::bail!(
                    "decode row for slot {} names submission_sequence {}, expected {}: \
                     a later launch overwrote this step's row",
                    inflight.slots[row],
                    header.sequence,
                    inflight.sequence
                );
            }
            // The slot is stable across a reuse; the generation is not. A row
            // whose generation is another request's belongs to the previous
            // tenant of this physical slot and must never be committed here.
            if header.generation != inflight.generations[row] {
                anyhow::bail!(
                    "decode row for slot {} names generation {}, expected {}: \
                     the slot was reused by another request",
                    inflight.slots[row],
                    header.generation,
                    inflight.generations[row]
                );
            }
            let (tokens, status) =
                crate::session::bulk_row_tokens(&raw, &layout, inflight.frame, slot);
            rows.push(Some((tokens, status)));
        }
        Ok(rows)
    }

    /// Fail every live row whose staged pages no longer carry the tag captured
    /// at launch, and refuse to commit that row.
    ///
    /// The check runs after the launch is known complete (the drain waits on
    /// its event, `decode_dense_step` syncs the stream) and before
    /// `commit_dense_publications`. A row that fails gets
    /// [`PageTagMismatch`] in `Live::failure`, is marked done, and its
    /// `commit` flag is cleared: its client receives the typed error and no
    /// token is published. Siblings whose tags still match commit normally.
    ///
    /// A static-window boot has no pool lease and no page tags; the check is
    /// inactive there by construction (`PagePool` is the only tag issuer).
    pub(crate) fn fail_tag_mismatched_rows(
        &self,
        inflight: &DenseInflight,
        live: &mut [Live],
        commit: &mut [bool],
    ) -> Result<()> {
        let row_map = inflight.row_map();
        self.fail_tag_mismatched_rows_with_map(inflight, &row_map, live, commit)
    }

    fn fail_tag_mismatched_rows_with_map(
        &self,
        inflight: &DenseInflight,
        row_map: &DenseRowMap,
        live: &mut [Live],
        commit: &mut [bool],
    ) -> Result<()> {
        let Some(pool) = self.kv_pool.as_ref() else {
            return Ok(());
        };
        let page_tokens = self.page_tokens;
        for lane in live.iter() {
            let Some(row) = row_map.row_for(lane) else {
                continue;
            };
            let restored = lane.prefix_page_count(page_tokens);
            if restored > lane.pages.len() {
                anyhow::bail!(
                    "a pooled lane advertises {restored} prefix page(s) but stages only {}; \
                     cannot tag-check the row",
                    lane.pages.len()
                );
            }
            if inflight.prefix_tags.get(row).is_none() {
                anyhow::bail!("inflight row {row} has no prefix tag (row/slots disagree)");
            }
            if inflight.lease_tags.get(row).is_none() {
                anyhow::bail!("inflight row {row} has no lease tag (row/slots disagree)");
            }
        }
        let mismatches = pool.verify_i32_slices(
            live.iter()
                .filter_map(|lane| {
                    let row = row_map.row_for(lane)?;
                    let restored = lane.prefix_page_count(page_tokens);
                    let (prefix, suffix) = lane.pages.split_at(restored);
                    let prefix_tag = inflight.prefix_tags[row];
                    let lease_tag = inflight.lease_tags[row];
                    Some([
                        (row, lane.slot, prefix, prefix_tag),
                        (row, lane.slot, suffix, lease_tag),
                    ])
                })
                .flatten(),
        );
        if mismatches.is_empty() {
            return Ok(());
        }
        let mut row_to_live = vec![None; inflight.slots.len()];
        for (index, lane) in live.iter().enumerate() {
            if let Some(row) = row_map.row_for(lane) {
                row_to_live[row] = Some(index);
            }
        }
        let mut reported = std::collections::BTreeSet::new();
        for mismatch in mismatches {
            if !reported.insert(mismatch.row) {
                continue;
            }
            serve_err!("[  page  ] {mismatch}");
            let Some(index) = row_to_live.get(mismatch.row).copied().flatten() else {
                continue;
            };
            if let Some(flag) = commit.get_mut(index) {
                *flag = false;
            }
            live[index].failure = Some(anyhow::Error::new(mismatch));
            live[index].done = true;
        }
        Ok(())
    }

    /// Wait for the serving stream on the decode path.
    ///
    /// The driver's own sync, unchanged on the round, under the watchdog
    /// ([`super::stall::DECODE_STREAM_BOUND`]): the event-query poll would put
    /// its 50 µs -> 1 ms sleep quantum inside every round. A wait with no
    /// driver to park in (a CPU replay) returns at once. Every decode caller
    /// names its round, so the stall dump names the site and lanes.
    pub(crate) fn sync_serving_stream_at(
        &self,
        site: &'static str,
        shape: super::stall::RoundShape,
    ) -> Result<()> {
        self.sync_stream_watched(site, shape)
    }

    /// Clear the Engram delivery's ledger, choosing the stop form when the rank
    /// is stopping.
    ///
    /// [`crate::engram_delivery::MailboxDelivery::abort`] waits on every
    /// transfer stream; its workers publish on cancellation, but a worker
    /// parked in row-gather I/O can outlast the drain bound, and the stop flag
    /// cannot wake a `cuStreamSynchronize`. The stop form sets the same
    /// cancellation words and clears the same ticket FIFO without the wait.
    pub(crate) fn abort_engram(&mut self) {
        if let Some(delivery) = self.engram_delivery.as_mut() {
            if shutdown::requested() {
                delivery.abort_at_stop();
            } else {
                delivery.abort();
            }
        }
    }

    /// Abandon a launch that could not be proven complete — a stop released the
    /// wait, or the launch's event query failed.
    ///
    /// #563's rule has two halves and this is both: a rank may not block in a
    /// device wait the stop cannot wake, and nothing a pending copy or launch
    /// can still touch may be freed. The caller polled `cuEventQuery` and the
    /// stop flag together, so the launch is *not* known to have finished:
    ///
    /// * its `DenseInflight.staged` frame is the host source of H2D copies that
    ///   may still be queued on the serving stream
    ///   (`copy_htod_async(self.stream, va, data)`), so the record is retained
    ///   and [`Drop for Serving`] leaks it rather than letting the `Frame` go;
    /// * its rows' pages may still be written by the graph, so the KV pool is
    ///   frozen: a dropped lease returns nothing, and the clear/release paths
    ///   that fence the serving stream are skipped (`abandoned_launch`);
    /// * its Engram ticket ledger is cleared without the per-table
    ///   `cuStreamSynchronize` that `EngramTicketGuard::drop` would run.
    ///
    /// The rank is exiting, so a leak is the only disposition that cannot be a
    /// use-after-free; a failed query leaves the context dead, where the same
    /// disposition costs nothing. Returns `true`, the same answer
    /// `fence_all_inflight` gives for "this fence owned the launch".
    /// Return a proven-quiesced dense staging arena to the 2-slot pool.
    pub(super) fn return_dense_upload_arena(&mut self, arena: crate::session::RoundUploadArena) {
        if self.dense_upload_arenas.len() < 2 {
            self.dense_upload_arenas.push(arena);
        }
    }

    /// Fence `self.stream` after a mid-launch error with a stop-aware bounded
    /// wait so an enqueued staging source (pinned arena or pageable fallback
    /// frame) is either safely released/returned to the pool on proven sync or
    /// leaked via [`DenseStaged`]'s [`UnprovenGuard`] (#563) without parking a
    /// stop in an unbounded `cuStreamSynchronize`.
    pub(super) fn drain_and_retire_dense_staged(&mut self, staged: Option<DenseStaged>) {
        self.dense_resident.invalidate();
        let Some(staged) = staged else {
            return;
        };
        if shutdown::requested() {
            drop(staged);
            return;
        }
        let synced = self
            .sync_stream_watched(
                "dense staging error drain",
                super::stall::RoundShape::default(),
            )
            .is_ok();
        if synced {
            if let Some(arena) = staged.release_proven() {
                self.return_dense_upload_arena(arena);
            }
        }
    }

    /// Release a proven-completed launch's staging backing (returning a pinned
    /// arena to the 2-slot pool or dropping a pageable fallback frame).
    pub(super) fn retire_dense_staged(&mut self, inflight: &mut DenseInflight) {
        if let Some(arena) = inflight.staged.take().and_then(DenseStaged::release_proven) {
            self.return_dense_upload_arena(arena);
        }
    }

    /// Return a proven-completed launch's CUDA completion event to `event_pool`
    /// once no readback stream still waits on it.
    pub(super) fn retire_dense_event(&mut self, inflight: &mut DenseInflight) {
        if let Some(ev) = inflight.event.take() {
            self.retire_event(ev);
        }
    }

    pub(crate) fn abandon_unproven_launch(&mut self, next: DenseInflight, why: &str) -> bool {
        self.dense_resident.invalidate();
        // The launch can never be drained now; drop its round-trace metadata
        // with it instead of letting the map grow across a long wave.
        self.dense_launch_graphs.remove(&next.sequence);
        let rows = next.slots.len();
        let writes = next.staged.as_ref().map_or(0, DenseStaged::writes);
        if let Some(delivery) = self.engram_delivery.as_mut() {
            delivery.abort_at_stop();
        }
        if let Some(pool) = self.kv_pool.as_ref() {
            pool.freeze();
        }
        self.abandoned_launch = true;
        // A stop is the expected trigger; a failed query is not a stop and must
        // not be logged as one.
        let tag = if shutdown::requested() {
            "[  STOP  ]"
        } else {
            "[  warn  ]"
        };
        serve_err!(
            "{tag} Fence.  abandoning an armed decode launch ({why}): its {rows} row(s), \
             {writes} staging write(s) and page leases are leaked until exit"
        );
        self.retired_launches.push(next);
        true
    }

    /// H1 fence: if the prefetched step still stages `lane`, wait for it and
    /// clear it before the caller unpins the prefix or drops the lane's lease.
    ///
    /// The drain launches `N+1` over a pre-commit lane set, so a lane that
    /// finishes at `N` may still be named by the prefetched graph. Returning
    /// its pages then lets the next admission take them while the device may
    /// still read or write. Waiting on the prefetch event is the ownership
    /// boundary; the overlap is lost only for the step on which a lane
    /// finishes.
    ///
    /// The wait polls (`DenseEvent::wait_until_stop`), so a SIGINT that arrives
    /// after this call still ends it: a single entry check left the thread in
    /// `cuEventSynchronize`, which is the #561 hang (review 3469, blocker 1).
    /// A launch that does not stage this lane is never abandoned from here: a
    /// stop gives up the whole launch as a unit at the wave seam, and dropping
    /// one successor while decoding continues would advance the device state
    /// behind the host's back (review 3465).
    pub(crate) fn fence_prefetch_naming(&mut self, lane: &Live) -> bool {
        self.fence_dense_prefetch_naming(lane)
    }

    /// The dense half of [`Self::fence_prefetch_naming`].
    pub(crate) fn fence_dense_prefetch_naming(&mut self, lane: &Live) -> bool {
        let Some(next) = self.dense_inflight.as_ref() else {
            return false;
        };
        // The row test comes first: a successor that does not stage this lane
        // names none of its pages, so it must not be abandoned from here (a
        // stop gives up the whole launch at the wave seam, review 3465).
        if next.row_for(lane).is_none() {
            return false;
        }
        let sequence = next.sequence;
        // Keep the inflight after a successful wait when it has an event: its
        // rows still belong to the surviving lanes, and the next drain commits
        // them. The finished lane is no longer in `live`, so its row is simply
        // not read. Clearing here would lose the survivors' prefetched step and
        // advance the device state behind the host's back.
        let record = self
            .dense_inflight
            .as_ref()
            .map(|next| (next.frame, lane.slot));
        let (waited, clear) = match self
            .dense_inflight
            .as_ref()
            .and_then(|next| next.event.as_ref())
        {
            Some(event) => (
                event
                    .wait_until_stop(super::stall::DECODE_STREAM_BOUND)
                    .and_then(|end| {
                        self.fence_wait_end("dense prefetch naming fence", end, record)
                    }),
                false,
            ),
            // A synchronous launch records no event, so the only proof left is
            // a stream sync — which a stop cannot wake. Poll the flag instead
            // and take the same unproven disposition as H2: the graph may still
            // be writing this lane's pages, so the record is retained and the
            // pool frozen rather than cleared and released (review 3604/3612).
            None if shutdown::requested() => (Ok(false), true),
            None => (
                self.sync_stream_watched(
                    "dense prefetch naming fence (no event)",
                    super::stall::RoundShape::default(),
                )
                .map(|()| true),
                true,
            ),
        };
        match waited {
            Ok(true) => {
                if clear {
                    if let Some(mut finished) = self.dense_inflight.take() {
                        self.retire_dense_staged(&mut finished);
                        self.retire_dense_event(&mut finished);
                    }
                    self.dense_launch_graphs.remove(&sequence);
                }
                true
            }
            Ok(false) => {
                // The stop won the poll: the launch may still be inside the
                // device, so its staging frame and this lane's pages are not
                // freed.
                let next = self
                    .dense_inflight
                    .take()
                    .expect("checked with `as_ref` above");
                self.abandon_unproven_launch(next, "the prefetch did not complete before the stop");
                false
            }
            Err(error) => {
                serve_err!(
                    "[  warn  ] could not drain the prefetch naming slot {} generation {}: \
                     {error:#}",
                    lane.slot,
                    lane.resume.generation
                );
                self.context_dead = true;
                // A failed query is no more proof of completion than a stop is
                // (#563): keep the record and withhold every page, exactly as
                // the stop branch does, instead of returning this lane's lease
                // to a launch that may still write it.
                let next = self
                    .dense_inflight
                    .take()
                    .expect("checked with `as_ref` above");
                self.abandon_unproven_launch(
                    next,
                    "the prefetch naming fence could not query the launch's event",
                );
                false
            }
        }
    }

    /// Drain any prefetched launch before a wave abort releases every lease.
    /// H2: every `?` after the prefetch launch skips the drain's cleanup, so
    /// the abort seam owns this fence. A queued speculative round is the same
    /// kind of launch and is fenced with the round it was queued behind.
    pub(crate) fn fence_all_inflight(&mut self) -> bool {
        let dense = self.fence_dense_all_inflight();
        let spec = self.fence_queued_spec();
        dense || spec
    }

    /// The dense half of [`Self::fence_all_inflight`].
    pub(crate) fn fence_dense_all_inflight(&mut self) -> bool {
        let Some(next) = self.dense_inflight.take() else {
            return false;
        };
        // This fence never commits the launch's rows; its trace metadata ends
        // here so a long wave cannot accumulate one entry per fenced step.
        self.dense_launch_graphs.remove(&next.sequence);
        // A fence is not a request boundary: a stop must be able to abandon a
        // prefetched successor whose event cannot complete (a device-side wait
        // the stop cannot interrupt). Poll so the rank reaches its drain, with
        // the decode deadline: a device wait the stop cannot wake must still
        // end in a fault stop and a dump (#998).
        let record = next.slots.first().copied().map(|slot| (next.frame, slot));
        let shape = super::stall::RoundShape::dense(&next);
        let completed = match next.event.as_ref() {
            Some(event) => match event
                .wait_until_stop(super::stall::DECODE_STREAM_BOUND)
                .and_then(|end| self.fence_wait_end("dense prefetch fence", end, record))
            {
                Ok(completed) => completed,
                Err(error) => {
                    serve_err!("[  warn  ] could not drain a prefetched decode launch: {error:#}");
                    self.context_dead = true;
                    false
                }
            },
            None if crate::serve::shutdown::requested() => false,
            None => match self.sync_stream_watched("dense prefetch fence (no event)", shape) {
                Ok(()) => true,
                Err(error) => {
                    serve_err!("[  warn  ] could not drain a prefetched decode launch: {error:#}");
                    self.context_dead = true;
                    false
                }
            },
        };
        if !completed {
            // No proof of completion — a stop, or a failed query — so the
            // record is kept, not dropped.
            self.abandon_unproven_launch(next, "the fence could not prove the launch complete");
            return true;
        }
        let mut next = next;
        self.retire_dense_staged(&mut next);
        self.retire_dense_event(&mut next);
        // The fenced launch's delivery ticket must be consumed with it. Without
        // this, the next request's `finish` pops the abandoned launch's ticket:
        // it reports the wrong launch and can miss the new launch's gather
        // failure. `abort` clears every armed ticket and blocks the next copy
        // on the last consumer event, so no unread row is overwritten.
        if let Some(delivery) = self.engram_delivery.as_mut() {
            delivery.abort();
        }
        true
    }

    /// Whether any completion row needs the pending page: a gated lane's
    /// status-2 row published no token, so its terminal id exists only there.
    /// A drain that does not need it skips the scratch read.
    pub(crate) fn dense_rows_need_terminal(
        rows: &[Option<(Vec<u32>, i64)>],
        live: &[Live],
    ) -> bool {
        rows.iter().enumerate().any(|(row, published)| {
            live.get(row)
                .is_some_and(|lane| lane.eos != EosPolicy::default())
                && matches!(published, Some((tokens, 2)) if tokens.is_empty())
        })
    }

    /// Map inflight completion rows to the per-lane sample and terminal flags.
    ///
    /// A status-2 row's token vector is empty when the device reported its stop
    /// without publishing it; the terminal id lives in `request_pending_token`.
    /// The drain copies that page into its device scratch before the successor
    /// prefetch can overwrite it, so this is the only place a non-default EOS
    /// policy can recover the id it must feed back. A default policy keeps the
    /// old `-1` fallback: it never suppresses a terminal, so the value is not
    /// needed and its counters stay unchanged.
    pub(crate) fn dense_sampled_rows(
        rows: &[Option<(Vec<u32>, i64)>],
        slots: &[i64],
        pending: &[i64],
        live: &[Live],
        eos: &[u32],
    ) -> (Vec<i64>, Vec<bool>) {
        let mut sampled = vec![-1i64; rows.len()];
        let mut terminal = vec![false; rows.len()];
        for (row, published) in rows.iter().enumerate() {
            let Some((tokens, status)) = published else {
                continue;
            };
            let mut token = tokens.last().copied().map(i64::from).unwrap_or(-1);
            let is_terminal = *status == 2;
            if token < 0
                && is_terminal
                && live
                    .get(row)
                    .is_some_and(|lane| lane.eos != EosPolicy::default())
            {
                let slot = slots.get(row).copied().unwrap_or(-1);
                if let Ok(at) = usize::try_from(slot) {
                    let candidate = pending.get(at).copied().unwrap_or(-1);
                    if candidate >= 0 && eos.contains(&(candidate as u32)) {
                        token = candidate;
                    }
                }
            }
            sampled[row] = token;
            terminal[row] = is_terminal;
        }
        (sampled, terminal)
    }

    /// Drain the launch enqueued by the previous step: prefetch the next step
    /// for the lanes that are still live, wait for the current step, then read
    /// and commit its rows. The prefetch is issued before the wait on the
    /// default path, so its staging is queued behind the current launch and the
    /// device runs step N+1 while the host reads and commits step N. A gated
    /// drain with no pending-page snapshot, and the logits verifier, keep the
    /// wait-first order; [`dense_drain_schedule`] names both.
    ///
    /// `fence` marks the wave-end/abort drain: no request will read the rows,
    /// so a SIGINT must be able to abandon a launch whose event cannot complete
    /// instead of holding the rank past the drain bound. The step path passes
    /// `false` and keeps the blocking wait.
    pub(crate) fn drain_dense_inflight(
        &mut self,
        live: &mut Vec<Live>,
        trace_step: i64,
        fence: bool,
    ) -> Result<Vec<Live>> {
        let mut inflight = self
            .dense_inflight
            .take()
            .expect("drain_dense_inflight is called only with an inflight step");
        // The round that commits here is the launch this drain waited on, not
        // a graph the current step may launch next. The launch's sequence is
        // its identity: a prefetched successor was launched by the previous
        // step and its graph was recorded then.
        let launch = self.dense_launch_graphs.remove(&inflight.sequence);
        if let Some(launch) = &launch {
            self.note_round_graph(&launch.graph, RoundArm::Dense);
        }
        // A prefetched step can include a lane that finishes here: its rows are
        // discarded by `row_for`, and a slot that a later admission reuses is
        // rejected by the staged generation. Never prefetch across a boundary
        // that already changed the live set (a new admission or a group split).
        // A gated lane's terminal id can exist only in `request_pending_token`,
        // and the successor is about to overwrite it. Copy the page into the
        // rank's device scratch on the serving stream now, before the
        // successor's H2D staging and graph; the drain reads the scratch only
        // if a status-2 row has no token.
        //
        // No copy is needed when this drain cannot launch a successor: a fence
        // never does, an installed world plan with no successor has none to
        // stage, and the remaining facts keep the wait-first order anyway.
        let lane_count = live.len();
        let gated = live.iter().any(|lane| lane.eos != EosPolicy::default());
        let verify = crate::logits_gather::verify_enabled();
        let mut row_map = if live.is_empty() {
            DenseRowMap::empty()
        } else {
            inflight.row_map()
        };
        let covers = row_map.covers_slice(live);
        let successor_planned = !fence
            && self
                .current_plan
                .as_ref()
                .is_none_or(|plan| plan.prefetch.is_some());
        let pending_snapshot = if gated && successor_planned && !verify && lane_count > 0 && covers
        {
            match self.begin_pending_snapshot() {
                Ok(taken) => taken,
                Err(error) => {
                    let _ = crate::serve::mtp::executor_ledger::fail_attempt(
                        inflight.sequence,
                        "read_failed",
                    );
                    self.dense_inflight = Some(inflight);
                    return Err(error);
                }
            }
        } else {
            false
        };
        let prefetch_first = dense_prefetch_first(&DenseDrainFacts {
            lanes: lane_count,
            pending_page_lane: gated && !pending_snapshot,
            verify,
            covers,
        });
        let order = dense_drain_schedule(prefetch_first);
        if order[0] == DenseDrainAction::Prefetch {
            if let Err(error) = self.prefetch_dense_successors(live, trace_step + 1) {
                let _ = crate::serve::mtp::executor_ledger::fail_attempt(
                    inflight.sequence,
                    "prefetch_failed",
                );
                if pending_snapshot {
                    // The gated drain has not waited on N; the abort fence still owns it.
                    self.dense_inflight = Some(inflight);
                }
                return Err(error);
            }
        }
        let timed = self.step_log.is_some();
        let t_sync = timed.then(std::time::Instant::now);
        let record = inflight
            .slots
            .first()
            .copied()
            .map(|slot| (inflight.frame, slot));
        let shape = super::stall::RoundShape::dense(&inflight);
        // Overlap one bounded host-tier KV restore slice on `write_stream`
        // while the in-flight dense step finishes on the device. Never fire on
        // a teardown/abort `fence` drain, and fence unconditionally right
        // after the wait below even on stop or error.
        let host_return_shadow = !fence
            && self.enqueue_host_return_shadow(
                u64::try_from(trace_step.saturating_add(1)).unwrap_or(0),
            );
        let completed = if let Some(event) = inflight.event.as_ref() {
            // Wait through the event's owner: the production event forwards to
            // `cuda.event_sync`, and the test probe counts the wait without a
            // context. A fence polls so a SIGINT can abandon a successor whose
            // device-side wait will never complete; the steady drain keeps the
            // driver's own event wait under the decode watchdog, so the round
            // pays no poll quantum either way.
            if fence {
                event
                    .wait_until_stop(super::stall::DECODE_STREAM_BOUND)
                    .and_then(|end| self.fence_wait_end("dense wave-end fence", end, record))
            } else {
                self.wait_event_watched("dense step event", event, shape)
                    .map(|()| true)
            }
        } else if fence && crate::serve::shutdown::requested() {
            Ok(false)
        } else {
            self.sync_stream_watched("dense step drain (no event)", shape)
                .map(|()| true)
        };
        if host_return_shadow {
            self.finish_host_return_shadow();
        }
        match completed {
            Ok(true) => {}
            Ok(false) => {
                // The stop wins: no step will read this launch. The record is
                // kept and its delivery ledger cleared without the transfer
                // stream waits, because a launch the stop could not prove
                // complete may still read its staging frames and write its
                // rows' pages (#563).
                let _ = crate::serve::mtp::executor_ledger::fail_attempt(
                    inflight.sequence,
                    "device_result_stopped",
                );
                self.abandon_unproven_launch(
                    inflight,
                    "the wave-end drain was released by the stop",
                );
                return Ok(Vec::new());
            }
            Err(error) => {
                // A failed query is not proof of completion either: keep the
                // record, clear the delivery, and report the failure.
                self.context_dead = true;
                let _ = crate::serve::mtp::executor_ledger::fail_attempt(
                    inflight.sequence,
                    "device_result_unknown",
                );
                self.abandon_unproven_launch(
                    inflight,
                    "the drain could not query the launch's event",
                );
                return Err(error);
            }
        }
        // The launch is complete: return its staging arena to the pool before
        // any post-wait prefetch runs, and consume its Engram ticket.
        self.retire_dense_staged(&mut inflight);
        if let Err(error) = self.finish_engram_after(Ok(())) {
            let _ =
                crate::serve::mtp::executor_ledger::fail_attempt(inflight.sequence, "wait_failed");
            return Err(error);
        }
        let sync_us = t_sync.map_or(0u64, |t| t.elapsed().as_micros() as u64);
        self.finish_step_timeline(&mut inflight);
        if crate::logits_gather::verify_enabled() {
            if let Some(mismatches) = crate::logits_gather::verify_mismatches(&self.s) {
                serve_err!("[ verify ] logits gather mismatches {mismatches}");
            }
        }
        // A prefetched step may name only lanes that have since finished or
        // whose slots were reused. There is then no row to commit: the event
        // wait above already proved the launch complete, so skip the
        // completion readback and keep the next request off the stale frame.
        if !row_map.has_live_row(live) {
            self.retire_dense_event(&mut inflight);
            // The launch completed but no current lane has a row in it: the
            // drain still paid the wait, and the line records zero progress
            // rather than dropping the launch.
            if let Some(launch) = &launch {
                self.note_round_drain(inflight.sequence, launch, 0);
            }
            if let Err(error) = self.dump_logits() {
                let _ = crate::serve::mtp::executor_ledger::fail_attempt(
                    inflight.sequence,
                    "logits_dump_failed",
                );
                return Err(error);
            }
            return Ok(Vec::new());
        }
        // A status-2 completion row has no token vector: its terminal id
        // exists only in `request_pending_token`. In the wait-first order the
        // device page is still this launch's, so read it before the successor
        // is enqueued. A device snapshot is read later, only if a row needs it.
        let mut pending_page = if gated && !pending_snapshot {
            crate::session::read_pending_page(&self.s)
        } else {
            Vec::new()
        };
        if order[1] == DenseDrainAction::Prefetch && !live.is_empty() && row_map.covers_slice(live)
        {
            if let Err(error) = self.prefetch_dense_successors(live, trace_step + 1) {
                let _ = crate::serve::mtp::executor_ledger::fail_attempt(
                    inflight.sequence,
                    "prefetch_failed",
                );
                return Err(error);
            }
        }
        if let Err(error) = self.dump_logits() {
            let _ = crate::serve::mtp::executor_ledger::fail_attempt(
                inflight.sequence,
                "logits_dump_failed",
            );
            return Err(error);
        }
        let t_read = timed.then(std::time::Instant::now);
        let rows = match self.read_inflight_rows(&inflight, live, &row_map) {
            Ok(rows) => rows,
            Err(error) => {
                let _ = crate::serve::mtp::executor_ledger::fail_attempt(
                    inflight.sequence,
                    "read_failed",
                );
                return Err(error);
            }
        };
        // `read_inflight_rows` has finished synchronizing `readback_stream`
        // behind `inflight.event`, so the CUDA event can safely return to the
        // pool for the next launch.
        self.retire_dense_event(&mut inflight);
        if gated && pending_snapshot && Self::dense_rows_need_terminal(&rows, live) {
            pending_page = match self.read_pending_snapshot() {
                Ok(page) => page,
                Err(error) => {
                    let _ = crate::serve::mtp::executor_ledger::fail_attempt(
                        inflight.sequence,
                        "read_failed",
                    );
                    return Err(error);
                }
            };
        }
        // `inflight` owns the completion event; its Drop destroys it on this
        // path and on every earlier `?`.
        let read_us = t_read.map_or(0u64, |t| t.elapsed().as_micros() as u64);
        let lanes = lane_count;
        let (sampled, terminal) =
            Self::dense_sampled_rows(&rows, &inflight.slots, &pending_page, live, &self.eos);
        const INLINE_COMMIT: usize = 512;
        let mut commit_stack = [false; INLINE_COMMIT];
        let mut commit_heap: Vec<bool>;
        let commit: &mut [bool] = if rows.len() <= INLINE_COMMIT {
            for (dst, row) in commit_stack[..rows.len()].iter_mut().zip(&rows) {
                *dst = row.is_some();
            }
            &mut commit_stack[..rows.len()]
        } else {
            commit_heap = rows.iter().map(Option::is_some).collect();
            &mut commit_heap
        };
        // The launch this drain waited on may read pages that were re-leased
        // after it was staged (the finished lane's prefetch is the H1 case,
        // caught at finish). Verify every row that is still live before any
        // token is published; a mismatch fails that row and clears its commit.
        if let Err(error) =
            self.fail_tag_mismatched_rows_with_map(&inflight, &row_map, live, commit)
        {
            let _ =
                crate::serve::mtp::executor_ledger::fail_attempt(inflight.sequence, "read_failed");
            return Err(error);
        }
        host_trace::begin_publication();
        let t_commit = host_trace::armed().then(std::time::Instant::now);
        let progress_before = self.round_progress_rows();
        let done = self.commit_dense_publications(live, &sampled, &terminal, None, commit);
        let progress = self.round_progress_rows().saturating_sub(progress_before);
        if let Some(launch) = &launch {
            self.note_round_drain(inflight.sequence, launch, progress);
        }
        let commit_us = t_commit.map_or(0u64, |t| t.elapsed().as_micros() as u64);
        if done.is_err() {
            let _ = crate::serve::mtp::executor_ledger::fail_attempt(
                inflight.sequence,
                "commit_failed",
            );
        } else if let Some(identity) =
            crate::serve::mtp::executor_ledger::take_launch(inflight.sequence)
        {
            let emitted: Vec<usize> = sampled
                .iter()
                .enumerate()
                .map(|(row, &token)| {
                    usize::from(token >= 0 && commit.get(row).copied().unwrap_or(false))
                })
                .collect();
            let committed = commit.iter().filter(|committed| **committed).count();
            let mut tail = crate::serve::mtp::executor_ledger::Outcome::new(if committed > 0 {
                "success"
            } else {
                "idle"
            });
            tail.committed = committed;
            tail.wall = crate::serve::mtp::executor_ledger::Wall {
                plan_us: inflight.plan_us,
                stage_us: inflight.stage_us,
                build_us: inflight.build_us,
                launch_us: inflight.launch_us,
                sync_us,
                read_us,
                commit_us,
                round_us: sync_us.saturating_add(read_us).saturating_add(commit_us),
                ..crate::serve::mtp::executor_ledger::Wall::default()
            };
            crate::serve::mtp::executor_ledger::dense_outcome(&identity, &emitted, commit, tail);
        }
        let (publication_us, sink_us) = host_trace::publication_totals();
        host_trace::record(RoundSample {
            rank: self.rank,
            lanes,
            plan_us: inflight.plan_us,
            stage_us: inflight.stage_us,
            build_us: inflight.build_us,
            gate_us: inflight.launch_us,
            sync_us,
            read_us,
            commit_us,
            publication_us,
            sink_us,
            cpu_us: 0,
        });
        if let Some(log) = self.step_log.as_mut() {
            log.record(
                &crate::profile::StepRec {
                    step: 0,
                    lanes,
                    plan_us: inflight.plan_us,
                    stage_us: inflight.stage_us,
                    build_us: inflight.build_us,
                    launch_us: inflight.launch_us,
                    sync_us,
                    read_us,
                    commit_us,
                    total_us: 0,
                    ..crate::profile::StepRec::default()
                }
                .close(),
            );
        }
        // A commit failure still leaves this round in the step profile; the
        // record above was taken before the error is propagated.
        let done = done?;
        // A prefetched step whose lanes all finished here has no live reader.
        // Fence it through the wave-abort path: the event wait proves the
        // launch complete, and `abort` consumes its Engram ticket. A plain
        // stream sync would leave that ticket at the FIFO head, so the next
        // request's `finish` would report this abandoned launch instead of its
        // own.
        let should_fence = if let Some(next) = self.dense_inflight.as_ref() {
            live.is_empty() || {
                row_map.rebuild(next);
                !row_map.has_live_row(live)
            }
        } else {
            false
        };
        if should_fence {
            self.fence_all_inflight();
        }
        Ok(done)
    }

    /// Select and announce the package's decode graph for this many lanes.
    ///
    /// The graph choice is unchanged: the smallest declared `decodeN` covering
    /// the group, announced once when the selected graph changes. A padded
    /// launch names its covering width explicitly: 8 live rows can run the
    /// 16-row capture when 8 is excluded, and reselecting by live count would
    /// launch the excluded graph again.
    pub(crate) fn dense_step_graph(
        &mut self,
        lanes: usize,
        covering_width: Option<usize>,
    ) -> Result<std::sync::Arc<str>> {
        let width = covering_width.unwrap_or(lanes);
        let Some(graph) = decode_graph_name_for(&self.contracts.model, width) else {
            anyhow::bail!("{}", decode_refusal(&self.contracts.model, lanes));
        };
        if self.decode_graph.as_deref() != Some(graph) {
            serve_out!("[    OK    ] Batch.  decode graph {graph} ({lanes} lanes)");
            self.decode_graph = Some(graph.to_owned());
        }
        if let Some(cached) = &self.decode_graph_arc {
            if cached.as_ref() == graph {
                return Ok(std::sync::Arc::clone(cached));
            }
        }
        let arc: std::sync::Arc<str> = std::sync::Arc::from(graph);
        self.decode_graph_arc = Some(std::sync::Arc::clone(&arc));
        Ok(arc)
    }

    /// Wait for one dense group's launch and commit its rows.
    ///
    /// The caller owns the launch, so a pipelined caller can have later groups
    /// in flight while this group's rows are read and committed. `pending_input`
    /// is the launch's staged next-token mode, returned by `launch_dense_step`.
    ///
    /// The wait is the decode watchdog's (`wait_event_watched`, with
    /// `sync_stream_watched` when the launch staged no event): a pipelined MTP
    /// group can be parked on the same unretiring launch the wave-end fence
    /// can, and a stop that arrives during the driver's blocking
    /// `cuEventSynchronize` is bounded by the watchdog's fault stop. A stop
    /// wins here by abandoning the launch and the whole wave — the group's
    /// rows cannot be committed without proof the graph ran, and decoding must
    /// not continue over a state it advanced.
    pub(crate) fn drain_dense_group(
        &mut self,
        mut inflight: DenseInflight,
        pending_input: bool,
        live: &mut Vec<Live>,
        trace_step: i64,
    ) -> Result<Vec<Live>> {
        // The launch this group commits was recorded by its sequence when it
        // was staged; the round line names it here.
        let launch = self.dense_launch_graphs.remove(&inflight.sequence);
        if let Some(launch) = &launch {
            self.note_round_graph(&launch.graph, RoundArm::Dense);
        }
        let timed = self.step_log.is_some();
        let t_sync = timed.then(std::time::Instant::now);
        let shape = super::stall::RoundShape::dense(&inflight);
        // Overlap one bounded host-tier KV restore slice on `write_stream`
        // while this dense group runs on the device; deduplicated per round
        // inside `enqueue_host_return_shadow` so multi-group waves feed at
        // most one shadow slice per round, and fenced unconditionally below.
        let host_return_shadow = self
            .enqueue_host_return_shadow(u64::try_from(trace_step.saturating_add(1)).unwrap_or(0));
        let completed = if let Some(event) = inflight.event.as_ref() {
            // Wait through the event's owner, so the test probe counts the wait
            // without a context. The driver's own event wait, bounded by the
            // decode watchdog: a group launch that never retires used to park
            // the rank with no outcome (#998).
            self.wait_event_watched("dense group event", event, shape)
                .map(|()| true)
        } else if crate::serve::shutdown::requested() {
            Ok(false)
        } else {
            self.sync_stream_watched("dense group drain (no event)", shape)
                .map(|()| true)
        };
        if host_return_shadow {
            self.finish_host_return_shadow();
        }
        match completed {
            Ok(true) => {}
            Ok(false) => {
                let _ = crate::serve::mtp::executor_ledger::fail_attempt(
                    inflight.sequence,
                    "device_result_stopped",
                );
                self.abandon_unproven_launch(
                    inflight,
                    "an undrained group launch was released by the stop",
                );
                return Err(shutdown::error());
            }
            Err(error) => {
                self.context_dead = true;
                let _ = crate::serve::mtp::executor_ledger::fail_attempt(
                    inflight.sequence,
                    "device_result_unknown",
                );
                self.abandon_unproven_launch(inflight, "the group drain's event query failed");
                return Err(error);
            }
        }
        // The group launch is proven complete and no side-stream readback
        // waits on its event, so both the staging arena and event can return
        // to their pools immediately.
        self.retire_dense_staged(&mut inflight);
        self.retire_dense_event(&mut inflight);
        if let Err(error) = self.finish_engram_after(Ok(())) {
            let _ =
                crate::serve::mtp::executor_ledger::fail_attempt(inflight.sequence, "wait_failed");
            return Err(error);
        }
        let sync_us = t_sync.map_or(0u64, |t| t.elapsed().as_micros() as u64);
        self.finish_step_timeline(&mut inflight);
        if crate::logits_gather::verify_enabled() {
            if let Some(mismatches) = crate::logits_gather::verify_mismatches(&self.s) {
                serve_err!("[ verify ] logits gather mismatches {mismatches}");
            }
        }
        if let Err(error) = self.dump_logits() {
            let _ = crate::serve::mtp::executor_ledger::fail_attempt(
                inflight.sequence,
                "logits_dump_failed",
            );
            return Err(error);
        }
        let t_read = timed.then(std::time::Instant::now);
        // The record, status and legacy pending fallback are all RequestRow
        // (physical request slot) indexed, so this readback keys on
        // `Live::slot`: a sub-wave's slots 8,9 or a hole's 0,2 are not the
        // compact rows 0,1 of this launch.
        //
        // Only a logprob or grammar lane needs the typed per-lane read. Every
        // other lane consumes the same three words as the rest of the wave, so
        // one copy of the completion table and one of the pending page replace
        // two or three device round trips per lane. A failed bulk copy falls
        // back to the per-lane readers, the same degraded answer the closures
        // below already give a row they cannot read.
        const INLINE_DRAIN: usize = 512;
        let n_live = live.len();
        let mut rich_stack = [false; INLINE_DRAIN];
        let mut rich_heap: Vec<bool>;
        let rich: &mut [bool] = if n_live <= INLINE_DRAIN {
            for (dst, lane) in rich_stack[..n_live].iter_mut().zip(live.iter()) {
                *dst = lane.logprobs.is_some() || lane.grammar.is_some();
            }
            &mut rich_stack[..n_live]
        } else {
            rich_heap = live
                .iter()
                .map(|lane| lane.logprobs.is_some() || lane.grammar.is_some())
                .collect();
            &mut rich_heap
        };
        let mut bulk = Vec::new();
        if rich.iter().any(|rich| !*rich) {
            let mut slots_stack = [0i64; INLINE_DRAIN];
            let mut expected_stack = [(0i64, 0i64); INLINE_DRAIN];
            let mut slots_heap: Vec<i64> = Vec::new();
            let mut expected_heap: Vec<(i64, i64)> = Vec::new();
            let (slots_slice, expected_slice): (&[i64], &[(i64, i64)]) = if n_live <= INLINE_DRAIN {
                let mut count = 0usize;
                for (lane, &is_rich) in live.iter().zip(rich.iter()) {
                    if !is_rich {
                        slots_stack[count] = lane.slot;
                        expected_stack[count] = (lane.resume.generation, inflight.sequence);
                        count += 1;
                    }
                }
                (&slots_stack[..count], &expected_stack[..count])
            } else {
                slots_heap.reserve(n_live);
                expected_heap.reserve(n_live);
                for (lane, &is_rich) in live.iter().zip(rich.iter()) {
                    if !is_rich {
                        slots_heap.push(lane.slot);
                        expected_heap.push((lane.resume.generation, inflight.sequence));
                    }
                }
                (&slots_heap, &expected_heap)
            };
            match crate::session::read_bulk_records(
                &self.s,
                Some(inflight.frame),
                slots_slice,
                expected_slice,
            ) {
                Ok(rows) => bulk = rows,
                Err(_) => rich.iter_mut().for_each(|rich| *rich = true),
            }
        }
        let rich_slots_ascending =
            rich.iter().any(|&is_rich| is_rich) && live.windows(2).all(|w| w[0].slot < w[1].slot);
        let mut rich_gen_cursor = 0usize;
        let (sampled, terminal) = decode_readback(
            live,
            pending_input,
            rich,
            &bulk,
            inflight.sequence,
            |row| {
                let generation = lookup_live_generation_for_slot(
                    live,
                    row,
                    rich_slots_ascending,
                    &mut rich_gen_cursor,
                );
                match crate::session::read_record_publication_at(
                    &self.s,
                    inflight.frame,
                    row,
                    generation,
                    inflight.sequence,
                ) {
                    Ok(Some((tokens, generation, status, sequence))) => {
                        (tokens, status, generation, sequence)
                    }
                    _ => (Vec::new(), 1, 0, 0),
                }
            },
            |row| crate::session::read_pending(&self.s, row),
        );
        let read_us = t_read.map_or(0u64, |t| t.elapsed().as_micros() as u64);
        if let Some(log) = self.step_log.as_mut() {
            log.record(
                &crate::profile::StepRec {
                    step: 0,
                    lanes: live.len(),
                    plan_us: inflight.plan_us,
                    stage_us: inflight.stage_us,
                    build_us: inflight.build_us,
                    launch_us: inflight.launch_us,
                    sync_us,
                    read_us,
                    commit_us: 0,
                    total_us: 0,
                    ..crate::profile::StepRec::default()
                }
                .close(),
            );
        }
        if self.trace_batch {
            let pids = crate::session::read_i64s(&self.s, "pending_token_ids", live.len()).ok();
            serve_out!("[ batch ] step {trace_step} sampled {sampled:?} inputs {pids:?}");
        }
        let publications = if live.iter().any(|l| l.logprobs.is_some()) {
            let requested: Vec<RequestedLane<'_>> = live
                .iter()
                .enumerate()
                .map(|(row, l)| RequestedLane {
                    lane: row,
                    slot: l.slot as usize,
                    generation: l.resume.generation,
                    sequence: Some(inflight.sequence),
                    request: l.logprobs.as_ref(),
                    max_tokens: l
                        .logprobs
                        .as_ref()
                        .map(|_| (l.budget as usize).saturating_sub(l.out.len())),
                })
                .collect();
            let read = || {
                let geometry = self.logprob_geometry.as_ref().ok_or_else(|| {
                    LogprobHttpError::internal(
                        "validated logprob request lost its package geometry",
                    )
                })?;
                crate::logprobs_live::read_launch(
                    &self.s,
                    geometry,
                    signed_vocabulary(&self.contracts)?,
                    &self.eos,
                    Some(inflight.frame),
                    &requested,
                )
            };
            Some(read().inspect_err(|_| {
                crate::serve::mtp::executor_ledger::fail_attempt(inflight.sequence, "read_failed");
            })?)
        } else {
            None
        };
        let lanes = live.len();
        let mut commit_stack = [true; INLINE_DRAIN];
        let mut commit_heap;
        let commit: &mut [bool] = if lanes <= INLINE_DRAIN {
            &mut commit_stack[..lanes]
        } else {
            commit_heap = vec![true; lanes];
            &mut commit_heap
        };
        // The stream is synced, so this launch's pages have been read. Check
        // every row's captured tag before committing any token.
        if let Err(error) = self.fail_tag_mismatched_rows(&inflight, live, commit) {
            let _ =
                crate::serve::mtp::executor_ledger::fail_attempt(inflight.sequence, "read_failed");
            return Err(error);
        }
        host_trace::begin_publication();
        let t_commit = host_trace::armed().then(std::time::Instant::now);
        let progress_before = self.round_progress_rows();
        let done = self.commit_dense_publications(
            live,
            &sampled,
            &terminal,
            publications.as_deref(),
            commit,
        );
        let progress = self.round_progress_rows().saturating_sub(progress_before);
        if let Some(launch) = &launch {
            self.note_round_drain(inflight.sequence, launch, progress);
        }
        let commit_us = t_commit.map_or(0u64, |t| t.elapsed().as_micros() as u64);
        if done.is_err() {
            let _ = crate::serve::mtp::executor_ledger::fail_attempt(
                inflight.sequence,
                "commit_failed",
            );
        } else if let Some(identity) =
            crate::serve::mtp::executor_ledger::take_launch(inflight.sequence)
        {
            let emitted: Vec<usize> = sampled
                .iter()
                .enumerate()
                .map(|(row, &token)| {
                    usize::from(token >= 0 && commit.get(row).copied().unwrap_or(false))
                })
                .collect();
            let committed = commit.iter().filter(|committed| **committed).count();
            let mut tail = crate::serve::mtp::executor_ledger::Outcome::new(if committed > 0 {
                "success"
            } else {
                "idle"
            });
            tail.committed = committed;
            tail.wall = crate::serve::mtp::executor_ledger::Wall {
                plan_us: inflight.plan_us,
                stage_us: inflight.stage_us,
                build_us: inflight.build_us,
                launch_us: inflight.launch_us,
                sync_us,
                read_us,
                commit_us,
                round_us: sync_us.saturating_add(read_us).saturating_add(commit_us),
                ..crate::serve::mtp::executor_ledger::Wall::default()
            };
            crate::serve::mtp::executor_ledger::dense_outcome(&identity, &emitted, commit, tail);
        }
        let (publication_us, sink_us) = host_trace::publication_totals();
        host_trace::record(RoundSample {
            rank: self.rank,
            lanes,
            plan_us: inflight.plan_us,
            stage_us: inflight.stage_us,
            build_us: inflight.build_us,
            gate_us: inflight.launch_us,
            sync_us,
            read_us,
            commit_us,
            publication_us,
            sink_us,
            cpu_us: 0,
        });
        done
    }

    /// Run one decode step for the dense lanes. Physical request slots are
    /// stable across the whole wave; a lane's position in this vector is not
    /// its slot, so the staged sampler and grammar rows and the batch-row
    /// readback all key on `Live::slot`.
    ///
    /// `lookahead` is the wave-level permission to enqueue the next step before
    /// this one is committed. The execution order is
    /// [`dense_step_schedule`]: the launch, then the successor's prefetch (when
    /// permitted), then this step's drain. A one-lane wave therefore issues the
    /// successor's launch at the same point as this launch, with no readback
    /// between them; the only wait is the drain, which the successor's device
    /// work overlaps.
    ///
    /// `covering_width` is the padded policy's chosen capture; the exact-width
    /// ladder passes `None` and selects by lane count.
    pub(crate) fn decode_dense_step(
        &mut self,
        live: &mut Vec<Live>,
        trace_step: i64,
        lookahead: bool,
        covering_width: Option<usize>,
    ) -> Result<Vec<Live>> {
        let graph = self.dense_step_graph(live.len(), covering_width)?;
        // The step plan already decided whether the successor runs: it ANDed
        // every rank's package verdict. The local predicate is only the
        // single-path fallback; re-evaluating it here would let one rank's
        // join/live state veto a planned launch.
        let planned_prefetch = self
            .current_plan
            .as_ref()
            .map(|plan| plan.prefetch.is_some());
        let allow_lookahead = lookahead
            && match planned_prefetch {
                Some(planned) => planned,
                None => self.dense_lookahead_possible_slice(live, &graph),
            };
        let mut runner = DenseStepRunner {
            serving: self,
            live,
            graph,
            trace_step,
            completion_event: allow_lookahead,
            done: Vec::new(),
        };
        run_dense_schedule(&mut runner, 1, allow_lookahead)?;
        Ok(runner.done)
    }
}

enum AdvanceTokens {
    One(u32),
    Many(Vec<u32>),
}

impl AdvanceTokens {
    #[inline]
    fn from_slice(tokens: &[u32]) -> Self {
        match tokens {
            &[token] => Self::One(token),
            other => Self::Many(other.to_vec()),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[u32] {
        match self {
            Self::One(token) => std::slice::from_ref(token),
            Self::Many(tokens) => tokens.as_slice(),
        }
    }
}

type GrammarWorkItem = (usize, crate::grammar_serve::GrammarLane, AdvanceTokens);
type GrammarWorkResult = (
    usize,
    crate::grammar_serve::GrammarLane,
    std::result::Result<(), crate::grammar_serve::GrammarRefusal>,
);

enum GrammarWorkChunk {
    Pending(Vec<GrammarWorkItem>),
    Running,
    Done(Vec<GrammarWorkResult>),
}

struct GrammarWorkBatch {
    chunks: Vec<std::sync::Mutex<GrammarWorkChunk>>,
    next: std::sync::atomic::AtomicUsize,
    remaining: std::sync::atomic::AtomicUsize,
    done: (std::sync::Mutex<bool>, std::sync::Condvar),
}

struct GrammarBatchItemGuard<'a>(&'a GrammarWorkBatch);

impl Drop for GrammarBatchItemGuard<'_> {
    fn drop(&mut self) {
        if self
            .0
            .remaining
            .fetch_sub(1, std::sync::atomic::Ordering::AcqRel)
            == 1
        {
            let (lock, cvar) = &self.0.done;
            let mut finished = lock.lock().unwrap_or_else(|poison| poison.into_inner());
            *finished = true;
            cvar.notify_all();
        }
    }
}

fn drain_grammar_batch(batch: &GrammarWorkBatch) {
    use std::sync::atomic::Ordering;
    let total = batch.chunks.len();
    loop {
        let idx = batch.next.fetch_add(1, Ordering::Relaxed);
        if idx >= total {
            break;
        }
        let _guard = GrammarBatchItemGuard(batch);
        let items = {
            let mut slot = batch.chunks[idx]
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            match std::mem::replace(&mut *slot, GrammarWorkChunk::Running) {
                GrammarWorkChunk::Pending(items) => items,
                other => {
                    *slot = other;
                    continue;
                }
            }
        };
        let mut results = Vec::with_capacity(items.len());
        for (row, mut lane, tokens) in items {
            let res = lane.advance(tokens.as_slice());
            results.push((row, lane, res));
        }
        let mut slot = batch.chunks[idx]
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        *slot = GrammarWorkChunk::Done(results);
    }
}

struct GrammarPoolQueue {
    batches: std::collections::VecDeque<std::sync::Arc<GrammarWorkBatch>>,
}

/// Persistent worker pool for parallel multi-lane `GrammarLane::advance()`
/// during dense decode commits.
///
/// Spawned lazily on the first batch with `>= 2` constrained lanes advancing
/// simultaneously, capped at 8 total threads (caller + up to 7 workers) to
/// avoid oversubscribing multi-rank TP hosts and cgroup quotas while adding
/// zero threads on unconstrained or single-lane servers.
struct GrammarAdvancePool {
    queue: std::sync::Arc<(std::sync::Mutex<GrammarPoolQueue>, std::sync::Condvar)>,
    extra_workers: usize,
}

impl GrammarAdvancePool {
    fn global() -> &'static Self {
        static POOL: std::sync::OnceLock<GrammarAdvancePool> = std::sync::OnceLock::new();
        POOL.get_or_init(Self::new)
    }

    fn new() -> Self {
        let cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let extra_workers = cpus.saturating_sub(1).min(7);
        let queue = std::sync::Arc::new((
            std::sync::Mutex::new(GrammarPoolQueue {
                batches: std::collections::VecDeque::new(),
            }),
            std::sync::Condvar::new(),
        ));
        for id in 0..extra_workers {
            let q = std::sync::Arc::clone(&queue);
            let _ = std::thread::Builder::new()
                .name(format!("ember-grammar-{id}"))
                .spawn(move || loop {
                    let batch = {
                        let (lock, cvar) = &*q;
                        let mut state = lock.lock().unwrap_or_else(|poison| poison.into_inner());
                        loop {
                            while state.batches.front().is_some_and(|front| {
                                front.next.load(std::sync::atomic::Ordering::Relaxed)
                                    >= front.chunks.len()
                            }) {
                                state.batches.pop_front();
                            }
                            if let Some(front) = state.batches.front() {
                                break std::sync::Arc::clone(front);
                            }
                            state = cvar
                                .wait(state)
                                .unwrap_or_else(|poison| poison.into_inner());
                        }
                    };
                    drain_grammar_batch(&batch);
                });
        }
        Self {
            queue,
            extra_workers,
        }
    }

    fn run(&self, mut items: Vec<GrammarWorkItem>) -> Vec<GrammarWorkResult> {
        let total = items.len();
        if total <= 1 || self.extra_workers == 0 {
            return items
                .into_iter()
                .map(|(row, mut lane, tokens)| {
                    let result = lane.advance(tokens.as_slice());
                    (row, lane, result)
                })
                .collect();
        }
        let threads = (self.extra_workers + 1).min(total);
        let chunk_len = total.div_ceil(threads);
        // Caller keeps the first chunk on its own stack so it does zero
        // mutex/atomic work on its share while workers run the remaining chunks.
        let rest = items.split_off(chunk_len.min(items.len()));
        let local_items = items;
        let mut chunks: Vec<std::sync::Mutex<GrammarWorkChunk>> =
            Vec::with_capacity(threads.saturating_sub(1));
        let mut rest_iter = rest.into_iter();
        loop {
            let chunk: Vec<GrammarWorkItem> = rest_iter.by_ref().take(chunk_len).collect();
            if chunk.is_empty() {
                break;
            }
            chunks.push(std::sync::Mutex::new(GrammarWorkChunk::Pending(chunk)));
        }
        let worker_chunks = chunks.len();
        let batch = std::sync::Arc::new(GrammarWorkBatch {
            chunks,
            next: std::sync::atomic::AtomicUsize::new(0),
            remaining: std::sync::atomic::AtomicUsize::new(worker_chunks),
            done: (std::sync::Mutex::new(false), std::sync::Condvar::new()),
        });
        {
            let (lock, cvar) = &*self.queue;
            let mut state = lock.lock().unwrap_or_else(|poison| poison.into_inner());
            while state.batches.front().is_some_and(|front| {
                front.next.load(std::sync::atomic::Ordering::Relaxed) >= front.chunks.len()
            }) {
                state.batches.pop_front();
            }
            state.batches.push_back(std::sync::Arc::clone(&batch));
            if worker_chunks == 1 {
                cvar.notify_one();
            } else {
                cvar.notify_all();
            }
        }
        let mut out = Vec::with_capacity(total);
        for (row, mut lane, tokens) in local_items {
            let result = lane.advance(tokens.as_slice());
            out.push((row, lane, result));
        }
        // Help drain any remaining worker chunk before waiting.
        drain_grammar_batch(&batch);
        if batch.remaining.load(std::sync::atomic::Ordering::Acquire) != 0 {
            let (lock, cvar) = &batch.done;
            let mut finished = lock.lock().unwrap_or_else(|poison| poison.into_inner());
            while !*finished {
                finished = cvar
                    .wait(finished)
                    .unwrap_or_else(|poison| poison.into_inner());
            }
        }
        for slot in &batch.chunks {
            let mut guard = slot.lock().unwrap_or_else(|poison| poison.into_inner());
            if let GrammarWorkChunk::Done(results) =
                std::mem::replace(&mut *guard, GrammarWorkChunk::Running)
            {
                out.extend(results);
            }
        }
        out
    }
}

const DENSE_PUB_LINEAR_LIMIT: usize = 8;
const DENSE_PUB_INLINE_ROWS: usize = 512;

/// Look up the generation of the first lane in `live` with `lane.slot == slot`,
/// matching `live.iter().find(|l| l.slot == slot).map_or(0, |l| l.resume.generation)`.
///
/// When `live` is strictly ascending in `slot` (the dense-wave invariant),
/// sequential `decode_readback` queries advance `cursor` in amortized `O(1)`
/// with zero heap allocations; any non-monotonic query falls back to binary
/// search (`O(log L)`), and unsorted/duplicate slices preserve linear `find`.
#[inline]
fn lookup_live_generation_for_slot(
    live: &[Live],
    slot: i64,
    strictly_ascending: bool,
    cursor: &mut usize,
) -> i64 {
    if strictly_ascending {
        if *cursor < live.len() && live[*cursor].slot <= slot {
            while *cursor < live.len() && live[*cursor].slot < slot {
                *cursor += 1;
            }
            return live
                .get(*cursor)
                .filter(|lane| lane.slot == slot)
                .map_or(0, |lane| lane.resume.generation);
        }
        return live
            .binary_search_by_key(&slot, |lane| lane.slot)
            .map_or(0, |idx| live[idx].resume.generation);
    }
    live.iter()
        .find(|lane| lane.slot == slot)
        .map_or(0, |lane| lane.resume.generation)
}

/// O(1) per-row lookup index over `Option<&[LanePublication]>` preserving exact
/// first-match parity with `publications.and_then(|all| all.iter().find(|p| p.lane == row))`
/// without `O(|live| * |publications|)` scans on dense logprob waves.
enum DensePublicationIndex<'a> {
    Empty,
    Linear(&'a [crate::logprobs_live::LanePublication]),
    InlineRows {
        all: &'a [crate::logprobs_live::LanePublication],
        rows: usize,
        first_idx: [u16; DENSE_PUB_INLINE_ROWS],
    },
    HeapRows {
        all: &'a [crate::logprobs_live::LanePublication],
        first_idx: Vec<u32>,
    },
}

impl<'a> DensePublicationIndex<'a> {
    fn build(
        publications: Option<&'a [crate::logprobs_live::LanePublication]>,
        live_len: usize,
    ) -> Self {
        let Some(all) = publications else {
            return Self::Empty;
        };
        if all.is_empty() || live_len == 0 {
            return Self::Empty;
        }
        if all.len() <= DENSE_PUB_LINEAR_LIMIT {
            return Self::Linear(all);
        }
        if live_len <= DENSE_PUB_INLINE_ROWS && all.len() < usize::from(u16::MAX) {
            let mut first_idx = [u16::MAX; DENSE_PUB_INLINE_ROWS];
            for (idx, pub_row) in all.iter().enumerate().rev() {
                if pub_row.lane < live_len {
                    first_idx[pub_row.lane] = idx as u16;
                }
            }
            return Self::InlineRows {
                all,
                rows: live_len,
                first_idx,
            };
        }
        if all.len() < u32::MAX as usize {
            let mut first_idx = vec![u32::MAX; live_len];
            for (idx, pub_row) in all.iter().enumerate().rev() {
                if pub_row.lane < live_len {
                    first_idx[pub_row.lane] = idx as u32;
                }
            }
            return Self::HeapRows { all, first_idx };
        }
        Self::Linear(all)
    }

    #[inline]
    fn get(&self, row: usize) -> Option<&'a crate::logprobs_live::LanePublication> {
        match self {
            Self::Empty => None,
            Self::Linear(all) => all.iter().find(|p| p.lane == row),
            Self::InlineRows {
                all,
                rows,
                first_idx,
            } => {
                if row >= *rows {
                    return None;
                }
                let idx = first_idx[row];
                (idx != u16::MAX).then(|| &all[usize::from(idx)])
            }
            Self::HeapRows { all, first_idx } => {
                let idx = *first_idx.get(row)?;
                (idx != u32::MAX).then(|| &all[idx as usize])
            }
        }
    }
}

impl Serving {
    /// Commit sampled/terminal tokens for one dense lane before grammar advance
    /// and publication finalization. Returns `Ok(true)` when the lane failed
    /// closed with `SamplingNoPublication` and must skip post-commit work.
    #[allow(clippy::too_many_arguments)]
    fn commit_dense_lane_tokens(
        &self,
        row: usize,
        l: &mut Live,
        width: u16,
        sampled: &[i64],
        terminal: &[bool],
        publication: Option<&crate::logprobs_live::LanePublication>,
    ) -> Result<bool> {
        let gen_before = l.generated;
        let out_before = l.out.len();
        l.per_request.note_width(width);
        let t = sampled.get(row).copied().unwrap_or(-1);
        let is_terminal = terminal.get(row).copied().unwrap_or(false);
        l.steps += 1;
        if let Some(publication) = publication {
            if publication.tokens.len() != publication.entries.len() {
                return Err(LogprobHttpError::invalid_output(
                    "published token and logprob prefix lengths differ",
                )
                .into());
            }
            let generated_before = l.generated;
            let eos_sampled = t >= 0 && self.eos.contains(&(t as u32));
            let mut consumed = 0usize;
            let mut matched_stop = false;
            for (token, entry) in publication
                .tokens
                .iter()
                .copied()
                .zip(publication.entries.iter().cloned())
            {
                consumed += 1;
                if l.holdback.push_into(
                    token,
                    Some(entry),
                    &mut l.out,
                    Some(&mut l.logprob_entries),
                ) {
                    matched_stop = true;
                    break;
                }
            }
            let published_last = consumed
                .checked_sub(1)
                .and_then(|at| publication.tokens.get(at).copied());
            // The terminal this record published is the next generated
            // token; it is suppressed when the request policy says so. The
            // status word is authoritative even when the pending page did
            // not yield the id, so the policy still applies at the token
            // position rather than at a missing vector. A status-2 row at
            // the spent budget is the cap, not a stop: its id was published
            // as content, exactly like the non-publication arm below.
            let capped = t >= 0
                && is_terminal
                && !publication.stopped
                && !eos_sampled
                && !matched_stop
                && generated_before + consumed >= l.budget as usize;
            let terminal =
                matched_stop || publication.stopped || (is_terminal && !capped) || eos_sampled;
            let suppressed =
                !matched_stop && terminal && l.eos.suppresses(generated_before + consumed);
            // The last published token is the next step's input; the
            // per-slot pending row remains the fallback when the record
            // carried no new token. A suppressed terminal is not in the
            // publication, so its id comes from the pending read. Never
            // overwrite the pending slot with `-1` when the id is missing:
            // the lane is continuing.
            if suppressed {
                if t >= 0 {
                    l.pending = t;
                }
            } else {
                l.pending = published_last.map(i64::from).unwrap_or(t);
            }
            // The record does not carry the token that ends the answer;
            // the pending slot is where the stop id appears. Count the
            // published tokens and the terminal id exactly once, including
            // a status-2 launch whose record was empty. A cap published its
            // id, so it has no unpublished terminal to count.
            let terminal_unpublished = !matched_stop
                && !publication.stopped
                && !capped
                && (is_terminal || eos_sampled)
                && (t < 0 || published_last != Some(t as u32));
            l.generated +=
                consumed + usize::from(publication.stopped) + usize::from(terminal_unpublished);
            if terminal && !suppressed {
                l.stopped = true;
                l.done = true;
            }
        } else if is_terminal {
            // Completion status 2 is "finished", not necessarily "the model
            // stopped": the graph writes it for a sampled terminal id and
            // again when it reaches `max_new_tokens` (docs/25: with
            // `--max-new-tokens 8` the loop stops at the eighth token with
            // status 2). The budget tells the two apart.
            // - A row with no id is a terminal whose id lives only in the
            //   pending page (`drain_dense_inflight` recovers it): a stop,
            //   unless the EOS policy suppresses it.
            // - A row that carries a content id and spends the request's
            //   budget at that id is the cap: the id is content and the
            //   lane ends at `length`, exactly as a speculative round's
            //   `End::Length` (docs/55 §4.0). Leaving it unpublished and
            //   reporting a stop failed every capped native tool call with
            //   recovered frame (#998).
            // A sampled stop id under an EOS policy stays pending as the
            // next input and never finishes the lane. Even a caller that
            // could not recover the id must not retire the lane: the policy
            // applies at the terminal's generated position, not at the
            // missing vector.
            let eos_sampled = t >= 0 && self.eos.contains(&(t as u32));
            let terminal = eos_sampled || (t < 0 && l.eos != EosPolicy::default());
            let suppressed = terminal && l.eos.suppresses(l.generated);
            let capped = t >= 0 && !eos_sampled && l.generated + 1 >= l.budget as usize;
            if t >= 0 {
                if capped && l.holdback.push_into(t as u32, None, &mut l.out, None) {
                    l.stopped = true;
                }
                l.pending = t;
                l.generated += 1;
            } else if suppressed {
                // Counted, like every suppressed terminal, even when the
                // pending page did not yield its id.
                l.generated += 1;
            }
            if !suppressed && !capped {
                l.stopped = true;
                l.done = true;
            }
        } else {
            // The token this step sampled is the next step's input. Without this the
            // batch resubmits the prefill's last token forever: nothing grows, the
            // budget is never reached, and the request hangs.
            l.pending = t;
            l.generated += usize::from(t >= 0);
            if t >= 0 {
                let token = t as u32;
                if self.eos.contains(&token) {
                    if l.eos.suppresses(l.generated - 1) {
                        // Sampled, counted and kept as the next input, but
                        // not content and not an end.
                    } else {
                        l.stopped = true;
                        l.done = true;
                    }
                } else if l.holdback.push_into(token, None, &mut l.out, None) {
                    l.stopped = true;
                    l.done = true;
                }
            }
        }
        // A decode step that published no token under a grammar completed it:
        // the sampler's all-`-inf` guard left the staged `-1` sentinel. Finish
        // with stop and count nothing; never feed the sentinel back as token 0.
        if t < 0 && !is_terminal {
            if grammar_completed_without_token(true, t, l.grammar.is_some()) {
                if let Some(lane) = l.grammar.as_mut() {
                    lane.complete = true;
                }
                l.stopped = true;
                l.done = true;
            } else if pending_sentinel_enabled()
                || self
                    .load_plan()
                    .buffers
                    .iter()
                    .any(|b| b.name == "request_pending_token")
            {
                // A row whose sampler returned nothing is this lane's
                // failure, not the cohort's: answer it with the typed error
                // and let its siblings' publications commit. Before this,
                // the error aborted the whole wave - closing every sibling
                // and failing the world - for one request's fail-closed
                // sample.
                l.failure = Some(anyhow::Error::new(SamplingNoPublication::decode(l.slot)));
                l.done = true;
                return Ok(true);
            }
        }
        self.metrics
            .phase
            .live_tokens()
            .record_decode(l.generated.saturating_sub(gen_before) as u64);
        if l.out.len() > out_before {
            if let Some(native) = l.native.as_mut() {
                let mask_active = native.mask_active();
                if let Some(prov) = native.provenance.as_mut() {
                    prov.record_non_spec(
                        crate::dogfood::ProvenanceMode::Dense,
                        out_before,
                        l.out.len() - out_before,
                        mask_active,
                    );
                }
            }
        }
        Ok(false)
    }

    fn finalize_dense_lane(
        &mut self,
        l: &mut Live,
        generated_before: usize,
        emitted_round: &mut usize,
        step_now: std::time::Instant,
    ) -> Result<()> {
        // The batched prefill plan is cut at its first decode. The lane's
        // session checkpoint row stays at the prompt split, written by the
        // prefill ladder; a post-decode snapshot would move the row past
        // the only span the next turn is guaranteed to repeat
        // (`serve::session_prompt_span`).
        let out_before = l.out.len();
        if l.out.len() as u32 >= l.budget || l.generated >= l.budget as usize || l.steps >= l.budget
        {
            l.done = true;
        }
        if l.done || l.stopped {
            let rows = l.logprobs.is_some().then_some(&mut l.logprob_entries);
            l.holdback.finish_into(&mut l.out, rows);
        }
        if l.out.len() > out_before {
            if let Some(native) = l.native.as_mut() {
                let mask_active = native.mask_active();
                if let Some(prov) = native.provenance.as_mut() {
                    prov.record_non_spec(
                        crate::dogfood::ProvenanceMode::Dense,
                        out_before,
                        l.out.len() - out_before,
                        mask_active,
                    );
                }
            }
        }
        l.note_token_output(step_now);
        let t_publication = host_trace::armed().then(std::time::Instant::now);
        let publication = stream_delta(l, &self.tokenizer, l.done || l.stopped);
        if let Some(t) = t_publication {
            host_trace::note_publication(t.elapsed().as_micros() as u64);
        }
        if let Err(e) = publication {
            if !cancel_gone_lane(l, &e, &mut self.metrics) {
                return Err(e);
            }
        }
        // A dense step offers and accepts the lane's one token; the
        // generated delta is what it actually committed (a settled row is
        // not committed and never reaches this loop).
        let emitted = l.generated.saturating_sub(generated_before);
        if emitted > 0 {
            *emitted_round = emitted_round.saturating_add(emitted);
            // A dense step has no device-prefix confidence frame.
            self.note_round_lane(l, RoundArm::Dense, 1, 1, emitted, None);
        }
        Ok(())
    }

    /// Apply one committed dense publication per live lane. `commit[i]` false
    /// leaves that lane untouched: a prefetched step covers only the lanes that
    /// existed when it was launched, and a lane admitted or replaced afterwards
    /// has no row in it.
    pub(crate) fn commit_dense_publications(
        &mut self,
        live: &mut Vec<Live>,
        sampled: &[i64],
        terminal: &[bool],
        publications: Option<&[crate::logprobs_live::LanePublication]>,
        commit: &[bool],
    ) -> Result<Vec<Live>> {
        // Every lane in this group runs in a launch of this width; the
        // per-request line reports the narrowest and widest step it ran in.
        // One u16 compare per lane per step, no clock read.
        let width = u16::try_from(live.len()).unwrap_or(u16::MAX);
        let mut emitted_round = 0usize;
        // Coalesce all streaming lanes' multiplexer wakeups into one `wake()`
        // when this commit finishes (including on early error returns).
        #[cfg(target_os = "linux")]
        let _wake_batch = (live.len() > 1).then(super::stream_mux::WakeBatchGuard::enter);

        let grammar_committed = live
            .iter()
            .enumerate()
            .filter(|&(row, l)| commit.get(row).copied().unwrap_or(false) && l.grammar.is_some())
            .count();
        let has_bad_pub = grammar_committed >= 2
            && publications.is_some_and(|all| {
                all.iter().any(|p| {
                    p.tokens.len() != p.entries.len()
                        && p.lane < live.len()
                        && commit.get(p.lane).copied().unwrap_or(false)
                })
            });
        let pub_index = DensePublicationIndex::build(publications, live.len());

        let step_now = std::time::Instant::now();
        if grammar_committed < 2 || has_bad_pub {
            for (row, l) in live.iter_mut().enumerate() {
                if !commit.get(row).copied().unwrap_or(false) {
                    continue;
                }
                let before = l.out.len();
                let generated_before = l.generated;
                if self.commit_dense_lane_tokens(
                    row,
                    l,
                    width,
                    sampled,
                    terminal,
                    pub_index.get(row),
                )? {
                    continue;
                }
                // Advance exactly the tokens this step accepted. Prose that ends the
                // grammar's language completes the lane with stop, before the budget
                // check can instead report length.
                if let Some(lane) = l.grammar.as_mut() {
                    let consumed = &l.out[before..];
                    if !consumed.is_empty() {
                        lane.advance(consumed).map_err(anyhow::Error::new)?;
                    }
                    if lane.complete {
                        l.stopped = true;
                        l.done = true;
                    }
                }
                self.finalize_dense_lane(l, generated_before, &mut emitted_round, step_now)?;
            }
        } else {
            // Phase 1: commit tokens for every lane without advancing grammars.
            let mut meta: Vec<(bool, usize, usize, bool)> = Vec::with_capacity(live.len());
            for (row, l) in live.iter_mut().enumerate() {
                if !commit.get(row).copied().unwrap_or(false) {
                    meta.push((false, 0, 0, false));
                    continue;
                }
                let before = l.out.len();
                let generated_before = l.generated;
                let skipped = self.commit_dense_lane_tokens(
                    row,
                    l,
                    width,
                    sampled,
                    terminal,
                    pub_index.get(row),
                )?;
                meta.push((true, before, generated_before, skipped));
            }

            // Phase 2: advance all constrained lanes with newly published tokens
            // in parallel on the persistent work-stealing grammar pool.
            let mut work: Vec<(usize, crate::grammar_serve::GrammarLane, AdvanceTokens)> =
                Vec::with_capacity(grammar_committed);
            for (row, (l, &(committed, before, _, skipped))) in
                live.iter_mut().zip(meta.iter()).enumerate()
            {
                if !committed || skipped || l.out.len() <= before {
                    continue;
                }
                if let Some(lane) = l.grammar.take() {
                    let tokens = AdvanceTokens::from_slice(&l.out[before..]);
                    work.push((row, lane, tokens));
                }
            }
            let mut grammar_errs: Vec<Option<crate::grammar_serve::GrammarRefusal>> =
                (0..live.len()).map(|_| None).collect();
            if work.len() >= 2 {
                for (row, lane, res) in GrammarAdvancePool::global().run(work) {
                    live[row].grammar = Some(lane);
                    if let Err(err) = res {
                        grammar_errs[row] = Some(err);
                    }
                }
            } else if let Some((row, mut lane, tokens)) = work.into_iter().next() {
                let res = lane.advance(tokens.as_slice());
                live[row].grammar = Some(lane);
                if let Err(err) = res {
                    grammar_errs[row] = Some(err);
                }
            }

            // Phase 3: apply grammar verdicts and finalize in exact row order,
            // preserving lowest-row error precedence across grammar and stream errors.
            let phase3_now = std::time::Instant::now();
            for (row, (l, &(committed, _, generated_before, skipped))) in
                live.iter_mut().zip(meta.iter()).enumerate()
            {
                if !committed || skipped {
                    continue;
                }
                if let Some(err) = grammar_errs[row].take() {
                    return Err(anyhow::Error::new(err));
                }
                if l.grammar.as_ref().is_some_and(|lane| lane.complete) {
                    l.stopped = true;
                    l.done = true;
                }
                self.finalize_dense_lane(l, generated_before, &mut emitted_round, phase3_now)?;
            }
        }
        // Single-step and grouped executors both publish once per drained
        // dense group. A later failure discards the whole round's counts.
        self.note_census_dense(emitted_round);
        if !live.iter().any(|lane| lane.done) {
            return Ok(Vec::new());
        }
        Ok(live.extract_if(.., |lane| lane.done).collect())
    }

    /// Record a finished lane's committed token ids for the world front.
    ///
    /// Only a front-stamped lane is worth recording: a direct client has no
    /// front to read it. The call sits after the hold-back and MTP flushes, so
    /// `out` is final, and before `chat_reply`, so the record exists before the
    /// response the front compares arrives.
    pub(crate) fn note_lane_witness(&mut self, lane: &Live) {
        let Some(key) = lane.stamp.witness_key() else {
            return;
        };
        let usage = lane.usage_generated();
        // A dense lane can suppress a terminal id between published tokens
        // (`ignore_eos`/`min_tokens`); that id is in neither `out` nor
        // `pending`, so the digest is not the whole sampled sequence. A
        // speculative lane's `text` already carries every suppressed terminal
        // through its honored stop.
        let exact = lane.mtp.is_some() || lane.eos == EosPolicy::default();
        let digest = lane_witness_digest(&lane.out, lane.pending, usage);
        self.lane_witness.record(
            key,
            LaneWitnessRecord {
                digest,
                tokens: lane.out.len(),
                usage,
                exact,
                ambiguous: false,
            },
        );
    }
}

#[cfg(test)]
mod dense_resident_tests {
    use super::*;
    use std::collections::BTreeMap;

    const GB202: &[u8] = include_bytes!("../../../../fixtures/gb202-manifest.bin");

    fn gb202_pkg() -> (
        crate::contract_stage::PackageContracts,
        ember_core::LoadPlan,
        ember_core::Directory,
        crate::session::StagingIndex,
        usize,
    ) {
        let meta = ember_core::Metadata::parse(GB202, u64::MAX).expect("gb202 manifest");
        let model = meta.model_contract().expect("model contract");
        let dir = meta.directory().expect("directory");
        let plan = ember_core::LoadPlan::build(&dir).expect("load plan");
        let staging = crate::session::StagingIndex::new(&plan, &dir);
        let words = plan
            .buffers
            .iter()
            .find(|b| b.name == "sampling_grammar_mask")
            .map_or(0, |b| {
                let row: u64 = b.shape.get(1..).map_or(1, |s| s.iter().product::<u64>());
                row as usize
            });
        let pkg = crate::contract_stage::PackageContracts {
            path: std::path::PathBuf::from("gb202"),
            model,
            frontend: Default::default(),
            max_sequence_tokens: 0,
            serving_page_tokens: 0,
            serving_concurrency: 0,
            serving_model_id: String::new(),
            serving_snapshots: 0,
            prefill_chunk_size: 0,
        };
        (pkg, plan, dir, staging, words)
    }

    /// CPU-backed upload sink implementing [`DenseArenaSink`] so host parity
    /// tests execute identically in both default and `--features cuda` builds
    /// on driverless hosts.
    #[derive(Default)]
    struct CpuTestArena {
        buf: Vec<u8>,
        used: usize,
    }

    impl CpuTestArena {
        fn new(capacity: usize) -> Self {
            Self {
                buf: vec![0u8; capacity],
                used: 0,
            }
        }
    }

    impl DenseArenaSink for CpuTestArena {
        fn begin_round(&mut self, bytes: usize) -> Result<()> {
            if bytes > self.buf.len() {
                self.buf.resize(bytes.next_power_of_two().max(1 << 16), 0);
            }
            self.used = 0;
            Ok(())
        }

        fn put(&mut self, bytes: &[u8]) -> Result<usize> {
            let start = self.used;
            let end = start + bytes.len();
            self.buf[start..end].copy_from_slice(bytes);
            self.used = end;
            Ok(start)
        }

        fn put_filled(&mut self, len: usize, value: u8) -> Result<usize> {
            let start = self.used;
            let end = start + len;
            self.buf[start..end].fill(value);
            self.used = end;
            Ok(start)
        }

        fn put_u32_le(&mut self, words: &[u32]) -> Result<usize> {
            let start = self.used;
            let end = start + words.len() * 4;
            for (dst, &w) in self.buf[start..end].chunks_exact_mut(4).zip(words) {
                dst.copy_from_slice(&w.to_le_bytes());
            }
            self.used = end;
            Ok(start)
        }

        fn get(&self, offset: usize, len: usize) -> &[u8] {
            &self.buf[offset..offset + len]
        }
    }

    /// Sparse 4 KiB page-backed virtual VRAM image so 200-step debug fuzzing
    /// compares full byte-exact device memory in milliseconds instead of
    /// inserting 150M individual bytes into a `BTreeMap<u64, u8>`.
    #[derive(Default, PartialEq, Eq, Debug)]
    struct SparseVram(BTreeMap<u64, Vec<u8>>);

    impl SparseVram {
        const PAGE: u64 = 4096;

        fn write(&mut self, mut va: u64, mut bytes: &[u8]) {
            while !bytes.is_empty() {
                let page_id = va / Self::PAGE;
                let off = (va % Self::PAGE) as usize;
                let take = bytes.len().min(Self::PAGE as usize - off);
                let page = self
                    .0
                    .entry(page_id)
                    .or_insert_with(|| vec![0u8; Self::PAGE as usize]);
                page[off..off + take].copy_from_slice(&bytes[..take]);
                va += take as u64;
                bytes = &bytes[take..];
            }
        }

        fn read_byte(&self, va: u64) -> u8 {
            let page_id = va / Self::PAGE;
            let off = (va % Self::PAGE) as usize;
            self.0.get(&page_id).map_or(0, |p| p[off])
        }
    }

    fn mk_write(buffer: &str, data: Option<Vec<u8>>, len: usize) -> ember_core::FrameWrite {
        ember_core::FrameWrite {
            launch: 0,
            buffer: buffer.to_string(),
            offset: 0,
            alloc: None,
            data,
            len,
            addr: 0,
            synchronous: false,
            stream: None,
        }
    }

    #[test]
    fn dense_resident_200_step_gb202_fuzz_matches_unelided_vram_bit_for_bit() {
        let (pkg, plan, _dir, staging, words) = gb202_pkg();
        assert!(words > 0);
        assert!(can_skip_plan_grammar_masks(&pkg, "decode16"));
        let grammar_byte_len = words * 4;
        let sampling = ember_core::stage::Sampling::default();
        let eos: [u32; 1] = [1];

        let mut arena = CpuTestArena::new(256 << 10);
        let mut wave_resident = crate::serve::mtp::wave_upload::WaveResident::new(true);
        let mut resident = DenseResident::new(true);
        let mut submission = 0i64;
        let mut oracle_vram = SparseVram::default();
        let mut actual_vram = SparseVram::default();

        let mut pages_vec: Vec<Vec<i32>> = (0..16)
            .map(|l| (0..6).map(|p| l * 20 + p).collect())
            .collect();
        let mut masks: Vec<Option<Vec<u32>>> = (0..16).map(|_| None).collect();
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let mut oracle_bytes = 0usize;
        let mut actual_bytes = 0usize;
        let mut oracle_copies = 0usize;
        let mut actual_copies = 0usize;
        let mask_slot0_va = staging
            .scheduler_staging_va("sampling_grammar_mask", 0, grammar_byte_len)
            .unwrap();

        for step in 0..200usize {
            let r = next_u64();
            // Exercise width transitions, slot holes, page growth, grammar
            // activation/mutation/deactivation, and observable external writes.
            let (graph, active_slots): (&str, Vec<usize>) = match step % 25 {
                0..=14 => ("decode16", (0..16).collect()),
                15..=18 => ("decode16", vec![0, 2, 3, 5, 7, 8, 10, 12, 14, 15]),
                19..=22 => ("decode8", vec![1, 2, 4, 6, 9, 11, 13, 15]),
                _ => ("decode1", vec![(r as usize) % 16]),
            };
            if step % 9 == 0 {
                let s = (r as usize) % 16;
                pages_vec[s].push(500 + step as i32);
            }
            if step % 11 == 0 {
                let s = ((r >> 8) as usize) % 16;
                masks[s] = if masks[s].is_some() {
                    None
                } else {
                    Some(vec![0xFFFF_FFFFu32; words])
                };
            }
            for (s, m) in masks.iter_mut().enumerate() {
                if let Some(vec_m) = m.as_mut() {
                    if (step + s) % 3 == 0 {
                        let idx = ((r as usize) + s * 17) % words;
                        vec_m[idx] ^= 1u32 << ((step + s) & 31);
                    }
                }
            }
            // Simulate real external writes that corrupt a resident device byte
            // in BOTH images while host state is unchanged, verifying the next
            // step actually invalidates and restores the overwritten byte.
            let mut corrupted_va = None;
            if step == 40 {
                wave_resident.invalidate();
                oracle_vram.write(mask_slot0_va, &[0xEE]);
                actual_vram.write(mask_slot0_va, &[0xEE]);
                corrupted_va = Some(mask_slot0_va);
            }
            if step == 90 {
                submission += 5;
                oracle_vram.write(mask_slot0_va + 4, &[0xEE]);
                actual_vram.write(mask_slot0_va + 4, &[0xEE]);
                corrupted_va = Some(mask_slot0_va + 4);
            }
            if step == 140 {
                resident.invalidate();
                oracle_vram.write(mask_slot0_va + 8, &[0xEE]);
                actual_vram.write(mask_slot0_va + 8, &[0xEE]);
                corrupted_va = Some(mask_slot0_va + 8);
            }

            let toks: Vec<[u32; 1]> = active_slots
                .iter()
                .map(|&s| [100 + ((step * 29 + s) & 0x7FFF) as u32])
                .collect();
            let lanes: Vec<crate::contract_stage::BatchLaneRef<'_>> = active_slots
                .iter()
                .enumerate()
                .map(|(i, &s)| crate::contract_stage::BatchLaneRef {
                    slot: s as i64,
                    generation: 1 + (step / 60) as i64,
                    consumed: (256 + step) as i64,
                    pending: toks[i][0] as i64,
                    tokens: &toks[i],
                    pages: &pages_vec[s],
                    state_slot: (s + 1) as i64,
                    sampling: &sampling,
                    budget: 1024,
                })
                .collect();
            let seq = submission + 1;

            // Oracle path: unelided decode_batch_refs (skip=0) + all grammar rows.
            let (fr_oracle, _) = crate::contract_stage::decode_batch_refs(
                &pkg,
                &plan,
                graph,
                &lanes,
                &sampling,
                1024,
                &eos,
                seq,
                crate::contract_stage::DecodeStaging::PhysicalSlot,
                false,
            )
            .unwrap();
            for w in &fr_oracle.writes {
                if w.launch != 0 || w.buffer == "sampling_grammar_mask" {
                    continue;
                }
                let va = staging.staging_va(w).unwrap();
                let bytes = w.data.clone().unwrap_or_else(|| vec![0u8; w.len]);
                oracle_vram.write(va, &bytes);
                oracle_bytes += bytes.len();
                oracle_copies += 1;
            }
            for &s in &active_slots {
                let va = staging
                    .scheduler_staging_va(
                        "sampling_grammar_mask",
                        (s * grammar_byte_len) as u64,
                        grammar_byte_len,
                    )
                    .unwrap();
                let bytes: Vec<u8> = match masks[s].as_deref() {
                    Some(m) => m.iter().flat_map(|w| w.to_le_bytes()).collect(),
                    None => vec![0xFFu8; grammar_byte_len],
                };
                oracle_vram.write(va, &bytes);
                oracle_bytes += bytes.len();
                oracle_copies += 1;
            }

            // Production path: mirror `decode_dense_wave_with` (`launch.rs:1032`)
            // + `launch_dense_batch` (`dense.rs:1498-1499`) resetting only the
            // speculative wave cache without bumping `non_dense_epoch`.
            wave_resident.invalidate_for_dense();

            let (fr_actual, _) = crate::contract_stage::decode_batch_refs_skip_grammar(
                &pkg,
                &plan,
                graph,
                &lanes,
                &sampling,
                1024,
                &eos,
                seq,
                crate::contract_stage::DecodeStaging::PhysicalSlot,
                false,
                ember_core::stage_contract::SlotMask::ALL,
            )
            .unwrap();
            assert!(
                fr_actual
                    .writes
                    .iter()
                    .all(|w| w.buffer != "sampling_grammar_mask"),
                "skip_grammar_slots must omit all sampling_grammar_mask writes"
            );

            resident.prepare_for_step(wave_resident.non_dense_epoch(), submission);
            wave_resident.invalidate_for_dense();

            let frame_writes: Vec<&ember_core::FrameWrite> = fr_actual
                .writes
                .iter()
                .filter(|w| w.launch == 0 && w.buffer != "sampling_grammar_mask")
                .collect();
            let resolved_frame: Vec<(u64, usize)> = frame_writes
                .iter()
                .map(|w| {
                    (
                        staging.staging_va(w).unwrap(),
                        w.data.as_ref().map_or(w.len, Vec::len),
                    )
                })
                .collect();
            let grammar_rows: Vec<(u64, Option<&[u32]>)> = active_slots
                .iter()
                .map(|&s| {
                    let va = staging
                        .scheduler_staging_va(
                            "sampling_grammar_mask",
                            (s * grammar_byte_len) as u64,
                            grammar_byte_len,
                        )
                        .unwrap();
                    (va, masks[s].as_deref())
                })
                .collect();

            let count = pack_dense_step_into_arena(
                &mut resident,
                &frame_writes,
                &resolved_frame,
                &grammar_rows,
                grammar_byte_len,
                true,
                &mut arena,
            )
            .unwrap();
            actual_copies += count;
            for &(va, off, len, _) in &resident.coalesced_copies {
                let slice = arena.get(off, len);
                actual_vram.write(va, slice);
                actual_bytes += slice.len();
            }
            submission = seq;
            resident.commit_pending(
                wave_resident.non_dense_epoch(),
                submission,
                (count > 0).then_some(&arena),
            );

            assert_eq!(
                actual_vram, oracle_vram,
                "VRAM mismatch at fuzz step {step} ({graph})"
            );
            if let Some(va) = corrupted_va {
                if active_slots.contains(&0) {
                    assert_ne!(
                        actual_vram.read_byte(va),
                        0xEE,
                        "step {step} must have restored externally overwritten byte at {va:#x}"
                    );
                }
            }
        }

        assert!(
            resident.pending_ops.capacity() > 0,
            "commit_pending must retain pending_ops capacity across steps"
        );
        assert!(
            actual_bytes * 10 < oracle_bytes,
            "expected >10x H2D byte reduction across 200 fuzz steps: {oracle_bytes} -> {actual_bytes}"
        );
        assert!(
            actual_copies * 3 < oracle_copies,
            "expected >3x fewer H2D copies across 200 fuzz steps: {oracle_copies} -> {actual_copies}"
        );
    }

    /// Exercises two consecutive non-prefetched scheduler steps (including the
    /// `launch.rs:1032` `invalidate_for_dense` call) on the non-grammar boot
    /// path (`skip_grammar_slots = 0`, `grammar_rows = &[]`, matching a
    /// non-grammar `gb202-manifest.bin` boot) and verifies that a real
    /// `WaveResident::invalidate()` restores an externally overwritten VRAM byte.
    #[test]
    fn dense_resident_non_grammar_boot_and_two_step_non_prefetched_elision() {
        let (pkg, plan, _dir, staging, words) = gb202_pkg();
        let sampling = ember_core::stage::Sampling::default();
        let eos: [u32; 1] = [1];
        let mut arena = CpuTestArena::new(1 << 20);
        let mut wave_resident = crate::serve::mtp::wave_upload::WaveResident::new(true);
        let mut resident = DenseResident::new(true);
        let mut oracle_vram = SparseVram::default();
        let mut actual_vram = SparseVram::default();
        let pages: Vec<Vec<i32>> = (0..16)
            .map(|l| (0..6).map(|p| l * 20 + p).collect())
            .collect();
        let mut submission = 0i64;
        let mut step_bytes = Vec::new();
        let mask_slot0_va = staging
            .scheduler_staging_va("sampling_grammar_mask", 0, words * 4)
            .unwrap();

        for step in 0..3usize {
            if step == 2 {
                // External prefill/MTP invalidation + observable VRAM overwrite
                // while host state stays unchanged.
                wave_resident.invalidate();
                oracle_vram.write(mask_slot0_va, &[0xEE]);
                actual_vram.write(mask_slot0_va, &[0xEE]);
            }
            let toks: Vec<[u32; 1]> = (0..16).map(|s| [500 + step as u32 + s as u32]).collect();
            let lanes: Vec<crate::contract_stage::BatchLaneRef<'_>> = (0..16)
                .map(|s| crate::contract_stage::BatchLaneRef {
                    slot: s as i64,
                    generation: 1,
                    consumed: 128 + step as i64,
                    pending: toks[s][0] as i64,
                    tokens: &toks[s],
                    pages: &pages[s],
                    state_slot: (s + 1) as i64,
                    sampling: &sampling,
                    budget: 1024,
                })
                .collect();
            let seq = submission + 1;
            let (fr, _) = crate::contract_stage::decode_batch_refs_skip_grammar(
                &pkg,
                &plan,
                "decode16",
                &lanes,
                &sampling,
                1024,
                &eos,
                seq,
                crate::contract_stage::DecodeStaging::PhysicalSlot,
                false,
                ember_core::stage_contract::SlotMask::EMPTY,
            )
            .unwrap();
            let frame_writes: Vec<&ember_core::FrameWrite> =
                fr.writes.iter().filter(|w| w.launch == 0).collect();
            let resolved: Vec<(u64, usize)> = frame_writes
                .iter()
                .map(|w| {
                    (
                        staging.staging_va(w).unwrap(),
                        w.data.as_ref().map_or(w.len, Vec::len),
                    )
                })
                .collect();
            let mut full_bytes = 0usize;
            for (&w, &(va, len)) in frame_writes.iter().zip(&resolved) {
                let bytes = w.data.clone().unwrap_or_else(|| vec![0u8; len]);
                oracle_vram.write(va, &bytes);
                full_bytes += bytes.len();
            }

            // Mirror `decode_dense_wave_with` -> `launch_dense_batch`.
            wave_resident.invalidate_for_dense();
            resident.prepare_for_step(wave_resident.non_dense_epoch(), submission);
            wave_resident.invalidate_for_dense();
            let count = pack_dense_step_into_arena(
                &mut resident,
                &frame_writes,
                &resolved,
                &[],
                0,
                true,
                &mut arena,
            )
            .unwrap();
            let mut uploaded = 0usize;
            for &(va, off, len, _) in &resident.coalesced_copies {
                let slice = arena.get(off, len);
                actual_vram.write(va, slice);
                uploaded += slice.len();
            }
            submission = seq;
            resident.commit_pending(
                wave_resident.non_dense_epoch(),
                submission,
                (count > 0).then_some(&arena),
            );
            assert_eq!(actual_vram, oracle_vram, "mismatch on step {step}");
            step_bytes.push((full_bytes, uploaded));
        }

        // Step 0 seeds full state; step 1 (consecutive non-prefetched dense
        // step) must elide >100x bytes; step 2 (after external `invalidate()`)
        // must restore the overwritten byte and match full upload again.
        assert_eq!(step_bytes[0].1, step_bytes[0].0);
        assert!(
            step_bytes[1].1 * 100 < step_bytes[1].0,
            "second non-prefetched dense step must elide >100x bytes: {:?}",
            step_bytes[1]
        );
        assert_eq!(step_bytes[2].1, step_bytes[2].0);
        assert_eq!(actual_vram.read_byte(mask_slot0_va), 0xFF);
    }

    #[test]
    fn dense_resident_guards_renamed_grammar_binding_and_vmm_aliases() {
        let (mut pkg, plan, dir, staging, words) = gb202_pkg();
        assert!(can_skip_plan_grammar_masks(&pkg, "decode16"));
        // Adding a second source-29 (`GrammarMask`) binding under another name
        // must disable `plan_graph` grammar-mask skipping so the renamed
        // binding still receives its all-ones write.
        let decode16 = pkg
            .model
            .graphs
            .iter_mut()
            .find(|g| g.name == "decode16")
            .unwrap();
        let mut extra = decode16
            .inputs
            .iter()
            .find(|i| i.source == 29)
            .unwrap()
            .clone();
        extra.name = "aux_grammar_mask".to_string();
        decode16.inputs.push(extra);
        assert!(!can_skip_plan_grammar_masks(&pkg, "decode16"));

        // Cache-only physical aliases (not overlapping any staging buffer) must
        // keep `DenseResident` enabled; an alias overlapping a staging buffer
        // must disable it.
        let cache_only_vmm = ember_core::vmm::parse_vmm(
            "reserve 0x90000000000 4194304\n\
             alloc 0 2097152\n\
             map 0 0x90000000000 0 2097152\n\
             map 0 0x90000200000 0 2097152\n",
        )
        .unwrap();
        assert!(!vmm_has_aliased_staging(&cache_only_vmm, &plan, &dir));

        let mask_va = staging
            .scheduler_staging_va("sampling_grammar_mask", 0, words * 4)
            .unwrap();
        let alias_va = mask_va + 0x1000_0000;
        let staging_alias_vmm = ember_core::vmm::parse_vmm(&format!(
            "reserve {mask_va:#x} 2097152\n\
             reserve {alias_va:#x} 2097152\n\
             alloc 0 2097152\n\
             map 0 {mask_va:#x} 0 2097152\n\
             map 0 {alias_va:#x} 0 2097152\n"
        ))
        .unwrap();
        assert!(vmm_has_aliased_staging(&staging_alias_vmm, &plan, &dir));
        assert!(!DenseResident::from_boot(false, true).enabled);
    }

    #[test]
    fn dense_resident_overlap_and_wrap_fall_back_to_exact_frame_order() {
        let mut arena = CpuTestArena::new(4096);
        let mut resident = DenseResident::new(true);

        // Two overlapping writes: second write must win in exact frame order.
        let w1 = mk_write("page_tables", Some(vec![0xAA; 8]), 8);
        let w2 = mk_write("page_tables", Some(vec![0xBB; 4]), 4);
        let fws = [&w1, &w2];
        let resolved = [(0x1000u64, 8usize), (0x1002u64, 4usize)];
        let count =
            pack_dense_step_into_arena(&mut resident, &fws, &resolved, &[], 0, true, &mut arena)
                .unwrap();
        assert_eq!(count, 2);
        let mut vram = SparseVram::default();
        for &(va, off, len, _) in &resident.coalesced_copies {
            vram.write(va, arena.get(off, len));
        }
        let got: Vec<u8> = (0..8).map(|i| vram.read_byte(0x1000 + i)).collect();
        assert_eq!(got, vec![0xAA, 0xAA, 0xBB, 0xBB, 0xBB, 0xBB, 0xAA, 0xAA]);
        assert!(
            resident.entries.is_empty(),
            "overlap must invalidate shadow"
        );

        // Wrapping VA must also fall back without panicking or reordering.
        let w_wrap = mk_write("page_tables", Some(vec![1, 2, 3, 4]), 4);
        let count = pack_dense_step_into_arena(
            &mut resident,
            &[&w_wrap],
            &[(u64::MAX - 1, 4)],
            &[],
            0,
            true,
            &mut arena,
        )
        .unwrap();
        assert_eq!(count, 1);
        assert_eq!(resident.coalesced_copies[0].0, u64::MAX - 1);
    }

    #[test]
    fn dense_resident_excludes_ineligible_and_deterministic_boots_stay_verbatim() {
        let mut arena = CpuTestArena::new(4096);
        let mut resident = DenseResident::new(true);

        // Ineligible buffers (`query_lengths`, `submission_sequence`,
        // `frame_index`, `token_ids`, `request_pending_token`, unknown) must
        // NEVER be elided across consecutive identical steps.
        let ineligible = [
            mk_write("query_lengths", Some(vec![1, 0, 0, 0]), 4),
            mk_write("submission_sequence", Some(vec![2, 0, 0, 0]), 4),
            mk_write("frame_index", Some(vec![3, 0, 0, 0]), 4),
            mk_write("token_ids", Some(vec![4, 0, 0, 0]), 4),
            mk_write("request_pending_token", Some(vec![5, 0, 0, 0]), 4),
            mk_write("custom_unknown_buf", Some(vec![6, 0, 0, 0]), 4),
        ];
        let fws: Vec<&ember_core::FrameWrite> = ineligible.iter().collect();
        // Deliberately non-contiguous VAs so coalescing does not merge them.
        let resolved: Vec<(u64, usize)> = (0..fws.len())
            .map(|i| (0x2000 + i as u64 * 64, 4))
            .collect();
        for step in 0..3 {
            let count = pack_dense_step_into_arena(
                &mut resident,
                &fws,
                &resolved,
                &[],
                0,
                true,
                &mut arena,
            )
            .unwrap();
            assert_eq!(count, fws.len(), "step {step} must never elide ineligible");
            resident.commit_pending(1, step as i64, Some(&arena));
        }

        // Deterministic boot (`enabled == false`) preserves exact frame order
        // (even unsorted VAs) and emits every write verbatim.
        let mut det = DenseResident::new(false);
        let w_hi = mk_write("page_tables", Some(vec![0x11; 4]), 4);
        let w_lo = mk_write("page_tables", Some(vec![0x22; 4]), 4);
        let count = pack_dense_step_into_arena(
            &mut det,
            &[&w_hi, &w_lo],
            &[(0x5004, 4), (0x5000, 4)],
            &[],
            0,
            true,
            &mut arena,
        )
        .unwrap();
        assert_eq!(count, 2);
        assert_eq!(det.coalesced_copies[0].0, 0x5004);
        assert_eq!(det.coalesced_copies[1].0, 0x5000);
    }

    #[test]
    fn dense_resident_subrange_diff_handles_all_value_transitions() {
        let mut arena = CpuTestArena::new(4096);
        let mut resident = DenseResident::new(true);

        // Step 1: unconstrained grammar (`AllOnes(64)`) + zero-filled page_tables.
        let w_zero = mk_write("page_tables", None, 64);
        let n1 = pack_dense_step_into_arena(
            &mut resident,
            &[&w_zero],
            &[(0x1000, 64)],
            &[(0x2000, None)],
            64,
            true,
            &mut arena,
        )
        .unwrap();
        assert_eq!(n1, 2);
        resident.commit_pending(1, 1, Some(&arena));

        // Step 2: identical -> 0 copies!
        let n2 = pack_dense_step_into_arena(
            &mut resident,
            &[&w_zero],
            &[(0x1000, 64)],
            &[(0x2000, None)],
            64,
            true,
            &mut arena,
        )
        .unwrap();
        assert_eq!(n2, 0);
        resident.commit_pending(1, 2, Option::<&CpuTestArena>::None);

        // Step 3: flip 1 word in grammar mask (AllOnes -> Bytes) and 4 nonzero
        // bytes in page_tables (AllZeros -> Bytes): only 4 bytes uploaded for each!
        let mut mask = vec![u32::MAX; 16];
        mask[7] = 0x1234_5678;
        let mut pt = vec![0u8; 64];
        pt[40..44].copy_from_slice(&0x0403_0201u32.to_le_bytes());
        let w_pt = mk_write("page_tables", Some(pt.clone()), 64);
        let n3 = pack_dense_step_into_arena(
            &mut resident,
            &[&w_pt],
            &[(0x1000, 64)],
            &[(0x2000, Some(&mask))],
            64,
            true,
            &mut arena,
        )
        .unwrap();
        assert_eq!(n3, 2);
        assert_eq!(resident.coalesced_copies[0].0, 0x1000 + 40);
        assert_eq!(resident.coalesced_copies[0].2, 4);
        assert_eq!(resident.coalesced_copies[1].0, 0x2000 + 28);
        assert_eq!(resident.coalesced_copies[1].2, 4);
        resident.commit_pending(1, 3, Some(&arena));

        // Step 4: flip 1 more grammar word (Bytes -> PatchArena) and revert
        // grammar to unconstrained on step 5.
        mask[9] = 0xDEAD_BEEF;
        let n4 = pack_dense_step_into_arena(
            &mut resident,
            &[&w_pt],
            &[(0x1000, 64)],
            &[(0x2000, Some(&mask))],
            64,
            true,
            &mut arena,
        )
        .unwrap();
        assert_eq!(n4, 1);
        assert_eq!(resident.coalesced_copies[0].0, 0x2000 + 36);
        assert_eq!(resident.coalesced_copies[0].2, 4);
        resident.commit_pending(1, 4, Some(&arena));

        let n5 = pack_dense_step_into_arena(
            &mut resident,
            &[&w_pt],
            &[(0x1000, 64)],
            &[(0x2000, None)],
            64,
            true,
            &mut arena,
        )
        .unwrap();
        assert_eq!(n5, 1);
        assert_eq!(resident.coalesced_copies[0].0, 0x2000);
        assert_eq!(resident.coalesced_copies[0].2, 64);
        resident.commit_pending(1, 5, Some(&arena));
        assert_eq!(
            resident.entries.get(&0x2000),
            Some(&DenseResidentValue::AllOnes(64))
        );
    }

    #[test]
    fn dense_resident_in_place_page_table_append_elides_prefix_and_commits_tail() {
        let mut resident = DenseResident::new(true);
        let mut arena = CpuTestArena::default();
        let mut pages = vec![10u8, 0, 0, 0, 20, 0, 0, 0, 30, 0, 0, 0, 40, 0, 0, 0];
        let mk = |buf: &[u8]| ember_core::FrameWrite {
            launch: 0,
            buffer: "page_tables".into(),
            offset: 0,
            alloc: None,
            data: Some(buf.to_vec()),
            len: buf.len(),
            addr: 0x4000,
            synchronous: false,
            stream: None,
        };
        let w0 = mk(&pages);
        assert_eq!(
            pack_dense_step_into_arena(
                &mut resident,
                &[&w0],
                &[(0x4000, pages.len())],
                &[],
                0,
                true,
                &mut arena,
            )
            .unwrap(),
            1
        );
        resident.commit_pending(1, 1, Some(&arena));

        // Append +4 B (1 new KV page): must upload ONLY 4 B at 0x4010 via AppendArena.
        pages.extend_from_slice(&[50, 0, 0, 0]);
        let w1 = mk(&pages);
        assert_eq!(
            pack_dense_step_into_arena(
                &mut resident,
                &[&w1],
                &[(0x4000, pages.len())],
                &[],
                0,
                true,
                &mut arena,
            )
            .unwrap(),
            1
        );
        assert_eq!(resident.coalesced_copies[0].0, 0x4010);
        assert_eq!(resident.coalesced_copies[0].2, 4);
        assert!(matches!(
            resident.pending_ops.as_slice(),
            [DensePendingOp::AppendArena {
                va: 0x4000,
                prev_len: 16,
                tail_len: 4,
                ..
            }]
        ));
        resident.commit_pending(1, 2, Some(&arena));
        assert_eq!(
            resident.entries.get(&0x4000),
            Some(&DenseResidentValue::Bytes(pages.clone()))
        );
        // Next identical step must elide 100% (0 copies).
        assert_eq!(
            pack_dense_step_into_arena(
                &mut resident,
                &[&w1],
                &[(0x4000, pages.len())],
                &[],
                0,
                true,
                &mut arena,
            )
            .unwrap(),
            0
        );
    }

    #[test]
    fn fail_tag_mismatched_rows_is_zero_alloc_when_healthy_and_isolates_faulted_rows() {
        const LANES: usize = 64;
        const PAGE_TOKENS: usize = 16;
        let pool = PagePool::new(LANES * 8);
        let mut serving = crate::serve::tests::replay_serving(false, &[], false);
        serving.page_tokens = PAGE_TOKENS;
        serving.kv_pool = Some(pool.clone());

        let mut prefix_leases = Vec::with_capacity(LANES);
        let mut live = Vec::with_capacity(LANES);
        let mut slots = Vec::with_capacity(LANES);
        let mut generations = Vec::with_capacity(LANES);
        let mut prefix_tags = Vec::with_capacity(LANES);
        let mut lease_tags = Vec::with_capacity(LANES);

        for i in 0..LANES {
            let p_lease = pool.lease(4).expect("prefix lease");
            let s_lease = pool.lease(4).expect("suffix lease");
            let p_tag = p_lease.tag();
            let s_tag = s_lease.tag();
            let mut pages: Vec<i32> = p_lease.pages().iter().map(|&p| p as i32).collect();
            pages.extend(s_lease.pages().iter().map(|&p| p as i32));
            prefix_leases.push(Some(p_lease));

            let (conn, _client) = crate::serve::tests::deferred_pair();
            let mut lane = crate::serve::tests::test_live(conn);
            lane.slot = i as i64;
            lane.resume.generation = 100 + i as i64;
            lane.resume.prefix_len = 4 * PAGE_TOKENS;
            lane.pages = pages;
            lane.pool_lease = Some(s_lease);
            live.push(lane);

            slots.push(i as i64);
            generations.push(100 + i as i64);
            prefix_tags.push(p_tag);
            lease_tags.push(s_tag);
        }

        let inflight = DenseInflight {
            sequence: 1,
            slots,
            generations,
            prefix_tags,
            lease_tags,
            frame: 0,
            event: None,
            timeline: None,
            engram: None,
            staged: None,
            plan_us: 0,
            stage_us: 0,
            build_us: 0,
            launch_us: 0,
        };
        let row_map = inflight.row_map();
        let mut commit = vec![true; LANES];

        let (allocs_with_map, res_with_map) = crate::serve::tests::count_allocations(|| {
            serving.fail_tag_mismatched_rows_with_map(&inflight, &row_map, &mut live, &mut commit)
        });
        res_with_map.expect("healthy with_map tag check");
        assert_eq!(
            allocs_with_map.allocations, 0,
            "healthy fail_tag_mismatched_rows_with_map allocated {} bytes",
            allocs_with_map.bytes
        );

        let (allocs_wrapper, res_wrapper) = crate::serve::tests::count_allocations(|| {
            serving.fail_tag_mismatched_rows(&inflight, &mut live, &mut commit)
        });
        res_wrapper.expect("healthy wrapper tag check");
        assert_eq!(
            allocs_wrapper.allocations, 0,
            "healthy fail_tag_mismatched_rows allocated {} bytes",
            allocs_wrapper.bytes
        );
        assert!(commit.iter().all(|&c| c));
        assert!(live.iter().all(|l| !l.done && l.failure.is_none()));

        // Fault two rows: drop lane 7's suffix lease and lane 42's prefix lease,
        // then re-lease 4 pages (first-fit reuses lane 7's earlier suffix pages
        // with a fresh tag, while lane 42's prefix pages stay free with tag 0).
        live[7].pool_lease = None;
        prefix_leases[42] = None;
        let reused = pool.lease(4).expect("re-lease freed pages");

        serving
            .fail_tag_mismatched_rows_with_map(&inflight, &row_map, &mut live, &mut commit)
            .expect("mismatch path isolates faulted rows");
        for (idx, lane) in live.iter().enumerate() {
            if idx == 7 || idx == 42 {
                assert!(!commit[idx], "faulted lane {idx} commit must be cleared");
                assert!(lane.done, "faulted lane {idx} must be marked done");
                let err = lane
                    .failure
                    .as_ref()
                    .expect("faulted lane must record PageTagMismatch");
                let mismatch = err
                    .downcast_ref::<PageTagMismatch>()
                    .expect("typed PageTagMismatch");
                assert_eq!(mismatch.row, idx);
                assert_eq!(mismatch.slot, idx as i64);
                let expected_found = if idx == 7 { reused.tag() } else { 0 };
                assert_eq!(mismatch.found, expected_found);
            } else {
                assert!(commit[idx], "healthy lane {idx} commit must stay true");
                assert!(!lane.done && lane.failure.is_none());
            }
        }

        // Geometry validation errors fail closed before locking the pool.
        let mut short_inflight = inflight;
        short_inflight.prefix_tags.pop();
        let err = serving
            .fail_tag_mismatched_rows(&short_inflight, &mut live, &mut commit)
            .expect_err("missing prefix tag must fail");
        assert!(err.to_string().contains("has no prefix tag"));

        live[0].resume.prefix_len = (live[0].pages.len() + 1) * PAGE_TOKENS;
        let err = serving
            .fail_tag_mismatched_rows(&short_inflight, &mut live, &mut commit)
            .expect_err("over-advertised restored pages must fail");
        assert!(err.to_string().contains("cannot tag-check the row"));
    }

    #[test]
    fn dense_publication_index_matches_linear_find_across_all_tiers_and_duplicates() {
        fn make_pub(lane: usize, tok: u32) -> crate::logprobs_live::LanePublication {
            crate::logprobs_live::LanePublication {
                lane,
                recorded: vec![tok],
                tokens: vec![tok],
                stopped: false,
                entries: Vec::new(),
            }
        }

        // Empty tier: None, empty slice, or zero live lanes.
        assert!(matches!(
            DensePublicationIndex::build(None, 32),
            DensePublicationIndex::Empty
        ));
        assert!(matches!(
            DensePublicationIndex::build(Some(&[]), 32),
            DensePublicationIndex::Empty
        ));
        let one = [make_pub(0, 1)];
        assert!(matches!(
            DensePublicationIndex::build(Some(&one), 0),
            DensePublicationIndex::Empty
        ));

        // Linear tier (<= 8 publications) with duplicates and out-of-range lane.
        let linear_pubs = vec![
            make_pub(5, 10),
            make_pub(2, 20),
            make_pub(5, 99),
            make_pub(100, 30),
        ];
        let linear_idx = DensePublicationIndex::build(Some(&linear_pubs), 16);
        assert!(matches!(linear_idx, DensePublicationIndex::Linear(_)));
        for row in 0..16 {
            assert_eq!(
                linear_idx.get(row).map(|p| &p.tokens),
                linear_pubs
                    .iter()
                    .find(|p| p.lane == row)
                    .map(|p| &p.tokens),
                "linear mismatch at row {row}"
            );
        }

        // InlineRows tier (live_len <= 512, > 8 publications): zero heap allocations.
        let inline_pubs: Vec<_> = (0..64usize)
            .rev()
            .map(|i| make_pub(i * 3, (i as u32) + 100))
            .chain([make_pub(6, 999), make_pub(500, 888)])
            .collect();
        let (allocs, inline_idx) = crate::serve::tests::count_allocations(|| {
            DensePublicationIndex::build(Some(&inline_pubs), 256)
        });
        assert_eq!(
            allocs.allocations, 0,
            "InlineRows allocated {} bytes",
            allocs.bytes
        );
        assert!(matches!(
            inline_idx,
            DensePublicationIndex::InlineRows { .. }
        ));
        for row in 0..260 {
            assert_eq!(
                inline_idx.get(row).map(|p| &p.tokens),
                (row < 256)
                    .then(|| inline_pubs
                        .iter()
                        .find(|p| p.lane == row)
                        .map(|p| &p.tokens))
                    .flatten(),
                "inline mismatch at row {row}"
            );
        }

        // HeapRows tier (live_len > 512, > 8 publications).
        let heap_pubs: Vec<_> = (0..300usize)
            .map(|i| make_pub((i * 19) % 600, (i as u32) + 1))
            .chain([make_pub(0, 777), make_pub(700, 666)])
            .collect();
        let heap_idx = DensePublicationIndex::build(Some(&heap_pubs), 600);
        assert!(matches!(heap_idx, DensePublicationIndex::HeapRows { .. }));
        for row in 0..605 {
            assert_eq!(
                heap_idx.get(row).map(|p| &p.tokens),
                (row < 600)
                    .then(|| heap_pubs.iter().find(|p| p.lane == row).map(|p| &p.tokens))
                    .flatten(),
                "heap mismatch at row {row}"
            );
        }
    }

    #[test]
    fn lookup_live_generation_for_slot_matches_linear_find_across_all_shapes() {
        fn make_live(slot: i64, generation: i64) -> Live {
            let (conn, _client) = crate::serve::tests::deferred_pair();
            let mut live = crate::serve::tests::test_live(conn);
            live.slot = slot;
            live.resume.generation = generation;
            live
        }

        // 1. Strictly ascending slice: sequential rich queries, gaps, backtrack, and past-end.
        let asc: Vec<Live> = (0..64i64).map(|i| make_live(i * 2, 1_000 + i)).collect();
        assert!(asc.windows(2).all(|w| w[0].slot < w[1].slot));
        let probes = [-1, 0, 1, 4, 10, 11, 64, 126, 127, 200, 12, 0, 126, 42, -5];
        let (allocs, ()) = crate::serve::tests::count_allocations(|| {
            let mut cursor = 0usize;
            for &slot in &probes {
                let got = lookup_live_generation_for_slot(&asc, slot, true, &mut cursor);
                let want = asc
                    .iter()
                    .find(|l| l.slot == slot)
                    .map_or(0, |l| l.resume.generation);
                assert_eq!(got, want, "ascending mismatch for slot {slot}");
            }
        });
        assert_eq!(allocs.allocations, 0);

        // 2. Empty slice.
        let empty: Vec<Live> = Vec::new();
        let mut cursor = 0usize;
        assert_eq!(
            lookup_live_generation_for_slot(&empty, 0, true, &mut cursor),
            0
        );

        // 3. Unsorted / duplicate slots fall back cleanly to first-match linear find.
        let dup = vec![
            make_live(10, 111),
            make_live(5, 222),
            make_live(10, 333),
            make_live(20, 444),
        ];
        assert!(!dup.windows(2).all(|w| w[0].slot < w[1].slot));
        let mut cursor = 0usize;
        for slot in [-1, 5, 10, 15, 20] {
            let got = lookup_live_generation_for_slot(&dup, slot, false, &mut cursor);
            let want = dup
                .iter()
                .find(|l| l.slot == slot)
                .map_or(0, |l| l.resume.generation);
            assert_eq!(got, want, "unsorted/dup mismatch for slot {slot}");
        }
    }
}
