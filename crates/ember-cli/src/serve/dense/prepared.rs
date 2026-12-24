//! Host-frame prebuild for the DP-EP Wide dense decode successor.
//!
//! The DP-EP wave locks its next graph and lane set at a world boundary, so a
//! dense decode step cannot enqueue its successor behind the running graph the
//! way the single-rank dense pipeline prefetches one. Its host-side contract
//! frame, however, is a pure CPU build for a graph whose next token is the
//! device `request_pending_token` page. For a lane set predicted to survive
//! (`dense_lane_survives_next`), the frame for step `N+1` can be built while
//! step `N` is executing on the device and then reused at the next boundary
//! only when every input that shaped the frame matches the actual launch.
//!
//! The prebuild never uploads staging bytes, reserves pages, enqueues a graph
//! or touches the completion table: a miss simply discards the cached frame
//! and the boundary rebuilds exactly as before. The key covers the generation,
//! graph, submission sequence, padded/skip-mask shape, shared sampling and
//! budget, EOS list and each lane's ordered slot/state row, generation,
//! effective consumed position, sampling seed/top-k, budget and page row.
//! Pending tokens are deliberately absent because the prebuild only applies to
//! a graph whose pending token is read from the device page, never staged as a
//! host token input (the same predicate the dense prefetch pipeline uses).

use super::resident::can_skip_plan_grammar_masks;
use crate::contract_stage::{
    decode_batch_compiled_refs_skip_grammar, BatchLaneRef, DecodeStaging, Report,
};
use crate::serve::{dense_lane_survives_next, Live, Serving};
use ember_core::frame::Frame;
use ember_core::stage::Sampling;
use ember_core::stage_contract::SlotMask;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct DenseFrameLaneKey {
    slot: i64,
    state_slot: i64,
    generation: i64,
    consumed: i64,
    seed: u64,
    sampling_temperature: u32,
    sampling_top_p: u32,
    sampling_min_p: u32,
    sampling_repeat_penalty: u32,
    sampling_presence_penalty: u32,
    sampling_frequency_penalty: u32,
    top_k: i32,
    budget: u32,
    pages: std::ops::Range<usize>,
}

/// Exact host-side key for one dense decode contract frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct DenseFrameKey {
    generation: u64,
    graph: String,
    sequence: i64,
    padded_rows: bool,
    skip_grammar_slots: SlotMask,
    sampling_seed: u64,
    sampling_temperature: u32,
    sampling_top_p: u32,
    sampling_min_p: u32,
    sampling_repeat_penalty: u32,
    sampling_presence_penalty: u32,
    sampling_frequency_penalty: u32,
    sampling_top_k: i32,
    budget: u32,
    eos: Vec<u32>,
    lanes: Vec<DenseFrameLaneKey>,
    pages: Vec<i32>,
}

/// A host-built frame waiting for the next dense boundary.
#[derive(Debug)]
pub(super) struct PreparedDenseFrame {
    key: DenseFrameKey,
    frame: Frame,
    report: Report,
}

/// Build the canonical key for a device-pending dense frame. `lanes` must be
/// the ordered `BatchLaneRef`s the frame was (or will be) built from, so
/// `consumed` already includes any predicted `extra_steps`.
#[allow(clippy::too_many_arguments)]
pub(super) fn dense_frame_key(
    generation: u64,
    graph: &str,
    lanes: &[BatchLaneRef<'_>],
    sampling: &Sampling,
    budget: u32,
    eos: &[u32],
    sequence: i64,
    padded_rows: bool,
    skip_grammar_slots: SlotMask,
) -> DenseFrameKey {
    let mut pages = Vec::with_capacity(lanes.iter().map(|lane| lane.pages.len()).sum());
    let lane_keys = lanes
        .iter()
        .map(|lane| DenseFrameLaneKey {
            slot: lane.slot,
            state_slot: lane.state_slot,
            generation: lane.generation,
            consumed: lane.consumed,
            seed: lane.sampling.seed,
            sampling_temperature: lane.sampling.temperature.to_bits(),
            sampling_top_p: lane.sampling.top_p.to_bits(),
            sampling_min_p: lane.sampling.min_p.to_bits(),
            sampling_repeat_penalty: lane.sampling.repeat_penalty.to_bits(),
            sampling_presence_penalty: lane.sampling.presence_penalty.to_bits(),
            sampling_frequency_penalty: lane.sampling.frequency_penalty.to_bits(),
            top_k: lane.sampling.top_k,
            budget: lane.budget,
            pages: {
                let start = pages.len();
                pages.extend_from_slice(lane.pages);
                start..pages.len()
            },
        })
        .collect();
    DenseFrameKey {
        generation,
        graph: graph.to_string(),
        sequence,
        padded_rows,
        skip_grammar_slots,
        sampling_seed: sampling.seed,
        sampling_temperature: sampling.temperature.to_bits(),
        sampling_top_p: sampling.top_p.to_bits(),
        sampling_min_p: sampling.min_p.to_bits(),
        sampling_repeat_penalty: sampling.repeat_penalty.to_bits(),
        sampling_presence_penalty: sampling.presence_penalty.to_bits(),
        sampling_frequency_penalty: sampling.frequency_penalty.to_bits(),
        sampling_top_k: sampling.top_k,
        budget,
        eos: eos.to_vec(),
        lanes: lane_keys,
        pages,
    }
}

/// Take the prepared frame only when every frame input matches the launch.
/// Comparison is allocation-free and happens before the frame can be reused;
/// a mismatch discards the cached frame.
#[allow(clippy::too_many_arguments)]
pub(super) fn take_prepared_for_launch(
    prepared: &mut Option<PreparedDenseFrame>,
    generation: u64,
    graph: &str,
    lanes: &[BatchLaneRef<'_>],
    sampling: &Sampling,
    budget: u32,
    eos: &[u32],
    sequence: i64,
    padded_rows: bool,
    skip_grammar_slots: SlotMask,
) -> Option<(Frame, Report)> {
    let candidate = prepared.take()?;
    let key = &candidate.key;
    let sampling_matches = key.sampling_seed == sampling.seed
        && key.sampling_temperature == sampling.temperature.to_bits()
        && key.sampling_top_p == sampling.top_p.to_bits()
        && key.sampling_min_p == sampling.min_p.to_bits()
        && key.sampling_repeat_penalty == sampling.repeat_penalty.to_bits()
        && key.sampling_presence_penalty == sampling.presence_penalty.to_bits()
        && key.sampling_frequency_penalty == sampling.frequency_penalty.to_bits()
        && key.sampling_top_k == sampling.top_k;
    // Mirror the builder's admission guards that are not frame bytes: a
    // negative pending token is refused when the package has the pending page
    // (`decode_batch...`), and a shared-sampling graph refuses lanes whose
    // full distribution or budget disagrees with the first lane. Prebuild only
    // succeeds after those checks, so requiring the same full lane sampling
    // fields here prevents a hit from skipping them.
    let matches = key.generation == generation
        && key.graph == graph
        && key.sequence == sequence
        && key.padded_rows == padded_rows
        && key.skip_grammar_slots == skip_grammar_slots
        && key.budget == budget
        && key.eos.as_slice() == eos
        && sampling_matches
        && key.lanes.len() == lanes.len()
        && key.lanes.iter().zip(lanes).all(|(key, lane)| {
            lane.pending >= 0
                && key.slot == lane.slot
                && key.state_slot == lane.state_slot
                && key.generation == lane.generation
                && key.consumed == lane.consumed
                && key.seed == lane.sampling.seed
                && key.sampling_temperature == lane.sampling.temperature.to_bits()
                && key.sampling_top_p == lane.sampling.top_p.to_bits()
                && key.sampling_min_p == lane.sampling.min_p.to_bits()
                && key.sampling_repeat_penalty == lane.sampling.repeat_penalty.to_bits()
                && key.sampling_presence_penalty == lane.sampling.presence_penalty.to_bits()
                && key.sampling_frequency_penalty == lane.sampling.frequency_penalty.to_bits()
                && key.top_k == lane.sampling.top_k
                && key.budget == lane.budget
                && &candidate.key.pages[key.pages.clone()] == lane.pages
        });
    if matches {
        Some((candidate.frame, candidate.report))
    } else {
        None
    }
}

/// The padded-row and grammar-skip shape shared by the boundary launch and the
/// window prebuild, so both compute the same frame key.
pub(super) fn dense_frame_shape(serving: &Serving, graph: &str, lanes: usize) -> (bool, SlotMask) {
    let words = serving.grammar.as_ref().map_or(0, |boot| boot.mask_words);
    let skip_grammar_slots = if words > 0 && can_skip_plan_grammar_masks(&serving.contracts, graph)
    {
        SlotMask::ALL
    } else {
        SlotMask::EMPTY
    };
    let graph_width = crate::decode_batch::graph_width(graph).map_or(0, |width| width as usize);
    let padded_rows = serving.decode_wave.padded()
        || ((serving.decode_wave.cover() || serving.is_dp_ep_world()) && graph_width > lanes);
    (padded_rows, skip_grammar_slots)
}

impl Serving {
    /// Build the next dense decode frame while the current DP-EP dense step is
    /// on the device. Failures and refusals leave no prepared frame and never
    /// fail the running step.
    pub(crate) fn prepare_dense_successor_frame(&mut self, ready: &[Live], graph: &str) {
        self.dense_resident.prepared = None;
        if ready.is_empty() || !self.dense_host_preview_allowed() {
            return;
        }
        let eligible: Vec<&Live> = ready
            .iter()
            .filter(|lane| dense_lane_survives_next(lane))
            .collect();
        if eligible.is_empty()
            || eligible.iter().any(|lane| lane.pending < 0)
            || !self.dense_lookahead_lanes_possible(&eligible)
            || !self.dense_lookahead_graph_possible(eligible.len(), graph, false)
        {
            return;
        }
        let sequence = self.submission.saturating_add(1);
        let (padded_rows, skip_grammar_slots) = dense_frame_shape(self, graph, eligible.len());
        let sampling = &eligible[0].sampling;
        let budget = eligible[0].budget;
        let tokens: Vec<[u32; 1]> = eligible
            .iter()
            .map(|lane| [lane.pending.max(0) as u32])
            .collect();
        let lanes: Vec<BatchLaneRef<'_>> = eligible
            .iter()
            .zip(&tokens)
            .map(|(lane, token)| lane.dense_input_row_ref(lane.steps, 1, token))
            .collect();
        let built = {
            let compiled =
                match self
                    .dense_resident
                    .compiled_graph(graph, &self.contracts, &self.s.plan)
                {
                    Ok(compiled) => compiled,
                    Err(_) => return,
                };
            decode_batch_compiled_refs_skip_grammar(
                compiled,
                &self.contracts,
                &self.s.plan,
                graph,
                &lanes,
                sampling,
                budget,
                &self.eos,
                sequence,
                DecodeStaging::PhysicalSlot,
                padded_rows,
                skip_grammar_slots,
            )
        };
        if let Ok((frame, report)) = built {
            let key = dense_frame_key(
                self.generation,
                graph,
                &lanes,
                sampling,
                budget,
                &self.eos,
                sequence,
                padded_rows,
                skip_grammar_slots,
            );
            self.dense_resident.prepared = Some(PreparedDenseFrame { key, frame, report });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sampling(seed: u64) -> Sampling {
        Sampling {
            seed,
            temperature: 0.7,
            top_p: 0.95,
            min_p: 0.05,
            repeat_penalty: 1.1,
            presence_penalty: 0.1,
            frequency_penalty: 0.2,
            top_k: 40,
        }
    }

    fn lane<'a>(
        slot: i64,
        tokens: &'a [u32],
        pages: &'a [i32],
        sampling: &'a Sampling,
        consumed: i64,
    ) -> BatchLaneRef<'a> {
        BatchLaneRef {
            slot,
            state_slot: slot + 1,
            generation: 7,
            consumed,
            pending: 11,
            tokens,
            pages,
            sampling,
            budget: 64,
        }
    }

    #[test]
    fn dense_frame_key_ignores_device_pending_only_and_tracks_inputs() {
        let sampling = sampling(1);
        let tokens_a = [11u32];
        let tokens_b = [29u32];
        let pages = [1i32, 2, 3, 4];
        let base = [lane(0, &tokens_a, &pages, &sampling, 21)];
        let mut changed_pending = base;
        changed_pending[0].pending = 29;
        changed_pending[0].tokens = &tokens_b;
        let key = dense_frame_key(
            1,
            "decode4",
            &base,
            &sampling,
            64,
            &[2, 3],
            100,
            false,
            SlotMask::EMPTY,
        );
        let same = dense_frame_key(
            1,
            "decode4",
            &changed_pending,
            &sampling,
            64,
            &[2, 3],
            100,
            false,
            SlotMask::EMPTY,
        );
        assert_eq!(
            key, same,
            "device-pending token changes are not frame inputs"
        );

        assert_ne!(
            key,
            dense_frame_key(
                2,
                "decode4",
                &base,
                &sampling,
                64,
                &[2, 3],
                100,
                false,
                SlotMask::EMPTY
            ),
            "generation"
        );
        assert_ne!(
            key,
            dense_frame_key(
                1,
                "decode8",
                &base,
                &sampling,
                64,
                &[2, 3],
                100,
                false,
                SlotMask::EMPTY
            ),
            "graph"
        );
        assert_ne!(
            key,
            dense_frame_key(
                1,
                "decode4",
                &base,
                &sampling,
                64,
                &[2, 3],
                101,
                false,
                SlotMask::EMPTY
            ),
            "sequence"
        );
        assert_ne!(
            key,
            dense_frame_key(
                1,
                "decode4",
                &base,
                &sampling,
                64,
                &[2, 3],
                100,
                true,
                SlotMask::EMPTY
            ),
            "padded shape"
        );
        assert_ne!(
            key,
            dense_frame_key(
                1,
                "decode4",
                &base,
                &sampling,
                64,
                &[2, 3],
                100,
                false,
                SlotMask::ALL
            ),
            "grammar skip mask"
        );
        assert_ne!(
            key,
            dense_frame_key(
                1,
                "decode4",
                &base,
                &sampling,
                65,
                &[2, 3],
                100,
                false,
                SlotMask::EMPTY
            ),
            "shared budget"
        );
        assert_ne!(
            key,
            dense_frame_key(
                1,
                "decode4",
                &base,
                &sampling,
                64,
                &[2, 4],
                100,
                false,
                SlotMask::EMPTY
            ),
            "EOS list"
        );
        let mut changed_sampling = sampling.clone();
        changed_sampling.temperature = 0.8;
        assert_ne!(
            key,
            dense_frame_key(
                1,
                "decode4",
                &base,
                &changed_sampling,
                64,
                &[2, 3],
                100,
                false,
                SlotMask::EMPTY
            ),
            "shared sampling block"
        );

        let mut changed = base;
        changed[0].slot = 1;
        assert_ne!(
            key,
            dense_frame_key(
                1,
                "decode4",
                &changed,
                &sampling,
                64,
                &[2, 3],
                100,
                false,
                SlotMask::EMPTY
            ),
            "slot"
        );
        let mut changed = base;
        changed[0].state_slot = 9;
        assert_ne!(
            key,
            dense_frame_key(
                1,
                "decode4",
                &changed,
                &sampling,
                64,
                &[2, 3],
                100,
                false,
                SlotMask::EMPTY
            ),
            "state slot"
        );
        let mut changed = base;
        changed[0].generation = 8;
        assert_ne!(
            key,
            dense_frame_key(
                1,
                "decode4",
                &changed,
                &sampling,
                64,
                &[2, 3],
                100,
                false,
                SlotMask::EMPTY
            ),
            "lane generation"
        );
        let mut changed = base;
        changed[0].consumed = 22;
        assert_ne!(
            key,
            dense_frame_key(
                1,
                "decode4",
                &changed,
                &sampling,
                64,
                &[2, 3],
                100,
                false,
                SlotMask::EMPTY
            ),
            "effective consumed position"
        );
        let mut changed = base;
        changed[0].budget = 65;
        assert_ne!(
            key,
            dense_frame_key(
                1,
                "decode4",
                &changed,
                &sampling,
                64,
                &[2, 3],
                100,
                false,
                SlotMask::EMPTY
            ),
            "lane budget"
        );
        let mut changed_sampling = sampling.clone();
        changed_sampling.seed = 2;
        let mut changed = base;
        changed[0].sampling = &changed_sampling;
        assert_ne!(
            key,
            dense_frame_key(
                1,
                "decode4",
                &changed,
                &changed_sampling,
                64,
                &[2, 3],
                100,
                false,
                SlotMask::EMPTY
            ),
            "lane seed"
        );
        let mut changed_sampling = sampling.clone();
        changed_sampling.top_k = 41;
        let mut changed = base;
        changed[0].sampling = &changed_sampling;
        assert_ne!(
            key,
            dense_frame_key(
                1,
                "decode4",
                &changed,
                &changed_sampling,
                64,
                &[2, 3],
                100,
                false,
                SlotMask::EMPTY
            ),
            "lane top-k"
        );
        let mut changed_sampling = sampling.clone();
        changed_sampling.temperature = 0.9;
        let pair = [base[0], lane(1, &tokens_b, &pages[2..], &sampling, 12)];
        let pair_key = |rows: &[BatchLaneRef<'_>]| {
            dense_frame_key(
                1,
                "decode4",
                rows,
                &sampling,
                64,
                &[2, 3],
                100,
                false,
                SlotMask::EMPTY,
            )
        };
        let mut second = pair;
        second[1].sampling = &changed_sampling;
        assert_ne!(pair_key(&pair), pair_key(&second));
        let mut split = pair;
        split[0].pages = &pages[..2];
        let joined = [3, 4, 3, 4];
        split[1].pages = &joined;
        assert_ne!(
            pair_key(&pair),
            pair_key(&split),
            "same IDs, different rows"
        );
        let changed_pages = [1i32, 2, 3, 5];
        let mut changed = base;
        changed[0].pages = &changed_pages;
        assert_ne!(
            key,
            dense_frame_key(
                1,
                "decode4",
                &changed,
                &sampling,
                64,
                &[2, 3],
                100,
                false,
                SlotMask::EMPTY
            ),
            "page row"
        );
    }

    #[test]
    fn take_prepared_reuses_only_an_exact_key_and_clears_the_slot() {
        let sampling = sampling(1);
        let tokens = [11u32];
        let pages = [1i32, 2];
        let lanes = [lane(0, &tokens, &pages, &sampling, 21)];
        let key = dense_frame_key(
            1,
            "decode4",
            &lanes,
            &sampling,
            64,
            &[2],
            100,
            false,
            SlotMask::EMPTY,
        );
        let prepared_frame = PreparedDenseFrame {
            key: key.clone(),
            frame: Frame::default(),
            report: Report {
                graph: "decode4".into(),
                bytes: 0,
                skipped: Vec::new(),
                sample: true,
                pending_input: true,
                prompt_start: 0,
                prompt_end: 0,
                frame: 0,
                sequence: 100,
                boundary: None,
            },
        };
        let mut slot = Some(prepared_frame);
        assert!(take_prepared_for_launch(
            &mut slot,
            1,
            "decode4",
            &lanes,
            &sampling,
            64,
            &[2],
            101,
            false,
            SlotMask::EMPTY,
        )
        .is_none());
        assert!(slot.is_none(), "a miss must not retain the stale frame");

        let prepared_frame = PreparedDenseFrame {
            key: key.clone(),
            frame: Frame::default(),
            report: Report {
                graph: "decode4".into(),
                bytes: 0,
                skipped: Vec::new(),
                sample: true,
                pending_input: true,
                prompt_start: 0,
                prompt_end: 0,
                frame: 0,
                sequence: 100,
                boundary: None,
            },
        };
        let mut negative_pending = [lanes[0]];
        negative_pending[0].pending = -1;
        let mut slot = Some(prepared_frame);
        assert!(
            take_prepared_for_launch(
                &mut slot,
                1,
                "decode4",
                &negative_pending,
                &sampling,
                64,
                &[2],
                100,
                false,
                SlotMask::EMPTY,
            )
            .is_none(),
            "a negative pending token must fall through to the builder guard"
        );
        assert!(slot.is_none());

        let prepared_frame = PreparedDenseFrame {
            key: key.clone(),
            frame: Frame::default(),
            report: Report {
                graph: "decode4".into(),
                bytes: 0,
                skipped: Vec::new(),
                sample: true,
                pending_input: true,
                prompt_start: 0,
                prompt_end: 0,
                frame: 0,
                sequence: 100,
                boundary: None,
            },
        };
        let mut slot = Some(prepared_frame);
        let hit = take_prepared_for_launch(
            &mut slot,
            1,
            "decode4",
            &lanes,
            &sampling,
            64,
            &[2],
            100,
            false,
            SlotMask::EMPTY,
        )
        .expect("exact key hit");
        assert_eq!(hit.1.sequence, 100);
        assert!(slot.is_none());
    }

    #[test]
    fn device_pending_frame_bytes_ignore_host_pending_and_token_values() {
        let (pkg, plan) = crate::contract_spec::measured_gb202();
        let graph = pkg
            .model
            .graphs
            .iter()
            .find(|g| {
                g.name.starts_with("decode")
                    && g.pending_token.as_deref() == Some("request_pending_token")
                    && crate::contract_stage::consumes_pending_page(g)
                    && !super::super::hosts_decode_token(g)
            })
            .expect("measured package has a device-pending decode graph")
            .name
            .clone();
        let compiled = crate::contract_stage::CompiledDenseGraph::compile(&pkg, &plan, &graph)
            .expect("compile measured dense graph");
        let sampling = sampling(1);
        let pages = [1i32, 2, 3, 4];
        let old_tokens = [11u32];
        let new_tokens = [31u32];
        let old_lanes = [BatchLaneRef {
            slot: 0,
            state_slot: 1,
            generation: 1,
            consumed: 32,
            pending: 11,
            tokens: &old_tokens,
            pages: &pages,
            sampling: &sampling,
            budget: 128,
        }];
        let new_lanes = [BatchLaneRef {
            slot: 0,
            state_slot: 1,
            generation: 1,
            consumed: 32,
            pending: 31,
            tokens: &new_tokens,
            pages: &pages,
            sampling: &sampling,
            budget: 128,
        }];
        let build = |lanes: &[BatchLaneRef<'_>]| {
            crate::contract_stage::decode_batch_compiled_refs_skip_grammar(
                &compiled,
                &pkg,
                &plan,
                &graph,
                lanes,
                &sampling,
                128,
                &[1],
                7,
                DecodeStaging::PhysicalSlot,
                false,
                SlotMask::ALL,
            )
            .expect("device-pending dense frame")
        };
        let (old_frame, old_report) = build(&old_lanes);
        let (new_frame, new_report) = build(&new_lanes);
        assert_eq!(old_frame.writes, new_frame.writes);
        assert_eq!(old_report.graph, new_report.graph);
        assert_eq!(old_report.frame, new_report.frame);
        assert_eq!(old_report.sequence, new_report.sequence);
        assert_eq!(old_report.pending_input, new_report.pending_input);
    }
}
