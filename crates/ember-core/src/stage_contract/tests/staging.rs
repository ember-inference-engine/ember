//! The staging tests: buffers, layouts, frames, commands and lanes.
    use super::*;
    #[test]
    fn the_completion_frame_is_the_layout_frame_not_the_lane_axis() {
        let three = plan_with(vec![buffer(
            "completion_records",
            "int64",
            2 * 16 * 24 * 8,
            &[2, 16, 24],
        )]);
        assert_eq!(completion_frame(&three, 1), 1);
        assert_eq!(completion_frame(&three, 2), 0);
        assert_eq!(completion_frame(&three, 9), 1);

        // A two-axis `[lanes, words]` table is one frame; the first axis is
        // the lane count, not a frame count. Staging `seq % lanes` would name
        // a frame the table does not have.
        let two = plan_with(vec![buffer(
            "completion_records",
            "int64",
            16 * 24 * 8,
            &[16, 24],
        )]);
        assert_eq!(completion_frame(&two, 7), 0);
        let header_only = plan_with(vec![buffer(
            "completion_records",
            "int64",
            16 * 8 * 8,
            &[16, 8],
        )]);
        assert_eq!(completion_frame(&header_only, 7), 0);
    }

    #[test]
    fn a_prompt_token_stages_one_eight_byte_id_per_token() {
        let tokens = [248045u32, 846, 198];
        let pages = [0i32, 1];
        let s = sampling();
        let c = ctx(&tokens, &pages, &s);
        let g = graph(4);
        let (_, bytes) = stage(
            &input("token_ids", 7, indexing::PACKED_TOKEN),
            &buffer("token_ids", "int64", 32_768, &[4096]),
            &g,
            &c,
        )
        .unwrap();
        assert_eq!(bytes.len(), 24, "three ids, eight bytes each");
        assert_eq!(&bytes[..8], &248045i64.to_le_bytes());
    }

    /// Three mRoPE axes per token, which is why a 17-token prompt carries 408
    /// bytes of positions rather than 136: the width comes from the shape.
    #[test]
    fn positions_stage_three_axes_per_token() {
        let tokens = [1u32, 2, 3];
        let pages = [];
        let s = sampling();
        let c = ctx(&tokens, &pages, &s);
        let (_, bytes) = stage(
            &input("prefill_positions", 10, indexing::PACKED_TOKEN),
            &buffer("prefill_positions", "int64", 98_304, &[4096, 3]),
            &graph(4),
            &c,
        )
        .unwrap();
        assert_eq!(bytes.len(), 3 * 3 * 8);
    }

    /// The admission grammar buffers are declared `ActiveRow` (index 5): one row
    /// per active lane, so the first lane's row starts at offset 0 whatever the
    /// request's slot. The sampling mask on prefills and decodes is `RequestRow`
    /// (index 3), which *is* shifted by the request's slot. Measured from the
    /// store qwen3.5-0.8b contract (`ember contract --json`): init/restore bind
    /// `admission_grammar_mask`/`_enabled` at ActiveRow, while
    /// prefill/decode/snapshot/resume bind `sampling_grammar_mask` at RequestRow.
    #[test]
    fn grammar_masks_stage_at_the_declared_indexing_and_off_by_default() {
        let tokens = [1u32];
        let pages = [0i32];
        let s = sampling();
        let g = graph(1);
        let admission_mask = &input("admission_grammar_mask", 29, indexing::ACTIVE_ROW);
        let admission_flag = &input("admission_grammar_enabled", 30, indexing::ACTIVE_ROW);
        // Four active lanes x two int32 words (a 64-token vocabulary).
        let mask_buf = &buffer("admission_grammar_mask", "int32", 32, &[4, 2]);
        let flag_buf = &buffer("admission_grammar_enabled", "int32", 16, &[4]);

        // Unconstrained: all ones, disabled - the pre-grammar bytes.
        let mut c = ctx(&tokens, &pages, &s);
        c.slot = 2; // an ActiveRow is not shifted by the request slot
        let (at, bytes) = stage(admission_mask, mask_buf, &g, &c).unwrap();
        assert_eq!(
            at, 0,
            "an ActiveRow stages lane 0 at offset 0, whatever the slot"
        );
        assert_eq!(
            bytes,
            [-1i32, -1]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>()
        );
        let (at, bytes) = stage(admission_flag, flag_buf, &g, &c).unwrap();
        assert_eq!(at, 0);
        assert_eq!(bytes, 0i32.to_le_bytes().to_vec());

        // Constrained: the request's own words, flag on.
        let words = [0xF00D_0001u32, 0x0000_0042];
        c.grammar = Some((&words, true));
        let (at, bytes) = stage(admission_mask, mask_buf, &g, &c).unwrap();
        assert_eq!(
            (at, bytes),
            (
                0,
                words
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>()
            )
        );
        let (at, bytes) = stage(admission_flag, flag_buf, &g, &c).unwrap();
        assert_eq!((at, bytes), (0, 1i32.to_le_bytes().to_vec()));

        // The sampling mask is a RequestRow: slot 2 starts at row 2.
        let sampling_mask = &input("sampling_grammar_mask", 29, indexing::REQUEST_ROW);
        let (at, bytes) = stage(sampling_mask, mask_buf, &g, &c).unwrap();
        assert_eq!(at, 2 * 2 * 4, "slot * row * word width");
        assert_eq!(
            bytes,
            words
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>()
        );

        // A mask of the wrong width is refused, not truncated: the constraint
        // would silently allow or forbid tokens it was never told about.
        let wrong = [0u32; 3];
        c.grammar = Some((&wrong, true));
        assert!(stage(admission_mask, mask_buf, &g, &c).is_none());
    }

    /// The mask and the enable flag are one decision: if either grammar input
    /// cannot be staged, neither is written. An enabled flag whose mask stayed at
    /// the previous launch's value applies a stale constraint, and a fresh mask
    /// behind a stale flag is silently ignored. Both are reported skipped.
    #[test]
    fn a_broken_grammar_pair_is_skipped_together() {
        let plan = plan_with(vec![
            buffer("admission_grammar_mask", "int32", 32, &[4, 2]),
            buffer("admission_grammar_enabled", "int32", 16, &[4]),
        ]);
        let g = GraphContract {
            pending_token: None,
            name: "init1".to_string(),
            kind: 1,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: vec![
                input("admission_grammar_mask", 29, indexing::ACTIVE_ROW),
                input("admission_grammar_enabled", 30, indexing::ACTIVE_ROW),
            ],
        };
        let tokens = [1u32];
        let pages = [0i32];
        let s = sampling();
        let mut c = ctx(&tokens, &pages, &s);

        // A wrong-width mask fails the pair: the flag must not land alone.
        let wrong = [0u32; 3];
        c.grammar = Some((&wrong, true));
        let planned = plan_graph(&g, &plan, &c, 0);
        assert!(
            planned.writes.iter().all(|w| !w.buffer.contains("grammar")),
            "no grammar write when the pair is broken: {:?}",
            planned
                .writes
                .iter()
                .map(|w| w.buffer.as_str())
                .collect::<Vec<_>>()
        );
        let mut skipped = planned.skipped.clone();
        skipped.sort();
        assert_eq!(
            skipped,
            vec!["admission_grammar_enabled", "admission_grammar_mask"],
            "both halves of the pair are reported"
        );
        assert!(planned.grammar_skipped, "classified by source, not by name");
        assert!(!planned.grammar_mask && !planned.grammar_flag);

        // The declared width stages both halves, in contract order.
        let words = [0xA5A5_0001u32, 0x0000_0002];
        c.grammar = Some((&words, true));
        let planned = plan_graph(&g, &plan, &c, 0);
        let names: Vec<&str> = planned.writes.iter().map(|w| w.buffer.as_str()).collect();
        assert_eq!(
            names,
            vec!["admission_grammar_mask", "admission_grammar_enabled"]
        );
        assert!(planned.skipped.is_empty());
        assert!(!planned.grammar_skipped);
        assert!(planned.grammar_mask && planned.grammar_flag);

        // A full-width row that allows nothing cannot sample; it is refused like
        // a wrong width rather than staged as an enabled constraint.
        let zero = [0u32; 2];
        c.grammar = Some((&zero, true));
        assert!(
            stage(
                &input("admission_grammar_mask", 29, indexing::ACTIVE_ROW),
                &buffer("admission_grammar_mask", "int32", 32, &[4, 2]),
                &g,
                &c
            )
            .is_none(),
            "an all-zero enabled mask is not a constraint"
        );
        let planned = plan_graph(&g, &plan, &c, 0);
        assert!(planned.grammar_skipped, "the zero row fails the pair");
        assert!(
            planned.writes.iter().all(|w| !w.buffer.contains("grammar")),
            "neither half lands for an all-zero mask"
        );
    }

    /// The admission block carries *this request's* six floats: two lanes that
    /// resolved different sampling stage different bytes at the same shared
    /// offset, which is what makes per-lane sampling work through each lane's
    /// own init launch (`docs/48-batch-mixed-settings.md`).
    #[test]
    fn admission_parameters_carry_the_requests_own_sampling() {
        let tokens = [1u32];
        let pages = [0i32];
        let hot = Sampling {
            seed: 0,
            temperature: 0.9,
            top_p: 0.9,
            min_p: 0.02,
            repeat_penalty: 1.2,
            presence_penalty: 0.4,
            frequency_penalty: -0.4,
            top_k: 7,
        };
        let cold = Sampling {
            temperature: 0.1,
            ..hot
        };
        let g = graph(1);
        let admission = &input("admission_parameters", 23, indexing::SCALAR);
        let buf = &buffer("admission_parameters", "float32", 96, &[4, 6]);

        let (_, hot_bytes) = stage(admission, buf, &g, &ctx(&tokens, &pages, &hot)).unwrap();
        let (_, cold_bytes) = stage(admission, buf, &g, &ctx(&tokens, &pages, &cold)).unwrap();

        assert_eq!(hot_bytes.len(), 24, "six f32 values");
        assert_eq!(&hot_bytes[..4], &0.9f32.to_le_bytes());
        assert_eq!(&hot_bytes[4..8], &0.9f32.to_le_bytes());
        assert_eq!(&hot_bytes[8..12], &0.02f32.to_le_bytes());
        assert_eq!(&hot_bytes[12..16], &1.2f32.to_le_bytes());
        assert_eq!(&hot_bytes[16..20], &0.4f32.to_le_bytes());
        assert_eq!(&hot_bytes[20..], &(-0.4f32).to_le_bytes());
        assert_ne!(
            hot_bytes, cold_bytes,
            "a lane with a different temperature must stage different bytes"
        );
    }

    /// A client `temperature: 0` lane and a `0.5` lane each stage their own
    /// per-request row: the 0 lane applies the greedy triple after resolution,
    /// so its six floats and `admission_top_k` differ from the 0.5 lane's.
    #[test]
    fn a_zero_temperature_lane_and_a_half_lane_stage_different_bytes() {
        let defaults = crate::manifest::Sampling {
            temperature: 1.0,
            top_k: -1,
            top_p: 1.0,
            ranges: crate::manifest::SamplingRanges {
                temperature: Some(crate::manifest::SamplingRange {
                    min: 0.01,
                    max: 2.0,
                }),
                ..crate::manifest::SamplingRanges::default()
            },
            ..crate::manifest::Sampling::default()
        };
        let policy = crate::sampling::SamplingPolicy::package(defaults);
        let zero_request = crate::sampling::SamplingRequest {
            temperature: Some(0.0),
            ..crate::sampling::SamplingRequest::default()
        };
        let half_request = crate::sampling::SamplingRequest {
            temperature: Some(0.5),
            ..crate::sampling::SamplingRequest::default()
        };
        assert!(policy.zero_is_greedy(&zero_request));
        assert!(!policy.zero_is_greedy(&half_request));
        let mut zero_sampling = policy.resolve(&zero_request).unwrap().sampling;
        zero_sampling.make_greedy();
        let half_sampling = policy.resolve(&half_request).unwrap().sampling;

        let tokens = [1u32];
        let pages = [0i32];
        let g = graph(1);
        let admission = &input("admission_parameters", 23, indexing::SCALAR);
        let admission_buffer = &buffer("admission_parameters", "float32", 96, &[4, 6]);
        let top_k = &input("admission_top_k", 24, indexing::SCALAR);
        let top_k_buffer = &buffer("admission_top_k", "int32", 4, &[1]);

        let (_, zero_params) = stage(
            admission,
            admission_buffer,
            &g,
            &ctx(&tokens, &pages, &zero_sampling),
        )
        .unwrap();
        let (_, half_params) = stage(
            admission,
            admission_buffer,
            &g,
            &ctx(&tokens, &pages, &half_sampling),
        )
        .unwrap();
        assert_eq!(&zero_params[..4], &0.01f32.to_le_bytes());
        assert_eq!(&zero_params[4..8], &1.0f32.to_le_bytes());
        assert_eq!(&zero_params[8..12], &0.0f32.to_le_bytes());
        assert_ne!(
            zero_params, half_params,
            "the 0 lane and the 0.5 lane must stage different six-float rows"
        );

        let (_, zero_k) = stage(
            top_k,
            top_k_buffer,
            &g,
            &ctx(&tokens, &pages, &zero_sampling),
        )
        .unwrap();
        let (_, half_k) = stage(
            top_k,
            top_k_buffer,
            &g,
            &ctx(&tokens, &pages, &half_sampling),
        )
        .unwrap();
        assert_eq!(zero_k, 1i32.to_le_bytes());
        assert_eq!(half_k, (-1i32).to_le_bytes());
        assert_ne!(zero_k, half_k);
    }

    /// `SamplingSeed` (22) and `SamplingTopK` (24) are one value per active
    /// row in the official packer (`helios/src/model/packing.rs:670-671`,
    /// commit `18b16e17`). A batch must stage each lane's own seed and cutoff;
    /// one shared value gives every lane lane 0's stream.
    #[test]
    fn sampling_seed_and_top_k_are_staged_per_lane() {
        let tokens = [1u32];
        let pages = [0i32];
        let s = sampling();
        let base = ctx(&tokens, &pages, &s);
        let lanes = [
            Lane {
                slot: 0,
                generation: 1,
                consumed: 1,
                pending: 2,
                tokens: &tokens,
                pages: &pages,
                state_slot: 1,
                seed: 11,
                top_k: -1,
                sample: true,
                eos_count: 1,
            },
            Lane {
                slot: 1,
                generation: 1,
                consumed: 1,
                pending: 3,
                tokens: &tokens,
                pages: &pages,
                state_slot: 2,
                seed: 22,
                top_k: 5,
                sample: true,
                eos_count: 1,
            },
        ];
        let batched = StageCtx {
            lanes: &lanes,
            ..base
        };
        let g = graph(5);

        let seed_input = input("sampling_seed", 22, indexing::ACTIVE_ROW);
        let seed_buf = buffer("sampling_seed", "int64", 16, &[2]);
        let (_, seed_bytes) = stage(&seed_input, &seed_buf, &g, &batched).expect("seed stages");
        assert_eq!(seed_bytes, i64s(&[11, 22]));

        let top_k_input = input("sampling_top_k", 24, indexing::ACTIVE_ROW);
        let top_k_buf = buffer("sampling_top_k", "int32", 8, &[2]);
        let (_, top_k_bytes) = stage(&top_k_input, &top_k_buf, &g, &batched).expect("top_k stages");
        assert_eq!(top_k_bytes, i32s(&[-1, 5]));
    }

    /// The contract path writes the same signed `int32` admission field. The
    /// package sentinel is `-1`, not `i32::MAX`: the sampler keeps the whole
    /// vocabulary for `k <= 0` (`ignition/components/sampling.py:280`), and the
    /// package admission accepts `-1..=V` (`sampling.py:600`).
    #[test]
    fn admission_top_k_contract_write_stages_the_keep_all_sentinel() {
        let tokens = [1u32];
        let pages = [0i32];
        let mut s = sampling();
        s.top_k = -1;
        let c = ctx(&tokens, &pages, &s);
        let g = graph(1);
        let admission = &input("admission_top_k", 24, indexing::SCALAR);
        let buf = &buffer("admission_top_k", "int32", 4, &[1]);

        let (_, bytes) = stage(admission, buf, &g, &c).expect("admission_top_k stages");
        assert_eq!(bytes, (-1i32).to_le_bytes());
    }

    /// A submission row is one entry per live request, and — unlike a request row —
    /// it is not indexed by the slot.
    #[test]
    fn submission_rows_do_not_move_with_the_slot() {
        let tokens = [1u32];
        let pages = [];
        let s = sampling();
        let mut c = ctx(&tokens, &pages, &s);
        c.slot = 3;
        let b = buffer("row_slot_ids", "int32", 64, &[16]);
        let (at, bytes) = stage(
            &input("row_slot_ids", 2, indexing::SUBMISSION_ROW),
            &b,
            &graph(5),
            &c,
        )
        .unwrap();
        assert_eq!(at, 0, "a submission row starts at zero, not at the slot");
        assert_eq!(bytes.len(), 64, "sixteen request slots, four bytes each");
        assert_eq!(&bytes[..4], &3i32.to_le_bytes());
    }

    /// A request row *is* indexed by the slot: the page table belongs to the
    /// request's own pool row, and a table staged at offset 0 describes slot 0.
    #[test]
    fn request_rows_move_with_the_slot() {
        let tokens = [1u32];
        let pages = [0i32, 1];
        let s = sampling();
        let mut c = ctx(&tokens, &pages, &s);
        c.slot = 2;
        let b = buffer("page_tables", "int32", 262_144, &[16, 4096]);
        let (at, bytes) = stage(
            &input("page_tables", 14, indexing::REQUEST_ROW),
            &b,
            &graph(4),
            &c,
        )
        .unwrap();
        assert_eq!(at, 2 * 4096 * 4, "slot 2 of a 4096-wide table");
        assert_eq!(bytes.len(), 2 * 4, "two pages, four bytes each");
        assert_eq!(&bytes[..4], &0i32.to_le_bytes());
    }

    /// The slot-major pair is one row per slot: a 496,640-byte mask row is 31,040
    /// bytes, and the histogram is one vocabulary row of counts.
    #[test]
    fn slot_major_buffers_stage_one_row() {
        let tokens = [1u32, 1, 2];
        let pages = [];
        let s = sampling();
        let c = ctx(&tokens, &pages, &s);
        let (_, mask) = stage(
            &input("sampling_grammar_mask", 29, indexing::REQUEST_ROW),
            &buffer("sampling_grammar_mask", "int32", 496_640, &[16, 7760]),
            &graph(4),
            &c,
        )
        .unwrap();
        assert_eq!(mask.len(), 31_040);
        assert!(mask.iter().all(|b| *b == 0xff), "no mask is all ones");
        let (_, hist) = stage(
            &input("admission_histogram", 28, indexing::ACTIVE_ROW),
            &buffer("admission_histogram", "int32", 15_892_480, &[16, 248_320]),
            &graph(1),
            &c,
        )
        .unwrap();
        assert_eq!(hist.len(), 993_280);
        assert_eq!(&hist[4..8], &2i32.to_le_bytes(), "token 1 appears twice");
    }

    #[test]
    fn admission_histogram_counts_the_whole_prompt_in_little_endian_words() {
        let s = sampling();
        let mut c = ctx(&[], &[], &s);
        // Admission has no chunk tokens. Out-of-vocabulary input ids (e.g.
        // media sentinels) don't occupy a vocabulary bin.
        c.prompt = &[2, 0, 2, 3, u32::MAX];
        let mut binding = input("admission_histogram", 28, indexing::ACTIVE_ROW);
        let buf = buffer("admission_histogram", "int32", 12, &[1, 3]);
        for pad in [0i32, -7, i32::MAX] {
            binding.padding = i64::from(pad);
            let (at, bytes) = stage(&binding, &buf, &graph(1), &c).unwrap();
            let expected = [pad.wrapping_add(1), pad, pad.wrapping_add(2)];
            assert_eq!(at, 0);
            assert_eq!(bytes, expected.map(i32::to_le_bytes).as_flattened());
        }
    }

    /// The padding a binding declares is what unused entries hold, and it is the
    /// package's own number, not a convention.
    #[test]
    fn the_declared_padding_fills_unused_entries() {
        let tokens = [1u32];
        let pages = [];
        let s = sampling();
        let c = ctx(&tokens, &pages, &s);
        let mut i = input("row_slot_ids", 2, indexing::SUBMISSION_ROW);
        i.padding = -1;
        let (_, bytes) = stage(
            &i,
            &buffer("row_slot_ids", "int32", 64, &[16]),
            &graph(5),
            &c,
        )
        .unwrap();
        assert_eq!(bytes.len(), 64);
        assert_eq!(&bytes[4..8], &(-1i32).to_le_bytes());
    }

    /// `value_offset` shifts the request's own row, never the padding rows.
    ///
    /// The official packer writes `binding.padding` into unused submission
    /// rows and adds `value_offset` only to the request's own row. Ember used
    /// to add the offset to every row, so `state_operation`'s zero padding
    /// became 1 and `state_source_slots`' -1 padding became the live state row.
    #[test]
    fn a_submission_rows_value_offset_does_not_shift_its_padding() {
        let tokens = [1u32];
        let pages = [];
        let s = sampling();
        let mut c = ctx(&tokens, &pages, &s);
        c.slot = 1;
        c.state_slot = 2;

        let mut operation = input("state_operation", 1, indexing::SUBMISSION_ROW);
        operation.value_offset = 1;
        let (_, bytes) = stage(
            &operation,
            &buffer("state_operation", "int32", 128, &[32, 1]),
            &graph(1),
            &c,
        )
        .unwrap();
        let words: Vec<i32> = bytes
            .chunks_exact(4)
            .map(|w| i32::from_le_bytes(w.try_into().unwrap()))
            .collect();
        assert_eq!(words[0], 1, "the request's own operation");
        assert!(
            words[1..].iter().all(|&word| word == 0),
            "padding operations must stay 0: {words:?}"
        );

        let mut source = input("state_source_slots", 1, indexing::SUBMISSION_ROW);
        source.value_offset = -1;
        source.padding = -1;
        let (_, bytes) = stage(
            &source,
            &buffer("state_source_slots", "int64", 256, &[32, 1]),
            &graph(1),
            &c,
        )
        .unwrap();
        let words: Vec<i64> = bytes
            .chunks_exact(8)
            .map(|w| i64::from_le_bytes(w.try_into().unwrap()))
            .collect();
        assert_eq!(
            words[0], -1,
            "a CONSTANT source stages its value_offset, not the live row"
        );
        assert!(
            words[1..].iter().all(|&word| word == -1),
            "padding sources must stay -1: {words:?}"
        );
    }

    /// The served DSV41 `init` contract, field for field: the six-word command
    /// block the maintenance kernel reads (decoded from the package's signed
    /// contract; see the #403 census). `state_source_slots` is CONSTANT with
    /// `value_offset = -1` and `padding = -1`; `state_destination_slots`,
    /// `state_request_slots` and `state_expected_consumed` are per-lane sources
    /// with `-1` padding; `state_operation` is CONSTANT with
    /// `value_offset = 1`; `state_num_ops` is a LIVE_ROWS scalar.
    ///
    /// The official packer pads the submission array with `binding.padding`
    /// and writes `0 + value_offset` into each live row
    /// (`helios/src/model/packing.rs:435-436,458-463,770-783`), so the reset
    /// row carries `source = -1`, `destination = the live row`,
    /// `request_slot = the lane's slot`, `operation = 1`,
    /// `expected_consumed = 0` and `num_ops = 1` - the whole set the
    /// maintenance kernel validates (`ignition/components/maintenance.py:26-43`).
    /// No post-staging override writes these words.
    #[test]
    fn an_init_stages_the_contracts_six_word_command() {
        let tokens = [1u32];
        let pages = [];
        let s = sampling();
        let mut c = ctx(&tokens, &pages, &s);
        c.slot = 1;
        c.state_slot = 2;
        // A fresh init has consumed nothing; the contract's CONSUMED_TOKENS
        // source stages this value.
        c.consumed = 0;

        let mut source = input("state_source_slots", 1, indexing::SUBMISSION_ROW);
        source.value_offset = -1;
        source.padding = -1;
        let mut operation = input("state_operation", 1, indexing::SUBMISSION_ROW);
        operation.value_offset = 1;
        let mut destination = input("state_destination_slots", 16, indexing::SUBMISSION_ROW);
        destination.padding = -1;
        let mut request = input("state_request_slots", 2, indexing::SUBMISSION_ROW);
        request.padding = -1;
        let mut expected = input("state_expected_consumed", 19, indexing::SUBMISSION_ROW);
        expected.padding = -1;
        let num_ops = input("state_num_ops", 4, indexing::SCALAR);

        let plan = plan_with(vec![
            buffer("state_source_slots", "int64", 256, &[32, 1]),
            buffer("state_operation", "int32", 128, &[32, 1]),
            buffer("state_destination_slots", "int64", 256, &[32, 1]),
            buffer("state_request_slots", "int64", 256, &[32, 1]),
            buffer("state_expected_consumed", "int64", 256, &[32, 1]),
            buffer("state_num_ops", "int32", 4, &[1]),
        ]);
        let mut contract = graph(1);
        contract.inputs = vec![source, operation, destination, request, expected, num_ops];
        let planned = plan_graph(&contract, &plan, &c, 0);

        let sources = staged_i64s(&planned, "state_source_slots");
        assert_eq!(sources[0], -1, "the reset source is the contract constant");
        assert!(
            sources[1..].iter().all(|&word| word == -1),
            "the unused submission rows keep the declared -1 padding: {sources:?}"
        );
        let operations = staged_i32s(&planned, "state_operation");
        assert_eq!(operations[0], 1, "the reset operation");
        assert!(
            operations[1..].iter().all(|&word| word == 0),
            "unused operation rows keep the declared 0 padding: {operations:?}"
        );
        let destinations = staged_i64s(&planned, "state_destination_slots");
        assert_eq!(destinations[0], 2, "the destination is the live row");
        assert!(
            destinations[1..].iter().all(|&word| word == -1),
            "unused destination rows keep the declared -1 padding: {destinations:?}"
        );
        let requests = staged_i64s(&planned, "state_request_slots");
        assert_eq!(requests[0], 1, "the lane's request slot");
        assert!(
            requests[1..].iter().all(|&word| word == -1),
            "unused request rows keep the declared -1 padding: {requests:?}"
        );
        let consumed = staged_i64s(&planned, "state_expected_consumed");
        assert_eq!(consumed[0], 0, "init expects nothing consumed");
        assert!(
            consumed[1..].iter().all(|&word| word == -1),
            "unused expected rows keep the declared -1 padding: {consumed:?}"
        );
        assert_eq!(
            staged_i32s(&planned, "state_num_ops"),
            vec![1],
            "one lane in the submission"
        );
    }

    /// A recipe that names the live row as the init source (the qwen38 recipe
    /// does) still stages the row: the fix is to stop overriding the contract,
    /// not to force one convention for every package.
    #[test]
    fn a_recipe_declared_live_row_source_still_stages_the_row() {
        let tokens = [1u32];
        let pages = [];
        let s = sampling();
        let mut c = ctx(&tokens, &pages, &s);
        c.slot = 1;
        c.state_slot = 2;
        let mut source = input("state_source_slots", 16, indexing::SUBMISSION_ROW);
        source.padding = -1;
        let plan = plan_with(vec![buffer("state_source_slots", "int64", 256, &[32, 1])]);
        let mut contract = graph(1);
        contract.inputs = vec![source];
        let planned = plan_graph(&contract, &plan, &c, 0);
        let words = staged_i64s(&planned, "state_source_slots");
        assert_eq!(words[0], 2, "LIVE_STATE_ROW stages the request's row");
        assert!(words[1..].iter().all(|&word| word == -1), "{words:?}");
    }

    /// A restore and a snapshot read the same buffer names through different
    /// sources: the destination is a snapshot slot, the source a live one.
    #[test]
    fn state_commands_name_their_own_slots() {
        let tokens = [1u32];
        let pages = [];
        let s = sampling();
        let c = ctx(&tokens, &pages, &s);
        let b = buffer("state_source_slots", "int64", 128, &[1, 16]);
        let (_, src) = stage(
            &input("state_source_slots", 16, indexing::SUBMISSION_ROW),
            &b,
            &graph(3),
            &c,
        )
        .unwrap();
        assert_eq!(&src[..8], &1i64.to_le_bytes());
        let b = buffer("state_destination_slots", "int64", 128, &[1, 16]);
        let (_, dst) = stage(
            &input("state_destination_slots", 18, indexing::SUBMISSION_ROW),
            &b,
            &graph(3),
            &c,
        )
        .unwrap();
        assert_eq!(&dst[..8], &2i64.to_le_bytes());
    }

    /// A source with no value this build can derive is reported, not guessed - but the
    /// speculative copy sources *are* derivable: a request with no drafts says "no
    /// proposals" the way the publisher's own first speculative step does (-1 ids,
    /// count 0, expected consumed -1, generation 0, an all-ones mask).
    #[test]
    fn undeclared_values_are_skipped_not_invented() {
        let tokens = [1u32];
        let pages = [];
        let s = sampling();
        let c = ctx(&tokens, &pages, &s);
        let g = graph(4);
        assert!(stage(
            &input("vision_pixel_values", 37, indexing::SCALAR),
            &buffer("vision_pixel_values", "float32", 1 << 20, &[262_144]),
            &g,
            &c
        )
        .is_none());
        let (_, copy) = stage(
            &input("copy_token_ids", 31, indexing::PACKED_TOKEN),
            &buffer("copy_token_ids", "int64", 64, &[8]),
            &g,
            &c,
        )
        .expect("the copy sources say \"no proposals\" rather than nothing");
        // One row per packed token, and every id -1: the graph is told there is
        // nothing to verify rather than being left to read the previous launch.
        assert_eq!(copy.len(), 8, "one int64 proposal id");
        assert!(copy.iter().all(|&b| b == 0xff), "no proposals: {copy:?}");
        assert!(stage(
            &input("mystery", 0, indexing::SCALAR),
            &buffer("mystery", "int64", 64, &[8]),
            &g,
            &c
        )
        .is_none());
    }

    /// Upstream's advisory lookahead pair (sources 41/42, hyperflare-inference
    /// #566) on a prefill graph is staged, not skipped: every lane length is 0
    /// (the contract's "no following chunk") and the token window is zeros,
    /// clamped to its buffer when Ember's chunk is wider than the export's
    /// `prefill_chunk_size`. Neither input changes another input's staging.
    #[test]
    fn the_advisory_lookahead_pair_is_staged_as_no_following_chunk() {
        for chunk in [3usize, 12] {
            let tokens = vec![7u32; chunk];
            let pages = [];
            let s = sampling();
            let c = ctx(&tokens, &pages, &s);
            let plan = plan_with(vec![
                buffer("lookahead_token_ids", "int64", 64, &[8]),
                buffer("lookahead_query_lengths", "int32", 64, &[16]),
                buffer("token_ids", "int64", 128, &[16]),
            ]);
            let mut contract = graph(4);
            contract.inputs = vec![
                input("lookahead_token_ids", 41, indexing::PACKED_TOKEN),
                input("lookahead_query_lengths", 42, indexing::SUBMISSION_ROW),
                input("token_ids", 7, indexing::PACKED_TOKEN),
            ];
            let planned = plan_graph(&contract, &plan, &c, 0);
            assert!(planned.skipped.is_empty(), "{:?}", planned.skipped);
            assert_eq!(
                staged_i64s(&planned, "lookahead_token_ids"),
                vec![0; chunk.min(8)],
                "{chunk}-token chunk"
            );
            assert_eq!(
                staged_i32s(&planned, "lookahead_query_lengths"),
                vec![0; 16]
            );
            assert_eq!(staged_i64s(&planned, "token_ids"), vec![7; chunk]);
            assert_eq!(contract.inputs[0].source_name(), "PromptLookaheadToken");
            assert_eq!(contract.inputs[1].source_name(), "PromptLookaheadLength");
        }
    }

    #[test]
    fn the_eos_list_is_padded_to_its_row() {
        let tokens = [1u32];
        let pages = [];
        let s = sampling();
        let c = ctx(&tokens, &pages, &s);
        let (_, bytes) = stage(
            &input("admission_eos_token_ids", 26, indexing::ACTIVE_ROW),
            &buffer("admission_eos_token_ids", "int64", 1024, &[16, 8]),
            &graph(1),
            &c,
        )
        .unwrap();
        assert_eq!(bytes.len(), 64);
        assert_eq!(&bytes[..8], &248046i64.to_le_bytes());
        assert_eq!(&bytes[8..16], &(-1i64).to_le_bytes());
    }

    /// The lengths are not guesses: every one of them was measured from the
    /// publisher's own staging of a 17-token prompt on a flarepack package, where
    /// each launch's block arrives as `cuMemcpyBatchAsync_v2` calls whose
    /// destinations resolve to these named buffers.
    #[test]
    fn staging_lengths_match_the_publisher_own_staging() {
        let text = include_str!("../../../../../fixtures/flarepack-qwen35-staging.json");
        let graphs: serde_json::Value = serde_json::from_str(text).expect("fixture json");
        let tokens: Vec<u32> = vec![
            248045, 846, 198, 760, 6511, 314, 9338, 369, 248046, 198, 248045, 74455, 198, 248068,
            271, 248069, 271,
        ];
        let pages = [0i32, 1];
        let s = sampling();
        let mut checked = 0;
        for (name, rows) in graphs.as_object().expect("object") {
            let kind = match name.as_str() {
                "init1" => 1,
                "prefill128" => 4,
                "decode1" => 5,
                _ => 3,
            };
            let g = graph(kind);
            // A decode launch carries one token; the prefills carry the prompt.
            let chunk: &[u32] = if kind == 5 { &tokens[..1] } else { &tokens };
            let mut c = ctx(chunk, &pages, &s);
            c.prompt = &tokens;
            for row in rows.as_array().expect("array") {
                let input = ContractInput {
                    name: row["buffer"].as_str().unwrap().to_string(),
                    source: row["source"].as_u64().unwrap(),
                    indexing: row["indexing"].as_u64().unwrap(),
                    value_offset: 0,
                    padding: 0,
                    tensor: None,
                };
                let b = buffer(
                    &input.name.clone(),
                    row["dtype"].as_str().unwrap(),
                    row["capacity"].as_u64().unwrap(),
                    &row["shape"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_u64().unwrap())
                        .collect::<Vec<_>>(),
                );
                let want = row["len"].as_u64().unwrap() as usize;
                let (_, got) = stage(&input, &b, &g, &c)
                    .unwrap_or_else(|| panic!("{name}/{}: no rule", input.name));
                assert_eq!(got.len(), want, "{name}/{}", input.name);
                checked += 1;
            }
        }
        assert_eq!(checked, 61, "61 buffers across four graphs");
    }

    /// Staging writes never name a buffer the contract does not declare.
    ///
    /// This is the invariant that keeps a *model output* out of the staging set: a
    /// buffer no graph binds (the legacy `request_pending_token` is one) is written
    /// by the runtime, and staging it by name would overwrite the model's own
    /// publication with whatever the request happened to hold.
    #[test]
    fn only_declared_inputs_are_staged() {
        let plan = LoadPlan {
            reservations: Vec::new(),
            allocations: vec![crate::plan::Allocation {
                name: "device-5".to_string(),
                va: 0x1000_0000,
                size: 1 << 20,
                declared: 1 << 20,
                storage: String::new(),
                extents: 0,
                stored: 0,
                arena: 0,
                memory: crate::manifest::Memory::Device,
            }],
            model_bytes: 0,
            stored_bytes: 0,
            modules: 0,
            kernels: 0,
            graphs: 0,
            concurrency: 16,
            state_pool_bytes: 0,
            scheduler_buffers: 0,
            buffers: vec![
                buffer("token_ids", "int64", 4096, &[512]),
                buffer("live_rows", "int32", 4, &[1]),
                buffer("submission_sequence", "int64", 8, &[1]),
            ],
            violations: Vec::new(),
            notes: Vec::new(),
        };
        let g = GraphContract {
            pending_token: None,
            name: "prefill".to_string(),
            kind: 4,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: vec![
                input("token_ids", 7, indexing::PACKED_TOKEN),
                input("live_rows", 4, indexing::SCALAR),
            ],
        };
        let tokens = [11u32, 12, 13];
        let pages = [];
        let s = Sampling::default();
        let c = ctx(&tokens, &pages, &s);
        let planned = plan_graph(&g, &plan, &c, 0);
        let names: Vec<&str> = planned.writes.iter().map(|w| w.buffer.as_str()).collect();
        assert_eq!(
            names,
            vec!["token_ids", "live_rows", "submission_sequence"],
            "the contract's inputs in order, then the runtime's counter"
        );
        assert!(
            !names.contains(&"request_pending_token"),
            "a buffer no graph binds is an output, not an input"
        );
    }

    /// The packager's row bug, pinned from this side. `request_state_rows` is eight
    /// int64 per lane: column 0 is the lane's own state row and 1..7 are its
    /// speculative rows. A binding that fills it as one int64 per lane gives lane 1
    /// lane 0's column 1 - the null row - and the symptom is a resumed lane that
    /// answers from another lane's continuation (their token-0 restore). Eight int64
    /// per row is the only shape that passes.
    #[test]
    fn request_state_rows_is_a_block_of_eight_per_lane() {
        let plan = LoadPlan {
            reservations: Vec::new(),
            allocations: vec![crate::plan::Allocation {
                name: "device-5".to_string(),
                va: 0x1000_0000,
                size: 1 << 20,
                declared: 1 << 20,
                storage: String::new(),
                extents: 0,
                stored: 0,
                arena: 0,
                memory: crate::manifest::Memory::Device,
            }],
            model_bytes: 0,
            stored_bytes: 0,
            modules: 0,
            kernels: 0,
            graphs: 0,
            concurrency: 8,
            state_pool_bytes: 0,
            scheduler_buffers: 0,
            buffers: vec![buffer("request_state_rows", "int64", 512, &[8, 8])],
            violations: Vec::new(),
            notes: Vec::new(),
        };
        let g = GraphContract {
            pending_token: None,
            name: "prefill".to_string(),
            kind: 4,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: vec![input("request_state_rows", 15, indexing::REQUEST_ROW)],
        };
        let tokens = [11u32, 12, 13];
        let pages = [];
        let s = Sampling::default();
        let c = ctx(&tokens, &pages, &s);
        let planned = plan_graph(&g, &plan, &c, 0);
        let w = planned
            .writes
            .iter()
            .find(|w| w.buffer == "request_state_rows")
            .expect("the declared input is staged");
        assert_eq!(w.len, 64, "eight int64 for one lane's row, not one");
        let row: Vec<i64> = w
            .data
            .as_ref()
            .expect("a staging write carries its bytes")
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| i64::from_le_bytes(*c))
            .collect();
        assert_eq!(
            row,
            vec![1, 0, 0, 0, 0, 0, 0, 0],
            "column 0 is the lane's row"
        );
    }

    /// Two lanes in one prefill launch: each row carries its own slot, generation,
    /// consumption and query length, the packed token run is both lanes' tokens back
    /// to back, and `live_rows` says how many lanes the maintenance kernel must walk.
    /// This is the staging half of batching - the ladder and admission half is not
    /// claimed by this test.
    #[test]
    fn a_batched_decode_stages_each_lanes_token_pages_and_flags() {
        // The store qwen3.5-4b decode1 contract, input for input: eleven bindings, of
        // which five carry something per lane. A batch that stages lane 0's value into
        // every row decodes lane 0 four times and prints its token on all four answers.
        let plan = LoadPlan {
            reservations: Vec::new(),
            allocations: vec![crate::plan::Allocation {
                name: "device-5".to_string(),
                va: 0x1000_0000,
                size: 1 << 22,
                declared: 1 << 22,
                storage: String::new(),
                extents: 0,
                stored: 0,
                arena: 0,
                memory: crate::manifest::Memory::Device,
            }],
            model_bytes: 0,
            stored_bytes: 0,
            modules: 0,
            kernels: 0,
            graphs: 0,
            concurrency: 4,
            state_pool_bytes: 0,
            scheduler_buffers: 0,
            buffers: vec![
                buffer("request_state_rows", "int64", 4 * 8 * 8, &[4, 8]),
                buffer("state_row", "int64", 4 * 8, &[4]),
                buffer("row_slot_ids", "int32", 4 * 4, &[4]),
                buffer("row_generations", "int64", 4 * 8, &[4]),
                buffer("live_rows", "int32", 4, &[1]),
                buffer("query_lengths", "int64", 4 * 8, &[4]),
                buffer("page_tables", "int32", 4 * 16 * 4, &[4, 16]),
                buffer("sample_enabled", "int32", 4 * 4, &[4]),
                buffer("consumed_tokens", "int64", 4 * 8, &[4]),
                buffer("pending_token_ids", "int64", 4 * 8, &[4]),
            ],
            violations: Vec::new(),
            notes: Vec::new(),
        };
        let g = GraphContract {
            pending_token: None,
            name: "decode1".to_string(),
            kind: 5,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: vec![
                input("request_state_rows", 15, indexing::REQUEST_ROW),
                input("state_row", 16, indexing::SUBMISSION_ROW),
                input("row_slot_ids", 2, indexing::SUBMISSION_ROW),
                input("row_generations", 3, indexing::SUBMISSION_ROW),
                input("live_rows", 4, indexing::SCALAR),
                input("query_lengths", 5, indexing::SUBMISSION_ROW),
                input("page_tables", 14, indexing::REQUEST_ROW),
                input("sample_enabled", 6, indexing::SUBMISSION_ROW),
                input("consumed_tokens", 19, indexing::SUBMISSION_ROW),
                input("pending_token_ids", 9, indexing::PACKED_TOKEN),
            ],
        };
        let a = [700u32];
        let b = [901u32];
        let pa = [0i32, 1, 2];
        let pb = [4i32, 5];
        let lanes = [
            Lane {
                slot: 0,
                generation: 3,
                consumed: 40,
                pending: 700,
                tokens: &a,
                pages: &pa,
                state_slot: 1,
                seed: 0,
                top_k: 20,
                sample: true,
                eos_count: 1,
            },
            Lane {
                slot: 1,
                generation: 7,
                consumed: 12,
                pending: 901,
                tokens: &b,
                pages: &pb,
                state_slot: 5,
                seed: 0,
                top_k: 20,
                sample: true,
                eos_count: 1,
            },
        ];
        let empty: [u32; 0] = [];
        let pages: [i32; 0] = [];
        let s = Sampling::default();
        let mut c = ctx(&empty, &pages, &s);
        c.lanes = &lanes;
        c.sample = true;
        let planned = plan_graph(&g, &plan, &c, 0);
        let i64s_of = |name: &str| -> Vec<i64> { staged_i64s(&planned, name) };
        let i32s_of = |name: &str| -> Vec<i32> { staged_i32s(&planned, name) };
        assert_eq!(
            i64s_of("pending_token_ids"),
            vec![700, 901],
            "one token per lane"
        );
        assert_eq!(
            i64s_of("consumed_tokens"),
            vec![40, 12],
            "each lane's own position"
        );
        assert_eq!(
            i64s_of("state_row"),
            vec![1, 5],
            "each lane's own state row"
        );
        assert_eq!(i32s_of("row_slot_ids"), vec![0, 1], "each lane's own slot");
        assert_eq!(
            i64s_of("row_generations"),
            vec![3, 7],
            "each lane's own epoch"
        );
        assert_eq!(i32s_of("live_rows"), vec![2], "the batch is two rows");
        assert_eq!(i64s_of("query_lengths"), vec![1, 1], "one token each");
        assert_eq!(i32s_of("sample_enabled"), vec![1, 1], "both lanes sample");
        assert_eq!(
            i64s_of("request_state_rows")[..16],
            [1, 0, 0, 0, 0, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0],
            "lane 0 owns state row 1, lane 1 owns row 5"
        );
        // Page tables are int32 rows of 16 here; lane 0 owns row 0 and lane 1 row 1.
        let tables = i32s_of("page_tables");
        assert_eq!(&tables[..3], &[0, 1, 2], "lane 0's pages in its own row");
        assert_eq!(&tables[16..18], &[4, 5], "lane 1's pages in row 1");
    }

    /// A sub-wave whose live slots have holes must stage each RequestRow block
    /// at its own physical slot. The official packer's destination is
    /// `slot * width` (`helios/src/model/packing.rs:446`); staging lane 1 of a
    /// two-lane sub-wave at position 1 writes slot 3's pages into slot 1's row.
    /// Slot 1 then decodes slot 3's KV while its own completion row, generation
    /// and sequence still agree — the whole-answer cross-assignment the C32
    /// GSM8K wave showed. On the pre-fix tree this test stages rows 0 and 1 and
    /// leaves rows 1/3 holding the wrong lanes.
    #[test]
    fn a_request_row_is_staged_at_the_lane_s_physical_slot() {
        let plan = LoadPlan {
            reservations: Vec::new(),
            allocations: vec![crate::plan::Allocation {
                name: "device-5".to_string(),
                va: 0x1000_0000,
                size: 1 << 20,
                declared: 1 << 20,
                storage: String::new(),
                extents: 0,
                stored: 0,
                arena: 0,
                memory: crate::manifest::Memory::Device,
            }],
            model_bytes: 0,
            stored_bytes: 0,
            modules: 0,
            kernels: 0,
            graphs: 0,
            concurrency: 4,
            state_pool_bytes: 0,
            scheduler_buffers: 0,
            buffers: vec![
                buffer("request_state_rows", "int64", 4 * 8 * 8, &[4, 8]),
                buffer("page_tables", "int32", 4 * 16 * 4, &[4, 16]),
                buffer("row_slot_ids", "int32", 4 * 4, &[4]),
                buffer("row_generations", "int64", 4 * 8, &[4]),
                buffer("live_rows", "int32", 4, &[1]),
            ],
            violations: Vec::new(),
            notes: Vec::new(),
        };
        let g = GraphContract {
            pending_token: None,
            name: "decode4".to_string(),
            kind: 5,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: vec![
                input("request_state_rows", 15, indexing::REQUEST_ROW),
                input("page_tables", 14, indexing::REQUEST_ROW),
                input("row_slot_ids", 2, indexing::SUBMISSION_ROW),
                input("row_generations", 3, indexing::SUBMISSION_ROW),
                input("live_rows", 4, indexing::SCALAR),
            ],
        };
        let a = [1u32];
        let b = [2u32];
        let pa = [4i32, 5];
        let pb = [8i32, 9];
        let lanes = [
            Lane {
                slot: 1,
                generation: 11,
                consumed: 2,
                pending: 1,
                tokens: &a,
                pages: &pa,
                state_slot: 5,
                seed: 0,
                top_k: 20,
                sample: true,
                eos_count: 1,
            },
            Lane {
                slot: 3,
                generation: 13,
                consumed: 2,
                pending: 2,
                tokens: &b,
                pages: &pb,
                state_slot: 9,
                seed: 0,
                top_k: 20,
                sample: true,
                eos_count: 1,
            },
        ];
        let empty: [u32; 0] = [];
        let empty_pages: [i32; 0] = [];
        let s = Sampling::default();
        let mut c = ctx(&empty, &empty_pages, &s);
        c.lanes = &lanes;
        c.sample = true;
        let planned = plan_graph(&g, &plan, &c, 0);
        assert!(
            planned.skipped.is_empty(),
            "the physical-slot staging stages every input: {:?}",
            planned.skipped
        );

        let tables: Vec<i32> = staged_bytes_of(&planned, "page_tables", 4 * 16 * 4)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| i32::from_le_bytes(*bytes))
            .collect();
        assert_eq!(
            &tables[..16],
            &[0; 16],
            "slot 0 is not live and must keep its own row"
        );
        assert_eq!(&tables[16..18], &[4, 5], "slot 1's pages at row 1");
        assert_eq!(&tables[32..48], &[0; 16], "slot 2 is a hole");
        assert_eq!(&tables[48..50], &[8, 9], "slot 3's pages at row 3");

        let states: Vec<i64> = staged_bytes_of(&planned, "request_state_rows", 4 * 8 * 8)
            .as_chunks::<8>()
            .0
            .iter()
            .map(|bytes| i64::from_le_bytes(*bytes))
            .collect();
        assert_eq!(&states[..8], &[0; 8], "slot 0's state block is untouched");
        assert_eq!(states[8], 5, "slot 1 owns state row 5");
        assert_eq!(&states[16..24], &[0; 8], "slot 2's state block is a hole");
        assert_eq!(states[24], 9, "slot 3 owns state row 9");

        // The submission rows stay compact: `row_slot_ids` is how the runtime
        // maps position 0..N-1 to the physical slots above.
        assert_eq!(staged_i32s(&planned, "row_slot_ids"), vec![1, 3]);
        assert_eq!(staged_i64s(&planned, "row_generations"), vec![11, 13]);
        assert_eq!(staged_i32s(&planned, "live_rows"), vec![2]);

        let offsets: Vec<u64> = planned
            .writes
            .iter()
            .filter(|write| write.buffer == "page_tables")
            .map(|write| write.offset)
            .collect();
        assert_eq!(
            offsets,
            vec![16 * 4, 3 * 16 * 4],
            "one write per lane at slot * row"
        );
    }

    #[test]
    fn a_batched_speculative_launch_stages_every_input_per_lane() {
        // The measured gb202 operation's fifteen inputs, with three lanes of
        // different reserved lengths. The single-request `row_values` fallback
        // wrote only row 0 for grammar/copy sources; a wave that does that
        // hands lanes 1..N another request's drafts or a stale grammar mask.
        let plan = LoadPlan {
            reservations: Vec::new(),
            allocations: vec![crate::plan::Allocation {
                name: "device-5".to_string(),
                va: 0x1000_0000,
                size: 1 << 22,
                declared: 1 << 22,
                storage: String::new(),
                extents: 0,
                stored: 0,
                arena: 0,
                memory: crate::manifest::Memory::Device,
            }],
            model_bytes: 0,
            stored_bytes: 0,
            modules: 0,
            kernels: 0,
            graphs: 0,
            concurrency: 4,
            state_pool_bytes: 0,
            scheduler_buffers: 0,
            buffers: vec![
                buffer("request_state_rows", "int64", 4 * 8 * 8, &[4, 8]),
                buffer("row_slot_ids", "int32", 4 * 4, &[4]),
                buffer("row_generations", "int64", 4 * 8, &[4]),
                buffer("live_rows", "int32", 4, &[1]),
                buffer("query_lengths", "int64", 4 * 8, &[4]),
                buffer("page_tables", "int32", 4 * 16 * 4, &[4, 16]),
                buffer("draft_page_tables", "int32", 4 * 16 * 4, &[4, 16]),
                buffer("sample_enabled", "int32", 4 * 4, &[4]),
                buffer("sampling_grammar_mask", "int64", 4 * 8 * 8, &[4, 8]),
                buffer("copy_token_ids", "int64", 4 * 8 * 8, &[4, 8]),
                buffer("copy_token_count", "int64", 4 * 8, &[4]),
                buffer("copy_expected_consumed", "int64", 4 * 8 * 8, &[4, 8]),
                buffer("copy_generation", "int64", 4 * 8, &[4]),
                buffer("copy_grammar_mask", "int64", 4 * 8 * 8, &[4, 8]),
                buffer("copy_grammar_mask_count", "int64", 4 * 8, &[4]),
            ],
            violations: Vec::new(),
            notes: Vec::new(),
        };
        let g = GraphContract {
            pending_token: None,
            name: "speculative4x4".to_string(),
            kind: 8,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: vec![
                input("request_state_rows", 15, indexing::REQUEST_ROW),
                input("row_slot_ids", 2, indexing::SUBMISSION_ROW),
                input("row_generations", 3, indexing::SUBMISSION_ROW),
                input("live_rows", 4, indexing::SCALAR),
                input("query_lengths", 5, indexing::SUBMISSION_ROW),
                input("page_tables", 14, indexing::REQUEST_ROW),
                input("sample_enabled", 6, indexing::SUBMISSION_ROW),
                input("sampling_grammar_mask", 29, indexing::REQUEST_ROW),
                input("draft_page_tables", 14, indexing::REQUEST_ROW),
                input("copy_token_ids", 31, indexing::REQUEST_ROW),
                input("copy_token_count", 32, indexing::REQUEST_ROW),
                input("copy_expected_consumed", 33, indexing::REQUEST_ROW),
                input("copy_generation", 34, indexing::REQUEST_ROW),
                input("copy_grammar_mask", 35, indexing::REQUEST_ROW),
                input("copy_grammar_mask_count", 36, indexing::REQUEST_ROW),
            ],
        };
        let cache = crate::contract::CacheContract {
            page_tokens: 128,
            page_tables: vec![
                crate::contract::PageTableView {
                    buffer: "page_tables".to_string(),
                    page_offset: 0,
                },
                crate::contract::PageTableView {
                    buffer: "draft_page_tables".to_string(),
                    page_offset: 1,
                },
            ],
            regions: 2,
        };
        let len_a = [0u32; 3];
        let len_b = [0u32; 1];
        let len_c = [0u32; 2];
        let pa = [0i32, 1, 2];
        let pb = [4i32];
        let pc = [8i32, 9];
        let lanes = [
            Lane {
                slot: 0,
                generation: 3,
                consumed: 40,
                pending: 700,
                tokens: &len_a,
                pages: &pa,
                state_slot: 1,
                seed: 0,
                top_k: 20,
                sample: true,
                eos_count: 1,
            },
            Lane {
                slot: 1,
                generation: 7,
                consumed: 12,
                pending: 901,
                tokens: &len_b,
                pages: &pb,
                state_slot: 5,
                seed: 0,
                top_k: 20,
                sample: true,
                eos_count: 1,
            },
            Lane {
                slot: 2,
                generation: 8,
                consumed: 20,
                pending: 555,
                tokens: &len_c,
                pages: &pc,
                state_slot: 9,
                seed: 0,
                top_k: 20,
                sample: true,
                eos_count: 1,
            },
        ];
        let empty: [u32; 0] = [];
        let empty_pages: [i32; 0] = [];
        let s = sampling();
        let mut c = ctx(&empty, &empty_pages, &s);
        c.lanes = &lanes;
        c.cache = Some(&cache);
        c.sample = true;
        let planned = plan_graph(&g, &plan, &c, 0);
        assert!(
            planned.skipped.is_empty(),
            "every speculative input is staged: {:?}",
            planned.skipped
        );
        let i64s_of = |name: &str| -> Vec<i64> { staged_i64s(&planned, name) };
        let i32s_of = |name: &str| -> Vec<i32> { staged_i32s(&planned, name) };
        assert_eq!(i64s_of("query_lengths"), vec![3, 1, 2]);
        assert_eq!(i32s_of("row_slot_ids"), vec![0, 1, 2]);
        assert_eq!(i64s_of("row_generations"), vec![3, 7, 8]);
        assert_eq!(i32s_of("live_rows"), vec![3]);
        assert_eq!(i32s_of("sample_enabled"), vec![1, 1, 1]);
        // The single-request fallback wrote only row 0; a three-lane wave must
        // stage three rows of every RequestRow source.
        assert_eq!(
            i64s_of("copy_token_ids").len(),
            8 * 3,
            "copy ids stage one row per lane"
        );
        assert_eq!(i64s_of("copy_expected_consumed").len(), 8 * 3);
        assert_eq!(i64s_of("copy_grammar_mask").len(), 8 * 3);
        assert_eq!(i64s_of("sampling_grammar_mask").len(), 8 * 3);
        assert_eq!(i64s_of("copy_token_count").len(), 3);
        assert_eq!(i64s_of("copy_generation").len(), 3);
        assert_eq!(i64s_of("copy_grammar_mask_count").len(), 3);
        assert_eq!(
            i64s_of("request_state_rows")[..24],
            [1, 0, 0, 0, 0, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0, 9, 0, 0, 0, 0, 0, 0, 0,]
        );
        let tables = i32s_of("page_tables");
        assert_eq!(&tables[..3], &[0, 1, 2]);
        assert_eq!(&tables[16..17], &[4], "lane 1 owns page-table row 1");
        assert_eq!(&tables[32..34], &[8, 9], "lane 2 owns page-table row 2");
        let drafts = i32s_of("draft_page_tables");
        // The view's page_offset is a source skip: pages[1..] land at column 0.
        assert_eq!(&drafts[..2], &[1, 2], "draft view skips source page 0");
        assert_eq!(drafts[16], 0, "lane 1 has no page after the offset");
        assert_eq!(drafts[32], 9, "lane 2's remaining page starts its row");
        assert!(
            i64s_of("copy_token_ids").iter().all(|v| *v == -1),
            "every lane stages no copy proposals"
        );
        assert!(i64s_of("copy_expected_consumed").iter().all(|v| *v == -1));
        assert!(i64s_of("copy_grammar_mask").iter().all(|v| *v == -1));
        assert!(i64s_of("sampling_grammar_mask").iter().all(|v| *v == -1));
        assert!(i64s_of("copy_token_count").iter().all(|v| *v == 0));
        assert!(i64s_of("copy_generation").iter().all(|v| *v == 0));
        assert!(i64s_of("copy_grammar_mask_count").iter().all(|v| *v == 0));
    }

