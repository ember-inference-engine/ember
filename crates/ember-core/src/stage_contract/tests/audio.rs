//! The audio staging tests.
    use super::*;
    fn audio_plan() -> LoadPlan {
        plan_with(vec![
            buffer("audio_input_features", "float32", 32, &[8]),
            buffer("audio_input_features_mask", "int32", 8, &[2]),
            buffer("audio_num_frames", "int32", 4, &[1]),
            buffer("audio_num_tokens", "int32", 4, &[1]),
            buffer("audio_feature_slot", "int32", 4, &[1]),
            buffer("audio_feature_offset", "int32", 4, &[1]),
            buffer("audio_generation", "int64", 8, &[1]),
            buffer("audio_token_indices", "int32", 16, &[4]),
        ])
    }

    fn audio_graph() -> GraphContract {
        GraphContract {
            pending_token: None,
            name: "audio64".to_string(),
            kind: 13,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: [
                "audio_input_features",
                "audio_input_features_mask",
                "audio_num_frames",
                "audio_token_indices",
                "audio_feature_slot",
                "audio_feature_offset",
                "audio_num_tokens",
                "audio_generation",
            ]
            .into_iter()
            .map(|name| input(name, 40, indexing::SCALAR))
            .collect(),
        }
    }

    fn staged_i32(planned: &Planned, name: &str) -> Vec<i32> {
        planned
            .writes
            .iter()
            .find(|w| w.buffer == name)
            .unwrap_or_else(|| panic!("{name} staged"))
            .data
            .as_deref()
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_le_bytes(*b))
            .collect()
    }

    /// Audio staging is request-owned: slot, generation, token indices and the
    /// full mel arena all come from this request, and the indexed run starts
    /// after the audio tokens an earlier prefill chunk consumed.
    #[test]
    fn audio_staging_is_request_scoped_and_chunk_relative() {
        let audio = crate::audio::AudioInputs {
            features: vec![0.5, -0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            feature_mask: vec![1, 0],
            num_frames: 2,
            num_tokens: 2,
        };
        let prompt = [258_881u32, 258_881, 9];
        let tokens = &prompt[1..];
        let pages = [0i32];
        let s = Sampling::default();
        let mut c = ctx(tokens, &pages, &s);
        c.prompt = &prompt;
        c.positions_start = 1;
        c.generation = 7;
        c.audio = Some(&audio);
        c.audio_feature_slot = 2;
        c.audio_feature_offset = 0;
        c.audio_token = 258_881;
        let planned = plan_graph(&audio_graph(), &audio_plan(), &c, 0);
        assert!(planned.skipped.is_empty(), "{:?}", planned.skipped);
        assert_eq!(staged_i32(&planned, "audio_feature_slot"), [2]);
        assert_eq!(staged_i32(&planned, "audio_feature_offset"), [0]);
        assert_eq!(staged_i32(&planned, "audio_num_frames"), [2]);
        assert_eq!(staged_i32(&planned, "audio_num_tokens"), [2]);
        assert_eq!(
            staged_i32(&planned, "audio_token_indices"),
            [1, 0],
            "the run continues after the first chunk's audio row"
        );
        let generation = planned
            .writes
            .iter()
            .find(|w| w.buffer == "audio_generation")
            .unwrap()
            .data
            .as_deref()
            .unwrap();
        assert_eq!(i64::from_le_bytes(generation.try_into().unwrap()), 7);
        let features = planned
            .writes
            .iter()
            .find(|w| w.buffer == "audio_input_features")
            .unwrap()
            .data
            .as_deref()
            .unwrap();
        assert_eq!(features.len(), 32, "the whole padded arena is overwritten");
        assert_eq!(features[8..], [0; 24]);
        assert_eq!(staged_i32(&planned, "audio_input_features_mask"), [1, 0]);
    }

    #[test]
    fn a_text_request_stages_neutral_audio_bindings() {
        let tokens = [7u32];
        let prompt = [7u32];
        let pages = [];
        let s = Sampling::default();
        let mut c = ctx(&tokens, &pages, &s);
        c.prompt = &prompt;
        c.audio_token = 258_881;
        let mut graph = audio_graph();
        graph.kind = 4;
        graph.inputs.retain(|input| {
            matches!(
                input.name.as_str(),
                "audio_token_indices" | "audio_feature_slot" | "audio_feature_offset"
            )
        });
        let planned = plan_graph(&graph, &audio_plan(), &c, 0);
        assert_eq!(staged_i32(&planned, "audio_feature_slot"), [-1]);
        assert_eq!(staged_i32(&planned, "audio_token_indices"), [0]);
        assert!(planned.skipped.is_empty(), "{:?}", planned.skipped);
    }

    #[test]
    fn a_batched_prefill_stages_each_lane_its_own_row() {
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
            buffers: vec![
                buffer("token_ids", "int64", 64, &[8]),
                buffer("request_state_rows", "int64", 512, &[8, 8]),
                buffer("live_rows", "int32", 4, &[1]),
                buffer("query_lengths", "int64", 64, &[8]),
                buffer("consumed_tokens", "int64", 64, &[8]),
                buffer("request_state_rows", "int64", 512, &[8, 8]),
                buffer("prefill_positions", "int64", 8 * 3 * 8, &[8, 3]),
                buffer("sample_enabled", "int32", 8 * 4, &[8]),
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
                input("live_rows", 4, indexing::SUBMISSION_ROW),
                input("query_lengths", 5, indexing::SUBMISSION_ROW),
                input("consumed_tokens", 19, indexing::SUBMISSION_ROW),
                input("request_state_rows", 15, indexing::SUBMISSION_ROW),
                input("prefill_positions", 10, indexing::PACKED_TOKEN),
                input("sample_enabled", 6, indexing::SUBMISSION_ROW),
            ],
        };
        let a = [11u32, 12, 13];
        let b = [21u32, 22];
        let lanes = [
            Lane {
                slot: 0,
                generation: 1,
                consumed: 5,
                pending: -1,
                tokens: &a,
                pages: &[],
                state_slot: 1,
                seed: 0,
                top_k: 20,
                sample: true,
                eos_count: 1,
            },
            Lane {
                slot: 1,
                generation: 1,
                consumed: 7,
                pending: -1,
                tokens: &b,
                pages: &[],
                state_slot: 4,
                seed: 0,
                top_k: 20,
                sample: false,
                eos_count: 1,
            },
        ];
        let empty: [u32; 0] = [];
        let pages: [i32; 0] = [];
        let s = Sampling::default();
        let mut c = ctx(&empty, &pages, &s);
        c.lanes = &lanes;
        let planned = plan_graph(&g, &plan, &c, 0);
        let i64s_of = |name: &str| -> Vec<i64> {
            let w = planned
                .writes
                .iter()
                .find(|w| w.buffer == name)
                .unwrap_or_else(|| panic!("{name} is staged"));
            w.data
                .as_ref()
                .unwrap()
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| i64::from_le_bytes(*c))
                .collect()
        };
        assert_eq!(
            i64s_of("token_ids"),
            vec![11, 12, 13, 21, 22],
            "lanes packed in order"
        );
        // Only the live lanes' rows are written, not the whole capacity: the
        // maintenance kernel walks `live_rows` of them, so rows past that are not
        // this launch's business (and writing them would clobber another batch).
        assert_eq!(
            i64s_of("query_lengths"),
            vec![3, 2],
            "one query length per lane"
        );
        assert_eq!(
            i64s_of("consumed_tokens"),
            vec![5, 7],
            "each lane's own consumption"
        );
        assert_eq!(
            i64s_of("request_state_rows")[..16],
            [1, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0],
            "lane 0 owns state row 1, lane 1 owns row 4, eight int64 each"
        );
        assert_eq!(
            i64s_of("prefill_positions"),
            vec![5, 5, 5, 6, 6, 6, 7, 7, 7, 7, 7, 7, 8, 8, 8],
            "positions are each lane's own absolute run, three axes per token"
        );
        assert_eq!(
            staged_i32(&planned, "sample_enabled"),
            vec![1, 0],
            "a lane whose final chunk is not in this launch does not sample"
        );
        let live = planned
            .writes
            .iter()
            .find(|w| w.buffer == "live_rows")
            .unwrap()
            .data
            .clone()
            .unwrap();
        assert_eq!(
            i32::from_le_bytes(live[..4].try_into().unwrap()),
            2,
            "two lanes in this submission"
        );
    }

