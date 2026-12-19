//! The packed-plan capacity and write-bound tests.
    use super::*;
    /// The DSV41 `prefill256` graph names a 256-token bucket but its captured
    /// position buffer holds 133 rows. The capacity is the smallest packed
    /// buffer, not the name.
    #[test]
    fn a_packed_graphs_capacity_is_the_smallest_staged_token_buffer() {
        let mut g = graph(4);
        g.name = "prefill256".to_string();
        g.inputs = vec![
            input("token_ids", 7, indexing::PACKED_TOKEN),
            input("prefill_positions", 10, indexing::PACKED_TOKEN),
        ];
        let plan = plan_with(vec![
            buffer("token_ids", "int64", 4_096 * 8, &[4_096]),
            buffer("prefill_positions", "int64", 133 * 3 * 8, &[133, 3]),
        ]);
        assert_eq!(packed_token_capacity(&g, &plan), Some(133));
        assert_eq!(
            packed_token_capacity(&graph(1), &plan),
            None,
            "a graph with no packed input has no token capacity"
        );
    }

    /// A chunk one token wider than the captured buffer must be refused before
    /// the copy, not written past the allocation. The 134th row is exactly the
    /// boundary the #255 full-run receipt shows (all 58 failures are >=134
    /// prompt tokens; all 1261 completions are <=133).
    #[test]
    fn a_packed_write_past_its_buffer_is_refused() {
        let tokens: Vec<u32> = (0..134).collect();
        let pages = [0i32];
        let s = sampling();
        let c = ctx(&tokens, &pages, &s);
        let mut g = graph(4);
        g.name = "prefill256".to_string();
        g.inputs = vec![
            input("token_ids", 7, indexing::PACKED_TOKEN),
            input("prefill_positions", 10, indexing::PACKED_TOKEN),
        ];
        let plan = plan_with(vec![
            buffer("token_ids", "int64", 4_096 * 8, &[4_096]),
            buffer("prefill_positions", "int64", 133 * 3 * 8, &[133, 3]),
        ]);
        let planned = plan_graph(&g, &plan, &c, 0);
        let reason = planned
            .capacity_refused()
            .expect("the 134th position row runs past a 133-row buffer");
        assert!(reason.contains("prefill_positions"), "{reason}");
        assert!(
            reason.contains("3192"),
            "the buffer size is named: {reason}"
        );
        assert!(
            planned
                .writes
                .iter()
                .all(|write| write.buffer != "prefill_positions"),
            "the overflowing write is not staged"
        );
        assert!(
            planned
                .writes
                .iter()
                .any(|write| write.buffer == "token_ids"),
            "the inputs that fit are still staged"
        );

        // The same rows fit a buffer shaped for 134 tokens, so the check is the
        // write extent, not a hard-coded 133.
        let plan = plan_with(vec![
            buffer("token_ids", "int64", 4_096 * 8, &[4_096]),
            buffer("prefill_positions", "int64", 134 * 3 * 8, &[134, 3]),
        ]);
        let planned = plan_graph(&g, &plan, &c, 0);
        assert_eq!(planned.capacity_refused(), None);
    }

    /// The DSV41 plan places buffers at nonzero offsets inside one allocation,
    /// and `FrameWrite::offset` is allocation-relative. The capacity check
    /// must bound the write inside the buffer's own slice; comparing the
    /// allocation offset to the buffer's capacity refuses every prefill write
    /// in the real plan (the GPU 500 this test would have caught).
    #[test]
    fn a_packed_write_is_bounded_inside_its_buffer_slice() {
        let pages = [0i32];
        let s = sampling();
        let tokens: Vec<u32> = (0..4).collect();
        let c = ctx(&tokens, &pages, &s);
        let mut g = graph(4);
        g.name = "prefill128".to_string();
        g.inputs = vec![
            input("token_ids", 7, indexing::PACKED_TOKEN),
            input("prefill_positions", 10, indexing::PACKED_TOKEN),
        ];
        let mut token_ids = buffer("token_ids", "int64", 4_096 * 8, &[4_096]);
        token_ids.offset = Some(40_000);
        let mut positions = buffer("prefill_positions", "int64", 133 * 3 * 8, &[133, 3]);
        positions.offset = Some(40_000 + 4_096 * 8);
        let plan = plan_with(vec![token_ids, positions]);

        let planned = plan_graph(&g, &plan, &c, 0);
        assert_eq!(
            planned.capacity_refused(),
            None,
            "a buffer at allocation offset 40,000 still has its own 32,768 B"
        );
        assert!(planned
            .writes
            .iter()
            .any(|write| write.buffer == "token_ids"));
        assert!(planned
            .writes
            .iter()
            .any(|write| write.buffer == "prefill_positions"));

        // The same nonzero-offset plan still refuses the 134th row.
        let tokens: Vec<u32> = (0..134).collect();
        let c = ctx(&tokens, &pages, &s);
        let planned = plan_graph(&g, &plan, &c, 0);
        let reason = planned
            .capacity_refused()
            .expect("the 134th position row runs past the 133-row slice");
        assert!(reason.contains("prefill_positions"), "{reason}");
        assert!(
            reason.contains("3216"),
            "the offset is buffer-relative: {reason}"
        );
    }

