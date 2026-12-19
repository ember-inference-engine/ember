//! Tests for resident unconstrained grammar-mask skipping and direct-byte
//! speculative staging equivalence in `stage_contract`.

use super::*;

#[test]
fn plan_graph_skip_resident_masks_omits_only_unconstrained_resident_slots() {
    let mut g = graph(8);
    g.inputs = vec![
        input("query_lengths", 1, indexing::SUBMISSION_ROW),
        input("row_slot_ids", 2, indexing::SUBMISSION_ROW),
        input("row_generations", 3, indexing::SUBMISSION_ROW),
        input("live_rows", 4, indexing::SCALAR),
        input("sample_enabled", 6, indexing::SUBMISSION_ROW),
        input("request_state_rows", 15, indexing::REQUEST_ROW),
        input("page_tables", 14, indexing::REQUEST_ROW),
        input("sampling_grammar_mask", 29, indexing::REQUEST_ROW),
        input("copy_token_ids", 31, indexing::REQUEST_ROW),
        input("copy_token_count", 32, indexing::REQUEST_ROW),
        input("copy_expected_consumed", 33, indexing::REQUEST_ROW),
        input("copy_generation", 34, indexing::REQUEST_ROW),
    ];
    let plan = plan_with(vec![
        buffer("query_lengths", "int64", 128, &[16]),
        buffer("row_slot_ids", "int32", 64, &[16]),
        buffer("row_generations", "int64", 128, &[16]),
        buffer("live_rows", "int32", 4, &[1]),
        buffer("sample_enabled", "int32", 64, &[16]),
        buffer("request_state_rows", "int64", 16 * 8 * 8, &[16, 8]),
        buffer("page_tables", "int32", 16 * 16 * 4, &[16, 16]),
        buffer("sampling_grammar_mask", "int32", 16 * 16 * 4, &[16, 16]),
        buffer("copy_token_ids", "int64", 16 * 8 * 8, &[16, 8]),
        buffer("copy_token_count", "int64", 128, &[16]),
        buffer("copy_expected_consumed", "int64", 16 * 8 * 8, &[16, 8]),
        buffer("copy_generation", "int64", 128, &[16]),
    ]);
    let cache = crate::contract::CacheContract {
        page_tokens: 16,
        regions: 1,
        page_tables: vec![crate::contract::PageTableView {
            buffer: "page_tables".into(),
            page_offset: 0,
        }],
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
            consumed: 10,
            pending: 100,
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
            consumed: 5,
            pending: 200,
            tokens: &len_b,
            pages: &pb,
            state_slot: 9,
            seed: 0,
            top_k: 20,
            sample: true,
            eos_count: 1,
        },
        Lane {
            slot: 2,
            generation: 8,
            consumed: 20,
            pending: 300,
            tokens: &len_c,
            pages: &pc,
            state_slot: 17,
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

    let full = plan_graph(&g, &plan, &c, 0);
    assert!(full.skipped.is_empty(), "{:?}", full.skipped);
    assert_eq!(
        full.writes
            .iter()
            .filter(|w| w.buffer == "sampling_grammar_mask")
            .count(),
        3
    );

    // Skip slots 0 and 2: only slot 1's grammar mask remains, `skipped` stays
    // empty, and every other write matches `plan_graph` byte-for-byte.
    let skip_mask = SlotMask::bit(0) | SlotMask::bit(2);
    let skipped = plan_graph_skip_resident_masks(&g, &plan, &c, 0, skip_mask);
    assert!(skipped.skipped.is_empty(), "{:?}", skipped.skipped);
    let mask_offsets: Vec<u64> = skipped
        .writes
        .iter()
        .filter(|w| w.buffer == "sampling_grammar_mask")
        .map(|w| w.offset)
        .collect();
    assert_eq!(mask_offsets, vec![64], "only slot 1's mask should remain");
    let non_mask_full: Vec<_> = full
        .writes
        .iter()
        .filter(|w| w.buffer != "sampling_grammar_mask")
        .collect();
    let non_mask_skip: Vec<_> = skipped
        .writes
        .iter()
        .filter(|w| w.buffer != "sampling_grammar_mask")
        .collect();
    assert_eq!(non_mask_skip, non_mask_full);

    // Enabled grammar must never skip masks even when slot bits are set.
    let constrained_words = vec![0x5555_5555u32; 16];
    let mut constrained_ctx = c.clone();
    constrained_ctx.grammar = Some((&constrained_words, true));
    let constrained_full = plan_graph(&g, &plan, &constrained_ctx, 0);
    let constrained_skip =
        plan_graph_skip_resident_masks(&g, &plan, &constrained_ctx, 0, skip_mask);
    assert_eq!(constrained_skip.writes, constrained_full.writes);
}

#[test]
fn plan_graph_skip_resident_masks_single_lane_omits_only_unconstrained_resident_slot() {
    let mut g = graph(8);
    g.inputs = vec![
        input("query_lengths", 1, indexing::SUBMISSION_ROW),
        input("row_slot_ids", 2, indexing::SUBMISSION_ROW),
        input("row_generations", 3, indexing::SUBMISSION_ROW),
        input("live_rows", 4, indexing::SCALAR),
        input("sample_enabled", 6, indexing::SUBMISSION_ROW),
        input("request_state_rows", 15, indexing::REQUEST_ROW),
        input("page_tables", 14, indexing::REQUEST_ROW),
        input("sampling_grammar_mask", 29, indexing::REQUEST_ROW),
        input("copy_token_ids", 31, indexing::REQUEST_ROW),
    ];
    let plan = plan_with(vec![
        buffer("query_lengths", "int64", 128, &[16]),
        buffer("row_slot_ids", "int32", 64, &[16]),
        buffer("row_generations", "int64", 128, &[16]),
        buffer("live_rows", "int32", 4, &[1]),
        buffer("sample_enabled", "int32", 64, &[16]),
        buffer("request_state_rows", "int64", 16 * 8 * 8, &[16, 8]),
        buffer("page_tables", "int32", 16 * 16 * 4, &[16, 16]),
        buffer("sampling_grammar_mask", "int32", 16 * 16 * 4, &[16, 16]),
        buffer("copy_token_ids", "int64", 16 * 8 * 8, &[16, 8]),
    ]);
    let cache = crate::contract::CacheContract {
        page_tokens: 16,
        regions: 1,
        page_tables: vec![crate::contract::PageTableView {
            buffer: "page_tables".into(),
            page_offset: 0,
        }],
    };
    let tokens = [0u32; 4];
    let pages = [0i32, 1, 2];
    let s = sampling();
    let mut c = ctx(&tokens, &pages, &s);
    c.lanes = &[];
    c.slot = 0;
    c.cache = Some(&cache);
    c.sample = true;

    let full = plan_graph(&g, &plan, &c, 0);
    assert!(full.skipped.is_empty(), "{:?}", full.skipped);
    assert_eq!(
        full.writes
            .iter()
            .filter(|w| w.buffer == "sampling_grammar_mask")
            .count(),
        1
    );

    // Matching slot-0 bit omits only `sampling_grammar_mask`; every other write
    // matches `plan_graph` byte-for-byte and `skipped` stays empty.
    let skipped = plan_graph_skip_resident_masks(&g, &plan, &c, 0, SlotMask::bit(0));
    assert!(skipped.skipped.is_empty(), "{:?}", skipped.skipped);
    assert!(
        skipped
            .writes
            .iter()
            .all(|w| w.buffer != "sampling_grammar_mask")
    );
    let non_mask_full: Vec<_> = full
        .writes
        .iter()
        .filter(|w| w.buffer != "sampling_grammar_mask")
        .collect();
    let non_mask_skip: Vec<_> = skipped.writes.iter().collect();
    assert_eq!(non_mask_skip, non_mask_full);

    // Non-matching slot bit leaves the mask untouched.
    let other_slot = plan_graph_skip_resident_masks(&g, &plan, &c, 0, SlotMask::bit(1));
    assert_eq!(other_slot.writes, full.writes);

    // Constrained grammar never skips.
    let constrained_words = vec![0x5555_5555u32; 16];
    let mut constrained_ctx = c.clone();
    constrained_ctx.grammar = Some((&constrained_words, true));
    assert_eq!(
        plan_graph_skip_resident_masks(&g, &plan, &constrained_ctx, 0, SlotMask::bit(0)).writes,
        plan_graph(&g, &plan, &constrained_ctx, 0).writes
    );

    // Compact request rows never skip.
    let mut compact_ctx = c.clone();
    compact_ctx.compact_request_rows = true;
    assert_eq!(
        plan_graph_skip_resident_masks(&g, &plan, &compact_ctx, 0, SlotMask::bit(0)).writes,
        plan_graph(&g, &plan, &compact_ctx, 0).writes
    );
}

#[test]
fn plan_graph_skip_resident_masks_covers_all_512_slots_and_compiled_parity() {
    let mut g = graph(8);
    g.inputs = vec![
        input("query_lengths", 1, indexing::SUBMISSION_ROW),
        input("row_slot_ids", 2, indexing::SUBMISSION_ROW),
        input("row_generations", 3, indexing::SUBMISSION_ROW),
        input("live_rows", 4, indexing::SCALAR),
        input("sample_enabled", 6, indexing::SUBMISSION_ROW),
        input("request_state_rows", 15, indexing::REQUEST_ROW),
        input("page_tables", 14, indexing::REQUEST_ROW),
        input("sampling_grammar_mask", 29, indexing::REQUEST_ROW),
    ];
    let cap_slots: u64 = 520;
    let plan = plan_with(vec![
        buffer("query_lengths", "int64", cap_slots * 8, &[cap_slots]),
        buffer("row_slot_ids", "int32", cap_slots * 4, &[cap_slots]),
        buffer("row_generations", "int64", cap_slots * 8, &[cap_slots]),
        buffer("live_rows", "int32", 4, &[1]),
        buffer("sample_enabled", "int32", cap_slots * 4, &[cap_slots]),
        buffer(
            "request_state_rows",
            "int64",
            cap_slots * 8 * 8,
            &[cap_slots, 8],
        ),
        buffer("page_tables", "int32", cap_slots * 16 * 4, &[cap_slots, 16]),
        buffer(
            "sampling_grammar_mask",
            "int32",
            cap_slots * 16 * 4,
            &[cap_slots, 16],
        ),
    ]);
    let cache = crate::contract::CacheContract {
        page_tokens: 16,
        regions: 1,
        page_tables: vec![crate::contract::PageTableView {
            buffer: "page_tables".into(),
            page_offset: 0,
        }],
    };
    let toks = [0u32; 2];
    let pages = [0i32, 1];
    // Include boundary slots across all 8 u64 words plus out-of-range slot 512.
    let slot_ids = [0i64, 63, 64, 127, 128, 255, 256, 511, 512];
    let lanes: Vec<Lane<'_>> = slot_ids
        .iter()
        .map(|&slot| Lane {
            slot,
            generation: 1,
            consumed: 4,
            pending: 42,
            tokens: &toks,
            pages: &pages,
            state_slot: slot + 1,
            seed: 0,
            top_k: 20,
            sample: true,
            eos_count: 1,
        })
        .collect();
    let empty: [u32; 0] = [];
    let empty_pages: [i32; 0] = [];
    let s = sampling();
    let mut c = ctx(&empty, &empty_pages, &s);
    c.lanes = &lanes;
    c.cache = Some(&cache);
    c.sample = true;

    let compiled = CompiledGraphStage::compile(&g, &plan, Some(&cache));
    let mut skip = SlotMask::EMPTY;
    for s_id in [0usize, 64, 128, 256, 511, 512] {
        skip.set(s_id);
    }
    let ref_plan = plan_graph_skip_resident_masks(&g, &plan, &c, 0, skip);
    let comp_plan = compiled.plan_graph_skip_resident_masks(&g, &plan, &c, 0, skip);
    assert_eq!(comp_plan.writes, ref_plan.writes);
    assert!(ref_plan.skipped.is_empty());

    // Slots 0, 64, 128, 256, 511 are skipped; 63, 127, 255, and out-of-range 512 remain.
    let kept_slots: Vec<u64> = ref_plan
        .writes
        .iter()
        .filter(|w| w.buffer == "sampling_grammar_mask")
        .map(|w| w.offset / 64)
        .collect();
    assert_eq!(kept_slots, vec![63, 127, 255, 512]);

    // SlotMask::ALL skips every slot < 512 and leaves slot 512 untouched.
    let all_plan = compiled.plan_graph_skip_resident_masks(&g, &plan, &c, 0, SlotMask::ALL);
    let kept_all: Vec<u64> = all_plan
        .writes
        .iter()
        .filter(|w| w.buffer == "sampling_grammar_mask")
        .map(|w| w.offset / 64)
        .collect();
    assert_eq!(kept_all, vec![512]);
}
