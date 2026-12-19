//! Exhaustive bit-exact parity tests and DSV4.1 staging benchmarks for
//! precompiled single-lane, uniform local-state, and batched packed-token
//! staging fast paths.

use super::*;
use crate::contract::{CacheContract, PageTableView};
use crate::stage_contract::{
    plan_graph_skip_resident_masks, CompiledGraphStage, Lane, LocalWritePayload, SlotMask,
};

fn assert_planned_eq(label: &str, actual: &Planned, expected: &Planned) {
    assert_eq!(actual.writes, expected.writes, "{label}: writes mismatch");
    assert_eq!(
        actual.skipped, expected.skipped,
        "{label}: skipped mismatch"
    );
    assert_eq!(
        actual.grammar_skipped, expected.grammar_skipped,
        "{label}: grammar_skipped mismatch"
    );
    assert_eq!(
        actual.grammar_mask, expected.grammar_mask,
        "{label}: grammar_mask mismatch"
    );
    assert_eq!(
        actual.grammar_flag, expected.grammar_flag,
        "{label}: grammar_flag mismatch"
    );
    assert_eq!(
        actual.capacity_refused, expected.capacity_refused,
        "{label}: capacity_refused mismatch"
    );
}

/// Independent reference encoder matching the generic `i64` `row_values` +
/// `value_offset` loop in `stage_with_layout`, used as an oracle to prove
/// every direct byte fast path produces identical bytes and skips.
fn oracle_single_lane_scalar_write(
    input: &ContractInput,
    buffer: &BufferBinding,
    is_prefill: bool,
    ctx: &StageCtx,
) -> Option<(u64, Vec<u8>)> {
    let width = dtype_width(&buffer.dtype);
    let elements = buffer.capacity / width;
    let row = if input.indexing == indexing::SCALAR {
        elements.max(1)
    } else {
        buffer
            .shape
            .get(1..)
            .map_or(1, |s| s.iter().product::<u64>())
            .max(1)
    };
    let count = match input.indexing {
        indexing::PACKED_TOKEN => ctx.tokens.len() as u64,
        indexing::SUBMISSION_ROW => ctx.concurrency.max(1),
        _ => 1,
    };
    if count == 0 {
        return None;
    }
    let start = match input.indexing {
        indexing::REQUEST_ROW if ctx.compact_request_rows => 0,
        indexing::REQUEST_ROW => ctx.slot.max(0) as u64 * row,
        _ => 0,
    };
    let fill = input.padding;
    let mut values = vec![fill; (count * row) as usize];
    if input.is_speculative_prefix_limit() {
        values[0] = ctx.tokens.len() as i64;
    } else {
        match source_of(input.source) {
            ValueSource::Constant => values.fill(0),
            ValueSource::LiveRows => values.fill(1),
            ValueSource::RequestSlot => values[0] = ctx.slot,
            ValueSource::RequestGeneration => values[0] = ctx.generation,
            ValueSource::QueryLength => values[0] = ctx.tokens.len() as i64,
            ValueSource::SampleEnabled => values[0] = i64::from(ctx.sample),
            ValueSource::PendingToken => values[0] = ctx.pending,
            ValueSource::PromptAndPendingToken if !is_prefill => values[0] = ctx.pending,
            ValueSource::LiveStateRow => values[0] = ctx.state_slot,
            ValueSource::PrefixStateRow => values[0] = ctx.prefix_slot,
            ValueSource::SnapshotStateRow => values[0] = ctx.snapshot_slot,
            ValueSource::ConsumedTokens => values[0] = ctx.consumed,
            ValueSource::SnapshotConsumedTokens => values[0] = ctx.snapshot_consumed,
            ValueSource::PrefillRow => values[0] = 0,
            ValueSource::SamplingSeed => values[0] = ctx.sampling.seed as i64,
            ValueSource::SamplingTopK => values[0] = i64::from(admission_top_k(ctx.sampling.top_k)),
            ValueSource::MaxNewTokens => values[0] = i64::from(ctx.max_new_tokens),
            ValueSource::EosCount => values[0] = ctx.eos_count as i64,
            ValueSource::GrammarEnabled => {
                values[0] = i64::from(ctx.grammar.is_some_and(|(_, on)| on));
            }
            ValueSource::ImageFeatureSlot => values[0] = ctx.feature_slot,
            ValueSource::CopyTokenCount
            | ValueSource::CopyGeneration
            | ValueSource::CopyGrammarCount => values[0] = 0,
            _ => return None,
        }
    }
    let lane_values = if input.indexing == indexing::SUBMISSION_ROW {
        usize::try_from(row)
            .unwrap_or(values.len())
            .min(values.len())
    } else {
        values.len()
    };
    let mut bytes = Vec::with_capacity(values.len() * width as usize);
    for (idx, v) in values.iter().enumerate() {
        let v = if idx < lane_values {
            v.checked_add(input.value_offset)?
        } else {
            fill
        };
        match width {
            8 => bytes.extend_from_slice(&v.to_le_bytes()),
            4 => bytes.extend_from_slice(&(v as i32).to_le_bytes()),
            1 => bytes.push(v as u8),
            _ => return None,
        }
    }
    Some((start * width, bytes))
}

#[test]
fn single_lane_scalar_matrix_matches_oracle_across_widths_offsets_and_indexing() {
    let sources: &[(u64, &str)] = &[
        (1, "constant"),
        (2, "request_slot"),
        (3, "request_gen"),
        (4, "live_rows"),
        (5, "query_len"),
        (6, "sample_enabled"),
        (8, "pending_token"),
        (9, "prompt_or_pending"),
        (16, "live_state_row"),
        (17, "prefix_state_row"),
        (18, "snapshot_state_row"),
        (19, "consumed"),
        (20, "snapshot_consumed"),
        (21, "prefill_row"),
        (22, "seed"),
        (24, "top_k"),
        (25, "max_new_tokens"),
        (27, "eos_count"),
        (30, "grammar_enabled"),
        (32, "copy_token_count"),
        (34, "copy_generation"),
        (36, "copy_grammar_count"),
        (38, "feature_slot"),
        (
            crate::contract::SPECULATIVE_PREFIX_LIMIT,
            crate::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER,
        ),
    ];
    let dtypes: &[(&str, u64)] = &[("int8", 1), ("int32", 4), ("int64", 8)];
    let indexings = [
        indexing::SCALAR,
        indexing::SUBMISSION_ROW,
        indexing::REQUEST_ROW,
        indexing::ACTIVE_ROW,
    ];
    let paddings = [0i64, -1, 7];
    let offsets = [0i64, 1, -1, i64::MAX];

    let tokens = [11u32, 22, 33, 44, 55];
    let pages = [100i32, 101, 102];
    let mut samp = sampling();
    samp.seed = 0x1234_5678;
    samp.top_k = 32;
    let mask = [0xFFFF_FFFFu32; 4];

    for &is_prefill in &[false, true] {
        let graph_kind = if is_prefill { 4 } else { 5 };
        for &(src, base_name) in sources {
            if src == 9 && is_prefill {
                continue;
            }
            for &(dtype, width) in dtypes {
                for &idx_mode in &indexings {
                    let row_cols: &[u64] = if idx_mode == indexing::SUBMISSION_ROW {
                        &[1]
                    } else {
                        &[1, 3]
                    };
                    for &row in row_cols {
                        for &padding in &paddings {
                            for &value_offset in &offsets {
                                let name = if src == crate::contract::SPECULATIVE_PREFIX_LIMIT {
                                    crate::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER.to_string()
                                } else {
                                    format!("buf_{base_name}")
                                };
                                let shape = if idx_mode == indexing::SCALAR {
                                    vec![row]
                                } else {
                                    vec![16, row]
                                };
                                let cap = if idx_mode == indexing::SCALAR {
                                    row * width
                                } else {
                                    16 * row * width
                                };
                                let mut buf = buffer(&name, dtype, cap, &shape);
                                buf.offset = Some(64);
                                let mut inp = input(&name, src, idx_mode);
                                inp.value_offset = value_offset;
                                inp.padding = padding;
                                let mut g = graph(graph_kind);
                                g.inputs.push(inp.clone());
                                let plan = plan_with(vec![buf.clone()]);
                                let compiled = CompiledGraphStage::compile(&g, &plan, None);

                                for &(slot, compact, grammar_on) in
                                    &[(0i64, false, false), (3, false, true), (3, true, false)]
                                {
                                    let mut c = ctx(&tokens, &pages, &samp);
                                    c.slot = slot;
                                    c.compact_request_rows = compact;
                                    c.pending = 999;
                                    c.feature_slot = 2;
                                    c.grammar = grammar_on.then_some((mask.as_slice(), true));
                                    let uncompiled = plan_graph(&g, &plan, &c, 0);
                                    let comp = compiled.plan_graph_skip_resident_masks(
                                        &g,
                                        &plan,
                                        &c,
                                        0,
                                        SlotMask::EMPTY,
                                    );
                                    let local = compiled.plan_local_state(&g, &plan, &c);
                                    let label = format!(
                                        "prefill={is_prefill} src={src} dtype={dtype} idx={idx_mode} row={row} pad={padding} off={value_offset} slot={slot} compact={compact} gram={grammar_on}"
                                    );
                                    assert_planned_eq(&label, &comp, &uncompiled);
                                    assert_planned_eq(&label, &local.to_planned(0), &uncompiled);

                                    let oracle =
                                        oracle_single_lane_scalar_write(&inp, &buf, is_prefill, &c);
                                    match oracle {
                                        Some((row_off, expected_bytes)) => {
                                            assert_eq!(uncompiled.writes.len(), 1, "{label}");
                                            assert_eq!(
                                                uncompiled.writes[0].offset,
                                                64 + row_off,
                                                "{label}"
                                            );
                                            assert_eq!(
                                                uncompiled.writes[0].data.as_deref(),
                                                Some(expected_bytes.as_slice()),
                                                "{label}"
                                            );
                                            assert!(uncompiled.skipped.is_empty(), "{label}");
                                        }
                                        None => {
                                            assert!(uncompiled.writes.is_empty(), "{label}");
                                            assert_eq!(
                                                uncompiled.skipped,
                                                vec![name.clone()],
                                                "{label}"
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn non_scalar_single_lane_and_batched_fast_paths_match_plan_graph() {
    let mut samp = sampling();
    samp.temperature = 0.6;
    samp.top_p = 0.92;
    samp.min_p = 0.05;
    samp.repeat_penalty = 1.1;
    samp.presence_penalty = 0.25;
    samp.frequency_penalty = 0.15;

    let cache = CacheContract {
        page_tokens: 64,
        page_tables: vec![PageTableView {
            buffer: "page_tables".into(),
            page_offset: 2,
        }],
        regions: 1,
    };

    let make_buf = |name: &str, dtype: &str, cap: u64, shape: &[u64], off: u64| {
        let mut b = buffer(name, dtype, cap, shape);
        b.offset = Some(off);
        b
    };

    let buffers = vec![
        make_buf("request_state_rows", "int64", 16 * 8 * 8, &[16, 8], 0x100),
        make_buf("page_tables", "int32", 16 * 16 * 4, &[16, 16], 0x800),
        make_buf("token_ids", "int32", 32 * 4, &[32], 0x1200),
        make_buf("positions", "int64", 32 * 3 * 8, &[32, 3], 0x1400),
        make_buf("positions_4axis", "int32", 32 * 4 * 4, &[32, 4], 0x1800),
        make_buf("vision_token_indices", "int32", 32 * 4, &[32], 0x1c00),
        make_buf("vision_left", "int32", 32 * 4, &[32], 0x1e00),
        make_buf("vision_right", "int32", 32 * 4, &[32], 0x2000),
        make_buf("vision_feature_slot", "int32", 4, &[1], 0x2200),
        make_buf("vision_feature_slot_wide", "int32", 16 * 4, &[16], 0x2240),
        make_buf("admission_parameters", "float32", 24, &[1, 6], 0x2300),
        make_buf("admission_eos_token_ids", "int32", 8 * 4, &[1, 8], 0x2400),
        make_buf("admission_eos_token_ids64", "int64", 8 * 8, &[1, 8], 0x2480),
        make_buf("admission_histogram", "int32", 64 * 4, &[1, 64], 0x2600),
        make_buf("admission_grammar_mask", "int32", 8 * 4, &[1, 8], 0x2800),
        make_buf("admission_grammar_enabled", "int32", 4, &[1, 1], 0x2900),
        make_buf("lookahead_tokens", "int32", 8 * 4, &[8], 0x2a00),
        make_buf("lookahead_len", "int32", 4, &[1], 0x2b00),
        make_buf(
            "sampling_grammar_mask",
            "int32",
            16 * 8 * 4,
            &[16, 8],
            0x2c00,
        ),
        make_buf("row_slot_ids", "int32", 16 * 4, &[16], 0x3000),
        make_buf("live_rows", "int32", 4, &[1], 0x3100),
    ];
    let plan = plan_with(buffers);

    let mut g = graph(4);
    g.state_rows_per_request = 2;
    g.inputs = vec![
        input("request_state_rows", 15, indexing::REQUEST_ROW),
        ContractInput {
            padding: -1,
            ..input("page_tables", 14, indexing::REQUEST_ROW)
        },
        input("token_ids", 7, indexing::PACKED_TOKEN),
        input("positions", 10, indexing::PACKED_TOKEN),
        input("positions_4axis", 10, indexing::PACKED_TOKEN),
        input("vision_token_indices", 11, indexing::PACKED_TOKEN),
        input("vision_left", 12, indexing::PACKED_TOKEN),
        input("vision_right", 13, indexing::PACKED_TOKEN),
        ContractInput {
            padding: -1,
            ..input("vision_feature_slot", 38, indexing::SCALAR)
        },
        ContractInput {
            padding: -1,
            ..input("vision_feature_slot_wide", 38, indexing::SCALAR)
        },
        input("admission_parameters", 23, indexing::ACTIVE_ROW),
        input("admission_eos_token_ids", 26, indexing::ACTIVE_ROW),
        input("admission_eos_token_ids64", 26, indexing::ACTIVE_ROW),
        input("admission_histogram", 28, indexing::ACTIVE_ROW),
        input("admission_grammar_mask", 29, indexing::ACTIVE_ROW),
        input("admission_grammar_enabled", 30, indexing::ACTIVE_ROW),
        input("lookahead_tokens", 41, indexing::PACKED_TOKEN),
        input("lookahead_len", 42, indexing::SCALAR),
        input("sampling_grammar_mask", 29, indexing::REQUEST_ROW),
        ContractInput {
            padding: -1,
            ..input("row_slot_ids", 2, indexing::SUBMISSION_ROW)
        },
        input("live_rows", 4, indexing::SCALAR),
    ];

    // Compile BOTH with `Some(&cache)` and with `None` (verifying runtime
    // `ctx.cache` fallback matches `plan_graph` when compiled without cache).
    let compiled_with_cache = CompiledGraphStage::compile(&g, &plan, Some(&cache));
    let compiled_no_cache = CompiledGraphStage::compile(&g, &plan, None);

    let tokens = [1u32, 5, 5, 63, 128, 7, 9, 12];
    let pages = [10i32, 11, 12, 13];
    let valid_mask = [0xA5A5_5A5Au32; 8];
    let zero_mask = [0u32; 8];
    let short_mask = [0xFFFF_FFFFu32; 4];

    // 1. Single-lane scenarios: normal, empty prompt/eos (uniform), constrained,
    //    invalid zero mask, wrong-len mask, empty tokens, empty pages, capacity overflow.
    type SingleScenario<'a> = (
        &'a str,
        &'a [u32],
        &'a [u32],
        &'a [i32],
        &'a [u32],
        Option<(&'a [u32], bool)>,
        SlotMask,
    );
    let overflow_tokens = [1u32; 40];
    let scenarios: &[SingleScenario<'_>] = &[
        (
            "single_normal",
            &tokens,
            &tokens,
            &pages,
            &[10, 20, 30],
            None,
            SlotMask::EMPTY,
        ),
        (
            "single_empty_prompt_eos",
            &tokens,
            &[],
            &pages,
            &[],
            None,
            SlotMask::bit(2),
        ),
        (
            "single_constrained",
            &tokens,
            &tokens,
            &pages,
            &[10],
            Some((&valid_mask, true)),
            SlotMask::bit(2),
        ),
        (
            "single_zero_mask",
            &tokens,
            &tokens,
            &pages,
            &[10],
            Some((&zero_mask, true)),
            SlotMask::EMPTY,
        ),
        (
            "single_short_mask",
            &tokens,
            &tokens,
            &pages,
            &[10],
            Some((&short_mask, true)),
            SlotMask::EMPTY,
        ),
        (
            "single_empty_tokens",
            &[],
            &[],
            &pages,
            &[10],
            None,
            SlotMask::EMPTY,
        ),
        (
            "single_empty_pages",
            &tokens,
            &[],
            &[],
            &[10],
            None,
            SlotMask::EMPTY,
        ),
        (
            "single_capacity_overflow",
            &overflow_tokens,
            &[],
            &pages,
            &[10],
            None,
            SlotMask::EMPTY,
        ),
    ];

    for &(label, toks, prompt, pgs, eos, grammar, skip_mask) in scenarios {
        let mut c = ctx(toks, pgs, &samp);
        c.slot = 2;
        c.prompt = prompt;
        c.positions_start = 100;
        c.cache = Some(&cache);
        c.eos_ids = eos;
        c.eos_count = eos.len();
        c.grammar = grammar;
        c.execution_rows = 4;

        let expected = plan_graph_skip_resident_masks(&g, &plan, &c, 0, skip_mask);
        let got_cached =
            compiled_with_cache.plan_graph_skip_resident_masks(&g, &plan, &c, 0, skip_mask);
        let got_nocache =
            compiled_no_cache.plan_graph_skip_resident_masks(&g, &plan, &c, 0, skip_mask);
        assert_planned_eq(label, &got_cached, &expected);
        assert_planned_eq(&format!("{label}_nocache"), &got_nocache, &expected);

        if skip_mask == SlotMask::EMPTY {
            let local = compiled_with_cache.plan_local_state(&g, &plan, &c);
            assert_planned_eq(&format!("{label}_local"), &local.to_planned(0), &expected);
        }
        if label == "single_empty_prompt_eos" {
            let local = compiled_with_cache.plan_local_state(&g, &plan, &c);
            let hist = local
                .writes
                .iter()
                .find(|w| w.buffer.as_ref() == "admission_histogram")
                .expect("histogram");
            assert_eq!(
                hist.payload,
                LocalWritePayload::Uniform {
                    byte: 0x00,
                    len: 64 * 4,
                }
            );
            let eos_w = local
                .writes
                .iter()
                .find(|w| w.buffer.as_ref() == "admission_eos_token_ids")
                .expect("eos");
            assert_eq!(
                eos_w.payload,
                LocalWritePayload::Uniform {
                    byte: 0xFF,
                    len: 8 * 4,
                }
            );
            let gram_en = local
                .writes
                .iter()
                .find(|w| w.buffer.as_ref() == "admission_grammar_enabled")
                .expect("grammar_enabled");
            assert_eq!(
                gram_en.payload,
                LocalWritePayload::Uniform { byte: 0x00, len: 4 }
            );
            let look_tok = local
                .writes
                .iter()
                .find(|w| w.buffer.as_ref() == "lookahead_tokens")
                .expect("lookahead_tokens");
            assert_eq!(
                look_tok.payload,
                LocalWritePayload::Uniform {
                    byte: 0x00,
                    len: 8 * 4,
                }
            );
        }
    }

    // 2. Batched scenarios: multi-lane packed prefill (both fits & capacity-skip),
    //    resident-mask skipping, and zero-live DP-EP participant.
    let l0_toks = [10u32, 11, 12, 13];
    let l1_toks = [20u32, 21, 22, 23, 24, 25];
    let l0_pages = [1i32, 2, 3];
    let l1_pages = [4i32, 5];
    let lanes = [
        Lane {
            slot: 1,
            generation: 10,
            consumed: 0,
            pending: -1,
            tokens: &l0_toks,
            pages: &l0_pages,
            state_slot: 1,
            seed: 7,
            top_k: 40,
            sample: true,
            eos_count: 1,
        },
        Lane {
            slot: 4,
            generation: 20,
            consumed: 64,
            pending: -1,
            tokens: &l1_toks,
            pages: &l1_pages,
            state_slot: 5,
            seed: 9,
            top_k: 0,
            sample: false,
            eos_count: 1,
        },
    ];

    for &(padded, compact, skip_mask) in &[
        (false, false, SlotMask::EMPTY),
        (true, false, SlotMask::bit(1)),
        (true, true, SlotMask::EMPTY),
    ] {
        let mut c = ctx(&[], &[], &samp);
        c.lanes = &lanes;
        c.padded_submission_rows = padded;
        c.compact_request_rows = compact;
        c.cache = Some(&cache);
        c.execution_rows = 4;
        let expected = plan_graph_skip_resident_masks(&g, &plan, &c, 0, skip_mask);
        let got = compiled_with_cache.plan_graph_skip_resident_masks(&g, &plan, &c, 0, skip_mask);
        let got_nc = compiled_no_cache.plan_graph_skip_resident_masks(&g, &plan, &c, 0, skip_mask);
        assert_planned_eq("batched_packed", &got, &expected);
        assert_planned_eq("batched_packed_nocache", &got_nc, &expected);
    }

    // Zero-live DP-EP participant (`lanes = []`, `padded_submission_rows = true`, `slot = -1`).
    let mut zc = ctx(&[], &[], &samp);
    zc.slot = -1;
    zc.padded_submission_rows = true;
    zc.cache = Some(&cache);
    let z_expected = plan_graph(&g, &plan, &zc, 0);
    let z_got =
        compiled_with_cache.plan_graph_skip_resident_masks(&g, &plan, &zc, 0, SlotMask::EMPTY);
    assert_planned_eq("zero_live", &z_got, &z_expected);
}

fn load_dsv41_contract_and_plan() -> (crate::contract::ModelContract, LoadPlan) {
    use flate2::read::GzDecoder;
    use std::io::Read;

    let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
    let gz = std::fs::read(base.join("terminal-39dbfb93/model-contract.pb.gz"))
        .expect("read terminal-39dbfb93/model-contract.pb.gz");
    let mut raw_contract = Vec::new();
    GzDecoder::new(gz.as_slice())
        .read_to_end(&mut raw_contract)
        .expect("gunzip model-contract.pb.gz");
    let model_contract =
        crate::contract::parse_model_contract(&raw_contract).expect("parse model contract");

    let raw_manifest =
        std::fs::read(base.join("gb202-manifest.bin")).expect("read gb202-manifest.bin");
    let manifest = crate::Manifest::parse(&raw_manifest).expect("parse gb202-manifest.bin");
    let dir = manifest.directory().expect("directory");
    let mut plan = LoadPlan::build(&dir).expect("build LoadPlan");

    // Ensure every DSV4.1 scheduler buffer referenced by the 171-graph contract
    // has a realistic binding on device-5 so every one of the 35 non-vision
    // inputs binds and exercises the real DSV4.1 byte geometries.
    let device = plan
        .allocations
        .iter()
        .find(|a| a.memory == crate::manifest::Memory::Device)
        .map(|a| a.name.clone())
        .unwrap_or_else(|| "device-5".to_string());
    let conc = plan.concurrency.max(64);
    plan.concurrency = conc;
    let mut next_off = plan
        .buffers
        .iter()
        .filter(|b| b.device.as_deref() == Some(device.as_str()))
        .filter_map(|b| b.offset.map(|o| o.saturating_add(b.capacity)))
        .max()
        .unwrap_or(0x10_0000);
    let mut ensure_buf = |name: &str, dtype: &str, shape: &[u64]| {
        if plan.buffers.iter().any(|b| b.name == name) {
            return;
        }
        let width = dtype_width(dtype);
        let elems: u64 = shape.iter().copied().product::<u64>().max(1);
        let cap = elems * width;
        let aligned = (next_off + 255) & !255;
        next_off = aligned + cap;
        plan.buffers.push(BufferBinding {
            name: name.to_string(),
            capacity: cap,
            dtype: dtype.to_string(),
            shape: shape.to_vec(),
            device: Some(device.clone()),
            offset: Some(aligned),
            arena_selector: None,
        });
    };
    ensure_buf("request_state_rows", "int64", &[conc, 8]);
    ensure_buf("page_tables", "int32", &[conc, 2048]);
    ensure_buf("live_rows", "int32", &[1]);
    ensure_buf("row_generations", "int64", &[conc]);
    ensure_buf("row_slot_ids", "int32", &[conc]);
    ensure_buf("sampling_grammar_mask", "int32", &[conc, 4040]);
    ensure_buf("sample_enabled", "int32", &[conc]);
    ensure_buf("speculative_prefix_limits", "int32", &[conc]);
    ensure_buf("query_lengths", "int32", &[conc]);
    ensure_buf("token_ids", "int32", &[8192]);
    ensure_buf("vision_feature_slot", "int32", &[1]);
    ensure_buf("vision_token_indices", "int32", &[8192]);
    ensure_buf("state_num_ops", "int32", &[1]);
    ensure_buf("state_request_slots", "int32", &[conc]);
    ensure_buf("state_source_slots", "int64", &[conc]);
    ensure_buf("state_destination_slots", "int64", &[conc]);
    ensure_buf("state_operation", "int32", &[conc]);
    ensure_buf("state_expected_consumed", "int64", &[conc]);
    ensure_buf("admission_count", "int32", &[1]);
    ensure_buf("admission_slots", "int32", &[conc]);
    ensure_buf("admission_generations", "int64", &[conc]);
    ensure_buf("admission_seed_bits", "int64", &[1, 1]);
    ensure_buf("admission_parameters", "float32", &[1, 6]);
    ensure_buf("admission_top_k", "int32", &[1, 1]);
    ensure_buf("admission_max_new_tokens", "int32", &[1, 1]);
    ensure_buf("admission_eos_token_ids", "int32", &[1, 16]);
    ensure_buf("admission_eos_count", "int32", &[1, 1]);
    ensure_buf("admission_histogram", "int32", &[1, 129_280]);
    ensure_buf("admission_grammar_mask", "int32", &[1, 4040]);
    ensure_buf("admission_grammar_enabled", "int32", &[1, 1]);

    (model_contract, plan)
}

#[test]
fn dsv41_all_171_graphs_compiled_single_local_and_batched_parity() {
    let (model, plan) = load_dsv41_contract_and_plan();
    assert_eq!(model.graphs.len(), 171);

    let samp = sampling();
    let tokens: Vec<u32> = (0..128u32).map(|i| (i * 131) % 129_280).collect();
    let pages: Vec<i32> = (0..64i32).collect();
    let eos = [1u32, 2];

    let mut lane_tokens = Vec::new();
    let mut lane_pages = Vec::new();
    for l in 0..8usize {
        lane_tokens.push(vec![(l as u32 + 1) * 17; 16]);
        lane_pages.push((0..16i32).map(|p| (l as i32) * 32 + p).collect::<Vec<_>>());
    }
    let lanes: Vec<Lane<'_>> = (0..8usize)
        .map(|l| Lane {
            slot: (l as i64) * 2,
            generation: 100 + l as i64,
            consumed: (l as i64) * 64,
            pending: 42 + l as i64,
            tokens: &lane_tokens[l],
            pages: &lane_pages[l],
            state_slot: 1 + (l as i64) * 8,
            seed: 999 + l as u64,
            top_k: 50,
            sample: l % 2 == 0,
            eos_count: 2,
        })
        .collect();

    for graph_contract in &model.graphs {
        let compiled = CompiledGraphStage::compile(graph_contract, &plan, Some(&model.cache));

        // Single-lane unconstrained
        let mut c_single = ctx(&tokens, &pages, &samp);
        c_single.slot = 5;
        c_single.state_slot = 41;
        c_single.prefix_slot = 9;
        c_single.snapshot_slot = 73;
        c_single.concurrency = plan.concurrency;
        c_single.cache = Some(&model.cache);
        c_single.eos_ids = &eos;
        c_single.eos_count = eos.len();
        c_single.execution_rows = 8;

        let exp = plan_graph(graph_contract, &plan, &c_single, 0);
        let got = compiled.plan_graph_skip_resident_masks(
            graph_contract,
            &plan,
            &c_single,
            0,
            SlotMask::EMPTY,
        );
        let local = compiled.plan_local_state(graph_contract, &plan, &c_single);
        assert_planned_eq(&format!("{}_single", graph_contract.name), &got, &exp);
        assert_planned_eq(
            &format!("{}_local", graph_contract.name),
            &local.to_planned(0),
            &exp,
        );

        // Single-lane with empty prompt (verifying uniform elision on init1/restore1/snapshot1)
        let mut c_empty_prompt = c_single.clone();
        c_empty_prompt.prompt = &[];
        let exp_ep = plan_graph(graph_contract, &plan, &c_empty_prompt, 0);
        let local_ep = compiled.plan_local_state(graph_contract, &plan, &c_empty_prompt);
        assert_planned_eq(
            &format!("{}_local_empty_prompt", graph_contract.name),
            &local_ep.to_planned(0),
            &exp_ep,
        );
        if graph_contract.name == "init1" {
            for &(buf_name, expected_byte) in &[
                ("admission_histogram", 0x00u8),
                ("admission_grammar_mask", 0xFFu8),
                ("admission_grammar_enabled", 0x00u8),
                ("state_source_slots", 0xFFu8),
            ] {
                let w = local_ep
                    .writes
                    .iter()
                    .find(|w| w.buffer.as_ref() == buf_name)
                    .unwrap_or_else(|| panic!("init1 missing {buf_name}"));
                assert!(
                    matches!(w.payload, LocalWritePayload::Uniform { byte, .. } if byte == expected_byte),
                    "init1 {buf_name} should emit Uniform 0x{expected_byte:02X}, got {:?}",
                    w.payload
                );
            }
            // Zero heap-backed Vec<u8> payloads across all non-page_tables DSV4.1
            // init1 writes on the neutral unconstrained path!
            for w in &local_ep.writes {
                if w.buffer.as_ref() == "page_tables" {
                    continue;
                }
                assert!(
                    !matches!(w.payload, LocalWritePayload::Bytes(_)),
                    "init1 neutral write {} unexpectedly heap-allocated Bytes({} B)",
                    w.buffer,
                    w.len()
                );
            }
        }
        if matches!(graph_contract.name.as_str(), "restore1" | "snapshot1") {
            let w = local_ep
                .writes
                .iter()
                .find(|w| w.buffer.as_ref() == "state_operation")
                .expect("state_operation write");
            assert!(
                matches!(w.payload, LocalWritePayload::Uniform { byte: 0x00, .. }),
                "{} state_operation should emit Uniform 0x00",
                graph_contract.name
            );
            for w in &local_ep.writes {
                if w.buffer.as_ref() == "page_tables" {
                    continue;
                }
                assert!(
                    !matches!(w.payload, LocalWritePayload::Bytes(_)),
                    "{} neutral write {} unexpectedly heap-allocated Bytes({} B)",
                    graph_contract.name,
                    w.buffer,
                    w.len()
                );
            }
        }

        // Batched C=8 (padded & unpadded)
        let mut c_batch = c_single.clone();
        c_batch.lanes = &lanes;
        c_batch.padded_submission_rows = true;
        let exp_b =
            plan_graph_skip_resident_masks(graph_contract, &plan, &c_batch, 0, SlotMask::bit(2));
        let got_b = compiled.plan_graph_skip_resident_masks(
            graph_contract,
            &plan,
            &c_batch,
            0,
            SlotMask::bit(2),
        );
        assert_planned_eq(&format!("{}_batch", graph_contract.name), &got_b, &exp_b);

        // Zero-live DP-EP participant
        let mut c_zero = c_single;
        c_zero.slot = -1;
        c_zero.lanes = &[];
        c_zero.padded_submission_rows = true;
        let exp_z = plan_graph(graph_contract, &plan, &c_zero, 0);
        let got_z = compiled.plan_graph_skip_resident_masks(
            graph_contract,
            &plan,
            &c_zero,
            0,
            SlotMask::EMPTY,
        );
        assert_planned_eq(&format!("{}_zero", graph_contract.name), &got_z, &exp_z);
    }
}

#[test]
#[ignore]
fn bench_dsv41_single_lane_and_local_staging() {
    use sha2::{Digest, Sha256};
    use std::hint::black_box;
    use std::time::Instant;

    let (model, plan) = load_dsv41_contract_and_plan();
    let find = |name: &str| {
        model
            .graphs
            .iter()
            .find(|g| g.name == name)
            .unwrap_or_else(|| panic!("missing graph {name}"))
    };

    let g_init1 = find("init1");
    let g_restore1 = find("restore1");
    let g_snapshot1 = find("snapshot1");
    let g_prefill4096 = find("prefill4096");
    let g_term4096 = find("terminal_prefill4096");
    let g_resume16 = find("resume16");

    let c_init1 = CompiledGraphStage::compile(g_init1, &plan, Some(&model.cache));
    let c_restore1 = CompiledGraphStage::compile(g_restore1, &plan, Some(&model.cache));
    let c_snapshot1 = CompiledGraphStage::compile(g_snapshot1, &plan, Some(&model.cache));
    let c_prefill4096 = CompiledGraphStage::compile(g_prefill4096, &plan, Some(&model.cache));
    let c_term4096 = CompiledGraphStage::compile(g_term4096, &plan, Some(&model.cache));
    let c_resume16 = CompiledGraphStage::compile(g_resume16, &plan, Some(&model.cache));

    let samp = sampling();
    let prompt_64k: Vec<u32> = (0..65_536u32)
        .map(|i| (i * 2654435761u32) % 129_280)
        .collect();
    let pages_1k: Vec<i32> = (0..1024i32).collect();
    let eos = [1u32, 2];

    let hash_planned = |h: &mut Sha256, p: &Planned| {
        h.update((p.writes.len() as u64).to_le_bytes());
        for w in &p.writes {
            h.update(w.buffer.as_bytes());
            h.update(w.offset.to_le_bytes());
            h.update(w.addr.to_le_bytes());
            if let Some(d) = w.data.as_deref() {
                h.update((d.len() as u64).to_le_bytes());
                h.update(d);
            }
        }
        h.update((p.skipped.len() as u64).to_le_bytes());
    };

    fn run_bench<V, B>(label: &str, iters: usize, mut verify: V, mut bench_step: B)
    where
        V: FnMut(&mut Sha256),
        B: FnMut() -> usize,
    {
        let mut h = Sha256::new();
        verify(&mut h);
        let digest = hex::encode(h.finalize());
        let mut acc = 0usize;
        for _ in 0..20 {
            acc = acc.wrapping_add(bench_step());
        }
        black_box(acc);
        let t0 = Instant::now();
        let mut total = 0usize;
        for _ in 0..iters {
            total = total.wrapping_add(bench_step());
        }
        let elapsed_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
        black_box(total);
        println!("BENCH {label} {elapsed_us:.3} us/iter sha256={digest}");
    }

    let base_ctx = StageCtx {
        slot: 3,
        generation: 42,
        seq: 100,
        tokens: &prompt_64k[..4096],
        prompt: &prompt_64k,
        positions_start: 0,
        consumed: 0,
        snapshot_consumed: 65_536,
        pending: -1,
        pages: &pages_1k,
        state_slot: 25,
        execution_rows: 8,
        snapshot_slot: 57,
        prefix_slot: 9,
        concurrency: plan.concurrency,
        lanes: &[],
        compact_request_rows: false,
        padded_submission_rows: false,
        cache: Some(&model.cache),
        image: None,
        images: &[],
        feature_slot: -1,
        feature_offset: 0,
        image_token: crate::stage::IMAGE_TOKEN,
        audio: None,
        audio_feature_slot: -1,
        audio_feature_offset: 0,
        audio_token: 0,
        sampling: &samp,
        max_new_tokens: 4096,
        eos_ids: &eos,
        eos_count: eos.len(),
        sample: false,
        grammar: None,
    };

    run_bench(
        "compiled_snapshot1_x32",
        600,
        |h| {
            for lane in 0..32i64 {
                let mut c = base_ctx.clone();
                c.slot = lane;
                c.state_slot = 1 + lane * 8;
                c.snapshot_slot = 257 + lane * 8;
                c.seq = 100 + lane;
                let p = c_snapshot1.plan_graph_skip_resident_masks(
                    g_snapshot1,
                    &plan,
                    &c,
                    0,
                    SlotMask::EMPTY,
                );
                hash_planned(h, &p);
            }
        },
        || {
            let mut sum = 0usize;
            for lane in 0..32i64 {
                let mut c = base_ctx.clone();
                c.slot = lane;
                c.state_slot = 1 + lane * 8;
                c.snapshot_slot = 257 + lane * 8;
                c.seq = 100 + lane;
                let p = c_snapshot1.plan_graph_skip_resident_masks(
                    g_snapshot1,
                    &plan,
                    &c,
                    0,
                    SlotMask::EMPTY,
                );
                sum = sum.wrapping_add(black_box(p).total_bytes());
            }
            sum
        },
    );

    run_bench(
        "local_state_burst_init_restore_snap_x32",
        600,
        |h| {
            for lane in 0..32i64 {
                let mut c = base_ctx.clone();
                c.slot = lane;
                c.prompt = &[];
                c.state_slot = 1 + lane * 8;
                c.prefix_slot = 129 + lane * 8;
                c.snapshot_slot = 257 + lane * 8;
                c.seq = 100 + lane;
                let lp = match lane % 3 {
                    0 => c_init1.plan_local_state(g_init1, &plan, &c),
                    1 => c_restore1.plan_local_state(g_restore1, &plan, &c),
                    _ => c_snapshot1.plan_local_state(g_snapshot1, &plan, &c),
                };
                hash_planned(h, &lp.to_planned(0));
            }
        },
        || {
            let mut sum = 0usize;
            for lane in 0..32i64 {
                let mut c = base_ctx.clone();
                c.slot = lane;
                c.prompt = &[];
                c.state_slot = 1 + lane * 8;
                c.prefix_slot = 129 + lane * 8;
                c.snapshot_slot = 257 + lane * 8;
                c.seq = 100 + lane;
                let lp = match lane % 3 {
                    0 => c_init1.plan_local_state(g_init1, &plan, &c),
                    1 => c_restore1.plan_local_state(g_restore1, &plan, &c),
                    _ => c_snapshot1.plan_local_state(g_snapshot1, &plan, &c),
                };
                sum = sum.wrapping_add(black_box(lp).total_bytes());
            }
            sum
        },
    );

    run_bench(
        "compiled_64k_18rung_terminal",
        160,
        |h| {
            let p0 = c_init1.plan_graph_skip_resident_masks(
                g_init1,
                &plan,
                &base_ctx,
                0,
                SlotMask::EMPTY,
            );
            hash_planned(h, &p0);
            for rung in 0..16usize {
                let mut c = base_ctx.clone();
                c.tokens = &prompt_64k[rung * 4096..(rung + 1) * 4096];
                c.positions_start = rung * 4096;
                c.consumed = (rung * 4096) as i64;
                c.seq = 101 + rung as i64;
                let p = if rung == 15 {
                    c.sample = true;
                    c_term4096.plan_graph_skip_resident_masks(
                        g_term4096,
                        &plan,
                        &c,
                        0,
                        SlotMask::EMPTY,
                    )
                } else {
                    c_prefill4096.plan_graph_skip_resident_masks(
                        g_prefill4096,
                        &plan,
                        &c,
                        0,
                        SlotMask::EMPTY,
                    )
                };
                hash_planned(h, &p);
            }
        },
        || {
            let mut sum = c_init1
                .plan_graph_skip_resident_masks(g_init1, &plan, &base_ctx, 0, SlotMask::EMPTY)
                .total_bytes();
            for rung in 0..16usize {
                let mut c = base_ctx.clone();
                c.tokens = &prompt_64k[rung * 4096..(rung + 1) * 4096];
                c.positions_start = rung * 4096;
                c.consumed = (rung * 4096) as i64;
                c.seq = 101 + rung as i64;
                let p = if rung == 15 {
                    c.sample = true;
                    c_term4096.plan_graph_skip_resident_masks(
                        g_term4096,
                        &plan,
                        &c,
                        0,
                        SlotMask::EMPTY,
                    )
                } else {
                    c_prefill4096.plan_graph_skip_resident_masks(
                        g_prefill4096,
                        &plan,
                        &c,
                        0,
                        SlotMask::EMPTY,
                    )
                };
                sum = sum.wrapping_add(black_box(p).total_bytes());
            }
            sum
        },
    );

    run_bench(
        "uncompiled_snapshot1_x32",
        600,
        |h| {
            for lane in 0..32i64 {
                let mut c = base_ctx.clone();
                c.slot = lane;
                c.state_slot = 1 + lane * 8;
                c.snapshot_slot = 257 + lane * 8;
                c.seq = 100 + lane;
                let p = plan_graph(g_snapshot1, &plan, &c, 0);
                hash_planned(h, &p);
            }
        },
        || {
            let mut sum = 0usize;
            for lane in 0..32i64 {
                let mut c = base_ctx.clone();
                c.slot = lane;
                c.state_slot = 1 + lane * 8;
                c.snapshot_slot = 257 + lane * 8;
                c.seq = 100 + lane;
                let p = plan_graph(g_snapshot1, &plan, &c, 0);
                sum = sum.wrapping_add(black_box(p).total_bytes());
            }
            sum
        },
    );

    let lane_toks: Vec<Vec<u32>> = (0..16usize)
        .map(|l| prompt_64k[l * 256..(l + 1) * 256].to_vec())
        .collect();
    let lane_pages: Vec<Vec<i32>> = (0..16usize)
        .map(|l| (0..64i32).map(|p| (l as i32) * 64 + p).collect())
        .collect();
    let lanes: Vec<Lane<'_>> = (0..16usize)
        .map(|l| Lane {
            slot: l as i64,
            generation: 10 + l as i64,
            consumed: 128,
            pending: -1,
            tokens: &lane_toks[l],
            pages: &lane_pages[l],
            state_slot: 1 + (l as i64) * 8,
            seed: 77 + l as u64,
            top_k: 40,
            sample: l % 2 == 0,
            eos_count: 2,
        })
        .collect();
    let mut c_packed = base_ctx.clone();
    c_packed.lanes = &lanes;
    c_packed.padded_submission_rows = true;

    run_bench(
        "compiled_prefill_batch_c16_packed",
        600,
        |h| {
            let p = c_prefill4096.plan_graph_skip_resident_masks(
                g_prefill4096,
                &plan,
                &c_packed,
                0,
                SlotMask::EMPTY,
            );
            hash_planned(h, &p);
        },
        || {
            black_box(c_prefill4096.plan_graph_skip_resident_masks(
                g_prefill4096,
                &plan,
                &c_packed,
                0,
                SlotMask::EMPTY,
            ))
            .total_bytes()
        },
    );

    run_bench(
        "uncompiled_resume_batch_c16",
        800,
        |h| {
            let p =
                plan_graph_skip_resident_masks(g_resume16, &plan, &c_packed, 0, SlotMask::EMPTY);
            hash_planned(h, &p);
        },
        || {
            black_box(plan_graph_skip_resident_masks(
                g_resume16,
                &plan,
                &c_packed,
                0,
                SlotMask::EMPTY,
            ))
            .total_bytes()
        },
    );

    run_bench(
        "compiled_resume_batch_c16",
        800,
        |h| {
            let p = c_resume16.plan_graph_skip_resident_masks(
                g_resume16,
                &plan,
                &c_packed,
                0,
                SlotMask::EMPTY,
            );
            hash_planned(h, &p);
        },
        || {
            black_box(c_resume16.plan_graph_skip_resident_masks(
                g_resume16,
                &plan,
                &c_packed,
                0,
                SlotMask::EMPTY,
            ))
            .total_bytes()
        },
    );
}
