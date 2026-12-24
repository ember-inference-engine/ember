//! Comprehensive CPU verification and C1..C1024 benchmarks for speculative
//! structured outputs (`response_format`) and combined `tools + response_format`
//! on the real DeepSeek V4.1 tokenizer (`129,265` IDs, `4,040` mask words).

use std::sync::{Arc, OnceLock};

use ember_core::grammar::GrammarEngine;
use ember_core::tool_parser::{NativeToolFormat, ParserConfig};
use ember_core::Tokenizer;
use serde_json::{json, Value};

use super::super::{Layout, MaskLane, PackedMasks, PublishRow, ResidentRow};
use super::{bit_is_set, cached_structured_vocab};
use crate::dual_mode::live::NarrowCohortSlot;
use crate::serve::chat::{grammar_request_refusal, grammar_request_refusal_for};
use crate::serve::replies::{
    advertises_structured_output, advertises_structured_output_with_packed,
};
use crate::serve::speculative_only::Speculation;

const DSV41_EOS: u32 = 1;
const DSV41_PAD: u32 = 2;
const DSV41_THINK_OPEN: u32 = 128_821;
const DSV41_THINK_CLOSE: u32 = 128_822;
const DSV41_DSML: u32 = 128_825;

fn dsv41_fixture() -> (Arc<Tokenizer>, GrammarEngine, usize) {
    static CACHE: OnceLock<(Arc<Tokenizer>, GrammarEngine, usize)> = OnceLock::new();
    let (tok, eng, words) = CACHE.get_or_init(|| {
        let zst_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/deepseek-recipe/tokenizer.json.zst");
        let zst = std::fs::read(&zst_path).expect("read frozen DeepSeek V4.1 tokenizer fixture");
        let raw = zstd::stream::decode_all(zst.as_slice()).expect("decompress tokenizer");
        let tok = Arc::new(Tokenizer::from_json(&raw).expect("load DeepSeek V4.1 Tokenizer"));
        let words = tok.id_bound().div_ceil(32);
        let eng = GrammarEngine::from_tokenizer(&tok, &[DSV41_EOS], words)
            .expect("build DSV41 GrammarEngine from Tokenizer");
        (tok, eng, words)
    });
    (Arc::clone(tok), eng.clone(), *words)
}

fn dsv41_layout(batch: usize, depth: usize, width: usize, words: usize) -> Layout {
    Layout {
        drafts_va: 0x1000_0000,
        mask_va: 0x2000_0000,
        batch,
        depth,
        width,
        words,
    }
}

fn dsml_config(tools: &[&str], allow_parallel: bool) -> ParserConfig {
    let mut cfg = ParserConfig::new(NativeToolFormat::Dsml {
        tag_separator: " ".into(),
    });
    cfg.declared_tools = Some(tools.iter().map(|s| (*s).to_owned()).collect());
    cfg.allow_parallel = allow_parallel;
    cfg.enforce_declared_tools = true;
    cfg
}

fn weather_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "city": { "type": "string", "minLength": 1 },
            "temp_c": { "type": "integer" },
            "unit": { "type": "string", "enum": ["celsius", "fahrenheit"] },
            "alerts": { "type": "array", "items": { "type": "string" } },
            "ok": { "type": "boolean" }
        },
        "required": ["city", "temp_c", "unit", "alerts", "ok"],
        "additionalProperties": false
    })
}

/// Helper: simulate one speculative publish_batch round into a flat host mirror
/// of `packed_grammar_mask` (`batch * width * words` `u32` words) and return
/// total bytes uploaded.
fn publish_batch_into_plane(
    masks: &mut PackedMasks,
    rows: &mut [PublishRow<'_>],
    drafts_by_row: &[Vec<u32>],
    plane: &mut [u32],
) -> usize {
    let layout = masks.state.layout;
    let mut uploaded_bytes = 0usize;
    masks
        .publish_batch_with(
            rows,
            |src, count, out| {
                let row = ((src - layout.drafts_va) as usize) / (layout.depth * 4);
                out.extend_from_slice(&drafts_by_row[row][..count]);
                Ok(())
            },
            |plane_byte_offset, _va, words| {
                let word_off = plane_byte_offset / 4;
                plane[word_off..word_off + words.len()].copy_from_slice(words);
                uploaded_bytes += words.len() * 4;
                Ok(())
            },
            || Ok(()),
        )
        .expect("publish_batch_with succeeds");
    uploaded_bytes
}

/// Extract position `pos` (`0..width`) of `row` from the host mirror `plane`.
fn plane_pos<'a>(plane: &'a [u32], layout: &Layout, row: usize, pos: usize) -> &'a [u32] {
    let stride = layout.width * layout.words;
    let start = row * stride + pos * layout.words;
    &plane[start..start + layout.words]
}

/// Verify a mask row is non-empty (no all-zero mask may ever reach GPU verify,
/// which would fault `_target_scores_compact_kernel` with `CompactValid = False`).
fn assert_non_empty_mask(row: &[u32], label: &str) {
    assert!(
        row.iter().any(|&w| w != 0),
        "{label}: emitted all-zero mask (would fault GPU verifier)"
    );
}

#[test]
fn dsv41_structured_thinking_off_speculative_rollout_and_rollback_validates_schema() {
    let (tok, eng, words) = dsv41_fixture();
    let layout = dsv41_layout(4, 5, 6, words);
    let mut masks = PackedMasks::new(layout, Arc::clone(&tok)).unwrap();
    masks.attach_grammar_engine(eng.clone());
    assert!(masks.grammar_engine().is_some());

    let schema = weather_schema();
    let req = crate::grammar_serve::compile_speculative_grammar(&eng, schema.clone()).unwrap();
    let mut lane = MaskLane::new_structured(req, false, &tok, &[DSV41_EOS], &[]).unwrap();
    assert!(lane.needs_prefill_overlay());
    assert!(!lane.is_unconditionally_unconstrained(6));

    // 1. Prefill first-token mask: `{` allowed, prose / EOS / control tokens forbidden.
    let prefill_row = masks.build_prefill_mask_row(&lane);
    assert_non_empty_mask(&prefill_row, "prefill");
    let target_json =
        r#"{"city":"Zürich \"CH\"","temp_c":12,"unit":"celsius","alerts":["wind"],"ok":true}"#;
    let target_ids = tok.encode(target_json).unwrap();
    let bad_prose = tok.encode("Hello").unwrap()[0];
    assert!(bit_is_set(&prefill_row, target_ids[0]));
    for forbidden in [
        bad_prose,
        DSV41_EOS,
        DSV41_PAD,
        DSV41_THINK_OPEN,
        DSV41_THINK_CLOSE,
        DSV41_DSML,
    ] {
        assert!(
            !bit_is_set(&prefill_row, forbidden),
            "prefill must forbid {forbidden}"
        );
    }

    // 2. Commit token 0 from prefill sample, then drive full speculative
    //    rounds with mix of accepted drafts, rejected drafts (testing in-place
    //    partial rollback), and illegal drafts mid-window (testing AllOnes tail).
    let mut committed = vec![target_ids[0]];
    let mut cursor = 1usize;
    let mut plane = vec![0u32; layout.batch * layout.width * layout.words];
    let mut round = 0usize;

    while cursor < target_ids.len() {
        // Build 5 drafts: on even rounds inject an illegal token at draft 2
        // to exercise mid-window veto + AllOnes tail + partial rollback.
        let mut drafts = Vec::with_capacity(5);
        for d in 0..5 {
            if round.is_multiple_of(2) && d == 2 {
                drafts.push(bad_prose);
            } else if cursor + d < target_ids.len() {
                drafts.push(target_ids[cursor + d]);
            } else {
                drafts.push(DSV41_EOS);
            }
        }
        let mut rows = [PublishRow {
            row: 0,
            limit: 6,
            identity: (0, 1),
            text: &committed,
            lane: Some(&mut lane),
        }];
        publish_batch_into_plane(
            &mut masks,
            &mut rows,
            std::slice::from_ref(&drafts),
            &mut plane,
        );

        // Verify every position 0..6 is non-empty and verify exact acceptance.
        let mut accepted = 0usize;
        for (d, &draft_id) in drafts.iter().enumerate().take(5) {
            let pos_mask = plane_pos(&plane, &layout, 0, d);
            assert_non_empty_mask(pos_mask, "active pos");
            assert!(!bit_is_set(pos_mask, DSV41_PAD));
            assert!(!bit_is_set(pos_mask, DSV41_DSML));
            if bit_is_set(pos_mask, draft_id) {
                if draft_id == DSV41_EOS {
                    // Trailing positions after EOS must be neutral AllOnes.
                    for tail in (d + 1)..6 {
                        assert!(
                            plane_pos(&plane, &layout, 0, tail)
                                .iter()
                                .all(|&w| w == u32::MAX),
                            "tail pos {tail} after EOS must be AllOnes"
                        );
                    }
                    break;
                }
                // Simulate accepting up to 3 drafts (leaving drafts 3..4 rejected
                // to exercise partial rollback on next round's catch_up!).
                if accepted < 3
                    && cursor + accepted < target_ids.len()
                    && draft_id == target_ids[cursor + accepted]
                {
                    committed.push(draft_id);
                    accepted += 1;
                } else {
                    break;
                }
            } else {
                // Forbidden draft at `d`: every trailing position `d+1..6` MUST
                // be neutral AllOnes (never all-zeros!).
                for tail in (d + 1)..6 {
                    assert!(
                        plane_pos(&plane, &layout, 0, tail)
                            .iter()
                            .all(|&w| w == u32::MAX),
                        "tail pos {tail} after forbidden draft {d} must be AllOnes"
                    );
                }
                break;
            }
        }
        // Bonus / resampled token at position `accepted` must allow the next real token!
        if cursor + accepted < target_ids.len() {
            let bonus_mask = plane_pos(&plane, &layout, 0, accepted);
            let next_tok = target_ids[cursor + accepted];
            assert!(
                bit_is_set(bonus_mask, next_tok),
                "round {round} pos {accepted}: next valid JSON token {next_tok} must be allowed"
            );
            committed.push(next_tok);
            cursor += accepted + 1;
        } else {
            cursor += accepted;
        }
        round += 1;
    }

    // 3. After final `}`, EOS MUST be permitted (via active mask or eos_only_mask),
    //    and non-JSON prose must be forbidden.
    let mut rows = [PublishRow {
        row: 0,
        limit: 6,
        identity: (0, 1),
        text: &committed,
        lane: Some(&mut lane),
    }];
    publish_batch_into_plane(&mut masks, &mut rows, &[vec![bad_prose; 5]], &mut plane);
    let end_mask = plane_pos(&plane, &layout, 0, 0);
    assert_non_empty_mask(end_mask, "completion pos0");
    assert!(
        bit_is_set(end_mask, DSV41_EOS),
        "EOS must be allowed at JSON completion"
    );
    assert!(
        !bit_is_set(end_mask, bad_prose),
        "trailing prose must be forbidden after JSON"
    );

    // 4. Verify decoded output parses as exact valid JSON matching schema!
    let decoded = tok.decode_visible(&committed).unwrap();
    let parsed: Value = serde_json::from_str(&decoded).expect("output must be valid JSON");
    assert_eq!(parsed["city"], "Zürich \"CH\"");
    assert_eq!(parsed["temp_c"], 12);
    assert_eq!(parsed["unit"], "celsius");
    assert_eq!(parsed["alerts"], json!(["wind"]));
    assert_eq!(parsed["ok"], true);
}

#[test]
fn dsv41_structured_thinking_on_stops_only_mid_round_close_backtick_and_rollback() {
    let (tok, eng, words) = dsv41_fixture();
    let layout = dsv41_layout(4, 5, 6, words);
    let mut masks = PackedMasks::new(layout, Arc::clone(&tok)).unwrap();
    let schema = json!({
        "type": "object",
        "properties": { "answer": { "type": "integer" } },
        "required": ["answer"],
        "additionalProperties": false
    });
    let req = crate::grammar_serve::compile_speculative_grammar(&eng, schema).unwrap();
    let mut lane = MaskLane::new_structured(req, true, &tok, &[DSV41_EOS], &[]).unwrap();
    assert!(lane.needs_prefill_overlay());

    // 1. Prefill during `<think>` forbids EOS while allowing reasoning tokens.
    let prefill_row = masks.build_prefill_mask_row(&lane);
    let think_ids = tok.encode("Let me calculate 6 * 7 = 42.").unwrap();
    assert!(
        !bit_is_set(&prefill_row, DSV41_EOS),
        "EOS forbidden in <think>"
    );
    assert!(bit_is_set(&prefill_row, think_ids[0]));

    let mut committed = vec![think_ids[0]];
    let mut plane = vec![0u32; layout.batch * layout.width * layout.words];

    // 2. Two consecutive reasoning rounds stay on StopsOnly -> second round uploads 0 bytes!
    let r1_drafts = vec![
        think_ids[1],
        think_ids[2],
        think_ids[3],
        think_ids[4],
        think_ids[5],
    ];
    let mut rows = [PublishRow {
        row: 0,
        limit: 6,
        identity: (0, 1),
        text: &committed,
        lane: Some(&mut lane),
    }];
    let bytes_r1 = publish_batch_into_plane(
        &mut masks,
        &mut rows,
        std::slice::from_ref(&r1_drafts),
        &mut plane,
    );
    assert!(bytes_r1 > 0, "first StopsOnly round initializes row");
    assert!(matches!(
        masks.state.resident[0],
        ResidentRow::Words {
            stops_only: Some((6, _)),
            ..
        }
    ));
    committed.extend_from_slice(&r1_drafts[..3]);

    let mut rows = [PublishRow {
        row: 0,
        limit: 6,
        identity: (0, 1),
        text: &committed,
        lane: Some(&mut lane),
    }];
    let bytes_r2 = publish_batch_into_plane(
        &mut masks,
        &mut rows,
        std::slice::from_ref(&r1_drafts),
        &mut plane,
    );
    assert_eq!(
        bytes_r2, 0,
        "steady-state <think> reasoning must upload 0 bytes"
    );

    // 3. Single-backtick citation guard: emitting `` ` `` blocks added `</think>`
    //    on the very next position so CloseScan can never see an ambiguous citation.
    let bt_id = tok.encode("`").unwrap()[0];
    let space_id = tok.encode(" ").unwrap()[0];
    committed.push(bt_id);
    let mut rows = [PublishRow {
        row: 0,
        limit: 6,
        identity: (0, 1),
        text: &committed,
        lane: Some(&mut lane),
    }];
    publish_batch_into_plane(
        &mut masks,
        &mut rows,
        &[vec![
            DSV41_THINK_CLOSE,
            space_id,
            space_id,
            space_id,
            space_id,
        ]],
        &mut plane,
    );
    assert!(
        !bit_is_set(plane_pos(&plane, &layout, 0, 0), DSV41_THINK_CLOSE),
        "</think> must be blocked immediately after a single backtick"
    );
    // Emit a space to clear trailing_backticks -> `</think>` becomes legal again!
    committed.push(space_id);

    // 4. Mid-round `</think>` -> `\n\n` -> `{"answer":42}` transition in ONE round!
    let json_ids = tok.encode("\n\n{\"answer\":42}").unwrap();
    let transition_drafts = vec![
        think_ids[4],      // pos 0 -> reasoning
        DSV41_THINK_CLOSE, // pos 1 -> closes reasoning!
        json_ids[0],       // pos 2 -> JSON pos 0 (leading `\n\n` or `{`)
        json_ids[1],       // pos 3 -> JSON pos 1
        json_ids[2],       // pos 4 -> JSON pos 2
    ];
    let mut rows = [PublishRow {
        row: 0,
        limit: 6,
        identity: (0, 1),
        text: &committed,
        lane: Some(&mut lane),
    }];
    publish_batch_into_plane(
        &mut masks,
        &mut rows,
        std::slice::from_ref(&transition_drafts),
        &mut plane,
    );
    let bad_prose = tok.encode("prose").unwrap()[0];
    assert!(bit_is_set(
        plane_pos(&plane, &layout, 0, 1),
        DSV41_THINK_CLOSE
    ));
    assert!(
        bit_is_set(plane_pos(&plane, &layout, 0, 2), json_ids[0]),
        "pos 2 right after </think> must accept JSON start"
    );
    assert!(
        !bit_is_set(plane_pos(&plane, &layout, 0, 2), bad_prose),
        "pos 2 right after </think> must forbid non-JSON prose"
    );
    assert!(
        !bit_is_set(plane_pos(&plane, &layout, 0, 2), DSV41_EOS),
        "pos 2 right after </think> must forbid premature EOS"
    );

    // 5. Simulate GPU REJECTING draft 1 (`</think>`) and committing `think_ids[4]` + `think_ids[5]`:
    //    speculative JSON drafts pushed past `</think>` MUST roll back cleanly!
    committed.push(think_ids[4]);
    committed.push(think_ids[5]);
    // Now actually commit `</think>` and the full JSON!
    committed.push(DSV41_THINK_CLOSE);
    for &id in &json_ids {
        let mut rows = [PublishRow {
            row: 0,
            limit: 2,
            identity: (0, 1),
            text: &committed,
            lane: Some(&mut lane),
        }];
        publish_batch_into_plane(&mut masks, &mut rows, &[vec![id]], &mut plane);
        assert!(
            bit_is_set(plane_pos(&plane, &layout, 0, 0), id),
            "post-rollback JSON token {id} must be allowed"
        );
        committed.push(id);
    }

    // Verify serving's reasoning splitter produces exact valid JSON answer!
    let full_text = tok.decode_visible(&committed).unwrap();
    let close = ember_core::reasoning::reasoning_close(&full_text).expect("close marker found");
    let answer = full_text[close.end()..].trim_start_matches('\n');
    let parsed: Value = serde_json::from_str(answer).expect("split answer must be valid JSON");
    assert_eq!(parsed, json!({ "answer": 42 }));
}

#[test]
fn dsv41_combined_tools_and_response_format_disjoint_choice_tool_and_json_branches() {
    let (tok, eng, words) = dsv41_fixture();
    let layout = dsv41_layout(4, 5, 6, words);
    let mut masks = PackedMasks::new(layout, Arc::clone(&tok)).unwrap();
    let schema = json!({
        "type": "object",
        "properties": { "result": { "type": "string" } },
        "required": ["result"],
        "additionalProperties": false
    });
    let cfg = dsml_config(&["lookup"], false);

    let lt_id = tok.encode("<").unwrap()[0];
    let bad_prose = tok.encode("Sure").unwrap()[0];
    let bad_html = tok.encode("html").unwrap()[0];
    let json_ids = tok.encode("{\"result\":\"done\"}").unwrap();
    let ws_id = tok.encode("\n").unwrap()[0];

    // --- Branch A: `tool_choice: auto` latches JSON directly (thinking=off) ---
    let req_a = crate::grammar_serve::compile_speculative_grammar(&eng, schema.clone()).unwrap();
    let mut lane_json =
        MaskLane::new_tools_or_structured(&cfg, req_a, false, &tok, &[DSV41_EOS], &[]).unwrap();
    let choice_row = masks.build_prefill_mask_row(&lane_json);
    assert!(
        bit_is_set(&choice_row, lt_id),
        "choice must allow `<` for DSML"
    );
    assert!(
        bit_is_set(&choice_row, json_ids[0]),
        "choice must allow `{{` for JSON"
    );
    assert!(
        bit_is_set(&choice_row, ws_id),
        "choice must allow leading whitespace"
    );
    assert!(
        !bit_is_set(&choice_row, bad_prose),
        "choice must forbid unconstrained prose"
    );
    assert!(
        !bit_is_set(&choice_row, DSV41_EOS),
        "choice must forbid empty EOS"
    );

    let mut committed = vec![ws_id, json_ids[0]];
    let mut plane = vec![0u32; layout.batch * layout.width * layout.words];
    for &id in &json_ids[1..] {
        let mut rows = [PublishRow {
            row: 0,
            limit: 2,
            identity: (0, 1),
            text: &committed,
            lane: Some(&mut lane_json),
        }];
        publish_batch_into_plane(&mut masks, &mut rows, &[vec![id]], &mut plane);
        let m = plane_pos(&plane, &layout, 0, 0);
        assert!(bit_is_set(m, id), "JSON branch must allow {id}");
        assert!(
            !bit_is_set(m, DSV41_DSML),
            "JSON branch must forbid DSML marker"
        );
        committed.push(id);
    }
    let decoded = tok.decode_visible(&committed).unwrap();
    assert_eq!(
        serde_json::from_str::<Value>(&decoded).unwrap(),
        json!({ "result": "done" })
    );

    // --- Branch B: `tool_choice: auto` latches DSML tool call (thinking=on) ---
    let req_b = crate::grammar_serve::compile_speculative_grammar(&eng, schema.clone()).unwrap();
    let mut lane_tool =
        MaskLane::new_tools_or_structured(&cfg, req_b, true, &tok, &[DSV41_EOS], &[]).unwrap();
    let mut c_tool = vec![
        tok.encode("Need lookup.").unwrap()[0],
        DSV41_THINK_CLOSE,
        lt_id,
    ];

    // Right after `<`, ONLY the added `｜DSML｜` token is allowed (`<html` / `<prose` / EOS vetoed!).
    let mut rows = [PublishRow {
        row: 1,
        limit: 4,
        identity: (1, 1),
        text: &c_tool,
        lane: Some(&mut lane_tool),
    }];
    let calls_rest = tok.encode(" calls>").unwrap();
    let mut opener_drafts = vec![DSV41_DSML];
    opener_drafts.extend_from_slice(&calls_rest);
    while opener_drafts.len() < 3 {
        opener_drafts.push(ws_id);
    }
    publish_batch_into_plane(
        &mut masks,
        &mut rows,
        &[vec![], opener_drafts[..3].to_vec()],
        &mut plane,
    );
    let after_lt = plane_pos(&plane, &layout, 1, 0);
    assert!(
        bit_is_set(after_lt, DSV41_DSML),
        "after `<` must allow added ｜DSML｜"
    );
    assert!(
        !bit_is_set(after_lt, bad_html),
        "after `<` must veto `<html`"
    );
    assert!(
        !bit_is_set(after_lt, bad_prose),
        "after `<` must veto `<Sure`"
    );
    assert!(!bit_is_set(after_lt, DSV41_EOS), "after `<` must veto EOS");

    // Complete full DSML tool call block and verify post-call prose is forbidden!
    let dsml_call = "<｜DSML｜ calls><｜DSML｜ invoke name=\"lookup\"><｜DSML｜ parameter name=\"q\" string=\"true\">hi</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>";
    let dsml_ranges: Vec<std::ops::Range<usize>> = dsml_call
        .match_indices("｜DSML｜")
        .map(|(start, s)| start..start + s.len())
        .collect();
    let dsml_ids = tok.encode_prompt(dsml_call, &dsml_ranges).unwrap();
    // Skip the leading `<` already pushed in `c_tool`.
    assert_eq!(dsml_ids[0], lt_id);
    assert_eq!(dsml_ids[1], DSV41_DSML);
    for &id in &dsml_ids[1..] {
        let mut rows = [PublishRow {
            row: 1,
            limit: 2,
            identity: (1, 1),
            text: &c_tool,
            lane: Some(&mut lane_tool),
        }];
        publish_batch_into_plane(&mut masks, &mut rows, &[vec![], vec![id]], &mut plane);
        assert!(
            bit_is_set(plane_pos(&plane, &layout, 1, 0), id),
            "DSML tool call token {id} ({:?}) after {:?} must be allowed",
            tok.token_bytes_slice(id)
                .map(|b| String::from_utf8_lossy(b).into_owned()),
            tok.decode_visible(&c_tool).unwrap_or_default(),
        );
        c_tool.push(id);
    }
    // After `</｜DSML｜ calls>` with `allow_parallel = false`: EOS + ws allowed, prose & `<` forbidden!
    let mut rows = [PublishRow {
        row: 1,
        limit: 2,
        identity: (1, 1),
        text: &c_tool,
        lane: Some(&mut lane_tool),
    }];
    publish_batch_into_plane(
        &mut masks,
        &mut rows,
        &[vec![], vec![DSV41_EOS]],
        &mut plane,
    );
    let post_call = plane_pos(&plane, &layout, 1, 0);
    assert!(bit_is_set(post_call, DSV41_EOS), "post-call must allow EOS");
    assert!(
        bit_is_set(post_call, ws_id),
        "post-call must allow whitespace"
    );
    assert!(
        !bit_is_set(post_call, bad_prose),
        "post-call must forbid trailing prose"
    );
    assert!(
        !bit_is_set(post_call, lt_id),
        "post-call with parallel=false must forbid second `<`"
    );

    // --- Branch C: `allow_parallel = true` allows second `<` post-call while still forbidding prose ---
    let par_cfg = dsml_config(&["lookup"], true);
    let req_p = crate::grammar_serve::compile_speculative_grammar(&eng, schema.clone()).unwrap();
    let mut lane_par =
        MaskLane::new_tools_or_structured(&par_cfg, req_p, false, &tok, &[DSV41_EOS], &[]).unwrap();
    let mut c_par = dsml_ids.clone();
    let mut rows = [PublishRow {
        row: 0,
        limit: 2,
        identity: (0, 2),
        text: &c_par,
        lane: Some(&mut lane_par),
    }];
    publish_batch_into_plane(&mut masks, &mut rows, &[vec![DSV41_EOS]], &mut plane);
    let post_par = plane_pos(&plane, &layout, 0, 0);
    assert!(
        bit_is_set(post_par, DSV41_EOS),
        "parallel post-call must allow EOS"
    );
    assert!(
        bit_is_set(post_par, lt_id),
        "parallel post-call must allow second `<`"
    );
    assert!(
        !bit_is_set(post_par, bad_prose),
        "parallel post-call must still forbid prose"
    );
    // And starting a second parallel call via `<` locks straight back into DSML opener!
    c_par.push(lt_id);
    let mut rows = [PublishRow {
        row: 0,
        limit: 2,
        identity: (0, 2),
        text: &c_par,
        lane: Some(&mut lane_par),
    }];
    publish_batch_into_plane(&mut masks, &mut rows, &[vec![DSV41_DSML]], &mut plane);
    let par_after_lt = plane_pos(&plane, &layout, 0, 0);
    assert!(
        bit_is_set(par_after_lt, DSV41_DSML),
        "second parallel `<` must allow ｜DSML｜"
    );
    assert!(
        !bit_is_set(par_after_lt, bad_html),
        "second parallel `<` must veto `<html`"
    );

    // --- `tool_choice: required` routes straight to pure DSML ---
    let mut req_cfg = dsml_config(&["lookup"], true);
    req_cfg.require_call = true;
    let req_c = crate::grammar_serve::compile_speculative_grammar(&eng, schema).unwrap();
    let lane_req =
        MaskLane::new_tools_or_structured(&req_cfg, req_c, false, &tok, &[DSV41_EOS], &[]).unwrap();
    assert!(
        !lane_req.is_structured(),
        "required tool_choice delegates to pure DSML"
    );
}

#[test]
fn dsv41_narrow_tp4_shared_snapshot_matches_wide_bit_for_bit_and_width_one_works() {
    let (tok, eng, words) = dsv41_fixture();
    let layout = dsv41_layout(8, 5, 6, words);
    let mut wide_masks = PackedMasks::new(layout, Arc::clone(&tok)).unwrap();
    let mut rank_masks: Vec<PackedMasks> = (0..4)
        .map(|_| PackedMasks::new(layout, Arc::clone(&tok)).unwrap())
        .collect();

    let schema = weather_schema();
    let sample = r#"{"city":"Basel","temp_c":9,"unit":"celsius","alerts":[],"ok":false}"#;
    let sample_ids = tok.encode(sample).unwrap();
    let committed = sample_ids[..4].to_vec();
    let drafts = sample_ids[4..9].to_vec();

    let req_w = crate::grammar_serve::compile_speculative_grammar(&eng, schema.clone()).unwrap();
    let mut wide_lane = MaskLane::new_structured(req_w, false, &tok, &[DSV41_EOS], &[]).unwrap();
    let req_n = crate::grammar_serve::compile_speculative_grammar(&eng, schema).unwrap();
    let mut narrow_owner = MaskLane::new_structured(req_n, false, &tok, &[DSV41_EOS], &[]).unwrap();

    // Publish on Wide (in-place `&mut MaskLane`)
    let mut wide_plane = vec![0u32; layout.batch * layout.width * layout.words];
    let mut rows = [PublishRow {
        row: 0,
        limit: 6,
        identity: (0, 1),
        text: &committed,
        lane: Some(&mut wide_lane),
    }];
    publish_batch_into_plane(
        &mut wide_masks,
        &mut rows,
        std::slice::from_ref(&drafts),
        &mut wide_plane,
    );

    // Snapshot once from owner and publish identically on all 4 TP4 ranks (`Arc<MaskLane>`)
    let snap = rank_masks[0]
        .narrow_snapshot(0, 1, &committed, &mut narrow_owner)
        .unwrap()
        .expect("active narrow snapshot");
    let cohort = [NarrowCohortSlot {
        narrow_slot: 0,
        owner_rank: 0,
        lane_id: 1,
        desired_tokens: 6,
        width_one: false,
        mask: Some(Arc::clone(&snap)),
    }];

    for (r, rm) in rank_masks.iter_mut().enumerate() {
        let mut r_plane = vec![0u32; layout.batch * layout.width * layout.words];
        rm.state
            .publish_narrow_with(
                &cohort,
                1,
                6,
                |_, count, out| {
                    out.extend_from_slice(&drafts[..count]);
                    Ok(())
                },
                |off, _, w| {
                    r_plane[off / 4..off / 4 + w.len()].copy_from_slice(w);
                    Ok(())
                },
            )
            .unwrap();
        let stride = layout.width * layout.words;
        assert_eq!(
            &r_plane[..stride],
            &wide_plane[..stride],
            "TP4 narrow rank {r} must match Wide in-place masks bit-for-bit"
        );
    }

    // Width-1 row helper matches pos 0 of the speculative mask bit-for-bit!
    let svocab = cached_structured_vocab(&tok);
    let mut w1_row = vec![0u32; words];
    let w1_res = narrow_owner
        .fill_width_one_row(&wide_masks.state.vocabulary, &svocab, &mut w1_row, words)
        .unwrap();
    assert_eq!(w1_res, ember_core::tool_parser::DraftMaskRows::Written);
    assert_eq!(w1_row.as_slice(), plane_pos(&wide_plane, &layout, 0, 0));
}

#[test]
fn dsv41_c256_mixed_batch_parallel_matches_serial_bit_for_bit_zero_corruption() {
    let (tok, eng, words) = dsv41_fixture();
    let batch = 256usize;
    let layout = dsv41_layout(batch, 5, 6, words);
    let mut par_masks = PackedMasks::new(layout, Arc::clone(&tok)).unwrap();
    let mut seq_masks = PackedMasks::new(layout, Arc::clone(&tok)).unwrap();
    seq_masks.state.mask_worker_limit = Some(1);

    let schema_obj = json!({ "type": "object" });
    let schema_weather = weather_schema();
    let cfg = dsml_config(&["search", "calc"], true);
    let sample_weather = tok
        .encode(r#"{"city":"Geneva","temp_c":15,"unit":"celsius","alerts":[],"ok":true}"#)
        .unwrap();
    let sample_obj = tok.encode(r#"{"key":"value","n":7}"#).unwrap();
    let think_sample = tok
        .encode("Thinking carefully about the schema and every required field.")
        .unwrap();
    let bad_tok = tok.encode("INVALID").unwrap()[0];

    // Populate 256 mixed lanes:
    // - mod 5 == 0: unconstrained normal chat lane
    // - mod 5 == 1: json_schema thinking=off (active JSON)
    // - mod 5 == 2: json_schema thinking=on (in <think> StopsOnly)
    // - mod 5 == 3: json_object thinking=off
    // - mod 5 == 4: combined tools + response_format (Choose / DSML / JSON)
    let make_lanes = || -> (Vec<Option<Box<MaskLane>>>, Vec<Vec<u32>>, Vec<Vec<u32>>) {
        let mut lanes = Vec::with_capacity(batch);
        let mut texts = Vec::with_capacity(batch);
        let mut drafts = Vec::with_capacity(batch);
        for i in 0..batch {
            match i % 5 {
                0 => {
                    lanes.push(None);
                    texts.push(vec![think_sample[0]]);
                    drafts.push(vec![think_sample[1]; 5]);
                }
                1 => {
                    let req = crate::grammar_serve::compile_speculative_grammar(
                        &eng,
                        schema_weather.clone(),
                    )
                    .unwrap();
                    lanes.push(Some(
                        MaskLane::new_structured(req, false, &tok, &[DSV41_EOS], &[]).unwrap(),
                    ));
                    let c = (i % 4) + 1;
                    texts.push(sample_weather[..c].to_vec());
                    let mut d = Vec::with_capacity(5);
                    for k in 0..5 {
                        d.push(if k == 3 && i % 2 == 0 {
                            bad_tok
                        } else {
                            *sample_weather.get(c + k).unwrap_or(&DSV41_EOS)
                        });
                    }
                    drafts.push(d);
                }
                2 => {
                    let req = crate::grammar_serve::compile_speculative_grammar(
                        &eng,
                        schema_weather.clone(),
                    )
                    .unwrap();
                    lanes.push(Some(
                        MaskLane::new_structured(req, true, &tok, &[DSV41_EOS], &[]).unwrap(),
                    ));
                    texts.push(think_sample[..2].to_vec());
                    drafts.push(vec![
                        think_sample[2],
                        think_sample[3],
                        think_sample[4],
                        think_sample[5],
                        think_sample[6],
                    ]);
                }
                3 => {
                    let req =
                        crate::grammar_serve::compile_speculative_grammar(&eng, schema_obj.clone())
                            .unwrap();
                    lanes.push(Some(
                        MaskLane::new_structured(req, false, &tok, &[DSV41_EOS], &[]).unwrap(),
                    ));
                    texts.push(sample_obj[..2].to_vec());
                    drafts.push(vec![
                        sample_obj[2],
                        sample_obj[3],
                        sample_obj[4],
                        sample_obj[5],
                        sample_obj[6],
                    ]);
                }
                _ => {
                    let req =
                        crate::grammar_serve::compile_speculative_grammar(&eng, schema_obj.clone())
                            .unwrap();
                    lanes.push(Some(
                        MaskLane::new_tools_or_structured(
                            &cfg,
                            req,
                            false,
                            &tok,
                            &[DSV41_EOS],
                            &[],
                        )
                        .unwrap(),
                    ));
                    texts.push(Vec::new());
                    drafts.push(vec![
                        sample_obj[0],
                        sample_obj[1],
                        sample_obj[2],
                        sample_obj[3],
                        sample_obj[4],
                    ]);
                }
            }
        }
        (lanes, texts, drafts)
    };

    let (mut par_lanes, par_texts, drafts) = make_lanes();
    let (mut seq_lanes, seq_texts, _) = make_lanes();

    let mut par_plane = vec![0u32; batch * layout.width * layout.words];
    let mut seq_plane = vec![0u32; batch * layout.width * layout.words];

    let mut par_rows: Vec<PublishRow<'_>> = par_lanes
        .iter_mut()
        .enumerate()
        .map(|(i, lane)| PublishRow {
            row: i,
            limit: 6,
            identity: (i as i64, 1),
            text: &par_texts[i],
            lane: lane.as_deref_mut(),
        })
        .collect();
    publish_batch_into_plane(&mut par_masks, &mut par_rows, &drafts, &mut par_plane);

    let mut seq_rows: Vec<PublishRow<'_>> = seq_lanes
        .iter_mut()
        .enumerate()
        .map(|(i, lane)| PublishRow {
            row: i,
            limit: 6,
            identity: (i as i64, 1),
            text: &seq_texts[i],
            lane: lane.as_deref_mut(),
        })
        .collect();
    publish_batch_into_plane(&mut seq_masks, &mut seq_rows, &drafts, &mut seq_plane);

    assert_eq!(
        par_plane, seq_plane,
        "C256 parallel MaskWorkerPool plane must match serial plane bit-for-bit across all 256 mixed lanes"
    );
    // Spot-check every row has non-empty masks at all 6 positions and unconstrained rows are AllOnes.
    for row in 0..batch {
        for pos in 0..6 {
            let slice = plane_pos(&par_plane, &layout, row, pos);
            assert_non_empty_mask(slice, "c256 row");
            if row % 5 == 0 {
                assert!(
                    slice.iter().all(|&w| w == u32::MAX),
                    "unconstrained row {row} must be AllOnes"
                );
            }
        }
    }
}

#[test]
fn speculative_structured_output_refusal_and_advertisement_gates_and_unsatisfiable_schema() {
    // Legacy signatures remain completely unchanged.
    assert!(grammar_request_refusal(true, true, Speculation::On).is_some());
    assert!(grammar_request_refusal(true, true, Speculation::Only).is_some());
    assert!(!advertises_structured_output(true, true, true));

    // Speculative packed grammar opens Speculation::On and Speculation::Only under --contract.
    assert!(grammar_request_refusal_for(true, false, true, Speculation::On).is_none());
    assert!(grammar_request_refusal_for(true, false, true, Speculation::Only).is_none());
    // Still refused without --contract or when speculation is Off without dense grammar.
    assert!(grammar_request_refusal_for(false, false, true, Speculation::Only).is_some());
    assert!(grammar_request_refusal_for(true, false, true, Speculation::Off).is_some());

    // Advertisement matches capability gate.
    assert!(advertises_structured_output_with_packed(
        true, true, false, true
    ));
    assert!(!advertises_structured_output_with_packed(
        false, true, false, true
    ));
    assert!(!advertises_structured_output_with_packed(
        true, true, false, false
    ));
    assert!(advertises_structured_output_with_packed(
        true, false, true, false
    ));

    // Unsatisfiable schema refused with typed 400 GrammarRefusal at admission.
    let (_tok, eng, _words) = dsv41_fixture();
    let err = crate::grammar_serve::compile_speculative_grammar(
        &eng,
        json!({ "type": "string", "minLength": 5, "maxLength": 2 }),
    )
    .err()
    .expect("contradictory length bounds must be refused at admission");
    assert_eq!(err.status(), "400 Bad Request");
}

#[test]
fn chat_input_and_admission_wire_speculative_response_format_and_tools_combination() {
    use crate::mtp_serve::SpecSampler;
    use crate::serve::chat::{chat_input_with, ChatInput};
    use crate::serve::tests::{mtp_seam_catalog, pair, replay_serving};
    use crate::serve::{AdmissionAttempt, RefusalReply};
    use std::sync::atomic::AtomicBool;

    let (tok, eng, words) = dsv41_fixture();
    let mut serving = replay_serving(false, &[], false);
    serving.tokenizer = Arc::clone(&tok);
    serving.eos = vec![DSV41_EOS];
    serving.chat = crate::chat_frontend::ChatFrontend::select(
        None,
        "<｜Assistant｜>",
        Some(ember_core::dsml::BUILTIN_ENCODER_ASSET),
    );
    serving.mtp = true;
    serving.allow_ignore_eos = true;
    serving.mtp_catalog = Some(mtp_seam_catalog().with_sampler(SpecSampler::GatheredLogits));
    let layout = dsv41_layout(4, 5, 6, words);
    let mut pm = PackedMasks::new(layout, Arc::clone(&tok)).unwrap();
    pm.attach_grammar_engine(eng);
    serving.packed_masks = Some(pm);

    // 1. Pure response_format (json_schema) admits via both Serving and off-rank BatchPrepEnv.
    let rf_req = json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "Return weather JSON"}],
        "max_tokens": 32,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "weather",
                "schema": weather_schema()
            }
        }
    });
    let env = serving.batch_prep_env(Arc::new(AtomicBool::new(false)));
    for input in [
        chat_input_with(&serving, &tok, &rf_req, "/v1/chat/completions").unwrap(),
        chat_input_with(&env, &tok, &rf_req, "/v1/chat/completions").unwrap(),
    ] {
        let ChatInput {
            grammar,
            packed_grammar,
            native,
            ..
        } = input;
        assert!(
            grammar.is_none(),
            "speculative path must not create dense GrammarLane"
        );
        assert!(
            packed_grammar.is_some(),
            "speculative path must compile GrammarRequest"
        );
        assert!(native.is_none());
    }

    // 2. Full admission produces a `Live` with `packed_mask` set and `native == None`.
    let rf_body = serde_json::to_vec(&rf_req).unwrap();
    let (conn, _client) = pair();
    let admitted = serving
        .admit_one_attempt(
            conn.stream,
            "POST",
            "/v1/chat/completions",
            &rf_body,
            "",
            0,
            &mut [],
            RefusalReply::Deferred,
            true,
            false,
            None,
        )
        .unwrap();
    let AdmissionAttempt::Lane(mut lane) = admitted else {
        panic!("speculative response_format request must admit");
    };
    assert!(lane.native.is_none());
    assert!(lane.grammar.is_none());
    assert!(lane.needs_packed_mask());
    assert!(lane.packed_mask().unwrap().is_structured());
    assert!(lane.packed_mask().unwrap().needs_prefill_overlay());
    // Structured-output lanes require MTP prefill (never dense packed prefill),
    // and once staged with `mtp_prefill` stay eligible for `terminal_packed_prefill`.
    let rep = crate::contract_stage::Report {
        graph: "terminal_prefill64".to_string(),
        bytes: 0,
        skipped: Vec::new(),
        sample: true,
        pending_input: false,
        prompt_start: 0,
        prompt_end: lane.ids.len().max(1),
        frame: 0,
        sequence: 1,
        boundary: None,
    };
    if lane.mtp_prefill.is_none() {
        assert!(
            !crate::serve::packed_prefill::lane_report_packable_fields(&lane, &rep),
            "packed-mask lane without mtp_prefill must not enter dense packed prefill"
        );
        lane.mtp_prefill = Some(Box::new(crate::serve::MtpPrefillState {
            frame: ember_core::Frame {
                writes: Vec::new(),
                host: Vec::new(),
                launch_streams: Vec::new(),
                launches: 1,
                unresolved: Vec::new(),
            },
            local_launches: Default::default(),
            reports: Vec::new(),
            next: 0,
            last_prefill: 0,
            resume: lane.resume,
            slot: lane.slot,
            state_slot: lane.state_slot,
            execution_rows: 8,
            prompt_len: lane.ids.len(),
            budget: lane.budget,
            eos: lane.eos,
            host_stop: false,
            cache_boundary: 0,
            admission: None,
            first_token: -1,
            engram_rows: vec![0],
            prearmed: None,
            whole_ladder: true,
            cohort: 4,
            hit_refused: false,
            refusal: None,
            media: false,
            published: None,
            page_table_window_len: 0,
            virtual_transfers: Default::default(),
        }));
    }
    assert!(
        crate::serve::packed_prefill::lane_report_packable_fields(&lane, &rep),
        "speculative response_format lane with mtp_prefill must stay packable into terminal_packed_prefill"
    );

    // 3. Combined `tools` + `response_format` admits on DSML speculative packed-grammar boot.
    let combo_req = json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "Check Zurich weather or answer in JSON"}],
        "max_tokens": 32,
        "tools": [{
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Look up weather",
                "parameters": {
                    "type": "object",
                    "properties": { "city": { "type": "string" } },
                    "required": ["city"]
                }
            }
        }],
        "tool_choice": "auto",
        "response_format": { "type": "json_object" }
    });
    let combo_body = serde_json::to_vec(&combo_req).unwrap();
    let (conn2, _client2) = pair();
    let combo_admitted = serving
        .admit_one_attempt(
            conn2.stream,
            "POST",
            "/v1/chat/completions",
            &combo_body,
            "",
            0,
            &mut [],
            RefusalReply::Deferred,
            true,
            false,
            None,
        )
        .unwrap();
    let AdmissionAttempt::Lane(combo_lane) = combo_admitted else {
        panic!("combined tools + response_format must admit on DSML packed-grammar boot");
    };
    assert!(combo_lane.native.is_some());
    assert!(
        combo_lane.packed_mask.is_none(),
        "combined mask lives on native.mask"
    );
    assert!(combo_lane.needs_packed_mask());
    assert!(combo_lane.packed_mask().unwrap().is_structured());

    // 4. Contrasting refusals: stop, ignore_eos, min_tokens, logprobs are all refused with 400.
    for (label, extra_k, extra_v) in [
        ("stop", "stop", json!(["}"])),
        ("ignore_eos", "ignore_eos", json!(true)),
        ("min_tokens", "min_tokens", json!(4)),
        ("logprobs", "logprobs", json!(true)),
    ] {
        let mut bad = rf_req.clone();
        bad[extra_k] = extra_v;
        assert!(
            chat_input_with(&serving, &tok, &bad, "/v1/chat/completions").is_err(),
            "speculative response_format must refuse {label}"
        );
    }

    // 5. Without attached packed grammar engine, both response_format and tools+response_format fail closed.
    serving.packed_masks = Some(PackedMasks::new(layout, Arc::clone(&tok)).unwrap());
    assert!(chat_input_with(&serving, &tok, &rf_req, "/v1/chat/completions").is_err());
    assert!(chat_input_with(&serving, &tok, &combo_req, "/v1/chat/completions").is_err());
}

#[test]
#[ignore = "CPU release benchmark for C1..C1024 speculative response_format midpoint latency (--release -- --ignored --nocapture)"]
fn bench_dsv41_speculative_response_format_midpoint_c1_to_c1024() {
    use std::time::Instant;

    let (tok, eng, words) = dsv41_fixture();
    let schema = weather_schema();
    let sample = r#"{"city":"Zurich","temp_c":18,"unit":"celsius","alerts":["sunny","breeze","clear"],"ok":true}"#;
    let sample_ids = tok.encode(sample).unwrap();

    for &(label, lanes_per_rank, workers) in &[
        ("C1 (narrow 1/rank)", 1usize, 1usize),
        ("C8 (narrow 8/rank)", 8, 4),
        ("C32 (wide 8/rank)", 8, 4),
        ("C256 (wide 64/rank)", 64, 4),
        ("C1024 (wide 256/rank)", 256, 4),
    ] {
        let layout = dsv41_layout(lanes_per_rank, 5, 6, words);
        let mut masks = PackedMasks::new(layout, Arc::clone(&tok)).unwrap();
        masks.state.mask_worker_limit = Some(workers);
        let mut lanes: Vec<Box<MaskLane>> = (0..lanes_per_rank)
            .map(|_| {
                let req = crate::grammar_serve::compile_speculative_grammar(&eng, schema.clone())
                    .unwrap();
                MaskLane::new_structured(req, false, &tok, &[DSV41_EOS], &[]).unwrap()
            })
            .collect();
        let mut plane = vec![0u32; lanes_per_rank * layout.width * layout.words];
        let mut cursors: Vec<usize> = (0..lanes_per_rank)
            .map(|i| 1 + (i % (sample_ids.len().saturating_sub(12).max(1))))
            .collect();
        let mut texts: Vec<Vec<u32>> = cursors.iter().map(|&c| sample_ids[..c].to_vec()).collect();

        // Warmup round + 10 measured steady-state rounds (4/5 drafts accepted + 1 bonus/round).
        let mut steady_ms = Vec::new();
        let mut steady_bytes = 0usize;
        for round in 0..11 {
            // Phase-1 GPU shadow: catch up all lanes & precompute pos 0 while GPU proposes.
            let t_shadow = Instant::now();
            for (i, lane) in lanes.iter_mut().enumerate() {
                masks.catch_up_lane((i as i64, 1), &texts[i], lane).unwrap();
            }
            let shadow_ms = t_shadow.elapsed().as_secs_f64() * 1e3;

            let drafts: Vec<Vec<u32>> = cursors
                .iter()
                .map(|&c| {
                    (0..5)
                        .map(|k| *sample_ids.get(c + k).unwrap_or(&DSV41_EOS))
                        .collect()
                })
                .collect();
            let t_mid = Instant::now();
            let mut rows: Vec<PublishRow<'_>> = lanes
                .iter_mut()
                .enumerate()
                .map(|(i, lane)| PublishRow {
                    row: i,
                    limit: 6,
                    identity: (i as i64, 1),
                    text: &texts[i],
                    lane: Some(lane.as_mut()),
                })
                .collect();
            let bytes = publish_batch_into_plane(&mut masks, &mut rows, &drafts, &mut plane);
            let mid_ms = t_mid.elapsed().as_secs_f64() * 1e3;

            if round > 0 {
                steady_ms.push((shadow_ms, mid_ms));
                steady_bytes += bytes;
            }
            // Advance 4 accepted drafts (wrap around for steady multi-round bench).
            for i in 0..lanes_per_rank {
                if cursors[i] + 5 < sample_ids.len() {
                    texts[i].extend_from_slice(&sample_ids[cursors[i]..cursors[i] + 4]);
                    cursors[i] += 4;
                } else {
                    // Reset lane to fresh schema for next round
                    let req =
                        crate::grammar_serve::compile_speculative_grammar(&eng, schema.clone())
                            .unwrap();
                    lanes[i] =
                        MaskLane::new_structured(req, false, &tok, &[DSV41_EOS], &[]).unwrap();
                    cursors[i] = 1;
                    texts[i] = sample_ids[..1].to_vec();
                }
            }
        }
        let avg_shadow = steady_ms.iter().map(|x| x.0).sum::<f64>() / steady_ms.len() as f64;
        let avg_mid = steady_ms.iter().map(|x| x.1).sum::<f64>() / steady_ms.len() as f64;
        let avg_kib = (steady_bytes as f64 / steady_ms.len() as f64) / 1024.0;
        println!(
            "[bench] {label:<24} workers={workers} shadow={avg_shadow:.2}ms midpoint={avg_mid:.2}ms upload={avg_kib:.1}KiB/round"
        );
    }
}
