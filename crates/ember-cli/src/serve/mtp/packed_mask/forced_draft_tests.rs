//! CPU verification tests for zero-cost grammar-forced speculative drafting
//! and forced-byte mask acceleration on the real DeepSeek V4.1 129k tokenizer.

use std::sync::{Arc, OnceLock};

use ember_core::grammar::{GrammarEngine, GrammarMaskWrite};
use ember_core::tool_parser::{NativeToolFormat, ParserConfig};
use ember_core::Tokenizer;
use serde_json::{json, Value};

use super::super::{Layout, MaskLane, PackedMasks};
use super::{bit_is_set, cached_structured_vocab, ForcedDraftExtension};

const DSV41_EOS: u32 = 1;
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

fn patch_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "file_path": { "type": "string", "minLength": 1 },
            "patch_operation": { "type": "string", "enum": ["replace", "insert", "delete"] },
            "line_number": { "type": "integer" },
            "verified": { "type": "boolean" }
        },
        "required": ["file_path", "patch_operation", "line_number", "verified"],
        "additionalProperties": false
    })
}

fn dsml_config(tools: &[&str]) -> ParserConfig {
    let mut cfg = ParserConfig::new(NativeToolFormat::Dsml {
        tag_separator: " ".into(),
    });
    cfg.declared_tools = Some(tools.iter().map(|s| (*s).to_owned()).collect());
    cfg.allow_parallel = true;
    cfg.enforce_declared_tools = true;
    cfg
}

fn publish_row_with_ext_into_plane(
    masks: &mut PackedMasks,
    row: usize,
    limit: usize,
    max_ext: usize,
    identity: (i64, i64),
    text: &[u32],
    lane: &mut MaskLane,
    prop_drafts: &[u32],
    plane: &mut [u32],
) -> (ForcedDraftExtension, usize) {
    let layout = masks.state.layout;
    let mut uploaded_bytes = 0usize;
    let ext = masks
        .publish_with_forced_ext_for_test(
            row,
            limit,
            max_ext,
            identity,
            text,
            Some(lane),
            |_src, count, out| {
                out.extend_from_slice(&prop_drafts[..count]);
                Ok(())
            },
            |va, words| {
                let off = usize::try_from(va - layout.mask_va).expect("valid mask offset") / 4;
                plane[off..off + words.len()].copy_from_slice(words);
                uploaded_bytes += words.len() * 4;
                Ok(())
            },
        )
        .expect("publish_with_forced_ext_for_test");
    (ext, uploaded_bytes)
}

#[test]
fn forced_draft_tokens_extract_schema_keys_and_delimiters_on_dsv41() {
    let (tok, eng, words) = dsv41_fixture();
    let mut req = eng.request(patch_schema()).expect("compile patch schema");

    // Position 0: strict `forced_bytes` stops at `{` due to optional JSON whitespace,
    // while `forced_structural_bytes` bridges optional whitespace across all
    // deterministic structural delimiters to extract `{"file_path":"`!
    assert_eq!(
        std::str::from_utf8(&req.forced_bytes().unwrap()).unwrap(),
        "{"
    );
    let forced0 = req
        .forced_structural_bytes(&tok, 64)
        .expect("forced_structural_bytes at pos 0");
    assert_eq!(
        std::str::from_utf8(&forced0).unwrap(),
        "{\"file_path\":\"",
        "initial required JSON key + opening quote must be forced across optional whitespace"
    );
    let (drafts0, bytes0) = req
        .forced_draft_tokens(&tok, 12, &[DSV41_EOS])
        .expect("forced_draft_tokens at pos 0");
    assert_eq!(bytes0, "{\"file_path\":\"".len());
    assert!(
        drafts0.len() >= 2,
        "expected multi-token forced draft for `{{\"file_path\":\"`, got {drafts0:?}"
    );
    let mut mask_buf = vec![0u32; words];
    for &id in &drafts0 {
        assert_eq!(
            req.write_mask_into(&mut mask_buf).unwrap(),
            GrammarMaskWrite::Tokens
        );
        assert!(
            bit_is_set(&mask_buf, id),
            "every forced draft token {id} must be permitted by write_mask_into"
        );
        req.consume(id).expect("consume forced draft");
    }

    // Now inside free string value of `file_path`: nothing should be forced.
    assert!(
        req.forced_structural_bytes(&tok, 64).unwrap().is_empty(),
        "free string value must not claim forced bytes"
    );
    assert!(req
        .forced_draft_tokens(&tok, 12, &[DSV41_EOS])
        .unwrap()
        .0
        .is_empty());

    // Consume `"src/lib.rs"` closing quote to enter forced `,"patch_operation":"`.
    let value_and_quote = tok.encode("src/lib.rs\"").expect("encode value+quote");
    for &id in &value_and_quote {
        req.consume(id).expect("consume file_path value");
    }
    let forced1 = req
        .forced_structural_bytes(&tok, 64)
        .expect("forced_structural_bytes after file_path");
    assert_eq!(
        std::str::from_utf8(&forced1).unwrap(),
        ",\"patch_operation\":\"",
        "next required key + delimiter must be forced"
    );
    let (capped, _) = req
        .forced_draft_tokens(&tok, 2, &[DSV41_EOS])
        .expect("capped forced_draft_tokens");
    assert_eq!(capped.len(), 2, "max_tokens cap must be respected strictly");

    // Verify rollback clears lookahead and restores earlier forced bytes cleanly.
    let (before_rb, _) = req
        .forced_draft_tokens(&tok, 12, &[DSV41_EOS])
        .expect("full forced_draft_tokens");
    assert!(before_rb.len() >= 3);
    for &id in &before_rb[..2] {
        req.consume(id).unwrap();
    }
    req.rollback(2).expect("rollback forced tokens");
    assert_eq!(
        req.forced_draft_tokens(&tok, 12, &[DSV41_EOS]).unwrap().0,
        before_rb,
        "rollback must restore identical forced draft sequence"
    );
}

#[test]
fn packed_masks_publish_with_forced_extension_stages_d_plus_e_masks_and_reuses_spec_tokens() {
    let (tok, eng, words) = dsv41_fixture();
    let layout = dsv41_layout(2, 3, 16, words);
    let mut masks = PackedMasks::new(layout, Arc::clone(&tok)).expect("PackedMasks");
    let mut plane = vec![0u32; layout.batch * layout.width * layout.words];

    let req = eng.request(patch_schema()).expect("compile patch schema");
    let mut lane = MaskLane::new_structured(req, false, &tok, &[DSV41_EOS], &[])
        .expect("build structured MaskLane");

    // Commit opening `{"file_path":"` and start of value `"src/main"`.
    let committed = tok
        .encode("{\"file_path\":\"src/main")
        .expect("encode prefix");
    // Phase-1 DSpark proposes 3 drafts finishing the string: `.rs` + `"` + `,`
    let prop_drafts = tok.encode(".rs\",").expect("encode prop_drafts");
    assert!(!prop_drafts.is_empty() && prop_drafts.len() <= layout.depth);
    let prop_limit = prop_drafts.len() + 1;

    // Publish with `max_ext = 12`: after `.rs",`, `llguidance` forces `"patch_operation":"`!
    let (ext, uploaded_bytes) = publish_row_with_ext_into_plane(
        &mut masks,
        0,
        prop_limit,
        12,
        (7, 1),
        &committed,
        &mut lane,
        &prop_drafts,
        &mut plane,
    );
    assert!(uploaded_bytes > 0);
    assert!(
        ext.forced_bytes_len >= "\"patch_operation\":\"".len(),
        "expected forced bytes for patch_operation key, got {}",
        ext.forced_bytes_len
    );
    assert!(
        ext.len() >= 3,
        "expected >= 3 forced extension tokens after prop_drafts, got {:?}",
        ext.tokens
    );

    // Every single position `0 .. (prop_drafts.len() + ext.len())` must allow
    // the exact staged token in the uploaded GPU mask mirror!
    let all_drafts: Vec<u32> = prop_drafts
        .iter()
        .copied()
        .chain(ext.tokens.iter().copied())
        .collect();
    for (pos, &tok_id) in all_drafts.iter().enumerate() {
        let row_slice = &plane[pos * words..(pos + 1) * words];
        assert!(
            bit_is_set(row_slice, tok_id),
            "uploaded GPU mask at pos {pos} must allow staged token {tok_id}"
        );
    }
    // Bonus position `D + E` must allow enum starter `"replace"`!
    let bonus_pos = all_drafts.len();
    let replace_first = tok.encode("replace").unwrap()[0];
    let bonus_row = &plane[bonus_pos * words..(bonus_pos + 1) * words];
    assert!(
        bit_is_set(bonus_row, replace_first),
        "bonus position {bonus_pos} after forced extension must allow enum value"
    );
    // Tail beyond `D + E + 1` must be neutralized to `u32::MAX`.
    let tail_start = (bonus_pos + 1) * words;
    assert!(
        plane[tail_start..layout.width * words]
            .iter()
            .all(|&w| w == u32::MAX),
        "unreachable mask rows beyond D+1+E must stay neutral u32::MAX"
    );

    // Simulate full GPU acceptance of ALL `D + E` tokens plus `replace` bonus token,
    // then run next round (proving in-place `spec_tokens` reuse + fresh forced tail)!
    let mut committed2 = committed.clone();
    committed2.extend_from_slice(&all_drafts);
    let enum_tail = tok.encode("replace\"").unwrap();
    committed2.push(enum_tail[0]);
    let prop2 = if enum_tail.len() > 1 {
        enum_tail[1..].to_vec()
    } else {
        tok.encode(",").unwrap()
    };
    let prop2_limit = prop2.len() + 1;
    let (ext2, _) = publish_row_with_ext_into_plane(
        &mut masks,
        0,
        prop2_limit,
        12,
        (7, 1),
        &committed2,
        &mut lane,
        &prop2,
        &mut plane,
    );
    assert!(
        !ext2.is_empty(),
        "next round after accepting forced drafts must produce fresh forced tokens for line_number"
    );

    // Simulate partial rejection rollback on an independent lane `(8, 1)`:
    // round 1 stages `prop_drafts + forced_ext`, then round 2 commits only 1 of
    // those `D+E` tokens, confirming `spec_tokens` rollback recovers cleanly.
    let req_partial = eng.request(patch_schema()).expect("compile patch schema");
    let mut lane_partial = MaskLane::new_structured(req_partial, false, &tok, &[DSV41_EOS], &[])
        .expect("build partial-rollback MaskLane");
    let (ext_p1, _) = publish_row_with_ext_into_plane(
        &mut masks,
        1,
        prop_limit,
        12,
        (8, 1),
        &committed,
        &mut lane_partial,
        &prop_drafts,
        &mut plane,
    );
    assert!(!ext_p1.is_empty());
    let mut committed_partial = committed.clone();
    committed_partial.push(prop_drafts[0]);
    let (ext_retry, _) = publish_row_with_ext_into_plane(
        &mut masks,
        1,
        1,
        12,
        (8, 1),
        &committed_partial,
        &mut lane_partial,
        &[],
        &mut plane,
    );
    // Mid-string `"src/main."` is still unforced; zero panic or drift after rollback.
    assert!(ext_retry.is_empty());
}

#[test]
fn tools_or_structured_forces_json_after_think_transition_and_stays_silent_in_dsml() {
    let (tok, eng, words) = dsv41_fixture();
    let svocab = cached_structured_vocab(&tok);
    let vocab = ember_core::tool_parser::DsmlMaskVocabulary::new(Arc::clone(&tok));
    let cfg = dsml_config(&["edit_file"]);

    let req = eng.request(patch_schema()).expect("compile patch schema");
    let mut lane = MaskLane::new_tools_or_structured(&cfg, req, true, &tok, &[DSV41_EOS], &[])
        .expect("tools+structured lane");

    // 1. Inside `<think>`: forced extension stays empty (zero-upload StopsOnly fast path).
    let think_drafts = tok.encode("analyzing code").unwrap();
    let d_think = &think_drafts[..think_drafts.len().min(3)];
    let mut out = vec![u32::MAX; 16 * words];
    let (_rows, ext_think) = lane
        .prepare_draft_masks_with_forced_ext_inplace(
            &vocab, &tok, &svocab, d_think, 12, &mut out, words,
        )
        .expect("reasoning masks");
    assert!(ext_think.is_empty());

    // 2. Mid-round transition `</think>` -> `{`: immediately drafts forced `"file_path":"`!
    let open_brace = tok.encode("{").unwrap()[0];
    let transition_drafts = [DSV41_THINK_CLOSE, open_brace];
    let (_rows, ext_trans) = lane
        .prepare_draft_masks_with_forced_ext_inplace(
            &vocab,
            &tok,
            &svocab,
            &transition_drafts,
            12,
            &mut out,
            words,
        )
        .expect("think->json transition with forced ext");
    assert!(
        !ext_trans.is_empty(),
        "mid-round `</think>{{` transition must immediately emit forced JSON key drafts"
    );
    assert!(ext_trans.forced_bytes_len >= "\"file_path\":\"".len());

    // 3. Branching into DSML `<｜DSML｜` stays silent on JSON forced drafting.
    let lt_tok = tok.encode("<").unwrap()[0];
    let dsml_drafts = [DSV41_THINK_CLOSE, lt_tok, DSV41_DSML];
    let (_rows, ext_dsml) = lane
        .prepare_draft_masks_with_forced_ext_inplace(
            &vocab,
            &tok,
            &svocab,
            &dsml_drafts,
            12,
            &mut out,
            words,
        )
        .expect("think->dsml transition");
    assert!(ext_dsml.is_empty());
}

#[test]
fn narrow_shared_forced_extension_matches_wide_inplace_bit_for_bit() {
    let (tok, eng, words) = dsv41_fixture();
    let svocab = cached_structured_vocab(&tok);
    let vocab = ember_core::tool_parser::DsmlMaskVocabulary::new(Arc::clone(&tok));

    let req_wide = eng.request(patch_schema()).expect("wide req");
    let req_narrow = eng.request(patch_schema()).expect("narrow req");
    let mut lane_wide = MaskLane::new_structured(req_wide, false, &tok, &[DSV41_EOS], &[]).unwrap();
    let mut lane_narrow =
        MaskLane::new_structured(req_narrow, false, &tok, &[DSV41_EOS], &[]).unwrap();

    let committed = tok.encode("{\"file_path\":\"a.rs").unwrap();
    lane_wide
        .catch_up(&vocab, &tok, (1, 1), &committed)
        .unwrap();
    lane_narrow
        .catch_up(&vocab, &tok, (1, 1), &committed)
        .unwrap();

    let prop_drafts = tok.encode("\"").unwrap();
    let mut out_wide = vec![u32::MAX; 16 * words];
    let mut out_narrow = vec![u32::MAX; 16 * words];

    let (rows_wide, ext_wide) = lane_wide
        .prepare_draft_masks_with_forced_ext_inplace(
            &vocab,
            &tok,
            &svocab,
            &prop_drafts,
            12,
            &mut out_wide,
            words,
        )
        .unwrap();
    let (rows_narrow, ext_narrow) = lane_narrow
        .prepare_draft_masks_with_forced_ext_shared(
            &vocab,
            &tok,
            &svocab,
            &prop_drafts,
            12,
            &mut out_narrow,
            words,
        )
        .unwrap();

    assert_eq!(rows_wide, rows_narrow);
    assert_eq!(ext_wide, ext_narrow);
    assert!(!ext_wide.is_empty());
    let active_words = (prop_drafts.len() + 1 + ext_wide.len()) * words;
    assert_eq!(
        &out_wide[..active_words],
        &out_narrow[..active_words],
        "Narrow TP4 shared forced-extension masks must match Wide DP4-EP4 bit-for-bit"
    );
}

#[test]
fn space_only_and_non_ascii_string_patterns_never_falsely_force_closing_quote() {
    let (tok, eng, words) = dsv41_fixture();

    // 1. `"pattern": "^[ ]*$"` allows `' '` (0x20) and `"` inside the JSON string,
    //    but NOT raw `\t`/`\n`/`\r` (forbidden inside strings by RFC 8259 §7).
    //    `forced_structural_bytes` MUST NOT falsely draft `"` as forced!
    let space_schema = json!({
        "type": "object",
        "properties": { "pad": { "type": "string", "pattern": "^[ ]*$" } },
        "required": ["pad"],
        "additionalProperties": false
    });
    let mut req_space = eng.request(space_schema).expect("space pattern schema");
    for id in tok.encode("{\"pad\":\"").unwrap() {
        req_space.consume(id).expect("consume prefix");
    }
    let mut mask = vec![0u32; words];
    assert_eq!(
        req_space.write_mask_into(&mut mask).unwrap(),
        GrammarMaskWrite::Tokens
    );
    assert!(
        req_space
            .forced_structural_bytes_with_mask(&tok, 32, Some(&mask))
            .unwrap()
            .is_empty(),
        "string allowing spaces must never falsely force closing quote"
    );

    // 2. Non-ASCII UTF-8 string pattern (`^[é]*$`) allows UTF-8 bytes >= 0x80 and `"`.
    //    Scanning all 256 single-byte tokens catches the UTF-8 lead byte and stays silent!
    let utf8_schema = json!({
        "type": "object",
        "properties": { "accent": { "type": "string", "pattern": "^[\u{00e9}]*$" } },
        "required": ["accent"],
        "additionalProperties": false
    });
    let mut req_utf8 = eng.request(utf8_schema).expect("utf8 pattern schema");
    for id in tok.encode("{\"accent\":\"").unwrap() {
        req_utf8.consume(id).expect("consume prefix");
    }
    assert_eq!(
        req_utf8.write_mask_into(&mut mask).unwrap(),
        GrammarMaskWrite::Tokens
    );
    assert!(
        req_utf8
            .forced_structural_bytes_with_mask(&tok, 32, Some(&mask))
            .unwrap()
            .is_empty(),
        "non-ASCII UTF-8 string must never falsely force closing quote"
    );

    // 3. Reusing already-computed `initial_mask` matches uncached `None` bit-for-bit on forced keys.
    let mut req_key = eng.request(patch_schema()).expect("patch schema");
    for id in tok.encode("{").unwrap() {
        req_key.consume(id).unwrap();
    }
    assert_eq!(
        req_key.write_mask_into(&mut mask).unwrap(),
        GrammarMaskWrite::Tokens
    );
    let with_mask = req_key
        .forced_draft_tokens_with_mask(&tok, 12, &[DSV41_EOS], Some(&mask))
        .unwrap();
    let without_mask = req_key.forced_draft_tokens(&tok, 12, &[DSV41_EOS]).unwrap();
    assert_eq!(with_mask, without_mask);
    assert!(!with_mask.0.is_empty());
}

#[test]
fn dsv41_parallel_batch_forced_draft_extraction_matches_serial_bit_for_bit() {
    use super::super::PublishRow;

    let (tok, eng, words) = dsv41_fixture();
    let batch = 8usize; // >= PARALLEL_MASK_MIN_LANES (4), exercises MaskWorkerPool!
    let depth = 5usize;
    let width = 16usize;
    let max_ext = 10usize;
    let layout = dsv41_layout(batch, depth, width, words);

    let prefix_strs = [
        "{",
        "{\"file_path\":\"src/main.rs\"",
        "{\"file_path\":\"a.rs\",\"patch_operation\":\"replace\"",
        "{\"file_path\":\"b.rs\",\"patch_operation\":\"insert\",\"line_number\":42",
        "{",
        "{\"file_path\":\"c.rs\"",
        "{\"file_path\":\"d.rs\",\"patch_operation\":\"delete\"",
        "{\"file_path\":\"e.rs\",\"patch_operation\":\"replace\",\"line_number\":7",
    ];
    let mut texts: Vec<Vec<u32>> = Vec::with_capacity(batch);
    let mut drafts_by_row: Vec<Vec<u32>> = Vec::with_capacity(batch);
    let mut lanes_serial: Vec<MaskLane> = Vec::with_capacity(batch);
    let mut lanes_batch: Vec<MaskLane> = Vec::with_capacity(batch);

    for prefix in &prefix_strs {
        let text = tok.encode(prefix).expect("encode prefix");
        let mut req_probe = eng.request(patch_schema()).expect("probe schema");
        for &id in &text {
            req_probe.consume(id).expect("consume prefix");
        }
        // Build 5 valid draft tokens (forced prefix padded with valid next token if needed).
        let (mut forced, _) = req_probe
            .forced_draft_tokens(&tok, depth, &[DSV41_EOS])
            .expect("probe drafts");
        let mut mask_buf = vec![0u32; words];
        while forced.len() < depth {
            req_probe.write_mask_into(&mut mask_buf).unwrap();
            let next_tok = (0..tok.id_bound() as u32)
                .find(|&id| bit_is_set(&mask_buf, id) && id != DSV41_EOS)
                .expect("legal next token");
            req_probe.consume(next_tok).unwrap();
            forced.push(next_tok);
        }
        forced.truncate(depth);

        let lane_s = MaskLane::new_structured(
            eng.request(patch_schema()).expect("serial schema"),
            false,
            &tok,
            &[DSV41_EOS],
            &[],
        )
        .expect("serial structured lane");
        let lane_b = MaskLane::new_structured(
            eng.request(patch_schema()).expect("batch schema"),
            false,
            &tok,
            &[DSV41_EOS],
            &[],
        )
        .expect("batch structured lane");
        texts.push(text);
        drafts_by_row.push(forced);
        lanes_serial.push(*lane_s);
        lanes_batch.push(*lane_b);
    }

    // 1. Serial ground truth: publish each row one-by-one with max_ext = 10.
    let mut masks_serial = PackedMasks::new(layout, Arc::clone(&tok)).unwrap();
    let stride = width * words;
    let mut plane_serial = vec![u32::MAX; batch * stride];
    let mut expected_exts = Vec::with_capacity(batch);
    for row in 0..batch {
        let (ext, _) = publish_row_with_ext_into_plane(
            &mut masks_serial,
            row,
            depth + 1,
            max_ext,
            (row as i64, 1),
            &texts[row],
            &mut lanes_serial[row],
            &drafts_by_row[row],
            &mut plane_serial,
        );
        expected_exts.push(ext);
    }

    // 2. Parallel batch path (`publish_batch_with_forced_ext_for_test` across 8 active lanes).
    let mut masks_batch = PackedMasks::new(layout, Arc::clone(&tok)).unwrap();
    let mut plane_batch = vec![u32::MAX; batch * stride];
    let max_ext_by_row = vec![max_ext; batch];
    let mut batch_exts = vec![ForcedDraftExtension::default(); batch];
    let mut flushed = false;
    {
        let mut publish_rows: Vec<PublishRow<'_>> = lanes_batch
            .iter_mut()
            .enumerate()
            .map(|(row, lane)| PublishRow {
                row,
                limit: depth + 1,
                identity: (row as i64, 1),
                text: &texts[row],
                lane: Some(lane),
            })
            .collect();
        masks_batch
            .publish_batch_with_forced_ext_for_test(
                &mut publish_rows,
                &max_ext_by_row,
                &mut batch_exts,
                |src, count, out| {
                    let row = ((src - layout.drafts_va) as usize) / (depth * 4);
                    out.extend_from_slice(&drafts_by_row[row][..count]);
                    Ok(())
                },
                |byte_off, _va, src_words| {
                    let word_off = byte_off / 4;
                    plane_batch[word_off..word_off + src_words.len()].copy_from_slice(src_words);
                    Ok(())
                },
                || {
                    flushed = true;
                    Ok(())
                },
            )
            .expect("parallel batch forced publish");
    }

    assert!(flushed, "parallel batch must flush changed mask spans");
    assert_eq!(
        batch_exts, expected_exts,
        "parallel MaskWorkerPool forced extensions must match serial ground truth bit-for-bit"
    );
    assert!(
        batch_exts.iter().any(|ext| !ext.is_empty()),
        "patch_schema prefixes must yield non-empty deterministic forced draft extensions"
    );
    assert_eq!(
        plane_batch, plane_serial,
        "parallel MaskWorkerPool 129k-bit GPU mask plane must match serial ground truth bit-for-bit"
    );
}

#[test]
fn inline_forced_tokens_handles_inline_capacity_heap_spill_and_clear() {
    use super::{InlineForcedTokens, INLINE_FORCED_TOKENS};

    let mut toks = InlineForcedTokens::default();
    assert!(toks.is_empty());
    assert_eq!(toks.len(), 0);
    assert_eq!(toks.as_slice(), &[0u32; 0][..]);
    assert!(matches!(toks, InlineForcedTokens::Inline { .. }));

    for i in 0..INLINE_FORCED_TOKENS {
        toks.push(100 + i as u32);
    }
    assert_eq!(toks.len(), INLINE_FORCED_TOKENS);
    assert!(matches!(toks, InlineForcedTokens::Inline { .. }));
    let expected_inline: Vec<u32> = (0..INLINE_FORCED_TOKENS).map(|i| 100 + i as u32).collect();
    assert_eq!(&*toks, expected_inline.as_slice());

    // Pushing past INLINE_FORCED_TOKENS spills cleanly to Heap without losing prefix.
    for i in INLINE_FORCED_TOKENS..INLINE_FORCED_TOKENS + 6 {
        toks.push(100 + i as u32);
    }
    assert!(matches!(toks, InlineForcedTokens::Heap(_)));
    assert_eq!(toks.len(), INLINE_FORCED_TOKENS + 6);
    let expected_spilled: Vec<u32> = (0..INLINE_FORCED_TOKENS + 6)
        .map(|i| 100 + i as u32)
        .collect();
    assert_eq!(toks.as_slice(), expected_spilled.as_slice());
    assert_eq!(format!("{toks:?}"), format!("{expected_spilled:?}"));

    // Clearing a spilled buffer compares equal to a default empty inline buffer.
    toks.clear();
    assert!(toks.is_empty());
    assert_eq!(toks, InlineForcedTokens::default());
}
