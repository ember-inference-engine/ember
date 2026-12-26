use super::*;

/// A minimal ByteLevel tokenizer.json — the shape llguidance reads and the
/// shape Qwen packages carry — small enough to reason about bit-for-bit.
/// Vocab: ids 0..8 are the pieces `a`,`b`,`c`,`ab`,`ba`,`{"`,`"`,`:``,`}` and
/// id 9 is the special end token.
const TOKENIZER: &str = r#"{
    "decoder": {"type": "ByteLevel"},
    "model": {"vocab": {
        "a": 0, "b": 1, "c": 2, "ab": 3, "ba": 4,
        "{": 5, "\"": 6, ":": 7, "}": 8
    }},
    "added_tokens": [{"id": 9, "content": "<|end|>", "special": true}]
}"#;

fn engine() -> GrammarEngine {
    GrammarEngine::from_tokenizer_json(TOKENIZER.as_bytes(), 9, 1).expect("fixture engine")
}

/// The one row a request must be offered; `Complete` here is a test failure,
/// not a value.
fn row(req: &mut GrammarRequest) -> Vec<u32> {
    match req.step().expect("a mask step") {
        GrammarStep::Tokens(row) => row,
        GrammarStep::Complete => panic!("the grammar completed where a row was expected"),
    }
}

#[test]
fn pack_vob_matches_iter_set_entries_across_widths_and_padding() {
    fn ref_pack(vob: &toktrie::SimpleVob, pad_words: usize) -> Vec<u32> {
        let words = vob.len().div_ceil(32);
        let mut row = vec![0u32; words];
        vob.iter_set_entries(|t| {
            if let Some(word) = row.get_mut(t / 32) {
                *word |= 1u32 << (t % 32);
            }
        });
        row.resize(pad_words, 0);
        row
    }

    for len in [0usize, 1, 7, 31, 32, 33, 63, 64, 65, 255, 1025] {
        for all_ones in [false, true] {
            let mut vob = if all_ones {
                toktrie::SimpleVob::alloc_ones(len)
            } else {
                toktrie::SimpleVob::alloc(len)
            };
            if !all_ones {
                for idx in (0..len).step_by(3) {
                    vob.set(idx, true);
                }
                if len > 0 {
                    vob.set(len - 1, true);
                }
            }
            let min_words = len.div_ceil(32);
            for pad in [min_words, min_words + 3] {
                let expected = ref_pack(&vob, pad);
                let got = pack_vob(vob.clone(), pad);
                assert_eq!(got, expected, "len={len} all_ones={all_ones} pad={pad}");
            }
        }
    }
}

#[test]
fn the_mask_row_width_is_the_declared_one_not_the_tokenizer_s() {
    // The declared row is the authority (R1): the model can carry ids the
    // tokenizer.json does not list, so the engine takes the package's
    // declared word count and pads, never derives and claim self-consistency.
    let e = GrammarEngine::from_tokenizer_json(TOKENIZER.as_bytes(), 9, 2)
        .expect("a wider declared row is legal");
    assert_eq!(e.vocab_size(), 10);
    assert_eq!(
        e.mask_words(),
        2,
        "the declared width wins over ceil(10/32)=1"
    );
    // A declared row narrower than the tokenizer vocabulary is refused: a
    // token outside the row could not be constrained.
    assert!(
        GrammarEngine::from_tokenizer_json(TOKENIZER.as_bytes(), 9, 0).is_err(),
        "engine vocab (1 word) wider than the declared row (0 words) is refused"
    );
}

#[test]
fn rows_pad_to_the_declared_width_with_unknown_ids_masked_off() {
    let e = GrammarEngine::from_tokenizer_json(TOKENIZER.as_bytes(), 9, 2)
        .expect("engine with a two-word declared row");
    let mut req = e
        .request(serde_json::json!({"enum": ["c"]}))
        .expect("schema compiles");
    assert_eq!(
        row(&mut req),
        vec![1 << 6, 0],
        "engine word 0 carries the mask; the padded second word is zero - ids the engine does not know stay forbidden"
    );
}

/// An object schema whose only key is "a" makes the first allowed token `{`
/// and nothing else: the mask row is exactly bit 5.
#[test]
fn a_json_object_schema_masks_to_its_opening_brace() {
    let e = engine();
    let mut req = e
        .request(serde_json::json!({
            "type": "object",
            "properties": {"a": {"type": "string"}},
            "required": ["a"],
            "additionalProperties": false
        }))
        .expect("schema compiles");
    assert_eq!(row(&mut req), vec![1 << 5], "only `{{` may open the object");
}

/// Advancing with the chosen token narrows the grammar: after `{`, only a
/// property name may follow, so the free-text letters are masked off.
#[test]
fn consuming_the_opening_brace_narrows_to_property_names() {
    let e = engine();
    let mut req = e
        .request(serde_json::json!({
            "type": "object",
            "properties": {"ab": {"type": "number"}},
            "required": ["ab"],
            "additionalProperties": false
        }))
        .expect("schema compiles");
    req.consume(5).expect("`{` consumed");
    // Only `"` (6) can start the property name; ids 0-5 and 7-9 masked off.
    assert_eq!(
        row(&mut req),
        vec![1 << 6],
        "property names are quoted: only `\"` follows"
    );
    req.consume(6).expect("`\"` consumed");
    // The property is `ab`: `a` (0) or the piece `ab` (3) may be written.
    assert_eq!(
        row(&mut req),
        vec![(1 << 0) | (1 << 3)],
        "only `a` or the piece `ab`"
    );
}

/// A schema narrower than a full word still packs one row. An enum's value
/// is a JSON string, so the mask opens with the quote token, then the
/// spelling, then the closing quote - the engine quoting is part of what
/// makes the mask correct, not a wrapper added outside it.
#[test]
fn packing_matches_the_packed_word_layout() {
    let e = engine();
    let mut req = e
        .request(serde_json::json!({"enum": ["c"]}))
        .expect("enum schema");
    assert_eq!(row(&mut req), vec![1 << 6], "the string opens with `\"`");
    req.consume(6).expect("quote consumed");
    assert_eq!(row(&mut req), vec![1 << 2], "then the spelling `c`");
    req.consume(2).expect("`c` consumed");
    assert_eq!(row(&mut req), vec![1 << 6], "then the closing `\"`");
    req.consume(6).expect("closing quote consumed");
    assert!(req.is_accepting(), "the grammar is complete");
    // The enum has no extension after the closing quote, so completion is
    // reported directly - there is no further row to sample from.
    assert_eq!(req.step().unwrap(), GrammarStep::Complete);
}

/// A completed grammar reports completion, not an error: the serve loop must
/// end the lane with `stop`, never a 500 (matrix A10).
///
/// The reachable path is `check_stop` (called by `consume` and `step`), which
/// turns "accepting and cannot advance" into a stop. `step`'s
/// `Err(NoExtensionBias)` arm is defence in depth for a parser state
/// `check_stop` did not classify; the next test reaches the dependency's
/// error directly and documents that condition. Built with llguidance's
/// no-eos sentinel, which no production constructor can produce.
#[test]
fn a_completed_grammar_reports_completion_not_an_error() {
    let e = GrammarEngine::from_token_bytes(
        token_bytes(TOKENIZER.as_bytes()).expect("fixture tokenizer"),
        &[],
        Vec::new(),
        1,
    )
    .expect("an engine with no eos");
    let mut req = e
        .request(serde_json::json!({"enum": ["c"]}))
        .expect("enum schema");
    req.consume(6).unwrap();
    req.consume(2).unwrap();
    req.consume(6).unwrap();
    assert!(
        req.is_accepting(),
        "the enum is complete after the closing quote"
    );
    assert_eq!(
        req.step().unwrap(),
        GrammarStep::Complete,
        "a completed grammar is completion, not a 500"
    );
    assert!(req.is_complete());
    assert_eq!(
        req.step().unwrap(),
        GrammarStep::Complete,
        "completion is idempotent: a serve loop may ask again"
    );
    assert!(
        req.consume(2).is_err(),
        "a complete grammar accepts no token"
    );
}

/// The dependency's exhaustion signal, reached without `check_stop`: with no
/// eos to force, computing a mask at a grammar's end returns `Err` with
/// `StopReason::NoExtensionBias`. This is what `step`'s error arm guards; it
/// is a backstop because the public `consume` path runs `check_stop` first
/// and completes before a mask is computed.
#[test]
fn the_parser_reports_exhaustion_as_no_extension_bias() {
    let e = GrammarEngine::from_token_bytes(
        token_bytes(TOKENIZER.as_bytes()).expect("fixture tokenizer"),
        &[],
        Vec::new(),
        1,
    )
    .expect("an engine with no eos");
    let mut req = e
        .request(serde_json::json!({"enum": ["c"]}))
        .expect("enum schema");
    // Advance the raw parser: `consume` would run `check_stop` and stop first.
    for token in [6u32, 2, 6] {
        req.parser.consume_token(token).expect("a grammar byte");
    }
    assert!(req.parser.is_accepting(), "the enum is complete");
    req.parser
        .compute_mask()
        .expect_err("nothing can extend the grammar");
    assert_eq!(
        req.parser.stop_reason(),
        StopReason::NoExtensionBias,
        "the dependency's exhaustion signal is NoExtensionBias"
    );
    assert_eq!(
        req.step().unwrap(),
        GrammarStep::Complete,
        "step classifies that state as completion"
    );
}

/// The native API has no eos range guard, so an out-of-range id is refused
/// here instead of panicking inside llguidance or force-allowing a bit the
/// sampler cannot emit (review finding on EOS bounds; upstream C API does
/// the same).
#[test]
fn an_out_of_range_eos_is_refused_before_it_reaches_the_engine() {
    for eos in [10u32, u32::MAX] {
        let err = GrammarEngine::from_tokenizer_json(TOKENIZER.as_bytes(), eos, 1)
            .err()
            .expect("an eos outside the vocabulary is refused");
        assert!(
            format!("{err:#}").contains("outside the tokenizer vocabulary"),
            "the refusal names the bounds: {err:#}"
        );
    }
}

/// A package's stop set becomes the engine's eos set: every declared id
/// inside the tokenizer vocabulary is force-allowed at accepting states that
/// can still advance, and an id in the tokenizer gap is reported, never
/// truncated into range.
#[test]
fn a_package_stop_set_wires_in_range_ids_and_names_the_gap_ids() {
    // 10 is outside this fixture's 10-id vocabulary; 9 and 8 are inside.
    let e = GrammarEngine::from_package(TOKENIZER.as_bytes(), &[10, 9, 8], 1)
        .expect("the in-range stop ids are enough to build the engine");
    assert_eq!(e.vocab_size(), 10);
    assert_eq!(e.eos_ids(), &[9, 8], "declaration order, gap id dropped");
    assert_eq!(
        e.skipped_stop_ids(),
        &[10],
        "the gap id is named, not hidden"
    );
    // A number is accepting after `1` and can still advance, so this is the
    // state where the sampler chooses between continuing and a stop id.
    let e = GrammarEngine::from_package(NUMBER.as_bytes(), &[9, 8], 1)
        .expect("number tokenizer engine");
    let mut req = e
        .request(serde_json::json!({"type": "number"}))
        .expect("number schema");
    req.consume(0).expect("`1` consumed");
    assert!(req.is_accepting(), "`1` is a complete number");
    let mask = row(&mut req);
    assert_eq!(
        mask[0] & ((1 << 9) | (1 << 8)),
        (1 << 9) | (1 << 8),
        "every wired stop id may end an accepting grammar: {mask:?}"
    );
    req.consume(9)
        .expect("the first wired stop id ends the request");
    assert!(req.is_complete());
    assert_eq!(req.step().unwrap(), GrammarStep::Complete);
    // A package whose whole stop set lies in the gap cannot terminate a
    // grammar through the sampler: refused, not silently unconstrained.
    let err = GrammarEngine::from_package(TOKENIZER.as_bytes(), &[10, 11], 1)
        .err()
        .expect("no representable stop id");
    assert!(
        format!("{err:#}").contains("none of them is inside"),
        "the refusal explains the gap: {err:#}"
    );
}

/// What one mask step costs on the package tokenizer, using the nearest
/// grammar the engine can build today: the tool schema as JSON Schema.
///
/// This is the stand-in for the DSML frame grammar, not that grammar. The
/// frame has no runtime grammar; the JSON tool path does, and both spend
/// the per-step budget in llguidance's vocabulary mask. The measurement is
/// printed for `docs/tool-frame-constraint.md`; it asserts only that the
/// path runs and offers a token.
#[test]
fn a_tool_schema_mask_step_costs_what_the_note_reports() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/deepseek-recipe/tokenizer.json.zst");
    let Ok(compressed) = std::fs::read(&path) else {
        eprintln!("skipping mask cost: {} is absent", path.display());
        return;
    };
    let json = zstd::decode_all(std::io::Cursor::new(compressed)).expect("zstd");
    // The recipe export declares added control tokens whose text is not
    // ByteLevel; llguidance's token-bytes reader is the vocabulary reader,
    // so drop the added block for this CPU timing. Ids 0..127999 and the
    // merge table are unchanged, which is the part a mask traverses.
    let mut value: serde_json::Value = serde_json::from_slice(&json).expect("tokenizer json");
    value
        .as_object_mut()
        .expect("object")
        .insert("added_tokens".into(), serde_json::json!([]));
    let model = value.get_mut("model").expect("model");
    let vocab = model
        .get_mut("vocab")
        .expect("vocab")
        .as_object_mut()
        .expect("map");
    let old = std::mem::take(vocab);
    for (token, id) in old {
        if token.contains('\u{ff5c}') {
            vocab.insert(format!("z{id}"), id);
        } else {
            vocab.insert(token, id);
        }
    }
    let json = serde_json::to_vec(&value).expect("serialize");
    let engine = GrammarEngine::from_tokenizer_json(&json, 1, 8192).expect("engine");
    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "stage": {"type": "string", "enum": ["current"]},
            "headline": {
                "type": "object",
                "properties": {
                    "field": {"enum": ["passed", "failed"]},
                    "agg": {"enum": ["last"]}
                },
                "required": ["field"]
            },
            "summary": {"type": "string"}
        },
        "required": ["stage"]
    });
    let mut samples = Vec::new();
    for _ in 0..16 {
        let mut request = engine.request(schema.clone()).expect("request");
        for _ in 0..64 {
            let started = std::time::Instant::now();
            let step = request.step().expect("mask");
            samples.push(started.elapsed().as_nanos());
            let GrammarStep::Tokens(row) = step else {
                break;
            };
            let Some((word, value)) = row.iter().enumerate().find(|(_, word)| **word != 0) else {
                panic!("the mask offered no token");
            };
            let token = word as u32 * 32 + value.trailing_zeros();
            if request.consume(token).is_err() {
                break;
            }
            if request.is_complete() {
                break;
            }
        }
    }
    assert!(!samples.is_empty(), "the mask path ran at least once");
    samples.sort_unstable();
    let mean = samples.iter().sum::<u128>() / samples.len() as u128;
    let p50 = samples[samples.len() / 2];
    let p95 = samples[samples.len() * 95 / 100];
    eprintln!(
        "mask step over {} tokens: mean {} ns, p50 {} ns, p95 {} ns",
        engine.vocab_size(),
        mean,
        p50,
        p95
    );
}

/// A number tokenizer with the pieces `1`,`2`,`3`,`.`,`e`,`+`,`-`,`}` and id
/// 8 filler, plus the special stop at 9: a number is accepting after `1` and
/// can still advance, which is the state where an eos is offered.
const NUMBER: &str = r#"{
    "decoder": {"type": "ByteLevel"},
    "model": {"vocab": {
        "1": 0, "2": 1, "3": 2, ".": 3, "e": 4, "+": 5, "-": 6, "}": 7, "a": 8
    }},
    "added_tokens": [{"id": 9, "content": "<|end|>", "special": true}]
}"#;

#[test]
fn fast_token_bytes_matches_llguidance_and_shares_tp4_engine() {
    // 1. ByteLevel with large merges array + escaped tokens matches llguidance byte-for-byte.
    let byte_level = r#"{
        "decoder": {"type": "ByteLevel"},
        "model": {
            "type": "BPE",
            "vocab": {"a": 0, "b": 1, "ab": 2, "\"": 3, "Ġhello": 4},
            "merges": ["a b", "Ġ h", "e l", "l o"]
        },
        "added_tokens": [{"id": 5, "content": "<|end|>", "special": true}]
    }"#;
    let bl_val: serde_json::Value = serde_json::from_str(byte_level).unwrap();
    assert_eq!(
        token_bytes_fast(byte_level.as_bytes()).unwrap(),
        token_bytes_from_tokenizer_json(&bl_val).unwrap()
    );

    // 2. ByteFallback Sequence decoder with Replace + hex byte tokens matches llguidance.
    let byte_fallback = r#"{
        "decoder": {
            "type": "Sequence",
            "decoders": [
                {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
                {"type": "ByteFallback"}
            ]
        },
        "model": {
            "vocab": {"<0x0A>": 0, "▁hi": 1, "world": 2},
            "merges": []
        },
        "added_tokens": [{"id": 3, "content": "</s>", "special": true}]
    }"#;
    let bf_val: serde_json::Value = serde_json::from_str(byte_fallback).unwrap();
    assert_eq!(
        token_bytes_fast(byte_fallback.as_bytes()).unwrap(),
        token_bytes_from_tokenizer_json(&bf_val).unwrap()
    );

    // 3. Unsupported decoder falls back cleanly with llguidance's error.
    let bad = r#"{"decoder":{"type":"Unknown"},"model":{"vocab":{}},"added_tokens":[]}"#;
    assert!(token_bytes_fast(bad.as_bytes()).is_none());
    assert!(token_bytes(bad.as_bytes()).is_err());

    // 4. Concurrent TP4 rank loads share one Arc<GrammarEngineInner> via single-flight cache.
    let bytes = Arc::new(byte_level.as_bytes().to_vec());
    let handles: Vec<_> = (0..4)
        .map(|_| {
            let b = Arc::clone(&bytes);
            std::thread::spawn(move || GrammarEngine::from_package(&b, &[5], 1).unwrap())
        })
        .collect();
    let engines: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    for other in &engines[1..] {
        assert!(
            Arc::ptr_eq(&engines[0].0, &other.0),
            "concurrent ranks must share one GrammarEngineInner"
        );
    }
    // Failed builds are never cached or poisoned.
    assert!(GrammarEngine::from_package(bad.as_bytes(), &[0], 1).is_err());
    assert!(GrammarEngine::from_package(bad.as_bytes(), &[0], 1).is_err());
}

#[test]
fn sliced_bias_matches_unsliced_and_schema_cache_preserves_order_and_isolation() {
    // Multi-token JSON vocabulary covering strings, whitespace, punctuation,
    // numbers and multi-char tokens so `SlicedBiasComputer::general_slices()`
    // exercises both slice hits and complementary trie walks.
    const RICH_TOK: &str = r#"{
        "decoder": {"type": "ByteLevel"},
        "model": {"vocab": {
            "{": 0, "}": 1, "\"": 2, ":": 3, ",": 4, "Ġ": 5, "Ċ": 6,
            "a": 7, "b": 8, "c": 9, "1": 10, "2": 11,
            "hello": 12, "world": 13, "Ġhello": 14, "a\"b": 15,
            "\"a\"": 16, "\"b\"": 17, "ĠĠ": 18
        }},
        "added_tokens": [{"id": 19, "content": "<|end|>", "special": true}]
    }"#;
    let tbytes = token_bytes(RICH_TOK.as_bytes()).expect("rich tokenizer bytes");
    let engine =
        GrammarEngine::from_tokenizer_json(RICH_TOK.as_bytes(), 19, 1).expect("sliced engine");

    // Build an unsliced reference factory over the exact same TokEnv.
    let info = TokRxInfo::new(tbytes.len() as u32, 19);
    let trie = TokTrie::from(&info, &tbytes).with_eos_tokens(&[19]);
    let env: TokEnv = Arc::new(ApproximateTokEnv::new(trie));
    let unsliced_factory = ParserFactory::new(&env, toktrie::InferenceCapabilities::default(), &[])
        .expect("unsliced factory");

    let schema_ab = serde_json::json!({
        "type": "object",
        "properties": {
            "a": {"type": "string"},
            "b": {"type": "integer"}
        },
        "required": ["a", "b"],
        "additionalProperties": false
    });
    // Trajectory: `{"a":"hello world","b":12}`
    let trajectory = [0u32, 16, 3, 2, 12, 5, 13, 2, 4, 17, 3, 10, 11, 1];
    let mut sliced_req = engine.request(schema_ab.clone()).expect("sliced req");
    let mut unsliced_parser = unsliced_factory
        .create_parser(TopLevelGrammar::from_json_schema(schema_ab.clone()))
        .expect("unsliced parser");
    unsliced_parser.start_without_prompt();

    for &tok in &trajectory {
        let got = row(&mut sliced_req);
        assert!(!unsliced_parser.check_stop().unwrap());
        let expected = pack_vob(unsliced_parser.compute_mask().unwrap(), 1);
        assert_eq!(got, expected, "sliced mask diverged before token {tok}");
        sliced_req.consume(tok).unwrap();
        unsliced_parser.consume_token(tok).unwrap();
    }
    let got_final = sliced_req.step().unwrap();
    let expected_final = if unsliced_parser.check_stop().unwrap() {
        GrammarStep::Complete
    } else {
        GrammarStep::Tokens(pack_vob(unsliced_parser.compute_mask().unwrap(), 1))
    };
    assert_eq!(got_final, expected_final);

    // Cache hit: calling `step()` twice returns the exact same initial row,
    // and two interleaved requests diverge completely independently.
    let mut req1 = engine.request(schema_ab.clone()).unwrap();
    let mut req2 = engine.request(schema_ab.clone()).unwrap();
    let init_a = row(&mut req1);
    let init_b = row(&mut req1);
    assert_eq!(init_a, init_b, "cached and live initial step must match");
    assert_eq!(row(&mut req2), init_a);
    req1.consume(0).unwrap(); // `{`
    req1.consume(16).unwrap(); // `"a"`
    req2.consume(0).unwrap(); // `{` only
    let req1_mask = row(&mut req1);
    let req2_mask = row(&mut req2);
    assert_ne!(
        req1_mask[0] & (1 << 3),
        0,
        "req1 expects `:` (or optional whitespace) after `\"a\"`"
    );
    assert_eq!(
        req2_mask[0] & (1 << 3),
        0,
        "req2 is still after `{{` and must not allow `:` or share req1's state"
    );

    // Calling `consume()` before `step()` on a cache hit invalidates cached_initial_step.
    let mut req_consume_first = engine.request(schema_ab.clone()).unwrap();
    req_consume_first.consume(0).unwrap();
    assert_eq!(row(&mut req_consume_first), req2_mask);

    // `preserve_order` key-order sensitivity: `{"a", "b"}` and `{"b", "a"}`
    // must NOT alias in the schema cache.
    let schema_ba: serde_json::Value = serde_json::from_str(
        r#"{"type":"object","properties":{"b":{"type":"integer"},"a":{"type":"string"}},"required":["a","b"],"additionalProperties":false}"#,
    )
    .unwrap();
    let mut req_ab = engine.request(schema_ab).unwrap();
    let mut req_ba = engine.request(schema_ba).unwrap();
    req_ab.consume(0).unwrap();
    req_ba.consume(0).unwrap();
    let after_brace_ab = row(&mut req_ab);
    let after_brace_ba = row(&mut req_ba);
    assert_ne!(
        after_brace_ab, after_brace_ba,
        "preserve_order property order changes the grammar and must not alias in cache"
    );
    assert_ne!(after_brace_ab[0] & (1 << 16), 0, "`\"a\"` allowed first");
    assert_eq!(after_brace_ab[0] & (1 << 17), 0, "`\"b\"` forbidden first");
    assert_ne!(after_brace_ba[0] & (1 << 17), 0, "`\"b\"` allowed first");
    assert_eq!(after_brace_ba[0] & (1 << 16), 0, "`\"a\"` forbidden first");

    // Empty-language schemas (`{"$ref": "#"}`) stay `!is_complete()` until `step()`
    // on both miss and hit, while compile-time failures (`false`) are never cached.
    for _ in 0..2 {
        let mut r = engine.request(serde_json::json!({"$ref": "#"})).unwrap();
        assert!(!r.is_complete());
        assert_eq!(r.step().unwrap(), GrammarStep::Complete);
        assert!(r.is_complete());
        assert!(engine.request(serde_json::json!(false)).is_err());
    }

    // Bounded LRU eviction: inserting > MAX_CACHED_SCHEMAS distinct schemas
    // keeps cache size capped and preserves exact masks.
    for i in 0..(MAX_CACHED_SCHEMAS + 8) {
        let s = serde_json::json!({"const": format!("a{i}")});
        let mut r = engine.request(s).unwrap();
        let _ = r.step().unwrap();
    }
    let cache_len = engine.0.schema_cache.lock().unwrap().len();
    assert_eq!(cache_len, MAX_CACHED_SCHEMAS);

    // Multi-threaded concurrent admission sharing cached schemas.
    let shared_schema = serde_json::json!({"enum": ["hello", "world"]});
    let expected_row = row(&mut engine.request(shared_schema.clone()).unwrap());
    let handles: Vec<_> = (0..4)
        .map(|_| {
            let eng = engine.clone();
            let sch = shared_schema.clone();
            let exp = expected_row.clone();
            std::thread::spawn(move || {
                for _ in 0..8 {
                    let mut r = eng.request(sch.clone()).unwrap();
                    assert_eq!(row(&mut r), exp);
                    r.consume(2).unwrap();
                    let _ = row(&mut r);
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn deep_clone_produces_independent_identical_masks_across_divergent_steps() {
    const TOK: &str = r#"{
        "decoder": {"type": "ByteLevel"},
        "model": {"vocab": {
            "{": 0, "}": 1, "\"": 2, ":": 3, ",": 4, "hello": 5, "world": 6, "\"a\"": 7
        }},
        "added_tokens": [{"id": 8, "content": "<|end|>", "special": true}]
    }"#;
    let engine = GrammarEngine::from_tokenizer_json(TOK.as_bytes(), 8, 1).expect("engine");
    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "a": {"enum": ["hello", "world"]}
        },
        "required": ["a"],
        "additionalProperties": false
    });
    let mut base = engine.request(schema.clone()).unwrap();
    let initial = row(&mut base);
    let mut clone_a = base.deep_clone();
    let mut clone_b = base.deep_clone();

    // Advance `base`, `clone_a`, and `clone_b` along `"{\"a\":\""`.
    for &tok in &[0u32, 7, 3, 2] {
        base.consume(tok).unwrap();
        clone_a.consume(tok).unwrap();
        clone_b.consume(tok).unwrap();
        let m_base = row(&mut base);
        assert_eq!(row(&mut clone_a), m_base);
        assert_eq!(row(&mut clone_b), m_base);
    }
    // Diverge `clone_b` onto `world` (6) while `base` & `clone_a` take `hello` (5).
    base.consume(5).unwrap();
    clone_a.consume(5).unwrap();
    clone_b.consume(6).unwrap();
    assert_eq!(row(&mut clone_a), row(&mut base));
    assert_eq!(row(&mut clone_b), row(&mut base));

    // Complete `clone_a` through closing quote & brace; `clone_b` stays uncompleted.
    clone_a.consume(2).unwrap();
    clone_a.consume(1).unwrap();
    assert!(clone_a.is_complete());
    assert!(!clone_b.is_complete());

    // Fresh unstepped clone preserves `cached_initial_step` independently.
    let unstepped = engine.request(schema).unwrap();
    let mut fresh_a = unstepped.deep_clone();
    let mut fresh_b = unstepped.deep_clone();
    assert_eq!(row(&mut fresh_a), initial);
    assert_eq!(row(&mut fresh_b), initial);
}

#[test]
fn schema_parser_cache_o1_lru_matches_legacy_vec_oracle_across_2000_ops() {
    struct LegacyVecSchemaCache {
        capacity: usize,
        entries: Vec<Arc<CachedSchemaEntry>>,
    }
    impl LegacyVecSchemaCache {
        fn new(capacity: usize) -> Self {
            Self {
                capacity,
                entries: Vec::new(),
            }
        }
        fn get(&mut self, key_bytes: &[u8]) -> Option<Arc<CachedSchemaEntry>> {
            let pos = self
                .entries
                .iter()
                .rposition(|e| e.key.0.as_ref() == key_bytes)?;
            let last = self.entries.len() - 1;
            let entry = Arc::clone(&self.entries[pos]);
            if pos != last {
                let moved = self.entries.remove(pos);
                self.entries.push(moved);
            }
            Some(entry)
        }
        fn insert(&mut self, entry: Arc<CachedSchemaEntry>) {
            if let Some(pos) = self
                .entries
                .iter()
                .rposition(|e| e.key.0.as_ref() == entry.key.0.as_ref())
            {
                self.entries.remove(pos);
            } else if self.entries.len() >= self.capacity {
                self.entries.remove(0);
            }
            self.entries.push(entry);
        }
        fn order_mru_to_lru(&self) -> Vec<Vec<u8>> {
            self.entries
                .iter()
                .rev()
                .map(|e| e.key.0.to_vec())
                .collect()
        }
    }

    const TOK: &str = r#"{
        "decoder": {"type": "ByteLevel"},
        "model": {"vocab": {"{": 0, "}": 1, "\"": 2, ":": 3, "a": 4}},
        "added_tokens": [{"id": 5, "content": "<|end|>", "special": true}]
    }"#;
    let engine = GrammarEngine::from_tokenizer_json(TOK.as_bytes(), 5, 1).expect("engine");
    let base_parser = engine
        .0
        .factory
        .create_parser(TopLevelGrammar::from_json_schema(
            serde_json::json!({"const": "a"}),
        ))
        .unwrap();

    let make_entry = |id: usize, rev: usize| -> Arc<CachedSchemaEntry> {
        let key_bytes = format!(r#"{{"const":"k{id}"}}"#).into_bytes();
        Arc::new(CachedSchemaEntry {
            key: SchemaKey(Arc::<[u8]>::from(key_bytes.as_slice())),
            template: base_parser.deep_clone(),
            initial_step: Some(CachedInitialStep::Tokens(Arc::from([rev as u32]))),
        })
    };

    let mut seed = 0x1234_5678_9ABC_DEF0u64;
    let mut next_u64 = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        seed
    };

    for &cap in &[1usize, 8, 32, 64] {
        let mut opt = SchemaParserCache::with_capacity(cap);
        let mut leg = LegacyVecSchemaCache::new(cap);
        let key_space = cap * 2 + 4;
        for step in 0..500usize {
            let id = (next_u64() as usize) % key_space;
            let key_bytes = format!(r#"{{"const":"k{id}"}}"#).into_bytes();
            if (next_u64() % 3) != 0 {
                let a = opt.get_borrowed(&key_bytes);
                let b = leg.get(&key_bytes);
                assert_eq!(
                    a.is_some(),
                    b.is_some(),
                    "hit mismatch cap={cap} step={step}"
                );
                if let (Some(ea), Some(eb)) = (a, b) {
                    assert_eq!(ea.key.0.as_ref(), eb.key.0.as_ref());
                    let tag_a = match &ea.initial_step {
                        Some(CachedInitialStep::Tokens(r)) => r[0],
                        _ => u32::MAX,
                    };
                    let tag_b = match &eb.initial_step {
                        Some(CachedInitialStep::Tokens(r)) => r[0],
                        _ => u32::MAX,
                    };
                    assert_eq!(tag_a, tag_b, "overwrite tag mismatch cap={cap} step={step}");
                }
            } else {
                let e = make_entry(id, step);
                let _ = opt.insert(Arc::clone(&e));
                leg.insert(e);
            }
            opt.assert_invariants();
            assert_eq!(opt.len(), leg.entries.len());
            // Verify exact MRU-to-LRU order matches legacy Vec.
            let mut opt_order = Vec::with_capacity(opt.len());
            let mut cur = opt.head;
            while cur != SCHEMA_NONE_SLOT {
                let s = opt.slots[cur as usize].as_ref().unwrap();
                opt_order.push(s.entry.key.0.to_vec());
                cur = s.next;
            }
            assert_eq!(
                opt_order,
                leg.order_mru_to_lru(),
                "LRU order diverged cap={cap} step={step}"
            );
        }
    }
}

#[test]
fn bounded_key_writer_and_tls_lookup_match_serde_and_reject_oversize() {
    let small = serde_json::json!({
        "type": "object",
        "properties": {"b": {"type": "integer"}, "a": {"type": "string"}},
        "required": ["b", "a"]
    });
    let expected = serde_json::to_vec(&small).unwrap();
    let got = with_serialized_schema_key(&small, expected.len(), |b| b.map(|s| s.to_vec()));
    assert_eq!(got.as_deref(), Some(expected.as_slice()));

    // Limit strictly below serialized size must fail fast with `None`.
    let over = with_serialized_schema_key(&small, expected.len() - 1, |b| b.map(|s| s.to_vec()));
    assert!(over.is_none());

    // Re-entrant nested call falls back to a local Vec without panicking.
    let nested = with_serialized_schema_key(&small, 1024, |outer| {
        let inner = with_serialized_schema_key(&small, 1024, |b| b.map(|s| s.to_vec()));
        (outer.map(|s| s.to_vec()), inner)
    });
    assert_eq!(nested.0.as_deref(), Some(expected.as_slice()));
    assert_eq!(nested.1.as_deref(), Some(expected.as_slice()));

    // Oversize-capacity TLS shrink bound check (> TLS_KEY_BUF_CAP_LIMIT).
    let big = serde_json::json!({"const": "x".repeat(TLS_KEY_BUF_CAP_LIMIT + 1024)});
    let big_len =
        with_serialized_schema_key(&big, TLS_KEY_BUF_CAP_LIMIT + 4096, |b| b.map(|s| s.len()));
    assert!(big_len.unwrap() > TLS_KEY_BUF_CAP_LIMIT);
    TLS_SCHEMA_KEY_BUF.with(|cell| {
        assert!(cell.borrow().capacity() <= TLS_KEY_BUF_CAP_LIMIT);
    });
}

#[test]
fn concurrent_cold_storm_coalesces_single_flight_and_never_caches_errors() {
    use std::sync::Barrier;
    const TOK: &str = r#"{
        "decoder": {"type": "ByteLevel"},
        "model": {"vocab": {
            "{": 0, "}": 1, "\"": 2, ":": 3, ",": 4, "hello": 5, "world": 6, "\"a\"": 7
        }},
        "added_tokens": [{"id": 8, "content": "<|end|>", "special": true}]
    }"#;
    // Build an isolated engine (bypassing global EngineCache) so cache state is clean.
    let token_bytes = token_bytes(TOK.as_bytes()).unwrap();
    let engine = GrammarEngine::from_token_bytes(token_bytes, &[8], Vec::new(), 1).unwrap();

    let schema = serde_json::json!({
        "type": "object",
        "properties": {"a": {"enum": ["hello", "world"]}},
        "required": ["a"],
        "additionalProperties": false
    });
    let n_threads = 16usize;
    let barrier = Arc::new(Barrier::new(n_threads));
    let handles: Vec<_> = (0..n_threads)
        .map(|_| {
            let eng = engine.clone();
            let sch = schema.clone();
            let bar = Arc::clone(&barrier);
            std::thread::spawn(move || {
                bar.wait();
                let mut req = eng.request(sch).expect("request");
                row(&mut req)
            })
        })
        .collect();
    let rows: Vec<Vec<u32>> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    for r in &rows[1..] {
        assert_eq!(r, &rows[0]);
    }
    assert_eq!(
        engine
            .0
            .compile_count
            .load(std::sync::atomic::Ordering::Relaxed),
        1,
        "16-thread concurrent cold storm must coalesce into exactly 1 parser compile"
    );
    // Subsequent warm request must perform 0 additional compiles.
    let mut warm = engine.request(schema).expect("warm request");
    assert_eq!(row(&mut warm), rows[0]);
    assert_eq!(
        engine
            .0
            .compile_count
            .load(std::sync::atomic::Ordering::Relaxed),
        1,
        "warm hit must not recompile"
    );
    {
        let guard = engine.0.schema_cache.lock().unwrap();
        assert_eq!(guard.len(), 1);
        assert!(guard.in_flight.is_empty());
        guard.assert_invariants();
    }

    // Concurrent cold storm on an invalid schema: all threads return Err, zero hung
    // waiters, and nothing left in `in_flight` or cached.
    let bad_barrier = Arc::new(Barrier::new(8));
    let bad_handles: Vec<_> = (0..8)
        .map(|_| {
            let eng = engine.clone();
            let bar = Arc::clone(&bad_barrier);
            std::thread::spawn(move || {
                bar.wait();
                eng.request(serde_json::json!(false)).is_err()
            })
        })
        .collect();
    for h in bad_handles {
        assert!(h.join().unwrap());
    }
    assert_eq!(
        engine
            .0
            .compile_count
            .load(std::sync::atomic::Ordering::Relaxed),
        1 + 8,
        "invalid schema must never be cached; each waiter retries uncached on build failure"
    );
    {
        let guard = engine.0.schema_cache.lock().unwrap();
        assert_eq!(guard.len(), 1);
        assert!(guard.in_flight.is_empty());
        guard.assert_invariants();
    }
}

#[test]
fn c256_unique_schemas_stay_resident_without_thrashing() {
    const TOK: &str = r#"{
        "decoder": {"type": "ByteLevel"},
        "model": {"vocab": {
            "{": 0, "}": 1, "\"": 2, ":": 3, "0": 4, "1": 5, "2": 6, "3": 7, "a": 8
        }},
        "added_tokens": [{"id": 9, "content": "<|end|>", "special": true}]
    }"#;
    let token_bytes = token_bytes(TOK.as_bytes()).unwrap();
    let engine = GrammarEngine::from_token_bytes(token_bytes, &[9], Vec::new(), 1).unwrap();
    for i in 0..256usize {
        let s = serde_json::json!({"const": format!("a{i}")});
        let mut r = engine.request(s).unwrap();
        let _ = r.step().unwrap();
    }
    assert_eq!(
        engine
            .0
            .compile_count
            .load(std::sync::atomic::Ordering::Relaxed),
        256
    );
    // Second pass across all 256 schemas must be 100% cache hits (0 recompiles).
    for i in 0..256usize {
        let s = serde_json::json!({"const": format!("a{i}")});
        let mut r = engine.request(s).unwrap();
        let _ = r.step().unwrap();
    }
    assert_eq!(
        engine
            .0
            .compile_count
            .load(std::sync::atomic::Ordering::Relaxed),
        256
    );
    let guard = engine.0.schema_cache.lock().unwrap();
    assert_eq!(guard.len(), 256);
    guard.assert_invariants();
}

#[test]
fn schema_cache_eviction_boundary_above_512_preserves_hot_entries_and_evicts_lru() {
    const TOK: &str = r#"{
        "decoder": {"type": "ByteLevel"},
        "model": {"vocab": {
            "{": 0, "}": 1, "\"": 2, ":": 3, "0": 4, "1": 5, "2": 6, "3": 7, "a": 8
        }},
        "added_tokens": [{"id": 9, "content": "<|end|>", "special": true}]
    }"#;
    let token_bytes = token_bytes(TOK.as_bytes()).unwrap();
    let engine = GrammarEngine::from_token_bytes(token_bytes, &[9], Vec::new(), 1).unwrap();
    let mk = |i: usize| serde_json::json!({"const": format!("a{i}")});

    // Fill cache to exact ceiling (512 entries).
    for i in 0..MAX_CACHED_SCHEMAS {
        let _ = engine.request(mk(i)).unwrap();
    }
    assert_eq!(
        engine
            .0
            .compile_count
            .load(std::sync::atomic::Ordering::Relaxed),
        MAX_CACHED_SCHEMAS
    );
    // Touch schema 0 (oldest entry) to promote it to MRU head -> schema 1 becomes LRU tail.
    let _ = engine.request(mk(0)).unwrap();
    assert_eq!(
        engine
            .0
            .compile_count
            .load(std::sync::atomic::Ordering::Relaxed),
        MAX_CACHED_SCHEMAS
    );

    // Insert 88 more schemas (512..600): must evict 1..=88 while keeping 0 and 89..600 resident.
    let total = MAX_CACHED_SCHEMAS + 88;
    for i in MAX_CACHED_SCHEMAS..total {
        let _ = engine.request(mk(i)).unwrap();
    }
    assert_eq!(
        engine
            .0
            .compile_count
            .load(std::sync::atomic::Ordering::Relaxed),
        total
    );
    {
        let guard = engine.0.schema_cache.lock().unwrap();
        assert_eq!(guard.len(), MAX_CACHED_SCHEMAS);
        guard.assert_invariants();
    }

    // Promoted schema 0 and newest schema 599 stay resident (0 recompiles).
    let _ = engine.request(mk(0)).unwrap();
    let _ = engine.request(mk(total - 1)).unwrap();
    assert_eq!(
        engine
            .0
            .compile_count
            .load(std::sync::atomic::Ordering::Relaxed),
        total,
        "hot schema 0 and newest schema must stay resident across >512 eviction"
    );

    // Evicted LRU schema 1 must recompile (+1).
    let _ = engine.request(mk(1)).unwrap();
    assert_eq!(
        engine
            .0
            .compile_count
            .load(std::sync::atomic::Ordering::Relaxed),
        total + 1,
        "evicted LRU schema 1 must recompile on re-request"
    );
}

#[test]
fn tls_schema_key_scratch_retains_capacity_up_to_max_schema_bytes() {
    // Construct a valid ~120 KiB schema (> previous 64 KiB cap, <= 256 KiB MAX_SCHEMA_BYTES).
    let pad = "a".repeat(120 * 1024);
    let big_schema = serde_json::json!({
        "type": "object",
        "description": pad,
        "properties": {"x": {"type": "string"}},
        "required": ["x"],
        "additionalProperties": false
    });
    let first_ptr = with_serialized_schema_key(
        &big_schema,
        crate::grammar_schema::MAX_SCHEMA_BYTES,
        |opt| {
            let bytes = opt.expect("120 KiB schema fits within MAX_SCHEMA_BYTES");
            assert!(bytes.len() > 64 * 1024);
            assert!(bytes.len() <= crate::grammar_schema::MAX_SCHEMA_BYTES);
            bytes.as_ptr() as usize
        },
    );
    // Second call on the same thread must reuse the exact retained TLS buffer (0 reallocs).
    let second_ptr = with_serialized_schema_key(
        &big_schema,
        crate::grammar_schema::MAX_SCHEMA_BYTES,
        |opt| opt.expect("second call fits").as_ptr() as usize,
    );
    assert_eq!(
        first_ptr, second_ptr,
        "schemas in (64 KiB, 256 KiB] must reuse TLS key scratch without reallocating"
    );
    TLS_SCHEMA_KEY_BUF.with(|cell| {
        let cap = cell.borrow().capacity();
        assert!((120 * 1024..=TLS_KEY_BUF_CAP_LIMIT).contains(&cap));
    });
}

#[test]
#[ignore = "manual release A/B benchmark (--release -- --ignored --nocapture --test-threads=1)"]
fn bench_grammar_schema_cache_c64_c256_and_cold_storm() {
    use std::hint::black_box;
    use std::sync::Barrier;
    use std::time::Instant;

    const TOK: &str = r#"{
        "decoder": {"type": "ByteLevel"},
        "model": {"vocab": {
            "{": 0, "}": 1, "\"": 2, ":": 3, ",": 4, "[": 5, "]": 6,
            "true": 7, "false": 8, "null": 9, "0": 10, "1": 11, "2": 12,
            "a": 13, "b": 14, "c": 15, "name": 16, "path": 17, "value": 18
        }},
        "added_tokens": [{"id": 19, "content": "<|end|>", "special": true}]
    }"#;
    let tok_bytes = token_bytes(TOK.as_bytes()).unwrap();
    let make_schema = |id: usize| {
        let mut props = serde_json::Map::new();
        for f in 0..16usize {
            props.insert(
                format!("field_{id}_{f}"),
                serde_json::json!({
                    "type": if f % 2 == 0 { "string" } else { "integer" },
                    "description": format!("parameter {f} for structured tool schema {id}")
                }),
            );
        }
        serde_json::json!({
            "type": "object",
            "properties": props,
            "required": [format!("field_{id}_0"), format!("field_{id}_1")],
            "additionalProperties": false
        })
    };

    // 1. C64 warm hit throughput (fits in both old cap=64 and new cap=512).
    let eng64 = GrammarEngine::from_token_bytes(tok_bytes.clone(), &[19], Vec::new(), 1).unwrap();
    let schemas64: Vec<serde_json::Value> = (0..64).map(make_schema).collect();
    for s in &schemas64 {
        let _ = eng64.request(s.clone()).unwrap();
    }
    let iters64 = 10_000usize;
    let mut checksum = 0u64;
    let t0 = Instant::now();
    for i in 0..iters64 {
        let mut req = eng64.request(schemas64[i & 63].clone()).unwrap();
        if let GrammarStep::Tokens(r) = req.step().unwrap() {
            checksum = checksum.wrapping_add(u64::from(r[0]));
        }
    }
    let c64_ns = t0.elapsed().as_nanos() as f64 / iters64 as f64;

    // 2. C256 working set (thrashes old cap=64, 100% resident in cap=512).
    let eng256 = GrammarEngine::from_token_bytes(tok_bytes.clone(), &[19], Vec::new(), 1).unwrap();
    let schemas256: Vec<serde_json::Value> = (0..256).map(make_schema).collect();
    for s in &schemas256 {
        let _ = eng256.request(s.clone()).unwrap();
    }
    let iters256 = 512usize;
    let t1 = Instant::now();
    for i in 0..iters256 {
        let mut req = eng256.request(schemas256[i & 255].clone()).unwrap();
        if let GrammarStep::Tokens(r) = req.step().unwrap() {
            checksum = checksum.wrapping_add(u64::from(r[0]));
        }
    }
    let c256_ns = t1.elapsed().as_nanos() as f64 / iters256 as f64;

    // 3. 16-thread cold-arrival storm on 16 uncached schemas (single-flight vs 16x stampede).
    let eng_storm = GrammarEngine::from_token_bytes(tok_bytes, &[19], Vec::new(), 1).unwrap();
    let storm_schemas: Vec<serde_json::Value> = (1000..1016).map(make_schema).collect();
    let t2 = Instant::now();
    for s in &storm_schemas {
        let bar = Arc::new(Barrier::new(16));
        let hs: Vec<_> = (0..16)
            .map(|_| {
                let e = eng_storm.clone();
                let sch = s.clone();
                let b = Arc::clone(&bar);
                std::thread::spawn(move || {
                    b.wait();
                    let mut r = e.request(sch).unwrap();
                    match r.step().unwrap() {
                        GrammarStep::Tokens(v) => u64::from(v[0]),
                        GrammarStep::Complete => 0,
                    }
                })
            })
            .collect();
        for h in hs {
            checksum = checksum.wrapping_add(h.join().unwrap());
        }
    }
    let storm_us = t2.elapsed().as_micros() as f64 / storm_schemas.len() as f64;
    black_box(checksum);

    eprintln!(
        "BENCH grammar_cache: c64_warm_hit={c64_ns:.1} ns/req | c256_working_set={c256_ns:.1} ns/req | storm_16t={storm_us:.1} us/storm | checksum={checksum}"
    );
}

#[test]
#[ignore = "CPU release A/B benchmark for grammar token_bytes extraction on 128k DSV41 & 248k synthetic"]
fn bench_grammar_token_bytes_cold_boot() {
    use std::hint::black_box;
    use std::time::Instant;

    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let zst = std::fs::read(root.join("fixtures/deepseek-recipe/tokenizer.json.zst"))
        .expect("dsv41 fixture");
    let raw = zstd::stream::decode_all(zst.as_slice()).expect("zstd");
    // Adapt fullwidth sentinel pieces identically to boot_overlap tests so
    // `token_bytes_fast` succeeds on the full 128k ByteLevel vocabulary.
    let mut value: serde_json::Value = serde_json::from_slice(&raw).expect("json");
    let vocab = value
        .get_mut("model")
        .unwrap()
        .get_mut("vocab")
        .unwrap()
        .as_object_mut()
        .unwrap();
    let old = std::mem::take(vocab);
    for (token, id) in old {
        if token.contains('\u{ff5c}') {
            vocab.insert(format!("z{id}"), id);
        } else {
            vocab.insert(token, id);
        }
    }
    let dsv128 = serde_json::to_vec(&value).unwrap();

    // Build a 248k-vocab / 248k-merges ByteLevel tokenizer matching Qwen-248k scale.
    let mut synth248 = Vec::with_capacity(9 * 1024 * 1024);
    synth248.extend_from_slice(
        br#"{"version":"1.0","added_tokens":[{"id":248068,"content":"<|im_start|>","special":true},{"id":248069,"content":"<|im_end|>","special":true}],"decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false},"model":{"type":"BPE","vocab":{"#,
    );
    for id in 0..248_068u32 {
        if id > 0 {
            synth248.push(b',');
        }
        if id % 100 == 0 {
            synth248.extend_from_slice(format!("\"\\u0120t{id}\":{id}").as_bytes());
        } else {
            synth248.extend_from_slice(format!("\"\u{0120}tok{id}\":{id}").as_bytes());
        }
    }
    synth248.extend_from_slice(br#"},"merges":["#);
    for r in 0..248_000u32 {
        if r > 0 {
            synth248.push(b',');
        }
        synth248.extend_from_slice(format!("\"\u{0120}a{} b{}\"", r & 1023, r >> 10).as_bytes());
    }
    synth248.extend_from_slice(br#"]}}"#);

    let hash_tb = |tb: &[Vec<u8>]| -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        h ^= tb.len() as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        for (i, w) in tb.iter().enumerate() {
            h ^= (i as u64).wrapping_mul(31) ^ (w.len() as u64);
            for &b in w {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        h
    };

    for (label, bytes) in [
        ("dsv128k", dsv128.as_slice()),
        ("synth248k", synth248.as_slice()),
    ] {
        let warm = token_bytes_fast(black_box(bytes)).expect("fast path");
        let chk = hash_tb(&warm);
        drop(warm);
        let iters = 11usize;
        let mut times = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            let tb = token_bytes_fast(black_box(bytes)).expect("fast path");
            times.push(t0.elapsed().as_secs_f64() * 1e3);
            black_box(tb);
        }
        times.sort_by(f64::total_cmp);
        eprintln!(
            "GRAMMAR_TB_BENCH {label} ({} B): median={:.2} ms | min={:.2} ms | chk={chk:016x}",
            bytes.len(),
            times[iters / 2],
            times[0],
        );
    }
}

#[test]
fn token_bytes_fast_matches_llguidance_oracle_across_decoders_escapes_and_anomalies() {
    let cases: &[&[u8]] = &[
        // ByteLevel with escapes, unicode, brace-containing tokens ("0},", "1}}"),
        // added_tokens override, and merges at EOF.
        br#"{"version":"1.0","added_tokens":[{"id":0,"content":"<|bos|>","special":true},{"id":4,"content":"<think>","special":false}],"decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false},"model":{"type":"BPE","vocab":{"a":0,"\u0120hi":1,"\"q\"":2,"\\s":3,"ignored":4,"\u0120\u010a":5,"0},":6,"1}}":7},"merges":["a b","\u0120 hi"]}}"#,
        // ByteFallback + SentencePiece Replace with merges BEFORE vocab and extra fields after.
        br#"{"model":{"merges":["\u2581 a"],"vocab":{"<0x00>":0,"<0xFF>":1,"\u2581hello":2,"world":3},"type":"BPE"},"added_tokens":[{"id":4,"content":"</s>","special":true}],"decoder":{"type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"\u2581"},"content":" "},{"type":"ByteFallback"}]}}"#,
        // Empty vocab + added_tokens only.
        br#"{"decoder":{"type":"ByteLevel"},"added_tokens":[{"id":2,"content":"<eos>","special":true}],"model":{"vocab":{},"merges":[]}}"#,
    ];
    for (idx, raw) in cases.iter().enumerate() {
        let fast = token_bytes_fast(raw).unwrap_or_else(|| panic!("case {idx} must hit fast path"));
        let json: serde_json::Value = serde_json::from_slice(raw).unwrap();
        let oracle = token_bytes_from_tokenizer_json(&json).unwrap();
        assert_eq!(fast, oracle, "token_bytes_fast mismatch on case {idx}");
    }

    // Duplicate vocab ID not pinned by added_tokens: fast path declines and
    // delegates to `llguidance::token_bytes_from_tokenizer_json` (which uses
    // a randomized HashMap internally on duplicate IDs).
    let dup_raw = br#"{"decoder":{"type":"ByteLevel"},"added_tokens":[],"model":{"vocab":{"\u0120\u010a":0,"plain":0},"merges":[]}}"#;
    assert!(token_bytes_fast(dup_raw).is_none());
    let dup_out = token_bytes(dup_raw).unwrap();
    assert_eq!(dup_out.len(), 1);
    assert!(
        matches!(dup_out[0].as_slice(), b" \n" | b"plain"),
        "unexpected duplicate-id decode: {:?}",
        dup_out[0]
    );

    // Malformed inputs (trailing comma, control byte, leading zero, trailing junk,
    // malformed skipped fields, malformed model.merges, invalid UTF-8 inside skipped
    // fields/merges, and large >4 KiB malformed merges ending with `] } }`) must all
    // return None so `token_bytes` falls back cleanly to `serde_json`.
    let mut big_bad_merges = br#"{"decoder":{"type":"ByteLevel"},"added_tokens":[],"model":{"vocab":{"a":0},"merges":["a b","#.to_vec();
    for _ in 0..600 {
        big_bad_merges.extend_from_slice(br#""c d","#);
    }
    big_bad_merges.extend_from_slice(br#"truX,"e f"]}}"#);
    let mut big_bad_utf8_merges = br#"{"decoder":{"type":"ByteLevel"},"added_tokens":[],"model":{"vocab":{"a":0},"merges":["a b","#.to_vec();
    for _ in 0..600 {
        big_bad_utf8_merges.extend_from_slice(br#""c d","#);
    }
    big_bad_utf8_merges.push(b'"');
    big_bad_utf8_merges.push(0xFF);
    big_bad_utf8_merges.extend_from_slice(br#""]}}"#);
    let mut big_trailing_nested_arr = br#"{"decoder":{"type":"ByteLevel"},"added_tokens":[],"model":{"vocab":{"a":0},"merges":["a b"],"extra":[["#.to_vec();
    for _ in 0..600 {
        big_trailing_nested_arr.extend_from_slice(br#""x","#);
    }
    big_trailing_nested_arr.extend_from_slice(br#"bad_tok"]]}}"#);

    for bad in [
        br#"{"decoder":{"type":"ByteLevel"},"added_tokens":[],"model":{"vocab":{"a":0,},"merges":[]}}"#.as_slice(),
        br#"{"decoder":{"type":"ByteLevel"},"added_tokens":[],"model":{"vocab":{"a":0},"merges":[],}}"#.as_slice(),
        br#"{"decoder":{"type":"ByteLevel"},"added_tokens":[],"model":{"vocab":{"a":0},"merges":[]},}"#.as_slice(),
        br#"{"decoder":{"type":"ByteLevel"},"added_tokens":[],"model":{"vocab":{"a":01},"merges":[]}}"#.as_slice(),
        br#"{"decoder":{"type":"ByteLevel"},"added_tokens":[],"model":{"vocab":{"a":0},"merges":[]}} junk"#.as_slice(),
        b"{\"decoder\":{\"type\":\"ByteLevel\"},\"added_tokens\":[],\"model\":{\"vocab\":{\"a\x01\":0},\"merges\":[]}}",
        br#"{"pre_tokenizer":{],"decoder":{"type":"ByteLevel"},"added_tokens":[],"model":{"vocab":{"a":0},"merges":[]}}"#.as_slice(),
        br#"{"normalizer":{"bad":truX},"decoder":{"type":"ByteLevel"},"added_tokens":[],"model":{"vocab":{"a":0},"merges":[]}}"#.as_slice(),
        b"{\"extra\":\"bad\xFFutf8\",\"decoder\":{\"type\":\"ByteLevel\"},\"added_tokens\":[],\"model\":{\"vocab\":{\"a\":0},\"merges\":[]}}",
        br#"{"decoder":{"type":"ByteLevel"},"added_tokens":[],"model":{"vocab":{"a":0},"merges":["a",]}}"#.as_slice(),
        br#"{"decoder":{"type":"ByteLevel"},"added_tokens":[],"model":{"vocab":{"a":0},"merges":["\q"]}}"#.as_slice(),
        big_bad_merges.as_slice(),
        big_bad_utf8_merges.as_slice(),
        big_trailing_nested_arr.as_slice(),
    ] {
        assert!(token_bytes_fast(bad).is_none(), "malformed input must fall back");
        assert!(token_bytes(bad).is_err(), "malformed input must error via oracle");
    }
}

#[test]
fn with_digest_constructors_share_engine_cache_with_standard_constructors() {
    let raw = br#"{"version":"1.0","added_tokens":[{"id":2,"content":"<eos>","special":true}],"decoder":{"type":"ByteLevel"},"model":{"type":"BPE","vocab":{"a":0,"b":1,"<eos>":2},"merges":[]}}"#;
    let digest: [u8; 32] = Sha256::digest(raw).into();
    let e1 = GrammarEngine::from_package_with_digest(raw, digest, &[2], 4).unwrap();
    let e2 = GrammarEngine::from_package(raw, &[2], 4).unwrap();
    assert!(Arc::ptr_eq(&e1.0, &e2.0));

    let s1 = GrammarEngine::from_tokenizer_json_with_digest(raw, digest, 2, 4).unwrap();
    let s2 = GrammarEngine::from_tokenizer_json(raw, 2, 4).unwrap();
    assert!(Arc::ptr_eq(&s1.0, &s2.0));

    // Sample fingerprint distinguishes distinct payloads of identical or different length.
    let mut altered = raw.to_vec();
    altered[2] = b'V';
    assert_ne!(
        tokenizer_sample_fingerprint(raw),
        tokenizer_sample_fingerprint(&altered)
    );
}

#[test]
fn deepseek_v41_unmodified_tokenizer_builds_via_from_tokenizer_and_from_package() {
    let zst_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/deepseek-recipe/tokenizer.json.zst");
    let zst = std::fs::read(&zst_path).expect("read frozen DeepSeek V4.1 tokenizer fixture");
    let raw = zstd::stream::decode_all(zst.as_slice()).expect("decompress tokenizer");
    let tok = crate::Tokenizer::from_json(&raw).expect("load DeepSeek V4.1 Tokenizer");
    let words = tok.id_bound().div_ceil(32);

    let e_tok = GrammarEngine::from_tokenizer(&tok, &[1], words)
        .expect("from_tokenizer handles DeepSeek V4.1");
    let e_tok_cached = GrammarEngine::from_tokenizer(&tok, &[1], words).unwrap();
    assert!(Arc::ptr_eq(&e_tok.0, &e_tok_cached.0));
    let e_pkg = GrammarEngine::from_package(&raw, &[1], words)
        .expect("from_package handles unmodified DeepSeek V4.1 tokenizer");
    assert_eq!(e_tok.vocab_size(), e_pkg.vocab_size());
    assert_eq!(e_tok.mask_words(), words);

    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "city": { "type": "string" },
            "count": { "type": "integer" }
        },
        "required": ["city", "count"],
        "additionalProperties": false
    });
    let mut req = e_tok.request(schema).unwrap();
    let sample_json = r#"{"city":"Zurich","count":42}"#;
    let ids = tok.encode(sample_json).unwrap();
    let mut mask = vec![0u32; words];
    let bit_set = |m: &[u32], id: u32| (m[id as usize / 32] >> (id % 32)) & 1 != 0;

    // Every token in the encoded JSON must be permitted, while pad/control
    // framing tokens (`<｜▁pad▁｜>` = 2, `<think>` = 128821, `</think>` = 128822,
    // `｜DSML｜` = 128825) stay masked off even inside string values.
    for &id in &ids {
        assert_eq!(
            req.write_mask_into(&mut mask).unwrap(),
            GrammarMaskWrite::Tokens
        );
        assert!(bit_set(&mask, id), "token {id} must be allowed");
        for forbidden in [0u32, 2, 128821, 128822, 128825] {
            assert!(
                !bit_set(&mask, forbidden),
                "control/pad token {forbidden} must remain masked off"
            );
        }
        req.consume(id).unwrap();
    }
    // After the closing `}`, either EOS is permitted or the grammar reports
    // Complete and write_eos_only_mask permits exactly EOS (id 1).
    match req.write_mask_into(&mut mask).unwrap() {
        GrammarMaskWrite::Tokens => assert!(bit_set(&mask, 1)),
        GrammarMaskWrite::Complete => {
            req.write_eos_only_mask(&mut mask);
            assert!(bit_set(&mask, 1));
            assert_eq!(mask.iter().map(|w| w.count_ones()).sum::<u32>(), 1);
        }
    }
}

#[test]
fn speculative_consume_and_rollback_rewinds_across_completion_cleanly() {
    let raw = br#"{"version":"1.0","added_tokens":[{"id":4,"content":"<eos>","special":true}],"decoder":{"type":"ByteLevel"},"model":{"type":"BPE","vocab":{"{":0,"\"a\":1":1,"\"a\":2":2,"}":3,"<eos>":4},"merges":[]}}"#;
    let engine = GrammarEngine::from_package(raw, &[4], 1).unwrap();
    let schema = serde_json::json!({
        "type": "object",
        "properties": { "a": { "type": "integer", "enum": [1, 2] } },
        "required": ["a"],
        "additionalProperties": false
    });
    let mut req = engine.request(schema).unwrap();
    let mut mask = [0u32; 1];

    // Commit `{`.
    assert_eq!(
        req.write_mask_into(&mut mask).unwrap(),
        GrammarMaskWrite::Tokens
    );
    assert_ne!(mask[0] & (1 << 0), 0);
    req.consume(0).unwrap();

    // Speculatively consume `"a":1` and `}`, reaching completion.
    let mut before = [0u32; 1];
    assert_eq!(
        req.write_mask_into(&mut before).unwrap(),
        GrammarMaskWrite::Tokens
    );
    req.consume(1).unwrap();
    assert_eq!(
        req.write_mask_into(&mut mask).unwrap(),
        GrammarMaskWrite::Tokens
    );
    assert_ne!(mask[0] & (1 << 3), 0);
    req.consume(3).unwrap();
    let end_res = req.write_mask_into(&mut mask).unwrap();
    assert!(
        end_res == GrammarMaskWrite::Complete || (mask[0] & (1 << 4)) != 0,
        "closing brace must permit EOS or complete"
    );

    // Roll back both speculative tokens (even past Complete) and take the
    // alternate branch `"a":2` + `}`.
    req.rollback(2).unwrap();
    assert!(!req.is_complete());
    let mut after_rb = [0u32; 1];
    assert_eq!(
        req.write_mask_into(&mut after_rb).unwrap(),
        GrammarMaskWrite::Tokens
    );
    assert_eq!(after_rb, before);
    req.consume(2).unwrap();
    req.consume(3).unwrap();
    req.write_eos_only_mask(&mut mask);
    assert_eq!(mask[0], 1 << 4);
}

#[test]
fn forced_byte_accelerated_masks_match_unforced_parser_bit_for_bit() {
    let token_bytes: Vec<Vec<u8>> = vec![
        b"{".to_vec(),
        b"\"".to_vec(),
        b"name".to_vec(),
        b"\":\"".to_vec(),
        b"ok".to_vec(),
        b"\",\"count\":".to_vec(),
        b"1".to_vec(),
        b"2".to_vec(),
        b"}".to_vec(),
        b"\",\"c".to_vec(),
        b"ount\":".to_vec(),
        b"<eos>".to_vec(),
    ];
    let eos = 11u32;
    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "name": { "type": "string", "minLength": 1 },
            "count": { "type": "integer" }
        },
        "required": ["name", "count"],
        "additionalProperties": false
    });
    let engine = GrammarEngine::from_token_bytes(token_bytes.clone(), &[eos], Vec::new(), 1)
        .expect("build engine");
    let mut req = engine.request(schema.clone()).expect("build request");

    // Build an unforced reference `TokenParser` over the exact same TokEnv
    // that never invokes `force_bytes()`.
    let info = TokRxInfo::new(token_bytes.len() as u32, eos);
    let trie = TokTrie::from(&info, &token_bytes).with_eos_tokens(&[eos]);
    let env: TokEnv = Arc::new(ApproximateTokEnv::new(trie));
    let factory = ParserFactory::new_simple(&env).expect("ref factory");
    let top = TopLevelGrammar::from_json_schema(schema);
    let mut ref_parser = factory.create_parser(top).expect("ref parser");
    ref_parser.start_without_prompt();

    // Walk through both canonical and non-canonical split-token steps:
    // `{` `"` `name` `":"` `ok` `","c` `ount":` `1` `}`
    let trace = [0u32, 1, 2, 3, 4, 9, 10, 6, 8];
    let mut actual_mask = [0u32; 1];
    for (step_idx, &tok) in trace.iter().enumerate() {
        let mut ref_mask = [0u32; 1];
        let ref_done = ref_parser.check_stop().unwrap();
        let actual = req.write_mask_into(&mut actual_mask).unwrap();
        if ref_done {
            assert_eq!(actual, GrammarMaskWrite::Complete, "step {step_idx}");
            break;
        }
        let ref_vob = ref_parser.compute_mask().unwrap();
        copy_vob_into(&ref_vob, &mut ref_mask);
        assert_eq!(actual, GrammarMaskWrite::Tokens, "step {step_idx}");
        assert_eq!(
            actual_mask, ref_mask,
            "forced-byte lookahead mask must match unforced reference bit-for-bit at step {step_idx}"
        );
        req.consume(tok).unwrap();
        ref_parser.consume_token(tok).unwrap();
    }
    assert_eq!(
        req.write_mask_into(&mut actual_mask).unwrap(),
        GrammarMaskWrite::Complete
    );

    // Verify rollback from completion restores bit-identical forced bytes & mask.
    req.rollback(2).unwrap();
    ref_parser.rollback(2).unwrap();
    assert!(!req.is_complete());
    let mut ref_after_rb = [0u32; 1];
    copy_vob_into(&ref_parser.compute_mask().unwrap(), &mut ref_after_rb);
    assert_eq!(
        req.write_mask_into(&mut actual_mask).unwrap(),
        GrammarMaskWrite::Tokens
    );
    assert_eq!(actual_mask, ref_after_rb);
}

#[test]
fn forced_bytes_buf_inline_and_heap_spill_preserve_exact_bytes() {
    let empty = ForcedBytesBuf::new();
    assert!(empty.is_empty());
    assert_eq!(empty.len(), 0);
    let empty_vec = empty.into_vec();
    assert!(empty_vec.is_empty());
    assert_eq!(empty_vec.capacity(), 0);

    let mut buf = ForcedBytesBuf::new();
    let chunk = [b'a'; 128];
    buf.extend_from_slice(&chunk);
    buf.extend_from_slice(&chunk);
    assert_eq!(buf.len(), INLINE_FORCED_BYTES);
    assert!(matches!(buf, ForcedBytesBuf::Inline { .. }));

    // Pushing one more byte transitions transparently to Heap.
    buf.push(b'z');
    assert_eq!(buf.len(), INLINE_FORCED_BYTES + 1);
    assert!(matches!(buf, ForcedBytesBuf::Heap(_)));
    let v = buf.into_vec();
    assert_eq!(v.len(), INLINE_FORCED_BYTES + 1);
    assert!(v[..INLINE_FORCED_BYTES].iter().all(|&b| b == b'a'));
    assert_eq!(v[INLINE_FORCED_BYTES], b'z');

    // Direct extend_from_slice past inline capacity also spills cleanly.
    let mut buf2 = ForcedBytesBuf::new();
    buf2.push(b'{');
    buf2.extend_from_slice(&[b'x'; INLINE_FORCED_BYTES]);
    assert!(matches!(buf2, ForcedBytesBuf::Heap(_)));
    assert_eq!(buf2.as_slice()[0], b'{');
    assert_eq!(buf2.len(), INLINE_FORCED_BYTES + 1);
}

#[test]
fn cached_single_byte_tokens_matches_fresh_build_across_multiple_tokenizers() {
    let zst_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/deepseek-recipe/tokenizer.json.zst");
    let zst = std::fs::read(&zst_path).expect("read frozen DeepSeek V4.1 tokenizer fixture");
    let raw_dsv = zstd::stream::decode_all(zst.as_slice()).expect("decompress tokenizer");
    let tok_dsv = crate::Tokenizer::from_json(&raw_dsv).expect("load DeepSeek V4.1 Tokenizer");

    let raw_mini = br#"{"version":"1.0","added_tokens":[{"id":4,"content":"<eos>","special":true}],"decoder":{"type":"ByteLevel"},"model":{"type":"BPE","vocab":{"{":0,"\"":1,"a":2,"}":3,"<eos>":4},"merges":[]}}"#;
    let tok_mini = crate::Tokenizer::from_json(raw_mini).expect("load mini tokenizer");
    assert_ne!(tok_dsv.uid(), tok_mini.uid());

    // Exercise both primary (lock-free Static) and secondary (bounded Shared)
    // cache hits regardless of test execution order.
    for tok in [&tok_dsv, &tok_mini, &tok_dsv, &tok_mini] {
        let fresh = build_single_byte_tokens(tok);
        let cached = cached_single_byte_tokens(tok);
        assert_eq!(cached.lut, fresh.lut);
        assert_eq!(cached.full, fresh.full);
    }
    assert!(cached_single_byte_tokens(&tok_dsv).full);
    assert!(!cached_single_byte_tokens(&tok_mini).full);

    // Verify in-place forced_draft_tokens_with_mask matches structural prefix,
    // respects max_tokens cap, and truncates cleanly at stop_ids.
    let words = tok_dsv.id_bound().div_ceil(32);
    let engine = GrammarEngine::from_tokenizer(&tok_dsv, &[1], words).unwrap();
    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "long_deterministic_field_name": { "type": "string", "minLength": 1 }
        },
        "required": ["long_deterministic_field_name"],
        "additionalProperties": false
    });
    let mut req = engine.request(schema).unwrap();
    let mut mask = vec![0u32; words];
    assert_eq!(
        req.write_mask_into(&mut mask).unwrap(),
        GrammarMaskWrite::Tokens
    );
    let (full_tokens, full_bytes) = req
        .forced_draft_tokens_with_mask(&tok_dsv, 12, &[1], Some(&mask))
        .unwrap();
    assert!(full_tokens.len() >= 3, "got {full_tokens:?}");
    assert!(full_bytes >= "{\"long_deterministic_field_name\":\"".len());

    // Respects max_tokens cap.
    let (capped, capped_bytes) = req
        .forced_draft_tokens_with_mask(&tok_dsv, 2, &[1], Some(&mask))
        .unwrap();
    assert_eq!(capped, full_tokens[..2]);
    assert!(capped_bytes > 0);

    // Truncates cleanly before any caller stop_id.
    let stop_tok = full_tokens[1];
    let (stopped, _) = req
        .forced_draft_tokens_with_mask(&tok_dsv, 12, &[1, stop_tok], Some(&mask))
        .unwrap();
    assert_eq!(stopped, full_tokens[..1]);
}
