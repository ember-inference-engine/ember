use super::{with_tokenizer_threads, Tokenizer};
use std::fs::File;
use std::path::Path;

fn assert_tokenizers_identical(a: &Tokenizer, b: &Tokenizer, label: &str) {
    assert_eq!(a.vocab_len(), b.vocab_len(), "{label}: vocab_len");
    assert_eq!(a.id_space(), b.id_space(), "{label}: id_space");
    assert_eq!(a.id_bound(), b.id_bound(), "{label}: id_bound");
    assert_eq!(a.merges_len(), b.merges_len(), "{label}: merges_len");
    assert_eq!(
        a.has_close_provenance(),
        b.has_close_provenance(),
        "{label}: has_close_provenance"
    );
    assert_eq!(
        a.has_dsml_provenance(),
        b.has_dsml_provenance(),
        "{label}: has_dsml_provenance"
    );
    assert_eq!(
        a.channel_open_id(),
        b.channel_open_id(),
        "{label}: channel_open_id"
    );
    assert_eq!(
        a.channel_close_id(),
        b.channel_close_id(),
        "{label}: channel_close_id"
    );
    assert_eq!(
        a.added_tokens().len(),
        b.added_tokens().len(),
        "{label}: added_tokens len"
    );
    for (x, y) in a.added_tokens().iter().zip(b.added_tokens()) {
        assert_eq!((&x.content, x.id, x.special), (&y.content, y.id, y.special));
    }

    for id in 0..a.id_space() {
        assert_eq!(a.token(id), b.token(id), "{label}: token({id})");
        assert_eq!(
            a.token_bytes_slice(id),
            b.token_bytes_slice(id),
            "{label}: token_bytes_slice({id})"
        );
        assert_eq!(
            a.visible_plain_utf8(id),
            b.visible_plain_utf8(id),
            "{label}: visible_plain_utf8({id})"
        );
        assert_eq!(
            a.is_special(id),
            b.is_special(id),
            "{label}: is_special({id})"
        );
        assert_eq!(a.is_added(id), b.is_added(id), "{label}: is_added({id})");
        assert_eq!(
            a.is_visible_added(id),
            b.is_visible_added(id),
            "{label}: is_visible_added({id})"
        );
        assert_eq!(
            a.is_close_marker_token(id),
            b.is_close_marker_token(id),
            "{label}: is_close_marker_token({id})"
        );
        if let Some(bytes) = a.token_bytes_slice(id) {
            assert_eq!(
                a.direct_vocab.get(bytes),
                b.direct_vocab.get(bytes),
                "{label}: direct_vocab mismatch for id {id}"
            );
        }
    }
}

#[test]
fn fast_json_and_parallel_build_are_bit_identical_on_dsv41() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/deepseek-recipe/tokenizer.json.zst");
    let raw = zstd::stream::decode_all(File::open(fixture).expect("open dsv41 tokenizer"))
        .expect("decompress dsv41 tokenizer");

    let serde_serial = with_tokenizer_threads(1, || Tokenizer::from_json_with_fast(&raw, false))
        .expect("serde serial load");
    let fast_serial = with_tokenizer_threads(1, || Tokenizer::from_json_with_fast(&raw, true))
        .expect("fast serial load");
    let fast_parallel = with_tokenizer_threads(8, || Tokenizer::from_json_with_fast(&raw, true))
        .expect("fast parallel load");

    assert_tokenizers_identical(&serde_serial, &fast_serial, "serde_serial vs fast_serial");
    assert_tokenizers_identical(
        &serde_serial,
        &fast_parallel,
        "serde_serial vs fast_parallel",
    );

    let probes = [
        "fn solve_2026(x: usize) -> Vec<u32> { vec![x as u32; 42] }\n",
        "   indented\tline  with 1234567890 and superlongidentifier_0123456789abcdef_xyz\n",
        "中文测试 日本語テスト 😀🚀 <｜DSML｜invoke name=\"bash\">",
    ];
    for probe in probes {
        let want = serde_serial.encode_prompt_with_edges(probe, &[]).unwrap();
        assert_eq!(
            fast_serial.encode_prompt_with_edges(probe, &[]).unwrap(),
            want
        );
        assert_eq!(
            fast_parallel.encode_prompt_with_edges(probe, &[]).unwrap(),
            want
        );
        assert_eq!(
            fast_parallel.encode(probe).unwrap(),
            serde_serial.encode(probe).unwrap()
        );
    }
}

#[test]
fn fast_json_handles_escapes_duplicates_array_merges_and_non_vocab_symbols() {
    let cases = [
        // Escapes, surrogate pair emoji, duplicate vocab key, NUL merge, array merge,
        // non-vocab intermediate merge ("ab" not in vocab, "abc" in vocab), duplicate merge.
        r#"{
            "added_tokens": [
                {"id": 100, "content": "<|special|>", "special": true},
                {"id": 101, "content": "</think>", "special": false}
            ],
            "model": {
                "type": "BPE",
                "vocab": {
                    "a": 0,
                    "b": 1,
                    "c": 2,
                    "a": 3,
                    "abc": 4,
                    "\"": 5,
                    "\\": 6,
                    "/": 7,
                    "\b\f\n\r\t": 8,
                    "\u0041\uD83D\uDE00": 9
                },
                "merges": [
                    "a\u0000b",
                    ["ab", "c"],
                    "a b",
                    ["\"", "\\"]
                ]
            }
        }"#,
        // SentencePiece + byte_fallback + pretty-printed whitespace.
        "{\r\n\
            \"normalizer\": {\"type\": \"Replace\", \"pattern\": {\"String\": \" \"}, \"content\": \"\u{2581}\"},\r\n\
            \"model\": {\r\n\
                \"type\": \"BPE\",\r\n\
                \"byte_fallback\": true,\r\n\
                \"vocab\": {\r\n\
                    \"\u{2581}\": 0,\r\n\
                    \"h\": 1,\r\n\
                    \"i\": 2,\r\n\
                    \"\u{2581}h\": 3,\r\n\
                    \"\u{2581}hi\": 4,\r\n\
                    \"<0xF0>\": 5,\r\n\
                    \"<0x9F>\": 6,\r\n\
                    \"<0x98>\": 7,\r\n\
                    \"<0x80>\": 8\r\n\
                },\r\n\
                \"merges\": [\r\n\
                    [\"\u{2581}\", \"h\"],\r\n\
                    \"\u{2581}h i\"\r\n\
                ]\r\n\
            }\r\n\
        }",
        // Empty vocab / omitted merges.
        r#"{"model": {"type": "BPE", "vocab": {}}}"#,
    ];

    for (idx, doc) in cases.iter().enumerate() {
        let bytes = doc.as_bytes();
        let want = Tokenizer::from_json_with_fast(bytes, false).expect("serde load");
        let got = Tokenizer::from_json_with_fast(bytes, true).expect("fast load");
        assert_tokenizers_identical(&want, &got, &format!("case {idx}"));
    }

    // Verify encoding matches on non-vocab intermediate merge and SentencePiece fallback.
    let sp = Tokenizer::from_json_with_fast(cases[1].as_bytes(), true).unwrap();
    let sp_want = Tokenizer::from_json_with_fast(cases[1].as_bytes(), false).unwrap();
    assert_eq!(
        sp.encode(" hi😀").unwrap(),
        sp_want.encode(" hi😀").unwrap()
    );
}

#[test]
fn fast_json_falls_back_with_exact_errors_on_malformed_inputs() {
    let malformed: &[&[u8]] = &[
        br#"{"model":{"vocab":{"a":0,}}}"#,
        br#"{"model":{"vocab":{"a":01}}}"#,
        br#"{"model":{"vocab":{"a":-1}}}"#,
        br#"{"model":{"vocab":{"a":1.5}}}"#,
        br#"{"model":{"vocab":{"a":4294967296}}}"#,
        br#"{"model":{"vocab":{"\x":0}}}"#,
        br#"{"model":{"vocab":{"\uD800":0}}}"#,
        br#"{"model":{"vocab":{"\uDC00":0}}}"#,
        b"{\"model\":{\"vocab\":{\"a\x01b\":0}}}",
        b"{\"model\":{\"vocab\":{\"a\xffb\":0}}}",
        br#"{"model":{"vocab":{"a":0},"merges":["onlyone"]}}"#,
        br#"{"model":{"vocab":{"a":0,"b":1},"merges":["a b c"]}}"#,
        br#"{"model":{"vocab":{"a":0,"b":1},"merges":[["a b","c"]]}}"#,
        br#"{"model":{"vocab":{"a":0,"b":1},"merges":[["a"]]}}"#,
        br#"{"model":{"vocab":{"a":0,"b":1},"merges":[["a","b","c"]]}}"#,
        br#"{"model":{"vocab":{"a":0},"merges":["a b",]}}"#,
        br#"{"model":{"vocab":{"a":0}}} trailing"#,
        br#"{"model":{"merges":[]}}"#,
        br#"{"model":{"vocab":{"a":0}},"model":{"vocab":{"b":1}}}"#,
        br#"{"model":{"vocab":{"a":0},"vocab":{"b":1}}}"#,
    ];

    for (idx, bytes) in malformed.iter().enumerate() {
        let want = Tokenizer::from_json_with_fast(bytes, false)
            .err()
            .expect("serde must fail")
            .to_string();
        let got = Tokenizer::from_json_with_fast(bytes, true)
            .err()
            .expect("fast path must fail")
            .to_string();
        assert_eq!(got, want, "malformed case {idx}");
    }
}

#[test]
fn parallel_build_handles_large_synthetic_duplicates_and_invalid_merge_precedence() {
    // 5,000 entries crosses every parallel threshold (vocab >= 4096, merges >= 4096,
    // direct_vocab >= 4096, decode_tables >= 4096) and exercises duplicate vocab keys,
    // duplicate merge rules, and non-vocab intermediates across chunk boundaries.
    let mut vocab_parts = Vec::with_capacity(5050);
    for b in 0x21u8..=0x7eu8 {
        let ch = b as char;
        let esc = match ch {
            '"' => "\\\"".to_owned(),
            '\\' => "\\\\".to_owned(),
            _ => ch.to_string(),
        };
        vocab_parts.push(format!("\"{esc}\":{}", b - 0x21));
    }
    let mut next_id = 200u32;
    let mut merge_parts = Vec::with_capacity(5000);
    for i in 0..4950u32 {
        let tok = format!("t{i:04}");
        vocab_parts.push(format!("\"{tok}\":{next_id}"));
        next_id += 1;
        // Pair two existing tokens; repeat rank 0 late to test duplicate merge overwrite.
        let left = if i == 0 {
            "t".to_owned()
        } else {
            format!("t{:04}", i - 1)
        };
        let right = format!("{}", (b'a' + (i % 26) as u8) as char);
        merge_parts.push(format!("\"{left} {right}\""));
    }
    // Duplicate vocab key overriding an early entry from another chunk.
    vocab_parts.push(format!("\"t0000\":{next_id}"));
    // Duplicate merge rule overriding rank 0 from another chunk.
    merge_parts.push("\"t a\"".to_owned());

    let doc = format!(
        "{{\"model\":{{\"type\":\"BPE\",\"vocab\":{{{}}},\"merges\":[{}]}}}}",
        vocab_parts.join(","),
        merge_parts.join(","),
    );
    let bytes = doc.as_bytes();

    let serde_t1 = with_tokenizer_threads(1, || Tokenizer::from_json_with_fast(bytes, false))
        .expect("serde t1");
    let fast_t1 =
        with_tokenizer_threads(1, || Tokenizer::from_json_with_fast(bytes, true)).expect("fast t1");
    let fast_t8 =
        with_tokenizer_threads(8, || Tokenizer::from_json_with_fast(bytes, true)).expect("fast t8");

    assert_tokenizers_identical(&serde_t1, &fast_t1, "synthetic serde vs fast t1");
    assert_tokenizers_identical(&serde_t1, &fast_t8, "synthetic serde vs fast t8");
    assert_eq!(
        fast_t8.token(200),
        None,
        "superseded duplicate vocab id removed"
    );
    assert_eq!(fast_t8.token(next_id), Some("t0000"));

    // Verify earliest-rank invalid merge error wins even when multiple chunks have invalid entries.
    merge_parts[100] = "\"bad_early\"".to_owned();
    merge_parts[4000] = "\"bad_late\"".to_owned();
    let bad_doc = format!(
        "{{\"model\":{{\"type\":\"BPE\",\"vocab\":{{{}}},\"merges\":[{}]}}}}",
        vocab_parts.join(","),
        merge_parts.join(","),
    );
    let err_t1 = with_tokenizer_threads(1, || {
        Tokenizer::from_json_with_fast(bad_doc.as_bytes(), false)
    })
    .err()
    .expect("must fail")
    .to_string();
    let err_t8 = with_tokenizer_threads(8, || {
        Tokenizer::from_json_with_fast(bad_doc.as_bytes(), true)
    })
    .err()
    .expect("must fail")
    .to_string();
    assert_eq!(err_t8, err_t1);
    assert!(err_t8.contains("merge 100 is not a pair"), "err={err_t8}");
}

#[test]
fn speculative_layout_falls_back_cleanly_on_decoy_vocab_key_and_cert_matches_oracle() {
    // Include decoy vocab keys mimicking `},"merges":[` and `","` to prove
    // speculative layout guesses never mis-parse and fall back identically.
    let mut vocab_parts = Vec::with_capacity(4200);
    for b in 0x21u8..=0x7eu8 {
        let ch = b as char;
        let esc = match ch {
            '"' => "\\\"".to_owned(),
            '\\' => "\\\\".to_owned(),
            _ => ch.to_string(),
        };
        vocab_parts.push(format!("\"{esc}\":{}", b - 0x21));
    }
    vocab_parts.push(r#""},\"merges\":[\"":150"#.to_owned());
    vocab_parts.push(r#""ab":151"#.to_owned());
    vocab_parts.push(r#""ba":152"#.to_owned());
    vocab_parts.push(r#""abab":153"#.to_owned());
    vocab_parts.push(r#""aa":154"#.to_owned());
    vocab_parts.push(r#""aaa":155"#.to_owned());
    vocab_parts.push(r#""aaaa":156"#.to_owned());
    vocab_parts.push(r#""cd":157"#.to_owned());
    vocab_parts.push(r#""abcd":158"#.to_owned());
    vocab_parts.push(r#""bc":159"#.to_owned());
    vocab_parts.push(r#""abc":160"#.to_owned());
    for i in 0..4100u32 {
        vocab_parts.push(format!("\"z{i:04}\":{}", 200 + i));
    }

    // Craft adversarial merges:
    // - rank 0: "b c" -> "bc" interferes across the "ab"|"cd" seam!
    // - rank 1: "a b" -> "ab"
    // - rank 2: "c d" -> "cd"
    // - rank 3: "ab cd" -> "abcd" (MUST NOT be admitted to direct_vocab because "bc" fires at rank 0!)
    // - rank 4: "a a" -> "aa"
    // - rank 5: "aa a" -> "aaa"
    // - rank 6: "aa aa" -> "aaaa" (du == dv tie! merges left-to-right to [aa, aa] -> [aaaa])
    // - rank 7: "ab ab" -> "abab" (du == dv tie! "ba" has rank 8 > 1, so valid)
    // - rank 8: "b a" -> "ba"
    // - rank 9: "ab c" -> "abc" (multi-seam interference via rank 0 "b c"!)
    let mut merge_parts = vec![
        "\"b c\"".to_owned(),
        "\"a b\"".to_owned(),
        "\"c d\"".to_owned(),
        "\"ab cd\"".to_owned(),
        "\"a a\"".to_owned(),
        "\"aa a\"".to_owned(),
        "\"aa aa\"".to_owned(),
        "\"ab ab\"".to_owned(),
        "\"b a\"".to_owned(),
        "\"ab c\"".to_owned(),
    ];
    for i in 0..4090u32 {
        merge_parts.push(format!("\"z {:04}\"", i));
    }

    let doc = format!(
        "{{\"model\":{{\"type\":\"BPE\",\"vocab\":{{{}}},\"merges\":[{}]}}}}",
        vocab_parts.join(","),
        merge_parts.join(","),
    );
    let bytes = doc.as_bytes();
    let want = with_tokenizer_threads(1, || Tokenizer::from_json_with_fast(bytes, false))
        .expect("serde load");
    let got = with_tokenizer_threads(8, || Tokenizer::from_json_with_fast(bytes, true))
        .expect("fast parallel load");
    assert_tokenizers_identical(&want, &got, "adversarial decoy + seam interference");

    // Explicit direct_vocab spot checks against exact BPE merge_by_rank:
    assert_eq!(
        got.direct_vocab.get(b"abcd"),
        None,
        "seam-blocked abcd must not be direct"
    );
    assert_eq!(
        got.direct_vocab.get(b"abc"),
        None,
        "seam-blocked abc must not be direct"
    );
    assert_eq!(
        got.direct_vocab.get(b"aaaa"),
        Some(156),
        "leftmost-tie aaaa must be direct"
    );
    assert_eq!(
        got.direct_vocab.get(b"abab"),
        Some(153),
        "abab must be direct"
    );
    assert_eq!(got.encode("abcd").unwrap(), want.encode("abcd").unwrap());
    assert_eq!(got.encode("aaaa").unwrap(), want.encode("aaaa").unwrap());
    assert_eq!(got.encode("abab").unwrap(), want.encode("abab").unwrap());
}
