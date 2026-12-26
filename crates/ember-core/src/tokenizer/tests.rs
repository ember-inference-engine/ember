mod from_json_parity;
mod prompt_pieces;

/// Model output must not carry control tokens. `decode` prints them on purpose
/// (a prompt is built from them); `decode_visible` is what a client sees.
#[test]
fn visible_output_drops_special_tokens() {
    let json = r#"{
        "model": {"vocab": {"<|im_end|>": 5, "hi": 7}, "type": "BPE"},
        "added_tokens": [
            {"id": 5, "content": "<|im_end|>", "special": true},
            {"id": 7, "content": "hi", "special": false}
        ],
        "pre_tokenizer": null, "decoder": null
    }"#;
    let tok = Tokenizer::from_json(json.as_bytes()).expect("tokenizer");
    assert_eq!(tok.decode(&[7, 5]).unwrap(), "hi<|im_end|>");
    assert_eq!(tok.decode_visible(&[7, 5]).unwrap(), "hi");
}

/// Added tokens above the base BPE map must count toward the id bound; a
/// raw-id request for such a token is inside the package vocabulary.
#[test]
fn id_bound_includes_added_tokens_above_the_base_map() {
    let json = r#"{
        "model": {"vocab": {"a": 0, "b": 1}, "type": "BPE"},
        "added_tokens": [
            {"id": 90, "content": "<special>", "special": true}
        ],
        "pre_tokenizer": null, "decoder": null
    }"#;
    let tok = Tokenizer::from_json(json.as_bytes()).expect("tokenizer");
    assert_eq!(tok.vocab_len(), 2);
    assert_eq!(tok.id_bound(), 91);
}

use super::*;

/// A tiny hand-built tokenizer: enough to exercise the pipeline.
fn tiny() -> Tokenizer {
    let json = serde_json::json!({
        "version": "1.0",
        "added_tokens": [
            {"id": 5, "content": "<|im_start|>", "special": true}
        ],
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": BYTE_LEVEL_PATTERN}}
        ]},
        "model": {
            "type": "BPE",
            "vocab": {
                "a": 0, "b": 1, "c": 2, "ab": 3, "abc": 4,
                "\u{0120}": 6, "\u{0120}h": 7, "h": 8, "i": 9,
                "\u{0120}hi": 10
            },
            "merges": ["a b", "ab c", "\u{0120} h", "\u{0120}h i"]
        }
    });
    Tokenizer::from_json(&serde_json::to_vec(&json).unwrap()).unwrap()
}

/// A caller that already proved a prefix starts the piece scan at that
/// cut; every later cut is still the full table's suffix.
#[test]
fn cut_offsets_from_a_known_cut_are_the_full_table_suffix() {
    let tok = tiny();
    let text = "abc<|im_start|>abc hi abc";
    let ranges = std::iter::once(3..15).collect::<Vec<_>>();
    let full: Vec<_> = tok
        .encode_prompt_with_edges(text, &ranges)
        .expect("full encode")
        .edges
        .into_iter()
        .map(|(byte, _)| byte)
        .collect();
    for (index, &from) in full.iter().enumerate() {
        for limit in from..=text.len() {
            let end = full.partition_point(|&byte| byte <= limit);
            assert_eq!(
                tok.prompt_cut_offsets_from(text, &ranges, from, limit)
                    .expect("from a cut"),
                full[index..end],
                "bytes {from}..={limit}"
            );
        }
    }
    assert!(
        tok.prompt_cut_offsets_from(text, &ranges, 1, text.len())
            .is_err(),
        "a byte inside a piece is not a cut"
    );
}

#[test]
fn id_space_covers_holes_and_added_tokens() {
    let tok = tiny();
    // Base ids 0..=10 with id 5 added; no holes below 10 here.
    assert_eq!(tok.id_space(), 11);
    let holed = Tokenizer::from_json(
        br#"{"model":{"vocab":{"a":0,"z":9},"type":"BPE"},
             "added_tokens":[{"id":12,"content":"<eos>","special":true}],
             "pre_tokenizer":null,"decoder":null}"#,
    )
    .expect("tokenizer");
    assert_eq!(holed.vocab_len(), 2);
    assert_eq!(holed.id_space(), 13);
    assert_eq!(holed.token(9), Some("z"));
    assert_eq!(holed.token(12), Some("<eos>"));
}

#[test]
fn byte_tables_round_trip() {
    let (enc, dec) = byte_tables();
    for b in 0..=255u8 {
        assert_eq!(dec[enc[b as usize] as usize], u16::from(b));
    }
}

#[test]
fn bpe_rank_and_leftmost_ties_govern_direct_vocab_hits() {
    // Both aaa and aab have vocab IDs and a final merge rule. But the
    // leftmost aa leaves [aa, a], never [a, aa]; aab depends on rank.
    for (first, second, aab_ids) in [("a a", "a b", &[4][..]), ("a b", "a a", &[0, 3][..])] {
        let json = serde_json::json!({"model": {
            "vocab": {"a": 0, "b": 1, "aa": 2, "ab": 3, "aab": 4, "aaa": 5},
            "merges": [first, second, "aa b", "a aa"]
        }});
        let tok = Tokenizer::from_json(&serde_json::to_vec(&json).unwrap()).unwrap();
        for n in 0..4 {
            // Each extra leading pair emits one aa without changing the
            // tail. Longer pieces take the ordinary BPE path.
            for (tail, ids) in [("aab", aab_ids), ("aaa", &[2, 0])] {
                let piece = "aa".repeat(n) + tail;
                let mut expected = vec![2; n];
                expected.extend_from_slice(ids);
                assert_eq!(tok.encode(&piece).unwrap(), expected, "{first}: {piece}");
            }
        }
    }
}

/// A package's signed control-token id is authoritative: the range may
/// spell a string this tokenizer carries at another id (the live
/// checkpoint's image marker), and the declared id still encodes. A
/// declaration for an id the tokenizer cannot name, or for a range the
/// renderer did not mark, is refused.
#[test]
fn a_declared_control_id_wins_over_the_range_spelling() {
    let t = tiny();
    let text = "abc<|image|>hi";
    let control = 3..12;
    let ranges = [control.clone()];
    let error = t
        .encode_prompt(text, &ranges)
        .expect_err("the spelling is not in the added vocabulary")
        .to_string();
    assert!(error.contains("<|image|>"), "{error}");
    let declared = [DeclaredControl {
        range: control.clone(),
        id: 5,
    }];
    let ids = t
        .encode_prompt_with_declared(text, &ranges, &declared)
        .expect("the declared id resolves");
    assert_eq!(ids[1], 5);
    let tokenizer_spelling = 3..15;
    assert_eq!(
        ids,
        t.encode_prompt("abc<|im_start|>hi", &[tokenizer_spelling])
            .expect("the tokenizer's own spelling"),
        "the declared prompt is token-for-token the tokenizer's spelling"
    );

    let missing = [DeclaredControl {
        range: control,
        id: 99,
    }];
    let error = t
        .encode_prompt_with_declared(text, &ranges, &missing)
        .expect_err("an id the tokenizer cannot name is refused")
        .to_string();
    assert!(error.contains("has no such token"), "{error}");

    let stray = [DeclaredControl { range: 0..3, id: 5 }];
    let error = t
        .encode_prompt_with_declared(text, &ranges, &stray)
        .expect_err("a declaration outside the marked ranges is refused")
        .to_string();
    assert!(error.contains("not a control-token range"), "{error}");
}

#[test]
fn added_tokens_match_before_pretokenization() {
    let t = tiny();
    assert_eq!(t.encode("<|im_start|>abc").unwrap(), vec![5, 4]);
}

#[test]
fn space_becomes_the_byte_level_marker() {
    let t = tiny();
    assert_eq!(t.encode(" hi").unwrap(), vec![10]);
}

#[test]
fn decode_reverses_the_byte_level_map() {
    let t = tiny();
    let ids = t.encode(" hi").unwrap();
    assert_eq!(t.decode(&ids).unwrap(), " hi");
    assert_eq!(t.decode(&[5]).unwrap(), "<|im_start|>");
}

#[test]
fn token_bytes_matches_decode_per_token() {
    let t = tiny();
    // GPT-2 byte-level: the space marker maps back to a space byte.
    assert_eq!(t.token_bytes(7).unwrap(), b" h".to_vec());
    // Special tokens are verbatim.
    assert_eq!(t.token_bytes(5).unwrap(), b"<|im_start|>".to_vec());
    // An id past the vocab has no bytes; a logprob entry must fail on it.
    assert_eq!(t.token_bytes(999), None);
}

/// A DeepSeek-style `Sequence` split: reading only the first regex dropped
/// every non-digit character, so this encoded as `[12]` (digits alone)
/// instead of `[ab, 12]`.
#[test]
fn a_sequence_pre_tokenizer_keeps_every_declared_split() {
    let json = r#"{
        "model": {
            "type": "BPE",
            "vocab": {"a": 0, "b": 1, "ab": 2, "1": 3, "2": 4, "12": 5},
            "merges": ["a b", "1 2"]
        },
        "added_tokens": [],
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": "[0-9]+"}, "behavior": "Isolated"},
                {"type": "Split", "pattern": {"Regex": "[a-z]+"}, "behavior": "Isolated"}
            ]
        },
        "normalizer": null, "decoder": null
    }"#;
    let tok = Tokenizer::from_json(json.as_bytes()).expect("tokenizer");
    assert_eq!(tok.encode("ab12").unwrap(), vec![2, 5]);
}

/// The pretokenizer leaves bytes between its matches alone. A ZWJ between
/// two emoji is such a span; dropping it changed every emoji prompt's ids.
#[test]
fn pretokenizer_gaps_stay_in_the_stream() {
    let json = r#"{
        "model": {"type": "BPE", "vocab": {
            "G": 0, "\u0120": 1, "G\u0120": 2
        }, "merges": ["G \u0120"]},
        "added_tokens": [],
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": "[A-Z]+"}, "behavior": "Isolated"}
        ]},
        "normalizer": null, "decoder": null
    }"#;
    let tok = Tokenizer::from_json(json.as_bytes()).expect("tokenizer");
    // `G G` matches only the two G runs; the space between them is a gap
    // and must still be encoded.
    assert_eq!(tok.encode("G G").unwrap(), vec![0, 1, 0]);
    let full = tok.encode_prompt_with_edges("G G", &[]).unwrap();
    assert_eq!(full.edges, [(0, 0), (1, 1), (2, 2), (3, 3)]);
}

/// A tokenizer with a digit split, then the published word pattern's
/// `\s+(?!\S)|\s+` tail.
fn lookahead_tokenizer() -> Tokenizer {
    let json = r#"{
        "model": {"type": "BPE", "vocab": {
            "\u0120": 0, "\u0120\u0120": 1, "a": 2, "b": 3, "\u0120a": 4,
            "\u0120ab": 5, "ab": 6, "1": 7, "2": 8, "12": 9
        }, "merges": ["\u0120 a", "\u0120a b", "a b", "\u0120 \u0120", "1 2"]},
        "added_tokens": [],
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": "[0-9]+"}, "behavior": "Isolated"},
            {"type": "Split", "pattern": {"Regex": " ?[a-z]+|\\s+(?!\\S)|\\s+"},
             "behavior": "Isolated"}
        ]},
        "normalizer": null, "decoder": null
    }"#;
    Tokenizer::from_json(json.as_bytes()).expect("tokenizer")
}

/// `\s+(?!\S)` backtracks one space off a run that a word follows, so the
/// word takes its leading space. Matching `\s+` alone encoded `"  ab"` as
/// `[ĠĠ, ab]` (#998 c47852).
#[test]
fn a_space_run_before_a_word_leaves_its_last_space_to_the_word() {
    let t = lookahead_tokenizer();
    assert_eq!(t.encode("  ab").unwrap(), vec![0, 5]);
    // At the end of the text nothing follows, so the run stays whole.
    assert_eq!(t.encode("ab  ").unwrap(), vec![6, 1]);
}

/// The splits run in order: the digit split ends the space run's piece
/// before the word pattern sees it, so the run is not cut. One union
/// regex over both splits saw the digits after it.
#[test]
fn sequence_splits_apply_one_after_another() {
    let t = lookahead_tokenizer();
    assert_eq!(t.encode("  12").unwrap(), vec![1, 9]);
}

#[test]
fn sentencepiece_byte_fallback_tokens_are_single_bytes() {
    let json = r#"{
        "model": {
            "vocab": {"<0x9B>": 1, "▁red": 2},
            "byte_fallback": true
        },
        "normalizer": {"type": "Replace", "pattern": {"String": " "},
                       "content": "\u2581"},
        "added_tokens": [], "pre_tokenizer": null, "decoder": null
    }"#;
    let tok = Tokenizer::from_json(json.as_bytes()).expect("tokenizer");
    assert_eq!(tok.token_bytes(1).unwrap(), vec![0x9B]);
    assert_eq!(tok.token_bytes(2).unwrap(), b" red".to_vec());
}

/// SentencePiece BPE with `byte_fallback`: characters in the vocabulary
/// merge normally even when the same pre-tokenizer piece also carries an
/// out-of-vocabulary Unicode character that falls back to `<0xNN>` bytes.
#[test]
fn sentencepiece_merges_and_byte_fallback_encode_mixed_pieces() {
    let json = r#"{
        "model": {
            "type": "BPE",
            "vocab": {
                "▁": 0, "h": 1, "i": 2, "▁h": 3, "▁hi": 4,
                "<0xF0>": 10, "<0x9F>": 11, "<0x9A>": 12, "<0x80>": 13
            },
            "merges": [["▁", "h"], ["▁h", "i"]],
            "byte_fallback": true
        },
        "normalizer": {"type": "Replace", "pattern": {"String": " "},
                       "content": "\u2581"},
        "added_tokens": [], "pre_tokenizer": null, "decoder": null
    }"#;
    let tok = Tokenizer::from_json(json.as_bytes()).expect("tokenizer");
    // U+1F680 ('🚀') encodes to UTF-8 bytes F0 9F 9A 80.
    assert_eq!(tok.encode(" hi🚀").unwrap(), vec![4, 10, 11, 12, 13]);
    assert_eq!(tok.decode(&[4, 10, 11, 12, 13]).unwrap(), " hi🚀");
}

/// Multi-segment prompts whose individual segments are all smaller than
/// `PARALLEL_SEGMENT_BYTES` parallelize across segments and produce
/// identical ids and edges to the sequential path.
#[test]
fn multi_segment_parallel_matches_sequential_ids_and_edges() {
    let t = tiny();
    let mut text = String::new();
    let mut ranges = Vec::new();
    for _ in 0..80 {
        text.push_str(&"abc hi ".repeat(70)); // ~490 B per segment (< 32 KiB)
        let start = text.len();
        text.push_str("<|im_start|>");
        ranges.push(start..text.len());
    }
    text.push_str("abc hi");

    let seq_full = with_tokenizer_threads(1, || t.encode_prompt_with_edges(&text, &ranges))
        .expect("sequential full");
    let par_full = with_tokenizer_threads(4, || t.encode_prompt_with_edges(&text, &ranges))
        .expect("parallel full");
    assert_eq!(par_full.ids, seq_full.ids);
    assert_eq!(par_full.edges, seq_full.edges);

    let tail_start = ranges.last().expect("ranges").end;
    let seq_tail = with_tokenizer_threads(1, || {
        t.encode_prompt_with_tail_edges(&text, &ranges, tail_start)
    })
    .expect("sequential tail");
    let par_tail = with_tokenizer_threads(4, || {
        t.encode_prompt_with_tail_edges(&text, &ranges, tail_start)
    })
    .expect("parallel tail");
    assert_eq!(par_tail.ids, seq_full.ids);
    assert_eq!(par_tail.edges, seq_tail.edges);
    assert!(
        par_tail.edges.len() < seq_full.edges.len() / 10,
        "tail-only edges drop earlier plain-segment piece edges: {} vs {}",
        par_tail.edges.len(),
        seq_full.edges.len()
    );
    // Every structural range boundary and every piece boundary at/after `tail_start` survives.
    for range in &ranges {
        assert!(par_tail
            .edges
            .binary_search_by_key(&range.start, |(b, _)| *b)
            .is_ok());
        assert!(par_tail
            .edges
            .binary_search_by_key(&range.end, |(b, _)| *b)
            .is_ok());
    }
    let full_tail: Vec<_> = seq_full
        .edges
        .iter()
        .copied()
        .filter(|&(b, _)| b >= tail_start)
        .collect();
    let par_tail_slice: Vec<_> = par_tail
        .edges
        .iter()
        .copied()
        .filter(|&(b, _)| b >= tail_start)
        .collect();
    assert_eq!(par_tail_slice, full_tail);
}

#[test]
fn deepseek_ascii_state_machine_matches_regex_exhaustively_and_across_safe_cuts() {
    let splits = [
        Split::new(DEEPSEEK_V41_SPLIT_0).unwrap(),
        Split::new(DEEPSEEK_V41_SPLIT_1).unwrap(),
        Split::new(DEEPSEEK_V41_SPLIT_2_LITERAL).unwrap(),
    ];
    assert!(is_deepseek_v41_splits(&[
        DEEPSEEK_V41_SPLIT_0,
        DEEPSEEK_V41_SPLIT_1,
        DEEPSEEK_V41_SPLIT_2_LITERAL,
    ]));
    assert!(is_deepseek_v41_splits(&[
        DEEPSEEK_V41_SPLIT_0,
        DEEPSEEK_V41_SPLIT_1,
        DEEPSEEK_V41_SPLIT_2_ESCAPED,
    ]));
    // Representative character from every distinct ASCII class (11^4 = 14,641 strings).
    let alphabet: [u8; 11] = [
        b'\x00', b'\t', b'\n', b'\r', 0x0b, b' ', b'0', b'a', b'!', b'_', 0x7f,
    ];
    let mut fast = Vec::new();
    let mut exact = Vec::new();
    let mut buf = [0u8; 4];
    for len in 1..=4 {
        let total = alphabet.len().pow(len as u32);
        for mut code in 0..total {
            for slot in &mut buf[..len] {
                *slot = alphabet[code % alphabet.len()];
                code /= alphabet.len();
            }
            let text = std::str::from_utf8(&buf[..len]).unwrap();
            fast.clear();
            exact.clear();
            let _ = visit_deepseek_ascii_pieces(text, 0, &mut |r| {
                fast.push(r);
                ControlFlow::<()>::Continue(())
            });
            let _ = visit_split_pieces(&splits, text, 0, &mut |r| {
                exact.push(r);
                ControlFlow::<()>::Continue(())
            });
            assert_eq!(fast, exact, "ASCII state machine drifted on {text:?}");
            for cut in 1..len {
                if is_deepseek_safe_cut(&buf[..len], cut) {
                    let mut cut_pieces = Vec::new();
                    let _ = visit_split_pieces(&splits, &text[..cut], 0, &mut |r| {
                        cut_pieces.push(r);
                        ControlFlow::<()>::Continue(())
                    });
                    let _ = visit_split_pieces(&splits, &text[cut..], cut, &mut |r| {
                        cut_pieces.push(r);
                        ControlFlow::<()>::Continue(())
                    });
                    assert_eq!(
                        cut_pieces, exact,
                        "is_deepseek_safe_cut drifted on {text:?} at cut {cut}"
                    );
                }
            }
        }
    }

    // Mixed ASCII + CJK + emoji + combining marks + Unicode digits across
    // every single `is_deepseek_safe_cut` position.
    let mixed = concat!(
        "fn alpha_123() {\n",
        "    let x = \"hello — 世界 😀\";\n",
        "123456789\n",
        "a\u{0301}b 0\u{0661}2 \u{0661}0\n",
        "  !!foo\r\n",
        "    \n",
        "    bar_baz\n",
        "    \t!x\n",
        "\"k\":\"v—w\"\n",
        "end99\n",
        "Z"
    )
    .repeat(6);
    let mut whole = Vec::new();
    let _ = visit_split_pieces(&splits, &mixed, 0, &mut |r| {
        whole.push(r);
        ControlFlow::<()>::Continue(())
    });
    let mixed_bytes = mixed.as_bytes();
    for cut in 1..mixed_bytes.len().min(220) {
        if is_deepseek_safe_cut(mixed_bytes, cut) {
            let mut split_pair = Vec::new();
            let _ = visit_split_pieces(&splits, &mixed[..cut], 0, &mut |r| {
                split_pair.push(r);
                ControlFlow::<()>::Continue(())
            });
            let _ = visit_split_pieces(&splits, &mixed[cut..], cut, &mut |r| {
                split_pair.push(r);
                ControlFlow::<()>::Continue(())
            });
            assert_eq!(
                split_pair, whole,
                "is_deepseek_safe_cut drifted on mixed UTF-8 at byte {cut}"
            );
        }
    }
    let cuts = deepseek_safe_chunk_cuts(&mixed, 8);
    assert!(cuts.len() > 2, "must find safe cuts in multiline text");
    let mut chunked = Vec::new();
    for w in cuts.windows(2) {
        let sub = &mixed[w[0]..w[1]];
        if sub.is_ascii() {
            let _ = visit_deepseek_ascii_pieces(sub, w[0], &mut |r| {
                chunked.push(r);
                ControlFlow::<()>::Continue(())
            });
        } else {
            let _ = visit_split_pieces(&splits, sub, w[0], &mut |r| {
                chunked.push(r);
                ControlFlow::<()>::Continue(())
            });
        }
    }
    assert_eq!(
        chunked, whole,
        "safe chunk cuts must reproduce whole-segment regex pieces"
    );
}

#[test]
fn direct_vocab_and_parallel_deepseek_single_segment_match_sequential_regex() {
    let json = serde_json::json!({
        "version": "1.0",
        "added_tokens": [
            {"id": 50, "content": "<|im_start|>", "special": true}
        ],
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": DEEPSEEK_V41_SPLIT_0}},
            {"type": "Split", "pattern": {"Regex": DEEPSEEK_V41_SPLIT_1}},
            {"type": "Split", "pattern": {"Regex": DEEPSEEK_V41_SPLIT_2_LITERAL}}
        ]},
        "model": {
            "type": "BPE",
            "vocab": {
                "a": 0, "b": 1, "c": 2, "ab": 3, "abc": 4,
                "\u{0120}": 6, "\u{0120}h": 7, "h": 8, "i": 9,
                "\u{0120}hi": 10, "\u{010A}": 11, "1": 12, "2": 13, "12": 14,
                "!": 15, "!a": 16
            },
            "merges": ["a b", "ab c", "\u{0120} h", "\u{0120}h i", "1 2", "! a"]
        }
    });
    let tok = Tokenizer::from_json(&serde_json::to_vec(&json).unwrap()).unwrap();
    assert_eq!(tok.fast_pretok, FastPretok::DeepSeekV41);
    assert_eq!(tok.direct_vocab.get(b"abc"), Some(4));
    assert_eq!(tok.direct_vocab.get(b" hi"), Some(10));
    assert_eq!(tok.direct_vocab.get(b"!a"), Some(16));

    let big = "abc hi !a 12\nabc hi\n12 !a abc\n".repeat(1500);
    assert!(big.len() > PARALLEL_SEGMENT_BYTES);
    let seq = with_tokenizer_threads(1, || tok.encode_prompt_with_edges(&big, &[])).unwrap();
    let par = with_tokenizer_threads(4, || tok.encode_prompt_with_edges(&big, &[])).unwrap();
    assert_eq!(par.ids, seq.ids);
    assert_eq!(par.edges, seq.edges);

    // Verify exact parity with direct-vocab & fast-pretok disabled.
    let mut slow = Tokenizer::from_json(&serde_json::to_vec(&json).unwrap()).unwrap();
    slow.fast_pretok = FastPretok::None;
    slow.direct_vocab.clear();
    slow.byte_direct = [NO_DIRECT; 256];
    let reference = with_tokenizer_threads(1, || slow.encode_prompt_with_edges(&big, &[])).unwrap();
    assert_eq!(par.ids, reference.ids);
    assert_eq!(par.edges, reference.edges);

    // Splitting one plain segment must preserve the exact public tail-edge
    // table when `piece_edges_from` lies inside that segment.
    let repeated = "a ".repeat(32_768);
    let tail_seq = with_tokenizer_threads(1, || {
        tok.encode_prompt_slice(&repeated, &[], 0, &[], 50_000)
    })
    .unwrap();
    let tail_par = with_tokenizer_threads(4, || {
        tok.encode_prompt_slice(&repeated, &[], 0, &[], 50_000)
    })
    .unwrap();
    assert_eq!(tail_par.ids, tail_seq.ids);
    assert_eq!(tail_par.edges, tail_seq.edges);
}

#[test]
fn precomputed_detok_tables_match_flags_and_decode_visible() {
    let json = serde_json::json!({
        "version": "1.0",
        "added_tokens": [
            {"id": 5, "content": "<|im_start|>", "special": true},
            {"id": 6, "content": "</think>", "special": false}
        ],
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": BYTE_LEVEL_PATTERN}}
        ]},
        "model": {
            "type": "BPE",
            "vocab": {
                "a": 0, "b": 1, "\u{0120}hi": 2, "é": 3
            },
            "merges": []
        }
    });
    let tok = Tokenizer::from_json(&serde_json::to_vec(&json).unwrap()).unwrap();
    assert!(tok.has_close_provenance());
    assert!(tok.is_special(5));
    assert!(tok.is_added(5));
    assert!(!tok.is_close_marker_token(5));
    assert_eq!(tok.special_id("<|im_start|>"), Some(5));
    assert_eq!(tok.special_id("</think>"), None);
    assert!(!tok.is_special(6));
    assert!(tok.is_added(6));
    assert!(tok.is_close_marker_token(6));
    assert_eq!(tok.token_bytes_slice(2), Some(&b" hi"[..]));
    assert_eq!(tok.token_bytes_slice(6), Some(&b"</think>"[..]));
    assert_eq!(tok.token_bytes_slice(99), None);
    for id in [0, 1, 2, 3, 5, 6] {
        assert_eq!(
            tok.token_bytes_slice(id).map(<[u8]>::to_vec),
            tok.token_bytes(id),
            "id {id}"
        );
    }
    assert_eq!(
        tok.decode_visible(&[5, 0, 2, 6, 1]).unwrap(),
        "a hi</think>b"
    );
    assert_eq!(
        tok.decode(&[5, 0, 2, 6, 1]).unwrap(),
        "<|im_start|>a hi</think>b"
    );
}

#[test]
fn encode_first_byte_index_matches_naive_on_single_and_multi_prefix_added() {
    let build = |added: serde_json::Value| {
        let json = serde_json::json!({
            "version": "1.0",
            "added_tokens": added,
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": BYTE_LEVEL_PATTERN}}
            ]},
            "model": {
                "type": "BPE",
                "vocab": {
                    "a": 0, "b": 1, "c": 2, "x": 3, "\u{0120}": 4,
                    "<": 5, "[": 6, "|": 7, ">": 8, "]": 9, "é": 10
                },
                "merges": []
            }
        });
        Tokenizer::from_json(&serde_json::to_vec(&json).unwrap()).unwrap()
    };

    // Single leading byte (`<`) with overlapping prefix order: `from_json` sorts
    // `added` longest-first, so `<|a|>x` (21) wins over `<|a|>` (20) when followed by `x`.
    let single = build(serde_json::json!([
        {"id": 20, "content": "<|a|>", "special": true},
        {"id": 21, "content": "<|a|>x", "special": true},
        {"id": 22, "content": "<|b|>", "special": true}
    ]));
    assert_eq!(single.added_single_first_byte, Some(b'<'));
    assert_eq!(
        single.encode("a<|a|>xb<|a|>c<|b|>c<x").unwrap(),
        vec![0, 21, 1, 20, 2, 22, 2, 5, 3]
    );

    // Multiple leading bytes (`<`, `[`, UTF-8 `é`) preserving added-list precedence.
    let multi = build(serde_json::json!([
        {"id": 30, "content": "<|s|>", "special": true},
        {"id": 31, "content": "[x]", "special": true},
        {"id": 32, "content": "éa", "special": false}
    ]));
    assert_eq!(multi.added_single_first_byte, None);
    assert_eq!(
        multi.encode("a[x]b<|s|>céa<b[c").unwrap(),
        vec![0, 31, 1, 30, 2, 32, 5, 1, 6, 2]
    );

    // Declared control lookup and sorted-range validation preserve exact ids and errors.
    let text = "a<|s|>b[x]c";
    let ranges = vec![1..6, 7..10];
    let declared = vec![DeclaredControl {
        range: 7..10,
        id: 30,
    }];
    assert_eq!(
        multi
            .encode_prompt_with_declared(text, &ranges, &declared)
            .unwrap(),
        vec![0, 30, 1, 30, 2]
    );
    let bad = vec![DeclaredControl {
        range: 2..5,
        id: 30,
    }];
    let err = multi
        .encode_prompt_with_declared(text, &ranges, &bad)
        .unwrap_err()
        .to_string();
    assert!(err.contains("not a control-token range"), "{err}");
}

#[test]
fn merge_pairs_with_a_common_right_operand_spread_across_buckets() {
    // Hash tables select the initial bucket with low bits. Rules
    // ending in the same symbol must not all start the same probe.
    let mut buckets = [false; 256];
    for left in 0..64u64 {
        let mut hasher = PairHasher::default();
        hasher.write_u64((left << 32) | u64::from(b's'));
        buckets[(hasher.finish() & 255) as usize] = true;
    }
    assert!(buckets.into_iter().filter(|&used| used).count() >= 32);
}

#[test]
fn merge_by_rank_heap_matches_linear_oracle_across_lengths_and_ties() {
    fn linear_oracle(syms: &mut Vec<u32>, pair_merges: &PairHashMap<u64, (u32, u32)>) {
        while syms.len() > 1 {
            let mut best_idx = usize::MAX;
            let mut best_rank = u32::MAX;
            let mut best_merged = 0u32;
            for i in 0..syms.len() - 1 {
                let key = (u64::from(syms[i]) << 32) | u64::from(syms[i + 1]);
                if let Some(&(rank, merged)) = pair_merges.get(&key) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = i;
                        best_merged = merged;
                    }
                }
            }
            if best_idx == usize::MAX {
                break;
            }
            syms[best_idx] = best_merged;
            syms.remove(best_idx + 1);
        }
    }

    let mut pair_merges: PairHashMap<u64, (u32, u32)> = PairHashMap::default();
    // Cascading merges, self-merges, ties, and an explicit u32::MAX sentinel
    // (which must never be applied because the original requires `rank < u32::MAX`).
    let rules: &[(u32, u32, u32, u32)] = &[
        (0, 0, 0, 10),
        (1, 1, 1, 11),
        (0, 1, 2, 12),
        (1, 0, 3, 13),
        (2, 3, 4, 14),
        (10, 10, 5, 20),
        (10, 0, 6, 21),
        (0, 10, 7, 22),
        (12, 14, 8, 23),
        (20, 20, 9, 30),
        (11, 13, 10, 24),
        (21, 11, 11, 25),
        (4, 5, u32::MAX, 99),
    ];
    for &(l, r, rank, merged) in rules {
        pair_merges.insert((u64::from(l) << 32) | u64::from(r), (rank, merged));
    }
    // Unreachable high operands activate the dense low-symbol index
    // without altering the oracle's reachable ranks or leftmost ties.
    for extra in 0..4096u64 {
        pair_merges.insert(((extra + 1000) << 32) | 999, (100, 1000));
    }
    let compiled = MergeRules::new(pair_merges.clone());

    // Sweep lengths spanning below and well above the heap cutoff (32),
    // including all-same runs (maximal leftmost ties) and mixed pseudo-random runs.
    for len in [0usize, 1, 2, 15, 32, 33, 48, 64, 129, 256] {
        let mut all_zeros = vec![0u32; len];
        let mut expected = all_zeros.clone();
        merge_by_rank(&mut all_zeros, &compiled);
        linear_oracle(&mut expected, &pair_merges);
        assert_eq!(all_zeros, expected, "all-zeros len={len}");
        if len > 1 {
            let mut direct_heap = vec![0u32; len];
            merge_by_rank_heap(&mut direct_heap, &compiled);
            assert_eq!(direct_heap, expected, "direct heap all-zeros len={len}");
        }
    }

    let mut rng = 0x1234_5678_9abc_def0u64;
    for len in (3..=32).chain((0..80).map(|case| 33 + (case * 3) % 160)) {
        let mut input = Vec::with_capacity(len);
        for _ in 0..len {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let sym = ((rng >> 32) % 8) as u32;
            input.push(if sym == 7 { RAW_CHAR_BIT | 0x41 } else { sym });
        }
        let mut got = input.clone();
        let mut want = input;
        merge_by_rank(&mut got, &compiled);
        linear_oracle(&mut want, &pair_merges);
        assert_eq!(got, want, "random len={len}");
    }
}

#[test]
fn arena_vocab_and_merge_deserializer_matches_edge_cases() {
    // Duplicate vocab key (last wins, distinct count preserved), sparse id hole,
    // added token override, both `"a b"` (with NUL separator) and `["a", "b"]` merges.
    let json = r#"{
        "added_tokens": [
            {"id": 10, "content": "<override>", "special": true},
            {"id": 20, "content": "<sparse>", "special": false}
        ],
        "model": {
            "type": "BPE",
            "vocab": {
                "a": 0,
                "b": 1,
                "a": 2,
                "ab": 10
            },
            "merges": [
                "a\u0000b",
                ["ab", "b"]
            ]
        }
    }"#;
    let tok = Tokenizer::from_json(json.as_bytes()).expect("valid tokenizer");
    assert_eq!(tok.vocab_len(), 3);
    assert_eq!(tok.id_space(), 21);
    assert_eq!(tok.id_bound(), 21);
    assert_eq!(tok.merges_len(), 2);
    assert_eq!(tok.token(0), None);
    assert_eq!(tok.token(1), Some("b"));
    assert_eq!(tok.token(2), Some("a"));
    assert_eq!(tok.token(5), None);
    assert_eq!(tok.token(10), Some("<override>"));
    assert_eq!(tok.token(20), Some("<sparse>"));
    assert_eq!(tok.token(21), None);

    // Malformed merge rules report the exact rank and detail.
    for (bad_merge, expect_substr) in [
        (r#""onlyone""#, "merge 0 is not a pair"),
        (r#""a b c""#, "merge 0 is not a pair"),
        (r#"["a b", "c"]"#, "merge 0 is not a pair"),
        (r#"["a"]"#, "tokenizer.json does not parse"),
        (r#"["a", "b", "c"]"#, "tokenizer.json does not parse"),
    ] {
        let doc = format!(
            r#"{{"model":{{"type":"BPE","vocab":{{"a":0,"b":1}},"merges":[{bad_merge}]}}}}"#
        );
        let err = Tokenizer::from_json(doc.as_bytes())
            .err()
            .expect("malformed merge must fail")
            .to_string();
        assert!(
            err.contains(expect_substr),
            "bad_merge={bad_merge} err={err}"
        );
    }
}

#[test]
fn gpt4_ascii_state_machine_matches_regex_exhaustively_and_across_safe_cuts() {
    const QWEN_PATTERN: &str = concat!(
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}",
        r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    );
    const BYTE_LEVEL_LOOKAHEAD: &str = concat!(
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}",
        r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    );
    const LLAMA3_PATTERN: &str = concat!(
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}",
        r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    );
    const LLAMA3_ALT_CONTRACT: &str = concat!(
        r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}",
        r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    );
    const QWEN_LITERAL_CRLF: &str = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+";

    assert_eq!(
        FastPretok::detect(&[BYTE_LEVEL_PATTERN]),
        FastPretok::Gpt4 {
            digit_max: 1,
            space_lookahead: false,
        }
    );
    assert_eq!(
        FastPretok::detect(&[QWEN_PATTERN]),
        FastPretok::Gpt4 {
            digit_max: 1,
            space_lookahead: true,
        }
    );
    assert_eq!(
        FastPretok::detect(&[BYTE_LEVEL_LOOKAHEAD]),
        FastPretok::Gpt4 {
            digit_max: 1,
            space_lookahead: true,
        }
    );
    assert_eq!(
        FastPretok::detect(&[LLAMA3_PATTERN]),
        FastPretok::Gpt4 {
            digit_max: 3,
            space_lookahead: true,
        }
    );
    assert_eq!(
        FastPretok::detect(&[LLAMA3_ALT_CONTRACT]),
        FastPretok::Gpt4 {
            digit_max: 3,
            space_lookahead: true,
        }
    );
    assert_eq!(
        FastPretok::detect(&[QWEN_LITERAL_CRLF]),
        FastPretok::Gpt4 {
            digit_max: 1,
            space_lookahead: true,
        }
    );
    assert_eq!(FastPretok::detect(&["[a-z]+"]), FastPretok::None);
    assert_eq!(
        FastPretok::detect(&[QWEN_PATTERN, "[0-9]+"]),
        FastPretok::None
    );

    let variants = [
        (BYTE_LEVEL_PATTERN, 1u8, false),
        (QWEN_PATTERN, 1u8, true),
        (BYTE_LEVEL_LOOKAHEAD, 1u8, true),
        (LLAMA3_PATTERN, 3u8, true),
    ];
    // Representative character from every distinct ASCII equivalence class,
    // including apostrophe + contraction letters (`'`, `s`, `r`, `e`),
    // control bytes (`\x00`, `\x0b`, `\x7f`), whitespace, digits, and punct.
    let alphabet: [u8; 13] = [
        b'\x00', b'\t', b'\n', b'\r', b' ', b'\'', b's', b'r', b'e', b'0', b'a', b'!', 0x7f,
    ];
    let mut fast = Vec::new();
    let mut exact = Vec::new();
    let mut buf = [0u8; 4];

    for &(pat, digit_max, space_lookahead) in &variants {
        let splits = [Split::new(pat).unwrap()];
        // Exhaustive 1..=3 bytes over full alphabet + 4-byte sweep over
        // core 10-char alphabet (10^4 = 10,000 strings per variant).
        let core: [u8; 10] = [
            b'\x00', b'\n', b'\r', b' ', b'\'', b's', b'r', b'e', b'0', b'!',
        ];
        for len in 1..=4 {
            let chars: &[u8] = if len <= 3 { &alphabet } else { &core };
            let total = chars.len().pow(len as u32);
            for mut code in 0..total {
                for slot in &mut buf[..len] {
                    *slot = chars[code % chars.len()];
                    code /= chars.len();
                }
                let text = std::str::from_utf8(&buf[..len]).unwrap();
                fast.clear();
                exact.clear();
                let _ = visit_gpt4_ascii_pieces(text, 0, digit_max, space_lookahead, &mut |r| {
                    fast.push(r);
                    ControlFlow::<()>::Continue(())
                });
                let _ = visit_split_pieces(&splits, text, 0, &mut |r| {
                    exact.push(r);
                    ControlFlow::<()>::Continue(())
                });
                assert_eq!(
                    fast, exact,
                    "GPT-4 ASCII state machine drifted (d={digit_max}, la={space_lookahead}) on {text:?}"
                );
                for cut in 1..len {
                    if is_gpt4_safe_cut(&buf[..len], cut, digit_max) {
                        let mut cut_pieces = Vec::new();
                        let _ = visit_split_pieces(&splits, &text[..cut], 0, &mut |r| {
                            cut_pieces.push(r);
                            ControlFlow::<()>::Continue(())
                        });
                        let _ = visit_split_pieces(&splits, &text[cut..], cut, &mut |r| {
                            cut_pieces.push(r);
                            ControlFlow::<()>::Continue(())
                        });
                        assert_eq!(
                            cut_pieces, exact,
                            "is_gpt4_safe_cut drifted (d={digit_max}, la={space_lookahead}) on {text:?} at cut {cut}"
                        );
                    }
                }
            }
        }

        // Explicit longer edge cases: case-insensitive contractions, double
        // quotes, leading spaces before digits/punct/newlines, control bytes.
        for sample in [
            "don't I'm you're we've they'll he'd it's",
            "DON'T I'M YOU'RE WE'VE THEY'LL HE'D IT'S",
            "'really 'ss ''s '''re 'Ve 'LL 'x '1 ' ",
            "  12345  6789   !@#\r\n  \n\r\n   \t\x0b\x0cfoo",
            "  \x00a  \x7fb  !!  \n  ",
            "1234567890   abc   ",
        ] {
            fast.clear();
            exact.clear();
            let _ = visit_gpt4_ascii_pieces(sample, 0, digit_max, space_lookahead, &mut |r| {
                fast.push(r);
                ControlFlow::<()>::Continue(())
            });
            let _ = visit_split_pieces(&splits, sample, 0, &mut |r| {
                exact.push(r);
                ControlFlow::<()>::Continue(())
            });
            assert_eq!(fast, exact, "sample mismatch on {sample:?}");
        }

        // Mixed UTF-8 across every `is_gpt4_safe_cut` position and chunking.
        let mixed = concat!(
            "fn alpha_123() {\n",
            "    // We're testing mixed UTF-8 — 世界 😀 — don't split!\n",
            "123456789\n",
            "a\u{0301}b 0\u{0661}2 \u{0661}0\n",
            "  !!foo're've'll'd'm't's\r\n",
            "    \n",
            "    bar_baz  123\n",
            "    \t!x\n",
            "\"k\":\"v—w\"\n",
            "end99\n",
            "Z"
        )
        .repeat(6);
        let mut whole = Vec::new();
        let _ = visit_split_pieces(&splits, &mixed, 0, &mut |r| {
            whole.push(r);
            ControlFlow::<()>::Continue(())
        });
        let mixed_bytes = mixed.as_bytes();
        for cut in 1..mixed_bytes.len().min(260) {
            if is_gpt4_safe_cut(mixed_bytes, cut, digit_max) {
                let mut split_pair = Vec::new();
                let _ = visit_split_pieces(&splits, &mixed[..cut], 0, &mut |r| {
                    split_pair.push(r);
                    ControlFlow::<()>::Continue(())
                });
                let _ = visit_split_pieces(&splits, &mixed[cut..], cut, &mut |r| {
                    split_pair.push(r);
                    ControlFlow::<()>::Continue(())
                });
                assert_eq!(
                    split_pair, whole,
                    "is_gpt4_safe_cut drifted on mixed UTF-8 (d={digit_max}, la={space_lookahead}) at byte {cut}"
                );
            }
        }
        let fp = FastPretok::Gpt4 {
            digit_max,
            space_lookahead,
        };
        let cuts = fp.safe_chunk_cuts(&mixed, 8);
        assert!(cuts.len() > 2, "must find safe cuts in multiline text");
        let mut chunked = Vec::new();
        for w in cuts.windows(2) {
            let sub = &mixed[w[0]..w[1]];
            if sub.is_ascii() {
                let _ = fp.visit_ascii(sub, w[0], &mut |r| {
                    chunked.push(r);
                    ControlFlow::<()>::Continue(())
                });
            } else {
                let _ = visit_split_pieces(&splits, sub, w[0], &mut |r| {
                    chunked.push(r);
                    ControlFlow::<()>::Continue(())
                });
            }
        }
        assert_eq!(chunked, whole);
    }
}

#[test]
fn gpt4_parallel_encode_and_local_piece_boundary_match_sequential_regex() {
    const QWEN_PATTERN: &str = concat!(
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}",
        r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    );
    const LLAMA3_PATTERN: &str = concat!(
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}",
        r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    );

    let build_tok = |pre_tok: serde_json::Value| -> Tokenizer {
        let mut vocab = serde_json::Map::new();
        let mut next_id = 0u32;
        let (byte_enc, _) = byte_tables();
        for b in 0u8..=255u8 {
            vocab.insert(byte_enc[b as usize].to_string(), serde_json::json!(next_id));
            next_id += 1;
        }
        // Include multi-space, multi-digit, and contraction merges so any
        // 1-byte piece-boundary mismatch changes token ids immediately.
        let merges = [
            ("\u{0120}", "\u{0120}"),
            ("\u{0120}\u{0120}", "\u{0120}"),
            ("1", "2"),
            ("12", "3"),
            ("'", "s"),
            ("'", "re"),
            ("\u{0120}", "a"),
            ("\u{0120}a", "b"),
        ];
        let mut merge_list = Vec::new();
        for (l, r) in merges {
            vocab.insert(format!("{l}{r}"), serde_json::json!(next_id));
            next_id += 1;
            merge_list.push(format!("{l} {r}"));
        }
        let doc = serde_json::json!({
            "version": "1.0",
            "added_tokens": [
                {"id": next_id, "content": "<|im_start|>", "special": true}
            ],
            "pre_tokenizer": pre_tok,
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": merge_list
            }
        });
        Tokenizer::from_json(&serde_json::to_vec(&doc).unwrap()).unwrap()
    };

    let cases: [(&str, serde_json::Value, FastPretok); 4] = [
        (
            "qwen",
            serde_json::json!({
                "type": "Sequence",
                "pretokenizers": [{"type": "Split", "pattern": {"Regex": QWEN_PATTERN}}]
            }),
            FastPretok::Gpt4 {
                digit_max: 1,
                space_lookahead: true,
            },
        ),
        (
            "byte_level_default",
            serde_json::Value::Null,
            FastPretok::Gpt4 {
                digit_max: 1,
                space_lookahead: false,
            },
        ),
        (
            "llama3",
            serde_json::json!({
                "type": "Sequence",
                "pretokenizers": [{"type": "Split", "pattern": {"Regex": LLAMA3_PATTERN}}]
            }),
            FastPretok::Gpt4 {
                digit_max: 3,
                space_lookahead: true,
            },
        ),
        (
            "deepseek",
            serde_json::json!({
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Split", "pattern": {"Regex": DEEPSEEK_V41_SPLIT_0}},
                    {"type": "Split", "pattern": {"Regex": DEEPSEEK_V41_SPLIT_1}},
                    {"type": "Split", "pattern": {"Regex": DEEPSEEK_V41_SPLIT_2_LITERAL}}
                ]
            }),
            FastPretok::DeepSeekV41,
        ),
    ];

    let prompt = concat!(
        "   ab 1234 it's we're café — 世界\n",
        "    ab   123  !a\u{0301}b  0\u{0661}2\r\n"
    )
    .repeat(700);
    assert!(prompt.len() > PARALLEL_SEGMENT_BYTES);
    let short_mixed =
        "   ab 1234 it's we're café — 世界\n    ab   123  !a\u{0301}b  0\u{0661}2\r\n";

    for (label, pre_tok, expected_kind) in cases {
        let tok = build_tok(pre_tok.clone());
        assert_eq!(tok.fast_pretok, expected_kind, "{label}");
        let mut slow = build_tok(pre_tok);
        slow.fast_pretok = FastPretok::None;

        let ref_ids = with_tokenizer_threads(1, || slow.encode(&prompt)).unwrap();
        let seq_ids = with_tokenizer_threads(1, || tok.encode(&prompt)).unwrap();
        let par_ids = with_tokenizer_threads(4, || tok.encode(&prompt)).unwrap();
        assert_eq!(seq_ids, ref_ids, "{label} seq encode");
        assert_eq!(par_ids, ref_ids, "{label} par encode");

        let tail_from = prompt.len() - 4096;
        let ref_edges = with_tokenizer_threads(1, || {
            slow.encode_prompt_with_tail_edges(&prompt, &[], tail_from)
        })
        .unwrap();
        let par_edges = with_tokenizer_threads(4, || {
            tok.encode_prompt_with_tail_edges(&prompt, &[], tail_from)
        })
        .unwrap();
        assert_eq!(par_edges.ids, ref_edges.ids, "{label} tail ids");
        assert_eq!(par_edges.edges, ref_edges.edges, "{label} tail edges");

        // Exhaustive `piece_boundary` parity at every byte offset (including
        // non-char-boundaries inside multi-byte UTF-8 and out-of-bounds).
        for off in 0..=short_mixed.len() + 1 {
            assert_eq!(
                tok.piece_boundary(short_mixed, off),
                slow.piece_boundary(short_mixed, off),
                "{label} piece_boundary mismatch at offset {off}"
            );
        }

        // `prompt_cut_offsets` and `plain_segment_cut` with mid-piece limits.
        for limit in [1, 5, 19, 32, short_mixed.len() - 3, short_mixed.len()] {
            let ref_cuts = slow.prompt_cut_offsets(short_mixed, &[], limit).unwrap();
            let fast_cuts = tok.prompt_cut_offsets(short_mixed, &[], limit).unwrap();
            assert_eq!(fast_cuts, ref_cuts, "{label} cuts at limit {limit}");
            let ref_seg = slow
                .plain_segment_cut(short_mixed, 0, limit, &ref_cuts)
                .unwrap();
            let fast_seg = tok
                .plain_segment_cut(short_mixed, 0, limit, &ref_cuts)
                .unwrap();
            assert_eq!(
                fast_seg, ref_seg,
                "{label} plain_segment_cut at limit {limit}"
            );
        }

        // Suffix slice starting at a boundary deep inside `prompt`.
        let deep_cut = prompt.len() - 256;
        let deep_cuts = slow.prompt_cut_offsets(&prompt, &[], prompt.len()).unwrap();
        let valid_start = *deep_cuts.iter().find(|&&c| c >= deep_cut).unwrap();
        let ref_slice = with_tokenizer_threads(1, || {
            slow.encode_prompt_slice(&prompt, &[], valid_start, &[], valid_start)
        })
        .unwrap();
        let fast_slice = with_tokenizer_threads(4, || {
            tok.encode_prompt_slice(&prompt, &[], valid_start, &[], valid_start)
        })
        .unwrap();
        assert_eq!(fast_slice.ids, ref_slice.ids, "{label} suffix ids");
        assert_eq!(fast_slice.edges, ref_slice.edges, "{label} suffix edges");
    }
}

#[test]
fn safe_non_num_non_cjk_matches_neither_number_nor_cjk_across_all_unicode_scalars() {
    let re_num = Regex::new(r"\p{N}").unwrap();
    let re_cjk = Regex::new(DEEPSEEK_V41_SPLIT_1).unwrap();
    let mut buf = [0u8; 4];
    for c in '\0'..=char::MAX {
        if is_safe_non_num_non_cjk(c) {
            let s = c.encode_utf8(&mut buf);
            assert!(
                !re_num.is_match(s),
                "U+{:04X} ({c:?}) matched \\p{{N}} despite is_safe_non_num_non_cjk",
                c as u32
            );
            assert!(
                !re_cjk.is_match(s),
                "U+{:04X} ({c:?}) matched CJK/Kana split despite is_safe_non_num_non_cjk",
                c as u32
            );
        }
    }
}

#[test]
fn decoded_table_inline_and_arena_match_across_lengths_flags_and_lossy_utf8() {
    let json = serde_json::json!({
        "version": "1.0",
        "added_tokens": [
            {"id": 10, "content": "<|sp|>", "special": true},
            {"id": 11, "content": "</think>", "special": false},
            {"id": 12, "content": "", "special": false},
            {"id": 13, "content": "<|very_long_special_marker_1234|>", "special": true}
        ],
        "pre_tokenizer": null,
        "decoder": {"type": "ByteLevel"},
        "model": {
            "type": "BPE",
            "vocab": {
                "a": 0,
                "ab": 1,
                "abcdefg": 2,
                "abcdefgh": 3,
                "abcdefghijklmnop": 4,
                "À": 5,
                "Ã": 6
            },
            "merges": []
        }
    });
    let tok = Tokenizer::from_json(json.to_string().as_bytes()).unwrap();
    assert_eq!(tok.token_bytes_slice(0), Some(&b"a"[..]));
    assert_eq!(tok.token_bytes_slice(2), Some(&b"abcdefg"[..]));
    assert_eq!(tok.token_bytes_slice(3), Some(&b"abcdefgh"[..]));
    assert_eq!(tok.token_bytes_slice(4), Some(&b"abcdefghijklmnop"[..]));
    assert_eq!(tok.token_bytes_slice(7), None);
    assert_eq!(tok.token_bytes_slice(12), Some(&b""[..]));
    assert!(tok.is_special(10));
    assert!(tok.is_added(10));
    assert!(!tok.is_visible_added(10));
    assert!(tok.is_visible_added(11));
    assert!(tok.is_close_marker_token(11));
    assert_eq!(tok.visible_plain_utf8(2), Some("abcdefg"));
    assert_eq!(tok.visible_plain_utf8(3), Some("abcdefgh"));
    assert_eq!(tok.visible_plain_utf8(10), None);
    assert_eq!(tok.visible_plain_utf8(12), None);

    let ids = [0, 10, 1, 2, 3, 13, 4, 11, 12];
    assert_eq!(
        tok.decode(&ids).unwrap(),
        "a<|sp|>ababcdefgabcdefgh<|very_long_special_marker_1234|>abcdefghijklmnop</think>"
    );
    assert_eq!(
        tok.decode_visible(&ids).unwrap(),
        "aababcdefgabcdefghabcdefghijklmnop</think>"
    );
    assert!(tok.decode(&[0, 7]).is_err());
    assert!(tok.decode_visible(&[0, 999]).is_err());
    // Single invalid UTF-8 lead byte (0xC3 in GPT-2 byte-level = 'Ã') falls back lossily.
    assert_eq!(tok.decode(&[6]).unwrap(), "\u{FFFD}");
    assert_eq!(tok.decode_visible(&[6]).unwrap(), "\u{FFFD}");
    assert_eq!(tok.visible_plain_utf8(6), None);
}

#[test]
fn balanced_parallel_encode_and_encode_prompt_match_sequential_with_added_tokens() {
    let mut vocab = serde_json::Map::new();
    let (byte_enc, _) = byte_tables();
    for b in 0u8..=255 {
        vocab.insert(byte_enc[b as usize].to_string(), serde_json::json!(b));
    }
    for (idx, added_cases) in [
        vec![(300u32, "<|a|>", true)],
        vec![(300u32, "<|a|>", true), (301u32, "｜DSML｜", false)],
        vec![
            (300u32, "<|a|>", true),
            (301u32, "｜DSML｜", false),
            (302u32, "[MASK]", true),
        ],
    ]
    .into_iter()
    .enumerate()
    {
        let added_json: Vec<serde_json::Value> = added_cases
            .iter()
            .map(|&(id, content, special)| {
                serde_json::json!({"id": id, "content": content, "special": special})
            })
            .collect();
        let doc = serde_json::json!({
            "version": "1.0",
            "added_tokens": added_json,
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Split", "pattern": {"Regex": DEEPSEEK_V41_SPLIT_0}},
                    {"type": "Split", "pattern": {"Regex": DEEPSEEK_V41_SPLIT_1}},
                    {"type": "Split", "pattern": {"Regex": DEEPSEEK_V41_SPLIT_2_LITERAL}}
                ]
            },
            "model": {"type": "BPE", "vocab": vocab, "merges": []}
        });
        let tok = Tokenizer::from_json(doc.to_string().as_bytes()).unwrap();
        if idx == 1 {
            assert_eq!(tok.added_single_first_byte, None);
            assert!(tok.added_two_first_bytes.is_some());
        }
        let mut prompt = String::with_capacity(96 * 1024);
        let mut special_ranges = Vec::new();
        for step in 0..200usize {
            let marker = added_cases[step % added_cases.len()].1;
            let s = prompt.len();
            prompt.push_str(marker);
            special_ranges.push(s..prompt.len());
            prompt.push_str(
                " fn solve_step_42(x: u64) -> usize { // check — arrows → ellipsis … §10\n",
            );
            if step % 17 == 0 {
                prompt.push_str("    // 中文と日本語の混在テスト 1234567890\n");
            }
            for _ in 0..6 {
                prompt.push_str("    let acc = (x + 123) * 456; // foo_bar_baz\n");
            }
        }
        assert!(prompt.len() > 64 * 1024);

        let seq_ids = with_tokenizer_threads(1, || tok.encode(&prompt)).unwrap();
        let par4_ids = with_tokenizer_threads(4, || tok.encode(&prompt)).unwrap();
        let par8_ids = with_tokenizer_threads(8, || tok.encode(&prompt)).unwrap();
        assert_eq!(par4_ids, seq_ids, "case {idx} encode 4t");
        assert_eq!(par8_ids, seq_ids, "case {idx} encode 8t");

        let tail_from = prompt.len() - 4096;
        let seq_ep = with_tokenizer_threads(1, || {
            tok.encode_prompt_with_tail_edges(&prompt, &special_ranges, tail_from)
        })
        .unwrap();
        let par8_ep = with_tokenizer_threads(8, || {
            tok.encode_prompt_with_tail_edges(&prompt, &special_ranges, tail_from)
        })
        .unwrap();
        assert_eq!(par8_ep.ids, seq_ep.ids, "case {idx} encode_prompt ids 8t");
        assert_eq!(
            par8_ep.edges, seq_ep.edges,
            "case {idx} encode_prompt edges 8t"
        );
        assert_eq!(par8_ep.ids, seq_ids, "case {idx} prompt vs raw encode");

        // Decode round-trip parity.
        assert_eq!(tok.decode(&seq_ids).unwrap(), prompt);
    }
}

#[test]
fn decode_segments_slices_plain_and_added_runs_without_copy() {
    let tok = tiny();
    // Empty input.
    assert!(tok.decode_segments(&[]).unwrap().is_empty());

    // All-plain run.
    let plain = tok.decode_segments(&[0, 1, 2]).unwrap();
    assert_eq!(
        plain,
        vec![DecodedSegment {
            text: "abc".into(),
            added: false,
        }]
    );

    // All-added run.
    let added = tok.decode_segments(&[5, 5]).unwrap();
    assert_eq!(
        added,
        vec![
            DecodedSegment {
                text: "<|im_start|>".into(),
                added: true,
            },
            DecodedSegment {
                text: "<|im_start|>".into(),
                added: true,
            },
        ]
    );

    // Leading, interior, and trailing added tokens interleaved with plain runs.
    let mixed = tok.decode_segments(&[5, 0, 1, 5, 2, 5]).unwrap();
    assert_eq!(
        mixed,
        vec![
            DecodedSegment {
                text: "<|im_start|>".into(),
                added: true,
            },
            DecodedSegment {
                text: "ab".into(),
                added: false,
            },
            DecodedSegment {
                text: "<|im_start|>".into(),
                added: true,
            },
            DecodedSegment {
                text: "c".into(),
                added: false,
            },
            DecodedSegment {
                text: "<|im_start|>".into(),
                added: true,
            },
        ]
    );

    // Unknown token id still propagates error cleanly.
    assert!(tok.decode_segments(&[0, 999_999, 5]).is_err());
}
