use super::super::fast_pretok::{
    find_byte, find_byte2, find_byte2_swar, find_byte_swar, visit_deepseek_pieces,
    visit_gpt4_pieces,
};
use super::super::piece_cache::with_tl_cache_slots;
use super::super::{
    direct_vocab::{DirectVocab, VerifiedDirectPart},
    upunct_len, visit_split_pieces, FastPretok, Split, Tokenizer, BYTE_LEVEL_PATTERN,
    DEEPSEEK_V41_SPLIT_0, DEEPSEEK_V41_SPLIT_1, DEEPSEEK_V41_SPLIT_2_ESCAPED,
};
use super::{tiny, with_tokenizer_threads, PieceCache};

/// A large segment is encoded on scoped threads one pre-tokenizer piece at
/// a time. The ids and the token index at every piece boundary must be the
/// sequential encode's, including across a special-token range.
#[test]
fn parallel_pieces_match_the_sequential_encode() {
    let t = tiny();
    let mut text = "abc hi ".repeat(5_000);
    let special = text.len()..text.len() + "<|im_start|>".len();
    text.push_str("<|im_start|>");
    text.push_str(&"abc hi ".repeat(1_000));
    let ranges = [special];

    let sequential = with_tokenizer_threads(1, || t.encode_prompt_with_edges(&text, &ranges))
        .expect("sequential prompt");
    let parallel = with_tokenizer_threads(4, || t.encode_prompt_with_edges(&text, &ranges))
        .expect("parallel prompt");
    assert_eq!(parallel.ids, sequential.ids, "ids differ");
    assert_eq!(parallel.edges, sequential.edges, "edges differ");
    assert!(sequential.edges.len() > 10_000, "the text has many pieces");

    // `encode` (no ranges) takes the other parallel seam.
    let sequential = with_tokenizer_threads(1, || t.encode(&text)).expect("sequential");
    let parallel = with_tokenizer_threads(4, || t.encode(&text)).expect("parallel");
    assert_eq!(parallel, sequential);
}

/// The replay boundary is reported on the same pass as the ids, at a
/// control-token edge, and an offset that would split a token is an error:
/// a caller advertising a prompt prefix must never key a partial token.
#[test]
fn encode_prompt_split_reports_the_token_index_at_a_control_edge() {
    let t = tiny();
    let text = "abc<|im_start|>hi";
    let control = 3..15;
    let ranges = [control];
    let (ids, at) = t
        .encode_prompt_split(text, &ranges, 3)
        .expect("the control edge reports");
    assert_eq!(at, 1, "\"abc\" is one token");
    assert_eq!(ids, t.encode_prompt(text, &ranges).unwrap());
    let (ids, past) = t
        .encode_prompt_split(text, &ranges, text.len())
        .expect("the prompt end reports");
    assert_eq!(past, ids.len());
    assert!(
        t.encode_prompt_split(text, &ranges, 4).is_err(),
        "a boundary inside the control token is not a structure edge"
    );
}

#[test]
fn cached_multi_id_piece_after_a_control_uses_its_output_range() {
    let t = tiny();
    let text = "<|im_start|>abab<|im_start|>abab";
    let full = t.encode_prompt_with_edges(text, &[0..12, 16..28]).unwrap();
    assert_eq!(full.ids, [5, 3, 3, 5, 3, 3]);
    assert_eq!(full.edges, [(0, 0), (12, 1), (16, 3), (28, 4), (32, 6)]);
    assert_eq!(t.encode(text).unwrap(), full.ids);
}

#[test]
fn piece_memo_collision_never_reuses_the_wrong_ids() {
    let t = tiny();
    let mut cache = PieceCache::with_capacity(0);
    // Force the two different multi-ID pieces to evict each other in the local table.
    cache.use_tl = false;
    cache.slot_count = 1;
    let mut ids = Vec::new();
    for piece in ["abab", "cc", "cc", "abab"] {
        t.encode_piece_cached(piece, &mut cache, &mut ids).unwrap();
    }
    assert_eq!(ids, [3, 3, 2, 2, 2, 2, 3, 3]);
}

#[test]
fn suffix_piece_reuse_obeys_current_piece_and_control_edges() {
    let t = tiny();
    // One slot forces misses for distinct keys with the same table index.
    with_tl_cache_slots(1, || {
        for tail in ["abab", "cc", "cc", "abab", "ababab", "abab"] {
            let text = format!("<|im_start|>{tail}<|im_start|>");
            let end = 12 + tail.len();
            let ranges = [0..12, end..text.len()];
            let full = t.encode_prompt_with_edges(&text, &ranges).unwrap();
            let suffix = t.encode_prompt_from(&text, &ranges, 12).unwrap();
            assert_eq!(suffix.ids, full.ids[1..]);
            let edges: Vec<_> = full.edges[1..].iter().map(|&(b, t)| (b, t - 1)).collect();
            assert_eq!(suffix.edges, edges);
        }
    });
}

#[test]
fn tl_piece_cache_isolates_distinct_tokenizer_instances() {
    let a = tiny();
    let json_b = serde_json::json!({
        "version": "1.0",
        "added_tokens": [],
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": BYTE_LEVEL_PATTERN}}
        ]},
        "model": {
            "type": "BPE",
            "vocab": {"a": 10, "b": 11, "c": 12, "ab": 13},
            "merges": ["a b"]
        }
    });
    let b = Tokenizer::from_json(&serde_json::to_vec(&json_b).unwrap()).unwrap();
    with_tl_cache_slots(1, || {
        for _ in 0..4 {
            assert_eq!(a.encode("abab").unwrap(), [3, 3]);
            assert_eq!(b.encode("abab").unwrap(), [13, 13]);
            assert_eq!(a.encode("cc").unwrap(), [2, 2]);
            assert_eq!(b.encode("cc").unwrap(), [12, 12]);
        }
    });
}

#[test]
fn upunct_len_matches_regex_unicode_categories_exhaustively() {
    use regex::Regex;
    let re_ps = Regex::new(r"^[\p{P}\p{S}]$").unwrap();
    let re_disjoint = Regex::new(r"^[\p{L}\p{M}\p{N}\s一-龥\u{3040}-ゟ゠-ヿ]$").unwrap();
    let mut buf = [0u8; 4];
    let mut covered = 0usize;
    for cp in 0x80u32..=0x10FFFF {
        let Some(ch) = char::from_u32(cp) else {
            continue;
        };
        let s = ch.encode_utf8(&mut buf);
        let got = upunct_len(s.as_bytes(), 0);
        if got != 0 {
            assert_eq!(got, s.len(), "length mismatch for U+{cp:04X}");
            assert!(
                re_ps.is_match(s),
                "U+{cp:04X} ({ch:?}) matched upunct_len but is not [\\p{{P}}\\p{{S}}]"
            );
            assert!(
                !re_disjoint.is_match(s),
                "U+{cp:04X} ({ch:?}) overlapped L/M/N/s/CJK"
            );
            covered += 1;
        }
    }
    assert!(
        covered >= 1200,
        "expected full fast punct/sym set, got {covered}"
    );
}

#[test]
fn single_pass_fast_pretok_matches_regex_across_mixed_unicode_edges() {
    let ds_splits = [
        Split::new(DEEPSEEK_V41_SPLIT_0).unwrap(),
        Split::new(DEEPSEEK_V41_SPLIT_1).unwrap(),
        Split::new(DEEPSEEK_V41_SPLIT_2_ESCAPED).unwrap(),
    ];
    let gpt4_cl100k = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}{1,3}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    let gpt4_qwen = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    let gpt4_plain = BYTE_LEVEL_PATTERN;
    let gpt4_cases = [
        (gpt4_cl100k, 3u8, true),
        (gpt4_qwen, 1u8, true),
        (gpt4_plain, 1u8, false),
    ];

    let samples = [
        "",
        "hello world 12345 foo_bar",
        "alpha—beta…gamma→delta｜epsilon§zeta≤eta×theta≈iota’kappa“lambda”",
        "  —  …\n\n  →  foo",
        " .—\r\n  123—45—6",
        "12٣45 ١٢٣ 123٣ 1234٣",
        "fooé bar\u{0301} baz—é —é .é 'sé 's\u{0301} 'reé 't—",
        " \n \u{2003}\n  \u{00A0}\n  —\u{2003}\n",
        "  aé  1é  .é  中文  a中文  \x00é  \x00\x01é  \x00—",
        "   \x00a \x00\x01\x02 — \x00\x01é",
        "—foo  —foo .—foo  .—é",
        "«quoted» — “smart” ‘single’ • bullet ── box ───┼──→ end",
        "café—naïve…résumé→日本語—한국어—العربية—🚀—done",
        "  \t  \n  \t  —\r\n  \t  é\n",
    ];

    for sample in samples {
        let mut expected = Vec::new();
        let _ = visit_split_pieces(&ds_splits, sample, 0, &mut |r| {
            expected.push(r);
            std::ops::ControlFlow::<()>::Continue(())
        });
        let mut actual = Vec::new();
        let _ = visit_deepseek_pieces(sample, 0, &ds_splits, &mut |r| {
            actual.push(r);
            std::ops::ControlFlow::<()>::Continue(())
        });
        assert_eq!(actual, expected, "DeepSeekV41 mismatch on {sample:?}");

        for (pat, digit_max, space_lookahead) in gpt4_cases {
            assert_eq!(
                FastPretok::detect(&[pat]),
                FastPretok::Gpt4 {
                    digit_max,
                    space_lookahead
                }
            );
            let splits = [Split::new(pat).unwrap()];
            let mut expected = Vec::new();
            let _ = visit_split_pieces(&splits, sample, 0, &mut |r| {
                expected.push(r);
                std::ops::ControlFlow::<()>::Continue(())
            });
            let mut actual = Vec::new();
            let _ = visit_gpt4_pieces(sample, 0, digit_max, space_lookahead, &splits, &mut |r| {
                actual.push(r);
                std::ops::ControlFlow::<()>::Continue(())
            });
            assert_eq!(
                actual, expected,
                "Gpt4(d={digit_max}, la={space_lookahead}) mismatch on {sample:?}"
            );
        }
    }
}

#[test]
fn direct_vocab_mid_buckets_and_hot_short_are_exact() {
    let mut part = VerifiedDirectPart::with_capacity(2048);
    let mut expected: Vec<(Vec<u8>, u32)> = Vec::new();
    // Mix lengths 2..=12 including embedded NULs and overwrites.
    for i in 0u32..512 {
        for len in [2usize, 3, 5, 6, 7, 8, 9, 12] {
            let mut key = vec![0u8; len];
            key[0] = (i & 0xff) as u8;
            key[1] = ((i >> 8) as u8).wrapping_add(len as u8);
            if len >= 6 {
                key[len - 1] = if i % 3 == 0 { 0 } else { (i % 251) as u8 };
            }
            let id = (i * 10 + len as u32) + 1;
            part.push(&key, id);
            expected.push((key, id));
        }
    }
    // Overwrite a 6-byte, 7-byte, and 8-byte key to verify last-writer-wins.
    for len in 6..=8 {
        let mut key = vec![0u8; len];
        key[0] = 7;
        key[1] = len as u8;
        let new_id = 99_000 + len as u32;
        part.push(&key, new_id);
        for (k, v) in &mut expected {
            if k == &key {
                *v = new_id;
            }
        }
    }
    let dv = DirectVocab::from_verified_parts(vec![part], 2);
    assert_eq!(
        dv.has_hot_filters(),
        (true, true),
        "both 8-way hot_short and 5-way hot_mid L1/L2 filters must populate at vocab scale"
    );
    for (key, id) in &expected {
        assert_eq!(dv.get(key), Some(*id), "key={key:?}");
    }
    // Absent keys of length 6..=8 with identical prefix bytes but different lengths must miss.
    assert_eq!(dv.get(&[7, 6, 0, 0, 0, 0, 0]), None);
    assert_eq!(dv.get(&[7, 6, 0, 0, 0, 0, 0, 0]), None);
    assert_eq!(dv.get(b"absent6"), None);
}

#[test]
fn dsv41_fast_tables_and_parallel_ephemeral_workers_match_uncached_oracle() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/deepseek-recipe/tokenizer.json.zst");
    let json = zstd::stream::decode_all(std::fs::File::open(path).expect("dsv41 fixture"))
        .expect("zstd decode");
    let fast = Tokenizer::from_json(&json).expect("dsv41 fast");
    let mut oracle = Tokenizer::from_json(&json).expect("dsv41 oracle");
    oracle.direct_vocab.clear();
    oracle.ascii_pair = Box::new([]);
    oracle.fast_pretok = FastPretok::None;

    assert_eq!(
        fast.direct_vocab.has_hot_filters(),
        (true, true),
        "DSV4.1 must populate both hot_short and hot_mid"
    );

    let sample = concat!(
        "fn check_parity(x: usize) -> Result<(), Error> { // note — check ≤ 42… → ok\n",
        "    let s = \"foo｜bar §10.1 ×2 ≈ 3.14 ‘quoted’ “double” ↔ end\";\n",
        "    let cjk = \"你好世界日本語テスト\";\n",
        "    let ar = \"١٢٣4567890 αβγ café 🚀👩‍💻\";\n",
        "    let long_ident = \"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa_1234567890_zzz\";\n",
        "    println!(\"{s} {cjk} {ar} {long_ident} {x}\");\n",
        "}\n"
    );
    // Repeated >64 KiB buffer exercises parallel scoped workers (`PieceCache::ephemeral`).
    let large = sample.repeat(260);
    assert!(large.len() > 64 * 1024);

    // Run under 1-set forced TL collisions + interleaved tokenizer switching (fast <-> oracle).
    with_tl_cache_slots(1, || {
        let fast_enc = fast.encode_prompt_with_edges(sample, &[]).unwrap();
        let oracle_enc = oracle.encode_prompt_with_edges(sample, &[]).unwrap();
        assert_eq!(fast_enc.ids, oracle_enc.ids, "sample ids mismatch");
        assert_eq!(fast_enc.edges, oracle_enc.edges, "sample edges mismatch");

        // Second pass hits warm 1-set 2-way TL cache after switching back from `oracle`.
        let fast_enc_warm = fast.encode_prompt_with_edges(sample, &[]).unwrap();
        assert_eq!(fast_enc_warm.ids, oracle_enc.ids);
        assert_eq!(fast_enc_warm.edges, oracle_enc.edges);

        // `encode`, `encode_prompt_with_tail_edges`, and `encode_prompt_from` parity.
        assert_eq!(fast.encode(sample).unwrap(), oracle.encode(sample).unwrap());
        let cut = fast_enc.edges[fast_enc.edges.len() / 2].0;
        let fast_tail = fast
            .encode_prompt_with_tail_edges(sample, &[], cut)
            .unwrap();
        let oracle_tail = oracle
            .encode_prompt_with_tail_edges(sample, &[], cut)
            .unwrap();
        assert_eq!(fast_tail.ids, oracle_tail.ids);
        assert_eq!(fast_tail.edges, oracle_tail.edges);

        let fast_from = fast.encode_prompt_from(sample, &[], cut).unwrap();
        let oracle_from = oracle.encode_prompt_from(sample, &[], cut).unwrap();
        assert_eq!(fast_from.ids, oracle_from.ids);
        assert_eq!(fast_from.edges, oracle_from.edges);
    });

    // Large buffer triggers parallel fast chunks + ephemeral workers.
    let fast_large = fast.encode_prompt_with_edges(&large, &[]).unwrap();
    let oracle_large = oracle.encode_prompt_with_edges(&large, &[]).unwrap();
    assert_eq!(
        fast_large.ids, oracle_large.ids,
        "large parallel ids mismatch"
    );
    assert_eq!(
        fast_large.edges, oracle_large.edges,
        "large parallel edges mismatch"
    );
    assert_eq!(
        fast.encode(&large).unwrap(),
        oracle.encode(&large).unwrap(),
        "large parallel encode mismatch"
    );
}

#[test]
fn swar_find_byte_and_find_byte2_match_scalar() {
    for len in 0..=40 {
        let mut buf = vec![b'x'; len];
        assert_eq!(find_byte(&buf, b'<'), None);
        assert_eq!(find_byte2(&buf, b'<', b'>'), None);
        for pos in 0..len {
            buf[pos] = b'<';
            assert_eq!(find_byte(&buf, b'<'), Some(pos));
            assert_eq!(find_byte2(&buf, b'<', b'>'), Some(pos));
            buf[pos] = b'>';
            assert_eq!(find_byte2(&buf, b'<', b'>'), Some(pos));
            buf[pos] = b'x';
        }
    }
}

#[test]
fn encode_prompt_chunk_from_matches_full_across_structural_interior_and_many_ranges() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/deepseek-recipe/tokenizer.json.zst");
    let json = zstd::stream::decode_all(std::fs::File::open(path).expect("dsv41 fixture"))
        .expect("zstd decode");
    let tok = Tokenizer::from_json(&json).expect("dsv41 tokenizer");
    let mut text = String::new();
    let mut ranges = Vec::new();
    let push_special =
        |text: &mut String, ranges: &mut Vec<std::ops::Range<usize>>, spelling: &str| {
            let s = text.len();
            text.push_str(spelling);
            ranges.push(s..text.len());
        };
    push_special(&mut text, &mut ranges, "<｜begin▁of▁sentence｜>");
    text.push_str("System instructions for DSV41.\n\n");
    for turn in 0..20 {
        push_special(&mut text, &mut ranges, "<｜User｜>");
        text.push_str(&format!(
            "Turn {turn}: inspect fn foo_{turn}(x: usize) -> usize {{ x + 1 }} — café.\n"
        ));
        push_special(&mut text, &mut ranges, "<｜Assistant｜>");
        push_special(&mut text, &mut ranges, "<think>");
        text.push_str(&format!("Reasoning step {turn}."));
        push_special(&mut text, &mut ranges, "</think>");
        text.push_str(&format!("Answer {turn}."));
    }
    let full = tok.encode_prompt_with_edges(&text, &ranges).unwrap();

    // Test: (1) chunk_base == 0, (2) structural range start & end, (3) >32
    // suffix ranges (heap spill), (4) interior plain piece cut inside a turn.
    let probe_cases = [
        (0usize, 0usize, 0usize, text.len()),
        (ranges[4].start, 4, ranges[4].start, ranges[60].start),
        (ranges[4].end, 5, ranges[4].end, ranges[60].start),
        (ranges[50].end, 51, ranges[50].end, ranges[60].start),
    ];
    for (chunk_base, range_idx, cut, piece_from) in probe_cases {
        let expected = tok
            .encode_prompt_from_with_tail_edges(&text, &ranges, cut, piece_from)
            .unwrap();
        let actual = tok
            .encode_prompt_chunk_from_with_tail_edges(
                &text[chunk_base..],
                chunk_base,
                &ranges[range_idx..],
                cut,
                piece_from,
            )
            .unwrap();
        assert_eq!(actual.ids, expected.ids, "base={chunk_base} cut={cut}");
        assert_eq!(actual.edges, expected.edges, "base={chunk_base} cut={cut}");
    }

    // Interior piece cut strictly inside the final user plain segment.
    let user_range_idx = ranges.len() - 4;
    let seg_start = ranges[user_range_idx].end;
    let seg_end = ranges[user_range_idx + 1].start;
    let interior_cut = full
        .edges
        .iter()
        .find(|&&(b, _)| b > seg_start + 8 && b < seg_end - 4)
        .expect("interior piece edge")
        .0;
    let expected = tok
        .encode_prompt_from_with_tail_edges(&text, &ranges, interior_cut, seg_start)
        .unwrap();
    let actual = tok
        .encode_prompt_chunk_from_with_tail_edges(
            &text[seg_start..],
            seg_start,
            &ranges[user_range_idx + 1..],
            interior_cut,
            seg_start,
        )
        .unwrap();
    assert_eq!(actual.ids, expected.ids);
    assert_eq!(actual.edges, expected.edges);

    // Out-of-bounds start and straddling range must be refused cleanly.
    assert!(tok
        .encode_prompt_chunk_from_with_tail_edges(
            &text[seg_start..],
            seg_start,
            &ranges[user_range_idx + 1..],
            seg_start - 1,
            seg_start,
        )
        .is_err());
    let bad_range = (seg_start - 1)..(seg_start + 2);
    assert!(tok
        .encode_prompt_chunk_from_with_tail_edges(
            &text[seg_start..],
            seg_start,
            std::slice::from_ref(&bad_range),
            seg_start,
            seg_start,
        )
        .is_err());
}

#[test]
#[ignore = "CPU release A/B microbenchmark for scalar vs AVX2 tokenizer hot paths on real DSV41"]
fn bench_tokenizer_hot_paths() {
    use super::super::{push_edge, segment_threads, PromptBuffer, PromptItem};
    use std::hint::black_box;
    use std::time::Instant;

    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/deepseek-recipe/tokenizer.json.zst");
    let json = zstd::stream::decode_all(std::fs::File::open(path).expect("dsv41 fixture"))
        .expect("zstd decode");
    let tok = Tokenizer::from_json(&json).expect("dsv41 tokenizer");
    assert_eq!(tok.direct_vocab.has_hot_filters(), (true, true));

    // Use real non-repeating ~200 KiB Rust source (`tokenizer.rs`) so the CPU
    // branch predictor cannot memorize an 850-byte repeating loop.
    let prompt = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/tokenizer.rs"),
    )
    .expect("read tokenizer.rs");

    let ds_splits = [
        Split::new(DEEPSEEK_V41_SPLIT_0).unwrap(),
        Split::new(DEEPSEEK_V41_SPLIT_1).unwrap(),
        Split::new(DEEPSEEK_V41_SPLIT_2_ESCAPED).unwrap(),
    ];
    let gpt4_cl100k = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}{1,3}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    let gpt4_splits = [Split::new(gpt4_cl100k).unwrap()];

    let mut pieces: Vec<&[u8]> = Vec::with_capacity(80_000);
    let _ = visit_deepseek_pieces(&prompt, 0, &ds_splits, &mut |r| {
        pieces.push(&prompt.as_bytes()[r]);
        std::ops::ControlFlow::<()>::Continue(())
    });
    let short_pieces: Vec<&[u8]> = pieces
        .iter()
        .copied()
        .filter(|p| (3..=5).contains(&p.len()))
        .collect();
    let mid_pieces: Vec<&[u8]> = pieces
        .iter()
        .copied()
        .filter(|p| (6..=8).contains(&p.len()))
        .collect();
    let mut miss_mid: Vec<Vec<u8>> = Vec::with_capacity(4096);
    for i in 0..4096u32 {
        miss_mid.push(format!("~z{:05}", i).into_bytes());
    }

    let iters = 200usize;
    let mut sink = 0usize;

    // 1. DeepSeek pre-tokenizer: scalar vs AVX2
    let t0 = Instant::now();
    for _ in 0..iters {
        let mut cnt = 0usize;
        let _ = visit_deepseek_pieces(black_box(&prompt), 0, &ds_splits, &mut |r| {
            cnt = cnt.wrapping_add(r.end - r.start);
            std::ops::ControlFlow::<()>::Continue(())
        });
        sink = sink.wrapping_add(cnt);
    }
    let ds_scalar_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

    let t1 = Instant::now();
    for _ in 0..iters {
        let mut cnt = 0usize;
        let _ = FastPretok::DeepSeekV41.visit_pieces(black_box(&prompt), 0, &ds_splits, &mut |r| {
            cnt = cnt.wrapping_add(r.end - r.start);
            std::ops::ControlFlow::<()>::Continue(())
        });
        sink = sink.wrapping_add(cnt);
    }
    let ds_avx2_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;

    // 2. GPT-4 pre-tokenizer: scalar vs AVX2
    let t2 = Instant::now();
    for _ in 0..iters {
        let mut cnt = 0usize;
        let _ = visit_gpt4_pieces(black_box(&prompt), 0, 3, true, &gpt4_splits, &mut |r| {
            cnt = cnt.wrapping_add(r.end - r.start);
            std::ops::ControlFlow::<()>::Continue(())
        });
        sink = sink.wrapping_add(cnt);
    }
    let g4_scalar_us = t2.elapsed().as_secs_f64() * 1e6 / iters as f64;

    let g4_fast = FastPretok::Gpt4 {
        digit_max: 3,
        space_lookahead: true,
    };
    let t3 = Instant::now();
    for _ in 0..iters {
        let mut cnt = 0usize;
        let _ = g4_fast.visit_pieces(black_box(&prompt), 0, &gpt4_splits, &mut |r| {
            cnt = cnt.wrapping_add(r.end - r.start);
            std::ops::ControlFlow::<()>::Continue(())
        });
        sink = sink.wrapping_add(cnt);
    }
    let g4_avx2_us = t3.elapsed().as_secs_f64() * 1e6 / iters as f64;

    // 3. find_byte / find_byte2 (SWAR vs AVX2) on 256 KiB scan
    let scan_buf = vec![b'a'; 262_144];
    let t_fb0 = Instant::now();
    for _ in 0..iters {
        sink = sink.wrapping_add(find_byte_swar(black_box(&scan_buf), b'<').unwrap_or(0));
    }
    let fb_swar_us = t_fb0.elapsed().as_secs_f64() * 1e6 / iters as f64;

    let t_fb1 = Instant::now();
    for _ in 0..iters {
        sink = sink.wrapping_add(find_byte(black_box(&scan_buf), b'<').unwrap_or(0));
    }
    let fb_avx2_us = t_fb1.elapsed().as_secs_f64() * 1e6 / iters as f64;

    let t_fb2_0 = Instant::now();
    for _ in 0..iters {
        sink = sink.wrapping_add(find_byte2_swar(black_box(&scan_buf), b'<', b'>').unwrap_or(0));
    }
    let fb2_swar_us = t_fb2_0.elapsed().as_secs_f64() * 1e6 / iters as f64;

    let t_fb2_1 = Instant::now();
    for _ in 0..iters {
        sink = sink.wrapping_add(find_byte2(black_box(&scan_buf), b'<', b'>').unwrap_or(0));
    }
    let fb2_avx2_us = t_fb2_1.elapsed().as_secs_f64() * 1e6 / iters as f64;

    // 4. Real DSV41 DirectVocab::get_or_hash: scalar vs AVX2
    let vocab = &tok.direct_vocab;
    let mut vsink = 0u64;
    let tv0 = Instant::now();
    for _ in 0..iters {
        for &p in &pieces {
            vsink = vsink.wrapping_add(vocab.get_or_hash(black_box(p)).unwrap_or(0) as u64);
        }
    }
    let dv_all_scalar_us = tv0.elapsed().as_secs_f64() * 1e6 / iters as f64;

    let tv1 = Instant::now();
    for _ in 0..iters {
        for &p in &short_pieces {
            vsink = vsink.wrapping_add(vocab.get_or_hash(black_box(p)).unwrap_or(0) as u64);
        }
    }
    let dv_short_scalar_ns =
        tv1.elapsed().as_secs_f64() * 1e9 / (iters * short_pieces.len()) as f64;

    let tv2 = Instant::now();
    for _ in 0..iters {
        for &p in &mid_pieces {
            vsink = vsink.wrapping_add(vocab.get_or_hash(black_box(p)).unwrap_or(0) as u64);
        }
    }
    let dv_mid_hit_scalar_ns =
        tv2.elapsed().as_secs_f64() * 1e9 / (iters * mid_pieces.len()) as f64;

    let tv3 = Instant::now();
    for _ in 0..iters {
        for p in &miss_mid {
            vsink =
                vsink.wrapping_add(vocab.get_or_hash(black_box(p.as_slice())).unwrap_or(0) as u64);
        }
    }
    let dv_mid_miss_scalar_ns = tv3.elapsed().as_secs_f64() * 1e9 / (iters * miss_mid.len()) as f64;

    #[cfg(target_arch = "x86_64")]
    let (dv_all_avx2_us, dv_short_avx2_ns, dv_mid_hit_avx2_ns, dv_mid_miss_avx2_ns) =
        if super::super::simd::has_avx2() {
            let ta0 = Instant::now();
            for _ in 0..iters {
                // SAFETY: `has_avx2()` checked above.
                vsink = vsink.wrapping_add(unsafe {
                    super::super::simd::bench_direct_vocab_batch_avx2(vocab, black_box(&pieces))
                });
            }
            let a_all = ta0.elapsed().as_secs_f64() * 1e6 / iters as f64;

            let ta1 = Instant::now();
            for _ in 0..iters {
                // SAFETY: `has_avx2()` checked above.
                vsink = vsink.wrapping_add(unsafe {
                    super::super::simd::bench_direct_vocab_batch_avx2(
                        vocab,
                        black_box(&short_pieces),
                    )
                });
            }
            let a_short = ta1.elapsed().as_secs_f64() * 1e9 / (iters * short_pieces.len()) as f64;

            let ta2 = Instant::now();
            for _ in 0..iters {
                // SAFETY: `has_avx2()` checked above.
                vsink = vsink.wrapping_add(unsafe {
                    super::super::simd::bench_direct_vocab_batch_avx2(vocab, black_box(&mid_pieces))
                });
            }
            let a_mid_hit = ta2.elapsed().as_secs_f64() * 1e9 / (iters * mid_pieces.len()) as f64;

            let ta3 = Instant::now();
            for _ in 0..iters {
                // SAFETY: `has_avx2()` checked above.
                vsink = vsink.wrapping_add(unsafe {
                    super::super::simd::bench_direct_vocab_vec_batch_avx2(
                        vocab,
                        black_box(&miss_mid),
                    )
                });
            }
            let a_mid_miss = ta3.elapsed().as_secs_f64() * 1e9 / (iters * miss_mid.len()) as f64;
            (a_all, a_short, a_mid_hit, a_mid_miss)
        } else {
            (0.0, 0.0, 0.0, 0.0)
        };

    // 5. End-to-end single-thread segment encode on real DSV41: scalar vs fused AVX2
    let mut scalar_ids = Vec::with_capacity(80_000);
    let mut avx2_ids = Vec::with_capacity(80_000);
    let iters_e2e = 100usize;

    let te0 = Instant::now();
    for _ in 0..iters_e2e {
        scalar_ids.clear();
        let mut cache = PieceCache::with_capacity(prompt.len() / 16);
        let seg_bytes = prompt.as_bytes();
        let _ = visit_deepseek_pieces(black_box(&prompt), 0, &tok.splits, &mut |piece| {
            tok.encode_byte_level_piece(
                &seg_bytes[piece.start..piece.end],
                &mut cache,
                &mut scalar_ids,
            )
            .unwrap();
            std::ops::ControlFlow::<()>::Continue(())
        });
        sink = sink.wrapping_add(scalar_ids.len());
    }
    let e2e_scalar_us = te0.elapsed().as_secs_f64() * 1e6 / iters_e2e as f64;

    let te1 = Instant::now();
    for _ in 0..iters_e2e {
        avx2_ids.clear();
        let mut cache = PieceCache::with_capacity(prompt.len() / 16);
        tok.encode_segment_pieces(black_box(&prompt), &mut cache, &mut avx2_ids)
            .unwrap();
        sink = sink.wrapping_add(avx2_ids.len());
    }
    let e2e_avx2_us = te1.elapsed().as_secs_f64() * 1e6 / iters_e2e as f64;
    assert_eq!(
        avx2_ids, scalar_ids,
        "e2e AVX2 != scalar on 256KiB DSV41 prompt"
    );

    // 6. Full Tokenizer::encode (parallel + added-token scan) on 200 KiB DSV41 prompt
    // Warm the persistent worker pool once, then run interleaved A/B against legacy
    // `std::thread::scope` + `PieceCache::ephemeral`.
    let _ = tok.encode(black_box(&prompt)).unwrap();
    let cuts_ab = tok.fast_pretok.balanced_chunk_cuts(&prompt, 6);
    let mut legacy_encode_ns = 0.0f64;
    let mut new_encode_ns = 0.0f64;
    let tok_ref = &tok;
    for _ in 0..iters_e2e {
        let ta = Instant::now();
        let chunks = cuts_ab.len() - 1;
        let parts: Vec<Vec<u32>> = std::thread::scope(|scope| {
            let hs: Vec<_> = cuts_ab[..chunks]
                .windows(2)
                .map(|w| {
                    let sub = &prompt[w[0]..w[1]];
                    scope.spawn(move || {
                        let mut ids = Vec::with_capacity(sub.len() / 3);
                        let mut cache = PieceCache::ephemeral(sub.len() / 16);
                        tok_ref
                            .encode_segment_pieces(sub, &mut cache, &mut ids)
                            .unwrap();
                        ids
                    })
                })
                .collect();
            let last_sub = &prompt[cuts_ab[chunks - 1]..cuts_ab[chunks]];
            let mut last_ids = Vec::with_capacity(last_sub.len() / 3);
            let mut last_cache = PieceCache::with_capacity(last_sub.len() / 16);
            tok_ref
                .encode_segment_pieces(last_sub, &mut last_cache, &mut last_ids)
                .unwrap();
            let mut v = Vec::with_capacity(chunks);
            for h in hs {
                v.push(h.join().unwrap());
            }
            v.push(last_ids);
            v
        });
        let total: usize = parts.iter().map(Vec::len).sum();
        let mut leg_out = Vec::with_capacity(total);
        for p in parts {
            leg_out.extend_from_slice(&p);
        }
        legacy_encode_ns += ta.elapsed().as_nanos() as f64;
        sink = sink.wrapping_add(leg_out.len());

        let tb = Instant::now();
        let ids = tok.encode(black_box(&prompt)).unwrap();
        new_encode_ns += tb.elapsed().as_nanos() as f64;
        sink = sink.wrapping_add(ids.len());
    }
    let legacy_encode_us = legacy_encode_ns / (iters_e2e as f64 * 1e3);
    let full_encode_us = new_encode_ns / (iters_e2e as f64 * 1e3);

    // Multi-turn production prompt benchmark matching `prompt_token_cache`
    // (`encode_prompt_with_tail_edges`) and `admission_suffix_reuse_costs`
    // (`encode_prompt_with_edges`), interleaved against legacy `std::thread::scope`
    // + `PieceCache::ephemeral`.
    let unit_text = "The quick brown fox jumps over the lazy dog while the compiler reads the symbol table, resolves the relocation and emits the section. fn main() { let n = 42; println!(\"{n}\"); }\n".repeat(2);
    let user_ctrl = tok
        .added_tokens()
        .iter()
        .find(|a| a.content.contains("User") || a.special)
        .map(|a| a.content.as_str())
        .unwrap_or("<｜User｜>");
    for &turns in &[500usize, 2_000, 5_400] {
        let mut rendered = String::with_capacity(turns * (unit_text.len() + user_ctrl.len()));
        let mut ranges = Vec::with_capacity(turns);
        for _ in 0..turns {
            let s = rendered.len();
            rendered.push_str(user_ctrl);
            ranges.push(s..rendered.len());
            rendered.push_str(&unit_text);
        }
        let tail_start = rendered.len().saturating_sub(2048);
        let iters_p = if turns <= 500 { 25 } else { 10 };
        let mut leg_tail_ns = 0.0f64;
        let mut new_tail_ns = 0.0f64;
        let mut tok_cnt = 0usize;
        let threads = segment_threads(rendered.len()).max(2);

        for _ in 0..iters_p {
            let tl = Instant::now();
            tok.check_special_ranges(black_box(&rendered), &ranges)
                .unwrap();
            let mut leg_items = Vec::with_capacity(ranges.len() * 2 + 1);
            let mut cur = 0usize;
            let mut pbytes = 0usize;
            for r in &ranges {
                if cur < r.start {
                    let seg = &rendered[cur..r.start];
                    pbytes += seg.len();
                    leg_items.push(PromptItem::Plain {
                        base: cur,
                        text: seg,
                        edge_start: true,
                        edge_end: true,
                        record_pieces: cur + seg.len() > tail_start,
                    });
                }
                let id = tok.added_id(&rendered[r.clone()]).unwrap();
                leg_items.push(PromptItem::Control {
                    start: r.start,
                    end: r.end,
                    id,
                });
                cur = r.end;
            }
            if cur < rendered.len() {
                pbytes += rendered.len() - cur;
                leg_items.push(PromptItem::Plain {
                    base: cur,
                    text: &rendered[cur..],
                    edge_start: true,
                    edge_end: true,
                    record_pieces: true,
                });
            }
            let per_group = (pbytes / threads).max(1);
            let mut leg_flat = Vec::with_capacity(leg_items.len() + threads);
            let mut leg_groups = Vec::with_capacity(threads);
            let mut gs = 0usize;
            let mut acc = 0usize;
            for it in leg_items {
                if let PromptItem::Plain { text, .. } = it {
                    acc += text.len();
                }
                leg_flat.push(it);
                if leg_groups.len() + 1 < threads && acc >= per_group {
                    leg_groups.push(gs..leg_flat.len());
                    gs = leg_flat.len();
                    acc = 0;
                }
            }
            if gs < leg_flat.len() {
                leg_groups.push(gs..leg_flat.len());
            }
            let last = leg_groups.len() - 1;
            let parts: Vec<PromptBuffer> = std::thread::scope(|scope| {
                let hs: Vec<_> = leg_groups[..last]
                    .iter()
                    .map(|rg| {
                        let grp = &leg_flat[rg.clone()];
                        scope.spawn(move || {
                            let gb: usize = grp
                                .iter()
                                .map(|it| match it {
                                    PromptItem::Plain { text, .. } => text.len(),
                                    PromptItem::Control { .. } => 0,
                                })
                                .sum();
                            let mut b = PromptBuffer {
                                ids: Vec::with_capacity(gb / 3 + grp.len()),
                                edges: Vec::with_capacity(grp.len() * 2 + 2),
                            };
                            let mut c = PieceCache::ephemeral(gb / 8);
                            for it in grp {
                                match *it {
                                    PromptItem::Plain {
                                        base,
                                        text,
                                        edge_start,
                                        edge_end,
                                        record_pieces,
                                    } => {
                                        tok_ref
                                            .encode_segment_edges_cached(
                                                text,
                                                base,
                                                edge_start,
                                                edge_end,
                                                record_pieces,
                                                false,
                                                &mut c,
                                                &mut b,
                                            )
                                            .unwrap();
                                    }
                                    PromptItem::Control { start, end, id } => {
                                        push_edge(&mut b.edges, start, b.ids.len());
                                        b.ids.push(id);
                                        push_edge(&mut b.edges, end, b.ids.len());
                                    }
                                }
                            }
                            b
                        })
                    })
                    .collect();
                let last_grp = &leg_flat[leg_groups[last].clone()];
                let gb: usize = last_grp
                    .iter()
                    .map(|it| match it {
                        PromptItem::Plain { text, .. } => text.len(),
                        PromptItem::Control { .. } => 0,
                    })
                    .sum();
                let mut lb = PromptBuffer {
                    ids: Vec::with_capacity(gb / 3 + last_grp.len()),
                    edges: Vec::with_capacity(last_grp.len() * 2 + 2),
                };
                let mut lc = PieceCache::with_capacity(gb / 8);
                for it in last_grp {
                    match *it {
                        PromptItem::Plain {
                            base,
                            text,
                            edge_start,
                            edge_end,
                            record_pieces,
                        } => {
                            tok_ref
                                .encode_segment_edges_cached(
                                    text,
                                    base,
                                    edge_start,
                                    edge_end,
                                    record_pieces,
                                    false,
                                    &mut lc,
                                    &mut lb,
                                )
                                .unwrap();
                        }
                        PromptItem::Control { start, end, id } => {
                            push_edge(&mut lb.edges, start, lb.ids.len());
                            lb.ids.push(id);
                            push_edge(&mut lb.edges, end, lb.ids.len());
                        }
                    }
                }
                let mut out = Vec::with_capacity(leg_groups.len());
                for h in hs {
                    out.push(h.join().unwrap());
                }
                out.push(lb);
                out
            });
            let tids: usize = parts.iter().map(|p| p.ids.len()).sum();
            let tedges: usize = parts.iter().map(|p| p.edges.len()).sum();
            let mut lout = Vec::with_capacity(tids);
            let mut ledges = Vec::with_capacity(tedges + 2);
            ledges.push((0, 0));
            for p in parts {
                let bt = lout.len();
                lout.extend_from_slice(&p.ids);
                for (b, t) in p.edges {
                    push_edge(&mut ledges, b, bt + t);
                }
            }
            push_edge(&mut ledges, rendered.len(), lout.len());
            leg_tail_ns += tl.elapsed().as_nanos() as f64;
            sink = sink.wrapping_add(lout.len() ^ ledges.len());

            let tn = Instant::now();
            let enc = tok
                .encode_prompt_with_tail_edges(black_box(&rendered), &ranges, tail_start)
                .unwrap();
            new_tail_ns += tn.elapsed().as_nanos() as f64;
            tok_cnt = enc.ids.len();
            assert_eq!(enc.ids, lout);
            assert_eq!(enc.edges, ledges);
            sink = sink.wrapping_add(enc.edges.len());
        }
        let leg_us = leg_tail_ns / (iters_p as f64 * 1e3);
        let new_us = new_tail_ns / (iters_p as f64 * 1e3);
        eprintln!(
            "PROMPT_TAIL_AB turns={turns:4} bytes={:7} tokens={tok_cnt:6} legacy_scope={leg_us:7.1}us new_pool={new_us:7.1}us speedup={:.2}x",
            rendered.len(),
            leg_us / new_us
        );
    }

    // 4-rank concurrent 64k cold prompt encode A/B (simulating DP4-EP4 concurrent admission).
    let mut rendered_64k = String::with_capacity(760 * (unit_text.len() + user_ctrl.len()));
    let mut ranges_64k = Vec::with_capacity(760);
    for _ in 0..760 {
        let s = rendered_64k.len();
        rendered_64k.push_str(user_ctrl);
        ranges_64k.push(s..rendered_64k.len());
        rendered_64k.push_str(&unit_text);
    }
    let tail_64k = rendered_64k.len().saturating_sub(2048);
    let t_4r = Instant::now();
    for _ in 0..10 {
        std::thread::scope(|s| {
            let hs: Vec<_> = (0..4)
                .map(|_| {
                    let r_ref = &rendered_64k;
                    let rg_ref = &ranges_64k;
                    s.spawn(move || {
                        tok_ref
                            .encode_prompt_with_tail_edges(r_ref, rg_ref, tail_64k)
                            .unwrap()
                            .ids
                            .len()
                    })
                })
                .collect();
            for h in hs {
                sink = sink.wrapping_add(h.join().unwrap());
            }
        });
    }
    let four_rank_us = t_4r.elapsed().as_secs_f64() * 1e6 / 10.0;
    eprintln!(
        "CONCURRENT_4RANK_64K: total_wall={four_rank_us:.1}us ({:.1}us/rank)",
        four_rank_us / 4.0
    );
    eprintln!(
        "INTERLEAVED_AB_200K: legacy_scope_ephemeral={legacy_encode_us:.1}us new_pool_encode={full_encode_us:.1}us speedup={:.2}x",
        legacy_encode_us / full_encode_us
    );

    eprintln!(
        "\n=== REAL DSV41 256 KiB TOKENIZER A/B BENCH ({} bytes, {} pieces, {} tokens) ===\n\
         ds_pretok:    scalar={:.1}us  avx2={:.1}us  ({:.2}x)\n\
         g4_pretok:    scalar={:.1}us  avx2={:.1}us  ({:.2}x)\n\
         find_byte:    swar={:.2}us    avx2={:.2}us  ({:.2}x)\n\
         find_byte2:   swar={:.2}us    avx2={:.2}us  ({:.2}x)\n\
         dv_all:       scalar={:.1}us  avx2={:.1}us  ({:.2}x)\n\
         dv_short:     scalar={:.2}ns  avx2={:.2}ns  ({:.2}x)\n\
         dv_mid_hit:   scalar={:.2}ns  avx2={:.2}ns  ({:.2}x)\n\
         dv_mid_miss:  scalar={:.2}ns  avx2={:.2}ns  ({:.2}x)\n\
         e2e_1thread:  scalar={:.1}us  avx2={:.1}us  ({:.2}x)  ({:.2} -> {:.2} GB/s)\n\
         full_encode:  {:.1}us ({:.2} GB/s)  [sinks {} {}]\n",
        prompt.len(),
        pieces.len(),
        avx2_ids.len(),
        ds_scalar_us,
        ds_avx2_us,
        ds_scalar_us / ds_avx2_us,
        g4_scalar_us,
        g4_avx2_us,
        g4_scalar_us / g4_avx2_us,
        fb_swar_us,
        fb_avx2_us,
        fb_swar_us / fb_avx2_us,
        fb2_swar_us,
        fb2_avx2_us,
        fb2_swar_us / fb2_avx2_us,
        dv_all_scalar_us,
        dv_all_avx2_us,
        dv_all_scalar_us / dv_all_avx2_us,
        dv_short_scalar_ns,
        dv_short_avx2_ns,
        dv_short_scalar_ns / dv_short_avx2_ns,
        dv_mid_hit_scalar_ns,
        dv_mid_hit_avx2_ns,
        dv_mid_hit_scalar_ns / dv_mid_hit_avx2_ns,
        dv_mid_miss_scalar_ns,
        dv_mid_miss_avx2_ns,
        dv_mid_miss_scalar_ns / dv_mid_miss_avx2_ns,
        e2e_scalar_us,
        e2e_avx2_us,
        e2e_scalar_us / e2e_avx2_us,
        (prompt.len() as f64) / (e2e_scalar_us * 1e3),
        (prompt.len() as f64) / (e2e_avx2_us * 1e3),
        full_encode_us,
        (prompt.len() as f64) / (full_encode_us * 1e3),
        black_box(sink),
        black_box(vsink),
    );
}

#[test]
#[ignore = "CPU release A/B benchmark for Tokenizer::from_json cold boot (DSV41 128k & 248k)"]
fn bench_tokenizer_cold_boot() {
    use std::hint::black_box;
    use std::time::Instant;

    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/deepseek-recipe/tokenizer.json.zst");
    let compressed = std::fs::read(&path).expect("deepseek fixture");
    let raw_json = zstd::decode_all(std::io::Cursor::new(compressed)).expect("zstd");
    let threads = super::super::configured_tokenizer_threads();

    // Warm stage breakdown on real DSV41 128k tokenizer.json (median of 5 runs after 1 warmup)
    {
        let (byte_encoder, byte_dec_fast) = super::super::byte_tables();
        let mut t_fj = Vec::new();
        let mut t_mr = Vec::new();
        let mut t_ct = Vec::new();
        let mut t_vc = Vec::new();
        let mut t_dv = Vec::new();
        let mut t_dc = Vec::new();
        for iter in 0..6 {
            let t0 = Instant::now();
            let parsed =
                super::super::fast_json::try_parse_fast_json(black_box(&raw_json), threads)
                    .expect("fast json")
                    .expect("some");
            let d_fj = t0.elapsed().as_secs_f64() * 1e3;

            let merges = super::super::ParsedMerges::Fast(parsed.merge_chunks);
            let t1 = Instant::now();
            let built = super::super::build_merge_rules(
                &parsed.vocab,
                &merges,
                false,
                false,
                &[None; 256],
                &byte_encoder,
                &byte_dec_fast,
                threads,
            )
            .unwrap();
            let d_mr = t1.elapsed().as_secs_f64() * 1e3;
            drop(merges);

            let t2 = Instant::now();
            let cert = built.pair_merges.certify_byte_level_tree(
                built.sym_direct.len(),
                built.total_merges,
                threads,
            );
            let d_ct = t2.elapsed().as_secs_f64() * 1e3;

            let t3 = Instant::now();
            let entries = parsed.vocab.entries.as_slice();
            let vocab_arena = parsed.vocab.arena.as_str();
            let s2s = built.slot_to_sym.as_slice();
            let sym_direct = built.sym_direct.as_slice();
            let cert_ref = cert.as_slice();
            let verify_chunk = |slot_base: usize, slice: &[(u32, u32, u32)]| {
                let mut part = super::super::VerifiedDirectPart::with_capacity(slice.len());
                let mut raw = Vec::with_capacity(64);
                let mut syms = Vec::with_capacity(64);
                for (i, &(off, len, vid)) in slice.iter().enumerate() {
                    if len == super::super::SUPERSEDED_LEN {
                        continue;
                    }
                    let tok_str = &vocab_arena[off as usize..off as usize + len as usize];
                    raw.clear();
                    if !super::super::decoded_table::decode_gpt2_token_bytes(
                        tok_str,
                        &byte_dec_fast,
                        &mut raw,
                    ) || raw.len() < 2
                        || raw.len() > super::super::DirectVocab::MAX_LEN
                    {
                        continue;
                    }
                    let sym = s2s[slot_base + i] as usize;
                    if cert_ref.get(sym).copied().unwrap_or(false) && sym_direct[sym] == vid {
                        part.push(&raw, vid);
                        continue;
                    }
                    syms.clear();
                    for &b in &raw {
                        syms.push(built.byte_sym[b as usize]);
                    }
                    super::super::merge_by_rank(&mut syms, &built.pair_merges);
                    if syms.len() == 1 && sym_direct[syms[0] as usize] == vid {
                        part.push(&raw, vid);
                    }
                }
                part
            };
            let chunk = entries.len().div_ceil(threads);
            let ccount = entries.len().div_ceil(chunk);
            let parts = super::super::worker_pool::run_parallel(ccount, threads, |idx| {
                let lo = idx * chunk;
                let hi = (lo + chunk).min(entries.len());
                verify_chunk(lo, &entries[lo..hi])
            });
            let d_vc = t3.elapsed().as_secs_f64() * 1e3;

            let t4 = Instant::now();
            let dv = super::super::DirectVocab::from_verified_parts(parts, threads);
            let d_dv = t4.elapsed().as_secs_f64() * 1e3;
            black_box(dv);

            let t5 = Instant::now();
            let max_id = parsed
                .vocab
                .entries
                .iter()
                .filter(|&&(_, len, _)| len != super::super::SUPERSEDED_LEN)
                .map(|&(_, _, id)| id)
                .max()
                .unwrap_or(0) as usize;
            let mut spans = vec![(super::super::NO_DECODED_SPAN, 0u32); max_id + 1];
            for &(off, len, id) in &parsed.vocab.entries {
                if len != super::super::SUPERSEDED_LEN {
                    spans[id as usize] = (off, len);
                }
            }
            let dec = super::super::DecodedTable::build(
                parsed.vocab.arena.as_str(),
                &spans,
                &[],
                false,
                false,
                &byte_dec_fast,
                threads,
            )
            .unwrap();
            let d_dc = t5.elapsed().as_secs_f64() * 1e3;
            black_box(dec);

            if iter > 0 {
                t_fj.push(d_fj);
                t_mr.push(d_mr);
                t_ct.push(d_ct);
                t_vc.push(d_vc);
                t_dv.push(d_dv);
                t_dc.push(d_dc);
            }
        }
        for v in [
            &mut t_fj, &mut t_mr, &mut t_ct, &mut t_vc, &mut t_dv, &mut t_dc,
        ] {
            v.sort_by(f64::total_cmp);
        }
        let m = 2;
        eprintln!(
            "WARM_STAGES (128k, threads={threads}): fast_json={:.2}ms | merges={:.2}ms | certify={:.2}ms | verify={:.2}ms | direct_vocab={:.2}ms | decoded={:.2}ms | sum={:.2}ms",
            t_fj[m],
            t_mr[m],
            t_ct[m],
            t_vc[m],
            t_dv[m],
            t_dc[m],
            t_fj[m] + t_mr[m] + t_ct[m] + t_vc[m] + t_dv[m] + t_dc[m],
        );
    }

    // End-to-end Tokenizer::from_json benchmark on real 128k DSV41
    let probe_text = "fn solve(xs: &[i32]) -> i64 { xs.iter().map(|&x| i64::from(x) * 3 + 1).sum() }\nThe quick brown fox jumps over 12345 lazy dogs. 你好世界!";
    let warm = Tokenizer::from_json(black_box(&raw_json)).expect("warm");
    let ref_ids = warm.encode(probe_text).unwrap();
    let ref_dec = warm.decode(&ref_ids).unwrap();
    let mut chk = 0xcbf2_9ce4_8422_2325u64;
    for &id in &ref_ids {
        chk ^= u64::from(id);
        chk = chk.wrapping_mul(0x0000_0100_0000_01b3);
    }
    for &b in ref_dec.as_bytes() {
        chk ^= u64::from(b);
        chk = chk.wrapping_mul(0x0000_0100_0000_01b3);
    }

    let iters = 15usize;
    let mut times_ms = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let tok = Tokenizer::from_json(black_box(&raw_json)).expect("tok");
        times_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        black_box(tok);
    }
    times_ms.sort_by(f64::total_cmp);
    let med = times_ms[iters / 2];
    let min = times_ms[0];
    eprintln!(
        "TOK_BOOT_BENCH dsv41_128k ({} B, threads={threads}): median={med:.2} ms | min={min:.2} ms | chk={chk:016x}",
        raw_json.len()
    );
}
