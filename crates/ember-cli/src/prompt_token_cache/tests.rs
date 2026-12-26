use super::*;

fn tokenizer() -> Tokenizer {
    let zst = std::fs::read(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/deepseek-recipe/tokenizer.json.zst"),
    )
    .expect("read tokenizer fixture");
    let json = zstd::stream::decode_all(&zst[..]).expect("decompress tokenizer fixture");
    Tokenizer::from_json(&json).expect("recipe tokenizer")
}

/// A render-shaped text: plain segments between added tokens.
fn render() -> (String, Vec<Range<usize>>) {
    let mut text = String::new();
    let mut ranges = Vec::new();
    let special = |text: &mut String, ranges: &mut Vec<Range<usize>>, spelling: &str| {
        let start = text.len();
        text.push_str(spelling);
        ranges.push(start..text.len());
    };
    special(&mut text, &mut ranges, "<｜begin▁of▁sentence｜>");
    text.push_str("<｜System｜>You are a coding assistant.\n\n");
    special(&mut text, &mut ranges, "<｜User｜>");
    text.push_str("Hello, please write a function that adds two numbers.\n");
    special(&mut text, &mut ranges, "<｜Assistant｜>");
    special(&mut text, &mut ranges, "<think>");
    (text, ranges)
}

#[test]
fn a_prefix_cut_reproduces_the_full_encode_at_every_edge() {
    let tokenizer = tokenizer();
    let (text, ranges) = render();
    let full = tokenizer
        .encode_prompt_with_edges(&text, &ranges)
        .expect("full encode");
    for &(edge, tokens) in &full.edges {
        let suffix = tokenizer
            .encode_prompt_from(&text, &ranges, edge)
            .expect("suffix encode");
        assert_eq!(suffix.ids, full.ids[tokens..], "suffix at byte {edge}");
        assert_eq!(suffix.edges[0], (edge, 0));
        assert_eq!(tokens + suffix.ids.len(), full.ids.len());
    }
}

#[test]
fn a_cut_inside_a_segment_is_refused() {
    let tokenizer = tokenizer();
    let (text, ranges) = render();
    let inside = text.find("Hello").expect("plain text") + 2;
    let error = tokenizer
        .encode_prompt_from(&text, &ranges, inside)
        .expect_err("a byte inside a segment is not a segment edge");
    assert!(
        format!("{error}").contains("is not an edge of the rendered structure"),
        "{error}"
    );
}

#[test]
fn a_render_hit_reuses_the_prefix_and_equals_the_full_encode() {
    let tokenizer = tokenizer();
    let (text, ranges) = render();
    let mut cache = PromptTokenCache::new();
    let boundary = ranges.last().expect("ranges").start;
    let (first, at) = cache
        .encode(&tokenizer, text.clone(), ranges.clone(), boundary)
        .expect("first encode");
    assert_eq!(
        at,
        first.len() - 1,
        "the boundary is the last special token"
    );
    assert_eq!(cache.stats().misses, 1);
    assert!(Arc::ptr_eq(&first, &cache.entries[0].ids));
    assert_eq!(first.capacity(), first.len());
    assert_eq!(cache.exact_ids_index(&first[..first.len() - 1]), None);

    // The next turn appends an answer, a user message and a new header.
    let mut next = text.clone();
    let mut next_ranges = ranges.clone();
    let start = next.len();
    next.push_str("Sure: `fn add(a: i64, b: i64) -> i64 { a + b }`.\n");
    let user = next.len();
    next.push_str("<｜User｜>");
    next_ranges.push(user..next.len());
    next.push_str("And the test?\n");
    let header = next.len();
    next.push_str("<｜Assistant｜>");
    next_ranges.push(header..next.len());
    let think = next.len();
    next.push_str("<think>");
    next_ranges.push(think..next.len());
    let boundary = think;

    let (reused, at_reused) = cache
        .encode(&tokenizer, next.clone(), next_ranges.clone(), boundary)
        .expect("reused encode");
    let (full, at_full) = tokenizer
        .encode_prompt_split(&next, &next_ranges, boundary)
        .expect("full encode");
    assert_eq!(*reused, full, "reused ids must equal a full encode");
    assert!(Arc::ptr_eq(&reused, &cache.entries[0].ids));
    assert_eq!(at_reused, at_full);
    assert_eq!(cache.stats().hits, 1);
    assert!(
        cache.stats().reused_tokens >= (first.len() - 2) as u64,
        "the previous render is reused: {:?}",
        cache.stats()
    );
    assert!(start > 0);
}

#[test]
fn exact_retry_shares_ids_and_refreshes_lru_without_returning_a_longer_render() {
    let tokenizer = tokenizer();
    let cache = Mutex::new(PromptTokenCache {
        chain_ranks: 4,
        ..PromptTokenCache::with_limits(2, MAX_BYTES)
    });
    let encode = |text: &str, ranges: &[Range<usize>], boundary, leading| {
        PromptTokenCache::encode_shared(
            &cache,
            &tokenizer,
            text.to_owned(),
            ranges.to_vec(),
            boundary,
            leading,
        )
        .unwrap()
    };
    let (text, ranges) = render();
    let boundary = ranges.last().unwrap().start;
    let first = encode(&text, &ranges, boundary, None);
    let (other, rs) = distinct_render("another session");
    encode(&other, &rs, 0, None);
    let retry = encode(&text, &ranges, boundary, Some(text.len()));
    assert!(Arc::ptr_eq(&first.0, &retry.0));
    assert_eq!((retry.1, retry.2), (first.1, Some(first.0.len())));
    let (third, rs) = distinct_render("third session");
    encode(&third, &rs, 0, None);
    assert!(cache.lock().unwrap().exact_ids_index(&first.0).is_some());

    // A complete query can also be a *proper* prefix of a resident.
    let short = ranges[1].end;
    let result = encode(&text[..short], &ranges[..2], short, None);
    let full = tokenizer
        .encode_prompt_split(&text[..short], &ranges[..2], short)
        .unwrap();
    assert_eq!((result.0.as_slice(), result.1), (full.0.as_slice(), full.1));
}

#[test]
fn shared_ids_keep_the_token_ring_byte_cap() {
    let new_entry = || {
        let mut ids = Vec::with_capacity(4096);
        ids.resize(65, 7);
        let max_id = ids.iter().copied().max().unwrap_or(0);
        Entry::new(
            ChunkedText::from_string(String::new()),
            ChunkedRanges::from_vec(vec![]),
            ids,
            vec![],
            0,
            0,
            max_id,
            0,
            0,
            ChainSeeds::default(),
        )
    };
    let mut cache = PromptTokenCache::with_limits(1, 65 * std::mem::size_of::<u32>());
    let ids = cache.store(new_entry(), None, None);
    assert!(Arc::ptr_eq(&ids, &cache.entries[0].ids));
    assert_eq!(ids.capacity(), 65);
    assert_eq!(cache.entries_bytes, 65 * std::mem::size_of::<u32>());
    // Same allocation and same last 16 IDs (tail hash), but a shorter slice.
    assert_eq!(cache.exact_ids_index(&ids[..64]), None);
    // Detached full copies still attach by value.
    let mut copy = ids.to_vec();
    assert_eq!(cache.exact_ids_index(&copy), Some(0));
    copy[0] += 1;
    assert_eq!(cache.exact_ids_index(&copy), None);

    let mut refused = PromptTokenCache::with_limits(1, cache.entries_bytes - 1);
    let uncached = refused.store(new_entry(), None, None);
    assert_eq!(uncached, ids);
    assert_eq!(Arc::strong_count(&uncached), 1);
    assert_eq!(refused.entries_bytes, 0);
    assert_eq!(refused.len(), 0);
}

/// Three renders that differ at byte 0, so the only shared edge is byte 0
/// (which `best_cut` never takes) and each insert is a genuine miss.
fn distinct_render(first: &str) -> (String, Vec<Range<usize>>) {
    let mut text = String::from(first);
    let mut ranges = Vec::new();
    let start = text.len();
    text.push_str("<｜User｜>");
    ranges.push(start..text.len());
    text.push_str("Hello, please add two numbers.");
    (text, ranges)
}

#[test]
fn the_least_recently_used_render_is_evicted() {
    let tokenizer = tokenizer();
    let (a, ranges) = distinct_render("A ");
    let (b, _) = distinct_render("B ");
    let (c, _) = distinct_render("C ");
    let mut cache = PromptTokenCache::with_limits(2, MAX_BYTES);
    cache
        .encode(&tokenizer, a.clone(), ranges.clone(), 0)
        .expect("a");
    cache
        .encode(&tokenizer, b.clone(), ranges.clone(), 0)
        .expect("b");
    assert_eq!(cache.len(), 2);
    let (hit, _) = cache
        .encode(&tokenizer, a.clone(), ranges.clone(), 0)
        .expect("a hits");
    assert_eq!(*hit, tokenizer.encode_prompt(&a, &ranges).expect("full a"));
    cache
        .encode(&tokenizer, c.clone(), ranges.clone(), 0)
        .expect("c");
    assert_eq!(cache.len(), 2, "the ring keeps its two newest renders");
    // `b` was the LRU victim; it must run a full encode again.
    let (reused_b, _) = cache
        .encode(&tokenizer, b.clone(), ranges.clone(), 0)
        .expect("b encodes again");
    let full_b = tokenizer.encode_prompt(&b, &ranges).expect("full b");
    assert_eq!(*reused_b, full_b);
    assert_eq!(
        cache.stats().hits,
        1,
        "a was the only hit: {:?}",
        cache.stats()
    );
    assert_eq!(cache.stats().misses, 4, "{:?}", cache.stats());
}

#[test]
fn a_render_with_no_shared_edge_runs_a_full_encode() {
    let tokenizer = tokenizer();
    let (text, ranges) = render();
    let mut cache = PromptTokenCache::new();
    cache
        .encode(&tokenizer, text.clone(), ranges.clone(), 0)
        .expect("first encode");
    // The same render behind one different leading byte shares no edge but
    // byte 0, which is never a cut.
    let mut other = String::from("X");
    other.push_str(&text);
    let other_ranges: Vec<Range<usize>> = ranges
        .iter()
        .map(|range| range.start + 1..range.end + 1)
        .collect();
    let boundary = other.len();
    let (got, at) = cache
        .encode(&tokenizer, other.clone(), other_ranges.clone(), boundary)
        .expect("the unrelated render encodes");
    let full = tokenizer
        .encode_prompt_split(&other, &other_ranges, boundary)
        .expect("full encode");
    assert_eq!((got.as_ref(), at), (&full.0, full.1));
    assert_eq!(cache.stats().hits, 0);
    assert_eq!(cache.stats().misses, 2);
}

#[test]
fn a_render_larger_than_the_byte_cap_is_not_cached() {
    let tokenizer = tokenizer();
    let (text, ranges) = render();
    let mut cache = PromptTokenCache::with_limits(8, 1);
    for _ in 0..2 {
        cache
            .encode(&tokenizer, text.clone(), ranges.clone(), 0)
            .expect("the prompt still encodes");
    }
    assert_eq!(cache.stats().hits, 0);
    assert_eq!(cache.stats().misses, 2);
    assert_eq!(cache.len(), 0);
}

/// The cached-turn cell's shape: turn 2 appends a user message with no
/// assistant reply in between, so the DeepSeek renderer merges the two
/// user turns into one plain segment. The previous turn's body then ends
/// at a pre-tokenizer piece boundary, not at a segment edge; cutting only
/// at segment edges re-encoded the whole 12k-token body (28 tokens reused,
/// the client's 70 ms `input_us` at 45k).
#[test]
fn a_user_only_next_turn_reuses_the_previous_body() {
    let front = crate::recipe_conformance::dsml_frontend();
    let tokenizer = crate::recipe_conformance::tokenizer();
    let body = "word ".repeat(12_000);
    let turn1 = serde_json::json!({
        "messages": [{"role": "user", "content": body}],
        "max_tokens": 16
    });
    let turn2 = serde_json::json!({
        "messages": [
            {"role": "user", "content": body},
            {"role": "user", "content": "And now the next question?"}
        ],
        "max_tokens": 237
    });
    let r1 = crate::recipe_conformance::ember_rendered(&front, &turn1).expect("turn 1 render");
    let r2 = crate::recipe_conformance::ember_rendered(&front, &turn2).expect("turn 2 render");
    let mut cache = PromptTokenCache::new();
    let (ids1, _) = cache
        .encode(
            &tokenizer,
            r1.text.clone(),
            r1.special_ranges.clone(),
            r1.replay_end.unwrap(),
        )
        .expect("turn 1 encode");
    let before = cache.stats();
    let (ids2, at2) = cache
        .encode(
            &tokenizer,
            r2.text.clone(),
            r2.special_ranges.clone(),
            r2.replay_end.unwrap(),
        )
        .expect("turn 2 encode");
    let full = tokenizer
        .encode_prompt_split(&r2.text, &r2.special_ranges, r2.replay_end.unwrap())
        .expect("full turn 2");
    assert_eq!(*ids2, full.0, "reuse must equal the full encode");
    assert_eq!(at2, full.1);
    let reused = cache.stats().reused_tokens - before.reused_tokens;
    assert!(
        reused * 100 >= ids1.len() as u64 * 99,
        "the first turn's body is reused: {reused} of {}",
        ids1.len()
    );
    assert!(
        cache.stats().encoded_tokens - before.encoded_tokens < 20,
        "only the appended message is encoded: {:?}",
        cache.stats()
    );
}

#[test]
fn a_growing_render_extends_the_stored_chain_instead_of_rehashing_it() {
    let front = crate::recipe_conformance::dsml_frontend();
    let tokenizer = crate::recipe_conformance::tokenizer();
    let body = "word ".repeat(12_000);
    let turn1 = serde_json::json!({
        "messages": [{"role": "user", "content": body}],
        "max_tokens": 16
    });
    let turn2 = serde_json::json!({
        "messages": [
            {"role": "user", "content": body},
            {"role": "user", "content": "And now the next question?"}
        ],
        "max_tokens": 237
    });
    let r1 = crate::recipe_conformance::ember_rendered(&front, &turn1).expect("turn 1 render");
    let r2 = crate::recipe_conformance::ember_rendered(&front, &turn2).expect("turn 2 render");
    let mut cache = PromptTokenCache::for_world(4);
    let (ids1, _) = cache
        .encode(
            &tokenizer,
            r1.text.clone(),
            r1.special_ranges.clone(),
            r1.replay_end.unwrap(),
        )
        .expect("turn 1 encode");
    let domain = [7u8; 32];
    let page = 128;
    let first = cache.chain_for(&ids1, page, domain);
    assert_eq!(
        first.hashed_blocks(),
        first.blocks(),
        "a cold prompt hashes every whole block"
    );
    // A parentless store asks for a shorter span than admission hashed.
    // Verify the eight-block checkpoint as well as a later one. A change
    // inside the candidate prefix must reject that seed.
    for (blocks, changed, expected_hashes) in [
        (33, None, 1),
        (33, Some(32 * page), 1),
        (33, Some(page), 33),
        (9, Some(8 * page), 1),
    ] {
        let mut store_ids = ids1[..blocks * page + 1].to_vec();
        if let Some(i) = changed {
            store_ids[i] ^= 1;
        }
        let stored = cache.chain_for(&store_ids, page, domain);
        let fresh = BlockChain::new(page, domain, &store_ids);
        assert_eq!(stored.tokens(), store_ids.len());
        assert_eq!(stored.hashes(), fresh.hashes());
        assert_eq!(stored.hashed_blocks(), expected_hashes);
    }
    let peers = [[8; 32], [9; 32], [10; 32]];
    for peer in peers {
        let cold = cache.chain_for(&ids1, page, peer);
        assert_eq!(cold.hashed_blocks(), cold.blocks());
    }
    let first_blocks = first.blocks();
    let (ids2, _) = cache
        .encode(
            &tokenizer,
            r2.text.clone(),
            r2.special_ranges.clone(),
            r2.replay_end.unwrap(),
        )
        .expect("turn 2 encode");
    let second = cache.chain_for(&ids2, page, domain);
    let fresh = BlockChain::new(page, domain, &ids2);
    assert_eq!(
        second.hashes(),
        fresh.hashes(),
        "the extended chain is byte-identical to a fresh build"
    );
    assert!(
        second.hashed_blocks() <= 1,
        "only the appended turn is hashed: {} of {} blocks",
        second.hashed_blocks(),
        second.blocks()
    );
    assert!(second.blocks() >= first_blocks);
    for peer in peers {
        let grown = cache.chain_for(&ids2, page, peer);
        assert_eq!(grown.hashes(), BlockChain::new(page, peer, &ids2).hashes());
        assert!(grown.hashed_blocks() <= 1, "each rank keeps its own seed");
    }
    assert_eq!(cache.entries[0].chains.iter().count(), 4);
}

#[test]
fn rank_chain_memo_bounds_metadata_without_changing_token_ring_capacity() {
    let ids = vec![1u32; 4096];
    let id_bytes = std::mem::size_of_val(ids.as_slice());
    for (degree, width, expected) in [(0, 128, 1), (1, 128, 1), (4, 128, 4), (4, 1, 1)] {
        let mut cache = PromptTokenCache::for_world(degree);
        cache.store(
            Entry::new(
                ChunkedText::from_string(String::new()),
                ChunkedRanges::from_vec(Vec::new()),
                ids.clone(),
                Vec::new(),
                0,
                0,
                ids.iter().copied().max().unwrap_or(0),
                0,
                0,
                ChainSeeds::default(),
            ),
            None,
            None,
        );
        for tag in 0..8 {
            let chain = cache.chain_for(&ids, width, [tag; 32]);
            assert_eq!(
                chain.hashes(),
                BlockChain::new(width, [tag; 32], &ids).hashes()
            );
        }
        let memo = &cache.entries[0].chains;
        assert_eq!(memo.iter().count(), expected);
        for tag in (8 - expected as u8)..8 {
            assert!(memo.matching(width, [tag; 32]).is_some());
        }
        let extra_bytes: usize = memo.peers.iter().map(|s| s.chain.metadata_bytes()).sum();
        assert!(extra_bytes <= id_bytes);
        assert_eq!(cache.entries_bytes, id_bytes);
    }
}

#[test]
fn equal_length_siblings_inherit_only_verified_chain_blocks() {
    let tokenizer = tokenizer();
    let mut cache = PromptTokenCache::for_world(4);
    const PAGE: usize = 16;
    const SHARED: usize = 32 * PAGE + 1;
    let domain = [7; 32];

    // Each marked range is exactly one token. The first divergence is
    // inside a block, the second is past another checkpoint, and every
    // prompt ends with a partial block. Byte and token offsets differ.
    let encode = |cache: &mut PromptTokenCache, body: &str, tail: &str| {
        let mut text = String::new();
        let mut ranges = Vec::new();
        for marker in std::iter::repeat_n("<think>", SHARED)
            .chain(std::iter::repeat_n(body, SHARED + 8))
            .chain(std::iter::repeat_n(tail, 14))
        {
            let start = text.len();
            text.push_str(marker);
            ranges.push(start..text.len());
        }
        let full = tokenizer.encode_prompt(&text, &ranges).expect("cold ids");
        let boundary = ranges.last().unwrap().start;
        let leading = ranges[SHARED].start;
        let (ids, at, lead) = cache
            .encode_with_leading(&tokenizer, text, ranges, boundary, Some(leading))
            .expect("encode with boundaries");
        assert_eq!(*ids, full);
        assert_eq!(at, ids.len() - 1);
        assert_eq!(lead, Some(SHARED));
        ids
    };
    let a = encode(&mut cache, "<｜User｜>", "<｜User｜>");
    assert_eq!(
        cache.chain_for(&a, PAGE, domain).hashed_blocks(),
        a.len() / PAGE
    );
    // Exercise the exact-Arc fast path even with test-only hash accounting.
    let original = cache.chain_for(&a, PAGE, domain);
    assert_eq!(original.hashed_blocks(), 0);
    assert!(original.covered_tokens() > SHARED);
    let domains = [domain, [1; 32], [2; 32], [3; 32]];
    for &other in &domains[1..] {
        assert_eq!(
            cache.chain_for(&a, PAGE, other).hashed_blocks(),
            a.len() / PAGE
        );
    }
    let b = encode(&mut cache, "<｜Assistant｜>", "<｜User｜>");
    // Prepare C from B before either is admitted: B's longer token match
    // must not promote hashes from the unverified part of A's allocation.
    let c = encode(&mut cache, "<｜Assistant｜>", "<think>");
    assert_eq!(cache.len(), 3, "cross-session hits retain their source");
    assert_eq!(cache.entries[2].ids, a);
    let seed = cache.entries[0]
        .chains
        .matching(PAGE, domain)
        .expect("C inherited B's seed");
    assert!(Arc::ptr_eq(&seed.chain, &original));
    let saved = seed.covered;
    assert!(saved > 0 && saved <= SHARED);
    assert!(cache.exact_chain(&c, PAGE, domain).is_none());
    assert!(cache.exact_chain(&a, PAGE * 2, domain).is_none());
    assert!(cache.exact_chain(&a, PAGE, [8; 32]).is_none());
    let mut edited = a.to_vec();
    edited[0] ^= 1; // Same length and tail fingerprint do not prove equal IDs.
    assert!(cache.exact_chain(&edited, PAGE, domain).is_none());
    for ids in [&c, &b] {
        assert_eq!(ids.len(), a.len());
        for domain in domains {
            let built = cache.chain_for(ids, PAGE, domain);
            let fresh = BlockChain::new(PAGE, domain, ids);
            assert_eq!(built.hashes(), fresh.hashes());
            assert_eq!(built.tokens(), ids.len());
            assert!(built.covered_tokens() < built.tokens());
            assert_eq!(built.hashed_blocks(), fresh.blocks() - saved / PAGE);
            assert!(Arc::ptr_eq(
                &built,
                &cache.exact_chain(ids, PAGE, domain).unwrap()
            ));
        }
    }
    for (page, other_domain) in [(PAGE, [8; 32]), (PAGE * 2, domain)] {
        let cold = cache.chain_for(&b, page, other_domain);
        assert_eq!(cold.hashed_blocks(), cold.blocks());
        assert_eq!(
            cold.hashes(),
            BlockChain::new(page, other_domain, &b).hashes()
        );
    }
}

#[test]
fn a_chain_attaches_to_its_render_not_the_front_of_the_cache() {
    let front = crate::recipe_conformance::dsml_frontend();
    let tokenizer = crate::recipe_conformance::tokenizer();
    let a = serde_json::json!({
        "messages": [{"role": "user", "content": "A ".repeat(4_000)}],
        "max_tokens": 16
    });
    let b = serde_json::json!({
        "messages": [{"role": "user", "content": "B ".repeat(4_000)}],
        "max_tokens": 16
    });
    let ra = crate::recipe_conformance::ember_rendered(&front, &a).expect("a renders");
    let rb = crate::recipe_conformance::ember_rendered(&front, &b).expect("b renders");
    let mut cache = PromptTokenCache::new();
    let (ids_a, _) = cache
        .encode(
            &tokenizer,
            ra.text,
            ra.special_ranges,
            ra.replay_end.unwrap(),
        )
        .expect("a encodes");
    let (ids_b, _) = cache
        .encode(
            &tokenizer,
            rb.text,
            rb.special_ranges,
            rb.replay_end.unwrap(),
        )
        .expect("b encodes");
    assert_eq!(
        cache.entries.first().map(|entry| entry.ids.as_slice()),
        Some(ids_b.as_slice()),
        "b is the front render"
    );
    let domain = [3u8; 32];
    let first = cache.chain_for(&ids_a, 128, domain);
    assert_eq!(first.hashed_blocks(), first.blocks());
    assert!(
        cache
            .entries
            .iter()
            .any(|entry| entry.ids == ids_a && entry.chains.matching(128, domain).is_some()),
        "a's chain is attached to a's render, not to the front"
    );
    let second = cache.chain_for(&ids_a, 128, domain);
    assert_eq!(
        second.hashed_blocks(),
        0,
        "the second call reuses a's whole covered prefix"
    );
    assert_eq!(second.hashes(), first.hashes());
}

#[test]
fn the_cut_offsets_are_the_full_encodes_edges() {
    let tokenizer = tokenizer();
    let (text, ranges) = render();
    let full = tokenizer
        .encode_prompt_with_edges(&text, &ranges)
        .expect("full encode");
    let cuts = tokenizer
        .prompt_cut_offsets(&text, &ranges, text.len())
        .expect("cut offsets");
    let edges: Vec<usize> = full.edges.iter().map(|(byte, _)| *byte).collect();
    assert_eq!(cuts, edges, "every legal cut has a token index");
    assert!(
        cuts.len() > ranges.len() * 2 + 2,
        "a plain segment contributes its piece boundaries: {} cuts",
        cuts.len()
    );
}

#[test]
fn a_changed_system_prompt_does_not_reuse_the_conversation() {
    let tokenizer = tokenizer();
    let (text, ranges) = render();
    let mut cache = PromptTokenCache::new();
    cache
        .encode(&tokenizer, text, ranges, 0)
        .expect("first encode");
    let (other, other_ranges) = render();
    let mut changed = other.replacen("coding", "mathss", 1);
    assert_eq!(changed.len(), other.len());
    changed.push('A');
    let boundary = changed.len();
    let (ids, at) = cache
        .encode(&tokenizer, changed.clone(), other_ranges.clone(), boundary)
        .expect("changed encode");
    let full = tokenizer
        .encode_prompt_split(&changed, &other_ranges, boundary)
        .expect("full encode");
    assert_eq!((ids.as_ref(), at), (&full.0, full.1));
    // The render diverges at "coding"/"mathss", so only the shared
    // preamble can be reused. A piece boundary may let that be the whole
    // words before the change, never the conversation after it.
    assert_eq!(cache.stats().hits, 1);
    assert!(
        cache.stats().reused_tokens * 2 < full.0.len() as u64,
        "a changed system prompt must not reuse the conversation: {:?}",
        cache.stats()
    );
    assert_eq!(cache.stats().misses, 1);
}

/// A render shaped like the fleet's: BOS and the system marker, the system
/// turn, one user turn, then the generation header.
fn fleet_render(system: &str) -> (String, Vec<Range<usize>>) {
    let mut text = String::new();
    let mut ranges = Vec::new();
    let special = |text: &mut String, ranges: &mut Vec<Range<usize>>, spelling: &str| {
        let start = text.len();
        text.push_str(spelling);
        ranges.push(start..text.len());
    };
    special(&mut text, &mut ranges, "<｜begin▁of▁sentence｜>");
    special(&mut text, &mut ranges, "<｜System｜>");
    text.push_str(system);
    special(&mut text, &mut ranges, "<｜User｜>");
    text.push_str("Run the tests and report the result.\n");
    special(&mut text, &mut ranges, "<｜Assistant｜>");
    let think = text.len();
    text.push_str("<think>");
    ranges.push(think..text.len());
    (text, ranges)
}

/// Two sessions interleaved, as the fleet replay sends them. Every render
/// shares `BOS`, the system marker and any common preamble, so the first
/// in-turn render of a session matches the *other* session's render in
/// that preamble. That cross hit must not evict the other session's
/// render; if it does, the next prompt matches the one remaining entry in
/// the preamble again and the cache never holds a conversation's prefix
/// (`david/ember#455` follow-up).
#[test]
fn a_cross_conversation_hit_keeps_the_render_it_matched() {
    let tokenizer = tokenizer();
    let (a, a_ranges) = fleet_render("You are a coding assistant.\n\n");
    let (b, b_ranges) = fleet_render("You are a math assistant.\n\nSecond session.\n");
    let mut cache = PromptTokenCache::new();

    let boundary = a_ranges.last().expect("ranges").start;
    let (a_ids, _) = cache
        .encode(&tokenizer, a.clone(), a_ranges.clone(), boundary)
        .expect("a's first turn");
    assert_eq!(cache.stats().misses, 1);

    let b_boundary = b_ranges.last().expect("ranges").start;
    let (b_ids, _) = cache
        .encode(&tokenizer, b.clone(), b_ranges.clone(), b_boundary)
        .expect("b's first turn");
    assert_eq!(cache.stats().hits, 1);
    let shared = cache.stats().reused_tokens;
    assert!(
        shared > 0 && shared * 2 < b_ids.len() as u64,
        "the cross-session match is the shared preamble only: {:?}",
        cache.stats()
    );
    assert_eq!(cache.len(), 2, "the matched render is still resident");

    // A's next turn appends its answer, a user message and a new header.
    let mut next = a.clone();
    let mut next_ranges = a_ranges.clone();
    next.push_str("The tests pass.\n");
    let user = next.len();
    next.push_str("<｜User｜>");
    next_ranges.push(user..next.len());
    next.push_str("And the lints?\n");
    let header = next.len();
    next.push_str("<｜Assistant｜>");
    next_ranges.push(header..next.len());
    let think = next.len();
    next.push_str("<think>");
    next_ranges.push(think..next.len());

    let boundary = think;
    let (next_ids, at) = cache
        .encode(&tokenizer, next.clone(), next_ranges.clone(), boundary)
        .expect("a's next turn");
    let full = tokenizer
        .encode_prompt_split(&next, &next_ranges, boundary)
        .expect("full encode");
    assert_eq!(
        (next_ids.as_ref(), at),
        (&full.0, full.1),
        "reuse must equal a full encode"
    );
    assert_eq!(
        cache.stats().hits,
        2,
        "a's next turn hits its own render: {:?}",
        cache.stats()
    );
    assert_eq!(
        cache.stats().reused_tokens,
        shared + a_ids.len() as u64,
        "a's whole previous prompt is reused: {:?}",
        cache.stats()
    );
    // a's cold prompt, b's suffix past the shared preamble, and a's next
    // suffix. Nothing else was encoded.
    let encoded =
        a_ids.len() + (b_ids.len() as u64 - shared) as usize + (full.0.len() - a_ids.len());
    assert_eq!(
        cache.stats().encoded_tokens,
        encoded as u64,
        "only each turn's new suffix is encoded: {:?}",
        cache.stats()
    );
}

fn dsml_opts() -> ember_core::RenderOptions {
    let mut opts = ember_core::RenderOptions::default();
    opts.style.format = ember_core::chat::ChatFormat::DeepSeek;
    opts.enable_thinking = Some(true);
    opts.reasoning_effort = Some("high".into());
    opts
}

fn dsml_key() -> RenderKey<'static> {
    RenderKey {
        thinking: true,
        drop_thinking: true,
        effort: Some("high".into()),
        tool_choice_required: false,
        response_format: None,
        tools: RenderTools::Borrowed(&[]),
    }
}

fn turn_one() -> Vec<Message> {
    vec![
        Message::system("You are a coding assistant."),
        Message::user("Add 2 and 3."),
    ]
}

fn turn_two(previous: &[Message]) -> Vec<Message> {
    let mut next = previous.to_vec();
    next.push(Message::assistant("5"));
    next.push(Message::user("Now double it."));
    next
}

/// The render cache's prefix plus the encoder's continuation must equal a
/// full render of the next turn, and the reuse counters must name it.
#[test]
fn a_growing_render_continues_a_stored_prefix() {
    let front = crate::recipe_conformance::dsml_frontend();
    let opts = dsml_opts();
    let key = dsml_key();
    let previous = turn_one();
    let rendered = front
        .render_prompt(&previous, None, &opts)
        .expect("the previous turn renders");
    let mut cache = PromptTokenCache::new();
    cache.store_render(
        previous.clone(),
        RenderStore::Full(key.clone()),
        previous.len(),
        &rendered,
    );
    let next = turn_two(&previous);
    let hit = cache
        .render_prefix(&next, &key)
        .expect("the next turn extends the previous render");
    assert_eq!(hit.covered, previous.len());
    assert_eq!(hit.start, previous.len());
    assert_eq!(hit.last_role, "user");
    assert!(
        hit.prefix.text().ends_with("Add 2 and 3."),
        "the prefix stops before the assistant header: {:?}",
        hit.prefix.text()
    );
    assert!(hit
        .prefix
        .special_ranges()
        .iter()
        .all(|range| range.end <= hit.prefix.text().len()));
    let full = front
        .render_prompt(&next, None, &opts)
        .expect("the full next turn renders");
    let continued = front
        .render_prompt_continuing_parts(
            &next[hit.covered..],
            hit.start,
            &opts,
            &hit.prefix.text(),
            &hit.prefix.special_ranges(),
            hit.prefix.leading_system_end,
            Some(hit.last_role.as_str()),
            false,
        )
        .expect("the continuation renders");
    assert_eq!(continued, full, "the continuation is the full render");
    cache.note_render_use(hit.prefix.text().len());
    let stats = cache.stats();
    assert_eq!(stats.render_hits, 1);
    assert_eq!(stats.render_reused_bytes, hit.prefix.text().len() as u64);
}

/// A different option set, a list that is not a strict extension, and a
/// list that does not start with the cached messages are all misses; the
/// caller then renders in full.
#[test]
fn a_render_prefix_needs_the_same_key_and_a_strict_extension() {
    let front = crate::recipe_conformance::dsml_frontend();
    let opts = dsml_opts();
    let key = dsml_key();
    let previous = turn_one();
    let rendered = front
        .render_prompt(&previous, None, &opts)
        .expect("the previous turn renders");
    let mut cache = PromptTokenCache::new();
    cache.store_render(
        previous.clone(),
        RenderStore::Full(key.clone()),
        previous.len(),
        &rendered,
    );
    let next = turn_two(&previous);
    let mut other = key.clone();
    other.thinking = false;
    assert!(cache.render_prefix(&next, &other).is_none());
    assert!(
        cache.render_prefix(&previous, &key).is_none(),
        "an equal list is not a continuation"
    );
    assert!(
        cache.render_prefix(&previous[..1], &key).is_none(),
        "a shorter list cannot extend the cache"
    );
    let mut edited = next.clone();
    edited[0] = Message::system("A different system turn.");
    assert!(cache.render_prefix(&edited, &key).is_none());
    assert_eq!(cache.stats().render_hits, 0);
}

#[test]
fn a_covered_call_requires_identical_argument_order_and_a_fresh_call_group() {
    let front = crate::recipe_conformance::dsml_frontend();
    let opts = dsml_opts();
    let key = dsml_key();
    let mut call = Message::assistant("");
    call.tool_calls.push(ember_core::chat::ToolCallMessage {
        id: Some("call".into()),
        name: "sum".into(),
        arguments: serde_json::json!({"terms": [{"a": 1, "b": 2}]}),
    });
    let mut previous = turn_one();
    previous.push(call.clone());
    let rendered = front.render_prompt(&previous, None, &opts).unwrap();
    let mut cache = PromptTokenCache::new();
    cache.store_render(
        previous.clone(),
        RenderStore::Full(key.clone()),
        previous.len(),
        &rendered,
    );
    let mut next = previous;
    next.push(Message::user("More"));
    assert!(cache.render_prefix(&next, &key).is_none());
    *next.last_mut().unwrap() = call;
    assert!(cache.render_prefix(&next, &key).is_some());

    // Ordered identity is recursive, even for an object inside an array.
    next[2].tool_calls[0].arguments = serde_json::json!({"terms": [{"b": 2, "a": 1}]});
    assert!(cache.render_prefix(&next, &key).is_none());
    let changed = front.render_prompt(&next[..3], None, &opts).unwrap();
    assert_ne!(rendered.text, changed.text);
}

#[test]
fn a_render_key_compares_nested_schema_fields_in_output_order() {
    let mut a = dsml_key();
    a.tools
        .to_mut()
        .push(serde_json::json!({"fields": [{"a": 1, "b": 2}]}));
    let mut b = a.clone();
    b.tools.to_mut()[0] = serde_json::json!({"fields": [{"b": 2, "a": 1}]});
    // The representation itself is not part of the key: lookup borrows
    // the request tree while the ring stores the same declarations owned.
    let borrowed = RenderKey {
        tools: RenderTools::Borrowed(a.tools.as_ref()),
        ..dsml_key()
    };
    assert_eq!(a, borrowed);
    assert_eq!(hash_render_key(&a), hash_render_key(&borrowed));
    assert_ne!(b, borrowed);
    assert_ne!(a, b);

    b.tools.clone_from(&a.tools);
    a.response_format = Some(serde_json::json!({"a": 1, "b": 2}));
    b.response_format = Some(serde_json::json!({"b": 2, "a": 1}));
    assert_ne!(a, b);

    a.response_format = Some(serde_json::json!({"value": -0.0}));
    b.response_format = Some(serde_json::json!({"value": 0.0}));
    assert_ne!(a, b);
}

#[test]
fn a_newer_history_match_with_a_different_schema_does_not_hide_the_right_key() {
    let previous = turn_one();
    let next = turn_two(&previous);
    let front = crate::recipe_conformance::dsml_frontend();
    let mut wanted = dsml_key();
    wanted
        .tools
        .to_mut()
        .push(serde_json::json!({"type": "function", "function": {
            "name": "lookup", "parameters": {"type": "object", "properties": {"a": {}, "b": {}}}
        }}));
    let mut other = wanted.clone();
    other.tools.to_mut()[0]["function"]["parameters"]["properties"] =
        serde_json::json!({"b": {}, "a": {}});
    let mut cache = PromptTokenCache::new();
    for key in [&wanted, &other] {
        let rendered = front
            .render_prompt(&previous, Some(&key.tools), &dsml_opts())
            .unwrap();
        cache.store_render(
            previous.clone(),
            RenderStore::Full(key.clone()),
            previous.len(),
            &rendered,
        );
    }
    let hit = cache.render_prefix(&next, &wanted).unwrap();
    assert!(Arc::ptr_eq(&hit.prefix, &cache.render[1].prefix));
    assert_eq!(hit.key_hash, hash_render_key(&wanted));
    // A fingerprint collision may cost a comparison but cannot authorize
    // the newest entry, even if its history and byte counts match.
    cache.render[0].key_hash = hit.key_hash;
    let hit = cache.render_prefix(&next, &wanted).unwrap();
    assert!(Arc::ptr_eq(&hit.prefix, &cache.render[1].prefix));

    // Full-render interning also needs exact equality: the first
    // candidate can collide while a later candidate owns the right key.
    cache.interned_keys[0].hash = hash_render_key(&other);
    let rendered = front
        .render_prompt(&next, Some(&other.tools), &dsml_opts())
        .unwrap();
    let start = next.len();
    cache.store_render(next, RenderStore::Full(other), start, &rendered);
    assert_eq!(cache.interned_keys.len(), 2);
    assert!(Arc::ptr_eq(&cache.render[0].key, &cache.render[1].key));
    assert_eq!(cache.render[0].key_hash, cache.interned_keys[1].hash);
}

#[test]
fn storing_a_continuation_supersedes_its_parent_not_an_interleaved_peer() {
    let front = crate::recipe_conformance::dsml_frontend();
    let opts = dsml_opts();
    let key = dsml_key();
    let mut cache = PromptTokenCache::new();
    let store = |cache: &mut PromptTokenCache, messages: &[Message], parent: Option<&RenderHit>| {
        let rendered = front.render_prompt(messages, None, &opts).unwrap();
        cache.store_render(
            messages.to_vec(),
            parent.map_or_else(|| RenderStore::Full(key.clone()), RenderStore::Continued),
            messages.len(),
            &rendered,
        );
    };
    let first = turn_one();
    store(&mut cache, &first, None);
    let next = turn_two(&first);
    let parent = cache.render_prefix(&next, &key).unwrap();
    let peer = vec![Message::user("a different session")];
    store(&mut cache, &peer, None);
    store(&mut cache, &next, Some(&parent));
    assert_eq!(cache.render.len(), 2);
    assert!(cache.render_prefix(&turn_two(&peer), &key).is_some());
    assert!(cache.render_prefix(&turn_two(&next), &key).is_some());
}

/// Only a render that published the assistant header can seed a prefix;
/// without its replay boundary there is no safe cut.
#[test]
fn a_render_without_a_generation_header_is_not_stored() {
    let previous = turn_one();
    let mut cache = PromptTokenCache::new();
    cache.store_render(
        previous.clone(),
        RenderStore::Full(dsml_key()),
        previous.len(),
        &RenderedPrompt {
            text: "<｜begin▁of▁sentence｜><｜User｜>Add 2 and 3.".into(),
            special_ranges: Vec::new(),
            replay_end: None,
            leading_system_end: None,
            shared_context_end: None,
            continues_marker: false,
        },
    );
    let next = turn_two(&previous);
    assert!(cache.render_prefix(&next, &dsml_key()).is_none());
}

/// A start that does not cover the stored messages is a caller bug and
/// must not seed a prefix either.
#[test]
fn a_render_prefix_must_cover_every_stored_message() {
    let front = crate::recipe_conformance::dsml_frontend();
    let opts = dsml_opts();
    let previous = turn_one();
    let rendered = front
        .render_prompt(&previous, None, &opts)
        .expect("the previous turn renders");
    let mut cache = PromptTokenCache::new();
    cache.store_render(
        previous.clone(),
        RenderStore::Full(dsml_key()),
        previous.len() - 1,
        &rendered,
    );
    let next = turn_two(&previous);
    assert!(cache.render_prefix(&next, &dsml_key()).is_none());
}

/// A fast session that advances many turns supersedes its own previous
/// render in place rather than filling the ring with stale self-copies and
/// evicting a peer paused on a slow tool call. Its cached block chain also
/// carries forward so `chain_for` extends incrementally instead of rehashing.
#[test]
fn a_fast_session_supersedes_its_previous_turn_without_evicting_a_paused_peer() {
    let front = crate::recipe_conformance::dsml_frontend();
    let tokenizer = crate::recipe_conformance::tokenizer();
    let domain = [9u8; 32];
    let page = 128;

    let mut slow_msgs = vec![
        Message::system("Shared harness instructions.\n".repeat(40)),
        Message::user("Slow session waiting on a 50s tool call. ".repeat(30)),
    ];
    let mut fast_msgs = vec![
        Message::system("Shared harness instructions.\n".repeat(40)),
        Message::user("Fast session running quick edits. ".repeat(30)),
    ];

    let mut cache = PromptTokenCache::with_limits(2, MAX_BYTES);

    let r_slow0 = front
        .render_prompt(&slow_msgs, None, &dsml_opts())
        .expect("slow turn 0");
    let (slow_ids0, _) = cache
        .encode(
            &tokenizer,
            r_slow0.text,
            r_slow0.special_ranges,
            r_slow0.replay_end.expect("slow replay_end"),
        )
        .expect("slow turn 0 encode");
    let _ = cache.chain_for(&slow_ids0, page, domain);

    let r_fast0 = front
        .render_prompt(&fast_msgs, None, &dsml_opts())
        .expect("fast turn 0");
    let (fast_ids0, _) = cache
        .encode(
            &tokenizer,
            r_fast0.text,
            r_fast0.special_ranges,
            r_fast0.replay_end.expect("fast replay_end"),
        )
        .expect("fast turn 0 encode");
    let _ = cache.chain_for(&fast_ids0, page, domain);
    assert_eq!(cache.len(), 2, "both sessions fit in the 2-slot ring");

    // Advance `fast` for 8 turns while `slow` stays parked.
    for turn in 1..=8 {
        fast_msgs.push(Message::assistant(format!("Applied edit #{turn}.")));
        fast_msgs.push(Message::user(format!("Check result #{turn}.")));
        let r_fast = front
            .render_prompt(&fast_msgs, None, &dsml_opts())
            .expect("fast next turn");
        let boundary = r_fast.replay_end.expect("fast replay_end");
        let (ids, at) = cache
            .encode(
                &tokenizer,
                r_fast.text.clone(),
                r_fast.special_ranges.clone(),
                boundary,
            )
            .expect("fast next encode");
        let full = tokenizer
            .encode_prompt_split(&r_fast.text, &r_fast.special_ranges, boundary)
            .expect("full fast");
        assert_eq!((ids.as_ref(), at), (&full.0, full.1));
        assert_eq!(
            cache.len(),
            2,
            "superseding fast's own turn keeps slow resident at turn {turn}"
        );
        let chain = cache.chain_for(&ids, page, domain);
        let fresh = BlockChain::new(page, domain, &ids);
        assert_eq!(chain.hashes(), fresh.hashes());
        assert!(
            chain.hashed_blocks() <= 1,
            "superseded fast turn carried its chain forward: hashed {} of {}",
            chain.hashed_blocks(),
            chain.blocks()
        );
    }

    // Now `slow` wakes up and sends its next turn: it must still hit its
    // full previous prompt rather than only the shared system preamble.
    slow_msgs.push(Message::assistant("Wait completed."));
    slow_msgs.push(Message::user("Continue with the verification."));
    let r_slow1 = front
        .render_prompt(&slow_msgs, None, &dsml_opts())
        .expect("slow turn 1");
    let boundary = r_slow1.replay_end.expect("slow1 replay_end");
    let before = cache.stats();
    let (slow_ids1, at1) = cache
        .encode(
            &tokenizer,
            r_slow1.text.clone(),
            r_slow1.special_ranges.clone(),
            boundary,
        )
        .expect("slow turn 1 encode");
    let full_slow1 = tokenizer
        .encode_prompt_split(&r_slow1.text, &r_slow1.special_ranges, boundary)
        .expect("full slow1");
    assert_eq!((slow_ids1.as_ref(), at1), (&full_slow1.0, full_slow1.1));
    let reused = cache.stats().reused_tokens - before.reused_tokens;
    assert!(
        reused >= (slow_ids0.len() - 2) as u64,
        "slow session was not evicted by fast's turns: reused {reused} of {}",
        slow_ids0.len()
    );
}

#[test]
fn shortening_a_system_turn_preserves_the_full_encodes_boundaries() {
    let front = crate::recipe_conformance::dsml_frontend();
    let tokenizer = crate::recipe_conformance::tokenizer();
    let render = |system: &str| {
        front
            .render_prompt(
                &[Message::system(system), Message::user("Run")],
                None,
                &dsml_opts(),
            )
            .unwrap()
    };
    let old = render("Shared café\n\nNotes for later.");
    for system in ["Shared", "Shared café", "Shared café\n\nNotes"] {
        let mut cache = PromptTokenCache::new();
        cache
            .encode(
                &tokenizer,
                old.text.clone(),
                old.special_ranges.clone(),
                old.replay_end.unwrap(),
            )
            .unwrap();
        let new = render(system);
        let replay = new.replay_end.unwrap();
        let leading = new.leading_system_end.unwrap();
        let full = tokenizer
            .encode_prompt_with_edges(&new.text, &new.special_ranges)
            .unwrap();
        let (ids, at, head) = cache
            .encode_with_leading(
                &tokenizer,
                new.text,
                new.special_ranges,
                replay,
                Some(leading),
            )
            .unwrap();
        // The user marker now starts inside the old plain system segment.
        assert_eq!(cache.stats().hits, 1);
        assert_eq!(*ids, full.ids);
        assert_eq!(at, edge_index(&full.edges, replay).unwrap());
        assert_eq!(
            head,
            Some(edge_index(&full.edges, leading).unwrap()),
            "{system}"
        );
    }
}

#[test]
fn sparse_suffix_edges_preserve_interior_queries_and_later_forks() {
    let tokenizer = tokenizer();
    let (text, ranges) = render();
    let cut = ranges[0].end;
    let replay = ranges.last().unwrap().start;
    let (_, tail) = tail_edge_window(
        &ChunkedText::from_string(text.clone()),
        &ChunkedRanges::from_vec(ranges.clone()),
        replay,
    );
    let full = tokenizer.encode_prompt_with_edges(&text, &ranges).unwrap();
    let sparse = tokenizer
        .encode_prompt_from_with_tail_edges(&text, &ranges, cut, tail)
        .unwrap();
    let base = edge_index(&full.edges, cut).unwrap();
    assert_eq!(sparse.ids, full.ids[base..]);
    let expected: Vec<_> = full
        .edges
        .iter()
        .copied()
        .filter(|&(b, _)| {
            b >= cut && (b >= tail || ranges.iter().any(|r| b == r.start || b == r.end))
        })
        .map(|(b, t)| (b, t - base))
        .collect();
    assert_eq!(sparse.edges, expected);

    let (inside, tokens) = full
        .edges
        .iter()
        .copied()
        .find(|&(b, _)| cut < b && b < ranges[1].start)
        .unwrap();
    assert!(edge_index(&sparse.edges, inside).is_none());
    let not_edge = (cut + 1..ranges[1].start)
        .find(|&b| text.is_char_boundary(b) && edge_index(&full.edges, b).is_none())
        .unwrap();
    for (boundary, leading) in [
        (replay, None),
        (replay, Some(inside)),
        (replay, Some(not_edge)),
        (inside, None),
        (not_edge, None),
    ] {
        let mut cache = PromptTokenCache::new();
        cache
            .encode(
                &tokenizer,
                text[..cut].to_owned(),
                ranges[..1].to_vec(),
                cut,
            )
            .unwrap();
        let result =
            cache.encode_with_leading(&tokenizer, text.clone(), ranges.clone(), boundary, leading);
        let Some(at) = edge_index(&full.edges, boundary) else {
            assert!(result.unwrap_err().to_string().contains("is not an edge"));
            continue;
        };
        let (ids, got, head) = result.unwrap();
        assert_eq!(ids.as_slice(), full.ids);
        assert_eq!(
            (got, head),
            (at, leading.and_then(|b| edge_index(&full.edges, b)))
        );
        assert_eq!(cache.stats().reused_tokens, base as u64);

        // Fork at an interior piece of the now-cached suffix, even when
        // its edge was not retained. The full common prefix is reusable.
        let mut fork = text[..inside].to_owned();
        fork.push_str("<｜User｜>");
        let end = fork.len();
        let fork_ranges = vec![ranges[0].clone(), inside..end];
        let oracle = tokenizer
            .encode_prompt_split(&fork, &fork_ranges, end)
            .unwrap();
        let (ids, got) = cache.encode(&tokenizer, fork, fork_ranges, end).unwrap();
        assert_eq!((ids.as_slice(), got), (oracle.0.as_slice(), oracle.1));
        assert_eq!(cache.stats().reused_tokens, (base + tokens) as u64);
    }
}

/// Cached entries keep structural edges across the whole prompt and piece
/// edges only for the final plain segment before the assistant header,
/// avoiding 16 B/piece bloat on earlier turns.
#[test]
fn cached_entries_drop_piece_edges_from_earlier_turns() {
    let front = crate::recipe_conformance::dsml_frontend();
    let tokenizer = crate::recipe_conformance::tokenizer();
    let mut msgs = vec![
        Message::system("You are a coding assistant."),
        Message::user("alpha beta gamma delta ".repeat(500)),
        Message::assistant("Done with turn one."),
        Message::user("Now run the check."),
    ];
    let r = front
        .render_prompt(&msgs, None, &dsml_opts())
        .expect("render");
    let boundary = r.replay_end.expect("replay_end");
    let full = tokenizer
        .encode_prompt_with_edges(&r.text, &r.special_ranges)
        .expect("full with all piece edges");

    let mut cache = PromptTokenCache::new();
    let (ids, at) = cache
        .encode(
            &tokenizer,
            r.text.clone(),
            r.special_ranges.clone(),
            boundary,
        )
        .expect("cache encode");
    assert_eq!(*ids, full.ids);
    assert_eq!(
        at,
        edge_index(&full.edges, boundary).expect("boundary edge")
    );
    let stored_edges = cache.entries[0].edges.len();
    assert!(
        stored_edges * 10 < full.edges.len(),
        "earlier turn piece edges are omitted: stored {stored_edges} vs full {}",
        full.edges.len()
    );

    // Appending a second user message still cuts at a piece boundary inside
    // the final plain segment and matches the full encode bit-for-bit.
    msgs.push(Message::user("And print the summary."));
    let r2 = front
        .render_prompt(&msgs, None, &dsml_opts())
        .expect("render 2");
    let boundary2 = r2.replay_end.expect("replay_end 2");
    let (ids2, at2) = cache
        .encode(
            &tokenizer,
            r2.text.clone(),
            r2.special_ranges.clone(),
            boundary2,
        )
        .expect("cache encode 2");
    let full2 = tokenizer
        .encode_prompt_with_edges(&r2.text, &r2.special_ranges)
        .expect("full 2");
    assert_eq!(*ids2, full2.ids);
    assert_eq!(Some(at2), edge_index(&full2.edges, boundary2));
    let (end, start) = tail_edge_window(
        &ChunkedText::from_string(r2.text.clone()),
        &ChunkedRanges::from_vec(r2.special_ranges.clone()),
        boundary2,
    );
    let retained: Vec<_> = full2
        .edges
        .into_iter()
        .filter(|&(byte, _)| {
            (start..=end).contains(&byte)
                || byte == 0
                || byte == r2.text.len()
                || r2
                    .special_ranges
                    .iter()
                    .any(|r| byte == r.start || byte == r.end)
        })
        .collect();
    assert_eq!(*cache.entries[0].edges, retained);
}

#[test]
fn deferred_best_cut_and_reverse_chain_handle_prefix_divergences() {
    let front = crate::recipe_conformance::dsml_frontend();
    let tokenizer = crate::recipe_conformance::tokenizer();
    let shared = "Shared tool specification paragraph.\n".repeat(40);
    let mut cache = PromptTokenCache::new();
    let domain = [0x5au8; 32];

    // Seed 6 sessions sharing `shared` plus an adversarial entry whose tail
    // after `cur_cut` matches session 0 even though its early system text
    // diverges — verifying deferred prefix verification rejects it.
    let mut s0_msgs = Vec::new();
    for s in 0..6usize {
        let msgs = vec![
            Message::system(&shared),
            Message::user(format!("Session {s} question alpha.")),
        ];
        let r = front
            .render_prompt(&msgs, None, &dsml_opts())
            .expect("render");
        let boundary = r.replay_end.expect("replay_end");
        let (ids, at) = cache
            .encode(&tokenizer, r.text, r.special_ranges, boundary)
            .expect("seed encode");
        let chain = cache.chain_for(&ids, 16, domain);
        assert_eq!(
            chain.hashes(),
            BlockChain::new(16, domain, &ids).hashes(),
            "seed chain parity for session {s}"
        );
        if s == 0 {
            s0_msgs = msgs;
            assert!(at > 0);
        }
    }
    // Adversarial entry: different byte near start of system prompt,
    // identical suffix to session 0's turn 1.
    let mut alt_shared = shared.clone();
    alt_shared.replace_range(0..1, "X");
    let adv_msgs = vec![
        Message::system(&alt_shared),
        Message::user("Session 0 question alpha."),
        Message::assistant("Session 0 reply."),
        Message::user("Session 0 follow-up."),
    ];
    let adv_r = front
        .render_prompt(&adv_msgs, None, &dsml_opts())
        .expect("render adv");
    cache
        .encode(
            &tokenizer,
            adv_r.text,
            adv_r.special_ranges,
            adv_r.replay_end.unwrap(),
        )
        .expect("seed adv");

    // Now continue session 0: must match session 0's turn 0 (NOT the
    // adversarial entry with the longer matching tail) and match full encode.
    s0_msgs.push(Message::assistant("Session 0 reply."));
    s0_msgs.push(Message::user("Session 0 follow-up."));
    let next_r = front
        .render_prompt(&s0_msgs, None, &dsml_opts())
        .expect("render next");
    let boundary = next_r.replay_end.expect("replay_end");
    let full = tokenizer
        .encode_prompt_split(&next_r.text, &next_r.special_ranges, boundary)
        .expect("full next");
    let (ids, at) = cache
        .encode(&tokenizer, next_r.text, next_r.special_ranges, boundary)
        .expect("cached next");
    assert_eq!((ids.as_ref(), at), (&full.0, full.1));

    let chain = cache.chain_for(&ids, 16, domain);
    assert_eq!(
        chain.hashes(),
        BlockChain::new(16, domain, &ids).hashes(),
        "extended chain matches fresh BlockChain::new"
    );
    // Repeating chain_for on the exact same ids reuses the exact chain.
    let chain2 = cache.chain_for(&ids, 16, domain);
    assert_eq!(chain2.hashes(), chain.hashes());
    assert_eq!(chain2.tokens(), ids.len());

    // `ChunkedRanges::agree_limit_from` parity against element-wise prefix check.
    let old = vec![0..4, 10..15, 20..25];
    let new = vec![0..4, 10..16, 20..25];
    let lim = ChunkedRanges::from_vec(old.clone())
        .agree_limit_from(0, &ChunkedRanges::from_vec(new.clone()));
    assert_eq!(lim, Some(15));
    for cut in 0..30 {
        let expected = old.iter().filter(|r| r.end <= cut).collect::<Vec<_>>()
            == new.iter().filter(|r| r.end <= cut).collect::<Vec<_>>();
        assert_eq!(lim.is_none_or(|l| cut < l), expected, "cut={cut}");
    }
}

#[test]
fn c128_round_robin_coding_agents_keep_full_token_and_render_hits_with_interned_tools() {
    const SESSIONS: usize = 128;
    let front = crate::recipe_conformance::dsml_frontend();
    let tokenizer = crate::recipe_conformance::tokenizer();
    let opts = dsml_opts();
    let shared_system = "Shared agent coding instructions and harness rules.\n".repeat(40);
    let mut shared_key = dsml_key();
    shared_key.tools.to_mut().push(serde_json::json!({
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write file contents to the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"}
                },
                "required": ["path", "content"]
            }
        }
    }));
    let domain = [0x3cu8; 32];
    let mut cache = PromptTokenCache::new();
    let mut conversations: Vec<Vec<Message>> = (0..SESSIONS)
        .map(|s| {
            vec![
                Message::system(&shared_system),
                Message::user(format!(
                    "Session {s:03}: inspect module_{s}.rs and plan fix."
                )),
            ]
        })
        .collect();
    let mut turn1_len = vec![0usize; SESSIONS];

    // Turn 1 across 128 sessions (past the old 64-entry cliff).
    for s in 0..SESSIONS {
        let rendered = front
            .render_prompt(&conversations[s], None, &opts)
            .expect("turn 1 render");
        cache.store_render(
            conversations[s].clone(),
            RenderStore::Full(shared_key.clone()),
            conversations[s].len(),
            &rendered,
        );
        let boundary = rendered.replay_end.expect("replay_end");
        let (ids, _) = cache
            .encode(&tokenizer, rendered.text, rendered.special_ranges, boundary)
            .expect("turn 1 encode");
        turn1_len[s] = ids.len();
        let _ = cache.chain_for(&ids, 32, domain);
    }
    assert_eq!(cache.len(), SESSIONS);
    assert_eq!(cache.render.len(), SESSIONS);
    assert_eq!(
        cache.interned_keys.len(),
        1,
        "all 128 sessions share one interned RenderKey"
    );
    for entry in cache.render.iter().skip(1) {
        assert!(Arc::ptr_eq(&entry.key, &cache.render[0].key));
    }

    // Turn 2 across all 128 sessions round-robin: every session must hit
    // both render_prefix and its own previous token entry with exact parity.
    let before = cache.stats();
    for s in 0..SESSIONS {
        conversations[s].push(Message::assistant(format!("Inspected module_{s}.rs.")));
        conversations[s].push(Message::user(format!("Now apply patch #{s}.")));
        let hit = cache
            .render_prefix(&conversations[s], &shared_key)
            .expect("render prefix must stay resident past C64");
        assert_eq!(hit.covered, 2);
        let continued = front
            .render_prompt_continuing_parts(
                &conversations[s][hit.covered..],
                hit.start,
                &opts,
                &hit.prefix.text(),
                &hit.prefix.special_ranges(),
                hit.prefix.leading_system_end,
                Some(hit.last_role.as_str()),
                false,
            )
            .expect("continued render");
        cache.note_render_use(hit.prefix.text().len());
        if s % 32 == 0 {
            let full_render = front
                .render_prompt(&conversations[s], None, &opts)
                .expect("full render");
            assert_eq!(continued, full_render);
        }
        cache.store_render(
            conversations[s].clone(),
            RenderStore::Continued(&hit),
            conversations[s].len(),
            &continued,
        );
        let boundary = continued.replay_end.expect("replay_end 2");
        let reused_before = cache.stats().reused_tokens;
        let (ids, at) = cache
            .encode(
                &tokenizer,
                continued.text.clone(),
                continued.special_ranges.clone(),
                boundary,
            )
            .expect("turn 2 encode");
        let reused = cache.stats().reused_tokens - reused_before;
        assert!(
            reused >= (turn1_len[s] - 2) as u64,
            "session {s} reused only {reused} of {} tokens",
            turn1_len[s]
        );
        if s % 32 == 0 {
            let full = tokenizer
                .encode_prompt_split(&continued.text, &continued.special_ranges, boundary)
                .expect("full encode");
            assert_eq!((ids.as_ref(), at), (&full.0, full.1));
        }
        let chain = cache.chain_for(&ids, 32, domain);
        let fresh = BlockChain::new(32, domain, &ids);
        assert_eq!(chain.hashes(), fresh.hashes());
        assert!(
            chain.hashed_blocks() <= 2,
            "session {s} rehashed {} blocks instead of extending",
            chain.hashed_blocks()
        );
    }
    let after = cache.stats();
    assert_eq!(after.render_hits - before.render_hits, SESSIONS as u64);
    assert_eq!(after.hits - before.hits, SESSIONS as u64);
    assert_eq!(after.misses, before.misses);
    assert_eq!(cache.len(), SESSIONS, "superseding kept 1 slot per session");
    assert_eq!(cache.render.len(), SESSIONS);
    assert_eq!(cache.interned_keys.len(), 1);
}

#[test]
fn render_byte_cap_reclaims_interned_keys_and_refuses_oversized_single_entry() {
    let front = crate::recipe_conformance::dsml_frontend();
    let opts = dsml_opts();
    let msgs_a = vec![
        Message::system("System A"),
        Message::user("Prompt A unique body"),
    ];
    let msgs_b = vec![
        Message::system("System B"),
        Message::user("Prompt B unique body"),
    ];
    let ra = front.render_prompt(&msgs_a, None, &opts).unwrap();
    let rb = front.render_prompt(&msgs_b, None, &opts).unwrap();

    let mut big_key_a = dsml_key();
    big_key_a
        .tools
        .to_mut()
        .push(serde_json::json!({"schema": "A".repeat(4096)}));
    let mut big_key_b = dsml_key();
    big_key_b
        .tools
        .to_mut()
        .push(serde_json::json!({"schema": "B".repeat(4096)}));

    // Tiny budget refuses a single entry + its key.
    let mut tiny = PromptTokenCache::with_render_limits(8, 1024);
    tiny.store_render(
        msgs_a.clone(),
        RenderStore::Full(big_key_a.clone()),
        msgs_a.len(),
        &ra,
    );
    assert!(tiny.render.is_empty());
    assert_eq!(tiny.render_bytes, 0);
    assert_eq!(tiny.interned_key_bytes, 0);

    // Budget large enough for 1 big key + 2 entries, NOT 2 big keys.
    let mut tight = PromptTokenCache::with_render_limits(8, 7000);
    tight.store_render(
        msgs_a.clone(),
        RenderStore::Full(big_key_a.clone()),
        msgs_a.len(),
        &ra,
    );
    tight.store_render(
        msgs_b.clone(),
        RenderStore::Full(big_key_a.clone()),
        msgs_b.len(),
        &rb,
    );
    assert_eq!(
        tight.render.len(),
        2,
        "interned key lets both entries fit in 7000 B"
    );
    assert_eq!(tight.interned_keys.len(), 1);

    // Storing a distinct 4 KiB key evicts old entries and reclaims `big_key_a`.
    tight.store_render(
        msgs_b.clone(),
        RenderStore::Full(big_key_b.clone()),
        msgs_b.len(),
        &rb,
    );
    assert_eq!(tight.render.len(), 1);
    assert_eq!(tight.interned_keys.len(), 1);
    assert_eq!(tight.render[0].key.as_ref(), &big_key_b);
    assert!(tight.render_bytes + tight.interned_key_bytes <= 7000);

    // Lookup releases the lock while the caller renders the suffix.
    // Holding a hit must not keep its evicted 4 KiB schema charged against
    // the other request, nor let the continuation bypass its own charge.
    let next = turn_two(&msgs_b);
    let hit = tight.render_prefix(&next, &big_key_b).unwrap();
    tight.store_render(
        msgs_a.clone(),
        RenderStore::Full(big_key_a),
        msgs_a.len(),
        &ra,
    );
    assert_eq!(tight.render.len(), 1);
    assert!(hit.interned_key.upgrade().is_none());
    let rendered = front.render_prompt(&next, None, &opts).unwrap();
    let start = next.len();
    tight.store_render(next, RenderStore::Continued(&hit), start, &rendered);
    assert_eq!(tight.render.len(), 1);
    assert_eq!(tight.render[0].key.as_ref(), &big_key_b);
    assert_eq!(tight.interned_key_bytes, render_key_bytes(&big_key_b));
    assert!(tight.render_bytes + tight.interned_key_bytes <= 7000);
}

#[test]
fn phase0_supersede_seed_matches_linear_scan_with_adversarial_tail_collisions() {
    let front = crate::recipe_conformance::dsml_frontend();
    let tokenizer = crate::recipe_conformance::tokenizer();
    let opts = dsml_opts();
    let shared_tail = "X".repeat(200);
    let mut cache = PromptTokenCache::new();

    // Entry 1 (adversarial): identical 200-byte tail right before
    // `<｜Assistant｜>` and identical supersede_cut length, but differs at
    // byte 0 of system prompt.
    let adv = vec![Message::system("ZZZZ prefix"), Message::user(&shared_tail)];
    let real = vec![Message::system("AAAA prefix"), Message::user(&shared_tail)];
    let r_real = front.render_prompt(&real, None, &opts).unwrap();
    let r_adv = front.render_prompt(&adv, None, &opts).unwrap();
    assert_eq!(r_real.replay_end, r_adv.replay_end);
    cache
        .encode(
            &tokenizer,
            r_real.text.clone(),
            r_real.special_ranges.clone(),
            r_real.replay_end.unwrap(),
        )
        .unwrap();
    cache
        .encode(
            &tokenizer,
            r_adv.text.clone(),
            r_adv.special_ranges.clone(),
            r_adv.replay_end.unwrap(),
        )
        .unwrap();
    // `adv` is at index 0 (MRU) and collides on `(supersede_cut, supersede_tail_hash)`
    // with `real` at index 1.
    assert_eq!(
        cache.entries[0].supersede_cut,
        cache.entries[1].supersede_cut
    );
    assert_eq!(
        cache.entries[0].supersede_tail_hash,
        cache.entries[1].supersede_tail_hash
    );

    let mut next = real.clone();
    next.push(Message::assistant("Done."));
    next.push(Message::user("Next step."));
    let r_next = front.render_prompt(&next, None, &opts).unwrap();
    let boundary = r_next.replay_end.unwrap();
    let full = tokenizer
        .encode_prompt_split(&r_next.text, &r_next.special_ranges, boundary)
        .unwrap();
    let before_reused = cache.stats().reused_tokens;
    let (ids, at) = cache
        .encode(&tokenizer, r_next.text, r_next.special_ranges, boundary)
        .unwrap();
    assert_eq!((ids.as_ref(), at), (&full.0, full.1));
    assert!(
        cache.stats().reused_tokens - before_reused > 20,
        "Phase 0 must skip colliding adversarial entry 0 and hit real entry 1"
    );
}

#[test]
fn simultaneous_cold_ranks_encode_the_shared_history_only_once() {
    let cache = Mutex::new(PromptTokenCache::for_world(4));
    let start = std::sync::Barrier::new(4);
    let tokenizer = tokenizer();
    let (base, ranges) = fleet_render(&"Shared session history. ".repeat(256));
    let shared_tokens = tokenizer.encode_prompt(&base, &ranges).unwrap().len();
    std::thread::scope(|scope| {
        for rank in 0..4 {
            let (cache, start, tokenizer) = (&cache, &start, &tokenizer);
            let text = format!("{base}Task for rank {rank}.");
            let end = text.len();
            let ranges = ranges.clone();
            scope.spawn(move || {
                start.wait();
                let (ids, at, _) =
                    PromptTokenCache::encode_shared(cache, tokenizer, text, ranges, end, None)
                        .unwrap();
                assert_eq!(ids.len(), at);
            });
        }
    });
    let stats = cache.into_inner().unwrap().stats();
    assert_eq!((stats.misses, stats.hits), (1, 3));
    assert!(stats.reused_tokens >= 3 * shared_tokens as u64);
}

#[test]
fn overlapping_turns_publish_against_their_parent_not_its_old_slot() {
    let tokenizer = tokenizer();
    let (base, ranges) = render();
    let mut cache = PromptTokenCache::with_limits(3, MAX_BYTES);
    let boundary = ranges.last().unwrap().start;
    let (base_ids, _) = cache
        .encode(&tokenizer, base.clone(), ranges.clone(), boundary)
        .unwrap();
    let a = format!("{base}The new common prefix is longer than the parent. Alpha.");
    let b = format!("{base}The new common prefix is longer than the parent. Beta.");
    let leading = ranges[1].end;
    let plan = |text: &str| {
        cache
            .prepare(&tokenizer, text, &ranges, text.len(), Some(leading))
            .unwrap()
            .unwrap()
    };
    let (hit_a, hit_b) = (plan(&a), plan(&b));
    let (other, other_ranges) = distinct_render("other");
    let (other_ids, _) = cache.encode(&tokenizer, other, other_ranges, 0).unwrap();
    // Even a chain attached *after* lookup belongs to the source.
    let domain = [9; 32];
    cache.chain_for(&base_ids, 2, domain);
    for (i, (text, hit)) in [(a, hit_a), (b, hit_b)].into_iter().enumerate() {
        let boundary = text.len();
        let full = tokenizer.encode_prompt_with_edges(&text, &ranges).unwrap();
        let encoded = PromptTokenCache::tokenize(
            Some(&hit),
            &tokenizer,
            ChunkedText::from_string(text),
            ChunkedRanges::from_vec(ranges.clone()),
            boundary,
            Some(leading),
            true,
        )
        .unwrap();
        let (ids, end, at, _) = cache.publish(Some(hit), encoded);
        assert_eq!(ids.as_ref(), &full.ids);
        assert_eq!(end, ids.len());
        assert_eq!(at, edge_index(&full.edges, leading));
        assert!(cache.exact_ids_index(&other_ids).is_some());
        assert_eq!(cache.len(), i + 2);
        if i == 0 {
            assert!(cache.entries[0].chains.matching(2, domain).is_some());
        }
        assert_eq!(
            cache.chain_for(&ids, 2, domain).hashes(),
            BlockChain::new(2, domain, &ids).hashes()
        );
    }
    let siblings = cache.entries[0]
        .text
        .common_prefix_len_from(0, &cache.entries[1].text);
    assert!(siblings > base.len());
    assert!(siblings <= cache.peer_lcp_upper);
    assert_eq!(cache.stats().reused_tokens, 2 * base_ids.len() as u64);
    assert_eq!((cache.stats().hits, cache.stats().misses), (2, 2));
    let resident_tokens = cache.entries.iter().map(|e| e.ids.len()).sum::<usize>();
    assert_eq!(
        cache.stats().encoded_tokens,
        (resident_tokens - base_ids.len()) as u64
    );
}

#[test]
fn intervening_insertions_can_extend_the_measured_cross_session_lcp() {
    let tokenizer = tokenizer();
    let mut cache = PromptTokenCache::new();
    let (base, rs) = fleet_render("unrelated preamble");
    cache.encode(&tokenizer, base, rs, 0).unwrap();
    let (request, ranges) = fleet_render("same longer system preamble A");
    let hit = cache
        .prepare(&tokenizer, &request, &ranges, 0, None)
        .unwrap()
        .unwrap();
    let (peer, rs) = fleet_render("same longer system preamble B");
    let lcp = common_prefix_len(request.as_bytes(), peer.as_bytes());
    assert!(lcp > hit.cut.longest_lcp);
    cache.encode(&tokenizer, peer, rs, 0).unwrap();
    let encoded = PromptTokenCache::tokenize(
        Some(&hit),
        &tokenizer,
        ChunkedText::from_string(request),
        ChunkedRanges::from_vec(ranges),
        0,
        None,
        true,
    )
    .unwrap();
    cache.publish(Some(hit), encoded);
    assert_eq!(cache.len(), 3);
    assert!((cache.shared_bytes..=cache.peer_lcp_upper).contains(&lcp));
}

#[test]
fn evicted_source_does_not_certify_a_new_singletons_shared_bytes() {
    let tokenizer = tokenizer();
    let mut cache = PromptTokenCache::with_limits(2, MAX_BYTES);
    let (base, ranges) = render();
    let short = ranges[1].end;
    cache
        .encode(&tokenizer, base.clone(), ranges.clone(), 0)
        .unwrap();
    let hit = cache
        .prepare(&tokenizer, &base[..short], &ranges[..2], short, None)
        .unwrap()
        .unwrap();
    let encoded = PromptTokenCache::tokenize(
        Some(&hit),
        &tokenizer,
        ChunkedText::from_string(base[..short].to_owned()),
        ChunkedRanges::from_vec(ranges[..2].to_vec()),
        short,
        None,
        true,
    )
    .unwrap();
    let encoded_cold = PromptTokenCache::tokenize(
        None,
        &tokenizer,
        ChunkedText::from_string(base[..short].to_owned()),
        ChunkedRanges::from_vec(ranges[..2].to_vec()),
        short,
        None,
        false,
    )
    .unwrap();
    let encoded_bytes = match &encoded_cold {
        EncodedPrompt::Cold((e, ..)) => e.bytes,
        _ => unreachable!(),
    };
    let (other, rs) = distinct_render("Z");
    let other = PromptTokenCache::tokenize(
        None,
        &tokenizer,
        ChunkedText::from_string(other),
        ChunkedRanges::from_vec(rs),
        0,
        None,
        false,
    )
    .unwrap();
    let other_bytes = match &other {
        EncodedPrompt::Cold((e, ..)) => e.bytes,
        _ => unreachable!(),
    };
    // Either large entry fits alone; only the shortened request fits
    // beside the replacement. Eviction makes its length the new lower bound.
    cache.max_bytes = cache.entries_bytes.max(other_bytes + encoded_bytes);
    assert!(cache.max_bytes < cache.entries_bytes + other_bytes);
    cache.publish(None, other);
    assert_eq!(cache.len(), 1);
    assert!(cache.shared_bytes > 0);
    let (ids, at, _, _) = cache.publish(Some(hit), encoded);
    assert_eq!(
        ids.as_ref(),
        &tokenizer
            .encode_prompt(&base[..short], &ranges[..2])
            .unwrap()
    );
    assert_eq!(at, ids.len());
    assert_eq!(cache.len(), 2);
    assert_eq!(cache.shared_bytes, 0);
    assert!(cache.entries_bytes <= cache.max_bytes);
}

#[test]
fn resident_lcp_bounds_survive_prefix_siblings_superseding_and_eviction() {
    let tokenizer = tokenizer();
    let mut cache = PromptTokenCache::with_limits(2, MAX_BYTES);
    let prefix = format!("old{BUILTIN_ASSISTANT_MARKER}");
    let long = format!("{prefix}extra<think>");
    let ranges = |text: &str| {
        let mut ranges = Vec::new();
        for marker in [BUILTIN_ASSISTANT_MARKER, "<think>"] {
            ranges.extend(text.match_indices(marker).map(|(i, s)| i..i + s.len()));
        }
        ranges.sort_by_key(|r| r.start);
        ranges
    };
    let admit = |cache: &mut PromptTokenCache, text: &str, ranges: Vec<Range<usize>>| {
        let c_text = ChunkedText::from_string(text.to_owned());
        let c_ranges = ChunkedRanges::from_vec(ranges.clone());
        let cut = cache.best_cut(&tokenizer, &c_text, &c_ranges);
        // Disable both shortcuts for an independent winner/tie comparison.
        let shared = std::mem::replace(&mut cache.shared_bytes, 0);
        let upper = std::mem::replace(&mut cache.peer_lcp_upper, usize::MAX);
        let unpruned = cache.best_cut(&tokenizer, &c_text, &c_ranges);
        cache.shared_bytes = shared;
        cache.peer_lcp_upper = upper;
        let winner = cut.as_ref().map(|c| c.winner);
        let winner_logical = winner.map(|(slot, byte, tokens)| {
            let pos = cache
                .entries
                .iter_slots()
                .position(|(s, _)| s == slot)
                .expect("winner slot resident before encode");
            (pos, byte, tokens)
        });
        assert_eq!(winner, unpruned.map(|c| c.winner));
        if let Some(cut) = cut {
            assert!(cache
                .entries
                .iter()
                .all(|e| { e.text.common_prefix_len_from(0, &c_text) <= cut.longest_lcp }));
        }
        let (ids, end) = tokenizer
            .encode_prompt_split(text, &ranges, text.len())
            .unwrap();
        let (cached_ids, cached_end) = cache
            .encode(&tokenizer, text.to_owned(), ranges, text.len())
            .unwrap();
        assert_eq!((cached_ids.as_ref(), cached_end), (&ids, end));
        for (i, e) in cache.entries.iter().enumerate() {
            assert!(cache.shared_bytes <= e.text.len());
            for p in cache.entries.iter().take(i) {
                let lcp = p.text.common_prefix_len_from(0, &e.text);
                assert!((cache.shared_bytes..=cache.peer_lcp_upper).contains(&lcp));
            }
        }
        winner_logical
    };
    admit(&mut cache, &long, ranges(&long));
    admit(&mut cache, &prefix, ranges(&prefix));
    // The MRU is a strict prefix; it seeds at the assistant header but
    // the older resident matches a later structural edge. Equality with
    // the pair bound is NOT enough to eliminate it.
    let extended = format!("{long}reply");
    let (i, byte, _) = admit(&mut cache, &extended, ranges(&extended)).unwrap();
    assert_eq!((i, byte), (1, long.len()));
    // A sibling can supersede the short prefix and draw closer to the
    // long sibling without sharing a tokenizer edge after the header.
    let sibling = format!("{prefix}extreme sibling reply");
    admit(&mut cache, &sibling, ranges(&sibling));
    // Same bytes, different range table. A byte certificate never
    // certifies this text's special-token interpretation.
    admit(&mut cache, &extended, Vec::new());
    admit(&mut cache, "unrelated", Vec::new());
    let before = (cache.shared_bytes, cache.peer_lcp_upper, cache.stats());
    let invalid = vec![0..3, 2..4];
    assert!(cache
        .encode(&tokenizer, prefix.clone(), invalid, prefix.len())
        .is_err());
    assert_eq!(
        before,
        (cache.shared_bytes, cache.peer_lcp_upper, cache.stats())
    );
}

#[test]
fn tp4_render_lookup_exact_reuse_and_dedup_preserve_bit_exact_prompt_tokens_and_capacity() {
    let front = crate::recipe_conformance::dsml_frontend();
    let tokenizer = crate::recipe_conformance::tokenizer();
    let mut opts = dsml_opts();
    opts.tool_choice_required = false;
    let mut key = dsml_key();
    key.tools.to_mut().push(serde_json::json!({
        "type": "function",
        "function": {
            "name": "lookup",
            "parameters": {"type": "object", "properties": {"a": {}, "b": {}}}
        }
    }));

    // 1. Concurrent cold Turn 1 across 4 TP ranks deduplicates into 1 ring slot.
    let turn1 = turn_one();
    let rendered1 = front
        .render_prompt(&turn1, Some(key.tools.as_ref()), &opts)
        .unwrap();
    let mut cache = PromptTokenCache::for_world(4);
    let mut prefixes = Vec::new();
    for _ in 0..4 {
        let p = cache
            .store_render(
                turn1.clone(),
                RenderStore::Full(key.clone()),
                turn1.len(),
                &rendered1,
            )
            .expect("turn1 render caches cleanly");
        prefixes.push(p);
    }
    assert_eq!(
        cache.render.len(),
        1,
        "4 concurrent cold TP rank stores must deduplicate to 1 slot"
    );
    for p in &prefixes[1..] {
        assert!(Arc::ptr_eq(&prefixes[0], p));
    }

    // 2. Turn 2 includes tool history (`has_tool_history == true`):
    //    Rank 0 supersedes Turn 1, Rank 1 hits `ExactRendered` before
    //    `attach_render_tokens`, and Ranks 2–3 hit `ExactTokenized` after.
    let mut turn2 = turn1.clone();
    let mut call = Message::assistant("");
    call.tool_calls.push(ember_core::chat::ToolCallMessage {
        id: Some("call_1".into()),
        name: "lookup".into(),
        arguments: serde_json::json!({"a": 1, "b": 2}),
    });
    turn2.push(call);
    turn2.push(Message {
        role: "tool".into(),
        content: "{\"ok\":true}".into(),
        reasoning: None,
        tool_calls: Vec::new(),
        tool_call_id: Some("call_1".into()),
    });
    turn2.push(Message::user("Summarize the lookup result."));

    let expected2 = front
        .render_prompt(&turn2, Some(key.tools.as_ref()), &opts)
        .unwrap();
    let (expected_ids, expected_replay, expected_leading) = cache
        .encode_with_leading(
            &tokenizer,
            expected2.text.clone(),
            expected2.special_ranges.clone(),
            expected2.replay_end.unwrap(),
            expected2.leading_system_end,
        )
        .unwrap();

    // Rank 0 extends Turn 1 via `Prefix` and supersedes it with Turn 2.
    let hit0 = match cache.render_lookup(&turn2, &key, true) {
        RenderLookup::Prefix(hit) => hit,
        _ => panic!("rank 0 should hit Turn 1 as a strict prefix"),
    };
    let continued2 = front
        .render_prompt_continuing_parts(
            &turn2[hit0.covered..],
            hit0.start,
            &opts,
            &hit0.prefix.text(),
            &hit0.prefix.special_ranges(),
            hit0.prefix.leading_system_end,
            Some(hit0.last_role.as_str()),
            true,
        )
        .unwrap();
    assert_eq!(continued2, expected2);
    let p2 = cache
        .store_render(
            turn2.clone(),
            RenderStore::Continued(&hit0),
            turn2.len(),
            &continued2,
        )
        .unwrap();
    assert_eq!(cache.render.len(), 1, "Turn 2 supersedes Turn 1 in place");

    // Rank 1 arrives before `attach_render_tokens` -> `ExactRendered` (even with tool history!).
    let before_stats = cache.stats();
    match cache.render_lookup(&turn2, &key, true) {
        RenderLookup::ExactRendered { rendered, prefix } => {
            assert_eq!(rendered, expected2);
            assert!(Arc::ptr_eq(&prefix, &p2));
        }
        _ => panic!("rank 1 must hit ExactRendered on superseded Turn 2"),
    }
    assert_eq!(cache.stats().render_hits, before_stats.render_hits + 1);
    assert_eq!(
        cache.stats().render_reused_bytes,
        before_stats.render_reused_bytes + expected2.text.len() as u64
    );

    // Rank 0 attaches finalized tokenization; Ranks 2 & 3 hit `ExactTokenized`.
    cache.attach_render_tokens(
        &p2,
        ExactTokenized {
            ids: Arc::clone(&expected_ids),
            replay_tokens: expected_replay,
            leading_system_tokens: expected_leading,
            shared_context_tokens: None,
            continues_marker: expected2.continues_marker,
            max_id: expected_ids.iter().copied().max().unwrap_or(0),
        },
    );
    for _ in 0..2 {
        let stats_before = cache.stats();
        match cache.render_lookup(&turn2, &key, true) {
            RenderLookup::ExactTokenized(tok) => {
                assert_eq!(tok.ids.as_ref(), expected_ids.as_ref());
                assert_eq!(tok.replay_tokens, expected_replay);
                assert_eq!(tok.leading_system_tokens, expected_leading);
                assert_eq!(tok.continues_marker, expected2.continues_marker);
            }
            _ => panic!("ranks 2 & 3 must hit ExactTokenized"),
        }
        let stats_after = cache.stats();
        assert_eq!(stats_after.render_hits, stats_before.render_hits + 1);
        assert_eq!(stats_after.hits, stats_before.hits + 1);
        assert_eq!(
            stats_after.reused_tokens,
            stats_before.reused_tokens + expected_ids.len() as u64
        );
    }

    // Duplicate late `store_render` preserves the already-attached tokenization.
    let late_dup = cache
        .store_render(
            turn2.clone(),
            RenderStore::Full(key.clone()),
            turn2.len(),
            &expected2,
        )
        .unwrap();
    assert!(Arc::ptr_eq(&late_dup, &p2));
    assert_eq!(cache.render.len(), 1);
    assert!(matches!(
        cache.render_lookup(&turn2, &key, true),
        RenderLookup::ExactTokenized(_)
    ));

    // 3. Fail-closed checks: `allow_exact == false`, option change, schema field order,
    //    and strict continuation after tool history without a new tool-call assistant turn.
    assert!(matches!(
        cache.render_lookup(&turn2, &key, false),
        RenderLookup::Miss
    ));
    let mut alt_key = key.clone();
    alt_key.thinking = false;
    assert!(matches!(
        cache.render_lookup(&turn2, &alt_key, true),
        RenderLookup::Miss
    ));
    let mut reordered_key = key.clone();
    reordered_key.tools.to_mut()[0]["function"]["parameters"]["properties"] =
        serde_json::json!({"b": {}, "a": {}});
    assert!(matches!(
        cache.render_lookup(&turn2, &reordered_key, true),
        RenderLookup::Miss
    ));
    let mut extended_no_call = turn2.clone();
    extended_no_call.push(Message::user("Another user message"));
    assert!(
        matches!(
            cache.render_lookup(&extended_no_call, &key, true),
            RenderLookup::Miss
        ),
        "tool-history continuation guard must still apply to strict extensions"
    );
}
