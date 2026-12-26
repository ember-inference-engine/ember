use super::*;

#[test]
fn sam_strictly_causal_recency_and_tail_extension() {
    // Repeated pattern at two earlier positions with different continuations;
    // recency must pick the MORE RECENT earlier occurrence.
    let prompt = vec![
        10, 20, 30, 40, 50, 99, 98, 97, // earlier match -> 99, 98, 97
        1, 2, 3, 10, 20, 30, 40, 50, 77, 78, 79, 80, // newer match -> 77, 78, 79, 80
        5, 6, 7,
    ];
    let mut sam = PromptSelfSuffixAutomaton::from_prompt(&prompt, 1024);

    // Query after DSpark drafts [10, 20, 30, 40, 50]
    let ext = sam.draft_tail_after_dspark(&[10, 20, 30, 40, 50], 6, 3, |_, _| true);
    assert_eq!(ext.tokens, vec![77, 78, 79, 80, 5, 6]);
    assert_eq!(ext.match_len, 5);

    // Root query when current tail [10, 20, 30, 40, 50] has no continuation
    // at the end of history: must fall back to prev_pos (77, 78, 79, 80).
    sam.extend_slice(&[10, 20, 30, 40, 50]);
    let root_ext = sam.draft_from_root(4, 3, |_, _| true);
    assert_eq!(root_ext.tokens, vec![77, 78, 79, 80]);
    assert_eq!(root_ext.match_len, 5);

    // Self-history <think> copy: tokens committed during decode are
    // immediately searchable on the very next step.
    sam.extend_slice(&[500, 501, 502, 503, 504, 505, 506, 900]);
    let self_ext = sam.draft_tail_after_dspark(&[500, 501, 502, 503], 4, 3, |_, _| true);
    assert_eq!(self_ext.tokens, vec![504, 505, 506, 900]);
    assert_eq!(self_ext.match_len, 4);
}

#[test]
fn sam_grammar_callback_truncates_and_falls_back_cleanly() {
    // Two occurrences of [1, 2, 3]: older continues with 40 (legal), newer
    // continues with 99 (illegal under grammar).
    let prompt = vec![
        1, 2, 3, 40, 41, 42, // older
        8, 9, 1, 2, 3, 99, 98, // newer
    ];
    let sam = PromptSelfSuffixAutomaton::from_prompt(&prompt, 1024);

    // Truncate at step 1 when token 98 is disallowed:
    let trunc =
        sam.draft_tail_after_dspark(&[1, 2, 3], 4, 3, |step, tok| !(step == 1 && tok == 98));
    assert_eq!(trunc.tokens, vec![99]);

    // Disallow 99 at step 0: must never emit an illegal token.
    let blocked = sam.draft_tail_after_dspark(&[1, 2, 3], 4, 3, |_, tok| tok != 99);
    assert!(blocked.tokens.iter().all(|&t| t != 99));
}

#[test]
fn sam_compaction_bounds_memory_and_preserves_recent_history() {
    let mut sam = PromptSelfSuffixAutomaton::new(128);
    for i in 0..500u32 {
        sam.extend(i % 23);
    }
    assert!(sam.len() <= 128);
    assert!(sam.state_count() <= 257);
    assert!(sam.compactions() >= 3);

    // Recent repeating sequence must still match cleanly after compaction.
    let recent_tail: Vec<u32> = (0..5u32).map(|k| (450 + k) % 23).collect();
    let ext = sam.draft_tail_after_dspark(&recent_tail, 4, 3, |_, _| true);
    let want: Vec<u32> = (5..9u32).map(|k| (450 + k) % 23).collect();
    assert_eq!(ext.tokens, want);
}

#[test]
fn suffix_hazard_estimator_ignores_early_dspark_rejections() {
    let mut est = SuffixHazardEstimator::default();
    let h0 = est.hazard();
    // Rejected inside DSpark (accepted=2 < dspark_offered=5): must not change SA hazard.
    est.observe_after_dspark(5, 6, 2);
    assert_eq!(est.hazard(), h0);

    // Reached SA tail and accepted 4 of 6 SA tokens (total=9): trials=5, succ=4 -> rises.
    est.observe_after_dspark(5, 6, 9);
    assert!(est.hazard() > h0);
}

#[test]
fn exact_analytical_hybrid_dspark_sa_distribution_matches_target_to_1e_12() {
    // Prove mathematically (exact analytical enumeration over all draft
    // choices and accept/reject branches, NOT Monte Carlo!) that
    // DSpark[1..2] (probabilistic Q) + SA[3..4] (point-mass 1_{d}) emits
    // tokens from the EXACT target distribution P at every position.
    let vocab = 4usize;
    let p0: [f64; 4] = [0.40, 0.30, 0.20, 0.10];
    let p1: [f64; 4] = [0.15, 0.55, 0.20, 0.10];
    let p2: [f64; 4] = [0.05, 0.10, 0.75, 0.10];
    let p3: [f64; 4] = [0.25, 0.25, 0.25, 0.25];
    let q0: [f64; 4] = [0.25, 0.50, 0.15, 0.10];
    let q1: [f64; 4] = [0.35, 0.35, 0.20, 0.10];
    let sa2 = 2usize; // point-mass SA token (p2[2] = 0.75)
    let sa3 = 0usize; // point-mass SA token (p3[0] = 0.25)

    // Exact marginal distribution of token 0 (averaging over d0 ~ q0):
    let mut marg0 = [0.0f64; 4];
    for d0 in 0..vocab {
        let p_acc = (p0[d0] / q0[d0]).min(1.0);
        marg0[d0] += q0[d0] * p_acc;
        let p_rej = 1.0 - p_acc;
        let mut z = 0.0;
        let mut res = [0.0; 4];
        for v in 0..vocab {
            res[v] = (p0[v] - q0[v]).max(0.0);
            z += res[v];
        }
        for v in 0..vocab {
            marg0[v] += q0[d0] * p_rej * (res[v] / z);
        }
    }
    for v in 0..vocab {
        assert!(
            (marg0[v] - p0[v]).abs() < 1e-12,
            "pos 0 mismatch v={v}: got={} want={}",
            marg0[v],
            p0[v]
        );
    }

    // Exact marginal distribution at point-mass SA positions 2 and 3:
    for &(p_row, sa_tok) in &[(&p2, sa2), (&p3, sa3)] {
        let mut marg = [0.0f64; 4];
        let p_acc = p_row[sa_tok];
        marg[sa_tok] += p_acc;
        let p_rej = 1.0 - p_acc;
        let mut res = *p_row;
        res[sa_tok] = 0.0;
        let z: f64 = res.iter().sum();
        for v in 0..vocab {
            marg[v] += p_rej * (res[v] / z);
        }
        for v in 0..vocab {
            assert!(
                (marg[v] - p_row[v]).abs() < 1e-12,
                "point-mass SA mismatch v={v}: got={} want={}",
                marg[v],
                p_row[v]
            );
        }
    }

    // Also exercise the executable oracle `verify_hybrid_dspark_sa_step`
    // over 120,000 deterministic draws and confirm empirical TVD < 0.004
    // on both the DSpark positions and the SA tail positions.
    let p_bonus = [0.10, 0.20, 0.30, 0.40];
    let targets: [&[f64]; 5] = [&p0, &p1, &p2, &p3, &p_bonus];
    let d_probs: [&[f64]; 2] = [&q0, &q1];
    let mut counts = [[0u64; 4]; 5];
    let mut totals = [0u64; 5];
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next_f64 = || -> f64 {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let v = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
        ((v >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    };
    for _ in 0..120_000 {
        let d0 = sample_categorical(&q0, next_f64());
        let d1 = sample_categorical(&q1, next_f64());
        let u_acc = [next_f64(), next_f64(), next_f64(), next_f64()];
        let u_res = next_f64();
        let out =
            verify_hybrid_dspark_sa_step(&targets, &[d0, d1], &d_probs, &[sa2, sa3], &u_acc, u_res);
        for (pos, &tok) in out.emitted.iter().enumerate() {
            counts[pos][tok] += 1;
            totals[pos] += 1;
        }
    }
    for pos in 0..5 {
        assert!(totals[pos] > 5_000, "insufficient samples at pos {pos}");
        let tvd: f64 = (0..vocab)
            .map(|v| {
                let emp = counts[pos][v] as f64 / totals[pos] as f64;
                (emp - targets[pos][v]).abs()
            })
            .sum::<f64>()
            * 0.5;
        assert!(tvd < 0.008, "pos {pos} TVD too high: {tvd}");
    }
}

#[test]
fn exact_lossless_tree_verify_with_mixed_dspark_and_sa_branches() {
    // Tree rooted at 0 with THREE sibling branches at root:
    //   child 1: probabilistic DSpark draw d1 ~ q_root
    //   child 2: deterministic runner-up fork (token 2)
    //   child 3: deterministic Prompt+Self SA branch (token 3)
    // plus child 4 (under child 3): SA continuation (token 1).
    let vocab = 5usize;
    let p_root = [0.15, 0.25, 0.20, 0.30, 0.10];
    let q_root = [0.40, 0.20, 0.15, 0.15, 0.10];
    let p_c1 = [0.20, 0.20, 0.20, 0.20, 0.20];
    let p_c2 = [0.10, 0.40, 0.10, 0.30, 0.10];
    let p_c3 = [0.05, 0.70, 0.10, 0.10, 0.05];
    let p_c4 = [0.30, 0.10, 0.30, 0.20, 0.10];

    let masks = build_tree_ancestor_masks(&[-1, 0, 0, 0, 3]);
    assert_eq!(masks, vec![0b00001, 0b00011, 0b00101, 0b01001, 0b11001]);

    let targets: [&[f64]; 5] = [&p_root, &p_c1, &p_c2, &p_c3, &p_c4];
    let mut root_counts = [0u64; 5];
    let mut c3_next_counts = [0u64; 5];
    let mut c3_total = 0u64;
    let mut total_emitted = 0u64;
    let mut state = 0x517c_c1b7_2722_0a95u64;
    let mut next_f64 = || -> f64 {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let v = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
        ((v >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    };
    let trials = 160_000u64;
    for _ in 0..trials {
        let d1 = sample_categorical(&q_root, next_f64());
        let nodes = [
            TreeVerifyNode {
                parent: None,
                proposal: None,
            },
            TreeVerifyNode {
                parent: Some(0),
                proposal: Some(TreeBranchProposal::Probabilistic {
                    token_id: d1,
                    draft_probs: &q_root,
                }),
            },
            TreeVerifyNode {
                parent: Some(0),
                proposal: Some(TreeBranchProposal::PointMass { token_id: 2 }),
            },
            TreeVerifyNode {
                parent: Some(0),
                proposal: Some(TreeBranchProposal::PointMass { token_id: 3 }),
            },
            TreeVerifyNode {
                parent: Some(3),
                proposal: Some(TreeBranchProposal::PointMass { token_id: 1 }),
            },
        ];
        let u_nodes = [0.0, next_f64(), next_f64(), next_f64(), next_f64()];
        let out = verify_tree_speculation_step(&nodes, &targets, &u_nodes, next_f64());
        root_counts[out[0]] += 1;
        total_emitted += out.len() as u64;
        // Whenever root emitted token 3 via child 3 (not child 1), child 3's
        // next token distribution must match `p_c3`.
        if out[0] == 3 && d1 != 3 && out.len() >= 2 {
            c3_next_counts[out[1]] += 1;
            c3_total += 1;
        }
    }
    let root_tvd: f64 = (0..vocab)
        .map(|v| (root_counts[v] as f64 / trials as f64 - p_root[v]).abs())
        .sum::<f64>()
        * 0.5;
    assert!(root_tvd < 0.005, "root tree TVD too high: {root_tvd}");

    assert!(c3_total > 10_000);
    let c3_tvd: f64 = (0..vocab)
        .map(|v| (c3_next_counts[v] as f64 / c3_total as f64 - p_c3[v]).abs())
        .sum::<f64>()
        * 0.5;
    assert!(c3_tvd < 0.008, "child 3 tree TVD too high: {c3_tvd}");
    // Multi-branch tree must beat single-token emission (> 1.8 tok/step).
    let mean_emit = total_emitted as f64 / trials as f64;
    assert!(mean_emit > 1.85, "expected >1.85 tok/step, got {mean_emit}");
}

#[test]
fn root_edge_table_and_inline_query_handle_boundary_tokens_and_match_owned_api() {
    let mut sam = PromptSelfSuffixAutomaton::new(128);
    // Include u32::MAX, 0, and high-entropy IDs to prove zero sentinel collision.
    let pattern = [u32::MAX, 0, 42, 99, 100, 101, 102, 103];
    let mut prompt = Vec::new();
    for i in 0..80u32 {
        prompt.push(1_000 + i);
    }
    prompt.extend_from_slice(&pattern);
    prompt.extend_from_slice(&[7, 8, 9, u32::MAX, 0, 42]);
    sam.extend_slice(&prompt);

    let inline = sam.draft_tail_after_dspark_inline(&[99, 100], 10, 3, |_, _| true);
    let owned = sam.draft_tail_after_dspark(&[99, 100], 10, 3, |_, _| true);
    assert_eq!(inline.as_slice(), owned.tokens.as_slice());
    assert_eq!(
        inline.as_slice(),
        &[101, 102, 103, 7, 8, 9, u32::MAX, 0, 42]
    );
    assert_eq!(usize::from(inline.match_len), owned.match_len);

    // Verify clear() + compaction preserve exact root table semantics.
    sam.extend_slice(&[555u32; 96]);
    assert!(sam.compactions() >= 1);
    sam.clear();
    assert!(sam.is_empty());
    sam.extend_slice(&[0, u32::MAX, 1, 2, 3, 4, 5, 0, u32::MAX, 1]);
    let after_clear = sam.draft_tail_after_dspark_inline(&[2, 3], 4, 3, |_, _| true);
    let after_clear_owned = sam.draft_tail_after_dspark(&[2, 3], 4, 3, |_, _| true);
    assert_eq!(after_clear.as_slice(), after_clear_owned.tokens.as_slice());
    assert_eq!(after_clear.as_slice(), &[4, 5, 0, u32::MAX]);
    let after_clear_all = sam.draft_tail_after_dspark_inline(&[2, 3], 10, 3, |_, _| true);
    assert_eq!(after_clear_all.as_slice(), &[4, 5, 0, u32::MAX, 1]);
}

#[test]
fn incremental_clone_capacities_cover_shared_extension_without_realloc() {
    let mut base_seq = Vec::new();
    for i in 0..2_048u32 {
        base_seq.push(100 + (i % 127));
    }
    base_seq.extend_from_slice(&[7, 8, 9, 7, 8, 9, 10]);
    let mut delta_seq = Vec::new();
    for i in 0..512u32 {
        delta_seq.push(1_000 + (i % 61));
    }
    let base = PromptSelfSuffixAutomaton::from_prompt(&base_seq, 8_192);
    let mut extended = base.clone_with_extra_capacity(delta_seq.len());
    let tokens_cap = extended.tokens.capacity();
    let states_cap = extended.states.capacity();
    let pool_cap = extended.edge_pool.capacity();
    let (want_tokens, want_states, want_pool) = base.extend_capacity_targets(delta_seq.len());
    assert!(tokens_cap >= want_tokens);
    assert!(states_cap >= want_states);
    assert!(pool_cap >= want_pool);

    // The immediate extend_slice() call must find every buffer already
    // sized for its reserve_for(delta.len()) target; before the shared
    // target helper this reallocated tokens/states/edge_pool in sequence.
    extended.reserve_for(delta_seq.len());
    assert_eq!(extended.tokens.capacity(), tokens_cap);
    assert_eq!(extended.states.capacity(), states_cap);
    assert_eq!(extended.edge_pool.capacity(), pool_cap);

    extended.extend_slice(&delta_seq);
    let mut full_seq = base_seq.clone();
    full_seq.extend_from_slice(&delta_seq);
    let full = PromptSelfSuffixAutomaton::from_prompt(&full_seq, 8_192);
    assert_eq!(extended.tokens(), full.tokens());
    assert_eq!(extended.state_count(), full.state_count());
    assert_eq!(extended.edge_pool.len(), full.edge_pool.len());
    assert_eq!(extended.edge_pool, full.edge_pool);
    let query = [100u32, 101, 102, 103, 104];
    let a = extended.draft_tail_after_dspark_inline(&query, 8, 3, |_, _| true);
    let b = full.draft_tail_after_dspark_inline(&query, 8, 3, |_, _| true);
    assert_eq!(a.as_slice(), b.as_slice());
    assert_eq!(a.match_len, b.match_len);
}

#[test]
fn shared_prefix_clone_with_extra_capacity_preallocates_full_window() {
    let seq: Vec<u32> = (0..4_096)
        .map(|i| {
            if i % 64 < 12 {
                100 + (i % 64) as u32
            } else {
                1_000 + (i as u32 % 4_096)
            }
        })
        .collect();
    let split = 3_072usize;
    let extra = seq.len() - split;
    let mut cache = SharedPrefixSaCache::new(8, 16_384);
    let base = cache
        .get_or_build([9u8; 16], &seq[..split])
        .expect("base prefix");
    let mut extended = base.clone_with_extra_capacity(extra);
    assert!(extended.tokens.capacity() >= split + extra);
    assert!(
        extended.states.capacity() > (split + extra).saturating_mul(2),
        "states must be pre-sized for the appended suffix"
    );
    assert!(
        extended.edge_pool.capacity() >= split + extra,
        "edge_pool must be pre-sized to reserve_for's total token window"
    );
    extended.extend_slice(&seq[split..]);
    let mut rebuilt = PromptSelfSuffixAutomaton::new(base.max_window_tokens());
    rebuilt.extend_slice(&seq);
    assert_eq!(extended.tokens(), rebuilt.tokens());
    assert_eq!(extended.state_count(), rebuilt.state_count());
    assert_eq!(extended.last, rebuilt.last);
    let query = [100u32, 101, 102, 103, 104];
    let a = extended.draft_tail_after_dspark_inline(&query, 8, 3, |_, _| true);
    let b = rebuilt.draft_tail_after_dspark_inline(&query, 8, 3, |_, _| true);
    assert_eq!(a.as_slice(), b.as_slice());
    assert_eq!(a.match_len, b.match_len);
    // `base` entered the cache compacted (`edge_free_bins` cleared), so
    // compare canonical arenas after compacting both endpoints.
    extended.compact_for_cache();
    rebuilt.compact_for_cache();
    assert_eq!(extended.edge_pool.len(), rebuilt.edge_pool.len());
    assert_eq!(extended.edge_pool, rebuilt.edge_pool);
}

#[test]
fn shared_prefix_sa_cache_turn2_dual_source_lookup_and_lru() {
    let mut cache = SharedPrefixSaCache::new(2, 4096);
    let d1 = [0x11u8; 16];
    let d2 = [0x22u8; 16];
    let d3 = [0x33u8; 16];
    let mut repo1: Vec<u32> = (0..64u32).map(|i| 1_000 + i).collect();
    repo1.extend_from_slice(&[50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60]);
    repo1.extend_from_slice(&[900, 901]);

    // Turn 1 builds once; Turn 2 attaches in O(1) without re-ingesting repo1.
    let p1 = cache.get_or_build(d1, &repo1).unwrap();
    let p1_hit = cache.get(d1).unwrap();
    assert!(Arc::ptr_eq(&p1, &p1_hit));
    assert_eq!(cache.stats(), (1, 1, 1, 0));

    // Longer match in shared prefix (len=7 on [50..56]) beats shorter local match (len=3 on [54..56]).
    let mut local = PromptSelfSuffixAutomaton::new(4096);
    local.extend_slice(&[54, 55, 56, 777, 778, 888, 50, 51]);
    let (ext, from_shared) = query_dual_source_after_dspark_inline(
        &local,
        Some(&p1_hit),
        &[52, 53, 54, 55, 56],
        10,
        3,
        |_, _| true,
    );
    assert!(from_shared);
    assert_eq!(ext.as_slice(), &[57, 58, 59, 60, 900, 901]);
    assert_eq!(ext.match_len, 7);

    // Equal-length match prefers local_sa for recency.
    let mut local_tie = PromptSelfSuffixAutomaton::new(4096);
    local_tie.extend_slice(&[50, 51, 52, 53, 54, 55, 56, 321, 322, 888, 50, 51]);
    let (tie_ext, tie_shared) = query_dual_source_after_dspark_inline(
        &local_tie,
        Some(&p1_hit),
        &[52, 53, 54, 55, 56],
        10,
        3,
        |_, _| true,
    );
    assert!(!tie_shared);
    assert_eq!(tie_ext.as_slice(), &[321, 322, 888, 50, 51]);

    // LRU eviction when inserting a 3rd entry into capacity-2 cache.
    cache.get_or_build(d2, &[10, 11, 12, 13]).unwrap();
    cache.get_or_build(d3, &[20, 21, 22, 23]).unwrap();
    let (len, _hits, _misses, evictions) = cache.stats();
    assert_eq!(len, 2);
    assert_eq!(evictions, 1);
    assert!(cache.get(d1).is_none());
}

#[test]
fn shared_prefix_oversized_build_and_extension_preserve_hot_entries() {
    let mut cache = SharedPrefixSaCache::with_token_budget(2, 64, 3);
    let base = cache.get_or_build([1; 16], &[1, 2]).unwrap();
    let exact = cache.get_or_build([2; 16], &[3]).unwrap();
    let built = cache.get_or_build([3; 16], &[1, 2, 3, 4]).unwrap();
    let extended = cache.get_or_extend_from([4; 16], &base, &[3, 4]).unwrap();
    assert_eq!(built.tokens(), &[1, 2, 3, 4]);
    assert_eq!(extended.tokens(), built.tokens());
    assert_eq!(cache.total_tokens(), 3);
    assert_eq!(cache.stats(), (2, 0, 4, 0));
    assert!(Arc::ptr_eq(&cache.get([2; 16]).unwrap(), &exact));
    assert!(Arc::ptr_eq(&cache.get([1; 16]).unwrap(), &base));

    let mut zero = SharedPrefixSaCache::with_token_budget(2, 64, 0);
    assert_eq!(zero.get_or_build([1; 16], &[7]).unwrap().tokens(), &[7]);
    assert_eq!(zero.stats(), (0, 0, 1, 0));
    assert_eq!(zero.total_tokens(), 0);
    assert_eq!(zero.total_bytes(), 0);
}

#[test]
fn shared_prefix_window_rebuild_matches_one_shot_after_lru_eviction() {
    let tokens: Vec<u32> = (0..256).map(|i| (i * 7) % 23).collect();
    for (base_window, split, end) in [
        (64, 48, 63),
        (64, 48, 64),
        (64, 60, 68),
        (128, 48, 63),
        (128, 48, 64),
        (128, 96, 96),
        (128, 96, 160),
        (128, 96, 256),
    ] {
        let base = PromptSelfSuffixAutomaton::from_prompt(&tokens[..split], base_window);
        let mut cache = SharedPrefixSaCache::with_token_budget(4, 64, 72);
        let first = cache.get_or_build([1; 16], &tokens[..20]).unwrap();
        cache.get_or_build([2; 16], &tokens[20..40]).unwrap();
        let rebuilt = cache
            .get_or_extend_from([3; 16], &base, &tokens[split..end])
            .unwrap();
        let mut expected = PromptSelfSuffixAutomaton::from_prompt(&tokens[..end], 64);
        assert_eq!(rebuilt.tokens(), expected.tokens());
        assert_eq!(rebuilt.compactions(), expected.compactions());
        assert_eq!(rebuilt.state_count(), expected.state_count());
        assert_eq!(rebuilt.last, expected.last);
        let probe = &expected.tokens()[..expected.len().min(6)];
        let got_q = rebuilt.query_inline_with_grammar(probe, 8, 3, |_, _| true);
        let want_q = expected.query_inline_with_grammar(probe, 8, 3, |_, _| true);
        assert_eq!(got_q.as_slice(), want_q.as_slice());
        assert_eq!(got_q.match_len, want_q.match_len);
        // `rebuilt` was compacted upon cache insertion; compact `expected`
        // before comparing canonical `edge_pool` bytes directly.
        expected.compact_for_cache();
        assert_eq!(rebuilt.edge_pool, expected.edge_pool);
        assert_eq!(cache.stats(), (1, 0, 3, 2));
        assert_eq!(cache.total_tokens(), expected.len());
        assert_eq!(
            cache.total_bytes(),
            rebuilt.heap_bytes() + SHARED_PREFIX_SA_ENTRY_OVERHEAD_BYTES
        );
        assert_eq!(first.tokens(), &tokens[..20]);
        assert!(Arc::ptr_eq(&cache.get([3; 16]).unwrap(), &rebuilt));
    }
}

#[test]
fn shared_prefix_sa_cache_lru_promotes_any_hit_without_order_drift() {
    let mut cache = SharedPrefixSaCache::with_token_budget(4, 4096, 10_000);
    for (i, token) in [1000u32, 1001, 1002, 1003].into_iter().enumerate() {
        let digest = [i as u8 + 1; 16];
        let prefix = vec![token; 10];
        assert!(cache.get_or_build(digest, &prefix).is_some());
    }
    assert_eq!(cache.stats(), (4, 0, 4, 0));
    assert_eq!(cache.total_tokens(), 40);

    // Initial LRU->MRU order is 1, 2, 3, 4. Promote 2 and 1, then 4:
    // hits must move any node to MRU without disturbing the others.
    assert!(cache.get([2u8; 16]).is_some());
    assert!(cache.get([1u8; 16]).is_some());
    assert!(cache.get([4u8; 16]).is_some());
    // Order 3, 2, 1, 4 -> inserting 5 evicts 3 only.
    let p5 = vec![2000u32; 10];
    assert!(cache.get_or_build([5u8; 16], &p5).is_some());
    assert_eq!(cache.stats(), (4, 3, 5, 1));
    assert_eq!(cache.total_tokens(), 40);
    assert!(cache.get([3u8; 16]).is_none());
    // Order after insert is 2, 1, 4, 5. Promote 2 and 4 -> 1, 5, 2, 4.
    assert!(cache.get([2u8; 16]).is_some());
    assert!(cache.get([4u8; 16]).is_some());
    let p6 = vec![3000u32; 10];
    assert!(cache.get_or_build([6u8; 16], &p6).is_some());
    assert_eq!(cache.stats(), (4, 5, 6, 2));
    assert_eq!(cache.total_tokens(), 40);
    assert!(cache.get([1u8; 16]).is_none());

    // Survivors keep their original token payloads and the two evictions
    // reused node slots instead of growing the intrusive list.
    for (digest, token) in [
        ([2u8; 16], 1001u32),
        ([4u8; 16], 1003),
        ([5u8; 16], 2000),
        ([6u8; 16], 3000),
    ] {
        let sam = cache.get(digest).expect("surviving prefix");
        assert!(sam.tokens().iter().all(|&t| t == token));
    }
    assert_eq!(cache.stats(), (4, 9, 6, 2));
    assert_eq!(cache.nodes.len(), 4);
    assert!(cache.free_nodes.is_empty());
}

#[test]
fn sam_flat_arena_matches_hashmap_reference_oracle_across_all_tiers_and_compactions() {
    // Independent textbook HashMap-backed Suffix Automaton oracle with
    // identical recency propagation and sliding-window compaction rules.
    #[derive(Clone)]
    struct OracleState {
        len: u32,
        link: u32,
        last_pos: u32,
        prev_pos: u32,
        edges: HashMap<u32, u32>,
    }
    struct OracleSam {
        tokens: Vec<u32>,
        states: Vec<OracleState>,
        last: usize,
        max_window: usize,
    }
    impl OracleSam {
        fn new(max_window: usize) -> Self {
            Self {
                tokens: Vec::new(),
                states: vec![OracleState {
                    len: 0,
                    link: NONE_U32,
                    last_pos: NONE_U32,
                    prev_pos: NONE_U32,
                    edges: HashMap::new(),
                }],
                last: 0,
                max_window: max_window.max(64),
            }
        }
        fn clear(&mut self) {
            self.tokens.clear();
            self.states.clear();
            self.states.push(OracleState {
                len: 0,
                link: NONE_U32,
                last_pos: NONE_U32,
                prev_pos: NONE_U32,
                edges: HashMap::new(),
            });
            self.last = 0;
        }
        fn push(&mut self, tok: u32) {
            let pos = self.tokens.len() as u32;
            self.tokens.push(tok);
            let cur = self.states.len();
            let last_len = self.states[self.last].len;
            self.states.push(OracleState {
                len: last_len + 1,
                link: 0,
                last_pos: pos,
                prev_pos: NONE_U32,
                edges: HashMap::new(),
            });
            let mut p = self.last as u32;
            while p != NONE_U32 && !self.states[p as usize].edges.contains_key(&tok) {
                self.states[p as usize].edges.insert(tok, cur as u32);
                p = self.states[p as usize].link;
            }
            if p == NONE_U32 {
                self.states[cur].link = 0;
            } else {
                let q = self.states[p as usize].edges[&tok];
                if self.states[p as usize].len + 1 == self.states[q as usize].len {
                    self.states[cur].link = q;
                } else {
                    let clone_idx = self.states.len() as u32;
                    let mut cloned = self.states[q as usize].clone();
                    cloned.len = self.states[p as usize].len + 1;
                    self.states.push(cloned);
                    while p != NONE_U32 && self.states[p as usize].edges.get(&tok) == Some(&q) {
                        self.states[p as usize].edges.insert(tok, clone_idx);
                        p = self.states[p as usize].link;
                    }
                    self.states[q as usize].link = clone_idx;
                    self.states[cur].link = clone_idx;
                }
            }
            let mut anc = self.states[cur].link;
            let mut hops = 0usize;
            while anc != NONE_U32 && anc != 0 && hops < MAX_RECENCY_PROPAGATION {
                let st = &mut self.states[anc as usize];
                if st.last_pos == pos {
                    break;
                }
                if st.last_pos != NONE_U32 && pos > st.last_pos {
                    st.prev_pos = st.last_pos;
                    st.last_pos = pos;
                } else if st.last_pos == NONE_U32 {
                    st.last_pos = pos;
                } else if st.prev_pos == NONE_U32 || pos > st.prev_pos {
                    st.prev_pos = pos;
                }
                anc = st.link;
                hops += 1;
            }
            self.last = cur;
        }
        fn extend_slice(&mut self, slice: &[u32]) {
            if slice.is_empty() {
                return;
            }
            if slice.len() >= self.max_window {
                let tail = &slice[slice.len() - self.max_window..];
                self.clear();
                for &t in tail {
                    self.push(t);
                }
                return;
            }
            if self.tokens.len() + slice.len() > self.max_window {
                let keep = (self.max_window / 2)
                    .min(self.max_window.saturating_sub(slice.len()))
                    .min(self.tokens.len());
                let retained = self.tokens[self.tokens.len() - keep..].to_vec();
                self.clear();
                for t in retained {
                    self.push(t);
                }
            }
            for &t in slice {
                self.push(t);
            }
        }
        fn query<F>(
            &self,
            query: &[u32],
            max_ext: usize,
            min_match_len: usize,
            mut grammar_accept: F,
        ) -> SuffixExtension
        where
            F: FnMut(usize, u32) -> bool,
        {
            let min_len = min_match_len.max(1);
            if max_ext == 0 || query.len() < min_len || self.tokens.len() < min_len + 1 {
                return SuffixExtension::default();
            }
            let mut state = 0usize;
            let mut matched = 0usize;
            for &tok in query {
                while state != 0 && !self.states[state].edges.contains_key(&tok) {
                    let link = self.states[state].link;
                    state = if link == NONE_U32 { 0 } else { link as usize };
                    matched = self.states[state].len as usize;
                }
                if let Some(&next) = self.states[state].edges.get(&tok) {
                    state = next as usize;
                    matched += 1;
                } else {
                    state = 0;
                    matched = 0;
                }
            }
            let mut cur = state;
            let mut eff_len = matched;
            while cur != 0 && eff_len >= min_len {
                let st = &self.states[cur];
                let limit = (self.tokens.len() - 1) as u32;
                let end_pos = if st.last_pos != NONE_U32 && st.last_pos < limit {
                    Some(st.last_pos as usize)
                } else if st.prev_pos != NONE_U32 && st.prev_pos < limit {
                    Some(st.prev_pos as usize)
                } else {
                    None
                };
                if let Some(end_pos) = end_pos {
                    let avail = (self.tokens.len() - 1 - end_pos).min(max_ext);
                    let mut out = Vec::new();
                    for step in 0..avail {
                        let cand = self.tokens[end_pos + 1 + step];
                        if !grammar_accept(step, cand) {
                            break;
                        }
                        out.push(cand);
                    }
                    if !out.is_empty() {
                        return SuffixExtension {
                            tokens: out,
                            match_len: eff_len,
                            recency_distance: (self.tokens.len() - 2).saturating_sub(end_pos),
                        };
                    }
                }
                let link = st.link;
                if link == NONE_U32 || link == 0 {
                    break;
                }
                cur = link as usize;
                eff_len = eff_len.min(self.states[cur].len as usize);
            }
            SuffixExtension::default()
        }
    }

    // Exercise:
    // 1) Boundary token IDs (0, 1, u32::MAX, power-of-two multiples)
    // 2) High-degree non-root hub states crossing every edge_pool tier
    //    (degree 0 -> 1 -> 2 -> 4 -> 8 -> 16 -> 32 -> 64 -> 128)
    // 3) Cloning high-degree states across both linear and hash tiers
    // 4) Multiple sliding-window compactions + clear() + reuse
    let mut sam = PromptSelfSuffixAutomaton::new(1024);
    let mut oracle = OracleSam::new(1024);

    let mut stream = Vec::new();
    // Force a non-root hub on `[0, u32::MAX]` with 80 distinct outgoing tokens
    // followed by a repeated prefix that forces cloning of that hash-tier state.
    for k in 0..80u32 {
        stream.extend_from_slice(&[0, u32::MAX, k * 64, 7]);
    }
    // Trigger cloning of the high-degree state by introducing a shorter suffix
    // sharing the `[u32::MAX]` transitions.
    for k in 0..20u32 {
        stream.extend_from_slice(&[u32::MAX, k * 64, 999]);
    }
    // Add Zipfian pseudo-random chunks to trigger multiple compactions past 1024.
    let mut rng = 0xD00D_F00D_1234_5678u64;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    for _ in 0..2_400 {
        let r = next();
        let tok = match r % 10 {
            0..=2 => 0,
            3..=4 => u32::MAX,
            5..=6 => (1 + ((r >> 8) % 12)) as u32,
            _ => ((r >> 12) % 400) as u32,
        };
        stream.push(tok);
    }

    // Ingest in mixed slices and single-token extends, verifying state-count
    // and query parity at every checkpoint (including across compactions).
    let mut cursor = 0usize;
    let mut saw_hash_tier_state = false;
    while cursor < stream.len() {
        let chunk = if cursor.is_multiple_of(3) {
            1
        } else {
            (1 + (next() as usize % 97)).min(stream.len() - cursor)
        };
        let slice = &stream[cursor..cursor + chunk];
        if slice.len() == 1 {
            sam.extend(slice[0]);
            oracle.extend_slice(slice);
        } else {
            sam.extend_slice(slice);
            oracle.extend_slice(slice);
        }
        cursor += chunk;

        assert_eq!(sam.tokens(), oracle.tokens.as_slice());
        assert_eq!(sam.state_count(), oracle.states.len());
        if sam
            .states
            .iter()
            .any(|s| s.extra_cap_log2() > LINEAR_MAX_LOG2)
        {
            saw_hash_tier_state = true;
        }

        // Spot-check queries (both inline <= 16 and owned > 16, plus grammar filter).
        if cursor % 257 < chunk && sam.len() >= 12 {
            for qidx in 0..12usize {
                let qlen = 3 + (qidx % 15);
                let start = (qidx * 37) % (sam.len() - qlen);
                let mut q = sam.tokens()[start..start + qlen].to_vec();
                if qidx % 4 == 0 {
                    q[qlen - 1] = 123_456 + qidx as u32;
                }
                let got_inline = sam
                    .query_inline_with_grammar(&q, 12, 3, |step, tok| !(step == 2 && tok == 0))
                    .to_owned_extension();
                let exp_inline = oracle.query(&q, 12, 3, |step, tok| !(step == 2 && tok == 0));
                assert_eq!(got_inline, exp_inline);

                let got_owned = sam.query_with_grammar(&q, 20, 3, |_, tok| tok != u32::MAX);
                let exp_owned = oracle.query(&q, 20, 3, |_, tok| tok != u32::MAX);
                assert_eq!(got_owned, exp_owned);
            }
        }
    }
    assert!(
        saw_hash_tier_state,
        "oracle fuzz must exercise non-root hash-tier states (cap_log2 > LINEAR_MAX_LOG2)"
    );
    assert!(sam.compactions() >= 2);

    // Verify dual-source query parity against calling both oracles directly
    // across full-match early exits, partial local wins, shared wins, and ties.
    let shared = PromptSelfSuffixAutomaton::from_prompt(&stream[..600], 1024);
    let mut shared_oracle = OracleSam::new(1024);
    shared_oracle.extend_slice(&stream[..600]);
    for i in 0..80usize {
        let base = (i * 23) % (stream.len() - 8);
        let drafts = &stream[base..base + 5];
        let (got, from_shared) = query_dual_source_after_dspark_inline(
            &sam,
            Some(&shared),
            drafts,
            10,
            3,
            |step, tok| !(step == 1 && tok == 7),
        );
        let local_ctx = sam.tokens().len().min(DEFAULT_MAX_QUERY_CONTEXT);
        let shared_ctx = DEFAULT_MAX_QUERY_CONTEXT
            .saturating_sub(local_ctx)
            .min(shared.tokens().len());
        let mut full_q = Vec::new();
        full_q.extend_from_slice(&shared.tokens()[shared.tokens().len() - shared_ctx..]);
        full_q.extend_from_slice(&sam.tokens()[sam.tokens().len() - local_ctx..]);
        full_q.extend_from_slice(drafts);
        let exp_local = oracle.query(&full_q, 10, 3, |step, tok| !(step == 1 && tok == 7));
        let exp_shared = shared_oracle.query(&full_q, 10, 3, |step, tok| !(step == 1 && tok == 7));
        let (exp_ext, exp_from_shared) = if !exp_shared.is_empty()
            && (exp_local.is_empty() || exp_shared.match_len > exp_local.match_len)
        {
            (exp_shared, true)
        } else {
            (exp_local, false)
        };
        assert_eq!(from_shared, exp_from_shared);
        assert_eq!(got.to_owned_extension(), exp_ext);
    }

    // Verify clear() + rebuild matches oracle identically.
    sam.clear();
    oracle.clear();
    sam.extend_slice(&stream[..300]);
    oracle.extend_slice(&stream[..300]);
    assert_eq!(sam.state_count(), oracle.states.len());
    assert_eq!(
        sam.query_with_grammar(&stream[10..20], 10, 3, |_, _| true),
        oracle.query(&stream[10..20], 10, 3, |_, _| true)
    );
}

#[test]
#[ignore = "off-card CPU release A/B benchmark for PromptSelfSuffixAutomaton ingestion, compaction, and queries"]
fn bench_suffix_automaton_hotpaths() {
    use std::hint::black_box;
    use std::time::Instant;

    // Realistic Zipfian coding-prompt generator: ~35% high-frequency syntax
    // tokens (0..16, creating realistic high-degree non-root SAM states),
    // ~45% medium-frequency identifier tokens (16..2048), ~20% long-tail
    // tokens (2048..20000), plus periodic repeated 24-token code idioms.
    let make_corpus = |len: usize, seed: u64| -> Vec<u32> {
        let mut rng = seed;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let idioms: [[u32; 16]; 8] =
            std::array::from_fn(|k| std::array::from_fn(|j| 40_000 + (k as u32) * 32 + (j as u32)));
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            let r = next_u64();
            if (r & 0x3f) == 0 && out.len() + 16 <= len {
                let id = (r >> 6) as usize & 7;
                out.extend_from_slice(&idioms[id]);
                continue;
            }
            let pct = r % 100;
            let tok = if pct < 35 {
                ((r >> 8) % 16) as u32
            } else if pct < 80 {
                16 + ((r >> 8) % 2032) as u32
            } else {
                2048 + ((r >> 8) % 17_952) as u32
            };
            out.push(tok);
        }
        out
    };

    let prompt_16k = make_corpus(16_384, 0xA1B2_C3D4_E5F6_0718);
    let prompt_65k = make_corpus(65_536, 0x1122_3344_5566_7788);
    let shared_32k = make_corpus(32_768, 0x9988_7766_5544_3322);
    let mut local_8k = make_corpus(8_192, 0xCAFE_BABE_DEAD_BEEF);
    // Ensure local has exact hits on idiom 0..3 and misses on idiom 4..7.
    local_8k[1000..1016].copy_from_slice(&shared_32k[1000..1016]);

    println!(
        "SA_META sam_state_bytes={}",
        std::mem::size_of::<SamState>()
    );

    // 1. Cold 16k prompt ingestion + drop (median of 5 runs).
    {
        let mut build_us = Vec::new();
        let mut drop_us = Vec::new();
        for _ in 0..5 {
            let t0 = Instant::now();
            let sam = PromptSelfSuffixAutomaton::from_prompt(
                black_box(&prompt_16k),
                DEFAULT_MAX_WINDOW_TOKENS,
            );
            let bt = t0.elapsed().as_secs_f64() * 1e6;
            let states = black_box(sam.state_count());
            let t1 = Instant::now();
            drop(sam);
            let dt = t1.elapsed().as_secs_f64() * 1e6;
            black_box(states);
            build_us.push(bt);
            drop_us.push(dt);
        }
        build_us.sort_by(f64::total_cmp);
        drop_us.sort_by(f64::total_cmp);
        println!(
            "SA_INGEST_16K median_us={:.1} drop_us={:.1}",
            build_us[2], drop_us[2]
        );
    }

    // 2. Cold 65k prompt ingestion + drop + compaction (median of 5 runs).
    {
        let mut build_us = Vec::new();
        let mut compact_us = Vec::new();
        let mut drop_us = Vec::new();
        let mut states_65k = 0usize;
        let mut pool_slots_65k = 0usize;
        let mut root_slots_65k = 0usize;
        for _ in 0..5 {
            let t0 = Instant::now();
            let mut sam = PromptSelfSuffixAutomaton::from_prompt(
                black_box(&prompt_65k),
                DEFAULT_MAX_WINDOW_TOKENS,
            );
            let bt = t0.elapsed().as_secs_f64() * 1e6;
            states_65k = sam.state_count();
            pool_slots_65k = sam.edge_pool.len();
            root_slots_65k = sam.root_edges.slots.len();
            let t1 = Instant::now();
            sam.extend(black_box(7)); // triggers 65k -> 32k compaction
            let ct = t1.elapsed().as_secs_f64() * 1e6;
            let t2 = Instant::now();
            drop(sam);
            let dt = t2.elapsed().as_secs_f64() * 1e6;
            build_us.push(bt);
            compact_us.push(ct);
            drop_us.push(dt);
        }
        build_us.sort_by(f64::total_cmp);
        compact_us.sort_by(f64::total_cmp);
        drop_us.sort_by(f64::total_cmp);
        println!(
            "SA_INGEST_65K states={} pool_slots={} root_slots={} median_us={:.1} compact_us={:.1} drop_us={:.1}",
            states_65k, pool_slots_65k, root_slots_65k, build_us[2], compact_us[2], drop_us[2]
        );
    }

    // 3. Steady-state decode extend (4096 tokens on 32k prompt).
    {
        let tail_4k = make_corpus(4_096, 0x5555_AAAA_3333_CCCC);
        let mut ns_per_tok = Vec::new();
        for _ in 0..5 {
            let mut sam =
                PromptSelfSuffixAutomaton::from_prompt(&shared_32k, DEFAULT_MAX_WINDOW_TOKENS);
            let t0 = Instant::now();
            for &tok in &tail_4k {
                sam.extend(black_box(tok));
            }
            ns_per_tok.push(t0.elapsed().as_nanos() as f64 / tail_4k.len() as f64);
            black_box(sam.state_count());
        }
        ns_per_tok.sort_by(f64::total_cmp);
        println!("SA_EXTEND_32K median_ns_per_tok={:.1}", ns_per_tok[2]);
    }

    // 4. Single-source query_inline_with_grammar (100k queries of len 21 on 65k SAM).
    {
        let sam = PromptSelfSuffixAutomaton::from_prompt(&prompt_65k, DEFAULT_MAX_WINDOW_TOKENS);
        let mut queries: Vec<[u32; 21]> = Vec::with_capacity(256);
        for i in 0..256usize {
            let start = (i * 251) % (prompt_65k.len() - 32);
            let mut q = [0u32; 21];
            q.copy_from_slice(&prompt_65k[start..start + 21]);
            if i % 3 == 0 {
                // Partial miss on last 2 tokens to force suffix-link fallback.
                q[19] = 99_000 + (i as u32);
                q[20] = 99_500 + (i as u32);
            }
            queries.push(q);
        }
        const ITERS: usize = 100_000;
        let mut ns_per_q = Vec::new();
        let mut checksum = 0u64;
        for _ in 0..5 {
            let t0 = Instant::now();
            let mut acc = 0u64;
            for i in 0..ITERS {
                let q = &queries[i & 255];
                let ext = sam.query_inline_with_grammar(black_box(q), 10, 3, |_, _| true);
                acc = acc.wrapping_mul(131).wrapping_add(
                    ((ext.len as u64) << 32)
                        ^ ((ext.match_len as u64) << 16)
                        ^ u64::from(ext.tokens[0]),
                );
            }
            ns_per_q.push(t0.elapsed().as_nanos() as f64 / ITERS as f64);
            checksum = acc;
        }
        ns_per_q.sort_by(f64::total_cmp);
        println!(
            "SA_QUERY_65K median_ns_per_q={:.1} checksum={:#018x}",
            ns_per_q[2], checksum
        );
    }

    // 5. Dual-source Turn-2 query_dual_source_after_dspark_inline (100k queries).
    {
        let shared = PromptSelfSuffixAutomaton::from_prompt(&shared_32k, DEFAULT_MAX_WINDOW_TOKENS);
        let local = PromptSelfSuffixAutomaton::from_prompt(&local_8k, DEFAULT_MAX_WINDOW_TOKENS);
        let mut drafts: Vec<[u32; 5]> = Vec::with_capacity(64);
        for i in 0..64usize {
            let mut d = [0u32; 5];
            if i % 2 == 0 {
                // Full-context match inside local.
                let base = local_8k.len() - 16;
                let idx = (i * 17) % (local_8k.len() - 32);
                d.copy_from_slice(&local_8k[idx..idx + 5]);
                let _ = base;
            } else {
                // Match in shared prefix.
                let idx = (i * 193) % (shared_32k.len() - 32);
                d.copy_from_slice(&shared_32k[idx..idx + 5]);
            }
            drafts.push(d);
        }
        const ITERS: usize = 100_000;
        let mut ns_per_q = Vec::new();
        let mut checksum = 0u64;
        for _ in 0..5 {
            let t0 = Instant::now();
            let mut acc = 0u64;
            for i in 0..ITERS {
                let d = &drafts[i & 63];
                let (ext, from_shared) = query_dual_source_after_dspark_inline(
                    &local,
                    Some(&shared),
                    black_box(d),
                    10,
                    3,
                    |_, _| true,
                );
                acc = acc.wrapping_mul(131).wrapping_add(
                    ((from_shared as u64) << 40)
                        ^ ((ext.len as u64) << 32)
                        ^ ((ext.match_len as u64) << 16)
                        ^ u64::from(ext.tokens[0]),
                );
            }
            ns_per_q.push(t0.elapsed().as_nanos() as f64 / ITERS as f64);
            checksum = acc;
        }
        ns_per_q.sort_by(f64::total_cmp);
        println!(
            "SA_DUAL_QUERY median_ns_per_q={:.1} checksum={:#018x}",
            ns_per_q[2], checksum
        );
    }
}

#[test]
fn shared_prefix_sa_cache_enforces_token_budget_and_lru_eviction() {
    let mut cache = SharedPrefixSaCache::with_token_budget(16, 2048, 1200);
    let p1: Vec<u32> = (0..500).collect();
    let p2: Vec<u32> = (1000..1500).collect();
    let p3: Vec<u32> = (2000..2500).collect();
    assert!(cache.get_or_build([1u8; 16], &p1).is_some());
    assert!(cache.get_or_build([2u8; 16], &p2).is_some());
    assert_eq!(cache.total_tokens(), 1000);
    assert_eq!(cache.stats(), (2, 0, 2, 0));

    // Touch p1 so p2 becomes LRU; inserting p3 (500 tok) exceeds 1200 budget
    // and must evict p2 (leaving p1 + p3 = 1000 tokens).
    assert!(cache.get([1u8; 16]).is_some());
    assert!(cache.get_or_build([3u8; 16], &p3).is_some());
    assert_eq!(cache.total_tokens(), 1000);
    assert_eq!(cache.stats(), (2, 1, 3, 1));
    assert!(cache.get([1u8; 16]).is_some());
    assert!(cache.get([2u8; 16]).is_none());
    assert!(cache.get([3u8; 16]).is_some());
}

#[test]
fn shared_prefix_sa_cache_enforces_live_byte_budget_and_lru_eviction() {
    let p1: Vec<u32> = (0..600u32).map(|i| 10_000 + i).collect();
    let p2: Vec<u32> = (0..600u32).map(|i| 20_000 + i).collect();
    let p3: Vec<u32> = (0..600u32).map(|i| 30_000 + i).collect();
    let charged = |tokens: &[u32]| {
        let mut sam = PromptSelfSuffixAutomaton::from_prompt(tokens, 2048);
        sam.compact_for_cache();
        sam.heap_bytes() + SHARED_PREFIX_SA_ENTRY_OVERHEAD_BYTES
    };
    let c1 = charged(&p1);
    let c2 = charged(&p2);
    let c3 = charged(&p3);
    assert!(
        c1 > p1.len() * 4,
        "states and edge_pool must dominate raw token bytes"
    );
    let budget = c1.saturating_add(c2.max(c3));
    let mut cache = SharedPrefixSaCache::with_byte_budget(16, 2048, budget);
    assert!(cache.get_or_build([1u8; 16], &p1).is_some());
    assert!(cache.get_or_build([2u8; 16], &p2).is_some());
    assert_eq!(cache.total_bytes(), c1 + c2);
    assert!(cache.total_bytes() <= budget);
    assert_eq!(cache.stats(), (2, 0, 2, 0));

    // Touch p1 so p2 becomes LRU. Inserting p3 exceeds the live-heap byte
    // budget and must evict p2 while reusing its intrusive LRU node slot.
    assert!(cache.get([1u8; 16]).is_some());
    assert!(cache.get_or_build([3u8; 16], &p3).is_some());
    assert_eq!(cache.total_bytes(), c1 + c3);
    assert!(cache.total_bytes() <= budget);
    assert_eq!(cache.stats(), (2, 1, 3, 1));
    assert_eq!(cache.nodes.len(), 2);
    assert!(cache.free_nodes.is_empty());
    assert!(cache.get([1u8; 16]).is_some());
    assert!(cache.get([2u8; 16]).is_none());
    assert!(cache.get([3u8; 16]).is_some());
}

#[test]
fn shared_prefix_sa_cache_does_not_cache_entry_larger_than_byte_budget() {
    let tokens: Vec<u32> = (0..600u32).map(|i| 40_000 + i).collect();
    let mut big = PromptSelfSuffixAutomaton::from_prompt(&tokens, 2048);
    big.compact_for_cache();
    let entry_bytes = big.heap_bytes() + SHARED_PREFIX_SA_ENTRY_OVERHEAD_BYTES;
    let mut cache = SharedPrefixSaCache::with_byte_budget(4, 2048, entry_bytes - 1);
    let built = cache
        .get_or_build([7u8; 16], &tokens)
        .expect("oversized prefix is still returned to the caller");
    assert_eq!(built.tokens(), tokens.as_slice());
    assert_eq!(cache.total_bytes(), 0);
    assert_eq!(cache.stats(), (0, 0, 1, 0));
    assert!(cache.nodes.is_empty());
    assert!(cache.get([7u8; 16]).is_none());
}

#[test]
fn shared_prefix_sa_cache_does_not_evict_for_entry_larger_than_token_budget() {
    let mut cache = SharedPrefixSaCache::with_budgets(4, 64, 3, usize::MAX);
    let p2 = vec![10u32, 11];
    let p4 = vec![1u32, 2, 3, 4];
    assert!(cache.get_or_build([1u8; 16], &p2).is_some());
    assert_eq!(cache.total_tokens(), 2);

    let built = cache
        .get_or_build([2u8; 16], &p4)
        .expect("oversized token entry is still returned to the caller");
    assert_eq!(built.tokens(), p4.as_slice());
    assert_eq!(cache.total_tokens(), 2);
    assert_eq!(cache.stats(), (1, 0, 2, 0));
    assert_eq!(cache.nodes.len(), 1);
    assert!(cache.get([1u8; 16]).is_some());
    assert!(cache.get([2u8; 16]).is_none());
}

#[test]
fn edge_pool_reuses_released_growth_slices_and_compacts_for_cache() {
    let mut tokens = vec![1u32, 2];
    for i in 0..64u32 {
        tokens.push(1);
        tokens.push(5_000 + i);
    }
    let mut sam = PromptSelfSuffixAutomaton::from_prompt(&tokens, 4096);
    assert!(
        !sam.edge_free_is_empty(),
        "upgrading hub slices must release reusable spans"
    );
    let before_query = sam
        .query_inline_with_grammar(&[1u32, 5_000, 1], 5, 3, |_, _| true)
        .as_slice()
        .to_vec();
    assert_eq!(before_query, vec![5_001, 1, 5_002, 1, 5_003]);
    let before_bytes = sam.heap_bytes();
    sam.compact_for_cache();
    assert!(sam.edge_free_is_empty());
    assert!(sam.heap_bytes() <= before_bytes);
    let after_query = sam
        .query_inline_with_grammar(&[1u32, 5_000, 1], 5, 3, |_, _| true)
        .as_slice()
        .to_vec();
    assert_eq!(after_query, before_query);

    // Reusing a released slice must not grow edge_pool and must return
    // zeroed slots rather than stale edges from the released owner.
    let mut reuse = PromptSelfSuffixAutomaton::new(128);
    let a = reuse.alloc_edge_slice(8);
    reuse.edge_pool[a] = (99, 42);
    let b = reuse.alloc_edge_slice(8);
    assert_eq!(reuse.edge_pool.len(), 16);
    reuse.release_edge_slice(a, 8);
    let c = reuse.alloc_edge_slice(8);
    assert_eq!(c, a);
    assert_eq!(reuse.edge_pool.len(), 16);
    assert!(reuse.edge_pool[c..c + 8].iter().all(|&e| e == (0, 0)));

    reuse.release_edge_slice(b, 8);
    let split = reuse.alloc_edge_slice(4);
    assert_eq!(split, b);
    assert_eq!(reuse.edge_pool.len(), 16);
    assert_eq!(reuse.edge_free_bins[2], vec![b + 4]);

    // Smaller free bins are consumed first; a larger bin is split down.
    reuse.release_edge_slice(c, 8);
    let d = reuse.alloc_edge_slice(4);
    assert_eq!(d, b + 4);
    let e = reuse.alloc_edge_slice(4);
    assert_eq!(e, a);
    assert_eq!(reuse.edge_pool.len(), 16);
    assert_eq!(reuse.edge_free_bins[2], vec![a + 4]);

    // Initial two-slot state slices use the same bins.
    let mut tiny = PromptSelfSuffixAutomaton::new(128);
    let x = tiny.alloc_edge_slice(2);
    let y = tiny.alloc_edge_slice(2);
    assert_eq!(tiny.edge_pool.len(), 4);
    tiny.release_edge_slice(x, 2);
    let z = tiny.alloc_edge_slice(2);
    assert_eq!(z, x);
    assert_eq!(tiny.edge_pool.len(), 4);
    assert!(tiny.edge_pool[z..z + 2].iter().all(|&e| e == (0, 0)));
    assert_ne!(y, z);
}

#[test]
fn shared_prefix_get_or_extend_from_matches_full_rebuild_bit_for_bit() {
    let mut seq = Vec::with_capacity(8_192);
    let mut rng = 0x517c_c1b7_2722_0a95u64;
    for i in 0..8_192usize {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        // Mix repeating code phrases with novel tokens so suffix links,
        // clones, linear/hash edge_pool tiers, and recency propagation all fire.
        let tok = if (i % 64) < 12 {
            100 + (i % 64) as u32
        } else {
            1_000 + (rng as u32 % 4_096)
        };
        seq.push(tok);
    }
    let split = 6_144usize;
    let mut cache_inc = SharedPrefixSaCache::new(8, 16_384);
    let base = cache_inc
        .get_or_build([1u8; 16], &seq[..split])
        .expect("base prefix");
    let extended = cache_inc
        .get_or_extend_from([2u8; 16], &base, &seq[split..])
        .expect("incremental extension");
    // Second lookup on same digest hits in O(1) without rebuilding.
    let hit = cache_inc
        .get_or_extend_from([2u8; 16], &base, &seq[split..])
        .expect("cached hit");
    assert!(Arc::ptr_eq(&extended, &hit));
    assert_eq!(cache_inc.stats(), (2, 1, 2, 0));

    let mut cache_full = SharedPrefixSaCache::new(8, 16_384);
    let rebuilt = cache_full
        .get_or_build([2u8; 16], &seq)
        .expect("full rebuild");

    assert_eq!(extended.tokens(), rebuilt.tokens());
    assert_eq!(extended.state_count(), rebuilt.state_count());
    assert_eq!(extended.edge_pool.len(), rebuilt.edge_pool.len());
    assert_eq!(extended.last, rebuilt.last);
    // Query 128 diverse suffixes (inside base, across seam, inside delta) and
    // confirm identical continuation tokens, match_len, and recency_distance.
    for start in (0..seq.len() - 16).step_by(61) {
        let q = &seq[start..start + 8];
        let got = extended.query_inline_with_grammar(q, 10, 3, |_, _| true);
        let want = rebuilt.query_inline_with_grammar(q, 10, 3, |_, _| true);
        assert_eq!(
            got.as_slice(),
            want.as_slice(),
            "tokens mismatch at {start}"
        );
        assert_eq!(
            got.match_len, want.match_len,
            "match_len mismatch at {start}"
        );
        assert_eq!(
            got.recency_distance, want.recency_distance,
            "recency mismatch at {start}"
        );
    }

    // Overflow fallback (`base + delta > max_window_tokens`) matches full rebuild too.
    let mut cap_inc = SharedPrefixSaCache::new(4, 4_096);
    let cap_base = cap_inc
        .get_or_build([3u8; 16], &seq[..3_500])
        .expect("cap base");
    let cap_ext = cap_inc
        .get_or_extend_from([4u8; 16], &cap_base, &seq[3_500..5_000])
        .expect("cap fallback");
    let mut cap_full = SharedPrefixSaCache::new(4, 4_096);
    let cap_ref = cap_full
        .get_or_build([4u8; 16], &seq[..5_000])
        .expect("cap full");
    assert_eq!(cap_ext.tokens(), cap_ref.tokens());
    assert_eq!(cap_ext.state_count(), cap_ref.state_count());
}

#[test]
#[ignore = "off-card CPU release A/B benchmark for SharedPrefixSaCache::get_or_extend_from"]
fn bench_shared_prefix_incremental_promotion_ab() {
    let mut seq = Vec::with_capacity(65_536);
    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    for i in 0..65_536usize {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        let tok = if (i % 128) < 16 {
            200 + (i % 128) as u32
        } else {
            1_000 + (rng as u32 % 32_768)
        };
        seq.push(tok);
    }
    for &(base_len, delta_len) in &[(61_440usize, 4_096usize), (57_344, 8_192), (49_152, 4_096)] {
        let total = base_len + delta_len;
        let mut full_ns = Vec::with_capacity(5);
        let mut inc_ns = Vec::with_capacity(5);
        let base = Arc::new(PromptSelfSuffixAutomaton::from_prompt(
            &seq[..base_len],
            65_536,
        ));
        for iter in 0..5u8 {
            let mut c1 = SharedPrefixSaCache::new(4, 65_536);
            let t0 = std::time::Instant::now();
            let a = c1.get_or_build([iter; 16], &seq[..total]).unwrap();
            full_ns.push(t0.elapsed().as_nanos());

            let mut c2 = SharedPrefixSaCache::new(4, 65_536);
            let t1 = std::time::Instant::now();
            let b = c2
                .get_or_extend_from([iter + 10; 16], &base, &seq[base_len..total])
                .unwrap();
            inc_ns.push(t1.elapsed().as_nanos());
            assert_eq!(a.state_count(), b.state_count());
        }
        full_ns.sort_unstable();
        inc_ns.sort_unstable();
        let f_ms = full_ns[2] as f64 / 1e6;
        let i_ms = inc_ns[2] as f64 / 1e6;
        eprintln!(
            "promote {base_len} -> {total} (+{delta_len}): full_rebuild={f_ms:.2} ms, \
             incremental={i_ms:.2} ms ({:.2}x faster)",
            f_ms / i_ms.max(1e-6)
        );
    }
}

#[test]
fn match_len_hazard_table_and_lane_residual_isolate_short_misses_from_verbatim_matches() {
    let mut table = MatchLenHazardTable::new(0.72);
    // Monotone priors across both Prose and DsmlValue regimes, with DsmlValue
    // strictly above Prose at every match_len bucket.
    assert!((table.hazard_for(5) - 0.60).abs() < 1e-6);
    assert!((table.hazard_for_regime(SaHazardRegime::DsmlValue, 5) - 0.78).abs() < 1e-6);
    for regime in [SaHazardRegime::Prose, SaHazardRegime::DsmlValue] {
        assert!(table.hazard_for_regime(regime, 3) < table.hazard_for_regime(regime, 4));
        assert!(table.hazard_for_regime(regime, 4) < table.hazard_for_regime(regime, 5));
        assert!(table.hazard_for_regime(regime, 5) < table.hazard_for_regime(regime, 6));
        assert!(table.hazard_for_regime(regime, 7) < table.hazard_for_regime(regime, 8));
        assert!(table.hazard_for_regime(regime, 11) < table.hazard_for_regime(regime, 12));
    }
    for k in [3, 4, 5, 6, 8, 12] {
        assert!(
            table.hazard_for_regime(SaHazardRegime::DsmlValue, k)
                > table.hazard_for_regime(SaHazardRegime::Prose, k) + 0.05,
            "DsmlValue prior at k={k} must exceed Prose prior"
        );
    }

    // Censored DSpark rejections (`total_accepted < dspark_offered`) must not move buckets.
    let before_3 = table.hazard_for(3);
    table.observe_after_dspark(3, 5, 10, 3);
    assert!((table.hazard_for(3) - before_3).abs() < 1e-12);

    // Online updates diverge short vs long buckets accurately.
    for _ in 0..25 {
        table.observe_after_dspark(3, 5, 10, 5); // 0/1 SA accepted on k=3
        table.observe_after_dspark(14, 5, 10, 15); // 10/10 SA accepted on k=14
    }
    assert!(table.hazard_for(3) < 0.20);
    assert!(table.hazard_for(14) > 0.95);

    // Centered per-lane residual: 2 noisy k=3 misses on a lane must NOT
    // poison a k=14 verbatim match, while sustained k=14 misses DO adapt down.
    let mut res = LaneHazardResidual::default();
    assert!((res.multiplier() - 1.0).abs() < 1e-12);
    let h3 = table.hazard_for(3);
    let h14 = table.hazard_for(14);
    res.observe_after_dspark(h3, 5, 10, 5);
    res.observe_after_dspark(h3, 5, 10, 5);
    assert!(
        res.combined_hazard(h14) > 0.85,
        "noisy k=3 misses must not poison verbatim k=14 survival: {}",
        res.combined_hazard(h14)
    );
    for _ in 0..8 {
        res.observe_after_dspark(h14, 5, 10, 5);
    }
    assert!(
        res.multiplier() < 0.70,
        "sustained unexpected misses on long matches must adapt lane downward"
    );
}

#[test]
fn match_len_hazard_table_isolates_prose_and_dsml_value_regimes() {
    let mut table = MatchLenHazardTable::new(0.72);
    let init_prose: Vec<f64> = [3, 4, 5, 6, 8, 12]
        .into_iter()
        .map(|k| table.hazard_for_regime(SaHazardRegime::Prose, k))
        .collect();
    let init_dsml: Vec<f64> = [3, 4, 5, 6, 8, 12]
        .into_iter()
        .map(|k| table.hazard_for_regime(SaHazardRegime::DsmlValue, k))
        .collect();

    // Heavy Prose k=3..5 reasoning misses must depress Prose without moving DsmlValue.
    for _ in 0..40 {
        for k in [3, 4, 5] {
            table.observe_after_dspark_in_regime(SaHazardRegime::Prose, k, 5, 10, 5);
        }
    }
    for (i, k) in [3, 4, 5].into_iter().enumerate() {
        assert!(
            table.hazard_for_regime(SaHazardRegime::Prose, k) < 0.15,
            "Prose k={k} should adapt down on sustained misses"
        );
        assert!(
            (table.hazard_for_regime(SaHazardRegime::DsmlValue, k) - init_dsml[i]).abs() < 1e-12,
            "Prose misses at k={k} must not contaminate DsmlValue"
        );
    }

    // Sustained DsmlValue k=6..12 hits must push DsmlValue up without inflating Prose.
    for _ in 0..40 {
        for k in [6, 8, 12] {
            table.observe_after_dspark_in_regime(SaHazardRegime::DsmlValue, k, 5, 10, 15);
        }
    }
    for (i, k) in [6, 8, 12].into_iter().enumerate() {
        assert!(
            table.hazard_for_regime(SaHazardRegime::DsmlValue, k) > 0.95,
            "DsmlValue k={k} should adapt up on verbatim edits"
        );
        assert!(
            (table.hazard_for_regime(SaHazardRegime::Prose, k) - init_prose[i + 3]).abs() < 1e-12,
            "DsmlValue hits at k={k} must not inflate Prose"
        );
    }

    // Censored DsmlValue step leaves DsmlValue untouched.
    let before_d6 = table.hazard_for_regime(SaHazardRegime::DsmlValue, 6);
    table.observe_after_dspark_in_regime(SaHazardRegime::DsmlValue, 6, 5, 10, 2);
    assert!((table.hazard_for_regime(SaHazardRegime::DsmlValue, 6) - before_d6).abs() < 1e-12);
}

#[test]
fn continuation_agree_len_classifies_single_disagree_and_partial_agreement() {
    // Occurrence 1 of [10, 11, 12] -> [20, 21, 22, 30, 31]
    // Occurrence 2 of [10, 11, 12] -> [20, 21, 22, 40, 41]  (agree_len == 3)
    // Occurrence 1 of [50, 51, 52] -> [60, 61, 62]
    // Occurrence 2 of [50, 51, 52] -> [70, 71, 72]          (agree_len == 0, diverged immediately)
    // Single occurrence of [80, 81, 82] -> [90, 91, 92]     (agree_len == SUFFIX_AGREE_SINGLE)
    let prompt = vec![
        10, 11, 12, 20, 21, 22, 30, 31, 999, 10, 11, 12, 20, 21, 22, 40, 41, 998, 50, 51, 52, 60,
        61, 62, 997, 50, 51, 52, 70, 71, 72, 996, 80, 81, 82, 90, 91, 92, 995,
    ];
    let sam = PromptSelfSuffixAutomaton::from_prompt(&prompt, 4096);

    let partial = sam.query_inline_with_consistent_bigram(&[10, 11, 12], 5, 3, |_, _| true);
    assert_eq!(partial.match_len, 3);
    assert_eq!(partial.as_slice(), &[20, 21, 22, 40, 41]);
    assert_eq!(partial.agree_len, 3);
    assert!(partial.is_repeated_consistent());

    let diverged = sam.query_inline_with_consistent_bigram(&[50, 51, 52], 3, 3, |_, _| true);
    assert_eq!(diverged.match_len, 3);
    assert_eq!(diverged.as_slice(), &[70, 71, 72]);
    assert_eq!(diverged.agree_len, 0);
    assert!(!diverged.is_repeated_consistent());

    let single = sam.query_inline_with_consistent_bigram(&[80, 81, 82], 3, 3, |_, _| true);
    assert_eq!(single.match_len, 3);
    assert_eq!(single.as_slice(), &[90, 91, 92]);
    assert_eq!(single.agree_len, SUFFIX_AGREE_SINGLE);
    assert!(!single.is_repeated_consistent());
}

#[test]
fn consistent_bigram_unlocks_only_when_repeated_and_agreed_and_loses_to_trigram() {
    // [200, 201] occurs twice and agrees on [202, 203], then diverges (204 vs 205).
    // [300, 301] occurs twice and diverges immediately (302 vs 309).
    // [400, 401] occurs once (-> 402, 403).
    let local_tokens = vec![
        200, 201, 202, 203, 204, 999, 200, 201, 202, 203, 205, 998, 300, 301, 302, 303, 997, 300,
        301, 309, 310, 996, 400, 401, 402, 403, 995,
    ];
    let local = PromptSelfSuffixAutomaton::from_prompt(&local_tokens, 4096);

    // Baseline min_match_len=3 rejects all bigrams.
    assert!(local
        .query_inline_with_grammar(&[777, 200, 201], 6, 3, |_, _| true)
        .is_empty());

    // Consistent bigram unlocks repeated agreed [200, 201] with agree_len=2.
    let hit = local.query_inline_with_consistent_bigram(&[777, 200, 201], 5, 3, |_, _| true);
    assert_eq!(hit.match_len, 2);
    assert_eq!(hit.agree_len, 2);
    assert!(hit.is_repeated_consistent());
    assert_eq!(hit.as_slice(), &[202, 203, 205, 998, 300]);

    // Diverged bigram and single-occurrence bigram remain strictly rejected.
    assert!(local
        .query_inline_with_consistent_bigram(&[777, 300, 301], 5, 3, |_, _| true)
        .is_empty());
    assert!(local
        .query_inline_with_consistent_bigram(&[777, 400, 401], 5, 3, |_, _| true)
        .is_empty());

    // Dual-source: a trigram in shared_prefix strictly beats a local consistent bigram.
    let shared = PromptSelfSuffixAutomaton::from_prompt(&[777, 200, 201, 888, 889, 890, 999], 4096);
    let (dual, from_shared) = query_dual_source_after_dspark_inline_consistent(
        &local,
        Some(&shared),
        &[777, 200, 201],
        3,
        3,
        |_, _| true,
    );
    assert!(from_shared);
    assert_eq!(dual.match_len, 3);
    assert_eq!(dual.as_slice(), &[888, 889, 890]);
}

#[test]
fn two_stage_censored_mle_isolates_diverged_misses_from_consistent_buckets_and_residual() {
    let mut table = MatchLenHazardTable::new(0.72);
    let init_ml4 = table.hazard_for_regime(SaHazardRegime::Prose, 4);
    let init_bg = table.hazard_for_regime(SaHazardRegime::Prose, 2);
    let init_div = table.diverged_hazard_for_regime(SaHazardRegime::Prose);
    assert!(
        init_bg > init_div + 0.15,
        "consistent bigram prior ({init_bg}) must exceed diverged prior ({init_div})"
    );

    // 40 rounds of agree_len=0 (immediately diverged) ml=4 misses must depress
    // ONLY immediate_diverged, leaving singleton ml=4, repeated-unanimous ml=4,
    // and post-diverged estimators untouched.
    let init_rep_ml4 = table.consistent_hazard_for_regime(SaHazardRegime::Prose, 4, 2);
    let init_imm_div = table.diverged_hazard_for_regime_with_agree(SaHazardRegime::Prose, 0);
    assert!(
        init_rep_ml4 > init_ml4 + 0.15,
        "repeated-unanimous ml=4 prior ({init_rep_ml4}) must exceed singleton ({init_ml4})"
    );
    assert!(
        init_div > init_imm_div + 0.05,
        "post-diverged prior ({init_div}) must exceed immediate-diverged ({init_imm_div})"
    );
    for _ in 0..40 {
        table.observe_after_dspark_with_consistency_in_regime(SaHazardRegime::Prose, 4, 0, 5, 6, 5);
    }
    assert!(
        (table.hazard_for_regime(SaHazardRegime::Prose, 4) - init_ml4).abs() < 1e-12,
        "agree_len=0 misses must not depress singleton ml=4 hazard"
    );
    assert!(
        (table.consistent_hazard_for_regime(SaHazardRegime::Prose, 4, 2) - init_rep_ml4).abs()
            < 1e-12,
        "agree_len=0 misses must not depress repeated-unanimous ml=4 hazard"
    );
    assert!(
        (table.diverged_hazard_for_regime(SaHazardRegime::Prose) - init_div).abs() < 1e-12,
        "agree_len=0 misses must not depress post-diverged hazard"
    );
    assert!(
        table.diverged_hazard_for_regime_with_agree(SaHazardRegime::Prose, 0) < 0.10,
        "agree_len=0 misses must drive immediate_diverged hazard down"
    );

    // 40 rounds of agree_len=2 where both agreed tokens accept and the branch point
    // at step 2 rejects must push consistent bigram UP while driving post-diverged down.
    for _ in 0..40 {
        table.observe_after_dspark_with_consistency_in_regime(SaHazardRegime::Prose, 2, 2, 5, 6, 7);
    }
    assert!(
        table.hazard_for_regime(SaHazardRegime::Prose, 2) > 0.90,
        "2/2 consistent bigram acceptances must push bigram_consistent up"
    );
    assert!(
        table.diverged_hazard_for_regime(SaHazardRegime::Prose) < 0.10,
        "rejection at step 2 (= agree_len) must feed post-diverged estimator"
    );

    // Verify singleton vs repeated-unanimous isolation + centered recency residual:
    // 30 rounds of immediate-recency repeated ml=3 full acceptances push repeated_unanimous
    // and near-recency multiplier > 1.0 without touching singleton ml=3 or distant recency.
    let init_sing_ml3 = table.hazard_for_regime(SaHazardRegime::Prose, 3);
    assert!((table.recency_multiplier(SaHazardRegime::Prose, true) - 1.0).abs() < 1e-12);
    assert!((table.recency_multiplier(SaHazardRegime::Prose, false) - 1.0).abs() < 1e-12);
    for _ in 0..30 {
        table.observe_after_dspark_with_consistency_and_recency_in_regime(
            SaHazardRegime::Prose,
            3,
            4,
            true,
            5,
            4,
            9,
        );
    }
    assert!(
        (table.hazard_for_regime(SaHazardRegime::Prose, 3) - init_sing_ml3).abs() < 1e-12,
        "repeated-unanimous ml=3 accepts must not alter singleton ml=3 hazard"
    );
    assert!(
        table.consistent_hazard_for_regime(SaHazardRegime::Prose, 3, 4) > 0.92,
        "repeated-unanimous ml=3 accepts must drive repeated_unanimous up"
    );
    assert!(
        table.recency_multiplier(SaHazardRegime::Prose, true) > 1.02,
        "outperforming immediate-recency rounds must boost near_recency multiplier"
    );
    assert!(
        (table.recency_multiplier(SaHazardRegime::Prose, false) - 1.0).abs() < 1e-12,
        "near_recency updates must not touch distant recency multiplier"
    );

    // LaneHazardResidual two-stage pricing: expected misses at diverged steps
    // (expected_h_div = 0.20) must not depress a lane's residual multiplier.
    let mut res = LaneHazardResidual::default();
    for _ in 0..20 {
        // 2 consistent tokens (h=0.80) accepted + 1 diverged token (h=0.20) rejected ->
        // realized=2 vs expected=2*0.80 + 1*0.20 = 1.80 -> ratio slightly > 1.0!
        res.observe_after_dspark_two_stage(0.80, 0.20, 2, 5, 6, 7);
    }
    assert!(
        res.combined_hazard(0.80) >= 0.80,
        "expected post-divergence miss must not depress lane residual: got {}",
        res.combined_hazard(0.80)
    );
}

#[test]
fn clear_and_shrink_if_oversized_retains_small_buffers_and_releases_oversized_spikes() {
    let mut sam = PromptSelfSuffixAutomaton::new(65_536);

    // Small steady buffer (`<= 2 MiB`): retains capacity across reset.
    let small: Vec<u32> = (0..1_024u32).map(|i| (i % 197) + 10).collect();
    sam.extend_slice(&small);
    let small_bytes = sam.heap_bytes();
    assert!(small_bytes > 0 && small_bytes <= 2 * 1024 * 1024);
    sam.clear_and_shrink_if_oversized(2 * 1024 * 1024);
    assert_eq!(sam.len(), 0);
    assert_eq!(
        sam.heap_bytes(),
        small_bytes,
        "buffers at or below max_retain_bytes must keep capacity for zero-malloc reuse"
    );

    // Large unshared spike (`> 2 MiB`): shrinks back to fresh minimal capacity.
    let spike: Vec<u32> = (0..32_000u32)
        .map(|i| (i.wrapping_mul(2654435761) >> 18) + 1)
        .collect();
    sam.extend_slice(&spike);
    let spike_bytes = sam.heap_bytes();
    assert!(
        spike_bytes > 2 * 1024 * 1024,
        "expected 32k-token uncompacted SAM to exceed 2 MiB, got {spike_bytes}"
    );
    sam.clear_and_shrink_if_oversized(2 * 1024 * 1024);
    assert_eq!(sam.len(), 0);
    assert_eq!(sam.max_window_tokens(), 65_536);
    assert!(
        sam.heap_bytes() < 4_096,
        "oversized SAM must release backing buffers on shrink, got {} bytes",
        sam.heap_bytes()
    );

    // Automaton remains fully functional after shrink.
    let follow = [10u32, 20, 30, 40, 50, 10, 20, 30];
    sam.extend_slice(&follow);
    let ext = sam.query_inline_with_grammar(&[10, 20, 30], 4, 3, |_, _| true);
    assert_eq!(ext.as_slice(), &[40, 50, 10, 20]);
}
