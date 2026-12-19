//! Unit tests and release multi-turn A/B benchmark for Row 3 Phases 7 & 11:
//! `256k` default SAM window (`DEFAULT_MAX_WINDOW_TOKENS = 262_144`), shared
//! `[0..32k]` `Arc` head-prefix retention (`DEFAULT_SHARED_HEAD_PREFIX_TOKENS`),
//! `64`-token split-seam overlap (`SHARED_PREFIX_OVERLAP_TOKENS = 64`),
//! proportional promotion stride (`promote_delta_threshold`), and dense 16-way
//! interleaved MLP batch query parity.

use super::*;
use ember_core::{
    query_dual_source_after_dspark_inline, DEFAULT_MAX_WINDOW_TOKENS,
    DEFAULT_SHARED_HEAD_PREFIX_TOKENS, HEAD_FALLBACK_MATCH_LEN,
};

#[test]
fn window_256k_retains_early_prompt_matches_and_aligns_64k_stride_past_256k() {
    assert_eq!(DEFAULT_MAX_WINDOW_TOKENS, 262_144);
    assert_eq!(DEFAULT_SHARED_PREFIX_SA_MAX_TOKENS, 32_000_000);
    assert_eq!(DEFAULT_SHARED_HEAD_PREFIX_TOKENS, 32_768);
    assert_eq!(HEAD_FALLBACK_MATCH_LEN, 6);
    assert_eq!(SHARED_PREFIX_OVERLAP_TOKENS, 64);

    let mut table = LaneSuffixTable::new(4, HybridSpecConfig::default());
    // Construct a 180 KiB (`184,320`-token) prompt whose unique code motif sits
    // at offset 4,000 (dropped under the legacy 128k window, retained under 256k!).
    let mut prompt: Vec<u32> = (0..184_320u32).map(|i| 100_000 + i).collect();
    let motif = [
        42_001u32, 42_002, 42_003, 42_004, 42_005, 42_006, 42_007, 42_008, 42_009, 42_010,
    ];
    prompt[4_000..4_010].copy_from_slice(&motif);

    table.seed_prompt(0, 1, &prompt);
    let (local, shared, _) = table.get_dual(0, 1).expect("seeded 180k turn");
    let shared_ref = shared.expect("180k prompt attaches shared prefix");
    assert_eq!(shared_ref.tokens().len(), 184_320);

    // Query the early-turn motif via dual-source SA lookup: must recover exact
    // continuation [42_006..42_010] from offset 4,000 inside the 256k window.
    let (ext, from_shared) = query_dual_source_after_dspark_inline(
        local,
        Some(shared_ref),
        &motif[..5],
        5,
        3,
        |_, _| true,
    );
    assert!(from_shared);
    assert_eq!(ext.match_len, 5);
    assert_eq!(ext.as_slice(), &motif[5..10]);

    // Beyond 256k (`264k..320k`), aligned_prompt_window pins origin to 65,536
    // (`max_window / 4`) across consecutive growing turns so SharedPrefixSaCache
    // stays 100% hot instead of shifting on every turn.
    let long: Vec<u32> = (0..330_000u32).map(|i| 10 + (i % 50_000)).collect();
    for len in [264_000usize, 272_000, 288_000, 304_000, 320_000] {
        let (win, start) = LaneSuffixTable::aligned_prompt_window_with_start(
            &long[..len],
            DEFAULT_MAX_WINDOW_TOKENS,
        );
        assert_eq!(start, 65_536, "prompt len {len} must align to 64k stride");
        assert_eq!(
            win.as_ptr(),
            long[65_536..].as_ptr(),
            "prompt len {len} must align to 64k stride origin"
        );
    }
}

#[test]
fn head_prefix_retains_early_system_prompt_past_window_with_shared_arc_and_tail_priority() {
    let cfg = HybridSpecConfig {
        max_window_tokens: 4_096,
        ..HybridSpecConfig::default()
    };
    let mut table = LaneSuffixTable::new(4, cfg);

    // Build a 6,144-token prompt (`> 4,096`, stride = 1,024 -> window_start = 2,048).
    // Early head `[0..2048]` holds:
    //  1) `head_only` motif at offset 120 (absent from tail window `[2048..6144]`),
    //  2) `contested` 8-token match + continuation `[700..705]` at offset 400.
    // Active tail `[2048..6144]` holds only the 6-token suffix of `contested`
    // followed by `[800..805]` (`match_len = 6 == HEAD_FALLBACK_MATCH_LEN`),
    // so tail MUST take priority without falling back to `head_prefix`!
    let mut prompt: Vec<u32> = (0..6_144u32).map(|i| 10_000 + i).collect();
    let head_only = [501u32, 502, 503, 504, 505, 601, 602, 603, 604, 605];
    prompt[120..130].copy_from_slice(&head_only);

    let contested_head = [
        901u32, 902, 903, 904, 905, 906, 907, 908, 701, 702, 703, 704, 705,
    ];
    prompt[400..413].copy_from_slice(&contested_head);
    let contested_tail = [903u32, 904, 905, 906, 907, 908, 801, 802, 803, 804, 805];
    prompt[3_000..3_011].copy_from_slice(&contested_tail);

    // Seed two sibling slots with identical head `[0..2048]` and slightly different tails.
    let mut sibling = prompt.clone();
    sibling[6_100] = 999_999;
    table.seed_prompt(0, 1, &prompt);
    table.seed_prompt(1, 2, &sibling);

    let h0 = table
        .head_prefix_arc(0, 1)
        .expect("slot 0 past max_window_tokens attaches head_prefix");
    let h1 = table
        .head_prefix_arc(1, 2)
        .expect("slot 1 past max_window_tokens attaches head_prefix");
    assert_eq!(h0.tokens().len(), 1_024);
    assert!(
        Arc::ptr_eq(h0, h1),
        "sibling slots sharing [0..head_len] must share one Arc (0 B extra per-lane RAM)"
    );

    // 1. Head-only motif recovers exact continuation with `recency_distance == u32::MAX`.
    let (ext_head, _, _) = table
        .query_candidate_with_hazards_in_regime(0, 1, &head_only[..5], 5, 3, SaHazardRegime::Prose)
        .expect("head_prefix recovers dropped early motif");
    assert_eq!(ext_head.match_len, 5);
    assert_eq!(ext_head.as_slice(), &head_only[5..10]);
    assert_eq!(ext_head.recency_distance, u32::MAX);

    // 2. When tail window already has `match_len == 6 >= HEAD_FALLBACK_MATCH_LEN`,
    //    tail wins immediately even though head has an 8-token match!
    table.extend_tokens(0, 1, &contested_head[..3]); // committed tail ends with [901, 902, 903]
    let (ext_tail, _, _) = table
        .query_candidate_with_hazards_in_regime(
            0,
            1,
            &contested_head[3..8], // query suffix is [901..908] (8 tokens in head, 6 in tail)
            5,
            3,
            SaHazardRegime::Prose,
        )
        .expect("tail matches 6 tokens");
    assert_eq!(ext_tail.match_len, 6);
    assert_eq!(ext_tail.as_slice(), &[801, 802, 803, 804, 805]);

    // 3. Releasing slot drops its `head_prefix` Arc cleanly.
    table.release_slot(0, 1);
    assert!(table.head_prefix_arc(0, 1).is_none());
}

#[test]
fn batch_mlp_query_matches_serial_single_lane_bit_for_bit() {
    let cfg = HybridSpecConfig {
        max_window_tokens: 4_096,
        ..HybridSpecConfig::default()
    };
    let n_lanes = 48usize;
    let mut table = LaneSuffixTable::new(n_lanes, cfg);
    let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u32 = || -> u32 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng >> 32) as u32
    };

    let shared_base: Vec<u32> = (0..1_024u32).map(|i| 1_000 + (i % 64)).collect();
    let mut drafts: Vec<[u32; 5]> = vec![[0; 5]; n_lanes];
    let mut regimes = Vec::with_capacity(n_lanes);

    for (slot, draft_slot) in drafts.iter_mut().enumerate() {
        let mut prompt = match slot % 4 {
            0 => (0..128u32).map(|_| 100 + (next_u32() % 32)).collect(),
            1 => {
                let mut v = shared_base.clone();
                v.extend((0..300).map(|_| 100 + (next_u32() % 40)));
                v
            }
            2 => {
                // Exceeds 4,096 -> attaches shared_prefix + head_prefix!
                let mut v: Vec<u32> = (0..5_632u32).map(|i| 20_000 + i).collect();
                for k in 0..12u32 {
                    v[80 + k as usize] = 7_000 + (slot as u32 * 20) + k;
                }
                v
            }
            _ => {
                // Repeated bigram / diverged motif.
                let mut v: Vec<u32> = (0..256).map(|_| 100 + (next_u32() % 24)).collect();
                let m = [401u32, 402, 403, 404, 405, 410, 411, 412, 413];
                v[10..19].copy_from_slice(&m);
                v[140..149].copy_from_slice(&m);
                v
            }
        };
        if slot % 3 == 0 && prompt.len() >= 40 {
            for k in 0..10u32 {
                prompt[20 + k as usize] = 3_000 + (slot as u32 * 16) + k;
            }
        }
        table.seed_prompt(slot, (slot + 1) as u64, &prompt);
        let regime = if slot % 2 == 0 {
            SaHazardRegime::Prose
        } else {
            SaHazardRegime::DsmlValue
        };
        regimes.push(regime);
        *draft_slot = match slot % 5 {
            0 => [
                3_000 + (slot as u32 * 16),
                3_001 + (slot as u32 * 16),
                3_002 + (slot as u32 * 16),
                3_003 + (slot as u32 * 16),
                3_004 + (slot as u32 * 16),
            ],
            1 => [
                7_000 + (slot as u32 * 20),
                7_001 + (slot as u32 * 20),
                7_002 + (slot as u32 * 20),
                7_003 + (slot as u32 * 20),
                7_004 + (slot as u32 * 20),
            ],
            2 => [401, 402, 403, 404, 405],
            3 => [1_000, 1_001, 1_002, 1_003, 1_004],
            _ => [
                100 + (next_u32() % 32),
                100 + (next_u32() % 32),
                100 + (next_u32() % 32),
                100 + (next_u32() % 32),
                100 + (next_u32() % 32),
            ],
        };
    }

    let queries: Vec<BatchSaLaneQuery<'_>> = (0..n_lanes)
        .map(|slot| BatchSaLaneQuery {
            slot,
            // Include intentional stale-generation and zero-max_ext lanes.
            generation: if slot == 7 { 999 } else { (slot + 1) as u64 },
            dspark_drafts: if slot == 13 { &[] } else { &drafts[slot] },
            max_ext: if slot == 19 { 0 } else { 1 + (slot % 10) },
            min_match_len: if slot % 6 == 0 { 2 } else { 3 },
            regime: regimes[slot],
        })
        .collect();

    let mut batch_out = vec![None; n_lanes];
    table.query_batch_with_hazards_in_regime(&queries, &mut batch_out);
    for (i, q) in queries.iter().enumerate() {
        let serial = table.query_candidate_with_hazards_in_regime(
            q.slot,
            q.generation,
            q.dspark_drafts,
            q.max_ext,
            q.min_match_len,
            q.regime,
        );
        assert_eq!(batch_out[i], serial, "lane {i} batch vs serial mismatch");
    }
}

#[test]
fn seam_overlap_64_matches_monolithic_sam_bit_for_bit_across_split_boundary() {
    // Build a prompt with a cached 4,096-token shared prefix plus a 2,048-token
    // delta tail, and place a 32-token verbatim sequence straddling the exact
    // 4,096 split seam (`[4080..4112]`: 16 tokens in shared prefix + 16 tokens
    // in local delta). Legacy 16-token overlap truncated/missed matches starting
    // before `4080` or extending across the seam; 64-token overlap matches a
    // monolithic SAM bit-for-bit.
    let mut prompt: Vec<u32> = (0..6_144u32).map(|i| 200_000 + i).collect();
    // Place a 36-token phrase at `[4072..4108]` (24 tokens before seam + 12 after).
    let seam_phrase: Vec<u32> = (0..36u32).map(|i| 9_000 + i).collect();
    prompt[4_072..4_108].copy_from_slice(&seam_phrase);

    let mut table = LaneSuffixTable::new(4, HybridSpecConfig::default());
    // Seed sibling sharing the exact 4,096 prefix so slot 1 attaches shared[..4096]
    // and builds local_sa from `[4096 - 64 .. 6144]`.
    table.seed_prompt(0, 1, &prompt[..4_096]);
    table.seed_prompt(1, 2, &prompt);

    // Commit the first 16 tokens of the seam-straddling phrase onto both the
    // dual-source slot and monolithic reference, then query with 5 DSpark drafts
    // matching `[4072..4093]` (21 tokens ending 3 tokens before seam) and expect
    // the 10-token continuation `[4093..4103]` crossing right over token 4096!
    let tail = &seam_phrase[0..16];
    let drafts = &seam_phrase[16..21];
    table.extend_tokens(1, 2, tail);

    let (local, shared, _) = table.get_dual(1, 2).expect("slot 1 dual");
    let shared_ref = shared.expect("shared 4096 prefix");
    assert_eq!(shared_ref.tokens().len(), 4_096);
    assert_eq!(
        local.tokens().len(),
        2_048 + SHARED_PREFIX_OVERLAP_TOKENS + tail.len()
    );

    let mut mono = PromptSelfSuffixAutomaton::from_prompt(&prompt, DEFAULT_MAX_WINDOW_TOKENS);
    mono.extend_slice(tail);

    let (got, _) =
        query_dual_source_after_dspark_inline(local, Some(shared_ref), drafts, 10, 3, |_, _| true);
    let (want, _) = query_dual_source_after_dspark_inline(&mono, None, drafts, 10, 3, |_, _| true);
    assert_eq!(got.match_len, want.match_len);
    assert_eq!(got.as_slice(), want.as_slice());
    assert_eq!(got.match_len, 21);
    assert_eq!(got.as_slice(), &seam_phrase[21..31]);
}

#[test]
fn proportional_promotion_stride_keeps_short_turns_eager_and_amortizes_128k_sessions() {
    assert_eq!(LaneSuffixTable::promote_delta_threshold(512), 2_048);
    assert_eq!(LaneSuffixTable::promote_delta_threshold(16_384), 2_048);
    assert_eq!(LaneSuffixTable::promote_delta_threshold(32_768), 4_096);
    assert_eq!(LaneSuffixTable::promote_delta_threshold(65_536), 8_192);
    assert_eq!(LaneSuffixTable::promote_delta_threshold(131_072), 16_384);

    // Simulate a live 24-turn agent session growing from 16k -> 112k in 4k turns.
    // With proportional stride `max(2048, prefix_len / 8)`, promotions grow
    // geometrically (`O(N)` amortized work, `<= 12` total cache misses) instead
    // of promoting on every single 4k turn (`24` misses, quadratic `O(N^2)` work).
    let session: Vec<u32> = (0..112_000u32).map(|i| 50_000 + i).collect();
    let mut table = LaneSuffixTable::new(4, HybridSpecConfig::default());
    let mut gen = 1u64;
    let mut len = 16_384usize;
    while len <= 112_000 {
        table.seed_prompt(0, gen, &session[..len]);
        gen += 1;
        len += 4_096;
    }
    let (entries, hits, misses, _evictions) = table.prefix_cache_stats();
    assert!(
        misses <= 14,
        "proportional stride must amortize 16k->112k (24 turns) to <= 14 prefix builds (got misses={misses}, hits={hits}, entries={entries})"
    );
    assert!(
        hits >= 20,
        "nearly every turn after Turn 1 must hit SharedPrefixSaCache (got hits={hits}, misses={misses})"
    );
    let (local_last, shared_last, _) = table.get_dual(0, gen - 1).expect("final turn");
    let shared_len = shared_last.expect("shared prefix attached").tokens().len();
    assert!(
        shared_len >= 80_000,
        "final 112k turn must still hold an up-to-date >= 80k shared prefix (got {shared_len})"
    );
    assert!(
        local_last.tokens().len() <= 24_000,
        "uncached local delta must stay bounded (<= 24k), got {}",
        local_last.tokens().len()
    );
}

#[test]
#[ignore = "CPU release microbenchmark: run with --release -- --ignored --nocapture"]
fn bench_multiturn_16k_to_112k_proportional_vs_fixed_promotion_ab() {
    use std::time::Instant;

    let session: Vec<u32> = (0..114_688u32)
        .map(|i| 1_000 + ((i.wrapping_mul(2654435761)) >> 18))
        .collect();

    // A (Phase 7): proportional promotion `max(2048, prefix_len / 8)` over 25 turns (16k..114k, +4k/turn).
    let t_prop = Instant::now();
    let mut prop_table = LaneSuffixTable::new(4, HybridSpecConfig::default());
    let mut gen = 1u64;
    for turn in 0..25usize {
        let len = 16_384 + turn * 4_096;
        prop_table.seed_prompt(0, gen, &session[..len]);
        gen += 1;
    }
    let prop_ms = t_prop.elapsed().as_secs_f64() * 1e3;
    let (prop_entries, prop_hits, prop_misses, _) = prop_table.prefix_cache_stats();

    // B (Legacy fixed 2k stride baseline): builds a fresh prefix on every turn >= 3.
    let t_fixed = Instant::now();
    let mut fixed_cache = SharedPrefixSaCache::with_token_budget(
        SHARED_PREFIX_CACHE_ENTRIES,
        DEFAULT_MAX_WINDOW_TOKENS,
        SHARED_PREFIX_MAX_TOTAL_TOKENS,
    );
    let mut fixed_misses = 0u64;
    for turn in 0..25usize {
        let len = 16_384 + turn * 4_096;
        let promote_len = if turn == 0 {
            len
        } else if turn == 1 {
            16_384
        } else {
            len - 4_096
        };
        let digest = hash_tokens_128(&session[..promote_len]);
        let before = fixed_cache.stats().2;
        let shared = fixed_cache
            .get_or_build(digest, &session[..promote_len])
            .unwrap();
        let after = fixed_cache.stats().2;
        if after > before {
            fixed_misses += 1;
        }
        let tail_start = shared.tokens().len().saturating_sub(64);
        let _local = PromptSelfSuffixAutomaton::from_prompt(
            &session[tail_start..len],
            DEFAULT_MAX_WINDOW_TOKENS,
        );
    }
    let fixed_ms = t_fixed.elapsed().as_secs_f64() * 1e3;
    eprintln!(
        "Row 3 Phase 7 25-turn 16k->114k A/B: legacy_fixed={fixed_ms:.2} ms (builds={fixed_misses}) vs proportional={prop_ms:.2} ms (builds={prop_misses}, hits={prop_hits}, entries={prop_entries}) | speedup={:.2}x",
        fixed_ms / prop_ms.max(1e-6)
    );
    assert!(prop_misses < fixed_misses);
}
