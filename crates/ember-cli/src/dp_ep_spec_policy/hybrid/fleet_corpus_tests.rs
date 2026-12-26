use super::*;
use crate::mtp_serve::sa_tail::{
    SaCommitLane, SaLaneView, SaMaskPolicy, SaMidpointPreview, SaTailConfig, SaTailRuntime,
    SaTokenClass,
};
use crate::prefix_cache::CacheSalt;

#[test]
fn tenant_scope_isolates_auth_tokens_and_cache_salts_strictly() {
    let salt_a = CacheSalt::from_raw("repo-a");
    let salt_b = CacheSalt::from_raw("repo-b");
    let s_open = compute_fleet_scope_id(None, None);
    let s_tok_a = compute_fleet_scope_id(Some("tenant-a"), None);
    let s_tok_b = compute_fleet_scope_id(Some("tenant-b"), None);
    let s_salt_a = compute_fleet_scope_id(None, salt_a);
    let s_salt_b = compute_fleet_scope_id(None, salt_b);
    let s_both = compute_fleet_scope_id(Some("tenant-a"), salt_a);

    assert_eq!(s_open, DEFAULT_FLEET_CORPUS_SCOPE_ID);
    assert_ne!(s_tok_a, s_open);
    assert_ne!(s_tok_a, s_tok_b);
    assert_ne!(s_salt_a, s_salt_b);
    assert_ne!(s_tok_a, s_salt_a);
    assert_ne!(s_both, s_tok_a);
    assert_ne!(s_both, s_salt_a);
    assert_eq!(s_both, compute_fleet_scope_id(Some("tenant-a"), salt_a));

    let mut table = LaneSuffixTable::new(4, HybridSpecConfig::default());
    table.set_fleet_corpus_max_tokens(1_024);

    let tenant_a_code: Vec<u32> = (8_000..8_032).collect();
    assert!(table.ingest_fleet_corpus_segment(Some(s_tok_a), &tenant_a_code));

    // Lane 0 belongs to tenant-a (cold prompt), Lane 1 belongs to tenant-b (cold prompt),
    // Lane 2 has `fleet_scope = None` (e.g. unauthenticated under multi-tenant auth).
    table.seed_prompt_with_scope(0, 1, &[1, 2, 3, 4, 5, 6], Some(s_tok_a));
    table.seed_prompt_with_scope(1, 1, &[1, 2, 3, 4, 5, 6], Some(s_tok_b));
    table.seed_prompt_with_scope(2, 1, &[1, 2, 3, 4, 5, 6], None);

    let query = [8_004u32, 8_005, 8_006, 8_007, 8_008];
    let hit_a = table
        .query_candidate_with_hazards_and_regime_in_regime(
            0,
            1,
            &query,
            6,
            3,
            SaHazardRegime::DsmlValue,
        )
        .expect("same tenant must hit FleetCorpus");
    assert_eq!(
        hit_a.0.as_slice(),
        &[8_009, 8_010, 8_011, 8_012, 8_013, 8_014]
    );
    assert_eq!(hit_a.3, SaHazardRegime::FleetCorpus);
    assert_eq!(hit_a.0.recency_distance, u32::MAX);

    assert!(
        table
            .query_candidate_with_hazards_and_regime_in_regime(
                1,
                1,
                &query,
                6,
                3,
                SaHazardRegime::DsmlValue,
            )
            .is_none(),
        "different tenant must NEVER see tenant-a corpus drafts"
    );
    assert!(
        table
            .query_candidate_with_hazards_and_regime_in_regime(
                2,
                1,
                &query,
                6,
                3,
                SaHazardRegime::Prose,
            )
            .is_none(),
        "scope=None lane must NEVER read FleetCorpus"
    );

    // Batch MLP query must preserve the exact same tenant isolation and regime tags.
    let batch_q = [
        BatchSaLaneQuery {
            slot: 0,
            generation: 1,
            dspark_drafts: &query,
            max_ext: 6,
            min_match_len: 3,
            regime: SaHazardRegime::DsmlValue,
        },
        BatchSaLaneQuery {
            slot: 1,
            generation: 1,
            dspark_drafts: &query,
            max_ext: 6,
            min_match_len: 3,
            regime: SaHazardRegime::DsmlValue,
        },
        BatchSaLaneQuery {
            slot: 2,
            generation: 1,
            dspark_drafts: &query,
            max_ext: 6,
            min_match_len: 3,
            regime: SaHazardRegime::Prose,
        },
    ];
    let mut batch_out = [None; 3];
    table.query_batch_with_hazards_and_regime_in_regime(&batch_q, &mut batch_out);
    assert_eq!(batch_out[0], Some(hit_a));
    assert_eq!(batch_out[1], None);
    assert_eq!(batch_out[2], None);
}

#[test]
fn deterministic_disable_and_lru_scope_eviction_bound_memory() {
    let mut table = LaneSuffixTable::new(4, HybridSpecConfig::default());
    table.set_fleet_corpus_max_tokens(512);
    for scope in 1u64..=12 {
        let seg: Vec<u32> = (0..24u32).map(|k| (scope as u32) * 100 + k).collect();
        assert!(table.ingest_fleet_corpus_segment(Some(scope), &seg));
    }
    assert_eq!(
        table.fleet_corpus_scope_count(),
        FLEET_CORPUS_MAX_SCOPES,
        "LRU cap must bound active tenant scopes"
    );
    assert!(table.fleet_corpus_bytes() > 0);

    // Disabling fleet corpus (e.g. `--deterministic`) drops all windows immediately
    // and rejects subsequent ingestion.
    table.set_fleet_corpus_enabled(false);
    assert_eq!(table.fleet_corpus_scope_count(), 0);
    assert_eq!(table.fleet_corpus_bytes(), 0);
    let seg: Vec<u32> = (100..132).collect();
    assert!(!table.ingest_fleet_corpus_segment(Some(1), &seg));
}

#[test]
fn sa_tail_end_to_end_ingests_on_finish_drafts_new_lane_and_calibrates_fleet_regime() {
    let mut rt = SaTailRuntime::new(SaTailConfig::for_test(true));
    let salt_ember = CacheSalt::from_raw("repo-ember");
    let salt_other = CacheSalt::from_raw("repo-other");
    let scope = compute_fleet_scope_id(Some("team-ember"), salt_ember);
    let other_scope = compute_fleet_scope_id(Some("team-other"), salt_other);

    // Session 1 completes a 32-token coding snippet in `team-ember` and finishes.
    let s1_prompt: Vec<u32> = (10..26).collect();
    let s1_out: Vec<u32> = (3_000..3_032).collect();
    rt.sync_lane_scoped(0, 1, &s1_prompt, &[], Some(scope));

    // Arm a round on slot 0 so `observe_commit` runs when session 1 finishes.
    let mut preview = SaMidpointPreview::default();
    let raw_drafts_s1 = [3_000i32, 3_001, 3_002, 3_003, 3_004];
    let views_s1 = [SaLaneView {
        slot: 0,
        generation: 1,
        prompt_ids: &s1_prompt,
        out_ids: &[],
        base_ceiling: 6,
        legal_phase2_ceiling: 16,
        mask_policy: SaMaskPolicy::Unmasked,
    }];
    rt.build_midpoint_preview(
        &raw_drafts_s1,
        5,
        6,
        5,
        16,
        10,
        &views_s1,
        None,
        65_536,
        |_| SaTokenClass::PlainUtf8(1),
        &mut preview,
    );
    // Simulate an ambiguous `finished_or_refused` commit (e.g. fault/cancel/refusal):
    // `observe_commit` MUST release the slot WITHOUT polluting FleetCorpusSa!
    rt.set_pending_for_test_empty(0, 1, 5);
    let stats = rt.observe_commit(&[SaCommitLane {
        slot: 0,
        generation: 1,
        submission_row: Some(0),
        prompt_ids: &s1_prompt,
        out_ids: &s1_out,
        verified_drafts: 5,
        accepted: 5,
        committed: true,
        finished_or_refused: true,
    }]);
    assert!(stats.is_some());
    assert_eq!(
        rt.memory_bytes().0,
        0,
        "ambiguous finished_or_refused in observe_commit must NEVER ingest into FleetCorpusSa"
    );

    // Clean retirement (`Serving::release_sa_tail_lane` path where `lane.done &&
    // lane.failure.is_none() && !lane.gone`) ingests once with explicit CacheSalt.
    assert!(rt.ingest_fleet_corpus_segment(Some(scope), salt_ember, &s1_out));
    assert!(
        rt.memory_bytes().0 > 0,
        "fleet corpus memory must be reported in SA prefix_cache_bytes gauge"
    );

    // Session 2 (fresh cold prompt in SAME tenant) + Session 3 (fresh cold prompt
    // in DIFFERENT tenant) query with `[3005..3010]` DSpark drafts.
    let s2_prompt: Vec<u32> = (500..516).collect();
    let s3_prompt: Vec<u32> = (600..616).collect();
    rt.sync_lane_scoped(1, 2, &s2_prompt, &[], Some(scope));
    rt.sync_lane_scoped(2, 3, &s3_prompt, &[], Some(other_scope));

    let raw_drafts = [
        3_005i32, 3_006, 3_007, 3_008, 3_009, // row 0: same tenant -> hits!
        3_005, 3_006, 3_007, 3_008, 3_009, // row 1: other tenant -> isolated!
    ];
    let views = [
        SaLaneView {
            slot: 1,
            generation: 2,
            prompt_ids: &s2_prompt,
            out_ids: &[],
            base_ceiling: 6,
            legal_phase2_ceiling: 16,
            mask_policy: SaMaskPolicy::Unmasked,
        },
        SaLaneView {
            slot: 2,
            generation: 3,
            prompt_ids: &s3_prompt,
            out_ids: &[],
            base_ceiling: 6,
            legal_phase2_ceiling: 16,
            mask_policy: SaMaskPolicy::Unmasked,
        },
    ];
    rt.build_midpoint_preview(
        &raw_drafts,
        5,
        6,
        5,
        16,
        10,
        &views,
        None,
        65_536,
        |_| SaTokenClass::PlainUtf8(1),
        &mut preview,
    );
    assert!(preview.any_sa_candidate);
    assert_eq!(
        preview.sa_tokens(0),
        &[3_010, 3_011, 3_012, 3_013, 3_014, 3_015, 3_016, 3_017, 3_018, 3_019]
    );
    assert_eq!(preview.sa_regimes[0], SaHazardRegime::FleetCorpus);
    assert!(!preview.sa_near_recency[0]);
    assert!(
        preview.sa_tokens(1).is_empty(),
        "other tenant must receive zero FleetCorpus tokens"
    );

    // Verify Narrow single-owned-lane path also hits FleetCorpus and preserves
    // isolated `SaHazardRegime::FleetCorpus` calibration.
    let narrow_rows = rt.extract_narrow_owned_sa_rows(
        &raw_drafts,
        5,
        6,
        5,
        16,
        10,
        &[(0, views[0])],
        65_536,
        |_| SaTokenClass::PlainUtf8(1),
    );
    assert_eq!(narrow_rows.len(), 1);
    assert_eq!(
        narrow_rows[0].sa_tokens,
        vec![3_010, 3_011, 3_012, 3_013, 3_014, 3_015, 3_016, 3_017, 3_018, 3_019]
    );
    assert!(
        f64::from(narrow_rows[0].sa_hazard)
            < rt.match_len_hazard_in_regime(SaHazardRegime::Prose, 5),
        "FleetCorpus hazard prior must stay conservatively below Prose"
    );

    // Unscoped `sync_lane` fails closed (`fleet_scope = None`), NEVER attaching
    // to shared scope 0 even if default scope 0 has data.
    let default_seg: Vec<u32> = (4_000..4_032).collect();
    assert!(rt.ingest_fleet_corpus_segment(
        Some(DEFAULT_FLEET_CORPUS_SCOPE_ID),
        None,
        &default_seg
    ));
    let unscoped_prompt: Vec<u32> = (700..716).collect();
    rt.sync_lane(3, 4, &unscoped_prompt, &[]);
    let unscoped_drafts = [4_005i32, 4_006, 4_007, 4_008, 4_009];
    let unscoped_view = [SaLaneView {
        slot: 3,
        generation: 4,
        prompt_ids: &unscoped_prompt,
        out_ids: &[],
        base_ceiling: 6,
        legal_phase2_ceiling: 16,
        mask_policy: SaMaskPolicy::Unmasked,
    }];
    rt.build_midpoint_preview(
        &unscoped_drafts,
        5,
        6,
        5,
        16,
        10,
        &unscoped_view,
        None,
        65_536,
        |_| SaTokenClass::PlainUtf8(1),
        &mut preview,
    );
    assert!(
        !preview.any_sa_candidate,
        "unscoped sync_lane must fail closed (None), never reading default scope 0"
    );

    // Session delete purge clears only the deleted tenant salt's FleetCorpusSa.
    assert!(rt.ingest_fleet_corpus_segment(Some(other_scope), salt_other, &default_seg));
    assert_eq!(rt.purge_fleet_corpus_for_salt(salt_ember), 1);
    rt.build_midpoint_preview(
        &raw_drafts,
        5,
        6,
        5,
        16,
        10,
        &views,
        None,
        65_536,
        |_| SaTokenClass::PlainUtf8(1),
        &mut preview,
    );
    assert!(
        preview.sa_tokens(0).is_empty(),
        "purged tenant salt must immediately stop drafting deleted session tokens"
    );
}
