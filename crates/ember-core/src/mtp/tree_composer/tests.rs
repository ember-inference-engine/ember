use super::*;

#[test]
fn shared_prefix_deduplicates_dspark_and_fleet_sa_and_grafts_at_divergence() {
    // Grammar forces token 10.
    // DSpark proposes [10, 20, 30, 40] with runner-up 41 (p=0.30) at step 3.
    // FleetCorpusSa proposes [10, 20, 99, 100, 101] -> agrees on 10, 20 then diverges at node 2!
    let dspark = [
        DsparkDraftStep {
            token_id: 10,
            prob: 0.99,
            runner_up_token_id: None,
            runner_up_prob: 0.0,
        },
        DsparkDraftStep {
            token_id: 20,
            prob: 0.85,
            runner_up_token_id: Some(21),
            runner_up_prob: 0.10, // below 0.15 cutoff -> pruned
        },
        DsparkDraftStep {
            token_id: 30,
            prob: 0.65,
            runner_up_token_id: Some(31),
            runner_up_prob: 0.25,
        },
        DsparkDraftStep {
            token_id: 40,
            prob: 0.60,
            runner_up_token_id: Some(41),
            runner_up_prob: 0.30,
        },
    ];
    let tree = compose_narrow_verify_tree(
        1,
        &[10],
        &dspark,
        &[10, 20, 99, 100, 101],
        0.75,
        TreeComposerConfig::default(),
    )
    .expect("compose tree");

    // Expected nodes:
    // 0: root=1 (p=-1, d=0)
    // 1: grammar=10 (p=0, d=1)
    // 2: dspark=20 (p=1, d=2)
    // 3: dspark=30 (p=2, d=3)
    // 4: dspark=40 (p=3, d=4)
    // 5: sa=99     (p=2, d=3)  <-- grafted at node 2!
    // 6: sa=100    (p=5, d=4)
    // 7: sa=101    (p=6, d=5)
    // 8: fork=31   (p=2, d=3)  <-- higher marginal reach EV (0.85 * 0.25 = 0.2125)
    // 9: fork=41   (p=3, d=4)  <-- lower marginal reach EV  (0.5525 * 0.30 = 0.16575)
    assert_eq!(tree.width(), 10);
    assert_eq!(tree.parents, vec![-1, 0, 1, 2, 3, 2, 5, 6, 2, 3]);
    assert_eq!(tree.positions_delta, vec![0, 1, 2, 3, 4, 3, 4, 5, 3, 4]);
    assert_eq!(tree.nodes[8].token_id, 31);
    assert_eq!(tree.nodes[9].token_id, 41);
    assert_eq!(tree.deduplicated_prefix_hits, 3); // tok 10 (dspark), tok 10 & 20 (sa)
    assert_eq!(tree.leaf_count, 4); // nodes 4, 7, 8, 9

    // Verify ancestor mask for SA leaf node 7 (path 0 -> 1 -> 2 -> 5 -> 6 -> 7).
    let expected_mask_7 = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 5) | (1 << 6) | (1 << 7);
    assert_eq!(tree.ancestor_masks[7], expected_mask_7);

    // Verify (W, W) causal matrix matches bitmasks exactly and isolates sibling branches.
    let mat = tree.expand_causal_mask_matrix();
    let w = tree.width();
    assert!(mat[7 * w + 5]); // node 7 attends to SA parent 5
    assert!(!mat[7 * w + 3]); // node 7 MUST NOT attend to DSpark sibling 3
    assert!(!mat[4 * w + 5]); // DSpark node 4 MUST NOT attend to SA sibling 5

    // Verify race-free KV compaction on SA winning path [0, 1, 2, 5, 6, 7]:
    // 0, 1, 2 already in place; 5->3, 6->4, 7->5 (every move satisfies src > dst!).
    let moves = tree
        .plan_kv_compaction(&[0, 1, 2, 5, 6, 7])
        .expect("compaction moves");
    assert_eq!(
        moves,
        vec![
            KvCompactionMove {
                src_slot: 5,
                dst_slot: 3
            },
            KvCompactionMove {
                src_slot: 6,
                dst_slot: 4
            },
            KvCompactionMove {
                src_slot: 7,
                dst_slot: 5
            },
        ]
    );
    assert!(moves.iter().all(|m| m.src_slot > m.dst_slot));
}

#[test]
fn strict_w16_cap_and_config_validation_hold() {
    let long_dspark: Vec<DsparkDraftStep> = (100u32..112)
        .map(|t| DsparkDraftStep {
            token_id: t,
            prob: 0.7,
            runner_up_token_id: Some(t + 100),
            runner_up_prob: 0.2,
        })
        .collect();
    let long_sa: Vec<u32> = (500u32..520).collect();

    let tree = compose_narrow_verify_tree(
        1,
        &[],
        &long_dspark,
        &long_sa,
        0.8,
        TreeComposerConfig::default(),
    )
    .expect("capped W16 tree");
    assert_eq!(tree.width(), MAX_NARROW_TREE_WIDTH);
    assert!(tree.positions_delta.iter().all(|&d| d <= 15));

    // Invalid configs fail closed with typed Format errors.
    assert!(compose_narrow_verify_tree(
        1,
        &[],
        &[],
        &[],
        0.5,
        TreeComposerConfig {
            max_width: 17,
            ..TreeComposerConfig::default()
        }
    )
    .is_err());
    assert!(compose_narrow_verify_tree(
        1,
        &[],
        &[],
        &[],
        0.5,
        TreeComposerConfig {
            max_depth: 16,
            ..TreeComposerConfig::default()
        }
    )
    .is_err());
}

#[test]
fn multi_branch_tree_verification_is_lossless_and_beats_linear_drafting() {
    // 4-token toy vocabulary {0, 1, 2, 3}.
    // At root 0, target distribution strongly favors token 2 (p=0.55) and token 1 (p=0.35),
    // while DSpark's primary guesses token 1 (q=[0.05, 0.70, 0.20, 0.05]) and FleetCorpusSa
    // proposes branch [2, 3] (exact match from another agent!).
    let dspark = [DsparkDraftStep {
        token_id: 1,
        prob: 0.70,
        runner_up_token_id: None,
        runner_up_prob: 0.0,
    }];
    let tree = compose_narrow_verify_tree(
        0,
        &[],
        &dspark,
        &[2, 3],
        0.85,
        TreeComposerConfig::default(),
    )
    .expect("compose 4-node tree");
    // Nodes: 0 (root), 1 (dspark=1, p=0), 2 (sa=2, p=0), 3 (sa=3, p=2).
    assert_eq!(tree.width(), 4);
    assert_eq!(tree.parents, vec![-1, 0, 0, 2]);

    // Tree EV strictly beats linear 1-token DSpark chain.
    let linear_tree =
        compose_narrow_verify_tree(0, &[], &dspark, &[], 0.0, TreeComposerConfig::default())
            .unwrap();
    assert!(tree.expected_tokens_per_step() > linear_tree.expected_tokens_per_step());

    let p_root = [0.05, 0.35, 0.55, 0.05];
    let p_after = [
        [0.25, 0.25, 0.25, 0.25], // after 0
        [0.10, 0.10, 0.20, 0.60], // after 1
        [0.05, 0.05, 0.10, 0.80], // after 2 (strongly favors SA follow-up token 3!)
        [0.25, 0.25, 0.25, 0.25], // after 3
    ];
    let p_after_23 = [0.25, 0.25, 0.25, 0.25];
    let q_dspark = [0.05, 0.70, 0.20, 0.05];

    // Monte Carlo exactness check: on each trial, DSpark draws its primary proposal
    // from q_dspark while FleetCorpusSa deterministically proposes [2, 3].
    // The resulting hybrid tree MUST preserve exact target distribution p_root (TVD < 0.02)!
    let mut state = 0x517C_C1B7_2722_0A95u64;
    let mut next_u = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 11) as f64) / ((1u64 << 53) as f64)
    };

    let trials = 20_000usize;
    let mut first_tok_counts = [0usize; 4];
    let mut total_emitted = 0usize;
    let mut sa_branch_wins = 0usize;

    for _ in 0..trials {
        // Draw primary DSpark token from q_dspark.
        let r = next_u();
        let mut acc = 0.0;
        let mut dspark_tok = 3u32;
        for (tok, &q) in q_dspark.iter().enumerate() {
            acc += q;
            if r < acc {
                dspark_tok = tok as u32;
                break;
            }
        }
        let trial_dspark = [DsparkDraftStep {
            token_id: dspark_tok,
            prob: q_dspark[dspark_tok as usize],
            runner_up_token_id: None,
            runner_up_prob: 0.0,
        }];
        let trial_tree = compose_narrow_verify_tree(
            0,
            &[],
            &trial_dspark,
            &[2, 3],
            0.85,
            TreeComposerConfig::default(),
        )
        .unwrap();

        let mut target_probs: Vec<&[f64]> = Vec::with_capacity(trial_tree.width());
        let mut draft_probs: Vec<Option<&[f64]>> = Vec::with_capacity(trial_tree.width());
        for (idx, node) in trial_tree.nodes.iter().enumerate() {
            if idx == 0 {
                target_probs.push(&p_root);
                draft_probs.push(None);
            } else if idx == 1 {
                // Node 1 is always DSpark's probabilistic draw from q_dspark.
                target_probs.push(&p_after[node.token_id as usize]);
                draft_probs.push(Some(&q_dspark));
            } else if node.position_delta == 1 {
                // Grafted SA token 2 at root.
                target_probs.push(&p_after[node.token_id as usize]);
                draft_probs.push(None);
            } else {
                // Depth-2 SA continuation token 3 after token 2.
                target_probs.push(&p_after_23);
                draft_probs.push(None);
            }
        }

        let u_nodes: Vec<f64> = (0..trial_tree.width()).map(|_| next_u()).collect();
        let u_final = next_u();
        let res = trial_tree
            .verify_lossless(&target_probs, &draft_probs, &u_nodes, u_final)
            .expect("verify lossless");
        first_tok_counts[res.emitted_tokens[0]] += 1;
        total_emitted += res.emitted_tokens.len();
        if res.emitted_tokens.len() >= 3 && res.emitted_tokens[0] == 2 && res.emitted_tokens[1] == 3
        {
            sa_branch_wins += 1;
            // When DSpark didn't draw 2, SA path is [0, 2, 3] requiring moves 2->1 and 3->2.
            if dspark_tok != 2 {
                assert_eq!(res.accepted_path, vec![0, 2, 3]);
                assert_eq!(
                    res.kv_compaction,
                    vec![
                        KvCompactionMove {
                            src_slot: 2,
                            dst_slot: 1
                        },
                        KvCompactionMove {
                            src_slot: 3,
                            dst_slot: 2
                        },
                    ]
                );
            }
        }
    }

    // Total Variation Distance between empirical first-token distribution and exact p_root must be tiny.
    let tvd: f64 = 0.5
        * first_tok_counts
            .iter()
            .zip(p_root.iter())
            .map(|(&cnt, &p)| ((cnt as f64 / trials as f64) - p).abs())
            .sum::<f64>();
    assert!(
        tvd < 0.02,
        "lossless tree verification violated target distribution: TVD={tvd:.4}"
    );
    assert!(sa_branch_wins > 6_000, "expected frequent SA branch wins");
    assert!(
        (total_emitted as f64 / trials as f64) > 2.1,
        "multi-branch tree should average > 2.1 emitted tokens/step"
    );
}

#[test]
fn expected_tokens_caps_sibling_mass_sanitizes_nan_and_ranks_runner_ups_by_marginal_ev() {
    // Sibling mass capping: root has DSpark primary (p=0.70) and SA sibling (p=0.85).
    // Depth-1 sibling sum must be capped at 1.0 (0.70 + 0.30), never 1.55!
    let dspark = [DsparkDraftStep {
        token_id: 1,
        prob: 0.70,
        runner_up_token_id: None,
        runner_up_prob: f64::NAN, // NaN must sanitize to 0.0 and never leak!
    }];
    let tree =
        compose_narrow_verify_tree(0, &[], &dspark, &[2], 0.85, TreeComposerConfig::default())
            .unwrap();
    let ev = tree.expected_tokens_per_step();
    assert!(ev.is_finite());
    assert!(
        (ev - 2.0).abs() < 1e-9,
        "depth-1 sibling conditional mass must cap at 1.0 (EV=1+1.0=2.0), got {ev}"
    );

    // NaN priors on primary / SA must sanitize cleanly to 0.0 (never poison EV with NaN).
    let nan_tree = compose_narrow_verify_tree(
        0,
        &[],
        &[DsparkDraftStep {
            token_id: 10,
            prob: f64::NAN,
            runner_up_token_id: Some(11),
            runner_up_prob: f64::NAN,
        }],
        &[20],
        f64::INFINITY,
        TreeComposerConfig::default(),
    )
    .unwrap();
    assert!(nan_tree.expected_tokens_per_step().is_finite());
    assert!((nan_tree.expected_tokens_per_step() - 1.0).abs() < 1e-9);

    // Phase 4 marginal reach EV: a 0.25 runner-up at root (path_prob=1.0, EV=0.25)
    // MUST beat a 0.30 runner-up at depth 4 (path_prob=0.5^4=0.0625, EV=0.01875)
    // when only 1 tree slot remains!
    let chain = [
        DsparkDraftStep {
            token_id: 10,
            prob: 0.5,
            runner_up_token_id: Some(11),
            runner_up_prob: 0.25, // marginal EV = 1.0 * 0.25 = 0.25
        },
        DsparkDraftStep {
            token_id: 20,
            prob: 0.5,
            runner_up_token_id: None,
            runner_up_prob: 0.0,
        },
        DsparkDraftStep {
            token_id: 30,
            prob: 0.5,
            runner_up_token_id: None,
            runner_up_prob: 0.0,
        },
        DsparkDraftStep {
            token_id: 40,
            prob: 0.5,
            runner_up_token_id: None,
            runner_up_prob: 0.0,
        },
        DsparkDraftStep {
            token_id: 50,
            prob: 0.5,
            runner_up_token_id: Some(51),
            runner_up_prob: 0.30, // marginal EV = 0.0625 * 0.30 = 0.01875
        },
    ];
    let capped = compose_narrow_verify_tree(
        0,
        &[],
        &chain,
        &[],
        0.0,
        TreeComposerConfig {
            max_width: 7, // root + 5 primary + room for ONLY 1 runner-up!
            max_depth: 6,
            ..TreeComposerConfig::default()
        },
    )
    .unwrap();
    assert_eq!(capped.width(), 7);
    assert_eq!(capped.nodes[6].token_id, 11);
    assert_eq!(capped.nodes[6].parent, 0);
}

#[test]
fn grammar_forced_positions_reject_illegal_siblings_and_support_post_dspark_sa_attachment() {
    // Grammar forces [10, 20]. DSpark disagrees at step 0 (proposes 99 with runner-up 98).
    // Phase 2 MUST NOT allocate any p=0 sibling under root 0!
    let illegal_dspark = [
        DsparkDraftStep {
            token_id: 99,
            prob: 0.80,
            runner_up_token_id: Some(98),
            runner_up_prob: 0.20,
        },
        DsparkDraftStep {
            token_id: 100,
            prob: 0.70,
            runner_up_token_id: None,
            runner_up_prob: 0.0,
        },
    ];
    // FromRoot SA proposing [99, 100] also disagrees with forced token 10 -> skipped!
    let pruned = compose_narrow_verify_tree(
        0,
        &[10, 20],
        &illegal_dspark,
        &[99, 100],
        0.8,
        TreeComposerConfig::default(),
    )
    .unwrap();
    assert_eq!(pruned.width(), 3);
    assert_eq!(
        pruned.nodes.iter().map(|n| n.token_id).collect::<Vec<_>>(),
        vec![0, 10, 20]
    );

    // Post-DSpark SA attachment (`AfterPrimaryTip`) appends SA directly onto the
    // end of the valid grammar + DSpark chain without prepending DSpark tokens!
    let agreeing_dspark = [
        DsparkDraftStep {
            token_id: 10,
            prob: 0.99,
            runner_up_token_id: Some(11), // forced position -> runner-up skipped!
            runner_up_prob: 0.30,
        },
        DsparkDraftStep {
            token_id: 20,
            prob: 0.99,
            runner_up_token_id: None,
            runner_up_prob: 0.0,
        },
        DsparkDraftStep {
            token_id: 30,
            prob: 0.80,
            runner_up_token_id: None,
            runner_up_prob: 0.0,
        },
    ];
    let post_tip = compose_narrow_verify_tree_at(
        0,
        &[10, 20],
        &agreeing_dspark,
        &[40, 41],
        0.85,
        SaAttachmentPoint::AfterPrimaryTip,
        TreeComposerConfig::default(),
    )
    .unwrap();
    // 0 -> 10 (grammar) -> 20 (grammar) -> 30 (dspark) -> 40 (sa) -> 41 (sa).
    // No illegal runner-up 11 at forced root!
    assert_eq!(post_tip.width(), 6);
    assert_eq!(
        post_tip
            .nodes
            .iter()
            .map(|n| n.token_id)
            .collect::<Vec<_>>(),
        vec![0, 10, 20, 30, 40, 41]
    );
    assert_eq!(post_tip.parents, vec![-1, 0, 1, 2, 3, 4]);
    assert_eq!(post_tip.nodes[4].source, TreeSourceKind::FleetCorpusSa);
    assert_eq!(post_tip.nodes[5].source, TreeSourceKind::FleetCorpusSa);
}

#[test]
fn max_width_one_accepts_max_depth_zero_and_rejects_nonzero_depth() {
    let ok_cfg = TreeComposerConfig {
        max_width: 1,
        max_depth: 0,
        ..TreeComposerConfig::default()
    };
    let root_only = compose_narrow_verify_tree(42, &[10], &[], &[20], 0.9, ok_cfg).unwrap();
    assert_eq!(root_only.width(), 1);
    assert_eq!(root_only.parents, vec![-1]);
    assert_eq!(root_only.ancestor_masks, vec![1]);
    assert_eq!(root_only.leaf_count, 1);
    assert!((root_only.expected_tokens_per_step() - 1.0).abs() < 1e-12);

    let bad_cfg = TreeComposerConfig {
        max_width: 1,
        max_depth: 1,
        ..TreeComposerConfig::default()
    };
    assert!(bad_cfg.validate().is_err());
}
