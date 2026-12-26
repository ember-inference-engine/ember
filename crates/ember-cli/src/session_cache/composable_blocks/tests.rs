use super::*;

fn synthetic_file_tokens(file_id: u32, len: usize) -> Vec<u32> {
    (0..len)
        .map(|i| file_id.saturating_mul(1_000_000) + (i as u32) + 7)
        .collect()
}

#[test]
fn reordered_128k_multi_file_repo_prompt_achieves_over_5x_effective_prefill_speedup() {
    let mut reg = ComposableMlaRegistry::default();
    let domain = [0xAAu8; 32];
    let tenant = Some([0x11u8; 32]);
    let page_tokens = 128usize;

    // 4 cached repo files totaling 112k tokens (875 pages), originally cached
    // in Agent 1's order [Sys(4k), FileA(32k), FileB(32k), FileC(48k)].
    let sys = synthetic_file_tokens(1, 4_096);
    let file_a = synthetic_file_tokens(2, 32_768);
    let file_b = synthetic_file_tokens(3, 32_768);
    let file_c = synthetic_file_tokens(4, 49_152);
    let new_task = synthetic_file_tokens(9, 4_096);

    let id_a = reg
        .register_block(RegisterComposableBlock {
            domain,
            tenant_hash: tenant,
            page_tokens,
            source_start_pos: 4_096,
            tokens: &file_a,
            kv_pages: (100..356).collect(),
            boundary_salience_offsets: vec![0, 1, 2, 3],
        })
        .unwrap()
        .expect("register file_a");
    let id_b = reg
        .register_block(RegisterComposableBlock {
            domain,
            tenant_hash: tenant,
            page_tokens,
            source_start_pos: 36_864,
            tokens: &file_b,
            kv_pages: (400..656).collect(),
            boundary_salience_offsets: vec![0, 1],
        })
        .unwrap()
        .expect("register file_b");
    let id_c = reg
        .register_block(RegisterComposableBlock {
            domain,
            tenant_hash: tenant,
            page_tokens,
            source_start_pos: 69_632,
            tokens: &file_c,
            kv_pages: (700..1_084).collect(),
            boundary_salience_offsets: vec![0, 1],
        })
        .unwrap()
        .expect("register file_c");
    assert!(id_a < id_b && id_b < id_c);

    // Agent 2 reads the EXACT SAME repo files in reversed order:
    // [Sys(4k), FileC(48k), FileA(32k), FileB(32k), NewTask(4k)] = 122,880 tokens!
    // Strict prefix cache hits ONLY `Sys` (4,096 tokens) and misses 118,784 tokens!
    let mut prompt = Vec::with_capacity(122_880);
    prompt.extend_from_slice(&sys);
    let c_start = prompt.len();
    prompt.extend_from_slice(&file_c);
    let c_end = prompt.len();
    let a_start = prompt.len();
    prompt.extend_from_slice(&file_a);
    let a_end = prompt.len();
    let b_start = prompt.len();
    prompt.extend_from_slice(&file_b);
    let b_end = prompt.len();
    prompt.extend_from_slice(&new_task);

    let spans = [
        PromptChunkSpan {
            start_token: c_start,
            end_token: c_end,
        },
        PromptChunkSpan {
            start_token: a_start,
            end_token: a_end,
        },
        PromptChunkSpan {
            start_token: b_start,
            end_token: b_end,
        },
    ];

    let plan = reg
        .plan_composable_splice(domain, tenant, page_tokens, &prompt, sys.len(), &spans)
        .expect("plan_composable_splice");

    assert!(plan.worth_splice);
    assert_eq!(plan.strict_prefix_tokens, 4_096);
    assert_eq!(plan.spliced_reuse_tokens, 32_768 + 32_768 + 49_152);
    assert_eq!(plan.cold_gap_tokens, 4_096);
    // All 3 reordered files need CoW destination k_pe pages + RoPE delta rotation!
    assert_eq!(plan.rope_rebase_pages, (32_768 + 32_768 + 49_152) / 128);
    assert_eq!(plan.total_cow_k_pe_pages_required, plan.rope_rebase_pages);
    // 88.9% c_kv stays 100% zero-copy while only 11.1% k_pe rotates into CoW pages!
    assert_eq!(plan.c_kv_zero_copy_bytes, plan.k_pe_rebase_bytes * 8);
    assert!(
        plan.effective_suffix_speedup_x >= 5.0,
        "expected >= 5.0x effective suffix speedup on reordered 122k repo, got {:.2}x",
        plan.effective_suffix_speedup_x
    );
    assert!(plan.net_savings_bps >= 8_000);

    // Check exact signed delta_pos AND CoW destination requirement on the 3 rebased blocks!
    let deltas: Vec<(i64, bool, usize)> = plan
        .ops
        .iter()
        .filter_map(|op| match op {
            SpliceOp::RebasedMlaBlock {
                delta_pos,
                needs_cow_k_pe_pages,
                cow_k_pe_pages_required,
                ..
            } => Some((*delta_pos, *needs_cow_k_pe_pages, *cow_k_pe_pages_required)),
            _ => None,
        })
        .collect();
    assert_eq!(
        deltas,
        vec![
            ((c_start as i64) - 69_632, true, 49_152 / 128), // FileC shifted earlier (-65,536)
            ((a_start as i64) - 4_096, true, 32_768 / 128),  // FileA shifted later (+49,152)
            ((b_start as i64) - 36_864, true, 32_768 / 128), // FileB shifted later (+49,152)
        ]
    );
}

#[test]
fn rope_delta_k_pe_oracle_is_exact_with_yarn_and_preserves_immutable_source() {
    let params = YarnRopeParams::deepseek_v3_default();
    let head_dim = params.head_dim;
    let yarn_inv_freq = compute_yarn_inv_freq(params).unwrap();
    let std_inv_freq = compute_standard_inv_freq(head_dim, params.rope_theta).unwrap();

    // Verify YaRN frequency scaling: high-frequency dims stay unscaled while
    // low-frequency dims scale by 1 / factor (1/40 on DeepSeek-V3/V4).
    assert!((yarn_inv_freq[0] - std_inv_freq[0]).abs() < 1e-12);
    assert!(
        (yarn_inv_freq[head_dim / 2 - 1] - std_inv_freq[head_dim / 2 - 1] / params.factor).abs()
            < 1e-12
    );

    let num_tokens = 16usize;
    let mut k_raw = vec![0.0f32; num_tokens * head_dim];
    for (idx, v) in k_raw.iter_mut().enumerate() {
        *v = (((idx * 37 + 13) % 97) as f32 - 48.0) * 0.05;
    }

    for (pos_src, pos_dst) in [
        (0usize, 0usize),
        (512, 65_536),
        (98_304, 4_096),
        (16_384, 131_072),
    ] {
        // Path A: encode directly at pos_dst from raw k_pe using YaRN inv_freq.
        let mut direct_dst = vec![0.0f32; k_raw.len()];
        apply_rope_delta_k_pe_f32(
            &k_raw,
            &mut direct_dst,
            head_dim,
            pos_dst as i64,
            &yarn_inv_freq,
        )
        .unwrap();

        // Path B: encode at pos_src into cached source buffer, then rebase OUT-OF-PLACE
        // into CoW destination buffer by delta_pos = pos_dst - pos_src!
        let mut cached_src = vec![0.0f32; k_raw.len()];
        apply_rope_delta_k_pe_f32(
            &k_raw,
            &mut cached_src,
            head_dim,
            pos_src as i64,
            &yarn_inv_freq,
        )
        .unwrap();
        let cached_src_snapshot = cached_src.clone();

        let delta = (pos_dst as i64) - (pos_src as i64);
        let mut cow_dst = vec![0.0f32; k_raw.len()];
        apply_rope_delta_k_pe_f32(&cached_src, &mut cow_dst, head_dim, delta, &yarn_inv_freq)
            .unwrap();

        // Shared cached source buffer MUST remain bit-for-bit untouched!
        assert_eq!(cached_src, cached_src_snapshot);

        let max_err = direct_dst
            .iter()
            .zip(cow_dst.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-4,
            "YaRN RoPE delta mismatch for {pos_src}->{pos_dst} (delta={delta}): max_err={max_err}"
        );
    }
}

#[test]
fn layer1_hkv_divergence_selector_keeps_warmup_and_top_k_outliers() {
    let mut deviations = vec![0.01f32; 64];
    deviations[12] = 4.2;
    deviations[37] = 9.5;
    deviations[58] = 6.1;
    deviations[2] = 0.001; // inside warmup [0..4]

    let picked = score_layer1_hkv_divergence_top_k(&deviations, 4, 7);
    assert_eq!(picked, vec![0, 1, 2, 3, 12, 37, 58]);
}

#[test]
fn domain_and_tenant_isolation_and_page_invalidation_fail_closed() {
    let mut reg = ComposableMlaRegistry::default();
    let domain_a = [0x10u8; 32];
    let domain_b = [0x20u8; 32];
    let tenant_a = Some([0xA1u8; 32]);
    let tenant_b = Some([0xB2u8; 32]);
    let file_tokens = synthetic_file_tokens(5, 1_024);

    reg.register_block(RegisterComposableBlock {
        domain: domain_a,
        tenant_hash: tenant_a,
        page_tokens: 128,
        source_start_pos: 0,
        tokens: &file_tokens,
        kv_pages: (10..18).collect(),
        boundary_salience_offsets: Vec::new(),
    })
    .unwrap()
    .expect("registered");

    let mut prompt = file_tokens.clone();
    prompt.push(999_999);
    let spans = [PromptChunkSpan {
        start_token: 0,
        end_token: 1_024,
    }];

    // Wrong tenant MUST miss!
    let cross_tenant = reg
        .plan_composable_splice(domain_a, tenant_b, 128, &prompt, 0, &spans)
        .unwrap();
    assert!(!cross_tenant.worth_splice);
    assert_eq!(cross_tenant.spliced_reuse_tokens, 0);

    // Wrong domain MUST miss!
    let cross_domain = reg
        .plan_composable_splice(domain_b, tenant_a, 128, &prompt, 0, &spans)
        .unwrap();
    assert!(!cross_domain.worth_splice);
    assert_eq!(cross_domain.spliced_reuse_tokens, 0);

    // Correct domain + tenant hits cleanly (and delta_pos == 0 -> needs_rope_rebase == false!).
    let ok = reg
        .plan_composable_splice(domain_a, tenant_a, 128, &prompt, 0, &spans)
        .unwrap();
    assert!(ok.worth_splice);
    assert_eq!(ok.rope_rebase_pages, 0);
    assert_eq!(ok.k_pe_rebase_bytes, 0);

    // Evicting one physical KV page invalidates the block immediately.
    assert_eq!(reg.invalidate_page_ids(&[14]), 1);
    assert_eq!(reg.stats().live_blocks, 0);
    let after_evict = reg
        .plan_composable_splice(domain_a, tenant_a, 128, &prompt, 0, &spans)
        .unwrap();
    assert!(!after_evict.worth_splice);
}

#[test]
fn lru_eviction_skips_pinned_blocks_and_cost_gate_rejects_tiny_savings() {
    let cfg = ComposableMlaConfig {
        max_blocks: 2,
        max_total_pages: 16,
        min_splice_pages: 4,
        min_net_savings_bps: 3_500,
        ..ComposableMlaConfig::default()
    };
    let mut reg = ComposableMlaRegistry::new(cfg).unwrap();
    let domain = [0x77u8; 32];
    let b1 = synthetic_file_tokens(1, 512);
    let b2 = synthetic_file_tokens(2, 512);
    let b3 = synthetic_file_tokens(3, 512);

    let id1 = reg
        .register_block(RegisterComposableBlock {
            domain,
            tenant_hash: None,
            page_tokens: 128,
            source_start_pos: 0,
            tokens: &b1,
            kv_pages: vec![1, 2, 3, 4],
            boundary_salience_offsets: Vec::new(),
        })
        .unwrap()
        .unwrap();
    let id2 = reg
        .register_block(RegisterComposableBlock {
            domain,
            tenant_hash: None,
            page_tokens: 128,
            source_start_pos: 512,
            tokens: &b2,
            kv_pages: vec![5, 6, 7, 8],
            boundary_salience_offsets: Vec::new(),
        })
        .unwrap()
        .unwrap();

    // Pin id1 so inserting id3 evicts unpinned id2 instead of older pinned id1!
    assert!(reg.pin_block(id1));
    let id3 = reg
        .register_block(RegisterComposableBlock {
            domain,
            tenant_hash: None,
            page_tokens: 128,
            source_start_pos: 1_024,
            tokens: &b3,
            kv_pages: vec![9, 10, 11, 12],
            boundary_salience_offsets: Vec::new(),
        })
        .unwrap()
        .unwrap();
    assert_ne!(id3, id2);
    assert_eq!(reg.stats().evictions_total, 1);

    // Pin id3 as well -> inserting a 4th block fails closed (None) without evicting pinned blocks!
    assert!(reg.pin_block(id3));
    let b4 = synthetic_file_tokens(4, 512);
    assert!(reg
        .register_block(RegisterComposableBlock {
            domain,
            tenant_hash: None,
            page_tokens: 128,
            source_start_pos: 2_048,
            tokens: &b4,
            kv_pages: vec![13, 14, 15, 16],
            boundary_salience_offsets: Vec::new(),
        })
        .unwrap()
        .is_none());

    // Cost gate: 512 reused tokens inside a 4,096-token cold prompt (~11% savings < 35%) -> rejected!
    let mut big_cold = b1.clone();
    big_cold.extend_from_slice(&synthetic_file_tokens(99, 3_584));
    let plan = reg
        .plan_composable_splice(
            domain,
            None,
            128,
            &big_cold,
            0,
            &[PromptChunkSpan {
                start_token: 0,
                end_token: 512,
            }],
        )
        .unwrap();
    assert!(!plan.worth_splice);
    assert_eq!(reg.stats().splice_plans_rejected_cost, 1);
}

#[test]
fn post_rope_compressed_dsv41_layout_is_rejected_fail_closed() {
    let bad_cfg = ComposableMlaConfig {
        kv_format: MlaKvFormat::PostRopeCompressedRatio2,
        ..ComposableMlaConfig::default()
    };
    let err = ComposableMlaRegistry::new(bad_cfg)
        .expect_err("DSV4.1 post-RoPE ratio-2 compressed KV format must be rejected fail-closed");
    let msg = err.to_string();
    assert!(msg.contains("DecoupledNoPeCkvKpe"), "{msg}");
    assert!(msg.contains("DeepSeek-V4.1"), "{msg}");
}

#[test]
fn lru_queue_compacts_under_repeated_hits_invalidations_and_tenant_purges() {
    let mut reg = ComposableMlaRegistry::new(ComposableMlaConfig {
        max_blocks: 1_024,
        max_total_pages: 65_536,
        min_splice_pages: 4,
        ..ComposableMlaConfig::default()
    })
    .unwrap();
    let domain = [0x33u8; 32];
    let tenant = Some([0x44u8; 32]);
    let block = synthetic_file_tokens(7, 512);

    // Hammer 1,000 repeated cache touches well below `max_blocks`: lru_queue must stay bounded!
    for _ in 0..1_000 {
        let _ = reg
            .register_block(RegisterComposableBlock {
                domain,
                tenant_hash: tenant,
                page_tokens: 128,
                source_start_pos: 0,
                tokens: &block,
                kv_pages: vec![10, 11, 12, 13],
                boundary_salience_offsets: Vec::new(),
            })
            .unwrap()
            .expect("hit");
        assert!(
            reg.lru_queue_len() <= reg.stats().live_blocks * 2 + 64,
            "lru_queue leaked unboundedly: len={} live={}",
            reg.lru_queue_len(),
            reg.stats().live_blocks
        );
    }

    // Repeated insert + tenant purge cycles well below capacity also stay bounded!
    for round in 0..200u32 {
        let mut tenant_bytes = [0xAAu8; 32];
        tenant_bytes[0] = round as u8;
        let tok = synthetic_file_tokens(100 + round, 512);
        let base = 1_000 + u64::from(round) * 4;
        reg.register_block(RegisterComposableBlock {
            domain,
            tenant_hash: Some(tenant_bytes),
            page_tokens: 128,
            source_start_pos: 0,
            tokens: &tok,
            kv_pages: vec![base, base + 1, base + 2, base + 3],
            boundary_salience_offsets: Vec::new(),
        })
        .unwrap()
        .expect("insert");
        assert_eq!(reg.purge_tenant(tenant_bytes), 1);
        assert!(
            reg.lru_queue_len() <= reg.stats().live_blocks * 2 + 64,
            "lru_queue leaked after purge_tenant: len={} live={}",
            reg.lru_queue_len(),
            reg.stats().live_blocks
        );
    }
}

#[test]
fn unfulfillable_pinned_page_budget_does_not_evict_resident_unpinned_blocks() {
    let mut reg = ComposableMlaRegistry::new(ComposableMlaConfig {
        max_blocks: 4,
        max_total_pages: 10,
        min_splice_pages: 4,
        ..ComposableMlaConfig::default()
    })
    .unwrap();
    let domain = [0x51u8; 32];
    let blk_a = synthetic_file_tokens(10, 512);
    let blk_b = synthetic_file_tokens(20, 512);
    let blk_big = synthetic_file_tokens(30, 1_024);

    let id_a = reg
        .register_block(RegisterComposableBlock {
            domain,
            tenant_hash: None,
            page_tokens: 128,
            source_start_pos: 0,
            tokens: &blk_a,
            kv_pages: vec![1, 2, 3, 4],
            boundary_salience_offsets: Vec::new(),
        })
        .unwrap()
        .expect("insert A");
    let id_b = reg
        .register_block(RegisterComposableBlock {
            domain,
            tenant_hash: None,
            page_tokens: 128,
            source_start_pos: 512,
            tokens: &blk_b,
            kv_pages: vec![5, 6, 7, 8],
            boundary_salience_offsets: Vec::new(),
        })
        .unwrap()
        .expect("insert B");

    assert!(reg.pin_block(id_a));
    assert_eq!(reg.pinned_counts(), (1, 4));
    assert_eq!(reg.stats().live_blocks, 2);
    assert_eq!(reg.stats().live_pages, 8);

    // Incoming 8-page block fits under `max_total_pages = 10` on its own, but
    // `pinned_pages (4) + 8 = 12 > 10` cannot succeed without evicting pinned A.
    // Must fail closed BEFORE evicting resident unpinned block B.
    let res = reg
        .register_block(RegisterComposableBlock {
            domain,
            tenant_hash: None,
            page_tokens: 128,
            source_start_pos: 1_024,
            tokens: &blk_big,
            kv_pages: vec![10, 11, 12, 13, 14, 15, 16, 17],
            boundary_salience_offsets: Vec::new(),
        })
        .unwrap();
    assert!(res.is_none());
    assert_eq!(reg.stats().evictions_total, 0);
    assert_eq!(reg.stats().live_blocks, 2);
    assert_eq!(reg.stats().live_pages, 8);

    // Block B must still be resident (re-register returns the existing ID with no new insert).
    let inserts_before = reg.stats().inserts_total;
    let id_b_again = reg
        .register_block(RegisterComposableBlock {
            domain,
            tenant_hash: None,
            page_tokens: 128,
            source_start_pos: 512,
            tokens: &blk_b,
            kv_pages: vec![5, 6, 7, 8],
            boundary_salience_offsets: Vec::new(),
        })
        .unwrap()
        .expect("B still cached");
    assert_eq!(id_b_again, id_b);
    assert_eq!(reg.stats().inserts_total, inserts_before);
}

#[test]
fn skipping_pinned_blocks_preserves_lru_eviction_order_after_unpin() {
    let mut reg = ComposableMlaRegistry::new(ComposableMlaConfig {
        max_blocks: 3,
        max_total_pages: 64,
        min_splice_pages: 4,
        ..ComposableMlaConfig::default()
    })
    .unwrap();
    let domain = [0x62u8; 32];
    let mk = |seed: u32| synthetic_file_tokens(seed, 512);
    let blk_a = mk(1);
    let blk_b = mk(2);
    let blk_c = mk(3);
    let blk_d = mk(4);
    let blk_e = mk(5);

    let insert = |reg: &mut ComposableMlaRegistry, tok: &[u32], base: u64| {
        reg.register_block(RegisterComposableBlock {
            domain,
            tenant_hash: None,
            page_tokens: 128,
            source_start_pos: 0,
            tokens: tok,
            kv_pages: vec![base, base + 1, base + 2, base + 3],
            boundary_salience_offsets: Vec::new(),
        })
        .unwrap()
        .expect("insert")
    };

    let id_a = insert(&mut reg, &blk_a, 1);
    let _id_b = insert(&mut reg, &blk_b, 10);
    let id_c = insert(&mut reg, &blk_c, 20);

    // Double-pin A (oldest block) and verify pin accounting does not double-count.
    assert!(reg.pin_block(id_a));
    assert!(reg.pin_block(id_a));
    assert_eq!(reg.pinned_counts(), (1, 4));

    // Inserting D skips pinned A and evicts B. Resident: A (oldest), C, D (newest).
    let id_d = insert(&mut reg, &blk_d, 30);
    assert_eq!(reg.stats().evictions_total, 1);

    // First unpin leaves A still pinned; second unpin releases A; third is a safe no-op.
    assert!(reg.unpin_block(id_a));
    assert_eq!(reg.pinned_counts(), (1, 4));
    assert!(reg.unpin_block(id_a));
    assert_eq!(reg.pinned_counts(), (0, 0));
    assert!(reg.unpin_block(id_a));
    assert_eq!(reg.pinned_counts(), (0, 0));

    // Inserting E must now evict A (the oldest block), NOT newer C or D.
    let _id_e = insert(&mut reg, &blk_e, 40);
    assert_eq!(reg.stats().evictions_total, 2);

    let inserts_before = reg.stats().inserts_total;
    assert_eq!(insert(&mut reg, &blk_c, 20), id_c);
    assert_eq!(insert(&mut reg, &blk_d, 30), id_d);
    assert_eq!(
        reg.stats().inserts_total,
        inserts_before,
        "C and D must remain resident after A is evicted"
    );

    // Confirm A was the block evicted (re-registering A allocates a fresh ID).
    let id_a_reborn = insert(&mut reg, &blk_a, 1);
    assert_ne!(id_a_reborn, id_a);
}

#[test]
fn invalidate_page_ids_and_purge_tenant_release_pinned_capacity_accounting() {
    let mut reg = ComposableMlaRegistry::new(ComposableMlaConfig {
        max_blocks: 4,
        max_total_pages: 8,
        min_splice_pages: 4,
        ..ComposableMlaConfig::default()
    })
    .unwrap();
    let domain = [0x73u8; 32];
    let tenant_1 = Some([0x11u8; 32]);
    let tenant_2 = Some([0x22u8; 32]);
    let blk_1 = synthetic_file_tokens(41, 512);
    let blk_2 = synthetic_file_tokens(42, 512);
    let blk_big = synthetic_file_tokens(43, 1_024);

    // 1. Pinned block removed by `invalidate_page_ids` releases pinned capacity.
    let id_1 = reg
        .register_block(RegisterComposableBlock {
            domain,
            tenant_hash: tenant_1,
            page_tokens: 128,
            source_start_pos: 0,
            tokens: &blk_1,
            kv_pages: vec![100, 101, 102, 103],
            boundary_salience_offsets: Vec::new(),
        })
        .unwrap()
        .expect("insert 1");
    assert!(reg.pin_block(id_1));
    assert_eq!(reg.pinned_counts(), (1, 4));
    assert!(reg
        .register_block(RegisterComposableBlock {
            domain,
            tenant_hash: None,
            page_tokens: 128,
            source_start_pos: 0,
            tokens: &blk_big,
            kv_pages: vec![200, 201, 202, 203, 204, 205, 206, 207],
            boundary_salience_offsets: Vec::new(),
        })
        .unwrap()
        .is_none());

    assert_eq!(reg.invalidate_page_ids(&[102]), 1);
    assert_eq!(reg.pinned_counts(), (0, 0));
    let big_id = reg
        .register_block(RegisterComposableBlock {
            domain,
            tenant_hash: None,
            page_tokens: 128,
            source_start_pos: 0,
            tokens: &blk_big,
            kv_pages: vec![200, 201, 202, 203, 204, 205, 206, 207],
            boundary_salience_offsets: Vec::new(),
        })
        .unwrap()
        .expect("big insert succeeds once pinned pages are invalidated");
    assert!(reg.invalidate_page_ids(&[200]) == 1 && big_id > 0);

    // 2. Pinned block removed by `purge_tenant` releases pinned capacity.
    let id_2 = reg
        .register_block(RegisterComposableBlock {
            domain,
            tenant_hash: tenant_2,
            page_tokens: 128,
            source_start_pos: 0,
            tokens: &blk_2,
            kv_pages: vec![300, 301, 302, 303],
            boundary_salience_offsets: Vec::new(),
        })
        .unwrap()
        .expect("insert 2");
    assert!(reg.pin_block(id_2));
    assert_eq!(reg.pinned_counts(), (1, 4));
    assert_eq!(reg.purge_tenant([0x22u8; 32]), 1);
    assert_eq!(reg.pinned_counts(), (0, 0));
    assert!(reg
        .register_block(RegisterComposableBlock {
            domain,
            tenant_hash: None,
            page_tokens: 128,
            source_start_pos: 0,
            tokens: &blk_big,
            kv_pages: vec![400, 401, 402, 403, 404, 405, 406, 407],
            boundary_salience_offsets: Vec::new(),
        })
        .unwrap()
        .is_some());
}
