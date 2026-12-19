//! End-to-end tests for structural shared-head selection (large single-system
//! harnesses and multi-user shared repository contexts) and dual-checkpoint
//! cold-prefill KV-page conservation on the real `Serving` + `PagePool` cache.

use super::*;
use crate::contract_stage::dual_checkpoint::{
    dual_checkpoint_mtp_prefill_ladder, stage_dual_checkpoint_ladder, DualCheckpointSpec,
};
use crate::contract_stage::{terminal_39dbfb93_contract, with_prefill_chunk_cap, PackageContracts};
use crate::serve::agent_conformance;
use crate::serve::tests::{declare_restore_graph, pooled_hit_serving};
use ember_core::contract::ContractInput;
use ember_core::plan::{BufferBinding, LoadPlan};
use ember_core::stage::Sampling;
use ember_core::stage_contract::indexing;
use serde_json::json;

fn admit_dsml_chat(serving: &Serving, req: &serde_json::Value) -> ChatInput {
    match chat_input_with_raw(
        serving,
        &serving.tokenizer,
        req,
        "/v1/chat/completions",
        None,
        true,
    )
    .expect("chat_input_with_raw succeeds")
    {
        super::super::raw_body_cache::ChatInputRawOutcome::Admitted(input, _hint) => input,
        super::super::raw_body_cache::ChatInputRawOutcome::Fallback => {
            unreachable!("full chat_input_with_raw never returns Fallback")
        }
    }
}

/// End-to-end check through `chat_input_with_raw` with the frozen DeepSeek V4.1
/// tokenizer and DSML renderer:
/// 1) Bare single-system first turns (`[system, user]`, whether large or tiny)
///    preserve `shared_head == false` and their full `own_session_boundary` on
///    single-checkpoint paths (avoiding any `omp` Turn-1 -> Turn-2 boundary
///    regression), while large single-system prompts (`>= 4` pages) still
///    qualify as a [`DualCheckpointSpec`] primary boundary.
/// 2) Multi-user shared repo context (`[system, user(repo), user(task)]`)
///    promotes the shared repo-context boundary on both initial miss and
///    subsequent `ExactTokenized` cache hit, and lets sibling tasks share the
///    exact same page-aligned prefix.
/// 3) Turn 2 (`has_assistant == true`) never forces `shared_head`.
#[test]
fn chat_input_structural_shared_head_covers_single_system_and_multi_user_context() {
    let (serving, _) = agent_conformance::trace_serving_at_dsv41(128);
    let page = serving.page_tokens;
    assert_eq!(page, 128);

    // 1. Large bare single-system prompt (~800 tokens >= 512) + task (~160 tokens):
    //    single-checkpoint path preserves `own_session_boundary` (`shared_head == false`),
    //    while `DualCheckpointSpec` captures BOTH the leading system head and own boundary.
    let large_system = "Follow all coding agent rules, verify every patch against unit tests, \
                        keep APIs backwards compatible, and report exact file paths.\n"
        .repeat(48);
    let long_task =
        "Inspect serve/chat.rs, audit shared_head selection, and check every edge case. "
            .repeat(16);
    let req_large_single = json!({
        "messages": [
            {"role": "system", "content": large_system},
            {"role": "user", "content": long_task}
        ],
        "max_tokens": 64
    });
    let in_large_single = admit_dsml_chat(&serving, &req_large_single);
    assert!(
        !in_large_single.shared_head,
        "bare single-system prompt must keep own_session_boundary on single-checkpoint paths"
    );
    assert_eq!(
        in_large_single.session_boundary,
        in_large_single.own_session_boundary
    );
    let req_large_sibling = json!({
        "messages": [
            {"role": "system", "content": large_system},
            {"role": "user", "content": "Completely different user task prompt for sibling session."}
        ],
        "max_tokens": 64
    });
    let in_large_sibling = admit_dsml_chat(&serving, &req_large_sibling);
    let common_system_boundary = in_large_single
        .ids
        .iter()
        .zip(in_large_sibling.ids.iter())
        .take_while(|(a, b)| a == b)
        .count()
        / page
        * page;
    assert!(common_system_boundary >= STRUCTURAL_SHARED_MIN_PAGES * page);
    let dual_single = DualCheckpointSpec::from_structural_boundaries(
        0,
        Some(common_system_boundary),
        None,
        in_large_single.own_session_boundary,
        in_large_single.ids.len(),
        page,
        1,
        2,
    )
    .expect("large single-system prompt qualifies for dual-checkpoint without losing own_boundary");
    assert_eq!(dual_single.primary_boundary, common_system_boundary);
    assert_eq!(
        dual_single.secondary_boundary,
        in_large_single.own_session_boundary
    );

    // 2. Tiny single-system chat (< 4 pages) keeps shared_head == false.
    let req_tiny_single = json!({
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Say hello in three words."}
        ],
        "max_tokens": 32
    });
    let in_tiny_single = admit_dsml_chat(&serving, &req_tiny_single);
    assert!(
        !in_tiny_single.shared_head,
        "tiny single-system prompt must keep its own boundary"
    );

    // 3. Multi-user shared repo context: [system(small), user(repo ~900 tok), user(task)].
    let repo_map = "Module crates/ember-cli/src/serve/cache.rs manages pooled KV prefix chains, \
                    refcounts shared parent pages, and prevents duplicate allocations.\n"
        .repeat(48);
    let req_repo_a = json!({
        "messages": [
            {"role": "system", "content": "You are a coding assistant."},
            {"role": "user", "content": repo_map},
            {"role": "user", "content": "Task A: audit eviction policy."}
        ],
        "max_tokens": 64
    });
    let req_repo_b = json!({
        "messages": [
            {"role": "system", "content": "You are a coding assistant."},
            {"role": "user", "content": repo_map},
            {"role": "user", "content": "Task B: write a completely different regression test."}
        ],
        "max_tokens": 64
    });
    let in_repo_a_first = admit_dsml_chat(&serving, &req_repo_a);
    let in_repo_a_cached = admit_dsml_chat(&serving, &req_repo_a);
    let in_repo_b = admit_dsml_chat(&serving, &req_repo_b);
    assert!(
        in_repo_a_first.shared_head,
        "multi-user shared repo context must promote shared_head on first admission"
    );
    assert_eq!(
        in_repo_a_cached.shared_head, in_repo_a_first.shared_head,
        "ExactTokenized cache hit must preserve shared_head"
    );
    assert_eq!(
        in_repo_a_cached.session_boundary, in_repo_a_first.session_boundary,
        "ExactTokenized cache hit must preserve exact shared_context boundary"
    );
    assert!(in_repo_b.shared_head);
    assert_eq!(
        in_repo_a_first.session_boundary, in_repo_b.session_boundary,
        "siblings sharing system + repo_map must pick identical shared_context page boundary"
    );
    let shared_span = in_repo_a_first.session_boundary;
    assert!(shared_span >= STRUCTURAL_SHARED_MIN_PAGES * page);
    assert_eq!(
        in_repo_a_first.ids[..shared_span],
        in_repo_b.ids[..shared_span],
        "tokens up to shared_context boundary must be byte-for-byte identical across siblings"
    );

    // 4. Turn 2 (contains an assistant message) never activates shared_head.
    let req_turn2 = json!({
        "messages": [
            {"role": "system", "content": "You are a coding assistant."},
            {"role": "user", "content": repo_map},
            {"role": "user", "content": "Task A: audit eviction policy."},
            {"role": "assistant", "content": "Eviction respects pinned chain heads."},
            {"role": "user", "content": "Now audit page conservation."},
            {"role": "user", "content": "Include an extra note."}
        ],
        "max_tokens": 64
    });
    let in_turn2 = admit_dsml_chat(&serving, &req_turn2);
    assert!(
        !in_turn2.shared_head,
        "Turn 2+ with assistant history must keep session growth boundary, not shared_head"
    );
}

fn dual_checkpoint_staging_fixture() -> (PackageContracts, LoadPlan) {
    let mut pkg = PackageContracts {
        path: "dual-checkpoint-e2e.safetensors".into(),
        model: terminal_39dbfb93_contract(),
        frontend: Default::default(),
        max_sequence_tokens: 32_768,
        serving_page_tokens: 128,
        serving_concurrency: 32,
        serving_model_id: String::new(),
        serving_snapshots: 64,
        prefill_chunk_size: 8192,
    };
    for graph in &mut pkg.model.graphs {
        if graph.kind == crate::contract_stage::kind::SNAPSHOT {
            graph.inputs = vec![
                ContractInput {
                    name: "snapshot_state_row".into(),
                    source: 18,
                    indexing: indexing::SUBMISSION_ROW,
                    value_offset: 0,
                    padding: 0,
                    tensor: None,
                },
                ContractInput {
                    name: "snapshot_consumed_tokens".into(),
                    source: 20,
                    indexing: indexing::SUBMISSION_ROW,
                    value_offset: 0,
                    padding: 0,
                    tensor: None,
                },
            ];
        }
    }
    let buf = |name: &str, len: u64, offset: u64| BufferBinding {
        name: name.into(),
        capacity: len * 8,
        dtype: "int64".into(),
        shape: vec![len],
        device: Some("device-0".into()),
        offset: Some(offset),
        arena_selector: None,
    };
    let plan = LoadPlan {
        reservations: Vec::new(),
        allocations: vec![ember_core::plan::Allocation {
            name: "device-0".into(),
            va: 0x1000_0000,
            size: 1 << 24,
            declared: 1 << 24,
            storage: String::new(),
            extents: 0,
            stored: 0,
            arena: 0,
            memory: ember_core::manifest::Memory::Device,
        }],
        model_bytes: 0,
        stored_bytes: 0,
        modules: 0,
        kernels: 0,
        graphs: 0,
        concurrency: 1,
        state_pool_bytes: 0,
        scheduler_buffers: 0,
        buffers: vec![
            buf("token_ids", 8192, 0),
            buf("snapshot_state_row", 1, 0x1_0000),
            buf("snapshot_consumed_tokens", 1, 0x1_1000),
            buf("request_pending_token", 1, 0x1_2000),
        ],
        violations: Vec::new(),
        notes: Vec::new(),
    };
    (pkg, plan)
}

fn read_staged_i64(frame: &ember_core::Frame, launch: usize, buffer: &str) -> i64 {
    let write = frame
        .block(launch)
        .into_iter()
        .find(|w| w.buffer == buffer)
        .unwrap_or_else(|| panic!("launch {launch} missing write to {buffer}"));
    let bytes = write.data.as_deref().expect("staged payload");
    i64::from_le_bytes(bytes[..8].try_into().expect("8-byte int64"))
}

/// End-to-end proof on real `Serving` + `PagePool` + `stage_dual_checkpoint_ladder`:
/// - Pioneer Session 0 arrives cold (`1024` tokens = `[shared_head 512 | task_0 384 | tail 128]`),
///   stages one pass with two distinct snapshot rows (`slot_a` at `512`, `slot_b` at `896`).
/// - Mid-prefill (right after snapshot #0 completes at `512`): `slot_a` is published and
///   Sibling Session 1 immediately hits `512` (`slot_a`) while Pioneer is still prefilling `512..1024`.
/// - Post-prefill (after snapshot #1 completes at `896`): `slot_b` is published as a chain child
///   of `slot_a` owning ONLY the 3 delta pages (`pages 4..7`), sharing `pages 0..4` via parent
///   refcount -> **7 total resident pool pages for BOTH checkpoints (0 duplicate KV pages)**.
/// - Pioneer Turn 2 hits `896` (`slot_b`, zero task-tail re-prefill), while Sibling Session 2
///   continues hitting `512` (`slot_a`).
#[test]
fn dual_checkpoint_cold_burst_conserves_kv_pages_and_serves_both_siblings_and_turn_two() {
    let page = 128usize;
    let mut serving = pooled_hit_serving(page, 32);
    declare_restore_graph(&mut serving);
    serving.mtp = true;
    let pool_cap = serving.kv_pool.as_ref().unwrap().capacity();

    let shared_head: Vec<u32> = (1000..1512).collect(); // 512 tokens = 4 pages
    let task_0: Vec<u32> = (2000..2384).collect(); // 384 tokens = 3 pages
    let tail_0: Vec<u32> = (3000..3128).collect(); // 128 tokens = 1 page (e.g. `<think>` tail)
    let mut pioneer_t1 = Vec::with_capacity(1024);
    pioneer_t1.extend_from_slice(&shared_head);
    pioneer_t1.extend_from_slice(&task_0);
    pioneer_t1.extend_from_slice(&tail_0);

    let mut sibling_1 = shared_head.clone();
    sibling_1.extend(4000..4384);
    let mut sibling_2 = shared_head.clone();
    sibling_2.extend(5000..5384);
    let mut pioneer_t2 = Vec::with_capacity(1280);
    pioneer_t2.extend_from_slice(&shared_head);
    pioneer_t2.extend_from_slice(&task_0);
    pioneer_t2.extend(6000..6384);

    let admit = |serving: &mut Serving, lane: usize, ids: &[u32]| {
        serving
            .prefix_admit(
                PrefixRoute::ChatCompletions,
                &[],
                0,
                ids,
                16,
                false,
                false,
                &[],
                false,
                PrefixOwnership::Batch {
                    lane,
                    max_batch: 4,
                    page_rebinding_measured: true,
                },
                0,
                true,
            )
            .expect("prefix admits")
    };

    // Pioneer arrives cold and reserves primary slot `slot_a` plus a distinct
    // secondary slot `slot_b` from the ring.
    let admit_pioneer = admit(&mut serving, 0, &pioneer_t1);
    assert_eq!(admit_pioneer.resume.prefix_len, 0);
    let slot_a = admit_pioneer.resume.snapshot_slot;
    let slot_b = if slot_a < serving.slot_hi {
        slot_a + 1
    } else {
        serving.slot_lo
    };
    assert_ne!(slot_a, slot_b);

    // Stage the REAL dual-checkpoint ladder and verify both snapshot slots in the Frame.
    let (pkg, plan) = dual_checkpoint_staging_fixture();
    let spec = DualCheckpointSpec {
        prefix_len: 0,
        primary_boundary: 512,
        primary_slot: slot_a,
        secondary_boundary: 896,
        secondary_slot: slot_b,
    };
    let ladder = with_prefill_chunk_cap(Some(512), || {
        dual_checkpoint_mtp_prefill_ladder(&pkg, pioneer_t1.len(), spec)
    })
    .expect("dual-checkpoint MTP ladder");
    assert_eq!(ladder.total_prefill_tokens(), pioneer_t1.len());

    let mut pioneer_lease = serving
        .kv_pool
        .as_ref()
        .unwrap()
        .lease(8)
        .expect("8 pages for 1024-token prompt");
    let pioneer_pages: Vec<i32> = pioneer_lease.pages().iter().map(|&p| p as i32).collect();
    let placement = crate::contract_stage::Placement {
        slot: 0,
        state_slot: 0,
        execution_rows: 1,
        page_base: 0,
        pages: &pioneer_pages,
        backed_pages: Some(pool_cap as u64),
        feature_slot: 0,
        audio_feature_slot: 0,
        eos_count: None,
    };
    let staged = with_prefill_chunk_cap(Some(512), || {
        stage_dual_checkpoint_ladder(
            &pkg,
            &plan,
            &ladder,
            &pioneer_t1,
            None,
            16,
            &Sampling::default(),
            placement,
            spec,
            1,
        )
    })
    .expect("stage dual-checkpoint ladder");
    let (snap0, snap1) = staged.snapshot_launches;
    assert_eq!(
        read_staged_i64(&staged.frame, snap0, "snapshot_state_row"),
        slot_a
    );
    assert_eq!(
        read_staged_i64(&staged.frame, snap0, "snapshot_consumed_tokens"),
        512
    );
    assert_eq!(
        read_staged_i64(&staged.frame, snap1, "snapshot_state_row"),
        slot_b
    );
    assert_eq!(
        read_staged_i64(&staged.frame, snap1, "snapshot_consumed_tokens"),
        896
    );

    // Step 1 (Mid-prefill, right after snap0 at 512): publish S1 (`slot_a`, 4 pages).
    let stored_primary = serving.prefix_store_with_dense(
        &pioneer_t1,
        512,
        512,
        false,
        slot_a,
        0,
        &pioneer_pages,
        Some(&mut pioneer_lease),
        pioneer_pages.len(),
        StateArm::Speculative,
        &[],
        false,
        false,
    );
    assert!(stored_primary, "primary shared head S1 must store cleanly");
    // Mirror `publish_early_prefill_prefix`: claim a shared reader pin for the
    // pioneer while it finishes `512..1024` and release `slot_a`'s writer
    // reservation so concurrent siblings can immediately restore `slot_a`.
    serving
        .cached
        .iter_mut()
        .find(|entry| entry.slot == slot_a)
        .expect("primary entry resident")
        .claim_reader();
    serving.prefix_finish_miss(admit_pioneer.ticket, true, slot_a);
    // Pioneer's lease still holds pages 4..8 while S1 owns pages 0..4 (8 total).
    assert_eq!(pioneer_lease.len(), 4);
    assert_eq!(pool_cap - serving.kv_pool.as_ref().unwrap().free_pages(), 8);

    // Sibling 1 arrives immediately while Pioneer is still prefilling 512..1024 -> HIT 512!
    let admit_sib1 = admit(&mut serving, 1, &sibling_1);
    assert_eq!(admit_sib1.resume.prefix_len, 512);
    assert_eq!(admit_sib1.resume.prefix_slot, slot_a);
    serving.prefix_finish_hit(
        admit_sib1.ticket,
        admit_sib1.resume.prefix_len,
        admit_sib1.resume.prefix_slot,
        admit_sib1.resume.snapshot_slot,
    );

    // Step 2 (Post-prefill, after snap1 at 896): publish S2 (`slot_b`) as a chain
    // child of `slot_a`, transferring ONLY the 3 delta pages (pages 4..7).
    let extended_secondary = serving.prefix_finish_hit_session_with_dense(
        None,
        512,
        slot_a,
        slot_b,
        &pioneer_t1,
        896,
        896,
        &pioneer_pages,
        Some(&mut pioneer_lease),
        false,
        false,
        StateArm::Speculative,
        false,
    );
    assert!(
        extended_secondary,
        "secondary own boundary S2 must attach as chain child of S1"
    );
    serving
        .cached
        .iter_mut()
        .find(|entry| entry.slot == slot_a)
        .expect("primary entry remains resident")
        .release_reader();
    // Drop pioneer's remaining 1-page uncached tail lease (`pages[7..8]`).
    assert_eq!(pioneer_lease.len(), 1);
    drop(pioneer_lease);

    // KV PAGE CONSERVATION PROOF:
    // Both `slot_a` (512 tok = 4 pages) and `slot_b` (896 tok = 7 pages) are
    // simultaneously resident, yet total allocated pool pages is **7** (4 + 3),
    // NOT 11 (4 + 7) — zero duplicate KV pages!
    let resident_pages = pool_cap - serving.kv_pool.as_ref().unwrap().free_pages();
    assert_eq!(
        resident_pages, 7,
        "dual checkpoints (512 + 896) must consume exactly 7 KV pages total, not 11"
    );
    let child_entry = serving
        .cached
        .iter()
        .find(|e| e.slot == slot_b)
        .expect("secondary slot resident");
    assert_eq!(child_entry.parent_slot(), Some(slot_a));
    assert_eq!(child_entry.key.span(), 896);

    // Pioneer Turn 2 arrives -> restores `slot_b` at 896 tokens (ZERO task-tail re-prefill!).
    let admit_t2 = admit(&mut serving, 0, &pioneer_t2);
    assert_eq!(admit_t2.resume.prefix_len, 896);
    assert_eq!(admit_t2.resume.prefix_slot, slot_b);
    serving.prefix_finish_hit(
        admit_t2.ticket,
        admit_t2.resume.prefix_len,
        admit_t2.resume.prefix_slot,
        admit_t2.resume.snapshot_slot,
    );

    // Sibling 2 arrives -> STILL restores `slot_a` at 512 tokens!
    let admit_sib2 = admit(&mut serving, 2, &sibling_2);
    assert_eq!(admit_sib2.resume.prefix_len, 512);
    assert_eq!(admit_sib2.resume.prefix_slot, slot_a);
    serving.prefix_finish_hit(
        admit_sib2.ticket,
        admit_sib2.resume.prefix_len,
        admit_sib2.resume.prefix_slot,
        admit_sib2.resume.snapshot_slot,
    );
}

/// Validates the Aider `READ ONLY` + short ack -> rewritten editable-files
/// topology (`c132911` §2):
/// - Turn 1 renders `[system, user(READ ONLY ~700 tok), assistant("Ok, I will use
///   these files as references."), user(editable_v1 + prompt)]`.
/// - `dsml.rs` exposes `shared_context_end` right after the assistant ack's EOS,
///   `token_count_at_byte_offset` resolves its exact token boundary, and
///   `DualCheckpointSpec::from_structural_boundaries` pairs that primary anchor
///   with the turn's own pre-reasoning boundary (`secondary_boundary`).
/// - When Turn 2 rewrites `editable_v1 -> editable_v2` (diverging inside the
///   final user message) OR a sibling runs on the same `READ ONLY` context,
///   its token prefix still matches 100% up to `primary_boundary` (> leading
///   system!), avoiding fallback to the system-only preamble.
#[test]
fn aider_readonly_assistant_ack_structural_dual_checkpoint_survives_editable_rewrite() {
    let (serving, _) = agent_conformance::trace_serving_at_dsv41(128);
    let page = serving.page_tokens;
    let enc = ember_core::dsml::DsmlEncoder::from_builtin_asset();
    let opts = ember_core::chat::RenderOptions::default();

    let readonly_files =
        "READ ONLY FILE src/lib.rs:\npub fn compute_score(x: usize) -> usize { x * 2 + 1 }\n"
            .repeat(36);
    let t1_msgs = vec![
        ember_core::chat::Message::system("You are an expert coding agent."),
        ember_core::chat::Message::user(readonly_files.clone()),
        ember_core::chat::Message::assistant("Ok, I will use these files as references."),
        ember_core::chat::Message::user(
            "EDITABLE FILE v1:\n".to_owned() + &"fn old_impl() {}\n".repeat(40),
        ),
    ];
    let t2_rewritten_msgs = vec![
        ember_core::chat::Message::system("You are an expert coding agent."),
        ember_core::chat::Message::user(readonly_files),
        ember_core::chat::Message::assistant("Ok, I will use these files as references."),
        ember_core::chat::Message::user(
            "EDITABLE FILE v2 (updated after edit):\n".to_owned()
                + &"fn new_impl() { compute_score(7); }\n".repeat(40),
        ),
    ];

    let r1 = enc.render_prompt(&t1_msgs, None, &opts).unwrap();
    let r2 = enc.render_prompt(&t2_rewritten_msgs, None, &opts).unwrap();
    let ctx_end = r1
        .shared_context_end
        .expect("Aider READ ONLY + assistant ack must expose shared_context_end");
    assert_eq!(r2.shared_context_end, Some(ctx_end));

    let ids1 = serving
        .tokenizer
        .encode_prompt_with_declared(&r1.text, &r1.special_ranges, &[])
        .unwrap();
    let ids2 = serving
        .tokenizer
        .encode_prompt_with_declared(&r2.text, &r2.special_ranges, &[])
        .unwrap();
    let ctx_tokens = token_count_at_byte_offset(&serving.tokenizer, &ids1, r1.text.len(), ctx_end)
        .expect("shared_context_end resolves to exact token count");
    let ctx_boundary = session_prompt_span(ids1.len(), page, ctx_tokens);
    let lead_tokens = token_count_at_byte_offset(
        &serving.tokenizer,
        &ids1,
        r1.text.len(),
        r1.leading_system_end.unwrap(),
    )
    .expect("leading_system_end resolves");
    let lead_boundary = session_prompt_span(ids1.len(), page, lead_tokens);
    let own_boundary = session_prompt_span(ids1.len(), page, ids1.len());

    assert!(
        ctx_boundary > lead_boundary,
        "READ ONLY + ack boundary ({ctx_boundary}) must exceed system-only boundary ({lead_boundary})"
    );
    let spec = DualCheckpointSpec::from_structural_boundaries(
        0,
        (lead_boundary > 0).then_some(lead_boundary),
        Some(ctx_boundary),
        own_boundary,
        ids1.len(),
        page,
        10,
        11,
    )
    .expect(
        "structural dual-checkpoint spec selects READ ONLY + ack as primary and own as secondary",
    );
    assert_eq!(spec.primary_boundary, ctx_boundary);
    assert_eq!(spec.secondary_boundary, own_boundary);
    assert_eq!(
        ids1[..spec.primary_boundary],
        ids2[..spec.primary_boundary],
        "rewritten editable Turn 2 matches 100% of tokens through primary READ ONLY + ack boundary"
    );
    assert_ne!(
        ids1[..spec.secondary_boundary],
        ids2[..spec.secondary_boundary],
        "rewritten editable Turn 2 diverges inside editable tail"
    );
}
