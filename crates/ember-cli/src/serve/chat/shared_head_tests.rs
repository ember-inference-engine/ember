use super::{
    shared_head_choice, shared_head_choice_structural, token_count_at_byte_offset,
    STRUCTURAL_SHARED_MIN_PAGES,
};

/// A shared preamble larger than the private task tail is stored, so a
/// later session of the same harness restores it instead of prefilling it
/// (#1209 row 20: the real agent traces' 17,792-token preamble against a
/// 256-token page-rounded task tail).
#[test]
fn a_head_larger_than_the_private_tail_is_stored() {
    assert_eq!(shared_head_choice(Some(17_792), 18_048, true), Some(17_792));
    assert_eq!(shared_head_choice(Some(17_792), 17_920, true), Some(17_792));
    assert_eq!(shared_head_choice(Some(17_792), 17_792, true), Some(17_792));
}

/// The head is not free: the session's own next turn re-prefills the tail.
/// A private tail at least as large as the head keeps the conversation's
/// own boundary, so the retry trade stays one hit.
#[test]
fn a_head_no_larger_than_the_private_tail_keeps_the_own_boundary() {
    assert_eq!(shared_head_choice(Some(6_400), 12_800, true), None);
    assert_eq!(shared_head_choice(Some(6_400), 12_928, true), None);
}

/// Only a first turn stores a head, and only a head inside this prompt:
/// no arm may name a boundary the prompt's row does not hold.
#[test]
fn no_other_turn_or_boundary_stores_a_head() {
    assert_eq!(shared_head_choice(Some(4_352), 6_144, false), None);
    assert_eq!(shared_head_choice(None, 6_144, true), None);
    assert_eq!(shared_head_choice(Some(0), 6_144, true), None);
    assert_eq!(shared_head_choice(Some(6_272), 6_144, true), None);
}

/// Bare single-system first turns (`[system, user]`) preserve their own
/// whole-prompt boundary on single-checkpoint paths (matching `omp`
/// conformance), while multi-system preambles (`>= 2` system messages)
/// retain [`shared_head_choice`] behavior unchanged.
#[test]
fn single_system_keeps_own_boundary_while_multi_system_promotes() {
    let page = 128;
    let min_tokens = STRUCTURAL_SHARED_MIN_PAGES * page;
    // Single-system below and above 4 pages keeps own boundary on single-checkpoint path.
    assert_eq!(
        shared_head_choice_structural(Some(384), None, 512, page, false, true),
        None
    );
    assert_eq!(
        shared_head_choice_structural(Some(min_tokens), None, 640, page, false, true),
        None
    );
    assert_eq!(
        shared_head_choice_structural(Some(16_384), None, 16_896, page, false, true),
        None
    );
    // Multi-system first turn (`multi_system_first_turn == true`) promotes as before.
    assert_eq!(
        shared_head_choice_structural(Some(384), None, 512, page, true, true),
        Some(384)
    );
    assert_eq!(
        shared_head_choice_structural(Some(16_384), None, 16_896, page, true, true),
        Some(16_384)
    );
    // Profitability still applies: tail >= shared head keeps own boundary.
    assert_eq!(
        shared_head_choice_structural(Some(2_048), None, 4_096, page, true, true),
        None
    );
    // Turn 2+ (`first_turn_no_assistant == false`, `multi_system_first_turn == false`)
    // never overrides session boundary.
    assert_eq!(
        shared_head_choice_structural(Some(16_384), None, 16_896, page, false, false),
        None
    );
}

/// Multi-user shared repo-context turns (`[system?, user(repo), user(task)]`)
/// promote the shared context boundary when >= 4 pages and strictly larger
/// than the task tail, superseding a shorter leading system boundary.
#[test]
fn multi_user_shared_context_promotes_over_shorter_system_and_respects_turn_two() {
    let page = 128;
    // System-less [user(repo 4K), user(task 256)]: promotes 4K repo context.
    assert_eq!(
        shared_head_choice_structural(None, Some(4_096), 4_352, page, false, true),
        Some(4_096)
    );
    // [system(2K), user(repo +4K => 6K), user(task 512)]: 6K shared context wins over 2K system.
    assert_eq!(
        shared_head_choice_structural(Some(2_048), Some(6_144), 6_656, page, false, true),
        Some(6_144)
    );
    // Tiny shared context (< 4 pages) falls back to qualifying leading system
    // (own=384 -> private tail 128 < 256 satisfies strict profitability).
    assert_eq!(
        shared_head_choice_structural(Some(256), Some(384), 384, page, true, true),
        Some(256)
    );
    // Turn 2+ ignores both shared_context and leading_system.
    assert_eq!(
        shared_head_choice_structural(Some(2_048), Some(6_144), 6_656, page, false, false),
        None
    );
}

#[test]
fn token_count_at_byte_offset_matches_frozen_dsv41_tokenizer_and_handles_bpe_straddle() {
    let zst = std::fs::read(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/deepseek-recipe/tokenizer.json.zst"),
    )
    .expect("read tokenizer fixture");
    let json = zstd::stream::decode_all(&zst[..]).expect("decompress tokenizer fixture");
    let tokenizer = ember_core::Tokenizer::from_json(&json).expect("recipe tokenizer");

    let enc = ember_core::dsml::DsmlEncoder::from_builtin_asset();
    let opts = ember_core::chat::RenderOptions::default();

    // Case 1: clean boundary (repo map ends with sentence period, not newline).
    let repo_clean = "Repository map entry: crates/ember-cli/src/serve/chat.rs.\n".repeat(40)
        + "END_OF_SHARED_REPO.";
    let msgs_clean = vec![
        ember_core::chat::Message::system("You are a coding assistant."),
        ember_core::chat::Message::user(repo_clean.clone()),
        ember_core::chat::Message::user("Explain task A."),
    ];
    let msgs_sibling = vec![
        ember_core::chat::Message::system("You are a coding assistant."),
        ember_core::chat::Message::user(repo_clean),
        ember_core::chat::Message::user("Implement completely different task B."),
    ];
    let r1 = enc.render_prompt(&msgs_clean, None, &opts).unwrap();
    let r2 = enc.render_prompt(&msgs_sibling, None, &opts).unwrap();
    let ctx_end = r1.shared_context_end.expect("shared_context_end present");
    assert_eq!(r2.shared_context_end, Some(ctx_end));
    let ids1 = tokenizer
        .encode_prompt_with_declared(&r1.text, &r1.special_ranges, &[])
        .unwrap();
    let ids2 = tokenizer
        .encode_prompt_with_declared(&r2.text, &r2.special_ranges, &[])
        .unwrap();
    let tok_count = token_count_at_byte_offset(&tokenizer, &ids1, r1.text.len(), ctx_end)
        .expect("exact byte offset resolves to token count");
    assert_eq!(ids1[..tok_count], ids2[..tok_count]);

    // Case 2: repo map ends with `\n` so BPE may merge `\n` with the `\n\n` separator.
    let repo_nl = "line\n".repeat(160);
    let msgs_nl1 = vec![
        ember_core::chat::Message::user(repo_nl.clone()),
        ember_core::chat::Message::user("Task 1"),
    ];
    let msgs_nl2 = vec![
        ember_core::chat::Message::user(repo_nl),
        ember_core::chat::Message::user("Task 2 with different start"),
    ];
    let rn1 = enc.render_prompt(&msgs_nl1, None, &opts).unwrap();
    let rn2 = enc.render_prompt(&msgs_nl2, None, &opts).unwrap();
    let nl_end = rn1.shared_context_end.expect("shared_context_end present");
    let nids1 = tokenizer
        .encode_prompt_with_declared(&rn1.text, &rn1.special_ranges, &[])
        .unwrap();
    let nids2 = tokenizer
        .encode_prompt_with_declared(&rn2.text, &rn2.special_ranges, &[])
        .unwrap();
    let nl_tok = token_count_at_byte_offset(&tokenizer, &nids1, rn1.text.len(), nl_end)
        .expect("straddling newline still resolves safely");
    assert_eq!(nids1[..nl_tok], nids2[..nl_tok]);

    // Case 3: mismatched expected_text_len fails closed.
    assert_eq!(
        token_count_at_byte_offset(&tokenizer, &ids1, r1.text.len() + 1, ctx_end),
        None
    );
    assert_eq!(
        token_count_at_byte_offset(&tokenizer, &ids1, r1.text.len(), 0),
        None
    );
}
