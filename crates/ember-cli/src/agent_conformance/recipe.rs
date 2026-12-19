//! Recipe replay and the omp cache-boundary sessions.
use super::*;

/// How many sampled tokens the next turn's rendered prompt reproduces exactly.
///
/// The session cache stores `prompt ++ generated ids`. A later hit can only use
/// that span if the next request's chat rendering begins with the same ids;
/// this measures that prefix on the frozen recipe tokenizer and encoder.
fn common_prefix(left: &[u32], right: &[u32]) -> usize {
    left.iter().zip(right).take_while(|(a, b)| a == b).count()
}

/// One assistant turn, as a batched agent would send it back.
///
/// Returns `(turn 1 prompt, the continuation after it, generated ids)`. The
/// assistant message is the one the fake backend published, so the comparison
/// is the exact message shape a client would replay.
fn recipe_replayed_turn(output: &str, thinking: bool) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let mut serving = dsml_serving(output, true);
    let mut turn1 = json!({
        "model": "deepseek-v4-test",
        "messages": messages_with(json!([{"role": "user", "content": "Run it."}])),
        "tools": tool_declarations(),
        "max_tokens": 256,
        "stream": false
    });
    if thinking {
        turn1["reasoning_effort"] = json!("high");
    } else {
        turn1["enable_thinking"] = json!(false);
    }
    let turn1_prompt = chat_input(
        &serving,
        serving.tokenizer.as_ref(),
        &turn1,
        "/v1/chat/completions",
    )
    .expect("turn 1 admits")
    .ids;
    let (buffered, _content, _finish, _frames) =
        handle_buffered_and_stream(&mut serving, "/v1/chat/completions", turn1.clone());
    let message = buffered["choices"][0]["message"].clone();
    let mut history = vec![
        json!({"role": "user", "content": "Run it."}),
        message.clone(),
    ];
    if let Some(call_id) = message["tool_calls"]
        .as_array()
        .and_then(|calls| calls.first())
        .and_then(|call| call["id"].as_str())
    {
        history.push(json!({"role": "tool", "tool_call_id": call_id, "content": "hi\n"}));
    } else {
        history.push(json!({"role": "user", "content": "next"}));
    }
    let mut turn2 = json!({
        "model": "deepseek-v4-test",
        "messages": messages_with(Value::Array(history)),
        "tools": tool_declarations(),
        "max_tokens": 256,
        "stream": false
    });
    // The control changes the rendered system prefix (reasoning preamble and
    // thinking marker), so the replay must carry the same one as turn 1.
    if thinking {
        turn2["reasoning_effort"] = json!("high");
    } else {
        turn2["enable_thinking"] = json!(false);
    }
    let turn2_prompt = chat_input(
        &serving,
        serving.tokenizer.as_ref(),
        &turn2,
        "/v1/chat/completions",
    )
    .expect("turn 2 admits")
    .ids;
    assert!(
        turn2_prompt.starts_with(&turn1_prompt),
        "turn 2 continues turn 1's prompt exactly"
    );
    let generated = serving
        .tokenizer
        .encode(output)
        .expect("the scripted output encodes");
    let continuation = turn2_prompt[turn1_prompt.len()..].to_vec();
    (Arc::unwrap_or_clone(turn1_prompt), continuation, generated)
}

/// The next request re-renders the previous answer through the recipe. Measure
/// how many generated ids that re-rendering reproduces.
///
/// The numbers are the ticket's re-rendering analysis: a text answer replays in
/// full, a tool-call turn does not. The recipe inserts a blank line before the
/// `<｜DSML｜ calls>` block, so the match stops at the first tool marker; with a
/// reasoning prefix the match covers that prefix and its close marker, not the
/// call. An agent turn therefore reuses the prompt (and any reasoning that
/// stayed before a page boundary), never the tool-call syntax.
#[test]
fn a_recipe_tool_turn_rerenders_the_generated_answer_prefix() {
    let text = recipe_replayed_turn("All set.", false);
    let text_match = common_prefix(&text.2, &text.1);
    let text_reasoning = recipe_replayed_turn("We need a shell.</think>All set.", true);
    let text_reasoning_match = common_prefix(&text_reasoning.2, &text_reasoning.1);
    let call = recipe_replayed_turn(&one_call("echo hi"), false);
    let call_match = common_prefix(&call.2, &call.1);
    let call_reasoning = recipe_replayed_turn(
        &format!("We need a shell.</think>{}", one_call("echo hi")),
        true,
    );
    let call_reasoning_match = common_prefix(&call_reasoning.2, &call_reasoning.1);

    eprintln!(
        "[ session-render ] text answer {}/{} (next-prompt ids {}), reasoning+text {}/{} \
         (next-prompt ids {}), tool call {}/{} (next-prompt ids {}), reasoning+tool call {}/{} \
         (next-prompt ids {})",
        text_match,
        text.2.len(),
        text.1.len(),
        text_reasoning_match,
        text_reasoning.2.len(),
        text_reasoning.1.len(),
        call_match,
        call.2.len(),
        call.1.len(),
        call_reasoning_match,
        call_reasoning.2.len(),
        call_reasoning.1.len()
    );
    assert_eq!(
        text_match,
        text.2.len(),
        "a prose answer replays byte-for-byte through the recipe"
    );
    assert_eq!(
        text_reasoning_match,
        text_reasoning.2.len(),
        "reasoning before a prose answer is kept when tools are declared"
    );
    assert_eq!(
        call_match, 0,
        "a tool-call answer begins with the renderer's blank line, not the sampled call"
    );
    assert!(
        call_reasoning_match > 0 && call_reasoning_match < call_reasoning.2.len(),
        "reasoning is kept, the call block is not replayed: {call_reasoning_match}/{}",
        call_reasoning.2.len()
    );
}

// ---------------------------------------------------------------------------
// A real omp 18.14.2 session: the replay drops `reasoning_content`
// ---------------------------------------------------------------------------

/// One recorded request from the omp three-turn session.
///
/// The fixtures are real `POST /v1/chat/completions` bodies captured from
/// `omp 18.14.2` against a loopback recorder (`tools/client-e2e/fixtures/omp/
/// README.md` has the recipe). Turn 1 asks for thinking (`reasoning_effort:
/// "high"`); turns 2 and 3 replay the assistant message **without**
/// `reasoning_content`, because the provider was not a loopback URL and omp
/// only auto-enables `compat.replayReasoningContent` for local backends.
fn omp_turn(turn: usize) -> Value {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tools/client-e2e/fixtures/omp/three-turn-thinking")
        .join(format!("turn-{turn}.json"));
    serde_json::from_slice(
        &std::fs::read(&path).unwrap_or_else(|error| panic!("read {}: {error}", path.display())),
    )
    .unwrap_or_else(|error| panic!("parse {}: {error}", path.display()))
}

/// A DSV41 serving with the session cache's resident ring, a page pool and the
/// backed-page proof the single-path restore checks.
pub(super) fn omp_cache_serving(page: usize) -> Serving {
    let mut serving = dsml_serving("", false);
    serving.page_tokens = page;
    serving.prefill_split = page;
    serving.prefix_cache = true;
    serving.session_cache = true;
    let mut boot = super::tests::test_boot(0x11, page as u32);
    // The recorded omp system prompt + tool schemas are ~8k tokens; the
    // fixture boot must declare a context that holds them.
    boot.context.context_tokens = 262_144;
    serving.prefix_boot = Some(boot);
    serving.slot_lo = 1;
    serving.slot_hi = 8;
    serving.next_slot = 1;
    serving.snapshot_row_lo = 1;
    serving.snapshot_pages = Vec::new();
    serving.backed = Some(super::BackedPages {
        pages: 4096,
        page_bytes: 65_536,
    });
    serving.max_tokens = 262_144;
    serving
}

pub(super) fn omp_input(serving: &Serving, body: &Value) -> ChatInput {
    chat_input(
        serving,
        serving.tokenizer.as_ref(),
        body,
        "/v1/chat/completions",
    )
    .expect("the captured omp request admits")
}

/// The token index just past the last assistant header: the end of the part
/// every replay of this conversation reproduces. Drawn from the ids, so the pin
/// does not reuse the encoder's own offset.
fn assistant_header_end(serving: &Serving, ids: &[u32]) -> usize {
    const HEADER: &str = "<｜Assistant｜>";
    let header_range = 0..HEADER.len();
    let encoded = serving
        .tokenizer
        .encode_prompt(HEADER, &[header_range])
        .expect("the recipe tokenizer encodes the assistant header");
    assert_eq!(encoded.len(), 1, "the header is one added token");
    ids.iter()
        .rposition(|id| *id == encoded[0])
        .expect("the prompt renders an assistant header")
        + 1
}

/// Store one turn's prompt boundary as a fresh resident entry. The request owns
/// a lease over its whole prompt, as production does; the entry keeps only the
/// first `boundary / page` pages.
fn store_turn(
    serving: &mut Serving,
    ids: &[u32],
    boundary: usize,
    thinking: bool,
) -> super::PagePool {
    let page = serving.page_tokens;
    let pool = super::PagePool::new(4096);
    serving.kv_pool = Some(pool.clone());
    let total = ids.len().div_ceil(page);
    let mut lease = pool.lease(total).expect("prompt pages");
    let pages: Vec<i32> = lease.pages().iter().map(|id| *id as i32).collect();
    assert!(
        serving.prefix_store(
            ids,
            boundary,
            boundary,
            thinking,
            1,
            0,
            &pages,
            Some(&mut lease),
            total,
            crate::prefix_cache::StateArm::Dense,
            &[],
            false,
        ),
        "the prompt boundary stores"
    );
    serving.next_slot = 2;
    assert_eq!(serving.cached[0].key.span(), boundary);
    assert_eq!(serving.cached[0].stored_pages, boundary / page);
    pool
}

/// Admit `next` through the single-path admission and close it as a hit,
/// returning the span the admission restored.
fn admit_hit(serving: &mut Serving, next: &[u32], thinking: bool) -> usize {
    let admission = serving
        .prefix_admit(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            next,
            64,
            false,
            thinking,
            &[],
            false,
            PrefixOwnership::Single,
            0,
            true,
        )
        .expect("the next turn admits");
    assert!(
        admission.view.is_some_and(|view| view.decision == "hit"),
        "the next turn must hit"
    );
    let span = admission.resume.prefix_len;
    serving.prefix_finish_hit(
        admission.ticket,
        span,
        admission.resume.prefix_slot,
        admission.resume.snapshot_slot,
    );
    span
}

/// The bug, reproduced from the recording: turn 1 opens the assistant marker
/// (`<think>`) in its prompt; turn 2 re-renders the same assistant turn with
/// the closed marker (`</think>`) because omp did not replay
/// `reasoning_content`. The two prompts therefore agree for every token but
/// the last one of turn 1's prompt, and a cache entry that advertises even one
/// generated token can never continue.
///
/// The fix stores and extends only the last whole page at or before the
/// assistant header's end — the encoder's `replay_end`, not a fixed reserve —
/// so turns 2 and 3 restore at least the previous prompt's length minus one
/// page, and turn 3 extends through the page its new tokens crossed.
#[test]
fn an_omp_thinking_session_hits_the_previous_prompt_boundary() {
    let page = 128usize;
    let mut serving = omp_cache_serving(page);
    let tokenizer = Arc::clone(&serving.tokenizer);
    let bodies = [omp_turn(1), omp_turn(2), omp_turn(3)];
    let inputs: Vec<ChatInput> = bodies
        .iter()
        .map(|body| omp_input(&serving, body))
        .collect();
    let ids: Vec<&[u32]> = inputs.iter().map(|input| input.ids.as_slice()).collect();

    // Turn 1's whole prompt is a prefix of turn 2's: the history render
    // reproduces the generation header (`<｜Assistant｜><think>`). The
    // divergence is the *first generated token*: turn 2 renders `</think>`
    // immediately because omp dropped the reasoning, while turn 1's sampled
    // stream began with the reasoning text.
    let lcp = common_prefix(ids[0], ids[1]);
    assert_eq!(
        lcp,
        ids[0].len(),
        "turn 1's prompt is a byte-exact prefix of turn 2's ({} of {})",
        ids[0].len(),
        ids[1].len()
    );
    assert_eq!(
        tokenizer
            .decode(&ids[0][ids[0].len() - 2..])
            .expect("turn 1 junction decodes"),
        "<｜Assistant｜><think>",
        "turn 1's prompt ends with the assistant header and the open marker"
    );
    assert_eq!(
        tokenizer
            .decode(&ids[1][lcp..lcp + 1])
            .expect("turn 2 junction decodes"),
        "</think>",
        "turn 2's first continuation token is the closed marker, not reasoning"
    );

    // The boundary is the header's page, derived from the rendered structure:
    // both turns still end one marker token past the header, so the reserve is
    // the marker alone and not a constant that also has to guess what follows
    // it.
    for (turn, input) in inputs.iter().enumerate() {
        let header = assistant_header_end(&serving, &input.ids);
        assert_eq!(
            input.ids.len() - header,
            1,
            "turn {} ends at its marker",
            turn + 1
        );
        assert_eq!(
            input.session_boundary,
            header / page * page,
            "turn {} stops at the last whole page at or before the header",
            turn + 1
        );
    }
    let boundary1 = inputs[0].session_boundary;
    let boundary2 = inputs[1].session_boundary;
    let boundary3 = inputs[2].session_boundary;
    assert_eq!(boundary1, 7936, "turn 1 covers 62 pages");
    assert_eq!(
        boundary2, boundary1,
        "turn 2's 57 new tokens do not cross a page"
    );
    assert_eq!(
        boundary3, 8064,
        "turn 3's new tokens cross a page, so its boundary is one page later"
    );

    // The old rule advertised the snapshot row's endpoint, which the ladder
    // advanced through the generated answer. That span is not a prefix of the
    // next prompt, and the store refuses it now.
    let old_boundary = (ids[0].len() + page) / page * page;
    assert_eq!(
        session_store_tokens(ids[0], old_boundary, boundary1, page),
        None,
        "a span past the prompt (the old answer-tail rule) is refused"
    );
    // The whole-span rule in one assertion: one generated token in the stored
    // key is enough to defeat a 164k-token common prefix.
    let boot = serving.prefix_boot.as_ref().expect("fixture boot");
    let live = boot.key(ids[1].to_vec(), prefix_render(true, &serving.render));
    let mut sampled = ids[0].to_vec();
    sampled.push(ids[1][ids[0].len() + 1]);
    let stored = boot.key(sampled, prefix_render(true, &serving.render));
    assert!(
        matches!(
            stored.continues(&live),
            crate::prefix_cache::KeyCheck::Miss(crate::prefix_cache::KeyField::Prefix)
        ),
        "a stored span past the divergence must not continue"
    );

    // Turn 1: a cold prefill that stores the prompt's page boundary.
    let pool = store_turn(&mut serving, ids[0], boundary1, true);

    // Turn 2: the restore must reach the previous prompt's boundary, not the
    // point where the stored answer used to diverge.
    let admission = serving
        .prefix_admit(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            ids[1],
            64,
            false,
            true,
            &[],
            false,
            PrefixOwnership::Single,
            0,
            true,
        )
        .expect("turn 2 admits");
    assert_eq!(admission.resume.prefix_len, boundary1);
    assert!(
        admission.resume.prefix_len >= ids[0].len() - page,
        "turn 2 cached {} < previous prompt {} - one page",
        admission.resume.prefix_len,
        ids[0].len()
    );
    let resume = admission.resume;
    assert!(admission.view.is_some_and(|view| view.decision == "hit"));

    // Close turn 2 as a hit: extend the entry to this prompt's boundary. The
    // request owns the entry's prefix pages plus a fresh suffix lease.
    let total2 = ids[1].len().div_ceil(page);
    let mut suffix2 = pool
        .lease(total2 - resume.prefix_len / page)
        .expect("suffix");
    let entry_pages: Vec<i32> = serving.cached[0].pages.clone();
    let lane_pages: Vec<i32> = entry_pages
        .iter()
        .copied()
        .chain(suffix2.pages().iter().map(|id| *id as i32))
        .collect();
    serving.prefix_finish_hit_session(
        admission.ticket,
        resume.prefix_len,
        resume.prefix_slot,
        resume.snapshot_slot,
        ids[1],
        boundary2,
        boundary2,
        &lane_pages,
        Some(&mut suffix2),
        true,
        false,
        crate::prefix_cache::StateArm::Dense,
    );
    assert_eq!(
        serving.cached[0].key.span(),
        boundary2,
        "the entry stays at turn 1's boundary"
    );
    assert_eq!(
        serving.metrics.session_extensions, 0,
        "turn 2 did not cross a page"
    );

    // Turn 3: the same restore, then the real production extension. Turn 3 is
    // 57 tokens longer than turn 2, which crosses the 128-token page, so the
    // finalizer must move the entry to 8064 — the reviewer's note: an
    // admission-only test under-reported what production caches.
    serving.next_slot = 10;
    let admission3 = serving
        .prefix_admit(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            ids[2],
            64,
            false,
            true,
            &[],
            false,
            PrefixOwnership::Single,
            0,
            true,
        )
        .expect("turn 3 admits");
    assert_eq!(admission3.resume.prefix_len, boundary2);
    assert!(
        admission3.resume.prefix_len >= ids[1].len() - page,
        "turn 3 cached {} < previous prompt {} - one page",
        admission3.resume.prefix_len,
        ids[1].len()
    );
    let resume3 = admission3.resume;
    let total3 = ids[2].len().div_ceil(page);
    let mut suffix3 = pool
        .lease(total3 - resume3.prefix_len / page)
        .expect("turn 3 suffix");
    let entry_pages: Vec<i32> = serving.cached[0].pages.clone();
    let lane_pages3: Vec<i32> = entry_pages
        .iter()
        .copied()
        .chain(suffix3.pages().iter().map(|id| *id as i32))
        .collect();
    serving.prefix_finish_hit_session(
        admission3.ticket,
        resume3.prefix_len,
        resume3.prefix_slot,
        resume3.snapshot_slot,
        ids[2],
        boundary3,
        boundary3,
        &lane_pages3,
        Some(&mut suffix3),
        true,
        false,
        crate::prefix_cache::StateArm::Dense,
    );
    assert_eq!(
        serving.cached[0].key.span(),
        boundary3,
        "a production turn 3 extends the entry to its prompt boundary"
    );
    assert_eq!(serving.cached[0].stored_pages, boundary3 / page);
    assert_eq!(
        serving.metrics.session_extensions, 1,
        "the page crossing is one extension"
    );

    // Turn 4 repeats turn 3 and continues: it restores the extended span.
    serving.next_slot = 12;
    let mut next = ids[2].to_vec();
    next.push(ids[1][ids[0].len()]);
    next.extend([5718u32, 32]);
    let cached = admit_hit(&mut serving, &next, true);
    assert_eq!(cached, boundary3, "the extended entry is what turn 4 hits");

    eprintln!(
        "[omp-cache] prompt lengths {:?}, boundaries {boundary1}/{boundary2}/{boundary3}, \
         cached {}/{} on turns 2/3",
        ids.iter().map(|ids| ids.len()).collect::<Vec<_>>(),
        resume.prefix_len,
        cached
    );
}

/// A forced tool call (`tool_choice: "required"` or a named choice) appends a
/// call-block prefix after the assistant marker (`dsml::encode_text`), so the
/// last prompt tokens are not the header and its marker. The boundary comes
/// from the encoder's header offset, so the stored span stays inside the part
/// every replay reproduces however the prompt ends. Without it the old
/// `(len - 2)` reserve can land up to three tokens past the header and the
/// whole entry misses (the reviewer's probe: 8066-token prompt, 8064-token
/// key, 8061-token shareable prefix).
#[test]
fn a_forced_tool_choice_keeps_the_boundary_at_the_header() {
    let page = 128usize;
    let mut serving = omp_cache_serving(page);
    // Pad the recorded system turn until the two-token reserve would cross a
    // page edge the header does not: that is the alignment the bug needs.
    let mut probe = None;
    for pad in 0..page {
        let body = forced_tool_body(pad);
        let input = omp_input(&serving, &body);
        let header = assistant_header_end(&serving, &input.ids);
        if header / page != input.ids.len().saturating_sub(2) / page {
            probe = Some((body, input));
            break;
        }
    }
    let (body, input) = probe.expect("some padding aligns the old rule past the header");
    let ids = input.ids;
    let header = assistant_header_end(&serving, &ids);
    let boundary = input.session_boundary;
    assert_eq!(
        ids.len() - header,
        6,
        "the prompt ends at the header, its marker and the five-token forced prefix"
    );
    assert_eq!(
        tokenizer_unit(&serving, ids[header]),
        "</think>",
        "thinking off renders the closed marker and keeps the required call"
    );
    assert_eq!(
        tokenizer_unit(&serving, ids[ids.len() - 1]),
        ">\n",
        "the forced call-block prefix is the prompt's last token"
    );
    assert_eq!(
        boundary,
        header / page * page,
        "the stored span is the header's page"
    );
    let old = (ids.len() - 2) / page * page;
    assert!(
        old > header,
        "the probe must place the old rule past the header ({old} <= {header})"
    );
    assert_eq!(
        session_store_tokens(&ids, old, boundary, page),
        None,
        "the old reserve is refused: its span is past the last reproduced token"
    );

    // The next turn re-renders that assistant turn from the client's history:
    // the header is reproduced, the marker after it is chosen again, and the
    // forced prefix is not part of the replay.
    let next = omp_input(&serving, &forced_next_body(&body)).ids;
    let lcp = common_prefix(&ids, &next);
    assert_eq!(
        lcp,
        header + 1,
        "the replay reproduces the header and the open marker, not the forced prefix \
         (header {header}, prompt {})",
        ids.len()
    );

    store_turn(&mut serving, &ids, boundary, true);
    assert_eq!(
        admit_hit(&mut serving, &next, true),
        boundary,
        "the forced-tool turn restores at the header's page"
    );
}

fn forced_tool_body(pad: usize) -> Value {
    let mut body = omp_turn(1);
    body["tool_choice"] = json!("required");
    // `required` is downgraded to `auto` while thinking is on
    // (`frontend/deepseek.rs:275-280`), and a downgraded call has no forced
    // prefix to place; turn thinking off through the Chat control.
    body["enable_thinking"] = json!(false);
    if pad > 0 {
        let messages = body["messages"].as_array_mut().expect("messages");
        let system = messages
            .iter_mut()
            .find(|message| message["role"] == "system")
            .expect("the recorded system turn");
        let text = system["content"].as_str().expect("system content");
        // Two tokens per unit: a page-long sweep, so some padding always lands
        // the header in the four-token window the old rule overshot.
        system["content"] = json!(format!("{text}{}", "q ".repeat(pad)));
    }
    body
}

/// The next turn a forced call produces: the assistant turn replayed without
/// `reasoning_content`, then a new user message.
fn forced_next_body(body: &Value) -> Value {
    let mut next = body.clone();
    let messages = next["messages"].as_array_mut().expect("messages");
    messages.push(json!({"role": "assistant", "content": "Let me look."}));
    messages.push(json!({"role": "user", "content": "go on"}));
    next
}

/// A prefilled assistant message is still followed by the recipe's own header
/// and marker, so the boundary is the header's page; a continuation repeats
/// every prompt token and hits it.
#[test]
fn a_prefilled_assistant_turn_keeps_the_header_boundary() {
    let page = 128usize;
    let mut serving = omp_cache_serving(page);
    let mut body = omp_turn(1);
    body["messages"]
        .as_array_mut()
        .expect("messages")
        .push(json!({"role": "assistant", "content": "Let me check the directory."}));
    let input = omp_input(&serving, &body);
    let ids = input.ids;
    let header = assistant_header_end(&serving, &ids);
    assert_eq!(
        header + 1,
        ids.len(),
        "the prefill still ends at the header and its marker"
    );
    assert_eq!(
        tokenizer_unit(&serving, ids[ids.len() - 1]),
        "<think>",
        "thinking on leaves the open marker"
    );
    assert_eq!(input.session_boundary, header / page * page);
    store_turn(&mut serving, &ids, input.session_boundary, true);
    let mut retry = Arc::unwrap_or_clone(ids);
    retry.push(retry[retry.len() - 2]);
    assert_eq!(
        admit_hit(&mut serving, &retry, true),
        input.session_boundary
    );
}

/// A literal completion has no rendered header, so every prompt token is one a
/// replay reproduces; the boundary is still the last whole page that leaves a
/// token to decode from. The same prompt plus a sampled token hits it.
#[test]
fn a_literal_completion_keeps_a_page_inside_its_prompt() {
    let page = 128usize;
    let mut serving = omp_cache_serving(page);
    let body = json!({
        "model": "deepseek-v4.1",
        "prompt": "the quick brown fox jumps over the lazy dog ".repeat(200),
        "max_tokens": 8,
    });
    let input = chat_input(
        &serving,
        serving.tokenizer.as_ref(),
        &body,
        "/v1/completions",
    )
    .expect("a literal completion admits");
    let ids = input.ids;
    assert!(ids.len() > 2 * page, "the prompt spans pages");
    assert_eq!(
        input.session_boundary,
        (ids.len() - 1) / page * page,
        "no header to reserve, and one token stays for the decode"
    );
    store_turn(&mut serving, &ids, input.session_boundary, false);
    let mut retry = Arc::unwrap_or_clone(ids);
    retry.push(retry[0]);
    assert_eq!(
        admit_hit(&mut serving, &retry, false),
        input.session_boundary
    );
}

/// The same recording with the client's own off control. `omp` 18.14.2, `pi`
/// 1.4.0 and `dsh` 0.2.2-rc.2 send `thinking: {"type": "disabled"}` (and no
/// effort) when the model is DeepSeek-identified; Ember reads that object on
/// Chat now (`david/ember#456` row 23). Nothing about the cache rule changes:
/// the prompt is a prefix of the next turn and the entry at its page boundary
/// restores it.
#[test]
fn a_reasoning_off_client_keeps_the_prompt_prefix_hit() {
    let page = 128usize;
    let mut serving = omp_cache_serving(page);
    let mut bodies = [omp_turn(1), omp_turn(2), omp_turn(3)];
    for body in &mut bodies {
        body.as_object_mut()
            .expect("request object")
            .remove("reasoning_effort");
        body["thinking"] = json!({"type": "disabled"});
    }
    let inputs: Vec<ChatInput> = bodies
        .iter()
        .map(|body| omp_input(&serving, body))
        .collect();
    let ids: Vec<&[u32]> = inputs.iter().map(|input| input.ids.as_slice()).collect();
    assert_eq!(
        common_prefix(ids[0], ids[1]),
        ids[0].len(),
        "a reasoning-off turn is a full token prefix of the next one"
    );
    assert_eq!(
        tokenizer_unit(&serving, ids[0][ids[0].len() - 1]),
        "</think>",
        "the generation prompt ends with the closed marker"
    );
    let header = assistant_header_end(&serving, ids[0]);
    assert_eq!(
        header + 1,
        ids[0].len(),
        "the closed marker follows the header"
    );
    assert_eq!(
        inputs[0].session_boundary,
        header / page * page,
        "the closed-marker ending still derives the boundary from the header"
    );

    let boundary = inputs[0].session_boundary;
    store_turn(&mut serving, ids[0], boundary, false);
    let cached = admit_hit(&mut serving, ids[1], false);
    assert_eq!(cached, boundary);
    assert!(
        cached >= ids[0].len() - page,
        "the reasoning-off turn restores at least the previous prompt minus one page"
    );
}

/// Two sessions with the same harness preamble and different tasks share the
/// first-turn checkpoint at the preamble's last whole page.
///
/// Before this rule the first turn stored a boundary past its own task text,
/// so a later session's task never continued that span and re-prefilled the
/// whole preamble. The first-turn store now stops at the preamble, which is a
/// prefix of every session's prompt.
#[test]
fn a_first_turn_stores_the_shared_system_head() {
    let page = 128usize;
    let mut serving = omp_cache_serving(page);
    let policy = format!("Policy. {}", "q ".repeat(300));
    let context = "Project context. The harness preamble is identical in every session";
    let body = |user: &str| {
        json!({
            "model": "deepseek-v4-test",
            "messages": [
                {"role": "system", "content": policy.clone()},
                {"role": "system", "content": context},
                {"role": "user", "content": user},
            ],
            "max_tokens": 8,
            "thinking": {"type": "disabled"},
            "stream": false,
        })
    };
    // A different first turn can warm the admission cache with a longer system
    // message. Shortening it must still publish the same shareable checkpoint.
    let mut previous = body("old task");
    previous["messages"][1]["content"] = json!(format!("{context} Extra instructions."));
    let _ = omp_input(&serving, &previous);
    let a = omp_input(&serving, &body(&"task a ".repeat(80)));
    let b = omp_input(&serving, &body(&"task b ".repeat(80)));
    let shared = common_prefix(&a.ids, &b.ids) / page * page;
    assert!(shared >= page, "the shared preamble spans a page");
    assert!(
        a.ids.len() > shared + page,
        "the task text leaves more than one page after the preamble"
    );
    assert_eq!(
        a.session_boundary, shared,
        "the first turn stores the shared preamble, not its own task"
    );
    assert_eq!(
        b.session_boundary, shared,
        "both first turns name the same head"
    );
    store_turn(&mut serving, &a.ids, a.session_boundary, false);
    assert_eq!(
        admit_hit(&mut serving, &b.ids, false),
        shared,
        "the second session restores the shared head"
    );
}

/// A sixteen-turn branch keeps every turn checkpoint, and a replay restores
/// each turn's own boundary.
///
/// The branch is the recorded omp system head plus sixteen one-page
/// continuations. The first play stores the head and then one child per turn;
/// the second play must hit every one of them. The pre-fix eight-entry branch
/// budget merged the oldest interiors, so the replay fell back to a shorter
/// prefix before the last turns.
#[test]
fn a_sixteen_turn_branch_restores_every_turn() {
    const HEAD: usize = 17_408;
    let (mut serving, pool) = trace_serving(128);
    let page = serving.page_tokens.max(1);
    let base = trace_prompts(&serving, "omp-01-long-tool")[0].ids[..HEAD].to_vec();
    let mut prompts = Vec::new();
    for turn in 0..16 {
        let mut ids = base.clone();
        ids.extend((0..(turn + 1) * page).map(|at| 0x9000 + (at as u32 % 4096)));
        let boundary = if turn == 0 { HEAD } else { ids.len() - page };
        prompts.push(TracePrompt { ids, boundary });
    }
    let mut first = Vec::with_capacity(prompts.len());
    for prompt in &prompts {
        first.push(replay_trace_turn(&mut serving, &pool, prompt));
    }
    // A refused store would otherwise surface only as a shorter replay span at
    // the next turn; name it at the store, where the refusal is counted.
    assert_eq!(
        serving.metrics.session_extension_refusals, 0,
        "the first play refused a continuation's checkpoint"
    );
    assert_eq!(
        serving.metrics.session_extensions,
        (prompts.len() - 1) as u64,
        "every continuation must commit exactly one checkpoint"
    );
    for (at, prompt) in prompts.iter().enumerate() {
        assert_eq!(
            first[at], prompt.boundary,
            "turn {at}: the first play published {} instead of the turn's checkpoint",
            first[at]
        );
        assert!(
            serving
                .cached
                .iter()
                .any(|entry| entry.key.span() == prompt.boundary),
            "turn {at}: no resident checkpoint covers {} tokens",
            prompt.boundary
        );
    }
    for (at, prompt) in prompts.iter().enumerate() {
        let admission = serving
            .prefix_admit(
                PrefixRoute::ChatCompletions,
                &[],
                0,
                &prompt.ids,
                TRACE_BUDGET,
                false,
                true,
                &[],
                false,
                PrefixOwnership::Single,
                0,
                true,
            )
            .expect("the branch replay is admitted");
        assert_eq!(
            admission.resume.prefix_len, first[at],
            "turn {at}: the replay restores the first play's checkpoint"
        );
        assert_eq!(admission.resume.prefix_len, prompt.boundary);
        serving.prefix_finish_hit(
            admission.ticket,
            admission.resume.prefix_len,
            admission.resume.prefix_slot,
            admission.resume.snapshot_slot,
        );
    }
    assert_eq!(
        serving.cached.len(),
        16,
        "the shared head plus fifteen turn checkpoints stay resident"
    );
}

fn tokenizer_unit(serving: &Serving, id: u32) -> String {
    serving
        .tokenizer
        .decode(&[id])
        .expect("a single token decodes")
}

/// The image placeholder quoted as plain text must not kill a conversation.
///
/// The checkpoint reference refused a user/tool/reasoning string carrying
/// `<｜deepseek_image｜>`; pico's fork rewrote it and issue #431 records that a
/// single quoted marker bricked every later turn. The pinned official encoder
/// (`deepseek-recipe` at the golden commit) instead pushes message text as
/// plain text, encodes it without the added vocabulary, and renders it
/// verbatim: the marker is ordinary characters, not a control token. Ember
/// follows that. This drives the production handler on the turn that quotes
/// the marker in a tool result and on the next three turns, so a refusal
/// cannot slip back into the second-and-later path.
#[test]
fn a_tool_result_quoting_the_image_marker_serves_this_turn_and_the_next_three() {
    let marker = "<｜deepseek_image｜>";
    let mut history = vec![
        json!({"role": "system", "content": "Policy"}),
        json!({"role": "user", "content": "read the log"}),
        json!({
            "role": "assistant",
            "tool_calls": [{
                "id": "call_marker",
                "type": "function",
                "function": {"name": "read_file", "arguments": "{\"path\":\"x\"}"}
            }]
        }),
        json!({
            "role": "tool",
            "tool_call_id": "call_marker",
            "content": format!("log line: {marker}")
        }),
    ];
    let tools = json!([{
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"]
            }
        }
    }]);
    for turn in 0..4 {
        let mut serving = dsml_serving("</think>hi", true);
        let reply = run_handle_request(
            &mut serving,
            "/v1/chat/completions",
            json!({
                "messages": Value::Array(history.clone()),
                "tools": tools,
                "max_tokens": 8
            }),
        );
        assert!(
            reply.starts_with("HTTP/1.1 200"),
            "turn {turn} quoting the marker must serve: {reply}"
        );
        let body = response_body(&reply);
        assert_eq!(body["choices"][0]["message"]["content"], "hi", "{body}");
        // Continue the conversation the way a client does: the answer, then a
        // new user turn. The quoted marker stays in the history.
        history.push(json!({"role": "assistant", "content": "hi"}));
        history.push(json!({"role": "user", "content": format!("turn {}", turn + 2)}));
    }
}

/// One agent turn's body: the recorded two-system-turn prefix, the optional
/// tool declarations and the request's thinking control.
fn agent_turn(history: Value, thinking: bool) -> Value {
    let mut body = json!({
        "model": "deepseek-v4-test",
        "messages": messages_with(history),
        "tools": tool_declarations(),
        "max_tokens": 256,
        "stream": false
    });
    if thinking {
        body["reasoning_effort"] = json!("high");
    } else {
        body["enable_thinking"] = json!(false);
    }
    body
}

/// #454: the admission token cache must return the ids and replay boundary a
/// full encode returns, for a growing tool-bearing conversation.
///
/// The cached turn runs through the production `chat_input` with a warm cache;
/// the control is a fresh `Serving` whose empty cache takes the full-encode
/// path — today's behaviour. Every turn is compared, including a thinking
/// toggle that changes the rendered system prefix.
#[test]
fn the_admission_token_cache_is_identical_to_a_full_encode() {
    let turned = |assistant: &str, next: &str| {
        json!([
            {"role": "user", "content": "Add 2 and 3."},
            {"role": "assistant", "content": assistant},
            {"role": "user", "content": next}
        ])
    };
    let bodies = [
        (
            "turn 1",
            agent_turn(json!([{"role": "user", "content": "Add 2 and 3."}]), true),
        ),
        ("turn 2", agent_turn(turned("5", "Double it."), true)),
        (
            "turn 3",
            agent_turn(
                json!([
                    {"role": "user", "content": "Add 2 and 3."},
                    {"role": "assistant", "content": "5"},
                    {"role": "user", "content": "Double it."},
                    {"role": "assistant", "content": "10"},
                    {"role": "user", "content": "Now a test."}
                ]),
                true,
            ),
        ),
        // The system preamble changes with the control, so this turn cannot
        // reuse the conversation; it must still answer with the same ids.
        (
            "turn 4 (thinking off)",
            agent_turn(
                json!([
                    {"role": "user", "content": "Add 2 and 3."},
                    {"role": "assistant", "content": "5"},
                    {"role": "user", "content": "Double it."},
                    {"role": "assistant", "content": "10"},
                    {"role": "user", "content": "Now a test."}
                ]),
                false,
            ),
        ),
    ];
    let warm = dsml_serving("", false);
    let mut lengths = Vec::new();
    let mut reuse = Vec::new();
    for (name, body) in bodies {
        let cached = omp_input(&warm, &body);
        let fresh = omp_input(&dsml_serving("", false), &body);
        assert_eq!(
            cached.ids, fresh.ids,
            "{name}: ids differ from a full encode"
        );
        assert_eq!(
            cached.session_boundary, fresh.session_boundary,
            "{name}: the session boundary differs"
        );
        lengths.push(cached.ids.len());
        reuse.push(
            warm.prompt_tokens
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .stats(),
        );
    }
    assert!(
        reuse[1].hits > reuse[0].hits && reuse[2].hits > reuse[1].hits,
        "each turn of one conversation is a token-cache hit: {reuse:?}"
    );
    assert!(
        reuse[1].render_hits > reuse[0].render_hits && reuse[2].render_hits > reuse[1].render_hits,
        "each turn continues the previous render: {reuse:?}"
    );
    assert_eq!(
        reuse[3].render_hits, reuse[2].render_hits,
        "a thinking toggle is not a render-prefix hit: {reuse:?}"
    );
    assert!(
        reuse[1].reused_tokens - reuse[0].reused_tokens >= (lengths[0] as u64) * 9 / 10,
        "turn 2 reuses turn 1's prompt: {} of {} ids ({reuse:?})",
        reuse[1].reused_tokens - reuse[0].reused_tokens,
        lengths[0]
    );
    assert!(
        reuse[2].reused_tokens - reuse[1].reused_tokens >= (lengths[1] as u64) * 9 / 10,
        "turn 3 reuses turn 2's prompt ({reuse:?})"
    );
}

/// The cached-turn cell's shape: turn 2 appends a user message with no
/// assistant reply, so the renderer merges the two user turns. The render
/// cache must continue the previous render with the merge's `\n\n` separator,
/// not a second `<｜User｜>` marker, and the ids must equal a full encode.
#[test]
fn a_user_only_next_turn_continues_the_cached_render() {
    let warm = dsml_serving("", false);
    let turn1 = agent_turn(json!([{"role": "user", "content": "Add 2 and 3."}]), true);
    let turn2 = agent_turn(
        json!([
            {"role": "user", "content": "Add 2 and 3."},
            {"role": "user", "content": "Double it."}
        ]),
        true,
    );
    let first = omp_input(&warm, &turn1);
    let before = warm
        .prompt_tokens
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .stats();
    let cached = omp_input(&warm, &turn2);
    let after = warm
        .prompt_tokens
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .stats();
    let fresh = omp_input(&dsml_serving("", false), &turn2);
    assert_eq!(
        cached.ids, fresh.ids,
        "the merged continuation equals the full encode"
    );
    assert_eq!(cached.session_boundary, fresh.session_boundary);
    assert!(
        after.render_hits > before.render_hits,
        "the user-only turn continues the previous render: {before:?} -> {after:?}"
    );
    assert!(
        after.reused_tokens - before.reused_tokens >= (first.ids.len() as u64) * 9 / 10,
        "the previous prompt's ids are reused: {after:?}"
    );
}

/// Measurement probe for the suffix-tokenize prediction (`docs/454`).
///
/// ```text
/// cargo test --release -p ember-cli --bin ember -- \
///   --ignored --nocapture admission_suffix_reuse_costs
/// ```
///
/// Per prompt size it prints the body parse, the render, a full tokenize, the
/// suffix tokenize at the cache's cut, the session block chain, and the
/// production `chat_input` with an empty cache (today) and with the previous
/// turn resident (this change). The only assertion is identity: the probe's
/// cut plus the previous ids must be the full encode, and the warm path's ids
/// must equal the cold path's.
#[test]
#[ignore = "measurement probe: prints admission costs, not a test gate"]
fn admission_suffix_reuse_costs() {
    use std::time::Instant;

    let paragraph = "The quick brown fox jumps over the lazy dog while the compiler \
        reads the symbol table, resolves the relocation and emits the section. \
        fn main() { let n = 42; println!(\"{n}\"); }\n";
    let probe = dsml_serving("", false);
    let unit = probe
        .tokenizer
        .encode(paragraph)
        .expect("filler encodes")
        .len()
        .max(1);
    let filler = paragraph.repeat(2);
    // Two messages per pair, each two paragraphs.
    let per_pair = unit * 4;

    // The 41k row is the WAR-ROOM cached-turn shape (#564 c22453: a 41,446
    // token prompt, 98 % cached, 0.430 s TTFT); the others stay for the
    // #360/#454 lineage.
    for target in [40_810usize, 163_395, 238_913, 452_210] {
        let pairs = (target / per_pair).max(2);
        let base: Vec<Value> = std::iter::once(json!({
            "role": "system",
            "content": "You are a coding assistant. Use the tools."
        }))
        .chain((0..pairs).flat_map(|_| {
            [
                json!({"role": "user", "content": filler}),
                json!({"role": "assistant", "content": filler}),
            ]
        }))
        .collect();
        // The previous turn ends on a user message; this turn appends the
        // answer and the next user message, so the previous render is a byte
        // prefix of this one.
        let mut previous = base.clone();
        previous.push(json!({"role": "user", "content": "Summarize the file."}));
        let mut next = previous.clone();
        next.push(json!({"role": "assistant", "content": "It adds two numbers."}));
        next.push(json!({"role": "user", "content": "And the test?"}));
        let turn = |messages: Vec<Value>| {
            json!({
                "model": "deepseek-v4-test",
                "messages": messages,
                "tools": tool_declarations(),
                "max_tokens": 64,
                "stream": false,
                "reasoning_effort": "high"
            })
        };
        let previous_body = turn(previous.clone());
        let next_body = turn(next);
        let next_bytes = serde_json::to_vec(&next_body).expect("body bytes");
        // The cached-turn cell's shape: the next turn appends a user message
        // with no assistant reply, so the renderer merges the two user turns.
        let mut user_only = previous;
        user_only.push(json!({"role": "user", "content": "And the test?"}));
        let user_only_body = turn(user_only);

        // `Serving` has a `Drop` impl (the #563 stop leak), so the field is
        // cloned, not moved out.
        let tokenizer = std::sync::Arc::clone(&dsml_serving("", false).tokenizer);
        let front = dsml_frontend();
        let parse_start = Instant::now();
        let parsed: Value = serde_json::from_slice(&next_bytes).expect("body parses");
        let parse_us = parse_start.elapsed().as_micros();

        let render_start = Instant::now();
        let rendered =
            crate::recipe_conformance::ember_rendered(&front, &parsed).expect("the prompt renders");
        let render_us = render_start.elapsed().as_micros();

        let tokenize_start = Instant::now();
        let full = tokenizer
            .encode_prompt_with_edges(&rendered.text, &rendered.special_ranges)
            .expect("full encode");
        let tokenize_us = tokenize_start.elapsed().as_micros();

        let previous_rendered = crate::recipe_conformance::ember_rendered(&front, &previous_body)
            .expect("the previous prompt renders");
        let previous_full = tokenizer
            .encode_prompt_with_edges(&previous_rendered.text, &previous_rendered.special_ranges)
            .expect("previous encode");
        let mut lcp = 0;
        let limit = previous_rendered.text.len().min(rendered.text.len());
        while lcp < limit && previous_rendered.text.as_bytes()[lcp] == rendered.text.as_bytes()[lcp]
        {
            lcp += 1;
        }
        let cut = previous_full
            .edges
            .iter()
            .rev()
            .find(|(byte, _)| {
                *byte == 0
                    || (*byte <= lcp
                        && rendered
                            .special_ranges
                            .iter()
                            .any(|range| range.start == *byte || range.end == *byte))
            })
            .copied()
            .expect("byte 0 is an edge");
        let suffix_start = Instant::now();
        let suffix = tokenizer
            .encode_prompt_from(&rendered.text, &rendered.special_ranges, cut.0)
            .expect("suffix encode")
            .ids;
        let suffix_us = suffix_start.elapsed().as_micros();
        let joined: Vec<u32> = previous_full.ids[..cut.1]
            .iter()
            .chain(&suffix)
            .copied()
            .collect();
        assert_eq!(joined, full.ids, "the probe's cut is exact");

        let chain_start = Instant::now();
        let chain = crate::session_cache::BlockChain::new(128, [0u8; 32], &full.ids);
        let chain_us = chain_start.elapsed().as_micros();

        let warm = dsml_serving("", false);
        let cold_serving = dsml_serving("", false);
        let cold_start = Instant::now();
        let cold = omp_input(&cold_serving, &next_body);
        let cold_admit_us = cold_start.elapsed().as_micros();
        // Prime the warm cache with the previous turn, then measure this one.
        let previous_input = omp_input(&warm, &previous_body);
        // The previous turn's admission built its chain; do the same here while
        // its render is the cache's front entry, as production's admission does.
        let _ = warm
            .prompt_tokens
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .chain_for(&previous_input.ids, 128, [0u8; 32]);
        let before = warm
            .prompt_tokens
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stats();
        let warm_start = Instant::now();
        let warm_input = omp_input(&warm, &next_body);
        let warm_admit_us = warm_start.elapsed().as_micros();
        let after = warm
            .prompt_tokens
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stats();
        assert_eq!(cold.ids, warm_input.ids, "the warm path is id-identical");
        let reused = after.reused_tokens - before.reused_tokens;
        let render_hits = after.render_hits - before.render_hits;
        let render_bytes = after.render_reused_bytes - before.render_reused_bytes;
        // The cached-turn shape: a user-only append that the renderer merges.
        let user_warm = dsml_serving("", false);
        let _ = omp_input(&user_warm, &previous_body);
        let user_before = user_warm
            .prompt_tokens
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stats();
        let user_start = Instant::now();
        let user_cached = omp_input(&user_warm, &user_only_body);
        let user_admit_us = user_start.elapsed().as_micros();
        let user_after = user_warm
            .prompt_tokens
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stats();
        let user_fresh = omp_input(&dsml_serving("", false), &user_only_body);
        assert_eq!(
            user_cached.ids, user_fresh.ids,
            "the user-only continuation is the full encode"
        );
        let user_render_hits = user_after.render_hits - user_before.render_hits;
        assert_eq!(
            user_render_hits, 1,
            "the user-only turn continues the cached render"
        );
        // The next render is now the front entry; the memo must reuse the
        // previous chain and hash only the blocks this turn appended.
        let mut prompt_cache = warm.prompt_tokens.lock().unwrap_or_else(|e| e.into_inner());
        let extend_start = Instant::now();
        let extended = prompt_cache.chain_for(&warm_input.ids, 128, [0u8; 32]);
        let extend_us = extend_start.elapsed().as_micros();
        drop(prompt_cache);
        assert_eq!(
            extended.hashes(),
            chain.hashes(),
            "the stored-chain extension is the fresh chain"
        );
        let tokens = full.ids.len();
        println!(
            "[ admit-cost ] tokens {tokens} bytes {}  parse {parse_us} us  render {render_us} us  \
             tokenize_full {tokenize_us} us ({:.2} us/token)  cut {} tokens, suffix {suffix_us} us  \
             chain {chain_us} us ({} blocks)  chain_extend {extend_us} us ({} new blocks)  \
             chat_input cold {cold_admit_us} us  warm {warm_admit_us} us  reused {reused} tokens  \
             render_hits {render_hits} render_reused_bytes {render_bytes}  user_only_warm \
             {user_admit_us} us  user_render_hits {user_render_hits}",
            next_bytes.len(),
            tokenize_us as f64 / tokens.max(1) as f64,
            cut.1,
            chain.blocks(),
            extended.hashed_blocks(),
        );
        assert_eq!(reused as usize, cut.1, "the measured reuse is the cut");
    }
}

/// CPU comparison across revisions. Seed each timed admission with the actual
/// preceding request, not a retry of the timed body. No HTTP parse or GPU work.
#[test]
#[ignore = "measurement probe: recorded tool returns on the recipe frontend"]
fn recorded_tool_return_admission_cost() {
    use std::time::Instant;

    let serving = omp_cache_serving(128);
    let reset = || {
        *serving.prompt_tokens.lock().unwrap() = crate::prompt_token_cache::PromptTokenCache::new();
    };
    for (trace, turn) in [("real-01", 1), ("real-34", 3), ("real-06-k", 12)] {
        let bodies = trace_bodies(trace);
        reset();
        let full = omp_input(&serving, &bodies[turn]);
        let mut elapsed = Vec::new();
        for rep in 0..10 {
            reset();
            omp_input(&serving, &bodies[turn - 1]);
            let before = serving.prompt_tokens.lock().unwrap().stats();
            let start = Instant::now();
            let hit = omp_input(&serving, &bodies[turn]);
            let us = start.elapsed().as_micros();
            assert_eq!(hit.ids, full.ids);
            assert_eq!(hit.session_boundary, full.session_boundary);
            if rep > 0 {
                elapsed.push(us);
            }
            if rep == 9 {
                let after = serving.prompt_tokens.lock().unwrap().stats();
                elapsed.sort_unstable();
                println!(
                    "{trace} turn={turn} ids={} encoded={} render_reused_bytes={} \
                     median_us={} sorted_us={elapsed:?}",
                    hit.ids.len(),
                    after.encoded_tokens - before.encoded_tokens,
                    after.render_reused_bytes - before.render_reused_bytes,
                    elapsed[4]
                );
            }
        }
        if serving.prompt_tokens.lock().unwrap().stats().render_hits == 0 {
            continue; // The parent revision cannot render this continuation.
        }
        // Isolate the renderer from key matching, message conversion, cache
        // storage and tokenization. This is not the cost of admitting a turn.
        let messages = |body| request_messages_for_dsml(body, "", None, true).unwrap();
        let prev = messages(&bodies[turn - 1]);
        let next = messages(&bodies[turn]);
        let tools = crate::grammar_serve::tool_plan(&bodies[turn])
            .unwrap()
            .unwrap()
            .declarations_json(true);
        let mut opts = serving.render.clone();
        apply_reasoning_controls(&mut opts, &bodies[turn], true).unwrap();
        let prior = serving
            .chat
            .render_prompt(&prev, Some(&tools), &opts)
            .unwrap();
        let cut = prior.replay_end.unwrap() - ember_core::dsml::BUILTIN_ASSISTANT_MARKER.len();
        let prefix = ember_core::dsml::RenderedPrefix {
            text: prior.text[..cut].to_owned(),
            special_ranges: prior
                .special_ranges
                .into_iter()
                .take_while(|r| r.end <= cut)
                .collect(),
            leading_system_end: prior.leading_system_end,
            start: prev.len(),
        };
        let direct = || {
            serving
                .chat
                .render_prompt(&next, Some(&tools), &opts)
                .unwrap()
        };
        let continued = || {
            serving
                .chat
                .render_prompt_continuing(
                    &next[prev.len()..],
                    prev.len(),
                    &opts,
                    &prefix,
                    Some(prev.last().unwrap().role.as_str()),
                    true,
                )
                .unwrap()
        };
        assert_eq!(continued(), direct());
        let measure = |f: &dyn Fn() -> ember_core::dsml::RenderedPrompt| {
            let start = Instant::now();
            std::hint::black_box(f());
            start.elapsed().as_nanos()
        };
        let mut a = Vec::new();
        let mut b = Vec::new();
        for _ in 0..8 {
            a.push(measure(&direct));
            b.push(measure(&continued));
            b.push(measure(&continued));
            a.push(measure(&direct));
        }
        a.sort_unstable();
        b.sort_unstable();
        println!(
            "{trace} renderer only, median ns: full={} suffix={}",
            a[8], b[8]
        );
    }
}

/// Interleaved returns: unlike a one-session microbench this includes the
/// search across other sessions' prefixes. Hash IDs and boundaries outside
/// the timer so different revisions can be compared without logging prompts.
#[test]
#[ignore = "measurement probe: 32 distinct recorded agent sessions"]
fn recorded_tool_return_wave_cost() {
    use sha2::{Digest, Sha256};
    use std::time::Instant;

    let serving = omp_cache_serving(128);
    let pairs: Vec<_> = (1..=64)
        .filter_map(|i| {
            let mut turns = trace_bodies(&format!("real-{i:02}")).into_iter();
            Some((turns.next()?, turns.next()?))
        })
        .take(32)
        .collect();
    assert_eq!(pairs.len(), 32);
    for rep in 0..4 {
        *serving.prompt_tokens.lock().unwrap() = crate::prompt_token_cache::PromptTokenCache::new();
        for (prev, _) in &pairs {
            omp_input(&serving, prev);
        }
        let before = serving.prompt_tokens.lock().unwrap().stats();
        let mut sum = std::time::Duration::ZERO;
        let mut shared_id_bytes = 0usize;
        let mut digest = Sha256::new();
        for (_, next) in &pairs {
            let start = Instant::now();
            let hit = omp_input(&serving, next);
            sum += start.elapsed();
            // The request is the only caller here. Its second owner must be
            // the token ring: count shared storage outside the timed section.
            assert_eq!(std::sync::Arc::strong_count(&hit.ids), 2);
            shared_id_bytes += std::mem::size_of_val(hit.ids.as_slice());
            digest.update((hit.session_boundary as u64).to_le_bytes());
            digest.update((hit.ids.len() as u64).to_le_bytes());
            for id in hit.ids.iter() {
                digest.update(id.to_le_bytes());
            }
        }
        let after = serving.prompt_tokens.lock().unwrap().stats();
        println!(
            "C32 rep={rep} sum_us={} render_hits={} encoded={} shared_id_bytes={shared_id_bytes} digest={:x}",
            sum.as_micros(),
            after.render_hits - before.render_hits,
            after.encoded_tokens - before.encoded_tokens,
            digest.finalize()
        );
    }
}
