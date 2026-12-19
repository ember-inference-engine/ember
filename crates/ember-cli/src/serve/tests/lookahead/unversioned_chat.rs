use super::*;

/// The hosted API's base URL has no `/v1`: a client built for
/// `https://api.deepseek.com` posts `/chat/completions`. The alias names the
/// one chat handler, so repointing such a client at this server needs no
/// URL rewrite.
#[test]
fn the_unversioned_chat_completions_path_names_the_one_chat_handler() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = ["h", "i"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect::<Vec<_>>();
    let mut serving = replay_dsv41_serving(&tokens, false);
    serving.api_keys = Some(std::sync::Arc::new(api_keys::ApiKeys::from_plain("secret")));
    let body = serde_json::to_vec(&serde_json::json!({
        "model": "deepseek-flash",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 4,
    }))
    .expect("json");
    let aliased = run_handle_request_raw(
        &mut serving,
        "POST",
        "/chat/completions",
        body,
        "Authorization: Bearer secret\r\n",
    );
    assert!(aliased.starts_with("HTTP/1.1 200"), "{aliased}");
    assert!(
        aliased.contains("\"object\":\"chat.completion\""),
        "{aliased}"
    );
    assert!(
        aliased.contains("\"prompt_cache_miss_tokens\""),
        "the reply carries the DeepSeek usage split: {aliased}"
    );
}

/// The batch seam admits the alias under the same request rules as the
/// canonical spelling. `prepare_batch_lane` serves every lane of a tagged wave
/// and every untagged wave of more than one job, so a rule keyed on the raw
/// spelling would refuse omp's `tools` turns on `/chat/completions` only when
/// requests overlap.
#[test]
fn the_batch_seam_applies_the_chat_rules_to_the_unversioned_path() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = ["h", "i"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect::<Vec<_>>();
    let outcome = |path: &str, body: &serde_json::Value| -> String {
        let mut serving = replay_dsv41_serving(&tokens, false);
        let (mut conn, client) = pair();
        let bytes = serde_json::to_vec(body).expect("request json");
        let lane = prepare_batch_lane(&mut serving, &mut conn, "", &bytes, path);
        drop(conn);
        match lane {
            Some(_) => "admitted".to_string(),
            None => read_reply(client)
                .split_once("\r\n\r\n")
                .map(|(head, body)| format!("{} {body}", status_line(head)))
                .expect("headers and body"),
        }
    };
    let user = serde_json::json!([{"role": "user", "content": "hi"}]);
    for (case, body) in [
        (
            "tools",
            serde_json::json!({
                "model": "deepseek-flash",
                "max_tokens": 4,
                "messages": user,
                "tools": [{"type": "function", "function": {
                    "name": "lookup", "parameters": {"type": "object"},
                }}],
            }),
        ),
        (
            "response_format",
            serde_json::json!({
                "model": "deepseek-flash",
                "max_tokens": 4,
                "messages": user,
                "response_format": {"type": "json_schema", "json_schema": {
                    "name": "answer",
                    "schema": {"type": "object"},
                }},
            }),
        ),
        (
            "empty messages",
            serde_json::json!({"model": "deepseek-flash", "max_tokens": 4, "messages": []}),
        ),
    ] {
        let canonical = outcome("/v1/chat/completions", &body);
        let aliased = outcome("/chat/completions", &body);
        assert_eq!(aliased, canonical, "{case}: the alias is the chat route");
        assert!(
            !aliased.contains("supported only by"),
            "{case}: the alias passed the chat route's own gate: {aliased}"
        );
    }
}
