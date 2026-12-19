//! The `lookahead` media tests; split out of `lookahead.rs` unchanged.
use super::*;

#[test]
fn production_handle_request_image_chat_admits_media_at_the_sink() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = ["h", "i", " ", "S", "T", "O", "P"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect::<Vec<_>>();
    let mut serving = replay_serving(false, &tokens, true);
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/quad64.png");
    let (buffered, content, finish, _frames) = handle_buffered_and_stream(
        &mut serving,
        "/v1/chat/completions",
        serde_json::json!({
            "messages": [{"role": "user", "content": "describe"}],
            "images": [path],
            "stop": ["STOP"],
            "max_tokens": 8
        }),
    );
    assert_eq!(
        serving.scripted.as_ref().expect("scripted run").seen_images,
        1,
        "the admitted image reached production generation"
    );
    assert_eq!(buffered["choices"][0]["message"]["content"], "hi ");
    assert_eq!(buffered["choices"][0]["finish_reason"], "stop");
    assert_eq!(content, "hi ");
    assert_eq!(finish.as_deref(), Some("stop"));
    assert!(buffered["usage"]["prompt_tokens_details"]["image_tokens"]
        .as_u64()
        .is_some_and(|tokens| tokens > 0));
}

/// A DSV41 image request runs the production ingress: the marker token is
/// expanded to the declared row-major span, admission sees four feature
/// rows and a 14-token span, and the answer path is the ordinary sink.
/// Before this, `supports_images` was false and the request was refused
/// with no span.
#[test]
fn production_handle_request_dsv41_image_chat_admits_the_row_major_span() {
    use base64::Engine as _;
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = ["h", "i"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect::<Vec<_>>();
    let mut serving = replay_dsv41_serving(&tokens, false);
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/quad64.png");
    let body = response_body(&run_handle_request(
        &mut serving,
        "/v1/chat/completions",
        serde_json::json!({
            "messages": [{"role": "user", "content": [{"type": "text", "text": "describe"},
                {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(std::fs::read(path).unwrap()))}}]}],
            "max_tokens": 8
        }),
    ));
    assert_eq!(
        serving.scripted.as_ref().expect("scripted run").seen_images,
        1,
        "the row-major image reached production generation"
    );
    assert_eq!(
        body["usage"]["prompt_tokens_details"]["image_tokens"], 4,
        "the image contributes four feature rows to usage: {body}"
    );
    // The prompt carries start + 2x(2 features + newline) + end = 8
    // tokens for the image; usage.prompt_tokens counts the whole prompt.
    assert!(body["usage"]["prompt_tokens"].as_u64().unwrap() >= 8);
    assert!(body["choices"][0]["message"]["content"].is_string());
}

/// The chat-input seam resolves the live checkpoint's differently-spelled
/// placeholder by the contract's declared id, not by the recipe spelling.
/// Before the fix this returned the 400 `container: special-token spelling
/// "<｜image｜>" is not in the added vocabulary` after the tower had run.
#[test]
fn a_live_dsv41_image_request_builds_the_chat_input_by_declared_placeholder_id() {
    use base64::Engine as _;
    let serving = replay_dsv41_live_serving(&[1], false);
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tools/acceptance/fixtures/vision/half_left-384.png"
    );
    let body = serde_json::json!({
        "messages": [{"role": "user", "content": [{"type": "text", "text": "what do you see?"},
            {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(std::fs::read(path).unwrap()))}}]}],
        "max_tokens": 4
    });
    let input = chat_input(
        &serving,
        serving.tokenizer.as_ref(),
        &body,
        "/v1/chat/completions",
    )
    .expect("the declared placeholder id resolves");
    assert_eq!(input.images.len(), 1);
    assert_eq!(input.images[0].image_tokens, 169);
    assert!(
        input.ids.contains(&129_280) && input.ids.contains(&129_283),
        "the image marker expanded to the declared row-major span: {:?}",
        input.ids
    );
    assert_eq!(
        input.ids.iter().filter(|id| **id == 129_281).count(),
        169,
        "the span carries one feature token per merged row"
    );
}

/// The same live package through `handle_request`: the production path must
/// select the image's prefill rung, not refuse it at tokenization. The
/// scripted run fakes the tower and the device; the ladder plan is real.
#[test]
fn production_handle_request_serves_the_live_packages_image_marker_by_id() {
    use base64::Engine as _;
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = ["h", "i"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect::<Vec<_>>();
    let mut serving = replay_dsv41_live_serving(&tokens, false);
    serving
        .scripted
        .as_mut()
        .expect("scripted run")
        .stage_prefill = true;
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tools/acceptance/fixtures/vision/half_left-384.png"
    );
    let reply = run_handle_request(
        &mut serving,
        "/v1/chat/completions",
        serde_json::json!({
            "messages": [{"role": "user", "content": [{"type": "text", "text": "what do you see?"},
                {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(std::fs::read(path).unwrap()))}}]}],
            "max_tokens": 4
        }),
    );
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    let body = response_body(&reply);
    assert_eq!(
        serving.scripted.as_ref().expect("scripted run").seen_images,
        1,
        "the image reached production generation"
    );
    assert_eq!(
        body["usage"]["prompt_tokens_details"]["image_tokens"], 169,
        "the 384x384 fixture is 13x13 merged rows: {body}"
    );
    let graphs = &serving
        .scripted
        .as_ref()
        .expect("scripted run")
        .prefill_graphs;
    assert!(
        graphs.iter().any(|name| name == "vision2304"),
        "the 169-token image pads to 1,521 patches, so it selects vision2304: {graphs:?}"
    );
}

/// The exact request chat-demo's first chat sends, on the DeepSeek path:
/// no `max_tokens`, no `anthropic-version`, a `latest_reminder` turn, the
/// server tool declarations, `safety_check` and `title`. It must reach the
/// production renderer (not be refused as an unknown field) and stream the
/// ordinary Anthropic lifecycle.
#[test]
fn production_deepseek_messages_request_streams_chat_demos_first_turn() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = ["h", "i"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect::<Vec<_>>();
    let mut serving = replay_dsv41_serving(&tokens, false);
    // The client's first request verbatim.
    let body = serde_json::json!({
        "model": "deepseek-flash",
        "system": "该助手为DeepSeek，由深度求索公司创造。",
        "messages": [
            {"role": "latest_reminder", "content": "2026-11-16,Monday,,Web,English"},
            {"role": "user", "content": "hello"}
        ],
        "thinking": {"type": "disabled"},
        "safety_check": {"level": "high"},
        "tools": [{"type": "deepseek_read_url", "name": "deepseek_read_url"}],
        "title": {"enabled": true},
        "stream": true
    });
    let reply = run_handle_request_raw(
        &mut serving,
        "POST",
        "/anthropic/v1/messages",
        serde_json::to_vec(&body).expect("json"),
        "",
    );
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    assert!(
        response_headers(&reply)
            .lines()
            .any(|line| line.eq_ignore_ascii_case("Content-Type: text/event-stream")),
        "{reply}"
    );
    for event in [
        "\"type\":\"message_start\"",
        "\"type\":\"content_block_start\"",
        "\"type\":\"text_delta\"",
        "\"type\":\"message_stop\"",
    ] {
        assert!(reply.contains(event), "{event} missing: {reply}");
    }
    assert!(!reply.contains("\"type\":\"error\""), "{reply}");
}

/// The DeepSeek surface's other two path rules: chat-demo's key probe is
/// `GET /models` with `Authorization: Bearer`, and an absent
/// `anthropic-version` is accepted there but not on Anthropic's own
/// `/v1/messages`. A present wrong version is refused on both.
#[test]
fn the_deepseek_paths_map_to_the_one_messages_implementation() {
    let mut serving = replay_dsv41_serving(&[], false);
    serving.api_keys = Some(std::sync::Arc::new(api_keys::ApiKeys::from_plain("secret")));
    let allowed = run_handle_request_raw(
        &mut serving,
        "GET",
        "/models",
        Vec::new(),
        "Authorization: Bearer secret\r\n",
    );
    assert!(allowed.starts_with("HTTP/1.1 200"), "{allowed}");
    assert!(allowed.contains("\"object\":\"list\""), "{allowed}");
    let refused = run_handle_request_raw(&mut serving, "GET", "/models", Vec::new(), "");
    assert!(refused.starts_with("HTTP/1.1 401"), "{refused}");

    let body = serde_json::to_vec(&serde_json::json!({
        "model": "deepseek-flash",
        "messages": [{"role": "user", "content": "hi"}],
    }))
    .expect("json");
    let no_version = run_handle_request_raw(
        &mut serving,
        "POST",
        "/anthropic/v1/messages",
        body.clone(),
        "x-api-key: secret\r\n",
    );
    // No `anthropic-version` and no `max_tokens`: both omissions are legal
    // on this surface, so the request reaches the ordinary reply path.
    assert!(no_version.starts_with("HTTP/1.1 200"), "{no_version}");
    assert!(
        !no_version.contains("max_tokens is required"),
        "{no_version}"
    );
    assert!(
        !no_version.contains("anthropic-version must be"),
        "{no_version}"
    );

    let wrong = run_handle_request_raw(
        &mut serving,
        "POST",
        "/anthropic/v1/messages",
        body.clone(),
        "x-api-key: secret\r\nanthropic-version: 1999-01-01\r\n",
    );
    assert!(wrong.starts_with("HTTP/1.1 400"), "{wrong}");
    assert!(wrong.contains("anthropic-version must be"), "{wrong}");

    let native = run_handle_request_raw(
        &mut serving,
        "POST",
        "/v1/messages",
        body,
        "x-api-key: secret\r\n",
    );
    assert!(native.starts_with("HTTP/1.1 400"), "{native}");
    assert!(native.contains("anthropic-version must be"), "{native}");
}

/// A `--token-hashes` boot end to end: the server holds only digests, the
/// host's own token is answered 200 on both the plain-bearer and the protocol
/// routes, and a wrong or absent token gets the 401 the plain key always had,
/// moving `ember_unauthorized_total` once per refusal.
#[test]
fn a_token_hashes_boot_answers_the_matching_token_and_refuses_the_rest() {
    let path =
        std::env::temp_dir().join(format!("ember-token-hashes-handle-{}", std::process::id()));
    std::fs::write(
        &path,
        format!(
            "# per-host digests\ncell-a {}\n",
            hex::encode(sha2::Sha256::digest(b"sk-cell-a"))
        ),
    )
    .expect("write");
    let serving_keys =
        api_keys::ApiKeys::from_token_hashes_file(&path).expect("the digest file parses");
    let _ = std::fs::remove_file(&path);

    let mut serving = replay_dsv41_serving(&[], false);
    serving.api_keys = Some(std::sync::Arc::new(serving_keys));
    let allowed = run_handle_request_raw(
        &mut serving,
        "GET",
        "/models",
        Vec::new(),
        "Authorization: Bearer sk-cell-a\r\n",
    );
    assert!(allowed.starts_with("HTTP/1.1 200"), "{allowed}");
    let refused = run_handle_request_raw(
        &mut serving,
        "GET",
        "/models",
        Vec::new(),
        "Authorization: Bearer sk-cell-b\r\n",
    );
    assert!(refused.starts_with("HTTP/1.1 401"), "{refused}");
    assert!(
        refused.contains("missing or wrong bearer token"),
        "{refused}"
    );
    let absent = run_handle_request_raw(&mut serving, "GET", "/models", Vec::new(), "");
    assert!(absent.starts_with("HTTP/1.1 401"), "{absent}");
    assert_eq!(serving.metrics.unauthorized, 2, "one per 401 answer");

    // The protocol route keeps Flare's envelope and also names the token on
    // the connection for the usage series.
    let tags = run_handle_request_raw(
        &mut serving,
        "GET",
        "/api/tags",
        Vec::new(),
        "Authorization: Bearer sk-cell-a\r\n",
    );
    assert!(tags.starts_with("HTTP/1.1 200"), "{tags}");
}

/// The DeepSeek alias and the browser grant compose: the preflight is
/// answered after canonicalisation, and a real stream on the alias carries
/// the same grant. A stack that canonicalised only after the preflight (or
/// not at all) would 405 the browser before the first token.
#[test]
fn a_deepseek_preflight_and_stream_carry_the_configured_cors_grant() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = ["h", "i"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect::<Vec<_>>();
    let mut serving = replay_dsv41_serving(&tokens, false);
    serving.cors_origins = vec!["http://ui.example".to_string()];
    let headers = "Origin: http://ui.example\r\n\
                       Access-Control-Request-Method: POST\r\n\
                       Access-Control-Request-Headers: x-api-key,content-type\r\n";
    let preflight = run_handle_request_raw(
        &mut serving,
        "OPTIONS",
        "/anthropic/v1/messages",
        Vec::new(),
        headers,
    );
    assert!(preflight.starts_with("HTTP/1.1 204"), "{preflight}");
    assert!(
            response_headers(&preflight)
                .lines()
                .any(|line| line
                    .eq_ignore_ascii_case("Access-Control-Allow-Origin: http://ui.example")),
            "{preflight}"
        );

    let body = serde_json::to_vec(&serde_json::json!({
        "model": "deepseek-flash",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": true,
    }))
    .expect("json");
    let stream = run_handle_request_raw(
        &mut serving,
        "POST",
        "/anthropic/v1/messages",
        body,
        "Origin: http://ui.example\r\n",
    );
    assert!(stream.starts_with("HTTP/1.1 200"), "{stream}");
    assert!(
            response_headers(&stream)
                .lines()
                .any(|line| line
                    .eq_ignore_ascii_case("Access-Control-Allow-Origin: http://ui.example")),
            "{stream}"
        );
}

pub(crate) fn multipart_file_body(
    boundary: &str,
    purpose: Option<&str>,
    filename: &str,
    media_type: &str,
    data: &[u8],
) -> Vec<u8> {
    let mut body = Vec::new();
    if let Some(purpose) = purpose {
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\n\
                     {purpose}\r\n"
            )
            .as_bytes(),
        );
    }
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; \
                 filename=\"{filename}\"\r\nContent-Type: {media_type}\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(data);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    body
}

/// chat-demo's attachment path end to end at the HTTP seam: upload a
/// Markdown document, ask a Messages request that names its `file_id`, and
/// see the same token count as the inlined text. The upload is scoped to
/// the credential, and delete removes the id for every later reference.
#[test]
fn the_files_route_inlines_a_document_in_messages() {
    let mut serving = replay_dsv41_serving(&[], false);
    let boundary = "EmberBoundary42";
    let text = "# Title\nbody\n";
    let upload = multipart_file_body(
        boundary,
        Some("user_data"),
        "notes.md",
        "text/markdown",
        text.as_bytes(),
    );
    let upload_headers = format!(
        "Content-Type: multipart/form-data; boundary={boundary}\r\n\
             anthropic-beta: files-api-2025-04-14\r\nx-api-key: alpha\r\n"
    );
    let uploaded = run_handle_request_raw(
        &mut serving,
        "POST",
        "/anthropic/v1/files",
        upload,
        &upload_headers,
    );
    assert!(uploaded.starts_with("HTTP/1.1 200"), "{uploaded}");
    let body = response_body(&uploaded);
    let id = body["id"].as_str().expect("file id").to_string();
    assert!(id.starts_with("file-api-"), "{body}");
    assert_eq!(body["filename"], "notes.md");
    assert_eq!(body["mime_type"], "text/markdown");
    assert_eq!(body["size_bytes"], text.len());
    assert_eq!(body["downloadable"], false);

    let document = serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": [
            {"type": "document", "source": {"type": "file", "file_id": id}}
        ]}]
    });
    let counted = run_handle_request_with_headers(
        &mut serving,
        "/anthropic/v1/messages/count_tokens",
        document.clone(),
        "x-api-key: alpha\r\n",
    );
    assert!(counted.starts_with("HTTP/1.1 200"), "{counted}");
    let via_file = response_body(&counted)["input_tokens"]
        .as_u64()
        .expect("input tokens");
    assert!(
        via_file > 0,
        "the file block really carries the document: {counted}"
    );
    let inline = serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": format!("[document: notes.md]\n{text}")}
        ]}]
    });
    let counted = run_handle_request_with_headers(
        &mut serving,
        "/anthropic/v1/messages/count_tokens",
        inline,
        "x-api-key: alpha\r\n",
    );
    assert_eq!(
        response_body(&counted)["input_tokens"].as_u64(),
        Some(via_file),
        "the document is the same text block: {counted}"
    );

    let answer = run_handle_request_with_headers(
        &mut serving,
        "/anthropic/v1/messages",
        document.clone(),
        "x-api-key: alpha\r\n",
    );
    assert!(answer.starts_with("HTTP/1.1 200"), "{answer}");

    // Another credential is another scope: it cannot read or delete it.
    let refused = run_handle_request_with_headers(
        &mut serving,
        "/anthropic/v1/messages",
        document.clone(),
        "x-api-key: beta\r\n",
    );
    assert!(refused.starts_with("HTTP/1.1 400"), "{refused}");
    assert!(
        refused.contains("file_ids do not exist or are not created under your account"),
        "{refused}"
    );
    let delete_other = run_handle_request_raw(
        &mut serving,
        "DELETE",
        &format!("/anthropic/v1/files/{id}"),
        Vec::new(),
        "x-api-key: beta\r\n",
    );
    assert!(delete_other.starts_with("HTTP/1.1 404"), "{delete_other}");

    let deleted = run_handle_request_raw(
        &mut serving,
        "DELETE",
        &format!("/anthropic/v1/files/{id}"),
        Vec::new(),
        "x-api-key: alpha\r\n",
    );
    assert!(deleted.starts_with("HTTP/1.1 200"), "{deleted}");
    assert_eq!(response_body(&deleted)["type"], "file_deleted");
    let after = run_handle_request_with_headers(
        &mut serving,
        "/anthropic/v1/messages",
        document,
        "x-api-key: alpha\r\n",
    );
    assert!(after.starts_with("HTTP/1.1 400"), "{after}");
    assert!(
        after.contains("file_ids do not exist or are not created under your account"),
        "{after}"
    );
}

/// The turn chat-demo performs, over the real front: preflight the upload
/// from the page origin, upload a Markdown document with the client's
/// `user_data` purpose, then stream a Messages request that names the
/// `file_id`. The replay model answers "hi"; the smoke is that the upload,
/// the block resolution, the grant and the SSE writer compose end to end.
#[test]
fn the_chat_demo_attachment_turn_streams_an_answer() {
    use std::io::{Read as _, Write as _};

    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = vec![ids[&'h'], ids[&'i']];
    let addr = spawn_front_dispatch(
        vec!["http://ui.example".to_string()],
        Some(std::sync::Arc::new(api_keys::ApiKeys::from_plain("secret"))),
        tokens,
    );
    let origin = "Origin: http://ui.example\r\n";
    let boundary = "EmberSmoke42";

    // The browser preflights the multipart POST: `x-api-key`,
    // `anthropic-beta` and `content-type` are not CORS-safelisted.
    let mut client = std::net::TcpStream::connect(addr).expect("connect");
    client
        .set_read_timeout(Some(std::time::Duration::from_secs(5)))
        .expect("read timeout");
    client
        .write_all(
            format!(
                "OPTIONS /anthropic/v1/files HTTP/1.1\r\nHost: test\r\n{origin}\
                     Access-Control-Request-Method: POST\r\n\
                     Access-Control-Request-Headers: x-api-key,anthropic-beta,content-type\r\n\r\n"
            )
            .as_bytes(),
        )
        .expect("preflight");
    let reply = read_reply(client);
    assert!(reply.starts_with("HTTP/1.1 204"), "{reply}");
    assert!(
        reply
            .to_ascii_lowercase()
            .contains("access-control-allow-origin: http://ui.example"),
        "{reply}"
    );

    let upload = multipart_file_body(
        boundary,
        Some("user_data"),
        "notes.md",
        "text/markdown",
        b"# Notes\nbody\n",
    );
    let mut client = std::net::TcpStream::connect(addr).expect("connect");
    client
        .set_read_timeout(Some(std::time::Duration::from_secs(5)))
        .expect("read timeout");
    client
        .write_all(
            format!(
                "POST /anthropic/v1/files HTTP/1.1\r\nHost: test\r\n{origin}\
                     x-api-key: secret\r\nanthropic-beta: files-api-2025-04-14\r\n\
                     Content-Type: multipart/form-data; boundary={boundary}\r\n\
                     Content-Length: {}\r\n\r\n",
                upload.len()
            )
            .as_bytes(),
        )
        .expect("upload header");
    client.write_all(&upload).expect("upload body");
    let reply = read_reply(client);
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    assert!(
        reply
            .to_ascii_lowercase()
            .contains("access-control-allow-origin: http://ui.example"),
        "{reply}"
    );
    let (_, body) = reply.split_once("\r\n\r\n").expect("upload body");
    let file: serde_json::Value = serde_json::from_str(body).expect("file object");
    let id = file["id"].as_str().expect("file id").to_string();

    let body = serde_json::json!({
        "model": "deepseek-flash",
        "stream": true,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "document", "source": {"type": "file", "file_id": id}},
                {"type": "text", "text": "Summarize the attachment."}
            ]
        }]
    })
    .to_string();
    let mut client = std::net::TcpStream::connect(addr).expect("connect");
    client
        .set_read_timeout(Some(std::time::Duration::from_secs(5)))
        .expect("read timeout");
    client
        .write_all(
            format!(
                "POST /anthropic/v1/messages HTTP/1.1\r\nHost: test\r\n{origin}\
                     x-api-key: secret\r\nanthropic-beta: files-api-2025-04-14\r\n\
                     Content-Type: application/json\r\nAccept: text/event-stream\r\n\
                     Content-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .as_bytes(),
        )
        .expect("messages request");
    // The replay prefill can take longer than the generic 2 s reply
    // helper; the stream itself is the thing under test, so wait it out.
    let mut bytes = Vec::new();
    client
        .set_read_timeout(Some(std::time::Duration::from_secs(10)))
        .expect("stream timeout");
    client.read_to_end(&mut bytes).expect("the whole stream");
    let reply = String::from_utf8_lossy(&bytes);
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    assert!(
        reply
            .to_ascii_lowercase()
            .contains("content-type: text/event-stream"),
        "{reply}"
    );
    assert!(
        reply
            .to_ascii_lowercase()
            .contains("access-control-allow-origin: http://ui.example"),
        "{reply}"
    );
    assert!(reply.contains("message_start"), "{reply}");
    // The replay publishes one delta per token; the client concatenates
    // them into the "hi" answer it renders.
    assert!(
        reply.contains(r#""text":"h""#) && reply.contains(r#""text":"i""#),
        "the scripted answer renders: {reply}"
    );
    assert!(reply.contains("message_stop"), "{reply}");
}

/// The two attachment kinds this build cannot render are refused by name
/// before tokenization: a PDF because no text extractor is linked, an image
/// because the Messages surface serves no vision lane. chat-demo renders
/// both as the error message on the turn.
#[test]
fn a_pdf_or_image_file_is_refused_by_name() {
    let mut serving = replay_dsv41_serving(&[], false);
    // chat-demo uploads PDF/Word/PowerPoint with the layout-recognition
    // purpose. No parser is linked, and the wording is its parse-failure
    // card, not a generic upload error.
    let pdf = multipart_file_body(
        "B",
        Some("rich_layout_recognition"),
        "paper.pdf",
        "application/pdf",
        b"%PDF-1.7",
    );
    let uploaded = run_handle_request_raw(
        &mut serving,
        "POST",
        "/anthropic/v1/files",
        pdf,
        "Content-Type: multipart/form-data; boundary=B\r\nx-api-key: alpha\r\n",
    );
    assert!(uploaded.starts_with("HTTP/1.1 400"), "{uploaded}");
    assert!(
        uploaded.contains("Failed to recognize the file"),
        "{uploaded}"
    );
    for (filename, media_type, bytes, reference, expected) in [
        (
            "paper.pdf",
            "application/pdf",
            b"%PDF-1.7".to_vec(),
            serde_json::json!({
                "type": "document",
                "source": {"type": "file", "file_id": ""}
            }),
            "PDF documents are not supported",
        ),
        (
            "picture.png",
            "image/png",
            b"\x89PNG".to_vec(),
            serde_json::json!({
                "type": "image",
                "source": {"type": "file", "file_id": ""}
            }),
            "image content is not supported on /v1/messages",
        ),
    ] {
        let upload = multipart_file_body("B", None, filename, media_type, &bytes);
        let uploaded = run_handle_request_raw(
            &mut serving,
            "POST",
            "/v1/files",
            upload,
            "Content-Type: multipart/form-data; boundary=B\r\nx-api-key: alpha\r\n",
        );
        assert!(
            uploaded.starts_with("HTTP/1.1 200"),
            "{filename}: {uploaded}"
        );
        let id = response_body(&uploaded)["id"]
            .as_str()
            .expect("file id")
            .to_string();
        let mut reference = reference;
        reference["source"]["file_id"] = serde_json::json!(id);
        let request = serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": [reference]}]
        });
        let reply = run_handle_request_with_headers(
            &mut serving,
            "/anthropic/v1/messages",
            request,
            "x-api-key: alpha\r\n",
        );
        assert!(reply.starts_with("HTTP/1.1 400"), "{filename}: {reply}");
        assert!(reply.contains(expected), "{filename}: {reply}");
    }
}

/// One real accept front wired to the production handler: the front reads
/// and parses the socket, hands the job to the dispatch thread, and
/// `Serving::handle_request` answers it. The handler is built on that
/// thread because `Serving` is not `Send`; the front's origin list is
/// copied into both sides, exactly as the boot does.
pub(crate) fn spawn_front_dispatch(
    cors_origins: Vec<String>,
    api_keys: Option<std::sync::Arc<api_keys::ApiKeys>>,
    tokens: Vec<u32>,
) -> std::net::SocketAddr {
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize};

    static PENDING: AtomicUsize = AtomicUsize::new(0);
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (tx, work) = std::sync::mpsc::sync_channel::<Job>(16);
    let config = front::FrontConfig {
        world: None,
        limit: std::sync::Arc::new(crate::accept::Limit::bounded(8).expect("limit")),
        read_timeout: std::time::Duration::from_secs(5),
        pending_limit: 8,
        pending: &PENDING,
        malformed_reads: std::sync::Arc::new(AtomicU64::new(0)),
        wave_delivery: std::sync::Arc::new(WaveDelivery::default()),
        context_dead: std::sync::Arc::new(AtomicBool::new(false)),
        graphs_ready: std::sync::Arc::new(GraphSeedStatus::complete()),
        metrics_snapshot: std::sync::Arc::new(front::MetricsSnapshot::default()),
        cors_origins: cors_origins.clone(),
        self_test: None,
        lane_witness: Default::default(),
        drain: &crate::serve::drain::GLOBAL,
        dp_ep_pre_prep: None,
        discovery: None,
    };
    std::thread::spawn(move || {
        front::run_front(listener, tx, config, std::time::Instant::now()).expect("front runs");
    });
    std::thread::spawn(move || {
        let mut serving = replay_dsv41_serving(&tokens, false);
        serving.api_keys = api_keys;
        serving.cors_origins = cors_origins;
        for job in work {
            let Some((method, path, body, headers)) = job.request else {
                continue;
            };
            // The job's stamp is the front's arrival clock, the same one
            // the production dispatch loop passes as the row's queue wait.
            let enqueued_at = Some(job.enqueued_at);
            let mut conn = NetConn::new(job.stream);
            if let Err(error) =
                serving.handle_request(&mut conn, method, path, body, headers, enqueued_at)
            {
                eprintln!("dispatch: {error:#}");
            }
        }
    });
    addr
}

/// `GET /models` is chat-demo's key probe and the browser makes it from its
/// page origin, so the front path must carry the grant, not only a direct
/// `handle_request` call. Both spellings are driven through the real accept
/// front: the route answer echoes the listed origin with `Vary: Origin`,
/// an unlisted origin is served without a grant, and the preflight on the
/// same path is answered after the front's handoff.
#[test]
fn the_models_key_probe_carries_the_cors_grant_through_the_accept_front() {
    use std::io::Write as _;

    let addr = spawn_front_dispatch(
        vec!["http://ui.example".to_string()],
        Some(std::sync::Arc::new(api_keys::ApiKeys::from_plain("secret"))),
        Vec::new(),
    );
    for path in ["/models", "/anthropic/v1/models"] {
        let mut client = std::net::TcpStream::connect(addr).expect("connect");
        client
            .set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .expect("read timeout");
        client
            .write_all(
                format!(
                    "GET {path} HTTP/1.1\r\nHost: test\r\nOrigin: http://ui.example\r\n\
                         Authorization: Bearer secret\r\n\r\n"
                )
                .as_bytes(),
            )
            .expect("models request");
        let reply = read_reply(client);
        assert!(reply.starts_with("HTTP/1.1 200"), "{path}: {reply}");
        assert!(reply.contains("\"object\":\"list\""), "{path}: {reply}");
        assert!(
            reply
                .lines()
                .any(|line| line
                    .eq_ignore_ascii_case("Access-Control-Allow-Origin: http://ui.example")),
            "{path}: {reply}"
        );
        assert!(
            reply
                .lines()
                .any(|line| line.eq_ignore_ascii_case("Vary: Origin")),
            "{path}: {reply}"
        );
    }

    // An unlisted origin is still served (CORS is a grant, not auth), but
    // with no `Access-Control-*` header.
    let mut client = std::net::TcpStream::connect(addr).expect("connect");
    client
        .set_read_timeout(Some(std::time::Duration::from_secs(5)))
        .expect("read timeout");
    client
        .write_all(
            b"GET /models HTTP/1.1\r\nHost: test\r\nOrigin: http://other.example\r\n\
                  Authorization: Bearer secret\r\n\r\n",
        )
        .expect("unlisted-origin request");
    let reply = read_reply(client);
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    assert!(
        !reply.to_ascii_lowercase().contains("access-control-"),
        "{reply}"
    );

    let mut client = std::net::TcpStream::connect(addr).expect("connect");
    client
        .set_read_timeout(Some(std::time::Duration::from_secs(5)))
        .expect("read timeout");
    client
        .write_all(
            b"OPTIONS /models HTTP/1.1\r\nHost: test\r\nOrigin: http://ui.example\r\n\
                  Access-Control-Request-Method: GET\r\n\
                  Access-Control-Request-Headers: authorization\r\n\r\n",
        )
        .expect("preflight request");
    let reply = read_reply(client);
    assert!(reply.starts_with("HTTP/1.1 204"), "{reply}");
    assert!(
            reply
                .lines()
                .any(|line| line
                    .eq_ignore_ascii_case("Access-Control-Allow-Origin: http://ui.example")),
            "{reply}"
        );
    assert!(
        reply
            .lines()
            .any(|line| line.eq_ignore_ascii_case("Vary: Origin")),
        "{reply}"
    );
}

/// Two DSV41 images: both markers are expanded, their feature rows
/// accumulate (4 + 4), and neither image is dropped by the span placement.
#[test]
fn production_handle_request_dsv41_two_images_accumulate_feature_rows() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = ["h", "i"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect::<Vec<_>>();
    let mut serving = replay_dsv41_serving(&tokens, false);
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/quad64.png");
    let body = response_body(&run_handle_request(
        &mut serving,
        "/v1/chat/completions",
        serde_json::json!({
            "messages": [{"role": "user", "content": "describe"}],
            "images": [path, path],
            "max_tokens": 4
        }),
    ));
    assert_eq!(
        serving.scripted.as_ref().expect("scripted run").seen_images,
        2,
        "both row-major images reached production generation"
    );
    assert_eq!(
        body["usage"]["prompt_tokens_details"]["image_tokens"], 8,
        "two images contribute four feature rows each: {body}"
    );
}

#[test]
fn production_handle_request_audio_chat_admits_media_at_the_sink() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = ["h", "i", " ", "S", "T", "O", "P"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect::<Vec<_>>();
    let mut serving = replay_serving(true, &tokens, true);
    let wav = audio_wav_pcm(&audible_pcm(16_000), 16_000, 1);
    let body = audio_request(vec![
        serde_json::json!({"type": "text", "text": "hi"}),
        audio_part(&wav, "wav"),
    ]);
    let mut body = body;
    body["stop"] = serde_json::json!(["STOP"]);
    body["max_tokens"] = serde_json::json!(8);
    let (buffered, content, finish, _frames) =
        handle_buffered_and_stream(&mut serving, "/v1/chat/completions", body);
    let seen = serving
        .scripted
        .as_ref()
        .expect("scripted run")
        .seen_audio_tokens;
    assert!(
        seen > 0,
        "the admitted WAV reached production generation with {seen} audio tokens"
    );
    assert_eq!(buffered["choices"][0]["message"]["content"], "hi ");
    assert_eq!(buffered["choices"][0]["finish_reason"], "stop");
    assert_eq!(content, "hi ");
    assert_eq!(finish.as_deref(), Some("stop"));
    assert!(buffered["usage"]["prompt_tokens_details"]["audio_tokens"]
        .as_u64()
        .is_some_and(|tokens| tokens > 0));
}
