use super::{replay_dsv41_live_serving, response_body, run_handle_request};
use serde::Deserialize;

const DSV41_TOKENIZER_ZST: &[u8] =
    include_bytes!("../../../../../fixtures/deepseek-recipe/tokenizer.json.zst");

#[derive(Deserialize)]
struct Inputs {
    argv: Vec<String>,
    bodies: Vec<serde_json::Value>,
}

/// Exercise four-rank argv and the PP22 bodies through the real request
/// handler without opening the live package. The fixture tokenizer determines
/// the prompt lengths; replayed completion IDs are not identity evidence.
#[test]
#[ignore = "builder preflight: TIE_FIXTURE names the run argv and PP22 bodies"]
fn tie_four_rank_frontend_preflight() {
    let path = std::env::var_os("TIE_FIXTURE").expect("TIE_FIXTURE");
    let Inputs { argv, bodies } = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let mut cli = crate::parse_cli_from(argv).expect("serve argv");
    cli.resolve_serve_world(false, |_, _| anyhow::bail!("expected an explicit world"))
        .expect("explicit TP allocation");
    let crate::Cmd::Serve {
        gpus,
        greedy,
        allow_ignore_eos,
        max_batch,
        ..
    } = cli.cmd
    else {
        panic!("not a serve command")
    };
    assert_eq!(gpus.as_deref(), Some("0,1,2,3"));
    assert!(greedy && allow_ignore_eos && max_batch.unwrap() >= 4);
    assert_eq!(bodies.len(), 8);
    let tokenizer = ember_core::Tokenizer::from_json(
        &zstd::stream::decode_all(DSV41_TOKENIZER_ZST)
            .expect("the frozen DSV41 tokenizer decompresses"),
    )
    .expect("the frozen DSV41 tokenizer parses");
    let mut serving = replay_dsv41_live_serving(&[1; 64], false);
    assert!(serving.chat.is_dsml() && serving.chat.refusal().is_none());
    serving.render.style = serving.chat.style;
    serving.render.enable_thinking = None;
    serving.tokenizer = std::sync::Arc::new(tokenizer);
    serving.model_id = "DeepSeek-V4.1-Flash-1017".to_string();
    serving.greedy = greedy;
    serving.allow_ignore_eos = allow_ignore_eos;
    for (body, length) in bodies
        .into_iter()
        .zip([119, 119, 119, 119, 115, 115, 106, 106])
    {
        let reply = run_handle_request(&mut serving, "/v1/chat/completions", body);
        assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
        let reply = response_body(&reply);
        assert_eq!(reply["usage"]["prompt_tokens"], length, "{reply}");
        assert_eq!(
            reply["choices"][0]["token_ids"].as_array().unwrap().len(),
            64
        );
    }
}
