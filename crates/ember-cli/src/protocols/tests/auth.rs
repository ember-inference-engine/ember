//! The bearer-check decision: which spellings authenticate, which envelope a
//! refusal uses, and the matched token's name for the per-token usage series.
use super::*;

#[test]
fn auth_accepts_bearer_and_anthropic_key_and_requires_agreement() {
    let keys = crate::serve::api_keys::ApiKeys::from_plain("k");
    let name = |keys: &crate::serve::api_keys::ApiKeys| Some(keys.check("k").expect("known"));
    // An open boot authenticates nothing and names nothing.
    assert_eq!(authorize(WireProtocol::Chat, None, None, None), Ok(None));
    // A match returns the token's name for the per-token usage series.
    assert_eq!(
        authorize(WireProtocol::Chat, Some(&keys), Some("Bearer k"), None),
        Ok(name(&keys))
    );
    let error = authorize(WireProtocol::Chat, Some(&keys), Some("Bearer nope"), None).unwrap_err();
    assert_eq!(error, openai_error(401, "missing or invalid API key"));
    // Anthropic accepts x-api-key alone.
    assert_eq!(
        authorize(WireProtocol::Messages, Some(&keys), None, Some("k")),
        Ok(name(&keys))
    );
    // ... and both must match when both are supplied.
    assert!(authorize(
        WireProtocol::Messages,
        Some(&keys),
        Some("Bearer nope"),
        Some("k")
    )
    .is_err());
    // A non-Bearer Authorization header is invalid even with a good x-api-key.
    assert!(authorize(
        WireProtocol::Messages,
        Some(&keys),
        Some("Basic k"),
        Some("k")
    )
    .is_err());
    // OpenAI routes ignore x-api-key.
    assert!(authorize(WireProtocol::Chat, Some(&keys), None, Some("k")).is_err());
    assert_eq!(
        authorize(WireProtocol::Ollama, Some(&keys), Some("Bearer k"), None),
        Ok(name(&keys))
    );
    // Discovery auth errors keep the OpenAI envelope, not {"error": ...}.
    assert_eq!(
        authorize(WireProtocol::Ollama, Some(&keys), Some("Bearer nope"), None).unwrap_err(),
        openai_error(401, "missing or invalid API key")
    );
}

#[test]
fn auth_names_the_matched_token_among_many() {
    let path = std::env::temp_dir().join(format!("ember-wire-auth-{}", std::process::id()));
    std::fs::write(
        &path,
        format!(
            "cell-a {}\ncell-b {}\n",
            hex::encode(sha2::Sha256::digest(b"tok-a")),
            hex::encode(sha2::Sha256::digest(b"tok-b"))
        ),
    )
    .expect("write");
    let keys =
        crate::serve::api_keys::ApiKeys::from_token_hashes_file(&path).expect("the digests parse");
    let _ = std::fs::remove_file(&path);
    assert_eq!(
        authorize(WireProtocol::Chat, Some(&keys), Some("Bearer tok-b"), None).unwrap(),
        Some("cell-b".into())
    );
    assert!(authorize(WireProtocol::Chat, Some(&keys), Some("Bearer tok-c"), None).is_err());
}
