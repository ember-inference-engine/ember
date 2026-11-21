//! Wire framing and error-envelope tests.
use super::*;

    #[test]
    fn error_bodies_use_the_protocol_envelope() {
        assert_eq!(
            openai_error(400, "bad"),
            json!({"error": {"message": "bad", "type": "invalid_request_error",
                             "param": null, "code": "invalid_request_error"}})
        );
        assert_eq!(
            openai_error(401, "no")["error"]["type"],
            "authentication_error"
        );
        assert_eq!(
            openai_failure(400, "context_length_exceeded", "too long")["error"]["code"],
            "context_length_exceeded"
        );
        assert_eq!(
            anthropic_error(500, "boom"),
            json!({"type": "error", "error": {"type": "api_error", "message": "boom"}})
        );
        assert_eq!(
            anthropic_error(400, "bad"),
            json!({"type": "error", "error": {"type": "invalid_request_error", "message": "bad"}})
        );
        assert_eq!(ollama_error("nope"), json!({"error": "nope"}));
        assert_eq!(
            model_not_found("x"),
            (
                404,
                json!({"error": {
                    "message": "The model `x` does not exist.",
                    "type": "invalid_request_error",
                    "param": "model",
                    "code": "model_not_found",
                }})
            )
        );
        assert_eq!(WireProtocol::from_path("/api/show"), WireProtocol::Ollama);
        assert_eq!(
            WireProtocol::from_path("/v1/messages/count_tokens"),
            WireProtocol::Messages
        );
    }

    #[test]
    fn auth_accepts_bearer_and_anthropic_key_and_requires_agreement() {
        assert_eq!(authorize(WireProtocol::Chat, None, None, None), Ok(()));
        assert_eq!(
            authorize(WireProtocol::Chat, Some("k"), Some("Bearer k"), None),
            Ok(())
        );
        let error =
            authorize(WireProtocol::Chat, Some("k"), Some("Bearer nope"), None).unwrap_err();
        assert_eq!(error, openai_error(401, "missing or invalid API key"));
        // Anthropic accepts x-api-key alone.
        assert_eq!(
            authorize(WireProtocol::Messages, Some("k"), None, Some("k")),
            Ok(())
        );
        // ... and both must match when both are supplied.
        assert!(authorize(
            WireProtocol::Messages,
            Some("k"),
            Some("Bearer nope"),
            Some("k")
        )
        .is_err());
        // A non-Bearer Authorization header is invalid even with a good x-api-key.
        assert!(authorize(
            WireProtocol::Messages,
            Some("k"),
            Some("Basic k"),
            Some("k")
        )
        .is_err());
        // OpenAI routes ignore x-api-key.
        assert!(authorize(WireProtocol::Chat, Some("k"), None, Some("k")).is_err());
        assert_eq!(
            authorize(WireProtocol::Ollama, Some("k"), Some("Bearer k"), None),
            Ok(())
        );
        // Discovery auth errors keep the OpenAI envelope, not {"error":...}.
        assert_eq!(
            authorize(WireProtocol::Ollama, Some("k"), Some("Bearer nope"), None).unwrap_err(),
            openai_error(401, "missing or invalid API key")
        );
    }

    #[test]
    fn the_files_paths_use_the_anthropic_envelope_on_both_spellings() {
        for path in [
            "/v1/files",
            "/v1/files/file-api-aa",
            "/anthropic/v1/files",
            "/anthropic/v1/files/file-api-aa",
        ] {
            assert_eq!(
                WireProtocol::from_path(path),
                WireProtocol::Messages,
                "{path}"
            );
        }
    }
