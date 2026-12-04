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
