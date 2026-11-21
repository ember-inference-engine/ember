//! API-compat stream fixture tests.
use super::*;

    /// Parsed SSE frames: `(event, data)` in order, dropping the OpenAI
    /// `[DONE]` sentinel. Byte order and the exemplar ids are not the contract;
    /// field presence and values are.
    fn fixture_frames(text: &str) -> Vec<(Option<String>, Value)> {
        let mut frames = Vec::new();
        let mut event = None;
        for line in text.lines() {
            if let Some(name) = line.strip_prefix("event: ") {
                event = Some(name.to_string());
            } else if let Some(data) = line.strip_prefix("data: ") {
                if data == "[DONE]" {
                    continue;
                }
                frames.push((
                    event.take(),
                    serde_json::from_str(data).expect("fixture data is JSON"),
                ));
            }
        }
        frames
    }

    fn builder_frames(frames: Vec<SseFrame>) -> Vec<(Option<String>, Value)> {
        frames
            .into_iter()
            .map(|frame| (frame.event, frame.data))
            .collect()
    }

    #[test]
    fn api_compat_completions_stream_matches_the_builder() {
        let usage = completions_usage(3, 2, 0, 0);
        let frames = vec![
            completions_chunk(
                "cmpl-ember-example",
                1_700_000_000,
                "org/checkpoint",
                0,
                "Hel",
                None,
                true,
                None,
            ),
            completions_chunk(
                "cmpl-ember-example",
                1_700_000_000,
                "org/checkpoint",
                0,
                "lo",
                None,
                true,
                None,
            ),
            completions_chunk(
                "cmpl-ember-example",
                1_700_000_000,
                "org/checkpoint",
                0,
                "",
                Some("stop"),
                true,
                None,
            ),
            completions_usage_chunk(
                "cmpl-ember-example",
                1_700_000_000,
                "org/checkpoint",
                &usage,
            ),
        ];
        let expected = include_str!("../../../../../fixtures/api-compat/streams/completions.sse");
        let built: Vec<(Option<String>, Value)> =
            frames.into_iter().map(|data| (None, data)).collect();
        assert_eq!(fixture_frames(expected), built);
        assert_eq!(expected.matches("data: [DONE]").count(), 1);
    }

    #[test]
    fn api_compat_completions_multi_stream_matches_the_builder() {
        let usage = completions_usage(6, 4, 0, 0);
        let frames = vec![
            completions_chunk(
                "cmpl-ember-example",
                1_700_000_000,
                "org/checkpoint",
                0,
                "Hi",
                None,
                true,
                None,
            ),
            completions_chunk(
                "cmpl-ember-example",
                1_700_000_000,
                "org/checkpoint",
                1,
                "Hi again",
                None,
                true,
                None,
            ),
            completions_chunk(
                "cmpl-ember-example",
                1_700_000_000,
                "org/checkpoint",
                2,
                "Bye",
                None,
                true,
                None,
            ),
            completions_chunk(
                "cmpl-ember-example",
                1_700_000_000,
                "org/checkpoint",
                3,
                "",
                Some("stop"),
                true,
                None,
            ),
            completions_chunk(
                "cmpl-ember-example",
                1_700_000_000,
                "org/checkpoint",
                0,
                "",
                Some("stop"),
                true,
                None,
            ),
            completions_chunk(
                "cmpl-ember-example",
                1_700_000_000,
                "org/checkpoint",
                1,
                "",
                Some("length"),
                true,
                None,
            ),
            completions_chunk(
                "cmpl-ember-example",
                1_700_000_000,
                "org/checkpoint",
                2,
                "",
                Some("length"),
                true,
                None,
            ),
            completions_usage_chunk(
                "cmpl-ember-example",
                1_700_000_000,
                "org/checkpoint",
                &usage,
            ),
        ];
        let expected = include_str!("../../../../../fixtures/api-compat/streams/completions.multi.sse");
        let built: Vec<(Option<String>, Value)> =
            frames.into_iter().map(|data| (None, data)).collect();
        assert_eq!(fixture_frames(expected), built);
        assert_eq!(expected.matches("data: [DONE]").count(), 1);
    }

    #[test]
    fn api_compat_messages_stream_matches_the_builder() {
        let mut stream = MessagesStream::new("msg-ember-example", "org/checkpoint", 8, 0);
        let mut frames = stream.start();
        frames.extend(stream.delta("Hello"));
        frames.extend(stream.finish("end_turn", None, &messages_usage(8, 1, 0)));
        let expected = include_str!("../../../../../fixtures/api-compat/streams/messages.sse");
        assert_eq!(builder_frames(frames), fixture_frames(expected));
        assert!(!expected.contains("[DONE]"));
    }

    #[test]
    fn api_compat_responses_stream_matches_the_builder() {
        let mut stream = ResponsesStream::new(
            "resp-ember-example",
            1_700_000_000,
            "org/checkpoint",
            json!({}),
            true,
            ResponsesToolChoice::Auto,
        );
        let mut frames = stream.start();
        frames.extend(stream.delta("Hello"));
        stream.set_text("Hello");
        frames.extend(stream.finish(
            ResponsesStatus::Completed,
            Some(&responses_usage(3, 1, 0, 0)),
            None,
        ));
        let expected = include_str!("../../../../../fixtures/api-compat/streams/responses.sse");
        assert_eq!(builder_frames(frames), fixture_frames(expected));
        assert!(!expected.contains("[DONE]"));
    }
