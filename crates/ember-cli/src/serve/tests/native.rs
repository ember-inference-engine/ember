//! The `native` serve tests; moved out of `serve.rs` unchanged (wave 3).
use super::protocol::status_line;
use super::*;
mod accounting;
mod eos;
mod lane_parity;
mod media;
mod metrics;
mod prefill;
mod real_reply_cost;
mod stream;
mod vision;
/// The recorded reference stream for a thinking turn that calls a tool:
/// `fixtures/deepseek-recipe/streams.json`'s `reasoning_then_tool_call`,
/// the pinned external encoder's own segment list (plain/added provenance).
pub(crate) fn recorded_native_turn() -> serde_json::Value {
    let streams: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../fixtures/deepseek-recipe/streams.json"
    ))
    .expect("recipe stream fixtures");
    streams
        .as_array()
        .expect("stream list")
        .iter()
        .find(|stream| stream["id"] == "reasoning_then_tool_call")
        .cloned()
        .expect("the recorded reasoning turn")
}

/// The recorded turn's visible text: every segment's bytes in order, which
/// is what the decoder publishes for the stream.
pub(crate) fn recorded_native_text(stream: &serde_json::Value) -> String {
    stream["segments"]
        .as_array()
        .expect("segments")
        .iter()
        .map(|segment| segment["text"].as_str().expect("segment text"))
        .collect()
}

/// The DSML lane one recorded request would serve: its parser config from
/// the request's tool plan, exactly as `chat_input` builds it.
pub(crate) fn recorded_native_stream(request: &serde_json::Value) -> NativeStream {
    let plan = crate::grammar_serve::tool_plan(request)
        .expect("tool plan")
        .expect("constraining plan");
    NativeStream::new(
        native_parser_config(
            &plan,
            ember_core::tool_parser::NativeToolFormat::Dsml {
                tag_separator: " ".to_owned(),
            },
            ChoiceFrame::Open,
        ),
        "resp",
    )
}

/// Every channel a native SSE reply published, concatenated in frame order:
/// reasoning, content, and each call's argument fragments by index.
pub(crate) fn native_sse_channels(reply: &str) -> (String, Vec<String>, String) {
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut calls: Vec<String> = Vec::new();
    for frame in data_frames(reply) {
        let delta = &frame["choices"][0]["delta"];
        if let Some(piece) = delta["reasoning_content"].as_str() {
            reasoning.push_str(piece);
        }
        if let Some(piece) = delta["content"].as_str() {
            content.push_str(piece);
        }
        for call in delta["tool_calls"].as_array().into_iter().flatten() {
            let index = call["index"].as_u64().unwrap_or(0) as usize;
            while calls.len() <= index {
                calls.push(String::new());
            }
            if let Some(piece) = call["function"]["arguments"].as_str() {
                calls[index].push_str(piece);
            }
        }
    }
    (reasoning, calls, content)
}

/// Publish a whole Qwen `<tool_call>` answer through the batch native lane as
/// one final publication, and return the raw SSE reply.
fn publish_qwen_native_stream(fixture: &str, reasoning_expected: bool) -> String {
    let (tokenizer, char_ids) = char_tokenizer(fixture);
    let ids: Vec<u32> = fixture.chars().map(|ch| char_ids[&ch]).collect();
    let (conn, client) = pair();
    let mut live = test_live(conn);
    live.req = native_tool_request(true, "auto").into();
    live.reasoning_expected = reasoning_expected;
    live.out = ids;
    live.native = Some(NativeStream::new(
        ember_core::tool_parser::ParserConfig::new(
            ember_core::tool_parser::NativeToolFormat::QwenCoder {
                wrapping_newlines: true,
                terminal_markers: vec!["<tool_call>".into()],
            },
        ),
        "resp",
    ));
    stream_native_delta(&mut live, &tokenizer, true).expect("native stream");
    drop(live);
    read_reply(client)
}

/// One deterministic chunking of `ids`: the LCG picks runs of 1..=5 tokens,
/// the same shape `recipe_conformance` uses for its split property.
pub(crate) fn native_chunks(ids: &[u32], seed: u64) -> Vec<usize> {
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    let mut chunks = Vec::new();
    let mut at = 0usize;
    while at < ids.len() {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let count = ((state >> 33) as usize % 5) + 1;
        let end = (at + count).min(ids.len());
        chunks.push(end - at);
        at = end;
    }
    chunks
}

/// Publish one chunking through the batch native lane and return what
/// reached the client.
pub(crate) fn publish_native_batch(
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    request: &serde_json::Value,
    chunks: &[usize],
) -> (String, Vec<String>, String) {
    let (conn, client) = pair();
    let mut live = test_live(conn);
    live.req = request.clone().into();
    live.reasoning_expected = true;
    live.native = Some(recorded_native_stream(request));
    let mut at = 0usize;
    for &count in chunks {
        live.out.extend_from_slice(&ids[at..at + count]);
        at += count;
        stream_native_delta(&mut live, tokenizer, false).expect("native publication");
    }
    stream_native_delta(&mut live, tokenizer, true).expect("native finalization");
    drop(live);
    native_sse_channels(&read_reply(client))
}

/// Publish one chunking through the single-request `handle()` sink.
pub(crate) fn publish_native_single(
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    request: &serde_json::Value,
    chunks: &[usize],
) -> (String, Vec<String>, String) {
    let (conn, client) = pair();
    let mut conn = conn;
    conn.begin_sse().expect("SSE headers");
    let chunk = ChunkMeta {
        id: "resp".into(),
        model: "test-model".into(),
        created: 0,
    };
    let mut native = Some(recorded_native_stream(request));
    let mut role_sent = false;
    let mut saw_tool = false;
    let mut out = Vec::new();
    let mut at = 0usize;
    for &count in chunks {
        out.extend_from_slice(&ids[at..at + count]);
        at += count;
        assert!(
            stream_single_request_native(
                &mut conn.stream,
                request,
                &out,
                false,
                &mut native,
                true,
                &mut role_sent,
                &chunk,
                tokenizer,
                false,
                false,
                &mut saw_tool,
                None,
            )
            .expect("single-request native publication"),
            "the native sink owns every publication"
        );
    }
    assert!(
        stream_single_request_native(
            &mut conn.stream,
            request,
            &out,
            false,
            &mut native,
            true,
            &mut role_sent,
            &chunk,
            tokenizer,
            true,
            false,
            &mut saw_tool,
            None,
        )
        .expect("single-request native finalization"),
        "the native sink owns the final publication"
    );
    drop(conn);
    native_sse_channels(&read_reply(client))
}

/// The native DSML frontend the buffered body renders with, built from the
/// package's own encoder asset.
pub(crate) fn recorded_native_frontend() -> crate::chat_frontend::ChatFrontend {
    crate::chat_frontend::ChatFrontend::select(
        None,
        "<｜Assistant｜>",
        Some(ember_core::dsml::BUILTIN_ENCODER_ASSET),
    )
}

/// A live lane with a real object grammar, for the batched prefill seam.
pub(crate) fn grammar_prefill_lane() -> Live {
    const TOKENIZER: &str = r#"{
            "decoder": {"type": "ByteLevel"},
            "model": {"vocab": {"{": 0, "}": 1}},
            "added_tokens": [{"id": 2, "content": "<|end|>", "special": true}]
        }"#;
    let engine =
        ember_core::grammar::GrammarEngine::from_tokenizer_json(TOKENIZER.as_bytes(), 2, 1)
            .expect("fixture tokenizer");
    let mut live = test_live(pair().0);
    live.grammar = Some(
        crate::grammar_serve::GrammarLane::new(&engine, serde_json::json!({"type": "object"}))
            .expect("an object grammar admits its first token"),
    );
    live
}

/// A 68-byte PNG whose IHDR declares 1x100,000,000 pixels. The old path
/// allocated `output_buffer_size()` (400 MB) before reading the first row;
/// the decoded-buffer budget must refuse it from the header alone.
pub(crate) const PIXEL_BOMB_PNG: &str =
    "iVBORw0KGgoAAAANSUhEUgAAAAEF9eEACAYAAACMguXuAAAAC0lEQVR42mNgAAIAAAUAAen63NgAAAAASUVORK5CYII=";

/// A 65-byte PNG whose IHDR declares 1x33,554,433 RGBA pixels: 134,217,732
/// decoded bytes, inside the per-image 256 MiB budget. Two of them exceed
/// the per-request budget, which must refuse them from the headers alone.
pub(crate) const HALF_BUDGET_PNG: &str =
    "iVBORw0KGgoAAAANSUhEUgAAAAECAAABCAYAAAAx4+wPAAAACElEQVR4nAMAAAAAAUgGidIAAAAASUVORK5CYII=";

/// Admission dimensions for a package that can stage images. `max_images`
/// zero is the package's "undeclared", not one image.
pub(crate) fn image_limits(max_images: u64) -> VisionLimits {
    VisionLimits {
        max_images,
        features_per_request: 4096,
        feature_slots: 1,
    }
}

/// One already-read row as `handle_batch` hands it to the wave helpers.
pub(crate) fn wave_row(method: &str, path: &str) -> WaveRow {
    (
        pair().0.stream,
        method.to_string(),
        path.to_string(),
        Vec::new(),
        String::new(),
    )
}

pub(crate) fn audio_capacity(samples: u64) -> ember_core::AudioCapacity {
    let padded = samples.div_ceil(128) * 128;
    let frames = (padded + 160 - 321) / 160 + 1;
    ember_core::AudioCapacity {
        version: 1,
        feature_slots: 1,
        soft_tokens_per_request: 750,
        mel_frames_per_request: frames,
        mel_bins: 128,
        samples_per_request: samples,
        sample_rate: 16_000,
        soft_token_buckets: vec![64, 128, 256, 512, 750],
        audio_token: 258_881,
        boa_token: 256_000,
        eoa_token: 258_883,
    }
}

pub(crate) fn audio_wav(samples: usize, rate: u32, channels: u16) -> Vec<u8> {
    audio_wav_pcm(&vec![0i16; samples], rate, channels)
}

pub(crate) fn audio_wav_pcm(pcm: &[i16], rate: u32, channels: u16) -> Vec<u8> {
    let data_len = (pcm.len() * 2) as u32;
    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * u32::from(channels) * 2).to_le_bytes());
    out.extend_from_slice(&(channels * 2).to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for sample in pcm {
        out.extend_from_slice(&sample.to_le_bytes());
    }
    out
}

/// A voiced 220 Hz tone under a syllable envelope: sustained AC energy,
/// the property the no-speech gate must not mistake for silence.
pub(crate) fn audible_pcm(samples: usize) -> Vec<i16> {
    (0..samples)
        .map(|i| {
            let t = i as f32 / 16_000.0;
            let envelope = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * 3.0 * t).cos();
            (8_000.0 * envelope * (2.0 * std::f32::consts::PI * 220.0 * t).sin()) as i16
        })
        .collect()
}

pub(crate) fn audio_part(wav: &[u8], format: &str) -> serde_json::Value {
    use base64::Engine as _;
    serde_json::json!({
        "type": "input_audio",
        "input_audio": {
            "data": base64::engine::general_purpose::STANDARD.encode(wav),
            "format": format
        }
    })
}

pub(crate) fn audio_request(parts: Vec<serde_json::Value>) -> serde_json::Value {
    serde_json::json!({
        "messages": [{"role": "user", "content": parts}]
    })
}
