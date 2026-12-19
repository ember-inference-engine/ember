//! One request, several modalities: admission and span accounting.
//!
//! The chat surface carries media in two shapes: images in the request-level
//! `image`/`image_path`/`images` fields or in `image_url`/`image` content parts,
//! and one audio segment in an `input_audio` content part. This module decides
//! which mixtures are admitted *before* any image is decoded or any WAV is
//! parsed, and then derives the rendered prompt's per-modality spans.
//!
//! The contract is deliberately narrow: text, images and one audio segment may
//! share a request. Two audio segments are refused by name (`audio+audio`)
//! because the runtime has one audio span and one mel arena per request, and a
//! content part whose `type` is unknown is refused by name rather than skipped.
//! An image-only or audio-only request is unchanged; only a request that names
//! both modalities takes the mixed path.
//!
//! Span order is a property of the renderer, not a client choice. This module
//! refuses a prompt whose image runs do not precede the audio run, so an
//! unexpected template or a future renderer fails closed instead of feeding the
//! audio scatter rows that belong to an image.

use serde::Serialize;

/// A modality that can appear in one request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Modality {
    Image,
    Audio,
}

impl Modality {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Audio => "audio",
        }
    }
}

/// What the raw request names, counted without reading or decoding an entry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ModalityCounts {
    pub images: usize,
    pub audio: usize,
}

impl ModalityCounts {
    /// The combination name used in a refusal: `image+audio`, `audio+audio`, ...
    #[must_use]
    pub fn combination(&self) -> String {
        match (self.images, self.audio) {
            (0, 0) => "text".to_string(),
            (0, n) if n > 1 => "audio+audio".to_string(),
            (0, _) => "audio".to_string(),
            (1, 1) => "image+audio".to_string(),
            (n, 1) => format!("{n}ximage+audio"),
            (_, 0) => "image".to_string(),
            (n, m) => format!("{n}ximage+{m}xaudio"),
        }
    }
}

/// A typed pre-admission refusal. The HTTP seam maps `status`/`code` into the
/// OpenAI error envelope; the message names the modalities and the reason.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModalityRefusal {
    pub status: u16,
    pub code: &'static str,
    pub message: String,
}

impl ModalityRefusal {
    pub(crate) fn bad(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status: 400,
            code,
            message: message.into(),
        }
    }

    fn unsupported(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status: 422,
            code,
            message: message.into(),
        }
    }
}

impl std::fmt::Display for ModalityRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ModalityRefusal {}

/// One rendered span in the prompt. `start` is inclusive, `end` exclusive.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct MediaSpan {
    pub modality: Modality,
    pub index: usize,
    pub start: usize,
    pub end: usize,
    /// Feature rows this span owns in its modality's arena. Images accumulate
    /// inside the request's vision slot; audio starts at 0 in its own arena.
    pub feature_offset: usize,
    pub tokens: usize,
}

/// The prompt's per-modality accounting, derived after tokenization.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct MediaSpans {
    pub text_tokens: usize,
    pub image_tokens: usize,
    pub audio_tokens: usize,
    pub spans: Vec<MediaSpan>,
}

impl MediaSpans {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }
}

#[inline]
fn map_field<'a>(value: &'a serde_json::Value, key: &str) -> Option<&'a serde_json::Value> {
    value
        .as_object()?
        .iter()
        .find(|(k, _)| k.as_str() == key)
        .map(|(_, v)| v)
}

/// Read the request's content parts, in message then part order.
pub(crate) fn content_parts(req: &serde_json::Value) -> Vec<(usize, usize, &serde_json::Value)> {
    let mut out = Vec::new();
    for (message_index, message) in map_field(req, "messages")
        .and_then(serde_json::Value::as_array)
        .into_iter()
        .flatten()
        .enumerate()
    {
        for (part_index, part) in map_field(message, "content")
            .and_then(serde_json::Value::as_array)
            .into_iter()
            .flatten()
            .enumerate()
        {
            out.push((message_index, part_index, part));
        }
    }
    out
}

/// Count the request's images without reading one, including content-part
/// images. Used by the image bound, so a body cannot hide entries in parts.
#[must_use]
pub fn request_image_count(req: &serde_json::Value) -> usize {
    let Some(obj) = req.as_object() else {
        return 0;
    };
    let mut images = 0usize;
    let mut messages: Option<&[serde_json::Value]> = None;
    for (k, v) in obj {
        match k.as_str() {
            "image" | "image_path" if v.is_string() => images += 1,
            "images" => {
                if let Some(arr) = v.as_array() {
                    images += arr.len();
                }
            }
            "messages" => messages = v.as_array().map(Vec::as_slice),
            _ => {}
        }
    }
    if let Some(messages) = messages {
        for message in messages {
            if let Some(parts) = map_field(message, "content").and_then(serde_json::Value::as_array)
            {
                for part in parts {
                    if matches!(
                        map_field(part, "type").and_then(serde_json::Value::as_str),
                        Some("image_url" | "image")
                    ) {
                        images += 1;
                    }
                }
            }
        }
    }
    images
}

/// Scan the raw request and refuse unsupported combinations before any decode.
///
/// `vision_surface` is not checked here: an image on a text-only package keeps
/// its existing `unsupported_image` / `contract_required` refusal in
/// `request_images`, which runs after this scan. `audio_surface` is checked
/// only on a contract server; a non-contract server keeps its existing
/// `audio input requires --contract serving` refusal.
pub fn admit_request(
    req: &serde_json::Value,
    contract_serving: bool,
    audio_surface: bool,
) -> Result<ModalityCounts, ModalityRefusal> {
    admit_request_with_messages_offset(req, None, 0, contract_serving, audio_surface)
}

/// Variant of [`admit_request`] that inspects only an uncached `messages`
/// suffix starting at `msg_offset` (preserving exact 0-based message indices
/// in refusal messages) when raw-byte prefix caching has already proven the
/// leading `msg_offset` messages carry zero images, zero audio, and no
/// content-part errors.
pub(crate) fn admit_request_with_messages_offset(
    req: &serde_json::Value,
    messages_override: Option<&[serde_json::Value]>,
    msg_offset: usize,
    contract_serving: bool,
    audio_surface: bool,
) -> Result<ModalityCounts, ModalityRefusal> {
    let Some(req_obj) = req.as_object() else {
        return Ok(ModalityCounts::default());
    };
    let mut audio: Option<&serde_json::Value> = None;
    let mut audios: Option<&serde_json::Value> = None;
    let mut input_audio: Option<&serde_json::Value> = None;
    let mut image: Option<&serde_json::Value> = None;
    let mut image_path: Option<&serde_json::Value> = None;
    let mut images: Option<&serde_json::Value> = None;
    let mut messages: Option<&[serde_json::Value]> = messages_override;
    for (k, v) in req_obj {
        match k.as_str() {
            "audio" => audio = Some(v),
            "audios" => audios = Some(v),
            "input_audio" => input_audio = Some(v),
            "image" => image = Some(v),
            "image_path" => image_path = Some(v),
            "images" => images = Some(v),
            "messages" if messages_override.is_none() => {
                messages = v.as_array().map(Vec::as_slice);
            }
            _ => {}
        }
    }
    for (name, value) in [
        ("audio", audio),
        ("audios", audios),
        ("input_audio", input_audio),
    ] {
        if value.is_some_and(|v| !v.is_null()) {
            return Err(ModalityRefusal::bad(
                "unsupported_modality",
                format!("audio must be an input_audio content part, not a top-level {name} field"),
            ));
        }
    }
    // The request-level image carriers are a string and an array. A wrong shape
    // would otherwise be counted as zero and silently ignored by the renderer.
    for (name, value) in [("image", image), ("image_path", image_path)] {
        if value.is_some_and(|v| !v.is_null() && v.as_str().is_none()) {
            return Err(ModalityRefusal::bad(
                "unsupported_content_part",
                format!("{name} must be a string"),
            ));
        }
    }
    if images.is_some_and(|v| !v.is_null() && v.as_array().is_none()) {
        return Err(ModalityRefusal::bad(
            "unsupported_content_part",
            "images must be an array",
        ));
    }
    let mut counts = ModalityCounts {
        images: usize::from(image.and_then(serde_json::Value::as_str).is_some())
            + usize::from(image_path.and_then(serde_json::Value::as_str).is_some())
            + images
                .and_then(serde_json::Value::as_array)
                .map_or(0, Vec::len),
        audio: 0,
    };
    // Single-pass scan over `messages`: check every message's `content` shape
    // and inspect content-part arrays inline without allocating a `Vec`. Any
    // content-part refusal is held until the loop finishes so a later
    // non-string, non-array `content` keeps its original precedence.
    let mut first_part_err: Option<ModalityRefusal> = None;
    if let Some(messages) = messages {
        for (offset, message) in messages.iter().enumerate() {
            let message_index = msg_offset + offset;
            match map_field(message, "content") {
                None | Some(serde_json::Value::Null) | Some(serde_json::Value::String(_)) => {}
                Some(serde_json::Value::Array(parts)) => {
                    if first_part_err.is_none() {
                        for (part_index, part) in parts.iter().enumerate() {
                            let Some(kind) =
                                map_field(part, "type").and_then(serde_json::Value::as_str)
                            else {
                                first_part_err = Some(ModalityRefusal::bad(
                                    "unsupported_content_part",
                                    format!(
                                        "content part {message_index}:{part_index} has no type; \
                                         every part must declare text, image_url, image or \
                                         input_audio"
                                    ),
                                ));
                                break;
                            };
                            match kind {
                                "text" => {}
                                "image_url" | "image" => counts.images += 1,
                                "input_audio" => counts.audio += 1,
                                "audio" => {
                                    first_part_err = Some(ModalityRefusal::bad(
                                        "unsupported_content_part",
                                        format!(
                                            "content part {message_index}:{part_index} names \
                                             unsupported modality \"audio\"; use input_audio"
                                        ),
                                    ));
                                    break;
                                }
                                other => {
                                    first_part_err = Some(ModalityRefusal::bad(
                                        "unsupported_content_part",
                                        format!(
                                            "content part {message_index}:{part_index} names \
                                             unsupported modality {other:?}; this surface admits \
                                             text, image_url, image and input_audio"
                                        ),
                                    ));
                                    break;
                                }
                            }
                        }
                    }
                }
                Some(_) => {
                    return Err(ModalityRefusal::bad(
                        "unsupported_content_part",
                        format!(
                            "message {message_index} has a non-string, non-array content; use \
                             text or a parts array"
                        ),
                    ));
                }
            }
        }
    }
    if let Some(err) = first_part_err {
        return Err(err);
    }
    if counts.audio > 1 {
        return Err(ModalityRefusal::bad(
            "unsupported_modality_combination",
            format!(
                "audio+audio: this request carries {} audio segments; exactly one input_audio \
                 segment is supported per request",
                counts.audio
            ),
        ));
    }
    // One image and one audio segment are admitted: each owns one span and one
    // per-modality feature arena. More than one image with an audio span is
    // refused rather than guessed at: the cold multi-image defect recorded in
    // docs/82 and docs/vision-trigger-fa17c65 shows that per-image ownership
    // can fail after a 512-px first image, and an audio scatter beside several
    // image runs has no measured ownership receipt. Refusing by name is the
    // contract; silently using whichever image's features the scatter finds is
    // not.
    if counts.images > 1 && counts.audio == 1 {
        return Err(ModalityRefusal::bad(
            "unsupported_modality_combination",
            format!(
                "{}ximage+audio: this contract admits at most one image with one audio \
                 segment; multi-image ownership beside an audio span is not proven",
                counts.images
            ),
        ));
    }
    if counts.audio > 0 && contract_serving && !audio_surface {
        return Err(ModalityRefusal::unsupported(
            "unsupported_modality_surface",
            format!(
                "{}: the package declares no audio surface, so this request cannot be staged",
                counts.combination()
            ),
        ));
    }
    Ok(counts)
}

/// The image bytes a content part names, as the value `request_images` already
/// decodes (string, or an object with `image`/`image_path`).
///
/// `image_url` follows the OpenAI shape `{"url": "..."}`; a bare string is also
/// accepted because the reference decoder accepts both spellings. `image` is
/// the runtime's own image part and carries its source directly.
pub fn content_part_image_source(
    part: &serde_json::Value,
) -> Result<&serde_json::Value, ModalityRefusal> {
    match part.get("type").and_then(|v| v.as_str()) {
        Some("image_url") => match part.get("image_url") {
            Some(serde_json::Value::String(_)) => Ok(part.get("image_url").expect("checked")),
            Some(serde_json::Value::Object(object)) => match object.get("url") {
                Some(serde_json::Value::String(_)) => object
                    .get("url")
                    .ok_or_else(|| ModalityRefusal::bad("unsupported_content_part", "missing url")),
                _ => Err(ModalityRefusal::bad(
                    "unsupported_content_part",
                    "an image_url content part's image_url object must carry a url string",
                )),
            },
            _ => Err(ModalityRefusal::bad(
                "unsupported_content_part",
                "an image_url content part must carry an image_url string or object",
            )),
        },
        Some("image") => part.get("image").ok_or_else(|| {
            ModalityRefusal::bad(
                "unsupported_content_part",
                "an image content part must carry an image source",
            )
        }),
        _ => Err(ModalityRefusal::bad(
            "unsupported_content_part",
            "not an image content part",
        )),
    }
}

/// Start/end of every contiguous run of `token`.
fn runs_of(tokens: &[u32], token: u32) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    let mut i = 0;
    while i < tokens.len() {
        if tokens[i] == token {
            let start = i;
            while i < tokens.len() && tokens[i] == token {
                i += 1;
            }
            runs.push((start, i));
        } else {
            i += 1;
        }
    }
    runs
}

/// Derive the rendered prompt's modality spans and prove their ownership.
///
/// The renderer places every image block first (in request order) and the audio
/// block last; this function refuses anything else. It also refuses image runs
/// whose length disagrees with the processor's declared tokens, including the
/// single-image case `validate_image_runs` leaves on its legacy path.
pub fn span_breakdown(
    ids: &[u32],
    images: &[ember_core::VisionInputs],
    audio: Option<&ember_core::audio::AudioInputs>,
    image_token: u32,
    audio_token: u32,
) -> Result<MediaSpans, ModalityRefusal> {
    let image_spans = ember_core::stage::image_spans(ids, images, image_token)
        .map_err(|error| ModalityRefusal::bad("unsupported_span_order", error.to_string()))?;
    for (index, (span, image)) in image_spans.iter().zip(images).enumerate() {
        let declared = image.span_tokens() as usize;
        if span.end - span.start != declared {
            return Err(ModalityRefusal::bad(
                "unsupported_span_order",
                format!(
                    "image {index}'s prompt span is {} token(s), but its layout declares \
                     {declared} ({} feature token(s))",
                    span.end - span.start,
                    image.image_tokens
                ),
            ));
        }
        if image.published_features > image.image_tokens {
            return Err(ModalityRefusal::bad(
                "unsupported_span_order",
                format!(
                    "image {index} publishes {} feature row(s) for a {}-token span",
                    image.published_features, image.image_tokens
                ),
            ));
        }
    }
    let audio_runs = audio
        .map(|a| {
            let runs = runs_of(ids, audio_token);
            let expected = a.num_tokens as usize;
            if runs.len() != 1 || runs[0].1 - runs[0].0 != expected {
                return Err(ModalityRefusal::bad(
                    "unsupported_span_order",
                    format!(
                        "audio span: the rendered prompt has runs {:?}, but the mel produced \
                         {expected} soft token(s)",
                        runs.iter()
                            .map(|(start, end)| end - start)
                            .collect::<Vec<_>>()
                    ),
                ));
            }
            Ok(runs[0])
        })
        .transpose()?;
    if let (Some(span), Some((audio_start, _))) = (image_spans.last(), audio_runs) {
        if span.end > audio_start {
            return Err(ModalityRefusal::bad(
                "unsupported_span_order",
                format!(
                    "image+audio span order: the last image span ends at token {}, \
                     before the audio span starts at token {audio_start}; image spans must \
                     precede the audio span",
                    span.end
                ),
            ));
        }
    }
    let mut spans = Vec::with_capacity(images.len() + usize::from(audio.is_some()));
    let mut feature_offset = 0usize;
    for (index, span) in image_spans.iter().enumerate() {
        let tokens = images[index].image_tokens as usize;
        spans.push(MediaSpan {
            modality: Modality::Image,
            index,
            start: span.start,
            end: span.end,
            feature_offset,
            tokens,
        });
        feature_offset += tokens;
    }

    if let Some((start, end)) = audio_runs {
        spans.push(MediaSpan {
            modality: Modality::Audio,
            index: 0,
            start,
            end,
            feature_offset: 0,
            tokens: end - start,
        });
    }
    let image_tokens: usize = images.iter().map(|i| i.image_tokens as usize).sum();
    let audio_tokens = audio.map_or(0, |a| a.num_tokens as usize);
    let span_tokens: usize = image_spans.iter().map(|span| span.end - span.start).sum();
    let text_tokens = ids
        .len()
        .checked_sub(span_tokens + audio_tokens)
        .ok_or_else(|| {
            ModalityRefusal::bad(
                "unsupported_span_order",
                format!(
                    "modality spans claim {span_tokens} image-span + {audio_tokens} audio \
                     token(s), more than the {} prompt token(s)",
                    ids.len()
                ),
            )
        })?;
    Ok(MediaSpans {
        text_tokens,
        image_tokens,
        audio_tokens,
        spans,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn audio(num_tokens: u32) -> ember_core::audio::AudioInputs {
        ember_core::audio::AudioInputs {
            features: Vec::new(),
            feature_mask: Vec::new(),
            num_frames: 0,
            num_tokens,
        }
    }

    fn image(tokens: u32) -> ember_core::VisionInputs {
        ember_core::VisionInputs {
            width: 0,
            height: 0,
            num_patches: tokens * 9,
            positions: ember_core::ImagePositions::default(),
            image_tokens: tokens,
            published_features: tokens,
            cu_seqlens: [0, 0],
            pixel_values: Vec::new(),
            position_ids: Vec::new(),
            interpolation_indices: Vec::new(),
            interpolation_weights: Vec::new(),
            merge_indices: Vec::new(),
        }
    }

    fn request(parts: serde_json::Value) -> serde_json::Value {
        serde_json::json!({"messages": [{"role": "user", "content": parts}]})
    }

    #[test]
    fn counts_top_level_images_and_both_content_part_spellings() {
        let req = serde_json::json!({
            "image": "a.png",
            "images": ["b.png", "c.png"],
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "d.png"}},
                {"type": "image", "image": "e.png"},
                {"type": "input_audio", "input_audio": {"data": "x", "format": "wav"}}
            ]}]
        });
        assert_eq!(request_image_count(&req), 5);
        let refusal =
            admit_request(&req, true, true).expect_err("five images beside audio is refused");
        assert_eq!(refusal.code, "unsupported_modality_combination");
        assert!(refusal.message.starts_with("5ximage+audio:"), "{refusal}");
        assert_eq!(
            ModalityCounts {
                images: 5,
                audio: 1
            }
            .combination(),
            "5ximage+audio"
        );

        let one = serde_json::json!({
            "images": ["a.png"],
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "d.png"}},
                {"type": "text", "text": "and"},
                {"type": "input_audio", "input_audio": {"data": "x", "format": "wav"}}
            ]}]
        });
        assert_eq!(request_image_count(&one), 2);
        let refusal = admit_request(&one, true, true).expect_err("two images + audio is refused");
        assert!(refusal.message.starts_with("2ximage+audio:"), "{refusal}");
    }

    #[test]
    fn an_unknown_content_part_is_refused_by_name_not_skipped() {
        let req = request(serde_json::json!([
            {"type": "text", "text": "hello"},
            {"type": "video", "video": {"url": "x"}}
        ]));
        let refusal = admit_request(&req, true, true).expect_err("video is not admitted");
        assert_eq!(refusal.code, "unsupported_content_part");
        assert_eq!(refusal.status, 400);
        assert!(
            refusal.message.contains("\"video\""),
            "the tag is named: {}",
            refusal.message
        );

        let missing = request(serde_json::json!([{"text": "hello"}]));
        let refusal = admit_request(&missing, true, true).expect_err("a part needs a type");
        assert_eq!(refusal.code, "unsupported_content_part");
        assert!(refusal.message.contains("has no type"), "{refusal}");
    }

    #[test]
    fn a_malformed_image_carrier_is_refused() {
        for (body, needle) in [
            (
                serde_json::json!({"image": {"url": "x"}}),
                "image must be a string",
            ),
            (
                serde_json::json!({"images": "x.png"}),
                "images must be an array",
            ),
        ] {
            let refusal = admit_request(&body, true, true).expect_err("wrong carrier shape");
            assert_eq!(refusal.code, "unsupported_content_part");
            assert!(refusal.message.contains(needle), "{refusal}");
        }
    }

    #[test]
    fn a_content_object_is_refused_instead_of_dropped() {
        let req = serde_json::json!({
            "messages": [{"role": "user", "content": {"text": "hello"}}]
        });
        let refusal = admit_request(&req, true, true).expect_err("content must be text or parts");
        assert_eq!(refusal.code, "unsupported_content_part");
        assert!(refusal.message.contains("message 0"), "{refusal}");
    }

    #[test]
    fn two_audio_segments_are_refused_as_audio_plus_audio() {
        let req = request(serde_json::json!([
            {"type": "input_audio", "input_audio": {"data": "a", "format": "wav"}},
            {"type": "input_audio", "input_audio": {"data": "b", "format": "wav"}}
        ]));
        let refusal = admit_request(&req, true, true).expect_err("two segments are refused");
        assert_eq!(refusal.code, "unsupported_modality_combination");
        assert_eq!(refusal.status, 400);
        assert!(refusal.message.starts_with("audio+audio:"), "{refusal}");
        assert!(refusal.message.contains("2 audio segments"), "{refusal}");
    }

    #[test]
    fn an_audio_request_on_a_package_without_the_surface_is_typed() {
        let req = request(serde_json::json!([
            {"type": "input_audio", "input_audio": {"data": "a", "format": "wav"}}
        ]));
        let refusal = admit_request(&req, true, false).expect_err("no audio surface");
        assert_eq!(refusal.code, "unsupported_modality_surface");
        assert_eq!(refusal.status, 422);
        assert!(refusal.message.starts_with("audio:"), "{refusal}");

        // A non-contract server keeps its existing 400 refusal path.
        assert!(admit_request(&req, false, false).is_ok());
    }

    #[test]
    fn image_and_audio_are_admitted_when_both_surfaces_exist() {
        let req = request(serde_json::json!([
            {"type": "text", "text": "what is shown and said?"},
            {"type": "image_url", "image_url": {"url": "image.png"}},
            {"type": "input_audio", "input_audio": {"data": "a", "format": "wav"}}
        ]));
        assert_eq!(
            admit_request(&req, true, true).expect("both surfaces"),
            ModalityCounts {
                images: 1,
                audio: 1
            }
        );
    }

    #[test]
    fn spans_are_image_first_then_audio_with_own_offsets() {
        // 3 text tokens, image run 5..9 (4 tokens), text 9..11, audio 11..14.
        let ids = [1, 2, 3, 7, 7, 7, 7, 4, 5, 8, 8, 8];
        let media =
            span_breakdown(&ids, &[image(4)], Some(&audio(3)), 7, 8).expect("the documented order");
        assert_eq!(media.text_tokens, 5);
        assert_eq!(media.image_tokens, 4);
        assert_eq!(media.audio_tokens, 3);
        assert_eq!(media.spans.len(), 2);
        assert_eq!(
            media.spans[0],
            MediaSpan {
                modality: Modality::Image,
                index: 0,
                start: 3,
                end: 7,
                feature_offset: 0,
                tokens: 4,
            }
        );
        assert_eq!(
            media.spans[1],
            MediaSpan {
                modality: Modality::Audio,
                index: 0,
                start: 9,
                end: 12,
                feature_offset: 0,
                tokens: 3,
            }
        );
    }

    #[test]
    fn audio_before_image_is_refused_as_span_order() {
        // Audio run 0..3, then the image run 5..9.
        let ids = [8, 8, 8, 1, 2, 7, 7, 7, 7];
        let refusal = span_breakdown(&ids, &[image(4)], Some(&audio(3)), 7, 8)
            .expect_err("audio cannot precede an image span");
        assert_eq!(refusal.code, "unsupported_span_order");
        assert!(refusal.message.contains("must precede"), "{refusal}");
    }

    #[test]
    fn a_single_image_run_length_is_validated() {
        let ids = [1, 7, 7, 7, 2];
        let refusal =
            span_breakdown(&ids, &[image(4)], None, 7, 8).expect_err("the image run is short");
        assert_eq!(refusal.code, "unsupported_span_order");
        assert!(refusal.message.contains("token counts [4]"), "{refusal}");
    }

    #[test]
    fn a_row_major_span_counts_features_for_usage_and_tokens_for_text() {
        let img = ember_core::preprocess_row_major(
            &vec![90u8; 64 * 64 * 3],
            64,
            64,
            &ember_core::contract::DeepseekRowMajorImage {
                min_pixels: 3_136,
                max_tokens: 1024,
                max_width_height_ratio: None,
            },
            ember_core::RowMajorTokens {
                start_token: 129_280,
                end_token: 129_283,
                interior_token: 129_282,
            },
        )
        .expect("row-major image");
        let mut ids = vec![1, 2];
        ids.extend([
            129_280, 129_281, 129_281, 129_282, 129_281, 129_281, 129_282, 129_283,
        ]);
        ids.push(3);
        let media = span_breakdown(&ids, &[img], None, 129_281, 0).expect("the row-major span");
        assert_eq!(media.image_tokens, 4);
        assert_eq!(media.text_tokens, 3);
        assert_eq!(media.spans[0].start, 2);
        assert_eq!(media.spans[0].end, 10);
        assert_eq!(media.spans[0].tokens, 4, "fields are the feature rows");
        assert_eq!(media.spans[0].feature_offset, 0);
    }

    #[test]
    fn several_images_accumulate_feature_rows_in_request_order() {
        let ids = [1, 7, 7, 2, 7, 7, 7, 3];
        let media = span_breakdown(&ids, &[image(2), image(3)], None, 7, 8).expect("two runs");
        assert_eq!(media.spans[0].feature_offset, 0);
        assert_eq!(media.spans[1].feature_offset, 2);
        assert_eq!(media.text_tokens, 3);
    }

    #[test]
    fn admit_request_preserves_content_shape_and_top_level_error_precedence() {
        // Dual-malformed: message 0 has an unknown content part, message 1 has
        // non-string, non-array content. Content-shape refusal retains priority
        // over part inspection (matching the original two-pass contract).
        let dual_unknown = serde_json::json!({
            "messages": [
                {"role": "user", "content": [{"type": "video", "url": "x"}]},
                {"role": "user", "content": 42}
            ]
        });
        let refusal = admit_request(&dual_unknown, true, true).unwrap_err();
        assert_eq!(refusal.code, "unsupported_content_part");
        assert!(
            refusal
                .message
                .contains("message 1 has a non-string, non-array content"),
            "unexpected refusal: {refusal}"
        );

        let dual_missing_type = serde_json::json!({
            "messages": [
                {"role": "user", "content": [{"text": "missing type"}]},
                {"role": "assistant", "content": {"nested": true}}
            ]
        });
        let refusal = admit_request(&dual_missing_type, true, true).unwrap_err();
        assert!(
            refusal
                .message
                .contains("message 1 has a non-string, non-array content"),
            "unexpected refusal: {refusal}"
        );

        // Reverse key order on top-level audio carriers keeps `audio` > `audios` > `input_audio`.
        let rev_audio = serde_json::json!({
            "input_audio": "c",
            "audios": ["b"],
            "audio": "a"
        });
        let refusal = admit_request(&rev_audio, true, true).unwrap_err();
        assert_eq!(refusal.code, "unsupported_modality");
        assert!(
            refusal.message.contains("top-level audio field"),
            "unexpected refusal: {refusal}"
        );

        // Reverse key order on top-level image carriers keeps `image` > `image_path` > `images`.
        let rev_image = serde_json::json!({
            "images": "bad",
            "image_path": 2,
            "image": 1
        });
        let refusal = admit_request(&rev_image, true, true).unwrap_err();
        assert_eq!(refusal.message, "image must be a string");

        // Multi-turn image count with reordered keys matches `content_parts`.
        let req = serde_json::json!({
            "messages": [
                {"content": "plain", "role": "user"},
                {"content": [{"text": "hi", "type": "text"}, {"image_url": "a", "type": "image_url"}], "role": "user"},
                {"content": [{"image": "b", "type": "image"}], "role": "user"}
            ],
            "images": ["c", "d"],
            "image_path": "e",
            "image": "f"
        });
        assert_eq!(request_image_count(&req), 6);
        let counts = admit_request(&req, true, false).unwrap();
        assert_eq!(counts.images, 6);
        assert_eq!(counts.audio, 0);
    }
}
