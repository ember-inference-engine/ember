//! The request front end: media normalisation, message lowering and the
//! request-side validation helpers.
//!
//! Everything here turns a client JSON body into the values the serving loop
//! consumes: the chat message array (legacy and the official DSV-4.1
//! lowering), image decoding and its count/byte bounds, audio uploads, prompt
//! vocabulary, and the refusals that belong to request validation rather than
//! routing. The functions are pure over `serde_json`, the package contract and
//! the request's declared limits; no function here launches a graph, writes a
//! reply or touches the device. Moved out of `serve.rs` unchanged (SPLIT3,
//! move 1, F1).

use super::*;

/// A stream write that makes no progress for this long is a client that is not
/// reading. The write timeout bounds the dispatch thread's stall and turns the
/// stalled stream into a normal client-gone cancellation (`docs/94`). The
/// kernel send buffer remains the only user-space-free queue, so memory stays
/// bounded by the socket, not by the answer length.
pub(crate) const STREAM_WRITE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

/// Largest decoded PNG buffer this surface allocates for one image.
///
/// This is a serving memory bound, not the package's `max_pixels`. `max_pixels`
/// is a *resize* bound (`smart_resize` shrinks a larger image into range), so
/// using it as an input refusal silently dropped photos that used to work. The
/// untrusted value is `png::Reader::output_buffer_size()`: a 68-byte header can
/// name 100,000,000 pixels and reserve 400 MB. 256 MiB admits a 20-megapixel
/// RGBA photo (80,000,000 B) and refuses the bomb before it allocates.
pub(crate) const MAX_DECODED_IMAGE_BYTES: u64 = 256 << 20;

/// The most image entries one request may read and decode, whatever the package
/// declares.
///
/// `vision.max_images` is the package's own count and stays the admission
/// dimension; this is the seam's rail, so a package that omits the field (zero
/// means "undeclared") cannot make the seam read an unbounded list before
/// admission refuses it, and a package that declares a wider count cannot make
/// it read one either. It is a policy bound, not a measured package limit: 16 is
/// far above the image counts measured here (`docs/28` measured two, this PR's
/// tests three) and far below what a 32 MiB body can carry.
pub(crate) const MAX_REQUEST_IMAGES: usize = 16;

/// The most decoded pixel bytes one request may hold across all of its images.
///
/// The per-image bound alone would be enough if a request could carry one image.
/// A multi-image request accumulates one RGB8 buffer per entry in the seam
/// before preprocessing, so N entries could reserve N * 256 MiB. Pairing the two
/// keeps a multi-image request inside one image's decoded budget.
pub(crate) const MAX_DECODED_REQUEST_BYTES: u64 = MAX_DECODED_IMAGE_BYTES;

/// The conversation from the request, in the order given. A `messages` entry's
/// content may be a string or an array of parts (text and image parts alike are
/// read for their text here; an image travels in its own field).
/// The conversation in request order, appending the internal audio placeholder
/// to the exact message that carried `input_audio`. An audio-only message is
/// retained; without the index the span would land in the first user turn.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum MessagePartLayout {
    /// The pre-existing flattening: text parts concatenated without a
    /// separator; image parts travel through their own request field.
    Legacy,
    /// The official DeepSeek V4.1 lowering (`helios/src/frontend/deepseek.rs:29-79`):
    /// a content array's parts are joined with `\n\n`, and an image part is an
    /// image placeholder at its own position.
    OfficialDsv41,
}

/// The top-level image carriers `request_images` reads before it walks the
/// content parts. Their count is the placeholder index offset.
pub(crate) fn request_level_image_count(req: &serde_json::Value) -> usize {
    usize::from(req.get("image").and_then(|v| v.as_str()).is_some())
        + usize::from(req.get("image_path").and_then(|v| v.as_str()).is_some())
        + req
            .get("images")
            .and_then(|v| v.as_array())
            .map_or(0, Vec::len)
}

fn merge_official_instruction_turn(
    messages: &[serde_json::Value],
) -> Result<Option<serde_json::Value>> {
    if !messages
        .iter()
        .any(|message| message.get("role").and_then(|v| v.as_str()) == Some("developer"))
    {
        return Ok(None);
    }
    let instructions: Vec<&serde_json::Value> = messages
        .iter()
        .filter(|message| {
            matches!(
                message.get("role").and_then(|v| v.as_str()),
                Some("system" | "developer")
            )
        })
        .collect();
    let labeled = instructions.len() > 1
        || instructions.first().is_some_and(|message| {
            message.get("role").and_then(|v| v.as_str()) == Some("developer")
        });
    let mut sections = Vec::with_capacity(instructions.len());
    for instruction in &instructions {
        let text = match instruction
            .get("content")
            .unwrap_or(&serde_json::Value::Null)
        {
            serde_json::Value::String(text) => text.clone(),
            serde_json::Value::Array(parts) => {
                let mut text = String::new();
                for part in parts {
                    let Some(value) = part.get("text").and_then(|v| v.as_str()) else {
                        anyhow::bail!("system and developer instructions require text");
                    };
                    text.push_str(value);
                }
                text
            }
            _ => anyhow::bail!("system and developer instructions require text"),
        };
        if labeled {
            let role = if instruction.get("role").and_then(|v| v.as_str()) == Some("system") {
                "System"
            } else {
                "Developer"
            };
            sections.push(format!("{role} instructions:\n{text}"));
        } else {
            sections.push(text);
        }
    }
    Ok(Some(serde_json::json!({
        "role": "system",
        "content": sections.join("\n\n"),
    })))
}

/// The official `template_messages` instruction merge
/// (`helios/src/server/inference.rs:225-260`): when any message has role
/// `developer`, every `system` and `developer` message is hoisted into one
/// leading system turn and the rest keep their order. With more than one
/// instruction, or a developer turn, each section is labelled with its role.
#[allow(dead_code)]
pub(crate) fn normalize_official_instruction_turns(
    req: &serde_json::Value,
) -> Result<std::borrow::Cow<'_, serde_json::Value>> {
    let Some(obj) = req.as_object() else {
        return Ok(std::borrow::Cow::Borrowed(req));
    };
    let Some(messages) = obj.get("messages").and_then(|v| v.as_array()) else {
        return Ok(std::borrow::Cow::Borrowed(req));
    };
    let Some(merged_system) = merge_official_instruction_turn(messages)? else {
        return Ok(std::borrow::Cow::Borrowed(req));
    };
    let mut normalized = Vec::with_capacity(messages.len());
    normalized.push(merged_system);
    normalized.extend(
        messages
            .iter()
            .filter(|message| {
                !matches!(
                    message.get("role").and_then(|v| v.as_str()),
                    Some("system" | "developer")
                )
            })
            .cloned(),
    );
    let mut normalized = Some(serde_json::Value::Array(normalized));
    let mut out = serde_json::Map::with_capacity(obj.len());
    for (k, v) in obj {
        if k == "messages" {
            if let Some(array) = normalized.take() {
                out.insert(k.clone(), array);
            }
        } else {
            out.insert(k.clone(), v.clone());
        }
    }
    Ok(std::borrow::Cow::Owned(serde_json::Value::Object(out)))
}

/// The conversation from the request, in the order given, through the official
/// DeepSeek V4.1 lowering. This is `chat_input`'s DSML message path: the same
/// instruction merge, multi-part join and image-placeholder position the
/// official runtime uses before its encoder.
pub(crate) fn request_messages_for_dsml(
    req: &serde_json::Value,
    fallback: &str,
    audio_message: Option<usize>,
    keep_empty_assistant: bool,
) -> Result<Vec<ember_core::Message>> {
    let (messages, _) =
        request_messages_for_dsml_inner(req, fallback, audio_message, keep_empty_assistant, false)?;
    Ok(messages)
}

/// Same as [`request_messages_for_dsml`], also recording the exact raw JSON
/// strings of string-encoded `tool_calls[].function.arguments` for each kept
/// message so subsequent turns can match the render cache without re-parsing
/// historical tool call arguments.
pub(crate) fn request_messages_for_dsml_with_raw(
    req: &serde_json::Value,
    fallback: &str,
    audio_message: Option<usize>,
    keep_empty_assistant: bool,
) -> Result<(Vec<ember_core::Message>, Vec<Vec<Option<Box<str>>>>)> {
    request_messages_for_dsml_inner(req, fallback, audio_message, keep_empty_assistant, true)
}

fn request_messages_for_dsml_inner(
    req: &serde_json::Value,
    fallback: &str,
    audio_message: Option<usize>,
    keep_empty_assistant: bool,
    capture_raw: bool,
) -> Result<(Vec<ember_core::Message>, Vec<Vec<Option<Box<str>>>>)> {
    let image_offset = request_level_image_count(req);
    let mut raw_args = Vec::new();
    let mut messages = if let Some(list) = req.get("messages").and_then(|v| v.as_array()) {
        if let Some(merged_system) = merge_official_instruction_turn(list)? {
            let mut refs: Vec<&serde_json::Value> = Vec::with_capacity(list.len());
            refs.push(&merged_system);
            refs.extend(list.iter().filter(|message| {
                !matches!(
                    message.get("role").and_then(|v| v.as_str()),
                    Some("system" | "developer")
                )
            }));
            parse_request_messages_core(
                refs,
                0,
                image_offset,
                fallback,
                audio_message,
                keep_empty_assistant,
                MessagePartLayout::OfficialDsv41,
                true,
                capture_raw.then_some(&mut raw_args),
            )?
        } else {
            parse_request_messages_core(
                list.iter(),
                0,
                image_offset,
                fallback,
                audio_message,
                keep_empty_assistant,
                MessagePartLayout::OfficialDsv41,
                true,
                capture_raw.then_some(&mut raw_args),
            )?
        }
    } else {
        parse_request_messages_core(
            std::iter::empty(),
            0,
            image_offset,
            fallback,
            audio_message,
            keep_empty_assistant,
            MessagePartLayout::OfficialDsv41,
            true,
            capture_raw.then_some(&mut raw_args),
        )?
    };
    let before = messages.len();
    append_official_response_instruction(&mut messages, req)?;
    if capture_raw && messages.len() > before {
        raw_args.insert(0, Vec::new());
    }
    Ok((messages, raw_args))
}

/// Convert only the uncached suffix of a raw DSML `messages` array starting at
/// `index_offset` (preserving exact 0-based message indices in validation
/// errors). Returns `Ok(None)` if any suffix message was dropped as empty so
/// callers fail closed to full conversion.
pub(crate) fn parse_dsml_raw_suffix(
    suffix: &[serde_json::Value],
    index_offset: usize,
) -> Result<Option<(Vec<ember_core::Message>, Vec<Vec<Option<Box<str>>>>)>> {
    let mut raw_args = Vec::with_capacity(suffix.len());
    let messages = parse_request_messages_core(
        suffix.iter(),
        index_offset,
        0,
        "",
        None,
        true,
        MessagePartLayout::OfficialDsv41,
        false,
        Some(&mut raw_args),
    )?;
    if messages.len() != suffix.len() {
        return Ok(None);
    }
    Ok(Some((messages, raw_args)))
}

/// Whether [`append_official_response_instruction`] would mutate `messages`.
pub(crate) fn has_official_response_instruction(req: &serde_json::Value) -> bool {
    let Some(format) = req.get("response_format") else {
        return false;
    };
    format.get("type").and_then(|value| value.as_str()) == Some("json_schema")
        && format
            .get("json_schema")
            .and_then(|value| value.get("schema"))
            .is_some()
}

/// The official JSON-schema lowering: a `json_schema` response format is an
/// instruction on the leading system turn (or a new leading system turn),
/// never a frontend option
/// (`helios/src/server/request.rs:155-176`,
/// `server/inference.rs:416-433`). `json_object` stays an option.
pub(crate) fn append_official_response_instruction(
    messages: &mut Vec<ember_core::Message>,
    req: &serde_json::Value,
) -> Result<()> {
    let format = req.get("response_format");
    if format
        .and_then(|value| value.get("type"))
        .and_then(|value| value.as_str())
        != Some("json_schema")
    {
        return Ok(());
    }
    let Some(schema) = format
        .and_then(|value| value.get("json_schema"))
        .and_then(|value| value.get("schema"))
    else {
        return Ok(());
    };
    let instruction = format!(
        "Return the final answer as a JSON value matching this schema. Do not wrap it in \
         Markdown fences or add text outside the JSON value. Tool calls may precede the final \
         answer.\nJSON schema:\n{}",
        serde_json::to_string(schema)?
    );
    match messages
        .first_mut()
        .filter(|message| message.role == "system")
    {
        Some(system) => {
            system.content.push_str("\n\n");
            system.content.push_str(&instruction);
        }
        None => messages.insert(0, ember_core::Message::system(instruction)),
    }
    Ok(())
}

/// The conversation from the request, in the order given. A `messages` entry's
/// content may be a string or an array of parts. The legacy layout reads only
/// their text (an image travels in its own field); the official DSV41 layout
/// keeps part positions, separators and image placeholders.
/// The conversation in request order, appending the internal audio placeholder
/// to the exact message that carried `input_audio`. An audio-only message is
/// retained; without the index the span would land in the first user turn.
pub(crate) fn request_messages_with_audio(
    req: &serde_json::Value,
    fallback: &str,
    audio_message: Option<usize>,
    keep_empty_assistant: bool,
) -> Result<Vec<ember_core::Message>> {
    request_messages_with_layout(
        req,
        fallback,
        audio_message,
        keep_empty_assistant,
        MessagePartLayout::Legacy,
    )
}

/// Same as [`request_messages_with_audio`], also recording the exact raw JSON
/// strings of string-encoded `tool_calls[].function.arguments` for each kept
/// message so subsequent turns on native Jinja frontends can match the render
/// cache without re-parsing historical tool call arguments.
pub(crate) fn request_messages_with_audio_and_raw(
    req: &serde_json::Value,
    fallback: &str,
    audio_message: Option<usize>,
    keep_empty_assistant: bool,
) -> Result<(Vec<ember_core::Message>, Vec<Vec<Option<Box<str>>>>)> {
    let image_offset = request_level_image_count(req);
    let list = req
        .get("messages")
        .and_then(|m| m.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let mut raw_args = Vec::new();
    let messages = parse_request_messages_core(
        list.iter(),
        0,
        image_offset,
        fallback,
        audio_message,
        keep_empty_assistant,
        MessagePartLayout::Legacy,
        true,
        Some(&mut raw_args),
    )?;
    Ok((messages, raw_args))
}

/// Convert only the uncached suffix of a raw Legacy-layout `messages` array
/// (`keep_empty_assistant = false`, no audio) starting at `index_offset`
/// (preserving exact 0-based message indices in validation errors). Returns
/// `Ok(None)` if any suffix message was dropped as empty so callers fail closed
/// to full conversion.
pub(crate) fn parse_legacy_raw_suffix(
    suffix: &[serde_json::Value],
    index_offset: usize,
) -> Result<Option<(Vec<ember_core::Message>, Vec<Vec<Option<Box<str>>>>)>> {
    let mut raw_args = Vec::with_capacity(suffix.len());
    let messages = parse_request_messages_core(
        suffix.iter(),
        index_offset,
        0,
        "",
        None,
        false,
        MessagePartLayout::Legacy,
        false,
        Some(&mut raw_args),
    )?;
    if messages.len() != suffix.len() {
        return Ok(None);
    }
    Ok(Some((messages, raw_args)))
}

pub(crate) fn request_messages_with_layout(
    req: &serde_json::Value,
    fallback: &str,
    audio_message: Option<usize>,
    keep_empty_assistant: bool,
    layout: MessagePartLayout,
) -> Result<Vec<ember_core::Message>> {
    let image_offset = request_level_image_count(req);
    let list = req
        .get("messages")
        .and_then(|m| m.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    parse_request_messages_with_layout(
        list.iter(),
        image_offset,
        fallback,
        audio_message,
        keep_empty_assistant,
        layout,
    )
}

fn parse_request_messages_with_layout<'a>(
    list: impl IntoIterator<Item = &'a serde_json::Value>,
    image_offset: usize,
    fallback: &str,
    audio_message: Option<usize>,
    keep_empty_assistant: bool,
    layout: MessagePartLayout,
) -> Result<Vec<ember_core::Message>> {
    parse_request_messages_core(
        list,
        0,
        image_offset,
        fallback,
        audio_message,
        keep_empty_assistant,
        layout,
        true,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn parse_request_messages_core<'a>(
    list: impl IntoIterator<Item = &'a serde_json::Value>,
    index_offset: usize,
    image_offset: usize,
    fallback: &str,
    audio_message: Option<usize>,
    keep_empty_assistant: bool,
    layout: MessagePartLayout,
    insert_fallback: bool,
    mut raw_out: Option<&mut Vec<Vec<Option<Box<str>>>>>,
) -> Result<Vec<ember_core::Message>> {
    let mut image_index = 0usize;
    let mut text_of = |v: &serde_json::Value| -> Result<String> {
        match v {
            serde_json::Value::String(s) => Ok(s.clone()),
            serde_json::Value::Array(parts) => {
                use std::borrow::Cow;
                let mut texts = Vec::with_capacity(parts.len());
                for part in parts {
                    match layout {
                        MessagePartLayout::Legacy => texts.push(Cow::Borrowed(
                            part.get("text").and_then(|t| t.as_str()).unwrap_or(""),
                        )),
                        MessagePartLayout::OfficialDsv41 => {
                            match part.get("type").and_then(|v| v.as_str()) {
                                Some("text" | "input_text" | "output_text") => {
                                    texts.push(Cow::Borrowed(
                                        part.get("text").and_then(|t| t.as_str()).ok_or_else(
                                            || anyhow::anyhow!("text content must be a string"),
                                        )?,
                                    ))
                                }
                                Some("image_url" | "image") => {
                                    let placeholder = ember_core::chat::image_placeholder(
                                        image_offset + image_index,
                                    );
                                    image_index += 1;
                                    texts.push(Cow::Owned(placeholder));
                                }
                                _ => anyhow::bail!("unsupported DeepSeek content block"),
                            }
                        }
                    }
                }
                Ok(texts.join(match layout {
                    MessagePartLayout::Legacy => "",
                    MessagePartLayout::OfficialDsv41 => "\n\n",
                }))
            }
            _ => Ok(String::new()),
        }
    };
    let iter = list.into_iter();
    let cap = iter.size_hint().0;
    let mut out = Vec::with_capacity(cap);
    if let Some(raw_vec) = raw_out.as_deref_mut() {
        raw_vec.reserve(cap);
    }
    for (offset, m) in iter.enumerate() {
        let index = index_offset + offset;
        let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("user");
        // The deprecated pre-tool_calls shape carries a call the
        // renderer cannot show; dropping it would answer as if the
        // assistant had never asked for the function.
        if m.get("function_call").is_some_and(|value| !value.is_null()) {
            anyhow::bail!("message {index} function_call is not supported; use tool_calls");
        }
        let has_audio = audio_message == Some(index);
        let mut content = text_of(m.get("content").unwrap_or(&serde_json::Value::Null))?;
        if has_audio {
            content.truncate(content.trim_end().len());
            content.push_str(ember_core::chat::AUDIO_PLACEHOLDER);
        }
        let mut tool_calls = Vec::new();
        let mut msg_raw_args = Vec::new();
        if let Some(calls) = m.get("tool_calls").filter(|value| !value.is_null()) {
            let Some(calls) = calls.as_array() else {
                anyhow::bail!("message {index} tool_calls must be an array");
            };
            if raw_out.is_some() && !calls.is_empty() {
                msg_raw_args.reserve(calls.len());
            }
            for call in calls {
                match call.get("type") {
                    // `null` is absent on this surface, as elsewhere.
                    None | Some(serde_json::Value::Null) => {}
                    Some(serde_json::Value::String(kind)) if kind == "function" => {}
                    Some(serde_json::Value::String(other)) => {
                        anyhow::bail!(
                            "message {index} tool_calls type {other:?} is not \
                             supported; only function calls are rendered"
                        )
                    }
                    Some(other) => {
                        anyhow::bail!(
                            "message {index} tool_calls type must be \"function\"; \
                             found {other}"
                        )
                    }
                }
                let Some(function) = call.get("function") else {
                    anyhow::bail!("message {index} tool_calls entry has no function");
                };
                let Some(name) = function.get("name").and_then(|value| value.as_str()) else {
                    anyhow::bail!("message {index} tool_calls function.name must be a string");
                };
                let mut raw_arg_str: Option<Box<str>> = None;
                let arguments = match function.get("arguments") {
                    Some(serde_json::Value::String(text)) => {
                        let value: serde_json::Value =
                            serde_json::from_str(text).map_err(|error| {
                                anyhow::anyhow!(
                                    "message {index} tool_calls `{name}` arguments are not \
                                     valid JSON: {error}"
                                )
                            })?;
                        if raw_out.is_some() {
                            raw_arg_str = Some(text.as_str().into());
                        }
                        value
                    }
                    Some(value @ serde_json::Value::Object(_)) => value.clone(),
                    Some(_) => {
                        anyhow::bail!(
                            "message {index} tool_calls `{name}` arguments must be a \
                             JSON object"
                        )
                    }
                    None => serde_json::Value::Object(serde_json::Map::new()),
                };
                if !arguments.is_object() {
                    anyhow::bail!(
                        "message {index} tool_calls `{name}` arguments must be a JSON object"
                    );
                }
                tool_calls.push(ember_core::chat::ToolCallMessage {
                    id: call
                        .get("id")
                        .and_then(|value| value.as_str())
                        .map(str::to_string),
                    name: name.to_string(),
                    arguments,
                });
                if raw_out.is_some() {
                    msg_raw_args.push(raw_arg_str);
                }
            }
        }
        let (reasoning_key, reasoning_val) = if role == "assistant" {
            ["reasoning_content", "thinking", "reasoning"]
                .into_iter()
                .find_map(|key| {
                    m.get(key)
                        .filter(|value| !value.is_null())
                        .map(|value| (key, value))
                })
                .unzip()
        } else {
            m.get("reasoning_content")
                .filter(|value| !value.is_null())
                .map(|value| ("reasoning_content", value))
                .unzip()
        };
        let reasoning = match reasoning_val {
            None => None,
            Some(serde_json::Value::String(text)) => Some(text.clone()),
            Some(_) => {
                let key = reasoning_key.unwrap_or("reasoning_content");
                anyhow::bail!("message {index} {key} must be a string")
            }
        };
        // The DSML renderer needs an empty assistant turn (recipe
        // renders its own marker); the other families keep dropping
        // one, so their prompts do not change.
        let keep = !content.is_empty()
            || !tool_calls.is_empty()
            || role == "tool"
            || (keep_empty_assistant && role == "assistant")
            || reasoning.is_some();
        if keep {
            out.push(ember_core::Message {
                role: role.to_string(),
                content,
                reasoning,
                tool_calls,
                tool_call_id: m
                    .get("tool_call_id")
                    .and_then(|value| value.as_str())
                    .map(str::to_string),
            });
            if let Some(raw_vec) = raw_out.as_deref_mut() {
                raw_vec.push(msg_raw_args);
            }
        }
    }
    if insert_fallback && out.is_empty() {
        out.push(ember_core::Message::user(fallback));
        if let Some(raw_vec) = raw_out {
            raw_vec.push(Vec::new());
        }
    }
    Ok(out)
}

/// Outcome of attempting to resolve a non-DSML native Jinja chat prompt via
/// zero-parse raw-JSON cache lookup before full `Message` conversion.
pub(crate) enum JinjaRawOutcome {
    /// Prompt was resolved and plain-tokenized directly (exact repeat or
    /// verified raw-prefix continuation).
    Resolved {
        ids: Arc<Vec<u32>>,
        max_id: Option<u32>,
        handle: Option<ember_core::chat_jinja::JinjaRenderHandle>,
    },
    /// Raw lookup missed or failed closed; caller falls back to full message
    /// conversion and [`render_jinja_full_with_raw`].
    Fallback,
}

/// Complete a verified [`ember_core::chat_jinja::JinjaRawLookup`] (produced
/// either by [`ember_core::chat_jinja::JinjaChatTemplate::lookup_raw`] or by
/// [`ember_core::chat_jinja::JinjaRenderHandle::resolve_prematched`]) given
/// only the uncached `raw_suffix` messages (empty on exact matches).
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_jinja_raw_lookup(
    jinja: &ember_core::chat_jinja::JinjaChatTemplate,
    prompt_tokens: &Arc<std::sync::Mutex<crate::prompt_token_cache::PromptTokenCache>>,
    tokenizer: &ember_core::Tokenizer,
    lookup: ember_core::chat_jinja::JinjaRawLookup,
    raw_suffix: &[serde_json::Value],
    tools: Option<&[serde_json::Value]>,
    opts: &ember_core::RenderOptions,
    cache_id: u64,
) -> Result<JinjaRawOutcome> {
    use crate::prompt_token_cache::{PlainProvenance, PromptTokenCache};
    use ember_core::chat_jinja::JinjaRawLookup;

    match lookup {
        JinjaRawLookup::ExactTokenized {
            ids,
            max_id,
            rendered_bytes,
        } => {
            prompt_tokens
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .note_plain_exact_hit(ids.len(), rendered_bytes);
            Ok(JinjaRawOutcome::Resolved {
                ids,
                max_id: Some(max_id),
                handle: None,
            })
        }
        JinjaRawLookup::ExactRendered { rendered, handle } => {
            prompt_tokens
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .note_render_use(rendered.len());
            let (encoded, plain_max_id) = PromptTokenCache::encode_plain_shared_arc(
                prompt_tokens,
                tokenizer,
                rendered,
                PlainProvenance::default(),
            )?;
            if let Some(max_id) = plain_max_id {
                handle.attach_tokenized(cache_id, Arc::clone(&encoded), max_id);
            }
            Ok(JinjaRawOutcome::Resolved {
                ids: encoded,
                max_id: plain_max_id,
                handle: Some(handle),
            })
        }
        JinjaRawLookup::Prefix(raw_hit) => {
            let Some((suffix_msgs, suffix_raw_args)) =
                parse_legacy_raw_suffix(raw_suffix, raw_hit.prefix_len())?
            else {
                return Ok(JinjaRawOutcome::Fallback);
            };
            let suffix_aligned = super::raw_body_cache::raw_messages_structurally_aligned(
                raw_suffix,
                &suffix_msgs,
                false,
                false,
            );
            let shared = jinja
                .render_with_raw_prefix_shared(&raw_hit, &suffix_msgs, suffix_raw_args, tools, opts)
                .map_err(|error| {
                    anyhow::Error::new(crate::grammar_serve::GrammarRefusal::template(format!(
                        "chat template: {error}"
                    )))
                })?;
            let provenance = PlainProvenance {
                parent_ids: raw_hit.parent_ids_hint(),
                proven_prefix: shared.proven_prefix.as_ref().map(|(p, n)| (p, *n)),
            };
            let (encoded, plain_max_id) = PromptTokenCache::encode_plain_shared_arc(
                prompt_tokens,
                tokenizer,
                shared.rendered,
                provenance,
            )?;
            if let (Some(handle), Some(max_id)) = (shared.handle.as_ref(), plain_max_id) {
                handle.attach_tokenized(cache_id, Arc::clone(&encoded), max_id);
            }
            Ok(JinjaRawOutcome::Resolved {
                ids: encoded,
                max_id: plain_max_id,
                handle: suffix_aligned.then_some(shared.handle).flatten(),
            })
        }
        JinjaRawLookup::Miss => Ok(JinjaRawOutcome::Fallback),
    }
}

/// Attempt to satisfy a text-only, parallel-default non-DSML native Jinja
/// request (`Qwen38`, `Glm53`, `Gemma4`) directly from raw request JSON
/// messages via [`ember_core::chat_jinja::JinjaChatTemplate::lookup_raw`] and
/// [`crate::prompt_token_cache::PromptTokenCache::encode_plain_shared_with_hint`].
///
/// Fails closed (`Ok(JinjaRawOutcome::Fallback)`) on any dropped empty message,
/// malformed prefix entry, or cache miss so callers run full conversion and
/// emit byte-identical ids and error text.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_resolve_jinja_raw(
    jinja: &ember_core::chat_jinja::JinjaChatTemplate,
    prompt_tokens: &Arc<std::sync::Mutex<crate::prompt_token_cache::PromptTokenCache>>,
    tokenizer: &ember_core::Tokenizer,
    raw_list: &[serde_json::Value],
    tools: Option<&[serde_json::Value]>,
    opts: &ember_core::RenderOptions,
    cache_id: u64,
) -> Result<JinjaRawOutcome> {
    let lookup = jinja.lookup_raw(raw_list, tools, opts, cache_id);
    let raw_suffix = match &lookup {
        ember_core::chat_jinja::JinjaRawLookup::Prefix(hit) => &raw_list[hit.prefix_len()..],
        _ => &[],
    };
    resolve_jinja_raw_lookup(
        jinja,
        prompt_tokens,
        tokenizer,
        lookup,
        raw_suffix,
        tools,
        opts,
        cache_id,
    )
}

/// Render and plain-encode a full converted conversation on a text-only
/// non-DSML native Jinja frontend, recording `raw_args` and attaching
/// finalized `(ids, max_id)` to the cached render handle for subsequent turns
/// and TP sibling ranks.
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_jinja_full_with_raw(
    jinja: &ember_core::chat_jinja::JinjaChatTemplate,
    prompt_tokens: &Arc<std::sync::Mutex<crate::prompt_token_cache::PromptTokenCache>>,
    tokenizer: &ember_core::Tokenizer,
    messages: &[ember_core::Message],
    raw_args: Vec<Vec<Option<Box<str>>>>,
    tools: Option<&[serde_json::Value]>,
    opts: &ember_core::RenderOptions,
    cache_id: u64,
) -> Result<(
    Arc<Vec<u32>>,
    Option<u32>,
    Option<ember_core::chat_jinja::JinjaRenderHandle>,
)> {
    let shared = jinja
        .render_with_raw_args_shared(messages, Some(raw_args), tools, opts)
        .map_err(|error| {
            anyhow::Error::new(crate::grammar_serve::GrammarRefusal::template(format!(
                "chat template: {error}"
            )))
        })?;
    let provenance = crate::prompt_token_cache::PlainProvenance {
        parent_ids: None,
        proven_prefix: shared.proven_prefix.as_ref().map(|(p, n)| (p, *n)),
    };
    let (encoded, plain_max_id) =
        crate::prompt_token_cache::PromptTokenCache::encode_plain_shared_arc(
            prompt_tokens,
            tokenizer,
            shared.rendered,
            provenance,
        )?;
    if let (Some(handle), Some(max_id)) = (shared.handle.as_ref(), plain_max_id) {
        handle.attach_tokenized(cache_id, Arc::clone(&encoded), max_id);
    }
    Ok((encoded, plain_max_id, shared.handle))
}

/// A control present with the wrong JSON type is refused, not silently read as
/// absent: `{"n": "4"}` answering 200 with one completion looks like an honored
/// control to a client that misconfigured it. `null` counts as absent everywhere.
pub(crate) fn type_errors(req: &serde_json::Value) -> Vec<String> {
    const NAMES_EXPECTED: [(&str, &str); 46] = [
        ("n", "an integer"),
        ("max_tokens", "an integer"),
        ("max_completion_tokens", "an integer"),
        ("temperature", "a number"),
        ("top_p", "a number"),
        ("top_k", "an integer"),
        ("frequency_penalty", "a number"),
        ("presence_penalty", "a number"),
        ("repetition_penalty", "a number"),
        ("min_p", "a number"),
        ("stream", "a boolean"),
        ("reasoning_effort", "a string or a number"),
        ("chat_template_kwargs", "an object"),
        ("ignore_eos", "a boolean"),
        ("continue_final_message", "a boolean"),
        ("min_tokens", "a non-negative integer"),
        ("logit_bias", "an object"),
        ("tools", "an array"),
        ("tool_choice", "a string or an object"),
        ("parallel_tool_calls", "a boolean"),
        ("stop", "a string or an array of strings"),
        ("messages", "an array"),
        ("model", "a string"),
        ("user", "a string"),
        ("metadata", "an object"),
        ("prompt_cache_key", "a string"),
        ("service_tier", "a string"),
        ("store", "a boolean"),
        ("return_token_ids", "a boolean"),
        ("functions", "an array"),
        ("function_call", "a string or an object"),
        ("response_format", "an object"),
        ("stream_options", "an object"),
        ("logprobs", "a boolean"),
        ("top_logprobs", "an integer"),
        ("prompt_logprobs", "an integer"),
        ("reasoning", "an object"),
        ("modalities", "an array of strings"),
        ("web_search_options", "an object"),
        ("cache_salt", "a string"),
        ("timings", "a boolean"),
        ("include_timings", "a boolean"),
        ("require_exact_prefix", "a boolean"),
        ("min_cached_tokens", "a non-negative integer"),
        ("continuation_id", "a string"),
        ("priority", "a string"),
    ];
    let Some(obj) = req.as_object() else {
        return Vec::new();
    };
    let mut bad_mask = 0u64;
    for (key, v) in obj {
        if v.is_null() {
            continue;
        }
        let check: Option<(u32, bool)> = match key.as_str() {
            "n" => Some((0, v.is_i64() || v.is_u64())),
            // The seed is typed by `sampling_value_errors`: `u64`, and `null` is
            // *not* an absent control there (the official `integer()` does not
            // filter null, `request.rs:553-565`).
            "max_tokens" => Some((1, v.is_i64() || v.is_u64())),
            "max_completion_tokens" => Some((2, v.is_i64() || v.is_u64())),
            "temperature" => Some((3, v.is_number())),
            "top_p" => Some((4, v.is_number())),
            "top_k" => Some((5, v.is_i64() || v.is_u64())),
            "frequency_penalty" => Some((6, v.is_number())),
            "presence_penalty" => Some((7, v.is_number())),
            "repetition_penalty" => Some((8, v.is_number())),
            "min_p" => Some((9, v.is_number())),
            "stream" => Some((10, v.is_boolean())),
            "reasoning_effort" => Some((11, v.is_string() || v.is_number())),
            "chat_template_kwargs" => Some((12, v.is_object())),
            "ignore_eos" => Some((13, v.is_boolean())),
            "continue_final_message" => Some((14, v.is_boolean())),
            "min_tokens" => Some((15, v.is_u64() || v.as_i64().is_some_and(|n| n >= 0))),
            "logit_bias" => Some((16, v.is_object())),
            "tools" => Some((17, v.is_array())),
            "tool_choice" => Some((18, v.is_string() || v.is_object())),
            "parallel_tool_calls" => Some((19, v.is_boolean())),
            "stop" => Some((
                20,
                v.is_string()
                    || v.as_array()
                        .is_some_and(|a| a.iter().all(serde_json::Value::is_string)),
            )),
            "messages" => Some((21, v.is_array())),
            "model" => Some((22, v.is_string())),
            "user" => Some((23, v.is_string())),
            "metadata" => Some((24, v.is_object())),
            "prompt_cache_key" => Some((25, v.is_string())),
            "service_tier" => Some((26, v.is_string())),
            "store" => Some((27, v.is_boolean())),
            "return_token_ids" => Some((28, v.is_boolean())),
            "functions" => Some((29, v.is_array())),
            "function_call" => Some((30, v.is_string() || v.is_object())),
            "response_format" => Some((31, v.is_object())),
            "stream_options" => Some((32, v.is_object())),
            "logprobs" => Some((33, v.is_boolean())),
            "top_logprobs" => Some((34, v.is_i64() || v.is_u64())),
            "prompt_logprobs" => Some((35, v.is_i64() || v.is_u64())),
            "reasoning" => Some((36, v.is_object())),
            "modalities" => Some((
                37,
                v.as_array()
                    .is_some_and(|a| !a.is_empty() && a.iter().all(serde_json::Value::is_string)),
            )),
            "web_search_options" => Some((38, v.is_object())),
            "cache_salt" => Some((39, v.is_string())),
            "timings" => Some((40, v.is_boolean())),
            "include_timings" => Some((41, v.is_boolean())),
            "require_exact_prefix" => Some((42, v.is_boolean())),
            "min_cached_tokens" => Some((43, v.is_u64() || v.as_i64().is_some_and(|n| n >= 0))),
            "continuation_id" => Some((44, v.is_string())),
            "priority" => Some((45, v.is_string())),
            _ => None,
        };
        if let Some((slot, ok)) = check {
            if !ok {
                bad_mask |= 1u64 << slot;
            }
        }
    }
    if bad_mask == 0 {
        return Vec::new();
    }
    let mut errors = Vec::with_capacity(bad_mask.count_ones() as usize);
    let mut rem = bad_mask;
    while rem != 0 {
        let idx = rem.trailing_zeros() as usize;
        rem &= rem - 1;
        let (name, expected) = NAMES_EXPECTED[idx];
        errors.push(format!("{name} must be {expected}"));
    }
    errors
}

/// Top-level JSON field carrying an optional per-request prefix-cache salt.
pub(crate) const CACHE_SALT_FIELD: &str = "cache_salt";

/// HTTP request header carrying an optional transport/tenant prefix-cache salt.
pub(crate) const CACHE_SALT_HEADER: &str = "x-ember-cache-salt";

/// Parse and validate the optional JSON `"cache_salt"` field.
///
/// Absent, `null`, or `""` resolves to `Ok(None)`; a non-empty string hashes
/// into [`crate::prefix_cache::CacheSalt`]; any other JSON type fails closed
/// with a 400 error message.
pub(crate) fn parse_cache_salt_json(
    req: &serde_json::Value,
) -> Result<Option<crate::prefix_cache::CacheSalt>, String> {
    let Some(value) = req.get(CACHE_SALT_FIELD).filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let Some(raw) = value.as_str() else {
        return Err(format!("{CACHE_SALT_FIELD} must be a string"));
    };
    Ok(crate::prefix_cache::CacheSalt::from_raw(raw))
}

/// Extract the optional `X-Ember-Cache-Salt` header value (case-insensitive),
/// trimming ASCII whitespace. Absent or blank resolves to `None`.
pub(crate) fn parse_cache_salt_header(headers: &str) -> Option<crate::prefix_cache::CacheSalt> {
    let raw = super::header_value(headers, CACHE_SALT_HEADER)?;
    crate::prefix_cache::CacheSalt::from_raw(raw.trim())
}

/// Copy a present non-null `"cache_salt"` field from a client request body
/// into a canonicalized chat body so downstream admission sees one spelling.
pub(crate) fn carry_cache_salt(from: &serde_json::Value, to: &mut serde_json::Value) {
    if let Some(value) = from.get(CACHE_SALT_FIELD).filter(|v| !v.is_null()) {
        if let Some(obj) = to.as_object_mut() {
            obj.insert(CACHE_SALT_FIELD.to_string(), value.clone());
        }
    }
}

/// Combine an outer `X-Ember-Cache-Salt` header (when present) into a parsed
/// [`super::ChatInput`], preserving single-source parity while preventing an
/// inner JSON `"cache_salt"` from escaping a proxy-injected header namespace.
pub(crate) fn apply_header_cache_salt(input: &mut super::ChatInput, headers: &str) {
    if let Some(header_salt) = parse_cache_salt_header(headers) {
        input.cache_salt =
            crate::prefix_cache::CacheSalt::combine(Some(header_salt), input.cache_salt);
    }
}

/// Fold the leading `system`/`developer` turns into one system message for the
/// legacy text renderers.
///
/// OpenAI clients (and `omp` in particular) send a base system prompt and a
/// second environment/system reminder. The legacy renderers have one system
/// slot: `ImStart` refuses the second turn and Gemma/Gemma4 would emit it with
/// a role their checkpoints were not trained on. The DSML recipe and the native
/// Jinja templates render each message themselves, so they are not merged.
pub(crate) fn merge_legacy_system_turns(messages: &mut Vec<ember_core::Message>) {
    let leading = messages
        .iter()
        .take_while(|message| matches!(message.role.as_str(), "system" | "developer"))
        .count();
    if leading == 0 {
        return;
    }
    let parts: Vec<String> = messages[..leading]
        .iter()
        .map(|message| message.content.trim())
        .filter(|content| !content.is_empty())
        .map(str::to_string)
        .collect();
    if parts.is_empty() {
        // Nothing to merge: keep the original turns rather than inserting an
        // empty system slot the Gemma 4 renderer would read as a thinking
        // carrier.
        return;
    }
    messages.drain(..leading);
    messages.insert(0, ember_core::Message::system(parts.join("\n\n")));
}

/// How the rendered DSML prompt framed the request's tool choice
/// ([`super::chat::choice_frame`]). The prompt and the parser must agree, so
/// the render decides it once and the parser plan consumes it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ChoiceFrame {
    /// The prompt ends at the assistant turn; the parser enforces the choice
    /// as the request states it. Every non-DSML render and every literal
    /// token prompt.
    #[default]
    Open,
    /// Thinking off with a required or named choice: the prompt ended inside
    /// an opened call block, so the output starts at the first invoke.
    CallBlock,
    /// Thinking on with `tool_choice: "required"`: the choice is `auto`, as
    /// in the official encoder (`helios/src/frontend/deepseek.rs:275-280`),
    /// and a prose answer completes normally.
    RequiredAsAuto,
}

/// Test callers that retain their plan. Production transfers its schemas once.
#[cfg(test)]
pub(crate) fn native_parser_config(
    plan: &crate::grammar_serve::ToolPlan,
    format: ember_core::tool_parser::NativeToolFormat,
    frame: ChoiceFrame,
) -> ember_core::tool_parser::ParserConfig {
    native_parser_config_take_schemas(&mut plan.clone(), format, frame)
}

/// The number of image entries the raw request names, without reading or
/// decoding one. The single `image` and `image_path` fields count once each,
/// every `images` entry counts, and every `image_url`/`image` content part
/// counts, including an entry that would fail to parse.
pub(crate) fn request_image_count(req: &serde_json::Value) -> usize {
    crate::modality::request_image_count(req)
}

/// The raw-request image bound checked before any read or decode.
///
/// A contract package with no VISION graph cannot serve an image at all; one
/// image is still decoded so the missing-graph refusal names its patch count,
/// but a multi-image body must not allocate a decoded buffer per entry first.
/// A package with vision graphs uses its declared `max_images`. A zero
/// declaration is refused at boot (`contract_stage::validate_vision_capacity`);
/// this function still floors it at one so a package that evaded that check can
/// never disable the count bound and reopen the per-entry allocation.
pub(crate) fn raw_image_limit(has_vision: bool, max_images: u64) -> u64 {
    if has_vision {
        max_images.max(1)
    } else {
        1
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CountBound {
    /// The package's effective per-request maximum: its declared
    /// `vision.max_images`, or one image on a text-only package.
    Package,
    /// The seam's rail, which applies whatever the package declares.
    Rail,
}

/// A request that names more images than the seam will read is refused from the
/// raw JSON, before any image is read, decoded or preprocessed. The seam
/// otherwise decodes entries before admission, so one 32 MiB body could carry
/// hundreds of bound-sized images and allocate one decoded buffer (and one
/// `VisionInputs`) per entry first.
///
/// Two bounds produce this refusal: the package's effective per-request maximum
/// ([`raw_image_limit`]) and the seam's own [`MAX_REQUEST_IMAGES`] rail whatever
/// the package declares. The tighter bound wins and names itself.
#[derive(Debug)]
pub(crate) struct ImageCountRefusal {
    pub(crate) count: usize,
    pub(crate) max: u64,
    /// Which bound produced `max`.
    pub(crate) bound: CountBound,
}

impl ImageCountRefusal {
    pub(crate) fn message(&self) -> String {
        match self.bound {
            CountBound::Package => format!(
                "{} images in one request exceed this package's per-request maximum of {}",
                self.count, self.max
            ),
            CountBound::Rail => format!(
                "{} images in one request exceed this server's maximum of {} images per request",
                self.count, self.max
            ),
        }
    }
}

/// The pre-decode count bound for a request naming `count` images, if it is
/// over one. `max_images` is the effective package bound ([`raw_image_limit`]):
/// the declared count, or one image on a text-only package. The package bound
/// wins when it is the tighter one; the seam rail applies even when the package
/// declares more.
pub(crate) fn image_count_refusal(count: usize, max_images: u64) -> Option<ImageCountRefusal> {
    let max_images = max_images.max(1);
    if count as u64 > max_images {
        return Some(ImageCountRefusal {
            count,
            max: max_images,
            bound: CountBound::Package,
        });
    }
    (count > MAX_REQUEST_IMAGES).then_some(ImageCountRefusal {
        count,
        max: MAX_REQUEST_IMAGES as u64,
        bound: CountBound::Rail,
    })
}

impl std::fmt::Display for ImageCountRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message())
    }
}

impl std::error::Error for ImageCountRefusal {}

/// The 422 refusal for an image request on a server started without `--contract`.
/// `request_images` produces it for a multi-image request before decoding, so the
/// contract refusal keeps its precedence over reading the images; the handler
/// uses the same message for a decoded single image.
pub(crate) const IMAGE_CONTRACT_REQUIRED_MESSAGE: &str =
    "image requests require contract serving; restart ember serve with --contract";

#[derive(Debug)]
pub(crate) struct ContractRequiredRefusal;

impl std::fmt::Display for ContractRequiredRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(IMAGE_CONTRACT_REQUIRED_MESSAGE)
    }
}

impl std::error::Error for ContractRequiredRefusal {}

/// The 400 refusal for an image on a route that cannot carry its span.
///
/// `/v1/completions` and a raw `prompt` id array have no message index for the
/// span, so an image reaching preprocessing is laid out as text and the model
/// answers about text it never saw. Typed so `reject_chat_input` can deliver the
/// documented sentence intact: `safe_request_message` deliberately drops any
/// first line containing `/`, which would reduce the route name to the generic
/// "invalid request".
pub(crate) const IMAGE_ROUTE_REQUIRED_MESSAGE: &str =
    "image input requires template-rendered chat; raw prompt ids and /v1/completions are refused";

#[derive(Debug)]
pub(crate) struct ImageRouteRefusal;

impl std::fmt::Display for ImageRouteRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(IMAGE_ROUTE_REQUIRED_MESSAGE)
    }
}

impl std::error::Error for ImageRouteRefusal {}

/// Read a request-named image file only when it is a regular file within the
/// ingress cap. `image_path` is client-controlled: `/dev/zero` or a huge local
/// file must not allocate before the PNG header check can run.
pub(crate) fn read_image_file(path: &str) -> Result<Vec<u8>> {
    read_image_file_at_most(path, MAX_REQUEST_BODY_BYTES as u64)
}

pub(crate) fn read_image_file_at_most(path: &str, limit: u64) -> Result<Vec<u8>> {
    use std::io::Read as _;
    // Check before opening: opening a FIFO blocks until a writer appears, and a
    // client-named path must not pin the request thread before the check runs.
    let before = std::fs::metadata(path).with_context(|| format!("reading image {path}"))?;
    if !before.is_file() {
        anyhow::bail!("image path is not a regular file");
    }
    if before.len() > limit {
        anyhow::bail!(
            "image file is {} bytes, above the {limit}-byte image limit",
            before.len()
        );
    }
    let file = std::fs::File::open(path).with_context(|| format!("reading image {path}"))?;
    let metadata = file
        .metadata()
        .with_context(|| format!("reading image {path}"))?;
    if !metadata.is_file() {
        anyhow::bail!("image path is not a regular file");
    }
    if metadata.len() > limit {
        anyhow::bail!(
            "image file is {} bytes, above the {limit}-byte image limit",
            metadata.len()
        );
    }
    let mut bytes = Vec::with_capacity(metadata.len() as usize);
    let mut limited = file.take(limit + 1);
    limited
        .read_to_end(&mut bytes)
        .with_context(|| format!("reading image {path}"))?;
    if bytes.len() as u64 > limit {
        anyhow::bail!("image file grew above the {limit}-byte image limit while reading");
    }
    Ok(bytes)
}

/// The bytes `png::Reader::output_buffer_size()` will allocate for this header,
/// computed with checked arithmetic. Doing it ourselves keeps a hostile
/// `width * height` from overflowing before the budget check.
pub(crate) fn decoded_image_bytes(
    width: u32,
    height: u32,
    color_type: png::ColorType,
    bit_depth: png::BitDepth,
) -> Option<u64> {
    let bits_per_pixel = color_type.samples() as u64 * u64::from(bit_depth as u8);
    let row_bits = u64::from(width).checked_mul(bits_per_pixel)?;
    let row_bytes = row_bits.checked_add(7)? / 8;
    row_bytes.checked_mul(u64::from(height))
}

/// Every image the request carries, in order: the single `image`/`image_path`
/// fields, plus an `images` array whose entries are a base64 string, a path, or an
/// object with either field. Returns `(width, height, rgb8)` per image.
///
/// The decoded buffer is checked against [`MAX_DECODED_IMAGE_BYTES`] **before**
/// the decoder allocates it. The check uses the untrusted PNG header: a 68-byte
/// PNG can declare a 100,000,000-pixel row and make `output_buffer_size()`
/// reserve 400 MB. A request naming more images than the effective per-request
/// bound is refused even earlier, from the raw JSON, so no entry is read or
/// decoded: past the package's effective maximum (its declared
/// `vision.max_images`, or one image on a text-only package) and past
/// [`MAX_REQUEST_IMAGES`] whatever the package declares. The declared sizes of
/// all entries must also sum to [`MAX_DECODED_REQUEST_BYTES`], so a multi-image
/// request cannot reserve several per-image budgets. On a server without
/// `--contract`, any image request returns `contract_required` before reading,
/// preserving the documented precedence. On a contract server, an image on
/// `/v1/completions` or a request with raw `prompt` ids returns the typed 400
/// route refusal here, before any entry is read or preprocessed; there is no
/// span for the image on those routes.
pub(crate) fn request_images(
    req: &serde_json::Value,
    contract_serving: bool,
    max_images: u64,
    has_raw_ids: bool,
    path: &str,
) -> Result<Vec<(usize, usize, Vec<u8>)>> {
    use base64::Engine as _;
    let count = request_image_count(req);
    if !contract_serving && count > 0 {
        return Err(ContractRequiredRefusal.into());
    }
    if images_require_template_chat(count > 0, has_raw_ids, path) {
        return Err(ImageRouteRefusal.into());
    }
    // `max_images` is the effective bound from `raw_image_limit`; the floor is
    // repeated here so a direct caller cannot disable the count bound.
    if let Some(refusal) = image_count_refusal(count, max_images) {
        return Err(refusal.into());
    }
    enum ImageInput<'a> {
        Base64(&'a str),
        Path(&'a str),
        Value(&'a serde_json::Value),
    }

    let decode_input = |input: &ImageInput<'_>| -> Result<Vec<u8>> {
        match input {
            ImageInput::Base64(b64) => {
                let payload = b64.rsplit("base64,").next().unwrap_or(b64);
                base64::engine::general_purpose::STANDARD
                    .decode(payload.trim())
                    .context("image is not valid base64")
            }
            ImageInput::Path(path) => read_image_file(path),
            ImageInput::Value(v) => {
                if let Some(s) = v.as_str() {
                    // A URL is not a local path and this server does not fetch one.
                    // Decoding it as base64 produced "image is not valid base64", which
                    // tells a client nothing; name the unsupported source instead.
                    if s.starts_with("http://") || s.starts_with("https://") {
                        return Err(anyhow::Error::new(crate::modality::ModalityRefusal::bad(
                            "unsupported_image_source",
                            "image_url remote URLs are not fetched; send a data URL or a local path",
                        )));
                    }
                    if s.starts_with("data:") || s.len() > 64 && !s.ends_with(".png") {
                        let payload = s.rsplit("base64,").next().unwrap_or(s);
                        return base64::engine::general_purpose::STANDARD
                            .decode(payload.trim())
                            .context("image is not valid base64");
                    }
                    return read_image_file(s);
                }
                if let Some(b64) = v.get("image").and_then(|x| x.as_str()) {
                    let payload = b64.rsplit("base64,").next().unwrap_or(b64);
                    return base64::engine::general_purpose::STANDARD
                        .decode(payload.trim())
                        .context("image is not valid base64");
                }
                if let Some(path) = v.get("image_path").and_then(|x| x.as_str()) {
                    return read_image_file(path);
                }
                anyhow::bail!("an image entry must be a path, base64, or an object with one")
            }
        }
    };

    let mut inputs: Vec<ImageInput<'_>> = Vec::new();
    if let Some(b64) = req.get("image").and_then(|v| v.as_str()) {
        inputs.push(ImageInput::Base64(b64));
    }
    if let Some(path) = req.get("image_path").and_then(|v| v.as_str()) {
        inputs.push(ImageInput::Path(path));
    }
    if let Some(list) = req.get("images").and_then(|v| v.as_array()) {
        for entry in list {
            inputs.push(ImageInput::Value(entry));
        }
    }
    // Content-part images follow the request-level entries, in message then
    // part order. They are a distinct carrier, not a second reading of the
    // same entry: a request that names both admits both and the renderer
    // inserts them in this order. Both `image_url` (string or `{url}`) and
    // `image` parts are covered; the source is read by the same refusal path
    // as the top-level fields.
    for (_, _, part) in crate::modality::content_parts(req) {
        if !matches!(
            part.get("type").and_then(|v| v.as_str()),
            Some("image_url" | "image")
        ) {
            continue;
        }
        let source = crate::modality::content_part_image_source(part)?;
        inputs.push(ImageInput::Value(source));
    }
    if inputs.is_empty() {
        return Ok(Vec::new());
    }

    let bytes: Vec<Vec<u8>> = if inputs.len() >= 2 {
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(inputs.len());
        if workers >= 2 {
            let chunk_size = inputs.len().div_ceil(workers);
            let chunks: Vec<Vec<Result<Vec<u8>>>> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(workers);
                for chunk in inputs.chunks(chunk_size) {
                    let decode_ref = &decode_input;
                    handles.push(scope.spawn(move || {
                        let mut res = Vec::with_capacity(chunk.len());
                        for item in chunk {
                            res.push(decode_ref(item));
                        }
                        res
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().expect("image source decode worker panicked"))
                    .collect()
            });
            let mut out = Vec::with_capacity(inputs.len());
            for chunk in chunks {
                for item in chunk {
                    out.push(item?);
                }
            }
            out
        } else {
            inputs
                .iter()
                .map(&decode_input)
                .collect::<Result<Vec<_>>>()?
        }
    } else {
        vec![decode_input(&inputs[0])?]
    };
    // Headers first, decode second: the per-request budget is only a bound if
    // every declared size is summed before the first buffer is allocated.
    let mut readers = Vec::with_capacity(bytes.len());
    let mut declared_total: u64 = 0;
    for png_bytes in bytes {
        let decoder = png::Decoder::new(std::io::Cursor::new(png_bytes));
        let reader = decoder.read_info()?;
        let (declared_w, declared_h, declared_bytes) = {
            let info = reader.info();
            let bytes =
                decoded_image_bytes(info.width, info.height, info.color_type, info.bit_depth)
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "image is {}x{}: its decoded size does not fit in a byte count",
                            info.width,
                            info.height
                        )
                    })?;
            (info.width, info.height, bytes)
        };
        if declared_bytes > MAX_DECODED_IMAGE_BYTES {
            anyhow::bail!(
                "image is {declared_w}x{declared_h}, whose decoded buffer is {declared_bytes} \
                 bytes, above this server's {MAX_DECODED_IMAGE_BYTES}-byte image limit"
            );
        }
        declared_total = declared_total
            .checked_add(declared_bytes)
            .ok_or_else(|| anyhow::anyhow!("this request's decoded image size overflows"))?;
        if declared_total > MAX_DECODED_REQUEST_BYTES {
            anyhow::bail!(
                "this request's {} images decode to {declared_total} bytes, above this \
                 server's {MAX_DECODED_REQUEST_BYTES}-byte per-request image budget",
                readers.len() + 1
            );
        }
        readers.push(reader);
    }
    let decode_frame =
        |mut reader: png::Reader<std::io::Cursor<Vec<u8>>>| -> Result<(usize, usize, Vec<u8>)> {
            let mut buf = vec![0u8; reader.output_buffer_size()];
            let info = reader.next_frame(&mut buf)?;
            let (w, h) = (info.width as usize, info.height as usize);
            let rgb = match info.color_type {
                png::ColorType::Rgb => {
                    let len = w * h * 3;
                    assert!(len <= buf.len());
                    buf.truncate(len);
                    buf
                }
                png::ColorType::Rgba => {
                    let pixels = w * h;
                    let src_len = pixels * 4;
                    assert!(src_len <= buf.len());
                    let slice = &mut buf[..src_len];
                    let mut dst = 0usize;
                    for src in (0..src_len).step_by(4) {
                        let r = slice[src];
                        let g = slice[src + 1];
                        let b = slice[src + 2];
                        slice[dst] = r;
                        slice[dst + 1] = g;
                        slice[dst + 2] = b;
                        dst += 3;
                    }
                    buf.truncate(dst);
                    buf
                }
                other => anyhow::bail!("unsupported PNG colour type {other:?}"),
            };
            Ok((w, h, rgb))
        };
    if readers.len() >= 2 {
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(readers.len());
        if workers >= 2 {
            let chunk_size = readers.len().div_ceil(workers);
            let mut batches: Vec<Vec<png::Reader<std::io::Cursor<Vec<u8>>>>> =
                Vec::with_capacity(workers);
            let mut iter = readers.into_iter();
            loop {
                let batch: Vec<_> = iter.by_ref().take(chunk_size).collect();
                if batch.is_empty() {
                    break;
                }
                batches.push(batch);
            }
            let decoded_batches: Vec<Vec<Result<(usize, usize, Vec<u8>)>>> =
                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(batches.len());
                    for batch in batches {
                        handles.push(
                            scope.spawn(move || batch.into_iter().map(decode_frame).collect()),
                        );
                    }
                    handles
                        .into_iter()
                        .map(|h| h.join().expect("png frame decode worker panicked"))
                        .collect()
                });
            let mut out = Vec::new();
            for batch in decoded_batches {
                for item in batch {
                    out.push(item?);
                }
            }
            return Ok(out);
        }
    }
    let mut out = Vec::with_capacity(readers.len());
    for reader in readers {
        out.push(decode_frame(reader)?);
    }
    Ok(out)
}

/// Decode the OpenAI multimodal `input_audio` part. One request owns one
/// segment in this surface; no path, client-supplied mel, resampling, or
/// client-supplied token count is accepted.
#[derive(Debug)]
pub(crate) struct AudioUpload {
    pub(crate) inputs: ember_core::audio::AudioInputs,
    pub(crate) message: usize,
}

#[cfg(test)]
pub(crate) fn request_audio(
    req: &serde_json::Value,
    capacity: Option<&ember_core::AudioCapacity>,
) -> Result<Option<AudioUpload>> {
    request_audio_with_floor(req, capacity, ember_core::audio::NO_SPEECH_RMS_FLOOR)
}

pub(crate) fn request_audio_with_floor(
    req: &serde_json::Value,
    capacity: Option<&ember_core::AudioCapacity>,
    rms_floor: f32,
) -> Result<Option<AudioUpload>> {
    use base64::Engine as _;
    for name in ["audio", "audios", "input_audio"] {
        if req.get(name).is_some_and(|v| !v.is_null()) {
            anyhow::bail!(
                "audio must be an input_audio content part, not a top-level {name} field"
            );
        }
    }
    let mut uploads = Vec::new();
    for (message_index, message) in req
        .get("messages")
        .and_then(|v| v.as_array())
        .into_iter()
        .flatten()
        .enumerate()
    {
        for part in message
            .get("content")
            .and_then(|v| v.as_array())
            .into_iter()
            .flatten()
        {
            let kind = part.get("type").and_then(|v| v.as_str());
            match kind {
                Some("text" | "input_text" | "output_text" | "image_url" | "image") => continue,
                Some("audio") => {
                    anyhow::bail!("unsupported audio content type; use input_audio")
                }
                Some("input_audio") => {}
                Some(other) => anyhow::bail!("unsupported content type {other:?}"),
                None => anyhow::bail!("content part has no type"),
            }
            if part
                .as_object()
                .is_none_or(|o| o.keys().any(|k| k != "type" && k != "input_audio"))
            {
                anyhow::bail!("input_audio parts accept only type and input_audio");
            }
            if message.get("role").and_then(|v| v.as_str()) != Some("user") {
                anyhow::bail!("input_audio is only accepted in a user message");
            }
            let input = part
                .get("input_audio")
                .and_then(|v| v.as_object())
                .ok_or_else(|| anyhow::anyhow!("input_audio must contain an input_audio object"))?;
            if input.keys().any(|k| k != "data" && k != "format") {
                anyhow::bail!("input_audio accepts only data and format");
            }
            let data = input
                .get("data")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow::anyhow!("input_audio.data must be a base64 string"))?;
            let format = input
                .get("format")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow::anyhow!("input_audio.format must be wav"))?;
            uploads.push((data, format, message_index));
        }
    }
    if uploads.is_empty() {
        return Ok(None);
    }
    let capacity = capacity.ok_or_else(|| {
        anyhow::anyhow!("audio request refused: the package has no audio surface")
    })?;
    if capacity.samples_per_request == 0 || capacity.samples_per_request > 480_000 {
        anyhow::bail!("audio request refused: unsupported sample capacity");
    }
    if uploads.len() != 1 {
        anyhow::bail!("this audio surface accepts exactly one segment per request");
    }
    let (data, format, message) = uploads[0];
    if format != "wav" {
        anyhow::bail!("unsupported audio format {format:?}; only wav is accepted");
    }
    let payload = data.strip_prefix("data:audio/wav;base64,").unwrap_or(data);
    let max_samples = usize::try_from(capacity.samples_per_request)
        .map_err(|_| anyhow::anyhow!("audio capacity does not fit this host"))?;
    let max_wav_bytes = max_samples
        .checked_add(capacity.sample_rate as usize)
        .and_then(|n| n.checked_mul(2))
        .and_then(|n| n.checked_add(1024))
        .ok_or_else(|| anyhow::anyhow!("audio capacity overflows"))?;
    if payload.len() > max_wav_bytes.div_ceil(3) * 4 + 16 {
        anyhow::bail!("audio upload exceeds the package's encoded size limit");
    }
    let wav = base64::engine::general_purpose::STANDARD
        .decode(payload)
        .context("audio is not valid base64")?;
    if wav.len() > max_wav_bytes {
        anyhow::bail!("audio upload exceeds the package's size limit");
    }
    Ok(Some(AudioUpload {
        inputs: ember_core::audio::preprocess_wav_with_floor(&wav, capacity, rms_floor)?,
        message,
    }))
}

/// Audio is only accepted through the message-indexed chat template. A raw id
/// array or the completions prompt has no trustworthy span position.
pub(crate) fn audio_requires_template_chat(has_audio: bool, has_raw_ids: bool, path: &str) -> bool {
    has_audio && (has_raw_ids || path == "/v1/completions")
}

/// Images carry their spans through the message-indexed chat template just as
/// audio does. A raw id array or the completions prompt has no trustworthy
/// span position, so the image would be laid out as text.
pub(crate) fn images_require_template_chat(
    has_images: bool,
    has_raw_ids: bool,
    path: &str,
) -> bool {
    has_images && (has_raw_ids || path == "/v1/completions")
}

/// The prompt vocabulary a request may carry after image expansion. The model
/// vocabulary bounds client tokens; a row-major frontend also emits internal
/// input ids above it (`image_start`, feature, newline, end), so the bound must
/// include the package's declared span. Ember has no separate
/// `input_vocabulary` field, and does not need one: every internal id it can
/// emit is one of the four declared image ids.
pub(crate) fn prepared_prompt_vocabulary(
    contracts: &crate::contract_stage::PackageContracts,
    images: &[ember_core::VisionInputs],
    base: usize,
) -> usize {
    if images.is_empty() {
        return base;
    }
    let mut bound = base;
    if let Some(token) = contracts.model.frontend.image_token {
        bound = bound.max(
            usize::try_from(token)
                .unwrap_or(usize::MAX)
                .saturating_add(1),
        );
    }
    if let Some(span) = contracts.model.frontend.image_span.as_ref() {
        for token in [
            Some(span.start_token),
            Some(span.end_token),
            span.interior_tokens.first().copied(),
        ]
        .into_iter()
        .flatten()
        {
            bound = bound.max(
                usize::try_from(token)
                    .unwrap_or(usize::MAX)
                    .saturating_add(1),
            );
        }
    }
    bound
}

/// Expand the DeepSeek V4.1 image marker into its declared row-major span.
///
/// The DSML prompt carries one atomic marker token per image. Leaving it in
/// place would send the model a single placeholder with no features; a marker
/// count or span mismatch is a named 400 rather than a prompt that quietly
/// lost an image.
pub(crate) fn expand_request_image_spans(
    ids: Vec<u32>,
    images: &[ember_core::VisionInputs],
    contracts: &crate::contract_stage::PackageContracts,
) -> Result<Vec<u32>> {
    if !images.iter().any(|image| image.row_major().is_some()) {
        return Ok(ids);
    }
    let Some(marker) = contracts.frontend.image_placeholder_token else {
        return Err(anyhow::Error::new(crate::modality::ModalityRefusal::bad(
            "unsupported_span_order",
            "the package declares a row-major image layout but no image placeholder token; \
             the rendered image cannot be expanded",
        )));
    };
    let image_token = crate::contract_stage::image_token(contracts);
    ember_core::stage::expand_image_spans(&ids, images, image_token, marker).map_err(|error| {
        anyhow::Error::new(crate::modality::ModalityRefusal::bad(
            "unsupported_span_order",
            error.to_string(),
        ))
    })
}

/// `EMBER_TRACE_IMAGE=1`: print each image's prompt span, feature rows and
/// position range for this request. The span is the run (or row-major envelope)
/// the layout associates with the image; its first and last feature tokens
/// carry the ordinals the tower publishes, and a span longer than the published
/// band reports the tail it leaves un-injected.
pub(crate) fn trace_image_layout(
    ids: &[u32],
    images: &[ember_core::VisionInputs],
    image_token: u32,
) {
    if images.is_empty() || !crate::serve_log::trace_image_enabled() {
        return;
    }
    let layout = ember_core::stage::token_layout(ids, images, image_token, 0);
    let Ok(spans) = ember_core::stage::image_spans(ids, images, image_token) else {
        serve_err!("[ image ] the rendered prompt does not match its image spans");
        return;
    };
    for (index, span) in spans.iter().enumerate() {
        let rows = &layout.features[span.start..span.end];
        let first = rows.iter().find(|f| **f >= 0).copied().unwrap_or(-1);
        let last = rows.iter().rev().find(|f| **f >= 0).copied().unwrap_or(-1);
        let skipped = rows.iter().filter(|f| **f < 0).count();
        let pos_first = &layout.positions[span.start * 3..span.start * 3 + 3];
        let pos_last = &layout.positions[(span.end - 1) * 3..(span.end - 1) * 3 + 3];
        let rows = format!("{first}..{}", last + 1);
        serve_err!(
            "[ image ] image {index} tokens {}..{} ({}) feature rows {rows} positions {pos_first:?}..{pos_last:?}{}",
            span.start,
            span.end,
            span.end - span.start,
            if skipped > 0 {
                format!(" ({skipped} unpublished tail token(s) not injected)")
            } else {
                String::new()
            }
        );
    }
}

/// A non-contract server replays a captured template and has no vision launch,
/// so an image there would be tokenised and silently ignored. Reject it before
/// any model work with a documented 422 rather than answering about a picture
/// the model never saw.
pub(crate) fn reject_images_without_contract(
    conn: &mut NetConn,
    metrics: &mut Metrics,
    contract: bool,
    images: &[ember_core::VisionInputs],
) -> bool {
    if contract || images.is_empty() {
        return false;
    }
    let message = IMAGE_CONTRACT_REQUIRED_MESSAGE;
    crate::serve_log::log_request_rejected(message);
    reply_error(
        conn,
        metrics,
        "422 Unprocessable Entity",
        message,
        "invalid_request_error",
        "contract_required",
    );
    true
}

/// Append the tokens one launch published, stopping at the package's own stop id.
///
/// A record is read after each launch and a launch publishes only its own new
/// tokens, so a repeated token is content: comparing against `out.last()` dropped
/// the second token of a legitimate `the the` and made the answer text disagree
/// with what the model generated. Returns whether a stop id was seen and how
/// many tokens this launch sampled (the stop id itself included).
#[cfg(test)]
pub(crate) fn extend_answer(out: &mut Vec<u32>, toks: &[u32], eos: &[u32]) -> (bool, usize) {
    let mut holdback = TokenHoldback::default();
    let (ended, sampled, _) =
        extend_answer_with(out, toks, eos, &mut holdback, EosPolicy::default(), 0);
    (ended, sampled)
}

/// The 422 route used for the live unsupported-image rejection: count it once,
/// then answer with the public message. Returns whether the request was rejected.
pub(crate) fn reject_unservable_images(
    conn: &mut NetConn,
    metrics: &mut Metrics,
    images: &[ember_core::VisionInputs],
    limits: VisionLimits,
    vision_graph: impl FnMut(u32) -> VisionCoverage,
) -> bool {
    let Some(message) = image_support_error(images, limits, vision_graph) else {
        return false;
    };
    crate::serve_log::log_request_rejected(message.as_str());
    reply_error(
        conn,
        metrics,
        "422 Unprocessable Entity",
        &message,
        "invalid_request_error",
        "unsupported_image",
    );
    true
}

/// The 400 route for a request whose resolved sampling settings or token budget
/// disagree with the lanes already admitted, on a package whose decode graph
/// stages one shared sampling block per launch. On every other package this is
/// never triggered: each lane's own init admission carries its settings, so mixed
/// settings stay honored per lane. Returns whether the request was rejected.
pub(crate) fn reject_mixed_settings(
    conn: &mut NetConn,
    metrics: &mut Metrics,
    protocol: WireProtocol,
    lives: &[Live],
    input: &ChatInput,
    shared: bool,
) -> bool {
    let baseline = lives.first().map(|first| (&first.sampling, first.budget));
    reject_mixed_settings_against(conn, metrics, protocol, baseline, input, shared)
}

/// The baseline-explicit form: the initial wave validates candidates before any
/// `Live` exists, so it compares against the first planned candidate with the
/// same rule.
pub(crate) fn reject_mixed_settings_against(
    conn: &mut NetConn,
    metrics: &mut Metrics,
    protocol: WireProtocol,
    baseline: Option<(&ember_core::stage::Sampling, u32)>,
    input: &ChatInput,
    shared: bool,
) -> bool {
    let Some((sampling, planned_budget)) = baseline else {
        return false;
    };
    let budget = input.budget.max(1) as u32;
    if !shared || (input.sampling.same_distribution(sampling) && budget == planned_budget) {
        return false;
    }
    let message = "this package's decode graph stages one sampling block for the whole \
                   batch, so a request may not change temperature, top-p, top-k or \
                   max_tokens while other requests are in flight; resend with the \
                   same settings or wait for the batch to drain"
        .to_string();
    crate::serve_log::log_request_rejected(message.as_str());
    reply_generation_error(
        conn,
        metrics,
        protocol,
        400,
        &message,
        "invalid_request_error",
        "unsupported_mixed_settings",
    );
    true
}

#[cfg(test)]
mod request_opt_parity_tests {
    use super::*;

    fn encode_png(w: u32, h: u32, color: png::ColorType, pixels: &[u8]) -> String {
        use base64::Engine as _;
        let mut out = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut out, w, h);
            enc.set_color(color);
            enc.set_depth(png::BitDepth::Eight);
            let mut writer = enc.write_header().expect("png header");
            writer.write_image_data(pixels).expect("png data");
        }
        format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(&out)
        )
    }

    #[test]
    fn developer_normalization_preserves_key_order_and_matches_dsml_lowering() {
        let req = serde_json::json!({
            "model": "dsv41",
            "temperature": 0.3,
            "messages": [
                {"role": "system", "content": "base rules"},
                {"role": "developer", "content": [{"type": "text", "text": "dev rules"}]},
                {"role": "user", "content": [{"type": "text", "text": "look"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]},
                {"role": "assistant", "content": "seen"}
            ],
            "tools": [{"type": "function", "function": {"name": "ping"}}],
            "response_format": {"type": "json_schema", "json_schema": {"schema": {"type": "object"}}}
        });
        let normalized = normalize_official_instruction_turns(&req).expect("normalize");
        let orig_keys: Vec<&str> = req
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        let norm_keys: Vec<&str> = normalized
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(norm_keys, orig_keys, "top-level key order must stay intact");

        let mut want = request_messages_with_layout(
            &normalized,
            "fallback",
            None,
            true,
            MessagePartLayout::OfficialDsv41,
        )
        .expect("via normalized");
        append_official_response_instruction(&mut want, &req).expect("schema");
        let got = request_messages_for_dsml(&req, "fallback", None, true).expect("direct dsml");
        assert_eq!(got.len(), want.len());
        for (a, b) in got.iter().zip(&want) {
            assert_eq!(a.role, b.role);
            assert_eq!(a.content, b.content);
        }
    }

    #[test]
    fn official_dsv41_layout_accepts_image_and_image_url_parts_in_user_and_tool_turns() {
        let req = serde_json::json!({
            "model": "dsv41",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "check screen"},
                        {"type": "image", "image_url": {"url": "data:image/png;base64,AA=="}}
                    ]
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "content": [
                        {"type": "text", "text": "captured"},
                        {"type": "image", "image_url": {"url": "data:image/png;base64,AA=="}},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
                    ]
                }
            ]
        });
        let msgs = request_messages_with_layout(
            &req,
            "fallback",
            None,
            true,
            MessagePartLayout::OfficialDsv41,
        )
        .expect("OfficialDsv41 must accept both image and image_url blocks");
        assert_eq!(msgs.len(), 2);
        assert_eq!(
            msgs[0].content,
            format!("check screen\n\n{}", ember_core::chat::image_placeholder(0))
        );
        assert_eq!(
            msgs[1].content,
            format!(
                "captured\n\n{}\n\n{}",
                ember_core::chat::image_placeholder(1),
                ember_core::chat::image_placeholder(2)
            )
        );
    }

    #[test]
    fn chat_messages_accept_assistant_reasoning_aliases_and_input_output_text_parts() {
        let req = serde_json::json!({
            "messages": [
                {
                    "role": "user",
                    "thinking": "non-assistant thinking is ignored",
                    "reasoning": 42,
                    "content": [
                        {"type": "input_text", "text": "hello"},
                        {"type": "text", "text": "world"}
                    ]
                },
                {
                    "role": "assistant",
                    "reasoning_content": null,
                    "thinking": "thought via thinking",
                    "reasoning": "ignored lower priority",
                    "content": [{"type": "output_text", "text": "answer 1"}]
                },
                {
                    "role": "assistant",
                    "reasoning": "thought via reasoning",
                    "content": ""
                },
                {
                    "role": "assistant",
                    "reasoning_content": "primary wins",
                    "thinking": "secondary",
                    "content": "answer 3"
                }
            ]
        });
        let msgs = request_messages_with_layout(
            &req,
            "fallback",
            None,
            false,
            MessagePartLayout::OfficialDsv41,
        )
        .expect("accepts reasoning aliases and input_text/output_text");
        assert_eq!(msgs.len(), 4);
        assert_eq!(msgs[0].content, "hello\n\nworld");
        assert_eq!(msgs[0].reasoning, None);
        assert_eq!(msgs[1].content, "answer 1");
        assert_eq!(msgs[1].reasoning.as_deref(), Some("thought via thinking"));
        assert_eq!(msgs[2].content, "");
        assert_eq!(msgs[2].reasoning.as_deref(), Some("thought via reasoning"));
        assert_eq!(msgs[3].reasoning.as_deref(), Some("primary wins"));

        assert!(request_audio(&req, None)
            .expect("input_text/output_text pass audio part validation")
            .is_none());

        let bad_thinking = serde_json::json!({
            "messages": [{"role": "assistant", "thinking": 123, "content": "hi"}]
        });
        let err = request_messages_with_layout(
            &bad_thinking,
            "fallback",
            None,
            true,
            MessagePartLayout::OfficialDsv41,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("thinking must be a string"),
            "{err}"
        );

        let bad_reasoning = serde_json::json!({
            "messages": [{"role": "assistant", "reasoning": ["x"], "content": "hi"}]
        });
        let err = request_messages_with_layout(
            &bad_reasoning,
            "fallback",
            None,
            true,
            MessagePartLayout::OfficialDsv41,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("reasoning must be a string"),
            "{err}"
        );
    }

    #[test]
    fn in_place_png_rgb_and_rgba_decode_matches_reference_pixels() {
        let (w, h) = (7u32, 5u32);
        let mut expected_rgb = Vec::with_capacity((w * h * 3) as usize);
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for i in 0..(w * h) {
            let r = (i * 11 % 251) as u8;
            let g = (i * 23 % 251) as u8;
            let b = (i * 37 % 251) as u8;
            expected_rgb.extend_from_slice(&[r, g, b]);
            rgba.extend_from_slice(&[r, g, b, (i * 53 % 255) as u8]);
        }
        let req = serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "images": [
                encode_png(w, h, png::ColorType::Rgb, &expected_rgb),
                encode_png(w, h, png::ColorType::Rgba, &rgba),
            ]
        });
        let decoded = request_images(&req, true, 4, false, "/v1/chat/completions").expect("decode");
        assert_eq!(decoded.len(), 2);
        assert_eq!(decoded[0], (w as usize, h as usize, expected_rgb.clone()));
        assert_eq!(decoded[1], (w as usize, h as usize, expected_rgb));
    }

    #[test]
    fn parallel_request_images_preserves_order_and_lowest_index_error_precedence() {
        let mut expected = Vec::new();
        let mut urls = Vec::new();
        for idx in 0..6u32 {
            let (w, h) = (8 + idx, 6 + idx);
            let mut rgb = Vec::with_capacity((w * h * 3) as usize);
            let mut rgba = Vec::with_capacity((w * h * 4) as usize);
            for p in 0..(w * h) {
                let r = ((p * 7 + idx * 13) & 0xff) as u8;
                let g = ((p * 11 + idx * 19) & 0xff) as u8;
                let b = ((p * 17 + idx * 23) & 0xff) as u8;
                rgb.extend_from_slice(&[r, g, b]);
                rgba.extend_from_slice(&[r, g, b, 200]);
            }
            let data_url = if idx % 2 == 0 {
                encode_png(w, h, png::ColorType::Rgb, &rgb)
            } else {
                encode_png(w, h, png::ColorType::Rgba, &rgba)
            };
            expected.push((w as usize, h as usize, rgb));
            urls.push(serde_json::Value::String(data_url));
        }
        let req = serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "images": urls,
        });
        let got = request_images(&req, true, 8, false, "/v1/chat/completions").expect("decode");
        assert_eq!(got, expected);

        // Lowest-index error wins deterministically across parallel workers:
        // index 1 has a remote URL refusal, index 3 has invalid base64.
        let bad_req = serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "images": [
                urls[0],
                "https://example.com/blocked.png",
                urls[2],
                "data:image/png;base64,!!!not-valid-base64!!!",
            ],
        });
        for _ in 0..8 {
            let err = request_images(&bad_req, true, 8, false, "/v1/chat/completions")
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("remote URLs are not fetched"),
                "expected index-1 error, got: {err}"
            );
        }
    }

    #[test]
    fn cache_salt_validation_header_combine_and_protocol_carry() {
        use crate::prefix_cache::CacheSalt;
        use crate::serve::completion::completion_plan;
        use crate::serve::responses::{messages_plan_stamped, responses_parse_and_build_chat};
        use crate::serve::tests::replay_tokenizer;

        // 1. type_errors + parse_cache_salt_json validation.
        assert!(type_errors(&serde_json::json!({"cache_salt": "tenant-1"})).is_empty());
        assert!(type_errors(&serde_json::json!({"cache_salt": ""})).is_empty());
        assert!(type_errors(&serde_json::json!({"cache_salt": null})).is_empty());
        for bad in [
            serde_json::json!({"cache_salt": 123}),
            serde_json::json!({"cache_salt": true}),
            serde_json::json!({"cache_salt": ["a"]}),
            serde_json::json!({"cache_salt": {"k": "v"}}),
        ] {
            let errs = type_errors(&bad);
            assert!(
                errs.iter().any(|e| e == "cache_salt must be a string"),
                "expected cache_salt type error, got {errs:?}"
            );
            assert!(parse_cache_salt_json(&bad).is_err());
        }
        assert_eq!(parse_cache_salt_json(&serde_json::json!({})).unwrap(), None);
        assert_eq!(
            parse_cache_salt_json(&serde_json::json!({"cache_salt": null})).unwrap(),
            None
        );
        assert_eq!(
            parse_cache_salt_json(&serde_json::json!({"cache_salt": ""})).unwrap(),
            None
        );
        let salt_a = CacheSalt::from_raw("tenant-a").unwrap();
        assert_eq!(
            parse_cache_salt_json(&serde_json::json!({"cache_salt": "tenant-a"})).unwrap(),
            Some(salt_a)
        );

        // 2. Header parsing and apply_header_cache_salt combination.
        assert_eq!(
            parse_cache_salt_header(
                "POST /v1/chat/completions HTTP/1.1\r\nX-Ember-Cache-Salt: tenant-a\r\n"
            ),
            Some(salt_a)
        );
        assert_eq!(
            parse_cache_salt_header(
                "POST /v1/chat/completions HTTP/1.1\r\nX-Ember-Cache-Salt:   \r\n"
            ),
            None
        );
        let mut carried = serde_json::json!({"messages": []});
        carry_cache_salt(&serde_json::json!({"cache_salt": "tenant-a"}), &mut carried);
        assert_eq!(carried["cache_salt"], "tenant-a");

        // 3. Protocol plan routes (/v1/completions, /v1/messages, /v1/responses) carry valid
        //    cache_salt and reject non-string cache_salt with 400.
        let (tok, _) = replay_tokenizer();
        let stamp = crate::serve::RequestStamp::now();

        let comp_ok = completion_plan(
            &tok,
            &serde_json::json!({"prompt": "hi", "max_tokens": 4, "cache_salt": "tenant-a"}),
        )
        .expect("valid completion cache_salt");
        assert_eq!(comp_ok.body["cache_salt"], "tenant-a");
        assert!(completion_plan(
            &tok,
            &serde_json::json!({"prompt": "hi", "max_tokens": 4, "cache_salt": 42}),
        )
        .is_err());

        let (msg_body, _) = messages_plan_stamped(
            &serde_json::json!({
                "model": "test",
                "max_tokens": 8,
                "messages": [{"role": "user", "content": "hi"}],
                "cache_salt": "tenant-a"
            }),
            &stamp,
            false,
        )
        .expect("valid messages cache_salt");
        assert_eq!(msg_body["cache_salt"], "tenant-a");
        assert!(messages_plan_stamped(
            &serde_json::json!({
                "model": "test",
                "max_tokens": 8,
                "messages": [{"role": "user", "content": "hi"}],
                "cache_salt": 42
            }),
            &stamp,
            false,
        )
        .is_err());

        let (resp_body, _) = responses_parse_and_build_chat(
            &serde_json::json!({
                "model": "test",
                "input": "hi",
                "cache_salt": "tenant-a"
            }),
            &stamp,
        )
        .expect("valid responses cache_salt");
        assert_eq!(resp_body["cache_salt"], "tenant-a");
        assert!(responses_parse_and_build_chat(
            &serde_json::json!({
                "model": "test",
                "input": "hi",
                "cache_salt": 42
            }),
            &stamp,
        )
        .is_err());
    }
}
