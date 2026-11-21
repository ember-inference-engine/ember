//! Pure assembly of the OpenAI logprobs object from a decode transcript.
//!
//! PR owns the request parser and the package-table mapping. This module is
//! the pure half behind it: it takes the token ids and per-step chosen-token
//! logprobs a decode loop already has, plus the stored alternatives, and builds
//! the exact `choices[].logprobs` object. It does not touch a socket, a CUDA
//! context, or `serve.rs`.
//!
//! The shape is the reference chat shape: a content entry carries `token`,
//! `logprob`, `bytes` and `top_logprobs`; each alternative carries `token`,
//! `logprob` and `bytes` too. Token text is the UTF-8-lossy rendering of the
//! tokenizer's bytes, so a byte-fallback piece is still representable; the
//! `bytes` array is authoritative on both the chosen entry and its alternatives.
//!
//! Alternatives are **sorted by this assembler**, not trusted from the caller:
//! decreasing logprob, ties by increasing token id, with `-0.0` normalised to
//! `+0.0` before comparison. That is not a local convention: it is
//! [`ember_core::tiebreak`], the one rule the sampler's selection, top-k/top-p
//! filtering and this wire order share.
//! The sort is total over finite f32 values, so the same input always produces
//! the same bytes. A caller that already has the package's ranked list gets the
//! same order; a caller with an unordered or duplicated list gets a
//! deterministic result or a typed error, never a plausible-looking partial
//! object.

use serde_json::{json, Value};
use std::collections::HashSet;

/// Protocol maximum from the shared request contract (`ember_core`); the wire
/// assembler must not declare a second bound that can drift from the parser.
pub use ember_core::logprobs::MAX_TOP_LOGPROBS;

/// A validated logprob request: how many alternatives each content entry wants.
/// `None` from [`validate_request`] means the request asked for no logprobs, so
/// the caller leaves the field absent instead of emitting an empty object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WireRequest {
    pub top: usize,
}

/// A typed refusal. The caller maps these to an HTTP status; this module does
/// not invent status lines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WireError {
    /// `top_logprobs` outside `0..=20` (protocol range).
    TopOutOfRange(i64),
    /// `top_logprobs` set while `logprobs` is not true.
    TopWithoutLogprobs,
    /// `logprobs: true` on a package that declares no logprob buffers.
    LogprobsUnavailable,
    /// The request asks for more alternatives than the package stored.
    TopExceedsPackage { max: usize },
    /// `assemble_content` was called with a request outside the protocol range.
    UnsupportedTop(usize),
    /// A natural top-K request carried no alternative list at all.
    MissingAlternatives { top: usize },
    /// The three transcript arrays are not index-aligned.
    TranscriptLength {
        token_ids: usize,
        chosen_logprobs: usize,
        top_logprobs: usize,
    },
    /// A chosen-token logprob is NaN or ±Inf.
    NonFiniteChosen(usize),
    /// An alternative logprob is NaN or ±Inf.
    NonFiniteAlternative { position: usize, token: u32 },
    /// One position stores the same alternative token twice.
    DuplicateAlternative { position: usize, token: u32 },
    /// The tokenizer has no bytes for a token id.
    UnknownToken(u32),
}

impl std::fmt::Display for WireError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TopOutOfRange(value) => write!(
                f,
                "top_logprobs must be an integer from 0 through {MAX_TOP_LOGPROBS}, got {value}"
            ),
            Self::TopWithoutLogprobs => f.write_str("top_logprobs requires logprobs: true"),
            Self::LogprobsUnavailable => {
                f.write_str("logprobs are not available in this model package")
            }
            Self::TopExceedsPackage { max } => {
                write!(f, "top_logprobs exceeds this package's maximum of {max}")
            }
            Self::UnsupportedTop(value) => write!(
                f,
                "logprob assembly cannot return {value} alternatives (maximum {MAX_TOP_LOGPROBS})"
            ),
            Self::MissingAlternatives { top } => write!(
                f,
                "logprob transcript asks for {top} alternatives but carries no stored list"
            ),
            Self::TranscriptLength {
                token_ids,
                chosen_logprobs,
                top_logprobs,
            } => write!(
                f,
                "logprob transcript is not aligned: {token_ids} token ids, \
                 {chosen_logprobs} chosen logprobs, {top_logprobs} alternative lists"
            ),
            Self::NonFiniteChosen(position) => {
                write!(f, "generation logprob at position {position} is not finite")
            }
            Self::NonFiniteAlternative { position, token } => write!(
                f,
                "generation logprob alternative {token} at position {position} is not finite"
            ),
            Self::DuplicateAlternative { position, token } => write!(
                f,
                "generation logprob position {position} lists alternative token {token} twice"
            ),
            Self::UnknownToken(token) => {
                write!(f, "logprob token {token} has no tokenizer bytes")
            }
        }
    }
}

impl std::error::Error for WireError {}

/// Validate the subset of the request contract the assembler depends on.
///
/// * `logprobs` is the request's boolean when present and non-null.
/// * `top_logprobs` is the raw integer when present and non-null.
/// * `package_top` is the package's stored `K` (0 when it declares no logprob
///   buffers.
///
/// The order follows PR: protocol range first, then the "top requires
/// logprobs" rule, then the package capability. A neutral `false`/`0` pair is
/// "no logprobs"; a present `top_logprobs: 0` with `logprobs: true` is a real
/// request whose entries have no alternatives.
pub fn validate_request(
    logprobs: Option<bool>,
    top_logprobs: Option<i64>,
    package_top: usize,
) -> Result<Option<WireRequest>, WireError> {
    let Some(top) = top_logprobs else {
        return if logprobs == Some(true) {
            if package_top == 0 {
                Err(WireError::LogprobsUnavailable)
            } else {
                Ok(Some(WireRequest { top: 0 }))
            }
        } else {
            Ok(None)
        };
    };
    if !(0..=MAX_TOP_LOGPROBS as i64).contains(&top) {
        return Err(WireError::TopOutOfRange(top));
    }
    if top > 0 && logprobs != Some(true) {
        return Err(WireError::TopWithoutLogprobs);
    }
    if logprobs != Some(true) {
        return Ok(None);
    }
    if package_top == 0 {
        return Err(WireError::LogprobsUnavailable);
    }
    let top = top as usize;
    if top > package_top {
        return Err(WireError::TopExceedsPackage { max: package_top });
    }
    Ok(Some(WireRequest { top }))
}

fn token_text(
    id: u32,
    bytes_of: &dyn Fn(u32) -> Option<Vec<u8>>,
) -> Result<(String, Vec<u8>), WireError> {
    let bytes = bytes_of(id).ok_or(WireError::UnknownToken(id))?;
    Ok((String::from_utf8_lossy(&bytes).into_owned(), bytes))
}

fn ranked_alternatives(
    position: usize,
    top: &[(u32, f32)],
    bytes_of: &dyn Fn(u32) -> Option<Vec<u8>>,
) -> Result<Vec<(String, f32, Vec<u8>)>, WireError> {
    let mut seen = HashSet::with_capacity(top.len());
    let mut alternatives = Vec::with_capacity(top.len());
    for &(token, logprob) in top {
        if !logprob.is_finite() {
            return Err(WireError::NonFiniteAlternative { position, token });
        }
        if !seen.insert(token) {
            return Err(WireError::DuplicateAlternative { position, token });
        }
        let (text, bytes) = token_text(token, bytes_of)?;
        // Rank by the token id, not by its rendered text: two ids can render to
        // the same text, and the one tie rule is the lower id
        // (`ember_core::tiebreak`).
        alternatives.push((
            token,
            text,
            bytes,
            ember_core::tiebreak::normalize_zero(logprob),
        ));
    }
    alternatives.sort_by(|a, b| ember_core::tiebreak::compare_ranked((a.0, a.3), (b.0, b.3)));
    Ok(alternatives
        .into_iter()
        .map(|(_, text, bytes, logprob)| (text, logprob, bytes))
        .collect())
}

/// Build `{"content":[...]}` from one decode transcript.
///
/// `token_ids`, `chosen_logprobs` and `top_logprobs` are index-aligned: entry
/// `i` is the token the decode published at step `i`, its raw f32 logprob, and
/// the alternatives stored for that step. The alternatives are sorted and
/// truncated to `request.top` here; a short list is returned as-is (a vocabulary
/// smaller than K is legal), not padded.
///
/// The chosen token is a separate field and is **not** forced into the
/// alternatives. An alternative with the same id as the chosen token is allowed
/// and stays where its value ranks it.
pub fn assemble_content(
    token_ids: &[u32],
    chosen_logprobs: &[f32],
    top_logprobs: &[Vec<(u32, f32)>],
    request: &WireRequest,
    bytes_of: &dyn Fn(u32) -> Option<Vec<u8>>,
) -> Result<Value, WireError> {
    if request.top > MAX_TOP_LOGPROBS {
        return Err(WireError::UnsupportedTop(request.top));
    }
    // A chosen-only decode may carry no alternative lists at all; an empty
    // slice means "no alternatives for any step". A natural top-K request with
    // tokens but no stored lists is a stale read, not an all-empty alternative
    // set, and must fail instead of returning a plausible-looking object.
    if request.top > 0 && !token_ids.is_empty() && top_logprobs.is_empty() {
        return Err(WireError::MissingAlternatives { top: request.top });
    }
    if token_ids.len() != chosen_logprobs.len()
        || (!top_logprobs.is_empty() && token_ids.len() != top_logprobs.len())
    {
        return Err(WireError::TranscriptLength {
            token_ids: token_ids.len(),
            chosen_logprobs: chosen_logprobs.len(),
            top_logprobs: top_logprobs.len(),
        });
    }
    let mut content = Vec::with_capacity(token_ids.len());
    for (position, (&token, &logprob)) in token_ids.iter().zip(chosen_logprobs).enumerate() {
        let alternatives = top_logprobs.get(position).map_or(&[][..], Vec::as_slice);
        if !logprob.is_finite() {
            return Err(WireError::NonFiniteChosen(position));
        }
        let (text, bytes) = token_text(token, bytes_of)?;
        let ranked = ranked_alternatives(position, alternatives, bytes_of)?;
        let top: Vec<Value> = ranked
            .iter()
            .take(request.top)
            .map(|(token, logprob, bytes)| {
                json!({"token": token, "logprob": logprob, "bytes": bytes})
            })
            .collect();
        content.push(json!({
            "token": text,
            // The chosen value is reported as stored; only the ranking key
            // normalises signed zero (`_sort_key`/`_sort_pair` in the
            // reference), not the chosen token's own value.
            "logprob": logprob,
            "bytes": bytes,
            "top_logprobs": top,
        }));
    }
    Ok(json!({ "content": content }))
}

/// The absent/empty-aware form: `None` means the request did not ask for
/// logprobs, so no object is emitted; `Some(request)` with no tokens yields
/// `{"content":[]}`.
pub fn assemble_logprobs(
    token_ids: &[u32],
    chosen_logprobs: &[f32],
    top_logprobs: &[Vec<(u32, f32)>],
    request: Option<&WireRequest>,
    bytes_of: &dyn Fn(u32) -> Option<Vec<u8>>,
) -> Result<Option<Value>, WireError> {
    match request {
        None => Ok(None),
        Some(request) => {
            assemble_content(token_ids, chosen_logprobs, top_logprobs, request, bytes_of).map(Some)
        }
    }
}

/// The streaming delta shape: the frame a caller writes for one token-aligned
/// SSE chunk. The `logprobs` object is the same one the non-streaming response
/// uses; `delta.content` is the chunk's published text. `None` means the request
/// did not ask for logprobs, so the caller emits its normal delta without a
/// `logprobs` key (the absent case).
pub fn assemble_stream_delta(
    delta_content: &str,
    token_ids: &[u32],
    chosen_logprobs: &[f32],
    top_logprobs: &[Vec<(u32, f32)>],
    request: Option<&WireRequest>,
    bytes_of: &dyn Fn(u32) -> Option<Vec<u8>>,
) -> Result<Option<Value>, WireError> {
    let Some(logprobs) =
        assemble_logprobs(token_ids, chosen_logprobs, top_logprobs, request, bytes_of)?
    else {
        return Ok(None);
    };
    Ok(Some(json!({
        "choices": [{
            "index": 0,
            "delta": {"content": delta_content},
            "logprobs": logprobs,
        }]
    })))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ember_core::logprobs::{chat_content, ResponseOptions, TokenLogprob};

    fn bytes_of(id: u32) -> Option<Vec<u8>> {
        match id {
            10 => Some(b" red".to_vec()),
            11 => Some(b"Red".to_vec()),
            12 => Some(b"!".to_vec()),
            13 => Some(b"?".to_vec()),
            _ => None,
        }
    }

    fn json_string(value: &Value) -> String {
        serde_json::to_string(value).unwrap()
    }

    // PR "Non-stream reply" clause: choices[0].logprobs is
    // {"content":[{token, logprob, bytes, top_logprobs}]}.
    #[test]
    fn one_token_is_byte_exact() {
        let value = assemble_content(
            &[10],
            &[-0.5],
            &[vec![(11, -1.0), (12, -2.0)]],
            &WireRequest { top: 2 },
            &bytes_of,
        )
        .unwrap();
        assert_eq!(
            json_string(&value),
            r#"{"content":[{"token":" red","logprob":-0.5,"bytes":[32,114,101,100],"top_logprobs":[{"token":"Red","logprob":-1.0,"bytes":[82,101,100]},{"token":"!","logprob":-2.0,"bytes":[33]}]}]}"#
        );
    }

    // PR "Request controls" clause: an absent request is absent, and an
    // empty transcript is an empty content array, not a partial object.
    #[test]
    fn absent_and_empty_are_distinct_and_byte_exact() {
        assert_eq!(
            assemble_logprobs(&[], &[], &[], None, &bytes_of).unwrap(),
            None
        );
        let value = assemble_logprobs(&[], &[], &[], Some(&WireRequest { top: 20 }), &bytes_of)
            .unwrap()
            .unwrap();
        assert_eq!(json_string(&value), r#"{"content":[]}"#);
    }

    // T16: the wire assembler and the shared core mapper must produce the same
    // alternative shape, including the authoritative `bytes` on each
    // alternative. A regression that drops bytes here would otherwise pass the
    // byte-exact tests because those tests were pinned to the wrong shape.
    #[test]
    fn wire_alternatives_match_the_shared_chat_shape() {
        let wire = assemble_content(
            &[10],
            &[-0.5],
            &[vec![(11, -1.0), (12, -2.0)]],
            &WireRequest { top: 2 },
            &bytes_of,
        )
        .unwrap();
        let shared = chat_content(
            &[TokenLogprob {
                token: 10,
                logprob: -0.5,
                top: vec![(11, -1.0), (12, -2.0)],
            }],
            ResponseOptions {
                top: 2,
                token_ids: false,
                selection: false,
            },
            &bytes_of,
        )
        .unwrap();
        assert_eq!(wire, shared);
        assert_eq!(
            wire["content"][0]["top_logprobs"][0]["bytes"],
            serde_json::json!([82, 101, 100]),
            "an alternative carries its own bytes"
        );
    }

    // A natural top-K request with tokens but no stored lists is a stale read,
    // not an implicit all-empty alternative set. Chosen-only remains valid.
    #[test]
    fn a_natural_top_request_without_stored_lists_is_refused() {
        assert_eq!(
            assemble_content(&[10], &[-0.5], &[], &WireRequest { top: 1 }, &bytes_of),
            Err(WireError::MissingAlternatives { top: 1 })
        );
        assert!(assemble_content(&[10], &[-0.5], &[], &WireRequest { top: 0 }, &bytes_of).is_ok());
    }

    // T16: top_logprobs ordering and tie-breaking are deterministic. The input
    // here is deliberately unsorted and has a 1.0 tie between ids 11 and 12.
    // Expected order: logprob descending, then token id ascending.
    #[test]
    fn alternatives_are_sorted_with_a_stated_tie_break() {
        let value = assemble_content(
            &[10],
            &[-0.5],
            &[vec![(12, -1.0), (11, -1.0), (13, -2.0)]],
            &WireRequest { top: 3 },
            &bytes_of,
        )
        .unwrap();
        assert_eq!(
            json_string(&value),
            r#"{"content":[{"token":" red","logprob":-0.5,"bytes":[32,114,101,100],"top_logprobs":[{"token":"Red","logprob":-1.0,"bytes":[82,101,100]},{"token":"!","logprob":-1.0,"bytes":[33]},{"token":"?","logprob":-2.0,"bytes":[63]}]}]}"#
        );

        let value = assemble_content(
            &[10],
            &[-0.5],
            &[vec![(12, -0.0), (11, 0.0)]],
            &WireRequest { top: 2 },
            &bytes_of,
        )
        .unwrap();
        assert_eq!(
            value["content"][0]["top_logprobs"][0]["token"], "Red",
            "signed zero ties by token id"
        );
    }

    // T16: the stated order is a total order, so a caller's list order (row,
    // batch slot, hash iteration, an unstable upstream sort) cannot leak in.
    // One exact tie, every permutation: identical bytes and identical order.
    #[test]
    fn an_exact_tie_is_permutation_independent() {
        // ids 12, 11, 13 with a 0.0 winner and a -1.0 tie between 11 and 13.
        let alternatives = [(13, -1.0f32), (11, -1.0), (12, 0.0)];
        let want = ["!", "Red", "?"];
        let mut first: Option<String> = None;
        for shift in 0..alternatives.len() {
            let mut rotated = alternatives;
            rotated.rotate_left(shift);
            let value = assemble_content(
                &[10],
                &[-0.5],
                &[rotated.to_vec()],
                &WireRequest { top: 3 },
                &bytes_of,
            )
            .unwrap();
            let got: Vec<String> = value["content"][0]["top_logprobs"]
                .as_array()
                .unwrap()
                .iter()
                .map(|entry| entry["token"].as_str().unwrap().to_string())
                .collect();
            assert_eq!(got, want, "rotation {shift} ranked wrongly");
            let rendered = json_string(&value);
            match &first {
                None => first = Some(rendered),
                Some(expected) => assert_eq!(&rendered, expected, "rotation {shift}"),
            }
        }
    }

    // The sampling rule and the reporting rule are one rule. On a synthetic
    // exact tie the greedy selector and the first reported alternative are the
    // same token id; neither path can pick a different tied id.
    #[test]
    fn sampling_and_reporting_share_the_same_tie_break() {
        // Logits for ids 0..=13: ids 11, 12 and 13 are exactly tied on top.
        let mut logits = vec![-2.0f32; 14];
        for id in [11usize, 12, 13] {
            logits[id] = -1.0;
        }
        let selected = ember_core::tiebreak::argmax(&logits).unwrap();
        assert_eq!(selected, 11, "greedy picks the lowest tied id");
        // The same values as reporting candidates, deliberately unordered.
        let alternatives = [(13u32, -1.0f32), (12, -1.0), (11, -1.0)];
        let value = assemble_content(
            &[10],
            &[-0.5],
            &[alternatives.to_vec()],
            &WireRequest { top: 3 },
            &bytes_of,
        )
        .unwrap();
        let reported: Vec<u32> = value["content"][0]["top_logprobs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|entry| match entry["token"].as_str().unwrap() {
                "Red" => 11,
                "!" => 12,
                "?" => 13,
                other => panic!("unexpected token text {other}"),
            })
            .collect();
        assert_eq!(
            reported,
            vec![11, 12, 13],
            "reporting emits the tied ids in id order"
        );
        assert_eq!(
            reported[0], selected,
            "the same tie has the same winner in sampling and reporting"
        );
    }

    // T16: a request for fewer alternatives truncates after ranking; a request
    // for zero returns an empty list, not the chosen token forced in.
    #[test]
    fn truncation_and_top_zero_are_exact() {
        let value = assemble_content(
            &[10],
            &[-0.5],
            &[vec![(12, -2.0), (11, -1.0)]],
            &WireRequest { top: 1 },
            &bytes_of,
        )
        .unwrap();
        assert_eq!(
            json_string(&value),
            r#"{"content":[{"token":" red","logprob":-0.5,"bytes":[32,114,101,100],"top_logprobs":[{"token":"Red","logprob":-1.0,"bytes":[82,101,100]}]}]}"#
        );

        let value = assemble_content(
            &[10],
            &[-0.5],
            &[vec![(11, -1.0)]],
            &WireRequest { top: 0 },
            &bytes_of,
        )
        .unwrap();
        assert_eq!(
            json_string(&value),
            r#"{"content":[{"token":" red","logprob":-0.5,"bytes":[32,114,101,100],"top_logprobs":[]}]}"#
        );
    }

    // PR "Request controls" clause: out-of-range, top without logprobs and
    // an unsupported package are typed refusals, not a null or partial object.
    #[test]
    fn unsupported_request_shapes_are_typed_errors() {
        assert_eq!(
            validate_request(Some(true), Some(-1), 20),
            Err(WireError::TopOutOfRange(-1))
        );
        assert_eq!(
            validate_request(Some(true), Some(21), 20),
            Err(WireError::TopOutOfRange(21))
        );
        assert_eq!(
            validate_request(Some(false), Some(1), 20),
            Err(WireError::TopWithoutLogprobs)
        );
        assert_eq!(
            validate_request(None, Some(1), 20),
            Err(WireError::TopWithoutLogprobs)
        );
        assert_eq!(
            validate_request(Some(true), None, 0),
            Err(WireError::LogprobsUnavailable)
        );
        assert_eq!(
            validate_request(Some(true), Some(5), 4),
            Err(WireError::TopExceedsPackage { max: 4 })
        );
        assert_eq!(
            validate_request(Some(false), Some(0), 20),
            Ok(None),
            "false/0 is the neutral no-logprobs pair"
        );
        assert_eq!(
            validate_request(Some(true), None, 20),
            Ok(Some(WireRequest { top: 0 }))
        );
        assert_eq!(
            validate_request(Some(true), Some(20), 20),
            Ok(Some(WireRequest { top: 20 }))
        );
        assert_eq!(
            assemble_content(
                &[10],
                &[-0.5],
                &[vec![]],
                &WireRequest { top: 21 },
                &bytes_of
            ),
            Err(WireError::UnsupportedTop(21))
        );
    }

    // T16: finite-value enforcement. NaN and both infinities are refused at the
    // boundary, chosen and alternative alike.
    #[test]
    fn non_finite_values_are_refused() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(matches!(
                assemble_content(&[10], &[bad], &[vec![]], &WireRequest { top: 0 }, &bytes_of),
                Err(WireError::NonFiniteChosen(0))
            ));
            assert!(matches!(
                assemble_content(
                    &[10],
                    &[-0.5],
                    &[vec![(11, bad)]],
                    &WireRequest { top: 1 },
                    &bytes_of
                ),
                Err(WireError::NonFiniteAlternative {
                    position: 0,
                    token: 11
                })
            ));
        }
    }

    // T16: a chosen-only decode needs no alternative lists; an empty slice is
    // "no alternatives for any step" and still produces one entry per token.
    #[test]
    fn chosen_only_transcripts_are_supported() {
        let value = assemble_content(
            &[10, 11],
            &[-0.5, -0.25],
            &[],
            &WireRequest { top: 0 },
            &bytes_of,
        )
        .unwrap();
        assert_eq!(
            json_string(&value),
            r#"{"content":[{"token":" red","logprob":-0.5,"bytes":[32,114,101,100],"top_logprobs":[]},{"token":"Red","logprob":-0.25,"bytes":[82,101,100],"top_logprobs":[]}]}"#
        );
    }

    // T16: the three transcript arrays are one transcript; a mismatch is a
    // typed error rather than a shorter/partial object.
    #[test]
    fn misaligned_transcripts_are_refused() {
        let error = assemble_content(
            &[10, 11],
            &[-0.5],
            &[vec![], vec![]],
            &WireRequest { top: 0 },
            &bytes_of,
        )
        .unwrap_err();
        assert_eq!(
            error,
            WireError::TranscriptLength {
                token_ids: 2,
                chosen_logprobs: 1,
                top_logprobs: 2
            }
        );
    }

    #[test]
    fn duplicate_and_unknown_alternatives_are_refused() {
        assert!(matches!(
            assemble_content(
                &[10],
                &[-0.5],
                &[vec![(11, -1.0), (11, -2.0)]],
                &WireRequest { top: 2 },
                &bytes_of
            ),
            Err(WireError::DuplicateAlternative {
                position: 0,
                token: 11
            })
        ));
        assert_eq!(
            assemble_content(
                &[99],
                &[-0.5],
                &[vec![]],
                &WireRequest { top: 0 },
                &bytes_of
            ),
            Err(WireError::UnknownToken(99))
        );
    }

    // PR "SSE chunk" clause: a delta carries the same logprobs object,
    // aligned to the tokens that delta published.
    #[test]
    fn streaming_delta_is_byte_exact() {
        let value = assemble_stream_delta(
            " red",
            &[10],
            &[-0.5],
            &[vec![(11, -1.0)]],
            Some(&WireRequest { top: 1 }),
            &bytes_of,
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            json_string(&value),
            r#"{"choices":[{"index":0,"delta":{"content":" red"},"logprobs":{"content":[{"token":" red","logprob":-0.5,"bytes":[32,114,101,100],"top_logprobs":[{"token":"Red","logprob":-1.0,"bytes":[82,101,100]}]}]}}]}"#
        );
    }

    // PR "SSE chunk" clause, empty/finished case: a finished chunk with no
    // tokens releases no entries and does not invent one; an absent request has
    // no logprobs key at all.
    #[test]
    fn empty_and_absent_stream_deltas_are_byte_exact() {
        let value =
            assemble_stream_delta("", &[], &[], &[], Some(&WireRequest { top: 20 }), &bytes_of)
                .unwrap()
                .unwrap();
        assert_eq!(
            json_string(&value),
            r#"{"choices":[{"index":0,"delta":{"content":""},"logprobs":{"content":[]}}]}"#
        );

        assert_eq!(
            assemble_stream_delta("", &[], &[], &[], None, &bytes_of).unwrap(),
            None
        );
    }

    // T16: fixture-shaped round trip. No stored device logprob transcript exists
    // in the repo (fixtures/ carries request frames and decrypted graphs, not a
    // decode logprob table), so this is the same shape a transcript fixture
    // would have: parse it, assemble, and reparsing the output yields identical
    // bytes.
    #[test]
    fn a_transcript_round_trips_to_identical_bytes() {
        let transcript = r#"{
            "token_ids": [10, 11],
            "chosen_logprobs": [-0.5, -0.25],
            "top_logprobs": [[[12, -2.0], [11, -1.0]], [[10, -1.5]]]
        }"#;
        let parsed: Value = serde_json::from_str(transcript).unwrap();
        let token_ids: Vec<u32> = parsed["token_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let chosen: Vec<f32> = parsed["chosen_logprobs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        let top: Vec<Vec<(u32, f32)>> = parsed["top_logprobs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                row.as_array()
                    .unwrap()
                    .iter()
                    .map(|pair| {
                        let pair = pair.as_array().unwrap();
                        (
                            pair[0].as_u64().unwrap() as u32,
                            pair[1].as_f64().unwrap() as f32,
                        )
                    })
                    .collect()
            })
            .collect();
        let value = assemble_content(
            &token_ids,
            &chosen,
            &top,
            &WireRequest { top: 2 },
            &bytes_of,
        )
        .unwrap();
        let first = json_string(&value);
        let reparsed: Value = serde_json::from_str(&first).unwrap();
        assert_eq!(json_string(&reparsed), first);
        assert_eq!(
            first,
            r#"{"content":[{"token":" red","logprob":-0.5,"bytes":[32,114,101,100],"top_logprobs":[{"token":"Red","logprob":-1.0,"bytes":[82,101,100]},{"token":"!","logprob":-2.0,"bytes":[33]}]},{"token":"Red","logprob":-0.25,"bytes":[82,101,100],"top_logprobs":[{"token":" red","logprob":-1.5,"bytes":[32,114,101,100]}]}]}"#
        );
    }
}
