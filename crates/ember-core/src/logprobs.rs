//! Generation logprobs: decoding the package's declared raw-distribution output.
//!
//! A package that supports generation logprobs declares two scheduler buffers —
//! `completion_logprobs: int32[2, lanes, positions, 2+2K]` (the frame table;
//! eight positions for ABI-4/ABI-5, the ABI-6 completion capacity otherwise) and
//! `logprob_requested: int32[lanes]` (the host gate) — and its sampling graphs
//! carry the four-launch reduction that fills the table for gated lanes
//! (`docs/41-logprobs-feasibility.md`, `docs/56-logprobs-implementation.md`).
//!
//! Everything in this module is pure and CPU-testable. It mirrors the reference
//! implementation exactly, because the numbers are a contract:
//!
//! * geometry — `helios/src/execution/manifest.rs::max_top_logprobs` decides
//!   whether a package's two (or four) buffers form a valid logprob capability
//!   and derives `K = fields/2 - 1` (capped at 20);
//! * frame decode — `helios/src/execution/transport.rs::decode_logprobs` reads
//!   one frame's `[lanes][8][fields]` int32 words, checks the chosen id against
//!   the completion record, rejects NaN and unordered alternatives, and stops
//!   an alternative list at the first `-1` id;
//! * values — `ignition/components/logprobs.py::_finish` writes
//!   `FP32(logit[token]) − logsumexp(FP32(logits))` as raw f32 bits in int32
//!   words. **No log-softmax remains for ember to do** on the serving path: the
//!   reduction ran on the device before the readback. The full-vocab
//!   recomputation exists only in the acceptance harness, as a check.
//!
//! Word order in one `(slot, position)` row: word 0 is the chosen token id,
//! word 1 the chosen logprob's f32 bit pattern, and words `2+2i` / `3+2i` the
//! i-th alternative's id and logprob bits. Alternatives are ordered by
//! decreasing logprob, ties by increasing id, and `-0.0` ties with `+0.0` (the
//! reduction's sort key normalises signed zero). The chosen token is *not*
//! necessarily among the alternatives.

use crate::error::{Error, Result};
use crate::plan::BufferBinding;
use serde::Serialize;
use serde_json::{json, Value};

/// Alternatives the export can carry. Fixed by the reference
/// (`MAX_TOP_LOGPROBS` in `helios/src/execution/manifest.rs`).
pub const MAX_TOP_LOGPROBS: usize = 20;
/// Default positions one submission can emit per lane: the ABI-4/ABI-5
/// implicit width. An ABI-6 package uses its completion record's token
/// capacity instead (`LogprobGeometry::positions`).
pub const MAX_OUTPUT_TOKENS: usize = 8;
/// Words per `(id, logprob)` pair.
pub const LOGPROB_PAIR_FIELDS: usize = 2;
/// Explicit token-id selections a widened export can carry (`logprob_token_ids`).
/// No package ember owns today declares those buffers, so the widest natural
/// table is `2 + 2·MAX_TOP_LOGPROBS = 42` fields.
pub const MAX_LOGPROB_TOKEN_IDS: usize = 128;
/// The widest frame row the format can carry: `2 + 2·128`.
pub const LOGPROB_FIELDS: usize = LOGPROB_PAIR_FIELDS * (1 + MAX_LOGPROB_TOKEN_IDS);

/// The geometry of a package's generation-logprob buffers, derived from the
/// plan's scheduler table exactly as the reference derives it.
///
/// `frames` is 2 on every package that declares the buffers: the completion
/// tables are double-buffered and the readback picks the live frame.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LogprobGeometry {
    pub frames: usize,
    pub lanes: usize,
    pub positions: usize,
    pub fields: usize,
    /// Alternatives actually stored per position: `fields/2 - 1`, capped at 20.
    pub top_k: usize,
    /// The package carries `logprob_token_ids`/`logprob_token_id_counts`, so
    /// requests may ask for explicit id selections instead of the natural top-K.
    pub selection_ids: bool,
}

impl LogprobGeometry {
    /// Parse the capability out of a plan's scheduler buffers.
    ///
    /// * `Ok(None)` — the package declares no logprob buffers: the feature is
    ///   absent, requests for it are refused, nothing is malformed.
    /// * `Err` — the buffers are present but do not form the layout the
    ///   reference accepts; the reference runtime would reject the package, so
    ///   ember must not serve logprobs from it either.
    ///
    /// Validation mirrors `max_top_logprobs` in `helios/src/execution/manifest.rs`:
    /// `completion_logprobs` must be `int32[2, lanes, 8, fields]` with `fields`
    /// even, at least 4, at most 42 (or 258 when the selection buffers exist),
    /// and `logprob_requested` must be `int32[lanes]` for the same lane count.
    pub fn from_buffers(buffers: &[BufferBinding]) -> Result<Option<Self>> {
        let find = |name: &str| buffers.iter().find(|b| b.name == name);
        let output = find("completion_logprobs");
        let flags = find("logprob_requested");
        let ids = find("logprob_token_ids");
        let counts = find("logprob_token_id_counts");
        let malformed = |what: &str| Error::Manifest(format!("generation logprobs: {what}"));

        if output.is_none() && flags.is_none() && ids.is_none() && counts.is_none() {
            return Ok(None);
        }
        let (Some(output), Some(flags)) = (output, flags) else {
            return Err(malformed(
                "completion_logprobs and logprob_requested must be declared together",
            ));
        };
        let shape = &output.shape;
        let lanes = shape.get(1).copied().unwrap_or(0) as usize;
        let positions = shape.get(2).copied().unwrap_or(0) as usize;
        let fields = shape.last().copied().unwrap_or(0) as usize;
        // The number of logprob positions a submission can emit is the
        // completion record's token capacity. A header-only `[lanes, 8]`
        // record, or a package with no record table, keeps the ABI-4 implicit
        // eight. A `16 + T` ABI-6 row owns T.
        let record_capacity = find("completion_records")
            .and_then(|buffer| crate::completion::RecordLayout::from_shape(&buffer.shape))
            .and_then(|layout| layout.token_capacity())
            .unwrap_or(MAX_OUTPUT_TOKENS);
        // Partial or wrongly-shaped selection buffers widen the requirement to
        // the full explicit-selection layout, as in the reference. Both shapes
        // are per lane, so the lane count comes from the output table.
        let selection_ids = ids.is_some() || counts.is_some();
        if selection_ids {
            let ids_ok = ids.is_some_and(|b| {
                b.dtype == "int32"
                    && b.shape.len() == 2
                    && b.shape[0] as usize == lanes
                    && b.shape[1] == MAX_LOGPROB_TOKEN_IDS as u64
            });
            let counts_ok = counts.is_some_and(|b| {
                b.dtype == "int32" && b.shape.len() == 1 && b.shape[0] as usize == lanes
            });
            if !ids_ok || !counts_ok {
                return Err(malformed(
                    "logprob_token_ids/logprob_token_id_counts must be int32[lanes, 128] / int32[lanes]",
                ));
            }
            // A widened export is all-or-nothing: the reference rejects a
            // narrow table that also names selection inputs
            // (`helios/src/execution/manifest.rs::max_top_logprobs`).
            if output.shape.last().copied() != Some(LOGPROB_FIELDS as u64) {
                return Err(malformed(
                    "generation logprobs require complete logprob_token_ids and \
                     logprob_token_id_counts inputs and widened output storage",
                ));
            }
        }
        let max_fields = if selection_ids {
            LOGPROB_FIELDS
        } else {
            LOGPROB_PAIR_FIELDS * (1 + MAX_TOP_LOGPROBS)
        };
        let expected = [2u64, lanes as u64, positions as u64, fields as u64];
        if output.dtype != "int32"
            || shape.len() != 4
            || shape[..] != expected[..]
            || lanes == 0
            || positions != record_capacity
            || fields < LOGPROB_PAIR_FIELDS * 2
            || fields > max_fields
            || !fields.is_multiple_of(LOGPROB_PAIR_FIELDS)
        {
            return Err(malformed(&format!(
                "completion_logprobs: expected int32 shape [2, lanes>0, {record_capacity}, fields] \
                 (the completion record's {record_capacity} token slot(s)) with even fields \
                 4..={max_fields}; got {} {:?}",
                output.dtype, output.shape
            )));
        }
        if flags.dtype != "int32" || flags.shape.len() != 1 || flags.shape[0] as usize != lanes {
            return Err(flags_malformed(flags, lanes));
        }
        // The declared extent is part of the signed scheduler table. A table
        // that does not hold exactly `2 x lanes x positions x fields` int32
        // words (or a flag row that is not `lanes` int32 words) must not be
        // read: the readback would truncate a lane or run past the allocation.
        let table_words = 2u64
            .checked_mul(lanes as u64)
            .and_then(|n| n.checked_mul(positions as u64))
            .and_then(|n| n.checked_mul(fields as u64))
            .ok_or_else(|| malformed("completion_logprobs extent overflows"))?;
        let table_bytes = table_words
            .checked_mul(4)
            .ok_or_else(|| malformed("completion_logprobs extent overflows"))?;
        if output.capacity != table_bytes {
            return Err(malformed(&format!(
                "completion_logprobs capacity is {} B, the declared shape needs {table_bytes} B",
                output.capacity
            )));
        }
        let flag_bytes = (lanes as u64)
            .checked_mul(4)
            .ok_or_else(|| malformed("logprob_requested extent overflows"))?;
        if flags.capacity != flag_bytes {
            return Err(malformed(&format!(
                "logprob_requested capacity is {} B, the declared shape needs {flag_bytes} B",
                flags.capacity
            )));
        }
        let top_k = (fields / LOGPROB_PAIR_FIELDS - 1).min(MAX_TOP_LOGPROBS);
        Ok(Some(Self {
            frames: 2,
            lanes,
            positions,
            fields,
            top_k,
            selection_ids,
        }))
    }

    /// Bytes in one frame: `lanes × positions × fields` int32 words.
    pub fn frame_bytes(&self) -> usize {
        self.lanes * self.positions * self.fields * 4
    }

    /// Bytes in the whole double-buffered table.
    pub fn table_bytes(&self) -> usize {
        self.frames * self.frame_bytes()
    }

    /// Word index of one `(frame, slot, position)` row inside the table, or
    /// `None` when the coordinates are outside the declared geometry. A caller
    /// must not clamp: row 0 of frame 1 is another lane's data.
    pub fn row_word_index(&self, frame: usize, slot: usize, position: usize) -> Option<usize> {
        if frame >= self.frames || slot >= self.lanes || position >= self.positions {
            return None;
        }
        Some(((frame * self.lanes + slot) * self.positions + position) * self.fields)
    }
}

fn flags_malformed(flags: &BufferBinding, lanes: usize) -> Error {
    Error::Manifest(format!(
        "generation logprobs: logprob_requested must be int32[{lanes}]; got {} {:?}",
        flags.dtype, flags.shape
    ))
}

/// The frame bytes one readback should hand the decoder: the live frame's half
/// of the table. Bounds are checked against the declared geometry, so a
/// truncated device read fails instead of decoding a short frame.
pub fn frame_slice<'a>(
    table: &'a [u8],
    geometry: &LogprobGeometry,
    frame: usize,
) -> Result<&'a [u8]> {
    if table.len() != geometry.table_bytes() {
        return Err(Error::Execution(format!(
            "generation logprob table is {} B, the geometry declares {} B",
            table.len(),
            geometry.table_bytes()
        )));
    }
    if frame >= geometry.frames {
        return Err(Error::Execution(format!(
            "generation logprob frame {frame} is outside a {}-frame table",
            geometry.frames
        )));
    }
    let start = frame * geometry.frame_bytes();
    let end = start + geometry.frame_bytes();
    table
        .get(start..end)
        .ok_or_else(|| Error::Execution("generation logprob frame extent mismatch".to_string()))
}

/// One lane's record-validated emitted tokens for the submission being decoded:
/// the ids the completion record says it published, in order. For the header-only
/// ABI2 record that is at most one token; an ABI3 vector record can carry up to
/// `positions`. An empty list means the lane published nothing to decode.
///
/// `selection` is the request's `logprob_token_ids` for this lane (empty for the
/// natural top-K mode). It is index-aligned with the stored pairs: the package
/// computed that many values at the requested ids, in request order, and did not
/// order them (see [`decode_frame`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaneTokens<'a> {
    pub slot: usize,
    pub tokens: &'a [u32],
    pub selection: &'a [u32],
}

impl<'a> LaneTokens<'a> {
    /// A lane in the natural top-K mode: every stored alternative, ordered by
    /// the package.
    pub fn emitted(slot: usize, tokens: &'a [u32]) -> Self {
        Self {
            slot,
            tokens,
            selection: &[],
        }
    }

    /// A lane that asked for explicit ids (`logprob_token_ids`): the stored
    /// pairs are exactly these ids, in this order.
    pub fn selected(slot: usize, tokens: &'a [u32], selection: &'a [u32]) -> Self {
        Self {
            slot,
            tokens,
            selection,
        }
    }
}

/// One decoded position: the chosen token with its raw logprob and the ordered
/// alternatives the package stored (all `top_k` of them; truncation to the
/// request's `top_logprobs` happens in the response mapping, not here).
#[derive(Debug, Clone, PartialEq)]
pub struct TokenLogprob {
    pub token: u32,
    pub logprob: f32,
    pub top: Vec<(u32, f32)>,
}

/// Decode one frame of the logprob table for the lanes whose records were read.
///
/// This is ember's mirror of `decode_logprobs` in
/// `helios/src/execution/transport.rs`:
///
/// * the extent must be exactly one frame (`lanes × positions × fields` words);
/// * the chosen id at word 0 must equal the record's token for that position —
///   a mismatch is a wrong-frame or stale read and fails, never returns a
///   plausible entry;
/// * the chosen logprob (word 1) and every alternative's logprob (words
///   `3+2i`) are `f32::from_bits` of the stored int32; NaN is an error;
/// * alternatives must arrive in strictly decreasing logprob order, ties in
///   strictly increasing id order (equal id at equal logprob is a duplicate and
///   an error);
/// * the first negative id ends the list: a vocabulary smaller than K pads with
///   `-1` (and a NaN bit pattern the reader must not touch);
/// * with a request selection (`LaneTokens::selected`), the stored pairs are
///   exactly the requested ids in request order — the package did **not** sort
///   them — and the chosen token is appended when it is not one of them, as
///   `decode_logprobs` does. A selection on a package without
///   `logprob_token_ids` buffers is refused rather than decoded as top-K.
///
/// The result is index-aligned with `lanes`; a lane with no tokens contributes
/// an empty `Vec`. Words are read little-endian, which is what the device writes
/// and what the reference reads on every host it supports (`i32::from_ne_bytes`,
/// and no big-endian CUDA host exists).
pub fn decode_frame(
    frame: &[u8],
    lanes: &[LaneTokens<'_>],
    geometry: &LogprobGeometry,
) -> Result<Vec<Vec<TokenLogprob>>> {
    decode_frame_bounded(frame, lanes, geometry, None)
}

#[inline]
fn read_le_i32(bytes: &[u8]) -> i32 {
    i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

#[inline]
fn read_le_f32(bytes: &[u8]) -> f32 {
    f32::from_bits(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

/// [`decode_frame`] with the package's vocabulary as a hard bound. The
/// producer can only emit ids the sampler could have chosen; a row naming an
/// id outside the signed vocabulary is a malformed/stale table, not a token to
/// render. `None` keeps the historical unconstrained pure decoder used by
/// callers that have no model contract (unit fixtures).
pub fn decode_frame_bounded(
    frame: &[u8],
    lanes: &[LaneTokens<'_>],
    geometry: &LogprobGeometry,
    vocabulary: Option<u32>,
) -> Result<Vec<Vec<TokenLogprob>>> {
    if frame.len() != geometry.frame_bytes() {
        return Err(Error::Execution(format!(
            "generation logprob frame extent mismatch: {} B, the geometry declares {} B",
            frame.len(),
            geometry.frame_bytes()
        )));
    }
    // Every accepted token id is a non-negative `i32` (`<= i32::MAX < u32::MAX`),
    // so `u32::MAX` is an exact branchless sentinel for `vocabulary == None`.
    let vocab_limit = vocabulary.unwrap_or(u32::MAX);
    let row_bytes = geometry.fields * 4;
    let mut out = Vec::with_capacity(lanes.len());
    for lane in lanes {
        let mut entries = Vec::with_capacity(lane.tokens.len());
        if lane.slot >= geometry.lanes {
            return Err(Error::Execution(format!(
                "generation logprob lane {} is outside a {}-lane frame",
                lane.slot, geometry.lanes
            )));
        }
        if lane.tokens.len() > geometry.positions {
            return Err(Error::Execution(
                "generation logprob emitted count exceeds the frame".to_string(),
            ));
        }
        let is_selection = !lane.selection.is_empty();
        if is_selection && !geometry.selection_ids {
            return Err(Error::Execution(
                "generation logprob selection requires logprob_token_ids in the package"
                    .to_string(),
            ));
        }
        let count = if is_selection {
            lane.selection.len()
        } else {
            geometry.top_k
        };
        if count > MAX_LOGPROB_TOKEN_IDS || LOGPROB_PAIR_FIELDS * (1 + count) > geometry.fields {
            return Err(Error::Execution(
                "generation logprob selection exceeds the copied width".to_string(),
            ));
        }
        let alt_end = 8 + count * 8;
        let lane_byte_base = lane.slot * geometry.positions * row_bytes;
        if !is_selection {
            for (position, &expected) in lane.tokens.iter().enumerate() {
                let row_start = lane_byte_base + position * row_bytes;
                let row = &frame[row_start..row_start + row_bytes];
                let chosen = read_le_i32(&row[0..4]);
                if chosen < 0 || chosen as u32 != expected {
                    return Err(Error::Execution(
                        "generated token is missing its raw logprob record".to_string(),
                    ));
                }
                let chosen_u32 = chosen as u32;
                if chosen_u32 >= vocab_limit {
                    return Err(Error::Execution(format!(
                        "generation logprob chosen token {chosen} is outside the package vocabulary"
                    )));
                }
                let chosen_lp = read_le_f32(&row[4..8]);
                if chosen_lp.is_nan() {
                    return Err(Error::Execution(
                        "generated token is missing its raw logprob record".to_string(),
                    ));
                }
                let mut top = Vec::with_capacity(count);
                let mut prev_id = 0u32;
                let mut prev_lp = 0.0f32;
                for (i, pair) in row[8..alt_end].chunks_exact(8).enumerate() {
                    let id = read_le_i32(&pair[0..4]);
                    if id < 0 {
                        break;
                    }
                    let id_u32 = id as u32;
                    if id_u32 >= vocab_limit {
                        return Err(Error::Execution(format!(
                            "generation logprob alternative {id} is outside the package vocabulary"
                        )));
                    }
                    let lp = read_le_f32(&pair[4..8]);
                    if lp.is_nan() {
                        return Err(Error::Execution(
                            "invalid generation logprob alternative".to_string(),
                        ));
                    }
                    // Both `prev_lp` and `lp` are proven non-NaN; IEEE-754 `==`
                    // equates `-0.0` and `+0.0`, matching `tiebreak::ordered_after`.
                    if i > 0 && !(prev_lp > lp || (prev_lp == lp && prev_id < id_u32)) {
                        return Err(Error::Execution(
                            "generation logprob alternatives are not ordered".to_string(),
                        ));
                    }
                    prev_id = id_u32;
                    prev_lp = lp;
                    top.push((id_u32, lp));
                }
                entries.push(TokenLogprob {
                    token: chosen_u32,
                    logprob: chosen_lp,
                    top,
                });
            }
        } else {
            let selection = lane.selection;
            for (position, &expected) in lane.tokens.iter().enumerate() {
                let row_start = lane_byte_base + position * row_bytes;
                let row = &frame[row_start..row_start + row_bytes];
                let chosen = read_le_i32(&row[0..4]);
                if chosen < 0 || chosen as u32 != expected {
                    return Err(Error::Execution(
                        "generated token is missing its raw logprob record".to_string(),
                    ));
                }
                let chosen_u32 = chosen as u32;
                if chosen_u32 >= vocab_limit {
                    return Err(Error::Execution(format!(
                        "generation logprob chosen token {chosen} is outside the package vocabulary"
                    )));
                }
                let chosen_lp = read_le_f32(&row[4..8]);
                if chosen_lp.is_nan() {
                    return Err(Error::Execution(
                        "generated token is missing its raw logprob record".to_string(),
                    ));
                }
                let mut top = Vec::with_capacity(count);
                let mut seen_chosen = false;
                for (pair, &want_id) in row[8..alt_end].chunks_exact(8).zip(selection) {
                    let id = read_le_i32(&pair[0..4]);
                    if id < 0 || id as u32 != want_id {
                        return Err(Error::Execution(
                            "generation logprob ID does not match the requested selection"
                                .to_string(),
                        ));
                    }
                    let id_u32 = id as u32;
                    if id_u32 >= vocab_limit {
                        return Err(Error::Execution(format!(
                            "generation logprob alternative {id} is outside the package vocabulary"
                        )));
                    }
                    let lp = read_le_f32(&pair[4..8]);
                    if lp.is_nan() {
                        return Err(Error::Execution(
                            "invalid generation logprob alternative".to_string(),
                        ));
                    }
                    if id_u32 == chosen_u32 {
                        seen_chosen = true;
                    }
                    top.push((id_u32, lp));
                }
                if !seen_chosen {
                    top.push((chosen_u32, chosen_lp));
                }
                entries.push(TokenLogprob {
                    token: chosen_u32,
                    logprob: chosen_lp,
                    top,
                });
            }
        }
        out.push(entries);
    }
    Ok(out)
}

/// The full `logprob_requested` vector for one submission: `1` for each
/// requesting lane, `0` everywhere else.
///
/// The whole vector is uploaded before **every** sampling launch — the gate is
/// an ordinary host input and the reference zeroes unused slots each time, so a
/// lane whose request did not ask can never inherit a previous request's flag
/// (`helios/src/server/runtime.rs`, the `flags` array).
pub fn flag_bytes(lanes: usize, requested: &[usize]) -> Result<Vec<u8>> {
    let mut bytes = vec![0u8; lanes * 4];
    for &slot in requested {
        let Some(word) = bytes.get_mut(slot * 4..slot * 4 + 4) else {
            return Err(Error::Execution(format!(
                "logprob flag slot {slot} is outside a {lanes}-lane table"
            )));
        };
        word.copy_from_slice(&1i32.to_le_bytes());
    }
    Ok(bytes)
}

/// What a decoded submission should look like on the wire.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResponseOptions {
    /// The request's `top_logprobs` (0..=20): how many alternatives each entry
    /// carries. Zero means the chosen entry only, with an empty list.
    pub top: usize,
    /// The request's `return_tokens_as_token_ids`: render `token` as
    /// `token_id:<id>` instead of the token's text. `bytes` is unchanged.
    pub token_ids: bool,
    /// The request used `logprob_token_ids`: every stored pair is returned (the
    /// stored list is the request's selection plus the chosen token, not a
    /// ranked top-K), so `top` is ignored, as in the reference.
    pub selection: bool,
}

/// `choices[0].logprobs` for one choice: `{"content": [entry…]}` with
/// `entry = {"token", "logprob", "bytes", "top_logprobs}` — the reference's
/// `chat()` shape (`helios/src/server/logprobs.rs::chat`).
///
/// `token` is the UTF-8-lossy rendering of the token's bytes (or
/// `token_id:<id>` when `options.token_ids`); `bytes` is the authoritative
/// form, because a byte-fallback piece can be invalid UTF-8. Truncation to
/// `options.top` happens here (`.take(top)` in the reference); the chosen token
/// is not forced into the alternatives in the natural top-K mode these packages
/// use — it is already a separate field and may or may not appear in the list.
/// Zero-allocation wire representation of `choices[0].logprobs = {"content": [...]}`.
///
/// Validates every referenced token upfront via `bytes_of` and serializes
/// directly through [`serde::Serialize`] byte-for-byte identically to
/// [`chat_content`] (same field order under `preserve_order`, `f32` widened
/// through `f64` with non-finite values rendered as `null`, and `bytes`
/// encoded as a JSON array of byte integers) with zero intermediate
/// `serde_json::Map`, `Value`, `String`, or `Vec<u8>` allocations per UTF-8
/// token.
pub struct ChatContentWire<'a, F> {
    entries: &'a [TokenLogprob],
    options: ResponseOptions,
    bytes_of: F,
}

impl<'a, F> ChatContentWire<'a, F> {
    /// An empty `{"content":[]}` logprob payload, requiring no heap allocation.
    pub fn empty(bytes_of: F) -> Self {
        Self {
            entries: &[],
            options: ResponseOptions {
                top: 0,
                token_ids: false,
                selection: false,
            },
            bytes_of,
        }
    }
}

#[inline]
fn wire_logprob_f64(logprob: f32) -> Option<f64> {
    let v = f64::from(logprob);
    v.is_finite().then_some(v)
}

struct WireTokenText<'a> {
    id: u32,
    bytes: &'a [u8],
    token_ids: bool,
}

impl serde::Serialize for WireTokenText<'_> {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        if self.token_ids {
            serializer.collect_str(&format_args!("token_id:{}", self.id))
        } else {
            match std::str::from_utf8(self.bytes) {
                Ok(s) => serializer.serialize_str(s),
                Err(_) => serializer.serialize_str(&String::from_utf8_lossy(self.bytes)),
            }
        }
    }
}

struct WireTokenBytes<'a>(&'a [u8]);

impl serde::Serialize for WireTokenBytes<'_> {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let mut seq = serializer.serialize_seq(Some(self.0.len()))?;
        for &b in self.0 {
            seq.serialize_element(&b)?;
        }
        seq.end()
    }
}

struct WireAltEntry<'a> {
    id: u32,
    logprob: Option<f64>,
    bytes: &'a [u8],
    token_ids: bool,
}

impl serde::Serialize for WireAltEntry<'_> {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut s = serializer.serialize_struct("top_logprob", 3)?;
        s.serialize_field(
            "token",
            &WireTokenText {
                id: self.id,
                bytes: self.bytes,
                token_ids: self.token_ids,
            },
        )?;
        s.serialize_field("logprob", &self.logprob)?;
        s.serialize_field("bytes", &WireTokenBytes(self.bytes))?;
        s.end()
    }
}

struct WireAltSeq<'a, 'f, F> {
    top: &'a [(u32, f32)],
    token_ids: bool,
    bytes_of: &'f F,
}

impl<'a, F> serde::Serialize for WireAltSeq<'a, '_, F>
where
    F: Fn(u32) -> Option<&'a [u8]>,
{
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let mut seq = serializer.serialize_seq(Some(self.top.len()))?;
        for &(id, lp) in self.top {
            let bytes = (self.bytes_of)(id)
                .expect("chat_content_wire validated every top token id upfront");
            seq.serialize_element(&WireAltEntry {
                id,
                logprob: wire_logprob_f64(lp),
                bytes,
                token_ids: self.token_ids,
            })?;
        }
        seq.end()
    }
}

struct WireContentEntry<'a, 'f, F> {
    entry: &'a TokenLogprob,
    options: ResponseOptions,
    bytes_of: &'f F,
}

impl<'a, F> serde::Serialize for WireContentEntry<'a, '_, F>
where
    F: Fn(u32) -> Option<&'a [u8]>,
{
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let bytes = (self.bytes_of)(self.entry.token)
            .expect("chat_content_wire validated every token id upfront");
        let top_len = if self.options.selection {
            self.entry.top.len()
        } else {
            self.options.top.min(self.entry.top.len())
        };
        let mut s = serializer.serialize_struct("content_logprob", 4)?;
        s.serialize_field(
            "token",
            &WireTokenText {
                id: self.entry.token,
                bytes,
                token_ids: self.options.token_ids,
            },
        )?;
        s.serialize_field("logprob", &wire_logprob_f64(self.entry.logprob))?;
        s.serialize_field("bytes", &WireTokenBytes(bytes))?;
        s.serialize_field(
            "top_logprobs",
            &WireAltSeq {
                top: &self.entry.top[..top_len],
                token_ids: self.options.token_ids,
                bytes_of: self.bytes_of,
            },
        )?;
        s.end()
    }
}

struct WireContentSeq<'a, 'f, F> {
    entries: &'a [TokenLogprob],
    options: ResponseOptions,
    bytes_of: &'f F,
}

impl<'a, F> serde::Serialize for WireContentSeq<'a, '_, F>
where
    F: Fn(u32) -> Option<&'a [u8]>,
{
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let mut seq = serializer.serialize_seq(Some(self.entries.len()))?;
        for entry in self.entries {
            seq.serialize_element(&WireContentEntry {
                entry,
                options: self.options,
                bytes_of: self.bytes_of,
            })?;
        }
        seq.end()
    }
}

impl<'a, F> serde::Serialize for ChatContentWire<'a, F>
where
    F: Fn(u32) -> Option<&'a [u8]>,
{
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut s = serializer.serialize_struct("logprobs", 1)?;
        s.serialize_field(
            "content",
            &WireContentSeq {
                entries: self.entries,
                options: self.options,
                bytes_of: &self.bytes_of,
            },
        )?;
        s.end()
    }
}

const DEC_PAIRS: &[u8; 200] = b"\
0001020304050607080910111213141516171819\
2021222324252627282930313233343536373839\
4041424344454647484950515253545556575859\
6061626364656667686970717273747576777879\
8081828384858687888990919293949596979899";

/// Precomputed decimal bytes for every `u8`: `[len, d0, d1, d2]`.
const U8_DEC: [[u8; 4]; 256] = {
    let mut table = [[0u8; 4]; 256];
    let mut i = 0usize;
    while i < 256 {
        if i >= 100 {
            table[i] = [
                3,
                b'0' + (i / 100) as u8,
                b'0' + ((i / 10) % 10) as u8,
                b'0' + (i % 10) as u8,
            ];
        } else if i >= 10 {
            table[i] = [2, b'0' + (i / 10) as u8, b'0' + (i % 10) as u8, 0];
        } else {
            table[i] = [1, b'0' + i as u8, 0, 0];
        }
        i += 1;
    }
    table
};

/// Precomputed `,NNN` decimal bytes for subsequent elements in a JSON byte array:
/// `[len, b',', d0, d1, d2]`.
const U8_COMMA_DEC: [[u8; 5]; 256] = {
    let mut table = [[0u8; 5]; 256];
    let mut i = 0usize;
    while i < 256 {
        let e = U8_DEC[i];
        table[i] = [e[0] + 1, b',', e[1], e[2], e[3]];
        i += 1;
    }
    table
};

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

#[inline]
fn swar_json_special_mask(word: u64) -> u64 {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    const QUOTE: u64 = LO * (b'"' as u64);
    const SLASH: u64 = LO * (b'\\' as u64);
    let ctrl = !word & !((word & 0x7f7f_7f7f_7f7f_7f7f) + (LO * 0x60)) & HI;
    let q = word ^ QUOTE;
    let has_q = q.wrapping_sub(LO) & !q & HI;
    let s = word ^ SLASH;
    let has_s = s.wrapping_sub(LO) & !s & HI;
    ctrl | has_q | has_s
}

#[inline]
fn write_json_escaped_byte(out: &mut Vec<u8>, b: u8) {
    match b {
        b'"' => out.extend_from_slice(b"\\\""),
        b'\\' => out.extend_from_slice(b"\\\\"),
        0x08 => out.extend_from_slice(b"\\b"),
        0x0c => out.extend_from_slice(b"\\f"),
        b'\n' => out.extend_from_slice(b"\\n"),
        b'\r' => out.extend_from_slice(b"\\r"),
        b'\t' => out.extend_from_slice(b"\\t"),
        _ => out.extend_from_slice(&[
            b'\\',
            b'u',
            b'0',
            b'0',
            HEX_LOWER[(b >> 4) as usize],
            HEX_LOWER[(b & 0x0f) as usize],
        ]),
    }
}

/// Append the escaped body of a valid UTF-8 slice into `out` (without quotes)
/// using zero-`unsafe` 8-byte SWAR scanning.
#[inline]
fn write_json_str_body(out: &mut Vec<u8>, bytes: &[u8]) {
    let mut start = 0usize;
    let mut i = 0usize;
    while i + 8 <= bytes.len() {
        let word = u64::from_le_bytes([
            bytes[i],
            bytes[i + 1],
            bytes[i + 2],
            bytes[i + 3],
            bytes[i + 4],
            bytes[i + 5],
            bytes[i + 6],
            bytes[i + 7],
        ]);
        let mask = swar_json_special_mask(word);
        if mask == 0 {
            i += 8;
            continue;
        }
        let pos = i + (mask.trailing_zeros() >> 3) as usize;
        if start < pos {
            out.extend_from_slice(&bytes[start..pos]);
        }
        write_json_escaped_byte(out, bytes[pos]);
        i = pos + 1;
        start = i;
    }
    while i < bytes.len() {
        let b = bytes[i];
        if b < 0x20 || b == b'"' || b == b'\\' {
            if start < i {
                out.extend_from_slice(&bytes[start..i]);
            }
            write_json_escaped_byte(out, b);
            start = i + 1;
        }
        i += 1;
    }
    if start < bytes.len() {
        out.extend_from_slice(&bytes[start..]);
    }
}

/// Append decimal ASCII digits of `v` into `out` via a 2-digit lookup table.
#[inline]
pub fn write_u64_ascii(out: &mut Vec<u8>, mut v: u64) {
    let mut buf = [0u8; 20];
    let mut pos = buf.len();
    while v >= 100 {
        let rem = (v % 100) as usize * 2;
        v /= 100;
        pos -= 2;
        buf[pos] = DEC_PAIRS[rem];
        buf[pos + 1] = DEC_PAIRS[rem + 1];
    }
    if v >= 10 {
        let rem = (v as usize) * 2;
        pos -= 2;
        buf[pos] = DEC_PAIRS[rem];
        buf[pos + 1] = DEC_PAIRS[rem + 1];
    } else {
        pos -= 1;
        buf[pos] = b'0' + v as u8;
    }
    out.extend_from_slice(&buf[pos..]);
}

#[inline]
fn is_plain_ascii_json(bytes: &[u8]) -> bool {
    const HI: u64 = 0x8080_8080_8080_8080;
    let mut i = 0usize;
    while i + 8 <= bytes.len() {
        let word = u64::from_le_bytes([
            bytes[i],
            bytes[i + 1],
            bytes[i + 2],
            bytes[i + 3],
            bytes[i + 4],
            bytes[i + 5],
            bytes[i + 6],
            bytes[i + 7],
        ]);
        if ((word & HI) | swar_json_special_mask(word)) != 0 {
            return false;
        }
        i += 8;
    }
    while i < bytes.len() {
        let b = bytes[i];
        if !(0x20..0x80).contains(&b) || b == b'"' || b == b'\\' {
            return false;
        }
        i += 1;
    }
    true
}

/// Append one logprob token string as a quoted JSON string into `out`,
/// matching `WireTokenText` / `chat_content` byte-for-byte with zero heap
/// allocations even for invalid UTF-8 byte-fallback pieces.
#[inline]
pub fn write_logprob_token_text(out: &mut Vec<u8>, id: u32, bytes: &[u8], token_ids: bool) {
    if token_ids {
        out.extend_from_slice(b"\"token_id:");
        write_u64_ascii(out, u64::from(id));
        out.push(b'"');
        return;
    }
    out.push(b'"');
    if is_plain_ascii_json(bytes) {
        out.extend_from_slice(bytes);
    } else if std::str::from_utf8(bytes).is_ok() {
        write_json_str_body(out, bytes);
    } else {
        const REPLACEMENT_UTF8: [u8; 3] = [0xef, 0xbf, 0xbd];
        for chunk in bytes.utf8_chunks() {
            if !chunk.valid().is_empty() {
                write_json_str_body(out, chunk.valid().as_bytes());
            }
            if !chunk.invalid().is_empty() {
                out.extend_from_slice(&REPLACEMENT_UTF8);
            }
        }
    }
    out.push(b'"');
}

/// Append one widened `f64::from(logprob)` value as JSON (`null` for
/// non-finite values), matching `serde_json` bit-for-bit.
#[inline]
pub fn write_logprob_f32(out: &mut Vec<u8>, logprob: f32) {
    let v = f64::from(logprob);
    if v.is_finite() {
        serde_json::to_writer(&mut *out, &v).expect("finite f64 serialises to Vec<u8>");
    } else {
        out.extend_from_slice(b"null");
    }
}

#[inline]
fn write_u8_bytes_array(out: &mut Vec<u8>, bytes: &[u8]) {
    out.reserve(bytes.len() * 4 + 2);
    out.push(b'[');
    if let Some((&first, rest)) = bytes.split_first() {
        let e = &U8_DEC[first as usize];
        out.extend_from_slice(&e[1..1 + usize::from(e[0])]);
        for &b in rest {
            let e = &U8_COMMA_DEC[b as usize];
            out.extend_from_slice(&e[1..1 + usize::from(e[0])]);
        }
    }
    out.push(b']');
}

impl<'a, F> ChatContentWire<'a, F>
where
    F: Fn(u32) -> Option<&'a [u8]>,
{
    /// Serialize `{"content":[...]}` directly into `out` byte-for-byte
    /// identically to `serde_json::to_writer(&mut out, self)` and
    /// [`chat_content`], bypassing `serde` field/sequence dispatch.
    pub fn write_json_into(&self, out: &mut Vec<u8>) {
        if self.entries.is_empty() {
            out.extend_from_slice(br#"{"content":[]}"#);
            return;
        }
        let est_top = if self.options.selection {
            self.entries.first().map_or(0, |e| e.top.len())
        } else {
            self.options.top
        };
        out.reserve(
            16 + self
                .entries
                .len()
                .saturating_mul(72 + est_top.saturating_mul(64)),
        );
        out.extend_from_slice(br#"{"content":["#);
        for (entry_idx, entry) in self.entries.iter().enumerate() {
            if entry_idx > 0 {
                out.push(b',');
            }
            let bytes = (self.bytes_of)(entry.token)
                .expect("chat_content_wire validated every token id upfront");
            out.extend_from_slice(br#"{"token":"#);
            write_logprob_token_text(out, entry.token, bytes, self.options.token_ids);
            out.extend_from_slice(br#","logprob":"#);
            write_logprob_f32(out, entry.logprob);
            out.extend_from_slice(br#","bytes":"#);
            write_u8_bytes_array(out, bytes);
            out.extend_from_slice(br#","top_logprobs":["#);
            let top_len = if self.options.selection {
                entry.top.len()
            } else {
                self.options.top.min(entry.top.len())
            };
            for (alt_idx, &(id, lp)) in entry.top[..top_len].iter().enumerate() {
                if alt_idx > 0 {
                    out.push(b',');
                }
                let alt_bytes = (self.bytes_of)(id)
                    .expect("chat_content_wire validated every top token id upfront");
                out.extend_from_slice(br#"{"token":"#);
                write_logprob_token_text(out, id, alt_bytes, self.options.token_ids);
                out.extend_from_slice(br#","logprob":"#);
                write_logprob_f32(out, lp);
                out.extend_from_slice(br#","bytes":"#);
                write_u8_bytes_array(out, alt_bytes);
                out.push(b'}');
            }
            out.extend_from_slice(b"]}");
        }
        out.extend_from_slice(b"]}");
    }
}

/// Build the zero-allocation wire form of [`chat_content`], validating every
/// referenced token ID upfront in the exact same order.
pub fn chat_content_wire<'a, F>(
    entries: &'a [TokenLogprob],
    options: ResponseOptions,
    bytes_of: F,
) -> Result<ChatContentWire<'a, F>>
where
    F: Fn(u32) -> Option<&'a [u8]>,
{
    for entry in entries {
        if bytes_of(entry.token).is_none() {
            return Err(Error::Execution(format!(
                "logprob token {} has no tokenizer bytes",
                entry.token
            )));
        }
        let top = if options.selection {
            entry.top.len()
        } else {
            options.top.min(entry.top.len())
        };
        for &(id, _) in entry.top.iter().take(top) {
            if bytes_of(id).is_none() {
                return Err(Error::Execution(format!(
                    "logprob token {id} has no tokenizer bytes"
                )));
            }
        }
    }
    Ok(ChatContentWire {
        entries,
        options,
        bytes_of,
    })
}

pub fn chat_content(
    entries: &[TokenLogprob],
    options: ResponseOptions,
    bytes_of: &dyn Fn(u32) -> Option<Vec<u8>>,
) -> Result<Value> {
    let build_token_map =
        |id: u32, logprob: f32, extra_cap: usize| -> Result<serde_json::Map<String, Value>> {
            let bytes = bytes_of(id).ok_or_else(|| {
                Error::Execution(format!("logprob token {id} has no tokenizer bytes"))
            })?;
            let token = if options.token_ids {
                format!("token_id:{id}")
            } else {
                match std::str::from_utf8(&bytes) {
                    Ok(s) => s.to_owned(),
                    Err(_) => String::from_utf8_lossy(&bytes).into_owned(),
                }
            };
            let logprob_val =
                serde_json::Number::from_f64(f64::from(logprob)).map_or(Value::Null, Value::Number);
            let bytes_val =
                Value::Array(bytes.into_iter().map(|b| Value::Number(b.into())).collect());
            let mut map = serde_json::Map::with_capacity(3 + extra_cap);
            map.insert("token".into(), Value::String(token));
            map.insert("logprob".into(), logprob_val);
            map.insert("bytes".into(), bytes_val);
            Ok(map)
        };
    let mut content = Vec::with_capacity(entries.len());
    for entry in entries {
        let mut map = build_token_map(entry.token, entry.logprob, 1)?;
        let top = if options.selection {
            entry.top.len()
        } else {
            options.top.min(entry.top.len())
        };
        let mut top_list = Vec::with_capacity(top);
        for &(id, lp) in entry.top.iter().take(top) {
            top_list.push(Value::Object(build_token_map(id, lp, 0)?));
        }
        map.insert("top_logprobs".into(), Value::Array(top_list));
        content.push(Value::Object(map));
    }
    let mut root = serde_json::Map::with_capacity(1);
    root.insert("content".into(), Value::Array(content));
    Ok(Value::Object(root))
}

/// The request contract after PR #17's honesty rules: a supported package
/// honours `logprobs`/`top_logprobs` within its bounds; anything a package
/// cannot serve is a 400 with a named code, never a silent `null`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LogprobPlan {
    /// Alternatives per entry in the response: the request's `top_logprobs`.
    /// It is bounded by the package's `K` — the validator refuses a larger
    /// request instead of silently clamping it.
    pub top: usize,
    /// The request named explicit `logprob_token_ids`, so the response returns
    /// the selection (plus the chosen token) and `top` does not truncate it.
    pub selection: bool,
}

/// Why a logprob request is refused. Messages follow the reference
/// (`helios/src/server/protocol/decode.rs`, `helios/src/server/request.rs`) so
/// clients see the same text from either runtime; the codes are ember's
/// (`docs/35-http-error-contract.md`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LogprobRejection {
    /// `top_logprobs` was set without `logprobs: true`.
    TopRequiresLogprobs,
    /// `top_logprobs` is negative or above the protocol maximum of 20.
    TopOutOfRange,
    /// The package declares no logprob buffers at all.
    UnavailableInPackage,
    /// The request asks for more alternatives than this package stored.
    TopExceedsPackage { max: usize },
    /// `logprob_token_ids` without `logprobs: true`.
    TokenIdsRequireLogprobs,
    /// More than 128 explicit ids, the format's per-lane selection width.
    TokenIdsTooMany,
    /// The package carries no selection buffers.
    TokenIdsUnavailable,
    /// `prompt_logprobs` is negative or above the protocol maximum of 20.
    PromptOutOfRange,
    /// No owned package carries prompt-logprob graphs; a re-export is needed.
    PromptLogprobsUnavailable,
}

impl LogprobRejection {
    pub fn message(&self) -> String {
        match self {
            Self::TopRequiresLogprobs => "top_logprobs requires logprobs: true".into(),
            Self::TopOutOfRange => {
                format!("top_logprobs must be an integer from 0 through {MAX_TOP_LOGPROBS}")
            }
            Self::UnavailableInPackage => "logprobs are not available in this model package".into(),
            Self::TopExceedsPackage { max } => {
                format!("top_logprobs exceeds this package's maximum of {max}")
            }
            Self::TokenIdsRequireLogprobs => {
                "logprob_token_ids requires generation logprobs to be enabled".into()
            }
            Self::TokenIdsTooMany => {
                format!("logprob_token_ids accepts at most {MAX_LOGPROB_TOKEN_IDS} elements")
            }
            Self::TokenIdsUnavailable => {
                "logprob_token_ids are not available in this model package; re-export to enable \
                 them"
                    .into()
            }
            Self::PromptOutOfRange => {
                format!("prompt_logprobs must be an integer from 0 through {MAX_TOP_LOGPROBS}")
            }
            Self::PromptLogprobsUnavailable => {
                "prompt logprobs are not available in this model package; export with \
                 --prompt-logprobs"
                    .into()
            }
        }
    }

    pub fn code(&self) -> &'static str {
        match self {
            Self::TopRequiresLogprobs
            | Self::TopOutOfRange
            | Self::TokenIdsRequireLogprobs
            | Self::TokenIdsTooMany
            | Self::PromptOutOfRange => "invalid_request",
            Self::UnavailableInPackage => "logprobs_unavailable",
            Self::TopExceedsPackage { .. } => "top_logprobs_out_of_range",
            Self::TokenIdsUnavailable => "logprob_token_ids_unavailable",
            Self::PromptLogprobsUnavailable => "prompt_logprobs_unavailable",
        }
    }

    /// The OpenAI-shaped 400 body this rejection maps to.
    pub fn openai_error(&self) -> Value {
        json!({
            "error": {
                "message": self.message(),
                "type": "invalid_request_error",
                "param": Value::Null,
                "code": self.code(),
            }
        })
    }
}

/// Validate only the protocol ranges and relationships of the logprob
/// controls. This runs before any package-surface or package-capability check,
/// so an invalid request keeps its `invalid_request` class even when the
/// package's declared producer is malformed or unproven.
pub fn validate_chat_logprobs_protocol(
    logprobs: Option<bool>,
    top_logprobs: Option<i64>,
    logprob_token_ids: Option<usize>,
    prompt_logprobs: Option<i64>,
) -> std::result::Result<(), LogprobRejection> {
    use LogprobRejection as R;
    if let Some(n) = prompt_logprobs {
        if !(0..=MAX_TOP_LOGPROBS as i64).contains(&n) {
            return Err(R::PromptOutOfRange);
        }
    }
    let ids = logprob_token_ids.unwrap_or(0);
    if ids > MAX_LOGPROB_TOKEN_IDS {
        return Err(R::TokenIdsTooMany);
    }
    if ids > 0 && logprobs != Some(true) {
        return Err(R::TokenIdsRequireLogprobs);
    }
    let top = match top_logprobs {
        None => 0,
        Some(n) if !(0..=MAX_TOP_LOGPROBS as i64).contains(&n) => return Err(R::TopOutOfRange),
        Some(n) => n as usize,
    };
    if top > 0 && logprobs != Some(true) {
        return Err(R::TopRequiresLogprobs);
    }
    Ok(())
}

/// Validate the chat-completions logprob controls against a package's
/// capability.
///
/// The order follows the reference: parse the protocol bounds first
/// (`helios/src/server/protocol/decode.rs::generation_logprobs`), then the
/// package's capability (`helios/src/server/request.rs`), so an out-of-range
/// integer is reported as such even on a package that could never serve it.
///
/// * `package_top` — the package's `K` (`LogprobGeometry::top_k`), or 0 for a
///   package without the buffers.
/// * `package_selection_ids` — the package carries `logprob_token_ids` /
///   `logprob_token_id_counts` (`LogprobGeometry::selection_ids`).
/// * `logprobs` — the request's `logprobs` flag, when present and non-null.
/// * `top_logprobs` — the raw integer when present and non-null (a negative
///   value is out of range, exactly like a non-integer on the wire).
/// * `logprob_token_ids` — the number of explicit ids requested, when present
///   and non-null (the caller parses, type-checks and de-duplicates the array;
///   this function checks the protocol width and the package capability).
/// * `prompt_logprobs` — the raw integer when present and non-null; no package
///   ember owns can serve it (`docs/41` §4), so every in-range value is refused
///   with the reference's re-export message.
///
/// `Ok(None)` means the request wants no logprobs and the response keeps
/// `choices[].logprobs` absent/null as today.
pub fn validate_chat_logprobs(
    package_top: usize,
    package_selection_ids: bool,
    logprobs: Option<bool>,
    top_logprobs: Option<i64>,
    logprob_token_ids: Option<usize>,
    prompt_logprobs: Option<i64>,
) -> std::result::Result<Option<LogprobPlan>, LogprobRejection> {
    use LogprobRejection as R;
    // Protocol ranges and relationships are decided before any package fact,
    // so an invalid request keeps its `invalid_request` class on every
    // package surface.
    validate_chat_logprobs_protocol(logprobs, top_logprobs, logprob_token_ids, prompt_logprobs)?;
    if prompt_logprobs.is_some() {
        // Prompt logprobs need `--prompt-logprobs` scored graphs and two
        // prompt buffers; no owned package has either (`docs/41` §4).
        return Err(R::PromptLogprobsUnavailable);
    }
    let ids = logprob_token_ids.unwrap_or(0);
    if ids > 0 && !package_selection_ids {
        return Err(R::TokenIdsUnavailable);
    }
    let top = top_logprobs.unwrap_or(0) as usize;
    if logprobs != Some(true) {
        return Ok(None);
    }
    if package_top == 0 {
        return Err(R::UnavailableInPackage);
    }
    if top > package_top {
        return Err(R::TopExceedsPackage { max: package_top });
    }
    Ok(Some(LogprobPlan {
        top,
        selection: ids > 0,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn binding(name: &str, dtype: &str, shape: &[u64]) -> BufferBinding {
        BufferBinding {
            name: name.into(),
            capacity: shape.iter().product::<u64>() * 4,
            dtype: dtype.into(),
            shape: shape.to_vec(),
            device: Some("device-352".into()),
            offset: Some(0),
            arena_selector: None,
        }
    }

    fn qad27_buffers() -> Vec<BufferBinding> {
        vec![
            binding("completion_records", "int64", &[2, 4, 8]),
            binding("completion_logprobs", "int32", &[2, 4, 8, 42]),
            binding("logprob_requested", "int32", &[4]),
            binding("admission_top_k", "int32", &[4]),
        ]
    }

    fn geom27() -> LogprobGeometry {
        LogprobGeometry::from_buffers(&qad27_buffers())
            .unwrap()
            .unwrap()
    }

    // ---- geometry ------------------------------------------------------

    #[test]
    fn qad27_geometry_is_k20() {
        let g = geom27();
        assert_eq!(
            g,
            LogprobGeometry {
                frames: 2,
                lanes: 4,
                positions: 8,
                fields: 42,
                top_k: 20,
                selection_ids: false,
            }
        );
        assert_eq!(g.frame_bytes(), 4 * 8 * 42 * 4);
        assert_eq!(g.table_bytes(), 2 * g.frame_bytes());
    }

    #[test]
    fn a_shallow_completion_table_sizes_the_logprob_positions() {
        // ABI-6 T=5: five token slots, so five logprob positions per lane.
        let shallow = vec![
            binding("completion_records", "int64", &[2, 4, 21]),
            binding("completion_logprobs", "int32", &[2, 4, 5, 42]),
            binding("logprob_requested", "int32", &[4]),
        ];
        let g = LogprobGeometry::from_buffers(&shallow).unwrap().unwrap();
        assert_eq!((g.positions, g.frames, g.lanes), (5, 2, 4));
        assert_eq!(g.frame_bytes(), 4 * 5 * 42 * 4);
        assert_eq!(g.table_bytes(), 2 * g.frame_bytes());

        // An eight-position frame beside a five-slot record would read
        // positions the record can never publish.
        let too_wide = vec![
            binding("completion_records", "int64", &[2, 4, 21]),
            binding("completion_logprobs", "int32", &[2, 4, 8, 42]),
            binding("logprob_requested", "int32", &[4]),
        ];
        let error = LogprobGeometry::from_buffers(&too_wide)
            .unwrap_err()
            .to_string();
        assert!(error.contains("5 token slot"), "{error}");
    }

    #[test]
    fn a_package_without_the_buffers_has_no_capability() {
        // The flarepack signature: records, masks, no logprob buffers (docs/41 §2.2).
        let flarepack = vec![
            binding("completion_records", "int64", &[2, 4, 24]),
            binding("sampling_grammar_mask", "int32", &[4, 7760]),
            binding("admission_top_k", "int32", &[4]),
        ];
        assert_eq!(LogprobGeometry::from_buffers(&flarepack).unwrap(), None);
    }

    #[test]
    fn a_widened_export_carries_selections() {
        let widened = vec![
            binding("completion_logprobs", "int32", &[2, 16, 8, 258]),
            binding("logprob_requested", "int32", &[16]),
            binding("logprob_token_ids", "int32", &[16, 128]),
            binding("logprob_token_id_counts", "int32", &[16]),
        ];
        let g = LogprobGeometry::from_buffers(&widened).unwrap().unwrap();
        assert!(g.selection_ids);
        assert_eq!(g.top_k, 20); // capped, not 129
    }

    #[test]
    fn malformed_capabilities_are_errors_not_silence() {
        let cases: Vec<(Vec<BufferBinding>, &str)> = vec![
            // output without the flag
            (
                vec![binding("completion_logprobs", "int32", &[2, 4, 8, 42])],
                "together",
            ),
            // wrong dtype
            (
                vec![
                    binding("completion_logprobs", "float32", &[2, 4, 8, 42]),
                    binding("logprob_requested", "int32", &[4]),
                ],
                "expected int32 shape",
            ),
            // three frames
            (
                vec![
                    binding("completion_logprobs", "int32", &[3, 4, 8, 42]),
                    binding("logprob_requested", "int32", &[4]),
                ],
                "expected int32 shape",
            ),
            // odd fields
            (
                vec![
                    binding("completion_logprobs", "int32", &[2, 4, 8, 41]),
                    binding("logprob_requested", "int32", &[4]),
                ],
                "even",
            ),
            // wider than the natural maximum without the selection buffers
            (
                vec![
                    binding("completion_logprobs", "int32", &[2, 4, 8, 44]),
                    binding("logprob_requested", "int32", &[4]),
                ],
                "4..=42",
            ),
            // flag lane count disagrees with the table
            (
                vec![
                    binding("completion_logprobs", "int32", &[2, 4, 8, 42]),
                    binding("logprob_requested", "int32", &[3]),
                ],
                "int32[4]",
            ),
            // selection buffers present but the table was not widened
            (
                vec![
                    binding("completion_logprobs", "int32", &[2, 4, 8, 42]),
                    binding("logprob_requested", "int32", &[4]),
                    binding("logprob_token_ids", "int32", &[4, 128]),
                    binding("logprob_token_id_counts", "int32", &[4]),
                ],
                "widened output storage",
            ),
            // selection buffers for a lane count the output table does not have
            (
                vec![
                    binding("completion_logprobs", "int32", &[2, 4, 8, 258]),
                    binding("logprob_requested", "int32", &[4]),
                    binding("logprob_token_ids", "int32", &[3, 128]),
                    binding("logprob_token_id_counts", "int32", &[4]),
                ],
                "int32[lanes, 128]",
            ),
            // counts table without a per-lane width
            (
                vec![
                    binding("completion_logprobs", "int32", &[2, 4, 8, 258]),
                    binding("logprob_requested", "int32", &[4]),
                    binding("logprob_token_ids", "int32", &[4, 128]),
                    binding("logprob_token_id_counts", "int32", &[4, 1]),
                ],
                "int32[lanes, 128]",
            ),
            // zero lanes: a table no request can address is malformed, not a
            // capability with an empty row set
            (
                vec![
                    binding("completion_logprobs", "int32", &[2, 0, 8, 42]),
                    binding("logprob_requested", "int32", &[0]),
                ],
                "lanes>0",
            ),
        ];
        for (buffers, needle) in cases {
            let err = LogprobGeometry::from_buffers(&buffers)
                .unwrap_err()
                .to_string();
            assert!(err.contains(needle), "{needle} not in {err}");
        }
    }

    #[test]
    fn row_word_index_is_bounds_checked() {
        let g = geom27();
        assert_eq!(g.row_word_index(0, 0, 0), Some(0));
        assert_eq!(g.row_word_index(0, 1, 0), Some(8 * 42));
        assert_eq!(g.row_word_index(1, 0, 0), Some(4 * 8 * 42));
        assert_eq!(g.row_word_index(0, 3, 7), Some((3 * 8 + 7) * 42));
        // Frame 1 must not be readable as frame 0 and vice versa.
        assert_eq!(g.row_word_index(2, 0, 0), None);
        assert_eq!(g.row_word_index(0, 4, 0), None);
        assert_eq!(g.row_word_index(0, 0, 8), None);
    }

    // ---- frame decode --------------------------------------------------

    /// A zeroed frame of the QAD 27B geometry with one lane's position 0 filled.
    struct Frame27 {
        words: Vec<i32>,
    }

    impl Frame27 {
        fn zero() -> Self {
            Self {
                words: vec![0i32; 4 * 8 * 42],
            }
        }
        fn put(&mut self, slot: usize, position: usize, field: usize, value: i32) {
            self.words[(slot * 8 + position) * 42 + field] = value;
        }
        fn put_choice(&mut self, slot: usize, position: usize, id: i32, lp: f32) {
            self.put(slot, position, 0, id);
            self.put(slot, position, 1, lp.to_bits() as i32);
        }
        fn put_alt(&mut self, slot: usize, position: usize, i: usize, id: i32, lp: f32) {
            self.put(slot, position, 2 + 2 * i, id);
            self.put(slot, position, 3 + 2 * i, lp.to_bits() as i32);
        }
        fn bytes(&self) -> Vec<u8> {
            self.words.iter().flat_map(|w| w.to_le_bytes()).collect()
        }
    }

    fn ordered_alternatives(k: usize) -> Vec<(i32, f32)> {
        // Strictly decreasing logprobs; ids arbitrary to prove order follows
        // the value, not the id.
        (0..k)
            .map(|i| (1000 - 3 * i as i32, -0.5 - i as f32))
            .collect()
    }

    fn fill_lane(frame: &mut Frame27, slot: usize, token: i32, alts: &[(i32, f32)]) {
        frame.put_choice(slot, 0, token, -1.25);
        for (i, &(id, lp)) in alts.iter().enumerate() {
            frame.put_alt(slot, 0, i, id, lp);
        }
    }

    #[test]
    fn decodes_the_chosen_token_and_all_twenty_alternatives() {
        let g = geom27();
        let mut frame = Frame27::zero();
        let alts = ordered_alternatives(20);
        fill_lane(&mut frame, 1, 42, &alts);
        let lanes = [LaneTokens::emitted(1, &[42])];
        let out = decode_frame(&frame.bytes(), &lanes, &g).unwrap();
        assert_eq!(out.len(), 1);
        let entry = &out[0][0];
        assert_eq!(entry.token, 42);
        assert_eq!(entry.logprob, -1.25);
        assert_eq!(entry.top.len(), 20);
        assert_eq!(entry.top[0], (1000, -0.5));
        assert_eq!(entry.top[19], (1000 - 57, -19.5));
    }

    #[test]
    fn a_short_list_ends_at_the_first_negative_id() {
        let g = geom27();
        let mut frame = Frame27::zero();
        // Two real alternatives, then -1, then a NaN the reader must not touch.
        frame.put_choice(2, 0, 7, -0.1);
        frame.put_alt(2, 0, 0, 9, -0.2);
        frame.put_alt(2, 0, 1, 4, -0.3);
        frame.put_alt(2, 0, 2, -1, 0.0);
        frame.put_alt(2, 0, 3, 5, f32::NAN);
        let out = decode_frame(&frame.bytes(), &[LaneTokens::emitted(2, &[7])], &g).unwrap();
        assert_eq!(out[0][0].top, vec![(9, -0.2), (4, -0.3)]);
    }

    #[test]
    fn zero_logprob_is_neutral_so_minus_zero_ties_by_id() {
        let g = geom27();
        let mut frame = Frame27::zero();
        frame.put_choice(0, 0, 1, 0.0);
        // -0.0 and +0.0 tie; the smaller id must come first for the pair to be
        // ordered (the reduction's sort key normalises signed zero).
        frame.put_alt(0, 0, 0, 11, -0.0);
        frame.put_alt(0, 0, 1, 12, 0.0);
        // The list must then terminate: an unwritten tail reads as (id 0,
        // 0.0) — a real alternative, unordered against this tie.
        frame.put_alt(0, 0, 2, -1, 0.0);
        let out = decode_frame(&frame.bytes(), &[LaneTokens::emitted(0, &[1])], &g).unwrap();
        assert_eq!(out[0][0].top, vec![(11, -0.0), (12, 0.0)]);
    }

    #[test]
    fn two_lanes_do_not_alias() {
        let g = geom27();
        let mut frame = Frame27::zero();
        // Lane 0's row is poison (NaN chosen, mismatched id); lane 1 is valid.
        frame.put_choice(0, 0, 5, f32::NAN);
        fill_lane(&mut frame, 1, 42, &ordered_alternatives(20));

        // Reading only lane 1 succeeds and never touches lane 0's words.
        let out = decode_frame(&frame.bytes(), &[LaneTokens::emitted(1, &[42])], &g).unwrap();
        assert_eq!(out[0][0].token, 42);

        // Reading lane 0 against its record fails on the NaN, not quietly.
        let err = decode_frame(&frame.bytes(), &[LaneTokens::emitted(0, &[5])], &g).unwrap_err();
        assert!(err.to_string().contains("missing its raw logprob"));
    }

    #[test]
    fn a_chosen_id_that_disagrees_with_the_record_fails() {
        let g = geom27();
        let mut frame = Frame27::zero();
        fill_lane(&mut frame, 3, 42, &ordered_alternatives(20));
        let err = decode_frame(&frame.bytes(), &[LaneTokens::emitted(3, &[43])], &g).unwrap_err();
        assert!(err.to_string().contains("missing its raw logprob"));
    }

    #[test]
    fn unordered_or_nan_alternatives_fail_instead_of_sorting() {
        let g = geom27();
        let cases: Vec<(&str, Vec<(i32, f32)>)> = vec![
            ("not ordered", vec![(1, -1.0), (2, -0.5)]),
            (
                "not ordered",
                vec![(9, -1.0), (5, -1.0), (6, -1.0)], // equal values, ids must rise
            ),
            (
                "not ordered",
                vec![(5, -1.0), (5, -1.0)], // duplicate id at equal value
            ),
            ("invalid generation", vec![(1, -1.0), (2, f32::NAN)]),
        ];
        for (needle, alts) in cases {
            let mut frame = Frame27::zero();
            fill_lane(&mut frame, 0, 8, &alts);
            let err =
                decode_frame(&frame.bytes(), &[LaneTokens::emitted(0, &[8])], &g).unwrap_err();
            assert!(err.to_string().contains(needle), "{}", err);
        }
    }

    #[test]
    fn narrow_frames_and_long_records_are_refused() {
        let g = geom27();
        let mut frame = Frame27::zero();
        fill_lane(&mut frame, 0, 1, &ordered_alternatives(20));
        let bytes = frame.bytes();

        // A truncated read (say the device copy came back short) is an extent
        // mismatch, never a partial decode.
        let err = decode_frame(&bytes[..bytes.len() - 4], &[], &g).unwrap_err();
        assert!(err.to_string().contains("extent mismatch"));

        // A record claiming more positions than the frame carries.
        let tokens = vec![1u32; 9];
        let err = decode_frame(&bytes, &[LaneTokens::emitted(0, &tokens)], &g).unwrap_err();
        assert!(err.to_string().contains("exceeds the frame"));

        // A slot outside the table.
        let err = decode_frame(&bytes, &[LaneTokens::emitted(4, &[1])], &g).unwrap_err();
        assert!(err.to_string().contains("outside a 4-lane"));
    }

    #[test]
    fn a_lane_with_no_tokens_has_no_entries() {
        let g = geom27();
        let frame = Frame27::zero();
        let out = decode_frame(&frame.bytes(), &[LaneTokens::emitted(2, &[])], &g).unwrap();
        assert!(out[0].is_empty());
    }

    // ---- explicit-id (selection) mode ----------------------------------

    /// A widened 4-lane geometry with `logprob_token_ids` (fields 258).
    fn geom_selected() -> LogprobGeometry {
        let buffers = vec![
            binding("completion_logprobs", "int32", &[2, 4, 8, 258]),
            binding("logprob_requested", "int32", &[4]),
            binding("logprob_token_ids", "int32", &[4, 128]),
            binding("logprob_token_id_counts", "int32", &[4]),
        ];
        LogprobGeometry::from_buffers(&buffers).unwrap().unwrap()
    }

    fn selected_frame(ids: &[(i32, f32)]) -> Vec<u8> {
        let mut words = vec![0i32; 4 * 8 * 258];
        // slot 1, position 0
        let base = 8 * 258;
        words[base] = 42; // chosen
        words[base + 1] = (-1.25f32).to_bits() as i32;
        for (i, &(id, lp)) in ids.iter().enumerate() {
            words[base + 2 + 2 * i] = id;
            words[base + 3 + 2 * i] = lp.to_bits() as i32;
        }
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    #[test]
    fn a_selection_is_returned_in_request_order_with_the_chosen_token_appended() {
        let g = geom_selected();
        // Deliberately not sorted: the package writes the requested order.
        let stored = [(900, -2.0), (100, -0.5)];
        let selection = [900u32, 100];
        let out = decode_frame(
            &selected_frame(&stored),
            &[LaneTokens::selected(1, &[42], &selection)],
            &g,
        )
        .unwrap();
        assert_eq!(out[0][0].token, 42);
        assert_eq!(out[0][0].top, vec![(900, -2.0), (100, -0.5), (42, -1.25)]);
    }

    #[test]
    fn a_selection_that_already_contains_the_chosen_token_is_not_duplicated() {
        let g = geom_selected();
        let stored = [(7, -0.5), (42, -1.25)];
        let out = decode_frame(
            &selected_frame(&stored),
            &[LaneTokens::selected(1, &[42], &[7, 42])],
            &g,
        )
        .unwrap();
        assert_eq!(out[0][0].top, vec![(7, -0.5), (42, -1.25)]);
    }

    #[test]
    fn a_selection_that_the_package_did_not_store_fails() {
        let g = geom_selected();
        let stored = [(900, -2.0), (100, -0.5)];
        let err = decode_frame(
            &selected_frame(&stored),
            &[LaneTokens::selected(1, &[42], &[900, 101])],
            &g,
        )
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("does not match the requested selection"),
            "{err}"
        );
    }

    #[test]
    fn a_selection_on_a_narrow_package_is_refused() {
        let g = geom27();
        let mut frame = Frame27::zero();
        fill_lane(&mut frame, 0, 8, &ordered_alternatives(20));
        let err = decode_frame(
            &frame.bytes(),
            &[LaneTokens::selected(0, &[8], &[1000])],
            &g,
        )
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("requires logprob_token_ids in the package"),
            "{err}"
        );
    }

    #[test]
    fn a_selection_wider_than_the_table_fails() {
        let g = geom_selected();
        // 129 ids is beyond MAX_LOGPROB_TOKEN_IDS even though fields allow 128.
        let selection: Vec<u32> = (0..129).collect();
        let err = decode_frame(
            &selected_frame(&[]),
            &[LaneTokens::selected(1, &[42], &selection)],
            &g,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("exceeds the copied width"),
            "{err}"
        );
    }

    // ---- table slicing and flags ---------------------------------------

    #[test]
    fn frame_slice_selects_the_live_half() {
        let g = geom27();
        let mut table = vec![0u8; g.table_bytes()];
        // Frame 1, lane 2, position 0, chosen id 77.
        let at = g.row_word_index(1, 2, 0).unwrap() * 4;
        table[at..at + 4].copy_from_slice(&77i32.to_le_bytes());
        let frame = frame_slice(&table, &g, 1).unwrap();
        assert_eq!(frame.len(), g.frame_bytes());
        let word = i32::from_le_bytes(frame[(2 * 8) * 42 * 4..][..4].try_into().unwrap());
        assert_eq!(word, 77);
        assert!(frame_slice(&table, &g, 2).is_err());
        let short = &table[..table.len() - 1];
        assert!(frame_slice(short, &g, 0).is_err());
    }

    #[test]
    fn flags_cover_the_whole_table_and_clear_every_other_lane() {
        let flags = flag_bytes(4, &[1, 3]).unwrap();
        assert_eq!(flags.len(), 16);
        let words: Vec<i32> = flags
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(words, vec![0, 1, 0, 1]);
        assert!(flag_bytes(4, &[4]).is_err());
    }

    // ---- response mapping ----------------------------------------------

    fn vocab_bytes(id: u32) -> Option<Vec<u8>> {
        match id {
            42 => Some(b" red".to_vec()),
            1000 => Some(vec![0xe2, 0x96, 0x88]), // valid UTF-8 block
            1001 => Some(vec![0xff, 0xfe]),       // invalid UTF-8
            _ => None,
        }
    }

    #[test]
    fn chat_content_matches_the_reference_shape() {
        let entry = TokenLogprob {
            token: 42,
            logprob: -1.25,
            top: vec![(1000, -0.5), (1001, -0.75), (42, -1.25)],
        };
        let value = chat_content(
            &[entry],
            ResponseOptions {
                top: 2,
                token_ids: false,
                selection: false,
            },
            &vocab_bytes,
        )
        .unwrap();
        let content = value["content"].as_array().unwrap();
        assert_eq!(content.len(), 1);
        assert_eq!(content[0]["token"], " red");
        assert_eq!(content[0]["logprob"], -1.25);
        assert_eq!(content[0]["bytes"], serde_json::json!([32, 114, 101, 100]));
        let top = content[0]["top_logprobs"].as_array().unwrap();
        // Truncation to the request's top; the chosen token is not appended.
        assert_eq!(top.len(), 2);
        assert_eq!(top[0]["token"], "\u{2588}");
        // A byte-fallback piece: lossy text, authoritative bytes.
        assert_eq!(top[1]["token"], "\u{fffd}\u{fffd}");
        assert_eq!(top[1]["bytes"], serde_json::json!([255, 254]));
    }

    #[test]
    fn token_ids_render_as_the_reference_does() {
        let entry = TokenLogprob {
            token: 42,
            logprob: -1.25,
            top: vec![(1000, -0.5)],
        };
        let value = chat_content(
            &[entry],
            ResponseOptions {
                top: 1,
                token_ids: true,
                selection: false,
            },
            &vocab_bytes,
        )
        .unwrap();
        assert_eq!(value["content"][0]["token"], "token_id:42");
        assert_eq!(
            value["content"][0]["top_logprobs"][0]["token"],
            "token_id:1000"
        );
        // The bytes stay authoritative even when the text is an id.
        assert_eq!(
            value["content"][0]["bytes"],
            serde_json::json!([32, 114, 101, 100])
        );
    }

    #[test]
    fn a_selection_returns_every_stored_pair_not_a_ranked_top() {
        // The decoder appends the chosen token to a selection; the response
        // must not truncate that list to `top`.
        let entry = TokenLogprob {
            token: 42,
            logprob: -1.25,
            top: vec![(1000, -0.5), (1001, -0.9), (42, -1.25)],
        };
        let value = chat_content(
            &[entry],
            ResponseOptions {
                top: 0,
                token_ids: false,
                selection: true,
            },
            &vocab_bytes,
        )
        .unwrap();
        assert_eq!(
            value["content"][0]["top_logprobs"]
                .as_array()
                .unwrap()
                .len(),
            3
        );
    }

    #[test]
    fn top_zero_returns_the_chosen_entry_with_an_empty_list() {
        let entry = TokenLogprob {
            token: 42,
            logprob: -1.25,
            top: vec![(1000, -0.5)],
        };
        let value = chat_content(
            &[entry],
            ResponseOptions {
                top: 0,
                token_ids: false,
                selection: false,
            },
            &vocab_bytes,
        )
        .unwrap();
        assert_eq!(value["content"][0]["top_logprobs"], serde_json::json!([]));
    }

    #[test]
    fn an_unknown_token_id_fails_the_response() {
        let entry = TokenLogprob {
            token: 9,
            logprob: -1.0,
            top: vec![],
        };
        assert!(chat_content(
            &[entry],
            ResponseOptions {
                top: 0,
                token_ids: false,
                selection: false,
            },
            &vocab_bytes,
        )
        .is_err());
    }

    // ---- request contract ----------------------------------------------

    #[test]
    fn the_request_contract_matches_the_reference_rules() {
        use LogprobRejection as R;
        let v = |logprobs, top, ids, prompt| {
            validate_chat_logprobs(20, false, logprobs, top, ids, prompt)
        };

        // Absent, null-adjacent and disabled forms all mean "no logprobs".
        assert_eq!(v(None, None, None, None).unwrap(), None);
        assert_eq!(v(Some(false), None, None, None).unwrap(), None);
        assert_eq!(v(Some(false), Some(0), None, None).unwrap(), None);

        // Enabled on a supported package, with and without alternatives.
        assert_eq!(
            v(Some(true), None, None, None).unwrap(),
            Some(LogprobPlan {
                top: 0,
                selection: false
            })
        );
        assert_eq!(
            v(Some(true), Some(20), None, None).unwrap(),
            Some(LogprobPlan {
                top: 20,
                selection: false
            })
        );

        // Protocol bounds.
        assert_eq!(v(Some(true), Some(21), None, None), Err(R::TopOutOfRange));
        assert_eq!(v(Some(true), Some(-1), None, None), Err(R::TopOutOfRange));
        assert_eq!(v(None, Some(1), None, None), Err(R::TopRequiresLogprobs));
        assert_eq!(
            v(Some(false), Some(5), None, None),
            Err(R::TopRequiresLogprobs)
        );

        // Package bounds.
        // The protocol range is checked before the package's own maximum (the
        // reference parses 0..=20 first, then compares with the package).
        assert_eq!(
            validate_chat_logprobs(20, false, Some(true), Some(21), None, None),
            Err(R::TopOutOfRange)
        );
        assert_eq!(
            validate_chat_logprobs(20, false, Some(true), Some(20), None, None).unwrap(),
            Some(LogprobPlan {
                top: 20,
                selection: false
            })
        );
        // A narrow package (K=5 from a 12-field table) truncates nothing silently.
        assert_eq!(
            validate_chat_logprobs(5, false, Some(true), Some(6), None, None),
            Err(R::TopExceedsPackage { max: 5 })
        );
        assert_eq!(
            validate_chat_logprobs(5, false, Some(true), Some(5), None, None).unwrap(),
            Some(LogprobPlan {
                top: 5,
                selection: false
            })
        );

        // The unsupported package is a 400, not a silent null.
        assert_eq!(
            validate_chat_logprobs(0, false, Some(true), Some(0), None, None),
            Err(R::UnavailableInPackage)
        );
        assert_eq!(
            validate_chat_logprobs(0, false, Some(true), None, None, None),
            Err(R::UnavailableInPackage)
        );

        // Explicit selections: no owned package has the buffers, but a
        // widened one must be honoured; the protocol width is 128.
        assert_eq!(
            v(Some(true), None, Some(1), None),
            Err(R::TokenIdsUnavailable)
        );
        assert_eq!(
            v(None, None, Some(1), None),
            Err(R::TokenIdsRequireLogprobs)
        );
        assert_eq!(
            v(Some(true), None, Some(MAX_LOGPROB_TOKEN_IDS + 1), None),
            Err(R::TokenIdsTooMany)
        );
        assert_eq!(
            validate_chat_logprobs(20, true, Some(true), None, Some(3), None).unwrap(),
            Some(LogprobPlan {
                top: 0,
                selection: true
            })
        );

        // Prompt logprobs: the protocol range is checked first, then the
        // package capability (none of ours has scored graphs).
        assert_eq!(
            v(None, None, None, Some(0)),
            Err(R::PromptLogprobsUnavailable)
        );
        assert_eq!(
            v(Some(true), Some(5), None, Some(20)),
            Err(R::PromptLogprobsUnavailable)
        );
        assert_eq!(v(None, None, None, Some(21)), Err(R::PromptOutOfRange));
        assert_eq!(v(None, None, None, Some(-1)), Err(R::PromptOutOfRange));
    }

    #[test]
    fn protocol_ranges_are_decided_before_any_package_capability() {
        use LogprobRejection as R;
        let p = |logprobs, top, ids, prompt| {
            validate_chat_logprobs_protocol(logprobs, top, ids, prompt)
        };
        assert_eq!(p(Some(true), Some(21), None, None), Err(R::TopOutOfRange));
        assert_eq!(p(Some(true), Some(-1), None, None), Err(R::TopOutOfRange));
        assert_eq!(p(Some(true), Some(5), None, None), Ok(()));
        assert_eq!(p(None, Some(1), None, None), Err(R::TopRequiresLogprobs));
        assert_eq!(
            p(Some(true), None, Some(MAX_LOGPROB_TOKEN_IDS + 1), None),
            Err(R::TokenIdsTooMany)
        );
        assert_eq!(
            p(None, None, Some(1), None),
            Err(R::TokenIdsRequireLogprobs)
        );
        assert_eq!(p(None, None, None, Some(21)), Err(R::PromptOutOfRange));
        assert_eq!(p(None, None, None, Some(-1)), Err(R::PromptOutOfRange));
        assert_eq!(p(None, None, None, Some(0)), Ok(()));
    }

    #[test]
    fn rejections_map_to_openai_shaped_400_bodies() {
        let body = LogprobRejection::UnavailableInPackage.openai_error();
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert_eq!(body["error"]["code"], "logprobs_unavailable");
        assert_eq!(
            body["error"]["message"],
            "logprobs are not available in this model package"
        );
        assert_eq!(body["error"]["param"], Value::Null);
        let body = LogprobRejection::TopExceedsPackage { max: 20 }.openai_error();
        assert_eq!(
            body["error"]["message"],
            "top_logprobs exceeds this package's maximum of 20"
        );
    }
    #[test]
    fn geometry_requires_the_declared_table_and_flag_extent() {
        let mut buffers = qad27_buffers();
        if let Some(b) = buffers.iter_mut().find(|b| b.name == "completion_logprobs") {
            b.capacity -= 4;
        }
        let error = LogprobGeometry::from_buffers(&buffers)
            .unwrap_err()
            .to_string();
        assert!(error.contains("capacity"), "{error}");

        let mut buffers = qad27_buffers();
        if let Some(b) = buffers.iter_mut().find(|b| b.name == "logprob_requested") {
            b.capacity = 8;
        }
        let error = LogprobGeometry::from_buffers(&buffers)
            .unwrap_err()
            .to_string();
        assert!(error.contains("logprob_requested capacity"), "{error}");
    }

    #[test]
    fn decode_refuses_ids_outside_the_signed_vocabulary() {
        let g = geom27();
        let mut frame = Frame27::zero();
        let alts = ordered_alternatives(2);
        fill_lane(&mut frame, 0, 42, &alts);
        frame.put_alt(0, 0, 2, -1, 0.0);
        let lanes = [LaneTokens::emitted(0, &[42])];
        assert!(decode_frame_bounded(&frame.bytes(), &lanes, &g, Some(42)).is_err());
        assert!(decode_frame_bounded(&frame.bytes(), &lanes, &g, Some(1001)).is_ok());

        let mut frame = Frame27::zero();
        frame.put_choice(0, 0, 7, -0.1);
        frame.put_alt(0, 0, 0, 99, -0.2);
        frame.put_alt(0, 0, 1, -1, 0.0);
        let lanes = [LaneTokens::emitted(0, &[7])];
        let error = decode_frame_bounded(&frame.bytes(), &lanes, &g, Some(99))
            .unwrap_err()
            .to_string();
        assert!(error.contains("outside the package vocabulary"), "{error}");
    }

    #[test]
    fn chat_content_wire_matches_chat_content_bytes_and_errors() {
        let vocab: std::collections::HashMap<u32, Vec<u8>> = [
            (1u32, b"hello".to_vec()),
            (2u32, b" \"world\"\n".to_vec()),
            (3u32, vec![0xff, 0xfe, b'a']),
            (4u32, "αβγ".as_bytes().to_vec()),
        ]
        .into_iter()
        .collect();
        let entries = vec![
            TokenLogprob {
                token: 1,
                logprob: -0.1f32,
                top: vec![(1, -0.1), (2, -0.5), (3, f32::NAN), (4, -0.0)],
            },
            TokenLogprob {
                token: 3,
                logprob: f32::INFINITY,
                top: vec![(4, f32::NEG_INFINITY), (2, -1.25)],
            },
        ];
        for token_ids in [false, true] {
            for selection in [false, true] {
                for top in [0usize, 2, 20] {
                    let opts = ResponseOptions {
                        top,
                        token_ids,
                        selection,
                    };
                    let dom =
                        chat_content(&entries, opts, &|id| vocab.get(&id).cloned()).expect("dom");
                    let wire =
                        chat_content_wire(&entries, opts, |id| vocab.get(&id).map(Vec::as_slice))
                            .expect("wire");
                    assert_eq!(
                        serde_json::to_string(&wire).expect("serialize wire"),
                        dom.to_string(),
                        "mismatch for {opts:?}"
                    );
                }
            }
        }
        assert_eq!(
            serde_json::to_string(&ChatContentWire::empty(|_: u32| None)).expect("empty"),
            r#"{"content":[]}"#
        );
        let bad = vec![TokenLogprob {
            token: 1,
            logprob: -0.1,
            top: vec![(999, -0.2)],
        }];
        let opts = ResponseOptions {
            top: 1,
            token_ids: false,
            selection: false,
        };
        let err_dom = chat_content(&bad, opts, &|id| vocab.get(&id).cloned())
            .unwrap_err()
            .to_string();
        let err_wire = chat_content_wire(&bad, opts, |id| vocab.get(&id).map(Vec::as_slice))
            .err()
            .expect("missing token must error")
            .to_string();
        assert_eq!(err_wire, err_dom);
    }

    #[test]
    fn chat_content_wire_write_json_into_matches_serde_and_dom_exhaustively() {
        let mut vocab: std::collections::HashMap<u32, Vec<u8>> = std::collections::HashMap::new();
        // Every single byte 0x00..=0xFF individually and embedded inside an 18-byte span
        // (exercising both SWAR 8-byte lanes and scalar tails, valid ASCII, C0 controls,
        // quotes/backslashes, and invalid UTF-8 lead/continuation bytes).
        for b in 0u8..=255 {
            vocab.insert(u32::from(b), vec![b]);
            let mut wide = b"prefix_0".to_vec();
            wide.push(b);
            wide.extend_from_slice(b"_suffix_9");
            vocab.insert(256 + u32::from(b), wide);
        }
        // Empty, valid multi-byte UTF-8, mixed valid+invalid UTF-8, and overlong/truncated sequences.
        vocab.insert(600, Vec::new());
        vocab.insert(
            601,
            "hello \"world\" \\ \t\n\r\x08\x0c\x00\x1f"
                .as_bytes()
                .to_vec(),
        );
        vocab.insert(
            602,
            "αβγ 日本語 🚀 plain_ascii_1234567890".as_bytes().to_vec(),
        );
        vocab.insert(
            603,
            vec![0xf0, 0x9f, 0x98, b'"', 0xff, 0xfe, b'\\', 0x01, b'z'],
        );
        vocab.insert(604, vec![0xc0, 0xaf, 0xe0, 0x80, 0x80, 0xed, 0xa0, 0x80]);

        let lps = [
            0.0f32,
            -0.0f32,
            -0.123_456_7,
            -1.5e-38,
            -1.0e20,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::NAN,
        ];
        let mut entries = Vec::new();
        for id in 0u32..=511 {
            let lp = lps[(id as usize) % lps.len()];
            let alt0 = (id + 1) % 512;
            let alt1 = 600 + (id % 5);
            entries.push(TokenLogprob {
                token: id,
                logprob: lp,
                top: vec![(alt0, -0.5), (alt1, lps[((id + 3) as usize) % lps.len()])],
            });
        }

        for token_ids in [false, true] {
            for selection in [false, true] {
                for top in [0usize, 1, 20] {
                    let opts = ResponseOptions {
                        top,
                        token_ids,
                        selection,
                    };
                    let wire =
                        chat_content_wire(&entries, opts, |id| vocab.get(&id).map(Vec::as_slice))
                            .expect("wire");
                    let mut direct = Vec::new();
                    wire.write_json_into(&mut direct);
                    let via_serde = serde_json::to_vec(&wire).expect("serde");
                    assert_eq!(direct, via_serde, "direct != serde for {opts:?}");
                }
            }
        }
        // Spot-check against full Value DOM as well.
        let opts = ResponseOptions {
            top: 2,
            token_ids: false,
            selection: false,
        };
        let subset = &entries[..32];
        let dom = chat_content(subset, opts, &|id| vocab.get(&id).cloned()).expect("dom");
        let wire =
            chat_content_wire(subset, opts, |id| vocab.get(&id).map(Vec::as_slice)).expect("wire");
        let mut direct = Vec::new();
        wire.write_json_into(&mut direct);
        assert_eq!(String::from_utf8(direct).unwrap(), dom.to_string());

        let mut empty_buf = Vec::new();
        ChatContentWire::empty(|_: u32| None).write_json_into(&mut empty_buf);
        assert_eq!(empty_buf, br#"{"content":[]}"#);
    }

    #[test]
    fn decode_frame_bounded_fast_order_matches_tiebreak_across_special_floats() {
        let scores = [
            f32::INFINITY,
            1.0f32,
            0.0f32,
            -0.0f32,
            -f32::from_bits(1),
            -0.5f32,
            f32::NEG_INFINITY,
        ];
        let g = LogprobGeometry {
            frames: 2,
            lanes: 1,
            positions: 1,
            fields: 6,
            top_k: 2,
            selection_ids: false,
        };
        for &a_lp in &scores {
            for &b_lp in &scores {
                for (a_id, b_id) in [(5u32, 6u32), (5, 5), (6, 5)] {
                    let mut frame = vec![0u8; g.frame_bytes()];
                    let words: [i32; 6] = [
                        5,
                        (-0.1f32).to_bits() as i32,
                        a_id as i32,
                        a_lp.to_bits() as i32,
                        b_id as i32,
                        b_lp.to_bits() as i32,
                    ];
                    for (idx, w) in words.iter().enumerate() {
                        frame[idx * 4..idx * 4 + 4].copy_from_slice(&w.to_le_bytes());
                    }
                    let lanes = [LaneTokens::emitted(0, &[5])];
                    let got_ok = decode_frame_bounded(&frame, &lanes, &g, Some(100)).is_ok();
                    let want_ok = crate::tiebreak::ordered_after((a_id, a_lp), (b_id, b_lp));
                    assert_eq!(
                        got_ok, want_ok,
                        "order mismatch for ({a_id}, {a_lp:?}) -> ({b_id}, {b_lp:?})"
                    );
                }
            }
        }
    }
}
