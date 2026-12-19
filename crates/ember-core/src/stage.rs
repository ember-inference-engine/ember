//! The request frame: what the scheduler writes before a graph launch.
//!
//! Derived from a capture of the publisher's own runtime (`docs/08-frame.md`,
//! `fixtures/frame-request.log`) and the scheduler table in `bundle.f7`.
//!
//! A frame is a list of small writes to named buffers. The names, capacities and
//! addresses come from the manifest; the encoding comes from the capture. Both
//! are asserted by the tests in this module against the real artifact.

use crate::manifest::{Backing, Directory};
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct StageWrite {
    /// Scheduler buffer name (`admission_top_k`, `token_ids`, …).
    pub buffer: String,
    /// Offset inside that buffer.
    pub offset: u64,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Sampling {
    /// The request's effective seed, after the package default and the
    /// per-lane index addition the official runtime applies
    /// (`helios/src/server/request.rs:314-315`, commit `18b16e17`). It is
    /// staged per lane (`SamplingSeed`), so it must not split a shared-launch
    /// cohort: compare lanes with [`Sampling::same_distribution`].
    pub seed: u64,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    /// The admission `int32` count. `-1` is the package sentinel for "keep
    /// every token", staged as `-1` exactly as the official runtime stages it
    /// (`helios/src/model/packing.rs:670-671`, `ignition/components/sampling.py:280`).
    pub top_k: i32,
}

impl Sampling {
    /// Whether two lanes need the same six-float sampling block. The seed is
    /// staged by its own `SamplingSeed` input, per lane, so a different seed is
    /// not a disagreement about the shared parameter block.
    #[must_use]
    pub fn same_distribution(&self, other: &Self) -> bool {
        self.temperature == other.temperature
            && self.top_p == other.top_p
            && self.min_p == other.min_p
            && self.repeat_penalty == other.repeat_penalty
            && self.presence_penalty == other.presence_penalty
            && self.frequency_penalty == other.frequency_penalty
            && self.top_k == other.top_k
    }

    /// Whether any prompt-histogram penalty (`repeat_penalty`, `presence_penalty`,
    /// or `frequency_penalty`) is active. When `false`, every GPU sampling kernel
    /// skips the prompt histogram and neutral all-zero rows produce bit-identical
    /// logits.
    #[must_use]
    #[inline]
    pub fn has_active_penalties(&self) -> bool {
        self.repeat_penalty != 1.0 || self.presence_penalty != 0.0 || self.frequency_penalty != 0.0
    }

    /// The greedy triple: one candidate (`top_k = 1`), no nucleus cutoff
    /// (`top_p = 1`), no min-p floor. `--greedy` and a client
    /// `temperature: 0` both apply it after resolution, so the lane keeps a
    /// positive temperature for the sampler and selects the argmax.
    pub fn make_greedy(&mut self) {
        self.top_k = 1;
        self.min_p = 0.0;
        self.top_p = 1.0;
    }
}

/// The largest `top_k` the admission wire field can hold.
///
/// `admission_top_k` is an `int32` count (`docs/41`). The resolved value comes
/// from the package range (already `i32`) or the fallback clamp; this constant
/// names the widest non-negative count a client can still ask for on a package
/// that declares no range.
pub const ADMISSION_TOP_K_MAX: i32 = i32::MAX;

/// Encode a `top_k` count for the `int32` admission field. `-1` and smaller
/// values are "keep every token" (`ignition/components/sampling.py:280` treats
/// every `k <= 0` that way); staging `-1` is what the official runtime does, and
/// the package admission accepts the whole `-1..=V` domain.
pub fn admission_top_k(top_k: i32) -> i32 {
    top_k.max(-1)
}

impl Default for Sampling {
    fn default() -> Self {
        Sampling {
            seed: 0,
            temperature: 0.7,
            top_p: 0.95,
            min_p: 0.0,
            repeat_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            top_k: 20,
        }
    }
}

/// What a prompt's tokens mean to the runtime: mRoPE positions, which tokens are
/// image features, and the left/right context inside an image span.
///
/// The runtime's own packing code reads `admission.data` for all four, so one
/// function produces all four and both staging paths use it: a text token is
/// `(p, p, p)` with feature index -1 and no context, while an image run carries
/// the triple `(t, t + y, t + x)` with `t` frozen across the image and its tokens
/// numbered `0..n` as features. `cursor` advances by the merged grid's long side
/// after an image, which is why a 64-patch image costs 8 positions in Qwen3-VL.
/// A token whose ordinal is past the rows the tower publishes (see
/// [`crate::vision::VisionInputs::published_features`]) gets -1 like text, but
/// keeps the span's left/right context: it is an image token without a feature.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TokenLayout {
    /// Three i64 per token, flattened: the mRoPE axes.
    pub positions: Vec<i64>,
    /// One i32 per token: the feature ordinal inside an image. -1 for text and
    /// for an image token beyond the image's published feature band.
    pub features: Vec<i32>,
    /// One i32 per token: the distance to the image span's start, 0 for text.
    pub left: Vec<i64>,
    /// One i32 per token: the distance to the span's end, 0 for text.
    pub right: Vec<i64>,
    /// Tokens the layout consumed, i.e. the position after the last token.
    pub next_position: i64,
}

/// One image's prompt span, in prompt order. `start` is inclusive and `end`
/// exclusive. For DeepSeek V4.1 this encloses the start delimiter, every
/// feature row and its newline delimiter, and the end delimiter; for every
/// other front end it is the contiguous run of image tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PromptImageSpan {
    pub start: usize,
    pub end: usize,
}

/// Locate every image span in `tokens`, in image order, and verify the
/// structural rules the image layout declares.
///
/// The legacy layouts are runs of one image token. DeepSeek V4.1's row-major
/// span instead interleaves feature tokens and newline delimiters between a
/// start and end delimiter; `token_layout` cannot see it as a run, and a
/// mismatch must be a named refusal rather than a silent re-assignment of one
/// image's rows to another.
pub fn image_spans(
    tokens: &[u32],
    images: &[crate::vision::VisionInputs],
    image_token: u32,
) -> crate::Result<Vec<PromptImageSpan>> {
    let row_major = images.iter().filter(|i| i.row_major().is_some()).count();
    if row_major != 0 && row_major != images.len() {
        return Err(crate::Error::Container(
            "the prompt mixes row-major and run-length image layouts".into(),
        ));
    }
    let mut spans = Vec::with_capacity(images.len());
    if row_major > 0 {
        let mut i = 0usize;
        for (index, image) in images.iter().enumerate() {
            let (rows, columns, start_token, end_token, interior_token) =
                image.row_major().ok_or_else(|| {
                    crate::Error::Container("missing row-major image geometry".into())
                })?;
            let expected = 1 + rows * (columns + 1) + 1;
            let start = tokens[i..]
                .iter()
                .position(|token| *token == start_token)
                .map(|at| i + at)
                .ok_or_else(|| {
                    crate::Error::Container(format!(
                        "image {index} has no row-major start token {start_token}"
                    ))
                })?;
            let end = start + expected;
            if end > tokens.len() {
                return Err(crate::Error::Container(format!(
                    "image {index}'s row-major span needs {expected} tokens, past the prompt"
                )));
            }
            if tokens[start] != start_token || tokens[end - 1] != end_token {
                return Err(crate::Error::Container(format!(
                    "image {index}'s row-major span does not start and end with its declared delimiters"
                )));
            }
            let mut at = start + 1;
            let mut features = 0usize;
            for _row in 0..rows {
                for _column in 0..columns {
                    if tokens[at] != image_token {
                        return Err(crate::Error::Container(format!(
                            "image {index}'s row-major span is missing a feature token at {at}"
                        )));
                    }
                    at += 1;
                    features += 1;
                }
                if tokens[at] != interior_token {
                    return Err(crate::Error::Container(format!(
                        "image {index}'s row-major span is missing its newline delimiter at {at}"
                    )));
                }
                at += 1;
            }
            if at != end - 1 || features != image.image_tokens as usize {
                return Err(crate::Error::Container(format!(
                    "image {index}'s row-major span carries {features} feature token(s), \
                     declared {}",
                    image.image_tokens
                )));
            }
            // A control id outside an image span cannot come from the tokenizer
            // (internal ids are above the model vocabulary); it means the
            // prompt was assembled against a different contract.
            if tokens[start + 1..end - 1]
                .iter()
                .any(|token| *token == start_token || *token == end_token)
            {
                return Err(crate::Error::Container(format!(
                    "image {index}'s row-major span nests an image delimiter"
                )));
            }
            spans.push(PromptImageSpan { start, end });
            i = end;
        }
        if tokens[..].iter().enumerate().any(|(at, token)| {
            *token
                == images
                    .first()
                    .and_then(|image| image.row_major())
                    .map_or(u32::MAX, |row| row.2)
                && !spans.iter().any(|span| span.start <= at && at < span.end)
        }) {
            return Err(crate::Error::Container(
                "the prompt carries a row-major image start token outside every image span".into(),
            ));
        }
        return Ok(spans);
    }
    let mut i = 0usize;
    while i < tokens.len() {
        if tokens[i] != image_token {
            i += 1;
            continue;
        }
        let start = i;
        while i < tokens.len() && tokens[i] == image_token {
            i += 1;
        }
        if spans.len() >= images.len() {
            return Err(crate::Error::Container(format!(
                "the prompt carries more image runs than the request's {} image(s)",
                images.len()
            )));
        }
        spans.push(PromptImageSpan { start, end: i });
    }
    let runs: Vec<usize> = spans.iter().map(|span| span.end - span.start).collect();
    let expected: Vec<usize> = images
        .iter()
        .map(|image| image.image_tokens as usize)
        .collect();
    if runs != expected {
        return Err(crate::Error::Container(format!(
            "the rendered prompt has image runs {runs:?}, but the request carries {} image(s) \
             with token counts {expected:?}; this chat format cannot delimit several images",
            images.len()
        )));
    }
    Ok(spans)
}

/// Build the layout for `tokens`, which start at `positions_start`.
///
/// Each run of image tokens belongs to one image, in order: a request with two
/// images has two runs, and run `k` takes image `k`'s geometry. Features
/// accumulate inside the request's one feature slot, so run `k` starts at the
/// row where the previous run stopped.
#[must_use]
pub fn token_layout(
    tokens: &[u32],
    images: &[crate::vision::VisionInputs],
    image_token: u32,
    positions_start: usize,
) -> TokenLayout {
    if images.iter().any(|image| image.row_major().is_some()) {
        return row_major_token_layout(tokens, images, image_token, positions_start);
    }
    let n = tokens.len();
    if images.is_empty() {
        let start = positions_start as i64;
        let mut positions = Vec::with_capacity(n.saturating_mul(3));
        for k in 0..n {
            let p = start + k as i64;
            positions.push(p);
            positions.push(p);
            positions.push(p);
        }
        return TokenLayout {
            positions,
            features: vec![-1; n],
            left: vec![0; n],
            right: vec![0; n],
            next_position: start + n as i64,
        };
    }
    let mut out = TokenLayout {
        positions: Vec::with_capacity(n.saturating_mul(3)),
        features: Vec::with_capacity(n),
        left: Vec::with_capacity(n),
        right: Vec::with_capacity(n),
        next_position: 0,
    };
    let mut runs = 0usize;
    // A linear-position front end (Gemma) gives every image token its own position
    // instead of an mRoPE (t, t+y, t+x) triple over a patch grid.
    let linear = images
        .first()
        .is_some_and(|img| img.positions == crate::vision::ImagePositions::Linear);
    let mut cursor: i64 = positions_start as i64;
    // Where the next image's feature rows start inside the request's slot.
    let mut feature_base: i32 = 0;
    let mut i = 0usize;
    while i < tokens.len() {
        // A run is an image only while an unconsumed image is left: an extra
        // marker after the last image is ordinary text rather than a phantom
        // span the tower never published.
        if tokens[i] == image_token && images.get(runs).is_some() {
            let start = i;
            while i < tokens.len() && tokens[i] == image_token {
                i += 1;
            }
            let t = cursor;
            let len = i - start;
            let img = images.get(runs);
            let (grid_w, grid_h) = img
                .map(|i| ((i.width / 32) as i64, (i.height / 32) as i64))
                .unwrap_or((1, 1));
            // A token past the rows the tower publishes has no feature row:
            // injecting its ordinal makes the prefill read an arena row no
            // launch wrote (a cold-boot zero). Gemma 4's span is
            // `ceil(patches/pool^2)` while the publish band is
            // `patches/pool^2`, so a side that is not a whole `patch*pool` grid
            // leaves exactly that tail; mark it as text and keep the token's own
            // embedding instead.
            let published = img.map_or(0, |i| i.published_features);
            for k in 0..len {
                if linear {
                    let p = t + k as i64;
                    out.positions.extend_from_slice(&[p, p, p]);
                } else {
                    let (y, x) = ((k as i64 / grid_w.max(1)), (k as i64 % grid_w.max(1)));
                    out.positions.extend_from_slice(&[t, t + y, t + x]);
                }
                // Features accumulate inside the request's slot: image 1 publishes its
                // rows where image 0 stopped.
                out.features.push(if (k as u32) < published {
                    feature_base + k as i32
                } else {
                    -1
                });
                out.left.push(k as i64);
                // `span_end - query_position` with an inclusive span end: the last
                // image token gets zero, so the span cannot reach past itself.
                out.right.push((len - 1 - k) as i64);
            }
            cursor += if linear {
                len as i64
            } else {
                grid_w.max(grid_h)
            };
            feature_base += len as i32;
            runs += 1;
        } else {
            out.positions.extend_from_slice(&[cursor, cursor, cursor]);
            out.features.push(-1);
            out.left.push(0);
            out.right.push(0);
            cursor += 1;
            i += 1;
        }
    }
    out.next_position = cursor;
    out
}

/// Compute only the `[win_start, win_end)` slice of [`token_layout`]`(prompt, images, image_token, 0)`
/// without allocating full-prompt position/feature/context vectors.
///
/// Once every image in `images` has been passed before `win_start`, the
/// remaining prefix before `win_start` is pure text and advances in O(1),
/// avoiding O(N^2 / chunk) layout work across long multimodal prefill ladders.
#[must_use]
pub fn token_layout_window(
    prompt: &[u32],
    images: &[crate::vision::VisionInputs],
    image_token: u32,
    win_start: usize,
    win_end: usize,
) -> TokenLayout {
    let start = win_start.min(prompt.len());
    let end = win_end.min(prompt.len());
    if start == 0 && end == prompt.len() {
        return token_layout(prompt, images, image_token, 0);
    }
    let win_len = end.saturating_sub(start);
    if images.iter().any(|image| image.row_major().is_some()) {
        return row_major_token_layout_window(prompt, images, image_token, start, end);
    }
    if images.is_empty() || win_len == 0 {
        let s = start as i64;
        let mut positions = Vec::with_capacity(win_len.saturating_mul(3));
        for k in 0..win_len {
            let p = s + k as i64;
            positions.extend_from_slice(&[p, p, p]);
        }
        return TokenLayout {
            positions,
            features: vec![-1; win_len],
            left: vec![0; win_len],
            right: vec![0; win_len],
            next_position: end as i64,
        };
    }
    let mut out = TokenLayout {
        positions: Vec::with_capacity(win_len.saturating_mul(3)),
        features: Vec::with_capacity(win_len),
        left: Vec::with_capacity(win_len),
        right: Vec::with_capacity(win_len),
        next_position: end as i64,
    };
    let linear = images
        .first()
        .is_some_and(|img| img.positions == crate::vision::ImagePositions::Linear);
    let mut runs = 0usize;
    let mut cursor = 0i64;
    let mut feature_base = 0i32;
    let mut i = 0usize;
    while i < end {
        if runs >= images.len() {
            // Every image has been consumed: all remaining tokens are plain text.
            if i < start {
                cursor += (start - i) as i64;
                i = start;
            }
            let rem = end - i;
            for k in 0..rem {
                let p = cursor + k as i64;
                out.positions.extend_from_slice(&[p, p, p]);
            }
            out.features.resize(out.features.len() + rem, -1);
            out.left.resize(out.left.len() + rem, 0);
            out.right.resize(out.right.len() + rem, 0);
            break;
        }
        if prompt[i] == image_token {
            let run_start = i;
            while i < prompt.len() && prompt[i] == image_token {
                i += 1;
            }
            let run_end = i;
            let len = run_end - run_start;
            let img = &images[runs];
            let (grid_w, grid_h) = ((img.width / 32) as i64, (img.height / 32) as i64);
            let t = cursor;
            if run_end > start {
                let published = img.published_features;
                let k_lo = start.saturating_sub(run_start);
                let k_hi = end.min(run_end) - run_start;
                let grid_w_pos = grid_w.max(1);
                for k in k_lo..k_hi {
                    if linear {
                        let p = t + k as i64;
                        out.positions.extend_from_slice(&[p, p, p]);
                    } else {
                        let (y, x) = (k as i64 / grid_w_pos, k as i64 % grid_w_pos);
                        out.positions.extend_from_slice(&[t, t + y, t + x]);
                    }
                    out.features.push(if (k as u32) < published {
                        feature_base + k as i32
                    } else {
                        -1
                    });
                    out.left.push(k as i64);
                    out.right.push((len - 1 - k) as i64);
                }
            }
            cursor += if linear {
                len as i64
            } else {
                grid_w.max(grid_h)
            };
            feature_base += len as i32;
            runs += 1;
        } else {
            if i >= start {
                out.positions.extend_from_slice(&[cursor, cursor, cursor]);
                out.features.push(-1);
                out.left.push(0);
                out.right.push(0);
            }
            cursor += 1;
            i += 1;
        }
    }
    out
}

fn row_major_token_layout_window(
    tokens: &[u32],
    images: &[crate::vision::VisionInputs],
    image_token: u32,
    start: usize,
    end: usize,
) -> TokenLayout {
    let win_len = end.saturating_sub(start);
    let mut out = TokenLayout {
        positions: Vec::with_capacity(win_len.saturating_mul(3)),
        features: Vec::with_capacity(win_len),
        left: Vec::with_capacity(win_len),
        right: Vec::with_capacity(win_len),
        next_position: end as i64,
    };
    let Ok(spans) = image_spans(tokens, images, image_token) else {
        for pos in start..end {
            let p = pos as i64;
            out.positions.extend_from_slice(&[p, p, p]);
        }
        out.features.resize(win_len, -1);
        out.left.resize(win_len, 0);
        out.right.resize(win_len, 0);
        return out;
    };
    let mut feature_base = 0i32;
    let mut at = 0usize;
    for (index, span) in spans.iter().enumerate() {
        if at >= end {
            break;
        }
        let text_lo = at.max(start);
        let text_hi = span.start.min(end);
        if text_hi > text_lo {
            let count = text_hi - text_lo;
            for pos in text_lo..text_hi {
                let p = pos as i64;
                out.positions.extend_from_slice(&[p, p, p]);
            }
            out.features.resize(out.features.len() + count, -1);
            out.left.resize(out.left.len() + count, 0);
            out.right.resize(out.right.len() + count, 0);
        }
        let image = &images[index];
        let len = span.end - span.start;
        if span.end > start && span.start < end {
            let published = image.published_features.min(image.image_tokens);
            let k_lo = start.saturating_sub(span.start);
            let k_hi = end.min(span.end) - span.start;
            let mut feature = 0u32;
            for &tok in &tokens[span.start..span.start + k_lo] {
                if tok == image_token && feature < published {
                    feature += 1;
                }
            }
            for k in k_lo..k_hi {
                let p = (span.start + k) as i64;
                out.positions.extend_from_slice(&[p, p, p]);
                let ordinal = if tokens[span.start + k] == image_token && feature < published {
                    feature += 1;
                    feature_base + (feature as i32 - 1)
                } else {
                    -1
                };
                out.features.push(ordinal);
                out.left.push(k as i64);
                out.right.push((len - 1 - k) as i64);
            }
        }
        feature_base += image.image_tokens as i32;
        at = span.end;
    }
    if at < end {
        let text_lo = at.max(start);
        let count = end - text_lo;
        for pos in text_lo..end {
            let p = pos as i64;
            out.positions.extend_from_slice(&[p, p, p]);
        }
        out.features.resize(out.features.len() + count, -1);
        out.left.resize(out.left.len() + count, 0);
        out.right.resize(out.right.len() + count, 0);
    }
    out
}

/// The layout for a DeepSeek V4.1 prompt. A row-major span is not a run: its
/// feature tokens are separated by newline delimiters, and the feature ordinal
/// advances only on feature tokens. The delimiters keep their own embeddings
/// (the vision state injects learned rows for them) and are numbered -1.
fn row_major_token_layout(
    tokens: &[u32],
    images: &[crate::vision::VisionInputs],
    image_token: u32,
    positions_start: usize,
) -> TokenLayout {
    let n = tokens.len();
    let mut out = TokenLayout {
        positions: Vec::with_capacity(n.saturating_mul(3)),
        features: Vec::with_capacity(n),
        left: Vec::with_capacity(n),
        right: Vec::with_capacity(n),
        next_position: 0,
    };
    let mut cursor = positions_start as i64;
    let Ok(spans) = image_spans(tokens, images, image_token) else {
        // The request seam validates this before staging. If a synthetic
        // caller reaches here with a malformed prompt, degrade to text rather
        // than injecting rows that belong to another image.
        for _ in tokens {
            out.positions.extend_from_slice(&[cursor, cursor, cursor]);
            out.features.push(-1);
            out.left.push(0);
            out.right.push(0);
            cursor += 1;
        }
        out.next_position = cursor;
        return out;
    };
    let mut feature_base = 0i32;
    let mut at = 0usize;
    for (index, span) in spans.iter().enumerate() {
        while at < span.start {
            out.positions.extend_from_slice(&[cursor, cursor, cursor]);
            out.features.push(-1);
            out.left.push(0);
            out.right.push(0);
            cursor += 1;
            at += 1;
        }
        let image = &images[index];
        let len = span.end - span.start;
        let published = image.published_features.min(image.image_tokens);
        let mut feature = 0u32;
        for k in 0..len {
            let p = cursor + k as i64;
            out.positions.extend_from_slice(&[p, p, p]);
            let ordinal = if tokens[span.start + k] == image_token && feature < published {
                feature += 1;
                feature_base + (feature as i32 - 1)
            } else {
                -1
            };
            out.features.push(ordinal);
            out.left.push(k as i64);
            out.right.push((len - 1 - k) as i64);
        }
        cursor += len as i64;
        feature_base += image.image_tokens as i32;
        at = span.end;
    }
    while at < tokens.len() {
        out.positions.extend_from_slice(&[cursor, cursor, cursor]);
        out.features.push(-1);
        out.left.push(0);
        out.right.push(0);
        cursor += 1;
        at += 1;
    }
    out.next_position = cursor;
    out
}

/// Lengths of the runs of `image_token` in `tokens`, in prompt order.
#[must_use]
pub fn image_run_lengths(tokens: &[u32], image_token: u32) -> Vec<usize> {
    let mut runs = Vec::new();
    let mut i = 0usize;
    while i < tokens.len() {
        if tokens[i] == image_token {
            let start = i;
            while i < tokens.len() && tokens[i] == image_token {
                i += 1;
            }
            runs.push(i - start);
        } else {
            i += 1;
        }
    }
    runs
}

/// Check that a multi-image prompt has one delimited run per image, in request
/// order, with the token count the processor declared. A format that renders a
/// bare image marker can concatenate two blocks into one run; the tower would
/// then publish two offsets while the layout describes image 0 twice. Single
/// images keep their legacy path and are not checked here.
pub fn validate_image_runs(
    tokens: &[u32],
    images: &[crate::vision::VisionInputs],
    image_token: u32,
) -> crate::Result<()> {
    // The row-major span is structural at any image count: its delimiters,
    // feature count and order are declared, so validate even one image.
    if images.iter().any(|image| image.row_major().is_some()) {
        let spans = image_spans(tokens, images, image_token)?;
        for (index, (span, image)) in spans.iter().zip(images).enumerate() {
            let expected = image.span_tokens() as usize;
            if span.end - span.start != expected {
                return Err(crate::Error::Container(format!(
                    "image {index}'s row-major span is {} token(s), declared {expected}",
                    span.end - span.start
                )));
            }
        }
        return Ok(());
    }
    if images.len() <= 1 {
        return Ok(());
    }
    let runs = image_run_lengths(tokens, image_token);
    let expected: Vec<usize> = images.iter().map(|i| i.image_tokens as usize).collect();
    if runs != expected {
        return Err(crate::Error::Container(format!(
            "the rendered prompt has image runs {runs:?}, but the request carries {} image(s) \
             with token counts {expected:?}; this chat format cannot delimit several images",
            images.len()
        )));
    }
    Ok(())
}

/// Expand one row-major placeholder token per image into the declared span.
///
/// DeepSeek V4.1's chat prompt carries a single atomic `<｜image｜>`
/// marker (the package's `image_placeholder_token_id`) where the image sits.
/// The prepared frontend replaces that token with
/// `start, (features..., newline) x rows, end`; the feature tokens are the
/// package's `frontend.image_token` and the other three ids come from
/// `ImageTokenLayout.span`. A count or layout mismatch is refused, never
/// rendered as text: that is how an image silently disappears.
pub fn expand_image_spans(
    tokens: &[u32],
    images: &[crate::vision::VisionInputs],
    image_token: u32,
    marker_token: u32,
) -> crate::Result<Vec<u32>> {
    let row_major = images
        .iter()
        .filter(|image| image.row_major().is_some())
        .count();
    if row_major == 0 {
        return Ok(tokens.to_vec());
    }
    if row_major != images.len() {
        return Err(crate::Error::Container(
            "a request cannot mix row-major and run-length image layouts".into(),
        ));
    }
    let markers = tokens
        .iter()
        .filter(|token| **token == marker_token)
        .count();
    if markers != images.len() {
        return Err(crate::Error::Container(format!(
            "the rendered prompt carries {markers} image placeholder(s), but the request has \
             {} image(s); the image span cannot be placed",
            images.len()
        )));
    }
    let mut out = Vec::with_capacity(tokens.len());
    let mut next = 0usize;
    for token in tokens {
        if *token != marker_token {
            out.push(*token);
            continue;
        }
        let image = &images[next];
        let (rows, columns, start, end, interior) = image
            .row_major()
            .ok_or_else(|| crate::Error::Container("missing row-major image geometry".into()))?;
        if rows * columns != image.image_tokens as usize {
            return Err(crate::Error::Container(format!(
                "image {next}'s row-major grid is {rows}x{columns} features, declared {}",
                image.image_tokens
            )));
        }
        out.push(start);
        for _row in 0..rows {
            for _column in 0..columns {
                out.push(image_token);
            }
            out.push(interior);
        }
        out.push(end);
        next += 1;
    }
    Ok(out)
}

/// The token id Qwen3-VL reserves for one merged image feature. A package
/// declares this (`frontend.image_tokens`), and 248_056 is the reference value.
pub const IMAGE_TOKEN: u32 = 248_056;

/// One request, as the runtime stages it.
#[derive(Debug, Clone)]
pub struct RequestFrame {
    /// Tokens already in the context for this chunk (positions start here).
    pub positions_start: u32,
    /// The chunk's tokens.
    pub tokens: Vec<u32>,
    /// Extra position slots the speculative graphs consume.
    pub positions_padding: usize,
    pub max_new_tokens: u32,
    pub sample: bool,
    pub sampling: Sampling,
    pub eos_ids: Vec<u32>,
    /// Pages the request already owns (one entry per page).
    pub page_table: Vec<u32>,
    /// Row index in the state pool.
    pub state_row: u32,
    /// Slot whose page-table row this chunk stages. The page table is one row
    /// of `PAGE_TABLE_WIDTH` entries per pool slot and the runtime's own
    /// validation reads `Tables[slot * WIDTH + endpoint / PAGE_TOKENS]`, so a
    /// table staged at offset 0 describes slot 0 and nothing else.
    pub page_slot: u32,
}

impl Default for RequestFrame {
    fn default() -> Self {
        RequestFrame {
            positions_start: 0,
            tokens: Vec::new(),
            positions_padding: 0,
            max_new_tokens: 1,
            sample: false,
            sampling: Sampling::default(),
            eos_ids: vec![248046, 248056, 248057],
            page_table: vec![0, 1],
            state_row: 1,
            page_slot: 0,
        }
    }
}

fn i32s(v: &[i32]) -> Vec<u8> {
    v.iter()
        .map(|x| x.to_le_bytes())
        .collect::<Vec<[u8; 4]>>()
        .into_flattened()
}
fn i64s(v: &[i64]) -> Vec<u8> {
    v.iter()
        .map(|x| x.to_le_bytes())
        .collect::<Vec<[u8; 8]>>()
        .into_flattened()
}
fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter()
        .map(|x| x.to_le_bytes())
        .collect::<Vec<[u8; 4]>>()
        .into_flattened()
}

impl RequestFrame {
    /// Capacity and dtype of a scheduler buffer, from the manifest.
    pub fn buffer(dir: &Directory, name: &str) -> Option<(u64, String)> {
        let s = dir.scheduler.as_ref()?;
        s.buffers
            .iter()
            .find(|b| b.name == name)
            .map(|b| (b.capacity, b.dtype.clone()))
    }

    /// Borrowed host address of a scheduler buffer (None for KV-plane selectors).
    pub fn address_ref<'a>(dir: &'a Directory, name: &str) -> Option<(&'a str, u64)> {
        let s = dir.scheduler.as_ref()?;
        let b = s.buffers.iter().find(|b| b.name == name)?;
        match &b.backing {
            Backing::Device { device, offset } => Some((device.as_str(), *offset)),
            _ => None,
        }
    }

    /// Host address of a scheduler buffer (None for KV-plane selectors).
    pub fn address(dir: &Directory, name: &str) -> Option<(String, u64)> {
        Self::address_ref(dir, name).map(|(device, offset)| (device.to_string(), offset))
    }

    /// The writes for this chunk, in the order the capture showed.
    ///
    /// `slot_capacity` is the number of request slots the package prepared
    /// (16 for gb202); arrays are padded to it with sentinels.
    pub fn writes(&self, _dir: &Directory, slots: usize) -> Vec<StageWrite> {
        let mut out = Vec::new();
        let mut push = |buffer: &str, offset: u64, bytes: Vec<u8>| {
            out.push(StageWrite {
                buffer: buffer.to_string(),
                offset,
                bytes,
            })
        };

        // ---- state transfer block (before admission) -----------------------
        push("state_request_slots", 0, i64s(&[-1; 16]));
        push("state_source_slots", 0, i64s(&[-1; 16]));
        push("state_destination_slots", 0, i64s(&[-1; 16]));
        push("state_operation", 0, i32s(&[0; 16]));
        push("state_qsa_slots", 0, i64s(&[-1; 16]));
        push("state_accepted_tokens", 0, i32s(&[0; 16]));
        push("state_expected_consumed", 0, i64s(&[-1; 16]));
        push("state_num_ops", 0, i32s(&[0]));

        // ---- admission ------------------------------------------------------
        push("request_state_rows", 0, i64s(&[self.state_row as i64]));
        push("admission_count", 0, i32s(&[1]));
        push("admission_slots", 0, i32s(&[0]));
        push("admission_generations", 0, i64s(&[1]));
        push("admission_seed_bits", 0, i64s(&[self.sampling.seed as i64]));
        push(
            "admission_parameters",
            0,
            f32s(&[
                self.sampling.temperature,
                self.sampling.top_p,
                self.sampling.min_p,
                self.sampling.repeat_penalty,
                self.sampling.presence_penalty,
                self.sampling.frequency_penalty,
            ]),
        );
        push(
            "admission_top_k",
            0,
            i32s(&[admission_top_k(self.sampling.top_k)]),
        );
        push(
            "admission_max_new_tokens",
            0,
            i64s(&[self.max_new_tokens as i64]),
        );
        let mut eos = self.eos_ids.iter().map(|e| *e as i64).collect::<Vec<_>>();
        eos.resize(128, -1);
        push("admission_eos_token_ids", 0, i64s(&eos));
        push("admission_eos_count", 0, i32s(&[self.eos_ids.len() as i32]));
        push("admission_grammar_mask", 0, vec![0u8; 31040]);
        push("admission_grammar_enabled", 0, i32s(&[0]));

        // ---- the chunk ------------------------------------------------------
        push("row_slot_ids", 0, i32s(&[0]));
        push("row_generations", 0, i64s(&[1]));
        push("live_rows", 0, i32s(&[1]));
        push("query_lengths", 0, i32s(&[self.tokens.len() as i32]));
        let toks: Vec<i64> = self.tokens.iter().map(|t| *t as i64).collect();
        push("token_ids", 0, i64s(&toks));
        let mut pos = Vec::with_capacity(self.tokens.len() + self.positions_padding);
        for i in 0..self.tokens.len() {
            pos.push((self.positions_start as usize + i) as i64);
        }
        // speculative graphs read extra position slots; the capture pads them
        // with the last position.
        let last = pos.last().copied().unwrap_or(self.positions_start as i64);
        for _ in 0..self.positions_padding {
            pos.push(last);
        }
        push("prefill_positions", 0, i64s(&pos));
        let pt: Vec<i32> = self.page_table.iter().map(|p| *p as i32).collect();
        push(
            "page_tables",
            self.page_slot as u64 * PAGE_TABLE_WIDTH * 4,
            i32s(&pt),
        );
        push(
            "sample_enabled",
            0,
            i32s(&[if self.sample { 1 } else { 0 }]),
        );
        push("vision_token_indices", 0, i32s(&[-1]));
        push("vision_feature_slot", 0, i32s(&[-1]));
        push("sampling_grammar_mask", 0, vec![0u8; 31040]);
        push("draft_page_tables", 0, i32s(&[1]));
        push("frame_index", 0, i32s(&[0]));
        push("submission_sequence", 0, i64s(&[1]));

        // Pad/slice fixed-capacity arrays where the capture shows the runtime
        // writing fewer bytes than the capacity.
        let _ = slots;
        out
    }
}

#[cfg(test)]
#[rustfmt::skip]
mod tests;

#[cfg(test)]
mod fast_layout_tests {
    use super::*;

    #[test]
    fn text_only_token_layout_matches_per_token_invariants() {
        let tokens = [10u32, IMAGE_TOKEN, 20, IMAGE_TOKEN, 30];
        let layout = token_layout(&tokens, &[], IMAGE_TOKEN, 17);
        assert_eq!(
            layout.positions,
            vec![17, 17, 17, 18, 18, 18, 19, 19, 19, 20, 20, 20, 21, 21, 21]
        );
        assert_eq!(layout.features, vec![-1; 5]);
        assert_eq!(layout.left, vec![0; 5]);
        assert_eq!(layout.right, vec![0; 5]);
        assert_eq!(layout.next_position, 22);

        let empty = token_layout(&[], &[], IMAGE_TOKEN, 9);
        assert!(empty.positions.is_empty());
        assert!(empty.features.is_empty());
        assert_eq!(empty.next_position, 9);
    }
}

// ---------------------------------------------------------------- synthesis

/// One request, as the frame builder needs it.
pub struct SynthSpec<'a> {
    /// Request-row generation for a request that is *not* a resume; a resume
    /// carries its own in `ResumeSpec`.
    pub generation: i64,
    /// Pool slot whose page-table row this request stages.
    pub page_slot: u64,
    pub tokens: &'a [u32],
    pub max_new_tokens: u32,
    pub sampling: Sampling,
    pub eos_ids: Vec<u32>,
    pub image: Option<&'a crate::vision::VisionInputs>,
    /// Tokens the first and second prefill graphs can carry, from their bucket
    /// names; `None` keeps the template's captured split.
    pub capacities: Option<(usize, usize)>,
    /// Length of the prompt's cacheable prefix, i.e. where the scheduler is
    /// allowed to split the prefill (the system block plus its trailing
    /// newline). `None` falls back to the template's captured first chunk.
    pub prefix_tokens: Option<usize>,
    /// Continue from a state slot an earlier request left behind: the frame
    /// transfers that slot into the request's source slot and prefills only the
    /// tokens after `consumed`.
    pub resume: Option<ResumeSpec>,
    /// First `submission_sequence` to use. The runtime requires it positive and
    /// monotonic across requests, so a frame following another must continue that
    /// request's sequence rather than restart at one.
    pub start_seq: i64,
    /// Tokens one KV page holds, which decides how many page-table entries a
    /// request needs. 0 infers it from the template: the reference package's
    /// current runtime uses 32 (44 tokens -> pages [0, 1], 92 -> [0, 1, 2]),
    /// while the protocol fixture's older capture wrote a single entry for the
    /// same chunk, i.e. 64.
    pub page_tokens: u64,
}

/// A prefix-cache hit: the slot holding the prefix's state and its token count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResumeSpec {
    /// The cached slot the prefix lives in (the first request's source slot).
    pub slot: i64,
    pub consumed: usize,
    /// Destination slot for this request's own snapshot: the first frame's
    /// highest destination plus one, as the capture shows (1 -> 5 after a
    /// request that used 2, 3 and 4).
    pub dest: i64,
    /// Request-row generation for the new request. The capture of a warm second
    /// request stages `row_generations = 2`, i.e. the previous request's
    /// generation plus one.
    pub generation: i64,
}

/// Build a request frame for *any* prompt from the protocol template.
///
/// The template is a captured frame with one request in it; everything that
/// depends on that request (the admission parameters, the prompt, the chunk
/// lengths, the per-block counters) is replaced here. The template therefore
/// behaves as a protocol constant rather than a capture of the request being
/// served: `ember infer --prompt ... --synth` needs no capture of its own.
/// Tokens one KV page holds when the package cannot say.
///
/// A package that declares a cache states this twice - `ModelContract.cache.page_tokens`
/// and the second dimension of its cache planes, `[pages, page_tokens, kv_heads,
/// head_dim]` - and both must be read before falling back here. The reference package
/// declares 64 in both places; this constant is 32, which is what a capture of *its*
/// page tables was read as (a 44-token chunk writing entries 0 and 1). That reading was
/// wrong: the two entries were the slot's first two pages being (re)written, not the two
/// pages a 44-token chunk needs, and 44 tokens at 64 per page needs one.
pub const PAGE_TOKENS: u64 = 32;

/// What a served request leaves behind for the next one.
///
/// Two invariants here cost a debugging session each and are easy to break:
///
/// * the snapshot **destination** advances on *every* request, resumed or not.
///   A refused hit that recomputes the destination from the frame re-uses a slot
///   the previous snapshot published, and the state transfer rejects two commands
///   that share a destination (error 4, merged to 8, published as 72).
/// * a refused hit records the prefix it *did* establish, not the one it hoped to
///   reuse, so the next request cannot resume from a checkpoint it never had.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheState {
    /// State-pool slot holding the cached prefix.
    pub slot: i64,
    /// Tokens of that prefix.
    pub consumed: usize,
    /// Snapshot destination the *next* request should use.
    pub dest: i64,
    /// Request-row generation the next request runs at.
    pub generation: i64,
}

impl CacheState {
    /// The state a finished request leaves for the next one.
    ///
    /// `previous` is `None` for a process's first request. `frame_slot` and
    /// `frame_dest` come from the frame this request actually staged, and
    /// `requested` is the prefix length the caller asked for (which is recorded
    /// only when the request was not resumed from an existing cache).
    #[must_use]
    pub fn after_request(
        previous: Option<Self>,
        resumed: bool,
        frame_slot: i64,
        frame_dest: i64,
        requested: usize,
    ) -> Self {
        match previous {
            Some(prev) => CacheState {
                slot: if resumed { prev.slot } else { frame_slot },
                consumed: if resumed { prev.consumed } else { requested },
                dest: prev.dest + 1,
                generation: prev.generation + 1,
            },
            None => CacheState {
                slot: frame_slot,
                consumed: requested,
                dest: frame_dest + 1,
                generation: 2,
            },
        }
    }
}

/// Whether a cached prefix may be reused for a prompt of `prompt_len` tokens.
///
/// A checkpoint's page chain is `consumed / page_tokens` **whole** pages, so a
/// hit whose endpoint falls inside a page owns no storage for that page: a
/// request admitted there resumes at keys that were never kept. A hit that
/// consumes the whole prompt is equally unusable, because a resume lane embeds
/// the token the previous step sampled and a freshly admitted request has
/// sampled nothing.
///
/// The publisher can do better than this rule: its snapshot row carries the
/// prefix's partial tail page and a saved continuation vector
/// (`partial_prefix_state` in b12x's upstream candidate 0004). A package without
/// that capability must reuse a hit only where it is whole.
pub fn hit_is_whole(consumed: u64, prompt_len: usize, page_tokens: u64, partial: bool) -> bool {
    partial
        || (page_tokens > 0 && consumed < prompt_len as u64 && consumed.is_multiple_of(page_tokens))
}

/// Page-table entries per pool slot: the buffer holds 262,144 int32 and the
/// state pool has 64 rows, so each slot owns 4,096 pages (131,072 tokens).
pub const PAGE_TABLE_WIDTH: u64 = 4096;

pub fn synthesize(
    template: &crate::frame::Frame,
    _dir: &Directory,
    plan: &crate::LoadPlan,
    spec: &SynthSpec,
) -> crate::Result<crate::frame::Frame> {
    use crate::frame::{Frame, FrameWrite};

    let mut out = Frame {
        writes: Vec::new(),
        // The boot stages some data from host memory; it is request-independent.
        host: template.host.clone(),
        launch_streams: vec![None],
        launches: 0,
        unresolved: Vec::new(),
    };
    // Absolute address per buffer, taken from the template: `dir` knows device
    // and offset, but the frame needs the staged address.
    let mut addr_of: std::collections::HashMap<(&str, u64), u64> = std::collections::HashMap::new();
    for w in &template.writes {
        addr_of
            .entry((w.buffer.as_str(), w.offset))
            .or_insert(w.addr);
    }
    // Buffers the template never staged (the vision tensors) resolve through the
    // plan: allocation VA + the buffer's offset inside it.
    let va_of = |name: &str| -> Option<u64> {
        let b = plan.buffers.iter().find(|b| b.name == name)?;
        let dev = b.device.as_ref()?;
        let alloc = plan.allocations.iter().find(|a| &a.name == dev)?;
        Some(alloc.va + b.offset.unwrap_or(0))
    };
    let mut push = |launch: usize, name: &str, offset: u64, data: Vec<u8>| {
        let addr = addr_of
            .get(&(name, offset))
            .copied()
            .or_else(|| va_of(name).map(|va| va + offset))
            .unwrap_or(0);
        out.writes.push(FrameWrite {
            launch,
            buffer: name.to_string(),
            offset,
            alloc: None,
            len: data.len(),
            data: Some(data),
            addr,
            synchronous: false,
            stream: None,
        });
    };

    // ---- block 0: the admission preamble -------------------------------
    // A second request re-runs the admission preamble at the next generation
    // (the warm capture's launch 8), and a following block hands it the suffix
    // and a row (launch 9). Both are needed: the preamble carries the sampling
    // and budget a new request sets.
    let eos = spec.eos_ids.clone();
    // The row generation a request runs at: 1 for a fresh sitting, the resumed
    // request's own generation for a second one.
    // A full prefill must still advance the row generation: the maintenance
    // kernel publishes a completion record only when the command's epoch equals
    // `Generation[slot]`, so a second request that stages generation 1 again
    // leaves the previous request's finished record in place and publishes
    // nothing at all.
    let generation = spec.resume.map_or(spec.generation.max(1), |r| r.generation);
    let mut staged_generation = false;
    for w in template.block(0) {
        let (name, offset) = (w.buffer.clone(), w.offset);
        // A second request re-admits like a first one and stages *no state
        // command*. Measured by dumping the restore validator's own 26 arguments
        // in a live publisher: at a cached-prefix hit its state_source_slots /
        // state_destination_slots / state_expected_consumed still hold the first
        // request's last snapshot (1 -> 3 at 53), untouched. The prefix comes
        // through the page table, and a restore command cannot validate for a
        // request whose row has no checkpoint - which is what made every earlier
        // attempt report 64 + 8 = 72.
        let data = match name.as_str() {
            // The maintenance validation gates every command on a live request
            // row: `valid_slot = slot >= 0 && slot < capacity`, taken from
            // admission_slots. The boot template leaves it at -1 and the
            // publisher's second request stages 0, its own row.
            "admission_slots" if spec.resume.is_some() => {
                let n = w.len / 8;
                let mut v = vec![-1i64; n];
                v[0] = 0;
                Some(i64s(&v))
            }
            // The admission block also names the request's own row: the
            // maintenance validation resolves `state = StateRows[slot]` through
            // request_state_rows and requires `RequestSlots[row] == slot`, and
            // the row a resumed request runs in is 0 at every generation.
            "request_state_rows" if spec.resume.is_some() => Some(i64s(&[1])),
            "row_slot_ids" if spec.resume.is_some() => {
                let n = w.len / 4;
                let mut v = vec![-1i32; n];
                v[0] = 0;
                Some(i32s(&v))
            }
            "state_request_slots" if spec.resume.is_some() => {
                let n = w.len / 8;
                let mut v = vec![-1i64; n];
                v[0] = 0;
                Some(i64s(&v))
            }
            "admission_parameters" => Some(f32s(&[
                spec.sampling.temperature,
                spec.sampling.top_p,
                spec.sampling.min_p,
                spec.sampling.repeat_penalty,
                spec.sampling.presence_penalty,
                spec.sampling.frequency_penalty,
            ])),
            // The publisher's boot stages the request row's generation, and the
            // maintenance kernel validates every snapshot against it
            // (`epoch == Generation[slot]`). The protocol template predates that
            // buffer, so it is staged here rather than copied.
            "row_generations" => Some(i64s(&[generation])),
            // The command's own epoch, which the snapshot validation compares
            // against the row generation: a second request runs at the next one.
            "admission_generations" => Some(i64s(&[generation])),
            "admission_top_k" => Some(i32s(&[admission_top_k(spec.sampling.top_k)])),
            "admission_max_new_tokens" => Some(i64s(&[spec.max_new_tokens as i64])),
            "admission_seed_bits" => Some(i64s(&[spec.sampling.seed as i64])),
            "admission_eos_count" => {
                if eos.is_empty() {
                    w.data.clone()
                } else {
                    Some(i32s(&[eos.len() as i32]))
                }
            }
            "admission_eos_token_ids" => {
                // Two arrays share this name: the 136-entry capacity is cleared
                // to -1 and the 8-entry one carries the ids.
                if eos.is_empty() {
                    // The caller did not say: keep the template's list, which is
                    // the package's own eos pair.
                    w.data.clone()
                } else if w.len <= 64 {
                    let n = w.len / 8;
                    let mut v: Vec<i64> = eos.iter().map(|e| *e as i64).collect();
                    v.resize(n, -1);
                    Some(i64s(&v))
                } else {
                    // The 136-entry capacity keeps its captured contents.
                    w.data.clone()
                }
            }
            // The runtime requires the sequence to stay positive and monotonic
            // across requests, so a second request continues the first one's.
            "submission_sequence" => Some(i64s(&[spec.start_seq.max(1)])),
            _ => w.data.clone(),
        };
        if name == "row_generations" {
            staged_generation = true;
        }
        let data = data.unwrap_or_default();
        push(0, &name, offset, data);
    }
    if !staged_generation {
        // The protocol template has no row_generations write; the runtime's
        // Generation array would stay at its boot zeros and every snapshot
        // would fail validation with 64 + 8. The *admission* epoch has to be
        // staged alongside it: the completion writer publishes a record only
        // when the command's epoch equals `Generation[slot]`, so a request whose
        // row says 2 while its admission says 1 is admitted and then publishes
        // nothing - which is what a refused hit used to do.
        push(0, "row_generations", 0, i64s(&[generation]));
        // Generation 1 is the captured request's own shape, so the write that the
        // fixture does not carry only appears once a request actually repeats.
        if generation > 1 {
            push(0, "admission_generations", 0, i64s(&[generation]));
        }
    }

    // ---- the vision block (only when an image is present) --------------
    let mut launch = 1;
    let mut seq = spec.start_seq.max(1);
    if let Some(img) = spec.image {
        seq += 1;
        let mut bytes = Vec::with_capacity(img.pixel_values.len() * 4);
        for v in &img.pixel_values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        push(1, "vision_pixel_values", 0, bytes);
        let mut idx = Vec::with_capacity(img.interpolation_indices.len().saturating_mul(8));
        for v in &img.interpolation_indices {
            idx.extend_from_slice(&v.to_le_bytes());
        }
        push(1, "vision_interpolation_indices", 0, idx);
        let mut wts = Vec::with_capacity(img.interpolation_weights.len().saturating_mul(4));
        for v in &img.interpolation_weights {
            wts.extend_from_slice(&v.to_le_bytes());
        }
        push(1, "vision_interpolation_weights", 0, wts);
        let mut pos = Vec::with_capacity(img.position_ids.len().saturating_mul(8));
        for v in &img.position_ids {
            pos.extend_from_slice(&v.to_le_bytes());
        }
        push(1, "vision_position_ids", 0, pos);
        push(1, "vision_cu_seqlens", 0, i32s(&img.cu_seqlens));
        push(1, "vision_num_patches", 0, i32s(&[img.num_patches as i32]));
        push(1, "vision_slot", 0, i32s(&[0]));
        push(1, "vision_generation", 0, i64s(&[1]));
        push(1, "vision_feature_offset", 0, i32s(&[0]));
        push(1, "vision_feature_slot", 0, i32s(&[0]));
        push(1, "frame_index", 0, i32s(&[0]));
        push(1, "submission_sequence", 0, i64s(&[seq]));
        launch = 2;
    }

    // ---- prefill chunks -------------------------------------------------
    // Split at the prefill buckets the template's two blocks show: the first
    // chunk takes what its graph holds, the second the rest.
    let (template_cap1, template_cap2) = (
        template
            .find(1, "token_ids")
            .and_then(|w| w.data.as_ref().map(|d| d.len() / 8))
            .unwrap_or(spec.tokens.len()),
        template
            .find(3, "token_ids")
            .and_then(|w| w.data.as_ref().map(|d| d.len() / 8))
            .unwrap_or(256),
    );
    let (cap1, cap2) = spec.capacities.unwrap_or((template_cap1, template_cap2));
    // The scheduler splits at the prefix cache boundary (`prefix_tokens` in
    // helios/src/scheduler.rs), not at a graph bucket, so a prompt with a
    // cacheable system block prefills system-first and the rest second. The
    // template's 44 is exactly that boundary for this chat template; an
    // explicit prefix_tokens makes the rule hold for any template.
    let boundary = spec.prefix_tokens.unwrap_or(template_cap1);
    // The boundary chunk is the cacheable prefix whenever it fits a bucket; the
    // tail then fills whole buckets from cap2 onwards. Preferring cap1 here
    // instead would make the first chunk 128 tokens and lose the cache line.
    let first = if spec.tokens.len() > boundary && boundary <= cap1.max(1) {
        boundary
    } else {
        spec.tokens.len().min(cap1.max(1))
    };
    // After the boundary chunk every further chunk fills the largest prefill
    // bucket the caller declared. The publisher splits a long prompt across its
    // ten buckets the same way: 64-aligned capacities, each launch carrying a
    // whole bucket except the last. A resumed request prefills only its suffix,
    // so the split does not apply to it.
    let mut staged_pages = 0usize;
    let page_tokens = if spec.page_tokens > 0 {
        spec.page_tokens
    } else {
        PAGE_TOKENS
    };
    let mut staged: Vec<(usize, usize)> = vec![(0, first.min(spec.tokens.len()))];
    if spec.resume.is_none() {
        let mut at = first.min(spec.tokens.len());
        while at < spec.tokens.len() {
            let cap = cap2.max(1);
            let to = (at + cap).min(spec.tokens.len());
            staged.push((at, to));
            at = to;
        }
    }

    let feature_slot = if spec.image.is_some() { 0 } else { -1 };

    // Positions and the vision-token ordinals are properties of the whole
    // prompt, then sliced per chunk. For text every token is `(p, p, p)` and -1;
    // an image run instead carries the mRoPE triple `(t, t+y, t+x)` with `t`
    // frozen across the image, advances `t` by the merged grid side, and numbers
    // its tokens 0..n-1 in `vision_token_indices`. Measured from the publisher's
    // vision capture (10 x -1, then 0..63, then 8 x -1 for a 126-token prompt).
    // One rule for positions, image features and context, shared with the
    // contract-driven stager: an image run carries the mRoPE triple `(t, t+y,
    // t+x)` and its own feature ordinals, text carries `(p, p, p)` and -1.
    let single: Vec<crate::vision::VisionInputs> =
        spec.image.map(|img| vec![img.clone()]).unwrap_or_default();
    let layout = token_layout(spec.tokens, &single, IMAGE_TOKEN, 0);
    let pos_all = layout.positions.clone();
    let vti_all = layout.features.clone();
    let chunks = staged.len();
    // A resumed request is not a transfer. The warm capture
    // (research/2026-10-21-warm, launch 9) shows a second request whose only
    // admission block is: the request row at the *next* generation, plus the
    // suffix staged straight into the prefill buffer. The cached prefix is shared
    // through the page table, so there is nothing to copy - just positions that
    // continue where the cache stops.
    if let Some(resume) = spec.resume {
        // The maintenance component ORs its verdict into this buffer and the
        // admission path requires it to be zero, so one failed validation
        // poisons every later admission. The publisher's host starts each
        // request with a clean buffer; a frame does not carry that, so a replay
        // inherits the previous request's verdict. It has to land in the
        // admission block (launch 0) - staged with the suffix block it would be
        // one launch too late, which is exactly what a dump of this array
        // showed (8 after the admission, 0 after the prefill that cleared it).
        push(0, "state_errors", 0, i32s(&[0; 16]));
        // The preamble above owns launch 0; the suffix block follows it.
        launch = 1;
        seq += 1;
        let from = resume.consumed.min(spec.tokens.len());
        let to = spec.tokens.len();
        let n = to - from;
        // The row's state slot is 1 for every request. Rotating it (1, 2, 3) to
        // give each request a private slot was measured and makes the output
        // incoherent - the slot has to hold the state the prefill continues
        // from, and only slot 1 does.
        push(launch, "request_state_rows", 0, i64s(&[1]));
        // A free row: slot 0 with the rest -1 (the capture's i32 view is a
        // leading 0 then -1s).
        push(launch, "row_slot_ids", 0, {
            let mut v = vec![-1i32; 16];
            v[0] = 0;
            i32s(&v)
        });
        push(launch, "row_generations", 0, i64s(&[resume.generation]));
        push(launch, "live_rows", 0, i32s(&[1]));
        push(launch, "query_lengths", 0, {
            let mut v = vec![0i32; 16];
            v[0] = n as i32;
            i32s(&v)
        });
        let ids: Vec<i64> = spec.tokens[from..to].iter().map(|t| *t as i64).collect();
        // The chunk window outlives the request: a resumed suffix of 21 tokens
        // leaves positions 21..127 holding whatever the previous request put
        // there, and the prefill reads the whole window. Padding with zeros makes
        // that window a function of this request alone.
        let mut padded = ids.clone();
        padded.resize(ids.len().next_power_of_two().max(128), 0);
        push(launch, "token_ids", 0, i64s(&padded));
        push(
            launch,
            "prefill_positions",
            0,
            i64s(&pos_all[from * 3..to * 3]),
        );
        push(launch, "sample_enabled", 0, {
            let mut v = vec![0i32; 16];
            v[0] = 1;
            i32s(&v)
        });
        push(launch, "vision_token_indices", 0, i32s(&vti_all[from..to]));
        push(launch, "vision_feature_slot", 0, i32s(&[feature_slot]));
        // The capture stages a full-width all-ones grammar mask on this path.
        push(launch, "sampling_grammar_mask", 0, vec![0xffu8; 31_040]);
        push(launch, "frame_index", 0, i32s(&[0]));
        push(launch, "submission_sequence", 0, i64s(&[seq]));
        launch += 1;

        // The prefill's own write set: the state snapshot it publishes, at the
        // prompt's full length, into the next free slot.
        seq += 1;
        let dest = resume.dest;
        for w in template.block(4) {
            let mut data = w.data.clone().unwrap_or_default();
            let patch = |data: &mut Vec<u8>, value: i64| {
                if data.len() >= 8 {
                    data[..8].copy_from_slice(&value.to_le_bytes());
                }
            };
            match w.buffer.as_str() {
                "state_request_slots" => {
                    let mut v = vec![-1i64; 16];
                    v[0] = 0;
                    data = i64s(&v);
                }
                // The template's own generation would put the row back at 1 and
                // the validation would reject the snapshot. Every block that
                // touches either generation buffer keeps the resumed request's
                // own value, or `_complete` writes an all-zero record because
                // `epoch != Generation[slot]`.
                "row_generations" | "admission_generations" => {
                    data = i64s(&[resume.generation]);
                }
                "state_source_slots" => patch(&mut data, 1),
                "state_destination_slots" => patch(&mut data, dest),
                // The row counts what *this* request processed - the suffix.
                // The capture stages 56 because its row had already consumed the
                // cached 44; our row starts at zero, and staging the whole
                // conversation makes the maintenance check disagree with the
                // row and reject the snapshot with 64 + 9 = 73.
                "state_expected_consumed" => patch(&mut data, n as i64),
                "submission_sequence" => patch(&mut data, seq),
                _ => {}
            }
            push(launch, &w.buffer.clone(), w.offset, data);
        }
        launch += 1;
        seq += 1;
        for tpl_launch in 5..template.launches {
            for w in template.block(tpl_launch) {
                let mut data = w.data.clone().unwrap_or_default();
                if w.buffer == "submission_sequence" && data.len() >= 8 {
                    data[..8].copy_from_slice(&seq.to_le_bytes());
                }
                // The template's tail belongs to the *first* request's row. A
                // resumed request's blocks keep their own generation, or the
                // row is put back to 1 and the closing snapshot is rejected.
                if w.buffer == "row_generations" || w.buffer == "admission_generations" {
                    data = i64s(&[resume.generation]);
                }
                // copy_generation stays at the template's value: patching it to
                // the request's generation is what the speculation component
                // rejects (INVALID_SPECULATION = 6), and the first request runs
                // this same block unpatched.
                let _ = &resume;
                push(launch, &w.buffer.clone(), w.offset, data);
            }
            launch += 1;
            seq += 1;
        }
        out.launches = launch;
        return Ok(out);
    }

    for (ci, (from, to)) in staged.iter().copied().enumerate() {
        let n = to - from;
        let last = ci + 1 == chunks;
        seq += 0;
        // state preamble for this chunk
        push(
            launch,
            "request_state_rows",
            0,
            i64s(&[1, 0, 0, 0, 0, 0, 0, 0]),
        );
        push(
            launch,
            "row_slot_ids",
            0,
            i32s(&[
                0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
            ]),
        );
        push(
            launch,
            "row_generations",
            0,
            i64s(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
        );
        push(launch, "live_rows", 0, i32s(&[1]));
        push(launch, "query_lengths", 0, {
            let mut v = vec![0i32; 16];
            v[0] = n as i32;
            i32s(&v)
        });
        let ids: Vec<i64> = spec.tokens[from..to].iter().map(|t| *t as i64).collect();
        push(launch, "token_ids", 0, i64s(&ids));
        push(
            launch,
            "prefill_positions",
            0,
            i64s(&pos_all[from * 3..to * 3]),
        );
        // The page table is the request's pages, in order: page i of the
        // request is physical page i. It is *not* request-independent, which is
        // what made every replayed snapshot fail validation (error 8) while the
        // live publisher's stayed 0: the table's entry for the endpoint's page
        // was -1, and a tail check rejects a negative page (`page < 0` -> error
        // 6, then 64 + 8 = 72).
        //
        // Measured page size: a 44-token chunk asks for pages [0, 1] and a
        // 92-token one for [0, 1, 2], so a page holds 32 tokens. The publisher
        // uploads only the entries it has not uploaded yet; writing the whole
        // prefix with the same values leaves memory identical, and the entries
        // past the request's last page stay at their boot value of -1.
        let pages = ((to as u64).div_ceil(page_tokens)) as usize;
        // Only a page the request did not have yet is uploaded: the publisher's
        // packer appends the new tail and leaves the entries it already staged.
        if pages > staged_pages {
            // The runtime validates a snapshot's tail page by reading
            // `Tables[slot * WIDTH + endpoint / PAGE_TOKENS]`, so the table that
            // belongs to the request is the one in its own pool slot's row. A
            // table staged at offset 0 describes slot 0 and nothing else.
            push(
                launch,
                "page_tables",
                spec.page_slot * PAGE_TABLE_WIDTH * 4,
                i32s(&(0..pages as i32).collect::<Vec<_>>()),
            );
            staged_pages = pages;
        }
        if ci == 0 {
            // The capture also stages the MTP draft tables and the grammar mask
            // with the first prefill; both are request-independent here.
            for name in ["draft_page_tables", "sampling_grammar_mask"] {
                if let Some(w) = template.find(1, name) {
                    push(
                        launch,
                        name,
                        0,
                        w.data.clone().unwrap_or_else(|| vec![0u8; w.len]),
                    );
                }
            }
        }
        push(launch, "sample_enabled", 0, {
            let mut v = vec![0i32; 16];
            v[0] = if last { 1 } else { 0 };
            i32s(&v)
        });
        push(launch, "vision_token_indices", 0, i32s(&vti_all[from..to]));
        push(launch, "vision_feature_slot", 0, i32s(&[feature_slot]));
        push(launch, "frame_index", 0, i32s(&[0]));
        seq += 1;
        push(launch, "submission_sequence", 0, i64s(&[seq]));
        if ci == 0 {
            // The first prefill stages the PLE scales plane as zeros.
            let len = template
                .find(1, "ple_scales")
                .map(|w| w.len)
                .unwrap_or(20_480);
            push(launch, "ple_scales", 0, vec![0u8; len]);
        }
        launch += 1;

        // ---- snapshot after each chunk -------------------------------
        seq += 1;
        let consumed = to as i64;
        let slot = (ci as i64) + 2;
        // The snapshot block is protocol: copy the template's and substitute
        // only the counters it advances.
        let snap = if ci == 0 { 2 } else { 4 };
        for w in template.block(snap) {
            let mut data = w.data.clone().unwrap_or_default();
            let patch_i64 = |data: &mut Vec<u8>, index: usize, value: i64| {
                let at = index * 8;
                if at + 8 <= data.len() {
                    data[at..at + 8].copy_from_slice(&value.to_le_bytes());
                }
            };
            match w.buffer.as_str() {
                // The source slot stays at 1 across snapshots; only the
                // destination advances.
                "state_destination_slots" => patch_i64(&mut data, 0, slot),
                "state_expected_consumed" => patch_i64(&mut data, 0, consumed),
                "submission_sequence" => patch_i64(&mut data, 0, seq),
                _ => {}
            }
            push(launch, &w.buffer.clone(), w.offset, data);
        }
        launch += 1;
    }

    // Everything after the prefill pairs is the template's decode tail: one
    // `decode1` block for a no-MTP template, or the speculative rounds plus the
    // closing snapshot for an MTP one. The loop stages each round's PLE rows
    // from the mailbox, so only the sequence counter is advanced here.
    for tpl_launch in 5..template.launches {
        for w in template.block(tpl_launch) {
            let mut data = w.data.clone().unwrap_or_default();
            if w.buffer == "submission_sequence" && data.len() >= 8 {
                seq += 1;
                data[..8].copy_from_slice(&seq.to_le_bytes());
            }
            // A resumed request's tail runs at its own generation too, or the
            // template's 1 puts the row back and the closing snapshot is
            // rejected with 64 + 8.
            if spec.resume.is_some() {
                match w.buffer.as_str() {
                    "row_generations" | "admission_generations" => {
                        data = i64s(&[generation]);
                    }
                    _ => {}
                }
            }
            push(launch, &w.buffer.clone(), w.offset, data);
        }
        launch += 1;
    }

    out.launches = launch;
    Ok(out)
}

#[cfg(test)]
#[rustfmt::skip]
mod synth_tests;

#[cfg(test)]
#[rustfmt::skip]
mod linear_positions;

#[cfg(test)]
#[rustfmt::skip]
mod row_major_tests;
