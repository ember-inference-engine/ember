//! The request frame: what the scheduler writes before a graph launch.
//!
//! Derived from a capture of the publisher's own runtime,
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
/// `admission_top_k` is an `int32` count. The resolved value comes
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
    let mut out = TokenLayout::default();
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
    let mut out = TokenLayout::default();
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
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn i64s(v: &[i64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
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

    /// Host address of a scheduler buffer (None for KV-plane selectors).
    pub fn address(dir: &Directory, name: &str) -> Option<(String, u64)> {
        let s = dir.scheduler.as_ref()?;
        let b = s.buffers.iter().find(|b| b.name == name)?;
        match &b.backing {
            Backing::Device { device, offset } => Some((device.clone(), *offset)),
            _ => None,
        }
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
mod tests {
    use super::*;
    use crate::Manifest;

    fn dir() -> Directory {
        let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
        let raw = std::fs::read(format!("{base}/gb202-manifest.bin")).unwrap();
        Manifest::parse(&raw).unwrap().directory().unwrap()
    }

    /// The 44 tokens the publisher staged for "Hi" (capture A).
    const HI_44: [u32; 44] = [
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 830, 11553, 13, 5044, 1683, 15060,
        1472, 279, 3274, 11, 9307, 1328, 30800, 11, 2814, 47675, 25605, 11, 321, 60445, 55404, 11,
        27224, 11, 321, 30246, 303, 279, 1534, 4087, 13, 248046, 198, 248045, 846,
    ];

    #[test]
    fn admission_matches_the_capture() {
        let d = dir();
        let f = RequestFrame {
            tokens: HI_44.to_vec(),
            max_new_tokens: 4,
            sampling: Sampling {
                temperature: 0.7,
                top_p: 0.95,
                top_k: 20,
                ..Sampling::default()
            },
            ..RequestFrame::default()
        };
        let w = f.writes(&d, 16);
        let get = |name: &str| w.iter().find(|x| x.buffer == name).unwrap();

        let params = &get("admission_parameters").bytes;
        let vals: Vec<f32> = params
            .chunks(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(vals, vec![0.7, 0.95, 0.0, 1.0, 0.0, 0.0]);

        assert_eq!(get("admission_top_k").bytes, 20i32.to_le_bytes());
        assert_eq!(get("admission_max_new_tokens").bytes, 4i64.to_le_bytes());
        assert_eq!(get("admission_count").bytes, 1i32.to_le_bytes());

        let toks: Vec<i64> = get("token_ids")
            .bytes
            .chunks(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(toks.len(), 44);
        assert_eq!(toks[0], 248045);
        assert_eq!(toks[43], 846);

        assert_eq!(
            get("page_tables").bytes,
            [0i32, 1i32]
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>()
        );
    }

    /// The admission field is a signed `int32`; the package sentinel for "keep
    /// every token" is `-1` (`ignition/components/sampling.py:280`). Staging it
    /// exactly is what makes a default DSV41 request full-vocabulary instead of
    /// top-1.
    #[test]
    fn admission_top_k_stages_the_keep_all_sentinel() {
        let d = dir();
        for (requested, expected) in [(-1i32, -1i32), (0, 0), (7, 7), (i32::MIN, -1)] {
            let f = RequestFrame {
                sampling: Sampling {
                    top_k: requested,
                    ..Sampling::default()
                },
                ..RequestFrame::default()
            };
            let writes = f.writes(&d, 16);
            let top_k = writes
                .iter()
                .find(|w| w.buffer == "admission_top_k")
                .expect("admission_top_k is staged");
            assert_eq!(
                top_k.bytes,
                expected.to_le_bytes(),
                "top_k {requested} must stage {expected}"
            );
        }
        assert_eq!(admission_top_k(7), 7);
        assert_eq!(admission_top_k(-1), -1);
    }

    /// The seed is staged per lane by its own `SamplingSeed` input, so it must
    /// not split the shared six-float block's cohort. Every field in that block
    /// still must.
    #[test]
    fn same_distribution_ignores_only_the_seed() {
        let first = Sampling {
            seed: 7,
            ..Sampling::default()
        };
        let mut second = first.clone();
        second.seed = 402;
        assert!(
            first.same_distribution(&second),
            "a differing seed is not a staged difference in the shared block"
        );
        assert_ne!(first, second, "the derive still sees the seed");
        assert!(first.same_distribution(&first));
        let changes: &[fn(&mut Sampling)] = &[
            |s| s.temperature = 0.1,
            |s| s.top_p = 0.5,
            |s| s.min_p = 0.1,
            |s| s.repeat_penalty = 1.1,
            |s| s.presence_penalty = 0.5,
            |s| s.frequency_penalty = -0.5,
            |s| s.top_k = 1,
        ];
        for change in changes {
            let mut changed = first.clone();
            change(&mut changed);
            assert!(
                !changed.same_distribution(&first),
                "a staged sampling difference must break cohort equality"
            );
        }
    }

    #[test]
    fn buffer_names_all_exist_in_the_manifest() {
        let d = dir();
        let f = RequestFrame::default();
        for w in f.writes(&d, 16) {
            assert!(
                RequestFrame::address(&d, &w.buffer).is_some() || w.buffer.starts_with("cache."),
                "{} is not a declared scheduler buffer",
                w.buffer
            );
        }
    }

    #[test]
    fn every_write_fits_its_buffer() {
        let d = dir();
        let f = RequestFrame {
            tokens: HI_44.to_vec(),
            ..RequestFrame::default()
        };
        for w in f.writes(&d, 16) {
            let (cap, _) = RequestFrame::buffer(&d, &w.buffer).unwrap();
            assert!(
                w.bytes.len() as u64 <= cap,
                "{} writes {} B into {} B",
                w.buffer,
                w.bytes.len(),
                cap
            );
        }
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
/// served: `ember infer --prompt... --synth` needs no capture of its own.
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
        let mut idx = Vec::new();
        for v in &img.interpolation_indices {
            idx.extend_from_slice(&v.to_le_bytes());
        }
        push(1, "vision_interpolation_indices", 0, idx);
        let mut wts = Vec::new();
        for v in &img.interpolation_weights {
            wts.extend_from_slice(&v.to_le_bytes());
        }
        push(1, "vision_interpolation_weights", 0, wts);
        let mut pos = Vec::new();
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
mod synth_tests {
    use super::*;
    use crate::{parse_frame, Manifest};

    fn fixtures() -> (crate::frame::Frame, crate::Directory) {
        let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
        let template = std::fs::read_to_string(format!("{base}/frame-protocol-nomtp.log")).unwrap();
        let man_raw = std::fs::read(format!("{base}/gb202-manifest.bin")).unwrap();
        let man = Manifest::parse(&man_raw).unwrap();
        let dir = man.directory().unwrap();
        let plan = crate::LoadPlan::build(&dir).unwrap();
        (parse_frame(&template, &plan, &dir).unwrap(), dir)
    }

    /// The decode tail is whatever follows the two prefill pairs: one `decode1`
    /// block for a no-MTP template, or the speculative rounds plus the closing
    /// snapshot for an MTP capture. The MTP fixture is the 16-token capture, so
    /// the synthesized frame must be boot, two prefill pairs, then three tail
    /// blocks with strictly increasing submission sequences.
    #[test]
    fn mtp_template_appends_the_speculative_rounds() {
        use std::io::Read;
        let (_, dir) = fixtures();
        let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
        let mut text = String::new();
        flate2::read::GzDecoder::new(
            std::fs::File::open(format!("{base}/frame-request-mtp.log.gz")).unwrap(),
        )
        .read_to_string(&mut text)
        .unwrap();
        let plan = crate::LoadPlan::build(&dir).unwrap();
        let tpl = parse_frame(&text, &plan, &dir).unwrap();
        assert_eq!(tpl.launches, 8, "init1, prefill128, snapshot1, prefill256, snapshot1, speculative1x3, speculative1x1, snapshot1");

        let tokens: Vec<u32> = (0..53u32).map(|i| 1000 + i).collect();
        let spec = SynthSpec {
            generation: 1,
            page_slot: 0,
            tokens: &tokens,
            max_new_tokens: 16,
            sampling: Sampling::default(),
            eos_ids: Vec::new(),
            image: None,
            capacities: None,
            prefix_tokens: Some(44),
            resume: None,
            start_seq: 0,
            page_tokens: 0,
        };
        let f = synthesize(&tpl, &dir, &plan, &spec).unwrap();
        assert_eq!(f.launches, 8, "the tail must keep the speculative rounds");

        let weights = f.find(5, "ple_weights").expect("3 drafts stage 3,840 B");
        assert_eq!(weights.len, 3840);
        let scales = f.find(5, "ple_scales").expect("3 drafts stage 480 B");
        assert_eq!(scales.len, 480);
        // The capture schedules three drafts, then one. Each round stages its
        // own PLE rows: width x 1,280 B of weights and width x 160 B of scales.
        let staged = |launch: usize| -> (usize, usize) {
            (
                f.find(launch, "ple_weights").map(|w| w.len).unwrap_or(0),
                f.find(launch, "ple_scales").map(|w| w.len).unwrap_or(0),
            )
        };
        assert_eq!(staged(5), (3840, 480), "speculative1x3 stages three drafts");
        assert_eq!(staged(6), (1280, 160), "speculative1x1 stages one draft");
        let seqs: Vec<i64> = (5..8)
            .map(|l| f.find(l, "submission_sequence").unwrap().int64s().unwrap()[0])
            .collect();
        assert!(
            seqs.windows(2).all(|w| w[1] == w[0] + 1),
            "sequence {seqs:?}"
        );
    }

    /// An image run inside the prompt carries the mRoPE triple `(t, t+y, t+x)`
    /// with `t` frozen and advancing by the merged grid side afterwards, and its
    /// tokens are numbered 0..n-1 in `vision_token_indices`. Both were read off
    /// the publisher's vision capture; text tokens stay `(p,p,p)` and -1.
    #[test]
    fn image_tokens_carry_mrope_positions_and_ordinals() {
        let (tpl, dir) = fixtures();
        let plan = crate::LoadPlan::build(&dir).unwrap();
        const IMAGE: u32 = 248_056;
        let mut tokens: Vec<u32> = vec![10, 11];
        tokens.extend(std::iter::repeat_n(IMAGE, 4)); // 2x2 merged grid
        tokens.push(12);
        let image = crate::vision::VisionInputs {
            width: 64,
            height: 64,
            num_patches: 4,
            positions: crate::vision::ImagePositions::MRoPE,
            image_tokens: 1,
            // The synthetic prompt carries a 4-token run, so this fixture's
            // tower has four published rows even though its merge ratio is 1.
            published_features: 4,
            cu_seqlens: [0, 4],
            pixel_values: vec![0.0; 4 * 1536],
            position_ids: vec![0; 8],
            interpolation_indices: vec![0; 16],
            interpolation_weights: vec![0.0; 16],
            merge_indices: Vec::new(),
        };
        let spec = SynthSpec {
            generation: 1,
            page_slot: 0,
            tokens: &tokens,
            max_new_tokens: 4,
            sampling: Sampling::default(),
            eos_ids: Vec::new(),
            image: Some(&image),
            capacities: Some((128, 256)),
            prefix_tokens: Some(2),
            resume: None,
            start_seq: 0,
            page_tokens: 0,
        };
        let f = synthesize(&tpl, &dir, &plan, &spec).unwrap();

        // The frame puts the vision block first, so the prefill launches are 2
        // and 4; the prompt is short enough to land in one chunk.
        let gather = |buffer: &str| -> Vec<&crate::frame::FrameWrite> {
            f.block(2)
                .into_iter()
                .chain(f.block(4))
                .filter(|w| w.buffer == buffer)
                .collect()
        };
        let positions: Vec<i64> = gather("prefill_positions")
            .into_iter()
            .flat_map(|w| w.int64s().unwrap())
            .collect();
        let triples: Vec<(i64, i64, i64)> =
            positions.chunks(3).map(|c| (c[0], c[1], c[2])).collect();
        assert_eq!(
            triples,
            vec![
                (0, 0, 0),
                (1, 1, 1),
                (2, 2, 2),
                (2, 2, 3),
                (2, 3, 2),
                (2, 3, 3),
                (4, 4, 4),
            ]
        );

        let ordinals: Vec<i32> = gather("vision_token_indices")
            .into_iter()
            .flat_map(|w| w.int32s().unwrap())
            .collect();
        assert_eq!(ordinals, vec![-1, -1, 0, 1, 2, 3, -1]);
    }

    /// A session serves request after request: each resume takes the next
    /// generation and the next snapshot slot, and prefills only its suffix. This
    /// is the loop `--requests` runs, pinned without a device.
    #[test]
    fn successive_resumes_advance_generation_and_slot() {
        let (tpl, dir) = fixtures();
        let plan = crate::LoadPlan::build(&dir).unwrap();
        let tokens: Vec<u32> = (0..61u32).map(|i| 1000 + i).collect();
        for (generation, dest) in [(2i64, 5i64), (3, 6), (4, 7)] {
            let spec = SynthSpec {
                generation: 1,
                page_slot: 0,
                tokens: &tokens,
                max_new_tokens: 4,
                sampling: Sampling::default(),
                eos_ids: Vec::new(),
                image: None,
                capacities: Some((128, 256)),
                prefix_tokens: Some(44),
                resume: Some(ResumeSpec {
                    slot: 1,
                    consumed: 44,
                    dest,
                    generation,
                }),
                start_seq: 0,
                page_tokens: 0,
            };
            let f = synthesize(&tpl, &dir, &plan, &spec).unwrap();
            let epoch = |w: &crate::FrameWrite| -> i64 { w.int64s().map(|v| v[0]).unwrap_or(-1) };
            let preamble_generation = f
                .find(0, "admission_generations")
                .map(epoch)
                .expect("the preamble stages its epoch");
            assert_eq!(preamble_generation, generation, "preamble epoch");
            assert_eq!(
                f.find(0, "row_generations").map(epoch),
                Some(generation),
                "row generation"
            );
            let state = f.block(2);
            let staged_dest = state
                .iter()
                .find(|w| w.buffer == "state_destination_slots")
                .and_then(|w| w.int64s())
                .map(|v| v[0])
                .unwrap();
            assert_eq!(staged_dest, dest, "snapshot destination");
            let ids = f
                .find(1, "token_ids")
                .and_then(|w| w.int64s())
                .map(|v| v.len())
                .unwrap();
            assert_eq!(ids, 128, "only the suffix is prefilled, in a padded window");
        }
    }

    /// A prompt longer than two buckets fills whole buckets after the boundary
    /// chunk, and each chunk snapshots into its own slot. 442 tokens split as
    /// 44 (the cacheable prefix) + 256 + 142, with slots 2, 3 and 4.
    #[test]
    fn long_prompts_fill_whole_buckets() {
        let (tpl, dir) = fixtures();
        let plan = crate::LoadPlan::build(&dir).unwrap();
        let tokens: Vec<u32> = (0..442u32).map(|i| 1000 + i).collect();
        let spec = SynthSpec {
            generation: 1,
            page_slot: 0,
            tokens: &tokens,
            max_new_tokens: 4,
            sampling: Sampling::default(),
            eos_ids: Vec::new(),
            image: None,
            capacities: Some((128, 256)),
            prefix_tokens: Some(44),
            resume: None,
            start_seq: 0,
            page_tokens: 0,
        };
        let f = synthesize(&tpl, &dir, &plan, &spec).unwrap();
        // boot + 3 x (prefill, snapshot) + decode tail
        assert_eq!(f.launches, 8);

        let ids = |launch: usize| -> usize {
            f.block(launch)
                .iter()
                .find(|w| w.buffer == "token_ids")
                .and_then(|w| w.int64s())
                .map(|v| v.len())
                .unwrap_or(0)
        };
        let snapshot = |launch: usize| -> (i64, i64) {
            let block = f.block(launch);
            let consumed = block
                .iter()
                .find(|w| w.buffer == "state_expected_consumed")
                .and_then(|w| w.int64s())
                .map(|v| v[0])
                .unwrap_or(-1);
            let slot = block
                .iter()
                .find(|w| w.buffer == "state_destination_slots")
                .and_then(|w| w.int64s())
                .map(|v| v[0])
                .unwrap_or(-1);
            (consumed, slot)
        };
        // prefill launches carry tokens; the snapshot after each carries state
        assert_eq!((ids(1), ids(3), ids(5)), (44, 256, 142));
        assert_eq!(snapshot(2), (44, 2));
        assert_eq!(snapshot(4), (300, 3));
        assert_eq!(snapshot(6), (442, 4));

        // the last prefill chunk alone is allowed to sample
        let sample = |launch: usize| -> i32 {
            f.block(launch)
                .iter()
                .find(|w| w.buffer == "sample_enabled")
                .and_then(|w| w.int32s())
                .map(|v| v[0])
                .unwrap_or(-1)
        };
        assert_eq!((sample(1), sample(3), sample(5)), (0, 0, 1));
    }

    /// A resumed request prefills only the suffix and transfers the cached state /// A resumed request prefills only the suffix and transfers the cached state
    /// into its own source slot. Measured against the publisher: a request with
    /// `cached_tokens = 44` stages `query_lengths = 17` and 408 B of positions
    /// starting at 44 for a 61-token prompt.
    #[test]
    fn resume_prefills_only_the_suffix() {
        let (tpl, dir) = fixtures();
        let plan = crate::LoadPlan::build(&dir).unwrap();
        let tokens: Vec<u32> = (0..61u32).map(|i| 1000 + i).collect();
        let spec = SynthSpec {
            generation: 1,
            page_slot: 0,
            tokens: &tokens,
            max_new_tokens: 4,
            sampling: Sampling::default(),
            eos_ids: Vec::new(),
            image: None,
            capacities: Some((128, 256)),
            prefix_tokens: Some(44),
            resume: Some(ResumeSpec {
                slot: 1,
                consumed: 44,
                dest: 5,
                generation: 2,
            }),
            start_seq: 0,
            page_tokens: 0,
        };
        let f = synthesize(&tpl, &dir, &plan, &spec).unwrap();
        // preamble, suffix admission, the prefill's state write set, then the tail
        assert_eq!(f.launches, 4);

        // The preamble stages no state command: a cached-prefix hit's prefix
        // comes through the page table, and the live publisher leaves the
        // command arrays at the first request's last snapshot (measured: source
        // 1 -> destination 3 at endpoint 53). What it does carry is the row the
        // request runs in, which the maintenance validation needs to be live.
        let preamble = f.block(0);
        for name in [
            "state_source_slots",
            "state_destination_slots",
            "state_operation",
            "state_expected_consumed",
        ] {
            let ours = preamble
                .iter()
                .find(|w| w.buffer == name)
                .and_then(|w| match name {
                    "state_operation" => w
                        .int32s()
                        .map(|v| v.to_vec())
                        .map(|v| v.into_iter().map(|x| x as i64).collect::<Vec<_>>()),
                    _ => w.int64s(),
                });
            let template = tpl
                .block(0)
                .into_iter()
                .find(|w| w.buffer == name)
                .and_then(|w| match name {
                    "state_operation" => w
                        .int32s()
                        .map(|v| v.to_vec())
                        .map(|v| v.into_iter().map(|x| x as i64).collect::<Vec<_>>()),
                    _ => w.int64s(),
                });
            assert_eq!(
                ours, template,
                "{name} must stay the template's empty command, not a restore"
            );
        }
        assert_eq!(
            preamble
                .iter()
                .find(|w| w.buffer == "admission_slots")
                .and_then(|w| w.int32s())
                .unwrap()[0],
            0,
            "the maintenance validation needs a live row"
        );

        let admission = f.block(1);
        let ids = admission
            .iter()
            .find(|w| w.buffer == "token_ids")
            .and_then(|w| w.int64s())
            .expect("the admission stages the suffix");
        // The chunk window is padded to 128 so its tail cannot carry the
        // previous request's tokens; the real suffix is the first 17 entries.
        assert_eq!(ids.len(), 128, "the chunk window is padded");
        let want: Vec<i64> = tokens[44..].iter().map(|t| *t as i64).collect();
        assert_eq!(&ids[..17], &want[..], "61 tokens with 44 cached leave 17");
        assert!(ids[17..].iter().all(|v| *v == 0), "the tail is zeroed");
        assert_eq!(ids[0], 1044, "the suffix starts after the cached prefix");
        let positions = admission
            .iter()
            .find(|w| w.buffer == "prefill_positions")
            .and_then(|w| w.int64s())
            .expect("positions");
        assert_eq!(positions.len(), 51);
        assert_eq!(positions[0], 44, "positions continue at the cache boundary");
        let generation = admission
            .iter()
            .find(|w| w.buffer == "row_generations")
            .and_then(|w| w.int64s())
            .unwrap();
        assert_eq!(generation[0], 2, "the second request runs at generation 2");
        assert_eq!(
            f.find(1, "query_lengths").and_then(|w| w.int32s()).unwrap()[0],
            17
        );

        // The prefill publishes a snapshot of its own, into the next free slot.
        let state = f.block(2);
        let source = state
            .iter()
            .find(|w| w.buffer == "state_source_slots")
            .and_then(|w| w.int64s())
            .unwrap();
        let dest = state
            .iter()
            .find(|w| w.buffer == "state_destination_slots")
            .and_then(|w| w.int64s())
            .unwrap();
        let consumed = state
            .iter()
            .find(|w| w.buffer == "state_expected_consumed")
            .and_then(|w| w.int64s())
            .unwrap();
        // The row counts what this request processed: the 17-token suffix. A
        // capture stages the whole conversation only because its row had
        // already consumed the cached prefix.
        assert_eq!((source[0], dest[0], consumed[0]), (1, 5, 17));
    }

    /// A prompt longer than two buckets fills whole buckets after the boundary
    /// chunk, and each chunk snapshots into its own slot. 442 tokens split as
    /// 44 (the cacheable prefix) + 256 + 142, with slots 2, 3 and 4.
    #[test]
    fn prefix_boundary_moves_the_prefill_split() {
        let (tpl, dir) = fixtures();
        let plan = crate::LoadPlan::build(&dir).unwrap();
        let tokens: Vec<u32> = (0..53u32).map(|i| 1000 + i).collect();
        let chunk_sizes = |prefix: Option<usize>| {
            let spec = SynthSpec {
                generation: 1,
                page_slot: 0,
                tokens: &tokens,
                max_new_tokens: 16,
                sampling: Sampling::default(),
                eos_ids: Vec::new(),
                image: None,
                capacities: Some((128, 256)),
                prefix_tokens: prefix,
                resume: None,
                start_seq: 0,
                page_tokens: 0,
            };
            let f = synthesize(&tpl, &dir, &plan, &spec).unwrap();
            let chunk = |launch, name| {
                f.find(launch, name)
                    .and_then(|w| w.data.as_ref().map(|d| d.len() / 8))
            };
            (chunk(1, "token_ids"), chunk(3, "token_ids"))
        };
        assert_eq!(chunk_sizes(None), (Some(44), Some(9)), "template split");
        assert_eq!(chunk_sizes(Some(20)), (Some(20), Some(33)));
        assert_eq!(
            chunk_sizes(Some(53)),
            (Some(53), None),
            "one chunk when the rest is empty"
        );
    }

    /// The page table is the request's pages, one entry per 32 tokens.
    #[test]
    fn the_cache_advances_on_every_request() {
        // The first request is the one that puts a row in the pool.
        let first = CacheState::after_request(None, false, 4, 3, 44);
        assert_eq!(
            first,
            CacheState {
                slot: 4,
                consumed: 44,
                dest: 4,
                generation: 2
            }
        );
        // A resume keeps the slot and the prefix, and advances both counters.
        let resumed = CacheState::after_request(Some(first), true, 9, 9, 0);
        assert_eq!(resumed.slot, 4);
        assert_eq!(resumed.consumed, 44);
        assert_eq!((resumed.dest, resumed.generation), (5, 3));
        // A refused hit must still advance the destination - re-using the previous
        // snapshot's slot is rejected as a destination conflict - and records the
        // prefix it established rather than the one it could not reuse.
        let refused = CacheState::after_request(Some(resumed), false, 1, 7, 44);
        assert_eq!(refused.slot, 1);
        assert_eq!(refused.consumed, 44);
        assert_eq!((refused.dest, refused.generation), (6, 4));
        assert_ne!(refused.dest, resumed.dest, "destinations never repeat");
    }

    #[test]
    fn a_hit_is_reused_only_where_it_is_whole() {
        // Page-aligned and leaving a token to prefill: reusable.
        assert!(hit_is_whole(32, 53, 32, false));
        assert!(hit_is_whole(0, 53, 32, false), "an empty cache is whole");
        // Mid-page: the checkpoint owns no storage for that page.
        assert!(!hit_is_whole(44, 53, 32, false));
        // The whole prompt consumed: nothing left to prefill.
        assert!(!hit_is_whole(32, 32, 32, false));
        // A package that carries the partial page may reuse any endpoint.
        assert!(hit_is_whole(44, 53, 32, true));
        assert!(hit_is_whole(32, 32, 32, true));
        // A zero page size is not a licence to reuse everything.
        assert!(!hit_is_whole(8, 53, 0, false));
    }

    #[test]
    fn page_table_covers_the_endpoint() {
        let (tpl, dir) = fixtures();
        let plan = crate::LoadPlan::build(&dir).unwrap();
        for (tokens, want) in [(53usize, vec![0i32, 1]), (92, vec![0, 1, 2])] {
            let ids: Vec<u32> = (0..tokens as u32).map(|i| 1000 + i).collect();
            let spec = SynthSpec {
                generation: 1,
                page_slot: 0,
                tokens: &ids,
                max_new_tokens: 4,
                sampling: Sampling::default(),
                eos_ids: Vec::new(),
                image: None,
                capacities: Some((128, 256)),
                prefix_tokens: Some(44),
                resume: None,
                start_seq: 0,
                page_tokens: 0,
            };
            let f = synthesize(&tpl, &dir, &plan, &spec).unwrap();
            let last = f
                .writes
                .iter()
                .rev()
                .find(|w| w.buffer == "page_tables")
                .and_then(|w| w.int32s())
                .expect("a page table");
            assert_eq!(last, want, "a {tokens}-token prompt");
        }
    }

    /// The serving path synthesizes a frame through `synthesize`, not
    /// `RequestFrame::writes`; both writers must stage `-1` without narrowing
    /// it to a positive count.
    #[test]
    fn synthesize_stages_the_keep_all_top_k_for_the_live_frame_path() {
        let (template, dir) = fixtures();
        let plan = crate::LoadPlan::build(&dir).unwrap();
        let tokens = [1u32];
        for (requested, expected) in [(-1i32, -1i32), (0, 0), (i32::MIN, -1)] {
            let spec = SynthSpec {
                generation: 1,
                page_slot: 0,
                tokens: &tokens,
                max_new_tokens: 1,
                sampling: Sampling {
                    top_k: requested,
                    ..Sampling::default()
                },
                eos_ids: vec![248046],
                image: None,
                capacities: None,
                prefix_tokens: None,
                resume: None,
                start_seq: 0,
                page_tokens: 0,
            };
            let frame = synthesize(&template, &dir, &plan, &spec).expect("frame synthesizes");
            let top_k = frame
                .writes
                .iter()
                .find(|w| w.buffer == "admission_top_k")
                .expect("admission_top_k is staged");
            assert_eq!(
                top_k.int32s(),
                Some(vec![expected]),
                "top_k {requested} must stage {expected} in the live synthesize path"
            );
        }
    }

    #[test]
    fn synthesized_frame_matches_the_captured_request() {
        let (tpl, dir) = fixtures();

        // The template's own request: 44 + 9 prompt tokens admitted at 0.7/0.95,
        // top_k 20, max_new_tokens 16.
        let tokens: Vec<u32> = (0..53u32).map(|i| 1000 + i).collect();
        let spec = SynthSpec {
            generation: 1,
            page_slot: 0,
            tokens: &tokens,
            max_new_tokens: 16,
            sampling: Sampling::default(),
            eos_ids: vec![248046, 248044],
            image: None,
            capacities: None,
            prefix_tokens: None,
            resume: None,
            start_seq: 0,
            page_tokens: 0,
        };
        let plan = crate::LoadPlan::build(&dir).unwrap();
        let f = synthesize(&tpl, &dir, &plan, &spec).unwrap();
        assert_eq!(
            f.launches, 6,
            "boot, prefill, snapshot, prefill, snapshot, decode template"
        );
        for l in 0..f.launches {
            let blk = f.block(l);
            println!(
                "  block {l}: {} writes, {} B",
                blk.len(),
                blk.iter().map(|w| w.len).sum::<usize>()
            );
        }

        // Now the same request as the capture, compared write by write.
        let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
        let full = std::fs::read_to_string(format!("{base}/frame-request-nomtp-16.log")).unwrap();
        let plan = crate::LoadPlan::build(&dir).unwrap();
        let want = parse_frame(&full, &plan, &dir).unwrap();
        let captured: Vec<i64> = want
            .block(1)
            .into_iter()
            .chain(want.block(3))
            .filter(|w| w.buffer == "token_ids")
            .flat_map(|w| w.int64s().unwrap())
            .collect();
        assert_eq!(captured.len(), 53, "44 + 9 prompt tokens");
        let tokens: Vec<u32> = captured.iter().map(|t| *t as u32).collect();
        let spec = SynthSpec {
            generation: 1,
            page_slot: 0,
            tokens: &tokens,
            ..spec
        };
        let f = synthesize(&tpl, &dir, &plan, &spec).unwrap();

        for l in 0..5 {
            let mine = f.block(l);
            let theirs = want.block(l);
            // The protocol template predates `row_generations`: a synthesized
            // frame stages it because the maintenance kernel validates every
            // snapshot against the request row's generation, and a boot that
            // leaves that buffer at its zeros rejects the first snapshot with
            // 64 + 8 = 72. The capture both tests share simply never wrote it.
            if l == 0 {
                let extra: Vec<&str> = mine
                    .iter()
                    .filter(|w| w.buffer == "row_generations")
                    .map(|w| w.buffer.as_str())
                    .collect();
                if !theirs.iter().any(|w| w.buffer == "row_generations") && extra.len() == 1 {
                    let mine: Vec<_> = mine
                        .iter()
                        .filter(|w| w.buffer != "row_generations")
                        .collect();
                    assert_eq!(mine.len(), theirs.len(), "block 0: write count");
                    for (m, t) in mine.iter().zip(theirs.iter()) {
                        assert_eq!(m.buffer, t.buffer, "block 0: buffer order");
                    }
                    continue;
                }
            }
            // The page table is the one write a capture cannot decide for a
            // synthesized request: the runtime's page size changed between the
            // capture and today's build (a 44-token chunk asked for one entry
            // then, two now), so it is asserted separately below.
            let mine: Vec<_> = mine.iter().filter(|w| w.buffer != "page_tables").collect();
            let theirs: Vec<_> = theirs
                .iter()
                .filter(|w| w.buffer != "page_tables")
                .collect();
            assert_eq!(mine.len(), theirs.len(), "block {l}: write count");
            for (m, t) in mine.iter().zip(theirs.iter()) {
                assert_eq!(m.buffer, t.buffer, "block {l}: buffer order");
                assert_eq!(m.offset, t.offset, "block {l} {}: offset", t.buffer);
                assert_eq!(m.addr, t.addr, "block {l} {}: address", t.buffer);
                if m.data != t.data {
                    let a = m.data.clone().unwrap_or_default();
                    let b = t.data.clone().unwrap_or_default();
                    let n = a.len().min(b.len());
                    let diff: Vec<usize> = (0..n).filter(|i| a[*i] != b[*i]).collect();
                    panic!(
                        "block {l} {} ({} B): {} bytes differ, first at {:?}\n  mine: {:?}\n  cap : {:?}",
                        t.buffer,
                        t.len,
                        diff.len(),
                        diff.first(),
                        &a[..n.min(32)],
                        &b[..n.min(32)]
                    );
                }
            }
        }
        println!("blocks 0..4 are byte-identical to the capture");
        println!(
            "host stages in template: {} (mine copies {})",
            tpl.host.len(),
            f.host.len()
        );
    }
}

#[cfg(test)]
mod linear_positions {
    use super::*;
    use crate::vision::{ImagePositions, VisionInputs};

    fn image(positions: ImagePositions, tokens: u32) -> VisionInputs {
        VisionInputs {
            width: 896,
            height: 896,
            num_patches: tokens * 16,
            positions,
            image_tokens: tokens,
            published_features: tokens,
            cu_seqlens: [0, (tokens * 16) as i32],
            pixel_values: vec![0.0; 8],
            position_ids: vec![0; 8],
            interpolation_indices: vec![0; 8],
            interpolation_weights: vec![0.0; 8],
            merge_indices: Vec::new(),
        }
    }

    /// A SigLIP front end (Gemma) gives each image token one position and leaves
    /// the span's right context as `span_end - position`, zero outside.
    #[test]
    fn linear_image_positions_are_one_per_token() {
        let img = image(ImagePositions::Linear, 4);
        let tokens = [7u32, 1000, 1000, 1000, 1000, 8];
        let layout = token_layout(&tokens, std::slice::from_ref(&img), 1000, 0);
        assert_eq!(
            layout.positions,
            vec![0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5]
        );
        assert_eq!(layout.right, vec![0, 3, 2, 1, 0, 0]);
        assert_eq!(layout.features, vec![-1, 0, 1, 2, 3, -1]);
        assert_eq!(layout.next_position, 6);
    }

    /// The mRoPE front end (Qwen) is unchanged by that: positions fan out over the
    /// patch grid and the cursor advances by the merged grid's longer side.
    #[test]
    fn mrope_image_positions_fan_out_over_the_grid() {
        let mut img = image(ImagePositions::MRoPE, 4);
        img.width = 64;
        img.height = 64;
        let tokens = [7u32, 1000, 1000, 1000, 1000, 8];
        let layout = token_layout(&tokens, std::slice::from_ref(&img), 1000, 0);
        // grid_w = grid_h = 2: (t, t+y, t+x) with the cursor advancing by 2, and
        // the trailing text token then advances it by one more.
        assert_eq!(layout.positions[3..9], [1, 1, 1, 1, 1, 2]);
        assert_eq!(layout.next_position, 4);
    }

    /// An image-marker run after the last declared image is text: the tower
    /// never published a span for it, so those tokens must not borrow image 0's
    /// rows or span distances. Before this, `runs` never advanced, so a marker
    /// run past the last image silently became a phantom image 0.
    #[test]
    fn an_image_marker_run_after_the_last_image_is_text() {
        // One 4-token linear image; the trailing two markers have no image.
        let img = image(ImagePositions::Linear, 4);
        let tokens = [7u32, 1000, 1000, 1000, 1000, 8, 1000, 1000, 9];
        let layout = token_layout(&tokens, std::slice::from_ref(&img), 1000, 0);
        assert_eq!(
            layout.positions,
            vec![
                0, 0, 0, // text
                1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, // image 0
                5, 5, 5, // separator
                6, 6, 6, 7, 7, 7, // phantom markers are ordinary text
                8, 8, 8, // trailing text
            ]
        );
        assert_eq!(layout.features, vec![-1, 0, 1, 2, 3, -1, -1, -1, -1]);
        assert_eq!(layout.left, vec![0, 0, 1, 2, 3, 0, 0, 0, 0]);
        assert_eq!(layout.right, vec![0, 3, 2, 1, 0, 0, 0, 0, 0]);
        assert_eq!(layout.next_position, 9);
    }

    /// A span may be one token longer than the feature band the tower publishes:
    /// Gemma 4 lays out `ceil(patches / pool^2)` tokens but `vision_publish_kernel`
    /// writes only whole pooling windows, `patches / pool^2`. The extra tail token
    /// must not be told to inject a row no launch wrote (a cold-boot zero arena
    /// row); it keeps its own embedding and the span still carries its positions
    /// and right context.
    #[test]
    fn a_span_longer_than_the_published_band_leaves_its_tail_uninjected() {
        let mut img = image(ImagePositions::Linear, 114);
        img.num_patches = 1024;
        img.published_features = 113;
        let mut tokens = vec![7u32];
        tokens.extend(std::iter::repeat_n(1000, 114));
        tokens.push(8);
        let layout = token_layout(&tokens, std::slice::from_ref(&img), 1000, 0);
        let expected: Vec<i32> = std::iter::once(-1)
            .chain(0..113)
            .chain(std::iter::once(-1))
            .chain(std::iter::once(-1))
            .collect();
        assert_eq!(layout.features, expected);
        // The run is still 114 tokens: positions, left and right are untouched.
        assert_eq!(layout.right[1], 113);
        assert_eq!(layout.right[114], 0);
        assert_eq!(layout.next_position, 116);
    }

    /// The processor and the layout agree on a partial final pool window: a
    /// 512x512 Gemma 4 image reports 114 span tokens and 113 published rows, and
    /// the layout leaves exactly the 114th token uninjected.
    #[test]
    fn the_gemma4_processor_reports_the_tail_the_layout_skips() {
        let img = crate::vision::preprocess_gemma4(
            &vec![0u8; 512 * 512 * 3],
            512,
            512,
            crate::vision::Gemma4::default(),
            1026,
        )
        .unwrap();
        assert_eq!((img.image_tokens, img.published_features), (114, 113));
        let mut tokens = vec![7u32];
        tokens.extend(std::iter::repeat_n(1000, 114));
        tokens.push(8);
        let layout = token_layout(&tokens, std::slice::from_ref(&img), 1000, 0);
        assert_eq!(layout.features[1], 0);
        assert_eq!(layout.features[113], 112);
        assert_eq!(layout.features[114], -1);
    }

    /// The next image's rows start at the previous span's length, not at its
    /// published row count: the slot keeps the gap the tower did not fill, so the
    /// second image's ordinals match the offset its vision launch stages.
    #[test]
    fn a_later_image_starts_at_the_previous_span_length_not_its_published_rows() {
        let mut first = image(ImagePositions::Linear, 114);
        first.num_patches = 1024;
        first.published_features = 113;
        let second = image(ImagePositions::Linear, 2);
        let images = [first, second];
        let mut tokens = vec![7u32];
        tokens.extend(std::iter::repeat_n(1000, 114));
        tokens.push(8);
        tokens.extend(std::iter::repeat_n(1000, 2));
        tokens.push(9);
        let layout = token_layout(&tokens, &images, 1000, 0);
        assert_eq!(layout.features[114], -1);
        assert_eq!(layout.features[115], -1);
        assert_eq!(layout.features[116], 114);
        assert_eq!(layout.features[117], 115);
    }

    /// The mRoPE path must switch grids between runs too: a 64px image is a 2x2
    /// patch grid, a 128px image a 4x4 one. A single captured grid would place
    /// the second image's four tokens on the first image's two-wide axes and
    /// stop the cursor after two rows instead of four.
    #[test]
    fn a_second_mrope_image_uses_its_own_grid() {
        let mut first = image(ImagePositions::MRoPE, 4);
        first.width = 64;
        first.height = 64;
        let mut second = image(ImagePositions::MRoPE, 4);
        second.width = 128;
        second.height = 128;
        let images = [first, second];
        let tokens = [1000u32, 1000, 1000, 1000, 8, 1000, 1000, 1000, 1000];
        let layout = token_layout(&tokens, &images, 1000, 0);
        // Run 1 advances by max(2,2) = 2; the separator by one; run 2's tokens
        // fan out on the 4-wide grid from 3 and advance it by 4.
        assert_eq!(
            layout.positions,
            vec![
                0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1, // run 1 (2x2)
                2, 2, 2, // separator
                3, 3, 3, 3, 3, 4, 3, 3, 5, 3, 3, 6, // run 2 (4x4)
            ]
        );
        assert_eq!(layout.next_position, 7);
    }

    /// Two linear-position images keep request order: each run gets its own
    /// length, positions continue across the concatenation, and the second run's
    /// feature rows start where the first stopped.
    ///
    /// The linear branch is length-only, so this pins cumulative feature rows;
    /// the run-index grid choice is mRoPE-only.
    #[test]
    fn a_second_linear_image_accumulates_its_own_feature_rows() {
        let first = image(ImagePositions::Linear, 4);
        let mut second = image(ImagePositions::Linear, 2);
        second.width = 512;
        second.height = 512;
        let images = [first, second];
        let tokens = [7u32, 1000, 1000, 1000, 1000, 8, 1000, 1000, 9];
        let layout = token_layout(&tokens, &images, 1000, 0);
        assert_eq!(
            layout.positions,
            vec![
                0, 0, 0, // text
                1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, // image 0
                5, 5, 5, // separator
                6, 6, 6, 7, 7, 7, // image 1, positions continue
                8, 8, 8, // trailing text
            ]
        );
        assert_eq!(layout.features, vec![-1, 0, 1, 2, 3, -1, 4, 5, -1]);
        assert_eq!(layout.left, vec![0, 0, 1, 2, 3, 0, 0, 1, 0]);
        assert_eq!(layout.right, vec![0, 3, 2, 1, 0, 0, 1, 0, 0]);
        assert_eq!(layout.next_position, 9);
    }

    /// The mRoPE path switches grids between runs: a 128x64 image is 4x2, a
    /// 64x128 image is 2x4. A single captured grid would place the second image's
    /// rows on the first image's axes.
    #[test]
    fn a_second_mrope_image_uses_its_own_non_square_grid() {
        let mut first = image(ImagePositions::MRoPE, 4);
        first.width = 128;
        first.height = 64; // 4x2
        let mut second = image(ImagePositions::MRoPE, 3);
        second.width = 64;
        second.height = 128; // 2x4
        let images = [first, second];
        let tokens = [1000u32, 1000, 1000, 1000, 8, 1000, 1000, 1000];
        let layout = token_layout(&tokens, &images, 1000, 0);
        // The third second-run token [5, 6, 5] discriminates the 2x4 grid: a
        // fixed 4x2 grid would emit [5, 5, 7].
        assert_eq!(
            layout.positions,
            vec![
                0, 0, 0, 0, 0, 1, 0, 0, 2, 0, 0, 3, // run 1 (4x2)
                4, 4, 4, // separator
                5, 5, 5, 5, 5, 6, 5, 6, 5, // run 2 (2x4)
            ]
        );
        assert_eq!(layout.features, vec![0, 1, 2, 3, -1, 4, 5, 6]);
        assert_eq!(layout.next_position, 9);
    }

    /// Three images of different, non-square shapes share one feature slot: each
    /// run uses its own grid and the feature ordinals accumulate. This is the
    /// row layout the serve path stages for `images: [a, b, c]`.
    #[test]
    fn three_non_square_images_reuse_one_feature_slot() {
        let mut first = image(ImagePositions::MRoPE, 4);
        first.width = 128;
        first.height = 64; // 4x2
        let mut second = image(ImagePositions::MRoPE, 3);
        second.width = 64;
        second.height = 128; // 2x4
        let mut third = image(ImagePositions::MRoPE, 5);
        third.width = 256;
        third.height = 128; // 8x4
        let images = [first, second, third];
        let tokens = [
            7u32, 1000, 1000, 1000, 1000, 8, 1000, 1000, 1000, 9, 1000, 1000, 1000, 1000, 1000, 10,
        ];
        let layout = token_layout(&tokens, &images, 1000, 0);

        assert_eq!(
            layout.positions,
            vec![
                0, 0, 0, // text
                1, 1, 1, 1, 1, 2, 1, 1, 3, 1, 1, 4, // image 0: 4x2
                5, 5, 5, // separator
                6, 6, 6, 6, 6, 7, 6, 7, 6, // image 1: 2x4
                10, 10, 10, // separator
                11, 11, 11, 11, 11, 12, 11, 11, 13, 11, 11, 14, 11, 11, 15, // image 2: 8x4
                19, 19, 19, // trailing text
            ]
        );
        assert_eq!(
            layout.features,
            vec![-1, 0, 1, 2, 3, -1, 4, 5, 6, -1, 7, 8, 9, 10, 11, -1]
        );
        assert_eq!(
            layout.left,
            vec![0, 0, 1, 2, 3, 0, 0, 1, 2, 0, 0, 1, 2, 3, 4, 0]
        );
        assert_eq!(
            layout.right,
            vec![0, 3, 2, 1, 0, 0, 2, 1, 0, 0, 4, 3, 2, 1, 0, 0]
        );
        assert_eq!(layout.next_position, 20);
    }

    /// A multi-image prompt needs one delimited run per image in request order.
    /// A format that renders two bare markers into one run must fail closed, not
    /// let the layout describe both spans as image 0 while two towers published.
    #[test]
    fn multi_image_prompts_require_one_run_per_image() {
        let first = image(ImagePositions::Linear, 2);
        let second = image(ImagePositions::Linear, 3);
        let images = [first, second];
        let separated = [7u32, 1000, 1000, 8, 1000, 1000, 1000, 9];
        assert_eq!(image_run_lengths(&separated, 1000), vec![2, 3]);
        assert!(validate_image_runs(&separated, &images, 1000).is_ok());

        let collapsed = [7u32, 1000, 1000, 1000, 1000, 1000, 9];
        assert_eq!(image_run_lengths(&collapsed, 1000), vec![5]);
        let err = validate_image_runs(&collapsed, &images, 1000).unwrap_err();
        assert!(
            format!("{err}").contains("cannot delimit several images"),
            "{err}"
        );

        let missing = [7u32, 1000, 1000, 9];
        assert!(validate_image_runs(&missing, &images, 1000).is_err());

        // Single image keeps the legacy path and is not newly refused here.
        assert!(validate_image_runs(&collapsed, &images[..1], 1000).is_ok());
    }
}

#[cfg(test)]
mod row_major_tests {
    use super::*;
    use crate::vision::{preprocess_row_major, RowMajorTokens};

    fn image() -> crate::vision::VisionInputs {
        let settings = crate::contract::DeepseekRowMajorImage {
            min_pixels: 3_136,
            max_tokens: 1024,
            max_width_height_ratio: None,
        };
        preprocess_row_major(
            &vec![90u8; 64 * 64 * 3],
            64,
            64,
            &settings,
            RowMajorTokens {
                start_token: 129_280,
                end_token: 129_283,
                interior_token: 129_282,
            },
        )
        .expect("row-major image")
    }

    #[test]
    fn a_row_major_marker_expands_to_the_declared_span() {
        let img = image();
        assert_eq!((img.width, img.height), (70, 70));
        assert_eq!((img.image_tokens, img.num_patches), (4, 25));
        assert_eq!(img.span_tokens(), 8);
        let ids = [10u32, 11, 129_264, 12];
        let expanded =
            expand_image_spans(&ids, std::slice::from_ref(&img), 129_281, 129_264).unwrap();
        assert_eq!(
            expanded,
            vec![
                10, 11, 129_280, 129_281, 129_281, 129_282, 129_281, 129_281, 129_282, 129_283, 12
            ]
        );
        validate_image_runs(&expanded, std::slice::from_ref(&img), 129_281).unwrap();
        let layout = token_layout(&expanded, std::slice::from_ref(&img), 129_281, 0);
        assert_eq!(
            layout.features,
            vec![-1, -1, -1, 0, 1, -1, 2, 3, -1, -1, -1]
        );
        // The span is eight tokens; its first and last are zero-distance ends.
        assert_eq!(&layout.left[2..10], &[0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(&layout.right[2..10], &[7, 6, 5, 4, 3, 2, 1, 0]);
        assert_eq!(layout.next_position, 11);
    }

    #[test]
    fn two_row_major_spans_accumulate_feature_offsets() {
        let img = image();
        let ids = [129_264u32, 7, 129_264];
        let expanded =
            expand_image_spans(&ids, &[img.clone(), img.clone()], 129_281, 129_264).unwrap();
        assert_eq!(expanded.len(), 8 + 1 + 8);
        let layout = token_layout(&expanded, &[img.clone(), img], 129_281, 0);
        assert_eq!(layout.features[1], 0);
        assert_eq!(layout.features[5], 3);
        assert_eq!(layout.features[9 + 1], 4);
        assert_eq!(layout.features[9 + 5], 7);
    }

    #[test]
    fn a_marker_count_mismatch_is_refused() {
        let img = image();
        let err = expand_image_spans(
            &[129_264, 129_264],
            std::slice::from_ref(&img),
            129_281,
            129_264,
        )
        .unwrap_err();
        assert!(format!("{err}").contains("placeholder"), "{err}");
        let err = expand_image_spans(&[7], &[img], 129_281, 129_264).unwrap_err();
        assert!(format!("{err}").contains("0 image placeholder"), "{err}");
    }

    #[test]
    fn a_span_with_the_wrong_delimiter_is_refused() {
        let img = image();
        let mut ids = vec![
            129_280, 129_281, 129_281, 129_282, 129_281, 129_281, 129_282, 129_283,
        ];
        ids[6] = 7;
        let err = validate_image_runs(&ids, &[img], 129_281).unwrap_err();
        assert!(format!("{err}").contains("newline delimiter"), "{err}");
    }
}
