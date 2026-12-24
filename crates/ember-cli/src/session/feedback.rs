//! Speculative feedback-frame readers (`proposal_confidence` and
//! `completion_speculative_survival`) with bounded active-row spans.

use anyhow::{Context, Result};

use super::{readback, Session};

/// Copy one FP32 feedback frame and decode every request row.
///
/// Both `proposal_confidence` and `completion_speculative_survival` are
/// `float32[2, request_slots, depth]` frames produced by the same launch and
/// read from the same `frame_index` the completion row used. The reference
/// copies the whole half-frame after the producing graph's event
/// (`helios/src/execution/transport.rs:775-790,970-987`) and decodes it with
/// native-endian f32 words (`transport.rs:976-985`). A package that does not
/// declare the buffer returns `None`, which the caller treats as "no
/// evidence", not as zeros.
///
/// `source` names the copy: [`FeedbackSource::Side`]'s stream is
/// [`readback::Device::read_on`]'s, which the caller orders behind the
/// producing launch; the frame axis keeps a later launch's writes out of the
/// half read here.
#[inline]
pub(crate) fn feedback_uses_mapped_host(source: &FeedbackSource<'_>, mapped_host: bool) -> bool {
    mapped_host
        && matches!(
            source,
            FeedbackSource::Ahead(None) | FeedbackSource::SideAhead { ahead: None, .. }
        )
}

#[allow(dead_code)]
fn read_feedback_frame_with<T>(
    s: &Session,
    name: &str,
    frame: usize,
    source: FeedbackSource<'_>,
    decode: impl FnOnce(usize, &[u8]) -> Result<T>,
) -> Result<Option<T>> {
    read_feedback_frame_with_rows(s, name, frame, usize::MAX, source, decode)
}

fn read_feedback_frame_with_rows<T>(
    s: &Session,
    name: &str,
    frame: usize,
    rows: usize,
    source: FeedbackSource<'_>,
    decode: impl FnOnce(usize, &[u8]) -> Result<T>,
) -> Result<Option<T>> {
    let Some((capacity, src, len, mapped_host)) =
        feedback_frame_span_and_mapped_rows(s, name, frame, rows)?
    else {
        return Ok(None);
    };
    let site = readback::Site::FeedbackFrame;
    if feedback_uses_mapped_host(&source, mapped_host) {
        // SAFETY: a live `Session` unconditionally mapped every
        // `is_mapped_host()` allocation via `map_host_at`,
        // `is_mapped_host_range` bounds-checked `src..src + len`, and both
        // `Ahead(None)` and `SideAhead { ahead: None, .. }` run only after
        // synchronizing the producing launch (for C=1 pipelined rounds,
        // `wait_spec_round(true)` syncs `readback_stream` behind
        // `copied_event` while any successor writes the sibling frame).
        let value = unsafe {
            s.readback()
                .read_mapped_host_with(site, len, src, |raw| decode(capacity, raw))?
        };
        return Ok(Some(value));
    }
    let value = match source {
        #[cfg(test)]
        FeedbackSource::Side(side) => s
            .readback()
            .read_on_with(site, side, len, src, |raw| decode(capacity, raw))?,
        FeedbackSource::Ahead(ahead) => {
            s.readback()
                .read_or_ahead_with(site, ahead, len, src, |raw| decode(capacity, raw))?
        }
        FeedbackSource::SideAhead { side, ahead } => {
            s.readback()
                .read_on_or_ahead_with(site, side, ahead, len, src, |raw| decode(capacity, raw))?
        }
    };
    Ok(Some(value))
}

/// Contiguous flat `[rows, cols]` f32 feedback frame matrix, reusable across
/// speculative decode rounds with zero per-slot `Vec<f32>` allocations.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct FeedbackMatrix {
    cols: usize,
    data: Vec<f32>,
}

impl FeedbackMatrix {
    #[inline]
    pub(crate) fn clear(&mut self) {
        self.cols = 0;
        self.data.clear();
    }

    #[cfg(test)]
    pub(crate) fn set_single_row(&mut self, row: &[f32]) {
        self.cols = row.len();
        self.data.clear();
        self.data.extend_from_slice(row);
    }

    #[cfg(test)]
    pub(crate) fn from_rows(rows: &[&[f32]]) -> Self {
        let cols = rows.first().map_or(0, |r| r.len());
        let mut data = Vec::with_capacity(rows.len() * cols);
        for row in rows {
            assert_eq!(row.len(), cols, "feedback matrix rows must share width");
            data.extend_from_slice(row);
        }
        Self { cols, data }
    }

    #[inline]
    pub(crate) fn row(&self, slot: usize) -> Option<&[f32]> {
        if self.cols == 0 {
            return None;
        }
        let start = slot.checked_mul(self.cols)?;
        let end = start.checked_add(self.cols)?;
        self.data.get(start..end)
    }

    /// Materialize nested `Vec<Vec<f32>>` rows only on cold diagnostic paths
    /// (such as the opt-in planner ledger).
    pub(crate) fn to_rows(&self) -> Vec<Vec<f32>> {
        if self.cols == 0 || self.data.is_empty() {
            return Vec::new();
        }
        self.data
            .chunks_exact(self.cols)
            .map(|row| row.to_vec())
            .collect()
    }
}

/// Number of physical request-slot rows a feedback frame read must cover so
/// every active lane's row (`slot`) is present. Clamped only by the buffer's
/// declared row count at the span lookup; callers that hold no lanes still
/// request one row so a declared feedback buffer is validated.
#[inline]
pub(crate) fn feedback_row_bound_for_slots(slots: &[usize]) -> usize {
    slots
        .iter()
        .copied()
        .max()
        .map_or(1, |last| last.saturating_add(1))
        .max(1)
}

/// Same for a single physical slot (`i64` wire value).
#[inline]
pub(crate) fn feedback_row_bound_for_slot(slot: i64) -> usize {
    usize::try_from(slot)
        .map_or(1, |s| s.saturating_add(1))
        .max(1)
}

#[cold]
#[inline(never)]
fn invalid_confidence_error(drafts: usize, data: &[f32]) -> anyhow::Error {
    for (idx, &value) in data.iter().enumerate() {
        if !valid_confidence(value) {
            let slot = idx / drafts;
            let depth = idx % drafts;
            return anyhow::anyhow!(
                "proposal_confidence slot {slot} depth {depth} is {value}; the reference \
                 requires a finite probability in 0..=1"
            );
        }
    }
    anyhow::anyhow!("proposal_confidence contains an out-of-range value")
}

pub(crate) fn decode_proposal_confidence_into(
    capacity: usize,
    drafts: usize,
    raw: &[u8],
    out: &mut FeedbackMatrix,
) -> Result<()> {
    if drafts > capacity {
        out.clear();
        anyhow::bail!("proposal_confidence declares {capacity} depth(s); the graph reads {drafts}");
    }
    if capacity == 0 {
        out.clear();
        return Ok(());
    }
    let row_bytes = capacity * 4;
    let rows = raw.len() / row_bytes;
    let total = rows * drafts;
    // Reuse the existing initialized `Vec<f32>` length across steady-state
    // rounds without zero-filling it before overwriting every element.
    if out.data.len() != total {
        out.data.resize(total, 0.0);
    }
    // IEEE-754 `(0.0..=1.0).contains(&v)` is false for NaN and ±Inf, so it is
    // equivalent to `valid_confidence(v)` while allowing LLVM to auto-vectorize
    // the decode and bounds check in a single branchless pass.
    let mut bad = false;
    if drafts == capacity {
        let (chunks, _) = raw[..total * 4].as_chunks::<4>();
        for (dst, chunk) in out.data.iter_mut().zip(chunks) {
            let value = f32::from_ne_bytes(*chunk);
            bad |= !(0.0..=1.0).contains(&value);
            *dst = value;
        }
    } else if drafts > 0 {
        let prefix_bytes = drafts * 4;
        for (dst_row, row_raw) in out
            .data
            .chunks_exact_mut(drafts)
            .zip(raw.chunks_exact(row_bytes))
        {
            let (chunks, _) = row_raw[..prefix_bytes].as_chunks::<4>();
            for (dst, chunk) in dst_row.iter_mut().zip(chunks) {
                let value = f32::from_ne_bytes(*chunk);
                bad |= !(0.0..=1.0).contains(&value);
                *dst = value;
            }
        }
    }
    if bad {
        let err = invalid_confidence_error(drafts, &out.data);
        out.clear();
        return Err(err);
    }
    out.cols = drafts;
    Ok(())
}

pub(crate) fn decode_speculative_survival_into(
    capacity: usize,
    raw: &[u8],
    out: &mut FeedbackMatrix,
) {
    if capacity == 0 {
        out.clear();
        return;
    }
    let row_bytes = capacity * 4;
    let rows = raw.len() / row_bytes;
    let total_floats = rows * capacity;
    let used_bytes = total_floats * 4;
    if out.data.len() != total_floats {
        out.data.resize(total_floats, 0.0);
    }
    let (chunks, _) = raw[..used_bytes].as_chunks::<4>();
    for (dst, chunk) in out.data.iter_mut().zip(chunks) {
        *dst = f32::from_ne_bytes(*chunk);
    }
    out.cols = capacity;
}

/// How feedback frame readers copy a device frame.
pub(crate) enum FeedbackSource<'a> {
    /// A copy on this stream, waited for alone; `None` is the synchronous copy.
    #[cfg(test)]
    Side(Option<u64>),
    /// The copies [`readback::Device::enqueue_ahead`] put behind the launch,
    /// once its stream has passed them. A frame they do not cover is copied
    /// synchronously.
    Ahead(Option<(readback::Ahead, &'a mut Option<ember_cuda::Pinned>)>),
    /// Like [`FeedbackSource::Ahead`], but any fallback or recopy uses `side`
    /// (`Cuda::copy_dtoh_on(Some(stream), ...)`) so a pipelined readback never
    /// falls back to the default stream while a successor is running.
    SideAhead {
        side: Option<u64>,
        ahead: Option<(readback::Ahead, &'a mut Option<ember_cuda::Pinned>)>,
    },
}

/// One feedback frame's depth capacity, device address, byte length, and
/// whether it lies inside a mapped-host allocation (cached at boot in
/// [`StagingIndex`]); `None` when the package does not declare the buffer.
#[allow(dead_code)]
pub(crate) fn feedback_frame_span_and_mapped(
    s: &Session,
    name: &str,
    frame: usize,
) -> Result<Option<(usize, u64, usize, bool)>> {
    feedback_frame_span_and_mapped_rows(s, name, frame, usize::MAX)
}

/// [`feedback_frame_span_and_mapped`] restricted to the first `rows` request
/// rows of the frame. The frame offset and declared-table bounds are still
/// validated against the full `[frames, lanes, capacity]` buffer.
pub(crate) fn feedback_frame_span_and_mapped_rows(
    s: &Session,
    name: &str,
    frame: usize,
    rows: usize,
) -> Result<Option<(usize, u64, usize, bool)>> {
    match s
        .staging
        .feedback_frame_span_cached_rows(name, frame, rows)?
    {
        Some((cap, va, len, Some(mapped))) => Ok(Some((cap, va, len, mapped))),
        Some((cap, va, len, None)) => {
            let mapped = s.plan.is_mapped_host_range(va, len as u64);
            Ok(Some((cap, va, len, mapped)))
        }
        None => Ok(None),
    }
}

/// The reference's confidence domain: finite and in `0..=1`
/// (`helios/src/scheduler.rs:223-227`).
pub(crate) fn valid_confidence(value: f32) -> bool {
    value.is_finite() && (0.0..=1.0).contains(&value)
}

/// Read one lane's `proposal_confidence` row from the launch's frame.
///
/// The ABI-6 packed program writes one FP32 marginal confidence per draft
/// position as `[2, request_slots, draft_capacity]`; the live frame is the
/// same `frame_index` the completion row used. The reference reads this
/// frame after every packed round and multiplies it into a cumulative prefix
/// forecast (`helios/src/scheduler/rounds.rs:206-224`). A package without the
/// buffer returns an empty row, which the planner treats as "no confidence
/// evidence" rather than as a zero. Every returned value is checked against
/// the reference's `0..=1` finite domain (`scheduler.rs:223-227`).
#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn read_proposal_confidence(
    s: &Session,
    frame: usize,
    slot: i64,
    drafts: usize,
) -> Result<Vec<f32>> {
    read_proposal_confidence_from(s, frame, slot, drafts, FeedbackSource::Side(None))
}

/// [`read_proposal_confidence`] from a caller-provided [`FeedbackSource`] (e.g.
/// pre-landed [`FeedbackSource::Ahead`] copies behind the launch), preserving
/// exact single-slot validation.
#[allow(dead_code)]
pub(crate) fn read_proposal_confidence_from(
    s: &Session,
    frame: usize,
    slot: i64,
    drafts: usize,
    source: FeedbackSource<'_>,
) -> Result<Vec<f32>> {
    read_proposal_confidence_from_rows(s, frame, slot, drafts, source, usize::MAX)
}

/// [`read_proposal_confidence_from`] reading only the first `rows` lane rows
/// of the frame, so callers that know the active row span stay inside the
/// mapped-host lock-free stack fast path instead of copying the full package
/// `request_slots` frame through mutex-locked staging.
pub(crate) fn read_proposal_confidence_from_rows(
    s: &Session,
    frame: usize,
    slot: i64,
    drafts: usize,
    source: FeedbackSource<'_>,
    rows: usize,
) -> Result<Vec<f32>> {
    let Some(confidence) = read_feedback_frame_with_rows(
        s,
        "proposal_confidence",
        frame,
        rows,
        source,
        |capacity, raw| {
            let slot = usize::try_from(slot)
                .with_context(|| format!("proposal_confidence slot {slot} is negative"))?;
            let row_bytes = capacity * 4;
            let row_count = raw.len() / row_bytes;
            if slot >= row_count || drafts > capacity {
                anyhow::bail!(
                    "proposal_confidence read slot {slot} / {drafts} draft(s); the frame has \
                     {row_count} row(s) of {capacity}"
                );
            }
            let row_raw = &raw[slot * row_bytes..slot * row_bytes + drafts * 4];
            let mut out = Vec::with_capacity(drafts);
            for (depth, chunk) in row_raw.chunks_exact(4).enumerate() {
                let value = f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if !valid_confidence(value) {
                    anyhow::bail!(
                        "proposal_confidence slot {slot} depth {depth} is {value}; the reference \
                         requires a finite probability in 0..=1"
                    );
                }
                out.push(value);
            }
            Ok(out)
        },
    )?
    else {
        return Ok(Vec::new());
    };
    Ok(confidence)
}

/// Read and validate every slot's `proposal_confidence` row into a reusable
/// flat [`FeedbackMatrix`] (`Ok(true)` when populated, `Ok(false)` when the
/// package declares no `proposal_confidence` buffer).
#[allow(dead_code)]
pub(crate) fn read_proposal_confidence_into(
    s: &Session,
    frame: usize,
    drafts: usize,
    source: FeedbackSource<'_>,
    out: &mut FeedbackMatrix,
) -> Result<bool> {
    read_proposal_confidence_into_rows(s, frame, drafts, source, usize::MAX, out)
}

/// [`read_proposal_confidence_into`] reading only the first `rows` lane rows
/// of the frame (proposal rows are indexed by compact submission row).
pub(crate) fn read_proposal_confidence_into_rows(
    s: &Session,
    frame: usize,
    drafts: usize,
    source: FeedbackSource<'_>,
    rows: usize,
    out: &mut FeedbackMatrix,
) -> Result<bool> {
    match read_feedback_frame_with_rows(
        s,
        "proposal_confidence",
        frame,
        rows,
        source,
        |capacity, raw| decode_proposal_confidence_into(capacity, drafts, raw, out),
    ) {
        Ok(Some(())) => Ok(true),
        Ok(None) => {
            out.clear();
            Ok(false)
        }
        Err(err) => {
            out.clear();
            Err(err)
        }
    }
}

/// Read and validate every slot's `proposal_confidence` row for a packed wave.
///
/// The confidence frame is indexed by proposal row, not by physical request
/// slot (`helios/src/scheduler/rounds.rs:208-219`); the caller selects the row
/// that matches the step lane order. A package without the buffer returns an
/// empty vector. `source` is [`read_feedback_frame`]'s.
#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn read_proposal_confidence_rows(
    s: &Session,
    frame: usize,
    drafts: usize,
    source: FeedbackSource<'_>,
) -> Result<Vec<Vec<f32>>> {
    let mut matrix = FeedbackMatrix::default();
    if !read_proposal_confidence_into(s, frame, drafts, source, &mut matrix)? {
        return Ok(Vec::new());
    }
    Ok(matrix.to_rows())
}

/// Read every slot's `completion_speculative_survival` row into a reusable flat
/// [`FeedbackMatrix`] (`Ok(true)` when populated, `Ok(false)` when the package
/// declares no survival buffer).
#[allow(dead_code)]
pub(crate) fn read_speculative_survival_into(
    s: &Session,
    frame: usize,
    source: FeedbackSource<'_>,
    out: &mut FeedbackMatrix,
) -> Result<bool> {
    read_speculative_survival_into_rows(s, frame, source, usize::MAX, out)
}

/// [`read_speculative_survival_into`] reading only the first `rows` physical
/// request-slot rows of the frame, preserving every active slot's row while
/// avoiding a full package `request_slots` read on mapped-host buffers.
pub(crate) fn read_speculative_survival_into_rows(
    s: &Session,
    frame: usize,
    source: FeedbackSource<'_>,
    rows: usize,
    out: &mut FeedbackMatrix,
) -> Result<bool> {
    match read_feedback_frame_with_rows(
        s,
        "completion_speculative_survival",
        frame,
        rows,
        source,
        |capacity, raw| {
            decode_speculative_survival_into(capacity, raw, out);
            Ok(())
        },
    ) {
        Ok(Some(())) => Ok(true),
        Ok(None) => {
            out.clear();
            Ok(false)
        }
        Err(err) => {
            out.clear();
            Err(err)
        }
    }
}

/// Read every slot's `completion_speculative_survival` row for a packed wave.
///
/// The survival frame is indexed by physical request slot
/// (`helios/src/scheduler.rs:2529-2531`); each row is the full `T - 1` depth
/// surface for the caller's observed-extent validation. A package without the
/// buffer returns an empty vector. `source` is [`read_feedback_frame`]'s.
#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn read_speculative_survival_rows(
    s: &Session,
    frame: usize,
    source: FeedbackSource<'_>,
) -> Result<Vec<Vec<f32>>> {
    let mut matrix = FeedbackMatrix::default();
    if !read_speculative_survival_into(s, frame, source, &mut matrix)? {
        return Ok(Vec::new());
    }
    Ok(matrix.to_rows())
}

/// Read one lane's `completion_speculative_survival` row from the launch's
/// frame.
///
/// The row is cumulative survival through each draft depth, with `-1` after
/// the observed extent (`helios/src/execution/transport.rs:185-210`). A
/// package that does not declare the buffer returns an empty row. The caller
/// validates the observed extent with [`crate::mtp_serve::validate_survival`].
#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn read_speculative_survival(s: &Session, frame: usize, slot: i64) -> Result<Vec<f32>> {
    read_speculative_survival_from(s, frame, slot, FeedbackSource::Side(None))
}

/// [`read_speculative_survival`] from a caller-provided [`FeedbackSource`].
#[allow(dead_code)]
pub(crate) fn read_speculative_survival_from(
    s: &Session,
    frame: usize,
    slot: i64,
    source: FeedbackSource<'_>,
) -> Result<Vec<f32>> {
    read_speculative_survival_from_rows(s, frame, slot, source, usize::MAX)
}

/// [`read_speculative_survival_from`] reading only the first `rows` physical
/// request-slot rows of the frame.
pub(crate) fn read_speculative_survival_from_rows(
    s: &Session,
    frame: usize,
    slot: i64,
    source: FeedbackSource<'_>,
    rows: usize,
) -> Result<Vec<f32>> {
    let Some(row) = read_feedback_frame_with_rows(
        s,
        "completion_speculative_survival",
        frame,
        rows,
        source,
        |capacity, raw| {
            let slot = usize::try_from(slot).with_context(|| {
                format!("completion_speculative_survival slot {slot} is negative")
            })?;
            let row_bytes = capacity * 4;
            let row_count = raw.len() / row_bytes;
            if slot >= row_count {
                anyhow::bail!("completion_speculative_survival has no slot {slot}");
            }
            let row_raw = &raw[slot * row_bytes..(slot + 1) * row_bytes];
            Ok(row_raw
                .chunks_exact(4)
                .map(|chunk| f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect::<Vec<_>>())
        },
    )?
    else {
        return Ok(Vec::new());
    };
    Ok(row)
}
