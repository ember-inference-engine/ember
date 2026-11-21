//! Live serve/session integration for the merged generation-logprob contract.
//!
//! The pure package decoder and HTTP mapping live in `ember_core::logprobs` and
//! `logprobs_serve`. This module owns only the device boundary: construct the
//! whole per-launch input vectors, read each matching completion record after
//! the caller's stream sync, then read and decode the same frame of the logprob
//! table. It also owns the small amount of transcript bookkeeping needed to
//! keep SSE entries aligned with visible output.

use crate::logprobs_serve::{
    ensure_finite, published_entries, ChatLogprobRequest, LogprobHttpError,
};
use crate::session::{read_bytes, record_frame, record_layout};
use crate::Session;
use anyhow::Result;
use ember_core::logprobs::{
    decode_frame_bounded, flag_bytes, frame_slice, LogprobGeometry, TokenLogprob,
    MAX_LOGPROB_TOKEN_IDS,
};

/// One submission row's request. `lane` identifies the owner in the caller's
/// batch array; `slot` is the actual record/logprob row staged for this launch.
/// Those differ when an earlier batch lane has finished and the active rows are
/// compacted for the next decode.
#[derive(Clone, Copy)]
pub(crate) struct RequestedLane<'a> {
    pub lane: usize,
    pub slot: usize,
    /// The request generation this lane owns. The physical slot is reused by a
    /// later request, and the row it leaves behind is not this lane's answer.
    pub generation: i64,
    /// The launch's `submission_sequence` when the caller knows it. `Some`
    /// also rejects a row written by another launch of the same request;
    /// `None` keeps only the generation check (a prefill publishes one
    /// sampling launch per request, so its generation is the full witness).
    pub sequence: Option<i64>,
    pub request: Option<&'a ChatLogprobRequest>,
    /// Remaining public output budget. `None` means no additional truncation;
    /// logprob requests always pass `Some` so a multi-token record cannot leak
    /// entries past `max_tokens`.
    pub max_tokens: Option<usize>,
}

/// The pure bytes staged before a sampling launch. All vectors cover the whole
/// declared package geometry; unused rows are zero rather than inherited from a
/// previous request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LogprobStaging {
    pub flags: Vec<i32>,
    pub counts: Option<Vec<i32>>,
    pub ids: Option<Vec<i32>>,
}

/// Build the complete `logprob_requested` vector and, for a widened selection
/// export, the complete count/id tables. First-occurrence de-duplication already
/// happened in `parse_chat_logprobs`; this function preserves that request order.
pub(crate) fn staging_bytes(
    geometry: &LogprobGeometry,
    lanes: &[RequestedLane<'_>],
) -> Result<LogprobStaging> {
    let requesting: Vec<usize> = lanes
        .iter()
        .filter(|lane| lane.request.is_some())
        .map(|lane| lane.slot)
        .collect();
    let flags = flag_bytes(geometry.lanes, &requesting)?
        .chunks_exact(4)
        .map(|word| i32::from_le_bytes(word.try_into().expect("four-byte flag")))
        .collect::<Vec<_>>();
    if !geometry.selection_ids {
        return Ok(LogprobStaging {
            flags,
            counts: None,
            ids: None,
        });
    }
    let mut counts = vec![0i32; geometry.lanes];
    let mut ids = vec![0i32; geometry.lanes * MAX_LOGPROB_TOKEN_IDS];
    for lane in lanes {
        let Some(request) = lane.request else {
            continue;
        };
        if lane.slot >= geometry.lanes {
            anyhow::bail!(
                "logprob selection slot {} is outside a {}-lane table",
                lane.slot,
                geometry.lanes
            );
        }
        if request.logprob_token_ids.len() > MAX_LOGPROB_TOKEN_IDS {
            anyhow::bail!("logprob selection exceeds the package's declared width");
        }
        counts[lane.slot] = request.logprob_token_ids.len() as i32;
        let start = lane.slot * MAX_LOGPROB_TOKEN_IDS;
        for (at, &id) in request.logprob_token_ids.iter().enumerate() {
            ids[start + at] = i32::try_from(id)
                .map_err(|_| anyhow::anyhow!("logprob token id {id} does not fit int32"))?;
        }
    }
    Ok(LogprobStaging {
        flags,
        counts: Some(counts),
        ids: Some(ids),
    })
}

/// Upload the logprob inputs immediately before every sampling launch. A
/// package without the capability has no buffers to touch. A capable package
/// gets zero flags for every non-requesting slot even when no active lane asked,
/// which clears a previous request without changing ordinary sampling.
pub(crate) fn stage_requests(
    session: &mut Session,
    geometry: Option<&LogprobGeometry>,
    lanes: &[RequestedLane<'_>],
) -> Result<()> {
    let Some(geometry) = geometry else {
        return Ok(());
    };
    let staged = staging_bytes(geometry, lanes)?;
    crate::session::write_buffer_i32s(session, "logprob_requested", &staged.flags)?;
    if let (Some(counts), Some(ids)) = (staged.counts, staged.ids) {
        crate::session::write_buffer_i32s(session, "logprob_token_id_counts", &counts)?;
        crate::session::write_buffer_i32s(session, "logprob_token_ids", &ids)?;
    }
    Ok(())
}

/// Tokens one launch may publish, stopping before EOS and applying the
/// remaining output budget. The boolean records an EOS/stop-id hit, not budget
/// exhaustion (which remains `finish_reason=length`).
pub(crate) fn published_record_tokens(
    recorded: &[u32],
    eos: &[u32],
    max_tokens: Option<usize>,
) -> (Vec<u32>, bool) {
    let mut out = Vec::new();
    let mut stopped = false;
    for &token in recorded {
        if eos.contains(&token) {
            stopped = true;
            break;
        }
        if max_tokens.is_some_and(|left| out.len() >= left) {
            break;
        }
        out.push(token);
    }
    (out, stopped)
}

/// The record-aligned result for one requested lane. `recorded` is retained for
/// diagnostics; `tokens` and `entries` are the same accepted prefix.
#[derive(Debug)]
pub(crate) struct LanePublication {
    pub lane: usize,
    pub recorded: Vec<u32>,
    pub tokens: Vec<u32>,
    pub stopped: bool,
    pub entries: Vec<TokenLogprob>,
}

/// One completion row as the logprob hook consumes it. The generation and
/// sequence are the attribution witnesses: the same physical slot answers a
/// different request after a reuse, and the same request has a different row
/// on every launch.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct LogprobRow {
    pub tokens: Vec<u32>,
    pub status: i64,
    pub generation: i64,
    pub sequence: i64,
}

/// The device reads needed by the serving hook. Keeping this tiny trait makes
/// the exact order and the row attribution testable without pretending a CPU
/// test ran CUDA.
pub(crate) trait LogprobRead {
    /// The row at `slot` in the launch's staged `frame`, read with the same
    /// generation/frame/sequence attribution as the dense bulk readback.
    /// `sequence` is `None` only where the caller cannot name the launch (the
    /// legacy frame ladder); the generation check always applies.
    fn row(
        &self,
        slot: usize,
        frame: usize,
        generation: i64,
        sequence: Option<i64>,
    ) -> Result<LogprobRow>;
    fn frame(&self) -> Result<usize>;
    fn table(&self, bytes: usize) -> Result<Vec<u8>>;
}

impl LogprobRead for Session {
    fn row(
        &self,
        slot: usize,
        frame: usize,
        generation: i64,
        sequence: Option<i64>,
    ) -> Result<LogprobRow> {
        let slot = i64::try_from(slot).map_err(|_| anyhow::anyhow!("logprob slot overflow"))?;
        let publication = match sequence {
            Some(sequence) => {
                crate::session::read_record_publication_at(self, frame, slot, generation, sequence)?
            }
            None => crate::session::read_prefill_publication_at(self, frame, slot, generation)?,
        };
        Ok(publication.map_or_else(
            || LogprobRow {
                status: 1,
                ..LogprobRow::default()
            },
            |(tokens, generation, status, sequence)| LogprobRow {
                tokens,
                status,
                generation,
                sequence,
            },
        ))
    }

    fn frame(&self) -> Result<usize> {
        let layout = record_layout(&self.plan)
            .ok_or_else(|| anyhow::anyhow!("completion_records has no declared frame geometry"))?;
        Ok(record_frame(self, &layout))
    }

    fn table(&self, bytes: usize) -> Result<Vec<u8>> {
        read_bytes(self, "completion_logprobs", bytes)
    }
}

/// Read requested lanes after the matching launch's `stream_sync`. Every record
/// is read before the logprob table and from the frame the launch staged; no
/// table read is hidden in a staging or pre-sync path. A row is this lane's
/// only when its request generation (and this launch's sequence, when known)
/// match; a stale row publishes nothing. The decoder receives only the
/// accepted/published token prefix, so EOS, stop ids and max-token truncation
/// cannot leak entries.
pub(crate) fn read_launch<R: LogprobRead>(
    reader: &R,
    geometry: &LogprobGeometry,
    vocabulary: u32,
    eos: &[u32],
    frame: Option<usize>,
    lanes: &[RequestedLane<'_>],
) -> Result<Vec<LanePublication>> {
    // The frame belongs to this launch, not to the device's mutable word: a
    // prefetched launch may already have advanced `frame_index`. A caller that
    // cannot name the staged frame (the legacy ladder) falls back to the live
    // word, but every contract launch passes `Report.frame`.
    let frame = match frame {
        Some(frame) => frame,
        None => reader.frame()?,
    };
    let mut publications = Vec::new();
    for lane in lanes {
        let Some(request) = lane.request else {
            continue;
        };
        let row = reader.row(lane.slot, frame, lane.generation, lane.sequence)?;
        let sequence_matches = lane
            .sequence
            .is_none_or(|sequence| row.sequence == 0 || row.sequence == sequence);
        let attributed = row.generation == lane.generation && sequence_matches;
        if attributed && row.status == 3 {
            return Err(LogprobHttpError::invalid_output(format!(
                "completion record for slot {} reports a failed launch",
                lane.slot
            ))
            .into());
        }
        // A row from a previous tenant of this physical slot (or from another
        // launch of this request) is not a publication for this lane. It is
        // dropped, exactly like the dense bulk readback's unattributed row,
        // rather than decoded into this answer.
        let recorded = if attributed { row.tokens } else { Vec::new() };
        let (tokens, stopped) = published_record_tokens(&recorded, eos, lane.max_tokens);
        publications.push((lane, request, recorded, tokens, stopped));
    }
    if publications.is_empty()
        || publications
            .iter()
            .all(|(_, _, _, tokens, _)| tokens.is_empty())
    {
        return Ok(publications
            .into_iter()
            .map(|(lane, _, recorded, tokens, stopped)| LanePublication {
                lane: lane.lane,
                recorded,
                tokens,
                stopped,
                entries: Vec::new(),
            })
            .collect());
    }

    // The frame index belongs to the records just read. Reading the table before
    // this point would make a double-buffered frame-1 result look like stale 0s.
    let table = reader.table(geometry.table_bytes())?;
    let frame_bytes = frame_slice(&table, geometry, frame)
        .map_err(|error| LogprobHttpError::invalid_output(error.to_string()))?;
    let decode_lanes: Vec<ember_core::logprobs::LaneTokens<'_>> = publications
        .iter()
        .filter(|(_, _, _, tokens, _)| !tokens.is_empty())
        .map(|(lane, request, _, tokens, _)| {
            ember_core::logprobs::LaneTokens::selected(
                lane.slot,
                tokens,
                &request.logprob_token_ids,
            )
        })
        .collect();
    // The live decoder carries the signed model vocabulary. The continuation
    // bytes are checked here, not only in a unit fixture: a stale/wrong-frame
    // row naming an id the model cannot emit is an output fault, never a token.
    let decoded = decode_frame_bounded(frame_bytes, &decode_lanes, geometry, Some(vocabulary))
        .map_err(|error| LogprobHttpError::invalid_output(error.to_string()))?;
    let mut decoded = decoded.into_iter();
    let mut out = Vec::with_capacity(publications.len());
    for (lane, _, recorded, tokens, stopped) in publications {
        let entries = if tokens.is_empty() {
            Vec::new()
        } else {
            let entries = decoded.next().ok_or_else(|| {
                LogprobHttpError::invalid_output("logprob decoder omitted a requested lane")
            })?;
            // Keep the serving contract's independent token-id check at the
            // exact publication boundary as well as the core decoder's check.
            published_entries(&entries, &tokens)?;
            ensure_finite(&entries)?;
            entries
        };
        out.push(LanePublication {
            lane: lane.lane,
            recorded,
            tokens,
            stopped,
            entries,
        });
    }
    Ok(out)
}

/// State for the token-to-SSE boundary. Tokens whose bytes do not yet produce
/// visible text wait in `pending`; the entry is released with the first delta
/// that publishes its bytes. Entries before the answer-content start (reasoning
/// and markers) and groups that start at or after a stop string are never
/// pended, matching the non-stream projection's span rule.
#[derive(Debug, Default)]
pub(crate) struct StreamLogprobs {
    claimed: usize,
    /// Visible (held-back) string length at `claimed`.
    visible: usize,
    /// Completed groups whose text delta has not been written yet.
    owed: Vec<TokenLogprob>,
    /// The group currently being assembled (no text has advanced yet).
    open: Vec<TokenLogprob>,
    closed: bool,
}

impl StreamLogprobs {
    pub fn is_closed(&self) -> bool {
        self.closed
    }

    /// Offer the cumulative output and its index-aligned decoded entries.
    ///
    /// `content_start` is the first answer-content byte in the visible string
    /// (the reasoning split). `stop_char_at` is the first byte of the stop
    /// string in the same visible string, if the client sent one that matched.
    /// A token group is pended only when its published span intersects the
    /// answer content and begins before the stop boundary; a token that starts
    /// exactly at the stop is excluded, while one straddling it is kept.
    pub fn offer(
        &mut self,
        tokenizer: &ember_core::Tokenizer,
        out: &[u32],
        entries: &[TokenLogprob],
        content_start: usize,
        stop_char_at: Option<usize>,
    ) -> Result<()> {
        self.offer_projected(
            out,
            entries,
            content_start,
            stop_char_at,
            |id| tokenizer.is_special(id),
            |at| {
                let mut prefix = tokenizer.decode_visible(&out[..=at])?;
                // The text delta always holds a trailing replacement character back
                // until more bytes arrive; the finish flush releases the real final
                // text and this pending group together.
                if let Some(whole) = prefix.strip_suffix('\u{FFFD}') {
                    prefix.truncate(whole.len());
                }
                Ok(prefix.len())
            },
        )
    }

    /// The streaming form of [`Self::offer`]: the caller's incremental decoder
    /// already recorded the non-final visible length after each token, so a
    /// publication does not decode a prefix per new token.
    pub fn offer_ends(
        &mut self,
        tokenizer: &ember_core::Tokenizer,
        out: &[u32],
        entries: &[TokenLogprob],
        content_start: usize,
        stop_char_at: Option<usize>,
        ends: &[usize],
    ) -> Result<()> {
        if ends.len() != out.len() {
            return Err(LogprobHttpError::invalid_output(format!(
                "incremental decode has {} token boundaries for {} tokens",
                ends.len(),
                out.len()
            ))
            .into());
        }
        self.offer_projected(
            out,
            entries,
            content_start,
            stop_char_at,
            |id| tokenizer.is_special(id),
            |at| Ok(ends[at]),
        )
    }

    fn offer_projected(
        &mut self,
        out: &[u32],
        entries: &[TokenLogprob],
        content_start: usize,
        stop_char_at: Option<usize>,
        is_special: impl Fn(u32) -> bool,
        mut length_at: impl FnMut(usize) -> Result<usize>,
    ) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        if entries.len() != out.len() {
            return Err(LogprobHttpError::invalid_output(format!(
                "published {} tokens but the transcript has {} logprob positions",
                out.len(),
                entries.len()
            ))
            .into());
        }
        if stop_char_at.is_some_and(|stop| stop <= self.visible) {
            // The stop begins in text already published (or exactly at the
            // boundary): close the projection without inventing an error or
            // entries for tokens at/after the stop.
            self.open.clear();
            self.claimed = out.len();
            self.closed = true;
            return Ok(());
        }
        let mut previous = self.visible;
        for at in self.claimed..out.len() {
            if !is_special(out[at]) {
                self.open.push(entries[at].clone());
            }
            let current = length_at(at)?;
            if current > previous {
                let before_stop = stop_char_at.is_none_or(|stop| previous < stop);
                let in_content = current > content_start;
                if before_stop && in_content {
                    self.owed.append(&mut self.open);
                } else {
                    self.open.clear();
                }
            }
            previous = current;
        }
        self.claimed = out.len();
        self.visible = previous;
        if stop_char_at.is_some() {
            self.closed = true;
        }
        Ok(())
    }

    /// Take the entries carried by one non-empty text delta. With no delta they
    /// stay pending for the next delta.
    pub fn take_for_delta(&mut self, has_delta: bool) -> Vec<TokenLogprob> {
        if has_delta {
            std::mem::take(&mut self.owed)
        } else {
            Vec::new()
        }
    }

    /// Entries still owed when the stream finishes, including a final token
    /// whose bytes were held back until the answer ended.
    pub fn take_pending(&mut self) -> Vec<TokenLogprob> {
        let mut entries = std::mem::take(&mut self.owed);
        entries.append(&mut self.open);
        entries
    }

    /// Reproject from the beginning with the final content/stop boundary. Used
    /// by the finish flush when a reasoning-gated stream sent no text yet.
    pub fn restart(&mut self) {
        self.claimed = 0;
        self.visible = 0;
        self.owed.clear();
        self.open.clear();
        self.closed = false;
    }

    /// Drop entries accumulated before the reasoning boundary was known. Their
    /// text was deliberately not sent either, so the answer stream starts at
    /// the boundary and the two projections agree.
    pub fn discard_before_answer(&mut self) {
        self.owed.clear();
        self.open.clear();
    }
}

/// Project a completed transcript onto the exact answer-content byte range.
/// `content_start..content_end` are offsets in `decode_visible(out)`: reasoning
/// is excluded by the start offset and a stop string truncates the end. A token
/// straddling the stop keeps its full entry, while all later tokens are omitted.
pub(crate) fn content_entries(
    tokenizer: &ember_core::Tokenizer,
    out: &[u32],
    entries: &[TokenLogprob],
    content_start: usize,
    content_end: usize,
) -> Result<Vec<TokenLogprob>> {
    if entries.len() != out.len() {
        return Err(LogprobHttpError::invalid_output(format!(
            "published {} tokens but the transcript has {} logprob positions",
            out.len(),
            entries.len()
        ))
        .into());
    }
    if content_start >= content_end {
        return Ok(Vec::new());
    }
    let full = tokenizer.decode_visible(out)?;
    if content_end > full.len()
        || !full.is_char_boundary(content_start)
        || !full.is_char_boundary(content_end)
    {
        return Err(LogprobHttpError::invalid_output(
            "answer-content span is outside the decoded token stream",
        )
        .into());
    }

    // Group tokens by visible-text progress: a byte-fallback or mid-character
    // token publishes no text on its own and must travel with the token that
    // completes the character, exactly as the SSE projection does. Special
    // tokens publish nothing and never acquire an entry.
    let mut selected = Vec::new();
    let mut pending: Vec<TokenLogprob> = Vec::new();
    let mut previous_len = 0usize;
    for at in 0..out.len() {
        if !tokenizer.is_special(out[at]) {
            pending.push(entries[at].clone());
        }
        let mut prefix = tokenizer.decode_visible(&out[..=at])?;
        // During generation a trailing replacement character is held back. At
        // the final token it is real output and must retain its token entry.
        if at + 1 < out.len() {
            if let Some(whole) = prefix.strip_suffix('\u{FFFD}') {
                prefix.truncate(whole.len());
            }
        }
        let current_len = prefix.len();
        if current_len > previous_len {
            if current_len > content_start && previous_len < content_end {
                selected.append(&mut pending);
            } else {
                pending.clear();
            }
        }
        previous_len = current_len;
        if current_len >= content_end {
            break;
        }
    }
    ensure_finite(&selected)?;
    Ok(selected)
}

/// An operator-specified raw-logit window dumped after every sampling launch.
///
/// `EMBER_SERVE_LOGITS_DUMP=<va>:<len>` names the terminal reduction node's first
/// argument, resolved from the package's decrypted graph (`ember map`) rather
/// than hardcoded here. `EMBER_SERVE_LOGITS_DUMP_FILE=<path>` appends each
/// `LDump[n]... data=<hex>` line to a file for the acceptance checker;
/// without it the line goes to stdout. Every dump also prints the protocol's
/// provenance object (path, sha256 of the bytes, byte size and dump index), so
/// no numerical receipt can cite an unpinned window.
pub(crate) struct LogitsDump {
    /// One or more `(address, length)` windows. The single-window env form is
    /// the production logits dump; a comma-separated list is the probe form
    /// used to capture a step's state/KV without a blanket device dump.
    ///
    /// An address may be absolute (`0x...`) or symbolic (`@<name>:<off>`), in
    /// which case `<name>` is a plan allocation or scheduler buffer and the
    /// window follows that object on every rank. A same-process TP world maps
    /// each rank's allocations at a different VA, so symbolic windows are the
    /// only portable form for a four-rank dump.
    windows: Vec<(DumpAddress, usize)>,
    file: Option<std::path::PathBuf>,
    launch: u64,
    /// Split one `EMBER_SERVE_LOGITS_DUMP_FILE` into one file per rank
    /// (`<name>.rank<N>`). A same-process TP world runs every rank in a
    /// thread, so the probe needs the rank in the path to pair the dumps.
    ranked: bool,
}

/// A dump window address: absolute, or a plan object plus offset.
#[derive(Clone, Debug, PartialEq, Eq)]
enum DumpAddress {
    Absolute(u64),
    Named { name: String, offset: u64 },
}

impl DumpAddress {
    fn parse(address: &str) -> anyhow::Result<Self> {
        if let Some(rest) = address.trim().strip_prefix('@') {
            let (name, offset) = rest.rsplit_once(':').ok_or_else(|| {
                anyhow::anyhow!("@<name>:<offset> wants a colon, got {address:?}")
            })?;
            if name.is_empty() {
                anyhow::bail!("@<name>:<offset> wants a name, got {address:?}");
            }
            let offset = u64::from_str_radix(offset.trim().trim_start_matches("0x"), 16)
                .map_err(|_| anyhow::anyhow!("bad symbolic offset {offset:?}"))?;
            return Ok(Self::Named {
                name: name.to_string(),
                offset,
            });
        }
        let va =
            u64::from_str_radix(address.trim().trim_start_matches("0x"), 16).map_err(|_| {
                anyhow::anyhow!("EMBER_SERVE_LOGITS_DUMP has a bad address {address:?}")
            })?;
        Ok(Self::Absolute(va))
    }

    /// Resolve a symbolic address against the rank's plan. Allocation names
    /// win; a scheduler buffer resolves through its device allocation and its
    /// own offset, so `@state_pool:0` and `@continuations:0` name the same
    /// word.
    fn resolve(&self, session: &Session) -> anyhow::Result<u64> {
        let (name, offset) = match self {
            Self::Absolute(va) => return Ok(*va),
            Self::Named { name, offset } => (name.as_str(), *offset),
        };
        if let Some(a) = session.plan.allocations.iter().find(|a| a.name == name) {
            return Ok(a.va.saturating_add(offset));
        }
        if let Some(b) = session.plan.buffers.iter().find(|b| b.name == name) {
            let device = b
                .device
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("dump window @{name}: plan buffer has no device"))?;
            let a = session
                .plan
                .allocations
                .iter()
                .find(|a| a.name == device)
                .ok_or_else(|| anyhow::anyhow!("dump window @{name}: unknown device {device}"))?;
            return Ok(a
                .va
                .saturating_add(b.offset.unwrap_or(0))
                .saturating_add(offset));
        }
        anyhow::bail!("dump window @{name}: no plan allocation or buffer with that name")
    }
}

/// Copy every resolved window after `drain` has waited for the producers that
/// can still write them.
///
/// The order is the receipt's correctness property, not an implementation
/// detail: the prefill Engram lookahead queues the next rung's HtoD on its own
/// `CU_STREAM_NON_BLOCKING` transfer stream while the current graph runs, so a
/// copy issued first can read rung k while a later window already holds rung
/// k+1. `drain` runs before the first copy and a failure copies nothing, so a
/// partial dump never mixes two rungs. A CPU build has no CUDA
/// context, so the order is pinned with a recording copy instead.
fn read_windows_after_drain<D, C, T>(
    windows: &[(u64, usize)],
    drain: D,
    mut copy: C,
) -> Result<Vec<T>>
where
    D: FnOnce() -> Result<()>,
    C: FnMut(u64, usize) -> Result<T>,
{
    drain()?;
    windows
        .iter()
        .map(|(va, bytes)| copy(*va, *bytes))
        .collect()
}

impl LogitsDump {
    pub(crate) fn detect() -> anyhow::Result<Option<Self>> {
        let Ok(spec) = std::env::var("EMBER_SERVE_LOGITS_DUMP") else {
            return Ok(None);
        };
        let spec = spec.trim();
        if spec.is_empty() {
            return Ok(None);
        }
        let mut windows = Vec::new();
        for part in spec.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            let (address, length) = part.rsplit_once(':').ok_or_else(|| {
                anyhow::anyhow!("EMBER_SERVE_LOGITS_DUMP wants <va>:<len>, got {part:?}")
            })?;
            let address = DumpAddress::parse(address)?;
            let bytes = length.trim().parse::<usize>().map_err(|_| {
                anyhow::anyhow!("EMBER_SERVE_LOGITS_DUMP has a bad length {length:?}")
            })?;
            if bytes == 0 {
                anyhow::bail!("EMBER_SERVE_LOGITS_DUMP length must be nonzero");
            }
            windows.push((address, bytes));
        }
        let file = std::env::var("EMBER_SERVE_LOGITS_DUMP_FILE")
            .ok()
            .filter(|path| !path.trim().is_empty())
            .map(std::path::PathBuf::from);
        Ok(Some(Self {
            windows,
            file,
            launch: 0,
            ranked: std::env::var_os("EMBER_SERVE_LOGITS_DUMP_RANKED").is_some(),
        }))
    }

    /// Read every window after the caller's `stream_sync` and the Engram
    /// transfer drain, and record the exact bytes.
    ///
    /// The serving-stream sync is not enough for a window the prefill Engram
    /// lookahead stages: its HtoD runs on a per-table `CU_STREAM_NON_BLOCKING`
    /// transfer stream, so `copy_dtoh` on the legacy stream is unordered
    /// against it. `engram` is that delivery; its transfer streams are drained
    /// before the first copy. Returns the provenance so a caller
    /// can attach it where useful.
    pub(crate) fn after_launch(
        &mut self,
        session: &Session,
        engram: Option<&crate::engram_delivery::MailboxDelivery>,
    ) -> anyhow::Result<crate::logprobs_serve::LogitsDumpProvenance> {
        self.launch += 1;
        let windows: Vec<(u64, usize)> = self
            .windows
            .iter()
            .map(|(address, bytes)| Ok((address.resolve(session)?, *bytes)))
            .collect::<anyhow::Result<_>>()?;
        let mut first: Option<Vec<u8>> = None;
        let lines = read_windows_after_drain(
            &windows,
            || match engram {
                Some(delivery) => delivery.sync_transfer_streams(),
                None => Ok(()),
            },
            |va, bytes| {
                let mut data = vec![0u8; bytes];
                session.cuda.copy_dtoh(&mut data, va)?;
                if first.is_none() {
                    first = Some(data.clone());
                }
                Ok(crate::session::ldump_line(self.launch as usize, va, &data))
            },
        )?;
        let first = first.unwrap_or_default();
        let rank = session.rank_ctx.as_ref().map(|ctx| ctx.rank).unwrap_or(0);
        let file = self.file.as_ref().map(|path| {
            if self.ranked {
                let name = path
                    .file_name()
                    .map(|name| name.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "ldump.txt".to_string());
                path.with_file_name(format!("{name}.rank{rank}"))
            } else {
                path.clone()
            }
        });
        let path = file
            .as_ref()
            .map(|path| path.display().to_string())
            .unwrap_or_else(|| "<stdout>".to_string());
        let provenance =
            crate::logprobs_serve::LogitsDumpProvenance::from_bytes(path, &first, self.launch);
        if let Some(file) = &file {
            use std::io::Write;
            // The first dump of this boot truncates; later launches append.
            // A rerun into the same directory therefore never mixes windows
            // from a previous server with the new provenance.
            let mut options = std::fs::OpenOptions::new();
            options.create(true).write(true);
            if self.launch == 1 {
                options.truncate(true);
            } else {
                options.append(true);
            }
            let mut out = options.open(file)?;
            for line in &lines {
                writeln!(out, "{line}")?;
            }
        } else {
            for line in &lines {
                serve_out!("{line}");
            }
        }
        serve_err!("[ logits ] {}", provenance.value());
        Ok(provenance)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ember_core::logprobs::{LogprobPlan, ResponseOptions};
    use std::cell::RefCell;
    use std::collections::BTreeMap;

    fn geometry(selection: bool) -> LogprobGeometry {
        LogprobGeometry {
            frames: 2,
            lanes: 2,
            positions: 8,
            fields: if selection { 258 } else { 4 },
            top_k: 1,
            selection_ids: selection,
        }
    }

    fn request(selection: Vec<u32>) -> ChatLogprobRequest {
        ChatLogprobRequest {
            plan: LogprobPlan {
                top: 1,
                selection: !selection.is_empty(),
            },
            tokens_as_token_ids: true,
            logprob_token_ids: selection,
        }
    }

    #[test]
    fn staging_covers_every_slot_and_clears_unrequested_rows() {
        let requested = request(Vec::new());
        let lanes = [
            RequestedLane {
                lane: 0,
                slot: 0,
                generation: 1,
                sequence: Some(1),
                request: None,
                max_tokens: None,
            },
            RequestedLane {
                lane: 1,
                slot: 1,
                generation: 1,
                sequence: Some(1),
                request: Some(&requested),
                max_tokens: Some(8),
            },
        ];
        let staged = staging_bytes(&geometry(false), &lanes).unwrap();
        assert_eq!(staged.flags, vec![0, 1]);
        assert_eq!(staged.counts, None);

        let selected = request(vec![41, 42]);
        let lanes = [RequestedLane {
            lane: 0,
            slot: 1,
            generation: 1,
            sequence: Some(1),
            request: Some(&selected),
            max_tokens: Some(8),
        }];
        let staged = staging_bytes(&geometry(true), &lanes).unwrap();
        assert_eq!(staged.flags, vec![0, 1]);
        assert_eq!(staged.counts.as_deref(), Some(&[0, 2][..]));
        let ids = staged.ids.unwrap();
        assert_eq!(&ids[128..130], &[41, 42]);
        assert!(ids[..128].iter().all(|id| *id == 0));
        assert!(ids[130..].iter().all(|id| *id == 0));
    }

    #[test]
    fn eos_and_budget_cut_the_record_before_decoding() {
        let (tokens, stopped) = published_record_tokens(&[10, 11, 99, 12], &[99], Some(8));
        assert_eq!(tokens, vec![10, 11]);
        assert!(stopped);
        let (tokens, stopped) = published_record_tokens(&[10, 11, 12], &[99], Some(2));
        assert_eq!(tokens, vec![10, 11]);
        assert!(!stopped);
        let (tokens, stopped) = published_record_tokens(&[99, 10], &[99], Some(2));
        assert!(tokens.is_empty());
        assert!(stopped);
    }

    struct FakeRead {
        rows: BTreeMap<usize, LogprobRow>,
        table: Vec<u8>,
        frame: usize,
        log: RefCell<Vec<String>>,
    }

    fn row(tokens: &[u32], status: i64) -> LogprobRow {
        LogprobRow {
            tokens: tokens.to_vec(),
            status,
            generation: 1,
            sequence: 1,
        }
    }

    impl LogprobRead for FakeRead {
        fn row(
            &self,
            slot: usize,
            frame: usize,
            generation: i64,
            sequence: Option<i64>,
        ) -> Result<LogprobRow> {
            self.log.borrow_mut().push(format!(
                "row:{slot}:{frame}:{generation}:{}",
                sequence.map_or_else(|| "-".to_string(), |sequence| sequence.to_string())
            ));
            Ok(self.rows.get(&slot).cloned().unwrap_or_default())
        }

        fn frame(&self) -> Result<usize> {
            self.log.borrow_mut().push("frame".into());
            Ok(self.frame)
        }

        fn table(&self, bytes: usize) -> Result<Vec<u8>> {
            self.log.borrow_mut().push(format!("table:{bytes}"));
            Ok(self.table.clone())
        }
    }

    fn table_with(frame: usize, slot: usize, token: u32, geometry: &LogprobGeometry) -> Vec<u8> {
        let mut words = vec![0i32; geometry.table_bytes() / 4];
        let base = ((frame * geometry.lanes + slot) * geometry.positions) * geometry.fields;
        words[base] = token as i32;
        words[base + 1] = (-1.25f32).to_bits() as i32;
        words[base + 2] = 77;
        words[base + 3] = (-0.5f32).to_bits() as i32;
        words
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect::<Vec<_>>()
    }

    /// Exact serve-hook order: after the caller's sync, the matching physical
    /// record is read before the frame and table. Frame 1/slot 1 proves this is
    /// not a base-row read. EOS and the later token never reach the decoder.
    #[test]
    fn serve_hook_reads_the_matching_record_then_live_logprob_frame() {
        let geometry = geometry(false);
        let requested = request(Vec::new());
        let reader = FakeRead {
            rows: BTreeMap::from([(1, row(&[42, 99, 100], 0))]),
            table: table_with(1, 1, 42, &geometry),
            // Deliberately not the staged frame: the reader must use the
            // launch's `Some(1)`, never the mutable device word.
            frame: 0,
            log: RefCell::new(vec!["sync".into()]),
        };
        let lanes = [RequestedLane {
            lane: 7,
            slot: 1,
            generation: 1,
            sequence: Some(1),
            request: Some(&requested),
            max_tokens: Some(8),
        }];
        let publication = read_launch(&reader, &geometry, 1000, &[99], Some(1), &lanes).unwrap();
        assert_eq!(
            reader.log.into_inner(),
            vec!["sync", "row:1:1:1:1", "table:512"]
        );
        assert_eq!(publication.len(), 1);
        assert_eq!(publication[0].lane, 7);
        assert_eq!(publication[0].recorded, vec![42, 99, 100]);
        assert_eq!(publication[0].tokens, vec![42]);
        assert!(publication[0].stopped);
        assert_eq!(publication[0].entries.len(), 1);
        assert_eq!(publication[0].entries[0].token, 42);
        assert_eq!(publication[0].entries[0].top, vec![(77, -0.5)]);
    }

    /// A row that belongs to a previous request in the same physical slot is
    /// not this lane's publication. Its tokens, status and logprob entries are
    /// dropped, and the table is not decoded. A row from another launch of the
    /// same request is likewise not this launch's.
    #[test]
    fn a_stale_generation_row_is_not_published_as_logprobs() {
        let geometry = geometry(false);
        let requested = request(Vec::new());
        let lanes = [RequestedLane {
            lane: 0,
            slot: 1,
            generation: 7,
            sequence: Some(9),
            request: Some(&requested),
            max_tokens: Some(8),
        }];

        // The previous tenant's row: generation 6, and even a failed status.
        let stale = FakeRead {
            rows: BTreeMap::from([(
                1,
                LogprobRow {
                    tokens: vec![42],
                    status: 3,
                    generation: 6,
                    sequence: 9,
                },
            )]),
            table: table_with(0, 1, 42, &geometry),
            frame: 0,
            log: RefCell::new(Vec::new()),
        };
        let publication = read_launch(&stale, &geometry, 1000, &[99], Some(0), &lanes).unwrap();
        assert!(publication[0].recorded.is_empty());
        assert!(publication[0].tokens.is_empty());
        assert!(publication[0].entries.is_empty());
        assert_eq!(stale.log.into_inner(), vec!["row:1:0:7:9"]);

        // Same request generation, but another launch wrote the row.
        let other_step = FakeRead {
            rows: BTreeMap::from([(
                1,
                LogprobRow {
                    tokens: vec![42],
                    status: 1,
                    generation: 7,
                    sequence: 8,
                },
            )]),
            table: table_with(0, 1, 42, &geometry),
            frame: 0,
            log: RefCell::new(Vec::new()),
        };
        let publication =
            read_launch(&other_step, &geometry, 1000, &[99], Some(0), &lanes).unwrap();
        assert!(publication[0].recorded.is_empty());
        assert!(publication[0].tokens.is_empty());
        assert!(publication[0].entries.is_empty());
        assert_eq!(other_step.log.into_inner(), vec!["row:1:0:7:9"]);
    }

    #[test]
    fn live_chosen_id_outside_the_signed_vocabulary_is_refused() {
        let geometry = geometry(false);
        let requested = request(Vec::new());
        let reader = FakeRead {
            rows: BTreeMap::from([(0, row(&[42], 0))]),
            table: table_with(0, 0, 42, &geometry),
            frame: 0,
            log: RefCell::new(Vec::new()),
        };
        let lanes = [RequestedLane {
            lane: 0,
            slot: 0,
            generation: 1,
            sequence: Some(1),
            request: Some(&requested),
            max_tokens: Some(8),
        }];
        // The same live frame is accepted at a bound that contains 42 and
        // refused when the signed vocabulary ends before it.
        let accepted = read_launch(&reader, &geometry, 100, &[99], Some(0), &lanes)
            .expect("an in-vocabulary chosen id is decoded");
        assert_eq!(accepted[0].entries[0].token, 42);

        let error = read_launch(&reader, &geometry, 42, &[99], Some(0), &lanes)
            .expect_err("chosen id 42 is outside a 42-id vocabulary");
        let error = error
            .downcast_ref::<LogprobHttpError>()
            .expect("a typed output refusal");
        assert_eq!(error.code(), "invalid_logprob_output");
        assert!(error.message().contains("outside the package vocabulary"));
    }

    #[test]
    fn live_alternative_outside_the_signed_vocabulary_is_refused() {
        let geometry = geometry(false);
        let requested = request(Vec::new());
        // table_with stores chosen 42 and alternative 77.
        let reader = FakeRead {
            rows: BTreeMap::from([(0, row(&[42], 0))]),
            table: table_with(0, 0, 42, &geometry),
            frame: 0,
            log: RefCell::new(Vec::new()),
        };
        let lanes = [RequestedLane {
            lane: 0,
            slot: 0,
            generation: 1,
            sequence: Some(1),
            request: Some(&requested),
            max_tokens: Some(8),
        }];
        let accepted = read_launch(&reader, &geometry, 78, &[99], Some(0), &lanes)
            .expect("an in-vocabulary alternative is decoded");
        assert_eq!(accepted[0].entries[0].top, vec![(77, -0.5)]);

        let error = read_launch(&reader, &geometry, 77, &[99], Some(0), &lanes)
            .expect_err("alternative 77 is outside a 77-id vocabulary");
        let error = error
            .downcast_ref::<LogprobHttpError>()
            .expect("a typed output refusal");
        assert_eq!(error.code(), "invalid_logprob_output");
        assert!(error.message().contains("alternative 77"));
    }

    #[test]
    fn budget_zero_does_not_read_a_stale_table() {
        let geometry = geometry(false);
        let requested = request(Vec::new());
        let reader = FakeRead {
            rows: BTreeMap::from([(0, row(&[42], 0))]),
            table: Vec::new(),
            frame: 0,
            log: RefCell::new(Vec::new()),
        };
        let lanes = [RequestedLane {
            lane: 0,
            slot: 0,
            generation: 1,
            sequence: Some(1),
            request: Some(&requested),
            max_tokens: Some(0),
        }];
        let publication = read_launch(&reader, &geometry, 1000, &[99], Some(0), &lanes).unwrap();
        assert!(publication[0].tokens.is_empty());
        assert!(publication[0].entries.is_empty());
        assert_eq!(reader.log.into_inner(), vec!["row:0:0:1:1"]);
    }

    fn tokenizer() -> ember_core::Tokenizer {
        ember_core::Tokenizer::from_json(
            br#"{
              "version":"1.0",
              "added_tokens":[{"id":90,"content":"<special>","special":true}],
              "model":{"vocab":{"hel":1,"loSTOP":2,"tail":3,"thought":4,"</think>":5,"answer":6,"A":7,"B":8,"<0xC3>":9,"<0xA9>":10,"\n":11},"merges":[],"byte_fallback":true},
              "normalizer":{"pattern":{"String":" "},"content":"\u2581"}
            }"#,
        )
        .unwrap()
    }

    fn entries(ids: &[u32]) -> Vec<TokenLogprob> {
        ids.iter()
            .map(|&token| TokenLogprob {
                token,
                logprob: -1.0,
                top: Vec::new(),
            })
            .collect()
    }

    #[test]
    fn completed_content_excludes_reasoning_and_clips_at_the_straddling_token() {
        let tokenizer = tokenizer();
        let out = [4, 5, 1, 2, 3];
        let full = tokenizer.decode_visible(&out).unwrap();
        let answer_start = full.find("hel").unwrap();
        let answer_end = answer_start + "hello".len();
        let selected =
            content_entries(&tokenizer, &out, &entries(&out), answer_start, answer_end).unwrap();
        assert_eq!(
            selected.iter().map(|e| e.token).collect::<Vec<_>>(),
            vec![1, 2]
        );
        assert_eq!(tokenizer.decode_visible(&[1, 2]).unwrap(), "helloSTOP");
    }

    #[test]
    fn completed_content_groups_split_utf8_and_keeps_final_replacement() {
        let tokenizer = tokenizer();
        let out = [9, 10];
        let selected = content_entries(&tokenizer, &out, &entries(&out), 0, "é".len()).unwrap();
        assert_eq!(
            selected.len(),
            2,
            "both byte tokens belong to the published character"
        );
        let out = [9];
        let selected = content_entries(&tokenizer, &out, &entries(&out), 0, "�".len()).unwrap();
        assert_eq!(selected.len(), 1);
    }

    #[test]
    fn stream_projection_waits_for_text_and_never_publishes_past_stop() {
        let tokenizer = tokenizer();
        let out = [90, 9];
        let mut stream = StreamLogprobs::default();
        stream
            .offer(&tokenizer, &out, &entries(&out), 0, None)
            .unwrap();
        assert!(stream.take_for_delta(false).is_empty());

        let out = [90, 9, 10];
        stream
            .offer(&tokenizer, &out, &entries(&out), 0, None)
            .unwrap();
        let published = stream.take_for_delta(true);
        assert_eq!(
            published.iter().map(|e| e.token).collect::<Vec<_>>(),
            vec![9, 10]
        );

        let out = [1, 2, 3];
        let mut stream = StreamLogprobs::default();
        stream
            .offer(&tokenizer, &out, &entries(&out), 0, Some(5))
            .unwrap();
        let published = stream.take_for_delta(true);
        assert_eq!(
            published.iter().map(|e| e.token).collect::<Vec<_>>(),
            vec![1, 2]
        );
        stream
            .offer(&tokenizer, &out, &entries(&out), 0, None)
            .unwrap();
        assert!(stream.take_for_delta(true).is_empty());
    }

    #[test]
    fn a_streamed_reasoning_prefix_gets_no_content_entries() {
        let tokenizer = tokenizer();
        let out = [4, 5, 6]; // "thought" + "</think>" + "answer"
        let entries = entries(&out);
        let mut stream = StreamLogprobs::default();
        let reasoning_expected = true;
        let mut started = !reasoning_expected;
        let mut sent = 0usize;
        for end in 1..=out.len() {
            let (content_start, marker_seen) =
                crate::serve::answer_content_state(&tokenizer, &out[..end]).unwrap();
            if reasoning_expected && !marker_seen {
                stream
                    .offer(&tokenizer, &out[..end], &entries[..end], 0, None)
                    .unwrap();
                continue;
            }
            if reasoning_expected && !started {
                stream.discard_before_answer();
                started = true;
                sent = content_start;
            }
            stream
                .offer(
                    &tokenizer,
                    &out[..end],
                    &entries[..end],
                    content_start,
                    None,
                )
                .unwrap();
            let text = tokenizer.decode_visible(&out[..end]).unwrap();
            let delta = text.len() > sent;
            sent = text.len();
            let published = stream.take_for_delta(delta);
            if end < out.len() {
                assert!(
                    published.is_empty(),
                    "no answer entry may be published before the answer token"
                );
            } else {
                assert_eq!(
                    published
                        .iter()
                        .map(|entry| entry.token)
                        .collect::<Vec<_>>(),
                    vec![6]
                );
            }
        }
        let full = tokenizer.decode_visible(&out).unwrap();
        let completed = content_entries(
            &tokenizer,
            &out,
            &entries,
            "thought</think>".len(),
            full.len(),
        )
        .unwrap();
        assert_eq!(
            completed
                .iter()
                .map(|entry| entry.token)
                .collect::<Vec<_>>(),
            vec![6]
        );
    }

    /// Regression: an empty thinking body (`[</think>, answer]`,
    /// no thought text) is still a reasoning stream, so the marker is not
    /// answer content and the first answer entry starts after it.
    #[test]
    fn an_empty_reasoning_body_starts_the_answer_after_the_marker() {
        let tokenizer = tokenizer();
        let out = [5, 6]; // "</think>" + "answer", no thought text
        let entries = entries(&out);
        let marker = "</think>".len();
        let (start, seen) = crate::serve::answer_content_state(&tokenizer, &out[..1]).unwrap();
        assert_eq!((start, seen), (marker, true));

        let mut stream = StreamLogprobs::default();
        stream.discard_before_answer();
        stream
            .offer(&tokenizer, &out[..1], &entries[..1], start, None)
            .unwrap();
        assert!(
            stream.take_for_delta(true).is_empty(),
            "the close marker is not answer content"
        );
        stream
            .offer(&tokenizer, &out, &entries, start, None)
            .unwrap();
        assert_eq!(
            stream
                .take_for_delta(true)
                .iter()
                .map(|entry| entry.token)
                .collect::<Vec<_>>(),
            vec![6]
        );

        let full = tokenizer.decode_visible(&out).unwrap();
        assert_eq!(full.len(), marker + "answer".len());
        let completed = content_entries(&tokenizer, &out, &entries, start, full.len()).unwrap();
        assert_eq!(
            completed
                .iter()
                .map(|entry| entry.token)
                .collect::<Vec<_>>(),
            vec![6],
            "the completed projection agrees with the stream"
        );
    }

    #[test]
    fn a_stop_inside_already_published_text_closes_without_an_error() {
        let tokenizer = tokenizer();
        let out = [1, 2]; // "hel" + "loSTOP"
        let entries = entries(&out);
        let mut stream = StreamLogprobs::default();
        stream
            .offer(&tokenizer, &out[..1], &entries[..1], 0, None)
            .unwrap();
        assert_eq!(stream.take_for_delta(true).len(), 1);
        // The stop begins at byte 2, inside text already published as "hel".
        stream
            .offer(&tokenizer, &out, &entries, 0, Some(2))
            .expect("a split stop must not be an error");
        assert!(stream.is_closed());
        assert!(stream.take_pending().is_empty());
    }

    #[test]
    fn newlines_after_the_close_marker_are_not_answer_content() {
        let tokenizer = tokenizer();
        let out = [4, 5, 11, 6]; // thought, close marker, newline, answer
        let entries = entries(&out);
        let (content_start, marker_seen) =
            crate::serve::answer_content_state(&tokenizer, &out).unwrap();
        assert!(marker_seen);
        assert_eq!(content_start, "thought</think>\n".len());
        let mut stream = StreamLogprobs::default();
        stream
            .offer(&tokenizer, &out, &entries, content_start, None)
            .unwrap();
        assert_eq!(
            stream
                .take_for_delta(true)
                .iter()
                .map(|entry| entry.token)
                .collect::<Vec<_>>(),
            vec![6],
            "the newline token belongs to the separator, not the answer"
        );
    }

    #[test]
    fn channel_reasoning_is_not_released_before_the_close_marker() {
        let tokenizer = ember_core::Tokenizer::from_json(
            br#"{
              "version":"1.0",
              "added_tokens":[
                {"id":91,"content":"<|channel>","special":true},
                {"id":92,"content":"<channel|>","special":true}
              ],
              "model":{"vocab":{"thought":4,"answer":6},"merges":[],"byte_fallback":false},
              "normalizer":{"pattern":{"String":" "},"content":"\u2581"}
            }"#,
        )
        .unwrap();
        let open = [91u32, 4];
        let (_, marker) = crate::serve::answer_content_state(&tokenizer, &open).unwrap();
        assert!(
            !marker,
            "an open channel without its close is still reasoning"
        );
        let closed = [91u32, 4, 92, 6];
        let (start, marker) = crate::serve::answer_content_state(&tokenizer, &closed).unwrap();
        assert!(marker);
        assert_eq!(start, "thought".len());
        let entries = entries(&closed);
        let mut stream = StreamLogprobs::default();
        stream
            .offer(&tokenizer, &closed, &entries, start, None)
            .unwrap();
        assert_eq!(
            stream
                .take_for_delta(true)
                .iter()
                .map(|entry| entry.token)
                .collect::<Vec<_>>(),
            vec![6]
        );
    }

    #[test]
    fn a_held_stream_reprojects_with_the_final_stop_boundary() {
        let tokenizer = tokenizer();
        let out = [1, 2, 3]; // "hel" + "loSTOP" + "tail", stop starts at byte 5
        let entries = entries(&out);
        let mut stream = StreamLogprobs::default();
        // The reasoning gate holds the first token without a known boundary.
        stream
            .offer(&tokenizer, &out[..1], &entries[..1], 0, None)
            .unwrap();
        // The finish flush restarts with the real answer start and stop.
        stream.restart();
        stream
            .offer(&tokenizer, &out, &entries, 0, Some(5))
            .unwrap();
        assert_eq!(
            stream
                .take_pending()
                .iter()
                .map(|entry| entry.token)
                .collect::<Vec<_>>(),
            vec![1, 2],
            "a stop inside the held prefix is honoured by the final projection"
        );
    }

    #[test]
    fn a_failed_completion_record_is_not_decoded() {
        let geometry = geometry(false);
        let requested = request(Vec::new());
        let reader = FakeRead {
            rows: BTreeMap::from([(0, row(&[42], 3))]),
            table: table_with(0, 0, 42, &geometry),
            frame: 0,
            log: RefCell::new(Vec::new()),
        };
        let lanes = [RequestedLane {
            lane: 0,
            slot: 0,
            generation: 1,
            sequence: Some(1),
            request: Some(&requested),
            max_tokens: Some(8),
        }];
        let error = read_launch(&reader, &geometry, 1000, &[99], Some(0), &lanes).unwrap_err();
        assert!(error.to_string().contains("failed launch"), "{error}");
        assert_eq!(reader.log.into_inner(), vec!["row:0:0:1:1"]);
    }

    #[test]
    fn staging_with_no_logprob_requests_uploads_zeroed_vectors() {
        let lanes = [
            RequestedLane {
                lane: 0,
                slot: 0,
                generation: 1,
                sequence: Some(1),
                request: None,
                max_tokens: None,
            },
            RequestedLane {
                lane: 1,
                slot: 1,
                generation: 1,
                sequence: Some(1),
                request: None,
                max_tokens: None,
            },
        ];
        let staged = staging_bytes(&geometry(false), &lanes).unwrap();
        assert_eq!(staged.flags, vec![0, 0]);
        let staged = staging_bytes(&geometry(true), &lanes).unwrap();
        assert_eq!(staged.counts.as_deref(), Some(&[0, 0][..]));
        assert!(staged.ids.unwrap().iter().all(|id| *id == 0));
    }

    #[test]
    fn stop_projection_keeps_a_straddling_token_and_drops_tokens_after_it() {
        let tokenizer = tokenizer();
        let out = [1, 2, 3]; // "hel" + "loSTOP" + "tail", stop starts at byte 5
        let entries = entries(&out);
        let mut stream = StreamLogprobs::default();
        stream
            .offer(&tokenizer, &out[..1], &entries[..1], 0, None)
            .unwrap();
        assert_eq!(stream.take_for_delta(true).len(), 1);
        stream
            .offer(&tokenizer, &out, &entries, 0, Some(5))
            .unwrap();
        let owed = stream.take_pending();
        assert_eq!(
            owed.iter().map(|entry| entry.token).collect::<Vec<_>>(),
            vec![2],
            "the straddling token is kept; the token that starts at the stop is not"
        );
        assert!(stream.is_closed());
        assert!(stream.take_pending().is_empty());

        // The completed projection agrees: token 1 exits the answer span before
        // it, token 2 straddles the end, token 3 starts at the end.
        let full = tokenizer.decode_visible(&out).unwrap();
        let completed = content_entries(&tokenizer, &out, &entries, 0, 5).unwrap();
        assert_eq!(
            completed
                .iter()
                .map(|entry| entry.token)
                .collect::<Vec<_>>(),
            vec![1, 2]
        );
        assert_eq!(full.len(), 13);
    }

    #[test]
    fn a_final_held_back_token_is_owed_at_finish() {
        let tokenizer = tokenizer();
        let out = [9, 10]; // a split UTF-8 character: the first token is held back
        let entries = entries(&out);
        let mut stream = StreamLogprobs::default();
        stream
            .offer(&tokenizer, &out[..1], &entries[..1], 0, None)
            .unwrap();
        assert!(
            stream.take_for_delta(false).is_empty(),
            "the held-back byte token publishes no text yet"
        );
        stream.offer(&tokenizer, &out, &entries, 0, None).unwrap();
        // The handler's finish flush takes the pending group.
        assert_eq!(
            stream
                .take_pending()
                .iter()
                .map(|entry| entry.token)
                .collect::<Vec<_>>(),
            vec![9, 10]
        );
    }

    #[test]
    fn stream_and_completed_projection_agree_on_the_same_transcript() {
        let tokenizer = tokenizer();
        let out = [1, 2, 3];
        let entries = entries(&out);
        let full = tokenizer.decode_visible(&out).unwrap();
        let completed = content_entries(&tokenizer, &out, &entries, 0, full.len()).unwrap();

        let mut stream = StreamLogprobs::default();
        let mut streamed = Vec::new();
        for end in 1..=out.len() {
            stream
                .offer(&tokenizer, &out[..end], &entries[..end], 0, None)
                .unwrap();
            let published = stream.take_for_delta(true);
            assert_eq!(published.len(), 1, "one text delta per token");
            streamed.extend(published);
        }
        assert_eq!(
            streamed.iter().map(|entry| entry.token).collect::<Vec<_>>(),
            completed
                .iter()
                .map(|entry| entry.token)
                .collect::<Vec<_>>(),
            "streamed entries and the non-streaming content list describe the same tokens"
        );
        assert_eq!(streamed, completed);
    }

    #[test]
    fn dump_windows_accept_absolute_and_symbolic_addresses() {
        assert_eq!(
            DumpAddress::parse("0x8133ae00000").expect("absolute"),
            DumpAddress::Absolute(0x0813_3ae0_0000)
        );
        assert_eq!(
            DumpAddress::parse("@device-384:0").expect("symbolic"),
            DumpAddress::Named {
                name: "device-384".to_string(),
                offset: 0
            }
        );
        assert_eq!(
            DumpAddress::parse("@continuations:0x294000").expect("hex offset"),
            DumpAddress::Named {
                name: "continuations".to_string(),
                offset: 0x29_4000
            }
        );
        // A name may carry hyphens but the offset is the final colon field.
        assert_eq!(
            DumpAddress::parse("@cache.layer2.latent_page:0x1000").expect("dotted"),
            DumpAddress::Named {
                name: "cache.layer2.latent_page".to_string(),
                offset: 0x1000
            }
        );
        assert!(DumpAddress::parse("@device-384").is_err());
        assert!(DumpAddress::parse("@:0").is_err());
        assert!(DumpAddress::parse("@device-384:zz").is_err());
    }

    /// The row-identity dump must drain the Engram transfer streams before it
    /// copies the first window. The lookahead arms the next rung's HtoD on a
    /// `CU_STREAM_NON_BLOCKING` stream while the current graph runs, so a copy
    /// that runs first can capture two rungs. A CPU build has no
    /// CUDA context, so the order the production helper imposes is pinned with
    /// a recording copy.
    #[test]
    fn the_dump_drains_the_engram_transfers_before_the_first_copy() {
        let windows = [(0x1000_u64, 4_usize), (0x2000, 2)];
        let order = std::cell::RefCell::new(Vec::new());
        let copied = read_windows_after_drain(
            &windows,
            || {
                order.borrow_mut().push("drain");
                Ok(())
            },
            |va, bytes| {
                order.borrow_mut().push(match va {
                    0x1000 => "copy weights",
                    _ => "copy hashes",
                });
                Ok(bytes)
            },
        )
        .expect("ordered copy");
        assert_eq!(copied, [4, 2]);
        assert_eq!(
            *order.borrow(),
            ["drain", "copy weights", "copy hashes"],
            "the transfer drain precedes the first and every later copy"
        );
    }

    /// A drain failure copies nothing: a partially ordered dump is a receipt
    /// that mixes two rungs, which is worse than no dump.
    #[test]
    fn a_failed_drain_copies_no_window() {
        let copied = std::cell::RefCell::new(0_usize);
        let error = read_windows_after_drain(
            &[(0x1000_u64, 4_usize)],
            || Err(anyhow::anyhow!("transfer stream did not drain")),
            |_, bytes| {
                *copied.borrow_mut() += 1;
                Ok(bytes)
            },
        )
        .expect_err("a failed drain must fail the dump");
        assert!(error.to_string().contains("did not drain"));
        assert_eq!(
            *copied.borrow(),
            0,
            "no window is copied after a failed drain"
        );
    }

    #[test]
    fn response_options_remain_available_through_the_live_request() {
        let requested = request(Vec::new());
        assert_eq!(
            requested.response_options(),
            ResponseOptions {
                top: 1,
                token_ids: true,
                selection: false
            }
        );
    }
}
