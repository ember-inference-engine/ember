//! Failure-only evidence for a completion header whose copies never landed.
//!
//! It resolves the reader's raw-directory binding and the execution plan's
//! binding independently, checks the thread and source against the rank's
//! context, then copies the declared table (or a clipped header) on the writer's
//! stream into fresh pinned storage behind one bounded event. The expected row
//! is compared with the launch's generation/sequence/counters, and a bounded
//! scan looks for that identity at other declared rows. Probe buffers that may
//! still be DMA targets under relaxed ordering are leaked, not freed. Hard CUDA
//! context/transport errors are returned separately so a caller cannot recover
//! past them. Probe bytes never become state and never clear the original error.
use super::writer_stream::{copy_on_stream, fatal_driver_error, Transport};
use super::{Site, Unsettled};
use ember_core::completion::RecordLayout;
use ember_cuda::Pinned;
use std::sync::atomic::{AtomicU64, Ordering};

/// The largest table copied whole; a wider table is clipped to one header.
const MAX_PROBE_BYTES: usize = 64 << 10;
/// The 64-byte, eight-word completion header is the smallest useful probe.
const HEADER_BYTES: usize = 64;
/// Rows the elsewhere scan may decode. Coverage is logged with the declared
/// count, so a capped scan is never presented as a complete one.
const MAX_SCAN_ROWS: usize = 256;
/// The fresh pinned probe is pre-filled with this 64-bit pattern. An unlanded
/// word still holds it; a valid completion row cannot, because its reserved
/// word is zero and this pattern is not.
const PROBE_SENTINEL: u64 = 0x5A11_EDC0_3C3C_A5A5;

/// Ranks whose earlier probe buffer may still be a DMA target. Their later
/// failures are logged once and skipped instead of leaking another window.
static LEAKED_RANKS: AtomicU64 = AtomicU64::new(0);
static LATCH_ANNOUNCED: AtomicU64 = AtomicU64::new(0);

/// The launch facts the row must identify. Everything is staged host state,
/// never a device read.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CompletionExpected<'a> {
    pub(crate) rank: usize,
    pub(crate) graph: &'a str,
    pub(crate) kind: u64,
    pub(crate) frame: usize,
    pub(crate) slot: i64,
    pub(crate) generation: i64,
    pub(crate) sequence: i64,
    pub(crate) consumed: i64,
    pub(crate) generated: i64,
}

/// A buffer binding as an allocation identity and relative offsets. The logged
/// row offset is `base + row`; the probe reads from `base` (whole table) or
/// `base + row` (clipped header).
#[derive(Clone, Debug, PartialEq, Eq)]
struct Binding {
    allocation: String,
    base: u64,
    row: u64,
}

impl Binding {
    fn offset(&self) -> u64 {
        self.base.saturating_add(self.row)
    }
}

/// A hard probe failure the caller must propagate, never retry a later wave.
#[derive(Debug, thiserror::Error)]
#[error("restore readback probe failed at {stage}: {error}")]
pub(crate) struct DiagnosticFault {
    pub(crate) stage: &'static str,
    pub(crate) error: String,
}

/// One probe's evidence. It exists only to build the one log line; the failed
/// read remains the caller's error.
#[derive(Debug)]
struct Observation {
    reader: Option<Binding>,
    writer: Option<Binding>,
    probe_target: &'static str,
    ctx_current: Option<bool>,
    source_own: Option<bool>,
    source_device: Option<i32>,
    scan: Scan,
    transport: Transport,
    verdict: Verdict,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Scan {
    rows: usize,
    declared: usize,
    whole_table: bool,
}

#[derive(Debug, PartialEq, Eq)]
enum Verdict {
    /// The expected row holds this launch's generation and sequence. `counters`
    /// is whether the state-transfer predicate also accepts its counters.
    LandedExpected { counters: bool },
    /// This launch's identity was found at another declared frame/slot.
    LandedElsewhere { frame: usize, slot: usize },
    /// The expected row decoded, but names another generation/sequence and the
    /// scan did not find this launch's identity.
    LandedStale {
        generation: i64,
        sequence: i64,
        status: i64,
    },
    /// The expected row landed all zero bytes.
    LandedBlank,
    /// The copy landed but the row is partial (sentinel words remain) or does
    /// not decode. `landed_words` counts the words that do not hold the probe
    /// sentinel.
    LandedUndecodable { landed_words: usize, words: usize },
    /// Every expected-row word still holds the probe sentinel.
    Unlanded { words: usize },
    /// The probe did not complete or reported a non-fatal error; the transport
    /// field carries the stage and error.
    ProbeIncomplete,
}

/// Whether `error` is the all-unlanded completion-header failure this probe
/// exists for. A copy that landed different bytes is a semantic refusal.
pub(crate) fn completion_unlanded(error: &anyhow::Error) -> bool {
    error.downcast_ref::<Unsettled>().is_some_and(|unsettled| {
        unsettled.site == Site::CompletionHeader
            && unsettled.unlanded > 0
            && unsettled.disagreements == 0
    })
}

/// How the raw-directory and execution bindings compare.
fn resolution(reader: Option<&Binding>, writer: Option<&Binding>) -> &'static str {
    match (reader, writer) {
        (Some(reader), Some(writer)) if reader == writer => "agree",
        (Some(_), Some(_)) => "split",
        (Some(_), None) => "reader-only",
        (None, Some(_)) => "writer-only",
        (None, None) => "neither",
    }
}

/// The probe span for `(frame, slot)`: the whole table when it fits the signed
/// capacity and the allocation, otherwise the first 64 header bytes at the row.
///
/// `base` is the table's offset inside the allocation, `row` is the row's byte
/// offset inside the table. The returned offset is relative to `base`, so the
/// caller adds it exactly once. No span crosses the capacity or allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ProbeSpan {
    offset: u64,
    len: usize,
    layout: RecordLayout,
    at_frame: usize,
    at_slot: usize,
    whole_table: bool,
    declared: usize,
}

fn probe_span(
    layout: RecordLayout,
    frame: usize,
    slot: usize,
    base: u64,
    capacity: u64,
    allocation_size: u64,
) -> Option<ProbeSpan> {
    let row = layout.row_offset(frame, slot)? as u64;
    let available = allocation_size.checked_sub(base)?;
    let limit = capacity.min(available);
    let declared = layout.frames().saturating_mul(layout.lanes());
    let table_bytes = layout.table_bytes();
    if table_bytes <= MAX_PROBE_BYTES && (table_bytes as u64) <= limit {
        return Some(ProbeSpan {
            offset: 0,
            len: table_bytes,
            layout,
            at_frame: frame,
            at_slot: slot,
            whole_table: true,
            declared,
        });
    }
    let room = limit.saturating_sub(row);
    let want = layout.row_bytes().min(HEADER_BYTES) as u64;
    let len = usize::try_from(want.min(room)).ok()? / 8 * 8;
    if len < 8 {
        return None;
    }
    let words = len / 8;
    Some(ProbeSpan {
        offset: row,
        len,
        layout: RecordLayout::from_shape(&[words as u64])?,
        at_frame: 0,
        at_slot: 0,
        whole_table: false,
        declared,
    })
}

/// Classify one probe result. Pure, so every target state and the elsewhere
/// scan are testable without a device.
fn classify(
    transport: &Transport,
    table: Option<&[u8]>,
    layout: RecordLayout,
    at_frame: usize,
    at_slot: usize,
    expected: &CompletionExpected<'_>,
    scan: &mut Scan,
) -> Verdict {
    if !matches!(transport, Transport::Completed) {
        return Verdict::ProbeIncomplete;
    }
    let Some(table) = table else {
        return Verdict::ProbeIncomplete;
    };
    scan.rows = 0;
    if scan.whole_table {
        if let Some((frame, slot)) = find_identity(table, layout, expected, at_frame, at_slot, scan)
        {
            if frame == at_frame && slot == at_slot {
                return target_verdict(table, layout, at_frame, at_slot, expected);
            }
            return Verdict::LandedElsewhere { frame, slot };
        }
    } else {
        scan.rows = 1;
    }
    target_verdict(table, layout, at_frame, at_slot, expected)
}

/// The expected row's own state, after the elsewhere scan failed to find this
/// launch's identity there.
fn target_verdict(
    table: &[u8],
    layout: RecordLayout,
    frame: usize,
    slot: usize,
    expected: &CompletionExpected<'_>,
) -> Verdict {
    let words = layout.words();
    let Some(row) = layout.row_offset(frame, slot) else {
        return Verdict::LandedUndecodable {
            landed_words: 0,
            words,
        };
    };
    let Some(bytes) = table.get(row..row.saturating_add(layout.row_bytes())) else {
        return Verdict::LandedUndecodable {
            landed_words: 0,
            words,
        };
    };
    let sentinel = PROBE_SENTINEL.to_le_bytes();
    let sentinel_words = bytes
        .chunks(8)
        .filter(|word| *word == &sentinel[..word.len()])
        .count();
    if sentinel_words == words {
        return Verdict::Unlanded { words };
    }
    if sentinel_words > 0 {
        // A partially landed header is not this launch's completion, even if
        // its generation and sequence words happened to land.
        return Verdict::LandedUndecodable {
            landed_words: words.saturating_sub(sentinel_words),
            words,
        };
    }
    if bytes.iter().all(|byte| *byte == 0) {
        return Verdict::LandedBlank;
    }
    let Ok(header) = ember_core::completion::read_header(table, &layout, frame, slot) else {
        return Verdict::LandedUndecodable {
            landed_words: words,
            words,
        };
    };
    if header.generation == expected.generation && header.sequence == expected.sequence {
        return Verdict::LandedExpected {
            counters: header.validate_state_transfer(facts(expected)).is_ok(),
        };
    }
    Verdict::LandedStale {
        generation: header.generation,
        sequence: header.sequence,
        status: header.status,
    }
}

/// Scan bounded declared rows for this launch's generation and sequence. The
/// expected frame is scanned first; the expected row is checked before any
/// other row. `scan.rows` is the number of rows actually examined.
fn find_identity(
    table: &[u8],
    layout: RecordLayout,
    expected: &CompletionExpected<'_>,
    at_frame: usize,
    at_slot: usize,
    scan: &mut Scan,
) -> Option<(usize, usize)> {
    let cap = MAX_SCAN_ROWS.min(scan.declared);
    // Expected row first, then the rest of its frame, then the other frames.
    let rows = std::iter::once((at_frame, at_slot))
        .chain(
            (0..layout.lanes())
                .filter(|slot| *slot != at_slot)
                .map(|slot| (at_frame, slot)),
        )
        .chain(
            (0..layout.frames())
                .filter(|frame| *frame != at_frame)
                .flat_map(|frame| (0..layout.lanes()).map(move |slot| (frame, slot))),
        );
    let mut examined = 0usize;
    for (frame, slot) in rows.take(cap) {
        examined += 1;
        if identity_at(table, layout, expected, frame, slot) {
            scan.rows = examined;
            return Some((frame, slot));
        }
    }
    scan.rows = examined;
    None
}

/// This launch's full state-transfer attribution, not just generation and
/// sequence. A candidate row that fails any counter is not proven to be this
/// launch's completion at another location.
fn identity_at(
    table: &[u8],
    layout: RecordLayout,
    expected: &CompletionExpected<'_>,
    frame: usize,
    slot: usize,
) -> bool {
    let Ok(header) = ember_core::completion::read_header(table, &layout, frame, slot) else {
        return false;
    };
    header.validate_state_transfer(facts(expected)).is_ok()
}

fn facts(expected: &CompletionExpected<'_>) -> ember_core::completion::StateTransferFacts {
    ember_core::completion::StateTransferFacts {
        generation: expected.generation,
        sequence: expected.sequence,
        consumed: expected.consumed,
        generated: expected.generated,
    }
}

/// Run the one failure-only probe for `expected`'s completion row.
pub(crate) fn diagnose_completion_row(
    s: &crate::Session,
    writer_stream: u64,
    expected: &CompletionExpected<'_>,
) -> Result<(), DiagnosticFault> {
    let Some(layout) = crate::session::record_layout(&s.plan) else {
        return skip(expected, "no-layout");
    };
    let Ok(slot) = usize::try_from(expected.slot) else {
        return skip(expected, "bad-slot");
    };
    let Some(row) = layout.row_offset(expected.frame, slot) else {
        return skip(expected, "no-row");
    };
    let reader = reader_binding(s, row as u64);
    let writer = writer_binding(s, row as u64);
    let Some(probe) = writer.as_ref().or(reader.as_ref()) else {
        return skip(expected, "no-binding");
    };
    let Some(allocation) = allocation(s, &probe.allocation) else {
        return skip(expected, "no-allocation");
    };
    let capacity = s
        .plan
        .buffers
        .iter()
        .find(|buffer| buffer.name == "completion_records")
        .map_or(0, |buffer| buffer.capacity);
    let Some(span) = probe_span(
        layout,
        expected.frame,
        slot,
        probe.base,
        capacity,
        allocation.size,
    ) else {
        return skip(expected, "no-bounded-span");
    };
    let Some(source) = allocation
        .va
        .checked_add(probe.base)
        .and_then(|at| at.checked_add(span.offset))
    else {
        return skip(expected, "address-overflow");
    };
    let probe_target = if writer.is_some() { "writer" } else { "reader" };
    let rank_bit = 1u64 << (expected.rank.min(u64::BITS as usize - 1) as u32);
    if LEAKED_RANKS.load(Ordering::Relaxed) & rank_bit != 0 {
        if LATCH_ANNOUNCED.fetch_or(rank_bit, Ordering::Relaxed) & rank_bit == 0 {
            let _ = skip(expected, "latched-after-leaked-dma");
        }
        return Ok(());
    }

    let own = s.cuda.context_handle();
    match s.cuda.current_context() {
        Ok(current) if current == own => {}
        Ok(_) => {
            const MISMATCH: &str = "the thread's current context is not this rank's";
            log_fatal(expected, "current-context-mismatch", MISMATCH);
            return Err(DiagnosticFault {
                stage: "current-context-mismatch",
                error: MISMATCH.to_string(),
            });
        }
        Err(error) => {
            let error = format!("{error:#}");
            log_fatal(expected, "current-context", &error);
            return Err(DiagnosticFault {
                stage: "current-context",
                error,
            });
        }
    }
    let attribute = |stage, result: anyhow::Result<u64>| match result {
        Ok(value) => Ok(Some(value)),
        Err(e) => {
            let error = format!("{e:#}");
            if fatal_driver_error(&error) {
                log_fatal(expected, stage, &error);
                Err(DiagnosticFault { stage, error })
            } else {
                Ok(None)
            }
        }
    };
    let source_own = attribute("source-context", s.cuda.pointer_context(source))?.map(|c| c == own);
    let source_device = attribute(
        "source-device",
        s.cuda.pointer_device_ordinal(source).map(|d| d as u64),
    )?
    .map(|d| d as i32);

    let probe = copy_on_stream(
        s,
        writer_stream,
        source,
        span.len,
        &PROBE_SENTINEL.to_le_bytes(),
    );
    let mut scan = Scan {
        rows: 0,
        declared: span.declared,
        whole_table: span.whole_table,
    };
    let mut leaked = probe.leaked;
    let verdict = {
        let bytes = probe.pinned.as_ref().map(Pinned::as_slice);
        let verdict = classify(
            &probe.transport,
            bytes,
            span.layout,
            span.at_frame,
            span.at_slot,
            expected,
            &mut scan,
        );
        if let Some(pinned) = probe.pinned {
            if !all_written(pinned.as_slice()) {
                // A completed event can precede relaxed-order data. Never free
                // a destination some DMA may still write.
                std::mem::forget(pinned);
                leaked = true;
            }
        }
        verdict
    };
    if leaked {
        LEAKED_RANKS.fetch_or(rank_bit, Ordering::Relaxed);
    }
    let observation = Observation {
        reader,
        writer,
        probe_target,
        ctx_current: Some(true),
        source_own,
        source_device,
        scan,
        transport: probe.transport,
        verdict,
    };
    observation.log(expected, row, leaked);
    // A timed-out event, or a fence that failed after the copy may have been
    // enqueued, leaves DMA the host cannot see. This stream must not serve
    // another request; request the rank fault stop instead of a benign skip.
    let hard = match &observation.transport {
        Transport::TimedOut => Some((
            "probe-timeout",
            "the writer stream's probe event did not complete within 500 ms; \
             a DMA may still be outstanding"
                .to_string(),
        )),
        Transport::Failed {
            stage,
            fatal,
            error,
        } if *fatal || matches!(*stage, "record" | "poll") => Some((*stage, error.clone())),
        _ => None,
    };
    if let Some((stage, error)) = hard {
        return Err(DiagnosticFault { stage, error });
    }
    Ok(())
}

impl Observation {
    fn log(&self, expected: &CompletionExpected<'_>, row: usize, leaked: bool) {
        let reader = binding_text(self.reader.as_ref());
        let writer = binding_text(self.writer.as_ref());
        let (transport, detail) = match &self.transport {
            Transport::Completed => ("completed", String::new()),
            Transport::TimedOut => ("timeout", String::new()),
            Transport::Failed {
                stage,
                fatal,
                error,
            } => (
                "failed",
                format!(
                    " stage={stage} fatal={} error={error}",
                    if *fatal { "yes" } else { "no" }
                ),
            ),
        };
        let scan = if self.scan.whole_table {
            format!("{}/{}", self.scan.rows, self.scan.declared)
        } else {
            format!("1/{}capped", self.scan.declared)
        };
        let verdict = match &self.verdict {
            Verdict::LandedExpected { counters } => format!(
                "landed-expected counters={}",
                if *counters { "yes" } else { "no" }
            ),
            Verdict::LandedElsewhere { frame, slot } => {
                format!("landed-elsewhere found={frame}:{slot}")
            }
            Verdict::LandedStale {
                generation,
                sequence,
                status,
            } => {
                format!("landed-stale generation={generation} sequence={sequence} status={status}")
            }
            Verdict::LandedBlank => "landed-blank".to_string(),
            Verdict::LandedUndecodable {
                landed_words,
                words,
            } => format!("landed-undecodable landed_words={landed_words}/{words}"),
            Verdict::Unlanded { words } => format!("unlanded landed_words=0/{words}"),
            Verdict::ProbeIncomplete => "probe-incomplete".to_string(),
        };
        serve_err!(
            "[readback] site={} layer=probe rank={} graph={} kind={} frame={} slot={} row={} \
             expected=gen:{}/seq:{}/consumed:{}/generated:{} reader={} writer={} probe={} \
             resolution={} ctx_current={} source_ctx={} source_device={} transport={} scan={} \
             verdict={}{} leaked={}",
            Site::CompletionHeader.name(),
            expected.rank,
            expected.graph,
            expected.kind,
            expected.frame,
            expected.slot,
            row,
            expected.generation,
            expected.sequence,
            expected.consumed,
            expected.generated,
            reader,
            writer,
            self.probe_target,
            resolution(self.reader.as_ref(), self.writer.as_ref()),
            yes_no(self.ctx_current),
            own_other(self.source_own),
            self.source_device
                .map_or_else(|| "unknown".to_string(), |device| device.to_string()),
            transport,
            scan,
            verdict,
            detail,
            if leaked { "yes" } else { "no" },
        );
    }
}

fn yes_no(value: Option<bool>) -> &'static str {
    match value {
        Some(true) => "yes",
        Some(false) => "no",
        None => "unknown",
    }
}

fn own_other(value: Option<bool>) -> &'static str {
    match value {
        Some(true) => "own",
        Some(false) => "other",
        None => "unknown",
    }
}

fn binding_text(binding: Option<&Binding>) -> String {
    binding.map_or_else(
        || "unknown".to_string(),
        |binding| format!("{}#{}", binding.allocation, binding.offset()),
    )
}

fn skip(expected: &CompletionExpected<'_>, reason: &'static str) -> Result<(), DiagnosticFault> {
    serve_err!(
        "[readback] site={} layer=probe rank={} graph={} kind={} frame={} slot={} probe=skipped \
         reason={reason}",
        Site::CompletionHeader.name(),
        expected.rank,
        expected.graph,
        expected.kind,
        expected.frame,
        expected.slot,
    );
    Ok(())
}

fn log_fatal(expected: &CompletionExpected<'_>, stage: &'static str, error: &str) {
    serve_err!(
        "[readback] site={} layer=probe rank={} graph={} kind={} frame={} slot={} \
         verdict=context-fatal stage={stage} error={error}",
        Site::CompletionHeader.name(),
        expected.rank,
        expected.graph,
        expected.kind,
        expected.frame,
        expected.slot,
    );
}

/// A completed copy whose destination still holds the probe sentinel may have
/// data in flight (relaxed ordering). Leaking is the only safe disposition.
fn all_written(bytes: &[u8]) -> bool {
    let sentinel = PROBE_SENTINEL.to_le_bytes();
    !bytes.chunks(8).any(|word| word == &sentinel[..word.len()])
}

fn allocation<'a>(s: &'a crate::Session, name: &str) -> Option<&'a ember_core::plan::Allocation> {
    s.plan
        .allocations
        .iter()
        .find(|allocation| allocation.name == name)
}

fn reader_binding(s: &crate::Session, row: u64) -> Option<Binding> {
    let (device, base) = ember_core::RequestFrame::address(&s.dir, "completion_records")?;
    allocation(s, &device)?;
    Some(Binding {
        allocation: device.to_string(),
        base,
        row,
    })
}

fn writer_binding(s: &crate::Session, row: u64) -> Option<Binding> {
    let (device, base) = crate::session::plan_buffer_address(&s.plan, "completion_records")?;
    allocation(s, device)?;
    Some(Binding {
        allocation: device.to_string(),
        base,
        row,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expected() -> CompletionExpected<'static> {
        CompletionExpected {
            rank: 2,
            graph: "restore1",
            kind: 2,
            frame: 1,
            slot: 3,
            generation: 7,
            sequence: 57,
            consumed: 44,
            generated: 0,
        }
    }

    fn layout() -> RecordLayout {
        RecordLayout::from_shape(&[2, 4, 8]).expect("a header-only table")
    }

    fn scan() -> Scan {
        Scan {
            rows: 0,
            declared: 8,
            whole_table: true,
        }
    }

    fn table() -> Vec<u8> {
        vec![0u8; layout().table_bytes()]
    }

    fn row(table: &mut [u8], frame: usize, slot: usize, words: [i64; 8]) {
        let at = layout().row_offset(frame, slot).expect("a declared row");
        for (word, value) in words.iter().enumerate() {
            table[at + word * 8..at + word * 8 + 8].copy_from_slice(&value.to_le_bytes());
        }
    }

    fn sentinel_row(table: &mut [u8], frame: usize, slot: usize) {
        let at = layout().row_offset(frame, slot).expect("a declared row");
        for word in table[at..][..layout().row_bytes()].chunks_mut(8) {
            word.copy_from_slice(&PROBE_SENTINEL.to_le_bytes());
        }
    }

    fn classify_table(table: &[u8]) -> Verdict {
        classify(
            &Transport::Completed,
            Some(table),
            layout(),
            1,
            3,
            &expected(),
            &mut scan(),
        )
    }

    fn verdict(rows: &[(usize, usize, [i64; 8])]) -> Verdict {
        let mut table = table();
        for &(frame, slot, words) in rows {
            row(&mut table, frame, slot, words);
        }
        classify_table(&table)
    }

    fn expected_row() -> [i64; 8] {
        [7, 57, 44, 0, -1, 2, 0, 0]
    }

    #[test]
    fn a_landed_expected_row_is_landed_expected() {
        assert_eq!(
            verdict(&[(1, 3, expected_row())]),
            Verdict::LandedExpected { counters: true }
        );
        assert_eq!(
            verdict(&[(1, 3, [7, 57, 43, 0, -1, 2, 0, 0])]),
            Verdict::LandedExpected { counters: false }
        );
    }

    #[test]
    fn a_landed_previous_generation_is_stale() {
        assert_eq!(
            verdict(&[(1, 3, [6, 56, 44, 0, -1, 2, 0, 0])]),
            Verdict::LandedStale {
                generation: 6,
                sequence: 56,
                status: 2,
            }
        );
    }

    #[test]
    fn this_launch_at_another_slot_is_elsewhere() {
        // A stale expected row, a blank expected row and an all-sentinel
        // expected row must all yield the same misaddress when the scan finds
        // this launch's identity at another declared slot.
        assert_eq!(
            verdict(&[(1, 3, [6, 56, 44, 0, -1, 2, 0, 0]), (0, 2, expected_row())]),
            Verdict::LandedElsewhere { frame: 0, slot: 2 }
        );
        assert_eq!(
            verdict(&[(0, 2, expected_row())]),
            Verdict::LandedElsewhere { frame: 0, slot: 2 }
        );
        let mut table = table();
        row(&mut table, 0, 2, expected_row());
        sentinel_row(&mut table, 1, 3);
        assert_eq!(
            classify_table(&table),
            Verdict::LandedElsewhere { frame: 0, slot: 2 }
        );
    }

    #[test]
    fn an_all_sentinel_row_without_identity_is_unlanded() {
        let mut table = table();
        sentinel_row(&mut table, 1, 3);
        assert_eq!(classify_table(&table), Verdict::Unlanded { words: 8 });
    }

    /// A partially landed row with this launch's generation and sequence still
    /// has sentinel words; it is not a landed completion.
    #[test]
    fn a_partially_sentinel_row_is_not_landed_expected() {
        let mut table = table();
        row(&mut table, 1, 3, expected_row());
        let at = layout().row_offset(1, 3).unwrap();
        table[at + 4 * 8..at + 4 * 8 + 8].copy_from_slice(&PROBE_SENTINEL.to_le_bytes());
        assert_eq!(
            classify_table(&table),
            Verdict::LandedUndecodable {
                landed_words: 7,
                words: 8
            }
        );
    }

    #[test]
    fn a_blank_row_is_blank_and_a_timeout_is_incomplete() {
        assert_eq!(classify_table(&table()), Verdict::LandedBlank);
        let failed = Transport::Failed {
            stage: "enqueue",
            fatal: false,
            error: "cuMemcpyDtoHAsync failed".to_string(),
        };
        for transport in [Transport::TimedOut, failed] {
            assert_eq!(
                classify(&transport, None, layout(), 1, 3, &expected(), &mut scan()),
                Verdict::ProbeIncomplete
            );
        }
    }

    /// A non-zero frame/slot keeps the whole-table probe at the table base;
    /// the row index is applied by `classify`, never added twice.
    #[test]
    fn a_nonzero_row_probes_the_table_base_once() {
        let span = probe_span(layout(), 1, 3, 128, 1 << 20, 1 << 20).expect("a span");
        assert_eq!(span.offset, 0);
        assert_eq!(span.layout, layout());
        assert_eq!((span.at_frame, span.at_slot), (1, 3));
        assert!(span.whole_table);
    }

    /// An absurdly wide row is clipped to the 64-byte header at its row, and
    /// no probe crosses the signed capacity or allocation end.
    #[test]
    fn a_wide_row_is_clipped_to_its_header() {
        let wide = RecordLayout::from_shape(&[2, 4, 2048]).expect("a wide layout");
        let span = probe_span(wide, 1, 3, 128, 1 << 20, 1 << 20).expect("a span");
        assert!(!span.whole_table);
        assert_eq!(span.len, HEADER_BYTES);
        assert_eq!(span.offset, wide.row_offset(1, 3).unwrap() as u64);
        assert_eq!(span.layout.words(), HEADER_BYTES / 8);
        assert!(probe_span(wide, 1, 3, 128, 32, 1 << 20).is_none());
        assert!(probe_span(wide, 1, 3, 128, 1 << 20, 160).is_none());
    }

    #[test]
    fn binding_resolution_is_compared_not_reported_twice() {
        let same = Binding {
            allocation: "completion_records".to_string(),
            base: 0,
            row: 192,
        };
        let other_base = Binding {
            allocation: "completion_records".to_string(),
            base: 64,
            row: 192,
        };
        let other_allocation = Binding {
            allocation: "snapshot_records".to_string(),
            base: 0,
            row: 192,
        };
        assert_eq!(resolution(Some(&same), Some(&same)), "agree");
        assert_eq!(resolution(Some(&same), Some(&other_base)), "split");
        assert_eq!(resolution(Some(&same), Some(&other_allocation)), "split");
        assert_eq!(resolution(Some(&same), None), "reader-only");
        assert_eq!(resolution(None, Some(&same)), "writer-only");
        assert_eq!(resolution(None, None), "neither");
    }

    #[test]
    fn only_an_all_unlanded_completion_header_arms_the_probe() {
        let unsettled = |site, disagreements| Unsettled {
            site,
            copies: 9,
            unlanded: 144,
            disagreements,
        };
        assert!(completion_unlanded(
            &unsettled(Site::CompletionHeader, 0).into()
        ));
        assert!(!completion_unlanded(
            &unsettled(Site::CompletionHeader, 2).into()
        ));
        assert!(!completion_unlanded(
            &unsettled(Site::CompletionRow, 0).into()
        ));
    }

    #[test]
    fn fatal_driver_errors_are_named() {
        assert!(fatal_driver_error(
            "cuMemcpyDtoHAsync: invalid context (CUDA_ERROR_INVALID_CONTEXT)"
        ));
        assert!(fatal_driver_error(
            "cuEventQuery: launch failure (CUDA_ERROR_LAUNCH_FAILED)"
        ));
        assert!(!fatal_driver_error(
            "cuMemHostAlloc: out of memory (CUDA_ERROR_OUT_OF_MEMORY)"
        ));
    }
}
