//! ABI-4 completion-record **table reader** — the S1 piece of `docs/55` §7.
//!
//! The serving path reads a completion row in two places and neither reads all of it:
//! `session::read_record_full` returns the eight header words, and
//! `session::read_record_tokens` interprets field 4 and words 16..16 + T. Fields 8..15 —
//! emitted, offered, accepted, copy-source mask, draft-cache cursor and verification
//! width — are exactly what a speculative round commits on, so the host needs them
//! bounds-checked before any state moves.
//!
//! This module is that reader, and nothing else: it takes the bytes a caller already
//! copied (or a fixture), the buffer shape the package declares, and the `(frame,
//! slot)` that caller submitted; it returns [`crate::mtp::Record`] — the tree's
//! single completion-record definition — or a [`ReadFault`] that names the row, the
//! width or the field at fault. No session, no CUDA, no file, no clock.
//!
//! Three rules are copied from the device edge (`session.rs`), because a reader that
//! broke them would silently read another lane's record:
//!
//! 1. **Strides follow the declared shape** `[frames, lanes, words]`; a two-axis shape
//!    is one frame of lanes and a one-axis shape is a single record.
//! 2. **A row is read by `(frame, slot)`**, never by position. An out-of-range pair is
//!    a fault: falling back to row 0 is how a finished request answers with another
//!    lane's state.
//! 3. **A row is never read past its declared width.** A reference-packed package
//!    declares eight words (header only); an ABI-6 package declares `16 + T` for its
//!    own `completion_token_capacity` (`T` in `1..=128`). A fixed 24-word read on a
//!    shallower table would run into the next lane's header and come back as a
//!    plausible, wrong record, while a fixed 24-word read on a wider ABI-6 table
//!    would truncate emitted tokens past slot 7. [`read_record`] refuses a row with
//!    no token slot ([`ReadFault::NarrowRow`]), and [`read_header`] is the
//!    eight-word path for header-only packages.
//!
//! The bounds for fields 8..15 are enforced by [`crate::mtp::Record::check`],
//! which [`read_record`] applies to every record it returns: `emitted ≤ width`,
//! `offered ≤ width − 1`, `accepted ≤ min(offered, emitted)`, the copy mask inside its
//! 32-bit word and with no bit at or above the offered count, `draft_cursor ≥ −1`,
//! reserved fields `12 = −1` and `14 = 0`, padding `−1`, field 4 equal to the last
//! vector token or `−1`, and `width ∈ 1..=128` (bounded by the row's capacity `T`).

use crate::mtp::{Record, RecordFault};

/// Words in the ABI-4 header: generation, submission sequence, consumed, generated,
/// sampled id, status, error code, reserved (`helios/manifest.md`).
pub const HEADER_WORDS: usize = 8;

/// Words in a complete ABI-4 record: the header, fields 8..15, and eight padded ids.
pub const RECORD_WORDS: usize = 24;

/// Words before a completion row's token vector: the header and fields 8..15.
pub const RECORD_FIELD_WORDS: usize = crate::mtp::RECORD_FIELD_WORDS;

/// Narrowest completion row that carries a token vector: `16 + T` with `T = 1`.
pub const MIN_RECORD_WORDS: usize = RECORD_FIELD_WORDS + 1;

/// Widest completion row supported by ABI-6: `16 + T` with `T = 128` (`144` words).
pub const MAX_RECORD_WORDS: usize = RECORD_FIELD_WORDS + crate::mtp::MAX_RECORD_TOKENS;

/// The declared shape of a package's `completion_records` buffer, in words.
///
/// The table is `[frames, lanes, words]` — `pkg31` declares `[2, 16, 24]`, 6,144 B.
/// Every stride follows from those three numbers; none is a fixed constant, because a
/// reference-packed package declares `[2, lanes, 8]` (header only) and a package with
/// a different slot count has different strides.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecordLayout {
    frames: usize,
    lanes: usize,
    words: usize,
}

impl RecordLayout {
    /// Read the layout from a declared buffer shape. `[frames, lanes, words]` is the
    /// scheduler's table; a two-axis shape is one frame of lanes, and one axis is a
    /// single record (`[words]`, one lane, one frame). A zero axis is not a layout,
    /// and a shape whose byte size cannot be represented is refused rather than
    /// wrapped: every later stride is then known not to overflow.
    #[must_use]
    pub fn from_shape(shape: &[u64]) -> Option<Self> {
        let layout = match shape {
            [f, l, w] => {
                let frames = usize::try_from(*f).ok()?;
                let lanes = usize::try_from(*l).ok()?;
                let words = usize::try_from(*w).ok()?;
                if frames == 0 || lanes == 0 || words == 0 {
                    return None;
                }
                Self {
                    frames,
                    lanes,
                    words,
                }
            }
            [l, w] => {
                let lanes = usize::try_from(*l).ok()?;
                let words = usize::try_from(*w).ok()?;
                if lanes == 0 || words == 0 {
                    return None;
                }
                Self {
                    frames: 1,
                    lanes,
                    words,
                }
            }
            [w] => {
                let words = usize::try_from(*w).ok()?;
                if words == 0 {
                    return None;
                }
                Self {
                    frames: 1,
                    lanes: 1,
                    words,
                }
            }
            _ => return None,
        };
        layout.table_bytes_checked()?;
        Some(layout)
    }

    /// Declared frames (the scheduler's double-buffer axis).
    #[must_use]
    pub fn frames(&self) -> usize {
        self.frames
    }

    /// Declared lanes (physical request slots per frame).
    #[must_use]
    pub fn lanes(&self) -> usize {
        self.lanes
    }

    /// Declared int64 words per row; ABI 4 writes 24, ABI-6 `16 + T`.
    #[must_use]
    pub fn words(&self) -> usize {
        self.words
    }

    /// Token slots `T` the readable prefix of a row declares, or `None` when
    /// the row has no token slot at all (`words <= 16`).
    ///
    /// A row wider than [`MAX_RECORD_WORDS`] (144 words) is read through its
    /// first 144 words (`MAX_RECORD_TOKENS = 128` slots): extra trailing words
    /// are ignored, never treated as more token slots. A narrower row returns
    /// its own `words - 16`.
    #[must_use]
    pub fn token_capacity(&self) -> Option<usize> {
        self.words
            .checked_sub(RECORD_FIELD_WORDS)
            .map(|capacity| capacity.min(crate::mtp::MAX_RECORD_TOKENS))
            .filter(|capacity| *capacity > 0)
    }

    /// Bytes in one `(frame, slot)` row.
    #[must_use]
    pub fn row_bytes(&self) -> usize {
        self.words * 8
    }

    /// Bytes in one frame of `lanes` rows.
    #[must_use]
    pub fn frame_bytes(&self) -> usize {
        self.lanes * self.row_bytes()
    }

    /// Bytes the whole table needs; a shorter copy cannot be read safely.
    #[must_use]
    pub fn table_bytes(&self) -> usize {
        self.frames * self.frame_bytes()
    }

    /// `table_bytes`, refusing a shape whose size does not fit `usize`.
    fn table_bytes_checked(&self) -> Option<usize> {
        let row = self.words.checked_mul(8)?;
        let frame = self.lanes.checked_mul(row)?;
        self.frames.checked_mul(frame)
    }

    /// Byte offset of one `(frame, slot)` row inside the table, or `None` when the
    /// package declares no such row. A caller must not silently read row 0 instead:
    /// that is another lane's record. The arithmetic is checked as well as the pair:
    /// a malformed shape must be a refusal, not a wrapped offset.
    #[must_use]
    pub fn row_offset(&self, frame: usize, slot: usize) -> Option<usize> {
        if frame >= self.frames || slot >= self.lanes {
            return None;
        }
        frame
            .checked_mul(self.frame_bytes())?
            .checked_add(slot.checked_mul(self.row_bytes())?)
    }
}

/// The eight header words with their ABI-4 names.
///
/// This is the shape a reference-packed package's `[lanes, 8]` row carries. The field
/// a caller wants is named, so the "word 1 versus word 5" mistake — reading the
/// submission sequence as the status — cannot be expressed through this type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecordHeader {
    /// Frame word 0: the request epoch. Positive; slot reuse advances it.
    pub generation: i64,
    /// Frame word 1: the submission sequence. Never a status.
    pub sequence: i64,
    pub consumed: i64,
    pub generated: i64,
    /// Frame word 4: the sampled id, or `-1`.
    pub sampled: i64,
    /// Frame word 5: 0 inactive, 1 running, 2 finished, 3 error.
    pub status: i64,
    /// Frame word 6: 0 on success.
    pub error: i64,
    /// Frame word 7: reserved, zero.
    pub reserved: i64,
}

/// Decoded low-byte refusal code carried in a completion record's error word.
///
/// The live `v0.3.0` package reports a plain `64 + subcode` word
/// (`72 = 64 + 8`, `73 = 64 + 9`) while newer Export 2 packages keep the
/// maintenance base in the high byte and put the refusal reason in the low
/// byte (`base << 8 | subcode`). Both shapes decode without reinterpreting the
/// raw word: [`Self::raw`] is preserved, [`Self::base`] is the stage/base and
/// [`Self::subcode`] is always the low byte of the sub-code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaintenanceRefusal {
    /// The unchanged error word from record field 6.
    pub raw: i64,
    /// Stage base (`0` direct, `64` transfer/maintenance, or the high-byte base).
    pub base: i64,
    /// Low-byte refusal sub-code.
    pub subcode: u8,
    /// Stable name for the documented sub-codes, or `"unclassified"` for a
    /// sub-code this runtime does not name yet.
    pub name: &'static str,
}

impl MaintenanceRefusal {
    /// Decode a nonzero error word, preserving the raw value for unknown codes.
    #[must_use]
    pub fn decode(error: i64) -> Option<Self> {
        if error == 0 {
            return None;
        }
        let (base, subcode) = if error >= 256 {
            (error & !0xff, (error & 0xff) as u8)
        } else if error >= 64 {
            (64, ((error - 64) & 0xff) as u8)
        } else {
            (0, error as u8)
        };
        let name = match (base, subcode) {
            (256, 2) => "injection_row",
            (_, 6) => "invalid_speculation",
            (_, 8) => "invalid_command",
            (_, 9) => "expected_consumed_mismatch",
            _ => "unclassified",
        };
        Some(Self {
            raw: error,
            base,
            subcode,
            name,
        })
    }

    /// Human-readable detail appended to `err=N` log words.
    #[must_use]
    pub fn describe(&self) -> String {
        format!(
            "base={} subcode={} ({})",
            self.base, self.subcode, self.name
        )
    }
}

impl std::fmt::Display for MaintenanceRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "err={} ({})", self.raw, self.describe())
    }
}

/// Format a record error word for logs, preserving `err=0` and `err=N` while
/// appending the decoded low-byte refusal on nonzero words.
#[must_use]
pub fn format_record_error(error: i64) -> String {
    match MaintenanceRefusal::decode(error) {
        Some(refusal) => refusal.to_string(),
        None => "err=0".to_string(),
    }
}

impl RecordHeader {
    /// The decoded refusal carried by this row's error word, if any.
    #[must_use]
    pub fn maintenance_refusal(&self) -> Option<MaintenanceRefusal> {
        MaintenanceRefusal::decode(self.error)
    }

    /// Log-safe `err=N (base=..., subcode=..., name)` detail for this row.
    #[must_use]
    pub fn error_detail(&self) -> String {
        format_record_error(self.error)
    }

    /// The header invariants, the same rules [`Record::check`] applies to a 24-word
    /// record. Kept next to the reader so an eight-word package is validated too.
    pub fn check(&self) -> Result<(), RecordFault> {
        if self.generation <= 0 {
            return Err(RecordFault::BadGeneration(self.generation));
        }
        if self.consumed < 0 || self.generated < 0 {
            return Err(RecordFault::BadCounters {
                consumed: self.consumed,
                generated: self.generated,
            });
        }
        if !(0..=3).contains(&self.status) {
            return Err(RecordFault::BadStatus(self.status));
        }
        if self.reserved != 0 {
            return Err(RecordFault::ReservedNotZero(7, self.reserved));
        }
        Ok(())
    }

    /// Whether this row reports the request finished (status 2).
    #[must_use]
    pub fn finished(&self) -> bool {
        self.status == 2
    }

    /// Validate this header as the completion row of a state-transfer step
    /// (`GraphKind::Init | Restore | Snapshot | Vision`), against the attribution
    /// and counters the scheduler submitted the step with.
    ///
    /// This is the predicate at `helios/src/scheduler.rs:2381-2397`: a row is
    /// refused when its status is outside `1..=3`, when its generation or
    /// submission sequence is not the step's, or — unless status is 3, the
    /// device's own failure, which the status-3 path owns — when its consumed or
    /// generated counter is not the request's or its sampled id is not the `-1`
    /// sentinel. The official predicate additionally refuses a row whose vector
    /// emitted an id (`vector.as_ref().is_some_and(|v| v.emitted_count != 0)`);
    /// that check has no counterpart in the 8-word header — [`RecordHeader`]
    /// carries no vector, and [`Record::check`] is what covers 24-word rows.
    pub fn validate_state_transfer(
        &self,
        facts: StateTransferFacts,
    ) -> Result<(), StateTransferFault> {
        if !(1..=3).contains(&self.status) {
            return Err(StateTransferFault::Inactive {
                status: self.status,
            });
        }
        if self.generation != facts.generation {
            return Err(StateTransferFault::Generation {
                recorded: self.generation,
                expected: facts.generation,
            });
        }
        if self.sequence != facts.sequence {
            return Err(StateTransferFault::Sequence {
                recorded: self.sequence,
                expected: facts.sequence,
            });
        }
        if self.status == 3 {
            return Ok(());
        }
        if self.consumed != facts.consumed {
            return Err(StateTransferFault::Consumed {
                recorded: self.consumed,
                expected: facts.consumed,
            });
        }
        if self.generated != facts.generated {
            return Err(StateTransferFault::Generated {
                recorded: self.generated,
                expected: facts.generated,
            });
        }
        if self.sampled != -1 {
            return Err(StateTransferFault::Sampled {
                recorded: self.sampled,
            });
        }
        Ok(())
    }
}

/// The values a state-transfer step expects in an ABI-4 completion row, taken
/// from the step rather than from the row it inspects.
///
/// Each field names the header word it is compared against, per
/// `helios/src/scheduler.rs:2381-2397`:
///
/// - `generation`: the row's request epoch (frame word 0), i.e. the lane's
///   `request.generation`.
/// - `sequence`: the row's submission sequence (frame word 1), the fence the
///   step was submitted under.
/// - `consumed`: the row's consumed endpoint (frame word 2), i.e. the request's
///   `consumed_tokens`.
/// - `generated`: the row's generated count (frame word 3), i.e. the request's
///   `generated_tokens`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateTransferFacts {
    pub generation: i64,
    pub sequence: i64,
    pub consumed: i64,
    pub generated: i64,
}

/// Why a completion row cannot serve a state-transfer step: the first predicate
/// of `helios/src/scheduler.rs:2381-2397` it fails.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateTransferFault {
    /// The status word is not a live completion status (`1..=3`); 0 means the
    /// lane never started the step.
    Inactive { status: i64 },
    /// The row belongs to another request epoch.
    Generation { recorded: i64, expected: i64 },
    /// The row is the completion of a different submission.
    Sequence { recorded: i64, expected: i64 },
    /// The consumed endpoint is not the request's, so a suffix would prefill at
    /// the wrong position.
    Consumed { recorded: i64, expected: i64 },
    /// The generated count is not the request's.
    Generated { recorded: i64, expected: i64 },
    /// A finished/running row published a sampled id where state transfer
    /// requires the `-1` sentinel.
    Sampled { recorded: i64 },
}

impl std::fmt::Display for StateTransferFault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StateTransferFault::Inactive { status } => write!(
                f,
                "state-transfer completion status {status} is not 1..=3 (inactive)"
            ),
            StateTransferFault::Generation { recorded, expected } => write!(
                f,
                "state-transfer completion generation {recorded} != expected {expected}"
            ),
            StateTransferFault::Sequence { recorded, expected } => write!(
                f,
                "state-transfer completion sequence {recorded} != expected {expected}"
            ),
            StateTransferFault::Consumed { recorded, expected } => write!(
                f,
                "state-transfer completion consumed {recorded} != expected {expected}"
            ),
            StateTransferFault::Generated { recorded, expected } => write!(
                f,
                "state-transfer completion generated {recorded} != expected {expected}"
            ),
            StateTransferFault::Sampled { recorded } => write!(
                f,
                "state-transfer completion sampled {recorded} != expected -1"
            ),
        }
    }
}

/// Why a row does not parse.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadFault {
    /// The `(frame, slot)` pair is outside the declared table. There is no row to
    /// read, and reading another one would be another lane's record.
    NoRow {
        frame: usize,
        slot: usize,
        frames: usize,
        lanes: usize,
    },
    /// The declared row is narrower than the read needs. A `[lanes, 8]` package has
    /// no fields 8..24: a 24-word read would cross into the next lane's header.
    NarrowRow { words: usize, need: usize },
    /// The buffer ends before the row does; a short copy is not a zero record.
    ShortBuffer { have: usize, need: usize },
    /// The words decoded, but the ABI-4 record invariants refuse them (fields 8..15
    /// included).
    Record(RecordFault),
}

impl std::fmt::Display for ReadFault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ReadFault::NoRow {
                frame,
                slot,
                frames,
                lanes,
            } => write!(
                f,
                "completion table has no row for frame {frame} slot {slot} \
                 (declared {frames} frame(s) x {lanes} lane(s))"
            ),
            ReadFault::NarrowRow { words, need } => write!(
                f,
                "declared row is {words} word(s); {need} are needed for this read \
                 (a wider read would cross into the next lane's header)"
            ),
            ReadFault::ShortBuffer { have, need } => {
                write!(
                    f,
                    "row needs {need} B but the buffer holds {have} B from its start"
                )
            }
            ReadFault::Record(fault) => write!(f, "record refused: {fault}"),
        }
    }
}

impl std::error::Error for ReadFault {}

/// Validate bounds for reading the `(frame, slot)` row and return
/// `(byte_slice, word_count)`.
fn row_byte_slice<'a>(
    buffer: &'a [u8],
    layout: &RecordLayout,
    frame: usize,
    slot: usize,
) -> Result<(&'a [u8], usize), ReadFault> {
    let offset = layout.row_offset(frame, slot).ok_or(ReadFault::NoRow {
        frame,
        slot,
        frames: layout.frames,
        lanes: layout.lanes,
    })?;
    if layout.token_capacity().is_none() {
        return Err(ReadFault::NarrowRow {
            words: layout.words(),
            need: MIN_RECORD_WORDS,
        });
    }
    let words = layout.words().min(MAX_RECORD_WORDS);
    let need = words * 8;
    let end = offset.checked_add(need).ok_or(ReadFault::ShortBuffer {
        have: buffer.len().saturating_sub(offset),
        need,
    })?;
    if buffer.len() < end {
        return Err(ReadFault::ShortBuffer {
            have: buffer.len().saturating_sub(offset),
            need,
        });
    }
    Ok((&buffer[offset..end], words))
}

#[inline(always)]
fn read_le_i64(bytes: &[u8], word_idx: usize) -> i64 {
    let off = word_idx * 8;
    i64::from_le_bytes(bytes[off..off + 8].try_into().unwrap())
}

#[inline]
fn header_from_le_bytes(bytes: &[u8]) -> RecordHeader {
    RecordHeader {
        generation: read_le_i64(bytes, 0),
        sequence: read_le_i64(bytes, 1),
        consumed: read_le_i64(bytes, 2),
        generated: read_le_i64(bytes, 3),
        sampled: read_le_i64(bytes, 4),
        status: read_le_i64(bytes, 5),
        error: read_le_i64(bytes, 6),
        reserved: read_le_i64(bytes, 7),
    }
}

#[inline]
fn record_bytes_is_no_sample(bytes: &[u8]) -> bool {
    let words = bytes.len() / 8;
    (MIN_RECORD_WORDS..=MAX_RECORD_WORDS).contains(&words)
        && read_le_i64(bytes, 4) == -1
        && read_le_i64(bytes, 8) == 1
        && read_le_i64(bytes, 5) == 1
        && read_le_i64(bytes, 6) == 0
        && bytes[RECORD_FIELD_WORDS * 8..]
            .chunks_exact(8)
            .all(|chunk| i64::from_le_bytes(chunk.try_into().unwrap()) == -1)
}

/// Read the eight header words of the row `(frame, slot)`.
///
/// This is the whole record for a package that declares `[lanes, 8]` (the
/// reference-packed layout), and the cheap read when only the status, counters or
/// epoch are wanted.
pub fn read_header(
    buffer: &[u8],
    layout: &RecordLayout,
    frame: usize,
    slot: usize,
) -> Result<RecordHeader, ReadFault> {
    let offset = layout.row_offset(frame, slot).ok_or(ReadFault::NoRow {
        frame,
        slot,
        frames: layout.frames,
        lanes: layout.lanes,
    })?;
    if layout.words < HEADER_WORDS {
        return Err(ReadFault::NarrowRow {
            words: layout.words,
            need: HEADER_WORDS,
        });
    }
    let need = HEADER_WORDS * 8;
    let end = offset.checked_add(need).ok_or(ReadFault::ShortBuffer {
        have: buffer.len().saturating_sub(offset),
        need,
    })?;
    if buffer.len() < end {
        return Err(ReadFault::ShortBuffer {
            have: buffer.len().saturating_sub(offset),
            need,
        });
    }
    let header = header_from_le_bytes(&buffer[offset..end]);
    header.check().map_err(ReadFault::Record)?;
    Ok(header)
}

/// Read one complete completion record from the row `(frame, slot)`.
///
/// The row is the package's declared `16 + T` words: 24 for ABI-4/T=8, and
/// `16 + T` (`T` in `1..=128`) for an ABI-6 package that declares its
/// `completion_token_capacity`. Returns [`crate::mtp::Record`], the tree's
/// single completion definition, after applying [`Record::check`] — so fields
/// 8..15 are bounded before a caller sees them. The record is transport-valid,
/// not necessarily *committable*: `docs/55` §4 is the transaction that decides
/// that against a lane, a graph and a reserved length.
pub fn read_record(
    buffer: &[u8],
    layout: &RecordLayout,
    frame: usize,
    slot: usize,
) -> Result<Record, ReadFault> {
    let (bytes, _) = row_byte_slice(buffer, layout, frame, slot)?;
    Record::from_le_bytes(bytes).map_err(ReadFault::Record)
}

/// Whether these words are the completion row a **non-publishing** sampling
/// launch leaves behind.
///
/// The sampler writes its chosen id into `request_pending_token`; when every
/// valid logit is `-inf` (an all-zero grammar row, i.e. grammar completion) it
/// deliberately returns without writing. The runtime stages that page with the
/// `-1` sentinel before every sampling launch, so this case is identifiable:
/// `completion_model_kernel` copies the page into field 4 and slot 0 of an
/// otherwise ABI-4 row (`emitted = 1`, status still running).
///
/// `-1` is not a token id and must never reach an answer as token 0. Treating
/// the row as "no token published" is the truthful reading; it is not a
/// transport fault, because the fail-closed sampler is doing what its contract
/// says.
pub fn record_is_no_sample(words: &[i64]) -> bool {
    (MIN_RECORD_WORDS..=MAX_RECORD_WORDS).contains(&words.len())
        && words[4] == -1
        && words[8] == 1
        && words[5] == 1
        && words[6] == 0
        && words[16..].iter().all(|word| *word == -1)
}

/// Read one complete completion record from the row `(frame, slot)` into a
/// caller-owned `out` record, reusing its token buffer allocation.
pub fn read_record_into(
    buffer: &[u8],
    layout: &RecordLayout,
    frame: usize,
    slot: usize,
    out: &mut Record,
) -> Result<(), ReadFault> {
    let (bytes, _) = row_byte_slice(buffer, layout, frame, slot)?;
    out.read_from_le_bytes_into(bytes)
        .map_err(ReadFault::Record)
}

/// Structurally validate row `(frame, slot)` without allocating a token
/// vector. Succeeds iff [`read_record_or_no_sample`] would succeed.
pub fn check_record_or_no_sample(
    buffer: &[u8],
    layout: &RecordLayout,
    frame: usize,
    slot: usize,
) -> Result<(), ReadFault> {
    let (bytes, _) = row_byte_slice(buffer, layout, frame, slot)?;
    if record_bytes_is_no_sample(bytes) {
        return Ok(());
    }
    Record::validate_le_bytes(bytes)
        .map(|_| ())
        .map_err(ReadFault::Record)
}

/// Result of inspecting a single row's header and body in one zero-allocation
/// pass ([`inspect_header_and_row`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowCheck {
    /// Header did not decode or did not satisfy the caller's predicate.
    NoMatch,
    /// Header decoded and satisfied the predicate, and the full row is whole
    /// (header-only layout, fail-closed no-sample sentinel, or valid record).
    WholeMatch,
    /// Header decoded and satisfied the predicate, but the row body is torn
    /// or malformed.
    TornMatch,
}

/// Inspect row `(frame, slot)` directly from `buffer` with zero stack staging:
/// validate the 8-word header, evaluate `pred(&header)`, and — only if `pred`
/// returns `true` — verify that the remaining body words are whole without
/// allocating or re-reading the header.
///
/// Matches `read_header(table, layout, frame, slot).is_ok_and(pred)` paired
/// with `layout.words() <= HEADER_WORDS || read_record_or_no_sample(...).is_ok()`
/// on every valid, narrow, short, OOB, and torn row.
pub fn inspect_header_and_row(
    buffer: &[u8],
    layout: &RecordLayout,
    frame: usize,
    slot: usize,
    pred: impl FnOnce(&RecordHeader) -> bool,
) -> RowCheck {
    if layout.words() <= HEADER_WORDS {
        return match read_header(buffer, layout, frame, slot) {
            Ok(header) if pred(&header) => RowCheck::WholeMatch,
            _ => RowCheck::NoMatch,
        };
    }
    let Ok((bytes, _)) = row_byte_slice(buffer, layout, frame, slot) else {
        // For `9..=16` words or a short buffer that still contains the 8-word
        // header, preserve the exact distinction between `NoMatch` (header
        // didn't decode or didn't match) and `TornMatch` (header matched but
        // `row_is_whole` fails).
        return match read_header(buffer, layout, frame, slot) {
            Ok(header) if pred(&header) => RowCheck::TornMatch,
            _ => RowCheck::NoMatch,
        };
    };
    // Stage 1: decode only the 8-word (64 B) header directly from `bytes`
    // without staging a stack copy. On polling misses this touches at most the
    // first cache line of the row.
    let header = header_from_le_bytes(&bytes[..HEADER_WORDS * 8]);
    if header.check().is_err() || !pred(&header) {
        return RowCheck::NoMatch;
    }
    // Stage 2: header matched and passed `header.check()`; validate only the
    // body fields (8..15) and token vector directly from `bytes`.
    if Record::check_le_bytes_body_after_header(bytes, header.sampled)
        || (header.sampled == -1
            && header.status == 1
            && header.error == 0
            && record_bytes_is_no_sample(bytes))
    {
        RowCheck::WholeMatch
    } else {
        RowCheck::TornMatch
    }
}

/// Read one record, distinguishing the fail-closed sampler sentinel from a
/// malformed row.
///
/// `Ok(None)` means "this launch published no token": the row carries the `-1`
/// sentinel in field 4 and in its single vector slot, and every other field is
/// the running record the completion kernel writes for a sampling launch. Any
/// other shape, including a `-1` in a wider vector, is still refused by
/// [`Record::from_row_words`].
pub fn read_record_or_no_sample(
    buffer: &[u8],
    layout: &RecordLayout,
    frame: usize,
    slot: usize,
) -> Result<Option<Record>, ReadFault> {
    let (bytes, _) = row_byte_slice(buffer, layout, frame, slot)?;
    if record_bytes_is_no_sample(bytes) {
        return Ok(None);
    }
    Record::from_le_bytes(bytes)
        .map(Some)
        .map_err(ReadFault::Record)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The measured publisher record, `docs/10-inference-plan.md:252`:
    /// `1 7 54 2 -1 2 0 0 0 0 0 0 -1 53 0 1 -1 …`.
    const MEASURED: [i64; RECORD_WORDS] = [
        1, 7, 54, 2, -1, 2, 0, 0, 0, 0, 0, 0, -1, 53, 0, 1, -1, -1, -1, -1, -1, -1, -1, -1,
    ];

    /// The same cell's *own* record from the same capture: `1 7 53 0 -1 3 72 0 …` — the
    /// refused snapshot (`status 3, error 72`), which is transport-valid and must reach
    /// the state machine rather than be hidden by the reader.
    const REFUSED: [i64; RECORD_WORDS] = [
        1, 7, 53, 0, -1, 3, 72, 0, 0, 0, 0, 0, -1, 52, 0, 1, -1, -1, -1, -1, -1, -1, -1, -1,
    ];

    fn bytes_of(words: &[i64]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn one_row(words: &[i64]) -> (Vec<u8>, RecordLayout) {
        let layout = RecordLayout::from_shape(&[words.len() as u64]).unwrap();
        (bytes_of(words), layout)
    }

    fn fault_of(words: &[i64]) -> ReadFault {
        let (buf, layout) = one_row(words);
        read_record(&buf, &layout, 0, 0).unwrap_err()
    }

    /// One `16 + capacity` completion row for the capacity cases below.
    /// `tokens` is the emitted prefix; the rest of the vector is `-1`.
    fn completion_row(
        capacity: usize,
        emitted: usize,
        offered: usize,
        accepted: usize,
        width: usize,
        tokens: &[i64],
    ) -> Vec<i64> {
        assert_eq!(tokens.len(), emitted);
        assert!(emitted <= capacity);
        let mut words = vec![0i64; RECORD_FIELD_WORDS + capacity];
        words[0] = 7; // generation
        words[1] = 12; // submission sequence
        words[2] = 57; // consumed
        words[3] = 5; // generated
        words[4] = tokens.last().copied().unwrap_or(-1);
        words[5] = 1; // running
        words[8] = emitted as i64;
        words[9] = offered as i64;
        words[10] = accepted as i64;
        words[12] = -1;
        words[13] = 56; // draft cursor
        words[15] = width as i64;
        words[16..16 + emitted].copy_from_slice(tokens);
        words[16 + emitted..].fill(-1);
        words
    }

    /// The runtime stages `request_pending_token` with the `-1` fail-closed
    /// sentinel before every sampling launch. A sampler that publishes nothing
    /// (an all-zero grammar row) leaves it there, and the completion kernel
    /// copies it into an ABI-4 row as `emitted = 1`. That row means "no token
    /// published"; it must never be read as token 0, and a real sampled token 0
    /// must remain an ordinary record.
    #[test]
    fn the_fail_closed_sentinel_is_no_publication_not_token_zero() {
        let mut sentinel = [0i64; RECORD_WORDS];
        sentinel[0] = 1; // generation
        sentinel[1] = 2; // submission sequence
        sentinel[2] = 16; // consumed
        sentinel[3] = 1; // generated (the completion kernel counts the launch)
        sentinel[4] = -1; // sampled id: the non-publishing sentinel
        sentinel[5] = 1; // running
        sentinel[8] = 1; // emitted: the completion kernel records one row
        sentinel[12] = -1;
        sentinel[13] = -1;
        sentinel[15] = 1; // verification width
        sentinel[16..].fill(-1);

        assert!(record_is_no_sample(&sentinel));
        let (buf, layout) = one_row(&sentinel);
        assert_eq!(
            read_record_or_no_sample(&buf, &layout, 0, 0).unwrap(),
            None,
            "the sentinel is no publication, not a malformed record"
        );
        // The strict reader is unchanged: a deliberate `-1` token row is still
        // refused at the transport gate.
        assert!(matches!(
            fault_of(&sentinel),
            ReadFault::Record(crate::mtp::RecordFault::BadToken { at: 0, token: -1 })
        ));

        // Token 0 is a legitimate sampled id when the sampler wrote it.
        let mut zero = sentinel;
        zero[4] = 0;
        zero[16] = 0;
        assert!(!record_is_no_sample(&zero));
        let (buf, layout) = one_row(&zero);
        let record = read_record_or_no_sample(&buf, &layout, 0, 0)
            .unwrap()
            .expect("a published token 0 is an ordinary record");
        assert_eq!((record.sampled, record.vector()), (0, &[0i64][..]));

        // A wider vector carrying -1 is a malformed record, never a sentinel.
        let mut wide = sentinel;
        wide[8] = 2;
        wide[17] = -1;
        assert!(!record_is_no_sample(&wide));
        let (buf, layout) = one_row(&wide);
        assert!(read_record_or_no_sample(&buf, &layout, 0, 0).is_err());
    }

    // ---- shapes and strides ------------------------------------------

    #[test]
    fn layout_parses_the_three_declared_shapes() {
        let pkg31 = RecordLayout::from_shape(&[2, 16, 24]).unwrap();
        assert_eq!(
            (
                pkg31.frames,
                pkg31.lanes,
                pkg31.words,
                pkg31.row_bytes(),
                pkg31.table_bytes()
            ),
            (2, 16, 24, 192, 6144),
            "pkg31 declares [2, 16, 24] and 6,144 B"
        );
        let packed = RecordLayout::from_shape(&[16, 8]).unwrap();
        assert_eq!((packed.frames, packed.lanes, packed.words), (1, 16, 8));
        let single = RecordLayout::from_shape(&[24]).unwrap();
        assert_eq!((single.frames, single.lanes, single.words), (1, 1, 24));
        assert!(RecordLayout::from_shape(&[0, 16, 24]).is_none());
        assert!(RecordLayout::from_shape(&[]).is_none());
        assert!(RecordLayout::from_shape(&[2, 16, 24, 1]).is_none());
    }

    #[test]
    fn row_offsets_follow_the_declared_strides() {
        let layout = RecordLayout::from_shape(&[2, 16, 24]).unwrap();
        assert_eq!(layout.row_offset(0, 0), Some(0));
        assert_eq!(layout.row_offset(0, 1), Some(192));
        assert_eq!(layout.row_offset(1, 0), Some(16 * 192));
        assert_eq!(layout.row_offset(1, 15), Some(16 * 192 + 15 * 192));
        assert_eq!(layout.row_offset(0, 16), None, "slot past the lane count");
        assert_eq!(layout.row_offset(2, 0), None, "frame past the frame count");
    }

    #[test]
    fn an_out_of_range_pair_is_a_fault_not_row_zero() {
        let layout = RecordLayout::from_shape(&[2, 2, 24]).unwrap();
        let buf = bytes_of(&[MEASURED, MEASURED, MEASURED, MEASURED].concat());
        assert_eq!(
            read_record(&buf, &layout, 0, 2),
            Err(ReadFault::NoRow {
                frame: 0,
                slot: 2,
                frames: 2,
                lanes: 2
            })
        );
    }

    #[test]
    fn striped_slots_do_not_alias() {
        let layout = RecordLayout::from_shape(&[2, 2, 24]).unwrap();
        let mut lane1 = MEASURED;
        lane1[0] = 9; // generation
        lane1[2] = 70; // consumed
        let buf = bytes_of(&[MEASURED, lane1, MEASURED, MEASURED].concat());
        let a = read_record(&buf, &layout, 0, 0).unwrap();
        let b = read_record(&buf, &layout, 0, 1).unwrap();
        assert_eq!((a.generation, a.consumed), (1, 54));
        assert_eq!((b.generation, b.consumed), (9, 70), "slot 1 is its own row");
        let c = read_record(&buf, &layout, 1, 1).unwrap();
        assert_eq!(
            (c.generation, c.consumed),
            (1, 54),
            "frame 1 slot 1 is another row"
        );
    }

    // ---- the measured records ----------------------------------------

    #[test]
    fn the_measured_publisher_record_parses() {
        let (buf, layout) = one_row(&MEASURED);
        let rec = read_record(&buf, &layout, 0, 0).unwrap();
        assert_eq!(rec.generation, 1);
        assert_eq!(rec.sequence, 7, "word 1 is the submission sequence");
        assert_eq!((rec.consumed, rec.generated), (54, 2));
        assert_eq!(rec.sampled, -1);
        assert_eq!(
            rec.status, 2,
            "word 5 is the status, and this row is finished"
        );
        assert_eq!(rec.error, 0);
        assert_eq!(rec.emitted, 0, "no vector: fields 16..24 are all -1");
        assert_eq!((rec.offered, rec.accepted, rec.copy_mask), (0, 0, 0));
        assert_eq!(rec.draft_cursor, 53, "max(consumed - lag, 0) with lag 1");
        assert_eq!(rec.width, 1);
        assert!(rec.vector().is_empty(), "no vector: words 16..24 are -1");

        let header = read_header(&buf, &layout, 0, 0).unwrap();
        assert_eq!(
            (
                header.generation,
                header.sequence,
                header.consumed,
                header.generated,
                header.sampled,
                header.status,
                header.error,
                header.reserved
            ),
            (1, 7, 54, 2, -1, 2, 0, 0)
        );
        assert!(header.finished());
        assert_eq!(
            (
                header.generation,
                header.sequence,
                header.consumed,
                header.generated,
                header.sampled,
                header.status,
                header.error
            ),
            (
                rec.generation,
                rec.sequence,
                rec.consumed,
                rec.generated,
                rec.sampled,
                rec.status,
                rec.error
            ),
            "the eight-word and 24-word paths agree on the header"
        );
    }

    #[test]
    fn the_measured_refusal_is_transport_valid() {
        // status 3 / error 72 is a *device* refusal: the reader must hand it on, and
        // `docs/55` §4's state machine is what refuses to advance on it.
        let (buf, layout) = one_row(&REFUSED);
        let rec = read_record(&buf, &layout, 0, 0).unwrap();
        assert_eq!((rec.status, rec.error), (3, 72));
        assert_eq!(rec.draft_cursor, 52);
        assert!(!read_header(&buf, &layout, 0, 0).unwrap().finished());
    }

    /// A speculative row: the fields the runtime does not read today.
    ///
    /// These are the values `fixtures/mtp-catalog-and-rounds.json` scripts for its
    /// second round — graph `speculative1x3`, drafts `[21, 22]` accepted, sample 23 —
    /// as the device oracle emits them (`docs/55` §3.3/§4): generation 7, prompt 53,
    /// consumed 57, generated 5, emitted 3, offered 2, accepted 2, cursor 56, width 3.
    /// The sequence is not scripted by the fixture, so it is arbitrary here; the copy
    /// mask is 0 because the oracle stages no copies (a `docs/55` §9 non-goal).
    #[test]
    fn a_speculative_row_reads_fields_8_to_15() {
        let words: [i64; RECORD_WORDS] = [
            7, 12, 57, 5, 23, 1, 0, 0, // header: running, 5 generated
            3, 2, 2, 0, -1, 56, 0,
            3, // emitted, offered, accepted, copy, rsvd, cursor, rsvd, width
            21, 22, 23, -1, -1, -1, -1, -1,
        ];
        let (buf, layout) = one_row(&words);
        let rec = read_record(&buf, &layout, 0, 0).unwrap();
        assert_eq!(
            (rec.consumed, rec.generated),
            (57, 5),
            "the fixture's round 2"
        );
        assert_eq!(rec.emitted, 3);
        assert_eq!(rec.offered, 2);
        assert_eq!(rec.accepted, 2, "both drafts accepted, not clipped");
        assert_eq!(rec.copy_mask, 0, "the oracle stages no copies");
        assert_eq!(rec.draft_cursor, 56, "max(consumed - lag, 0) with lag 1");
        assert_eq!(rec.width, 3, "graph speculative1x3");
        assert_eq!(rec.vector(), &[21, 22, 23]);
        assert_eq!(rec.sampled, 23, "field 4 mirrors the last vector token");
    }

    /// ABI-6 sizes a completion row from the package's own
    /// `completion_token_capacity`: `16 + T` words, `T` in `1..=128`. The same
    /// reader must return the whole emitted vector for every depth, with no
    /// fixed 24-word stride and no read into the next lane.
    #[test]
    fn tables_read_the_declared_capacity_for_t1_t5_and_t8() {
        for (capacity, emitted, offered, accepted, width, tokens) in [
            (1usize, 1usize, 0usize, 0usize, 1usize, vec![42i64]),
            (5, 5, 4, 3, 5, vec![818, 5279, 529, 13, 77]),
            (8, 8, 7, 4, 8, vec![20, 21, 22, 23, 24, 25, 26, 27]),
        ] {
            let words = completion_row(capacity, emitted, offered, accepted, width, &tokens);
            assert_eq!(words.len(), 16 + capacity);
            assert_eq!(
                Record::from_row_words(&words).unwrap().vector(),
                &tokens[..],
                "the fixture itself is a transport-valid T={capacity} record"
            );

            let layout = RecordLayout::from_shape(&[2, 2, (16 + capacity) as u64]).unwrap();
            assert_eq!(layout.token_capacity(), Some(capacity));
            let mut table = vec![0u8; layout.table_bytes()];
            let at = layout.row_offset(1, 1).unwrap();
            table[at..at + words.len() * 8].copy_from_slice(&bytes_of(&words));

            let record = read_record(&table, &layout, 1, 1).unwrap();
            assert_eq!(
                (
                    record.emitted,
                    record.offered,
                    record.accepted,
                    record.width
                ),
                (emitted, offered, accepted, width),
                "T={capacity}"
            );
            assert_eq!(record.vector(), &tokens[..], "T={capacity}");
            assert_eq!(
                record.sampled,
                tokens[emitted - 1],
                "field 4 is the last emitted id (T={capacity})"
            );
            let header = read_header(&table, &layout, 1, 1).unwrap();
            assert_eq!(
                (header.generation, header.consumed, header.status),
                (7, 57, 1)
            );
        }
    }

    #[test]
    fn a_round_wider_than_the_declared_capacity_is_refused() {
        // A `T = 1` row has one token slot; field 15 may not claim a wider
        // verification round, because the six slots it would need do not exist.
        let mut words = completion_row(1, 1, 0, 0, 1, &[42]);
        words[15] = 2;
        assert_eq!(
            Record::from_row_words(&words),
            Err(RecordFault::WidthExceedsCapacity {
                width: 2,
                capacity: 1
            })
        );
        let (buf, layout) = one_row(&words);
        assert_eq!(
            read_record(&buf, &layout, 0, 0),
            Err(ReadFault::Record(RecordFault::WidthExceedsCapacity {
                width: 2,
                capacity: 1
            }))
        );
    }

    #[test]
    fn the_fail_closed_sentinel_also_reads_on_a_shallow_row() {
        // The sampler's non-publishing row has one emitted slot and a `-1`
        // pending token. On a T=5 table that is words 16..21 all `-1`, not a
        // zero-filled eight-word vector.
        let words = completion_row(5, 1, 0, 0, 1, &[-1]);
        assert!(record_is_no_sample(&words));
        let (buf, layout) = one_row(&words);
        assert_eq!(read_record_or_no_sample(&buf, &layout, 0, 0).unwrap(), None);
    }

    /// T=8 is the ABI-4 layout and must keep exactly the meaning it had: the
    /// same 24 words decode to the same typed record as the strict
    /// constructor, with the vector at words 16..24.
    #[test]
    fn the_t8_row_reads_the_same_words_as_the_abi4_constructor() {
        let (buf, layout) = one_row(&MEASURED);
        let read = read_record(&buf, &layout, 0, 0).unwrap();
        let strict = Record::from_words(&MEASURED).unwrap();
        assert_eq!(read, strict);
        assert_eq!(read.tokens, MEASURED[16..24]);
        let (buf, layout) = one_row(&REFUSED);
        assert_eq!(
            read_record(&buf, &layout, 0, 0).unwrap(),
            Record::from_words(&REFUSED).unwrap()
        );
    }

    // ---- the byte layer's own refusals -------------------------------

    #[test]
    fn a_narrow_row_cannot_be_read_wide() {
        // The reference-packed layout: eight words per lane. The record read must
        // refuse instead of consuming the next lane's header as this lane's fields.
        let layout = RecordLayout::from_shape(&[2, 8]).unwrap();
        let mut buf = bytes_of(&[1, 7, 54, 2, -1, 2, 0, 0]);
        // Lane 1 is a *plausible* record: a reader that crossed the boundary would
        // return generation 1, consumed 54, status 2 ... and look correct.
        buf.extend(bytes_of(&[1, 7, 60, 8, 99, 2, 0, 0]));
        assert_eq!(
            read_record(&buf, &layout, 0, 0),
            Err(ReadFault::NarrowRow {
                words: 8,
                need: MIN_RECORD_WORDS
            })
        );
        // The eight-word path reads the same bytes and is fine.
        let h = read_header(&buf, &layout, 0, 1).unwrap();
        assert_eq!((h.consumed, h.generated, h.sampled), (60, 8, 99));
    }

    #[test]
    fn a_short_buffer_is_a_fault_not_a_zero_record() {
        let layout = RecordLayout::from_shape(&[1, 1, 24]).unwrap();
        let buf = bytes_of(&MEASURED);
        let cut = &buf[..buf.len() - 8];
        assert_eq!(
            read_record(cut, &layout, 0, 0),
            Err(ReadFault::ShortBuffer {
                have: 184,
                need: 192
            })
        );
        // The header still reads: its eight words are inside the copy.
        assert_eq!(read_header(cut, &layout, 0, 0).unwrap().status, 2);
        // Four words are not a header.
        assert_eq!(
            read_header(&buf[..32], &layout, 0, 0),
            Err(ReadFault::ShortBuffer { have: 32, need: 64 })
        );
        assert!(matches!(
            read_header(&buf, &RecordLayout::from_shape(&[4]).unwrap(), 0, 0),
            Err(ReadFault::NarrowRow { words: 4, need: 8 })
        ));
    }

    #[test]
    fn a_row_with_no_token_slot_is_narrow_not_a_record() {
        // `16 + T` needs at least one token slot, so a 16-word declaration is
        // not an ABI-6 row with `T = 0`; it is a header (and fields 8..15) with
        // no place for an emitted id. The eight-word header remains readable.
        let words = MEASURED[..16].to_vec();
        let (buf, layout) = one_row(&words);
        assert_eq!(layout.words(), 16);
        assert_eq!(layout.token_capacity(), None);
        assert_eq!(
            read_record(&buf, &layout, 0, 0),
            Err(ReadFault::NarrowRow {
                words: 16,
                need: MIN_RECORD_WORDS
            })
        );
        assert_eq!(read_header(&buf, &layout, 0, 0).unwrap().status, 2);
        assert_eq!(
            Record::from_row_words(&words),
            Err(RecordFault::WrongWordCount(16))
        );
        assert_eq!(
            Record::from_words(&words),
            Err(RecordFault::WrongWordCount(16))
        );
    }

    #[test]
    fn absurd_declared_shapes_do_not_wrap() {
        // A declared shape is untrusted input. A table whose byte size overflows
        // `usize` is not a layout, because every later stride would be arithmetic on
        // a wrapped number.
        assert!(RecordLayout::from_shape(&[u64::MAX, 2, 24]).is_none());
        assert!(RecordLayout::from_shape(&[1, u64::MAX, 24]).is_none());
        assert!(RecordLayout::from_shape(&[1, 1, u64::MAX]).is_none());
        let ok = RecordLayout::from_shape(&[2, 16, 24]).unwrap();
        assert_eq!(
            (ok.frames(), ok.lanes(), ok.words(), ok.table_bytes()),
            (2, 16, 24, 6144)
        );
    }

    #[test]
    fn field_11_copy_mask_is_bounded_by_its_32_bit_word() {
        // Truncating the int64 word to u32 would turn `1 << 32` into "no bits" and
        // accept a mask that names a draft far past the offered count.
        let mut w = MEASURED;
        w[11] = 1 << 32;
        assert_eq!(
            fault_of(&w),
            ReadFault::Record(RecordFault::CopyMaskOutOfRange(1 << 32))
        );
        w[11] = -1;
        assert_eq!(
            fault_of(&w),
            ReadFault::Record(RecordFault::CopyMaskOutOfRange(-1))
        );
    }

    #[test]
    fn wide_abi6_tables_roundtrip_and_validate_capacity_for_t16_to_t128() {
        for capacity in [16usize, 32, 64, 128] {
            let emitted = capacity;
            let offered = capacity - 1;
            let accepted = offered;
            let tokens: Vec<i64> = (1000..1000 + capacity as i64).collect();
            let words = completion_row(capacity, emitted, offered, accepted, capacity, &tokens);
            assert_eq!(words.len(), 16 + capacity);
            let direct = Record::from_row_words(&words).unwrap();
            assert_eq!(direct.vector(), &tokens[..]);

            let layout = RecordLayout::from_shape(&[2, 2, (16 + capacity) as u64]).unwrap();
            assert_eq!(layout.token_capacity(), Some(capacity));
            let mut table = vec![0u8; layout.table_bytes()];
            let at = layout.row_offset(1, 1).unwrap();
            table[at..at + words.len() * 8].copy_from_slice(&bytes_of(&words));

            let record = read_record(&table, &layout, 1, 1).unwrap();
            assert_eq!(record, direct);
            assert_eq!(record.width, capacity);
            assert_eq!(record.vector(), &tokens[..]);
            assert_eq!(record.sampled, tokens[emitted - 1]);

            // A round wider than the declared capacity is refused.
            if capacity < crate::mtp::MAX_RECORD_TOKENS {
                let mut too_wide = words.clone();
                too_wide[15] = (capacity + 1) as i64;
                assert_eq!(
                    Record::from_row_words(&too_wide),
                    Err(RecordFault::WidthExceedsCapacity {
                        width: capacity + 1,
                        capacity,
                    })
                );
            }
        }

        // Width 129 is refused as BadWidth(129) even on a 144-word row.
        let mut over = completion_row(128, 1, 0, 0, 128, &[42]);
        over[15] = 129;
        assert_eq!(
            Record::from_row_words(&over),
            Err(RecordFault::BadWidth(129))
        );
        let (buf, layout) = one_row(&over);
        assert_eq!(
            read_record(&buf, &layout, 0, 0),
            Err(ReadFault::Record(RecordFault::BadWidth(129)))
        );

        // Non-publishing sentinel also works on wide ABI-6 rows.
        let wide_sentinel = completion_row(64, 1, 0, 0, 1, &[-1]);
        assert!(record_is_no_sample(&wide_sentinel));
        let (buf, layout) = one_row(&wide_sentinel);
        assert_eq!(read_record_or_no_sample(&buf, &layout, 0, 0).unwrap(), None);
    }

    #[test]
    fn declared_words_above_max_read_the_first_max_record_words() {
        let mut words_32 = MEASURED.to_vec();
        words_32.extend_from_slice(&[0xBEEF, 1, 2, 3, 4, 5, 6, 7]);
        let (buf_32, layout_32) = one_row(&words_32);
        assert_eq!(layout_32.words, 32);
        assert_eq!(
            read_record(&buf_32, &layout_32, 0, 0),
            Err(ReadFault::Record(RecordFault::VectorNotPadded)),
            "32-word rows are read completely, not truncated at 24"
        );

        let mut words = completion_row(crate::mtp::MAX_RECORD_TOKENS, 0, 0, 0, 1, &[]);
        words.extend_from_slice(&[0xBEEF, 1, 2, 3, 4, 5, 6, 7]);
        let (buf, layout) = one_row(&words);
        assert_eq!(layout.words, MAX_RECORD_WORDS + 8);
        assert_eq!(layout.token_capacity(), Some(crate::mtp::MAX_RECORD_TOKENS));
        let rec = read_record(&buf, &layout, 0, 0).unwrap();
        assert_eq!((rec.generation, rec.consumed), (7, 57));
    }

    #[test]
    fn words_are_little_endian() {
        // Byte-swap the status word (word 5, a measured 2). An LE reader decodes the
        // big-endian bytes as 2^57 and refuses them on the status bound; a BE reader
        // would decode 2 and parse the row as finished — so this pins the endianness.
        let mut buf = bytes_of(&MEASURED);
        buf[40..48].copy_from_slice(&2i64.to_be_bytes());
        let (_, layout) = one_row(&MEASURED);
        assert_eq!(
            read_record(&buf, &layout, 0, 0),
            Err(ReadFault::Record(RecordFault::BadStatus(2i64 << 56)))
        );
        // The same word, little-endian, is the unfinished/running status it really is.
        let mut ok = bytes_of(&MEASURED);
        ok[40..48].copy_from_slice(&1i64.to_le_bytes());
        assert_eq!(read_record(&ok, &layout, 0, 0).unwrap().status, 1);
    }

    // ---- fields 8..15, one bound each, through the bytes --------------

    #[test]
    fn field_8_emitted_is_bounded_by_width() {
        let mut w = MEASURED;
        w[8] = 2; // emitted 2 with width 1
        assert_eq!(fault_of(&w), ReadFault::Record(RecordFault::BadEmitted(2)));
        w[8] = 9; // above any width
        assert_eq!(fault_of(&w), ReadFault::Record(RecordFault::BadEmitted(9)));
    }

    #[test]
    fn field_9_offered_is_bounded_by_width_minus_one() {
        let mut w = MEASURED;
        w[9] = 1; // width 1 offers no drafts
        assert_eq!(fault_of(&w), ReadFault::Record(RecordFault::BadOffered(1)));
        w[9] = -1;
        assert_eq!(fault_of(&w), ReadFault::Record(RecordFault::BadOffered(-1)));
    }

    #[test]
    fn field_10_accepted_is_bounded_by_offered_and_emitted() {
        let mut w = MEASURED;
        w[10] = 1; // accepted 1 with nothing offered
        assert_eq!(fault_of(&w), ReadFault::Record(RecordFault::BadAccepted(1)));
    }

    #[test]
    fn field_11_copy_mask_names_only_offered_drafts() {
        let mut w = MEASURED;
        w[11] = 1; // bit 0 set with offered 0
        assert_eq!(fault_of(&w), ReadFault::Record(RecordFault::BadCopyMask(1)));
        // With one draft offered, bit 0 is legal and bit 1 is not.
        let mut ok = MEASURED;
        ok[15] = 2;
        ok[9] = 1;
        ok[11] = 1;
        let (buf, layout) = one_row(&ok);
        assert_eq!(read_record(&buf, &layout, 0, 0).unwrap().copy_mask, 1);
        ok[11] = 0b10;
        assert_eq!(
            fault_of(&ok),
            ReadFault::Record(RecordFault::BadCopyMask(0b10))
        );
    }

    #[test]
    fn field_12_reserved_must_be_minus_one() {
        let mut w = MEASURED;
        w[12] = 0;
        assert_eq!(
            fault_of(&w),
            ReadFault::Record(RecordFault::ReservedNotMinusOne(0))
        );
    }

    #[test]
    fn field_13_cursor_is_minus_one_or_a_committed_length() {
        let mut w = MEASURED;
        w[13] = -2;
        assert_eq!(
            fault_of(&w),
            ReadFault::Record(RecordFault::BadDraftCursor(-2))
        );
        w[13] = -1; // a package without a draft cache
        let (buf, layout) = one_row(&w);
        assert_eq!(read_record(&buf, &layout, 0, 0).unwrap().draft_cursor, -1);
    }

    #[test]
    fn field_14_reserved_must_be_zero() {
        let mut w = MEASURED;
        w[14] = 1;
        assert_eq!(
            fault_of(&w),
            ReadFault::Record(RecordFault::ReservedNotZero(14, 1))
        );
    }

    #[test]
    fn field_15_width_is_one_to_capacity_and_max_record_tokens() {
        for bad in [0i64, 129, -1] {
            let mut w = MEASURED;
            w[15] = bad;
            assert_eq!(fault_of(&w), ReadFault::Record(RecordFault::BadWidth(bad)));
        }
        let mut w = MEASURED;
        w[15] = 9;
        assert_eq!(
            fault_of(&w),
            ReadFault::Record(RecordFault::WidthExceedsCapacity {
                width: 9,
                capacity: 8,
            })
        );
    }

    #[test]
    fn the_vector_must_be_padded_and_mirrored_by_field_4() {
        let mut w = MEASURED;
        w[16] = 5; // padding must stay -1
        assert_eq!(
            fault_of(&w),
            ReadFault::Record(RecordFault::VectorNotPadded)
        );
        let mut w = MEASURED;
        w[4] = 12345; // field 4 must be the last vector token or -1
        assert_eq!(
            fault_of(&w),
            ReadFault::Record(RecordFault::SampledNotLastVector)
        );
    }

    #[test]
    fn a_header_is_checked_by_the_same_rules() {
        let mut w = MEASURED;
        w[5] = 4; // status outside 0..=3
        let (buf, layout) = one_row(&w);
        assert_eq!(
            read_header(&buf, &layout, 0, 0),
            Err(ReadFault::Record(RecordFault::BadStatus(4)))
        );
        let mut w = MEASURED;
        w[7] = 1;
        let (buf, layout) = one_row(&w);
        assert_eq!(
            read_header(&buf, &layout, 0, 0),
            Err(ReadFault::Record(RecordFault::ReservedNotZero(7, 1)))
        );
        let mut w = MEASURED;
        w[0] = 0;
        let (buf, layout) = one_row(&w);
        assert_eq!(
            read_header(&buf, &layout, 0, 0),
            Err(ReadFault::Record(RecordFault::BadGeneration(0)))
        );
    }

    // ---- state-transfer validation (`helios/src/scheduler.rs:2381-2397`) ----

    fn transfer_header(
        generation: i64,
        sequence: i64,
        consumed: i64,
        generated: i64,
        sampled: i64,
        status: i64,
    ) -> RecordHeader {
        RecordHeader {
            generation,
            sequence,
            consumed,
            generated,
            sampled,
            status,
            error: 0,
            reserved: 0,
        }
    }

    /// The measured publisher record from `MEASURED` (docs/10:252):
    /// `gen=1 seq=7 consumed=54 generated=2 sampled=-1 status=2`, with the
    /// status-3 refusal word cleared. This is the real status-2 row the
    /// predicate must accept.
    fn accepted_transfer() -> RecordHeader {
        transfer_header(1, 7, 54, 2, -1, 2)
    }

    fn transfer_facts() -> StateTransferFacts {
        StateTransferFacts {
            generation: 1,
            sequence: 7,
            consumed: 54,
            generated: 2,
        }
    }

    #[test]
    fn state_transfer_refuses_a_consumed_endpoint_that_prefills_elsewhere() {
        // Issue #402 row 27: status 2 with consumed != prefix_len passes today, and
        // the suffix then prefills at the wrong position.
        let row = transfer_header(1, 7, 128, 2, -1, 2);
        let facts = StateTransferFacts {
            consumed: 160,
            ..transfer_facts()
        };
        assert_eq!(
            row.validate_state_transfer(facts),
            Err(StateTransferFault::Consumed {
                recorded: 128,
                expected: 160,
            })
        );
    }

    #[test]
    fn state_transfer_accepts_the_official_row() {
        assert_eq!(
            accepted_transfer().validate_state_transfer(transfer_facts()),
            Ok(())
        );
        // Status 1 (running) is accepted on the same attribution and counters.
        let running = transfer_header(1, 7, 54, 2, -1, 1);
        assert_eq!(running.validate_state_transfer(transfer_facts()), Ok(()));
    }

    #[test]
    fn state_transfer_refuses_inactive_and_accepts_device_failure() {
        let inactive = transfer_header(1, 7, 128, 9, 12, 0);
        assert_eq!(
            inactive.validate_state_transfer(transfer_facts()),
            Err(StateTransferFault::Inactive { status: 0 })
        );
        // Status 3 is the device's own failure: counters and the sampled id are not
        // this step's to referee, so the status-3 path receives the row untouched.
        // Its generation/sequence must still be this step's: the official
        // predicate checks attribution before the status-3 exception.
        let failed = transfer_header(1, 7, 128, 9, 12, 3);
        assert_eq!(failed.validate_state_transfer(transfer_facts()), Ok(()));
    }

    #[test]
    fn state_transfer_names_the_mismatched_attribution_field() {
        let mut row = accepted_transfer();
        row.generation = 7;
        assert_eq!(
            row.validate_state_transfer(transfer_facts()),
            Err(StateTransferFault::Generation {
                recorded: 7,
                expected: 1,
            })
        );

        let mut row = accepted_transfer();
        row.sequence = 9;
        assert_eq!(
            row.validate_state_transfer(transfer_facts()),
            Err(StateTransferFault::Sequence {
                recorded: 9,
                expected: 7,
            })
        );

        let mut row = accepted_transfer();
        row.generated = 5;
        assert_eq!(
            row.validate_state_transfer(transfer_facts()),
            Err(StateTransferFault::Generated {
                recorded: 5,
                expected: 2,
            })
        );

        let mut row = accepted_transfer();
        row.sampled = 12;
        assert_eq!(
            row.validate_state_transfer(transfer_facts()),
            Err(StateTransferFault::Sampled { recorded: 12 })
        );
    }

    #[test]
    fn state_transfer_fault_display_names_field_and_values() {
        let line = StateTransferFault::Consumed {
            recorded: 128,
            expected: 160,
        }
        .to_string();
        assert_eq!(
            line,
            "state-transfer completion consumed 128 != expected 160"
        );
        let line = StateTransferFault::Sampled { recorded: 12 }.to_string();
        assert!(line.contains("sampled 12"), "{line}");
    }

    #[test]
    fn zero_alloc_row_validation_and_read_into_match_allocating_readers() {
        // Test ABI-4 (24 words) and ABI-6 (48 words) valid rows, no-sample
        // sentinel, header-only (8 words), narrow (12 words), short buffer,
        // OOB slot, and torn/malformed rows.
        for capacity in [8usize, 32] {
            let layout =
                RecordLayout::from_shape(&[2, 4, (RECORD_FIELD_WORDS + capacity) as u64]).unwrap();
            let mut buf = vec![0u8; layout.table_bytes()];
            let tokens = [42i64, 99, 1001];
            let valid = completion_row(capacity, 3, 2, 2, 4, &tokens);
            let at = layout.row_offset(1, 2).unwrap();
            buf[at..at + valid.len() * 8].copy_from_slice(&bytes_of(&valid));

            // 1. Valid row: check_record_or_no_sample, read_record_into, and
            // inspect_header_and_row all match allocating readers.
            assert_eq!(check_record_or_no_sample(&buf, &layout, 1, 2), Ok(()));
            let expected = read_record(&buf, &layout, 1, 2).unwrap();
            let mut reused = Record::with_token_capacity(capacity);
            read_record_into(&buf, &layout, 1, 2, &mut reused).unwrap();
            assert_eq!(reused, expected);
            assert_eq!(
                inspect_header_and_row(&buf, &layout, 1, 2, |h| h.generation == 7
                    && h.sequence == 12),
                RowCheck::WholeMatch
            );
            assert_eq!(
                inspect_header_and_row(&buf, &layout, 1, 2, |h| h.generation == 8),
                RowCheck::NoMatch
            );

            // 2. Fail-closed no-sample sentinel row.
            let mut sentinel = vec![0i64; RECORD_FIELD_WORDS + capacity];
            sentinel[0] = 7;
            sentinel[1] = 13;
            sentinel[2] = 16;
            sentinel[3] = 1;
            sentinel[4] = -1;
            sentinel[5] = 1;
            sentinel[8] = 1;
            sentinel[12] = -1;
            sentinel[13] = -1;
            sentinel[15] = 1;
            sentinel[16..].fill(-1);
            let at_s = layout.row_offset(0, 1).unwrap();
            buf[at_s..at_s + sentinel.len() * 8].copy_from_slice(&bytes_of(&sentinel));
            assert_eq!(check_record_or_no_sample(&buf, &layout, 0, 1), Ok(()));
            assert_eq!(
                inspect_header_and_row(&buf, &layout, 0, 1, |h| h.generation == 7),
                RowCheck::WholeMatch
            );

            // 3. Torn body: valid header matching pred, invalid reserved word 12.
            let mut torn = valid.clone();
            torn[12] = 0;
            let at_t = layout.row_offset(1, 3).unwrap();
            buf[at_t..at_t + torn.len() * 8].copy_from_slice(&bytes_of(&torn));
            assert_eq!(
                check_record_or_no_sample(&buf, &layout, 1, 3),
                read_record_or_no_sample(&buf, &layout, 1, 3).map(|_| ())
            );
            assert_eq!(
                read_record_into(&buf, &layout, 1, 3, &mut reused),
                read_record(&buf, &layout, 1, 3).map(|_| ())
            );
            assert_eq!(
                inspect_header_and_row(&buf, &layout, 1, 3, |h| h.generation == 7),
                RowCheck::TornMatch
            );
            assert_eq!(
                inspect_header_and_row(&buf, &layout, 1, 3, |h| h.generation == 99),
                RowCheck::NoMatch
            );
        }

        // 4. Header-only (8 words) vs narrow (12 words) vs short buffer.
        let hdr_only = RecordLayout::from_shape(&[1, 1, 8]).unwrap();
        let hdr_bytes = bytes_of(&MEASURED[..8]);
        assert_eq!(
            inspect_header_and_row(&hdr_bytes, &hdr_only, 0, 0, |h| h.generation == 1),
            RowCheck::WholeMatch
        );
        let narrow = RecordLayout::from_shape(&[1, 1, 12]).unwrap();
        let narrow_bytes = bytes_of(&MEASURED[..12]);
        assert_eq!(
            inspect_header_and_row(&narrow_bytes, &narrow, 0, 0, |h| h.generation == 1),
            RowCheck::TornMatch
        );
        assert_eq!(
            inspect_header_and_row(&narrow_bytes, &narrow, 0, 0, |h| h.generation == 9),
            RowCheck::NoMatch
        );
    }

    #[test]
    fn bulk_le_decode_handles_unaligned_slices_and_wide_rows() {
        for capacity in [8usize, 32, 128] {
            let row = completion_row(capacity, 4, 3, 3, 6, &[11, 22, 33, 44]);
            let raw = bytes_of(&row);
            // Prepend 3 padding bytes so the row slice starts at an odd,
            // 1-byte-aligned address, exercising unaligned bulk LE copies.
            let mut unaligned = vec![0xAAu8; 3 + raw.len()];
            unaligned[3..].copy_from_slice(&raw);
            let slice = &unaligned[3..];
            let layout = RecordLayout::from_shape(&[1, 1, row.len() as u64]).unwrap();

            let hdr = read_header(slice, &layout, 0, 0).unwrap();
            assert_eq!((hdr.generation, hdr.sequence, hdr.sampled), (7, 12, 44));

            let rec = read_record(slice, &layout, 0, 0).unwrap();
            let mut reused = Record::with_token_capacity(capacity);
            read_record_into(slice, &layout, 0, 0, &mut reused).unwrap();
            assert_eq!(reused, rec);
            assert_eq!(
                inspect_header_and_row(slice, &layout, 0, 0, |h| h.sequence == 12),
                RowCheck::WholeMatch
            );
            assert_eq!(
                inspect_header_and_row(slice, &layout, 0, 0, |h| h.sequence == 999),
                RowCheck::NoMatch
            );
        }
    }

    #[test]
    fn maintenance_refusals_decode_legacy_bases_and_every_low_byte_subcode() {
        assert_eq!(MaintenanceRefusal::decode(0), None);
        assert_eq!(format_record_error(0), "err=0");

        // Legacy v0.3.0 words: 64 + subcode (docs/27, docs/28).
        let invalid = MaintenanceRefusal::decode(72).unwrap();
        assert_eq!(
            (invalid.raw, invalid.base, invalid.subcode, invalid.name),
            (72, 64, 8, "invalid_command")
        );
        assert_eq!(invalid.describe(), "base=64 subcode=8 (invalid_command)");
        assert_eq!(
            invalid.to_string(),
            "err=72 (base=64 subcode=8 (invalid_command))"
        );
        let consumed = MaintenanceRefusal::decode(73).unwrap();
        assert_eq!(
            (consumed.base, consumed.subcode, consumed.name),
            (64, 9, "expected_consumed_mismatch")
        );
        let spec = MaintenanceRefusal::decode(6).unwrap();
        assert_eq!(
            (spec.base, spec.subcode, spec.name),
            (0, 6, "invalid_speculation")
        );
        let injected = MaintenanceRefusal::decode(258).unwrap();
        assert_eq!(
            (injected.base, injected.subcode, injected.name),
            (256, 2, "injection_row")
        );

        // Export 2 high-byte bases keep the low byte as the refusal sub-code;
        // unknown low bytes are still decoded and logged, never rejected.
        for subcode in 0u8..=255 {
            let raw = 0x0300 | i64::from(subcode);
            let decoded = MaintenanceRefusal::decode(raw).unwrap();
            assert_eq!(decoded.raw, raw);
            assert_eq!(decoded.base, 0x0300);
            assert_eq!(decoded.subcode, subcode);
            assert!(decoded
                .to_string()
                .starts_with(&format!("err={raw} (base=768 subcode={subcode}")));
        }
        assert_eq!(
            MaintenanceRefusal::decode(0x0300 | 8).unwrap().name,
            "invalid_command"
        );
        assert_eq!(
            MaintenanceRefusal::decode(0x0300 | 9).unwrap().name,
            "expected_consumed_mismatch"
        );
        assert_eq!(
            MaintenanceRefusal::decode(0x0300 | 6).unwrap().name,
            "invalid_speculation"
        );
        assert_eq!(
            MaintenanceRefusal::decode(0x0300 | 200).unwrap().name,
            "unclassified"
        );
    }

    #[test]
    fn record_header_exposes_decoded_error_detail_without_changing_the_raw_word() {
        let mut header = transfer_header(1, 7, 54, 2, -1, 3);
        header.error = 73;
        assert_eq!(
            header.error_detail(),
            "err=73 (base=64 subcode=9 (expected_consumed_mismatch))"
        );
        assert_eq!(header.maintenance_refusal().unwrap().raw, 73);
        header.error = 0;
        assert_eq!(header.error_detail(), "err=0");
        assert!(header.maintenance_refusal().is_none());
    }
}
