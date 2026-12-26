//! Speculative (MTP) round state machine — the pure model behind `docs/55`.
//!
//! This module is a design artifact for wave-2 speculative decoding
//! (`docs/55-mtp-speculative-decoding-design.md`). It contains no CUDA, no
//! session and no server wiring: only the per-lane state transaction a runtime
//! must perform around one `speculative{B}x{W}` launch, and the ABI-4
//! completion-record contract that drives it. The sources it encodes are:
//!
//! - `helios/manifest.md` (upstream, ABI 4): the 24-field completion record
//!   with its eight-word header, its reserved fields and its transport
//!   invariants;
//! - `helios/model-contract.md` (upstream): `SPECULATIVE` as one complete
//!   captured operation with extents B/D/W/P, the single length source, the
//!   per-lane cap `min(D + 1, W)` and the completion cursor
//!   `max(consumed - lag, 0)`;
//! - `docs/mtp-design.md` (upstream): "a speculative round is a state
//!   transaction" — draft, verify, accept, commit with EOS/budget clipping,
//!   the terminal token remaining pending, and no transition at the limit;
//! - the reference capture `fixtures/frame-request-mtp.log.gz` against
//!   `fixtures/gb202-manifest.bin`: the staged shape of a real round
//!   (`query_lengths = W`, seven `copy_*` proposal slots, W rows of PLE
//!   weights and scales), plus the package's 19 declared speculative graphs in
//!   `fixtures/mtp-catalog-and-rounds.json`.
//!
//! Ember's current `--mtp`/`--spec-steps` path (`infer.rs`) replays a captured
//! speculative frame: it stages the mailbox rows, launches, and prints the
//! record's counters. It has no proposal stream, no acceptance, no rollback and
//! no publication rule — that is the scaffolding this module replaces in the
//! integration slices of `docs/55`. Nothing here claims a speedup.
//!
//! The device side is modelled by [`device_round`], an oracle that emits
//! records by the same rules. A GPU slice can diff real completion records
//! against this oracle; the host side ([`commit_round`]) is what turns a
//! record into published text and lane state.

pub mod abi4;
pub mod metrics;
pub mod round;
pub mod tree_composer;

/// A captured speculative graph's four declared extents
/// (`helios/model-contract.md`, "Complete speculative generation").
///
/// Two package graph-name forms are accepted: `speculative{B}x{W}[p{P}]` and
/// `packed-speculative{B}x{W}-drafts{D}-tokens{P}`.
///
/// The rectangular form carries only `B` and `W`: `speculative4x4` is
/// B = 4, W = 4, so P = B * W = 16, and it defaults to `D = W - 1`. An
/// optional `p{P}` suffix names the physical target-row capacity explicitly;
/// without it `P = B * W`, which is what [`SpecGraph::from_name`] builds.
/// The packed form names all four extents (`D` and `P` included) because a
/// packed program may draw fewer than `W - 1` drafts or reserve fewer than
/// `B * W` rows. A name alone never proves `D`: a runtime that wants to be
/// exact reads the descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpecGraph {
    /// Captured request rows.
    pub batch: usize,
    /// Actual proposal draws the captured program performs.
    pub drafts: usize,
    /// Per-request target capacity, **including the pending token**.
    pub width: usize,
    /// Aggregate target rows over the whole batch.
    pub packed: usize,
}

impl SpecGraph {
    /// Parse `speculative{B}x{W}[p{P}]` into the rectangular default
    /// `D = W - 1`, `P = B * W`, or `packed-speculative{B}x{W}-drafts{D}-tokens{P}`
    /// with every extent named. Widths live in `1..=128` per ABI 6; `D <= W`
    /// and `B <= P <= B * W` (the bounds are checked, never assumed). The
    /// reference catalog (`fixtures/mtp-catalog-and-rounds.json`) tops out at
    /// `speculative1x6` (five drafts — the checkpoint default) and at
    /// `P = 16` rows.
    pub fn from_name(name: &str) -> Option<Self> {
        if let Some(rest) = name.strip_prefix("packed-speculative") {
            let (b, rest) = rest.split_once('x')?;
            let (w, rest) = rest.split_once("-drafts")?;
            let (d, p) = rest.split_once("-tokens")?;
            let batch = b.parse::<usize>().ok()?;
            let width = w.parse::<usize>().ok()?;
            let drafts = d.parse::<usize>().ok()?;
            let packed = p.parse::<usize>().ok()?;
            if batch == 0 || !(1..=MAX_RECORD_TOKENS).contains(&width) || drafts > width {
                return None;
            }
            let capacity = batch.checked_mul(width)?;
            if !(batch..=capacity).contains(&packed) {
                return None;
            }
            return Some(Self {
                batch,
                drafts,
                width,
                packed,
            });
        }
        let rest = name.strip_prefix("speculative")?;
        let (b, rest) = rest.split_once('x')?;
        // Payload-2 ABI 5/6 recipes append the physical target-row capacity:
        // `speculative{batch}x{width}p{packed}`. A plain name is the
        // rectangular default. The explicit form is read, never inferred.
        let (w, packed) = match rest.split_once('p') {
            Some((w, packed)) => (w, Some(packed.parse::<usize>().ok()?)),
            None => (rest, None),
        };
        let batch = b.parse::<usize>().ok()?;
        let width = w.parse::<usize>().ok()?;
        if batch == 0 || !(1..=MAX_RECORD_TOKENS).contains(&width) {
            return None;
        }
        let capacity = batch.checked_mul(width)?;
        let packed = match packed {
            Some(packed) => packed,
            None => capacity,
        };
        if !(batch..=capacity).contains(&packed) {
            return None;
        }
        Some(Self {
            batch,
            drafts: width - 1,
            width,
            packed,
        })
    }

    /// Total target rows the graph verifies in one replay (`B x W`).
    pub fn rows(&self) -> usize {
        self.batch * self.width
    }

    /// The longest prefix one lane may verify: `min(D + 1, W)`
    /// (`helios/model-contract.md`). For a rectangular program this is `W`.
    pub fn lane_limit(&self) -> usize {
        self.width.min(self.drafts + 1)
    }

    /// View of this graph with `sa_extension_depth` additional host-staged
    /// deterministic SA tail drafts accounted for in `drafts` (capped at
    /// `width - 1`). Returns `*self` unchanged when `sa_extension_depth == 0`.
    #[must_use]
    #[inline]
    pub const fn with_sa_extension_depth(self, sa_extension_depth: usize) -> Self {
        if sa_extension_depth == 0 {
            return self;
        }
        let max_drafts = self.width.saturating_sub(1);
        let total_drafts = self.drafts.saturating_add(sa_extension_depth);
        Self {
            drafts: if total_drafts < max_drafts {
                total_drafts
            } else {
                max_drafts
            },
            ..self
        }
    }
}

/// Which phase of a two-phase split speculative round a captured graph
/// implements (`packed-proposal{B}x{W}-drafts{D}` or
/// `packed-verify{B}x{W}-drafts{D}-tokens{P}`).
///
/// Splitting proposal generation from target verification lets the host read
/// round `t`'s own `proposal_confidence` after phase 1 and launch the
/// confidence-optimal `packed-verify` width `P_t` for phase 2 without
/// re-drafting or wasting wide-graph verification rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SplitPhase {
    /// Phase 1 (`packed-proposal{B}x{W}-drafts{D}`): drafts `D` tokens,
    /// commits draft RNG, writes `proposal_confidence`, and persists the
    /// cross-phase proposal tensors for phase 2.
    Proposal,
    /// Phase 2 (`packed-verify{B}x{W}-drafts{D}-tokens{P}`): reads the
    /// persisted proposal tensors, allocates up to `P` rows, runs target
    /// verification, and commits `completion_records`.
    Verify,
}

/// Parsed split speculative graph name (`packed-proposal...` or
/// `packed-verify...`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitSpecGraph {
    pub phase: SplitPhase,
    pub graph: SpecGraph,
}

impl SplitSpecGraph {
    /// Parse `packed-proposal{B}x{W}-drafts{D}` (with `packed = B`, since phase 1
    /// runs only proposal generation and never verifies target rows beyond the
    /// batch floor) or `packed-verify{B}x{W}-drafts{D}-tokens{P}` (with
    /// `B <= P <= B * W`). Both require `B >= 1`, `2 <= W <= MAX_RECORD_TOKENS`,
    /// and `1 <= D <= W`.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        if let Some(rest) = name.strip_prefix("packed-proposal") {
            let (b, rest) = rest.split_once('x')?;
            let (w, d) = rest.split_once("-drafts")?;
            let batch = b.parse::<usize>().ok()?;
            let width = w.parse::<usize>().ok()?;
            let drafts = d.parse::<usize>().ok()?;
            if batch == 0
                || !(2..=MAX_RECORD_TOKENS).contains(&width)
                || drafts == 0
                || drafts > width
            {
                return None;
            }
            return Some(Self {
                phase: SplitPhase::Proposal,
                graph: SpecGraph {
                    batch,
                    drafts,
                    width,
                    packed: batch,
                },
            });
        }
        if let Some(rest) = name.strip_prefix("packed-verify") {
            let (b, rest) = rest.split_once('x')?;
            let (w, rest) = rest.split_once("-drafts")?;
            let (d, p) = rest.split_once("-tokens")?;
            let batch = b.parse::<usize>().ok()?;
            let width = w.parse::<usize>().ok()?;
            let drafts = d.parse::<usize>().ok()?;
            let packed = p.parse::<usize>().ok()?;
            if batch == 0
                || !(2..=MAX_RECORD_TOKENS).contains(&width)
                || drafts == 0
                || drafts > width
            {
                return None;
            }
            let capacity = batch.checked_mul(width)?;
            if !(batch..=capacity).contains(&packed) {
                return None;
            }
            return Some(Self {
                phase: SplitPhase::Verify,
                graph: SpecGraph {
                    batch,
                    drafts,
                    width,
                    packed,
                },
            });
        }
        None
    }
}

impl SpecGraph {
    /// Parse any served speculative graph spelling: a complete graph
    /// (`speculative*`, `packed-speculative*`) returns `(None, graph)` and a
    /// two-phase split graph (`packed-proposal*`, `packed-verify*`) returns
    /// `(Some(phase), graph)`.
    #[must_use]
    pub fn from_any_name(name: &str) -> Option<(Option<SplitPhase>, Self)> {
        if let Some(graph) = Self::from_name(name) {
            return Some((None, graph));
        }
        SplitSpecGraph::from_name(name).map(|split| (Some(split.phase), split.graph))
    }
}

/// Whether a graph name claims speculative semantics in either accepted
/// complete spelling (`speculative{B}x{W}[p{P}]` and
/// `packed-speculative{B}x{W}-drafts{D}-tokens{P}`). Classifiers must use
/// this, not a `speculative` prefix test, or the packed spelling silently
/// falls out of the ladder, the sampling classification and the replay list.
#[must_use]
pub fn is_speculative_name(name: &str) -> bool {
    name.starts_with("speculative") || name.starts_with("packed-speculative")
}

/// Whether a graph name claims two-phase split speculative semantics
/// (`packed-proposal{B}x{W}-drafts{D}` or
/// `packed-verify{B}x{W}-drafts{D}-tokens{P}`).
#[must_use]
pub fn is_split_speculative_name(name: &str) -> bool {
    name.starts_with("packed-proposal") || name.starts_with("packed-verify")
}

/// Whether a graph name claims any served speculative family (complete or
/// two-phase split).
#[must_use]
pub fn is_any_speculative_name(name: &str) -> bool {
    is_speculative_name(name) || is_split_speculative_name(name)
}

/// Words before a completion record's emitted-id vector: the eight-word
/// header and fields 8..15 (emitted, offered, accepted, copy mask, two
/// reserved words, draft cursor and verification width).
pub const RECORD_FIELD_WORDS: usize = 16;

/// Token slots in a strict ABI-4 completion record (24 words total).
pub const ABI4_RECORD_TOKENS: usize = 8;

/// Most token slots a completion record can carry. ABI-4 writes eight; an
/// ABI-6 package declares its own `T` in `Execution.completion_token_capacity`
/// and writes `16 + T` words, with `T` in `1..=128`.
pub const MAX_RECORD_TOKENS: usize = 128;

/// Build a `-1`-padded token-id vector of `capacity` slots with `emitted` in
/// the prefix.
#[must_use]
pub fn padded_tokens(capacity: usize, emitted: &[i64]) -> Vec<i64> {
    let mut tokens = vec![-1i64; capacity];
    let n = emitted.len().min(capacity);
    tokens[..n].copy_from_slice(&emitted[..n]);
    tokens
}

/// Why a completion record does not parse.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordFault {
    WrongWordCount(usize),
    ReservedNotMinusOne(i64),
    ReservedNotZero(usize, i64),
    BadGeneration(i64),
    BadCounters {
        consumed: i64,
        generated: i64,
    },
    BadStatus(i64),
    BadWidth(i64),
    /// Field 15 names more verification positions than the declared row has
    /// token slots. A `16 + T` row cannot carry a `W > T` round.
    WidthExceedsCapacity {
        width: usize,
        capacity: usize,
    },
    BadEmitted(i64),
    BadOffered(i64),
    BadAccepted(i64),
    BadCopyMask(u32),
    CopyMaskOutOfRange(i64),
    BadToken {
        at: usize,
        token: i64,
    },
    BadDraftCursor(i64),
    SampledNotLastVector,
    VectorNotPadded,
}

impl std::fmt::Display for RecordFault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RecordFault::WrongWordCount(n) => write!(
                f,
                "record has {n} words; a completion row is 16 + T words for T in 1..={MAX_RECORD_TOKENS} \
                 (ABI 4 writes 24)"
            ),
            RecordFault::ReservedNotMinusOne(v) => {
                write!(f, "field 12 must be -1, found {v}")
            }
            RecordFault::ReservedNotZero(i, v) => {
                write!(f, "reserved field {i} must be 0, found {v}")
            }
            RecordFault::BadGeneration(v) => write!(f, "generation {v} is not positive"),
            RecordFault::BadCounters {
                consumed,
                generated,
            } => write!(f, "consumed {consumed} / generated {generated} is negative"),
            RecordFault::BadStatus(v) => write!(f, "status {v} is not 0..=3"),
            RecordFault::BadWidth(v) => {
                write!(f, "verification width {v} is not 1..={MAX_RECORD_TOKENS}")
            }
            RecordFault::WidthExceedsCapacity { width, capacity } => write!(
                f,
                "verification width {width} needs {width} token slots; the completion row \
                 carries {capacity}"
            ),
            RecordFault::BadEmitted(v) => {
                write!(f, "emitted count {v} is not 0..=width")
            }
            RecordFault::BadOffered(v) => {
                write!(f, "offered count {v} is not 0..=width-1")
            }
            RecordFault::BadAccepted(v) => {
                write!(f, "accepted count {v} exceeds offered or emitted")
            }
            RecordFault::BadCopyMask(m) => {
                write!(f, "copy mask {m:#x} names a draft past the offered count")
            }
            RecordFault::CopyMaskOutOfRange(m) => {
                write!(f, "copy mask word {m} does not fit the 32-bit mask field")
            }
            RecordFault::BadToken { at, token } => {
                write!(f, "vector slot {at} holds {token}, not a token id")
            }
            RecordFault::BadDraftCursor(v) => {
                write!(f, "draft cursor {v} is neither -1 nor a committed length")
            }
            RecordFault::SampledNotLastVector => {
                write!(f, "field 4 must equal the last vector token or -1")
            }
            RecordFault::VectorNotPadded => {
                write!(f, "vector slots past the emitted count must be -1")
            }
        }
    }
}

impl std::error::Error for RecordFault {}

/// One completion record (`helios/manifest.md`).
///
/// Field indices are the document's: 0 generation, 1 submission sequence,
/// 2 consumed tokens, 3 generated tokens, 4 sampled id, 5 status
/// (0 inactive / 1 running / 2 finished / 3 error), 6 error code, 7 reserved,
/// 8 emitted count, 9 offered drafts, 10 accepted drafts, 11 copy-source
/// bitmask, 12 reserved (-1), 13 committed draft-cache length, 14 reserved,
/// 15 verification width, then `T` emitted ids padded with -1.
///
/// ABI-4 writes the full 24-word layout (`T = 8`). ABI-6 sizes the row from
/// `Execution.completion_token_capacity`: `16 + T` words, `T` in `1..=128`.
/// [`Record::from_words`] stays the strict 24-word ABI-4 constructor;
/// [`Record::from_row_words`] accepts any ABI-6 row and stores the exact
/// `T` slots from `w[16..]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Record {
    pub generation: i64,
    pub sequence: i64,
    pub consumed: i64,
    pub generated: i64,
    pub sampled: i64,
    pub status: i64,
    pub error: i64,
    pub emitted: usize,
    pub offered: usize,
    pub accepted: usize,
    pub copy_mask: u32,
    pub draft_cursor: i64,
    pub width: usize,
    pub tokens: Vec<i64>,
}

impl Record {
    /// Decode and structurally validate one 24-word ABI-4 record.
    ///
    /// This is the strict ABI-4 constructor: the row layout is part of the
    /// format, so a non-24-word ABI-6 row is refused here rather than guessed
    /// at, and `width <= 8` is enforced by the 8-slot capacity. A caller
    /// holding a `16 + T` row uses [`Record::from_row_words`].
    pub fn from_words(w: &[i64]) -> Result<Self, RecordFault> {
        if w.len() != RECORD_FIELD_WORDS + ABI4_RECORD_TOKENS {
            return Err(RecordFault::WrongWordCount(w.len()));
        }
        Self::from_row_words(w)
    }

    /// Create a scratch record with pre-reserved token capacity for in-place
    /// decoding via [`Record::read_from_row_words_into`].
    #[must_use]
    pub fn with_token_capacity(capacity: usize) -> Self {
        Self {
            generation: 0,
            sequence: 0,
            consumed: 0,
            generated: 0,
            sampled: -1,
            status: 0,
            error: 0,
            emitted: 0,
            offered: 0,
            accepted: 0,
            copy_mask: 0,
            draft_cursor: -1,
            width: 0,
            tokens: Vec::with_capacity(capacity),
        }
    }

    /// Validate all structural invariants of a `16 + T` completion record in
    /// place without allocating a token vector.
    ///
    /// Enforces the exact same checks and fault precedence as
    /// [`Record::from_row_words`].
    #[inline]
    pub fn check_row_words(w: &[i64]) -> Result<(), RecordFault> {
        Self::validate_row_words(w).map(|_| ())
    }

    /// Decode and structurally validate one `16 + T` completion record into
    /// `self`, reusing `self.tokens`'s existing allocation.
    pub fn read_from_row_words_into(&mut self, w: &[i64]) -> Result<(), RecordFault> {
        let (emitted, offered, accepted, copy_mask, width) = Self::validate_row_words(w)?;
        self.generation = w[0];
        self.sequence = w[1];
        self.consumed = w[2];
        self.generated = w[3];
        self.sampled = w[4];
        self.status = w[5];
        self.error = w[6];
        self.emitted = emitted;
        self.offered = offered;
        self.accepted = accepted;
        self.copy_mask = copy_mask;
        self.draft_cursor = w[13];
        self.width = width;
        self.tokens.clear();
        self.tokens.extend_from_slice(&w[RECORD_FIELD_WORDS..]);
        Ok(())
    }

    #[inline(always)]
    fn le_word(bytes: &[u8], idx: usize) -> i64 {
        let off = idx * 8;
        i64::from_le_bytes(bytes[off..off + 8].try_into().unwrap())
    }

    /// Validate a little-endian encoded `16 + T` completion row directly from
    /// raw bytes without staging an intermediate stack `[i64; N]` copy.
    #[inline]
    pub(crate) fn validate_le_bytes(
        bytes: &[u8],
    ) -> Result<(usize, usize, usize, u32, usize), RecordFault> {
        let words = bytes.len() / 8;
        let capacity = words
            .checked_sub(RECORD_FIELD_WORDS)
            .filter(|capacity| (1..=MAX_RECORD_TOKENS).contains(capacity))
            .ok_or(RecordFault::WrongWordCount(words))?;
        let w0 = Self::le_word(bytes, 0);
        let w2 = Self::le_word(bytes, 2);
        let w3 = Self::le_word(bytes, 3);
        let w4 = Self::le_word(bytes, 4);
        let w5 = Self::le_word(bytes, 5);
        let w7 = Self::le_word(bytes, 7);
        let w8 = Self::le_word(bytes, 8);
        let w9 = Self::le_word(bytes, 9);
        let w10 = Self::le_word(bytes, 10);
        let w11 = Self::le_word(bytes, 11);
        let w12 = Self::le_word(bytes, 12);
        let w13 = Self::le_word(bytes, 13);
        let w14 = Self::le_word(bytes, 14);
        let w15 = Self::le_word(bytes, 15);
        if w12 == -1
            && (w7 | w14) == 0
            && (w5 as u64) <= 3
            && w15 >= 1
            && (w15 as usize) <= capacity
            && w8 >= 0
            && w8 <= w15
            && w9 >= 0
            && w9 < w15
            && w10 >= 0
            && w10 <= w9
            && w10 <= w8
            && (w11 as u64) <= u64::from(u32::MAX)
            && w0 > 0
            && (w2 | w3) >= 0
            && w13 >= -1
        {
            let width = w15 as usize;
            let emitted = w8 as usize;
            let offered = w9 as usize;
            let accepted = w10 as usize;
            let copy_mask = w11 as u32;
            if offered >= 32 || (copy_mask >> offered) == 0 {
                let tok_bytes = &bytes[RECORD_FIELD_WORDS * 8..];
                let (head_bytes, tail_bytes) = tok_bytes.split_at(emitted * 8);
                let last = if emitted == 0 {
                    -1
                } else {
                    Self::le_word(head_bytes, emitted - 1)
                };
                let mut neg_or = 0i64;
                for chunk in head_bytes.chunks_exact(8) {
                    neg_or |= i64::from_le_bytes(chunk.try_into().unwrap());
                }
                let mut pad_and = -1i64;
                for chunk in tail_bytes.chunks_exact(8) {
                    pad_and &= i64::from_le_bytes(chunk.try_into().unwrap());
                }
                if neg_or >= 0 && pad_and == -1 && w4 == last {
                    return Ok((emitted, offered, accepted, copy_mask, width));
                }
            }
        }
        Err(Self::validate_le_bytes_fault(bytes))
    }

    /// Validate fields 8..15 and the token vector of a row whose 8-word header
    /// already passed `RecordHeader::check`, reading directly from `bytes`.
    #[inline]
    pub(crate) fn check_le_bytes_body_after_header(bytes: &[u8], sampled: i64) -> bool {
        let words = bytes.len() / 8;
        let Some(capacity) = words
            .checked_sub(RECORD_FIELD_WORDS)
            .filter(|c| (1..=MAX_RECORD_TOKENS).contains(c))
        else {
            return false;
        };
        let w8 = Self::le_word(bytes, 8);
        let w9 = Self::le_word(bytes, 9);
        let w10 = Self::le_word(bytes, 10);
        let w11 = Self::le_word(bytes, 11);
        let w12 = Self::le_word(bytes, 12);
        let w13 = Self::le_word(bytes, 13);
        let w14 = Self::le_word(bytes, 14);
        let w15 = Self::le_word(bytes, 15);
        if w12 != -1
            || w14 != 0
            || w15 < 1
            || (w15 as usize) > capacity
            || w8 < 0
            || w8 > w15
            || w9 < 0
            || w9 >= w15
            || w10 < 0
            || w10 > w9
            || w10 > w8
            || (w11 as u64) > u64::from(u32::MAX)
            || w13 < -1
        {
            return false;
        }
        let emitted = w8 as usize;
        let offered = w9 as usize;
        let copy_mask = w11 as u32;
        if offered < 32 && (copy_mask >> offered) != 0 {
            return false;
        }
        let tok_bytes = &bytes[RECORD_FIELD_WORDS * 8..];
        let (head_bytes, tail_bytes) = tok_bytes.split_at(emitted * 8);
        let last = if emitted == 0 {
            -1
        } else {
            Self::le_word(head_bytes, emitted - 1)
        };
        if sampled != last {
            return false;
        }
        let mut neg_or = 0i64;
        for chunk in head_bytes.chunks_exact(8) {
            neg_or |= i64::from_le_bytes(chunk.try_into().unwrap());
        }
        let mut pad_and = -1i64;
        for chunk in tail_bytes.chunks_exact(8) {
            pad_and &= i64::from_le_bytes(chunk.try_into().unwrap());
        }
        neg_or >= 0 && pad_and == -1
    }

    /// Decode and validate a little-endian `16 + T` completion row directly
    /// into `self` with no intermediate stack `[i64; N]` copy.
    #[inline]
    pub(crate) fn read_from_le_bytes_into(&mut self, bytes: &[u8]) -> Result<(), RecordFault> {
        let (emitted, offered, accepted, copy_mask, width) = Self::validate_le_bytes(bytes)?;
        self.generation = Self::le_word(bytes, 0);
        self.sequence = Self::le_word(bytes, 1);
        self.consumed = Self::le_word(bytes, 2);
        self.generated = Self::le_word(bytes, 3);
        self.sampled = Self::le_word(bytes, 4);
        self.status = Self::le_word(bytes, 5);
        self.error = Self::le_word(bytes, 6);
        self.emitted = emitted;
        self.offered = offered;
        self.accepted = accepted;
        self.copy_mask = copy_mask;
        self.draft_cursor = Self::le_word(bytes, 13);
        self.width = width;
        let tok_bytes = &bytes[RECORD_FIELD_WORDS * 8..];
        let capacity = tok_bytes.len() / 8;
        self.tokens.clear();
        self.tokens.reserve(capacity);
        for chunk in tok_bytes.chunks_exact(8) {
            self.tokens
                .push(i64::from_le_bytes(chunk.try_into().unwrap()));
        }
        Ok(())
    }

    /// Decode and validate a little-endian `16 + T` completion row directly
    /// into a new [`Record`] with no intermediate stack `[i64; N]` copy.
    pub(crate) fn from_le_bytes(bytes: &[u8]) -> Result<Self, RecordFault> {
        let capacity = (bytes.len() / 8).saturating_sub(RECORD_FIELD_WORDS);
        let mut out = Self::with_token_capacity(capacity);
        out.read_from_le_bytes_into(bytes)?;
        Ok(out)
    }

    #[cold]
    #[inline(never)]
    fn validate_le_bytes_fault(bytes: &[u8]) -> RecordFault {
        let words = bytes.len() / 8;
        let mut buf = [0i64; RECORD_FIELD_WORDS + MAX_RECORD_TOKENS];
        let n = words.min(buf.len());
        for (dst, chunk) in buf[..n].iter_mut().zip(bytes.chunks_exact(8)) {
            *dst = i64::from_le_bytes(chunk.try_into().unwrap());
        }
        let Some(capacity) = words
            .checked_sub(RECORD_FIELD_WORDS)
            .filter(|c| (1..=MAX_RECORD_TOKENS).contains(c))
        else {
            return RecordFault::WrongWordCount(words);
        };
        Self::validate_row_words_fault(&buf[..n], capacity)
    }

    #[inline]
    fn validate_row_words(w: &[i64]) -> Result<(usize, usize, usize, u32, usize), RecordFault> {
        let capacity = w
            .len()
            .checked_sub(RECORD_FIELD_WORDS)
            .filter(|capacity| (1..=MAX_RECORD_TOKENS).contains(capacity))
            .ok_or(RecordFault::WrongWordCount(w.len()))?;
        let width_i64 = w[15];
        let emitted_i64 = w[8];
        let offered_i64 = w[9];
        let accepted_i64 = w[10];
        if w[12] == -1
            && (w[7] | w[14]) == 0
            && (w[5] as u64) <= 3
            && width_i64 >= 1
            && (width_i64 as usize) <= capacity
            && emitted_i64 >= 0
            && emitted_i64 <= width_i64
            && offered_i64 >= 0
            && offered_i64 < width_i64
            && accepted_i64 >= 0
            && accepted_i64 <= offered_i64
            && accepted_i64 <= emitted_i64
            && (w[11] as u64) <= u64::from(u32::MAX)
            && w[0] > 0
            && (w[2] | w[3]) >= 0
            && w[13] >= -1
        {
            let width = width_i64 as usize;
            let emitted = emitted_i64 as usize;
            let offered = offered_i64 as usize;
            let accepted = accepted_i64 as usize;
            let copy_mask = w[11] as u32;
            if offered >= 32 || (copy_mask >> offered) == 0 {
                let (head, tail) = w[RECORD_FIELD_WORDS..].split_at(emitted);
                let last = if emitted == 0 { -1 } else { head[emitted - 1] };
                let mut neg_or = 0i64;
                for &t in head {
                    neg_or |= t;
                }
                let mut pad_and = -1i64;
                for &t in tail {
                    pad_and &= t;
                }
                if neg_or >= 0 && pad_and == -1 && w[4] == last {
                    return Ok((emitted, offered, accepted, copy_mask, width));
                }
            }
        }
        Err(Self::validate_row_words_fault(w, capacity))
    }

    #[cold]
    #[inline(never)]
    fn validate_row_words_fault(w: &[i64], capacity: usize) -> RecordFault {
        if w[12] != -1 {
            return RecordFault::ReservedNotMinusOne(w[12]);
        }
        for i in [7usize, 14] {
            if w[i] != 0 {
                return RecordFault::ReservedNotZero(i, w[i]);
            }
        }
        if !(0..=3).contains(&w[5]) {
            return RecordFault::BadStatus(w[5]);
        }
        if !(1..=MAX_RECORD_TOKENS as i64).contains(&w[15]) {
            return RecordFault::BadWidth(w[15]);
        }
        let width = w[15] as usize;
        if width > capacity {
            return RecordFault::WidthExceedsCapacity { width, capacity };
        }
        if !(0..=width as i64).contains(&w[8]) {
            return RecordFault::BadEmitted(w[8]);
        }
        let offered_i64 = w[9];
        if !(0..=width as i64 - 1).contains(&offered_i64) {
            return RecordFault::BadOffered(offered_i64);
        }
        if w[10] < 0 {
            return RecordFault::BadAccepted(w[10]);
        }
        let Ok(copy_mask) = u32::try_from(w[11]) else {
            return RecordFault::CopyMaskOutOfRange(w[11]);
        };
        let emitted = w[8] as usize;
        let offered = offered_i64 as usize;
        let accepted = w[10] as usize;
        if w[0] <= 0 {
            return RecordFault::BadGeneration(w[0]);
        }
        if w[2] < 0 || w[3] < 0 {
            return RecordFault::BadCounters {
                consumed: w[2],
                generated: w[3],
            };
        }
        if accepted > offered || accepted > emitted {
            return RecordFault::BadAccepted(accepted as i64);
        }
        if offered < 32 && copy_mask >> offered != 0 {
            return RecordFault::BadCopyMask(copy_mask);
        }
        let tokens = &w[RECORD_FIELD_WORDS..];
        for (at, token) in tokens[..emitted].iter().enumerate() {
            if *token < 0 {
                return RecordFault::BadToken { at, token: *token };
            }
        }
        for token in &tokens[emitted..] {
            if *token != -1 {
                return RecordFault::VectorNotPadded;
            }
        }
        let last = if emitted == 0 {
            -1
        } else {
            tokens[emitted - 1]
        };
        if w[4] != last {
            return RecordFault::SampledNotLastVector;
        }
        RecordFault::BadDraftCursor(w[13])
    }

    /// Decode and structurally validate one `16 + T` completion record.
    ///
    /// `T` is read from the row length: `w.len() - 16`, in `1..=128`. Fields
    /// 0..=15 are common to ABI-4 and ABI-6; `w[16..]` is the emitted-id
    /// vector of length `T`. A field-15 width past the row's slot count is
    /// refused: the round could not have written the ids the record claims to
    /// verify.
    pub fn from_row_words(w: &[i64]) -> Result<Self, RecordFault> {
        let (emitted, offered, accepted, copy_mask, width) = Self::validate_row_words(w)?;
        Ok(Self {
            generation: w[0],
            sequence: w[1],
            consumed: w[2],
            generated: w[3],
            sampled: w[4],
            status: w[5],
            error: w[6],
            emitted,
            offered,
            accepted,
            copy_mask,
            draft_cursor: w[13],
            width,
            tokens: w[RECORD_FIELD_WORDS..].to_vec(),
        })
    }

    /// The structural invariants a record must satisfy once decoded. Split from
    /// [`Record::from_words`] so a directly constructed record (an oracle, a
    /// test, a captured replay) cannot skip them.
    #[inline]
    pub fn check(&self) -> Result<(), RecordFault> {
        let capacity = self.tokens.len();
        if (1..=MAX_RECORD_TOKENS).contains(&capacity)
            && self.generation > 0
            && (self.consumed | self.generated) >= 0
            && (self.status as u64) <= 3
            && self.width >= 1
            && self.width <= capacity
            && self.emitted <= self.width
            && self.offered < self.width
            && self.accepted <= self.offered
            && self.accepted <= self.emitted
            && (self.offered >= 32 || (self.copy_mask >> self.offered) == 0)
            && self.draft_cursor >= -1
        {
            let (head, tail) = self.tokens.split_at(self.emitted);
            let last = if self.emitted == 0 {
                -1
            } else {
                head[self.emitted - 1]
            };
            let mut neg_or = 0i64;
            for &t in head {
                neg_or |= t;
            }
            let mut pad_and = -1i64;
            for &t in tail {
                pad_and &= t;
            }
            if neg_or >= 0 && pad_and == -1 && self.sampled == last {
                return Ok(());
            }
        }
        Err(self.check_fault())
    }

    #[cold]
    #[inline(never)]
    fn check_fault(&self) -> RecordFault {
        let capacity = self.tokens.len();
        if !(1..=MAX_RECORD_TOKENS).contains(&capacity) {
            return RecordFault::WrongWordCount(RECORD_FIELD_WORDS + capacity);
        }
        if self.generation <= 0 {
            return RecordFault::BadGeneration(self.generation);
        }
        if self.consumed < 0 || self.generated < 0 {
            return RecordFault::BadCounters {
                consumed: self.consumed,
                generated: self.generated,
            };
        }
        if !(0..=3).contains(&self.status) {
            return RecordFault::BadStatus(self.status);
        }
        if !(1..=MAX_RECORD_TOKENS).contains(&self.width) {
            return RecordFault::BadWidth(self.width as i64);
        }
        if self.width > capacity {
            return RecordFault::WidthExceedsCapacity {
                width: self.width,
                capacity,
            };
        }
        if self.emitted > self.width {
            return RecordFault::BadEmitted(self.emitted as i64);
        }
        if self.offered > self.width - 1 {
            return RecordFault::BadOffered(self.offered as i64);
        }
        if self.accepted > self.offered || self.accepted > self.emitted {
            return RecordFault::BadAccepted(self.accepted as i64);
        }
        if self.offered < 32 && self.copy_mask >> self.offered != 0 {
            return RecordFault::BadCopyMask(self.copy_mask);
        }
        for (at, token) in self.tokens[..self.emitted].iter().enumerate() {
            if *token < 0 {
                return RecordFault::BadToken { at, token: *token };
            }
        }
        for token in &self.tokens[self.emitted..] {
            if *token != -1 {
                return RecordFault::VectorNotPadded;
            }
        }
        let last = if self.emitted == 0 {
            -1
        } else {
            self.tokens[self.emitted - 1]
        };
        if self.sampled != last {
            return RecordFault::SampledNotLastVector;
        }
        RecordFault::BadDraftCursor(self.draft_cursor)
    }

    /// The emitted ids as content ids. Slots past the emitted count are
    /// already refused by [`Record::check`].
    pub fn vector(&self) -> &[i64] {
        &self.tokens[..self.emitted]
    }
}

/// Why a round cannot commit. Every fault leaves the lane untouched: a
/// refused round is a rollback, not a partial publish.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoundFault {
    /// The record is structurally invalid (see [`RecordFault`]).
    Malformed(RecordFault),
    /// The record belongs to another request epoch (slot reuse).
    Epoch { record: i64, lane: i64 },
    /// The submission sequence did not advance; a stale row, not a new round.
    Sequence { record: i64, last: i64 },
    /// The lane was not submitted live but answered inactive.
    Inactive,
    /// The graph failed device-side (`error` 6 is `INVALID_SPECULATION`).
    /// Commit is suppressed on the device; the host must not advance.
    Device { code: i64 },
    /// The device answered a submitted live lane with no publication and no
    /// error code (`Record::error` is zero, which is success, not a code).
    /// The round is a rollback: the host may retry it at a narrower width,
    /// because a width-one round still carries the guaranteed target token.
    /// This is deliberately not [`RoundFault::Device`]: fabricating
    /// `device error 0` named a success word as a failure (`docs/440`).
    Suppressed { status: i64, emitted: usize },
    /// Field 15 must equal the submitted graph's token capacity.
    Width { record: usize, graph: usize },
    /// Offered drafts must fit the graph: `offered <= W - 1`.
    Offered { offered: usize, drafts: usize },
    /// A grammar or host-stop lane runs width one; a wide record is refused
    /// structurally, not merely by policy (`docs/mtp-design.md`).
    WidthOne { emitted: usize },
    /// A record may not carry more rows than the length the lane reserved:
    /// `offered + 1 <= planned` and `emitted <= planned`
    /// (`helios/model-contract.md`: offers are validated against the reserved
    /// lane ceiling, not only the graph's `D`).
    BeyondPlan {
        emitted: usize,
        offered: usize,
        planned: usize,
    },
    /// Accepted drafts number `emitted - 1` or `emitted` (budget/EOS clip).
    AcceptedCount { accepted: usize, emitted: usize },
    /// The device's consumed advance must equal its emitted count.
    ConsumedDelta { delta: i64, emitted: usize },
    /// Same for the generated counter.
    GeneratedDelta { delta: i64, emitted: usize },
    /// The device emitted past the request's output budget.
    BudgetOverflow { emitted: usize, remaining: usize },
    /// The device advanced past the request's context budget.
    ContextOverflow { consumed: i64, context: usize },
    /// Field 13 must equal `max(consumed - lag, 0)`, or -1 without a cache.
    DraftCursor { record: i64, expected: i64 },
    /// A sampled id is not a token in the package's vocabulary.
    OutOfVocab { token: u32, vocab: u32 },
    /// Tokens continued past a terminal (EOS) token inside the vector.
    InnerTerminal { at: usize },
    /// The lane may not run another round (already finished or unfed).
    NoTransition,
}

/// Decode a positive device error word (`(detail << 8) | base`) into a
/// human-readable diagnostic summary matching the recipe ABI (`INVALID_DISTRIBUTION = 1`,
/// `DUPLICATE_SLOT = 2`, `INVALID_SPECULATION = 6`, `PAGED_BATCH = 32`, and high-byte
/// `DIST_ERR_*` / `PAGED_BATCH_ERR_*` sub-reason bitmasks).
///
/// Returns `None` for non-positive words or unknown flat codes without a high-byte detail.
pub fn describe_device_error_code(code: i64) -> Option<String> {
    if code <= 0 {
        return None;
    }
    let raw = code as u64;
    let base = (raw & 0xff) as u8;
    let detail = raw >> 8;

    let append_flags = |flags: &[(u64, &str)], known_mask: u64, out: &mut String| {
        let mut first = true;
        for &(bit, name) in flags {
            if detail & bit != 0 {
                if !first {
                    out.push('|');
                }
                out.push_str(name);
                first = false;
            }
        }
        let extra = detail & !known_mask;
        if extra != 0 {
            if !first {
                out.push('|');
            }
            use std::fmt::Write as _;
            let _ = write!(out, "extra=0x{extra:x}");
        }
    };

    const DIST_FLAGS: &[(u64, &str)] = &[
        (1, "liveness"),
        (2, "target_invalid"),
        (4, "target_mass"),
        (8, "draft_invalid"),
        (16, "draft_mass"),
        (32, "draft_prob"),
        (64, "draft_token"),
        (128, "no_winner"),
    ];
    const PAGED_BATCH_FLAGS: &[(u64, &str)] = &[(1, "validation"), (2, "participation")];

    match base {
        1 => {
            let mut out = String::from("INVALID_DISTRIBUTION");
            if detail != 0 {
                out.push_str(": ");
                append_flags(DIST_FLAGS, 0xff, &mut out);
            }
            Some(out)
        }
        2 => {
            let mut out = String::from("DUPLICATE_SLOT");
            if detail != 0 {
                use std::fmt::Write as _;
                let _ = write!(out, ": detail=0x{detail:x}");
            }
            Some(out)
        }
        6 => {
            let mut out = String::from("INVALID_SPECULATION");
            if detail != 0 {
                use std::fmt::Write as _;
                let _ = write!(out, ": detail=0x{detail:x}");
            }
            Some(out)
        }
        32 => {
            let mut out = String::from("PAGED_BATCH");
            if detail != 0 {
                out.push_str(": ");
                append_flags(PAGED_BATCH_FLAGS, 0x03, &mut out);
            }
            Some(out)
        }
        _ if detail != 0 => Some(format!("base={base} detail=0x{detail:x}")),
        _ => None,
    }
}

impl std::fmt::Display for RoundFault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RoundFault::Malformed(fault) => write!(f, "malformed record: {fault}"),
            RoundFault::Epoch { record, lane } => {
                write!(f, "record generation {record} != lane generation {lane}")
            }
            RoundFault::Sequence { record, last } => {
                write!(f, "submission sequence {record} did not advance past {last}")
            }
            RoundFault::Inactive => write!(f, "lane answered inactive but was submitted live"),
            RoundFault::Device { code } => match describe_device_error_code(*code) {
                Some(desc) => write!(f, "device error {code} suppressed the round ({desc})"),
                None => write!(f, "device error {code} suppressed the round"),
            },
            RoundFault::Suppressed { status, emitted } => write!(
                f,
                "the device suppressed the round without an error code \
                 (status {status}, emitted {emitted})"
            ),
            RoundFault::Width { record, graph } => {
                write!(f, "record width {record} != graph width {graph}")
            }
            RoundFault::Offered { offered, drafts } => {
                write!(f, "offered {offered} drafts into a {drafts}-draft graph")
            }
            RoundFault::WidthOne { emitted } => write!(
                f,
                "a grammar/stop lane runs width one; this record emitted {emitted}"
            ),
            RoundFault::BeyondPlan {
                emitted,
                offered,
                planned,
            } => write!(
                f,
                "round emitted {emitted} / offered {offered} beyond the planned {planned}-input lane"
            ),
            RoundFault::AcceptedCount { accepted, emitted } => {
                write!(f, "accepted {accepted} must be emitted {emitted} or one less")
            }
            RoundFault::ConsumedDelta { delta, emitted } => {
                write!(f, "consumed advanced by {delta} but {emitted} tokens were emitted")
            }
            RoundFault::GeneratedDelta { delta, emitted } => {
                write!(f, "generated advanced by {delta} but {emitted} tokens were emitted")
            }
            RoundFault::BudgetOverflow { emitted, remaining } => {
                write!(f, "{emitted} emitted with only {remaining} left in the budget")
            }
            RoundFault::ContextOverflow { consumed, context } => {
                write!(f, "consumed {consumed} past the {context}-token context")
            }
            RoundFault::DraftCursor { record, expected } => {
                write!(f, "draft cursor {record} != committed {expected}")
            }
            RoundFault::OutOfVocab { token, vocab } => {
                write!(f, "token {token} is outside the {vocab}-entry vocabulary")
            }
            RoundFault::InnerTerminal { at } => {
                write!(f, "vector continues past a terminal token at {at}")
            }
            RoundFault::NoTransition => write!(f, "lane already at its limit: no transition"),
        }
    }
}

impl std::error::Error for RoundFault {}

/// Whether a sampled terminal id may finish the request.
///
/// The admission block carries the stop ids and their count, so the device
/// clips a terminal inside the verified vector unless the host stages
/// `admission_eos_count = 0` (see [`device_eos_count`]); the host applies the
/// policy at the completion record as well, because a `min_tokens` window can
/// suppress a terminal the device already clipped. Both fields are
/// vLLM-compatible request controls, accepted only behind ember's benchmark
/// gate (`docs/186`).
///
/// `min_tokens` counts tokens generated **before** the candidate terminal id,
/// matching vLLM: a terminal sampled at position `n` (zero-based) is suppressed
/// while `n < min_tokens`, so at least `min_tokens` non-terminal tokens precede
/// it. The sampler samples the id either way; the host continues with it as the
/// next input instead of ending the request.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EosPolicy {
    /// `ignore_eos`: a terminal id never finishes the request.
    pub ignore_eos: bool,
    /// Minimum tokens before a terminal id may finish it.
    pub min_tokens: usize,
}

impl EosPolicy {
    #[must_use]
    pub const fn new(ignore_eos: bool, min_tokens: usize) -> Self {
        Self {
            ignore_eos,
            min_tokens,
        }
    }

    /// Whether a terminal id sampled after `generated` tokens must be
    /// suppressed (continued) rather than ending the request.
    #[must_use]
    pub const fn suppresses(self, generated: usize) -> bool {
        self.ignore_eos || generated < self.min_tokens
    }
}

/// Request-wide limits the host freezes before submission.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Output budget (`max_tokens`); the device sees the same number through
    /// `admission_max_new_tokens`.
    pub max_new_tokens: usize,
    /// Context budget in tokens, prompt included.
    pub context_tokens: usize,
    /// Device-visible terminal ids (`admission_eos_token_ids`).
    pub eos_ids: Vec<u32>,
    /// How a sampled terminal id ends the request (`ignore_eos`/`min_tokens`).
    pub eos: EosPolicy,
    /// Package-declared lag between committed consumption and the draft
    /// cache. `None` means the package has no draft cache, so field 13 must
    /// be -1.
    pub lag_tokens: Option<usize>,
    /// The tokenizer's full id space **including special ids**: every emitted
    /// id, and the terminal id that stays pending, must be below it. A `vocab`
    /// truncated to the content tokens refuses every terminal round
    /// (`OutOfVocab`) because the EOS id sits above it.
    pub vocab: u32,
}

/// The `admission_eos_count` an MTP admission launch must stage.
///
/// The official runtime stages `0` when the request sets `ignore_eos`
/// (`helios/src/model/packing.rs:670`): the captured program then commits a
/// stop id as an ordinary token instead of clipping the verification vector at
/// it. The count is part of the request's admission state, so the machine
/// state the later rounds read carries it; the speculative graphs bind no
/// `EosCount` input of their own (the official packer stages it on the
/// `init`/`restore` graphs).
///
/// Ember extends the same zero count to `min_tokens`: the official runtime has
/// no such control, and a window the device cannot express is enforced by the
/// host at the completion record instead. A request with the default policy
/// keeps every declared stop id active.
#[must_use]
pub fn device_eos_count(limits: &Limits) -> usize {
    if limits.eos.ignore_eos || limits.eos.min_tokens > 0 {
        0
    } else {
        limits.eos_ids.len()
    }
}

/// Per-lane host state. `consumed`/`generated` mirror the device counters
/// after the last committed round; `text` is what the request has visibly
/// published — never the terminal token, never tokens past a stop string.
#[derive(Clone, Debug, Eq)]
pub struct Lane {
    pub generation: i64,
    /// Prompt tokens already consumed at admission.
    pub prompt_tokens: usize,
    pub consumed: usize,
    pub generated: usize,
    /// Tokens this lane sampled through its honored stop: content, every
    /// suppressed terminal, and the terminal that ended it — never the device
    /// tail committed after that terminal.
    ///
    /// `generated` stays the device counter (the next record's delta check and
    /// the budget read it), and with `admission_eos_count = 0` the device
    /// emits past a stop the host honors. Gated usage (`usage.completion_tokens`)
    /// counts this field instead, so a reply never bills tokens the client
    /// cannot see. It starts at the admission token, generated position 0.
    pub usage: usize,
    /// The token the next round verifies first; a terminal token stays here.
    pub pending: Option<u32>,
    /// Why the lane ended, in `finish_reason` terms; `None` while it can still
    /// run a round. Kept as the reason rather than a flag so a caller reporting
    /// `finish_reason` does not have to re-derive it from counters.
    pub end: Option<End>,
    /// Published content, in order, duplicates included.
    pub text: Vec<u32>,
    /// Grammar-constrained requests run width one until the runtime can mask
    /// conditional draft prefixes (`docs/mtp-design.md`, grammar rounds):
    /// "grammar-constrained MTP requests use width one".
    pub grammar: bool,
    /// Host-side stop strings, matched on the published stream across round
    /// boundaries. Non-empty forces width one.
    pub stop_strings: Vec<Vec<u32>>,
    /// Last committed submission sequence, for stale-row rejection.
    pub last_sequence: Option<i64>,
    /// Prefix length of `text` already verified clean of every stop string
    /// fingerprinted by `stop_clean_fp`, keeping repeated rounds `O(T)`.
    stop_clean_len: usize,
    /// 64-bit FNV-1a fingerprint of `stop_strings` when `stop_clean_len` was
    /// recorded; any change to `stop_strings` invalidates the cursor.
    stop_clean_fp: u64,
}

impl PartialEq for Lane {
    fn eq(&self, other: &Self) -> bool {
        self.generation == other.generation
            && self.prompt_tokens == other.prompt_tokens
            && self.consumed == other.consumed
            && self.generated == other.generated
            && self.usage == other.usage
            && self.pending == other.pending
            && self.end == other.end
            && self.text == other.text
            && self.grammar == other.grammar
            && self.stop_strings == other.stop_strings
            && self.last_sequence == other.last_sequence
    }
}

impl Lane {
    /// Construct a lane from planning/snapshot counters without published text.
    #[allow(clippy::too_many_arguments)]
    pub fn from_planning_state(
        generation: i64,
        prompt_tokens: usize,
        consumed: usize,
        generated: usize,
        usage: usize,
        pending: Option<u32>,
        end: Option<End>,
        grammar: bool,
        stop_strings: Vec<Vec<u32>>,
        last_sequence: Option<i64>,
    ) -> Self {
        Self {
            generation,
            prompt_tokens,
            consumed,
            generated,
            usage,
            pending,
            end,
            text: Vec::new(),
            grammar,
            stop_strings,
            last_sequence,
            stop_clean_len: 0,
            stop_clean_fp: 0,
        }
    }

    /// Clone this lane while moving `text` out so a transactional round does
    /// not copy `O(T)` published tokens on every step. Pair with
    /// [`Self::restore_moved_text`] on any error exit before write-back.
    pub fn clone_moving_text(&mut self) -> Self {
        let text = std::mem::take(&mut self.text);
        let stop_clean_len = self.stop_clean_len;
        let stop_clean_fp = self.stop_clean_fp;
        self.stop_clean_len = 0;
        self.stop_clean_fp = 0;
        Self {
            generation: self.generation,
            prompt_tokens: self.prompt_tokens,
            consumed: self.consumed,
            generated: self.generated,
            usage: self.usage,
            pending: self.pending,
            end: self.end,
            text,
            grammar: self.grammar,
            stop_strings: self.stop_strings.clone(),
            last_sequence: self.last_sequence,
            stop_clean_len,
            stop_clean_fp,
        }
    }

    /// Restore a `text` buffer previously moved out by
    /// [`Self::clone_moving_text`].
    pub fn restore_moved_text(&mut self, from: &mut Self) {
        self.text = std::mem::take(&mut from.text);
        self.stop_clean_len = from.stop_clean_len;
        self.stop_clean_fp = from.stop_clean_fp;
        from.stop_clean_len = 0;
        from.stop_clean_fp = 0;
    }
    /// A lane the prefill has just admitted: the prompt is consumed and the
    /// last prefill launch has already emitted and published one token
    /// (`docs/20-generation-loop.md`: `Launch 4. prefill256 pending=1596
    /// rec=1,4,53,1`; `docs/24` reads the same launch as `emitted=1 gen=1`).
    /// That token is therefore counted, published and pending — a lane that
    /// starts at `generated = 0` refuses its first speculative record with
    /// `GeneratedDelta` and can publish one token past the budget.
    ///
    /// The lane ends at admission when that token is the whole answer:
    ///
    /// - a terminal first token (`End::Stop`) is never content;
    /// - a budget the first token already spent — `max_tokens = 1`, or `0` —
    ///   ends the lane as `End::Length`. Without this the lane would sit at
    ///   `remaining = 0` with no planable round and no way to report an end;
    /// - a prompt that already fills `context_tokens` ends it as `End::Length`
    ///   too: the pending token has no slot to be verified in.
    ///
    /// **The admission token is still published for the budget and context
    /// ends** — it is the answer of a `max_tokens = 1` request, and the
    /// non-MTP path publishes it (`serve.rs` samples it into the reply). Only a
    /// terminal token leaves the text empty. A zero budget is degenerate
    /// (serve clamps to `>= 1`, `serve.rs:683`) and publishes nothing.
    ///
    /// `context_tokens` must be the window this boot actually backs (the page
    /// window of `docs/43`), not the package's advertised context: serve
    /// enforces the backed window, so a lane is only refused before admission
    /// when those are the same number.
    pub fn admit(generation: i64, prompt_tokens: usize, first_token: u32, limits: &Limits) -> Self {
        let terminal = limits.eos_ids.contains(&first_token);
        // The admission token is generated position 0. `ignore_eos` and
        // `min_tokens` keep it pending as the next input instead of ending the
        // request; it is still a terminal id, so it is never content.
        let suppressed = terminal && limits.eos.suppresses(0);
        let spent = limits.max_new_tokens <= 1;
        let at_context = prompt_tokens >= limits.context_tokens;
        let end = if terminal && !suppressed {
            Some(End::Stop)
        } else if spent || at_context {
            Some(End::Length)
        } else {
            None
        };
        let publishes = !terminal && limits.max_new_tokens != 0;
        Self {
            generation,
            prompt_tokens,
            consumed: prompt_tokens,
            generated: 1,
            usage: 1,
            pending: Some(first_token),
            end,
            text: if publishes {
                vec![first_token]
            } else {
                Vec::new()
            },
            grammar: false,
            stop_strings: Vec::new(),
            last_sequence: None,
            stop_clean_len: 0,
            stop_clean_fp: 0,
        }
    }

    /// Whether the lane can no longer run a round.
    pub fn is_finished(&self) -> bool {
        self.end.is_some()
    }

    /// The grammar reported completion on the prefix just committed
    /// (`crates/ember-core/src/grammar.rs` `GrammarStep::Complete`,
    /// `docs/59-structured-output-slices.md`): grammar exhaustion is a normal
    /// end, not an error. Only committed tokens advance the grammar, so the
    /// caller notes this after the commit that completed it; a later
    /// `commit_round` then refuses with `NoTransition`.
    ///
    /// Precedence (`docs/55` §4.0): `Grammar` **upgrades** `Length` — a grammar
    /// that completes on the round which spends the budget (or fills the
    /// context) is still a grammar completion — but it never replaces `Stop`
    /// (a terminal id or a stop string already ended the lane) or `Device`.
    pub fn note_grammar_complete(&mut self) {
        if matches!(self.end, None | Some(End::Length)) {
            self.end = Some(End::Grammar);
        }
    }

    /// Tokens the lane may still publish.
    pub fn remaining(&self, limits: &Limits) -> usize {
        limits.max_new_tokens.saturating_sub(self.generated)
    }

    /// The committed cursor a prefix snapshot may publish. Only accepted and
    /// committed tokens are in it; a round's unaccepted rows never were.
    pub fn snapshot_point(&self) -> usize {
        self.consumed
    }

    /// The expected ABI-4 draft-cache cursor after `consumed` committed
    /// tokens: `max(consumed - lag, 0)`, or -1 without a draft cache
    /// (`helios/model-contract.md`).
    pub fn draft_cursor(&self, limits: &Limits) -> i64 {
        match limits.lag_tokens {
            Some(lag) => self.consumed.saturating_sub(lag) as i64,
            None => -1,
        }
    }
}

/// Width policy for one round. The host picks the graph before the program
/// generates proposals; grammar and host stop strings pin the choice to one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WidthPolicy {
    /// Serve this fixed width from the captured catalog.
    Fixed(usize),
    /// No drafts: ordinary one-token generation that still maintains draft
    /// context so a later round may widen.
    One,
}

/// The width a lane may run: one under grammar or host stops, otherwise the
/// policy width. The caller still has to find a captured graph of that exact
/// width — the catalog is not invented at runtime.
pub fn choose_width(lane: &Lane, policy: WidthPolicy) -> usize {
    if lane.grammar || lane.stop_strings.iter().any(|s| !s.is_empty()) {
        return 1;
    }
    match policy {
        WidthPolicy::Fixed(w) => w.max(1),
        WidthPolicy::One => 1,
    }
}

/// A lane's exact length in a mixed-width submission: the number of target
/// inputs (pending included) it offers to verify. Bounded by the graph's
/// `min(D + 1, W)`, the lane's output budget and the context tail. Zero means
/// the lane contributes nothing this round and is not submitted.
pub fn lane_ceiling(lane: &Lane, limits: &Limits, graph: &SpecGraph) -> usize {
    lane_ceiling_after(lane, limits, graph, 0)
}

/// [`lane_ceiling`] once a round still on the device has emitted `reserved`
/// more tokens: the smallest ceiling any outcome of that round can leave,
/// because a round emits at most the length it reserved. A successor planned
/// under this ceiling verifies no row past the budget or the context tail
/// whatever the running round accepts.
pub fn lane_ceiling_after(
    lane: &Lane,
    limits: &Limits,
    graph: &SpecGraph,
    reserved: usize,
) -> usize {
    if lane.is_finished() || lane.pending.is_none() {
        return 0;
    }
    let remaining = lane.remaining(limits).saturating_sub(reserved);
    if remaining == 0 {
        return 0;
    }
    let by_context = limits
        .context_tokens
        .saturating_sub(lane.consumed.saturating_add(reserved));
    if by_context == 0 {
        return 0;
    }
    let ceiling = graph.lane_limit().min(remaining).min(by_context);
    if lane.grammar || lane.stop_strings.iter().any(|s| !s.is_empty()) {
        // Width one, structurally: a conditional draft prefix has no grammar
        // mask and a host stop can complete inside one round, so neither may be
        // verified wide (`docs/mtp-design.md`). `choose_width` is the policy;
        // this is the plan, and `commit_round` refuses a wide record outright.
        // The context tail still bounds it: a lane at the edge reserves nothing.
        return ceiling.min(1);
    }
    ceiling
}

/// Per-lane lengths for one mixed submission, or `None` for a lane that is not
/// submitted at all.
///
/// A `QUERY_LENGTH` launch carries exact host-selected lengths whose total fits
/// the graph's packed capacity `P` (`helios/model-contract.md`); a lane that
/// would overflow it waits for the next round rather than being submitted
/// short, because a truncated lane still consumes a captured row and its
/// verification arithmetic would differ from the accepted contract. Order is
/// the caller's priority order — upstream breaks allocation ties by original
/// request slot, so pass lanes in slot order.
///
/// For a rectangular descriptor (`P = B * W`, everything [`SpecGraph::from_name`]
/// builds) the sum can never exceed `P`, because every ceiling is `<= W` and
/// every submitted slot is `< B`; the capacity rule binds only a packed
/// descriptor with `P < B * W`, which upstream allows and a name cannot express.
pub fn plan_round(lanes: &[&Lane], limits: &Limits, graph: &SpecGraph) -> Vec<Option<usize>> {
    let mut total = 0usize;
    lanes
        .iter()
        .enumerate()
        .map(|(slot, lane)| {
            if slot >= graph.batch {
                return None;
            }
            let want = lane_ceiling(lane, limits, graph);
            if want == 0 || total + want > graph.packed {
                return None;
            }
            total += want;
            Some(want)
        })
        .collect()
}

/// The authoritative cause of one committed round's end.
///
/// This is the only cause state `Publish` keeps: [`End::Stop`] deliberately
/// collapses a device terminal id and a host stop string, while the profile
/// ledger needs them apart. The enum is one byte; a full ledger row is built
/// from it, the plan/length and the committed sidecar only while the profile
/// is on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommitCause {
    /// The round committed and the lane can run another one.
    Continuing,
    /// A device-visible terminal id ended the round (the terminal stays
    /// pending and is never content). If the same round also honored a host
    /// stop string, [`Self::StopString`] is reported instead: that is the
    /// actual publication path.
    Eos,
    /// A host stop string matched the published stream and truncated it. This
    /// takes precedence over a pending device terminal in the same round.
    StopString,
    /// Grammar completion ended the lane. The serving lane upgrades the
    /// cause after the grammar callback; the request parser decides later
    /// whether the wire finish is `stop` or `tool_calls`.
    Grammar,
    /// The output budget (`max_tokens`) is spent.
    Budget,
    /// The backed context window is full.
    Context,
    /// The device reported `status == 2` with no terminal token, no stop
    /// string and budget left. No `finish_reason` is invented for it.
    Device,
}

impl CommitCause {
    /// The legacy [`End`] the non-ledger callers consume, derived once from
    /// the authoritative cause.
    #[must_use]
    pub const fn end(self) -> Option<End> {
        match self {
            CommitCause::Continuing => None,
            CommitCause::Eos | CommitCause::StopString => Some(End::Stop),
            CommitCause::Grammar => Some(End::Grammar),
            CommitCause::Budget | CommitCause::Context => Some(End::Length),
            CommitCause::Device => Some(End::Device),
        }
    }
}

/// What a committed round published.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Publish {
    /// Content tokens appended to the lane's text, in order.
    pub published: Vec<u32>,
    /// Cumulative emitted token count in this round through each entry in
    /// [`Self::published`] (1-based index in the committed vector). Counts
    /// suppressed EOS ids sampled before a published token and excludes any
    /// trailing tokens or EOS ids committed after it, so host-stop truncation
    /// can remove post-stop EOS billing as well as post-stop content tokens.
    pub published_usage: Vec<usize>,
    /// The token the next round verifies first (the terminal token if done).
    pub pending: Option<u32>,
    /// Report fields for scheduling: offered and accepted draft counts.
    pub offered: usize,
    pub accepted: usize,
    /// Copy-sourced draft bitmask, for acceptance accounting by source.
    pub copy_mask: u32,
    /// Tokens this round contributes to the gated usage count: every emitted
    /// token up to and including the terminal the vector carries, or the whole
    /// emitted vector while it continues. Never the device tail past an honored
    /// stop. A terminal the record reports only in the pending slot is not an
    /// emitted token and adds nothing here; its round's `generated` did not
    /// advance for it either.
    pub usage: usize,
    /// Why the lane ended with this commit, or `None` while it continues.
    /// Derived once from [`Self::cause`]; `End::finish_reason` maps it to the
    /// non-MTP `finish_reason`.
    pub end: Option<End>,
    /// The authoritative end cause, kept compact for the profile ledger. It
    /// distinguishes EOS from a host stop string and the output budget from a
    /// full context, which [`End`] cannot.
    pub cause: CommitCause,
    /// The raw completion record's emitted count, before host clipping. The
    /// host-released count is `published.len()`; this raw count is the one
    /// fact about the frame that is gone once `commit_round` returns.
    pub device_emitted: usize,
}

impl Publish {
    /// An empty publication shell suitable for reuse across rounds with
    /// [`commit_round_into`].
    #[must_use]
    pub fn empty() -> Self {
        Self {
            published: Vec::new(),
            published_usage: Vec::new(),
            pending: None,
            offered: 0,
            accepted: 0,
            copy_mask: 0,
            usage: 0,
            end: None,
            cause: CommitCause::Continuing,
            device_emitted: 0,
        }
    }

    /// Emitted tokens from this round sampled after the `kept`-th published
    /// content token (`kept` in `1..=self.published.len()`), including any
    /// trailing EOS id committed after that boundary.
    #[must_use]
    pub fn suppressed_usage_after(&self, kept: usize) -> usize {
        if kept == 0 {
            return 0;
        }
        let used_through_stop = if self.published_usage.is_empty() {
            // Fast path: `commit_round` leaves `published_usage` unallocated
            // when no suppressed EOS preceded any published token, so the
            // 1-based emitted position of the `kept`-th published token is
            // identically `kept`.
            if kept > self.published.len() {
                return 0;
            }
            kept
        } else {
            let Some(&used) = self.published_usage.get(kept - 1) else {
                return 0;
            };
            used
        };
        self.usage.saturating_sub(used_through_stop)
    }
}

/// Why a lane ended, in the terms `finish_reason` needs.
///
/// Precedence inside `commit_round`: `Stop` (terminal id or stop string) beats
/// `Length` (budget), which beats `Device` (a `status == 2` with neither).
/// `Grammar` is set by [`Lane::note_grammar_complete`] after the commit that
/// completed the grammar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    /// A device-visible terminal id, or a host stop string.
    Stop,
    /// The output budget (`max_tokens`) is spent.
    Length,
    /// The grammar reported completion (`docs/59`).
    Grammar,
    /// The device reported finished (`status == 2`) with no terminal token, no
    /// stop string and budget left. `finish_reason` for it is a serving
    /// decision, so this type does not invent one.
    Device,
}

impl End {
    /// The `finish_reason` a non-MTP lane reports for this end, when the
    /// mapping is unambiguous: `stop` for a terminal id or a stop string,
    /// `length` for a spent budget or a full context.
    ///
    /// `Grammar` returns `None` although the schema case is `stop`
    /// (`docs/59:87`): the same completion is `tool_calls` when the request
    /// declares tools, and the model cannot see the request. `Device` returns
    /// `None` for the same reason — S2/S4 map both against the measured
    /// non-MTP path rather than this type guessing.
    pub fn finish_reason(self) -> Option<&'static str> {
        match self {
            End::Stop => Some("stop"),
            End::Length => Some("length"),
            End::Grammar | End::Device => None,
        }
    }
}

/// Earliest occurrence of any non-empty stop string in `stream`, as a start
/// index. Empty stop strings match nothing: a zero-length stop would truncate
/// every round. Ordered matching across token and round boundaries is what
/// keeps multi-token stops honest (`docs/mtp-design.md`, host stops).
pub fn earliest_stop(stream: &[u32], stops: &[Vec<u32>]) -> Option<usize> {
    if stream.is_empty() || stops.is_empty() {
        return None;
    }
    // Fast path for the common 1..=4 non-empty stop strings (OpenAI caps
    // `stop` at 4): scan `stream` once in 8-token chunks checking all first
    // tokens simultaneously, returning on the earliest full match.
    let mut active: [&[u32]; 4] = [&[]; 4];
    let mut active_len = 0usize;
    let mut overflow = false;
    for stop in stops {
        if stop.is_empty() || stop.len() > stream.len() {
            continue;
        }
        if active_len < 4 {
            active[active_len] = stop.as_slice();
            active_len += 1;
        } else {
            overflow = true;
            break;
        }
    }
    if active_len == 0 {
        return None;
    }
    if !overflow {
        let active = &active[..active_len];
        let min_len = active.iter().map(|s| s.len()).min().unwrap_or(1);
        let max_limit = stream.len() + 1 - min_len;
        let f0 = active[0][0];
        let f1 = if active_len > 1 { active[1][0] } else { f0 };
        let f2 = if active_len > 2 { active[2][0] } else { f0 };
        let f3 = if active_len > 3 { active[3][0] } else { f0 };
        let check_at = |start: usize| -> bool {
            let tok = stream[start];
            for stop in active {
                if stop[0] == tok
                    && start + stop.len() <= stream.len()
                    && stream[start + 1..start + stop.len()] == stop[1..]
                {
                    return true;
                }
            }
            false
        };
        let mut base = 0usize;
        while base + 8 <= max_limit {
            let chunk = &stream[base..base + 8];
            let mut hit = false;
            for &t in chunk {
                hit |= (t == f0) | (t == f1) | (t == f2) | (t == f3);
            }
            if hit {
                for (offset, &t) in chunk.iter().enumerate() {
                    if ((t == f0) | (t == f1) | (t == f2) | (t == f3)) && check_at(base + offset) {
                        return Some(base + offset);
                    }
                }
            }
            base += 8;
        }
        for (offset, &t) in stream[base..max_limit].iter().enumerate() {
            if ((t == f0) | (t == f1) | (t == f2) | (t == f3)) && check_at(base + offset) {
                return Some(base + offset);
            }
        }
        return None;
    }

    let mut best: Option<usize> = None;
    for stop in stops {
        if stop.is_empty() || stop.len() > stream.len() {
            continue;
        }
        let max_start = stream.len() - stop.len();
        let limit = match best {
            Some(b) => b.min(max_start + 1),
            None => max_start + 1,
        };
        if limit == 0 {
            break;
        }
        let first = stop[0];
        let rest = &stop[1..];
        let mut pos = 0;
        while pos < limit {
            let Some(rel) = stream[pos..limit].iter().position(|&t| t == first) else {
                break;
            };
            let start = pos + rel;
            if rest.is_empty() || stream[start + 1..start + 1 + rest.len()] == *rest {
                best = Some(start);
                break;
            }
            pos = start + 1;
        }
    }
    best
}

fn stop_strings_meta(stops: &[Vec<u32>]) -> (usize, u64) {
    let mut max_len = 0usize;
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for stop in stops {
        if stop.is_empty() {
            continue;
        }
        max_len = max_len.max(stop.len());
        for b in (stop.len() as u64).to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
        for &tok in stop {
            for b in tok.to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01B3);
            }
        }
    }
    if max_len > 0 && h == 0 {
        h = 1;
    }
    (max_len, h)
}

#[inline]
fn is_eos_token(eos_ids: &[u32], token: u32) -> bool {
    match eos_ids {
        [] => false,
        [a] => token == *a,
        [a, b] => token == *a || token == *b,
        _ => eos_ids.contains(&token),
    }
}

/// Host-side commit of one round: validate the record against the graph and
/// the lane, then advance the lane by exactly the emitted prefix.
///
/// `pending_word` is the device's `request_pending_token` slot read after the
/// round. Packages differ in whether the terminal token rides the record
/// vector (ABI-4 letter) or only the pending slot (measured on the dense
/// packages ember serves today, `session.rs` `read_record_tokens`); the
/// commit accepts both without ever publishing a terminal token as content.
///
/// On [`Err`] the lane is untouched: the round is refused whole, which is the
/// rollback contract — a rejected or faulty draft can reach neither text nor
/// committed state, and no snapshot cursor moves.
pub fn commit_round(
    lane: &mut Lane,
    limits: &Limits,
    graph: &SpecGraph,
    planned: usize,
    record: &Record,
    pending_word: i64,
) -> Result<Publish, RoundFault> {
    let mut out = Publish::empty();
    commit_round_into(lane, limits, graph, planned, record, pending_word, &mut out)?;
    Ok(out)
}

/// [`commit_round`] writing into a caller-owned [`Publish`] scratch buffer so
/// steady-state rounds reuse `out.published` (and `out.published_usage` when
/// suppressed terminals occur) with zero per-round heap allocations.
///
/// On [`Err`] both `lane` and `out` are left untouched.
pub fn commit_round_into(
    lane: &mut Lane,
    limits: &Limits,
    graph: &SpecGraph,
    planned: usize,
    record: &Record,
    pending_word: i64,
    out: &mut Publish,
) -> Result<(), RoundFault> {
    record.check().map_err(RoundFault::Malformed)?;
    if record.generation != lane.generation {
        return Err(RoundFault::Epoch {
            record: record.generation,
            lane: lane.generation,
        });
    }
    if lane.is_finished() || lane.pending.is_none() {
        return Err(RoundFault::NoTransition);
    }
    if let Some(last) = lane.last_sequence {
        if record.sequence <= last {
            return Err(RoundFault::Sequence {
                record: record.sequence,
                last,
            });
        }
    }
    if record.status == 0 {
        return Err(RoundFault::Inactive);
    }
    if record.error != 0 {
        return Err(RoundFault::Device { code: record.error });
    }
    if record.status == 3 {
        // `error == 0` is success in the record's own word 6. A status-3 row
        // with no code is a device-side suppression, not `device error 0`.
        return Err(RoundFault::Suppressed {
            status: record.status,
            emitted: record.emitted,
        });
    }
    if record.width != graph.width {
        return Err(RoundFault::Width {
            record: record.width,
            graph: graph.width,
        });
    }
    if (lane.grammar || lane.stop_strings.iter().any(|s| !s.is_empty())) && record.emitted > 1 {
        return Err(RoundFault::WidthOne {
            emitted: record.emitted,
        });
    }
    if record.offered > graph.drafts {
        return Err(RoundFault::Offered {
            offered: record.offered,
            drafts: graph.drafts,
        });
    }
    if record.offered + 1 > planned || record.emitted > planned {
        return Err(RoundFault::BeyondPlan {
            emitted: record.emitted,
            offered: record.offered,
            planned,
        });
    }
    if record.emitted == 0 {
        // A live submitted lane always emits at least its pending input's
        // sample; zero means the device suppressed the round. Word 6 is zero
        // (success), so this is its own typed fault, never `device error 0`.
        return Err(RoundFault::Suppressed {
            status: record.status,
            emitted: 0,
        });
    }
    if record.accepted != record.emitted && record.accepted + 1 != record.emitted {
        return Err(RoundFault::AcceptedCount {
            accepted: record.accepted,
            emitted: record.emitted,
        });
    }
    let consumed_delta = record.consumed - lane.consumed as i64;
    if consumed_delta != record.emitted as i64 {
        return Err(RoundFault::ConsumedDelta {
            delta: consumed_delta,
            emitted: record.emitted,
        });
    }
    let generated_delta = record.generated - lane.generated as i64;
    if generated_delta != record.emitted as i64 {
        return Err(RoundFault::GeneratedDelta {
            delta: generated_delta,
            emitted: record.emitted,
        });
    }
    let remaining = lane.remaining(limits);
    if record.emitted > remaining {
        return Err(RoundFault::BudgetOverflow {
            emitted: record.emitted,
            remaining,
        });
    }
    if record.consumed as usize > limits.context_tokens {
        return Err(RoundFault::ContextOverflow {
            consumed: record.consumed,
            context: limits.context_tokens,
        });
    }
    // Field 13 is this completion's committed cursor: `max(consumed - lag, 0)`
    // over the record's own consumed count, or -1 without a draft cache. After
    // a successful commit it equals `lane.draft_cursor(limits)`.
    let expected_cursor = match limits.lag_tokens {
        Some(lag) => record.consumed.saturating_sub(lag as i64),
        None => -1,
    };
    if record.draft_cursor != expected_cursor {
        return Err(RoundFault::DraftCursor {
            record: record.draft_cursor,
            expected: expected_cursor,
        });
    }

    // Single pass over `record.vector()` validating vocabulary bounds and
    // terminal accounting without allocating an intermediate `Vec<u32>`.
    // `OutOfVocab` returns immediately while `first_inner_terminal` is
    // deferred until after the loop, preserving exact fault precedence.
    let raw_vector = record.vector();
    let vec_len = raw_vector.len();
    let device_eos = device_eos_count(limits) > 0;
    let base = lane.generated;
    let vocab = limits.vocab;
    let eos_ids = limits.eos_ids.as_slice();
    let mut first_inner_terminal: Option<usize> = None;
    let mut terminated: Option<(usize, u32)> = None;
    let mut any_suppressed_eos = false;
    let mut last_is_eos = false;
    for (i, &raw) in raw_vector.iter().enumerate() {
        let token = raw as u32;
        if token >= vocab {
            return Err(RoundFault::OutOfVocab { token, vocab });
        }
        if is_eos_token(eos_ids, token) {
            if i + 1 == vec_len {
                last_is_eos = true;
            }
            if terminated.is_none() && first_inner_terminal.is_none() {
                if device_eos && i + 1 != vec_len {
                    first_inner_terminal = Some(i);
                } else if limits.eos.suppresses(base + i) {
                    // Committed and counted as an ordinary token, never
                    // content; the lane continues past it and the last one
                    // stays pending as the next input.
                    any_suppressed_eos = true;
                } else {
                    terminated = Some((i, token));
                }
            }
        }
    }
    if let Some(at) = first_inner_terminal {
        return Err(RoundFault::InnerTerminal { at });
    }
    // Dense packages report the terminal token only through the pending slot.
    // That word is the sample after the vector and is never counted in
    // `generated` (the delta check above), so a round that spent the output
    // budget leaves it beyond the request: the end is `length` whatever the
    // word says. Reading it there would also let one rank's stale copy of the
    // word decide the finish alone (#998).
    let pending_terminal = terminated.is_none()
        && record.status == 2
        && (record.generated as usize) < limits.max_new_tokens
        && pending_word >= 0
        && is_eos_token(eos_ids, pending_word as u32);
    // A status-2 row whose last emitted token is a suppressed terminal is a
    // continued lane, not a device-only finish: the terminal is the next input.
    let suppressed_terminal = terminated.is_none()
        && (pending_terminal || last_is_eos)
        && limits
            .eos
            .suppresses(base + record.emitted.saturating_sub(1));

    let content_end = terminated.map_or(vec_len, |(at, _)| at);
    // Gated usage counts what the request generated through its honored stop:
    // every content token, every suppressed terminal, and the ending terminal,
    // but never the device-committed tail after it. Dense
    // `extend_answer_with` stops counting at the same element.
    let usage = terminated.map_or(record.emitted, |(at, _)| at + 1);
    out.published.clear();
    out.published_usage.clear();
    if !any_suppressed_eos {
        // Common path: no suppressed EOS preceded `content_end`, so every
        // token in `raw_vector[..content_end]` is content and its 1-based
        // usage index is identically `pos + 1`. Leave `out.published_usage`
        // empty (zero heap allocation); `Publish::suppressed_usage_after`
        // handles the empty fast path identically.
        out.published.reserve(content_end);
        for &raw in &raw_vector[..content_end] {
            out.published.push(raw as u32);
        }
    } else {
        out.published.reserve(content_end);
        out.published_usage.reserve(content_end);
        for (at, &raw) in raw_vector[..content_end].iter().enumerate() {
            let token = raw as u32;
            // A suppressed terminal is committed but is not content, exactly as
            // the dense ladder counts it and never appends it.
            if !is_eos_token(eos_ids, token) {
                out.published.push(token);
                out.published_usage.push(at + 1);
            }
        }
    }
    let device_stop_matched = (terminated.is_some() || pending_terminal) && !suppressed_terminal;
    let mut host_stop_matched = false;

    // Host stop strings: matched on the published stream across round
    // boundaries. The device has already committed this round, so a match ends
    // the request and the matched tail is withheld from publication —
    // including tokens an earlier round already published. A host truncation
    // never rolls the device's committed counters back.
    // All fallible checks have already returned above, so append in place and
    // scan directly without cloning the whole prefix every round.
    let prev_len = lane.text.len();
    lane.text.extend_from_slice(&out.published);
    if !lane.stop_strings.is_empty() {
        let (max_stop_len, fp) = stop_strings_meta(&lane.stop_strings);
        if max_stop_len > 0 {
            let scan_start = if lane.stop_clean_fp == fp && lane.stop_clean_len <= prev_len {
                lane.stop_clean_len.saturating_sub(max_stop_len - 1)
            } else {
                0
            };
            if let Some(rel) = earliest_stop(&lane.text[scan_start..], &lane.stop_strings) {
                let keep = scan_start + rel;
                let keep_text = keep.min(prev_len);
                lane.text.truncate(keep);
                out.published.truncate(keep - keep_text);
                if !out.published_usage.is_empty() {
                    out.published_usage.truncate(out.published.len());
                }
                host_stop_matched = true;
                lane.stop_clean_len = keep;
                lane.stop_clean_fp = fp;
            } else {
                lane.stop_clean_len = lane.text.len();
                lane.stop_clean_fp = fp;
            }
        }
    }

    let next_pending = terminated
        .map(|(_, token)| token)
        .or_else(|| raw_vector.last().map(|&raw| raw as u32))
        .or(lane.pending);
    lane.consumed = record.consumed as usize;
    lane.generated = record.generated as usize;
    lane.usage += usage;
    lane.pending = if pending_terminal {
        Some(pending_word as u32)
    } else {
        next_pending
    };
    lane.last_sequence = Some(record.sequence);
    // One authoritative cause, then one `End` derivation. Keep the causes
    // apart instead of re-deriving them from `End::Stop`: a device terminal is
    // not a host stop string, and the output budget is not a full context
    // window. The row's remaining counters are built only when the profile is
    // on; `commit_round` stores just this compact cause and the raw frame
    // count.
    let cause = if host_stop_matched {
        // The host path actually truncated the publication. If the pending
        // word also held a terminal id, that device word did not decide the
        // end the client saw.
        CommitCause::StopString
    } else if device_stop_matched {
        CommitCause::Eos
    } else if lane.remaining(limits) == 0 {
        CommitCause::Budget
    } else if lane.consumed >= limits.context_tokens {
        CommitCause::Context
    } else if record.status == 2 && !suppressed_terminal {
        // A status-2 record that carried a suppressed terminal is a continued
        // lane, not a device-only finish: the terminal is the next input.
        CommitCause::Device
    } else {
        CommitCause::Continuing
    };
    let end = cause.end();
    lane.end = end;
    out.pending = lane.pending;
    out.offered = record.offered;
    out.accepted = record.accepted;
    out.copy_mask = record.copy_mask;
    out.usage = usage;
    out.end = end;
    out.cause = cause;
    out.device_emitted = record.emitted;
    Ok(())
}

/// The device-side oracle: how a correct captured program answers one round.
///
/// `drafts` are the offered proposal ids (already staged through the PLE
/// mailbox or a native MTP head), `accepted` of them survive verification,
/// and `sample` is the target's own next token after the last accepted
/// position — the guaranteed emitted token. The oracle performs the
/// device-visible clipping (terminal ids, output budget) and the counter
/// arithmetic; [`commit_round`] must accept everything it produces and
/// nothing else.
#[derive(Clone, Debug)]
pub struct DeviceLane {
    pub generation: i64,
    pub sequence: i64,
    pub consumed: usize,
    pub generated: usize,
    pub pending: u32,
    pub finished: bool,
    /// `Some(lag)` when the package declares a draft cache; `None` reports -1.
    pub lag_tokens: Option<usize>,
}

impl DeviceLane {
    /// The device state after admission: prompt consumed, and the one token
    /// the prefill launch already emitted and counted (`generated = 1`).
    ///
    /// The draft-cache lag comes from the same [`Limits`] the host validates
    /// field 13 against, never from a default: gb202's real lag is **not** in
    /// the portable artifacts (`helios/model-contract.md` declares the cursor
    /// rule, not the value), and an oracle that guessed `Some(1)` would refuse
    /// every record of a `None` package with `DraftCursor` — or hide a wrong
    /// value instead of testing it.
    pub fn new(
        generation: i64,
        sequence: i64,
        prompt_tokens: usize,
        pending: u32,
        limits: &Limits,
    ) -> Self {
        Self {
            generation,
            sequence,
            consumed: prompt_tokens,
            generated: 1,
            pending,
            finished: false,
            lag_tokens: limits.lag_tokens,
        }
    }

    fn eos_clip(&self, vector: &[u32], eos: &[u32], remaining: usize) -> usize {
        let mut t = vector.len().min(remaining);
        for (i, tok) in vector.iter().enumerate() {
            if eos.contains(tok) {
                t = t.min(i + 1);
            }
        }
        t
    }

    /// This lane's own record for a round it is not part of: status 0, no
    /// vector, current counters.
    pub fn inactive_record(&self, width: usize) -> Record {
        let tokens = vec![-1i64; width.max(ABI4_RECORD_TOKENS)];
        Record {
            generation: self.generation,
            sequence: self.sequence,
            consumed: self.consumed as i64,
            generated: self.generated as i64,
            sampled: -1,
            status: 0,
            error: 0,
            emitted: 0,
            offered: 0,
            accepted: 0,
            copy_mask: 0,
            draft_cursor: match self.lag_tokens {
                None => -1,
                Some(_) => 0,
            },
            width,
            tokens,
        }
    }

    /// Run one round of width `graph.width` on this lane and produce its
    /// completion record. A finished lane, and a lane already at its output
    /// budget, execute no transition and answer inactive (status 0), the way
    /// an unsubmitted slot reads (`docs/mtp-design.md`: "Requests already at
    /// their limit execute no state transition").
    pub fn round(
        &mut self,
        graph: &SpecGraph,
        limits: &Limits,
        drafts: &[u32],
        accepted: usize,
        sample: u32,
    ) -> Record {
        let eos_count = device_eos_count(limits);
        self.round_with_eos_count(graph, limits, drafts, accepted, sample, eos_count)
    }

    /// Run one round with an explicit staged `admission_eos_count`.
    ///
    /// [`Self::round`] derives it from the request policy. This entry point
    /// exists so a test can model a launch that staged the full list -- the
    /// pre-fix spelling that clips a pending stop id at element zero.
    pub fn round_with_eos_count(
        &mut self,
        graph: &SpecGraph,
        limits: &Limits,
        drafts: &[u32],
        accepted: usize,
        sample: u32,
        eos_count: usize,
    ) -> Record {
        let remaining = limits.max_new_tokens.saturating_sub(self.generated);
        if self.finished || remaining == 0 {
            return self.inactive_record(graph.width);
        }
        // A rectangular program draws at most `D` proposals; a caller that
        // passes more is asking for a shape the capture does not have.
        let offered = drafts.len().min(graph.drafts);
        let accepted = accepted.min(offered);
        // The device keeps the package's stop ids active unless the host
        // staged `admission_eos_count = 0` (`device_eos_count`). With them
        // active, the verification vector starts at the pending input, so a
        // pending stop id clips at element zero and the graph answers a
        // zero-emission terminal -- the state the host can only refuse.
        let eos_active = eos_count > 0;
        if eos_active && limits.eos_ids.contains(&self.pending) {
            self.sequence += 1;
            let mut record = self.inactive_record(graph.width);
            record.sequence = self.sequence;
            record.status = 2;
            record.emitted = 0;
            return record;
        }
        let mut vector: Vec<u32> = drafts[..accepted].to_vec();
        vector.push(sample);
        let t = if eos_active {
            self.eos_clip(&vector, &limits.eos_ids, remaining)
        } else {
            vector.len().min(remaining)
        }
        .max(1);
        let emitted: Vec<u32> = vector[..t].to_vec();
        let terminal_before = self.generated + t - 1;
        let terminal = eos_active
            && limits.eos_ids.contains(emitted.last().unwrap())
            && !limits.eos.suppresses(terminal_before);
        self.consumed += t;
        self.generated += t;
        self.pending = *emitted.last().unwrap();
        self.finished = terminal || self.generated >= limits.max_new_tokens;
        self.sequence += 1;
        let mut tokens = vec![-1i64; graph.width.max(ABI4_RECORD_TOKENS)];
        for (i, tok) in emitted.iter().enumerate() {
            tokens[i] = *tok as i64;
        }
        Record {
            generation: self.generation,
            sequence: self.sequence,
            consumed: self.consumed as i64,
            generated: self.generated as i64,
            sampled: tokens[t - 1],
            status: if self.finished { 2 } else { 1 },
            error: 0,
            emitted: t,
            offered,
            accepted: accepted.min(t),
            copy_mask: 0,
            draft_cursor: match self.lag_tokens {
                Some(lag) => self.consumed.saturating_sub(lag) as i64,
                None => -1,
            },
            width: graph.width,
            tokens,
        }
    }
}

#[cfg(test)]
#[rustfmt::skip]
mod tests;

#[cfg(test)]
mod incremental_stop_tests {
    use super::*;

    fn test_limits() -> Limits {
        Limits {
            max_new_tokens: 1_024,
            context_tokens: 2_048,
            eos_ids: vec![2],
            eos: EosPolicy::default(),
            lag_tokens: None,
            vocab: 100_000,
        }
    }

    #[test]
    fn incremental_stop_cursor_matches_fresh_scan_including_boundaries_and_mutations() {
        let graph = SpecGraph::from_name("speculative1x1").unwrap();
        let limits = test_limits();
        let stops = vec![
            vec![500, 501, 502],
            vec![600, 601, 602, 603],
            vec![700],
            Vec::new(),
        ];

        // Part 1: partial prefixes across round boundaries, then real match spanning 4 rounds.
        let mut dev = DeviceLane::new(1, 1, 16, 10, &limits);
        let mut inc = Lane::admit(1, 16, 10, &limits);
        inc.last_sequence = Some(1);
        inc.stop_strings = stops.clone();
        let mut oracle = inc.clone();

        let tokens = [
            11, 500, 501, 12, 600, 601, 602, 13, 14, 15, 600, 601, 602, 603,
        ];
        for &tok in &tokens {
            let rec = dev.round(&graph, &limits, &[], 0, tok);
            let out_inc = commit_round(&mut inc, &limits, &graph, 1, &rec, -1).unwrap();
            // Force a fresh scan on the oracle every round by resetting its private cursor.
            oracle.stop_clean_len = 0;
            oracle.stop_clean_fp = 0;
            let out_ref = commit_round(&mut oracle, &limits, &graph, 1, &rec, -1).unwrap();
            assert_eq!(out_inc, out_ref);
            assert_eq!(inc, oracle);
            if inc.is_finished() {
                break;
            }
        }
        assert_eq!(inc.end, Some(End::Stop));
        assert_eq!(
            inc.text,
            vec![10, 11, 500, 501, 12, 600, 601, 602, 13, 14, 15]
        );

        // Part 2: mutating stop_strings mid-generation invalidates the fingerprint and
        // detects a stop already present earlier in `lane.text`.
        let mut dev2 = DeviceLane::new(2, 1, 16, 20, &limits);
        let mut ln = Lane::admit(2, 16, 20, &limits);
        ln.last_sequence = Some(1);
        ln.stop_strings = vec![vec![999, 998]];
        for &tok in &[21u32, 22, 23, 24] {
            let rec = dev2.round(&graph, &limits, &[], 0, tok);
            commit_round(&mut ln, &limits, &graph, 1, &rec, -1).unwrap();
        }
        assert_eq!(ln.stop_clean_len, 5);
        // Now change stop_strings to match [21, 22] earlier in the prefix.
        ln.stop_strings = vec![vec![21, 22]];
        let rec = dev2.round(&graph, &limits, &[], 0, 25);
        let out = commit_round(&mut ln, &limits, &graph, 1, &rec, -1).unwrap();
        assert_eq!(out.cause, CommitCause::StopString);
        assert_eq!(ln.text, vec![20]);

        // Part 3: truncating `lane.text` resets the cursor safely, and `PartialEq`
        // ignores internal stop-cursor fields.
        let mut dev3 = DeviceLane::new(3, 1, 16, 30, &limits);
        let mut a = Lane::admit(3, 16, 30, &limits);
        a.last_sequence = Some(1);
        a.stop_strings = vec![vec![800, 801]];
        let r1 = dev3.round(&graph, &limits, &[], 0, 31);
        commit_round(&mut a, &limits, &graph, 1, &r1, -1).unwrap();
        let mut b = a.clone();
        b.stop_clean_len = 0;
        b.stop_clean_fp = 0;
        assert_eq!(a, b);

        // Move and restore text preserve both tokens and cursor.
        let mut moved = a.clone_moving_text();
        assert!(a.text.is_empty());
        assert_eq!(moved.text, vec![30, 31]);
        a.restore_moved_text(&mut moved);
        assert_eq!(a.text, vec![30, 31]);
        assert!(moved.text.is_empty());

        a.text.truncate(1);
        let r2 = dev3.round(&graph, &limits, &[], 0, 800);
        commit_round(&mut a, &limits, &graph, 1, &r2, -1).unwrap();
        let r3 = dev3.round(&graph, &limits, &[], 0, 801);
        let out3 = commit_round(&mut a, &limits, &graph, 1, &r3, -1).unwrap();
        assert_eq!(out3.cause, CommitCause::StopString);
        assert_eq!(a.text, vec![30]);
    }

    #[test]
    fn commit_round_into_reuses_buffers_and_preserves_usage_and_fault_precedence() {
        let graph = SpecGraph::from_name("speculative1x6").unwrap();
        let mut limits = test_limits();
        limits.eos_ids = vec![2, 3];

        // 1. Steady-state round: zero-alloc `published_usage` fast path & exact
        // `suppressed_usage_after` semantics for normal and trailing-EOS rounds.
        let mut dev = DeviceLane::new(1, 1, 16, 10, &limits);
        let mut lane_a = Lane::admit(1, 16, 10, &limits);
        lane_a.last_sequence = Some(1);
        let mut lane_b = lane_a.clone();
        let mut scratch = Publish::empty();

        let rec1 = dev.round(&graph, &limits, &[11, 12, 13, 14, 15], 3, 16);
        let out_a = commit_round(&mut lane_a, &limits, &graph, 6, &rec1, rec1.sampled).unwrap();
        commit_round_into(
            &mut lane_b,
            &limits,
            &graph,
            6,
            &rec1,
            rec1.sampled,
            &mut scratch,
        )
        .unwrap();
        assert_eq!(out_a, scratch);
        assert_eq!(lane_a, lane_b);
        assert!(scratch.published_usage.is_empty());
        assert_eq!(scratch.published, vec![11, 12, 13, 16]);
        assert_eq!(scratch.suppressed_usage_after(0), 0);
        assert_eq!(scratch.suppressed_usage_after(2), 2);
        assert_eq!(scratch.suppressed_usage_after(4), 0);
        assert_eq!(scratch.suppressed_usage_after(5), 0);

        // Trailing honored EOS: `published_usage` still empty; trailing EOS billed via `usage`.
        let rec2 = dev.round(&graph, &limits, &[20, 21, 22], 2, 2);
        commit_round_into(
            &mut lane_b,
            &limits,
            &graph,
            6,
            &rec2,
            rec2.sampled,
            &mut scratch,
        )
        .unwrap();
        assert!(scratch.published_usage.is_empty());
        assert_eq!(scratch.published, vec![20, 21]);
        assert_eq!(scratch.usage, 3);
        assert_eq!(scratch.suppressed_usage_after(1), 2);
        assert_eq!(scratch.suppressed_usage_after(2), 1);
        assert_eq!(scratch.suppressed_usage_after(3), 0);

        // 2. Suppressed EOS inside the vector populates `published_usage` and
        // reports exact non-identity usage offsets.
        let mut min_limits = limits.clone();
        min_limits.eos = EosPolicy::new(false, 4);
        let mut dev_s = DeviceLane::new(2, 1, 16, 10, &min_limits);
        let mut lane_s = Lane::admit(2, 16, 10, &min_limits);
        lane_s.last_sequence = Some(1);
        // generated = 1 -> pos 0 is gen 1 (suppressed), pos 1 is gen 2 (suppressed),
        // pos 2 is gen 3 (suppressed EOS), pos 3 is gen 4 (honored EOS).
        let rec_s = dev_s.round(&graph, &min_limits, &[30, 2, 31, 3], 3, 2);
        commit_round_into(
            &mut lane_s,
            &min_limits,
            &graph,
            6,
            &rec_s,
            rec_s.sampled,
            &mut scratch,
        )
        .unwrap();
        assert_eq!(scratch.published, vec![30, 31]);
        assert_eq!(scratch.published_usage, vec![1, 3]);
        assert_eq!(scratch.usage, 4);
        assert_eq!(scratch.suppressed_usage_after(1), 3);
        assert_eq!(scratch.suppressed_usage_after(2), 1);

        // 3. Fault precedence: `OutOfVocab` beats an earlier `InnerTerminal`,
        // leaving both `lane` and `out` completely untouched on `Err`.
        let mut lane_err = Lane::admit(3, 16, 10, &limits);
        lane_err.last_sequence = Some(1);
        let lane_before = lane_err.clone();
        let scratch_before = scratch.clone();
        let bad_rec = Record {
            generation: 3,
            sequence: 2,
            consumed: 19,
            generated: 4,
            sampled: i64::from(limits.vocab + 5),
            status: 1,
            error: 0,
            emitted: 3,
            offered: 2,
            accepted: 2,
            copy_mask: 0,
            draft_cursor: -1,
            width: 6,
            tokens: padded_tokens(8, &[2, 40, i64::from(limits.vocab + 5)]),
        };
        assert_eq!(
            commit_round_into(
                &mut lane_err,
                &limits,
                &graph,
                6,
                &bad_rec,
                bad_rec.sampled,
                &mut scratch,
            ),
            Err(RoundFault::OutOfVocab {
                token: limits.vocab + 5,
                vocab: limits.vocab,
            })
        );
        assert_eq!(lane_err, lane_before);
        assert_eq!(scratch, scratch_before);
    }
}
