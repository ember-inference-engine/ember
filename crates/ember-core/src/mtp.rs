//! Speculative (MTP) round state machine — the pure model behind.
//!
//! This module is a design artifact for wave-2 speculative decoding
//! . It contains no CUDA, no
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
//! - (upstream): "a speculative round is a state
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
//! integration slices. Nothing here claims a speedup.
//!
//! The device side is modelled by [`device_round`], an oracle that emits
//! records by the same rules. A GPU slice can diff real completion records
//! against this oracle; the host side ([`commit_round`]) is what turns a
//! record into published text and lane state.

pub mod abi4;
pub mod metrics;
pub mod round;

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
    /// with every extent named. Widths live in `1..=8` per ABI 5/6; `D <= W`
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
            if batch == 0 || !(1..=8).contains(&width) || drafts > width {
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
        if batch == 0 || !(1..=8).contains(&width) {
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
}

/// Whether a graph name claims speculative semantics in either accepted
/// spelling (`speculative{B}x{W}[p{P}]` and
/// `packed-speculative{B}x{W}-drafts{D}-tokens{P}`). Classifiers must use
/// this, not a `speculative` prefix test, or the packed spelling silently
/// falls out of the ladder, the sampling classification and the replay list.
#[must_use]
pub fn is_speculative_name(name: &str) -> bool {
    name.starts_with("speculative") || name.starts_with("packed-speculative")
}

/// Words before a completion record's emitted-id vector: the eight-word
/// header and fields 8..15 (emitted, offered, accepted, copy mask, two
/// reserved words, draft cursor and verification width).
pub const RECORD_FIELD_WORDS: usize = 16;

/// Most token slots a completion record can carry. ABI-4 writes eight; an
/// ABI-6 package declares its own `T` in `Execution.completion_token_capacity`
/// and writes `16 + T` words, with `T` in `1..=8` because field 15's
/// verification width is itself bounded by eight.
pub const MAX_RECORD_TOKENS: usize = 8;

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
                "record has {n} words; a completion row is 16 + T words for T in 1..=8 \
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
            RecordFault::BadWidth(v) => write!(f, "verification width {v} is not 1..=8"),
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
/// `Execution.completion_token_capacity`: `16 + T` words, `T` in `1..=8`.
/// [`Record::from_words`] stays the strict 24-word ABI-4 constructor;
/// [`Record::from_row_words`] accepts any ABI-6 row and pads the host-side
/// vector to eight slots with `-1`.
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
    pub tokens: [i64; 8],
}

impl Record {
    /// Decode and structurally validate one 24-word ABI-4 record.
    ///
    /// This is the strict ABI-4 constructor: the row layout is part of the
    /// format, so a shorter ABI-6 row is refused here rather than guessed at.
    /// A caller holding a `16 + T` row uses [`Record::from_row_words`].
    pub fn from_words(w: &[i64]) -> Result<Self, RecordFault> {
        if w.len() != RECORD_FIELD_WORDS + MAX_RECORD_TOKENS {
            return Err(RecordFault::WrongWordCount(w.len()));
        }
        Self::from_row_words(w)
    }

    /// Decode and structurally validate one `16 + T` completion record.
    ///
    /// `T` is read from the row length: `w.len() - 16`, in `1..=8`. Fields
    /// 0..=15 are common to ABI-4 and ABI-6; `w[16..]` is the emitted-id
    /// vector, which is padded to the host record's eight slots with `-1`.
    /// A field-15 width past the row's slot count is refused: the round could
    /// not have written the ids the record claims to verify.
    pub fn from_row_words(w: &[i64]) -> Result<Self, RecordFault> {
        let capacity = w
            .len()
            .checked_sub(RECORD_FIELD_WORDS)
            .filter(|capacity| (1..=MAX_RECORD_TOKENS).contains(capacity))
            .ok_or(RecordFault::WrongWordCount(w.len()))?;
        if w[12] != -1 {
            return Err(RecordFault::ReservedNotMinusOne(w[12]));
        }
        for i in [7usize, 14] {
            if w[i] != 0 {
                return Err(RecordFault::ReservedNotZero(i, w[i]));
            }
        }
        if !(0..=3).contains(&w[5]) {
            return Err(RecordFault::BadStatus(w[5]));
        }
        if !(1..=8).contains(&w[15]) {
            return Err(RecordFault::BadWidth(w[15]));
        }
        let width = w[15] as usize;
        if width > capacity {
            return Err(RecordFault::WidthExceedsCapacity { width, capacity });
        }
        if !(0..=8).contains(&w[8]) || w[8] as usize > width {
            return Err(RecordFault::BadEmitted(w[8]));
        }
        let offered = w[9];
        if !(0..=width as i64 - 1).contains(&offered) {
            return Err(RecordFault::BadOffered(offered));
        }
        if w[10] < 0 {
            return Err(RecordFault::BadAccepted(w[10]));
        }
        // Field 11 is a 32-bit bitmask stored in a 64-bit word. Casting with `as`
        // would silently truncate a high bit (for example `1 << 32` to zero) and
        // accept a mask that names drafts the round never offered.
        let copy_mask = u32::try_from(w[11]).map_err(|_| RecordFault::CopyMaskOutOfRange(w[11]))?;
        let mut tokens = [-1i64; MAX_RECORD_TOKENS];
        tokens[..capacity].copy_from_slice(&w[RECORD_FIELD_WORDS..]);
        let rec = Self {
            generation: w[0],
            sequence: w[1],
            consumed: w[2],
            generated: w[3],
            sampled: w[4],
            status: w[5],
            error: w[6],
            emitted: w[8] as usize,
            offered: offered as usize,
            accepted: w[10] as usize,
            copy_mask,
            draft_cursor: w[13],
            width,
            tokens,
        };
        rec.check()?;
        Ok(rec)
    }

    /// The structural invariants a record must satisfy once decoded. Split from
    /// [`Record::from_words`] so a directly constructed record (an oracle, a
    /// test, a captured replay) cannot skip them.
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
        if !(1..=8).contains(&self.width) {
            return Err(RecordFault::BadWidth(self.width as i64));
        }
        if self.emitted > self.width || self.emitted > 8 {
            return Err(RecordFault::BadEmitted(self.emitted as i64));
        }
        if self.offered > self.width - 1 {
            return Err(RecordFault::BadOffered(self.offered as i64));
        }
        if self.accepted > self.offered || self.accepted > self.emitted {
            return Err(RecordFault::BadAccepted(self.accepted as i64));
        }
        if self.offered < 32 && self.copy_mask >> self.offered != 0 {
            return Err(RecordFault::BadCopyMask(self.copy_mask));
        }
        for (at, token) in self.tokens[..self.emitted].iter().enumerate() {
            if *token < 0 {
                return Err(RecordFault::BadToken { at, token: *token });
            }
        }
        for token in &self.tokens[self.emitted..] {
            if *token != -1 {
                return Err(RecordFault::VectorNotPadded);
            }
        }
        let last = if self.emitted == 0 {
            -1
        } else {
            self.tokens[self.emitted - 1]
        };
        if self.sampled != last {
            return Err(RecordFault::SampledNotLastVector);
        }
        if self.draft_cursor < -1 {
            return Err(RecordFault::BadDraftCursor(self.draft_cursor));
        }
        Ok(())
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
    /// `device error 0` named a success word as a failure.
    Suppressed { status: i64, emitted: usize },
    /// Field 15 must equal the submitted graph's token capacity.
    Width { record: usize, graph: usize },
    /// Offered drafts must fit the graph: `offered <= W - 1`.
    Offered { offered: usize, drafts: usize },
    /// A grammar or host-stop lane runs width one; a wide record is refused
    /// structurally, not merely by policy.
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
            RoundFault::Device { code } => {
                write!(f, "device error {code} suppressed the round")
            }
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
/// gate.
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
#[derive(Clone, Debug, PartialEq, Eq)]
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
    /// conditional draft prefixes:
    /// "grammar-constrained MTP requests use width one".
    pub grammar: bool,
    /// Host-side stop strings, matched on the published stream across round
    /// boundaries. Non-empty forces width one.
    pub stop_strings: Vec<Vec<u32>>,
    /// Last committed submission sequence, for stale-row rejection.
    pub last_sequence: Option<i64>,
}

impl Lane {
    /// A lane the prefill has just admitted: the prompt is consumed and the
    /// last prefill launch has already emitted and published one token
    ///
    /// .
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
    /// window, not the package's advertised context: serve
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
        }
    }

    /// Whether the lane can no longer run a round.
    pub fn is_finished(&self) -> bool {
        self.end.is_some()
    }

    /// The grammar reported completion on the prefix just committed
    /// (`crates/ember-core/src/grammar.rs` `GrammarStep::Complete`,
    /// grammar exhaustion is a normal
    /// end, not an error. Only committed tokens advance the grammar, so the
    /// caller notes this after the commit that completed it; a later
    /// `commit_round` then refuses with `NoTransition`.
    ///
    /// Precedence: `Grammar` **upgrades** `Length` — a grammar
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
        // verified wide. `choose_width` is the policy;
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

/// What a committed round published.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Publish {
    /// Content tokens appended to the lane's text, in order.
    pub published: Vec<u32>,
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
    /// `End::finish_reason` maps it to the non-MTP `finish_reason`; a bool
    /// could not tell `stop` from `length`, which is what S2 must reproduce.
    pub end: Option<End>,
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
    /// The grammar reported completion.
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
    /// the same completion is `tool_calls` when the request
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
/// keeps multi-token stops honest.
pub fn earliest_stop(stream: &[u32], stops: &[Vec<u32>]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for stop in stops {
        if stop.is_empty() || stop.len() > stream.len() {
            continue;
        }
        for start in 0..=stream.len() - stop.len() {
            if stream[start..start + stop.len()] == stop[..] {
                best = Some(best.map_or(start, |b| b.min(start)));
                break;
            }
        }
    }
    best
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

    let vector: Vec<u32> = record.vector().iter().map(|t| *t as u32).collect();
    for token in &vector {
        if *token >= limits.vocab {
            return Err(RoundFault::OutOfVocab {
                token: *token,
                vocab: limits.vocab,
            });
        }
    }

    // Terminal accounting. With the device's stop ids active the graph clips at
    // the first terminal, so a valid record carries it as the last vector
    // token; one hiding behind it is a contract violation, not a clip. When the
    // round was staged with `admission_eos_count = 0` (the official
    // `ignore_eos` spelling, a `min_tokens` window, or a suppressed pending
    // stop), the graph emits stop ids as ordinary tokens and any position in
    // the vector is legitimate.
    let device_eos = device_eos_count(limits) > 0;
    let base = lane.generated;
    let mut terminated = None;
    for (i, token) in vector.iter().enumerate() {
        if !limits.eos_ids.contains(token) {
            continue;
        }
        if device_eos && i + 1 != vector.len() {
            return Err(RoundFault::InnerTerminal { at: i });
        }
        if limits.eos.suppresses(base + i) {
            // Committed and counted as an ordinary token, never content; the
            // lane continues past it and the last one stays pending as the
            // next input.
            continue;
        }
        terminated = Some((i, *token));
        break;
    }
    // Dense packages report the terminal token only through the pending slot.
    let pending_terminal = terminated.is_none()
        && record.status == 2
        && pending_word >= 0
        && limits.eos_ids.contains(&(pending_word as u32));
    // A status-2 row whose last emitted token is a suppressed terminal is a
    // continued lane, not a device-only finish: the terminal is the next input.
    let last_terminal = vector
        .last()
        .copied()
        .filter(|token| limits.eos_ids.contains(token));
    let suppressed_terminal = terminated.is_none()
        && (pending_terminal || last_terminal.is_some())
        && limits
            .eos
            .suppresses(base + record.emitted.saturating_sub(1));

    let content_end = terminated.map_or(vector.len(), |(at, _)| at);
    // Gated usage counts what the request generated through its honored stop:
    // every content token, every suppressed terminal, and the ending terminal,
    // but never the device-committed tail after it. Dense
    // `extend_answer_with` stops counting at the same element.
    let usage = terminated.map_or(record.emitted, |(at, _)| at + 1);
    let mut published: Vec<u32> = Vec::with_capacity(content_end);
    for token in vector.iter().take(content_end) {
        // A suppressed terminal is committed but is not content, exactly as
        // the dense ladder counts it and never appends it.
        if !limits.eos_ids.contains(token) {
            published.push(*token);
        }
    }
    let mut stop_matched = (terminated.is_some() || pending_terminal) && !suppressed_terminal;

    // Host stop strings: matched on the published stream across round
    // boundaries. The device has already committed this round, so a match ends
    // the request and the matched tail is withheld from publication —
    // including tokens an earlier round already published. A host truncation
    // never rolls the device's committed counters back.
    if !lane.stop_strings.is_empty() {
        let mut scan = lane.text.clone();
        scan.extend_from_slice(&published);
        if let Some(keep) = earliest_stop(&scan, &lane.stop_strings) {
            let keep_text = keep.min(lane.text.len());
            lane.text.truncate(keep_text);
            published.truncate(keep - keep_text);
            stop_matched = true;
        }
    }

    lane.text.extend_from_slice(&published);

    let next_pending = terminated
        .map(|(_, token)| token)
        .or_else(|| vector.last().copied())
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
    // Precedence: a terminal id or stop string is `stop`; a spent budget is
    // `length`; a bare device finish is neither, and S2 maps it against the
    // measured non-MTP path rather than this type inventing a reason.
    let end = if stop_matched {
        Some(End::Stop)
    } else if lane.remaining(limits) == 0 || lane.consumed >= limits.context_tokens {
        Some(End::Length)
    } else if record.status == 2 && !suppressed_terminal {
        // A status-2 record that carried a suppressed terminal is a continued
        // lane, not a device-only finish: the terminal is the next input.
        Some(End::Device)
    } else {
        None
    };
    lane.end = end;
    Ok(Publish {
        published,
        pending: lane.pending,
        offered: record.offered,
        accepted: record.accepted,
        copy_mask: record.copy_mask,
        usage,
        end,
    })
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
        let mut tokens = [-1i64; 8];
        tokens[0] = -1;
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
    /// an unsubmitted slot reads: "Requests already at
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
        let mut tokens = [-1i64; 8];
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
mod tests {
    use super::*;

    const EOS: u32 = 248044; // `<|im_end|>`, the reference package's own stop id
    const EOS2: u32 = 248046;
    const VOCAB: u32 = 248320;

    fn limits(max_new: usize) -> Limits {
        Limits {
            max_new_tokens: max_new,
            context_tokens: 512,
            eos_ids: vec![EOS, EOS2],
            eos: EosPolicy::default(),
            lag_tokens: Some(1),
            vocab: VOCAB,
        }
    }

    /// A lane as the prefill admits it: 53 prompt tokens consumed, the
    /// prefill's own sample `first` counted, published and pending.
    fn lane(lim: &Limits, first: u32) -> Lane {
        Lane::admit(7, 53, first, lim)
    }

    fn words(r: &Record) -> Vec<i64> {
        let mut w = vec![0i64; 24];
        w[0] = r.generation;
        w[1] = r.sequence;
        w[2] = r.consumed;
        w[3] = r.generated;
        w[4] = r.sampled;
        w[5] = r.status;
        w[6] = r.error;
        w[8] = r.emitted as i64;
        w[9] = r.offered as i64;
        w[10] = r.accepted as i64;
        w[11] = r.copy_mask as i64;
        w[12] = -1;
        w[13] = r.draft_cursor;
        w[15] = r.width as i64;
        w[16..24].copy_from_slice(&r.tokens);
        w
    }

    // ---- graph names -------------------------------------------------

    #[test]
    fn graph_names_parse_to_the_catalog_shape() {
        let g = SpecGraph::from_name("speculative1x3").unwrap();
        assert_eq!(
            (g.batch, g.drafts, g.width, g.packed),
            (1, 2, 3, 3),
            "1x3 verifies the pending token plus two drafts"
        );
        assert_eq!(g.lane_limit(), 3);
        let g = SpecGraph::from_name("speculative1x1").unwrap();
        assert_eq!(
            (g.drafts, g.lane_limit()),
            (0, 1),
            "width one draws nothing"
        );
        let g = SpecGraph::from_name("speculative16x1").unwrap();
        assert_eq!((g.batch, g.packed), (16, 16));
        let g = SpecGraph::from_name("speculative4x4").unwrap();
        assert_eq!(
            g.rows(),
            16,
            "the reference catalog caps aggregate rows at 16"
        );
        let g = SpecGraph::from_name("speculative2x3p5").unwrap();
        assert_eq!(
            (g.batch, g.drafts, g.width, g.packed),
            (2, 2, 3, 5),
            "payload-2 packed names carry their physical row capacity"
        );
        assert!(
            SpecGraph::from_name("speculative1x9").is_none(),
            "W is 1..=8"
        );
        assert!(SpecGraph::from_name("decode1").is_none());
        assert!(SpecGraph::from_name("speculative2x").is_none());
        assert!(
            SpecGraph::from_name("speculative18446744073709551615x8").is_none(),
            "the packed extent must not overflow"
        );
    }

    #[test]
    fn packed_graph_names_parse_all_four_extents() {
        assert_eq!(
            SpecGraph::from_name("packed-speculative16x8-drafts7-tokens61"),
            Some(SpecGraph {
                batch: 16,
                drafts: 7,
                width: 8,
                packed: 61,
            })
        );
        assert_eq!(
            SpecGraph::from_name("packed-speculative8x8-drafts7-tokens15"),
            Some(SpecGraph {
                batch: 8,
                drafts: 7,
                width: 8,
                packed: 15,
            })
        );
        assert!(
            SpecGraph::from_name("packed-speculative16x9-drafts7-tokens61").is_none(),
            "W is 1..=8"
        );
        assert!(
            SpecGraph::from_name("packed-speculative16x8-drafts9-tokens61").is_none(),
            "D must not exceed W"
        );
        assert!(
            SpecGraph::from_name("packed-speculative0x8-drafts7-tokens61").is_none(),
            "B must be positive"
        );
        assert!(
            SpecGraph::from_name("packed-speculative16x8-drafts7-tokens15").is_none(),
            "P must be at least B"
        );
        assert!(
            SpecGraph::from_name("packed-speculative16x8-drafts7-tokens129").is_none(),
            "P must not exceed B * W"
        );
        assert!(
            SpecGraph::from_name("packed-speculative16x8-drafts7").is_none(),
            "the tokens extent is required"
        );
    }

    #[test]
    fn both_spellings_classify_as_speculative() {
        for name in [
            "speculative1x3",
            "speculative2x3p5",
            "packed-speculative16x8-drafts7-tokens61",
            "packed-speculative8x8-drafts7-tokens15",
        ] {
            assert!(is_speculative_name(name), "{name}");
        }
        for name in ["decode1", "prefill128", "speculated", "packed-speculation"] {
            assert!(!is_speculative_name(name), "{name}");
        }
    }

    // ---- record parsing ----------------------------------------------

    #[test]
    fn record_roundtrip_and_structural_gates() {
        let lim = limits(32);
        let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
        let rec = dev.round(
            &SpecGraph::from_name("speculative1x6").unwrap(),
            &lim,
            &[10, 11, 12, 13, 14],
            3,
            20,
        );
        let parsed = Record::from_words(&words(&rec)).unwrap();
        assert_eq!(parsed, rec);
        assert_eq!(parsed.vector(), &[10, 11, 12, 20]);

        let mutate = |f: &dyn Fn(&mut Vec<i64>)| {
            let mut w = words(&rec);
            f(&mut w);
            Record::from_words(&w)
        };
        assert_eq!(
            mutate(&|w| w[12] = 0),
            Err(RecordFault::ReservedNotMinusOne(0))
        );
        assert_eq!(
            mutate(&|w| w[14] = 1),
            Err(RecordFault::ReservedNotZero(14, 1))
        );
        assert_eq!(mutate(&|w| w[15] = 9), Err(RecordFault::BadWidth(9)));
        assert_eq!(
            mutate(&|w| w[9] = 6),
            Err(RecordFault::BadOffered(6)),
            "field 9 is bounded by width minus one"
        );
        assert_eq!(
            mutate(&|w| w[10] = 5),
            Err(RecordFault::BadAccepted(5)),
            "field 10 is bounded by the emitted count"
        );
        assert_eq!(
            mutate(&|w| w[11] = 1 << 5),
            Err(RecordFault::BadCopyMask(1 << 5)),
            "copy bits name offered drafts only (five offered here)"
        );
        assert_eq!(
            mutate(&|w| w[11] = 1 << 32),
            Err(RecordFault::CopyMaskOutOfRange(1 << 32)),
            "the int64 word must not lose a high bit to a u32 cast"
        );
        assert_eq!(
            mutate(&|w| w[11] = -1),
            Err(RecordFault::CopyMaskOutOfRange(-1)),
            "a negative mask is outside the 32-bit field"
        );
        assert_eq!(
            mutate(&|w| w[16] = -5),
            Err(RecordFault::BadToken { at: 0, token: -5 })
        );
        assert_eq!(
            mutate(&|w| w[16 + rec.emitted] = 5),
            Err(RecordFault::VectorNotPadded)
        );
        assert_eq!(
            mutate(&|w| w[4] = 12345),
            Err(RecordFault::SampledNotLastVector)
        );
        assert_eq!(
            mutate(&|w| w[13] = -2),
            Err(RecordFault::BadDraftCursor(-2))
        );
        assert_eq!(
            Record::from_words(&words(&rec)[..23]),
            Err(RecordFault::WrongWordCount(23))
        );
    }

    /// A directly constructed record (an oracle, a capture, a test) cannot
    /// skip the structural gates: commit refuses it before looking at state.
    #[test]
    fn malformed_direct_records_are_refused() {
        let lim = limits(32);
        let g = SpecGraph::from_name("speculative1x6").unwrap();
        let mut ln = lane(&lim, 900);
        let before = ln.clone();
        let mut r = DeviceLane::new(7, 6, 53, 900, &lim).round(&g, &lim, &[10], 0, 11);
        r.tokens[5] = 4; // padding must stay -1
        assert_eq!(
            commit_round(&mut ln, &lim, &g, 6, &r, r.sampled),
            Err(RoundFault::Malformed(RecordFault::VectorNotPadded))
        );
        assert_eq!(ln, before);
    }

    // ---- admission ---------------------------------------------------

    /// The prefill launch already emitted one token; the next round's record
    /// counts it, and the lane must already have published it.
    #[test]
    fn admission_counts_and_publishes_the_prefill_token() {
        let lim = limits(4);
        let mut ln = lane(&lim, 900);
        assert_eq!((ln.consumed, ln.generated), (53, 1));
        assert_eq!(ln.text, vec![900], "the prefill's sample is content");
        assert_eq!(ln.remaining(&lim), 3, "the budget counts it");
        let g = SpecGraph::from_name("speculative1x3").unwrap();
        assert_eq!(lane_ceiling(&ln, &lim, &g), 3);

        // The device's first round advances generated from 1 to 1+t; a lane
        // that started at 0 would refuse this record.
        let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
        let rec = dev.round(&g, &lim, &[10, 11], 2, 12);
        assert_eq!((rec.consumed, rec.generated), (56, 4));
        let p = commit_round(&mut ln, &lim, &g, 3, &rec, rec.sampled).unwrap();
        assert_eq!(p.published, vec![10, 11, 12]);
        assert_eq!(ln.text, vec![900, 10, 11, 12]);
        assert_eq!((ln.consumed, ln.generated), (56, 4));
        assert!(ln.is_finished(), "4 of 4 published");
        assert_eq!(p.end, Some(End::Length), "the budget ended the lane");

        // A terminal first token is never content.
        let ln = lane(&lim, EOS);
        assert!(ln.is_finished());
        assert!(ln.text.is_empty());
        assert_eq!(ln.pending, Some(EOS));
    }

    // ---- the ticket's cases ------------------------------------------

    /// A rejected draft never reaches text or committed state.
    #[test]
    fn rejected_draft_never_reaches_text_or_state() {
        let lim = limits(32);
        let g = SpecGraph::from_name("speculative1x6").unwrap();
        let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
        let mut ln = lane(&lim, 900);
        // All five drafts offered, none accepted: only the target's own
        // sample after the pending token is emitted.
        let rec = dev.round(&g, &lim, &[10, 11, 12, 13, 14], 0, 20);
        assert_eq!(rec.offered, 5);
        assert_eq!(rec.accepted, 0);
        let p = commit_round(&mut ln, &lim, &g, 6, &rec, rec.sampled).unwrap();
        assert_eq!(p.published, vec![20], "only the bonus token publishes");
        assert_eq!(p.accepted, 0);
        assert_eq!(p.end, None);
        assert_eq!(ln.text, vec![900, 20]);
        assert_eq!(ln.consumed, 54, "one input consumed: the pending token");
        assert_eq!(ln.generated, 2);
        assert_eq!(ln.pending, Some(20));
        for rejected in [10u32, 11, 12, 13, 14] {
            assert!(
                !ln.text.contains(&rejected),
                "draft {rejected} leaked into text"
            );
        }
        // And the committed cursor a snapshot would publish did not move past
        // the one accepted input either.
        assert_eq!(ln.snapshot_point(), 54);
        assert_eq!(ln.draft_cursor(&lim), 53, "max(consumed - lag, 0)");
    }

    /// A repeated published token is content, not a duplicate to collapse.
    #[test]
    fn repeated_published_token_is_preserved() {
        let lim = limits(32);
        let g = SpecGraph::from_name("speculative1x2").unwrap();
        let mut dev = DeviceLane::new(7, 6, 53, 30, &lim);
        let mut ln = lane(&lim, 30);
        // Round 1: draft 30 accepted, sample 30 -> [30, 30].
        let rec = dev.round(&g, &lim, &[30], 1, 30);
        commit_round(&mut ln, &lim, &g, 2, &rec, rec.sampled).unwrap();
        // Round 2: no drafts, sample 30 again -> [30].
        let rec = dev.round(&g, &lim, &[31], 0, 30);
        commit_round(&mut ln, &lim, &g, 2, &rec, rec.sampled).unwrap();
        assert_eq!(
            ln.text,
            vec![30, 30, 30, 30],
            "the admission token plus every emission is content"
        );
        assert_eq!(ln.generated, 4);
    }

    /// EOS inside the accepted prefix: accepted == emitted, terminal stays
    /// pending, the control token itself never publishes.
    #[test]
    fn eos_clips_inside_the_accepted_prefix() {
        let lim = limits(32);
        let g = SpecGraph::from_name("speculative1x6").unwrap();
        let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
        let mut ln = lane(&lim, 900);
        // Drafts [10, EOS, 12,...]: two accepted, the terminal second.
        let rec = dev.round(&g, &lim, &[10, EOS, 12, 13, 14], 2, 99);
        assert_eq!(rec.emitted, 2, "device clips at the terminal draft");
        assert_eq!(rec.accepted, 2, "accepted == emitted on an EOS clip");
        assert_eq!(rec.status, 2);
        let p = commit_round(&mut ln, &lim, &g, 6, &rec, rec.sampled).unwrap();
        assert_eq!(p.published, vec![10], "the terminal token is not content");
        assert_eq!(p.end, Some(End::Stop));
        assert!(ln.is_finished());
        assert_eq!(ln.pending, Some(EOS), "a terminal token remains pending");
        assert_eq!(ln.consumed, 55);
        assert_eq!(ln.generated, 3);
        // A finished lane executes no further transition.
        let again = dev.round(&g, &lim, &[1, 2, 3, 4, 5], 0, 8);
        assert_eq!(again.status, 0, "device suppresses queued rounds");
        assert_eq!(
            commit_round(&mut ln, &lim, &g, 6, &again, again.sampled),
            Err(RoundFault::NoTransition)
        );
        assert_eq!(ln.text, vec![900, 10], "nothing changed after finish");
    }

    /// `ignore_eos` and `min_tokens` on the speculative path: the terminal
    /// stays pending as the next input, is counted, and never publishes as
    /// content; the policy decides when it finishes.
    #[test]
    fn eos_policy_suppresses_the_terminal_and_continues() {
        let g = SpecGraph::from_name("speculative1x6").unwrap();

        // ignore_eos at admission: the first token is terminal but the lane
        // keeps going with it pending.
        let mut ignore = limits(8);
        ignore.eos = EosPolicy::new(true, 0);
        let mut ln = lane(&ignore, EOS);
        assert_eq!(ln.end, None);
        assert!(ln.text.is_empty(), "a terminal is never content");
        assert_eq!(ln.pending, Some(EOS));
        assert_eq!(ln.generated, 1);

        let mut dev = DeviceLane::new(7, 6, 53, EOS, &ignore);
        let rec = dev.round(&g, &ignore, &[10], 1, EOS);
        assert_eq!(rec.emitted, 2, "the accepted draft plus the terminal");
        assert_eq!(
            rec.status, 1,
            "the policy tells the oracle this terminal does not finish the lane"
        );
        let p = commit_round(&mut ln, &ignore, &g, 3, &rec, rec.sampled).unwrap();
        assert_eq!(p.end, None, "ignore_eos continues");
        assert_eq!(p.published, vec![10]);
        assert_eq!(ln.pending, Some(EOS), "the terminal stays the next input");
        assert_eq!(ln.text, vec![10]);
        assert_eq!(ln.generated, 3);

        // min_tokens = 2: the first terminal (one token generated before it)
        // is suppressed; the next terminal (two generated before it) ends.
        let mut minimum = limits(8);
        minimum.eos = EosPolicy::new(false, 2);
        let mut ln = lane(&minimum, 900);
        let mut dev = DeviceLane::new(7, 6, 53, 900, &minimum);
        let rec = dev.round(&g, &minimum, &[], 0, EOS);
        let p = commit_round(&mut ln, &minimum, &g, 1, &rec, rec.sampled).unwrap();
        assert_eq!(p.end, None, "inside min_tokens");
        assert_eq!(ln.pending, Some(EOS));
        assert_eq!(ln.generated, 2);
        let rec = dev.round(&g, &minimum, &[], 0, EOS);
        let p = commit_round(&mut ln, &minimum, &g, 1, &rec, rec.sampled).unwrap();
        assert_eq!(p.end, Some(End::Stop), "two tokens preceded this terminal");
        assert_eq!(p.published, Vec::<u32>::new());
        assert_eq!(ln.generated, 3);
    }

    /// A terminal accepted as a draft is still a terminal: under `ignore_eos`
    /// the device's stop count is zero, so the graph emits the draft and the
    /// token after it as ordinary tokens. The host counts the terminal, never
    /// publishes it as content, and the lane continues with the sample after
    /// it pending.
    #[test]
    fn eos_policy_suppresses_an_accepted_draft_terminal() {
        let g = SpecGraph::from_name("speculative1x6").unwrap();
        let mut ignore = limits(8);
        ignore.eos = EosPolicy::new(true, 0);
        let mut ln = lane(&ignore, 900);
        let mut dev = DeviceLane::new(7, 6, 53, 900, &ignore);
        assert_eq!(
            device_eos_count(&ignore),
            0,
            "ignore_eos stages the official zero stop count"
        );
        // The graph emits the accepted draft, the terminal, and the sample.
        let rec = dev.round(&g, &ignore, &[10, EOS, 11], 2, 12);
        assert_eq!(rec.emitted, 3, "the terminal is an ordinary emitted token");
        assert_eq!(rec.status, 1, "the policy keeps the lane live");
        let p = commit_round(&mut ln, &ignore, &g, g.width, &rec, rec.sampled).unwrap();
        assert_eq!(p.published, vec![10, 12], "the terminal is not content");
        assert_eq!(p.end, None);
        assert_eq!(ln.pending, Some(12), "decoding continues past the terminal");
        assert_eq!(ln.text, vec![900, 10, 12]);
        assert_eq!(ln.generated, 4);
    }

    /// The reported GPU failure exactly: a suppressed stop is the next input.
    /// Staging the full stop list makes the graph clip the verification vector
    /// at element zero and answer `status 2, emitted 0`; the zero count the
    /// official runtime uses for `ignore_eos` lets the round emit and the lane
    /// continue.
    #[test]
    fn a_suppressed_terminal_is_not_a_zero_emission_terminal() {
        let g = SpecGraph::from_name("speculative1x6").unwrap();
        let mut ignore = limits(8);
        ignore.eos = EosPolicy::new(true, 0);
        let mut ln = lane(&ignore, 900);
        let mut dev = DeviceLane::new(7, 6, 53, 900, &ignore);

        // Round 1 samples the stop id and commits it as the next input.
        let rec = dev.round(&g, &ignore, &[], 0, EOS);
        let p = commit_round(&mut ln, &ignore, &g, 1, &rec, rec.sampled).unwrap();
        assert_eq!(p.end, None);
        assert_eq!(ln.pending, Some(EOS));
        assert_eq!(ln.generated, 2);
        assert_eq!(
            device_eos_count(&ignore),
            0,
            "a suppressed pending stop stages the official zero count"
        );

        // The pre-fix spelling: the full list is active, so the pending stop is
        // the first verified element and the round emits nothing.
        let clipped = dev.round_with_eos_count(&g, &ignore, &[20], 1, 21, ignore.eos_ids.len());
        assert_eq!(clipped.status, 2);
        assert_eq!(clipped.emitted, 0);
        assert_eq!(
            commit_round(&mut ln, &ignore, &g, 2, &clipped, clipped.sampled),
            Err(RoundFault::Suppressed {
                status: 2,
                emitted: 0
            }),
            "the pre-fix round is a rollback, never a publication"
        );
        assert_eq!(ln.generated, 2, "a refused round leaves the lane untouched");
        assert_eq!(ln.pending, Some(EOS));

        // The zero count: the stop id is ordinary, the round emits both tokens,
        // and decoding continues.
        let rec = dev.round(&g, &ignore, &[20], 1, 21);
        assert_eq!(rec.status, 1);
        assert_eq!(rec.emitted, 2);
        let p = commit_round(&mut ln, &ignore, &g, 2, &rec, rec.sampled).unwrap();
        assert_eq!(p.published, vec![20, 21]);
        assert_eq!(p.end, None, "ignore_eos continues");
        assert_eq!(ln.pending, Some(21));
        assert_eq!(ln.generated, 4);
    }

    /// The same sequence under `min_tokens`: the terminal is ordinary while the
    /// window is unspent, then the device honours it once the count is reached.
    #[test]
    fn min_tokens_suppresses_a_pending_terminal_then_honours_it() {
        let g = SpecGraph::from_name("speculative1x6").unwrap();
        let mut minimum = limits(8);
        minimum.eos = EosPolicy::new(false, 3);
        let mut ln = lane(&minimum, 900);
        let mut dev = DeviceLane::new(7, 6, 53, 900, &minimum);

        // Position 2 is still inside the window; the device emits the stop as
        // an ordinary token and the lane continues.
        let rec = dev.round(&g, &minimum, &[10, EOS], 2, 11);
        assert_eq!(rec.emitted, 3);
        let p = commit_round(&mut ln, &minimum, &g, g.width, &rec, rec.sampled).unwrap();
        assert_eq!(p.published, vec![10, 11]);
        assert_eq!(p.end, None);
        assert_eq!(ln.pending, Some(11));
        assert_eq!(ln.generated, 4);

        // The window is spent; the device still emits the stop as an ordinary
        // token (its admission count is zero), and the host now honours it.
        let rec = dev.round(&g, &minimum, &[], 0, EOS);
        assert_eq!(rec.status, 1);
        assert_eq!(rec.emitted, 1);
        let p = commit_round(&mut ln, &minimum, &g, 1, &rec, rec.sampled).unwrap();
        assert_eq!(p.published, Vec::<u32>::new());
        assert_eq!(p.end, Some(End::Stop), "the host applies the spent window");
        assert_eq!(ln.generated, 5);
    }

    /// The earlier check's B1 probe: an honored stop in the middle of a
    /// multi-token vector ends the lane at that element, and gated usage counts
    /// only through it. `min_tokens = 1` lets a terminal at position 1 end the
    /// request; the device (staged with `admission_eos_count = 0`) still emits
    /// the two tokens after it. Usage is admission 900 + content `10` +
    /// terminal = 3, never the device's 5 or the withheld `12`/`13`.
    #[test]
    fn an_honored_stop_counts_usage_to_the_stop_not_the_tail() {
        let g = SpecGraph::from_name("speculative1x6").unwrap();
        let mut minimum = limits(8);
        minimum.eos = EosPolicy::new(false, 1);
        let mut ln = lane(&minimum, 900);
        let mut dev = DeviceLane::new(7, 6, 53, 900, &minimum);

        let rec = dev.round(&g, &minimum, &[10, EOS, 12], 3, 13);
        assert_eq!(rec.vector(), &[10, EOS as i64, 12, 13]);
        assert_eq!(rec.emitted, 4);
        let p = commit_round(&mut ln, &minimum, &g, g.width, &rec, rec.sampled).unwrap();
        assert_eq!(
            p.published,
            vec![10],
            "only content before the stop is visible"
        );
        assert_eq!(p.end, Some(End::Stop));
        assert_eq!(p.usage, 2, "one content token plus the ending terminal");
        assert_eq!(
            ln.generated, 5,
            "the device counter keeps every committed token"
        );
        assert_eq!(
            ln.usage, 3,
            "admission 900 + content 10 + terminal; never the tail 12/13"
        );
    }

    /// A dense/MTP package can report `status == 2` with no terminal in the
    /// token vector; the pending slot is the only carrier. The policy applies
    /// there too, under `ignore_eos` and by default.
    #[test]
    fn eos_policy_reads_a_pending_only_terminal() {
        let g = SpecGraph::from_name("speculative1x1").unwrap();
        let rec = |lim: &Limits| {
            let mut r = DeviceLane::new(7, 6, 53, 900, lim).inactive_record(1);
            r.sequence = 7;
            r.status = 2;
            r.emitted = 1;
            r.tokens[0] = 42;
            r.sampled = 42;
            r.consumed = 54;
            r.generated = 2;
            r.draft_cursor = 53;
            r
        };

        let mut ignore = limits(8);
        ignore.eos = EosPolicy::new(true, 0);
        let mut ln = lane(&ignore, 900);
        let p = commit_round(&mut ln, &ignore, &g, 1, &rec(&ignore), EOS as i64).unwrap();
        assert_eq!(p.published, vec![42]);
        assert_eq!(p.end, None, "ignore_eos suppresses the pending terminal");
        assert_eq!(ln.pending, Some(EOS), "the pending terminal stays pending");
        assert_eq!(ln.generated, 2);

        let lim = limits(8);
        let mut ln = lane(&lim, 900);
        let p = commit_round(&mut ln, &lim, &g, 1, &rec(&lim), EOS as i64).unwrap();
        assert_eq!(p.end, Some(End::Stop), "default honours the pending EOS");
        assert_eq!(ln.pending, Some(EOS));
        assert_eq!(ln.generated, 2);
    }

    /// The output budget binds both the plan and the emitted vector; the lane
    /// finishes at its cap with the end reported.
    #[test]
    fn output_budget_clips_the_round() {
        // Tight budget: the admission token leaves two, so the plan is two.
        let lim = limits(3);
        let g = SpecGraph::from_name("speculative1x6").unwrap();
        let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
        let mut ln = lane(&lim, 900);
        assert_eq!(lane_ceiling(&ln, &lim, &g), 2);
        let rec = dev.round(&g, &lim, &[10], 1, 11);
        let p = commit_round(&mut ln, &lim, &g, 2, &rec, rec.sampled).unwrap();
        assert_eq!(p.published, vec![10, 11], "both remaining tokens");
        assert!(ln.is_finished(), "generated == max_new_tokens");
        assert_eq!(
            p.end,
            Some(End::Length),
            "the budget is an end, so finish_reason says so"
        );
        assert_eq!(lane_ceiling(&ln, &lim, &g), 0);
        let idle = dev.round(&g, &lim, &[16, 17], 1, 18);
        assert_eq!(idle.status, 0, "no transition at the limit");
        assert_eq!(dev.consumed, 55, "device counters did not move");

        // A wider budget: the accepted prefix is clipped (accepted = t-1).
        let lim = limits(6);
        let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
        let mut ln = lane(&lim, 900);
        assert_eq!(lane_ceiling(&ln, &lim, &g), 5);
        let rec = dev.round(&g, &lim, &[10, 11, 12, 13], 4, 15);
        assert_eq!(rec.emitted, 5, "the budget caps the vector");
        assert_eq!(rec.accepted, 4, "clip inside the accepted prefix");
        let p = commit_round(&mut ln, &lim, &g, 5, &rec, rec.sampled).unwrap();
        assert_eq!(p.published, vec![10, 11, 12, 13, 15]);
        assert!(ln.is_finished());
        assert_eq!(p.end, Some(End::Length));
    }

    /// A successor queued behind a running round is planned for that round's
    /// widest outcome: whatever the round accepts, the successor verifies no
    /// row past the budget or the context tail.
    #[test]
    fn the_ceiling_after_a_running_round_holds_for_every_outcome() {
        let g = SpecGraph::from_name("speculative1x6").unwrap();
        for budget in 2..=14 {
            let lim = limits(budget);
            let ln = lane(&lim, 900);
            let reserved = lane_ceiling(&ln, &lim, &g);
            let after = lane_ceiling_after(&ln, &lim, &g, reserved);
            assert_eq!(lane_ceiling_after(&ln, &lim, &g, 0), reserved);
            for accepted in 0..reserved {
                let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
                let mut committed = lane(&lim, 900);
                let drafts: Vec<u32> = (0..accepted as u32).map(|i| 10 + i).collect();
                let rec = dev.round(&g, &lim, &drafts, accepted, 30);
                commit_round(&mut committed, &lim, &g, reserved, &rec, rec.sampled).unwrap();
                assert!(
                    after <= lane_ceiling(&committed, &lim, &g),
                    "budget {budget}, accepted {accepted}: queued {after} exceeds the serial plan"
                );
            }
        }
        // The context tail is reserved the same way.
        let mut lim = limits(64);
        lim.context_tokens = 53 + 7;
        let ln = lane(&lim, 900);
        assert_eq!(lane_ceiling(&ln, &lim, &g), 6);
        assert_eq!(lane_ceiling_after(&ln, &lim, &g, 5), 2);
        assert_eq!(lane_ceiling_after(&ln, &lim, &g, 7), 0);
    }

    /// A device `status == 2` with no terminal token still ends the lane and
    /// is reported as an end.
    #[test]
    fn device_finished_status_ends_the_lane() {
        let lim = limits(32);
        let g = SpecGraph::from_name("speculative1x1").unwrap();
        let mut ln = lane(&lim, 900);
        let mut r = DeviceLane::new(7, 6, 53, 900, &lim).inactive_record(1);
        r.sequence = 7;
        r.status = 2;
        r.emitted = 1;
        r.tokens[0] = 42;
        r.sampled = 42;
        r.consumed = 54;
        r.generated = 2;
        r.draft_cursor = 53;
        let p = commit_round(&mut ln, &lim, &g, 1, &r, r.sampled).unwrap();
        assert_eq!(p.published, vec![42]);
        assert_eq!(p.end, Some(End::Device));
        assert_eq!(p.end.and_then(End::finish_reason), None);
        assert!(ln.is_finished());
    }

    /// Host stop strings force width one and cut publication, while the
    /// device's committed counters keep their own truth.
    #[test]
    fn stop_string_forces_width_one_and_cuts_publication() {
        let lim = limits(16);
        let mut ln = lane(&lim, 900);
        ln.stop_strings = vec![vec![40, 41]];
        assert_eq!(choose_width(&ln, WidthPolicy::Fixed(6)), 1);
        let g = SpecGraph::from_name("speculative1x1").unwrap();
        let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
        let mut ends = Vec::new();
        for sample in [10u32, 40, 41, 42] {
            if ln.is_finished() {
                break;
            }
            assert_eq!(lane_ceiling(&ln, &lim, &g), 1);
            let rec = dev.round(&g, &lim, &[], 0, sample);
            let p = commit_round(&mut ln, &lim, &g, 1, &rec, rec.sampled).unwrap();
            ends.push(p.end);
        }
        assert_eq!(
            ends,
            vec![None, None, Some(End::Stop)],
            "the stop ends the third"
        );
        assert!(ln.is_finished());
        assert!(!ln.text.contains(&40), "the stop string is withheld");
        assert!(!ln.text.contains(&41), "the stop string is withheld");
        assert_eq!(ln.text, vec![900, 10], "publication stopped at the match");
        // The device had already committed the round that completed the stop:
        // its counters are ahead of publication, by design.
        assert_eq!(dev.consumed, 56);
        assert_eq!(ln.consumed, 56);
        assert_eq!(ln.text.len(), 2);
        // A finished lane is not revived.
        let idle = dev.round(&g, &lim, &[], 0, 43);
        assert_eq!(
            commit_round(&mut ln, &lim, &g, 1, &idle, idle.sampled),
            Err(RoundFault::NoTransition)
        );
    }

    /// Ordered matching: `earliest_stop` finds the first occurrence anywhere
    /// in the stream (not just a suffix), and a stop-string lane can never be
    /// wide enough for an in-round stop to be reachable in the first place.
    #[test]
    fn stop_matching_is_ordered_and_stop_lanes_stay_width_one() {
        let stream = [900u32, 10, 40, 41, 7, 40, 41];
        assert_eq!(earliest_stop(&stream, &[vec![40, 41]]), Some(2));
        assert_eq!(
            earliest_stop(&stream, &[vec![41, 7], vec![40, 41]]),
            Some(2),
            "the earliest occurrence wins across stop strings"
        );
        assert_eq!(
            earliest_stop(&stream, &[vec![]]),
            None,
            "empty stops match nothing"
        );
        assert_eq!(earliest_stop(&[900, 10], &[vec![40, 41]]), None);

        // The in-round case is unreachable by construction: a stop-string lane
        // plans one input and a wide record is refused.
        let lim = limits(16);
        let wide = SpecGraph::from_name("speculative1x4").unwrap();
        let mut ln = lane(&lim, 900);
        ln.stop_strings = vec![vec![5, 6]];
        assert_eq!(lane_ceiling(&ln, &lim, &wide), 1);
        let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
        let rec = dev.round(&wide, &lim, &[4, 5, 6], 3, 7);
        assert_eq!(
            commit_round(&mut ln, &lim, &wide, 4, &rec, rec.sampled),
            Err(RoundFault::WidthOne { emitted: 4 })
        );
        assert_eq!(ln.text, vec![900], "a refused wide round publishes nothing");
    }

    /// Grammar-constrained requests run width one; the committed grammar
    /// advances only with committed tokens.
    #[test]
    fn grammar_forces_width_one() {
        let lim = limits(16);
        let mut ln = lane(&lim, 900);
        ln.grammar = true;
        assert_eq!(choose_width(&ln, WidthPolicy::Fixed(6)), 1);
        let g = SpecGraph::from_name("speculative1x1").unwrap();
        assert_eq!(lane_ceiling(&ln, &lim, &g), 1);
        let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
        let rec = dev.round(&g, &lim, &[], 0, 55);
        let p = commit_round(&mut ln, &lim, &g, 1, &rec, rec.sampled).unwrap();
        assert_eq!(p.published, vec![55]);
        assert_eq!(ln.consumed, 54, "one committed token advances the grammar");
        assert_eq!(ln.generated, 2);
    }

    /// A lane finishing early leaves its slot inactive and contributes
    /// nothing to later rounds of the batch.
    #[test]
    fn lane_finishing_early_contributes_nothing() {
        let lim = limits(4);
        let g2 = SpecGraph::from_name("speculative2x6").unwrap();
        let mut dev_a = DeviceLane::new(7, 6, 53, 900, &lim);
        let mut dev_b = DeviceLane::new(8, 6, 40, 700, &lim);
        let mut ln_a = lane(&lim, 900);
        let mut ln_b = Lane::admit(8, 40, 700, &lim);
        // Round 1: A spends the whole budget (two accepted drafts plus the
        // sample); B accepts nothing and keeps going.
        let rec_a = dev_a.round(&g2, &lim, &[10, 11], 2, 12);
        let rec_b = dev_b.round(&g2, &lim, &[20, 21], 0, 22);
        commit_round(&mut ln_a, &lim, &g2, 3, &rec_a, rec_a.sampled).unwrap();
        commit_round(&mut ln_b, &lim, &g2, 3, &rec_b, rec_b.sampled).unwrap();
        assert!(ln_a.is_finished());
        assert!(!ln_b.is_finished());
        assert_eq!(ln_a.text, vec![900, 10, 11, 12]);
        // Round 2: A is not submitted; its slot reads inactive. The host
        // treats that as "no transition", never as content.
        let rec_a2 = dev_a.round(&g2, &lim, &[1, 2], 0, 9);
        assert_eq!(rec_a2.status, 0);
        assert_eq!(
            commit_round(&mut ln_a, &lim, &g2, 0, &rec_a2, rec_a2.sampled),
            Err(RoundFault::NoTransition)
        );
        assert_eq!(ln_a.text.len(), 4, "A published nothing more");
        let rec_b2 = dev_b.round(&g2, &lim, &[26, 27], 0, 28);
        commit_round(&mut ln_b, &lim, &g2, 3, &rec_b2, rec_b2.sampled).unwrap();
        assert_eq!(ln_b.text, vec![700, 22, 28], "B kept generating");
        assert!(!ln_b.is_finished());
    }

    /// Mixed batch widths: one graph, per-lane lengths bounded by each
    /// lane's own ceiling and the graph's packed capacity.
    #[test]
    fn mixed_batch_widths_share_one_graph() {
        let lim = limits(16);
        let g = SpecGraph::from_name("speculative4x4").unwrap();
        let mut lanes = [
            lane(&lim, 900),
            Lane::admit(8, 53, 901, &lim),
            Lane::admit(9, 53, 902, &lim),
        ];
        lanes[1].generated = 14; // two tokens of budget left
        lanes[2].end = Some(End::Stop);
        let ceilings: Vec<usize> = lanes.iter().map(|l| lane_ceiling(l, &lim, &g)).collect();
        assert_eq!(
            ceilings,
            vec![4, 2, 0],
            "graph, budget and finish bound each lane"
        );
        let refs: Vec<&Lane> = lanes.iter().collect();
        assert_eq!(
            plan_round(&refs, &lim, &g),
            vec![Some(4), Some(2), None],
            "P = 16 leaves room for both"
        );
        let mut devs: Vec<DeviceLane> = lanes
            .iter()
            .map(|l| DeviceLane::new(l.generation, 6, l.prompt_tokens, l.pending.unwrap(), &lim))
            .collect();
        devs[1].generated = 14;
        // Lane 1 offers one draft (length 2), lane 0 three (length 4).
        let rec0 = devs[0].round(&g, &lim, &[10, 11, 12], 3, 13);
        let rec1 = devs[1].round(&g, &lim, &[20], 1, 21);
        commit_round(&mut lanes[0], &lim, &g, 4, &rec0, rec0.sampled).unwrap();
        commit_round(&mut lanes[1], &lim, &g, 2, &rec1, rec1.sampled).unwrap();
        assert_eq!(lanes[0].text, vec![900, 10, 11, 12, 13]);
        assert_eq!(lanes[1].text, vec![901, 20, 21]);
        assert!(lanes[1].is_finished(), "budget exhausted at 16");
        assert_eq!(
            lanes[2].text,
            vec![902],
            "the finished lane keeps only its admission token: nothing more publishes"
        );
    }

    /// `QUERY_LENGTH` totals must fit the graph's packed capacity, and a lane
    /// past `B` is never named. A rectangular name cannot express `P < B*W`,
    /// so the capacity rule is exercised on a packed descriptor.
    #[test]
    fn round_plan_respects_packed_capacity_and_batch() {
        let lim = limits(16);
        // 2x3: P = 6 = B*W, so only the batch bound can refuse a lane.
        let g = SpecGraph::from_name("speculative2x3").unwrap();
        let lanes = [lane(&lim, 900), lane(&lim, 901), lane(&lim, 902)];
        let refs: Vec<&Lane> = lanes.iter().collect();
        assert_eq!(
            plan_round(&refs, &lim, &g),
            vec![Some(3), Some(3), None],
            "the third lane is past B"
        );
        // A packed descriptor (P < B*W) leaves the second lane no row.
        let packed = SpecGraph {
            batch: 2,
            drafts: 2,
            width: 3,
            packed: 4,
        };
        let lanes = [lane(&lim, 900), lane(&lim, 901)];
        let refs: Vec<&Lane> = lanes.iter().collect();
        assert_eq!(
            plan_round(&refs, &lim, &packed),
            vec![Some(3), None],
            "3 + 3 > P = 4, so the second lane waits"
        );
        // A finished lane is skipped without consuming capacity.
        let mut lanes = [lane(&lim, 900), lane(&lim, 901)];
        lanes[0].end = Some(End::Stop);
        let refs: Vec<&Lane> = lanes.iter().collect();
        assert_eq!(plan_round(&refs, &lim, &packed), vec![None, Some(3)]);
    }

    // ---- refusal and rollback ----------------------------------------

    #[test]
    fn faulty_records_are_refused_and_the_lane_rolls_back() {
        let lim = limits(32);
        let g = SpecGraph::from_name("speculative1x6").unwrap();
        let mut ln = lane(&lim, 900);
        let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
        let good = dev.round(&g, &lim, &[10, 11], 2, 12);
        commit_round(&mut ln, &lim, &g, 6, &good, good.sampled).unwrap();
        let before = ln.clone();

        // A refusal never advances the oracle either: probe a clone so the
        // counters each case presents match the lane it is validated against.
        let probe = |dev: &DeviceLane, drafts: &[u32], accepted: usize, sample: u32| {
            let mut copy = dev.clone();
            copy.round(&g, &lim, drafts, accepted, sample)
        };

        // Width mismatch: the record must name the submitted graph's W.
        let mut r = probe(&dev, &[13], 1, 14);
        r.width = 4;
        r.tokens = [-1; 8];
        r.tokens[0] = 13;
        r.tokens[1] = 14;
        r.emitted = 2;
        r.sampled = 14;
        r.accepted = 1;
        assert_eq!(
            commit_round(&mut ln, &lim, &g, 6, &r, r.sampled),
            Err(RoundFault::Width {
                record: 4,
                graph: 6
            })
        );

        // Consumed advance must equal the emitted count.
        let mut r = probe(&dev, &[13], 1, 14);
        r.consumed += 1;
        assert!(matches!(
            commit_round(&mut ln, &lim, &g, 6, &r, r.sampled),
            Err(RoundFault::ConsumedDelta { .. })
        ));

        // A record may not carry rows the lane never reserved.
        let r = probe(&dev, &[13, 14, 15], 3, 16);
        assert_eq!(
            commit_round(&mut ln, &lim, &g, 2, &r, r.sampled),
            Err(RoundFault::BeyondPlan {
                emitted: 4,
                offered: 3,
                planned: 2
            })
        );

        // Accepted may never exceed offered: that is malformed, not a
        // scheduling mismatch.
        let mut r = probe(&dev, &[13], 1, 14);
        r.accepted = 2;
        assert_eq!(
            commit_round(&mut ln, &lim, &g, 6, &r, r.sampled),
            Err(RoundFault::Malformed(RecordFault::BadAccepted(2)))
        );

        // A stale epoch (slot reuse) is refused by generation.
        let mut r = probe(&dev, &[13], 1, 14);
        r.generation = 6;
        assert!(matches!(
            commit_round(&mut ln, &lim, &g, 6, &r, r.sampled),
            Err(RoundFault::Epoch { .. })
        ));

        // A replayed record must not advance state twice.
        let mut r = probe(&dev, &[13], 1, 14);
        r.sequence = ln.last_sequence.unwrap();
        assert!(matches!(
            commit_round(&mut ln, &lim, &g, 6, &r, r.sampled),
            Err(RoundFault::Sequence { .. })
        ));

        // The draft cursor is contract state, not decoration.
        let mut r = probe(&dev, &[13], 1, 14);
        r.draft_cursor += 1;
        assert!(matches!(
            commit_round(&mut ln, &lim, &g, 6, &r, r.sampled),
            Err(RoundFault::DraftCursor { .. })
        ));

        // A token outside the vocabulary never publishes.
        let mut r = probe(&dev, &[13], 1, VOCAB + 7);
        r.tokens[1] = (VOCAB + 7) as i64;
        r.sampled = r.tokens[1];
        assert_eq!(
            commit_round(&mut ln, &lim, &g, 6, &r, r.sampled),
            Err(RoundFault::OutOfVocab {
                token: VOCAB + 7,
                vocab: VOCAB
            })
        );

        assert_eq!(ln, before, "every refused round left the lane untouched");
    }

    /// Device error 6 (`INVALID_SPECULATION`) suppresses commit; the host
    /// publishes nothing and narrows the next round.
    #[test]
    fn device_error_suppresses_the_round() {
        let lim = limits(32);
        let g = SpecGraph::from_name("speculative1x6").unwrap();
        let mut ln = lane(&lim, 900);
        let mut r = DeviceLane::new(7, 6, 53, 900, &lim).inactive_record(6);
        r.sequence = 7;
        r.status = 3;
        r.error = 6;
        r.emitted = 2;
        r.tokens[0] = 10;
        r.tokens[1] = 11;
        r.sampled = 11;
        r.offered = 2;
        r.accepted = 1;
        r.consumed = 55;
        r.generated = 3;
        r.draft_cursor = 54;
        assert_eq!(
            commit_round(&mut ln, &lim, &g, 6, &r, r.sampled),
            Err(RoundFault::Device { code: 6 })
        );
        assert_eq!(ln.text, vec![900]);
        assert_eq!(ln.consumed, 53, "state did not advance");
        // Recovery: the same lane runs a width-one round and continues.
        let g1 = SpecGraph::from_name("speculative1x1").unwrap();
        let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
        let rec = dev.round(&g1, &lim, &[], 0, 42);
        let p = commit_round(&mut ln, &lim, &g1, 1, &rec, rec.sampled).unwrap();
        assert_eq!(p.published, vec![42]);
        assert_eq!(ln.consumed, 54);
    }

    /// A submitted live lane answered with no emission and no error code is a
    /// typed suppression, not `device error 0`: word 6 `0` is success. Both
    /// ways the device expresses it (status 3 and a zero-emission running row)
    /// must be the same recoverable fault, and the display must not name a
    /// device code the record did not carry.
    #[test]
    fn a_suppressed_round_is_typed_and_never_device_error_zero() {
        let lim = limits(32);
        let g = SpecGraph::from_name("speculative1x6").unwrap();
        let mut ln = lane(&lim, 900);
        let before = ln.clone();
        let dev = DeviceLane::new(7, 6, 53, 900, &lim);

        // Status 3 (the device's error class) with an empty error word.
        let mut r = dev.inactive_record(6);
        r.sequence = 7;
        r.status = 3;
        assert_eq!(
            commit_round(&mut ln, &lim, &g, 6, &r, r.sampled),
            Err(RoundFault::Suppressed {
                status: 3,
                emitted: 0
            })
        );
        assert_eq!(ln, before, "a suppression is a rollback");
        let message = RoundFault::Suppressed {
            status: 3,
            emitted: 0,
        }
        .to_string();
        assert!(!message.contains("device error 0"), "{message}");
        assert!(message.contains("without an error code"), "{message}");

        // Status 1 (running) with zero emitted tokens is the other spelling.
        r.sequence = 8;
        r.status = 1;
        assert_eq!(
            commit_round(&mut ln, &lim, &g, 6, &r, r.sampled),
            Err(RoundFault::Suppressed {
                status: 1,
                emitted: 0
            })
        );
        assert_eq!(ln, before, "a suppression is a rollback");

        // A real nonzero code keeps the device fault and its code.
        r.sequence = 9;
        r.status = 3;
        r.error = 6;
        assert_eq!(
            commit_round(&mut ln, &lim, &g, 6, &r, r.sampled),
            Err(RoundFault::Device { code: 6 })
        );
    }

    // ---- snapshot / resume interaction --------------------------------

    /// A prefix snapshot publishes only committed state; a round's rejected
    /// rows never enter it, and the draft cache trails by the declared lag.
    #[test]
    fn snapshot_publishes_only_the_committed_prefix() {
        let lim = limits(32);
        let g = SpecGraph::from_name("speculative1x6").unwrap();
        let mut ln = lane(&lim, 900);
        let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
        // Round 1: two accepted, one rejected.
        let rec = dev.round(&g, &lim, &[10, 11, 12], 2, 13);
        commit_round(&mut ln, &lim, &g, 6, &rec, rec.sampled).unwrap();
        assert_eq!(ln.snapshot_point(), 56, "prompt + three committed tokens");
        assert!(
            !ln.text.contains(&12),
            "the rejected draft is not committed"
        );
        assert_eq!(ln.draft_cursor(&lim), 55);
        // Round 2 is still speculative when the snapshot is taken: the
        // snapshot names only the committed cursor, never the round in
        // flight (its pages are private suffix pages).
        let inflight = ln.snapshot_point();
        let rec = dev.round(&g, &lim, &[20, 21, 22], 0, 23);
        assert_eq!(
            ln.snapshot_point(),
            inflight,
            "before commit, nothing moved"
        );
        commit_round(&mut ln, &lim, &g, 6, &rec, rec.sampled).unwrap();
        assert_eq!(ln.snapshot_point(), 57);
        // A package without a draft cache reports -1, and any other cursor is
        // refused; the same record then commits under the no-cache contract.
        let mut nolag = lim.clone();
        nolag.lag_tokens = None;
        assert_eq!(ln.draft_cursor(&nolag), -1);
        let next = dev.round(&g, &lim, &[20], 0, 21);
        let mut stale = next.clone();
        stale.draft_cursor = 99;
        assert!(matches!(
            commit_round(&mut ln, &lim, &g, 6, &stale, stale.sampled),
            Err(RoundFault::DraftCursor { .. })
        ));
        let mut nocache = next;
        nocache.draft_cursor = -1;
        assert!(commit_round(&mut ln, &nolag, &g, 6, &nocache, nocache.sampled).is_ok());
    }

    // ---- oracle / commit agreement ------------------------------------

    /// Every record the oracle produces commits, and the host's lane tracks
    /// the device counters exactly across a mixed sequence.
    #[test]
    fn device_oracle_and_host_commit_agree() {
        let lim = limits(24);
        let g6 = SpecGraph::from_name("speculative1x6").unwrap();
        let g1 = SpecGraph::from_name("speculative1x1").unwrap();
        let mut dev = DeviceLane::new(3, 9, 53, 700, &lim);
        let mut ln = Lane::admit(3, 53, 700, &lim);
        // (graph, drafts, accepted, sample): accept-all, reject-all, partial,
        // width-one, and a terminal at the end.
        let script: Vec<(&SpecGraph, Vec<u32>, usize, u32)> = vec![
            (&g6, vec![5, 6, 7, 8, 9], 5, 10),
            (&g6, vec![11, 12, 13, 14, 15], 0, 16),
            (&g6, vec![17, 18, 19, 20, 21], 2, 22),
            (&g1, vec![], 0, 23),
            (&g6, vec![24, 25, 26, 27, 28], 1, EOS),
            (&g6, vec![30, 31, 32, 33, 34], 3, 35), // never runs: finished
        ];
        for (g, drafts, accepted, sample) in script {
            let rec = dev.round(g, &lim, &drafts, accepted, sample);
            let planned = lane_ceiling(&ln, &lim, g);
            match commit_round(&mut ln, &lim, g, planned, &rec, rec.sampled) {
                Ok(_) => {
                    assert_eq!(ln.consumed as i64, rec.consumed);
                    assert_eq!(ln.generated as i64, rec.generated);
                    assert_eq!(ln.pending, Some(dev.pending));
                }
                Err(RoundFault::NoTransition) => {
                    assert!(ln.is_finished(), "only a finished lane refuses");
                    assert_eq!(rec.status, 0);
                }
                Err(e) => panic!("oracle record refused: {e}"),
            }
        }
        assert!(ln.is_finished());
        assert_eq!(ln.pending, Some(EOS), "the terminal token stays pending");
        assert!(!ln.text.contains(&EOS), "and never publishes");
        // 1 (admission) + 6 + 1 + 3 + 1 + 2 = 14 generated, 13 of them
        // content: only the terminal token is withheld.
        assert_eq!(ln.generated, 14);
        assert_eq!(ln.text.len(), 13);
    }

    // ---- admission, end reasons, width-one enforcement ----------------

    /// B1: a budget the prefill token already spent ends the lane at
    /// admission, with `length`, and no round may be planned or committed.
    #[test]
    fn max_tokens_one_finishes_at_admission() {
        let lim = limits(1);
        let g = SpecGraph::from_name("speculative1x3").unwrap();
        let mut ln = lane(&lim, 900);
        assert_eq!((ln.consumed, ln.generated, ln.remaining(&lim)), (53, 1, 0));
        assert_eq!(ln.end, Some(End::Length));
        assert_eq!(ln.end.and_then(End::finish_reason), Some("length"));
        assert_eq!(
            (ln.end, ln.text.clone()),
            (Some(End::Length), vec![900u32]),
            "the admission token is the answer of a max_tokens = 1 request: the              non-MTP path publishes it, so withholding it would answer empty"
        );
        assert_eq!(lane_ceiling(&ln, &lim, &g), 0, "nothing to plan");
        assert_eq!(plan_round(&[&ln], &lim, &g), vec![None]);
        // No record can advance it, so no path can report an end late.
        let rec = DeviceLane::new(7, 6, 53, 900, &lim).inactive_record(3);
        assert_eq!(
            commit_round(&mut ln, &lim, &g, 0, &rec, -1),
            Err(RoundFault::NoTransition)
        );
        // `max_tokens = 0` is unreachable from serve (the budget is clamped to
        // >= 1 there); modelled so `generated <= max_new_tokens` never lies.
        // Degenerate, so it publishes nothing — unlike the max_tokens = 1 case.
        let zero = limits(0);
        let ln0 = lane(&zero, 900);
        assert_eq!(
            (ln0.end, ln0.text.clone()),
            (Some(End::Length), Vec::<u32>::new())
        );
        assert_eq!(ln0.remaining(&zero), 0);
        // A terminal first token is still the only reason for empty text when
        // the budget is spent.
        assert!(lane(&lim, EOS).text.is_empty());
        assert_eq!(lane(&lim, EOS).end, Some(End::Stop));
    }

    /// B2: a grammar or stop-string lane is width one in the plan *and* in the
    /// commit, not only in `choose_width`.
    #[test]
    fn width_one_is_structural_for_grammar_and_stops() {
        let lim = limits(32);
        let wide = SpecGraph::from_name("speculative1x3").unwrap();
        for configure in [
            (|l: &mut Lane| l.grammar = true) as fn(&mut Lane),
            |l: &mut Lane| l.stop_strings = vec![vec![40, 41]],
        ] {
            let mut ln = lane(&lim, 900);
            configure(&mut ln);
            assert_eq!(
                lane_ceiling(&ln, &lim, &wide),
                1,
                "the plan caps the lane at one input"
            );
            assert_eq!(plan_round(&[&ln], &lim, &wide), vec![Some(1)]);
            // A wide record is refused structurally even if the caller plans
            // three inputs itself (the W=3 graph really is loaded).
            let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
            let rec = dev.round(&wide, &lim, &[10, 11], 2, 12);
            assert_eq!(rec.emitted, 3);
            assert_eq!(
                commit_round(&mut ln, &lim, &wide, 3, &rec, rec.sampled),
                Err(RoundFault::WidthOne { emitted: 3 })
            );
            // Width one still commits.
            let g1 = SpecGraph::from_name("speculative1x1").unwrap();
            let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
            let rec = dev.round(&g1, &lim, &[], 0, 55);
            let p = commit_round(&mut ln, &lim, &g1, 1, &rec, rec.sampled).unwrap();
            assert_eq!(p.published, vec![55]);
        }
    }

    /// B3: `Publish.end` carries the reason S2 needs, for every end.
    #[test]
    fn end_reasons_are_explicit() {
        let lim = limits(32);
        let g = SpecGraph::from_name("speculative1x6").unwrap();
        // EOS in the vector -> stop.
        let mut ln = lane(&lim, 900);
        let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
        let rec = dev.round(&g, &lim, &[10, EOS], 2, 99);
        let p = commit_round(&mut ln, &lim, &g, 6, &rec, rec.sampled).unwrap();
        assert_eq!(p.end, Some(End::Stop));
        assert_eq!(p.end.and_then(End::finish_reason), Some("stop"));

        // Budget -> length.
        let lim2 = limits(3);
        let mut ln = lane(&lim2, 900);
        let mut dev = DeviceLane::new(7, 6, 53, 900, &lim2);
        let rec = dev.round(&g, &lim2, &[10], 1, 11);
        let p = commit_round(&mut ln, &lim2, &g, 2, &rec, rec.sampled).unwrap();
        assert_eq!(p.end, Some(End::Length));
        assert_eq!(p.end.and_then(End::finish_reason), Some("length"));

        // A stop string -> stop, even with budget left.
        let mut ln = lane(&lim, 900);
        ln.stop_strings = vec![vec![40, 41]];
        let g1 = SpecGraph::from_name("speculative1x1").unwrap();
        let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
        commit_round(&mut ln, &lim, &g1, 1, &dev.round(&g1, &lim, &[], 0, 40), 40).unwrap();
        let p = commit_round(&mut ln, &lim, &g1, 1, &dev.round(&g1, &lim, &[], 0, 41), 41).unwrap();
        assert_eq!(p.end, Some(End::Stop));
        assert!(p.published.is_empty());

        // A running round carries no end.
        let mut ln = lane(&lim, 900);
        let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
        let rec = dev.round(&g, &lim, &[10], 0, 11);
        let p = commit_round(&mut ln, &lim, &g, 6, &rec, rec.sampled).unwrap();
        assert_eq!(p.end, None);
        assert_eq!(p.end.and_then(End::finish_reason), None);
    }

    /// B4: grammar completion is a normal end; only committed
    /// tokens advance the grammar, so the note lands after the commit and the
    /// next round is refused.
    #[test]
    fn grammar_completion_finishes_the_lane() {
        let lim = limits(32);
        let g1 = SpecGraph::from_name("speculative1x1").unwrap();
        let mut ln = lane(&lim, 900);
        ln.grammar = true;
        let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
        // The committed token is what the grammar consumed.
        let rec = dev.round(&g1, &lim, &[], 0, 42);
        let p = commit_round(&mut ln, &lim, &g1, 1, &rec, rec.sampled).unwrap();
        assert_eq!(
            p.end, None,
            "a grammar round does not end the lane by itself"
        );
        assert_eq!(ln.consumed, 54, "one committed token");
        ln.note_grammar_complete();
        assert_eq!(ln.end, Some(End::Grammar));
        assert_eq!(
            ln.end.and_then(End::finish_reason),
            None,
            "schema completion is stop and tool completion is tool_calls:              the model cannot see the request, so S4 maps it"
        );
        assert_eq!(lane_ceiling(&ln, &lim, &g1), 0);
        let again = dev.round(&g1, &lim, &[], 0, 43);
        assert_eq!(
            commit_round(&mut ln, &lim, &g1, 1, &again, again.sampled),
            Err(RoundFault::NoTransition),
            "no round may publish positions the grammar already finished"
        );
        assert_eq!(ln.text, vec![900, 42]);
    }

    /// B3 precedence: `Grammar` upgrades `Length` (a grammar that completes on
    /// the round which spends the budget is still a grammar completion) and
    /// never replaces `Stop` or `Device`.
    #[test]
    fn grammar_upgrades_length_but_never_stop_or_device() {
        // Budget spent in the same round the grammar completes.
        let lim = limits(2);
        let g1 = SpecGraph::from_name("speculative1x1").unwrap();
        let mut ln = lane(&lim, 900);
        ln.grammar = true;
        let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
        let rec = dev.round(&g1, &lim, &[], 0, 42);
        let p = commit_round(&mut ln, &lim, &g1, 1, &rec, rec.sampled).unwrap();
        assert_eq!(p.end, Some(End::Length), "the budget ended the round");
        ln.note_grammar_complete();
        assert_eq!(
            ln.end,
            Some(End::Grammar),
            "grammar outranks length in the precedence"
        );

        // A stop string ended the lane: grammar never replaces it.
        let lim = limits(32);
        let mut ln = lane(&lim, 900);
        ln.grammar = true;
        ln.stop_strings = vec![vec![40, 41]];
        let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
        commit_round(&mut ln, &lim, &g1, 1, &dev.round(&g1, &lim, &[], 0, 40), 40).unwrap();
        let p = commit_round(&mut ln, &lim, &g1, 1, &dev.round(&g1, &lim, &[], 0, 41), 41).unwrap();
        assert_eq!(p.end, Some(End::Stop));
        ln.note_grammar_complete();
        assert_eq!(ln.end, Some(End::Stop), "stop outranks grammar");

        // A bare device finish is not upgraded either.
        let mut ln = lane(&lim, 900);
        let mut r = DeviceLane::new(7, 6, 53, 900, &lim).inactive_record(1);
        r.sequence = 7;
        r.status = 2;
        r.emitted = 1;
        r.tokens[0] = 42;
        r.sampled = 42;
        r.consumed = 54;
        r.generated = 2;
        r.draft_cursor = 53;
        commit_round(&mut ln, &lim, &g1, 1, &r, r.sampled).unwrap();
        assert_eq!(ln.end, Some(End::Device));
        ln.note_grammar_complete();
        assert_eq!(ln.end, Some(End::Device), "device outranks grammar");
    }

    /// Minor 1/2: context exhaustion is an end (`End::Length`), at admission
    /// and after a round, and it bounds a width-one lane too.
    #[test]
    fn context_end_finishes_the_lane() {
        // Admission on a prompt that already fills the context: the pending
        // token has no slot, but it is still the answer that was sampled.
        let lim = Limits {
            max_new_tokens: 32,
            context_tokens: 53,
            eos_ids: vec![EOS, EOS2],
            eos: EosPolicy::default(),
            lag_tokens: Some(1),
            vocab: VOCAB,
        };
        let ln = lane(&lim, 900);
        assert_eq!((ln.end, ln.text.clone()), (Some(End::Length), vec![900u32]));
        let g = SpecGraph::from_name("speculative1x3").unwrap();
        assert_eq!(lane_ceiling(&ln, &lim, &g), 0);

        // A round that reaches the edge ends the lane as `length`.
        let lim = Limits {
            context_tokens: 54,
            ..limits(32)
        };
        let mut ln = lane(&lim, 900);
        let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
        let rec = dev.round(&g, &lim, &[10], 0, 11);
        let p = commit_round(&mut ln, &lim, &g, 3, &rec, rec.sampled).unwrap();
        assert_eq!(ln.consumed, 54);
        assert_eq!(p.end, Some(End::Length));
        assert_eq!(p.end.and_then(End::finish_reason), Some("length"));

        // Minor 2: a grammar lane at the context edge reserves nothing.
        let mut ln = lane(&lim, 900);
        ln.grammar = true;
        ln.consumed = 54;
        assert_eq!(lane_ceiling(&ln, &lim, &g), 0);
        assert_eq!(lane_ceiling(&lane(&lim, 900), &lim, &g), 1);
    }

    // ---- the fixture: catalog and a scripted transcript ---------------

    /// The reference package's declared speculative catalog and a scripted
    /// host transcript, both from `fixtures/mtp-catalog-and-rounds.json`.
    #[test]
    fn fixture_catalog_and_scripted_rounds() {
        let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
        let text = std::fs::read_to_string(format!("{base}/mtp-catalog-and-rounds.json")).unwrap();
        let doc: serde_json::Value = serde_json::from_str(&text).unwrap();

        // The catalog: every declared graph parses to its descriptor extents.
        // The artifact carries names only — D and P here are the name parser's
        // rectangular default, not measured descriptor fields.
        let graphs = doc["graphs"].as_array().unwrap();
        assert_eq!(
            graphs.len(),
            19,
            "the package declares 19 speculative graphs"
        );
        let max_rows = doc["package"]["max_rows"].as_u64().unwrap() as usize;
        let mut widest = 0;
        for g in graphs {
            let name = g["name"].as_str().unwrap();
            let spec = SpecGraph::from_name(name)
                .unwrap_or_else(|| panic!("{name} does not parse as a speculative graph"));
            assert_eq!(spec.batch as u64, g["batch"].as_u64().unwrap(), "{name} B");
            assert_eq!(spec.width as u64, g["width"].as_u64().unwrap(), "{name} W");
            assert_eq!(
                spec.drafts as u64,
                g["drafts"].as_u64().unwrap(),
                "{name} D"
            );
            assert_eq!(
                spec.packed as u64,
                g["packed"].as_u64().unwrap(),
                "{name} P"
            );
            assert_eq!(spec.rows(), spec.packed, "rectangular programs: P = B x W");
            assert!(spec.packed <= max_rows, "{name} exceeds the declared P");
            widest = widest.max(spec.drafts);
        }
        assert_eq!(widest, 5, "the captured widths top out at W=6");
        assert_eq!(
            doc["staging"]["copy_token_slots"].as_u64().unwrap(),
            7,
            "the copy row reserves seven slots, wider than the captured catalog"
        );

        // The capture: a round stages `query_lengths = W`, W rows of PLE
        // weights and scales, and the package's fixed copy-slot row.
        let st = &doc["staging"];
        let weight_row = st["ple_weight_row_bytes"].as_u64().unwrap();
        let scale_row = st["ple_scale_row_bytes"].as_u64().unwrap();
        for (w, weights, scales) in [
            (
                st["first_width"].as_u64().unwrap(),
                st["first_ple_weights_bytes"].as_u64().unwrap(),
                st["first_ple_scales_bytes"].as_u64().unwrap(),
            ),
            (
                st["second_width"].as_u64().unwrap(),
                st["second_ple_weights_bytes"].as_u64().unwrap(),
                st["second_ple_scales_bytes"].as_u64().unwrap(),
            ),
        ] {
            assert_eq!(weights, w * weight_row, "PLE weights are W rows");
            assert_eq!(scales, w * scale_row, "PLE scales are W rows");
        }

        // The transcript: run the oracle, commit through the host rules, and
        // compare every published token and counter with the script.
        for lane_doc in doc["lanes"].as_array().unwrap() {
            let lim = Limits {
                max_new_tokens: lane_doc["limits"]["max_new_tokens"].as_u64().unwrap() as usize,
                context_tokens: lane_doc["limits"]["context_tokens"].as_u64().unwrap() as usize,
                eos_ids: lane_doc["limits"]["eos_ids"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as u32)
                    .collect(),
                eos: EosPolicy::default(),
                lag_tokens: lane_doc["limits"]["lag_tokens"]
                    .as_u64()
                    .map(|v| v as usize),
                vocab: lane_doc["limits"]["vocab"].as_u64().unwrap() as u32,
            };
            let generation = lane_doc["generation"].as_i64().unwrap();
            let prompt = lane_doc["prompt_tokens"].as_u64().unwrap() as usize;
            let first = lane_doc["first_token"].as_u64().unwrap() as u32;
            let mut ln = Lane::admit(generation, prompt, first, &lim);
            ln.grammar = lane_doc["grammar"].as_bool().unwrap();
            ln.stop_strings = lane_doc["stop_strings"]
                .as_array()
                .unwrap()
                .iter()
                .map(|s| {
                    s.as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_u64().unwrap() as u32)
                        .collect()
                })
                .collect();
            let mut dev = DeviceLane::new(generation, 6, prompt, first, &lim);
            assert_eq!(dev.lag_tokens, lim.lag_tokens);

            for round in lane_doc["rounds"].as_array().unwrap() {
                let graph = SpecGraph::from_name(round["graph"].as_str().unwrap()).unwrap();
                let drafts: Vec<u32> = round["drafts"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as u32)
                    .collect();
                let accepted = round["accepted"].as_u64().unwrap() as usize;
                let sample = round["sample"].as_u64().unwrap() as u32;
                let planned = lane_ceiling(&ln, &lim, &graph);
                let rec = dev.round(&graph, &lim, &drafts, accepted, sample);
                let expect = &round["expect"];
                if let Some(fault) = expect["fault"].as_str() {
                    let got = commit_round(&mut ln, &lim, &graph, planned, &rec, rec.sampled)
                        .unwrap_err();
                    let named = match got {
                        RoundFault::NoTransition => "NoTransition",
                        RoundFault::Inactive => "Inactive",
                        other => panic!("unexpected fault {other}"),
                    };
                    assert_eq!(named, fault, "{fault}");
                    continue;
                }
                let p = commit_round(&mut ln, &lim, &graph, planned, &rec, rec.sampled)
                    .unwrap_or_else(|e| panic!("{} round refused: {e}", round["graph"]));
                let published: Vec<u32> = expect["published"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as u32)
                    .collect();
                assert_eq!(p.published, published);
                assert_eq!(ln.consumed as u64, expect["consumed"].as_u64().unwrap());
                assert_eq!(ln.generated as u64, expect["generated"].as_u64().unwrap());
                let want_end = match expect["end"].as_str() {
                    Some("Stop") => Some(End::Stop),
                    Some("Length") => Some(End::Length),
                    Some("Grammar") => Some(End::Grammar),
                    Some("Device") => Some(End::Device),
                    None => None,
                    other => panic!("unknown end {other:?}"),
                };
                assert_eq!(p.end, want_end);
                assert_eq!(ln.is_finished(), want_end.is_some());
                assert_eq!(ln.pending.map(u64::from), expect["pending"].as_u64());
            }

            let fin = &lane_doc["expect_final"];
            let text: Vec<u32> = fin["text"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            assert_eq!(ln.text, text);
            assert_eq!(ln.consumed as u64, fin["consumed"].as_u64().unwrap());
            assert_eq!(ln.generated as u64, fin["generated"].as_u64().unwrap());
            assert_eq!(ln.is_finished(), fin["end"].is_string());
            assert_eq!(ln.pending.map(u64::from), fin["pending"].as_u64());
            assert_eq!(ln.snapshot_point(), ln.consumed);
        }
    }
}
