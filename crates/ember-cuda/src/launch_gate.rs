//! The lockstep launch gate every rank of a same-process world waits on before
//! each graph launch.

use crate::{BatchFingerprint, SpinBudget, FNV1A_OFFSET, FNV1A_PRIME};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

const GATE_FLAG_ABORTED: u64 = 1 << 0;
const GATE_FLAG_FAILED: u64 = 1 << 1;
const GATE_FLAG_SLOW: u64 = 1 << 2;
const GATE_FLAG_RELEASING: u64 = 1 << 3;
const GATE_GEN_SHIFT: u32 = 4;

/// Packed atomic state for [`LaunchGate::copy_barrier`]:
/// `(epoch << 18) | ABORTED(1<<17) | PARKED(1<<16) | waiting(0..65535)`.
/// Allows both pre-submit and post-drain peer-copy barriers to complete with
/// zero mutex acquisitions on the steady spinning path while remaining
/// linearizable with condvar parking, timeout, and abort.
const COPY_WAIT_MASK: u64 = 0xFFFF;
const COPY_FLAG_PARKED: u64 = 1 << 16;
const COPY_FLAG_ABORTED: u64 = 1 << 17;
const COPY_EPOCH_SHIFT: u32 = 18;

const BANK_EMPTY: u8 = 0;
const BANK_WRITING: u8 = 1;
const BANK_READY: u8 = 2;

const BANK_SEALED: usize = 1 << (usize::BITS - 1);
const BANK_PEER: usize = 1 << (usize::BITS - 2);
const BANK_COUNT_MASK: usize = !(BANK_SEALED | BANK_PEER);

/// Process-unique monotonic identifier for [`LaunchGate`] instances so a
/// rank-local [`MailboxSmCache`] cannot alias across gate lifetimes.
static NEXT_LAUNCH_GATE_ID: AtomicU64 = AtomicU64::new(1);

/// Cache-line padded per-rank launch-gate wait split in nanoseconds, preventing
/// false sharing across concurrent TP ranks exiting the same barrier.
#[repr(align(64))]
struct PaddedSplitNs {
    wait: AtomicU64,
    wake: AtomicU64,
    /// How many times this rank fell through to the condvar (vote and
    /// copy fence). Spin-only waits never count.
    parks: AtomicU64,
}

/// Cache-line padded per-rank single-writer seqlock storing the rank's latest
/// entered [`LaunchIdentity`] lock-free so steady-state fast-path votes avoid
/// `LaunchGate::state` while `last_entered()` and timeout reports stay exact.
#[repr(align(64))]
struct PaddedRankAt {
    /// `0` = never entered, odd = writer updating, even > 0 = consistent entry.
    seq: AtomicU64,
    generation: AtomicU64,
    ordinal: AtomicU64,
    graph_digest: AtomicU64,
    graph_words: [AtomicU64; 4],
    graph_len: AtomicU8,
}

impl PaddedRankAt {
    fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            generation: AtomicU64::new(0),
            ordinal: AtomicU64::new(0),
            graph_digest: AtomicU64::new(0),
            graph_words: [
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ],
            graph_len: AtomicU8::new(0),
        }
    }

    #[inline]
    fn store(&self, id: LaunchIdentity) {
        let words = pack_graph_bytes(&id.graph.bytes);
        let s = self.seq.load(Ordering::Relaxed);
        self.seq.store(s.wrapping_add(1), Ordering::Relaxed);
        std::sync::atomic::fence(Ordering::Release);
        self.generation.store(id.generation, Ordering::Relaxed);
        self.ordinal.store(id.ordinal, Ordering::Relaxed);
        self.graph_digest.store(id.graph.digest, Ordering::Relaxed);
        for (dst, val) in self.graph_words.iter().zip(words) {
            dst.store(val, Ordering::Relaxed);
        }
        self.graph_len.store(id.graph.len, Ordering::Relaxed);
        self.seq.store(s.wrapping_add(2), Ordering::Release);
    }

    fn load(&self) -> Option<LaunchIdentity> {
        loop {
            let s1 = self.seq.load(Ordering::Acquire);
            if s1 == 0 {
                return None;
            }
            if (s1 & 1) != 0 {
                std::hint::spin_loop();
                continue;
            }
            let generation = self.generation.load(Ordering::Relaxed);
            let ordinal = self.ordinal.load(Ordering::Relaxed);
            let digest = self.graph_digest.load(Ordering::Relaxed);
            let words = [
                self.graph_words[0].load(Ordering::Relaxed),
                self.graph_words[1].load(Ordering::Relaxed),
                self.graph_words[2].load(Ordering::Relaxed),
                self.graph_words[3].load(Ordering::Relaxed),
            ];
            let len = self.graph_len.load(Ordering::Relaxed);
            std::sync::atomic::fence(Ordering::Acquire);
            if self.seq.load(Ordering::Relaxed) == s1 {
                return Some(LaunchIdentity {
                    generation,
                    ordinal,
                    graph: GraphLabel {
                        digest,
                        bytes: unpack_graph_bytes(words),
                        len,
                    },
                });
            }
            std::hint::spin_loop();
        }
    }
}

#[inline]
fn pack_graph_bytes(bytes: &[u8; GRAPH_DISPLAY_BYTES]) -> [u64; 4] {
    [
        u64::from_le_bytes(bytes[0..8].try_into().unwrap()),
        u64::from_le_bytes(bytes[8..16].try_into().unwrap()),
        u64::from_le_bytes(bytes[16..24].try_into().unwrap()),
        u64::from_le_bytes(bytes[24..32].try_into().unwrap()),
    ]
}

#[inline]
fn unpack_graph_bytes(words: [u64; 4]) -> [u8; GRAPH_DISPLAY_BYTES] {
    let mut out = [0u8; GRAPH_DISPLAY_BYTES];
    out[0..8].copy_from_slice(&words[0].to_le_bytes());
    out[8..16].copy_from_slice(&words[1].to_le_bytes());
    out[16..24].copy_from_slice(&words[2].to_le_bytes());
    out[24..32].copy_from_slice(&words[3].to_le_bytes());
    out
}

/// One generation's lock-free fast-path arrival bank (`banks[gen & 1]`).
///
/// Double-buffering by `gen & 1` ensures peers waking from generation `g` can
/// read `released_at_ns`/`released_peer` while fast ranks enter generation
/// `g + 1` in the opposite bank; `banks[(g + 1) & 1]` is reset only by the
/// single exclusive releaser of generation `g` (after all `degree` ranks have
/// left `g - 1` and arrived at `g`).
#[repr(align(64))]
struct FastBank {
    claim: AtomicU8,
    arrived: AtomicUsize,
    released_at_ns: AtomicU64,
    released_peer: AtomicBool,
    id_gen: AtomicU64,
    id_ord: AtomicU64,
    graph_digest: AtomicU64,
    graph_words: [AtomicU64; 4],
    graph_len: AtomicU8,
    shape_lanes: AtomicUsize,
    shape_group_count: AtomicUsize,
    shape_group_digest: AtomicU64,
    shape_slot_count: AtomicUsize,
    shape_slot_digest: AtomicU64,
    shape_flags: AtomicU8,
}

impl FastBank {
    fn new() -> Self {
        Self {
            claim: AtomicU8::new(BANK_EMPTY),
            arrived: AtomicUsize::new(0),
            released_at_ns: AtomicU64::new(0),
            released_peer: AtomicBool::new(false),
            id_gen: AtomicU64::new(0),
            id_ord: AtomicU64::new(0),
            graph_digest: AtomicU64::new(0),
            graph_words: [
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ],
            graph_len: AtomicU8::new(0),
            shape_lanes: AtomicUsize::new(0),
            shape_group_count: AtomicUsize::new(0),
            shape_group_digest: AtomicU64::new(0),
            shape_slot_count: AtomicUsize::new(0),
            shape_slot_digest: AtomicU64::new(0),
            shape_flags: AtomicU8::new(0),
        }
    }

    #[inline]
    fn reset(&self) {
        self.claim.store(BANK_EMPTY, Ordering::Relaxed);
        self.arrived.store(0, Ordering::Relaxed);
    }

    #[inline]
    fn write_arrival(&self, id: LaunchIdentity, shape: BatchFingerprint) {
        let words = pack_graph_bytes(&id.graph.bytes);
        let (lanes, gcount, gdig, scount, sdig, sflags) = shape.to_raw_parts();
        self.id_gen.store(id.generation, Ordering::Relaxed);
        self.id_ord.store(id.ordinal, Ordering::Relaxed);
        self.graph_digest.store(id.graph.digest, Ordering::Relaxed);
        for (dst, val) in self.graph_words.iter().zip(words) {
            dst.store(val, Ordering::Relaxed);
        }
        self.graph_len.store(id.graph.len, Ordering::Relaxed);
        self.shape_lanes.store(lanes, Ordering::Relaxed);
        self.shape_group_count.store(gcount, Ordering::Relaxed);
        self.shape_group_digest.store(gdig, Ordering::Relaxed);
        self.shape_slot_count.store(scount, Ordering::Relaxed);
        self.shape_slot_digest.store(sdig, Ordering::Relaxed);
        self.shape_flags.store(sflags, Ordering::Relaxed);
    }

    #[inline]
    fn matches_arrival(&self, id: LaunchIdentity, shape: BatchFingerprint) -> bool {
        let (lanes, gcount, gdig, scount, sdig, sflags) = shape.to_raw_parts();
        if self.id_gen.load(Ordering::Relaxed) != id.generation
            || self.id_ord.load(Ordering::Relaxed) != id.ordinal
            || self.graph_digest.load(Ordering::Relaxed) != id.graph.digest
            || self.graph_len.load(Ordering::Relaxed) != id.graph.len
            || self.shape_lanes.load(Ordering::Relaxed) != lanes
            || self.shape_group_count.load(Ordering::Relaxed) != gcount
            || self.shape_group_digest.load(Ordering::Relaxed) != gdig
            || self.shape_slot_count.load(Ordering::Relaxed) != scount
            || self.shape_slot_digest.load(Ordering::Relaxed) != sdig
            || self.shape_flags.load(Ordering::Relaxed) != sflags
        {
            return false;
        }
        let words = pack_graph_bytes(&id.graph.bytes);
        self.graph_words[0].load(Ordering::Relaxed) == words[0]
            && self.graph_words[1].load(Ordering::Relaxed) == words[1]
            && self.graph_words[2].load(Ordering::Relaxed) == words[2]
            && self.graph_words[3].load(Ordering::Relaxed) == words[3]
    }

    fn read_arrival(&self) -> Arrival {
        let words = [
            self.graph_words[0].load(Ordering::Relaxed),
            self.graph_words[1].load(Ordering::Relaxed),
            self.graph_words[2].load(Ordering::Relaxed),
            self.graph_words[3].load(Ordering::Relaxed),
        ];
        Arrival {
            identity: LaunchIdentity {
                generation: self.id_gen.load(Ordering::Relaxed),
                ordinal: self.id_ord.load(Ordering::Relaxed),
                graph: GraphLabel {
                    digest: self.graph_digest.load(Ordering::Relaxed),
                    bytes: unpack_graph_bytes(words),
                    len: self.graph_len.load(Ordering::Relaxed),
                },
            },
            shape: BatchFingerprint::from_raw_parts(
                self.shape_lanes.load(Ordering::Relaxed),
                self.shape_group_count.load(Ordering::Relaxed),
                self.shape_group_digest.load(Ordering::Relaxed),
                self.shape_slot_count.load(Ordering::Relaxed),
                self.shape_slot_digest.load(Ordering::Relaxed),
                self.shape_flags.load(Ordering::Relaxed),
            ),
        }
    }
}

/// Lock-free 2-bank arrival and wake state so steady-state lockstep launches
/// complete with zero mutex acquisitions across all TP ranks, escalating
/// cleanly to `LaunchGate::state` only on park, mismatch, timeout, or abort.
#[repr(align(64))]
struct GateFastState {
    /// Packed `(generation << 4) | RELEASING(8) | SLOW(4) | FAILED(2) | ABORTED(1)`.
    word: AtomicU64,
    /// Double-buffered arrival & release banks indexed by `(generation & 1)`.
    banks: [FastBank; 2],
    /// Packed lock-free state for `copy_barrier`:
    /// `(epoch << 18) | ABORTED(1<<17) | PARKED(1<<16) | waiting(0..65535)`.
    copy_state: AtomicU64,
}

/// What one gated launch is: the wave (or single-request) generation, the
/// graph, and this rank's lifetime ordinal of gate entries.
///
/// The gate used to compare only [`BatchFingerprint`], which names the lane
/// count and the decode groups. Two ranks that arrived with *different work*
/// under the same lane count therefore released each other: a rank that made
/// one extra maintenance launch (a session-cache snapshot) paired it with a
/// peer's decode launch, the peers then blocked in a collective for a rank
/// that had already moved on, and the lone rank parked at the next barrier
/// until the deadline. The identity is compared on entry, so the barrier where
/// the two ranks disagree fails typed and at once and names both launches.
///
/// `ordinal` is a lifetime counter of every entry, votes included: a rank that
/// skips or adds one entry shifts every later ordinal, so the first barrier the
/// divergent ranks share is the one that refuses them. The ordinal is
/// deliberately not per-wave; a divergence in one wave must not cancel out in
/// the next.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaunchIdentity {
    generation: u64,
    ordinal: u64,
    graph: GraphLabel,
}

/// The longest graph name the identity keeps for the error message. Equality
/// uses the digest, so a longer name still compares exactly; only the printed
/// copy is truncated.
const GRAPH_DISPLAY_BYTES: usize = 32;

/// A graph name reduced to a digest for equality and a bounded copy for the
/// message, so building an identity allocates nothing on the launch path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GraphLabel {
    digest: u64,
    bytes: [u8; GRAPH_DISPLAY_BYTES],
    len: u8,
}

impl LaunchIdentity {
    /// The launch `graph` of wave/request `generation` at this rank's `ordinal`
    /// gate entry.
    pub fn new(generation: u64, ordinal: u64, graph: &str) -> Self {
        Self {
            generation,
            ordinal,
            graph: GraphLabel::new(graph),
        }
    }

    /// The wave or single-request generation this launch belongs to.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// This rank's lifetime count of gate entries, votes included.
    pub fn ordinal(&self) -> u64 {
        self.ordinal
    }

    /// The graph name this entry names, truncated for display.
    fn graph(&self) -> std::borrow::Cow<'_, str> {
        String::from_utf8_lossy(&self.graph.bytes[..self.graph.len as usize])
    }
}

impl GraphLabel {
    fn new(graph: &str) -> Self {
        let bytes = graph.as_bytes();
        let len = bytes.len().min(GRAPH_DISPLAY_BYTES);
        let mut copy = [0u8; GRAPH_DISPLAY_BYTES];
        copy[..len].copy_from_slice(&bytes[..len]);
        Self {
            digest: fnv1a_name(bytes),
            bytes: copy,
            len: len as u8,
        }
    }
}

/// FNV-1a over a graph name, the same fixed function the group digest uses.
fn fnv1a_name(name: &[u8]) -> u64 {
    let mut hash = FNV1A_OFFSET;
    for byte in name {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(FNV1A_PRIME);
    }
    hash
}

impl std::fmt::Display for LaunchIdentity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "wave {} entry {} '{}'",
            self.generation,
            self.ordinal,
            self.graph()
        )
    }
}

/// A typed launch-gate failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LaunchGateError {
    /// The gate was failed explicitly; every current and future wait returns
    /// this reason.
    Aborted(String),
    /// A wait exceeded its deadline and poisoned the gate. `states` is what
    /// each rank of the world last entered, so the one occurrence is
    /// self-explaining: it names the launch the waiting rank sits at and the
    /// launch every silent rank was last seen at.
    TimedOut {
        waiting: usize,
        degree: usize,
        timeout: Duration,
        /// The rank whose wait expired.
        rank: usize,
        /// The launch that rank is waiting at.
        at: LaunchIdentity,
        /// Every rank's last entered launch, indexed by rank.
        states: Vec<(usize, Option<LaunchIdentity>)>,
    },
    /// Two ranks arrived for the same generation with different batch shapes.
    /// Every rank of the generation returns it; it fails only that generation
    /// ([`LaunchGateError::wave_scoped`]).
    ShapeMismatch {
        expected: BatchFingerprint,
        actual: BatchFingerprint,
        generation: u64,
    },
    /// A rank arrived at a barrier holding a different launch than the rank
    /// already waiting there: a different wave/request generation, a different
    /// graph, or a different ordinal (one rank skipped or added an entry).
    /// Every rank of the generation returns it. Only a different graph at the
    /// same wave and ordinal fails just that generation; a different wave or
    /// ordinal poisons the gate.
    IdentityMismatch {
        /// The rank that arrived with `actual`.
        rank: usize,
        /// The launch the barrier already holds.
        expected: LaunchIdentity,
        /// The launch `rank` arrived with.
        actual: LaunchIdentity,
    },
}

impl std::fmt::Display for LaunchGateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Aborted(reason) => write!(f, "launch gate aborted: {reason}"),
            Self::TimedOut {
                waiting,
                degree,
                timeout,
                rank,
                at,
                states,
            } => {
                write!(
                    f,
                    "launch gate timed out after {timeout:?}: only {waiting} of {degree} ranks \
                     reached the launch barrier; rank {rank} waiting at {at}; rank states:"
                )?;
                for (other, state) in states {
                    match state {
                        Some(identity) => write!(f, " rank {other} at {identity}")?,
                        None => write!(f, " rank {other} has not entered the gate")?,
                    }
                    if *other == *rank {
                        write!(f, " (waiting)")?;
                    }
                    if *other + 1 < states.len() {
                        write!(f, ";")?;
                    }
                }
                Ok(())
            }
            Self::ShapeMismatch {
                expected,
                actual,
                generation,
            } => write!(
                f,
                "launch gate shape mismatch in generation {generation}: expected {expected}, \
                 actual {actual}"
            ),
            Self::IdentityMismatch {
                rank,
                expected,
                actual,
            } => write!(
                f,
                "launch gate identity mismatch: rank {rank} arrived at {actual} while the \
                 barrier already holds {expected}"
            ),
        }
    }
}

impl std::error::Error for LaunchGateError {}

impl LaunchGateError {
    /// Whether this failure fails only the wave whose entry it names.
    ///
    /// A shape mismatch, and an identity mismatch at the same wave and ordinal
    /// (only the graph differs), are found at the barrier before any rank is
    /// released from it. Every rank made the same entries up to this one, none
    /// launched this one, and the gate keeps the generation open until every
    /// rank has taken the same failed entry, so every rank's ordinal stays
    /// aligned and the next wave opens a fresh generation. The world may fail
    /// that wave alone.
    ///
    /// A timeout, an abort, and an identity whose wave or ordinal differs (the
    /// ranks' entry histories have already diverged) stay terminal.
    pub fn wave_scoped(&self) -> bool {
        match self {
            Self::ShapeMismatch { .. } => true,
            Self::IdentityMismatch {
                expected, actual, ..
            } => expected.generation == actual.generation && expected.ordinal == actual.ordinal,
            Self::Aborted(_) | Self::TimedOut { .. } => false,
        }
    }
}

/// A bounded, reusable lockstep gate for graph launches.
///
/// Every rank in a same-process world waits here immediately before
/// `cuGraphLaunch`. The gate releases when all `degree` ranks have arrived, so a
/// rank cannot launch its graph while a peer is still staging an earlier one.
/// It is reusable: one wait per launch generation, in order.
///
/// Every entry carries a [`LaunchIdentity`] (wave/request generation, graph,
/// lifetime ordinal) and a [`BatchFingerprint`] (lane count, decode groups).
/// The first arrival records both; a later arrival with a different *identity*
/// fails the generation with a typed `IdentityMismatch`, and one with the same
/// identity but a different *shape* fails it with `ShapeMismatch`. Either way
/// the already-waiting ranks wake at once and the error names both arrivals,
/// instead of pairing unlike launches and parking the world until the deadline.
///
/// A wave-scoped failure ([`LaunchGateError::wave_scoped`]) fails only its
/// generation: every rank takes the failed entry once and returns the same
/// error, and the last one to take it skips the generation, so the next wave
/// opens a fresh barrier. A rank that took the entry and comes back before its
/// peers did waits for the generation to close. A rank that arrives at a
/// failed generation with a different wave or ordinal poisons the gate.
/// Every other failure poisons the gate for good.
///
/// `abort` wakes every waiter with an error, so a rank that fails while its
/// peers wait produces a typed refusal on every rank instead of a hang. A wait
/// also has a deadline; exceeding it is an error, never a silent release. The
/// deadline is a boot setting ([`LaunchGate::new`]) so a serving boot can use
/// tens of seconds instead of the old hard-coded 600.
///
/// A timeout **poisons** the gate: the waiting count is decremented and the gate
/// records the timeout as its abort cause, so every later wait returns an error
/// and a partially filled barrier can never be completed by a later rank.
/// Without that, one timed-out waiter followed by a single arriving rank would
/// satisfy `waiting >= degree` and release a world that never met. The timeout
/// error also carries every rank's last entered launch, so one occurrence names
/// where each rank was instead of only how many arrived.
pub struct LaunchGate {
    id: u64,
    degree: usize,
    /// The deadline a plain [`LaunchGate::wait`] uses.
    timeout: Duration,
    pub(crate) copy_timeout: Duration,
    on_copy_fault: Option<fn(&str)>,
    origin: Instant,
    /// The spin before a vote or copy fence parks.
    spin: SpinBudget,
    /// Each rank's last released wait split in ns, `(entry -> release,
    /// release -> this rank's wake)`. Cache-line padded and stored lock-free
    /// so `last_wait_ns` and concurrent peer exits never share a cache line.
    split_ns: Box<[PaddedSplitNs]>,
    /// Each rank's last entered launch, kept lock-free in a per-rank seqlock
    /// so fast-path votes avoid `self.state` while timeout and stall reports
    /// stay exact.
    rank_at: Box<[PaddedRankAt]>,
    fast: GateFastState,
    state: Mutex<GateState>,
    cv: Condvar,
    // A mailbox can arm before a sibling builds its graph. Only a complete
    // peer-free census permits an upload that depends on this graph running.
    copy_catalog: Mutex<HashMap<String, Vec<Option<bool>>>>,
    copy_catalog_version: AtomicU64,
    copy_fault: AtomicBool,
}

/// Rank-local lock-free cache of [`LaunchGate::mailbox_needs_sm`] keyed by
/// `(gate_id, copy_catalog_version)`.
///
/// The copy-graph census only changes when a rank registers a graph at boot or
/// lazy build (`note_copy_graph`), whereas `prepare_mailbox_copy` runs on every
/// Engram launch. Checking one `Acquire` version load and a single-entry hot
/// graph slot avoids locking `LaunchGate::copy_catalog` on steady decode rounds
/// while immediately observing every catalog update.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[derive(Default)]
pub struct MailboxSmCache {
    gate_id: u64,
    version: u64,
    last_graph: Option<String>,
    last_needs_sm: bool,
    entries: HashMap<String, bool>,
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
impl MailboxSmCache {
    pub fn needs_sm(&mut self, gate: &LaunchGate, graph: &str) -> bool {
        let gate_id = gate.id();
        let version = gate.copy_catalog_version();
        if self.gate_id == gate_id && self.version == version {
            if self.last_graph.as_deref() == Some(graph) {
                return self.last_needs_sm;
            }
            if let Some(&needs_sm) = self.entries.get(graph) {
                self.set_last(graph, needs_sm);
                return needs_sm;
            }
        } else {
            self.gate_id = gate_id;
            self.entries.clear();
            self.last_graph = None;
        }
        let (snap_version, needs_sm) = gate.mailbox_needs_sm_versioned(graph);
        if snap_version != self.version {
            self.entries.clear();
            self.last_graph = None;
            self.version = snap_version;
        }
        self.entries.insert(graph.to_owned(), needs_sm);
        self.set_last(graph, needs_sm);
        needs_sm
    }

    fn set_last(&mut self, graph: &str, needs_sm: bool) {
        match &mut self.last_graph {
            Some(buf) => {
                buf.clear();
                buf.push_str(graph);
            }
            None => self.last_graph = Some(graph.to_owned()),
        }
        self.last_needs_sm = needs_sm;
    }
}

/// What the first arrival of the current generation recorded.
#[derive(Clone, Copy)]
struct Arrival {
    identity: LaunchIdentity,
    shape: BatchFingerprint,
}

struct GateState {
    generation: u64,
    waiting: usize,
    parked_waiters: usize,
    aborted: Option<LaunchGateError>,
    /// The current generation's wave-scoped failure, open until every rank has
    /// taken it.
    failed: Option<FailedGeneration>,
    arrival: Option<Arrival>,
    peer_arrived: bool,
    released_peer: bool,
    /// When the last arriver released the previous generation. A waiter of
    /// that generation reads it before any later release: the next
    /// generation needs this waiter's own arrival.
    released_at: Option<Instant>,
}

/// The current generation, failed before any rank was released from it. It
/// is always the current generation: the gate cannot advance until every rank
/// has taken it.
struct FailedGeneration {
    error: LaunchGateError,
    /// The entry the barrier held: every rank must take the failed entry at
    /// this wave and ordinal.
    at: LaunchIdentity,
    /// The ranks that took the failed entry so far.
    consumed: Vec<bool>,
}

impl LaunchGate {
    /// A gate for `degree` ranks whose plain waits expire after `timeout`.
    pub fn new(degree: usize, timeout: Duration) -> Arc<Self> {
        Self::with_copy_policy(degree, timeout, Duration::from_secs(30), None)
    }

    /// A serving world supplies its device-progress bound and fault-stop hook.
    /// Neither a slow device nor its cleanup is bounded by a rank-arrival timer.
    pub fn with_copy_policy(
        degree: usize,
        timeout: Duration,
        copy_timeout: Duration,
        on_copy_fault: Option<fn(&str)>,
    ) -> Arc<Self> {
        Self::with_spin(
            degree,
            timeout,
            copy_timeout,
            on_copy_fault,
            SpinBudget::barrier(),
        )
    }

    /// [`Self::with_copy_policy`] with an explicit spin budget instead of the
    /// process's `EMBER_BARRIER_*` switches.
    pub fn with_spin(
        degree: usize,
        timeout: Duration,
        copy_timeout: Duration,
        on_copy_fault: Option<fn(&str)>,
        spin: SpinBudget,
    ) -> Arc<Self> {
        assert!(
            degree <= COPY_WAIT_MASK as usize,
            "LaunchGate degree {degree} exceeds copy_barrier capacity {COPY_WAIT_MASK}"
        );
        Arc::new(Self {
            id: NEXT_LAUNCH_GATE_ID.fetch_add(1, Ordering::Relaxed),
            degree,
            timeout,
            copy_timeout,
            on_copy_fault,
            origin: Instant::now(),
            spin,
            split_ns: (0..degree)
                .map(|_| PaddedSplitNs {
                    wait: AtomicU64::new(0),
                    wake: AtomicU64::new(0),
                    parks: AtomicU64::new(0),
                })
                .collect(),
            rank_at: (0..degree).map(|_| PaddedRankAt::new()).collect(),
            fast: GateFastState {
                word: AtomicU64::new(0),
                banks: [FastBank::new(), FastBank::new()],
                copy_state: AtomicU64::new(0),
            },
            copy_catalog: Mutex::new(HashMap::new()),
            copy_catalog_version: AtomicU64::new(0),
            copy_fault: AtomicBool::new(false),
            state: Mutex::new(GateState {
                generation: 0,
                waiting: 0,
                parked_waiters: 0,
                aborted: None,
                failed: None,
                arrival: None,
                peer_arrived: false,
                released_peer: false,
                released_at: None,
            }),
            cv: Condvar::new(),
        })
    }

    /// Snapshot every rank's last entered launch from the lock-free per-rank
    /// seqlocks.
    fn snapshot_last_entered(&self) -> Vec<(usize, Option<LaunchIdentity>)> {
        self.rank_at
            .iter()
            .enumerate()
            .map(|(r, slot)| (r, slot.load()))
            .collect()
    }

    /// Synchronise `GateState` with any generations released on the lock-free
    /// fast path and (unless `stop_if_past` is already satisfied) atomically
    /// escalate the current generation into mutex-owned `GATE_FLAG_SLOW` mode,
    /// absorbing any already-committed fast-bank arrivals.
    ///
    /// Precondition: caller holds `self.state.lock()`.
    fn seal_or_sync_fast(&self, state: &mut GateState, stop_if_past: Option<u64>) {
        loop {
            let word = self.fast.word.load(Ordering::Acquire);
            if (word & GATE_FLAG_RELEASING) != 0 {
                // Fast releaser is a few nanoseconds from advancing `word` to
                // `(fast_gen + 1) << GATE_GEN_SHIFT` with zero lock dependencies.
                std::hint::spin_loop();
                continue;
            }
            let fast_gen = word >> GATE_GEN_SHIFT;
            if fast_gen > state.generation {
                let prev = &self.fast.banks[((fast_gen - 1) & 1) as usize];
                state.generation = fast_gen;
                state.waiting = 0;
                state.arrival = None;
                state.peer_arrived = false;
                state.released_peer = prev.released_peer.load(Ordering::Relaxed);
                let rel_ns = prev.released_at_ns.load(Ordering::Relaxed);
                state.released_at = Some(self.origin + Duration::from_nanos(rel_ns));
            }
            if stop_if_past.is_some_and(|g| state.generation != g) {
                return;
            }
            if (word & (GATE_FLAG_ABORTED | GATE_FLAG_FAILED | GATE_FLAG_SLOW)) != 0 {
                return;
            }
            if self
                .fast
                .word
                .compare_exchange(
                    word,
                    word | GATE_FLAG_SLOW,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_err()
            {
                continue;
            }
            // `word` is now `(fast_gen << GATE_GEN_SHIFT) | GATE_FLAG_SLOW`
            // and we hold `self.state.lock()`: no fast releaser can advance
            // `fast_gen` or reset either bank. Seal the active bank and absorb
            // any fast-path arrivals committed before sealing.
            let bank = &self.fast.banks[(fast_gen & 1) as usize];
            let prev = bank.arrived.fetch_or(BANK_SEALED, Ordering::AcqRel);
            let count = prev & BANK_COUNT_MASK;
            if count > 0 {
                debug_assert_eq!(bank.claim.load(Ordering::Acquire), BANK_READY);
                state.waiting = count;
                state.peer_arrived = (prev & BANK_PEER) != 0;
                state.arrival = Some(bank.read_arrival());
            }
            return;
        }
    }

    /// Publish `(generation, slow, failed, aborted)` atomically while holding
    /// `self.state`. When `aborted` and `failed` are `None` and `keep_slow` is
    /// `false` (a fresh generation opening), all flag bits are zero so the next
    /// generation resumes lock-free fast mode.
    #[inline]
    fn publish_fast(&self, state: &GateState, keep_slow: bool) {
        let mut flags = 0u64;
        if state.aborted.is_some() {
            flags |= GATE_FLAG_ABORTED | GATE_FLAG_SLOW;
            self.fast
                .copy_state
                .fetch_or(COPY_FLAG_ABORTED, Ordering::Release);
        }
        if state.failed.is_some() {
            flags |= GATE_FLAG_FAILED | GATE_FLAG_SLOW;
        }
        if keep_slow {
            flags |= GATE_FLAG_SLOW;
        }
        self.fast.word.store(
            (state.generation << GATE_GEN_SHIFT) | flags,
            Ordering::Release,
        );
    }

    /// Release the current generation while holding `self.state.lock()`,
    /// resetting the next generation's fast bank before advancing `fast.word`
    /// so the following generation resumes lock-free fast mode.
    fn release_generation_locked(
        &self,
        mut state: std::sync::MutexGuard<'_, GateState>,
        rank: usize,
        entered: Instant,
    ) -> bool {
        let closed_gen = state.generation;
        state.waiting = 0;
        state.generation += 1;
        state.arrival = None;
        state.released_peer = std::mem::take(&mut state.peer_arrived);
        let released = Instant::now();
        state.released_at = Some(released);
        let closed_bank = &self.fast.banks[(closed_gen & 1) as usize];
        closed_bank.released_at_ns.store(
            nanos(released.saturating_duration_since(self.origin)),
            Ordering::Relaxed,
        );
        closed_bank
            .released_peer
            .store(state.released_peer, Ordering::Relaxed);
        // Every rank has exited `closed_gen - 1` and arrived at `closed_gen`,
        // so `banks[(closed_gen + 1) & 1]` is idle; reset it before exposing
        // `closed_gen + 1` in fast mode.
        self.fast.banks[(state.generation & 1) as usize].reset();
        self.publish_fast(&state, false);
        let wake_cv = state.parked_waiters > 0;
        let released_peer = state.released_peer;
        drop(state);
        if wake_cv {
            self.cv.notify_all();
        }
        self.split_ns[rank].wait.store(
            nanos(released.saturating_duration_since(entered)),
            Ordering::Relaxed,
        );
        self.split_ns[rank].wake.store(0, Ordering::Relaxed);
        released_peer
    }

    /// The deadline a plain [`wait`](Self::wait) uses.
    pub fn timeout(&self) -> Duration {
        self.timeout
    }

    /// `rank`'s last released gate wait, `(to the last arrival, from that
    /// arrival to this rank's wake)`, in nanoseconds. A failed or aborted
    /// entry leaves the previous value; an out-of-range rank reads `(0, 0)`.
    pub fn last_wait_ns(&self, rank: usize) -> (u64, u64) {
        self.split_ns
            .get(rank)
            .map(|slot| {
                (
                    slot.wait.load(Ordering::Relaxed),
                    slot.wake.load(Ordering::Relaxed),
                )
            })
            .unwrap_or((0, 0))
    }

    /// Process-unique identifier of this gate instance.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// Monotonic version incremented whenever `note_copy_graph` changes the
    /// copy-graph census.
    pub fn copy_catalog_version(&self) -> u64 {
        self.copy_catalog_version.load(Ordering::Acquire)
    }

    /// How many times `rank` has parked on the gate's condvar (vote and copy
    /// fence) since the gate was built; an out-of-range rank reads 0.
    pub fn parks(&self, rank: usize) -> u64 {
        self.split_ns
            .get(rank)
            .map_or(0, |slot| slot.parks.load(Ordering::Relaxed))
    }

    #[inline]
    fn note_park(&self, rank: usize) {
        if let Some(slot) = self.split_ns.get(rank) {
            slot.parks.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn note_copy_graph(&self, rank: usize, graph: &str, peer: bool) {
        if rank >= self.degree {
            return;
        }
        let mut catalog = self.copy_catalog.lock().unwrap_or_else(|e| e.into_inner());
        let ranks = catalog
            .entry(graph.to_owned())
            .or_insert_with(|| vec![None; self.degree]);
        let next = Some(peer || ranks[rank] == Some(true));
        if ranks[rank] != next {
            ranks[rank] = next;
            self.copy_catalog_version.fetch_add(1, Ordering::Release);
        }
    }

    pub fn mailbox_needs_sm(&self, graph: &str) -> bool {
        self.copy_catalog
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(graph)
            .is_none_or(|ranks| ranks.iter().any(|r| *r != Some(false)))
    }

    /// Snapshot `(copy_catalog_version, mailbox_needs_sm(graph))` under the
    /// same lock so a rank-local [`MailboxSmCache`] cannot pair an older
    /// verdict with a newer version.
    pub fn mailbox_needs_sm_versioned(&self, graph: &str) -> (u64, bool) {
        let catalog = self.copy_catalog.lock().unwrap_or_else(|e| e.into_inner());
        let version = self.copy_catalog_version.load(Ordering::Acquire);
        let needs_sm = catalog
            .get(graph)
            .is_none_or(|ranks| ranks.iter().any(|r| *r != Some(false)));
        (version, needs_sm)
    }

    pub fn copy_faulted(&self) -> bool {
        self.copy_fault.load(Ordering::Acquire)
    }

    pub(crate) fn fail_copy(&self, cause: String) {
        // The callback can abort this world. Never hold the gate lock across
        // it; arm the process stop before waking a peer into launch cleanup.
        if let Some(stop) = self.on_copy_fault {
            stop(&cause);
        }
        self.copy_fault.store(true, Ordering::Release);
        self.abort(cause);
    }

    /// OR the exec flags: source and destination ranks need not have symmetric
    /// binds. Each rank owns its CUDA submission thread. No rank submits until
    /// all prior DMA has finished; none resumes host transfers until all graphs
    /// finish. No mutex is held across a collective or a device wait.
    pub fn launch<T>(
        &self,
        rank: usize,
        id: LaunchIdentity,
        shape: BatchFingerprint,
        peer: bool,
        drain_copies: impl FnOnce() -> anyhow::Result<()>,
        submit: impl FnOnce() -> anyhow::Result<T>,
        drain_graph: impl FnOnce() -> anyhow::Result<()>,
    ) -> anyhow::Result<T> {
        if !self.vote(rank, id, shape, self.timeout, peer)? {
            return submit();
        }
        // Any panic unwind inside a protected peer-copy epoch must poison
        // `copy_fault` and abort the gate before dropping stack frames so
        // sibling ranks do not stall in `copy_barrier` until `copy_timeout`
        // and no later host/peer Copy Engine transfer can overlap live peer
        // graphs.
        struct UnwindCopyFault<'a> {
            gate: &'a LaunchGate,
            rank: usize,
            id: LaunchIdentity,
            armed: bool,
        }
        impl Drop for UnwindCopyFault<'_> {
            fn drop(&mut self) {
                if self.armed {
                    self.gate.fail_copy(format!(
                        "rank {} peer-copy epoch {}: panicked before confirmed drain",
                        self.rank, self.id
                    ));
                }
            }
        }
        let mut unwind = UnwindCopyFault {
            gate: self,
            rank,
            id,
            armed: true,
        };
        let mut entered_submit = false;
        let result: anyhow::Result<T> = (|| {
            drain_copies()?;
            self.copy_barrier(rank, id, false)?;
            entered_submit = true;
            let value = submit()?;
            drain_graph()?;
            self.copy_barrier(rank, id, true)?;
            Ok(value)
        })();
        unwind.armed = false;
        if let Err(e) = &result {
            if !entered_submit && matches!(e.downcast_ref(), Some(LaunchGateError::TimedOut { .. }))
            {
                // Pre-submit rendezvous: no graph was released. Keep the
                // typed launch timeout; any rank with unretired DMA requests
                // its own fault stop from the stream drain.
                self.copy_fault.store(true, Ordering::Release);
            } else {
                self.fail_copy(format!("rank {rank} peer-copy epoch {id}: {e}"));
            }
        }
        result
    }

    // These two internal rendezvous are not model launches. Keep them out of
    // the public generation count, identity and host-arrival timing. A fast
    // rank cannot advance the epoch twice without the slow rank's next arrival.
    fn copy_barrier(&self, rank: usize, id: LaunchIdentity, submitted: bool) -> anyhow::Result<()> {
        let entered = Instant::now();
        let deadline = entered + self.copy_timeout;
        let degree_u64 = self.degree as u64;

        // Lock-free atomic arrival: increments `waiting` in the current epoch,
        // or rolls `(epoch + 1) << COPY_EPOCH_SHIFT` (clearing `waiting` and
        // `COPY_FLAG_PARKED`) when the final rank arrives. Zero mutex
        // acquisitions on the steady non-parking path.
        let (epoch, is_last, had_parked) = loop {
            let cur = self.fast.copy_state.load(Ordering::Acquire);
            if (cur & COPY_FLAG_ABORTED) != 0
                || (self.fast.word.load(Ordering::Acquire) & GATE_FLAG_ABORTED) != 0
            {
                let state = self
                    .state
                    .lock()
                    .map_err(|_| anyhow::anyhow!("launch gate mutex poisoned"))?;
                if let Some(error) = &state.aborted {
                    return Err(error.clone().into());
                }
                continue;
            }
            let epoch = cur >> COPY_EPOCH_SHIFT;
            let waiting = cur & COPY_WAIT_MASK;
            let next_waiting = waiting + 1;
            if next_waiting == degree_u64 {
                let next_word = epoch.wrapping_add(1) << COPY_EPOCH_SHIFT;
                if self
                    .fast
                    .copy_state
                    .compare_exchange_weak(cur, next_word, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    break (epoch, true, (cur & COPY_FLAG_PARKED) != 0);
                }
            } else {
                let next_word = cur + 1;
                if self
                    .fast
                    .copy_state
                    .compare_exchange_weak(cur, next_word, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    break (epoch, false, false);
                }
            }
        };

        if is_last {
            if had_parked {
                // Synchronize with any rank setting `COPY_FLAG_PARKED` under
                // `self.state` before signaling `self.cv` so no wakeup is lost.
                let _guard = self
                    .state
                    .lock()
                    .map_err(|_| anyhow::anyhow!("launch gate mutex poisoned"))?;
                drop(_guard);
                self.cv.notify_all();
            }
            return Ok(());
        }

        if !self.copy_timeout.is_zero() && !self.spin.is_zero() {
            let mut backoff = self.spin.backoff(entered, deadline);
            loop {
                let cur = self.fast.copy_state.load(Ordering::Acquire);
                if (cur & COPY_FLAG_ABORTED) != 0
                    || (self.fast.word.load(Ordering::Acquire) & GATE_FLAG_ABORTED) != 0
                {
                    break;
                }
                if (cur >> COPY_EPOCH_SHIFT) != epoch {
                    return Ok(());
                }
                if !backoff() {
                    break;
                }
            }
        }

        // Slow path: spin window elapsed (or spin disabled) or gate aborted.
        let mut state = self
            .state
            .lock()
            .map_err(|_| anyhow::anyhow!("launch gate mutex poisoned"))?;
        if let Some(error) = &state.aborted {
            return Err(error.clone().into());
        }
        // Mark `COPY_FLAG_PARKED` strictly on `epoch` while holding `self.state`
        // so the last arriver either already advanced `epoch` (observed below)
        // or observes `had_parked == true` and synchronizes on `self.state`
        // before calling `cv.notify_all()`.
        loop {
            let cur = self.fast.copy_state.load(Ordering::Acquire);
            if (cur & COPY_FLAG_ABORTED) != 0 {
                if let Some(error) = &state.aborted {
                    return Err(error.clone().into());
                }
                return Err(
                    LaunchGateError::Aborted(format!("peer-copy barrier {id} aborted")).into(),
                );
            }
            if (cur >> COPY_EPOCH_SHIFT) != epoch {
                return Ok(());
            }
            if (cur & COPY_FLAG_PARKED) != 0 {
                break;
            }
            if self
                .fast
                .copy_state
                .compare_exchange_weak(
                    cur,
                    cur | COPY_FLAG_PARKED,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_ok()
            {
                break;
            }
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if !remaining.is_zero() {
            self.note_park(rank);
            #[cfg(test)]
            crate::wait_observer::parking();
            let (next, _) = self
                .cv
                .wait_timeout_while(state, remaining, |s| {
                    s.aborted.is_none()
                        && (self.fast.copy_state.load(Ordering::Acquire) >> COPY_EPOCH_SHIFT)
                            == epoch
                })
                .map_err(|_| anyhow::anyhow!("launch gate mutex poisoned"))?;
            state = next;
        }
        if let Some(error) = &state.aborted {
            return Err(error.clone().into());
        }
        // Atomically transition `epoch` to `ABORTED` only if the final rank has
        // not already released it while `wait_timeout_while` was waking.
        let timed_out_waiting = loop {
            let cur = self.fast.copy_state.load(Ordering::Acquire);
            if (cur >> COPY_EPOCH_SHIFT) != epoch {
                return Ok(());
            }
            if (cur & COPY_FLAG_ABORTED) != 0 {
                break (cur & COPY_WAIT_MASK) as usize;
            }
            if self
                .fast
                .copy_state
                .compare_exchange_weak(
                    cur,
                    cur | COPY_FLAG_ABORTED,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_ok()
            {
                break (cur & COPY_WAIT_MASK) as usize;
            }
        };
        self.seal_or_sync_fast(&mut state, None);
        let error = if submitted {
            LaunchGateError::Aborted(format!(
                "unproven device completion at peer-copy fence {id}"
            ))
        } else {
            LaunchGateError::TimedOut {
                waiting: timed_out_waiting,
                degree: self.degree,
                timeout: self.copy_timeout,
                rank,
                at: id,
                states: self.snapshot_last_entered(),
            }
        };
        state.aborted = Some(error.clone());
        self.publish_fast(&state, true);
        self.cv.notify_all();
        Err(error.into())
    }

    /// Wait for every rank at this launch with the gate's configured deadline.
    pub fn wait(
        &self,
        rank: usize,
        identity: LaunchIdentity,
        shape: BatchFingerprint,
    ) -> anyhow::Result<()> {
        self.wait_within(rank, identity, shape, self.timeout)
    }

    /// Wait for every rank at this launch, expiring after `timeout`.
    ///
    /// The first arrival records `identity` and `shape` for the generation. A
    /// later arrival with a different identity fails the generation with
    /// `IdentityMismatch`; one with the same identity and a different shape
    /// fails it with `ShapeMismatch`. Both return immediately: the
    /// already-waiting ranks wake and return the same typed error instead of
    /// waiting out the deadline, and a rank that arrives at the failed
    /// generation later returns it too.
    pub fn wait_within(
        &self,
        rank: usize,
        identity: LaunchIdentity,
        shape: BatchFingerprint,
        timeout: Duration,
    ) -> anyhow::Result<()> {
        self.vote(rank, identity, shape, timeout, false).map(|_| ())
    }

    fn vote(
        &self,
        rank: usize,
        identity: LaunchIdentity,
        shape: BatchFingerprint,
        timeout: Duration,
        peer: bool,
    ) -> anyhow::Result<bool> {
        if rank >= self.degree {
            anyhow::bail!(
                "rank {rank} entered the launch gate of a {} rank world",
                self.degree
            );
        }
        let entered = Instant::now();
        // Fast lock-free 2-bank path: zero mutex acquisitions across all ranks
        // when the generation is healthy and spinning is enabled.
        if !timeout.is_zero() && !self.spin.is_zero() && self.degree <= (BANK_COUNT_MASK / 2) {
            let mut word = self.fast.word.load(Ordering::Acquire);
            while (word & GATE_FLAG_RELEASING) != 0 {
                std::hint::spin_loop();
                word = self.fast.word.load(Ordering::Acquire);
            }
            if (word & (GATE_FLAG_ABORTED | GATE_FLAG_FAILED | GATE_FLAG_SLOW)) == 0 {
                let generation = word >> GATE_GEN_SHIFT;
                let bank = &self.fast.banks[(generation & 1) as usize];
                let claimed_by_us = if bank.claim.load(Ordering::Acquire) == BANK_EMPTY {
                    if (bank.arrived.load(Ordering::Acquire) & BANK_SEALED) != 0 {
                        return self.vote_slow(entered, rank, identity, shape, timeout, peer);
                    }
                    bank.claim
                        .compare_exchange(
                            BANK_EMPTY,
                            BANK_WRITING,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok()
                } else {
                    false
                };
                if claimed_by_us {
                    bank.write_arrival(identity, shape);
                    bank.claim.store(BANK_READY, Ordering::Release);
                } else {
                    while bank.claim.load(Ordering::Acquire) != BANK_READY {
                        std::hint::spin_loop();
                    }
                    if !bank.matches_arrival(identity, shape) {
                        return self.vote_slow(entered, rank, identity, shape, timeout, peer);
                    }
                }
                let peer_bit = if peer { BANK_PEER } else { 0 };
                let arrived_res =
                    bank.arrived
                        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                            if (cur & BANK_SEALED) != 0 {
                                None
                            } else {
                                Some(((cur & BANK_COUNT_MASK) + 1) | (cur & BANK_PEER) | peer_bit)
                            }
                        });
                let prev = match arrived_res {
                    Ok(prev) => prev,
                    Err(_) => {
                        return self.vote_slow(entered, rank, identity, shape, timeout, peer);
                    }
                };
                self.rank_at[rank].store(identity);
                let new_count = (prev & BANK_COUNT_MASK) + 1;
                let any_peer = ((prev & BANK_PEER) | peer_bit) != 0;
                if new_count >= self.degree {
                    let expected_word = generation << GATE_GEN_SHIFT;
                    if self
                        .fast
                        .word
                        .compare_exchange(
                            expected_word,
                            expected_word | GATE_FLAG_RELEASING,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok()
                    {
                        let released = Instant::now();
                        let rel_ns = nanos(released.saturating_duration_since(self.origin));
                        bank.released_at_ns.store(rel_ns, Ordering::Relaxed);
                        bank.released_peer.store(any_peer, Ordering::Relaxed);
                        self.fast.banks[((generation + 1) & 1) as usize].reset();
                        self.fast
                            .word
                            .store((generation + 1) << GATE_GEN_SHIFT, Ordering::Release);
                        self.split_ns[rank].wait.store(
                            nanos(released.saturating_duration_since(entered)),
                            Ordering::Relaxed,
                        );
                        self.split_ns[rank].wake.store(0, Ordering::Relaxed);
                        return Ok(any_peer);
                    }
                    return self
                        .vote_slow_after_counted(entered, rank, identity, generation, timeout);
                }
                if let Some(released_peer) =
                    self.spin_for_release(rank, generation, entered, timeout)
                {
                    return Ok(released_peer);
                }
                return self.vote_slow_after_counted(entered, rank, identity, generation, timeout);
            }
        }
        self.vote_slow(entered, rank, identity, shape, timeout, peer)
    }

    /// Bounded two-stage adaptive spin watching `fast.word` for `generation` to
    /// release cleanly; returns `Some(released_peer)` on lock-free wake or
    /// `None` when the caller should escalate to `self.state`.
    fn spin_for_release(
        &self,
        rank: usize,
        generation: u64,
        entered: Instant,
        timeout: Duration,
    ) -> Option<bool> {
        let deadline = entered + timeout;
        let bank = &self.fast.banks[(generation & 1) as usize];
        let mut backoff = self.spin.backoff(entered, deadline);
        loop {
            let word = self.fast.word.load(Ordering::Acquire);
            if (word & GATE_FLAG_ABORTED) != 0 {
                return None;
            }
            if (word >> GATE_GEN_SHIFT) != generation {
                // Generation `generation` released cleanly; `bank.released_*`
                // stays immutable until this rank itself returns and arrives
                // at `generation + 1`.
                let now = Instant::now();
                let entered_ns = nanos(entered.saturating_duration_since(self.origin));
                let now_ns = nanos(now.saturating_duration_since(self.origin));
                let rel_ns = bank.released_at_ns.load(Ordering::Relaxed);
                let released_peer = bank.released_peer.load(Ordering::Relaxed);
                self.split_ns[rank]
                    .wait
                    .store(rel_ns.saturating_sub(entered_ns), Ordering::Relaxed);
                self.split_ns[rank]
                    .wake
                    .store(now_ns.saturating_sub(rel_ns), Ordering::Relaxed);
                return Some(released_peer);
            }
            if (word & GATE_FLAG_FAILED) != 0 || !backoff() {
                return None;
            }
        }
    }

    fn vote_slow(
        &self,
        entered: Instant,
        rank: usize,
        identity: LaunchIdentity,
        shape: BatchFingerprint,
        timeout: Duration,
        peer: bool,
    ) -> anyhow::Result<bool> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| anyhow::anyhow!("launch gate mutex poisoned"))?;
        self.seal_or_sync_fast(&mut state, None);
        let deadline = entered + timeout;
        // A rank that already took a failed generation's entry and comes back
        // before every peer took theirs waits for the generation to close: it
        // must not open the next generation while a peer can still arrive at
        // the failed one.
        loop {
            if let Some(error) = &state.aborted {
                return Err(error.clone().into());
            }
            if !state
                .failed
                .as_ref()
                .is_some_and(|failed| failed.consumed[rank])
            {
                break;
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(self
                    .poison_timeout(&mut state, rank, identity, timeout, false)
                    .into());
            }
            #[cfg(test)]
            crate::wait_observer::parking();
            state.parked_waiters += 1;
            self.note_park(rank);
            state = self
                .cv
                .wait_timeout(state, deadline - now)
                .map_err(|_| anyhow::anyhow!("launch gate mutex poisoned"))?
                .0;
            state.parked_waiters -= 1;
        }
        // If this rank parked waiting for a failed generation to close,
        // `skip_generation` may have opened the next generation in fast mode
        // before we woke. Re-seal so `state` and `fast.word` stay unified
        // before mutating `state.arrival` or `state.waiting`.
        self.seal_or_sync_fast(&mut state, None);
        self.rank_at[rank].store(identity);
        if let Some(error) = self.take_failed(&mut state, rank, identity) {
            return Err(error.into());
        }
        match state.arrival {
            Some(arrival) if arrival.identity != identity => {
                let error = LaunchGateError::IdentityMismatch {
                    rank,
                    expected: arrival.identity,
                    actual: identity,
                };
                return Err(self
                    .fail_generation(&mut state, rank, arrival.identity, error)
                    .into());
            }
            Some(arrival) if arrival.shape != shape => {
                let error = LaunchGateError::ShapeMismatch {
                    expected: arrival.shape,
                    actual: shape,
                    generation: state.generation,
                };
                return Err(self
                    .fail_generation(&mut state, rank, arrival.identity, error)
                    .into());
            }
            Some(_) => {}
            None => {
                state.arrival = Some(Arrival { identity, shape });
            }
        }
        let generation = state.generation;
        state.peer_arrived |= peer;
        state.waiting += 1;
        if state.waiting >= self.degree {
            return Ok(self.release_generation_locked(state, rank, entered));
        }
        if !timeout.is_zero() && !self.spin.is_zero() {
            drop(state);
            if let Some(released_peer) = self.spin_for_release(rank, generation, entered, timeout) {
                return Ok(released_peer);
            }
            state = self
                .state
                .lock()
                .map_err(|_| anyhow::anyhow!("launch gate mutex poisoned"))?;
            self.seal_or_sync_fast(&mut state, Some(generation));
        }
        self.wait_parked_loop(state, entered, rank, identity, generation, timeout)
    }

    fn vote_slow_after_counted(
        &self,
        entered: Instant,
        rank: usize,
        identity: LaunchIdentity,
        generation: u64,
        timeout: Duration,
    ) -> anyhow::Result<bool> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| anyhow::anyhow!("launch gate mutex poisoned"))?;
        self.seal_or_sync_fast(&mut state, Some(generation));
        if state.aborted.is_none()
            && state.failed.is_none()
            && state.generation == generation
            && state.waiting >= self.degree
        {
            return Ok(self.release_generation_locked(state, rank, entered));
        }
        self.wait_parked_loop(state, entered, rank, identity, generation, timeout)
    }

    fn wait_parked_loop(
        &self,
        mut state: std::sync::MutexGuard<'_, GateState>,
        entered: Instant,
        rank: usize,
        identity: LaunchIdentity,
        generation: u64,
        timeout: Duration,
    ) -> anyhow::Result<bool> {
        let deadline = entered + timeout;
        loop {
            if let Some(error) = state.aborted.clone() {
                if state.generation == generation {
                    leave_waiting(&mut state);
                }
                return Err(error.into());
            }
            if state.generation != generation {
                let now = Instant::now();
                let released = state.released_at.unwrap_or(now);
                let released_peer = state.released_peer;
                drop(state);
                self.split_ns[rank].wait.store(
                    nanos(released.saturating_duration_since(entered)),
                    Ordering::Relaxed,
                );
                self.split_ns[rank].wake.store(
                    nanos(now.saturating_duration_since(released)),
                    Ordering::Relaxed,
                );
                return Ok(released_peer);
            }
            if state.failed.is_some() {
                // A peer failed this generation while this rank waited at it.
                leave_waiting(&mut state);
                if let Some(error) = self.take_failed(&mut state, rank, identity) {
                    return Err(error.into());
                }
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(self
                    .poison_timeout(&mut state, rank, identity, timeout, true)
                    .into());
            }
            #[cfg(test)]
            crate::wait_observer::parking();
            state.parked_waiters += 1;
            self.note_park(rank);
            state = self
                .cv
                .wait_timeout(state, deadline - now)
                .map_err(|_| anyhow::anyhow!("launch gate mutex poisoned"))?
                .0;
            state.parked_waiters -= 1;
        }
    }

    /// Fail the current generation with a barrier disagreement. Called with
    /// the state lock held: the disagreeing arrival never enters the barrier,
    /// and every already-waiting rank wakes with the same typed error. A
    /// wave-scoped error opens a failed generation that `rank` has already
    /// taken; any other poisons the gate.
    fn fail_generation(
        &self,
        state: &mut GateState,
        rank: usize,
        at: LaunchIdentity,
        error: LaunchGateError,
    ) -> LaunchGateError {
        if error.wave_scoped() {
            let mut consumed = vec![false; self.degree];
            consumed[rank] = true;
            state.failed = Some(FailedGeneration {
                error: error.clone(),
                at,
                consumed,
            });
        } else if state.aborted.is_none() {
            state.aborted = Some(error.clone());
        }
        self.publish_fast(state, true);
        self.cv.notify_all();
        error
    }

    /// Take the open failed generation's entry for `rank`, or `None` when no
    /// generation failed. Called with the state lock held. A rank whose entry
    /// names a different wave or ordinal than the failed one made different
    /// entries than its peers, so the gate is poisoned; otherwise the rank
    /// returns the generation's error and, once every rank has taken it, the
    /// generation is skipped.
    fn take_failed(
        &self,
        state: &mut GateState,
        rank: usize,
        identity: LaunchIdentity,
    ) -> Option<LaunchGateError> {
        let failed = state.failed.as_mut()?;
        if identity.generation != failed.at.generation || identity.ordinal != failed.at.ordinal {
            let error = LaunchGateError::IdentityMismatch {
                rank,
                expected: failed.at,
                actual: identity,
            };
            if state.aborted.is_none() {
                state.aborted = Some(error.clone());
            }
            self.publish_fast(state, true);
            self.cv.notify_all();
            return Some(error);
        }
        failed.consumed[rank] = true;
        let error = failed.error.clone();
        let skipped = if failed.consumed.iter().all(|taken| *taken) {
            skip_generation(state);
            self.fast.banks[(state.generation & 1) as usize].reset();
            true
        } else {
            false
        };
        self.publish_fast(state, !skipped || state.parked_waiters > 0);
        self.cv.notify_all();
        Some(error)
    }

    /// Record a timeout as the gate's abort cause and return the matching
    /// error. Called with the state lock held: the waiter that timed out leaves
    /// the barrier (when `counted` says it entered it) and every later (and
    /// current) waiter fails, so the missing arrivals can never be replaced by
    /// a lone rank.
    fn poison_timeout(
        &self,
        state: &mut GateState,
        rank: usize,
        identity: LaunchIdentity,
        timeout: Duration,
        counted: bool,
    ) -> LaunchGateError {
        let error = LaunchGateError::TimedOut {
            waiting: state.waiting,
            degree: self.degree,
            timeout,
            rank,
            at: identity,
            states: self.snapshot_last_entered(),
        };
        if counted {
            leave_waiting(state);
        }
        if state.aborted.is_none() {
            state.aborted = Some(error.clone());
        }
        self.publish_fast(state, true);
        self.cv.notify_all();
        // The per-rank state is the payload of a gate timeout: the ranks that
        // never arrived are blocked somewhere else (a collective whose peer
        // launch this rank skipped), and their last entered launch is the only
        // witness left. Emit it once, at the instant it fires, through the
        // process-wide serving log.
        ember_core::log::line(
            ember_core::log::Stream::Err,
            format_args!("[  warn  ] Launch gate.  {error}"),
        );
        error
    }

    /// The number of generations the gate has closed, released or skipped.
    /// A world-state digest compares it across ranks and runs.
    pub fn generation(&self) -> u64 {
        if self.state.is_poisoned() {
            return 0;
        }
        self.fast.word.load(Ordering::Acquire) >> GATE_GEN_SHIFT
    }

    /// Each rank's last entered launch, kept across generations. A stall
    /// report names where every rank of the world is parked. A poisoned lock
    /// reports no entries.
    pub fn last_entered(&self) -> Vec<Option<LaunchIdentity>> {
        if self.state.is_poisoned() {
            return vec![None; self.degree];
        }
        self.rank_at.iter().map(PaddedRankAt::load).collect()
    }

    /// Whether a failed generation is still waiting for a rank to take it.
    pub fn failure_open(&self) -> bool {
        self.state
            .lock()
            .map(|state| state.failed.is_some() && state.aborted.is_none())
            .unwrap_or(true)
    }

    /// Fail every current and future wait.
    pub fn abort(&self, reason: impl Into<String>) {
        if let Ok(mut state) = self.state.lock() {
            self.seal_or_sync_fast(&mut state, None);
            state
                .aborted
                .get_or_insert_with(|| LaunchGateError::Aborted(reason.into()));
            self.publish_fast(&state, true);
            self.cv.notify_all();
        }
    }

    pub fn is_aborted(&self) -> bool {
        self.state.is_poisoned()
            || (self.fast.word.load(Ordering::Acquire) & GATE_FLAG_ABORTED) != 0
    }
}

fn nanos(span: Duration) -> u64 {
    u64::try_from(span.as_nanos()).unwrap_or(u64::MAX)
}

/// Take one waiter out of the barrier. Every return path that incremented
/// `state.waiting` without releasing the generation must call this, so a
/// timeout or an abort never leaves a phantom arrival behind.
fn leave_waiting(state: &mut GateState) {
    state.waiting = state.waiting.saturating_sub(1);
}

/// Close a failed generation every rank has taken: the next arrival opens a
/// fresh barrier, exactly as after a released generation.
fn skip_generation(state: &mut GateState) {
    state.failed = None;
    state.waiting = 0;
    state.generation += 1;
    state.arrival = None;
    state.peer_arrived = false;
}

#[cfg(test)]
mod launch_gate_tests {
    use super::{BatchFingerprint, LaunchGate, LaunchGateError, LaunchIdentity, SpinBudget};
    use crate::wait_observer::spawn_parked;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    /// One rank's gate entry. `ordinal` is that rank's lifetime count of
    /// entries, so two ranks that made the same entries carry the same
    /// identity.
    fn id(ordinal: u64, graph: &str) -> LaunchIdentity {
        LaunchIdentity::new(0, ordinal, graph)
    }

    const GENEROUS: Duration = Duration::from_secs(5);

    fn typed(error: anyhow::Error) -> LaunchGateError {
        error
            .downcast::<LaunchGateError>()
            .expect("a gate failure is a typed gate error")
    }

    /// A late peer inside an explicit spin budget never parks the early rank;
    /// with a zero budget the early rank parks at once. The budget is a
    /// constructor argument, so neither test reads the process environment.
    #[test]
    fn a_spin_budget_decides_whether_an_early_rank_parks() {
        let shape = BatchFingerprint::unshaped();
        let long = SpinBudget::from_us(25, 30_000_000);
        let gate = LaunchGate::with_spin(2, GENEROUS, GENEROUS, None, long);
        std::thread::scope(|s| {
            let early = s.spawn(|| gate.wait(0, id(1, "decode"), shape));
            std::thread::sleep(Duration::from_millis(2));
            gate.wait(1, id(1, "decode"), shape).unwrap();
            early.join().unwrap().unwrap();
        });
        assert_eq!((gate.parks(0), gate.parks(1)), (0, 0));

        let zero = SpinBudget::from_us(25, 0);
        let gate = LaunchGate::with_spin(2, GENEROUS, GENEROUS, None, zero);
        let early = {
            let gate = Arc::clone(&gate);
            spawn_parked(move || gate.wait(0, id(1, "decode"), shape))
        };
        gate.wait(1, id(1, "decode"), shape).unwrap();
        early.join().unwrap().unwrap();
        // At least one park: a spurious futex wake re-parks and counts again.
        assert!(gate.parks(0) >= 1, "the early rank parked");
        assert_eq!(gate.parks(1), 0, "the last arrival never parks");
        assert_eq!(gate.parks(7), 0, "an out-of-range rank reads 0");
    }

    #[test]
    fn cooperative_vote_parks_and_wakes_on_peer_arrival() {
        let shape = BatchFingerprint::unshaped();
        let gate =
            LaunchGate::with_spin(2, GENEROUS, GENEROUS, None, SpinBudget::from_us(0, 2_000));
        let early = {
            let gate = Arc::clone(&gate);
            spawn_parked(move || gate.wait(0, id(1, "decode"), shape))
        };
        gate.wait(1, id(1, "decode"), shape).unwrap();
        early.join().unwrap().unwrap();
        assert!(gate.parks(0) >= 1);
        assert_eq!(gate.parks(1), 0);
        assert!(gate.last_wait_ns(0).0 >= 2_000_000);
    }

    #[test]
    fn cooperative_copy_parks_and_wakes_on_peer_arrival() {
        let budget = SpinBudget::from_us(0, 2_000);
        let gate = LaunchGate::with_spin(2, GENEROUS, GENEROUS, None, budget);
        for submitted in [false, true] {
            let before = gate.parks(0);
            let (tx, rx) = std::sync::mpsc::channel();
            let early = {
                let gate = Arc::clone(&gate);
                spawn_parked(move || {
                    tx.send(std::time::Instant::now()).unwrap();
                    gate.copy_barrier(0, id(1, "decode"), submitted)
                })
            };
            // The worker has reached the condvar, not merely entered the gate.
            let elapsed = rx.recv().unwrap().elapsed();
            gate.copy_barrier(1, id(1, "decode"), submitted).unwrap();
            early.join().unwrap().unwrap();
            assert!(elapsed >= budget.total);
            assert!(gate.parks(0) > before);
            assert_eq!(gate.parks(1), 0);
        }
    }

    #[test]
    fn asymmetric_peer_epoch_orders_both_device_boundaries() {
        let gate = LaunchGate::new(2, GENEROUS);
        let copies_done = AtomicUsize::new(0);
        let graphs_done = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for rank in 0..2 {
                let (gate, copies, graphs) = (&gate, &copies_done, &graphs_done);
                scope.spawn(move || {
                    gate.launch(
                        rank,
                        id(1, "prefill"),
                        BatchFingerprint::unshaped(),
                        rank == 1,
                        || {
                            copies.fetch_add(1, Ordering::SeqCst);
                            Ok(())
                        },
                        || {
                            assert_eq!(copies.load(Ordering::SeqCst), 2);
                            Ok(())
                        },
                        || {
                            graphs.fetch_add(1, Ordering::SeqCst);
                            Ok(())
                        },
                    )
                    .unwrap();
                    assert_eq!(graphs.load(Ordering::SeqCst), 2);
                    gate.launch(
                        rank,
                        id(2, "decode"),
                        BatchFingerprint::unshaped(),
                        false,
                        || panic!("local graph drained copies"),
                        || Ok(()),
                        || panic!("local graph lost asynchronous launch"),
                    )
                    .unwrap();
                });
            }
        });
        assert_eq!(gate.generation(), 2);
    }

    #[test]
    fn failed_copy_fence_wakes_peers_without_submitting() {
        let gate = LaunchGate::new(2, GENEROUS);
        std::thread::scope(|scope| {
            for rank in 0..2 {
                let gate = &gate;
                scope.spawn(move || {
                    let result: anyhow::Result<()> = gate.launch(
                        rank,
                        id(1, "prefill"),
                        BatchFingerprint::unshaped(),
                        rank == 0,
                        || {
                            anyhow::ensure!(rank != 1, "DMA fence failed");
                            Ok(())
                        },
                        || panic!("submitted despite sibling's failed DMA fence"),
                        || panic!("waited on an unsubmitted graph"),
                    );
                    assert!(result.is_err());
                });
            }
        });
        assert!(gate.copy_faulted());
        assert!(gate.is_aborted());
    }

    #[test]
    fn protected_rendezvous_reports_if_a_graph_was_submitted() {
        let device_bound = Duration::from_millis(1);
        for submitted in [false, true] {
            let gate = LaunchGate::with_copy_policy(2, GENEROUS, device_bound, None);
            let at = id(1, "prefill");
            let error = typed(gate.copy_barrier(0, at, submitted).unwrap_err());
            match error {
                LaunchGateError::TimedOut {
                    timeout, waiting, ..
                } => {
                    assert!(!submitted);
                    assert_eq!((timeout, waiting), (device_bound, 1));
                }
                LaunchGateError::Aborted(reason) => {
                    assert!(submitted && reason.contains("unproven device completion"));
                }
                other => panic!("unexpected fence disposition: {other}"),
            }
        }
    }

    #[test]
    fn mailbox_dma_requires_a_complete_negative_census() {
        let gate = LaunchGate::new(2, GENEROUS);
        gate.note_copy_graph(0, "local", false);
        assert!(gate.mailbox_needs_sm("local"));
        gate.note_copy_graph(1, "local", false);
        assert!(!gate.mailbox_needs_sm("local"));
        gate.note_copy_graph(1, "peer", true);
        gate.note_copy_graph(1, "peer", false);
        gate.note_copy_graph(0, "peer", false);
        assert!(gate.mailbox_needs_sm("peer"));
    }

    #[test]
    fn note_copy_graph_ignores_out_of_range_rank() {
        let gate = LaunchGate::new(2, GENEROUS);
        let version = gate.copy_catalog_version();
        gate.note_copy_graph(2, "ghost", true);
        gate.note_copy_graph(usize::MAX, "ghost", false);
        assert_eq!(gate.copy_catalog_version(), version);
        gate.note_copy_graph(0, "ok", false);
        gate.note_copy_graph(1, "ok", false);
        assert!(!gate.mailbox_needs_sm("ok"));
    }

    #[test]
    fn a_generation_releases_only_when_every_rank_arrives() {
        let gate = LaunchGate::new(2, GENEROUS);
        let arrived = Arc::new(AtomicUsize::new(0));
        let first = {
            let gate = Arc::clone(&gate);
            let arrived = Arc::clone(&arrived);
            spawn_parked(move || {
                gate.wait(1, id(1, "decode1"), BatchFingerprint::unshaped())
                    .unwrap();
                arrived.fetch_add(1, Ordering::SeqCst);
            })
        };
        // One rank alone must not pass the gate; the second arrival releases both.
        assert_eq!(arrived.load(Ordering::SeqCst), 0);
        gate.wait(0, id(1, "decode1"), BatchFingerprint::unshaped())
            .unwrap();
        first.join().unwrap();
        assert_eq!(arrived.load(Ordering::SeqCst), 1);
        // The gate is reusable for the next launch generation: a second pair
        // arrives and both sides return. The ordinal keeps counting.
        let second = {
            let gate = Arc::clone(&gate);
            std::thread::spawn(move || {
                gate.wait(1, id(2, "decode1"), BatchFingerprint::unshaped())
                    .unwrap()
            })
        };
        gate.wait(0, id(2, "decode1"), BatchFingerprint::unshaped())
            .unwrap();
        second.join().unwrap();
    }

    #[test]
    fn an_abort_wakes_a_waiting_rank_with_an_error() {
        let gate = LaunchGate::new(2, GENEROUS);
        let waiting = {
            let gate = Arc::clone(&gate);
            spawn_parked(move || {
                gate.wait(1, id(1, "decode1"), BatchFingerprint::unshaped())
                    .unwrap_err()
                    .to_string()
            })
        };
        gate.abort("rank 1 failed its launch");
        let error = waiting.join().unwrap();
        assert!(error.contains("rank 1 failed"), "{error}");
        assert!(gate.is_aborted());
    }

    #[test]
    fn a_wait_that_never_fills_times_out_instead_of_hanging() {
        let gate = LaunchGate::new(2, GENEROUS);
        let error = gate
            .wait_within(
                0,
                id(1, "decode1"),
                BatchFingerprint::unshaped(),
                Duration::from_millis(10),
            )
            .unwrap_err()
            .to_string();
        assert!(error.contains("timed out"), "{error}");
        // The timeout is not a silent release: it poisons the gate.
        assert!(gate.is_aborted(), "a timed-out barrier must stay closed");
    }

    /// Review 2298 finding 1: a timed-out waiter used to stay counted, so one
    /// later arrival completed a barrier whose peers never came. The gate must
    /// refuse both the timeout and every later wait.
    #[test]
    fn one_timed_out_waiter_cannot_release_a_later_single_wait() {
        let gate = LaunchGate::new(2, GENEROUS);
        let error = gate
            .wait_within(
                0,
                id(1, "decode1"),
                BatchFingerprint::unshaped(),
                Duration::from_millis(10),
            )
            .unwrap_err()
            .to_string();
        assert!(error.contains("timed out"), "{error}");
        // Under the leak this second wait saw `waiting == 2`, advanced the
        // generation and returned Ok with no peer at the barrier.
        let later = gate
            .wait_within(
                0,
                id(2, "decode1"),
                BatchFingerprint::unshaped(),
                Duration::from_millis(50),
            )
            .expect_err("a lone rank must not complete a timed-out barrier");
        assert!(
            later.to_string().contains("timed out"),
            "the poisoning must be named: {later}"
        );
        assert!(gate.is_aborted());
    }

    /// The degree-4 form of the same leak: three timed-out waiters used to leave
    /// `waiting == 3`, so one late rank released itself and enqueued a graph
    /// against a world that never reached the barrier. A single timed-out
    /// waiter must also close the gate for every later wait.
    #[test]
    fn a_partially_filled_four_rank_barrier_cannot_be_completed_by_a_late_rank() {
        let gate = LaunchGate::new(4, GENEROUS);
        for ordinal in 1..=3 {
            let error = gate
                .wait_within(
                    0,
                    id(ordinal, "decode1"),
                    BatchFingerprint::unshaped(),
                    Duration::from_millis(10),
                )
                .unwrap_err()
                .to_string();
            assert!(error.contains("timed out"), "{error}");
        }
        let later = gate
            .wait_within(
                0,
                id(4, "decode1"),
                BatchFingerprint::unshaped(),
                Duration::from_millis(50),
            )
            .expect_err("a late rank must not complete three timed-out waits");
        assert!(
            later.to_string().contains("timed out"),
            "the poisoning must be named: {later}"
        );
        assert!(gate.is_aborted());

        // And the plain single-waiter case at degree 4: one timeout is enough
        // to refuse the next wait instead of letting it sit for 600 s.
        let gate = LaunchGate::new(4, GENEROUS);
        gate.wait_within(
            0,
            id(1, "decode1"),
            BatchFingerprint::unshaped(),
            Duration::from_millis(10),
        )
        .unwrap_err();
        gate.wait_within(
            0,
            id(2, "decode1"),
            BatchFingerprint::unshaped(),
            Duration::from_millis(10),
        )
        .expect_err("a single timeout already poisoned the gate");
    }

    /// A 32-lane plan and a 31-lane plan must not release the same launch
    /// generation. The first arrival parks; the second fails the generation
    /// with a typed `ShapeMismatch`, and neither rank waits out the deadline.
    /// The failure is wave-scoped: once both ranks took it the gate opens the
    /// next generation instead of staying poisoned.
    #[test]
    fn a_32_lane_shape_and_a_31_lane_shape_fail_typed_and_fast() {
        let gate = LaunchGate::new(2, GENEROUS);
        let waiting = {
            let gate = Arc::clone(&gate);
            spawn_parked(move || {
                gate.wait(0, id(1, "decode32"), BatchFingerprint::new(32, &[32]))
                    .unwrap_err()
            })
        };
        let error = gate
            .wait_within(
                1,
                id(1, "decode32"),
                BatchFingerprint::new(31, &[16, 8, 4, 2, 1]),
                Duration::ZERO, // A mismatch wins even over an expired deadline.
            )
            .expect_err("a different batch shape must not release the gate");
        let mismatch = typed(error);
        assert!(
            matches!(mismatch, LaunchGateError::ShapeMismatch { .. }),
            "{mismatch:?}"
        );

        let waiting = typed(waiting.join().unwrap());
        assert!(
            matches!(waiting, LaunchGateError::ShapeMismatch { .. }),
            "{waiting:?}"
        );
        assert_eq!(mismatch, waiting, "both ranks must report the same error");
        assert!(!gate.is_aborted(), "a shape mismatch fails only its wave");
        assert!(!gate.failure_open(), "both ranks took the failed entry");
        assert_eq!(gate.generation(), 1, "the failed generation is skipped");
        let next = BatchFingerprint::new(32, &[32]);
        let peer = {
            let gate = Arc::clone(&gate);
            std::thread::spawn(move || gate.wait(0, id(2, "decode32"), next))
        };
        gate.wait(1, id(2, "decode32"), next)
            .expect("the next generation releases");
        peer.join().unwrap().unwrap();
    }

    fn at(wave: u64, ordinal: u64, graph: &str) -> LaunchIdentity {
        LaunchIdentity::new(wave, ordinal, graph)
    }

    /// Rank 0 parks at wave 7's entry 3 and rank 1 arrives there with another
    /// graph: the generation fails at once for both while rank 2 is still
    /// elsewhere. Returns the gate with the failed generation open.
    fn three_ranks_with_an_open_failure() -> (Arc<LaunchGate>, LaunchGateError) {
        let gate = LaunchGate::new(3, GENEROUS);
        let one_lane = BatchFingerprint::new(1, &[1]);
        let parked = {
            let gate = Arc::clone(&gate);
            spawn_parked(move || gate.wait(0, at(7, 3, "decode1"), one_lane))
        };
        let error = typed(
            gate.wait(1, at(7, 3, "snapshot1"), one_lane)
                .expect_err("two graphs at one barrier must not release it"),
        );
        assert!(error.wave_scoped(), "{error:?}");
        assert_eq!(typed(parked.join().unwrap().unwrap_err()), error);
        assert!(gate.failure_open());
        assert!(!gate.is_aborted());
        (gate, error)
    }

    /// The rank that was not at the barrier when the generation failed takes
    /// the same entry later and returns the same error, so every rank fails
    /// the same wave; that last take skips the generation and the next wave
    /// releases at a fresh barrier with every ordinal still aligned.
    #[test]
    fn a_late_rank_takes_the_failed_entry_and_the_next_wave_releases() {
        let (gate, error) = three_ranks_with_an_open_failure();
        let one_lane = BatchFingerprint::new(1, &[1]);
        let late = typed(
            gate.wait(2, at(7, 3, "decode1"), one_lane)
                .expect_err("the failed generation fails every rank"),
        );
        assert_eq!(late, error, "every rank reports the same failure");
        assert!(!gate.failure_open());
        assert!(!gate.is_aborted());
        assert_eq!(gate.generation(), 1);
        let peers: Vec<_> = (1..3)
            .map(|rank| {
                let gate = Arc::clone(&gate);
                std::thread::spawn(move || gate.wait(rank, at(8, 4, "decode1"), one_lane))
            })
            .collect();
        gate.wait(0, at(8, 4, "decode1"), one_lane)
            .expect("the next wave releases");
        for peer in peers {
            peer.join().unwrap().unwrap();
        }
        assert_eq!(gate.generation(), 2);
    }

    /// A rank that took the failed entry and reaches its next entry before a
    /// peer took the failed one must not open the next generation: that peer's
    /// arrival would otherwise land in the new barrier with the old entry.
    #[test]
    fn a_rank_that_comes_back_early_waits_for_the_failed_generation_to_close() {
        let (gate, _) = three_ranks_with_an_open_failure();
        let one_lane = BatchFingerprint::new(1, &[1]);
        let released = Arc::new(AtomicUsize::new(0));
        let early = {
            let gate = Arc::clone(&gate);
            let released = Arc::clone(&released);
            spawn_parked(move || {
                let result = gate.wait(0, at(8, 4, "decode1"), one_lane);
                released.fetch_add(1, Ordering::SeqCst);
                result
            })
        };
        assert_eq!(released.load(Ordering::SeqCst), 0);
        assert_eq!(gate.generation(), 0, "the early rank opened nothing");
        gate.wait(2, at(7, 3, "decode1"), one_lane).unwrap_err();
        let second = {
            let gate = Arc::clone(&gate);
            std::thread::spawn(move || gate.wait(1, at(8, 4, "decode1"), one_lane))
        };
        gate.wait(2, at(8, 4, "decode1"), one_lane)
            .expect("the next wave releases all three ranks");
        second.join().unwrap().unwrap();
        early.join().unwrap().unwrap();
        assert_eq!(gate.generation(), 2);
    }

    /// A rank that reaches the failed generation with a different ordinal made
    /// a different number of entries than its peers: that is a desync, not a
    /// failed wave, so it poisons the gate and wakes the early rank too.
    #[test]
    fn a_late_rank_at_another_ordinal_poisons_the_gate() {
        let (gate, _) = three_ranks_with_an_open_failure();
        let one_lane = BatchFingerprint::new(1, &[1]);
        let early = {
            let gate = Arc::clone(&gate);
            spawn_parked(move || gate.wait(0, at(8, 4, "decode1"), one_lane))
        };
        let desync = typed(
            gate.wait(2, at(7, 4, "decode1"), one_lane)
                .expect_err("a skipped entry is never a released barrier"),
        );
        assert!(
            matches!(desync, LaunchGateError::IdentityMismatch { rank: 2, .. }),
            "{desync:?}"
        );
        assert!(gate.is_aborted());
        assert_eq!(typed(early.join().unwrap().unwrap_err()), desync);
    }

    /// An early rank whose peers never take the failed entry times out like
    /// any barrier and poisons the gate.
    #[test]
    fn an_early_rank_whose_peer_never_comes_times_out() {
        let (gate, _) = three_ranks_with_an_open_failure();
        let one_lane = BatchFingerprint::new(1, &[1]);
        let error = typed(
            gate.wait_within(0, at(8, 4, "decode1"), one_lane, Duration::from_millis(20))
                .unwrap_err(),
        );
        assert!(
            matches!(error, LaunchGateError::TimedOut { .. }),
            "{error:?}"
        );
        assert!(gate.is_aborted());
    }

    /// An abort ends an open failed generation for every rank.
    #[test]
    fn an_abort_wins_over_an_open_failed_generation() {
        let (gate, _) = three_ranks_with_an_open_failure();
        let one_lane = BatchFingerprint::new(1, &[1]);
        let early = {
            let gate = Arc::clone(&gate);
            spawn_parked(move || gate.wait(0, at(8, 4, "decode1"), one_lane))
        };
        gate.abort("rank 2 failed its launch");
        assert!(matches!(
            typed(early.join().unwrap().unwrap_err()),
            LaunchGateError::Aborted(_)
        ));
        assert!(matches!(
            typed(gate.wait(2, at(7, 3, "decode1"), one_lane).unwrap_err()),
            LaunchGateError::Aborted(_)
        ));
    }

    /// A terminal abort cannot leave a failed generation open for a rank to
    /// take: no later wait can take it because the gate returns `Aborted` first.
    #[test]
    fn an_abort_closes_the_open_failed_generation() {
        let (gate, _) = three_ranks_with_an_open_failure();
        assert!(gate.failure_open());
        gate.abort("rank 2 failed its launch");
        assert!(gate.is_aborted());
        assert!(
            !gate.failure_open(),
            "a terminal abort cannot still be waiting for a rank to take the failed entry"
        );
    }

    /// Only a disagreement at one shared entry is wave-scoped.
    #[test]
    fn only_a_same_entry_disagreement_is_wave_scoped() {
        let mismatch = |expected, actual| LaunchGateError::IdentityMismatch {
            rank: 1,
            expected,
            actual,
        };
        assert!(mismatch(at(7, 3, "decode1"), at(7, 3, "snapshot1")).wave_scoped());
        assert!(!mismatch(at(7, 3, "decode1"), at(7, 4, "decode1")).wave_scoped());
        assert!(!mismatch(at(7, 3, "decode1"), at(8, 3, "decode1")).wave_scoped());
        assert!(LaunchGateError::ShapeMismatch {
            expected: BatchFingerprint::new(32, &[32]),
            actual: BatchFingerprint::new(31, &[31]),
            generation: 0,
        }
        .wave_scoped());
        assert!(!LaunchGateError::Aborted("x".into()).wave_scoped());
    }

    /// The interleaving behind the two wedged boots on `#360`: after
    /// `--session-cache on` the maintenance snapshot is a per-lane, per-step
    /// gated launch whose admission depends on rank-local state. One rank
    /// launches it, its peers do not, so its next entry is one ordinal ahead.
    /// The old arrival counter released the four ranks anyway (pairing rank 3's
    /// `snapshot1` with its peers' `decode1`) and then parked the world; the
    /// identity check refuses the barrier at once and names both launches.
    #[test]
    fn a_skipped_maintenance_launch_fails_typed_at_the_next_barrier() {
        let gate = LaunchGate::new(4, GENEROUS);
        let one_lane = BatchFingerprint::new(1, &[1]);
        let peers: Vec<_> = (0..3)
            .map(|rank| {
                let gate = Arc::clone(&gate);
                spawn_parked(move || gate.wait(rank, id(42, "decode1"), one_lane))
            })
            .collect();
        let error = gate
            .wait_within(3, id(43, "snapshot1"), one_lane, Duration::ZERO)
            .expect_err("two different launches must not release one barrier");
        let mismatch = typed(error);
        let LaunchGateError::IdentityMismatch {
            rank,
            expected,
            actual,
        } = &mismatch
        else {
            panic!("expected an identity mismatch, got {mismatch:?}");
        };
        assert_eq!(*rank, 3);
        assert_eq!(expected.graph(), "decode1");
        assert_eq!(actual.graph(), "snapshot1");
        let text = mismatch.to_string();
        assert!(text.contains("'decode1'"), "{text}");
        assert!(text.contains("'snapshot1'"), "{text}");
        assert!(text.contains("rank 3"), "{text}");
        // Every already-waiting rank wakes with the same typed error, so the
        // three peers answer their failed wave at once instead of timing out.
        for peer in peers {
            assert_eq!(typed(peer.join().unwrap().unwrap_err()), mismatch);
        }
        assert!(gate.is_aborted());
    }

    /// A timeout prints where each rank is: the waiting rank's launch and every
    /// silent rank's last entered launch. That is the only witness left when
    /// the missing ranks are blocked in a collective rather than in the gate.
    #[test]
    fn a_timeout_names_where_every_rank_is() {
        let gate = LaunchGate::new(4, Duration::from_secs(5));
        let one_lane = BatchFingerprint::new(1, &[1]);
        let peers: Vec<_> = (1..4)
            .map(|rank| {
                let gate = Arc::clone(&gate);
                std::thread::spawn(move || gate.wait(rank, id(40, "decode1"), one_lane))
            })
            .collect();
        gate.wait(0, id(40, "decode1"), one_lane).unwrap();
        for peer in peers {
            peer.join().unwrap().unwrap();
        }
        // Rank 1 waits alone for a launch its peers never make.
        let error = gate
            .wait_within(1, id(41, "decode1"), one_lane, Duration::from_millis(20))
            .unwrap_err();
        let timed = typed(error);
        let text = timed.to_string();
        assert!(
            text.contains("only 1 of 4 ranks reached the launch barrier"),
            "{text}"
        );
        assert!(
            text.contains("rank 1 waiting at wave 0 entry 41 'decode1'"),
            "{text}"
        );
        for rank in 0..4 {
            assert!(text.contains(&format!("rank {rank} at ")), "{text}");
        }
        assert!(text.contains("(waiting)"), "{text}");
    }

    /// The deadline is a constructor setting, so a serving boot can use tens of
    /// seconds instead of the old hard-coded 600.
    #[test]
    fn the_configured_timeout_is_the_default_deadline() {
        let gate = LaunchGate::new(2, Duration::from_millis(20));
        assert_eq!(gate.timeout(), Duration::from_millis(20));
        let error = gate
            .wait(0, id(1, "decode1"), BatchFingerprint::unshaped())
            .unwrap_err();
        assert!(
            matches!(
                typed(error),
                LaunchGateError::TimedOut { timeout, .. } if timeout == Duration::from_millis(20)
            ),
            "the error must name the configured deadline"
        );
    }

    /// Same lane count, different grouping: the batch shape must differ, and
    /// the fingerprint is `Copy`.
    #[test]
    fn the_same_lanes_with_a_different_grouping_are_different_shapes() {
        let one_group = BatchFingerprint::new(31, &[31]);
        let five_groups = BatchFingerprint::new(31, &[16, 8, 4, 2, 1]);
        assert_ne!(one_group, five_groups);
        assert_eq!(five_groups, BatchFingerprint::new(31, &[16, 8, 4, 2, 1]));
        // Group order is part of the plan, not just the multiset of sizes.
        assert_ne!(five_groups, BatchFingerprint::new(31, &[1, 2, 4, 8, 16]));
        let copy = five_groups;
        assert_eq!(five_groups, copy);
    }

    /// Review 400 note (a): the fingerprint used to name only the lane count
    /// and group widths, so a lane-set change that preserved the count (one
    /// physical slot replaced by another) paired two ranks' different work.
    /// The slot set is now part of the shape, order-independent.
    #[test]
    fn the_fingerprint_names_the_physical_slots_of_a_wave() {
        let one_two = BatchFingerprint::new_with_slots(2, &[2], &[0, 1]);
        let same = BatchFingerprint::new_with_slots(2, &[2], &[1, 0]);
        let zero_two = BatchFingerprint::new_with_slots(2, &[2], &[0, 2]);
        assert_eq!(
            one_two, same,
            "the slot digest is a set, not the collection order"
        );
        assert_ne!(
            one_two, zero_two,
            "2 lanes over rows 0,1 is not 2 lanes over rows 0,2"
        );
        assert_ne!(
            one_two,
            BatchFingerprint::new(2, &[2]),
            "a slotless fingerprint is not a shaped wave"
        );
        assert!(one_two.to_string().contains("slots 2"));
    }

    /// Matching shaped arrivals release normally, and releasing a generation
    /// clears its recorded shape so the next generation may differ.
    #[test]
    fn matching_shaped_arrivals_release_and_reset_the_generation() {
        let gate = LaunchGate::new(2, GENEROUS);
        let shape = BatchFingerprint::new(31, &[16, 8, 4, 2, 1]);
        let peer = {
            let gate = Arc::clone(&gate);
            std::thread::spawn(move || gate.wait(1, id(1, "decode31"), shape))
        };
        gate.wait(0, id(1, "decode31"), shape)
            .expect("matching shapes release");
        peer.join().unwrap().unwrap();
        assert!(!gate.is_aborted());

        let next = BatchFingerprint::new(32, &[32]);
        let peer = {
            let gate = Arc::clone(&gate);
            std::thread::spawn(move || gate.wait(1, id(2, "decode32"), next))
        };
        gate.wait(0, id(2, "decode32"), next)
            .expect("a fresh generation accepts a fresh shape");
        peer.join().unwrap().unwrap();
    }

    /// A refused admission is a distinct shape from an admitted one and from
    /// the unshaped legacy path, and refusals of different lane counts differ.
    #[test]
    fn a_refused_shape_never_matches_an_admitted_or_unshaped_one() {
        assert_ne!(
            BatchFingerprint::refused(32),
            BatchFingerprint::new(32, &[32])
        );
        assert_ne!(
            BatchFingerprint::refused(31),
            BatchFingerprint::new(31, &[16, 8, 4, 2, 1])
        );
        assert_ne!(BatchFingerprint::refused(31), BatchFingerprint::refused(32));
        // Even a zero-lane refusal must not collapse onto the legacy unshaped
        // value, or a refused vote would match a plain `graph_launch` vote.
        assert_ne!(BatchFingerprint::refused(0), BatchFingerprint::unshaped());
        // The admitted zero-lane vote is its own shape too: an empty wave's
        // vote must not match a single-path launch that carries no batch.
        assert_ne!(BatchFingerprint::new(0, &[]), BatchFingerprint::unshaped());
    }

    /// The stall report reads where every rank last entered, across
    /// generations: a rank that went on to a later launch shows that launch,
    /// and its peer still shows the one they shared.
    #[test]
    fn last_entered_names_each_ranks_latest_launch() {
        let gate = LaunchGate::new(2, GENEROUS);
        assert_eq!(gate.last_entered(), vec![None, None]);
        let peer = {
            let gate = Arc::clone(&gate);
            std::thread::spawn(move || {
                gate.wait(1, id(1, "restore1"), BatchFingerprint::unshaped())
            })
        };
        gate.wait(0, id(1, "restore1"), BatchFingerprint::unshaped())
            .unwrap();
        peer.join().unwrap().unwrap();
        let _ = gate.wait_within(
            0,
            id(2, "terminal_prefill3072"),
            BatchFingerprint::unshaped(),
            Duration::from_millis(10),
        );
        assert_eq!(
            gate.last_entered(),
            vec![Some(id(2, "terminal_prefill3072")), Some(id(1, "restore1"))]
        );
    }

    /// Exercises the bounded atomic spin fast path, condvar fallback past
    /// the default spin budget on both `vote` and `copy_barrier`, padded wait
    /// split recording, and immediate wave-scoped recovery under active spin.
    #[test]
    fn four_rank_spin_and_parked_fallback_preserve_splits_and_recovery() {
        let spin = SpinBudget::from_us(200, 1_000);
        let gate = LaunchGate::with_spin(4, GENEROUS, Duration::from_secs(30), None, spin);
        let shape = BatchFingerprint::unshaped();
        // 1. Lockstep fast path across 500 mixed plain & peer-copy launches.
        std::thread::scope(|s| {
            for rank in 0..4usize {
                let g = Arc::clone(&gate);
                s.spawn(move || {
                    for ord in 1..=500u64 {
                        let peer = (ord % 5 == 0) && rank == 0;
                        g.launch(
                            rank,
                            LaunchIdentity::new(ord, ord, "decode_w32"),
                            shape,
                            peer,
                            || Ok(()),
                            || Ok(()),
                            || Ok(()),
                        )
                        .unwrap();
                    }
                });
            }
        });
        assert_eq!(gate.generation(), 500);

        // 2. Rank 0 must already be waiting when rank 3 starts its delay;
        //    spawn order alone does not order their arrivals at the vote.
        let at = LaunchIdentity::new(501, 501, "decode_w32");
        let early = {
            let g = Arc::clone(&gate);
            spawn_parked(move || g.launch(0, at, shape, true, || Ok(()), || Ok(()), || Ok(())))
        };
        std::thread::scope(|s| {
            for rank in 1..4usize {
                let g = Arc::clone(&gate);
                s.spawn(move || {
                    if rank == 3 {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    g.launch(
                        rank,
                        at,
                        shape,
                        false,
                        || {
                            if rank == 2 {
                                std::thread::sleep(Duration::from_millis(2));
                            }
                            Ok(())
                        },
                        || Ok(()),
                        || {
                            if rank == 1 {
                                std::thread::sleep(Duration::from_millis(2));
                            }
                            Ok(())
                        },
                    )
                    .unwrap();
                });
            }
        });
        early.join().unwrap().unwrap();
        assert_eq!(gate.generation(), 501);
        let (wait_ns, _) = gate.last_wait_ns(0);
        assert!(
            wait_ns >= 500_000,
            "expected >= 0.5 ms wait split on parked rank 0, got {wait_ns} ns"
        );

        // 3. Wave-scoped mismatch wakes spinning peers and recovers cleanly.
        std::thread::scope(|s| {
            for rank in 0..4usize {
                let g = Arc::clone(&gate);
                s.spawn(move || {
                    let graph = if rank == 3 {
                        "decode_w16"
                    } else {
                        "decode_w32"
                    };
                    let err = g
                        .wait(rank, LaunchIdentity::new(502, 502, graph), shape)
                        .expect_err("graph mismatch must fail wave");
                    assert!(typed(err).wave_scoped());
                    g.wait(rank, LaunchIdentity::new(503, 503, "decode_w32"), shape)
                        .expect("next wave releases cleanly");
                });
            }
        });
        assert_eq!(gate.generation(), 503);
        assert!(!gate.is_aborted());
    }

    #[test]
    fn mailbox_sm_cache_tracks_catalog_updates_and_gate_swaps() {
        let gate1 = LaunchGate::new(2, Duration::from_secs(1));
        let gate2 = LaunchGate::new(2, Duration::from_secs(1));
        let mut cache = super::MailboxSmCache::default();

        // Unknown graph defaults to needs_sm = true.
        assert!(cache.needs_sm(&gate1, "decode32"));
        assert_eq!(
            cache.needs_sm(&gate1, "decode32"),
            gate1.mailbox_needs_sm("decode32")
        );

        // Partial peer-free census still requires SM copy.
        gate1.note_copy_graph(0, "decode32", false);
        assert!(cache.needs_sm(&gate1, "decode32"));

        // Complete peer-free census flips to false and invalidates cache.
        gate1.note_copy_graph(1, "decode32", false);
        assert!(!cache.needs_sm(&gate1, "decode32"));
        assert!(!cache.needs_sm(&gate1, "decode32"));

        // Separate graph remains independent; switching graphs updates hot slot.
        assert!(cache.needs_sm(&gate1, "prefill512"));
        assert!(!cache.needs_sm(&gate1, "decode32"));

        // A later peer report on any rank flips back to true immediately.
        gate1.note_copy_graph(1, "decode32", true);
        assert!(cache.needs_sm(&gate1, "decode32"));

        // Swapping to a new gate with the same version cannot reuse gate1's entry.
        gate2.note_copy_graph(0, "decode32", false);
        gate2.note_copy_graph(1, "decode32", false);
        assert!(!cache.needs_sm(&gate2, "decode32"));
        assert!(cache.needs_sm(&gate1, "decode32"));
    }

    #[test]
    fn lockfree_two_bank_vote_handles_tp4_bursts_slow_escalations_mismatches_and_abort() {
        // This burst tests the no-park path. Let ranks yield until the vote
        // deadline: a shorter spin budget would legitimately park a rank
        // whenever the scheduler delays a peer beyond that budget.
        let burst_spin = SpinBudget {
            tight: Duration::from_micros(200),
            total: GENEROUS,
        };
        let gate = LaunchGate::with_spin(4, GENEROUS, GENEROUS, None, burst_spin);
        let shape_a = BatchFingerprint::new_with_slots(32, &[32], &[0, 1, 2, 3]);
        let shape_b = BatchFingerprint::new_with_slots(16, &[8, 8], &[0, 2]);

        // 1. 4,000 lockstep TP4 generations complete cleanly on the lock-free
        //    2-bank fast path with alternating shapes, graphs, and peer flags.
        std::thread::scope(|s| {
            for rank in 0..4usize {
                let g = Arc::clone(&gate);
                s.spawn(move || {
                    for ord in 1..=4_000u64 {
                        let shape = if (ord & 1) == 0 { shape_a } else { shape_b };
                        let graph = if (ord & 1) == 0 {
                            "decode_w32"
                        } else {
                            "decode_w16"
                        };
                        let peer = (ord % 7 == 0) && rank == (ord as usize % 4);
                        let saw_peer = g
                            .vote(
                                rank,
                                LaunchIdentity::new(ord, ord, graph),
                                shape,
                                GENEROUS,
                                peer,
                            )
                            .unwrap();
                        assert_eq!(saw_peer, ord % 7 == 0, "ord={ord} rank={rank}");
                    }
                });
            }
        });
        assert_eq!(gate.generation(), 4_000);
        let expected_last = Some(LaunchIdentity::new(4_000, 4_000, "decode_w32"));
        assert_eq!(gate.last_entered(), vec![expected_last; 4]);
        // All matching votes completed without parking.
        assert_eq!(
            gate.parks(0) + gate.parks(1) + gate.parks(2) + gate.parks(3),
            0
        );

        // 2. Tiny spin budget (1 µs) hammers concurrent fast-bank commits,
        //    `seal_or_sync_fast` escalations (`GATE_FLAG_SLOW` vs
        //    `GATE_FLAG_RELEASING`), condvar parks, and recovery back to fast
        //    mode across 500 4-rank generations.
        let race_gate =
            LaunchGate::with_spin(4, GENEROUS, GENEROUS, None, SpinBudget::from_us(1, 1));
        std::thread::scope(|s| {
            for rank in 0..4usize {
                let g = Arc::clone(&race_gate);
                s.spawn(move || {
                    for ord in 1..=500u64 {
                        if ord % 13 == rank as u64 {
                            std::thread::yield_now();
                        }
                        let peer = (ord % 5 == 0) && rank == 0;
                        let saw_peer = g
                            .vote(
                                rank,
                                LaunchIdentity::new(ord, ord, "decode_w32"),
                                shape_a,
                                GENEROUS,
                                peer,
                            )
                            .unwrap();
                        assert_eq!(saw_peer, ord % 5 == 0);
                    }
                });
            }
        });
        assert_eq!(race_gate.generation(), 500);
        assert!(!race_gate.is_aborted());

        // 3. Wave-scoped shape mismatch escalated from fast bank recovers into
        //    fast mode on the very next generation.
        std::thread::scope(|s| {
            for rank in 0..4usize {
                let g = Arc::clone(&gate);
                s.spawn(move || {
                    let shape = if rank == 2 { shape_b } else { shape_a };
                    let err = g
                        .wait(rank, LaunchIdentity::new(4_001, 4_001, "decode_w32"), shape)
                        .expect_err("shape mismatch must fail wave");
                    assert!(matches!(typed(err), LaunchGateError::ShapeMismatch { .. }));
                    g.wait(
                        rank,
                        LaunchIdentity::new(4_002, 4_002, "decode_w32"),
                        shape_a,
                    )
                    .expect("next generation resumes cleanly");
                });
            }
        });
        assert_eq!(gate.generation(), 4_002);
        assert!(!gate.is_aborted());

        // 4. Concurrent `abort()` mid-burst poisons cleanly without rewinding `generation()`.
        let spin = SpinBudget::from_us(200, 10_000);
        let abort_gate = LaunchGate::with_spin(4, GENEROUS, GENEROUS, None, spin);
        std::thread::scope(|s| {
            for rank in 0..4usize {
                let g = Arc::clone(&abort_gate);
                s.spawn(move || {
                    for ord in 1..=2_000u64 {
                        if g.wait(rank, LaunchIdentity::new(ord, ord, "decode_w32"), shape_a)
                            .is_err()
                        {
                            break;
                        }
                    }
                });
            }
            s.spawn(|| {
                std::thread::sleep(Duration::from_millis(2));
                abort_gate.abort("injected mid-burst abort");
            });
        });
        assert!(abort_gate.is_aborted());
        let gen_after = abort_gate.generation();
        assert!(gen_after <= 2_000);
        // Further calls remain rejected and never advance generation.
        let err = abort_gate
            .wait(0, LaunchIdentity::new(9_999, 9_999, "decode_w32"), shape_a)
            .unwrap_err();
        assert!(matches!(typed(err), LaunchGateError::Aborted(_)));
        assert_eq!(abort_gate.generation(), gen_after);
    }

    #[test]
    fn panic_after_copy_barrier_poisons_copy_fault_and_wakes_peer_immediately() {
        static FAULT_CALLBACKS: AtomicUsize = AtomicUsize::new(0);
        FAULT_CALLBACKS.store(0, Ordering::SeqCst);
        let gate = LaunchGate::with_copy_policy(
            2,
            GENEROUS,
            Duration::from_secs(30),
            Some(|_| {
                FAULT_CALLBACKS.fetch_add(1, Ordering::SeqCst);
            }),
        );
        let peer_in_drain = Arc::new(std::sync::Barrier::new(2));
        let started = std::time::Instant::now();
        std::thread::scope(|scope| {
            let g0 = Arc::clone(&gate);
            let b0 = Arc::clone(&peer_in_drain);
            let h0 = scope.spawn(move || {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _ = g0.launch::<()>(
                        0,
                        id(1, "prefill_peer"),
                        BatchFingerprint::unshaped(),
                        true,
                        || Ok(()),
                        || {
                            b0.wait();
                            panic!("simulated post-commit submit panic on rank 0");
                        },
                        || Ok(()),
                    );
                }))
            });
            let g1 = Arc::clone(&gate);
            let b1 = Arc::clone(&peer_in_drain);
            let h1 = scope.spawn(move || {
                g1.launch(
                    1,
                    id(1, "prefill_peer"),
                    BatchFingerprint::unshaped(),
                    false,
                    || Ok(()),
                    || Ok(()),
                    || {
                        // Peer rank 1 reached post-submit drain while rank 0 panics.
                        b1.wait();
                        Ok(())
                    },
                )
            });
            assert!(
                h0.join().unwrap().is_err(),
                "rank 0 submit panic must unwind"
            );
            let peer_err = h1
                .join()
                .unwrap()
                .expect_err("peer rank 1 must abort instead of confirming drain");
            assert!(
                matches!(typed(peer_err), LaunchGateError::Aborted(_)),
                "peer rank 1 must receive Aborted after rank 0 unwind poison"
            );
        });
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "peer rank 1 waited for copy_timeout instead of waking on unwind poison"
        );
        assert!(gate.copy_faulted());
        assert!(gate.is_aborted());
        assert!(
            FAULT_CALLBACKS.load(Ordering::SeqCst) >= 1,
            "on_copy_fault callback must fire on unwind inside a protected peer-copy epoch"
        );
    }

    #[test]
    fn panic_in_drain_copies_poisons_copy_fault_and_wakes_peer_before_submit() {
        static FAULT_CALLBACKS: AtomicUsize = AtomicUsize::new(0);
        FAULT_CALLBACKS.store(0, Ordering::SeqCst);
        let gate = LaunchGate::with_copy_policy(
            2,
            GENEROUS,
            Duration::from_secs(30),
            Some(|_| {
                FAULT_CALLBACKS.fetch_add(1, Ordering::SeqCst);
            }),
        );
        let started = std::time::Instant::now();
        std::thread::scope(|scope| {
            let g0 = Arc::clone(&gate);
            let h0 = scope.spawn(move || {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _ = g0.launch(
                        0,
                        id(1, "prefill_peer"),
                        BatchFingerprint::unshaped(),
                        true,
                        || panic!("simulated drain_copies panic"),
                        || Ok(()),
                        || Ok(()),
                    );
                }))
            });
            let g1 = Arc::clone(&gate);
            let h1 = scope.spawn(move || {
                g1.launch::<()>(
                    1,
                    id(1, "prefill_peer"),
                    BatchFingerprint::unshaped(),
                    false,
                    || Ok(()),
                    || panic!("peer rank 1 must never submit after rank 0 drain_copies panic"),
                    || panic!("peer rank 1 must never drain an unsubmitted graph"),
                )
            });
            assert!(h0.join().unwrap().is_err());
            let peer_err = h1
                .join()
                .unwrap()
                .expect_err("peer rank 1 must fail at pre-submit copy_barrier");
            assert!(matches!(typed(peer_err), LaunchGateError::Aborted(_)));
        });
        assert!(started.elapsed() < Duration::from_secs(5));
        assert!(gate.copy_faulted());
        assert!(gate.is_aborted());
        assert!(FAULT_CALLBACKS.load(Ordering::SeqCst) >= 1);
    }

    #[test]
    fn post_commit_submit_error_poisons_copy_fault_and_aborts_live_peer() {
        static FAULT_CALLBACKS: AtomicUsize = AtomicUsize::new(0);
        FAULT_CALLBACKS.store(0, Ordering::SeqCst);
        let gate = LaunchGate::with_copy_policy(
            2,
            GENEROUS,
            Duration::from_secs(30),
            Some(|_| {
                FAULT_CALLBACKS.fetch_add(1, Ordering::SeqCst);
            }),
        );
        let peer_committed = Arc::new(std::sync::Barrier::new(2));
        std::thread::scope(|scope| {
            let g0 = Arc::clone(&gate);
            let b0 = Arc::clone(&peer_committed);
            let h0 = scope.spawn(move || {
                g0.launch::<()>(
                    0,
                    id(1, "prefill_peer"),
                    BatchFingerprint::unshaped(),
                    true,
                    || Ok(()),
                    || {
                        // Wait until peer rank 1 has committed its graph before failing locally.
                        b0.wait();
                        anyhow::bail!("simulated post-commit cuGraphLaunch error on rank 0")
                    },
                    || panic!("failed rank 0 submit must not enter drain_graph"),
                )
            });
            let g1 = Arc::clone(&gate);
            let b1 = Arc::clone(&peer_committed);
            let h1 = scope.spawn(move || {
                g1.launch(
                    1,
                    id(1, "prefill_peer"),
                    BatchFingerprint::unshaped(),
                    false,
                    || Ok(()),
                    || {
                        b1.wait();
                        Ok(())
                    },
                    || Ok(()),
                )
            });
            assert!(h0.join().unwrap().is_err());
            let peer_err = h1
                .join()
                .unwrap()
                .expect_err("live peer rank 1 must abort at post-submit copy_barrier");
            assert!(matches!(typed(peer_err), LaunchGateError::Aborted(_)));
        });
        assert!(gate.copy_faulted());
        assert!(gate.is_aborted());
        assert!(FAULT_CALLBACKS.load(Ordering::SeqCst) >= 1);
    }

    #[test]
    fn post_commit_timed_out_error_from_submit_still_invokes_on_copy_fault() {
        static FAULT_CALLBACKS: AtomicUsize = AtomicUsize::new(0);
        FAULT_CALLBACKS.store(0, Ordering::SeqCst);
        let gate = LaunchGate::with_copy_policy(
            1,
            GENEROUS,
            Duration::from_secs(5),
            Some(|_| {
                FAULT_CALLBACKS.fetch_add(1, Ordering::SeqCst);
            }),
        );
        let at = id(1, "prefill_peer");
        let err = gate
            .launch::<()>(
                0,
                at,
                BatchFingerprint::unshaped(),
                true,
                || Ok(()),
                || {
                    Err(LaunchGateError::TimedOut {
                        waiting: 1,
                        degree: 1,
                        timeout: Duration::from_millis(1),
                        rank: 0,
                        at,
                        states: Vec::new(),
                    }
                    .into())
                },
                || Ok(()),
            )
            .expect_err("post-commit error must propagate");
        assert!(matches!(typed(err), LaunchGateError::TimedOut { .. }));
        assert!(gate.copy_faulted());
        assert!(gate.is_aborted());
        assert_eq!(
            FAULT_CALLBACKS.load(Ordering::SeqCst),
            1,
            "post-commit error must never be downgraded to the pre-submit timeout path"
        );
    }

    #[test]
    fn lockfree_copy_barrier_4rank_stress_preserves_ordering_zero_park_fastpath_and_parked_wakeup()
    {
        // Part A: 4 ranks x 500 peer-copy launches (1,000 copy_barriers) with spin enabled.
        let gate = LaunchGate::with_spin(
            4,
            GENEROUS,
            GENEROUS,
            None,
            SpinBudget {
                tight: Duration::from_millis(2),
                total: Duration::from_millis(10),
            },
        );
        let submitted = AtomicUsize::new(0);
        let drained = AtomicUsize::new(0);
        std::thread::scope(|s| {
            let handles: Vec<_> = (0..4)
                .map(|rank| {
                    let gate = Arc::clone(&gate);
                    let submitted = &submitted;
                    let drained = &drained;
                    s.spawn(move || {
                        for step in 0..500u64 {
                            let at = id(step + 1, "narrow_peer_stress");
                            gate.launch(
                                rank,
                                at,
                                BatchFingerprint::unshaped(),
                                true,
                                || {
                                    // Pre-submit barrier guarantees no rank submits step k
                                    // before all 4 finished step k-1 drain.
                                    assert!(
                                        submitted.load(Ordering::Acquire) <= (step as usize) * 4
                                    );
                                    Ok(())
                                },
                                || {
                                    submitted.fetch_add(1, Ordering::AcqRel);
                                    Ok(())
                                },
                                || {
                                    drained.fetch_add(1, Ordering::AcqRel);
                                    Ok(())
                                },
                            )
                            .expect("peer launch step must succeed");
                            assert!(
                                drained.load(Ordering::Acquire) >= (step as usize + 1) * 4,
                                "post-drain copy_barrier must hold until all 4 ranks finished drain"
                            );
                        }
                    })
                })
                .collect();
            for h in handles {
                h.join().unwrap();
            }
        });
        assert_eq!(submitted.load(Ordering::Acquire), 2000);
        assert_eq!(drained.load(Ordering::Acquire), 2000);

        // Part B: 4 ranks x 60 peer-copy launches with zero spin (forces
        // condvar parking on every single barrier; verifies zero lost wakeups).
        let zero_spin = SpinBudget {
            tight: Duration::ZERO,
            total: Duration::ZERO,
        };
        let park_gate = LaunchGate::with_spin(4, GENEROUS, GENEROUS, None, zero_spin);
        std::thread::scope(|s| {
            let handles: Vec<_> = (0..4)
                .map(|rank| {
                    let gate = Arc::clone(&park_gate);
                    s.spawn(move || {
                        for step in 0..60u64 {
                            let at = id(step + 1, "narrow_peer_park");
                            gate.launch(
                                rank,
                                at,
                                BatchFingerprint::unshaped(),
                                true,
                                || Ok(()),
                                || Ok(()),
                                || Ok(()),
                            )
                            .expect("parked copy_barrier must never lose a wakeup");
                        }
                    })
                })
                .collect();
            for h in handles {
                h.join().unwrap();
            }
        });
        let total_parks: u64 = (0..4).map(|r| park_gate.parks(r)).sum();
        assert!(
            total_parks > 0,
            "SpinBudget::ZERO stress must exercise the condvar park/wake path"
        );

        // Part C: Pre-submit timeout with 3 waiting ranks reports exact `waiting == 3`
        // and wakes all parked peers cleanly.
        let timeout_gate =
            LaunchGate::with_spin(4, GENEROUS, Duration::from_millis(40), None, zero_spin);
        std::thread::scope(|s| {
            let handles: Vec<_> = (0..4)
                .map(|rank| {
                    let gate = Arc::clone(&timeout_gate);
                    s.spawn(move || {
                        let at = id(1, "narrow_peer_timeout");
                        gate.launch(
                            rank,
                            at,
                            BatchFingerprint::unshaped(),
                            true,
                            || {
                                if rank == 3 {
                                    std::thread::sleep(Duration::from_millis(120));
                                }
                                Ok(())
                            },
                            || Ok(()),
                            || Ok(()),
                        )
                    })
                })
                .collect();
            let mut saw_timed_out_3 = false;
            for h in handles {
                let err = h
                    .join()
                    .unwrap()
                    .expect_err("stalled rank 3 must fail the peer-copy epoch");
                if let LaunchGateError::TimedOut {
                    waiting, degree, ..
                } = typed(err)
                {
                    assert_eq!(waiting, 3);
                    assert_eq!(degree, 4);
                    saw_timed_out_3 = true;
                }
            }
            assert!(
                saw_timed_out_3,
                "at least one waiting rank must report TimedOut with waiting=3, degree=4"
            );
        });
        assert!(timeout_gate.copy_faulted());
    }
}
