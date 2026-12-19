//! The bounded in-memory digest served at `GET /v1/ember/digest`.
//!
//! The request log (`--request-log`) answers the same questions from a file
//! only the serving account can read. This digest holds the same counts in
//! bounded memory so a client with a valid bearer can read the fleet's
//! numbers without the operator's help. It never reads the log, never holds
//! prompt or completion text, and allocates nothing on the steady-state
//! per-request path: the counters are plain `u64` fields on the dispatch
//! thread, the fixed-alphabet class counters are inline sorted arrays indexed
//! by bitmask, session names longer than [`MAX_SESSION_NAME_BYTES`] are sliced
//! zero-alloc on a UTF-8 boundary, and once the bounded session table reaches
//! [`MAX_DIGEST_SESSIONS`] entries, evictions reuse the victim slot and inline
//! name storage in place with zero heap allocation.
//!
//! Space is bounded three ways:
//! * sixty one-minute windows for the last-hour figures;
//! * at most [`MAX_DIGEST_SESSIONS`] session names, each truncated to
//!   [`MAX_SESSION_NAME_BYTES`] bytes; once full, the session with the fewest
//!   requests is evicted (breaking ties by lexicographically smallest name);
//! * class labels come from a fixed alphabet (the request log's error
//!   classes, a bounded `http_<status>` fallback for a record with a status
//!   and no class, and the gate-degrade reasons), so their counters cannot grow
//!   with traffic. A request refused before it gets a record (auth, bad body)
//!   never reaches the digest; `/metrics` still counts it.
//!
//! Percentiles are read from the same fixed-bucket histograms `/metrics`
//! exposes, so a p50 is the upper bound of the bucket that holds the middle
//! sample (the digest is a bucket resolution, not an exact order statistic).
//!
//! TTFT has two clocks. `first_token_ms_*` is admission to the first published
//! token of any kind; `first_content_ms_*` is admission to the first answer
//! content publication, which a reasoning preamble can delay because it
//! publishes tokens first. The client's first-token/first-content summary uses
//! the same names.

use std::collections::hash_map::RandomState;
use std::hash::BuildHasher;
use std::time::Instant;

use super::metrics::{Histogram, REQUEST_TOKENS_PER_SECOND_BUCKETS, TTFT_BUCKETS};

/// How many one-minute windows the last-hour figures cover.
pub(crate) const DIGEST_MINUTES: usize = 60;
/// The session-name bound. `top_sessions` only ever returns ten.
pub(crate) const MAX_DIGEST_SESSIONS: usize = 256;
/// A session name longer than this is truncated. The header is free text on
/// the wire, so the digest must not let it name an unbounded map key.
pub(crate) const MAX_SESSION_NAME_BYTES: usize = 64;
/// The most sessions one window reports (the ticket's ten, and no more).
pub(crate) const TOP_SESSIONS: usize = 10;

/// Open-addressed hash table capacity for [`SessionTable`]: power of two at
/// `2 * MAX_DIGEST_SESSIONS` so load factor never exceeds 50%.
const SESSION_INDEX_CAP: usize = MAX_DIGEST_SESSIONS * 2;
const SESSION_INDEX_MASK: usize = SESSION_INDEX_CAP - 1;
const EMPTY_SLOT: u16 = u16::MAX;

const _: () = assert!(DIGEST_MINUTES <= 64);
const _: () = assert!(SESSION_INDEX_CAP.is_power_of_two());
const _: () = assert!(MAX_DIGEST_SESSIONS * 2 <= SESSION_INDEX_CAP);
const _: () = assert!(MAX_DIGEST_SESSIONS < EMPTY_SLOT as usize);
const _: () = assert!(MAX_SESSION_NAME_BYTES <= u8::MAX as usize);

/// Fixed sorted alphabet of error classes (ASCII/lexicographical order matches
/// `BTreeMap<&'static str, u64>` iteration order).
const ERROR_CLASSES: [&str; 26] = [
    "client_gone",
    "http_400",
    "http_401",
    "http_403",
    "http_404",
    "http_408",
    "http_409",
    "http_413",
    "http_422",
    "http_429",
    "http_500",
    "http_502",
    "http_503",
    "http_504",
    "http_error",
    "native_tool_capped",
    "native_tool_frame_malformed",
    "native_tool_incomplete",
    "native_tool_malformed",
    "native_tool_parse",
    "native_tool_stopped_incomplete",
    "native_tool_undeclared",
    "other",
    "terminal_error",
    "tool_frame_undeclared_as_text",
    "tool_frame_unstructured_as_text",
];

/// Fixed sorted alphabet of native tool failure classes.
const TOOL_FAILURE_CLASSES: [&str; 8] = [
    "native_tool_capped",
    "native_tool_frame_malformed",
    "native_tool_incomplete",
    "native_tool_malformed",
    "native_tool_parse",
    "native_tool_stopped_incomplete",
    "native_tool_undeclared",
    "tool_frame_undeclared_as_text",
];

/// Fixed sorted alphabet of non-error anomaly classes.
const ANOMALY_CLASSES: [&str; 6] = [
    "gate_degrade_no_speculative_round",
    "gate_degrade_pipeline_split",
    "gate_degrade_round_split",
    "gate_degrade_unknown",
    "gate_degrade_work_split",
    "stream_cut",
];

const _: () = assert!(ERROR_CLASSES.len() <= 32);
const _: () = assert!(TOOL_FAILURE_CLASSES.len() <= 32);
const _: () = assert!(ANOMALY_CLASSES.len() <= 32);

/// Inline fixed-alphabet counters with a bitmask of non-zero entries.
///
/// Replaces heap-allocated `BTreeMap<&'static str, u64>` maps in [`Totals`]:
/// updates are O(1) without tree traversal or allocation, merges skip empty
/// maps in a single branch, and bit-order iteration preserves exact sorted
/// JSON key order.
#[derive(Debug, Clone, Copy)]
struct ClassCounts<const N: usize> {
    present: u32,
    counts: [u64; N],
}

impl<const N: usize> Default for ClassCounts<N> {
    fn default() -> Self {
        Self {
            present: 0,
            counts: [0; N],
        }
    }
}

impl<const N: usize> ClassCounts<N> {
    #[inline]
    fn inc(&mut self, index: usize) {
        self.counts[index] = self.counts[index].saturating_add(1);
        self.present |= 1_u32 << index;
    }

    #[inline]
    fn merge(&mut self, other: &Self) {
        let mut mask = other.present;
        if mask == 0 {
            return;
        }
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            self.counts[idx] = self.counts[idx].saturating_add(other.counts[idx]);
        }
        self.present |= other.present;
    }

    fn as_json_value(&self, names: &[&'static str; N]) -> serde_json::Value {
        let mut map = serde_json::Map::new();
        let mut mask = self.present;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            map.insert(names[idx].to_string(), serde_json::json!(self.counts[idx]));
        }
        serde_json::Value::Object(map)
    }

    fn write_json(&self, names: &[&'static str; N], out: &mut String) {
        use crate::protocols::{push_json_str, push_u64_str};
        out.push('{');
        let mut mask = self.present;
        let mut first = true;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if !first {
                out.push(',');
            }
            first = false;
            push_json_str(out, names[idx]);
            out.push(':');
            push_u64_str(out, self.counts[idx]);
        }
        out.push('}');
    }
}

/// The boot facts a digest response repeats. They do not change after the
/// listener starts.
#[derive(Debug, Clone, Default)]
pub(crate) struct DigestBoot {
    pub(crate) model: String,
    pub(crate) rank: usize,
    pub(crate) degree: usize,
    pub(crate) build_commit: Option<String>,
    pub(crate) flags: serde_json::Value,
}

#[derive(Debug, Clone, Copy, Default)]
struct SessionMinute {
    requests: u64,
    errors: u64,
    prompt_tokens: u64,
    completion_tokens: u64,
    /// Whether the last turn in this minute failed a native tool frame.
    last_tool_failure: bool,
}

/// L1-hot per-session metadata separated from the 2.88 KiB per-minute ring so
/// lookups, heap victim maintenance, and boot top-10 scans never touch cold
/// minute buckets.
#[derive(Debug, Clone)]
struct SessionMeta {
    requests: u64,
    errors: u64,
    prompt_tokens: u64,
    completion_tokens: u64,
    /// Bit `slot` (`0..DIGEST_MINUTES`) is set iff `SessionRing::slot_minute[slot]`
    /// holds a minute written for the current occupant of this slot. Resetting
    /// this mask to `0` on eviction logically clears the entire minute ring in
    /// O(1) without touching `SessionRing`.
    active_slots_mask: u64,
    /// Cached per-instance SipHash of `name_bytes()` for O(1) backward-shift
    /// deletion without re-hashing.
    hash: u64,
    /// Current index of this slot inside [`SessionTable::min_heap`].
    heap_pos: u16,
    name_len: u8,
    /// Whether this session's most recent turn failed a native tool frame.
    last_tool_failure: bool,
    /// Inline UTF-8 name storage (`<= MAX_SESSION_NAME_BYTES` bytes), avoiding
    /// heap allocation on session insertion and churn eviction.
    name_buf: [u8; MAX_SESSION_NAME_BYTES],
}

impl SessionMeta {
    #[inline]
    fn name_bytes(&self) -> &[u8] {
        &self.name_buf[..usize::from(self.name_len)]
    }

    #[inline]
    fn name_str(&self) -> &str {
        std::str::from_utf8(self.name_bytes())
            .expect("session name bytes are always copied from a valid &str")
    }

    #[inline]
    fn set_name(&mut self, name: &str) {
        let bytes = name.as_bytes();
        self.name_len = bytes.len() as u8;
        self.name_buf[..bytes.len()].copy_from_slice(bytes);
    }
}

/// Cold per-minute ring stored parallel to [`SessionMeta`] inside
/// [`SessionTable`].
#[derive(Debug, Clone)]
struct SessionRing {
    minutes: [SessionMinute; DIGEST_MINUTES],
    /// The absolute minute stored in each `minutes[slot]`, valid only when the
    /// corresponding bit in `SessionMeta::active_slots_mask` is set.
    slot_minute: [u64; DIGEST_MINUTES],
}

impl Default for SessionRing {
    fn default() -> Self {
        Self {
            minutes: [SessionMinute::default(); DIGEST_MINUTES],
            slot_minute: [u64::MAX; DIGEST_MINUTES],
        }
    }
}

/// Bounded (`<= MAX_DIGEST_SESSIONS`) session table with:
/// * per-instance `RandomState`-seeded open-addressed lookup (`512` slots,
///   backward-shift deletion, zero tombstones, <= 50% load factor);
/// * indexed binary min-heap ordered by `(requests, name_bytes)` giving O(1)
///   victim selection and O(log N) maintenance on hits and churn evictions;
/// * inline 64-byte session names and in-place `SessionRing` reuse (zero heap
///   allocations once full);
/// * O(1) maintained `boot_ended_by_tool_failure` gauge.
#[derive(Debug, Clone)]
struct SessionTable {
    hasher: RandomState,
    index: [u16; SESSION_INDEX_CAP],
    metas: Vec<SessionMeta>,
    rings: Vec<SessionRing>,
    min_heap: Vec<u16>,
    boot_ended_by_tool_failure: u64,
}

impl Default for SessionTable {
    fn default() -> Self {
        Self {
            hasher: RandomState::new(),
            index: [EMPTY_SLOT; SESSION_INDEX_CAP],
            metas: Vec::new(),
            rings: Vec::new(),
            min_heap: Vec::new(),
            boot_ended_by_tool_failure: 0,
        }
    }
}

impl SessionTable {
    #[cfg(test)]
    fn len(&self) -> usize {
        self.metas.len()
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.metas.is_empty()
    }

    #[cfg(test)]
    fn keys(&self) -> impl Iterator<Item = &str> {
        self.metas.iter().map(SessionMeta::name_str)
    }

    #[inline]
    fn hash_key(&self, key: &str) -> u64 {
        self.hasher.hash_one(key.as_bytes())
    }

    #[inline]
    fn find(&self, key: &str, hash: u64) -> Option<u16> {
        let key_bytes = key.as_bytes();
        let mut pos = (hash as usize) & SESSION_INDEX_MASK;
        for _ in 0..SESSION_INDEX_CAP {
            let slot = self.index[pos];
            if slot == EMPTY_SLOT {
                return None;
            }
            let meta = &self.metas[slot as usize];
            if meta.hash == hash && meta.name_bytes() == key_bytes {
                return Some(slot);
            }
            pos = (pos + 1) & SESSION_INDEX_MASK;
        }
        panic!(
            "SessionTable::find probed all {SESSION_INDEX_CAP} slots without EMPTY_SLOT (len={})",
            self.metas.len()
        );
    }

    #[inline]
    fn insert_index_entry(&mut self, slot: u16, hash: u64) {
        let mut pos = (hash as usize) & SESSION_INDEX_MASK;
        for _ in 0..SESSION_INDEX_CAP {
            if self.index[pos] == EMPTY_SLOT {
                self.index[pos] = slot;
                return;
            }
            pos = (pos + 1) & SESSION_INDEX_MASK;
        }
        panic!(
            "SessionTable::insert_index_entry found no EMPTY_SLOT within {SESSION_INDEX_CAP} probes (len={})",
            self.metas.len()
        );
    }

    #[inline]
    fn remove_index_entry(&mut self, slot: u16, hash: u64) {
        let mut pos = (hash as usize) & SESSION_INDEX_MASK;
        let mut found = false;
        for _ in 0..SESSION_INDEX_CAP {
            let cur = self.index[pos];
            assert_ne!(
                cur, EMPTY_SLOT,
                "SessionTable::remove_index_entry: slot {slot} missing before EMPTY_SLOT"
            );
            if cur == slot {
                found = true;
                break;
            }
            pos = (pos + 1) & SESSION_INDEX_MASK;
        }
        assert!(
            found,
            "SessionTable::remove_index_entry: slot {slot} not found within {SESSION_INDEX_CAP} probes"
        );
        // Backward-shift deletion preserves linear-probing chains with zero
        // tombstones across arbitrary churn.
        let mut hole = pos;
        let mut scan = (hole + 1) & SESSION_INDEX_MASK;
        for _ in 0..SESSION_INDEX_CAP {
            let entry = self.index[scan];
            if entry == EMPTY_SLOT {
                self.index[hole] = EMPTY_SLOT;
                return;
            }
            let home = (self.metas[entry as usize].hash as usize) & SESSION_INDEX_MASK;
            let dist_hole = hole.wrapping_sub(home) & SESSION_INDEX_MASK;
            let dist_scan = scan.wrapping_sub(home) & SESSION_INDEX_MASK;
            if dist_hole < dist_scan {
                self.index[hole] = entry;
                hole = scan;
            }
            scan = (scan + 1) & SESSION_INDEX_MASK;
        }
        panic!(
            "SessionTable::remove_index_entry backward shift did not reach EMPTY_SLOT within {SESSION_INDEX_CAP} probes"
        );
    }

    #[inline]
    fn heap_less(&self, a: u16, b: u16) -> bool {
        let ma = &self.metas[a as usize];
        let mb = &self.metas[b as usize];
        // UTF-8 byte order matches `str::cmp` identically without re-validating UTF-8.
        ma.requests < mb.requests
            || (ma.requests == mb.requests && ma.name_bytes() < mb.name_bytes())
    }

    #[inline]
    fn sift_up(&mut self, mut pos: usize) {
        let slot = self.min_heap[pos];
        while pos > 0 {
            let parent = (pos - 1) / 2;
            let parent_slot = self.min_heap[parent];
            if !self.heap_less(slot, parent_slot) {
                break;
            }
            self.min_heap[pos] = parent_slot;
            self.metas[parent_slot as usize].heap_pos = pos as u16;
            pos = parent;
        }
        self.min_heap[pos] = slot;
        self.metas[slot as usize].heap_pos = pos as u16;
    }

    #[inline]
    fn sift_down(&mut self, mut pos: usize) {
        let len = self.min_heap.len();
        if pos >= len {
            return;
        }
        let slot = self.min_heap[pos];
        loop {
            let left = pos * 2 + 1;
            if left >= len {
                break;
            }
            let right = left + 1;
            let smallest =
                if right < len && self.heap_less(self.min_heap[right], self.min_heap[left]) {
                    right
                } else {
                    left
                };
            let child_slot = self.min_heap[smallest];
            if !self.heap_less(child_slot, slot) {
                break;
            }
            self.min_heap[pos] = child_slot;
            self.metas[child_slot as usize].heap_pos = pos as u16;
            pos = smallest;
        }
        self.min_heap[pos] = slot;
        self.metas[slot as usize].heap_pos = pos as u16;
    }

    fn observe(
        &mut self,
        key: &str,
        record: &crate::serve_log::RequestRecord<'_>,
        error: bool,
        tool_failure: bool,
        minute_num: u64,
        slot: usize,
    ) {
        let hash = self.hash_key(key);
        let slot_bit = 1_u64 << slot;
        if let Some(idx) = self.find(key, hash) {
            let meta = &mut self.metas[idx as usize];
            meta.requests = meta.requests.saturating_add(1);
            meta.errors = meta.errors.saturating_add(u64::from(error));
            meta.prompt_tokens = meta.prompt_tokens.saturating_add(record.prompt);
            meta.completion_tokens = meta.completion_tokens.saturating_add(record.out);
            if meta.last_tool_failure != tool_failure {
                meta.last_tool_failure = tool_failure;
                if tool_failure {
                    self.boot_ended_by_tool_failure += 1;
                } else {
                    self.boot_ended_by_tool_failure -= 1;
                }
            }
            let ring = &mut self.rings[idx as usize];
            if (meta.active_slots_mask & slot_bit) == 0 || ring.slot_minute[slot] != minute_num {
                ring.minutes[slot] = SessionMinute::default();
                ring.slot_minute[slot] = minute_num;
                meta.active_slots_mask |= slot_bit;
            }
            let minute = &mut ring.minutes[slot];
            minute.requests = minute.requests.saturating_add(1);
            minute.errors = minute.errors.saturating_add(u64::from(error));
            minute.prompt_tokens = minute.prompt_tokens.saturating_add(record.prompt);
            minute.completion_tokens = minute.completion_tokens.saturating_add(record.out);
            minute.last_tool_failure = tool_failure;
            let heap_pos = meta.heap_pos as usize;
            self.sift_down(heap_pos);
            return;
        }

        let first_minute = SessionMinute {
            requests: 1,
            errors: u64::from(error),
            prompt_tokens: record.prompt,
            completion_tokens: record.out,
            last_tool_failure: tool_failure,
        };

        if self.metas.len() >= MAX_DIGEST_SESSIONS {
            // Table is full: evict the min-heap root (fewest requests, tie-break
            // lexicographically smallest name) and reuse both its metadata slot
            // and 2.88 KiB minute ring in place with zero heap allocation.
            let victim = self.min_heap[0];
            debug_assert_eq!(self.metas[victim as usize].heap_pos, 0);
            let old_hash = self.metas[victim as usize].hash;
            if self.metas[victim as usize].last_tool_failure {
                self.boot_ended_by_tool_failure -= 1;
            }
            self.remove_index_entry(victim, old_hash);

            let meta = &mut self.metas[victim as usize];
            meta.requests = 1;
            meta.errors = u64::from(error);
            meta.prompt_tokens = record.prompt;
            meta.completion_tokens = record.out;
            meta.active_slots_mask = slot_bit;
            meta.hash = hash;
            meta.heap_pos = 0;
            meta.last_tool_failure = tool_failure;
            meta.set_name(key);
            if tool_failure {
                self.boot_ended_by_tool_failure += 1;
            }

            let ring = &mut self.rings[victim as usize];
            ring.minutes[slot] = first_minute;
            ring.slot_minute[slot] = minute_num;

            self.insert_index_entry(victim, hash);
            self.sift_down(0);
            return;
        }

        let idx = self.metas.len() as u16;
        let mut meta = SessionMeta {
            requests: 1,
            errors: u64::from(error),
            prompt_tokens: record.prompt,
            completion_tokens: record.out,
            active_slots_mask: slot_bit,
            hash,
            heap_pos: idx,
            name_len: 0,
            last_tool_failure: tool_failure,
            name_buf: [0; MAX_SESSION_NAME_BYTES],
        };
        meta.set_name(key);
        if tool_failure {
            self.boot_ended_by_tool_failure += 1;
        }
        let mut ring = SessionRing::default();
        ring.minutes[slot] = first_minute;
        ring.slot_minute[slot] = minute_num;

        self.metas.push(meta);
        self.rings.push(ring);
        self.insert_index_entry(idx, hash);
        let pos = self.min_heap.len();
        self.min_heap.push(idx);
        self.sift_up(pos);
    }

    #[cfg(test)]
    fn assert_invariants(&self) {
        assert_eq!(self.metas.len(), self.rings.len());
        assert_eq!(self.metas.len(), self.min_heap.len());
        assert!(self.metas.len() <= MAX_DIGEST_SESSIONS);
        let occupied = self
            .index
            .iter()
            .filter(|&&slot| slot != EMPTY_SLOT)
            .count();
        assert_eq!(occupied, self.metas.len(), "index occupancy mismatch");
        let mut ended = 0_u64;
        for (idx, meta) in self.metas.iter().enumerate() {
            let expected_hash = self.hash_key(meta.name_str());
            assert_eq!(meta.hash, expected_hash, "cached hash mismatch");
            assert_eq!(
                self.find(meta.name_str(), expected_hash),
                Some(idx as u16),
                "lookup mismatch for slot {idx}"
            );
            if meta.last_tool_failure {
                ended += 1;
            }
        }
        assert_eq!(
            self.boot_ended_by_tool_failure, ended,
            "boot_ended_by_tool_failure counter mismatch"
        );
        for (pos, &slot) in self.min_heap.iter().enumerate() {
            assert_eq!(
                self.metas[slot as usize].heap_pos as usize, pos,
                "heap_pos mismatch at {pos}"
            );
            let left = pos * 2 + 1;
            let right = left + 1;
            if left < self.min_heap.len() {
                assert!(
                    self.heap_less(slot, self.min_heap[left]),
                    "min-heap violated between {pos} and left child {left}"
                );
            }
            if right < self.min_heap.len() {
                assert!(
                    self.heap_less(slot, self.min_heap[right]),
                    "min-heap violated between {pos} and right child {right}"
                );
            }
        }
    }
}

/// Counters shared by the boot window and one minute window.
#[derive(Debug, Clone, Default)]
struct Totals {
    requests: u64,
    prompt_tokens: u64,
    cached_tokens: u64,
    completion_tokens: u64,
    errors: u64,
    anomalies: u64,
    /// Turns whose request declared at least one client tool.
    tool_turns: u64,
    /// Turns whose native tool frame or call failed, by class.
    tool_failures: u64,
    tool_failures_by_class: ClassCounts<{ TOOL_FAILURE_CLASSES.len() }>,
    /// Requests whose prompt was restored from the session cache (cached > 0).
    turn_resume_hits: u64,
    /// Requests admitted on the `--exact-continue` policy with a restored
    /// prefix. Only meaningful when the boot flag is on; the renderer omits
    /// the key on a boot that does not have the flag.
    reply_continue_hits: u64,
    errors_by_class: ClassCounts<{ ERROR_CLASSES.len() }>,
    anomalies_by_class: ClassCounts<{ ANOMALY_CLASSES.len() }>,
}

/// One minute of history, with the two percentiles the digest reports.
#[derive(Debug, Clone, Default)]
struct MinuteWindow {
    totals: Totals,
    first_token_seconds: Histogram<12>,
    first_content_seconds: Histogram<12>,
    decode_tokens_per_second: Histogram<11>,
}

/// The process's request digest. `Default` starts the clock now and exposes
/// an empty boot block until [`Self::set_boot`] runs.
#[derive(Debug, Clone)]
pub(crate) struct Digest {
    started: Instant,
    #[cfg(test)]
    pub(super) fixed_now: Option<Instant>,
    minute: u64,
    boot: Totals,
    boot_first_token_seconds: Histogram<12>,
    boot_first_content_seconds: Histogram<12>,
    boot_decode_tokens_per_second: Histogram<11>,
    minutes: [MinuteWindow; DIGEST_MINUTES],
    /// The absolute minute each ring slot holds, or `u64::MAX` when empty.
    /// The tag is what lets a read that happens after an idle hour exclude a
    /// stale slot without mutating the digest.
    minute_of_slot: [u64; DIGEST_MINUTES],
    sessions: SessionTable,
    boot_info: DigestBoot,
}

impl Default for Digest {
    fn default() -> Self {
        Self {
            started: Instant::now(),
            #[cfg(test)]
            fixed_now: None,
            minute: 0,
            boot: Totals::default(),
            boot_first_token_seconds: Histogram::default(),
            boot_first_content_seconds: Histogram::default(),
            boot_decode_tokens_per_second: Histogram::default(),
            minutes: std::array::from_fn(|_| MinuteWindow::default()),
            minute_of_slot: [u64::MAX; DIGEST_MINUTES],
            sessions: SessionTable::default(),
            boot_info: DigestBoot::default(),
        }
    }
}

impl Digest {
    /// Install the boot facts once, after the package and flags resolved.
    pub(crate) fn set_boot(&mut self, boot: DigestBoot) {
        self.boot_info = boot;
    }

    /// The minute index `now` falls in, measured from the digest's start.
    fn minute_at(&self, now: Instant) -> u64 {
        #[cfg(test)]
        let now = self.fixed_now.unwrap_or(now);
        now.saturating_duration_since(self.started).as_secs() / 60
    }

    /// Fold one finished request into the boot totals and the current minute.
    /// The caller reads the clock once; every counter below is a plain
    /// increment on the dispatch thread, so there is no lock on this path.
    pub(crate) fn observe(&mut self, record: &crate::serve_log::RequestRecord<'_>, now: Instant) {
        let minute = self.minute_at(now);
        self.advance(minute);
        let (error_idx, tool_failure_idx) = classify_error_and_tool_failure(record);
        let anomalies = anomaly_mask(record);
        let ttft_s = record_ttft_ms(record).map(|ms| ms / 1000.0);
        let first_content_s = (record.out > 0 && record.first_content_us > 0)
            .then(|| record.first_content_us as f64 / 1_000_000.0);
        let decode_rate = record.decode_tokens_per_second();

        self.boot
            .add(record, error_idx, tool_failure_idx, anomalies);
        if let Some(ttft_s) = ttft_s {
            self.boot_first_token_seconds.observe(ttft_s, &TTFT_BUCKETS);
        }
        if let Some(first_content_s) = first_content_s {
            self.boot_first_content_seconds
                .observe(first_content_s, &TTFT_BUCKETS);
        }
        if let Some(rate) = decode_rate {
            self.boot_decode_tokens_per_second
                .observe(rate, &REQUEST_TOKENS_PER_SECOND_BUCKETS);
        }
        let slot = (minute % DIGEST_MINUTES as u64) as usize;
        let window = &mut self.minutes[slot];
        window
            .totals
            .add(record, error_idx, tool_failure_idx, anomalies);
        if let Some(ttft_s) = ttft_s {
            window.first_token_seconds.observe(ttft_s, &TTFT_BUCKETS);
        }
        if let Some(first_content_s) = first_content_s {
            window
                .first_content_seconds
                .observe(first_content_s, &TTFT_BUCKETS);
        }
        if let Some(rate) = decode_rate {
            window
                .decode_tokens_per_second
                .observe(rate, &REQUEST_TOKENS_PER_SECOND_BUCKETS);
        }
        self.add_session(
            record,
            error_idx.is_some(),
            tool_failure_idx.is_some(),
            minute,
            slot,
        );
    }

    /// Clear the ring slots between the last observed minute and `minute`.
    /// Session rings clear lazily via `SessionRing::slot_minute`, so rolling
    /// over a minute never walks all 256 sessions.
    fn advance(&mut self, minute: u64) {
        if minute != self.minute {
            let gap = minute.saturating_sub(self.minute);
            if gap >= DIGEST_MINUTES as u64 {
                for slot in 0..DIGEST_MINUTES {
                    self.minutes[slot] = MinuteWindow::default();
                    self.minute_of_slot[slot] = u64::MAX;
                }
            } else {
                for advancing in (self.minute + 1)..=minute {
                    let slot = (advancing % DIGEST_MINUTES as u64) as usize;
                    self.minutes[slot] = MinuteWindow::default();
                    self.minute_of_slot[slot] = advancing;
                }
            }
            self.minute = minute;
        }
        let slot = (minute % DIGEST_MINUTES as u64) as usize;
        if self.minute_of_slot[slot] != minute {
            // The first observation, or a slot whose tag the loop above could
            // not set (a fresh digest at minute zero).
            self.minutes[slot] = MinuteWindow::default();
            self.minute_of_slot[slot] = minute;
        }
    }

    /// Look up the session by zero-alloc `&str` (even when `> MAX_SESSION_NAME_BYTES`);
    /// never allocates once the table has reached [`MAX_DIGEST_SESSIONS`].
    fn add_session(
        &mut self,
        record: &crate::serve_log::RequestRecord<'_>,
        error: bool,
        tool_failure: bool,
        minute_num: u64,
        slot: usize,
    ) {
        let Some(name) = record.extras.session.filter(|name| !name.is_empty()) else {
            return;
        };
        let key = truncated_name(name);
        self.sessions
            .observe(key, record, error, tool_failure, minute_num, slot);
    }

    fn sessions_ended_by_tool_failure_boot(&self) -> u64 {
        self.sessions.boot_ended_by_tool_failure
    }

    /// The digest document. `observe` keeps the digest's own boot-window
    /// histograms, so `render_json` reads them directly and does not take the
    /// `Metrics` document.
    pub(crate) fn render_json(&self, now: Instant) -> serde_json::Value {
        let current = self.minute_at(now);
        let hour = self.aggregate_hour(current);
        let reply_continue = self.reply_continue_enabled();
        let boot_sessions: Vec<serde_json::Value> = self
            .top_session_rows_boot()
            .into_iter()
            .map(SessionRow::into_json)
            .collect();
        let (hour_rows, hour_ended) = self.hour_session_rows_and_tool_failures(current);
        let hour_sessions: Vec<serde_json::Value> =
            hour_rows.into_iter().map(SessionRow::into_json).collect();
        let boot_ended = self.sessions_ended_by_tool_failure_boot();
        serde_json::json!({
            "schema": "ember-digest/1",
            "since_boot": window_json(
                &self.boot,
                &self.boot_first_token_seconds,
                &self.boot_first_content_seconds,
                &self.boot_decode_tokens_per_second,
                &boot_sessions,
                reply_continue,
                boot_ended,
            ),
            "last_hour": window_json(
                &hour.totals,
                &hour.first_token_seconds,
                &hour.first_content_seconds,
                &hour.decode_tokens_per_second,
                &hour_sessions,
                reply_continue,
                hour_ended,
            ),
            "boot": {
                "model": self.boot_info.model,
                "rank": self.boot_info.rank,
                "degree": self.boot_info.degree,
                "build_commit": self.boot_info.build_commit,
                "flags": self.boot_info.flags,
            },
            "bounds": {
                "minutes": DIGEST_MINUTES,
                "sessions": MAX_DIGEST_SESSIONS,
                "session_name_bytes": MAX_SESSION_NAME_BYTES,
            },
        })
    }

    /// Render the digest document directly to compact JSON without
    /// materializing intermediate `serde_json::Value` / `Map` trees.
    ///
    /// Matches `self.render_json(now).to_string()` byte-for-byte.
    pub(crate) fn render_json_string(&self, now: Instant) -> String {
        use crate::protocols::{push_json_str, push_json_value_str, push_u64_str};
        let current = self.minute_at(now);
        let hour = self.aggregate_hour(current);
        let reply_continue = self.reply_continue_enabled();
        let boot_rows = self.top_session_rows_boot();
        let (hour_rows, hour_ended) = self.hour_session_rows_and_tool_failures(current);
        let boot_ended = self.sessions_ended_by_tool_failure_boot();
        let mut out = String::with_capacity(2048 + (boot_rows.len() + hour_rows.len()) * 160);
        out.push_str("{\"schema\":\"ember-digest/1\",\"since_boot\":");
        write_window_json(
            &mut out,
            &self.boot,
            &self.boot_first_token_seconds,
            &self.boot_first_content_seconds,
            &self.boot_decode_tokens_per_second,
            &boot_rows,
            reply_continue,
            boot_ended,
        );
        out.push_str(",\"last_hour\":");
        write_window_json(
            &mut out,
            &hour.totals,
            &hour.first_token_seconds,
            &hour.first_content_seconds,
            &hour.decode_tokens_per_second,
            &hour_rows,
            reply_continue,
            hour_ended,
        );
        out.push_str(",\"boot\":{\"model\":");
        push_json_str(&mut out, &self.boot_info.model);
        out.push_str(",\"rank\":");
        push_u64_str(&mut out, self.boot_info.rank as u64);
        out.push_str(",\"degree\":");
        push_u64_str(&mut out, self.boot_info.degree as u64);
        out.push_str(",\"build_commit\":");
        match self.boot_info.build_commit.as_deref() {
            Some(commit) => push_json_str(&mut out, commit),
            None => out.push_str("null"),
        }
        out.push_str(",\"flags\":");
        push_json_value_str(&mut out, &self.boot_info.flags);
        out.push_str("},\"bounds\":{\"minutes\":");
        push_u64_str(&mut out, DIGEST_MINUTES as u64);
        out.push_str(",\"sessions\":");
        push_u64_str(&mut out, MAX_DIGEST_SESSIONS as u64);
        out.push_str(",\"session_name_bytes\":");
        push_u64_str(&mut out, MAX_SESSION_NAME_BYTES as u64);
        out.push_str("}}");
        out
    }

    fn aggregate_hour(&self, current: u64) -> MinuteWindow {
        let mut hour = MinuteWindow::default();
        for slot in 0..DIGEST_MINUTES {
            let tag = self.minute_of_slot[slot];
            if tag == u64::MAX || tag > current || tag + DIGEST_MINUTES as u64 <= current {
                continue;
            }
            let window = &self.minutes[slot];
            if window.totals.requests == 0 {
                continue;
            }
            hour.totals.merge(&window.totals);
            hour.first_token_seconds.absorb(&window.first_token_seconds);
            hour.first_content_seconds
                .absorb(&window.first_content_seconds);
            hour.decode_tokens_per_second
                .absorb(&window.decode_tokens_per_second);
        }
        hour
    }

    fn reply_continue_enabled(&self) -> bool {
        self.boot_info
            .flags
            .get("exact_continue")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false)
    }

    fn top_session_rows_boot(&self) -> Vec<SessionRow<'_>> {
        let mut top: Vec<SessionRow<'_>> = Vec::with_capacity(TOP_SESSIONS);
        for meta in &self.sessions.metas {
            if top.len() == TOP_SESSIONS && meta.requests < top[TOP_SESSIONS - 1].requests {
                continue;
            }
            push_top_session(
                &mut top,
                SessionRow {
                    name: meta.name_str(),
                    requests: meta.requests,
                    errors: meta.errors,
                    prompt_tokens: meta.prompt_tokens,
                    completion_tokens: meta.completion_tokens,
                    last_tool_failure: meta.last_tool_failure,
                },
            );
        }
        top
    }

    fn hour_session_rows_and_tool_failures(&self, current: u64) -> (Vec<SessionRow<'_>>, u64) {
        let mut hour_active_mask = 0_u64;
        for slot in 0..DIGEST_MINUTES {
            let tag = self.minute_of_slot[slot];
            if tag != u64::MAX && tag <= current && tag + DIGEST_MINUTES as u64 > current {
                hour_active_mask |= 1_u64 << slot;
            }
        }
        if hour_active_mask == 0 || self.sessions.is_empty() {
            return (Vec::new(), 0);
        }
        let mut top: Vec<SessionRow<'_>> = Vec::with_capacity(TOP_SESSIONS);
        let mut ended_by_tool_failure = 0_u64;
        for (idx, meta) in self.sessions.metas.iter().enumerate() {
            let mut mask = meta.active_slots_mask & hour_active_mask;
            if mask == 0 {
                continue;
            }
            let ring = &self.sessions.rings[idx];
            let mut requests = 0_u64;
            let mut errors = 0_u64;
            let mut prompt = 0_u64;
            let mut completion = 0_u64;
            let mut last_tag = 0_u64;
            let mut has_last = false;
            let mut last_failure = false;
            while mask != 0 {
                let slot = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let tag = self.minute_of_slot[slot];
                if ring.slot_minute[slot] != tag {
                    continue;
                }
                let minute = ring.minutes[slot];
                if minute.requests == 0 {
                    continue;
                }
                requests = requests.saturating_add(minute.requests);
                errors = errors.saturating_add(minute.errors);
                prompt = prompt.saturating_add(minute.prompt_tokens);
                completion = completion.saturating_add(minute.completion_tokens);
                if !has_last || tag > last_tag {
                    has_last = true;
                    last_tag = tag;
                    last_failure = minute.last_tool_failure;
                }
            }
            if requests > 0 {
                if last_failure {
                    ended_by_tool_failure += 1;
                }
                if top.len() == TOP_SESSIONS && requests < top[TOP_SESSIONS - 1].requests {
                    continue;
                }
                push_top_session(
                    &mut top,
                    SessionRow {
                        name: meta.name_str(),
                        requests,
                        errors,
                        prompt_tokens: prompt,
                        completion_tokens: completion,
                        last_tool_failure: last_failure,
                    },
                );
            }
        }
        (top, ended_by_tool_failure)
    }
}

#[derive(Clone, Copy)]
struct SessionRow<'a> {
    name: &'a str,
    requests: u64,
    errors: u64,
    prompt_tokens: u64,
    completion_tokens: u64,
    last_tool_failure: bool,
}

impl SessionRow<'_> {
    fn into_json(self) -> serde_json::Value {
        session_json(
            self.name,
            self.requests,
            self.errors,
            self.prompt_tokens,
            self.completion_tokens,
            self.last_tool_failure,
        )
    }

    fn write_json(self, out: &mut String) {
        use crate::protocols::{push_json_str, push_u64_str};
        out.push_str("{\"name\":");
        push_json_str(out, self.name);
        out.push_str(",\"requests\":");
        push_u64_str(out, self.requests);
        out.push_str(",\"errors\":");
        push_u64_str(out, self.errors);
        out.push_str(",\"tokens\":");
        push_u64_str(
            out,
            self.prompt_tokens.saturating_add(self.completion_tokens),
        );
        out.push_str(",\"prompt_tokens\":");
        push_u64_str(out, self.prompt_tokens);
        out.push_str(",\"completion_tokens\":");
        push_u64_str(out, self.completion_tokens);
        out.push_str(",\"last_tool_failure\":");
        out.push_str(if self.last_tool_failure {
            "true}"
        } else {
            "false}"
        });
    }
}

#[inline]
fn cmp_top_session(a: &SessionRow<'_>, b: &SessionRow<'_>) -> std::cmp::Ordering {
    b.requests.cmp(&a.requests).then_with(|| a.name.cmp(b.name))
}

#[inline]
fn push_top_session<'a>(top: &mut Vec<SessionRow<'a>>, row: SessionRow<'a>) {
    if top.len() < TOP_SESSIONS {
        let pos = top.partition_point(|existing| cmp_top_session(existing, &row).is_le());
        top.insert(pos, row);
    } else if cmp_top_session(&row, &top[TOP_SESSIONS - 1]).is_lt() {
        let pos = top.partition_point(|existing| cmp_top_session(existing, &row).is_le());
        top.pop();
        top.insert(pos, row);
    }
}

impl Totals {
    #[inline]
    fn add(
        &mut self,
        record: &crate::serve_log::RequestRecord<'_>,
        error_idx: Option<usize>,
        tool_failure_idx: Option<usize>,
        anomalies: u32,
    ) {
        self.requests = self.requests.saturating_add(1);
        if record.extras.shape.tools_declared > 0 {
            self.tool_turns = self.tool_turns.saturating_add(1);
        }
        if let Some(idx) = tool_failure_idx {
            self.tool_failures = self.tool_failures.saturating_add(1);
            self.tool_failures_by_class.inc(idx);
        }
        self.prompt_tokens = self.prompt_tokens.saturating_add(record.prompt);
        self.cached_tokens = self.cached_tokens.saturating_add(record.cached);
        self.completion_tokens = self.completion_tokens.saturating_add(record.out);
        if record.cached > 0 {
            self.turn_resume_hits = self.turn_resume_hits.saturating_add(1);
        }
        if record.extras.reply_continue_hit {
            self.reply_continue_hits = self.reply_continue_hits.saturating_add(1);
        }
        if let Some(idx) = error_idx {
            self.errors = self.errors.saturating_add(1);
            self.errors_by_class.inc(idx);
        }
        if anomalies != 0 {
            let mut mask = anomalies;
            while mask != 0 {
                let idx = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                self.anomalies = self.anomalies.saturating_add(1);
                self.anomalies_by_class.inc(idx);
            }
        }
    }

    fn merge(&mut self, other: &Self) {
        self.requests = self.requests.saturating_add(other.requests);
        self.prompt_tokens = self.prompt_tokens.saturating_add(other.prompt_tokens);
        self.cached_tokens = self.cached_tokens.saturating_add(other.cached_tokens);
        self.completion_tokens = self
            .completion_tokens
            .saturating_add(other.completion_tokens);
        self.errors = self.errors.saturating_add(other.errors);
        self.anomalies = self.anomalies.saturating_add(other.anomalies);
        self.tool_turns = self.tool_turns.saturating_add(other.tool_turns);
        self.tool_failures = self.tool_failures.saturating_add(other.tool_failures);
        self.tool_failures_by_class
            .merge(&other.tool_failures_by_class);
        self.turn_resume_hits = self.turn_resume_hits.saturating_add(other.turn_resume_hits);
        self.reply_continue_hits = self
            .reply_continue_hits
            .saturating_add(other.reply_continue_hits);
        self.errors_by_class.merge(&other.errors_by_class);
        self.anomalies_by_class.merge(&other.anomalies_by_class);
    }
}

/// Classify both the error class index (into [`ERROR_CLASSES`]) and the native
/// tool failure class index (into [`TOOL_FAILURE_CLASSES`]) in one match.
///
/// `status >= 400` with no explicit `error_class` still maps to an `http_*`
/// error bucket, matching the request log's `status >= 400 || error_class.is_some()` rule.
#[inline]
fn classify_error_and_tool_failure(
    record: &crate::serve_log::RequestRecord<'_>,
) -> (Option<usize>, Option<usize>) {
    match record.extras.error_class {
        Some("client_gone") => (Some(0), None),
        Some("native_tool_capped") => (Some(15), Some(0)),
        Some("native_tool_frame_malformed") => (Some(16), Some(1)),
        Some("native_tool_incomplete") => (Some(17), Some(2)),
        Some("native_tool_malformed") => (Some(18), Some(3)),
        Some("native_tool_parse") => (Some(19), Some(4)),
        Some("native_tool_stopped_incomplete") => (Some(20), Some(5)),
        Some("native_tool_undeclared") => (Some(21), Some(6)),
        Some("terminal_error") => (Some(23), None),
        Some("tool_frame_undeclared_as_text") => (Some(24), Some(7)),
        Some("tool_frame_unstructured_as_text") => (Some(25), None),
        // A future or test-only class still has one bounded bucket ("other"):
        // the digest must not let a caller grow class storage key by key.
        Some(_) => (Some(22), None),
        None => {
            if record.extras.status < 400 {
                (None, None)
            } else {
                let err_idx = match record.extras.status {
                    400 => 1,
                    401 => 2,
                    403 => 3,
                    404 => 4,
                    408 => 5,
                    409 => 6,
                    413 => 7,
                    422 => 8,
                    429 => 9,
                    500 => 10,
                    502 => 11,
                    503 => 12,
                    504 => 13,
                    _ => 14,
                };
                (Some(err_idx), None)
            }
        }
    }
}

/// Bitmask of non-error anomalies (indexed into [`ANOMALY_CLASSES`]).
#[inline]
fn anomaly_mask(record: &crate::serve_log::RequestRecord<'_>) -> u32 {
    let mut mask = 0_u32;
    if record.extras.stream_cut {
        mask |= 1_u32 << 5;
    }
    if record.gate_degrades > 0 {
        let bit = match record.gate_degrade_reason {
            Some(crate::rank_group::DegradeReason::NoSpeculativeRound) => 0,
            Some(crate::rank_group::DegradeReason::PipelineSplit) => 1,
            Some(crate::rank_group::DegradeReason::RoundSplit) => 2,
            None => 3,
            Some(crate::rank_group::DegradeReason::WorkSplit) => 4,
        };
        mask |= 1_u32 << bit;
    }
    mask
}

#[inline]
fn record_ttft_ms(record: &crate::serve_log::RequestRecord<'_>) -> Option<f64> {
    (record.out > 0).then(|| record.ttft_us as f64 / 1_000.0)
}

/// Zero-alloc UTF-8 prefix truncation to at most [`MAX_SESSION_NAME_BYTES`].
#[inline]
fn truncated_name(name: &str) -> &str {
    if name.len() <= MAX_SESSION_NAME_BYTES {
        return name;
    }
    let mut end = MAX_SESSION_NAME_BYTES;
    while end > 0 && !name.is_char_boundary(end) {
        end -= 1;
    }
    &name[..end]
}

fn session_json(
    name: &str,
    requests: u64,
    errors: u64,
    prompt_tokens: u64,
    completion_tokens: u64,
    last_tool_failure: bool,
) -> serde_json::Value {
    serde_json::json!({
        "name": name,
        "requests": requests,
        "errors": errors,
        "tokens": prompt_tokens.saturating_add(completion_tokens),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "last_tool_failure": last_tool_failure,
    })
}

fn window_json(
    totals: &Totals,
    first_token: &Histogram<12>,
    first_content: &Histogram<12>,
    decode_rate: &Histogram<11>,
    sessions: &[serde_json::Value],
    reply_continue: bool,
    sessions_ended_by_tool_failure: u64,
) -> serde_json::Value {
    let mut value = serde_json::json!({
        "requests": totals.requests,
        "errors_total": totals.errors,
        "errors_by_class": totals.errors_by_class.as_json_value(&ERROR_CLASSES),
        "anomalies_total": totals.anomalies,
        "anomalies_by_class": totals.anomalies_by_class.as_json_value(&ANOMALY_CLASSES),
        "tool_turns": totals.tool_turns,
        "tool_failures": totals.tool_failures,
        "tool_failure_share": (totals.tool_turns > 0)
            .then(|| totals.tool_failures as f64 / totals.tool_turns as f64),
        "tool_failures_by_class": totals.tool_failures_by_class.as_json_value(&TOOL_FAILURE_CLASSES),
        "sessions_ended_by_tool_failure": sessions_ended_by_tool_failure,
        "first_token_ms_p50": quantile(first_token, &TTFT_BUCKETS, 0.50).map(|s| s * 1_000.0),
        "first_token_ms_p95": quantile(first_token, &TTFT_BUCKETS, 0.95).map(|s| s * 1_000.0),
        "first_content_ms_p50":
            quantile(first_content, &TTFT_BUCKETS, 0.50).map(|s| s * 1_000.0),
        "first_content_ms_p95":
            quantile(first_content, &TTFT_BUCKETS, 0.95).map(|s| s * 1_000.0),
        "tokens": totals.prompt_tokens.saturating_add(totals.completion_tokens),
        "tokens_per_second_p50":
            quantile(decode_rate, &REQUEST_TOKENS_PER_SECOND_BUCKETS, 0.50),
        "tokens_per_second_p5":
            quantile(decode_rate, &REQUEST_TOKENS_PER_SECOND_BUCKETS, 0.05),
        "cached_share": (totals.prompt_tokens > 0)
            .then(|| totals.cached_tokens as f64 / totals.prompt_tokens as f64),
        "prompt_tokens": totals.prompt_tokens,
        "cached_tokens": totals.cached_tokens,
        "completion_tokens": totals.completion_tokens,
        "turn_resume_hits": totals.turn_resume_hits,
        "sessions": sessions,
    });
    if reply_continue {
        value["reply_continue_hits"] = serde_json::json!(totals.reply_continue_hits);
    }
    value
}

fn write_opt_json_f64(out: &mut String, value: Option<f64>) {
    match value {
        Some(v) => crate::protocols::push_json_f64_str(out, v),
        None => out.push_str("null"),
    }
}

#[allow(clippy::too_many_arguments)]
fn write_window_json(
    out: &mut String,
    totals: &Totals,
    first_token: &Histogram<12>,
    first_content: &Histogram<12>,
    decode_rate: &Histogram<11>,
    sessions: &[SessionRow<'_>],
    reply_continue: bool,
    sessions_ended_by_tool_failure: u64,
) {
    use crate::protocols::push_u64_str;
    out.push_str("{\"requests\":");
    push_u64_str(out, totals.requests);
    out.push_str(",\"errors_total\":");
    push_u64_str(out, totals.errors);
    out.push_str(",\"errors_by_class\":");
    totals.errors_by_class.write_json(&ERROR_CLASSES, out);
    out.push_str(",\"anomalies_total\":");
    push_u64_str(out, totals.anomalies);
    out.push_str(",\"anomalies_by_class\":");
    totals.anomalies_by_class.write_json(&ANOMALY_CLASSES, out);
    out.push_str(",\"tool_turns\":");
    push_u64_str(out, totals.tool_turns);
    out.push_str(",\"tool_failures\":");
    push_u64_str(out, totals.tool_failures);
    out.push_str(",\"tool_failure_share\":");
    write_opt_json_f64(
        out,
        (totals.tool_turns > 0).then(|| totals.tool_failures as f64 / totals.tool_turns as f64),
    );
    out.push_str(",\"tool_failures_by_class\":");
    totals
        .tool_failures_by_class
        .write_json(&TOOL_FAILURE_CLASSES, out);
    out.push_str(",\"sessions_ended_by_tool_failure\":");
    push_u64_str(out, sessions_ended_by_tool_failure);
    out.push_str(",\"first_token_ms_p50\":");
    write_opt_json_f64(
        out,
        quantile(first_token, &TTFT_BUCKETS, 0.50).map(|s| s * 1_000.0),
    );
    out.push_str(",\"first_token_ms_p95\":");
    write_opt_json_f64(
        out,
        quantile(first_token, &TTFT_BUCKETS, 0.95).map(|s| s * 1_000.0),
    );
    out.push_str(",\"first_content_ms_p50\":");
    write_opt_json_f64(
        out,
        quantile(first_content, &TTFT_BUCKETS, 0.50).map(|s| s * 1_000.0),
    );
    out.push_str(",\"first_content_ms_p95\":");
    write_opt_json_f64(
        out,
        quantile(first_content, &TTFT_BUCKETS, 0.95).map(|s| s * 1_000.0),
    );
    out.push_str(",\"tokens\":");
    push_u64_str(
        out,
        totals
            .prompt_tokens
            .saturating_add(totals.completion_tokens),
    );
    out.push_str(",\"tokens_per_second_p50\":");
    write_opt_json_f64(
        out,
        quantile(decode_rate, &REQUEST_TOKENS_PER_SECOND_BUCKETS, 0.50),
    );
    out.push_str(",\"tokens_per_second_p5\":");
    write_opt_json_f64(
        out,
        quantile(decode_rate, &REQUEST_TOKENS_PER_SECOND_BUCKETS, 0.05),
    );
    out.push_str(",\"cached_share\":");
    write_opt_json_f64(
        out,
        (totals.prompt_tokens > 0)
            .then(|| totals.cached_tokens as f64 / totals.prompt_tokens as f64),
    );
    out.push_str(",\"prompt_tokens\":");
    push_u64_str(out, totals.prompt_tokens);
    out.push_str(",\"cached_tokens\":");
    push_u64_str(out, totals.cached_tokens);
    out.push_str(",\"completion_tokens\":");
    push_u64_str(out, totals.completion_tokens);
    out.push_str(",\"turn_resume_hits\":");
    push_u64_str(out, totals.turn_resume_hits);
    out.push_str(",\"sessions\":[");
    for (i, row) in sessions.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        row.write_json(out);
    }
    out.push(']');
    if reply_continue {
        out.push_str(",\"reply_continue_hits\":");
        push_u64_str(out, totals.reply_continue_hits);
    }
    out.push('}');
}

/// The nearest-rank quantile of a cumulative fixed-bucket histogram: the
/// upper bound of the first bucket whose cumulative count reaches the target.
/// An empty histogram is `None`; a sample above the last finite bound reports
/// that bound, because a Prometheus histogram carries no finer value.
fn quantile<const N: usize>(histogram: &Histogram<N>, bounds: &[f64; N], q: f64) -> Option<f64> {
    if histogram.count == 0 {
        return None;
    }
    let target = ((q.clamp(0.0, 1.0) * histogram.count as f64).ceil() as u64).max(1);
    for (count, bound) in histogram.buckets.iter().zip(bounds) {
        if *count >= target {
            return Some(*bound);
        }
    }
    bounds.last().copied()
}

/// Resolve the commit this binary was built from: the compile-time value the
/// build script stamped, then `EMBER_SOURCE_COMMIT`, then `git rev-parse` of the
/// build checkout. The runtime fallbacks exist for a build made outside this
/// checkout; they are anchored to the checkout the crate was compiled in, so a
/// process started inside another repository never reports that repository's
/// HEAD. The digest reports `null` when none resolves.
pub(crate) fn build_commit() -> Option<String> {
    if let Some(commit) = option_env!("EMBER_BUILD_COMMIT") {
        if let Some(commit) = normalize(commit) {
            return Some(commit);
        }
    }
    if let Ok(value) = std::env::var("EMBER_SOURCE_COMMIT") {
        if let Some(commit) = normalize(&value) {
            return Some(commit);
        }
    }
    let output = std::process::Command::new("git")
        .args([
            "-C",
            concat!(env!("CARGO_MANIFEST_DIR"), "/../.."),
            "rev-parse",
            "--verify",
            "HEAD",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    normalize(std::str::from_utf8(&output.stdout).ok()?)
}

fn normalize(value: &str) -> Option<String> {
    let value = value.trim().to_ascii_lowercase();
    (value.len() == 40 && value.bytes().all(|byte| byte.is_ascii_hexdigit())).then_some(value)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::rank_group::DegradeReason;
    use crate::serve::Metrics;
    use crate::serve_log::{RequestExtras, RequestRecord};

    fn record<'a>(
        session: Option<&'a str>,
        prompt: u64,
        cached: u64,
        out: u64,
        ttft_us: u64,
        decode_us: u64,
    ) -> RequestRecord<'a> {
        RequestRecord {
            rank: 0,
            id: "r",
            prompt,
            cached,
            prefill: prompt.saturating_sub(cached),
            prefill_us: 100_000,
            prefill_measured: true,
            join_runnable: 0,
            queue_us: 2_000,
            ttft_us,
            ttft_measured: ttft_us != 0,
            first_content_us: ttft_us,
            first_content_measured: ttft_us != 0,
            out,
            decode_us,
            width_min: 1,
            width_max: 1,
            gate_degrades: 0,
            gate_degrade_reason: None,
            finish: "stop",
            extras: RequestExtras {
                model: "m",
                session,
                reasoning: 0,
                lanes_at_admission: 1,
                lanes_at_finish: 1,
                tool_calls: 0,
                tool_calls_parsed: 0,
                status: 200,
                error_class: None,
                stream_cut: false,
                failure_bundle: None,
                frame_outcome: None,
                frame_markers: 0,
                shape: crate::serve_log::RequestShape::default(),
                ..RequestExtras::answered("m")
            },
            internal: false,
        }
    }

    #[test]
    fn bucket_arithmetic_is_cumulative() {
        let mut histogram: Histogram<4> = Histogram::default();
        let bounds = [1.0, 2.0, 4.0, 8.0];
        histogram.observe(2.5, &bounds);
        assert_eq!(histogram.buckets, [0, 0, 1, 1]);
        assert_eq!(histogram.count, 1);
        histogram.observe(0.5, &bounds);
        assert_eq!(histogram.buckets, [1, 1, 2, 2]);
        assert_eq!(histogram.sum, 3.0);
        assert_eq!(quantile(&histogram, &bounds, 0.5), Some(1.0));
        assert_eq!(quantile(&histogram, &bounds, 0.95), Some(4.0));
        assert_eq!(quantile(&Histogram::default(), &bounds, 0.5), None);
    }

    #[test]
    fn the_digest_reports_first_content_with_the_same_names_as_first_token() {
        let start = Instant::now();
        let mut digest = Digest {
            started: start,
            ..Digest::default()
        };
        // TTFT 150 ms and first content 300 ms: the bucket resolution is the
        // upper bound of the bucket each sample lands in (0.25 s and 0.5 s).
        let mut first = record(Some("content"), 10, 0, 5, 150_000, 0);
        first.first_content_us = 300_000;
        digest.observe(&first, start);
        let boot = &digest.render_json(start)["since_boot"];
        assert_eq!(boot["first_token_ms_p50"], 250.0);
        assert_eq!(boot["first_token_ms_p95"], 250.0);
        assert_eq!(boot["first_content_ms_p50"], 500.0);
        assert_eq!(boot["first_content_ms_p95"], 500.0);
        assert_eq!(boot["tokens"], 15);

        // An unmeasured first content is omitted: 0 must not be observed as a
        // zero-second TTFT, which would move the p50 down a bucket.
        let mut unmeasured = record(Some("content"), 2, 0, 1, 10_000, 0);
        unmeasured.first_content_us = 0;
        digest.observe(&unmeasured, start);
        let boot = &digest.render_json(start)["since_boot"];
        assert_eq!(boot["first_content_ms_p50"], 500.0);
        assert_eq!(boot["tokens"], 18);
    }

    #[test]
    fn request_record_falls_back_to_the_first_token_without_reasoning() {
        let started = Instant::now();
        let mut timing = crate::serve::LaneTiming::default();
        timing.note(2, started + std::time::Duration::from_micros(150_000));
        let timing_default = crate::serve::RequestTiming::default();
        let record = crate::serve::request_record(
            0,
            "r",
            2,
            0,
            2,
            &timing,
            started,
            &timing_default,
            "stop",
            RequestExtras::answered("m"),
            false,
        );
        assert_eq!(record.ttft_us, 150_000);
        assert_eq!(record.first_content_us, 150_000);

        // With reasoning the first token is the preamble, so an unmeasured
        // first content stays 0 instead of borrowing that clock.
        let mut extras = RequestExtras::answered("m");
        extras.reasoning = 10;
        let reasoning = crate::serve::request_record(
            0,
            "r",
            2,
            0,
            2,
            &timing,
            started,
            &timing_default,
            "stop",
            extras,
            false,
        );
        assert_eq!(reasoning.first_content_us, 0);
    }

    #[test]
    fn the_digest_classifies_errors_anomalies_and_sessions() {
        let start = Instant::now();
        let mut digest = Digest {
            started: start,
            ..Digest::default()
        };
        digest.set_boot(DigestBoot {
            model: "m".into(),
            rank: 0,
            degree: 1,
            build_commit: Some("a".repeat(40)),
            flags: serde_json::json!({"exact_continue": true}),
        });
        // alpha: two successful turns, one a cache resume and one an exact
        // reply continuation.
        let mut first = record(Some("alpha"), 1_000, 800, 51, 150_000, 500_000);
        first.extras.reply_continue_hit = true;
        digest.observe(&first, start);
        digest.observe(&record(Some("alpha"), 500, 0, 10, 50_000, 100_000), start);
        // beta: one native-tool error and one cut stream.
        let mut error = record(Some("beta"), 400, 0, 1, 0, 0);
        error.extras.status = 500;
        error.extras.error_class = Some("native_tool_parse");
        error.finish = "error";
        digest.observe(&error, start);
        let mut cut = record(Some("beta"), 300, 200, 2, 100_000, 100_000);
        cut.extras.stream_cut = true;
        cut.extras.error_class = Some("client_gone");
        digest.observe(&cut, start);
        // gamma: an answered turn whose decode gate degraded.
        let mut degraded = record(Some("gamma"), 200, 0, 20, 20_000, 200_000);
        degraded.gate_degrades = 2;
        degraded.gate_degrade_reason = Some(DegradeReason::PipelineSplit);
        digest.observe(&degraded, start);

        let json = digest.render_json(start);
        let boot = &json["since_boot"];
        assert_eq!(boot["requests"], 5);
        assert_eq!(boot["errors_total"], 2);
        assert_eq!(boot["errors_by_class"]["native_tool_parse"], 1);
        assert_eq!(boot["errors_by_class"]["client_gone"], 1);
        assert_eq!(boot["anomalies_total"], 2);
        assert_eq!(boot["anomalies_by_class"]["stream_cut"], 1);
        assert_eq!(boot["anomalies_by_class"]["gate_degrade_pipeline_split"], 1);
        assert_eq!(boot["turn_resume_hits"], 2);
        assert_eq!(boot["reply_continue_hits"], 1);
        assert_eq!(boot["cached_share"], 1000.0 / 2400.0);
        let sessions = boot["sessions"].as_array().expect("sessions");
        assert_eq!(sessions.len(), 3);
        assert_eq!(sessions[0]["name"], "alpha");
        assert_eq!(sessions[0]["requests"], 2);
        assert_eq!(sessions[0]["tokens"], 1_561);
        assert_eq!(sessions[1]["name"], "beta");
        // One minute has not passed, so the hour and boot windows agree.
        assert_eq!(json["last_hour"]["requests"], 5);
    }

    #[test]
    fn the_digest_ratios_failed_tool_turns_and_counts_sessions_they_end() {
        let start = Instant::now();
        let mut digest = Digest {
            started: start,
            ..Digest::default()
        };
        // cell/a: a failed frame, then a successful call, so the session
        // continued and its last turn is not a failure.
        let mut failed = record(Some("cell/a"), 100, 0, 5, 0, 0);
        failed.extras.shape.tools_declared = 2;
        failed.extras.error_class = Some("native_tool_frame_malformed");
        digest.observe(&failed, start);
        let mut call = record(Some("cell/a"), 120, 0, 5, 0, 0);
        call.extras.shape.tools_declared = 2;
        call.extras.tool_calls = 1;
        call.extras.tool_calls_parsed = 1;
        call.finish = "tool_calls";
        digest.observe(&call, start);
        // cell/b: its one turn failed, so the session ended on it.
        let mut ended = record(Some("cell/b"), 80, 0, 1, 0, 0);
        ended.extras.shape.tools_declared = 1;
        ended.extras.error_class = Some("native_tool_stopped_incomplete");
        ended.finish = "length";
        digest.observe(&ended, start);
        // cell/c: a tool turn that answered cleanly, and a prose turn. The
        // denominators are tool turns, not every request.
        let mut prose = record(Some("cell/c"), 50, 0, 2, 0, 0);
        prose.extras.shape.tools_declared = 1;
        digest.observe(&prose, start);
        digest.observe(&record(Some("cell/c"), 30, 0, 2, 0, 0), start);

        let json = digest.render_json(start);
        let boot = &json["since_boot"];
        assert_eq!(boot["tool_turns"], 4);
        assert_eq!(boot["tool_failures"], 2);
        assert_eq!(
            boot["tool_failures_by_class"]["native_tool_frame_malformed"],
            1
        );
        assert_eq!(
            boot["tool_failures_by_class"]["native_tool_stopped_incomplete"],
            1
        );
        assert_eq!(boot["errors_by_class"]["native_tool_stopped_incomplete"], 1);
        assert_eq!(boot["tool_failure_share"], 0.5);
        assert_eq!(boot["sessions_ended_by_tool_failure"], 1);
        let session = |name: &str| {
            boot["sessions"]
                .as_array()
                .expect("sessions")
                .iter()
                .find(|row| row["name"] == name)
                .cloned()
                .expect("the session is top-ranked")
        };
        assert_eq!(session("cell/a")["last_tool_failure"], false);
        assert_eq!(session("cell/b")["last_tool_failure"], true);
        assert_eq!(session("cell/c")["last_tool_failure"], false);
        assert_eq!(json["last_hour"]["tool_turns"], 4);
        assert_eq!(json["last_hour"]["sessions_ended_by_tool_failure"], 1);
        // The boot gauge keeps the last turn's state past the hour ring; the
        // hour gauge only counts sessions with a turn in the window.
        let later = start + std::time::Duration::from_secs(61 * 60);
        let json = digest.render_json(later);
        assert_eq!(json["since_boot"]["sessions_ended_by_tool_failure"], 1);
        assert_eq!(json["last_hour"]["sessions_ended_by_tool_failure"], 0);
        assert_eq!(json["last_hour"]["tool_failures"], 0);
    }

    #[test]
    fn the_last_hour_excludes_older_minutes() {
        let start = Instant::now();
        let mut digest = Digest {
            started: start,
            ..Digest::default()
        };
        digest.observe(&record(Some("old"), 10, 0, 1, 10_000, 0), start);
        let later = start + std::time::Duration::from_secs(61 * 60);
        let mut fresh = record(Some("new"), 20, 0, 2, 20_000, 0);
        fresh.extras.reply_continue_hit = true;
        digest.observe(&fresh, later);
        let json = digest.render_json(later);
        assert_eq!(json["since_boot"]["requests"], 2);
        assert_eq!(json["last_hour"]["requests"], 1);
        assert_eq!(json["last_hour"]["prompt_tokens"], 20);
        assert_eq!(json["last_hour"]["sessions"][0]["name"], "new");
        // The key is omitted when the boot did not enable --exact-continue.
        assert!(json["since_boot"].get("reply_continue_hits").is_none());
    }

    /// The measured cost of the new request-path work: the requested shape,
    /// five `/metrics` histograms and the digest's boot and minute counters.
    /// Run with
    /// `cargo test --release -p ember-cli --bin ember request_observation_cost -- --ignored --nocapture`.
    #[test]
    #[ignore = "CPU cost measurement; run with --release --ignored --nocapture"]
    fn request_observation_cost() {
        let mut metrics = Metrics::default();
        let mut record = record(Some("cost"), 1_000, 800, 51, 150_000, 500_000);
        let body = serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 500,
            "temperature": 0.7,
            "top_p": 0.95,
            "tools": [{"type": "function", "function": {"name": "bash"}}],
            "tool_choice": "auto",
            "stop": ["END"],
            "thinking": {"type": "enabled"},
        });
        let now = Instant::now();
        let runs = 200_000_u32;
        for _ in 0..runs {
            record.extras.shape =
                crate::serve_log::RequestShape::from_body("openai-chat", &body, None);
            super::super::metrics::record_request(&mut metrics, &record);
            metrics.digest.observe(&record, now);
        }
        let elapsed = now.elapsed();
        println!(
            "request observation: {:.1} ns/request over {runs} runs ({elapsed:?})",
            elapsed.as_nanos() as f64 / f64::from(runs)
        );
    }

    #[test]
    fn session_names_are_bounded_and_evict_the_weakest() {
        let start = Instant::now();
        let mut digest = Digest {
            started: start,
            ..Digest::default()
        };
        let long = "x".repeat(MAX_SESSION_NAME_BYTES + 10);
        digest.observe(&record(Some(&long), 1, 0, 1, 0, 0), start);
        digest.observe(&record(Some("short"), 1, 0, 1, 0, 0), start);
        assert_eq!(digest.sessions.len(), 2);
        assert!(
            digest
                .sessions
                .keys()
                .any(|name| name.len() == MAX_SESSION_NAME_BYTES),
            "the long name is truncated to the bound"
        );
        for index in 0..MAX_DIGEST_SESSIONS {
            let name = format!("s{index}");
            digest.observe(&record(Some(&name), 1, 0, 1, 0, 0), start);
        }
        assert_eq!(digest.sessions.len(), MAX_DIGEST_SESSIONS);
        digest.sessions.assert_invariants();
    }

    #[test]
    fn lazy_session_ring_handles_rollover_wrap_and_idle_hour_gaps() {
        let start = Instant::now();
        let mut digest = Digest {
            started: start,
            ..Digest::default()
        };
        let mut fail_a = record(Some("alpha"), 100, 0, 10, 50_000, 100_000);
        fail_a.extras.error_class = Some("native_tool_parse");
        let ok_b = record(Some("beta"), 200, 50, 20, 50_000, 100_000);

        // Minute 0: alpha fails, beta succeeds.
        digest.observe(&fail_a, start);
        digest.observe(&ok_b, start);

        // Minute 60 (exact slot-0 wrap-around): only beta writes. Alpha's stale
        // minute-0 slot must NOT leak into the last_hour window at minute 60.
        let m60 = start + std::time::Duration::from_secs(60 * 60 + 1);
        digest.observe(&ok_b, m60);
        let j60 = digest.render_json(m60);
        assert_eq!(j60["last_hour"]["requests"], 1);
        assert_eq!(j60["last_hour"]["sessions_ended_by_tool_failure"], 0);
        let hour_sessions = j60["last_hour"]["sessions"].as_array().unwrap();
        assert_eq!(hour_sessions.len(), 1);
        assert_eq!(hour_sessions[0]["name"], "beta");
        assert_eq!(hour_sessions[0]["requests"], 1);
        // Boot window still remembers alpha's failure and both sessions.
        assert_eq!(j60["since_boot"]["sessions_ended_by_tool_failure"], 1);

        // Minute 140 (> 60-minute idle gap): alpha writes a clean turn.
        let m140 = start + std::time::Duration::from_secs(140 * 60 + 1);
        let ok_a = record(Some("alpha"), 80, 0, 8, 50_000, 100_000);
        digest.observe(&ok_a, m140);
        let j140 = digest.render_json(m140);
        assert_eq!(j140["last_hour"]["requests"], 1);
        assert_eq!(j140["last_hour"]["sessions_ended_by_tool_failure"], 0);
        assert_eq!(j140["since_boot"]["sessions_ended_by_tool_failure"], 0);
        let s140 = j140["last_hour"]["sessions"].as_array().unwrap();
        assert_eq!(s140.len(), 1);
        assert_eq!(s140[0]["name"], "alpha");
        assert_eq!(s140[0]["requests"], 1);
        digest.sessions.assert_invariants();
    }

    #[test]
    fn direct_digest_render_json_string_matches_dom_byte_for_byte() {
        let start = Instant::now();
        // 1. Empty default digest.
        let empty = Digest {
            started: start,
            ..Digest::default()
        };
        assert_eq!(
            empty.render_json_string(start),
            empty.render_json(start).to_string(),
            "empty digest JSON parity"
        );

        // 2. Populated 60-minute, 256-session digest with ties, special chars,
        // errors, anomalies, tool failures, and both exact_continue settings.
        for (exact_continue, commit) in [
            (false, None),
            (
                true,
                Some("0123456789abcdef0123456789abcdef01234567".to_string()),
            ),
        ] {
            let mut digest = Digest {
                started: start,
                ..Digest::default()
            };
            digest.set_boot(DigestBoot {
                model: "deepseek-v4.1\"quote\\test".to_string(),
                rank: 0,
                degree: 4,
                build_commit: commit,
                flags: serde_json::json!({
                    "exact_continue": exact_continue,
                    "max_batch": 32,
                    "alpha": 1.0,
                    "tags": ["a", "b\nc"],
                    "note": null,
                }),
            });
            for i in 0..MAX_DIGEST_SESSIONS {
                let name = if i == 0 {
                    "sess\"quoted\\line\n0".to_string()
                } else {
                    format!("session-{i:03}")
                };
                let reps = match i % 16 {
                    0 => 5,
                    1 => 5, // deliberate tie to verify deterministic tie-break
                    2 => 4,
                    3 => 3,
                    _ => 1,
                };
                for r in 0..reps {
                    let t = start + std::time::Duration::from_secs(((i + r) as u64 % 60) * 60 + 5);
                    let mut rec = record(
                        Some(&name),
                        4096 + (i as u64) * 16,
                        if r > 0 { 3072 } else { 0 },
                        64 + (r as u64) * 8,
                        25_000 + (i as u64) * 500,
                        150_000 + (r as u64) * 10_000,
                    );
                    rec.extras.shape.tools_declared = if i % 2 == 0 { 12 } else { 0 };
                    rec.extras.reply_continue_hit = exact_continue && r > 0;
                    if i % 11 == 0 && r == reps - 1 {
                        rec.extras.error_class = Some("native_tool_parse");
                        rec.extras.status = 500;
                    } else if i % 17 == 0 {
                        rec.extras.status = 429;
                    }
                    if i % 13 == 0 {
                        rec.extras.stream_cut = true;
                        rec.gate_degrades = 1;
                        rec.gate_degrade_reason = Some(DegradeReason::RoundSplit);
                    }
                    digest.observe(&rec, t);
                }
            }
            digest.sessions.assert_invariants();
            let now = start + std::time::Duration::from_secs(59 * 60 + 30);
            assert_eq!(
                digest.render_json_string(now),
                digest.render_json(now).to_string(),
                "populated digest JSON parity (exact_continue={exact_continue})"
            );
        }
    }

    // ---- Verbatim pre-change reference oracle for differential parity ----

    fn legacy_error_class(record: &RequestRecord<'_>) -> Option<&'static str> {
        let class = match record.extras.error_class {
            Some("native_tool_parse") => Some("native_tool_parse"),
            Some("native_tool_incomplete") => Some("native_tool_incomplete"),
            Some("native_tool_frame_malformed") => Some("native_tool_frame_malformed"),
            Some("native_tool_undeclared") => Some("native_tool_undeclared"),
            Some("tool_frame_unstructured_as_text") => Some("tool_frame_unstructured_as_text"),
            Some("tool_frame_undeclared_as_text") => Some("tool_frame_undeclared_as_text"),
            Some("native_tool_malformed") => Some("native_tool_malformed"),
            Some("native_tool_capped") => Some("native_tool_capped"),
            Some("native_tool_stopped_incomplete") => Some("native_tool_stopped_incomplete"),
            Some("terminal_error") => Some("terminal_error"),
            Some("client_gone") => Some("client_gone"),
            Some(_) => Some("other"),
            None => None,
        };
        class.or_else(|| {
            (record.extras.status >= 400).then_some(match record.extras.status {
                400 => "http_400",
                401 => "http_401",
                403 => "http_403",
                404 => "http_404",
                408 => "http_408",
                409 => "http_409",
                413 => "http_413",
                422 => "http_422",
                429 => "http_429",
                500 => "http_500",
                502 => "http_502",
                503 => "http_503",
                504 => "http_504",
                _ => "http_error",
            })
        })
    }

    fn legacy_tool_failure_class(record: &RequestRecord<'_>) -> Option<&'static str> {
        match record.extras.error_class {
            Some("native_tool_parse") => Some("native_tool_parse"),
            Some("native_tool_incomplete") => Some("native_tool_incomplete"),
            Some("native_tool_frame_malformed") => Some("native_tool_frame_malformed"),
            Some("native_tool_undeclared") => Some("native_tool_undeclared"),
            Some("native_tool_malformed") => Some("native_tool_malformed"),
            Some("native_tool_capped") => Some("native_tool_capped"),
            Some("native_tool_stopped_incomplete") => Some("native_tool_stopped_incomplete"),
            Some("tool_frame_undeclared_as_text") => Some("tool_frame_undeclared_as_text"),
            _ => None,
        }
    }

    fn legacy_anomaly_classes(record: &RequestRecord<'_>) -> ([&'static str; 2], usize) {
        let mut classes = [""; 2];
        let mut count = 0;
        if record.extras.stream_cut {
            classes[count] = "stream_cut";
            count += 1;
        }
        if record.gate_degrades > 0 {
            classes[count] = match record.gate_degrade_reason {
                Some(DegradeReason::PipelineSplit) => "gate_degrade_pipeline_split",
                Some(DegradeReason::RoundSplit) => "gate_degrade_round_split",
                Some(DegradeReason::NoSpeculativeRound) => "gate_degrade_no_speculative_round",
                Some(DegradeReason::WorkSplit) => "gate_degrade_work_split",
                None => "gate_degrade_unknown",
            };
            count += 1;
        }
        (classes, count)
    }

    fn legacy_truncate_name(name: &str) -> String {
        let mut end = 0;
        for (at, ch) in name.char_indices() {
            if at + ch.len_utf8() > MAX_SESSION_NAME_BYTES {
                break;
            }
            end = at + ch.len_utf8();
        }
        name[..end].to_string()
    }

    #[derive(Clone)]
    struct LegacySessionTotals {
        requests: u64,
        errors: u64,
        prompt_tokens: u64,
        completion_tokens: u64,
        last_tool_failure: bool,
        minutes: [SessionMinute; DIGEST_MINUTES],
        slot_minute: [u64; DIGEST_MINUTES],
    }

    impl Default for LegacySessionTotals {
        fn default() -> Self {
            Self {
                requests: 0,
                errors: 0,
                prompt_tokens: 0,
                completion_tokens: 0,
                last_tool_failure: false,
                minutes: [SessionMinute::default(); DIGEST_MINUTES],
                slot_minute: [u64::MAX; DIGEST_MINUTES],
            }
        }
    }

    #[derive(Clone, Default)]
    struct LegacyTotals {
        requests: u64,
        prompt_tokens: u64,
        cached_tokens: u64,
        completion_tokens: u64,
        errors: u64,
        anomalies: u64,
        tool_turns: u64,
        tool_failures: u64,
        tool_failures_by_class: BTreeMap<&'static str, u64>,
        turn_resume_hits: u64,
        reply_continue_hits: u64,
        errors_by_class: BTreeMap<&'static str, u64>,
        anomalies_by_class: BTreeMap<&'static str, u64>,
    }

    impl LegacyTotals {
        fn add(
            &mut self,
            record: &RequestRecord<'_>,
            error: Option<&'static str>,
            anomalies: &[&'static str],
        ) {
            self.requests = self.requests.saturating_add(1);
            if record.extras.shape.tools_declared > 0 {
                self.tool_turns = self.tool_turns.saturating_add(1);
            }
            if let Some(class) = legacy_tool_failure_class(record) {
                self.tool_failures = self.tool_failures.saturating_add(1);
                *self.tool_failures_by_class.entry(class).or_insert(0) += 1;
            }
            self.prompt_tokens = self.prompt_tokens.saturating_add(record.prompt);
            self.cached_tokens = self.cached_tokens.saturating_add(record.cached);
            self.completion_tokens = self.completion_tokens.saturating_add(record.out);
            if record.cached > 0 {
                self.turn_resume_hits = self.turn_resume_hits.saturating_add(1);
            }
            if record.extras.reply_continue_hit {
                self.reply_continue_hits = self.reply_continue_hits.saturating_add(1);
            }
            if let Some(class) = error {
                self.errors = self.errors.saturating_add(1);
                *self.errors_by_class.entry(class).or_insert(0) += 1;
            }
            for class in anomalies {
                self.anomalies = self.anomalies.saturating_add(1);
                *self.anomalies_by_class.entry(*class).or_insert(0) += 1;
            }
        }

        fn merge(&mut self, other: &Self) {
            self.requests = self.requests.saturating_add(other.requests);
            self.prompt_tokens = self.prompt_tokens.saturating_add(other.prompt_tokens);
            self.cached_tokens = self.cached_tokens.saturating_add(other.cached_tokens);
            self.completion_tokens = self
                .completion_tokens
                .saturating_add(other.completion_tokens);
            self.errors = self.errors.saturating_add(other.errors);
            self.anomalies = self.anomalies.saturating_add(other.anomalies);
            self.tool_turns = self.tool_turns.saturating_add(other.tool_turns);
            self.tool_failures = self.tool_failures.saturating_add(other.tool_failures);
            for (class, count) in &other.tool_failures_by_class {
                *self.tool_failures_by_class.entry(*class).or_insert(0) += count;
            }
            self.turn_resume_hits = self.turn_resume_hits.saturating_add(other.turn_resume_hits);
            self.reply_continue_hits = self
                .reply_continue_hits
                .saturating_add(other.reply_continue_hits);
            for (class, count) in &other.errors_by_class {
                *self.errors_by_class.entry(*class).or_insert(0) += count;
            }
            for (class, count) in &other.anomalies_by_class {
                *self.anomalies_by_class.entry(*class).or_insert(0) += count;
            }
        }
    }

    #[derive(Clone, Default)]
    struct LegacyMinuteWindow {
        totals: LegacyTotals,
        first_token_seconds: Histogram<12>,
        first_content_seconds: Histogram<12>,
        decode_tokens_per_second: Histogram<11>,
    }

    /// Reference differential oracle modeling the pre-`#2296` `BTreeMap`-backed
    /// `Digest` implementation at base revision `edb5111ef18a5f13adad056783b6db4164e22dbd`.
    ///
    /// Note: this oracle uses `sort_unstable_by` + `truncate` for top-session
    /// selection whereas the deleted pre-`#2296` code used `select_nth_unstable_by`
    /// followed by `sort_unstable_by`; both produce identical orderings for unique
    /// truncated session keys.
    struct LegacyDigest {
        started: Instant,
        minute: u64,
        boot: LegacyTotals,
        boot_first_token_seconds: Histogram<12>,
        boot_first_content_seconds: Histogram<12>,
        boot_decode_tokens_per_second: Histogram<11>,
        minutes: [LegacyMinuteWindow; DIGEST_MINUTES],
        minute_of_slot: [u64; DIGEST_MINUTES],
        sessions: BTreeMap<String, LegacySessionTotals>,
        boot_info: DigestBoot,
    }

    impl LegacyDigest {
        fn new(started: Instant, boot_info: DigestBoot) -> Self {
            Self {
                started,
                minute: 0,
                boot: LegacyTotals::default(),
                boot_first_token_seconds: Histogram::default(),
                boot_first_content_seconds: Histogram::default(),
                boot_decode_tokens_per_second: Histogram::default(),
                minutes: std::array::from_fn(|_| LegacyMinuteWindow::default()),
                minute_of_slot: [u64::MAX; DIGEST_MINUTES],
                sessions: BTreeMap::new(),
                boot_info,
            }
        }

        fn minute_at(&self, now: Instant) -> u64 {
            now.saturating_duration_since(self.started).as_secs() / 60
        }

        fn advance(&mut self, minute: u64) {
            if minute != self.minute {
                let gap = minute.saturating_sub(self.minute);
                if gap >= DIGEST_MINUTES as u64 {
                    for slot in 0..DIGEST_MINUTES {
                        self.minutes[slot] = LegacyMinuteWindow::default();
                        self.minute_of_slot[slot] = u64::MAX;
                    }
                } else {
                    for advancing in (self.minute + 1)..=minute {
                        let slot = (advancing % DIGEST_MINUTES as u64) as usize;
                        self.minutes[slot] = LegacyMinuteWindow::default();
                        self.minute_of_slot[slot] = advancing;
                    }
                }
                self.minute = minute;
            }
            let slot = (minute % DIGEST_MINUTES as u64) as usize;
            if self.minute_of_slot[slot] != minute {
                self.minutes[slot] = LegacyMinuteWindow::default();
                self.minute_of_slot[slot] = minute;
            }
        }

        fn observe(&mut self, record: &RequestRecord<'_>, now: Instant) {
            let minute = self.minute_at(now);
            self.advance(minute);
            let error = legacy_error_class(record);
            let (anomaly_classes, anomaly_count) = legacy_anomaly_classes(record);
            let anomalies = &anomaly_classes[..anomaly_count];
            self.boot.add(record, error, anomalies);
            if let Some(ttft_ms) = record_ttft_ms(record) {
                self.boot_first_token_seconds
                    .observe(ttft_ms / 1000.0, &TTFT_BUCKETS);
            }
            if record.out > 0 && record.first_content_us > 0 {
                self.boot_first_content_seconds
                    .observe(record.first_content_us as f64 / 1_000_000.0, &TTFT_BUCKETS);
            }
            if let Some(rate) = record.decode_tokens_per_second() {
                self.boot_decode_tokens_per_second
                    .observe(rate, &REQUEST_TOKENS_PER_SECOND_BUCKETS);
            }
            let slot = (minute % DIGEST_MINUTES as u64) as usize;
            let window = &mut self.minutes[slot];
            window.totals.add(record, error, anomalies);
            if let Some(ttft_ms) = record_ttft_ms(record) {
                window
                    .first_token_seconds
                    .observe(ttft_ms / 1000.0, &TTFT_BUCKETS);
            }
            if record.out > 0 && record.first_content_us > 0 {
                window
                    .first_content_seconds
                    .observe(record.first_content_us as f64 / 1_000_000.0, &TTFT_BUCKETS);
            }
            if let Some(rate) = record.decode_tokens_per_second() {
                window
                    .decode_tokens_per_second
                    .observe(rate, &REQUEST_TOKENS_PER_SECOND_BUCKETS);
            }
            let Some(name) = record.extras.session.filter(|n| !n.is_empty()) else {
                return;
            };
            let key = if name.len() <= MAX_SESSION_NAME_BYTES {
                std::borrow::Cow::Borrowed(name)
            } else {
                std::borrow::Cow::Owned(legacy_truncate_name(name))
            };
            let tool_failure = legacy_tool_failure_class(record).is_some();
            let session = match self.sessions.get_mut(key.as_ref()) {
                Some(session) => session,
                None => {
                    if self.sessions.len() >= MAX_DIGEST_SESSIONS {
                        let victim = self
                            .sessions
                            .iter()
                            .min_by(|(ln, l), (rn, r)| {
                                l.requests.cmp(&r.requests).then_with(|| ln.cmp(rn))
                            })
                            .map(|(n, _)| n.clone());
                        if let Some(victim) = victim {
                            self.sessions.remove(&victim);
                        }
                    }
                    let key = key.into_owned();
                    self.sessions
                        .insert(key.clone(), LegacySessionTotals::default());
                    self.sessions.get_mut(&key).unwrap()
                }
            };
            session.requests = session.requests.saturating_add(1);
            session.errors = session.errors.saturating_add(u64::from(error.is_some()));
            session.prompt_tokens = session.prompt_tokens.saturating_add(record.prompt);
            session.completion_tokens = session.completion_tokens.saturating_add(record.out);
            session.last_tool_failure = tool_failure;
            if session.slot_minute[slot] != minute {
                session.minutes[slot] = SessionMinute::default();
                session.slot_minute[slot] = minute;
            }
            let m = &mut session.minutes[slot];
            m.requests = m.requests.saturating_add(1);
            m.errors = m.errors.saturating_add(u64::from(error.is_some()));
            m.prompt_tokens = m.prompt_tokens.saturating_add(record.prompt);
            m.completion_tokens = m.completion_tokens.saturating_add(record.out);
            m.last_tool_failure = tool_failure;
        }

        fn render_json(&self, now: Instant) -> serde_json::Value {
            fn legacy_class_json(classes: &BTreeMap<&'static str, u64>) -> serde_json::Value {
                let mut map = serde_json::Map::new();
                for (class, count) in classes {
                    map.insert((*class).to_string(), serde_json::json!(count));
                }
                serde_json::Value::Object(map)
            }
            fn legacy_window_json(
                totals: &LegacyTotals,
                ft: &Histogram<12>,
                fc: &Histogram<12>,
                dr: &Histogram<11>,
                sessions: &[serde_json::Value],
                reply_continue: bool,
                ended: u64,
            ) -> serde_json::Value {
                let mut value = serde_json::json!({
                    "requests": totals.requests,
                    "errors_total": totals.errors,
                    "errors_by_class": legacy_class_json(&totals.errors_by_class),
                    "anomalies_total": totals.anomalies,
                    "anomalies_by_class": legacy_class_json(&totals.anomalies_by_class),
                    "tool_turns": totals.tool_turns,
                    "tool_failures": totals.tool_failures,
                    "tool_failure_share": (totals.tool_turns > 0)
                        .then(|| totals.tool_failures as f64 / totals.tool_turns as f64),
                    "tool_failures_by_class": legacy_class_json(&totals.tool_failures_by_class),
                    "sessions_ended_by_tool_failure": ended,
                    "first_token_ms_p50": quantile(ft, &TTFT_BUCKETS, 0.50).map(|s| s * 1_000.0),
                    "first_token_ms_p95": quantile(ft, &TTFT_BUCKETS, 0.95).map(|s| s * 1_000.0),
                    "first_content_ms_p50": quantile(fc, &TTFT_BUCKETS, 0.50).map(|s| s * 1_000.0),
                    "first_content_ms_p95": quantile(fc, &TTFT_BUCKETS, 0.95).map(|s| s * 1_000.0),
                    "tokens": totals.prompt_tokens.saturating_add(totals.completion_tokens),
                    "tokens_per_second_p50": quantile(dr, &REQUEST_TOKENS_PER_SECOND_BUCKETS, 0.50),
                    "tokens_per_second_p5": quantile(dr, &REQUEST_TOKENS_PER_SECOND_BUCKETS, 0.05),
                    "cached_share": (totals.prompt_tokens > 0)
                        .then(|| totals.cached_tokens as f64 / totals.prompt_tokens as f64),
                    "prompt_tokens": totals.prompt_tokens,
                    "cached_tokens": totals.cached_tokens,
                    "completion_tokens": totals.completion_tokens,
                    "turn_resume_hits": totals.turn_resume_hits,
                    "sessions": sessions,
                });
                if reply_continue {
                    value["reply_continue_hits"] = serde_json::json!(totals.reply_continue_hits);
                }
                value
            }

            let current = self.minute_at(now);
            let mut hour = LegacyMinuteWindow::default();
            for slot in 0..DIGEST_MINUTES {
                let tag = self.minute_of_slot[slot];
                if tag == u64::MAX || tag > current || tag + DIGEST_MINUTES as u64 <= current {
                    continue;
                }
                let window = &self.minutes[slot];
                if window.totals.requests == 0 {
                    continue;
                }
                hour.totals.merge(&window.totals);
                hour.first_token_seconds.absorb(&window.first_token_seconds);
                hour.first_content_seconds
                    .absorb(&window.first_content_seconds);
                hour.decode_tokens_per_second
                    .absorb(&window.decode_tokens_per_second);
            }
            let reply_continue = self
                .boot_info
                .flags
                .get("exact_continue")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false);
            let mut boot_rows: Vec<SessionRow<'_>> = self
                .sessions
                .iter()
                .map(|(name, s)| SessionRow {
                    name: name.as_str(),
                    requests: s.requests,
                    errors: s.errors,
                    prompt_tokens: s.prompt_tokens,
                    completion_tokens: s.completion_tokens,
                    last_tool_failure: s.last_tool_failure,
                })
                .collect();
            boot_rows.sort_unstable_by(cmp_top_session);
            boot_rows.truncate(TOP_SESSIONS);
            let boot_sessions: Vec<serde_json::Value> =
                boot_rows.into_iter().map(SessionRow::into_json).collect();
            let boot_ended = self
                .sessions
                .values()
                .filter(|s| s.last_tool_failure)
                .count() as u64;

            let mut hour_rows = Vec::new();
            let mut hour_ended = 0_u64;
            for (name, session) in &self.sessions {
                let mut requests = 0_u64;
                let mut errors = 0_u64;
                let mut prompt = 0_u64;
                let mut completion = 0_u64;
                let mut last: Option<(u64, bool)> = None;
                for slot in 0..DIGEST_MINUTES {
                    let tag = self.minute_of_slot[slot];
                    if tag == u64::MAX || tag > current || tag + DIGEST_MINUTES as u64 <= current {
                        continue;
                    }
                    if session.slot_minute[slot] != tag {
                        continue;
                    }
                    let m = session.minutes[slot];
                    if m.requests == 0 {
                        continue;
                    }
                    requests = requests.saturating_add(m.requests);
                    errors = errors.saturating_add(m.errors);
                    prompt = prompt.saturating_add(m.prompt_tokens);
                    completion = completion.saturating_add(m.completion_tokens);
                    if last.is_none_or(|(seen, _)| tag > seen) {
                        last = Some((tag, m.last_tool_failure));
                    }
                }
                if requests > 0 {
                    let last_failure = last.is_some_and(|(_, failed)| failed);
                    if last_failure {
                        hour_ended += 1;
                    }
                    hour_rows.push(SessionRow {
                        name: name.as_str(),
                        requests,
                        errors,
                        prompt_tokens: prompt,
                        completion_tokens: completion,
                        last_tool_failure: last_failure,
                    });
                }
            }
            hour_rows.sort_unstable_by(cmp_top_session);
            hour_rows.truncate(TOP_SESSIONS);
            let hour_sessions: Vec<serde_json::Value> =
                hour_rows.into_iter().map(SessionRow::into_json).collect();

            serde_json::json!({
                "schema": "ember-digest/1",
                "since_boot": legacy_window_json(
                    &self.boot,
                    &self.boot_first_token_seconds,
                    &self.boot_first_content_seconds,
                    &self.boot_decode_tokens_per_second,
                    &boot_sessions,
                    reply_continue,
                    boot_ended,
                ),
                "last_hour": legacy_window_json(
                    &hour.totals,
                    &hour.first_token_seconds,
                    &hour.first_content_seconds,
                    &hour.decode_tokens_per_second,
                    &hour_sessions,
                    reply_continue,
                    hour_ended,
                ),
                "boot": {
                    "model": self.boot_info.model,
                    "rank": self.boot_info.rank,
                    "degree": self.boot_info.degree,
                    "build_commit": self.boot_info.build_commit,
                    "flags": self.boot_info.flags,
                },
                "bounds": {
                    "minutes": DIGEST_MINUTES,
                    "sessions": MAX_DIGEST_SESSIONS,
                    "session_name_bytes": MAX_SESSION_NAME_BYTES,
                },
            })
        }
    }

    #[test]
    fn class_tables_are_strictly_sorted_and_match_legacy_classifiers() {
        assert!(ERROR_CLASSES.windows(2).all(|w| w[0] < w[1]));
        assert!(TOOL_FAILURE_CLASSES.windows(2).all(|w| w[0] < w[1]));
        assert!(ANOMALY_CLASSES.windows(2).all(|w| w[0] < w[1]));

        let all_error_classes = [
            None,
            Some("native_tool_parse"),
            Some("native_tool_incomplete"),
            Some("native_tool_frame_malformed"),
            Some("native_tool_undeclared"),
            Some("tool_frame_unstructured_as_text"),
            Some("tool_frame_undeclared_as_text"),
            Some("native_tool_malformed"),
            Some("native_tool_capped"),
            Some("native_tool_stopped_incomplete"),
            Some("terminal_error"),
            Some("client_gone"),
            Some("custom_future_class"),
        ];
        let statuses = [
            200, 399, 400, 401, 402, 403, 404, 408, 409, 413, 418, 422, 429, 500, 501, 502, 503,
            504, 599,
        ];
        for err_class in all_error_classes {
            for status in statuses {
                let mut rec = record(Some("s"), 10, 0, 1, 1000, 1000);
                rec.extras.error_class = err_class;
                rec.extras.status = status;
                let (e_idx, tf_idx) = classify_error_and_tool_failure(&rec);
                assert_eq!(
                    e_idx.map(|i| ERROR_CLASSES[i]),
                    legacy_error_class(&rec),
                    "error mismatch for ({err_class:?}, {status})"
                );
                assert_eq!(
                    tf_idx.map(|i| TOOL_FAILURE_CLASSES[i]),
                    legacy_tool_failure_class(&rec),
                    "tool failure mismatch for ({err_class:?}, {status})"
                );
            }
        }

        let reasons = [
            None,
            Some(DegradeReason::PipelineSplit),
            Some(DegradeReason::RoundSplit),
            Some(DegradeReason::NoSpeculativeRound),
            Some(DegradeReason::WorkSplit),
        ];
        for stream_cut in [false, true] {
            for gate_degrades in [0_u32, 1, 3] {
                for reason in reasons {
                    let mut rec = record(Some("s"), 10, 0, 1, 1000, 1000);
                    rec.extras.stream_cut = stream_cut;
                    rec.gate_degrades = gate_degrades;
                    rec.gate_degrade_reason = reason;
                    let mask = anomaly_mask(&rec);
                    let mut got = Vec::new();
                    let mut m = mask;
                    while m != 0 {
                        let i = m.trailing_zeros() as usize;
                        m &= m - 1;
                        got.push(ANOMALY_CLASSES[i]);
                    }
                    let (arr, n) = legacy_anomaly_classes(&rec);
                    let mut want: Vec<&str> = arr[..n].to_vec();
                    want.sort_unstable();
                    assert_eq!(got, want);
                }
            }
        }
    }

    #[test]
    fn truncated_name_matches_legacy_char_walk_on_utf8_boundaries() {
        for pad in 58..=68 {
            for tail in ["a", "é", "東", "🐋", "aé東🐋tail"] {
                let s = format!("{}{tail}", "x".repeat(pad));
                assert_eq!(
                    truncated_name(&s),
                    legacy_truncate_name(&s),
                    "pad={pad} tail={tail}"
                );
            }
        }
    }

    #[test]
    fn randomized_differential_parity_against_legacy_digest() {
        let start = Instant::now();
        let boot = DigestBoot {
            model: "DeepSeek-V4.1-Flash".to_string(),
            rank: 2,
            degree: 4,
            build_commit: Some("abcdef0123456789abcdef0123456789abcdef01".to_string()),
            flags: serde_json::json!({"exact_continue": true, "batch": 256}),
        };
        let mut fast = Digest {
            started: start,
            ..Digest::default()
        };
        fast.set_boot(boot.clone());
        let mut legacy = LegacyDigest::new(start, boot);

        // Pool of 420 sessions including short names, ties, special JSON chars,
        // and >64B multibyte UTF-8 names that collide after truncation.
        let mut names = Vec::with_capacity(420);
        for i in 0..380 {
            names.push(format!("sess-{i:04}"));
        }
        for i in 0..20 {
            names.push(format!(
                "long-prefix-session-name-boundary-check-0123456789-abcdef-é東🐋-extra-{i}"
            ));
        }
        for i in 0..20 {
            names.push(format!("q\"\\n\t-{i:02}"));
        }

        let err_pool: [Option<&str>; 16] = [
            None,
            None,
            None,
            None,
            Some("native_tool_parse"),
            Some("native_tool_incomplete"),
            Some("native_tool_frame_malformed"),
            Some("native_tool_undeclared"),
            Some("tool_frame_unstructured_as_text"),
            Some("tool_frame_undeclared_as_text"),
            Some("native_tool_malformed"),
            Some("native_tool_capped"),
            Some("native_tool_stopped_incomplete"),
            Some("terminal_error"),
            Some("client_gone"),
            Some("unlisted_class"),
        ];
        let statuses = [200, 200, 400, 404, 429, 500, 503, 520];
        let reasons = [
            None,
            Some(DegradeReason::PipelineSplit),
            Some(DegradeReason::RoundSplit),
            Some(DegradeReason::NoSpeculativeRound),
            Some(DegradeReason::WorkSplit),
        ];

        let mut seed = 0x1234_5678_9abc_def0_u64;
        let mut current_minute = 0_u64;
        for step in 0..6_000_u64 {
            seed ^= seed >> 12;
            seed ^= seed << 25;
            seed ^= seed >> 27;
            let r = seed.wrapping_mul(0x2545_f491_4f6c_dd1d);

            // Advance time monotonically with occasional small steps, 1-min ticks,
            // exact 60-min wraps, and >60-min idle gaps.
            match r & 511 {
                0 => current_minute += 75,
                1..=3 => current_minute += 60,
                4..=35 => current_minute += 1,
                _ => {}
            }
            let now = start + std::time::Duration::from_secs(current_minute * 60 + (r % 59));

            let session = match (r >> 9) & 31 {
                0 => None,
                1 => Some(""),
                _ => Some(names[((r >> 14) as usize) % names.len()].as_str()),
            };
            let out = (r >> 24) & 63;
            let mut rec = record(
                session,
                128 + ((r >> 30) & 2047),
                if (r & 4) != 0 { 64 } else { 0 },
                out,
                if out > 0 {
                    5_000 + ((r >> 40) & 500_000)
                } else {
                    0
                },
                if out > 0 {
                    50_000 + ((r >> 44) & 500_000)
                } else {
                    0
                },
            );
            rec.first_content_us = if (r & 8) != 0 { rec.ttft_us + 2_000 } else { 0 };
            rec.extras.shape.tools_declared = if (r & 16) != 0 { 4 } else { 0 };
            rec.extras.reply_continue_hit = (r & 32) != 0;
            rec.extras.error_class = err_pool[((r >> 48) as usize) & 15];
            rec.extras.status = statuses[((r >> 52) as usize) & 7];
            rec.extras.stream_cut = ((r >> 55) & 7) == 0;
            if ((r >> 58) & 7) == 0 {
                rec.gate_degrades = 1 + ((r >> 61) as u32 & 3);
                rec.gate_degrade_reason = reasons[((r >> 60) as usize) % reasons.len()];
            }

            fast.observe(&rec, now);
            legacy.observe(&rec, now);

            if step % 250 == 249 || step == 5_999 {
                fast.sessions.assert_invariants();
                let want_json = legacy.render_json(now);
                let got_json = fast.render_json(now);
                let got_str = fast.render_json_string(now);
                assert_eq!(got_json, want_json, "DOM mismatch at step {step}");
                assert_eq!(
                    got_str,
                    want_json.to_string(),
                    "JSON string mismatch at step {step}"
                );
            }
        }
    }

    /// High-concurrency off-card CPU A/B benchmark covering C256 steady-state
    /// `observe`, C512 continuous-churn eviction (`MAX_DIGEST_SESSIONS = 256`),
    /// long UTF-8 session-name truncation, and 60-minute `render_json_string`.
    #[test]
    #[ignore = "CPU A/B benchmark; run with --release --ignored --nocapture --test-threads=1"]
    fn bench_digest_high_concurrency_ab() {
        fn fnv1a64(bytes: &[u8]) -> u64 {
            let mut h = 0xcbf2_9ce4_8422_2325_u64;
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
            h
        }

        fn make_boot() -> DigestBoot {
            DigestBoot {
                model: "DeepSeek-V4.1-Flash".to_string(),
                rank: 0,
                degree: 4,
                build_commit: Some("0123456789abcdef0123456789abcdef01234567".to_string()),
                flags: serde_json::json!({"exact_continue": true, "max_batch": 256}),
            }
        }

        let start = Instant::now();

        // 1. C256 steady-state observe (256 sessions, 200k requests, mixed classes).
        let steady_names: Vec<String> =
            (0..256).map(|i| format!("session-steady-{i:04}")).collect();
        let t0 = Instant::now();
        let mut d_steady = Digest {
            started: start,
            ..Digest::default()
        };
        d_steady.set_boot(make_boot());
        let mut x = 0x9e37_79b9_7f4a_7c15_u64;
        for step in 0..200_000_u64 {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            let r = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
            let s_idx = (r as usize) & 255;
            let minute = (step / 3_500) % 60;
            let mut rec = record(
                Some(&steady_names[s_idx]),
                2048 + (r & 4095),
                if (r & 3) != 0 { 1536 } else { 0 },
                32 + ((r >> 12) & 127),
                40_000 + ((r >> 20) & 262_143),
                200_000 + ((r >> 32) & 524_287),
            );
            rec.extras.shape.tools_declared = if (r & 1) == 0 { 8 } else { 0 };
            rec.extras.reply_continue_hit = (r & 7) == 0;
            match (r >> 48) & 63 {
                0 => {
                    rec.extras.error_class = Some("native_tool_parse");
                    rec.extras.status = 500;
                }
                1 => {
                    rec.extras.status = 429;
                }
                2 => {
                    rec.extras.error_class = Some("client_gone");
                }
                _ => {}
            }
            if ((r >> 54) & 31) == 0 {
                rec.extras.stream_cut = true;
            }
            if ((r >> 59) & 31) == 0 {
                rec.gate_degrades = 1;
                rec.gate_degrade_reason = Some(DegradeReason::WorkSplit);
            }
            let now = start + std::time::Duration::from_secs(minute * 60 + 5);
            d_steady.observe(&rec, now);
        }
        let steady_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let steady_end = start + std::time::Duration::from_secs(59 * 60 + 30);
        let steady_crc = fnv1a64(d_steady.render_json_string(steady_end).as_bytes());

        // 2. C512 churn eviction observe (512 active/cold sessions against 256 cap, 100k requests).
        let churn_names: Vec<String> = (0..512)
            .map(|i| format!("user-churn-session-{i:04}"))
            .collect();
        let t1 = Instant::now();
        let mut d_churn = Digest {
            started: start,
            ..Digest::default()
        };
        d_churn.set_boot(make_boot());
        let mut y = 0xd1b5_4a32_d192_ed03_u64;
        for step in 0..100_000_u64 {
            y ^= y >> 12;
            y ^= y << 25;
            y ^= y >> 27;
            let r = y.wrapping_mul(0x2545_f491_4f6c_dd1d);
            // 20% hot returning pool (0..128), 80% rotating cold arrivals (128..512).
            let s_idx = if r.is_multiple_of(5) {
                (r as usize) & 127
            } else {
                128 + ((r as usize / 5) % 384)
            };
            let minute = (step / 2_000) % 60;
            let mut rec = record(Some(&churn_names[s_idx]), 3072, 1024, 64, 80_000, 300_000);
            if (r & 15) == 0 {
                rec.extras.error_class = Some("native_tool_malformed");
                rec.extras.status = 500;
            }
            let now = start + std::time::Duration::from_secs(minute * 60 + 10);
            d_churn.observe(&rec, now);
        }
        let churn_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let churn_end = start + std::time::Duration::from_secs(59 * 60 + 30);
        let churn_crc = fnv1a64(d_churn.render_json_string(churn_end).as_bytes());

        // 3. Long UTF-8 session names (>64 B) observe (64 sessions, 200k requests).
        let long_names: Vec<String> = (0..64)
            .map(|i| format!("tenant-prod-east-cluster-worker-{i:02}-ééééééééééééééééééé-suffix"))
            .collect();
        let t2 = Instant::now();
        let mut d_long = Digest {
            started: start,
            ..Digest::default()
        };
        d_long.set_boot(make_boot());
        for step in 0..200_000_u64 {
            let s_idx = (step as usize) & 63;
            let rec = record(Some(&long_names[s_idx]), 1024, 512, 32, 30_000, 150_000);
            d_long.observe(&rec, start);
        }
        let long_ms = t2.elapsed().as_secs_f64() * 1000.0;
        let long_crc = fnv1a64(d_long.render_json_string(start).as_bytes());

        // 4. 60-minute sparse-session render_json_string (256 sessions, 2-4 active mins each, 4000 renders).
        let mut d_render = Digest {
            started: start,
            ..Digest::default()
        };
        d_render.set_boot(make_boot());
        for i in 0..256_u64 {
            let base_min = (i * 7) % 57;
            for dm in 0..3_u64 {
                let mut rec = record(
                    Some(&steady_names[i as usize]),
                    2048 + i * 8,
                    1024,
                    48,
                    50_000 + i * 100,
                    250_000,
                );
                if i % 9 == 0 && dm == 2 {
                    rec.extras.error_class = Some("native_tool_parse");
                    rec.extras.status = 500;
                }
                let now = start + std::time::Duration::from_secs((base_min + dm) * 60 + 5);
                d_render.observe(&rec, now);
            }
        }
        let render_now = start + std::time::Duration::from_secs(59 * 60 + 30);
        let t3 = Instant::now();
        let mut render_crc = 0_u64;
        for _ in 0..4_000 {
            let rendered = d_render.render_json_string(render_now);
            render_crc = render_crc.wrapping_add(fnv1a64(rendered.as_bytes()));
        }
        let render_ms = t3.elapsed().as_secs_f64() * 1000.0;

        println!(
            "BENCH c256_steady_observe={steady_ms:.3}ms crc={steady_crc:#018x} \
             c512_churn_evict_observe={churn_ms:.3}ms crc={churn_crc:#018x} \
             long_name_observe={long_ms:.3}ms crc={long_crc:#018x} \
             render_json_string_60m_256s={render_ms:.3}ms crc={render_crc:#018x}"
        );
        // Stored golden CRCs verified bit-exact against base `edb5111ef1` in #2296.
        assert_eq!(
            steady_crc, 0x1280_4428_e340_545a,
            "c256_steady_observe CRC drifted"
        );
        assert_eq!(
            churn_crc, 0xb520_2a04_8440_79cc,
            "c512_churn_evict_observe CRC drifted"
        );
        assert_eq!(
            long_crc, 0x9d95_7a91_9704_80c4,
            "long_name_observe CRC drifted"
        );
        assert_eq!(
            render_crc, 0xf570_6ad1_539b_d8c0,
            "render_json_string_60m_256s CRC drifted"
        );
    }

    #[test]
    fn digest_golden_render_crc_matches_legacy_oracle() {
        fn fnv1a64(bytes: &[u8]) -> u64 {
            let mut h = 0xcbf2_9ce4_8422_2325_u64;
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
            h
        }

        let start = Instant::now();
        let boot = DigestBoot {
            model: "DeepSeek-V4.1-Flash".to_string(),
            rank: 0,
            degree: 4,
            build_commit: Some("0123456789abcdef0123456789abcdef01234567".to_string()),
            flags: serde_json::json!({"exact_continue": true, "max_batch": 256}),
        };
        let mut fast = Digest {
            started: start,
            ..Digest::default()
        };
        fast.set_boot(boot.clone());
        let mut oracle = LegacyDigest::new(start, boot);

        // Drive steady, >256 eviction churn, and >64B multibyte UTF-8 truncation
        // across 60 minutes so normal CI guards rendered JSON byte parity AND
        // locks a stored golden CRC without requiring `--ignored`.
        let names: Vec<String> = (0..320)
            .map(|i| {
                if i % 8 == 0 {
                    format!("tenant-golden-worker-{i:03}-éééééééééééééééééééééééé-tail")
                } else {
                    format!("session-golden-{i:04}")
                }
            })
            .collect();

        let mut x = 0x517c_c1b7_2722_0a95_u64;
        for step in 0..2_048_u64 {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            let r = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
            let s_idx = (r as usize) % names.len();
            let minute = (step / 40) % 60;
            let mut rec = record(
                Some(&names[s_idx]),
                1024 + (r & 2047),
                if (r & 3) != 0 { 512 } else { 0 },
                16 + ((r >> 12) & 63),
                35_000 + ((r >> 20) & 65_535),
                180_000 + ((r >> 32) & 131_071),
            );
            rec.extras.shape.tools_declared = if (r & 1) == 0 { 4 } else { 0 };
            match (r >> 48) & 15 {
                0 => {
                    rec.extras.error_class = Some("native_tool_parse");
                    rec.extras.status = 500;
                }
                1 => {
                    rec.extras.status = 429;
                }
                2 => {
                    rec.extras.error_class = Some("client_gone");
                }
                _ => {}
            }
            if ((r >> 54) & 31) == 0 {
                rec.extras.stream_cut = true;
            }
            let now = start + std::time::Duration::from_secs(minute * 60 + 7);
            fast.observe(&rec, now);
            oracle.observe(&rec, now);
        }

        let render_now = start + std::time::Duration::from_secs(59 * 60 + 30);
        let fast_json = fast.render_json_string(render_now);
        let oracle_json = oracle.render_json(render_now).to_string();
        assert_eq!(fast_json, oracle_json);
        let crc = fnv1a64(fast_json.as_bytes());
        assert_eq!(
            crc, 0x51e4_2169_2fe7_5024,
            "golden digest render CRC drifted against LegacyDigest"
        );
    }

    #[test]
    #[should_panic(expected = "SessionTable::find probed all")]
    fn session_table_find_panics_fail_closed_when_index_has_no_empty_slot() {
        let mut table = SessionTable::default();
        let rec = record(Some("alpha"), 128, 0, 16, 10_000, 50_000);
        table.observe("alpha", &rec, false, false, 0, 0);
        // Simulate a corrupted index with zero EMPTY_SLOT sentinels: bounded
        // linear probing must panic fail-closed rather than spinning forever.
        table.index.fill(0);
        let h = table.hash_key("missing");
        let _ = table.find("missing", h);
    }

    #[test]
    #[should_panic(expected = "SessionTable::remove_index_entry: slot 0 missing before EMPTY_SLOT")]
    fn session_table_remove_index_entry_panics_fail_closed_on_missing_slot() {
        let mut table = SessionTable::default();
        let h = table.hash_key("absent");
        table.remove_index_entry(0, h);
    }
}
