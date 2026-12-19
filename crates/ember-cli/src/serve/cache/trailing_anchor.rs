//! Adaptive per-rank gate for sub-page trailing open-reasoning interior anchors
//! (`0 < prompt_len - replay_anchor < page_tokens`, Refs #2334).
//!
//! Workloads whose multi-turn chat template strips an opening reasoning prefix
//! (e.g. `<think>\n`) between turns diverge right at `replay_anchor` and need
//! the interior checkpoint so Turn `k + 1` restores 100% of Turn `k` instead
//! of falling back to an earlier page floor or the shared system head.
//!
//! Workloads that preserve the opening reasoning prefix verbatim across turns
//! (e.g. interleaved-reasoning tool loops) instead match all the way through
//! `prompt_len`; unconditionally splitting at `replay_anchor` on every turn
//! adds a tiny closing prefill launch and an extra checkpoint row per turn.
//!
//! `TrailingAnchorGate` keeps stride `1` (preserving every trailing interior
//! anchor) until [`TrailingAnchorGate::BACKOFF_START`] strict continuations
//! (`query_len > prompt_len`) confirm the trailing suffix is retained, then
//! backs off exponentially (`2, 4, 8, 16, 32, 64`). Identical retries
//! (`query_len == prompt_len`, such as duplicate Turn-1 copies) never advance
//! backoff. Any single strict continuation that diverges inside the trailing
//! suffix — observed either against a probed `(slot, anchor, prompt_len)`
//! record or against a recorded skipped-anchor prefix digest — resets the
//! stride immediately back to `1`.

use std::collections::hash_map::RandomState;
use std::collections::{BTreeMap, HashMap};
use std::hash::{BuildHasher, Hasher};
use std::sync::OnceLock;

const NONE_IDX: u32 = u32::MAX;

/// Per-process random seed derived once from [`RandomState`] so fast internal
/// hash tables resist collision grinding without paying SipHash-1-3 on every
/// admission and slot-eviction hook.
#[inline]
fn gate_hash_seed() -> u64 {
    static SEED: OnceLock<u64> = OnceLock::new();
    *SEED.get_or_init(|| RandomState::new().hash_one(0x9e37_79b9_7f4a_7c15u64))
}

#[inline(always)]
const fn splitmix64_mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

struct SeededGateHasher(u64);

impl Hasher for SeededGateHasher {
    #[inline]
    fn finish(&self) -> u64 {
        splitmix64_mix(self.0)
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            let word = u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            h = (h.rotate_left(13) ^ word).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut tail = [0u8; 8];
            tail[..rem.len()].copy_from_slice(rem);
            h = (h.rotate_left(13) ^ u64::from_le_bytes(tail)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
        self.0 = h ^ (bytes.len() as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(13) ^ i).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }

    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.write_u64(i as u64);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
}

#[derive(Clone, Copy, Debug)]
struct SeededGateBuildHasher(u64);

impl Default for SeededGateBuildHasher {
    #[inline]
    fn default() -> Self {
        Self(gate_hash_seed())
    }
}

impl BuildHasher for SeededGateBuildHasher {
    type Hasher = SeededGateHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        SeededGateHasher(self.0)
    }
}

type GateMap<K, V> = HashMap<K, V, SeededGateBuildHasher>;

/// Incremental 4-lane ILP streaming token-slice mixer.
///
/// Processes 8 `u32` tokens (4 packed `u64` words) per loop step across four
/// independent lanes so both single-shot hashing (`trailing_anchor_digest`) and
/// monotonically growing prefix verification (`observe_admission`) run at memory
/// speed and produce the exact same `finish()` digest regardless of where a
/// prefix is split.
#[derive(Clone, Copy, Debug)]
struct PrefixDigest {
    lanes: [u64; 4],
    tail: [u32; 8],
    tail_len: usize,
    total_len: usize,
}

impl PrefixDigest {
    const K0: u64 = 0x9e37_79b9_7f4a_7c15;
    const K1: u64 = 0xbf58_476d_1ce4_e5b9;
    const K2: u64 = 0x94d0_49bb_1331_11eb;
    const K3: u64 = 0x517c_c1b7_2722_0a95;

    #[inline]
    const fn new() -> Self {
        Self {
            lanes: [
                0xcbf2_9ce4_8422_2325,
                0x9e37_79b9_7f4a_7c15,
                0xbf58_476d_1ce4_e5b9,
                0x94d0_49bb_1331_11eb,
            ],
            tail: [0; 8],
            tail_len: 0,
            total_len: 0,
        }
    }

    #[inline(always)]
    fn mix_block(lanes: &mut [u64; 4], block: &[u32; 8]) {
        let w0 = u64::from(block[0]) | (u64::from(block[1]) << 32);
        let w1 = u64::from(block[2]) | (u64::from(block[3]) << 32);
        let w2 = u64::from(block[4]) | (u64::from(block[5]) << 32);
        let w3 = u64::from(block[6]) | (u64::from(block[7]) << 32);
        lanes[0] = (lanes[0].rotate_left(13) ^ w0).wrapping_mul(Self::K0);
        lanes[1] = (lanes[1].rotate_left(15) ^ w1).wrapping_mul(Self::K1);
        lanes[2] = (lanes[2].rotate_left(17) ^ w2).wrapping_mul(Self::K2);
        lanes[3] = (lanes[3].rotate_left(19) ^ w3).wrapping_mul(Self::K3);
    }

    #[inline]
    fn advance(&mut self, mut tokens: &[u32]) {
        if tokens.is_empty() {
            return;
        }
        self.total_len += tokens.len();
        if self.tail_len > 0 {
            let need = 8 - self.tail_len;
            let take = tokens.len().min(need);
            self.tail[self.tail_len..self.tail_len + take].copy_from_slice(&tokens[..take]);
            self.tail_len += take;
            tokens = &tokens[take..];
            if self.tail_len == 8 {
                let block = self.tail;
                Self::mix_block(&mut self.lanes, &block);
                self.tail_len = 0;
            }
        }
        let [mut l0, mut l1, mut l2, mut l3] = self.lanes;
        let mut chunks = tokens.chunks_exact(8);
        for chunk in &mut chunks {
            let w0 = u64::from(chunk[0]) | (u64::from(chunk[1]) << 32);
            let w1 = u64::from(chunk[2]) | (u64::from(chunk[3]) << 32);
            let w2 = u64::from(chunk[4]) | (u64::from(chunk[5]) << 32);
            let w3 = u64::from(chunk[6]) | (u64::from(chunk[7]) << 32);
            l0 = (l0.rotate_left(13) ^ w0).wrapping_mul(Self::K0);
            l1 = (l1.rotate_left(15) ^ w1).wrapping_mul(Self::K1);
            l2 = (l2.rotate_left(17) ^ w2).wrapping_mul(Self::K2);
            l3 = (l3.rotate_left(19) ^ w3).wrapping_mul(Self::K3);
        }
        self.lanes = [l0, l1, l2, l3];
        let rem = chunks.remainder();
        if !rem.is_empty() {
            self.tail[..rem.len()].copy_from_slice(rem);
            self.tail_len = rem.len();
        }
    }

    #[inline]
    fn finish(&self) -> u64 {
        let [mut l0, mut l1, mut l2, mut l3] = self.lanes;
        let t = &self.tail;
        match self.tail_len {
            0 => {}
            1 => {
                l0 = (l0.rotate_left(13) ^ u64::from(t[0])).wrapping_mul(Self::K0);
            }
            2 => {
                let w0 = u64::from(t[0]) | (u64::from(t[1]) << 32);
                l0 = (l0.rotate_left(13) ^ w0).wrapping_mul(Self::K0);
            }
            3 => {
                let w0 = u64::from(t[0]) | (u64::from(t[1]) << 32);
                l0 = (l0.rotate_left(13) ^ w0).wrapping_mul(Self::K0);
                l1 = (l1.rotate_left(15) ^ u64::from(t[2])).wrapping_mul(Self::K1);
            }
            4 => {
                let w0 = u64::from(t[0]) | (u64::from(t[1]) << 32);
                let w1 = u64::from(t[2]) | (u64::from(t[3]) << 32);
                l0 = (l0.rotate_left(13) ^ w0).wrapping_mul(Self::K0);
                l1 = (l1.rotate_left(15) ^ w1).wrapping_mul(Self::K1);
            }
            5 => {
                let w0 = u64::from(t[0]) | (u64::from(t[1]) << 32);
                let w1 = u64::from(t[2]) | (u64::from(t[3]) << 32);
                l0 = (l0.rotate_left(13) ^ w0).wrapping_mul(Self::K0);
                l1 = (l1.rotate_left(15) ^ w1).wrapping_mul(Self::K1);
                l2 = (l2.rotate_left(17) ^ u64::from(t[4])).wrapping_mul(Self::K2);
            }
            6 => {
                let w0 = u64::from(t[0]) | (u64::from(t[1]) << 32);
                let w1 = u64::from(t[2]) | (u64::from(t[3]) << 32);
                let w2 = u64::from(t[4]) | (u64::from(t[5]) << 32);
                l0 = (l0.rotate_left(13) ^ w0).wrapping_mul(Self::K0);
                l1 = (l1.rotate_left(15) ^ w1).wrapping_mul(Self::K1);
                l2 = (l2.rotate_left(17) ^ w2).wrapping_mul(Self::K2);
            }
            _ => {
                let w0 = u64::from(t[0]) | (u64::from(t[1]) << 32);
                let w1 = u64::from(t[2]) | (u64::from(t[3]) << 32);
                let w2 = u64::from(t[4]) | (u64::from(t[5]) << 32);
                l0 = (l0.rotate_left(13) ^ w0).wrapping_mul(Self::K0);
                l1 = (l1.rotate_left(15) ^ w1).wrapping_mul(Self::K1);
                l2 = (l2.rotate_left(17) ^ w2).wrapping_mul(Self::K2);
                l3 = (l3.rotate_left(19) ^ u64::from(t[6])).wrapping_mul(Self::K3);
            }
        }
        let h = l0
            ^ l1.rotate_left(17)
            ^ l2.rotate_left(31)
            ^ l3.rotate_left(47)
            ^ (self.total_len as u64).wrapping_mul(Self::K0);
        splitmix64_mix(h)
    }
}

/// Deterministic 64-bit streaming token-slice digest for tracking trailing
/// reasoning suffixes and skipped-anchor prefixes without retaining raw token
/// vectors.
#[inline]
pub(crate) fn trailing_anchor_digest(tokens: &[u32]) -> u64 {
    let mut digest = PrefixDigest::new();
    digest.advance(tokens);
    digest.finish()
}

/// Four-point `O(1)` prefilter signature over `tokens[..len]` (`len >= 1`).
///
/// Samples conversation midpoint (`len / 2`), two positions inside the recent
/// user/tool turn ahead of short assistant-opener template markers
/// (`len - 64`, `len - 24`), and the exact anchor boundary token (`len - 1`).
/// Distinct sessions sharing an identical system prompt and chat template
/// diverge in ~4 ns without hashing the full prompt, while every true prefix
/// match is guaranteed to pass and is verified against the full [`PrefixDigest`].
#[inline(always)]
fn skipped_prefix_sample_sig(tokens: &[u32], len: usize) -> u64 {
    debug_assert!(len >= 1 && tokens.len() >= len);
    let t0 = u64::from(tokens[len >> 1]);
    let t1 = u64::from(tokens[len.saturating_sub(64)]);
    let t2 = u64::from(tokens[len.saturating_sub(24)]);
    let t3 = u64::from(tokens[len - 1]);
    let w0 = t0 | (t1 << 32);
    let w1 = t2 | (t3 << 32);
    let h = (w0 ^ (len as u64).wrapping_mul(PrefixDigest::K0)).wrapping_mul(PrefixDigest::K1);
    let h = (h ^ w1).wrapping_mul(PrefixDigest::K2);
    h ^ (h >> 31)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ProbedAnchor {
    anchor: usize,
    prompt_len: usize,
    suffix_digest: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SuppressedEndpoint {
    anchor: usize,
    prompt_len: usize,
}

#[derive(Clone, Copy, Debug)]
struct FifoNode<V> {
    key: i64,
    val: V,
    prev: u32,
    next: u32,
}

/// Strictly bounded `O(1)` intrusive doubly-linked FIFO map keyed by snapshot
/// slot `i64`. Unlinks directly on [`Self::remove`] so slot churn never leaves
/// unbounded ghost entries in a side queue.
#[derive(Clone, Debug)]
struct BoundedSlotFifo<V> {
    nodes: Vec<FifoNode<V>>,
    free_head: u32,
    head: u32,
    tail: u32,
    by_key: GateMap<i64, u32>,
}

impl<V> Default for BoundedSlotFifo<V> {
    fn default() -> Self {
        Self {
            nodes: Vec::new(),
            free_head: NONE_IDX,
            head: NONE_IDX,
            tail: NONE_IDX,
            by_key: GateMap::default(),
        }
    }
}

impl<V: Copy> BoundedSlotFifo<V> {
    #[cfg(test)]
    #[inline]
    fn len(&self) -> usize {
        self.by_key.len()
    }

    #[inline]
    fn get(&self, key: i64) -> Option<V> {
        let &idx = self.by_key.get(&key)?;
        Some(self.nodes[idx as usize].val)
    }

    #[inline]
    fn unlink_node(&mut self, idx: u32) {
        let (prev, next) = {
            let n = &mut self.nodes[idx as usize];
            let links = (n.prev, n.next);
            n.prev = NONE_IDX;
            n.next = NONE_IDX;
            links
        };
        if prev != NONE_IDX {
            self.nodes[prev as usize].next = next;
        } else {
            self.head = next;
        }
        if next != NONE_IDX {
            self.nodes[next as usize].prev = prev;
        } else {
            self.tail = prev;
        }
    }

    #[inline]
    fn link_tail(&mut self, idx: u32) {
        let old_tail = self.tail;
        {
            let n = &mut self.nodes[idx as usize];
            n.prev = old_tail;
            n.next = NONE_IDX;
        }
        if old_tail != NONE_IDX {
            self.nodes[old_tail as usize].next = idx;
        } else {
            self.head = idx;
        }
        self.tail = idx;
    }

    #[inline]
    fn remove(&mut self, key: i64) -> bool {
        let Some(idx) = self.by_key.remove(&key) else {
            return false;
        };
        self.unlink_node(idx);
        self.nodes[idx as usize].next = self.free_head;
        self.free_head = idx;
        true
    }

    fn insert_bounded(&mut self, key: i64, val: V, max_len: usize) {
        if let Some(&idx) = self.by_key.get(&key) {
            self.nodes[idx as usize].val = val;
            return;
        }
        while self.by_key.len() >= max_len {
            let oldest = self.head;
            if oldest == NONE_IDX {
                break;
            }
            let oldest_key = self.nodes[oldest as usize].key;
            self.by_key.remove(&oldest_key);
            self.unlink_node(oldest);
            self.nodes[oldest as usize].next = self.free_head;
            self.free_head = oldest;
        }
        let idx = if self.free_head != NONE_IDX {
            let recycled = self.free_head;
            self.free_head = self.nodes[recycled as usize].next;
            self.nodes[recycled as usize] = FifoNode {
                key,
                val,
                prev: NONE_IDX,
                next: NONE_IDX,
            };
            recycled
        } else {
            let fresh = self.nodes.len() as u32;
            self.nodes.push(FifoNode {
                key,
                val,
                prev: NONE_IDX,
                next: NONE_IDX,
            });
            fresh
        };
        self.link_tail(idx);
        self.by_key.insert(key, idx);
    }
}

#[derive(Clone, Copy, Debug)]
enum SkippedLenBucket {
    One { sample_sig: u64, slot: u32 },
    Many { count: usize },
}

#[derive(Clone, Copy, Debug)]
struct SkippedNode {
    anchor: usize,
    full_digest: u64,
    orig_prompt_len: usize,
    sample_sig: u64,
    fifo_prev: u32,
    fifo_next: u32,
    in_sig_map: bool,
}

/// Strictly bounded `O(1)` intrusive FIFO index for suppressed anchor prefixes
/// with inline `O(1)` 4-point `sample_sig` prefiltering per length.
#[derive(Clone, Debug)]
struct SkippedAnchorIndex {
    nodes: Vec<SkippedNode>,
    free_head: u32,
    fifo_head: u32,
    fifo_tail: u32,
    by_key: GateMap<(usize, u64), u32>,
    lengths: BTreeMap<usize, SkippedLenBucket>,
    /// Reference counts for `(anchor, sample_sig)` across lengths that hold
    /// multiple distinct suppressed anchors (`SkippedLenBucket::Many`).
    by_len_sig: GateMap<(usize, u64), u32>,
}

impl Default for SkippedAnchorIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl SkippedAnchorIndex {
    fn new() -> Self {
        Self {
            nodes: Vec::new(),
            free_head: NONE_IDX,
            fifo_head: NONE_IDX,
            fifo_tail: NONE_IDX,
            by_key: GateMap::default(),
            lengths: BTreeMap::new(),
            by_len_sig: GateMap::default(),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.lengths.is_empty()
    }

    #[cfg(test)]
    #[inline]
    fn len(&self) -> usize {
        self.by_key.len()
    }

    #[inline]
    fn inc_len_sig(&mut self, anchor: usize, sample_sig: u64) {
        *self.by_len_sig.entry((anchor, sample_sig)).or_insert(0) += 1;
    }

    #[inline]
    fn dec_len_sig(&mut self, anchor: usize, sample_sig: u64) {
        if let std::collections::hash_map::Entry::Occupied(mut e) =
            self.by_len_sig.entry((anchor, sample_sig))
        {
            let next = e.get().saturating_sub(1);
            if next == 0 {
                e.remove();
            } else {
                *e.get_mut() = next;
            }
        }
    }

    #[inline]
    fn unlink_fifo(&mut self, idx: u32) {
        let (prev, next) = {
            let n = &mut self.nodes[idx as usize];
            let links = (n.fifo_prev, n.fifo_next);
            n.fifo_prev = NONE_IDX;
            n.fifo_next = NONE_IDX;
            links
        };
        if prev != NONE_IDX {
            self.nodes[prev as usize].fifo_next = next;
        } else {
            self.fifo_head = next;
        }
        if next != NONE_IDX {
            self.nodes[next as usize].fifo_prev = prev;
        } else {
            self.fifo_tail = prev;
        }
    }

    #[inline]
    fn link_fifo_tail(&mut self, idx: u32) {
        let old_tail = self.fifo_tail;
        {
            let n = &mut self.nodes[idx as usize];
            n.fifo_prev = old_tail;
            n.fifo_next = NONE_IDX;
        }
        if old_tail != NONE_IDX {
            self.nodes[old_tail as usize].fifo_next = idx;
        } else {
            self.fifo_head = idx;
        }
        self.fifo_tail = idx;
    }

    fn remove_slot(&mut self, idx: u32) {
        let (anchor, full_digest, sample_sig, in_sig_map) = {
            let n = &self.nodes[idx as usize];
            (n.anchor, n.full_digest, n.sample_sig, n.in_sig_map)
        };
        self.by_key.remove(&(anchor, full_digest));
        self.unlink_fifo(idx);
        if in_sig_map {
            self.dec_len_sig(anchor, sample_sig);
            self.nodes[idx as usize].in_sig_map = false;
        }
        let remove_len = match self.lengths.get_mut(&anchor) {
            Some(SkippedLenBucket::One { .. }) => true,
            Some(SkippedLenBucket::Many { count }) => {
                *count = count.saturating_sub(1);
                *count == 0
            }
            None => false,
        };
        if remove_len {
            self.lengths.remove(&anchor);
        }
        self.nodes[idx as usize].fifo_next = self.free_head;
        self.free_head = idx;
    }

    fn insert_bounded(
        &mut self,
        anchor: usize,
        full_digest: u64,
        orig_prompt_len: usize,
        sample_sig: u64,
        max_len: usize,
    ) {
        if let Some(&idx) = self.by_key.get(&(anchor, full_digest)) {
            let (old_sig, in_sig_map) = {
                let n = &mut self.nodes[idx as usize];
                n.orig_prompt_len = orig_prompt_len;
                let old = n.sample_sig;
                n.sample_sig = sample_sig;
                (old, n.in_sig_map)
            };
            if old_sig != sample_sig {
                if in_sig_map {
                    self.dec_len_sig(anchor, old_sig);
                    self.inc_len_sig(anchor, sample_sig);
                } else if let Some(SkippedLenBucket::One {
                    sample_sig: bucket_sig,
                    ..
                }) = self.lengths.get_mut(&anchor)
                {
                    *bucket_sig = sample_sig;
                }
            }
            return;
        }
        while self.by_key.len() >= max_len {
            let oldest = self.fifo_head;
            if oldest == NONE_IDX {
                break;
            }
            self.remove_slot(oldest);
        }
        let idx = if self.free_head != NONE_IDX {
            let recycled = self.free_head;
            self.free_head = self.nodes[recycled as usize].fifo_next;
            self.nodes[recycled as usize] = SkippedNode {
                anchor,
                full_digest,
                orig_prompt_len,
                sample_sig,
                fifo_prev: NONE_IDX,
                fifo_next: NONE_IDX,
                in_sig_map: false,
            };
            recycled
        } else {
            let fresh = self.nodes.len() as u32;
            self.nodes.push(SkippedNode {
                anchor,
                full_digest,
                orig_prompt_len,
                sample_sig,
                fifo_prev: NONE_IDX,
                fifo_next: NONE_IDX,
                in_sig_map: false,
            });
            fresh
        };
        self.link_fifo_tail(idx);
        self.by_key.insert((anchor, full_digest), idx);
        match self.lengths.get_mut(&anchor) {
            None => {
                self.lengths.insert(
                    anchor,
                    SkippedLenBucket::One {
                        sample_sig,
                        slot: idx,
                    },
                );
            }
            Some(bucket) => match *bucket {
                SkippedLenBucket::One {
                    sample_sig: prev_sig,
                    slot: prev_slot,
                } => {
                    *bucket = SkippedLenBucket::Many { count: 2 };
                    self.nodes[prev_slot as usize].in_sig_map = true;
                    self.nodes[idx as usize].in_sig_map = true;
                    self.inc_len_sig(anchor, prev_sig);
                    self.inc_len_sig(anchor, sample_sig);
                }
                SkippedLenBucket::Many { count } => {
                    *bucket = SkippedLenBucket::Many { count: count + 1 };
                    self.nodes[idx as usize].in_sig_map = true;
                    self.inc_len_sig(anchor, sample_sig);
                }
            },
        }
    }

    /// Check whether any skipped anchor in `lo..query_len` matches `query_ids`
    /// with `query_len > orig_prompt_len`. Rejects non-matching lengths in O(1)
    /// via `sample_sig`, and advances a single streaming [`PrefixDigest`] at
    /// most once across `query_ids` even if every length collides on `sample_sig`.
    fn take_matching_skipped(&mut self, query_ids: &[u32], lo: usize, query_len: usize) -> bool {
        let mut hit_slot: Option<u32> = None;
        let mut stream = PrefixDigest::new();
        let mut hashed_up_to = 0usize;
        for (&len, bucket) in self.lengths.range(lo..query_len) {
            let sig = skipped_prefix_sample_sig(query_ids, len);
            match *bucket {
                SkippedLenBucket::One { sample_sig, slot } => {
                    if sig != sample_sig {
                        continue;
                    }
                    if len > hashed_up_to {
                        stream.advance(&query_ids[hashed_up_to..len]);
                        hashed_up_to = len;
                    }
                    let node = &self.nodes[slot as usize];
                    if node.full_digest == stream.finish() && query_len > node.orig_prompt_len {
                        hit_slot = Some(slot);
                        break;
                    }
                }
                SkippedLenBucket::Many { .. } => {
                    if !self.by_len_sig.contains_key(&(len, sig)) {
                        continue;
                    }
                    if len > hashed_up_to {
                        stream.advance(&query_ids[hashed_up_to..len]);
                        hashed_up_to = len;
                    }
                    let full_digest = stream.finish();
                    if let Some(&slot) = self.by_key.get(&(len, full_digest)) {
                        if query_len > self.nodes[slot as usize].orig_prompt_len {
                            hit_slot = Some(slot);
                            break;
                        }
                    }
                }
            }
        }
        if let Some(slot) = hit_slot {
            self.remove_slot(slot);
            true
        } else {
            false
        }
    }
}

/// Adaptive per-rank gate balancing stripped vs. preserved open-reasoning
/// multi-turn continuations.
#[derive(Clone, Debug, Default)]
pub(crate) struct TrailingAnchorGate {
    unstripped_continuations: u32,
    deferred_since_probe: u32,
    probed_anchors: BoundedSlotFifo<ProbedAnchor>,
    suppressed_endpoints: BoundedSlotFifo<SuppressedEndpoint>,
    skipped: SkippedAnchorIndex,
}

impl TrailingAnchorGate {
    /// Consecutive strict unstripped continuations required before backing off
    /// past stride `1`.
    pub(crate) const BACKOFF_START: u32 = 4;
    /// Maximum doubling shift past [`Self::BACKOFF_START`] (`1 << 6 = 64`).
    pub(crate) const MAX_SHIFT: u32 = 6;
    /// Upper bound on tracked probed slots, suppressed endpoints, and skipped
    /// anchor digests per rank.
    pub(crate) const MAX_TRACKED: usize = 4_096;

    /// Current probe stride (`1` = preserve every trailing interior anchor;
    /// `2..=64` = probe once every `stride` admissions while backing off).
    #[inline]
    pub(crate) fn probe_stride(&self) -> u32 {
        if self.unstripped_continuations < Self::BACKOFF_START {
            1
        } else {
            let shift =
                (self.unstripped_continuations - Self::BACKOFF_START + 1).min(Self::MAX_SHIFT);
            1u32 << shift
        }
    }

    /// Decide whether a newly admitted open-reasoning prompt with a sub-page
    /// trailing interior anchor (`0 < prompt_len - replay_anchor < page`)
    /// should checkpoint `replay_anchor` (`true`) or skip the split and
    /// checkpoint `prompt_len` directly (`false`).
    pub(crate) fn should_preserve(&mut self) -> bool {
        let stride = self.probe_stride();
        if stride <= 1 {
            self.deferred_since_probe = 0;
            return true;
        }
        self.deferred_since_probe = self.deferred_since_probe.saturating_add(1);
        if self.deferred_since_probe >= stride {
            self.deferred_since_probe = 0;
            true
        } else {
            false
        }
    }

    /// Record a strict continuation that preserved the opening reasoning tag
    /// past the previous turn's prompt end.
    pub(crate) fn note_unstripped(&mut self) {
        let cap = Self::BACKOFF_START.saturating_add(Self::MAX_SHIFT);
        self.unstripped_continuations = self.unstripped_continuations.saturating_add(1).min(cap);
    }

    /// Immediately reset stride to `1` when any strict continuation diverges at
    /// a trailing open-reasoning interior anchor.
    pub(crate) fn note_stripped(&mut self) {
        self.unstripped_continuations = 0;
        self.deferred_since_probe = 0;
    }

    /// Record that snapshot row `slot` holds a probed interior anchor at
    /// `anchor < prompt_len` whose trailing suffix tokens were `suffix_tokens`.
    pub(crate) fn record_probed_anchor(
        &mut self,
        slot: i64,
        anchor: usize,
        prompt_len: usize,
        suffix_tokens: &[u32],
    ) {
        if anchor == 0 || anchor >= prompt_len || suffix_tokens.len() != prompt_len - anchor {
            return;
        }
        self.suppressed_endpoints.remove(slot);
        let entry = ProbedAnchor {
            anchor,
            prompt_len,
            suffix_digest: trailing_anchor_digest(suffix_tokens),
        };
        self.probed_anchors
            .insert_bounded(slot, entry, Self::MAX_TRACKED);
    }

    /// Record that snapshot row `slot` holds a prompt-end checkpoint at
    /// `prompt_len` whose sub-page trailing interior `anchor` was suppressed
    /// during backoff, together with the prefix digest at `anchor`.
    pub(crate) fn record_suppressed_endpoint(
        &mut self,
        slot: i64,
        anchor: usize,
        prompt_len: usize,
        anchor_prefix_tokens: &[u32],
    ) {
        if anchor == 0 || anchor >= prompt_len || anchor_prefix_tokens.len() != anchor {
            return;
        }
        self.probed_anchors.remove(slot);
        self.suppressed_endpoints.insert_bounded(
            slot,
            SuppressedEndpoint { anchor, prompt_len },
            Self::MAX_TRACKED,
        );
        let full_digest = trailing_anchor_digest(anchor_prefix_tokens);
        let sample_sig = skipped_prefix_sample_sig(anchor_prefix_tokens, anchor);
        self.skipped.insert_bounded(
            anchor,
            full_digest,
            prompt_len,
            sample_sig,
            Self::MAX_TRACKED,
        );
    }

    /// Drop slot-scoped probe/suppression state when `slot` is evicted,
    /// replaced, or invalidated so reused ring rows never trigger stale matches.
    pub(crate) fn forget_slot(&mut self, slot: i64) {
        self.probed_anchors.remove(slot);
        self.suppressed_endpoints.remove(slot);
    }

    /// Observe a fresh admission's prefix-lookup outcome `(matched_slot, matched_span)`
    /// against `query_ids` and update adaptive backoff state.
    ///
    /// Only **strict continuations** (`query_ids.len() > prompt_len`) advance or
    /// reset the gate; identical Turn-1 retries (`query_ids.len() == prompt_len`)
    /// are ignored so repeated Turn-1 fan-out never causes false backoff.
    pub(crate) fn observe_admission(
        &mut self,
        query_ids: &[u32],
        matched_slot: Option<i64>,
        matched_span: usize,
    ) {
        let query_len = query_ids.len();
        if query_len <= matched_span {
            return;
        }
        // 1. Check whether a strict continuation missed a skipped anchor
        //    (diverged at `r` where `matched_span < r < query_len`).
        if !self.skipped.is_empty() {
            let lo = matched_span.saturating_add(1);
            if lo < query_len && self.skipped.take_matching_skipped(query_ids, lo, query_len) {
                self.note_stripped();
                return;
            }
        }
        // 2. Check whether the matched slot is a probed anchor or suppressed
        //    prompt-end checkpoint.
        let Some(slot) = matched_slot else {
            return;
        };
        if let Some(probed) = self.probed_anchors.get(slot) {
            if probed.anchor == matched_span && query_len > probed.prompt_len {
                let actual_digest =
                    trailing_anchor_digest(&query_ids[probed.anchor..probed.prompt_len]);
                self.probed_anchors.remove(slot);
                if actual_digest == probed.suffix_digest {
                    self.note_unstripped();
                } else {
                    self.note_stripped();
                }
            }
            return;
        }
        if let Some(suppressed) = self.suppressed_endpoints.get(slot) {
            if suppressed.prompt_len == matched_span && query_len > suppressed.prompt_len {
                self.note_unstripped();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_gate_preserves_every_anchor_and_backs_off_after_four_unstripped() {
        let mut gate = TrailingAnchorGate::default();
        assert_eq!(gate.probe_stride(), 1);
        for _ in 0..8 {
            assert!(gate.should_preserve());
        }

        // Three strict unstripped continuations keep stride 1.
        for _ in 0..3 {
            gate.note_unstripped();
            assert_eq!(gate.probe_stride(), 1);
            assert!(gate.should_preserve());
        }

        // Fourth unstripped continuation shifts stride to 2.
        gate.note_unstripped();
        assert_eq!(gate.probe_stride(), 2);
        assert!(!gate.should_preserve());
        assert!(gate.should_preserve());
        assert!(!gate.should_preserve());
        assert!(gate.should_preserve());

        // Further unstripped continuations double up to cap 64.
        for expected in [4, 8, 16, 32, 64, 64] {
            gate.note_unstripped();
            assert_eq!(gate.probe_stride(), expected);
        }

        // A single stripped divergence resets immediately to stride 1.
        gate.note_stripped();
        assert_eq!(gate.probe_stride(), 1);
        assert!(gate.should_preserve());
    }

    #[test]
    fn identical_retries_never_advance_backoff_while_strict_continuations_do() {
        let mut gate = TrailingAnchorGate::default();
        let mut prompt1: Vec<u32> = (0..256).collect();
        // Open-reasoning suffix at 253..256.
        prompt1[253] = 9001;
        prompt1[254] = 9002;
        prompt1[255] = 9003;

        gate.record_probed_anchor(7, 253, 256, &prompt1[253..256]);

        // Identical retries (`query.len() == 256`) match anchor 253 but must
        // never consume the probe or advance `unstripped_continuations`.
        for _ in 0..10 {
            gate.observe_admission(&prompt1, Some(7), 253);
            assert_eq!(gate.probe_stride(), 1);
        }

        // A strict continuation that keeps `<think>` intact advances backoff.
        let mut unstripped_turn2 = prompt1.clone();
        unstripped_turn2.extend(300..360);
        gate.observe_admission(&unstripped_turn2, Some(7), 253);
        assert_eq!(gate.unstripped_continuations, 1);

        // A strict continuation that strips `<think>` at 253 resets backoff.
        gate.record_probed_anchor(8, 253, 256, &prompt1[253..256]);
        let mut stripped_turn2 = prompt1[..253].to_vec();
        stripped_turn2.extend(500..600);
        gate.observe_admission(&stripped_turn2, Some(8), 253);
        assert_eq!(gate.unstripped_continuations, 0);
        assert_eq!(gate.probe_stride(), 1);
    }

    #[test]
    fn skipped_anchor_miss_resets_backoff_immediately() {
        let mut gate = TrailingAnchorGate::default();
        for _ in 0..6 {
            gate.note_unstripped();
        }
        assert_eq!(gate.probe_stride(), 8);

        let prompt1: Vec<u32> = (0..260).collect();
        // Suppose anchor 257 was suppressed and slot 12 holds prompt end 260.
        gate.record_suppressed_endpoint(12, 257, 260, &prompt1[..257]);

        // An unstripped continuation hitting slot 12 extends backoff to 16.
        let mut unstripped = prompt1.clone();
        unstripped.extend(1000..1050);
        gate.observe_admission(&unstripped, Some(12), 260);
        assert_eq!(gate.probe_stride(), 16);

        // A stripped continuation misses slot 12, falls back to parent 128,
        // and matches the skipped anchor digest at 257 -> instant reset to 1.
        let mut stripped = prompt1[..257].to_vec();
        stripped.extend(2000..2050);
        gate.observe_admission(&stripped, Some(3), 128);
        assert_eq!(gate.probe_stride(), 1);
        assert!(gate.should_preserve());
    }

    #[test]
    fn forget_slot_prevents_stale_slot_reuse_matches() {
        let mut gate = TrailingAnchorGate::default();
        let prompt1: Vec<u32> = (0..260).collect();
        gate.record_probed_anchor(5, 257, 260, &prompt1[257..260]);
        gate.forget_slot(5);

        let mut turn2 = prompt1.clone();
        turn2.extend(300..350);
        gate.observe_admission(&turn2, Some(5), 257);
        assert_eq!(gate.unstripped_continuations, 0);
    }

    #[test]
    fn bounded_tracking_evicts_oldest_entries_without_leaking_lengths() {
        let mut gate = TrailingAnchorGate::default();
        let base: Vec<u32> = (0..200).collect();
        for i in 0..(TrailingAnchorGate::MAX_TRACKED + 64) {
            let slot = i as i64 + 1;
            let anchor = 100 + (i % 50);
            let prompt_len = anchor + 3;
            gate.record_suppressed_endpoint(slot, anchor, prompt_len, &base[..anchor]);
        }
        assert!(gate.suppressed_endpoints.len() <= TrailingAnchorGate::MAX_TRACKED);
        assert!(gate.skipped.len() <= TrailingAnchorGate::MAX_TRACKED);
        let total_len_counts: usize = gate
            .skipped
            .lengths
            .values()
            .map(|b| match *b {
                SkippedLenBucket::One { .. } => 1,
                SkippedLenBucket::Many { count } => count,
            })
            .sum();
        assert_eq!(total_len_counts, gate.skipped.len());
        assert_trailing_anchor_invariants(&gate);
    }

    fn assert_trailing_anchor_invariants(gate: &TrailingAnchorGate) {
        // 1. BoundedSlotFifo invariants (probed + suppressed): exact FIFO walk length == map len
        fn check_fifo<V: Copy>(fifo: &BoundedSlotFifo<V>, label: &str) {
            let mut count = 0usize;
            let mut cur = fifo.head;
            let mut prev = NONE_IDX;
            while cur != NONE_IDX {
                let n = &fifo.nodes[cur as usize];
                assert_eq!(n.prev, prev, "{label}: broken prev link");
                assert_eq!(fifo.by_key.get(&n.key), Some(&cur), "{label}: map mismatch");
                prev = cur;
                cur = n.next;
                count += 1;
                assert!(count <= fifo.nodes.len(), "{label}: cycle in FIFO");
            }
            assert_eq!(prev, fifo.tail, "{label}: tail mismatch");
            assert_eq!(count, fifo.by_key.len(), "{label}: FIFO len != map len");
        }
        check_fifo(&gate.probed_anchors, "probed");
        check_fifo(&gate.suppressed_endpoints, "suppressed");

        // 2. SkippedAnchorIndex invariants: FIFO == by_key == lengths == by_len_sig
        let sk = &gate.skipped;
        let mut fifo_count = 0usize;
        let mut sig_map_nodes = 0usize;
        let mut cur = sk.fifo_head;
        let mut prev = NONE_IDX;
        while cur != NONE_IDX {
            let n = &sk.nodes[cur as usize];
            assert_eq!(n.fifo_prev, prev, "skipped: broken fifo_prev");
            assert_eq!(
                sk.by_key.get(&(n.anchor, n.full_digest)),
                Some(&cur),
                "skipped: by_key mismatch"
            );
            match sk.lengths.get(&n.anchor) {
                Some(&SkippedLenBucket::One { sample_sig, slot }) => {
                    assert!(!n.in_sig_map, "One bucket node must not be in by_len_sig");
                    assert_eq!(slot, cur);
                    assert_eq!(sample_sig, n.sample_sig);
                }
                Some(&SkippedLenBucket::Many { count }) => {
                    assert!(count > 0);
                    assert!(n.in_sig_map, "Many bucket node must be in by_len_sig");
                    assert!(
                        sk.by_len_sig
                            .get(&(n.anchor, n.sample_sig))
                            .copied()
                            .unwrap_or(0)
                            >= 1
                    );
                    sig_map_nodes += 1;
                }
                None => panic!("live skipped node missing from lengths"),
            }
            prev = cur;
            cur = n.fifo_next;
            fifo_count += 1;
            assert!(fifo_count <= sk.nodes.len(), "skipped: cycle in FIFO");
        }
        assert_eq!(prev, sk.fifo_tail, "skipped: fifo_tail mismatch");
        assert_eq!(fifo_count, sk.by_key.len(), "skipped: FIFO len != by_key");
        let len_sum: usize = sk
            .lengths
            .values()
            .map(|b| match *b {
                SkippedLenBucket::One { .. } => 1,
                SkippedLenBucket::Many { count } => count,
            })
            .sum();
        assert_eq!(len_sum, sk.by_key.len(), "skipped: lengths sum != by_key");
        let sig_sum: usize = sk.by_len_sig.values().map(|&c| c as usize).sum();
        assert_eq!(sig_sum, sig_map_nodes, "skipped: by_len_sig sum mismatch");
    }

    #[test]
    fn prefix_digest_streaming_matches_oneshot_across_all_splits() {
        let data: Vec<u32> = (0..512u32)
            .map(|i| i.wrapping_mul(2_654_435_761).wrapping_add(17))
            .collect();
        // Exhaustively verify every length 0..=64 with all 2-way split points.
        for len in 0..=64 {
            let expected = trailing_anchor_digest(&data[..len]);
            for split in 0..=len {
                let mut stream = PrefixDigest::new();
                stream.advance(&data[..split]);
                let _ = stream.finish(); // non-destructive mid-stream finish
                stream.advance(&data[split..len]);
                assert_eq!(
                    stream.finish(),
                    expected,
                    "2-way split mismatch at len={len}, split={split}"
                );
            }
        }
        // Multi-way irregular splits across 512 tokens.
        let mut stream = PrefixDigest::new();
        let mut pos = 0usize;
        for step in [0, 1, 2, 3, 5, 7, 8, 9, 13, 1, 16, 31, 64, 127, 225] {
            let next = (pos + step).min(data.len());
            stream.advance(&data[pos..next]);
            pos = next;
            assert_eq!(stream.finish(), trailing_anchor_digest(&data[..pos]));
        }
        assert_eq!(pos, data.len());
        // Distinct length trailing-zero sensitivity: [42] != [42, 0].
        assert_ne!(
            trailing_anchor_digest(&[42]),
            trailing_anchor_digest(&[42, 0])
        );
        assert_ne!(trailing_anchor_digest(&[]), trailing_anchor_digest(&[0]));
    }

    #[test]
    fn forget_slot_and_observe_churn_keep_slabs_strictly_bounded() {
        let mut gate = TrailingAnchorGate::default();
        let suffix = [9001u32, 9002, 9003, 9004];
        let prompt: Vec<u32> = (0..128u32).collect();
        for i in 0..20_000usize {
            let slot = (i % 64) as i64 + 1;
            if i % 2 == 0 {
                gate.record_probed_anchor(slot, 124, 128, &suffix);
            } else {
                gate.record_suppressed_endpoint(slot, 124, 128, &prompt[..124]);
            }
            gate.forget_slot(slot);
        }
        assert_eq!(gate.probed_anchors.len(), 0);
        assert_eq!(gate.suppressed_endpoints.len(), 0);
        assert!(
            gate.probed_anchors.nodes.len() <= 64,
            "probed slab leaked ghost nodes: {}",
            gate.probed_anchors.nodes.len()
        );
        assert!(
            gate.suppressed_endpoints.nodes.len() <= 64,
            "suppressed slab leaked ghost nodes: {}",
            gate.suppressed_endpoints.nodes.len()
        );
        assert_trailing_anchor_invariants(&gate);
    }

    #[test]
    fn shared_length_many_bucket_and_adversarial_sig_collision_match_exact_digest() {
        let mut gate = TrailingAnchorGate::default();
        for _ in 0..6 {
            gate.note_unstripped();
        }
        assert_eq!(gate.probe_stride(), 8);

        // Two distinct prompts sharing the exact same anchor length (256) and
        // identical sample_sig probe positions (differing only at token index 3).
        let base: Vec<u32> = (0..260u32)
            .map(|x| x.wrapping_mul(19).wrapping_add(3))
            .collect();
        let mut p_a = base.clone();
        p_a[3] = 111_111;
        let mut p_b = base.clone();
        p_b[3] = 222_222;
        assert_eq!(
            skipped_prefix_sample_sig(&p_a, 256),
            skipped_prefix_sample_sig(&p_b, 256),
            "test setup must trigger sample_sig collision"
        );

        gate.record_suppressed_endpoint(1, 256, 260, &p_a[..256]);
        gate.record_suppressed_endpoint(2, 256, 260, &p_b[..256]);
        assert!(matches!(
            gate.skipped.lengths.get(&256),
            Some(SkippedLenBucket::Many { count: 2 })
        ));
        assert_trailing_anchor_invariants(&gate);

        // A third prompt with the same sample_sig but token[3] = 333_333 must NOT match.
        let mut miss = base.clone();
        miss[3] = 333_333;
        miss.extend(1_000..1_040);
        gate.observe_admission(&miss, Some(0), 64);
        assert_eq!(
            gate.probe_stride(),
            8,
            "sample_sig collision must not false-hit"
        );

        // Stripped continuation matching p_b must hit, remove p_b, and reset stride to 1.
        let mut hit_b = p_b[..256].to_vec();
        hit_b.extend(2_000..2_040);
        gate.observe_admission(&hit_b, Some(0), 64);
        assert_eq!(gate.probe_stride(), 1);
        assert_eq!(gate.skipped.len(), 1);
        assert_trailing_anchor_invariants(&gate);

        // Re-backoff, then match p_a -> removes final entry and clears length 256.
        for _ in 0..6 {
            gate.note_unstripped();
        }
        let mut hit_a = p_a[..256].to_vec();
        hit_a.extend(3_000..3_040);
        gate.observe_admission(&hit_a, Some(0), 64);
        assert_eq!(gate.probe_stride(), 1);
        assert_eq!(gate.skipped.len(), 0);
        assert!(gate.skipped.is_empty());
        assert!(gate.skipped.by_len_sig.is_empty());
        assert_trailing_anchor_invariants(&gate);
    }

    /// Behavioral reference oracle mirroring the pre-optimization HashMap+VecDeque
    /// TrailingAnchorGate semantics for differential fuzz verification.
    #[derive(Default)]
    struct LegacyTrailingAnchorGate {
        unstripped_continuations: u32,
        deferred_since_probe: u32,
        probed_anchors: HashMap<i64, ProbedAnchor>,
        probed_order: std::collections::VecDeque<i64>,
        suppressed_endpoints: HashMap<i64, SuppressedEndpoint>,
        suppressed_order: std::collections::VecDeque<i64>,
        skipped_anchors: HashMap<(usize, u64), usize>,
        skipped_order: std::collections::VecDeque<(usize, u64)>,
        skipped_lengths: BTreeMap<usize, usize>,
    }

    impl LegacyTrailingAnchorGate {
        fn probe_stride(&self) -> u32 {
            if self.unstripped_continuations < TrailingAnchorGate::BACKOFF_START {
                1
            } else {
                let shift = (self.unstripped_continuations - TrailingAnchorGate::BACKOFF_START + 1)
                    .min(TrailingAnchorGate::MAX_SHIFT);
                1u32 << shift
            }
        }
        fn should_preserve(&mut self) -> bool {
            let stride = self.probe_stride();
            if stride <= 1 {
                self.deferred_since_probe = 0;
                return true;
            }
            self.deferred_since_probe = self.deferred_since_probe.saturating_add(1);
            if self.deferred_since_probe >= stride {
                self.deferred_since_probe = 0;
                true
            } else {
                false
            }
        }
        fn note_unstripped(&mut self) {
            let cap = TrailingAnchorGate::BACKOFF_START + TrailingAnchorGate::MAX_SHIFT;
            self.unstripped_continuations =
                self.unstripped_continuations.saturating_add(1).min(cap);
        }
        fn note_stripped(&mut self) {
            self.unstripped_continuations = 0;
            self.deferred_since_probe = 0;
        }
        fn record_probed_anchor(
            &mut self,
            slot: i64,
            anchor: usize,
            prompt_len: usize,
            suffix_tokens: &[u32],
        ) {
            if anchor == 0 || anchor >= prompt_len || suffix_tokens.len() != prompt_len - anchor {
                return;
            }
            self.suppressed_endpoints.remove(&slot);
            let entry = ProbedAnchor {
                anchor,
                prompt_len,
                suffix_digest: trailing_anchor_digest(suffix_tokens),
            };
            if self.probed_anchors.insert(slot, entry).is_none() {
                self.probed_order.push_back(slot);
                while self.probed_anchors.len() > TrailingAnchorGate::MAX_TRACKED {
                    if let Some(oldest) = self.probed_order.pop_front() {
                        self.probed_anchors.remove(&oldest);
                    } else {
                        break;
                    }
                }
            }
        }
        fn record_suppressed_endpoint(
            &mut self,
            slot: i64,
            anchor: usize,
            prompt_len: usize,
            anchor_prefix_tokens: &[u32],
        ) {
            if anchor == 0 || anchor >= prompt_len || anchor_prefix_tokens.len() != anchor {
                return;
            }
            self.probed_anchors.remove(&slot);
            if self
                .suppressed_endpoints
                .insert(slot, SuppressedEndpoint { anchor, prompt_len })
                .is_none()
            {
                self.suppressed_order.push_back(slot);
                while self.suppressed_endpoints.len() > TrailingAnchorGate::MAX_TRACKED {
                    if let Some(oldest) = self.suppressed_order.pop_front() {
                        self.suppressed_endpoints.remove(&oldest);
                    } else {
                        break;
                    }
                }
            }
            let key = (anchor, trailing_anchor_digest(anchor_prefix_tokens));
            if self.skipped_anchors.insert(key, prompt_len).is_none() {
                *self.skipped_lengths.entry(anchor).or_insert(0) += 1;
                self.skipped_order.push_back(key);
                while self.skipped_anchors.len() > TrailingAnchorGate::MAX_TRACKED {
                    if let Some(oldest) = self.skipped_order.pop_front() {
                        if self.skipped_anchors.remove(&oldest).is_some() {
                            if let Some(c) = self.skipped_lengths.get_mut(&oldest.0) {
                                *c = c.saturating_sub(1);
                                if *c == 0 {
                                    self.skipped_lengths.remove(&oldest.0);
                                }
                            }
                        }
                    } else {
                        break;
                    }
                }
            }
        }
        fn forget_slot(&mut self, slot: i64) {
            self.probed_anchors.remove(&slot);
            self.suppressed_endpoints.remove(&slot);
        }
        fn observe_admission(
            &mut self,
            query_ids: &[u32],
            matched_slot: Option<i64>,
            matched_span: usize,
        ) {
            let query_len = query_ids.len();
            if query_len <= matched_span {
                return;
            }
            if !self.skipped_lengths.is_empty() {
                let mut hit = None;
                let lo = matched_span.saturating_add(1);
                if lo < query_len {
                    for (&len, _) in self.skipped_lengths.range(lo..query_len) {
                        let d = trailing_anchor_digest(&query_ids[..len]);
                        if let Some(&orig) = self.skipped_anchors.get(&(len, d)) {
                            if query_len > orig {
                                hit = Some((len, d));
                                break;
                            }
                        }
                    }
                }
                if let Some(key) = hit {
                    if self.skipped_anchors.remove(&key).is_some() {
                        if let Some(c) = self.skipped_lengths.get_mut(&key.0) {
                            *c = c.saturating_sub(1);
                            if *c == 0 {
                                self.skipped_lengths.remove(&key.0);
                            }
                        }
                    }
                    self.note_stripped();
                    return;
                }
            }
            let Some(slot) = matched_slot else {
                return;
            };
            if let Some(&probed) = self.probed_anchors.get(&slot) {
                if probed.anchor == matched_span && query_len > probed.prompt_len {
                    let actual =
                        trailing_anchor_digest(&query_ids[probed.anchor..probed.prompt_len]);
                    self.probed_anchors.remove(&slot);
                    if actual == probed.suffix_digest {
                        self.note_unstripped();
                    } else {
                        self.note_stripped();
                    }
                }
                return;
            }
            if let Some(&suppressed) = self.suppressed_endpoints.get(&slot) {
                if suppressed.prompt_len == matched_span && query_len > suppressed.prompt_len {
                    self.note_unstripped();
                }
            }
        }
    }

    #[test]
    fn randomized_differential_parity_against_legacy_oracle() {
        let mut opt = TrailingAnchorGate::default();
        let mut legacy = LegacyTrailingAnchorGate::default();
        let mut rng = 0xD1B5_4A32_D192_ED03u64;
        let mut next_rand = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        // Pre-build 48 conversation prompts with shared template tails.
        let mut prompts: Vec<(usize, Vec<u32>)> = Vec::new();
        for s in 0..48u32 {
            let anchor = 120 + ((s as usize % 12) * 8);
            let prompt_len = anchor + 4;
            let mut toks: Vec<u32> = (0..prompt_len as u32)
                .map(|i| s.wrapping_mul(997).wrapping_add(i.wrapping_mul(13)))
                .collect();
            toks[anchor - 4..anchor].copy_from_slice(&[99_901, 99_902, 99_903, 99_904]);
            prompts.push((anchor, toks));
        }

        for step in 0..600usize {
            let op = next_rand() % 7;
            let slot = (next_rand() % 32) as i64 + 1;
            let idx = (next_rand() as usize) % prompts.len();
            let (anchor, ref base) = prompts[idx];
            match op {
                0 => {
                    opt.record_probed_anchor(slot, anchor, base.len(), &base[anchor..]);
                    legacy.record_probed_anchor(slot, anchor, base.len(), &base[anchor..]);
                }
                1 => {
                    opt.record_suppressed_endpoint(slot, anchor, base.len(), &base[..anchor]);
                    legacy.record_suppressed_endpoint(slot, anchor, base.len(), &base[..anchor]);
                }
                2 => {
                    opt.forget_slot(slot);
                    legacy.forget_slot(slot);
                }
                3 => {
                    // Unstripped strict continuation matching either anchor or prompt_len.
                    let mut q = base.clone();
                    q.extend(0..20u32);
                    let span = if step % 2 == 0 { anchor } else { base.len() };
                    opt.observe_admission(&q, Some(slot), span);
                    legacy.observe_admission(&q, Some(slot), span);
                }
                4 => {
                    // Stripped strict continuation diverging at anchor.
                    let mut q = base[..anchor].to_vec();
                    q.extend(50_000..50_030u32);
                    let span = if step % 2 == 0 { anchor } else { 64 };
                    opt.observe_admission(&q, Some(slot), span);
                    legacy.observe_admission(&q, Some(slot), span);
                }
                5 => {
                    // Identical retry (no strict extension) or cold miss.
                    if step % 2 == 0 {
                        opt.observe_admission(base, Some(slot), anchor);
                        legacy.observe_admission(base, Some(slot), anchor);
                    } else {
                        let miss: Vec<u32> = (0..320u32).map(|x| x + step as u32 * 1000).collect();
                        opt.observe_admission(&miss, None, 0);
                        legacy.observe_admission(&miss, None, 0);
                    }
                }
                _ => {
                    assert_eq!(
                        opt.should_preserve(),
                        legacy.should_preserve(),
                        "step {step} should_preserve diverged"
                    );
                }
            }
            assert_eq!(
                opt.probe_stride(),
                legacy.probe_stride(),
                "step {step} probe_stride diverged"
            );
            assert_eq!(
                opt.unstripped_continuations, legacy.unstripped_continuations,
                "step {step} unstripped_continuations diverged"
            );
            assert_eq!(
                opt.probed_anchors.len(),
                legacy.probed_anchors.len(),
                "step {step} probed len diverged"
            );
            assert_eq!(
                opt.suppressed_endpoints.len(),
                legacy.suppressed_endpoints.len(),
                "step {step} suppressed len diverged"
            );
            assert_eq!(
                opt.skipped.len(),
                legacy.skipped_anchors.len(),
                "step {step} skipped len diverged"
            );
            if step % 25 == 0 {
                assert_trailing_anchor_invariants(&opt);
            }
        }
        assert_trailing_anchor_invariants(&opt);
    }

    #[test]
    #[ignore = "A/B microbenchmark: run with --release -- --ignored --nocapture --test-threads=1"]
    fn bench_trailing_anchor_gate_ab() {
        use std::hint::black_box;
        use std::time::Instant;

        fn median_us(mut samples: Vec<f64>) -> f64 {
            samples.sort_by(|a, b| a.total_cmp(b));
            samples[samples.len() / 2]
        }

        // Build deterministic conversation tokens ending with a shared 4-token
        // assistant-opener template suffix right before `anchor`.
        fn make_prompt(session: u32, len: usize, anchor: usize) -> Vec<u32> {
            let mut v = Vec::with_capacity(len);
            // Shared 1024-token system preamble
            for i in 0..len.min(1024) {
                v.push((i as u32).wrapping_mul(31).wrapping_add(7));
            }
            for i in 1024..len {
                v.push(
                    session
                        .wrapping_mul(2654435761)
                        .wrapping_add((i as u32).wrapping_mul(17)),
                );
            }
            // Shared chat template marker right before `anchor`: `<|im_start|>assistant\n`
            if anchor >= 4 && anchor <= len {
                v[anchor - 4] = 99_901;
                v[anchor - 3] = 99_902;
                v[anchor - 2] = 99_903;
                v[anchor - 1] = 99_904;
            }
            v
        }

        // 1. observe_admission miss across K=1024 distinct skipped lengths (L=32768)
        {
            const K: usize = 1_024;
            const L: usize = 32_768;
            const QUERIES: usize = 16;
            let mut gate = TrailingAnchorGate::default();
            for _ in 0..6 {
                gate.note_unstripped();
            }
            for i in 0..K {
                let anchor = 4_096 + i * 24;
                let prompt = make_prompt(i as u32 + 1, anchor + 4, anchor);
                gate.record_suppressed_endpoint(
                    i as i64 + 1,
                    anchor,
                    anchor + 4,
                    &prompt[..anchor],
                );
            }
            let queries: Vec<Vec<u32>> = (0..QUERIES)
                .map(|q| make_prompt(100_000 + q as u32, L, L - 4))
                .collect();
            let mut runs = Vec::with_capacity(5);
            let mut checksum = 0u64;
            for _ in 0..5 {
                let t0 = Instant::now();
                for q in &queries {
                    gate.observe_admission(black_box(q), Some(0), 1_024);
                    checksum = checksum.wrapping_add(u64::from(gate.probe_stride()));
                }
                runs.push(t0.elapsed().as_secs_f64() * 1e6 / QUERIES as f64);
            }
            println!(
                "[trailing_anchor] observe_miss_k1024_l32k: med={:.3} us/op runs={:?} checksum={checksum}",
                median_us(runs.clone()),
                runs.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>()
            );
        }

        // 2. observe_admission hit on skipped anchor #512 (out of K=1024, L=32768)
        {
            const K: usize = 1_024;
            let mut template_gate = TrailingAnchorGate::default();
            for _ in 0..6 {
                template_gate.note_unstripped();
            }
            let mut target_anchor = 0usize;
            let mut target_query = Vec::new();
            for i in 0..K {
                let anchor = 4_096 + i * 24;
                let prompt = make_prompt(i as u32 + 1, anchor + 4, anchor);
                template_gate.record_suppressed_endpoint(
                    i as i64 + 1,
                    anchor,
                    anchor + 4,
                    &prompt[..anchor],
                );
                if i == 512 {
                    target_anchor = anchor;
                    target_query = prompt[..anchor].to_vec();
                    target_query.extend((0..16_384u32).map(|x| x.wrapping_add(500_000)));
                }
            }
            let mut runs = Vec::with_capacity(5);
            let mut checksum = 0u64;
            for _ in 0..5 {
                let mut g = template_gate.clone();
                let t0 = Instant::now();
                g.observe_admission(black_box(&target_query), Some(0), 1_024);
                runs.push(t0.elapsed().as_secs_f64() * 1e6);
                assert_eq!(
                    g.probe_stride(),
                    1,
                    "hit at anchor {target_anchor} must reset"
                );
                checksum = checksum.wrapping_add(u64::from(g.probe_stride()));
            }
            println!(
                "[trailing_anchor] observe_hit_k1024_anchor16k: med={:.3} us/op runs={:?} checksum={checksum}",
                median_us(runs.clone()),
                runs.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>()
            );
        }

        // 3. Adversarial 100% body+tail collision (differs only at token index 7)
        {
            const K: usize = 512;
            const L: usize = 16_384;
            const QUERIES: usize = 8;
            let mut gate = TrailingAnchorGate::default();
            for _ in 0..6 {
                gate.note_unstripped();
            }
            let base: Vec<u32> = (0..L as u32)
                .map(|i| i.wrapping_mul(13).wrapping_add(5))
                .collect();
            for i in 0..K {
                let anchor = 2_048 + i * 24;
                let mut prompt = base[..anchor + 4].to_vec();
                prompt[7] = 700_000 + i as u32;
                gate.record_suppressed_endpoint(
                    i as i64 + 1,
                    anchor,
                    anchor + 4,
                    &prompt[..anchor],
                );
            }
            let mut query = base.clone();
            query[7] = 999_999;
            let mut runs = Vec::with_capacity(5);
            let mut checksum = 0u64;
            for _ in 0..5 {
                let t0 = Instant::now();
                for _ in 0..QUERIES {
                    gate.observe_admission(black_box(&query), Some(0), 1_024);
                    checksum = checksum.wrapping_add(u64::from(gate.probe_stride()));
                }
                runs.push(t0.elapsed().as_secs_f64() * 1e6 / QUERIES as f64);
            }
            println!(
                "[trailing_anchor] observe_adversarial_k512_l16k: med={:.3} us/op runs={:?} checksum={checksum}",
                median_us(runs.clone()),
                runs.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>()
            );
        }

        // 4. record_suppressed_endpoint throughput at L=32768 (128 calls)
        {
            const CALLS: usize = 128;
            const L: usize = 32_768;
            let prompts: Vec<Vec<u32>> = (0..CALLS)
                .map(|i| make_prompt(i as u32 + 1, L, L - 4))
                .collect();
            let mut runs = Vec::with_capacity(5);
            let mut checksum = 0u64;
            for _ in 0..5 {
                let mut gate = TrailingAnchorGate::default();
                let t0 = Instant::now();
                for (i, p) in prompts.iter().enumerate() {
                    gate.record_suppressed_endpoint(i as i64 + 1, L - 4, L, black_box(&p[..L - 4]));
                }
                runs.push(t0.elapsed().as_secs_f64() * 1e6 / CALLS as f64);
                checksum = checksum.wrapping_add(gate.probe_stride() as u64);
            }
            println!(
                "[trailing_anchor] record_suppressed_l32k: med={:.3} us/op runs={:?} checksum={checksum}",
                median_us(runs.clone()),
                runs.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>()
            );
        }

        // 5. forget_slot + record_probed_anchor churn (50,000 cycles across 128 slots)
        {
            const CYCLES: usize = 50_000;
            let suffix = [9001u32, 9002, 9003, 9004];
            let mut runs = Vec::with_capacity(5);
            let mut checksum = 0u64;
            for _ in 0..5 {
                let mut gate = TrailingAnchorGate::default();
                let t0 = Instant::now();
                for i in 0..CYCLES {
                    let slot = (i % 128) as i64 + 1;
                    gate.forget_slot(slot);
                    gate.record_probed_anchor(slot, 4_092, 4_096, black_box(&suffix));
                }
                runs.push(t0.elapsed().as_secs_f64() * 1e6);
                checksum = checksum.wrapping_add(gate.probe_stride() as u64);
            }
            println!(
                "[trailing_anchor] churn_forget_record_50k: med={:.3} us/50k runs={:?} checksum={checksum}",
                median_us(runs.clone()),
                runs.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>()
            );
        }
    }
}
