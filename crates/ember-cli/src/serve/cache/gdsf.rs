//! Offload-aware Greedy-Dual-Size-Frequency (GDSF) value-density scoring for
//! resident KV prefix-cache eviction (`NVIDIA/hyperflare-inference#979` parity
//! + Ember shadow-prepark / host-backed awareness, `Refs #2334`).
//!
//! Within each `(not_reply, protection_tier, active)` class, live-clock entries
//! (`last_active_ms != 0`) are ranked by an integer-quantized log2 GDSF value
//! band (`0..=63`, higher = keep longer in VRAM):
//!
//! ```text
//! raw_density = (freq * miss_cost) / owned_vram_pages
//! decayed     = raw_density >> (idle_ms / 15_000).min(16)
//! band        = floor_log2(decayed)
//! ```
//!
//! - **Offload-backed checkpoints** (`entry.host_origin.is_some()` or already
//!   shadow-preparked in `HostTier::preparked`) incur zero D2H park stall on
//!   eviction and recover via fast PCIe H2D DMA, so they carry `1×` per-page
//!   restore cost vs `8×` depth-weighted GPU prefill recompute cost for
//!   unbacked entries (~3 full log2 bands lower -> evicted first).
//! - **Compact delta leaves** (e.g. a 2-page turn delta anchoring a 32k
//!   session) achieve much higher value density per VRAM page than bloated
//!   standalone leaves, freeing far more KV pages per lost recompute dollar.
//! - **Multi-hit frequency** (`freq = 1 + hit_count`, capped at `32`) protects
//!   frequently reused prefixes/sessions while **15-second idle half-life
//!   aging** prevents stale bursts from pinning VRAM.
//! - **Pre-clock deterministic fixtures (`last_active_ms == 0`)** always map to
//!   band `0`, preserving exact legacy LRU order bit-for-bit.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

use super::CachedPrefix;
use crate::serve::continuations::AnchorPinKey;

/// Depth scaling constant (in tokens) for the quadratic attention recompute
/// term: `prefill_cost = span + span^2 / (2 * GDSF_DEPTH_QUAD_SCALE)`.
/// At `span = 65,536`, per-token recompute weight doubles relative to short
/// prompts; at `span = 131,072`, it triples.
const GDSF_DEPTH_QUAD_SCALE: u128 = 32_768;

/// Cost multiplier for unbacked VRAM checkpoints (must pay synchronous D2H
/// park or full GPU prefill recompute) relative to already-host-backed
/// checkpoints (zero D2H stall, cheap PCIe H2D restore).
const GDSF_UNBACKED_COST_MULT: u128 = 8;

/// Cap on the multiplicative reuse-frequency factor (`1 + hit_count`) so an
/// early hot burst cannot permanently pin VRAM once it ages.
pub(crate) const GDSF_MAX_FREQ: u32 = 32;

/// Idle half-life (15 s) for decaying GDSF value density within an active or
/// protected window: every 15 s idle shifts `raw_density` right by 1 bit
/// (`-1` log2 band), ensuring smooth recency aging without overriding strong
/// cost/size/host-backing differences on tiny timestamp jitter.
pub(crate) const GDSF_HALF_LIFE_MS: u64 = 15_000;

/// Maximum half-life bit shifts applied during aging decay.
const GDSF_MAX_DECAY_SHIFTS: u32 = 16;

/// Soft capacity ceiling for [`PrefixHitCounts`] so abandoned/synthetic runs
/// cannot grow hit-count metadata without bound.
const HIT_COUNTS_SOFT_CAP: usize = 32_768;

#[derive(Default)]
struct SeqU64Hasher(u64);

impl Hasher for SeqU64Hasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        let mut z = self.0.wrapping_add(i).wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        self.0 = z ^ (z >> 31);
    }
}

type SeqHitMap = HashMap<u64, u32, BuildHasherDefault<SeqU64Hasher>>;

/// Rank-local O(1) hit-frequency table keyed by monotonic [`CachedPrefix::seq`].
///
/// Stored alongside `HostTier` so GDSF eviction incorporates true multi-hit
/// reuse counts without expanding [`CachedPrefix`] or modifying struct literals.
#[derive(Default)]
pub(crate) struct PrefixHitCounts {
    counts: SeqHitMap,
}

impl PrefixHitCounts {
    #[inline]
    pub(crate) fn record_hit(&mut self, seq: u64) {
        if seq == 0 {
            return;
        }
        if let Some(count) = self.counts.get_mut(&seq) {
            *count = count.saturating_add(1).min(GDSF_MAX_FREQ);
            return;
        }
        if self.counts.len() >= HIT_COUNTS_SOFT_CAP {
            self.counts.clear();
        }
        self.counts.insert(seq, 1);
    }

    #[inline]
    #[must_use]
    pub(crate) fn count(&self, seq: u64) -> u32 {
        if seq == 0 || self.counts.is_empty() {
            return 0;
        }
        self.counts.get(&seq).copied().unwrap_or(0)
    }

    #[inline]
    pub(crate) fn prune_entries(&mut self, removed: &[CachedPrefix]) {
        if self.counts.is_empty() {
            return;
        }
        for entry in removed {
            if entry.seq != 0 {
                self.counts.remove(&entry.seq);
            }
        }
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.counts.len()
    }
}

/// Borrowed rank-local offload and frequency context supplied to GDSF eviction
/// ranking (`O(1)` lookup, zero heap allocation).
#[derive(Clone, Copy, Default)]
pub(crate) struct EvictionContext<'a> {
    preparked_seqs: &'a [u64],
    hit_counts: Option<&'a PrefixHitCounts>,
    pinned_anchors: Option<&'a HashSet<AnchorPinKey>>,
}

impl<'a> EvictionContext<'a> {
    #[inline]
    #[must_use]
    pub(crate) const fn new(
        preparked_seqs: &'a [u64],
        hit_counts: Option<&'a PrefixHitCounts>,
    ) -> Self {
        Self {
            preparked_seqs,
            hit_counts,
            pinned_anchors: None,
        }
    }

    /// Attach explicitly pinned Brain Anchor keys (`(domain, tip_hash)`).
    /// Matching `CachedPrefix` entries are excluded from idle VRAM/Host-VMM
    /// eviction and cold VRAM demotion until unpinned or TTL-expired.
    #[inline]
    #[must_use]
    pub(crate) const fn with_pinned_anchors(
        mut self,
        pinned_anchors: Option<&'a HashSet<AnchorPinKey>>,
    ) -> Self {
        self.pinned_anchors = pinned_anchors;
        self
    }

    pub(crate) fn has_anchor_pins(&self) -> bool {
        self.pinned_anchors.is_some_and(|pins| !pins.is_empty())
    }

    #[inline]
    #[must_use]
    pub(crate) fn is_pinned(&self, entry: &CachedPrefix) -> bool {
        let Some(pinned) = self.pinned_anchors else {
            return false;
        };
        if pinned.is_empty() {
            return false;
        }
        entry.chain.as_ref().is_some_and(|chain| {
            chain
                .hashes()
                .last()
                .is_some_and(|&tip| pinned.contains(&(chain.domain(), tip)))
        })
    }

    #[inline]
    #[must_use]
    pub(crate) fn is_pin_key_pinned(&self, key: AnchorPinKey) -> bool {
        self.pinned_anchors.is_some_and(|pins| pins.contains(&key))
    }

    #[inline]
    #[must_use]
    pub(crate) fn is_preparked(&self, seq: u64) -> bool {
        seq != 0 && self.preparked_seqs.contains(&seq)
    }

    #[inline]
    #[must_use]
    pub(crate) fn hit_count(&self, seq: u64) -> u32 {
        self.hit_counts.map_or(0, |table| table.count(seq))
    }
}

/// Quantized offload-aware GDSF value-density band (`0..=63`; lower evicts
/// first) for `entry` given a precomputed `idle_ms = now_ms.saturating_sub(entry.last_active_ms)`.
///
/// Caller guarantees `entry.last_active_ms != 0`.
#[inline]
#[must_use]
pub(super) fn gdsf_value_band_live(
    entry: &CachedPrefix,
    idle_ms: u64,
    ctx: &EvictionContext<'_>,
) -> u8 {
    // Compile-time guardrails ensuring the native 64-bit fast paths stay
    // mathematically identical to the exact `u128` formula.
    const _: () = assert!(2 * GDSF_DEPTH_QUAD_SCALE == (1u128 << 16));
    const _: () = assert!(GDSF_UNBACKED_COST_MULT == 8);
    const _: () = assert!(GDSF_MAX_FREQ <= 64);
    const _: () = assert!(usize::BITS <= 64);
    // For `span <= 2^28` (~268M tokens):
    //   quad = (span * span) >> 16 <= 2^40
    //   prefill_cost = span + quad <= 2^40 + 2^28
    //   miss_cost = prefill_cost << 3 <= 2^43 + 2^31
    //   freq * miss_cost <= 64 * (2^43 + 2^31) < 2^50 < u64::MAX
    const FAST_SPAN_LIMIT: usize = 1 << 28;

    let freq = 1u64
        .saturating_add(u64::from(ctx.hit_count(entry.seq)))
        .min(u64::from(GDSF_MAX_FREQ));
    let host_backed = entry.host_origin.is_some() || ctx.is_preparked(entry.seq);

    let raw_density: u64 = if host_backed {
        // Exact algebraic cancellation: `page_tokens` is `u32` and `owned_pages`
        // is `usize` (`<= u64::MAX`), so `freq * owned_pages * page_tokens`
        // (`<= 64 * 2^64 * 2^32 = 2^102 < u128::MAX`) never saturates `u128`
        // and divides back cleanly to `freq * page_tokens` with zero division.
        let page_tokens = u64::from(entry.key.prefix.page_tokens.max(1));
        freq * page_tokens
    } else {
        let owned_pages = entry
            .lease
            .as_ref()
            .map_or(entry.stored_pages, ember_core::PageLease::len)
            .max(1);
        let span = entry.key.span().max(1);
        if span <= FAST_SPAN_LIMIT {
            let s = span as u64;
            let quad = (s * s) >> 16;
            let prefill_cost = s + quad;
            let miss_cost = prefill_cost << 3;
            (freq * miss_cost) / (owned_pages as u64)
        } else {
            let s = span as u128;
            let quad = s
                .saturating_mul(s)
                .checked_div(2 * GDSF_DEPTH_QUAD_SCALE)
                .unwrap_or(0);
            let prefill_cost = s.saturating_add(quad);
            let miss_cost = prefill_cost.saturating_mul(GDSF_UNBACKED_COST_MULT);
            u128::from(freq)
                .saturating_mul(miss_cost)
                .checked_div(owned_pages as u128)
                .unwrap_or(0)
                .min(u128::from(u64::MAX)) as u64
        }
    };

    let decayed = if idle_ms < GDSF_HALF_LIFE_MS {
        raw_density
    } else {
        let shifts = (idle_ms / GDSF_HALF_LIFE_MS).min(u64::from(GDSF_MAX_DECAY_SHIFTS)) as u32;
        raw_density >> shifts
    };
    if decayed == 0 {
        0
    } else {
        (63 - decayed.leading_zeros()) as u8
    }
}

/// Quantized offload-aware GDSF value-density band (`0..=63`; lower evicts
/// first) for `entry` at `now_ms`.
///
/// Returns `0` for pre-clock fixtures (`entry.last_active_ms == 0`) so legacy
/// deterministic LRU tests remain bit-identical.
#[cfg(test)]
#[inline]
#[must_use]
pub(crate) fn gdsf_value_band(entry: &CachedPrefix, now_ms: u64, ctx: &EvictionContext<'_>) -> u8 {
    if entry.last_active_ms == 0 {
        return 0;
    }
    gdsf_value_band_live(entry, now_ms.saturating_sub(entry.last_active_ms), ctx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::tests::{cached_for, test_boot};

    fn entry_with(
        tokens_len: usize,
        slot: i64,
        seq: u64,
        stored_pages: usize,
        last_active_ms: u64,
    ) -> CachedPrefix {
        let boot = test_boot(0x55, 128);
        let tokens: Vec<u32> = (0..tokens_len as u32).map(|i| i + 1).collect();
        let mut entry = cached_for(&boot, &tokens, slot, 0, stored_pages);
        entry.stored_pages = stored_pages;
        entry.seq = seq;
        entry.last_active_ms = last_active_ms;
        entry
    }

    #[test]
    fn pre_clock_entries_keep_band_zero_for_legacy_lru_parity() {
        let e = entry_with(16_384, 1, 10, 128, 0);
        let mut hits = PrefixHitCounts::default();
        hits.record_hit(10);
        let ctx = EvictionContext::new(&[10], Some(&hits));
        assert_eq!(gdsf_value_band(&e, 100_000, &ctx), 0);
    }

    #[test]
    fn host_backed_and_shadow_preparked_entries_rank_strictly_below_unbacked() {
        let now_ms = 50_000;
        let unbacked = entry_with(16_384, 1, 10, 128, now_ms);
        let mut restored = entry_with(16_384, 2, 11, 128, now_ms);
        restored.host_origin = Some([0xab; 32]);
        let preparked = entry_with(16_384, 3, 12, 128, now_ms);

        let ctx = EvictionContext::new(&[12], None);
        let b_unbacked = gdsf_value_band(&unbacked, now_ms, &ctx);
        let b_restored = gdsf_value_band(&restored, now_ms, &ctx);
        let b_preparked = gdsf_value_band(&preparked, now_ms, &ctx);

        assert_eq!(b_restored, b_preparked);
        assert!(
            b_restored + 3 <= b_unbacked,
            "host-backed ({b_restored}) must sit at least 3 log2 bands below unbacked ({b_unbacked})"
        );
    }

    #[test]
    fn compact_delta_and_multi_hit_entries_protect_high_value_density_and_age_cleanly() {
        let now_ms = 100_000;
        let bloated = entry_with(16_384, 1, 1, 128, now_ms);
        let compact_delta = entry_with(32_768, 2, 2, 2, now_ms);
        let hot = entry_with(16_384, 3, 3, 128, now_ms);
        let stale = entry_with(16_384, 4, 4, 128, now_ms - 45_000);

        let mut hits = PrefixHitCounts::default();
        for _ in 0..8 {
            hits.record_hit(3);
        }
        let ctx = EvictionContext::new(&[], Some(&hits));

        let b_bloated = gdsf_value_band(&bloated, now_ms, &ctx);
        let b_delta = gdsf_value_band(&compact_delta, now_ms, &ctx);
        let b_hot = gdsf_value_band(&hot, now_ms, &ctx);
        let b_stale = gdsf_value_band(&stale, now_ms, &ctx);

        assert!(
            b_delta > b_bloated + 4,
            "2-page 32k delta ({b_delta}) must vastly outrank 128-page 16k leaf ({b_bloated})"
        );
        assert!(
            b_hot >= b_bloated + 3,
            "8-hit entry ({b_hot}) must outrank 0-hit equal entry ({b_bloated})"
        );
        assert!(
            b_stale + 3 <= b_bloated,
            "45 s idle entry ({b_stale}) must decay 3 half-lives below fresh equal entry ({b_bloated})"
        );

        // Pruning drops retired seqs cleanly.
        assert_eq!(hits.len(), 1);
        hits.prune_entries(&[hot]);
        assert_eq!(hits.len(), 0);
        assert_eq!(hits.count(3), 0);
    }

    #[test]
    fn deep_1m_context_never_overflows() {
        let deep = entry_with(1_048_576, 1, 99, 8_192, u64::MAX - 5_000);
        let band = gdsf_value_band(&deep, u64::MAX, &EvictionContext::default());
        assert!(band > 0 && band <= 63);
    }

    #[test]
    fn fast_gdsf_value_band_matches_u128_reference_bit_for_bit() {
        fn ref_u128(entry: &CachedPrefix, now_ms: u64, ctx: &EvictionContext<'_>) -> u8 {
            if entry.last_active_ms == 0 {
                return 0;
            }
            let owned_pages = entry
                .lease
                .as_ref()
                .map_or(entry.stored_pages, ember_core::PageLease::len)
                .max(1) as u128;
            let page_tokens = u128::from(entry.key.prefix.page_tokens.max(1));
            let span = (entry.key.span() as u128).max(1);
            let host_backed = entry.host_origin.is_some() || ctx.is_preparked(entry.seq);
            let miss_cost: u128 = if host_backed {
                owned_pages.saturating_mul(page_tokens)
            } else {
                let quad = span
                    .saturating_mul(span)
                    .checked_div(2 * GDSF_DEPTH_QUAD_SCALE)
                    .unwrap_or(0);
                span.saturating_add(quad)
                    .saturating_mul(GDSF_UNBACKED_COST_MULT)
            };
            let freq = 1u128
                .saturating_add(u128::from(ctx.hit_count(entry.seq)))
                .min(u128::from(GDSF_MAX_FREQ));
            let raw_density = freq
                .saturating_mul(miss_cost)
                .checked_div(owned_pages)
                .unwrap_or(0)
                .min(u128::from(u64::MAX)) as u64;
            let idle_ms = now_ms.saturating_sub(entry.last_active_ms);
            let shifts = (idle_ms / GDSF_HALF_LIFE_MS).min(u64::from(GDSF_MAX_DECAY_SHIFTS)) as u32;
            let decayed = raw_density >> shifts;
            if decayed == 0 {
                0
            } else {
                (63 - decayed.leading_zeros()) as u8
            }
        }

        let mut hits = PrefixHitCounts::default();
        for _ in 0..5 {
            hits.record_hit(20);
        }
        for _ in 0..40 {
            hits.record_hit(30);
        }
        let preparked = [10u64, 30u64];
        let ctx = EvictionContext::new(&preparked, Some(&hits));

        let idle_cases = [
            0u64,
            1,
            14_999,
            15_000,
            15_001,
            60_000,
            240_000,
            1_000_000,
            u64::MAX - 100,
        ];
        for &tokens_len in &[1usize, 128, 4_096, 65_536, 131_072] {
            for &stored_pages in &[0usize, 1, 2, 17, 512, 4_096] {
                for &(seq, host_origin) in &[
                    (1u64, None),
                    (10u64, None),
                    (20u64, None),
                    (30u64, None),
                    (20u64, Some([0x7fu8; 32])),
                ] {
                    let mut e = entry_with(tokens_len, 7, seq, stored_pages, 100);
                    e.host_origin = host_origin;
                    for &idle in &idle_cases {
                        let now_ms = 100u64.saturating_add(idle);
                        assert_eq!(
                            gdsf_value_band(&e, now_ms, &ctx),
                            ref_u128(&e, now_ms, &ctx),
                            "mismatch len={tokens_len} pages={stored_pages} seq={seq} host={} idle={idle}",
                            host_origin.is_some()
                        );
                    }
                }
            }
        }
    }
}
