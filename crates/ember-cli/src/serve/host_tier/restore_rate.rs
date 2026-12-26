//! Active-rate H2D restore profitability gate (`NVIDIA/hyperflare-inference#1004`
//! parity for Ember's `HostTier`, `Refs #2334`).
//!
//! Pricing host-tier restore profitability on wall-clock round latency falsely
//! rejects profitable restores whenever PCIe pacing or decode-round waits
//! stretch wall time (`cost_rejected` storm). Tracking an EWMA of **pure active
//! H2D DMA throughput** (`uploaded_bytes / scatter_us`, strictly excluding
//! `inter_round_us`, `queue_wait_us`, and `ready_wait_us`) avoids false
//! rejections under contention while still declining wasteful `Full`-image
//! re-uploads that save only a tiny suffix past a deep resident GPU prefix.

use std::sync::atomic::{AtomicU64, Ordering};

/// Conservative PCIe Gen4 H2D prior (`16 GB/s = 16,000 B/us`) before the first
/// multi-KiB GPU transfer sample arrives (Super Gen4 x16 measures ~22–28 GB/s).
pub(super) const DEFAULT_ACTIVE_H2D_BYTES_PER_US: u64 = 16_000;

/// Lower clamp (`0.5 GB/s`) so a transient driver stall never divides by zero
/// or collapses all restores permanently.
const MIN_ACTIVE_H2D_BYTES_PER_US: u64 = 512;

/// Upper clamp (`128 GB/s`, PCIe Gen5/Gen6 ceiling) to reject clock-jitter
/// outliers.
const MAX_ACTIVE_H2D_BYTES_PER_US: u64 = 128_000;

/// Minimum active transfer size (`64 KiB`) required to update the active DMA
/// EWMA or charge fixed multi-MiB restore setup overhead, keeping tiny mock
/// CPU fixtures isolated from real PCIe calibration.
const MIN_RATE_SAMPLE_BYTES: u64 = 64 * 1024;

/// Fixed host-restore setup + `restore1` fence overhead (`250 us`) charged on
/// real multi-MiB GPU images (`image_bytes >= MIN_RATE_SAMPLE_BYTES`).
const HOST_RESTORE_OVERHEAD_US: u64 = 250;

/// Conservative sustained Tier-3 NVMe read + XXH3-128 verification throughput
/// (`4 GB/s = 4,000 B/us`) for cold-disk prefetch profitability pricing.
const DEFAULT_NVME_READ_BYTES_PER_US: u64 = 4_000;

/// Fixed NVMe file open/stat/header-verify/fadvise overhead (`500 us`) charged
/// on real multi-MiB vaulted images (`image_bytes >= MIN_RATE_SAMPLE_BYTES`).
const NVME_READ_OVERHEAD_US: u64 = 500;

/// Conservative GPU prefill time floor (`1,500 us`) saved when a host restore
/// eliminates the initial cold prefill launch (`floor == 0`) or achieves an
/// exact full-prompt hit (`span == prompt_len`).
const PREFILL_LAUNCH_FLOOR_US: u64 = 1_500;

/// Conservative marginal GPU prefill time per uncached token (`20 us/tok` =
/// `50k tok/s` baseline), scaled upward at deep contexts (`span > 32k`).
const BASE_PREFILL_US_PER_TOK: u64 = 20;

/// Active H2D DMA byte-rate estimator and restore profitability gate.
#[derive(Debug)]
pub(super) struct ActiveRestoreRate {
    ewma_bytes_per_us: u64,
    samples: u64,
    cost_rejected: AtomicU64,
}

impl Default for ActiveRestoreRate {
    fn default() -> Self {
        Self::new()
    }
}

impl ActiveRestoreRate {
    #[must_use]
    pub(super) const fn new() -> Self {
        Self {
            ewma_bytes_per_us: DEFAULT_ACTIVE_H2D_BYTES_PER_US,
            samples: 0,
            cost_rejected: AtomicU64::new(0),
        }
    }

    /// Record one completed H2D transfer using strictly its **active DMA
    /// duration** (`scatter_us`, excluding inter-round and queue waits).
    pub(super) fn record_active_transfer(&mut self, bytes: u64, active_dma_us: u64) {
        if bytes < MIN_RATE_SAMPLE_BYTES || active_dma_us == 0 {
            return;
        }
        let sample =
            (bytes / active_dma_us).clamp(MIN_ACTIVE_H2D_BYTES_PER_US, MAX_ACTIVE_H2D_BYTES_PER_US);
        if self.samples == 0 {
            self.ewma_bytes_per_us = sample;
        } else {
            // Integer EWMA with alpha = 1/4: `(3 * old + sample) / 4`.
            self.ewma_bytes_per_us = self
                .ewma_bytes_per_us
                .saturating_mul(3)
                .saturating_add(sample)
                / 4;
        }
        self.samples = self.samples.saturating_add(1);
    }

    /// Current active H2D throughput estimate in bytes per microsecond.
    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(super) const fn active_bytes_per_us(&self) -> u64 {
        self.ewma_bytes_per_us
    }

    /// Number of candidate restores declined because GPU suffix prefill from
    /// the resident `floor` was cheaper than the active H2D upload.
    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(super) fn cost_rejected(&self) -> u64 {
        self.cost_rejected.load(Ordering::Relaxed)
    }

    /// Estimate active H2D restore duration in microseconds for `image_bytes`.
    #[inline]
    #[must_use]
    pub(super) fn estimated_restore_us(&self, image_bytes: u64) -> u64 {
        let rate = self.ewma_bytes_per_us.max(MIN_ACTIVE_H2D_BYTES_PER_US);
        let dma_us = image_bytes.div_ceil(rate);
        if image_bytes >= MIN_RATE_SAMPLE_BYTES {
            dma_us.saturating_add(HOST_RESTORE_OVERHEAD_US)
        } else {
            dma_us
        }
    }

    /// Estimate GPU prefill time saved (in microseconds) by restoring a
    /// checkpoint of length `span` past resident GPU prefix `floor` for a
    /// prompt of length `prompt_len`.
    #[inline]
    #[must_use]
    pub(super) fn estimated_prefill_saved_us(span: usize, floor: usize, prompt_len: usize) -> u64 {
        let saved_tokens = span.saturating_sub(floor) as u64;
        if saved_tokens == 0 {
            return 0;
        }
        let depth_pct = 100u64.saturating_add(((span as u64) / 1_024).min(200));
        let token_us = saved_tokens
            .saturating_mul(BASE_PREFILL_US_PER_TOK)
            .saturating_mul(depth_pct)
            / 100;
        let eliminates_launch = floor == 0 || span >= prompt_len;
        if eliminates_launch {
            token_us.saturating_add(PREFILL_LAUNCH_FLOOR_US)
        } else {
            token_us
        }
    }

    /// Return `true` when restoring `(span, image_bytes, is_delta)` beats
    /// prefilling `span - floor` tokens directly on GPU from the resident
    /// `floor` prefix.
    ///
    /// A redundant `Full` re-upload over an already-resident GPU prefix
    /// (`floor > 0 && !is_delta && span < prompt_len`) must beat active DMA by
    /// at least `2×` to justify re-uploading `floor` duplicate pages and
    /// displacing live VRAM entries.
    #[inline]
    #[must_use]
    pub(super) fn worth_host_restore(
        &self,
        span: usize,
        floor: usize,
        prompt_len: usize,
        image_bytes: u64,
        is_delta: bool,
    ) -> bool {
        if span <= floor {
            return false;
        }
        let restore_us = self.estimated_restore_us(image_bytes);
        let prefill_saved_us = Self::estimated_prefill_saved_us(span, floor, prompt_len);
        let redundant_full = floor > 0 && !is_delta && span < prompt_len;
        if redundant_full {
            restore_us.saturating_mul(2) <= prefill_saved_us
        } else {
            restore_us < prefill_saved_us
        }
    }

    /// Estimate total cold Tier-3 NVMe restore duration in microseconds:
    /// sequential NVMe read + XXH3-128 integrity verify plus subsequent
    /// RAM->VRAM active H2D upload.
    #[inline]
    #[must_use]
    pub(super) fn estimated_nvme_restore_us(&self, image_bytes: u64) -> u64 {
        let read_us = image_bytes.div_ceil(DEFAULT_NVME_READ_BYTES_PER_US);
        let nvme_us = if image_bytes >= MIN_RATE_SAMPLE_BYTES {
            read_us.saturating_add(NVME_READ_OVERHEAD_US)
        } else {
            read_us
        };
        nvme_us.saturating_add(self.estimated_restore_us(image_bytes))
    }

    /// Return `true` when prefetching a cold Tier-3 NVMe image and uploading it
    /// to GPU beats prefilling `span - floor` tokens directly on GPU.
    #[inline]
    #[must_use]
    pub(super) fn worth_nvme_restore(
        &self,
        span: usize,
        floor: usize,
        prompt_len: usize,
        image_bytes: u64,
    ) -> bool {
        if span <= floor {
            return false;
        }
        let restore_us = self.estimated_nvme_restore_us(image_bytes);
        let prefill_saved_us = Self::estimated_prefill_saved_us(span, floor, prompt_len);
        let redundant_full = floor > 0 && span < prompt_len;
        if redundant_full {
            restore_us.saturating_mul(2) <= prefill_saved_us
        } else {
            restore_us < prefill_saved_us
        }
    }

    #[inline]
    pub(super) fn note_cost_rejected(&self) {
        self.cost_rejected.fetch_add(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn active_rate_ignores_tiny_or_zero_samples_and_converges_cleanly() {
        let mut rate = ActiveRestoreRate::new();
        assert_eq!(rate.active_bytes_per_us(), DEFAULT_ACTIVE_H2D_BYTES_PER_US);

        // Zero-duration or tiny mock samples leave prior untouched.
        rate.record_active_transfer(10 * 1024 * 1024, 0);
        rate.record_active_transfer(4_096, 10);
        assert_eq!(rate.active_bytes_per_us(), DEFAULT_ACTIVE_H2D_BYTES_PER_US);

        // First real sample (24 GB/s) seeds directly; subsequent 16 GB/s sample EWMA blends.
        rate.record_active_transfer(24_000_000, 1_000);
        assert_eq!(rate.active_bytes_per_us(), 24_000);
        rate.record_active_transfer(16_000_000, 1_000);
        assert_eq!(rate.active_bytes_per_us(), 22_000);

        // Extreme outliers clamp cleanly.
        rate.record_active_transfer(100_000_000, 1);
        assert!(rate.active_bytes_per_us() <= MAX_ACTIVE_H2D_BYTES_PER_US);
    }

    #[test]
    fn worth_host_restore_rejects_wasteful_full_reupload_and_accepts_delta_and_cold() {
        let rate = ActiveRestoreRate::new();

        // 1. Cold miss (floor = 0, 4k prompt, 6.7 MB Full image): huge win -> accept.
        assert!(rate.worth_host_restore(4_096, 0, 4_500, 6_700_000, false));

        // 2. Tiny synthetic fixture (floor = 0, span = 3, 1 KB): accept.
        assert!(rate.worth_host_restore(3, 0, 8, 1_000, false));

        // 3. Wasteful Full re-upload over deep resident GPU hit:
        //    floor = 64k, span = 64,128 (saves only 128 tokens), prompt = 65k,
        //    Full image = 60 MB -> restore_us = 4,000 us, 2x = 8,000 us > 4,147 us -> REJECT!
        assert!(!rate.worth_host_restore(64_128, 64_000, 65_000, 60_000_000, false));

        // 4. Compact Delta image for the exact same 128-token extension (3.2 MB):
        //    restore_us = 450 us < 4,147 us -> ACCEPT!
        assert!(rate.worth_host_restore(64_128, 64_000, 65_000, 3_200_000, true));

        // 5. Large Full extension (saves 4,096 tokens past 16k resident floor, 21 MB Full):
        //    restore_us = 1,563 us, 2x = 3,126 us << 98,304 us -> ACCEPT!
        assert!(rate.worth_host_restore(20_096, 16_000, 21_000, 21_000_000, false));

        // 6. Exact full-prompt hit (span == prompt_len) gets launch-floor credit.
        assert!(rate.worth_host_restore(64_128, 64_000, 64_128, 60_000_000, false));
    }

    #[test]
    fn degraded_active_dma_rate_rejects_marginal_full_restore_while_fast_rate_accepts() {
        let mut slow = ActiveRestoreRate::new();
        slow.record_active_transfer(1_000_000, 2_000); // 0.5 GB/s active DMA
        assert_eq!(slow.active_bytes_per_us(), MIN_ACTIVE_H2D_BYTES_PER_US);

        // At 0.5 GB/s, uploading 60 MB Full to save 2,048 tokens takes ~117 ms (> 66 ms prefill).
        assert!(!slow.worth_host_restore(64_048, 62_000, 66_000, 60_000_000, false));

        // At healthy 24 GB/s active DMA (even if wall-clock pacing waited 50 ms, which is NOT
        // fed to record_active_transfer), the same restore takes ~2.75 ms << 66 ms -> ACCEPT!
        let mut fast = ActiveRestoreRate::new();
        fast.record_active_transfer(24_000_000, 1_000);
        assert!(fast.worth_host_restore(64_048, 62_000, 66_000, 60_000_000, false));
    }

    #[test]
    fn worth_nvme_restore_prices_nvme_read_verify_plus_h2d_stricter_than_ram() {
        let rate = ActiveRestoreRate::new();
        // Marginal 1,024-token extension over a 16k resident floor with a 32 MiB Full image:
        // - prefill saved: 1,024 * 20 us * 1.16 = 23,756 us
        // - RAM H2D only: 32 MB / 16 GB/s + 250 us = 2,250 us -> 2x = 4,500 us <= 23,756 -> RAM ACCEPT
        // - Cold NVMe + verify + H2D: 32 MB / 4 GB/s + 500 + 2,250 = 10,750 us -> 2x = 21,500 <= 23,756
        // With a 48 MiB Full image for the same 1,024-token extension:
        // - RAM H2D only: 3,250 us -> 2x = 6,500 us <= 23,756 -> RAM ACCEPT
        // - Cold NVMe + verify + H2D: 12,500 + 3,250 = 15,750 us -> 2x = 31,500 > 23,756 -> NVMe REJECT!
        assert!(rate.worth_host_restore(17_024, 16_000, 20_000, 48_000_000, false));
        assert!(!rate.worth_nvme_restore(17_024, 16_000, 20_000, 48_000_000));

        // Deep cold miss (floor = 0, 64k tokens saved, 60 MiB Full): ~2,100 ms saved >> 19.5 ms -> ACCEPT!
        assert!(rate.worth_nvme_restore(65_536, 0, 70_000, 60_000_000));
    }
}
