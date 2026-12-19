//! Bucket-wide KV-context multiplicative latency drift tracking and monotonic
//! verify-rung cost envelope for [`super::SplitDepthController`].
//!
//! Both Narrow TP4 (`choose_verify_graph` / `choose_verify_graph_scheduled`)
//! and `HeteroSplit` (`measured_total_us` -> `choose_hetero_verify_graph_causal`)
//! query per-`(batch, packed)` verify latency estimates. Without shared drift
//! tracking across rungs of a `batch`, KV-context growth causes the actively
//! running rung's `verify_us` mean to climb above stale unvisited wider rungs'
//! short-context means. That inverts marginal cost (`t_v - t_u < 0` in Narrow
//! Dinkelbach and `m_v <= m_u` behind short prefills in `HeteroSplit`),
//! triggering repeated false upgrades into oversized wide verify rungs.
//!
//! Keeping a rolling 3-sample median multiplicative drift factor per `batch`
//! (`drift.scale in [0.25, 4.0]`) alongside drift-normalized per-rung means
//! (`norm_verify_us`, preserving raw `verify_us` bit-exactly) co-scales every
//! rung of the batch in 2 steady rounds on sustained context growth or
//! shrinkage while rejecting 1-round host jitter spikes and leaving periodic
//! refresh probes free to re-anchor steeper wider rungs inside the active frame.

use super::{BatchStats, RungStats, RunningTime, SPLIT_COST_PROBE_SAMPLES, TIME_WINDOW_CAP};

/// Rolling median window for per-batch multiplicative latency drift.
const DRIFT_RING_CAPACITY: usize = 3;
/// Lower/upper bounds on per-batch multiplicative context-drift scaling.
const DRIFT_SCALE_MIN: f64 = 0.25;
const DRIFT_SCALE_MAX: f64 = 4.0;
/// Relative deviation threshold above which an unconfirmed jump waits for
/// `drift.ring` confirmation before mutating a rung's normalized reference.
const DRIFT_CONFIRM_REL_TOL: f64 = 0.15;

#[derive(Clone, Copy, Debug)]
pub(super) struct BatchDriftTracker {
    pub(super) scale: f64,
    ring: [f64; DRIFT_RING_CAPACITY],
    next: usize,
}

impl Default for BatchDriftTracker {
    #[inline]
    fn default() -> Self {
        Self {
            scale: 1.0,
            ring: [1.0; DRIFT_RING_CAPACITY],
            next: 0,
        }
    }
}

impl BatchDriftTracker {
    #[inline]
    pub(super) fn observe(&mut self, ratio: f64) {
        if !ratio.is_finite() || ratio <= 0.0 {
            return;
        }
        let clamped = ratio.clamp(DRIFT_SCALE_MIN, DRIFT_SCALE_MAX);
        self.ring[self.next] = clamped;
        self.next = (self.next + 1) % DRIFT_RING_CAPACITY;
        let mut sorted = self.ring;
        sorted.sort_unstable_by(f64::total_cmp);
        self.scale = sorted[DRIFT_RING_CAPACITY / 2].clamp(DRIFT_SCALE_MIN, DRIFT_SCALE_MAX);
    }

    #[inline]
    pub(super) fn effective_scale(self) -> f64 {
        if self.scale.is_finite() && self.scale > 0.0 {
            self.scale
        } else {
            1.0
        }
    }
}

impl RunningTime {
    #[inline]
    pub(super) fn observe_f64(&mut self, sample_us: f64) {
        let sample = sample_us.max(1.0);
        self.samples = self.samples.saturating_add(1);
        self.weight = (self.weight + 1.0).min(TIME_WINDOW_CAP);
        self.mean_us += (sample - self.mean_us) / self.weight;
    }
}

impl RungStats {
    #[inline]
    pub(super) fn drift_scaled_verify_us(&self, drift_scale: f64) -> f64 {
        if self.norm_verify_us.samples > 0 && self.norm_verify_us.mean_us > 0.0 {
            (self.norm_verify_us.mean_us * drift_scale).max(1.0)
        } else {
            self.verify_us.mean_us.max(1.0)
        }
    }
}

impl BatchStats {
    /// Update `drift`, raw `verify_us`, and drift-normalized `norm_verify_us`
    /// for one steady round on `(self.batch, packed)`.
    pub(super) fn record_steady_verify(
        &mut self,
        packed: usize,
        verify_us: u64,
        was_refresh: bool,
    ) {
        let prev_scale = self.drift.effective_scale();
        if was_refresh {
            // Periodic refresh re-anchors a stale/steeper rung inside the active
            // batch's drift frame (80/20 blend) without perturbing `drift.scale`.
            let r = self.rung_or_insert_mut(packed);
            r.verify_us.weight = r.verify_us.weight.min(0.25);
            r.verify_us.observe(verify_us);
            r.norm_verify_us.weight = r.norm_verify_us.weight.min(0.25);
            let fresh_norm = (verify_us.max(1) as f64 / prev_scale).max(1.0);
            r.norm_verify_us.observe_f64(fresh_norm);
            return;
        }

        let (calibrated, prev_norm) = match self.rung(packed) {
            Some(r) => (
                r.verify_us.samples >= SPLIT_COST_PROBE_SAMPLES,
                (r.norm_verify_us.samples > 0 && r.norm_verify_us.mean_us > 0.0)
                    .then_some(r.norm_verify_us.mean_us),
            ),
            None => (false, None),
        };
        let mut update_norm = true;
        if calibrated {
            if let Some(norm) = prev_norm {
                let raw_ratio =
                    (verify_us.max(1) as f64 / norm).clamp(DRIFT_SCALE_MIN, DRIFT_SCALE_MAX);
                self.drift.observe(raw_ratio);
                let new_scale = self.drift.effective_scale();
                // Wait for `drift.ring` confirmation before mutating `norm_verify_us`
                // on a large sudden jump so neither 1-round host jitter nor round-1
                // context steps leak into the rung's normalized reference latency.
                if (raw_ratio - new_scale).abs() > DRIFT_CONFIRM_REL_TOL * new_scale {
                    update_norm = false;
                }
            }
        }
        let scale_now = self.drift.effective_scale();
        let r = self.rung_or_insert_mut(packed);
        r.verify_us.observe(verify_us);
        if update_norm || r.norm_verify_us.samples == 0 {
            let norm_sample = (verify_us.max(1) as f64 / scale_now).max(1.0);
            r.norm_verify_us.observe_f64(norm_sample);
        }
    }

    /// Drift-scaled, monotonically non-decreasing verify latency (`us`) for a
    /// measured `packed` rung, or `None` if `packed` has zero steady samples.
    #[inline]
    pub(super) fn monotonic_measured_verify_us(&self, packed: usize) -> Option<f64> {
        let scale = self.drift.effective_scale();
        let mut floor = 0.0f64;
        for r in &self.rungs {
            if r.packed > packed {
                return None;
            }
            if r.verify_us.samples > 0 {
                floor = floor.max(r.drift_scaled_verify_us(scale));
            }
            if r.packed == packed {
                return (r.verify_us.samples > 0).then_some(floor.max(1.0));
            }
        }
        None
    }

    /// Drift-scaled, monotonically non-decreasing verify latency (`us`) for any
    /// `packed` width, falling back to OLS interpolation over the monotonic
    /// drift-scaled rung curve when `packed` is unmeasured.
    pub(super) fn estimated_verify_us_monotonic(&self, packed: usize) -> Option<f64> {
        if let Some(measured) = self.monotonic_measured_verify_us(packed) {
            return Some(measured);
        }
        let scale = self.drift.effective_scale();
        let mut count = 0usize;
        let mut sum_x = 0.0f64;
        let mut sum_y = 0.0f64;
        let mut floor_all = 0.0f64;
        let mut floor_below = 0.0f64;
        let mut last = (0usize, 0.0f64);
        for r in &self.rungs {
            if r.verify_us.samples > 0 {
                floor_all = floor_all.max(r.drift_scaled_verify_us(scale));
                if r.packed < packed {
                    floor_below = floor_all;
                }
                count += 1;
                sum_x += r.packed as f64;
                sum_y += floor_all;
                last = (r.packed, floor_all);
            }
        }
        if count >= 2 {
            let mx = sum_x / count as f64;
            let my = sum_y / count as f64;
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            let mut mono = 0.0f64;
            for r in &self.rungs {
                if r.verify_us.samples > 0 {
                    mono = mono.max(r.drift_scaled_verify_us(scale));
                    let dx = r.packed as f64 - mx;
                    num += dx * (mono - my);
                    den += dx * dx;
                }
            }
            if den > 1e-9 {
                let slope = (num / den).max(1.0);
                let intercept = my - slope * mx;
                return Some(
                    (intercept + slope * packed as f64)
                        .max(100.0)
                        .max(floor_below),
                );
            }
        }
        if count == 1 && last.0 > 0 {
            let ratio = 0.5 + 0.5 * (packed as f64 / last.0 as f64);
            return Some((last.1 * ratio).max(100.0).max(floor_below));
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mtp_serve::split_depth::{
        SplitDepthController, SplitLaneInput, SplitVerifyReason, SPLIT_REFRESH_INTERVAL_STEPS,
    };
    use crate::mtp_serve::NamedSpecGraph;
    use ember_core::mtp::SpecGraph;

    fn verify_graph(batch: usize, packed: usize) -> NamedSpecGraph {
        NamedSpecGraph {
            name: format!("packed-verify{batch}x8-drafts7-tokens{packed}"),
            graph: SpecGraph {
                batch,
                width: 8,
                drafts: 7,
                packed,
            },
            device_prefix: true,
            draft_bindings: false,
            state_rows_per_request: 8,
            draft_cursor_lag: None,
        }
    }

    fn calibrate_narrow_b16(
        ctrl: &mut SplitDepthController,
        refs: &[&NamedSpecGraph],
        lanes: &[SplitLaneInput<'_>],
        short_verify: &[(usize, u64)],
    ) {
        let total = refs.len() * SPLIT_COST_PROBE_SAMPLES;
        for _ in 0..total {
            let c = ctrl.choose_verify_graph(16, lanes, refs);
            assert_eq!(c.reason, SplitVerifyReason::CostCalibration);
            let v_us = short_verify
                .iter()
                .find(|&&(p, _)| p == c.packed)
                .unwrap()
                .1;
            let emit = match c.packed {
                32 => 20,
                48 => 21,
                64 => 22,
                96 => 23,
                _ => 24,
            };
            ctrl.observe_round(16, c.packed, 1_500, 100, v_us, true, emit, &[]);
        }
    }

    #[test]
    fn narrow_kv_context_growth_co_scales_stale_wider_rungs_and_prevents_inversion() {
        let mut ctrl = SplitDepthController::new();
        let packeds = [32usize, 48, 64, 96, 128];
        let short_verify = [
            (32usize, 10_000u64),
            (48, 12_000),
            (64, 14_000),
            (96, 18_000),
            (128, 22_000),
        ];
        let graphs: Vec<NamedSpecGraph> = packeds.iter().map(|&p| verify_graph(16, p)).collect();
        let refs: Vec<&NamedSpecGraph> = graphs.iter().collect();
        let low_conf = [0.22f32, 0.12, 0.08, 0.05, 0.04, 0.03, 0.02];
        let lanes: Vec<SplitLaneInput<'_>> = (0..16)
            .map(|slot| SplitLaneInput {
                slot,
                generation: 1,
                ceiling: 8,
                confidence: &low_conf,
            })
            .collect();
        calibrate_narrow_b16(&mut ctrl, &refs, &lanes, &short_verify);

        // Context grows 16k -> 150k: active p=32 doubles from 10 ms to 20 ms
        // (well above stale p=48..96 short-context means 12..18 ms).
        for round in 0..24 {
            let c = ctrl.choose_verify_graph(16, &lanes, &refs);
            assert_eq!(
                c.packed, 32,
                "round {round}: low-confidence Narrow batch must stay at p=32 instead of inverting into stale p={}",
                c.packed
            );
            ctrl.observe_round(16, c.packed, 1_500, 100, 20_000, true, 20, &[]);
        }

        let b = ctrl.batch_stats(16).unwrap();
        assert!(
            (b.drift.scale - 2.0).abs() < 1e-3,
            "expected drift.scale == 2.0, got {:.4}",
            b.drift.scale
        );
        for &(p, base) in &short_verify {
            let est = b.monotonic_measured_verify_us(p).unwrap();
            let target = (base * 2) as f64;
            assert!(
                (est - target).abs() < target * 0.02,
                "stale rung p={p} must co-scale near {target:.0} us, got {est:.1}"
            );
        }
    }

    #[test]
    fn narrow_kv_context_shrinkage_recovers_wider_rung_without_stale_inflation() {
        let mut ctrl = SplitDepthController::new();
        let packeds = [32usize, 48, 64, 96, 128];
        let short_verify = [
            (32usize, 10_000u64),
            (48, 12_000),
            (64, 14_000),
            (96, 18_000),
            (128, 22_000),
        ];
        let graphs: Vec<NamedSpecGraph> = packeds.iter().map(|&p| verify_graph(16, p)).collect();
        let refs: Vec<&NamedSpecGraph> = graphs.iter().collect();
        let low_conf = [0.22f32, 0.12, 0.08, 0.05, 0.04, 0.03, 0.02];
        let lanes: Vec<SplitLaneInput<'_>> = (0..16)
            .map(|slot| SplitLaneInput {
                slot,
                generation: 1,
                ceiling: 8,
                confidence: &low_conf,
            })
            .collect();
        calibrate_narrow_b16(&mut ctrl, &refs, &lanes, &short_verify);

        // Grow to 2.0x (`20 ms`) then shrink back to 1.0x (`10 ms`).
        for _ in 0..8 {
            ctrl.observe_round(16, 32, 1_500, 100, 20_000, true, 20, &[]);
        }
        assert!((ctrl.batch_stats(16).unwrap().drift.scale - 2.0).abs() < 1e-3);
        for _ in 0..4 {
            ctrl.observe_round(16, 32, 1_500, 100, 10_000, true, 20, &[]);
        }
        let b = ctrl.batch_stats(16).unwrap();
        assert!(
            (b.drift.scale - 1.0).abs() < 1e-3,
            "context shrinkage must restore drift.scale to 1.0, got {:.4}",
            b.drift.scale
        );
        let est_96 = b.monotonic_measured_verify_us(96).unwrap();
        assert!(
            (est_96 - 18_000.0).abs() < 400.0,
            "p=96 must return to ~18 ms after context shrinks, got {est_96:.1}"
        );
    }

    #[test]
    fn single_round_jitter_spike_leaves_drift_and_norm_unperturbed() {
        let mut ctrl = SplitDepthController::new();
        let packeds = [32usize, 64];
        let graphs: Vec<NamedSpecGraph> = packeds.iter().map(|&p| verify_graph(16, p)).collect();
        let refs: Vec<&NamedSpecGraph> = graphs.iter().collect();
        let low_conf = [0.22f32; 7];
        let lanes: Vec<SplitLaneInput<'_>> = (0..16)
            .map(|slot| SplitLaneInput {
                slot,
                generation: 1,
                ceiling: 8,
                confidence: &low_conf,
            })
            .collect();
        calibrate_narrow_b16(&mut ctrl, &refs, &lanes, &[(32, 10_000), (64, 14_000)]);

        // Inject one 3.5x host/OS stall (`35 ms`), then return to `10 ms`.
        ctrl.observe_round(16, 32, 1_500, 100, 35_000, true, 20, &[]);
        ctrl.observe_round(16, 32, 1_500, 100, 10_000, true, 20, &[]);
        let b = ctrl.batch_stats(16).unwrap();
        assert!(
            (b.drift.scale - 1.0).abs() < 1e-6,
            "single-round jitter must not perturb drift.scale, got {:.4}",
            b.drift.scale
        );
        let est_32 = b.monotonic_measured_verify_us(32).unwrap();
        assert!(
            (est_32 - 10_000.0).abs() < 1e-3,
            "single-round jitter must not pollute norm_verify_us, got {est_32:.1}"
        );
    }

    #[test]
    fn monotonic_envelope_blocks_negative_cost_upgrade_from_calibration_noise() {
        let mut ctrl = SplitDepthController::new();
        let graphs = [verify_graph(16, 32), verify_graph(16, 64)];
        let refs: Vec<&NamedSpecGraph> = graphs.iter().collect();
        // Calibration noise: p=32 slightly slower (10.5 ms) than p=64 (10.0 ms).
        for _ in 0..SPLIT_COST_PROBE_SAMPLES {
            ctrl.observe_round(16, 32, 1_500, 100, 10_500, true, 20, &[]);
            ctrl.observe_round(16, 64, 1_500, 100, 10_000, true, 20, &[]);
        }
        assert!(
            ctrl.estimated_total_us(16, 64) >= ctrl.estimated_total_us(16, 32),
            "estimated_total_us must be monotonically non-decreasing in packed"
        );
        // Zero-confidence lanes (`delta_e == 0`) must NOT upgrade to p=64 via negative dt.
        let zero_conf = [0.0f32; 7];
        let zero_lanes: Vec<SplitLaneInput<'_>> = (0..16)
            .map(|slot| SplitLaneInput {
                slot,
                generation: 1,
                ceiling: 8,
                confidence: &zero_conf,
            })
            .collect();
        let c = ctrl.choose_verify_graph(16, &zero_lanes, &refs);
        assert_eq!(
            c.packed, 32,
            "zero-gain batch must stay on p=32 despite inverted raw noise"
        );
    }

    #[test]
    fn refresh_probe_reanchors_steeper_wider_rung_without_corrupting_drift_scale() {
        let mut ctrl = SplitDepthController::new();
        let graphs = [verify_graph(16, 32), verify_graph(16, 128)];
        let refs: Vec<&NamedSpecGraph> = graphs.iter().collect();
        let low_conf = [0.15f32; 7];
        let lanes: Vec<SplitLaneInput<'_>> = (0..16)
            .map(|slot| SplitLaneInput {
                slot,
                generation: 1,
                ceiling: 8,
                confidence: &low_conf,
            })
            .collect();
        calibrate_narrow_b16(&mut ctrl, &refs, &lanes, &[(32, 10_000), (128, 22_000)]);

        // Run until periodic refresh probes p=128 at 2.0x context (`p=32 = 20 ms`),
        // where p=128 has a steeper long-context cost (`56 ms` = 2.55x).
        let mut refreshed = false;
        for _ in 0..(SPLIT_REFRESH_INTERVAL_STEPS + 4) {
            let c = ctrl.choose_verify_graph_scheduled(16, &lanes, &refs);
            if c.reason == SplitVerifyReason::CostCalibration && c.packed == 128 {
                ctrl.observe_round(16, 128, 1_500, 100, 56_000, true, 22, &[]);
                refreshed = true;
                break;
            }
            ctrl.observe_round(16, c.packed, 1_500, 100, 20_000, true, 20, &[]);
        }
        assert!(refreshed, "periodic refresh must probe stale p=128");
        let b = ctrl.batch_stats(16).unwrap();
        assert!(
            (b.drift.scale - 2.0).abs() < 1e-3,
            "refresh probe on steeper p=128 must not perturb drift.scale, got {:.4}",
            b.drift.scale
        );
        let est_128 = b.monotonic_measured_verify_us(128).unwrap();
        assert!(
            est_128 > 52_000.0 && est_128 < 58_000.0,
            "refreshed p=128 must re-anchor near 56 ms (80/20 blend), got {est_128:.1}"
        );
    }

    #[test]
    fn hetero_split_measured_total_us_tracks_pure_decode_context_drift_and_blocks_stale_jump() {
        // Reproduce the exact HeteroSplit failure mode on B=64 behind a short
        // 50 ms sibling prefill when pure-decode KV context grows 16k -> 150k:
        // pure-decode p=128 climbs 34 -> 60 ms while p=256 (last visited at 16k,
        // 46 ms) stays untouched. Without drift scaling, HeteroSplit saw
        // m_v = max(46, 50) = 50 ms <= m_u = max(60, 50) = 60 ms and jumped
        // unconditionally to p=256 (actual 83.3 ms!) on every low-confidence wave.
        let mut ctrl = SplitDepthController::new();
        let packeds = [128usize, 192, 256, 384];
        let graphs: Vec<NamedSpecGraph> = packeds.iter().map(|&p| verify_graph(64, p)).collect();
        let refs: Vec<&NamedSpecGraph> = graphs.iter().collect();
        for &(p, v_us) in &[
            (128usize, 34_000u64),
            (192, 40_000),
            (256, 46_000),
            (384, 58_000),
        ] {
            for _ in 0..SPLIT_COST_PROBE_SAMPLES {
                ctrl.observe_round(64, p, 3_000, 100, v_us, true, 74, &[]);
            }
        }
        // Pure-decode p=128 climbs to 60 ms as KV context reaches 150k.
        for _ in 0..8 {
            ctrl.observe_round(64, 128, 3_000, 100, 60_000, true, 74, &[]);
        }

        let est_128 = ctrl.measured_total_us(64, 128).unwrap();
        let est_256 = ctrl.measured_total_us(64, 256).unwrap();
        assert!(
            est_256 > est_128 + 18_000.0,
            "HeteroSplit measured_total_us(256)={est_256:.0} must co-scale well above p=128 ({est_128:.0})"
        );

        let low_conf = [0.18f32, 0.10, 0.06, 0.04, 0.03, 0.02, 0.01];
        let lanes: Vec<SplitLaneInput<'_>> = (0..64)
            .map(|slot| SplitLaneInput {
                slot,
                generation: 1,
                ceiling: 8,
                confidence: &low_conf,
            })
            .collect();
        let choice =
            ctrl.choose_hetero_verify_graph_causal(64, &lanes, &refs, Some(50_000.0), |g| {
                ctrl.measured_total_us(64, g.graph.packed)
            });
        assert_eq!(
            choice.packed, 128,
            "HeteroSplit behind 50 ms prefill must stay on p=128 instead of jumping to stale p={}",
            choice.packed
        );
    }

    #[test]
    fn narrow_context_ramp_ab_eliminates_ewma_stale_inversion_cascade() {
        // End-to-end 180-round Narrow TP4 B=16 context ramp (16k -> 150k) after
        // a 12-round short-context warm-up on each rung [32, 48, 64, 96, 128].
        // Compares drift-tracked SplitDepthController vs legacy unscaled per-rung
        // RunningTime EWMA (`TIME_WINDOW_CAP = 64`).
        let packeds = [32usize, 48, 64, 96, 128];
        let graphs: Vec<NamedSpecGraph> = packeds.iter().map(|&p| verify_graph(16, p)).collect();
        let refs: Vec<&NamedSpecGraph> = graphs.iter().collect();
        let low_conf = [0.22f32, 0.12, 0.08, 0.05, 0.04, 0.03, 0.02];
        let lanes: Vec<SplitLaneInput<'_>> = (0..16)
            .map(|slot| SplitLaneInput {
                slot,
                generation: 1,
                ceiling: 8,
                confidence: &low_conf,
            })
            .collect();
        let true_verify = |p: usize, frac: f64| -> u64 {
            let short = match p {
                32 => 10_000.0,
                48 => 12_000.0,
                64 => 14_500.0,
                96 => 19_000.0,
                _ => 24_000.0,
            };
            let long = match p {
                32 => 20_000.0,
                48 => 24_500.0,
                64 => 29_500.0,
                96 => 39_000.0,
                _ => 50_000.0,
            };
            (short + (long - short) * frac).round() as u64
        };
        let true_emit = |p: usize| -> usize {
            match p {
                32 => 20,
                48 => 21,
                64 => 22,
                96 => 23,
                _ => 24,
            }
        };

        let mut drift_ctrl = SplitDepthController::new();
        for &p in &packeds {
            for _ in 0..12 {
                drift_ctrl.observe_round(
                    16,
                    p,
                    1_500,
                    100,
                    true_verify(p, 0.0),
                    true,
                    true_emit(p),
                    &[],
                );
            }
        }
        let mut drift_toks = 0u64;
        let mut drift_us = 0u64;
        let mut drift_wide = 0usize;
        for r in 0..180usize {
            let frac = (r as f64 / 90.0).min(1.0);
            let c = drift_ctrl.choose_verify_graph_scheduled(16, &lanes, &refs);
            let v_us = true_verify(c.packed, frac);
            let e = true_emit(c.packed);
            if c.reason == SplitVerifyReason::Dinkelbach && c.packed >= 48 {
                drift_wide += 1;
            }
            drift_toks += e as u64;
            drift_us += 1_500 + 100 + v_us;
            drift_ctrl.observe_round(16, c.packed, 1_500, 100, v_us, true, e, &[]);
        }

        // Legacy unscaled per-rung RunningTime EWMA over identical warm-up + ramp.
        let mut legacy_verify = [RunningTime::default(); 5];
        for (i, &p) in packeds.iter().enumerate() {
            for _ in 0..12 {
                legacy_verify[i].observe(true_verify(p, 0.0));
            }
        }
        let mut legacy_toks = 0u64;
        let mut legacy_us = 0u64;
        let mut legacy_wide = 0usize;
        let mut rate_tok = 20.0f64 * 4.0;
        let mut rate_us = 11_600.0f64 * 4.0;
        let expected = [20.0, 21.0, 22.0, 23.0, 24.0];
        for r in 0..180usize {
            let frac = (r as f64 / 90.0).min(1.0);
            let lambda = (rate_tok / rate_us).max(1e-6);
            let mut chosen = 0usize;
            for u in 0..5 {
                chosen = u;
                if u + 1 >= 5 {
                    break;
                }
                let t_u = 1_600.0 + legacy_verify[u].mean_us;
                let mut up = false;
                for v in (u + 1)..5 {
                    let t_v = 1_600.0 + legacy_verify[v].mean_us;
                    if (expected[v] - expected[u]) - lambda * (t_v - t_u) > 0.0 {
                        up = true;
                        break;
                    }
                }
                if !up {
                    break;
                }
            }
            let p = packeds[chosen];
            let v_us = true_verify(p, frac);
            let e = true_emit(p);
            if p >= 48 {
                legacy_wide += 1;
            }
            legacy_toks += e as u64;
            legacy_us += 1_600 + v_us;
            legacy_verify[chosen].observe(v_us);
            rate_tok = rate_tok * 0.90 + e as f64;
            rate_us = rate_us * 0.90 + (1_600 + v_us) as f64;
        }

        let drift_tps = (drift_toks as f64) * 1e6 / (drift_us as f64);
        let legacy_tps = (legacy_toks as f64) * 1e6 / (legacy_us as f64);
        eprintln!(
            "Narrow B=16 16k->150k context ramp A/B (180 rounds): legacy={legacy_tps:.1} tok/s (wide_cascade={legacy_wide}) vs drift={drift_tps:.1} tok/s (dinkelbach_wide={drift_wide})"
        );
        assert_eq!(
            drift_wide, 0,
            "drift-tracked SplitDepthController must trigger 0 false wide cascades"
        );
        assert!(
            legacy_wide >= 25,
            "legacy 64-window EWMA must exhibit severe stale-rung inversion cascade (got {legacy_wide})"
        );
        assert!(
            drift_tps > legacy_tps * 1.04,
            "expected >4% net throughput gain over legacy EWMA inversion: drift={drift_tps:.1} vs legacy={legacy_tps:.1}"
        );
    }
}
