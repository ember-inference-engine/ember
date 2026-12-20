//! Local stability tracking and retrospective auditing for `HeteroSplit`
//! Phase-1 -> Phase-2 stream chaining and masked midpoint deferral.
use super::super::dp_ep_split_depth::{
    MAX_DP_EP_SPLIT_RUNGS, SPLIT_CHAIN_AUDIT_INTERVAL, SPLIT_CHAIN_WARMUP_STREAK,
};
use super::{
    NamedSpecGraph, SplitDepthController, SplitLaneInput, SplitVerifyChoice, SplitVerifyReason,
};

/// Fraction of standalone `(verify_v - verify_u)` latency that couples through
/// the 40 lockstep EP4 MoE AllToAll + shared MoE FFN layers into the sibling
/// prefill GPU's makespan when upgrading into an SA-extended verifier rung
/// (`packed > batch * (prop_depth + 1)` on `width > prop_depth + 1` packages).
///
/// Calibrated directly from live 140-session DP4-EP4 `/metrics` on 4x RTX PRO
/// 6000 Blackwell (`b32w16p192v -> b32w16p512v` `+20.3..+29.7 ms`, `b16w16p96v ->
/// b16w16p256v` `+8.9 ms`, `b8w16p48v -> b8w16p128v` `+3.8..+7.1 ms`, `b6w16p36v ->
/// b6w16p96v` `+9.9 ms`, matching `~30%` of standalone verify delta).
pub(super) const HETERO_SA_EP_COUPLING_FRACTION: f64 = 0.30;

/// Returns `Some(batch * (prop_depth + 1))` when `candidates` belongs to an
/// SA-extended package (`width > prop_depth + 1`), or `None` on standard non-SA
/// packages (`width == prop_depth + 1`) so non-SA selection stays bit-identical.
#[inline]
pub(super) fn hetero_candidates_dspark_cap(
    batch: usize,
    candidates: &[&NamedSpecGraph],
) -> Option<usize> {
    let prop_depth = candidates.first().map_or(0, |c| c.graph.drafts);
    let has_sa_extended = candidates
        .iter()
        .any(|c| c.graph.width > c.graph.drafts.saturating_add(1));
    if has_sa_extended && prop_depth > 0 {
        let cap = batch.saturating_mul(prop_depth.saturating_add(1));
        (cap > 0).then_some(cap)
    } else {
        None
    }
}

/// Effective `HeteroSplit` wave makespan (`us`) for measured rung `v` (`p_v > p_u`)
/// relative to baseline rung `u` (`m_u = verify_u.max(prefill_us)`).
///
/// Standard base DSpark rungs (`!sa_extended`) return `verify_v.max(prefill_us)`
/// unchanged. SA-extended rungs (`p_v > dspark_cap`, e.g. `+320` padded tokens
/// per decode rank on `b32w16p192v -> b32w16p512v`) add EP4 AllToAll + shared
/// MoE FFN coupling so wide padded cliff jumps are never priced at `0 ms`
/// marginal cost when standalone `verify_v <= prefill_us`.
#[inline]
pub(super) fn hetero_effective_makespan_us(
    p_u: usize,
    verify_u: f64,
    p_v: usize,
    verify_v: f64,
    prefill_us: f64,
    m_u: f64,
    sa_extended: bool,
) -> f64 {
    let base = verify_v.max(prefill_us);
    if !sa_extended || p_v <= p_u {
        return base;
    }
    let added = (p_v - p_u) as f64;
    let linear_upper = verify_u * (added / (p_u.max(1) as f64));
    let standalone_delta_us = if verify_v > verify_u {
        (verify_v - verify_u).min(linear_upper)
    } else {
        // Guard against an inverted hetero-inflated `verify_u >= verify_v` sample.
        0.5 * verify_v * (added / (p_v.max(1) as f64))
    };
    base.max(m_u + HETERO_SA_EP_COUPLING_FRACTION * standalone_delta_us)
}

/// Causal probe admission for an unmeasured SA-extended rung `p_probe > p_u`
/// behind `verify_u < prefill_us`: extrapolates standalone verify growth via
/// linear-in-packed scaling (`0.5 * verify_u * (p_probe - p_u) / p_u`, matching
/// `estimated_verify_us_from_stats`), applies EP-coupled makespan pricing, and
/// admits a `CostCalibration` probe only when expected `gain` improves
/// tokens/makespan (preventing spurious cliff probes that break `HeteroSplit`
/// stream chaining).
#[inline]
pub(super) fn hetero_unmeasured_sa_probe_improves(
    p_u: usize,
    verify_u: f64,
    p_probe: usize,
    prefill_us: f64,
    e_u: f64,
    gain: f64,
) -> bool {
    if gain <= f64::EPSILON || p_probe <= p_u {
        return false;
    }
    let added = (p_probe - p_u) as f64;
    let est_delta_us = 0.5 * verify_u * (added / (p_u.max(1) as f64));
    let est_verify_probe = verify_u + est_delta_us;
    let m_u = verify_u.max(prefill_us);
    let est_m_probe = est_verify_probe
        .max(prefill_us)
        .max(m_u + HETERO_SA_EP_COUPLING_FRACTION * est_delta_us);
    if est_m_probe <= m_u {
        gain > f64::EPSILON
    } else {
        gain * m_u > e_u * (est_m_probe - m_u)
    }
}

/// Per-`(batch, verify_budget, prefill_floor_bucket_10ms)` local stability
/// state enabling zero-midpoint stream chaining (unmasked) and deferred
/// post-verify confidence auditing (masked) on steady `HeteroSplit` waves.
#[derive(Clone, Debug, Default)]
pub(super) struct HeteroSplitChainEntry {
    settled_packed: usize,
    rung_count: usize,
    packeds: [usize; MAX_DP_EP_SPLIT_RUNGS],
    streak: u32,
    chained_since_audit: u32,
    pending_disagreement: bool,
    /// Last draft-duration estimate (`us`) used on live midpoint selection for
    /// this key so cold-ramp retrospective audits (when `draft_us` has 0 steady
    /// samples) stay on the exact same makespan basis as live selection.
    last_draft_est_us: f64,
}

impl SplitDepthController {
    fn hetero_chain_key(
        batch: usize,
        verify_budget: usize,
        prefill_floor_us: Option<u64>,
    ) -> Option<(usize, usize, u64)> {
        let pf = prefill_floor_us.filter(|&us| us > 0)?;
        Some((batch, verify_budget, pf / 10_000))
    }

    /// Unified `prefill_wave_us = prefill_floor_us + draft_est_us` basis shared
    /// by live `HeteroSplit` midpoint selection (`choose_hetero_split_verifier`)
    /// and post-verify retrospective auditing (`observe_hetero_chained_retrospective_with_draft`).
    ///
    /// Both `measured_total_us(batch, packed)` (`draft_us.mean_us + mid + verify + host`)
    /// and `prefill_wave_us` use the smoothed per-batch `draft_us.mean_us` once
    /// sampled so `draft_us.mean_us` cancels apples-to-apples in
    /// `max(T_verify_wave(v), T_prefill_wave)` instead of letting single-wave
    /// `observed_draft_us` host jitter create phantom prefill slack or spurious
    /// retrospective disagreements. Falls back to `observed_draft_us` while cold
    /// (`draft_us.samples == 0`).
    #[must_use]
    pub(crate) fn hetero_prefill_wave_us(
        &self,
        batch: usize,
        prefill_floor_us: Option<u64>,
        observed_draft_us: Option<u64>,
    ) -> Option<f64> {
        let pf = prefill_floor_us?;
        let draft_est = self
            .draft_us
            .get(&batch)
            .filter(|t| t.samples > 0)
            .map(|t| t.mean_us)
            .or_else(|| observed_draft_us.map(|d| d as f64))
            .unwrap_or(0.0);
        Some(pf as f64 + draft_est)
    }

    /// Predict a Phase-2 verifier index before Phase 1 launches on a
    /// `HeteroSplit` wave so:
    /// - Unmasked waves chain Phase 1 (`packed-proposal`) and Phase 2
    ///   (`packed-verify`) back-to-back on `self.stream` without a midpoint
    ///   `cuStreamSynchronize`.
    /// - Masked DSML waves skip Phase-1 `proposal_confidence` D2H + midpoint
    ///   causal-matrix compute, publish masks directly for the predicted rung,
    ///   launch Phase 2 immediately, and audit retrospectively post-verify.
    pub(crate) fn predict_hetero_chained_index(
        &mut self,
        batch: usize,
        verify_budget: usize,
        prefill_floor_us: Option<u64>,
        candidates: &[NamedSpecGraph],
        total_ceiling: usize,
    ) -> Option<(usize, SplitVerifyReason)> {
        if candidates.is_empty() {
            return None;
        }
        if candidates.len() == 1 {
            return Some((0, SplitVerifyReason::SingleCandidate));
        }
        if total_ceiling <= candidates[0].graph.packed {
            return Some((0, SplitVerifyReason::CeilingCap));
        }
        let key = Self::hetero_chain_key(batch, verify_budget, prefill_floor_us)?;
        let rung_count = candidates.len().min(MAX_DP_EP_SPLIT_RUNGS);
        let entry = self.hetero_chain.get_mut(&key)?;
        if entry.pending_disagreement {
            entry.pending_disagreement = false;
            entry.streak = 0;
            entry.chained_since_audit = 0;
            return None;
        }
        if entry.streak < SPLIT_CHAIN_WARMUP_STREAK || entry.rung_count != rung_count {
            return None;
        }
        if !candidates
            .iter()
            .take(rung_count)
            .enumerate()
            .all(|(i, c)| c.graph.packed == entry.packeds[i])
        {
            return None;
        }
        let idx = candidates
            .iter()
            .take(rung_count)
            .position(|c| c.graph.packed == entry.settled_packed)?;
        if idx > 0 && total_ceiling <= candidates[idx - 1].graph.packed {
            return None;
        }
        if entry.chained_since_audit >= SPLIT_CHAIN_AUDIT_INTERVAL {
            entry.chained_since_audit = 0;
            return None;
        }
        entry.chained_since_audit = entry.chained_since_audit.saturating_add(1);
        Some((idx, SplitVerifyReason::Dinkelbach))
    }

    /// Record a midpoint-synced `HeteroSplit` causal selection along with the
    /// wave's observed Phase-1 `draft_us` so cold-ramp retrospective audits
    /// (before `draft_us` has steady samples) share the exact live draft basis.
    pub(crate) fn observe_hetero_midpoint_with_draft(
        &mut self,
        batch: usize,
        verify_budget: usize,
        prefill_floor_us: Option<u64>,
        observed_draft_us: u64,
        candidates: &[NamedSpecGraph],
        choice: SplitVerifyChoice,
    ) {
        let Some(key) = Self::hetero_chain_key(batch, verify_budget, prefill_floor_us) else {
            return;
        };
        let rung_count = candidates.len().min(MAX_DP_EP_SPLIT_RUNGS);
        if rung_count <= 1 {
            return;
        }
        let mut packeds = [0usize; MAX_DP_EP_SPLIT_RUNGS];
        for (i, c) in candidates.iter().take(rung_count).enumerate() {
            packeds[i] = c.graph.packed;
        }
        let draft_est_us = self
            .draft_us
            .get(&batch)
            .filter(|t| t.samples > 0)
            .map_or(observed_draft_us as f64, |t| t.mean_us);
        let entry = self.hetero_chain.entry(key).or_default();
        entry.pending_disagreement = false;
        entry.chained_since_audit = 0;
        entry.last_draft_est_us = draft_est_us;
        if choice.reason == SplitVerifyReason::CostCalibration {
            entry.streak = 0;
            return;
        }
        if entry.settled_packed == choice.packed
            && entry.rung_count == rung_count
            && entry.packeds[..rung_count] == packeds[..rung_count]
        {
            entry.streak = entry.streak.saturating_add(1);
        } else {
            entry.settled_packed = choice.packed;
            entry.rung_count = rung_count;
            entry.packeds = packeds;
            entry.streak = 1;
        }
    }

    /// Retrospectively verify a chained or deferred-audit `HeteroSplit` wave
    /// against its post-verify `proposal_confidence`: any disagreement or
    /// missing confidence immediately resets stability so the next wave
    /// re-elects at the midpoint. Returns `true` when the retrospective choice
    /// agreed with `chosen_packed` (or no multi-rung audit applied).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn observe_hetero_chained_retrospective_with_draft(
        &mut self,
        batch: usize,
        verify_budget: usize,
        prefill_floor_us: Option<u64>,
        observed_draft_us: Option<u64>,
        candidates: &[&NamedSpecGraph],
        lanes: &[SplitLaneInput<'_>],
        chosen_packed: usize,
        have_confidence: bool,
        fallback_wave_us_for: impl Fn(&NamedSpecGraph) -> Option<f64>,
    ) -> bool {
        let Some(key) = Self::hetero_chain_key(batch, verify_budget, prefill_floor_us) else {
            return true;
        };
        if candidates.len() <= 1 {
            return true;
        }
        let disagrees = if !have_confidence {
            true
        } else {
            let fallback_draft = self
                .hetero_chain
                .get(&key)
                .map_or(0.0, |entry| entry.last_draft_est_us);
            let draft_est = self
                .draft_us
                .get(&batch)
                .filter(|t| t.samples > 0)
                .map(|t| t.mean_us)
                .or_else(|| observed_draft_us.map(|d| d as f64))
                .unwrap_or(fallback_draft);
            let prefill_wave_us = prefill_floor_us.map(|pf| pf as f64 + draft_est);
            let retro = self.choose_hetero_verify_graph_causal(
                batch,
                lanes,
                candidates,
                prefill_wave_us,
                |cand| {
                    self.measured_total_us(batch, cand.graph.packed)
                        .or_else(|| fallback_wave_us_for(cand))
                },
            );
            retro.packed != chosen_packed
        };
        if disagrees {
            if let Some(entry) = self.hetero_chain.get_mut(&key) {
                entry.pending_disagreement = true;
                entry.streak = 0;
                entry.chained_since_audit = 0;
            }
            return false;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_verifier(batch: usize, packed: usize) -> NamedSpecGraph {
        NamedSpecGraph {
            name: format!("packed-verify{batch}x8-drafts7-tokens{packed}"),
            graph: ember_core::mtp::SpecGraph {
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

    #[test]
    fn hetero_retrospective_audit_matches_live_draft_basis_under_variable_draft_latency() {
        let mut ctrl = SplitDepthController::default();
        let batch = 64usize;
        let verifiers = vec![
            make_verifier(batch, 128),
            make_verifier(batch, 256),
            make_verifier(batch, 512),
        ];
        let v_refs: Vec<&NamedSpecGraph> = verifiers.iter().collect();
        let conf = [0.88f32, 0.80, 0.72, 0.62, 0.50, 0.35, 0.20];
        let lanes: Vec<SplitLaneInput<'_>> = (0..batch)
            .map(|s| SplitLaneInput {
                slot: s,
                generation: 1,
                ceiling: 8,
                confidence: &conf,
            })
            .collect();
        let prefill_floor_us = Some(80_000u64);
        let fallback_wave_us = |cand: &NamedSpecGraph| match cand.graph.packed {
            128 => Some(105_000.0),
            256 => Some(125_000.0),
            _ => Some(260_000.0),
        };

        // Case 1: Cold ramp (`draft_us.samples == 0`, `steady == false` on HeteroSplit).
        // `observe_hetero_midpoint_with_draft` records `last_draft_est_us = 40_000`, so even on a
        // chained wave (`observed_draft_us = None`), retrospective audit uses the exact same
        // `draft_est` (`80_000 + 40_000 = 120_000`) instead of `0.0` (`80_000`) which would flip
        // rungs!
        let cold_draft_us = 40_000u64;
        let prefill_wave_us =
            ctrl.hetero_prefill_wave_us(batch, prefill_floor_us, Some(cold_draft_us));
        let live_choice = ctrl.choose_hetero_verify_graph_causal(
            batch,
            &lanes,
            &v_refs,
            prefill_wave_us,
            fallback_wave_us,
        );
        for _ in 0..SPLIT_CHAIN_WARMUP_STREAK {
            ctrl.observe_hetero_midpoint_with_draft(
                batch,
                512,
                prefill_floor_us,
                cold_draft_us,
                &verifiers,
                live_choice,
            );
        }
        let (idx, _) = ctrl
            .predict_hetero_chained_index(batch, 512, prefill_floor_us, &verifiers, batch * 8)
            .expect("settled cold-ramp HeteroSplit must predict chained verifier");
        assert_eq!(verifiers[idx].graph.packed, live_choice.packed);
        assert!(
            ctrl.observe_hetero_chained_retrospective_with_draft(
                batch,
                512,
                prefill_floor_us,
                None,
                &v_refs,
                &lanes,
                live_choice.packed,
                true,
                fallback_wave_us,
            ),
            "cold-ramp chained retrospective audit must agree with live choice using recorded last_draft_est_us"
        );

        // Case 2: Warm steady `draft_us` EMA calibrated at `35_000 us` with
        // calibrated verify costs `128 -> 70_000`, `256 -> 85_000`, `512 -> 130_000`
        // (so `measured_total_us` is `106_000`, `121_000`, `166_000` with `mid=1_000`).
        // With `prefill_floor_us = 85_000` (`prefill_wave_us = 120_000`), rung `256`
        // (`121_000`) sits right on the sibling prefill makespan while `512` (`166_000`)
        // stretches past it. Single-wave draft jitter (`20_000` vs `65_000`) must keep
        // live `choose_hetero_verify_graph_causal` pinned on `256` (whereas mixing raw
        // `observed_draft_us` against smoothed `measured_total_us` would flip rungs).
        let mut warm = SplitDepthController::default();
        for _ in 0..crate::mtp_serve::split_depth::SPLIT_COST_PROBE_SAMPLES {
            warm.observe_round(batch, 128, 35_000, 1_000, 70_000, true, 128, &[]);
            warm.observe_round(batch, 256, 35_000, 1_000, 85_000, true, 220, &[]);
            warm.observe_round(batch, 512, 35_000, 1_000, 130_000, true, 250, &[]);
        }
        let warm_floor = Some(85_000u64);
        // Mixing raw `observed_draft_us = 65_000` against smoothed `measured_total_us`
        // would falsely manufacture +30ms of phantom prefill slack and flip to 512.
        let unsmoothed_high = warm.choose_hetero_verify_graph_causal(
            batch,
            &lanes,
            &v_refs,
            Some(85_000.0 + 65_000.0),
            |cand| warm.measured_total_us(batch, cand.graph.packed),
        );
        assert_eq!(
            unsmoothed_high.packed, 512,
            "test setup must sit near the makespan boundary where unsmoothed +30ms jitter flips rungs"
        );
        let live_low = warm.choose_hetero_verify_graph_causal(
            batch,
            &lanes,
            &v_refs,
            warm.hetero_prefill_wave_us(batch, warm_floor, Some(20_000)),
            |cand| warm.measured_total_us(batch, cand.graph.packed),
        );
        let live_high = warm.choose_hetero_verify_graph_causal(
            batch,
            &lanes,
            &v_refs,
            warm.hetero_prefill_wave_us(batch, warm_floor, Some(65_000)),
            |cand| warm.measured_total_us(batch, cand.graph.packed),
        );
        assert_eq!(live_low.packed, 256);
        assert_eq!(live_high.packed, 256);
        for &jitter_draft_us in &[20_000u64, 65_000, 35_000] {
            warm.observe_hetero_midpoint_with_draft(
                batch,
                512,
                warm_floor,
                jitter_draft_us,
                &verifiers,
                live_high,
            );
        }
        let (warm_idx, _) = warm
            .predict_hetero_chained_index(batch, 512, warm_floor, &verifiers, batch * 8)
            .expect("warm HeteroSplit must settle across variable draft jitter");
        assert_eq!(verifiers[warm_idx].graph.packed, 256);
        assert!(warm.observe_hetero_chained_retrospective_with_draft(
            batch,
            512,
            warm_floor,
            None,
            &v_refs,
            &lanes,
            256,
            true,
            |_| None,
        ));
        // A real confidence regime drop must still trigger retrospective disagreement.
        let low_conf = [0.05f32; 7];
        let low_lanes: Vec<SplitLaneInput<'_>> = (0..batch)
            .map(|s| SplitLaneInput {
                slot: s,
                generation: 1,
                ceiling: 8,
                confidence: &low_conf,
            })
            .collect();
        assert!(!warm.observe_hetero_chained_retrospective_with_draft(
            batch,
            512,
            warm_floor,
            None,
            &v_refs,
            &low_lanes,
            256,
            true,
            |_| None,
        ));
        assert_eq!(
            warm.predict_hetero_chained_index(batch, 512, warm_floor, &verifiers, batch * 8),
            None,
            "retrospective disagreement must immediately force next-wave midpoint re-election"
        );
    }

    #[test]
    fn hetero_remaining_one_ceiling_contributes_zero_delta_e_and_steals_no_budget() {
        let ctrl = SplitDepthController::default();
        let batch = 16usize;
        let verifiers = [
            make_verifier(batch, 16),
            make_verifier(batch, 32),
            make_verifier(batch, 64),
        ];
        let v_refs: Vec<&NamedSpecGraph> = verifiers.iter().collect();
        let high_conf = [0.99f32; 7];
        let lanes_with_conf: Vec<SplitLaneInput<'_>> = (0..batch)
            .map(|s| SplitLaneInput {
                slot: s,
                generation: 1,
                ceiling: 1,
                confidence: &high_conf,
            })
            .collect();
        let lanes_empty: Vec<SplitLaneInput<'_>> = (0..batch)
            .map(|s| SplitLaneInput {
                slot: s,
                generation: 1,
                ceiling: 1,
                confidence: &[],
            })
            .collect();
        let (exp_a, de_a) =
            ctrl.causal_rung_matrix_with_floor(&lanes_with_conf, &[16, 32, 64], Some(0));
        let (exp_b, de_b) =
            ctrl.causal_rung_matrix_with_floor(&lanes_empty, &[16, 32, 64], Some(0));
        assert_eq!(exp_a[..3], [16.0, 16.0, 16.0]);
        assert_eq!(exp_b[..3], [16.0, 16.0, 16.0]);
        assert!(de_a.iter().all(|&d| d.abs() < 1e-12));
        assert!(de_b.iter().all(|&d| d.abs() < 1e-12));
        let chosen = ctrl.choose_hetero_verify_graph_causal(
            batch,
            &lanes_empty,
            &v_refs,
            Some(500_000.0),
            |c| Some(c.graph.packed as f64 * 1_000.0),
        );
        assert_eq!(chosen.packed, 16);
    }

    fn make_sa16_verifier(batch: usize, packed: usize) -> NamedSpecGraph {
        NamedSpecGraph {
            name: format!("packed-verify{batch}x16-drafts5-tokens{packed}"),
            graph: ember_core::mtp::SpecGraph {
                batch,
                width: 16,
                drafts: 5,
                packed,
            },
            device_prefix: true,
            draft_bindings: false,
            state_rows_per_request: 16,
            draft_cursor_lag: None,
        }
    }

    #[test]
    fn hetero_sa_cliff_ep_coupled_makespan_rejects_weak_prose_and_unlocks_verbatim_dsml() {
        let ctrl = SplitDepthController::default();

        // Export #1 B=32 w16d5 menu (`dspark_cap = 32 * 6 = 192`, SA cliff = 512).
        let b32_graphs: Vec<NamedSpecGraph> = [48, 64, 78, 96, 128, 157, 192, 512]
            .into_iter()
            .map(|p| make_sa16_verifier(32, p))
            .collect();
        let b32_refs: Vec<&NamedSpecGraph> = b32_graphs.iter().collect();
        let b32_times = |g: &NamedSpecGraph| match g.graph.packed {
            48 => Some(40_000.0),
            64 => Some(44_700.0),
            78 => Some(48_800.0),
            96 => Some(54_000.0),
            128 => Some(60_000.0),
            157 => Some(65_000.0),
            192 => Some(70_000.0),
            512 => Some(140_000.0),
            _ => None,
        };
        let dspark_only: [f32; 5] = [0.92, 0.85, 0.72, 0.55, 0.38];
        // Weak Prose k=3 SA trigger (p_SA = 0.46 -> marginal ~0.46, 0.21, 0.10...).
        let weak_sa: [f32; 15] = [
            0.94, 0.90, 0.86, 0.82, 0.78, 0.46, 0.46, 0.46, 0.46, 0.46, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        // Strong verbatim DsmlValue SA trigger (10 SA tokens at 0.92 -> ~6.5 expected tokens).
        let strong_sa: [f32; 15] = [
            0.98, 0.97, 0.96, 0.95, 0.94, 0.92, 0.92, 0.92, 0.92, 0.92, 0.92, 0.92, 0.92, 0.92,
            0.92,
        ];

        // 1. Live swarm scenario: 32 active lanes, 2 with weak Prose k=3 SA hits behind
        //    150 ms prefill (`verify(512) = 140 ms <= 150 ms`). EP-coupled makespan prices
        //    `192 -> 512` at `+21 ms`, keeping the wave at `192` instead of burning +25 ms
        //    for ~1.6 expected tokens.
        let weak_lanes: Vec<SplitLaneInput<'_>> = (0..32)
            .map(|slot| {
                if slot < 2 {
                    SplitLaneInput {
                        slot,
                        generation: 1,
                        ceiling: 11,
                        confidence: &weak_sa[..10],
                    }
                } else {
                    SplitLaneInput {
                        slot,
                        generation: 1,
                        ceiling: 6,
                        confidence: &dspark_only,
                    }
                }
            })
            .collect();
        let c_weak = ctrl.choose_hetero_verify_graph_causal(
            32,
            &weak_lanes,
            &b32_refs,
            Some(150_000.0),
            b32_times,
        );
        assert_eq!(
            c_weak.packed, 192,
            "2 weak Prose SA lanes must NOT jump b32w16p192v -> b32w16p512v"
        );
        assert_eq!(c_weak.reason, SplitVerifyReason::Dinkelbach);

        // 2. Inverted measurement guard (`verify_u = 145 ms > verify_v = 105 ms`):
        //    weak Prose SA must STILL stay at `192`.
        let inverted_times = |g: &NamedSpecGraph| match g.graph.packed {
            192 => Some(145_000.0),
            512 => Some(105_000.0),
            _ => b32_times(g),
        };
        let c_inv = ctrl.choose_hetero_verify_graph_causal(
            32,
            &weak_lanes,
            &b32_refs,
            Some(150_000.0),
            inverted_times,
        );
        assert_eq!(
            c_inv.packed, 192,
            "inverted hetero-inflated verify_u > verify_v must still guard b32w16p512v"
        );

        // 3. Verbatim DsmlValue SA burst: when all 32 lanes are high-confidence code/tool
        //    lanes and 8 lanes carry 10-token verbatim SA tails, unified waterfill overflows
        //    `P = 192` by ~35+ expected tokens, cleanly clearing the +21 ms EP-coupled cost
        //    and upgrading to `512`. (Whereas 5 verbatim lanes mixed with low-tail DSpark
        //    already fit inside `192` via `#2521` unified waterfill without paying `+21 ms`!)
        let dspark_high: [f32; 5] = [0.96, 0.94, 0.91, 0.88, 0.84];
        let strong_lanes: Vec<SplitLaneInput<'_>> = (0..32)
            .map(|slot| {
                if slot < 8 {
                    SplitLaneInput {
                        slot,
                        generation: 1,
                        ceiling: 16,
                        confidence: &strong_sa,
                    }
                } else {
                    SplitLaneInput {
                        slot,
                        generation: 1,
                        ceiling: 6,
                        confidence: &dspark_high,
                    }
                }
            })
            .collect();
        let c_strong = ctrl.choose_hetero_verify_graph_causal(
            32,
            &strong_lanes,
            &b32_refs,
            Some(150_000.0),
            b32_times,
        );
        assert_eq!(
            c_strong.packed, 512,
            "8 verbatim DsmlValue SA lanes overflowing high-conf P=192 must unlock b32w16p512v"
        );
        assert_eq!(c_strong.reason, SplitVerifyReason::Dinkelbach);

        // 4. B=1 (C1) `[2, 3, 4, 6, 16]`: single moderate SA hit still upgrades `6 -> 16`.
        let b1_graphs: Vec<NamedSpecGraph> = [2, 3, 4, 6, 16]
            .into_iter()
            .map(|p| make_sa16_verifier(1, p))
            .collect();
        let b1_refs: Vec<&NamedSpecGraph> = b1_graphs.iter().collect();
        let b1_times = |g: &NamedSpecGraph| match g.graph.packed {
            2 => Some(6_700.0),
            3 => Some(6_700.0),
            4 => Some(6_900.0),
            6 => Some(8_200.0),
            16 => Some(15_300.0),
            _ => None,
        };
        let b1_lane = [SplitLaneInput {
            slot: 0,
            generation: 1,
            ceiling: 11,
            confidence: &weak_sa[..10],
        }];
        let c_b1 =
            ctrl.choose_hetero_verify_graph_causal(1, &b1_lane, &b1_refs, Some(30_000.0), b1_times);
        assert_eq!(
            c_b1.packed, 16,
            "B=1 SA hit must still upgrade b1w16p6v -> b1w16p16v"
        );

        // 5. B=16 `[24, 32, 39, 48, 64, 78, 96, 256]`: 1 weak Prose lane stays on `96`,
        //    while 2 verbatim DsmlValue lanes upgrade to `256`.
        let b16_graphs: Vec<NamedSpecGraph> = [24, 32, 39, 48, 64, 78, 96, 256]
            .into_iter()
            .map(|p| make_sa16_verifier(16, p))
            .collect();
        let b16_refs: Vec<&NamedSpecGraph> = b16_graphs.iter().collect();
        let b16_times = |g: &NamedSpecGraph| match g.graph.packed {
            24 => Some(28_000.0),
            32 => Some(30_000.0),
            39 => Some(33_000.0),
            48 => Some(35_700.0),
            64 => Some(40_000.0),
            78 => Some(44_000.0),
            96 => Some(48_000.0),
            256 => Some(86_000.0),
            _ => None,
        };
        let b16_weak: Vec<SplitLaneInput<'_>> = (0..16)
            .map(|slot| SplitLaneInput {
                slot,
                generation: 1,
                ceiling: if slot == 0 { 11 } else { 6 },
                confidence: if slot == 0 {
                    &weak_sa[..10]
                } else {
                    &dspark_only
                },
            })
            .collect();
        assert_eq!(
            ctrl.choose_hetero_verify_graph_causal(
                16,
                &b16_weak,
                &b16_refs,
                Some(113_000.0),
                b16_times,
            )
            .packed,
            96
        );
        let b16_strong: Vec<SplitLaneInput<'_>> = (0..16)
            .map(|slot| SplitLaneInput {
                slot,
                generation: 1,
                ceiling: if slot < 4 { 16 } else { 6 },
                confidence: if slot < 4 { &strong_sa } else { &dspark_high },
            })
            .collect();
        assert_eq!(
            ctrl.choose_hetero_verify_graph_causal(
                16,
                &b16_strong,
                &b16_refs,
                Some(113_000.0),
                b16_times,
            )
            .packed,
            256
        );

        // 6. Export #2 intermediate SA rung (`192 -> 288 -> 512`): 4 verbatim lanes
        //    overflowing high-conf `192` upgrade cleanly to `288` without paying `512`!
        let b32_mid_graphs: Vec<NamedSpecGraph> = [48, 64, 96, 128, 192, 288, 512]
            .into_iter()
            .map(|p| make_sa16_verifier(32, p))
            .collect();
        let b32_mid_refs: Vec<&NamedSpecGraph> = b32_mid_graphs.iter().collect();
        let b32_mid_times = |g: &NamedSpecGraph| match g.graph.packed {
            288 => Some(92_000.0),
            _ => b32_times(g),
        };
        let four_verbatim: Vec<SplitLaneInput<'_>> = (0..32)
            .map(|slot| SplitLaneInput {
                slot,
                generation: 1,
                ceiling: if slot < 4 { 16 } else { 6 },
                confidence: if slot < 4 { &strong_sa } else { &dspark_high },
            })
            .collect();
        assert_eq!(
            ctrl.choose_hetero_verify_graph_causal(
                32,
                &four_verbatim,
                &b32_mid_refs,
                Some(150_000.0),
                b32_mid_times,
            )
            .packed,
            288,
            "4 verbatim lanes on B=32 must land on intermediate Export #2 rung 288, not 512"
        );
    }

    #[test]
    fn hetero_sa_unmeasured_cliff_probe_cold_and_no_confidence_guard_chaining() {
        let mut ctrl = SplitDepthController::default();
        let b32_graphs: Vec<NamedSpecGraph> = [48, 64, 78, 96, 128, 157, 192, 512]
            .into_iter()
            .map(|p| make_sa16_verifier(32, p))
            .collect();
        let b32_refs: Vec<&NamedSpecGraph> = b32_graphs.iter().collect();
        // `512` is unmeasured (`None`), matching a process where DecodeOnly never probed it.
        let unmeasured_512 = |g: &NamedSpecGraph| match g.graph.packed {
            48 => Some(40_000.0),
            64 => Some(44_700.0),
            78 => Some(48_800.0),
            96 => Some(54_000.0),
            128 => Some(60_000.0),
            157 => Some(65_000.0),
            192 => Some(70_000.0),
            _ => None,
        };
        let dspark_only: [f32; 5] = [0.92, 0.85, 0.72, 0.55, 0.38];
        let weak_sa: [f32; 10] = [0.94, 0.90, 0.86, 0.82, 0.78, 0.46, 0.46, 0.46, 0.46, 0.46];
        let strong_sa: [f32; 15] = [
            0.98, 0.97, 0.96, 0.95, 0.94, 0.92, 0.92, 0.92, 0.92, 0.92, 0.92, 0.92, 0.92, 0.92,
            0.92,
        ];

        let weak_lanes: Vec<SplitLaneInput<'_>> = (0..32)
            .map(|slot| SplitLaneInput {
                slot,
                generation: 1,
                ceiling: if slot == 0 { 11 } else { 6 },
                confidence: if slot == 0 { &weak_sa } else { &dspark_only },
            })
            .collect();

        // 1. Unmeasured `512` behind `verify(192) = 70 ms < prefill = 150 ms`:
        //    weak Prose SA must NOT trigger CostCalibration on `512`, returning Dinkelbach
        //    at `192` so HeteroSplit stream chaining settles cleanly!
        let c_unmeas_weak = ctrl.choose_hetero_verify_graph_causal(
            32,
            &weak_lanes,
            &b32_refs,
            Some(150_000.0),
            unmeasured_512,
        );
        assert_eq!(c_unmeas_weak.packed, 192);
        assert_eq!(c_unmeas_weak.reason, SplitVerifyReason::Dinkelbach);
        for _ in 0..SPLIT_CHAIN_WARMUP_STREAK {
            ctrl.observe_hetero_midpoint_with_draft(
                32,
                512,
                Some(135_000),
                15_000,
                &b32_graphs,
                c_unmeas_weak,
            );
        }
        let (chained_idx, _) = ctrl
            .predict_hetero_chained_index(32, 512, Some(135_000), &b32_graphs, 197)
            .expect("avoiding spurious CostCalibration must unlock HeteroSplit stream chaining");
        assert_eq!(b32_graphs[chained_idx].graph.packed, 192);

        // 2. Unmeasured `512` behind `verify(192) = 70 ms < prefill = 150 ms` WITH
        //    8 verbatim DsmlValue SA lanes overflowing high-conf P=192: DOES admit a
        //    CostCalibration probe on `512`.
        let dspark_high: [f32; 5] = [0.96, 0.94, 0.91, 0.88, 0.84];
        let strong_lanes: Vec<SplitLaneInput<'_>> = (0..32)
            .map(|slot| SplitLaneInput {
                slot,
                generation: 1,
                ceiling: if slot < 8 { 16 } else { 6 },
                confidence: if slot < 8 { &strong_sa } else { &dspark_high },
            })
            .collect();
        let c_unmeas_strong = ctrl.choose_hetero_verify_graph_causal(
            32,
            &strong_lanes,
            &b32_refs,
            Some(150_000.0),
            unmeasured_512,
        );
        assert_eq!(c_unmeas_strong.packed, 512);
        assert_eq!(c_unmeas_strong.reason, SplitVerifyReason::CostCalibration);

        // 3. Short prefill (`verify(192) = 70 ms >= prefill = 50 ms`) landing at `u = 192`
        //    with unmeasured `u + 1 = 512`, plus cold paths (`prefill = None` / `cal_len = 0`):
        //    1 weak SA lane (`total_ceiling = 197`) must NOT fool the `added = p_next - p_u`
        //    divisor into probing `512`.
        let short_prefill_lanes: Vec<SplitLaneInput<'_>> = (0..32)
            .map(|slot| SplitLaneInput {
                slot,
                generation: 1,
                ceiling: if slot == 0 { 11 } else { 6 },
                confidence: if slot == 0 { &weak_sa } else { &dspark_high },
            })
            .collect();
        let c_short = ctrl.choose_hetero_verify_graph_causal(
            32,
            &short_prefill_lanes,
            &b32_refs,
            Some(50_000.0),
            unmeasured_512,
        );
        assert_eq!(c_short.packed, 192);
        assert_eq!(c_short.reason, SplitVerifyReason::Dinkelbach);
        let c_cold_no_pf = ctrl.choose_hetero_verify_graph_causal(
            32,
            &weak_lanes,
            &b32_refs,
            None,
            unmeasured_512,
        );
        assert!(
            c_cold_no_pf.packed <= 192,
            "cold path without prefill_us must stay <= 192 on 1 weak SA lane, got {}",
            c_cold_no_pf.packed
        );
        let c_cold_no_cal = ctrl.choose_hetero_verify_graph_causal(
            32,
            &weak_lanes,
            &b32_refs,
            Some(150_000.0),
            |_| None,
        );
        assert!(
            c_cold_no_cal.packed <= 192,
            "cold path with cal_len==0 must stay <= 192 on 1 weak SA lane, got {}",
            c_cold_no_cal.packed
        );

        // 4. `no_confidence` fallback caps SA-16 packages at base DSpark rung `192`
        //    (never blindly launching `512` without SA evidence) while leaving non-SA untouched.
        let c_noconf_meas =
            ctrl.choose_hetero_verify_graph_no_confidence(32, &b32_refs, Some(150_000.0), |g| {
                match g.graph.packed {
                    192 => Some(70_000.0),
                    512 => Some(110_000.0),
                    _ => unmeasured_512(g),
                }
            });
        assert_eq!(c_noconf_meas.packed, 192);
        let c_noconf_unmeas =
            ctrl.choose_hetero_verify_graph_no_confidence(32, &b32_refs, Some(150_000.0), |_| None);
        assert_eq!(c_noconf_unmeas.packed, 192);
    }

    #[test]
    fn hetero_no_confidence_caps_sa_only_suffix_to_narrowest_rung() {
        let ctrl = SplitDepthController::default();
        // B=32 SA-16 (`dspark_cap = 192`) suffix with only SA-extended rungs `[288, 512]`:
        // without confidence/SA evidence, must stay on narrowest legal rung `288`
        // rather than blindly jumping to cliff `512` (both measured and unmeasured).
        let sa_only_graphs = [make_sa16_verifier(32, 288), make_sa16_verifier(32, 512)];
        let sa_only_refs: Vec<&NamedSpecGraph> = sa_only_graphs.iter().collect();
        let c_measured = ctrl.choose_hetero_verify_graph_no_confidence(
            32,
            &sa_only_refs,
            Some(150_000.0),
            |g| match g.graph.packed {
                288 => Some(92_000.0),
                512 => Some(140_000.0),
                _ => None,
            },
        );
        assert_eq!(c_measured.packed, 288);
        let c_unmeasured = ctrl.choose_hetero_verify_graph_no_confidence(
            32,
            &sa_only_refs,
            Some(150_000.0),
            |_| None,
        );
        assert_eq!(c_unmeasured.packed, 288);

        // Non-SA ladder (`width == drafts + 1`) still picks the widest hidden rung.
        let non_sa = [make_verifier(32, 128), make_verifier(32, 256)];
        let non_sa_refs: Vec<&NamedSpecGraph> = non_sa.iter().collect();
        let c_non_sa =
            ctrl.choose_hetero_verify_graph_no_confidence(32, &non_sa_refs, Some(150_000.0), |g| {
                match g.graph.packed {
                    128 => Some(60_000.0),
                    256 => Some(110_000.0),
                    _ => None,
                }
            });
        assert_eq!(c_non_sa.packed, 256);
    }

    #[test]
    fn hetero_sa_filtration_invariance_and_live_swarm_throughput_ab() {
        let ctrl = SplitDepthController::default();
        let b32_graphs: Vec<NamedSpecGraph> = [48, 64, 78, 96, 128, 157, 192, 512]
            .into_iter()
            .map(|p| make_sa16_verifier(32, p))
            .collect();
        let b32_refs: Vec<&NamedSpecGraph> = b32_graphs.iter().collect();
        let b32_times = |g: &NamedSpecGraph| match g.graph.packed {
            48 => Some(40_000.0),
            64 => Some(44_700.0),
            78 => Some(48_800.0),
            96 => Some(54_000.0),
            128 => Some(60_000.0),
            157 => Some(65_000.0),
            192 => Some(70_000.0),
            512 => Some(140_000.0),
            _ => None,
        };

        // 1. Strict `\mathcal{F}_{P_u}` filtration invariance at P=192: mutating
        //    unadmitted SA tail depths d >= 6 (behind the immediate SA frontier d=5)
        //    must produce bit-identical `packed` and `expected_emitted`.
        let hi_sa = [
            0.92f32, 0.85, 0.72, 0.55, 0.38, 0.46, 0.999, 0.999, 0.999, 0.999,
        ];
        let lo_sa = [
            0.92f32, 0.85, 0.72, 0.55, 0.38, 0.46, 0.001, 0.001, 0.001, 0.001,
        ];
        // Keep d=0..=5 identical across `hi_sa` and `lo_sa`.
        assert_eq!(hi_sa[..6], lo_sa[..6]);
        let dspark_only: [f32; 5] = [0.92, 0.85, 0.72, 0.55, 0.38];
        fn make_lanes<'a>(sa: &'a [f32; 10], base: &'a [f32; 5]) -> Vec<SplitLaneInput<'a>> {
            (0..32)
                .map(|slot| SplitLaneInput {
                    slot,
                    generation: 1,
                    ceiling: if slot == 0 { 11 } else { 6 },
                    confidence: if slot == 0 { sa } else { base },
                })
                .collect()
        }
        let hi_lanes = make_lanes(&hi_sa, &dspark_only);
        let lo_lanes = make_lanes(&lo_sa, &dspark_only);
        let c_hi = ctrl.choose_hetero_verify_graph_causal(
            32,
            &hi_lanes,
            &b32_refs,
            Some(150_000.0),
            b32_times,
        );
        let c_lo = ctrl.choose_hetero_verify_graph_causal(
            32,
            &lo_lanes,
            &b32_refs,
            Some(150_000.0),
            b32_times,
        );
        assert_eq!(c_hi.packed, 192);
        assert_eq!(c_lo.packed, 192);
        assert_eq!(
            c_hi.expected_emitted.to_bits(),
            c_lo.expected_emitted.to_bits(),
            "mutating unadmitted SA depths must keep expected_emitted bit-identical"
        );

        // 2. Live 140-session swarm A/B (`B=32`, 85% weak-Prose waves + 15% verbatim
        //    DsmlValue waves overflowing P=192, realistic EP4 coupling: `p192v = 148 ms`,
        //    `p512v = 174 ms`). Legacy `max(verify_v, prefill_us)` jumps to `512` on 100%
        //    of waves; EP-coupled stays on `192` for weak waves and jumps to `512` on
        //    verbatim overflow waves.
        let dspark_high: [f32; 5] = [0.96, 0.94, 0.91, 0.88, 0.84];
        let strong_sa: [f32; 15] = [
            0.98, 0.97, 0.96, 0.95, 0.94, 0.92, 0.92, 0.92, 0.92, 0.92, 0.92, 0.92, 0.92, 0.92,
            0.92,
        ];
        let weak_sa: [f32; 10] = [0.94, 0.90, 0.86, 0.82, 0.78, 0.46, 0.46, 0.46, 0.46, 0.46];
        let mut legacy_tok = 0.0f64;
        let mut legacy_ms = 0.0f64;
        let mut ep_tok = 0.0f64;
        let mut ep_ms = 0.0f64;
        let mut ep_p512_waves = 0usize;
        for wave in 0..100usize {
            let is_verbatim = wave % 7 == 0; // ~15% verbatim DsmlValue bursts
            let lanes: Vec<SplitLaneInput<'_>> = (0..32)
                .map(|slot| {
                    if is_verbatim && slot < 8 {
                        SplitLaneInput {
                            slot,
                            generation: 1,
                            ceiling: 16,
                            confidence: &strong_sa,
                        }
                    } else if is_verbatim {
                        SplitLaneInput {
                            slot,
                            generation: 1,
                            ceiling: 6,
                            confidence: &dspark_high,
                        }
                    } else if slot < 2 {
                        SplitLaneInput {
                            slot,
                            generation: 1,
                            ceiling: 11,
                            confidence: &weak_sa,
                        }
                    } else {
                        SplitLaneInput {
                            slot,
                            generation: 1,
                            ceiling: 6,
                            confidence: &dspark_only,
                        }
                    }
                })
                .collect();
            let base_emitted = if is_verbatim { 145.0 } else { 111.0 };
            let sa_extra = if is_verbatim { 42.0 } else { 1.8 };
            // Legacy model: `verify(512) = 140 ms <= prefill = 150 ms` -> always picks 512.
            legacy_tok += base_emitted + sa_extra;
            legacy_ms += 174.0;

            let chosen = ctrl.choose_hetero_verify_graph_causal(
                32,
                &lanes,
                &b32_refs,
                Some(150_000.0),
                b32_times,
            );
            if chosen.packed == 512 {
                ep_p512_waves += 1;
                ep_tok += base_emitted + sa_extra;
                ep_ms += 174.0;
            } else {
                assert_eq!(chosen.packed, 192);
                ep_tok += base_emitted;
                ep_ms += 148.0;
            }
        }
        let legacy_tps = legacy_tok / (legacy_ms / 1_000.0);
        let ep_tps = ep_tok / (ep_ms / 1_000.0);
        let gain_pct = 100.0 * (ep_tps / legacy_tps - 1.0);
        eprintln!(
            "HeteroSplit SA EP-Coupled A/B [B=32 live-swarm mix]: legacy={legacy_tps:.1} tok/s (100/100 p512v) -> ep_coupled={ep_tps:.1} tok/s ({ep_p512_waves}/100 p512v) | +{gain_pct:.2}% tok/s, avg_wave={:.1}->{:.1} ms",
            legacy_ms / 100.0,
            ep_ms / 100.0,
        );
        assert_eq!(
            ep_p512_waves, 15,
            "must select p512v on all 15 verbatim waves"
        );
        assert!(
            ep_tps > legacy_tps * 1.10,
            "expected >10% throughput gain on live B=32 HeteroSplit mix (legacy={legacy_tps:.1}, ep={ep_tps:.1})"
        );
    }

    #[test]
    fn hetero_causal_prunes_ceiling_dominated_sa_cliff_and_probes_narrower_and_gap_rungs() {
        let ctrl = SplitDepthController::default();
        let b32_graphs: Vec<NamedSpecGraph> = [48, 64, 78, 96, 128, 157, 192, 512]
            .into_iter()
            .map(|p| make_sa16_verifier(32, p))
            .collect();
        let b32_refs: Vec<&NamedSpecGraph> = b32_graphs.iter().collect();

        let dspark_only: [f32; 5] = [0.92, 0.85, 0.72, 0.55, 0.38];
        let low_dspark: [f32; 5] = [0.10, 0.10, 0.10, 0.10, 0.10];
        let weak_sa: [f32; 10] = [0.94, 0.90, 0.86, 0.82, 0.78, 0.46, 0.46, 0.46, 0.46, 0.46];

        // 1. Pure-DSpark wave (`total_ceiling = 192`) when ONLY SA cliff `512` is measured:
        //    ceiling-dominated `512` must be excluded from `cal_indices` so the wave calibrates
        //    an in-ceiling base rung `<= 192` instead of staying trapped on `512`.
        let pure_dspark_lanes: Vec<SplitLaneInput<'_>> = (0..32)
            .map(|slot| SplitLaneInput {
                slot,
                generation: 1,
                ceiling: 6,
                confidence: &dspark_only,
            })
            .collect();
        let only_512 = |g: &NamedSpecGraph| (g.graph.packed == 512).then_some(140_000.0);
        let c_pure = ctrl.choose_hetero_verify_graph_causal(
            32,
            &pure_dspark_lanes,
            &b32_refs,
            Some(150_000.0),
            only_512,
        );
        assert!(
            c_pure.packed <= 192,
            "pure-DSpark wave must exclude ceiling-dominated 512, got {}",
            c_pure.packed
        );
        assert_eq!(c_pure.reason, SplitVerifyReason::CostCalibration);

        // 2. Weak SA wave (`total_ceiling = 202`, so `512` is not ceiling-dominated) when ONLY
        //    SA-extended `512` is measured behind long prefill: must calibrate a narrower base
        //    rung instead of locking onto SA cliff `512`.
        let weak_sa_lanes: Vec<SplitLaneInput<'_>> = (0..32)
            .map(|slot| {
                if slot < 2 {
                    SplitLaneInput {
                        slot,
                        generation: 1,
                        ceiling: 11,
                        confidence: &weak_sa,
                    }
                } else {
                    SplitLaneInput {
                        slot,
                        generation: 1,
                        ceiling: 6,
                        confidence: &dspark_only,
                    }
                }
            })
            .collect();
        let c_sa_only = ctrl.choose_hetero_verify_graph_causal(
            32,
            &weak_sa_lanes,
            &b32_refs,
            Some(150_000.0),
            only_512,
        );
        assert!(
            c_sa_only.packed <= 192,
            "weak SA wave with only 512 measured must calibrate a base rung <= 192, got {}",
            c_sa_only.packed
        );
        assert_eq!(c_sa_only.reason, SplitVerifyReason::CostCalibration);

        // 3. Short prefill (`30 ms`) with ONLY wide base rung `192` (`70 ms`) measured and low
        //    confidence: must probe narrower `48` (`CostCalibration`), while a long prefill
        //    (`150 ms >= 70 ms`) keeps `192` without wasting a probe.
        let low_lanes: Vec<SplitLaneInput<'_>> = (0..32)
            .map(|slot| SplitLaneInput {
                slot,
                generation: 1,
                ceiling: 6,
                confidence: &low_dspark,
            })
            .collect();
        let only_192 = |g: &NamedSpecGraph| (g.graph.packed == 192).then_some(70_000.0);
        let c_short_probe = ctrl.choose_hetero_verify_graph_causal(
            32,
            &low_lanes,
            &b32_refs,
            Some(30_000.0),
            only_192,
        );
        assert_eq!(c_short_probe.packed, 48);
        assert_eq!(c_short_probe.reason, SplitVerifyReason::CostCalibration);
        let c_long_keep = ctrl.choose_hetero_verify_graph_causal(
            32,
            &low_lanes,
            &b32_refs,
            Some(150_000.0),
            only_192,
        );
        assert_eq!(c_long_keep.packed, 192);
        assert_eq!(c_long_keep.reason, SplitVerifyReason::CeilingCap);

        // 4. Measurement gap `[48, 512]` with `64..=192` unmeasured: upgrading past `48` must
        //    probe immediate unmeasured base rung `64` instead of leapfrogging straight to `512`.
        let only_48_and_512 = |g: &NamedSpecGraph| match g.graph.packed {
            48 => Some(40_000.0),
            512 => Some(140_000.0),
            _ => None,
        };
        let c_gap_upgrade = ctrl.choose_hetero_verify_graph_causal(
            32,
            &weak_sa_lanes,
            &b32_refs,
            Some(150_000.0),
            only_48_and_512,
        );
        assert_eq!(c_gap_upgrade.packed, 64);
        assert_eq!(c_gap_upgrade.reason, SplitVerifyReason::CostCalibration);

        // 5. Short prefill (`30 ms`) with `[48, 96, 192]` where `48` (`40 ms`) beats `192`
        //    (`250 ms`) and intermediate `96` is unmeasured: must still probe `96` when its cold
        //    marginal survival clears the threshold.
        let short_graphs: Vec<NamedSpecGraph> = [48, 96, 192]
            .into_iter()
            .map(|p| make_sa16_verifier(32, p))
            .collect();
        let short_refs: Vec<&NamedSpecGraph> = short_graphs.iter().collect();
        let only_48_and_192 = |g: &NamedSpecGraph| match g.graph.packed {
            48 => Some(40_000.0),
            192 => Some(250_000.0),
            _ => None,
        };
        let c_short_gap = ctrl.choose_hetero_verify_graph_causal(
            32,
            &pure_dspark_lanes,
            &short_refs,
            Some(30_000.0),
            only_48_and_192,
        );
        assert_eq!(c_short_gap.packed, 96);
        assert_eq!(c_short_gap.reason, SplitVerifyReason::CostCalibration);
    }
}
