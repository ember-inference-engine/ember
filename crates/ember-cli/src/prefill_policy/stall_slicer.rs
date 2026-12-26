//! Closed-loop Stall-Bounded Preemptive Prefill Slicing Controller
//! (Zero-Jitter Mixed Prefill+Decode QoS).
//!
//! Dynamically bounds the prefill token chunk piggybacked into each
//! heterogeneous DP-EP co-execution wave using live measured device-step EMAs
//! segmented by:
//! - **Decode concurrency bucket** (`<= 4`, `5..=32`, `33..=128`, `> 128` active
//!   decode lanes) so rapid concurrency swings (`C=200 -> C=1` or `C=1 -> C=200`)
//!   neither leave stale high baselines nor corrupt marginal prefill cost.
//! - **KV cache depth bucket** (`<= 8k`, `8k..32k`, `32k..96k`, `> 96k`).
//! - **QoS regime envelope** (independent `interactive_upper_envelope_us` vs
//!   `background_upper_envelope_us`) so intentional `38 ms` background-only
//!   chunks never poison interactive arrival budgets.
//!
//! **DP4-EP4 Lockstep Coordinator Contract:**
//! In lockstep EP4 execution, ranks MUST agree on every shared graph-selection
//! boundary (`coexec` rung vs pure-decode yield). Callers MUST run a single
//! `StallBoundedPrefillSlicer` instance on the **wave coordinator (Rank 0)**
//! via [`StallBoundedPrefillSlicer::observe_fleet_step_us`] and
//! [`StallBoundedPrefillSlicer::plan_fleet_lockstep_slice`] and broadcast the
//! resulting [`StallSliceDecision`] identically to all ranks inside
//! `DpEpStepDecision` — never evaluate independent rank-local timers on a
//! shared collective graph boundary.
//!
//! Pure Rust, `0` `unsafe` blocks, zero heap allocations on the hot path, and
//! strictly monotonic/finite arithmetic (fail-closed on anomalous timestamps).

use anyhow::{ensure, Result};

/// Default interactive ITL target envelope (`15.0 ms`).
pub(crate) const DEFAULT_INTERACTIVE_ITL_TARGET_US: u64 = 15_000;
/// Default background-swarm ITL envelope when no interactive lane is active (`45.0 ms`).
pub(crate) const DEFAULT_BACKGROUND_ITL_TARGET_US: u64 = 45_000;
/// Default minimum prefill slice width (`128` tokens — matches DSV4.1 minimum rung).
pub(crate) const DEFAULT_MIN_PREFILL_SLICE_TOKENS: usize = 128;
/// Default maximum prefill slice width (`8,192` tokens — full wide co-exec ceiling).
pub(crate) const DEFAULT_MAX_PREFILL_SLICE_TOKENS: usize = 8_192;
/// Default consecutive yield steps before granting a starvation-override floor slice.
pub(crate) const DEFAULT_STARVATION_OVERRIDE_STEPS: u32 = 16;

/// Number of KV-context depth buckets for marginal prefill cost estimation.
pub(crate) const KV_DEPTH_BUCKETS: usize = 4;
/// Number of active decode concurrency buckets for baseline decode step EMA.
pub(crate) const DECODE_CONCURRENCY_BUCKETS: usize = 4;

/// Upper KV token bounds (exclusive) for buckets `0..3`; bucket `3` covers `>= 98,304`.
const KV_BUCKET_UPPER_TOKENS: [usize; KV_DEPTH_BUCKETS - 1] = [8_192, 32_768, 98_304];

/// Upper active-decode-lane bounds (inclusive) for concurrency buckets `0..3`;
/// bucket `3` covers `>= 129`.
const DECODE_CONCURRENCY_UPPER_LANES: [usize; DECODE_CONCURRENCY_BUCKETS - 1] = [4, 32, 128];

/// Cold-start prior marginal co-exec prefill costs (microseconds per token)
/// calibrated from 4x RTX PRO 6000 Blackwell PCIe Gen4 @ 325 W/card across KV
/// depths (`<= 8k`, `8k..32k`, `32k..96k`, `> 96k`). Replaced automatically as
/// live co-execution steps report real device timings.
const PRIOR_COEXEC_US_PER_TOK: [f64; KV_DEPTH_BUCKETS] = [6.5, 11.0, 18.5, 28.0];
/// Cold-start prior pure decode step durations (us) per active decode
/// concurrency bucket (`<= 4`, `5..=32`, `33..=128`, `> 128`).
const PRIOR_DECODE_BASE_US_BY_C: [f64; DECODE_CONCURRENCY_BUCKETS] =
    [3_200.0, 5_500.0, 8_500.0, 11_500.0];

/// Minimum plausible marginal cost per prefill token (`0.5 us/tok`) preventing
/// divide-by-zero or noisy zero-cost observations from over-committing chunks.
const MIN_US_PER_TOK: f64 = 0.5;
/// Maximum clamped marginal cost per prefill token (`500 us/tok`).
const MAX_US_PER_TOK: f64 = 500.0;
/// Maximum clamped single-step duration (`5 s`) for EMA outlier hygiene.
const MAX_OBSERVED_STEP_US: f64 = 5_000_000.0;

/// Configuration for [`StallBoundedPrefillSlicer`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct StallSliceConfig {
    /// Strict ITL ceiling (us) when at least one interactive QoS lane is active.
    pub(crate) interactive_itl_target_us: u64,
    /// Relaxed ITL ceiling (us) when only background swarm decode lanes are active.
    pub(crate) background_itl_target_us: u64,
    /// Minimum slice tokens admitted whenever a slice is permitted or starvation
    /// override fires.
    pub(crate) min_slice_tokens: usize,
    /// Hard maximum slice tokens (returned unchanged when `active_decode_lanes == 0`).
    pub(crate) max_slice_tokens: usize,
    /// Consecutive rounds a waiting prefill may yield to interactive decode
    /// before receiving a guaranteed `min_slice_tokens` forward-progress slice.
    pub(crate) starvation_override_steps: u32,
    /// Headroom safety factor in basis points (`0..=10_000`, e.g. `8_800` = `88%`
    /// of target envelope reserved for deterministic jitter margin).
    pub(crate) envelope_headroom_bps: u32,
    /// EMA smoothing factor for steady decode & per-token cost updates (`0 < alpha <= 1`).
    pub(crate) ema_alpha: f64,
    /// Fast-attack EMA factor when observed co-exec latency exceeds the current
    /// upper envelope (rapid clamp within 1–2 steps of a prefill storm).
    pub(crate) attack_alpha: f64,
    /// Slow-decay EMA factor as observed latency recovers below the upper envelope.
    pub(crate) decay_alpha: f64,
}

impl Default for StallSliceConfig {
    fn default() -> Self {
        Self {
            interactive_itl_target_us: DEFAULT_INTERACTIVE_ITL_TARGET_US,
            background_itl_target_us: DEFAULT_BACKGROUND_ITL_TARGET_US,
            min_slice_tokens: DEFAULT_MIN_PREFILL_SLICE_TOKENS,
            max_slice_tokens: DEFAULT_MAX_PREFILL_SLICE_TOKENS,
            starvation_override_steps: DEFAULT_STARVATION_OVERRIDE_STEPS,
            envelope_headroom_bps: 8_800,
            ema_alpha: 0.20,
            attack_alpha: 0.50,
            decay_alpha: 0.08,
        }
    }
}

impl StallSliceConfig {
    pub(crate) fn validate(&self) -> Result<()> {
        ensure!(
            self.interactive_itl_target_us >= 1_000,
            "interactive_itl_target_us ({}) must be >= 1000 us",
            self.interactive_itl_target_us
        );
        ensure!(
            self.background_itl_target_us >= self.interactive_itl_target_us,
            "background_itl_target_us ({}) must be >= interactive_itl_target_us ({})",
            self.background_itl_target_us,
            self.interactive_itl_target_us
        );
        ensure!(
            self.min_slice_tokens >= 1 && self.min_slice_tokens <= self.max_slice_tokens,
            "invalid slice token bounds [{}, {}]",
            self.min_slice_tokens,
            self.max_slice_tokens
        );
        ensure!(
            self.envelope_headroom_bps >= 1_000 && self.envelope_headroom_bps <= 10_000,
            "envelope_headroom_bps ({}) must be in 1000..=10000",
            self.envelope_headroom_bps
        );
        for (name, val) in [
            ("ema_alpha", self.ema_alpha),
            ("attack_alpha", self.attack_alpha),
            ("decay_alpha", self.decay_alpha),
        ] {
            ensure!(
                val.is_finite() && val > 0.0 && val <= 1.0,
                "{name} ({val}) must be finite in (0, 1]"
            );
        }
        Ok(())
    }
}

/// Reason a [`StallSliceDecision`] selected its token budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StallSliceReason {
    /// Zero pending prefill tokens requested; no co-exec rung needed.
    NothingPending,
    /// Zero active decode lanes: full prefill width allowed (`0%` cold-prefill tax).
    PurePrefillFullWidth,
    /// Prefill fits completely within the target ITL envelope without clamping.
    WithinEnvelopeFull,
    /// Prefill chunk dynamically sliced to stay inside the active ITL envelope.
    ClampedToEnvelope,
    /// Decode baseline already fills/exceeds the interactive envelope; prefill
    /// yields this round to preserve interactive ITL.
    YieldToInteractiveDecode,
    /// Waiting prefill hit `starvation_override_steps`; floor slice admitted to
    /// guarantee forward progress.
    StarvationOverrideFloor,
}

/// Inputs describing the current wave's decode pressure and pending prefill work.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StallSliceRequest {
    /// Number of active decode lanes running concurrently on the fleet.
    pub(crate) active_decode_lanes: usize,
    /// Whether at least one active decode lane carries interactive QoS priority.
    pub(crate) interactive_active: bool,
    /// Remaining uncached prompt tokens on the candidate prefill lane.
    pub(crate) pending_prefill_tokens: usize,
    /// Existing KV cache context length (tokens) for the candidate prefill lane.
    pub(crate) kv_context_tokens: usize,
    /// Consecutive steps this prefill lane has already waited / yielded.
    pub(crate) prefill_wait_steps: u32,
}

/// Output of [`StallBoundedPrefillSlicer::plan_slice`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StallSliceDecision {
    /// Maximum prefill tokens permitted in this co-execution wave (`0` = yield).
    pub(crate) allowed_tokens: usize,
    /// Optional signed co-exec rung capacity selected from caller's available rungs.
    pub(crate) chosen_rung: Option<usize>,
    /// Active target ITL envelope in microseconds.
    pub(crate) target_envelope_us: u64,
    /// Predicted total co-execution step time (us) at `allowed_tokens`.
    #[allow(dead_code)]
    pub(crate) predicted_step_us: u64,
    /// KV-context bucket (`0..KV_DEPTH_BUCKETS`) used for marginal cost lookup.
    #[allow(dead_code)]
    pub(crate) kv_bucket: usize,
    pub(crate) reason: StallSliceReason,
}

/// Read-only diagnostics snapshot for `/metrics` and unit tests.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StallSlicerSnapshot {
    pub(crate) decisions_total: u64,
    pub(crate) pure_prefill_steps: u64,
    pub(crate) full_width_steps: u64,
    pub(crate) clamped_steps: u64,
    pub(crate) yields_for_interactive_itl: u64,
    pub(crate) starvation_overrides: u64,
    pub(crate) envelope_violations: u64,
    /// Per-concurrency-bucket baseline pure decode EMA (us).
    pub(crate) decode_base_ema_us_by_c: [u64; DECODE_CONCURRENCY_BUCKETS],
    /// Interactive QoS regime upper-envelope EMA (us).
    pub(crate) interactive_upper_envelope_us: u64,
    /// Background-only regime upper-envelope EMA (us).
    pub(crate) background_upper_envelope_us: u64,
    /// Per-KV-bucket marginal prefill cost in nanoseconds per token (`us * 1000`).
    pub(crate) bucket_ns_per_token: [u64; KV_DEPTH_BUCKETS],
}

/// Closed-loop coordinator stall-bounded preemptive prefill slicer.
#[derive(Debug, Clone)]
pub(crate) struct StallBoundedPrefillSlicer {
    config: StallSliceConfig,
    decode_base_ema_us: [f64; DECODE_CONCURRENCY_BUCKETS],
    decode_samples: [u64; DECODE_CONCURRENCY_BUCKETS],
    bucket_us_per_tok: [f64; KV_DEPTH_BUCKETS],
    bucket_samples: [u64; KV_DEPTH_BUCKETS],
    interactive_upper_envelope_us: f64,
    background_upper_envelope_us: f64,
    decisions_total: u64,
    pure_prefill_steps: u64,
    full_width_steps: u64,
    clamped_steps: u64,
    yields_for_interactive_itl: u64,
    starvation_overrides: u64,
    envelope_violations: u64,
}

impl Default for StallBoundedPrefillSlicer {
    fn default() -> Self {
        Self::new(StallSliceConfig::default()).expect("default StallSliceConfig is valid")
    }
}

impl StallBoundedPrefillSlicer {
    pub(crate) fn new(config: StallSliceConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            decode_base_ema_us: PRIOR_DECODE_BASE_US_BY_C,
            decode_samples: [0; DECODE_CONCURRENCY_BUCKETS],
            bucket_us_per_tok: PRIOR_COEXEC_US_PER_TOK,
            bucket_samples: [0; KV_DEPTH_BUCKETS],
            interactive_upper_envelope_us: PRIOR_DECODE_BASE_US_BY_C[0],
            background_upper_envelope_us: PRIOR_DECODE_BASE_US_BY_C[1],
            decisions_total: 0,
            pure_prefill_steps: 0,
            full_width_steps: 0,
            clamped_steps: 0,
            yields_for_interactive_itl: 0,
            starvation_overrides: 0,
            envelope_violations: 0,
        })
    }

    #[inline]
    #[must_use]
    pub(crate) fn config(&self) -> StallSliceConfig {
        self.config
    }

    /// Map a KV cache context length (tokens) into its monotonic cost bucket.
    #[inline]
    #[must_use]
    pub(crate) fn kv_bucket(kv_context_tokens: usize) -> usize {
        for (idx, &upper) in KV_BUCKET_UPPER_TOKENS.iter().enumerate() {
            if kv_context_tokens < upper {
                return idx;
            }
        }
        KV_DEPTH_BUCKETS - 1
    }

    /// Map active fleet decode lane count into its concurrency bucket
    /// (`0: <=4`, `1: 5..=32`, `2: 33..=128`, `3: >128`).
    #[inline]
    #[must_use]
    pub(crate) fn concurrency_bucket(active_decode_lanes: usize) -> usize {
        for (idx, &upper) in DECODE_CONCURRENCY_UPPER_LANES.iter().enumerate() {
            if active_decode_lanes <= upper {
                return idx;
            }
        }
        DECODE_CONCURRENCY_BUCKETS - 1
    }

    /// Observe a pure decode (or speculative verify) step wall duration in us
    /// for `active_decode_lanes` under the specified QoS regime.
    pub(crate) fn observe_decode_step_us(
        &mut self,
        active_decode_lanes: usize,
        duration_us: u64,
        interactive_active: bool,
    ) {
        if duration_us == 0 {
            return;
        }
        let sample = (duration_us as f64).min(MAX_OBSERVED_STEP_US);
        let c_bucket = Self::concurrency_bucket(active_decode_lanes);
        if self.decode_samples[c_bucket] == 0 {
            self.decode_base_ema_us[c_bucket] = sample;
        } else {
            let a = self.config.ema_alpha;
            self.decode_base_ema_us[c_bucket] =
                a * sample + (1.0 - a) * self.decode_base_ema_us[c_bucket];
        }
        self.decode_samples[c_bucket] = self.decode_samples[c_bucket].saturating_add(1);
        self.update_upper_envelope(sample, interactive_active);
    }

    /// Observe a completed heterogeneous co-execution step running
    /// `prefill_tokens` at `kv_context_tokens` alongside `active_decode_lanes`.
    pub(crate) fn observe_coexec_step_us(
        &mut self,
        active_decode_lanes: usize,
        prefill_tokens: usize,
        kv_context_tokens: usize,
        duration_us: u64,
        interactive_active: bool,
    ) {
        if prefill_tokens == 0 || duration_us == 0 {
            return;
        }
        let sample = (duration_us as f64).min(MAX_OBSERVED_STEP_US);
        let target = if interactive_active {
            self.config.interactive_itl_target_us
        } else {
            self.config.background_itl_target_us
        };
        if duration_us > target {
            self.envelope_violations = self.envelope_violations.saturating_add(1);
        }
        self.update_upper_envelope(sample, interactive_active);

        // Marginal cost attributable to co-executed prefill tokens above the
        // concurrency-matched pure decode baseline. When `c_bucket` is still on
        // its uncalibrated cold prior (`decode_samples == 0`), an overestimate
        // of `decode_base_ema_us` would artificially deflate `marginal_us` — so
        // fail closed by only allowing upward attack updates until a real pure
        // decode sample calibrates `c_bucket`.
        let c_bucket = Self::concurrency_bucket(active_decode_lanes);
        let marginal_us = (sample - self.decode_base_ema_us[c_bucket]).max(0.0);
        let us_per_tok =
            (marginal_us / (prefill_tokens as f64)).clamp(MIN_US_PER_TOK, MAX_US_PER_TOK);
        let bucket = Self::kv_bucket(kv_context_tokens);
        if self.decode_samples[c_bucket] == 0 && us_per_tok < self.bucket_us_per_tok[bucket] {
            return;
        }
        if self.bucket_samples[bucket] == 0 {
            self.bucket_us_per_tok[bucket] = us_per_tok;
        } else {
            let a = if us_per_tok > self.bucket_us_per_tok[bucket] {
                self.config.attack_alpha
            } else {
                self.config.ema_alpha
            };
            self.bucket_us_per_tok[bucket] =
                a * us_per_tok + (1.0 - a) * self.bucket_us_per_tok[bucket];
        }
        self.bucket_samples[bucket] = self.bucket_samples[bucket].saturating_add(1);

        // Enforce monotonicity across KV depth buckets so shallower contexts
        // never predict higher per-token cost than deeper contexts.
        for b in (bucket + 1)..KV_DEPTH_BUCKETS {
            if self.bucket_us_per_tok[b] < self.bucket_us_per_tok[b - 1] {
                self.bucket_us_per_tok[b] = self.bucket_us_per_tok[b - 1];
            }
        }
    }

    /// Coordinator-side observation aggregator for DP4-EP4 lockstep execution:
    /// reduces per-rank wall-clock step durations via `max` (lockstep barrier
    /// wall time) so the coordinator tracks the true fleet-limiting step time.
    pub(crate) fn observe_fleet_step_us(
        &mut self,
        active_decode_lanes: usize,
        prefill_tokens: usize,
        max_kv_context_tokens: usize,
        per_rank_durations_us: &[u64],
        interactive_active: bool,
    ) {
        let Some(&fleet_wall_us) = per_rank_durations_us.iter().max() else {
            return;
        };
        if prefill_tokens == 0 {
            self.observe_decode_step_us(active_decode_lanes, fleet_wall_us, interactive_active);
        } else {
            self.observe_coexec_step_us(
                active_decode_lanes,
                prefill_tokens,
                max_kv_context_tokens,
                fleet_wall_us,
                interactive_active,
            );
        }
    }

    #[inline]
    fn update_upper_envelope(&mut self, sample: f64, interactive_active: bool) {
        let env = if interactive_active {
            &mut self.interactive_upper_envelope_us
        } else {
            &mut self.background_upper_envelope_us
        };
        let alpha = if sample > *env {
            self.config.attack_alpha
        } else {
            self.config.decay_alpha
        };
        *env = alpha * sample + (1.0 - alpha) * *env;
    }

    /// Predict total co-execution step time (us) for `prefill_tokens` at
    /// `(active_decode_lanes, kv_context_tokens, interactive_active)`.
    #[inline]
    #[must_use]
    pub(crate) fn predict_step_us(
        &self,
        active_decode_lanes: usize,
        prefill_tokens: usize,
        kv_context_tokens: usize,
        interactive_active: bool,
    ) -> u64 {
        let bucket = Self::kv_bucket(kv_context_tokens);
        let c_bucket = Self::concurrency_bucket(active_decode_lanes);
        let env = if interactive_active {
            self.interactive_upper_envelope_us
        } else {
            self.background_upper_envelope_us
        };
        let base = self.decode_base_ema_us[c_bucket].max(env * 0.5);
        let extra = (prefill_tokens as f64) * self.bucket_us_per_tok[bucket];
        (base + extra).round().max(0.0) as u64
    }

    /// Coordinator-side lockstep planner for DP4-EP4 `HeteroMain`: aggregates
    /// all ranks' `StallSliceRequest` inputs into one canonical worst-case wave
    /// request and emits ONE [`StallSliceDecision`] to broadcast identically to
    /// every rank, preventing cross-rank graph divergence or EP4 deadlock.
    pub(crate) fn plan_fleet_lockstep_slice(
        &mut self,
        rank_requests: &[StallSliceRequest],
        signed_coexec_rungs: &[usize],
    ) -> StallSliceDecision {
        let mut fleet_decode_lanes = 0usize;
        let mut any_interactive = false;
        let mut max_pending = 0usize;
        let mut max_kv_for_prefill = 0usize;
        let mut max_wait = 0u32;
        for req in rank_requests {
            fleet_decode_lanes = fleet_decode_lanes.saturating_add(req.active_decode_lanes);
            any_interactive |= req.interactive_active;
            if req.pending_prefill_tokens > 0 {
                max_pending = max_pending.max(req.pending_prefill_tokens);
                max_kv_for_prefill = max_kv_for_prefill.max(req.kv_context_tokens);
                max_wait = max_wait.max(req.prefill_wait_steps);
            }
        }
        self.plan_slice(
            StallSliceRequest {
                active_decode_lanes: fleet_decode_lanes,
                interactive_active: any_interactive,
                pending_prefill_tokens: max_pending,
                kv_context_tokens: max_kv_for_prefill,
                prefill_wait_steps: max_wait,
            },
            signed_coexec_rungs,
        )
    }

    /// Plan the maximum stall-safe prefill slice width for the current wave,
    /// snapping cleanly to `signed_coexec_rungs` (sorted ascending by token
    /// capacity, e.g. `&[128, 256, 512, 1024, 2048, 4096]`).
    pub(crate) fn plan_slice(
        &mut self,
        req: StallSliceRequest,
        signed_coexec_rungs: &[usize],
    ) -> StallSliceDecision {
        self.decisions_total = self.decisions_total.saturating_add(1);
        let bucket = Self::kv_bucket(req.kv_context_tokens);
        let c_bucket = Self::concurrency_bucket(req.active_decode_lanes);
        let target_us = if req.interactive_active {
            self.config.interactive_itl_target_us
        } else {
            self.config.background_itl_target_us
        };

        // Short-circuit empty prefill requests before any rung or floor math.
        if req.pending_prefill_tokens == 0 {
            return StallSliceDecision {
                allowed_tokens: 0,
                chosen_rung: None,
                target_envelope_us: target_us,
                predicted_step_us: self.decode_base_ema_us[c_bucket].round().max(0.0) as u64,
                kv_bucket: bucket,
                reason: StallSliceReason::NothingPending,
            };
        }

        let pending = req.pending_prefill_tokens.min(self.config.max_slice_tokens);

        // Fast path: zero active decode lanes -> full prefill speed (0% cold tax).
        if req.active_decode_lanes == 0 && !req.interactive_active {
            self.pure_prefill_steps = self.pure_prefill_steps.saturating_add(1);
            let chosen_rung =
                pick_rung_for_work(signed_coexec_rungs, self.config.max_slice_tokens, pending);
            let allowed = chosen_rung.map_or(pending, |r| r.min(pending));
            return StallSliceDecision {
                allowed_tokens: allowed,
                chosen_rung,
                target_envelope_us: self.config.background_itl_target_us,
                predicted_step_us: self.predict_step_us(0, allowed, req.kv_context_tokens, false),
                kv_bucket: bucket,
                reason: StallSliceReason::PurePrefillFullWidth,
            };
        }

        let effective_budget_us =
            (target_us as f64) * (self.config.envelope_headroom_bps as f64 / 10_000.0);
        let active_upper_envelope_us = if req.interactive_active {
            self.interactive_upper_envelope_us
        } else {
            self.background_upper_envelope_us
        };

        // Anchor remaining budget against both the concurrency-matched decode
        // baseline and the active regime's upper envelope (background spikes
        // never penalize interactive arrivals).
        let pressure_penalty_us = if active_upper_envelope_us > effective_budget_us {
            (active_upper_envelope_us - effective_budget_us) * 0.5
        } else {
            0.0
        };
        let decode_base_us = self.decode_base_ema_us[c_bucket];
        let available_prefill_us =
            (effective_budget_us - decode_base_us - pressure_penalty_us).max(0.0);
        let us_per_tok = self.bucket_us_per_tok[bucket].max(MIN_US_PER_TOK);
        let raw_safe_tokens = (available_prefill_us / us_per_tok).floor() as usize;

        let min_legal = signed_coexec_rungs
            .iter()
            .copied()
            .min()
            .unwrap_or(self.config.min_slice_tokens)
            .max(self.config.min_slice_tokens);

        // Check if even the smallest legal slice would blow the active ITL ceiling.
        if raw_safe_tokens < min_legal {
            if req.interactive_active
                && self.config.starvation_override_steps > 0
                && req.prefill_wait_steps < self.config.starvation_override_steps
            {
                self.yields_for_interactive_itl = self.yields_for_interactive_itl.saturating_add(1);
                return StallSliceDecision {
                    allowed_tokens: 0,
                    chosen_rung: None,
                    target_envelope_us: target_us,
                    predicted_step_us: decode_base_us.round().max(0.0) as u64,
                    kv_bucket: bucket,
                    reason: StallSliceReason::YieldToInteractiveDecode,
                };
            }

            self.starvation_overrides = self.starvation_overrides.saturating_add(1);
            let floor_rung = signed_coexec_rungs
                .iter()
                .copied()
                .filter(|&r| r >= self.config.min_slice_tokens)
                .min()
                .or_else(|| signed_coexec_rungs.iter().copied().min());
            let allowed = floor_rung
                .unwrap_or(self.config.min_slice_tokens)
                .min(pending);
            return StallSliceDecision {
                allowed_tokens: allowed,
                chosen_rung: floor_rung,
                target_envelope_us: target_us,
                predicted_step_us: self.predict_step_us(
                    req.active_decode_lanes,
                    allowed,
                    req.kv_context_tokens,
                    req.interactive_active,
                ),
                kv_bucket: bucket,
                reason: StallSliceReason::StarvationOverrideFloor,
            };
        }

        let safe_budget = raw_safe_tokens.min(self.config.max_slice_tokens);
        let chosen_rung = pick_rung_for_work(signed_coexec_rungs, safe_budget, pending);
        let allowed = chosen_rung.map_or(safe_budget.min(pending), |r| r.min(pending));
        let reason = if allowed >= pending {
            self.full_width_steps = self.full_width_steps.saturating_add(1);
            StallSliceReason::WithinEnvelopeFull
        } else {
            self.clamped_steps = self.clamped_steps.saturating_add(1);
            StallSliceReason::ClampedToEnvelope
        };

        StallSliceDecision {
            allowed_tokens: allowed,
            chosen_rung,
            target_envelope_us: target_us,
            predicted_step_us: self.predict_step_us(
                req.active_decode_lanes,
                allowed,
                req.kv_context_tokens,
                req.interactive_active,
            ),
            kv_bucket: bucket,
            reason,
        }
    }

    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn snapshot(&self) -> StallSlicerSnapshot {
        let mut bucket_ns_per_token = [0u64; KV_DEPTH_BUCKETS];
        for (dst, &us) in bucket_ns_per_token
            .iter_mut()
            .zip(self.bucket_us_per_tok.iter())
        {
            *dst = (us * 1_000.0).round().max(0.0) as u64;
        }
        let mut decode_base_ema_us_by_c = [0u64; DECODE_CONCURRENCY_BUCKETS];
        for (dst, &us) in decode_base_ema_us_by_c
            .iter_mut()
            .zip(self.decode_base_ema_us.iter())
        {
            *dst = us.round().max(0.0) as u64;
        }
        StallSlicerSnapshot {
            decisions_total: self.decisions_total,
            pure_prefill_steps: self.pure_prefill_steps,
            full_width_steps: self.full_width_steps,
            clamped_steps: self.clamped_steps,
            yields_for_interactive_itl: self.yields_for_interactive_itl,
            starvation_overrides: self.starvation_overrides,
            envelope_violations: self.envelope_violations,
            decode_base_ema_us_by_c,
            interactive_upper_envelope_us: self.interactive_upper_envelope_us.round().max(0.0)
                as u64,
            background_upper_envelope_us: self.background_upper_envelope_us.round().max(0.0) as u64,
            bucket_ns_per_token,
        }
    }
}

/// Select the best signed co-execution rung within `safe_budget` for `pending`
/// tokens:
/// 1. If any safe rung (`r <= safe_budget`) covers the entire `pending` work
///    (`r >= pending`), choose the **smallest** such rung so short prompts
///    (`pending < min_rung`) cleanly execute on `min_rung` without wasting
///    padding or returning `None`.
/// 2. Otherwise (chunking required), choose the **largest** safe rung
///    (`r <= safe_budget`).
#[inline]
fn pick_rung_for_work(signed_rungs: &[usize], safe_budget: usize, pending: usize) -> Option<usize> {
    if signed_rungs.is_empty() || safe_budget == 0 || pending == 0 {
        return None;
    }
    if let Some(covering) = signed_rungs
        .iter()
        .copied()
        .filter(|&r| r <= safe_budget && r >= pending)
        .min()
    {
        return Some(covering);
    }
    signed_rungs
        .iter()
        .copied()
        .filter(|&r| r <= safe_budget)
        .max()
}

#[cfg(test)]
mod tests;
