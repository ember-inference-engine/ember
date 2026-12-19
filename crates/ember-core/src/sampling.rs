//! Client sampling controls resolved against the package's declared defaults
//! and ranges.
//!
//! A package's `DefaultSamplingParameters` record is eight scalars — `seed`,
//! `temperature`, `top_k`, `top_p`, `min_p`, `repetition_penalty`,
//! `presence_penalty`, `frequency_penalty` — plus up to seven optional
//! inclusive ranges (the same controls without `seed`). Resolution is:
//!
//! * a declared range must contain its default; a package whose record does
//!   not is refused before any request is served;
//! * an absent control takes the package's default;
//! * with a declared range, a client value is clamped to the inclusive
//!   endpoints; without one, the control is fixed at its default;
//! * `top_k` is an `int32`; `-1` is the "keep every token" sentinel;
//! * `seed` is taken as sent (or the package default), is never ranged, and
//!   receives the lane index by wrapping addition;
//! * a non-finite float is a named refusal; a finite out-of-range float is
//!   clamped, except on the DSV41 `temperature-range` export below;
//! * the resolved block is validated: `temperature > 0`, `0 < top_p <= 1`,
//!   `0 <= min_p <= 1`, `repetition_penalty > 0`, and normal positive FP32
//!   values for the three strictly-positive parameters.
//!
//! `temperature: 0` (or `-0.0`) on the DSV41 `temperature-range` export
//! (`0.01..=2.0`) is a per-request greedy lane, and a non-zero value outside
//! that window is refused by name rather than clamped (`docs/637`). Every
//! other package — including Qwen 3.8's `0.7..=1.0` and GLM 5.3's
//! `0.95..=1.0` — resolves `0` through its clamp-or-pin rule and stays
//! sampled.
//!
//! [`SamplingPolicy::fallback`] is Ember's own rule for a package that
//! declares no sampling record: it keeps client values that are inside the
//! sampler's domain instead of pinning them to defaults Ember invented.

use crate::manifest::{Sampling, SamplingRange, SamplingRanges};
use crate::stage::Sampling as StagedSampling;

/// One request's sampling controls, after JSON typing.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SamplingRequest {
    pub seed: Option<u64>,
    pub temperature: Option<f64>,
    /// Kept as `i128` so a JSON integer of either sign arrives intact before
    /// the package's `int32` range narrows it.
    pub top_k: Option<i128>,
    pub top_p: Option<f64>,
    pub min_p: Option<f64>,
    pub repetition_penalty: Option<f64>,
    pub presence_penalty: Option<f64>,
    pub frequency_penalty: Option<f64>,
}

impl SamplingRequest {
    /// The raw control: `temperature: 0` (or `-0.0`) was sent. This is not the
    /// package contract; apply it through [`SamplingPolicy::zero_is_greedy`],
    /// which gates on the DSV41 `temperature-range` window.
    #[must_use]
    pub fn is_greedy(&self) -> bool {
        self.temperature.is_some_and(|value| value == 0.0)
    }
}

/// The package's declared sampling block, or Ember's fallback defaults.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingPolicy {
    pub defaults: Sampling,
    /// `true` when the package declared `DefaultSamplingParameters`. Then an
    /// absent range fixes the parameter at the default, exactly as the signed
    /// record says. `false` only for Ember's generation-config/CLI fallback.
    pub pinned: bool,
}

/// A resolved request: the effective seed and the parameters to stage.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedSampling {
    pub seed: u64,
    pub sampling: StagedSampling,
}

/// The declared window of the DSV41 `temperature-range` export. `docs/637`
/// scopes the client refusal to that package (or this exact window); a package
/// that merely declares another temperature range (Qwen 3.8 `0.7..=1.0`,
/// GLM 5.3 `0.95..=1.0`) keeps the clamp rule.
const DECLARED_TEMPERATURE_WINDOW: SamplingRange<f32> = SamplingRange {
    min: 0.01,
    max: 2.0,
};

impl SamplingPolicy {
    /// A package-declared block: ranges included.
    #[must_use]
    pub fn package(defaults: Sampling) -> Self {
        Self {
            defaults,
            pinned: true,
        }
    }

    /// True only on the DSV41 `temperature-range` export (`0.01..=2.0`): a raw
    /// `temperature: 0` is then a per-request greedy lane (`docs/637`). Every
    /// other package, including Qwen 3.8, GLM 5.3, the current DSV41 package
    /// and the fallback, resolves 0 through its clamp/pin rule and stays
    /// sampled.
    #[must_use]
    pub fn zero_is_greedy(&self, request: &SamplingRequest) -> bool {
        self.pinned
            && self.defaults.ranges.temperature == Some(DECLARED_TEMPERATURE_WINDOW)
            && request.is_greedy()
    }

    /// Ember's fallback block. No range is invented from it; client values are
    /// kept and validated against the sampling domain.
    #[must_use]
    pub fn fallback(defaults: Sampling) -> Self {
        Self {
            defaults,
            pinned: false,
        }
    }

    /// Resolve one request for lane `index`: the lane's seed is the resolved
    /// seed advanced by the index, so fold the index in first and resolve once.
    pub fn resolve_for_index(
        &self,
        request: &SamplingRequest,
        index: usize,
    ) -> Result<ResolvedSampling, String> {
        let mut per_lane = *request;
        per_lane.seed = Some(
            request
                .seed
                .unwrap_or(self.defaults.seed)
                .wrapping_add(index as u64),
        );
        self.resolve(&per_lane)
    }

    /// Resolve one request's controls against this policy.
    pub fn resolve(&self, request: &SamplingRequest) -> Result<ResolvedSampling, String> {
        if self.pinned {
            self.defaults.ranges.validate(&self.defaults)?;
        }
        let seed = request.seed.unwrap_or(self.defaults.seed);

        let mut values = [0.0f32; FLOAT_CONTROLS.len()];
        for (slot, control) in values.iter_mut().zip(FLOAT_CONTROLS) {
            *slot = self.resolve_float(control, request)?;
        }
        let [temperature, top_p, min_p, repeat_penalty, presence_penalty, frequency_penalty] =
            values;
        let top_k = self.resolve_top_k(request.top_k);
        let sampling = StagedSampling {
            seed,
            temperature,
            top_p,
            min_p,
            repeat_penalty,
            presence_penalty,
            frequency_penalty,
            top_k,
        };

        // The resolved block must be inside the sampler's domain. The package
        // record is validated above, but a clamped client value can still meet
        // a package whose own default is outside the domain.
        Sampling {
            seed: sampling.seed,
            temperature: sampling.temperature,
            top_k: sampling.top_k,
            top_p: sampling.top_p,
            min_p: sampling.min_p,
            repeat_penalty: sampling.repeat_penalty,
            presence_penalty: sampling.presence_penalty,
            frequency_penalty: sampling.frequency_penalty,
            ranges: SamplingRanges::default(),
        }
        .validate()?;

        Ok(ResolvedSampling { seed, sampling })
    }

    /// One floating-point control under the policy's rule.
    fn resolve_float(
        &self,
        control: FloatControl,
        request: &SamplingRequest,
    ) -> Result<f32, String> {
        let value = control.request(request);
        let default = control.default(&self.defaults);
        if !self.pinned {
            return fallback_number(value, default, control.name(), control.fallback_domain());
        }
        if control == FloatControl::Temperature {
            refused_temperature(value, self.defaults.ranges.temperature)?;
        }
        clamp_number(
            value,
            default,
            control.range(&self.defaults.ranges),
            control.name(),
        )
    }

    /// `top_k` is an integer control: absent takes the default; present is
    /// clamped into the declared range, or replaced by the default when the
    /// package declares none. The fallback keeps `-1..=i32::MAX`, the
    /// sampler's whole integer domain.
    fn resolve_top_k(&self, value: Option<i128>) -> i32 {
        let Some(value) = value else {
            return self.defaults.top_k;
        };
        let (min, max) = if self.pinned {
            match self.defaults.ranges.top_k {
                Some(range) => (i128::from(range.min), i128::from(range.max)),
                None => (
                    i128::from(self.defaults.top_k),
                    i128::from(self.defaults.top_k),
                ),
            }
        } else {
            (i128::from(-1i32), i128::from(i32::MAX))
        };
        value.clamp(min, max) as i32
    }
}

/// The six floating-point controls, in the order the admission parameters are
/// packed: temperature, top_p, min_p, repetition_penalty, presence_penalty,
/// frequency_penalty.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FloatControl {
    Temperature,
    TopP,
    MinP,
    RepetitionPenalty,
    PresencePenalty,
    FrequencyPenalty,
}

const FLOAT_CONTROLS: [FloatControl; 6] = [
    FloatControl::Temperature,
    FloatControl::TopP,
    FloatControl::MinP,
    FloatControl::RepetitionPenalty,
    FloatControl::PresencePenalty,
    FloatControl::FrequencyPenalty,
];

impl FloatControl {
    fn name(self) -> &'static str {
        match self {
            Self::Temperature => "temperature",
            Self::TopP => "top_p",
            Self::MinP => "min_p",
            Self::RepetitionPenalty => "repetition_penalty",
            Self::PresencePenalty => "presence_penalty",
            Self::FrequencyPenalty => "frequency_penalty",
        }
    }

    fn request(self, request: &SamplingRequest) -> Option<f64> {
        match self {
            Self::Temperature => request.temperature,
            Self::TopP => request.top_p,
            Self::MinP => request.min_p,
            Self::RepetitionPenalty => request.repetition_penalty,
            Self::PresencePenalty => request.presence_penalty,
            Self::FrequencyPenalty => request.frequency_penalty,
        }
    }

    fn default(self, defaults: &Sampling) -> f32 {
        match self {
            Self::Temperature => defaults.temperature,
            Self::TopP => defaults.top_p,
            Self::MinP => defaults.min_p,
            Self::RepetitionPenalty => defaults.repeat_penalty,
            Self::PresencePenalty => defaults.presence_penalty,
            Self::FrequencyPenalty => defaults.frequency_penalty,
        }
    }

    fn range(self, ranges: &SamplingRanges) -> Option<SamplingRange<f32>> {
        match self {
            Self::Temperature => ranges.temperature,
            Self::TopP => ranges.top_p,
            Self::MinP => ranges.min_p,
            Self::RepetitionPenalty => ranges.repetition_penalty,
            Self::PresencePenalty => ranges.presence_penalty,
            Self::FrequencyPenalty => ranges.frequency_penalty,
        }
    }

    fn fallback_domain(self) -> FallbackDomain {
        match self {
            Self::Temperature => FallbackDomain::PositiveTemperature,
            Self::TopP => FallbackDomain::TopP,
            Self::MinP => FallbackDomain::UnitInterval,
            Self::RepetitionPenalty => FallbackDomain::Positive,
            Self::PresencePenalty | Self::FrequencyPenalty => FallbackDomain::AnyFinite,
        }
    }
}

/// The DSV41 `temperature-range` window is the client contract: a non-zero
/// value outside it is refused with the value and the window, not silently
/// clamped into it. `0` and `-0.0` are exempt; the resolver still returns a
/// positive temperature for them. Any other package — including Qwen 3.8 and
/// GLM 5.3, which declare their own temperature ranges — returns `Ok(())` here
/// and keeps the clamp rule in [`clamp_number`].
fn refused_temperature(
    value: Option<f64>,
    range: Option<SamplingRange<f32>>,
) -> Result<(), String> {
    let (Some(value), Some(range)) = (value, range) else {
        return Ok(());
    };
    if range != DECLARED_TEMPERATURE_WINDOW {
        return Ok(());
    }
    if !value.is_finite() {
        // `clamp_number` owns the finite-value wording.
        return Ok(());
    }
    if value == 0.0 {
        // `0` and `-0.0` are never an error; `clamp_number` resolves them to
        // the positive range minimum.
        return Ok(());
    }
    if value < f64::from(range.min) || value > f64::from(range.max) {
        return Err(format!(
            "temperature = {value:?} is outside the supported range {:?}..={:?} \
             (0 resolves to the window minimum)",
            range.min, range.max
        ));
    }
    Ok(())
}

/// Absent takes the default; present is clamped inclusively into the declared
/// range, or into `[default, default]` when the package declares none.
fn clamp_number(
    value: Option<f64>,
    default: f32,
    range: Option<SamplingRange<f32>>,
    name: &str,
) -> Result<f32, String> {
    let Some(value) = value else {
        return Ok(default);
    };
    if !value.is_finite() {
        return Err(format!("{name} must be a finite number"));
    }
    let (min, max) = range.map_or((f64::from(default), f64::from(default)), |range| {
        (f64::from(range.min), f64::from(range.max))
    });
    Ok(value.clamp(min, max) as f32)
}

#[derive(Clone, Copy)]
enum FallbackDomain {
    PositiveTemperature,
    TopP,
    Positive,
    UnitInterval,
    AnyFinite,
}

/// Ember's fallback resolution. The client's value is kept when the sampler
/// accepts it; a zero or negative `temperature`, `top_p` or
/// `repetition_penalty` value, or one that underflows FP32, takes the default,
/// and a non-finite value is refused. A raw zero still marks the request
/// greedy in [`SamplingRequest::is_greedy`]; the resolved temperature here
/// stays positive so the sampler never receives 0.
fn fallback_number(
    value: Option<f64>,
    default: f32,
    name: &str,
    domain: FallbackDomain,
) -> Result<f32, String> {
    let Some(value) = value else {
        return Ok(default);
    };
    if !value.is_finite() {
        return Err(format!("{name} must be a finite number"));
    }
    let value = match domain {
        FallbackDomain::PositiveTemperature | FallbackDomain::Positive => {
            if value > 0.0 {
                value
            } else {
                return Ok(default);
            }
        }
        FallbackDomain::TopP => {
            if value > 0.0 {
                value.min(1.0)
            } else {
                return Ok(default);
            }
        }
        FallbackDomain::UnitInterval => value.clamp(0.0, 1.0),
        FallbackDomain::AnyFinite => value,
    };
    // The sampler rejects subnormal Temperature/top_p/repetition values; the
    // default is the only honest replacement.
    let narrowed = value as f32;
    if matches!(
        domain,
        FallbackDomain::PositiveTemperature | FallbackDomain::TopP | FallbackDomain::Positive
    ) && narrowed.is_finite()
        && narrowed > 0.0
        && narrowed < f32::MIN_POSITIVE
    {
        return Ok(default);
    }
    if !narrowed.is_finite() {
        return Err(format!("{name} must be a finite number"));
    }
    Ok(narrowed)
}

/// The seed a preempted request's continuation uses after `generated` tokens.
///
/// SplitMix64's finalizer (Vigna, 2015; public domain), applied to the original
/// request seed mixed with the cumulative generated-token count by the
/// golden-ratio increment. Mixing the count in before the finalizer keeps a
/// readmission from replaying the stream that already produced those tokens;
/// the package's sampler receives the result as an ordinary seed, so
/// the composition is Ember's rule, not a wire field. Ember has no
/// preemption/readmission path today, so this is exposed for the seam that
/// adds one.
#[must_use]
pub fn continuation_seed(seed: u64, generated: u32) -> u64 {
    let state = seed ^ u64::from(generated).wrapping_mul(SPLITMIX_GAMMA);
    splitmix64_finalizer(state)
}

/// The first SplitMix64 increment, `floor(2^64 / phi)`.
const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

/// SplitMix64's 64-bit finalizer (Vigna, 2015): two xor-shift-multiply rounds
/// and a final xor-shift. Its constants are the published ones.
fn splitmix64_finalizer(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::{SamplingRange, SamplingRanges};

    /// DSV41's stable record: temperature 1.0, top_p 1.0, top_k -1, with the
    /// declared `top_p` and `repetition_penalty` ranges.
    fn dsv41() -> Sampling {
        Sampling {
            temperature: 1.0,
            top_p: 1.0,
            top_k: -1,
            ranges: SamplingRanges {
                top_p: Some(SamplingRange {
                    min: 0.95,
                    max: 1.0,
                }),
                repetition_penalty: Some(SamplingRange { min: 1.0, max: 1.1 }),
                ..SamplingRanges::default()
            },
            ..Sampling::default()
        }
    }

    /// The stable DSV41 record, which declares no `top_p` range.
    fn dsv41_without_top_p_range() -> Sampling {
        Sampling {
            ranges: SamplingRanges {
                top_p: None,
                ..dsv41().ranges
            },
            ..dsv41()
        }
    }

    /// The record the `temperature-range` recipe produces: DSV41's block plus
    /// an explicit client temperature window `[0.01, 2.0]`.
    fn dsv41_declared_temperature() -> Sampling {
        Sampling {
            ranges: SamplingRanges {
                temperature: Some(SamplingRange {
                    min: 0.01,
                    max: 2.0,
                }),
                ..dsv41().ranges
            },
            ..dsv41()
        }
    }

    /// Qwen 3.8's declared block.
    fn qwen38() -> Sampling {
        Sampling {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 20,
            ranges: SamplingRanges {
                temperature: Some(SamplingRange { min: 0.7, max: 1.0 }),
                top_p: Some(SamplingRange {
                    min: 0.8,
                    max: 0.95,
                }),
                presence_penalty: Some(SamplingRange { min: 0.0, max: 2.0 }),
                ..SamplingRanges::default()
            },
            ..Sampling::default()
        }
    }

    /// GLM 5.3's declared block.
    fn glm53() -> Sampling {
        Sampling {
            temperature: 1.0,
            top_p: 0.95,
            top_k: -1,
            ranges: SamplingRanges {
                temperature: Some(SamplingRange {
                    min: 0.95,
                    max: 1.0,
                }),
                top_p: Some(SamplingRange {
                    min: 0.95,
                    max: 1.0,
                }),
                ..SamplingRanges::default()
            },
            ..Sampling::default()
        }
    }

    #[test]
    fn a_missing_control_takes_the_package_default() {
        let policy = SamplingPolicy::package(dsv41());
        let resolved = policy.resolve(&SamplingRequest::default()).unwrap();
        assert_eq!(resolved.seed, 0);
        assert_eq!(
            resolved.sampling,
            StagedSampling {
                seed: 0,
                temperature: 1.0,
                top_p: 1.0,
                top_k: -1,
                min_p: 0.0,
                repeat_penalty: 1.0,
                presence_penalty: 0.0,
                frequency_penalty: 0.0,
            }
        );
    }

    #[test]
    fn dsv41_clamps_into_its_declared_ranges_and_pins_the_rest() {
        let request = SamplingRequest {
            seed: Some(42),
            temperature: Some(0.5),
            top_p: Some(0.1),
            top_k: Some(20),
            repetition_penalty: Some(2.0),
            ..SamplingRequest::default()
        };
        let resolved = SamplingPolicy::package(dsv41()).resolve(&request).unwrap();
        assert_eq!(
            [
                resolved.sampling.temperature,
                resolved.sampling.top_p,
                resolved.sampling.min_p,
                resolved.sampling.repeat_penalty,
                resolved.sampling.presence_penalty,
                resolved.sampling.frequency_penalty,
            ],
            [1.0, 0.95, 0.0, 1.1, 0.0, 0.0],
            "admission order is [T, top_p, min_p, repetition, presence, frequency]"
        );
        assert_eq!(resolved.sampling.top_k, -1, "no top_k range pins -1");
        assert_eq!(resolved.seed, 42);
    }

    #[test]
    fn stable_dsv41_pins_top_p_when_its_range_is_absent() {
        let resolved = SamplingPolicy::package(dsv41_without_top_p_range())
            .resolve(&SamplingRequest {
                top_p: Some(0.95),
                repetition_penalty: Some(2.0),
                ..SamplingRequest::default()
            })
            .unwrap();
        assert_eq!(resolved.sampling.top_p, 1.0);
        assert_eq!(resolved.sampling.repeat_penalty, 1.1);
        assert_eq!(resolved.sampling.top_k, -1);
    }

    #[test]
    fn temperature_zero_resolves_to_the_default_or_the_range_minimum() {
        // The greedy lane is applied by the caller from
        // `SamplingRequest::is_greedy`; this test owns the positive staged
        // value only.
        // DSV41 has no temperature range -> the default, 1.0.
        assert_eq!(
            SamplingPolicy::package(dsv41())
                .resolve(&SamplingRequest {
                    temperature: Some(0.0),
                    ..SamplingRequest::default()
                })
                .unwrap()
                .sampling
                .temperature,
            1.0
        );
        // Qwen 3.8 declares temperature [0.7, 1.0] -> the minimum, 0.7.
        assert_eq!(
            SamplingPolicy::package(qwen38())
                .resolve(&SamplingRequest {
                    temperature: Some(0.0),
                    ..SamplingRequest::default()
                })
                .unwrap()
                .sampling
                .temperature,
            0.7
        );
        // GLM 5.3 declares [0.95, 1.0] -> 0.95, not 1e-8.
        assert_eq!(
            SamplingPolicy::package(glm53())
                .resolve(&SamplingRequest {
                    temperature: Some(0.0),
                    ..SamplingRequest::default()
                })
                .unwrap()
                .sampling
                .temperature,
            0.95
        );
    }

    #[test]
    fn a_declared_temperature_range_refuses_outside_values_and_resolves_zero_to_the_minimum() {
        let policy = SamplingPolicy::package(dsv41_declared_temperature());
        // Absent takes the packaged default; it is inside the declared window.
        assert_eq!(
            policy
                .resolve(&SamplingRequest::default())
                .unwrap()
                .sampling
                .temperature,
            1.0
        );
        // Both endpoints are inclusive and are served exactly as asked.
        for value in [0.01f64, 0.5, 2.0] {
            assert_eq!(
                policy
                    .resolve(&SamplingRequest {
                        temperature: Some(value),
                        ..SamplingRequest::default()
                    })
                    .unwrap()
                    .sampling
                    .temperature,
                value as f32,
                "temperature {value}"
            );
        }
        // `0` and `-0.0` are never the error path; the resolver stages the
        // positive range minimum.
        for value in [0.0f64, -0.0] {
            assert_eq!(
                policy
                    .resolve(&SamplingRequest {
                        temperature: Some(value),
                        ..SamplingRequest::default()
                    })
                    .unwrap()
                    .sampling
                    .temperature,
                0.01,
                "temperature {value}"
            );
        }
        // Outside the window is the named client refusal, not a clamp.
        for (value, expected) in [
            (
                2.5,
                "temperature = 2.5 is outside the supported range 0.01..=2.0 (0 resolves to the window minimum)",
            ),
            (
                0.001,
                "temperature = 0.001 is outside the supported range 0.01..=2.0 (0 resolves to the window minimum)",
            ),
        ] {
            let error = policy
                .resolve(&SamplingRequest {
                    temperature: Some(value),
                    ..SamplingRequest::default()
                })
                .unwrap_err();
            assert_eq!(error, expected, "temperature {value}");
        }
        // A non-finite value keeps the finite-number wording.
        let error = policy
            .resolve(&SamplingRequest {
                temperature: Some(f64::NAN),
                ..SamplingRequest::default()
            })
            .unwrap_err();
        assert_eq!(error, "temperature must be a finite number");
    }

    #[test]
    fn a_package_without_a_temperature_range_keeps_the_clamp() {
        // The current DSV41 package declares no temperature range: every
        // finite client value is clamped or pinned, never a 400.
        let policy = SamplingPolicy::package(dsv41());
        for value in [0.5, 2.5, 0.0] {
            assert_eq!(
                policy
                    .resolve(&SamplingRequest {
                        temperature: Some(value),
                        ..SamplingRequest::default()
                    })
                    .unwrap()
                    .sampling
                    .temperature,
                1.0,
                "temperature {value}"
            );
        }
    }

    #[test]
    fn qwen_clamps_top_p_and_presence_and_pins_top_k() {
        // Qwen's temperature range [0.7, 1.0] is not the DSV41 window, so it
        // keeps clamping.
        let resolved = SamplingPolicy::package(qwen38())
            .resolve(&SamplingRequest {
                temperature: Some(0.5),
                top_p: Some(0.5),
                top_k: Some(999),
                presence_penalty: Some(5.0),
                ..SamplingRequest::default()
            })
            .unwrap();
        assert_eq!(
            [
                resolved.sampling.temperature,
                resolved.sampling.top_p,
                resolved.sampling.min_p,
                resolved.sampling.repeat_penalty,
                resolved.sampling.presence_penalty,
                resolved.sampling.frequency_penalty,
            ],
            [0.7, 0.8, 0.0, 1.0, 2.0, 0.0]
        );
        assert_eq!(resolved.sampling.top_k, 20, "no top_k range -> default");
        // Outside Qwen's [0.7, 1.0] the clamp still applies; only the DSV41
        // window refuses.
        let clamped = SamplingPolicy::package(qwen38())
            .resolve(&SamplingRequest {
                temperature: Some(2.5),
                ..SamplingRequest::default()
            })
            .unwrap();
        assert_eq!(clamped.sampling.temperature, 1.0);
    }

    #[test]
    fn an_absent_range_fixes_every_distribution_parameter() {
        // Defaults {seed 123, T 1, top_p .95, top_k -1}: every explicit value
        // is replaced by the default, the client seed 0 is kept.
        let defaults = Sampling {
            seed: 123,
            top_k: -1,
            ..Sampling::default()
        };
        let resolved = SamplingPolicy::package(defaults)
            .resolve(&SamplingRequest {
                seed: Some(0),
                temperature: Some(0.0),
                top_p: Some(1.0),
                top_k: Some(0),
                min_p: Some(1.0),
                repetition_penalty: Some(0.0),
                presence_penalty: Some(-3.0),
                frequency_penalty: Some(9.0),
            })
            .unwrap();
        assert_eq!(resolved.seed, 0);
        assert_eq!(resolved.sampling.temperature, 1.0);
        assert_eq!(resolved.sampling.top_p, 0.95);
        assert_eq!(resolved.sampling.top_k, -1);
        assert_eq!(resolved.sampling.min_p, 0.0);
        assert_eq!(resolved.sampling.repeat_penalty, 1.0);
        assert_eq!(resolved.sampling.presence_penalty, 0.0);
        assert_eq!(resolved.sampling.frequency_penalty, 0.0);
    }

    #[test]
    fn inclusive_clamping_matches_the_declared_unit_table() {
        // Ranges T[.5,1.5], top_p[.5,1], min_p[0,.5], rep[.5,2], pres[-2,2],
        // freq[-1,1], top_k[1,100]; -1e100/i64::MIN and 1e100/u64::MAX clamp
        // to the inclusive endpoints.
        let defaults = Sampling {
            ranges: SamplingRanges {
                temperature: Some(SamplingRange { min: 0.5, max: 1.5 }),
                top_p: Some(SamplingRange { min: 0.5, max: 1.0 }),
                min_p: Some(SamplingRange { min: 0.0, max: 0.5 }),
                repetition_penalty: Some(SamplingRange { min: 0.5, max: 2.0 }),
                presence_penalty: Some(SamplingRange {
                    min: -2.0,
                    max: 2.0,
                }),
                frequency_penalty: Some(SamplingRange {
                    min: -1.0,
                    max: 1.0,
                }),
                top_k: Some(SamplingRange { min: 1, max: 100 }),
            },
            ..Sampling::default()
        };
        let low = SamplingPolicy::package(defaults)
            .resolve(&SamplingRequest {
                temperature: Some(-1e100),
                top_p: Some(-1e100),
                min_p: Some(-1e100),
                repetition_penalty: Some(-1e100),
                presence_penalty: Some(-1e100),
                frequency_penalty: Some(-1e100),
                top_k: Some(i128::from(i64::MIN)),
                ..SamplingRequest::default()
            })
            .unwrap();
        assert_eq!(
            [
                low.sampling.temperature,
                low.sampling.top_p,
                low.sampling.min_p,
                low.sampling.repeat_penalty,
                low.sampling.presence_penalty,
                low.sampling.frequency_penalty,
            ],
            [0.5, 0.5, 0.0, 0.5, -2.0, -1.0]
        );
        assert_eq!(low.sampling.top_k, 1);
        let high = SamplingPolicy::package(defaults)
            .resolve(&SamplingRequest {
                temperature: Some(1e100),
                top_p: Some(1e100),
                min_p: Some(1e100),
                repetition_penalty: Some(1e100),
                presence_penalty: Some(1e100),
                frequency_penalty: Some(1e100),
                top_k: Some(i128::from(u64::MAX)),
                ..SamplingRequest::default()
            })
            .unwrap();
        assert_eq!(
            [
                high.sampling.temperature,
                high.sampling.top_p,
                high.sampling.min_p,
                high.sampling.repeat_penalty,
                high.sampling.presence_penalty,
                high.sampling.frequency_penalty,
            ],
            [1.5, 1.0, 0.5, 2.0, 2.0, 1.0]
        );
        assert_eq!(high.sampling.top_k, 100);
    }

    #[test]
    fn top_k_minus_one_survives_and_fractional_values_are_rejected_by_typing() {
        // `top_k` is a signed `int32`; `-1` keeps the full vocabulary.
        let resolved = SamplingPolicy::package(dsv41())
            .resolve(&SamplingRequest {
                top_k: Some(-1),
                ..SamplingRequest::default()
            })
            .unwrap();
        assert_eq!(resolved.sampling.top_k, -1);
        assert_eq!(crate::stage::admission_top_k(-1), -1);
        assert_eq!(crate::stage::admission_top_k(0), 0);
    }

    #[test]
    fn invalid_package_ranges_are_rejected() {
        // A range must contain the default and both ends must validate.
        let missing = Sampling {
            temperature: 1.0,
            ranges: SamplingRanges {
                temperature: Some(SamplingRange { min: 0.5, max: 0.9 }),
                ..SamplingRanges::default()
            },
            ..Sampling::default()
        };
        let error = SamplingPolicy::package(missing)
            .resolve(&SamplingRequest::default())
            .unwrap_err();
        assert!(
            error.contains("sampling range must contain the default: temperature"),
            "{error}"
        );
        let zero = Sampling {
            temperature: 0.0,
            ..Sampling::default()
        };
        let error = SamplingPolicy::package(zero)
            .resolve(&SamplingRequest::default())
            .unwrap_err();
        assert!(error.contains("temperature=0 is unsupported"), "{error}");
    }

    #[test]
    fn the_seed_is_not_a_range_and_adds_the_lane_index() {
        let policy = SamplingPolicy::package(Sampling::default());
        assert_eq!(policy.resolve(&SamplingRequest::default()).unwrap().seed, 0);
        assert_eq!(
            policy
                .resolve(&SamplingRequest {
                    seed: Some(u64::MAX),
                    ..SamplingRequest::default()
                })
                .unwrap()
                .seed,
            u64::MAX
        );
        assert_eq!(
            policy
                .resolve_for_index(
                    &SamplingRequest {
                        seed: Some(u64::MAX),
                        ..SamplingRequest::default()
                    },
                    1
                )
                .unwrap()
                .seed,
            0
        );
        assert_eq!(
            policy
                .resolve_for_index(&SamplingRequest::default(), 3)
                .unwrap()
                .sampling
                .seed,
            3
        );
    }

    #[test]
    fn continuation_seeds_are_splitmix64_over_the_count_and_do_not_repeat() {
        // SplitMix64's published seed-0 first output is 0xE220A8397B1DCDAF;
        // Ember's rule mixes the count in as `seed ^ count*gamma`, so the first
        // generated token lands on that published vector.
        assert_eq!(
            continuation_seed(0, 1),
            0xE220_A839_7B1D_CDAF,
            "published SplitMix64 seed-0 output"
        );
        assert_eq!(continuation_seed(0, 0), 0);
        assert_eq!(continuation_seed(7, 100), continuation_seed(7, 100));
        assert_ne!(continuation_seed(7, 100), continuation_seed(7, 101));
        assert_ne!(continuation_seed(7, 100), continuation_seed(8, 100));
        assert_ne!(continuation_seed(7, 100), 7);
        assert_eq!(continuation_seed(7, 100), 16_633_538_529_299_460_544);
        // The finalizer is a bijection on u64, so distinct mixed states give
        // distinct continuation seeds: no count collides with another.
        let mut seen = std::collections::BTreeSet::new();
        for generated in 0..1024u32 {
            assert!(seen.insert(continuation_seed(0x1234_5678, generated)));
        }
    }

    #[test]
    fn the_fallback_keeps_client_values_and_zero_resolves_to_the_default() {
        let policy = SamplingPolicy::fallback(Sampling {
            temperature: 0.7,
            top_p: 0.95,
            top_k: 20,
            ..Sampling::default()
        });
        let resolved = policy
            .resolve(&SamplingRequest {
                temperature: Some(0.0),
                top_p: Some(0.0),
                top_k: Some(5),
                repetition_penalty: Some(1.2),
                ..SamplingRequest::default()
            })
            .unwrap();
        assert_eq!(resolved.sampling.temperature, 0.7);
        assert_eq!(resolved.sampling.top_p, 0.95);
        assert_eq!(resolved.sampling.top_k, 5);
        assert_eq!(resolved.sampling.repeat_penalty, 1.2);
        // `is_greedy` marks the lane; the resolver's job is the positive
        // staged temperature.
        let resolved = policy
            .resolve(&SamplingRequest {
                temperature: Some(0.3),
                top_k: Some(-1),
                ..SamplingRequest::default()
            })
            .unwrap();
        assert_eq!(resolved.sampling.temperature, 0.3);
        assert_eq!(resolved.sampling.top_k, -1);
    }
}
