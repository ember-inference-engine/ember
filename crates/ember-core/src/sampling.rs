//! Portions derived from NVIDIA hyperflare-inference (Apache-2.0), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES and Flare contributors; modified.
//!
//! Client sampling controls resolved against the package's declared defaults
//! and ranges.
//!
//! The algorithm is the official runtime's `sampling_parameters`
//! (`helios/src/server/request.rs:473-565`, commit `18b16e17`):
//!
//! * validate the defaults and every declared range;
//! * a parameter with no declared range is fixed at its default — a client
//!   value is clamped into `[default, default]`, i.e. replaced;
//! * a parameter with a range is clamped inclusively into it, except the DSV41
//!   `temperature-range` export (`0.01..=2.0`): a non-zero value outside that
//!   window is a named refusal that reports the value and the window, not a
//!   clamp;
//! * a missing or `null` control takes the default;
//! * `temperature: 0` (or `-0.0`) is the one special value on the DSV41
//!   `temperature-range` export: the request is marked greedy, the caller
//!   stages `top_k = 1`, `top_p = 1`, `min_p = 0`, and the resolved temperature
//!   stays the window minimum (never 0, never `1e-8`). On every other package
//!   `0` clamps or pins like any numeric value and stays sampled;
//! * `top_k` is an `int32`; `-1` is the package's "keep every token" sentinel;
//! * `seed` is not clamped or ranged: it is taken as sent, or the package
//!   default applies;
//! * a non-numeric/non-finite value is an error; a numeric value outside the
//!   range is not, except the DSV41 window above. The resolved parameters are
//!   validated after clamping.
//!
//! Ember's `generation_config.json`/CLI fallback has no official counterpart.
//! It is resolved by [`SamplingPolicy::fallback`], which keeps client values
//! instead of pinning them to defaults Ember invented; `temperature: 0` there
//! resolves to the default (so the staged value stays positive) and stays
//! sampled, not greedy.

use crate::manifest::{Sampling, SamplingRange};
use crate::stage::Sampling as StagedSampling;

/// One request's sampling controls, after JSON typing.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SamplingRequest {
    pub seed: Option<u64>,
    pub temperature: Option<f64>,
    /// Kept as `i128` so the official `i64`/`u64` clamp accepts every JSON
    /// integer before narrowing to the package's `int32` range.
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
    /// absent range fixes the parameter at the default, exactly as the official
    /// runtime does. `false` only for Ember's generation-config/CLI fallback.
    pub pinned: bool,
}

/// A resolved request: the effective seed and the parameters to stage.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedSampling {
    pub seed: u64,
    pub sampling: StagedSampling,
}

/// The declared window of the DSV41 `temperature-range` export.
/// scopes the client refusal to that package (or this exact window); a package
/// that merely declares another temperature range (Qwen 3.8 `[0.7, 1.0]`,
/// GLM 5.3 `[0.95, 1.0]`) keeps the official clamp.
const DECLARED_TEMPERATURE_WINDOW: SamplingRange<f32> = SamplingRange {
    min: 0.01,
    max: 2.0,
};

impl SamplingPolicy {
    /// A package-declared block: official resolution, ranges included.
    #[must_use]
    pub fn package(defaults: Sampling) -> Self {
        Self {
            defaults,
            pinned: true,
        }
    }

    /// True only on the DSV41 `temperature-range` export (`0.01..=2.0`): a raw
    /// `temperature: 0` is then a per-request greedy lane. Every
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

    /// Resolve one request's controls, then add the official per-lane index to
    /// the seed (`helios/src/server/request.rs:314-315`, commit `18b16e17`).
    pub fn resolve_for_index(
        &self,
        request: &SamplingRequest,
        index: usize,
    ) -> Result<ResolvedSampling, String> {
        let mut resolved = self.resolve(request)?;
        resolved.seed = resolved.seed.wrapping_add(index as u64);
        resolved.sampling.seed = resolved.seed;
        Ok(resolved)
    }

    /// `sampling_parameters` (`helios/src/server/request.rs:473-527`, commit
    /// `18b16e17`).
    pub fn resolve(&self, request: &SamplingRequest) -> Result<ResolvedSampling, String> {
        let defaults = self.defaults;
        if self.pinned {
            defaults.ranges.validate(&defaults)?;
        }
        let seed = request.seed.unwrap_or(defaults.seed);
        let temperature = if self.pinned {
            // The DSV41 `temperature-range` export exposes a client contract,
            // not a clamp window: a non-zero value outside `0.01..=2.0` is a
            // named refusal that reports the value and the window. Every other
            // package keeps the official clamp-or-pin rule.
            Self::declared_temperature(request.temperature, defaults.ranges.temperature)?;
            Self::sample_number(
                request.temperature,
                defaults.temperature,
                defaults.ranges.temperature,
                "temperature",
            )?
        } else {
            Self::fallback_number(
                request.temperature,
                defaults.temperature,
                "temperature",
                FallbackDomain::Temperature,
            )?
        };
        let top_p = if self.pinned {
            Self::sample_number(
                request.top_p,
                defaults.top_p,
                defaults.ranges.top_p,
                "top_p",
            )?
        } else {
            Self::fallback_number(request.top_p, defaults.top_p, "top_p", FallbackDomain::TopP)?
        };
        let min_p = if self.pinned {
            Self::sample_number(
                request.min_p,
                defaults.min_p,
                defaults.ranges.min_p,
                "min_p",
            )?
        } else {
            Self::fallback_number(
                request.min_p,
                defaults.min_p,
                "min_p",
                FallbackDomain::UnitInterval,
            )?
        };
        let repetition_penalty = if self.pinned {
            Self::sample_number(
                request.repetition_penalty,
                defaults.repeat_penalty,
                defaults.ranges.repetition_penalty,
                "repetition_penalty",
            )?
        } else {
            Self::fallback_number(
                request.repetition_penalty,
                defaults.repeat_penalty,
                "repetition_penalty",
                FallbackDomain::Positive,
            )?
        };
        let presence_penalty = if self.pinned {
            Self::sample_number(
                request.presence_penalty,
                defaults.presence_penalty,
                defaults.ranges.presence_penalty,
                "presence_penalty",
            )?
        } else {
            Self::fallback_number(
                request.presence_penalty,
                defaults.presence_penalty,
                "presence_penalty",
                FallbackDomain::AnyFinite,
            )?
        };
        let frequency_penalty = if self.pinned {
            Self::sample_number(
                request.frequency_penalty,
                defaults.frequency_penalty,
                defaults.ranges.frequency_penalty,
                "frequency_penalty",
            )?
        } else {
            Self::fallback_number(
                request.frequency_penalty,
                defaults.frequency_penalty,
                "frequency_penalty",
                FallbackDomain::AnyFinite,
            )?
        };
        let top_k = if self.pinned {
            let range = defaults
                .ranges
                .top_k
                .unwrap_or_else(|| SamplingRange::fixed(defaults.top_k));
            request
                .top_k
                .map(|value| clamp_i128(value, range.min.into(), range.max.into()) as i32)
                .unwrap_or(defaults.top_k)
        } else {
            request
                .top_k
                .map(|value| clamp_i128(value, i128::from(-1i32), i128::from(i32::MAX)) as i32)
                .unwrap_or(defaults.top_k)
        };
        // `sampling.validate()` (`request.rs:525-526`). A resolved parameter
        // outside the sampler's domain is a server/package error, but it is
        // reported with the same named message the official runtime uses.
        let probe = Sampling {
            seed,
            temperature,
            top_k,
            top_p,
            min_p,
            repeat_penalty: repetition_penalty,
            presence_penalty,
            frequency_penalty,
            ranges: Default::default(),
        };
        probe.validate()?;
        Ok(ResolvedSampling {
            seed,
            sampling: StagedSampling {
                seed,
                temperature,
                top_p,
                min_p,
                repeat_penalty: repetition_penalty,
                presence_penalty,
                frequency_penalty,
                top_k,
            },
        })
    }

    /// The DSV41 `temperature-range` window is the client contract: a non-zero
    /// value outside it is refused with the value and the window, not silently
    /// clamped into it. `0` and `-0.0` are exempt; the resolver still returns
    /// a positive temperature for them. Any other package — including Qwen 3.8
    /// and GLM 5.3, which declare their own temperature ranges — returns
    /// `Ok()` here and keeps the official clamp-or-pin rule in
    /// [`Self::sample_number`].
    fn declared_temperature(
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
            // `sample_number` owns the finite-value wording.
            return Ok(());
        }
        if value == 0.0 {
            // `0` and `-0.0` are never an error; `sample_number` resolves
            // them to the positive range minimum.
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

    /// `sampling_number` (`helios/src/server/request.rs:528-551`, commit
    /// `18b16e17`): absent takes the default; present is clamped inclusively
    /// into the declared range (or `[default, default]` when there is none).
    fn sample_number(
        value: Option<f64>,
        default: f32,
        range: Option<SamplingRange<f32>>,
        name: &str,
    ) -> Result<f32, String> {
        let Some(value) = value else {
            return Ok(default);
        };
        let range = range.unwrap_or_else(|| SamplingRange::fixed(default));
        if !value.is_finite() {
            return Err(format!("{name} must be a finite number"));
        }
        Ok(value.clamp(f64::from(range.min), f64::from(range.max)) as f32)
    }

    /// Ember's fallback resolution. The client's value is kept when the sampler
    /// accepts it; a zero or negative `temperature`, `top_p` or
    /// `repetition_penalty` value, or one that underflows FP32, takes the
    /// default, and a non-finite value is refused. A raw zero still marks the
    /// request greedy in [`SamplingRequest::is_greedy`]; the resolved
    /// temperature here stays positive so the sampler never receives 0.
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
            FallbackDomain::Temperature | FallbackDomain::Positive => {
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
            FallbackDomain::Temperature | FallbackDomain::TopP | FallbackDomain::Positive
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
}

#[derive(Clone, Copy)]
enum FallbackDomain {
    Temperature,
    TopP,
    Positive,
    UnitInterval,
    AnyFinite,
}

fn clamp_i128(value: i128, min: i128, max: i128) -> i128 {
    value.clamp(min, max)
}

/// The seed a preempted request's continuation uses after `generated` tokens.
///
/// `continuation_seed` (`helios/src/server/runtime.rs:316-330`, commit
/// `18b16e17`): SplitMix64 over the original request seed and the cumulative
/// generated-token count, so a readmission does not replay the stream that
/// already produced those tokens. The official runtime applies it in `park`
/// only (`runtime.rs:1921-1960`); Ember has no preemption/readmission path
/// today, so this is exposed for the seam that adds one and is asserted here
/// against the official function.
#[must_use]
pub fn continuation_seed(seed: u64, generated: u32) -> u64 {
    let mut value = seed ^ u64::from(generated).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::{SamplingRange, SamplingRanges};

    /// `ignition/recipes/deepseek41/recipe.py:55-56` at commit `18b16e17`:
    /// temperature 1.0, top_p 1.0, top_k -1; ranges top_p [0.95, 1.0] and
    /// repetition_penalty [1.0, 1.1].
    fn dsv41_18b16e17() -> Sampling {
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

    /// Stable `972e28e4` removed the DSV41 top_p range
    /// (`ignition/recipes/deepseek41/recipe.py:54-55`); every other field is
    /// identical.
    fn dsv41_972e28e4() -> Sampling {
        Sampling {
            ranges: SamplingRanges {
                top_p: None,
                ..dsv41_18b16e17().ranges
            },
            ..dsv41_18b16e17()
        }
    }

    /// The record the `temperature-range` recipe produces: DSV41's current
    /// block plus an explicit client temperature window `[0.01, 2.0]`.
    fn dsv41_declared_temperature() -> Sampling {
        Sampling {
            ranges: SamplingRanges {
                temperature: Some(SamplingRange {
                    min: 0.01,
                    max: 2.0,
                }),
                ..dsv41_18b16e17().ranges
            },
            ..dsv41_18b16e17()
        }
    }

    /// `ignition/recipes/qwen38/recipe.py:64-66` at commit `18b16e17`.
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

    /// `ignition/recipes/glm53/recipe.py:70-71` at commit `18b16e17`.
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
        // request.rs:479-482,534: an absent field takes `defaults.*`, never
        // the range minimum.
        let policy = SamplingPolicy::package(dsv41_18b16e17());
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
        // `deepseek41/recipe.py:55-56` (18b16e17) + request.rs:510-522,542.
        let request = SamplingRequest {
            seed: Some(42),
            temperature: Some(0.5),
            top_p: Some(0.1),
            top_k: Some(20),
            repetition_penalty: Some(2.0),
            ..SamplingRequest::default()
        };
        let resolved = SamplingPolicy::package(dsv41_18b16e17())
            .resolve(&request)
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
            [1.0, 0.95, 0.0, 1.1, 0.0, 0.0],
            "official order is [T, top_p, min_p, repetition, presence, frequency] \
             (model.rs:217-227)"
        );
        assert_eq!(resolved.sampling.top_k, -1, "no top_k range pins -1");
        assert_eq!(resolved.seed, 42);
    }

    #[test]
    fn stable_dsv41_pins_top_p_when_its_range_is_absent() {
        // The only sampling-policy difference between 18b16e17 and 972e28e4:
        // the DSV41 top_p range is gone, so request.rs:534 fixes top_p at 1.0.
        let resolved = SamplingPolicy::package(dsv41_972e28e4())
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
        // request.rs:528-551 clamps before validate; model.rs:225-253 rejects
        // a resolved 0. The greedy lane is applied by the caller from
        // `SamplingRequest::is_greedy`; this test owns the positive value only.
        // DSV41 has no temperature range -> 1.0.
        assert_eq!(
            SamplingPolicy::package(dsv41_18b16e17())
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
        let policy = SamplingPolicy::package(dsv41_18b16e17());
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
        // qwen38 recipe ranges + request.rs:510-522,542. Its temperature range
        // [0.7, 1.0] is not the DSV41 window, so it keeps clamping.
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
        // Outside Qwen's [0.7, 1.0] the official clamp still applies; only the
        // DSV41 window refuses.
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
        // `sampling_defaults` test at request.rs:789-809: defaults
        // {seed 123, T 1, top_p.95, top_k -1}; every explicit value is
        // replaced by the default, the client seed 0 is kept.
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
    fn inclusive_clamping_matches_the_official_unit_table() {
        // request.rs:812-845: ranges T[.5,1.5], top_p[.5,1], min_p[0,.5],
        // rep[.5,2], pres[-2,2], freq[-1,1], top_k[1,100]; -1e100/i64::MIN and
        // 1e100/u64::MAX clamp to the inclusive endpoints. The temperature
        // range here is not the DSV41 window, so it clamps like the rest.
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
    fn top_k_minus_one_survives_and_fractional_values_are_rejected_upstream() {
        // proto top_k int32 (runtime_package.proto:426); sampling.py:280 keeps
        // the full vocabulary for k <= 0.
        let resolved = SamplingPolicy::package(dsv41_18b16e17())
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
        // model.rs:183-211: a range must contain the default and both ends
        // must validate.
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
        // request.rs:483 `integer(object, "seed", defaults.seed)` and
        // request.rs:314-315 `wrapping_add(index)`.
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
    fn continuation_seeds_match_the_official_splitmix_and_invariants() {
        // runtime.rs:316-330, 3105-3110 (18b16e17).
        assert_eq!(continuation_seed(7, 100), continuation_seed(7, 100));
        assert_ne!(continuation_seed(7, 100), continuation_seed(7, 101));
        assert_ne!(continuation_seed(7, 100), continuation_seed(8, 100));
        assert_ne!(continuation_seed(7, 100), 7);
        // Cross-checked value of the official code for (seed 7, generated 100).
        assert_eq!(continuation_seed(7, 100), 16_633_538_529_299_460_544);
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
        // `SamplingRequest::is_greedy` marks the lane; the resolver's job is
        // the positive staged temperature.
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
