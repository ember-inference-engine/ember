//! Recorded-input checks for Ember's sampling resolution (`docs/1096`).
//!
//! The expected rows and the grid digest were recorded from the resolver at
//! the commit before the rewrite (`upstream/main` `1ebee050`) over the same
//! public inputs; they are not recomputed here. The invariant sweep is written
//! from the contract, not from the implementation, so a wrong clamp or pin
//! fails even where the recorded digest would change.

use ember_core::manifest::{Sampling, SamplingRange, SamplingRanges};
use ember_core::{continuation_seed, ResolvedSampling, SamplingPolicy, SamplingRequest};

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

fn dsv41_without_top_p_range() -> Sampling {
    Sampling {
        ranges: SamplingRanges {
            top_p: None,
            ..dsv41().ranges
        },
        ..dsv41()
    }
}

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

fn unit_table() -> Sampling {
    Sampling {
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
    }
}

fn policy(name: &str) -> SamplingPolicy {
    match name {
        "dsv41" => SamplingPolicy::package(dsv41()),
        "dsv41-window" => SamplingPolicy::package(dsv41_declared_temperature()),
        "dsv41-stable" => SamplingPolicy::package(dsv41_without_top_p_range()),
        "qwen38" => SamplingPolicy::package(qwen38()),
        "glm53" => SamplingPolicy::package(glm53()),
        "defaults" => SamplingPolicy::package(Sampling::default()),
        "unit" => SamplingPolicy::package(unit_table()),
        "fallback" => SamplingPolicy::fallback(Sampling {
            temperature: 0.7,
            top_p: 0.95,
            top_k: 20,
            ..Sampling::default()
        }),
        "fallback-defaults" => SamplingPolicy::fallback(Sampling::default()),
        other => panic!("unknown package {other}"),
    }
}

const fn request(
    seed: Option<u64>,
    temperature: Option<f64>,
    top_k: Option<i128>,
) -> SamplingRequest {
    SamplingRequest {
        seed,
        temperature,
        top_k,
        top_p: None,
        min_p: None,
        repetition_penalty: None,
        presence_penalty: None,
        frequency_penalty: None,
    }
}

struct Case {
    package: &'static str,
    request: SamplingRequest,
    expected: &'static str,
}

const ERR_NAN: &str = "ERR(temperature must be a finite number)";
const ERR_OUTSIDE_HIGH: &str = "ERR(temperature = 2.5 is outside the supported range 0.01..=2.0 (0 resolves to the window minimum))";
const ERR_OUTSIDE_LOW: &str = "ERR(temperature = 0.001 is outside the supported range 0.01..=2.0 (0 resolves to the window minimum))";

const CASES: &[Case] = &[
    Case {
        package: "dsv41",
        request: request(None, None, None),
        expected: "s=0 T=1.0 p=1.0 m=0.0 r=1.0 pr=0.0 f=0.0 k=-1",
    },
    Case {
        package: "dsv41",
        request: request(None, Some(0.5), Some(20)),
        expected: "s=0 T=1.0 p=1.0 m=0.0 r=1.0 pr=0.0 f=0.0 k=-1",
    },
    Case {
        package: "dsv41",
        request: request(None, Some(0.0), None),
        expected: "s=0 T=1.0 p=1.0 m=0.0 r=1.0 pr=0.0 f=0.0 k=-1",
    },
    Case {
        package: "dsv41",
        request: request(None, Some(2.5), None),
        expected: "s=0 T=1.0 p=1.0 m=0.0 r=1.0 pr=0.0 f=0.0 k=-1",
    },
    Case {
        package: "dsv41",
        request: request(None, Some(f64::NAN), None),
        expected: ERR_NAN,
    },
    Case {
        package: "dsv41",
        request: request(None, None, Some(-1)),
        expected: "s=0 T=1.0 p=1.0 m=0.0 r=1.0 pr=0.0 f=0.0 k=-1",
    },
    Case {
        package: "dsv41",
        request: request(None, None, Some(u64::MAX as i128)),
        expected: "s=0 T=1.0 p=1.0 m=0.0 r=1.0 pr=0.0 f=0.0 k=-1",
    },
    Case {
        package: "dsv41",
        request: request(Some(u64::MAX), None, None),
        expected: "s=18446744073709551615 T=1.0 p=1.0 m=0.0 r=1.0 pr=0.0 f=0.0 k=-1",
    },
    Case {
        package: "dsv41-stable",
        request: SamplingRequest {
            seed: None,
            temperature: None,
            top_k: None,
            top_p: Some(0.95),
            min_p: None,
            repetition_penalty: Some(2.0),
            presence_penalty: None,
            frequency_penalty: None,
        },
        expected: "s=0 T=1.0 p=1.0 m=0.0 r=1.1 pr=0.0 f=0.0 k=-1",
    },
    Case {
        package: "dsv41-window",
        request: request(None, None, None),
        expected: "s=0 T=1.0 p=1.0 m=0.0 r=1.0 pr=0.0 f=0.0 k=-1",
    },
    Case {
        package: "dsv41-window",
        request: request(None, Some(0.5), None),
        expected: "s=0 T=0.5 p=1.0 m=0.0 r=1.0 pr=0.0 f=0.0 k=-1",
    },
    Case {
        package: "dsv41-window",
        request: request(None, Some(0.0), None),
        expected: "s=0 T=0.01 p=1.0 m=0.0 r=1.0 pr=0.0 f=0.0 k=-1",
    },
    Case {
        package: "dsv41-window",
        request: request(None, Some(2.5), None),
        expected: ERR_OUTSIDE_HIGH,
    },
    Case {
        package: "dsv41-window",
        request: request(None, Some(0.001), None),
        expected: ERR_OUTSIDE_LOW,
    },
    Case {
        package: "qwen38",
        request: request(None, None, None),
        expected: "s=0 T=1.0 p=0.95 m=0.0 r=1.0 pr=0.0 f=0.0 k=20",
    },
    Case {
        package: "qwen38",
        request: request(None, Some(0.5), Some(999)),
        expected: "s=0 T=0.7 p=0.95 m=0.0 r=1.0 pr=0.0 f=0.0 k=20",
    },
    Case {
        package: "qwen38",
        request: request(None, Some(0.0), None),
        expected: "s=0 T=0.7 p=0.95 m=0.0 r=1.0 pr=0.0 f=0.0 k=20",
    },
    Case {
        package: "qwen38",
        request: request(None, Some(2.5), None),
        expected: "s=0 T=1.0 p=0.95 m=0.0 r=1.0 pr=0.0 f=0.0 k=20",
    },
    Case {
        package: "glm53",
        request: request(None, None, None),
        expected: "s=0 T=1.0 p=0.95 m=0.0 r=1.0 pr=0.0 f=0.0 k=-1",
    },
    Case {
        package: "glm53",
        request: request(None, Some(0.5), None),
        expected: "s=0 T=0.95 p=0.95 m=0.0 r=1.0 pr=0.0 f=0.0 k=-1",
    },
    Case {
        package: "defaults",
        request: request(None, Some(0.0), Some(0)),
        expected: "s=0 T=1.0 p=0.95 m=0.0 r=1.0 pr=0.0 f=0.0 k=20",
    },
    Case {
        package: "defaults",
        request: request(Some(7), None, None),
        expected: "s=7 T=1.0 p=0.95 m=0.0 r=1.0 pr=0.0 f=0.0 k=20",
    },
    Case {
        package: "unit",
        request: request(None, None, None),
        expected: "s=0 T=1.0 p=0.95 m=0.0 r=1.0 pr=0.0 f=0.0 k=20",
    },
    Case {
        package: "unit",
        request: request(None, Some(-1e100), Some(i64::MIN as i128)),
        expected: "s=0 T=0.5 p=0.95 m=0.0 r=1.0 pr=0.0 f=0.0 k=1",
    },
    Case {
        package: "unit",
        request: request(None, Some(1e100), Some(u64::MAX as i128)),
        expected: "s=0 T=1.5 p=0.95 m=0.0 r=1.0 pr=0.0 f=0.0 k=100",
    },
    Case {
        package: "unit",
        request: SamplingRequest {
            seed: None,
            temperature: Some(-1e100),
            top_k: Some(i64::MIN as i128),
            top_p: Some(-1e100),
            min_p: Some(-1e100),
            repetition_penalty: Some(-1e100),
            presence_penalty: Some(-1e100),
            frequency_penalty: Some(-1e100),
        },
        expected: "s=0 T=0.5 p=0.5 m=0.0 r=0.5 pr=-2.0 f=-1.0 k=1",
    },
    Case {
        package: "unit",
        request: SamplingRequest {
            seed: None,
            temperature: Some(1e100),
            top_k: Some(u64::MAX as i128),
            top_p: Some(1e100),
            min_p: Some(1e100),
            repetition_penalty: Some(1e100),
            presence_penalty: Some(1e100),
            frequency_penalty: Some(1e100),
        },
        expected: "s=0 T=1.5 p=1.0 m=0.5 r=2.0 pr=2.0 f=1.0 k=100",
    },
    Case {
        package: "unit",
        request: request(None, Some(0.0), Some(0)),
        expected: "s=0 T=0.5 p=0.95 m=0.0 r=1.0 pr=0.0 f=0.0 k=1",
    },
    Case {
        package: "fallback-defaults",
        request: request(None, Some(0.3), Some(-1)),
        expected: "s=0 T=0.3 p=0.95 m=0.0 r=1.0 pr=0.0 f=0.0 k=-1",
    },
    Case {
        package: "fallback",
        request: request(None, None, None),
        expected: "s=0 T=0.7 p=0.95 m=0.0 r=1.0 pr=0.0 f=0.0 k=20",
    },
    Case {
        package: "fallback",
        request: request(None, Some(0.3), Some(-1)),
        expected: "s=0 T=0.3 p=0.95 m=0.0 r=1.0 pr=0.0 f=0.0 k=-1",
    },
    Case {
        package: "fallback",
        request: request(None, Some(0.0), Some(5)),
        expected: "s=0 T=0.7 p=0.95 m=0.0 r=1.0 pr=0.0 f=0.0 k=5",
    },
    Case {
        package: "fallback",
        request: request(None, Some(2.5), None),
        expected: "s=0 T=2.5 p=0.95 m=0.0 r=1.0 pr=0.0 f=0.0 k=20",
    },
    Case {
        package: "fallback",
        request: request(None, Some(f64::INFINITY), None),
        expected: "ERR(temperature must be a finite number)",
    },
];

fn rendered(result: Result<ResolvedSampling, String>) -> String {
    match result {
        Ok(resolved) => format!(
            "s={} T={:?} p={:?} m={:?} r={:?} pr={:?} f={:?} k={}",
            resolved.seed,
            resolved.sampling.temperature,
            resolved.sampling.top_p,
            resolved.sampling.min_p,
            resolved.sampling.repeat_penalty,
            resolved.sampling.presence_penalty,
            resolved.sampling.frequency_penalty,
            resolved.sampling.top_k
        ),
        Err(error) => format!("ERR({error})"),
    }
}

#[test]
fn recorded_resolutions_match_the_contract_table() {
    for case in CASES {
        assert_eq!(
            rendered(policy(case.package).resolve(&case.request)),
            case.expected,
            "package {} request {:?}",
            case.package,
            case.request
        );
    }
}

#[test]
fn the_seed_is_the_request_seed_or_the_package_default_plus_the_index() {
    for case in CASES {
        let policy = policy(case.package);
        let base = match policy.resolve(&case.request) {
            Ok(resolved) => resolved.seed,
            Err(_) => continue,
        };
        for index in [0usize, 1, 7, 1 << 20] {
            let resolved = policy.resolve_for_index(&case.request, index).unwrap();
            assert_eq!(resolved.seed, base.wrapping_add(index as u64));
            assert_eq!(resolved.sampling.seed, resolved.seed);
        }
    }
}

/// The independent invariant: a pinned package stages each control inside its
/// declared range, or exactly at the default when it declares none; a top_k
/// without a range is the package default. Fallback packages keep the client
/// value inside the sampler's domain instead.
#[test]
fn every_resolution_obeys_the_declared_bounds() {
    for package in [
        "dsv41",
        "dsv41-window",
        "qwen38",
        "glm53",
        "defaults",
        "unit",
    ] {
        let policy = policy(package);
        let defaults = policy.defaults;
        for temperature in [
            None,
            Some(-1e100),
            Some(-0.0),
            Some(0.0),
            Some(0.01),
            Some(0.5),
            Some(1.0),
            Some(2.0),
            Some(2.5),
            Some(1e100),
        ] {
            for top_k in [None, Some(-2), Some(-1), Some(1), Some(64), Some(1 << 40)] {
                let request = request(Some(11), temperature, top_k);
                let Ok(resolved) = policy.resolve(&request) else {
                    continue;
                };
                let staged = [
                    (
                        resolved.sampling.temperature,
                        defaults.ranges.temperature,
                        defaults.temperature,
                    ),
                    (
                        resolved.sampling.top_p,
                        defaults.ranges.top_p,
                        defaults.top_p,
                    ),
                    (
                        resolved.sampling.min_p,
                        defaults.ranges.min_p,
                        defaults.min_p,
                    ),
                    (
                        resolved.sampling.repeat_penalty,
                        defaults.ranges.repetition_penalty,
                        defaults.repeat_penalty,
                    ),
                    (
                        resolved.sampling.presence_penalty,
                        defaults.ranges.presence_penalty,
                        defaults.presence_penalty,
                    ),
                    (
                        resolved.sampling.frequency_penalty,
                        defaults.ranges.frequency_penalty,
                        defaults.frequency_penalty,
                    ),
                ];
                for (value, range, default) in staged {
                    match range {
                        Some(range) => assert!(
                            value >= range.min && value <= range.max,
                            "{package}: {value} outside {range:?}"
                        ),
                        None => assert_eq!(value, default, "{package}"),
                    }
                }
                match defaults.ranges.top_k {
                    Some(range) => assert!(
                        resolved.sampling.top_k >= range.min
                            && resolved.sampling.top_k <= range.max,
                        "{package}: top_k {} outside {range:?}",
                        resolved.sampling.top_k
                    ),
                    None => assert_eq!(resolved.sampling.top_k, defaults.top_k, "{package}"),
                }
            }
        }
    }
}

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    fn pick<T: Copy>(&mut self, values: &[T]) -> T {
        values[(self.next() >> 33) as usize % values.len()]
    }
}

fn fnv(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

const FLOATS: [Option<f64>; 16] = [
    None,
    Some(-1e100),
    Some(-1.0),
    Some(-0.0),
    Some(0.0),
    Some(0.001),
    Some(0.01),
    Some(0.5),
    Some(0.95),
    Some(1.0),
    Some(1.5),
    Some(2.0),
    Some(2.5),
    Some(1e100),
    Some(f64::NAN),
    Some(f64::INFINITY),
];

const TOP_K: [Option<i128>; 10] = [
    None,
    Some(-2),
    Some(-1),
    Some(0),
    Some(1),
    Some(20),
    Some(100),
    Some(i32::MAX as i128 + 1),
    Some(i64::MIN as i128),
    Some(u64::MAX as i128),
];

const SEEDS: [Option<u64>; 4] = [None, Some(0), Some(7), Some(u64::MAX)];

const PACKAGES: [&str; 8] = [
    "dsv41",
    "dsv41-window",
    "qwen38",
    "glm53",
    "defaults",
    "unit",
    "fallback",
    "fallback-defaults",
];

/// A fixed 4,096-case sweep over every package and every boundary value of
/// every control. The digest was recorded from the resolver at `1ebee050`
/// before the rewrite; a changed clamp, pin, seed rule, refusal or error
/// wording changes it. The printed row also carries the case index so a
/// mismatch is reproducible.
#[test]
fn a_recorded_grid_digest_is_reproduced() {
    let mut lcg = Lcg(0x5eed_1234_abcd_9876);
    let mut lines = Vec::new();
    for _ in 0..4096 {
        let package = PACKAGES[(lcg.next() >> 40) as usize % PACKAGES.len()];
        let request = SamplingRequest {
            seed: lcg.pick(&SEEDS),
            temperature: lcg.pick(&FLOATS),
            top_p: lcg.pick(&FLOATS),
            min_p: lcg.pick(&FLOATS),
            repetition_penalty: lcg.pick(&FLOATS),
            presence_penalty: lcg.pick(&FLOATS),
            frequency_penalty: lcg.pick(&FLOATS),
            top_k: lcg.pick(&TOP_K),
        };
        lines.push(format!(
            "{package} {}",
            rendered(policy(package).resolve(&request))
        ));
    }
    let digest = fnv(lines.join("\n").as_bytes());
    assert_eq!(
        digest, 4_684_433_137_968_853_533,
        "recorded grid digest changed; first differing row is in the printed grid"
    );
}

#[test]
fn continuation_seed_vectors_are_recorded() {
    for (seed, generated, expected) in [
        (0u64, 0u32, 0u64),
        (0, 1, 16_294_208_416_658_607_535),
        (7, 100, 16_633_538_529_299_460_544),
        (7, 101, 8_113_184_762_661_060_843),
        (8, 100, 5_240_593_231_066_316_575),
        (u64::MAX, 0, 13_029_008_266_876_403_067),
        (u64::MAX, u32::MAX, 4_223_065_568_333_409_802),
        (
            0x0123_4567_89ab_cdef,
            0xdead_beef,
            7_546_346_203_088_298_618,
        ),
    ] {
        assert_eq!(
            continuation_seed(seed, generated),
            expected,
            "continuation_seed({seed}, {generated})"
        );
    }
}
