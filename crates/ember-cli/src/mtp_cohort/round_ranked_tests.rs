//! Ranked-allocation, residual-DP, and scaling parity tests for `mtp_cohort::round`.

use super::*;

fn oracle_fill_group(
    shape: &WaveShape,
    input: &WaveInput<'_, '_>,
    selected: &[usize],
) -> Option<(Vec<usize>, f64)> {
    let depths = max_depths(input);
    let mut priced = vec![0usize; input.lanes.len()];
    let mut full_rows = 0usize;
    for &lane in selected {
        let ceiling = effective_ceiling(&input.lanes[lane], shape);
        if ceiling == 0 {
            return None;
        }
        priced[lane] = ceiling;
        full_rows += ceiling;
    }
    if full_rows > shape.packed {
        let mut slots = Vec::new();
        for &lane in selected {
            let ceiling = effective_ceiling(&input.lanes[lane], shape);
            let curve = if shape.device_prefix {
                input.lanes[lane].forecast
            } else {
                input.lanes[lane].survival
            };
            for depth in 0..ceiling.saturating_sub(1).min(depths) {
                let p = clamp_probability(curve.get(depth).copied().unwrap_or(0.0));
                let score = if p <= 0.0 {
                    0.0
                } else if p >= 1.0 {
                    1.0
                } else {
                    p.powf(input.alpha)
                };
                slots.push((score, depth as u16, lane as u16));
            }
        }
        slots.sort_unstable_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        for &lane in selected {
            priced[lane] = 1;
        }
        let remaining = (shape.packed - selected.len()).min(slots.len());
        for &(_, _, lane) in &slots[..remaining] {
            priced[lane as usize] += 1;
        }
    }
    let mut total = 0.0;
    for &lane in selected {
        let len = priced[lane];
        if len > 0 {
            let curve = if shape.device_prefix {
                input.lanes[lane].forecast
            } else {
                input.lanes[lane].survival
            };
            let sum: f64 = (0..len.saturating_sub(1).min(depths))
                .map(|d| clamp_probability(curve.get(d).copied().unwrap_or(0.0)))
                .sum();
            total += 1.0 + sum;
        }
    }
    Some((priced, total))
}

#[test]
fn pre_sorted_fill_group_matches_per_group_sort_oracle_bit_exact() {
    let mut rng: u64 = 0x517C_C1B7_2722_0A95;
    let mut next_u64 = || {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        rng
    };

    for seed in 0..32usize {
        let n = 2 + (seed % 20);
        let mut f_curves = Vec::with_capacity(n);
        let mut s_curves = Vec::with_capacity(n);
        for _ in 0..n {
            // Intentionally include non-monotone entries, 0.0, 1.0, and ties.
            let mut fc = [0.0f64; 7];
            let mut sc = [0.0f64; 7];
            for d in 0..7 {
                let pick = next_u64() % 10;
                fc[d] = match pick {
                    0 => 0.0,
                    1 => 1.0,
                    2 | 3 => 0.5,
                    _ => (pick as f64) * 0.1,
                };
                let pick2 = next_u64() % 10;
                sc[d] = match pick2 {
                    0 => 0.0,
                    1 => 1.0,
                    2 | 3 => 0.4,
                    _ => (pick2 as f64) * 0.1,
                };
            }
            f_curves.push(fc);
            s_curves.push(sc);
        }
        let wave_lanes: Vec<WaveLane<'_>> = (0..n)
            .map(|i| WaveLane {
                ceiling: 1 + (i % 8),
                forecast: &f_curves[i],
                survival: &s_curves[i],
                skipped: 0,
                width_one: false,
                speculable: true,
            })
            .collect();
        let shapes = [
            WaveShape {
                batch: n,
                width: 8,
                drafts: 7,
                packed: n + (n / 2).max(1),
                device_prefix: true,
                measured_us: Some(1000),
                samples: 8,
                seeded_from: None,
            },
            WaveShape {
                batch: n,
                width: 6,
                drafts: 5,
                packed: n + n,
                device_prefix: false,
                measured_us: Some(1200),
                samples: 8,
                seeded_from: None,
            },
        ];
        let dense_us = vec![None; n + 1];
        for alpha in [0.0, 0.7, 1.0, 1.5] {
            let input = WaveInput {
                pricing: None,
                lanes: &wave_lanes,
                shapes: &shapes,
                dense_us: &dense_us,
                allow_dense_complement: false,
                alpha,
                output_token_value: 64.0,
                decode_age_price: 0.1,
                force_after: 4,
            };
            with_scratch(&input, |scratch| {
                for shape in &shapes {
                    for count in 1..=n {
                        let selected: Vec<usize> = (0..count).collect();
                        let got = fill_group(shape, &input, &selected, scratch);
                        let exp = oracle_fill_group(shape, &input, &selected);
                        match (got, exp) {
                            (Some(got_tok), Some((exp_priced, exp_tok))) => {
                                for &lane in &selected {
                                    assert_eq!(
                                        scratch.priced[lane], exp_priced[lane],
                                        "seed={seed} alpha={alpha} dev={} count={count} lane={lane}",
                                        shape.device_prefix
                                    );
                                }
                                assert_eq!(
                                    got_tok.to_bits(),
                                    exp_tok.to_bits(),
                                    "seed={seed} alpha={alpha} dev={} count={count}",
                                    shape.device_prefix
                                );
                            }
                            (None, None) => {}
                            _ => panic!("presence mismatch at seed={seed} alpha={alpha}"),
                        }
                    }
                }
            });
        }
    }
}

#[test]
fn single_family_scratch_matches_oracle_across_batch_tiers() {
    for n in [8usize, 16, 32, 64] {
        let curves: Vec<[f64; 7]> = (0..n)
            .map(|i| {
                let base = 0.25 + 0.65 * ((i * 7 + 3) % n) as f64 / n as f64;
                let mut c = [0.0; 7];
                let mut p = base;
                for slot in &mut c {
                    *slot = p;
                    p *= 0.88;
                }
                c
            })
            .collect();
        let survs: Vec<[f64; 7]> = (0..n)
            .map(|i| {
                let base = 0.20 + 0.70 * ((i * 11 + 5) % n) as f64 / n as f64;
                let mut c = [0.0; 7];
                let mut p = base;
                for slot in &mut c {
                    *slot = p;
                    p *= 0.85;
                }
                c
            })
            .collect();
        let wave_lanes: Vec<WaveLane<'_>> = (0..n)
            .map(|i| WaveLane {
                ceiling: 2 + (i % 7),
                forecast: &curves[i],
                survival: &survs[i],
                skipped: (i % 3) as u32,
                width_one: false,
                speculable: true,
            })
            .collect();
        let dense_us = vec![None; n + 1];
        let selected: Vec<usize> = (0..n).collect();
        for device_prefix in [true, false] {
            let shapes = [WaveShape {
                batch: n,
                width: 8,
                drafts: 7,
                packed: n * 3,
                device_prefix,
                measured_us: Some(1500),
                samples: 8,
                seeded_from: None,
            }];
            for alpha in [0.0, 0.7, 1.0, 1.5] {
                let input = WaveInput {
                    pricing: None,
                    lanes: &wave_lanes,
                    shapes: &shapes,
                    dense_us: &dense_us,
                    allow_dense_complement: false,
                    alpha,
                    output_token_value: 64.0,
                    decode_age_price: 0.1,
                    force_after: 4,
                };
                with_scratch(&input, |scratch| {
                    let got = fill_group(&shapes[0], &input, &selected, scratch);
                    let exp = oracle_fill_group(&shapes[0], &input, &selected);
                    match (got, exp) {
                        (Some(got_tok), Some((exp_priced, exp_tok))) => {
                            for &lane in &selected {
                                assert_eq!(scratch.priced[lane], exp_priced[lane]);
                            }
                            assert_eq!(got_tok.to_bits(), exp_tok.to_bits());
                        }
                        (None, None) => {}
                        _ => panic!("mismatch n={n} dev={device_prefix} alpha={alpha}"),
                    }
                });
            }
        }
    }
}

/// Verbatim pre-optimization `O(|shapes| * N)` width-one reference used as an
/// independent differential oracle for [`WidthOneView::fill`].
struct OracleWidthOne {
    single: Vec<Option<WidthOnePrice>>,
    wall_raw: Vec<u64>,
    groups: Vec<u16>,
    step: Vec<u16>,
}

impl OracleWidthOne {
    fn wall(&self, count: usize) -> Option<u64> {
        if count == 0 {
            Some(0)
        } else {
            let w = self.wall_raw[count];
            (w > 0).then_some(w)
        }
    }

    fn new(input: &WaveInput<'_, '_>, n: usize) -> Self {
        let slots = n + 1;
        let mut single = vec![None; slots];
        let mut max_single = 0usize;
        for (index, shape) in input.shapes.iter().enumerate() {
            if shape.width != 1 || shape.batch == 0 {
                continue;
            }
            let Some(micros) = measured(shape).and_then(std::num::NonZeroU64::new) else {
                continue;
            };
            let limit = shape.batch.min(shape.packed).min(n).min(MAX_WAVE_LANES);
            if limit == 0 {
                continue;
            }
            max_single = max_single.max(limit);
            let candidate = WidthOnePrice {
                micros,
                shape: index as u32,
            };
            let cand_rank = (micros.get(), shape.batch, index);
            for slot in &mut single[1..=limit] {
                let replace = match *slot {
                    None => true,
                    Some(current) => cand_rank < width_one_rank(input, current),
                };
                if replace {
                    *slot = Some(candidate);
                }
            }
        }
        let mut wall_raw = vec![0u64; slots];
        let mut groups = vec![0u16; slots];
        let mut step = vec![0u16; slots];
        if max_single > 0 {
            for count in 1..=n {
                let mut best_wall = 0u64;
                let mut best_groups = 0u16;
                let mut best_step = 0u16;
                for (chunk, slot) in single
                    .iter()
                    .enumerate()
                    .take(count.min(max_single) + 1)
                    .skip(1)
                {
                    let Some(p) = *slot else {
                        continue;
                    };
                    let rem = count - chunk;
                    let prev_wall = if rem == 0 { 0 } else { wall_raw[rem] };
                    if rem > 0 && prev_wall == 0 {
                        continue;
                    }
                    let cand_wall = prev_wall.saturating_add(p.micros.get());
                    let cand_groups = groups[rem] + 1;
                    let cand_step = chunk as u16;
                    if best_step == 0
                        || cand_wall < best_wall
                        || (cand_wall == best_wall
                            && (cand_groups < best_groups
                                || (cand_groups == best_groups && cand_step > best_step)))
                    {
                        best_wall = cand_wall;
                        best_groups = cand_groups;
                        best_step = cand_step;
                    }
                }
                if best_step > 0 {
                    wall_raw[count] = best_wall;
                    groups[count] = best_groups;
                    step[count] = best_step;
                }
            }
        }
        Self {
            single,
            wall_raw,
            groups,
            step,
        }
    }
}

/// Verbatim pre-optimization `O(N^2)` residual complement reference used as an
/// independent differential oracle for [`RemainderView::fill`].
struct OracleRemainder {
    wall_raw: [Vec<u64>; 2],
    extra: [Vec<u16>; 2],
    groups: [Vec<u16>; 2],
    zero_is_valid: bool,
    has_any: [bool; 2],
    max_rem_rate_strict: [f64; 2],
}

impl OracleRemainder {
    fn wall(&self, variant: usize, unpacked: usize) -> Option<u64> {
        if unpacked == 0 && self.zero_is_valid {
            Some(0)
        } else {
            let w = self.wall_raw[variant][unpacked];
            (w > 0).then_some(w)
        }
    }

    fn new(input: &WaveInput<'_, '_>, stats: Stats, width_one: &OracleWidthOne) -> Self {
        let slots = stats.spec_wide + 1;
        let mandatory = stats.dense_only;
        let zero_is_valid = mandatory == 0 && stats.pinned == 0;
        let mut table = Self {
            wall_raw: [vec![0; slots], vec![0; slots]],
            extra: [vec![0; slots], vec![0; slots]],
            groups: [vec![0; slots], vec![0; slots]],
            zero_is_valid,
            has_any: [false; 2],
            max_rem_rate_strict: [0.0; 2],
        };
        let max_extra = stats.spec_wide.saturating_sub(stats.forced);
        let mandatory_dense = if mandatory == 0 {
            Some(0)
        } else {
            dense_us(input, mandatory)
        };
        let mandatory_group = u16::from(mandatory > 0);
        for unpacked in 0..=stats.spec_wide {
            let continuation = stats.pinned + unpacked;
            let w1_base = width_one.wall(continuation);
            let base = match (mandatory_dense, w1_base) {
                (Some(dense), Some(rest)) => Some(dense.saturating_add(rest)),
                _ => None,
            };
            let base_groups = mandatory_group + width_one.groups[continuation];
            table.wall_raw[1][unpacked] = base.unwrap_or(0);
            table.extra[1][unpacked] = 0;
            table.groups[1][unpacked] = base_groups;

            let mut best_wall = base;
            let mut best_extra = 0u16;
            let mut best_groups = base_groups;
            if input.allow_dense_complement && max_extra > 0 {
                let limit = unpacked.min(max_extra);
                for extra in 1..=limit {
                    let Some(dense) = dense_us(input, mandatory + extra) else {
                        continue;
                    };
                    let rem_cont = continuation - extra;
                    let Some(rest) = width_one.wall(rem_cont) else {
                        continue;
                    };
                    let wall = dense.saturating_add(rest);
                    if best_wall.is_none_or(|current| wall < current) {
                        best_wall = Some(wall);
                        best_extra = extra as u16;
                        best_groups = 1 + width_one.groups[rem_cont];
                    }
                }
            }
            table.wall_raw[0][unpacked] = best_wall.unwrap_or(0);
            table.extra[0][unpacked] = best_extra;
            table.groups[0][unpacked] = best_groups;

            if unpacked < stats.spec_wide {
                let rem_lanes = (mandatory + stats.pinned + unpacked) as f64;
                if let Some(w) = best_wall {
                    table.has_any[0] = true;
                    if w > 0 {
                        let r = rem_lanes * 1_000_000.0 / (w as f64);
                        if r > table.max_rem_rate_strict[0] {
                            table.max_rem_rate_strict[0] = r;
                        }
                    }
                }
                if let Some(w) = base {
                    table.has_any[1] = true;
                    if w > 0 {
                        let r = rem_lanes * 1_000_000.0 / (w as f64);
                        if r > table.max_rem_rate_strict[1] {
                            table.max_rem_rate_strict[1] = r;
                        }
                    }
                }
            }
        }
        table
    }
}

fn oracle_plan_round(input: &WaveInput<'_, '_>) -> Option<WavePlan> {
    let lanes = input.lanes;
    let n = lanes.len();
    if n == 0
        || n > MAX_WAVE_LANES
        || !input.alpha.is_finite()
        || input.alpha < 0.0
        || !input.output_token_value.is_finite()
        || input.output_token_value < 0.0
        || !input.decode_age_price.is_finite()
        || input.decode_age_price < 0.0
        || lanes.iter().any(|l| l.ceiling == 0)
        || lanes.iter().any(|l| l.width_one && !l.speculable)
    {
        return None;
    }
    let stats = Stats::of(input);
    let width_one = OracleWidthOne::new(input, n);
    let remainder = OracleRemainder::new(input, stats, &width_one);
    let width_one_view = WidthOneView {
        max_single: width_one
            .single
            .iter()
            .rposition(Option::is_some)
            .unwrap_or(0),
        single: &width_one.single,
        wall_raw: &width_one.wall_raw,
        groups: &width_one.groups,
        step: &width_one.step,
        plateau_right: &[],
    };
    let mut best: Option<(Score, Candidate)> = None;
    if stats.pinned == 0 {
        if let Some(micros) = dense_us(input, n) {
            keep(
                &mut best,
                Score {
                    tokens: n as f64,
                    duration_us: Some(micros),
                    groups: 1,
                },
                Candidate::Dense,
            );
        }
    }
    if let Some(wall) = remainder.wall(1, stats.spec_wide) {
        keep(
            &mut best,
            Score {
                tokens: n as f64,
                duration_us: Some(wall),
                groups: usize::from(remainder.groups[1][stats.spec_wide]),
            },
            Candidate::Residual,
        );
    }
    with_scratch(input, |scratch| {
        for (primary, shape) in input.shapes.iter().enumerate() {
            if !valid_packed_shape(shape) {
                continue;
            }
            let spec_wide = packed_order(shape, input, scratch);
            if spec_wide == 0 {
                continue;
            }
            let variant = usize::from(
                !(measured(shape).is_some()
                    && shape.seeded_from.is_none()
                    && input.allow_dense_complement),
            );
            let batch = shape.batch;
            let order_copy: Vec<usize> = scratch.order[..spec_wide].to_vec();
            for count in 1..=spec_wide {
                let groups = count.div_ceil(batch);
                let packed_wall =
                    measured(shape).map(|micros| micros.saturating_mul(groups as u64));
                let unpacked = spec_wide - count;
                let Some(rest) = remainder.wall(variant, unpacked) else {
                    continue;
                };
                let duration_us = packed_wall.map(|packed| packed.saturating_add(rest));
                let mut packed_tokens = 0.0;
                let full = count / batch;
                for g in 0..full {
                    let start = g * batch;
                    let tokens =
                        fill_group(shape, input, &order_copy[start..start + batch], scratch)?;
                    packed_tokens += tokens;
                }
                let rem = count % batch;
                if rem > 0 {
                    let start = count - rem;
                    let tokens = fill_group(shape, input, &order_copy[start..count], scratch)?;
                    packed_tokens += tokens;
                }
                let score = Score {
                    tokens: packed_tokens + (n - count) as f64,
                    duration_us,
                    groups: groups + usize::from(remainder.groups[variant][unpacked]),
                };
                keep(
                    &mut best,
                    score,
                    Candidate::Packed {
                        primary,
                        count,
                        extra_dense: usize::from(remainder.extra[variant][unpacked]),
                    },
                );
            }
        }
        let (score, candidate) = best?;
        let mut selected = vec![0usize; n];
        let mut assigned = vec![false; n];
        let mut covered = vec![0u8; n];
        let groups = build_groups_into(
            input,
            stats,
            &width_one_view,
            candidate,
            scratch,
            &mut selected,
            &mut assigned,
            &mut covered,
        )?;
        Some(wave_plan(
            groups,
            score,
            matches!(candidate, Candidate::Dense),
        ))
    })
}

#[test]
fn plan_round_matches_unpruned_oracle_bit_exact_across_waves_and_edge_cases() {
    let mut rng: u64 = 0xD1B5_4A32_D192_ED03;
    let mut next_u64 = || {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        rng
    };
    for &(n, alpha, allow_dense, mode) in &[
        (1usize, 1.0f64, true, 0u8),
        (4, 0.6, true, 1),
        (8, 0.0, false, 2),
        (8, 0.6, true, 3),
        (16, 1.0, true, 0),
        (16, 0.6, true, 4), // cold exploration mix
        (32, 0.6, true, 1),
        (32, 1.5, false, 2),
        (64, 1.0, true, 0),
        (70, 0.6, true, 1),
    ] {
        let f_curves: Vec<[f64; 7]> = (0..n)
            .map(|_| {
                std::array::from_fn(|_| match next_u64() % 10 {
                    0 => 0.0,
                    1 => 1.0,
                    v => (v as f64) * 0.1,
                })
            })
            .collect();
        let s_curves: Vec<[f64; 7]> = (0..n)
            .map(|_| {
                std::array::from_fn(|_| match next_u64() % 10 {
                    0 => 0.0,
                    1 => 1.0,
                    v => (v as f64) * 0.095,
                })
            })
            .collect();
        let lanes: Vec<WaveLane<'_>> = (0..n)
            .map(|i| WaveLane {
                ceiling: 1 + (i % 8),
                forecast: &f_curves[i],
                survival: &s_curves[i],
                skipped: match mode {
                    1 => (i % 3) as u32,
                    2 => {
                        if i % 4 == 0 {
                            2
                        } else {
                            0
                        }
                    }
                    _ => 0,
                },
                width_one: mode == 3 && i == 0,
                speculable: !(mode == 3 && i == 1),
            })
            .collect();
        let mut shapes = vec![
            WaveShape {
                batch: 1,
                width: 1,
                packed: 1,
                drafts: 0,
                device_prefix: false,
                measured_us: Some(4_500),
                samples: 5,
                seeded_from: None,
            },
            WaveShape {
                batch: 4,
                width: 1,
                packed: 4,
                drafts: 0,
                device_prefix: false,
                measured_us: Some(7_000),
                samples: 5,
                seeded_from: None,
            },
            WaveShape {
                batch: 16,
                width: 1,
                packed: 16,
                drafts: 0,
                device_prefix: false,
                measured_us: Some(15_000),
                samples: 5,
                seeded_from: None,
            },
            WaveShape {
                batch: 64.min(n.max(1)),
                width: 1,
                packed: 64.min(n.max(1)),
                drafts: 0,
                device_prefix: false,
                measured_us: Some(26_000),
                samples: 5,
                seeded_from: None,
            },
        ];
        for &(batch, packed, dev, us, seeded) in &[
            (2usize, 5usize, true, Some(9_000u64), None),
            (2, 11, false, Some(10_500), None),
            (4, 12, true, Some(12_000), Some(0)),
            (4, 24, true, Some(16_000), None),
            (8, 24, true, Some(18_000), None),
            (8, 48, false, Some(22_000), None),
            (
                16,
                40,
                true,
                if mode == 4 { None } else { Some(25_000) },
                None,
            ),
            (32, 65, true, Some(34_000), None),
            (
                n.max(2),
                (n.max(2)) * 2,
                true,
                Some(30_000 + n as u64 * 300),
                None,
            ),
        ] {
            shapes.push(WaveShape {
                batch,
                width: 8,
                packed: packed.max(batch),
                drafts: 7,
                device_prefix: dev,
                measured_us: us,
                samples: if us.is_some() { 5 } else { 0 },
                seeded_from: seeded,
            });
        }
        let mut dense = vec![None; n + 1];
        for (k, slot) in dense.iter_mut().enumerate().skip(1) {
            *slot = Some(4_000 + (k as u64) * 700);
        }
        let input = WaveInput {
            pricing: None,
            lanes: &lanes,
            shapes: &shapes,
            dense_us: &dense,
            allow_dense_complement: allow_dense,
            alpha,
            output_token_value: 64.0,
            decode_age_price: 0.1,
            force_after: 2,
        };
        let got = plan_round(&input);
        let exp = oracle_plan_round(&input);
        match (got, exp) {
            (Some(g), Some(e)) => {
                assert_eq!(
                    g.groups.len(),
                    e.groups.len(),
                    "n={n} alpha={alpha} mode={mode}"
                );
                for (gg, eg) in g.groups.iter().zip(&e.groups) {
                    assert_eq!(gg.kind, eg.kind);
                    assert_eq!(gg.shape, eg.shape);
                    assert_eq!(gg.mask, eg.mask);
                    assert_eq!(gg.lengths, eg.lengths);
                    assert_eq!(gg.probe, eg.probe);
                    assert_eq!(gg.expected_tokens.to_bits(), eg.expected_tokens.to_bits());
                    assert_eq!(gg.duration_us, eg.duration_us);
                }
                assert_eq!(g.expected_tokens.to_bits(), e.expected_tokens.to_bits());
                assert_eq!(g.serial_us, e.serial_us);
                assert_eq!(g.rate.to_bits(), e.rate.to_bits());
                assert_eq!(g.exploration, e.exploration);
                assert_eq!(g.dense, e.dense);
            }
            (None, None) => {}
            _ => panic!("presence mismatch n={n} alpha={alpha} mode={mode}"),
        }
    }
}

#[test]
fn plan_c4_round_and_plan_round_support_intermediate_w7_d6() {
    let f6 = [0.85, 0.72, 0.60, 0.48, 0.36, 0.25];
    let s6 = [0.82, 0.68, 0.55, 0.42, 0.30, 0.20];
    let c4_lanes: Vec<WaveLane<'_>> = (0..C4_POLICY_LANES)
        .map(|_| WaveLane {
            ceiling: 7,
            forecast: &f6,
            survival: &s6,
            skipped: 0,
            width_one: false,
            speculable: true,
        })
        .collect();
    let make_shape = |batch, width, packed, drafts, measured_us| WaveShape {
        batch,
        width,
        packed,
        drafts,
        device_prefix: true,
        measured_us,
        samples: if measured_us.is_some() { 6 } else { 0 },
        seeded_from: None,
    };
    let w7_shapes = [
        make_shape(4, 7, 5, 4, None),
        make_shape(4, 7, 6, 5, None),
        make_shape(4, 7, 8, 6, None),
        make_shape(4, 7, 12, 6, Some(11_500)),
    ];
    let no_dense4 = [None; 5];
    let c4_input = WaveInput {
        pricing: None,
        lanes: &c4_lanes,
        shapes: &w7_shapes,
        dense_us: &no_dense4,
        allow_dense_complement: true,
        alpha: 0.6,
        output_token_value: 64.0,
        decode_age_price: 0.1,
        force_after: 8,
    };

    // Reserving P=8 wins on a W=7/D=6 ladder and stages ceiling=7 per lane.
    let plan = plan_c4_round(&c4_input, 256).expect("W=7/D=6 C4 reserving rung plans");
    assert_eq!(plan.groups.len(), 1);
    assert_eq!(plan.groups[0].kind, GroupKind::Packed);
    assert_eq!(plan.groups[0].shape, Some(2), "W7/P8 is smallest P >= 8");
    assert_eq!(plan.groups[0].lengths, [7, 7, 7, 7]);

    // Under a tight budget below C4_POLICY_MIN_PACKED_ROWS, falls back to largest P < 8.
    let short_plan = plan_c4_round(&c4_input, 7).expect("W=7 short-rung fallback plans");
    assert_eq!(
        short_plan.groups[0].shape,
        Some(1),
        "W7/P6 is largest P < 8"
    );
    assert_eq!(short_plan.groups[0].lengths, [6, 6, 6, 6]);
    assert!(
        plan_c4_round(&c4_input, 4).is_none(),
        "budget <= C4_POLICY_LANES leaves no launchable C4 rung"
    );

    // Mixed W=6 / W=7 / W=8 ordering: tighter P first, wider W at equal P.
    let mixed_w6_w7 = [
        make_shape(4, 6, 8, 5, None),
        make_shape(4, 7, 8, 6, None),
        make_shape(4, 8, 9, 7, None),
    ];
    let mixed_input = WaveInput {
        shapes: &mixed_w6_w7,
        ..c4_input
    };
    let mixed_plan = plan_c4_round(&mixed_input, 256).expect("mixed W6/W7/W8 plans");
    assert_eq!(
        mixed_plan.groups[0].shape,
        Some(1),
        "W7/P8 beats W6/P8 (wider W at equal P) and W8/P9 (tighter P first)"
    );

    let mixed_w7_w8 = [make_shape(4, 7, 8, 6, None), make_shape(4, 8, 8, 7, None)];
    let w7_w8_input = WaveInput {
        shapes: &mixed_w7_w8,
        ..c4_input
    };
    let w7_w8_plan = plan_c4_round(&w7_w8_input, 256).expect("mixed W7/W8 equal-P plans");
    assert_eq!(
        w7_w8_plan.groups[0].shape,
        Some(1),
        "W8/P8 beats W7/P8 at equal P=8"
    );

    // `plan_round` at width=7 matches the unpruned oracle bit-exact across n=4, 8, 16.
    for &n in &[4usize, 8, 16] {
        let lanes: Vec<WaveLane<'_>> = (0..n)
            .map(|i| WaveLane {
                ceiling: 2 + (i % 6),
                forecast: &f6,
                survival: &s6,
                skipped: (i % 2) as u32,
                width_one: false,
                speculable: true,
            })
            .collect();
        let mut shapes = vec![
            WaveShape {
                batch: 1,
                width: 1,
                packed: 1,
                drafts: 0,
                device_prefix: false,
                measured_us: Some(4_500),
                samples: 6,
                seeded_from: None,
            },
            WaveShape {
                batch: 4,
                width: 1,
                packed: 4,
                drafts: 0,
                device_prefix: false,
                measured_us: Some(7_000),
                samples: 6,
                seeded_from: None,
            },
            WaveShape {
                batch: n,
                width: 1,
                packed: n,
                drafts: 0,
                device_prefix: false,
                measured_us: Some(9_000 + (n as u64) * 300),
                samples: 6,
                seeded_from: None,
            },
        ];
        shapes.push(make_shape(4, 7, 8, 6, Some(10_000)));
        shapes.push(make_shape(4, 7, 18, 6, Some(12_000)));
        shapes.push(make_shape(8, 7, 19, 6, Some(14_000)));
        shapes.push(make_shape(8, 7, 40, 6, Some(18_000)));
        shapes.push(make_shape(16, 7, 37, 6, Some(21_000)));
        shapes.push(make_shape(16, 7, 80, 6, Some(27_000)));

        let mut dense = vec![None; n + 1];
        for (k, slot) in dense.iter_mut().enumerate().skip(1) {
            *slot = Some(5_000 + (k as u64) * 800);
        }
        let wave_in = WaveInput {
            pricing: None,
            lanes: &lanes,
            shapes: &shapes,
            dense_us: &dense,
            allow_dense_complement: true,
            alpha: 0.6,
            output_token_value: 64.0,
            decode_age_price: 0.1,
            force_after: 2,
        };
        let got = plan_round(&wave_in).expect("W=7 plan_round produces a plan");
        let exp = oracle_plan_round(&wave_in).expect("W=7 oracle produces a plan");
        assert_eq!(got.groups.len(), exp.groups.len(), "W=7 n={n}");
        assert!(
            got.groups.iter().any(|g| {
                g.kind == GroupKind::Packed && g.shape.is_some_and(|idx| shapes[idx].width == 7)
            }),
            "W=7 n={n} should elect a width=7 packed group"
        );
        for (gg, eg) in got.groups.iter().zip(&exp.groups) {
            assert_eq!(gg.kind, eg.kind);
            assert_eq!(gg.shape, eg.shape);
            assert_eq!(gg.mask, eg.mask);
            assert_eq!(gg.lengths, eg.lengths);
            assert_eq!(gg.expected_tokens.to_bits(), eg.expected_tokens.to_bits());
            assert_eq!(gg.duration_us, eg.duration_us);
            assert!(gg.lengths.iter().all(|&len| len <= 7));
        }
        assert_eq!(got.expected_tokens.to_bits(), exp.expected_tokens.to_bits());
        assert_eq!(got.serial_us, exp.serial_us);
        assert_eq!(got.rate.to_bits(), exp.rate.to_bits());
    }
}

#[test]
fn width_one_and_remainder_plateau_solvers_match_quadratic_reference_across_10000_trials() {
    let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = || {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        rng
    };
    let mut w1_single = vec![None; MAX_WAVE_LANES + 1];
    let mut w1_wall = vec![0u64; MAX_WAVE_LANES + 1];
    let mut w1_groups = vec![0u16; MAX_WAVE_LANES + 1];
    let mut w1_step = vec![0u16; MAX_WAVE_LANES + 1];
    let mut w1_plateau_right = vec![0usize; MAX_WAVE_LANES + 1];
    let mut w1_boundaries = vec![(0usize, 0u64); MAX_WAVE_LANES + 1];
    let mut rem_wall0 = vec![0u64; MAX_WAVE_LANES + 1];
    let mut rem_wall1 = vec![0u64; MAX_WAVE_LANES + 1];
    let mut rem_extra0 = vec![0u16; MAX_WAVE_LANES + 1];
    let mut rem_extra1 = vec![0u16; MAX_WAVE_LANES + 1];
    let mut rem_groups0 = vec![0u16; MAX_WAVE_LANES + 1];
    let mut rem_groups1 = vec![0u16; MAX_WAVE_LANES + 1];
    let mut dense_flat = vec![0u64; MAX_WAVE_LANES + 1];
    let mut dense_plateaus = vec![(0usize, 0usize, 0u64); MAX_WAVE_LANES + 1];
    let mut w1_plateaus = vec![(0usize, 0usize, 0u64); MAX_WAVE_LANES + 1];
    let curve = [0.75; 7];

    for trial in 0..10_000usize {
        let n = if trial < 200 {
            1 + (trial % 16)
        } else if trial % 97 == 0 {
            128 + ((next_u64() as usize) % 129)
        } else {
            1 + ((next_u64() as usize) % 72)
        };
        let pinned = (next_u64() as usize) % (n / 3 + 1);
        let dense_only = (next_u64() as usize) % ((n - pinned) / 3 + 1);
        let spec_wide = n - pinned - dense_only;
        let forced = (next_u64() as usize) % (spec_wide + 1);
        let mut lanes = Vec::with_capacity(n);
        for _ in 0..pinned {
            lanes.push(WaveLane {
                ceiling: 1,
                forecast: &curve,
                survival: &curve,
                skipped: 0,
                width_one: true,
                speculable: true,
            });
        }
        for _ in 0..dense_only {
            lanes.push(WaveLane {
                ceiling: 1,
                forecast: &curve,
                survival: &curve,
                skipped: 0,
                width_one: false,
                speculable: false,
            });
        }
        for idx in 0..spec_wide {
            lanes.push(WaveLane {
                ceiling: 4,
                forecast: &curve,
                survival: &curve,
                skipped: if idx < forced { 2 } else { 0 },
                width_one: false,
                speculable: true,
            });
        }

        let w1_mode = trial % 6;
        let mut shapes = Vec::new();
        if w1_mode != 0 {
            let count = 1 + ((next_u64() as usize) % 10);
            for _ in 0..count {
                let batch = 1 + ((next_u64() as usize) % (n + 4));
                let packed = if next_u64().is_multiple_of(5) {
                    1 + ((next_u64() as usize) % batch)
                } else {
                    batch
                };
                let measured_us = if w1_mode == 5 && next_u64().is_multiple_of(2) {
                    Some(u64::MAX - (next_u64() % 20))
                } else if next_u64().is_multiple_of(8) {
                    None
                } else {
                    Some(1 + (next_u64() % 120) * 10)
                };
                shapes.push(WaveShape {
                    batch,
                    width: 1,
                    packed,
                    drafts: 0,
                    device_prefix: false,
                    measured_us,
                    samples: 5,
                    seeded_from: None,
                });
            }
        }

        let dense_mode = (trial / 6) % 5;
        let mut dense = vec![None; n + 1];
        match dense_mode {
            0 => {
                // Piecewise-constant bucketed dense cover (realistic captured ladder).
                let step_sz = 1 + ((next_u64() as usize) % 8);
                let mut val = 50u64 + (next_u64() % 200);
                for (k, slot) in dense.iter_mut().enumerate().skip(1) {
                    if k % step_sz == 1 && k > 1 {
                        val = val.saturating_add(20 + (next_u64() % 150));
                    }
                    *slot = Some(val);
                }
            }
            1 => {
                // Strictly monotone increasing dense cover (exercises `use_w1_plateaus`).
                let mut val = 10u64 + (next_u64() % 40);
                for slot in dense.iter_mut().skip(1) {
                    val = val.saturating_add(1 + (next_u64() % 30));
                    *slot = Some(val);
                }
            }
            2 => {
                // Non-monotone dense cover with random gaps and plateaus.
                let mut last = 100u64;
                for slot in dense.iter_mut().skip(1) {
                    match next_u64() % 5 {
                        0 => *slot = None,
                        1 | 2 => *slot = Some(last),
                        _ => {
                            last = 1 + (next_u64() % 500);
                            *slot = Some(last);
                        }
                    }
                }
            }
            3 => {
                // Near-`u64::MAX` saturation stress across flat plateaus and gaps.
                let mut last = u64::MAX - (next_u64() % 15);
                for slot in dense.iter_mut().skip(1) {
                    match next_u64() % 4 {
                        0 => *slot = None,
                        1 | 2 => *slot = Some(last),
                        _ => {
                            last = u64::MAX - (next_u64() % 30);
                            *slot = Some(last);
                        }
                    }
                }
            }
            _ => {
                // Sparse single-value or empty dense cover.
                if next_u64().is_multiple_of(2) {
                    let k = 1 + ((next_u64() as usize) % n);
                    dense[k] = Some(1 + (next_u64() % 100));
                }
            }
        }

        let input = WaveInput {
            pricing: None,
            lanes: &lanes,
            shapes: &shapes,
            dense_us: &dense,
            allow_dense_complement: trial % 7 != 0,
            alpha: 0.6,
            output_token_value: 64.0,
            decode_age_price: 0.1,
            force_after: 2,
        };
        let stats = Stats::of(&input);

        let exp_w1 = OracleWidthOne::new(&input, n);
        let exp_rem = OracleRemainder::new(&input, stats, &exp_w1);
        let got_w1 = WidthOneView::fill(
            &input,
            n,
            &mut w1_single,
            &mut w1_wall,
            &mut w1_groups,
            &mut w1_step,
            &mut w1_plateau_right,
            &mut w1_boundaries,
        );
        assert_eq!(got_w1.single.len(), exp_w1.single.len());
        for k in 0..=n {
            assert_eq!(
                got_w1.single[k].map(|p| (p.micros.get(), p.shape)),
                exp_w1.single[k].map(|p| (p.micros.get(), p.shape)),
                "trial={trial} n={n} single[{k}]"
            );
        }
        assert_eq!(
            got_w1.wall_raw,
            exp_w1.wall_raw.as_slice(),
            "trial={trial} w1 wall"
        );
        assert_eq!(
            got_w1.groups,
            exp_w1.groups.as_slice(),
            "trial={trial} w1 groups"
        );
        assert_eq!(got_w1.step, exp_w1.step.as_slice(), "trial={trial} w1 step");

        let got_rem = RemainderView::fill(
            &input,
            stats,
            &got_w1,
            &mut rem_wall0,
            &mut rem_wall1,
            &mut rem_extra0,
            &mut rem_extra1,
            &mut rem_groups0,
            &mut rem_groups1,
            &mut dense_flat,
            &mut dense_plateaus,
            &mut w1_plateaus,
            &mut w1_boundaries,
        );
        assert_eq!(
            got_rem.zero_is_valid, exp_rem.zero_is_valid,
            "trial={trial}"
        );
        assert_eq!(got_rem.has_any, exp_rem.has_any, "trial={trial}");
        for v in 0..2 {
            assert_eq!(
                got_rem.wall_raw[v],
                exp_rem.wall_raw[v].as_slice(),
                "trial={trial} v={v} dense_mode={dense_mode} w1_mode={w1_mode} wall_raw"
            );
            assert_eq!(
                got_rem.extra[v],
                exp_rem.extra[v].as_slice(),
                "trial={trial} v={v} dense_mode={dense_mode} w1_mode={w1_mode} extra"
            );
            assert_eq!(
                got_rem.groups[v],
                exp_rem.groups[v].as_slice(),
                "trial={trial} v={v} dense_mode={dense_mode} w1_mode={w1_mode} groups"
            );
            assert_eq!(
                got_rem.max_rem_rate_strict[v].to_bits(),
                exp_rem.max_rem_rate_strict[v].to_bits(),
                "trial={trial} v={v} max_rem_rate_strict"
            );
        }
    }
}

#[test]
fn c512_to_c2048_plan_round_matches_oracle_and_reuses_wide_tls_scratch() {
    let mut rng: u64 = 0xA5A5_5A5A_1234_5678;
    let mut next_u64 = || {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        rng
    };

    // Pre-warm TLS scratch at 512 lanes so capacity stability can be verified across waves.
    let make_wave = |n: usize, linear_dense: bool, next_u64: &mut dyn FnMut() -> u64| {
        let f_curves: Vec<[f64; 7]> = (0..n)
            .map(|_| {
                let mut p = 0.25 + ((next_u64() % 70) as f64) * 0.01;
                std::array::from_fn(|_| {
                    let out = p;
                    p *= 0.80 + ((next_u64() % 18) as f64) * 0.01;
                    out
                })
            })
            .collect();
        let s_curves: Vec<[f64; 7]> = (0..n)
            .map(|_| {
                let mut p = 0.20 + ((next_u64() % 75) as f64) * 0.01;
                std::array::from_fn(|_| {
                    let out = p;
                    p *= 0.78 + ((next_u64() % 18) as f64) * 0.01;
                    out
                })
            })
            .collect();
        let mut shapes = Vec::new();
        for &b in &[1usize, 2, 4, 8, 16, 32, 64, 128, 256, 512] {
            if b <= n {
                shapes.push(WaveShape {
                    batch: b,
                    width: 1,
                    packed: b,
                    drafts: 0,
                    device_prefix: false,
                    measured_us: Some(3_800 + (b as u64) * 190),
                    samples: 8,
                    seeded_from: None,
                });
            }
        }
        for &(b, mult, dev, us_base) in &[
            (8usize, 2usize, true, 12_000u64),
            (16, 3, false, 18_000),
            (32, 2, true, 24_000),
            (32, 4, false, 31_000),
            (64, 2, true, 36_000),
            (64, 3, false, 44_000),
            (128, 2, true, 58_000),
            (256, 2, true, 96_000),
            (512, 2, true, 175_000),
        ] {
            if b <= n {
                shapes.push(WaveShape {
                    batch: b,
                    width: 8,
                    packed: b * mult,
                    drafts: 7,
                    device_prefix: dev,
                    measured_us: Some(us_base),
                    samples: 8,
                    seeded_from: None,
                });
            }
        }
        let mut dense = vec![None; n + 1];
        let buckets = [1usize, 2, 4, 8, 16, 32, 64, 128, 256, 512];
        for (k, slot) in dense.iter_mut().enumerate().skip(1) {
            if linear_dense {
                *slot = Some(3_500 + (k as u64) * 210);
            } else {
                let cap = buckets.iter().copied().find(|&b| b >= k).unwrap_or(512);
                *slot = Some(3_500 + (cap as u64) * 185);
            }
        }
        (f_curves, s_curves, shapes, dense)
    };

    // Run parity check across wide cohorts (n=65, 128, 256, 512) and both dense shapes.
    let mut first_512_ptrs = None;
    for &(n, linear_dense, alpha, allow_dense) in &[
        (512usize, false, 0.6f64, true),
        (65, false, 0.0, true),
        (128, true, 0.6, true),
        (256, false, 1.0, true),
        (256, true, 0.6, false),
        (512, true, 0.6, true),
    ] {
        let (f_curves, s_curves, shapes, dense) = make_wave(n, linear_dense, &mut next_u64);
        let lanes: Vec<WaveLane<'_>> = (0..n)
            .map(|i| WaveLane {
                ceiling: 2 + (i % 7),
                forecast: &f_curves[i],
                survival: &s_curves[i],
                skipped: if i % 11 == 0 {
                    2
                } else if i % 5 == 0 {
                    1
                } else {
                    0
                },
                width_one: i % 17 == 1,
                speculable: i % 17 == 1 || i % 19 != 2,
            })
            .collect();
        let input = WaveInput {
            pricing: None,
            lanes: &lanes,
            shapes: &shapes,
            dense_us: &dense,
            allow_dense_complement: allow_dense,
            alpha,
            output_token_value: 64.0,
            decode_age_price: 0.1,
            force_after: 2,
        };
        let got = plan_round(&input).expect("wide cohort plans cleanly");
        let exp = oracle_plan_round(&input).expect("wide cohort oracle plans cleanly");
        assert_eq!(
            got.groups.len(),
            exp.groups.len(),
            "n={n} linear={linear_dense}"
        );
        for (gg, eg) in got.groups.iter().zip(&exp.groups) {
            assert_eq!(gg.kind, eg.kind);
            assert_eq!(gg.shape, eg.shape);
            assert_eq!(gg.mask, eg.mask);
            assert_eq!(gg.lengths, eg.lengths);
            assert_eq!(gg.probe, eg.probe);
            assert_eq!(gg.expected_tokens.to_bits(), eg.expected_tokens.to_bits());
            assert_eq!(gg.duration_us, eg.duration_us);
        }
        assert_eq!(got.expected_tokens.to_bits(), exp.expected_tokens.to_bits());
        assert_eq!(got.serial_us, exp.serial_us);
        assert_eq!(got.rate.to_bits(), exp.rate.to_bits());
        assert_eq!(got.exploration, exp.exploration);
        assert_eq!(got.dense, exp.dense);

        let ptrs = WIDE_ROUND_SCRATCH.with(|cell| {
            let s = cell.borrow();
            (
                s.w1_wall.as_ptr() as usize,
                s.w1_wall.capacity(),
                s.rem_wall0.as_ptr() as usize,
                s.forecast_plain.as_ptr() as usize,
                s.rank_src.as_ptr() as usize,
            )
        });
        if let Some(expected_ptrs) = first_512_ptrs {
            assert_eq!(
                ptrs, expected_ptrs,
                "wide TLS scratch must reuse buffers without reallocation at n={n}"
            );
        } else {
            assert!(ptrs.1 >= 513);
            first_512_ptrs = Some(ptrs);
        }
    }
}

#[test]
#[ignore = "off-card CPU A/B microbenchmark for plan_round C32..C512 per-rank scaling"]
fn bench_plan_round_c32_to_c512_mixed_cohort() {
    let mut rng: u64 = 0xC0FF_EE42_9E37_79B9;
    let mut next_u64 = || {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        rng
    };

    let cases: &[(&str, usize, bool, usize)] = &[
        ("live32_piecewise", 32, false, 4_000),
        ("live64_piecewise", 64, false, 2_000),
        ("live128_piecewise", 128, false, 800),
        ("live256_piecewise", 256, false, 400),
        ("live512_piecewise", 512, false, 200),
        ("live256_linear", 256, true, 400),
        ("live512_linear", 512, true, 200),
    ];

    for &(name, n, linear_dense, iters) in cases {
        let f_curves: Vec<[f64; 7]> = (0..n)
            .map(|_| {
                let mut p = 0.30 + ((next_u64() % 65) as f64) * 0.01;
                std::array::from_fn(|_| {
                    let out = p;
                    p *= 0.82 + ((next_u64() % 14) as f64) * 0.01;
                    out
                })
            })
            .collect();
        let s_curves: Vec<[f64; 7]> = (0..n)
            .map(|_| {
                let mut p = 0.25 + ((next_u64() % 68) as f64) * 0.01;
                std::array::from_fn(|_| {
                    let out = p;
                    p *= 0.80 + ((next_u64() % 14) as f64) * 0.01;
                    out
                })
            })
            .collect();
        let lanes: Vec<WaveLane<'_>> = (0..n)
            .map(|i| WaveLane {
                ceiling: 2 + (i % 7),
                forecast: &f_curves[i],
                survival: &s_curves[i],
                skipped: if i % 16 == 0 {
                    2
                } else if i % 7 == 0 {
                    1
                } else {
                    0
                },
                width_one: i % 13 == 1,
                speculable: i % 13 == 1 || i % 15 != 2,
            })
            .collect();
        let mut shapes = Vec::new();
        for &b in &[1usize, 2, 4, 8, 16, 32, 64, 128, 256, 512] {
            if b <= n {
                shapes.push(WaveShape {
                    batch: b,
                    width: 1,
                    packed: b,
                    drafts: 0,
                    device_prefix: false,
                    measured_us: Some(3_800 + (b as u64) * 190),
                    samples: 8,
                    seeded_from: None,
                });
            }
        }
        for &(b, width, mult, dev, us_base) in &[
            (4usize, 6usize, 2usize, true, 9_200u64),
            (4, 8, 3, false, 11_000),
            (8, 6, 2, true, 12_500),
            (8, 8, 3, false, 14_800),
            (16, 6, 2, true, 17_000),
            (16, 8, 3, false, 20_500),
            (32, 6, 2, true, 24_000),
            (32, 8, 3, false, 29_500),
            (64, 6, 2, true, 36_000),
            (64, 8, 3, false, 44_000),
            (128, 6, 2, true, 58_000),
            (128, 8, 2, false, 68_000),
            (256, 6, 2, true, 96_000),
            (256, 8, 2, false, 114_000),
            (512, 6, 2, true, 172_000),
            (512, 8, 2, false, 205_000),
        ] {
            if b <= n {
                shapes.push(WaveShape {
                    batch: b,
                    width,
                    packed: b * mult,
                    drafts: width - 1,
                    device_prefix: dev,
                    measured_us: Some(us_base),
                    samples: 8,
                    seeded_from: None,
                });
            }
        }
        let mut dense = vec![None; n + 1];
        let buckets = [1usize, 2, 4, 8, 16, 32, 64, 128, 256, 512];
        for (k, slot) in dense.iter_mut().enumerate().skip(1) {
            if linear_dense {
                *slot = Some(3_500 + (k as u64) * 210);
            } else {
                let cap = buckets.iter().copied().find(|&b| b >= k).unwrap_or(512);
                *slot = Some(3_500 + (cap as u64) * 185);
            }
        }
        let input = WaveInput {
            pricing: None,
            lanes: &lanes,
            shapes: &shapes,
            dense_us: &dense,
            allow_dense_complement: true,
            alpha: 0.6,
            output_token_value: 64.0,
            decode_age_price: 0.1,
            force_after: 2,
        };

        let hash_plan = |plan: &WavePlan| -> u64 {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            let mix = |h: &mut u64, v: u64| {
                *h ^= v;
                *h = h.wrapping_mul(0x0000_0100_0000_01b3);
            };
            mix(&mut h, plan.expected_tokens.to_bits());
            mix(&mut h, plan.serial_us.unwrap_or(u64::MAX));
            mix(&mut h, plan.groups.len() as u64);
            for g in &plan.groups {
                mix(
                    &mut h,
                    match g.kind {
                        GroupKind::Dense => 1,
                        GroupKind::WidthOne => 2,
                        GroupKind::Packed => 3,
                    },
                );
                mix(&mut h, g.shape.map_or(u64::MAX, |s| s as u64));
                mix(&mut h, g.expected_tokens.to_bits());
                mix(&mut h, g.duration_us.unwrap_or(u64::MAX));
                for &len in &g.lengths {
                    mix(&mut h, len as u64);
                }
            }
            h
        };

        // Warmup
        let mut expected_hash = 0u64;
        for _ in 0..10 {
            let p = plan_round(std::hint::black_box(&input)).expect("bench plans");
            expected_hash = hash_plan(&p);
        }
        let t0 = std::time::Instant::now();
        let mut checksum = 0u64;
        for _ in 0..iters {
            let p = plan_round(std::hint::black_box(&input)).expect("bench plans");
            checksum = checksum.wrapping_add(hash_plan(&p));
        }
        let elapsed_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
        let us_per_wave = elapsed_us / iters as f64;
        eprintln!(
            "BENCH_PLAN_ROUND case={name} iters={iters} us_per_wave={us_per_wave:.3} single_hash={expected_hash:#018x} checksum={checksum:#018x}"
        );
        assert_eq!(checksum, expected_hash.wrapping_mul(iters as u64));
    }
}

fn build_populated_pricing() -> crate::mtp_serve::crowded::Pricing {
    use crate::mtp_serve::crowded::{Feedback, Pricing, RoundCalibration};
    use crate::mtp_serve::AcceptanceProfile;
    let mut pricing = Pricing::default();
    let mut prof = AcceptanceProfile::new(8);
    // Skewed per-lane acceptance vs confidence so `Pricing::factor` yields
    // nontrivial concentration multipliers strictly in `(1.0, 2.0]`.
    for round in 0..12u32 {
        let mut cal = RoundCalibration::default();
        for slot in 0..16usize {
            let high = slot % 3 == 0;
            let conf = if high {
                [0.92f32, 0.88, 0.82, 0.76, 0.70, 0.65, 0.60]
            } else {
                [0.35f32, 0.25, 0.18, 0.12, 0.08, 0.05, 0.04]
            };
            prof.observe_confidence(&conf, 8, 0);
            let accepted = if high { 7 } else { 0 };
            pricing.observe(
                &mut cal,
                slot,
                (slot as i64) + 1,
                &prof,
                Feedback {
                    confidence: &conf,
                    survival: None,
                    observed: 7,
                    accepted,
                    generated_before: round * 2,
                },
            );
        }
        pricing.finish(cal);
    }
    pricing
}

fn assert_plans_bit_exact(got: Option<WavePlan>, exp: Option<WavePlan>, label: &str) {
    match (got, exp) {
        (Some(g), Some(e)) => {
            assert_eq!(g.groups.len(), e.groups.len(), "{label}: groups.len");
            for (idx, (gg, eg)) in g.groups.iter().zip(&e.groups).enumerate() {
                assert_eq!(gg.kind, eg.kind, "{label}: g[{idx}].kind");
                assert_eq!(gg.shape, eg.shape, "{label}: g[{idx}].shape");
                assert_eq!(gg.mask, eg.mask, "{label}: g[{idx}].mask");
                assert_eq!(gg.lengths, eg.lengths, "{label}: g[{idx}].lengths");
                assert_eq!(gg.probe, eg.probe, "{label}: g[{idx}].probe");
                assert_eq!(
                    gg.surplus.to_bits(),
                    eg.surplus.to_bits(),
                    "{label}: g[{idx}].surplus"
                );
                assert_eq!(
                    gg.expected_tokens.to_bits(),
                    eg.expected_tokens.to_bits(),
                    "{label}: g[{idx}].expected_tokens"
                );
                assert_eq!(gg.duration_us, eg.duration_us, "{label}: g[{idx}].duration");
            }
            assert_eq!(
                g.expected_tokens.to_bits(),
                e.expected_tokens.to_bits(),
                "{label}: expected_tokens"
            );
            assert_eq!(g.serial_us, e.serial_us, "{label}: serial_us");
            assert_eq!(g.rate.to_bits(), e.rate.to_bits(), "{label}: rate");
            assert_eq!(g.exploration, e.exploration, "{label}: exploration");
            assert_eq!(g.dense, e.dense, "{label}: dense");
        }
        (None, None) => {}
        _ => panic!("{label}: presence mismatch"),
    }
}

#[test]
fn plan_round_priced_device_prefix_matches_oracle_bit_exact() {
    let pricing = build_populated_pricing();
    assert!(
        pricing.factor(7, 16, 16, 0.6) > 1.0,
        "fixture pricing must produce nontrivial surplus > 1.0"
    );
    let mut rng: u64 = 0x51A7_9C2E_4401_BB13;
    let mut next_u64 = || {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        rng
    };
    for &(n, alpha, allow_dense) in &[
        (8usize, 0.0f64, true),
        (16, 0.6, true),
        (24, 1.0, false),
        (32, 0.6, true),
        (48, 1.4, true),
        (64, 0.6, true),
        (96, 0.6, true),
        (128, 1.0, true),
    ] {
        let f_curves: Vec<[f64; 7]> = (0..n)
            .map(|_| {
                let mut p = 0.25 + ((next_u64() % 70) as f64) * 0.01;
                std::array::from_fn(|_| {
                    let out = p;
                    p *= 0.80 + ((next_u64() % 18) as f64) * 0.01;
                    out
                })
            })
            .collect();
        let s_curves: Vec<[f64; 7]> = (0..n)
            .map(|_| {
                let mut p = 0.20 + ((next_u64() % 70) as f64) * 0.01;
                std::array::from_fn(|_| {
                    let out = p;
                    p *= 0.78 + ((next_u64() % 18) as f64) * 0.01;
                    out
                })
            })
            .collect();
        let lanes: Vec<WaveLane<'_>> = (0..n)
            .map(|i| WaveLane {
                ceiling: 2 + (i % 7),
                forecast: &f_curves[i],
                survival: &s_curves[i],
                skipped: if i % 11 == 0 {
                    2
                } else if i % 5 == 0 {
                    1
                } else {
                    0
                },
                width_one: i % 17 == 3,
                speculable: i % 17 == 3 || i % 19 != 5,
            })
            .collect();
        let mut shapes = Vec::new();
        for &b in &[1usize, 4, 8, 16, 32, 64, 128] {
            if b <= n {
                shapes.push(WaveShape {
                    batch: b,
                    width: 1,
                    packed: b,
                    drafts: 0,
                    device_prefix: false,
                    measured_us: Some(3_500 + (b as u64) * 180),
                    samples: 8,
                    seeded_from: None,
                });
            }
        }
        for &(b, w, mult, dev, us) in &[
            (4usize, 6usize, 2usize, true, 9_000u64),
            (4, 8, 3, true, 10_200),
            (8, 8, 2, true, 12_000),
            (8, 8, 3, false, 13_800),
            (16, 6, 2, true, 16_500),
            (16, 8, 3, true, 19_200),
            (32, 8, 2, true, 24_500),
            (32, 8, 3, false, 28_000),
            (64, 8, 2, true, 37_000),
            (64, 8, 4, true, 48_000),
            (128, 8, 2, true, 64_000),
        ] {
            if b <= n {
                shapes.push(WaveShape {
                    batch: b,
                    width: w,
                    packed: b * mult,
                    drafts: w - 1,
                    device_prefix: dev,
                    measured_us: Some(us),
                    samples: 8,
                    seeded_from: None,
                });
            }
        }
        let mut dense = vec![None; n + 1];
        for (k, slot) in dense.iter_mut().enumerate().skip(1) {
            *slot = Some(3_400 + (k as u64) * 195);
        }
        let input = WaveInput {
            pricing: Some(&pricing),
            lanes: &lanes,
            shapes: &shapes,
            dense_us: &dense,
            allow_dense_complement: allow_dense,
            alpha,
            output_token_value: 64.0,
            decode_age_price: 0.1,
            force_after: 2,
        };
        let got = plan_round(&input);
        let exp = oracle_plan_round(&input);
        assert_plans_bit_exact(got, exp, &format!("priced_dev n={n} alpha={alpha}"));
    }
}

#[test]
fn plan_round_exploration_probe_pruning_matches_oracle_bit_exact() {
    let pricing = build_populated_pricing();
    let mut rng: u64 = 0xAB12_CD34_EF56_7890;
    let mut next_u64 = || {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        rng
    };
    for &(n, with_pricing, tie_mode) in &[
        (8usize, false, false),
        (16, true, false),
        (32, false, true),
        (32, true, true),
        (64, true, false),
        (96, false, false),
        (128, true, false),
    ] {
        let f_curves: Vec<[f64; 7]> = (0..n)
            .map(|i| {
                if tie_mode {
                    // Force exact token ties across counts/groups (zero tails on half of lanes).
                    if i < n / 2 {
                        [1.0; 7]
                    } else {
                        [0.0; 7]
                    }
                } else {
                    let mut p = 0.20 + ((next_u64() % 75) as f64) * 0.01;
                    std::array::from_fn(|_| {
                        let out = p;
                        p *= 0.85;
                        out
                    })
                }
            })
            .collect();
        let s_curves = f_curves.clone();
        let lanes: Vec<WaveLane<'_>> = (0..n)
            .map(|i| WaveLane {
                ceiling: if tie_mode { 4 } else { 2 + (i % 7) },
                forecast: &f_curves[i],
                survival: &s_curves[i],
                skipped: u32::from(i % 9 == 0),
                width_one: i % 15 == 2,
                speculable: i % 15 == 2 || i % 17 != 4,
            })
            .collect();
        let mut shapes = Vec::new();
        for &b in &[1usize, 4, 16, 64] {
            if b <= n {
                shapes.push(WaveShape {
                    batch: b,
                    width: 1,
                    packed: b,
                    drafts: 0,
                    device_prefix: false,
                    measured_us: Some(4_000 + (b as u64) * 180),
                    samples: 8,
                    seeded_from: None,
                });
            }
        }
        for &(b, w, mult, dev, measured_us) in &[
            (4usize, 6usize, 2usize, true, None),
            (8, 8, 2, true, Some(13_000u64)),
            (8, 8, 3, false, None),
            (16, 8, 2, true, None),
            (32, 8, 2, true, None),
            (64, 8, 2, false, None),
        ] {
            if b <= n {
                shapes.push(WaveShape {
                    batch: b,
                    width: w,
                    packed: b * mult,
                    drafts: w - 1,
                    device_prefix: dev,
                    measured_us,
                    samples: usize::from(measured_us.is_some()) * 8,
                    seeded_from: None,
                });
            }
        }
        let dense: Vec<Option<u64>> = (0..=n)
            .map(|k| (k > 0).then_some(3_500 + (k as u64) * 200))
            .collect();
        let input = WaveInput {
            pricing: with_pricing.then_some(&pricing),
            lanes: &lanes,
            shapes: &shapes,
            dense_us: &dense,
            allow_dense_complement: true,
            alpha: 0.6,
            output_token_value: 64.0,
            decode_age_price: 0.1,
            force_after: 2,
        };
        let got = plan_round(&input);
        let exp = oracle_plan_round(&input);
        assert_plans_bit_exact(
            got,
            exp,
            &format!("probe n={n} pricing={with_pricing} tie={tie_mode}"),
        );
    }
}

#[test]
fn remainder_view_monotone_deque_matches_oracle_across_non_monotone_gapped_and_saturating_dense() {
    let mut rng: u64 = 0x7777_1357_2468_ACE0;
    let mut next_u64 = || {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        rng
    };
    let zero = [0.0f64; 1];
    for &(n, mode) in &[
        (16usize, 0u8), // noisy oscillating dense_us
        (32, 1),        // dense_us with frequent None holes
        (64, 2),        // near u64::MAX saturating dense_us + ties
        (128, 0),
        (192, 1),
        (256, 2),
        (512, 0),
    ] {
        let lanes: Vec<WaveLane<'_>> = (0..n)
            .map(|i| WaveLane {
                ceiling: 4,
                forecast: &zero,
                survival: &zero,
                skipped: if i % 19 == 0 { 2 } else { 0 },
                width_one: i % 13 == 1,
                speculable: i % 13 == 1 || i % 17 != 3,
            })
            .collect();
        // Few width-one shapes (power-of-two batches) so `|w1_plateaus| << |dense_plateaus|`
        // guarantees `use_w1_deque == true` on every case.
        let mut shapes = Vec::new();
        for &b in &[1usize, 8, 32, 128, 512] {
            if b <= n {
                shapes.push(WaveShape {
                    batch: b,
                    width: 1,
                    packed: b,
                    drafts: 0,
                    device_prefix: false,
                    measured_us: Some(if mode == 2 {
                        u64::MAX / 4 + (b as u64) * 3
                    } else {
                        4_000 + (b as u64) * 160
                    }),
                    samples: 8,
                    seeded_from: None,
                });
            }
        }
        let mut dense = vec![None; n + 1];
        for (k, slot) in dense.iter_mut().enumerate().skip(1) {
            *slot = match mode {
                0 => Some((3_000 + ((k as u64) * 97)) ^ ((next_u64() % 900) + 1)),
                1 => {
                    if next_u64().is_multiple_of(3) {
                        None
                    } else {
                        Some(2_500 + (next_u64() % 8_000))
                    }
                }
                _ => {
                    if next_u64().is_multiple_of(5) {
                        None
                    } else {
                        Some(u64::MAX - (next_u64() % 20))
                    }
                }
            };
        }
        let input = WaveInput {
            pricing: None,
            lanes: &lanes,
            shapes: &shapes,
            dense_us: &dense,
            allow_dense_complement: true,
            alpha: 0.6,
            output_token_value: 64.0,
            decode_age_price: 0.1,
            force_after: 2,
        };
        let stats = Stats::of(&input);
        let slots = n + 1;
        let mut w1_single = vec![None; slots];
        let mut w1_wall = vec![0u64; slots];
        let mut w1_groups = vec![0u16; slots];
        let mut w1_step = vec![0u16; slots];
        let mut w1_plateau_right = vec![0usize; slots];
        let mut w1_boundaries = vec![(0usize, 0u64); slots];
        let mut rem_wall0 = vec![0u64; slots];
        let mut rem_wall1 = vec![0u64; slots];
        let mut rem_extra0 = vec![0u16; slots];
        let mut rem_extra1 = vec![0u16; slots];
        let mut rem_groups0 = vec![0u16; slots];
        let mut rem_groups1 = vec![0u16; slots];
        let mut dense_flat = vec![0u64; slots];
        let mut dense_plateaus = vec![(0usize, 0usize, 0u64); slots];
        let mut w1_plateaus = vec![(0usize, 0usize, 0u64); slots];

        let exp_w1 = OracleWidthOne::new(&input, n);
        let exp_rem = OracleRemainder::new(&input, stats, &exp_w1);
        let got_w1 = WidthOneView::fill(
            &input,
            n,
            &mut w1_single,
            &mut w1_wall,
            &mut w1_groups,
            &mut w1_step,
            &mut w1_plateau_right,
            &mut w1_boundaries,
        );
        let got_rem = RemainderView::fill(
            &input,
            stats,
            &got_w1,
            &mut rem_wall0,
            &mut rem_wall1,
            &mut rem_extra0,
            &mut rem_extra1,
            &mut rem_groups0,
            &mut rem_groups1,
            &mut dense_flat,
            &mut dense_plateaus,
            &mut w1_plateaus,
            &mut w1_boundaries,
        );
        assert_eq!(
            got_rem.zero_is_valid, exp_rem.zero_is_valid,
            "n={n} mode={mode}"
        );
        assert_eq!(got_rem.has_any, exp_rem.has_any, "n={n} mode={mode}");
        for v in 0..2 {
            assert_eq!(
                got_rem.wall_raw[v],
                exp_rem.wall_raw[v].as_slice(),
                "deque n={n} mode={mode} v={v} wall_raw"
            );
            assert_eq!(
                got_rem.extra[v],
                exp_rem.extra[v].as_slice(),
                "deque n={n} mode={mode} v={v} extra"
            );
            assert_eq!(
                got_rem.groups[v],
                exp_rem.groups[v].as_slice(),
                "deque n={n} mode={mode} v={v} groups"
            );
            assert_eq!(
                got_rem.max_rem_rate_strict[v].to_bits(),
                exp_rem.max_rem_rate_strict[v].to_bits(),
                "deque n={n} mode={mode} v={v} max_rem_rate_strict"
            );
        }
    }
}

#[test]
#[ignore = "off-card CPU A/B microbenchmark for priced/probe/noisy-dense plan_round paths"]
fn bench_plan_round_priced_probe_and_noisy_dense() {
    let pricing = build_populated_pricing();
    let mut rng: u64 = 0xC0FF_EE42_9E37_79B9;
    let mut next_u64 = || {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        rng
    };
    // (name, n, use_pricing, probe_cold, noisy_dense, iters)
    let cases: &[(&str, usize, bool, bool, bool, usize)] = &[
        ("live256_priced_dev", 256, true, false, false, 400),
        ("live512_priced_dev", 512, true, false, false, 200),
        ("live256_probe", 256, false, true, false, 200),
        ("live512_noisy_dense", 512, false, false, true, 200),
    ];
    for &(name, n, use_pricing, probe_cold, noisy_dense, iters) in cases {
        let f_curves: Vec<[f64; 7]> = (0..n)
            .map(|_| {
                let mut p = 0.30 + ((next_u64() % 65) as f64) * 0.01;
                std::array::from_fn(|_| {
                    let out = p;
                    p *= 0.82 + ((next_u64() % 14) as f64) * 0.01;
                    out
                })
            })
            .collect();
        let s_curves: Vec<[f64; 7]> = (0..n)
            .map(|_| {
                let mut p = 0.25 + ((next_u64() % 68) as f64) * 0.01;
                std::array::from_fn(|_| {
                    let out = p;
                    p *= 0.80 + ((next_u64() % 14) as f64) * 0.01;
                    out
                })
            })
            .collect();
        let lanes: Vec<WaveLane<'_>> = (0..n)
            .map(|i| WaveLane {
                ceiling: 2 + (i % 7),
                forecast: &f_curves[i],
                survival: &s_curves[i],
                skipped: if i % 16 == 0 {
                    2
                } else if i % 7 == 0 {
                    1
                } else {
                    0
                },
                width_one: i % 13 == 1,
                speculable: i % 13 == 1 || i % 15 != 2,
            })
            .collect();
        let mut shapes = Vec::new();
        for &b in &[1usize, 2, 4, 8, 16, 32, 64, 128, 256, 512] {
            if b <= n {
                shapes.push(WaveShape {
                    batch: b,
                    width: 1,
                    packed: b,
                    drafts: 0,
                    device_prefix: false,
                    measured_us: Some(3_800 + (b as u64) * 190),
                    samples: 8,
                    seeded_from: None,
                });
            }
        }
        for &(b, width, mult, dev, us_base) in &[
            (4usize, 6usize, 2usize, true, 9_200u64),
            (4, 8, 3, false, 11_000),
            (8, 6, 2, true, 12_500),
            (8, 8, 3, false, 14_800),
            (16, 6, 2, true, 17_000),
            (16, 8, 3, false, 20_500),
            (32, 6, 2, true, 24_000),
            (32, 8, 3, false, 29_500),
            (64, 6, 2, true, 36_000),
            (64, 8, 3, false, 44_000),
            (128, 6, 2, true, 58_000),
            (128, 8, 2, false, 68_000),
            (256, 6, 2, true, 96_000),
            (256, 8, 2, false, 114_000),
            (512, 6, 2, true, 172_000),
            (512, 8, 2, false, 205_000),
        ] {
            if b <= n {
                let measured_us = if probe_cold && (b == 64 || b == 128 || b == 256) {
                    None
                } else {
                    Some(us_base)
                };
                shapes.push(WaveShape {
                    batch: b,
                    width,
                    packed: b * mult,
                    drafts: width - 1,
                    device_prefix: dev,
                    measured_us,
                    samples: usize::from(measured_us.is_some()) * 8,
                    seeded_from: None,
                });
            }
        }
        let mut dense = vec![None; n + 1];
        for (k, slot) in dense.iter_mut().enumerate().skip(1) {
            if noisy_dense {
                let jitter = (next_u64() % 600) as i64 - 300;
                let base = 3_500i64 + (k as i64) * 210 + jitter;
                *slot = Some(base.max(1_000) as u64);
            } else {
                *slot = Some(3_500 + (k as u64) * 210);
            }
        }
        let input = WaveInput {
            pricing: use_pricing.then_some(&pricing),
            lanes: &lanes,
            shapes: &shapes,
            dense_us: &dense,
            allow_dense_complement: true,
            alpha: 0.6,
            output_token_value: 64.0,
            decode_age_price: 0.1,
            force_after: 2,
        };
        let mut last_tokens = 0u64;
        for _ in 0..8 {
            let p = plan_round(std::hint::black_box(&input)).expect("bench plans");
            last_tokens = p.expected_tokens.to_bits();
        }
        let t0 = std::time::Instant::now();
        let mut checksum = 0u64;
        for _ in 0..iters {
            let p = plan_round(std::hint::black_box(&input)).expect("bench plans");
            checksum = checksum.wrapping_add(p.expected_tokens.to_bits());
        }
        let us_per_wave = t0.elapsed().as_secs_f64() * 1_000_000.0 / iters as f64;
        eprintln!(
            "BENCH_PLAN_ROUND_EXT case={name} iters={iters} us_per_wave={us_per_wave:.3} tokens_bits={last_tokens:#018x} checksum={checksum:#018x}"
        );
        assert_eq!(checksum, last_tokens.wrapping_mul(iters as u64));
    }
}
