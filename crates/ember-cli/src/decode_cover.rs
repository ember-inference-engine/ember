//! Cheapest per-step cover for a dense decode cohort.
//!
//! A captured `decodeN` graph samples every one of its `N` rows, so a cohort of
//! `L` live lanes is served either by one wider launch with `N - L` dead rows
//! staged and masked, or by a decomposition into exact-width launches. Which is
//! cheaper depends on the capture, not on the row count: on the DSV41 gb202 TP4
//! package a `decode16` at 5 live rows costs 14.71 ms of step time while the
//! exact `4+1` decomposition costs 15.16 ms, and a `decode16` at 15 live rows is
//! still cheaper than `8+4+2+1` (`docs/189`, `docs/187`).
//!
//! This module owns three things:
//!
//! * [`SEED_MICROS`] — the per-launch step times measured in the committed
//!   receipts, keyed by `(graph width, live rows)`. Every rank prices from this
//!   table by default, so every rank computes the same cover from the same
//!   inputs; a shape the table does not name is priced at its graph's
//!   exact-width entry.
//! * [`CoverCosts`] — the table a boot prices from. It is the seed table and
//!   nothing else, so two ranks with the same package and cohort price the same
//!   shapes and vote the same `BatchFingerprint`. The chosen shape travels in
//!   the step plan (`StepPlan::cover_launches`), so the decode launch is the
//!   leader's cover on every rank.
//! * [`cover`] — the decision. It compares exactly two candidates: one padded
//!   launch of the smallest captured width covering the cohort, and the
//!   cheapest exact-width decomposition. A decomposition must beat the single
//!   launch by [`SINGLE_LAUNCH_MARGIN_PCT`] to win, so a near-tie keeps one
//!   launch (fewer serialization points) and does not flip on measurement noise.
//!
//! The choice is a pure function of the cohort size, the usable captured
//! widths and the cost table. On the default seed table every rank runs it on
//! the same inputs, and `BatchFingerprint` compares the resulting widths.

/// One dense decode launch: a `decode{width}` graph run for `live` rows.
///
/// `live == width` is an exact-width launch; `live < width` is a padded launch
/// whose dead tail is staged with the package's binding padding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CoverLaunch {
    pub(crate) width: usize,
    pub(crate) live: usize,
}

/// The seed table: measured wall step time in microseconds per launch, keyed by
/// `(captured graph width, live rows)`.
///
/// Exact-width entries are per-launch step times; a padded entry measures the
/// same graph with `width - live` dead rows. The values are the committed
/// receipts' step/cycle p50s:
///
/// * `(1,1) 6,380`, `(2,2) 7,270`, `(4,4) 8,780`, `(16,16) 17,650` — solved
///   from the pre-#380 padded arm's measured C5/C6/C7 exact cycles (`4+1 =
///   15.16`, `4+2 = 16.05`, `4+2+1 = 22.43`) and the C16 padded cycle
///   (`docs/189-padded-decode-next-larger.md` §3);
/// * `(8,8) 12,500`, `(32,32) 24,100` — the `#318` fast-gather step times
///   (11.588 ms and 23.186 ms of device time) plus the measured 0.9 ms host
///   tail (`docs/187-decode-step-remove-the-logits-all-gather.md` §1);
/// * `(16,5) 14,710`, `(16,6) 15,130`, `(16,7) 15,510`, `(16,8) 15,880` — the
///   padded `decode16` cycles at 5-8 live rows (`docs/189` §3).
///
/// These are DSV41 gb202 TP4 values; another package starts on the nearest
/// larger seed (a performance-only choice, never a correctness one) and seeds
/// its own rows after measuring its launches (the doc's §2). hyperflare#542's
/// ten-capacity ladder (1, 2, 4, 6, 8, 12, 16, 24, 32, 64) has no measured
/// `decode6`/`12`/`24`/`64` row yet; [`exact_width_us`] prices them as upper
/// bounds until a receipt adds the rows.
///
/// A shape with no entry is priced at its graph's exact-width cost, which is an
/// upper bound for a padded launch (activating dead rows is not free, but it is
/// cheaper than making them live). This is the only table a boot prices from.
#[cfg(test)]
pub(crate) const SEED_MICROS: &[(usize, usize, u32)] = &[
    (1, 1, 6_380),
    (2, 2, 7_270),
    (4, 4, 8_780),
    (8, 8, 12_500),
    (16, 5, 14_710),
    (16, 6, 15_130),
    (16, 7, 15_510),
    (16, 8, 15_880),
    (16, 16, 17_650),
    (32, 32, 24_100),
];

/// How much cheaper a decomposition must be before it replaces one launch.
///
/// The seed table's only near-tie is 17 lanes (`16+1 = 24,030` versus
/// `decode32 = 24,100`, 0.3 %). Five percent keeps that near-tie on the single
/// launch, which has one launch/drain serialization point instead of several.
pub(crate) const SINGLE_LAUNCH_MARGIN_PCT: u32 = 5;

/// The seed table [`cover`] prices from, keyed by `(graph width, live rows)`.
///
/// [`cover`] prices a candidate launch with [`Self::micros`], which reads
/// [`SEED_MICROS`] only: every rank prices the same cohort from the same
/// inputs, so every rank chooses the same cover and votes the same
/// `BatchFingerprint`.
#[derive(Clone, Debug, Default)]
pub(crate) struct CoverCosts;

impl CoverCosts {
    /// The seed table.
    #[must_use]
    pub(crate) fn new() -> Self {
        Self
    }

    /// The step time a launch of `width` for `live` rows is priced at.
    ///
    /// Order: the seed entry for the shape, then the graph's exact-width price
    /// ([`exact_width_us`]). The fallback matters for a package whose widths
    /// are not the DSV41 seed ladder (a `decode3` is priced at `decode4`'s
    /// seed, a `decode12` at `decode16`'s, a `decode64` at two `decode32`s).
    #[must_use]
    pub(crate) fn micros(&self, width: usize, live: usize) -> u64 {
        if let Some(micros) = seed_for(width, live) {
            return u64::from(micros);
        }
        exact_width_us(width)
    }
}

#[inline]
fn seed_for(width: usize, live: usize) -> Option<u32> {
    match (width, live) {
        (1, 1) => Some(6_380),
        (2, 2) => Some(7_270),
        (4, 4) => Some(8_780),
        (8, 8) => Some(12_500),
        (16, 5) => Some(14_710),
        (16, 6) => Some(15_130),
        (16, 7) => Some(15_510),
        (16, 8) => Some(15_880),
        (16, 16) => Some(17_650),
        (32, 32) => Some(24_100),
        _ => None,
    }
}

/// The seeded price of one exact-width launch of `width` rows.
///
/// A seeded width is its own exact-width entry. A width inside the table that
/// the table does not name (`decode3`, hyperflare#542's `decode6`/`12`/`24`)
/// is priced at the exact-width entry of the smallest larger seeded width, never
/// at one of that graph's padded entries: a padded `decode16` at 5 live rows
/// is not a bound for 12 live rows. A narrower capture of the same layers does
/// no more work, so the larger exact-width row is an upper bound. A width above
/// the widest seeded width is priced as whole launches of the widest:
/// `decode64` is two `decode32`s. That holds while the marginal row stays
/// cheaper than a whole `decode32` per 32 rows (753 us per row); the measured
/// 16-to-32 slope is 403 us per row. Interpolating between two seeds could
/// under-price an unmeasured width, and pricing a wider graph at the widest
/// seed made a padded `decode64` look cheaper than `32+1`.
#[inline]
fn exact_width_us(width: usize) -> u64 {
    match width {
        0..=1 => 6_380,
        2 => 7_270,
        3..=4 => 8_780,
        5..=8 => 12_500,
        9..=16 => 17_650,
        17..=32 => 24_100,
        _ => {
            let launches = u64::try_from(width.div_ceil(32)).unwrap_or(u64::MAX);
            24_100u64.saturating_mul(launches)
        }
    }
}

/// The seed-table step time of one exact-width launch.
///
/// This is the price [`CoverCosts::micros`] gives an exact-width launch
/// ([`exact_width_us`]), and zero for no rows.
/// The step plan prices a cohort's decode time with it, so the plan's prefill
/// budget is a pure function of the planned cover and carries no rank-local
/// measurement.
#[must_use]
pub(crate) fn seed_step_us(width: usize) -> u64 {
    if width == 0 {
        return 0;
    }
    exact_width_us(width)
}

/// One dynamic-programming cell: the cheapest decomposition of a lane count
/// into usable widths, and the width its plan launches first.
/// `launches == u32::MAX` encodes unreachable, halving the stack table size.
#[derive(Clone, Copy, Debug)]
struct Cell {
    cost: u64,
    launches: u32,
    first: u32,
}

impl Cell {
    const UNREACHABLE: Self = Self {
        cost: u64::MAX,
        launches: u32::MAX,
        first: 0,
    };

    #[inline]
    fn reachable(self) -> bool {
        self.launches != u32::MAX
    }
}

/// Fill the DP table for `lanes` using precomputed `(width, exact_cost)` coins
/// in the tie-break order (`widths.iter().rev()`), returning `launches` only if
/// the decomposition is reachable and strictly below `max_cost_exclusive`.
fn decomposition_within(
    lanes: usize,
    coins: &[(usize, u64)],
    max_cost_exclusive: Option<u64>,
) -> Option<Vec<CoverLaunch>> {
    if coins.is_empty() {
        return None;
    }
    let run = |cells: &mut [Cell]| -> Option<Vec<CoverLaunch>> {
        cells[0] = Cell {
            cost: 0,
            launches: 0,
            first: 0,
        };
        let limit = max_cost_exclusive.unwrap_or(u64::MAX);
        for total in 1..=lanes {
            let mut best = Cell::UNREACHABLE;
            for &(width, coin_cost) in coins {
                if width > total {
                    continue;
                }
                let previous = cells[total - width];
                if !previous.reachable() {
                    continue;
                }
                let cost = previous.cost.saturating_add(coin_cost);
                if cost >= limit && max_cost_exclusive.is_some() {
                    continue;
                }
                let launches = previous.launches + 1;
                if !best.reachable()
                    || cost < best.cost
                    || (cost == best.cost && launches < best.launches)
                {
                    best = Cell {
                        cost,
                        launches,
                        first: width as u32,
                    };
                }
            }
            cells[total] = best;
        }
        let target = cells[lanes];
        if !target.reachable() {
            return None;
        }
        if let Some(limit) = max_cost_exclusive {
            if target.cost >= limit {
                return None;
            }
        }
        let mut launches = Vec::with_capacity(target.launches as usize);
        let mut at = lanes;
        while at > 0 {
            let width = cells[at].first as usize;
            launches.push(CoverLaunch { width, live: width });
            at -= width;
        }
        Some(launches)
    };
    if lanes <= 64 {
        let mut stack_cells = [Cell::UNREACHABLE; 65];
        run(&mut stack_cells[..=lanes])
    } else {
        let mut heap_cells = vec![Cell::UNREACHABLE; lanes + 1];
        run(&mut heap_cells)
    }
}

/// Stack-first result of [`cover_plan`], avoiding a `Vec` heap allocation for
/// the common empty and single-launch covers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum CoverPlan {
    Empty,
    Single(CoverLaunch),
    Multi(Vec<CoverLaunch>),
}

impl CoverPlan {
    #[inline]
    pub(crate) fn as_slice(&self) -> &[CoverLaunch] {
        match self {
            Self::Empty => &[],
            Self::Single(one) => std::slice::from_ref(one),
            Self::Multi(many) => many.as_slice(),
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::Single(_) => 1,
            Self::Multi(many) => many.len(),
        }
    }

    #[inline]
    pub(crate) fn single(&self) -> Option<CoverLaunch> {
        match self {
            Self::Single(one) => Some(*one),
            Self::Empty | Self::Multi(_) => None,
        }
    }

    #[inline]
    pub(crate) fn into_vec(self) -> Vec<CoverLaunch> {
        match self {
            Self::Empty => Vec::new(),
            Self::Single(one) => vec![one],
            Self::Multi(many) => many,
        }
    }
}

/// The launches one dense step runs for `lanes` live rows, returning a
/// stack-resident [`CoverPlan::Single`] with zero heap allocation whenever one
/// launch covers the cohort.
pub(crate) fn cover_plan(lanes: usize, widths: &[usize], costs: &CoverCosts) -> Option<CoverPlan> {
    if lanes == 0 {
        return Some(CoverPlan::Empty);
    }
    let padded = widths
        .iter()
        .copied()
        .filter(|width| *width >= lanes)
        .min()
        .map(|width| (width, costs.micros(width, lanes)));
    let exact_must_beat = padded.map(|(_, single_micros)| {
        let margin = u64::from(100 - SINGLE_LAUNCH_MARGIN_PCT);
        single_micros.saturating_mul(margin) / 100
    });
    // Precompute exact-width coin prices once in descending visit order
    // (`widths.iter().rev()`), keeping only coins that can participate (`0 < w <= lanes`,
    // and strictly below `exact_must_beat` when a padded launch already exists).
    let mut stack_coins = [(0usize, 0u64); 16];
    let mut stack_len = 0usize;
    let mut heap_coins: Option<Vec<(usize, u64)>> = None;
    let mut min_coin = u64::MAX;
    let mut lp_can_beat = exact_must_beat.is_none();
    let lanes_u128 = lanes as u128;
    for &width in widths.iter().rev() {
        if width == 0 || width > lanes {
            continue;
        }
        let price = costs.micros(width, width);
        if let Some(limit) = exact_must_beat {
            if price >= limit {
                continue;
            }
            if u128::from(price) * lanes_u128 < u128::from(limit) * (width as u128) {
                lp_can_beat = true;
            }
        }
        if price < min_coin {
            min_coin = price;
        }
        if let Some(vec) = heap_coins.as_mut() {
            vec.push((width, price));
        } else if stack_len < stack_coins.len() {
            stack_coins[stack_len] = (width, price);
            stack_len += 1;
        } else {
            let mut vec = Vec::with_capacity(widths.len());
            vec.extend_from_slice(&stack_coins);
            vec.push((width, price));
            heap_coins = Some(vec);
        }
    }
    let coins: &[(usize, u64)] = match heap_coins.as_deref() {
        Some(vec) => vec,
        None => &stack_coins[..stack_len],
    };
    // Exact lower-bound skip: when a covering single launch exists, any winning
    // decomposition uses >= 2 coins (cost >= `2 * min_coin`) and must include at
    // least one coin with per-row cost `c / w < limit / lanes` (otherwise
    // `sum(c_i) * lanes >= limit * sum(w_i) = limit * lanes`).
    if let (Some((width, _)), Some(limit)) = (padded, exact_must_beat) {
        if coins.is_empty() || !lp_can_beat || min_coin.saturating_mul(2) >= limit {
            return Some(CoverPlan::Single(CoverLaunch { width, live: lanes }));
        }
    }
    if let Some(exact_launches) = decomposition_within(lanes, coins, exact_must_beat) {
        return Some(match exact_launches.as_slice() {
            [] => CoverPlan::Empty,
            [one] => CoverPlan::Single(*one),
            _ => CoverPlan::Multi(exact_launches),
        });
    }
    padded.map(|(width, _)| CoverPlan::Single(CoverLaunch { width, live: lanes }))
}

/// The launches one dense step runs for `lanes` live rows.
///
/// `widths` is the package's usable captured ladder: ascending, deduplicated,
/// nonzero, with `--decode-exclude-widths` already removed. The result is `None`
/// when no usable width covers the cohort and no decomposition sums to it;
/// the caller refuses the wave with the package's own name for the cause.
///
/// The two candidates are the single padded launch of the smallest covering
/// width and the cheapest exact decomposition. The single launch wins ties and
/// near-ties ([`SINGLE_LAUNCH_MARGIN_PCT`]).
pub(crate) fn cover(
    lanes: usize,
    widths: &[usize],
    costs: &CoverCosts,
) -> Option<Vec<CoverLaunch>> {
    cover_plan(lanes, widths, costs).map(CoverPlan::into_vec)
}

/// The seed-table cover for `lanes`.
///
/// Used by the boot ladder and by receipts that need the table's expectation
/// before the first wave. [`cover`] with [`CoverCosts`] selects the same
/// launches.
#[cfg(test)]
pub(crate) fn seeded_cover(lanes: usize, widths: &[usize]) -> Option<Vec<CoverLaunch>> {
    cover(lanes, widths, &CoverCosts::new())
}

/// One line's worth of expected covers: a contiguous cohort range and the
/// launch widths it selects. A refusal (`None` cover) is its own range.
///
/// The boot prints this so the operator sees the table's expectation before the
/// first wave, and a receipt can quote it instead of re-deriving it.
pub(crate) fn expected_ranges(
    max_lanes: usize,
    widths: &[usize],
    costs: &CoverCosts,
) -> Vec<(usize, usize, Option<Vec<usize>>)> {
    let mut ranges: Vec<(usize, usize, Option<Vec<usize>>)> = Vec::new();
    let mut start = 1usize;
    let mut current: Option<Vec<usize>> = None;
    let mut open = false;
    for lanes in 1..=max_lanes.max(1) {
        let widths_now = cover(lanes, widths, costs).map(|launches| {
            launches
                .iter()
                .map(|launch| launch.width)
                .collect::<Vec<_>>()
        });
        if !open {
            start = lanes;
            current = widths_now;
            open = true;
        } else if widths_now != current {
            ranges.push((start, lanes - 1, current));
            start = lanes;
            current = widths_now;
        }
    }
    if open {
        ranges.push((start, max_lanes.max(1), current));
    }
    ranges
}

/// `16+1` for a decomposition, `32` for one padded launch.
pub(crate) fn cover_label(widths: &[usize]) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(widths.len().saturating_mul(3));
    for (idx, width) in widths.iter().enumerate() {
        if idx > 0 {
            out.push('+');
        }
        let _ = write!(out, "{width}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const LADDER: [usize; 6] = [1, 2, 4, 8, 16, 32];

    fn one(width: usize, live: usize) -> Option<Vec<CoverLaunch>> {
        Some(vec![CoverLaunch { width, live }])
    }

    fn widths_of(launches: &[CoverLaunch]) -> Vec<usize> {
        launches.iter().map(|launch| launch.width).collect()
    }

    #[test]
    fn the_seed_table_selects_the_expected_single_launch_per_cohort() {
        // The ticket's expected map: one launch for every cohort size, the
        // smallest captured width covering it.
        for (lanes, width) in [
            (1, 1),
            (2, 2),
            (3, 4),
            (4, 4),
            (5, 8),
            (6, 8),
            (7, 8),
            (8, 8),
            (9, 16),
            (12, 16),
            (14, 16),
            (15, 16),
            (16, 16),
            (17, 32),
            (24, 32),
            (31, 32),
            (32, 32),
        ] {
            assert_eq!(
                seeded_cover(lanes, &LADDER),
                one(width, lanes),
                "{lanes} live lanes"
            );
        }
    }

    #[test]
    fn a_decomposition_is_used_when_no_captured_width_covers_the_cohort() {
        // A package with no width above four still serves five lanes as 4+1;
        // the cover is not a refusal just because the padded candidate is absent.
        assert_eq!(
            seeded_cover(5, &[1, 2, 4]),
            Some(vec![
                CoverLaunch { width: 4, live: 4 },
                CoverLaunch { width: 1, live: 1 },
            ])
        );
        assert_eq!(
            seeded_cover(6, &[4]),
            None,
            "no decomposition of six from a four-wide ladder"
        );
    }

    #[test]
    fn a_near_tie_keeps_one_launch_and_is_stable() {
        // 17 lanes: 16+1 is 24,030 us and decode32 is 24,100 us in the seed
        // table, 0.3 % apart. The tie rule must pick one launch, and repeated
        // calls (the rank vote and the launch) must agree bit for bit.
        let first = seeded_cover(17, &LADDER).unwrap();
        assert_eq!(
            first,
            vec![CoverLaunch {
                width: 32,
                live: 17
            }]
        );
        for _ in 0..32 {
            assert_eq!(seeded_cover(17, &LADDER), Some(first.clone()));
        }
    }

    #[test]
    fn excluded_widths_are_never_launched_or_decomposed() {
        // Width 8 excluded: the measured padded decode16 (14.71-15.88 ms at
        // 5-8 live rows) is cheaper than 4+1 (15.16) and 4+2 (16.05), so every
        // cohort from 5 to 16 runs one decode16. A decomposition is never the
        // cover here, and the excluded width is never a candidate.
        let usable = [1, 2, 4, 16, 32];
        assert_eq!(widths_of(&seeded_cover(5, &usable).unwrap()), vec![16]);
        assert_eq!(widths_of(&seeded_cover(6, &usable).unwrap()), vec![16]);
        assert_eq!(widths_of(&seeded_cover(7, &usable).unwrap()), vec![16]);
        assert_eq!(widths_of(&seeded_cover(8, &usable).unwrap()), vec![16]);
        assert_eq!(widths_of(&seeded_cover(15, &usable).unwrap()), vec![16]);
        assert_eq!(widths_of(&seeded_cover(17, &usable).unwrap()), vec![32]);
        // An excluded width is never part of any candidate.
        for lanes in 1..=32 {
            for launch in seeded_cover(lanes, &usable).unwrap() {
                assert_ne!(launch.width, 8, "{lanes} live lanes");
            }
        }
    }

    #[test]
    fn the_expected_ranges_name_every_cohort_once() {
        let ranges = expected_ranges(32, &LADDER, &CoverCosts::new());
        assert_eq!(
            ranges,
            vec![
                (1, 1, Some(vec![1])),
                (2, 2, Some(vec![2])),
                (3, 4, Some(vec![4])),
                (5, 8, Some(vec![8])),
                (9, 16, Some(vec![16])),
                (17, 32, Some(vec![32])),
            ]
        );
        assert_eq!(cover_label(&ranges[3].2.clone().unwrap()), "8");
        assert_eq!(cover_label(&[16, 1]), "16+1");
    }

    #[test]
    fn a_width_the_seed_table_does_not_name_is_priced_at_the_next_larger_seed() {
        let costs = CoverCosts::new();
        assert_eq!(costs.micros(3, 3), 8_780);
        assert_eq!(costs.micros(5, 5), 12_500);
        // The bound is the larger graph's exact-width row, not the padded
        // decode16-at-5-rows entry that happens to sort first.
        assert_eq!(costs.micros(12, 12), 17_650);
        assert_eq!(costs.micros(12, 9), 17_650);
        // Above the widest seed: whole decode32 launches, never decode32's
        // price for twice the rows.
        assert_eq!(costs.micros(64, 64), 48_200);
        assert_eq!(costs.micros(64, 33), 48_200);
    }

    /// hyperflare#542's batch capacities (`BATCH_CAPACITIES` in
    /// `ignition/components/capacity.py`).
    const TEN_CAPACITIES: [usize; 10] = [1, 2, 4, 6, 8, 12, 16, 24, 32, 64];

    #[test]
    fn every_capacity_of_the_ten_capacity_ladder_has_a_nonzero_upper_bound_price() {
        let mut previous = 0;
        for width in TEN_CAPACITIES {
            let step = seed_step_us(width);
            assert!(step > 0, "decode{width} is priced at zero");
            assert!(
                step >= previous,
                "decode{width} is cheaper than a narrower capacity"
            );
            assert_eq!(
                step,
                CoverCosts::new().micros(width, width),
                "decode{width}"
            );
            previous = step;
        }
        // Each intermediate capacity is bounded by the next measured width.
        assert_eq!(seed_step_us(6), seed_step_us(8));
        assert_eq!(seed_step_us(12), seed_step_us(16));
        assert_eq!(seed_step_us(24), seed_step_us(32));
        assert_eq!(seed_step_us(64), 2 * seed_step_us(32));
    }

    #[test]
    fn the_ten_capacity_ladder_covers_every_cohort_without_an_underpriced_decode64() {
        let ranges = expected_ranges(33, &TEN_CAPACITIES, &CoverCosts::new());
        assert_eq!(
            ranges,
            vec![
                (1, 1, Some(vec![1])),
                (2, 2, Some(vec![2])),
                (3, 4, Some(vec![4])),
                (5, 6, Some(vec![6])),
                (7, 8, Some(vec![8])),
                (9, 12, Some(vec![12])),
                (13, 16, Some(vec![16])),
                (17, 24, Some(vec![24])),
                (25, 32, Some(vec![32])),
                // A padded decode64 priced at decode32's 24,100 us won here.
                (33, 33, Some(vec![32, 1])),
            ]
        );
        for lanes in 1..=64 {
            let launches = seeded_cover(lanes, &TEN_CAPACITIES).expect("a cover");
            let live: usize = launches.iter().map(|launch| launch.live).sum();
            assert_eq!(live, lanes, "{lanes} live lanes");
            for launch in &launches {
                assert!(
                    TEN_CAPACITIES.contains(&launch.width),
                    "{lanes}: {launch:?}"
                );
            }
        }
    }

    #[test]
    fn a_power_of_two_package_prices_and_covers_cohorts_up_to_32_as_before() {
        // `1a828e72` declares decode1..decode64 in powers of two, and the
        // multi-rank default `--max-batch 32` stops cohorts at 32 lanes. Every
        // one of those cohorts keeps its cover and its priced step.
        const PACKAGE: [usize; 7] = [1, 2, 4, 8, 16, 32, 64];
        const STEP_US: [(usize, u64); 6] = [
            (1, 6_380),
            (2, 7_270),
            (4, 8_780),
            (8, 12_500),
            (16, 17_650),
            (32, 24_100),
        ];
        for (width, step) in STEP_US {
            assert_eq!(seed_step_us(width), step, "decode{width}");
        }
        assert_eq!(
            expected_ranges(32, &PACKAGE, &CoverCosts::new()),
            expected_ranges(32, &LADDER, &CoverCosts::new())
        );
        for lanes in 1..=32 {
            assert_eq!(
                seeded_cover(lanes, &PACKAGE),
                seeded_cover(lanes, &LADDER),
                "{lanes} live lanes"
            );
        }
    }

    #[test]
    fn seed_for_and_exact_width_us_match_seed_micros_table() {
        let ref_seed = |width: usize, live: usize| -> Option<u32> {
            SEED_MICROS
                .iter()
                .find(|(w, l, _)| *w == width && *l == live)
                .map(|(_, _, us)| *us)
        };
        let ref_exact = |width: usize| -> u64 {
            if let Some(us) = ref_seed(width, width) {
                return u64::from(us);
            }
            let exact = || SEED_MICROS.iter().filter(|(w, l, _)| w == l);
            if let Some((_, _, us)) = exact()
                .filter(|(w, _, _)| *w >= width)
                .min_by_key(|(w, _, _)| *w)
            {
                return u64::from(*us);
            }
            let (widest, _, us) = exact().max_by_key(|(w, _, _)| *w).unwrap();
            u64::from(*us).saturating_mul(width.div_ceil(*widest) as u64)
        };
        for width in 0..=128 {
            assert_eq!(exact_width_us(width), ref_exact(width), "width={width}");
            for live in 0..=width.min(40) {
                assert_eq!(
                    seed_for(width, live),
                    ref_seed(width, live),
                    "width={width} live={live}"
                );
            }
        }
        for wide in [129, 255, 256, 513, 1024] {
            assert_eq!(exact_width_us(wide), ref_exact(wide), "wide={wide}");
        }
    }

    #[test]
    fn cover_matches_reference_dp_across_ladders_and_heap_fallbacks() {
        let costs = CoverCosts::new();
        let ref_cover = |lanes: usize, widths: &[usize]| -> Option<Vec<CoverLaunch>> {
            if lanes == 0 {
                return Some(Vec::new());
            }
            let padded = widths
                .iter()
                .copied()
                .filter(|w| *w >= lanes)
                .min()
                .map(|w| {
                    (
                        vec![CoverLaunch {
                            width: w,
                            live: lanes,
                        }],
                        costs.micros(w, lanes),
                    )
                });
            let mut dp = vec![(u64::MAX, usize::MAX, 0usize, false); lanes + 1];
            dp[0] = (0, 0, 0, true);
            for total in 1..=lanes {
                let mut best: Option<(u64, usize, usize)> = None;
                for &w in widths.iter().rev() {
                    if w == 0 || w > total || !dp[total - w].3 {
                        continue;
                    }
                    let cost = dp[total - w].0.saturating_add(costs.micros(w, w));
                    let count = dp[total - w].1 + 1;
                    if best.is_none_or(|b| cost < b.0 || (cost == b.0 && count < b.1)) {
                        best = Some((cost, count, w));
                    }
                }
                if let Some((c, n, w)) = best {
                    dp[total] = (c, n, w, true);
                }
            }
            let exact = dp[lanes].3.then(|| {
                let mut out = Vec::new();
                let mut at = lanes;
                while at > 0 {
                    let w = dp[at].2;
                    out.push(CoverLaunch { width: w, live: w });
                    at -= w;
                }
                (out, dp[lanes].0)
            });
            match (padded, exact) {
                (Some((single, s_us)), Some((ex, e_us))) => {
                    let limit =
                        s_us.saturating_mul(u64::from(100 - SINGLE_LAUNCH_MARGIN_PCT)) / 100;
                    if e_us < limit {
                        Some(ex)
                    } else {
                        Some(single)
                    }
                }
                (Some((single, _)), None) => Some(single),
                (None, Some((ex, _))) => Some(ex),
                (None, None) => None,
            }
        };
        let wide_ladder: Vec<usize> = (1..=20).map(|i| i * 2).collect();
        let ladders: [&[usize]; 6] = [
            &LADDER,
            &TEN_CAPACITIES,
            &[1, 2, 4, 16, 32],
            &[4],
            &[3, 5, 7],
            &wide_ladder,
        ];
        for ladder in ladders {
            // Includes `lanes > 64` to exercise the heap DP fallback and
            // `wide_ladder` (> 16 coins) to exercise the heap coins fallback.
            for lanes in 0..=80 {
                let expected = ref_cover(lanes, ladder);
                let plan = cover_plan(lanes, ladder, &costs);
                match (&plan, &expected) {
                    (None, None) => {}
                    (Some(CoverPlan::Empty), Some(v)) => assert!(v.is_empty()),
                    (Some(CoverPlan::Single(one)), Some(v)) => {
                        assert_eq!(v.as_slice(), &[*one]);
                    }
                    (Some(CoverPlan::Multi(many)), Some(v)) => {
                        assert!(many.len() >= 2);
                        assert_eq!(many, v);
                    }
                    _ => {
                        panic!("mismatch lanes={lanes} ladder={ladder:?}: {plan:?} vs {expected:?}")
                    }
                }
                assert_eq!(
                    cover(lanes, ladder, &costs),
                    expected,
                    "lanes={lanes} ladder={ladder:?}"
                );
            }
        }
    }
}
