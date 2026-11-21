//! Cheapest per-step cover for a dense decode cohort.
//!
//! A captured `decodeN` graph samples every one of its `N` rows, so a cohort of
//! `L` live lanes is served either by one wider launch with `N - L` dead rows
//! staged and masked, or by a decomposition into exact-width launches. Which is
//! cheaper depends on the capture, not on the row count: on the DSV41 gb202 TP4
//! package a `decode16` at 5 live rows costs 14.71 ms of step time while the
//! exact `4+1` decomposition costs 15.16 ms, and a `decode16` at 15 live rows is
//! still cheaper than `8+4+2+1`.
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
///   from the pre- padded arm's measured C5/C6/C7 exact cycles `4+1 =
///   15.16`, `4+2 = 16.05`, `4+2+1 = 22.43`) and the C16 padded cycle
///
/// * `(8,8) 12,500`, `(32,32) 24,100` — the fast-gather step times
///   (11.588 ms and 23.186 ms of device time) plus the measured 0.9 ms host
///   tail;
/// * `(16,5) 14,710`, `(16,6) 15,130`, `(16,7) 15,510`, `(16,8) 15,880` — the
///   padded `decode16` cycles at 5-8 live rows.
///
/// These are DSV41 gb202 TP4 values; another package starts on the nearest
/// larger seed (a performance-only choice, never a correctness one) and seeds
/// its own rows after measuring its launches the doc's
///
/// A shape with no entry is priced at its graph's exact-width cost, which is an
/// upper bound for a padded launch (activating dead rows is not free, but it is
/// cheaper than making them live). This is the only table a boot prices from.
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
    /// Order: the seed entry for the shape, the seed entry for the graph, the
    /// smallest larger seeded width, and finally the widest seed entry. The
    /// fallbacks matter for a package whose widths are not the DSV41 ladder (a
    /// `decode3` is priced at `decode4`'s seed).
    #[must_use]
    pub(crate) fn micros(&self, width: usize, live: usize) -> u64 {
        if let Some(micros) = seed_for(width, live) {
            return u64::from(micros);
        }
        if live != width {
            if let Some(micros) = seed_for(width, width) {
                return u64::from(micros);
            }
        }
        // The nearest larger seeded graph is an upper bound for a width the seed
        // table does not name; the widest entry bounds everything above it.
        SEED_MICROS
            .iter()
            .filter(|(seeded, _, _)| *seeded >= width)
            .min_by_key(|(seeded, _, _)| *seeded)
            .or_else(|| SEED_MICROS.iter().max_by_key(|(seeded, _, _)| *seeded))
            .map_or(u64::from(u32::MAX), |(_, _, micros)| u64::from(*micros))
    }
}

fn seed_for(width: usize, live: usize) -> Option<u32> {
    SEED_MICROS
        .iter()
        .find(|(seeded_width, seeded_live, _)| *seeded_width == width && *seeded_live == live)
        .map(|(_, _, micros)| *micros)
}

/// The seed-table step time of one exact-width launch.
///
/// This is the same fallback [`CoverCosts::micros`] uses: the exact width's
/// row, the nearest larger seeded width (an upper bound for a width the package
/// does not capture), and the widest seed entry.
/// The step plan prices a cohort's decode time with it, so the plan's prefill
/// budget is a pure function of the planned cover and carries no rank-local
/// measurement.
#[must_use]
pub(crate) fn seed_step_us(width: usize) -> u64 {
    if width == 0 {
        return 0;
    }
    if let Some(micros) = seed_for(width, width) {
        return u64::from(micros);
    }
    SEED_MICROS
        .iter()
        .filter(|(seeded, _, _)| *seeded >= width)
        .min_by_key(|(seeded, _, _)| *seeded)
        .or_else(|| SEED_MICROS.iter().max_by_key(|(seeded, _, _)| *seeded))
        .map_or(u64::from(u32::MAX), |(_, _, micros)| u64::from(*micros))
}

/// One candidate cover: its launches and their total priced step time.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Cover {
    launches: Vec<CoverLaunch>,
    micros: u64,
}

/// One dynamic-programming cell: the cheapest decomposition of a lane count
/// into usable widths, and the width its plan launches first.
#[derive(Clone, Copy, Debug, Default)]
struct Cell {
    cost: u64,
    launches: usize,
    first: usize,
    reachable: bool,
}

/// The cheapest exact-width decomposition of `lanes` into usable widths.
///
/// Unbounded coin change with a priced coin per launch. Widths are visited
/// descending, so an equal-cost, equal-launch-count plan keeps the wider first
/// launch; the reconstruction follows one back-pointer per launched group.
/// Returns `None` when no usable width fits the cohort at all (e.g. a
/// `decode4`-only package and five lanes).
fn decomposition(lanes: usize, widths: &[usize], costs: &CoverCosts) -> Option<Cover> {
    let mut cells = vec![Cell::default(); lanes + 1];
    cells[0].reachable = true;
    for total in 1..=lanes {
        let mut best: Option<Cell> = None;
        for &width in widths.iter().rev() {
            if width > total {
                continue;
            }
            let previous = cells[total - width];
            if !previous.reachable {
                continue;
            }
            let cost = previous.cost.saturating_add(costs.micros(width, width));
            let launches = previous.launches + 1;
            let replace = match best {
                None => true,
                Some(current) => {
                    cost < current.cost || (cost == current.cost && launches < current.launches)
                }
            };
            if replace {
                best = Some(Cell {
                    cost,
                    launches,
                    first: width,
                    reachable: true,
                });
            }
        }
        if let Some(cell) = best {
            cells[total] = cell;
        }
    }
    if !cells[lanes].reachable {
        return None;
    }
    let mut launches = Vec::with_capacity(cells[lanes].launches);
    let mut at = lanes;
    while at > 0 {
        let width = cells[at].first;
        launches.push(CoverLaunch { width, live: width });
        at -= width;
    }
    Some(Cover {
        launches,
        micros: cells[lanes].cost,
    })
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
    if lanes == 0 {
        return Some(Vec::new());
    }
    let padded = widths
        .iter()
        .copied()
        .filter(|width| *width >= lanes)
        .min()
        .map(|width| Cover {
            launches: vec![CoverLaunch { width, live: lanes }],
            micros: costs.micros(width, lanes),
        });
    let exact = decomposition(lanes, widths, costs);
    match (padded, exact) {
        (Some(single), Some(exact)) => {
            let margin = u64::from(100 - SINGLE_LAUNCH_MARGIN_PCT);
            let exact_must_beat = single.micros.saturating_mul(margin) / 100;
            if exact.micros < exact_must_beat {
                Some(exact.launches)
            } else {
                Some(single.launches)
            }
        }
        (Some(single), None) => Some(single.launches),
        (None, Some(exact)) => Some(exact.launches),
        (None, None) => None,
    }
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
    widths
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join("+")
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
        // The expected map: one launch for every cohort size, the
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
        assert_eq!(costs.micros(64, 64), 24_100);
    }
}
