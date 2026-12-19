//! Opt-in tier-two host wall time. One dispatch thread owns one rank's pass.
//! Prefetch workers overlap it: only the exposed wait belongs on its clock.
//! `records`, `edges` and `instantiate` are inside `build`, not extra wall.
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::LazyLock;
use std::time::{Duration, Instant};

#[derive(Default)]
struct Sample {
    calls: usize,
    sum: Duration,
    max: Duration,
    peak_start: Duration,
}

type Rows = BTreeMap<(&'static str, &'static str), Sample>;
thread_local! {
    static ROWS: RefCell<Option<Rows>> = const { RefCell::new(None) };
}

// One epoch per process, shared by rank threads and their deferred pin helpers.
// Initialize it before the first measured interval, whichever thread wins.
static EPOCH: LazyLock<Instant> = LazyLock::new(Instant::now);

pub(crate) fn epoch_if_enabled() -> Option<Instant> {
    static ENABLED: LazyLock<bool> =
        LazyLock::new(|| std::env::var_os("EMBER_PROFILE_SEED").as_deref() == Some("1".as_ref()));
    (*ENABLED).then(|| *EPOCH)
}

pub(crate) struct Tier {
    rank: usize,
    split: bool,
    started: Instant,
}

impl Tier {
    pub(crate) fn start(rank: usize, split: bool) -> Option<Self> {
        epoch_if_enabled()?;
        let started = Instant::now();
        ROWS.replace(Some(Rows::new()));
        Some(Self {
            rank,
            split,
            started,
        })
    }
}

impl Drop for Tier {
    fn drop(&mut self) {
        let wall = self.started.elapsed();
        let rank = self.rank;
        let start_us = (self.started - *EPOCH).as_micros();
        let split = self.split;
        let rows = ROWS.take().expect("active tier-two profile");
        for ((stage, family), sample) in rows {
            serve_out!(
                "[ graph-seed-profile ] tier=2 rank={rank} split={split} stage={stage} family={family} calls={} sum_us={} max_us={} peak_start_us={}",
                sample.calls, sample.sum.as_micros(), sample.max.as_micros(), sample.peak_start.as_micros()
            );
        }
        serve_out!(
            "[ graph-seed-profile ] tier=2 rank={rank} split={split} start_us={start_us} wall_us={}",
            wall.as_micros()
        );
    }
}

fn family(name: Option<&str>) -> &'static str {
    match name {
        None => "all",
        Some(name) if name.starts_with("packed-verify") => "verify",
        Some(name) if name.starts_with("packed-proposal") => "proposal",
        Some(name) if ember_core::mtp::is_speculative_name(name) => "complete-spec",
        Some(name) if name.starts_with("terminal_prefill") => "terminal-prefill",
        Some(name) if crate::prefill_policy::prefill_rung_tail(name).is_some() => "prefill",
        Some(_) => "other",
    }
}

pub(crate) fn start() -> Option<Instant> {
    ROWS.with_borrow(|rows| rows.is_some().then(Instant::now))
}

pub(crate) fn record(stage: &'static str, name: Option<&str>, start: Instant, elapsed: Duration) {
    ROWS.with_borrow_mut(|rows| {
        if let Some(rows) = rows {
            let s = rows.entry((stage, family(name))).or_default();
            if s.calls == 0 || elapsed > s.max {
                s.max = elapsed;
                s.peak_start = start.saturating_duration_since(*EPOCH);
            }
            s.calls += 1;
            s.sum += elapsed;
        }
    });
}

pub(crate) fn finish(start: Option<Instant>, stage: &'static str, name: Option<&str>) {
    if let Some(start) = start {
        record(stage, name, start, start.elapsed());
    }
}

pub(crate) fn measure<T>(stage: &'static str, name: Option<&str>, f: impl FnOnce() -> T) -> T {
    let clock = start();
    let result = f();
    finish(clock, stage, name);
    result
}

#[cfg(test)]
pub(crate) fn count_calls(f: impl FnOnce()) -> BTreeMap<(&'static str, &'static str), usize> {
    ROWS.replace(Some(Rows::new()));
    f();
    ROWS.take()
        .unwrap()
        .into_iter()
        .map(|(k, v)| (k, v.calls))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seed_profile_counts_calls_not_successes_and_keeps_nested_driver_separate() {
        assert!(start().is_none());
        assert_eq!(measure("probe", None, || Err::<(), _>(5)), Err(5));
        assert!(ROWS.with_borrow(Option::is_none));
        ROWS.replace(Some(Rows::new()));
        for name in [
            "packed-verify1x8-drafts7-tokens2",
            "packed-verify8x8-drafts7-tokens9",
        ] {
            assert_eq!(
                measure("build", Some(name), || {
                    measure("instantiate", Some(name), || Err::<(), _>(7))
                }),
                Err(7)
            );
        }
        record(
            "records",
            Some("packed-proposal1x8-drafts7"),
            Instant::now(),
            Duration::from_micros(13),
        );
        record(
            "records",
            Some("packed-proposal8x8-drafts7"),
            Instant::now(),
            Duration::from_micros(10),
        );
        std::thread::spawn(|| assert!(start().is_none()))
            .join()
            .unwrap();
        let rows = ROWS.take().unwrap();
        assert_eq!(rows.len(), 3);
        let build = &rows[&("build", "verify")];
        let driver = &rows[&("instantiate", "verify")];
        assert_eq!((build.calls, driver.calls), (2, 2));
        assert!(build.sum >= driver.sum);
        let records = &rows[&("records", "proposal")];
        assert_eq!(
            (
                records.calls,
                records.sum.as_micros(),
                records.max.as_micros()
            ),
            (2, 23, 13)
        );
        assert!(start().is_none());
    }
}
