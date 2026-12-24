//! Adaptive device-publication wait predictor and ring-poll backoff for Engram
//! mailbox workers.
use std::time::Duration;

/// Number of log2 `job.rows` buckets tracked by [`WaitPredictor`].
/// Covers `1..2^24` rows (separating `C=1` decode, `decode1024`, `prefill4096`,
/// and `cp4_prefill16384` across distinct buckets without clamping at `2^15`).
const WAIT_BUCKETS: usize = 24;
/// Rolling sample window per bucket for tracking the device-publication time.
pub(super) const WAIT_HISTORY: usize = 16;
/// Initial tight spin catching immediate host/test publications.
const INITIAL_SPIN: Duration = Duration::from_micros(32);
/// Minimum and maximum wake-ahead window before the rolling lower-quartile
/// publication time. The lead follows half the observed min-to-max spread,
/// clamped here: a stable publication cadence wakes close to its quartile (and
/// spins less, cutting the C=1 `engram_delivery::worker_loop` busy-spin
/// share) while a wide/tail-heavy bucket keeps the full 120 us lead that
/// catches early publications without oversleeping.
const MIN_SPIN_LEAD: Duration = Duration::from_micros(40);
const MAX_SPIN_LEAD: Duration = Duration::from_micros(120);
/// Minimum and maximum tight-spin window after waking ahead of the predicted
/// publication before falling back to short slack-free sleeps.
pub(super) const MIN_PREDICTED_SPIN: Duration = Duration::from_micros(250);
pub(super) const MAX_PREDICTED_SPIN: Duration = Duration::from_micros(600);
/// Minimum sleep duration worth a kernel timer syscall; shorter waits spin.
const MIN_SLEEP_THRESHOLD: Duration = Duration::from_micros(15);
/// Cap any single sleep chunk so cancellation and `ring_timeout` are observed
/// promptly even during multi-second prefill chunks.
const MAX_SLEEP_CHUNK: Duration = Duration::from_micros(500);
/// Slack-free fallback polling interval for cold or outlier waits.
const FALLBACK_SLEEP: Duration = Duration::from_micros(10);
/// Cold waits switch to the coarser interval after this threshold.
const LONG_WAIT_THRESHOLD: Duration = Duration::from_millis(10);
const LONG_FALLBACK_SLEEP: Duration = Duration::from_micros(50);

/// Keep polling tightly through a near miss. For slower outliers, double the
/// interval after each ten nominal polls, up to the existing long-wait cap.
/// Use time since the miss, not total job time: a long prefill may still be
/// inside its predicted spin window long after `LONG_WAIT_THRESHOLD`.
fn ring_poll_sleep(elapsed: Duration, predicted: Option<(Duration, Duration)>) -> Option<Duration> {
    if let Some((wake_at, spin_until)) = predicted {
        if elapsed < wake_at {
            let until_wake = wake_at - elapsed;
            return (until_wake >= MIN_SLEEP_THRESHOLD).then(|| until_wake.min(MAX_SLEEP_CHUNK));
        }
        let late = elapsed.checked_sub(spin_until)?;
        if elapsed < LONG_WAIT_THRESHOLD {
            if late < FALLBACK_SLEEP * 10 {
                return Some(FALLBACK_SLEEP);
            }
            if late < FALLBACK_SLEEP * 30 {
                return Some(FALLBACK_SLEEP * 2);
            }
            if late < FALLBACK_SLEEP * 70 {
                return Some(FALLBACK_SLEEP * 4);
            }
        }
    } else if elapsed < LONG_WAIT_THRESHOLD {
        return Some(FALLBACK_SLEEP);
    }
    Some(LONG_FALLBACK_SLEEP)
}

#[derive(Default)]
struct WaitBucket {
    samples_ns: [u64; WAIT_HISTORY],
    next: u8,
    len: u8,
}

impl WaitBucket {
    /// With fewer samples the lower quartile is still just the minimum.
    fn established(&self) -> bool {
        self.len >= 4
    }

    fn record(&mut self, wait_ns: u64) {
        self.samples_ns[usize::from(self.next)] = wait_ns;
        self.next = (self.next + 1) % WAIT_HISTORY as u8;
        self.len = self.len.saturating_add(1).min(WAIT_HISTORY as u8);
    }

    /// Returns `(wake_at, spin_until)` for the next round in this bucket.
    /// Sleeping until `wake_at` and spinning through `spin_until` catches the
    /// GPU's `ring_flag` release store in sub-microsecond latency while keeping
    /// CPU usage near zero during the preceding device work.
    ///
    /// `wake_at` is anchored to the lower quartile rather than the minimum so a
    /// single anomalously fast publication cannot pin `wake_at` near zero for
    /// the whole rolling history. With a minimum, the missed spin window then
    /// falls through to 10 us fallback sleeps for the next 16 rounds, turning a
    /// healthy bucket into a 100 kHz timer wakeup source. Once four samples are
    /// recorded the quartile ignores the lowest one; the full min-to-max spread
    /// still widens `spin_until` to catch the observed tail.
    fn spin_window(&self) -> Option<(Duration, Duration)> {
        let len = usize::from(self.len);
        if len == 0 {
            return None;
        }
        let mut sorted = self.samples_ns;
        sorted[..len].sort_unstable();
        let typical_ns = sorted[len / 4];
        let min_ns = sorted[0];
        let max_ns = sorted[len - 1];
        let typical = Duration::from_nanos(typical_ns);
        let spread = Duration::from_nanos(max_ns.saturating_sub(min_ns));
        let lead = if self.established() {
            (spread / 2).clamp(MIN_SPIN_LEAD, MAX_SPIN_LEAD)
        } else {
            MAX_SPIN_LEAD
        };
        let wake_at = typical.saturating_sub(lead);
        let spin_len = (spread + MIN_PREDICTED_SPIN).clamp(MIN_PREDICTED_SPIN, MAX_PREDICTED_SPIN);
        Some((wake_at, wake_at.saturating_add(spin_len)))
    }
}

/// Worker-local rolling lower-quartile predictor of device-to-host ring
/// publication time, keyed by log2 bucket of `job.rows` (separating C=1 decode,
/// C=32 decode, and prefill chunks).
#[derive(Default)]
pub(super) struct WaitPredictor {
    buckets: [WaitBucket; WAIT_BUCKETS],
}

impl WaitPredictor {
    #[inline]
    fn bucket(rows: usize) -> usize {
        let bits = usize::BITS - rows.max(1).leading_zeros();
        (bits - 1).min((WAIT_BUCKETS - 1) as u32) as usize
    }

    pub(super) fn spin_window(&self, rows: usize) -> Option<(Duration, Duration)> {
        self.buckets[Self::bucket(rows)].spin_window()
    }

    /// Snapshot one schedule per job, not per flag poll. A lone slow
    /// observation must not suppress the next job's immediate-publication probe.
    pub(super) fn poll_schedule(
        &self,
        rows: usize,
    ) -> impl Fn(Duration) -> Option<Duration> + use<> {
        let predicted = self.spin_window(rows);
        let skip_initial = self.buckets[Self::bucket(rows)].established()
            && predicted.is_some_and(|(wake, _)| wake > INITIAL_SPIN);
        move |elapsed| {
            if !skip_initial && elapsed < INITIAL_SPIN {
                return None;
            }
            ring_poll_sleep(elapsed, predicted)
        }
    }

    pub(super) fn record(&mut self, rows: usize, wait_ns: u64) {
        self.buckets[Self::bucket(rows)].record(wait_ns);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wait_predictor_single_fast_sample_does_not_pin_wake_at_to_zero() {
        let mut bucket = WaitBucket::default();
        // One fast publication followed by the steady 500 us service time:
        // the old rolling minimum kept wake_at at zero (10 us - 120 us) for
        // all 16 rounds, so every round slept through the spin window in
        // 10 us steps. The lower quartile must ignore that one outlier while
        // the min-to-max spread still extends spin_until past the tail.
        bucket.record(10_000);
        for _ in 0..(WAIT_HISTORY - 1) {
            bucket.record(500_000);
        }
        let (wake_at, spin_until) = bucket.spin_window().expect("history is populated");
        assert!(
            wake_at >= Duration::from_micros(250),
            "a single fast sample pinned wake_at to {wake_at:?}"
        );
        assert_eq!(
            wake_at,
            Duration::from_micros(380),
            "wake_at must follow the 500 us quartile minus SPIN_LEAD"
        );
        assert!(
            spin_until >= Duration::from_micros(600),
            "the observed spread must still cover the 500 us tail: {spin_until:?}"
        );

        // Once four samples exist, one fast outlier is always ignored; with
        // fewer samples the history has no quartile and falls back to the
        // minimum, matching the previous cold-start behavior.
        let mut four = WaitBucket::default();
        four.record(10_000);
        for _ in 0..3 {
            four.record(500_000);
        }
        let (wake_four, _) = four.spin_window().expect("four samples");
        assert_eq!(wake_four, Duration::from_micros(380));
    }

    #[test]
    fn wait_predictor_tightens_spin_lead_for_stable_publication_cadence() {
        let mut bucket = WaitBucket::default();
        for _ in 0..WAIT_HISTORY {
            bucket.record(500_000);
        }
        let (wake_at, spin_until) = bucket.spin_window().expect("history is populated");
        assert_eq!(
            wake_at,
            Duration::from_micros(460),
            "a stable 500 us bucket only needs the 40 us minimum lead"
        );
        assert_eq!(spin_until, Duration::from_micros(710));

        // A wide distribution still keeps the full 120 us lead so the fast
        // tail is not slept through.
        let mut wide = WaitBucket::default();
        for ns in [350_000u64, 500_000, 650_000] {
            let count = if ns == 500_000 { 8 } else { 4 };
            for _ in 0..count {
                wide.record(ns);
            }
        }
        let (wide_wake, _) = wide.spin_window().expect("wide history");
        assert_eq!(
            wide_wake,
            Duration::from_micros(380),
            "wide spread keeps the 120 us lead over the 500 us lower quartile"
        );
    }

    #[test]
    fn wait_predictor_separates_wide_decode_and_prefill_row_buckets() {
        assert_eq!(WaitPredictor::bucket(0), 0);
        assert_eq!(WaitPredictor::bucket(1), 0);
        assert_eq!(WaitPredictor::bucket(2), 1);
        assert_eq!(WaitPredictor::bucket(32), 5);
        // Distinct buckets for 1024-row, 32768-row (decode1024 x 32h),
        // 131072-row (prefill4096 x 32h), and 524288-row (cp4_prefill16384 x 32h).
        let b_1k = WaitPredictor::bucket(1_024);
        let b_32k = WaitPredictor::bucket(32_768);
        let b_128k = WaitPredictor::bucket(131_072);
        let b_512k = WaitPredictor::bucket(524_288);
        assert_eq!((b_1k, b_32k, b_128k, b_512k), (10, 15, 17, 19));

        let mut pred = WaitPredictor::default();
        pred.record(32_768, 2_000_000); // 2 ms decode1024
        pred.record(524_288, 400_000_000); // 400 ms prefill16384
        let (dec_wake, _) = pred.spin_window(32_768).unwrap();
        let (pref_wake, _) = pred.spin_window(524_288).unwrap();
        assert!(
            dec_wake < Duration::from_millis(5),
            "decode bucket must not be polluted by prefill wait: {dec_wake:?}"
        );
        assert!(
            pref_wake > Duration::from_millis(300),
            "prefill bucket must not be polluted by decode wait: {pref_wake:?}"
        );
    }

    #[test]
    fn only_established_long_waits_skip_the_initial_probe() {
        let us = Duration::from_micros;
        let mut pred = WaitPredictor::default();
        assert_eq!(pred.poll_schedule(24)(us(20)), None);
        for _ in 0..3 {
            pred.record(24, 1_440_000);
            let poll = pred.poll_schedule(24);
            assert_eq!(poll(us(20)), None);
            assert_eq!(poll(INITIAL_SPIN), Some(MAX_SLEEP_CHUNK));
        }
        pred.record(24, 1_440_000);
        let poll = pred.poll_schedule(24);
        assert_eq!(poll(Duration::ZERO), Some(MAX_SLEEP_CHUNK));
        assert_eq!(poll(us(1_320)), Some(us(80)));
        assert_eq!(poll(us(1_385)), Some(MIN_SLEEP_THRESHOLD));
        assert_eq!(poll(us(1_386)), None);
        assert_eq!(poll(us(1_400)), None);
        assert_eq!(poll(us(1_650)), Some(FALLBACK_SLEEP));
        // At 72 us the cold lead (120 us) pins wake_at=0 so spin_until is
        // MIN_PREDICTED_SPIN (250 us). The fourth observation tightens lead to
        // 40 us, moving wake_at to exactly INITIAL_SPIN (32 us, so the initial
        // probe is still kept) and extending spin_until to 282 us.
        for _ in 0..3 {
            pred.record(768, 72_000);
            let short = pred.poll_schedule(768);
            assert_eq!(short(Duration::ZERO), None);
            assert_eq!(short(us(249)), None);
            assert_eq!(short(us(250)), Some(FALLBACK_SLEEP));
        }
        pred.record(768, 72_000);
        let short = pred.poll_schedule(768);
        assert_eq!(short(Duration::ZERO), None);
        assert_eq!(short(us(32)), None);
        assert_eq!(short(us(250)), None);
        assert_eq!(short(us(281)), None);
        assert_eq!(short(us(282)), Some(FALLBACK_SLEEP));
    }

    #[test]
    fn missed_ring_window_backs_off_without_sleeping_through_prediction() {
        let us = Duration::from_micros;
        let window = Some((us(1_400), us(2_000)));
        assert_eq!(ring_poll_sleep(us(20), window), Some(MAX_SLEEP_CHUNK));
        assert_eq!(ring_poll_sleep(us(100), window), Some(MAX_SLEEP_CHUNK));
        assert_eq!(ring_poll_sleep(us(1_300), window), Some(us(100)));
        assert_eq!(ring_poll_sleep(us(1_399), window), None);
        assert_eq!(ring_poll_sleep(us(1_999), window), None);
        assert_eq!(ring_poll_sleep(us(2_000), window), Some(FALLBACK_SLEEP));
        assert_eq!(ring_poll_sleep(us(9_000), None), Some(FALLBACK_SLEEP));
        assert_eq!(ring_poll_sleep(us(10_000), None), Some(LONG_FALLBACK_SLEEP));
        assert_eq!(
            ring_poll_sleep(us(12_100), Some((us(12_000), us(12_250)))),
            None
        );

        // Replay an 8 ms outlier without scheduler jitter or wall-clock sleeps.
        let mut elapsed = us(2_000);
        let mut polls = 0;
        while elapsed < us(10_000) {
            let delay = ring_poll_sleep(elapsed, window).unwrap();
            assert!((FALLBACK_SLEEP..=LONG_FALLBACK_SLEEP).contains(&delay));
            elapsed += delay;
            polls += 1;
        }
        // Fixed 10 us polling would require 800 timer requests.
        assert!(polls <= 200, "too many post-window sleeps: {polls}");
    }
}
