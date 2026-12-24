//! `ModelDefaults`, the `/metrics` histograms and their Prometheus/JSON renderers; moved out of `serve.rs` unchanged (wave 0).
use super::*;
#[cfg(test)]
use std::fmt::Write as _;

/// Replay the sampling instants without replacing the metrics calculations.
/// Scope it to the rank thread: other ranks and other tests keep their clocks.
#[cfg(test)]
pub(crate) mod sample_clock {
    use std::cell::Cell;
    use std::time::{Duration, Instant};

    thread_local! {
        static NEXT: Cell<Option<(Instant, Duration)>> = const { Cell::new(None) };
    }

    pub(crate) fn install(first: Instant, step: Duration) -> impl Drop {
        struct Restore {
            previous: Option<(Instant, Duration)>,
            // A thread-local clock must be restored on the thread that set it.
            _thread: std::marker::PhantomData<std::rc::Rc<()>>,
        }
        impl Drop for Restore {
            fn drop(&mut self) {
                NEXT.set(self.previous);
            }
        }
        Restore {
            previous: NEXT.replace(Some((first, step))),
            _thread: std::marker::PhantomData,
        }
    }

    pub(crate) fn stamp(real: Instant) -> Instant {
        let Some((next, step)) = NEXT.get() else {
            return real;
        };
        NEXT.set(Some((next + step, step)));
        next
    }
}

/// The generation parameters the model's own packaging ships.
///
/// Every lab publishes `generation_config.json` with the settings its model was tuned
/// for (Qwen 0.6-0.7/top_p 0.95/top_k 20, Gemma 4 temperature 1.0/top_k 64). Those are
/// the defaults a server should start from - not a number this repo invented - and a
/// request overrides them field by field.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct ModelDefaults {
    /// The package's own `DefaultSamplingParameters`, when it declares one.
    /// This is the authority the official runtime uses:
    /// `ranges` are honoured and an absent range pins that parameter.
    pub(crate) declared: Option<ember_core::manifest::Sampling>,
    /// `generation_config.json` values, used only when the package declares no
    /// sampling block. The official runtime has no such fallback.
    pub(crate) temperature: Option<f32>,
    pub(crate) top_p: Option<f32>,
    pub(crate) top_k: Option<i32>,
    pub(crate) min_p: Option<f32>,
    pub(crate) repeat_penalty: Option<f32>,
    pub(crate) presence_penalty: Option<f32>,
    pub(crate) frequency_penalty: Option<f32>,
    pub(crate) seed: Option<u64>,
}

impl ModelDefaults {
    /// The policy one request resolves against. A declared package record gets
    /// the official clamp-or-pin rule; the generation-config/CLI fallback keeps
    /// the client's value instead of pinning it to a default Ember invented.
    pub(crate) fn policy(&self, defaults: &Defaults) -> ember_core::SamplingPolicy {
        if let Some(declared) = self.declared {
            return ember_core::SamplingPolicy::package(declared);
        }
        ember_core::SamplingPolicy::fallback(ember_core::manifest::Sampling {
            seed: self.seed.unwrap_or(0),
            temperature: self.temperature.unwrap_or(defaults.temperature),
            top_p: self.top_p.unwrap_or(defaults.top_p),
            top_k: self.top_k.unwrap_or(defaults.top_k),
            min_p: self.min_p.unwrap_or(0.0),
            repeat_penalty: self.repeat_penalty.unwrap_or(1.0),
            presence_penalty: self.presence_penalty.unwrap_or(0.0),
            frequency_penalty: self.frequency_penalty.unwrap_or(0.0),
            ranges: ember_core::SamplingRanges::default(),
        })
    }
}

/// The sampling settings the *package* carries, else `generation_config.json` beside it.
///
/// The manifest's facts block is the authority: the packer writes the checkpoint's own
/// `generation_config.json` into it (temperature, top_p, top_k, min_p, repeat, seed), and
/// `ember inspect` prints it, so "the model's config reached the package" is checkable
/// from outside instead of being assumed. The sidecar stays as a fallback for packages
/// packed before that existed.
///
/// The package record now includes the official `DefaultSamplingParameters.ranges`.
/// `declared: Some` means the official resolution applies, including the pinning of
/// a parameter whose range the package omitted.
pub(crate) fn read_model_defaults(package: &Path) -> Result<ModelDefaults> {
    // Payload-2 packages are opened once and cached by the staging module; a
    // second `Package::open` would materialize the payload image again.
    if let Some(p) = crate::contract_stage::payload2(package) {
        if let Some(sm) = p.facts().info.sampling {
            sm.ranges.validate(&sm).map_err(|error| {
                anyhow::anyhow!("package sampling defaults are invalid: {error}")
            })?;
            return Ok(ModelDefaults {
                declared: Some(sm),
                ..ModelDefaults::default()
            });
        }
    } else if let Ok(pkg) = ember_core::Package::open(package) {
        if let Ok(meta) = pkg.metadata_of(&pkg.manifest_raw) {
            if let Ok(facts) = meta.facts() {
                if let Some(sm) = facts.info.sampling {
                    sm.ranges.validate(&sm).map_err(|error| {
                        anyhow::anyhow!("package sampling defaults are invalid: {error}")
                    })?;
                    return Ok(ModelDefaults {
                        declared: Some(sm),
                        ..ModelDefaults::default()
                    });
                }
            }
        }
    }
    let Some(path) = package.parent().map(|d| d.join("generation_config.json")) else {
        return Ok(ModelDefaults::default());
    };
    let Ok(text) = std::fs::read_to_string(&path) else {
        return Ok(ModelDefaults::default());
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else {
        return Ok(ModelDefaults::default());
    };
    Ok(ModelDefaults {
        temperature: v
            .get("temperature")
            .and_then(|x| x.as_f64())
            .map(|x| x as f32),
        top_p: v.get("top_p").and_then(|x| x.as_f64()).map(|x| x as f32),
        top_k: v
            .get("top_k")
            .and_then(|x| x.as_i64())
            .map(|k| k.clamp(i64::from(-1), i64::from(i32::MAX)) as i32),
        min_p: v.get("min_p").and_then(|x| x.as_f64()).map(|x| x as f32),
        repeat_penalty: v
            .get("repetition_penalty")
            .and_then(|x| x.as_f64())
            .map(|x| x as f32),
        presence_penalty: v
            .get("presence_penalty")
            .and_then(|x| x.as_f64())
            .map(|x| x as f32),
        frequency_penalty: v
            .get("frequency_penalty")
            .and_then(|x| x.as_f64())
            .map(|x| x as f32),
        seed: v.get("seed").and_then(|x| x.as_u64()),
        ..ModelDefaults::default()
    })
}

/// Bucket bounds for `ember_time_to_first_token_seconds`: admission to the
/// first published token. A cold prefill on the 27B packages lands in the
/// seconds, a warm C32 cohort in the tens of milliseconds.
///
/// This is the **lane's** TTFT. The client-visible first-token wait also
/// includes the time the request queued before admission, which is
/// `ember_request_queue_wait_seconds`; the C8 join-serialization shape (#456
/// c23189) is a 45 ms lane TTFT under a 0.05/3.3/6.6/... s client wait, so the
/// two series are read together.
pub(crate) const TTFT_BUCKETS: [f64; 12] = [
    0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0,
];
/// Bucket bounds for `ember_inter_token_seconds`: the gap between two
/// consecutive published tokens. One decode step is ~2 ms on the widest
/// dense graph and ~25 ms on the narrowest; a speculative round can publish
/// several tokens at one instant, so the low buckets stay populated.
pub(crate) const ITL_BUCKETS: [f64; 11] = [
    0.002, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28, 2.56,
];

/// Bucket bounds for `ember_decode_lanes`: the widths a replay actually runs.
/// A wave's cover splits into at most one group per declared width, so these
/// are the cohort sizes the reports compare, not a log scale. Observed by a
/// dense decode step and by every speculative round, so the series is the
/// lanes-per-round distribution on either arm.
pub(crate) const DECODE_LANE_BUCKETS: [f64; 6] = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0];
/// Bucket bounds for `ember_round_tokens`: tokens one decode round committed.
/// A width-one round commits the guaranteed target token; a packed round on
/// the captured P capacity commits up to `max_verification_tokens`. Zero is a
/// round that launched and committed nothing (idle mask or a device
/// suppression) and gets its own bucket so a failed round is visible.
pub(crate) const ROUND_TOKEN_BUCKETS: [f64; 11] =
    [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 32.0];
/// Bucket bounds for `ember_step_prefill_turns`. A steady continuous boundary
/// prices the launches its stall budget buys: none, one per joiner, or a
/// joiner's next rung and up to `PREFILL_AHEAD_RUNGS` after it; a drained wave
/// runs a whole ladder per lane.
pub(crate) const STEP_PREFILL_TURN_BUCKETS: [f64; 6] = [0.0, 1.0, 2.0, 4.0, 8.0, 16.0];
/// Bucket bounds for `ember_step_stall_us`. A warm boundary plans in tens of
/// microseconds; a cold admission (tokenize, lease, stage) reaches hundreds of
/// milliseconds.
pub(crate) const STEP_STALL_BUCKETS_US: [f64; 9] = [
    250.0, 500.0, 1_000.0, 2_500.0, 5_000.0, 10_000.0, 25_000.0, 100_000.0, 250_000.0,
];

/// Bucket bounds for `ember_request_queue_wait_seconds`: arrival to admission.
/// A wave boot queues from one batching window (sub-millisecond) to a whole
/// preceding wave (seconds); the 9.7 s `/metrics` scrape that started this
/// record queued for 20 s, so the tail deliberately runs past a wave.
///
/// The 2.5/10/30 bounds exist for the C8 join-serialization shape (#456
/// c23189): eight lanes admitted one request apart wait 0.05, 3.3, 6.6, ...,
/// 23.4 s. Without them five of those eight collapse into one (5, 20] bucket
/// and the last lands only in `+Inf`, so the 3.36 s spacing that explains the
/// burst is unreadable from a scrape.
pub(crate) const QUEUE_WAIT_BUCKETS: [f64; 13] = [
    0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 30.0,
];
/// Bucket bounds for `ember_request_prefill_seconds`: one request's whole
/// prefill ladder. A warm 1k-token suffix is milliseconds; a cold 33.8k prompt
/// is seconds.
pub(crate) const REQUEST_PREFILL_BUCKETS: [f64; 10] =
    [0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 5.0];
/// Bucket bounds for the two per-request throughput histograms. A dense step
/// at width 32 on DSV41 publishes ~500 tokens/s per lane; a cold prefill on a
/// wide chunk reaches five figures.
pub(crate) const REQUEST_TOKENS_PER_SECOND_BUCKETS: [f64; 11] = [
    10.0, 25.0, 50.0, 100.0, 200.0, 400.0, 800.0, 1_600.0, 3_200.0, 8_000.0, 20_000.0,
];
/// Bucket bounds for `ember_request_cached_tokens`: prompt tokens restored from
/// the session cache, one observation per request. Zero is a miss; the tail is
/// a whole 164k window.
pub(crate) const REQUEST_CACHED_TOKEN_BUCKETS: [f64; 10] = [
    0.0, 64.0, 256.0, 1_024.0, 4_096.0, 8_192.0, 16_384.0, 32_768.0, 65_536.0, 131_072.0,
];
/// Bucket bounds for `ember_request_duration_seconds`: arrival to the last
/// published token (`queue + TTFT + decode`). A warm one-token turn is
/// milliseconds; a cold 33k prefill plus a long decode is minutes.
pub(crate) const REQUEST_DURATION_BUCKETS: [f64; 14] = [
    0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0,
];
/// Bucket bounds for `ember_request_prompt_tokens`: one request's admitted
/// prompt, capped at the package's 1M-token window.
pub(crate) const REQUEST_PROMPT_TOKEN_BUCKETS: [f64; 17] = [
    16.0,
    32.0,
    64.0,
    128.0,
    256.0,
    512.0,
    1_024.0,
    2_048.0,
    4_096.0,
    8_192.0,
    16_384.0,
    32_768.0,
    65_536.0,
    131_072.0,
    262_144.0,
    524_288.0,
    1_048_576.0,
];
/// Bucket bounds for `ember_request_completion_tokens`: one request's
/// published output. The 1M cap keeps a pathological `ignore_eos` turn
/// readable in the same scale as the prompt.
pub(crate) const REQUEST_COMPLETION_TOKEN_BUCKETS: [f64; 17] = [
    16.0,
    32.0,
    64.0,
    128.0,
    256.0,
    512.0,
    1_024.0,
    2_048.0,
    4_096.0,
    8_192.0,
    16_384.0,
    32_768.0,
    65_536.0,
    131_072.0,
    262_144.0,
    524_288.0,
    1_048_576.0,
];
/// Bucket bounds for `ember_request_cached_share`: the fraction of the prompt
/// restored from the session cache. Zero is a miss; 1.0 is a full hit.
pub(crate) const REQUEST_CACHED_SHARE_BUCKETS: [f64; 9] =
    [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0];
/// Bucket bounds for `ember_request_max_tokens`: the output budget the client
/// requested. The small end is deliberately non-logarithmic: the fleet asks
/// whether any request asked for 10-16 tokens, and `le="16"` minus `le="9"`
/// is exactly that band. A request with no `max_tokens` is not observed, so
/// the histogram counts exactly the turns that named a budget.
pub(crate) const REQUEST_MAX_TOKENS_BUCKETS: [f64; 16] = [
    1.0, 2.0, 4.0, 8.0, 9.0, 10.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1_024.0, 4_096.0,
    16_384.0, 65_536.0,
];

/// Bucket bounds for `ember_step_device_seconds`: one decode step or
/// speculative round's graph execution, launch-gate wait excluded. A 1-lane
/// Narrow step lands near 4-12 ms; high-concurrency Wide DP4-EP4 decode and
/// split-verify steps reach 32-256 ms.
pub(crate) const STEP_DEVICE_BUCKETS: [f64; 14] = [
    0.0005, 0.001, 0.002, 0.003, 0.004, 0.006, 0.008, 0.010, 0.012, 0.016, 0.032, 0.064, 0.128,
    0.256,
];
/// Bucket bounds for `ember_step_idle_seconds`: the gap between the previous
/// step's completion and this step's launch event in which no graph executed.
/// With the lookahead prefetch on this is a graph-boundary gap (async staging
/// copies may run in it); without it, it is the host's staging and readback.
/// Zero is meaningful and gets its own bucket.
pub(crate) const STEP_IDLE_BUCKETS: [f64; 14] = [
    0.0, 0.00001, 0.00005, 0.0001, 0.00025, 0.0005, 0.001, 0.002, 0.004, 0.008, 0.016, 0.032,
    0.064, 0.128,
];
/// Bucket bounds for `ember_step_collective_wait_seconds`: host seconds one
/// step's launch waited at the world launch gate for its peers. A single-rank
/// boot installs no gate, so its samples sit in the zero bucket (the host
/// clock around the no-op call); a rank skew of a few hundred microseconds to
/// tens of milliseconds under heavy DP-EP load is the interesting band.
pub(crate) const STEP_COLLECTIVE_WAIT_BUCKETS: [f64; 13] = [
    0.0, 0.000005, 0.00001, 0.00005, 0.0001, 0.00025, 0.0005, 0.001, 0.002, 0.004, 0.008, 0.016,
    0.064,
];

/// Pre-formatted `le` bucket label strings matching `f64::Display` of each
/// corresponding bucket-bound array byte-for-byte, avoiding ~225 dynamic
/// float-to-decimal formats per Prometheus `/metrics` scrape.
const TTFT_BUCKET_LABELS: [&str; 12] = [
    "0.01", "0.025", "0.05", "0.1", "0.25", "0.5", "1", "2.5", "5", "10", "30", "60",
];
const ITL_BUCKET_LABELS: [&str; 11] = [
    "0.002", "0.005", "0.01", "0.02", "0.04", "0.08", "0.16", "0.32", "0.64", "1.28", "2.56",
];
const DECODE_LANE_BUCKET_LABELS: [&str; 6] = ["1", "2", "4", "8", "16", "32"];
const ROUND_TOKEN_BUCKET_LABELS: [&str; 11] =
    ["0", "1", "2", "3", "4", "6", "8", "10", "12", "16", "32"];
const STEP_PREFILL_TURN_BUCKET_LABELS: [&str; 6] = ["0", "1", "2", "4", "8", "16"];
const STEP_STALL_BUCKET_LABELS_US: [&str; 9] = [
    "250", "500", "1000", "2500", "5000", "10000", "25000", "100000", "250000",
];
const QUEUE_WAIT_BUCKET_LABELS: [&str; 13] = [
    "0.0005", "0.001", "0.005", "0.01", "0.05", "0.1", "0.5", "1", "2.5", "5", "10", "20", "30",
];
const REQUEST_PREFILL_BUCKET_LABELS: [&str; 10] = [
    "0.001", "0.005", "0.01", "0.025", "0.05", "0.1", "0.25", "0.5", "1", "5",
];
const REQUEST_TOKENS_PER_SECOND_BUCKET_LABELS: [&str; 11] = [
    "10", "25", "50", "100", "200", "400", "800", "1600", "3200", "8000", "20000",
];
const REQUEST_CACHED_TOKEN_BUCKET_LABELS: [&str; 10] = [
    "0", "64", "256", "1024", "4096", "8192", "16384", "32768", "65536", "131072",
];
const REQUEST_DURATION_BUCKET_LABELS: [&str; 14] = [
    "0.01", "0.025", "0.05", "0.1", "0.25", "0.5", "1", "2.5", "5", "10", "30", "60", "120", "300",
];
const REQUEST_PROMPT_TOKEN_BUCKET_LABELS: [&str; 17] = [
    "16", "32", "64", "128", "256", "512", "1024", "2048", "4096", "8192", "16384", "32768",
    "65536", "131072", "262144", "524288", "1048576",
];
const REQUEST_COMPLETION_TOKEN_BUCKET_LABELS: [&str; 17] = REQUEST_PROMPT_TOKEN_BUCKET_LABELS;
const REQUEST_CACHED_SHARE_BUCKET_LABELS: [&str; 9] = [
    "0", "0.1", "0.25", "0.5", "0.75", "0.9", "0.95", "0.99", "1",
];
const REQUEST_MAX_TOKENS_BUCKET_LABELS: [&str; 16] = [
    "1", "2", "4", "8", "9", "10", "16", "32", "64", "128", "256", "512", "1024", "4096", "16384",
    "65536",
];
const STEP_DEVICE_BUCKET_LABELS: [&str; 14] = [
    "0.0005", "0.001", "0.002", "0.003", "0.004", "0.006", "0.008", "0.01", "0.012", "0.016",
    "0.032", "0.064", "0.128", "0.256",
];
const STEP_IDLE_BUCKET_LABELS: [&str; 14] = [
    "0", "0.00001", "0.00005", "0.0001", "0.00025", "0.0005", "0.001", "0.002", "0.004", "0.008",
    "0.016", "0.032", "0.064", "0.128",
];
const STEP_COLLECTIVE_WAIT_BUCKET_LABELS: [&str; 13] = [
    "0", "0.000005", "0.00001", "0.00005", "0.0001", "0.00025", "0.0005", "0.001", "0.002",
    "0.004", "0.008", "0.016", "0.064",
];

/// A fixed-bucket Prometheus histogram. Counts are cumulative (`le`), the sum
/// is in seconds, and `+Inf` is the observation count, so a harness can
/// compute a mean or a quantile without a second series.
#[derive(Debug, Clone)]
pub(crate) struct Histogram<const N: usize> {
    pub(crate) buckets: [u64; N],
    pub(crate) count: u64,
    pub(crate) sum: f64,
}

impl<const N: usize> Default for Histogram<N> {
    fn default() -> Self {
        Self {
            buckets: [0; N],
            count: 0,
            sum: 0.0,
        }
    }
}

impl<const N: usize> Histogram<N> {
    pub(crate) fn observe(&mut self, value: f64, bounds: &[f64; N]) {
        self.count += 1;
        self.sum += value;
        for (slot, bound) in self.buckets.iter_mut().zip(bounds) {
            if value <= *bound {
                *slot += 1;
            }
        }
    }

    /// Fold another histogram of the same shape into this one.
    ///
    /// Every field is additive by construction (per-bucket counts, the count and
    /// the sum), so samples taken while the owning [`Metrics`] was moved out of
    /// `Serving` can be merged back without losing or double-counting one.
    pub(crate) fn absorb(&mut self, other: &Self) {
        for (slot, add) in self.buckets.iter_mut().zip(other.buckets) {
            *slot = slot.saturating_add(add);
        }
        self.count = self.count.saturating_add(other.count);
        self.sum += other.sum;
    }
}

/// One accepted token's share of the request counters: the four
/// `ember_token_*` series in `/metrics`. The key it is stored under is the
/// token's public name, so a scrape can name a host without learning its
/// credential.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TokenUsage {
    pub(crate) requests: u64,
    pub(crate) prompt_tokens: u64,
    pub(crate) completion_tokens: u64,
    pub(crate) cached_tokens: u64,
}

/// Lazily boxed in-memory digest so `Metrics::default()` (invoked by
/// `std::mem::take(&mut self.metrics)` on every dense decode step) stays
/// small (~2.5 KiB) instead of zeroing the ~29 KiB 60-minute histogram ring
/// and calling `Instant::now()` per step.
#[derive(Debug, Default, Clone)]
pub(crate) struct LazyDigest(Option<Box<crate::serve::digest::Digest>>);

impl LazyDigest {
    #[inline]
    fn get_or_init_mut(&mut self) -> &mut crate::serve::digest::Digest {
        self.0
            .get_or_insert_with(|| Box::new(crate::serve::digest::Digest::default()))
    }

    #[cfg(test)]
    pub(super) fn freeze_clock(&mut self) {
        self.get_or_init_mut().fixed_now = Some(std::time::Instant::now());
    }

    pub(crate) fn set_boot(&mut self, boot: crate::serve::DigestBoot) {
        self.get_or_init_mut().set_boot(boot);
    }

    pub(crate) fn observe(
        &mut self,
        record: &crate::serve_log::RequestRecord<'_>,
        now: std::time::Instant,
    ) {
        self.get_or_init_mut().observe(record, now);
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn render_json(&self, now: std::time::Instant) -> serde_json::Value {
        match self.0.as_deref() {
            Some(digest) => digest.render_json(now),
            None => crate::serve::digest::Digest::default().render_json(now),
        }
    }

    pub(crate) fn render_json_string(&self, now: std::time::Instant) -> String {
        match self.0.as_deref() {
            Some(digest) => digest.render_json_string(now),
            None => crate::serve::digest::Digest::default().render_json_string(now),
        }
    }
}

/// Counters and last-request timings, exposed at /metrics in Prometheus text form.
#[derive(Debug, Default, Clone)]
pub(crate) struct Metrics {
    pub(crate) requests: u64,
    /// Requests a generation route is serving right now, including a stream
    /// whose client has left but whose leases have not been dropped yet. Shared
    /// through an `Arc` so a guard can lower it on every error path without
    /// borrowing the rest of `Serving`. It must read zero when the server is
    /// idle; a non-zero value after the last reply is a leaked request.
    pub(crate) active_requests: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// Generation lanes currently in the decode phase (at least one output
    /// token generated/published). Shared via `Arc` with [`ActiveRequests`] so
    /// every exit path lowers it without leaks.
    pub(crate) active_decode_lanes: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// Admitted generation lanes still waiting for or executing prefill before
    /// entering decode. Added to `ember_admission_queue_depth` when rendering
    /// `ember_queued_prefill_lanes`.
    pub(crate) active_prefill_lanes: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// Fail-fast prefix-guard `409` refusals (#2657).
    pub(crate) prefix_guard_rejects: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// Boot-catalogue graphs quarantined for unmapped reservation arguments
    /// (#2662).
    pub(crate) quarantined_unmapped_graphs: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// Active pinned continuation anchors (#2658 gauge).
    pub(crate) anchors_active: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// Prompt tokens avoided by `/v1/continuations` delta expansions (#2658).
    pub(crate) continuations_delta_tokens_saved: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// Live continuation records stored in `ContinuationStore` (gauge).
    pub(crate) continuations_stored_count: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// Live deduplicated CoW bytes charged in `ContinuationStore` (gauge).
    pub(crate) continuations_stored_bytes: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// Unpinned continuation records evicted by CRUD-ordered LRU (counter).
    pub(crate) continuations_evictions: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// Continuation creates/appends refused with HTTP 400 due to pinned
    /// capacity or byte-budget exhaustion (counter).
    pub(crate) continuations_budget_rejects: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// The opt-in per-request JSONL log (`--request-log`). `None` on the
    /// default boot, where [`finish_request`] only writes the counters and the
    /// `[ request ]` line.
    pub(crate) request_log: Option<std::sync::Arc<crate::dogfood::RequestLog>>,
    /// Local generation journal. Only the serving leader writes client records.
    pub(crate) journal: Option<std::sync::Arc<super::journal::Journal>>,
    /// Streamed replies whose client disconnected before the tail. Decoding is
    /// stopped and the request's leases are released; the completion is bounded
    /// by the tokens already produced (`docs/94`).
    pub(crate) offline_completions: u64,
    /// Malformed reads detected by the poll front and answered by its rejection
    /// pool; shared with the front so `ember_errors_total` counts them without
    /// a global.
    pub(crate) malformed_reads: std::sync::Arc<std::sync::atomic::AtomicU64>,
    pub(crate) prompt_tokens: u64,
    pub(crate) completion_tokens: u64,
    pub(crate) cached_tokens: u64,
    /// Session-cache admission decisions. Hit tokens are the length of the
    /// restored prefix; miss tokens are the suffix this request still prefills.
    pub(crate) session_admission_hits: u64,
    pub(crate) session_admission_misses: u64,
    pub(crate) session_hit_tokens: u64,
    pub(crate) session_miss_tokens: u64,
    /// Prompt tokens that were still prefilled after a session hit. The
    /// admission computes it from the restored length; it is the work the
    /// resident entry saved.
    pub(crate) session_suffix_tokens: u64,
    pub(crate) session_index_builds: u64,
    /// Grow-in-place outcomes: a continuation that adopted its suffix and
    /// answer pages, the tokens and pages it added, and refusals that fell
    /// back to the old span.
    pub(crate) session_extensions: u64,
    pub(crate) session_extension_tokens: u64,
    pub(crate) session_extension_pages: u64,
    pub(crate) session_extension_refusals: u64,
    /// Restoring hits admitted on their entry's own snapshot row instead of
    /// reserving a second ring row (`Serving::hit_reuses_entry_row`). The ring
    /// has 32 rows on DSV41, so a lane that reserves one for every hit leaves
    /// `32 - live_lanes` rows for resident sessions; at the replay's 31
    /// sessions and 4-9-lane waves that reclaims entries the next turn needs.
    pub(crate) session_row_reuses: u64,
    /// Entries invalidated because a reused row was left at an endpoint the
    /// request did not commit (its extension was refused). A miss that would
    /// have been a stale restore instead.
    pub(crate) session_row_reuse_invalidations: u64,
    /// Hits admitted while a previous request still pin the same entry: the
    /// request reads the prefix beside the earlier suffix instead of taking a
    /// full-prefill miss on `in_use`.
    pub(crate) session_shared_reads: u64,
    /// Restore hits whose completion row was refused (a `StateTransferFault` or
    /// a status-3 device refusal). Each one costs the full prefill it was
    /// admitted to avoid, so a false refusal must be visible: this counter moves
    /// once per refused restore, and the refusal also logs a `[  warn  ]`
    /// Prefix line.
    pub(crate) prefix_refused_restores: u64,
    /// `DELETE /v1/sessions/{id}` calls that reclaimed at least one checkpoint.
    pub(crate) session_delete_released: u64,
    /// Resident prefix checkpoints reclaimed by `DELETE /v1/sessions/{id}`.
    pub(crate) session_delete_entries: u64,
    /// Whole KV pages freed by `DELETE /v1/sessions/{id}`.
    pub(crate) session_delete_pages_freed: u64,
    /// Snapshot checkpoints a refused state-transfer row suppressed. On a
    /// world every rank drops the boundary so no rank stores the entry; each
    /// rank counts the checkpoint it did not publish, and the refusal logs a
    /// `[  warn  ]` Prefix line naming this total.
    pub(crate) prefix_refused_snapshots: u64,
    /// Text MTP prefill ladders staged: fresh, restored or full hit. A ladder
    /// a refused restore re-stages counts again.
    pub(crate) mtp_prefill_ladders: u64,
    /// Of those, the ladders whose store snapshot is not the prompt end, so a
    /// separate prefill rung after the snapshot samples the first token (the
    /// split's closing rung). Exact-continue turns with render evidence
    /// snapshot at the prompt end and take none (docs/1032).
    pub(crate) mtp_prefill_closing_rungs: u64,
    /// reply-continuation decode-end rows stored (docs/1049-reply-continue.md).
    pub(crate) reply_rows_stored: u64,
    /// Reply tokens those rows hold past their exact prompt end (G − 1 each).
    pub(crate) reply_tokens_stored: u64,
    /// Finished speculative lanes that took no reply row: an ineligible end,
    /// a busy pipeline, no free row, or a refused store. Each logs a
    /// `[  warn  ] Reply.` line naming the reason.
    pub(crate) reply_rows_skipped: u64,
    /// Of those, by the reason the lane names
    /// (`ember_reply_rows_skipped_by_reason_total{reason}`).
    pub(crate) reply_skips_by_reason: std::collections::BTreeMap<&'static str, u64>,
    /// Reply snapshots whose completion row was refused on a single rank.
    pub(crate) reply_rows_refused: u64,
    /// Continued reply leaves that took over their exact parent's row at the
    /// continuing turn's admission (`take_over_continued_reply`).
    pub(crate) reply_rows_taken_over: u64,
    /// Continued reply leaves folded into the continuing turn's exact end at
    /// its finish instead (the parent could not be merged).
    pub(crate) reply_rows_folded: u64,
    /// Scheduler-thread time spent keeping finished lanes' reply rows
    /// (eligibility, row, snapshot launch and wait, store), microseconds.
    pub(crate) reply_snapshot_us: u64,
    /// Entries removed because a longer copy of the same lineage replaced them.
    pub(crate) session_replaced: u64,
    /// Whole-session capacity evictions (a ring reclamation is an
    /// invalidation, matching the prefix counters).
    pub(crate) session_evictions: u64,
    /// Requests a rank could have restored but the world ran as a full prefill
    /// because the ranks did not agree on the span ("one rank misses -> all
    /// miss"). The silent performance cliff of the session cache; the
    /// acceptance replay reads this to report how often it happens. Counted
    /// once per join, where the serving path actually demotes the reserved hit
    /// (`Serving::demote_wave_hit` and `Serving::apply_planned_restage` after a
    /// successful `restage_demoted_join`); a lane the world retires `Lost`
    /// never runs a prefill and is not counted.
    pub(crate) session_world_misses: u64,
    /// Session-cache stores suppressed before insertion, by the first gate
    /// that refused. Each one costs the next turn of that session at least the
    /// suffix beyond any shorter same-lineage entry that survived the refusal,
    /// and a full prefill when none did: the checkpoint from this turn is not
    /// advertised even when its snapshot row executed. A suppressed store used
    /// to be silent, so every gate in `Serving::prefix_store` moves this map
    /// once when the session cache is on; it stays empty (and costs nothing)
    /// when the cache is off.
    pub(crate) session_store_suppressed: std::collections::BTreeMap<&'static str, u64>,
    /// Decode lanes the world ended because the KV pool could not fund their
    /// next page (`ember.finish_detail: "kv_pool_pages_exhausted"`). Separate
    /// from `ember_kv_pool_exhausted_total`, which also counts admission
    /// refusals, so a long-answer burst and a too-large prompt are
    /// distinguishable.
    pub(crate) kv_pool_growth_ended: u64,
    pub(crate) image_requests: u64,
    pub(crate) errors: u64,
    /// Requests the bearer check refused with a 401 (`ember_unauthorized_total`):
    /// a token no configured key matches, a missing token, or a wrong header
    /// shape. Never moves on an open boot. Per-rank like the rest of this
    /// struct, so a 4-rank world's published rank-0 document counts only the
    /// requests rank 0 refused.
    pub(crate) unauthorized: u64,
    /// Per-token usage attribution for the `ember_token_*` series, keyed by
    /// the token's public **name** (`--token-hashes`' first column or
    /// `default` for the plain key): names, never digests, reach `/metrics`.
    /// One row per accepted token, created by the first answer it
    /// authenticated. Per-rank for the same reason as `unauthorized`;
    /// [`record_answer`] is the only mover, so a step's moved-out
    /// [`Metrics`] never touches it and [`merge_step_metrics`] needs no rule.
    pub(crate) token_usage: std::collections::BTreeMap<std::sync::Arc<str>, TokenUsage>,
    /// Completed world decode-gate degradations (`ember_gate_degraded_total`):
    /// a TP boundary whose ranks intended different actual graphs over
    /// identical dense inputs, so the world unanimously ran the dense fallback
    /// and that dense wave finished. The agreement logs the decision; this
    /// counts the success. This is a world count, not a per-rank sum:
    /// [`record_gate_degrade`] is the only mover and rank 0 calls it once after
    /// the fallback completes. A step runs with `Serving.metrics` moved out, so
    /// [`merge_step_metrics`] folds it back.
    pub(crate) gate_degraded_total: u64,
    /// [`Self::gate_degraded_total`] split by the vote's
    /// [`crate::rank_group::DegradeReason`], indexed in
    /// [`crate::rank_group::DegradeReason::ALL`] order
    /// (`ember_gate_degraded_by_reason_total{reason=…}`). Same mover, same
    /// rank-0-only rule, so the four series sum to the total.
    pub(crate) gate_degraded_by_reason: [u64; 4],
    /// Row-release age histograms by kind ([`RowReleaseAges`]): where the
    /// chain rows cache pressure released sat between their store and their
    /// release, in ring allocations and finished turns. Not published; the
    /// ladder report reads a window's account as a difference of snapshots.
    pub(crate) row_release_ages: std::collections::BTreeMap<&'static str, RowReleaseAges>,
    /// Admissions whose row epoch did not advance the physical slot's previous
    /// epoch. The issuer is per-slot and monotonic, so this is structurally
    /// zero; a non-zero value names an ownership defect like docs/384 and is
    /// the host witness for a prefill that cannot publish.
    pub(crate) admission_generation_regressions: u64,
    pub(crate) prefill_seconds: f64,
    pub(crate) decode_seconds: f64,
    /// Seconds from request admission to the first token this request
    /// published, one observation per request. This is the lane's TTFT: the
    /// client-visible first-token wait is this plus the request's queue wait
    /// (`ember_request_queue_wait_seconds`). A harness reads the `_count`
    /// series for the request count and the buckets for the latency shape.
    pub(crate) time_to_first_token_seconds: Histogram<12>,
    /// Seconds between two consecutive published tokens, one observation per
    /// interval (not per request). A speculative round that publishes several
    /// tokens records one interval for the round's publication, exactly as
    /// `LaneTiming` counts it.
    pub(crate) inter_token_seconds: Histogram<11>,
    /// Lanes in one decode round (G0 `ember_decode_lanes`): a dense step or a
    /// speculative round. The step trace reports the same width, so a replay
    /// can cross-check the metric against `[ step ]`/`[ round ]` without a
    /// second clock.
    pub(crate) decode_lanes: Histogram<6>,
    /// Tokens one decode round committed (`ember_round_tokens`). Dense commits
    /// one per lane; a speculative round commits the verified prefix plus the
    /// target token, so the histogram is the width controller's own output
    /// distribution rather than a per-request average.
    pub(crate) round_tokens: Histogram<11>,
    /// Completed decode rounds whose span was measured, and the sum of those
    /// spans, the pair behind `ember_decode_rounds_per_second`. A round whose
    /// caller did not measure a span (the default prefetch drain) still
    /// observes `ember_decode_lanes`/`ember_round_tokens` but stays out of both
    /// terms, so the gauge divides only the spans it summed. Cumulative since
    /// boot, like the request counters, so a scrape that sees one sample still
    /// reads a rate over the round spans rather than a single round.
    pub(crate) decode_rounds: u64,
    pub(crate) decode_round_seconds: f64,
    /// Successful world decode rounds by live lane class (`0` one lane, `1`
    /// more than one), the denominator of the queued/serial split
    /// (`ember_decode_rounds_total`).
    pub(crate) round_lane_total: [u64; 2],
    /// Of `round_lane_total`, the rounds whose frame was prepared during the
    /// previous round's device window (`ember_decode_rounds_queued_total`).
    pub(crate) round_queued: [u64; 2],
    /// The rest, by why the round staged its own frame
    /// (`ember_decode_rounds_serial_by_reason_total`). A serial round always
    /// has one reason, so the class sums are
    /// `round_lane_total - round_queued`.
    pub(crate) round_serial_by_reason: [[u64; QueueRefusal::COUNT]; 2],
    /// Prefill launches in one step (G0 `ember_step_prefill_turns`): a wave's
    /// start ladder or one continuous boundary's plan-owned turns.
    pub(crate) step_prefill_turns: Histogram<6>,
    /// Microseconds of admission, plan, staging and commit work before one
    /// decode step launches (G0 `ember_step_stall_us`). The decode phase
    /// itself is `ember_decode_seconds`; this is the no-launch part.
    pub(crate) step_stall_us: Histogram<9>,
    /// Lanes the front/dispatcher classified into an admission cohort, by
    /// class: `initial`, `join` or `single` (G0
    /// `ember_admission_class_total`). The class is the cohort decision, not
    /// the later admission outcome.
    pub(crate) admission_classes: std::collections::BTreeMap<&'static str, u64>,
    /// Graphs the request path instantiated after the boot finished seeding,
    /// by graph name (`ember_lazy_instantiations_total`). Every boot seeds the
    /// catalogue before the dispatch loop serves, so a healthy boot leaves
    /// this empty; a name here is a first-use build on a client's critical
    /// path and the `[  warn  ] Graph.` line that moved it.
    pub(crate) lazy_instantiations: std::collections::BTreeMap<String, u64>,
    /// Seconds from arrival to admission, one observation per finished
    /// request. This is the queueing the client paid before its lane existed;
    /// `ember_time_to_first_token_seconds` is the lane's own TTFT, so a scrape
    /// that shows a multi-second mean here and a tens-of-milliseconds mean
    /// there has found admission serialization, not slow prefill or decode.
    pub(crate) request_queue_wait_seconds: Histogram<13>,
    /// Seconds one request's whole prefill ladder took, one observation per
    /// request that prefilled.
    pub(crate) request_prefill_seconds: Histogram<10>,
    /// Prefill tokens per second for one request (prefilled tokens over the
    /// ladder's wall time). A restored prefix is not prefill work.
    pub(crate) request_prefill_tokens_per_second: Histogram<11>,
    /// Decode tokens per second for one request: `(out - 1) / decode_us`, the
    /// interval after the first published token, which is the TTFT.
    pub(crate) request_decode_tokens_per_second: Histogram<11>,
    /// Prompt tokens this request restored from the session cache, one
    /// observation per request. The cumulative twin is
    /// `ember_cached_tokens_total`.
    pub(crate) request_cached_tokens: Histogram<10>,
    /// Seconds from arrival to the last published token, one observation per
    /// finished request: the client's whole wait.
    pub(crate) request_duration_seconds: Histogram<14>,
    /// Prompt tokens one request admitted, cached or prefilled.
    pub(crate) request_prompt_tokens: Histogram<17>,
    /// Tokens one request published.
    pub(crate) request_completion_tokens: Histogram<17>,
    /// Restored share of the prompt: `cached / prompt`, one observation per
    /// request with a non-empty prompt.
    pub(crate) request_cached_share: Histogram<9>,
    /// The output budget the client requested, one observation per request
    /// that named one. A boot default is not substituted.
    pub(crate) request_max_tokens: Histogram<16>,
    /// The bounded in-memory digest behind `GET /v1/ember/digest`.
    pub(crate) digest: LazyDigest,
    /// Lanes in the most recent dense decode step, as of the published
    /// snapshot (gauge). The snapshot is published at a wave end, so this is the
    /// last width the boot ran at, not a live counter; `ember_decode_lanes` is
    /// the distribution.
    pub(crate) decode_step_lanes: u64,
    /// Seconds of graph execution in one decode step or speculative round,
    /// launch-gate wait excluded.
    pub(crate) step_device_seconds: Histogram<14>,
    /// Seconds the device stream was idle between the previous step's
    /// completion and this step's launch event.
    pub(crate) step_idle_seconds: Histogram<14>,
    /// Host seconds one step's launch waited at the world launch gate for its
    /// peers: the per-step rank collective. Zero on a single-rank boot.
    pub(crate) step_collective_wait_seconds: Histogram<13>,
    /// Gate wait over the sampled step's interval (idle + gate + graph), as of
    /// the last sampled step. A snapshot gauge, like `decode_step_lanes`.
    pub(crate) step_collective_wait_share: f64,
    /// This rank's Engram mailbox gather counters, written by its workers.
    /// `None` on a boot without full Engram delivery: no series is rendered,
    /// because a zero would claim gathers that ran without a fault.
    pub(crate) engram_gather: Option<std::sync::Arc<crate::engram_delivery::EngramGatherCounters>>,
    /// World-wide registry of local ranks' Engram gather counters so `/metrics`
    /// on rank 0 aggregates gathers, rows, latencies, and major page faults
    /// across all local ranks instead of reporting only rank 0's partition.
    pub(crate) engram_gather_registry:
        Option<std::sync::Arc<crate::engram_delivery::EngramGatherRegistry>>,
    /// Lock-free resident/reclaimable page gauges for `DualModePeerBlockCache`.
    pub(crate) peer_block_cache:
        Option<std::sync::Arc<crate::dual_mode::peer_block_cache::PeerBlockCacheMetrics>>,
    pub(crate) phase: std::sync::Arc<super::phase_metrics::PhaseCounters>,
    pub(crate) dual_mode: Option<super::phase_metrics::DualModeMetricsHandle>,
    pub(crate) wide_rebalance: Option<super::phase_metrics::WideRebalanceMetricsHandle>,
}

impl Metrics {
    /// Clone only the fields `/metrics` renders, skipping unrendered heavy
    /// structures such as the ~29 KiB [`LazyDigest`], `row_release_ages`, and
    /// the optional request log.
    fn clone_for_snapshot(&self) -> Self {
        Self {
            requests: self.requests,
            active_requests: std::sync::Arc::clone(&self.active_requests),
            active_decode_lanes: std::sync::Arc::clone(&self.active_decode_lanes),
            active_prefill_lanes: std::sync::Arc::clone(&self.active_prefill_lanes),
            prefix_guard_rejects: std::sync::Arc::clone(&self.prefix_guard_rejects),
            quarantined_unmapped_graphs: std::sync::Arc::clone(&self.quarantined_unmapped_graphs),
            anchors_active: std::sync::Arc::clone(&self.anchors_active),
            continuations_delta_tokens_saved: std::sync::Arc::clone(
                &self.continuations_delta_tokens_saved,
            ),
            continuations_stored_count: std::sync::Arc::clone(&self.continuations_stored_count),
            continuations_stored_bytes: std::sync::Arc::clone(&self.continuations_stored_bytes),
            continuations_evictions: std::sync::Arc::clone(&self.continuations_evictions),
            continuations_budget_rejects: std::sync::Arc::clone(&self.continuations_budget_rejects),
            request_log: None,
            journal: None,
            offline_completions: self.offline_completions,
            malformed_reads: std::sync::Arc::clone(&self.malformed_reads),
            prompt_tokens: self.prompt_tokens,
            completion_tokens: self.completion_tokens,
            cached_tokens: self.cached_tokens,
            session_admission_hits: self.session_admission_hits,
            session_admission_misses: self.session_admission_misses,
            session_hit_tokens: self.session_hit_tokens,
            session_miss_tokens: self.session_miss_tokens,
            session_suffix_tokens: self.session_suffix_tokens,
            session_index_builds: self.session_index_builds,
            session_extensions: self.session_extensions,
            session_extension_tokens: self.session_extension_tokens,
            session_extension_pages: self.session_extension_pages,
            session_extension_refusals: self.session_extension_refusals,
            session_row_reuses: self.session_row_reuses,
            session_row_reuse_invalidations: self.session_row_reuse_invalidations,
            session_shared_reads: self.session_shared_reads,
            prefix_refused_restores: self.prefix_refused_restores,
            session_delete_released: self.session_delete_released,
            session_delete_entries: self.session_delete_entries,
            session_delete_pages_freed: self.session_delete_pages_freed,
            prefix_refused_snapshots: self.prefix_refused_snapshots,
            mtp_prefill_ladders: self.mtp_prefill_ladders,
            mtp_prefill_closing_rungs: self.mtp_prefill_closing_rungs,
            reply_rows_stored: self.reply_rows_stored,
            reply_tokens_stored: self.reply_tokens_stored,
            reply_rows_skipped: self.reply_rows_skipped,
            reply_skips_by_reason: self.reply_skips_by_reason.clone(),
            reply_rows_refused: self.reply_rows_refused,
            reply_rows_taken_over: self.reply_rows_taken_over,
            reply_rows_folded: self.reply_rows_folded,
            reply_snapshot_us: self.reply_snapshot_us,
            session_replaced: self.session_replaced,
            session_evictions: self.session_evictions,
            session_world_misses: self.session_world_misses,
            session_store_suppressed: self.session_store_suppressed.clone(),
            kv_pool_growth_ended: self.kv_pool_growth_ended,
            image_requests: self.image_requests,
            errors: self.errors,
            unauthorized: self.unauthorized,
            token_usage: self.token_usage.clone(),
            gate_degraded_total: self.gate_degraded_total,
            gate_degraded_by_reason: self.gate_degraded_by_reason,
            row_release_ages: std::collections::BTreeMap::new(),
            admission_generation_regressions: self.admission_generation_regressions,
            prefill_seconds: self.prefill_seconds,
            decode_seconds: self.decode_seconds,
            time_to_first_token_seconds: self.time_to_first_token_seconds.clone(),
            inter_token_seconds: self.inter_token_seconds.clone(),
            decode_lanes: self.decode_lanes.clone(),
            round_tokens: self.round_tokens.clone(),
            decode_rounds: self.decode_rounds,
            decode_round_seconds: self.decode_round_seconds,
            round_lane_total: self.round_lane_total,
            round_queued: self.round_queued,
            round_serial_by_reason: self.round_serial_by_reason,
            step_prefill_turns: self.step_prefill_turns.clone(),
            step_stall_us: self.step_stall_us.clone(),
            admission_classes: self.admission_classes.clone(),
            lazy_instantiations: self.lazy_instantiations.clone(),
            request_queue_wait_seconds: self.request_queue_wait_seconds.clone(),
            request_prefill_seconds: self.request_prefill_seconds.clone(),
            request_prefill_tokens_per_second: self.request_prefill_tokens_per_second.clone(),
            request_decode_tokens_per_second: self.request_decode_tokens_per_second.clone(),
            request_cached_tokens: self.request_cached_tokens.clone(),
            request_duration_seconds: self.request_duration_seconds.clone(),
            request_prompt_tokens: self.request_prompt_tokens.clone(),
            request_completion_tokens: self.request_completion_tokens.clone(),
            request_cached_share: self.request_cached_share.clone(),
            request_max_tokens: self.request_max_tokens.clone(),
            digest: LazyDigest::default(),
            decode_step_lanes: self.decode_step_lanes,
            step_device_seconds: self.step_device_seconds.clone(),
            step_idle_seconds: self.step_idle_seconds.clone(),
            step_collective_wait_seconds: self.step_collective_wait_seconds.clone(),
            step_collective_wait_share: self.step_collective_wait_share,
            engram_gather: None,
            engram_gather_registry: None,
            peer_block_cache: None,
            phase: std::sync::Arc::clone(&self.phase),
            dual_mode: None,
            wide_rebalance: None,
        }
    }
}

/// Point-in-time snapshot of [`crate::engram_delivery::EngramGatherCounters`]
/// so a deferred `/metrics` render reads the exact values present when the
/// dispatch thread published the snapshot.
#[derive(Debug, Clone)]
pub(crate) struct EngramGatherSnapshot {
    histogram: Histogram<{ crate::engram_delivery::ENGRAM_GATHER_BUCKETS.len() }>,
    max_seconds: f64,
    rows: u64,
    major_faults: u64,
}

impl EngramGatherSnapshot {
    fn from_metrics(m: &Metrics) -> Option<Self> {
        let agg = crate::engram_delivery::EngramGatherCounters::aggregate(
            m.engram_gather.as_ref(),
            m.engram_gather_registry.as_deref(),
        )?;
        Some(Self {
            histogram: agg.histogram,
            max_seconds: agg.max_seconds,
            rows: agg.rows,
            major_faults: agg.major_faults,
        })
    }
}

/// Every atomic / shared counter sampled at snapshot publication time so
/// lazy Prometheus and JSON rendering agree byte-for-byte with an eager render.
#[derive(Debug, Clone)]
struct MetricsLiveReadings {
    malformed_reads: u64,
    active_requests: u64,
    active_decode_lanes: u64,
    active_prefill_lanes: u64,
    queue_rejections: u64,
    pending_jobs: usize,
    admission_waves: u64,
    admission_wave_lanes: u64,
    admission_waited_us_total: u64,
    admission_waited_us_max: u64,
    journal_counters: Option<[(&'static str, &'static str, u64); 3]>,
    engram_gather: Option<EngramGatherSnapshot>,
    peer_block_cache_pages: Option<(u64, u64)>,
    phase: super::phase_metrics::PhaseMetricsSnapshot,
    dual_mode: Option<super::phase_metrics::DualModeMetricsSnapshot>,
    wide_rebalance: Option<super::dp_ep_wave::WideRebalanceStats>,
}

impl MetricsLiveReadings {
    fn capture(m: &Metrics) -> Self {
        Self {
            malformed_reads: m.malformed_reads.load(std::sync::atomic::Ordering::Relaxed),
            active_requests: m.active_requests.load(std::sync::atomic::Ordering::Relaxed),
            active_decode_lanes: m
                .active_decode_lanes
                .load(std::sync::atomic::Ordering::Relaxed),
            active_prefill_lanes: m
                .active_prefill_lanes
                .load(std::sync::atomic::Ordering::Relaxed),
            queue_rejections: QUEUE_REJECTIONS.load(std::sync::atomic::Ordering::Relaxed),
            pending_jobs: PENDING_JOBS.load(std::sync::atomic::Ordering::SeqCst),
            admission_waves: ADMISSION_WAVES.load(std::sync::atomic::Ordering::Relaxed),
            admission_wave_lanes: ADMISSION_WAVE_LANES.load(std::sync::atomic::Ordering::Relaxed),
            admission_waited_us_total: ADMISSION_WAITED_US_TOTAL
                .load(std::sync::atomic::Ordering::Relaxed),
            admission_waited_us_max: ADMISSION_WAITED_US_MAX
                .load(std::sync::atomic::Ordering::Relaxed),
            journal_counters: m.journal.as_deref().map(super::journal::Journal::counters),
            engram_gather: EngramGatherSnapshot::from_metrics(m),
            peer_block_cache_pages: m
                .peer_block_cache
                .as_deref()
                .map(crate::dual_mode::peer_block_cache::PeerBlockCacheMetrics::snapshot),
            phase: m.phase.snapshot(),
            dual_mode: m
                .dual_mode
                .as_ref()
                .map(super::phase_metrics::DualModeMetricsHandle::snapshot),
            wide_rebalance: m
                .wide_rebalance
                .as_ref()
                .map(super::phase_metrics::WideRebalanceMetricsHandle::snapshot),
        }
    }
}

/// Pure-value input captured by the dispatch thread at wave end so `/metrics`
/// text and JSON formatting run lazily on the front thread only when scraped.
#[derive(Debug, Clone)]
pub(crate) struct MetricsSnapshotInput {
    pub(super) metrics: Metrics,
    readings: MetricsLiveReadings,
    pool_stats: Option<ember_core::page_pool::PagePoolStats>,
    prefix: Option<PrefixMetricsView>,
    hygiene: HygieneCounters,
    front: front::FrontMetrics,
    summary: Option<PlannerSummary>,
    perf: Option<DevicePerfSummary>,
}

impl MetricsSnapshotInput {
    pub(crate) fn capture(
        m: &Metrics,
        pool_stats: Option<ember_core::page_pool::PagePoolStats>,
        prefix: Option<PrefixMetricsView>,
        hygiene: HygieneCounters,
        summary: Option<PlannerSummary>,
        perf: Option<DevicePerfSummary>,
    ) -> Self {
        Self {
            metrics: m.clone_for_snapshot(),
            readings: MetricsLiveReadings::capture(m),
            pool_stats,
            prefix,
            hygiene,
            front: front::metrics(),
            summary,
            perf,
        }
    }

    pub(crate) fn pending_jobs(&self) -> usize {
        self.readings.pending_jobs
    }

    pub(crate) fn render_prometheus_with_pending(&self, pending_jobs: usize) -> String {
        let mut readings = self.readings.clone();
        readings.pending_jobs = pending_jobs;
        readings.phase = self.metrics.phase.snapshot();
        let mut body = render_metrics_body_with_readings(
            &self.metrics,
            &readings,
            self.pool_stats,
            self.prefix.as_ref(),
            self.hygiene,
            self.front,
            EngramResidentCounters::default(),
        );
        if let Some(summary) = self.summary.as_ref() {
            summary.render_prometheus(&mut body);
        }
        if let Some(perf) = self.perf.as_ref() {
            perf.render_prometheus(&mut body);
        }
        body
    }

    pub(crate) fn render_json_string_with_pending(&self, pending_jobs: usize) -> String {
        let mut readings = self.readings.clone();
        readings.pending_jobs = pending_jobs;
        readings.phase = self.metrics.phase.snapshot();
        let mut out = String::with_capacity(12 * 1024);
        out.push('{');
        let has_fields = write_metrics_json_fields_with_readings(
            &mut out,
            &self.metrics,
            &readings,
            self.pool_stats,
            self.prefix.as_ref(),
            self.hygiene,
            self.front,
            EngramResidentCounters::default(),
        );
        let has_fields = match self.summary.as_ref() {
            Some(summary) => summary.write_json_entries(&mut out, has_fields),
            None => has_fields,
        };
        if let Some(perf) = self.perf.as_ref() {
            perf.write_json_entries(&mut out, has_fields);
        }
        out.push('}');
        out
    }

    #[cfg(test)]
    pub(crate) fn render_dom_json_with_pending(&self, pending_jobs: usize) -> serde_json::Value {
        let mut readings = self.readings.clone();
        readings.pending_jobs = pending_jobs;
        readings.phase = self.metrics.phase.snapshot();
        let mut dom = render_metrics_json_with_readings(
            &self.metrics,
            &readings,
            self.pool_stats,
            self.prefix.as_ref(),
            self.hygiene,
            self.front,
            EngramResidentCounters::default(),
        );
        if let Some(summary) = self.summary.as_ref() {
            summary.render_json(&mut dom);
        }
        if let Some(perf) = self.perf.as_ref() {
            perf.render_json(&mut dom);
        }
        dom
    }
}

/// Record one finished request's per-request histograms.
///
/// The record is the same one [`crate::serve_log::request_done`] prints, so a
/// scrape and the log cannot report different numbers for the same request.
/// TTFT is not here: `record_timing` already observes it from the same clock.
pub(crate) fn record_request(metrics: &mut Metrics, record: &crate::serve_log::RequestRecord<'_>) {
    metrics
        .request_queue_wait_seconds
        .observe(record.queue_us as f64 / 1_000_000.0, &QUEUE_WAIT_BUCKETS);
    metrics.request_prefill_seconds.observe(
        record.prefill_us as f64 / 1_000_000.0,
        &REQUEST_PREFILL_BUCKETS,
    );
    metrics
        .request_cached_tokens
        .observe(record.cached as f64, &REQUEST_CACHED_TOKEN_BUCKETS);
    if let Some(rate) = record.prefill_tokens_per_second() {
        metrics
            .request_prefill_tokens_per_second
            .observe(rate, &REQUEST_TOKENS_PER_SECOND_BUCKETS);
    }
    if let Some(rate) = record.decode_tokens_per_second() {
        metrics
            .request_decode_tokens_per_second
            .observe(rate, &REQUEST_TOKENS_PER_SECOND_BUCKETS);
    }
    let total_us = record
        .queue_us
        .saturating_add(record.ttft_us)
        .saturating_add(record.decode_us);
    metrics
        .request_duration_seconds
        .observe(total_us as f64 / 1_000_000.0, &REQUEST_DURATION_BUCKETS);
    metrics
        .request_prompt_tokens
        .observe(record.prompt as f64, &REQUEST_PROMPT_TOKEN_BUCKETS);
    metrics
        .request_completion_tokens
        .observe(record.out as f64, &REQUEST_COMPLETION_TOKEN_BUCKETS);
    if record.prompt > 0 {
        metrics.request_cached_share.observe(
            record.cached as f64 / record.prompt as f64,
            &REQUEST_CACHED_SHARE_BUCKETS,
        );
    }
    if let Some(budget) = record.extras.shape.max_tokens {
        metrics
            .request_max_tokens
            .observe(budget as f64, &REQUEST_MAX_TOKENS_BUCKETS);
    }
}

/// Build the one record every finished request publishes.
///
/// Both serving paths derive their `[ request ]` line and histograms here, so
/// the batch finalizer and the single-lane handler cannot report the same turn
/// differently. `started` is the clock [`record_timing`] observes its TTFT
/// against, which is what makes the line's `ttft_us` and the histogram sum the
/// same measurement; `per_request` carries the values a path measured (a path
/// that measured none reports `prefill_us 0`, `queue_us 0`, `widths 0-0`).
pub(crate) fn request_record<'a>(
    rank: usize,
    id: &'a str,
    prompt: usize,
    cached: usize,
    out: usize,
    timing: &LaneTiming,
    started: std::time::Instant,
    per_request: &RequestTiming,
    finish: &'a str,
    extras: crate::serve_log::RequestExtras<'a>,
    internal: bool,
) -> crate::serve_log::RequestRecord<'a> {
    let first_token = timing.first;
    let last_token = timing.last;
    // A reasoning-free answer's first token is its first content; only a
    // reasoning preamble makes the two clocks disagree. An unmeasured first
    // content stays 0 rather than borrowing an unrelated clock.
    let first_content = timing.first_content.or(if extras.reasoning == 0 {
        first_token
    } else {
        None
    });
    let prompt = prompt as u64;
    let cached = cached as u64;
    crate::serve_log::RequestRecord {
        rank,
        id,
        prompt,
        cached,
        prefill: prompt.saturating_sub(cached),
        prefill_us: per_request.prefill_us,
        prefill_measured: per_request.prefill_measured,
        join_runnable: per_request.join_runnable,
        queue_us: per_request.enqueued_at.map_or(0, |queued| {
            u64::try_from(started.saturating_duration_since(queued).as_micros()).unwrap_or(u64::MAX)
        }),
        ttft_us: first_token.map_or(0, |first| {
            u64::try_from(first.saturating_duration_since(started).as_micros()).unwrap_or(u64::MAX)
        }),
        ttft_measured: first_token.is_some(),
        first_content_us: first_content.map_or(0, |first| {
            u64::try_from(first.saturating_duration_since(started).as_micros()).unwrap_or(u64::MAX)
        }),
        first_content_measured: first_content.is_some(),
        out: out as u64,
        decode_us: match (first_token, last_token) {
            (Some(first), Some(last)) => {
                u64::try_from(last.saturating_duration_since(first).as_micros()).unwrap_or(u64::MAX)
            }
            _ => 0,
        },
        width_min: per_request.width_min,
        width_max: per_request.width_max,
        gate_degrades: per_request.gate_degrades,
        gate_degrade_reason: per_request.gate_degrade_reason,
        finish,
        extras,
        internal,
    }
}

/// Publish one finished request: its `[ request ]` line and its histograms,
/// from one record so a scrape and the log cannot disagree.
pub(crate) fn finish_request(metrics: &mut Metrics, record: &crate::serve_log::RequestRecord<'_>) {
    // The two last-request gauges are written here, from the same record the
    // `[ request ]` line and the per-request histograms come from, so every
    // path that answers a request (single, wave, speculative) publishes them.
    // Before this they were assigned only inside the single-lane runners and
    // read zero on the packed path the builder serves.
    metrics.prefill_seconds = record.prefill_us as f64 / 1_000_000.0;
    metrics.decode_seconds = record.decode_us as f64 / 1_000_000.0;
    record_request(metrics, record);
    metrics.digest.observe(record, std::time::Instant::now());
    crate::serve_log::request_done(record);
    if let Some(journal) = &metrics.journal {
        journal.record_summary(record);
    }
    if let Some(log) = &metrics.request_log {
        log.append_record(record);
    }
}

/// The in-memory digest document behind `GET /v1/ember/digest`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn digest_json(metrics: &Metrics) -> serde_json::Value {
    metrics.digest.render_json(std::time::Instant::now())
}

/// Direct zero-DOM JSON rendering of `GET /v1/ember/digest`.
pub(crate) fn digest_json_string(metrics: &Metrics) -> String {
    metrics.digest.render_json_string(std::time::Instant::now())
}

/// The generation requests active on this rank right now, for the log's lane
/// columns. Read at admission (before this lane's guard) and at publication
/// (including this lane), so the two numbers answer "what was it competing
/// with" and "what was still running".
pub(crate) fn active_lanes(metrics: &Metrics) -> u16 {
    u16::try_from(
        metrics
            .active_requests
            .load(std::sync::atomic::Ordering::Relaxed),
    )
    .unwrap_or(u16::MAX)
}

/// The finish reason a completed reply reports, for the `[ request ]` line.
///
/// OpenAI-shaped bodies carry `choices[0].finish_reason`; the protocol replies
/// carry their own field (Ollama's `done_reason`, Anthropic's `stop_reason`) and
/// a Responses body only its status. The line keeps one field name for all of
/// them, so a reader can group by it; the value is the protocol's own word.
pub(crate) fn reply_finish(resp: &serde_json::Value) -> &str {
    resp["choices"][0]["finish_reason"]
        .as_str()
        .or_else(|| resp["done_reason"].as_str())
        .or_else(|| resp["stop_reason"].as_str())
        .or_else(|| match resp["status"].as_str() {
            Some("incomplete") => Some("length"),
            Some(_) => Some("stop"),
            None => None,
        })
        .unwrap_or("stop")
}

/// Record one sampled step's device timeline into the `/metrics` histograms.
///
/// The three series share one sample count except `step_idle_seconds`, which is
/// not observed when the previous step's completion event is not comparable
/// (the first sample after boot, or a launch that was armed and then fenced).
/// The gauge is the last complete sample's gate share, not an average.
pub(crate) fn record_step_sample(metrics: &mut Metrics, sample: &crate::step_timeline::StepSample) {
    metrics.step_device_seconds.observe(
        sample.device_ns as f64 / 1_000_000_000.0,
        &STEP_DEVICE_BUCKETS,
    );
    if let Some(idle_ns) = sample.idle_ns {
        metrics
            .step_idle_seconds
            .observe(idle_ns as f64 / 1_000_000_000.0, &STEP_IDLE_BUCKETS);
    }
    metrics.step_collective_wait_seconds.observe(
        sample.gate_ns as f64 / 1_000_000_000.0,
        &STEP_COLLECTIVE_WAIT_BUCKETS,
    );
    // A sample without an idle gap has no complete interval, so the share it
    // would report is an upper bound. Leave the gauge on the last complete
    // sampled step instead of publishing that bound as a measurement.
    if sample.idle_ns.is_some() {
        metrics.step_collective_wait_share = sample.gate_share();
    }
}

/// Record one decode round's width and output, whichever arm ran it.
///
/// The dense step and the speculative round call this with the same meaning:
/// `lanes` is the launch's own row set, `tokens` what the round committed and
/// `round_us` the span the round is priced over. One helper keeps the two arms
/// from drifting apart; before it existed the speculative path never observed
/// `ember_decode_lanes`, so the series read zero on the default boot.
///
/// `round_us == 0` means the caller did not measure the round's span (the
/// default prefetch drain). The width and token histograms still observe that
/// round, but it stays out of the rate's numerator and denominator: the gauge
/// divides only rounds whose spans it summed, so an untimed drain cannot
/// inflate it.
pub(crate) fn record_decode_round(
    metrics: &mut Metrics,
    lanes: usize,
    tokens: usize,
    round_us: u64,
) {
    metrics
        .decode_lanes
        .observe(lanes as f64, &DECODE_LANE_BUCKETS);
    metrics.decode_step_lanes = lanes as u64;
    metrics
        .round_tokens
        .observe(tokens as f64, &ROUND_TOKEN_BUCKETS);
    if round_us > 0 {
        metrics.decode_rounds = metrics.decode_rounds.saturating_add(1);
        metrics.decode_round_seconds += round_us as f64 / 1_000_000.0;
    }
}

/// Measured rounds per second over their own spans: measured rounds divided by
/// the time those rounds took, not by wall time since boot (idle is not a
/// round). A round the caller did not time is in neither term.
/// Zero before the first measured round so a scrape never divides by zero.
/// One successful world round's queued/serial split (`RoundSplit`), counted
/// once per round on the leader. The reason index is the `QueueRefusal`
/// discriminant, the same space the renderer walks.
pub(crate) fn record_round_split(metrics: &mut Metrics, split: RoundSplit) {
    let class = usize::from(split.more_lanes);
    metrics.round_lane_total[class] = metrics.round_lane_total[class].saturating_add(1);
    if split.queued {
        metrics.round_queued[class] = metrics.round_queued[class].saturating_add(1);
    } else {
        let reason = split.reason.unwrap_or(QueueRefusal::GroupedSerial);
        let count = &mut metrics.round_serial_by_reason[class][reason.index()];
        *count = count.saturating_add(1);
    }
}

pub(crate) fn decode_rounds_per_second(metrics: &Metrics) -> f64 {
    if metrics.decode_round_seconds > 0.0 {
        metrics.decode_rounds as f64 / metrics.decode_round_seconds
    } else {
        0.0
    }
}

/// Count one completed world-unanimous decode-gate degrade
/// (`ember_gate_degraded_total`).
///
/// The ranks agreed that their intended decode graphs differed while the dense
/// inputs they would stage were identical, and the dense fallback then ran.
/// The agreement's log records the decision even when that fallback fails; this
/// counter moves only on the completed fallback. Only **rank 0** calls this,
/// once per agreement: the series is a world count, not a sum over ranks. The
/// step's metrics may be moved out of `Serving` when the gate decides, so
/// [`merge_step_metrics`] folds the increment back before `/metrics` renders.
pub(crate) fn record_gate_degrade(metrics: &mut Metrics, reason: crate::rank_group::DegradeReason) {
    metrics.gate_degraded_total = metrics.gate_degraded_total.saturating_add(1);
    let by_reason = &mut metrics.gate_degraded_by_reason[reason as usize];
    *by_reason = by_reason.saturating_add(1);
}

/// Merge the fields a step writes while `Serving.metrics` is moved out.
///
/// The continuous driver takes `self.metrics` before the decode closure, so a
/// step's observations land on the temporary instance. Every per-step field
/// must be folded back here or `/metrics` reads zero on the production path
/// (the #526/#3402 defect); the step timeline adds three histograms and one
/// gauge to that set, and the world decode gate's degrade counter is another.
#[cfg(test)]
pub(crate) fn merge_step_metrics(metrics: &mut Metrics, stepped: &Metrics) {
    metrics.offline_completions = metrics
        .offline_completions
        .saturating_add(stepped.offline_completions);
    metrics.gate_degraded_total = metrics
        .gate_degraded_total
        .saturating_add(stepped.gate_degraded_total);
    for (count, stepped) in metrics
        .gate_degraded_by_reason
        .iter_mut()
        .zip(stepped.gate_degraded_by_reason)
    {
        *count = count.saturating_add(stepped);
    }
    for class in 0..2 {
        metrics.round_lane_total[class] =
            metrics.round_lane_total[class].saturating_add(stepped.round_lane_total[class]);
        metrics.round_queued[class] =
            metrics.round_queued[class].saturating_add(stepped.round_queued[class]);
        for (count, stepped) in metrics.round_serial_by_reason[class]
            .iter_mut()
            .zip(stepped.round_serial_by_reason[class])
        {
            *count = count.saturating_add(stepped);
        }
    }
    // A request that finished inside the step wrote the two last-request
    // gauges on the temporary; keep them unless the step finished none.
    if stepped.requests > 0 || stepped.prefill_seconds > 0.0 || stepped.decode_seconds > 0.0 {
        metrics.prefill_seconds = stepped.prefill_seconds;
        metrics.decode_seconds = stepped.decode_seconds;
    }
    metrics.decode_lanes.absorb(&stepped.decode_lanes);
    metrics.round_tokens.absorb(&stepped.round_tokens);
    metrics.decode_rounds = metrics.decode_rounds.saturating_add(stepped.decode_rounds);
    metrics.decode_round_seconds += stepped.decode_round_seconds;
    metrics.decode_step_lanes = stepped.decode_step_lanes;
    metrics.step_stall_us.absorb(&stepped.step_stall_us);
    metrics
        .step_device_seconds
        .absorb(&stepped.step_device_seconds);
    metrics.step_idle_seconds.absorb(&stepped.step_idle_seconds);
    metrics
        .step_collective_wait_seconds
        .absorb(&stepped.step_collective_wait_seconds);
    // The gauge is a snapshot of the last complete sampled interval. A wave
    // that took no sample, or whose only sample lacked a previous completion,
    // leaves the temporary's gauge at zero; overwriting the persistent gauge
    // with that would report "no gate wait" for a wave that simply has no
    // complete interval. A complete sample with a zero wait still updates the
    // gauge (its idle count is non-zero), so zero remains a real reading.
    if stepped.step_idle_seconds.count > 0 {
        metrics.step_collective_wait_share = stepped.step_collective_wait_share;
    }
}

/// Record one request's first-token and inter-token timing into the histograms.
/// The single-request and batch paths both keep the same `LaneTiming`, so a C1
/// benchmark and a C32 wave populate the same series.
pub(crate) fn record_timing(
    metrics: &mut Metrics,
    timing: &LaneTiming,
    started: std::time::Instant,
) {
    if let Some(ttft_ms) = timing.ttft_ms(started) {
        metrics
            .time_to_first_token_seconds
            .observe(ttft_ms / 1000.0, &TTFT_BUCKETS);
    }
    let n = timing.itl_ms.len();
    if n > 0 {
        const _: () = assert!(ITL_BUCKETS.len() == 11);
        let hist = &mut metrics.inter_token_seconds;
        hist.count += n as u64;
        let mut sum = hist.sum;
        // Branchless register-resident bucket accumulation over all 11 fixed
        // `ITL_BUCKETS` thresholds: eliminates per-token memory RMWs into
        // `hist.buckets` and avoids branch mispredictions across mixed/random
        // ITL spreads while matching `Histogram::observe` bit-for-bit (including
        // `NaN`, `±Inf`, `-0.0`, and exact boundary edges).
        let mut c0 = 0u64;
        let mut c1 = 0u64;
        let mut c2 = 0u64;
        let mut c3 = 0u64;
        let mut c4 = 0u64;
        let mut c5 = 0u64;
        let mut c6 = 0u64;
        let mut c7 = 0u64;
        let mut c8 = 0u64;
        let mut c9 = 0u64;
        let mut c10 = 0u64;
        for &itl_ms in &timing.itl_ms {
            let v = itl_ms / 1000.0;
            sum += v;
            c0 += u64::from(v <= ITL_BUCKETS[0]);
            c1 += u64::from(v <= ITL_BUCKETS[1]);
            c2 += u64::from(v <= ITL_BUCKETS[2]);
            c3 += u64::from(v <= ITL_BUCKETS[3]);
            c4 += u64::from(v <= ITL_BUCKETS[4]);
            c5 += u64::from(v <= ITL_BUCKETS[5]);
            c6 += u64::from(v <= ITL_BUCKETS[6]);
            c7 += u64::from(v <= ITL_BUCKETS[7]);
            c8 += u64::from(v <= ITL_BUCKETS[8]);
            c9 += u64::from(v <= ITL_BUCKETS[9]);
            c10 += u64::from(v <= ITL_BUCKETS[10]);
        }
        hist.sum = sum;
        hist.buckets[0] += c0;
        hist.buckets[1] += c1;
        hist.buckets[2] += c2;
        hist.buckets[3] += c3;
        hist.buckets[4] += c4;
        hist.buckets[5] += c5;
        hist.buckets[6] += c6;
        hist.buckets[7] += c7;
        hist.buckets[8] += c8;
        hist.buckets[9] += c9;
        hist.buckets[10] += c10;
    }
}

/// The prefix-cache counters and gauges for one `/metrics` snapshot.
///
/// Counters come from the PX2 serving adapter (they move only on a confirmed
/// transition); gauges are re-derived from the real entries and the boot's
/// mapped page plane, so an idle server reports zero tickets and the pages it
/// really holds. `None` in a render call means prefix caching is off and the
/// legacy document is emitted unchanged.
#[derive(Debug, Clone)]
pub(crate) struct PrefixMetricsView {
    pub(crate) counters: PrefixMetrics,
    pub(crate) entries: u64,
    pub(crate) pages_live: u64,
    pub(crate) pages_capacity: Option<u64>,
    pub(crate) cache_bytes: u64,
    pub(crate) cache_bytes_capacity: Option<u64>,
    pub(crate) tickets_live: u64,
    /// Tickets retained in the lifecycle registry, including bounded closed
    /// tombstones. This is the long-lived process's ticket memory witness.
    pub(crate) tickets_tracked: u64,
    /// Snapshot rows reserved by live requests but not yet published.
    pub(crate) snapshot_rows_reserved: u64,
    /// Unique KV pool page ids excluded by owned snapshots (live cached rows
    /// plus in-flight reserved snapshot rows).
    pub(crate) snapshot_backing_pages: u64,
    pub(crate) pinned_pages: u64,
    /// Whether the `/metrics` document also carries the session-cache series.
    /// False for `--prefix-cache` alone, so that document stays byte-identical.
    pub(crate) session_cache: bool,
    /// Sum of every resident entry's advertised token span. This is the
    /// session-cache gauge: pages round up, spans do not.
    pub(crate) resident_tokens: u64,
    /// One `(slot, resident tokens)` row per entry, so an operator can see a
    /// single session grow and the LRU's victim. Sorted by slot for a stable
    /// document.
    pub(crate) sessions: Vec<(i64, u64)>,
    /// The automatic Ember overflow tier's gauge facts; `None`
    /// on a boot without the tier, whose document stays byte-identical.
    pub(crate) overflow: Option<OverflowMetrics>,
}

/// The `/metrics` facts of the automatic Ember overflow tier.
/// `resident_*` count the virtual rows cache entries hold, by kind; `rows` is
/// the capacity after any free-memory clamp and `declared` the boot's
/// request, so a clamp is `declared - rows`. `no_scratch_stores` counts reply
/// stores that found no transfer row; `demotions` the exact checkpoints the
/// full hot tier moved out instead of evicting; `restores_*` the restores
/// staged from the tier, by kind; `evicted_exact` the demoted checkpoints the
/// full tier gave up for a newer demotion (a reply leaf goes first);
/// `scratch_admissions` the fresh admissions that ran on a scratch row
/// because every hot-tier row was reserved or pinned. `host_rows` is the part
/// of `rows` in pinned host memory, `resident_host` the held ones, and
/// `host_demotions`/`host_restores` the copies into and out of them.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct OverflowMetrics {
    pub(crate) resident_exact: i64,
    pub(crate) resident_reply: i64,
    pub(crate) resident_host: i64,
    pub(crate) rows: i64,
    pub(crate) host_rows: i64,
    pub(crate) declared: i64,
    pub(crate) no_scratch_stores: u64,
    pub(crate) demotions: u64,
    pub(crate) host_demotions: u64,
    pub(crate) restores_exact: u64,
    pub(crate) restores_reply: u64,
    pub(crate) host_restores: u64,
    pub(crate) evicted_exact: u64,
    pub(crate) scratch_admissions: u64,
}

/// The hygiene counters `/metrics` reports. `active` keeps the legacy (off)
/// document byte-identical: the series below appear only when a hygiene mode
/// was selected, whichever allocator the boot uses.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct HygieneCounters {
    pub(crate) active: bool,
    pub(crate) pages_cleared_on_reuse: u64,
    pub(crate) alias_pages_cleared: u64,
    pub(crate) reserved_pages: usize,
}

/// The Prometheus text exposed at /metrics. `ember_errors_total` counts every
/// processed request that was rejected or failed, once per request: inline
/// 4xx/503 rejections and handler failures alike.
#[cfg(test)]
pub(crate) fn metrics_body(m: &Metrics) -> String {
    metrics_body_with_pool(m, None)
}

/// The Prometheus text with the fixed KV pool's counters. The queue and
/// admission series are always present; a paged boot additionally appends its
/// capacity, current use, watermark and per-request page counts.
#[cfg(test)]
pub(crate) fn metrics_body_with_pool(m: &Metrics, pool: Option<&PagePool>) -> String {
    metrics_body_full(m, pool, None)
}

/// The full Prometheus document. A `prefix` view appends the PX4 series; with
/// `None` the output is byte-identical to the legacy (and cache-off) document.
#[cfg(test)]
pub(crate) fn metrics_body_full(
    m: &Metrics,
    pool: Option<&PagePool>,
    prefix: Option<&PrefixMetricsView>,
) -> String {
    metrics_body_full_with_front(m, pool, prefix, front::metrics())
}

/// The document the live server serves: the pool and prefix series plus the
/// hygiene counters held by `Serving` (the static allocator has no pool, so
/// these cannot come from `PagePoolStats`).
pub(crate) fn metrics_body_serving(
    m: &Metrics,
    pool: Option<&PagePool>,
    prefix: Option<&PrefixMetricsView>,
    hygiene: HygieneCounters,
    resident: EngramResidentCounters,
) -> String {
    metrics_body_full_with_front_and_hygiene(m, pool, prefix, hygiene, front::metrics(), resident)
}

/// The live document plus the always-on planner summary. The summary lives on
/// the leader's `Serving` (not on `Metrics`), so the two production answer
/// paths append it here rather than teaching every test renderer about it.
pub(crate) fn metrics_body_serving_with_summary(
    m: &Metrics,
    pool: Option<&PagePool>,
    prefix: Option<&PrefixMetricsView>,
    hygiene: HygieneCounters,
    resident: EngramResidentCounters,
    summary: Option<&PlannerSummary>,
) -> String {
    let mut body = metrics_body_serving(m, pool, prefix, hygiene, resident);
    if let Some(summary) = summary {
        summary.render_prometheus(&mut body);
    }
    body
}

/// The live document plus the always-on planner and device-time summaries.
/// Both live on the leader's `Serving` because a continuous step moves
/// `Metrics` out; appending them here keeps every test renderer unchanged.
pub(crate) fn metrics_body_serving_with_summaries(
    m: &Metrics,
    pool: Option<&PagePool>,
    prefix: Option<&PrefixMetricsView>,
    hygiene: HygieneCounters,
    resident: EngramResidentCounters,
    summary: Option<&PlannerSummary>,
    perf: Option<&DevicePerfSummary>,
) -> String {
    let mut body = metrics_body_serving_with_summary(m, pool, prefix, hygiene, resident, summary);
    if let Some(perf) = perf {
        perf.render_prometheus(&mut body);
    }
    body
}

/// The same document with an injected front view, so tests can render the
/// bounded and diagnostics-only (`unbounded`) label branches without mutating
/// the process-wide counter snapshot.
#[cfg(test)]
pub(crate) fn metrics_body_full_with_front(
    m: &Metrics,
    pool: Option<&PagePool>,
    prefix: Option<&PrefixMetricsView>,
    front: front::FrontMetrics,
) -> String {
    metrics_body_full_with_front_and_hygiene(
        m,
        pool,
        prefix,
        HygieneCounters::default(),
        front,
        EngramResidentCounters::default(),
    )
}

pub(crate) fn metrics_body_full_with_front_and_hygiene(
    m: &Metrics,
    pool: Option<&PagePool>,
    prefix: Option<&PrefixMetricsView>,
    hygiene: HygieneCounters,
    front: front::FrontMetrics,
    resident: EngramResidentCounters,
) -> String {
    let readings = MetricsLiveReadings::capture(m);
    render_metrics_body_with_readings(
        m,
        &readings,
        pool.map(PagePool::stats),
        prefix,
        hygiene,
        front,
        resident,
    )
}

fn render_metrics_body_with_readings(
    m: &Metrics,
    readings: &MetricsLiveReadings,
    pool_stats: Option<ember_core::page_pool::PagePoolStats>,
    prefix: Option<&PrefixMetricsView>,
    hygiene: HygieneCounters,
    front: front::FrontMetrics,
    resident: EngramResidentCounters,
) -> String {
    use crate::protocols::{push_f64_fixed6_str, push_u64_str};
    let connections_active_metric = front::connections_active_metric(front);
    let mut body = String::with_capacity(40 * 1024);
    body.push_str(
        "# HELP ember_requests_total Requests whose answer reached the client (a batch lane ended by its own typed terminal counts; a batch abort or a post-header joiner prepare failure without a world fact does not).\n\
         # TYPE ember_requests_total counter\n\
         ember_requests_total ",
    );
    push_u64_str(&mut body, m.requests);
    body.push_str("\n# TYPE ember_prompt_tokens_total counter\nember_prompt_tokens_total ");
    push_u64_str(&mut body, m.prompt_tokens);
    body.push_str("\n# TYPE ember_completion_tokens_total counter\nember_completion_tokens_total ");
    push_u64_str(&mut body, m.completion_tokens);
    body.push_str("\n# TYPE ember_cached_tokens_total counter\nember_cached_tokens_total ");
    push_u64_str(&mut body, m.cached_tokens);
    body.push_str("\n# TYPE ember_image_requests_total counter\nember_image_requests_total ");
    push_u64_str(&mut body, m.image_requests);
    body.push_str(
        "\n# HELP ember_errors_total Requests rejected or failed, counted once.\n\
         # TYPE ember_errors_total counter\n\
         ember_errors_total ",
    );
    push_u64_str(&mut body, m.errors + readings.malformed_reads);
    body.push_str(
        "\n# HELP ember_active_requests Generation requests currently being served.\n\
         # TYPE ember_active_requests gauge\n\
         ember_active_requests ",
    );
    push_u64_str(&mut body, readings.active_requests);
    body.push_str(
        "\n# HELP ember_active_decode_lanes Generation lanes currently in the decode phase.\n\
         # TYPE ember_active_decode_lanes gauge\n\
         ember_active_decode_lanes ",
    );
    push_u64_str(&mut body, readings.active_decode_lanes);
    body.push_str(
        "\n# HELP ember_queued_prefill_lanes Generation requests waiting for or executing prefill before first token (held prefill lanes plus admission queue).\n\
         # TYPE ember_queued_prefill_lanes gauge\n\
         ember_queued_prefill_lanes ",
    );
    push_u64_str(
        &mut body,
        readings
            .active_prefill_lanes
            .saturating_add(readings.pending_jobs as u64),
    );
    body.push_str(
        "\n# HELP ember_offline_completions_total Streamed replies stopped because the client left.\n\
         # TYPE ember_offline_completions_total counter\n\
         ember_offline_completions_total ",
    );
    push_u64_str(&mut body, m.offline_completions);
    body.push_str(
        "\n# HELP ember_gate_degraded_total Completed world decode-gate degradations: the ranks intended different graphs over identical dense inputs, unanimously ran the dense fallback, and it finished (counted once, by rank 0).\n\
         # TYPE ember_gate_degraded_total counter\n\
         ember_gate_degraded_total ",
    );
    push_u64_str(&mut body, m.gate_degraded_total);
    body.push_str(
        "\n# HELP ember_admission_generation_regressions_total Admissions whose row epoch did not advance its physical slot.\n\
         # TYPE ember_admission_generation_regressions_total counter\n\
         ember_admission_generation_regressions_total ",
    );
    push_u64_str(&mut body, m.admission_generation_regressions);
    body.push_str("\n# TYPE ember_prefill_seconds gauge\nember_prefill_seconds ");
    push_f64_fixed6_str(&mut body, m.prefill_seconds);
    body.push_str("\n# TYPE ember_decode_seconds gauge\nember_decode_seconds ");
    push_f64_fixed6_str(&mut body, m.decode_seconds);
    body.push_str(
        "\n# HELP ember_queue_rejections_total Admission-queue overflow responses (429).\n\
         # TYPE ember_queue_rejections_total counter\n\
         ember_queue_rejections_total ",
    );
    push_u64_str(&mut body, readings.queue_rejections);
    body.push_str(
        "\n# HELP ember_connections_active Connections currently reading a request.\n\
         # TYPE ember_connections_active gauge\n",
    );
    body.push_str(connections_active_metric);
    body.push(' ');
    push_u64_str(&mut body, front.connections_active as u64);
    body.push_str(
        "\n# HELP ember_connection_rejections_total Connections refused at accept with a 429.\n\
         # TYPE ember_connection_rejections_total counter\n\
         ember_connection_rejections_total ",
    );
    push_u64_str(&mut body, front.connection_rejections);
    body.push_str(
        "\n# HELP ember_connection_rejections_dropped_total Refused connections whose 429 could not be queued.\n\
         # TYPE ember_connection_rejections_dropped_total counter\n\
         ember_connection_rejections_dropped_total ",
    );
    push_u64_str(&mut body, front.connection_rejections_dropped);
    body.push_str(
        "\n# HELP ember_http_timeouts_total Incomplete requests closed at the read deadline.\n\
         # TYPE ember_http_timeouts_total counter\n\
         ember_http_timeouts_total ",
    );
    push_u64_str(&mut body, front.http_timeouts);
    body.push_str(
        "\n# HELP ember_admission_queue_depth Jobs currently reserved in the pending bound.\n\
         # TYPE ember_admission_queue_depth gauge\n\
         ember_admission_queue_depth ",
    );
    push_u64_str(&mut body, readings.pending_jobs as u64);
    body.push_str(
        "\n# HELP ember_admission_waves_total Dispatch waves launched from the admission queue.\n\
         # TYPE ember_admission_waves_total counter\n\
         ember_admission_waves_total ",
    );
    push_u64_str(&mut body, readings.admission_waves);
    body.push_str(
        "\n# HELP ember_admission_wave_lanes_total Lanes dispatched across all waves.\n\
         # TYPE ember_admission_wave_lanes_total counter\n\
         ember_admission_wave_lanes_total ",
    );
    push_u64_str(&mut body, readings.admission_wave_lanes);
    body.push_str(
        "\n# HELP ember_admission_waited_microseconds_total Sum of each wave's oldest-job wait.\n\
         # TYPE ember_admission_waited_microseconds_total counter\n\
         ember_admission_waited_microseconds_total ",
    );
    push_u64_str(&mut body, readings.admission_waited_us_total);
    body.push_str(
        "\n# HELP ember_admission_waited_microseconds_max Longest oldest-job wait at a launch.\n\
         # TYPE ember_admission_waited_microseconds_max gauge\n\
         ember_admission_waited_microseconds_max ",
    );
    push_u64_str(&mut body, readings.admission_waited_us_max);
    body.push('\n');
    super::phase_metrics::render_prometheus(
        &mut body,
        m,
        readings.phase,
        readings.dual_mode,
        readings.wide_rebalance,
    );
    push_latency_histograms(&mut body, m);
    if let Some(counters) = readings.journal_counters {
        for (name, kind, value) in counters {
            body.push_str("# TYPE ");
            body.push_str(name);
            body.push(' ');
            body.push_str(kind);
            body.push('\n');
            body.push_str(name);
            body.push(' ');
            push_u64_str(&mut body, value);
            body.push('\n');
        }
    }
    push_gate_degrade_reasons(&mut body, &m.gate_degraded_by_reason);
    push_token_metrics(&mut body, m);
    push_lazy_instantiation_metrics(&mut body, &m.lazy_instantiations);
    if let Some(gather) = readings.engram_gather.as_ref() {
        push_engram_gather_snapshot(&mut body, gather);
    }
    let Some(p) = pool_stats else {
        // Default (legacy) boot: no fixed-KV series. The admission epoch
        // series above is unconditional, so this document is not
        // byte-identical to a build from before that series existed; the
        // prefix series below is still absent when `prefix` is `None`, and the
        // hygiene series appears only when a mode is selected.
        push_area02_telemetry_metrics(&mut body, m);
        if let Some(prefix) = prefix {
            push_prefix_metrics(&mut body, prefix, m);
        }
        push_hygiene_metrics(&mut body, hygiene);
        push_engram_resident_metrics(&mut body, resident);
        return body;
    };
    body.push_str(
        "# HELP ember_kv_pool_capacity_pages Fixed KV page capacity.\n\
         # TYPE ember_kv_pool_capacity_pages gauge\n\
         ember_kv_pool_capacity_pages ",
    );
    push_u64_str(&mut body, p.capacity as u64);
    body.push_str(
        "\n# HELP ember_kv_pool_used_pages Pages currently leased by requests.\n\
         # TYPE ember_kv_pool_used_pages gauge\n\
         ember_kv_pool_used_pages ",
    );
    push_u64_str(&mut body, p.in_use as u64);
    body.push_str(
        "\n# HELP ember_kv_pool_free_pages Pages available for a lease.\n\
         # TYPE ember_kv_pool_free_pages gauge\n\
         ember_kv_pool_free_pages ",
    );
    push_u64_str(&mut body, p.free as u64);
    body.push_str(
        "\n# HELP ember_kv_pool_watermark_pages Peak leased pages since boot.\n\
         # TYPE ember_kv_pool_watermark_pages gauge\n\
         ember_kv_pool_watermark_pages ",
    );
    push_u64_str(&mut body, p.watermark as u64);
    body.push_str(
        "\n# HELP ember_kv_pool_request_pages_last Pages leased by the most recent request.\n\
         # TYPE ember_kv_pool_request_pages_last gauge\n\
         ember_kv_pool_request_pages_last ",
    );
    push_u64_str(&mut body, p.last_lease_pages as u64);
    body.push_str(
        "\n# HELP ember_kv_pool_request_pages_max Largest page count any request leased.\n\
         # TYPE ember_kv_pool_request_pages_max gauge\n\
         ember_kv_pool_request_pages_max ",
    );
    push_u64_str(&mut body, p.max_lease_pages as u64);
    body.push_str(
        "\n# HELP ember_kv_pool_requests_total Requests that took a page lease.\n\
         # TYPE ember_kv_pool_requests_total counter\n\
         ember_kv_pool_requests_total ",
    );
    push_u64_str(&mut body, p.leases);
    body.push_str(
        "\n# HELP ember_kv_pool_pages_leased_total Pages granted over all leases.\n\
         # TYPE ember_kv_pool_pages_leased_total counter\n\
         ember_kv_pool_pages_leased_total ",
    );
    push_u64_str(&mut body, p.pages_leased);
    body.push_str(
        "\n# HELP ember_kv_pool_exhausted_total Page leases refused for want of free pages (admission or decode growth).\n\
         # TYPE ember_kv_pool_exhausted_total counter\n\
         ember_kv_pool_exhausted_total ",
    );
    push_u64_str(&mut body, p.refusals);
    body.push_str(
        "\n# HELP ember_kv_pool_growth_ended_total Live lanes ended at length because the world could not fund their next page.\n\
         # TYPE ember_kv_pool_growth_ended_total counter\n\
         ember_kv_pool_growth_ended_total ",
    );
    push_u64_str(&mut body, m.kv_pool_growth_ended);
    if let Some((resident, reclaimable)) = readings.peer_block_cache_pages {
        body.push_str(
            "\n# HELP ember_dual_mode_peer_block_cache_pages Whole KV pages resident in the dual-mode follower peer block cache.\n\
             # TYPE ember_dual_mode_peer_block_cache_pages gauge\n\
             ember_dual_mode_peer_block_cache_pages ",
        );
        push_u64_str(&mut body, resident);
        body.push_str(
            "\n# HELP ember_dual_mode_peer_block_cache_reclaimable_pages Unpinned dual-mode peer block cache pages immediately reclaimable into the KV pool.\n\
             # TYPE ember_dual_mode_peer_block_cache_reclaimable_pages gauge\n\
             ember_dual_mode_peer_block_cache_reclaimable_pages ",
        );
        push_u64_str(&mut body, reclaimable);
    }
    body.push('\n');
    push_area02_telemetry_metrics(&mut body, m);
    if let Some(prefix) = prefix {
        push_prefix_metrics(&mut body, prefix, m);
    }
    push_hygiene_metrics(&mut body, hygiene);
    push_engram_resident_metrics(&mut body, resident);
    body
}

/// Append the post-ready lazy instantiation counter, one series per graph that
/// actually built. Unlike the admission classes this is not an invented zero:
/// the whole point is that a healthy boot has no series and the flat zero says
/// so, so a scrape can assert the name is present and the value is 0.
pub(crate) fn push_lazy_instantiation_metrics(
    body: &mut String,
    lazy: &std::collections::BTreeMap<String, u64>,
) {
    body.push_str(
        "# HELP ember_lazy_instantiations_total Graphs the request path instantiated after the boot finished seeding, by graph.\n\
         # TYPE ember_lazy_instantiations_total counter\n",
    );
    if lazy.is_empty() {
        body.push_str("ember_lazy_instantiations_total 0\n");
        return;
    }
    for (graph, count) in lazy {
        body.push_str("ember_lazy_instantiations_total{graph=\"");
        body.push_str(graph);
        body.push_str("\"} ");
        protocols::push_u64_str(body, *count);
        body.push('\n');
    }
}

/// `#2656`/`#2657`/`#2658`/`#2662` keep-alive, prefix-guard, continuation and
/// boot-quarantine telemetry. The counters are always emitted, including their
/// zero value on a boot that has not exercised the path.
fn push_area02_telemetry_metrics(body: &mut String, m: &Metrics) {
    use crate::protocols::push_u64_str;
    use std::sync::atomic::Ordering;
    let keep_alive = crate::world_proxy::keep_alive::keep_alive_metrics_snapshot();
    body.push_str(
        "# HELP ember_keep_alive_reused_total Client connections requeued for another request after a clean HTTP/1.1 keep-alive reply.\n\
         # TYPE ember_keep_alive_reused_total counter\n\
         ember_keep_alive_reused_total ",
    );
    push_u64_str(body, keep_alive.reused_total);
    body.push_str(
        "\n# HELP ember_keep_alive_connections_closed_total Keep-alive connections closed at the public world front edge instead of being reused.\n\
         # TYPE ember_keep_alive_connections_closed_total counter\n\
         ember_keep_alive_connections_closed_total ",
    );
    push_u64_str(body, keep_alive.connections_closed_total);
    body.push_str(
        "\n# HELP ember_prefix_guard_rejects_total Fail-fast prefix-cache guard requests refused with HTTP 409 prefix_cache_miss.\n\
         # TYPE ember_prefix_guard_rejects_total counter\n\
         ember_prefix_guard_rejects_total ",
    );
    push_u64_str(body, m.prefix_guard_rejects.load(Ordering::Relaxed));
    body.push_str(
        "\n# HELP ember_anchors_active Pinned continuation anchors currently active and protected from KV eviction.\n\
         # TYPE ember_anchors_active gauge\n\
         ember_anchors_active ",
    );
    push_u64_str(body, m.anchors_active.load(Ordering::Relaxed));
    body.push_str(
        "\n# HELP ember_continuations_delta_tokens_saved_total Prompt tokens avoided by /v1/continuations delta turn expansion.\n\
         # TYPE ember_continuations_delta_tokens_saved_total counter\n\
         ember_continuations_delta_tokens_saved_total ",
    );
    push_u64_str(
        body,
        m.continuations_delta_tokens_saved.load(Ordering::Relaxed),
    );
    body.push_str(
        "\n# HELP ember_continuations_stored_count Live /v1/continuations records currently stored.\n\
         # TYPE ember_continuations_stored_count gauge\n\
         ember_continuations_stored_count ",
    );
    push_u64_str(body, m.continuations_stored_count.load(Ordering::Relaxed));
    body.push_str(
        "\n# HELP ember_continuations_stored_bytes Deduplicated copy-on-write bytes currently stored by /v1/continuations.\n\
         # TYPE ember_continuations_stored_bytes gauge\n\
         ember_continuations_stored_bytes ",
    );
    push_u64_str(body, m.continuations_stored_bytes.load(Ordering::Relaxed));
    body.push_str(
        "\n# HELP ember_continuations_evictions_total Unpinned /v1/continuations records evicted by CRUD-ordered LRU.\n\
         # TYPE ember_continuations_evictions_total counter\n\
         ember_continuations_evictions_total ",
    );
    push_u64_str(body, m.continuations_evictions.load(Ordering::Relaxed));
    body.push_str(
        "\n# HELP ember_continuations_budget_rejects_total /v1/continuations creates or appends rejected with HTTP 400 due to pinned capacity or byte-budget exhaustion.\n\
         # TYPE ember_continuations_budget_rejects_total counter\n\
         ember_continuations_budget_rejects_total ",
    );
    push_u64_str(body, m.continuations_budget_rejects.load(Ordering::Relaxed));
    body.push_str(
        "\n# HELP ember_quarantined_unmapped_graphs_total Boot catalogue graphs quarantined because their rank arguments carried unmapped reservation pointers.\n\
         # TYPE ember_quarantined_unmapped_graphs_total counter\n\
         ember_quarantined_unmapped_graphs_total ",
    );
    push_u64_str(body, m.quarantined_unmapped_graphs.load(Ordering::Relaxed));
    body.push('\n');
}

/// The ten area-02 telemetry values shared by the direct and DOM JSON writers.
fn area02_telemetry_values(m: &Metrics) -> [(&'static str, u64); 10] {
    use std::sync::atomic::Ordering;
    let keep_alive = crate::world_proxy::keep_alive::keep_alive_metrics_snapshot();
    [
        ("ember_keep_alive_reused_total", keep_alive.reused_total),
        (
            "ember_keep_alive_connections_closed_total",
            keep_alive.connections_closed_total,
        ),
        (
            "ember_prefix_guard_rejects_total",
            m.prefix_guard_rejects.load(Ordering::Relaxed),
        ),
        (
            "ember_anchors_active",
            m.anchors_active.load(Ordering::Relaxed),
        ),
        (
            "ember_continuations_delta_tokens_saved_total",
            m.continuations_delta_tokens_saved.load(Ordering::Relaxed),
        ),
        (
            "ember_continuations_stored_count",
            m.continuations_stored_count.load(Ordering::Relaxed),
        ),
        (
            "ember_continuations_stored_bytes",
            m.continuations_stored_bytes.load(Ordering::Relaxed),
        ),
        (
            "ember_continuations_evictions_total",
            m.continuations_evictions.load(Ordering::Relaxed),
        ),
        (
            "ember_continuations_budget_rejects_total",
            m.continuations_budget_rejects.load(Ordering::Relaxed),
        ),
        (
            "ember_quarantined_unmapped_graphs_total",
            m.quarantined_unmapped_graphs.load(Ordering::Relaxed),
        ),
    ]
}

/// Append the two serving-latency histograms. Both are always present: a
/// throughput harness needs them from the first scrape, and an all-zero
/// histogram is a truthful "no request yet", not a missing surface.
pub(crate) fn push_latency_histograms(body: &mut String, m: &Metrics) {
    push_histogram_labeled(
        body,
        "ember_time_to_first_token_seconds",
        "Seconds from request admission to the first published token (the lane TTFT; \
         the client's first-token wait is this plus ember_request_queue_wait_seconds).",
        &m.time_to_first_token_seconds,
        &TTFT_BUCKET_LABELS,
    );
    push_histogram_labeled(
        body,
        "ember_inter_token_seconds",
        "Seconds between two consecutive published tokens.",
        &m.inter_token_seconds,
        &ITL_BUCKET_LABELS,
    );
    push_histogram_labeled(
        body,
        "ember_decode_lanes",
        "Lanes in one decode round (a dense step or a speculative round).",
        &m.decode_lanes,
        &DECODE_LANE_BUCKET_LABELS,
    );
    push_histogram_labeled(
        body,
        "ember_round_tokens",
        "Tokens one decode round committed (a dense round counts one per launched lane, \
         including a lane whose publication was settled stale; a speculative round its \
         verified prefix and target token).",
        &m.round_tokens,
        &ROUND_TOKEN_BUCKET_LABELS,
    );
    push_histogram_labeled(
        body,
        "ember_step_prefill_turns",
        "Prefill launches in one wave start or continuous boundary.",
        &m.step_prefill_turns,
        &STEP_PREFILL_TURN_BUCKET_LABELS,
    );
    push_histogram_labeled(
        body,
        "ember_step_stall_us",
        "Microseconds of admission, plan, staging and commit before one decode step.",
        &m.step_stall_us,
        &STEP_STALL_BUCKET_LABELS_US,
    );
    push_histogram_labeled(
        body,
        "ember_request_queue_wait_seconds",
        "Seconds one finished request waited, from arrival to admission.",
        &m.request_queue_wait_seconds,
        &QUEUE_WAIT_BUCKET_LABELS,
    );
    push_histogram_labeled(
        body,
        "ember_request_prefill_seconds",
        "Seconds one request's whole prefill ladder took.",
        &m.request_prefill_seconds,
        &REQUEST_PREFILL_BUCKET_LABELS,
    );
    push_histogram_labeled(
        body,
        "ember_request_prefill_tokens_per_second",
        "Prefill tokens per second for one request.",
        &m.request_prefill_tokens_per_second,
        &REQUEST_TOKENS_PER_SECOND_BUCKET_LABELS,
    );
    push_histogram_labeled(
        body,
        "ember_request_decode_tokens_per_second",
        "Decode tokens per second for one request, after its first token.",
        &m.request_decode_tokens_per_second,
        &REQUEST_TOKENS_PER_SECOND_BUCKET_LABELS,
    );
    push_histogram_labeled(
        body,
        "ember_request_cached_tokens",
        "Prompt tokens one request restored from the session cache.",
        &m.request_cached_tokens,
        &REQUEST_CACHED_TOKEN_BUCKET_LABELS,
    );
    push_histogram_labeled(
        body,
        "ember_request_duration_seconds",
        "Seconds from arrival to the last published token (queue + TTFT + decode).",
        &m.request_duration_seconds,
        &REQUEST_DURATION_BUCKET_LABELS,
    );
    push_histogram_labeled(
        body,
        "ember_request_prompt_tokens",
        "Prompt tokens one request admitted, cached or prefilled.",
        &m.request_prompt_tokens,
        &REQUEST_PROMPT_TOKEN_BUCKET_LABELS,
    );
    push_histogram_labeled(
        body,
        "ember_request_completion_tokens",
        "Tokens one request published.",
        &m.request_completion_tokens,
        &REQUEST_COMPLETION_TOKEN_BUCKET_LABELS,
    );
    push_histogram_labeled(
        body,
        "ember_request_cached_share",
        "Restored share of one request's prompt (cached / prompt).",
        &m.request_cached_share,
        &REQUEST_CACHED_SHARE_BUCKET_LABELS,
    );
    push_histogram_labeled(
        body,
        "ember_request_max_tokens",
        "Output budget one request asked for (absent when it named none).",
        &m.request_max_tokens,
        &REQUEST_MAX_TOKENS_BUCKET_LABELS,
    );
    push_histogram_labeled(
        body,
        "ember_step_device_seconds",
        "Seconds of graph execution in one decode step or speculative round, \
         launch-gate wait excluded.",
        &m.step_device_seconds,
        &STEP_DEVICE_BUCKET_LABELS,
    );
    push_histogram_labeled(
        body,
        "ember_step_idle_seconds",
        "Seconds no graph executed between the previous step's completion and this \
         sampled step's launch event (async staging copies and the non-overlapped \
         part of the launch-gate wait are included).",
        &m.step_idle_seconds,
        &STEP_IDLE_BUCKET_LABELS,
    );
    push_histogram_labeled(
        body,
        "ember_step_collective_wait_seconds",
        "Host seconds one sampled step's launch waited at the world launch gate for \
         its peers (the per-step rank collective; near zero when no gate is installed).",
        &m.step_collective_wait_seconds,
        &STEP_COLLECTIVE_WAIT_BUCKET_LABELS,
    );
    body.push_str(
        "# HELP ember_decode_step_lanes Lanes in the most recent decode round, as of the \
         published snapshot.\n\
         # TYPE ember_decode_step_lanes gauge\n\
         ember_decode_step_lanes ",
    );
    protocols::push_u64_str(body, m.decode_step_lanes);
    body.push_str(
        "\n# HELP ember_decode_rounds_per_second Measured decode rounds per second, cumulative \
         since boot: measured rounds divided by the summed measured round spans (an untimed \
         round is in neither term; idle is not a round; not an instantaneous rate).\n\
         # TYPE ember_decode_rounds_per_second gauge\n\
         ember_decode_rounds_per_second ",
    );
    protocols::push_f64_fixed6_str(body, decode_rounds_per_second(m));
    body.push_str(
        "\n# HELP ember_decode_rounds_total Successful world decode rounds by the live lane \
         count at the round's start: `1` or `more`. A failed round is in neither.\n\
         # TYPE ember_decode_rounds_total counter\n",
    );
    for (lanes, count) in ["1", "more"].iter().zip(m.round_lane_total) {
        body.push_str("ember_decode_rounds_total{lanes=\"");
        body.push_str(lanes);
        body.push_str("\"} ");
        protocols::push_u64_str(body, count);
        body.push('\n');
    }
    body.push_str(
        "# HELP ember_decode_rounds_queued_total Of ember_decode_rounds_total, the rounds \
         whose frame was prepared during the previous round's device window (a device-queued \
         round or one taken from a staged successor), so the round itself paid no staging \
         host time.\n\
         # TYPE ember_decode_rounds_queued_total counter\n",
    );
    for (lanes, count) in ["1", "more"].iter().zip(m.round_queued) {
        body.push_str("ember_decode_rounds_queued_total{lanes=\"");
        body.push_str(lanes);
        body.push_str("\"} ");
        protocols::push_u64_str(body, count);
        body.push('\n');
    }
    body.push_str(
        "# HELP ember_decode_rounds_serial_total Of ember_decode_rounds_total, the rounds \
         that staged their own frame at their boundary. The class sums are total minus \
         queued.\n\
         # TYPE ember_decode_rounds_serial_total counter\n",
    );
    for (class, lanes) in ["1", "more"].iter().enumerate() {
        let count: u64 = m.round_serial_by_reason[class].iter().sum();
        body.push_str("ember_decode_rounds_serial_total{lanes=\"");
        body.push_str(lanes);
        body.push_str("\"} ");
        protocols::push_u64_str(body, count);
        body.push('\n');
    }
    body.push_str(
        "# HELP ember_decode_rounds_serial_by_reason_total Of \
         ember_decode_rounds_serial_total, by why the round staged its own frame. The reason \
         tokens are the one-lane queue refusal codes; `first` is a turn's first round and \
         `dense_lane` a non-speculative step.\n\
         # TYPE ember_decode_rounds_serial_by_reason_total counter\n",
    );
    for (class, lanes) in ["1", "more"].iter().enumerate() {
        for (reason, count) in QueueRefusal::ALL
            .iter()
            .zip(m.round_serial_by_reason[class])
        {
            body.push_str("ember_decode_rounds_serial_by_reason_total{lanes=\"");
            body.push_str(lanes);
            body.push_str("\",reason=\"");
            body.push_str(reason.token());
            body.push_str("\"} ");
            protocols::push_u64_str(body, count);
            body.push('\n');
        }
    }
    body.push_str(
        "# HELP ember_step_collective_wait_share Share of the last complete sampled step's \
         interval spent waiting at the world launch gate (near zero when no gate is \
         installed).\n\
         # TYPE ember_step_collective_wait_share gauge\n\
         ember_step_collective_wait_share ",
    );
    protocols::push_f64_display_str(body, m.step_collective_wait_share);
    body.push('\n');
    push_admission_class_metrics(body, &m.admission_classes);
}

/// The three admission classes are always present, zero before the first
/// cohort: a replay reads a delta, and a missing series is indistinguishable
/// from a class the boot never uses.
pub(crate) fn push_admission_class_metrics(
    body: &mut String,
    classes: &std::collections::BTreeMap<&'static str, u64>,
) {
    body.push_str(
        "# HELP ember_admission_class_total Generation lanes the dispatcher classified into an admission cohort, by class.\n\
         # TYPE ember_admission_class_total counter\n",
    );
    for class in ["initial", "join", "single"] {
        let count = classes.get(class).copied().unwrap_or(0);
        body.push_str("ember_admission_class_total{class=\"");
        body.push_str(class);
        body.push_str("\"} ");
        protocols::push_u64_str(body, count);
        body.push('\n');
    }
}

fn push_histogram_labeled<const N: usize>(
    body: &mut String,
    name: &str,
    help: &str,
    histogram: &Histogram<N>,
    labels: &[&str; N],
) {
    body.push_str("# HELP ");
    body.push_str(name);
    body.push(' ');
    body.push_str(help);
    body.push_str("\n# TYPE ");
    body.push_str(name);
    body.push_str(" histogram\n");
    for (&count, &label) in histogram.buckets.iter().zip(labels) {
        body.push_str(name);
        body.push_str("_bucket{le=\"");
        body.push_str(label);
        body.push_str("\"} ");
        protocols::push_u64_str(body, count);
        body.push('\n');
    }
    body.push_str(name);
    body.push_str("_bucket{le=\"+Inf\"} ");
    protocols::push_u64_str(body, histogram.count);
    body.push('\n');
    body.push_str(name);
    body.push_str("_sum ");
    protocols::push_f64_display_str(body, histogram.sum);
    body.push('\n');
    body.push_str(name);
    body.push_str("_count ");
    protocols::push_u64_str(body, histogram.count);
    body.push('\n');
}

#[cfg(test)]
pub(crate) fn push_histogram<const N: usize>(
    body: &mut String,
    name: &str,
    help: &str,
    histogram: &Histogram<N>,
    bounds: &[f64; N],
) {
    let _ = write!(body, "# HELP {name} {help}\n# TYPE {name} histogram\n");
    for (count, bound) in histogram.buckets.iter().zip(bounds) {
        let _ = writeln!(body, "{name}_bucket{{le=\"{bound}\"}} {count}");
    }
    let _ = write!(
        body,
        "{name}_bucket{{le=\"+Inf\"}} {}\n{name}_sum {}\n{name}_count {}\n",
        histogram.count, histogram.sum, histogram.count
    );
}

/// Append the hygiene counters. These are `Serving`'s counters, not the pool's,
/// so a static-window boot reports its clears too. `off` omits the series
/// entirely: the default document carries no hygiene section, and a zero
/// counter on `off` would otherwise imply a clear happened.
pub(crate) fn push_hygiene_metrics(body: &mut String, h: HygieneCounters) {
    if !h.active {
        return;
    }
    body.push_str(
        "# HELP ember_kv_pages_cleared_total KV pages cleared before a later owner's first use.\n\
         # TYPE ember_kv_pages_cleared_total counter\n\
         ember_kv_pages_cleared_total ",
    );
    protocols::push_u64_str(body, h.pages_cleared_on_reuse);
    body.push_str(
        "\n# HELP ember_kv_alias_pages_cleared_total KV pages cleared when a snapshot alias was released.\n\
         # TYPE ember_kv_alias_pages_cleared_total counter\n\
         ember_kv_alias_pages_cleared_total ",
    );
    protocols::push_u64_str(body, h.alias_pages_cleared);
    body.push_str(
        "\n# HELP ember_kv_reserved_pages Physical page ids withheld from request leases.\n\
         # TYPE ember_kv_reserved_pages gauge\n\
         ember_kv_reserved_pages ",
    );
    protocols::push_u64_str(body, h.reserved_pages as u64);
    body.push('\n');
}

/// Append the Engram gather series (aggregated across all registered local
/// ranks when running in a multi-rank world). Absent without full delivery.
#[allow(dead_code)]
pub(crate) fn push_engram_gather_metrics(body: &mut String, m: &Metrics) {
    let Some(snapshot) = EngramGatherSnapshot::from_metrics(m) else {
        return;
    };
    push_engram_gather_snapshot(body, &snapshot);
}

fn push_engram_gather_snapshot(body: &mut String, gather: &EngramGatherSnapshot) {
    push_histogram_labeled(
        body,
        "ember_engram_gather_seconds",
        "Seconds one Engram mailbox worker spent gathering a job's rows from the plane.",
        &gather.histogram,
        &crate::engram_delivery::ENGRAM_GATHER_BUCKET_LABELS,
    );
    body.push_str(
        "# HELP ember_engram_gather_seconds_max Slowest Engram row gather since boot.\n\
         # TYPE ember_engram_gather_seconds_max gauge\n\
         ember_engram_gather_seconds_max ",
    );
    protocols::push_f64_display_str(body, gather.max_seconds);
    body.push_str(
        "\n# HELP ember_engram_gather_rows_total Rows the Engram mailbox workers gathered.\n\
         # TYPE ember_engram_gather_rows_total counter\n\
         ember_engram_gather_rows_total ",
    );
    protocols::push_u64_str(body, gather.rows);
    body.push_str(
        "\n# HELP ember_engram_gather_major_faults_total Major page faults the Engram mailbox workers took inside a gather (an evicted plane page read from disk).\n\
         # TYPE ember_engram_gather_major_faults_total counter\n\
         ember_engram_gather_major_faults_total ",
    );
    protocols::push_u64_str(body, gather.major_faults);
    body.push('\n');
}

/// Append the Engram residency series. A boot that installed no plan renders
/// nothing: `active` is false for an Engram-less or static boot, and a zero
/// series there would imply a pass that never existed. A skipped warm is
/// active and reports its `skipped-*` state, so "not warming" and "warming"
/// are distinguishable without a second series.
pub(crate) fn push_engram_resident_metrics(body: &mut String, resident: EngramResidentCounters) {
    crate::engram_resident::append_text(body, resident);
}

/// Append the PX4 prefix series. Names are the canonical `docs/96` ones; the
/// labelled `ember_prefix_refusals_total{reason=...}` is how a typed media
/// bypass or refusal is visible without inventing a counter.
pub(crate) fn push_prefix_metrics(body: &mut String, p: &PrefixMetricsView, m: &Metrics) {
    use crate::protocols::{push_f64_fixed6_str, push_i64_str, push_u64_str};
    let counters = &p.counters;
    body.push_str(
        "# HELP ember_prefix_hits_total Confirmed prefix restores.\n\
         # TYPE ember_prefix_hits_total counter\n\
         ember_prefix_hits_total ",
    );
    push_u64_str(body, counters.hits);
    body.push_str(
        "\n# HELP ember_prefix_misses_total Completed full prefills with no confirmed restore.\n\
         # TYPE ember_prefix_misses_total counter\n\
         ember_prefix_misses_total ",
    );
    push_u64_str(body, counters.misses);
    body.push_str(
        "\n# HELP ember_prefix_stores_total Entries the store actually inserted.\n\
         # TYPE ember_prefix_stores_total counter\n\
         ember_prefix_stores_total ",
    );
    push_u64_str(body, counters.stores);
    body.push_str(
        "\n# HELP ember_prefix_evictions_total Prefix evictions: capacity policy, idle-pressure admission and decode growth.\n\
         # TYPE ember_prefix_evictions_total counter\n\
         ember_prefix_evictions_total ",
    );
    push_u64_str(body, counters.evictions);
    body.push_str(
        "\n# HELP ember_prefix_invalidations_total Entries invalidated by an overwrite of their stored bytes or snapshot state.\n\
         # TYPE ember_prefix_invalidations_total counter\n\
         ember_prefix_invalidations_total ",
    );
    push_u64_str(body, counters.invalidations);
    body.push_str(
        "\n# HELP ember_prefix_releases_total Admissions abandoned without executing work.\n\
         # TYPE ember_prefix_releases_total counter\n\
         ember_prefix_releases_total ",
    );
    push_u64_str(body, counters.releases);
    body.push_str(
        "\n# HELP ember_prefix_hook_faults_total Lifecycle events refused by the hook.\n\
         # TYPE ember_prefix_hook_faults_total counter\n\
         ember_prefix_hook_faults_total ",
    );
    push_u64_str(body, counters.hook_faults);
    body.push_str(
        "\n# HELP ember_prefix_refused_restores_total Restore hits refused after a bad state-transfer completion row.\n\
         # TYPE ember_prefix_refused_restores_total counter\n\
         ember_prefix_refused_restores_total ",
    );
    push_u64_str(body, m.prefix_refused_restores);
    body.push_str(
        "\n# HELP ember_session_delete_released_total Explicit DELETE /v1/sessions/{id} requests that reclaimed cached KV state.\n\
         # TYPE ember_session_delete_released_total counter\n\
         ember_session_delete_released_total ",
    );
    push_u64_str(body, m.session_delete_released);
    body.push_str(
        "\n# HELP ember_session_delete_entries_total Resident prefix checkpoints reclaimed by DELETE /v1/sessions/{id}.\n\
         # TYPE ember_session_delete_entries_total counter\n\
         ember_session_delete_entries_total ",
    );
    push_u64_str(body, m.session_delete_entries);
    body.push_str(
        "\n# HELP ember_session_delete_pages_freed_total Whole KV pages freed by DELETE /v1/sessions/{id}.\n\
         # TYPE ember_session_delete_pages_freed_total counter\n\
         ember_session_delete_pages_freed_total ",
    );
    push_u64_str(body, m.session_delete_pages_freed);
    body.push_str(
        "\n# HELP ember_prefix_refused_snapshots_total Snapshot checkpoints a refused state-transfer row suppressed (one per rank that drops the boundary).\n\
         # TYPE ember_prefix_refused_snapshots_total counter\n\
         ember_prefix_refused_snapshots_total ",
    );
    push_u64_str(body, m.prefix_refused_snapshots);
    body.push_str(
        "\n# HELP ember_mtp_prefill_ladders_total Text MTP prefill ladders staged (fresh, restored or full hit).\n\
         # TYPE ember_mtp_prefill_ladders_total counter\n\
         ember_mtp_prefill_ladders_total ",
    );
    push_u64_str(body, m.mtp_prefill_ladders);
    body.push_str(
        "\n# HELP ember_mtp_prefill_closing_rungs_total Staged text MTP prefill ladders that prefill again after their store snapshot (the split's closing rung).\n\
         # TYPE ember_mtp_prefill_closing_rungs_total counter\n\
         ember_mtp_prefill_closing_rungs_total ",
    );
    push_u64_str(body, m.mtp_prefill_closing_rungs);
    body.push_str(
        "\n# HELP ember_prefix_bypass_total Administrative cache bypasses.\n\
         # TYPE ember_prefix_bypass_total counter\n\
         ember_prefix_bypass_total ",
    );
    push_u64_str(body, counters.bypasses);
    body.push_str(
        "\n# HELP ember_prefix_reused_tokens_total Tokens in confirmed restored spans.\n\
         # TYPE ember_prefix_reused_tokens_total counter\n\
         ember_prefix_reused_tokens_total ",
    );
    push_u64_str(body, counters.reused_tokens);
    body.push_str(
        "\n# HELP ember_prefix_reused_pages_total Whole KV pages in confirmed restored spans.\n\
         # TYPE ember_prefix_reused_pages_total counter\n\
         ember_prefix_reused_pages_total ",
    );
    push_u64_str(body, counters.reused_pages);
    body.push_str(
        "\n# HELP ember_prefix_live_entries Restorable cache entries.\n\
         # TYPE ember_prefix_live_entries gauge\n\
         ember_prefix_live_entries ",
    );
    push_u64_str(body, p.entries);
    body.push_str(
        "\n# HELP ember_prefix_pages_live Whole KV pages resident in the cache.\n\
         # TYPE ember_prefix_pages_live gauge\n\
         ember_prefix_pages_live ",
    );
    push_u64_str(body, p.pages_live);
    body.push_str(
        "\n# HELP ember_prefix_pinned_pages Pages pinned by an in-flight restore.\n\
         # TYPE ember_prefix_pinned_pages gauge\n\
         ember_prefix_pinned_pages ",
    );
    push_u64_str(body, p.pinned_pages);
    body.push_str(
        "\n# HELP ember_prefix_tickets_live Open prefix admissions.\n\
         # TYPE ember_prefix_tickets_live gauge\n\
         ember_prefix_tickets_live ",
    );
    push_u64_str(body, p.tickets_live);
    body.push_str(
        "\n# HELP ember_prefix_tickets_tracked Tickets retained in the lifecycle registry (open plus bounded closed tombstones).\n\
         # TYPE ember_prefix_tickets_tracked gauge\n\
         ember_prefix_tickets_tracked ",
    );
    push_u64_str(body, p.tickets_tracked);
    body.push_str(
        "\n# HELP ember_snapshot_rows_reserved Snapshot rows reserved by live requests but not yet published.\n\
         # TYPE ember_snapshot_rows_reserved gauge\n\
         ember_snapshot_rows_reserved ",
    );
    push_u64_str(body, p.snapshot_rows_reserved);
    body.push_str(
        "\n# HELP ember_snapshot_backing_pages Unique KV pool page ids excluded by owned snapshots (live cached rows plus in-flight reserved snapshot rows).\n\
         # TYPE ember_snapshot_backing_pages gauge\n\
         ember_snapshot_backing_pages ",
    );
    push_u64_str(body, p.snapshot_backing_pages);
    body.push_str(
        "\n# HELP ember_prefix_cache_bytes Bytes resident in the cache.\n\
         # TYPE ember_prefix_cache_bytes gauge\n\
         ember_prefix_cache_bytes ",
    );
    push_u64_str(body, p.cache_bytes);
    body.push_str(
        "\n# HELP ember_reply_rows_stored_total Decode-end reply rows stored by the automatic reply-continuation path.\n\
         # TYPE ember_reply_rows_stored_total counter\n\
         ember_reply_rows_stored_total ",
    );
    push_u64_str(body, m.reply_rows_stored);
    body.push_str(
        "\n# HELP ember_reply_tokens_stored_total Reply tokens held by stored decode-end rows.\n\
         # TYPE ember_reply_tokens_stored_total counter\n\
         ember_reply_tokens_stored_total ",
    );
    push_u64_str(body, m.reply_tokens_stored);
    body.push_str(
        "\n# HELP ember_reply_rows_skipped_total Finished speculative lanes that stored no reply row.\n\
         # TYPE ember_reply_rows_skipped_total counter\n\
         ember_reply_rows_skipped_total ",
    );
    push_u64_str(body, m.reply_rows_skipped);
    body.push_str(
        "\n# HELP ember_reply_rows_refused_total Reply snapshots whose completion row was refused.\n\
         # TYPE ember_reply_rows_refused_total counter\n\
         ember_reply_rows_refused_total ",
    );
    push_u64_str(body, m.reply_rows_refused);
    body.push_str(
        "\n# HELP ember_reply_rows_skipped_by_reason_total Finished speculative lanes that stored no reply row, by the reason the `Reply.` warn line names (reasons seen since boot).\n\
         # TYPE ember_reply_rows_skipped_by_reason_total counter\n",
    );
    for (reason, count) in &m.reply_skips_by_reason {
        body.push_str("ember_reply_rows_skipped_by_reason_total{reason=\"");
        body.push_str(reason);
        body.push_str("\"} ");
        push_u64_str(body, *count);
        body.push('\n');
    }
    body.push_str(
        "# HELP ember_reply_rows_continued_total Continued reply leaves made the conversation's exact boundary: takeover of the parent's row at admission, or fold at finish.\n\
         # TYPE ember_reply_rows_continued_total counter\n\
         ember_reply_rows_continued_total{how=\"takeover\"} ",
    );
    push_u64_str(body, m.reply_rows_taken_over);
    body.push_str("\nember_reply_rows_continued_total{how=\"fold\"} ");
    push_u64_str(body, m.reply_rows_folded);
    body.push_str(
        "\n# HELP ember_reply_snapshot_seconds_total Scheduler-thread time keeping finished lanes' reply rows.\n\
         # TYPE ember_reply_snapshot_seconds_total counter\n\
         ember_reply_snapshot_seconds_total ",
    );
    push_f64_fixed6_str(body, m.reply_snapshot_us as f64 / 1e6);
    body.push_str(
        "\n# HELP ember_reply_rows_evicted_total Reply leaves removed, by the path that took them (other: released by a path that names none).\n\
         # TYPE ember_reply_rows_evicted_total counter\n",
    );
    for (reason, count) in reply_evictions(counters) {
        body.push_str("ember_reply_rows_evicted_total{reason=\"");
        body.push_str(reason);
        body.push_str("\"} ");
        push_u64_str(body, count);
        body.push('\n');
    }
    body.push_str(
        "# HELP ember_prefix_rows_evicted_total Chain rows released under cache pressure, by kind (reply_leaf: a reply-continuation decode-end leaf; exact_boundary: another turn boundary; shared_head: a chain head). A merge counts the interior it released.\n\
         # TYPE ember_prefix_rows_evicted_total counter\n",
    );
    for kind in ROW_EVICTION_KINDS {
        body.push_str("ember_prefix_rows_evicted_total{kind=\"");
        body.push_str(kind);
        body.push_str("\"} ");
        push_u64_str(body, counters.row_evictions.get(kind).copied().unwrap_or(0));
        body.push('\n');
    }
    body.push_str(
        "# HELP ember_prefix_rows_evicted_unused_total Of ember_prefix_rows_evicted_total, rows no restore ever admitted from since their store.\n\
         # TYPE ember_prefix_rows_evicted_unused_total counter\n",
    );
    for kind in ROW_EVICTION_KINDS {
        body.push_str("ember_prefix_rows_evicted_unused_total{kind=\"");
        body.push_str(kind);
        body.push_str("\"} ");
        push_u64_str(
            body,
            counters
                .row_evictions_unused
                .get(kind)
                .copied()
                .unwrap_or(0),
        );
        body.push('\n');
    }
    if let Some(tier) = p.overflow {
        body.push_str(
            "# HELP ember_snapshot_overflow_rows Virtual rows resident in the Ember overflow tier, by kind.\n\
             # TYPE ember_snapshot_overflow_rows gauge\n\
             ember_snapshot_overflow_rows{kind=\"exact\"} ",
        );
        push_i64_str(body, tier.resident_exact);
        body.push_str("\nember_snapshot_overflow_rows{kind=\"reply\"} ");
        push_i64_str(body, tier.resident_reply);
        body.push_str(
            "\n# HELP ember_snapshot_overflow_rows_capacity The Ember overflow tier's rows after any free-memory clamp, device and pinned host rows together.\n\
             # TYPE ember_snapshot_overflow_rows_capacity gauge\n\
             ember_snapshot_overflow_rows_capacity ",
        );
        push_i64_str(body, tier.rows);
        body.push_str(
            "\n# HELP ember_snapshot_overflow_declared_rows The automatic overflow tier's requested device rows; declared minus the device capacity is the clamp.\n\
             # TYPE ember_snapshot_overflow_declared_rows gauge\n\
             ember_snapshot_overflow_declared_rows ",
        );
        push_i64_str(body, tier.declared);
        body.push_str(
            "\n# HELP ember_snapshot_overflow_host_rows_capacity Of the overflow tier's rows, those in pinned host memory.\n\
             # TYPE ember_snapshot_overflow_host_rows_capacity gauge\n\
             ember_snapshot_overflow_host_rows_capacity ",
        );
        push_i64_str(body, tier.host_rows);
        body.push_str(
            "\n# HELP ember_snapshot_overflow_host_rows Virtual rows resident in the overflow tier's pinned host rows, both kinds.\n\
             # TYPE ember_snapshot_overflow_host_rows gauge\n\
             ember_snapshot_overflow_host_rows ",
        );
        push_i64_str(body, tier.resident_host);
        body.push_str(
            "\n# HELP ember_snapshot_overflow_no_scratch_total Reply stores that found no transfer row for their snapshot.\n\
             # TYPE ember_snapshot_overflow_no_scratch_total counter\n\
             ember_snapshot_overflow_no_scratch_total{direction=\"store\"} ",
        );
        push_u64_str(body, tier.no_scratch_stores);
        body.push_str(
            "\n# HELP ember_snapshot_overflow_demotions_total Exact checkpoints the full hot tier moved into the overflow tier instead of evicting.\n\
             # TYPE ember_snapshot_overflow_demotions_total counter\n\
             ember_snapshot_overflow_demotions_total ",
        );
        push_u64_str(body, tier.demotions);
        body.push_str(
            "\n# HELP ember_snapshot_overflow_host_demotions_total Of the demotions, those copied into a pinned host row.\n\
             # TYPE ember_snapshot_overflow_host_demotions_total counter\n\
             ember_snapshot_overflow_host_demotions_total ",
        );
        push_u64_str(body, tier.host_demotions);
        body.push_str(
            "\n# HELP ember_snapshot_overflow_restores_total Restores staged from an overflow row, by kind.\n\
             # TYPE ember_snapshot_overflow_restores_total counter\n\
             ember_snapshot_overflow_restores_total{kind=\"exact\"} ",
        );
        push_u64_str(body, tier.restores_exact);
        body.push_str("\nember_snapshot_overflow_restores_total{kind=\"reply\"} ");
        push_u64_str(body, tier.restores_reply);
        body.push_str(
            "\n# HELP ember_snapshot_overflow_host_restores_total Of the restores, those copied back from a pinned host row.\n\
             # TYPE ember_snapshot_overflow_host_restores_total counter\n\
             ember_snapshot_overflow_host_restores_total ",
        );
        push_u64_str(body, tier.host_restores);
        body.push_str(
            "\n# HELP ember_snapshot_overflow_evicted_total Demoted exact checkpoints the full overflow tier gave up for a newer demotion.\n\
             # TYPE ember_snapshot_overflow_evicted_total counter\n\
             ember_snapshot_overflow_evicted_total{kind=\"exact\"} ",
        );
        push_u64_str(body, tier.evicted_exact);
        body.push_str(
            "\n# HELP ember_snapshot_overflow_scratch_admissions_total Fresh admissions that found every hot-tier row reserved or pinned and ran on a scratch row (no checkpoint) instead of a 503.\n\
             # TYPE ember_snapshot_overflow_scratch_admissions_total counter\n\
             ember_snapshot_overflow_scratch_admissions_total ",
        );
        push_u64_str(body, tier.scratch_admissions);
        body.push('\n');
    }
    if let Some(capacity) = p.pages_capacity {
        body.push_str(
            "# HELP ember_prefix_pages_capacity Whole KV pages this boot mapped.\n\
             # TYPE ember_prefix_pages_capacity gauge\n\
             ember_prefix_pages_capacity ",
        );
        push_u64_str(body, capacity);
        body.push('\n');
    }
    if let Some(capacity) = p.cache_bytes_capacity {
        body.push_str(
            "# HELP ember_prefix_cache_bytes_capacity Mapped cache-plane bytes.\n\
             # TYPE ember_prefix_cache_bytes_capacity gauge\n\
             ember_prefix_cache_bytes_capacity ",
        );
        push_u64_str(body, capacity);
        body.push('\n');
    }
    if p.session_cache {
        body.push_str(
            "# HELP ember_session_cache_admission_hits_total Requests admitted with a block-index prefix hit.\n\
             # TYPE ember_session_cache_admission_hits_total counter\n\
             ember_session_cache_admission_hits_total ",
        );
        push_u64_str(body, m.session_admission_hits);
        body.push_str(
            "\n# TYPE ember_session_cache_admission_misses_total counter\n\
             ember_session_cache_admission_misses_total ",
        );
        push_u64_str(body, m.session_admission_misses);
        body.push_str(
            "\n# TYPE ember_session_cache_hit_tokens_total counter\n\
             ember_session_cache_hit_tokens_total ",
        );
        push_u64_str(body, m.session_hit_tokens);
        body.push_str(
            "\n# TYPE ember_session_cache_miss_tokens_total counter\n\
             ember_session_cache_miss_tokens_total ",
        );
        push_u64_str(body, m.session_miss_tokens);
        body.push_str(
            "\n# TYPE ember_session_cache_suffix_tokens_total counter\n\
             ember_session_cache_suffix_tokens_total ",
        );
        push_u64_str(body, m.session_suffix_tokens);
        body.push_str(
            "\n# TYPE ember_session_cache_index_builds_total counter\n\
             ember_session_cache_index_builds_total ",
        );
        push_u64_str(body, m.session_index_builds);
        body.push_str(
            "\n# TYPE ember_session_cache_extensions_total counter\n\
             ember_session_cache_extensions_total ",
        );
        push_u64_str(body, m.session_extensions);
        body.push_str(
            "\n# TYPE ember_session_cache_extension_tokens_total counter\n\
             ember_session_cache_extension_tokens_total ",
        );
        push_u64_str(body, m.session_extension_tokens);
        body.push_str(
            "\n# TYPE ember_session_cache_extension_pages_total counter\n\
             ember_session_cache_extension_pages_total ",
        );
        push_u64_str(body, m.session_extension_pages);
        body.push_str(
            "\n# TYPE ember_session_cache_extension_refusals_total counter\n\
             ember_session_cache_extension_refusals_total ",
        );
        push_u64_str(body, m.session_extension_refusals);
        body.push_str(
            "\n# HELP ember_session_cache_row_reuses_total Hits admitted on their entry's own snapshot row.\n\
             # TYPE ember_session_cache_row_reuses_total counter\n\
             ember_session_cache_row_reuses_total ",
        );
        push_u64_str(body, m.session_row_reuses);
        body.push_str(
            "\n# HELP ember_session_cache_row_reuse_invalidations_total Entries invalidated because a reused row's request did not commit the extension.\n\
             # TYPE ember_session_cache_row_reuse_invalidations_total counter\n\
             ember_session_cache_row_reuse_invalidations_total ",
        );
        push_u64_str(body, m.session_row_reuse_invalidations);
        body.push_str(
            "\n# TYPE ember_session_cache_shared_reads_total counter\n\
             ember_session_cache_shared_reads_total ",
        );
        push_u64_str(body, m.session_shared_reads);
        body.push_str(
            "\n# TYPE ember_session_cache_replaced_total counter\n\
             ember_session_cache_replaced_total ",
        );
        push_u64_str(body, m.session_replaced);
        body.push_str(
            "\n# TYPE ember_session_cache_evictions_total counter\n\
             ember_session_cache_evictions_total ",
        );
        push_u64_str(body, m.session_evictions);
        body.push_str(
            "\n# HELP ember_session_cache_world_misses_total Requests a rank could restore but the world ran as a prefill.\n\
             # TYPE ember_session_cache_world_misses_total counter\n\
             ember_session_cache_world_misses_total ",
        );
        push_u64_str(body, m.session_world_misses);
        body.push_str(
            "\n# HELP ember_session_cache_true_hits_total Admission hits whose restore the world actually ran (hits - world misses).\n\
             # TYPE ember_session_cache_true_hits_total gauge\n\
             ember_session_cache_true_hits_total ",
        );
        push_u64_str(
            body,
            m.session_admission_hits
                .saturating_sub(m.session_world_misses),
        );
        body.push_str(
            "\n# HELP ember_session_cache_resident_tokens Resident token span across all entries.\n\
             # TYPE ember_session_cache_resident_tokens gauge\n\
             ember_session_cache_resident_tokens ",
        );
        push_u64_str(body, p.resident_tokens);
        body.push('\n');
        if !p.sessions.is_empty() {
            body.push_str("# TYPE ember_session_cache_session_tokens gauge\n");
            for &(slot, tokens) in &p.sessions {
                body.push_str("ember_session_cache_session_tokens{slot=\"");
                push_i64_str(body, slot);
                body.push_str("\"} ");
                push_u64_str(body, tokens);
                body.push('\n');
            }
        }
        push_session_store_suppressed_metrics(body, &m.session_store_suppressed);
    }
    // Stable, sorted label order (`BTreeMap`), one series per reason that
    // actually occurred. A zero is never invented for a reason nobody hit; an
    // empty map emits the flat zero so the metric name is still present.
    if counters.refusals.is_empty() {
        body.push_str("ember_prefix_refusals_total 0\n");
    } else {
        for (reason, count) in &counters.refusals {
            body.push_str("ember_prefix_refusals_total{reason=\"");
            body.push_str(reason);
            body.push_str("\"} ");
            push_u64_str(body, *count);
            body.push('\n');
        }
    }
}

/// The labels `ember_reply_rows_evicted_total` names, in its series order.
/// `superseded`, `reply_row`, `capacity`, `budget` and `idle` are also in
/// `ember_prefix_evictions_total`; `ring`, `lease` and `invalidated` are also
/// in `ember_prefix_invalidations_total`.
const REPLY_EVICTION_REASONS: [&str; 8] = [
    "superseded",
    "reply_row",
    "ring",
    "lease",
    "capacity",
    "budget",
    "idle",
    "invalidated",
];

/// Every reply-eviction series, zeros included, so a card can subtract two
/// scrapes label by label. `other` is every released reply leaf no named path
/// counted (`ember_reply_rows_evicted_total` sums to the leaves released).
fn reply_evictions(
    counters: &crate::prefix_hook::PrefixMetrics,
) -> impl Iterator<Item = (&'static str, u64)> + '_ {
    let named: u64 = counters.reply_evictions.values().sum();
    REPLY_EVICTION_REASONS
        .into_iter()
        .map(|reason| {
            let count = counters.reply_evictions.get(reason).copied().unwrap_or(0);
            (reason, count)
        })
        .chain(std::iter::once((
            "other",
            counters.reply_released.saturating_sub(named),
        )))
}

/// The kinds `ember_prefix_rows_evicted_total{kind}` names, in its series
/// order (the `CachedPrefix::row_kind` labels).
pub(crate) const ROW_EVICTION_KINDS: [&str; 3] = ["reply_leaf", "exact_boundary", "shared_head"];

/// Age buckets for the row-release histograms ([`RowReleaseAges`]): ages
/// `0`, `1`, `2-3`, `4-7`, `8-15`, `16-31`, `32+` (the last bucket is open).
pub(crate) const ROW_AGE_BUCKETS: usize = 7;

/// The inclusive lower edges of [`RowReleaseAges`]' buckets 1..`.
const ROW_AGE_EDGES: [u64; ROW_AGE_BUCKETS - 1] = [1, 2, 4, 8, 16, 32];

/// The histogram bucket an age of `age` ring allocations or finished turns
/// falls in.
pub(crate) fn row_age_bucket(age: u64) -> usize {
    ROW_AGE_EDGES.iter().filter(|&&edge| age >= edge).count()
}

/// Where a chain row's age landed when cache pressure released it, split by
/// whether a restore ever admitted from it (`unused` / `used`). Replay
/// diagnostics for the stored-never-used account (docs/1049-reply-continue.md
/// §3): never published; the ladder report reads a window's account as the
/// difference of two snapshots.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct RowReleaseAges {
    pub unused_alloc: [u64; ROW_AGE_BUCKETS],
    pub used_alloc: [u64; ROW_AGE_BUCKETS],
    pub unused_turns: [u64; ROW_AGE_BUCKETS],
    pub used_turns: [u64; ROW_AGE_BUCKETS],
}

impl RowReleaseAges {
    /// Record one released row of `kind`: `ever_hit` picks the half, the
    /// ages pick the buckets. Unstamped rows (fixtures, a store older than
    /// the clocks) record nothing.
    pub(crate) fn record(
        ages: &mut std::collections::BTreeMap<&'static str, RowReleaseAges>,
        kind: &'static str,
        ever_hit: bool,
        age: Option<(u64, u64)>,
    ) {
        let Some((alloc, turns)) = age else {
            return;
        };
        let entry = ages.entry(kind).or_default();
        let (alloc_bucket, turns_bucket) = (row_age_bucket(alloc), row_age_bucket(turns));
        match ever_hit {
            false => {
                entry.unused_alloc[alloc_bucket] += 1;
                entry.unused_turns[turns_bucket] += 1;
            }
            true => {
                entry.used_alloc[alloc_bucket] += 1;
                entry.used_turns[turns_bucket] += 1;
            }
        }
    }
}

/// Append the decode-gate degrade counter by reason. Every reason is emitted,
/// zero included: the reasons are a closed set, and a card check reads the
/// series before and after a run without a missing-series case.
fn push_gate_degrade_reasons(body: &mut String, by_reason: &[u64; 4]) {
    body.push_str(
        "# HELP ember_gate_degraded_by_reason_total Completed decode-gate degradations by why the ranks' intended work differed (counted once, by rank 0).\n\
         # TYPE ember_gate_degraded_by_reason_total counter\n",
    );
    for (reason, &count) in crate::rank_group::DegradeReason::ALL.iter().zip(by_reason) {
        body.push_str("ember_gate_degraded_by_reason_total{reason=\"");
        body.push_str(reason.token());
        body.push_str("\"} ");
        protocols::push_u64_str(body, count);
        body.push('\n');
    }
}

/// Append the session-store suppression counter, one series per reason that
/// actually occurred. The map is empty when the session cache is off, and the
/// caller does not emit the series at all then; an empty map on a session boot
/// emits the flat zero so a scrape always names the metric.
pub(crate) fn push_session_store_suppressed_metrics(
    body: &mut String,
    suppressed: &std::collections::BTreeMap<&'static str, u64>,
) {
    body.push_str(
        "# HELP ember_session_store_suppressed_total Session-cache stores suppressed after a completed full prefill, by reason.\n\
         # TYPE ember_session_store_suppressed_total counter\n",
    );
    if suppressed.is_empty() {
        body.push_str("ember_session_store_suppressed_total 0\n");
        return;
    }
    for (reason, &count) in suppressed {
        body.push_str("ember_session_store_suppressed_total{reason=\"");
        body.push_str(reason);
        body.push_str("\"} ");
        protocols::push_u64_str(body, count);
        body.push('\n');
    }
}

/// Split before decoding so escaped delimiters stay inside their component.
/// The world front and the rank must agree on which request to reject.
fn metrics_format(query: &str) -> Option<std::borrow::Cow<'_, str>> {
    fn component(raw: &str) -> std::borrow::Cow<'_, str> {
        if raw.contains('%') {
            std::borrow::Cow::Owned(percent_decode(raw))
        } else {
            std::borrow::Cow::Borrowed(raw)
        }
    }

    query.split('&').find_map(|pair| {
        let (name, value) = pair.split_once('=')?;
        (component(name) == "format").then(|| component(value))
    })
}

/// Which `/metrics` document this request asked for. `format` is authoritative;
/// `Accept` only chooses when no explicit format is present. An unknown explicit
/// format is an error, not a fallback.
pub(crate) fn metrics_wants_json(query: &str, headers: &str) -> std::result::Result<bool, String> {
    if let Some(format) = metrics_format(query) {
        return match format.as_ref() {
            "json" => Ok(true),
            "prometheus" => Ok(false),
            other => Err(format!(
                "unsupported metrics format {other:?}; use json or prometheus"
            )),
        };
    }
    // The reference ranks `application/json` against `text/plain` by their
    // quality values and keeps the earlier range on a tie; no ranking means the
    // Prometheus text document.
    let accept = headers.lines().find_map(|line| {
        let (field, value) = line.split_once(':')?;
        field
            .trim()
            .eq_ignore_ascii_case("accept")
            .then(|| value.trim())
    });
    let mut selected = (0.0f32, false);
    for range in accept.unwrap_or_default().split(',') {
        let mut parameters = range.split(';');
        let media = parameters.next().unwrap_or_default().trim();
        let json = if media.eq_ignore_ascii_case("application/json") {
            true
        } else if media.eq_ignore_ascii_case("text/plain") {
            false
        } else {
            continue;
        };
        let quality = parameters
            .find_map(|parameter| {
                let (name, value) = parameter.split_once('=')?;
                name.trim()
                    .eq_ignore_ascii_case("q")
                    .then(|| value.trim().parse::<f32>().ok())
                    .flatten()
            })
            .unwrap_or(1.0);
        if quality > selected.0 {
            selected = (quality, json);
        }
    }
    Ok(selected.1)
}

/// The JSON snapshot `/metrics?format=json` returns. It carries the same
/// counters as the Prometheus document, under the same names, so a client can
/// switch formats without a separate schema.
#[cfg(test)]
pub(crate) fn metrics_json(m: &Metrics, pool: Option<&PagePool>) -> serde_json::Value {
    metrics_json_full(m, pool, None)
}

/// The JSON document with the prefix series. Keys are the same names as the
/// Prometheus series; a labelled counter is written in exposition form
/// (`name{reason="code"}`), which the acceptance reader accepts for both
/// formats.
#[cfg(test)]
pub(crate) fn metrics_json_full(
    m: &Metrics,
    pool: Option<&PagePool>,
    prefix: Option<&PrefixMetricsView>,
) -> serde_json::Value {
    metrics_json_full_with_front(m, pool, prefix, front::metrics())
}

pub(crate) fn metrics_json_serving(
    m: &Metrics,
    pool: Option<&PagePool>,
    prefix: Option<&PrefixMetricsView>,
    hygiene: HygieneCounters,
    resident: EngramResidentCounters,
) -> serde_json::Value {
    metrics_json_full_with_front_and_hygiene(m, pool, prefix, hygiene, front::metrics(), resident)
}

/// The JSON form of [`metrics_body_serving_with_summary`].
pub(crate) fn metrics_json_serving_with_summary(
    m: &Metrics,
    pool: Option<&PagePool>,
    prefix: Option<&PrefixMetricsView>,
    hygiene: HygieneCounters,
    resident: EngramResidentCounters,
    summary: Option<&PlannerSummary>,
) -> serde_json::Value {
    let mut body = metrics_json_serving(m, pool, prefix, hygiene, resident);
    if let Some(summary) = summary {
        summary.render_json(&mut body);
    }
    body
}

/// The JSON form of [`metrics_body_serving_with_summaries`].
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn metrics_json_serving_with_summaries(
    m: &Metrics,
    pool: Option<&PagePool>,
    prefix: Option<&PrefixMetricsView>,
    hygiene: HygieneCounters,
    resident: EngramResidentCounters,
    summary: Option<&PlannerSummary>,
    perf: Option<&DevicePerfSummary>,
) -> serde_json::Value {
    let mut body = metrics_json_serving_with_summary(m, pool, prefix, hygiene, resident, summary);
    if let Some(perf) = perf {
        perf.render_json(&mut body);
    }
    body
}

/// Direct zero-DOM JSON string form of [`metrics_json_serving_with_summaries`],
/// matching `metrics_json_serving_with_summaries(...).to_string()` byte-for-byte
/// without building an intermediate `serde_json::Map` DOM.
pub(crate) fn metrics_json_string_serving_with_summaries(
    m: &Metrics,
    pool: Option<&PagePool>,
    prefix: Option<&PrefixMetricsView>,
    hygiene: HygieneCounters,
    resident: EngramResidentCounters,
    summary: Option<&PlannerSummary>,
    perf: Option<&DevicePerfSummary>,
) -> String {
    let readings = MetricsLiveReadings::capture(m);
    let mut out = String::with_capacity(12 * 1024);
    out.push('{');
    let has_fields = write_metrics_json_fields_with_readings(
        &mut out,
        m,
        &readings,
        pool.map(PagePool::stats),
        prefix,
        hygiene,
        front::metrics(),
        resident,
    );
    let has_fields = match summary {
        Some(summary) => summary.write_json_entries(&mut out, has_fields),
        None => has_fields,
    };
    if let Some(perf) = perf {
        perf.write_json_entries(&mut out, has_fields);
    }
    out.push('}');
    out
}

/// Render both the zero-DOM JSON string and the `serde_json::Value` DOM from a
/// single captured `(MetricsLiveReadings, FrontMetrics)` snapshot so parallel
/// tests mutating process-global gauges (`ember_connections_active`,
/// `PENDING_JOBS`, `ADMISSION_WAVES`) cannot cause false parity mismatches.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_metrics_json_parity_pair(
    m: &Metrics,
    pool: Option<&PagePool>,
    prefix: Option<&PrefixMetricsView>,
    hygiene: HygieneCounters,
    resident: EngramResidentCounters,
    summary: Option<&PlannerSummary>,
    perf: Option<&DevicePerfSummary>,
) -> (String, serde_json::Value) {
    let readings = MetricsLiveReadings::capture(m);
    let front = front::metrics();
    let pool_stats = pool.map(PagePool::stats);

    let mut out = String::with_capacity(12 * 1024);
    out.push('{');
    let has_fields = write_metrics_json_fields_with_readings(
        &mut out, m, &readings, pool_stats, prefix, hygiene, front, resident,
    );
    let has_fields = match summary {
        Some(summary) => summary.write_json_entries(&mut out, has_fields),
        None => has_fields,
    };
    if let Some(perf) = perf {
        perf.write_json_entries(&mut out, has_fields);
    }
    out.push('}');

    let mut dom = render_metrics_json_with_readings(
        m, &readings, pool_stats, prefix, hygiene, front, resident,
    );
    if let Some(summary) = summary {
        summary.render_json(&mut dom);
    }
    if let Some(perf) = perf {
        perf.render_json(&mut dom);
    }
    (out, dom)
}

#[allow(clippy::too_many_arguments)]
fn write_metrics_json_fields_with_readings(
    out: &mut String,
    m: &Metrics,
    readings: &MetricsLiveReadings,
    pool_stats: Option<ember_core::page_pool::PagePoolStats>,
    prefix: Option<&PrefixMetricsView>,
    hygiene: HygieneCounters,
    front: front::FrontMetrics,
    resident: EngramResidentCounters,
) -> bool {
    use crate::protocols::{
        push_i64_str, push_json_f64_str, push_json_str, push_json_str_body, push_u64_str,
    };
    let errors = m.errors + readings.malformed_reads;

    out.push_str("\"ember_requests_total\":");
    push_u64_str(out, m.requests);
    out.push_str(",\"ember_prompt_tokens_total\":");
    push_u64_str(out, m.prompt_tokens);
    out.push_str(",\"ember_completion_tokens_total\":");
    push_u64_str(out, m.completion_tokens);
    out.push_str(",\"ember_cached_tokens_total\":");
    push_u64_str(out, m.cached_tokens);
    out.push_str(",\"ember_image_requests_total\":");
    push_u64_str(out, m.image_requests);
    out.push_str(",\"ember_errors_total\":");
    push_u64_str(out, errors);
    out.push_str(",\"ember_active_requests\":");
    push_u64_str(out, readings.active_requests);
    out.push_str(",\"ember_active_decode_lanes\":");
    push_u64_str(out, readings.active_decode_lanes);
    out.push_str(",\"ember_queued_prefill_lanes\":");
    push_u64_str(
        out,
        readings
            .active_prefill_lanes
            .saturating_add(readings.pending_jobs as u64),
    );
    out.push_str(",\"ember_offline_completions_total\":");
    push_u64_str(out, m.offline_completions);
    out.push_str(",\"ember_admission_generation_regressions_total\":");
    push_u64_str(out, m.admission_generation_regressions);
    out.push_str(",\"ember_prefill_seconds\":");
    push_json_f64_str(out, m.prefill_seconds);
    out.push_str(",\"ember_decode_seconds\":");
    push_json_f64_str(out, m.decode_seconds);
    out.push_str(",\"ember_time_to_first_token_seconds_count\":");
    push_u64_str(out, m.time_to_first_token_seconds.count);
    out.push_str(",\"ember_time_to_first_token_seconds_sum\":");
    push_json_f64_str(out, m.time_to_first_token_seconds.sum);
    out.push_str(",\"ember_inter_token_seconds_count\":");
    push_u64_str(out, m.inter_token_seconds.count);
    out.push_str(",\"ember_inter_token_seconds_sum\":");
    push_json_f64_str(out, m.inter_token_seconds.sum);
    out.push_str(",\"ember_decode_lanes_count\":");
    push_u64_str(out, m.decode_lanes.count);
    out.push_str(",\"ember_decode_lanes_sum\":");
    push_json_f64_str(out, m.decode_lanes.sum);
    out.push_str(",\"ember_step_prefill_turns_count\":");
    push_u64_str(out, m.step_prefill_turns.count);
    out.push_str(",\"ember_step_prefill_turns_sum\":");
    push_json_f64_str(out, m.step_prefill_turns.sum);
    out.push_str(",\"ember_step_stall_us_count\":");
    push_u64_str(out, m.step_stall_us.count);
    out.push_str(",\"ember_step_stall_us_sum\":");
    push_json_f64_str(out, m.step_stall_us.sum);
    out.push_str(",\"ember_request_queue_wait_seconds_count\":");
    push_u64_str(out, m.request_queue_wait_seconds.count);
    out.push_str(",\"ember_request_queue_wait_seconds_sum\":");
    push_json_f64_str(out, m.request_queue_wait_seconds.sum);
    out.push_str(",\"ember_request_prefill_seconds_count\":");
    push_u64_str(out, m.request_prefill_seconds.count);
    out.push_str(",\"ember_request_prefill_seconds_sum\":");
    push_json_f64_str(out, m.request_prefill_seconds.sum);
    out.push_str(",\"ember_request_prefill_tokens_per_second_count\":");
    push_u64_str(out, m.request_prefill_tokens_per_second.count);
    out.push_str(",\"ember_request_prefill_tokens_per_second_sum\":");
    push_json_f64_str(out, m.request_prefill_tokens_per_second.sum);
    out.push_str(",\"ember_request_decode_tokens_per_second_count\":");
    push_u64_str(out, m.request_decode_tokens_per_second.count);
    out.push_str(",\"ember_request_decode_tokens_per_second_sum\":");
    push_json_f64_str(out, m.request_decode_tokens_per_second.sum);
    out.push_str(",\"ember_request_cached_tokens_count\":");
    push_u64_str(out, m.request_cached_tokens.count);
    out.push_str(",\"ember_request_cached_tokens_sum\":");
    push_json_f64_str(out, m.request_cached_tokens.sum);
    out.push_str(",\"ember_decode_step_lanes\":");
    push_u64_str(out, m.decode_step_lanes);
    out.push_str(",\"ember_queue_rejections_total\":");
    push_u64_str(out, readings.queue_rejections);
    out.push_str(",\"ember_connection_rejections_total\":");
    push_u64_str(out, front.connection_rejections);
    out.push_str(",\"ember_connection_rejections_dropped_total\":");
    push_u64_str(out, front.connection_rejections_dropped);
    out.push_str(",\"ember_http_timeouts_total\":");
    push_u64_str(out, front.http_timeouts);
    out.push_str(",\"ember_admission_queue_depth\":");
    push_u64_str(out, readings.pending_jobs as u64);
    out.push_str(",\"ember_admission_waves_total\":");
    push_u64_str(out, readings.admission_waves);
    out.push_str(",\"ember_admission_wave_lanes_total\":");
    push_u64_str(out, readings.admission_wave_lanes);
    out.push_str(",\"ember_admission_waited_microseconds_total\":");
    push_u64_str(out, readings.admission_waited_us_total);
    out.push_str(",\"ember_admission_waited_microseconds_max\":");
    push_u64_str(out, readings.admission_waited_us_max);
    out.push_str(",\"ember_request_duration_seconds_count\":");
    push_u64_str(out, m.request_duration_seconds.count);
    out.push_str(",\"ember_request_duration_seconds_sum\":");
    push_json_f64_str(out, m.request_duration_seconds.sum);
    out.push_str(",\"ember_request_prompt_tokens_count\":");
    push_u64_str(out, m.request_prompt_tokens.count);
    out.push_str(",\"ember_request_prompt_tokens_sum\":");
    push_json_f64_str(out, m.request_prompt_tokens.sum);
    out.push_str(",\"ember_request_completion_tokens_count\":");
    push_u64_str(out, m.request_completion_tokens.count);
    out.push_str(",\"ember_request_completion_tokens_sum\":");
    push_json_f64_str(out, m.request_completion_tokens.sum);
    out.push_str(",\"ember_request_cached_share_count\":");
    push_u64_str(out, m.request_cached_share.count);
    out.push_str(",\"ember_request_cached_share_sum\":");
    push_json_f64_str(out, m.request_cached_share.sum);
    out.push_str(",\"ember_request_max_tokens_count\":");
    push_u64_str(out, m.request_max_tokens.count);
    out.push_str(",\"ember_request_max_tokens_sum\":");
    push_json_f64_str(out, m.request_max_tokens.sum);
    out.push_str(",\"ember_unauthorized_total\":");
    push_u64_str(out, m.unauthorized);
    for (name, value) in area02_telemetry_values(m) {
        out.push(',');
        push_json_str(out, name);
        out.push(':');
        push_u64_str(out, value);
    }
    if let Some(counters) = readings.journal_counters {
        for (name, _, value) in counters {
            out.push(',');
            push_json_str(out, name);
            out.push(':');
            push_u64_str(out, value);
        }
    }
    if m.token_usage.is_empty() {
        out.push_str(
            ",\"ember_token_requests_total\":0\
             ,\"ember_token_prompt_tokens_total\":0\
             ,\"ember_token_completion_tokens_total\":0\
             ,\"ember_token_cached_tokens_total\":0",
        );
    } else {
        for (name, usage) in &m.token_usage {
            out.push_str(",\"ember_token_requests_total{token=\\\"");
            push_json_str_body(out, name);
            out.push_str("\\\"}\":");
            push_u64_str(out, usage.requests);
            out.push_str(",\"ember_token_prompt_tokens_total{token=\\\"");
            push_json_str_body(out, name);
            out.push_str("\\\"}\":");
            push_u64_str(out, usage.prompt_tokens);
            out.push_str(",\"ember_token_completion_tokens_total{token=\\\"");
            push_json_str_body(out, name);
            out.push_str("\\\"}\":");
            push_u64_str(out, usage.completion_tokens);
            out.push_str(",\"ember_token_cached_tokens_total{token=\\\"");
            push_json_str_body(out, name);
            out.push_str("\\\"}\":");
            push_u64_str(out, usage.cached_tokens);
        }
    }
    super::phase_metrics::write_json_fields(
        out,
        m,
        readings.phase,
        readings.dual_mode,
        readings.wide_rebalance,
    );
    out.push_str(",\"ember_gate_degraded_total\":");
    push_u64_str(out, m.gate_degraded_total);
    out.push_str(",\"ember_round_tokens_count\":");
    push_u64_str(out, m.round_tokens.count);
    out.push_str(",\"ember_round_tokens_sum\":");
    push_json_f64_str(out, m.round_tokens.sum);
    out.push_str(",\"ember_decode_rounds_per_second\":");
    push_json_f64_str(out, decode_rounds_per_second(m));
    for (class, lanes) in ["1", "more"].iter().enumerate() {
        out.push_str(",\"ember_decode_rounds_total{lanes=\\\"");
        out.push_str(lanes);
        out.push_str("\\\"}\":");
        push_u64_str(out, m.round_lane_total[class]);
        out.push_str(",\"ember_decode_rounds_queued_total{lanes=\\\"");
        out.push_str(lanes);
        out.push_str("\\\"}\":");
        push_u64_str(out, m.round_queued[class]);
        let serial: u64 = m.round_serial_by_reason[class].iter().sum();
        out.push_str(",\"ember_decode_rounds_serial_total{lanes=\\\"");
        out.push_str(lanes);
        out.push_str("\\\"}\":");
        push_u64_str(out, serial);
        for (reason, count) in QueueRefusal::ALL
            .iter()
            .zip(m.round_serial_by_reason[class])
        {
            out.push_str(",\"ember_decode_rounds_serial_by_reason_total{lanes=\\\"");
            out.push_str(lanes);
            out.push_str("\\\",reason=\\\"");
            out.push_str(reason.token());
            out.push_str("\\\"}\":");
            push_u64_str(out, count);
        }
    }
    for (reason, count) in crate::rank_group::DegradeReason::ALL
        .iter()
        .zip(m.gate_degraded_by_reason)
    {
        out.push_str(",\"ember_gate_degraded_by_reason_total{reason=\\\"");
        out.push_str(reason.token());
        out.push_str("\\\"}\":");
        push_u64_str(out, count);
    }
    out.push_str(",\"ember_step_device_seconds_count\":");
    push_u64_str(out, m.step_device_seconds.count);
    out.push_str(",\"ember_step_device_seconds_sum\":");
    push_json_f64_str(out, m.step_device_seconds.sum);
    out.push_str(",\"ember_step_idle_seconds_count\":");
    push_u64_str(out, m.step_idle_seconds.count);
    out.push_str(",\"ember_step_idle_seconds_sum\":");
    push_json_f64_str(out, m.step_idle_seconds.sum);
    out.push_str(",\"ember_step_collective_wait_seconds_count\":");
    push_u64_str(out, m.step_collective_wait_seconds.count);
    out.push_str(",\"ember_step_collective_wait_seconds_sum\":");
    push_json_f64_str(out, m.step_collective_wait_seconds.sum);
    out.push_str(",\"ember_step_collective_wait_share\":");
    push_json_f64_str(out, m.step_collective_wait_share);
    if front.unbounded {
        out.push_str(",\"ember_connections_active{limit=\\\"unbounded\\\"}\":");
    } else {
        out.push_str(",\"ember_connections_active\":");
    }
    push_u64_str(out, front.connections_active as u64);
    for class in ["initial", "join", "single"] {
        out.push_str(",\"ember_admission_class_total{class=\\\"");
        out.push_str(class);
        out.push_str("\\\"}\":");
        push_u64_str(out, m.admission_classes.get(class).copied().unwrap_or(0));
    }
    if m.lazy_instantiations.is_empty() {
        out.push_str(",\"ember_lazy_instantiations_total\":0");
    } else {
        for (graph, &count) in &m.lazy_instantiations {
            out.push_str(",\"ember_lazy_instantiations_total{graph=\\\"");
            push_json_str_body(out, graph);
            out.push_str("\\\"}\":");
            push_u64_str(out, count);
        }
    }
    if let Some(gather) = readings.engram_gather.as_ref() {
        let histogram = &gather.histogram;
        out.push_str(",\"ember_engram_gather_seconds_count\":");
        push_u64_str(out, histogram.count);
        out.push_str(",\"ember_engram_gather_seconds_sum\":");
        push_json_f64_str(out, histogram.sum);
        out.push_str(",\"ember_engram_gather_seconds_max\":");
        push_json_f64_str(out, gather.max_seconds);
        out.push_str(",\"ember_engram_gather_rows_total\":");
        push_u64_str(out, gather.rows);
        out.push_str(",\"ember_engram_gather_major_faults_total\":");
        push_u64_str(out, gather.major_faults);
    }
    if let Some(p) = pool_stats {
        out.push_str(",\"ember_kv_pool_capacity_pages\":");
        push_u64_str(out, p.capacity as u64);
        out.push_str(",\"ember_kv_pool_used_pages\":");
        push_u64_str(out, p.in_use as u64);
        out.push_str(",\"ember_kv_pool_free_pages\":");
        push_u64_str(out, p.free as u64);
        out.push_str(",\"ember_kv_pool_watermark_pages\":");
        push_u64_str(out, p.watermark as u64);
        out.push_str(",\"ember_kv_pool_request_pages_last\":");
        push_u64_str(out, p.last_lease_pages as u64);
        out.push_str(",\"ember_kv_pool_request_pages_max\":");
        push_u64_str(out, p.max_lease_pages as u64);
        out.push_str(",\"ember_kv_pool_requests_total\":");
        push_u64_str(out, p.leases);
        out.push_str(",\"ember_kv_pool_pages_leased_total\":");
        push_u64_str(out, p.pages_leased);
        out.push_str(",\"ember_kv_pool_exhausted_total\":");
        push_u64_str(out, p.refusals);
        out.push_str(",\"ember_kv_pool_growth_ended_total\":");
        push_u64_str(out, m.kv_pool_growth_ended);
        if let Some((resident, reclaimable)) = readings.peer_block_cache_pages {
            out.push_str(",\"ember_dual_mode_peer_block_cache_pages\":");
            push_u64_str(out, resident);
            out.push_str(",\"ember_dual_mode_peer_block_cache_reclaimable_pages\":");
            push_u64_str(out, reclaimable);
        }
    }
    if hygiene.active {
        out.push_str(",\"ember_kv_pages_cleared_total\":");
        push_u64_str(out, hygiene.pages_cleared_on_reuse);
        out.push_str(",\"ember_kv_alias_pages_cleared_total\":");
        push_u64_str(out, hygiene.alias_pages_cleared);
        out.push_str(",\"ember_kv_reserved_pages\":");
        push_u64_str(out, hygiene.reserved_pages as u64);
    }
    crate::engram_resident::append_json_fields(out, true, resident);
    if let Some(prefix) = prefix {
        let counters = &prefix.counters;
        out.push_str(",\"ember_prefix_hits_total\":");
        push_u64_str(out, counters.hits);
        out.push_str(",\"ember_prefix_misses_total\":");
        push_u64_str(out, counters.misses);
        out.push_str(",\"ember_prefix_stores_total\":");
        push_u64_str(out, counters.stores);
        out.push_str(",\"ember_prefix_evictions_total\":");
        push_u64_str(out, counters.evictions);
        out.push_str(",\"ember_prefix_invalidations_total\":");
        push_u64_str(out, counters.invalidations);
        out.push_str(",\"ember_prefix_releases_total\":");
        push_u64_str(out, counters.releases);
        out.push_str(",\"ember_prefix_hook_faults_total\":");
        push_u64_str(out, counters.hook_faults);
        out.push_str(",\"ember_prefix_refused_restores_total\":");
        push_u64_str(out, m.prefix_refused_restores);
        out.push_str(",\"ember_session_delete_released_total\":");
        push_u64_str(out, m.session_delete_released);
        out.push_str(",\"ember_session_delete_entries_total\":");
        push_u64_str(out, m.session_delete_entries);
        out.push_str(",\"ember_session_delete_pages_freed_total\":");
        push_u64_str(out, m.session_delete_pages_freed);
        out.push_str(",\"ember_prefix_refused_snapshots_total\":");
        push_u64_str(out, m.prefix_refused_snapshots);
        out.push_str(",\"ember_mtp_prefill_ladders_total\":");
        push_u64_str(out, m.mtp_prefill_ladders);
        out.push_str(",\"ember_mtp_prefill_closing_rungs_total\":");
        push_u64_str(out, m.mtp_prefill_closing_rungs);
        out.push_str(",\"ember_reply_rows_stored_total\":");
        push_u64_str(out, m.reply_rows_stored);
        out.push_str(",\"ember_reply_tokens_stored_total\":");
        push_u64_str(out, m.reply_tokens_stored);
        out.push_str(",\"ember_reply_rows_skipped_total\":");
        push_u64_str(out, m.reply_rows_skipped);
        for (reason, &count) in &m.reply_skips_by_reason {
            out.push_str(",\"ember_reply_rows_skipped_by_reason_total{reason=\\\"");
            push_json_str_body(out, reason);
            out.push_str("\\\"}\":");
            push_u64_str(out, count);
        }
        out.push_str(",\"ember_reply_rows_refused_total\":");
        push_u64_str(out, m.reply_rows_refused);
        out.push_str(",\"ember_reply_rows_continued_total{how=\\\"takeover\\\"}\":");
        push_u64_str(out, m.reply_rows_taken_over);
        out.push_str(",\"ember_reply_rows_continued_total{how=\\\"fold\\\"}\":");
        push_u64_str(out, m.reply_rows_folded);
        out.push_str(",\"ember_reply_snapshot_seconds_total\":");
        push_json_f64_str(out, m.reply_snapshot_us as f64 / 1e6);
        for (reason, count) in reply_evictions(counters) {
            out.push_str(",\"ember_reply_rows_evicted_total{reason=\\\"");
            out.push_str(reason);
            out.push_str("\\\"}\":");
            push_u64_str(out, count);
        }
        for kind in ROW_EVICTION_KINDS {
            out.push_str(",\"ember_prefix_rows_evicted_total{kind=\\\"");
            out.push_str(kind);
            out.push_str("\\\"}\":");
            push_u64_str(out, counters.row_evictions.get(kind).copied().unwrap_or(0));
            out.push_str(",\"ember_prefix_rows_evicted_unused_total{kind=\\\"");
            out.push_str(kind);
            out.push_str("\\\"}\":");
            push_u64_str(
                out,
                counters
                    .row_evictions_unused
                    .get(kind)
                    .copied()
                    .unwrap_or(0),
            );
        }
        out.push_str(",\"ember_prefix_bypass_total\":");
        push_u64_str(out, counters.bypasses);
        out.push_str(",\"ember_prefix_reused_tokens_total\":");
        push_u64_str(out, counters.reused_tokens);
        out.push_str(",\"ember_prefix_reused_pages_total\":");
        push_u64_str(out, counters.reused_pages);
        out.push_str(",\"ember_prefix_live_entries\":");
        push_u64_str(out, prefix.entries);
        out.push_str(",\"ember_prefix_pages_live\":");
        push_u64_str(out, prefix.pages_live);
        out.push_str(",\"ember_prefix_pinned_pages\":");
        push_u64_str(out, prefix.pinned_pages);
        out.push_str(",\"ember_prefix_tickets_live\":");
        push_u64_str(out, prefix.tickets_live);
        out.push_str(",\"ember_prefix_tickets_tracked\":");
        push_u64_str(out, prefix.tickets_tracked);
        out.push_str(",\"ember_snapshot_rows_reserved\":");
        push_u64_str(out, prefix.snapshot_rows_reserved);
        out.push_str(",\"ember_snapshot_backing_pages\":");
        push_u64_str(out, prefix.snapshot_backing_pages);
        out.push_str(",\"ember_prefix_cache_bytes\":");
        push_u64_str(out, prefix.cache_bytes);
        if let Some(capacity) = prefix.pages_capacity {
            out.push_str(",\"ember_prefix_pages_capacity\":");
            push_u64_str(out, capacity);
        }
        if let Some(capacity) = prefix.cache_bytes_capacity {
            out.push_str(",\"ember_prefix_cache_bytes_capacity\":");
            push_u64_str(out, capacity);
        }
        if counters.refusals.is_empty() {
            out.push_str(",\"ember_prefix_refusals_total\":0");
        } else {
            for (reason, &count) in &counters.refusals {
                out.push_str(",\"ember_prefix_refusals_total{reason=\\\"");
                push_json_str_body(out, reason);
                out.push_str("\\\"}\":");
                push_u64_str(out, count);
            }
        }
        if prefix.session_cache {
            out.push_str(",\"ember_session_cache_admission_hits_total\":");
            push_u64_str(out, m.session_admission_hits);
            out.push_str(",\"ember_session_cache_admission_misses_total\":");
            push_u64_str(out, m.session_admission_misses);
            out.push_str(",\"ember_session_cache_hit_tokens_total\":");
            push_u64_str(out, m.session_hit_tokens);
            out.push_str(",\"ember_session_cache_miss_tokens_total\":");
            push_u64_str(out, m.session_miss_tokens);
            out.push_str(",\"ember_session_cache_suffix_tokens_total\":");
            push_u64_str(out, m.session_suffix_tokens);
            out.push_str(",\"ember_session_cache_index_builds_total\":");
            push_u64_str(out, m.session_index_builds);
            out.push_str(",\"ember_session_cache_extensions_total\":");
            push_u64_str(out, m.session_extensions);
            out.push_str(",\"ember_session_cache_extension_tokens_total\":");
            push_u64_str(out, m.session_extension_tokens);
            out.push_str(",\"ember_session_cache_extension_pages_total\":");
            push_u64_str(out, m.session_extension_pages);
            out.push_str(",\"ember_session_cache_extension_refusals_total\":");
            push_u64_str(out, m.session_extension_refusals);
            out.push_str(",\"ember_session_cache_row_reuses_total\":");
            push_u64_str(out, m.session_row_reuses);
            out.push_str(",\"ember_session_cache_row_reuse_invalidations_total\":");
            push_u64_str(out, m.session_row_reuse_invalidations);
            out.push_str(",\"ember_session_cache_shared_reads_total\":");
            push_u64_str(out, m.session_shared_reads);
            out.push_str(",\"ember_session_cache_replaced_total\":");
            push_u64_str(out, m.session_replaced);
            out.push_str(",\"ember_session_cache_evictions_total\":");
            push_u64_str(out, m.session_evictions);
            out.push_str(",\"ember_session_cache_world_misses_total\":");
            push_u64_str(out, m.session_world_misses);
            out.push_str(",\"ember_session_cache_true_hits_total\":");
            push_u64_str(
                out,
                m.session_admission_hits
                    .saturating_sub(m.session_world_misses),
            );
            out.push_str(",\"ember_session_cache_resident_tokens\":");
            push_u64_str(out, prefix.resident_tokens);
            if prefix.sessions.windows(2).all(|w| w[0].0 < w[1].0) {
                for &(slot, tokens) in &prefix.sessions {
                    out.push_str(",\"ember_session_cache_session_tokens{slot=\\\"");
                    push_i64_str(out, slot);
                    out.push_str("\\\"}\":");
                    push_u64_str(out, tokens);
                }
            } else {
                // Preserve `IndexMap::insert` last-write-wins at first-seen
                // key position for any synthetic unsorted/duplicate slot slice.
                let mut seen: Vec<(i64, u64)> = Vec::with_capacity(prefix.sessions.len());
                for &(slot, tokens) in &prefix.sessions {
                    if let Some(existing) = seen.iter_mut().find(|(s, _)| *s == slot) {
                        existing.1 = tokens;
                    } else {
                        seen.push((slot, tokens));
                    }
                }
                for (slot, tokens) in seen {
                    out.push_str(",\"ember_session_cache_session_tokens{slot=\\\"");
                    push_i64_str(out, slot);
                    out.push_str("\\\"}\":");
                    push_u64_str(out, tokens);
                }
            }
            if m.session_store_suppressed.is_empty() {
                out.push_str(",\"ember_session_store_suppressed_total\":0");
            } else {
                for (reason, &count) in &m.session_store_suppressed {
                    out.push_str(",\"ember_session_store_suppressed_total{reason=\\\"");
                    push_json_str_body(out, reason);
                    out.push_str("\\\"}\":");
                    push_u64_str(out, count);
                }
            }
        }
        if let Some(tier) = prefix.overflow {
            out.push_str(",\"ember_snapshot_overflow_rows{kind=\\\"exact\\\"}\":");
            push_i64_str(out, tier.resident_exact);
            out.push_str(",\"ember_snapshot_overflow_rows{kind=\\\"reply\\\"}\":");
            push_i64_str(out, tier.resident_reply);
            out.push_str(",\"ember_snapshot_overflow_rows_capacity\":");
            push_i64_str(out, tier.rows);
            out.push_str(",\"ember_snapshot_overflow_declared_rows\":");
            push_i64_str(out, tier.declared);
            out.push_str(",\"ember_snapshot_overflow_host_rows_capacity\":");
            push_i64_str(out, tier.host_rows);
            out.push_str(",\"ember_snapshot_overflow_host_rows\":");
            push_i64_str(out, tier.resident_host);
            out.push_str(",\"ember_snapshot_overflow_no_scratch_total{direction=\\\"store\\\"}\":");
            push_u64_str(out, tier.no_scratch_stores);
            out.push_str(",\"ember_snapshot_overflow_demotions_total\":");
            push_u64_str(out, tier.demotions);
            out.push_str(",\"ember_snapshot_overflow_host_demotions_total\":");
            push_u64_str(out, tier.host_demotions);
            out.push_str(",\"ember_snapshot_overflow_restores_total{kind=\\\"exact\\\"}\":");
            push_u64_str(out, tier.restores_exact);
            out.push_str(",\"ember_snapshot_overflow_restores_total{kind=\\\"reply\\\"}\":");
            push_u64_str(out, tier.restores_reply);
            out.push_str(",\"ember_snapshot_overflow_host_restores_total\":");
            push_u64_str(out, tier.host_restores);
            out.push_str(",\"ember_snapshot_overflow_evicted_total{kind=\\\"exact\\\"}\":");
            push_u64_str(out, tier.evicted_exact);
            out.push_str(",\"ember_snapshot_overflow_scratch_admissions_total\":");
            push_u64_str(out, tier.scratch_admissions);
        }
    }
    true
}

/// The JSON document with an injected front view (see
/// [`metrics_body_full_with_front`]).
#[cfg(test)]
pub(crate) fn metrics_json_full_with_front(
    m: &Metrics,
    pool: Option<&PagePool>,
    prefix: Option<&PrefixMetricsView>,
    front: front::FrontMetrics,
) -> serde_json::Value {
    metrics_json_full_with_front_and_hygiene(
        m,
        pool,
        prefix,
        HygieneCounters::default(),
        front,
        EngramResidentCounters::default(),
    )
}

pub(crate) fn metrics_json_full_with_front_and_hygiene(
    m: &Metrics,
    pool: Option<&PagePool>,
    prefix: Option<&PrefixMetricsView>,
    hygiene: HygieneCounters,
    front: front::FrontMetrics,
    resident: EngramResidentCounters,
) -> serde_json::Value {
    let readings = MetricsLiveReadings::capture(m);
    render_metrics_json_with_readings(
        m,
        &readings,
        pool.map(PagePool::stats),
        prefix,
        hygiene,
        front,
        resident,
    )
}

fn render_metrics_json_with_readings(
    m: &Metrics,
    readings: &MetricsLiveReadings,
    pool_stats: Option<ember_core::page_pool::PagePoolStats>,
    prefix: Option<&PrefixMetricsView>,
    hygiene: HygieneCounters,
    front: front::FrontMetrics,
    resident: EngramResidentCounters,
) -> serde_json::Value {
    let errors = m.errors + readings.malformed_reads;
    let connections_active_metric = front::connections_active_metric(front);
    let mut map = serde_json::Map::with_capacity(192);
    let mut put = |key: &str, value: serde_json::Value| {
        map.insert(key.to_owned(), value);
    };
    put("ember_requests_total", m.requests.into());
    put("ember_prompt_tokens_total", m.prompt_tokens.into());
    put("ember_completion_tokens_total", m.completion_tokens.into());
    put("ember_cached_tokens_total", m.cached_tokens.into());
    put("ember_image_requests_total", m.image_requests.into());
    put("ember_errors_total", errors.into());
    put("ember_active_requests", readings.active_requests.into());
    put(
        "ember_active_decode_lanes",
        readings.active_decode_lanes.into(),
    );
    put(
        "ember_queued_prefill_lanes",
        readings
            .active_prefill_lanes
            .saturating_add(readings.pending_jobs as u64)
            .into(),
    );
    put(
        "ember_offline_completions_total",
        m.offline_completions.into(),
    );
    put(
        "ember_admission_generation_regressions_total",
        m.admission_generation_regressions.into(),
    );
    put("ember_prefill_seconds", m.prefill_seconds.into());
    put("ember_decode_seconds", m.decode_seconds.into());
    put(
        "ember_time_to_first_token_seconds_count",
        m.time_to_first_token_seconds.count.into(),
    );
    put(
        "ember_time_to_first_token_seconds_sum",
        m.time_to_first_token_seconds.sum.into(),
    );
    put(
        "ember_inter_token_seconds_count",
        m.inter_token_seconds.count.into(),
    );
    put(
        "ember_inter_token_seconds_sum",
        m.inter_token_seconds.sum.into(),
    );
    put("ember_decode_lanes_count", m.decode_lanes.count.into());
    put("ember_decode_lanes_sum", m.decode_lanes.sum.into());
    put(
        "ember_step_prefill_turns_count",
        m.step_prefill_turns.count.into(),
    );
    put(
        "ember_step_prefill_turns_sum",
        m.step_prefill_turns.sum.into(),
    );
    put("ember_step_stall_us_count", m.step_stall_us.count.into());
    put("ember_step_stall_us_sum", m.step_stall_us.sum.into());
    put(
        "ember_request_queue_wait_seconds_count",
        m.request_queue_wait_seconds.count.into(),
    );
    put(
        "ember_request_queue_wait_seconds_sum",
        m.request_queue_wait_seconds.sum.into(),
    );
    put(
        "ember_request_prefill_seconds_count",
        m.request_prefill_seconds.count.into(),
    );
    put(
        "ember_request_prefill_seconds_sum",
        m.request_prefill_seconds.sum.into(),
    );
    put(
        "ember_request_prefill_tokens_per_second_count",
        m.request_prefill_tokens_per_second.count.into(),
    );
    put(
        "ember_request_prefill_tokens_per_second_sum",
        m.request_prefill_tokens_per_second.sum.into(),
    );
    put(
        "ember_request_decode_tokens_per_second_count",
        m.request_decode_tokens_per_second.count.into(),
    );
    put(
        "ember_request_decode_tokens_per_second_sum",
        m.request_decode_tokens_per_second.sum.into(),
    );
    put(
        "ember_request_cached_tokens_count",
        m.request_cached_tokens.count.into(),
    );
    put(
        "ember_request_cached_tokens_sum",
        m.request_cached_tokens.sum.into(),
    );
    put("ember_decode_step_lanes", m.decode_step_lanes.into());
    put(
        "ember_queue_rejections_total",
        readings.queue_rejections.into(),
    );
    put(
        "ember_connection_rejections_total",
        front.connection_rejections.into(),
    );
    put(
        "ember_connection_rejections_dropped_total",
        front.connection_rejections_dropped.into(),
    );
    put("ember_http_timeouts_total", front.http_timeouts.into());
    put("ember_admission_queue_depth", readings.pending_jobs.into());
    put(
        "ember_admission_waves_total",
        readings.admission_waves.into(),
    );
    put(
        "ember_admission_wave_lanes_total",
        readings.admission_wave_lanes.into(),
    );
    put(
        "ember_admission_waited_microseconds_total",
        readings.admission_waited_us_total.into(),
    );
    put(
        "ember_admission_waited_microseconds_max",
        readings.admission_waited_us_max.into(),
    );
    put(
        "ember_request_duration_seconds_count",
        m.request_duration_seconds.count.into(),
    );
    put(
        "ember_request_duration_seconds_sum",
        m.request_duration_seconds.sum.into(),
    );
    put(
        "ember_request_prompt_tokens_count",
        m.request_prompt_tokens.count.into(),
    );
    put(
        "ember_request_prompt_tokens_sum",
        m.request_prompt_tokens.sum.into(),
    );
    put(
        "ember_request_completion_tokens_count",
        m.request_completion_tokens.count.into(),
    );
    put(
        "ember_request_completion_tokens_sum",
        m.request_completion_tokens.sum.into(),
    );
    put(
        "ember_request_cached_share_count",
        m.request_cached_share.count.into(),
    );
    put(
        "ember_request_cached_share_sum",
        m.request_cached_share.sum.into(),
    );
    put(
        "ember_request_max_tokens_count",
        m.request_max_tokens.count.into(),
    );
    put(
        "ember_request_max_tokens_sum",
        m.request_max_tokens.sum.into(),
    );
    put("ember_unauthorized_total", m.unauthorized.into());
    for (name, value) in area02_telemetry_values(m) {
        put(name, value.into());
    }
    if let Some(counters) = readings.journal_counters {
        for (name, _, value) in counters {
            put(name, value.into());
        }
    }
    if m.token_usage.is_empty() {
        for series in [
            "ember_token_requests_total",
            "ember_token_prompt_tokens_total",
            "ember_token_completion_tokens_total",
            "ember_token_cached_tokens_total",
        ] {
            put(series, 0u64.into());
        }
    } else {
        for (name, usage) in &m.token_usage {
            map.insert(
                format!("ember_token_requests_total{{token=\"{name}\"}}"),
                usage.requests.into(),
            );
            map.insert(
                format!("ember_token_prompt_tokens_total{{token=\"{name}\"}}"),
                usage.prompt_tokens.into(),
            );
            map.insert(
                format!("ember_token_completion_tokens_total{{token=\"{name}\"}}"),
                usage.completion_tokens.into(),
            );
            map.insert(
                format!("ember_token_cached_tokens_total{{token=\"{name}\"}}"),
                usage.cached_tokens.into(),
            );
        }
    }
    super::phase_metrics::render_json(
        &mut map,
        m,
        readings.phase,
        readings.dual_mode,
        readings.wide_rebalance,
    );
    map.insert(
        "ember_gate_degraded_total".to_owned(),
        m.gate_degraded_total.into(),
    );
    map.insert(
        "ember_round_tokens_count".to_owned(),
        m.round_tokens.count.into(),
    );
    map.insert(
        "ember_round_tokens_sum".to_owned(),
        m.round_tokens.sum.into(),
    );
    map.insert(
        "ember_decode_rounds_per_second".to_owned(),
        decode_rounds_per_second(m).into(),
    );
    for (class, lanes) in ["1", "more"].iter().enumerate() {
        map.insert(
            format!("ember_decode_rounds_total{{lanes=\"{lanes}\"}}"),
            m.round_lane_total[class].into(),
        );
        map.insert(
            format!("ember_decode_rounds_queued_total{{lanes=\"{lanes}\"}}"),
            m.round_queued[class].into(),
        );
        let serial: u64 = m.round_serial_by_reason[class].iter().sum();
        map.insert(
            format!("ember_decode_rounds_serial_total{{lanes=\"{lanes}\"}}"),
            serial.into(),
        );
        for (reason, count) in QueueRefusal::ALL
            .iter()
            .zip(m.round_serial_by_reason[class])
        {
            map.insert(
                format!(
                    "ember_decode_rounds_serial_by_reason_total{{lanes=\"{lanes}\",reason=\"{}\"}}",
                    reason.token()
                ),
                count.into(),
            );
        }
    }
    for (reason, count) in crate::rank_group::DegradeReason::ALL
        .iter()
        .zip(m.gate_degraded_by_reason)
    {
        map.insert(
            format!(
                "ember_gate_degraded_by_reason_total{{reason=\"{}\"}}",
                reason.token()
            ),
            count.into(),
        );
    }
    map.insert(
        "ember_step_device_seconds_count".to_owned(),
        m.step_device_seconds.count.into(),
    );
    map.insert(
        "ember_step_device_seconds_sum".to_owned(),
        m.step_device_seconds.sum.into(),
    );
    map.insert(
        "ember_step_idle_seconds_count".to_owned(),
        m.step_idle_seconds.count.into(),
    );
    map.insert(
        "ember_step_idle_seconds_sum".to_owned(),
        m.step_idle_seconds.sum.into(),
    );
    map.insert(
        "ember_step_collective_wait_seconds_count".to_owned(),
        m.step_collective_wait_seconds.count.into(),
    );
    map.insert(
        "ember_step_collective_wait_seconds_sum".to_owned(),
        m.step_collective_wait_seconds.sum.into(),
    );
    map.insert(
        "ember_step_collective_wait_share".to_owned(),
        m.step_collective_wait_share.into(),
    );
    map.insert(
        connections_active_metric.to_owned(),
        front.connections_active.into(),
    );
    for class in ["initial", "join", "single"] {
        map.insert(
            format!("ember_admission_class_total{{class=\"{class}\"}}"),
            m.admission_classes.get(class).copied().unwrap_or(0).into(),
        );
    }
    if m.lazy_instantiations.is_empty() {
        map.insert("ember_lazy_instantiations_total".to_owned(), 0u64.into());
    } else {
        for (graph, count) in &m.lazy_instantiations {
            map.insert(
                format!("ember_lazy_instantiations_total{{graph=\"{graph}\"}}"),
                (*count).into(),
            );
        }
    }
    if let Some(gather) = readings.engram_gather.as_ref() {
        let histogram = &gather.histogram;
        map.insert(
            "ember_engram_gather_seconds_count".to_owned(),
            histogram.count.into(),
        );
        map.insert(
            "ember_engram_gather_seconds_sum".to_owned(),
            histogram.sum.into(),
        );
        map.insert(
            "ember_engram_gather_seconds_max".to_owned(),
            gather.max_seconds.into(),
        );
        map.insert(
            "ember_engram_gather_rows_total".to_owned(),
            gather.rows.into(),
        );
        map.insert(
            "ember_engram_gather_major_faults_total".to_owned(),
            gather.major_faults.into(),
        );
    }
    if let Some(p) = pool_stats {
        map.insert("ember_kv_pool_capacity_pages".to_owned(), p.capacity.into());
        map.insert("ember_kv_pool_used_pages".to_owned(), p.in_use.into());
        map.insert("ember_kv_pool_free_pages".to_owned(), p.free.into());
        map.insert(
            "ember_kv_pool_watermark_pages".to_owned(),
            p.watermark.into(),
        );
        map.insert(
            "ember_kv_pool_request_pages_last".to_owned(),
            p.last_lease_pages.into(),
        );
        map.insert(
            "ember_kv_pool_request_pages_max".to_owned(),
            p.max_lease_pages.into(),
        );
        map.insert("ember_kv_pool_requests_total".to_owned(), p.leases.into());
        map.insert(
            "ember_kv_pool_pages_leased_total".to_owned(),
            p.pages_leased.into(),
        );
        map.insert(
            "ember_kv_pool_exhausted_total".to_owned(),
            p.refusals.into(),
        );
        map.insert(
            "ember_kv_pool_growth_ended_total".to_owned(),
            m.kv_pool_growth_ended.into(),
        );
        if let Some((resident, reclaimable)) = readings.peer_block_cache_pages {
            map.insert(
                "ember_dual_mode_peer_block_cache_pages".to_owned(),
                resident.into(),
            );
            map.insert(
                "ember_dual_mode_peer_block_cache_reclaimable_pages".to_owned(),
                reclaimable.into(),
            );
        }
    }
    if hygiene.active {
        map.insert(
            "ember_kv_pages_cleared_total".to_owned(),
            hygiene.pages_cleared_on_reuse.into(),
        );
        map.insert(
            "ember_kv_alias_pages_cleared_total".to_owned(),
            hygiene.alias_pages_cleared.into(),
        );
        map.insert(
            "ember_kv_reserved_pages".to_owned(),
            hygiene.reserved_pages.into(),
        );
    }
    let mut body = serde_json::Value::Object(map);
    crate::engram_resident::insert_json(&mut body, resident);
    if let Some(prefix) = prefix {
        let map = body
            .as_object_mut()
            .expect("metrics JSON body is always an object");
        let counters = &prefix.counters;
        map.insert("ember_prefix_hits_total".to_owned(), counters.hits.into());
        map.insert(
            "ember_prefix_misses_total".to_owned(),
            counters.misses.into(),
        );
        map.insert(
            "ember_prefix_stores_total".to_owned(),
            counters.stores.into(),
        );
        map.insert(
            "ember_prefix_evictions_total".to_owned(),
            counters.evictions.into(),
        );
        map.insert(
            "ember_prefix_invalidations_total".to_owned(),
            counters.invalidations.into(),
        );
        map.insert(
            "ember_prefix_releases_total".to_owned(),
            counters.releases.into(),
        );
        map.insert(
            "ember_prefix_hook_faults_total".to_owned(),
            counters.hook_faults.into(),
        );
        map.insert(
            "ember_prefix_refused_restores_total".to_owned(),
            m.prefix_refused_restores.into(),
        );
        map.insert(
            "ember_session_delete_released_total".to_owned(),
            m.session_delete_released.into(),
        );
        map.insert(
            "ember_session_delete_entries_total".to_owned(),
            m.session_delete_entries.into(),
        );
        map.insert(
            "ember_session_delete_pages_freed_total".to_owned(),
            m.session_delete_pages_freed.into(),
        );
        map.insert(
            "ember_prefix_refused_snapshots_total".to_owned(),
            m.prefix_refused_snapshots.into(),
        );
        map.insert(
            "ember_mtp_prefill_ladders_total".to_owned(),
            m.mtp_prefill_ladders.into(),
        );
        map.insert(
            "ember_mtp_prefill_closing_rungs_total".to_owned(),
            m.mtp_prefill_closing_rungs.into(),
        );
        map.insert(
            "ember_reply_rows_stored_total".to_owned(),
            m.reply_rows_stored.into(),
        );
        map.insert(
            "ember_reply_tokens_stored_total".to_owned(),
            m.reply_tokens_stored.into(),
        );
        map.insert(
            "ember_reply_rows_skipped_total".to_owned(),
            m.reply_rows_skipped.into(),
        );
        for (reason, count) in &m.reply_skips_by_reason {
            map.insert(
                format!("ember_reply_rows_skipped_by_reason_total{{reason=\"{reason}\"}}"),
                (*count).into(),
            );
        }
        map.insert(
            "ember_reply_rows_refused_total".to_owned(),
            m.reply_rows_refused.into(),
        );
        map.insert(
            "ember_reply_rows_continued_total{how=\"takeover\"}".to_owned(),
            m.reply_rows_taken_over.into(),
        );
        map.insert(
            "ember_reply_rows_continued_total{how=\"fold\"}".to_owned(),
            m.reply_rows_folded.into(),
        );
        map.insert(
            "ember_reply_snapshot_seconds_total".to_owned(),
            (m.reply_snapshot_us as f64 / 1e6).into(),
        );
        for (reason, count) in reply_evictions(counters) {
            map.insert(
                format!("ember_reply_rows_evicted_total{{reason=\"{reason}\"}}"),
                count.into(),
            );
        }
        for kind in ROW_EVICTION_KINDS {
            map.insert(
                format!("ember_prefix_rows_evicted_total{{kind=\"{kind}\"}}"),
                counters
                    .row_evictions
                    .get(kind)
                    .copied()
                    .unwrap_or(0)
                    .into(),
            );
            map.insert(
                format!("ember_prefix_rows_evicted_unused_total{{kind=\"{kind}\"}}"),
                counters
                    .row_evictions_unused
                    .get(kind)
                    .copied()
                    .unwrap_or(0)
                    .into(),
            );
        }
        map.insert(
            "ember_prefix_bypass_total".to_owned(),
            counters.bypasses.into(),
        );
        map.insert(
            "ember_prefix_reused_tokens_total".to_owned(),
            counters.reused_tokens.into(),
        );
        map.insert(
            "ember_prefix_reused_pages_total".to_owned(),
            counters.reused_pages.into(),
        );
        map.insert(
            "ember_prefix_live_entries".to_owned(),
            prefix.entries.into(),
        );
        map.insert(
            "ember_prefix_pages_live".to_owned(),
            prefix.pages_live.into(),
        );
        map.insert(
            "ember_prefix_pinned_pages".to_owned(),
            prefix.pinned_pages.into(),
        );
        map.insert(
            "ember_prefix_tickets_live".to_owned(),
            prefix.tickets_live.into(),
        );
        map.insert(
            "ember_prefix_tickets_tracked".to_owned(),
            prefix.tickets_tracked.into(),
        );
        map.insert(
            "ember_snapshot_rows_reserved".to_owned(),
            prefix.snapshot_rows_reserved.into(),
        );
        map.insert(
            "ember_snapshot_backing_pages".to_owned(),
            prefix.snapshot_backing_pages.into(),
        );
        map.insert(
            "ember_prefix_cache_bytes".to_owned(),
            prefix.cache_bytes.into(),
        );
        if let Some(capacity) = prefix.pages_capacity {
            map.insert("ember_prefix_pages_capacity".to_owned(), capacity.into());
        }
        if let Some(capacity) = prefix.cache_bytes_capacity {
            map.insert(
                "ember_prefix_cache_bytes_capacity".to_owned(),
                capacity.into(),
            );
        }
        if counters.refusals.is_empty() {
            map.insert("ember_prefix_refusals_total".to_owned(), 0u64.into());
        } else {
            for (reason, count) in &counters.refusals {
                map.insert(
                    format!("ember_prefix_refusals_total{{reason=\"{reason}\"}}"),
                    (*count).into(),
                );
            }
        }
        if prefix.session_cache {
            map.insert(
                "ember_session_cache_admission_hits_total".to_owned(),
                m.session_admission_hits.into(),
            );
            map.insert(
                "ember_session_cache_admission_misses_total".to_owned(),
                m.session_admission_misses.into(),
            );
            map.insert(
                "ember_session_cache_hit_tokens_total".to_owned(),
                m.session_hit_tokens.into(),
            );
            map.insert(
                "ember_session_cache_miss_tokens_total".to_owned(),
                m.session_miss_tokens.into(),
            );
            map.insert(
                "ember_session_cache_suffix_tokens_total".to_owned(),
                m.session_suffix_tokens.into(),
            );
            map.insert(
                "ember_session_cache_index_builds_total".to_owned(),
                m.session_index_builds.into(),
            );
            map.insert(
                "ember_session_cache_extensions_total".to_owned(),
                m.session_extensions.into(),
            );
            map.insert(
                "ember_session_cache_extension_tokens_total".to_owned(),
                m.session_extension_tokens.into(),
            );
            map.insert(
                "ember_session_cache_extension_pages_total".to_owned(),
                m.session_extension_pages.into(),
            );
            map.insert(
                "ember_session_cache_extension_refusals_total".to_owned(),
                m.session_extension_refusals.into(),
            );
            map.insert(
                "ember_session_cache_row_reuses_total".to_owned(),
                m.session_row_reuses.into(),
            );
            map.insert(
                "ember_session_cache_row_reuse_invalidations_total".to_owned(),
                m.session_row_reuse_invalidations.into(),
            );
            map.insert(
                "ember_session_cache_shared_reads_total".to_owned(),
                m.session_shared_reads.into(),
            );
            map.insert(
                "ember_session_cache_replaced_total".to_owned(),
                m.session_replaced.into(),
            );
            map.insert(
                "ember_session_cache_evictions_total".to_owned(),
                m.session_evictions.into(),
            );
            map.insert(
                "ember_session_cache_world_misses_total".to_owned(),
                m.session_world_misses.into(),
            );
            map.insert(
                "ember_session_cache_true_hits_total".to_owned(),
                m.session_admission_hits
                    .saturating_sub(m.session_world_misses)
                    .into(),
            );
            map.insert(
                "ember_session_cache_resident_tokens".to_owned(),
                prefix.resident_tokens.into(),
            );
            for (slot, tokens) in &prefix.sessions {
                map.insert(
                    format!("ember_session_cache_session_tokens{{slot=\"{slot}\"}}"),
                    (*tokens).into(),
                );
            }
            if m.session_store_suppressed.is_empty() {
                map.insert(
                    "ember_session_store_suppressed_total".to_owned(),
                    0u64.into(),
                );
            } else {
                for (reason, count) in &m.session_store_suppressed {
                    map.insert(
                        format!("ember_session_store_suppressed_total{{reason=\"{reason}\"}}"),
                        (*count).into(),
                    );
                }
            }
        }
        if let Some(tier) = prefix.overflow {
            map.insert(
                "ember_snapshot_overflow_rows{kind=\"exact\"}".to_owned(),
                tier.resident_exact.into(),
            );
            map.insert(
                "ember_snapshot_overflow_rows{kind=\"reply\"}".to_owned(),
                tier.resident_reply.into(),
            );
            map.insert(
                "ember_snapshot_overflow_rows_capacity".to_owned(),
                tier.rows.into(),
            );
            map.insert(
                "ember_snapshot_overflow_declared_rows".to_owned(),
                tier.declared.into(),
            );
            map.insert(
                "ember_snapshot_overflow_host_rows_capacity".to_owned(),
                tier.host_rows.into(),
            );
            map.insert(
                "ember_snapshot_overflow_host_rows".to_owned(),
                tier.resident_host.into(),
            );
            map.insert(
                "ember_snapshot_overflow_no_scratch_total{direction=\"store\"}".to_owned(),
                tier.no_scratch_stores.into(),
            );
            map.insert(
                "ember_snapshot_overflow_demotions_total".to_owned(),
                tier.demotions.into(),
            );
            map.insert(
                "ember_snapshot_overflow_host_demotions_total".to_owned(),
                tier.host_demotions.into(),
            );
            map.insert(
                "ember_snapshot_overflow_restores_total{kind=\"exact\"}".to_owned(),
                tier.restores_exact.into(),
            );
            map.insert(
                "ember_snapshot_overflow_restores_total{kind=\"reply\"}".to_owned(),
                tier.restores_reply.into(),
            );
            map.insert(
                "ember_snapshot_overflow_host_restores_total".to_owned(),
                tier.host_restores.into(),
            );
            map.insert(
                "ember_snapshot_overflow_evicted_total{kind=\"exact\"}".to_owned(),
                tier.evicted_exact.into(),
            );
            map.insert(
                "ember_snapshot_overflow_scratch_admissions_total".to_owned(),
                tier.scratch_admissions.into(),
            );
        }
    }
    body
}

/// Count a successful answer. `ember_requests_total` means answers, not
/// attempts: a lane that receives a 500/503 is counted in `ember_errors_total`
/// and not here. A committed 200 with a typed terminal error inside it is an
/// answer (the client paid for the turn and read its deltas), so a lane the
/// finalizer ends that way counts here too, with `finish error` on its record.
///
/// `token` is the name of the credential that authenticated the request
/// (`NetConn::token`, set at the auth seam); when present the same numbers
/// also move that token's `ember_token_*` row, so a scrape can attribute
/// usage per host. `None` (open boot, open route) attributes nothing.
pub(crate) fn record_answer(
    metrics: &mut Metrics,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_tokens: usize,
    image_requests: usize,
    token: Option<&std::sync::Arc<str>>,
) {
    metrics.requests += 1;
    metrics.prompt_tokens += prompt_tokens as u64;
    metrics.completion_tokens += completion_tokens as u64;
    metrics.cached_tokens += cached_tokens as u64;
    metrics.image_requests += image_requests as u64;
    if let Some(name) = token {
        let usage = if let Some(existing) = metrics.token_usage.get_mut(name) {
            existing
        } else {
            metrics
                .token_usage
                .entry(std::sync::Arc::clone(name))
                .or_default()
        };
        usage.requests += 1;
        usage.prompt_tokens += prompt_tokens as u64;
        usage.completion_tokens += completion_tokens as u64;
        usage.cached_tokens += cached_tokens as u64;
    }
}

/// Count one 401 from the bearer check (`ember_unauthorized_total`): the
/// request presented no token, a token no configured key matches, or a wrong
/// header shape. The refused request has no name to attribute, so this is a
/// flat counter beside the per-token rows.
pub(crate) fn record_unauthorized(metrics: &mut Metrics) {
    metrics.unauthorized += 1;
}

/// Append the per-token usage series and the unauthorized counter.
///
/// One row per accepted token, labelled with its public name; digests never
/// appear, and the `[A-Za-z0-9_.-]` name grammar needs no label escaping. A
/// boot with no authenticated answer yet still names all four series with
/// flat zeros — the same "a scrape can assert the name is present" rule as
/// `ember_lazy_instantiations_total`.
pub(crate) fn push_token_metrics(body: &mut String, m: &Metrics) {
    const SERIES: [(&str, &str, fn(&TokenUsage) -> u64); 4] = [
        (
            "Requests whose answer reached the client, by the name of the token \
             that authenticated them.",
            "ember_token_requests_total",
            |usage| usage.requests,
        ),
        (
            "Prompt tokens of the requests each token authenticated.",
            "ember_token_prompt_tokens_total",
            |usage| usage.prompt_tokens,
        ),
        (
            "Completion tokens of the requests each token authenticated.",
            "ember_token_completion_tokens_total",
            |usage| usage.completion_tokens,
        ),
        (
            "Cached prefix tokens of the requests each token authenticated.",
            "ember_token_cached_tokens_total",
            |usage| usage.cached_tokens,
        ),
    ];
    for (help, name, pick) in SERIES {
        body.push_str("# HELP ");
        body.push_str(name);
        body.push(' ');
        body.push_str(help);
        body.push_str("\n# TYPE ");
        body.push_str(name);
        body.push_str(" counter\n");
        if m.token_usage.is_empty() {
            body.push_str(name);
            body.push_str(" 0\n");
        } else {
            for (token, usage) in &m.token_usage {
                body.push_str(name);
                body.push_str("{token=\"");
                body.push_str(token);
                body.push_str("\"} ");
                protocols::push_u64_str(body, pick(usage));
                body.push('\n');
            }
        }
    }
    body.push_str(
        "# HELP ember_unauthorized_total Requests the bearer check refused with a 401.\n\
         # TYPE ember_unauthorized_total counter\n\
         ember_unauthorized_total ",
    );
    protocols::push_u64_str(body, m.unauthorized);
    body.push('\n');
}

#[cfg(test)]
mod area02_telemetry_tests {
    use super::*;
    use std::sync::atomic::Ordering;

    #[test]
    fn area02_keep_alive_prefix_continuation_and_quarantine_metrics_render() {
        let m = Metrics::default();
        m.prefix_guard_rejects.fetch_add(2, Ordering::Relaxed);
        m.anchors_active.fetch_add(4, Ordering::Relaxed);
        m.continuations_delta_tokens_saved
            .fetch_add(150, Ordering::Relaxed);
        m.continuations_stored_count.store(12, Ordering::Relaxed);
        m.continuations_stored_bytes
            .store(65_536, Ordering::Relaxed);
        m.continuations_evictions.fetch_add(7, Ordering::Relaxed);
        m.continuations_budget_rejects
            .fetch_add(1, Ordering::Relaxed);
        m.quarantined_unmapped_graphs
            .fetch_add(3, Ordering::Relaxed);

        let prom = metrics_body(&m);
        for needle in [
            "\nember_keep_alive_reused_total ",
            "\nember_keep_alive_connections_closed_total ",
            "\nember_prefix_guard_rejects_total 2\n",
            "\nember_anchors_active 4\n",
            "\nember_continuations_delta_tokens_saved_total 150\n",
            "\nember_continuations_stored_count 12\n",
            "\nember_continuations_stored_bytes 65536\n",
            "\nember_continuations_evictions_total 7\n",
            "\nember_continuations_budget_rejects_total 1\n",
            "\nember_quarantined_unmapped_graphs_total 3\n",
        ] {
            assert!(prom.contains(needle), "Prometheus lacks {needle:?}");
        }
        let json = metrics_json(&m, None);
        assert_eq!(json["ember_prefix_guard_rejects_total"], 2);
        assert_eq!(json["ember_anchors_active"], 4);
        assert_eq!(json["ember_continuations_delta_tokens_saved_total"], 150);
        assert_eq!(json["ember_continuations_stored_count"], 12);
        assert_eq!(json["ember_continuations_stored_bytes"], 65_536);
        assert_eq!(json["ember_continuations_evictions_total"], 7);
        assert_eq!(json["ember_continuations_budget_rejects_total"], 1);
        assert_eq!(json["ember_quarantined_unmapped_graphs_total"], 3);
        assert!(json["ember_keep_alive_reused_total"].as_u64().is_some());
        assert!(json["ember_keep_alive_connections_closed_total"]
            .as_u64()
            .is_some());
    }
}

#[cfg(test)]
#[path = "metrics_tests.rs"]
mod direct_wire_parity_tests;
