//! `ModelDefaults`, the `/metrics` histograms and their Prometheus/JSON renderers; moved out of `serve.rs` unchanged (wave 0).
use super::*;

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
/// `ember_request_queue_wait_seconds`; the C8 join-serialization shape
///  is a 45 ms lane TTFT under a 0.05/3.3/6.6/... s client wait, so the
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
/// are the cohort sizes the reports compare, not a log scale.
pub(crate) const DECODE_LANE_BUCKETS: [f64; 6] = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0];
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
/// The 2.5/10/30 bounds exist for the C8 join-serialization shape
/// eight lanes admitted one request apart wait 0.05, 3.3, 6.6,...,
/// 23.4 s. Without them five of those eight collapse into one 5, 20] bucket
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

/// Bucket bounds for `ember_step_device_seconds`: one sampled dense decode
/// step's graph execution, launch-gate wait excluded. A 1-lane step lands near
/// 12 ms and a 32-lane step near 28 ms; the sub-millisecond tail is a narrow
/// per-lane graph.
pub(crate) const STEP_DEVICE_BUCKETS: [f64; 11] = [
    0.0005, 0.001, 0.002, 0.003, 0.004, 0.006, 0.008, 0.010, 0.012, 0.016, 0.032,
];
/// Bucket bounds for `ember_step_idle_seconds`: the gap between the previous
/// step's completion and this step's launch event in which no graph executed.
/// With the lookahead prefetch on this is a graph-boundary gap (async staging
/// copies may run in it); without it, it is the host's staging and readback.
/// Zero is meaningful and gets its own bucket.
pub(crate) const STEP_IDLE_BUCKETS: [f64; 11] = [
    0.0, 0.00001, 0.00005, 0.0001, 0.00025, 0.0005, 0.001, 0.002, 0.004, 0.008, 0.016,
];
/// Bucket bounds for `ember_step_collective_wait_seconds`: host seconds one
/// step's launch waited at the world launch gate for its peers. A single-rank
/// boot installs no gate, so its samples sit in the zero bucket (the host
/// clock around the no-op call); a rank skew of a few hundred microseconds is
/// the interesting band.
pub(crate) const STEP_COLLECTIVE_WAIT_BUCKETS: [f64; 11] = [
    0.0, 0.000005, 0.00001, 0.00005, 0.0001, 0.00025, 0.0005, 0.001, 0.002, 0.004, 0.008,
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
    /// Streamed replies whose client disconnected before the tail. Decoding is
    /// stopped and the request's leases are released; the completion is bounded
    /// by the tokens already produced.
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
    /// once per refused restore, and the refusal also logs a `[ warn ]`
    /// Prefix line.
    pub(crate) prefix_refused_restores: u64,
    /// Snapshot checkpoints a refused state-transfer row suppressed. On a
    /// world every rank drops the boundary so no rank stores the entry; each
    /// rank counts the checkpoint it did not publish, and the refusal logs a
    /// `[ warn ]` Prefix line naming this total.
    pub(crate) prefix_refused_snapshots: u64,
    /// Entries removed because a longer copy of the same lineage replaced them.
    pub(crate) session_replaced: u64,
    /// Whole-session capacity evictions (a ring reclamation is an
    /// invalidation, matching the prefix counters).
    pub(crate) session_evictions: u64,
    /// Persistent checkpoint files handed to the write-behind worker. The
    /// worker's own written/failed/evicted counts live in the store; this is
    /// the serving side's enqueue count.
    pub(crate) checkpoint_writes: u64,
    /// Checkpoints dropped because the bounded write queue was full (or the
    /// worker was gone). The lane is never stalled for a checkpoint.
    pub(crate) checkpoint_write_drops: u64,
    /// Restores that admitted a persisted checkpoint into the cache on a
    /// memory miss; `checkpoint_restore_bytes` is their encoded payload total.
    pub(crate) checkpoint_restores: u64,
    pub(crate) checkpoint_restore_bytes: u64,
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
    /// once when `--session-cache` is on; it stays empty (and costs nothing)
    /// when the switch is off.
    pub(crate) session_store_suppressed: std::collections::BTreeMap<&'static str, u64>,
    /// Decode lanes the world ended because the KV pool could not fund their
    /// next page (`ember.finish_detail: "kv_pool_pages_exhausted"`). Separate
    /// from `ember_kv_pool_exhausted_total`, which also counts admission
    /// refusals, so a long-answer burst and a too-large prompt are
    /// distinguishable.
    pub(crate) kv_pool_growth_ended: u64,
    pub(crate) image_requests: u64,
    pub(crate) errors: u64,
    /// Completed world decode-gate degradations (`ember_gate_degraded_total`):
    /// a TP boundary whose ranks intended different actual graphs over
    /// identical dense inputs, so the world unanimously ran the dense fallback
    /// and that dense wave finished. The agreement logs the decision; this
    /// counts the success. This is a world count, not a per-rank sum:
    /// [`record_gate_degrade`] is the only mover and rank 0 calls it once after
    /// the fallback completes. A step runs with `Serving.metrics` moved out, so
    /// [`merge_step_metrics`] folds it back.
    pub(crate) gate_degraded_total: u64,
    /// Admissions whose row epoch did not advance the physical slot's previous
    /// epoch. The issuer is per-slot and monotonic, so this is structurally
    /// zero; a non-zero value names an ownership defect like and is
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
    /// Lanes in one successful dense decode step (G0 `ember_decode_lanes`).
    /// The step trace reports the same width, so a replay can cross-check the
    /// metric against `[ step ]` without a second clock.
    pub(crate) decode_lanes: Histogram<6>,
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
    /// path and the `[ warn ] Graph.` line that moved it.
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
    /// Lanes in the most recent dense decode step, as of the published
    /// snapshot (gauge). The snapshot is published at a wave end, so this is the
    /// last width the boot ran at, not a live counter; `ember_decode_lanes` is
    /// the distribution.
    pub(crate) decode_step_lanes: u64,
    /// Seconds of graph execution in one sampled dense decode step
    /// (`EMBER_STEP_TIMELINE`), launch-gate wait excluded.
    pub(crate) step_device_seconds: Histogram<11>,
    /// Seconds the device stream was idle between the previous step's
    /// completion and this sampled step's launch event.
    pub(crate) step_idle_seconds: Histogram<11>,
    /// Host seconds one sampled step's launch waited at the world launch gate
    /// for its peers: the per-step rank collective. Zero on a single-rank boot.
    pub(crate) step_collective_wait_seconds: Histogram<11>,
    /// Gate wait over the sampled step's interval (idle + gate + graph), as of
    /// the last sampled step. A snapshot gauge, like `decode_step_lanes`.
    pub(crate) step_collective_wait_share: f64,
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
) -> crate::serve_log::RequestRecord<'a> {
    let first_token = timing.first;
    let last_token = timing.last;
    let prompt = prompt as u64;
    let cached = cached as u64;
    crate::serve_log::RequestRecord {
        rank,
        id,
        prompt,
        cached,
        prefill: prompt.saturating_sub(cached),
        prefill_us: per_request.prefill_us,
        queue_us: per_request.enqueued_at.map_or(0, |queued| {
            u64::try_from(started.saturating_duration_since(queued).as_micros()).unwrap_or(u64::MAX)
        }),
        ttft_us: first_token.map_or(0, |first| {
            u64::try_from(first.saturating_duration_since(started).as_micros()).unwrap_or(u64::MAX)
        }),
        out: out as u64,
        decode_us: match (first_token, last_token) {
            (Some(first), Some(last)) => {
                u64::try_from(last.saturating_duration_since(first).as_micros()).unwrap_or(u64::MAX)
            }
            _ => 0,
        },
        width_min: per_request.width_min,
        width_max: per_request.width_max,
        finish,
    }
}

/// Publish one finished request: its `[ request ]` line and its histograms,
/// from one record so a scrape and the log cannot disagree.
pub(crate) fn finish_request(metrics: &mut Metrics, record: &crate::serve_log::RequestRecord<'_>) {
    record_request(metrics, record);
    crate::serve_log::request_done(record);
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
pub(crate) fn record_gate_degrade(metrics: &mut Metrics) {
    metrics.gate_degraded_total = metrics.gate_degraded_total.saturating_add(1);
}

/// Merge the fields a step writes while `Serving.metrics` is moved out.
///
/// The continuous driver takes `self.metrics` before the decode closure, so a
/// step's observations land on the temporary instance. Every per-step field
/// must be folded back here or `/metrics` reads zero on the production path
/// the step timeline adds three histograms and one
/// gauge to that set, and the world decode gate's degrade counter is another.
pub(crate) fn merge_step_metrics(metrics: &mut Metrics, stepped: &Metrics) {
    metrics.offline_completions = metrics
        .offline_completions
        .saturating_add(stepped.offline_completions);
    metrics.gate_degraded_total = metrics
        .gate_degraded_total
        .saturating_add(stepped.gate_degraded_total);
    metrics.decode_lanes.absorb(&stepped.decode_lanes);
    metrics.decode_step_lanes = stepped.decode_step_lanes;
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
    for itl_ms in &timing.itl_ms {
        metrics
            .inter_token_seconds
            .observe(itl_ms / 1000.0, &ITL_BUCKETS);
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

/// The legacy (cache-off) document with one injected front snapshot. Comparing
/// two documents that each call `front::metrics()` can observe different
/// process-global counters (the admission queue depth moves under parallel
/// tests); the identity test must hold both sides to the same snapshot.
#[cfg(test)]
pub(crate) fn metrics_body_with_pool_and_front(
    m: &Metrics,
    pool: Option<&PagePool>,
    front: front::FrontMetrics,
) -> String {
    metrics_body_full_with_front(m, pool, None, front)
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
    let connections_active_metric = front::connections_active_metric(front);
    let mut body = format!(
        "# HELP ember_requests_total Requests whose answer reached the client (a batch lane ended by its own typed terminal counts; a batch abort or a post-header joiner prepare failure without a world fact does not).\n\
         # TYPE ember_requests_total counter\n\
         ember_requests_total {}\n\
         # TYPE ember_prompt_tokens_total counter\n\
         ember_prompt_tokens_total {}\n\
         # TYPE ember_completion_tokens_total counter\n\
         ember_completion_tokens_total {}\n\
         # TYPE ember_cached_tokens_total counter\n\
         ember_cached_tokens_total {}\n\
         # TYPE ember_image_requests_total counter\n\
         ember_image_requests_total {}\n\
         # HELP ember_errors_total Requests rejected or failed, counted once.\n\
         # TYPE ember_errors_total counter\n\
         ember_errors_total {}\n\
         # HELP ember_active_requests Generation requests currently being served.\n\
         # TYPE ember_active_requests gauge\n\
         ember_active_requests {}\n\
         # HELP ember_offline_completions_total Streamed replies stopped because the client left.\n\
         # TYPE ember_offline_completions_total counter\n\
         ember_offline_completions_total {}\n\
         # HELP ember_gate_degraded_total Completed world decode-gate degradations: the ranks intended different graphs over identical dense inputs, unanimously ran the dense fallback, and it finished (counted once, by rank 0).\n\
         # TYPE ember_gate_degraded_total counter\n\
         ember_gate_degraded_total {}\n\
         # HELP ember_admission_generation_regressions_total Admissions whose row epoch did not advance its physical slot.\n\
         # TYPE ember_admission_generation_regressions_total counter\n\
         ember_admission_generation_regressions_total {}\n\
         # TYPE ember_prefill_seconds gauge\n\
         ember_prefill_seconds {:.6}\n\
         # TYPE ember_decode_seconds gauge\n\
         ember_decode_seconds {:.6}\n\
         # HELP ember_queue_rejections_total Admission-queue overflow responses (429).\n\
         # TYPE ember_queue_rejections_total counter\n\
         ember_queue_rejections_total {}\n\
         # HELP ember_connections_active Connections currently reading a request.\n\
         # TYPE ember_connections_active gauge\n\
         {} {}\n\
         # HELP ember_connection_rejections_total Connections refused at accept with a 429.\n\
         # TYPE ember_connection_rejections_total counter\n\
         ember_connection_rejections_total {}\n\
         # HELP ember_connection_rejections_dropped_total Refused connections whose 429 could not be queued.\n\
         # TYPE ember_connection_rejections_dropped_total counter\n\
         ember_connection_rejections_dropped_total {}\n\
         # HELP ember_http_timeouts_total Incomplete requests closed at the read deadline.\n\
         # TYPE ember_http_timeouts_total counter\n\
         ember_http_timeouts_total {}\n\
         # HELP ember_admission_queue_depth Jobs currently reserved in the pending bound.\n\
         # TYPE ember_admission_queue_depth gauge\n\
         ember_admission_queue_depth {}\n\
         # HELP ember_admission_waves_total Dispatch waves launched from the admission queue.\n\
         # TYPE ember_admission_waves_total counter\n\
         ember_admission_waves_total {}\n\
         # HELP ember_admission_wave_lanes_total Lanes dispatched across all waves.\n\
         # TYPE ember_admission_wave_lanes_total counter\n\
         ember_admission_wave_lanes_total {}\n\
         # HELP ember_admission_waited_microseconds_total Sum of each wave's oldest-job wait.\n\
         # TYPE ember_admission_waited_microseconds_total counter\n\
         ember_admission_waited_microseconds_total {}\n\
         # HELP ember_admission_waited_microseconds_max Longest oldest-job wait at a launch.\n\
         # TYPE ember_admission_waited_microseconds_max gauge\n\
         ember_admission_waited_microseconds_max {}\n",
        m.requests,
        m.prompt_tokens,
        m.completion_tokens,
        m.cached_tokens,
        m.image_requests,
        m.errors + m.malformed_reads.load(std::sync::atomic::Ordering::Relaxed),
        m.active_requests.load(std::sync::atomic::Ordering::Relaxed),
        m.offline_completions,
        m.gate_degraded_total,
        m.admission_generation_regressions,
        m.prefill_seconds,
        m.decode_seconds,
        QUEUE_REJECTIONS.load(std::sync::atomic::Ordering::Relaxed),
        connections_active_metric,
        front.connections_active,
        front.connection_rejections,
        front.connection_rejections_dropped,
        front.http_timeouts,
        PENDING_JOBS.load(std::sync::atomic::Ordering::SeqCst),
        ADMISSION_WAVES.load(std::sync::atomic::Ordering::Relaxed),
        ADMISSION_WAVE_LANES.load(std::sync::atomic::Ordering::Relaxed),
        ADMISSION_WAITED_US_TOTAL.load(std::sync::atomic::Ordering::Relaxed),
        ADMISSION_WAITED_US_MAX.load(std::sync::atomic::Ordering::Relaxed)
    );
    push_latency_histograms(&mut body, m);
    push_lazy_instantiation_metrics(&mut body, &m.lazy_instantiations);
    let Some(pool) = pool else {
        // Default (legacy) boot: no fixed-KV series. The admission epoch
        // series above is unconditional, so this document is not
        // byte-identical to a build from before that series existed; the
        // prefix series below is still absent when `prefix` is `None`, and the
        // hygiene series appears only when a mode is selected.
        if let Some(prefix) = prefix {
            push_prefix_metrics(&mut body, prefix, m);
        }
        push_hygiene_metrics(&mut body, hygiene);
        push_engram_resident_metrics(&mut body, resident);
        return body;
    };
    let p = pool.stats();
    body.push_str(&format!(
        "# HELP ember_kv_pool_capacity_pages Fixed KV page capacity.\n\
         # TYPE ember_kv_pool_capacity_pages gauge\n\
         ember_kv_pool_capacity_pages {}\n\
         # HELP ember_kv_pool_used_pages Pages currently leased by requests.\n\
         # TYPE ember_kv_pool_used_pages gauge\n\
         ember_kv_pool_used_pages {}\n\
         # HELP ember_kv_pool_free_pages Pages available for a lease.\n\
         # TYPE ember_kv_pool_free_pages gauge\n\
         ember_kv_pool_free_pages {}\n\
         # HELP ember_kv_pool_watermark_pages Peak leased pages since boot.\n\
         # TYPE ember_kv_pool_watermark_pages gauge\n\
         ember_kv_pool_watermark_pages {}\n\
         # HELP ember_kv_pool_request_pages_last Pages leased by the most recent request.\n\
         # TYPE ember_kv_pool_request_pages_last gauge\n\
         ember_kv_pool_request_pages_last {}\n\
         # HELP ember_kv_pool_request_pages_max Largest page count any request leased.\n\
         # TYPE ember_kv_pool_request_pages_max gauge\n\
         ember_kv_pool_request_pages_max {}\n\
         # HELP ember_kv_pool_requests_total Requests that took a page lease.\n\
         # TYPE ember_kv_pool_requests_total counter\n\
         ember_kv_pool_requests_total {}\n\
         # HELP ember_kv_pool_pages_leased_total Pages granted over all leases.\n\
         # TYPE ember_kv_pool_pages_leased_total counter\n\
         ember_kv_pool_pages_leased_total {}\n\
         # HELP ember_kv_pool_exhausted_total Page leases refused for want of free pages (admission or decode growth).\n\
         # TYPE ember_kv_pool_exhausted_total counter\n\
         ember_kv_pool_exhausted_total {}\n\
         # HELP ember_kv_pool_growth_ended_total Live lanes ended at length because the world could not fund their next page.\n\
         # TYPE ember_kv_pool_growth_ended_total counter\n\
         ember_kv_pool_growth_ended_total {}\n",
        p.capacity,
        p.in_use,
        p.free,
        p.watermark,
        p.last_lease_pages,
        p.max_lease_pages,
        p.leases,
        p.pages_leased,
        p.refusals,
        m.kv_pool_growth_ended,
    ));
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
        body.push_str(&format!(
            "ember_lazy_instantiations_total{{graph=\"{graph}\"}} {count}\n"
        ));
    }
}

/// Append the two serving-latency histograms. Both are always present: a
/// throughput harness needs them from the first scrape, and an all-zero
/// histogram is a truthful "no request yet", not a missing surface.
pub(crate) fn push_latency_histograms(body: &mut String, m: &Metrics) {
    push_histogram(
        body,
        "ember_time_to_first_token_seconds",
        "Seconds from request admission to the first published token (the lane TTFT; \
         the client's first-token wait is this plus ember_request_queue_wait_seconds).",
        &m.time_to_first_token_seconds,
        &TTFT_BUCKETS,
    );
    push_histogram(
        body,
        "ember_inter_token_seconds",
        "Seconds between two consecutive published tokens.",
        &m.inter_token_seconds,
        &ITL_BUCKETS,
    );
    push_histogram(
        body,
        "ember_decode_lanes",
        "Lanes in one successful dense decode step.",
        &m.decode_lanes,
        &DECODE_LANE_BUCKETS,
    );
    push_histogram(
        body,
        "ember_step_prefill_turns",
        "Prefill launches in one wave start or continuous boundary.",
        &m.step_prefill_turns,
        &STEP_PREFILL_TURN_BUCKETS,
    );
    push_histogram(
        body,
        "ember_step_stall_us",
        "Microseconds of admission, plan, staging and commit before one decode step.",
        &m.step_stall_us,
        &STEP_STALL_BUCKETS_US,
    );
    push_histogram(
        body,
        "ember_request_queue_wait_seconds",
        "Seconds one finished request waited, from arrival to admission.",
        &m.request_queue_wait_seconds,
        &QUEUE_WAIT_BUCKETS,
    );
    push_histogram(
        body,
        "ember_request_prefill_seconds",
        "Seconds one request's whole prefill ladder took.",
        &m.request_prefill_seconds,
        &REQUEST_PREFILL_BUCKETS,
    );
    push_histogram(
        body,
        "ember_request_prefill_tokens_per_second",
        "Prefill tokens per second for one request.",
        &m.request_prefill_tokens_per_second,
        &REQUEST_TOKENS_PER_SECOND_BUCKETS,
    );
    push_histogram(
        body,
        "ember_request_decode_tokens_per_second",
        "Decode tokens per second for one request, after its first token.",
        &m.request_decode_tokens_per_second,
        &REQUEST_TOKENS_PER_SECOND_BUCKETS,
    );
    push_histogram(
        body,
        "ember_request_cached_tokens",
        "Prompt tokens one request restored from the session cache.",
        &m.request_cached_tokens,
        &REQUEST_CACHED_TOKEN_BUCKETS,
    );
    push_histogram(
        body,
        "ember_step_device_seconds",
        "Seconds of graph execution in one sampled dense decode step \
         (EMBER_STEP_TIMELINE), launch-gate wait excluded.",
        &m.step_device_seconds,
        &STEP_DEVICE_BUCKETS,
    );
    push_histogram(
        body,
        "ember_step_idle_seconds",
        "Seconds no graph executed between the previous step's completion and this \
         sampled step's launch event (async staging copies and the non-overlapped \
         part of the launch-gate wait are included).",
        &m.step_idle_seconds,
        &STEP_IDLE_BUCKETS,
    );
    push_histogram(
        body,
        "ember_step_collective_wait_seconds",
        "Host seconds one sampled step's launch waited at the world launch gate for \
         its peers (the per-step rank collective; near zero when no gate is installed).",
        &m.step_collective_wait_seconds,
        &STEP_COLLECTIVE_WAIT_BUCKETS,
    );
    body.push_str(&format!(
        "# HELP ember_decode_step_lanes Lanes in the most recent dense decode step, as of the \
         published snapshot.\n\
         # TYPE ember_decode_step_lanes gauge\n\
         ember_decode_step_lanes {}\n",
        m.decode_step_lanes
    ));
    body.push_str(&format!(
        "# HELP ember_step_collective_wait_share Share of the last complete sampled step's \
         interval spent waiting at the world launch gate (near zero when no gate is \
         installed).\n\
         # TYPE ember_step_collective_wait_share gauge\n\
         ember_step_collective_wait_share {}\n",
        m.step_collective_wait_share
    ));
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
        body.push_str(&format!(
            "ember_admission_class_total{{class=\"{class}\"}} {count}\n"
        ));
    }
}

pub(crate) fn push_histogram<const N: usize>(
    body: &mut String,
    name: &str,
    help: &str,
    histogram: &Histogram<N>,
    bounds: &[f64; N],
) {
    body.push_str(&format!("# HELP {name} {help}\n# TYPE {name} histogram\n"));
    for (count, bound) in histogram.buckets.iter().zip(bounds) {
        body.push_str(&format!("{name}_bucket{{le=\"{bound}\"}} {count}\n"));
    }
    body.push_str(&format!(
        "{name}_bucket{{le=\"+Inf\"}} {}\n{name}_sum {}\n{name}_count {}\n",
        histogram.count, histogram.sum, histogram.count
    ));
}

/// Append the hygiene counters. These are `Serving`'s counters, not the pool's,
/// so a static-window boot reports its clears too. `off` omits the series
/// entirely: the default document carries no hygiene section, and a zero
/// counter on `off` would otherwise imply a clear happened.
pub(crate) fn push_hygiene_metrics(body: &mut String, h: HygieneCounters) {
    if !h.active {
        return;
    }
    body.push_str(&format!(
        "# HELP ember_kv_pages_cleared_total KV pages cleared before a later owner's first use.\n\
         # TYPE ember_kv_pages_cleared_total counter\n\
         ember_kv_pages_cleared_total {}\n\
         # HELP ember_kv_alias_pages_cleared_total KV pages cleared when a snapshot alias was released.\n\
         # TYPE ember_kv_alias_pages_cleared_total counter\n\
         ember_kv_alias_pages_cleared_total {}\n\
         # HELP ember_kv_reserved_pages Physical page ids withheld from request leases.\n\
         # TYPE ember_kv_reserved_pages gauge\n\
         ember_kv_reserved_pages {}\n",
        h.pages_cleared_on_reuse, h.alias_pages_cleared, h.reserved_pages
    ));
}

/// Append the Engram residency series. A boot that installed no plan renders
/// nothing: `active` is false for an Engram-less or static boot, and a zero
/// series there would imply a pass that never existed. A skipped warm is
/// active and reports its `skipped-*` state, so "not warming" and "warming"
/// are distinguishable without a second series.
pub(crate) fn push_engram_resident_metrics(body: &mut String, resident: EngramResidentCounters) {
    crate::engram_resident::append_text(body, resident);
}

/// Append the PX4 prefix series. Names are the canonical ones; the
/// labelled `ember_prefix_refusals_total{reason=...}` is how a typed media
/// bypass or refusal is visible without inventing a counter.
pub(crate) fn push_prefix_metrics(body: &mut String, p: &PrefixMetricsView, m: &Metrics) {
    let counters = &p.counters;
    body.push_str(&format!(
        "# HELP ember_prefix_hits_total Confirmed prefix restores.\n\
         # TYPE ember_prefix_hits_total counter\n\
         ember_prefix_hits_total {}\n\
         # HELP ember_prefix_misses_total Completed full prefills with no confirmed restore.\n\
         # TYPE ember_prefix_misses_total counter\n\
         ember_prefix_misses_total {}\n\
         # HELP ember_prefix_stores_total Entries the store actually inserted.\n\
         # TYPE ember_prefix_stores_total counter\n\
         ember_prefix_stores_total {}\n\
         # HELP ember_prefix_evictions_total Prefix evictions: capacity policy, idle-pressure admission and decode growth.\n\
         # TYPE ember_prefix_evictions_total counter\n\
         ember_prefix_evictions_total {}\n\
         # HELP ember_prefix_invalidations_total Entries invalidated by an overwrite of their stored bytes or snapshot state.\n\
         # TYPE ember_prefix_invalidations_total counter\n\
         ember_prefix_invalidations_total {}\n\
         # HELP ember_prefix_releases_total Admissions abandoned without executing work.\n\
         # TYPE ember_prefix_releases_total counter\n\
         ember_prefix_releases_total {}\n\
         # HELP ember_prefix_hook_faults_total Lifecycle events refused by the hook.\n\
         # TYPE ember_prefix_hook_faults_total counter\n\
         ember_prefix_hook_faults_total {}\n\
         # HELP ember_prefix_refused_restores_total Restore hits refused after a bad state-transfer completion row.\n\
         # TYPE ember_prefix_refused_restores_total counter\n\
         ember_prefix_refused_restores_total {}\n\
         # HELP ember_prefix_refused_snapshots_total Snapshot checkpoints a refused state-transfer row suppressed (one per rank that drops the boundary).\n\
         # TYPE ember_prefix_refused_snapshots_total counter\n\
         ember_prefix_refused_snapshots_total {}\n\
         # HELP ember_prefix_bypass_total Administrative cache bypasses.\n\
         # TYPE ember_prefix_bypass_total counter\n\
         ember_prefix_bypass_total {}\n\
         # HELP ember_prefix_reused_tokens_total Tokens in confirmed restored spans.\n\
         # TYPE ember_prefix_reused_tokens_total counter\n\
         ember_prefix_reused_tokens_total {}\n\
         # HELP ember_prefix_reused_pages_total Whole KV pages in confirmed restored spans.\n\
         # TYPE ember_prefix_reused_pages_total counter\n\
         ember_prefix_reused_pages_total {}\n\
         # HELP ember_prefix_live_entries Restorable cache entries.\n\
         # TYPE ember_prefix_live_entries gauge\n\
         ember_prefix_live_entries {}\n\
         # HELP ember_prefix_pages_live Whole KV pages resident in the cache.\n\
         # TYPE ember_prefix_pages_live gauge\n\
         ember_prefix_pages_live {}\n\
         # HELP ember_prefix_pinned_pages Pages pinned by an in-flight restore.\n\
         # TYPE ember_prefix_pinned_pages gauge\n\
         ember_prefix_pinned_pages {}\n\
         # HELP ember_prefix_tickets_live Open prefix admissions.\n\
         # TYPE ember_prefix_tickets_live gauge\n\
         ember_prefix_tickets_live {}\n\
         # HELP ember_prefix_tickets_tracked Tickets retained in the lifecycle registry (open plus bounded closed tombstones).\n\
         # TYPE ember_prefix_tickets_tracked gauge\n\
         ember_prefix_tickets_tracked {}\n\
         # HELP ember_snapshot_rows_reserved Snapshot rows reserved by live requests but not yet published.\n\
         # TYPE ember_snapshot_rows_reserved gauge\n\
         ember_snapshot_rows_reserved {}\n\
         # HELP ember_prefix_cache_bytes Bytes resident in the cache.\n\
         # TYPE ember_prefix_cache_bytes gauge\n\
         ember_prefix_cache_bytes {}\n",
        counters.hits,
        counters.misses,
        counters.stores,
        counters.evictions,
        counters.invalidations,
        counters.releases,
        counters.hook_faults,
        m.prefix_refused_restores,
        m.prefix_refused_snapshots,
        counters.bypasses,
        counters.reused_tokens,
        counters.reused_pages,
        p.entries,
        p.pages_live,
        p.pinned_pages,
        p.tickets_live,
        p.tickets_tracked,
        p.snapshot_rows_reserved,
        p.cache_bytes
    ));
    if let Some(capacity) = p.pages_capacity {
        body.push_str(&format!(
            "# HELP ember_prefix_pages_capacity Whole KV pages this boot mapped.\n\
             # TYPE ember_prefix_pages_capacity gauge\n\
             ember_prefix_pages_capacity {capacity}\n"
        ));
    }
    if let Some(capacity) = p.cache_bytes_capacity {
        body.push_str(&format!(
            "# HELP ember_prefix_cache_bytes_capacity Mapped cache-plane bytes.\n\
             # TYPE ember_prefix_cache_bytes_capacity gauge\n\
             ember_prefix_cache_bytes_capacity {capacity}\n"
        ));
    }
    if p.session_cache {
        body.push_str(&format!(
            "# HELP ember_session_cache_admission_hits_total Requests admitted with a block-index prefix hit.\n\
             # TYPE ember_session_cache_admission_hits_total counter\n\
             ember_session_cache_admission_hits_total {}\n\
             # TYPE ember_session_cache_admission_misses_total counter\n\
             ember_session_cache_admission_misses_total {}\n\
             # TYPE ember_session_cache_hit_tokens_total counter\n\
             ember_session_cache_hit_tokens_total {}\n\
             # TYPE ember_session_cache_miss_tokens_total counter\n\
             ember_session_cache_miss_tokens_total {}\n\
             # TYPE ember_session_cache_suffix_tokens_total counter\n\
             ember_session_cache_suffix_tokens_total {}\n\
             # TYPE ember_session_cache_index_builds_total counter\n\
             ember_session_cache_index_builds_total {}\n\
             # TYPE ember_session_cache_extensions_total counter\n\
             ember_session_cache_extensions_total {}\n\
             # TYPE ember_session_cache_extension_tokens_total counter\n\
             ember_session_cache_extension_tokens_total {}\n\
             # TYPE ember_session_cache_extension_pages_total counter\n\
             ember_session_cache_extension_pages_total {}\n\
             # TYPE ember_session_cache_extension_refusals_total counter\n\
             ember_session_cache_extension_refusals_total {}\n\
             # HELP ember_session_cache_row_reuses_total Hits admitted on their entry's own snapshot row.\n\
             # TYPE ember_session_cache_row_reuses_total counter\n\
             ember_session_cache_row_reuses_total {}\n\
             # HELP ember_session_cache_row_reuse_invalidations_total Entries invalidated because a reused row's request did not commit the extension.\n\
             # TYPE ember_session_cache_row_reuse_invalidations_total counter\n\
             ember_session_cache_row_reuse_invalidations_total {}\n\
             # TYPE ember_session_cache_shared_reads_total counter\n\
             ember_session_cache_shared_reads_total {}\n\
             # TYPE ember_session_cache_replaced_total counter\n\
             ember_session_cache_replaced_total {}\n\
             # TYPE ember_session_cache_evictions_total counter\n\
             ember_session_cache_evictions_total {}\n\
             # HELP ember_session_cache_world_misses_total Requests a rank could restore but the world ran as a prefill.\n\
             # TYPE ember_session_cache_world_misses_total counter\n\
             ember_session_cache_world_misses_total {}\n\
             # HELP ember_session_cache_true_hits_total Admission hits whose restore the world actually ran (hits - world misses).\n\
             # TYPE ember_session_cache_true_hits_total gauge\n\
             ember_session_cache_true_hits_total {}\n\
             # HELP ember_session_cache_resident_tokens Resident token span across all entries.\n\
             # TYPE ember_session_cache_resident_tokens gauge\n\
             ember_session_cache_resident_tokens {}\n\
             # HELP ember_checkpoint_writes_total Checkpoint files queued for the disk tier.\n\
             # TYPE ember_checkpoint_writes_total counter\n\
             ember_checkpoint_writes_total {}\n\
             # HELP ember_checkpoint_write_drops_total Checkpoints dropped because the write queue was full.\n\
             # TYPE ember_checkpoint_write_drops_total counter\n\
             ember_checkpoint_write_drops_total {}\n\
             # HELP ember_checkpoint_restores_total Memory misses restored from a checkpoint file.\n\
             # TYPE ember_checkpoint_restores_total counter\n\
             ember_checkpoint_restores_total {}\n\
             # HELP ember_checkpoint_restore_bytes_total Encoded bytes restored from checkpoint files.\n\
             # TYPE ember_checkpoint_restore_bytes_total counter\n\
             ember_checkpoint_restore_bytes_total {}\n",
            m.session_admission_hits,
            m.session_admission_misses,
            m.session_hit_tokens,
            m.session_miss_tokens,
            m.session_suffix_tokens,
            m.session_index_builds,
            m.session_extensions,
            m.session_extension_tokens,
            m.session_extension_pages,
            m.session_extension_refusals,
            m.session_row_reuses,
            m.session_row_reuse_invalidations,
            m.session_shared_reads,
            m.session_replaced,
            m.session_evictions,
            m.session_world_misses,
            m.session_admission_hits.saturating_sub(m.session_world_misses),
            p.resident_tokens,
            m.checkpoint_writes,
            m.checkpoint_write_drops,
            m.checkpoint_restores,
            m.checkpoint_restore_bytes,
        ));
        if !p.sessions.is_empty() {
            body.push_str("# TYPE ember_session_cache_session_tokens gauge\n");
            for (slot, tokens) in &p.sessions {
                body.push_str(&format!(
                    "ember_session_cache_session_tokens{{slot=\"{slot}\"}} {tokens}\n"
                ));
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
            body.push_str(&format!(
                "ember_prefix_refusals_total{{reason=\"{reason}\"}} {count}\n"
            ));
        }
    }
}

/// Append the session-store suppression counter, one series per reason that
/// actually occurred. The map is empty when `--session-cache` is off, and the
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
    for (reason, count) in suppressed {
        body.push_str(&format!(
            "ember_session_store_suppressed_total{{reason=\"{reason}\"}} {count}\n"
        ));
    }
}

/// Which `/metrics` document this request asked for. `format` is authoritative;
/// `Accept` only chooses when no explicit format is present. An unknown explicit
/// format is an error, not a fallback.
pub(crate) fn metrics_wants_json(query: &str, headers: &str) -> std::result::Result<bool, String> {
    let named = query
        .split('&')
        .find_map(|pair| pair.strip_prefix("format="));
    if let Some(format) = named {
        return match format {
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
    let errors = m.errors + m.malformed_reads.load(std::sync::atomic::Ordering::Relaxed);
    let connections_active_metric = front::connections_active_metric(front);
    let mut body = serde_json::json!({
        "ember_requests_total": m.requests,
        "ember_prompt_tokens_total": m.prompt_tokens,
        "ember_completion_tokens_total": m.completion_tokens,
        "ember_cached_tokens_total": m.cached_tokens,
        "ember_image_requests_total": m.image_requests,
        "ember_errors_total": errors,
        "ember_active_requests":
            m.active_requests.load(std::sync::atomic::Ordering::Relaxed),
        "ember_offline_completions_total": m.offline_completions,
        "ember_admission_generation_regressions_total": m.admission_generation_regressions,
        "ember_prefill_seconds": m.prefill_seconds,
        "ember_decode_seconds": m.decode_seconds,
        "ember_time_to_first_token_seconds_count": m.time_to_first_token_seconds.count,
        "ember_time_to_first_token_seconds_sum": m.time_to_first_token_seconds.sum,
        "ember_inter_token_seconds_count": m.inter_token_seconds.count,
        "ember_inter_token_seconds_sum": m.inter_token_seconds.sum,
        "ember_decode_lanes_count": m.decode_lanes.count,
        "ember_decode_lanes_sum": m.decode_lanes.sum,
        "ember_step_prefill_turns_count": m.step_prefill_turns.count,
        "ember_step_prefill_turns_sum": m.step_prefill_turns.sum,
        "ember_step_stall_us_count": m.step_stall_us.count,
        "ember_step_stall_us_sum": m.step_stall_us.sum,
        "ember_request_queue_wait_seconds_count": m.request_queue_wait_seconds.count,
        "ember_request_queue_wait_seconds_sum": m.request_queue_wait_seconds.sum,
        "ember_request_prefill_seconds_count": m.request_prefill_seconds.count,
        "ember_request_prefill_seconds_sum": m.request_prefill_seconds.sum,
        "ember_request_prefill_tokens_per_second_count":
            m.request_prefill_tokens_per_second.count,
        "ember_request_prefill_tokens_per_second_sum":
            m.request_prefill_tokens_per_second.sum,
        "ember_request_decode_tokens_per_second_count":
            m.request_decode_tokens_per_second.count,
        "ember_request_decode_tokens_per_second_sum":
            m.request_decode_tokens_per_second.sum,
        "ember_request_cached_tokens_count": m.request_cached_tokens.count,
        "ember_request_cached_tokens_sum": m.request_cached_tokens.sum,
        "ember_decode_step_lanes": m.decode_step_lanes,
        "ember_queue_rejections_total":
            QUEUE_REJECTIONS.load(std::sync::atomic::Ordering::Relaxed),
        "ember_connection_rejections_total": front.connection_rejections,
        "ember_connection_rejections_dropped_total":
            front.connection_rejections_dropped,
        "ember_http_timeouts_total": front.http_timeouts,
        "ember_admission_queue_depth":
            PENDING_JOBS.load(std::sync::atomic::Ordering::SeqCst),
        "ember_admission_waves_total":
            ADMISSION_WAVES.load(std::sync::atomic::Ordering::Relaxed),
        "ember_admission_wave_lanes_total":
            ADMISSION_WAVE_LANES.load(std::sync::atomic::Ordering::Relaxed),
        "ember_admission_waited_microseconds_total":
            ADMISSION_WAITED_US_TOTAL.load(std::sync::atomic::Ordering::Relaxed),
        "ember_admission_waited_microseconds_max":
            ADMISSION_WAITED_US_MAX.load(std::sync::atomic::Ordering::Relaxed),
    });
    body["ember_gate_degraded_total"] = serde_json::json!(m.gate_degraded_total);
    // The sampled step timeline's keys are assigned after the literal: seven
    // more keys inside the single `json!` expansion cross the macro recursion
    // limit, and the document is a map either way.
    body["ember_step_device_seconds_count"] = serde_json::json!(m.step_device_seconds.count);
    body["ember_step_device_seconds_sum"] = serde_json::json!(m.step_device_seconds.sum);
    body["ember_step_idle_seconds_count"] = serde_json::json!(m.step_idle_seconds.count);
    body["ember_step_idle_seconds_sum"] = serde_json::json!(m.step_idle_seconds.sum);
    body["ember_step_collective_wait_seconds_count"] =
        serde_json::json!(m.step_collective_wait_seconds.count);
    body["ember_step_collective_wait_seconds_sum"] =
        serde_json::json!(m.step_collective_wait_seconds.sum);
    body["ember_step_collective_wait_share"] = serde_json::json!(m.step_collective_wait_share);
    body[connections_active_metric] = serde_json::json!(front.connections_active);
    for class in ["initial", "join", "single"] {
        body[format!("ember_admission_class_total{{class=\"{class}\"}}")] =
            serde_json::json!(m.admission_classes.get(class).copied().unwrap_or(0));
    }
    if m.lazy_instantiations.is_empty() {
        body["ember_lazy_instantiations_total"] = serde_json::json!(0);
    } else {
        for (graph, count) in &m.lazy_instantiations {
            body[format!("ember_lazy_instantiations_total{{graph=\"{graph}\"}}")] =
                serde_json::json!(count);
        }
    }
    if let Some(pool) = pool {
        let p = pool.stats();
        body["ember_kv_pool_capacity_pages"] = serde_json::json!(p.capacity);
        body["ember_kv_pool_used_pages"] = serde_json::json!(p.in_use);
        body["ember_kv_pool_free_pages"] = serde_json::json!(p.free);
        body["ember_kv_pool_watermark_pages"] = serde_json::json!(p.watermark);
        body["ember_kv_pool_request_pages_last"] = serde_json::json!(p.last_lease_pages);
        body["ember_kv_pool_request_pages_max"] = serde_json::json!(p.max_lease_pages);
        body["ember_kv_pool_requests_total"] = serde_json::json!(p.leases);
        body["ember_kv_pool_pages_leased_total"] = serde_json::json!(p.pages_leased);
        body["ember_kv_pool_exhausted_total"] = serde_json::json!(p.refusals);
        body["ember_kv_pool_growth_ended_total"] = serde_json::json!(m.kv_pool_growth_ended);
    }
    if hygiene.active {
        body["ember_kv_pages_cleared_total"] = serde_json::json!(hygiene.pages_cleared_on_reuse);
        body["ember_kv_alias_pages_cleared_total"] = serde_json::json!(hygiene.alias_pages_cleared);
        body["ember_kv_reserved_pages"] = serde_json::json!(hygiene.reserved_pages);
    }
    crate::engram_resident::insert_json(&mut body, resident);
    if let Some(prefix) = prefix {
        let counters = &prefix.counters;
        body["ember_prefix_hits_total"] = serde_json::json!(counters.hits);
        body["ember_prefix_misses_total"] = serde_json::json!(counters.misses);
        body["ember_prefix_stores_total"] = serde_json::json!(counters.stores);
        body["ember_prefix_evictions_total"] = serde_json::json!(counters.evictions);
        body["ember_prefix_invalidations_total"] = serde_json::json!(counters.invalidations);
        body["ember_prefix_releases_total"] = serde_json::json!(counters.releases);
        body["ember_prefix_hook_faults_total"] = serde_json::json!(counters.hook_faults);
        body["ember_prefix_refused_restores_total"] = serde_json::json!(m.prefix_refused_restores);
        body["ember_prefix_refused_snapshots_total"] =
            serde_json::json!(m.prefix_refused_snapshots);
        body["ember_prefix_bypass_total"] = serde_json::json!(counters.bypasses);
        body["ember_prefix_reused_tokens_total"] = serde_json::json!(counters.reused_tokens);
        body["ember_prefix_reused_pages_total"] = serde_json::json!(counters.reused_pages);
        body["ember_prefix_live_entries"] = serde_json::json!(prefix.entries);
        body["ember_prefix_pages_live"] = serde_json::json!(prefix.pages_live);
        body["ember_prefix_pinned_pages"] = serde_json::json!(prefix.pinned_pages);
        body["ember_prefix_tickets_live"] = serde_json::json!(prefix.tickets_live);
        body["ember_prefix_tickets_tracked"] = serde_json::json!(prefix.tickets_tracked);
        body["ember_snapshot_rows_reserved"] = serde_json::json!(prefix.snapshot_rows_reserved);
        body["ember_prefix_cache_bytes"] = serde_json::json!(prefix.cache_bytes);
        if let Some(capacity) = prefix.pages_capacity {
            body["ember_prefix_pages_capacity"] = serde_json::json!(capacity);
        }
        if let Some(capacity) = prefix.cache_bytes_capacity {
            body["ember_prefix_cache_bytes_capacity"] = serde_json::json!(capacity);
        }
        if counters.refusals.is_empty() {
            body["ember_prefix_refusals_total"] = serde_json::json!(0);
        } else {
            for (reason, count) in &counters.refusals {
                body[format!("ember_prefix_refusals_total{{reason=\"{reason}\"}}")] =
                    serde_json::json!(count);
            }
        }
        if prefix.session_cache {
            body["ember_session_cache_admission_hits_total"] =
                serde_json::json!(m.session_admission_hits);
            body["ember_session_cache_admission_misses_total"] =
                serde_json::json!(m.session_admission_misses);
            body["ember_session_cache_hit_tokens_total"] = serde_json::json!(m.session_hit_tokens);
            body["ember_session_cache_miss_tokens_total"] =
                serde_json::json!(m.session_miss_tokens);
            body["ember_session_cache_suffix_tokens_total"] =
                serde_json::json!(m.session_suffix_tokens);
            body["ember_session_cache_index_builds_total"] =
                serde_json::json!(m.session_index_builds);
            body["ember_session_cache_extensions_total"] = serde_json::json!(m.session_extensions);
            body["ember_session_cache_extension_tokens_total"] =
                serde_json::json!(m.session_extension_tokens);
            body["ember_session_cache_extension_pages_total"] =
                serde_json::json!(m.session_extension_pages);
            body["ember_session_cache_extension_refusals_total"] =
                serde_json::json!(m.session_extension_refusals);
            body["ember_session_cache_row_reuses_total"] = serde_json::json!(m.session_row_reuses);
            body["ember_session_cache_row_reuse_invalidations_total"] =
                serde_json::json!(m.session_row_reuse_invalidations);
            body["ember_session_cache_shared_reads_total"] =
                serde_json::json!(m.session_shared_reads);
            body["ember_session_cache_replaced_total"] = serde_json::json!(m.session_replaced);
            body["ember_session_cache_evictions_total"] = serde_json::json!(m.session_evictions);
            body["ember_session_cache_world_misses_total"] =
                serde_json::json!(m.session_world_misses);
            body["ember_session_cache_true_hits_total"] = serde_json::json!(m
                .session_admission_hits
                .saturating_sub(m.session_world_misses));
            body["ember_session_cache_resident_tokens"] = serde_json::json!(prefix.resident_tokens);
            body["ember_checkpoint_writes_total"] = serde_json::json!(m.checkpoint_writes);
            body["ember_checkpoint_write_drops_total"] =
                serde_json::json!(m.checkpoint_write_drops);
            body["ember_checkpoint_restores_total"] = serde_json::json!(m.checkpoint_restores);
            body["ember_checkpoint_restore_bytes_total"] =
                serde_json::json!(m.checkpoint_restore_bytes);
            for (slot, tokens) in &prefix.sessions {
                body[format!("ember_session_cache_session_tokens{{slot=\"{slot}\"}}")] =
                    serde_json::json!(tokens);
            }
            if m.session_store_suppressed.is_empty() {
                body["ember_session_store_suppressed_total"] = serde_json::json!(0);
            } else {
                for (reason, count) in &m.session_store_suppressed {
                    body[format!("ember_session_store_suppressed_total{{reason=\"{reason}\"}}")] =
                        serde_json::json!(count);
                }
            }
        }
    }
    body
}

/// Count a successful answer. `ember_requests_total` means answers, not
/// attempts: a lane that receives a 500/503 is counted in `ember_errors_total`
/// and not here. A committed 200 with a typed terminal error inside it is an
/// answer (the client paid for the turn and read its deltas), so a lane the
/// finalizer ends that way counts here too, with `finish error` on its record.
pub(crate) fn record_answer(
    metrics: &mut Metrics,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_tokens: usize,
    image_requests: usize,
) {
    metrics.requests += 1;
    metrics.prompt_tokens += prompt_tokens as u64;
    metrics.completion_tokens += completion_tokens as u64;
    metrics.cached_tokens += cached_tokens as u64;
    metrics.image_requests += image_requests as u64;
}
