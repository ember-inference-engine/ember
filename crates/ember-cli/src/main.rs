//! `ember` — the inspector.
//!
//! Everything here works offline and without a GPU, on either a full package
//! (`.safetensors`) or a bare manifest blob.

// A command dispatcher carries wide parameter lists, one big command enum and
// fixed-width byte readers; `as_chunks` would change every reader's item type for
// no behavioural gain, so the parameter/enum shapes are allowed crate-wide.
#![allow(
    clippy::too_many_arguments,
    clippy::large_enum_variant,
    clippy::type_complexity
)]

// `chunks_exact_to_as_chunks` is not known to every supported clippy version
// (1.94 does not know it; older versions do). Keep the old allowance scoped to the
// modules that contain these byte readers, and allow `unknown_lints` only there: a
// toolchain that still knows the lint and one that does not both accept the
// attribute, while an unknown lint anywhere else still fails `-D warnings`.
#[macro_use]
mod serve_log;
mod admission;
mod chat_frontend;
mod continuous;
#[cfg(test)]
mod dsv41_prompt_golden;
mod http_body;
mod mtp_calibration;
mod mtp_cohort;
mod mtp_serve;
mod mtp_width;
#[cfg(test)]
mod recipe_conformance;
mod serving_receipt;
// The transactional speculative wave adapter The
// serving batch calls `run_wave`/`commit_lanes`; the pure adapter keeps all
// device work behind the launch closure, so it stays CPU-testable.
mod mtp_batch;
// The bounded-accept permit model. The
// poll(2) front in `serve/front.rs` acquires one permit per live reading
// connection and releases it at handoff or close.
mod accept;
mod commands;
mod contract_spec;
mod contract_stage;
mod decode_attn;
mod decode_batch;
mod decode_cover;
mod decode_ladder;
mod decode_share;
mod decode_state;
mod deterministic;
mod diag;
mod engram_delivery;
mod engram_resident;
mod feature_slots;
mod grammar_serve;
#[allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]
mod infer;
#[allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]
mod inspect;
mod launch_plan;
mod logits_gather;
mod modality;
mod prefill_batch;
mod prefill_policy;
mod profile;
mod protocols;
mod rank_group;
mod readonly;
#[allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]
mod serve;
mod stage_dump;
mod step_timeline;
mod world_proxy;

// The serving-side logprob contract (request mapping, SSE chunks, finite
// boundary, dump provenance) and its live serve/session device boundary.
mod logprobs_claim;
mod logprobs_live;
// Kept for the merged contract's attach/dump helpers and their exact tests;
// the live path uses `chat_logprobs_value` and the decoder directly.
#[allow(dead_code)]
mod logprobs_serve;

// T16: the pure transcript-to-`choices[].logprobs` assembler. The live path
// uses the shared decoded-table mapper above; this independent transcript
// assembler remains CPU-tested for its byte-exact contract fixtures.
#[allow(dead_code)]
mod logprobs_wire;

// Stable, offender-specific public request refusals. Pure and CPU-tested here;
// the serve owner applies the one-line validator seam in the integration window.
#[allow(dead_code)]
mod request_refusal;

#[allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]
mod session;

// the executable model plus PX1's package/namespace key: the identity,
// admission and ownership rules the serving path calls. Its table simulator
// and the legacy model stay `#[cfg(test)]` inside the module.
mod prefix_cache;
mod session_cache;
// The disk tier: the checkpoint file codec and its write-behind store.
mod checkpoint_file;
mod checkpoint_store;
mod warm_restart;

// The admission-time token reuse for a re-sent conversation: the last few
// rendered prompts and their ids, with a suffix encode from a segment edge
// .
mod prompt_token_cache;

// The runtime-facing hook state machine plus the serving
// adapter (`ServingPrefixHook`) that exposes the same ticket lifecycle over
// the runtime's own entry store.
mod prefix_hook;

// PX3: the pure prefix-reuse eligibility and safe-rollout policy with stable
// metric reason codes. `serve.rs` maps every generation route onto it.
mod prefix_policy;

// B0.2's disposable **signed** format-4 fixture packages: the
// serving path verifies real Ed25519 signatures, so the negative suites need
// packages that were correctly signed before they were tampered with.
#[cfg(test)]
mod signed_fixture;

// Captures one launch when EMBER_CAPTURE is set. Declared outside the main
// module group: the serving branches add modules there and this line must not
// collide with them.
mod capture;

use commands::*;
use infer::infer;
use inspect::*;
use serve::serve;
use session::*;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use ember_core::{crypto, Graph, Metadata, Package};
use ember_ir::{analysis, b12x_ops, lower, GLUE_OPS};
use std::io::Read;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};

/// The shipped adaptive wave gather, defined with the collector
/// (`world_proxy::WAVE_QUIET_GAP`/`WAVE_GATHER_CAP`) so the CLI default and
/// the boot receipt cannot drift from the constants the CPU tests pin.
const DEFAULT_WAVE_QUIET_GAP_US: u64 = crate::world_proxy::WAVE_QUIET_GAP.as_micros() as u64;
const DEFAULT_WAVE_GATHER_CAP_US: u64 = crate::world_proxy::WAVE_GATHER_CAP.as_micros() as u64;

#[derive(Parser)]
#[command(
    name = "ember",
    about = "A second implementation of the Flare runtime — package inspector"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
    /// KV/state memory hygiene. Global so
    /// the flag can follow any subcommand; `serve` and `infer` consume it.
    #[arg(long, global = true, value_parser = parse_kv_hygiene, default_value_t = ember_core::KvHygiene::Off)]
    kv_hygiene: ember_core::KvHygiene,
}

/// Parse `--kv-hygiene` through the policy's own `FromStr`.
///
/// A bare enum `ValueEnum` here made clap's generated `Serve` parser exceed the
/// default 2 MiB test-thread stack; a function-pointer parser keeps the
/// vocabulary in `ember_core::KvHygiene`, where `off|boot|strict` is defined.
fn parse_kv_hygiene(value: &str) -> Result<ember_core::KvHygiene, String> {
    value.parse()
}

/// Parse one `--cors-origin`: a browser `Origin` value, matched exactly. A
/// trailing slash is the one mistake worth absorbing (an Origin never has one);
/// anything else is the operator's typo and must fail at boot, not silently
/// grant nothing.
fn parse_cors_origin(value: &str) -> Result<String, String> {
    let origin = value.trim_end_matches('/');
    let rest = origin
        .strip_prefix("http://")
        .or_else(|| origin.strip_prefix("https://"));
    let valid = rest.is_some_and(|rest| {
        !rest.is_empty()
            && !rest.contains('/')
            && !rest.contains('?')
            && !rest.contains('#')
            && !rest.contains(char::is_whitespace)
    });
    if !valid {
        return Err("an origin is http://host[:port] or https://host[:port], with no path".into());
    }
    Ok(origin.to_string())
}

#[derive(Subcommand)]
enum Cmd {
    /// Serve a package over HTTP: load it once, then answer requests.
    ///
    /// The first request is a full prefill; every later request resumes the
    /// prefix the previous one cached, so it prefills only its own suffix.
    ///
    /// The fast logits gather copies one shard per destination, then waits for
    /// all ranks. Targets above 32 rows require `EMBER_LOGITS_GATHER=wide`.
    /// `EMBER_LOGITS_GATHER=package` restores the signed `AllGatherHeadsLaunch`;
    /// `EMBER_LOGITS_VERIFY=1` adds that gather and a compare kernel after
    /// each fast chain.
    Serve {
        package: PathBuf,
        #[arg(long, default_value = "fixtures/packages/publisher.json")]
        publisher: PathBuf,
        #[arg(long, default_value_t = 0)]
        gpu: i32,
        /// Local rank of this process. Multi-rank packages require it (or
        /// EMBER_RANK); ember never assumes rank 0.
        #[arg(long)]
        rank: Option<usize>,
        #[arg(long)]
        skip_upload: bool,
        /// Replay the publisher's own virtual-memory layout (the VMM trace reducer).
        #[arg(long)]
        vmm: Option<PathBuf>,
        /// The graph sequence to instantiate, in launch order. With --contract the
        /// ladder is derived per request instead, and this is only a hint.
        #[arg(long, default_value = DEFAULT_SEQUENCE)]
        graphs: String,
        /// Stage each request from the package's own contracts: no capture and no
        /// protocol template, so any package can be served from its declarations.
        #[arg(long)]
        contract: bool,
        /// Engram row delivery. `full` (the default) runs the captured mailbox
        /// handshake, which computes the official model. `skip` stages no rows
        /// and zeroes the compact planes: an explicit, NON-CONFORMANT no-Engram
        /// image, labelled in the boot receipt and the model card.
        #[arg(long, value_enum, value_name = "full|skip", default_value = "full")]
        engram: crate::engram_delivery::EngramMode,
        /// Render chat prompts with thinking disabled. A request may override it
        /// with `"thinking": false`.
        #[arg(long)]
        no_thinking: bool,
        /// Require this bearer token on every request except /health, /metrics
        /// and the two internal witness routes (/internal/record,
        /// /internal/lane).
        #[arg(long)]
        api_key: Option<String>,
        /// Allow browser requests from this origin (`scheme://host[:port]`),
        /// answering preflights and adding the CORS response headers. Repeat
        /// the flag for several origins. Off by default: an agent client does
        /// not need it, and an unlisted origin gets no CORS grant.
        #[arg(
            long = "cors-origin",
            value_name = "ORIGIN",
            value_parser = parse_cors_origin
        )]
        cors_origin: Vec<String>,
        /// Address to listen on. `0.0.0.0` reaches the tailnet; loopback is the
        /// default so a server is not exposed by accident.
        #[arg(long, default_value = "127.0.0.1")]
        bind: String,
        /// Continue a cached prefix instead of prefilling every request. Off by
        /// default. This single-entry path is only byte-verified; --session-cache
        /// (on by default) selects the block-chain variant with a GPU record
        /// (8 sessions x 22 turns, 94% cached, 0 errors, cached answers
        /// identical to cold,.
        #[arg(long)]
        prefix_cache: bool,
        /// Benchmark-only: accept `ignore_eos: true` and `min_tokens` on the
        /// generation routes. Both let a client suppress the package's stop ids
        /// until `max_tokens`; a normal deployment refuses them with a typed 400.
        /// Use only for sustained-decode measurement.
        #[arg(long)]
        allow_ignore_eos: bool,
        /// Ember-only test switch: accept the request-level `ember_test` object
        /// (`session_cache`, `mtp`, `greedy`) on the chat, completions,
        /// responses and messages routes. Off by default; a boot without it
        /// refuses the object with a typed 400.
        #[arg(long)]
        allow_test_requests: bool,
        /// Ember-only test switch: force greedy sampling (`top_k = 1`, argmax)
        /// on every request. Off by default; this is not conformance to
        /// the official runtime and is NOT what `temperature: 0` means (that
        /// resolves to the package default or its range minimum).
        #[arg(long)]
        greedy: bool,
        /// Keep a finished request's KV resident and resume the next request at
        /// its longest 128-token block prefix. `on` enables the same resident
        /// path as --prefix-cache with block-chain matching and auto-pages the
        /// package's mapped KV when --kv-pool-pages is 0, so the resident span
        /// grows through each prompt and answer; `off` restores a full prefill
        /// for every request.
        ///
        /// The default depends on the world size: a multi-rank `--gpus` world
        /// boots `on` (the replay-7 continuous arm served 1,034/1,034 requests
        /// at 271.20 output tok/s with a 98.93 % server cache share and hit
        /// TTFT p50 0.42 s, -11-14T15:58Z;
        /// while a one-device or `--rank`/`--peer` boot keeps the
        /// pre-flip `off` single-rank path. An explicit value always wins.
        /// Earlier GPU record: 8 sessions x 22 turns,
        /// 94.16 % cached, 0 errors, cached answers identical to cold; a
        /// 163,968-token prefix restored in 2.29 s.
        #[arg(long, value_enum)]
        session_cache: Option<crate::session_cache::Switch>,
        /// Answer with the publisher's own ladder: the prompt in two chunks with a
        /// snapshot between them, then speculative (MTP) steps. The default boot
        /// overrides --no-mtp. The pair is resolved by
        /// `parse_cli_from`, so after parse this field holds the resolved boot
        /// (default on). A one-lane adaptive round sizes its verification width
        /// from observed acceptance with the acceptance-adaptive controller (the
        /// default); `EMBER_MTP_WIDTH_CONTROLLER=0` restores the fixed-prior rung
        /// chooser, and any other value refuses the boot.
        #[arg(long, overrides_with = "no_mtp")]
        mtp: bool,
        /// Serve the package's ordinary dense ladder with no speculation — the
        /// pre-626 default boot. Overrides --mtp. Consumed by that parse-time
        /// resolution.
        #[arg(long, overrides_with = "mtp")]
        no_mtp: bool,
        /// Where the first prefill chunk ends under --mtp.
        #[arg(long, default_value_t = 0)]
        prefill_split: usize,
        /// Maximum draft tokens per speculative round, from 0 through the
        /// captured depth (at most 7). 0 serves the package's ordinary graphs
        /// without speculation even though the draft weights stay loaded.
        /// Default: the catalog's captured depth.
        #[arg(long)]
        mtp_draft_tokens: Option<usize>,
        /// Size each round's verification width from observed acceptance and
        /// captured round cost. Overrides --no-mtp-adaptive-verification.
        #[arg(long, overrides_with = "no_mtp_adaptive_verification")]
        mtp_adaptive_verification: bool,
        /// Hold the maximum captured verification width instead of adapting.
        #[arg(long, overrides_with = "mtp_adaptive_verification")]
        no_mtp_adaptive_verification: bool,
        /// Cap the total packed verification rows per round, pending inputs
        /// included. 0 keeps every captured capacity. Requires adaptive
        /// verification.
        #[arg(long)]
        mtp_max_verification_token_budget: Option<usize>,
        /// Exponent on the prefix-survival scores adaptive verification ranks
        /// draft slots by. Values below 1 favor longer prefixes, values above
        /// 1 shorter ones. Default 1.0.
        #[arg(long)]
        mtp_adaptive_verification_alpha: Option<f32>,
        /// Widest prefill chunk the ladder may use. Default: 128 on the reference
        /// (gb202) layout, whose wide rungs are enormous, and 2048 elsewhere - a
        /// package that carries its own cache geometry has small rungs, and a wide
        /// one is 2.3x faster on a 1,200-token prompt for ~13 ms of instantiation.
        #[arg(long)]
        prefill_chunk: Option<usize>,
        /// Prefill chunk policy. `package` (default) keeps the pre-change chunk:
        /// 128 on the reference layout, else the package's declared
        /// `serving.prefill_chunk_size` bounded by its widest captured rung.
        /// `ladder` raises the boot's chunk cap to that widest rung when
        /// `--prefill-chunk` is not explicit, so each window takes the largest
        /// captured `prefillN` that fits. An explicit `--prefill-chunk` always
        /// wins. Batching several prefilling lanes into one launch is separate
        /// (`--prefill-batch`) and needs a graph with `batch_capacity > 1`.
        #[arg(long, value_enum, default_value = "package")]
        prefill_policy: serve::PrefillPolicy,
        /// Cut a 129..256-token final (sampling) prefill remainder into
        /// 128-token launches, avoiding the package's `prefill256` rung. Off by
        /// default: the measured `prefill256` failures came from the legacy
        /// lowerer rebasing its recorded rank-0 pointer, not from the graph.
        /// Set this only to reproduce the old avoidance for diagnosis.
        #[arg(long)]
        prefill_avoid_prefill256: bool,
        /// Prefill attention for 512-wide full-attention layers. `auto` uses the
        /// lane kernel the package's own cubin exports for text-only requests;
        /// `paged` keeps the catalog's paged fallback (the A/B control arm).
        #[arg(long, value_enum, default_value = "auto")]
        prefill_attn: serve::PrefillAttn,
        /// Cohort prefill for a package that signs a prefill graph with
        /// `batch_capacity > 1`. `auto` uses such a graph when it exists and
        /// otherwise keeps the serial per-lane ladder; `off` never looks; `require`
        /// refuses boot when the package declares no wide prefill graph. A
        /// `batch_capacity: 1` graph is never given more than one lane's rows.
        #[arg(long, value_enum, default_value = "auto")]
        prefill_batch: serve::PrefillBatch,
        /// Decode attention for the split-KV path. `auto` uses the M22 heads
        /// kernel (one K/V tile per split for every query head of the K/V head)
        /// when the package's shape is one it covers; `package` keeps the
        /// catalog's split kernel and the publisher's split count (the A/B
        /// control arm).
        #[arg(long, value_enum, default_value = "auto")]
        decode_attn: serve::DecodeAttn,
        /// Dense decode kernels. `package` keeps the signed graph's split/fold
        /// pair and FP8 GEMV (the default). `ember` routes a `decodeN` graph
        /// through the phase-5 Ember-owned multi-row step per kernel class: the
        /// split/fold pair when it validates, and the final logits GEMV when it
        /// is the frozen DSV41 ABI baked for the wave's rows. A class that
        /// disagrees keeps the package's kernels without vetoing the other. The
        /// seam never widens a graph, so a partial group narrower than the
        /// declared `decodeN` also stays on the package kernels. Intended for
        /// `--batched-decode` waves.
        #[arg(long, value_enum, default_value = "package")]
        decode_step: serve::DecodeStep,
        /// Dense decode state base. `package` keeps the signed graph's
        /// `UnifiedDecodeKernel` arguments (the default). `shift` moves every
        /// attention state base by exactly one state row stride (`0x2e7200`)
        /// so compact row `r` reads state row `r + 1`, the row the one-based
        /// concat writer filled; it applies to `decodeN` graphs with N >= 2
        /// only. The single-row `decode1` path is unchanged.
        #[arg(long, value_enum, default_value = "package")]
        decode_state_base: serve::DecodeStateBase,
        /// Wave scheduler for dense decode.
        ///
        /// `cover` (the default) picks the cheapest per-step cover from the
        /// seed table: one padded launch of the smallest captured width
        /// covering the live cohort, or the cheapest exact-width decomposition.
        /// A decomposition must be more than 5 % cheaper to win, so a near-tie
        /// keeps one launch.
        /// `serial` keeps the one-request-per-wave path. `batched` keeps one
        /// `decodeN` launch per exact captured width for the whole wave (the
        /// row-0 experiment,. `per-lane` forms up to `--max-batch`
        /// lanes and launches one `decode1` graph per lane; the pre-fix arm
        /// lost answers once a second lane was admitted, but the
        /// prefill fix measured makes 4/8/32 lanes match serial and
        /// scores 95.54 % (1,178/1,233) on the full C32 set, so this is the
        /// measured reference arm. `padded` is official Flare's dense cohort
        /// policy: one `decodeN` launch per step, the smallest captured width
        /// that covers the live rows, ascending slot order, and the capture's
        /// trailing rows staged with the package's padding values.
        #[arg(long, value_enum, default_value = "cover")]
        decode_wave: serve::DecodeWave,
        /// Captured widths the batched exact-width ladder must not select,
        /// comma-separated; `none` (the default) disables the switch.
        ///
        /// An excluded width `W` is never a launch group, so `W` live rows run
        /// as the package's next smaller captured widths (`8 -> 4+4`,
        /// `7 -> 4+2+1`). This is a diagnostic switch for isolating a broken
        /// captured graph; it defaults to no exclusions, so `decode8` is a
        /// normal captured width again. The `cover` policy removes excluded
        /// widths from both candidates: it neither launches one padded nor uses
        /// one in a decomposition. `batched` filters the exact ladder the same
        /// way; `padded` launches one covering graph from the full ladder and
        /// ignores the list.
        #[arg(long)]
        decode_exclude_widths: Option<String>,
        /// Diagnostic determinism mode: make a boot a function of its request
        /// sequence rather than of arrival timing, cache history or residual
        /// device bytes. It forces one wave at a time (no mid-wave joins),
        /// canonical slot order by request identity, one prefill at a time, no
        /// prefix/session cache, no MTP, no cohort prefill and no KV pool. (The
        /// unbacked-byte clear is the official loader's unconditional pass now,
        /// not a switch;.
        ///
        /// An optional level selects how far the control goes. `host` is the
        ///  behaviour (the A/A negative control); `full`, the default when
        /// the flag is given, adds the D2 collective departure fence of
        ///  a peer-mapped monotonic counter per rank, one
        /// fence node after every package collective in the allow-list
        /// (`OneshotLaunch`, `TwoShotBf16Launch`, `AllGatherHeadsLaunch`).
        /// `full` fences the tail sampling-broadcast `AllGatherHeadsLaunch`;
        /// the hot logits gather is the one record the fast chain replaces and
        /// is not a separate site. `full` needs the four-rank same-process
        /// world (`--gpus 0,1,2,3`) and refuses a cross-rank collective outside
        /// that allow-list. The level is attached with `=`
        /// (`--deterministic=host`), so the bare flag before the package
        /// positional is not mistaken for a value.
        ///
        /// The decode wave and `--max-batch` still choose the graph width, so
        /// `--max-batch 8` with `--decode-wave padded` exercises `decode8`.
        /// Off by default; a diagnostic run is not a serving configuration.
        /// See and
        /// .
        #[arg(
            long,
            alias = "deterministic-run",
            value_enum,
            num_args = 0..=1,
            require_equals = true,
            default_missing_value = "full"
        )]
        deterministic: Option<crate::deterministic::Level>,
        /// Diagnostic teacher-forcing for `/v1/completions`: accept
        /// `forced_tokens` and run the decode launches on that fixed token
        /// sequence, returning the per-step top-k from the package's logprob
        /// table. Off by default; without it the field is refused. Intended for
        /// the width comparison.
        #[arg(long)]
        diagnostic_forced_decode: bool,
        /// Requests a rank may hold for admission. This flag bounds the
        /// admission queue and is the wave-width ceiling: with the default
        /// `--decode-wave cover`, a value above one forms multi-lane cohorts
        /// sized by the cheapest measured cover.
        ///
        /// The default depends on the world size: a multi-rank `--gpus` world
        /// boots 32, the replay-7 arm's boot cap. It is a ceiling
        /// above every measured cohort, not a measured width: the earlier replay's live
        /// lanes topped at 20 and held 13-16 lanes for most of its wall
        /// and the earlier replay's widest wave was 15
        /// lanes. A one-device or `--rank`/`--peer` boot keeps the pre-flip
        /// single-lane default of 1. `serial` forces one request per wave, and
        /// the probe-only `EMBER_WAVE_MAX` can widen a wave up to this bound.
        #[arg(long)]
        max_batch: Option<usize>,
        /// Legacy alias for `--decode-wave batched` (exact captured widths).
        ///
        /// The batched arm is **not safe** on the DSV41 gb202 package: every
        /// multi-row dense launch publishes a degenerate compact row 0 at
        /// temperature 0 (`[5,...]`), while the same requests served one per
        /// wave answer correctly. Kept for reproduction boots; the
        /// width-8 exclusion that used to make the historical 8-lane arm fail
        /// is gone, so the default batched ladder launches `decode8` normally.
        /// The probe-only `EMBER_WAVE_MAX` can also widen the wave
        /// independently, bounded by `--max-batch`.
        #[arg(long, conflicts_with = "decode_wave")]
        batched_decode: bool,
        /// Admission settle window in microseconds: the longest a busy dispatch
        /// loop waits after the last arrival for companions before forming a
        /// wave. With the adaptive default an idle
        /// loop takes immediately; the window applies only while another wave
        /// is already in flight. 0 restores the legacy recv+try_iter snapshot
        /// and is the no-wait control arm.
        #[arg(long, default_value_t = 2000)]
        batch_settle_us: u64,
        /// No-starvation bound in microseconds from the oldest queued job's
        /// arrival. 0 derives max(settle, min(2*settle, 10000)); an explicit
        /// value is raised to at least --batch-settle-us.
        #[arg(long, default_value_t = 0)]
        batch_hold_us: u64,
        /// Admission settle behaviour. `adaptive` (default) takes a ready job
        /// immediately when no wave is decoding; the settle/hold window applies
        /// only while a wave is already in flight. `fixed` is the pre-adaptive
        /// control arm: always wait up to --batch-settle-us.
        #[arg(long, value_enum, default_value = "adaptive")]
        batch_settle_mode: crate::admission::SettleMode,
        /// World-front wave settle in microseconds. In the default `adaptive`
        /// mode the front follows the arrivals instead: it keeps collecting
        /// while the gap since the last head is below --wave-quiet-gap-us, up
        /// to --wave-gather-cap-us. A zero value takes what is already queued
        /// in either mode (the diagnostic arm). In `fixed` mode this is the
        /// window from the first arrival on every wave, and it is the only
        /// place a value above the idle gather is still used. Separate from
        /// --batch-settle-us on purpose: the rank's admission settle applies to
        /// control GETs too, so a one-second rank settle made every
        /// /internal/record digest cost one second per rank.
        #[arg(long, default_value_t = 2000)]
        wave_settle_us: u64,
        /// World-front wave settle behaviour. `adaptive` (default) follows the
        /// arrivals: after the first post the front keeps collecting while the
        /// next head arrives within --wave-quiet-gap-us, up to
        /// --wave-gather-cap-us and --max-batch. `fixed` waits
        /// --wave-settle-us from the first arrival on every wave, the
        /// pre-adaptive control arm for the profile.
        #[arg(long, value_enum, default_value = "adaptive")]
        wave_settle_mode: crate::admission::SettleMode,
        /// The adaptive gather's quiet gap in microseconds: after an arrival
        /// the front may wait this long for the next head. 700 us is 2.3x the
        /// widest measured inter-post gap of a closed-loop client (125-300 us),
        /// and it is the whole added first-token wait of a lone request. 0
        /// disables the gather (take what is already queued).
        #[arg(long, default_value_t = DEFAULT_WAVE_QUIET_GAP_US)]
        wave_quiet_gap_us: u64,
        /// The adaptive gather's cap in microseconds from the first arrival of
        /// a cohort. 32 posts 280 us apart span 8.68 ms and close one quiet gap
        /// later (9.38 ms), so 12 ms covers the measured burst; the cost is the
        /// worst case for a trickle that never goes quiet for one gap. 0
        /// disables the gather (take what is already queued).
        #[arg(long, default_value_t = DEFAULT_WAVE_GATHER_CAP_US)]
        wave_gather_cap_us: u64,
        /// Admission mode. `continuous` lets the front hand a new cohort to
        /// every rank while the previous cohort is still decoding; every rank
        /// applies the same membership delta at the same decode-step boundary
        /// . `wave` is the control arm: a request that
        /// arrives while a cohort decodes waits for that cohort to finish.
        ///
        /// The default depends on the world size: a multi-rank `--gpus` world
        /// boots `continuous`, while a one-device boot (`--gpus <device>`,
        /// `--gpu N`) and a `--rank`/`--peer` boot keep the pre-flip `wave`
        /// single-rank path. An explicit `continuous` still needs a world
        /// front and is otherwise refused typed.
        #[arg(long, value_enum)]
        admission: Option<crate::continuous::AdmissionMode>,
        /// Widest prompt chunk a lane admitted at a continuous join boundary
        /// may prefill in one decode boundary, in tokens. Only that lane's
        /// scoped prefill ladder is capped, so the running lanes stall by at
        /// most one prefill launch; a cold prompt and the initial wave keep
        /// the package/CLI boot prefill chunk. The launch count and the ladder
        /// are otherwise the package's own. Ignored by `--admission wave`.
        /// 1024 is the measured join chunk: 89 ms per launch and 11,500
        /// prompt tokens per second on the DSV41 package; 128 was the slowest
        /// arm of the 16-client swarm.
        /// The rung is not narrowed to buy decode latency: with
        /// `EMBER_ADMISSION_DECODE_SHARE=s` set (0 < s < 1) the boundary loop
        /// runs the decoding lanes' share of decode steps after each rung
        /// instead; a lone speculative decoder keeps one round
        /// (leader-only width table). A wider rung is available to a lone joiner
        /// by raising this flag to a package rung: 2048/4096 are the DSV41 rungs
        /// at 139/265 ms; a warm 32.6k prompt hit 12.4k tok/s at 4096.
        #[arg(long, default_value_t = 1024)]
        admission_prefill_chunk: usize,
        /// Bounded admission queue depth. Overflow answers
        /// 429 with Retry-After; must be >= --max-batch.
        ///
        /// The default depends on the world size: a multi-rank `--gpus` world
        /// boots 64, the replay-7 arm's value. That value is a sizing model
        /// (32 closed-loop clients plus the 32-lane cohort ceiling), not a
        /// measured bound: the earlier replay's measured live widths topped at 20 lanes
        /// and its queue never filled
        /// . A one-device or `--rank`/`--peer`
        /// boot keeps the pre-flip single-rank default of 16. The continuous
        /// front parks its collector at `inflight >= max_queue`, so a default
        /// below the client count turns ordinary arrival bursts into counted
        /// replay failures.
        #[arg(long)]
        max_queue: Option<usize>,
        /// Bounded HTTP front: sockets that may hold a reader
        /// permit at once. Defaults to `max(--max-queue + --max-batch + 32, 64)`
        /// (128 on a multi-rank world's flipped defaults, 64 on the pre-flip
        /// single-rank defaults), so a full queue cannot starve readers and the
        /// boot warning cannot fire on defaults; 0 restores the
        /// diagnostics-only unbounded mode.
        #[arg(long)]
        max_connections: Option<usize>,
        /// Total header+body read deadline for one connection, in seconds
        /// . An incomplete request is closed and counted; 0 is
        /// invalid because a zero socket timeout means "block forever".
        #[arg(long, default_value_t = 30)]
        http_read_timeout: u64,
        /// Gap between SSE `: keep-alive` comment frames on a committed stream
        /// that has not published its first token yet, in seconds. A cold
        /// long-prompt prefill produces no token for ~40 s; this keeps the 200
        /// visibly alive for clients, proxies and load balancers. 0 disables
        /// the frames.
        #[arg(long, default_value_t = crate::serve::SSE_KEEPALIVE_DEFAULT_SECS)]
        sse_keepalive: u64,
        /// How long one rank may wait at the world launch gate for its peers,
        /// in milliseconds. The gate is a liveness backstop: a rank that never
        /// arrives must fail the world typed instead of parking it. 30000 is
        /// two orders of magnitude above the longest legal launch (a first-use
        /// graph instantiation, measured at ~262 ms), and far below the old
        /// hard-coded 600 s. Lower it only on a host you know is faster than
        /// its slowest legal launch.
        #[arg(long, default_value_t = crate::rank_group::DEFAULT_LAUNCH_GATE_TIMEOUT_MS)]
        launch_gate_timeout_ms: u64,
        /// GiB of KV cache. An explicit budget is split across the cache planes the
        /// package declares by address; a package that leaves them for the runtime to
        /// place gets a region mapped instead. The package's state pool and the
        /// snapshot pool are mapped whole and are not charged to it. A request that
        /// needs more pages than the budget backs is refused with 400
        /// `context_limit`. 0 keeps the package's geometry, clamped to free memory.
        #[arg(long, default_value_t = 0)]
        cache_gib: u64,
        /// Fixed KV page pool for paged request leases. N leases a
        /// request's prompt + max_tokens pages from one pool and returns them
        /// when it finishes; a request that does not fit is refused with 503
        /// `kv_pool_exhausted` before decode. Requires --contract, a declared
        /// page table and a declared page size. 0 keeps the legacy static
        /// per-lane slices, except under --session-cache on where 0 auto-pages
        /// the package's whole mapped KV set so a hit can grow through the
        /// answer (no extra device KV memory). An explicit N always wins.
        #[arg(long, default_value_t = 0)]
        kv_pool_pages: usize,
        /// Park every resident idle session's KV rows and session-cache record
        /// to this directory on SIGINT, and re-admit them on the next boot of
        /// the same package and binary. Off when unset. Requires
        /// `--session-cache on` and a pooled KV mapping; a mismatch of the
        /// package content id, binary, layout or page/state geometry refuses
        /// the whole store and boots cold, while a record whose own plane/row
        /// geometry or lease is refused is skipped. Single-rank only.
        #[arg(long, value_name = "DIR")]
        warm_restart_dir: Option<PathBuf>,
        /// Total bytes a warm-restart store may hold (default 6 GiB: the
        /// the 36 x 164.5k sessions are 5,383,618,560 B of payload,
        /// 5,407,330,212 B framed). This bounds the writer; the reader has no
        /// limit. A park that would cross the bound stops and leaves the
        /// remaining sessions cold.
        #[arg(long, default_value_t = crate::warm_restart::DEFAULT_LIMIT_BYTES)]
        warm_restart_bytes: u64,
        /// Keep and restore content-addressed prefix checkpoints under DIR.
        /// Off by default; see README "Persistent checkpoints".
        #[arg(long, value_name = "DIR")]
        checkpoint_dir: Option<PathBuf>,
        /// Cache patch table, if this package has one. A table is the captured
        /// cache geometry of one package's boot, so there is no safe default:
        /// writing another package's table faults inside cuMemcpyHtoD.
        #[arg(long)]
        patches: Option<PathBuf>,
        #[arg(long)]
        no_cache: bool,
        /// Protocol template for template replay. Optional: without one, the
        /// boot stages from the package's signed declarations (contract
        /// serving) when they are present; --contract states the same source
        /// explicitly.
        #[arg(long)]
        synth_template: Option<PathBuf>,
        #[arg(long, default_value_t = 8000)]
        port: u16,
        /// Tokens of the prompt treated as the cacheable prefix.
        #[arg(long)]
        prefix_tokens: Option<usize>,
        /// Operator cap on the output budget, in tokens. Default: none. A
        /// request that omits `max_tokens` runs until stop, EOS or the
        /// remaining window this boot backs (the declared context, lowered to
        /// the mapped KV); a client's explicit limit is lowered to this cap.
        /// Set it to bound the worst-case answer on a served package.
        #[arg(long)]
        max_new_tokens: Option<i64>,
        #[arg(long, default_value_t = 0.7)]
        temperature: f32,
        /// AC-coupled RMS floor (full scale) below which an audio upload is
        /// refused as `no_speech`. The default is 1e-3 (-60 dBFS); 0 disables
        /// the gate (diagnostics only).
        #[arg(long, default_value_t = ember_core::audio::NO_SPEECH_RMS_FLOOR)]
        audio_silence_rms: f32,
        #[arg(long, default_value_t = 0.95)]
        top_p: f32,
        #[arg(long, default_value_t = 20)]
        top_k: i32,
        /// Peer rendezvous address. Repeatable: a bare `<HOST:PORT>` is the
        /// two-rank shorthand for the single other rank, while
        /// `<RANK=HOST:PORT>` names each peer explicitly and may be repeated
        /// for any N-rank package. This rank binds --rendezvous-bind, dials
        /// every peer, and proves the whole world with one collective before
        /// refusing graph execution. Omitting it on a multi-rank serve is a
        /// typed refusal, not a rank-0-only boot.
        #[arg(long, value_name = "HOST:PORT|RANK=HOST:PORT", action = clap::ArgAction::Append)]
        peer: Vec<String>,
        /// This rank's fixed rendezvous address. Port 0 is refused when
        /// --peer is set because every peer's rank table needs a dialable
        /// port.
        #[arg(long, default_value = "127.0.0.1:0")]
        rendezvous_bind: SocketAddr,
        /// One deadline for the N-rank handshake and collective.
        #[arg(long, default_value_t = 60_000)]
        rendezvous_timeout_ms: u64,
        /// Same-process tensor-parallel world: a comma-separated list of device
        /// ordinals, one per rank in rank order (for example `0,1,2,3`). Every
        /// rank runs as a thread in this process with its own CUDA context; the
        /// ranks map disjoint VA sets, peer views are read at the owner's
        /// address, and every graph launch is held at one lockstep gate until
        /// all ranks commit. The published port answers only when every rank
        /// returned the same body and completion record. Mutually exclusive
        /// with --rank and --peer.
        #[arg(long, value_name = "LIST")]
        gpus: Option<String>,
        /// Run today's full streaming payload-2 authentication to first
        /// listener: every stored byte, chunk chain, asset and content id is
        /// re-hashed before admission. This is the explicit audit mode; the
        /// default boot is signature-gated and defers those hashes.
        #[arg(long)]
        paranoid: bool,
        /// Persistent payload-2 verification receipts, keyed by package id and
        /// span content id. Defaults to $EMBER_RECEIPT_CACHE, else
        /// $XDG_CACHE_HOME/ember/payload2-receipts.json, else
        /// $HOME/.cache/ember/payload2-receipts.json.
        #[arg(long, value_name = "PATH")]
        receipt_cache: Option<PathBuf>,
        /// Disable the receipt cache. A fast boot still verifies in the
        /// background; it just does not reuse a previous boot's proof.
        #[arg(long)]
        no_receipts: bool,
    },
    /// Summarise a package or a bare manifest blob.
    Inspect {
        path: PathBuf,
        #[arg(long)]
        json: bool,
        #[arg(long)]
        all_graphs: bool,
        /// Publisher profile. When given, a payload-format-2 package is
        /// authenticated (signed bodies, stored data and content id) before
        /// any declaration is reported as verified.
        #[arg(long)]
        publisher: Option<PathBuf>,
        /// Refuse a package that carries no content_id. A present id is
        /// recomputed and compared even without --publisher; only the
        /// signature half then remains unchecked.
        #[arg(long)]
        require_content_id: bool,
        #[command(flatten)]
        readonly: crate::readonly::Args,
    },
    /// Report the adaptive one-lane rule for a signed package and target hardware,
    /// without starting a server. Assumes a launchable rung and no request caps.
    OneLaneRule {
        package: PathBuf,
        #[arg(long)]
        publisher: PathBuf,
        /// Serving device name and SM as emitted by the runtime's card key.
        #[arg(long)]
        card_key: String,
        /// Actual number of ranks in the serving world.
        #[arg(long)]
        tp: usize,
    },
    /// Print a package's graph catalogue: every graph's signed signature and
    /// the SHA-256 of the bytes the runtime will instantiate.
    ///
    /// The graph bytes are read through the authenticated carrier path, so a
    /// payload-2 package is admitted first (a warm receipt makes that pass
    /// cheap). `tools/verify-package` consumes this document to prove that a
    /// candidate package did not change a graph the base package carries.
    Graphs {
        package: PathBuf,
        #[arg(long)]
        json: bool,
        /// Publisher profile. Required: the graph bytes are read only through
        /// the signature-verified carrier.
        #[arg(long)]
        publisher: PathBuf,
        /// Namespace to verify under. Defaults to the one the publisher
        /// profile declares; a package keyed under another namespace otherwise
        /// fails to decrypt with `InvalidTag`, which reads as a crypto bug.
        #[arg(long)]
        namespace: Option<String>,
        /// Ranks to print: `all` (default) or a comma list (`0,2`). A
        /// tensor-parallel package carries one signed catalogue per rank.
        #[arg(long, default_value = "all")]
        ranks: String,
        #[command(flatten)]
        readonly: crate::readonly::Args,
    },
    /// Verify the four Ed25519 section signatures.
    Verify {
        manifest: PathBuf,
        #[arg(long)]
        publisher: PathBuf,
        /// Namespace to verify under. Defaults to the one the publisher profile
        /// declares; a package keyed under another namespace otherwise fails to
        /// decrypt with `InvalidTag`, which reads as a crypto bug.
        #[arg(long)]
        namespace: Option<String>,
        /// Refuse a legacy package that carries no content_id. Presence is
        /// enforced here; a present id is always recomputed and compared.
        #[arg(long)]
        require_content_id: bool,
        /// Run the complete streaming payload-2 pass. Without it a v2.1
        /// package is verified from its signed per-slice digest table and the
        /// 4 KiB prefix/suffix witnesses; v1/v2 and undeclared packages keep
        /// the full pass.
        #[arg(long)]
        full: bool,
        /// Enable production-trust mode: the publisher key must be listed as a
        /// non-development, non-revoked publisher in this trust root
        /// (`flare.publisher-trust-root.v1`). The committed root lives at
        /// `trust/production-trust-root.json`.
        #[arg(long, value_name = "TRUST_ROOT")]
        require_production_publisher: Option<PathBuf>,
    },
    /// Install-time content-ID seal: run the complete payload-2 pass and
    /// write a receipt the first serving boot can trust instead of starting
    /// the cold background verification.
    Seal {
        manifest: PathBuf,
        #[arg(long)]
        publisher: PathBuf,
        /// Receipt cache to write. Defaults to the same path `serve` reads
        /// (`$EMBER_RECEIPT_CACHE`, else `$XDG_CACHE_HOME/ember`, else
        /// `$HOME/.cache/ember`).
        #[arg(long)]
        receipt_cache: Option<PathBuf>,
    },
    /// Print the kernel catalog, optionally annotated with a graph's usage.
    Catalog {
        manifest: PathBuf,
        #[arg(long)]
        graph: Option<PathBuf>,
        #[arg(long, default_value_t = 40)]
        limit: usize,
    },
    /// Decode a decrypted graph blob.
    Graph {
        graph: PathBuf,
        #[arg(long)]
        catalog: Option<PathBuf>,
        #[arg(long, default_value_t = 20)]
        limit: usize,
        #[arg(long)]
        json: bool,
    },
    /// Lower a graph to the typed IR and classify its nodes.
    Map {
        manifest: PathBuf,
        graph: PathBuf,
        #[arg(long, default_value_t = 96)]
        layers: usize,
        #[arg(long)]
        json: bool,
    },
    /// Decrypt one table-3 resource from a package.
    Decrypt {
        package: PathBuf,
        #[arg(long)]
        publisher: PathBuf,
        /// Table-3 row index. Ignored when `--name` names a file instead.
        #[arg(long, default_value_t = 0)]
        index: usize,
        /// A file from the package's file table (`graph-67.bin`, `module-3`),
        /// resolved to its table-3 row so a graph can be decoded without
        /// hunting for the index.
        #[arg(long)]
        name: Option<String>,
        /// Namespace to verify under. Defaults to the one the publisher profile
        /// declares; a package keyed under another namespace otherwise fails to
        /// decrypt with `InvalidTag`, which reads as a crypto bug.
        #[arg(long)]
        namespace: Option<String>,
        #[arg(short, long)]
        out: Option<PathBuf>,
        #[command(flatten)]
        readonly: crate::readonly::Args,
    },
    /// Decrypt one module's cubin by module name (`module-3`).
    Module {
        package: PathBuf,
        #[arg(long)]
        name: String,
        #[arg(long, default_value = "fixtures/packages/publisher.json")]
        publisher: PathBuf,
        /// Namespace to verify under. Defaults to the one the publisher profile
        /// declares; a package keyed under another namespace otherwise fails to
        /// decrypt with `InvalidTag`, which reads as a crypto bug.
        #[arg(long)]
        namespace: Option<String>,
        #[arg(short, long)]
        out: PathBuf,
    },
    /// Parse a captured request frame into named staging blocks.
    Frame {
        /// The capture log (`HtoD addr=… len=… data=…`, `GraphLaunch`).
        log: PathBuf,
        #[arg(long)]
        manifest: PathBuf,
        /// Dump every write, not just the block summary.
        #[arg(long)]
        verbose: bool,
        #[arg(long)]
        json: bool,
    },
    /// Preprocess an image into the vision graph's staged inputs.
    Vision {
        /// Raw 8-bit RGB pixels, packed (no header).
        #[arg(long)]
        rgb: PathBuf,
        #[arg(long)]
        width: usize,
        #[arg(long)]
        height: usize,
        /// Image contract from the package's `vision` section.
        #[arg(long, default_value_t = 65536)]
        min_pixels: u64,
        #[arg(long, default_value_t = 16777216)]
        max_pixels: u64,
        /// Write the staged pixel values (f32 LE) here, for comparison with a capture.
        #[arg(long)]
        pixels_out: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Encode text or decode ids with the package's own tokenizer.
    Tokens {
        package: PathBuf,
        /// Text to encode.
        #[arg(long)]
        text: Option<String>,
        /// Read the text to encode from this file (no 128 KiB argv limit).
        #[arg(long)]
        text_file: Option<PathBuf>,
        /// Comma-separated ids to decode.
        #[arg(long)]
        ids: Option<String>,
        /// Print the tokenizer inventory instead.
        #[arg(long)]
        info: bool,
        /// Write `tokenizer.json` and `chat_template.txt` into this directory.
        #[arg(long)]
        dump: Option<PathBuf>,
        /// Render this as a user message through the package's chat template.
        #[arg(long)]
        chat: Option<String>,
        /// Read the user message to render from this file (no 128 KiB argv limit).
        #[arg(long)]
        chat_file: Option<PathBuf>,
        /// Print the rendered text instead of ids.
        #[arg(long)]
        render: bool,
        /// Publisher profile. Required for payload-format-2 packages: their
        /// tokenizer and chat template are signed assets, read only after
        /// authentication.
        #[arg(long)]
        publisher: Option<PathBuf>,
        /// Refuse a package that carries no content_id. A present id is
        /// verified during payload-2 authentication; this flag only adds the
        /// presence requirement.
        #[arg(long)]
        require_content_id: bool,
        #[arg(long)]
        json: bool,
        #[command(flatten)]
        readonly: crate::readonly::Args,
    },
    /// Print the Engram/PLE table geometry and the row ids a token sequence maps to.
    Ple {
        package: PathBuf,
        /// Comma-separated token ids; defaults to a short probe.
        #[arg(long)]
        tokens: Option<String>,
        /// Pad id for n-gram windows; defaults to the package's Engram
        /// `pad_token_id` (248044 here). Anything else is an experiment.
        #[arg(long)]
        pad: Option<i64>,
        /// Select one payload-2 Engram table by layer when the package
        /// carries more than one. Format 4 packages have exactly one table.
        #[arg(long)]
        layer: Option<u32>,
        /// Write the fetched PLE bytes for these tokens to a file (`weights`),
        /// for byte comparison against a captured dump.
        #[arg(long)]
        rows_out: Option<PathBuf>,
        /// Publisher profile. Required before reading rows from a
        /// payload-format-2 package: its synthetic image is authenticated
        /// first.
        #[arg(long)]
        publisher: Option<PathBuf>,
        #[arg(long)]
        json: bool,
        #[command(flatten)]
        readonly: crate::readonly::Args,
    },
    /// Print the load plan: reservations, allocations, scheduler buffers.
    Plan {
        manifest: PathBuf,
        /// Emit the runtime's boot transcript (dry run, no GPU).
        #[arg(long)]
        boot: bool,
        #[arg(long)]
        json: bool,
        /// Local rank to plan. Multi-rank packages require it (or EMBER_RANK).
        #[arg(long)]
        rank: Option<usize>,
        /// Publisher profile. Required for payload-format-2 packages: their
        /// signed contract and page geometry are read only after authentication.
        #[arg(long)]
        publisher: Option<PathBuf>,
        /// Refuse a package that carries no content_id. A present id is
        /// verified during payload-2 authentication; this flag only adds the
        /// presence requirement.
        #[arg(long)]
        require_content_id: bool,
        #[command(flatten)]
        readonly: crate::readonly::Args,
    },
    /// Print the graph contracts: what each graph stages and where it comes from.
    Contract {
        package: PathBuf,
        /// Only this graph (prefix match is exact).
        #[arg(long)]
        graph: Option<String>,
        /// Print the enclosing model contract - vocabulary, cache page size, vision
        /// capacities, frontend layout - instead of the graph bindings.
        #[arg(long)]
        model: bool,
        #[arg(long)]
        json: bool,
        /// Publisher profile. Required for a payload-format-2 package: its
        /// contract is read only after authentication. Without it the receipt
        /// flags have no effect and the tail scan runs as before.
        #[arg(long)]
        publisher: Option<PathBuf>,
        #[command(flatten)]
        readonly: crate::readonly::Args,
    },
    /// Stage one graph from the package's own contract, with no capture.
    ///
    /// Prints the buffers this build would write before the launch, in the
    /// contract's order, with the byte lengths the runtime uses. This is the
    /// derivation a foreign package needs: its host stages into mapped memory and
    /// copies device-to-device, which a copy interposer cannot see.
    Stage {
        package: PathBuf,
        /// The graph to stage (`prefill128`, `decode1`, `init1`).
        #[arg(long)]
        graph: String,
        /// The chunk's token ids, comma separated (`248045,846,198`).
        #[arg(long, value_delimiter = ',')]
        tokens: Vec<u32>,
        /// The whole prompt's ids, which the histogram counts. Defaults to
        /// `--tokens`.
        #[arg(long, value_delimiter = ',')]
        prompt: Vec<u32>,
        /// The token a decode step consumes.
        #[arg(long, default_value_t = -1)]
        pending: i64,
        /// Position of the first token.
        #[arg(long, default_value_t = 0)]
        positions_start: usize,
        /// Tokens the request has already processed (the snapshot endpoint).
        #[arg(long, default_value_t = 0)]
        consumed: i64,
        /// The request's pages, comma separated (`0,1`).
        #[arg(long, value_delimiter = ',')]
        pages: Vec<i32>,
        /// The live request row.
        #[arg(long, default_value_t = 0)]
        slot: i64,
        #[arg(long, default_value_t = 1)]
        generation: i64,
        /// State command: `snapshot`, `restore`, `init`, or `none`.
        #[arg(long, default_value = "none")]
        state: String,
        /// Slot the state command reads, and the slot it writes.
        #[arg(long, default_value_t = 1)]
        state_source: i64,
        #[arg(long, default_value_t = 2)]
        state_destination: i64,
        /// Tokens the state command will have covered.
        #[arg(long, default_value_t = 0)]
        expected_consumed: i64,
        #[arg(long, default_value_t = 8)]
        max_new_tokens: u32,
        /// Stop token ids, comma separated.
        #[arg(long, value_delimiter = ',')]
        eos: Vec<u32>,
        /// Print the staged bytes, not only their shape.
        #[arg(long)]
        data: bool,
        #[arg(long)]
        json: bool,
    },
    /// Print the frontend settings the package declares: stop ids, the image
    /// processor's pixel bounds, and the tokens that stand for an image patch.
    Frontend {
        package: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Verify an executable region: decrypt every table-3 row and re-encrypt it.
    Region {
        manifest: PathBuf,
        region: PathBuf,
        #[arg(long)]
        publisher: PathBuf,
        /// Namespace to verify under. Defaults to the one the publisher profile
        /// declares; a package keyed under another namespace otherwise fails to
        /// decrypt with `InvalidTag`, which reads as a crypto bug.
        #[arg(long)]
        namespace: Option<String>,
        /// Stop after N rows (0 = all).
        #[arg(long, default_value_t = 0)]
        limit: usize,
    },
    /// Load a package into GPU memory (requires --features cuda).
    Load {
        package: PathBuf,
        #[arg(long, default_value = "fixtures/packages/publisher.json")]
        publisher: PathBuf,
        /// Namespace to verify under. Defaults to the one the publisher profile
        /// declares; a package keyed under another namespace otherwise fails to
        /// decrypt with `InvalidTag`, which reads as a crypto bug.
        #[arg(long)]
        namespace: Option<String>,
        #[arg(long, default_value_t = 0)]
        gpu: i32,
        /// Local rank of this process. Multi-rank packages require it (or
        /// EMBER_RANK); ember never assumes rank 0.
        #[arg(long)]
        rank: Option<usize>,
        /// Map allocations but do not copy weights.
        #[arg(long)]
        skip_upload: bool,
        /// Stop after N payload allocations (smoke test).
        #[arg(long, default_value_t = 0)]
        limit: usize,
        /// Decrypt and load cubins after the upload.
        #[arg(long)]
        kernels: bool,
        /// Stop after N cubins.
        #[arg(long, default_value_t = 0)]
        kernel_limit: usize,
    },
    /// CPU preflight of a two-rank package: verify both ranks, derive both
    /// schedules, rendezvous over loopback, and all-reduce a real rank view.
    ///
    /// This does not open a GPU or launch a graph; it proves the rank and
    /// collective contract that the serving path needs.
    RankCheck {
        package: PathBuf,
        #[arg(long, default_value = "fixtures/packages/publisher.json")]
        publisher: PathBuf,
        /// Rendezvous deadline for the two rank threads.
        #[arg(long, default_value_t = 2000)]
        timeout_ms: u64,
        /// Prove the same-process world mapping: disjoint owned VA sets and
        /// every PEER view resolved to exactly one owner. ABI5 packages whose
        /// ranks are separate processes may legitimately share VAs and keep
        /// the flag off (the default).
        #[arg(long)]
        same_process: bool,
    },
    /// Enumerate CUDA devices as this process sees them.
    Gpus,
    /// Report device addresses a graph references that no allocation covers.
    Gaps {
        package: PathBuf,
        #[arg(long)]
        graph: String,
        #[arg(long, default_value = "fixtures/packages/publisher.json")]
        publisher: PathBuf,
        /// Namespace to verify under. Defaults to the one the publisher profile
        /// declares; a package keyed under another namespace otherwise fails to
        /// decrypt with `InvalidTag`, which reads as a crypto bug.
        #[arg(long)]
        namespace: Option<String>,
        /// Also count how often this exact 64-bit value appears in node args.
        #[arg(long)]
        find: Option<String>,
        /// Print the graph's kernel nodes with their catalog rows.
        #[arg(long)]
        nodes: bool,
        /// Resolve each node argument's 8-byte words to allocation + offset.
        #[arg(long)]
        args: bool,
        /// Print every 8-byte word of a node's arguments as hex, resolved or not.
        #[arg(long)]
        raw: bool,
        /// Print the graph's edges as record index, kernel ordinal and catalog.
        #[arg(long)]
        edges: bool,
        /// Print the records no parser claimed, as raw hex (memset/event nodes).
        #[arg(long)]
        metas: bool,
        /// Restrict the node listing to this kernel ordinal.
        #[arg(long)]
        only: Option<usize>,
    },
    /// Replay a captured request frame on our own runtime.
    Infer {
        package: PathBuf,
        #[arg(long)]
        frame: Option<PathBuf>,
        #[arg(long, default_value = "fixtures/packages/publisher.json")]
        publisher: PathBuf,
        /// Namespace to verify under. Defaults to the one the publisher profile
        /// declares; a package keyed under another namespace otherwise fails to
        /// decrypt with `InvalidTag`, which reads as a crypto bug.
        #[arg(long)]
        namespace: Option<String>,
        #[arg(long, default_value_t = 0)]
        gpu: i32,
        /// Local rank of this process. Multi-rank packages require it (or
        /// EMBER_RANK); ember never assumes rank 0.
        #[arg(long)]
        rank: Option<usize>,
        /// Skip the weight upload (graph and staging only).
        #[arg(long)]
        skip_upload: bool,
        /// Graph names in launch order. Defaults to the sequence measured in
        ///  for this capture.
        #[arg(long)]
        graphs: Option<String>,
        /// Stage and build, do not launch.
        #[arg(long)]
        no_launch: bool,
        /// Cache patch records captured from the publisher's boot.
        /// Cache patch table, if this package has one. A table is the captured
        /// cache geometry of one package's boot, so there is no safe default:
        /// writing another package's table faults inside cuMemcpyHtoD.
        #[arg(long)]
        patches: Option<PathBuf>,
        /// Skip mapping the KV cache (it will fault at the first graph that uses it).
        #[arg(long)]
        no_cache: bool,
        /// Which captured block to stage before each launch, as a comma list
        /// (`0,1,2,...`). Defaults to identity: block *k* before launch *k*.
        /// Diagnostic only - it lets a graph run without the block that precedes
        /// it in the capture, e.g. to test whether a hang depends on a preceding
        /// graph's state.
        #[arg(long)]
        blocks: Option<String>,
        /// Copy N bytes back from a device VA after the last launch, as hex.
        /// Format `0xva:len`; repeat the flag for several windows.
        #[arg(long = "read")]
        read: Vec<String>,
        /// Replay the publisher's own virtual-memory layout from `the VMM trace reducer`
        /// output instead of reconstructing it from the plan and the cache geometry.
        /// The cache is paged and aliased: 7,447 two-MiB allocations mapped both into
        /// a plane and into a packed pool at the third reservation's base, and the
        /// snapshot graphs address it through that pool.
        #[arg(long)]
        vmm: Option<PathBuf>,
        /// Run a different prompt through the captured request shape: a
        /// comma-separated list of token ids that replaces the capture's.
        #[arg(long)]
        prompt_ids: Option<String>,
        /// After the listed launches, drive N more steps of `decode1` on its
        /// own: read the GPU's PLE hash mailbox, fetch the sixteen rows, stage
        /// the ten-write block and launch again. This is the generation loop.
        #[arg(long)]
        decode_steps: Option<usize>,
        /// Drive N speculative steps instead, each verifying `--spec-width`
        /// drafts. The staged block grows the PLE writes to width x 1,280 B and
        /// width x 160 B, and `query_lengths` carries the width.
        #[arg(long)]
        spec_steps: Option<usize>,
        /// Build the request frame from the protocol template instead of
        /// replaying a capture; the prompt drives the frame directly.
        #[arg(long)]
        synth: bool,
        /// Stage the request from the package's own graph contracts: no capture and
        /// no template, which is what a package from another packager needs. The
        /// launch ladder comes from --graphs.
        #[arg(long)]
        contract: bool,
        /// Protocol template used by --synth. Required with --synth.
        #[arg(long)]
        synth_template: Option<PathBuf>,
        /// Build the ladder the publisher's own frame shows: the prompt in two chunks
        /// with a snapshot between them, then speculative (MTP) steps.
        #[arg(long)]
        mtp: bool,
        /// Where the first prefill chunk ends under --mtp; the reference package's own
        /// frame splits a 53-token prompt at 44.
        #[arg(long)]
        prefill_split: Option<usize>,
        /// Image for --synth/--contract: a PNG, preprocessed into a vision block.
        /// Repeat it to send several, in order.
        #[arg(long)]
        image: Vec<PathBuf>,
        /// Audio segment for --contract: a 16 kHz mono PCM16 WAV, preprocessed
        /// through the package's own `AudioCapacity` and inserted after the text
        /// (and any images). One segment per request, like the HTTP surface.
        #[arg(long)]
        audio: Option<PathBuf>,
        /// Run a second request in the same session, resuming from the state the
        /// first one cached at --prefix-tokens. This is the prefix-cache path:
        /// the context stays alive so the cached slot is still resident.
        #[arg(long)]
        followup: Option<String>,
        /// Serve N requests in one session: a file with one prompt per line.
        /// Each request resumes the cached prefix at a fresh generation, which is
        /// the loop a server needs.
        #[arg(long)]
        requests: Option<PathBuf>,
        /// Continue from a state slot an earlier request left behind, as
        /// `<slot>:<consumed>`: the frame transfers that slot into the request's
        /// source slot and prefills only the tokens after `consumed`.
        #[arg(long)]
        resume_from: Option<String>,
        /// Length of the prompt's cacheable prefix, i.e. where the prefill may
        /// split. Defaults to the template's own first chunk. Measured on this
        /// package: the publisher caches 44 tokens of a shared system prefix
        /// (`usage.prompt_tokens_details.cached_tokens`), one less than the
        /// 45-token common prefix of two prompts, because it drops the role
        /// header's trailing newline.
        #[arg(long)]
        prefix_tokens: Option<usize>,
        /// Draft width per speculative step (1..=6; the package declares those
        /// captured capacities).
        #[arg(long, default_value_t = 6)]
        spec_width: usize,
        /// Adapt the width from the previous step's acceptance instead of holding
        /// it fixed: keep a fully-accepted width, otherwise drop to what was
        /// accepted (never below one). Explicit opt-in only - serving picks
        /// graphs from the package's declared names and never adapts. The
        /// ladder synthesizes the plain `speculative1x{W}` spelling, so a
        /// package that declares only `packed-speculative...` names refuses the
        /// synthesized width by name instead of silently adapting.
        #[arg(long)]
        spec_auto: bool,
        /// Text prompt: rendered through the package's chat template, then
        /// tokenised with the package's tokenizer, then replayed.
        #[arg(long)]
        prompt: Option<String>,
        /// Render the prompt with thinking disabled (drops the reasoning
        /// preamble and opens an empty think block).
        #[arg(long)]
        no_thinking: bool,
        /// Template `reasoning_effort`: xhigh (default), medium or low.
        #[arg(long)]
        reasoning_effort: Option<String>,
        #[arg(long)]
        max_new_tokens: Option<i64>,
        #[arg(long)]
        temperature: Option<f32>,
        #[arg(long)]
        top_p: Option<f32>,
        #[arg(long)]
        top_k: Option<i32>,
    },
    /// Build one publisher graph in our own runtime and instantiate it.
    ExecGraph {
        package: PathBuf,
        #[arg(long)]
        graph: String,
        #[arg(long, default_value = "fixtures/packages/publisher.json")]
        publisher: PathBuf,
        /// Namespace to verify under. Defaults to the one the publisher profile
        /// declares; a package keyed under another namespace otherwise fails to
        /// decrypt with `InvalidTag`, which reads as a crypto bug.
        #[arg(long)]
        namespace: Option<String>,
        #[arg(long, default_value_t = 0)]
        gpu: i32,
        /// Local rank of this process. Multi-rank packages require it (or
        /// EMBER_RANK); ember never assumes rank 0.
        #[arg(long)]
        rank: Option<usize>,
        /// Skip the weight upload (graph build only).
        #[arg(long)]
        skip_upload: bool,
        /// Launch once after instantiation.
        #[arg(long)]
        launch: bool,
    },
    /// Compare the manifest's catalog widths against cuFuncGetParamInfo.
    ParamCheck {
        package: PathBuf,
        #[arg(long, default_value = "fixtures/packages/publisher.json")]
        publisher: PathBuf,
        /// Namespace to verify under. Defaults to the one the publisher profile
        /// declares; a package keyed under another namespace otherwise fails to
        /// decrypt with `InvalidTag`, which reads as a crypto bug.
        #[arg(long)]
        namespace: Option<String>,
        #[arg(long, default_value_t = 0)]
        gpu: i32,
        /// Only check catalog ids used by this graph (name, e.g. decode1).
        #[arg(long)]
        graph: Option<String>,
    },
    /// List the operation vocabulary (b12x plus Flare glue).
    Ops,
    /// Build a package from a signed recipe. The package bytes are a pure
    /// function of the recipe's pinned inputs, flags, publisher namespace and
    /// seed; `--repro-check` compares the rebuild with the pin.
    Pack {
        /// Signed recipe JSON (`flare.repro.recipe.v1`).
        #[arg(value_name = "RECIPE")]
        recipe: Option<PathBuf>,
        /// Same as the positional RECIPE; accepted for packager-style calls.
        #[arg(long = "recipe", value_name = "RECIPE")]
        recipe_option: Option<PathBuf>,
        /// Root the recipe's relative input paths resolve against.
        /// Defaults to the recipe file's directory.
        #[arg(long)]
        root: Option<PathBuf>,
        /// Seed file: 32 raw bytes or 64 hex characters.
        #[arg(long)]
        seed_file: Option<PathBuf>,
        /// Seed store: `<seed_ref>.hex` or `<seed_ref>.bin` entries.
        #[arg(long)]
        seed_store: Option<PathBuf>,
        /// A publisher profile whose public key must match the recipe's.
        #[arg(long)]
        publisher: Option<PathBuf>,
        /// Write the container here.
        #[arg(long)]
        out: PathBuf,
        /// Rebuild and compare with the recipe's expected sha (or --expect).
        #[arg(long)]
        repro_check: bool,
        /// Expected package sha256 for --repro-check.
        #[arg(long)]
        expect: Option<String>,
        /// Write a receipt that references the recipe and the content id.
        #[arg(long)]
        receipt: Option<PathBuf>,
        /// Record this as the build source commit in the receipt. Defaults to
        /// $EMBER_SOURCE_COMMIT, then `git rev-parse HEAD` in the current directory.
        /// The recipe's own pin is recorded separately.
        #[arg(long, value_name = "40-HEX")]
        source_commit: Option<String>,
        /// Builder name recorded in the receipt (default: $EMBER_BUILDER or hostname).
        #[arg(long)]
        builder: Option<String>,
        /// Refuse a binary whose sha256 differs from the recipe's tool pin.
        #[arg(long)]
        strict_tools: bool,
        #[arg(long)]
        json: bool,
    },
    /// Sign, verify, pin or show a package recipe.
    Recipe {
        #[command(subcommand)]
        cmd: RecipeCmd,
    },
    /// Content-addressed store for packages and kernels.
    Store {
        #[command(subcommand)]
        cmd: StoreCmd,
    },
}

#[derive(Subcommand)]
enum RecipeCmd {
    /// Sign an unsigned recipe draft and write it (pretty JSON).
    Sign {
        recipe: PathBuf,
        #[arg(long)]
        seed_file: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// Require the seed to be a production publisher in this trust root;
        /// a development/revoked/unknown key is refused instead of signing.
        #[arg(long, value_name = "TRUST_ROOT")]
        production_trust_root: Option<PathBuf>,
    },
    /// Verify the recipe's signature and print its identity.
    Verify {
        recipe: PathBuf,
        /// A publisher profile whose public key must match the recipe's.
        #[arg(long)]
        publisher: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Pin a package's sha/content id into a signed recipe.
    Pin {
        recipe: PathBuf,
        #[arg(long)]
        package: PathBuf,
        #[arg(long)]
        seed_file: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Print a recipe (or a summary).
    Show {
        recipe: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Derive the publisher public key/fingerprint from a seed file.
    Key {
        #[arg(long)]
        seed_file: PathBuf,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum StoreCmd {
    /// Copy a file into the store and print its content id.
    Put {
        #[arg(long)]
        root: PathBuf,
        #[arg(long, default_value = "package")]
        kind: String,
        #[arg(long)]
        file: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Verify a content id and copy the blob out.
    Get {
        #[arg(long)]
        root: PathBuf,
        /// `sha256:<64 hex>`.
        id: String,
        #[arg(long)]
        out: PathBuf,
    },
    /// Print the blob path for a content id.
    Path {
        #[arg(long)]
        root: PathBuf,
        id: String,
    },
    /// List the store's metadata records.
    List {
        #[arg(long)]
        root: PathBuf,
        #[arg(long)]
        json: bool,
    },
}

/// Stack for clap's parser.
///
/// The generated parser for `serve`'s sixty-odd options needs more than the
/// 2 MiB a Rust test thread gets by default in a debug build; adding
/// `--decode-wave` tipped the admission/decode-wave parse tests into a stack
/// overflow. The real binary's 8 MiB main-thread default is not a guarantee
/// either (an operator can lower `ulimit -s`), so parsing runs on an explicit
/// stack in production and under `cargo test`. This is not a test-only
/// `RUST_MIN_STACK`: the same path is used by `main`.
const CLI_PARSE_STACK: usize = 16 << 20;

/// Parse the process arguments, exiting on a clap error as `Cli::parse` does.
fn parse_cli() -> Cli {
    let args = std::env::args_os().collect::<Vec<_>>();
    parse_cli_from(args).unwrap_or_else(|error| error.exit())
}

/// Parse `args` on a thread with [`CLI_PARSE_STACK`] bytes of stack.
fn parse_cli_from<I, T>(args: I) -> Result<Cli, clap::Error>
where
    I: IntoIterator<Item = T> + Send + 'static,
    T: Into<std::ffi::OsString> + Clone + Send + 'static,
{
    std::thread::Builder::new()
        .name("cli-parse".into())
        .stack_size(CLI_PARSE_STACK)
        .spawn(move || {
            let mut cli = Cli::try_parse_from(args)?;
            cli.resolve_serve_defaults();
            Ok(cli)
        })
        .expect("spawn the cli parse thread")
        .join()
        .expect("the cli parse thread panicked")
}

impl Cli {
    /// Resolve the serve flags whose defaults are decided at parse time: the
    ///  boot pair and the flags whose default depends on the world
    /// size.
    ///
    /// The boot pair resolves first: `--mtp` is the default-on boot,
    /// resolved once here so the parsed `mtp` field IS the boot the `serve`
    /// call site passes (no second resolution to drift); a command that names
    /// neither flag keeps that default, and the pair overrides each other, so
    /// the flag passed last wins.
    ///
    /// The replay-7 shape — `--admission continuous`, `--max-batch 32`,
    /// `--max-queue 64`, `--session-cache on` — is a multi-rank `--gpus`
    /// world's default, because continuous admission needs the world front
    /// that boot installs. A one-device boot (`--gpus <device>`, `--gpu N`) or
    /// a `--rank`/`--peer` boot keeps the pre-flip single-rank defaults
    /// (`wave`, 1, 16, off), so every committed single-GPU harness boots
    /// unchanged; an explicit flag always wins. `--deterministic` takes the
    /// single-rank defaults as well (the boot then forces wave and both caches
    /// off, so the batch/queue shape is the diagnostic control's).
    fn resolve_serve_defaults(&mut self) {
        let Cmd::Serve {
            mtp,
            no_mtp,
            gpus,
            deterministic,
            admission,
            max_batch,
            max_queue,
            session_cache,
            ..
        } = &mut self.cmd
        else {
            return;
        };
        // The default-on boot, resolved once here so the parsed
        // `mtp` field IS the boot the `serve` call site passes (no second
        // resolution to drift).
        *mtp = *mtp || !*no_mtp;
        let multi_rank = deterministic.is_none()
            && gpus.as_deref().is_some_and(|devices| {
                devices
                    .split(',')
                    .filter(|device| !device.trim().is_empty())
                    .count()
                    > 1
            });
        if multi_rank {
            admission.get_or_insert(crate::continuous::AdmissionMode::Continuous);
            max_batch.get_or_insert(crate::serve::DEFAULT_MAX_BATCH);
            max_queue.get_or_insert(crate::serve::DEFAULT_MAX_QUEUE);
            session_cache.get_or_insert(crate::session_cache::Switch::On);
        } else {
            admission.get_or_insert(crate::continuous::AdmissionMode::Wave);
            max_batch.get_or_insert(1);
            max_queue.get_or_insert(16);
            session_cache.get_or_insert(crate::session_cache::Switch::Off);
        }
    }
}

fn main() -> Result<()> {
    let cli = parse_cli();
    let kv_hygiene = cli.kv_hygiene;
    match cli.cmd {
        Cmd::Inspect {
            path,
            json,
            all_graphs,
            publisher,
            require_content_id,
            readonly,
        } => inspect(
            &path,
            json,
            all_graphs,
            publisher.as_deref(),
            require_content_id,
            readonly.receipt_cache.as_deref(),
            readonly.paranoid,
        ),
        Cmd::OneLaneRule {
            package,
            publisher,
            card_key,
            tp,
        } => crate::inspect::one_lane_rule(&package, &publisher, &card_key, tp),
        Cmd::Graphs {
            package,
            json,
            publisher,
            namespace,
            ranks,
            readonly,
        } => crate::inspect::graphs_cmd(
            &package,
            json,
            &publisher,
            namespace.as_deref(),
            &ranks,
            readonly.receipt_cache.as_deref(),
            readonly.paranoid,
        ),
        Cmd::Ple {
            package,
            tokens,
            pad,
            layer,
            rows_out,
            publisher,
            json,
            readonly,
        } => ple(
            &package,
            tokens,
            pad,
            layer,
            rows_out,
            publisher.as_deref(),
            json,
            readonly.receipt_cache.as_deref(),
            readonly.paranoid,
        ),
        Cmd::Tokens {
            package,
            text,
            text_file,
            ids,
            info,
            dump,
            chat,
            chat_file,
            render,
            publisher,
            require_content_id,
            json,
            readonly,
        } => tokens(
            &package,
            text,
            text_file,
            ids,
            info,
            dump,
            chat,
            chat_file,
            render,
            publisher.as_deref(),
            require_content_id,
            json,
            readonly.receipt_cache.as_deref(),
            readonly.paranoid,
        ),
        Cmd::Verify {
            manifest,
            publisher,
            namespace,
            require_content_id,
            full,
            require_production_publisher,
        } => verify(
            &manifest,
            &publisher,
            &namespace_for(&publisher, namespace.as_deref()),
            require_content_id,
            full,
            require_production_publisher.as_deref(),
        ),
        Cmd::Seal {
            manifest,
            publisher,
            receipt_cache,
        } => seal(&manifest, &publisher, receipt_cache.as_deref()),
        Cmd::Catalog {
            manifest,
            graph,
            limit,
        } => catalog(&manifest, graph.as_deref(), limit),
        Cmd::Graph {
            graph,
            catalog,
            limit,
            json,
        } => graph_cmd(&graph, catalog.as_deref(), limit, json),
        Cmd::Map {
            manifest,
            graph,
            layers,
            json,
        } => map(&manifest, &graph, layers, json),
        Cmd::Decrypt {
            package,
            publisher,
            index,
            name,
            namespace,
            out,
            readonly,
        } => decrypt(
            &package,
            &publisher,
            index,
            name.as_deref(),
            &namespace_for(&publisher, namespace.as_deref()),
            out.as_deref(),
            readonly.receipt_cache.as_deref(),
            readonly.paranoid,
        ),
        Cmd::Gaps {
            package,
            graph,
            publisher,
            namespace,
            find,
            nodes,
            args,
            raw,
            edges,
            metas,
            only,
        } => gaps(
            &package,
            &graph,
            &publisher,
            &namespace_for(&publisher, namespace.as_deref()),
            find.as_deref(),
            nodes,
            args,
            raw,
            edges,
            metas,
            only,
        ),
        Cmd::Serve {
            package,
            publisher,
            gpu,
            rank,
            skip_upload,
            vmm,
            graphs,
            contract,
            engram,
            no_thinking,
            api_key,
            cors_origin,
            prefix_cache,
            allow_ignore_eos,
            allow_test_requests,
            greedy,
            session_cache,
            bind,
            mtp,
            no_mtp: _,
            prefill_split,
            mtp_draft_tokens,
            mtp_adaptive_verification,
            no_mtp_adaptive_verification,
            mtp_max_verification_token_budget,
            mtp_adaptive_verification_alpha,
            prefill_chunk,
            prefill_policy,
            prefill_avoid_prefill256,
            prefill_attn,
            prefill_batch,
            decode_attn,
            decode_step,
            decode_state_base,
            decode_wave,
            decode_exclude_widths,
            deterministic,
            diagnostic_forced_decode,
            max_batch,
            batched_decode,
            batch_settle_us,
            batch_hold_us,
            batch_settle_mode,
            wave_settle_us,
            wave_settle_mode,
            wave_quiet_gap_us,
            wave_gather_cap_us,
            admission,
            admission_prefill_chunk,
            max_queue,
            max_connections,
            http_read_timeout,
            sse_keepalive,
            launch_gate_timeout_ms,
            cache_gib,
            kv_pool_pages,
            warm_restart_dir,
            warm_restart_bytes,
            checkpoint_dir,
            patches,
            no_cache,
            synth_template,
            port,
            prefix_tokens,
            max_new_tokens,
            temperature,
            audio_silence_rms,
            top_p,
            top_k,
            peer,
            rendezvous_bind,
            rendezvous_timeout_ms,
            gpus,
            paranoid,
            receipt_cache,
            no_receipts,
        } => {
            // `resolve_serve_defaults` filled every world-size-dependent
            // flag during parsing; an explicit value is preserved.
            let session_cache = session_cache.expect("serve defaults resolved");
            let admission = admission.expect("serve defaults resolved");
            let max_batch = max_batch.expect("serve defaults resolved");
            let max_queue = max_queue.expect("serve defaults resolved");
            let decode_wave = serve::decode_wave_selection(batched_decode, decode_wave);
            // Batched exact-width ladder only, and no default exclusion: the
            // primary source of the width-8 defect was the legacy lowerer
            // rewriting a by-value `splitKreduce` scalar, and `own` is now the
            // default. An explicit list remains a diagnostic. The resolver
            // lives in `serve::resolve_decode_exclusions` so its precedence is
            // tested without a package.
            let decode_exclude =
                serve::resolve_decode_exclusions(decode_exclude_widths.as_deref(), decode_wave)?;
            let warm_restart = crate::warm_restart::config(warm_restart_dir, warm_restart_bytes)?;
            let receipts = if paranoid || no_receipts {
                None
            } else {
                receipt_cache.or_else(ember_core::payload2::default_receipt_path)
            };
            let outcome = serve(
                &package,
                &publisher,
                gpu,
                rank_flag(rank)?,
                skip_upload,
                vmm.as_deref(),
                &graphs,
                patches.as_ref(),
                no_cache,
                kv_hygiene,
                synth_template.as_deref(),
                contract,
                engram,
                no_thinking,
                api_key.as_deref(),
                &cors_origin,
                prefix_cache,
                allow_ignore_eos,
                allow_test_requests,
                greedy,
                session_cache.is_on(),
                mtp,
                prefill_split,
                mtp_draft_tokens,
                mtp_adaptive_verification,
                no_mtp_adaptive_verification,
                mtp_max_verification_token_budget,
                mtp_adaptive_verification_alpha,
                prefill_chunk,
                prefill_policy,
                prefill_avoid_prefill256,
                prefill_attn,
                prefill_batch,
                decode_attn,
                decode_step,
                decode_state_base,
                max_batch,
                decode_wave,
                decode_exclude,
                deterministic,
                diagnostic_forced_decode,
                batch_settle_us,
                batch_hold_us,
                batch_settle_mode,
                wave_settle_us,
                wave_settle_mode,
                wave_quiet_gap_us,
                wave_gather_cap_us,
                admission,
                admission_prefill_chunk,
                max_queue,
                max_connections,
                http_read_timeout,
                sse_keepalive,
                launch_gate_timeout_ms,
                cache_gib,
                kv_pool_pages,
                warm_restart,
                checkpoint_dir,
                &bind,
                &namespace_for(&publisher, None),
                port,
                prefix_tokens,
                max_new_tokens,
                temperature,
                audio_silence_rms,
                top_p,
                top_k,
                &peer,
                rendezvous_bind,
                rendezvous_timeout_ms,
                gpus.as_deref(),
                ember_core::payload2::AdmissionOptions::for_serve(paranoid, receipts),
            );
            if crate::serve::shutdown::requested() {
                // SIGINT is the operator's stop. A rank or front error that the
                // stop produced is reported as a stop, not as a serve failure;
                // the one actionable line was already written by the rank and
                // the front. Keep the returned cause: a genuine failure that
                // coincided with the stop must still be visible.
                if let Err(error) = &outcome {
                    crate::serve_log::err(format_args!(
                        "[  STOP  ] Serve.  stopped on SIGINT: {error:#}"
                    ));
                }
                // Every rank and the front have drained and returned. Do not
                // run the process's destructors: the rank-side stop
                // disposition deliberately leaked the session and the Engram
                // delivery, and the CUDA driver's teardown is exactly the
                // unbounded wait the stop bound exists to avoid. The lines are
                // already flushed, so the clean stop is this exit.
                crate::serve::shutdown::exit_clean();
            }
            outcome
        }
        Cmd::Infer {
            package,
            frame,
            publisher,
            namespace,
            gpu,
            rank,
            skip_upload,
            graphs,
            no_launch,
            patches,
            no_cache,
            blocks,
            read,
            vmm,
            prompt_ids,
            prompt,
            decode_steps,
            spec_steps,
            spec_width,
            prefix_tokens,
            followup,
            requests,
            resume_from,
            spec_auto,
            synth,
            contract,
            synth_template,
            mtp,
            prefill_split,
            image,
            audio,
            no_thinking,
            reasoning_effort,
            max_new_tokens,
            temperature,
            top_p,
            top_k,
        } => infer(
            &package,
            frame.as_deref(),
            &publisher,
            &namespace_for(&publisher, namespace.as_deref()),
            gpu,
            skip_upload,
            graphs.as_deref(),
            no_launch,
            patches.as_ref(),
            no_cache,
            blocks.as_deref(),
            &read,
            vmm.as_deref(),
            prompt_ids.as_deref(),
            prompt.as_deref(),
            decode_steps,
            spec_steps,
            spec_width,
            prefix_tokens,
            resume_from.as_deref(),
            followup.as_deref(),
            requests.as_deref(),
            spec_auto,
            synth,
            contract,
            mtp,
            prefill_split,
            synth_template.as_deref(),
            &image,
            audio.as_deref(),
            no_thinking,
            reasoning_effort,
            max_new_tokens,
            temperature,
            top_p,
            top_k,
            kv_hygiene,
            rank,
        ),
        Cmd::Module {
            package,
            name,
            publisher,
            namespace,
            out,
        } => module_cmd(
            &package,
            &name,
            &publisher,
            &namespace_for(&publisher, namespace.as_deref()),
            &out,
        ),
        Cmd::Vision {
            rgb,
            width,
            height,
            min_pixels,
            max_pixels,
            pixels_out,
            json,
        } => vision_cmd(
            &rgb, width, height, min_pixels, max_pixels, pixels_out, json,
        ),
        Cmd::Frame {
            log,
            manifest,
            verbose,
            json,
        } => frame_cmd(&log, &manifest, verbose, json),
        Cmd::Plan {
            manifest,
            boot,
            json,
            rank,
            publisher,
            require_content_id,
            readonly,
        } => plan_cmd(
            &manifest,
            boot,
            json,
            rank_flag(rank)?,
            publisher.as_deref(),
            require_content_id,
            readonly.receipt_cache.as_deref(),
            readonly.paranoid,
        ),
        Cmd::Frontend { package, json } => frontend_cmd(&package, json),
        Cmd::Contract {
            package,
            graph,
            model,
            json,
            publisher,
            readonly,
        } => contract_cmd(
            &package,
            graph.as_deref(),
            json,
            model,
            publisher.as_deref(),
            readonly.receipt_cache.as_deref(),
            readonly.paranoid,
        ),
        Cmd::Stage {
            package,
            graph,
            tokens,
            prompt,
            pending,
            positions_start,
            consumed,
            pages,
            slot,
            generation,
            state,
            state_source,
            state_destination,
            expected_consumed,
            max_new_tokens,
            eos,
            data,
            json,
        } => stage_cmd(
            &package,
            &graph,
            &StageCmdArgs {
                tokens,
                prompt,
                pending,
                positions_start,
                consumed,
                pages,
                slot,
                generation,
                state: &state,
                state_source,
                state_destination,
                expected_consumed,
                max_new_tokens,
                eos,
                data,
                json,
            },
        ),
        Cmd::Region {
            manifest,
            region: region_path,
            publisher,
            namespace,
            limit,
        } => region(
            &manifest,
            &region_path,
            &publisher,
            &namespace_for(&publisher, namespace.as_deref()),
            limit,
        ),
        Cmd::Load {
            package,
            publisher,
            namespace,
            gpu,
            rank,
            skip_upload,
            limit,
            kernels,
            kernel_limit,
        } => load_cmd(
            &package,
            &publisher,
            &namespace_for(&publisher, namespace.as_deref()),
            gpu,
            rank_flag(rank)?,
            skip_upload,
            limit,
            kernels,
            kernel_limit,
        ),
        Cmd::RankCheck {
            package,
            publisher,
            timeout_ms,
            same_process,
        } => rank_check_cmd(&package, &publisher, timeout_ms, same_process),
        Cmd::Gpus => gpus(),
        Cmd::ExecGraph {
            package,
            graph,
            publisher,
            namespace,
            gpu,
            rank,
            skip_upload,
            launch,
        } => exec_graph(
            &package,
            &graph,
            &publisher,
            &namespace_for(&publisher, namespace.as_deref()),
            gpu,
            rank_flag(rank)?,
            skip_upload,
            launch,
        ),
        Cmd::ParamCheck {
            package,
            publisher,
            namespace,
            gpu,
            graph,
        } => param_check(
            &package,
            &publisher,
            &namespace_for(&publisher, namespace.as_deref()),
            gpu,
            graph.as_deref(),
        ),
        Cmd::Ops => ops(),
        Cmd::Pack {
            recipe,
            recipe_option,
            root,
            seed_file,
            seed_store,
            publisher,
            out,
            repro_check,
            expect,
            receipt,
            source_commit,
            builder,
            strict_tools,
            json,
        } => pack_cmd(
            &recipe_option.or(recipe).ok_or_else(|| {
                anyhow::anyhow!("pack needs a recipe: pass RECIPE or --recipe RECIPE")
            })?,
            root.as_deref(),
            seed_file.as_deref(),
            seed_store.as_deref(),
            publisher.as_deref(),
            &out,
            repro_check,
            expect.as_deref(),
            receipt.as_deref(),
            source_commit.as_deref(),
            builder.as_deref(),
            strict_tools,
            json,
        ),
        Cmd::Recipe { cmd } => recipe_cmd(cmd),
        Cmd::Store { cmd } => store_cmd(cmd),
    }
}

const SOURCE_COMMIT_HEX_LEN: usize = 40;

/// Where a receipt's build source commit came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SourceCommitSource {
    Flag,
    Env,
    Git,
    Unavailable,
}

impl SourceCommitSource {
    fn as_str(self) -> &'static str {
        match self {
            Self::Flag => "flag",
            Self::Env => "env",
            Self::Git => "git",
            Self::Unavailable => "unavailable",
        }
    }
}

/// Require exactly 40 hexadecimal characters and canonicalise to lowercase.
fn normalize_source_commit(value: &str) -> Result<String> {
    let value = value.trim();
    if value.len() != SOURCE_COMMIT_HEX_LEN || !value.bytes().all(|b| b.is_ascii_hexdigit()) {
        bail!("source commit {value:?} is not 40 hexadecimal characters");
    }
    Ok(value.to_ascii_lowercase())
}

/// The `HEAD` commit of the repository containing `dir`, if there is one.
fn git_head_in(dir: &Path) -> Option<String> {
    let output = std::process::Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(["rev-parse", "--verify", "HEAD"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = std::str::from_utf8(&output.stdout).ok()?.trim();
    normalize_source_commit(text).ok()
}

/// Resolve the build commit: flag, then a non-empty env value, then git.
fn resolve_source_commit_with<F>(
    explicit: Option<&str>,
    env_value: Option<&str>,
    git: F,
) -> Result<(Option<String>, SourceCommitSource)>
where
    F: FnOnce() -> Option<String>,
{
    if let Some(value) = explicit {
        return Ok((
            Some(normalize_source_commit(value)?),
            SourceCommitSource::Flag,
        ));
    }
    if let Some(value) = env_value {
        if !value.trim().is_empty() {
            return Ok((
                Some(normalize_source_commit(value)?),
                SourceCommitSource::Env,
            ));
        }
    }
    match git() {
        Some(value) => Ok((Some(value), SourceCommitSource::Git)),
        None => Ok((None, SourceCommitSource::Unavailable)),
    }
}

fn resolve_source_commit(explicit: Option<&str>) -> Result<(Option<String>, SourceCommitSource)> {
    let env_value = std::env::var("EMBER_SOURCE_COMMIT").ok();
    resolve_source_commit_with(explicit, env_value.as_deref(), || {
        git_head_in(Path::new("."))
    })
}

#[cfg(test)]
#[rustfmt::skip]
mod source_commit_tests;

/// Build a package from a signed recipe and optionally emit a receipt.
#[allow(clippy::too_many_arguments)]
fn pack_cmd(
    recipe_path: &Path,
    root: Option<&Path>,
    seed_file: Option<&Path>,
    seed_store: Option<&Path>,
    publisher: Option<&Path>,
    out: &Path,
    repro_check: bool,
    expect: Option<&str>,
    receipt: Option<&Path>,
    source_commit: Option<&str>,
    builder: Option<&str>,
    strict_tools: bool,
    json: bool,
) -> Result<()> {
    let recipe = ember_repro::Recipe::load_signed(recipe_path)?;
    let root = root.map(Path::to_path_buf).unwrap_or_else(|| {
        recipe_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf()
    });
    if let Some(profile) = publisher {
        let key = publisher_key(profile)?;
        let declared = recipe.public_key()?;
        if key != declared {
            bail!(
                "publisher profile {} keys {} but the recipe declares {}",
                profile.display(),
                hex::encode(key),
                hex::encode(declared)
            );
        }
    }
    let seed = recipe.read_seed(seed_store, seed_file)?;
    let tool_sha = sha256_file(&std::env::current_exe()?)?;
    let options = ember_repro::PackOptions {
        root: &root,
        seed,
        tool_sha256: Some(tool_sha.clone()),
        strict_tools,
    };
    let (info, expected, matched) = if repro_check {
        let outcome = ember_repro::repro_check(&recipe, &options, out, expect)?;
        (
            outcome.built,
            Some(outcome.expected_sha256),
            Some(outcome.matched),
        )
    } else {
        (ember_repro::build(&recipe, &options, out)?, None, None)
    };
    let recipe_sha = sha256_file(recipe_path)?;
    let content_uri = format!("sha256:{}", info.sha256);
    let (build_commit, build_commit_source) = if receipt.is_some() {
        resolve_source_commit(source_commit)?
    } else {
        if let Some(value) = source_commit {
            normalize_source_commit(value)?;
        }
        (None, SourceCommitSource::Unavailable)
    };
    if let Some(path) = receipt {
        let receipt = serde_json::json!({
            "schema": "flare.repro.receipt.v1",
            "recipe": {
                "path": recipe_path.display().to_string(),
                "sha256": recipe_sha,
                "signature": recipe.signature.clone(),
                "fingerprint": recipe.fingerprint()?,
            },
            "package": {
                "content_id": content_uri,
                "declared_content_id": info.content_id,
                "sha256": info.sha256,
                "bytes": info.bytes,
                "format": 4,
                "payload_bytes": info.payload_bytes,
            },
            "publisher": {
                "name": recipe.publisher.name.clone(),
                "namespace": recipe.publisher.namespace.clone(),
                "fingerprint": info.publisher_fingerprint.clone(),
            },
            "tool": {
                "ember_version": env!("CARGO_PKG_VERSION"),
                "binary_sha256": info.tool_sha256.clone(),
                "recipe_pinned_sha256": recipe.tools.ember_sha256.clone(),
                "source_commit": build_commit,
                "source_commit_source": build_commit_source.as_str(),
                "recipe_pinned_source_commit": recipe.tools.source_commit,
                "tool_mismatch": info.tool_mismatch,
            },
            "builder": {"name": builder_name(builder)},
            "repro_check": expected.clone().map(|expected| serde_json::json!({
                "expected_sha256": expected,
                "matched": matched,
            })),
            "built_at_unix": std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0),
        });
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, serde_json::to_vec_pretty(&receipt)?)
            .with_context(|| format!("write receipt {}", path.display()))?;
    }
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "package": info,
                "recipe_sha256": recipe_sha,
                "content_id": content_uri,
                "repro_check": expected.clone().map(|expected| serde_json::json!({
                    "expected_sha256": expected,
                    "matched": matched,
                })),
            }))?
        );
        return Ok(());
    }
    println!(
        "recipe          {} (signature VERIFIED)",
        recipe_path.display()
    );
    println!(
        "publisher       {} / {}",
        recipe.publisher.name, recipe.publisher.namespace
    );
    println!("fingerprint     {}", info.publisher_fingerprint);
    println!("package id      {}", info.package_id);
    println!("content id      {}", info.content_id);
    println!("package         {} ({} B)", out.display(), info.bytes);
    println!("package sha256  {}", info.sha256);
    println!("cas content id  {content_uri}");
    if info.tool_mismatch {
        println!(
            "tool            MISMATCH: recipe pins {}, this binary is {}",
            recipe.tools.ember_sha256,
            info.tool_sha256.as_deref().unwrap_or("?")
        );
    }
    if let (Some(expected), Some(matched)) = (expected, matched) {
        println!(
            "repro-check     {} (expected {expected})",
            if matched { "PASS" } else { "FAIL" }
        );
    }
    Ok(())
}

fn recipe_cmd(cmd: RecipeCmd) -> Result<()> {
    match cmd {
        RecipeCmd::Sign {
            recipe,
            seed_file,
            out,
            production_trust_root,
        } => {
            let bytes = std::fs::read(&recipe)
                .with_context(|| format!("read recipe {}", recipe.display()))?;
            let mut parsed = ember_repro::Recipe::parse_unsigned(&bytes)?;
            let seed = ember_repro::recipe::read_seed_file(&seed_file)?;
            if let Some(root_path) = production_trust_root {
                let root = ember_core::TrustRoot::load(&root_path)?;
                parsed.sign_production(&seed, &root)?;
            } else {
                parsed.sign(&seed)?;
            }
            parsed.verify_signature()?;
            if let Some(parent) = out.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(&out, serde_json::to_vec_pretty(&parsed)?)
                .with_context(|| format!("write recipe {}", out.display()))?;
            println!("signed {} -> {}", recipe.display(), out.display());
            println!("fingerprint {}", parsed.fingerprint()?);
            Ok(())
        }
        RecipeCmd::Verify {
            recipe,
            publisher,
            json,
        } => {
            let parsed = ember_repro::Recipe::load_signed(&recipe)?;
            let fingerprint = parsed.fingerprint()?;
            if let Some(profile) = publisher {
                let key = publisher_key(&profile)?;
                if key != parsed.public_key()? {
                    bail!(
                        "publisher profile {} does not match the recipe's key",
                        profile.display()
                    );
                }
            }
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "schema": parsed.schema,
                        "name": parsed.name,
                        "publisher": parsed.publisher,
                        "fingerprint": fingerprint,
                        "expected": parsed.expected,
                        "signature": "VERIFIED",
                    }))?
                );
            } else {
                println!("recipe          {}", recipe.display());
                println!("schema          {}", parsed.schema);
                println!("name            {}", parsed.name);
                println!(
                    "publisher       {} / {}",
                    parsed.publisher.name, parsed.publisher.namespace
                );
                println!("fingerprint     {fingerprint}");
                println!("signature       VERIFIED");
                if let Some(expected) = &parsed.expected {
                    println!("expected sha    {}", expected.package_sha256);
                }
            }
            Ok(())
        }
        RecipeCmd::Pin {
            recipe,
            package,
            seed_file,
            out,
        } => {
            let mut parsed = ember_repro::Recipe::load_signed(&recipe)?;
            let pk = parsed.public_key()?;
            let mut pkg = Package::open(&package)
                .with_context(|| format!("open package {}", package.display()))?;
            let content = pkg.verify_content(&pk)?;
            let content_id = content
                .declared_hex()
                .ok_or_else(|| anyhow::anyhow!("package has no declared content id"))?;
            let bytes = std::fs::metadata(&package)?.len();
            let sha = sha256_file(&package)?;
            parsed.expected = Some(ember_repro::Expected {
                package_sha256: sha.clone(),
                bytes,
                content_id: content_id.clone(),
            });
            let seed = ember_repro::recipe::read_seed_file(&seed_file)?;
            parsed.sign(&seed)?;
            parsed.verify_signature()?;
            if let Some(parent) = out.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(&out, serde_json::to_vec_pretty(&parsed)?)
                .with_context(|| format!("write recipe {}", out.display()))?;
            println!("pinned {sha} ({bytes} B, content {content_id})");
            println!("signed {} -> {}", recipe.display(), out.display());
            Ok(())
        }
        RecipeCmd::Key { seed_file, json } => {
            let seed = ember_repro::recipe::read_seed_file(&seed_file)?;
            let key = ember_repro::recipe::public_key_from_seed(&seed);
            let fingerprint = hex::encode(crate::crypto::sha256(&key));
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "public_key": hex::encode(key),
                        "fingerprint": fingerprint,
                    }))?
                );
            } else {
                println!("public key   {}", hex::encode(key));
                println!("fingerprint  {fingerprint}");
            }
            Ok(())
        }
        RecipeCmd::Show { recipe, json } => {
            let bytes = std::fs::read(&recipe)
                .with_context(|| format!("read recipe {}", recipe.display()))?;
            let parsed = ember_repro::Recipe::parse_unsigned(&bytes)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&parsed)?);
            } else {
                println!("name        {}", parsed.name);
                println!("model       {}", parsed.model.id);
                println!("checkpoint  {}", parsed.checkpoint.path);
                println!(
                    "plan        page={} ctx={} concurrency={} prefill={} vocab={}",
                    parsed.plan.page_size,
                    parsed.plan.context,
                    parsed.plan.concurrency,
                    parsed.plan.prefill_chunk,
                    parsed.plan.vocab
                );
                println!(
                    "kernels     {} (stamp {})",
                    parsed.kernels.len(),
                    parsed.kernel_stamp
                );
                println!(
                    "publisher   {} / {}",
                    parsed.publisher.name, parsed.publisher.namespace
                );
                println!("seed ref    {}", parsed.publisher.seed_ref);
                println!(
                    "signature   {}",
                    if parsed.signature.is_some() {
                        "present"
                    } else {
                        "ABSENT"
                    }
                );
            }
            Ok(())
        }
    }
}

fn store_cmd(cmd: StoreCmd) -> Result<()> {
    match cmd {
        StoreCmd::Put {
            root,
            kind,
            file,
            json,
        } => {
            let store = ember_repro::Store::open(&root)?;
            let kind = ember_repro::Kind::parse(&kind)?;
            let meta = store.put_file(kind, &file)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&meta)?);
            } else {
                println!(
                    "{}  {}  {} B",
                    meta.content_id,
                    meta.kind.as_str(),
                    meta.bytes
                );
            }
            Ok(())
        }
        StoreCmd::Get { root, id, out } => {
            let store = ember_repro::Store::open(&root)?;
            let id = ember_repro::ContentId::parse(&id)?;
            let meta = store.get(id, &out)?;
            println!("{}  {} B -> {}", meta.content_id, meta.bytes, out.display());
            Ok(())
        }
        StoreCmd::Path { root, id } => {
            let store = ember_repro::Store::open(&root)?;
            let id = ember_repro::ContentId::parse(&id)?;
            println!("{}", store.blob_path(id).display());
            Ok(())
        }
        StoreCmd::List { root, json } => {
            let store = ember_repro::Store::open(&root)?;
            let records = store.list()?;
            if json {
                println!("{}", serde_json::to_string_pretty(&records)?);
            } else {
                for record in records {
                    println!(
                        "{}  {}  {} B  {}",
                        record.content_id,
                        record.kind.as_str(),
                        record.bytes,
                        record.name
                    );
                }
            }
            Ok(())
        }
    }
}

fn builder_name(explicit: Option<&str>) -> String {
    explicit
        .map(str::to_string)
        .or_else(|| std::env::var("EMBER_BUILDER").ok())
        .or_else(|| std::env::var("HOSTNAME").ok())
        .unwrap_or_else(|| "unknown".to_string())
}

fn sha256_file(path: &Path) -> Result<String> {
    use sha2::Digest as _;
    let mut file = std::fs::File::open(path).with_context(|| format!("read {}", path.display()))?;
    let mut hasher = sha2::Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = std::io::Read::read(&mut file, &mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Accept either a container or a bare manifest.
fn load_manifest(path: &Path) -> Result<Vec<u8>> {
    let mut f = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut first = [0u8; 8];
    let n = f.read(&mut first)?;
    let looks_container =
        n == 8 && u64::from_le_bytes(first) > 0 && u64::from_le_bytes(first) < 1 << 24;
    drop(f);
    if looks_container {
        let p = Package::open(path)?;
        Ok(p.manifest_raw)
    } else {
        Ok(std::fs::read(path)?)
    }
}

fn publisher_key(path: &Path) -> Result<[u8; 32]> {
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
    let entry = v.as_array().map(|a| a[0].clone()).unwrap_or(v);
    let arr = entry
        .get("public_key")
        .and_then(|k| k.as_array())
        .context("publisher.json has no public_key array")?;
    let mut out = [0u8; 32];
    for (i, x) in arr.iter().enumerate().take(32) {
        out[i] = x.as_u64().context("public_key entry")? as u8;
    }
    Ok(out)
}

/// The namespace to use for a package.
///
/// An explicit `--namespace` wins. Otherwise the publisher profile decides: every
/// profile entry names its namespace, and using the wrong one does not fail
/// loudly - chunk 0 fails authentication with `InvalidTag`, which reads as broken
/// crypto rather than as a mismatched namespace. The fallback is the reference
/// publisher's own namespace, kept for a profile that predates the field.
fn namespace_for(publisher: &Path, explicit: Option<&str>) -> String {
    const DEFAULT: &str = "local-inference-lab";
    if let Some(ns) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        return ns.to_string();
    }
    let Ok(bytes) = std::fs::read(publisher) else {
        return DEFAULT.to_string();
    };
    let Ok(value) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return DEFAULT.to_string();
    };
    let entry = value.as_array().map(|a| a[0].clone()).unwrap_or(value);
    entry
        .get("namespace")
        .and_then(|n| n.as_str())
        .filter(|n| !n.trim().is_empty())
        .unwrap_or(DEFAULT)
        .to_string()
}

/// `ember seal`: the explicit install-time proof for a payload-2 package.
///
/// This is intentionally not a serving path: it runs the same complete
/// streaming pass as `verify`, then writes a receipt marked `sealed`. A first
/// boot that finds it matching starts no background byte pass. An installer
/// (or packager after its own check) can call this once per package.
fn seal(manifest: &Path, publisher: &Path, receipt_cache: Option<&Path>) -> Result<()> {
    let pk = publisher_key(publisher)?;
    let pkg = ember_core::Package::open(manifest)?;
    if pkg.payload2_shared().is_none() {
        bail!("{manifest:?} is not a payload-format-2 package; there is nothing to seal");
    }
    let path = match receipt_cache {
        Some(path) => path.to_path_buf(),
        None => ember_core::payload2::default_receipt_path().ok_or_else(|| {
            anyhow::anyhow!(
                "no receipt cache path: pass --receipt-cache or set EMBER_RECEIPT_CACHE/                 XDG_CACHE_HOME/HOME"
            )
        })?,
    };
    let bodies = pkg.seal_payload2(&pk, &path)?;
    let p2 = pkg.payload2_shared().expect("checked above");
    println!(
        "payload seal    VERIFIED  {bodies} signed bodies, {} rank(s), content id {}",
        p2.world(),
        p2.content_identity()
            .map(|content| content.hex())
            .unwrap_or_else(|| "none".to_string())
    );
    println!("receipt          {}", path.display());
    Ok(())
}

fn verify(
    manifest: &Path,
    publisher: &Path,
    namespace: &str,
    require_content_id: bool,
    full: bool,
    production_trust_root: Option<&Path>,
) -> Result<()> {
    let pk = publisher_key(publisher)?;
    // A container gets the full treatment: the payload-bounded parse, every
    // group signature, and (format 6) every stored-data and resource digest.
    // A bare manifest blob keeps the old signature-only path.
    if let Ok(mut pkg) = ember_core::Package::open(manifest) {
        let raw = pkg.manifest_raw.clone();
        let meta = pkg.metadata_of(&raw)?;
        if let Some(root_path) = production_trust_root {
            let root = ember_core::TrustRoot::load(root_path)?;
            root.require_production(&pk, &meta.hash_b())?;
            println!(
                "production trust VERIFIED  fingerprint {} is a production publisher",
                hex::encode(meta.hash_b())
            );
        }
        // Presence is an envelope fact. Check it before payload-2
        // authentication so `--require-content-id` refuses an unextended
        // package without materializing any dependent image.
        if require_content_id && ember_core::content::read(&meta)?.is_none() {
            bail!(
                "manifest has no content_id and --require-content-id was requested \
                 (legacy package; re-cut it to obtain a content identity)"
            );
        }
        let fp = crate::crypto::sha256(&pk);
        println!("publisher key   {}", hex::encode(pk));
        println!(
            "fingerprint     {}  {}",
            hex::encode(fp),
            if fp == meta.hash_b() {
                if matches!(meta, ember_core::Metadata::V4(_)) {
                    "matches hash_b"
                } else {
                    "matches the signer"
                }
            } else {
                "MISMATCH"
            }
        );
        let total = match &meta {
            ember_core::Metadata::V4(m) => {
                let mut ok = 0;
                for s in &m.sections {
                    match crypto::verify_section(m, s, &pk) {
                        Ok(()) => {
                            println!("group {}: VERIFIED ({} B payload)", s.id, s.payload.len());
                            ok += 1;
                        }
                        Err(e) => println!("group {}: FAILED  {e}", s.id),
                    }
                }
                println!("{ok}/{} groups verified", m.sections.len());
                if ok != m.sections.len() {
                    bail!("signature verification failed");
                }
                m.sections.len()
            }
            ember_core::Metadata::V6(f6) => {
                let verified = f6.verify(&pk)?;
                println!(
                    "{}/{} groups verified (domain flare-package-signature-v6)",
                    verified.len(),
                    verified.len()
                );
                pkg.verify_payload()?;
                let stored: u64 = f6.data.iter().map(|d| d.nbytes).sum();
                println!(
                    "stored data     VERIFIED  {} range(s), {} B",
                    f6.data.len(),
                    stored
                );
                println!(
                    "resources       VERIFIED  {} catalog row(s) (chunk digests, zstd frame, plain length)",
                    f6.resources.len()
                );
                f6.groups.len() + f6.rank_groups.len()
            }
            ember_core::Metadata::P2(p2) => {
                // A v2.1 package verifies from its signed per-slice digest
                // table and 4 KiB witnesses by default; `--full` (and every
                // v1/v2 or undeclared package) keeps the complete streaming
                // pass. Nothing is materialized: the synthetic image exists
                // only for ranges a consumer actually reads.
                let options = if full {
                    ember_core::payload2::AdmissionOptions::paranoid()
                } else {
                    ember_core::payload2::AdmissionOptions::readonly(None)
                };
                let report = pkg.admit_payload2(&pk, options)?;
                println!(
                    "{}/{} bodies verified (domain flare-package-signature-v5)",
                    report.bodies,
                    p2.signed_body_count()
                );
                pkg.verify_payload()?;
                if p2.verification_status() == ember_core::payload2::VerificationStatus::Declared {
                    println!(
                        "payload         VERIFIED  {} synthetic file(s), {} B read (signed v2.1 \
                         slice table + {} B witnesses) across {} rank(s); weight bodies not \
                         streamed",
                        p2.directory.files.len(),
                        report.bytes_hashed,
                        ember_core::content::WITNESS_BYTES,
                        p2.world()
                    );
                } else {
                    println!(
                        "payload         VERIFIED  {} synthetic file(s), {} B streamed and \
                         re-hashed across {} rank(s) (no image materialized)",
                        p2.directory.files.len(),
                        p2.payload_len,
                        p2.world()
                    );
                }
                report.bodies
            }
        };
        let content = pkg.verify_content(&pk)?;
        match (&content.declared, require_content_id) {
            (Some(declared), _) => {
                println!(
                    "content id      {} (v{} {}, sections {}) declared, recomputed {}",
                    declared.hex(),
                    declared.version,
                    declared.algorithm,
                    declared.sections.join(","),
                    content.recomputed_hex().unwrap_or_default()
                );
                if !content.verified {
                    bail!("content id matches but its signed carrier did not verify");
                }
                println!("content         VERIFIED  digest matches the packaged content");
            }
            (None, true) => bail!(
                "manifest has no content_id and --require-content-id was requested \
                 (legacy package; re-cut it to obtain a content identity)"
            ),
            (None, false) => println!(
                "content         absent (legacy package_id only; re-cut to obtain a content_id)"
            ),
        }
        println!("namespace       {namespace}");
        let _ = total;
        return Ok(());
    }
    let raw = load_manifest(manifest)?;
    let meta = ember_core::Metadata::parse(&raw, u64::MAX)?;
    if let Some(root_path) = production_trust_root {
        let root = ember_core::TrustRoot::load(root_path)?;
        root.require_production(&pk, &meta.hash_b())?;
        println!(
            "production trust VERIFIED  fingerprint {} is a production publisher",
            hex::encode(meta.hash_b())
        );
    }
    let fp = crate::crypto::sha256(&pk);
    println!("publisher key   {}", hex::encode(pk));
    println!(
        "fingerprint     {}  {}",
        hex::encode(fp),
        if fp == meta.hash_b() {
            "matches the signer"
        } else {
            "MISMATCH"
        }
    );
    if let ember_core::Metadata::V4(m) = &meta {
        let mut ok = 0;
        for s in &m.sections {
            match crypto::verify_section(m, s, &pk) {
                Ok(()) => {
                    println!("group {}: VERIFIED ({} B payload)", s.id, s.payload.len());
                    ok += 1;
                }
                Err(e) => println!("group {}: FAILED  {e}", s.id),
            }
        }
        println!("{ok}/{} groups verified", m.sections.len());
        if ok != m.sections.len() {
            bail!("signature verification failed");
        }
        if require_content_id && ember_core::content::read_v4(m)?.is_none() {
            bail!(
                "manifest has no content_id and --require-content-id was requested \
                 (legacy package; re-cut it to obtain a content identity)"
            );
        }
    } else {
        bail!("format-6 verification needs the package payload; point at the .safetensors file");
    }
    println!("namespace       {namespace}");
    Ok(())
}

fn read_catalog(manifest: &Path) -> Result<(Metadata<'static>, ember_core::Directory)> {
    // Leak the manifest buffer so the returned metadata can outlive this call.
    let raw: &'static [u8] = Box::leak(load_manifest(manifest)?.into_boxed_slice());
    let meta = Metadata::parse(raw, u64::MAX)?;
    let dir = meta.directory()?;
    Ok((meta, dir))
}

fn catalog(manifest: &Path, graph: Option<&Path>, limit: usize) -> Result<()> {
    let (man, dir) = read_catalog(manifest)?;
    let mut uses = std::collections::BTreeMap::new();
    if let Some(g) = graph {
        let blob = std::fs::read(g)?;
        let graph = Graph::parse(&blob)?;
        for n in graph.nodes() {
            *uses.entry(n.catalog).or_insert(0usize) += 1;
        }
    }
    println!("{} catalog rows", dir.catalog.len());
    let mut rows: Vec<(usize, &ember_core::CatalogRow)> = dir.catalog.iter().enumerate().collect();
    if !uses.is_empty() {
        rows.sort_by_key(|(i, _)| std::cmp::Reverse(*uses.get(&(*i as u64)).unwrap_or(&0)));
    }
    for (i, r) in rows.iter().take(limit) {
        let u = uses.get(&(*i as u64)).copied().unwrap_or(0);
        println!(
            "[{:4}] {:<10} {:<8} n={:<2} kinds={:?}{}",
            i,
            r.module,
            r.function,
            r.kinds.len(),
            r.kinds,
            if uses.is_empty() {
                String::new()
            } else {
                format!("  used {u}x")
            }
        );
    }
    let _ = man;
    Ok(())
}

fn map(manifest: &Path, graph: &Path, layers: usize, json: bool) -> Result<()> {
    let (_, dir) = read_catalog(manifest)?;
    let blob = std::fs::read(graph)?;
    let g = Graph::parse(&blob)?;
    let ir = lower(&g, &dir, layers);
    if json {
        println!("{}", serde_json::to_string_pretty(&ir)?);
        return Ok(());
    }
    let mut counts: std::collections::BTreeMap<(String, String), usize> =
        std::collections::BTreeMap::new();
    for n in &ir.nodes {
        let op = n.op.clone().unwrap_or_else(|| "(unclassified)".into());
        *counts
            .entry((op, format!("{:?}", n.confidence)))
            .or_default() += 1;
    }
    println!("IR: {} nodes", ir.nodes.len());
    if let Some(seg) = &ir.analysis.layers {
        println!(
            "layers: {} segments, prologue {:?}",
            seg.count(),
            seg.prefix
        );
    }
    println!("classification:");
    for ((op, conf), n) in counts {
        println!("  {n:5}  {op:<32} {conf}");
    }
    println!("\nfirst nodes:");
    for n in ir.nodes.iter().take(16) {
        println!(
            "  #{:<4} cat[{:<4}] {:<10}{:<8} grid {:?} block {:?} smem {:<6} {:?} {:?}",
            n.index, n.catalog, n.module, n.function, n.grid, n.block, n.smem, n.op, n.confidence
        );
    }
    Ok(())
}

fn va_named(dir: &ember_core::Directory, name: &str) -> Option<u64> {
    dir.device(name).map(|d| d.va)
}

/// A loaded package: device memory mapped, weights uploaded, modules loaded.
struct Session {
    pkg: Package,
    man_raw: Vec<u8>,
    dir: ember_core::Directory,
    pk: [u8; 32],
    cuda: std::rc::Rc<ember_cuda::Cuda>,
    plan: ember_core::LoadPlan,
    /// Logical bytes the upload schedule named and the physical bytes the
    /// rank's coalesced read plan fetched. Zero for formats 4/6.
    load_io: ember_core::LoadIoStats,
    modules: std::collections::HashMap<String, ember_cuda::Module>,
    /// Host-side kernel argument blocks, kept for the life of the session.
    ///
    /// A CUDA graph node stores the *host address* of its parameter block, so the
    /// block has to outlive the graph exec. These used to be a local `Vec` inside
    /// `build_graph_with`, which freed every block when the builder returned: the
    /// graph then pointed into released heap. It survived on the reference package
    /// by luck (the allocator did not reuse the pages before the launch) and
    /// segfaulted on the first package built by another lane.
    graph_args: Vec<ember_cuda::AlignedArgs>,
    /// Whether the M22 decode-attention module has been loaded (or refused).
    ///
    /// The kernel is device code the package's cubin does not carry, so it is
    /// loaded once per session from a committed PTX image and the driver JITs it
    /// for the device present. A driver that refuses it leaves every decode
    /// attention node on the package's own kernel.
    decode_heads_tried: bool,
    /// Whether the phase-3 DSV41 FP8 GEMV module has been loaded (or refused).
    /// The kernel is device code the package's cubin does not carry; a driver
    /// that will not JIT it leaves every `dsv41_fp8_gemv_kernel` node on the
    /// publisher's kernel.
    prefill_batch_tried: bool,
    /// Whether the phase-5 multi-row decode module has been loaded (or refused).
    /// A driver that will not JIT it leaves every split/fold/FP8 node on the
    /// package's own kernels.
    decode_batch_tried: bool,
    /// A dedicated `attn_partials` band for the M22 split plan, when one was
    /// mapped. The package's own band is only large enough for its baked
    /// 32-split plan; M22's measured plan needs 128 splits and all graph rows.
    decode_band: Option<(u64, u64)>,
    /// Whether the logits-gather module has been loaded (or refused).
    logits_gather_tried: bool,
    /// The peer-visible gathered-logits regions this rank owns, plus every
    /// rank's VA: the target region, and the draft region when every rank
    /// published one. `None` unless the fast mode is on (the default) and all
    /// four ranks mapped their target buffer.
    logits_gather: Option<crate::logits_gather::Buffers>,
    /// The logits-gather policy resolved once at boot from
    /// `EMBER_LOGITS_GATHER` (unset means `fast`; `package` keeps the signed
    /// `AllGatherHeadsLaunch`).
    logits_gather_mode: crate::logits_gather::Mode,
    /// Why the fast gather is unavailable when the mode requested it.
    logits_gather_note: Option<String>,
    /// The gather path each built graph took, for the one boot line.
    logits_gather_routes: std::collections::BTreeMap<String, crate::logits_gather::Route>,
    /// The one-shot latch for the logits-gather boot line.
    logits_gather_boot: crate::logits_gather::BootLatch,
    /// The `--deterministic` level, or `None`. `full` adds the D2 collective
    /// departure fence.
    deterministic: Option<crate::deterministic::Level>,
    /// The peer-mapped departure-fence counters. `Some` only under `full`,
    /// after every rank published its page before the commit barrier.
    fence: Option<crate::deterministic::FenceBuffer>,
    /// The rank-local graph context of a same-process TP world. `None` for a
    /// single-rank session, whose graphs are used exactly as captured. When
    /// present, every graph is read from this rank's own signed directory and
    /// its rank-0 argument words are lowered onto this rank's allocations
    /// (`rank::graph`), so rank `r` never launches rank 0's address space.
    rank_ctx: Option<RankContext>,
    /// Launch capture, installed only when `EMBER_CAPTURE` was set. `None` is
    /// the shipped path; the driver hook then has nothing to call.
    capture: Option<std::sync::Arc<crate::capture::Capture>>,
    /// Graph names whose captured Engram readiness `EventWait` records are
    /// instantiated as CUDA event-wait nodes. Only a consuming graph under
    /// `--engram full` is in this set; every other graph keeps the legacy
    /// empty-node placeholder.
    engram_ready_graphs: std::collections::HashSet<String>,
    /// The catalog's per-table readiness event names. An `EventWait` naming
    /// anything else (the PLE mailbox, a probe) stays an empty node, because
    /// this process does not record it.
    engram_ready_events: std::collections::HashSet<String>,
    /// External readiness events by name. Created disable-timing and leaked
    /// with the CUDA context: graph execs may outlive the session's field drop.
    engram_ready_handles: std::collections::HashMap<String, u64>,
    /// Catalog rows whose signed parameter layout has already been compared
    /// with the loaded cubin, so the check runs once per function rather than
    /// once per node.
    abi_checked: std::collections::HashSet<u64>,
}

impl Session {
    /// The external event a captured Engram readiness wait names, created once.
    ///
    /// The event is deliberately never recorded at boot. Under `full` every
    /// consuming launch enqueues its record on the table's transfer stream
    /// after the mailbox DMA, so the graph's wait cannot pass on a stale boot
    /// signal.
    pub(crate) fn readiness_event(&mut self, name: &str) -> anyhow::Result<u64> {
        if name.is_empty() {
            anyhow::bail!("an Engram readiness wait has no event name");
        }
        if let Some(&event) = self.engram_ready_handles.get(name) {
            return Ok(event);
        }
        let event = self.cuda.event_create_disable_timing()?;
        self.engram_ready_handles.insert(name.to_string(), event);
        Ok(event)
    }
}

/// Everything a rank-local graph needs to lower its captured arguments: this
/// rank's directory and schedule (which carries the PEER substitutions), rank
/// 0's directory (the capture address space) and the rank's tensor views.
#[derive(Clone)]
pub(crate) struct RankContext {
    pub(crate) rank: usize,
    pub(crate) directory: ember_core::Directory,
    pub(crate) rank_zero: ember_core::Directory,
    pub(crate) schedule: ember_core::rank::schedule::RankSchedule,
    pub(crate) tensors: Vec<ember_core::rank::plan::RankTensorView>,
    /// Graphs whose eight-byte argument audit has already been printed, so a
    /// lazily rebuilt graph warns once per boot rather than once per launch.
    pub(crate) own_audits: std::collections::BTreeSet<String>,
}

#[allow(clippy::too_many_arguments)]
fn prepare_session(
    package: &Path,
    publisher: &Path,
    namespace: &str,
    gpu: i32,
    skip_upload: bool,
    rank: Option<usize>,
) -> Result<Session> {
    prepare_session_with(package, publisher, namespace, gpu, skip_upload, None, rank)
}

/// EMBER_SPLIT="graph:at[,at...][:va=hex[,va=hex...]];..." splits named graph
/// launches into segments at the given kernel ordinals and applies the host
/// writes between them. It exists to test whether a mid-graph buffer (a
/// cross-block counter, say) is load-bearing: a replay that only fails because
/// that buffer is stale starts working when it is reset.
///
///   EMBER_SPLIT="prefill128:2057,2071:0x8128e3d3600=0"
struct SplitSpec {
    at: Vec<usize>,
    pokes: Vec<(u64, u64)>,
}

/// EMBER_TRACE="0xva:len" turns a replay of one graph into a per-record scan:
/// every record is added, launched and its effect on that window reported.
/// EMBER_TRACE_GRAPH selects the graph (default: the first launched),
/// EMBER_TRACE_FROM/TO bound the record range and EMBER_TRACE_STEP the stride.
fn trace_spec(name: &str) -> Option<(u64, usize, usize, usize, usize)> {
    let spec = std::env::var("EMBER_TRACE").ok()?;
    if let Ok(want) = std::env::var("EMBER_TRACE_GRAPH") {
        if want != name {
            return None;
        }
    }
    let (a, n) = spec.split_once(':')?;
    let va = u64::from_str_radix(a.trim().trim_start_matches("0x"), 16).ok()?;
    let len: usize = n.trim().parse().ok()?;
    let num = |k: &str, d: usize| {
        std::env::var(k)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    Some((
        va,
        len,
        num("EMBER_TRACE_FROM", 1),
        num("EMBER_TRACE_TO", usize::MAX),
        num("EMBER_TRACE_STEP", 1).max(1),
    ))
}

/// Replay one graph record by record, printing every record after which the
/// watched window changed. Each step rebuilds the graph with one more record,
/// launches it and reads the window back, so the answer is a record ordinal
/// rather than an instruction offset. Re-running the prefix on every step is
/// what makes this a diagnostic rather than a faithful replay: it answers "which
/// node writes this buffer", not "what does the request return".
#[allow(clippy::too_many_arguments)]
fn trace_graph(
    s: &mut Session,
    g: &ember_core::Graph,
    name: &str,
    va: u64,
    len: usize,
    from: usize,
    to: usize,
    step: usize,
    stream: u64,
) -> Result<()> {
    let mut prev = vec![0u8; len];
    s.cuda.copy_dtoh(&mut prev, va)?;
    let mut k = from.max(1);
    let mut changes = 0usize;
    while k <= to {
        let (limit, skip) = (k, Vec::new());
        let exec = build_graph_with(s, g, name, limit, &skip, 0)?;
        s.cuda.graph_launch(exec, stream)?;
        s.cuda.stream_sync(stream)?;
        let mut cur = vec![0u8; len];
        s.cuda.copy_dtoh(&mut cur, va)?;
        // A stable digest of the whole window, printed for every record. Two
        // replays of the same graph can then be compared record by record; the
        // change-only line above says a record wrote, not what it wrote.
        let mut digest: u64 = 0xcbf2_9ce4_8422_2325;
        for b in &cur {
            digest ^= u64::from(*b);
            digest = digest.wrapping_mul(0x0000_0100_0000_01b3);
        }
        println!("[  trace  ] {name} record {k:5}: digest {digest:016x}");
        if cur != prev {
            let first = cur.iter().zip(&prev).position(|(a, b)| a != b).unwrap_or(0);
            let n = cur.iter().zip(&prev).filter(|(a, b)| a != b).count();
            println!("[  trace  ] {name} record {k:5}: {n} bytes changed, first at +0x{first:x}");
            prev.copy_from_slice(&cur);
            changes += 1;
        }
        s.cuda.graph_exec_destroy(exec)?;
        k += step;
    }
    println!("[  trace  ] {name}: {changes} record(s) changed {va:#x} over {len} bytes");
    Ok(())
}

fn build_graph(s: &mut Session, g: &ember_core::Graph, name: &str) -> Result<u64> {
    let (limit, skip) = build_limits(name);
    build_graph_with(s, g, name, limit, &skip, 0)
}

/// Read one named graph for the session's rank and audit its arguments.
/// A single-rank session reads rank 0's directory exactly as before. A
/// same-process TP rank reads its own signed directory (never rank 0's) and
/// passes every signed argument through byte-for-byte, auditing the eight-byte
/// words (`rank::graph`).
pub(crate) fn load_graph_for_launch(
    s: &mut Session,
    name: &str,
    namespace: &str,
) -> Result<ember_core::Graph> {
    let man_raw = s.man_raw.clone();
    let meta = s.pkg.metadata_of(&man_raw)?;
    let Some(mut context) = s.rank_ctx.take() else {
        return Ok(s.pkg.graph(&meta, &s.pk, namespace, name)?);
    };
    let result = (|| {
        let graph = s
            .pkg
            .graph_for_rank(&meta, &s.pk, namespace, context.rank, name)?;
        let lower = ember_core::rank::LowerContext::new(
            context.rank,
            &context.directory,
            &context.rank_zero,
            &context.schedule,
            &context.tensors,
        );
        let lowered = graph.lower(&lower)?;
        let audit = &lowered.own_audit;
        if context.own_audits.insert(name.to_string()) {
            if audit.unmapped_count() == 0 {
                serve_out!("[    OK    ] Rank args.  {name}: {}", audit.receipt());
            } else {
                serve_err!("[  warn  ] Rank args.  {name}: {}", audit.receipt());
            }
        }
        Ok(lowered.graph)
    })();
    s.rank_ctx = Some(context);
    result
}

/// Build one named graph on demand, selecting the lane prefill attention when
/// `lane_attn` is set. The contract server needs this because its ladder is
/// derived per request; `build_graphs` remains the up-front list builder.
fn build_graph_named(
    s: &mut Session,
    name: &str,
    namespace: &str,
    lane_attn: bool,
    decode: Option<crate::decode_attn::Request>,
    patch_gemv: bool,
    owned_decode: Option<&[crate::decode_batch::Row]>,
    shift_state_base: bool,
) -> Result<u64> {
    let g = load_graph_for_launch(s, name, namespace)?;
    build_loaded_graph_named(
        s,
        &g,
        name,
        lane_attn,
        decode,
        patch_gemv,
        owned_decode,
        shift_state_base,
    )
}

/// Instantiate a graph that the caller already read and lowered for this rank.
///
/// The boot decode ladder uses this so the graph it inspects to choose cache
/// keys is the same graph it builds; the on-demand path loads and calls here.
pub(crate) fn build_loaded_graph_named(
    s: &mut Session,
    g: &ember_core::Graph,
    name: &str,
    lane_attn: bool,
    decode: Option<crate::decode_attn::Request>,
    patch_gemv: bool,
    owned_decode: Option<&[crate::decode_batch::Row]>,
    shift_state_base: bool,
) -> Result<u64> {
    let (limit, skip) = build_limits(name);
    let (nn, ne, _nb, _nm) = g.counts();
    let t = std::time::Instant::now();
    let exec = build_graph_with_attn(
        s,
        g,
        name,
        limit,
        &skip,
        0,
        lane_attn,
        decode,
        patch_gemv,
        owned_decode,
        shift_state_base,
    )?;
    // The packed-rows label is a captured-speculative-launch fact; no
    // production request sets it today (MTPDENSESTEP: `Request::new` is the
    // dense constructor and takes no packed bit).
    println!(
        "[    OK    ] Instantiate {name}{}.  {nn} nodes, {ne} edges, {:.1}s",
        match (lane_attn, decode, owned_decode) {
            (true, _, _) => " (lane attention)".to_string(),
            (false, Some(request), _) => format!(
                " (decode heads attention for position {}, {} live row(s){})",
                crate::decode_attn::position_bucket(request.final_pos()),
                request.live_rows(),
                if request.packed_rows() {
                    ", packed rows"
                } else {
                    ""
                }
            ),
            (false, None, Some(rows)) => {
                format!(" (owned decode step, {} row(s))", rows.len())
            }
            (false, None, None) => String::new(),
        },
        t.elapsed().as_secs_f32()
    );
    Ok(exec)
}

/// Read a module's cubin out of the package and write it to `out`. This is the
/// same `ember-capture` path `replay` uses, so payload format 2 is admitted
/// (deferred) and read through the planned resource rather than the format-4
/// decryption route.
fn module_cmd(
    package: &Path,
    name: &str,
    publisher: &Path,
    namespace: &str,
    out: &Path,
) -> Result<()> {
    let image =
        ember_capture::package::module_image(package, name, 0, Some(publisher), Some(namespace))
            .with_context(|| format!("reading module {name} from {}", package.display()))?;
    std::fs::write(out, &image).with_context(|| format!("writing {}", out.display()))?;
    println!(
        "module {name} -> {} ({} B, {} bytes of ELF)",
        out.display(),
        image.len(),
        image.len()
    );
    Ok(())
}

/// The launch sequence of a captured request frame:
/// init, the 44-token chunk, a snapshot, the 9-token chunk, a snapshot, one
/// speculative decode step, and the closing snapshot. A capture that stages three
/// draft tokens (`query_lengths = 3` with `copy_*` writes) instead needs
/// `speculative1x3` in that slot — launching the wrong depth silently produces no
/// token, which is how the first replay attempts failed.
const DEFAULT_SEQUENCE: &str =
    "init1,prefill128,snapshot1,prefill256,snapshot1,speculative1x1,snapshot1";
fn build_graphs(
    s: &mut Session,
    names: &[&str],
    namespace: &str,
) -> Result<std::collections::BTreeMap<String, u64>> {
    let mut built: std::collections::BTreeMap<String, u64> = std::collections::BTreeMap::new();
    for name in names {
        if built.contains_key(*name) {
            continue;
        }
        let t = std::time::Instant::now();
        let g = load_graph_for_launch(s, name, namespace)?;
        let (nn, ne, _nb, _nm) = g.counts();
        let exec = build_graph(s, &g, name)?;
        println!(
            "[    OK    ] Instantiate {name}.  {nn} nodes, {ne} edges, {:.1}s",
            t.elapsed().as_secs_f32()
        );
        built.insert((*name).to_string(), exec);
    }
    Ok(built)
}

/// Find the device addresses a graph uses that the plan does not map.
///
/// The package declares 603 allocations and the plan maps them; anything else a
/// kernel argument points at is memory the *runtime* must place — the KV cache
/// and the snapshot slots. Reporting the gaps turns the illegal-address fault
/// into a layout question: which addresses, how big, how are they grouped.
fn rec_status_word(s: &Session) -> Result<i64> {
    Ok(read_record_full(s, 0)?.5)
}

/// Read one 8-byte word at an absolute device address (diagnostic).
fn read_at(s: &Session, va: u64) -> Result<u64> {
    let mut b = [0u8; 8];
    s.cuda.copy_dtoh(&mut b, va)?;
    Ok(u64::from_le_bytes(b))
}

/// Rows a speculative round needs, taken from the hash mailbox the prefill
/// posted. The `ple_weights`/`ple_scales` a *capture* carries belong to that
/// capture's prompt, so a synthesized frame that copied them would score its
/// drafts with someone else's n-grams and publish the results: the counters stay
/// honest and only the tokens are wrong.
#[allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]
fn staging_rows(
    s: &mut Session,
    table: &mut ember_core::PleTable,
    hash_va: u64,
    width: usize,
) -> Result<Option<(Vec<u8>, Vec<u8>)>> {
    let mut hb = vec![0u8; width * 16 * 8];
    s.cuda.copy_dtoh(&mut hb, hash_va)?;
    let ids: Vec<u64> = hb
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    if ids.iter().all(|&x| x == 0) {
        // No graph has posted hashes: a replayed capture keeps its own rows.
        println!("[    OK    ] PLE.     width {width}: mailbox empty, keeping the frame's rows");
        return Ok(None);
    }
    // The digest exists to answer one question: does the same command stage the
    // same rows twice? A mailbox that differs between identical runs is upstream of
    // the row cache, so the model's arithmetic is not the thing that changed.
    println!(
        "[    OK    ] PLE.     width {width}: rows from mailbox {}",
        ids.iter()
            .map(|v| format!("{v:#x}"))
            .collect::<Vec<_>>()
            .join(",")
    );
    let rows = table
        .fetch_rows(&mut s.pkg, &[ids])
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    println!(
        "[    OK    ] PLE.     digest w {:016x} s {:016x} ({} + {} B)",
        fnv(&rows.0),
        fnv(&rows.1),
        rows.0.len(),
        rows.1.len()
    );
    Ok(Some(rows))
}

/// A block whose graph name is `speculative1xW` stages W drafts.
/// 64-bit FNV-1a over a byte slice: a cheap way to say whether two runs staged the
/// same bytes without printing kilobytes.
fn fnv(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// The width a speculative graph name declares, for the PLE rows a replay
/// stages and the `--spec-width` default. Both accepted spellings name it:
/// `speculative1x3` and `packed-speculative16x8-drafts7-tokens61` are width 3
/// and 8. A name that does not parse declares nothing.
fn speculative_width(name: &str) -> Option<usize> {
    ember_core::mtp::SpecGraph::from_name(name).map(|graph| graph.width)
}

/// The completion record's first four words: valid, launches, tokens processed,
/// completion tokens.
fn read_record(s: &Session) -> Result<(i64, i64, i64, i64)> {
    let (a, b, c, d, _, _, _, _) = read_record_full(s, 0)?;
    Ok((a, b, c, d))
}

fn gpus() -> Result<()> {
    let n = std::env::var("EMBER_GPU_COUNT")
        .ok()
        .and_then(|v| v.parse::<i32>().ok())
        .unwrap_or(8);
    for i in 0..n {
        match ember_cuda::Cuda::new(i) {
            Ok(c) => match c.info() {
                Ok(info) => {
                    println!(
                        "{:2}  {:<52} SM{}{}  free {:>5} / {:>5} MiB",
                        i,
                        info.name,
                        info.cc_major,
                        info.cc_minor,
                        info.free_memory >> 20,
                        info.total_memory >> 20
                    );
                }
                Err(e) => println!("{i:2}  <info failed: {e}>"),
            },
            Err(e) => {
                println!("{i:2}  <no device: {e}>");
                break;
            }
        }
    }
    Ok(())
}

fn ops() -> Result<()> {
    println!("b12x operations (flashinfer.experimental.b12x):");
    for op in b12x_ops() {
        println!("  {}", op.qualname());
    }
    println!("\nflare glue operations (named here, semantics from the siblings):");
    for op in GLUE_OPS {
        println!("  {}", op.qualname());
    }
    Ok(())
}

/// Parse a `0xVA:len` window spec, the syntax shared by `--read`,
/// Buffers whose host staging the runtime overwrites before any kernel reads
/// them, named by `EMBER_SKIP_STAGING` (default `ple_scales`).
///
/// This is not a guess about ordering: the publisher's own device copy of
/// `ple_scales` never equals what its host staged at any launch boundary, so
/// the staged bytes are provisional by construction, and a replay that applies
/// them is applying data the publisher never used.
pub(crate) fn skip_staging(w: &ember_core::FrameWrite, _dir: &ember_core::Directory) -> bool {
    let list = std::env::var("EMBER_SKIP_STAGING").unwrap_or_default();
    list.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .any(|name| {
            w.buffer == name
                || w.buffer.starts_with(&format!("<{name}@"))
                || (name.starts_with("0x")
                    && w.addr
                        == u64::from_str_radix(name.trim_start_matches("0x"), 16)
                            .unwrap_or(u64::MAX))
        })
}

/// Apply `EMBER_POKE_FILE="0xva=/path[;0xva=/path]"` before any launch.
///
/// Diagnostic only: it copies bytes a capture (or an acceptance harness) owns
/// into a device address, at the point the runtime would otherwise have written
/// them. Both the replay path and the serving boot use it so a raw mask row can
/// be exercised exactly, without editing the package.
pub(crate) fn apply_poke_file(s: &Session) -> Result<()> {
    let Ok(spec) = std::env::var("EMBER_POKE_FILE") else {
        return Ok(());
    };
    for entry in spec.split(';').filter(|s| !s.trim().is_empty()) {
        let (addr, path) = entry
            .split_once('=')
            .context("EMBER_POKE_FILE wants <va>=<path>")?;
        let va = u64::from_str_radix(addr.trim().trim_start_matches("0x"), 16)
            .with_context(|| format!("bad EMBER_POKE_FILE address {addr}"))?;
        let data = std::fs::read(path.trim()).with_context(|| format!("reading {path}"))?;
        s.cuda
            .copy_htod(va, &data)
            .with_context(|| format!("poking {va:#x}"))?;
        println!(
            "[  poke  ] {} bytes from {} at {va:#x}",
            data.len(),
            path.trim()
        );
    }
    Ok(())
}

/// `EMBER_DUMP_AFTER` and (with a value list instead of a length) `EMBER_POKE`.
/// Keeping it in one place makes the three spellings fail the same way.
fn parse_window(spec: &str) -> Result<(u64, usize)> {
    let (a, n) = spec
        .trim()
        .split_once(':')
        .with_context(|| format!("window spec wants <va>:<len>, got {spec}"))?;
    let va = u64::from_str_radix(a.trim().trim_start_matches("0x"), 16)
        .with_context(|| format!("bad window address {a}"))?;
    let len: usize = n
        .trim()
        .parse()
        .with_context(|| format!("bad window length {n}"))?;
    Ok((va, len))
}

#[cfg(test)]
#[rustfmt::skip]
mod cli_tests;

#[cfg(test)]
#[rustfmt::skip]
mod window_tests;
