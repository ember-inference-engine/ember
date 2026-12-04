//! Serve a signed model package over HTTP.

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
mod planner_ledger;
#[cfg(test)]
mod planner_replay;
#[cfg(test)]
mod recipe_conformance;
mod serving_receipt;
mod mtp_batch;
mod accept;
mod contract_spec;
mod contract_stage;
mod decode_attn;
mod decode_batch;
mod decode_cover;
mod decode_ladder;
mod deterministic;
mod engram_delivery;
mod engram_resident;
mod feature_slots;
mod grammar_serve;
mod launch_plan;
mod logits_gather;
mod modality;
mod prefill_batch;
mod prefill_policy;
mod profile;
mod protocols;
mod rank_group;
#[allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]
mod serve;
mod step_timeline;
mod world_proxy;
// The serving-side logprob contract (request mapping, SSE chunks, finite
// boundary, dump provenance) and its live serve/session device boundary.
mod logprobs_claim;
mod logprobs_live;
// The merged contract's attach/dump helpers and their exact tests; the live
// path uses `chat_logprobs_value` and the decoder directly. The remaining
// transcript/attach helpers are contract fixtures, exercised by this module's
// tests rather than the serving path, so the module keeps a dead-code allow.
#[allow(dead_code)]
mod logprobs_serve;

#[allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]
mod session;

mod prefix_cache;
mod session_cache;
mod warm_restart;

mod prompt_token_cache;

mod prefix_hook;

mod prefix_policy;

#[cfg(test)]
mod signed_fixture;

// Captures one launch when EMBER_CAPTURE is set. Declared outside the main
// module group: the serving branches add modules there and this line must not
// collide with them.
mod capture;

mod request_capture;
use serve::serve;
use session::*;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use ember_core::Package;
#[cfg(test)]
use ember_core::crypto;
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
    about = "Serve a signed model package over HTTP"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
    #[arg(long, global = true, help_heading = "Cache", help = "KV/state memory hygiene: `off`, `boot` or `strict`.", long_help = "KV/state memory hygiene: `off`, `boot` or `strict`.", value_parser = parse_kv_hygiene, default_value_t = ember_core::KvHygiene::Off)]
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
    /// all ranks. Targets above 32 rows keep the package gather.
    /// `EMBER_LOGITS_VERIFY=1` adds the signed gather and a compare kernel after
    /// each fast chain.
    Serve {
        package: PathBuf,
        #[arg(
            long,
            help_heading = "Package",
            help = "Publisher profile that signs and authenticates the package.",
            long_help = "Publisher profile that signs and authenticates the package.",
            default_value = "publisher.json"
        )]
        publisher: PathBuf,
        #[arg(
            long,
            help_heading = "Package",
            help = "Device ordinal for a one-device boot.",
            long_help = "Device ordinal for a one-device boot.",
            default_value_t = 0
        )]
        gpu: i32,
        /// Local rank of this process. Multi-rank packages require it (or
        /// EMBER_RANK); ember never assumes rank 0.
        #[arg(
            long,
            help_heading = "Listening and auth",
            help = "Local rank of this process; multi-rank packages require it or `EMBER_RANK`.",
            long_help = "Local rank of this process; multi-rank packages require it or `EMBER_RANK`."
        )]
        rank: Option<usize>,
        /// Replay the publisher's own virtual-memory layout.
        #[arg(
            long,
            help_heading = "Package",
            help = "Replay the publisher's own virtual-memory layout.",
            long_help = "Replay the publisher's own virtual-memory layout."
        )]
        vmm: Option<PathBuf>,
        /// Stage each request from the package's own contracts: no capture and no
        /// protocol template, so any package can be served from its declarations.
        #[arg(
            long,
            help_heading = "Package",
            help = "Stage each request from the package's signed contracts instead of a capture or protocol template.",
            long_help = "Stage each request from the package's signed contracts instead of a capture or protocol template."
        )]
        contract: bool,
        /// Engram row delivery. `full` (the default) runs the captured mailbox
        /// handshake, which computes the official model. `skip` stages no rows
        /// and zeroes the compact planes: an explicit, NON-CONFORMANT no-Engram
        /// image, labelled in the boot receipt and the model card.
        #[arg(
            long,
            help_heading = "Package",
            help = "Engram row delivery: `full` is the conformant mailbox handshake and `skip` is the labelled no-Engram image.",
            long_help = "Engram row delivery: `full` is the conformant mailbox handshake and `skip` is the labelled no-Engram image.",
            value_enum,
            value_name = "full|skip",
            default_value = "full"
        )]
        engram: crate::engram_delivery::EngramMode,
        /// Render chat prompts with thinking disabled. A request may override it
        /// with `"thinking": false`.
        #[arg(
            long,
            help_heading = "Package",
            help = "Render chat prompts with thinking disabled; a request may override it.",
            long_help = "Render chat prompts with thinking disabled; a request may override it."
        )]
        no_thinking: bool,
        /// Accept the bearer tokens whose SHA-256 digests PATH lists: UTF-8
        /// lines of `name sha256hex` (blank lines and `#` comments ignored),
        /// so each host keeps its own token and only the hash reaches this
        /// read-only container. Names are `[A-Za-z0-9_.-]{1,64}` and appear as
        /// the `token` label of the per-token /metrics series. With no file
        /// every route is open.
        #[arg(
            long,
            help_heading = "Listening and auth",
            help = "Accept the per-host bearer tokens whose SHA-256 digests PATH lists as `name sha256hex` rows.",
            long_help = "Accept the per-host bearer tokens whose SHA-256 digests PATH lists as `name sha256hex` rows.",
            value_name = "PATH"
        )]
        token_hashes: Option<PathBuf>,
        /// Write one JSON line per finished request to this path, size-rotated
        /// to `.1` at 64 MiB (off by default). Counts and timings only: no
        /// prompt or completion text.
        #[arg(
            long,
            help_heading = "Diagnostics",
            help = "Write one JSON line per finished request to this path, rotated at 64 MiB.",
            long_help = "Write one JSON line per finished request to this path, rotated at 64 MiB.",
            value_name = "PATH"
        )]
        request_log: Option<PathBuf>,
        #[arg(
            long,
            help_heading = "Diagnostics",
            help = "Capture replayable chat request bodies under this directory, capped at 512 MiB.",
            long_help = "Capture replayable chat request bodies under this directory, capped at 512 MiB.",
            value_name = "DIR"
        )]
        capture_dir: Option<PathBuf>,
        /// Allow browser requests from this origin (`scheme://host[:port]`),
        /// answering preflights and adding the CORS response headers. Repeat
        /// the flag for several origins. Off by default: an agent client does
        /// not need it, and an unlisted origin gets no CORS grant.
        #[arg(
            long = "cors-origin",
            help_heading = "Listening and auth",
            help = "Allow browser requests from this origin; repeat the flag for several origins.",
            long_help = "Allow browser requests from this origin; repeat the flag for several origins.",
            value_name = "ORIGIN",
            value_parser = parse_cors_origin
        )]
        cors_origin: Vec<String>,
        #[arg(
            long,
            help_heading = "Listening and auth",
            help = "Address to listen on; `0.0.0.0` listens on all network interfaces; loopback is the default.",
            long_help = "Address to listen on; `0.0.0.0` listens on all network interfaces; loopback is the default.",
            default_value = "127.0.0.1"
        )]
        bind: String,
        #[arg(
            long,
            help_heading = "Cache",
            help = "Continue a cached prefix with the legacy single-entry path.",
            long_help = "Continue a cached prefix with the legacy single-entry path instead of the default block-chain session cache."
        )]
        prefix_cache: bool,
        #[arg(
            long,
            help_heading = "Diagnostics",
            help = "Accept `ignore_eos: true` and `min_tokens` on the generation routes; benchmark-only.",
            long_help = "Accept `ignore_eos: true` and `min_tokens` on the generation routes; benchmark-only."
        )]
        allow_ignore_eos: bool,
        /// Ember-only test switch: accept the request-level `ember_test` object
        /// (`session_cache`, `mtp`, `greedy`) on the chat, completions,
        /// responses and messages routes. Off by default; a boot without it
        /// refuses the object with a typed 400.
        #[arg(
            long,
            help_heading = "Diagnostics",
            help = "Accept the request-level `ember_test` object on the chat, completions, responses and messages routes.",
            long_help = "Accept the request-level `ember_test` object on the chat, completions, responses and messages routes."
        )]
        allow_test_requests: bool,
        /// Ember-only test switch: force greedy sampling (`top_k = 1`, argmax)
        /// on every request. Off by default; this is not conformance to
        /// the official runtime and is NOT what `temperature: 0` means (that
        /// resolves to the package default or its range minimum).
        #[arg(
            long,
            help_heading = "Diagnostics",
            help = "Force greedy sampling (`top_k = 1`, argmax) on every request; an Ember test switch, not conformance.",
            long_help = "Force greedy sampling (`top_k = 1`, argmax) on every request; an Ember test switch, not conformance."
        )]
        greedy: bool,
        /// Run one internal request of every request shape the boot can serve
        /// before any client is admitted: a short and a long completion, a
        /// join beside a running lane, a tool request, and an image when the
        /// package has vision. `/health.self_test` reports the result and the
        /// time it took; a failure exits 2.
        ///
        /// Without `--token-hashes` an omitted switch runs the test. With a
        /// token file the test cannot authenticate, so an omitted switch
        /// skips it (`self_test.state = "skipped"`) and an explicit `on` is
        /// refused at argument parsing; `off` always disables it.
        #[arg(
            long,
            help_heading = "Diagnostics",
            help = "Run one internal request of every request shape before serving clients; an omitted switch skips under `--token-hashes`, where an explicit `on` is refused.",
            long_help = "Run one internal request of every request shape before serving clients: a short and a long completion, a join beside a running lane, a tool request, and an image when the package has vision. The window sizes every arena and builds every lazy graph those shapes reach, is invisible to clients (no metrics, cache rows or request-log lines), and reports in /health.self_test. A failure exits 2 so a supervisor does not restart into the same failure. Without --token-hashes an omitted switch runs the test; with --token-hashes an omitted switch skips it because the test cannot authenticate (/health.self_test.state is \"skipped\"), and explicit --self-test on is refused at argument parsing. --self-test off always disables it.",
            value_enum,
            value_name = "on|off"
        )]
        self_test: Option<crate::serve::self_test::Switch>,
        /// The boot policy resolved from `self_test` and the presence of
        /// `--token-hashes`. `parse_cli_from` resolves it once so the serve
        /// call site passes exactly the policy the parse accepted.
        #[arg(skip)]
        self_test_mode: crate::serve::self_test::BootMode,
        /// Where the first prefill chunk of a speculative turn ends.
        #[arg(
            long,
            help_heading = "Speculation",
            help = "Where the first prefill chunk of a speculative turn ends.",
            long_help = "Where the first prefill chunk of a speculative turn ends.",
            default_value_t = 0
        )]
        prefill_split: usize,
        /// Widest prefill chunk the ladder may use. Default: 128 on the reference
        /// (gb202) layout, whose wide rungs are enormous, and 2048 elsewhere - a
        /// package that carries its own cache geometry has small rungs, and a wide
        /// one is 2.3x faster on a 1,200-token prompt for ~13 ms of instantiation.
        #[arg(
            long,
            help_heading = "Speculation",
            help = "Widest prefill chunk the ladder may use.",
            long_help = "Widest prefill chunk the ladder may use."
        )]
        prefill_chunk: Option<usize>,
        /// Prefill chunk policy. `package` (default) keeps the pre-change chunk:
        /// 128 on the reference layout, else the package's declared
        /// `serving.prefill_chunk_size` bounded by its widest captured rung.
        /// `ladder` raises the boot's chunk cap to that widest rung when
        /// `--prefill-chunk` is not explicit, so each window takes the largest
        /// captured `prefillN` that fits. An explicit `--prefill-chunk` always
        /// wins. Batching several prefilling lanes into one launch is separate
        /// and needs a graph with `batch_capacity > 1`.
        #[arg(
            long,
            help_heading = "Package",
            help = "Prefill chunk policy: `package` keeps the package or layout cap and `ladder` takes the widest captured rung that fits.",
            long_help = "Prefill chunk policy: `package` keeps the package or layout cap and `ladder` takes the widest captured rung that fits.",
            value_enum,
            default_value = "package"
        )]
        prefill_policy: serve::PrefillPolicy,
        /// Cut a 129..256-token final (sampling) prefill remainder into
        /// 128-token launches, avoiding the package's `prefill256` rung. Off by
        /// default: the measured `prefill256` failures came from the legacy
        /// lowerer rebasing its recorded rank-0 pointer, not from the graph.
        /// Set this only for diagnosis.
        #[arg(
            long,
            help_heading = "Package",
            help = "Split a 129..256-token final prefill into 128-token launches.",
            long_help = "Split a 129..256-token final prefill into 128-token launches."
        )]
        prefill_avoid_prefill256: bool,
        #[arg(
            long,
            help_heading = "Package",
            help = "Decode attention for the split-KV path: the heads kernel or the package's split kernel.",
            long_help = "Decode attention for the split-KV path: the heads kernel or the package's split kernel.",
            value_enum,
            default_value = "auto"
        )]
        decode_attn: serve::DecodeAttn,
        /// Dense decode kernels. `package` keeps the signed graph's split/fold
        /// pair and FP8 GEMV (the default). `ember` routes a `decodeN` graph
        /// through the phase-5 Ember-owned multi-row step per kernel class: the
        /// split/fold pair when it validates, and the final logits GEMV when it
        /// is the frozen DSV41 ABI baked for the wave's rows. A class that
        /// disagrees keeps the package's kernels without vetoing the other. The
        /// seam never widens a graph, so a partial group narrower than the
        /// declared `decodeN` also stays on the package kernels. Intended for
        /// `--decode-wave batched` waves.
        #[arg(
            long,
            help_heading = "Package",
            help = "Dense decode kernels: the signed package's split/fold pair and FP8 GEMV, or Ember's multi-row step.",
            long_help = "Dense decode kernels: the signed package's split/fold pair and FP8 GEMV, or Ember's multi-row step.",
            value_enum,
            default_value = "package"
        )]
        decode_step: serve::DecodeStep,
        /// Wave scheduler for dense decode.
        ///
        #[arg(
            long,
            help_heading = "Admission",
            help = "Wave scheduler for dense decode.",
            long_help = "Wave scheduler for dense decode.",
            value_enum,
            default_value = "cover"
        )]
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
        #[arg(
            long,
            help_heading = "Diagnostics",
            help = "Captured widths the batched exact-width ladder must not select, comma-separated.",
            long_help = "Captured widths the batched exact-width ladder must not select, comma-separated."
        )]
        decode_exclude_widths: Option<String>,
        ///
        ///
        #[arg(
            long,
            help_heading = "Diagnostics",
            help = "Make a boot a function of its request sequence rather than arrival timing, cache history or residual device bytes.",
            long_help = "Make a boot a function of its request sequence rather than arrival timing, cache history or residual device bytes.",
            alias = "deterministic-run",
            value_enum,
            num_args = 0..=1,
            require_equals = true,
            default_missing_value = "full"
        )]
        deterministic: Option<crate::deterministic::Level>,
        #[arg(
            long,
            help_heading = "Diagnostics",
            help = "Accept `forced_tokens` on `/v1/completions` and run the decode launches on that fixed token sequence.",
            long_help = "Accept `forced_tokens` on `/v1/completions` and run the decode launches on that fixed token sequence."
        )]
        diagnostic_forced_decode: bool,
        /// Requests a rank may hold for admission. This flag bounds the
        /// admission queue and is the wave-width ceiling: with the default
        /// `--decode-wave cover`, a value above one forms multi-lane cohorts
        /// sized by the cheapest measured cover.
        ///
        #[arg(
            long,
            help_heading = "Admission",
            help = "Requests a rank may hold for admission; also the wave-width ceiling.",
            long_help = "Requests a rank may hold for admission; also the wave-width ceiling."
        )]
        max_batch: Option<usize>,
        #[arg(
            long,
            help_heading = "Admission",
            help = "Admission settle window in microseconds.",
            long_help = "Admission settle window in microseconds.",
            default_value_t = 2000
        )]
        batch_settle_us: u64,
        /// No-starvation bound in microseconds from the oldest queued job's
        /// arrival. 0 derives max(settle, min(2*settle, 10000)); an explicit
        /// value is raised to at least --batch-settle-us.
        #[arg(
            long,
            help_heading = "Admission",
            help = "No-starvation bound in microseconds from the oldest queued job's arrival.",
            long_help = "No-starvation bound in microseconds from the oldest queued job's arrival.",
            default_value_t = 0
        )]
        batch_hold_us: u64,
        /// Admission settle behaviour. `adaptive` (default) takes a ready job
        /// immediately when no wave is decoding; the settle/hold window applies
        /// only while a wave is already in flight. `fixed` is the pre-adaptive
        /// control arm: always wait up to --batch-settle-us.
        #[arg(
            long,
            help_heading = "Admission",
            help = "Admission settle behaviour: `adaptive` or the pre-adaptive `fixed` control arm.",
            long_help = "Admission settle behaviour: `adaptive` or the pre-adaptive `fixed` control arm.",
            value_enum,
            default_value = "adaptive"
        )]
        batch_settle_mode: crate::admission::SettleMode,
        /// World-front wave settle in microseconds. In the default `adaptive`
        /// mode the front follows the arrivals instead: it keeps collecting
        /// while the gap since the last head is below the compiled quiet gap, up
        /// to the compiled gather cap. A zero value takes what is already queued
        /// in either mode (the diagnostic arm). In `fixed` mode this is the
        /// window from the first arrival on every wave, and it is the only
        /// place a value above the idle gather is still used. Separate from
        /// --batch-settle-us on purpose: the rank's admission settle applies to
        /// control GETs too, so a one-second rank settle made every
        /// /internal/record digest cost one second per rank.
        #[arg(
            long,
            help_heading = "Admission",
            help = "World-front wave settle window in microseconds.",
            long_help = "World-front wave settle window in microseconds.",
            default_value_t = 2000
        )]
        wave_settle_us: u64,
        #[arg(
            long,
            help_heading = "Admission",
            help = "World-front wave settle behaviour: `adaptive` or the pre-adaptive `fixed` control arm.",
            long_help = "World-front wave settle behaviour: `adaptive` or the pre-adaptive `fixed` control arm.",
            value_enum,
            default_value = "adaptive"
        )]
        wave_settle_mode: crate::admission::SettleMode,
        ///
        /// The default depends on the world size: a multi-rank `--gpus` world
        /// boots `continuous`, while a one-device boot (`--gpus <device>`,
        /// `--gpu N`) and a `--rank`/`--peer` boot keep the pre-flip `wave`
        /// single-rank path. An explicit `continuous` still needs a world
        /// front and is otherwise refused typed.
        #[arg(
            long,
            help_heading = "Admission",
            help = "Admission mode: `continuous` joins a running wave at the next decode boundary and `wave` waits for it to finish.",
            long_help = "Admission mode: `continuous` joins a running wave at the next decode boundary and `wave` waits for it to finish.",
            value_enum
        )]
        admission: Option<crate::continuous::AdmissionMode>,
        /// Token cap for a joining lane's prefill rung in continuous admission.
        /// It does not cap the initial wave or apply to `--admission wave`.
        #[arg(
            long,
            help_heading = "Admission",
            help = "Token cap for a joining lane's prefill rung in continuous admission.",
            long_help = "Token cap for a joining lane's prefill rung in continuous admission.",
            default_value_t = 1024
        )]
        admission_prefill_chunk: usize,
        ///
        #[arg(
            long,
            help_heading = "Admission",
            help = "Bounded admission queue depth; overflow answers 429 with `Retry-After`.",
            long_help = "Bounded admission queue depth; overflow answers 429 with `Retry-After`."
        )]
        max_queue: Option<usize>,
        #[arg(
            long,
            help_heading = "Listening and auth",
            help = "Sockets that may hold a reader permit at once; 0 restores the unbounded diagnostic mode.",
            long_help = "Sockets that may hold a reader permit at once; 0 restores the unbounded diagnostic mode."
        )]
        max_connections: Option<usize>,
        #[arg(long, help_heading = "Listening and auth", help = "How long a SIGTERM or `POST /admin/drain` lets admitted requests finish, in seconds.", long_help = "How long a SIGTERM or `POST /admin/drain` lets admitted requests finish, in seconds.", value_name = "SECS", default_value_t = crate::serve::drain::DEFAULT_TIMEOUT.as_secs())]
        drain_timeout: u64,
        /// GiB of KV cache. An explicit budget is split across the cache planes the
        /// package declares by address; a package that leaves them for the runtime to
        /// place gets a region mapped instead. The package's state pool and the
        /// snapshot pool are mapped whole and are not charged to it. A request that
        /// needs more pages than the budget backs is refused with 400
        /// `context_limit`. 0 keeps the package's geometry, clamped to free memory.
        #[arg(
            long,
            help_heading = "Cache",
            help = "GiB of KV cache; 0 keeps the package's geometry clamped to free memory.",
            long_help = "GiB of KV cache; 0 keeps the package's geometry clamped to free memory.",
            default_value_t = 0
        )]
        cache_gib: u64,
        #[arg(
            long,
            help_heading = "Cache",
            help = "Fixed KV page pool for paged request leases; 0 auto-pages under the session cache, else the static per-lane slices.",
            long_help = "Fixed KV page pool for paged request leases; 0 auto-pages under the session cache, else the static per-lane slices.",
            default_value_t = 0
        )]
        kv_pool_pages: usize,
        /// Park every resident idle session's KV rows and session-cache record
        /// to this directory on SIGINT, and re-admit them on the next boot of
        /// the same package and binary. Off when unset. Requires a pooled KV
        /// mapping; a mismatch of the package content id, binary, layout or
        /// page/state geometry refuses the whole store and boots cold, while a
        /// record whose own plane/row geometry or lease is refused is skipped.
        /// Single-rank only.
        #[arg(
            long,
            help_heading = "Cache",
            help = "Park resident sessions' KV and cache records here on SIGINT and re-admit them on the next boot.",
            long_help = "Park resident sessions' KV and cache records here on SIGINT and re-admit them on the next boot.",
            value_name = "DIR"
        )]
        warm_restart_dir: Option<PathBuf>,
        #[arg(long, help_heading = "Cache", help = "Total bytes a warm-restart store may hold.", long_help = "Total bytes a warm-restart store may hold.", default_value_t = crate::warm_restart::DEFAULT_LIMIT_BYTES)]
        warm_restart_bytes: u64,
        /// Protocol template for template replay. Optional: without one, the
        /// boot stages from the package's signed declarations (contract
        /// serving) when they are present; --contract states the same source
        /// explicitly.
        #[arg(
            long,
            help_heading = "Package",
            help = "Protocol template for template replay; without one the boot stages from the package's contracts.",
            long_help = "Protocol template for template replay; without one the boot stages from the package's contracts."
        )]
        synth_template: Option<PathBuf>,
        #[arg(
            long,
            help_heading = "Listening and auth",
            help = "TCP port to listen on.",
            long_help = "TCP port to listen on.",
            default_value_t = 8000
        )]
        port: u16,
        #[arg(
            long,
            help_heading = "Package",
            help = "Server default temperature for requests that omit one.",
            long_help = "Server default temperature for requests that omit one.",
            default_value_t = 0.7
        )]
        temperature: f32,
        /// Peer rendezvous address. Repeatable: a bare `<HOST:PORT>` is the
        /// two-rank shorthand for the single other rank, while
        /// `<RANK=HOST:PORT>` names each peer explicitly and may be repeated
        /// for any N-rank package. This rank binds --rendezvous-bind, dials
        /// every peer, and proves the whole world with one collective before
        /// refusing graph execution. Omitting it on a multi-rank serve is a
        /// typed refusal, not a rank-0-only boot.
        #[arg(long, help_heading = "Listening and auth", help = "Peer rendezvous address; repeat `<RANK=HOST:PORT>` for each peer in an N-rank package.", long_help = "Peer rendezvous address; repeat `<RANK=HOST:PORT>` for each peer in an N-rank package.", value_name = "HOST:PORT|RANK=HOST:PORT", action = clap::ArgAction::Append)]
        peer: Vec<String>,
        /// This rank's fixed rendezvous address. Port 0 is refused when
        /// --peer is set because every peer's rank table needs a dialable
        /// port.
        #[arg(
            long,
            help_heading = "Listening and auth",
            help = "This rank's fixed rendezvous address; port 0 is refused when `--peer` is set.",
            long_help = "This rank's fixed rendezvous address; port 0 is refused when `--peer` is set.",
            default_value = "127.0.0.1:0"
        )]
        rendezvous_bind: SocketAddr,
        /// One deadline for the N-rank handshake and collective.
        #[arg(
            long,
            help_heading = "Listening and auth",
            help = "One deadline for the N-rank handshake and collective, in milliseconds.",
            long_help = "One deadline for the N-rank handshake and collective, in milliseconds.",
            default_value_t = 60_000
        )]
        rendezvous_timeout_ms: u64,
        /// Same-process tensor-parallel world: a comma-separated list of device
        /// ordinals, one per rank in rank order (for example `0,1,2,3`). Every
        /// rank runs as a thread in this process with its own CUDA context; the
        /// ranks map disjoint VA sets, peer views are read at the owner's
        /// address, and every graph launch is held at one lockstep gate until
        /// all ranks commit. The published port answers only when every rank
        /// returned the same body and completion record. Mutually exclusive
        /// with --rank and --peer.
        #[arg(
            long,
            help_heading = "Listening and auth",
            help = "Same-process tensor-parallel world as a comma-separated list of device ordinals, one per rank.",
            long_help = "Same-process tensor-parallel world as a comma-separated list of device ordinals, one per rank.",
            value_name = "LIST"
        )]
        gpus: Option<String>,
        /// Run today's full streaming payload-2 authentication to first
        /// listener: every stored byte, chunk chain, asset and content id is
        /// re-hashed before admission. This is the explicit audit mode; the
        /// default boot is signature-gated and defers those hashes.
        #[arg(
            long,
            help_heading = "Package",
            help = "Re-hash every stored byte of a payload-2 package before admission instead of trusting the receipt.",
            long_help = "Re-hash every stored byte of a payload-2 package before admission instead of trusting the receipt."
        )]
        paranoid: bool,
        /// Persistent payload-2 verification receipts, keyed by package id and
        /// span content id. Defaults to $EMBER_RECEIPT_CACHE, else
        /// $XDG_CACHE_HOME/ember/payload2-receipts.json, else
        /// $HOME/.cache/ember/payload2-receipts.json.
        #[arg(
            long,
            help_heading = "Package",
            help = "Path to the persistent payload-2 verification receipts.",
            long_help = "Path to the persistent payload-2 verification receipts.",
            value_name = "PATH"
        )]
        receipt_cache: Option<PathBuf>,
        /// Disable the receipt cache. A fast boot still verifies in the
        /// background; it just does not reuse a previous boot's proof.
        #[arg(
            long,
            help_heading = "Package",
            help = "Do not reuse a previous boot's payload-2 verification receipt.",
            long_help = "Do not reuse a previous boot's payload-2 verification receipt."
        )]
        no_receipts: bool,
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
            cli.resolve_serve_defaults()?;
            Ok(cli)
        })
        .expect("spawn the cli parse thread")
        .join()
        .expect("the cli parse thread panicked")
}

impl Cli {
    /// Resolve world-size defaults and the boot self-test policy at parse time.
    ///
    /// The multi-rank shape — `--admission continuous`, `--max-batch 32`,
    /// `--max-queue 64` — is a multi-rank `--gpus` world's default, because
    /// continuous admission needs the world front that boot installs. A
    /// one-device boot (`--gpus <device>`, `--gpu N`) or a `--rank`/`--peer`
    /// boot keeps the pre-flip single-rank defaults (`wave`, 1, 16), so every
    /// committed single-GPU harness boots unchanged; an explicit flag always
    /// wins. `--deterministic` takes the single-rank defaults as well.
    ///
    /// The self-test mode resolves last. An omitted `--self-test` runs the
    /// test unless `--token-hashes` is present, in which case the test would
    /// have no credential and the mode is `SkippedTokens`; an explicit `on`
    /// with a token file is refused here, at argument time, with a clap error
    /// naming both flags, before any package or credential file is opened.
    fn resolve_serve_defaults(&mut self) -> Result<(), clap::Error> {
        let Cmd::Serve {
            gpus,
            deterministic,
            admission,
            max_batch,
            max_queue,
            token_hashes,
            self_test,
            self_test_mode,
            ..
        } = &mut self.cmd;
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
        } else {
            admission.get_or_insert(crate::continuous::AdmissionMode::Wave);
            max_batch.get_or_insert(1);
            max_queue.get_or_insert(16);
        }
        // One policy decides the boot self-test for both this parse and the
        // `Handle::new` application; the static reason already names
        // `--self-test` and `--token-hashes`.
        *self_test_mode =
            crate::serve::self_test::BootMode::resolve(*self_test, token_hashes.is_some())
                .map_err(|reason| {
                    clap::Error::raw(clap::error::ErrorKind::ArgumentConflict, reason)
                })?;
        Ok(())
    }
}

/// Remove the payload-2 synthetic images on a normal return and on a panic.
///
struct PayloadTempCleanup;

impl Drop for PayloadTempCleanup {
    fn drop(&mut self) {
        ember_core::payload2::cleanup_temp_payloads();
    }
}

/// The exit status of a boot-time configuration refusal.
///
const CONFIG_REFUSAL_EXIT: u8 = 2;

/// Collapse every line break into one space so a diagnostic stays one
/// greppable line.
fn one_line(reason: &str) -> String {
    reason.replace("\r\n", " ").replace(['\n', '\r'], " ")
}

/// The process's one last stderr line after a non-shutdown world abort.
///
/// `wave` is the structured wave the first abort named (`none` for a rank
/// death, a failed front or a watchdog). The rank is the `rank N:` prefix
/// [`crate::rank_group::RankWorld::abort`] always writes into the reason.
/// Every line break in the reason becomes one space so the whole record is a
/// single greppable line, and no later output follows it: `main` exits 1
/// without letting std print `Error: …`.
fn world_abort_line(wave: Option<u64>, reason: &str) -> String {
    let wave = wave.map_or_else(|| "none".to_string(), |wave| wave.to_string());
    let rank = reason
        .strip_prefix("rank ")
        .and_then(|rest| rest.split_once(':'))
        .and_then(|(rank, _)| rank.trim().parse::<usize>().ok())
        .map_or_else(|| "none".to_string(), |rank| rank.to_string());
    format!(
        "[  FAIL  ] World abort.  wave={wave} rank={rank} exit=1 reason={}",
        one_line(reason)
    )
}

/// The marker `main` matches to exit 1 without std's `Error:` report.
///
/// The world's last line is already written when this is returned, and it
/// must stay the last output.
#[derive(Debug)]
struct WorldAbortExit;

impl std::fmt::Display for WorldAbortExit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "the world aborted (exit 1)")
    }
}

impl std::error::Error for WorldAbortExit {}

/// The exit status of a returned error.
///
/// Only a typed [`crate::serve::ConfigRefusal`] is 2. Every runtime failure
/// (a device/CUDA/IO error at boot, a world abort, a failed front) is 1; a
/// drained stop never returns an error (it `_exit`s 0).
fn exit_status(error: &anyhow::Error) -> u8 {
    if error
        .downcast_ref::<crate::serve::ConfigRefusal>()
        .is_some()
    {
        CONFIG_REFUSAL_EXIT
    } else {
        1
    }
}

/// What `ember serve` returns once the world is down and no stop was asked.
///
/// A typed [`crate::serve::ConfigRefusal`] in `outcome` is returned as is
/// (exit 2) even when the world aborted: in a `--gpus` world every rank error,
/// a refused package or an occupied internal port included, also calls
/// `world.abort` so the other ranks stop, and that abort is the refusal's
/// consequence, not a runtime failure. Any other aborted world writes the one
/// greppable `World abort.` line and returns [`WorldAbortExit`] (exit 1); the
/// fronts and ranks have already written their own `[  FAIL  ]` causes.
fn serve_exit(outcome: Result<()>, abort: Option<(Option<u64>, String)>) -> Result<()> {
    if let Err(error) = &outcome {
        if error
            .downcast_ref::<crate::serve::ConfigRefusal>()
            .is_some()
        {
            return outcome;
        }
    }
    if let Some((wave, reason)) = abort {
        crate::serve_log::err(format_args!("{}", world_abort_line(wave, &reason)));
        return Err(WorldAbortExit.into());
    }
    outcome
}

fn main() -> std::process::ExitCode {
    let _payload_temp_cleanup = PayloadTempCleanup;
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            if let Some(refusal) = error.downcast_ref::<crate::serve::ConfigRefusal>() {
                crate::serve_log::err(format_args!(
                    "[  FAIL  ] Config refusal.  exit={CONFIG_REFUSAL_EXIT} reason={}",
                    one_line(refusal.message())
                ));
                return std::process::ExitCode::from(exit_status(&error));
            }
            // The world's own line is the last one; suppressing std's report
            // for that marker keeps it so. Every other runtime failure keeps
            // the default report and status 1.
            if error.downcast_ref::<WorldAbortExit>().is_none() {
                eprintln!("Error: {error:?}");
            }
            std::process::ExitCode::from(exit_status(&error))
        }
    }
}

fn run() -> Result<()> {
    let cli = parse_cli();
    let kv_hygiene = cli.kv_hygiene;
    match cli.cmd {
        Cmd::Serve {
            package,
            publisher,
            gpu,
            rank,
            vmm,
            contract,
            engram,
            no_thinking,
            token_hashes,
            cors_origin,
            prefix_cache,
            allow_ignore_eos,
            allow_test_requests,
            greedy,
            self_test: _,
            self_test_mode: self_test,
            bind,
            prefill_split,
            prefill_chunk,
            prefill_policy,
            prefill_avoid_prefill256,
            decode_attn,
            decode_step,
            decode_wave,
            decode_exclude_widths,
            deterministic,
            diagnostic_forced_decode,
            max_batch,
            batch_settle_us,
            batch_hold_us,
            batch_settle_mode,
            wave_settle_us,
            wave_settle_mode,
            admission,
            admission_prefill_chunk,
            max_queue,
            max_connections,
            drain_timeout,
            cache_gib,
            kv_pool_pages,
            warm_restart_dir,
            warm_restart_bytes,
            synth_template,
            port,
            temperature,
            peer,
            rendezvous_bind,
            rendezvous_timeout_ms,
            gpus,
            paranoid,
            receipt_cache,
            no_receipts,
            request_log,
            capture_dir,
        } => {
            // `resolve_serve_defaults` filled every world-size-dependent
            // flag during parsing; an explicit value is preserved.
            let admission = admission.expect("serve defaults resolved");
            let max_batch = max_batch.expect("serve defaults resolved");
            let max_queue = max_queue.expect("serve defaults resolved");
            // Batched exact-width ladder only, and no default exclusion: the
            // primary source of the width-8 defect was the legacy lowerer
            // rewriting a by-value `splitKreduce` scalar, and `own` is now the
            // default. An explicit list remains a diagnostic. The resolver
            // lives in `serve::resolve_decode_exclusions` so its precedence is
            // tested without a package.
            let decode_exclude =
                serve::resolve_decode_exclusions(decode_exclude_widths.as_deref(), decode_wave)
                    .map_err(serve::config_refusal)?;
            let warm_restart = crate::warm_restart::config(warm_restart_dir, warm_restart_bytes)
                .map_err(serve::config_refusal)?;
            let receipts = if paranoid || no_receipts {
                None
            } else {
                receipt_cache.or_else(ember_core::payload2::default_receipt_path)
            };
            // Before `serve` installs the signal handlers: the first SIGTERM
            // reads this to choose drain or the hard stop.
            crate::serve::drain::GLOBAL.configure(std::time::Duration::from_secs(drain_timeout));
            let env_rank = std::env::var("EMBER_RANK").ok();
            let rank = ember_core::rank::requested_rank(rank, env_rank.as_deref()).map_err(serve::config_refusal)?;
            // credential file refuses the boot here, not the first request.
            let api_keys = serve::api_keys::build(token_hashes.as_deref())?;
            // The same keys gate `POST /admin/drain`; with none the admin call
            // answers 403 and only SIGTERM drains.
            if let Some(keys) = &api_keys {
                crate::serve::drain::GLOBAL.set_keys(std::sync::Arc::clone(keys));
            }
            // `parse_cli_from` resolved the mode once from `--self-test` and
            // `--token-hashes`; this application must not fall back to another
            // policy. `Handle::new` emits the one skip line for
            // `SkippedTokens`, and a `fault-injection` build's
            // `EMBER_DEBUG_SELF_TEST_FAIL` is read here; an unknown step
            // refuses the boot.
            let self_test =
                crate::serve::self_test::Handle::new(self_test).map_err(serve::config_refusal)?;
            let outcome = serve(
                &package,
                &publisher,
                gpu,
                rank,
                vmm.as_deref(),
                kv_hygiene,
                synth_template.as_deref(),
                contract,
                engram,
                no_thinking,
                api_keys.as_ref(),
                request_log.as_deref(),
                capture_dir.as_deref(),
                &cors_origin,
                prefix_cache,
                allow_ignore_eos,
                allow_test_requests,
                greedy,
                self_test,
                prefill_split,
                prefill_chunk,
                prefill_policy,
                prefill_avoid_prefill256,
                serve::PrefillBatch::Auto,
                decode_attn,
                decode_step,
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
                DEFAULT_WAVE_QUIET_GAP_US,
                DEFAULT_WAVE_GATHER_CAP_US,
                admission,
                admission_prefill_chunk,
                max_queue,
                max_connections,
                30,
                crate::serve::SSE_KEEPALIVE_DEFAULT_SECS,
                crate::rank_group::DEFAULT_LAUNCH_GATE_TIMEOUT_MS,
                cache_gib,
                kv_pool_pages,
                warm_restart,
                &bind,
                &namespace_for(&publisher),
                port,
                None,
                None,
                temperature,
                ember_core::audio::NO_SPEECH_RMS_FLOOR,
                0.95,
                20,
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
            let abort = crate::rank_group::installed().and_then(|world| {
                world
                    .abort_reason()
                    .map(|reason| (world.abort_wave(), reason))
            });
            serve_exit(outcome, abort)
        }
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

/// Package decryption uses the namespace from the supplied publisher profile.
fn namespace_for(publisher: &Path) -> String {
    const DEFAULT: &str = "local-inference-lab";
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
/// A loaded package: device memory mapped, weights uploaded, modules loaded.
struct Session {
    pkg: Package,
    man_raw: std::sync::Arc<[u8]>,
    dir: ember_core::Directory,
    pk: [u8; 32],
    cuda: std::rc::Rc<ember_cuda::Cuda>,
    plan: ember_core::LoadPlan,
    /// Pre-indexed O(1) allocation, scheduler-buffer, and completion/feedback
    /// span table built once from `plan` and `dir` at session boot.
    staging: crate::session::StagingIndex,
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
    decode_band: Option<(u64, u64)>,
    /// Whether the logits-gather module has been loaded (or refused).
    logits_gather_tried: bool,
    /// The peer-visible gathered-logits regions this rank owns, plus every
    /// rank's VA: the target region, and the draft region when every rank
    /// published one. `None` unless all four ranks mapped their target buffer.
    logits_gather: Option<crate::logits_gather::Buffers>,
    /// Why this session cannot use the fast gather.
    logits_gather_note: Option<String>,
    /// The gather path each built graph took, for the one boot line.
    logits_gather_routes: std::collections::BTreeMap<String, crate::logits_gather::Route>,
    /// The one-shot latch for the logits-gather boot line.
    logits_gather_boot: crate::logits_gather::BootLatch,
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
    /// Persistent CUDA kernel handle, parameter-width, shared-memory ceiling,
    /// lane-attention, row-0 GEMV, and device-address caches shared across all
    /// graph builds in this session.
    kernel_meta: crate::session::KernelMetaCache,
    /// The page-locked arena every device-to-host read stages through
    /// (`session::readback`).
    readback: crate::session::readback::Staging,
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
fn build_graph(s: &mut Session, g: &ember_core::Graph, name: &str) -> Result<u64> {
    build_graph_with(s, g, name, usize::MAX, &[], 0)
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
    let man_raw = std::sync::Arc::clone(&s.man_raw);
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
) -> Result<u64> {
    let g = load_graph_for_launch(s, name, namespace)?;
    build_loaded_graph_named(s, &g, name, lane_attn, decode, patch_gemv, owned_decode)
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
) -> Result<u64> {
    let (nn, ne, _nb, _nm) = g.counts();
    let t = std::time::Instant::now();
    let exec = build_graph_with_attn(
        s,
        g,
        name,
        usize::MAX,
        &[],
        0,
        lane_attn,
        decode,
        patch_gemv,
        owned_decode,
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

/// Instantiate an already-loaded plain graph and optionally keep its `CUgraph`
/// template so a speculative twin can instantiate directly from it.
pub(crate) fn build_loaded_graph_with_template(
    s: &mut Session,
    g: &ember_core::Graph,
    name: &str,
    retain_template: bool,
) -> Result<(u64, Option<crate::session::BuiltCudaGraph>)> {
    let (nn, ne, _nb, _nm) = g.counts();
    let t = std::time::Instant::now();
    let (exec, template) = crate::session::build_graph_with_template(s, g, name, retain_template)?;
    println!(
        "[    OK    ] Instantiate {name}.  {nn} nodes, {ne} edges, {:.1}s",
        t.elapsed().as_secs_f32()
    );
    Ok((exec, template))
}
const DEFAULT_SEQUENCE: &str =
    "init1,prefill128,snapshot1,prefill256,snapshot1,speculative1x1,snapshot1";
fn build_graphs(
    s: &mut Session,
    names: &[&str],
    namespace: &str,
) -> Result<std::collections::BTreeMap<String, u64>> {
    let mut built: std::collections::BTreeMap<String, u64> = std::collections::BTreeMap::new();
    let mut unique: Vec<&str> = Vec::with_capacity(names.len());
    let mut seen: std::collections::HashSet<&str> =
        std::collections::HashSet::with_capacity(names.len());
    for &name in names {
        if seen.insert(name) {
            unique.push(name);
        }
    }
    let man_raw = std::sync::Arc::clone(&s.man_raw);
    let meta = s.pkg.metadata_of(&man_raw)?;
    for chunk in unique.chunks(crate::session::graph_batch::SEED_PREFETCH_WINDOW) {
        let loaded = crate::session::graph_batch::load_graphs_for_launch_batch_with_meta(
            s, &meta, chunk, namespace,
        );
        for (&name, graph_res) in chunk.iter().zip(loaded) {
            let t = std::time::Instant::now();
            let loaded_graph = graph_res?;
            crate::session::graph_batch::record_session_audit(s, name, loaded_graph.audit.as_ref());
            let (nn, ne, _nb, _nm) = loaded_graph.graph.counts();
            let exec = build_graph(s, &loaded_graph.graph, name)?;
            println!(
                "[    OK    ] Instantiate {name}.  {nn} nodes, {ne} edges, {:.1}s",
                t.elapsed().as_secs_f32()
            );
            built.insert(name.to_string(), exec);
        }
    }
    Ok(built)
}
/// Buffers whose host staging the runtime overwrites before any kernel reads
/// them, named by `EMBER_SKIP_STAGING`. Unset means nothing is skipped.
///
/// This is not a guess about ordering: the publisher's own device copy of
/// `ple_scales` never equals what its host staged at any launch boundary, so
/// a replay that applies it would be applying data the publisher never used.
pub(crate) fn skip_staging(w: &ember_core::FrameWrite, _dir: &ember_core::Directory) -> bool {
    let list = std::env::var("EMBER_SKIP_STAGING").unwrap_or_default();
    skip_staging_named(&list, w)
}

/// The name/address rule `skip_staging` applies to one `EMBER_SKIP_STAGING`
/// list. Split out so a test can exercise every spelling without mutating the
/// process environment another test on another thread may read.
fn skip_staging_named(list: &str, w: &ember_core::FrameWrite) -> bool {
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

#[cfg(test)]
#[rustfmt::skip]
mod cli_tests;

#[cfg(test)]
#[rustfmt::skip]
mod window_tests;

#[cfg(test)]
mod world_abort_tests {
    use super::{exit_status, one_line, serve_exit, world_abort_line, WorldAbortExit};
    use crate::serve::{config_refusal, config_refusal_message, ConfigRefusal};

    /// Before this change there was no world-abort summary at all: `main`
    /// returned the serve error and std wrote `Error: …` with status 1. The
    /// line must name the structured wave, the rank and the runtime status 1.
    #[test]
    fn the_world_abort_line_names_wave_rank_and_exit() {
        assert_eq!(
            world_abort_line(Some(7), "rank 2: wave 7 failed: rank 3 lost the gate"),
            "[  FAIL  ] World abort.  wave=7 rank=2 exit=1 reason=rank 2: wave 7 failed: \
             rank 3 lost the gate"
        );
    }

    /// A rank death, a failed front and a watchdog abort name no wave; the
    /// field must be `none`, not a guessed number or a missing key.
    #[test]
    fn a_wave_less_abort_publishes_none() {
        assert_eq!(
            world_abort_line(None, "rank 0: rank request failed: connect refused"),
            "[  FAIL  ] World abort.  wave=none rank=0 exit=1 reason=rank 0: rank request \
             failed: connect refused"
        );
        // The reason without an abort prefix is still one line, with no
        // invented rank.
        assert!(
            world_abort_line(None, "a watchdog stopped the world")
                .contains("rank=none exit=1 reason=a watchdog stopped the world"),
            "{}",
            world_abort_line(None, "a watchdog stopped the world")
        );
    }

    /// A world abort is a runtime failure: status 1, never 2. The marker that
    /// suppresses std's report is not a configuration refusal.
    #[test]
    fn a_world_abort_exits_one() {
        let error = anyhow::Error::new(super::WorldAbortExit);
        assert_eq!(exit_status(&error), 1);
    }

    /// In a `--gpus` world a rank's configuration refusal (a refused package,
    /// an occupied internal port) also aborts the world so the other ranks
    /// stop. The refusal must still exit 2 with its own line; before this the
    /// set abort reason won and the process exited 1 as a `World abort.`.
    #[test]
    fn a_rank_config_refusal_outranks_the_abort_it_caused() {
        let abort = Some((
            None,
            "rank 0: rank serve failed: container: implausible header length".to_string(),
        ));
        let refused = serve_exit(
            Err(config_refusal_message(
                "container: implausible header length",
            )),
            abort.clone(),
        )
        .expect_err("the refusal is returned");
        assert_eq!(exit_status(&refused), 2);
        assert!(refused.downcast_ref::<ConfigRefusal>().is_some());
        assert!(refused.downcast_ref::<WorldAbortExit>().is_none());

        // A runtime failure in the same aborted world stays the world abort.
        let runtime = serve_exit(Err(anyhow::anyhow!("CUDA: device lost")), abort.clone())
            .expect_err("the abort is returned");
        assert!(runtime.downcast_ref::<WorldAbortExit>().is_some());
        assert_eq!(exit_status(&runtime), 1);
        // An aborted world whose front returned Ok is still a failure.
        let front_ok = serve_exit(Ok(()), abort).expect_err("the abort is returned");
        assert_eq!(exit_status(&front_ok), 1);
        // No abort, no refusal: the outcome passes through.
        assert!(serve_exit(Ok(()), None).is_ok());
    }

    /// A transient boot failure is status 1: the same bytes are retried by a
    /// supervisor instead of reporting a permanent configuration error.
    #[test]
    fn a_transient_boot_failure_exits_one() {
        for error in [
            anyhow::anyhow!("CUDA: device 0 is not ready"),
            anyhow::anyhow!("opening the rank context").context("boot"),
            std::io::Error::other("EIO reading the package").into(),
        ] {
            assert_eq!(exit_status(&error), 1, "{error:#}");
        }
    }

    /// A typed configuration refusal is status 2, and the final line is one
    /// greppable line even when the refusal came from a multi-line chain.
    #[test]
    fn a_config_refusal_exits_two_and_stays_one_line() {
        let error = config_refusal(anyhow::anyhow!(
            "--gpus names device 0 more than once\nsecond line"
        ))
        .context("boot");
        assert_eq!(exit_status(&error), 2);
        let refusal = error.downcast_ref::<ConfigRefusal>().expect("typed marker");
        let reason = one_line(refusal.message());
        assert_eq!(reason.matches('\n').count(), 0, "{reason:?}");
        assert!(reason.contains("--gpus names device 0 more than once second line"));
        assert_eq!(exit_status(&config_refusal_message("bad flag")), 2);
    }

    /// A multi-line `{e:#}` chain must not break the one-line record: the
    /// supervisor greps one `World abort.` line.
    #[test]
    fn a_multiline_reason_is_collapsed_to_one_line() {
        let line = world_abort_line(Some(9), "rank 1: wave 9 failed: outer\ninner\r\nthird");
        assert_eq!(line.matches('\n').count(), 0, "{line:?}");
        assert_eq!(line.matches('\r').count(), 0, "{line:?}");
        assert!(
            line.ends_with("reason=rank 1: wave 9 failed: outer inner third"),
            "{line}"
        );
    }

    /// 0, 130 and 143 stay the signal/stop statuses: the two statuses this
    /// change adds are exactly 1 (runtime) and 2 (configuration).
    #[test]
    fn the_stop_statuses_are_untouched() {
        assert_eq!(super::CONFIG_REFUSAL_EXIT, 2);
        assert_ne!(super::CONFIG_REFUSAL_EXIT, 0);
        assert_ne!(super::CONFIG_REFUSAL_EXIT, 130);
        assert_ne!(super::CONFIG_REFUSAL_EXIT, 143);
    }
}
