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
mod cuda_env;
#[cfg(test)]
mod dsv41_prompt_golden;
mod http_body;
mod mtp_calibration;
mod mtp_cohort;
mod mtp_serve;
mod mtp_width;
mod planner_ledger;
mod planner_replay;
#[cfg(test)]
mod recipe_conformance;
mod serving_receipt;
#[cfg(test)]
mod toolcall_conformance;
// The transactional speculative wave adapter (docs/55 §4, docs/69 §3). The
// serving batch calls `run_wave`/`commit_lanes`; the pure adapter keeps all
// device work behind the launch closure, so it stays CPU-testable.
mod mtp_batch;
// The bounded-accept permit model (docs/57 §2.2/V15, docs/65 §1.2). The
// poll(2) front in `serve/front.rs` acquires one permit per live reading
// connection and releases it at handoff or close.
mod accept;
mod commands;
mod contract_spec;
mod contract_stage;
// DP-Attention + EP-MoE request router, disjoint per-rank KV page pools, and
// lockstep EP wave coordinator (Ember #998). Kept behind `allow(dead_code)`
// until the first `--dp-ep` package exports and live serve wiring connects it.
mod decode_attn;
mod decode_batch;
mod decode_cover;
mod decode_ladder;
mod deterministic;
#[allow(dead_code)]
mod dp_ep_router;
mod dp_ep_schedule;
mod dp_ep_spec_policy;
// One-package dual-mode (`TP-Attention + EP-MoE` narrow <-> `DP-Attention + EP-MoE`
// wide) hysteresis controller, coalesced P2P mirror executor, owner-routed
// mirror-lane runtime state, and narrow catalog validator (Ember #998). Narrow
// wave execution hooks stay reserved behind `allow(dead_code)` until the first
// dual-mode package exports.
#[allow(dead_code)]
mod dual_mode;
mod engram_delivery;
mod engram_resident;
mod feature_slots;
mod grammar_serve;
#[allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]
mod infer;
#[allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]
mod inspect;
mod kindle;
mod kindle_seq;
mod launch_plan;
mod logits_gather;
mod modality;
mod packed_mask_contract;
mod plan_memory;
mod prefill_batch;
mod prefill_policy;
mod profile;
mod protocols;
mod rank_group;
mod readonly;
#[allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]
mod serve;
mod step_timeline;
mod va_guard;
mod vram_ledger;
mod world_proxy;

mod overlay;
mod overlay_boot;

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

// docs/54's executable model plus PX1's package/namespace key: the identity,
// admission and ownership rules the serving path calls. Its table simulator
// and the legacy model stay `#[cfg(test)]` inside the module.
mod prefix_cache;
mod session_cache;
mod warm_restart;

// The admission-time token reuse for a re-sent conversation: the last few
// rendered prompts and their ids, with a suffix encode from a segment edge
// (`docs/454-admitfast-suffix-tokenize.md`).
mod prompt_token_cache;

// The runtime-facing hook state machine of docs/68 §11 plus the serving
// adapter (`ServingPrefixHook`) that exposes the same ticket lifecycle over
// the runtime's own entry store.
mod prefix_hook;

// PX3: the pure prefix-reuse eligibility and safe-rollout policy with stable
// metric reason codes. `serve.rs` maps every generation route onto it.
mod prefix_policy;

// B0.2's disposable **signed** format-4 fixture packages (docs/81): the
// serving path verifies real Ed25519 signatures, so the negative suites need
// packages that were correctly signed before they were tampered with.
#[cfg(test)]
mod signed_fixture;

// Captures one launch when EMBER_CAPTURE is set. Declared outside the main
// module group: the serving branches add modules there and this line must not
// collide with them.
mod capture;

// Dogfood observation: the opt-in per-request JSONL log and replayable
// request-body capture. Both are off by default and read by no request
// decision.
mod dogfood;

use commands::*;
use infer::infer;
use inspect::*;
use serve::serve;
use session::*;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use ember_core::{crypto, Graph, Metadata, Package};
use ember_ir::{analysis, kindle_ops, lower, Confidence, GLUE_OPS};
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
    version,
    about = "A second implementation of the Flare runtime — package inspector"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
    /// KV/state memory hygiene (`off`, `boot`, `strict`; docs/188). Global so
    /// the flag can follow any subcommand; `serve` and `infer` consume it.
    #[arg(long, global = true, help_heading = "Cache", help = "KV/state memory hygiene: `off`, `boot`, `reuse-async` or `strict`.", long_help = "KV/state memory hygiene: `off`, `boot`, `reuse-async` or `strict`.", value_parser = parse_kv_hygiene, default_value_t = ember_core::KvHygiene::ReuseAsync)]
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
            default_value = "fixtures/publisher.json"
        )]
        publisher: PathBuf,
        #[arg(
            long,
            help_heading = "Package",
            help = "Select a single device instead of automatic TP world discovery.",
            long_help = "Select a single device instead of automatic TP world discovery."
        )]
        gpu: Option<i32>,
        /// Local rank for an explicitly launched rank process.
        #[arg(
            long,
            help_heading = "Listening and auth",
            help = "Local rank of a separately launched process; takes precedence over `EMBER_RANK`.",
            long_help = "Local rank of a separately launched process; takes precedence over `EMBER_RANK`."
        )]
        rank: Option<usize>,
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
        /// Optional host-RAM budget (in GiB) for hybrid per-table Engram
        /// placement. Tables that fit stay RAM-resident (mmap + warm/mlock)
        /// and overflowing tables spill to direct disk I/O + bounded RowCache.
        #[arg(
            long,
            help_heading = "Package",
            help = "Host RAM budget in GiB for hybrid Engram table placement; overflowing tables spill to direct disk I/O.",
            long_help = "Host RAM budget in GiB for hybrid Engram table placement; scales stay resident, fitting tables are RAM-mapped/warmed, and overflowing tables spill to direct disk I/O (0 forces every table onto direct disk I/O).",
            value_name = "GIB"
        )]
        engram_ram_budget: Option<f64>,
        /// Optional comma-separated Engram layer IDs explicitly pinned to host
        /// RAM. Unpinned tables spill to direct disk I/O when no budget fits
        /// them (or when given without --engram-ram-budget).
        #[arg(
            long,
            help_heading = "Package",
            help = "Comma-separated Engram layer IDs pinned to host RAM; unpinned tables spill to disk.",
            long_help = "Comma-separated Engram layer IDs pinned to host RAM; unpinned tables spill to direct disk I/O unless --engram-ram-budget also has room for them.",
            value_name = "LAYERS",
            value_delimiter = ','
        )]
        engram_pin_tables: Vec<u32>,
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
        /// Capture replayable chat request bodies under this directory, one
        /// `ember-agent-replay/1` trace per request, gzip, 0600, capped by
        /// `--capture-max-mib` (default 8192 MiB; off by default). Holds our
        /// users' prompts: keep it local and readable only by the
        /// serving user.
        #[arg(
            long,
            help_heading = "Diagnostics",
            help = "Capture replayable chat request bodies under this directory (cap via --capture-max-mib).",
            long_help = "Capture replayable chat request bodies under this directory, capped by --capture-max-mib (default 8192 MiB).",
            value_name = "DIR"
        )]
        capture_dir: Option<PathBuf>,
        /// Maximum compressed MiB kept under `--capture-dir`, summed across
        /// restarts (`0` = unlimited; default 8192 MiB). Failure bundles keep
        /// their separate 32 MiB budget. Ignored when `--capture-dir` is off.
        #[arg(
            long,
            help_heading = "Diagnostics",
            help = "Maximum compressed MiB kept under --capture-dir (0 = unlimited).",
            long_help = "Maximum compressed MiB kept under --capture-dir, summed across restarts (0 = unlimited). Ignored when --capture-dir is off.",
            value_name = "MIB",
            default_value_t = crate::dogfood::CAPTURE_DEFAULT_MIB
        )]
        capture_max_mib: u64,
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
        /// Address to listen on. `0.0.0.0` reaches the tailnet; loopback is the
        /// default so a server is not exposed by accident.
        #[arg(
            long,
            help_heading = "Listening and auth",
            help = "Address to listen on; `0.0.0.0` reaches the tailnet and loopback is the default.",
            long_help = "Address to listen on; `0.0.0.0` reaches the tailnet and loopback is the default.",
            default_value = "127.0.0.1"
        )]
        bind: String,
        /// Continue a cached prefix instead of prefilling every request. This
        /// selects the legacy single-entry path; the default boot uses the
        /// block-chain session cache and its GPU record (8 sessions x 22 turns,
        /// 94% cached, 0 errors, cached answers identical to cold,
        /// david/ember#369). Kept as the acceptance harness's control arm.
        #[arg(
            long,
            help_heading = "Cache",
            help = "Continue a cached prefix with the legacy single-entry path.",
            long_help = "Continue a cached prefix with the legacy single-entry path instead of the default block-chain session cache."
        )]
        prefix_cache: bool,
        /// Benchmark-only: accept `ignore_eos: true` and `min_tokens` on the
        /// generation routes. Both let a client suppress the package's stop ids
        /// until `max_tokens`; a normal deployment refuses them with a typed 400.
        /// Use only for sustained-decode measurement (docs/186, david/ember#304).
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
        /// Override the effective prefill chunk cap chosen from the package.
        #[arg(
            long,
            help_heading = "Speculation",
            help = "Widest prefill chunk the ladder may use.",
            long_help = "Widest prefill chunk the ladder may use."
        )]
        prefill_chunk: Option<usize>,
        /// Wave scheduler for dense decode.
        ///
        /// `cover` (the default) picks the cheapest per-step cover from the
        /// seed table: one padded launch of the smallest captured width
        /// covering the live cohort, or the cheapest exact-width decomposition.
        /// A decomposition must be more than 5 % cheaper to win, so a near-tie
        /// keeps one launch.
        /// `serial` keeps #272's one-request-per-wave path. `batched` keeps one
        /// `decodeN` launch per exact captured width for the whole wave (the
        /// row-0 experiment, docs/169). `per-lane` forms up to `--max-batch`
        /// lanes and launches one `decode1` graph per lane; the pre-fix arm
        /// lost answers once a second lane was admitted (docs/177), but the
        /// prefill fix measured in docs/180 makes 4/8/32 lanes match serial and
        /// scores 95.54 % (1,178/1,233) on the full C32 set, so this is the
        /// measured reference arm. `padded` is official Flare's dense cohort
        /// policy: one `decodeN` launch per step, the smallest captured width
        /// that covers the live rows, ascending slot order, and the capture's
        /// trailing rows staged with the package's padding values.
        #[arg(
            long,
            help_heading = "Admission",
            help = "Wave scheduler for dense decode.",
            long_help = "Wave scheduler for dense decode.",
            value_enum,
            default_value = "cover"
        )]
        decode_wave: serve::DecodeWave,
        /// Diagnostic determinism mode: make a boot a function of its request
        /// sequence rather than of arrival timing, cache history or residual
        /// device bytes. It forces one wave at a time (no mid-wave joins),
        /// canonical slot order by request identity, one prefill at a time, no
        /// prefix/session cache, no MTP, no cohort prefill and no KV pool. (The
        /// unbacked-byte clear is the official loader's unconditional pass now,
        /// not a switch; `docs/auditfix1-package-launch-contract.md`.)
        ///
        /// An optional level selects how far the control goes. `host` is the
        /// #297 behaviour (the A/A negative control); `full`, the default when
        /// the flag is given, adds the D2 collective departure fence of
        /// `docs/498` §3.2: a peer-mapped monotonic counter per rank, one
        /// fence node after every package collective in the allow-list
        /// (`OneshotLaunch`, `TwoShotBf16Launch`, `AllGatherHeadsLaunch`,
        /// `ClusterMhcAllReducePostYNorm`; the last is the fused mHC
        /// all-reduce, fenced because it sums on the oneshot's channel).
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
        /// See `docs/337-deterministic-run.md` and
        /// `docs/498-deterministic-kernel-mode.md`.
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
        /// Runtime control for package-declared `--ep-shadow-experts` hot-expert
        /// shadow replication (`david/ember#2479`, `#2516`): `auto` runs online
        /// adaptive PCIe P2P shadow EPLB with a duty-cycled parallel observer
        /// (falling back safely to static tables on `--deterministic` or
        /// non-uniform layouts); `probe` runs online adaptive EPLB with 100%
        /// continuous per-wave routing telemetry; `static` keeps frozen
        /// export-time shadow tables with zero observer nodes or swaps; `off`
        /// zeroes device shadow tables to `-1` at boot for A/B control.
        #[arg(
            long,
            help_heading = "Diagnostics",
            help = "Control package-declared EP shadow experts: auto (default online adaptive EPLB), probe (adaptive + continuous telemetry), static (frozen export tables), or off (zero shadow tables for A/B).",
            long_help = "Control package-declared EP shadow experts: auto (default online adaptive EPLB), probe (adaptive + continuous telemetry), static (frozen export tables), or off (zero shadow tables for A/B).",
            value_enum,
            default_value_t = crate::dual_mode::shadow_eplb::EpShadowMode::Auto
        )]
        ep_shadow: crate::dual_mode::shadow_eplb::EpShadowMode,
        /// Diagnostic teacher-forcing for `/v1/completions`: accept
        /// `forced_tokens` and run the decode launches on that fixed token
        /// sequence, returning the per-step top-k from the package's logprob
        /// table. Off by default; without it the field is refused. Intended for
        /// the #297 width comparison (`docs/337-deterministic-run.md`).
        #[arg(
            long,
            help_heading = "Diagnostics",
            help = "Accept `forced_tokens` on `/v1/completions` and run the decode launches on that fixed token sequence.",
            long_help = "Accept `forced_tokens` on `/v1/completions` and run the decode launches on that fixed token sequence."
        )]
        diagnostic_forced_decode: bool,
        /// Experimental local kernel overlay: replace digest-pinned graph
        /// nodes with local cubins, reported in the boot log and
        /// `GET /v1/models`.
        #[arg(
            long,
            help_heading = "Package",
            help = "Experimental local kernel overlay that replaces digest-pinned graph nodes with local cubins.",
            long_help = "Experimental local kernel overlay that replaces digest-pinned graph nodes with local cubins.",
            value_name = "DIR"
        )]
        overlay: Option<PathBuf>,
        /// Requests a rank may hold for admission. This flag bounds the
        /// admission queue and is the wave-width ceiling: with the default
        /// `--decode-wave cover`, a value above one forms multi-lane cohorts
        /// sized by the cheapest measured cover.
        ///
        /// The default depends on the world size and deployment: an implicitly
        /// discovered multi-rank DP-EP package uses its signed per-rank
        /// `max_active` (`docs/2008/dp-ep-defaults.md`), while an explicit
        /// multi-rank `--gpus` world boots 32, the replay-7 arm's boot cap
        /// (`docs/491`). The latter is a ceiling above every measured cohort,
        /// not a measured width: replay 7's live lanes topped at 20 and held
        /// 13-16 lanes for most of its wall (david/ember#360 comment 19591),
        /// and replay 6's widest wave was 15 lanes. A one-device or
        /// `--rank`/`--peer` boot keeps the pre-flip single-lane default of 1.
        /// `serial` forces one request per wave.
        #[arg(
            long,
            help_heading = "Admission",
            help = "Requests a rank may hold for admission; also the wave-width ceiling.",
            long_help = "Requests a rank may hold for admission; also the wave-width ceiling."
        )]
        max_batch: Option<usize>,
        /// Admission settle window in microseconds: the longest a busy dispatch
        /// loop waits after the last arrival for companions before forming a
        /// wave (docs/61, docs/62, docs/322). With the adaptive default an idle
        /// loop takes immediately; the window applies only while another wave
        /// is already in flight. 0 restores the legacy recv+try_iter snapshot
        /// and is the no-wait control arm.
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
        /// World-front wave settle in microseconds. The front follows arrivals:
        /// it keeps collecting while the gap since the last head is below the
        /// compiled quiet gap, up to the compiled gather cap. A zero value
        /// takes what is already queued. Separate from --batch-settle-us on
        /// purpose: the rank's admission settle applies to control GETs too, so
        /// a one-second rank settle made every /internal/record digest cost one
        /// second per rank.
        #[arg(
            long,
            help_heading = "Admission",
            help = "World-front wave settle window in microseconds.",
            long_help = "World-front wave settle window in microseconds.",
            default_value_t = 2000
        )]
        wave_settle_us: u64,
        /// Admission mode. `continuous` lets the front hand a new cohort to
        /// every rank while the previous cohort is still decoding; every rank
        /// applies the same membership delta at the same decode-step boundary
        /// (docs/324, docs/481). `wave` is the control arm: a request that
        /// arrives while a cohort decodes waits for that cohort to finish.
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
        /// Bounded admission queue depth (docs/57 A0, docs/62). Overflow answers
        /// 429 with Retry-After; must be >= --max-batch.
        ///
        /// The default depends on the world size: an explicitly allocated
        /// multi-rank `--gpus` world boots 64, the replay-7 arm's value. An
        /// implicitly discovered multi-rank package instead uses its signed
        /// fleet-slot total when it declares one (256 for a DP4 package with
        /// 64 slots per rank). The replay-7 value is a sizing model (32
        /// closed-loop clients plus the 32-lane cohort ceiling), not a
        /// measured bound: replay 7's measured live widths topped at 20 lanes
        /// and its queue never filled (0 failed requests, no 429 counter;
        /// david/ember#360 comment 19591). A one-device or `--rank`/`--peer`
        /// boot keeps the pre-flip single-rank default of 16. The continuous
        /// front parks its collector at `inflight >= max_queue`, so a default
        /// below the client count turns ordinary arrival bursts into counted
        /// replay failures.
        #[arg(
            long,
            help_heading = "Admission",
            help = "Bounded admission queue depth; overflow answers 429 with `Retry-After`.",
            long_help = "Bounded admission queue depth; overflow answers 429 with `Retry-After`."
        )]
        max_queue: Option<usize>,
        /// Bounded HTTP front (docs/57 A0): sockets that may hold a reader
        /// permit at once. Defaults to `max(--max-queue + --max-batch + 32, 64)`
        /// (128 on a multi-rank world's flipped defaults, 64 on the pre-flip
        /// single-rank defaults), so a full queue cannot starve readers and the
        /// boot warning cannot fire on defaults; 0 restores the
        /// diagnostics-only unbounded mode.
        #[arg(
            long,
            help_heading = "Listening and auth",
            help = "Sockets that may hold a reader permit at once; 0 restores the unbounded diagnostic mode.",
            long_help = "Sockets that may hold a reader permit at once; 0 restores the unbounded diagnostic mode."
        )]
        max_connections: Option<usize>,
        /// How long a drain lets admitted requests finish, in seconds. The
        /// first SIGTERM or an authenticated `POST /admin/drain` starts one:
        /// new requests get `503 server_draining` with `Retry-After`, `/health`
        /// reports `"state":"draining"`, and once nothing is in flight (or this
        /// deadline passes, ending what is left with a typed SSE error) the
        /// bounded stop runs and the process exits. A second SIGTERM stops at
        /// once. 0 keeps SIGTERM the immediate hard stop (david/ember#998).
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
        /// Fixed KV page pool for paged request leases (docs/83). N leases a
        /// request's prompt + max_tokens pages from one pool and returns them
        /// when it finishes; a request that does not fit is refused with 503
        /// `kv_pool_exhausted` before decode. Requires --contract, a declared
        /// page table and a declared page size. 0 keeps the legacy static
        /// per-lane slices, except with the default session cache where 0
        /// auto-pages the package's whole mapped KV set so a hit can grow
        /// through the answer (no extra device KV memory). An explicit N
        /// always wins.
        #[arg(
            long,
            help_heading = "Cache",
            help = "Fixed KV page pool for paged request leases; 0 auto-pages under the session cache, else the static per-lane slices.",
            long_help = "Fixed KV page pool for paged request leases; 0 auto-pages under the session cache, else the static per-lane slices.",
            default_value_t = 0
        )]
        kv_pool_pages: usize,
        /// Cap on hot continuation snapshot rows backed on device. 0 keeps the
        /// package's signed snapshot declaration; a positive N caps the ring to
        /// at most N rows (never widening past the package declaration),
        /// returning the unmapped tail of `continuations` directly to KV planes
        /// while keeping the 2 GiB plane free margin.
        #[arg(
            long,
            help_heading = "Cache",
            help = "Cap on hot continuation snapshot rows backed on device; 0 keeps the package's signed declaration.",
            long_help = "Cap on hot continuation snapshot rows backed on device; 0 keeps the package's signed declaration.",
            default_value_t = 0
        )]
        snapshot_rows: u64,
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
        /// Total bytes a warm-restart store may hold (default 6 GiB: the
        /// ticket's 36 x 164.5k sessions are 5,383,618,560 B of payload,
        /// 5,407,330,212 B framed). This bounds the writer; the reader has no
        /// limit. A park that would cross the bound stops and leaves the
        /// remaining sessions cold.
        #[arg(long, help_heading = "Cache", help = "Total bytes a warm-restart store may hold.", long_help = "Total bytes a warm-restart store may hold.", default_value_t = crate::warm_restart::DEFAULT_LIMIT_BYTES)]
        warm_restart_bytes: u64,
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
            help = "Device ordinals in rank order; automatic for TP when CUDA exposes exactly the signed rank count.",
            long_help = "Device ordinals in rank order; automatic for TP when CUDA exposes exactly the signed rank count.",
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
    /// Replay a production planner ledger offline on the CPU.
    ///
    /// The ledger is the exact input snapshot written by `EMBER_MTP_PLANNER_LEDGER`.
    /// Every recorded decision is rebuilt and re-run through the shipping
    /// selector; any gap, truncation, unknown record or different selected plan
    /// fails the replay. Nothing in the outcome half of the ledger is used as a
    /// planner input.
    PlannerReplay {
        /// A ledger directory with `rank-<n>.jsonl` streams, or one stream file.
        ledger: PathBuf,
        /// Replay this rank's stream (default: rank 0).
        #[arg(long)]
        rank: Option<u32>,
        /// Validate and replay every rank stream independently.
        #[arg(long)]
        all_ranks: bool,
        /// Prove decisions even if a queued launch has no recorded terminal outcome.
        /// List those attempts; never infer their result or yield.
        #[arg(long)]
        allow_open_attempts: bool,
        /// Print the machine-readable replay report.
        #[arg(long)]
        json: bool,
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
    /// Read the signed kindle node overlay and plan its substitutions
    /// without opening a GPU.
    ///
    /// The package is authenticated exactly as `serve` authenticates it; the
    /// overlay's kernel asset is re-hashed against the signed digest; every
    /// graph is parsed and the node plan is printed. A plan of zero nodes is
    /// a valid answer (the fixture packages carry no DSV41 GEMV nodes), not
    /// an error.
    Kindle {
        package: PathBuf,
        #[arg(long, default_value = "fixtures/publisher.json")]
        publisher: PathBuf,
        #[arg(long)]
        graph: Option<String>,
        /// Rank whose signed graph set is planned. Default: 0.
        #[arg(long, default_value_t = 0)]
        rank: usize,
        #[arg(long, default_value = "")]
        namespace: String,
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
        #[arg(long, default_value = "fixtures/publisher.json")]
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
        #[arg(long, default_value = "fixtures/gb202-manifest.bin")]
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
        /// Plan a payload-format-2 package after its signature and structural
        /// checks only, without the stored-byte proof: no receipt is read or
        /// written and the byte pass is never run. For planning from the small
        /// files of a package whose weight payloads are not on this host. The
        /// plan says so on STDERR; nothing that runs a graph accepts it.
        #[arg(long, conflicts_with = "paranoid")]
        defer_byte_proof: bool,
        #[command(flatten)]
        readonly: crate::readonly::Args,
    },
    /// Offline CPU-only VRAM and host-RAM capacity planner (no GPU required).
    PlanMemory {
        manifest: PathBuf,
        /// Target per-GPU VRAM in GiB (e.g. 96 for RTX PRO 6000, 80 for H100).
        #[arg(long, default_value_t = 96.0)]
        vram_gib: f64,
        /// Reserved CUDA runtime/driver VRAM margin per GPU in GiB.
        #[arg(long, default_value_t = 1.5)]
        vram_margin_gib: f64,
        /// Optional host system RAM budget in GiB for Engram + host KV check.
        #[arg(long)]
        host_ram_gib: Option<f64>,
        /// Optional per-rank KV cache VRAM budget cap in GiB.
        #[arg(long)]
        kv_budget_gib: Option<f64>,
        /// Target per-rank concurrency (defaults to the package's declared concurrency).
        #[arg(long)]
        max_batch: Option<usize>,
        /// Optional snapshot-row cap (0 applies Ember's automatic wide-boot cap).
        #[arg(long, default_value_t = 0)]
        snapshot_rows: u64,
        /// Per-rank host KV offload tier budget in GiB.
        #[arg(long, default_value_t = 0.0)]
        host_tier_gib: f64,
        /// Pinned host-DRAM snapshot overflow rows per rank.
        #[arg(long, default_value_t = 0)]
        host_overflow_rows: u64,
        /// Engram host-RAM placement mode (`full` or `skip`).
        #[arg(long, value_enum, default_value_t = plan_memory::PlanEngramMode::Full)]
        engram: plan_memory::PlanEngramMode,
        /// Local rank to plan (defaults to rank 0 unless --all-ranks is set).
        #[arg(long, conflicts_with = "all_ranks")]
        rank: Option<usize>,
        /// Plan every rank in a multi-rank package.
        #[arg(long)]
        all_ranks: bool,
        /// Emit structured JSON instead of the human summary table.
        #[arg(long)]
        json: bool,
        /// Publisher profile. Required for payload-format-2 packages.
        #[arg(long)]
        publisher: Option<PathBuf>,
        /// Refuse a package that carries no content_id.
        #[arg(long)]
        require_content_id: bool,
        /// Plan a payload-format-2 package after signature and structural checks
        /// only, without hashing stored payload bytes.
        #[arg(long, conflicts_with = "paranoid")]
        defer_byte_proof: bool,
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
        #[arg(long, default_value = "fixtures/publisher.json")]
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
        #[arg(long, default_value = "fixtures/publisher.json")]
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
    /// Gate G0.5 real-package dual-mode live P2P migration & Phase-2c restore*
    /// parity probe (runs on any signed multi-rank DP-EP package).
    DualModeProbe(Box<DualModeProbeArgs>),
    /// Report device addresses a graph references that no allocation covers.
    Gaps {
        package: PathBuf,
        #[arg(long)]
        graph: String,
        #[arg(long, default_value = "fixtures/publisher.json")]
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
        #[arg(long, default_value = "fixtures/publisher.json")]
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
        /// docs/09 for this capture.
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
        /// Replay the publisher's own virtual-memory layout from `tools/vmm-reduce.py`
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
        /// Protocol template used by --synth.
        #[arg(long, default_value = "fixtures/frame-protocol-nomtp.log")]
        synth_template: PathBuf,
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
        /// first one cached at the package's page boundary. This is the prefix-cache path:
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
        #[arg(long, default_value = "fixtures/publisher.json")]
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
        #[arg(long, default_value = "fixtures/publisher.json")]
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
        /// Same as the positional RECIPE; accepted for flarepack-style calls.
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
        /// `git rev-parse HEAD` in the current directory.
        /// The recipe's own pin is recorded separately.
        #[arg(long, value_name = "40-HEX")]
        source_commit: Option<String>,
        /// Cell name recorded in the receipt (default: hostname).
        #[arg(long)]
        cell: Option<String>,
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
    /// Run the built-in fixture checks.
    Selftest,
    /// Print the Ember version and exit.
    Version,
    /// Replay real agent traces on CPU through Ember's scheduler, prefix cache,
    /// eviction, overflow tier, and DP-EP router to predict card rung metrics.
    TraceSim(serve::trace_sim::TraceSimArgs),
}

#[derive(clap::Args)]
struct DualModeProbeArgs {
    package: PathBuf,
    #[arg(long, default_value = "fixtures/publisher.json")]
    publisher: PathBuf,
    /// Namespace to verify under. Defaults to the publisher profile namespace.
    #[arg(long)]
    namespace: Option<String>,
    /// Comma-separated CUDA device indices (e.g. `0,1,2,3`).
    #[arg(long, value_delimiter = ',', required = true)]
    gpus: Vec<i32>,
    /// KV cache budget in GiB per card (0 uses the package default).
    #[arg(long, default_value_t = 0)]
    cache_gib: u64,
    /// Synthetic prompt length in tokens for Probe 1 (>= 2 pages + tail).
    #[arg(long, default_value_t = 300)]
    prompt_tokens: usize,
    /// Greedy speculative rounds executed on Rank 0 before live P2P migration.
    #[arg(long, default_value_t = 4)]
    prefix_rounds: usize,
    /// Greedy speculative rounds executed in lockstep across all ranks after migration/hydration.
    #[arg(long, default_value_t = 8)]
    verify_rounds: usize,
    /// Emit the Gate G0.5 measurement receipt as JSON.
    #[arg(long)]
    json: bool,
    #[command(flatten)]
    readonly: crate::readonly::Args,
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
            cli.resolve_self_test()?;
            Ok(cli)
        })
        .expect("spawn the cli parse thread")
        .join()
        .expect("the cli parse thread panicked")
}

/// Build the clap command tree on a thread with [`CLI_PARSE_STACK`] bytes of
/// stack so help-rendering tests share the same debug stack headroom as
/// [`parse_cli_from`].
#[cfg(test)]
fn cli_command() -> clap::Command {
    use clap::CommandFactory;
    std::thread::Builder::new()
        .name("cli-command".into())
        .stack_size(CLI_PARSE_STACK)
        .spawn(Cli::command)
        .expect("spawn the cli command thread")
        .join()
        .expect("the cli command thread panicked")
}

impl Cli {
    /// An omitted `--self-test` runs the
    /// test unless `--token-hashes` is present, in which case the test would
    /// have no credential and the mode is `SkippedTokens`; an explicit `on`
    /// with a token file is refused here, at argument time, with a clap error
    /// naming both flags, before any package or credential file is opened.
    fn resolve_self_test(&mut self) -> Result<(), clap::Error> {
        let Cmd::Serve {
            token_hashes,
            self_test,
            self_test_mode,
            ..
        } = &mut self.cmd
        else {
            return Ok(());
        };
        *self_test_mode =
            crate::serve::self_test::BootMode::resolve(*self_test, token_hashes.is_some())
                .map_err(|reason| {
                    clap::Error::raw(clap::error::ErrorKind::ArgumentConflict, reason)
                })?;
        Ok(())
    }

    /// Resolve admission defaults only after the deployment's device allocation
    /// is known. An explicit rank/device choice must never probe a second world.
    fn resolve_serve_world(
        &mut self,
        launcher_ranked: bool,
        discover: impl FnOnce(&Path, &Path) -> Result<Option<session::ImplicitWorld>>,
    ) -> Result<Option<Vec<i32>>> {
        let Cmd::Serve {
            package,
            publisher,
            gpu,
            gpus,
            rank,
            peer,
            deterministic,
            admission,
            max_batch,
            max_queue,
            ..
        } = &mut self.cmd
        else {
            return Ok(None);
        };
        *rank = rank_flag(*rank).map_err(serve::config_refusal)?;
        let (devices, declared_rank_slots, declared_fleet_slots) = match gpus {
            Some(list) => (Some(serve::parse_gpu_list(list)?), None, None),
            None if gpu.is_none() && rank.is_none() && peer.is_empty() && !launcher_ranked => {
                match discover(package, publisher)? {
                    Some(world) => (
                        Some(world.devices),
                        world.declared_rank_slots,
                        world.declared_fleet_slots,
                    ),
                    None => (None, None, None),
                }
            }
            None => (None, None, None),
        };
        if deterministic.is_none() && devices.as_ref().is_some_and(|list| list.len() > 1) {
            admission.get_or_insert(crate::continuous::AdmissionMode::Continuous);
            max_batch.get_or_insert(declared_rank_slots.unwrap_or(crate::serve::DEFAULT_MAX_BATCH));
            max_queue
                .get_or_insert(declared_fleet_slots.unwrap_or(crate::serve::DEFAULT_MAX_QUEUE));
        } else {
            admission.get_or_insert(crate::continuous::AdmissionMode::Wave);
            max_batch.get_or_insert(1);
            max_queue.get_or_insert(16);
        }
        Ok(devices)
    }
}

/// Remove the payload-2 synthetic images on a normal return and on a panic.
///
/// The shared `Payload2` view is cached in a process static, so its own guard
/// is never dropped when `main` returns. The server's clean stop `_exit`s past
/// destructors and calls [`ember_core::payload2::cleanup_temp_payloads`]
/// itself; a forced stop leaves them to the next boot's sweep
/// (`docs/1045-stop-deadline.md`); SIGTERM is handled in `serve::shutdown`.
struct PayloadTempCleanup;

impl Drop for PayloadTempCleanup {
    fn drop(&mut self) {
        ember_core::payload2::cleanup_temp_payloads();
    }
}

/// The exit status of a boot-time configuration refusal.
///
/// A runtime failure — including a world abort — exits 1, exactly as a crash
/// already did. 2 is the same status clap uses for a bad command line, so
/// "this command can never work" is one status across both layers. 0 is a
/// drained stop; 130/143 are the signal stops. Documented in
/// `docs/1045-stop-deadline.md` §4 and §7.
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
/// Production `ember serve` post-world exit helper: resolves `ConfigRefusal`
/// (exit 2) vs `WorldAbortExit` (exit 1), and when the signal/deadline monitor
/// is installed exits a terminal world abort directly via bounded `_exit(1)`
/// so `atexit` / `libcuda.so` DSO finalizers never run after rank-side
/// `stop_disposition` leaked the CUDA contexts and pinned buffers.
pub(crate) fn finish_serve_exit(
    outcome: Result<()>,
    abort: Option<(Option<u64>, String)>,
) -> Result<()> {
    let result = serve_exit(outcome, abort);
    if let Err(error) = &result {
        if error.downcast_ref::<WorldAbortExit>().is_some() && crate::serve::shutdown::installed() {
            crate::serve::shutdown::exit_world_abort();
        }
    }
    result
}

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
    let mut cli = parse_cli();
    // Shield recorded fixed device reservations and MappedHost ranges with
    // exterior PROT_NONE bookends on Linux before the process's first
    // `cuInit(0)` (for example `implicit_tp_devices`, `WorldPlacement`, or
    // `open_session_device`). Best-effort; released as soon as every rank
    // finishes `prepare_session*` or on early exit.
    let _va_guard_scope = match &cli.cmd {
        Cmd::Serve { package, .. } | Cmd::Infer { package, .. } => {
            Some(va_guard::arm_for_package_path(package))
        }
        _ => None,
    };
    // An external launcher's process must not discover and launch its own
    // complete world. Ember's explicit --rank / EMBER_RANK rules still apply.
    let launcher_ranked = ["RANK", "LOCAL_RANK", "EMBER_RANK"]
        .iter()
        .any(|name| std::env::var_os(name).is_some());
    // Default CUDA_DEVICE_MAX_CONNECTIONS=32 on multi-GPU boots strictly
    // before the process's first `cuInit(0)` (implicit multi-rank `serve`
    // discovery also invokes this inside the `visible_count` hook after
    // rank-0 metadata authenticates `degree > 1`).
    cuda_env::apply_multi_gpu_cuda_connections_default(cuda_env::is_multi_gpu_cli(
        &cli.cmd,
        launcher_ranked,
    ));
    let devices = cli.resolve_serve_world(launcher_ranked, |package, publisher| {
        session::implicit_tp_devices(package, publisher, || {
            cuda_env::apply_multi_gpu_cuda_connections_default(true);
            ember_cuda::Cuda::visible_device_count()
        })
    })?;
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
        Cmd::PlannerReplay {
            ledger,
            rank,
            all_ranks,
            allow_open_attempts,
            json,
        } => crate::planner_replay::run(&ledger, rank, all_ranks, json, allow_open_attempts),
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
        Cmd::Kindle {
            package,
            publisher,
            graph,
            rank,
            namespace,
            json,
        } => kindle_cmd(
            &package,
            &publisher,
            graph.as_deref(),
            rank,
            &namespace,
            json,
        ),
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
            contract,
            engram,
            engram_ram_budget,
            engram_pin_tables,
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
            prefill_chunk,
            decode_wave,
            deterministic,
            ep_shadow,
            diagnostic_forced_decode,
            overlay,
            max_batch,
            batch_settle_us,
            batch_hold_us,
            wave_settle_us,
            admission,
            max_queue,
            max_connections,
            drain_timeout,
            cache_gib,
            kv_pool_pages,
            snapshot_rows,
            warm_restart_dir,
            warm_restart_bytes,
            port,
            temperature,
            peer,
            rendezvous_bind,
            rendezvous_timeout_ms,
            gpus: _,
            paranoid,
            receipt_cache,
            no_receipts,
            request_log,
            capture_dir,
            capture_max_mib,
        } => {
            // The explicit or discovered allocation now fixes all omitted world defaults.
            let admission = admission.expect("serve defaults resolved");
            let max_batch = max_batch.expect("serve defaults resolved");
            let max_queue = max_queue.expect("serve defaults resolved");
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
            let overlay = overlay
                .as_deref()
                .map(|dir| {
                    anyhow::ensure!(
                        rank.is_none() && peer.is_empty(),
                        "--overlay requires one process for the complete rank world; use --gpus"
                    );
                    anyhow::ensure!(
                        warm_restart.is_none(),
                        "--overlay cannot read or publish persistent base-package inference state"
                    );
                    overlay_boot::load(dir, &package)
                })
                .transpose()
                .map_err(serve::config_refusal)?;
            // Built once, before any listener: an unreadable or malformed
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
            let engram_placement = ember_core::engram::EngramPlacementPolicy::from_cli(
                engram_ram_budget,
                &engram_pin_tables,
            )
            .map_err(|error| serve::config_refusal(anyhow::anyhow!("{error}")))?;
            let self_test =
                crate::serve::self_test::Handle::new(self_test).map_err(serve::config_refusal)?;
            let outcome = serve(
                &package,
                &publisher,
                gpu.unwrap_or(0),
                rank,
                kv_hygiene,
                contract,
                engram,
                &engram_placement,
                no_thinking,
                api_keys.as_ref(),
                request_log.as_deref(),
                capture_dir.as_deref(),
                crate::dogfood::capture_cap_bytes(capture_max_mib),
                &cors_origin,
                prefix_cache,
                allow_ignore_eos,
                allow_test_requests,
                greedy,
                self_test,
                prefill_chunk,
                serve::PrefillBatch::Auto,
                crate::kindle::Mode::Auto,
                overlay.as_ref(),
                max_batch,
                decode_wave,
                deterministic,
                ep_shadow,
                diagnostic_forced_decode,
                batch_settle_us,
                batch_hold_us,
                wave_settle_us,
                DEFAULT_WAVE_QUIET_GAP_US,
                DEFAULT_WAVE_GATHER_CAP_US,
                admission,
                max_queue,
                max_connections,
                30,
                crate::serve::SSE_KEEPALIVE_DEFAULT_SECS,
                crate::rank_group::DEFAULT_LAUNCH_GATE_TIMEOUT_MS,
                cache_gib,
                kv_pool_pages,
                snapshot_rows,
                warm_restart,
                &bind,
                &namespace_for(&publisher, None),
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
                devices,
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
            finish_serve_exit(outcome, abort)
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
            &synth_template,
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
            defer_byte_proof,
            readonly,
        } => plan_cmd(
            &manifest,
            boot,
            json,
            rank_flag(rank)?,
            publisher.as_deref(),
            require_content_id,
            defer_byte_proof,
            readonly.receipt_cache.as_deref(),
            readonly.paranoid,
        ),
        Cmd::PlanMemory {
            manifest,
            vram_gib,
            vram_margin_gib,
            host_ram_gib,
            kv_budget_gib,
            max_batch,
            snapshot_rows,
            host_tier_gib,
            host_overflow_rows,
            engram,
            rank,
            all_ranks,
            json,
            publisher,
            require_content_id,
            defer_byte_proof,
            readonly,
        } => {
            let args = plan_memory::PlanMemoryArgs {
                vram_gib,
                vram_margin_gib,
                host_ram_gib,
                kv_budget_gib,
                max_batch,
                snapshot_rows,
                host_tier_gib,
                host_overflow_rows,
                engram_mode: engram,
                rank: if all_ranks { None } else { rank_flag(rank)? },
                all_ranks,
                require_content_id,
                defer_byte_proof,
                paranoid: readonly.paranoid,
            };
            plan_memory::plan_memory_cmd(
                &manifest,
                publisher.as_deref(),
                readonly.receipt_cache.as_deref(),
                json,
                &args,
            )
        }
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
        Cmd::DualModeProbe(args) => {
            let DualModeProbeArgs {
                package,
                publisher,
                namespace,
                gpus,
                cache_gib,
                prompt_tokens,
                prefix_rounds,
                verify_rounds,
                json,
                readonly,
            } = *args;
            let admission = ember_core::payload2::AdmissionOptions::for_serve(
                readonly.paranoid,
                readonly.receipt_cache,
            );
            crate::serve::dual_mode_probe::run_dual_mode_probe(
                crate::serve::dual_mode_probe::DualModeProbeOpts {
                    package,
                    publisher: publisher.clone(),
                    namespace: namespace_for(&publisher, namespace.as_deref()),
                    gpus,
                    cache_gib,
                    prompt_tokens,
                    prefix_rounds,
                    verify_rounds,
                    json,
                    admission,
                },
            )
        }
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
            cell,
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
            cell.as_deref(),
            strict_tools,
            json,
        ),
        Cmd::Recipe { cmd } => recipe_cmd(cmd),
        Cmd::Store { cmd } => store_cmd(cmd),
        Cmd::Selftest => selftest(),
        Cmd::Version => {
            println!("{}", version_line());
            Ok(())
        }
        Cmd::TraceSim(args) => serve::trace_sim::run_cmd(args),
    }
}

fn version_line() -> String {
    format!("ember {}", env!("CARGO_PKG_VERSION"))
}

const SOURCE_COMMIT_HEX_LEN: usize = 40;

/// Where a receipt's build source commit came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SourceCommitSource {
    Flag,
    Git,
    Unavailable,
}

impl SourceCommitSource {
    fn as_str(self) -> &'static str {
        match self {
            Self::Flag => "flag",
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

/// Resolve the build commit: flag, then git.
fn resolve_source_commit_with<F>(
    explicit: Option<&str>,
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
    match git() {
        Some(value) => Ok((Some(value), SourceCommitSource::Git)),
        None => Ok((None, SourceCommitSource::Unavailable)),
    }
}

fn resolve_source_commit(explicit: Option<&str>) -> Result<(Option<String>, SourceCommitSource)> {
    resolve_source_commit_with(explicit, || git_head_in(Path::new(".")))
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
    cell: Option<&str>,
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
            "cell": {"name": cell_name(cell)},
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

fn cell_name(explicit: Option<&str>) -> String {
    explicit
        .map(str::to_string)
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
/// (or flarepack after its own check) can call this once per package.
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

/// Read the signed kindle overlay and print its per-graph node plan. No CUDA
/// context is opened: the plan is a pure function of the authenticated package
/// and the overlay, so a CPU cell can prove what a GPU boot would patch.
fn kindle_cmd(
    package: &Path,
    publisher: &Path,
    only_graph: Option<&str>,
    rank: usize,
    namespace: &str,
    json: bool,
) -> Result<()> {
    let mut pkg = Package::open(package)?;
    let raw = pkg.manifest_raw.clone();
    let meta = pkg.metadata_of(&raw)?;
    let pk = publisher_key(publisher)?;
    let selection = ember_core::rank::select_package_rank(&meta, Some(rank))
        .map_err(|error| anyhow::anyhow!(error.to_string()))?;
    pkg.admit_serving_rank(
        &pk,
        selection.rank,
        ember_core::payload2::AdmissionOptions::fast(),
    )?;
    let Some(mut loaded) = kindle::load(&mut pkg)? else {
        bail!(
            "package carries no signed {} overlay",
            kindle::OVERLAY_ASSET
        );
    };
    let dir = meta.directory_for_rank(selection.rank)?;
    let mut catalog = dir.catalog.clone();
    loaded.install_catalog(&mut catalog);
    // The routed rules need their device tail before any graph is planned;
    // the diagnostic command fails closed exactly as a `require` boot would.
    loaded.configure_scratch(&dir)?;
    let mut rows = Vec::new();
    let mut totals = kindle::Stats::default();
    for row in &dir.graphs {
        if only_graph.is_some_and(|want| want != row.name) {
            continue;
        }
        let rank_graph = pkg.graph_for_rank(&meta, &pk, namespace, selection.rank, &row.name)?;
        let graph = Graph::parse(&rank_graph.bytes)?;
        let plan = kindle::plan_graph(&loaded, &row.name, &graph, &catalog)?;
        match plan {
            Some(plan) => {
                totals.graphs += 1;
                totals.fused_pairs += plan.stats.fused_pairs;
                totals.removed_nodes += plan.stats.removed_nodes;
                totals.batched_nodes += plan.stats.batched_nodes;
                totals.sequence_nodes += plan.stats.sequence_nodes;
                totals.routed_nodes += plan.stats.routed_nodes;
                totals.replaced_nodes += plan.stats.replaced_nodes;
                rows.push(serde_json::json!({
                    "graph": row.name,
                    "patched": true,
                    "fused_pairs": plan.stats.fused_pairs,
                    "batched_nodes": plan.stats.batched_nodes,
                    "sequence_nodes": plan.stats.sequence_nodes,
                    "routed_nodes": plan.stats.routed_nodes,
                    "replaced_nodes": plan.stats.replaced_nodes,
                    "removed_records": plan.stats.removed_nodes,
                    "nodes_before": graph.records.iter().filter(|r| matches!(r, ember_core::Record::Node(_))).count(),
                    "nodes_after": plan.graph.records.iter().filter(|r| matches!(r, ember_core::Record::Node(_))).count(),
                }));
            }
            None => rows.push(serde_json::json!({
                "graph": row.name,
                "patched": false,
            })),
        }
    }
    if let Some(want) = only_graph {
        if !dir.graphs.iter().any(|row| row.name == want) {
            bail!("rank {} has no graph named {want}", selection.rank);
        }
    }
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "package": package,
                "rank": selection.rank,
                "asset": loaded.overlay.asset,
                "asset_sha256": loaded.overlay.asset_sha256,
                "arch": loaded.overlay.arch,
                "functions": loaded.overlay.functions.iter().map(|f| &f.symbol).collect::<Vec<_>>(),
                "rules": loaded.overlay.rules.len(),
                "graphs": rows,
                "totals": {
                    "graphs_patched": totals.graphs,
                    "fused_pairs": totals.fused_pairs,
                    "batched_nodes": totals.batched_nodes,
                    "sequence_nodes": totals.sequence_nodes,
                    "routed_nodes": totals.routed_nodes,
                    "replaced_nodes": totals.replaced_nodes,
                    "removed_records": totals.removed_nodes,
                },
            }))?
        );
    } else {
        println!(
            "kindle overlay  {}  {}  {} function(s), {} rule(s)",
            loaded.overlay.asset,
            loaded.overlay.asset_sha256,
            loaded.overlay.functions.len(),
            loaded.overlay.rules.len()
        );
        println!("package         {}", package.display());
        if let Some(arena) = &loaded.scratch {
            let offset = dir
                .device(&arena.device)
                .map(|device| arena.base.saturating_sub(device.va))
                .unwrap_or(arena.base);
            println!(
                "scratch arena   device {}  offset {:#x}  {} B",
                arena.device, offset, arena.bytes
            );
        }
        println!(
            "rank {} / {}   graphs {}",
            selection.rank,
            selection.degree,
            dir.graphs.len()
        );
        for row in &rows {
            if row["patched"].as_bool().unwrap_or(false) {
                println!(
                    "  {:<24} fused {}  batched {}  sequence {}  routed {}  replaced {}  removed {}  nodes {} -> {}",
                    row["graph"].as_str().unwrap_or("?"),
                    row["fused_pairs"],
                    row["batched_nodes"],
                    row["sequence_nodes"],
                    row["routed_nodes"],
                    row["replaced_nodes"],
                    row["removed_records"],
                    row["nodes_before"],
                    row["nodes_after"]
                );
            } else {
                println!(
                    "  {:<24} no target nodes (package kernels)",
                    row["graph"].as_str().unwrap_or("?")
                );
            }
        }
        println!(
            "totals          {} graph(s), {} fused pair(s), {} batched node(s), {} sequence node(s), {} routed chain(s), {} replaced node(s), {} record(s) removed",
            totals.graphs, totals.fused_pairs, totals.batched_nodes, totals.sequence_nodes, totals.routed_nodes, totals.replaced_nodes, totals.removed_nodes
        );
    }
    Ok(())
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
    /// Automatic ELF64 CUDA stack-limit state (`CU_LIMIT_STACK_SIZE`), restoring
    /// the recorded limit before any unverified PTX module loads lazily.
    stack_limit: crate::session::stack_limit::SessionStackLimit,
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
    /// published one. `None` unless all four ranks mapped their target buffer.
    logits_gather: Option<crate::logits_gather::Buffers>,
    /// Why this session cannot use the fast gather.
    logits_gather_note: Option<String>,
    /// The gather path each built graph took, for the one boot line.
    logits_gather_routes: std::collections::BTreeMap<String, crate::logits_gather::Route>,
    /// The one-shot latch for the logits-gather boot line.
    logits_gather_boot: crate::logits_gather::BootLatch,
    /// The `--deterministic` level, or `None`. `full` adds the D2 collective
    /// departure fence (`docs/498` §3.2).
    deterministic: Option<crate::deterministic::Level>,
    /// The peer-mapped departure-fence counters. `Some` only under `full`,
    /// after every rank published its page before the commit barrier.
    fence: Option<crate::deterministic::FenceBuffer>,
    /// Rank-local in-graph shadow-routing observer state (`Some` only under
    /// `--ep-shadow=probe` on packages declaring `ep_shadow`).
    shadow_probe: Option<crate::dual_mode::shadow_probe::ShadowProbeDeviceState>,
    /// The rank-local graph context of a same-process TP world. `None` for a
    /// single-rank session, whose graphs are used exactly as captured. When
    /// present, every graph is read from this rank's own signed directory and
    /// its rank-0 argument words are lowered onto this rank's allocations
    /// (`rank::graph`), so rank `r` never launches rank 0's address space.
    rank_ctx: Option<RankContext>,
    /// The signed kindle node overlay this package carries, if any. The module
    /// and its catalog rows are installed before the first graph is built.
    kindle: Option<crate::kindle::Loaded>,
    /// Rank-local execution plans for an explicitly selected experimental overlay.
    overlay: Option<crate::session::OverlaySession>,
    /// Launch capture, installed only when `EMBER_CAPTURE` was set. `None` is
    /// the shipped path; the driver hook then has nothing to call.
    capture: Option<std::sync::Arc<crate::capture::Capture>>,
    kindle_mode: crate::kindle::Mode,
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
    /// Persistent CUDA kernel handle, parameter-width, shared-memory ceiling,
    /// lane-attention, row-0 GEMV, and device-address caches shared across all
    /// graph builds in this session.
    kernel_meta: crate::session::KernelMetaCache,
    /// The page-locked arena every device-to-host read stages through
    /// (`session::readback`).
    readback: crate::session::readback::Staging,
    /// Asynchronous Two-Tier VMM hot/cold migrator & DSA sparse-prefetch
    /// controller (`None` on single-tier pure-VRAM boots).
    vmm_runtime: Option<crate::session::vmm_controller::VmmTierRuntime>,
    /// Boot-time pre-created CUDA copy stream reserved before KV-plane mapping
    /// so `VmmTierRuntime` never calls `cuStreamCreate` under tight VRAM.
    vmm_copy_stream: Option<crate::session::vmm_controller::VmmCopyStream>,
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
    if let Some(graph) = s.overlay.as_ref().and_then(|overlay| overlay.graph(name)) {
        return Ok(graph.clone());
    }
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
        anyhow::ensure!(
            audit.unmapped_count() == 0,
            "refusing to launch graph {name} with {} unmapped reservation argument(s): {}",
            audit.unmapped_count(),
            audit.receipt()
        );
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

/// The launch sequence of the captured request in `fixtures/frame-request-c.log`:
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
#[allow(clippy::disallowed_methods)] // `ember infer` only (`session::readback`)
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
#[allow(
    unknown_lints,
    clippy::chunks_exact_to_as_chunks,
    clippy::disallowed_methods // `ember infer` only (`session::readback`)
)]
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
/// completion tokens (`docs/10`).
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
    for op in kindle_ops() {
        println!("  {}", op.qualname());
    }
    println!("\nflare glue operations (named here, semantics from the siblings):");
    for op in GLUE_OPS {
        println!("  {}", op.qualname());
    }
    Ok(())
}

/// Parse one `EMBER_DUMP_AFTER` window; `parse_windows` splits a list.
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

    #[test]
    fn duration_cache_defaults_next_to_receipt_cache_and_retires_flag() {
        let err = super::parse_cli_from([
            "ember",
            "serve",
            "pkg.flare",
            "--duration-cache-path",
            "/tmp/dp-ep-durations.json",
        ])
        .err()
        .expect("--duration-cache-path must be rejected as retired");
        assert_eq!(err.kind(), clap::error::ErrorKind::UnknownArgument);

        assert!(
            crate::rank_group::duration_cache::default_cache_dir(None).is_none(),
            "disabled receipts must disable automatic duration caching"
        );
        let dir = crate::rank_group::duration_cache::default_cache_dir(Some(std::path::Path::new(
            "/var/cache/ember/payload2-receipts.json",
        )))
        .expect("default duration cache dir");
        let key = crate::rank_group::duration_cache::DpEpDurationCacheKey::new(
            "pkg-cli", 4, "sm_120a", 240,
        );
        let resolved = crate::rank_group::duration_cache::resolve_cache_path(&dir, &key);
        assert_eq!(
            resolved.parent(),
            Some(std::path::Path::new("/var/cache/ember/dp-ep-durations"))
        );
        assert_eq!(
            resolved.file_name().and_then(|s| s.to_str()),
            Some(format!("dp-ep-durations-{}.json", key.fingerprint_hex()).as_str())
        );
    }

    #[test]
    fn serve_engram_placement_flags_default_off_and_parse_hybrid() {
        let default_cli =
            super::parse_cli_from(["ember", "serve", "pkg.flare"]).expect("default serve parses");
        let super::Cmd::Serve {
            engram_ram_budget,
            engram_pin_tables,
            ..
        } = default_cli.cmd
        else {
            panic!("expected Serve subcommand");
        };
        assert!(engram_ram_budget.is_none());
        assert!(engram_pin_tables.is_empty());

        let hybrid_cli = super::parse_cli_from([
            "ember",
            "serve",
            "pkg.flare",
            "--engram-ram-budget",
            "128.5",
            "--engram-pin-tables",
            "1,14",
        ])
        .expect("hybrid engram placement flags parse");
        let super::Cmd::Serve {
            engram_ram_budget,
            engram_pin_tables,
            ..
        } = hybrid_cli.cmd
        else {
            panic!("expected Serve subcommand");
        };
        assert_eq!(engram_ram_budget, Some(128.5));
        assert_eq!(engram_pin_tables, vec![1, 14]);
    }

    #[test]
    fn version_flag_and_subcommand_report_package_version() {
        let expected = format!("ember {}\n", env!("CARGO_PKG_VERSION"));
        for flag in ["--version", "-V"] {
            let err = super::parse_cli_from(["ember", flag])
                .err()
                .expect("version flag exits via clap DisplayVersion");
            assert_eq!(err.kind(), clap::error::ErrorKind::DisplayVersion);
            assert_eq!(err.to_string(), expected);
        }
        let cli = super::parse_cli_from(["ember", "version"]).expect("version subcommand parses");
        assert!(matches!(cli.cmd, super::Cmd::Version));
        assert_eq!(
            format!("{}\n", super::version_line()),
            expected,
            "`ember version` and `ember --version` must emit the exact same version string"
        );
    }
}
