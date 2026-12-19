//! `ember trace-sim`: fast deterministic CPU replay of real agent traces
//! through Ember's live scheduler, prefix cache, eviction, SnapshotOverflow,
//! ReplyContinueGate, cold shared-head pioneer gating, dual-mode controller,
//! and DP-EP router.

mod engine;
mod input;
mod metrics;
mod rank;
mod timing;
mod usability;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod usability_tests;

use std::io::Read;
use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::Args;

use engine::{run_simulation_with_extra, SimExtraConfig, SimRunConfig};
use input::{prepare_workload, SimWorkload};
use rank::{SimFidelityOpts, SimPolicyOpts};
use timing::{HardwareProfile, DEFAULT_HARDWARE_PROFILE};
use usability::{
    ColdChurnConfig, ColdChurnScope, UsabilityConfig, DEFAULT_COLD_CHURN_PERIOD_S,
    DEFAULT_COLD_CHURN_SALT, DEFAULT_USABILITY_STEP_S, DEFAULT_USABILITY_WINDOW_S,
};

/// CLI arguments for `ember trace-sim`.
#[derive(Args, Debug, Clone)]
pub(crate) struct TraceSimArgs {
    /// Path to prepared workload JSON (use `-` for stdin).
    #[arg(long, value_name = "PATH")]
    pub(crate) input: PathBuf,
    /// Calibrated hardware timing/VRAM profile name (e.g. `dsv41-477b27bd-240w`).
    #[arg(long, default_value = DEFAULT_HARDWARE_PROFILE)]
    pub(crate) hardware_profile: String,
    /// Concurrent client lanes (e.g. 256 or 512).
    #[arg(long, default_value_t = 512)]
    pub(crate) concurrency: usize,
    /// Measured window length in simulated seconds.
    #[arg(long, default_value_t = 90.0)]
    pub(crate) seconds: f64,
    /// Skip the full-pool warm pass (start measured window cold).
    #[arg(long)]
    pub(crate) no_warm: bool,
    /// Ratio of live model completion length to trace recorded completion length
    /// (capped at each turn's request `max_tokens`, e.g. 8,192 on real traces).
    #[arg(long, default_value_t = 1.10)]
    pub(crate) output_scale: f64,
    /// Deterministic RNG seed for speculative draft acceptance.
    #[arg(long, default_value_t = 0)]
    pub(crate) seed: u64,
    /// Per-rank max concurrent batch capacity (defaults to the hardware profile's width).
    #[arg(long)]
    pub(crate) max_batch: Option<usize>,
    /// Boot/pioneer prefill chunk size in tokens.
    #[arg(long, default_value_t = 4096)]
    pub(crate) prefill_chunk: usize,
    /// Continuous joiner prefill chunk size in tokens.
    #[arg(long, default_value_t = 2048)]
    pub(crate) admission_prefill_chunk: usize,
    /// Override package `--speculative-token-capacity` (default from hardware profile).
    #[arg(long)]
    pub(crate) speculative_token_capacity: Option<usize>,
    /// Override package `--split-speculative-drafts` (`0..=7`; `0` = pure width-1 decode, default from hardware profile).
    #[arg(long)]
    pub(crate) split_speculative_drafts: Option<usize>,
    /// Override package `--ep-hetero-recv-tokens` (default from hardware profile).
    #[arg(long)]
    pub(crate) ep_hetero_recv_tokens: Option<usize>,
    /// Override package `--ep-max-local-tokens` (`0` = legacy `<= 4096` single-strip).
    #[arg(long, default_value_t = 0)]
    pub(crate) ep_max_local_tokens: usize,
    /// Override package `--ep-tbo-hetero-recv-tokens` (`0` = two-strip hetero disabled).
    #[arg(long, default_value_t = 0)]
    pub(crate) ep_tbo_hetero_recv_tokens: usize,
    /// Override package `--ep-prefill-tbo-min-tokens` (`0` = disabled; e.g. `1024` for TBO).
    #[arg(long, default_value_t = 0)]
    pub(crate) ep_prefill_tbo_min_tokens: usize,
    /// Model `recipes#196` wide `--dp-ep-coexec-prefill` (`coexec_prefill{T}`
    /// `FullMainOnly` single-strip non-terminal prefill graphs for elastic
    /// `1P+3D` / `2P+2D` in-node PD co-execution alongside `Decode`/`SplitVerify`).
    #[arg(long)]
    pub(crate) dp_ep_coexec_prefill: bool,
    /// Model opt-in `--dp-ep-cp-prefill` (`CP4-EP4` `cp4_prefill{4096,8192,16384}`
    /// and `DP2-CP2-EP4` `cp2_prefill{4096,8192}`) context-parallel prefill on
    /// existing DP4-EP4 replicated attention weights (`0 B` extra weight VRAM).
    #[arg(long)]
    pub(crate) dp_ep_cp_prefill: bool,
    /// Model zero-DraftProbs point-mass Prompt+Self Suffix Automaton tail extension
    /// depth (`0..=10`; total verify width capped at `16`, `0` = disabled; `0 B`
    /// extra `SplitProposalStorage.probabilities` VRAM and `0 ms` extra DSpark proposal).
    #[arg(long, default_value_t = 0)]
    pub(crate) sa_extension_depth: usize,
    /// Fraction of decode lanes matching a Prompt+Self SA suffix on coding/agentic
    /// workloads (`0.0..=1.0`, default `0.50`; active when `--sa-extension-depth > 0`
    /// or `--narrow-tree-verify`).
    #[arg(long, default_value_t = 0.50)]
    pub(crate) sa_trigger_prob: f64,
    /// Per-token conditional acceptance hazard of matched Prompt+Self SA tail tokens
    /// (`0.0..=0.995`, default `0.86`).
    #[arg(long, default_value_t = 0.86)]
    pub(crate) sa_hazard: f64,
    /// Model Low-C (`<= 16` lanes) Narrow multi-branch tree verification (`W <= 16`,
    /// zero-DraftProbs runner-up fork + root SA branch matching `recipes#197`
    /// `TreeSpeculationTopology`).
    #[arg(long)]
    pub(crate) narrow_tree_verify: bool,
    /// Override dedicated device snapshot rows (`0` = uncapped package declaration;
    /// omitted = Ember's live `auto_snapshot_rows_cap` policy).
    #[arg(long)]
    pub(crate) snapshot_rows: Option<u64>,
    /// Override per-rank pinned host overflow rows (omitted = Ember's live
    /// `default_host_overflow_rows_for_batch` policy).
    #[arg(long)]
    pub(crate) host_overflow_rows: Option<u64>,
    /// Rolling usability time-series window width in seconds (default: 60).
    #[arg(long, default_value_t = DEFAULT_USABILITY_WINDOW_S)]
    pub(crate) usability_window_s: f64,
    /// Rolling usability time-series window step in seconds (default: 60).
    #[arg(long, default_value_t = DEFAULT_USABILITY_STEP_S)]
    pub(crate) usability_step_s: f64,
    /// Continuous cold-arrival churn fraction during the warm steady-state window (0.0..=1.0).
    #[arg(long, default_value_t = 0.0)]
    pub(crate) cold_churn_rate: f64,
    /// Where continuous cold-churn sessions salt their opening turn (`full` or `after-system`).
    #[arg(long, value_enum, default_value_t = ColdChurnScope::Full)]
    pub(crate) cold_churn_scope: ColdChurnScope,
    /// Pacing period in seconds for continuous cold-churn arrivals (default: 60).
    #[arg(long, default_value_t = DEFAULT_COLD_CHURN_PERIOD_S)]
    pub(crate) cold_churn_period_s: f64,
    /// Salt prefix tag for continuous cold-churn sessions.
    #[arg(long, default_value = DEFAULT_COLD_CHURN_SALT)]
    pub(crate) cold_churn_salt: String,
    /// Optional per-rank KV page capacity override (comma-separated, e.g. `20000,20000,20000,20000`).
    #[arg(long, value_delimiter = ',')]
    pub(crate) kv_pages_per_rank: Option<Vec<usize>>,
    /// Model dropping the embedded Narrow TP4 catalog (`--dp-ep-narrow-max-fleet-concurrency 0`,
    /// reclaiming `1.602 GiB/rank` of VRAM and disabling narrow mode).
    #[arg(long)]
    pub(crate) no_narrow_catalog: bool,
    /// Model `--draft-head-quantization mxfp8` (faster proposal head, `+0.66..0.83 GiB/rank` VRAM).
    #[arg(long)]
    pub(crate) draft_head_mxfp8: bool,
    /// Disable `#2137` cold shared-head pioneer gating (ablation / pre-#2137 baseline).
    #[arg(long)]
    pub(crate) no_pioneer: bool,
    /// Disable `#2138` adaptive reply-continue backoff (store 100% of reply rows).
    #[arg(long)]
    pub(crate) no_reply_backoff: bool,
    /// Disable `#2138` boot device overflow VRAM reservation (clamps device overflow to 1 row/rank).
    #[arg(long)]
    pub(crate) no_overflow_reserve: bool,
    /// Disable `#2139` router home-affinity slack and widened skew cap.
    #[arg(long)]
    pub(crate) no_affinity_slack: bool,
    /// Disable `#2141` steady-wide dual-mode barrier/sync skip.
    #[arg(long)]
    pub(crate) no_steady_wide_fast: bool,
    /// Disable dual-mode Narrow TP4-EP4 tail (`<= 32` lanes).
    #[arg(long)]
    pub(crate) no_dual_mode: bool,
    /// Disable split W8/D7 speculation on unmasked waves (controls `#2134` plain vs split).
    #[arg(long)]
    pub(crate) no_split_spec: bool,
    /// Simulate `--own-replies` (next turn continues the previous turn's stored reply row).
    #[arg(long)]
    pub(crate) own_replies: bool,
    /// Enable `up-hyperflare-recipes#159` + `#2187` multi-width packed prefill
    /// (`b8-w256-p2048`, `b4-w512-p2048`, `b2-w1024-p2048`) alongside Export 1f `w=128`.
    #[arg(long)]
    pub(crate) wide_packed_prefill: bool,
    /// Enable `up-hyperflare-recipes#181` full-4K packed prefill (`p4096`
    /// terminal shapes `b{2,4,8,16}` + packed `EncoderOnly` `b{2,4,8}-p4096`,
    /// implying `--wide-packed-prefill`).
    #[arg(long)]
    pub(crate) full_4k_packed_prefill: bool,
    /// Expand or trim the session pool to N distinct returning-user sessions
    /// (matching `ladder.py --working-set-sessions N` for `c118601` overflow studies).
    #[arg(long)]
    pub(crate) working_set_sessions: Option<usize>,
    /// Fleet-wide host-DRAM KV-page offload capacity in GiB (`0.0` = disabled;
    /// models `serve/host_tier.rs` writeback on eviction & striped PCIe restore).
    #[arg(long, default_value_t = 0.0)]
    pub(crate) host_kv_gib: f64,
    /// Model VMM-aliased snapshot backing pages (non-zero `snapshot_backing_pages`)
    /// instead of Ember's dedicated non-aliased paged snapshot rows.
    #[arg(long)]
    pub(crate) aliased_snapshots: bool,
    /// Disable `#2179` `HeteroSplit` (`SplitVerify` overlapped with `FullMainOnly` prefill).
    #[arg(long)]
    pub(crate) no_hetero_split: bool,
    /// Disable `#2180` wait-tracked SRPT prefill ordering.
    #[arg(long)]
    pub(crate) no_prefill_srpt: bool,
    /// Disable `#2181` split-chain midpoint elision.
    #[arg(long)]
    pub(crate) no_split_chain: bool,
    /// Disable `#2182` dual-cap adaptive `EncoderOnly` `prefill4096` under churn backlog.
    #[arg(long)]
    pub(crate) no_encoder_prefill4096: bool,
    /// Disable `#2184` host-backed 16-row overflow shrink & 96 MiB post-graph margin reclaim.
    #[arg(long)]
    pub(crate) no_vram_reclaim: bool,
    /// Disable `#2189` live GPU KV headroom routing & 90% watermark deferral.
    #[arg(long)]
    pub(crate) no_kv_headroom: bool,
    /// Write the full JSON report to PATH instead of stdout.
    #[arg(long, value_name = "PATH")]
    pub(crate) json: Option<PathBuf>,
}

pub(crate) fn run_cmd(args: TraceSimArgs) -> Result<()> {
    if !args.output_scale.is_finite() || args.output_scale <= 0.0 {
        anyhow::bail!(
            "--output-scale must be finite and > 0 (got {})",
            args.output_scale
        );
    }
    let profile = HardwareProfile::from_name(&args.hardware_profile)?;
    let raw = if args.input.as_os_str() == "-" {
        let mut buf = String::new();
        std::io::stdin()
            .read_to_string(&mut buf)
            .context("reading trace-sim workload from stdin")?;
        buf
    } else {
        std::fs::read_to_string(&args.input)
            .with_context(|| format!("reading workload {}", args.input.display()))?
    };
    let workload: SimWorkload =
        serde_json::from_str(&raw).context("parsing trace-sim workload JSON")?;
    let traces = prepare_workload(&workload, args.output_scale, args.own_replies);
    let max_batch = args.max_batch.unwrap_or(profile.default_max_batch);
    validate_max_batch(&profile, max_batch)?;
    validate_working_set_sessions(args.working_set_sessions, args.concurrency)?;
    let split_drafts = args
        .split_speculative_drafts
        .unwrap_or(profile.default_split_drafts);
    if split_drafts > 7 {
        anyhow::bail!("--split-speculative-drafts must be in 0..=7 (got {split_drafts})");
    }
    let spec_token_capacity = args
        .speculative_token_capacity
        .unwrap_or(profile.default_spec_token_capacity);
    let ep_hetero_recv_tokens = args
        .ep_hetero_recv_tokens
        .unwrap_or(profile.default_ep_hetero_recv_tokens);
    let cfg = SimRunConfig {
        concurrency: args.concurrency,
        window_seconds: args.seconds,
        run_warm: !args.no_warm,
        output_scale: args.output_scale,
        seed: args.seed,
        policy: SimPolicyOpts {
            max_batch,
            prefill_chunk: args.prefill_chunk,
            admission_prefill_chunk: args.admission_prefill_chunk,
            ep_hetero_recv_tokens,
            spec_token_capacity,
            split_drafts,
            snapshot_rows_override: args.snapshot_rows,
            host_overflow_rows_override: args.host_overflow_rows,
            has_narrow_catalog: !args.no_narrow_catalog,
            draft_head_mxfp8: args.draft_head_mxfp8,
            kv_pages_override: args.kv_pages_per_rank,
            pioneer_gating: !args.no_pioneer,
            reply_backoff: !args.no_reply_backoff,
            overflow_reserve: !args.no_overflow_reserve,
            affinity_slack: !args.no_affinity_slack,
            steady_wide_fast: !args.no_steady_wide_fast,
            dual_mode: !args.no_dual_mode && !args.no_narrow_catalog,
            split_spec: !args.no_split_spec,
            own_replies: args.own_replies,
        },
        usability: UsabilityConfig {
            window_s: args.usability_window_s,
            step_s: args.usability_step_s,
        },
        cold_churn: ColdChurnConfig {
            rate: args.cold_churn_rate,
            scope: args.cold_churn_scope,
            period_s: args.cold_churn_period_s,
            salt_prefix: args.cold_churn_salt,
        },
    };

    let extra = SimExtraConfig {
        fidelity: SimFidelityOpts {
            hetero_split: !args.no_hetero_split,
            prefill_srpt: !args.no_prefill_srpt,
            split_chain: !args.no_split_chain,
            encoder_prefill4096: !args.no_encoder_prefill4096,
            vram_reclaim_2184: !args.no_vram_reclaim,
            kv_headroom_gating: !args.no_kv_headroom,
            wide_packed_prefill: args.wide_packed_prefill || args.full_4k_packed_prefill,
            full_4k_packed_prefill: args.full_4k_packed_prefill,
            ep_max_local_tokens: args.ep_max_local_tokens,
            ep_tbo_hetero_recv_tokens: args.ep_tbo_hetero_recv_tokens,
            ep_prefill_tbo_min_tokens: args.ep_prefill_tbo_min_tokens,
            dp_ep_coexec_prefill: args.dp_ep_coexec_prefill,
            dp_ep_cp_prefill: args.dp_ep_cp_prefill,
            aliased_snapshots: args.aliased_snapshots,
            host_kv_gib: args.host_kv_gib,
            sa_extension_depth: args.sa_extension_depth,
            sa_trigger_prob: args.sa_trigger_prob,
            sa_hazard: args.sa_hazard,
            narrow_tree_verify: args.narrow_tree_verify,
        },
        working_set_sessions: args.working_set_sessions,
    };

    let report = run_simulation_with_extra(&traces, &profile, &cfg, &extra)?;
    let json = serde_json::to_string_pretty(&report)?;
    if let Some(path) = args.json {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&path, format!("{json}\n"))
            .with_context(|| format!("writing {}", path.display()))?;
    } else {
        println!("{json}");
    }
    Ok(())
}

pub(crate) fn validate_max_batch(profile: &HardwareProfile, max_batch: usize) -> Result<()> {
    let upper = profile
        .wide_batch_buckets(usize::MAX)
        .last()
        .copied()
        .unwrap_or(profile.default_max_batch);
    if max_batch == 0 || max_batch > upper {
        anyhow::bail!(
            "--max-batch {max_batch} is incompatible with hardware profile {} \
             (supported 1..={upper})",
            profile.name,
        );
    }
    Ok(())
}

/// Validate optional `--working-set-sessions` returning-user pool size with
/// strict parity against `tools/agent-replay/ladder_usability.py:698`
/// (`validate_working_set_args`) and `tools/agent-replay/ladder.py:3456-3460`:
/// rejects `0` and any value smaller than `--concurrency`.
pub(crate) fn validate_working_set_sessions(
    working_set_sessions: Option<usize>,
    concurrency: usize,
) -> Result<()> {
    if let Some(n) = working_set_sessions {
        if n < 1 {
            anyhow::bail!("--working-set-sessions must be a positive integer (got {n})");
        }
        if n < concurrency {
            anyhow::bail!("--working-set-sessions ({n}) must be >= --concurrency ({concurrency})");
        }
    }
    Ok(())
}
