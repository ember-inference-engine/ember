//! Boot config enums, attention/decode-shape choices and their inline tests; moved out of `serve.rs` unchanged (wave 0).
#[cfg(test)]
use super::*;

/// A boot-time configuration refusal: a flag, environment value, package,
/// token file or requested port that is wrong, so retrying the same command
/// cannot work.
///
/// `main` maps this marker to exit 2. It must wrap only deterministic
/// refusals: a transient device, CUDA or IO failure during the same boot is
/// not this marker (or carries no marker) and exits 1, so `--restart
/// on-failure` retries it.
#[derive(Debug)]
pub(crate) struct ConfigRefusal(String);

impl ConfigRefusal {
    pub(crate) fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }

    /// The refusal text, with no chain: the marker is created at the refusal
    /// site and stores the flattened `{error:#}` when it wraps one.
    pub(crate) fn message(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for ConfigRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ConfigRefusal {}

/// Wrap a boot-stage error as a [`ConfigRefusal`], flattening its context
/// chain so `main`'s one final line keeps every cause.
pub(crate) fn config_refusal(error: impl std::fmt::Display) -> anyhow::Error {
    anyhow::Error::new(ConfigRefusal::new(format!("{error:#}")))
}

/// A [`ConfigRefusal`] from an owned message at a validation site.
pub(crate) fn config_refusal_message(message: impl Into<String>) -> anyhow::Error {
    anyhow::Error::new(ConfigRefusal::new(message))
}

/// The serving-limit checks that used to run as inline `bail!`s after the
/// socket was bound. They are pure configuration, so they live here where a
/// test can drive every arm without a device.
pub(crate) fn validate_serving_limits(
    max_queue: usize,
    max_batch: usize,
    launch_gate_timeout_ms: u64,
) -> anyhow::Result<()> {
    if max_queue < max_batch {
        return Err(config_refusal_message(format!(
            "--max-queue ({max_queue}) must be >= --max-batch ({max_batch})"
        )));
    }
    // A gate deadline is a liveness backstop, not a policy threshold: a
    // sub-second value would trip on a legitimate first-use graph
    // instantiation, and a zero would never expire.
    if !(100..=3_600_000).contains(&launch_gate_timeout_ms) {
        return Err(config_refusal_message(format!(
            "the launch-gate deadline ({launch_gate_timeout_ms} ms) must be between 100 and \
             3600000"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod config_refusal_tests {
    use super::{config_refusal, config_refusal_message, validate_serving_limits, ConfigRefusal};

    /// The serving-range family: each bad value is a typed configuration
    /// refusal (exit 2), and the boundary values are accepted.
    #[test]
    fn a_bad_serving_limit_is_a_config_refusal() {
        for error in [
            validate_serving_limits(1, 2, 30_000).unwrap_err(),
            validate_serving_limits(32, 32, 99).unwrap_err(),
            validate_serving_limits(32, 32, 3_600_001).unwrap_err(),
        ] {
            assert!(
                error.downcast_ref::<ConfigRefusal>().is_some(),
                "a bad serving limit is a configuration refusal: {error:#}"
            );
        }
        validate_serving_limits(32, 32, 100).expect("the documented boundary");
        validate_serving_limits(32, 32, 3_600_000).expect("the documented boundary");
    }

    /// A wrapping refusal keeps the whole chain in its message and downcasts
    /// through contexts, so a caller above it does not lose the marker.
    #[test]
    fn a_config_refusal_survives_context() {
        let wrapped = config_refusal(anyhow::anyhow!("bad --gpus list"))
            .context("parsing the boot arguments");
        let refusal = wrapped
            .downcast_ref::<ConfigRefusal>()
            .expect("the marker survives context");
        assert!(refusal.message().contains("bad --gpus list"), "{refusal}");
        let message = config_refusal_message("typed");
        assert_eq!(
            message.downcast_ref::<ConfigRefusal>().unwrap().message(),
            "typed"
        );
    }
}

/// Whether one prefill launch takes the package's lane kernel.
///
/// The single path and a batched lane both stage one text-only prompt per
/// prefill launch, so they must make the same choice. A batch that kept the
/// paged fallback changed row 0's logits by a bf16 ulp; in a long greedy decode
/// that is enough to flip a genuine near-tie (FIX-EMBER-BATCH-PREFILL-LANE).
pub(crate) fn lane_prefill_selected(
    lane_attn_available: bool,
    text_only: bool,
    graph: &str,
) -> bool {
    text_only && lane_attn_available && crate::prefill_policy::prefill_rung_tail(graph).is_some()
}

/// Largest request body this HTTP surface reads, and the same cap for an image
/// named by a local path: every image source is bounded before it is read.
pub(crate) const MAX_REQUEST_BODY_BYTES: usize = 32 << 20;

/// The default cohort ceiling the continuous front serves (`--max-batch`).
///
/// 32 is the replay-7 shape: the continuous arm booted `--max-batch 32` and
/// served 1,034/1,034 requests at 271.20 output tok/s against hyperflare's
/// 198.24, with hit TTFT p50 0.42 s against 10.08 s and latency p50 10.83 s
/// against 19.36 s (`david/ember#360` comment 2026-11-14T15:58Z; `docs/491`).
///
/// It is a ceiling, not a target, and it is the **multi-rank `--gpus` world
/// default**; a one-device boot keeps the pre-flip single-lane 1 (docs/491).
/// Replay 6's wave arm measured 76 cohorts with the width histogram
/// `1:22 2:17 3:2 7:1 8:1 9:20 10:5 12:5 13:2 15:1` (15-lane maximum, 5.37
/// mean; `david/ember#360` comment 18808), `docs/379` §1 measures 8-16 under
/// the same 2 ms gather, and replay 7's exact live widths were 1..20 with p50
/// about 14-15 (max 20; comment 19591). A default at the mean would cap those
/// waves; 32 leaves every measured cohort intact and is the width the recorded
/// acceptance boot named explicitly.
pub(crate) const DEFAULT_MAX_BATCH: usize = 32;

/// The multi-rank `--gpus` world's default admission queue depth
/// (`--max-queue`).
///
/// 64 is the value replay 7 booted with and a **sizing model**, not a measured
/// bound: 32 closed-loop clients plus the 32-lane cohort ceiling. The arm
/// completed 1,034/1,034 requests with 0 failed rows; the receipt has no front
/// 429 counter, so no 429 was observed, but its live-lane histogram (exact
/// widths 1..20, max 20) shows the queue was never filled and no 32+32 shape
/// ran (`david/ember#360` comment 19591; `docs/481` §2, `docs/491`).
///
/// The continuous front's collector parks at `inflight >= max_queue`, so the
/// default must cover the client count, not just the cohort width. The derived
/// `--max-connections` is `max(64 + 32 + 32, 64) = 128`; the replay-7 boot
/// printed it as derived, not passed.
pub(crate) const DEFAULT_MAX_QUEUE: usize = 64;

/// The typed refusal for a continuous boot with no world front.
///
/// A single-rank process has no membership protocol: the note it used to print
/// while running the pre-continuous path left `--admission continuous`
/// silently inert (FLIPCHECK risk 1). The two supported single-rank shapes are
/// the one-device world front (`--gpus <device>`) and the explicit wave control
/// arm (`--admission wave`); anything else is refused at boot instead of
/// serving a different mode than the operator asked for.
pub(crate) fn continuous_world_refusal(
    mode: crate::continuous::AdmissionMode,
    world_installed: bool,
) -> Option<String> {
    (mode.is_continuous() && !world_installed).then(|| {
        "--admission continuous needs a world front: pass --gpus <devices> (one device \
         runs the continuous single-rank front), or --admission wave for the single-rank \
         pre-wave path (docs/481)"
            .to_string()
    })
}

/// Decode attention choice for the split-KV path (M22).
///
/// `auto` launches `m22_decode_heads_kernel` (one K/V tile per split for every
/// query head of the K/V head) when the package's shape is one it covers;
/// `package` keeps the catalog's `attn_split_kernel` and the split count the
/// publisher baked, and is the paired A/B control.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DecodeAttn {
    Auto,
    #[cfg(test)]
    Package,
}

/// Wave scheduler for dense decode.
///
/// `cover` is the default for multi-lane serving: for each step's live cohort
/// it picks the cheaper of one padded launch of the smallest covering captured
/// width and the cheapest exact-width decomposition, priced by the seed table in
/// [`crate::decode_cover`]. Every rank reads that same table, so every rank
/// chooses the same cover. On the measured DSV41 ladder
/// that is one launch for every cohort from 3 to 32 lanes; a decomposition only
/// wins when it is more than 5 % cheaper.
///
/// `serial` is #272's one-request-per-wave path (the accuracy baseline);
/// `batched` stages one `decodeN` launch per exact-width group (the row-0
/// experiment, docs/162/169); `per-lane` keeps the wide wave but decomposes
/// each decode step into one `decode1` launch per lane, which is the launch
/// shape official Flare's dense arm uses. The pre-fix arm lost answers once a
/// second lane was admitted (docs/177, history); the prefill fix landed and
/// docs/180 measures 95.54 % (1,178/1,233) on the full C32 set, so `per-lane`
/// is the measured reference arm. `padded` is Flare's steady-state cohort
/// policy: one launch per step for the live cohort, the smallest captured width
/// covering it, ascending slot order, dead rows staged with the package's
/// padding values.
#[derive(clap::ValueEnum, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum DecodeWave {
    /// The cheapest cover per cohort: one padded launch of the next captured
    /// width, or an exact-width decomposition. The default.
    #[default]
    Cover,
    /// One client request per generation wave; the single-lane path.
    Serial,
    /// Up to `--max-batch` lanes in one `decodeN` launch, split into the
    /// package's exact captured widths.
    Batched,
    /// Up to `--max-batch` lanes, one `decode1` launch per lane. Opt-in. The
    /// pre-fix DSV41 gb202 arm was not answer-safe with a second lane admitted
    /// (docs/177); the prefill fix in docs/180 makes 4/8/32 lanes match their
    /// serial runs and the full C32 set 95.54 % (1,178/1,233). `cover` is the
    /// default; this arm is opt-in.
    PerLane,
    /// Up to `--max-batch` lanes in ONE `decodeN` launch: the smallest captured
    /// width that covers the live cohort, with the trailing rows staged as the
    /// official packer stages padding. This is Flare's dense policy.
    Padded,
}

/// Captured decode widths the exact-width ladder must never select.
///
/// `--decode-exclude-widths` is the diagnostic probe switch for isolating a
/// broken captured graph: an excluded width `W` is never a group, so `W` live
/// rows run as the package's next smaller captured widths (`8 -> 4+4`,
/// `7 -> 4+2+1`). It defaults to no exclusions, so `decode8` is a normal
/// captured width again. The `cover` policy removes excluded widths from both
/// of its candidates, so an excluded width is neither launched padded nor used
/// in a decomposition; `batched` filters the exact ladder the same way, and
/// `padded` launches one covering graph from the full ladder and ignores it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct DecodeExclusions {
    pub(crate) widths: std::collections::BTreeSet<usize>,
}

impl DecodeExclusions {
    /// Parse a comma- or space-separated width list; `none`, `-` and the empty
    /// string select no exclusion.
    #[cfg(test)]
    pub(crate) fn parse(list: &str) -> Result<Self> {
        let trimmed = list.trim();
        if trimmed.is_empty() || trimmed == "-" || trimmed.eq_ignore_ascii_case("none") {
            return Ok(Self::default());
        }
        let mut widths = std::collections::BTreeSet::new();
        for item in trimmed
            .split(',')
            .flat_map(|part| part.split_whitespace())
            .filter(|item| !item.is_empty())
        {
            let width: usize = item.parse().with_context(|| {
                format!("--decode-exclude-widths: `{item}` is not a decode width")
            })?;
            if width == 0 {
                anyhow::bail!("--decode-exclude-widths: `0` is not a decode width");
            }
            widths.insert(width);
        }
        Ok(Self { widths })
    }

    pub(crate) fn contains(&self, width: usize) -> bool {
        self.widths.contains(&width)
    }

    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.widths.is_empty()
    }

    /// Canonical CLI spelling, for the boot receipt and the wave fingerprint.
    #[cfg(test)]
    pub(crate) fn as_list(&self) -> String {
        if self.widths.is_empty() {
            return "none".to_string();
        }
        self.widths
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",")
    }
}

/// The short-wave bound `--deterministic` uses in place of the admission hold.
///
/// The flag removes the clocked *admission* wait, but a rank's tagged-wave gate
/// uses the hold as its bound for the rest of the cohort the world front
/// announced. The front writes every lane of a wave to every rank before it
/// reads any response, and the measured handoff spread is 0.35-2.1 ms; forcing
/// the hold to 0 collapses the gate to `hold.max(1 ms)` and aborts a cohort the
/// front did form. With `settle == 0` `Queue::next` still takes immediately, so
/// this bound changes no admission decision. Five seconds is far above the
/// handoff spread and well below the world's request deadline. `#371` replaces
/// the hold with the front's own lane-delivery count; this bound is the fix on
/// the base rule and becomes inert when that lands.
pub(crate) const DETERMINISTIC_HOLD_US: u64 = 5_000_000;

/// Resolve the exclusion set from the CLI spelling and the wave.
///
/// There is no default exclusion: an unset flag selects the plain ladder on
/// every policy, so a captured width is never removed because of #297. An
/// explicit list is the diagnostic switch and always wins, including
/// `none`/`-`/empty. The wave is still part of the signature because the boot
/// receipt scopes an explicit list to the width-grouping policies (`cover`,
/// `batched`); keeping the resolver pure is what lets that precedence be tested
/// without a package or a GPU.
#[cfg(test)]
pub(crate) fn resolve_decode_exclusions(
    explicit: Option<&str>,
    _wave: DecodeWave,
) -> Result<DecodeExclusions> {
    match explicit {
        Some(list) => DecodeExclusions::parse(list),
        None => Ok(DecodeExclusions::default()),
    }
}

/// One boot line describing the exclusion switch.
#[cfg(test)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum DecodeExclusionBoot {
    /// The switch applies; printed as `[    OK    ]`.
    Applied(String),
    /// The switch is accepted but has no (or a partial) effect; printed as
    /// `[  warn  ]`.
    Warn(String),
}

/// The boot receipt for a configured exclusion set, or the refusal that stops
/// the boot.
///
/// Warnings rather than refusals for a package that does not declare a named
/// width: an explicit list may be shared between packages, and the greedy
/// ladder simply never sees the width. Refusing every captured width is fatal
/// because the boot could not honour the operator's request at all.
#[cfg(test)]
pub(crate) fn decode_exclusion_boot(
    excluded: &DecodeExclusions,
    declared: &[usize],
    wave: DecodeWave,
) -> Result<Vec<DecodeExclusionBoot>> {
    if excluded.is_empty() {
        return Ok(Vec::new());
    }
    let list = excluded.as_list();
    let declared_list = declared
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",");
    if declared.is_empty() {
        return Ok(vec![DecodeExclusionBoot::Warn(format!(
            "Decode wave.  --decode-exclude-widths {list} names no captured \
             decodeN width (the package declares none)"
        ))]);
    }
    let mut lines = Vec::new();
    let undeclared = excluded
        .widths
        .iter()
        .copied()
        .filter(|width| !declared.contains(width))
        .collect::<Vec<_>>();
    if !undeclared.is_empty() {
        lines.push(DecodeExclusionBoot::Warn(format!(
            "Decode wave.  --decode-exclude-widths {list} names captured widths \
             this package does not declare (declared {declared_list}); the \
             undeclared widths have no effect"
        )));
    }
    if declared.iter().all(|width| excluded.contains(*width)) {
        anyhow::bail!(
            "--decode-exclude-widths {list} excludes every captured decode width \
             ({declared_list})"
        );
    }
    let line = match wave {
        DecodeWave::Cover => DecodeExclusionBoot::Applied(format!(
            "Decode wave.  excluded captured widths {list}: the cover launches only \
             from the remaining widths, padded or decomposed"
        )),
        DecodeWave::Batched => DecodeExclusionBoot::Applied(format!(
            "Decode wave.  excluded captured widths {list}: W live rows run as \
             the next smaller captured widths"
        )),
        DecodeWave::Serial | DecodeWave::PerLane => DecodeExclusionBoot::Warn(format!(
            "Decode wave.  --decode-exclude-widths {list} applies to the width-grouping \
             policies (cover, batched) only; policy {} launches do not group by width, \
             but the boot ladder omits the excluded graphs",
            wave.as_str()
        )),
        // `rungs_with` plans padded from the full captured ladder, so this
        // policy ignores the switch in both the launch and the boot ladder.
        DecodeWave::Padded => DecodeExclusionBoot::Warn(format!(
            "Decode wave.  --decode-exclude-widths {list} applies to the width-grouping \
             policies (cover, batched) only; policy padded launches one covering graph \
             and the boot ladder keeps every captured width"
        )),
    };
    lines.push(line);
    Ok(lines)
}

impl DecodeWave {
    /// Generation-wave width the world front forms for this mode.
    #[must_use]
    pub(crate) fn wave_width(self, max_batch: usize) -> usize {
        match self {
            Self::Serial => 1,
            Self::Cover | Self::Batched | Self::PerLane | Self::Padded => max_batch.max(1),
        }
    }

    /// Whether the mode launches one covering graph and stages a dead tail.
    #[must_use]
    pub(crate) fn padded(self) -> bool {
        matches!(self, Self::Padded)
    }

    /// Whether the mode picks the cheapest cover from the cost table.
    #[must_use]
    pub(crate) fn cover(self) -> bool {
        matches!(self, Self::Cover)
    }

    /// Whether each dense lane gets its own `decode1` launch.
    #[must_use]
    pub(crate) fn per_lane(self) -> bool {
        matches!(self, Self::PerLane)
    }

    #[must_use]
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Cover => "cover",
            Self::Serial => "serial",
            Self::Batched => "batched",
            Self::PerLane => "per-lane",
            Self::Padded => "padded",
        }
    }
}

impl DecodeAttn {
    /// Whether a decode graph may use the ember heads kernel and its splits.
    #[must_use]
    pub(crate) fn ember(self) -> bool {
        matches!(self, Self::Auto)
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            #[cfg(test)]
            Self::Package => "package",
        }
    }
}

#[cfg(test)]
mod decode_attn_tests {
    use super::DecodeAttn;

    #[test]
    fn package_is_the_control_arm_and_auto_is_not() {
        assert!(!DecodeAttn::Package.ember());
        assert!(DecodeAttn::Auto.ember());
    }
}

#[cfg(test)]
mod prefill_attn_tests {
    use super::lane_prefill_selected;

    #[test]
    fn a_text_prefill_takes_the_lane_kernel_on_every_path() {
        assert!(lane_prefill_selected(true, true, "prefill64"));
        assert!(lane_prefill_selected(true, true, "prefill128"));
        // A missing kernel, an image prefill and non-prefill graphs all
        // keep the package's function.
        assert!(!lane_prefill_selected(false, true, "prefill64"));
        assert!(!lane_prefill_selected(true, false, "prefill64"));
        assert!(!lane_prefill_selected(true, true, "decode2"));
        assert!(!lane_prefill_selected(true, true, "init1"));
    }
}
