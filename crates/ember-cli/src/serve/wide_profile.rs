//! The opt-in measured-wide template profile.
//!
//! `EMBER_MTP_WIDE_PROFILE` names a strict v1 JSON price table compiled from
//! complete rank-0 steps (whole partitions or separately priced serial
//! components). It is scoped to the exact manifest, card and dense policy; a foreign file is
//! a boot refusal, not a prior. Only a mask-enabled adaptive MTP boot reads it,
//! and only the leader plans from it: every rank carries the leader's complete
//! decision (a measured template or the ordinary dense step), so a follower
//! never prices a round from a rank-local table.
//!
//! Widths one to four keep the shipped legacy cohort mask. The profile's
//! complete decision range is exactly its explicit width bitset, so
//! five-to-seven live lanes and every sparse unpriced width take the stock
//! ordinary dense path instead of activating the legacy partial mask above its
//! cap or a mask-wide dense wrapper. The profile never extrapolates a width,
//! substitutes a graph median or turns a cold sample into evidence.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use crate::launch_plan::WideProfileTag;
use crate::mtp_cohort::round::measured::{self, ResolvedProfile, WideProfile};
use crate::mtp_cohort::round::{WaveInput, WavePlan};

/// Enables the measured-wide profile and names its path.
pub(crate) const WIDE_PROFILE_ENV: &str = "EMBER_MTP_WIDE_PROFILE";

/// The widest live wave the opt-in experiment can measure. The profile's
/// complete-decision range is its explicit width bitset, not this bound: an
/// unpriced width in the range keeps the stock ordinary dense path.
pub(crate) const WIDE_PROFILE_MAX_LANES: usize = 32;

/// The narrowest live wave a profile may price. Widths below this keep the
/// shipped mask/dense behavior even when the boot loaded a profile.
pub(crate) const WIDE_PROFILE_PRICED_MIN_LANES: usize = 8;

/// The canonical identity of the boot's dense staging policy.
///
/// The profile is measured under one policy, so the boot must compare the
/// actual `--decode-wave` and exclusion set. An unexcluded boot keeps the
/// historical short spelling (`batched`, `cover`, `padded`, `per-lane`,
/// `serial`); an explicit exclusion set is appended because it changes the
/// dense launch shape the measured dense price covers.
pub(crate) fn dense_policy_key(
    wave: crate::serve::DecodeWave,
    excluded: &crate::serve::DecodeExclusions,
) -> String {
    if excluded.is_empty() {
        wave.as_str().to_string()
    } else {
        format!("{};exclude={}", wave.as_str(), excluded.as_list())
    }
}

/// A validated profile bound to this boot's catalogue and identities.
pub(crate) struct ActiveWideProfile {
    path: PathBuf,
    resolved: ResolvedProfile,
    /// The exact widths this profile priced, as bits `8..=32`.
    widths: u64,
    /// SHA-256 of the exact profile file every rank read. The step report
    /// carries the fixed bytes so a world whose ranks loaded different files
    /// fails before a launch instead of pairing two price tables; no step
    /// allocates for it.
    fingerprint: [u8; 32],
}

impl ActiveWideProfile {
    /// Read, parse and prove one profile against this boot.
    ///
    /// A missing file, malformed JSON, an unsupported version, a foreign
    /// package/card/dense policy, an unknown graph name or a width outside the
    /// eight-to-thirty-two experiment are typed refusals. Nothing is repaired
    /// and no value is extrapolated.
    pub(crate) fn load(
        path: &Path,
        package_key: &str,
        card_key: &str,
        dense_policy: &str,
        graph_names: &[String],
    ) -> Result<Self> {
        let bytes = std::fs::read(path)
            .with_context(|| format!("reading {WIDE_PROFILE_ENV} {}", path.display()))?;
        let profile: WideProfile = serde_json::from_slice(&bytes)
            .with_context(|| format!("parsing {WIDE_PROFILE_ENV} {}", path.display()))?;
        for width in &profile.widths {
            anyhow::ensure!(
                (WIDE_PROFILE_PRICED_MIN_LANES..=WIDE_PROFILE_MAX_LANES).contains(&width.lanes),
                "{WIDE_PROFILE_ENV} {}: width {} is outside the measured {}-{}-lane profile",
                path.display(),
                width.lanes,
                WIDE_PROFILE_PRICED_MIN_LANES,
                WIDE_PROFILE_MAX_LANES
            );
        }
        let resolved = profile
            .resolve_checked(package_key, card_key, dense_policy, graph_names)
            .map_err(|error| anyhow::anyhow!("{WIDE_PROFILE_ENV} {}: {error}", path.display()))?;
        let fingerprint = ember_core::crypto::sha256(&bytes);
        let mut widths = 0u64;
        for width in (WIDE_PROFILE_PRICED_MIN_LANES..=WIDE_PROFILE_MAX_LANES)
            .filter(|width| resolved.partitions(*width).is_some_and(|p| !p.is_empty()))
        {
            widths |= 1u64 << width;
        }
        Ok(Self {
            path: path.to_path_buf(),
            resolved,
            widths,
            fingerprint,
        })
    }

    /// The explicit priced widths, as bits `8..=32`.
    #[must_use]
    pub(crate) fn widths(&self) -> u64 {
        self.widths
    }

    /// Whether this exact width has a measured profile entry. Only these
    /// widths take the complete carried decision; every other width keeps the
    /// stock ordinary dense path (and its mask/dense admission rule).
    #[must_use]
    pub(crate) fn contains(&self, lanes: usize) -> bool {
        lanes < 64 && self.widths & (1u64 << lanes) != 0
    }

    /// The boot-trace spelling of the same identity.
    #[must_use]
    pub(crate) fn fingerprint_hex(&self) -> String {
        hex::encode(self.fingerprint)
    }

    /// The report tag: explicit width bitset plus the fixed identity.
    #[must_use]
    pub(crate) fn tag(&self) -> WideProfileTag {
        WideProfileTag {
            widths: self.widths,
            digest: self.fingerprint,
        }
    }

    /// The file this profile was read from, for the boot line.
    #[must_use]
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    /// The exact widths the profile measured, for the boot line.
    #[must_use]
    pub(crate) fn priced_widths(&self) -> Vec<usize> {
        (WIDE_PROFILE_PRICED_MIN_LANES..=WIDE_PROFILE_MAX_LANES)
            .filter(|width| self.contains(*width))
            .collect()
    }

    /// Plan one complete round from the measured table. The leader only.
    #[must_use]
    pub(crate) fn plan(&self, input: &WaveInput<'_, '_>, width: usize) -> WavePlan {
        measured::plan_profiled_round(input, width, &self.resolved)
    }
}

impl crate::serve::Serving {
    /// Whether this exact lane count has a measured profile entry. Only these
    /// widths carry the profile's complete decision; an unpriced width is the
    /// stock ordinary dense path, never a dense wrapper with mask-wide
    /// admission.
    pub(crate) fn wide_profile_contains(&self, lanes: usize) -> bool {
        self.mtp_wide_profile
            .as_ref()
            .is_some_and(|profile| profile.contains(lanes))
    }

    /// The loaded profile's tag, or `None`. Every rank reports it so the plan
    /// can refuse a world that read different files.
    pub(crate) fn wide_profile_tag(&self) -> Option<WideProfileTag> {
        self.mtp_wide_profile.as_ref().map(ActiveWideProfile::tag)
    }
}
