//! Fail-open persisted hardware step-curve cache for [`DpEpGraphDurationTracker`].
//!
//! Captures the per-graph homogeneous EMA and heterogeneous upper-bound step
//! durations measured on live DP-EP waves and persists them across restarts so
//! `HeteroSplit` makespan-aware verifier selection (`prefill_floor_us` and
//! `dp_ep_graph_duration_us`) starts warm on Wave 1 instead of paying a cold-boot
//! observation period after every restart.
//!
//! Safety and compatibility invariants:
//! - Keyed by `(package_digest, world_size, device_arch, power_cap_bucket_w)` so
//!   timings from a different model package, world size, power cap, or
//!   homogeneous GPU architecture never cross-contaminate; multi-GPU
//!   heterogeneous worlds are isolated under `"hetero:<sorted-per-rank-arches>"`
//!   (built from `nvidia-smi` `name` + `compute_cap`) whenever every rank
//!   reports architecture metadata (a driver marketing-name change may fork that
//!   key, costing at most one cold start). Homogeneous worlds, legacy 3-column
//!   `nvidia-smi` fallbacks without `compute_cap`, and multi-GPU worlds where
//!   one or more ranks omit `compute_cap`/`name` (e.g. `[N/A]`/`[Not Supported]`)
//!   fall back to keying `device_arch` on rank 0's CUDA `card_key` so valid
//!   power-cap measurements still preserve warm starts (trading exact
//!   heterogeneous isolation on partial-metadata worlds for warm heuristic curve
//!   reuse).
//! - Integrity-checked via a SHA-256 digest over the canonical JSON payload, with
//!   explicit `schema_version`, bounded file size (`MAX_CACHE_FILE_BYTES`) on
//!   both load and save, and a wall-clock TTL (`DEFAULT_CACHE_TTL_SECS`) tracked
//!   independently per observation for `homog_ema_us` and `hetero_min_us` so
//!   long server uptime or partial refreshes never extend expired curves.
//!   `hetero_observed_at_secs` tracks the age of the retained minimum upper
//!   bound (`us <= best`), so slower-than-best heterogeneous samples do not
//!   extend its TTL.
//! - Strictly fail-open on load and hardware probe: missing, truncated, corrupt,
//!   oversized, schema-mismatched, unmatched-key, stale files, or failed/timed-out
//!   `nvidia-smi` probes never fail serving startup and never overwrite fresh
//!   in-process measurements. A missing `nvidia-smi` binary (`NotFound`, e.g. in
//!   minimal containers) degrades to [`PowerCapProbe::Unavailable`] (bucket `0`,
//!   keyed by `device_arch`), whereas subprocess execution errors, timeouts,
//!   or incomplete/mixed power-cap world rows return [`PowerCapProbe::Failed`]
//!   and refuse bucket `0`.
//! - Fail-closed against clobbering unrelated non-empty files on save: an
//!   existing **non-empty** regular file that fails verified cache-envelope
//!   decoding, or any non-regular path (directory, `/dev/null`, socket, FIFO),
//!   is left untouched ([`CacheSaveOutcome::RefusedUnrecognizedFile`]); any
//!   existing 0-byte regular file (including a pre-created placeholder or empty
//!   sentinel) is adopted as an empty profile map and replaced.
//! - Atomic write via sibling temp file + `sync_all` + rename (with Windows-safe
//!   existing-target replacement fallback) and UTF-8-safe JSON serialization.
//! - Single-writer ownership: within one DP-EP world only rank 0 loads/saves
//!   (`boot_dp_ep_duration_cache` / `save_dp_ep_duration_cache_on_exit`), and
//!   operators must give concurrent `ember serve` processes separate cache paths
//!   or separate directories (one writer per path).

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{DpEpGraphDurationTracker, RankWorld};

/// On-disk envelope schema version.
pub(crate) const CACHE_SCHEMA_VERSION: u32 = 1;

/// Default wall-clock TTL (7 days) before cached step curves require refresh.
///
/// Tracked independently per observation: `homog_observed_at_secs` updates on
/// every homogeneous sample, while `hetero_observed_at_secs` tracks the age of
/// the retained minimum upper bound (`us <= best`) so slower-than-best
/// heterogeneous samples do not extend its TTL.
pub(crate) const DEFAULT_CACHE_TTL_SECS: u64 = 7 * 24 * 60 * 60;

/// Maximum forward clock skew tolerated before forcing a stale refresh (1 hour).
const MAX_FUTURE_SKEW_SECS: u64 = 60 * 60;

/// Hard upper bound on serialized cache file size (1 MiB) enforced on BOTH load
/// and save so a saved file is always readable under the same bound.
pub(crate) const MAX_CACHE_FILE_BYTES: usize = 1024 * 1024;

/// Maximum distinct hardware profiles retained in one shared cache file.
const MAX_PROFILES: usize = 32;

/// Maximum graph duration entries retained per hardware profile.
const MAX_ENTRIES_PER_PROFILE: usize = 4096;

/// Power-cap quantization bucket width (in watts) so minor telemetry jitter does
/// not split cache keys while distinct power regimes (e.g. 240 W vs 450 W) stay
/// strictly isolated.
pub(crate) const POWER_CAP_BUCKET_W: u32 = 25;

/// Wall-clock timeout for the opt-in `nvidia-smi` hardware probe so a wedged
/// GPU driver never hangs `ember serve` startup.
const NVIDIA_SMI_TIMEOUT: Duration = Duration::from_secs(3);

/// Hard cap on stdout/stderr read from a hardware probe subprocess.
const MAX_PROBE_OUTPUT_BYTES: u64 = 256 * 1024;

static TMP_NONCE: AtomicU64 = AtomicU64::new(1);

/// True when `ts` is a valid non-zero Unix timestamp within `[now_secs - ttl_secs,
/// now_secs + MAX_FUTURE_SKEW_SECS]` and `now_secs > 0`.
#[inline]
pub(crate) const fn is_fresh_timestamp(ts: u64, now_secs: u64, ttl_secs: u64) -> bool {
    now_secs > 0
        && ts > 0
        && ts <= now_secs.saturating_add(MAX_FUTURE_SKEW_SECS)
        && now_secs.saturating_sub(ts) <= ttl_secs
}

/// Quantize a GPU power cap (watts) to the nearest [`POWER_CAP_BUCKET_W`]-watt
/// bucket (`0` remains `0` for unknown/unreported power caps).
#[inline]
pub(crate) const fn quantize_power_cap_w(watts: u32) -> u32 {
    if watts == 0 {
        0
    } else {
        let half = POWER_CAP_BUCKET_W / 2;
        watts.saturating_add(half) / POWER_CAP_BUCKET_W * POWER_CAP_BUCKET_W
    }
}

/// Hardware and package identity keying one set of persisted DP-EP graph curves.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub(crate) struct DpEpDurationCacheKey {
    pub(crate) package_digest: String,
    pub(crate) world_size: usize,
    pub(crate) device_arch: String,
    pub(crate) power_cap_bucket_w: u32,
}

impl DpEpDurationCacheKey {
    pub(crate) fn new(
        package_digest: impl Into<String>,
        world_size: usize,
        device_arch: impl Into<String>,
        power_cap_w: u32,
    ) -> Self {
        Self {
            package_digest: package_digest.into(),
            world_size,
            device_arch: device_arch.into(),
            power_cap_bucket_w: quantize_power_cap_w(power_cap_w),
        }
    }

    fn is_valid(&self) -> bool {
        !self.package_digest.is_empty() && self.world_size > 0 && !self.device_arch.is_empty()
    }

    /// Deterministic 16-hex-char fingerprint for per-profile directory filenames.
    pub(crate) fn fingerprint_hex(&self) -> String {
        let canonical = serde_json::to_string(self).unwrap_or_default();
        sha256_hex(canonical.as_bytes())[..16].to_string()
    }
}

/// One persisted graph step-duration entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct CachedGraphDuration {
    pub(crate) graph: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) homog_ema_us: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) hetero_min_us: Option<u64>,
    /// Legacy combined observation timestamp retained for backwards compatibility
    /// with schema v1 cache files written before independent per-field timestamps.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) observed_at_secs: Option<u64>,
    /// Unix observation timestamp (seconds) for `homog_ema_us`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) homog_observed_at_secs: Option<u64>,
    /// Unix observation timestamp (seconds) for `hetero_min_us`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) hetero_observed_at_secs: Option<u64>,
}

impl CachedGraphDuration {
    fn is_valid(&self) -> bool {
        if self.graph.is_empty() {
            return false;
        }
        let homog_ok = self.homog_ema_us.is_none_or(|v| v > 0);
        let hetero_ok = self.hetero_min_us.is_none_or(|v| v > 0);
        homog_ok && hetero_ok && (self.homog_ema_us.is_some() || self.hetero_min_us.is_some())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct CachedProfile {
    key: DpEpDurationCacheKey,
    saved_at_secs: u64,
    entries: Vec<CachedGraphDuration>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct CachePayload {
    profiles: Vec<CachedProfile>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct CacheEnvelope {
    schema_version: u32,
    sha256: String,
    payload: String,
}

/// Non-fatal outcome reported by [`load_duration_cache`] (always fail-open).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CacheLoadOutcome {
    /// Loaded `seeded` valid graph entries into the tracker.
    Loaded { seeded: usize },
    /// Cache file did not exist (normal cold boot).
    Missing,
    /// Cache file was valid but contained no profile matching the requested key.
    NoMatchingProfile,
    /// Matching profile existed but exceeded TTL, had `now_secs == 0` / `saved_at_secs == 0`,
    /// or exhibited forward clock skew; left unseeded to trigger clean refresh.
    StaleRefresh,
    /// Cache file had an unsupported `schema_version`.
    SchemaMismatch { found: u32 },
    /// Cache file exceeded `MAX_CACHE_FILE_BYTES`, failed I/O, JSON decode, or
    /// SHA-256 verification.
    Corrupt,
}

/// Non-fatal outcome reported by [`save_duration_cache`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CacheSaveOutcome {
    /// Atomically persisted `entries` for the profile.
    Saved { entries: usize },
    /// Skipped saving because the key was invalid, tracker had no valid entries,
    /// or `now_secs == 0`.
    SkippedEmpty,
    /// Skipped saving because the serialized envelope exceeded `MAX_CACHE_FILE_BYTES`.
    Oversized { bytes: usize },
    /// Refused to overwrite an existing non-empty regular file that did not
    /// decode as a verified duration-cache envelope, or any non-regular path
    /// (directory, device node such as `/dev/null`, socket, FIFO); prevents
    /// data loss on a typo'd `--duration-cache-path`. Existing 0-byte regular
    /// files are adopted as an empty profile map rather than refused.
    RefusedUnrecognizedFile,
    /// Filesystem I/O failure during atomic write (caller may log and continue).
    IoError,
}

/// Current Unix timestamp in whole seconds (`0` if system clock precedes epoch).
pub(crate) fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    hex::encode(digest)
}

fn parse_verified_payload(bytes: &[u8]) -> Result<CachePayload, CacheLoadOutcome> {
    if bytes.len() > MAX_CACHE_FILE_BYTES {
        return Err(CacheLoadOutcome::Corrupt);
    }
    let envelope: CacheEnvelope =
        serde_json::from_slice(bytes).map_err(|_| CacheLoadOutcome::Corrupt)?;
    if envelope.schema_version != CACHE_SCHEMA_VERSION {
        return Err(CacheLoadOutcome::SchemaMismatch {
            found: envelope.schema_version,
        });
    }
    let expected = sha256_hex(envelope.payload.as_bytes());
    if !envelope.sha256.eq_ignore_ascii_case(&expected) {
        return Err(CacheLoadOutcome::Corrupt);
    }
    let payload: CachePayload =
        serde_json::from_str(&envelope.payload).map_err(|_| CacheLoadOutcome::Corrupt)?;
    Ok(payload)
}

fn encode_verified_envelope(payload: &CachePayload) -> Option<Vec<u8>> {
    let canonical_payload = serde_json::to_string(payload).ok()?;
    let sha256 = sha256_hex(canonical_payload.as_bytes());
    let envelope = CacheEnvelope {
        schema_version: CACHE_SCHEMA_VERSION,
        sha256,
        payload: canonical_payload,
    };
    serde_json::to_vec(&envelope).ok()
}

fn temp_sibling_path(path: &Path) -> PathBuf {
    let nonce = TMP_NONCE.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let mut name = path
        .file_name()
        .map(|n| n.to_os_string())
        .unwrap_or_else(|| std::ffi::OsString::from("dp_ep_durations.json"));
    name.push(format!(".tmp.{pid}.{nonce}"));
    path.with_file_name(name)
}

fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let tmp = temp_sibling_path(path);
    let write_res = (|| -> std::io::Result<()> {
        let mut file = File::create(&tmp)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    match fs::rename(&tmp, path) {
        Ok(()) => Ok(()),
        Err(rename_err) => {
            #[cfg(windows)]
            {
                if path.exists() {
                    let _ = fs::remove_file(path);
                    if fs::rename(&tmp, path).is_ok() {
                        return Ok(());
                    }
                }
            }
            let _ = fs::remove_file(&tmp);
            Err(rename_err)
        }
    }
}

/// Fail-open load of persisted step-duration curves matching `key` into `tracker`.
///
/// Existing in-process measurements in `tracker` are never overwritten.
pub(crate) fn load_duration_cache(
    path: &Path,
    key: &DpEpDurationCacheKey,
    now_secs: u64,
    ttl_secs: u64,
    tracker: &mut DpEpGraphDurationTracker,
) -> CacheLoadOutcome {
    if !key.is_valid() {
        return CacheLoadOutcome::NoMatchingProfile;
    }
    let meta = match fs::metadata(path) {
        Ok(m) => m,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return CacheLoadOutcome::Missing;
        }
        Err(_) => return CacheLoadOutcome::Corrupt,
    };
    if meta.len() as usize > MAX_CACHE_FILE_BYTES {
        return CacheLoadOutcome::Corrupt;
    }
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return CacheLoadOutcome::Missing;
        }
        Err(_) => return CacheLoadOutcome::Corrupt,
    };
    let payload = match parse_verified_payload(&bytes) {
        Ok(p) => p,
        Err(outcome) => return outcome,
    };
    let Some(profile) = payload.profiles.iter().find(|p| &p.key == key) else {
        return CacheLoadOutcome::NoMatchingProfile;
    };
    if !is_fresh_timestamp(profile.saved_at_secs, now_secs, ttl_secs) {
        return CacheLoadOutcome::StaleRefresh;
    }
    let valid_entries: Vec<CachedGraphDuration> = profile
        .entries
        .iter()
        .filter_map(|e| {
            if e.graph.is_empty() {
                return None;
            }
            let homog_ts = e
                .homog_observed_at_secs
                .or(e.observed_at_secs)
                .unwrap_or(profile.saved_at_secs);
            let (homog_ema_us, homog_observed_at_secs) = e
                .homog_ema_us
                .filter(|&v| v > 0 && is_fresh_timestamp(homog_ts, now_secs, ttl_secs))
                .map_or((None, None), |v| (Some(v), Some(homog_ts)));

            let hetero_ts = e
                .hetero_observed_at_secs
                .or(e.observed_at_secs)
                .unwrap_or(profile.saved_at_secs);
            let (hetero_min_us, hetero_observed_at_secs) = e
                .hetero_min_us
                .filter(|&v| v > 0 && is_fresh_timestamp(hetero_ts, now_secs, ttl_secs))
                .map_or((None, None), |v| (Some(v), Some(hetero_ts)));

            let observed_at_secs = match (homog_observed_at_secs, hetero_observed_at_secs) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (Some(a), None) | (None, Some(a)) => Some(a),
                (None, None) => None,
            };
            (homog_ema_us.is_some() || hetero_min_us.is_some()).then(|| CachedGraphDuration {
                graph: e.graph.clone(),
                homog_ema_us,
                hetero_min_us,
                observed_at_secs,
                homog_observed_at_secs,
                hetero_observed_at_secs,
            })
        })
        .take(MAX_ENTRIES_PER_PROFILE)
        .collect();
    if valid_entries.is_empty() && !profile.entries.is_empty() {
        return CacheLoadOutcome::StaleRefresh;
    }
    let seeded = tracker.import_cached_entries(&valid_entries, profile.saved_at_secs);
    CacheLoadOutcome::Loaded { seeded }
}

/// Atomically save `tracker`'s measured step curves under `key`, merging with
/// any other valid hardware profiles already stored in `path`.
///
/// Skips writing (`CacheSaveOutcome::SkippedEmpty`) if `tracker` has no live
/// in-process wave observations so an idle restart never extends an older
/// profile's TTL. Fails closed (`CacheSaveOutcome::RefusedUnrecognizedFile`)
/// for any **non-empty** regular file that does not decode as a verified
/// duration-cache envelope and for any non-regular file (directories,
/// `/dev/null`, sockets, FIFOs), preventing data loss on a typo'd
/// `--duration-cache-path`. Any existing 0-byte regular file (including a
/// pre-created placeholder or empty sentinel) is adopted as an empty profile
/// map and replaced. Callers must enforce single-writer ownership per path
/// (rank 0 only in a DP-EP world, and separate paths for concurrent
/// `ember serve` processes).
pub(crate) fn save_duration_cache(
    path: &Path,
    key: &DpEpDurationCacheKey,
    now_secs: u64,
    tracker: &DpEpGraphDurationTracker,
) -> CacheSaveOutcome {
    if !key.is_valid() || now_secs == 0 || !tracker.has_live_observations() {
        return CacheSaveOutcome::SkippedEmpty;
    }
    let mut entries = tracker.export_cached_entries(now_secs, DEFAULT_CACHE_TTL_SECS);
    entries.retain(CachedGraphDuration::is_valid);
    entries.truncate(MAX_ENTRIES_PER_PROFILE);
    if entries.is_empty() {
        return CacheSaveOutcome::SkippedEmpty;
    }

    // Preserve unrelated valid hardware profiles in the same cache file, and
    // fail closed without overwriting if an existing non-empty file at `path`
    // is not a recognized verified duration-cache envelope. An existing 0-byte
    // regular file (e.g. pre-created placeholder) is adopted as an empty map.
    let mut profiles: BTreeMap<DpEpDurationCacheKey, CachedProfile> = match fs::metadata(path) {
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => BTreeMap::new(),
        Err(_) => return CacheSaveOutcome::IoError,
        Ok(meta) => {
            if !meta.is_file() || meta.len() as usize > MAX_CACHE_FILE_BYTES {
                return CacheSaveOutcome::RefusedUnrecognizedFile;
            }
            match fs::read(path) {
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => BTreeMap::new(),
                Err(_) => return CacheSaveOutcome::IoError,
                Ok(bytes) if bytes.is_empty() => BTreeMap::new(),
                Ok(bytes) => match parse_verified_payload(&bytes) {
                    Ok(payload) => payload
                        .profiles
                        .into_iter()
                        .filter(|p| p.key.is_valid() && p.saved_at_secs > 0)
                        .map(|p| (p.key.clone(), p))
                        .collect(),
                    Err(_) => return CacheSaveOutcome::RefusedUnrecognizedFile,
                },
            }
        }
    };

    let saved_count = entries.len();
    profiles.insert(
        key.clone(),
        CachedProfile {
            key: key.clone(),
            saved_at_secs: now_secs,
            entries,
        },
    );

    // Keep the most recently saved profiles within MAX_PROFILES (always keeping `key`).
    let mut ordered: Vec<CachedProfile> = profiles.into_values().collect();
    ordered.sort_by(|a, b| {
        (b.key == *key)
            .cmp(&(a.key == *key))
            .then_with(|| b.saved_at_secs.cmp(&a.saved_at_secs))
            .then_with(|| a.key.cmp(&b.key))
    });
    ordered.truncate(MAX_PROFILES);
    ordered.sort_by(|a, b| a.key.cmp(&b.key));

    let mut payload = CachePayload { profiles: ordered };
    let mut encoded = match encode_verified_envelope(&payload) {
        Some(bytes) => bytes,
        None => return CacheSaveOutcome::IoError,
    };
    // If merged sibling profiles pushed the file over MAX_CACHE_FILE_BYTES, drop
    // oldest unrelated profiles first before refusing an oversized single profile.
    while encoded.len() > MAX_CACHE_FILE_BYTES && payload.profiles.len() > 1 {
        if let Some((drop_idx, _)) = payload
            .profiles
            .iter()
            .enumerate()
            .filter(|(_, p)| p.key != *key)
            .min_by_key(|(_, p)| p.saved_at_secs)
        {
            payload.profiles.remove(drop_idx);
            encoded = match encode_verified_envelope(&payload) {
                Some(bytes) => bytes,
                None => return CacheSaveOutcome::IoError,
            };
        } else {
            break;
        }
    }
    if encoded.len() > MAX_CACHE_FILE_BYTES {
        return CacheSaveOutcome::Oversized {
            bytes: encoded.len(),
        };
    }

    match write_atomic(path, &encoded) {
        Ok(()) => CacheSaveOutcome::Saved {
            entries: saved_count,
        },
        Err(_) => CacheSaveOutcome::IoError,
    }
}

/// Default per-profile DP-EP duration cache directory derived from the
/// payload-2 receipt cache path (`<receipt_dir>/dp-ep-durations/`).
///
/// Returns `None` when receipts are disabled (`--no-receipts` or `--paranoid`),
/// keeping persisted scheduler caches aligned with the receipt lifecycle. The
/// returned path carries a trailing directory separator so
/// [`resolve_cache_path`] always selects per-profile fingerprinted filenames
/// (`dp-ep-durations-<16-hex>.json`) even before the directory exists on disk.
pub(crate) fn default_cache_dir(receipt_cache: Option<&Path>) -> Option<PathBuf> {
    let parent = receipt_cache?.parent()?;
    let mut dir = if parent.as_os_str().is_empty() {
        std::ffi::OsString::from("dp-ep-durations")
    } else {
        parent.join("dp-ep-durations").into_os_string()
    };
    dir.push(std::path::MAIN_SEPARATOR_STR);
    Some(PathBuf::from(dir))
}

/// Reject empty or whitespace-only cache path values up front.
#[cfg(test)]
pub(crate) fn validate_configured_cache_path(path: &Path) -> anyhow::Result<()> {
    let raw = path.as_os_str();
    if raw.is_empty() || path.to_str().is_some_and(|s| s.trim().is_empty()) {
        anyhow::bail!("--duration-cache-path must not be empty");
    }
    Ok(())
}

/// Resolve a configured `--duration-cache-path` to the concrete cache file.
///
/// An existing directory, a path ending with a directory separator (`/` or
/// `MAIN_SEPARATOR`), or a path with no file component (e.g. `.`, `..`, `/`)
/// receives a per-key fingerprinted filename (`dp-ep-durations-<16-hex>.json`).
/// Any other path (including a not-yet-created path without a trailing
/// separator) is used directly as an explicit shared profile file (merging up
/// to `MAX_PROFILES` sibling profiles inside its verified envelope, and
/// refusing to overwrite unrecognized existing files).
pub(crate) fn resolve_cache_path(configured: &Path, key: &DpEpDurationCacheKey) -> PathBuf {
    let trailing_sep = configured
        .to_str()
        .is_some_and(|s| s.ends_with('/') || s.ends_with(std::path::MAIN_SEPARATOR));
    if configured.is_dir() || trailing_sep || configured.file_name().is_none() {
        configured.join(format!("dp-ep-durations-{}.json", key.fingerprint_hex()))
    } else {
        configured.to_path_buf()
    }
}

/// Outcome of probing GPU power-cap telemetry across the DP-EP world.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PowerCapProbe {
    /// Minimum enforced/default power limit (watts) observed across all world GPUs.
    Measured(u32),
    /// Power-cap telemetry is genuinely unavailable (empty/non-CUDA world,
    /// `nvidia-smi` absent on `PATH`, or all matched world GPUs explicitly
    /// reported `[Not Supported]` / `[N/A]`).
    Unavailable,
    /// Hardware probe failed (timeout, non-zero exit, spawn error other than
    /// `NotFound`, missing world GPU row, partial multi-GPU architecture
    /// metadata, or malformed output). Must not share cache bucket `0` with
    /// unrelated power configurations or genuinely unavailable hosts.
    Failed,
}

/// World-wide hardware identity captured by [`detect_world_power_cap_w`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct WorldHardwareProbe {
    pub(crate) power: PowerCapProbe,
    /// Populated for heterogeneous worlds where ranks do not share one identical
    /// GPU architecture (`"hetero:<sorted-per-rank-arches>"`, built from
    /// `nvidia-smi` `name` + `compute_cap`); `None` when homogeneous, single-GPU,
    /// or unavailable (including legacy 3-column fallback) so homogeneous worlds
    /// retain rank 0's exact CUDA `card_key`.
    pub(crate) world_device_arch: Option<String>,
}

impl WorldHardwareProbe {
    #[cfg(test)]
    pub(crate) const fn measured(watts: u32) -> Self {
        Self {
            power: PowerCapProbe::Measured(watts),
            world_device_arch: None,
        }
    }

    pub(crate) const fn unavailable() -> Self {
        Self {
            power: PowerCapProbe::Unavailable,
            world_device_arch: None,
        }
    }

    pub(crate) const fn failed() -> Self {
        Self {
            power: PowerCapProbe::Failed,
            world_device_arch: None,
        }
    }
}

/// Build a canonical world-wide device architecture key from per-rank GPU
/// architecture identifiers.
///
/// Returns `Some(arch)` unchanged when every rank shares one architecture, and
/// `Some("hetero:<sorted-arches>")` when ranks span distinct architectures (preserving
/// multiplicity so e.g. `1xA+3xB` and `2xA+2xB` stay isolated).
pub(crate) fn world_device_arch_key(arches: &[&str]) -> Option<String> {
    let mut cleaned: Vec<&str> = arches
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    if cleaned.len() != arches.len() || cleaned.is_empty() {
        return None;
    }
    let first = cleaned[0];
    if cleaned.iter().all(|&a| a == first) {
        return Some(first.to_string());
    }
    cleaned.sort_unstable();
    Some(format!("hetero:{}", cleaned.join("+")))
}

fn normalize_pci_bus_id(raw: &str) -> Option<(u32, u8, u8, u8)> {
    let trimmed = raw.trim();
    let mut parts = trimmed.split(':');
    let domain_str = parts.next()?;
    let bus_str = parts.next()?;
    let dev_fn_str = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    let (dev_str, fn_str) = dev_fn_str.split_once('.')?;
    let domain = u32::from_str_radix(domain_str, 16).ok()?;
    let bus = u8::from_str_radix(bus_str, 16).ok()?;
    let dev = u8::from_str_radix(dev_str, 16).ok()?;
    let func = u8::from_str_radix(fn_str, 16).ok()?;
    Some((domain, bus, dev, func))
}

fn parse_positive_watts(field: &str) -> Option<u32> {
    let val: f64 = field.trim().parse().ok()?;
    if !val.is_finite() || val <= 0.0 {
        return None;
    }
    let rounded = val.round();
    if rounded <= 0.0 || rounded > u32::MAX as f64 {
        return None;
    }
    Some(rounded as u32)
}

fn is_explicit_unsupported_field(field: &str) -> bool {
    let trimmed = field.trim();
    trimmed.eq_ignore_ascii_case("[N/A]")
        || trimmed.eq_ignore_ascii_case("N/A")
        || trimmed.eq_ignore_ascii_case("[Not Supported]")
}

fn format_nvidia_smi_arch(name: &str, compute_cap: &str) -> Option<String> {
    let name = name.trim();
    let cc = compute_cap.trim();
    if name.is_empty() || cc.is_empty() || is_explicit_unsupported_field(cc) {
        return None;
    }
    let (maj_s, min_s) = cc.split_once('.')?;
    let maj: u32 = maj_s.trim().parse().ok()?;
    let min: u32 = min_s.trim().parse().ok()?;
    Some(format!("{name} SM{maj}{min}"))
}

/// Parse `nvidia-smi --query-gpu=pci.bus_id,enforced.power.limit,power.limit[,compute_cap,name]
/// --format=csv,noheader,nounits` output across `world_bus_ids`, normalizing
/// 4-digit CUDA and 8-digit NVML PCI domains.
///
/// Every GPU in `world_bus_ids` must match a row in `csv`; missing GPUs,
/// partial telemetry failures, or malformed rows return [`PowerCapProbe::Failed`]
/// so failed probes never fall into bucket `0`. When `compute_cap` and `name`
/// columns are present and world GPUs span distinct architectures, populates
/// `world_device_arch` with the deterministic `"hetero:..."` multiset key.
pub(crate) fn parse_world_hardware_csv(csv: &str, world_bus_ids: &[String]) -> WorldHardwareProbe {
    if world_bus_ids.is_empty() {
        return WorldHardwareProbe::unavailable();
    }
    let target_ids: Vec<(u32, u8, u8, u8)> = world_bus_ids
        .iter()
        .filter_map(|id| normalize_pci_bus_id(id))
        .collect();
    if target_ids.len() != world_bus_ids.len() {
        return WorldHardwareProbe::failed();
    }

    #[derive(Clone)]
    struct ParsedGpuRow {
        watts: Option<u32>,
        unsupported: bool,
        arch: Option<String>,
    }

    let mut matched: Vec<Option<ParsedGpuRow>> = vec![None; target_ids.len()];
    for line in csv.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut cols = trimmed.splitn(5, ',');
        let Some(bus_col) = cols.next() else {
            continue;
        };
        let enforced_col = cols.next().unwrap_or("");
        let default_col = cols.next().unwrap_or("");
        let cc_col = cols.next();
        let name_col = cols.next();
        let Some(norm_bus) = normalize_pci_bus_id(bus_col) else {
            continue;
        };
        let watts =
            parse_positive_watts(enforced_col).or_else(|| parse_positive_watts(default_col));
        let unsupported = watts.is_none()
            && is_explicit_unsupported_field(enforced_col)
            && is_explicit_unsupported_field(default_col);
        let arch = match (name_col, cc_col) {
            (Some(name), Some(cc)) => format_nvidia_smi_arch(name, cc),
            _ => None,
        };
        for (idx, &target) in target_ids.iter().enumerate() {
            if target == norm_bus {
                matched[idx] = Some(ParsedGpuRow {
                    watts,
                    unsupported,
                    arch: arch.clone(),
                });
            }
        }
    }

    if matched.iter().any(Option::is_none) {
        return WorldHardwareProbe::failed();
    }

    let matched_len = matched.len();
    let mut min_watts: Option<u32> = None;
    let mut all_measured = true;
    let mut all_unsupported = true;
    let mut arches: Vec<String> = Vec::with_capacity(matched_len);
    let mut all_have_arch = true;

    for row in matched.into_iter().flatten() {
        if let Some(w) = row.watts {
            min_watts = Some(min_watts.map_or(w, |prev| prev.min(w)));
            all_unsupported = false;
        } else {
            all_measured = false;
            if !row.unsupported {
                all_unsupported = false;
            }
        }
        if let Some(arch) = row.arch {
            arches.push(arch);
        } else {
            all_have_arch = false;
        }
    }

    let power = if all_measured {
        match min_watts {
            Some(w) => PowerCapProbe::Measured(w),
            None => PowerCapProbe::Failed,
        }
    } else if all_unsupported {
        PowerCapProbe::Unavailable
    } else {
        PowerCapProbe::Failed
    };

    if power == PowerCapProbe::Failed {
        return WorldHardwareProbe::failed();
    }

    // Only emit a composite `hetero:...` key when every rank reports valid
    // architecture metadata; if one or more ranks omit `compute_cap`/`name`
    // (legacy 3-column fallback or partial `[N/A]`/`[Not Supported]` rows),
    // keep `world_device_arch: None` (falling back to rank 0's CUDA `card_key`)
    // so valid power-cap measurements still preserve warm starts.
    let world_device_arch = if all_have_arch && arches.len() > 1 {
        let refs: Vec<&str> = arches.iter().map(String::as_str).collect();
        let first = refs[0];
        if refs.iter().all(|&a| a == first) {
            // Homogeneous world: keep rank 0's exact CUDA `card_key` for key stability.
            None
        } else {
            world_device_arch_key(&refs)
        }
    } else {
        None
    };

    WorldHardwareProbe {
        power,
        world_device_arch,
    }
}

#[derive(Debug, PartialEq, Eq)]
enum CommandProbe {
    Ok(Vec<u8>),
    NotFound,
    NonZeroExit,
    Failed,
}

/// Spawns a bounded stdout reader thread that stops after [`MAX_PROBE_OUTPUT_BYTES`].
///
/// On timeout or non-zero exit the caller drops the receiver without joining
/// this thread, so it may remain blocked in `read_to_end` until every process
/// holding the pipe's write end exits. Because [`detect_world_power_cap_w`]
/// runs at most once per boot (at most two probes including the 3-column
/// fallback), this bounded detached-thread leak is intentional and keeps boot
/// latency strictly capped at [`NVIDIA_SMI_TIMEOUT`].
fn spawn_bounded_reader<R: Read + Send + 'static>(mut reader: R) -> mpsc::Receiver<Vec<u8>> {
    let (tx, rx) = mpsc::sync_channel(1);
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = reader
            .by_ref()
            .take(MAX_PROBE_OUTPUT_BYTES)
            .read_to_end(&mut buf);
        let _ = tx.send(buf);
    });
    rx
}

/// Run a short diagnostic command with a strict wall-clock timeout, draining
/// stdout concurrently on a bounded channel (and discarding stderr to null) so
/// neither full pipes nor a grandchild holding stdout open after the child
/// exits can hang boot.
fn run_command_with_timeout(program: &str, args: &[&str], timeout: Duration) -> CommandProbe {
    let mut child = match Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
    {
        Ok(child) => child,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return CommandProbe::NotFound;
        }
        Err(_) => return CommandProbe::Failed,
    };
    let stdout_rx = child.stdout.take().map(spawn_bounded_reader);

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                std::thread::sleep(Duration::from_millis(10).min(remaining));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
        }
    };

    let Some(status) = status else {
        return CommandProbe::Failed;
    };
    if !status.success() {
        return CommandProbe::NonZeroExit;
    }
    let Some(rx) = stdout_rx else {
        return CommandProbe::Ok(Vec::new());
    };
    let remaining = deadline.saturating_duration_since(Instant::now());
    match rx.recv_timeout(remaining) {
        Ok(stdout) => CommandProbe::Ok(stdout),
        Err(_) => CommandProbe::Failed,
    }
}

fn probe_world_hardware_with_fallback(
    program: &str,
    primary_args: &[&str],
    fallback_args: Option<&[&str]>,
    world_bus_ids: &[String],
    timeout: Duration,
) -> WorldHardwareProbe {
    if world_bus_ids.is_empty() {
        return WorldHardwareProbe::unavailable();
    }
    let deadline = Instant::now() + timeout;
    match run_command_with_timeout(program, primary_args, timeout) {
        CommandProbe::Ok(stdout_bytes) => {
            let stdout = String::from_utf8_lossy(&stdout_bytes);
            parse_world_hardware_csv(&stdout, world_bus_ids)
        }
        CommandProbe::NotFound => WorldHardwareProbe::unavailable(),
        CommandProbe::NonZeroExit => {
            let Some(fb_args) = fallback_args else {
                return WorldHardwareProbe::failed();
            };
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return WorldHardwareProbe::failed();
            }
            match run_command_with_timeout(program, fb_args, remaining) {
                CommandProbe::Ok(stdout_bytes) => {
                    let stdout = String::from_utf8_lossy(&stdout_bytes);
                    parse_world_hardware_csv(&stdout, world_bus_ids)
                }
                CommandProbe::NotFound => WorldHardwareProbe::unavailable(),
                CommandProbe::NonZeroExit | CommandProbe::Failed => WorldHardwareProbe::failed(),
            }
        }
        CommandProbe::Failed => WorldHardwareProbe::failed(),
    }
}

#[cfg(test)]
fn probe_world_hardware_with_command(
    program: &str,
    args: &[&str],
    world_bus_ids: &[String],
    timeout: Duration,
) -> WorldHardwareProbe {
    probe_world_hardware_with_fallback(program, args, None, world_bus_ids, timeout)
}

/// Primary 5-column `nvidia-smi` world query (PCI bus ID, enforced/configured
/// power limits, compute capability, and marketing name).
const NVIDIA_SMI_WORLD_QUERY_ARGS: &[&str] = &[
    "--query-gpu=pci.bus_id,enforced.power.limit,power.limit,compute_cap,name",
    "--format=csv,noheader,nounits",
];

/// Fallback 3-column `nvidia-smi` power-cap-only query for older drivers that
/// reject `compute_cap`.
const NVIDIA_SMI_POWER_ONLY_FALLBACK_ARGS: &[&str] = &[
    "--query-gpu=pci.bus_id,enforced.power.limit,power.limit",
    "--format=csv,noheader,nounits",
];

/// Best-effort world hardware probe for the world's CUDA device ordinals.
///
/// Resolves each ordinal's PCI bus ID via CUDA (so `CUDA_VISIBLE_DEVICES` and
/// `CUDA_DEVICE_ORDER=PCI_BUS_ID` map to the exact physical cards), then runs a
/// timeout-bounded `nvidia-smi` query for power cap and GPU architecture across
/// all world cards. If the 5-column query exits non-zero (e.g. older
/// `nvidia-smi` predating `compute_cap`), retries a 3-column power-cap-only
/// query within the same deadline. Never hangs or fails boot: returns
/// [`PowerCapProbe::Unavailable`] when no CUDA PCI bus IDs exist or
/// `nvidia-smi` is absent (`NotFound`), preserves [`PowerCapProbe::Measured`]
/// with `world_device_arch: None` when power caps are valid but architecture
/// metadata is omitted on any rank, and returns [`PowerCapProbe::Failed`] on
/// subprocess timeout, execution error, or incomplete/mixed power-cap world
/// rows so failed probes never share bucket `0`.
pub(crate) fn detect_world_power_cap_w(gpus: &[i32]) -> WorldHardwareProbe {
    if gpus.is_empty() {
        return WorldHardwareProbe::unavailable();
    }
    let bus_ids: Vec<String> = gpus
        .iter()
        .filter_map(|&dev| ember_cuda::Cuda::pci_bus_id(dev).ok())
        .collect();
    if bus_ids.is_empty() {
        return WorldHardwareProbe::unavailable();
    }
    if bus_ids.len() != gpus.len() {
        return WorldHardwareProbe::failed();
    }
    probe_world_hardware_with_fallback(
        "nvidia-smi",
        NVIDIA_SMI_WORLD_QUERY_ARGS,
        Some(NVIDIA_SMI_POWER_ONLY_FALLBACK_ARGS),
        &bus_ids,
        NVIDIA_SMI_TIMEOUT,
    )
}

/// Active rank-0 binding connecting a DP-EP `RankWorld` to its resolved on-disk
/// duration cache file and hardware key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DurationCacheBinding {
    pub(crate) path: PathBuf,
    pub(crate) key: DpEpDurationCacheKey,
}

/// Production boot-time hook called by `serve/run.rs` after installing the
/// package parallelism contract.
///
/// Strictly enforces single-writer/single-loader ownership on rank 0, disables
/// persistence under `--deterministic`, `--overlay`, or a failed hardware power
/// probe (never contaminating bucket `0`), and fails open on every disk, schema,
/// or TTL error.
#[allow(clippy::too_many_arguments)]
pub(crate) fn boot_dp_ep_duration_cache(
    configured_path: Option<&Path>,
    rank: Option<usize>,
    is_dp_ep: bool,
    deterministic: bool,
    has_overlay: bool,
    world: &RankWorld,
    manifest_raw: &[u8],
    device_arch: &str,
    probe: WorldHardwareProbe,
) -> Option<(DurationCacheBinding, CacheLoadOutcome)> {
    let configured = configured_path?;
    if !is_dp_ep || deterministic || has_overlay || rank.unwrap_or(0) != 0 {
        return None;
    }
    let power_cap_w = match probe.power {
        PowerCapProbe::Measured(w) => w,
        PowerCapProbe::Unavailable => 0,
        PowerCapProbe::Failed => {
            #[cfg(not(test))]
            eprintln!(
                "[  warn  ] DurationCache.  disabled for this boot: world GPU power-cap probe failed (refusing bucket 0)"
            );
            return None;
        }
    };
    let package_digest = crate::mtp_calibration::package_key(manifest_raw);
    let raw_arch = probe.world_device_arch.as_deref().unwrap_or(device_arch);
    let arch = if raw_arch.trim().is_empty() {
        "unknown"
    } else {
        raw_arch.trim()
    };
    let key = DpEpDurationCacheKey::new(package_digest, world.degree(), arch, power_cap_w);
    let path = resolve_cache_path(configured, &key);
    let outcome = world.load_dp_ep_graph_durations_cache(&path, &key, DEFAULT_CACHE_TTL_SECS);
    Some((DurationCacheBinding { path, key }, outcome))
}

/// Production clean-shutdown hook called by `serve/run.rs` on rank 0 exit.
///
/// Refuses to write when the CUDA context died or the world aborted, and relies
/// on `save_duration_cache` to skip writes on boots with zero live DP-EP
/// observations.
pub(crate) fn save_dp_ep_duration_cache_on_exit(
    binding: Option<&DurationCacheBinding>,
    world: &RankWorld,
    context_dead: bool,
) -> Option<CacheSaveOutcome> {
    let binding = binding?;
    if context_dead || world.abort_reason().is_some() {
        return None;
    }
    Some(world.save_dp_ep_graph_durations_cache(&binding.path, &binding.key))
}

impl super::DpEpGraphDurationTracker {
    /// Snapshot all non-expired graph duration entries in deterministic
    /// graph-name order for persistence by [`save_duration_cache`].
    ///
    /// Both `homog_ema_us` and `hetero_min_us` carry their own per-observation
    /// timestamps (stamped when observed, never re-dated at shutdown) and are
    /// independently pruned once past `ttl_secs` or forward clock skew.
    pub(crate) fn export_cached_entries(
        &self,
        now_secs: u64,
        ttl_secs: u64,
    ) -> Vec<CachedGraphDuration> {
        let mut names: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
        for k in self.homog_entries.keys() {
            names.insert(k.as_str());
        }
        for k in self.hetero_entries.keys() {
            names.insert(k.as_str());
        }
        names
            .into_iter()
            .filter_map(|graph| {
                let (homog_ema_us, homog_observed_at_secs) = self
                    .homog_entries
                    .get(graph)
                    .copied()
                    .filter(|&(v, ts)| {
                        v.is_finite() && v > 0.0 && is_fresh_timestamp(ts, now_secs, ttl_secs)
                    })
                    .map_or((None, None), |(v, ts)| {
                        (Some(v.round().max(1.0) as u64), Some(ts))
                    });
                let (hetero_min_us, hetero_observed_at_secs) = self
                    .hetero_entries
                    .get(graph)
                    .copied()
                    .filter(|&(v, ts)| v > 0 && is_fresh_timestamp(ts, now_secs, ttl_secs))
                    .map_or((None, None), |(v, ts)| (Some(v), Some(ts)));
                // Conservative combined timestamp for legacy v1 readers.
                let observed_at_secs = match (homog_observed_at_secs, hetero_observed_at_secs) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (Some(a), None) | (None, Some(a)) => Some(a),
                    (None, None) => None,
                };
                (homog_ema_us.is_some() || hetero_min_us.is_some()).then(|| CachedGraphDuration {
                    graph: graph.to_owned(),
                    homog_ema_us,
                    hetero_min_us,
                    observed_at_secs,
                    homog_observed_at_secs,
                    hetero_observed_at_secs,
                })
            })
            .collect()
    }

    /// Seed missing graph duration entries from a verified on-disk cache without
    /// overwriting any fresher live in-process measurement. Returns the count of
    /// graphs that gained at least one seeded timing.
    pub(crate) fn import_cached_entries(
        &mut self,
        entries: &[CachedGraphDuration],
        fallback_saved_at_secs: u64,
    ) -> usize {
        let mut seeded = 0usize;
        for entry in entries {
            if entry.graph.is_empty() {
                continue;
            }
            let mut updated = false;
            if let Some(homog) = entry.homog_ema_us.filter(|&v| v > 0) {
                if !self.homog_entries.contains_key(&entry.graph) {
                    let ts = entry
                        .homog_observed_at_secs
                        .or(entry.observed_at_secs)
                        .unwrap_or(fallback_saved_at_secs);
                    self.homog_entries
                        .insert(entry.graph.clone(), (homog as f64, ts));
                    updated = true;
                }
            }
            if let Some(hetero) = entry.hetero_min_us.filter(|&v| v > 0) {
                if !self.hetero_entries.contains_key(&entry.graph) {
                    let ts = entry
                        .hetero_observed_at_secs
                        .or(entry.observed_at_secs)
                        .unwrap_or(fallback_saved_at_secs);
                    self.hetero_entries
                        .insert(entry.graph.clone(), (hetero, ts));
                    updated = true;
                }
            }
            if updated {
                seeded += 1;
            }
        }
        seeded
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::*;
    use crate::mtp_serve::NamedSpecGraph;
    use crate::rank_group::{
        decide_dp_ep_step, DpEpPrefillCandidate, DpEpRankStepReport, DpEpStepKind,
    };

    fn unique_test_dir(tag: &str) -> PathBuf {
        let nonce = TMP_NONCE.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "ember-duration-cache-test-{}-{}-{tag}",
            std::process::id(),
            nonce
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create test temp dir");
        dir
    }

    #[test]
    fn round_trip_multi_profile_utf8_keys_and_live_measurement_precedence() {
        let dir = unique_test_dir("roundtrip");
        let path = dir.join("durations.json");

        // Include non-ASCII UTF-8, tabs, quotes, and newlines in key/graph fields
        // to confirm UTF-8-safe JSON encoding never corrupts or injects delimiters.
        let key_240w =
            DpEpDurationCacheKey::new("pkg-αβγ-\"v4.1\"\tline1\nline2", 4, "sm_120a", 242);
        assert_eq!(key_240w.power_cap_bucket_w, 250);
        let key_450w =
            DpEpDurationCacheKey::new("pkg-αβγ-\"v4.1\"\tline1\nline2", 4, "sm_120a", 450);
        assert_eq!(key_450w.power_cap_bucket_w, 450);

        let now = 1_700_000_000u64;
        let mut t1 = DpEpGraphDurationTracker::default();
        t1.record_at("terminal_prefill2048", 6_400, true, now);
        t1.record_at("terminal_prefill2048", 6_800, true, now); // EMA = 6500
        t1.record_at("packed-verify64x8-drafts7-tokens512", 4_100, false, now);
        t1.record_at("packed-verify64x8-drafts7-tokens512", 3_900, false, now); // min = 3900

        assert_eq!(
            save_duration_cache(&path, &key_240w, now, &t1),
            CacheSaveOutcome::Saved { entries: 2 }
        );

        // Save a second power-cap profile into the same cache file without clobbering 240W.
        let mut t2 = DpEpGraphDurationTracker::default();
        t2.record_at("terminal_prefill2048", 4_200, true, now + 10);
        assert_eq!(
            save_duration_cache(&path, &key_450w, now + 10, &t2),
            CacheSaveOutcome::Saved { entries: 1 }
        );

        // Reload 240W into a tracker that already has a fresher live measurement for
        // `terminal_prefill2048` — live measurement must be preserved, while missing
        // `packed-verify` graph is seeded from disk.
        let mut reloaded = DpEpGraphDurationTracker::default();
        reloaded.record_at("terminal_prefill2048", 5_123, true, now + 60);
        assert_eq!(
            load_duration_cache(
                &path,
                &key_240w,
                now + 60,
                DEFAULT_CACHE_TTL_SECS,
                &mut reloaded
            ),
            CacheLoadOutcome::Loaded { seeded: 1 }
        );
        assert_eq!(reloaded.duration_us("terminal_prefill2048"), Some(5_123));
        assert_eq!(
            reloaded.duration_us("packed-verify64x8-drafts7-tokens512"),
            Some(3_900)
        );

        // Reload 450W into an empty tracker and verify exact isolation from 240W.
        let mut reloaded_450 = DpEpGraphDurationTracker::default();
        assert_eq!(
            load_duration_cache(
                &path,
                &key_450w,
                now + 60,
                DEFAULT_CACHE_TTL_SECS,
                &mut reloaded_450
            ),
            CacheLoadOutcome::Loaded { seeded: 1 }
        );
        assert_eq!(
            reloaded_450.duration_us("terminal_prefill2048"),
            Some(4_200)
        );
        assert_eq!(
            reloaded_450.duration_us("packed-verify64x8-drafts7-tokens512"),
            None
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn fail_open_on_missing_mismatch_stale_now_zero_corrupt_schema_and_oversized() {
        let dir = unique_test_dir("failopen");
        let path = dir.join("durations.json");
        let key = DpEpDurationCacheKey::new("pkg-dsv41", 4, "sm_120a", 240);
        let other_key = DpEpDurationCacheKey::new("pkg-other", 8, "sm_120a", 240);
        let now = 1_700_000_000u64;

        let mut tracker = DpEpGraphDurationTracker::default();
        assert_eq!(
            load_duration_cache(&path, &key, now, DEFAULT_CACHE_TTL_SECS, &mut tracker),
            CacheLoadOutcome::Missing
        );

        let mut seeded_src = DpEpGraphDurationTracker::default();
        seeded_src.record_at("terminal_prefill2048", 6_500, true, now);
        assert_eq!(
            save_duration_cache(&path, &key, now, &seeded_src),
            CacheSaveOutcome::Saved { entries: 1 }
        );

        // Unmatched key -> NoMatchingProfile.
        assert_eq!(
            load_duration_cache(
                &path,
                &other_key,
                now + 5,
                DEFAULT_CACHE_TTL_SECS,
                &mut tracker
            ),
            CacheLoadOutcome::NoMatchingProfile
        );

        // `now_secs == 0` -> StaleRefresh (must never bypass TTL on unset clock!).
        assert_eq!(
            load_duration_cache(&path, &key, 0, DEFAULT_CACHE_TTL_SECS, &mut tracker),
            CacheLoadOutcome::StaleRefresh
        );

        // Expired TTL -> StaleRefresh.
        assert_eq!(
            load_duration_cache(
                &path,
                &key,
                now + DEFAULT_CACHE_TTL_SECS + 1,
                DEFAULT_CACHE_TTL_SECS,
                &mut tracker
            ),
            CacheLoadOutcome::StaleRefresh
        );

        // Large backward clock jump (saved_at far in the future) -> StaleRefresh.
        assert_eq!(
            load_duration_cache(
                &path,
                &key,
                now - MAX_FUTURE_SKEW_SECS - 10,
                DEFAULT_CACHE_TTL_SECS,
                &mut tracker
            ),
            CacheLoadOutcome::StaleRefresh
        );
        assert_eq!(tracker.duration_us("terminal_prefill2048"), None);

        // Single-bit checksum tamper -> Corrupt.
        let mut raw = fs::read_to_string(&path).expect("read saved cache");
        raw = raw.replace("6500", "6501");
        fs::write(&path, &raw).expect("tamper payload");
        assert_eq!(
            load_duration_cache(&path, &key, now + 5, DEFAULT_CACHE_TTL_SECS, &mut tracker),
            CacheLoadOutcome::Corrupt
        );

        // Schema version mismatch -> SchemaMismatch.
        let bad_schema = serde_json::to_vec(&CacheEnvelope {
            schema_version: CACHE_SCHEMA_VERSION + 99,
            sha256: sha256_hex(b"{}"),
            payload: "{}".to_string(),
        })
        .unwrap();
        fs::write(&path, &bad_schema).unwrap();
        assert_eq!(
            load_duration_cache(&path, &key, now + 5, DEFAULT_CACHE_TTL_SECS, &mut tracker),
            CacheLoadOutcome::SchemaMismatch {
                found: CACHE_SCHEMA_VERSION + 99
            }
        );

        // Oversized file -> Corrupt on load.
        fs::write(&path, vec![b' '; MAX_CACHE_FILE_BYTES + 1]).unwrap();
        assert_eq!(
            load_duration_cache(&path, &key, now + 5, DEFAULT_CACHE_TTL_SECS, &mut tracker),
            CacheLoadOutcome::Corrupt
        );

        // Save-time size cap: an oversized single profile is rejected cleanly without
        // writing an unreadable cache file.
        let mut huge = DpEpGraphDurationTracker::default();
        for i in 0..MAX_ENTRIES_PER_PROFILE {
            let name = format!("graph-{i:04}-{}", "x".repeat(300));
            huge.record_at(&name, 1_000 + i as u64, true, now);
        }
        let oversized_path = dir.join("oversized.json");
        assert!(matches!(
            save_duration_cache(&oversized_path, &key, now, &huge),
            CacheSaveOutcome::Oversized { bytes } if bytes > MAX_CACHE_FILE_BYTES
        ));
        assert!(!oversized_path.exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn persisted_cache_unlocks_wave1_hetero_split_prefill_floor_after_restart() {
        let dir = unique_test_dir("wave1-hetero-split");
        let path = dir.join("durations.json");
        let key = DpEpDurationCacheKey::new("pkg-dsv41-export1f", 4, "sm_120a", 240);
        let now = 1_700_000_000u64;

        // Prior serving process observed `terminal_prefill2048` taking 6,500 us and
        // persisted its tracker on shutdown.
        let mut prior = DpEpGraphDurationTracker::default();
        prior.record_at("terminal_prefill2048", 6_500, true, now);
        prior.record_at("packed-verify64x8-drafts7-tokens256", 2_400, true, now);
        prior.record_at("packed-verify64x8-drafts7-tokens512", 5_800, true, now);
        assert_eq!(
            save_duration_cache(&path, &key, now, &prior),
            CacheSaveOutcome::Saved { entries: 3 }
        );

        let verifiers: Arc<[NamedSpecGraph]> = Arc::from(vec![
            NamedSpecGraph {
                name: "packed-verify64x8-drafts7-tokens256".to_string(),
                graph: ember_core::mtp::SpecGraph {
                    batch: 64,
                    drafts: 7,
                    width: 8,
                    packed: 256,
                },
                device_prefix: true,
                draft_bindings: true,
                state_rows_per_request: 1,
                draft_cursor_lag: Some(0),
            },
            NamedSpecGraph {
                name: "packed-verify64x8-drafts7-tokens512".to_string(),
                graph: ember_core::mtp::SpecGraph {
                    batch: 64,
                    drafts: 7,
                    width: 8,
                    packed: 512,
                },
                device_prefix: true,
                draft_bindings: true,
                state_rows_per_request: 1,
                draft_cursor_lag: Some(0),
            },
        ]);

        let build_reports = |durations: Arc<Mutex<DpEpGraphDurationTracker>>| {
            let mut reports = Vec::with_capacity(4);
            // Rank 0 offers FullMainOnly terminal_prefill2048.
            reports.push(DpEpRankStepReport {
                generation: 1,
                continuous: true,
                ep_hetero_recv_tokens: 8192,
                prefill_candidates: vec![DpEpPrefillCandidate {
                    graph: "terminal_prefill2048".to_string(),
                    capacity: 2048,
                    tokens: 1800,
                    complete: true,
                    native: true,
                }],
                spec_lanes: 64,
                spec_graph: Some("packed-verify64x8-drafts7-tokens512".to_string()),
                spec_batch: 64,
                spec_width: 8,
                spec_packed: 512,
                split_tokens: 480,
                split_submitted_lanes: 64,
                split_first_draft_floor: 128,
                split_bounds_shape: Some((8, 64)),
                max_split_tokens: 512,
                hetero_split_verifiers: Some(Arc::clone(&verifiers)),
                spec_width_one_graph: Some("speculative64x1".to_string()),
                zero_live_full_main_graph: Some(Arc::from("speculative1x1")),
                prefill_waited: 2,
                dp_ep_graph_durations: Some(Arc::clone(&durations)),
                ..Default::default()
            });
            // Ranks 1..3 run decode and overlap via HeteroSplit.
            for _ in 1..4 {
                reports.push(DpEpRankStepReport {
                    generation: 1,
                    continuous: true,
                    ep_hetero_recv_tokens: 8192,
                    spec_lanes: 64,
                    spec_graph: Some("packed-verify64x8-drafts7-tokens512".to_string()),
                    spec_batch: 64,
                    spec_width: 8,
                    spec_packed: 512,
                    split_tokens: 480,
                    split_submitted_lanes: 64,
                    split_first_draft_floor: 128,
                    split_bounds_shape: Some((8, 64)),
                    max_split_tokens: 512,
                    hetero_split_verifiers: Some(Arc::clone(&verifiers)),
                    spec_width_one_graph: Some("speculative64x1".to_string()),
                    zero_live_full_main_graph: Some(Arc::from("speculative1x1")),
                    ..Default::default()
                });
            }
            reports
        };

        // Cold restart (no cache): Wave 1 has `prefill_floor_us == None` because
        // `terminal_prefill2048` has never been timed in this process.
        let cold_tracker = Arc::new(Mutex::new(DpEpGraphDurationTracker::default()));
        let cold_decision = decide_dp_ep_step(&build_reports(cold_tracker));
        assert_eq!(cold_decision.kind, DpEpStepKind::HeteroSplit);
        assert_eq!(
            cold_decision
                .hetero_split
                .as_deref()
                .expect("hetero_split plan")
                .prefill_floor_us,
            None
        );

        // Warm restart (loaded from persisted cache): Wave 1 immediately sees
        // `prefill_floor_us == Some(6_500)`, letting split-verify riders promote up to
        // `packed-verify64x8-drafts7-tokens512` (5,800 us <= 6,500 us) at zero extra wall time!
        let mut warm = DpEpGraphDurationTracker::default();
        assert_eq!(
            load_duration_cache(&path, &key, now + 30, DEFAULT_CACHE_TTL_SECS, &mut warm),
            CacheLoadOutcome::Loaded { seeded: 3 }
        );
        let warm_tracker = Arc::new(Mutex::new(warm));
        let warm_decision = decide_dp_ep_step(&build_reports(warm_tracker));
        assert_eq!(warm_decision.kind, DpEpStepKind::HeteroSplit);
        assert_eq!(
            warm_decision
                .hetero_split
                .as_deref()
                .expect("hetero_split plan")
                .prefill_floor_us,
            Some(6_500)
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rank_world_save_and_load_round_trip_persisted_graph_durations() {
        let dir = unique_test_dir("rank-world-roundtrip");
        let path = dir.join("world_durations.json");
        let key = DpEpDurationCacheKey::new("pkg-world-rt", 4, "sm_120a", 240);

        let world_a = crate::rank_group::RankWorld::with_gate_timeout(
            vec![0, 1, 2, 3],
            std::time::Duration::from_secs(5),
        )
        .expect("four-rank world A");
        world_a.record_dp_ep_graph_duration_us("terminal_prefill2048", 6_100, true);
        world_a.record_dp_ep_graph_duration_us("packed-verify64x8-drafts7-tokens512", 4_300, false);
        assert_eq!(
            world_a.save_dp_ep_graph_durations_cache(&path, &key),
            CacheSaveOutcome::Saved { entries: 2 }
        );

        let world_b = crate::rank_group::RankWorld::with_gate_timeout(
            vec![0, 1, 2, 3],
            std::time::Duration::from_secs(5),
        )
        .expect("four-rank world B");
        assert_eq!(
            world_b.dp_ep_graph_duration_us("terminal_prefill2048"),
            None
        );
        assert_eq!(
            world_b.load_dp_ep_graph_durations_cache(&path, &key, DEFAULT_CACHE_TTL_SECS),
            CacheLoadOutcome::Loaded { seeded: 2 }
        );
        assert_eq!(
            world_b.dp_ep_graph_duration_us("terminal_prefill2048"),
            Some(6_100)
        );
        assert_eq!(
            world_b.dp_ep_graph_duration_us("packed-verify64x8-drafts7-tokens512"),
            Some(4_300)
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn boot_and_shutdown_hooks_enforce_rank0_clean_exit_and_ttl_non_renewal() {
        let dir = unique_test_dir("boot-shutdown-hooks");
        let manifest_a = b"signed-manifest-export-1f";
        let manifest_b = b"signed-manifest-export-2";

        let world_boot1 = crate::rank_group::RankWorld::with_gate_timeout(
            vec![0, 1, 2, 3],
            std::time::Duration::from_secs(5),
        )
        .expect("four-rank world 1");

        // Non-rank-0, non-DP-EP, deterministic, and overlay boots never bind/load.
        assert!(boot_dp_ep_duration_cache(
            Some(&dir),
            Some(1),
            true,
            false,
            false,
            &world_boot1,
            manifest_a,
            "RTX PRO 6000 SM120",
            WorldHardwareProbe::measured(240),
        )
        .is_none());
        assert!(boot_dp_ep_duration_cache(
            Some(&dir),
            Some(0),
            false,
            false,
            false,
            &world_boot1,
            manifest_a,
            "RTX PRO 6000 SM120",
            WorldHardwareProbe::measured(240),
        )
        .is_none());
        assert!(boot_dp_ep_duration_cache(
            Some(&dir),
            Some(0),
            true,
            true,
            false,
            &world_boot1,
            manifest_a,
            "RTX PRO 6000 SM120",
            WorldHardwareProbe::measured(240),
        )
        .is_none());
        assert!(boot_dp_ep_duration_cache(
            Some(&dir),
            Some(0),
            true,
            false,
            true,
            &world_boot1,
            manifest_a,
            "RTX PRO 6000 SM120",
            WorldHardwareProbe::measured(240),
        )
        .is_none());

        // Cold rank-0 DP-EP boot resolves a per-key fingerprinted file in `dir`.
        let (binding1, load1) = boot_dp_ep_duration_cache(
            Some(&dir),
            Some(0),
            true,
            false,
            false,
            &world_boot1,
            manifest_a,
            "RTX PRO 6000 SM120",
            WorldHardwareProbe::measured(240),
        )
        .expect("rank 0 DP-EP boot binds cache");
        assert_eq!(load1, CacheLoadOutcome::Missing);
        assert_eq!(binding1.path.parent(), Some(dir.as_path()));
        assert!(binding1
            .path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with("dp-ep-durations-") && n.ends_with(".json")));

        // Idle clean shutdown (0 live observations) skips write completely.
        assert_eq!(
            save_dp_ep_duration_cache_on_exit(Some(&binding1), &world_boot1, false),
            Some(CacheSaveOutcome::SkippedEmpty)
        );
        assert!(!binding1.path.exists());

        // Live wave observations persist on clean shutdown, but refuse on dead context.
        world_boot1.record_dp_ep_graph_duration_us("terminal_prefill2048", 6_500, true);
        world_boot1.record_dp_ep_graph_duration_us(
            "packed-verify64x8-drafts7-tokens512",
            4_900,
            true,
        );
        assert_eq!(
            save_dp_ep_duration_cache_on_exit(Some(&binding1), &world_boot1, true),
            None
        );
        assert!(!binding1.path.exists());
        assert_eq!(
            save_dp_ep_duration_cache_on_exit(Some(&binding1), &world_boot1, false),
            Some(CacheSaveOutcome::Saved { entries: 2 })
        );
        assert!(binding1.path.exists());
        let saved_bytes_boot1 = fs::read(&binding1.path).expect("saved file bytes");

        // Warm restart loads both curves on rank 0; an idle clean shutdown must NOT
        // rewrite the file or bump `saved_at_secs`.
        let world_boot2 = crate::rank_group::RankWorld::with_gate_timeout(
            vec![0, 1, 2, 3],
            std::time::Duration::from_secs(5),
        )
        .expect("four-rank world 2");
        let (binding2, load2) = boot_dp_ep_duration_cache(
            Some(&dir),
            Some(0),
            true,
            false,
            false,
            &world_boot2,
            manifest_a,
            "RTX PRO 6000 SM120",
            WorldHardwareProbe::measured(240),
        )
        .expect("warm restart binds same path");
        assert_eq!(binding2, binding1);
        assert_eq!(load2, CacheLoadOutcome::Loaded { seeded: 2 });
        assert_eq!(
            world_boot2.dp_ep_graph_duration_us("terminal_prefill2048"),
            Some(6_500)
        );
        assert_eq!(
            save_dp_ep_duration_cache_on_exit(Some(&binding2), &world_boot2, false),
            Some(CacheSaveOutcome::SkippedEmpty)
        );
        assert_eq!(
            fs::read(&binding2.path).expect("file unchanged on idle restart"),
            saved_bytes_boot1
        );

        // Aborted world refuses to overwrite persisted curves even after live observations.
        world_boot2.record_dp_ep_graph_duration_us("terminal_prefill2048", 99_999, true);
        world_boot2.abort(2, "simulated CUDA launch failure");
        assert_eq!(
            save_dp_ep_duration_cache_on_exit(Some(&binding2), &world_boot2, false),
            None
        );
        assert_eq!(
            fs::read(&binding2.path).expect("file unchanged after abort"),
            saved_bytes_boot1
        );

        // Export 2 (`manifest_b`) resolves a distinct fingerprinted file and boots cold.
        let world_export2 = crate::rank_group::RankWorld::with_gate_timeout(
            vec![0, 1, 2, 3],
            std::time::Duration::from_secs(5),
        )
        .expect("export 2 world");
        let (binding_e2, load_e2) = boot_dp_ep_duration_cache(
            Some(&dir),
            Some(0),
            true,
            false,
            false,
            &world_export2,
            manifest_b,
            "RTX PRO 6000 SM120",
            WorldHardwareProbe::measured(240),
        )
        .expect("export 2 boot");
        assert_ne!(binding_e2.path, binding1.path);
        assert_eq!(load_e2, CacheLoadOutcome::Missing);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn partial_live_refresh_preserves_original_ttl_of_unobserved_seeded_entries() {
        let dir = unique_test_dir("per-entry-ttl");
        let path = dir.join("durations.json");
        let key = DpEpDurationCacheKey::new("pkg-ttl", 4, "RTX PRO 6000 SM120", 240);
        let t0 = 1_700_000_000u64;

        let mut boot1 = DpEpGraphDurationTracker::default();
        boot1.record_at("graph_a", 6_000, true, t0);
        boot1.record_at("graph_b", 3_000, true, t0);
        assert_eq!(
            save_duration_cache(&path, &key, t0, &boot1),
            CacheSaveOutcome::Saved { entries: 2 }
        );

        // Day 6: load both, observe only `graph_a` live, and save at t0 + 6 days.
        let t_day6 = t0 + 6 * 24 * 60 * 60;
        let mut boot2 = DpEpGraphDurationTracker::default();
        assert_eq!(
            load_duration_cache(&path, &key, t_day6, DEFAULT_CACHE_TTL_SECS, &mut boot2),
            CacheLoadOutcome::Loaded { seeded: 2 }
        );
        boot2.record_at("graph_a", 5_800, true, t_day6);
        assert_eq!(
            save_duration_cache(&path, &key, t_day6, &boot2),
            CacheSaveOutcome::Saved { entries: 2 }
        );

        // Day 8: `graph_a` (observed on Day 6, 2 days old) is fresh and loads;
        // `graph_b` (still from Day 0, 8 days old > 7-day TTL) is dropped rather
        // than silently renewed!
        let t_day8 = t0 + 8 * 24 * 60 * 60;
        let mut boot3 = DpEpGraphDurationTracker::default();
        assert_eq!(
            load_duration_cache(&path, &key, t_day8, DEFAULT_CACHE_TTL_SECS, &mut boot3),
            CacheLoadOutcome::Loaded { seeded: 1 }
        );
        assert!(boot3.duration_us("graph_a").is_some());
        assert_eq!(boot3.duration_us("graph_b"), None);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn long_uptime_and_independent_homog_hetero_ttls_never_renew_stale_observations() {
        let dir = unique_test_dir("independent-ttls");
        let path = dir.join("durations.json");
        let key = DpEpDurationCacheKey::new("pkg-indep-ttl", 4, "RTX PRO 6000 SM120", 240);
        let day = 24 * 60 * 60u64;
        let t0 = 1_700_000_000u64;

        // 1. Long-uptime server: wave 1 observes `graph_wave1` on Day 0, server stays
        //    up for 3 days, observes `graph_day3` on Day 3, and saves on Day 3.
        let mut long_lived = DpEpGraphDurationTracker::default();
        long_lived.record_at("graph_wave1", 6_100, true, t0);
        long_lived.record_at("graph_day3", 4_200, true, t0 + 3 * day);
        assert_eq!(
            save_duration_cache(&path, &key, t0 + 3 * day, &long_lived),
            CacheSaveOutcome::Saved { entries: 2 }
        );

        // On Day 8, `graph_wave1` is 8 days old (must expire despite Day 3 save!),
        // while `graph_day3` is 5 days old and still loads.
        let mut after_uptime = DpEpGraphDurationTracker::default();
        assert_eq!(
            load_duration_cache(
                &path,
                &key,
                t0 + 8 * day,
                DEFAULT_CACHE_TTL_SECS,
                &mut after_uptime
            ),
            CacheLoadOutcome::Loaded { seeded: 1 }
        );
        assert_eq!(after_uptime.duration_us("graph_wave1"), None);
        assert_eq!(after_uptime.duration_us("graph_day3"), Some(4_200));

        // 2. Independent homog vs hetero timestamps on the SAME graph:
        //    Day 0 seeds BOTH `homog_ema_us` (for `g_keep_hetero`) and `hetero_min_us`
        //    (for `g_keep_homog`). Day 6 records ONLY the opposite mode live on each
        //    graph, plus a slower hetero sample (`9_999 > 3_500`) that must NOT renew
        //    the older 3_500 minimum's timestamp.
        let path2 = dir.join("independent_modes.json");
        let mut day0 = DpEpGraphDurationTracker::default();
        day0.record_at("g_keep_homog", 3_500, false, t0);
        day0.record_at("g_keep_hetero", 7_000, true, t0);
        assert_eq!(
            save_duration_cache(&path2, &key, t0, &day0),
            CacheSaveOutcome::Saved { entries: 2 }
        );

        let mut day6 = DpEpGraphDurationTracker::default();
        assert_eq!(
            load_duration_cache(
                &path2,
                &key,
                t0 + 6 * day,
                DEFAULT_CACHE_TTL_SECS,
                &mut day6
            ),
            CacheLoadOutcome::Loaded { seeded: 2 }
        );
        // Live homog on `g_keep_homog` must NOT renew its Day-0 `hetero_min_us`;
        // slower live hetero (`9_999 > 3_500`) must also NOT renew its Day-0 `3_500`.
        day6.record_at("g_keep_homog", 5_200, true, t0 + 6 * day);
        day6.record_at("g_keep_homog", 9_999, false, t0 + 6 * day);
        // Live hetero on `g_keep_hetero` must NOT renew its Day-0 `homog_ema_us`.
        day6.record_at("g_keep_hetero", 4_100, false, t0 + 6 * day);
        assert_eq!(
            save_duration_cache(&path2, &key, t0 + 6 * day, &day6),
            CacheSaveOutcome::Saved { entries: 2 }
        );

        // On Day 8:
        // - `g_keep_homog`: Day-6 homog survives (5_200), Day-0 hetero expires!
        // - `g_keep_hetero`: Day-0 homog expires (7_000 dropped!), Day-6 hetero survives (4_100)!
        let mut day8 = DpEpGraphDurationTracker::default();
        assert_eq!(
            load_duration_cache(
                &path2,
                &key,
                t0 + 8 * day,
                DEFAULT_CACHE_TTL_SECS,
                &mut day8
            ),
            CacheLoadOutcome::Loaded { seeded: 2 }
        );
        assert_eq!(day8.duration_us("g_keep_homog"), Some(5_200));
        assert_eq!(day8.duration_us("g_keep_hetero"), Some(4_100));
        let exported = day8.export_cached_entries(t0 + 8 * day, DEFAULT_CACHE_TTL_SECS);
        let kept_homog = exported.iter().find(|e| e.graph == "g_keep_homog").unwrap();
        assert_eq!(kept_homog.homog_ema_us, Some(5_200));
        assert_eq!(kept_homog.hetero_min_us, None);
        let kept_hetero = exported
            .iter()
            .find(|e| e.graph == "g_keep_hetero")
            .unwrap();
        assert_eq!(kept_hetero.homog_ema_us, None);
        assert_eq!(kept_hetero.hetero_min_us, Some(4_100));

        // 3. Backwards-compatible load of a legacy v1 file that carries only
        //    `observed_at_secs` (no per-field `homog_observed_at_secs`/`hetero_observed_at_secs`).
        let legacy_path = dir.join("legacy_v1.json");
        let legacy_payload = CachePayload {
            profiles: vec![CachedProfile {
                key: key.clone(),
                saved_at_secs: t0 + 6 * day,
                entries: vec![CachedGraphDuration {
                    graph: "legacy_graph".to_string(),
                    homog_ema_us: Some(6_300),
                    hetero_min_us: Some(5_900),
                    observed_at_secs: Some(t0),
                    homog_observed_at_secs: None,
                    hetero_observed_at_secs: None,
                }],
            }],
        };
        let bytes = encode_verified_envelope(&legacy_payload).expect("encode legacy v1");
        fs::write(&legacy_path, bytes).expect("write legacy v1");
        let mut legacy_fresh = DpEpGraphDurationTracker::default();
        assert_eq!(
            load_duration_cache(
                &legacy_path,
                &key,
                t0 + 6 * day,
                DEFAULT_CACHE_TTL_SECS,
                &mut legacy_fresh
            ),
            CacheLoadOutcome::Loaded { seeded: 1 }
        );
        assert_eq!(legacy_fresh.duration_us("legacy_graph"), Some(6_300));
        let mut legacy_expired = DpEpGraphDurationTracker::default();
        assert_eq!(
            load_duration_cache(
                &legacy_path,
                &key,
                t0 + 8 * day,
                DEFAULT_CACHE_TTL_SECS,
                &mut legacy_expired
            ),
            CacheLoadOutcome::StaleRefresh
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolve_cache_path_and_save_honor_dir_trailing_sep_and_file_contracts() {
        let dir = unique_test_dir("resolve-path-contract");
        let key = DpEpDurationCacheKey::new("pkg-path", 4, "RTX PRO 6000 SM120", 240);
        let expected_name = format!("dp-ep-durations-{}.json", key.fingerprint_hex());

        // 1. Existing directory (no trailing slash) -> per-key fingerprinted file inside it.
        let resolved_existing = resolve_cache_path(&dir, &key);
        assert_eq!(resolved_existing, dir.join(&expected_name));

        // 2. Non-existent directory WITH trailing separator -> per-key fingerprinted file
        //    and `save_duration_cache` creates the parent directory automatically.
        let nested_dir_str = format!("{}/nested-cache/", dir.display());
        let resolved_trailing = resolve_cache_path(Path::new(&nested_dir_str), &key);
        assert_eq!(
            resolved_trailing,
            dir.join("nested-cache").join(&expected_name)
        );
        let now = 1_700_000_000u64;
        let mut tracker = DpEpGraphDurationTracker::default();
        tracker.record_at("terminal_prefill2048", 6_200, true, now);
        assert_eq!(
            save_duration_cache(&resolved_trailing, &key, now, &tracker),
            CacheSaveOutcome::Saved { entries: 1 }
        );
        assert!(resolved_trailing.is_file());

        // 3. Explicit file paths (both `.json` and not-yet-existing extensionless paths
        //    without a trailing separator) stay file paths directly.
        let explicit_json = dir.join("shared.json");
        assert_eq!(resolve_cache_path(&explicit_json, &key), explicit_json);
        let explicit_noext = dir.join("not-yet-created-file");
        assert_eq!(resolve_cache_path(&explicit_noext, &key), explicit_noext);

        // 4. Relative directory tokens `.` and `..` resolve as directories.
        assert_eq!(
            resolve_cache_path(Path::new("."), &key),
            Path::new(".").join(&expected_name)
        );
        assert_eq!(
            resolve_cache_path(Path::new(".."), &key),
            Path::new("..").join(&expected_name)
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn save_fails_closed_without_clobbering_unrecognized_or_corrupt_existing_files() {
        let dir = unique_test_dir("fail-closed-save");
        let key = DpEpDurationCacheKey::new("pkg-safe-save", 4, "sm_120a", 240);
        let now = 1_700_000_000u64;
        let mut tracker = DpEpGraphDurationTracker::default();
        tracker.record_at("terminal_prefill2048", 6_400, true, now);

        // 1. Unrelated existing text file (e.g. typo'd --duration-cache-path).
        let unrelated = dir.join("important_notes.txt");
        let original = b"do not clobber this user file\n";
        fs::write(&unrelated, original).expect("write unrelated file");
        assert_eq!(
            save_duration_cache(&unrelated, &key, now, &tracker),
            CacheSaveOutcome::RefusedUnrecognizedFile
        );
        assert_eq!(fs::read(&unrelated).expect("read back"), original);

        // 2. Existing tampered/corrupt cache envelope.
        let corrupt = dir.join("corrupt_cache.json");
        let corrupt_bytes = b"{\"schema_version\":1,\"sha256\":\"deadbeef\",\"payload\":\"{}\"}";
        fs::write(&corrupt, corrupt_bytes).expect("write corrupt envelope");
        assert_eq!(
            save_duration_cache(&corrupt, &key, now, &tracker),
            CacheSaveOutcome::RefusedUnrecognizedFile
        );
        assert_eq!(fs::read(&corrupt).expect("read back"), corrupt_bytes);

        // 3. Existing future-schema cache envelope.
        let future = dir.join("future_schema.json");
        let future_bytes = serde_json::to_vec(&CacheEnvelope {
            schema_version: CACHE_SCHEMA_VERSION + 1,
            sha256: sha256_hex(b"{\"profiles\":[]}"),
            payload: "{\"profiles\":[]}".to_string(),
        })
        .unwrap();
        fs::write(&future, &future_bytes).expect("write future envelope");
        assert_eq!(
            save_duration_cache(&future, &key, now, &tracker),
            CacheSaveOutcome::RefusedUnrecognizedFile
        );
        assert_eq!(fs::read(&future).expect("read back"), future_bytes);

        // 4. Existing directory passed directly to save_duration_cache.
        let existing_dir = dir.join("subdir");
        fs::create_dir_all(&existing_dir).expect("create subdir");
        assert_eq!(
            save_duration_cache(&existing_dir, &key, now, &tracker),
            CacheSaveOutcome::RefusedUnrecognizedFile
        );
        assert!(existing_dir.is_dir());

        // 5. Existing 0-byte regular file (e.g. pre-created placeholder) is
        //    cleanly adopted as an empty profile map rather than refused.
        let empty_file = dir.join("empty_placeholder.json");
        fs::write(&empty_file, b"").expect("create 0-byte file");
        assert_eq!(
            save_duration_cache(&empty_file, &key, now, &tracker),
            CacheSaveOutcome::Saved { entries: 1 }
        );

        // 6. Non-regular character device (`/dev/null`) remains refused even
        //    though it reports 0 bytes.
        #[cfg(unix)]
        assert_eq!(
            save_duration_cache(Path::new("/dev/null"), &key, now, &tracker),
            CacheSaveOutcome::RefusedUnrecognizedFile
        );
        let mut adopted = DpEpGraphDurationTracker::default();
        assert_eq!(
            load_duration_cache(
                &empty_file,
                &key,
                now + 1,
                DEFAULT_CACHE_TTL_SECS,
                &mut adopted
            ),
            CacheLoadOutcome::Loaded { seeded: 1 }
        );
        assert_eq!(adopted.duration_us("terminal_prefill2048"), Some(6_400));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pci_bus_power_cap_parser_normalizes_domains_picks_world_minimum_and_detects_hetero_arch() {
        let csv = "\
00000000:01:00.0, 240.00, 300.00, 12.0, NVIDIA RTX PRO 6000\n\
00000000:41:00.0, [N/A], 250.40, 12.0, NVIDIA RTX PRO 6000\n\
00000000:81:00.0, 450.00, 600.00, 8.9, NVIDIA RTX 4090\n\
00000000:C1:00.0, [Not Supported], [Not Supported], 12.0, NVIDIA RTX PRO 6000\n";

        // Homogeneous world: minimum power cap is measured and `world_device_arch`
        // stays `None` so homogeneous boots preserve rank 0's exact CUDA `card_key`.
        assert_eq!(
            parse_world_hardware_csv(
                csv,
                &["0000:01:00.0".to_string(), "0000:41:00.0".to_string()]
            ),
            WorldHardwareProbe {
                power: PowerCapProbe::Measured(240),
                world_device_arch: None,
            }
        );
        assert_eq!(
            parse_world_hardware_csv(csv, &["0000:41:00.0".to_string()]),
            WorldHardwareProbe {
                power: PowerCapProbe::Measured(250),
                world_device_arch: None,
            }
        );
        assert_eq!(
            parse_world_hardware_csv(csv, &["0000:81:00.0".to_string()]),
            WorldHardwareProbe {
                power: PowerCapProbe::Measured(450),
                world_device_arch: None,
            }
        );

        // Heterogeneous GPU world: composite multiset `world_device_arch` isolates
        // mixed GPU ranks from rank-0-only homogeneous keys.
        assert_eq!(
            parse_world_hardware_csv(
                csv,
                &["0000:01:00.0".to_string(), "0000:81:00.0".to_string()]
            ),
            WorldHardwareProbe {
                power: PowerCapProbe::Measured(240),
                world_device_arch: Some(
                    "hetero:NVIDIA RTX 4090 SM89+NVIDIA RTX PRO 6000 SM120".to_string()
                ),
            }
        );

        // Explicitly unsupported telemetry -> Unavailable (distinct from Failed).
        assert_eq!(
            parse_world_hardware_csv(csv, &["0000:c1:00.0".to_string()]),
            WorldHardwareProbe {
                power: PowerCapProbe::Unavailable,
                world_device_arch: None,
            }
        );

        // Legacy 3-column CSV (no compute_cap/name columns): power cap measured
        // and `world_device_arch` stays `None` (retaining rank 0's CUDA card_key).
        let legacy_3col_csv = "\
00000000:01:00.0, 240.00, 300.00\n\
00000000:41:00.0, 260.00, 300.00\n";
        assert_eq!(
            parse_world_hardware_csv(
                legacy_3col_csv,
                &["0000:01:00.0".to_string(), "0000:41:00.0".to_string()]
            ),
            WorldHardwareProbe {
                power: PowerCapProbe::Measured(240),
                world_device_arch: None,
            }
        );

        // Partial arch metadata across a multi-GPU world preserves the valid
        // `Measured` power cap and falls back to `world_device_arch: None`
        // (rank 0's CUDA `card_key`, matching the 3-column fallback) rather
        // than discarding the entire duration cache for that boot.
        let partial_arch_csv = "\
00000000:01:00.0, 240.00, 300.00, 12.0, NVIDIA RTX PRO 6000\n\
00000000:41:00.0, 260.00, 300.00, [N/A], NVIDIA RTX 4090\n";
        assert_eq!(
            parse_world_hardware_csv(
                partial_arch_csv,
                &["0000:01:00.0".to_string(), "0000:41:00.0".to_string()]
            ),
            WorldHardwareProbe {
                power: PowerCapProbe::Measured(240),
                world_device_arch: None,
            }
        );
        let partial_unsupported_arch_csv = "\
00000000:01:00.0, 250.00, 300.00, [Not Supported], NVIDIA RTX PRO 6000\n\
00000000:41:00.0, 240.00, 300.00, 12.0, NVIDIA RTX PRO 6000\n";
        assert_eq!(
            parse_world_hardware_csv(
                partial_unsupported_arch_csv,
                &["0000:01:00.0".to_string(), "0000:41:00.0".to_string()]
            ),
            WorldHardwareProbe {
                power: PowerCapProbe::Measured(240),
                world_device_arch: None,
            }
        );

        // Missing world GPU row, empty CSV, or mixed measured/unsupported -> Failed.
        assert_eq!(
            parse_world_hardware_csv("", &["0000:01:00.0".to_string()]),
            WorldHardwareProbe::failed()
        );
        assert_eq!(
            parse_world_hardware_csv(
                csv,
                &["0000:01:00.0".to_string(), "0000:ff:00.0".to_string()]
            ),
            WorldHardwareProbe::failed()
        );
        assert_eq!(
            parse_world_hardware_csv(
                csv,
                &["0000:01:00.0".to_string(), "0000:c1:00.0".to_string()]
            ),
            WorldHardwareProbe::failed()
        );

        // Direct `world_device_arch_key` checks (homogeneous, heterogeneous, multiplicity).
        assert_eq!(
            world_device_arch_key(&["RTX PRO 6000 SM120", "RTX PRO 6000 SM120"]),
            Some("RTX PRO 6000 SM120".to_string())
        );
        let mix_1_3 = world_device_arch_key(&["B SM120", "A SM89", "B SM120", "B SM120"]);
        let mix_2_2 = world_device_arch_key(&["A SM89", "B SM120", "A SM89", "B SM120"]);
        assert_eq!(
            mix_1_3.as_deref(),
            Some("hetero:A SM89+B SM120+B SM120+B SM120")
        );
        assert_eq!(
            mix_2_2.as_deref(),
            Some("hetero:A SM89+A SM89+B SM120+B SM120")
        );
        assert_ne!(mix_1_3, mix_2_2);
        assert_eq!(world_device_arch_key(&[]), None);
        assert_eq!(world_device_arch_key(&["A SM89", "  "]), None);

        assert!(validate_configured_cache_path(Path::new("")).is_err());
        assert!(validate_configured_cache_path(Path::new("   ")).is_err());
        assert!(validate_configured_cache_path(Path::new("/tmp/dur.json")).is_ok());
    }

    #[cfg(unix)]
    #[test]
    fn hardware_probe_subprocess_enforces_timeout_and_isolates_failed_from_bucket_zero() {
        let dir = unique_test_dir("probe-subprocess");
        let bus_ids = vec!["0000:01:00.0".to_string(), "0000:41:00.0".to_string()];

        // 1. Successful subprocess probe routing the exact production
        //    `NVIDIA_SMI_WORLD_QUERY_ARGS` const through an executable mock
        //    `nvidia-smi` script (so any query-string typo fails this test).
        use std::os::unix::fs::PermissionsExt;
        let write_exec_script = |name: &str, body: &str| -> String {
            let script_path = dir.join(name);
            fs::write(&script_path, body).expect("write mock nvidia-smi script");
            let mut perms = fs::metadata(&script_path)
                .expect("stat mock script")
                .permissions();
            perms.set_mode(0o755);
            fs::set_permissions(&script_path, perms).expect("chmod mock script");
            script_path.to_string_lossy().into_owned()
        };
        let mock_primary_smi = write_exec_script(
            "mock-nvidia-smi-primary.sh",
            "#!/bin/sh\n\
             if [ \"$#\" -eq 2 ] && \
                [ \"$1\" = \"--query-gpu=pci.bus_id,enforced.power.limit,power.limit,compute_cap,name\" ] && \
                [ \"$2\" = \"--format=csv,noheader,nounits\" ]; then\n\
                 printf '00000000:01:00.0, 240.00, 300.00, 12.0, CardA\\n00000000:41:00.0, 300.00, 350.00, 8.9, CardB\\n'\n\
                 exit 0\n\
             fi\n\
             exit 99\n",
        );
        let ok_probe = probe_world_hardware_with_fallback(
            &mock_primary_smi,
            NVIDIA_SMI_WORLD_QUERY_ARGS,
            Some(NVIDIA_SMI_POWER_ONLY_FALLBACK_ARGS),
            &bus_ids,
            Duration::from_secs(2),
        );
        assert_eq!(
            ok_probe,
            WorldHardwareProbe {
                power: PowerCapProbe::Measured(240),
                world_device_arch: Some("hetero:CardA SM120+CardB SM89".to_string()),
            }
        );

        // 2. Non-zero exit -> PowerCapProbe::Failed.
        assert_eq!(
            probe_world_hardware_with_command(
                "/bin/sh",
                &["-c", "exit 7"],
                &bus_ids,
                Duration::from_secs(2),
            ),
            WorldHardwareProbe::failed()
        );

        // 3. Missing executable (`NotFound`, e.g. container without `nvidia-smi`) ->
        //    PowerCapProbe::Unavailable (allows bucket 0 keyed by CUDA `device_arch`).
        assert_eq!(
            probe_world_hardware_with_command(
                "/nonexistent/nvidia-smi-missing-binary",
                &[],
                &bus_ids,
                Duration::from_secs(2),
            ),
            WorldHardwareProbe::unavailable()
        );

        // 3b. Primary 5-column production query exits non-zero (e.g. older
        //     `nvidia-smi` predating `compute_cap`), fallback 3-column
        //     production query (`NVIDIA_SMI_POWER_ONLY_FALLBACK_ARGS`) succeeds
        //     -> Measured power cap. Any typo in either const exits 99 and fails.
        let mock_legacy_smi = write_exec_script(
            "mock-nvidia-smi-legacy.sh",
            "#!/bin/sh\n\
             if [ \"$#\" -eq 2 ] && \
                [ \"$1\" = \"--query-gpu=pci.bus_id,enforced.power.limit,power.limit,compute_cap,name\" ] && \
                [ \"$2\" = \"--format=csv,noheader,nounits\" ]; then\n\
                 exit 2\n\
             fi\n\
             if [ \"$#\" -eq 2 ] && \
                [ \"$1\" = \"--query-gpu=pci.bus_id,enforced.power.limit,power.limit\" ] && \
                [ \"$2\" = \"--format=csv,noheader,nounits\" ]; then\n\
                 printf '00000000:01:00.0, 240.00, 300.00\\n00000000:41:00.0, 280.00, 350.00\\n'\n\
                 exit 0\n\
             fi\n\
             exit 99\n",
        );
        let fallback_probe = probe_world_hardware_with_fallback(
            &mock_legacy_smi,
            NVIDIA_SMI_WORLD_QUERY_ARGS,
            Some(NVIDIA_SMI_POWER_ONLY_FALLBACK_ARGS),
            &bus_ids,
            Duration::from_secs(2),
        );
        assert_eq!(
            fallback_probe,
            WorldHardwareProbe {
                power: PowerCapProbe::Measured(240),
                world_device_arch: None,
            }
        );

        // 4. Hanging subprocess -> killed and reaped promptly on timeout -> Failed.
        let started = Instant::now();
        let timed_out = probe_world_hardware_with_command(
            "/bin/sh",
            &["-c", "exec sleep 10"],
            &bus_ids,
            Duration::from_millis(80),
        );
        let elapsed = started.elapsed();
        assert_eq!(timed_out, WorldHardwareProbe::failed());
        assert!(
            elapsed >= Duration::from_millis(80) && elapsed < Duration::from_secs(2),
            "hanging hardware probe must time out at ~80ms (not exit vacuously or hang), took {elapsed:?}"
        );

        // 4b. Child exits 0 immediately while a background grandchild still holds
        //     stdout open -> bounded reader channel times out promptly instead of
        //     blocking boot until the grandchild exits. Gate the grandchild on a
        //     test-owned FIFO with a RAII release guard so closing the gate wakes
        //     and terminates both the grandchild and the detached reader thread
        //     deterministically without a PID file or `kill` signal race.
        struct FifoGate(Option<fs::File>);
        impl FifoGate {
            fn release(&mut self) {
                if let Some(mut f) = self.0.take() {
                    let _ = std::io::Write::write_all(&mut f, b"release\n");
                }
            }
        }
        impl Drop for FifoGate {
            fn drop(&mut self) {
                self.release();
            }
        }
        let gate_fifo = dir.join("grandchild-gate.fifo");
        let mkfifo_status = Command::new("mkfifo")
            .arg(&gate_fifo)
            .status()
            .expect("mkfifo should succeed on unix test tmpdir");
        assert!(mkfifo_status.success(), "mkfifo failed: {mkfifo_status}");
        let gate_file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&gate_fifo)
            .expect("open FIFO O_RDWR without blocking");
        let mut gate = FifoGate(Some(gate_file));
        let gate_fifo_str = gate_fifo.to_string_lossy().into_owned();
        let started_gc = Instant::now();
        let grandchild_pipe = probe_world_hardware_with_command(
            "/bin/sh",
            &[
                "-c",
                "exec 3<\"$1\"; (read _ <&3) & exit 0",
                "_",
                &gate_fifo_str,
            ],
            &bus_ids,
            Duration::from_millis(80),
        );
        let elapsed_gc = started_gc.elapsed();
        gate.release();
        assert_eq!(grandchild_pipe, WorldHardwareProbe::failed());
        assert!(
            elapsed_gc >= Duration::from_millis(80) && elapsed_gc < Duration::from_secs(2),
            "grandchild holding stdout open must abort at timeout rather than hang, took {elapsed_gc:?}"
        );

        // 5. `boot_dp_ep_duration_cache` refuses to bind/load/save bucket 0 on Failed,
        //    binds bucket 0 on explicit Unavailable, and uses heterogeneous `world_device_arch`
        //    when the world spans distinct GPU architectures.
        let world = crate::rank_group::RankWorld::with_gate_timeout(
            vec![0, 1],
            std::time::Duration::from_secs(5),
        )
        .expect("two-rank world");
        let manifest = b"signed-manifest-probe";

        // Seed bucket 0 via an explicit `Unavailable` boot.
        let (unavail_binding, load0) = boot_dp_ep_duration_cache(
            Some(&dir),
            Some(0),
            true,
            false,
            false,
            &world,
            manifest,
            "CardA SM120",
            WorldHardwareProbe::unavailable(),
        )
        .expect("unavailable binds bucket 0");
        assert_eq!(load0, CacheLoadOutcome::Missing);
        assert_eq!(unavail_binding.key.power_cap_bucket_w, 0);
        assert_eq!(unavail_binding.key.device_arch, "CardA SM120");
        world.record_dp_ep_graph_duration_us("terminal_prefill2048", 5_500, true);
        assert_eq!(
            save_dp_ep_duration_cache_on_exit(Some(&unavail_binding), &world, false),
            Some(CacheSaveOutcome::Saved { entries: 1 })
        );

        // A Failed probe MUST NOT load from or overwrite bucket 0!
        let world_failed = crate::rank_group::RankWorld::with_gate_timeout(
            vec![0, 1],
            std::time::Duration::from_secs(5),
        )
        .expect("failed-probe world");
        assert!(boot_dp_ep_duration_cache(
            Some(&dir),
            Some(0),
            true,
            false,
            false,
            &world_failed,
            manifest,
            "CardA SM120",
            WorldHardwareProbe::failed(),
        )
        .is_none());
        assert_eq!(
            world_failed.dp_ep_graph_duration_us("terminal_prefill2048"),
            None
        );

        // A heterogeneous world binds under the composite `hetero:...` key, distinct
        // from rank 0's homogeneous `CardA SM120` key.
        let world_hetero = crate::rank_group::RankWorld::with_gate_timeout(
            vec![0, 1],
            std::time::Duration::from_secs(5),
        )
        .expect("hetero world");
        let (hetero_binding, _) = boot_dp_ep_duration_cache(
            Some(&dir),
            Some(0),
            true,
            false,
            false,
            &world_hetero,
            manifest,
            "CardA SM120",
            ok_probe,
        )
        .expect("heterogeneous world binds composite key");
        assert_eq!(
            hetero_binding.key.device_arch,
            "hetero:CardA SM120+CardB SM89"
        );
        assert_eq!(hetero_binding.key.power_cap_bucket_w, 250);

        let _ = fs::remove_dir_all(&dir);
    }
}
