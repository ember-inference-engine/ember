//! The one-lane dense step a previous boot measured, kept beside the package
//! receipt.
//!
//! A `--mtp` boot has no dense sample when it admits its first request, so the
//! arm policy serves that request dense (`calibration-dense`) even though the
//! steady cell speculates: the C1 ladder's first request decoded at 146.3-147.0
//! tok/s against 219.6-220.7. The record is
//! the previous boot's one-lane dense window, keyed by the package's signed
//! manifest bytes and by the card's model and compute capability.
//!
//! The record is a prior, never evidence. It only lets the first admission
//! take the speculative arm, whose own rounds are the probe that re-measures
//! this boot's speculative rate; the first real one-lane dense step of the
//! boot replaces the window, and the first scheduled dense probe is not
//! skipped. A missing, foreign, corrupt or out-of-bounds record is a cold
//! boot, never an error.
//!
//! The sidecar is opt-in: `EMBER_MTP_CALIBRATION` names its path, and unset
//! leaves the first one-lane request on today's dense calibration path. The
//! default flips only with the Class B GPU receipt ARM
//! CALIBRATION 2).

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

/// Enables the sidecar and names its path. Unset disables it, so the default
/// first one-lane request stays `calibration-dense` until the Class B GPU
/// receipt flips the default.
pub(crate) const CALIBRATION_ENV: &str = "EMBER_MTP_CALIBRATION";

/// The sidecar file name used by the store's tests; a production boot takes
/// the explicit `EMBER_MTP_CALIBRATION` path.
#[cfg(test)]
pub(crate) const CALIBRATION_FILE: &str = "mtp-arm-calibration.json";

const VERSION: u32 = 1;

/// Dense steps the window must hold before the record is written. One step is
/// a single round's noise; the record prices the next boot's first arm, so it
/// is written from the same bounded window the arm reads (up to nine samples).
pub(crate) const MIN_SAMPLES: usize = 3;

/// How often a running server may rewrite the record. A dense probe serves
/// one dense step per round, so an unthrottled writer would write the file
/// hundreds of times per request; the record only has to be fresh at the next
/// boot.
pub(crate) const WRITE_INTERVAL: std::time::Duration = std::time::Duration::from_secs(60);

/// Plausible one-lane dense step rates, tokens per second. A record outside
/// these bounds is corrupt or from another workload and is ignored. The dense
/// arm always emits one token per lane, and the slowest serving cell in the
/// records is far above 1 tok/s.
const MIN_RATE: f64 = 1.0;
const MAX_RATE: f64 = 10_000.0;

/// Corrupt-file guard on the window size. A lane-1 dense step emits one token,
/// so the window's tokens are its step count and the arm keeps nine steps;
/// this bound is deliberately looser than both, because it rejects a
/// malformed record rather than encoding the policy.
const MAX_TOKENS: u64 = 64;

static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct Record {
    /// Tokens the previous boot's lane-1 dense window served.
    tokens: u64,
    /// Wall time those steps took.
    micros: u64,
    /// Steps in the window.
    samples: u64,
    /// Unix seconds when the record was written.
    measured_at: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct Book {
    version: u32,
    entries: BTreeMap<String, Record>,
}

/// A validated record, in the arm window's units.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Prior {
    pub(crate) tokens: u64,
    pub(crate) micros: u64,
    pub(crate) samples: u64,
    pub(crate) measured_at: u64,
}

impl Prior {
    /// Tokens per second the record prices dense at. The boot line names the
    /// age and package, not the rate; the policy prices it.
    #[cfg(test)]
    pub(crate) fn rate(&self) -> f64 {
        self.tokens as f64 * 1e6 / self.micros as f64
    }

    /// Whole seconds since the record was written, for the boot receipt. A
    /// receipt reading, not a validity bound.
    pub(crate) fn age_secs(&self) -> u64 {
        unix_secs().saturating_sub(self.measured_at)
    }
}

/// One boot's calibration sidecar: where it lives and the key it writes.
pub(crate) struct Store {
    path: PathBuf,
    key: String,
    /// The window `observe` last accepted; written by `flush`.
    pending: Option<Record>,
    /// The record the file already holds for this key. An unchanged window is
    /// not rewritten, so `measured_at` keeps meaning the measurement.
    last_record: Option<Record>,
    last_write: Option<std::time::Instant>,
}

impl Store {
    /// The sidecar path for a boot whose payload-2 receipt cache is `receipt`.
    ///
    /// The sidecar is opt-in: `EMBER_MTP_CALIBRATION` must name a non-empty
    /// path. Unset (or empty) disables it, so the default first one-lane
    /// request keeps today's dense calibration. `None` receipts disables it
    /// too even when the override is set: a boot asked not to cache
    /// verification also does not cache timing.
    pub(crate) fn path(receipt: Option<&Path>) -> Option<PathBuf> {
        path_from(receipt, std::env::var_os(CALIBRATION_ENV).as_deref())
    }

    /// Open the store at `path` for one package/card key.
    pub(crate) fn new(path: PathBuf, package: &str, card: &str) -> Self {
        Self {
            path,
            key: format!("{package}/{card}"),
            pending: None,
            last_record: None,
            last_write: None,
        }
    }

    /// The validated record for this key, or `None` for a cold boot.
    ///
    /// A valid record becomes `last_record`, so this boot's first accepted
    /// window is compared with what is already on disk and is not re-stamped
    /// with a fresh `measured_at`.
    pub(crate) fn load(&mut self) -> Option<Prior> {
        let record = read_book(&self.path).entries.get(&self.key).cloned()?;
        if !valid(&record) {
            return None;
        }
        self.last_record = Some(record.clone());
        Some(Prior {
            tokens: record.tokens,
            micros: record.micros,
            samples: record.samples,
            measured_at: record.measured_at,
        })
    }

    /// Whether the book exists but cannot be read, or names this key with an
    /// invalid record. The boot line separates a rejected record from one that
    /// was never written; both still boot cold.
    fn rejected(&self) -> bool {
        let Ok(bytes) = std::fs::read(&self.path) else {
            return false;
        };
        let Ok(book) = serde_json::from_slice::<Book>(&bytes) else {
            return true;
        };
        if book.version != VERSION {
            return true;
        }
        book.entries
            .get(&self.key)
            .is_some_and(|record| !valid(record))
    }

    /// The package half of the key, for the boot line.
    fn package_id(&self) -> &str {
        self.key.split('/').next().unwrap_or(&self.key)
    }

    /// The file this boot reads and writes, for the boot receipt.
    pub(crate) fn path_display(&self) -> String {
        self.path.display().to_string()
    }

    /// Record the lane-1 dense window after one dense round. The file is
    /// written once the window holds [`MIN_SAMPLES`] steps and at most every
    /// [`WRITE_INTERVAL`]; a write failure is ignored (a cache is not a
    /// correctness input).
    pub(crate) fn observe(
        &mut self,
        tokens: u64,
        micros: u64,
        samples: usize,
        now: std::time::Instant,
    ) {
        if samples < MIN_SAMPLES {
            return;
        }
        let record = Record {
            tokens,
            micros,
            samples: u64::try_from(samples).unwrap_or(u64::MAX),
            measured_at: unix_secs(),
        };
        if !valid(&record) {
            return;
        }
        if self.last_record.as_ref().is_some_and(|last| {
            last.tokens == record.tokens
                && last.micros == record.micros
                && last.samples == record.samples
        }) {
            return;
        }
        self.pending = Some(record);
        if self
            .last_write
            .is_some_and(|last| now.saturating_duration_since(last) < WRITE_INTERVAL)
        {
            return;
        }
        match self.flush() {
            Ok(()) => self.last_write = Some(now),
            Err(error) => {
                // The serving path is not failed by an unwritable cache, but
                // the one line says why the next boot will read nothing. The
                // interval throttles a retry so a read-only directory does not
                // print on every dense step.
                self.last_write = Some(now);
                crate::serve_log::err(format_args!(
                    "calibration: write failed {} ({error})",
                    self.path_display()
                ));
            }
        }
    }

    /// Read-modify-write the book so another package's or card's record is
    /// preserved. The success line is the receipt that a run can pair with the
    /// next boot's `loaded` line; a failure is returned to the caller.
    fn flush(&mut self) -> std::io::Result<()> {
        let Some(record) = self.pending.clone() else {
            return Ok(());
        };
        let mut book = read_book(&self.path);
        book.version = VERSION;
        book.entries.insert(self.key.clone(), record.clone());
        write_book(&self.path, &book)?;
        crate::serve_log::out(format_args!(
            "calibration: wrote {} ({} step(s), {:.1} tok/s)",
            self.path_display(),
            record.samples,
            record.tokens as f64 * 1e6 / record.micros as f64
        ));
        self.pending = None;
        self.last_record = Some(record);
        Ok(())
    }
}

/// Load the previous boot's record and seed `policy`, printing the boot's one
/// calibration line.
///
/// `path` is [`Store::path`]'s resolution and `card` is the device identity; a
/// `None` in either place is a named cold boot rather than silence. The store
/// is returned even when the record is absent or rejected, so this boot can
/// still write its own window for the next one.
pub(crate) fn boot(
    path: Option<PathBuf>,
    package: &str,
    card: Option<&str>,
    policy: &mut crate::mtp_serve::DenseFallbackPolicy,
) -> Option<Store> {
    let Some(path) = path else {
        crate::serve_log::out(format_args!(
            "calibration: none (disabled; set EMBER_MTP_CALIBRATION to carry the dense window, \
             or no receipt path)"
        ));
        return None;
    };
    let Some(card) = card else {
        crate::serve_log::out(format_args!(
            "calibration: none (no device information for the path {})",
            path.display()
        ));
        return None;
    };
    let mut store = Store::new(path, package, card);
    match store.load() {
        Some(prior) if policy.seed_dense_prior(prior.tokens, prior.micros) => {
            let package: String = store.package_id().chars().take(16).collect();
            crate::serve_log::out(format_args!(
                "calibration: loaded {} (age {}s, package {package})",
                store.path_display(),
                prior.age_secs()
            ));
        }
        Some(_) => crate::serve_log::out(format_args!(
            "calibration: none (the arm already has a dense sample; {} not used)",
            store.path_display()
        )),
        None if store.rejected() => crate::serve_log::out(format_args!(
            "calibration: none (record rejected at {})",
            store.path_display()
        )),
        None => crate::serve_log::out(format_args!(
            "calibration: none (no record for this package and card at {})",
            store.path_display()
        )),
    }
    Some(store)
}

/// [`Store::path`]'s resolver, separated so the opt-in and `--no-receipts`
/// gates are testable without mutating the process environment.
fn path_from(receipt: Option<&Path>, override_path: Option<&std::ffi::OsStr>) -> Option<PathBuf> {
    receipt?;
    override_path
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

/// Whether a record may price this boot's dense arm. `measured_at` is a
/// receipt fact, not a validity bound: a dense step is a property of the
/// package/card pair, and the first dense probe of a boot re-measures it.
fn valid(record: &Record) -> bool {
    if record.tokens == 0 || record.tokens > MAX_TOKENS || record.micros == 0 {
        return false;
    }
    if record.samples < MIN_SAMPLES as u64 {
        return false;
    }
    let rate = record.tokens as f64 * 1e6 / record.micros as f64;
    rate.is_finite() && (MIN_RATE..=MAX_RATE).contains(&rate)
}

/// The old receipt-book sibling name, kept for the store's tests. Production
/// takes the explicit `EMBER_MTP_CALIBRATION` path ([`Store::path`]).
#[cfg(test)]
pub(crate) fn default_path(receipt: &Path) -> PathBuf {
    receipt.with_file_name(CALIBRATION_FILE)
}

/// Read a book. A missing file, an unknown schema version and a corrupt
/// document all mean "no record": the boot is cold, never refused.
fn read_book(path: &Path) -> Book {
    let Ok(bytes) = std::fs::read(path) else {
        return Book::default();
    };
    let Ok(book) = serde_json::from_slice::<Book>(&bytes) else {
        return Book::default();
    };
    if book.version != VERSION {
        return Book::default();
    }
    book
}

/// Atomically replace the book, mode 0600: the record names the package and
/// card a serving host runs, so it is private to the serving user like the
/// receipt book beside it.
fn write_book(path: &Path, book: &Book) -> std::io::Result<()> {
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent)?;
    }
    let temp = path.with_extension(format!(
        "tmp-{}-{}",
        std::process::id(),
        NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
    ));
    let bytes = serde_json::to_vec(book).map_err(std::io::Error::other)?;
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&temp)?;
    file.write_all(&bytes)?;
    file.sync_all()?;
    drop(file);
    match std::fs::rename(&temp, path) {
        Ok(()) => Ok(()),
        Err(error) => {
            let _ = std::fs::remove_file(&temp);
            Err(error)
        }
    }
}

fn unix_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|since| since.as_secs())
        .unwrap_or(0)
}

/// The package half of the key: the digest of the signed manifest bytes, so a
/// re-export with different graphs, weights or a changed content declaration
/// is a different package. The boot computes this once; a record carried
/// across a rebuilt package cannot price the new one.
pub(crate) fn package_key(manifest: &[u8]) -> String {
    hex::encode(ember_core::crypto::sha256(manifest))
}

/// The card half of the key: the driver's device name and the compute
/// capability. `free_memory` and the device index are deliberately not part of
/// it: both change between boots of the same card.
pub(crate) fn card_key(info: &ember_cuda::DeviceInfo) -> String {
    format!("{} SM{}{}", info.name, info.cc_major, info.cc_minor)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64 as TestCounter;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            static NEXT: TestCounter = TestCounter::new(0);
            let path = std::env::temp_dir().join(format!(
                "ember-mtp-calibration-{tag}-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("temp dir");
            Self(path)
        }

        fn file(&self) -> PathBuf {
            self.0.join(CALIBRATION_FILE)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn record(tokens: u64, micros: u64, samples: u64) -> Record {
        Record {
            tokens,
            micros,
            samples,
            measured_at: 1,
        }
    }

    #[test]
    fn a_written_record_round_trips_and_prices_the_dense_step() {
        let dir = TempDir::new("round-trip");
        let mut store = Store::new(dir.file(), "package-a", "NVIDIA GB202 SM120");
        assert!(store.load().is_none(), "a fresh path is a cold boot");
        // Nine dense steps at 6.767 ms each: 147.8 tok/s.
        store.observe(9, 9 * 6_767, 9, std::time::Instant::now());
        let prior = store.load().expect("the record is readable");
        assert_eq!(prior.tokens, 9);
        assert_eq!(prior.micros, 9 * 6_767);
        assert_eq!(prior.samples, 9);
        assert!((prior.rate() - 147.8).abs() < 0.1);
        // The book is private to the serving user.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(dir.file()).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }
    }

    #[test]
    fn a_foreign_package_or_card_is_a_cold_boot() {
        let dir = TempDir::new("foreign");
        let mut store = Store::new(dir.file(), "package-a", "card-a");
        store.observe(9, 60_000, 9, std::time::Instant::now());
        assert!(store.load().is_some());
        let mut other_card = Store::new(dir.file(), "package-a", "card-b");
        assert!(
            other_card.load().is_none(),
            "a different card is not the same dense step"
        );
        let mut other_package = Store::new(dir.file(), "package-b", "card-a");
        assert!(
            other_package.load().is_none(),
            "a different package is not the same dense step"
        );
    }

    #[test]
    fn a_write_preserves_another_entry() {
        let dir = TempDir::new("preserve");
        let mut first = Store::new(dir.file(), "package-a", "card-a");
        first.observe(9, 60_000, 9, std::time::Instant::now());
        let mut second = Store::new(dir.file(), "package-b", "card-a");
        second.observe(9, 30_000, 9, std::time::Instant::now());
        assert!(first.load().is_some());
        assert!(second.load().is_some());
    }

    #[test]
    fn a_short_window_is_not_written() {
        let dir = TempDir::new("short");
        let mut store = Store::new(dir.file(), "package-a", "card-a");
        store.observe(2, 13_000, 2, std::time::Instant::now());
        assert!(
            store.load().is_none(),
            "one or two rounds are noise, not a dense price"
        );
    }

    #[test]
    fn a_corrupt_or_out_of_bounds_record_is_ignored() {
        let dir = TempDir::new("bounds");
        let mut book = Book {
            version: VERSION,
            entries: BTreeMap::new(),
        };
        let key = "package-a/card-a".to_string();
        for bad in [
            record(0, 60_000, 9),
            record(9, 0, 9),
            record(9, 60_000, 1),
            record(1, 1, 9),               // 1,000,000 tok/s
            record(64, 10_000_000_000, 9), // 0.0064 tok/s
        ] {
            book.entries.insert(key.clone(), bad);
            write_book(&dir.file(), &book).unwrap();
            let mut store = Store::new(dir.file(), "package-a", "card-a");
            assert!(store.load().is_none(), "an implausible record is ignored");
            assert!(store.rejected(), "a present invalid record is rejected");
        }
        std::fs::write(dir.file(), b"not json").unwrap();
        let mut store = Store::new(dir.file(), "package-a", "card-a");
        assert!(store.load().is_none());
        assert!(store.rejected(), "corrupt JSON is rejected");
        book.version = VERSION + 1;
        book.entries.insert(key, record(9, 60_000, 9));
        write_book(&dir.file(), &book).unwrap();
        let mut store = Store::new(dir.file(), "package-a", "card-a");
        assert!(
            store.load().is_none(),
            "an unknown schema version is a cold boot"
        );
        assert!(store.rejected(), "an unknown version is a rejection");
    }

    #[test]
    fn the_record_sits_beside_the_receipt_book() {
        let receipt = Path::new("/var/cache/ember/payload2-receipts.json");
        assert_eq!(
            default_path(receipt),
            PathBuf::from("/var/cache/ember/mtp-arm-calibration.json")
        );
        // The environment override is process-wide, so this pins the default
        // resolver rather than `Store::path` (which applies the override).
        assert!(default_path(receipt).ends_with(CALIBRATION_FILE));
    }

    #[test]
    fn the_sidecar_is_opt_in_and_needs_a_receipt_path() {
        let receipt = Path::new("/var/cache/ember/payload2-receipts.json");
        let over = std::ffi::OsStr::new("/tmp/mtp-arm-calibration.json");
        assert!(
            path_from(None, Some(over)).is_none(),
            "a --no-receipts boot has no sidecar even with the override set"
        );
        assert_eq!(
            path_from(Some(receipt), Some(over)),
            Some(PathBuf::from("/tmp/mtp-arm-calibration.json"))
        );
        assert!(
            path_from(Some(receipt), None).is_none(),
            "unset leaves the first one-lane request on the dense path"
        );
        assert!(
            path_from(Some(receipt), Some(std::ffi::OsStr::new(""))).is_none(),
            "an empty override is disabled, not the receipt-book sibling"
        );
    }

    #[test]
    fn an_unchanged_window_is_not_re_stamped() {
        let dir = TempDir::new("restamp");
        let mut store = Store::new(dir.file(), "package-a", "card-a");
        let start = std::time::Instant::now();
        store.observe(9, 60_000, 9, start);
        let first_write = store.last_write.expect("the first window is written");
        store.observe(
            9,
            60_000,
            9,
            start + WRITE_INTERVAL + std::time::Duration::from_secs(1),
        );
        assert_eq!(
            store.last_write,
            Some(first_write),
            "the same measurement is not rewritten after the throttle expires"
        );
        assert_eq!(
            store.load().expect("the record stays readable").micros,
            60_000
        );
    }

    #[test]
    fn writes_are_throttled_to_the_interval() {
        let dir = TempDir::new("throttle");
        let mut store = Store::new(dir.file(), "package-a", "card-a");
        let start = std::time::Instant::now();
        store.observe(3, 20_000, 3, start);
        let first = std::fs::metadata(dir.file()).unwrap().modified().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        // A second window inside the interval updates the dirty state but not
        // the file.
        store.observe(9, 60_000, 9, start + std::time::Duration::from_secs(1));
        let second = std::fs::metadata(dir.file()).unwrap().modified().unwrap();
        assert_eq!(
            first, second,
            "the record is not rewritten inside the interval"
        );
        // The next observation past the interval writes.
        store.observe(
            9,
            61_000,
            9,
            start + WRITE_INTERVAL + std::time::Duration::from_secs(1),
        );
        let prior = store.load().unwrap();
        assert_eq!(prior.micros, 61_000);
    }

    #[test]
    fn the_card_key_ignores_the_volatile_free_memory() {
        let mut info = ember_cuda::DeviceInfo {
            index: 0,
            name: "NVIDIA GB202".to_string(),
            total_memory: 96 << 30,
            free_memory: 90 << 30,
            cc_major: 12,
            cc_minor: 0,
        };
        let key = card_key(&info);
        info.free_memory >>= 1;
        info.index = 3;
        assert_eq!(key, card_key(&info));
        assert_eq!(key, "NVIDIA GB202 SM120");
    }
}
