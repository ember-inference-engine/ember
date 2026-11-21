//! The persistent checkpoint tier: a bounded write-behind worker and the read
//! lookup over `checkpoint_file`'s one-file-per-key records.
//!
//! The prefill path must never block on the disk. [`Store::enqueue`] hands the
//! world package, the arm and the record to a single background writer over a
//! bounded channel; a full queue drops the checkpoint (and counts it) rather
//! than stalling the device copy that produced it. The writer derives the
//! [`CheckpointKey`] from those bytes and calls [`checkpoint_file::write`],
//! which publishes by rename, so a crash leaves either the old file or the new
//! one.
//!
//! All files live under `root/<binary[..8]>/<layout[..8]>`. The binary and
//! layout digests are part of the directory, not the key, so two builds (or
//! two mapped plane layouts) never read each other's records; the per-key file
//! header covers the world package, the per-rank KV domain, span, page width,
//! chain and arm. The file *name* is the world-level id: every rank of a
//! same-process world writes the same `(span, chain)` name under its own
//! directory, which is what lets the restart wrapper wait for one shared
//! checkpoint. `warm_restart::layout_digest` names the rank and the world
//! degree, so each rank owns its shard directory and cannot read a peer's KV.
//! The byte budget and the TTL cover the whole operator directory shared by
//! those shards, so a binary or layout switch cannot leave unreachable files
//! accumulating.
//!
//! [`Store::lookup`] is all-or-nothing. [`checkpoint_file::read`] checks the
//! magic, version, payload digest, key and record geometry; anything it
//! refuses is deleted here (and counted `corrupt`) so the next admission falls
//! back to a shorter candidate prefix instead of retrying bad bytes forever.
//! A successful read touches the mtime, which is the last-use clock `prune`
//! orders by, and counts `restores`/`restore_bytes`.
//!
//! [`Store::prune`] deletes files older than [`TTL`] first, then evicts by
//! mtime (oldest first) until the remaining bytes fit [`Store::limit_bytes`].
//! It is best-effort: an unreadable entry or an unlink failure never panics and
//! never stops serving. There is no global state; stores on distinct roots are
//! independent, while stores that share an operator root share the one
//! whole-root prune (two ranks of a world each run it, best-effort).

use std::fs::{self, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender, TrySendError};
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use anyhow::{Context, Result};

use crate::checkpoint_file::{self, CheckpointKey, ARM_DENSE, ARM_SPECULATIVE};
use crate::prefix_cache::StateArm;
use crate::warm_restart::SessionRecord;

/// Default byte bound for the operator directory: 6 GiB. The deployment-sized
/// warm-restart store uses the same number, so a checkpoint tier enabled with
/// defaults holds the same resident set without asking the operator.
pub(crate) const DEFAULT_LIMIT_BYTES: u64 = 6 * 1024 * 1024 * 1024;

/// How long an unused checkpoint is kept before `prune` deletes it.
pub(crate) const TTL: Duration = Duration::from_secs(7 * 24 * 60 * 60);

/// Jobs the writer may have pending before `enqueue` starts dropping. Four
/// records is enough to bridge one write while a prefill finishes, and small
/// enough that a stalled disk cannot pin tens of gigabytes of host memory.
pub(crate) const QUEUE_DEPTH: usize = 4;

/// The suffix every checkpoint file carries. `prune` deletes only these, so an
/// operator's unrelated file under the same root is never evicted.
const SUFFIX: &str = "ckpt";

/// The name the writer thread registers.
const WORKER_NAME: &str = "ember-checkpoint-store";

/// A consistent read of the tier's counters. The serving path reports its own
/// enqueue/restore counts; this view is the store's internal account (and the
/// unit tests' witness for drops, corruption and eviction).
#[cfg(test)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct CountersSnapshot {
    pub written: u64,
    pub dropped: u64,
    pub failed: u64,
    pub evicted: u64,
    pub expired: u64,
    pub corrupt: u64,
    pub restores: u64,
    pub restore_bytes: u64,
}

/// The counters themselves. One cache line per counter is not worth the space
/// here: these are updated once per write/read, not per token.
#[derive(Debug, Default)]
struct Counters {
    written: AtomicU64,
    dropped: AtomicU64,
    failed: AtomicU64,
    evicted: AtomicU64,
    expired: AtomicU64,
    corrupt: AtomicU64,
    restores: AtomicU64,
    restore_bytes: AtomicU64,
}

impl Counters {
    #[cfg(test)]
    fn snapshot(&self) -> CountersSnapshot {
        CountersSnapshot {
            written: self.written.load(Ordering::Relaxed),
            dropped: self.dropped.load(Ordering::Relaxed),
            failed: self.failed.load(Ordering::Relaxed),
            evicted: self.evicted.load(Ordering::Relaxed),
            expired: self.expired.load(Ordering::Relaxed),
            corrupt: self.corrupt.load(Ordering::Relaxed),
            restores: self.restores.load(Ordering::Relaxed),
            restore_bytes: self.restore_bytes.load(Ordering::Relaxed),
        }
    }
}

/// One write the background thread performs. The key is derived on the worker
/// from the record and the world package, so the serving thread never re-hashes
/// the span for a name its per-rank resident chain cannot supply.
struct Job {
    package: [u8; 32],
    arm: u8,
    record: SessionRecord,
}

/// A bounded persistent checkpoint tier for one `(root, binary, layout)`.
pub(crate) struct Store {
    /// The operator directory this store was opened on (`root()`). The byte
    /// bound and the TTL apply to every checkpoint below it, so a binary or
    /// layout switch cannot leave unreachable files accumulating forever.
    root: PathBuf,
    /// `root/<binary[..8]>/<layout[..8]>`: the directory this identity writes
    /// and reads. A different binary or layout has its own namespace.
    key_root: PathBuf,
    sender: SyncSender<Job>,
    counters: Arc<Counters>,
    limit_bytes: u64,
}

impl Store {
    /// Create `root` and the identity subdirectory, then spawn one named
    /// writer thread. The directory chain is created eagerly so the first
    /// enqueue does not pay for it on the prefill path.
    pub(crate) fn open(
        root: PathBuf,
        binary_digest: [u8; 32],
        layout_digest: [u8; 32],
        limit_bytes: u64,
    ) -> Result<Self> {
        let key_root = identity_root(&root, &binary_digest, &layout_digest);
        fs::create_dir_all(&key_root)
            .with_context(|| format!("creating checkpoint store {}", key_root.display()))?;
        let counters = Arc::new(Counters::default());
        let (sender, receiver) = sync_channel(QUEUE_DEPTH);
        let worker_operator_root = root.clone();
        let worker_root = key_root.clone();
        let worker_counters = Arc::clone(&counters);
        std::thread::Builder::new()
            .name(WORKER_NAME.to_owned())
            .spawn(move || {
                run_worker(
                    receiver,
                    worker_operator_root,
                    worker_root,
                    limit_bytes,
                    worker_counters,
                )
            })
            .context("spawning the checkpoint-store worker")?;
        Ok(Self {
            root,
            key_root,
            sender,
            counters,
            limit_bytes,
        })
    }

    /// Non-blocking enqueue. `false` means the record was not accepted: a full
    /// queue counts `dropped` (the fast path is full, which is expected under
    /// load) and a disconnected worker counts `failed` (the writer died). A
    /// record the worker cannot form a key from is counted `failed` later.
    pub(crate) fn enqueue(&self, package: [u8; 32], arm: u8, record: SessionRecord) -> bool {
        match self.sender.try_send(Job {
            package,
            arm,
            record,
        }) {
            Ok(()) => true,
            Err(TrySendError::Full(_)) => {
                self.counters.dropped.fetch_add(1, Ordering::Relaxed);
                false
            }
            Err(TrySendError::Disconnected(_)) => {
                self.counters.failed.fetch_add(1, Ordering::Relaxed);
                false
            }
        }
    }

    /// Read the record for `key`, or `None` on absence, corruption or I/O
    /// error. A rejected file is removed so a later use falls back to a
    /// shorter prefix instead of paying for the same bad read again.
    pub(crate) fn lookup(&self, key: &CheckpointKey) -> Option<SessionRecord> {
        let path = key.path(&self.key_root);
        let file_bytes = match fs::metadata(&path) {
            Ok(metadata) => metadata.len(),
            Err(error) if error.kind() == io::ErrorKind::NotFound => return None,
            Err(_) => {
                // A file we cannot even stat is unusable; treat it like any
                // other unreadable checkpoint rather than returning stale bytes.
                self.reject(&path);
                return None;
            }
        };
        match checkpoint_file::read(&path, key) {
            Ok(record) => {
                // Last use is the mtime, and `prune` evicts by it. A failed
                // touch only makes this record look older; it must not fail
                // the restore.
                touch(&path);
                self.counters.restores.fetch_add(1, Ordering::Relaxed);
                self.counters
                    .restore_bytes
                    .fetch_add(file_bytes, Ordering::Relaxed);
                Some(record)
            }
            Err(_) => {
                self.reject(&path);
                None
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn counters(&self) -> CountersSnapshot {
        self.counters.snapshot()
    }

    pub(crate) fn root(&self) -> &Path {
        &self.root
    }

    pub(crate) fn limit_bytes(&self) -> u64 {
        self.limit_bytes
    }

    /// Delete expired files below the operator directory, then
    /// least-recently-used files until the remaining bytes fit the bound. The
    /// worker calls the same pass after every successful write; the test seam
    /// forces it without waiting for a writer.
    #[cfg(test)]
    pub(crate) fn prune(&self) {
        prune_at(&self.root, self.limit_bytes, &self.counters);
    }

    /// Remove one unusable file and count it. Shared by `lookup`'s corruption
    /// and stat-failure paths.
    fn reject(&self, path: &Path) {
        let _ = fs::remove_file(path);
        self.counters.corrupt.fetch_add(1, Ordering::Relaxed);
    }

    /// Synchronous write used by tests and by the worker. Test-only because a
    /// serving caller must never block a prefill on the disk.
    #[cfg(test)]
    fn write_blocking(&self, key: &CheckpointKey, record: &SessionRecord) -> Result<()> {
        match checkpoint_file::write(&key.path(&self.key_root), key, record) {
            Ok(()) => {
                self.counters.written.fetch_add(1, Ordering::Relaxed);
                self.prune();
                Ok(())
            }
            Err(error) => {
                self.counters.failed.fetch_add(1, Ordering::Relaxed);
                Err(error)
            }
        }
    }

    /// A store whose receiver is held but never drained, so a test can fill the
    /// queue deterministically without a writer thread.
    #[cfg(test)]
    fn undrained(root: PathBuf, limit_bytes: u64) -> (Self, Receiver<Job>) {
        let key_root = root.join("test-binary").join("test-layout");
        fs::create_dir_all(&key_root).expect("create test store directory");
        let (sender, receiver) = sync_channel(QUEUE_DEPTH);
        (
            Self {
                root,
                key_root,
                sender,
                counters: Arc::new(Counters::default()),
                limit_bytes,
            },
            receiver,
        )
    }
}

/// The one directory a `(root, binary, layout)` owns.
fn identity_root(root: &Path, binary_digest: &[u8; 32], layout_digest: &[u8; 32]) -> PathBuf {
    root.join(hex::encode(&binary_digest[..8]))
        .join(hex::encode(&layout_digest[..8]))
}

/// The writer loop. It ends when every `Store` is dropped (the sender
/// disconnects); queued jobs ahead of that point are still written.
fn run_worker(
    receiver: Receiver<Job>,
    root: PathBuf,
    key_root: PathBuf,
    limit_bytes: u64,
    counters: Arc<Counters>,
) {
    while let Ok(job) = receiver.recv() {
        let key = match CheckpointKey::for_record(&job.record, job.package, job.arm) {
            Ok(key) => key,
            Err(_) => {
                counters.failed.fetch_add(1, Ordering::Relaxed);
                continue;
            }
        };
        let path = key.path(&key_root);
        match checkpoint_file::write(&path, &key, &job.record) {
            Ok(()) => {
                counters.written.fetch_add(1, Ordering::Relaxed);
                // The just-written file is the newest, so it is never the
                // first eviction unless it alone exceeds the bound.
                prune_at(&root, limit_bytes, &counters);
            }
            Err(_) => {
                counters.failed.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

/// Set a file's mtime to now, the last-use clock. Best-effort: the file was
/// written by this process with mode 0600, so a failure means the filesystem is
/// already unhappy and the read result still stands.
fn touch(path: &Path) {
    if let Ok(file) = OpenOptions::new().write(true).open(path) {
        let _ = file.set_modified(SystemTime::now());
    }
}

/// One checkpoint file found by the prune walk.
struct Entry {
    path: PathBuf,
    bytes: u64,
    mtime: SystemTime,
}

/// Delete expired checkpoints, then evict oldest-first until the on-disk bytes
/// fit `limit_bytes`. Never follows a symlinked directory: the tier owns a
/// private directory tree and must not unlink files outside it.
fn prune_at(root: &Path, limit_bytes: u64, counters: &Counters) {
    let mut files = Vec::new();
    collect(root, &mut files);
    if files.is_empty() {
        return;
    }
    let now = SystemTime::now();
    let mut live = Vec::with_capacity(files.len());
    for entry in files {
        let age = now.duration_since(entry.mtime).unwrap_or_default();
        if age > TTL {
            if fs::remove_file(&entry.path).is_ok() {
                counters.expired.fetch_add(1, Ordering::Relaxed);
            }
        } else {
            live.push(entry);
        }
    }
    let mut total: u64 = live.iter().map(|entry| entry.bytes).sum();
    if total <= limit_bytes {
        return;
    }
    // Oldest first: the mtime is the last-use clock, so the head of this list
    // is the record whose restore would have cost the most re-prefill.
    live.sort_by(|left, right| left.mtime.cmp(&right.mtime));
    for entry in live {
        if total <= limit_bytes {
            break;
        }
        if fs::remove_file(&entry.path).is_ok() {
            total = total.saturating_sub(entry.bytes);
            counters.evicted.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Collect `*.ckpt` files below `dir` without following symlinks. A failed
/// `read_dir` or metadata is skipped, not fatal.
fn collect(dir: &Path, out: &mut Vec<Entry>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        // `file_type` is the link itself, so a symlinked directory is skipped
        // rather than walked and a symlinked file is never deleted.
        if file_type.is_symlink() {
            continue;
        }
        if file_type.is_dir() {
            collect(&entry.path(), out);
            continue;
        }
        if !file_type.is_file()
            || entry.path().extension().and_then(|ext| ext.to_str()) != Some(SUFFIX)
        {
            continue;
        }
        let Ok(metadata) = entry.metadata() else {
            continue;
        };
        let Ok(mtime) = metadata.modified() else {
            continue;
        };
        out.push(Entry {
            path: entry.path(),
            bytes: metadata.len(),
            mtime,
        });
    }
}

/// The key's arm byte for a [`StateArm`].
pub(crate) fn arm_code(arm: StateArm) -> u8 {
    match arm {
        StateArm::Dense => ARM_DENSE,
        StateArm::Speculative => ARM_SPECULATIVE,
    }
}

/// Whole-page prefix candidates for a live prompt, longest first.
///
/// The candidates are named from a world chain rebuilt over `ids` with
/// `package`: the live resident chain is seeded with this rank's own KV domain
/// and cannot produce the shared file name. The rebuild costs one hash of the
/// prompt on a memory miss, the only path that reads the disk tier.
///
/// `pages` runs from `min((ids.len() - 1) / page, chain.hashes().len())` down
/// to 1: the `- 1` keeps at least one token outside the checkpoint, because a
/// checkpoint that already covers the whole prompt cannot shorten its prefill,
/// and the chain bound keeps the lookup to blocks the chain actually hashed.
/// `page_tokens == 0` yields no candidates rather than dividing by zero.
pub(crate) fn candidate_keys(
    package: [u8; 32],
    rank: [u8; 32],
    page_tokens: usize,
    ids: &[u32],
    arm: u8,
) -> Vec<CheckpointKey> {
    let Ok(page) = u32::try_from(page_tokens) else {
        return Vec::new();
    };
    let page = page as usize;
    if page == 0 {
        return Vec::new();
    }
    let chain = crate::session_cache::BlockChain::new(page, package, ids);
    let longest = (ids.len().saturating_sub(1) / page).min(chain.hashes().len());
    (1..=longest)
        .rev()
        .map(|pages| CheckpointKey {
            package,
            rank,
            chain: chain.hashes()[pages - 1],
            span_tokens: (pages as u64) * (page as u64),
            page_tokens: page as u32,
            arm,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::fs::FileTimes;

    use crate::warm_restart::{capture, write_to, ParkIo, SessionSpec, STATE_ROW_BYTES};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let path = std::env::temp_dir().join(format!(
                "ember-checkpoint-store-{}-{}-{tag}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(&path).expect("create test directory");
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// A CPU stand-in for the device: plane-major page bytes and whole state
    /// rows. `RefCell` because `ParkIo` writes through `&self`.
    struct MemoryIo {
        planes: RefCell<Vec<Vec<u8>>>,
        rows: RefCell<Vec<Vec<u8>>>,
        page_bytes: Vec<usize>,
    }

    impl MemoryIo {
        /// Every byte is `fill`, so a destination starts distinguishable from
        /// the source.
        fn filled(page_bytes: &[usize], pages: usize, rows: usize, fill: u8) -> Self {
            Self {
                planes: RefCell::new(
                    page_bytes
                        .iter()
                        .map(|width| vec![fill; width * pages])
                        .collect(),
                ),
                rows: RefCell::new(vec![vec![fill; row_bytes()]; rows]),
                page_bytes: page_bytes.to_vec(),
            }
        }

        /// A distinct byte per `(plane, page, offset)` and per `(row, offset)`,
        /// so a restore that writes the wrong page or row fails the compare.
        fn patterned(page_bytes: &[usize], pages: usize, rows: usize) -> Self {
            let planes = page_bytes
                .iter()
                .enumerate()
                .map(|(plane, width)| {
                    (0..width * pages)
                        .map(|offset| (offset * 13 + plane * 29 + 1) as u8)
                        .collect()
                })
                .collect();
            let rows = (0..rows)
                .map(|slot| {
                    (0..row_bytes())
                        .map(|offset| (offset * 7 + slot * 3 + 2) as u8)
                        .collect()
                })
                .collect();
            Self {
                planes: RefCell::new(planes),
                rows: RefCell::new(rows),
                page_bytes: page_bytes.to_vec(),
            }
        }

        fn plane_page(&self, plane: usize, page: u32) -> Vec<u8> {
            let width = self.page_bytes[plane];
            let at = page as usize * width;
            self.planes.borrow()[plane][at..at + width].to_vec()
        }

        fn row(&self, slot: i64) -> Vec<u8> {
            self.rows.borrow()[slot as usize].clone()
        }
    }

    impl ParkIo for MemoryIo {
        fn read_plane_page(&self, plane: usize, page: u32, out: &mut [u8]) -> Result<()> {
            out.copy_from_slice(&self.plane_page(plane, page));
            Ok(())
        }

        fn write_plane_page(&self, plane: usize, page: u32, src: &[u8]) -> Result<()> {
            let width = self.page_bytes[plane];
            let at = page as usize * width;
            self.planes.borrow_mut()[plane][at..at + width].copy_from_slice(src);
            Ok(())
        }

        fn read_state_row(&self, slot: i64, out: &mut [u8]) -> Result<()> {
            out.copy_from_slice(&self.rows.borrow()[slot as usize]);
            Ok(())
        }

        fn write_state_row(&self, slot: i64, src: &[u8]) -> Result<()> {
            self.rows.borrow_mut()[slot as usize].copy_from_slice(src);
            Ok(())
        }
    }

    fn row_bytes() -> usize {
        usize::try_from(STATE_ROW_BYTES).expect("state row fits usize")
    }

    fn set_mtime(path: &Path, time: SystemTime) {
        let file = OpenOptions::new()
            .write(true)
            .open(path)
            .expect("open for mtime");
        file.set_times(FileTimes::new().set_modified(time))
            .expect("set mtime");
    }

    const TEST_PACKAGE: [u8; 32] = [0x5a; 32];

    /// A valid record with `tokens` tokens and a distinguishable payload.
    fn record_with(tokens: usize, salt: u8) -> (SessionRecord, CheckpointKey) {
        let page_tokens = 16u32;
        let pages = tokens / page_tokens as usize;
        let record = SessionRecord {
            tokens: (0..tokens).map(|token| token as u32).collect(),
            page_tokens,
            render_style: 1,
            thinking: false,
            images: Vec::new(),
            page_count: pages as u32,
            last_used: 7,
            domain_digest: [salt; 32],
            plane_widths: vec![8, 16],
            planes: vec![vec![salt; 8 * pages], vec![salt ^ 0x55; 16 * pages]],
            row: vec![salt; row_bytes()],
        };
        record.validate().expect("valid test record");
        let key =
            CheckpointKey::for_record(&record, TEST_PACKAGE, ARM_DENSE).expect("key for record");
        (record, key)
    }

    #[test]
    fn a_persisted_checkpoint_restores_the_prefill_kv_bit_identically() {
        let page_bytes = [8usize, 16];
        let widths = [8u64, 16u64];
        let io_a = MemoryIo::patterned(&page_bytes, 16, 2);
        let io_b = MemoryIo::filled(&page_bytes, 16, 2, 0xaa);
        let spec = SessionSpec {
            tokens: (0..12).collect(),
            page_tokens: 4,
            render_style: 3,
            thinking: true,
            images: Vec::new(),
            page_count: 3,
            last_used: 42,
            domain_digest: [0x11; 32],
            page_ids: vec![10, 11, 12],
        };
        let captured = capture(&io_a, &spec, &widths, 0).expect("capture");
        let key = CheckpointKey::for_record(&captured, TEST_PACKAGE, ARM_DENSE).expect("key");

        let temp = TempDir::new("restore");
        let store = Store::open(
            temp.path().to_path_buf(),
            [7; 32],
            [9; 32],
            DEFAULT_LIMIT_BYTES,
        )
        .expect("open store");
        store.write_blocking(&key, &captured).expect("write");
        assert_eq!(store.counters().written, 1);

        let restored = store.lookup(&key).expect("lookup");
        assert_eq!(restored, captured, "restored record differs from capture");
        assert_eq!(store.counters().restores, 1);
        assert!(store.counters().restore_bytes > 0);

        let new_ids = [2u32, 3, 4];
        write_to(&io_b, &restored, &new_ids, 1).expect("write_to");

        for plane in 0..page_bytes.len() {
            for page in 0..3u32 {
                assert_eq!(
                    io_b.plane_page(plane, new_ids[page as usize]),
                    io_a.plane_page(plane, spec.page_ids[page as usize]),
                    "plane {plane} page {page} differs"
                );
            }
        }
        assert_eq!(io_b.row(1), io_a.row(0), "state row differs");
    }

    #[test]
    fn a_corrupted_or_truncated_checkpoint_is_refused_and_removed() {
        let temp = TempDir::new("corrupt");
        let store = Store::open(
            temp.path().to_path_buf(),
            [7; 32],
            [9; 32],
            DEFAULT_LIMIT_BYTES,
        )
        .expect("open store");
        let (record, key) = record_with(32, 5);
        let path = key.path(&store.key_root);

        store.write_blocking(&key, &record).expect("write");
        let mut bytes = fs::read(&path).expect("read file");
        let last = bytes.last_mut().expect("non-empty file");
        *last ^= 0xff;
        fs::write(&path, &bytes).expect("rewrite file");

        assert!(store.lookup(&key).is_none(), "corrupt file must be refused");
        assert!(!path.exists(), "corrupt file must be removed");
        assert_eq!(store.counters().corrupt, 1);

        store.write_blocking(&key, &record).expect("rewrite");
        let len = fs::metadata(&path).expect("stat").len();
        OpenOptions::new()
            .write(true)
            .open(&path)
            .expect("open truncate")
            .set_len(len - 1)
            .expect("truncate");

        assert!(
            store.lookup(&key).is_none(),
            "truncated file must be refused"
        );
        assert!(!path.exists(), "truncated file must be removed");
        assert_eq!(store.counters().corrupt, 2);
    }

    #[test]
    fn a_peer_ranks_shard_is_not_read_by_this_ranks_store() {
        let temp = TempDir::new("shards");
        let rank0 = Store::open(
            temp.path().to_path_buf(),
            [7; 32],
            [9; 32],
            DEFAULT_LIMIT_BYTES,
        )
        .expect("open rank 0 store");
        let rank1 = Store::open(
            temp.path().to_path_buf(),
            [7; 32],
            [10; 32],
            DEFAULT_LIMIT_BYTES,
        )
        .expect("open rank 1 store");
        assert_ne!(rank0.key_root, rank1.key_root);

        let (record, key) = record_with(32, 5);
        rank0
            .write_blocking(&key, &record)
            .expect("write rank 0 shard");
        assert_eq!(rank0.lookup(&key).expect("rank 0 lookup"), record);
        assert!(
            rank1.lookup(&key).is_none(),
            "rank 1 must not read rank 0's shard"
        );
        assert_eq!(rank0.counters().restores, 1);
        assert_eq!(rank1.counters().restores, 0);
    }

    /// The four per-rank KV domains the 19 Nov four-rank boot printed:
    /// `domain8` 15cfac3c / 51604438 / dfbd11ec / 144d9c44). Only these four
    /// leading bytes are from the receipt; the tail is synthetic. The fact the
    /// receipt proves is that the four domains differ, which under the old key
    /// chained the same tokens to four different names.
    const RANK_DOMAIN8: [[u8; 4]; 4] = [
        [0x15, 0xcf, 0xac, 0x3c],
        [0x51, 0x60, 0x44, 0x38],
        [0xdf, 0xbd, 0x11, 0xec],
        [0x14, 0x4d, 0x9c, 0x44],
    ];

    fn rank_domain(rank: usize) -> [u8; 32] {
        let mut domain = [0u8; 32];
        domain[..4].copy_from_slice(&RANK_DOMAIN8[rank]);
        for (offset, byte) in domain[4..].iter_mut().enumerate() {
            *byte = (rank as u8)
                .wrapping_mul(37)
                .wrapping_add(offset as u8)
                .wrapping_add(1);
        }
        domain
    }

    /// One rank's shard: the same tokens and payload shape, a distinct KV
    /// domain (the mapped weights plan differs per rank).
    fn shard_record(tokens: usize, page_tokens: u32, domain: [u8; 32]) -> SessionRecord {
        let pages = tokens / page_tokens as usize;
        let fill = domain[0];
        SessionRecord {
            tokens: (0..tokens).map(|token| token as u32).collect(),
            page_tokens,
            render_style: 1,
            thinking: false,
            images: Vec::new(),
            page_count: pages as u32,
            last_used: 7,
            domain_digest: domain,
            plane_widths: vec![8, 16],
            planes: vec![vec![fill; 8 * pages], vec![fill ^ 0x55; 16 * pages]],
            row: vec![fill; row_bytes()],
        }
    }

    /// A four-rank world: every rank publishes the same span under its own
    /// layout directory, the four rank roots share one file name, and each
    /// rank restores only its own shard. A peer's shard or another package's
    /// is refused even at the shared path.
    #[test]
    fn four_ranks_publish_one_shared_name_and_each_restores_its_own_shard() {
        let temp = TempDir::new("four-rank");
        let package = [0x5a; 32];
        let binary = [7; 32];
        let page_tokens = 16u32;
        let tokens = 64usize;
        let mut ranks = Vec::new();
        for rank in 0..4 {
            let record = shard_record(tokens, page_tokens, rank_domain(rank));
            let key = CheckpointKey::for_record(&record, package, ARM_DENSE).expect("rank key");
            let layout = [0x40 + rank as u8; 32];
            let store = Store::open(
                temp.path().to_path_buf(),
                binary,
                layout,
                DEFAULT_LIMIT_BYTES,
            )
            .expect("open rank store");
            assert!(
                store.enqueue(package, ARM_DENSE, record.clone()),
                "rank {rank} enqueued its shard"
            );
            let path = key.path(&store.key_root);
            let deadline = std::time::Instant::now() + Duration::from_secs(30);
            while !path.is_file() {
                assert!(
                    std::time::Instant::now() < deadline,
                    "rank {rank} did not publish {}",
                    path.display()
                );
                std::thread::sleep(Duration::from_millis(5));
            }
            ranks.push((store, key, record));
        }

        // The four rank roots must share one name: this is the wait the
        // restart wrapper performs, and the evidence found zero.
        let mut common: Option<std::collections::BTreeSet<String>> = None;
        for (store, _, _) in &ranks {
            let mut files = Vec::new();
            collect(&store.key_root, &mut files);
            let names: std::collections::BTreeSet<String> = files
                .iter()
                .filter_map(|entry| entry.path.file_name()?.to_str().map(str::to_owned))
                .collect();
            assert_eq!(names.len(), 1, "one shard per rank root");
            common = Some(match common {
                None => names,
                Some(previous) => previous.intersection(&names).cloned().collect(),
            });
        }
        let common = common.expect("four rank roots");
        assert_eq!(
            common,
            std::collections::BTreeSet::from([ranks[0].1.file_name()]),
            "the four rank roots must share the world-level checkpoint name"
        );

        // Restore: each rank's own candidate derivation must find its shard.
        // The live prompt continues the stored span by one page, as a later
        // turn does; a checkpoint that covers the whole prompt is skipped.
        let live: Vec<u32> = (0..tokens + page_tokens as usize)
            .map(|token| token as u32)
            .collect();
        for (rank, (store, _, record)) in ranks.iter().enumerate() {
            let candidates = candidate_keys(
                package,
                rank_domain(rank),
                page_tokens as usize,
                &live,
                ARM_DENSE,
            );
            let restored = candidates
                .iter()
                .find_map(|candidate| store.lookup(candidate));
            assert_eq!(
                restored.as_ref(),
                Some(record),
                "rank {rank} must restore its own shard"
            );
        }

        // A peer's shard planted at this rank's shared path is refused: the
        // rank domain is part of the key even though it is not in the name.
        let (store0, key0, _) = &ranks[0];
        let peer = fs::read(key0.path(&store0.key_root)).expect("read rank 0 shard");
        let (store1, key1, _) = &ranks[1];
        let planted = key1.path(&store1.key_root);
        fs::write(&planted, &peer).expect("plant rank 0 shard");
        assert!(
            store1.lookup(key1).is_none(),
            "a peer rank's shard must be refused"
        );
        assert!(!planted.exists(), "the refused shard must be removed");

        // A shard from another package (same rank) is refused too.
        let foreign = [0x5b; 32];
        let foreign_record = shard_record(tokens, page_tokens, rank_domain(2));
        let foreign_key =
            CheckpointKey::for_record(&foreign_record, foreign, ARM_DENSE).expect("foreign key");
        let foreign_store = Store::open(
            temp.path().to_path_buf(),
            binary,
            [0x33; 32],
            DEFAULT_LIMIT_BYTES,
        )
        .expect("open foreign store");
        foreign_store
            .write_blocking(&foreign_key, &foreign_record)
            .expect("write foreign shard");
        let bytes =
            fs::read(foreign_key.path(&foreign_store.key_root)).expect("read foreign shard");
        let (store2, key2, _) = &ranks[2];
        let planted = key2.path(&store2.key_root);
        fs::write(&planted, &bytes).expect("plant foreign shard");
        assert!(
            store2.lookup(key2).is_none(),
            "another package's shard must be refused"
        );
        assert!(!planted.exists(), "the refused shard must be removed");
    }

    #[test]
    fn a_full_write_queue_drops_and_counts() {
        let temp = TempDir::new("queue");
        let (store, _receiver) = Store::undrained(temp.path().to_path_buf(), DEFAULT_LIMIT_BYTES);
        let record = SessionRecord {
            tokens: vec![1],
            page_tokens: 1,
            render_style: 0,
            thinking: false,
            images: Vec::new(),
            page_count: 1,
            last_used: 0,
            domain_digest: [0; 32],
            plane_widths: Vec::new(),
            planes: Vec::new(),
            row: Vec::new(),
        };
        for _ in 0..QUEUE_DEPTH {
            assert!(
                store.enqueue([1; 32], ARM_DENSE, record.clone()),
                "queue accepted a job"
            );
        }
        assert!(
            !store.enqueue([1; 32], ARM_DENSE, record),
            "full queue must drop"
        );
        assert_eq!(store.counters().dropped, 1);
        assert_eq!(store.counters().failed, 0);
    }

    #[test]
    fn an_expired_checkpoint_and_the_byte_budget_evict_by_last_use() {
        let temp = TempDir::new("prune");
        let root = temp.path().to_path_buf();
        let now = SystemTime::now();

        // Stage four files (expired + three live) under a store whose bound
        // never prunes them while staging; then reopen with the real bound.
        let staging = Store::open(root.clone(), [7; 32], [9; 32], u64::MAX).expect("open staging");
        let records = [
            record_with(16, 1),
            record_with(32, 2),
            record_with(48, 3),
            record_with(64, 4),
        ];
        let ages = [
            now - TTL - Duration::from_secs(60),
            now - Duration::from_secs(3_000),
            now - Duration::from_secs(2_000),
            now - Duration::from_secs(1_000),
        ];
        let mut paths = Vec::new();
        for ((record, key), age) in records.iter().zip(ages) {
            let path = key.path(&staging.key_root);
            checkpoint_file::write(&path, key, record).expect("stage write");
            set_mtime(&path, age);
            paths.push(path);
        }
        drop(staging);

        // Budget exactly fits the two newest live files; the expired file is
        // deleted by TTL, then the oldest live file by LRU.
        let middle = fs::metadata(&paths[2]).expect("stat middle").len();
        let newest = fs::metadata(&paths[3]).expect("stat newest").len();
        let limit = middle + newest;
        let store = Store::open(root, [7; 32], [9; 32], limit).expect("open store");
        store.prune();

        assert!(!paths[0].exists(), "expired checkpoint must be deleted");
        assert!(!paths[1].exists(), "oldest live checkpoint must be evicted");
        assert!(paths[2].exists(), "middle checkpoint must survive");
        assert!(paths[3].exists(), "newest checkpoint must survive");
        let counters = store.counters();
        assert_eq!(counters.expired, 1);
        assert_eq!(counters.evicted, 1);
    }
}
