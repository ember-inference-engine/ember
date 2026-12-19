//! The synthetic payload image and fixture carrier, moved out of `payload2/mod.rs` unchanged.
use super::*;

impl Drop for SyntheticPayload {
    fn drop(&mut self) {
        if let Some(index) = self.slot {
            unregister_temp_dir(index);
        }
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

impl SyntheticPayload {
    pub fn path(&self) -> &Path {
        &self.file
    }
}

/// How many created images the process-exit registry can address. A boot
/// normally owns one; past the cap the guard still removes on drop and the
/// startup sweep removes what a killed process left.
const MAX_REGISTERED_IMAGES: usize = 32;

/// A `PATH_MAX` directory path, including its NUL.
const MAX_TEMP_PATH: usize = 4096;

/// One registered `ember-payload2-*` directory.
///
/// `state` is 0 (free), 1 (being written), 2 (ready) or 3 (being removed).
/// The path is stored as atomics so [`cleanup_temp_payloads_signal_safe`] can
/// read it without a lock: registration writes the bytes before publishing
/// state 2, and a safe-context remover claims state 3 before it frees the slot.
struct TempSlot {
    state: AtomicU8,
    path: [AtomicU8; MAX_TEMP_PATH],
}

impl TempSlot {
    const fn new() -> Self {
        Self {
            state: AtomicU8::new(0),
            path: [const { AtomicU8::new(0) }; MAX_TEMP_PATH],
        }
    }

    #[cfg(unix)]
    fn path(&self) -> Option<PathBuf> {
        let mut bytes = Vec::new();
        for byte in &self.path {
            let byte = byte.load(Ordering::Relaxed);
            if byte == 0 {
                return (!bytes.is_empty())
                    .then(|| PathBuf::from(std::ffi::OsStr::from_bytes(&bytes)));
            }
            bytes.push(byte);
        }
        None
    }
}

#[cfg(unix)]
static TEMP_SLOTS: [TempSlot; MAX_REGISTERED_IMAGES] =
    [const { TempSlot::new() }; MAX_REGISTERED_IMAGES];

#[cfg(unix)]
fn register_temp_dir(dir: &Path) -> Option<usize> {
    let bytes = dir.as_os_str().as_bytes();
    if bytes.is_empty() || bytes.len() >= MAX_TEMP_PATH {
        return None;
    }
    for (index, slot) in TEMP_SLOTS.iter().enumerate() {
        if slot
            .state
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            continue;
        }
        for (at, byte) in bytes.iter().enumerate() {
            slot.path[at].store(*byte, Ordering::Relaxed);
        }
        slot.path[bytes.len()].store(0, Ordering::Relaxed);
        slot.state.store(2, Ordering::Release);
        return Some(index);
    }
    None
}

#[cfg(not(unix))]
fn register_temp_dir(_dir: &Path) -> Option<usize> {
    None
}

#[cfg(unix)]
fn unregister_temp_dir(index: usize) {
    let Some(slot) = TEMP_SLOTS.get(index) else {
        return;
    };
    let _ = slot
        .state
        .compare_exchange(2, 0, Ordering::AcqRel, Ordering::Acquire);
}

#[cfg(not(unix))]
fn unregister_temp_dir(_index: usize) {}

/// Remove every synthetic payload image this process still owns.
///
/// The CLI's `main` guard calls this on a normal return and while unwinding a
/// panic; the server's stop paths call it before `_exit`, which would otherwise
/// skip every destructor. The shared `Payload2` view lives in a process-static
/// cache, so its [`SyntheticPayload`] guard is not dropped at process exit:
/// this function is what removes the image then.
pub fn cleanup_temp_payloads() {
    #[cfg(unix)]
    for slot in &TEMP_SLOTS {
        if slot
            .state
            .compare_exchange(2, 3, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            continue;
        }
        if let Some(path) = slot.path() {
            let _ = std::fs::remove_dir_all(path);
        }
        slot.state.store(0, Ordering::Release);
    }
}

/// Remove the registered image directories from a signal handler.
///
/// `unlink(2)` and `rmdir(2)` are async-signal-safe; this allocates nothing and
/// takes no lock. It removes the two entries `temp_payload` creates: the
/// `payload.bin` file and the directory that holds it.
#[cfg(unix)]
pub fn cleanup_temp_payloads_signal_safe() {
    for slot in &TEMP_SLOTS {
        if slot.state.load(Ordering::Acquire) != 2 {
            continue;
        }
        let mut path = [0u8; MAX_TEMP_PATH + 16];
        let mut len = 0;
        while len < MAX_TEMP_PATH {
            let byte = slot.path[len].load(Ordering::Relaxed);
            if byte == 0 {
                break;
            }
            path[len] = byte;
            len += 1;
        }
        if len == 0 || len == MAX_TEMP_PATH {
            continue;
        }
        path[len] = 0;
        const SUFFIX: &[u8] = b"/payload.bin";
        path[len..len + SUFFIX.len()].copy_from_slice(SUFFIX);
        path[len + SUFFIX.len()] = 0;
        // SAFETY: `path` is a live stack buffer with a NUL at `len + SUFFIX.len()`,
        // so it is a valid C string for `unlink`; both calls only read it and
        // touch the named filesystem entries. The NUL at `len` is restored
        // before `rmdir` so it names the directory, not the file.
        unsafe {
            libc::unlink(path.as_ptr().cast());
            path[len] = 0;
            libc::rmdir(path.as_ptr().cast());
        }
    }
}

#[cfg(not(unix))]
pub fn cleanup_temp_payloads_signal_safe() {}

/// Remove `ember-payload2-<pid>-<n>` directories that have no live owner.
///
/// Only an exact name this module creates is considered, and only when the
/// directory is owned by this effective uid. A live owner is the exclusive
/// `flock` [`temp_payload`] holds on `payload.bin` for the image's lifetime,
/// not the pid: a container boot can reuse a pid, so a directory named with
/// the sweeping process's own pid is still stale when nothing holds its lock.
/// A different pid that is still alive keeps an unlocked directory, as a
/// fallback for a writer that predates the lock.
pub fn sweep_stale_temp_payloads() {
    #[cfg(unix)]
    sweep_stale_temp_payloads_in(&std::env::temp_dir());
}

#[cfg(unix)]
pub(super) fn sweep_stale_temp_payloads_in(root: &Path) {
    use std::os::unix::fs::MetadataExt;
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    let own_pid = std::process::id();
    // SAFETY: `geteuid` takes no argument and has no failure mode; it returns
    // this process's effective uid.
    let own_uid = unsafe { libc::geteuid() };
    for entry in entries.flatten() {
        let file_name = entry.file_name();
        let Some(name) = file_name.to_str() else {
            continue;
        };
        let Some(pid) = temp_dir_pid(name) else {
            continue;
        };
        let Ok(metadata) = std::fs::symlink_metadata(entry.path()) else {
            continue;
        };
        if !metadata.is_dir() || metadata.uid() != own_uid {
            continue;
        }
        match temp_dir_claim(&entry.path()) {
            Some(true) => continue,
            // An untestable lock is not evidence against a live writer. At the
            // pre-create call this process has no image of its own yet, so its
            // own pid cannot name a live directory and is safe to remove.
            None if pid != own_pid => continue,
            Some(false) | None => {}
        }
        // Keep a different live pid's unlocked directory: it may belong to a
        // writer from before the lock was introduced. A live directory of this
        // process holds the lock above and was already skipped.
        if pid != own_pid && pid_is_alive(pid) {
            continue;
        }
        let _ = std::fs::remove_dir_all(entry.path());
    }
}

/// Whether a directory's image is claimed by a live owner: `Some(true)` for a
/// held exclusive lock, `Some(false)` for a free one, and `None` when the lock
/// cannot be probed (an absent image or a filesystem that refuses `flock`).
#[cfg(unix)]
fn temp_dir_claim(dir: &Path) -> Option<bool> {
    use std::os::unix::fs::OpenOptionsExt;
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(dir.join("payload.bin"))
        .ok()?;
    // SAFETY: `file` is a live open descriptor for the duration of the call;
    // `flock` only reads the descriptor and sends no signal. A successful
    // nonblocking lock is released when `file` closes below.
    let result = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    if result == 0 {
        return Some(false);
    }
    match std::io::Error::last_os_error().raw_os_error() {
        Some(libc::EWOULDBLOCK) => Some(true),
        _ => None,
    }
}

/// Parse the pid from the exact `ember-payload2-<pid>-<n>` shape.
fn temp_dir_pid(name: &str) -> Option<u32> {
    let rest = name.strip_prefix("ember-payload2-")?;
    let (pid, sequence) = rest.split_once('-')?;
    if pid.is_empty() || sequence.is_empty() {
        return None;
    }
    if !pid.bytes().all(|b| b.is_ascii_digit()) || !sequence.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    // A counter that does not fit u64 is not one this module writes; leave the
    // directory alone rather than deleting a name we do not understand.
    sequence.parse::<u64>().ok()?;
    pid.parse().ok()
}

#[cfg(unix)]
fn pid_is_alive(pid: u32) -> bool {
    let Ok(pid) = libc::pid_t::try_from(pid) else {
        return true;
    };
    if pid <= 0 {
        return true;
    }
    // SAFETY: `kill(pid, 0)` performs POSIX's existence and permission check
    // for a signal; it sends no signal and dereferences no pointer.
    let result = unsafe { libc::kill(pid, 0) };
    if result == 0 {
        return true;
    }
    !matches!(
        std::io::Error::last_os_error().raw_os_error(),
        Some(libc::ESRCH)
    )
}

pub(super) static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);
static SWEPT_STALE: Once = Once::new();

/// Mark a newly created image as owned by this process until the returned
/// descriptor closes, or for as long as the [`SyntheticPayload`] holds it.
#[cfg(unix)]
pub(super) fn lock_payload_file(file: &File) -> Option<File> {
    let lock = file.try_clone().ok()?;
    // SAFETY: `lock` is a live open descriptor for the duration of the call;
    // `flock` only reads the descriptor and sends no signal. The nonblocking
    // lock belongs to the open file description the clone shares, so it stays
    // held while either descriptor is open.
    let result = unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    (result == 0).then_some(lock)
}

pub(super) fn temp_payload() -> Result<(SyntheticPayload, File)> {
    SWEPT_STALE.call_once(sweep_stale_temp_payloads);
    let mut last = None;
    for _ in 0..32 {
        let n = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("ember-payload2-{}-{}", std::process::id(), n));
        match std::fs::create_dir(&dir) {
            Ok(()) => {
                let file = dir.join("payload.bin");
                let f = match File::create(&file) {
                    Ok(f) => f,
                    Err(error) => {
                        let _ = std::fs::remove_dir_all(&dir);
                        return Err(error.into());
                    }
                };
                #[cfg(unix)]
                let lock = lock_payload_file(&f);
                let slot = register_temp_dir(&dir);
                return Ok((
                    SyntheticPayload {
                        dir,
                        file,
                        slot,
                        #[cfg(unix)]
                        _lock: lock,
                    },
                    f,
                ));
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => last = Some(e),
            Err(e) => return Err(e.into()),
        }
    }
    Err(Error::Container(format!(
        "could not create a temp directory for the payload image: {}",
        last.map(|e| e.to_string()).unwrap_or_default()
    )))
}

// ------------------------------------------------------------------ fixture API

/// Encode one payload-format-2 primary for tests and export tools.
///
/// This is deliberately small: it takes the already-serialized envelope,
/// location set and payload tensors and lays them out as a safetensors file.
#[doc(hidden)]
pub fn build_container(
    manifest: &[u8],
    locations: &[u8],
    derivations: Option<&[u8]>,
    payloads: &[(String, Vec<u8>)],
) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    let mut metadata = serde_json::Map::new();
    metadata.insert(
        "format".into(),
        serde_json::Value::String("flare-payload".into()),
    );
    header.insert("__metadata__".into(), serde_json::Value::Object(metadata));
    let mut data = Vec::new();
    let add = |name: &str,
               bytes: &[u8],
               header: &mut serde_json::Map<String, serde_json::Value>,
               data: &mut Vec<u8>| {
        let start = data.len() as u64;
        data.extend_from_slice(bytes);
        let end = data.len() as u64;
        header.insert(
            name.to_owned(),
            serde_json::json!({
                "dtype": "U8",
                "shape": [bytes.len()],
                "data_offsets": [start, end],
            }),
        );
    };
    add(MANIFEST, manifest, &mut header, &mut data);
    add(LOCATIONS, locations, &mut header, &mut data);
    if let Some(derivations) = derivations {
        add(DERIVATIONS, derivations, &mut header, &mut data);
    }
    for (name, bytes) in payloads {
        add(name, bytes, &mut header, &mut data);
    }
    let header = serde_json::to_vec(&header).expect("header");
    let mut out = Vec::new();
    out.extend_from_slice(&(header.len() as u64).to_le_bytes());
    out.extend_from_slice(&header);
    out.extend_from_slice(&data);
    out
}

/// The protobuf writers the tests (and any future exporter) share.
#[doc(hidden)]
pub mod wire {
    pub use crate::pb::{put_bytes, put_msg, put_str, put_u64, put_varint};
}

// Keep the helper imports used by the fixture builder honest.
#[allow(dead_code)]
fn _wire_helpers() {
    let mut out = Vec::new();
    put_u64(&mut out, 1, 2);
    put_bytes(&mut out, 2, b"x");
    put_str(&mut out, 3, "y");
}
