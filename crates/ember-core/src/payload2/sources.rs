//! Read sources and the shared payload digest cache.

use super::*;

// ------------------------------------------------------------------ payload IO

#[derive(Debug)]
pub(super) struct Source {
    /// Positional, unbuffered-read handle. The buffered header file is kept
    /// inside the reader for zstd streaming and for filesystems that refuse
    /// `O_DIRECT`.
    reader: crate::direct_io::DirectReader,
    layout: Arc<Layout>,
    /// File length at open time, so a structural check of a million planned
    /// steps costs hash lookups rather than a million metadata syscalls.
    len: u64,
}

impl Source {
    pub(super) fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path)?;
        let layout = Arc::new(container::read_header(&mut file)?);
        let len = file.metadata()?.len();
        let reader = crate::direct_io::DirectReader::open(path)?;
        Ok(Source {
            reader,
            layout,
            len,
        })
    }

    pub(super) fn open_with_layout(path: &Path, layout: Arc<Layout>) -> Result<Self> {
        let reader = crate::direct_io::DirectReader::open(path)?;
        let len = reader.buffered().metadata()?.len();
        Ok(Source {
            reader,
            layout,
            len,
        })
    }

    pub(super) fn read_exact_at(&mut self, offset: u64, out: &mut [u8]) -> Result<()> {
        self.reader
            .read_exact_at(offset, out)
            .map_err(|error| Error::Container(format!("payload read at {offset}: {error}")))
    }

    pub(super) fn read_chunk_at(&mut self, offset: u64, max_len: usize) -> Result<&[u8]> {
        self.reader
            .read_chunk_at(offset, max_len)
            .map_err(|error| Error::Container(format!("payload read at {offset}: {error}")))
    }

    pub(super) fn read_buffered_exact_at(&mut self, offset: u64, out: &mut [u8]) -> Result<()> {
        self.reader
            .read_buffered_exact_at(offset, out)
            .map_err(|error| Error::Container(format!("payload read at {offset}: {error}")))
    }
}

/// Whole-payload digest results for one open package.
///
/// A descriptor id is the SHA-256 of exactly the stored bytes its signed
/// declaration covers, so one successful check proves that payload for every
/// span that names it. The official loader pays this once per payload in its
/// "Verify stored data" phase (`helios/src/runtime_package/protection.rs::
/// verify_payload_ids`) and thereafter opens each executable resource by
/// authenticating only that resource's compressed chunk chain. A payload-2
/// boot that plans 10,244 module spans out of one `kernels` payload must do
/// the same: hashing the whole payload inside every partial-span
/// `verify_resource_stored` re-read it once per module.
#[derive(Debug, Default)]
pub(super) struct PayloadDigests {
    pub(super) state: Mutex<PayloadDigestState>,
    pub(super) ready: Condvar,
    /// Signals that a reader actually found an in-flight foreground owner.
    #[cfg(test)]
    pub(super) on_wait: Option<std::sync::mpsc::Sender<std::thread::ThreadId>>,
    /// Whole-payload hash calls started. A boot must start one per payload no
    /// matter how many module spans it serves (asserted by
    /// `module_spans_hash_the_shared_payload_once`).
    pub(super) hashes: AtomicUsize,
}

/// Maximum reusable streaming I/O buffer size per [`Sources`] handle set.
const IO_BUF_MAX: usize = 1 << 20;

/// Compressed resources up to this size are read once into [`Sources::scratch`],
/// chunk-authenticated in memory and zstd-decoded from that slice without a
/// second file read. Larger resources fall back to bounded streaming.
const SINGLE_PASS_RESOURCE_LIMIT: u64 = 16 << 20;

/// Cap on retained [`Sources::scratch`] capacity when a handle set returns to
/// the idle pool.
const IDLE_SCRATCH_CAP: usize = 2 << 20;

/// Reusable zstd streaming decoder context (`ZSTD_DCtx`), reset per frame with
/// `Operation::reinit()` so decoding thousands of module cubins allocates one
/// context per reader instead of one per resource.
struct ZstdDecoder(zstd::stream::raw::Decoder<'static>);

impl std::fmt::Debug for ZstdDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ZstdDecoder(..)")
    }
}

fn ensure_io_buf(io_buf: &mut Vec<u8>, needed: usize) -> &mut [u8] {
    let target = needed.clamp(1, IO_BUF_MAX);
    if io_buf.len() < target {
        io_buf.resize(target, 0);
    }
    &mut io_buf[..target]
}

fn read_buffered_up_to(
    buffered: &mut &File,
    dst: &mut [u8],
    pacing: Option<&VerifyPacing>,
    resource_id: u64,
) -> Result<usize> {
    let mut got = 0usize;
    while got < dst.len() {
        let take = (dst.len() - got).min(IO_BUF_MAX);
        let lease = pacing.map(|p| p.background_lease());
        let read = buffered.read(&mut dst[got..got + take]);
        drop(lease);
        match read {
            Ok(0) => break,
            Ok(n) => got += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => {
                return Err(Error::Container(format!(
                    "executable resource {resource_id} does not decode: {e}"
                )));
            }
        }
    }
    Ok(got)
}

fn decode_zstd_slice(
    zstd_slot: &mut Option<ZstdDecoder>,
    io_buf: &mut Vec<u8>,
    pacing: Option<&VerifyPacing>,
    resource: &Resource,
    compressed: &[u8],
    mut sink: impl FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    use zstd::stream::raw::{DParameter, Decoder, InBuffer, Operation, OutBuffer};
    let decoder = match zstd_slot.as_mut() {
        Some(existing) => {
            existing.0.reinit().map_err(|e| {
                Error::Container(format!(
                    "executable resource {} is not a zstd frame: {e}",
                    resource.resource_id
                ))
            })?;
            &mut existing.0
        }
        None => {
            let created = Decoder::new().map_err(|e| {
                Error::Container(format!(
                    "executable resource {} is not a zstd frame: {e}",
                    resource.resource_id
                ))
            })?;
            &mut zstd_slot.insert(ZstdDecoder(created)).0
        }
    };
    decoder
        .set_parameter(DParameter::WindowLogMax(23))
        .map_err(|e| {
            Error::Container(format!(
                "executable resource {} declares a zstd window larger than 8 MiB: {e}",
                resource.resource_id
            ))
        })?;
    let out_buf = ensure_io_buf(io_buf, IO_BUF_MAX);
    let mut input = InBuffer::around(compressed);
    let mut decoded = 0u64;
    let mut overlong = false;
    let mut finished_frame = false;
    while !overlong {
        let (hint, count) = {
            let mut output = OutBuffer::around(&mut out_buf[..]);
            let lease = pacing.map(|p| p.background_lease());
            let res = decoder.run(&mut input, &mut output);
            drop(lease);
            let hint = res.map_err(|e| {
                Error::Container(format!(
                    "executable resource {} does not decode: {e}",
                    resource.resource_id
                ))
            })?;
            (hint, output.pos())
        };
        if count > 0 {
            if let Some(p) = pacing {
                p.pace(count as u64);
            }
            decoded = decoded.saturating_add(count as u64);
            if decoded > resource.decoded_nbytes {
                overlong = true;
            }
            sink(&out_buf[..count])?;
        }
        if hint == 0 {
            finished_frame = true;
            break;
        }
        if count == 0 && input.pos() == compressed.len() {
            let mut empty = OutBuffer::around(&mut out_buf[..]);
            decoder.finish(&mut empty, false).map_err(|e| {
                Error::Container(format!(
                    "executable resource {} does not decode: {e}",
                    resource.resource_id
                ))
            })?;
            break;
        }
    }
    if !overlong && !finished_frame {
        return Err(Error::Container(format!(
            "executable resource {} does not decode: incomplete frame",
            resource.resource_id
        )));
    }
    if decoded != resource.decoded_nbytes {
        return Err(Error::Container(format!(
            "executable resource {} decodes to {} B; the manifest declares {} B",
            resource.resource_id,
            decoded.min(resource.decoded_nbytes + 1),
            resource.decoded_nbytes
        )));
    }
    Ok(())
}

/// Zero-copy single-pass zstd decode writing directly into `plain`'s
/// pre-reserved spare capacity (no intermediate 1 MiB `io_buf` allocation or
/// second memcpy), using a tiny stack probe buffer once `plain.len()` reaches
/// `resource.decoded_nbytes` so overlong frames are still rejected identically
/// to [`decode_zstd_slice`].
fn decode_zstd_slice_into_vec(
    zstd_slot: &mut Option<ZstdDecoder>,
    resource: &Resource,
    compressed: &[u8],
    plain: &mut Vec<u8>,
) -> Result<()> {
    use zstd::stream::raw::{DParameter, Decoder, InBuffer, Operation, OutBuffer};
    let decoder = match zstd_slot.as_mut() {
        Some(existing) => {
            existing.0.reinit().map_err(|e| {
                Error::Container(format!(
                    "executable resource {} is not a zstd frame: {e}",
                    resource.resource_id
                ))
            })?;
            &mut existing.0
        }
        None => {
            let created = Decoder::new().map_err(|e| {
                Error::Container(format!(
                    "executable resource {} is not a zstd frame: {e}",
                    resource.resource_id
                ))
            })?;
            &mut zstd_slot.insert(ZstdDecoder(created)).0
        }
    };
    decoder
        .set_parameter(DParameter::WindowLogMax(23))
        .map_err(|e| {
            Error::Container(format!(
                "executable resource {} declares a zstd window larger than 8 MiB: {e}",
                resource.resource_id
            ))
        })?;
    let target = resource.decoded_nbytes as usize;
    let mut input = InBuffer::around(compressed);
    let mut decoded = 0u64;
    let mut overlong = false;
    let mut finished_frame = false;
    let mut overlong_drain_cap = 0u64;
    while !overlong || decoded < overlong_drain_cap {
        let (hint, count) = if !overlong && plain.len() < target && plain.len() < plain.capacity() {
            let before = plain.len();
            let mut output = OutBuffer::around_pos(plain, before);
            let hint = decoder.run(&mut input, &mut output).map_err(|e| {
                Error::Container(format!(
                    "executable resource {} does not decode: {e}",
                    resource.resource_id
                ))
            })?;
            (hint, output.pos() - before)
        } else {
            let mut probe = [0u8; 4096];
            let mut output = OutBuffer::around(&mut probe[..]);
            let hint = decoder.run(&mut input, &mut output).map_err(|e| {
                Error::Container(format!(
                    "executable resource {} does not decode: {e}",
                    resource.resource_id
                ))
            })?;
            (hint, output.pos())
        };
        if count > 0 {
            let prev = decoded;
            decoded = decoded.saturating_add(count as u64);
            if !overlong && decoded > resource.decoded_nbytes {
                overlong = true;
                // Match `decode_zstd_slice`'s 1 MiB output window so an
                // overlong frame with a corrupt checksum still reports the
                // zstd decode error before the length mismatch, while bounding
                // work on a zip-bomb to at most one `IO_BUF_MAX` window in the
                // stack probe buffer.
                overlong_drain_cap =
                    (prev / IO_BUF_MAX as u64 + 1).saturating_mul(IO_BUF_MAX as u64);
            }
        }
        if hint == 0 {
            finished_frame = true;
            break;
        }
        if count == 0 && input.pos() == compressed.len() {
            let mut empty_buf = [0u8; 1];
            let mut empty = OutBuffer::around(&mut empty_buf[..]);
            decoder.finish(&mut empty, false).map_err(|e| {
                Error::Container(format!(
                    "executable resource {} does not decode: {e}",
                    resource.resource_id
                ))
            })?;
            break;
        }
    }
    if !overlong && !finished_frame {
        return Err(Error::Container(format!(
            "executable resource {} does not decode: incomplete frame",
            resource.resource_id
        )));
    }
    if decoded != resource.decoded_nbytes {
        return Err(Error::Container(format!(
            "executable resource {} decodes to {} B; the manifest declares {} B",
            resource.resource_id,
            decoded.min(resource.decoded_nbytes + 1),
            resource.decoded_nbytes
        )));
    }
    Ok(())
}

/// Witness window width in bytes (`crate::content::WITNESS_BYTES`).
const WITNESS_LEN: usize = crate::content::WITNESS_BYTES as usize;

/// Captures the v2.1 4 KiB prefix and suffix witnesses of a byte stream in a
/// single streaming pass so neither `verify_descriptor` nor full v2.1 slice
/// hashing needs to re-read the slice edges from disk.
pub(super) struct WitnessRing {
    prefix: [u8; WITNESS_LEN],
    prefix_len: usize,
    suffix: [u8; WITNESS_LEN],
    suffix_pos: usize,
    total: u64,
}

impl WitnessRing {
    pub(super) fn new() -> Self {
        Self {
            prefix: [0u8; WITNESS_LEN],
            prefix_len: 0,
            suffix: [0u8; WITNESS_LEN],
            suffix_pos: 0,
            total: 0,
        }
    }

    pub(super) fn update(&mut self, chunk: &[u8]) {
        if chunk.is_empty() {
            return;
        }
        if self.prefix_len < WITNESS_LEN {
            let take = (WITNESS_LEN - self.prefix_len).min(chunk.len());
            self.prefix[self.prefix_len..self.prefix_len + take].copy_from_slice(&chunk[..take]);
            self.prefix_len += take;
        }
        if chunk.len() >= WITNESS_LEN {
            self.suffix
                .copy_from_slice(&chunk[chunk.len() - WITNESS_LEN..]);
            self.suffix_pos = 0;
        } else {
            let first = (WITNESS_LEN - self.suffix_pos).min(chunk.len());
            self.suffix[self.suffix_pos..self.suffix_pos + first].copy_from_slice(&chunk[..first]);
            let rem = chunk.len() - first;
            if rem > 0 {
                self.suffix[..rem].copy_from_slice(&chunk[first..]);
            }
            self.suffix_pos = (self.suffix_pos + chunk.len()) % WITNESS_LEN;
        }
        self.total = self.total.saturating_add(chunk.len() as u64);
    }

    /// Finalize the `(prefix, suffix)` SHA-256 pair, reusing the already
    /// computed whole-stream `digest` when `total <= WITNESS_BYTES` (where
    /// prefix, suffix and whole slice are the exact same bytes).
    pub(super) fn finish_with_digest(&self, digest: [u8; 32]) -> ([u8; 32], [u8; 32]) {
        if self.total <= WITNESS_LEN as u64 {
            return (digest, digest);
        }
        let prefix = sha256(&self.prefix);
        let mut suffix_hasher = crate::crypto::FastSha256::new();
        suffix_hasher.update(&self.suffix[self.suffix_pos..]);
        suffix_hasher.update(&self.suffix[..self.suffix_pos]);
        (prefix, suffix_hasher.finalize())
    }
}

/// Optional cached `(prefix, suffix)` v2.1 witness pair captured during a
/// whole-payload verification pass.
pub(super) type WitnessPair = ([u8; 32], [u8; 32]);

#[derive(Debug, Default)]
pub(super) struct PayloadDigestState {
    /// `descriptor id -> (verified declared length, optional v2.1 witness)`.
    /// Keying by `Vec<u8>` lets cache hits probe with `&[u8]` without allocating.
    verified: HashMap<Vec<u8>, Vec<(u64, Option<WitnessPair>)>>,
    /// Keys a reader is currently hashing, and whether that owner is a
    /// foreground reader. Only a foreground owner can be waited on: it reads
    /// without the deferred pass's I/O lease and pacing, so it always makes
    /// progress. A paced owner may be parked behind a boot/request foreground
    /// hold or the shared I/O lease; waiting on it there deadlocks the reader
    /// that holds that hold or lease.
    in_flight: HashMap<(Vec<u8>, u64), bool>,
}

/// Removes a payload key from `in_flight` and wakes its waiters, including
/// when the hashing closure unwinds.
pub(super) struct InFlightOwner<'a> {
    digests: &'a PayloadDigests,
    key: (Vec<u8>, u64),
}

impl Drop for InFlightOwner<'_> {
    fn drop(&mut self) {
        let mut state = self
            .digests
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.in_flight.remove(&self.key);
        self.digests.ready.notify_all();
    }
}

impl PayloadDigests {
    /// Look up a verified `(descriptor id, declared length)` entry and return
    /// its cached v2.1 witness pair (if captured during the streaming pass).
    pub(super) fn verified_witness(&self, id: &[u8], size: u64) -> Option<Option<WitnessPair>> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .verified
            .get(id)
            .and_then(|entries| entries.iter().find(|(s, _)| *s == size).map(|(_, w)| *w))
    }

    /// Run `hash` once for `(id, size)` and share the verdict.
    ///
    /// A foreground reader waits for another foreground owner (it cannot be
    /// blocked behind the waiter). A paced (deferred-pass) owner is never
    /// waited on: during boot the pass is held off before it can read, and a
    /// foreground read holds the shared lease the pass needs, so a waiter
    /// could never be answered. A reader that meets a paced owner hashes the
    /// payload itself; that duplicates the read at most once per concurrent
    /// foreground reader (bounded by rank threads), never once per span.
    ///
    /// A failed hash is not recorded: a waiter that takes over re-runs it and
    /// returns its own error, so a corrupt payload is refused on every read
    /// rather than becoming readable after the first refusal.
    /// Back-compat test wrapper taking an owned `(id, size)` tuple.
    #[cfg(test)]
    pub(super) fn verify_once(
        &self,
        key: (Vec<u8>, u64),
        foreground: bool,
        hash: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        self.verify_once_ref(&key.0, key.1, foreground, || hash().map(|()| None))
    }

    pub(super) fn verify_once_ref(
        &self,
        id: &[u8],
        size: u64,
        foreground: bool,
        hash: impl FnOnce() -> Result<Option<WitnessPair>>,
    ) -> Result<()> {
        enum Role {
            Owner,
            CoOwner,
        }
        let mut key: Option<(Vec<u8>, u64)> = None;
        let role = loop {
            let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if state
                .verified
                .get(id)
                .is_some_and(|entries| entries.iter().any(|(s, _)| *s == size))
            {
                return Ok(());
            }
            let owned = key.get_or_insert_with(|| (id.to_vec(), size));
            match state.in_flight.get(owned).copied() {
                None => {
                    state.in_flight.insert(owned.clone(), foreground);
                    break Role::Owner;
                }
                Some(true) => {
                    #[cfg(test)]
                    if let Some(tx) = &self.on_wait {
                        let _ = tx.send(std::thread::current().id());
                    }
                    drop(self.ready.wait(state));
                }
                Some(false) => break Role::CoOwner,
            }
        };
        let key = key.expect("set before leaving the wait loop");
        let owner = matches!(role, Role::Owner).then(|| InFlightOwner {
            digests: self,
            key: key.clone(),
        });
        self.hashes.fetch_add(1, Ordering::Relaxed);
        let result = hash();
        match result {
            Ok(witness) => {
                {
                    let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
                    let entries = state.verified.entry(key.0).or_default();
                    match entries.iter_mut().find(|(s, _)| *s == key.1) {
                        Some((_, slot)) => {
                            if slot.is_none() {
                                *slot = witness;
                            }
                        }
                        None => entries.push((key.1, witness)),
                    }
                    self.ready.notify_all();
                }
                drop(owner);
                Ok(())
            }
            Err(error) => {
                drop(owner);
                Err(error)
            }
        }
    }
}

#[derive(Debug)]
pub(super) struct Sources {
    pub(super) root: PathBuf,
    pub(super) files: HashMap<String, Source>,
    /// Set only for the deferred byte pass. Every chunk takes the exclusive
    /// I/O lease (so no foreground read overlaps) and then paces the bytes it
    /// moved.
    pub(super) pacing: Option<Arc<VerifyPacing>>,
    /// The owning package's whole-payload digest memo. `None` for a bare
    /// handle set that no package owns; then every descriptor check hashes.
    pub(super) digests: Option<Arc<PayloadDigests>>,
    /// The owning package's prebuilt `payload_id -> locations index` map.
    location_index: Option<Arc<HashMap<Vec<u8>, usize>>>,
    /// Per-reader memo of whole-payload digests already verified under
    /// [`Self::digests`]; avoids locking the shared mutex on every module span.
    local_verified: HashMap<Vec<u8>, Vec<u64>>,
    /// Reusable streaming I/O and decode-output buffer (capped at 1 MiB).
    io_buf: Vec<u8>,
    /// Reusable compressed-resource buffer for single-pass verify + decode.
    scratch: Vec<u8>,
    /// Reusable zstd decoder context, lazily created on first decode.
    zstd: Option<ZstdDecoder>,
    /// Reads made by a worker handle set that a parallel pass later folded
    /// into its parent: the pass reports every byte it actually requested,
    /// not just the bytes the parent handle set read.
    extra: crate::direct_io::IoStats,
}

impl Sources {
    /// A bare handle set with no package-owned digest memo. Tests build one to
    /// check a single verification; every package reader uses
    /// [`Sources::new_with_digests_and_locations`].
    #[cfg(test)]
    pub(super) fn new(primary: &Path) -> Result<Self> {
        Self::open(primary, None, None, None, None)
    }

    /// A foreground handle set that shares its package's payload digests,
    /// location index and primary container layout.
    pub(super) fn new_with_digests_and_locations(
        primary: &Path,
        primary_layout: Arc<Layout>,
        digests: Arc<PayloadDigests>,
        location_index: Arc<HashMap<Vec<u8>, usize>>,
    ) -> Result<Self> {
        Self::open(
            primary,
            Some(primary_layout),
            None,
            Some(digests),
            Some(location_index),
        )
    }

    /// A handle set for the deferred pass: same reads, but every chunk yields
    /// to foreground boot/request I/O and is rate-limited.
    pub(super) fn new_background(
        primary: &Path,
        primary_layout: Arc<Layout>,
        pacing: Arc<VerifyPacing>,
        digests: Arc<PayloadDigests>,
        location_index: Arc<HashMap<Vec<u8>, usize>>,
    ) -> Result<Self> {
        Self::open(
            primary,
            Some(primary_layout),
            Some(pacing),
            Some(digests),
            Some(location_index),
        )
    }

    pub(super) fn open(
        primary: &Path,
        primary_layout: Option<Arc<Layout>>,
        pacing: Option<Arc<VerifyPacing>>,
        digests: Option<Arc<PayloadDigests>>,
        location_index: Option<Arc<HashMap<Vec<u8>, usize>>>,
    ) -> Result<Self> {
        let root = primary
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."))
            .to_path_buf();
        let mut out = Sources {
            root,
            files: HashMap::new(),
            pacing,
            digests,
            location_index,
            local_verified: HashMap::new(),
            io_buf: Vec::new(),
            scratch: Vec::new(),
            zstd: None,
            extra: crate::direct_io::IoStats::default(),
        };
        let source = match primary_layout {
            Some(layout) => Source::open_with_layout(primary, layout)?,
            None => Source::open(primary)?,
        };
        out.files.insert(String::new(), source);
        Ok(out)
    }

    pub(super) fn trim_idle_buffers(&mut self) {
        if self.scratch.capacity() > IDLE_SCRATCH_CAP {
            self.scratch = Vec::new();
        }
    }

    fn ensure_source(&mut self, name: &str) -> Result<()> {
        if !self.files.contains_key(name) {
            if name.is_empty() {
                return Err(Error::Container("empty payload source".into()));
            }
            if name.starts_with('/') || name.split('/').any(|p| p == "..") {
                return Err(Error::Container(format!(
                    "payload location {name:?} escapes the package directory"
                )));
            }
            let source = Source::open(&self.root.join(name))
                .map_err(|e| Error::Container(format!("payload file {name}: {e}")))?;
            self.files.insert(name.to_owned(), source);
        }
        Ok(())
    }

    pub(super) fn source(&mut self, name: &str) -> Result<&mut Source> {
        self.ensure_source(name)?;
        Ok(self.files.get_mut(name).unwrap())
    }

    pub(super) fn tensor_abs(&mut self, name: &str, tensor: &str) -> Result<Option<(u64, u64)>> {
        Ok(self.source(name)?.layout.tensor_abs(tensor))
    }

    fn find_location<'a>(&self, id: &[u8], locations: &'a [Location]) -> Option<&'a Location> {
        if let Some(index) = self.location_index.as_ref() {
            if let Some(&pos) = index.get(id) {
                if let Some(location) = locations.get(pos) {
                    if location.id == id {
                        return Some(location);
                    }
                }
            }
        }
        locations.iter().find(|l| l.id == id)
    }

    pub(super) fn resolve_slice<'a>(
        &mut self,
        slice: &PayloadSlice,
        descriptors: &BTreeMap<Vec<u8>, u64>,
        locations: &'a [Location],
    ) -> Result<(&'a str, u64, u64)> {
        let size = descriptors.get(&slice.payload_id).ok_or_else(|| {
            Error::Manifest(format!(
                "payload slice names {} which no descriptor describes",
                hex::encode(&slice.payload_id)
            ))
        })?;
        let end = slice
            .offset
            .checked_add(slice.nbytes)
            .ok_or_else(|| Error::Manifest("payload slice range overflows u64".into()))?;
        if end > *size {
            return Err(Error::Manifest(format!(
                "payload slice {} +{} (+{} B) exceeds the described {size} B",
                hex::encode(&slice.payload_id),
                slice.offset,
                slice.nbytes
            )));
        }
        let location = self
            .find_location(&slice.payload_id, locations)
            .ok_or_else(|| {
                Error::Manifest(format!(
                    "payload {} has no location",
                    hex::encode(&slice.payload_id)
                ))
            })?;
        let source = self.source(&location.file)?;
        let (offset, len) = source.layout.tensor_abs(&location.tensor).ok_or_else(|| {
            Error::Container(format!(
                "payload {} names tensor {:?} which the container does not hold",
                hex::encode(&slice.payload_id),
                location.tensor
            ))
        })?;
        if end > len {
            return Err(Error::Container(format!(
                "payload {} slice ends at {end} B but tensor {:?} holds {len} B",
                hex::encode(&slice.payload_id),
                location.tensor
            )));
        }
        let absolute = offset
            .checked_add(slice.offset)
            .ok_or_else(|| Error::Container("payload slice offset overflows u64".into()))?;
        Ok((location.file.as_str(), absolute, source.len))
    }

    /// Read one absolute physical span from a named source. This is the raw
    /// primitive behind [`StoredRun`] with no synthetic-image translation; the
    /// caller must only pass spans resolved from signed payload slices.
    pub(super) fn read_raw(&mut self, name: &str, offset: u64, out: &mut [u8]) -> Result<()> {
        self.source(name)?.read_exact_at(offset, out)
    }

    /// Aggregate reader counters over every open source, including the
    /// worker handle sets a parallel phase folded in with [`Self::absorb`].
    pub(super) fn io_stats(&self) -> crate::direct_io::IoStats {
        let mut total = self.extra;
        for source in self.files.values() {
            let stats = source.reader.io_stats();
            total.requested += stats.requested;
            total.fetched += stats.fetched;
        }
        total
    }

    /// Fold one worker handle set's read counters into this one. Only the
    /// counters move: the worker's open files are dropped.
    pub(super) fn absorb(&mut self, worker: &Sources) {
        let stats = worker.io_stats();
        self.extra.requested += stats.requested;
        self.extra.fetched += stats.fetched;
    }

    /// The SHA-256 (and optional cached v2.1 witness pair) of a whole stored
    /// payload, when this handle set already proved it. The descriptor id is
    /// that digest, so a caller that would otherwise re-read the whole slice
    /// for the content id can reuse both the digest and witness directly.
    ///
    /// Only a slice that covers exactly the descriptor (offset 0, full
    /// length) qualifies: a partial slice does not hash to the descriptor id.
    /// A memo miss returns `None` and the caller streams the bytes.
    pub(super) fn verified_whole_payload_with_witness(
        &self,
        slice: &PayloadSlice,
        descriptors: &BTreeMap<Vec<u8>, u64>,
    ) -> Option<([u8; 32], Option<WitnessPair>)> {
        let digests = self.digests.as_ref()?;
        let size = *descriptors.get(&slice.payload_id)?;
        if slice.offset != 0 || slice.nbytes != size {
            return None;
        }
        let witness = digests.verified_witness(&slice.payload_id, size)?;
        let digest = slice.payload_id.as_slice().try_into().ok()?;
        Some((digest, witness))
    }

    /// Count how many slices in `slices` will require disk I/O during a full
    /// (no-table) v2.1 recomputation, taking one lock on [`PayloadDigests`].
    pub(super) fn uncached_v21_slice_count<'a>(
        &self,
        slices: impl IntoIterator<Item = &'a PayloadSlice>,
        descriptors: &BTreeMap<Vec<u8>, u64>,
    ) -> usize {
        let Some(digests) = self.digests.as_ref() else {
            return slices.into_iter().count();
        };
        let state = digests
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        slices
            .into_iter()
            .filter(|slice| {
                let Some(&size) = descriptors.get(&slice.payload_id) else {
                    return true;
                };
                if slice.offset != 0 || slice.nbytes != size || slice.payload_id.len() != 32 {
                    return true;
                }
                !state
                    .verified
                    .get(&slice.payload_id)
                    .is_some_and(|entries| entries.iter().any(|(s, w)| *s == size && w.is_some()))
            })
            .count()
    }

    #[cfg(test)]
    pub(super) fn locate(
        &mut self,
        slice: &PayloadSlice,
        descriptors: &BTreeMap<Vec<u8>, u64>,
        locations: &[Location],
    ) -> Result<(String, u64)> {
        let (file, offset, _) = self.resolve_slice(slice, descriptors, locations)?;
        Ok((file.to_owned(), offset))
    }

    /// Validate a descriptor's declared extent against the container header and
    /// the file's real length, returning the declared byte length. No payload
    /// byte is read.
    pub(super) fn check_descriptor_layout(
        &mut self,
        id: &[u8],
        descriptors: &BTreeMap<Vec<u8>, u64>,
        locations: &[Location],
    ) -> Result<u64> {
        let size = *descriptors.get(id).ok_or_else(|| {
            Error::Manifest(format!(
                "payload slice names {} which no descriptor describes",
                hex::encode(id)
            ))
        })?;
        if size == 0 {
            return Err(Error::Manifest(format!(
                "payload {} declares a zero-length stored extent",
                hex::encode(id)
            )));
        }
        let location = self.find_location(id, locations).ok_or_else(|| {
            Error::Manifest(format!("payload {} has no location", hex::encode(id)))
        })?;
        let source = self.source(&location.file)?;
        let (offset, len) = source.layout.tensor_abs(&location.tensor).ok_or_else(|| {
            Error::Container(format!(
                "payload {} names tensor {:?} which the container does not hold",
                hex::encode(id),
                location.tensor
            ))
        })?;
        if size > len {
            return Err(Error::Container(format!(
                "payload {} is described as {size} B but tensor {:?} holds {len} B",
                hex::encode(id),
                location.tensor
            )));
        }
        let file_len = source.len;
        let tensor_end = offset.checked_add(len).ok_or_else(|| {
            Error::Container("payload tensor extent overflows the file address space".into())
        })?;
        if tensor_end > file_len {
            return Err(Error::Container(format!(
                "payload file {:?} holds {file_len} B but tensor {:?} ends at {tensor_end} B \
                 (truncated package?)",
                location.file, location.tensor
            )));
        }
        Ok(size)
    }

    /// Validate one slice's range against its descriptor, tensor and the real
    /// file length. No payload byte is read.
    pub(super) fn check_slice_layout(
        &mut self,
        slice: &PayloadSlice,
        descriptors: &BTreeMap<Vec<u8>, u64>,
        locations: &[Location],
    ) -> Result<()> {
        let (name, absolute, file_len) = self.resolve_slice(slice, descriptors, locations)?;
        let end = absolute.checked_add(slice.nbytes).ok_or_else(|| {
            Error::Container("payload slice ends past the file address space".into())
        })?;
        if end > file_len {
            return Err(Error::Container(format!(
                "payload file {name:?} holds {file_len} B but the slice ends at {end} B \
                 (truncated package?)"
            )));
        }
        Ok(())
    }

    /// Validate one slice against a descriptor whose layout was already proved
    /// by [`Self::check_descriptor_layout`]: because `size <= tensor_len` and
    /// `tensor_offset + tensor_len <= file_len` already hold, checking
    /// `slice.offset + slice.nbytes <= size` proves the slice lies inside both
    /// the tensor and the backing file.
    pub(super) fn check_slice_against_checked_descriptor(
        slice: &PayloadSlice,
        described_size: u64,
    ) -> Result<()> {
        let end = slice
            .offset
            .checked_add(slice.nbytes)
            .ok_or_else(|| Error::Manifest("payload slice range overflows u64".into()))?;
        if end > described_size {
            return Err(Error::Manifest(format!(
                "payload slice {} +{} (+{} B) exceeds the described {described_size} B",
                hex::encode(&slice.payload_id),
                slice.offset,
                slice.nbytes
            )));
        }
        Ok(())
    }

    /// Copy a sub-range of one stored slice into `out`: the direct read path,
    /// with no intermediate image.
    pub(super) fn copy_slice_range(
        &mut self,
        slice: &PayloadSlice,
        descriptors: &BTreeMap<Vec<u8>, u64>,
        locations: &[Location],
        delta: u64,
        out: &mut [u8],
    ) -> Result<()> {
        let out_len = out.len() as u64;
        let end = delta
            .checked_add(out_len)
            .ok_or_else(|| Error::Manifest("payload slice sub-range overflows u64".into()))?;
        if end > slice.nbytes {
            return Err(Error::Manifest(format!(
                "payload slice sub-range +{delta} (+{out_len} B) exceeds the slice's {} B",
                slice.nbytes
            )));
        }
        let (name, absolute, _) = self.resolve_slice(slice, descriptors, locations)?;
        let source = self.source(name)?;
        let start = absolute
            .checked_add(delta)
            .ok_or_else(|| Error::Manifest("payload slice offset overflows u64".into()))?;
        source.read_exact_at(start, out)
    }

    /// Copy a small sub-range of one stored slice into `out` via the buffered
    /// handle while accounting into [`Self::io_stats`] and obeying background
    /// pacing. Used for 4 KiB v2.1 witness windows (matching the buffered span
    /// read in [`Self::verify_and_decode_resource`]) so read-only admission
    /// hits the page cache instead of issuing two unaligned `O_DIRECT` block
    /// transfers per slice.
    pub(super) fn copy_slice_range_buffered(
        &mut self,
        slice: &PayloadSlice,
        descriptors: &BTreeMap<Vec<u8>, u64>,
        locations: &[Location],
        delta: u64,
        out: &mut [u8],
    ) -> Result<()> {
        let out_len = out.len() as u64;
        let end = delta
            .checked_add(out_len)
            .ok_or_else(|| Error::Manifest("payload slice sub-range overflows u64".into()))?;
        if end > slice.nbytes {
            return Err(Error::Manifest(format!(
                "payload slice sub-range +{delta} (+{out_len} B) exceeds the slice's {} B",
                slice.nbytes
            )));
        }
        let (name, absolute, _) = self.resolve_slice(slice, descriptors, locations)?;
        self.ensure_source(name)?;
        let start = absolute
            .checked_add(delta)
            .ok_or_else(|| Error::Manifest("payload slice offset overflows u64".into()))?;
        let pacing = self.pacing.as_deref();
        let source = self.files.get_mut(name).unwrap();
        let lease = pacing.map(|pacing| pacing.background_lease());
        source.read_buffered_exact_at(start, out)?;
        drop(lease);
        if let Some(pacing) = pacing {
            pacing.pace(out_len);
        }
        Ok(())
    }

    /// Re-hash one complete stored payload and compare it with its signed
    /// descriptor id. A payload larger than memory is streamed in 1 MiB
    /// chunks; the hash covers exactly the descriptor's declared length.
    ///
    /// The verdict is memoized per `(id, declared length)` for the life of the
    /// handle set's package: the first caller hashes the payload, every later
    /// caller (the next module span, another rank, the deferred pass) reuses
    /// it. This is the official loader's split — each payload is hashed once
    /// during "Verify stored data", then each executable resource is opened
    /// through its own compressed chunk chain. Only the digest is retained, so
    /// a payload larger than RAM still streams in bounded chunks.
    pub(super) fn verify_descriptor(
        &mut self,
        id: &[u8],
        descriptors: &BTreeMap<Vec<u8>, u64>,
        locations: &[Location],
    ) -> Result<()> {
        let size = *descriptors.get(id).ok_or_else(|| {
            Error::Manifest(format!(
                "payload slice names {} which no descriptor describes",
                hex::encode(id)
            ))
        })?;
        // Fast path: this reader already observed `(id, size)` proved under the
        // owning package's monotonic `PayloadDigests` memo. Only validate the
        // location exists (O(1)) without locking `PayloadDigests` or re-reading.
        if self.digests.is_some()
            && self
                .local_verified
                .get(id)
                .is_some_and(|sizes| sizes.contains(&size))
            && self.find_location(id, locations).is_some()
        {
            return Ok(());
        }
        let location = self.find_location(id, locations).ok_or_else(|| {
            Error::Manifest(format!("payload {} has no location", hex::encode(id)))
        })?;
        self.ensure_source(&location.file)?;
        let source = self.files.get_mut(&location.file).unwrap();
        let (offset, len) = source.layout.tensor_abs(&location.tensor).ok_or_else(|| {
            Error::Container(format!(
                "payload {} names tensor {:?} which the container does not hold",
                hex::encode(id),
                location.tensor
            ))
        })?;
        if size > len {
            return Err(Error::Container(format!(
                "payload {} is described as {size} B but tensor {:?} holds {len} B",
                hex::encode(id),
                location.tensor
            )));
        }
        let pacing = self.pacing.as_deref();
        let hash = |source: &mut Source| -> Result<WitnessPair> {
            let mut hasher = crate::crypto::FastSha256::new();
            let mut witness = WitnessRing::new();
            let mut remaining = size;
            while remaining > 0 {
                let want = usize::try_from(remaining)
                    .unwrap_or(usize::MAX)
                    .min(IO_BUF_MAX);
                let lease = pacing.map(|pacing| pacing.background_lease());
                let chunk = source.read_chunk_at(offset + (size - remaining), want)?;
                drop(lease);
                let take = chunk.len();
                hasher.update(chunk);
                witness.update(chunk);
                if let Some(pacing) = pacing {
                    pacing.pace(take as u64);
                }
                remaining -= take as u64;
            }
            let actual: [u8; 32] = hasher.finalize();
            if actual.as_slice() != id {
                return Err(Error::Crypto(format!(
                    "payload {} content verification failed: stored bytes hash to {}",
                    hex::encode(id),
                    hex::encode(actual)
                )));
            }
            Ok(witness.finish_with_digest(actual))
        };
        match self.digests.as_ref() {
            Some(digests) => {
                // A handle set with pacing belongs to the deferred pass; only
                // it can be parked behind a boot/request foreground hold.
                let foreground = pacing.is_none();
                digests.verify_once_ref(id, size, foreground, || hash(source).map(Some))?;
                let sizes = self.local_verified.entry(id.to_vec()).or_default();
                if !sizes.contains(&size) {
                    sizes.push(size);
                }
                Ok(())
            }
            None => {
                hash(source)?;
                Ok(())
            }
        }
    }

    pub(super) fn copy_slice(
        &mut self,
        slice: &PayloadSlice,
        descriptors: &BTreeMap<Vec<u8>, u64>,
        locations: &[Location],
        out: &mut File,
    ) -> Result<()> {
        let (name, absolute, _) = self.resolve_slice(slice, descriptors, locations)?;
        let source = self.source(name)?;
        source
            .reader
            .copy_to(absolute, slice.nbytes, out)
            .map_err(|error| Error::Container(format!("payload copy at {absolute}: {error}")))
    }

    pub(super) fn copy_slice_into(
        &mut self,
        slice: &PayloadSlice,
        descriptors: &BTreeMap<Vec<u8>, u64>,
        locations: &[Location],
        out: &mut Vec<u8>,
    ) -> Result<()> {
        let (name, absolute, _) = self.resolve_slice(slice, descriptors, locations)?;
        self.ensure_source(name)?;
        let pacing = self.pacing.as_deref();
        let source = self.files.get_mut(name).unwrap();
        let len = usize::try_from(slice.nbytes).map_err(|_| {
            Error::Container("payload slice is wider than the host address space".into())
        })?;
        out.try_reserve_exact(len).map_err(|e| {
            Error::Container(format!("cannot allocate {len} B for a payload asset: {e}"))
        })?;
        out.resize(len, 0);
        let lease = pacing.map(|pacing| pacing.background_lease());
        source.read_exact_at(absolute, out)?;
        drop(lease);
        if let Some(pacing) = pacing {
            pacing.pace(len as u64);
        }
        Ok(())
    }

    /// Bounds shared by every executable-resource consumer: the fixed chunk
    /// size, the in-memory decoded/stored limits and the committed chunk
    /// count. Streaming and in-memory verification refuse the same packages
    /// by the same names.
    pub(super) fn resource_bounds(&self, resource: &Resource) -> Result<()> {
        if resource.chunk_nbytes as usize != MAX_CHUNK {
            return Err(Error::Manifest(format!(
                "executable resource {} uses chunk size {} (this reader requires {MAX_CHUNK})",
                resource.resource_id, resource.chunk_nbytes
            )));
        }
        if resource.decoded_nbytes == 0 || resource.decoded_nbytes > MAX_RESOURCE_IN_MEMORY {
            return Err(Error::Manifest(format!(
                "executable resource {} declares {} decoded bytes; this reader materializes \
                 between 1 and {MAX_RESOURCE_IN_MEMORY} B",
                resource.resource_id, resource.decoded_nbytes
            )));
        }
        if resource.stored.nbytes == 0 || resource.stored.nbytes > MAX_RESOURCE_IN_MEMORY {
            return Err(Error::Manifest(format!(
                "executable resource {} stores {} B; in-memory resources are limited to \
                 {MAX_RESOURCE_IN_MEMORY} B",
                resource.resource_id, resource.stored.nbytes
            )));
        }
        let chunks = resource.stored.nbytes.div_ceil(MAX_CHUNK as u64);
        if resource.chunk_sha256.len() as u64 != chunks {
            return Err(Error::Manifest(format!(
                "executable resource {} commits to {} chunk(s) but stores {chunks}",
                resource.resource_id,
                resource.chunk_sha256.len()
            )));
        }
        Ok(())
    }

    /// Stream one stored slice in bounded chunks. The sink sees the slice's
    /// exact bytes in order; nothing is held in memory.
    pub(super) fn for_each_slice_chunk(
        &mut self,
        slice: &PayloadSlice,
        descriptors: &BTreeMap<Vec<u8>, u64>,
        locations: &[Location],
        mut sink: impl FnMut(&[u8]) -> Result<()>,
    ) -> Result<()> {
        let (name, absolute, _) = self.resolve_slice(slice, descriptors, locations)?;
        self.ensure_source(name)?;
        let pacing = self.pacing.as_deref();
        let source = self.files.get_mut(name).unwrap();
        let mut remaining = slice.nbytes;
        while remaining > 0 {
            let want = usize::try_from(remaining)
                .unwrap_or(usize::MAX)
                .min(IO_BUF_MAX);
            let lease = pacing.map(|pacing| pacing.background_lease());
            let chunk = source.read_chunk_at(absolute + (slice.nbytes - remaining), want)?;
            drop(lease);
            let take = chunk.len();
            sink(chunk)?;
            if let Some(pacing) = pacing {
                pacing.pace(take as u64);
            }
            remaining -= take as u64;
        }
        Ok(())
    }

    /// Authenticate one executable resource's stored bytes by streaming:
    /// every compressed chunk digest, then (when `verify_whole_payload` or
    /// the resource spans the entire descriptor) the signed payload descriptor
    /// the chain must bind to. No byte is retained and nothing is decoded here.
    fn verify_resource_stored(
        &mut self,
        resource: &Resource,
        descriptors: &BTreeMap<Vec<u8>, u64>,
        locations: &[Location],
        verify_whole_payload: bool,
    ) -> Result<()> {
        self.resource_bounds(resource)?;
        // The whole-payload digest is accumulated over the same streamed
        // chunk reads when the chain covers exactly one descriptor. A partial
        // span asks the package-wide memo to hash the complete payload once;
        // every later module span reuses that verdict, so the digest costs one
        // pass per boot instead of one pass per module. On a warm/sealed
        // receipt boot (`verify_whole_payload == false`), the receipt already
        // proved every stored payload descriptor, so only the resource's own
        // signed chunk chain is hashed.
        let whole = descriptors
            .get(&resource.stored.payload_id)
            .copied()
            .unwrap_or(0);
        let whole_payload = resource.stored.offset == 0 && whole == resource.stored.nbytes;
        let single_chunk_whole = whole_payload && resource.chunk_sha256.len() == 1;
        let mut whole_hasher: Option<crate::crypto::FastSha256> = None;
        let mut first_chunk_digest = [0u8; 32];
        let (name, base_absolute, _) =
            self.resolve_slice(&resource.stored, descriptors, locations)?;
        self.ensure_source(name)?;
        let mut cursor = 0usize;
        for (index, expected) in resource.chunk_sha256.iter().enumerate() {
            let count = (resource.stored.nbytes as usize - cursor).min(MAX_CHUNK);
            let mut chunk_hasher = crate::crypto::FastSha256::new();
            let chunk_start = base_absolute
                .checked_add(cursor as u64)
                .ok_or_else(|| Error::Container("payload slice offset overflows u64".into()))?;
            let pacing = self.pacing.as_deref();
            let source = self.files.get_mut(name).unwrap();
            let mut remaining = count;
            while remaining > 0 {
                let want = remaining.min(IO_BUF_MAX);
                let lease = pacing.map(|pacing| pacing.background_lease());
                let chunk = source.read_chunk_at(chunk_start + (count - remaining) as u64, want)?;
                drop(lease);
                let take = chunk.len();
                chunk_hasher.update(chunk);
                if let Some(hasher) = whole_hasher.as_mut() {
                    hasher.update(chunk);
                }
                if let Some(pacing) = pacing {
                    pacing.pace(take as u64);
                }
                remaining -= take;
            }
            // On chunk 0 of a multi-chunk whole payload, clone the pre-padding
            // compression state into `whole_hasher` instead of hashing chunk 0 twice.
            if index == 0 && whole_payload && !single_chunk_whole {
                whole_hasher = Some(chunk_hasher.clone());
            }
            let actual: [u8; 32] = chunk_hasher.finalize();
            if actual != *expected {
                return Err(Error::Container(format!(
                    "executable resource {}: chunk {index} sha256 mismatch \
                     (expected {}, got {})",
                    resource.resource_id,
                    hex::encode(expected),
                    hex::encode(actual)
                )));
            }
            if single_chunk_whole {
                first_chunk_digest = actual;
            }
            cursor += count;
        }
        if whole_payload {
            let actual = if single_chunk_whole {
                first_chunk_digest
            } else {
                whole_hasher.expect("set above").finalize()
            };
            if actual.as_slice() != resource.stored.payload_id.as_slice() {
                return Err(Error::Crypto(format!(
                    "payload {} content verification failed: stored bytes hash to {}",
                    hex::encode(&resource.stored.payload_id),
                    hex::encode(actual)
                )));
            }
        } else if verify_whole_payload {
            self.verify_descriptor(&resource.stored.payload_id, descriptors, locations)?;
        }
        Ok(())
    }

    /// Decode one executable resource's single zstd frame in bounded chunks.
    /// The sink receives the plaintext in order; the decoded length is
    /// compared with the signed declaration after the frame ends.
    pub(super) fn decode_resource_chunks(
        &mut self,
        resource: &Resource,
        descriptors: &BTreeMap<Vec<u8>, u64>,
        locations: &[Location],
        mut sink: impl FnMut(&[u8]) -> Result<()>,
    ) -> Result<()> {
        self.resource_bounds(resource)?;
        let (name, absolute, _) = self.resolve_slice(&resource.stored, descriptors, locations)?;
        self.ensure_source(name)?;
        // One complete frame, bounded back-reference window (upstream's
        // COMPRESSION_LEVEL/window_log contract). Concatenated frames and
        // oversized windows are decoder errors rather than accepted input.
        // Uses the buffered handle (never advancing DirectReader's io_stats)
        // and reuses `self.scratch` + `self.zstd` for resources up to 16 MiB.
        if resource.stored.nbytes <= SINGLE_PASS_RESOURCE_LIMIT {
            let stored_len = resource.stored.nbytes as usize;
            self.scratch.resize(stored_len, 0);
            let got = {
                let pacing = self.pacing.as_deref();
                let source = self.files.get_mut(name).unwrap();
                let mut buffered = source.reader.buffered();
                buffered.seek(SeekFrom::Start(absolute))?;
                read_buffered_up_to(
                    &mut buffered,
                    &mut self.scratch[..stored_len],
                    pacing,
                    resource.resource_id,
                )?
            };
            return decode_zstd_slice(
                &mut self.zstd,
                &mut self.io_buf,
                self.pacing.as_deref(),
                resource,
                &self.scratch[..got],
                sink,
            );
        }
        let pacing = self.pacing.as_deref();
        let source = self.files.get_mut(name).unwrap();
        let mut buffered = source.reader.buffered();
        buffered.seek(SeekFrom::Start(absolute))?;
        let reader = (&mut buffered).take(resource.stored.nbytes);
        let mut decoder = zstd::stream::read::Decoder::new(reader).map_err(|e| {
            Error::Container(format!(
                "executable resource {} is not a zstd frame: {e}",
                resource.resource_id
            ))
        })?;
        decoder = decoder.single_frame();
        decoder.window_log_max(23).map_err(|e| {
            Error::Container(format!(
                "executable resource {} declares a zstd window larger than 8 MiB: {e}",
                resource.resource_id
            ))
        })?;
        let buffer = ensure_io_buf(&mut self.io_buf, IO_BUF_MAX);
        let mut decoded = 0u64;
        let mut overlong = false;
        while !overlong {
            let lease = pacing.map(|pacing| pacing.background_lease());
            let read = decoder.read(buffer);
            drop(lease);
            match read {
                Ok(0) => break,
                Ok(count) => {
                    if let Some(pacing) = pacing {
                        pacing.pace(count as u64);
                    }
                    decoded = decoded.saturating_add(count as u64);
                    if decoded > resource.decoded_nbytes {
                        overlong = true;
                    }
                    sink(&buffer[..count])?;
                }
                Err(e) => {
                    return Err(Error::Container(format!(
                        "executable resource {} does not decode: {e}",
                        resource.resource_id
                    )))
                }
            }
        }
        if decoded != resource.decoded_nbytes {
            return Err(Error::Container(format!(
                "executable resource {} decodes to {} B; the manifest declares {} B",
                resource.resource_id,
                decoded.min(resource.decoded_nbytes + 1),
                resource.decoded_nbytes
            )));
        }
        Ok(())
    }

    /// Single-pass verify + decode for an executable resource: reads stored
    /// bytes once into [`Self::scratch`] via `read_exact_at`, verifies every
    /// compressed chunk digest and the signed payload descriptor, then decodes
    /// the single zstd frame from memory using the reused decoder context.
    /// Read and authenticate a resource fitting inside `SINGLE_PASS_RESOURCE_LIMIT`
    /// into `self.scratch[..stored_len]`, verifying every signed chunk digest
    /// and (when required) the payload descriptor before returning `stored_len`.
    fn read_and_verify_resource_into_scratch(
        &mut self,
        resource: &Resource,
        descriptors: &BTreeMap<Vec<u8>, u64>,
        locations: &[Location],
        verify_whole_payload: bool,
    ) -> Result<usize> {
        self.resource_bounds(resource)?;
        let (name, absolute, _) = self.resolve_slice(&resource.stored, descriptors, locations)?;
        self.ensure_source(name)?;
        let stored_len = resource.stored.nbytes as usize;
        // Grow `scratch` only past its high-water mark so repeated cubin/graph
        // reads never pay a redundant zero-fill pass before `pread` overwrites
        // every byte of `0..stored_len`.
        if self.scratch.len() < stored_len {
            self.scratch.resize(stored_len, 0);
        }
        let whole = descriptors
            .get(&resource.stored.payload_id)
            .copied()
            .unwrap_or(0);
        let whole_payload = resource.stored.offset == 0 && whole == resource.stored.nbytes;
        let single_chunk_whole = whole_payload && resource.chunk_sha256.len() == 1;

        // Unpaced multi-chunk resources (>= 2 chunks, up to 16 MiB):
        // Authenticate chunk 0 first so a tampered first chunk fails closed
        // without reading chunk 1+, then read the remaining chunks in one
        // contiguous read and verify chunks 1..N (via 8-way AVX2 multi-buffer /
        // parallel workers) concurrently with resuming the whole-payload hasher
        // from chunk 0's cloned pre-padding state.
        if self.pacing.is_none() && resource.chunk_sha256.len() >= 2 {
            let c0_len = stored_len.min(MAX_CHUNK);
            {
                let source = self.files.get_mut(name).unwrap();
                source.read_buffered_exact_at(absolute, &mut self.scratch[..c0_len])?;
            }
            let mut h0 = crate::crypto::FastSha256::new();
            h0.update(&self.scratch[..c0_len]);
            let whole_prefix = whole_payload.then(|| h0.clone());
            let actual0 = h0.finalize();
            let expected0 = &resource.chunk_sha256[0];
            if actual0 != *expected0 {
                return Err(Error::Container(format!(
                    "executable resource {}: chunk 0 sha256 mismatch \
                     (expected {}, got {})",
                    resource.resource_id,
                    hex::encode(expected0),
                    hex::encode(actual0)
                )));
            }
            {
                let pos = absolute
                    .checked_add(c0_len as u64)
                    .ok_or_else(|| Error::Container("payload read offset overflows u64".into()))?;
                let source = self.files.get_mut(name).unwrap();
                source.read_buffered_exact_at(pos, &mut self.scratch[c0_len..stored_len])?;
            }
            let tail = &self.scratch[c0_len..stored_len];
            let chunk_slices: Vec<&[u8]> = tail.chunks(MAX_CHUNK).collect();
            let (chunk_digests, whole_digest) = crate::crypto::sha256_chunks_and_whole_resumed(
                &chunk_slices,
                whole_prefix.map(|prefix| (prefix, tail)),
            );
            for (offset_idx, (expected, actual)) in resource.chunk_sha256[1..]
                .iter()
                .zip(chunk_digests.iter())
                .enumerate()
            {
                let index = offset_idx + 1;
                if actual != expected {
                    return Err(Error::Container(format!(
                        "executable resource {}: chunk {index} sha256 mismatch \
                         (expected {}, got {})",
                        resource.resource_id,
                        hex::encode(expected),
                        hex::encode(actual)
                    )));
                }
            }
            if whole_payload {
                let actual = whole_digest.expect("whole digest computed when whole_payload");
                if actual.as_slice() != resource.stored.payload_id.as_slice() {
                    return Err(Error::Crypto(format!(
                        "payload {} content verification failed: stored bytes hash to {}",
                        hex::encode(&resource.stored.payload_id),
                        hex::encode(actual)
                    )));
                }
            } else if verify_whole_payload {
                self.verify_descriptor(&resource.stored.payload_id, descriptors, locations)?;
            }
            return Ok(stored_len);
        }

        let mut whole_hasher =
            (whole_payload && !single_chunk_whole).then(crate::crypto::FastSha256::new);
        let mut first_chunk_digest = [0u8; 32];
        let mut cursor = 0usize;
        for (index, expected) in resource.chunk_sha256.iter().enumerate() {
            let count = (stored_len - cursor).min(MAX_CHUNK);
            {
                let pacing = self.pacing.as_deref();
                let source = self.files.get_mut(name).unwrap();
                let chunk_dst = &mut self.scratch[cursor..cursor + count];
                if let Some(pacing) = pacing {
                    let mut chunk_pos = 0usize;
                    while chunk_pos < count {
                        let take = (count - chunk_pos).min(IO_BUF_MAX);
                        let pos = absolute
                            .checked_add((cursor + chunk_pos) as u64)
                            .ok_or_else(|| {
                                Error::Container("payload read offset overflows u64".into())
                            })?;
                        let lease = pacing.background_lease();
                        source.read_buffered_exact_at(
                            pos,
                            &mut chunk_dst[chunk_pos..chunk_pos + take],
                        )?;
                        drop(lease);
                        pacing.pace(take as u64);
                        chunk_pos += take;
                    }
                } else {
                    let pos = absolute.checked_add(cursor as u64).ok_or_else(|| {
                        Error::Container("payload read offset overflows u64".into())
                    })?;
                    source.read_buffered_exact_at(pos, chunk_dst)?;
                }
            }
            let chunk = &self.scratch[cursor..cursor + count];
            let actual = sha256(chunk);
            if actual != *expected {
                return Err(Error::Container(format!(
                    "executable resource {}: chunk {index} sha256 mismatch \
                     (expected {}, got {})",
                    resource.resource_id,
                    hex::encode(expected),
                    hex::encode(actual)
                )));
            }
            if single_chunk_whole {
                first_chunk_digest = actual;
            } else if let Some(hasher) = whole_hasher.as_mut() {
                hasher.update(chunk);
            }
            cursor += count;
        }
        if whole_payload {
            let actual = if single_chunk_whole {
                first_chunk_digest
            } else {
                whole_hasher.expect("set above").finalize()
            };
            if actual.as_slice() != resource.stored.payload_id.as_slice() {
                return Err(Error::Crypto(format!(
                    "payload {} content verification failed: stored bytes hash to {}",
                    hex::encode(&resource.stored.payload_id),
                    hex::encode(actual)
                )));
            }
        } else if verify_whole_payload {
            self.verify_descriptor(&resource.stored.payload_id, descriptors, locations)?;
        }
        Ok(stored_len)
    }

    fn verify_and_decode_resource(
        &mut self,
        resource: &Resource,
        descriptors: &BTreeMap<Vec<u8>, u64>,
        locations: &[Location],
        verify_whole_payload: bool,
        sink: impl FnMut(&[u8]) -> Result<()>,
    ) -> Result<()> {
        if resource.stored.nbytes > SINGLE_PASS_RESOURCE_LIMIT {
            self.verify_resource_stored(resource, descriptors, locations, verify_whole_payload)?;
            return self.decode_resource_chunks(resource, descriptors, locations, sink);
        }
        let stored_len = self.read_and_verify_resource_into_scratch(
            resource,
            descriptors,
            locations,
            verify_whole_payload,
        )?;
        decode_zstd_slice(
            &mut self.zstd,
            &mut self.io_buf,
            self.pacing.as_deref(),
            resource,
            &self.scratch[..stored_len],
            sink,
        )
    }

    /// Authenticate one executable resource end to end — stored chunk chain,
    /// signed payload descriptor, single zstd frame and decoded length —
    /// without retaining a byte. This is the streaming equivalent of
    /// [`Sources::decompress_resource`]'s checks.
    pub(super) fn verify_resource(
        &mut self,
        resource: &Resource,
        descriptors: &BTreeMap<Vec<u8>, u64>,
        locations: &[Location],
    ) -> Result<()> {
        self.verify_and_decode_resource(resource, descriptors, locations, true, |_| Ok(()))
    }

    pub(super) fn decompress_resource(
        &mut self,
        resource: &Resource,
        descriptors: &BTreeMap<Vec<u8>, u64>,
        locations: &[Location],
    ) -> Result<Vec<u8>> {
        self.decompress_resource_checked(resource, descriptors, locations, true)
    }

    pub(super) fn decompress_resource_checked(
        &mut self,
        resource: &Resource,
        descriptors: &BTreeMap<Vec<u8>, u64>,
        locations: &[Location],
        verify_whole_payload: bool,
    ) -> Result<Vec<u8>> {
        self.resource_bounds(resource)?;
        let mut plain = Vec::new();
        plain
            .try_reserve_exact(resource.decoded_nbytes as usize)
            .map_err(|e| {
                Error::Container(format!(
                    "cannot allocate {} B for executable resource {}: {e}",
                    resource.decoded_nbytes, resource.resource_id
                ))
            })?;
        if resource.stored.nbytes <= SINGLE_PASS_RESOURCE_LIMIT && self.pacing.is_none() {
            let stored_len = self.read_and_verify_resource_into_scratch(
                resource,
                descriptors,
                locations,
                verify_whole_payload,
            )?;
            decode_zstd_slice_into_vec(
                &mut self.zstd,
                resource,
                &self.scratch[..stored_len],
                &mut plain,
            )?;
            return Ok(plain);
        }
        self.verify_and_decode_resource(
            resource,
            descriptors,
            locations,
            verify_whole_payload,
            |bytes| {
                plain.extend_from_slice(bytes);
                Ok(())
            },
        )?;
        Ok(plain)
    }
}

#[cfg(test)]
mod zero_copy_zstd_tests {
    use super::*;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_safetensors(blob: &[u8]) -> std::path::PathBuf {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "ember-p2-zc-zstd-{}-{n}.safetensors",
            std::process::id()
        ));
        let header = format!(
            "{{\"blob\":{{\"dtype\":\"U8\",\"shape\":[{}],\"data_offsets\":[0,{}]}}}}",
            blob.len(),
            blob.len()
        );
        let mut raw = Vec::with_capacity(8 + header.len() + blob.len());
        raw.extend_from_slice(&(header.len() as u64).to_le_bytes());
        raw.extend_from_slice(header.as_bytes());
        raw.extend_from_slice(blob);
        std::fs::write(&path, &raw).unwrap();
        path
    }

    fn zstd_frame(plain: &[u8], checksum: bool) -> Vec<u8> {
        let mut enc = zstd::stream::write::Encoder::new(Vec::new(), 1).unwrap();
        enc.include_checksum(checksum).unwrap();
        enc.set_pledged_src_size(Some(plain.len() as u64)).unwrap();
        enc.write_all(plain).unwrap();
        enc.finish().unwrap()
    }

    fn make_resource(
        frame: &[u8],
        declared_decoded: u64,
    ) -> (Resource, BTreeMap<Vec<u8>, u64>, Vec<Location>) {
        let payload_id = sha256(frame).to_vec();
        let mut descriptors = BTreeMap::new();
        descriptors.insert(payload_id.clone(), frame.len() as u64);
        let locations = vec![Location {
            id: payload_id.clone(),
            file: String::new(),
            tensor: "blob".into(),
        }];
        let resource = Resource {
            resource_id: 77,
            kind: 1,
            decoded_nbytes: declared_decoded,
            chunk_nbytes: MAX_CHUNK as u32,
            stored: PayloadSlice {
                payload_id,
                offset: 0,
                nbytes: frame.len() as u64,
            },
            chunk_sha256: vec![sha256(frame)],
        };
        (resource, descriptors, locations)
    }

    #[test]
    fn zero_copy_decompress_matches_streaming_across_sizes_and_shrinking_scratch() {
        let sizes = [1usize, 17, 4_096, 65_536, 512 * 1024, 1_024, 131_072];
        let frames: Vec<(Vec<u8>, Vec<u8>)> = sizes
            .iter()
            .enumerate()
            .map(|(i, &sz)| {
                let plain: Vec<u8> = (0..sz)
                    .map(|j| ((j.wrapping_mul(31).wrapping_add(i * 17)) & 0xff) as u8)
                    .collect();
                let frame = zstd_frame(&plain, i % 2 == 0);
                (plain, frame)
            })
            .collect();
        let mut blob = Vec::new();
        let mut spans = Vec::new();
        for (_, frame) in &frames {
            let off = blob.len() as u64;
            blob.extend_from_slice(frame);
            spans.push((off, frame.len() as u64));
        }
        let path = temp_safetensors(&blob);
        let payload_id = sha256(&blob).to_vec();
        let mut descriptors = BTreeMap::new();
        descriptors.insert(payload_id.clone(), blob.len() as u64);
        let locations = vec![Location {
            id: payload_id.clone(),
            file: String::new(),
            tensor: "blob".into(),
        }];
        let mut sources = Sources::new(&path).unwrap();
        for (i, ((plain, frame), &(off, len))) in frames.iter().zip(&spans).enumerate() {
            let resource = Resource {
                resource_id: i as u64 + 1,
                kind: 1,
                decoded_nbytes: plain.len() as u64,
                chunk_nbytes: MAX_CHUNK as u32,
                stored: PayloadSlice {
                    payload_id: payload_id.clone(),
                    offset: off,
                    nbytes: len,
                },
                chunk_sha256: vec![sha256(frame)],
            };
            let fast = sources
                .decompress_resource_checked(&resource, &descriptors, &locations, false)
                .unwrap();
            let mut ref_out = Vec::new();
            sources
                .verify_and_decode_resource(&resource, &descriptors, &locations, false, |chunk| {
                    ref_out.extend_from_slice(chunk);
                    Ok(())
                })
                .unwrap();
            assert_eq!(fast, *plain, "size={}", plain.len());
            assert_eq!(fast, ref_out, "size={}", plain.len());
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn zero_copy_decompress_preserves_checksum_overlong_and_truncated_errors() {
        // 1. Corrupt-checksum 5,000 B frame declaring 4,096 B must report decode error first.
        let plain_5000 = vec![0x42u8; 5_000];
        let mut bad_cksum = zstd_frame(&plain_5000, true);
        let last = bad_cksum.len() - 1;
        bad_cksum[last] ^= 0x01;
        let path1 = temp_safetensors(&bad_cksum);
        let (res1, desc1, loc1) = make_resource(&bad_cksum, 4_096);
        let mut s1 = Sources::new(&path1).unwrap();
        let err1 = s1
            .decompress_resource_checked(&res1, &desc1, &loc1, false)
            .expect_err("corrupt checksum overlong frame must fail");
        assert!(
            err1.to_string().contains("does not decode:"),
            "expected decode error before length mismatch, got: {err1}"
        );
        let _ = std::fs::remove_file(&path1);

        // 2. Valid 5,000 B overlong frame declaring 4,096 B must report exact overlength message.
        let good_5000 = zstd_frame(&plain_5000, true);
        let path2 = temp_safetensors(&good_5000);
        let (res2, desc2, loc2) = make_resource(&good_5000, 4_096);
        let mut s2 = Sources::new(&path2).unwrap();
        let err2 = s2
            .decompress_resource_checked(&res2, &desc2, &loc2, false)
            .expect_err("overlong frame must fail");
        assert!(
            err2.to_string()
                .contains("decodes to 4097 B; the manifest declares 4096 B"),
            "unexpected overlong error: {err2}"
        );
        let _ = std::fs::remove_file(&path2);

        // 3. Valid 5,050 B overlong frame declaring 5,000 B (allocator over-capacity edge).
        let good_5050 = zstd_frame(&vec![0x33u8; 5_050], false);
        let path3 = temp_safetensors(&good_5050);
        let (res3, desc3, loc3) = make_resource(&good_5050, 5_000);
        let mut s3 = Sources::new(&path3).unwrap();
        let err3 = s3
            .decompress_resource_checked(&res3, &desc3, &loc3, false)
            .expect_err("overlong 5050 B frame must fail");
        assert!(
            err3.to_string()
                .contains("decodes to 5001 B; the manifest declares 5000 B"),
            "unexpected overlong error: {err3}"
        );
        let _ = std::fs::remove_file(&path3);

        // 4. Truncated frame must report incomplete/decode error.
        let truncated = &good_5000[..good_5000.len() - 4];
        let path4 = temp_safetensors(truncated);
        let (res4, desc4, loc4) = make_resource(truncated, 5_000);
        let mut s4 = Sources::new(&path4).unwrap();
        let err4 = s4
            .decompress_resource_checked(&res4, &desc4, &loc4, false)
            .expect_err("truncated frame must fail");
        assert!(
            err4.to_string().contains("does not decode:"),
            "unexpected truncated error: {err4}"
        );
        let _ = std::fs::remove_file(&path4);
    }
}
