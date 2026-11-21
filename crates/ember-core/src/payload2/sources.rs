//! Read sources and the shared payload digest cache.

use super::*;

// ------------------------------------------------------------------ payload IO

#[derive(Debug)]
pub(super) struct Source {
    /// Positional, unbuffered-read handle. The buffered header file is kept
    /// inside the reader for zstd streaming and for filesystems that refuse
    /// `O_DIRECT`.
    reader: crate::direct_io::DirectReader,
    layout: Layout,
    /// File length at open time, so a structural check of a million planned
    /// steps costs hash lookups rather than a million metadata syscalls.
    len: u64,
}

impl Source {
    pub(super) fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path)?;
        let layout = container::read_header(&mut file)?;
        let len = file.metadata()?.len();
        let reader = crate::direct_io::DirectReader::open(path)?;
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
    /// Whole-payload hash calls started. A boot must start one per payload no
    /// matter how many module spans it serves (asserted by
    /// `module_spans_hash_the_shared_payload_once`).
    pub(super) hashes: AtomicUsize,
}

#[derive(Debug, Default)]
pub(super) struct PayloadDigestState {
    /// `(descriptor id, declared length)` pairs whose bytes were hashed and
    /// matched. The length is part of the key because two rank scopes may
    /// describe one id with different sizes; each size must be proved.
    verified: HashSet<(Vec<u8>, u64)>,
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
    /// True when this exact `(descriptor id, declared length)` payload has
    /// been hashed and matched in this process.
    pub(super) fn is_verified(&self, id: &[u8], size: u64) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .verified
            .contains(&(id.to_vec(), size))
    }

    /// Run `hash` once for `key` and share the verdict.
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
    pub(super) fn verify_once(
        &self,
        key: (Vec<u8>, u64),
        foreground: bool,
        hash: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        enum Role {
            Owner,
            CoOwner,
        }
        let role = loop {
            let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if state.verified.contains(&key) {
                return Ok(());
            }
            match state.in_flight.get(&key).copied() {
                None => {
                    state.in_flight.insert(key.clone(), foreground);
                    break Role::Owner;
                }
                Some(true) => drop(self.ready.wait(state)),
                Some(false) => break Role::CoOwner,
            }
        };
        let owner = matches!(role, Role::Owner)
            .then(|| InFlightOwner {
                digests: self,
                key: key.clone(),
            });
        self.hashes.fetch_add(1, Ordering::Relaxed);
        let result = hash();
        if result.is_ok() {
            let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            state.verified.insert(key);
            self.ready.notify_all();
        }
        drop(owner);
        result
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
    /// Reads made by a worker handle set that a parallel pass later folded
    /// into its parent: the pass reports every byte it actually requested,
    /// not just the bytes the parent handle set read.
    extra: crate::direct_io::IoStats,
}

impl Sources {
    /// A bare handle set with no package-owned digest memo. Tests build one to
    /// check a single verification; every package reader uses
    /// [`Sources::new_with_digests`].
    #[cfg(test)]
    pub(super) fn new(primary: &Path) -> Result<Self> {
        Self::open(primary, None, None)
    }

    /// A foreground handle set that shares its package's payload digests.
    pub(super) fn new_with_digests(primary: &Path, digests: Arc<PayloadDigests>) -> Result<Self> {
        Self::open(primary, None, Some(digests))
    }

    /// A handle set for the deferred pass: same reads, but every chunk yields
    /// to foreground boot/request I/O and is rate-limited.
    pub(super) fn new_background(
        primary: &Path,
        pacing: Arc<VerifyPacing>,
        digests: Arc<PayloadDigests>,
    ) -> Result<Self> {
        Self::open(primary, Some(pacing), Some(digests))
    }

    pub(super) fn open(
        primary: &Path,
        pacing: Option<Arc<VerifyPacing>>,
        digests: Option<Arc<PayloadDigests>>,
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
            extra: crate::direct_io::IoStats::default(),
        };
        out.files.insert(String::new(), Source::open(primary)?);
        Ok(out)
    }

    pub(super) fn source(&mut self, name: &str) -> Result<&mut Source> {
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
        Ok(self.files.get_mut(name).unwrap())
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

    /// The SHA-256 of a whole stored payload, when this handle set already
    /// proved it. The descriptor id is that digest, so a caller that would
    /// otherwise re-read the whole slice for the content id can frame the id
    /// instead.
    ///
    /// Only a slice that covers exactly the descriptor (offset 0, full
    /// length) qualifies: a partial slice does not hash to the descriptor id.
    /// A memo miss returns `None` and the caller streams the bytes.
    pub(super) fn verified_whole_payload(
        &self,
        slice: &PayloadSlice,
        descriptors: &BTreeMap<Vec<u8>, u64>,
    ) -> Option<[u8; 32]> {
        let digests = self.digests.as_ref()?;
        let size = *descriptors.get(&slice.payload_id)?;
        if slice.offset != 0 || slice.nbytes != size {
            return None;
        }
        if !digests.is_verified(&slice.payload_id, size) {
            return None;
        }
        slice.payload_id.as_slice().try_into().ok()
    }

    pub(super) fn locate(
        &mut self,
        slice: &PayloadSlice,
        descriptors: &BTreeMap<Vec<u8>, u64>,
        locations: &[Location],
    ) -> Result<(String, u64)> {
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
        let location = locations
            .iter()
            .find(|l| l.id == slice.payload_id)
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
        Ok((location.file.clone(), offset + slice.offset))
    }

    /// Validate a descriptor's declared extent against the container header and
    /// the file's real length. No payload byte is read.
    pub(super) fn check_descriptor_layout(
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
        if size == 0 {
            return Err(Error::Manifest(format!(
                "payload {} declares a zero-length stored extent",
                hex::encode(id)
            )));
        }
        let location = locations.iter().find(|l| l.id == id).ok_or_else(|| {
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
        Ok(())
    }

    /// Validate one slice's range against its descriptor, tensor and the real
    /// file length. No payload byte is read.
    pub(super) fn check_slice_layout(
        &mut self,
        slice: &PayloadSlice,
        descriptors: &BTreeMap<Vec<u8>, u64>,
        locations: &[Location],
    ) -> Result<()> {
        let (name, absolute) = self.locate(slice, descriptors, locations)?;
        let source = self.source(&name)?;
        let file_len = source.len;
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

    /// Validate an executable resource's chunked stored span without hashing
    /// it. The chunk count, decoded bound and payload descriptor are signed
    /// declarations, so a truncated or misaligned resource is still refused
    /// before admission.
    pub(super) fn check_resource_layout(
        &mut self,
        resource: &Resource,
        descriptors: &BTreeMap<Vec<u8>, u64>,
        locations: &[Location],
    ) -> Result<()> {
        self.resource_bounds(resource)?;
        self.check_descriptor_layout(&resource.stored.payload_id, descriptors, locations)?;
        self.check_slice_layout(&resource.stored, descriptors, locations)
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
        let (name, absolute) = self.locate(slice, descriptors, locations)?;
        let source = self.source(&name)?;
        let start = absolute
            .checked_add(delta)
            .ok_or_else(|| Error::Manifest("payload slice offset overflows u64".into()))?;
        source.read_exact_at(start, out)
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
        let location = locations.iter().find(|l| l.id == id).ok_or_else(|| {
            Error::Manifest(format!("payload {} has no location", hex::encode(id)))
        })?;
        // Cloned before the mutable source borrow, so the memo is usable while
        // the streaming read holds one source.
        let digests = self.digests.clone();
        let pacing = self.pacing.clone();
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
        let hash = |source: &mut Source| -> Result<()> {
            let mut hasher = Sha256::new();
            let mut buf = vec![0u8; 1 << 20];
            let mut remaining = size;
            while remaining > 0 {
                let take = (remaining as usize).min(buf.len());
                let lease = pacing.as_ref().map(|pacing| pacing.background_lease());
                source.read_exact_at(offset + (size - remaining), &mut buf[..take])?;
                drop(lease);
                if let Some(pacing) = &pacing {
                    pacing.pace(take as u64);
                }
                hasher.update(&buf[..take]);
                remaining -= take as u64;
            }
            let actual: [u8; 32] = hasher.finalize().into();
            if actual.as_slice() != id {
                return Err(Error::Crypto(format!(
                    "payload {} content verification failed: stored bytes hash to {}",
                    hex::encode(id),
                    hex::encode(actual)
                )));
            }
            Ok(())
        };
        match digests {
            Some(digests) => {
                // A handle set with pacing belongs to the deferred pass; only
                // it can be parked behind a boot/request foreground hold.
                let foreground = pacing.is_none();
                digests.verify_once((id.to_vec(), size), foreground, || hash(source))
            }
            None => hash(source),
        }
    }

    pub(super) fn copy_slice(
        &mut self,
        slice: &PayloadSlice,
        descriptors: &BTreeMap<Vec<u8>, u64>,
        locations: &[Location],
        out: &mut File,
    ) -> Result<()> {
        let (name, absolute) = self.locate(slice, descriptors, locations)?;
        let source = self.source(&name)?;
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
        let (name, absolute) = self.locate(slice, descriptors, locations)?;
        let pacing = self.pacing.clone();
        let source = self.source(&name)?;
        let len = usize::try_from(slice.nbytes).map_err(|_| {
            Error::Container("payload slice is wider than the host address space".into())
        })?;
        out.try_reserve_exact(len).map_err(|e| {
            Error::Container(format!("cannot allocate {len} B for a payload asset: {e}"))
        })?;
        out.resize(len, 0);
        let lease = pacing.as_ref().map(|pacing| pacing.background_lease());
        source.read_exact_at(absolute, out)?;
        drop(lease);
        if let Some(pacing) = &pacing {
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
        let (name, absolute) = self.locate(slice, descriptors, locations)?;
        let pacing = self.pacing.clone();
        let source = self.source(&name)?;
        let mut buffer = vec![0u8; 1 << 20];
        let mut remaining = slice.nbytes;
        while remaining > 0 {
            let take = (remaining as usize).min(buffer.len());
            let lease = pacing.as_ref().map(|pacing| pacing.background_lease());
            source.read_exact_at(absolute + (slice.nbytes - remaining), &mut buffer[..take])?;
            drop(lease);
            if let Some(pacing) = &pacing {
                pacing.pace(take as u64);
            }
            sink(&buffer[..take])?;
            remaining -= take as u64;
        }
        Ok(())
    }

    /// Authenticate one executable resource's stored bytes by streaming:
    /// every compressed chunk digest, then the signed payload descriptor the
    /// chain must bind to. No byte is retained and nothing is decoded here.
    pub(super) fn verify_resource_stored(
        &mut self,
        resource: &Resource,
        descriptors: &BTreeMap<Vec<u8>, u64>,
        locations: &[Location],
    ) -> Result<()> {
        self.resource_bounds(resource)?;
        // The whole-payload digest is accumulated over the same streamed
        // chunk reads when the chain covers exactly one descriptor. A partial
        // span asks the package-wide memo to hash the complete payload once;
        // every later module span reuses that verdict, so the digest costs one
        // pass per boot instead of one pass per module.
        let whole = descriptors
            .get(&resource.stored.payload_id)
            .copied()
            .unwrap_or(0);
        let whole_payload = resource.stored.offset == 0 && whole == resource.stored.nbytes;
        let mut whole_hasher = whole_payload.then(Sha256::new);
        let mut cursor = 0usize;
        for (index, expected) in resource.chunk_sha256.iter().enumerate() {
            let count = (resource.stored.nbytes as usize - cursor).min(MAX_CHUNK);
            let mut chunk_hasher = Sha256::new();
            let slice = PayloadSlice {
                payload_id: resource.stored.payload_id.clone(),
                offset: resource.stored.offset + cursor as u64,
                nbytes: count as u64,
            };
            let mut read = 0usize;
            self.for_each_slice_chunk(&slice, descriptors, locations, |bytes| {
                chunk_hasher.update(bytes);
                if let Some(hasher) = whole_hasher.as_mut() {
                    hasher.update(bytes);
                }
                read += bytes.len();
                Ok(())
            })?;
            debug_assert_eq!(read, count, "the chunk walker covers one chunk per call");
            let actual: [u8; 32] = chunk_hasher.finalize().into();
            if actual != *expected {
                return Err(Error::Container(format!(
                    "executable resource {}: chunk {index} sha256 mismatch \
                     (expected {}, got {})",
                    resource.resource_id,
                    hex::encode(expected),
                    hex::encode(actual)
                )));
            }
            cursor += count;
        }
        if whole_payload {
            let actual: [u8; 32] = whole_hasher.expect("set above").finalize().into();
            if actual.as_slice() != resource.stored.payload_id.as_slice() {
                return Err(Error::Crypto(format!(
                    "payload {} content verification failed: stored bytes hash to {}",
                    hex::encode(&resource.stored.payload_id),
                    hex::encode(actual)
                )));
            }
        } else {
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
        let (name, absolute) = self.locate(&resource.stored, descriptors, locations)?;
        let pacing = self.pacing.clone();
        let source = self.source(&name)?;
        // One complete frame, bounded back-reference window (upstream's
        // COMPRESSION_LEVEL/window_log contract). Concatenated frames and
        // oversized windows are decoder errors rather than accepted input.
        // zstd's decoder needs a `Read`, so this one path uses the buffered
        // handle; executable resources are bounded at 1 GiB and are not on the
        // weight-upload path.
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
        let mut buffer = vec![0u8; 1 << 20];
        // The in-memory reader caps its read at decoded+1 bytes, so a frame
        // that decodes longer is named by that bound, not by its full length.
        let mut decoded = 0u64;
        let mut overlong = false;
        while !overlong {
            // The lease covers one decoded chunk, not the whole frame. Holding
            // it across a 1 GiB resource made a first request wait for the
            // verifier's complete decode before it could read a weight.
            let lease = pacing.as_ref().map(|pacing| pacing.background_lease());
            let read = decoder.read(&mut buffer);
            drop(lease);
            match read {
                Ok(0) => break,
                Ok(count) => {
                    if let Some(pacing) = &pacing {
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
        self.verify_resource_stored(resource, descriptors, locations)?;
        self.decode_resource_chunks(resource, descriptors, locations, |_| Ok(()))
    }

    pub(super) fn decompress_resource(
        &mut self,
        resource: &Resource,
        descriptors: &BTreeMap<Vec<u8>, u64>,
        locations: &[Location],
    ) -> Result<Vec<u8>> {
        self.verify_resource_stored(resource, descriptors, locations)?;
        self.decode_resource_plain(resource, descriptors, locations)
    }

    pub(super) fn decode_resource_plain(
        &mut self,
        resource: &Resource,
        descriptors: &BTreeMap<Vec<u8>, u64>,
        locations: &[Location],
    ) -> Result<Vec<u8>> {
        let mut plain = Vec::new();
        plain
            .try_reserve_exact(resource.decoded_nbytes as usize)
            .map_err(|e| {
                Error::Container(format!(
                    "cannot allocate {} B for executable resource {}: {e}",
                    resource.decoded_nbytes, resource.resource_id
                ))
            })?;
        self.decode_resource_chunks(resource, descriptors, locations, |bytes| {
            plain.extend_from_slice(bytes);
            Ok(())
        })?;
        Ok(plain)
    }
}
