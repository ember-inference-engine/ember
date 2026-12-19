//! Direct reads, stored read plans and the lazy synthetic image.

use super::*;

/// Maximum slice length routed through the buffered handle inside
/// [`Payload2::read_direct_into_with`] (256 KiB).
///
/// Boot module-global reads (`PayloadReader::try_read_slice`) issue tens of
/// thousands of tiny unaligned reads (1 B–100 KiB, packed into a single ~734 KiB
/// `initial-state-globals.safetensors` per rank) concurrently with multi-rank
/// `O_DIRECT` weight streaming. Serving those small slices through the buffered
/// handle (matching `read_buffered_exact_at` for cubin/graph resources and
/// `copy_slice_range_buffered` for 4 KiB v2.1 witness windows) eliminates ~51×
/// physical `O_DIRECT` read amplification and NVMe queue starvation without
/// caching multi-MiB weight extents.
const SMALL_BUFFERED_SLICE_LIMIT: usize = 256 << 10;

fn copy_direct_slice(
    sources: &mut Sources,
    slice: &PayloadSlice,
    descriptors: &BTreeMap<Vec<u8>, u64>,
    locations: &[Location],
    delta: u64,
    into: &mut [u8],
    use_buffered: bool,
) -> Result<()> {
    if use_buffered {
        sources.copy_slice_range_buffered(slice, descriptors, locations, delta, into)
    } else {
        sources.copy_slice_range(slice, descriptors, locations, delta, into)
    }
}

/// One raw graph payload decoded directly from an authenticated [`Payload2`]
/// resource during [`Payload2::stream_graphs_direct`], handed to the caller's
/// worker-thread transform (protobuf parsing or rank lowering) without an
/// intermediate batch barrier.
pub enum DirectGraphRaw {
    /// Rank-local graph payload ready for [`crate::rank::LowerPlan::lower`].
    Rank(Box<crate::rank::graph::RankGraph>),
    /// Rank-0 graph protobuf bytes ready for [`crate::Graph::parse_with_workers`].
    RankZero(Vec<u8>),
}

impl Payload2 {
    /// Read a planned payload range directly from the package's stored spans,
    /// without writing the synthetic image. Returns `false` when the range
    /// covers an executable resource (which needs decompression and falls back
    /// to the lazy image).
    ///
    /// This is the direct-materialization path: a weight upload reads the
    /// package bytes once, straight into its destination, instead of
    /// package → temp image → destination.
    pub fn read_direct_into(&self, offset: u64, buf: &mut [u8]) -> Result<bool> {
        let mut sources = self.take_sources()?;
        self.read_direct_into_with(&mut sources, offset, buf)
    }

    /// The body of [`Payload2::read_direct_into`] over an explicit handle set.
    /// A boot rank uses its own [`PayloadReader`]; the request path borrows a
    /// pooled set.
    pub(super) fn read_direct_into_with(
        &self,
        sources: &mut Sources,
        offset: u64,
        buf: &mut [u8],
    ) -> Result<bool> {
        self.require_authenticated()?;
        // Every byte the boot uploader or a request reads is foreground I/O.
        // The deferred pass pauses while this guard is held.
        let _foreground = self.pacing.enter();
        let len = buf.len() as u64;
        let end = offset
            .checked_add(len)
            .ok_or_else(|| Error::Container("payload read range overflows u64".into()))?;
        if end > self.payload_len {
            return Err(Error::Container(format!(
                "payload read {offset}+{len} ends at {end} but the payload is {} B",
                self.payload_len
            )));
        }
        if len == 0 {
            return Ok(true);
        }
        let use_buffered = buf.len() <= SMALL_BUFFERED_SLICE_LIMIT;
        let first = self
            .steps
            .partition_point(|step| step.offset.saturating_add(step.size) <= offset);
        if let Some(step) = self.steps.get(first) {
            if step.offset <= offset
                && end <= step.offset.saturating_add(step.size)
                && self
                    .steps
                    .get(first + 1)
                    .is_none_or(|next| next.offset >= end)
            {
                self.check_read_stamps(&[first])?;
                let delta = offset - step.offset;
                match &step.op {
                    MaterializeOp::Slice(source) => {
                        let descriptors = self.descriptors_for_scope(step.scope)?;
                        copy_direct_slice(
                            sources,
                            &source.slice,
                            descriptors,
                            &self.locations,
                            delta,
                            buf,
                            use_buffered,
                        )?;
                    }
                    MaterializeOp::Asset(asset_index) => {
                        let plan = self.asset_plans.get(*asset_index).ok_or_else(|| {
                            Error::Manifest("asset plan index is out of range".into())
                        })?;
                        copy_direct_slice(
                            sources,
                            &plan.source.slice,
                            &self.descriptors,
                            &self.locations,
                            delta,
                            buf,
                            use_buffered,
                        )?;
                    }
                    MaterializeOp::Resource(_) => return Ok(false),
                }
                return Ok(true);
            }
        }
        let covering = self.planned_covering(offset, end)?;
        if covering
            .iter()
            .any(|&index| matches!(self.steps[index].op, MaterializeOp::Resource(_)))
        {
            return Ok(false);
        }
        for &index in &covering {
            let step = &self.steps[index];
            let step_end = step.offset + step.size;
            let start = offset.max(step.offset);
            let stop = end.min(step_end);
            let out_start = (start - offset) as usize;
            let out_stop = (stop - offset) as usize;
            let into = &mut buf[out_start..out_stop];
            let delta = start - step.offset;
            match &step.op {
                MaterializeOp::Slice(source) => {
                    let descriptors = self.descriptors_for_scope(step.scope)?;
                    copy_direct_slice(
                        sources,
                        &source.slice,
                        descriptors,
                        &self.locations,
                        delta,
                        into,
                        use_buffered,
                    )?;
                }
                MaterializeOp::Asset(asset_index) => {
                    let plan = self.asset_plans.get(*asset_index).ok_or_else(|| {
                        Error::Manifest("asset plan index is out of range".into())
                    })?;
                    copy_direct_slice(
                        sources,
                        &plan.source.slice,
                        &self.descriptors,
                        &self.locations,
                        delta,
                        into,
                        use_buffered,
                    )?;
                }
                MaterializeOp::Resource(_) => unreachable!("filtered above"),
            }
        }
        Ok(true)
    }

    /// Every planned step that intersects `[offset, end)`, after proving the
    /// steps tile the range. Steps are in image order, so the hits and the
    /// coverage walk are both monotone.
    pub(super) fn planned_covering(&self, offset: u64, end: u64) -> Result<Vec<usize>> {
        let covering = self.planned_covering_steps(offset, end)?;
        self.check_read_stamps(&covering)?;
        Ok(covering)
    }

    /// Binary-search and verify coverage of `[offset, end)` without re-statting
    /// source files. Callers must enforce admission file stamps before serving
    /// bytes from the returned steps.
    pub(super) fn planned_covering_steps(&self, offset: u64, end: u64) -> Result<Vec<usize>> {
        let mut covering = Vec::new();
        self.planned_covering_steps_into(offset, end, &mut covering)?;
        Ok(covering)
    }

    fn planned_covering_steps_into(
        &self,
        offset: u64,
        end: u64,
        covering: &mut Vec<usize>,
    ) -> Result<()> {
        covering.clear();
        let first = self
            .steps
            .partition_point(|step| step.offset.saturating_add(step.size) <= offset);
        for (index, step) in self.steps.iter().enumerate().skip(first) {
            if step.offset >= end {
                break;
            }
            if offset < step.offset.saturating_add(step.size) {
                covering.push(index);
            }
        }
        let mut covered_from = offset;
        for &index in covering.iter() {
            let step = &self.steps[index];
            if step.offset > covered_from {
                break;
            }
            covered_from = covered_from.max(step.offset.saturating_add(step.size));
        }
        if covering.is_empty() || covered_from < end {
            return Err(Error::Container(format!(
                "payload read {offset}+{} is not covered by the planned synthetic layout \
                 ({}, {} planned B)",
                end - offset,
                self.steps.len(),
                self.payload_len
            )));
        }
        Ok(())
    }

    /// Look up one payload's physical location in O(1) via the prebuilt index,
    /// verifying the indexed entry still matches `id` and falling back to a
    /// linear scan if a test mutated [`Self::locations`] directly.
    pub(super) fn find_location(&self, id: &[u8]) -> Option<&Location> {
        if let Some(&pos) = self.location_index.get(id) {
            if let Some(location) = self.locations.get(pos) {
                if location.id == id {
                    return Some(location);
                }
            }
        }
        self.locations.iter().find(|location| location.id == id)
    }

    /// A handle set that shares this package's whole-payload digest memo,
    /// location index and primary container layout.
    pub(super) fn new_sources(&self) -> Result<Sources> {
        Sources::new_with_digests_and_locations(
            &self.primary,
            Arc::clone(&self.primary_layout),
            Arc::clone(&self.payload_digests),
            Arc::clone(&self.location_index),
        )
    }

    /// Whole-payload hash calls this package has started. A boot must start one
    /// per payload no matter how many module spans it serves.
    #[cfg(test)]
    pub(super) fn payload_digest_hashes(&self) -> usize {
        self.payload_digests.hashes.load(Ordering::Relaxed)
    }

    /// Pin the foreground payload-hash worker count. `0` restores auto.
    #[cfg(test)]
    pub(super) fn set_payload_hash_workers(&self, workers: usize) {
        self.hash_workers.store(workers, Ordering::Relaxed);
    }

    /// A boot rank's own direct-read handles. Every rank opens one; the sets
    /// share no mutex and issue their `pread`s concurrently.
    pub fn reader(self: &Arc<Self>) -> Result<PayloadReader> {
        self.require_authenticated()?;
        let sources = self.new_sources()?;
        let base_fetched = sources.io_stats().fetched;
        Ok(PayloadReader {
            owner: Arc::clone(self),
            sources,
            base_fetched,
            requested_bytes: 0,
        })
    }

    /// Borrow one idle handle set, or open a new one when the pool is empty.
    pub(super) fn take_sources(&self) -> Result<SourcesLease<'_>> {
        let pooled = self
            .direct_sources
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .pop();
        let sources = match pooled {
            Some(sources) => sources,
            None => self.new_sources()?,
        };
        Ok(SourcesLease {
            owner: self,
            sources: Some(sources),
        })
    }

    /// Rewrite a rank's upload schedule from synthetic-image order into the
    /// package's stored-span layout.
    ///
    /// The schedule names synthetic-image ranges; each range is resolved to
    /// the signed stored slice behind it, then the slices are sorted by
    /// `(source file, absolute offset)`. Adjacent slices coalesce into one run
    /// (and gaps up to one array stripe merge while the plan stays under the
    /// configured extra-byte cap), so a boot makes one forward pass through
    /// each source instead of thousands of small reordered reads.
    ///
    /// The returned destinations are the same device addresses the schedule
    /// named; reading a run and scattering its pieces uploads exactly the
    /// bytes the per-allocation uploader used to read one extent at a time.
    pub fn stored_read_plan(&self, schedule: &crate::LoadSchedule) -> Result<StoredReadPlan> {
        self.stored_read_plan_with(schedule, StoredReadPlanOptions::default())
    }

    pub fn stored_read_plan_with(
        &self,
        schedule: &crate::LoadSchedule,
        options: StoredReadPlanOptions,
    ) -> Result<StoredReadPlan> {
        self.require_authenticated()?;
        let mut sources = self.new_sources()?;
        // Check each touched source file's admission stamp once per plan
        // (on first reference, preserving error precedence) rather than
        // re-statting the same container file for every upload step.
        let mut checked_files: HashSet<&str> = HashSet::new();
        let mut unchecked: Vec<&str> = Vec::new();
        let mut covering: Vec<usize> = Vec::new();
        // Memoize each resolved planned step's `(interned_file_id, absolute)`
        // so multiple upload ranges inside one slice resolve once and piece
        // sorting compares compact integer file ranks instead of `String`s.
        let mut step_loc_cache: Vec<Option<(u32, u64)>> = vec![None; self.steps.len()];
        let mut file_ids: HashMap<&str, u32> = HashMap::new();
        let mut file_names: Vec<&str> = Vec::new();
        // (interned file id, absolute offset, bytes, destination VA)
        let mut pieces: Vec<(u32, u64, u64, u64)> = Vec::with_capacity(schedule.steps.len());
        for upload in &schedule.steps {
            let start = upload.payload_offset;
            let end = start
                .checked_add(upload.len)
                .ok_or_else(|| Error::Manifest("upload schedule range overflows u64".into()))?;
            self.planned_covering_steps_into(start, end, &mut covering)?;
            unchecked.clear();
            for &index in &covering {
                let file = self.file_for_step(index)?;
                if !checked_files.contains(file) {
                    unchecked.push(file);
                }
            }
            if unchecked.len() > 1 {
                unchecked.sort_unstable();
                unchecked.dedup();
            }
            for &file in &unchecked {
                self.check_file_stamp(file)?;
                checked_files.insert(file);
            }
            upload
                .va
                .checked_add(upload.dst_offset)
                .and_then(|base| base.checked_add(upload.len))
                .ok_or_else(|| {
                    Error::Manifest(format!(
                        "upload destination {} (+{} B) overflows u64",
                        upload.dst_offset, upload.len
                    ))
                })?;
            for &index in &covering {
                let step = &self.steps[index];
                let a = start.max(step.offset);
                let b = end.min(step.offset.saturating_add(step.size));
                if b <= a {
                    continue;
                }
                let bytes = b - a;
                let (file_id, absolute) = if let Some(cached) = step_loc_cache[index] {
                    cached
                } else {
                    let MaterializeOp::Slice(source) = &step.op else {
                        return Err(Error::Container(format!(
                            "load schedule covers planned file {:?} which is not a raw stored slice",
                            step.file
                        )));
                    };
                    let descriptors = self.descriptors_for_scope(step.scope)?;
                    let (file, absolute, _) =
                        sources.resolve_slice(&source.slice, descriptors, &self.locations)?;
                    let file_id = if let Some(&id) = file_ids.get(file) {
                        id
                    } else {
                        let id = file_names.len() as u32;
                        file_names.push(file);
                        file_ids.insert(file, id);
                        id
                    };
                    let resolved = (file_id, absolute);
                    step_loc_cache[index] = Some(resolved);
                    resolved
                };
                let offset = absolute
                    .checked_add(a - step.offset)
                    .ok_or_else(|| Error::Container("stored span overflows u64".into()))?;
                let destination = upload
                    .va
                    .checked_add(upload.dst_offset)
                    .and_then(|base| base.checked_add(a - start))
                    .ok_or_else(|| Error::Container("upload destination overflows u64".into()))?;
                pieces.push((file_id, offset, bytes, destination));
            }
        }
        let logical_bytes = pieces.iter().try_fold(0u64, |total, piece| {
            total
                .checked_add(piece.2)
                .ok_or_else(|| Error::Manifest("stored read plan overflows u64".into()))
        })?;
        if logical_bytes != schedule.bytes {
            return Err(Error::Container(format!(
                "stored read plan covers {logical_bytes} B but the upload schedule declares {} B",
                schedule.bytes
            )));
        }

        let mut file_order: Vec<usize> = (0..file_names.len()).collect();
        file_order.sort_unstable_by(|&a, &b| file_names[a].cmp(file_names[b]));
        let mut file_rank = vec![0u32; file_names.len()];
        for (rank, &fid) in file_order.iter().enumerate() {
            file_rank[fid] = rank as u32;
        }
        pieces.sort_by_key(|&(fid, offset, _, _)| (file_rank[fid as usize], offset));
        let max_extra = logical_bytes.saturating_mul(options.max_extra_percent) / 100;
        let mut merged_extra = 0u64;
        let mut runs: Vec<StoredRun> = Vec::new();
        let mut last_fid: Option<u32> = None;
        for (fid, offset, bytes, destination) in pieces {
            if bytes == 0 {
                continue;
            }
            let end = offset
                .checked_add(bytes)
                .ok_or_else(|| Error::Container("stored span end overflows u64".into()))?;
            if last_fid == Some(fid) {
                if let Some(run) = runs.last_mut() {
                    let run_end = run.offset.saturating_add(run.bytes);
                    if offset <= run_end {
                        // Adjacent or overlapping: one read covers both.
                        if end > run_end {
                            run.bytes = end - run.offset;
                        }
                        run.pieces.push(StoredPiece {
                            run_offset: offset - run.offset,
                            destination,
                            bytes,
                        });
                        continue;
                    }
                    let gap = offset.saturating_sub(run_end);
                    if gap <= options.merge_gap && merged_extra.saturating_add(gap) <= max_extra {
                        merged_extra += gap;
                        run.bytes = end - run.offset;
                        run.pieces.push(StoredPiece {
                            run_offset: offset - run.offset,
                            destination,
                            bytes,
                        });
                        continue;
                    }
                }
            }
            last_fid = Some(fid);
            runs.push(StoredRun {
                source: file_names[fid as usize].to_owned(),
                offset,
                bytes,
                pieces: vec![StoredPiece {
                    run_offset: 0,
                    destination,
                    bytes,
                }],
            });
        }
        for run in &mut runs {
            if run.pieces.len() > 1
                && run
                    .pieces
                    .windows(2)
                    .any(|w| (w[0].run_offset, w[0].bytes) > (w[1].run_offset, w[1].bytes))
            {
                run.pieces
                    .sort_by_key(|piece| (piece.run_offset, piece.bytes));
            }
        }
        let stored_bytes = runs.iter().try_fold(0u64, |total, run| {
            total
                .checked_add(run.bytes)
                .ok_or_else(|| Error::Manifest("stored run bytes overflow u64".into()))
        })?;
        Ok(StoredReadPlan {
            runs,
            logical_bytes,
            stored_bytes,
        })
    }

    /// The source file a signed resource's stored chunks live in.
    pub(super) fn resource_file(&self, resource: &Resource) -> Result<&str> {
        let location = self
            .find_location(&resource.stored.payload_id)
            .ok_or_else(|| {
                Error::Manifest(format!(
                    "payload {} has no location",
                    hex::encode(&resource.stored.payload_id)
                ))
            })?;
        Ok(location.file.as_str())
    }

    /// Read one executable resource directly from its stored chunks.
    ///
    /// `Package::read_resource` used to route a payload-2 resource through the
    /// lazy synthetic image: the decoder materialized the plaintext into the
    /// temp image and the caller read it back. Boot loads thousands of module
    /// cubins and dozens of graphs, so that wrote and re-read every one under
    /// `self.image.lock()`. The direct path checks admission file stamps,
    /// verifies the chunk chain and decompresses into memory once; the caller
    /// gets the same plaintext the image would have held.
    pub fn read_resource(&self, offset: u64, nbytes: u64) -> Result<Vec<u8>> {
        let (resource, scope) = self.planned_resource(offset, nbytes)?;
        let mut sources = self.take_sources()?;
        self.read_planned_resource_with(&mut sources, resource, scope)
    }

    /// Direct counterpart to [`Self::read_resource`] that returns `Ok(None)`
    /// when `(offset, nbytes)` does not name a single `MaterializeOp::Resource`
    /// step (allowing callers to fall back to the lazy synthetic image for
    /// non-resource spans).
    pub(crate) fn try_read_resource(&self, offset: u64, nbytes: u64) -> Result<Option<Vec<u8>>> {
        let Some((resource, scope)) = self.find_planned_resource(offset, nbytes)? else {
            return Ok(None);
        };
        let mut sources = self.take_sources()?;
        self.read_planned_resource_with(&mut sources, resource, scope)
            .map(Some)
    }

    /// Decode a batch of `(offset, nbytes)` resource spans in parallel across
    /// pooled direct-read handle sets, returning `Ok(None)` for any span that
    /// is not a single `MaterializeOp::Resource` step (preserving exact index
    /// order so the caller handles fallback and lowest-index error precedence).
    pub(crate) fn try_read_resources_parallel(
        &self,
        spans: &[(u64, u64)],
    ) -> Result<Vec<Result<Option<Vec<u8>>>>> {
        self.try_read_resources_parallel_with_max_workers(spans, usize::MAX)
    }

    /// Parallel resource decoder with an explicit worker cap so background
    /// prefetch threads cannot starve the foreground CUDA thread.
    pub(crate) fn try_read_resources_parallel_with_max_workers(
        &self,
        spans: &[(u64, u64)],
        max_workers: usize,
    ) -> Result<Vec<Result<Option<Vec<u8>>>>> {
        self.require_authenticated()?;
        if spans.is_empty() {
            return Ok(Vec::new());
        }
        let _foreground = self.pacing.enter();
        let planned: Vec<Option<(&Resource, StepScope)>> = spans
            .iter()
            .map(|&(offset, nbytes)| self.find_planned_resource(offset, nbytes))
            .collect::<Result<Vec<_>>>()?;
        // Verify each touched source file's admission stamp once per batch in
        // first-reference order (matching `stored_read_plan_with`) rather than
        // re-locking `admission_stamps` and calling `statx(2)` for every
        // resource across up to 30 concurrent worker threads.
        let mut checked_files: HashSet<&str> = HashSet::new();
        for entry in &planned {
            if let Some((resource, _)) = *entry {
                if let Ok(file) = self.resource_file(resource) {
                    if checked_files.insert(file) {
                        self.check_file_stamp(file)?;
                    }
                }
            }
        }
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(max_workers.max(1))
            .min(spans.len())
            .max(1);
        if workers <= 1 || spans.len() < 2 {
            let mut sources = self.take_sources()?;
            return Ok(planned
                .into_iter()
                .map(|entry| match entry {
                    Some((resource, scope)) => self
                        .read_planned_resource_unchecked_stamp(&mut sources, resource, scope)
                        .map(Some),
                    None => Ok(None),
                })
                .collect());
        }
        type ResourceDecodeResult = Result<Option<Vec<u8>>>;
        // Schedule resources in descending decoded-size order (LPT) across a
        // dynamic work-stealing cursor so large graphs/cubins start first on
        // idle cores and smaller entries fill the straggler tail instead of
        // stalling behind static chunks.
        let mut order: Vec<usize> = (0..planned.len()).collect();
        order.sort_by(|&a, &b| {
            let size_a = planned[a].map_or(0, |(res, _)| res.decoded_nbytes);
            let size_b = planned[b].map_or(0, |(res, _)| res.decoded_nbytes);
            size_b.cmp(&size_a)
        });
        let next_pos = AtomicUsize::new(0);
        let per_worker = std::thread::scope(|scope| {
            let run_worker = || -> Vec<(usize, ResourceDecodeResult)> {
                let mut local = Vec::with_capacity(planned.len().div_ceil(workers));
                let mut sources = match self.take_sources() {
                    Ok(sources) => sources,
                    Err(error) => {
                        let msg = error.to_string();
                        loop {
                            let pos = next_pos.fetch_add(1, Ordering::Relaxed);
                            if pos >= order.len() {
                                break;
                            }
                            local.push((order[pos], Err(Error::Container(msg.clone()))));
                        }
                        return local;
                    }
                };
                loop {
                    let pos = next_pos.fetch_add(1, Ordering::Relaxed);
                    if pos >= order.len() {
                        break;
                    }
                    let idx = order[pos];
                    let res = match planned[idx] {
                        Some((resource, step_scope)) => self
                            .read_planned_resource_unchecked_stamp(
                                &mut sources,
                                resource,
                                step_scope,
                            )
                            .map(Some),
                        None => Ok(None),
                    };
                    local.push((idx, res));
                }
                local
            };
            let mut handles = Vec::with_capacity(workers.saturating_sub(1));
            for _ in 1..workers {
                if let Ok(handle) = std::thread::Builder::new().spawn_scoped(scope, run_worker) {
                    handles.push(handle);
                }
            }
            let mut outputs = Vec::with_capacity(handles.len() + 1);
            outputs.push(run_worker());
            for handle in handles {
                if let Ok(local) = handle.join() {
                    outputs.push(local);
                }
            }
            outputs
        });
        let mut slots: Vec<Option<ResourceDecodeResult>> =
            (0..planned.len()).map(|_| None).collect();
        for local in per_worker {
            for (idx, res) in local {
                slots[idx] = Some(res);
            }
        }
        let results: Vec<ResourceDecodeResult> = slots
            .into_iter()
            .map(|slot| {
                slot.unwrap_or_else(|| {
                    Err(Error::Container("resource decode worker panicked".into()))
                })
            })
            .collect();
        Ok(results)
    }

    /// Resolve a small list of `GraphRow`s from `dir.graphs` without building a
    /// throwaway `HashMap` when `names.len() <= 32`. Preserves exact
    /// first-match semantics.
    fn lookup_graph_rows<'a>(
        graphs: &'a [crate::manifest::GraphRow],
        names: &[&str],
    ) -> Vec<Option<&'a crate::manifest::GraphRow>> {
        if names.is_empty() {
            return Vec::new();
        }
        if names.len() == 1 {
            let target = names[0];
            return vec![graphs
                .iter()
                .find(|row| row.name.len() == target.len() && row.name == target)];
        }
        if names.len() <= 32 {
            let mut found: Vec<Option<&'a crate::manifest::GraphRow>> = vec![None; names.len()];
            let mut active = [0usize; 32];
            let mut active_len = names.len();
            let mut min_len = usize::MAX;
            let mut max_len = 0usize;
            let mut len_mask = 0u64;
            for (i, &name) in names.iter().enumerate() {
                active[i] = i;
                let len = name.len();
                min_len = min_len.min(len);
                max_len = max_len.max(len);
                len_mask |= 1u64 << (len & 63);
            }
            for row in graphs {
                let rname = row.name.as_str();
                let rlen = rname.len();
                if rlen < min_len || rlen > max_len || (len_mask & (1u64 << (rlen & 63))) == 0 {
                    continue;
                }
                let mut k = 0;
                while k < active_len {
                    let idx = active[k];
                    let target = names[idx];
                    if rlen == target.len() && rname == target {
                        found[idx] = Some(row);
                        active_len -= 1;
                        active[k] = active[active_len];
                    } else {
                        k += 1;
                    }
                }
                if active_len == 0 {
                    break;
                }
            }
            return found;
        }
        let mut graph_by_name: HashMap<&str, &crate::manifest::GraphRow> =
            HashMap::with_capacity(graphs.len());
        for row in graphs {
            graph_by_name.entry(row.name.as_str()).or_insert(row);
        }
        names
            .iter()
            .map(|&name| graph_by_name.get(name).copied())
            .collect()
    }

    /// Resolve `FileRow`s for a list of target filenames, scanning `dir.files`
    /// directly with length-mask pre-filtering and compact swap-remove early
    /// exit when `targets.len() <= 32` instead of allocating and hashing an
    /// ~11,500-entry `HashMap` of every cubin file on each small graph batch.
    /// Preserves exact first-match semantics.
    fn lookup_file_rows<'a>(
        files: &'a [crate::manifest::FileRow],
        targets: &[&str],
    ) -> Vec<Option<&'a crate::manifest::FileRow>> {
        if targets.is_empty() {
            return Vec::new();
        }
        if targets.len() == 1 {
            let target = targets[0];
            let tlen = target.len();
            return vec![files
                .iter()
                .find(|file| file.name.len() == tlen && file.name == target)];
        }
        if targets.len() <= 32 {
            let mut found: Vec<Option<&'a crate::manifest::FileRow>> = vec![None; targets.len()];
            let mut active = [0usize; 32];
            let mut active_len = targets.len();
            let mut min_len = usize::MAX;
            let mut max_len = 0usize;
            let mut len_mask = 0u64;
            let mut common_first = targets[0].as_bytes().first().copied();
            for (i, &target) in targets.iter().enumerate() {
                active[i] = i;
                let len = target.len();
                min_len = min_len.min(len);
                max_len = max_len.max(len);
                len_mask |= 1u64 << (len & 63);
                if common_first != target.as_bytes().first().copied() {
                    common_first = None;
                }
            }
            for file in files {
                let fname = file.name.as_str();
                let flen = fname.len();
                if flen < min_len || flen > max_len || (len_mask & (1u64 << (flen & 63))) == 0 {
                    continue;
                }
                if let Some(b0) = common_first {
                    if fname.as_bytes()[0] != b0 {
                        continue;
                    }
                }
                let mut k = 0;
                while k < active_len {
                    let idx = active[k];
                    let target = targets[idx];
                    if flen == target.len() && fname == target {
                        found[idx] = Some(file);
                        active_len -= 1;
                        active[k] = active[active_len];
                    } else {
                        k += 1;
                    }
                }
                if active_len == 0 {
                    break;
                }
            }
            return found;
        }
        // Inverted target map when `targets.len() > 32`: hash only the
        // requested target names (e.g. ~171 graphs) instead of all ~11,500
        // `FileRow` entries, using length-mask + common-first-byte pre-filters
        // to skip non-matching rows in O(1) without hashing and `remove` to
        // preserve exact first-match semantics with early exit.
        let mut target_idx: HashMap<&str, usize> = HashMap::with_capacity(targets.len());
        let mut dup_from: Vec<Option<usize>> = Vec::new();
        let mut min_len = usize::MAX;
        let mut max_len = 0usize;
        let mut len_mask = 0u64;
        let mut common_first = targets[0].as_bytes().first().copied();
        for (i, &target) in targets.iter().enumerate() {
            if let Some(&first) = target_idx.get(target) {
                if dup_from.is_empty() {
                    dup_from.resize(targets.len(), None);
                }
                dup_from[i] = Some(first);
            } else {
                target_idx.insert(target, i);
                let len = target.len();
                min_len = min_len.min(len);
                max_len = max_len.max(len);
                len_mask |= 1u64 << (len & 63);
                if common_first != target.as_bytes().first().copied() {
                    common_first = None;
                }
            }
        }
        let mut found: Vec<Option<&'a crate::manifest::FileRow>> = vec![None; targets.len()];
        for file in files {
            let fname = file.name.as_str();
            let flen = fname.len();
            if flen < min_len || flen > max_len || (len_mask & (1u64 << (flen & 63))) == 0 {
                continue;
            }
            if let Some(b0) = common_first {
                if fname.as_bytes()[0] != b0 {
                    continue;
                }
            }
            if let Some(idx) = target_idx.remove(fname) {
                found[idx] = Some(file);
                if target_idx.is_empty() {
                    break;
                }
            }
        }
        for (i, src) in dup_from.into_iter().enumerate() {
            if let Some(first) = src {
                found[i] = found[first];
            }
        }
        found
    }

    /// Deduplicate graph target filenames preserving first-seen order, using a
    /// `HashMap` when `graph_rows.len() > 32` to avoid `O(N^2)` linear scans.
    fn dedup_target_files<'a>(
        graph_rows: &[Option<&'a crate::manifest::GraphRow>],
    ) -> (Vec<&'a str>, Vec<Option<usize>>) {
        let mut target_files: Vec<&'a str> = Vec::with_capacity(graph_rows.len());
        let mut target_idx_for_slot: Vec<Option<usize>> = Vec::with_capacity(graph_rows.len());
        let mut file_to_idx: Option<HashMap<&'a str, usize>> = if graph_rows.len() > 32 {
            Some(HashMap::with_capacity(graph_rows.len()))
        } else {
            None
        };
        for row in graph_rows {
            if let Some(row) = row {
                let fname = row.file.as_str();
                let existing = match file_to_idx.as_ref() {
                    Some(map) => map.get(fname).copied(),
                    None => target_files.iter().position(|&t| t == fname),
                };
                let idx = match existing {
                    Some(i) => i,
                    None => {
                        let i = target_files.len();
                        target_files.push(fname);
                        if let Some(map) = file_to_idx.as_mut() {
                            map.insert(fname, i);
                        }
                        i
                    }
                };
                target_idx_for_slot.push(Some(idx));
            } else {
                target_idx_for_slot.push(None);
            }
        }
        (target_files, target_idx_for_slot)
    }

    /// Read a selected batch of rank-0 graph blobs directly from authenticated
    /// Payload-2 resources in parallel without cloning `self.directory`.
    ///
    /// Returns one entry per requested name in exact order:
    /// - `Ok(Some(bytes))` when decoded directly from a resource span;
    /// - `Ok(None)` when the span is not a single `MaterializeOp::Resource`
    ///   step (caller falls back to `Package::read_payload`);
    /// - `Err(_)` when that graph name/file/resource failed.
    pub fn read_graph_blobs_direct(
        &self,
        names: &[&str],
        max_workers: usize,
    ) -> Result<Vec<Result<Option<Vec<u8>>>>> {
        self.require_authenticated()?;
        if names.is_empty() {
            return Ok(Vec::new());
        }
        let dir = &self.directory;
        let graph_rows = Self::lookup_graph_rows(&dir.graphs, names);
        let (target_files, target_idx_for_slot) = Self::dedup_target_files(&graph_rows);
        let resolved_files = Self::lookup_file_rows(&dir.files, &target_files);
        let mut unique_spans: Vec<(u64, u64)> = Vec::new();
        let mut span_to_unique: Option<HashMap<(u64, u64), usize>> = if names.len() > 32 {
            Some(HashMap::with_capacity(names.len()))
        } else {
            None
        };
        let mut remaining: Vec<usize> = Vec::new();
        let mut slot_plan: Vec<Result<usize>> = Vec::with_capacity(names.len());
        for ((&name, row), target_idx) in names
            .iter()
            .zip(&graph_rows)
            .zip(target_idx_for_slot)
        {
            let Some(row) = row else {
                slot_plan.push(Err(Error::Graph(format!("no graph named {name}"))));
                continue;
            };
            let Some(file) = target_idx.and_then(|i| resolved_files[i]) else {
                slot_plan.push(Err(Error::Graph(format!(
                    "graph {} has no file row",
                    row.file
                ))));
                continue;
            };
            let key = (file.offset, file.size);
            let existing = match span_to_unique.as_ref() {
                Some(map) => map.get(&key).copied(),
                None => unique_spans.iter().position(|&k| k == key),
            };
            let u = match existing {
                Some(u) => {
                    remaining[u] += 1;
                    u
                }
                None => {
                    let u = unique_spans.len();
                    unique_spans.push(key);
                    if let Some(map) = span_to_unique.as_mut() {
                        map.insert(key, u);
                    }
                    remaining.push(1);
                    u
                }
            };
            slot_plan.push(Ok(u));
        }
        let mut decoded: Vec<Option<Result<Option<Vec<u8>>>>> = self
            .try_read_resources_parallel_with_max_workers(&unique_spans, max_workers)?
            .into_iter()
            .map(Some)
            .collect();
        let mut out = Vec::with_capacity(names.len());
        for plan in slot_plan {
            let u = match plan {
                Ok(u) => u,
                Err(e) => {
                    out.push(Err(e));
                    continue;
                }
            };
            remaining[u] -= 1;
            let res = if remaining[u] == 0 {
                decoded[u].take().expect("unique blob taken on last use")
            } else {
                match decoded[u].as_ref().expect("unique blob present for alias") {
                    Ok(opt) => Ok(opt.clone()),
                    Err(e) => Err(Error::Container(e.to_string())),
                }
            };
            out.push(res);
        }
        Ok(out)
    }

    /// Read a selected batch of rank-local graphs directly from authenticated
    /// Payload-2 resources in parallel.
    ///
    /// Callers must have already checked rank membership (`Package::prepare_rank_read`).
    /// Returns `Ok(None)` only for spans that are not single `MaterializeOp::Resource`
    /// steps so the caller can fall back to `Package::read_payload`.
    pub fn read_rank_graphs_direct(
        &self,
        rank: u32,
        names: &[&str],
        max_workers: usize,
    ) -> Result<Vec<Result<Option<crate::rank::graph::RankGraph>>>> {
        self.require_authenticated()?;
        if names.is_empty() {
            return Ok(Vec::new());
        }
        let view = self.rank_view(rank)?;
        let dir = &view.directory;
        let graph_rows = Self::lookup_graph_rows(&dir.graphs, names);
        let (target_files, target_idx_for_slot) = Self::dedup_target_files(&graph_rows);
        let resolved_files = Self::lookup_file_rows(&dir.files, &target_files);
        let binding_by_name: Option<HashMap<&str, &crate::payload2::RankGraphBinding>> =
            if names.len() > 32 {
                let mut map = HashMap::with_capacity(view.graphs.len());
                for binding in &view.graphs {
                    map.entry(binding.name.as_str()).or_insert(binding);
                }
                Some(map)
            } else {
                None
            };
        let mut unique_spans: Vec<(u64, u64)> = Vec::new();
        let mut span_to_unique: Option<HashMap<(u64, u64), usize>> = if names.len() > 32 {
            Some(HashMap::with_capacity(names.len()))
        } else {
            None
        };
        let mut remaining: Vec<usize> = Vec::new();
        let mut slot_plan: Vec<Result<(&crate::manifest::GraphRow, usize)>> =
            Vec::with_capacity(names.len());
        for ((&name, row), target_idx) in names
            .iter()
            .zip(&graph_rows)
            .zip(target_idx_for_slot)
        {
            let Some(row) = row else {
                slot_plan.push(Err(Error::Graph(format!(
                    "rank {rank} has no graph named {name}"
                ))));
                continue;
            };
            let Some(file) = target_idx.and_then(|i| resolved_files[i]) else {
                slot_plan.push(Err(Error::Graph(format!(
                    "rank {rank} graph {} has no file row",
                    row.file
                ))));
                continue;
            };
            let key = (file.offset, file.size);
            let existing = match span_to_unique.as_ref() {
                Some(map) => map.get(&key).copied(),
                None => unique_spans.iter().position(|&k| k == key),
            };
            let u = match existing {
                Some(u) => {
                    remaining[u] += 1;
                    u
                }
                None => {
                    let u = unique_spans.len();
                    unique_spans.push(key);
                    if let Some(map) = span_to_unique.as_mut() {
                        map.insert(key, u);
                    }
                    remaining.push(1);
                    u
                }
            };
            slot_plan.push(Ok((row, u)));
        }
        let mut decoded: Vec<Option<Result<Option<Vec<u8>>>>> = self
            .try_read_resources_parallel_with_max_workers(&unique_spans, max_workers)?
            .into_iter()
            .map(Some)
            .collect();
        let mut out = Vec::with_capacity(names.len());
        for plan in slot_plan {
            let (row, u) = match plan {
                Ok(entry) => entry,
                Err(e) => {
                    out.push(Err(e));
                    continue;
                }
            };
            remaining[u] -= 1;
            let bytes_res = if remaining[u] == 0 {
                decoded[u].take().expect("unique blob taken on last use")
            } else {
                match decoded[u].as_ref().expect("unique blob present for alias") {
                    Ok(opt) => Ok(opt.clone()),
                    Err(e) => Err(Error::Container(e.to_string())),
                }
            };
            match bytes_res {
                Ok(Some(bytes)) => {
                    let binding = match binding_by_name.as_ref() {
                        Some(map) => map.get(row.name.as_str()).copied().cloned(),
                        None => view
                            .graphs
                            .iter()
                            .find(|b| b.name == row.name)
                            .cloned(),
                    };
                    out.push(Ok(Some(crate::rank::graph::RankGraph {
                        rank: rank as crate::rank::RankId,
                        name: row.name.clone(),
                        row: row.clone(),
                        binding,
                        bytes,
                    })));
                }
                Ok(None) => out.push(Ok(None)),
                Err(e) => out.push(Err(e)),
            }
        }
        Ok(out)
    }

    /// Stream a sequence of graph names directly from authenticated Payload-2
    /// resources through a persistent bounded worker pool, running `transform`
    /// (protobuf parsing / rank lowering) end-to-end on each worker thread and
    /// delivering completed items to `consume` in exact input order `0..names.len()`.
    ///
    /// Compared with windowed batch prefetch:
    /// - Resolves directory rows, resource spans, and file admission stamps once
    ///   for the whole stream instead of once per 8-graph window;
    /// - Spawns one scoped worker pool per pass (each worker holding one
    ///   [`Sources`] handle) instead of separate decompress and lower pools per
    ///   window;
    /// - Delivers graph `0` to the caller as soon as graph `0` finishes instead
    ///   of waiting behind an 8-graph cold-start barrier, while keeping at most
    ///   `max_inflight` graphs ahead of `consume` in host memory.
    ///
    /// `consume` receives `(index, result, wait)` where `result` is:
    /// - `Ok(Some(value))`: decoded and transformed directly from Payload-2;
    /// - `Ok(None)`: not a single `MaterializeOp::Resource` step (caller falls
    ///   back to `Package::read_payload`);
    /// - `Err(message)`: isolated per-graph or stream decode error.
    ///
    /// `wait` is `Some((wait_start, wait_elapsed))` when the consumer thread had
    /// to wait on a worker to produce `index`, or `None` when `index` was already
    /// ready. Returning `false` from `consume` cancels remaining workers cleanly.
    #[allow(clippy::too_many_arguments)]
    pub fn stream_graphs_direct<T, F, C>(
        &self,
        rank: Option<u32>,
        names: &[&str],
        max_workers: usize,
        max_inflight: usize,
        cancel: &AtomicBool,
        transform: F,
        consume: C,
    ) -> Result<()>
    where
        T: Send,
        F: Fn(DirectGraphRaw) -> std::result::Result<T, String> + Sync,
        C: FnMut(
            usize,
            std::result::Result<Option<T>, String>,
            Option<(Instant, Duration)>,
        ) -> bool,
    {
        self.stream_graphs_direct_indexed(
            rank,
            names,
            max_workers,
            max_inflight,
            cancel,
            |_idx, raw| transform(raw),
            consume,
        )
    }

    /// Same as [`Self::stream_graphs_direct`], also passing the item's `0..names.len()`
    /// index to `transform` on the worker thread so callers can associate
    /// rank-0 payloads or per-item build policy with each streamed graph.
    #[allow(clippy::too_many_arguments)]
    pub fn stream_graphs_direct_indexed<T, F, C>(
        &self,
        rank: Option<u32>,
        names: &[&str],
        max_workers: usize,
        max_inflight: usize,
        cancel: &AtomicBool,
        transform: F,
        mut consume: C,
    ) -> Result<()>
    where
        T: Send,
        F: Fn(usize, DirectGraphRaw) -> std::result::Result<T, String> + Sync,
        C: FnMut(
            usize,
            std::result::Result<Option<T>, String>,
            Option<(Instant, Duration)>,
        ) -> bool,
    {
        self.require_authenticated()?;
        if names.is_empty() || cancel.load(Ordering::Acquire) {
            return Ok(());
        }
        let _foreground = self.pacing.enter();

        enum PlanEntry<'a> {
            Direct {
                resource: &'a Resource,
                scope: StepScope,
                rank_meta: Option<(u32, &'a crate::manifest::GraphRow, Option<&'a RankGraphBinding>)>,
            },
            NeedsFallback,
            Err(String),
        }

        let entries: Vec<PlanEntry<'_>> = match rank {
            Some(rank_u32) => {
                let view = self.rank_view(rank_u32)?;
                let dir = &view.directory;
                let graph_rows = Self::lookup_graph_rows(&dir.graphs, names);
                let mut target_files: Vec<&str> = Vec::with_capacity(names.len());
                let mut target_idx_for_slot: Vec<Option<usize>> = Vec::with_capacity(names.len());
                let mut target_map: Option<HashMap<&str, usize>> = if names.len() > 32 {
                    Some(HashMap::with_capacity(names.len()))
                } else {
                    None
                };
                for row in &graph_rows {
                    if let Some(row) = row {
                        let fname = row.file.as_str();
                        let idx = match target_map.as_mut() {
                            Some(map) => {
                                let next = target_files.len();
                                *map.entry(fname).or_insert_with(|| {
                                    target_files.push(fname);
                                    next
                                })
                            }
                            None => match target_files.iter().position(|&t| t == fname) {
                                Some(i) => i,
                                None => {
                                    let i = target_files.len();
                                    target_files.push(fname);
                                    i
                                }
                            },
                        };
                        target_idx_for_slot.push(Some(idx));
                    } else {
                        target_idx_for_slot.push(None);
                    }
                }
                let resolved_files = Self::lookup_file_rows(&dir.files, &target_files);
                let binding_by_name: Option<HashMap<&str, &RankGraphBinding>> =
                    if names.len() > 32 {
                        let mut map = HashMap::with_capacity(view.graphs.len());
                        for binding in &view.graphs {
                            map.entry(binding.name.as_str()).or_insert(binding);
                        }
                        Some(map)
                    } else {
                        None
                    };
                let mut out = Vec::with_capacity(names.len());
                for ((&name, row), target_idx) in names
                    .iter()
                    .zip(&graph_rows)
                    .zip(target_idx_for_slot)
                {
                    let Some(row) = row else {
                        out.push(PlanEntry::Err(
                            Error::Graph(format!("rank {rank_u32} has no graph named {name}"))
                                .to_string(),
                        ));
                        continue;
                    };
                    let Some(file) = target_idx.and_then(|i| resolved_files[i]) else {
                        out.push(PlanEntry::Err(
                            Error::Graph(format!(
                                "rank {rank_u32} graph {} has no file row",
                                row.file
                            ))
                            .to_string(),
                        ));
                        continue;
                    };
                    match self.find_planned_resource(file.offset, file.size) {
                        Ok(Some((resource, scope))) => {
                            let binding = match binding_by_name.as_ref() {
                                Some(map) => map.get(row.name.as_str()).copied(),
                                None => view.graphs.iter().find(|b| b.name == row.name),
                            };
                            out.push(PlanEntry::Direct {
                                resource,
                                scope,
                                rank_meta: Some((rank_u32, row, binding)),
                            });
                        }
                        Ok(None) => out.push(PlanEntry::NeedsFallback),
                        Err(e) => out.push(PlanEntry::Err(e.to_string())),
                    }
                }
                out
            }
            None => {
                let dir = &self.directory;
                let graph_rows = Self::lookup_graph_rows(&dir.graphs, names);
                let mut target_files: Vec<&str> = Vec::with_capacity(names.len());
                let mut target_idx_for_slot: Vec<Option<usize>> = Vec::with_capacity(names.len());
                let mut target_map: Option<HashMap<&str, usize>> = if names.len() > 32 {
                    Some(HashMap::with_capacity(names.len()))
                } else {
                    None
                };
                for row in &graph_rows {
                    if let Some(row) = row {
                        let fname = row.file.as_str();
                        let idx = match target_map.as_mut() {
                            Some(map) => {
                                let next = target_files.len();
                                *map.entry(fname).or_insert_with(|| {
                                    target_files.push(fname);
                                    next
                                })
                            }
                            None => match target_files.iter().position(|&t| t == fname) {
                                Some(i) => i,
                                None => {
                                    let i = target_files.len();
                                    target_files.push(fname);
                                    i
                                }
                            },
                        };
                        target_idx_for_slot.push(Some(idx));
                    } else {
                        target_idx_for_slot.push(None);
                    }
                }
                let resolved_files = Self::lookup_file_rows(&dir.files, &target_files);
                let mut out = Vec::with_capacity(names.len());
                for ((&name, row), target_idx) in names
                    .iter()
                    .zip(&graph_rows)
                    .zip(target_idx_for_slot)
                {
                    let Some(row) = row else {
                        out.push(PlanEntry::Err(
                            Error::Graph(format!("no graph named {name}")).to_string(),
                        ));
                        continue;
                    };
                    let Some(file) = target_idx.and_then(|i| resolved_files[i]) else {
                        out.push(PlanEntry::Err(
                            Error::Graph(format!("graph {} has no file row", row.file))
                                .to_string(),
                        ));
                        continue;
                    };
                    match self.find_planned_resource(file.offset, file.size) {
                        Ok(Some((resource, scope))) => out.push(PlanEntry::Direct {
                            resource,
                            scope,
                            rank_meta: None,
                        }),
                        Ok(None) => out.push(PlanEntry::NeedsFallback),
                        Err(e) => out.push(PlanEntry::Err(e.to_string())),
                    }
                }
                out
            }
        };

        // Verify each touched source file's admission stamp once for the whole stream.
        let mut checked_files: HashSet<&str> = HashSet::new();
        for entry in &entries {
            if let PlanEntry::Direct { resource, .. } = entry {
                if let Ok(file) = self.resource_file(resource) {
                    if checked_files.insert(file) {
                        self.check_file_stamp(file)?;
                    }
                }
            }
        }

        let decode_one = |sources: &mut Sources,
                          idx: usize,
                          entry: &PlanEntry<'_>|
         -> std::result::Result<Option<T>, String> {
            match entry {
                PlanEntry::NeedsFallback => Ok(None),
                PlanEntry::Err(msg) => Err(msg.clone()),
                PlanEntry::Direct {
                    resource,
                    scope,
                    rank_meta,
                } => {
                    let bytes = self
                        .read_planned_resource_unchecked_stamp(sources, resource, *scope)
                        .map_err(|e| e.to_string())?;
                    if cancel.load(Ordering::Acquire) {
                        return Ok(None);
                    }
                    let raw = match rank_meta {
                        Some((rank_u32, row, binding)) => {
                            DirectGraphRaw::Rank(Box::new(crate::rank::graph::RankGraph {
                                rank: *rank_u32 as crate::rank::RankId,
                                name: row.name.clone(),
                                row: (*row).clone(),
                                binding: binding.cloned(),
                                bytes,
                            }))
                        }
                        None => DirectGraphRaw::RankZero(bytes),
                    };
                    transform(idx, raw).map(Some)
                }
            }
        };

        let n = entries.len();
        if n == 1 || max_workers == 0 {
            let mut sources = self.take_sources()?;
            for (idx, entry) in entries.iter().enumerate() {
                if cancel.load(Ordering::Acquire) {
                    break;
                }
                let res = decode_one(&mut sources, idx, entry);
                if !consume(idx, res, None) {
                    break;
                }
            }
            return Ok(());
        }

        let workers = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
            .min(max_workers)
            .min(n)
            .max(1);
        let window = max_inflight.max(workers).min(n);

        struct StreamState<T> {
            slots: Vec<Option<std::result::Result<Option<T>, String>>>,
            next_claim: usize,
            consumed: usize,
            stopped: bool,
            fatal: Option<String>,
        }
        struct WorkerExitGuard<'a, T> {
            state: &'a Mutex<StreamState<T>>,
            ready_cv: &'a Condvar,
            space_cv: &'a Condvar,
            normal_exit: bool,
        }
        impl<T> Drop for WorkerExitGuard<'_, T> {
            fn drop(&mut self) {
                if !self.normal_exit {
                    let mut guard = self
                        .state
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    guard
                        .fatal
                        .get_or_insert_with(|| "graph prefetch worker panicked".to_string());
                    guard.stopped = true;
                    self.ready_cv.notify_all();
                    self.space_cv.notify_all();
                }
            }
        }

        let state = Mutex::new(StreamState {
            slots: (0..n).map(|_| None).collect(),
            next_claim: 0,
            consumed: 0,
            stopped: false,
            fatal: None,
        });
        let ready_cv = Condvar::new();
        let space_cv = Condvar::new();

        std::thread::scope(|scope| -> Result<()> {
            let mut handles = Vec::with_capacity(workers);
            for worker_id in 0..workers {
                let state_ref = &state;
                let ready_ref = &ready_cv;
                let space_ref = &space_cv;
                let entries_ref = &entries;
                let decode_ref = &decode_one;
                if let Ok(handle) = std::thread::Builder::new()
                    .name(format!("ember-p2-stream-{worker_id}"))
                    .spawn_scoped(scope, move || {
                        let mut exit_guard = WorkerExitGuard {
                            state: state_ref,
                            ready_cv: ready_ref,
                            space_cv: space_ref,
                            normal_exit: false,
                        };
                        let mut sources = match self.take_sources() {
                            Ok(s) => s,
                            Err(error) => {
                                let mut guard = state_ref
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                                guard.fatal.get_or_insert_with(|| error.to_string());
                                guard.stopped = true;
                                ready_ref.notify_all();
                                space_ref.notify_all();
                                exit_guard.normal_exit = true;
                                return;
                            }
                        };
                        loop {
                            let idx = {
                                let mut guard = state_ref
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                                while !guard.stopped
                                    && !cancel.load(Ordering::Acquire)
                                    && guard.next_claim < n
                                    && guard.next_claim >= guard.consumed.saturating_add(window)
                                {
                                    guard = space_ref
                                        .wait(guard)
                                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                                }
                                if guard.stopped
                                    || cancel.load(Ordering::Acquire)
                                    || guard.next_claim >= n
                                {
                                    break;
                                }
                                let idx = guard.next_claim;
                                guard.next_claim += 1;
                                idx
                            };
                            let res = decode_ref(&mut sources, idx, &entries_ref[idx]);
                            let mut guard = state_ref
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            if guard.stopped || cancel.load(Ordering::Acquire) {
                                guard.stopped = true;
                                ready_ref.notify_all();
                                space_ref.notify_all();
                                break;
                            }
                            guard.slots[idx] = Some(res);
                            if idx == guard.consumed {
                                ready_ref.notify_one();
                            }
                        }
                        exit_guard.normal_exit = true;
                    })
                {
                    handles.push(handle);
                }
            }

            if handles.is_empty() {
                // Fallback if OS thread creation was completely refused.
                let mut sources = self.take_sources()?;
                for (idx, entry) in entries.iter().enumerate() {
                    if cancel.load(Ordering::Acquire) {
                        break;
                    }
                    let res = decode_one(&mut sources, idx, entry);
                    if !consume(idx, res, None) {
                        break;
                    }
                }
                return Ok(());
            }

            for idx in 0..n {
                if cancel.load(Ordering::Acquire) {
                    let mut guard = state
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    guard.stopped = true;
                    space_cv.notify_all();
                    break;
                }
                let (slot, fatal, wait_record) = {
                    let mut guard = state
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let wait_start = if guard.slots[idx].is_none() && !guard.stopped {
                        Some(Instant::now())
                    } else {
                        None
                    };
                    while guard.slots[idx].is_none() && !guard.stopped {
                        if cancel.load(Ordering::Acquire) {
                            guard.stopped = true;
                            space_cv.notify_all();
                            break;
                        }
                        let (next_guard, _) = ready_cv
                            .wait_timeout(guard, Duration::from_millis(50))
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        guard = next_guard;
                    }
                    let wait_record = wait_start.map(|s| (s, s.elapsed()));
                    let slot = guard.slots[idx].take();
                    if slot.is_some() {
                        guard.consumed = idx + 1;
                        space_cv.notify_one();
                        (slot, None, wait_record)
                    } else {
                        (None, guard.fatal.clone(), wait_record)
                    }
                };
                match slot {
                    Some(res) => {
                        if !consume(idx, res, wait_record) {
                            let mut guard = state
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            guard.stopped = true;
                            space_cv.notify_all();
                            break;
                        }
                    }
                    None => {
                        if let Some(msg) = fatal {
                            let _ = consume(idx, Err(msg), wait_record);
                        }
                        break;
                    }
                }
            }

            {
                let mut guard = state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard.stopped = true;
                space_cv.notify_all();
            }
            for handle in handles {
                let _ = handle.join();
            }
            Ok(())
        })
    }

    fn read_planned_resource_with(
        &self,
        sources: &mut Sources,
        resource: &Resource,
        scope: StepScope,
    ) -> Result<Vec<u8>> {
        self.check_file_stamp(self.resource_file(resource)?)?;
        self.read_planned_resource_unchecked_stamp(sources, resource, scope)
    }

    fn read_planned_resource_unchecked_stamp(
        &self,
        sources: &mut Sources,
        resource: &Resource,
        scope: StepScope,
    ) -> Result<Vec<u8>> {
        // Ensure missing-location errors keep per-item precedence when the
        // pre-batch deduplicated stamp check skipped an unresolved resource.
        let _ = self.resource_file(resource)?;
        let descriptors = self.descriptors_for_scope(scope)?;
        let verify_whole = !self.trusts_receipt_whole_payload();
        sources
            .decompress_resource_checked(resource, descriptors, &self.locations, verify_whole)
            .map_err(|error| match error {
                Error::Container(message) if !message.starts_with("executable resource") => {
                    Error::Container(format!(
                        "executable resource {}: {message}",
                        resource.resource_id
                    ))
                }
                other => other,
            })
    }

    fn find_planned_resource(
        &self,
        offset: u64,
        nbytes: u64,
    ) -> Result<Option<(&Resource, StepScope)>> {
        self.require_authenticated()?;
        let first = self.steps.partition_point(|step| step.offset < offset);
        let Some(step) = self.steps[first..]
            .iter()
            .take_while(|step| step.offset == offset)
            .find(|step| step.size == nbytes && matches!(step.op, MaterializeOp::Resource(_)))
        else {
            return Ok(None);
        };
        let MaterializeOp::Resource(index) = step.op else {
            unreachable!("filtered to a resource step");
        };
        let body = self.body_for_scope(step.scope)?;
        let resource = body.resources.get(index).ok_or_else(|| {
            Error::Manifest(format!(
                "resource plan index {index} is out of range for rank {}",
                match step.scope {
                    StepScope::Rank(rank) => rank,
                    StepScope::Package => 0,
                }
            ))
        })?;
        Ok(Some((resource, step.scope)))
    }

    pub(super) fn planned_resource(&self, offset: u64, nbytes: u64) -> Result<(&Resource, StepScope)> {
        self.require_authenticated()?;
        let _foreground = self.pacing.enter();
        self.find_planned_resource(offset, nbytes)?
            .ok_or_else(|| {
                Error::Container(format!(
                    "no executable resource is planned at +{offset:#x} ({nbytes} B)"
                ))
            })
    }

    /// One Engram plane's stored location: the source container, the absolute
    /// file offset and the signed byte length. This is the address a lazy row
    /// source reads, and it never touches the synthetic image.
    ///
    /// `rank`'s shard is used when the table is partitioned; a shared table
    /// uses the table's own plane. Both planes stay in the signed storage
    /// catalog, so the content id covers them exactly as before.
    pub fn engram_plane_span(
        &self,
        layer: u32,
        rank: u32,
        weights: bool,
    ) -> Result<EngramPlaneSpan> {
        self.require_authenticated()?;
        let engram = self
            .rank_view(rank)?
            .engram
            .as_ref()
            .ok_or_else(|| Error::Manifest("package declares no Engram catalog".into()))?;
        let planned = engram
            .tables
            .iter()
            .find(|table| table.layer == layer)
            .ok_or_else(|| Error::Manifest(format!("Engram catalog has no table {layer}")))?;
        let wire = self
            .engram_wire
            .as_ref()
            .ok_or_else(|| Error::Manifest("package declares no Engram wire catalog".into()))?;
        let table = wire
            .tables
            .iter()
            .find(|table| table.layer == layer)
            .ok_or_else(|| Error::Manifest(format!("Engram catalog has no table {layer}")))?;
        let use_ = if table.shards.is_empty() {
            if weights {
                table.weights.as_ref()
            } else {
                table.scales.as_ref()
            }
        } else {
            let shard = table
                .shards
                .iter()
                .find(|shard| shard.rank == planned.selected_rank)
                .ok_or_else(|| {
                    Error::Manifest(format!(
                        "Engram table {layer} names no partition for rank {}",
                        planned.selected_rank
                    ))
                })?;
            if weights {
                shard.weights.as_ref()
            } else {
                shard.scales.as_ref()
            }
        }
        .ok_or_else(|| {
            Error::Manifest(format!(
                "Engram table {layer} has no {} plane for rank {}",
                if weights { "weights" } else { "scales" },
                planned.selected_rank
            ))
        })?;
        let slice = &use_.slice;
        let size = *self
            .engram_descriptors
            .get(&slice.payload_id)
            .ok_or_else(|| {
                Error::Manifest(format!(
                    "Engram table {layer} plane {} has no signed descriptor",
                    hex::encode(&slice.payload_id)
                ))
            })?;
        let end = slice
            .offset
            .checked_add(slice.nbytes)
            .ok_or_else(|| Error::Manifest("Engram plane range overflows u64".into()))?;
        if end > size {
            return Err(Error::Manifest(format!(
                "Engram table {layer} plane {} +{} (+{} B) exceeds its {size} B descriptor",
                hex::encode(&slice.payload_id),
                slice.offset,
                slice.nbytes
            )));
        }
        let location = self.find_location(&slice.payload_id).ok_or_else(|| {
            Error::Manifest(format!(
                "Engram table {layer} plane {} has no location",
                hex::encode(&slice.payload_id)
            ))
        })?;
        let path = self.source_path(&location.file)?;
        let (base, tensor_len) = if location.file.is_empty() {
            self.primary_layout.tensor_abs(&location.tensor)
        } else {
            let mut sources = self.take_sources()?;
            sources.tensor_abs(&location.file, &location.tensor)?
        }
        .ok_or_else(|| {
            Error::Container(format!(
                "Engram table {layer} plane names tensor {:?} which the container does not hold",
                location.tensor
            ))
        })?;
        if end > tensor_len {
            return Err(Error::Container(format!(
                "Engram table {layer} plane ends at {end} B but tensor {:?} holds {tensor_len} B",
                location.tensor
            )));
        }
        let absolute = base
            .checked_add(slice.offset)
            .ok_or_else(|| Error::Manifest("Engram plane file offset overflows u64".into()))?;
        Ok(EngramPlaneSpan {
            file: path,
            offset: absolute,
            bytes: slice.nbytes,
        })
    }

    /// Re-stat the source files both of `rank`'s Engram planes of `layer` live
    /// in. This is the on-fault admission check for the lazy plane reads; it
    /// never reads a plane byte.
    pub fn check_engram_plane_stamps(&self, layer: u32, rank: u32) -> Result<()> {
        let planned = self
            .rank_view(rank)?
            .engram
            .as_ref()
            .and_then(|engram| engram.tables.iter().find(|table| table.layer == layer))
            .ok_or_else(|| Error::Manifest(format!("Engram catalog has no table {layer}")))?;
        let mut steps = Vec::new();
        for target in [planned.weights_offset, planned.scales_offset] {
            let first = self.steps.partition_point(|step| step.offset < target);
            for (index, step) in self.steps.iter().enumerate().skip(first) {
                if step.offset != target {
                    break;
                }
                if !steps.contains(&index) {
                    steps.push(index);
                }
            }
        }
        self.check_read_stamps(&steps)
    }

    /// The coordinator a request-side Engram row source holds while it stages
    /// rows, so the deferred pass pauses for it exactly like a weight upload.
    pub(crate) fn pacing(&self) -> Arc<VerifyPacing> {
        Arc::clone(&self.pacing)
    }

    pub(super) fn check_slice(&self, slice: &PayloadSlice) -> Result<u64> {
        self.check_slice_in(slice, &self.descriptors)
    }

    pub(super) fn check_slice_in(
        &self,
        slice: &PayloadSlice,
        descriptors: &BTreeMap<Vec<u8>, u64>,
    ) -> Result<u64> {
        let length = *descriptors.get(&slice.payload_id).ok_or_else(|| {
            Error::Manifest(format!(
                "payload slice references {} which the signed package/deployment/rank catalog \
                 does not describe",
                hex::encode(&slice.payload_id)
            ))
        })?;
        if length == 0 {
            return Err(Error::Manifest(format!(
                "payload {} has a zero-length signed descriptor",
                hex::encode(&slice.payload_id)
            )));
        }
        let end = slice
            .offset
            .checked_add(slice.nbytes)
            .ok_or_else(|| Error::Manifest("payload slice range overflows u64".into()))?;
        if slice.nbytes == 0 || end > length {
            return Err(Error::Manifest(format!(
                "payload slice {} +{} (+{} B) exceeds the signed {length} B descriptor",
                hex::encode(&slice.payload_id),
                slice.offset,
                slice.nbytes
            )));
        }
        Ok(length)
    }

    pub(super) fn check_use(&self, value: &PayloadUse, permitted: &[u64]) -> Result<u64> {
        self.check_use_in(value, permitted, &self.descriptors)
    }

    /// The signed descriptor scope a materialization step belongs to.
    pub(super) fn descriptors_for_scope(&self, scope: StepScope) -> Result<&BTreeMap<Vec<u8>, u64>> {
        match scope {
            StepScope::Package => Ok(&self.descriptors),
            StepScope::Rank(rank) => Ok(&self.rank_view(rank)?.descriptors),
        }
    }

    /// The parsed rank body a resource step belongs to.
    pub(super) fn body_for_scope(&self, scope: StepScope) -> Result<&Rank> {
        match scope {
            StepScope::Package => Err(Error::Manifest(
                "a package-scoped step cannot name a rank resource".into(),
            )),
            StepScope::Rank(rank) => Ok(&self.rank_view(rank)?.body),
        }
    }

    pub(super) fn check_use_in(
        &self,
        value: &PayloadUse,
        permitted: &[u64],
        descriptors: &BTreeMap<Vec<u8>, u64>,
    ) -> Result<u64> {
        match value.role {
            0 => {
                return Err(Error::Manifest(
                    "payload use has no role; every payload use must declare one".into(),
                ))
            }
            1..=6 => {}
            other => {
                return Err(Error::Manifest(format!(
                    "payload use declares unknown payload role {other}"
                )))
            }
        }
        if !permitted.is_empty() && !permitted.contains(&value.role) {
            return Err(Error::Manifest(format!(
                "payload use role {} is not permitted for this consumer",
                value.role
            )));
        }
        self.check_slice_in(&value.slice, descriptors)
    }
}

#[cfg(test)]
mod batch_lookup_and_stamp_tests {
    use super::*;
    use crate::manifest::{FileRow, GraphRow};

    fn ref_lookup_files<'a>(files: &'a [FileRow], targets: &[&str]) -> Vec<Option<&'a FileRow>> {
        let mut map: HashMap<&str, &FileRow> = HashMap::with_capacity(files.len());
        for f in files {
            map.entry(f.name.as_str()).or_insert(f);
        }
        targets.iter().map(|&t| map.get(t).copied()).collect()
    }

    fn ref_lookup_graphs<'a>(
        graphs: &'a [GraphRow],
        names: &[&str],
    ) -> Vec<Option<&'a GraphRow>> {
        let mut map: HashMap<&str, &GraphRow> = HashMap::with_capacity(graphs.len());
        for g in graphs {
            map.entry(g.name.as_str()).or_insert(g);
        }
        names.iter().map(|&n| map.get(n).copied()).collect()
    }

    #[test]
    fn lookup_file_rows_matches_hashmap_and_first_match_semantics_at_dsv41_scale() {
        let mut files = Vec::with_capacity(11_500);
        for i in 0..10_804u64 {
            files.push(FileRow {
                name: format!("resource-{i}-{i}"),
                offset: i * 1024,
                size: 512,
            });
        }
        for i in 0..80u64 {
            files.push(FileRow {
                name: format!("resource-{}-{}", 10_804 + i, 20_000 + i),
                offset: (10_804 + i) * 1024,
                size: 4096,
            });
        }
        // Append a duplicate row with a different offset to verify exact first-match semantics.
        files.push(FileRow {
            name: "resource-10804-20000".into(),
            offset: 999_999_999,
            size: 1,
        });
        files.push(FileRow {
            name: "alt-prefix-graph".into(),
            offset: 777_777,
            size: 42,
        });

        let pool: Vec<String> = (0..64)
            .map(|i| match i {
                0 => "resource-10804-20000".to_string(),
                1 => "missing-graph".to_string(),
                2 => "resource-10804-20000".to_string(), // duplicate target
                3 => "alt-prefix-graph".to_string(),
                _ => format!("resource-{}-{}", 10_804 + (i % 75), 20_000 + (i % 75)),
            })
            .collect();
        let refs: Vec<&str> = pool.iter().map(String::as_str).collect();
        for n in [0usize, 1, 2, 8, 16, 32, 33, 64] {
            let slice = &refs[..n];
            let got: Vec<Option<(u64, u64)>> = Payload2::lookup_file_rows(&files, slice)
                .into_iter()
                .map(|r| r.map(|f| (f.offset, f.size)))
                .collect();
            let want: Vec<Option<(u64, u64)>> = ref_lookup_files(&files, slice)
                .into_iter()
                .map(|r| r.map(|f| (f.offset, f.size)))
                .collect();
            assert_eq!(got, want, "mismatch for n={n}");
        }
        // Single-target common-first miss and hit
        let single_hit = Payload2::lookup_file_rows(&files, &["resource-10804-20000"]);
        assert_eq!(single_hit[0].unwrap().offset, 10_804 * 1024);
    }

    #[test]
    fn lookup_graph_rows_matches_hashmap_across_small_and_large_batches() {
        let mut graphs = Vec::with_capacity(82);
        for i in 0..80usize {
            graphs.push(GraphRow {
                name: format!("decode_{i}"),
                kind: 0,
                flags: None,
                file: format!("resource-{i}-{i}"),
                non_edge_records: 0,
                edge_records: 0,
                kernel_ids: Vec::new(),
            });
        }
        // Duplicate graph name to verify first-match semantics.
        graphs.push(GraphRow {
            name: "decode_0".into(),
            kind: 0,
            flags: None,
            file: "second-decode-0".into(),
            non_edge_records: 0,
            edge_records: 0,
            kernel_ids: Vec::new(),
        });
        let pool: Vec<String> = (0..40)
            .map(|i| match i {
                0 => "decode_0".into(),
                1 => "does_not_exist".into(),
                2 => "decode_0".into(),
                _ => format!("decode_{}", i % 79),
            })
            .collect();
        let refs: Vec<&str> = pool.iter().map(String::as_str).collect();
        for n in [0usize, 1, 2, 8, 16, 32, 33, 40] {
            let slice = &refs[..n];
            let got: Vec<Option<&str>> = Payload2::lookup_graph_rows(&graphs, slice)
                .into_iter()
                .map(|r| r.map(|g| g.file.as_str()))
                .collect();
            let want: Vec<Option<&str>> = ref_lookup_graphs(&graphs, slice)
                .into_iter()
                .map(|r| r.map(|g| g.file.as_str()))
                .collect();
            assert_eq!(got, want, "mismatch for n={n}");
        }
    }

    #[test]
    fn small_direct_slices_read_buffered_without_block_amplification() {
        let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
        let pub_raw = std::fs::read(fixtures.join("publisher-abi5-fixture.json")).unwrap();
        let pub_val: serde_json::Value = serde_json::from_slice(&pub_raw).unwrap();
        let entry = pub_val.as_array().map(|a| &a[0]).unwrap_or(&pub_val);
        let mut p2_key = [0u8; 32];
        for (i, b) in entry["public_key"].as_array().unwrap().iter().enumerate() {
            p2_key[i] = u8::try_from(b.as_u64().unwrap()).unwrap();
        }
        let mut pkg = crate::Package::open(fixtures.join("abi5-ple-spec.safetensors")).unwrap();
        pkg.verify_serving(&p2_key).unwrap();
        let p2 = pkg.payload2_shared().unwrap();
        let slice_step = p2
            .steps
            .iter()
            .find(|s| matches!(s.op, MaterializeOp::Slice(_)) && s.size >= 160)
            .expect("fixture has a stored slice step >= 160 B");

        let mut reader = p2.reader().unwrap();
        let before = reader.io_stats();
        let mut total_req = 0u64;
        for &(delta, len) in &[(0u64, 1u64), (1, 8), (9, 20), (29, 36), (65, 95)] {
            let off = slice_step.offset + delta;
            let got = reader
                .try_read_slice(off, len)
                .unwrap()
                .expect("stored slice returns Some");
            let want = pkg.read_payload(off, len).unwrap();
            assert_eq!(got, want, "mismatch at delta={delta} len={len}");
            total_req += len;
        }
        let after = reader.io_stats();
        assert_eq!(after.requested_bytes - before.requested_bytes, total_req);
        assert_eq!(
            after.fetched_bytes - before.fetched_bytes,
            total_req,
            "small unaligned slices must read buffered (1.00x fetched/requested) instead of 4 KiB O_DIRECT bounce"
        );
    }

    #[test]
    fn dedup_target_files_matches_linear_scan_across_small_and_large_batches() {
        let graphs: Vec<GraphRow> = (0..180usize)
            .map(|i| GraphRow {
                name: format!("g_{i}"),
                kind: 0,
                flags: None,
                file: format!("resource-{}-0", i % 60),
                non_edge_records: 0,
                edge_records: 0,
                kernel_ids: Vec::new(),
            })
            .collect();
        for n in [0usize, 1, 16, 32, 33, 180] {
            let rows: Vec<Option<&GraphRow>> = (0..n)
                .map(|i| if i % 11 == 5 { None } else { Some(&graphs[i]) })
                .collect();
            let (got_files, got_slots) = Payload2::dedup_target_files(&rows);
            let mut want_files: Vec<&str> = Vec::new();
            let mut want_slots: Vec<Option<usize>> = Vec::new();
            for row in &rows {
                if let Some(r) = row {
                    let fname = r.file.as_str();
                    let idx = match want_files.iter().position(|&t| t == fname) {
                        Some(i) => i,
                        None => {
                            let i = want_files.len();
                            want_files.push(fname);
                            i
                        }
                    };
                    want_slots.push(Some(idx));
                } else {
                    want_slots.push(None);
                }
            }
            assert_eq!(got_files, want_files, "files mismatch n={n}");
            assert_eq!(got_slots, want_slots, "slots mismatch n={n}");
        }
    }

    #[test]
    #[ignore = "CPU A/B microbenchmark for inverted lookup_file_rows and O(N) dedup_target_files"]
    fn bench_payload2_direct_lookup_and_dedup() {
        // 11,500 files (11,329 cubins + 171 graphs) matching DSV4.1 Flash packages.
        let mut files: Vec<FileRow> = Vec::with_capacity(11_500);
        for i in 0..11_329usize {
            files.push(FileRow {
                name: format!("modules/cubin_{i:05}.bin"),
                offset: (i as u64) * 4096,
                size: 4096,
            });
        }
        let mut graphs: Vec<GraphRow> = Vec::with_capacity(171);
        for i in 0..171usize {
            let fname = format!("graphs/graph_{i:03}.bin");
            files.push(FileRow {
                name: fname.clone(),
                offset: ((11_329 + i) as u64) * 4096,
                size: 8192,
            });
            graphs.push(GraphRow {
                name: format!("g_{i:03}"),
                kind: 0,
                flags: None,
                file: fname,
                non_edge_records: 0,
                edge_records: 0,
                kernel_ids: Vec::new(),
            });
        }
        let targets: Vec<&str> = graphs.iter().map(|g| g.file.as_str()).collect();
        let row_opts: Vec<Option<&GraphRow>> = graphs.iter().map(Some).collect();

        let iters = 400u32;
        let mut lookup_new_ns = 0.0f64;
        let mut lookup_old_ns = 0.0f64;
        for _ in 0..iters {
            let t0 = std::time::Instant::now();
            let got = Payload2::lookup_file_rows(
                std::hint::black_box(&files),
                std::hint::black_box(&targets),
            );
            std::hint::black_box(got.len());
            lookup_new_ns += t0.elapsed().as_secs_f64() * 1e9;

            let t1 = std::time::Instant::now();
            let want = ref_lookup_files(
                std::hint::black_box(&files),
                std::hint::black_box(&targets),
            );
            std::hint::black_box(want.len());
            lookup_old_ns += t1.elapsed().as_secs_f64() * 1e9;
        }
        let lookup_new_us = lookup_new_ns / (1e3 * f64::from(iters));
        let lookup_old_us = lookup_old_ns / (1e3 * f64::from(iters));

        let dedup_iters = 4_000u32;
        let mut dedup_new_ns = 0.0f64;
        let mut dedup_old_ns = 0.0f64;
        for _ in 0..dedup_iters {
            let t0 = std::time::Instant::now();
            let (f, _) = Payload2::dedup_target_files(std::hint::black_box(&row_opts));
            std::hint::black_box(f.len());
            dedup_new_ns += t0.elapsed().as_secs_f64() * 1e9;

            let t1 = std::time::Instant::now();
            let mut tf: Vec<&str> = Vec::with_capacity(row_opts.len());
            let mut ti: Vec<Option<usize>> = Vec::with_capacity(row_opts.len());
            for row in std::hint::black_box(&row_opts) {
                if let Some(r) = row {
                    let fname = r.file.as_str();
                    let idx = match tf.iter().position(|&t| t == fname) {
                        Some(i) => i,
                        None => {
                            let i = tf.len();
                            tf.push(fname);
                            i
                        }
                    };
                    ti.push(Some(idx));
                } else {
                    ti.push(None);
                }
            }
            std::hint::black_box((tf.len(), ti.len()));
            dedup_old_ns += t1.elapsed().as_secs_f64() * 1e9;
        }
        let dedup_new_us = dedup_new_ns / (1e3 * f64::from(dedup_iters));
        let dedup_old_us = dedup_old_ns / (1e3 * f64::from(dedup_iters));

        eprintln!(
            "BENCH_PAYLOAD2_READ lookup_171_in_11500={lookup_old_us:.1}->{lookup_new_us:.1}us ({:.2}x) | dedup_171={dedup_old_us:.1}->{dedup_new_us:.1}us ({:.2}x)",
            lookup_old_us / lookup_new_us,
            dedup_old_us / dedup_new_us,
        );
    }
}
