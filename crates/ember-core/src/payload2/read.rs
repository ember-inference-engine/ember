//! Direct reads, stored read plans and the lazy synthetic image.

use super::*;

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
                        sources.copy_slice_range(
                            &source.slice,
                            descriptors,
                            &self.locations,
                            delta,
                            buf,
                        )?;
                    }
                    MaterializeOp::Asset(asset_index) => {
                        let plan = self.asset_plans.get(*asset_index).ok_or_else(|| {
                            Error::Manifest("asset plan index is out of range".into())
                        })?;
                        sources.copy_slice_range(
                            &plan.source.slice,
                            &self.descriptors,
                            &self.locations,
                            delta,
                            buf,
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
                    sources.copy_slice_range(
                        &source.slice,
                        descriptors,
                        &self.locations,
                        delta,
                        into,
                    )?;
                }
                MaterializeOp::Asset(asset_index) => {
                    let plan = self.asset_plans.get(*asset_index).ok_or_else(|| {
                        Error::Manifest("asset plan index is out of range".into())
                    })?;
                    sources.copy_slice_range(
                        &plan.source.slice,
                        &self.descriptors,
                        &self.locations,
                        delta,
                        into,
                    )?;
                }
                MaterializeOp::Resource(_) => unreachable!("filtered above"),
            }
        }
        Ok(true)
    }

    /// Every planned step that intersects `[offset, end`, after proving the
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
                        .read_planned_resource_with(&mut sources, resource, scope)
                        .map(Some),
                    None => Ok(None),
                })
                .collect());
        }
        type ResourceDecodeResult = Result<Option<Vec<u8>>>;
        let chunk = spans.len().div_ceil(workers);
        let chunk_count = spans.len().div_ceil(chunk);
        let results: Vec<ResourceDecodeResult> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(chunk_count);
            let mut buckets: Vec<Option<Vec<ResourceDecodeResult>>> =
                (0..chunk_count).map(|_| None).collect();
            for (worker_idx, slice) in planned.chunks(chunk).enumerate() {
                let slice_len = slice.len();
                let run_chunk = move || -> Vec<ResourceDecodeResult> {
                    let mut sources = match self.take_sources() {
                        Ok(sources) => sources,
                        Err(error) => {
                            let msg = error.to_string();
                            return (0..slice_len)
                                .map(|_| Err(Error::Container(msg.clone())))
                                .collect();
                        }
                    };
                    let mut out = Vec::with_capacity(slice_len);
                    for entry in slice {
                        match *entry {
                            Some((resource, step_scope)) => out.push(
                                self.read_planned_resource_with(&mut sources, resource, step_scope)
                                    .map(Some),
                            ),
                            None => out.push(Ok(None)),
                        }
                    }
                    out
                };
                match std::thread::Builder::new().spawn_scoped(scope, run_chunk) {
                    Ok(handle) => handles.push((worker_idx, slice_len, handle)),
                    Err(_) => buckets[worker_idx] = Some(run_chunk()),
                }
            }
            for (worker_idx, slice_len, handle) in handles {
                let chunk_res = handle.join().unwrap_or_else(|_| {
                    (0..slice_len)
                        .map(|_| Err(Error::Container("resource decode worker panicked".into())))
                        .collect()
                });
                buckets[worker_idx] = Some(chunk_res);
            }
            buckets.into_iter().flatten().flatten().collect()
        });
        Ok(results)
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
        let mut graph_by_name: HashMap<&str, &crate::manifest::GraphRow> =
            HashMap::with_capacity(dir.graphs.len());
        for row in &dir.graphs {
            graph_by_name.entry(row.name.as_str()).or_insert(row);
        }
        let mut file_by_name: HashMap<&str, &crate::manifest::FileRow> =
            HashMap::with_capacity(dir.files.len());
        for file in &dir.files {
            file_by_name.entry(file.name.as_str()).or_insert(file);
        }
        let mut unique_spans: Vec<(u64, u64)> = Vec::new();
        let mut span_to_unique: HashMap<(u64, u64), usize> = HashMap::new();
        let mut remaining: Vec<usize> = Vec::new();
        let mut slot_plan: Vec<Result<usize>> = Vec::with_capacity(names.len());
        for &name in names {
            let Some(&row) = graph_by_name.get(name) else {
                slot_plan.push(Err(Error::Graph(format!("no graph named {name}"))));
                continue;
            };
            let Some(&file) = file_by_name.get(row.file.as_str()) else {
                slot_plan.push(Err(Error::Graph(format!(
                    "graph {} has no file row",
                    row.file
                ))));
                continue;
            };
            let key = (file.offset, file.size);
            let u = match span_to_unique.get(&key) {
                Some(&u) => {
                    remaining[u] += 1;
                    u
                }
                None => {
                    let u = unique_spans.len();
                    unique_spans.push(key);
                    span_to_unique.insert(key, u);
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
        let mut graph_by_name: HashMap<&str, &crate::manifest::GraphRow> =
            HashMap::with_capacity(dir.graphs.len());
        for row in &dir.graphs {
            graph_by_name.entry(row.name.as_str()).or_insert(row);
        }
        let mut file_by_name: HashMap<&str, &crate::manifest::FileRow> =
            HashMap::with_capacity(dir.files.len());
        for file in &dir.files {
            file_by_name.entry(file.name.as_str()).or_insert(file);
        }
        let mut binding_by_name: HashMap<&str, &crate::payload2::RankGraphBinding> =
            HashMap::with_capacity(view.graphs.len());
        for binding in &view.graphs {
            binding_by_name
                .entry(binding.name.as_str())
                .or_insert(binding);
        }
        let mut unique_spans: Vec<(u64, u64)> = Vec::new();
        let mut span_to_unique: HashMap<(u64, u64), usize> = HashMap::new();
        let mut remaining: Vec<usize> = Vec::new();
        let mut slot_plan: Vec<Result<(&crate::manifest::GraphRow, usize)>> =
            Vec::with_capacity(names.len());
        for &name in names {
            let Some(&row) = graph_by_name.get(name) else {
                slot_plan.push(Err(Error::Graph(format!(
                    "rank {rank} has no graph named {name}"
                ))));
                continue;
            };
            let Some(&file) = file_by_name.get(row.file.as_str()) else {
                slot_plan.push(Err(Error::Graph(format!(
                    "rank {rank} graph {} has no file row",
                    row.file
                ))));
                continue;
            };
            let key = (file.offset, file.size);
            let u = match span_to_unique.get(&key) {
                Some(&u) => {
                    remaining[u] += 1;
                    u
                }
                None => {
                    let u = unique_spans.len();
                    unique_spans.push(key);
                    span_to_unique.insert(key, u);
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
                    let binding = binding_by_name.get(row.name.as_str()).copied().cloned();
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

    fn read_planned_resource_with(
        &self,
        sources: &mut Sources,
        resource: &Resource,
        scope: StepScope,
    ) -> Result<Vec<u8>> {
        self.check_file_stamp(self.resource_file(resource)?)?;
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
