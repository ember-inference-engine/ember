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
        let first = self
            .steps
            .partition_point(|step| step.offset.saturating_add(step.size) <= offset);
        let mut covering = Vec::new();
        for (index, step) in self.steps.iter().enumerate().skip(first) {
            if step.offset >= end {
                break;
            }
            if offset < step.offset.saturating_add(step.size) {
                covering.push(index);
            }
        }
        let mut covered_from = offset;
        for &index in &covering {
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
        self.check_read_stamps(&covering)?;
        Ok(covering)
    }

    /// A handle set that shares this package's whole-payload digest memo.
    pub(super) fn new_sources(&self) -> Result<Sources> {
        Sources::new_with_digests(&self.primary, Arc::clone(&self.payload_digests))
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
        // (source, absolute offset, bytes, destination VA)
        let mut pieces: Vec<(String, u64, u64, u64)> = Vec::new();
        for upload in &schedule.steps {
            let start = upload.payload_offset;
            let end = start
                .checked_add(upload.len)
                .ok_or_else(|| Error::Manifest("upload schedule range overflows u64".into()))?;
            let covering = self.planned_covering(start, end)?;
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
            for index in covering {
                let step = &self.steps[index];
                let a = start.max(step.offset);
                let b = end.min(step.offset.saturating_add(step.size));
                if b <= a {
                    continue;
                }
                let bytes = b - a;
                let MaterializeOp::Slice(source) = &step.op else {
                    return Err(Error::Container(format!(
                        "load schedule covers planned file {:?} which is not a raw stored slice",
                        step.file
                    )));
                };
                let descriptors = self.descriptors_for_scope(step.scope)?;
                let (file, absolute) =
                    sources.locate(&source.slice, descriptors, &self.locations)?;
                let offset = absolute
                    .checked_add(a - step.offset)
                    .ok_or_else(|| Error::Container("stored span overflows u64".into()))?;
                let destination = upload
                    .va
                    .checked_add(upload.dst_offset)
                    .and_then(|base| base.checked_add(a - start))
                    .ok_or_else(|| Error::Container("upload destination overflows u64".into()))?;
                pieces.push((file, offset, bytes, destination));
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

        pieces.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let max_extra = logical_bytes.saturating_mul(options.max_extra_percent) / 100;
        let mut merged_extra = 0u64;
        let mut runs: Vec<StoredRun> = Vec::new();
        for (source, offset, bytes, destination) in pieces {
            if bytes == 0 {
                continue;
            }
            let end = offset
                .checked_add(bytes)
                .ok_or_else(|| Error::Container("stored span end overflows u64".into()))?;
            if let Some(run) = runs.last_mut() {
                let run_end = run.offset.saturating_add(run.bytes);
                if run.source == source && offset <= run_end {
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
                if run.source == source
                    && gap <= options.merge_gap
                    && merged_extra.saturating_add(gap) <= max_extra
                {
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
            runs.push(StoredRun {
                source,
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
            run.pieces
                .sort_by_key(|piece| (piece.run_offset, piece.bytes));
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
    pub(super) fn resource_file(&self, resource: &Resource) -> Result<String> {
        let location = self
            .locations
            .iter()
            .find(|location| location.id == resource.stored.payload_id)
            .ok_or_else(|| {
                Error::Manifest(format!(
                    "payload {} has no location",
                    hex::encode(&resource.stored.payload_id)
                ))
            })?;
        Ok(location.file.clone())
    }

    /// Read one executable resource directly from its stored chunks.
    ///
    /// `Package::read_resource` used to route a payload-2 resource through the
    /// lazy synthetic image: the decoder materialized the plaintext into the
    /// temp image and the caller read it back. Boot loads thousands of module
    /// cubins, so that wrote and re-read every one. The direct path verifies the
    /// chunk chain and decompresses into memory once; the caller gets the same
    /// plaintext the image would have held.
    pub fn read_resource(&self, offset: u64, nbytes: u64) -> Result<Vec<u8>> {
        let (resource, scope) = self.planned_resource(offset, nbytes)?;
        let descriptors = self.descriptors_for_scope(scope)?;
        let mut sources = self.take_sources()?;
        sources.decompress_resource(resource, descriptors, &self.locations)
    }

    pub(super) fn planned_resource(&self, offset: u64, nbytes: u64) -> Result<(&Resource, StepScope)> {
        self.require_authenticated()?;
        let _foreground = self.pacing.enter();
        let step = self
            .steps
            .iter()
            .find(|step| {
                step.offset == offset
                    && step.size == nbytes
                    && matches!(step.op, MaterializeOp::Resource(_))
            })
            .ok_or_else(|| {
                Error::Container(format!(
                    "no executable resource is planned at +{offset:#x} ({nbytes} B)"
                ))
            })?;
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
        Ok((resource, step.scope))
    }

    /// One Engram plane's stored location: the source container, the absolute
    /// file offset and the signed byte length. This is the address a lazy row
    /// source reads, and it never touches the synthetic image.
    ///
    /// The selected rank's shard is used when the table is partitioned; a
    /// shared table uses the table's own plane. Both planes stay in the signed
    /// storage catalog, so the content id covers them exactly as before.
    pub fn engram_plane_span(&self, layer: u32, weights: bool) -> Result<EngramPlaneSpan> {
        self.require_authenticated()?;
        let engram = self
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
        let location = self
            .locations
            .iter()
            .find(|location| location.id == slice.payload_id)
            .ok_or_else(|| {
                Error::Manifest(format!(
                    "Engram table {layer} plane {} has no location",
                    hex::encode(&slice.payload_id)
                ))
            })?;
        let path = self.source_path(&location.file)?;
        let mut file = File::open(&path)?;
        let layout = container::read_header(&mut file)?;
        let (base, tensor_len) = layout.tensor_abs(&location.tensor).ok_or_else(|| {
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

    /// Re-stat the source files both Engram planes of `layer` live in. This is
    /// the on-fault admission check for the lazy plane reads; it never reads a
    /// plane byte.
    pub fn check_engram_plane_stamps(&self, layer: u32) -> Result<()> {
        let planned = self
            .engram
            .as_ref()
            .and_then(|engram| engram.tables.iter().find(|table| table.layer == layer))
            .ok_or_else(|| Error::Manifest(format!("Engram catalog has no table {layer}")))?;
        let steps: Vec<usize> = self
            .steps
            .iter()
            .enumerate()
            .filter(|(_, step)| {
                step.offset == planned.weights_offset || step.offset == planned.scales_offset
            })
            .map(|(index, _)| index)
            .collect();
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
