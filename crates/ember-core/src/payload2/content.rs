//! Content identity: streamed derivation and declaration checks.

use super::*;

/// Lookup key for one v2.1 per-slice digest record, eliminating O(N^2) table
/// scans when verifying packages with thousands of storage slices.
type V21TableKey<'a> = (&'a str, u32, &'a str, &'a [u8], u64, u64);
type V21TableIndex<'a> = HashMap<V21TableKey<'a>, &'a crate::ContentIdentityItem>;

/// One worker's completed v2 rank digests and the reader that computed them.
type V2RankWorker = (Vec<(usize, [u8; 32])>, Sources);
/// One worker's completed v2.1 rank digests, slice records and reader.
type V21RankWorker = (
    Vec<(usize, [u8; 32], Vec<crate::ContentIdentityItem>)>,
    Sources,
);

/// One content-id section item whose bytes are streamed from the package
/// sources rather than held in memory. Items are fed to the digest in bounded
/// chunks; only the rare duplicate-name tiebreak materializes an item.
pub(super) enum ContentItem<'a> {
    /// Decompressed executable plaintext (a graph or module cubin).
    Resource {
        resource: &'a Resource,
        descriptors: &'a BTreeMap<Vec<u8>, u64>,
    },
    /// A stored payload slice copied verbatim (storage, Engram planes).
    Slice {
        source: &'a PayloadUse,
        descriptors: &'a BTreeMap<Vec<u8>, u64>,
    },
    /// A frontend asset, digest-checked while it streams.
    Asset {
        plan: &'a AssetPlan,
        descriptors: &'a BTreeMap<Vec<u8>, u64>,
    },
    /// A v2.1 slice record: the digest covers the slice, so only its 32 bytes
    /// enter the preimage while the item is framed with the slice length.
    Digest { digest: [u8; 32], nbytes: u64 },
}

impl ContentItem<'_> {
    /// The item's exact byte length: the signed decoded length for a
    /// resource, the slice length for stored bytes.
    pub(super) fn len(&self) -> u64 {
        match self {
            ContentItem::Resource { resource, .. } => resource.decoded_nbytes,
            ContentItem::Slice { source, .. } => source.slice.nbytes,
            ContentItem::Asset { plan, .. } => plan.source.slice.nbytes,
            ContentItem::Digest { nbytes, .. } => *nbytes,
        }
    }

    /// Stream the item's bytes into `sink` in order, in bounded chunks.
    pub(super) fn feed(
        &self,
        sources: &mut Sources,
        locations: &[Location],
        sink: &mut dyn FnMut(&[u8]) -> Result<()>,
    ) -> Result<()> {
        match self {
            ContentItem::Resource {
                resource,
                descriptors,
            } => sources
                .decode_resource_chunks(resource, descriptors, locations, |chunk| sink(chunk)),
            ContentItem::Slice {
                source,
                descriptors,
            } => sources
                .for_each_slice_chunk(&source.slice, descriptors, locations, |chunk| sink(chunk)),
            ContentItem::Asset { plan, descriptors } => {
                let mut hasher = crate::crypto::FastSha256::new();
                sources.for_each_slice_chunk(
                    &plan.source.slice,
                    descriptors,
                    locations,
                    |chunk| {
                        hasher.update(chunk);
                        sink(chunk)
                    },
                )?;
                let actual: [u8; 32] = hasher.finalize();
                if actual != plan.sha256 {
                    return Err(Error::Container(format!(
                        "content identity: asset {}: sha256 mismatch (expected {}, got {})",
                        plan.name,
                        hex::encode(plan.sha256),
                        hex::encode(actual)
                    )));
                }
                Ok(())
            }
            ContentItem::Digest { digest, .. } => sink(digest),
        }
    }

    /// Materialize the item. Used only to break a duplicate-name tie inside
    /// one section, where the digest's `(name, data)` order needs the data.
    pub(super) fn to_vec(&self, sources: &mut Sources, locations: &[Location]) -> Result<Vec<u8>> {
        let (slice, descriptors) = match self {
            ContentItem::Resource {
                resource,
                descriptors,
            } => {
                return sources.decompress_resource(resource, descriptors, locations);
            }
            ContentItem::Slice {
                source,
                descriptors,
            } => (&source.slice, descriptors),
            ContentItem::Asset { plan, descriptors } => (&plan.source.slice, descriptors),
            ContentItem::Digest { digest, .. } => return Ok(digest.to_vec()),
        };
        let mut out = Vec::new();
        sources.copy_slice_into(slice, descriptors, locations, &mut out)?;
        Ok(out)
    }
}

impl Payload2 {
    /// Recompute content-id v1 over this package's authenticated content.
    ///
    /// This is the same domain, section order and capacities as formats 4/6:
    /// the canonical signed model contract, the selected deployment's graph
    /// and cubin plaintext, every frontend asset, and five named capacities.
    /// It re-reads and re-hashes the stored descriptors, compressed chunk
    /// chains and assets, so the result is meaningful even when called by
    /// `inspect` before a publisher key is available. It does **not** verify
    /// Ed25519 signatures; [`Payload2::authenticate`] is the verification gate.
    /// A multi-rank package is refused before any byte is read because the
    /// digest covers rank 0 only.
    pub fn recompute_content_id(&self) -> Result<[u8; 32]> {
        let mut sources = self.new_sources()?;
        if let Some(declared) = self.content.as_ref() {
            if declared.version == crate::content::VERSION_V21 {
                declared.validate()?;
                return self.verify_declared_v21(&mut sources, declared, false);
            }
            if declared.version == crate::content::VERSION_V2 {
                return Ok(self.content_id_v2_over_sources(&mut sources)?.0);
            }
        }
        self.refuse_multi_rank()?;
        Ok(self.content_id_over_sources(&mut sources)?.0)
    }

    /// Derive the identity a declaration would carry for this package, from
    /// signed metadata digests only.
    ///
    /// Only an undeclared package may be derived; a package that carries a
    /// declaration refuses here so the signed digest is never masked by a
    /// recomputation. Every payload-2 package uses the v2 rank-set form: a
    /// one-rank package is a rank set of one, and v2 is the only section
    /// layout whose signed items cover every payload extent (including
    /// weights, module globals and Engram planes). V1 commits rank 0 only and
    /// has no storage section, so it would neither represent a multi-rank
    /// world nor name a changed weight payload digest.
    ///
    /// Every section item is digest material built from signed metadata: a
    /// payload descriptor id (the SHA-256 of the stored payload bytes), the
    /// signed chunk digests of an executable resource, the asset's signed
    /// SHA-256, or a signed extent/role. No weight, Engram or executable byte
    /// is read. The canonical plan is the only plaintext hashed because the
    /// package signs no separate plan digest; it is kilobytes.
    ///
    /// The returned volume is the digest-material bytes hashed, not the package
    /// file size. This method does not verify signatures or stored-byte
    /// digests; the caller must present a package admitted by
    /// [`Payload2::authenticate`]/[`Payload2::admit`].
    pub fn derive_content_id(&self) -> Result<crate::DerivedContentIdentity> {
        if let Some(declared) = self.content.as_ref() {
            return Err(Error::Manifest(format!(
                "the package declares content identity v{} ({}); a derived identity cannot \
                 replace a signed declaration",
                declared.version,
                declared.hex()
            )));
        }
        // Hold the cache while computing: a same-process rank world starts
        // every rank thread at once and must run this pass once, not once per
        // rank.
        let mut cache = self
            .derived_content
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(cached) = cache.as_ref() {
            return Ok(cached.clone());
        }
        // Every payload-2 package, including a one-rank package, derives the
        // v2 rank-set form. That is the only form whose signed sections cover
        // every payload extent (weights, module globals and Engram planes as
        // well as graphs, kernels and assets), so a changed weight payload
        // digest cannot share an identity.
        let (digest, bytes_hashed) = self.derived_content_id_v2()?;
        let derived =
            crate::DerivedContentIdentity::new(crate::content::VERSION_V2, digest, bytes_hashed);
        *cache = Some(derived.clone());
        Ok(derived)
    }

    /// The derived-v2 rank-set digest: the complete ordered rank set, each
    /// rank's digest built from that rank's signed body and resource/storage
    /// digests. Every rank process derives the same value from the same signed
    /// package; no rank hashes its own materialized view.
    pub(super) fn derived_content_id_v2(&self) -> Result<([u8; 32], u64)> {
        let plan = crate::content::canonical_plan_bytes(&self.contract_raw)?;
        let mut bytes_hashed = plan.len() as u64;
        let world = self.rank_views.len();
        let mut ranks: Vec<(String, Vec<u8>)> = Vec::with_capacity(world);
        for view in &self.rank_views {
            let (digest, rank_bytes) = self.derived_rank_digest(view, world)?;
            bytes_hashed += rank_bytes + digest.len() as u64;
            ranks.push((format!("rank-{:08}", view.rank), digest.to_vec()));
        }
        let (assets, asset_bytes) = self.derived_asset_section();
        bytes_hashed += asset_bytes;
        let capacities = self.content_capacities();
        bytes_hashed += crate::content::capacity_bytes(&capacities);

        let mut stream = crate::content::ContentIdStream::new_derived();
        stream.put_items("plan", vec![("plan".to_string(), plan)]);
        stream.put_items("ranks", ranks);
        stream.put_items("assets", assets);
        stream.put_capacities(&capacities);
        Ok((stream.finish(), bytes_hashed))
    }

    /// One rank's derived-v2 digest over its signed body, graph/kernel
    /// digests and storage extents.
    pub(super) fn derived_rank_digest(
        &self,
        view: &Payload2RankView,
        world: usize,
    ) -> Result<([u8; 32], u64)> {
        let mut bytes_hashed = 0u64;
        let rank_items = vec![
            ("body".to_string(), view.body_sha256.to_vec()),
            (
                "deployment".to_string(),
                view.deployment_id.as_bytes().to_vec(),
            ),
            ("id".to_string(), (view.rank as u64).to_le_bytes().to_vec()),
            ("world".to_string(), (world as u64).to_le_bytes().to_vec()),
        ];
        bytes_hashed += rank_items
            .iter()
            .map(|(_, data)| data.len() as u64)
            .sum::<u64>();
        let (graphs, graph_bytes) = Self::derived_resource_section(&view.body.graphs, &view.body)?;
        bytes_hashed += graph_bytes;
        let (kernels, kernel_bytes) = Self::derived_module_section(&view.body.modules, &view.body)?;
        bytes_hashed += kernel_bytes;
        let (storage, storage_bytes) = Self::derived_storage_section(view)?;
        bytes_hashed += storage_bytes;

        let mut stream = crate::content::ContentIdStream::new_derived_rank();
        stream.put_items("rank", rank_items);
        stream.put_items("graphs", graphs);
        stream.put_items("kernels", kernels);
        stream.put_items("storage", storage);
        Ok((stream.finish(), bytes_hashed))
    }

    /// The `graphs` section items for one signed rank body.
    pub(super) fn derived_resource_section(
        graphs: &[Graph],
        body: &Rank,
    ) -> Result<DerivedSection> {
        let mut out = Vec::with_capacity(graphs.len());
        let mut bytes = 0u64;
        for graph in graphs {
            let resource = body.resources.get(graph.resource as usize).ok_or_else(|| {
                Error::Manifest(format!(
                    "content identity: graph {} names absent resource {}",
                    graph.name, graph.resource
                ))
            })?;
            let item = derived_resource_item(resource);
            bytes += item.len() as u64;
            out.push((graph.name.clone(), item));
        }
        Ok((out, bytes))
    }

    /// The `kernels` section items for one signed rank body.
    pub(super) fn derived_module_section(
        modules: &[Module],
        body: &Rank,
    ) -> Result<DerivedSection> {
        let mut out = Vec::with_capacity(modules.len());
        let mut bytes = 0u64;
        for module in modules {
            let resource = body.resources.get(module.cubin as usize).ok_or_else(|| {
                Error::Manifest(format!(
                    "content identity: module {} names absent resource {}",
                    module.name, module.cubin
                ))
            })?;
            let item = derived_resource_item(resource);
            bytes += item.len() as u64;
            out.push((module.name.clone(), item));
        }
        Ok((out, bytes))
    }

    /// The `storage` section items for one planned rank: every signed payload
    /// extent it materializes, represented by its descriptor digest and
    /// geometry, never its bytes.
    pub(super) fn derived_storage_section(view: &Payload2RankView) -> Result<DerivedSection> {
        let mut out = Vec::new();
        let mut bytes = 0u64;
        for step in &view.steps {
            let MaterializeOp::Slice(slice) = &step.op else {
                continue;
            };
            let item = derived_extent_item(slice, &view.descriptors)?;
            bytes += item.len() as u64;
            out.push((step.file.clone(), item));
        }
        Ok((out, bytes))
    }

    /// The `assets` section items: each asset's independently signed SHA-256
    /// and its signed source extent.
    pub(super) fn derived_asset_section(&self) -> (Vec<(String, Vec<u8>)>, u64) {
        let mut out = Vec::with_capacity(self.asset_plans.len());
        let mut bytes = 0u64;
        for plan in &self.asset_plans {
            let slice = &plan.source.slice;
            let item = crate::content::derived_item(
                "payload2.asset",
                &[
                    plan.sha256.as_slice(),
                    slice.payload_id.as_slice(),
                    &slice.offset.to_le_bytes(),
                    &slice.nbytes.to_le_bytes(),
                ],
            );
            bytes += item.len() as u64;
            out.push((plan.name.clone(), item));
        }
        (out, bytes)
    }

    /// Content-id v2 over the complete ordered rank set.
    ///
    /// The outer digest commits the canonical plan, the ordered per-rank
    /// digests, every frontend asset and the five capacities. Each per-rank
    /// digest commits the exact signed rank body, its rank id and world size,
    /// its parent deployment id, its graph/cubin plaintext and every signed
    /// storage slice it materializes (initializers, module globals and Engram
    /// planes). A byte flip in any rank's weights therefore changes the
    /// package-wide digest, unlike v1 which covers rank 0 only.
    pub(super) fn content_id_v2_over_sources(
        &self,
        sources: &mut Sources,
    ) -> Result<([u8; 32], u64)> {
        let plan = crate::content::canonical_plan_bytes(&self.contract_raw)?;
        let mut bytes_hashed = plan.len() as u64;
        let world = self.rank_views.len();
        let mut ranks: Vec<(String, Vec<u8>)> = Vec::with_capacity(world);
        // Ranks are independent digests over disjoint stored spans; a
        // foreground pass computes them on separate readers. A paced
        // (deferred) pass keeps one reader so it never competes with a boot or
        // request. `rank_content_id_v2_stream` itself never orders rank N
        // after rank N-1; the outer section sorts by name.
        let workers = if sources.pacing.is_none() {
            self.pass_workers(world)
        } else {
            1
        };
        if workers <= 1 {
            for view in &self.rank_views {
                let digest = self.rank_content_id_v2_stream_with_workers(view, sources, 1)?;
                bytes_hashed += Self::rank_content_bytes_v2(view);
                ranks.push((format!("rank-{:08}", view.rank), digest.to_vec()));
            }
        } else {
            let next = AtomicUsize::new(0);
            let failure: Mutex<Option<(usize, Error)>> = Mutex::new(None);
            let mut computed: Vec<(usize, [u8; 32])> = Vec::with_capacity(world);
            let mut workers_done: Vec<Sources> = Vec::with_capacity(workers);
            std::thread::scope(|threads| {
                let handles: Vec<_> = (0..workers)
                    .map(|_| {
                        threads.spawn(|| -> Option<V2RankWorker> {
                            let mut worker = match self.new_sources() {
                                Ok(sources) => sources,
                                Err(error) => {
                                    let mut slot = failure
                                        .lock()
                                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                                    if slot.is_none() {
                                        *slot = Some((0, error));
                                    }
                                    return None;
                                }
                            };
                            let mut done = Vec::new();
                            loop {
                                let index = next.fetch_add(1, Ordering::Relaxed);
                                let Some(view) = self.rank_views.get(index) else {
                                    break;
                                };
                                match self.rank_content_id_v2_stream_with_workers(
                                    view,
                                    &mut worker,
                                    workers,
                                ) {
                                    Ok(digest) => done.push((index, digest)),
                                    Err(error) => {
                                        Self::record_parallel_failure(&failure, index, error);
                                        break;
                                    }
                                }
                            }
                            Some((done, worker))
                        })
                    })
                    .collect();
                for handle in handles {
                    if let Ok(Some((done, worker))) = handle.join() {
                        computed.extend(done);
                        workers_done.push(worker);
                    }
                }
            });
            for worker in &workers_done {
                sources.absorb(worker);
            }
            if let Some((_, error)) = failure
                .into_inner()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
            {
                return Err(error);
            }
            computed.sort_by_key(|(index, _)| *index);
            for (index, digest) in computed {
                let view = &self.rank_views[index];
                bytes_hashed += Self::rank_content_bytes_v2(view);
                ranks.push((format!("rank-{:08}", view.rank), digest.to_vec()));
            }
        }
        for (_, digest) in &ranks {
            bytes_hashed += digest.len() as u64;
        }
        bytes_hashed += self
            .asset_plans
            .iter()
            .map(|plan| plan.source.slice.nbytes)
            .sum::<u64>();
        let capacities = self.content_capacities();
        bytes_hashed += crate::content::capacity_bytes(&capacities);

        let mut stream = crate::content::ContentIdStream::new_v2();
        emit_inline_section(&mut stream, "plan", vec![("plan".to_string(), plan)]);
        emit_inline_section(&mut stream, "ranks", ranks);
        self.stream_assets_section(&mut stream, sources)?;
        stream.put_capacities(&capacities);
        Ok((stream.finish(), bytes_hashed))
    }

    /// The item bytes one rank commits to the v2 rank-set digest.
    pub(super) fn rank_content_bytes_v2(view: &Payload2RankView) -> u64 {
        let mut bytes = 32 + view.deployment_id.len() as u64 + 8 + 8;
        for graph in &view.body.graphs {
            if let Some(resource) = view.body.resources.get(graph.resource as usize) {
                bytes += resource.decoded_nbytes;
            }
        }
        for module in &view.body.modules {
            if let Some(resource) = view.body.resources.get(module.cubin as usize) {
                bytes += resource.decoded_nbytes;
            }
        }
        for step in &view.steps {
            if let MaterializeOp::Slice(slice) = &step.op {
                bytes += slice.slice.nbytes;
            }
        }
        bytes
    }

    /// One rank's v2 digest, streamed: its graph/cubin plaintext and every
    /// storage slice are decoded and hashed in bounded chunks, never held in
    /// memory. The framing, domains and `(name, data)` ordering are exactly
    /// [`crate::content::rank_content_id_v2`]'s.
    #[allow(dead_code)]
    pub(super) fn rank_content_id_v2_stream(
        &self,
        view: &Payload2RankView,
        sources: &mut Sources,
    ) -> Result<[u8; 32]> {
        self.rank_content_id_v2_stream_with_workers(view, sources, 1)
    }

    fn rank_content_id_v2_stream_with_workers(
        &self,
        view: &Payload2RankView,
        sources: &mut Sources,
        rank_workers: usize,
    ) -> Result<[u8; 32]> {
        let body = &view.body;
        let mut graphs = Vec::with_capacity(body.graphs.len());
        for graph in &body.graphs {
            let resource = body.resources.get(graph.resource as usize).ok_or_else(|| {
                Error::Manifest(format!(
                    "content identity: rank {} graph {} names absent resource {}",
                    view.rank, graph.name, graph.resource
                ))
            })?;
            graphs.push((
                graph.name.clone(),
                ContentItem::Resource {
                    resource,
                    descriptors: &view.descriptors,
                },
            ));
        }
        let mut kernels = Vec::with_capacity(body.modules.len());
        for module in &body.modules {
            let resource = body.resources.get(module.cubin as usize).ok_or_else(|| {
                Error::Manifest(format!(
                    "content identity: rank {} module {} names absent resource {}",
                    view.rank, module.name, module.cubin
                ))
            })?;
            kernels.push((
                module.name.clone(),
                ContentItem::Resource {
                    resource,
                    descriptors: &view.descriptors,
                },
            ));
        }
        let mut storage = Vec::new();
        for step in &view.steps {
            let MaterializeOp::Slice(slice) = &step.op else {
                continue;
            };
            // v2 frames the stored bytes themselves, so the content-id pass
            // must stream them again; a digest record is only legal in the
            // v2.1 framing (whose item data is the slice digest).
            storage.push((
                step.file.clone(),
                ContentItem::Slice {
                    source: slice,
                    descriptors: &view.descriptors,
                },
            ));
        }
        let rank_items = vec![
            ("body".to_string(), view.body_sha256.to_vec()),
            (
                "deployment".to_string(),
                view.deployment_id.as_bytes().to_vec(),
            ),
            ("id".to_string(), (view.rank as u64).to_le_bytes().to_vec()),
            (
                "world".to_string(),
                (self.rank_views.len() as u64).to_le_bytes().to_vec(),
            ),
        ];
        let mut stream = crate::content::ContentIdStream::new_rank_v2();
        emit_inline_section(&mut stream, "rank", rank_items);
        let graph_workers = self.resource_section_workers(sources, graphs.len(), rank_workers);
        let kernel_workers = self.resource_section_workers(sources, kernels.len(), rank_workers);
        self.stream_named_section_with_workers(
            &mut stream,
            sources,
            "graphs",
            graphs,
            graph_workers,
        )?;
        self.stream_named_section_with_workers(
            &mut stream,
            sources,
            "kernels",
            kernels,
            kernel_workers,
        )?;
        self.stream_named_section(&mut stream, sources, "storage", storage)?;
        Ok(stream.finish())
    }

    /// The v2.1 outer digest over digest-framed storage and asset slices.
    ///
    /// `table` supplies recorded storage/asset digests. `None` reads and
    /// hashes every slice (a full restatement). `Some(records)` reuses a
    /// record whose exact signed slice descriptor matches and whose 4 KiB
    /// prefix/suffix witness matches the bytes; a missing record or a witness
    /// mismatch is refused. Executable graph/kernel plaintext is always
    /// decoded and hashed: a decoded-resource digest is not a slice digest, so
    /// it cannot come from the table.
    ///
    /// The returned records are the complete expected set, in no particular
    /// order; the caller compares them with the declaration's table.
    pub(super) fn content_id_v21_over_sources(
        &self,
        sources: &mut Sources,
        table: Option<&[crate::ContentIdentityItem]>,
    ) -> Result<([u8; 32], Vec<crate::ContentIdentityItem>)> {
        let plan = crate::content::canonical_plan_bytes(&self.contract_raw)?;
        let world = self.rank_views.len();
        let mut ranks: Vec<(String, Vec<u8>)> = Vec::with_capacity(world);
        let mut records: Vec<crate::ContentIdentityItem> = Vec::new();
        let table_index: Option<V21TableIndex<'_>> = table.map(|items| {
            let mut index = HashMap::with_capacity(items.len());
            for record in items {
                index
                    .entry((
                        record.section.as_str(),
                        record.rank,
                        record.name.as_str(),
                        record.payload_id.as_slice(),
                        record.offset,
                        record.nbytes,
                    ))
                    .or_insert(record);
            }
            index
        });
        let table_ref = table_index.as_ref();
        let workers = if sources.pacing.is_none() {
            self.pass_workers(world)
        } else {
            1
        };
        if workers <= 1 {
            for view in &self.rank_views {
                let (digest, mut rank_records) =
                    self.rank_content_id_v21_stream_with_workers(view, sources, table_ref, 1)?;
                records.append(&mut rank_records);
                ranks.push((format!("rank-{:08}", view.rank), digest.to_vec()));
            }
        } else {
            let next = AtomicUsize::new(0);
            let failure: Mutex<Option<(usize, Error)>> = Mutex::new(None);
            let mut computed: Vec<(usize, [u8; 32], Vec<crate::ContentIdentityItem>)> =
                Vec::with_capacity(world);
            let mut workers_done: Vec<Sources> = Vec::with_capacity(workers);
            std::thread::scope(|threads| {
                let handles: Vec<_> = (0..workers)
                    .map(|_| {
                        threads.spawn(|| -> Option<V21RankWorker> {
                            let mut worker = match self.new_sources() {
                                Ok(sources) => sources,
                                Err(error) => {
                                    let mut slot = failure
                                        .lock()
                                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                                    if slot.is_none() {
                                        *slot = Some((0, error));
                                    }
                                    return None;
                                }
                            };
                            let mut done = Vec::new();
                            loop {
                                let index = next.fetch_add(1, Ordering::Relaxed);
                                let Some(view) = self.rank_views.get(index) else {
                                    break;
                                };
                                match self.rank_content_id_v21_stream_with_workers(
                                    view,
                                    &mut worker,
                                    table_ref,
                                    workers,
                                ) {
                                    Ok((digest, records)) => done.push((index, digest, records)),
                                    Err(error) => {
                                        Self::record_parallel_failure(&failure, index, error);
                                        break;
                                    }
                                }
                            }
                            Some((done, worker))
                        })
                    })
                    .collect();
                for handle in handles {
                    if let Ok(Some((done, worker))) = handle.join() {
                        computed.extend(done);
                        workers_done.push(worker);
                    }
                }
            });
            for worker in &workers_done {
                sources.absorb(worker);
            }
            if let Some((_, error)) = failure
                .into_inner()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
            {
                return Err(error);
            }
            computed.sort_by_key(|(index, _, _)| *index);
            for (index, digest, mut rank_records) in computed {
                let view = &self.rank_views[index];
                records.append(&mut rank_records);
                ranks.push((format!("rank-{:08}", view.rank), digest.to_vec()));
            }
        }
        let asset_records = self.v21_asset_records(sources, table_ref)?;
        let mut assets = Vec::with_capacity(asset_records.len());
        for (asset, record) in self.asset_plans.iter().zip(asset_records) {
            assets.push((
                asset.name.clone(),
                ContentItem::Digest {
                    digest: record.digest,
                    nbytes: record.nbytes,
                },
            ));
            records.push(record);
        }
        let capacities = self.content_capacities();
        let mut stream = crate::content::ContentIdStream::new_v21();
        emit_inline_section(&mut stream, "plan", vec![("plan".to_string(), plan)]);
        emit_inline_section(&mut stream, "ranks", ranks);
        self.stream_named_section(&mut stream, sources, "assets", assets)?;
        stream.put_capacities(&capacities);
        Ok((stream.finish(), records))
    }

    /// One rank's v2.1 digest, streamed. Graphs and kernels are decoded and
    /// hashed from their signed chunk chains; storage slices enter through
    /// their v2.1 records and are never read beyond the witness windows.
    #[allow(dead_code)]
    pub(super) fn rank_content_id_v21_stream(
        &self,
        view: &Payload2RankView,
        sources: &mut Sources,
        table: Option<&V21TableIndex<'_>>,
    ) -> Result<([u8; 32], Vec<crate::ContentIdentityItem>)> {
        self.rank_content_id_v21_stream_with_workers(view, sources, table, 1)
    }

    fn rank_content_id_v21_stream_with_workers(
        &self,
        view: &Payload2RankView,
        sources: &mut Sources,
        table: Option<&V21TableIndex<'_>>,
        rank_workers: usize,
    ) -> Result<([u8; 32], Vec<crate::ContentIdentityItem>)> {
        let body = &view.body;
        let mut graphs = Vec::with_capacity(body.graphs.len());
        for graph in &body.graphs {
            let resource = body.resources.get(graph.resource as usize).ok_or_else(|| {
                Error::Manifest(format!(
                    "content identity: rank {} graph {} names absent resource {}",
                    view.rank, graph.name, graph.resource
                ))
            })?;
            graphs.push((
                graph.name.clone(),
                ContentItem::Resource {
                    resource,
                    descriptors: &view.descriptors,
                },
            ));
        }
        let mut kernels = Vec::with_capacity(body.modules.len());
        for module in &body.modules {
            let resource = body.resources.get(module.cubin as usize).ok_or_else(|| {
                Error::Manifest(format!(
                    "content identity: rank {} module {} names absent resource {}",
                    view.rank, module.name, module.cubin
                ))
            })?;
            kernels.push((
                module.name.clone(),
                ContentItem::Resource {
                    resource,
                    descriptors: &view.descriptors,
                },
            ));
        }
        let slice_steps: Vec<(&str, &PayloadUse)> = view
            .steps
            .iter()
            .filter_map(|step| match &step.op {
                MaterializeOp::Slice(source) => Some((step.file.as_str(), source)),
                _ => None,
            })
            .collect();
        let records = self.v21_storage_records(view, &slice_steps, sources, table, rank_workers)?;
        let mut storage = Vec::with_capacity(records.len());
        for ((name, _), record) in slice_steps.iter().zip(&records) {
            storage.push((
                (*name).to_owned(),
                ContentItem::Digest {
                    digest: record.digest,
                    nbytes: record.nbytes,
                },
            ));
        }
        let rank_items = vec![
            ("body".to_string(), view.body_sha256.to_vec()),
            (
                "deployment".to_string(),
                view.deployment_id.as_bytes().to_vec(),
            ),
            ("id".to_string(), (view.rank as u64).to_le_bytes().to_vec()),
            (
                "world".to_string(),
                (self.rank_views.len() as u64).to_le_bytes().to_vec(),
            ),
        ];
        let mut stream = crate::content::ContentIdStream::new_rank_v21();
        emit_inline_section(&mut stream, "rank", rank_items);
        let graph_workers = self.resource_section_workers(sources, graphs.len(), rank_workers);
        let kernel_workers = self.resource_section_workers(sources, kernels.len(), rank_workers);
        self.stream_named_section_with_workers(
            &mut stream,
            sources,
            "graphs",
            graphs,
            graph_workers,
        )?;
        self.stream_named_section_with_workers(
            &mut stream,
            sources,
            "kernels",
            kernels,
            kernel_workers,
        )?;
        self.stream_named_section(&mut stream, sources, "storage", storage)?;
        Ok((stream.finish(), records))
    }

    /// Compute v2.1 storage slice records for one rank in exact step order,
    /// parallelizing across workers when the pass is foreground (unpaced) and
    /// enough uncached slices or witness windows exist to amortize worker setup.
    fn v21_storage_records(
        &self,
        view: &Payload2RankView,
        slice_steps: &[(&str, &PayloadUse)],
        sources: &mut Sources,
        table: Option<&V21TableIndex<'_>>,
        rank_workers: usize,
    ) -> Result<Vec<crate::ContentIdentityItem>> {
        const WITNESS_SLICES_PER_WORKER: usize = 8;
        if slice_steps.is_empty() {
            return Ok(Vec::new());
        }
        let workers = if sources.pacing.is_some() {
            1
        } else if table.is_some() {
            let want = slice_steps.len() / WITNESS_SLICES_PER_WORKER;
            if want >= 2 {
                self.resource_section_workers(sources, want, rank_workers)
            } else {
                1
            }
        } else {
            let uncached = sources.uncached_v21_slice_count(
                slice_steps.iter().map(|(_, src)| &src.slice),
                &view.descriptors,
            );
            if uncached >= 2 {
                self.resource_section_workers(sources, uncached, rank_workers)
            } else {
                1
            }
        };
        if workers <= 1 {
            let mut records = Vec::with_capacity(slice_steps.len());
            for &(name, source) in slice_steps {
                records.push(self.v21_slice_record(
                    sources,
                    &view.descriptors,
                    RecordKey {
                        section: "storage",
                        rank: view.rank,
                        name,
                    },
                    source,
                    table,
                )?);
            }
            return Ok(records);
        }
        let mut order: Vec<usize> = (0..slice_steps.len()).collect();
        if table.is_none() {
            order.sort_unstable_by(|&a, &b| {
                slice_steps[b]
                    .1
                    .slice
                    .nbytes
                    .cmp(&slice_steps[a].1.slice.nbytes)
                    .then_with(|| a.cmp(&b))
            });
        }
        self.run_parallel_v21_records(sources, workers, &order, |reader, orig_index| {
            let (name, source) = slice_steps[orig_index];
            self.v21_slice_record(
                reader,
                &view.descriptors,
                RecordKey {
                    section: "storage",
                    rank: view.rank,
                    name,
                },
                source,
                table,
            )
        })
    }

    /// Compute and validate v2.1 asset records in exact asset-plan order,
    /// parallelizing across workers on unpaced passes when multiple assets need
    /// disk work.
    fn v21_asset_records(
        &self,
        sources: &mut Sources,
        table: Option<&V21TableIndex<'_>>,
    ) -> Result<Vec<crate::ContentIdentityItem>> {
        const WITNESS_ASSETS_PER_WORKER: usize = 8;
        const FULL_PARALLEL_MIN_BYTES: u64 = 64 << 10;
        if self.asset_plans.is_empty() {
            return Ok(Vec::new());
        }
        let one_asset =
            |reader: &mut Sources, orig_index: usize| -> Result<crate::ContentIdentityItem> {
                let asset = &self.asset_plans[orig_index];
                let record = self.v21_slice_record(
                    reader,
                    &self.descriptors,
                    RecordKey {
                        section: "assets",
                        rank: crate::content::ASSET_RANK,
                        name: asset.name.as_str(),
                    },
                    &asset.source,
                    table,
                )?;
                // The asset carries an independent signed SHA-256. The v2 path
                // checks it while streaming; the v2.1 record must agree with it in
                // both the table and full modes, or a valid table would silently
                // drop that check.
                if record.digest != asset.sha256 {
                    return Err(Error::Crypto(format!(
                        "content identity: asset {}: sha256 mismatch (expected {}, got {})",
                        asset.name,
                        hex::encode(asset.sha256),
                        hex::encode(record.digest)
                    )));
                }
                Ok(record)
            };
        let workers = if sources.pacing.is_some() || self.asset_plans.len() < 2 {
            1
        } else if table.is_some() {
            let want = self.asset_plans.len() / WITNESS_ASSETS_PER_WORKER;
            if want >= 2 {
                self.pass_workers(want)
            } else {
                1
            }
        } else {
            let uncached = sources.uncached_v21_slice_count(
                self.asset_plans.iter().map(|a| &a.source.slice),
                &self.descriptors,
            );
            let total_bytes: u64 = self.asset_plans.iter().map(|a| a.source.slice.nbytes).sum();
            if uncached >= 2 && (total_bytes >= FULL_PARALLEL_MIN_BYTES || uncached >= 4) {
                self.pass_workers(uncached)
            } else {
                1
            }
        };
        if workers <= 1 {
            let mut out = Vec::with_capacity(self.asset_plans.len());
            for idx in 0..self.asset_plans.len() {
                out.push(one_asset(sources, idx)?);
            }
            return Ok(out);
        }
        let mut order: Vec<usize> = (0..self.asset_plans.len()).collect();
        if table.is_none() {
            order.sort_unstable_by(|&a, &b| {
                self.asset_plans[b]
                    .source
                    .slice
                    .nbytes
                    .cmp(&self.asset_plans[a].source.slice.nbytes)
                    .then_with(|| a.cmp(&b))
            });
        }
        self.run_parallel_v21_records(sources, workers, &order, one_asset)
    }

    /// Execute `work(reader, orig_index)` across `workers` threads in `order`,
    /// preserving exact lowest-index error precedence and returning records in
    /// ascending `orig_index` order while folding every worker's `io_stats`
    /// back into `sources`.
    fn run_parallel_v21_records(
        &self,
        sources: &mut Sources,
        workers: usize,
        order: &[usize],
        work: impl Fn(&mut Sources, usize) -> Result<crate::ContentIdentityItem> + Sync,
    ) -> Result<Vec<crate::ContentIdentityItem>> {
        let workers = workers.max(1).min(order.len());
        let next = AtomicUsize::new(0);
        let min_failed = AtomicUsize::new(usize::MAX);
        let worker_current: Vec<AtomicUsize> =
            (0..workers).map(|_| AtomicUsize::new(usize::MAX)).collect();
        let mut completed: Vec<(usize, crate::ContentIdentityItem)> =
            Vec::with_capacity(order.len());
        let mut refused: Vec<(usize, Error)> = Vec::new();
        let mut workers_done: Vec<Sources> = Vec::with_capacity(workers);
        let work_ref = &work;
        let current_ref = &worker_current;
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            let mut spawn_failed = false;
            for current_slot in current_ref {
                let next = &next;
                let min_failed = &min_failed;
                let task = move || {
                    let mut done: Vec<(usize, crate::ContentIdentityItem)> = Vec::new();
                    let mut errors: Vec<(usize, Error)> = Vec::new();
                    let mut reader = match self.new_sources() {
                        Ok(reader) => reader,
                        Err(error) => {
                            min_failed.fetch_min(0, Ordering::AcqRel);
                            return (done, vec![(0, error)], None);
                        }
                    };
                    loop {
                        let slot = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&orig_index) = order.get(slot) else {
                            break;
                        };
                        if orig_index >= min_failed.load(Ordering::Acquire) {
                            continue;
                        }
                        current_slot.store(orig_index, Ordering::Release);
                        match work_ref(&mut reader, orig_index) {
                            Ok(record) => done.push((orig_index, record)),
                            Err(error) => {
                                min_failed.fetch_min(orig_index, Ordering::AcqRel);
                                errors.push((orig_index, error));
                            }
                        }
                    }
                    (done, errors, Some(reader))
                };
                match std::thread::Builder::new().spawn_scoped(scope, task) {
                    Ok(handle) => handles.push((current_slot, handle)),
                    Err(_) => spawn_failed = true,
                }
            }
            if spawn_failed || handles.is_empty() {
                loop {
                    let slot = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&orig_index) = order.get(slot) else {
                        break;
                    };
                    if orig_index >= min_failed.load(Ordering::Acquire) {
                        continue;
                    }
                    match work_ref(sources, orig_index) {
                        Ok(record) => completed.push((orig_index, record)),
                        Err(error) => {
                            min_failed.fetch_min(orig_index, Ordering::AcqRel);
                            refused.push((orig_index, error));
                        }
                    }
                }
            }
            for (current_slot, handle) in handles {
                match handle.join() {
                    Ok((done, errors, reader)) => {
                        completed.extend(done);
                        refused.extend(errors);
                        if let Some(reader) = reader {
                            workers_done.push(reader);
                        }
                    }
                    Err(_) => {
                        let panicked_at = current_slot.load(Ordering::Acquire);
                        refused.push((
                            panicked_at,
                            Error::Container("content identity v2.1 worker panicked".into()),
                        ));
                    }
                }
            }
        });
        for worker in &workers_done {
            sources.absorb(worker);
        }
        if let Some((_, error)) = refused.into_iter().min_by_key(|(index, _)| *index) {
            return Err(error);
        }
        completed.sort_unstable_by_key(|(orig_index, _)| *orig_index);
        Ok(completed.into_iter().map(|(_, record)| record).collect())
    }

    /// The v2.1 record for one storage or asset slice.
    ///
    /// With a table, the record is reused only when its signed descriptor
    /// matches exactly and both 4 KiB witness windows still hash to the
    /// recorded values; otherwise the slice is a moved/new slice and hashing
    /// it is the caller's choice (verification refuses it as a missing
    /// record). Without a table, the slice is read and hashed in full.
    pub(super) fn v21_slice_record(
        &self,
        sources: &mut Sources,
        descriptors: &BTreeMap<Vec<u8>, u64>,
        key: RecordKey<'_>,
        source: &PayloadUse,
        table: Option<&V21TableIndex<'_>>,
    ) -> Result<crate::ContentIdentityItem> {
        if let Some(table) = table {
            let lookup = (
                key.section,
                key.rank,
                key.name,
                source.slice.payload_id.as_slice(),
                source.slice.offset,
                source.slice.nbytes,
            );
            let record = table.get(&lookup).copied().ok_or_else(|| {
                Error::Manifest(format!(
                    "content identity v2.1 has no digest record for {}/{}",
                    key.section, key.name
                ))
            })?;
            let (prefix, suffix) = self.v21_witness(sources, descriptors, source)?;
            if prefix != record.prefix || suffix != record.suffix {
                return Err(Error::Crypto(format!(
                    "content identity: base slice {}/{} ({}..{}) differs from its recorded \
                     {} B witness",
                    key.section,
                    key.name,
                    source.slice.offset,
                    source.slice.offset + source.slice.nbytes,
                    crate::content::WITNESS_BYTES
                )));
            }
            return Ok(record.clone());
        }
        // The stored-byte pass has normally proved a whole-payload slice
        // already, capturing both its digest and 4 KiB prefix/suffix witnesses
        // in one streaming pass. Only a payload the pass did not prove (or a
        // partial slice) is streamed here, capturing digest + witnesses together
        // without re-reading the slice edges from disk.
        let (digest, (prefix, suffix)) =
            match sources.verified_whole_payload_with_witness(&source.slice, descriptors) {
                Some((digest, Some(witness))) => (digest, witness),
                Some((digest, None)) => {
                    let witness = self.v21_witness(sources, descriptors, source)?;
                    (digest, witness)
                }
                None => {
                    let mut hasher = crate::crypto::FastSha256::new();
                    let mut witness = WitnessRing::new();
                    sources.for_each_slice_chunk(
                        &source.slice,
                        descriptors,
                        &self.locations,
                        |chunk| {
                            hasher.update(chunk);
                            witness.update(chunk);
                            Ok(())
                        },
                    )?;
                    let digest: [u8; 32] = hasher.finalize();
                    let pair = witness.finish_with_digest(digest);
                    (digest, pair)
                }
            };
        Ok(crate::ContentIdentityItem {
            section: key.section.to_owned(),
            rank: key.rank,
            name: key.name.to_owned(),
            payload_id: source.slice.payload_id.clone(),
            offset: source.slice.offset,
            nbytes: source.slice.nbytes,
            digest,
            prefix,
            suffix,
        })
    }

    /// SHA-256 of the first and last [`WITNESS_BYTES`] bytes of one slice.
    /// The windows are read directly from the source file; the middle of a
    /// large slice is deliberately not.
    pub(super) fn v21_witness(
        &self,
        sources: &mut Sources,
        descriptors: &BTreeMap<Vec<u8>, u64>,
        source: &PayloadUse,
    ) -> Result<([u8; 32], [u8; 32])> {
        let window = crate::content::WITNESS_BYTES.min(source.slice.nbytes);
        let len = usize::try_from(window)
            .map_err(|_| Error::Container("payload witness is wider than the host".into()))?;
        let mut buf = [0u8; crate::content::WITNESS_BYTES as usize];
        let prefix =
            self.v21_window_hash(sources, descriptors, &source.slice, 0, &mut buf[..len])?;
        if source.slice.nbytes <= crate::content::WITNESS_BYTES {
            return Ok((prefix, prefix));
        }
        let suffix = self.v21_window_hash(
            sources,
            descriptors,
            &source.slice,
            source.slice.nbytes - window,
            &mut buf[..len],
        )?;
        Ok((prefix, suffix))
    }

    fn v21_window_hash(
        &self,
        sources: &mut Sources,
        descriptors: &BTreeMap<Vec<u8>, u64>,
        slice: &PayloadSlice,
        relative: u64,
        buf: &mut [u8],
    ) -> Result<[u8; 32]> {
        if !buf.is_empty() {
            sources.copy_slice_range_buffered(
                slice,
                descriptors,
                &self.locations,
                relative,
                buf,
            )?;
        }
        Ok(sha256(buf))
    }

    /// Check a v2.1 declaration against the package.
    ///
    /// `reuse` is the cheap mode: compose the digest from the declaration's
    /// own records and read only the witness windows. `false` is the full
    /// restatement: read and hash every slice and require the resulting record
    /// set to equal the declaration's table exactly. Both modes require the
    /// written digest to match and the table to describe exactly this slice
    /// set; the cheap mode's only shortcut is trusting the signed per-slice
    /// digests for bytes outside the witness window.
    pub(super) fn verify_declared_v21(
        &self,
        sources: &mut Sources,
        declared: &crate::ContentIdentity,
        reuse: bool,
    ) -> Result<[u8; 32]> {
        let table = reuse.then_some(declared.items.as_slice());
        let (computed, mut used) = self.content_id_v21_over_sources(sources, table)?;
        if computed != declared.digest {
            return Err(Error::Crypto(format!(
                "content identity v2.1 digest does not match its recorded per-slice digests: \
                 declared {}, composed {}",
                hex::encode(declared.digest),
                hex::encode(computed)
            )));
        }
        let mut wanted = declared.items.clone();
        crate::content::sort_identity_items(&mut wanted);
        crate::content::sort_identity_items(&mut used);
        if wanted != used {
            return Err(Error::Crypto(
                "content identity v2.1 table does not describe exactly the package's slices".into(),
            ));
        }
        Ok(computed)
    }

    /// The assets section, streamed: each asset's bytes are hashed into the
    /// digest and against its independently signed sha256, so the recomputed
    /// content id still cannot ignore a tampered asset.
    pub(super) fn stream_assets_section(
        &self,
        stream: &mut crate::content::ContentIdStream,
        sources: &mut Sources,
    ) -> Result<()> {
        let items = self
            .asset_plans
            .iter()
            .map(|plan| {
                (
                    plan.name.clone(),
                    ContentItem::Asset {
                        plan,
                        descriptors: &self.descriptors,
                    },
                )
            })
            .collect();
        self.stream_named_section(stream, sources, "assets", items)
    }

    fn resource_section_workers(
        &self,
        sources: &Sources,
        items: usize,
        rank_workers: usize,
    ) -> usize {
        if sources.pacing.is_some() || items < 2 {
            return 1;
        }
        (self.pass_workers(items) / rank_workers.max(1)).max(1)
    }

    /// Emit one content-id section whose items may be arbitrarily large.
    ///
    /// Items are ordered by `(name, data)` exactly like the in-memory digest
    /// (`crate::content::content_id*`): unique names sort by name alone and
    /// their bytes are streamed in bounded chunks; the rare duplicate name
    /// within a section is materialized so its data can break the tie. The
    /// digest bytes are therefore identical to the in-memory computation
    /// without ever holding a section in memory.
    pub(super) fn stream_named_section(
        &self,
        stream: &mut crate::content::ContentIdStream,
        sources: &mut Sources,
        section: &str,
        items: Vec<(String, ContentItem<'_>)>,
    ) -> Result<()> {
        self.stream_named_section_with_workers(stream, sources, section, items, 1)
    }

    fn stream_named_section_with_workers(
        &self,
        stream: &mut crate::content::ContentIdStream,
        sources: &mut Sources,
        section: &str,
        mut items: Vec<(String, ContentItem<'_>)>,
        section_workers: usize,
    ) -> Result<()> {
        const PARALLEL_RESOURCE_MAX_BYTES: u64 = 16 << 20;
        const PARALLEL_WINDOW_MAX_BYTES: u64 = 64 << 20;
        const PARALLEL_WINDOW_MAX_ITEMS: usize = 64;

        items.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
        stream.begin_section(section, items.len());
        let parallel_workers = if sources.pacing.is_none() {
            section_workers.max(1)
        } else {
            1
        };
        let mut index = 0;
        while index < items.len() {
            if parallel_workers > 1 {
                let mut batch_end = index;
                let mut batch_bytes = 0u64;
                while batch_end < items.len() && batch_end - index < PARALLEL_WINDOW_MAX_ITEMS {
                    let unique = (batch_end == 0 || items[batch_end - 1].0 != items[batch_end].0)
                        && (batch_end + 1 == items.len()
                            || items[batch_end + 1].0 != items[batch_end].0);
                    if !unique {
                        break;
                    }
                    let ContentItem::Resource { resource, .. } = &items[batch_end].1 else {
                        break;
                    };
                    if resource.decoded_nbytes > PARALLEL_RESOURCE_MAX_BYTES {
                        break;
                    }
                    if batch_end > index
                        && batch_bytes.saturating_add(resource.decoded_nbytes)
                            > PARALLEL_WINDOW_MAX_BYTES
                    {
                        break;
                    }
                    batch_bytes = batch_bytes.saturating_add(resource.decoded_nbytes);
                    batch_end += 1;
                }
                if batch_end - index >= 2 {
                    let batch = &items[index..batch_end];
                    self.feed_resource_window(stream, sources, batch, parallel_workers)?;
                    index = batch_end;
                    continue;
                }
            }
            let mut end = index + 1;
            while end < items.len() && items[end].0 == items[index].0 {
                end += 1;
            }
            if end - index == 1 {
                let (name, item) = &items[index];
                stream.begin_item(name, item.len());
                let mut sink = |chunk: &[u8]| {
                    stream.update(chunk);
                    Ok(())
                };
                item.feed(sources, &self.locations, &mut sink)?;
            } else {
                // Duplicate names order by data (`sort_items` semantics). The
                // item's declared length is the framing length, not the
                // materialized length: a v2.1 digest item is framed with its
                // slice's `nbytes` but contributes only the 32-byte digest.
                let mut run: Vec<(String, u64, Vec<u8>)> = Vec::with_capacity(end - index);
                for (name, item) in &items[index..end] {
                    run.push((
                        name.clone(),
                        item.len(),
                        item.to_vec(sources, &self.locations)?,
                    ));
                }
                run.sort_by(|a, b| a.2.cmp(&b.2));
                for (name, len, bytes) in &run {
                    stream.begin_item(name, *len);
                    stream.update(bytes);
                }
            }
            index = end;
        }
        Ok(())
    }

    /// Decode one bounded window of unique-name `ContentItem::Resource` entries
    /// across `workers` threads while pipelining decoded buffers directly into
    /// `stream` in exact ascending batch order (recycling buffers across items
    /// to avoid per-item `mmap`/`munmap` churn).
    fn feed_resource_window(
        &self,
        stream: &mut crate::content::ContentIdStream,
        sources: &mut Sources,
        batch: &[(String, ContentItem<'_>)],
        workers: usize,
    ) -> Result<()> {
        struct PipelineState {
            slots: Vec<Option<Result<Vec<u8>>>>,
            free_bufs: Vec<Vec<u8>>,
            active_workers: usize,
            open_error: Option<Error>,
        }
        struct ActiveWorkerGuard<'a> {
            state: &'a Mutex<PipelineState>,
            ready: &'a Condvar,
        }
        impl Drop for ActiveWorkerGuard<'_> {
            fn drop(&mut self) {
                let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
                guard.active_workers = guard.active_workers.saturating_sub(1);
                self.ready.notify_all();
            }
        }

        let workers = workers.max(1).min(batch.len());
        let next = AtomicUsize::new(0);
        let min_failed = AtomicUsize::new(usize::MAX);
        let worker_current: Vec<AtomicUsize> =
            (0..workers).map(|_| AtomicUsize::new(usize::MAX)).collect();
        let state = Mutex::new(PipelineState {
            slots: (0..batch.len()).map(|_| None).collect(),
            free_bufs: Vec::with_capacity(workers),
            active_workers: 0,
            open_error: None,
        });
        let ready = Condvar::new();
        let mut refused: Vec<(usize, Error)> = Vec::new();
        let mut workers_done: Vec<Sources> = Vec::with_capacity(workers);
        let current_ref = &worker_current;

        let decode_item = |reader: &mut Sources, buf: &mut Vec<u8>, idx: usize| -> Result<()> {
            let ContentItem::Resource {
                resource,
                descriptors,
            } = &batch[idx].1
            else {
                unreachable!("feed_resource_window only receives ContentItem::Resource");
            };
            buf.clear();
            let want = usize::try_from(resource.decoded_nbytes).unwrap_or(0);
            if buf.capacity() < want {
                let _ = buf.try_reserve(want - buf.len());
            }
            reader.decode_resource_chunks(resource, descriptors, &self.locations, |chunk| {
                buf.extend_from_slice(chunk);
                Ok(())
            })
        };

        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for current_slot in current_ref {
                let next = &next;
                let min_failed = &min_failed;
                let state = &state;
                let ready = &ready;
                let decode_item = &decode_item;
                {
                    let mut guard = state.lock().unwrap_or_else(|p| p.into_inner());
                    guard.active_workers += 1;
                }
                let work = move || -> Option<Sources> {
                    let _active = ActiveWorkerGuard { state, ready };
                    let mut reader = match self.new_sources() {
                        Ok(reader) => reader,
                        Err(error) => {
                            min_failed.fetch_min(0, Ordering::AcqRel);
                            let mut guard = state.lock().unwrap_or_else(|p| p.into_inner());
                            if guard.open_error.is_none() {
                                guard.open_error = Some(error);
                            }
                            ready.notify_all();
                            return None;
                        }
                    };
                    let mut buf = Vec::new();
                    loop {
                        let idx = next.fetch_add(1, Ordering::Relaxed);
                        if idx >= batch.len() {
                            break;
                        }
                        if idx >= min_failed.load(Ordering::Acquire) {
                            continue;
                        }
                        current_slot.store(idx, Ordering::Release);
                        if buf.capacity() == 0 {
                            let mut guard = state.lock().unwrap_or_else(|p| p.into_inner());
                            if let Some(recycled) = guard.free_bufs.pop() {
                                buf = recycled;
                            }
                        }
                        match decode_item(&mut reader, &mut buf, idx) {
                            Ok(()) => {
                                let filled = std::mem::take(&mut buf);
                                let mut guard = state.lock().unwrap_or_else(|p| p.into_inner());
                                guard.slots[idx] = Some(Ok(filled));
                                if let Some(recycled) = guard.free_bufs.pop() {
                                    buf = recycled;
                                }
                                ready.notify_all();
                            }
                            Err(error) => {
                                buf.clear();
                                min_failed.fetch_min(idx, Ordering::AcqRel);
                                let mut guard = state.lock().unwrap_or_else(|p| p.into_inner());
                                guard.slots[idx] = Some(Err(error));
                                ready.notify_all();
                            }
                        }
                    }
                    Some(reader)
                };
                match std::thread::Builder::new().spawn_scoped(scope, work) {
                    Ok(handle) => handles.push((current_slot, handle)),
                    Err(_) => {
                        let mut guard = state.lock().unwrap_or_else(|p| p.into_inner());
                        guard.active_workers = guard.active_workers.saturating_sub(1);
                    }
                }
            }

            if handles.is_empty() {
                let mut buf = Vec::new();
                for (idx, (name, item)) in batch.iter().enumerate() {
                    match decode_item(sources, &mut buf, idx) {
                        Ok(()) => {
                            stream.begin_item(name, item.len());
                            stream.update(&buf);
                        }
                        Err(error) => {
                            refused.push((idx, error));
                            break;
                        }
                    }
                }
            } else {
                for (want, (name, item)) in batch.iter().enumerate() {
                    let ready_slot = {
                        let mut guard = state.lock().unwrap_or_else(|p| p.into_inner());
                        while guard.slots[want].is_none() && guard.active_workers > 0 {
                            guard = ready.wait(guard).unwrap_or_else(|p| p.into_inner());
                        }
                        guard.slots[want].take()
                    };
                    match ready_slot {
                        Some(Ok(mut buf)) => {
                            stream.begin_item(name, item.len());
                            stream.update(&buf);
                            buf.clear();
                            let mut guard = state.lock().unwrap_or_else(|p| p.into_inner());
                            if guard.free_bufs.len() < workers {
                                guard.free_bufs.push(buf);
                            }
                        }
                        Some(Err(error)) => {
                            min_failed.fetch_min(want, Ordering::AcqRel);
                            refused.push((want, error));
                            break;
                        }
                        None => break,
                    }
                }
            }

            for (current_slot, handle) in handles {
                match handle.join() {
                    Ok(Some(reader)) => workers_done.push(reader),
                    Ok(None) => {}
                    Err(_) => {
                        let panicked_at = current_slot.load(Ordering::Acquire);
                        refused.push((
                            panicked_at,
                            Error::Container("content identity resource worker panicked".into()),
                        ));
                    }
                }
            }
        });
        for worker in &workers_done {
            sources.absorb(worker);
        }
        let mut final_state = state.into_inner().unwrap_or_else(|p| p.into_inner());
        if let Some(error) = final_state.open_error.take() {
            refused.push((0, error));
        }
        for (idx, slot) in final_state.slots.into_iter().enumerate() {
            if let Some(Err(error)) = slot {
                refused.push((idx, error));
            }
        }
        if let Some((_, error)) = refused.into_iter().min_by_key(|(index, _)| *index) {
            return Err(error);
        }
        Ok(())
    }

    pub(super) fn content_capacities(&self) -> Vec<(String, u64)> {
        crate::content::capacity_items(
            self.directory.max_active(),
            self.max_sequence_tokens,
            self.contract.page_tokens,
            self.prefill_chunk_size,
            self.contract.vocab,
        )
    }

    pub(super) fn content_id_over_sources(&self, sources: &mut Sources) -> Result<([u8; 32], u64)> {
        let plan = crate::content::canonical_plan_bytes(&self.contract_raw)?;
        let mut bytes_hashed = plan.len() as u64;

        let mut graphs = Vec::with_capacity(self.selected_rank.graphs.len());
        for graph in &self.selected_rank.graphs {
            let resource = self
                .selected_rank
                .resources
                .get(graph.resource as usize)
                .ok_or_else(|| {
                    Error::Manifest(format!(
                        "content identity: graph {} names absent resource {}",
                        graph.name, graph.resource
                    ))
                })?;
            graphs.push((
                graph.name.clone(),
                ContentItem::Resource {
                    resource,
                    descriptors: &self.descriptors,
                },
            ));
        }

        let mut kernels = Vec::with_capacity(self.selected_rank.modules.len());
        for module in &self.selected_rank.modules {
            let resource = self
                .selected_rank
                .resources
                .get(module.cubin as usize)
                .ok_or_else(|| {
                    Error::Manifest(format!(
                        "content identity: module {} names absent resource {}",
                        module.name, module.cubin
                    ))
                })?;
            kernels.push((
                module.name.clone(),
                ContentItem::Resource {
                    resource,
                    descriptors: &self.descriptors,
                },
            ));
        }

        for (_, item) in &graphs {
            bytes_hashed += item.len();
        }
        for (_, item) in &kernels {
            bytes_hashed += item.len();
        }
        bytes_hashed += self
            .asset_plans
            .iter()
            .map(|plan| plan.source.slice.nbytes)
            .sum::<u64>();
        let capacities = self.content_capacities();
        bytes_hashed += crate::content::capacity_bytes(&capacities);

        let mut stream = crate::content::ContentIdStream::new();
        emit_inline_section(&mut stream, "plan", vec![("plan".to_string(), plan)]);
        let graph_workers = self.resource_section_workers(sources, graphs.len(), 1);
        let kernel_workers = self.resource_section_workers(sources, kernels.len(), 1);
        self.stream_named_section_with_workers(
            &mut stream,
            sources,
            "graphs",
            graphs,
            graph_workers,
        )?;
        self.stream_named_section_with_workers(
            &mut stream,
            sources,
            "kernels",
            kernels,
            kernel_workers,
        )?;
        self.stream_assets_section(&mut stream, sources)?;
        stream.put_capacities(&capacities);
        Ok((stream.finish(), bytes_hashed))
    }

    pub(super) fn verify_declared_content(
        &self,
        sources: &mut Sources,
    ) -> Result<crate::ContentVerification> {
        let Some(declared) = self.content.clone() else {
            return Ok(crate::ContentVerification {
                declared: None,
                recomputed: None,
                verified: false,
            });
        };
        declared.validate()?;
        let recomputed = if declared.version == crate::content::VERSION_V21 {
            self.verify_declared_v21(sources, &declared, false)?
        } else if declared.version == crate::content::VERSION_V2 {
            self.content_id_v2_over_sources(sources)?.0
        } else {
            self.content_id_over_sources(sources)?.0
        };
        if recomputed != declared.digest {
            return Err(Error::Crypto(format!(
                "content_id mismatch: the signed declaration is {} but the packaged \
                 content hashes to {}",
                hex::encode(declared.digest),
                hex::encode(recomputed)
            )));
        }
        Ok(crate::ContentVerification {
            declared: Some(declared),
            recomputed: Some(recomputed),
            verified: true,
        })
    }
}
