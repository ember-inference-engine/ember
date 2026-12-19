//! Package accessors, lazy image ranges and preflight entry points.

use super::*;

impl Payload2 {
    /// Materialize exactly the planned steps that cover one byte range a
    /// consumer is about to read, at their planned offsets.
    ///
    /// This is the whole lazy-image policy: authentication
    /// ([`Payload2::authenticate`]) writes nothing, and the synthetic image
    /// grows only over the ranges a consumer actually touches. A single-rank
    /// `serve` that reads one rank's directory therefore bounds the temporary
    /// image to that rank's initializer, resource and global bytes (plus any
    /// frontend asset it reads), never the whole multi-rank payload; a
    /// package-wide check such as `rank-check` materializes nothing at all.
    ///
    /// A range no planned step covers — or one that only partially overlaps
    /// the planned layout — is refused by name rather than served as zeros or
    /// a short read. This is what keeps the bounded image honest: unwritten
    /// holes can never be read.
    pub fn ensure_range(&self, offset: u64, len: u64) -> Result<()> {
        self.require_authenticated()?;
        let _foreground = self.pacing.enter();
        let end = offset
            .checked_add(len)
            .ok_or_else(|| Error::Container("payload read range overflows u64".into()))?;
        if len == 0 {
            return Ok(());
        }
        let mut image = self
            .image
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(failure) = &image.failure {
            return Err(Error::Container(format!(
                "the synthetic image could not be materialized earlier: {failure}"
            )));
        }
        // Steps were planned in image order; binary-search to the first step
        // that can intersect `[offset, end)` and collect until `step.offset >= end`.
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
            covered_from = covered_from.max(step.offset + step.size);
        }
        if covering.is_empty() || covered_from < end {
            return Err(Error::Container(format!(
                "payload read {offset}+{len} is not covered by the planned synthetic layout \
                 ({}, {} planned B)",
                self.steps.len(),
                self.payload_len
            )));
        }
        self.check_read_stamps(&covering)?;
        let missing: Vec<usize> = covering
            .iter()
            .copied()
            .filter(|&index| !image.done[index])
            .collect();
        if missing.is_empty() {
            return Ok(());
        }
        let outcome = (|| -> Result<()> {
            let mut sources = self.take_sources()?;
            if image.writer.is_none() {
                image.writer = Some(OpenOptions::new().write(true).open(self.synthetic.path())?);
            }
            for index in missing {
                let writer = image.writer.as_mut().expect("opened above");
                self.write_step(index, &mut sources, writer)?;
                image.done[index] = true;
            }
            Ok(())
        })();
        if let Err(error) = outcome {
            image.failure = Some(error.to_string());
            return Err(error);
        }
        Ok(())
    }
    /// Materialize a named frontend asset into the synthetic image if it has
    /// not been published yet, returning its verified bytes directly on that
    /// first materialization so [`crate::Package::read_asset`] avoids both the
    /// temp-file readback and a duplicate SHA-256 pass. Returns `Ok(None)` when
    /// the asset was already materialized earlier (so the caller reads and
    /// re-verifies it from the synthetic image as before).
    pub(crate) fn ensure_asset_and_read(&self, name: &str) -> Result<Option<Vec<u8>>> {
        self.require_authenticated()?;
        let _foreground = self.pacing.enter();
        let (asset_index, asset) = self
            .assets
            .iter()
            .enumerate()
            .find(|(_, a)| a.name == name)
            .ok_or_else(|| Error::Container(format!("no asset {name} in the payload package")))?;
        let first = self
            .steps
            .partition_point(|step| step.offset.saturating_add(step.size) <= asset.offset);
        let Some(step) = self.steps.get(first) else {
            self.ensure_range(asset.offset, asset.size)?;
            return Ok(None);
        };
        if step.offset != asset.offset
            || step.size != asset.size
            || !matches!(step.op, MaterializeOp::Asset(idx) if idx == asset_index)
        {
            self.ensure_range(asset.offset, asset.size)?;
            return Ok(None);
        }
        let mut image = self
            .image
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(failure) = &image.failure {
            return Err(Error::Container(format!(
                "the synthetic image could not be materialized earlier: {failure}"
            )));
        }
        self.check_read_stamps(&[first])?;
        if image.done[first] {
            return Ok(None);
        }
        let outcome = (|| -> Result<Vec<u8>> {
            let plan = self
                .asset_plans
                .get(asset_index)
                .ok_or_else(|| Error::Manifest("asset plan index is out of range".into()))?;
            let mut sources = self.take_sources()?;
            let bytes = self.verified_asset(plan, &mut sources)?;
            if bytes.len() as u64 != step.size {
                return Err(Error::Container(format!(
                    "synthetic payload step {} wrote {} B but the signed layout declares {} B",
                    step.file,
                    bytes.len(),
                    step.size
                )));
            }
            if image.writer.is_none() {
                image.writer = Some(OpenOptions::new().write(true).open(self.synthetic.path())?);
            }
            let writer = image.writer.as_mut().expect("opened above");
            writer.seek(SeekFrom::Start(step.offset))?;
            writer.write_all(&bytes)?;
            writer.flush()?;
            image.done[first] = true;
            Ok(bytes)
        })();
        match outcome {
            Ok(bytes) => Ok(Some(bytes)),
            Err(error) => {
                image.failure = Some(error.to_string());
                Err(error)
            }
        }
    }

    pub fn synthetic_path(&self) -> &Path {
        self.synthetic.path()
    }

    /// One named frontend asset from the synthetic image.
    pub fn read_asset(&self, file: &mut File, name: &str) -> Result<Vec<u8>> {
        let asset =
            self.assets.iter().find(|a| a.name == name).ok_or_else(|| {
                Error::Container(format!("no asset {name} in the payload package"))
            })?;
        let len = usize::try_from(asset.size).map_err(|_| {
            Error::Container(format!("asset {name} is wider than the host address space"))
        })?;
        let mut out = Vec::new();
        out.try_reserve_exact(len).map_err(|e| {
            Error::Container(format!("cannot allocate {len} B for asset {name}: {e}"))
        })?;
        out.resize(len, 0);
        file.seek(SeekFrom::Start(asset.offset))?;
        file.read_exact(&mut out)?;
        let actual = sha256(&out);
        if hex::encode(actual) != asset.sha256 {
            return Err(Error::Container(format!(
                "asset {name}: sha256 mismatch (expected {}, got {})",
                asset.sha256,
                hex::encode(actual)
            )));
        }
        Ok(out)
    }

    /// Read one named frontend asset and verify its SHA-256 without requiring
    /// `&mut Package`: materializes into the synthetic image on first read
    /// (matching [`crate::Package::read_asset`]) and reads from a local handle
    /// on subsequent reads.
    pub fn read_asset_verified(&self, name: &str) -> Result<Vec<u8>> {
        if let Some(bytes) = self.ensure_asset_and_read(name)? {
            return Ok(bytes);
        }
        let mut file = File::open(self.synthetic_path())?;
        self.read_asset(&mut file, name)
    }

    /// Read one named frontend asset, verify its SHA-256 against the signed
    /// manifest, and return both the verified bytes and the 32-byte digest so
    /// downstream tokenizer and grammar builders do not re-hash the same blob.
    pub fn read_asset_verified_with_digest(&self, name: &str) -> Result<(Vec<u8>, [u8; 32])> {
        let bytes = self.read_asset_verified(name)?;
        let asset =
            self.assets.iter().find(|a| a.name == name).ok_or_else(|| {
                Error::Container(format!("no asset {name} in the payload package"))
            })?;
        let mut digest = [0u8; 32];
        hex::decode_to_slice(&asset.sha256, &mut digest).map_err(|_| {
            Error::Manifest(format!(
                "asset {name} declares malformed sha256 {:?}",
                asset.sha256
            ))
        })?;
        Ok((bytes, digest))
    }

    /// The frontend facts this package declares, in ember's shape.
    pub fn facts(&self) -> Facts {
        // The exact signed bytes the equivalent `Info` and `Info.f8` hold in
        // the other envelopes: the package body, and its frontend message.
        let body = Msg::new(&self.raw)
            .bytes(4)
            .ok()
            .flatten()
            .unwrap_or(&[])
            .to_vec();
        let frontend_raw = Msg::new(&body)
            .bytes(6)
            .ok()
            .flatten()
            .unwrap_or(&[])
            .to_vec();
        let sampling = self.sampling;
        Facts {
            namespace: self.namespace.clone(),
            source: self.official_source.clone(),
            hashes: vec![hex::encode(self.package_id)],
            info: Info {
                version: self.format_version as u64,
                blobs: self.assets.clone(),
                engram: None,
                sampling,
                tokens: Some(crate::manifest::Tokens {
                    eos: self.tokens_eos.clone(),
                    eot: String::new(),
                    special: Vec::new(),
                    eos_ids: self.frontend_eos.clone(),
                }),
                base: None,
                raw: body.clone(),
                frontend_raw,
            },
            // A payload-2 envelope carries no structured-output claim.
            grammar: None,
            raw: body,
        }
    }

    pub fn external(&self) -> crate::manifest::External {
        crate::manifest::External {
            size: self.payload_len,
            sha256: Vec::new(),
            shards: Vec::new(),
        }
    }

    /// Names of the startup producers any serving graph references, in catalog
    /// order.
    pub fn referenced_tuning_graphs(&self) -> Vec<String> {
        referenced_tuning_graphs(&self.directory)
    }

    /// Refuse a boot that will not run the startup pass. Only `ember serve`
    /// launches the referenced producers (`ember-cli/src/serve/tuning.rs`)
    /// before the first request; any other launcher would replay tuned graphs
    /// against status and parameter buffers no producer has written.
    pub fn refuse_startup_tuning(&self, rank: u32) -> Result<()> {
        let referenced = referenced_tuning_graphs(self.rank_directory(rank)?);
        if referenced.is_empty() {
            return Ok(());
        }
        Err(Error::Unsupported {
            feature: "tuning-graph",
            detail: format!(
                "startup tuning graphs are run only by ember serve (found {} referenced: {}); \
                 serve this package, or re-export it without runtime collective tuning",
                referenced.len(),
                referenced.join(", ")
            ),
        })
    }

    /// Fail-closed preflight: tuned-binding catalog validation and semantic /
    /// physical equality of the startup tuning declarations.
    pub fn preflight(&self) -> Result<()> {
        self.require_authenticated()?;
        self.preflight_directory(&self.directory)
    }

    /// Run the same fail-closed startup preflight against one rank's directory.
    /// A selected rank must not be checked against rank 0's graphs, buffers or
    /// tuning declarations.
    pub fn preflight_for_rank(&self, rank: u32) -> Result<()> {
        self.require_authenticated()?;
        let view = self.rank_view(rank)?;
        self.preflight_directory(&view.directory)
    }

    pub(crate) fn is_rank_verified(&self, rank: u32, key: &[u8; 32]) -> bool {
        self.verified_ranks
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .contains(&(rank, *key))
    }

    pub(crate) fn mark_rank_verified(&self, rank: u32, key: &[u8; 32]) {
        self.verified_ranks
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert((rank, *key));
    }

    pub(super) fn preflight_directory(&self, directory: &Directory) -> Result<()> {
        // The tuning catalog and the serving contract are signed bytes, but
        // they are not trusted *semantics* until the package has authenticated.
        // Refuse to consume them (or the page geometry derived from them) for
        // an unverified image.
        // Relocation records describe a post-load fixup this reader does not
        // apply, and `flare.derivations` declares acquisition targets this
        // reader does not build. Copying stored bytes verbatim while ignoring
        // either would be a partially correct runtime, so both are refused
        // rather than guessed.
        if self.has_derivations {
            return Err(Error::Unsupported {
                feature: "payload-derivations",
                detail: "the package ships flare.derivations, which this build does not apply"
                    .into(),
            });
        }
        if let Some(device) = directory
            .devices
            .iter()
            .find(|device| device.relocations != 0)
        {
            return Err(Error::Unsupported {
                feature: "payload-relocations",
                detail: format!(
                    "allocation {} declares {} relocation record(s); this build copies stored \
                     bytes verbatim and does not apply relocations",
                    device.name, device.relocations
                ),
            });
        }
        validate_frontend_image(self.frontend_image)?;
        if self.frontend_eos.is_empty()
            || self.frontend_eos.len() > 8
            || self.frontend_eos.iter().collect::<BTreeSet<_>>().len() != self.frontend_eos.len()
        {
            return Err(Error::Manifest(
                "frontend settings must declare one through eight distinct EOS token ids".into(),
            ));
        }
        if directory.devices.is_empty() || directory.graphs.is_empty() {
            return Err(Error::Manifest(
                "serving package has no allocation or executable graph".into(),
            ));
        }
        validate_execution_shape(directory, &self.contract, self.input_frame_bytes)?;
        validate_completion_geometry(directory, self.completion_token_capacity)?;
        validate_tuning(directory, &self.contract)
    }

    /// The selected deployment's prepared model contract, parsed from the exact
    /// signed bytes rather than scanned out of the file tail.
    pub fn model_contract(&self) -> Result<crate::contract::ModelContract> {
        crate::contract::parse_model_contract(&self.contract_raw).ok_or_else(|| {
            Error::Manifest(format!(
                "payload-2 deployment {:?} carries a prepared model contract that does not \
                 parse as a graph contract run",
                self.deployment_id
            ))
        })
    }
}
