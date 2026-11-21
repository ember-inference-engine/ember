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
        // Steps were planned in image order; collect the ones the range
        // intersects and require them to tile the requested range exactly.
        let covering: Vec<usize> = self
            .steps
            .iter()
            .enumerate()
            .filter(|(_, step)| step.offset < end && offset < step.offset + step.size)
            .map(|(index, _)| index)
            .collect();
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

    /// Fail-closed preflight: tuned-binding catalog validation, semantic /
    /// physical equality, and the refusal to execute startup tuning graphs.
    pub fn preflight(&self) -> Result<()> {
        self.require_authenticated()?;
        self.preflight_directory(&self.directory)
    }

    /// Run the same fail-closed startup preflight against one rank's directory.
    /// A selected rank must not be checked against rank 0's graphs, buffers or
    /// tuning declarations.
    pub fn preflight_for_rank(&self, rank: u32) -> Result<()> {
        self.require_authenticated()?;
        let directory = self.directory_for_rank(rank)?;
        self.preflight_directory(&directory)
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
