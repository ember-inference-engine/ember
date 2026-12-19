//! Admission, receipts and the background verification pass.

use super::*;

impl Payload2 {
    /// Authenticate this package under `publisher_public_key` with today's
    /// complete streaming pass, exactly once per package.
    ///
    /// This is the explicit audit entry (`ember verify`, `--paranoid`). It is
    /// deliberately not the ordinary serving boot: [`Payload2::admit`] with
    /// [`AdmissionMode::Fast`] verifies signatures and the signed structure,
    /// then defers the byte-level pass.
    ///
    /// Order is the security property, not an implementation detail:
    ///
    /// 1. every Ed25519 body (package, deployments, ranks) and every parent
    ///    commitment;
    /// 2. the complete ordered rank set: every deployment rank commitment,
    ///    signed rank body, rank id, world-size declaration and parent
    ///    deployment id must be coherent. A missing, duplicated, reordered,
    ///    extra or wrong-world-size rank is refused here, after every
    ///    signature and parent commitment has named a malformed body and
    ///    before schema/Engram validation or any stored byte;
    /// 3. the signed schema: payload roles, allocation/relocation geometry,
    ///    module/function/graph references and executable kind/role pairing,
    ///    for rank 0 and every additional rank in its own descriptor scope;
    /// 4. **every** stored byte of **every** rank, by streaming reads: each
    ///    payload slice's signed descriptor digest, every executable's
    ///    compressed-chunk chain, payload descriptor, zstd frame and decoded
    ///    length, and every frontend asset's independently signed digest;
    /// 5. `flare.derivations` are expanded and their outputs hashed against the
    ///    signed target descriptors; relocations are validated against their
    ///    target allocation and, if present, refused by name;
    /// 6. the declared content identity is recomputed over the same streamed
    ///    plaintext (graph/cubin resources, storage slices, assets) and
    ///    compared.
    ///
    /// Authentication writes nothing. The synthetic image is materialized
    /// lazily, range by range, when a consumer actually reads
    /// ([`Payload2::ensure_range`]), so a package-wide check never pays for a
    /// temp image and a serving process writes only its own rank's view. A
    /// failure anywhere above leaves the published synthetic file empty.
    pub fn authenticate(&self, publisher_public_key: &[u8; 32]) -> Result<usize> {
        let _guard = self
            .auth
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        self.check_publisher(publisher_public_key)?;
        self.check_not_poisoned()?;
        // A previous `authenticate` in this process already did the full pass.
        // A warm receipt is not enough here: an explicit audit re-derives.
        if matches!(self.verification_status(), VerificationStatus::Verified)
            && self.fully_verified.load(Ordering::Acquire)
        {
            return Ok(self.signed_body_count());
        }
        let verified = self.verify_full(publisher_public_key, None)?;
        self.authenticated.store(true, Ordering::Release);
        self.fully_verified.store(true, Ordering::Release);
        // The explicit audit also arms the on-fault stamp check for any later
        // read in the same process.
        if let Ok(spans) = self.stored_spans() {
            self.record_admission_stamps(&spans);
        }
        self.set_verification(VerificationStatus::Verified);
        Ok(verified)
    }

    /// Explicit install-time seal: run the complete streaming pass, then write
    /// a receipt marked `sealed` for every stored span.
    ///
    /// A first serving boot that sees this receipt skips the cold background
    /// pass. The seal is only written when the file stamps observed before and
    /// after the pass are identical, so a package replaced while the pass ran
    /// cannot acquire a receipt for bytes the pass did not prove.
    ///
    /// This is the entry point an installer (or flarepack after its own
    /// content-id check) calls once per package. It is not a signature: the
    /// receipt remains a private 0600 file bound to the package id, signer,
    /// content-id declaration, world and file stamps.
    pub fn authenticate_and_seal(
        &self,
        publisher_public_key: &[u8; 32],
        receipt_path: &Path,
    ) -> Result<usize> {
        let before = self.stored_spans()?;
        let bodies = self.authenticate(publisher_public_key)?;
        let after = self.stored_spans()?;
        if before != after {
            return Err(Error::Admission(
                "payload files changed while the installation seal was being computed; \
                 the seal was not written"
                    .to_string(),
            ));
        }
        self.write_receipts_with(receipt_path, &after, true)?;
        *self
            .receipt_status
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = ReceiptStatus::Sealed;
        Ok(bodies)
    }

    /// Admit this package for reads under one boot policy.
    ///
    /// `Fast` performs the signature and structural checks only, then either
    /// accepts a matching persistent receipt or runs the byte-level pass. With
    /// `options.defer` (the serving policy, [`AdmissionOptions::for_serve`]) a
    /// cold pass starts in the background; with `defer == false`
    /// ([`AdmissionOptions::readonly`]) it runs synchronously before this
    /// returns, because a one-shot command has no lifetime to defer it into.
    /// A v2.1 declaration with a verified table is the synchronous read-only
    /// proof instead; the full pass remains available through `Paranoid`.
    /// `Paranoid` runs [`Payload2::authenticate`] before this returns, which is
    /// today's behavior and the audit mode.
    ///
    /// A deferred byte-level pass never gates admission: a mismatch moves the
    /// package to [`VerificationStatus::Poisoned`], drops its receipt and makes
    /// every later read fail with [`Error::Admission`]. A synchronous pass
    /// (`defer == false`) gates admission and returns its error instead.
    pub fn admit(
        self: &Arc<Self>,
        publisher_public_key: &[u8; 32],
        options: AdmissionOptions,
    ) -> Result<AdmissionReport> {
        if options.mode == AdmissionMode::Paranoid {
            let before = self.full_pass_bytes();
            let bodies = self.authenticate(publisher_public_key)?;
            let receipts = ReceiptStatus::Disabled;
            *self
                .receipt_status
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()) = receipts.clone();
            return Ok(AdmissionReport {
                bodies,
                mode: AdmissionMode::Paranoid,
                receipts,
                deferred: false,
                verified: true,
                bytes_hashed: self.full_pass_bytes().saturating_sub(before),
            });
        }

        let _guard = self
            .admission
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        self.check_publisher(publisher_public_key)?;
        self.check_not_poisoned()?;
        let existing = self.verification_status();
        // A table-only `Declared` proof is enough for a one-shot read-only
        // command, but a serve boot's policy is the deferred full pass. Let
        // that later admission fall through and start its background pass
        // instead of inheriting the table status.
        let deferred_after_table =
            options.defer && matches!(existing, VerificationStatus::Declared);
        if !matches!(existing, VerificationStatus::NotAdmitted) && !deferred_after_table {
            let receipts = self
                .receipt_status
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone();
            return Ok(AdmissionReport {
                bodies: self.signed_body_count(),
                mode: AdmissionMode::Fast,
                receipts,
                deferred: false,
                verified: !matches!(existing, VerificationStatus::Deferred),
                bytes_hashed: 0,
            });
        }

        // Signature-gated admission: kilobytes of signed bodies and metadata.
        let bodies = self.verify_signatures(publisher_public_key)?;
        // The committed rank set is a package-shape fact, so it is checked
        // after every signature and parent commitment has named a malformed
        // body (precedence), but before schema/Engram validation, any stored
        // byte or the synthetic image. A duplicate, missing, reordered, extra
        // or wrong-world-size rank therefore fails closed with no partial
        // verdict.
        self.validate_rank_set()?;
        if let Some(content) = self.content.as_ref() {
            content.validate()?;
            if content.version == crate::content::VERSION {
                // v1 commits the selected deployment's rank 0 only. A
                // multi-rank declaration would overclaim the whole package.
                self.refuse_multi_rank()?;
            }
        }
        self.validate_authenticated()?;
        self.refuse_relocations()?;
        let mut sources = self.new_sources()?;
        // Headers, span tables, declared sizes and the files that back them.
        // This reads container headers and metadata only, never a weight byte.
        self.validate_stored_layout(&mut sources)?;
        self.validate_derivations_shape()?;
        let spans = self.stored_spans()?;
        self.record_admission_stamps(&spans);

        let (receipts, warm) = match options.receipts.as_deref() {
            Some(path) => self.check_receipts(path, &spans)?,
            None => (ReceiptStatus::Disabled, false),
        };
        *self
            .receipt_status
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = receipts.clone();
        if warm {
            self.authenticated.store(true, Ordering::Release);
            // A matching receipt is a complete stored-byte proof for this
            // boot: no background pass is started. An explicit `authenticate`
            // still re-derives because the status is `Cached`, not `Verified`.
            self.fully_verified.store(true, Ordering::Release);
            // A receipt is only written after a full pass compared the
            // recomputed content digest to the declaration, so a matching
            // receipt reports that comparison without re-hashing.
            let mut check = self
                .content_check
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if check.is_none() {
                *check = Some(crate::ContentVerification {
                    declared: self.content.clone(),
                    recomputed: self.content.as_ref().map(|content| content.digest),
                    verified: self.content.is_some(),
                });
            }
            drop(check);
            self.set_verification(VerificationStatus::Cached);
            return Ok(AdmissionReport {
                bodies,
                mode: AdmissionMode::Fast,
                receipts,
                deferred: false,
                verified: true,
                bytes_hashed: 0,
            });
        }

        if !options.defer {
            // A one-shot read-only command has no lifetime to defer into. A
            // v2.1 declaration with a verified signed slice table is the cheap
            // proof: compose the digest from the table and check every 4 KiB
            // witness, reading executable plaintext but no weight slice body.
            // Anything that does not verify falls through to the full pass,
            // except a v2.1 mismatch, which is refused here (fail closed).
            if !self.has_derivations {
                if let Some(declared) = self.content.as_ref() {
                    if declared.version == crate::content::VERSION_V21 {
                        let before = sources.io_stats().requested;
                        let digest = self.verify_declared_v21(&mut sources, declared, true)?;
                        let read = sources.io_stats().requested.saturating_sub(before);
                        *self
                            .content_check
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner()) =
                            Some(crate::ContentVerification {
                                declared: Some(declared.clone()),
                                recomputed: Some(digest),
                                verified: true,
                            });
                        self.authenticated.store(true, Ordering::Release);
                        // A table + witness proof is not the full streaming
                        // pass; `fully_verified` stays false and an explicit
                        // `authenticate` still re-derives every byte.
                        self.set_verification(VerificationStatus::Declared);
                        return Ok(AdmissionReport {
                            bodies,
                            mode: AdmissionMode::Fast,
                            receipts,
                            deferred: false,
                            verified: true,
                            bytes_hashed: read,
                        });
                    }
                }
            }
            // A one-shot read-only command has no lifetime to defer into: run
            // the complete streaming pass now. When a cache is configured,
            // record the proof so the next read-only verb (or a serving boot)
            // reads no stored byte. The receipt is only written when the file
            // stamps are identical before and after the pass: a package
            // replaced underneath it must not acquire a receipt for bytes this
            // pass did not prove.
            let before = self.full_pass_bytes();
            let bodies = self.authenticate(publisher_public_key)?;
            let receipts = match options.receipts.as_deref() {
                Some(cache) => {
                    let after = match self.stored_spans() {
                        Ok(after) => after,
                        Err(error) => {
                            self.poison(format!(
                                "could not re-check payload file stamps after the full pass: \
                                 {error}"
                            ));
                            return Err(error);
                        }
                    };
                    if after != spans {
                        let _ = self.invalidate_receipts(cache);
                        self.poison(
                            "payload files changed while the full pass was running; the proof \
                             is stale"
                                .to_string(),
                        );
                        return Err(Error::Admission(
                            "payload files changed while the full pass was running; the proof \
                             is stale"
                                .to_string(),
                        ));
                    }
                    // A cache write failure costs the next reader a cold pass;
                    // it must not turn a verified package into a refusal.
                    match self.write_receipts(cache, &after) {
                        Ok(()) => {
                            let invalidated = match &receipts {
                                ReceiptStatus::Invalid(reason) => Some(reason.clone()),
                                _ => None,
                            };
                            let written = ReceiptStatus::Written { invalidated };
                            *self
                                .receipt_status
                                .lock()
                                .unwrap_or_else(|poisoned| poisoned.into_inner()) = written.clone();
                            written
                        }
                        Err(_) => receipts,
                    }
                }
                None => receipts,
            };
            return Ok(AdmissionReport {
                bodies,
                mode: AdmissionMode::Fast,
                receipts,
                deferred: false,
                verified: true,
                bytes_hashed: self.full_pass_bytes().saturating_sub(before),
            });
        }

        self.authenticated.store(true, Ordering::Release);
        self.set_verification(VerificationStatus::Deferred);
        let worker = Arc::clone(self);
        let key = *publisher_public_key;
        let cache = options.receipts.clone();
        let admission_spans = spans;
        let handle = match std::thread::Builder::new()
            .name("ember-payload2-verify".into())
            .spawn(move || worker.verify_in_background(key, cache, admission_spans))
        {
            Ok(handle) => handle,
            Err(error) => {
                self.authenticated.store(false, Ordering::Release);
                self.set_verification(VerificationStatus::NotAdmitted);
                return Err(Error::Admission(format!(
                    "could not start the deferred payload-2 verification thread: {error}"
                )));
            }
        };
        *self
            .deferred
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(handle);
        Ok(AdmissionReport {
            bodies,
            mode: AdmissionMode::Fast,
            receipts,
            deferred: true,
            verified: false,
            bytes_hashed: 0,
        })
    }

    /// Hold the deferred byte pass off while a boot or a request owns the I/O
    /// path. Dropping the guard lets it resume at its configured rate.
    pub fn foreground_hold(&self) -> ForegroundHold {
        self.pacing.hold()
    }

    /// The state of the byte-level proof behind this package.
    pub fn verification_status(&self) -> VerificationStatus {
        self.verification
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// True when the full streaming pass completed (or a matching warm receipt
    /// proved an earlier one).
    pub fn is_fully_verified(&self) -> bool {
        self.fully_verified.load(Ordering::Acquire)
    }

    pub fn is_poisoned(&self) -> bool {
        self.poisoned.load(Ordering::Acquire)
    }

    /// Stored bytes requested by the last complete streaming pass that reached
    /// the content check. Zero until such a pass runs for this package.
    pub fn full_pass_bytes(&self) -> u64 {
        self.full_pass_bytes.load(Ordering::Acquire)
    }

    /// The receipt outcome of the last admission. A read-only command reports
    /// an invalidated receipt even when the full pass it triggered then fails,
    /// so the operator still sees that the receipt was ignored, never trusted.
    pub fn receipt_status(&self) -> ReceiptStatus {
        self.receipt_status
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    pub fn poison_error(&self) -> Option<String> {
        if !self.poisoned.load(Ordering::Acquire) {
            return None;
        }
        match self.verification_status() {
            VerificationStatus::Poisoned { error } => Some(error),
            _ => None,
        }
    }

    /// Wait until the deferred pass (if any) settles. Returns the status now.
    ///
    /// A boot that wants first-token promptly must not call this; it is for
    /// evidence, diagnosis and tests.
    pub fn wait_for_verification(&self, timeout: Duration) -> VerificationStatus {
        let mut status = self
            .verification
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let deadline = std::time::Instant::now().checked_add(timeout);
        // `Condvar::wait_timeout` may wake spuriously and a timeout is not a
        // verdict. Keep waiting while the pass is still deferred and the
        // caller's deadline has not passed.
        loop {
            if !matches!(*status, VerificationStatus::Deferred) {
                break;
            }
            let Some(deadline) = deadline else {
                break;
            };
            let now = std::time::Instant::now();
            if now >= deadline {
                break;
            }
            let (next, _) = self
                .verification_ready
                .wait_timeout(status, deadline - now)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            status = next;
        }
        status.clone()
    }

    pub(super) fn check_publisher(&self, publisher_public_key: &[u8; 32]) -> Result<()> {
        let fingerprint = sha256(publisher_public_key);
        if fingerprint != self.signer {
            return Err(Error::Crypto(format!(
                "publisher key fingerprint {} does not sign this package (signer {})",
                hex::encode(fingerprint),
                hex::encode(self.signer)
            )));
        }
        Ok(())
    }

    pub(super) fn check_not_poisoned(&self) -> Result<()> {
        if !self.poisoned.load(Ordering::Acquire) {
            return Ok(());
        }
        if let VerificationStatus::Poisoned { error } = self.verification_status() {
            return Err(Error::Admission(format!(
                "payload-2 package is poisoned by a failed byte-level verification: {error}"
            )));
        }
        Ok(())
    }

    /// Whether a warm or sealed receipt already proved every stored payload
    /// descriptor for this boot (`VerificationStatus::Cached`). Foreground
    /// resource reads still check the file stamp, every signed compressed
    /// chunk digest, the single zstd frame, and the declared decoded length,
    /// without synchronously re-hashing the enclosing multi-GiB packed
    /// payload. Explicit audits (`authenticate`, `--paranoid`) ignore this
    /// and re-hash every stored byte.
    pub(super) fn trusts_receipt_whole_payload(&self) -> bool {
        self.receipt_cached.load(Ordering::Acquire)
    }

    pub(super) fn set_verification(&self, status: VerificationStatus) {
        let is_poisoned = status.is_poisoned();
        let is_cached = matches!(status, VerificationStatus::Cached);
        let mut guard = self
            .verification
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = status;
        self.poisoned.store(is_poisoned, Ordering::Release);
        self.receipt_cached.store(is_cached, Ordering::Release);
        drop(guard);
        self.verification_ready.notify_all();
    }

    /// Today's full streaming pass, without the admission fence or state
    /// transitions. Callers hold `auth` and decide how a failure is recorded.
    pub(super) fn verify_full(
        &self,
        publisher_public_key: &[u8; 32],
        pacing: Option<Arc<VerifyPacing>>,
    ) -> Result<usize> {
        let verified = self.verify_signatures(publisher_public_key)?;
        self.validate_rank_set()?;
        if let Some(content) = self.content.as_ref() {
            content.validate()?;
            if content.version == crate::content::VERSION {
                self.refuse_multi_rank()?;
            }
        }
        self.validate_authenticated()?;
        let mut sources = match pacing {
            Some(pacing) => Sources::new_background(
                &self.primary,
                Arc::clone(&self.primary_layout),
                pacing,
                Arc::clone(&self.payload_digests),
                Arc::clone(&self.location_index),
            )?,
            None => self.new_sources()?,
        };
        self.verify_derivations(&mut sources)?;
        self.verify_stored_payloads(&mut sources)?;
        self.refuse_relocations()?;
        // Content identity is the last check. It hashes the authenticated
        // plaintext (graph/cubin resources, storage slices, frontend assets)
        // and the signed plan/capacities by the same streaming reads; a
        // mismatch or malformed declaration leaves the package
        // unauthenticated and the synthetic image empty.
        let content = self.verify_declared_content(&mut sources)?;
        // Record the stored-byte volume this complete pass actually requested,
        // so an admission report can state what it hashed. Only a pass that
        // reached the content check counts.
        self.full_pass_bytes
            .store(sources.io_stats().requested, Ordering::Release);
        *self
            .content_check
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(content);
        Ok(verified)
    }

    pub(super) fn verify_in_background(
        self: Arc<Self>,
        key: [u8; 32],
        cache: Option<PathBuf>,
        admission_spans: Vec<SpanRef>,
    ) {
        VerifyPacing::idle_priority();
        let _guard = self
            .auth
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // An explicit `authenticate` may have completed while this thread was
        // waiting for the byte-pass lock. Do not hash the package twice.
        if self.fully_verified.load(Ordering::Acquire) {
            self.set_verification(VerificationStatus::Verified);
            return;
        }
        if self.is_poisoned() {
            return;
        }
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.verify_full(&key, Some(Arc::clone(&self.pacing)))
        }));
        match outcome {
            Ok(Ok(_)) => {
                // The pass read through handles opened during the pass. If a
                // file was replaced while it ran, the pass may have hashed the
                // old inode while a warm receipt would record the new file's
                // stamp. Require the stamps to be identical to the ones taken
                // at admission; a receipt may only record bytes this pass
                // actually proved.
                let current = match self.stored_spans() {
                    Ok(spans) => spans,
                    Err(error) => {
                        if let Some(path) = cache.as_deref() {
                            let _ = self.invalidate_receipts(path);
                        }
                        self.poison(format!(
                            "could not re-check payload file stamps after verification: {error}"
                        ));
                        return;
                    }
                };
                if current != admission_spans {
                    if let Some(path) = cache.as_deref() {
                        let _ = self.invalidate_receipts(path);
                    }
                    self.poison(
                        "payload files changed while byte verification was running; the proof \
                         is stale"
                            .to_string(),
                    );
                    return;
                }
                if let Some(path) = cache {
                    // A cache write failure must not turn a verified package
                    // into a refusal; it only costs the next boot a cold
                    // background pass. Write before the status flips so
                    // `wait_for_verification` never returns ahead of a warm
                    // receipt.
                    let _ = self.write_receipts(&path, &current);
                }
                self.fully_verified.store(true, Ordering::Release);
                self.set_verification(VerificationStatus::Verified);
            }
            Ok(Err(error)) => {
                let message = error.to_string();
                if let Some(path) = cache.as_deref() {
                    let _ = self.invalidate_receipts(path);
                }
                self.poison(message);
            }
            Err(_) => {
                if let Some(path) = cache.as_deref() {
                    let _ = self.invalidate_receipts(path);
                }
                self.poison(
                    "deferred payload-2 verification panicked; the package is not proven"
                        .to_string(),
                );
            }
        }
    }

    pub(super) fn poison(&self, error: String) {
        self.authenticated.store(false, Ordering::Release);
        self.fully_verified.store(false, Ordering::Release);
        // A poisoned package has no valid content verdict, even if the byte
        // pass reached `verify_declared_content` before a stamp mismatch.
        *self
            .content_check
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = None;
        self.set_verification(VerificationStatus::Poisoned { error });
    }

    /// Fail if a caller tries to read the synthetic image before this package
    /// was admitted, or after deferred verification poisoned it.
    pub fn require_authenticated(&self) -> Result<()> {
        self.check_not_poisoned()?;
        if self.is_authenticated() {
            Ok(())
        } else {
            Err(Error::Crypto(
                "payload-format-2 package has not been authenticated; refusing to read its \
                 synthetic payload"
                    .into(),
            ))
        }
    }

    /// Validate every stored span's *shape* without hashing a payload byte:
    /// the signed descriptor exists with a non-zero size, its location names
    /// an existing container/tensor, and the file on disk is long enough for
    /// the declared extent. This is the structural half of admission; the
    /// digest half is deferred or paranoid.
    pub(super) fn validate_stored_layout(&self, sources: &mut Sources) -> Result<()> {
        fn check_slice<'a>(
            pkg: &'a Payload2,
            checked: &mut FastMap<(StepScope, &'a [u8]), u64>,
            last: &mut Option<(StepScope, &'a [u8], u64)>,
            sources: &mut Sources,
            scope: StepScope,
            slice: &'a PayloadSlice,
            package_descriptors: bool,
        ) -> Result<()> {
            let id = slice.payload_id.as_slice();
            if let Some((ls, lid, lsize)) = *last {
                if ls == scope && lid == id {
                    return Sources::check_slice_against_checked_descriptor(slice, lsize);
                }
            }
            let key = (scope, id);
            if let Some(&described_size) = checked.get(&key) {
                *last = Some((scope, id, described_size));
                return Sources::check_slice_against_checked_descriptor(slice, described_size);
            }
            let descriptors = if package_descriptors {
                &pkg.descriptors
            } else {
                pkg.descriptors_for_scope(scope)?
            };
            let described_size =
                sources.check_descriptor_layout(&slice.payload_id, descriptors, &pkg.locations)?;
            sources.check_slice_layout(slice, descriptors, &pkg.locations)?;
            checked.insert(key, described_size);
            *last = Some((scope, id, described_size));
            Ok(())
        }
        let derived: Option<FastSet<&[u8]>> = self.derivations.as_ref().map(|set| {
            let mut s = fast_set_with_capacity(set.derivations.len());
            for d in &set.derivations {
                s.insert(d.target.as_slice());
            }
            s
        });
        let mut checked: FastMap<(StepScope, &[u8]), u64> = fast_map_with_capacity(32);
        let mut last_checked: Option<(StepScope, &[u8], u64)> = None;
        let mut last_body: Option<(StepScope, &Rank)> = None;
        for step in &self.steps {
            match &step.op {
                MaterializeOp::Slice(source) => {
                    if derived
                        .as_ref()
                        .is_some_and(|set| set.contains(source.slice.payload_id.as_slice()))
                    {
                        // A derivation target is not a stored span; its
                        // structural check is the derivation set's.
                        continue;
                    }
                    check_slice(
                        self,
                        &mut checked,
                        &mut last_checked,
                        sources,
                        step.scope,
                        &source.slice,
                        false,
                    )?;
                }
                MaterializeOp::Resource(index) => {
                    let body = match last_body {
                        Some((ls, b)) if ls == step.scope => b,
                        _ => {
                            let b = self.body_for_scope(step.scope)?;
                            last_body = Some((step.scope, b));
                            b
                        }
                    };
                    let resource = body.resources.get(*index).ok_or_else(|| {
                        Error::Manifest("resource plan index is out of range".into())
                    })?;
                    sources.resource_bounds(resource)?;
                    check_slice(
                        self,
                        &mut checked,
                        &mut last_checked,
                        sources,
                        step.scope,
                        &resource.stored,
                        false,
                    )?;
                }
                MaterializeOp::Asset(_) => {}
            }
        }
        for plan in &self.asset_plans {
            check_slice(
                self,
                &mut checked,
                &mut last_checked,
                sources,
                StepScope::Package,
                &plan.source.slice,
                true,
            )?;
        }
        Ok(())
    }

    /// Refuse the package's derivations by name after checking their signed
    /// shape. `flare.derivations` outputs are not installed by this build, so
    /// this is a refusal in both admission modes; it deliberately does not
    /// hash any source or target. Full authentication keeps its existing
    /// verifying message for explicit audits.
    pub(super) fn validate_derivations_shape(&self) -> Result<()> {
        let Some(set) = &self.derivations else {
            return Ok(());
        };
        if set.version != 1 {
            return Err(Error::Manifest(format!(
                "payload-derivations: unsupported derivation set version {}",
                set.version
            )));
        }
        if set.derivations.len() > 1 << 16 {
            return Err(Error::Manifest(
                "payload-derivations: derivation set exceeds its entry limit".into(),
            ));
        }
        let mut targets = BTreeSet::new();
        for derivation in &set.derivations {
            if derivation.target.len() != 32 {
                return Err(Error::Manifest(
                    "payload-derivations: target identity must be 32 bytes".into(),
                ));
            }
            if !targets.insert(derivation.target.clone()) {
                return Err(Error::Manifest(
                    "payload-derivations: duplicate derivation target".into(),
                ));
            }
            let length = *self.descriptors.get(&derivation.target).ok_or_else(|| {
                Error::Manifest(format!(
                    "payload-derivations: target {} is not a signed payload descriptor",
                    hex::encode(&derivation.target)
                ))
            })?;
            if length == 0 {
                return Err(Error::Manifest(
                    "payload-derivations: target descriptor has zero length".into(),
                ));
            }
            if length > MAX_RESOURCE_IN_MEMORY {
                return Err(Error::Manifest(format!(
                    "payload-derivations: target {} declares {length} B; this build verifies \
                     derived outputs in memory and is limited to {MAX_RESOURCE_IN_MEMORY} B",
                    hex::encode(&derivation.target)
                )));
            }
        }
        Err(Error::Unsupported {
            feature: "payload-derivations",
            detail: format!(
                "the package ships {} signed derivation(s); this build validates their shape \
                 but does not install derived payloads",
                set.derivations.len()
            ),
        })
    }

    /// Every stored span a full verification hashes, with the file identity a
    /// receipt records. The key is the signed descriptor content id; the
    /// receipt package key adds the signed package id and signer.
    pub(super) fn stored_spans(&self) -> Result<Vec<SpanRef>> {
        #[allow(clippy::too_many_arguments)]
        fn add_span<'a>(
            pkg: &'a Payload2,
            spans: &mut BTreeMap<[u8; 32], SpanRef>,
            file_stamps: &mut FastMap<&'a str, FileStamp>,
            seen_scope_id: &mut FastSet<(StepScope, &'a [u8])>,
            last_scope_id: &mut Option<(StepScope, &'a [u8])>,
            scope: StepScope,
            id: &'a [u8],
            package_descriptors: bool,
        ) -> Result<()> {
            let scope_key = (scope, id);
            if *last_scope_id == Some(scope_key) {
                return Ok(());
            }
            if seen_scope_id.contains(&scope_key) {
                *last_scope_id = Some(scope_key);
                return Ok(());
            }
            let descriptors = if package_descriptors {
                &pkg.descriptors
            } else {
                pkg.descriptors_for_scope(scope)?
            };
            let size = *descriptors.get(id).ok_or_else(|| {
                Error::Manifest(format!(
                    "payload slice names {} which no descriptor describes",
                    hex::encode(id)
                ))
            })?;
            let id_array: [u8; 32] = id.try_into().map_err(|_| {
                Error::Manifest(format!(
                    "payload content id {} is not 32 bytes",
                    hex::encode(id)
                ))
            })?;
            if let Some(existing) = spans.get(&id_array) {
                if existing.size != size {
                    return Err(Error::Manifest(format!(
                        "payload {} is described with two sizes ({}, {size})",
                        hex::encode(id),
                        existing.size
                    )));
                }
                seen_scope_id.insert(scope_key);
                *last_scope_id = Some(scope_key);
                return Ok(());
            }
            let location = pkg.find_location(id).ok_or_else(|| {
                Error::Manifest(format!("payload {} has no location", hex::encode(id)))
            })?;
            let stamp = if let Some(cached) = file_stamps.get(location.file.as_str()) {
                cached.clone()
            } else {
                let path = pkg.source_path(&location.file)?;
                let stamp = FileStamp::of(&path)?;
                file_stamps.insert(location.file.as_str(), stamp.clone());
                stamp
            };
            spans.insert(
                id_array,
                SpanRef {
                    id: id_array,
                    size,
                    file: location.file.clone(),
                    tensor: location.tensor.clone(),
                    stamp,
                },
            );
            seen_scope_id.insert(scope_key);
            *last_scope_id = Some(scope_key);
            Ok(())
        }
        let derived: Option<FastSet<&[u8]>> = self.derivations.as_ref().map(|set| {
            let mut s = fast_set_with_capacity(set.derivations.len());
            for d in &set.derivations {
                s.insert(d.target.as_slice());
            }
            s
        });
        let mut spans: BTreeMap<[u8; 32], SpanRef> = BTreeMap::new();
        let mut file_stamps: FastMap<&str, FileStamp> = fast_map_with_capacity(8);
        let mut seen_scope_id: FastSet<(StepScope, &[u8])> = fast_set_with_capacity(32);
        let mut last_scope_id: Option<(StepScope, &[u8])> = None;
        let mut last_body: Option<(StepScope, &Rank)> = None;
        for step in &self.steps {
            match &step.op {
                MaterializeOp::Slice(source) => {
                    let id = source.slice.payload_id.as_slice();
                    if derived.as_ref().is_none_or(|set| !set.contains(id)) {
                        add_span(
                            self,
                            &mut spans,
                            &mut file_stamps,
                            &mut seen_scope_id,
                            &mut last_scope_id,
                            step.scope,
                            id,
                            false,
                        )?;
                    }
                }
                MaterializeOp::Resource(index) => {
                    let body = match last_body {
                        Some((ls, b)) if ls == step.scope => b,
                        _ => {
                            let b = self.body_for_scope(step.scope)?;
                            last_body = Some((step.scope, b));
                            b
                        }
                    };
                    let resource = body.resources.get(*index).ok_or_else(|| {
                        Error::Manifest("resource plan index is out of range".into())
                    })?;
                    add_span(
                        self,
                        &mut spans,
                        &mut file_stamps,
                        &mut seen_scope_id,
                        &mut last_scope_id,
                        step.scope,
                        &resource.stored.payload_id,
                        false,
                    )?;
                }
                MaterializeOp::Asset(_) => {}
            }
        }
        for plan in &self.asset_plans {
            add_span(
                self,
                &mut spans,
                &mut file_stamps,
                &mut seen_scope_id,
                &mut last_scope_id,
                StepScope::Package,
                &plan.source.slice.payload_id,
                true,
            )?;
        }
        Ok(spans.into_values().collect())
    }

    pub(super) fn record_admission_stamps(&self, spans: &[SpanRef]) {
        let mut stamps = BTreeMap::new();
        for span in spans {
            stamps
                .entry(span.file.clone())
                .or_insert_with(|| span.stamp.clone());
        }
        *self
            .admission_stamps
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = stamps;
    }

    /// The source file one planned step touches, without cloning its payload id.
    pub(super) fn file_for_step(&self, index: usize) -> Result<&str> {
        let step = &self.steps[index];
        let id: &[u8] = match &step.op {
            MaterializeOp::Slice(source) => &source.slice.payload_id,
            MaterializeOp::Resource(resource_index) => {
                let body = self.body_for_scope(step.scope)?;
                &body
                    .resources
                    .get(*resource_index)
                    .ok_or_else(|| Error::Manifest("resource plan index is out of range".into()))?
                    .stored
                    .payload_id
            }
            MaterializeOp::Asset(asset_index) => {
                &self
                    .asset_plans
                    .get(*asset_index)
                    .ok_or_else(|| Error::Manifest("asset plan index is out of range".into()))?
                    .source
                    .slice
                    .payload_id
            }
        };
        let location = self.find_location(id).ok_or_else(|| {
            Error::Manifest(format!("payload {} has no location", hex::encode(id)))
        })?;
        Ok(location.file.as_str())
    }

    /// On-fault verification: before serving a range, re-stat the files it
    /// reads. A size/mtime/ctime/inode change after admission poisons the
    /// world instead of serving bytes no proof covers.
    pub(super) fn check_read_stamps(&self, steps: &[usize]) -> Result<()> {
        match steps {
            [] => Ok(()),
            [single] => {
                let file = self.file_for_step(*single)?;
                self.check_file_stamp(file)
            }
            _ => {
                let mut files: BTreeSet<&str> = BTreeSet::new();
                for &index in steps {
                    files.insert(self.file_for_step(index)?);
                }
                for file in files {
                    self.check_file_stamp(file)?;
                }
                Ok(())
            }
        }
    }

    /// Re-stat one source file against its admission stamp. A file that
    /// changed after admission poisons the world: the stored bytes no longer
    /// match the proof that admitted them.
    pub(super) fn check_file_stamp(&self, file: &str) -> Result<()> {
        let admitted = {
            let expected = self
                .admission_stamps
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let Some(admitted) = expected.get(file) else {
                return Ok(());
            };
            admitted.clone()
        };
        let now = if file.is_empty() {
            FileStamp::of(&self.primary)?
        } else {
            let path = self.source_path(file)?;
            FileStamp::of(&path)?
        };
        if now != admitted {
            let reason = format!(
                "payload file {:?} changed after admission; the stored bytes no longer \
                 match the admitted stamp",
                if file.is_empty() { "<primary>" } else { file }
            );
            self.poison(reason.clone());
            return Err(Error::Admission(format!(
                "payload-2 package is poisoned: {reason}"
            )));
        }
        Ok(())
    }

    pub(super) fn source_path(&self, file: &str) -> Result<PathBuf> {
        if file.is_empty() {
            return Ok(self.primary.clone());
        }
        if file.starts_with('/') || file.split('/').any(|part| part == "..") {
            return Err(Error::Container(format!(
                "payload location {file:?} escapes the package directory"
            )));
        }
        let root = self
            .primary
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        Ok(root.join(file))
    }

    /// Check the persistent receipt cache against this package and its current
    /// files. A missing entry is cold; a mismatched or stale entry is removed
    /// and reported as invalid.
    pub(super) fn check_receipts(
        &self,
        path: &Path,
        spans: &[SpanRef],
    ) -> Result<(ReceiptStatus, bool)> {
        let mut book = read_receipt_book(path);
        let content_id = self
            .content
            .as_ref()
            .map(|content| hex::encode(content.digest));
        let content_version = self.content.as_ref().map(|content| content.version);
        let signer = hex::encode(self.signer);
        let key = receipt_package_key(&self.package_id, &self.signer);
        // The exact package is the primary key. A package re-signed or re-cut
        // with the same signed content identity and signer is byte-identical
        // content, so its receipt proves the same spans; the content id and
        // every file stamp below still have to match.
        let found = book
            .packages
            .get(&key)
            .cloned()
            .map(|receipt| (key.clone(), receipt))
            .or_else(|| {
                let declared = content_id.as_deref()?;
                book.packages
                    .iter()
                    .find(|(_, receipt)| {
                        receipt.signer == signer && receipt.content_id.as_deref() == Some(declared)
                    })
                    .map(|(key, receipt)| (key.clone(), receipt.clone()))
            });
        let Some((receipt_key, receipt)) = found else {
            return Ok((ReceiptStatus::Cold, false));
        };
        let mismatch = if receipt.signer != signer {
            Some("signer fingerprint changed".to_string())
        } else if receipt.content_id != content_id {
            Some("content-id declaration changed".to_string())
        } else if receipt.content_version != content_version {
            Some("content-id version changed".to_string())
        } else if receipt.world != self.world {
            Some(format!(
                "world size changed from {} to {}",
                receipt.world, self.world
            ))
        } else {
            spans.iter().find_map(|span| {
                let key = hex::encode(span.id);
                match receipt.spans.get(&key) {
                    None => Some(format!("span {key} has no receipt")),
                    Some(entry)
                        if entry.size != span.size
                            || entry.file != span.file
                            || entry.tensor != span.tensor =>
                    {
                        Some(format!("span {key} declaration changed"))
                    }
                    Some(entry) if entry.stamp != span.stamp.receipt_stamp() => Some(format!(
                        "span {key} file {} changed size, mtime or inode",
                        span.file
                    )),
                    Some(_) => None,
                }
            })
        };
        if let Some(reason) = mismatch {
            book.packages.remove(&receipt_key);
            let _ = write_receipt_book(path, &book);
            return Ok((ReceiptStatus::Invalid(reason), false));
        }
        if receipt.sealed {
            Ok((ReceiptStatus::Sealed, true))
        } else {
            Ok((ReceiptStatus::Warm, true))
        }
    }

    pub(super) fn write_receipts(&self, path: &Path, spans: &[SpanRef]) -> Result<()> {
        self.write_receipts_with(path, spans, false)
    }

    pub(super) fn write_receipts_with(
        &self,
        path: &Path,
        spans: &[SpanRef],
        sealed: bool,
    ) -> Result<()> {
        let mut book = read_receipt_book(path);
        let key = receipt_package_key(&self.package_id, &self.signer);
        let mut entries = BTreeMap::new();
        for span in spans {
            entries.insert(
                hex::encode(span.id),
                SpanReceipt {
                    size: span.size,
                    file: span.file.clone(),
                    tensor: span.tensor.clone(),
                    stamp: span.stamp.receipt_stamp(),
                },
            );
        }
        book.version = RECEIPT_VERSION;
        book.packages.insert(
            key,
            PackageReceipt {
                signer: hex::encode(self.signer),
                content_id: self
                    .content
                    .as_ref()
                    .map(|content| hex::encode(content.digest)),
                content_version: self.content.as_ref().map(|content| content.version),
                world: self.world,
                spans: entries,
                verified_at: now_secs(),
                sealed,
            },
        );
        write_receipt_book(path, &book)
    }

    pub(super) fn invalidate_receipts(&self, path: &Path) -> Result<()> {
        let mut book = read_receipt_book(path);
        let key = receipt_package_key(&self.package_id, &self.signer);
        if book.packages.remove(&key).is_some() {
            write_receipt_book(path, &book)?;
        }
        Ok(())
    }
}
