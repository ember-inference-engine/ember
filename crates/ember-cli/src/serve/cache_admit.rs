//! The prefix-cache admission glue: the `Serving` methods that admit, store,
//! extend and retire a resident prefix checkpoint, their page-list helpers and
//! the test-only historical page paths; moved out of `serve.rs` unchanged
//! (wave 1, the remainder of the cache glue).
use super::*;

/// Transient capacity deferral returned by [`Serving::prefix_admit_inner_checked`]
/// before any prefix reader pin, snapshot row, or refusal counter is mutated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::serve) enum PrefixAdmitDefer {
    NoRow,
    VramTierBusy,
}

impl From<PrefixNoRow> for PrefixAdmitDefer {
    fn from(PrefixNoRow: PrefixNoRow) -> Self {
        Self::NoRow
    }
}

/// How admission takes a selected parked image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HostRoute {
    /// Enqueue a per-lane paced ticket in the rank's FIFO upload queue; its
    /// slices ride later decode rounds and the all-Ready plan promotes it.
    Paced,
    /// Restore inside this admission call.
    Sync,
}

/// Route a selected parked image of `image_bytes` payload bytes. An image no
/// larger than one paced `quantum` restores synchronously whatever the queue
/// state: that copy is exactly what one paced slice moves on a decode round,
/// so it stays within the pacing budget and saves the joiner the Ready-vote
/// rounds. A larger image is restored synchronously when no peer decodes
/// (`!defer`), and queued as a per-lane paced ticket when peers decode
/// (`defer`), never dropped to a cold miss merely because another lane owns an
/// in-flight ticket. A zero quantum means no transfer engine: no image is
/// small.
fn host_restore_route(defer: bool, image_bytes: u64, quantum: usize) -> HostRoute {
    let small = quantum != 0 && image_bytes <= quantum as u64;
    if small || !defer {
        HostRoute::Sync
    } else {
        HostRoute::Paced
    }
}

/// Check that a pooled lane's staged list is exactly the ownership it is about
/// to exercise: the pinned entry's stored ids followed by the lane's own lease.
///
/// A hit composes `entry.pages ++ suffix lease`; a miss stages its whole lease.
/// Admission may rewrite a hit's `resume` to a miss, but that must never leave a
/// composed hit list behind: staging it would write the previous source's prefix
/// and hand `prefix_store` page ids that disagree with the lane's suffix-only
/// lease. This runs after every admission repair and before any prefetch.
pub(crate) fn verify_pooled_stage(
    page_tokens: usize,
    resume: &crate::contract_stage::Resume,
    entry_pages: &[i32],
    staged: &[i32],
    lease: &ember_core::PageLease,
) -> anyhow::Result<()> {
    let restored = resume.prefix_len / page_tokens.max(1);
    if entry_pages.len() != restored {
        anyhow::bail!(
            "a pooled lane advertises {restored} prefix page(s) but its source entry \
             holds {}; refusing to stage a stale page list",
            entry_pages.len()
        );
    }
    if staged.len() != entry_pages.len().saturating_add(lease.len()) {
        anyhow::bail!(
            "a pooled lane staged {} page(s), not its {} prefix page(s) plus {} lease page(s)",
            staged.len(),
            entry_pages.len(),
            lease.len()
        );
    }
    if staged[..entry_pages.len()] != *entry_pages {
        anyhow::bail!("a pooled lane staged prefix ids that are not its source entry's ids");
    }
    if !staged[entry_pages.len()..]
        .iter()
        .copied()
        .eq(lease.pages().iter().map(|page| *page as i32))
    {
        anyhow::bail!("a pooled lane staged suffix ids that are not its lease's ids");
    }
    Ok(())
}

/// Prepare borrowed prefix and suffix spans for the pool's single-lock scan.
///
/// The expected tag is captured at launch time (`DenseInflight::prefix_tags` /
/// `lease_tags`), not looked up here: that is what makes a re-lease after the
/// launch observable. A hit splits its staged list at the prefix page count;
/// the prefix half belongs to the pinned cache entry and the suffix half to the
/// lane's own lease. A miss has no prefix half. `row` is the launch row, which
/// is what a batch trace and the completion record call the row; the second
/// return value maps it to the lane's current position in `live` (a row whose
/// lane left `live` has no checks and a `None` entry).
#[cfg(test)]
pub(crate) fn collect_page_tag_checks<'a>(
    page_tokens: usize,
    inflight: &DenseInflight,
    live: &'a [Live],
) -> Result<(impl Iterator<Item = PageTagCheck> + 'a, Vec<Option<usize>>)> {
    let row_map = inflight.row_map();
    collect_page_tag_checks_with_map(page_tokens, inflight, &row_map, live)
}

/// Shared-map counterpart to [`collect_page_tag_checks`] reusing a hoisted
/// [`DenseRowMap`] across the dense drain without rebuilding or scanning linearly.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn collect_page_tag_checks_with_map<'a>(
    page_tokens: usize,
    inflight: &DenseInflight,
    row_map: &DenseRowMap,
    live: &'a [Live],
) -> Result<(impl Iterator<Item = PageTagCheck> + 'a, Vec<Option<usize>>)> {
    let mut spans = Vec::with_capacity(2 * inflight.slots.len());
    let mut row_to_live = vec![None; inflight.slots.len()];
    for (index, lane) in live.iter().enumerate() {
        let Some(row) = row_map.row_for(lane) else {
            continue;
        };
        let restored = lane.prefix_page_count(page_tokens);
        if restored > lane.pages.len() {
            anyhow::bail!(
                "a pooled lane advertises {restored} prefix page(s) but stages only {}; \
                 cannot tag-check the row",
                lane.pages.len()
            );
        }
        let prefix_tag = *inflight.prefix_tags.get(row).ok_or_else(|| {
            anyhow::anyhow!("inflight row {row} has no prefix tag (row/slots disagree)")
        })?;
        let lease_tag = *inflight.lease_tags.get(row).ok_or_else(|| {
            anyhow::anyhow!("inflight row {row} has no lease tag (row/slots disagree)")
        })?;
        let (prefix, suffix) = lane.pages.split_at(restored);
        spans.push((row, lane.slot, prefix, prefix_tag));
        spans.push((row, lane.slot, suffix, lease_tag));
        row_to_live[row] = Some(index);
    }
    let checks = spans.into_iter().flat_map(|(row, slot, pages, expected)| {
        pages.iter().map(move |&page| PageTagCheck {
            row,
            slot,
            page: page as u64,
            expected,
        })
    });
    Ok((checks, row_to_live))
}

/// Compose a request's staged page list from a hit's prefix ids and a fresh
/// suffix lease. Pure so the non-contiguous restore is testable without a
/// device or a `Serving`.
pub(crate) fn compose_pool_window(
    page_tokens: usize,
    resume: &crate::contract_stage::Resume,
    prefix_pages: &[i32],
    admission: KvPoolAdmission,
) -> anyhow::Result<(Vec<i32>, ember_core::PageLease)> {
    let restored = resume.prefix_len / page_tokens.max(1);
    if restored == 0 {
        return Ok((admission.ids, admission.lease));
    }
    if prefix_pages.len() != restored {
        anyhow::bail!(
            "a hit pins {} prefix page(s) but advertises {}; refusing to stage a short table",
            prefix_pages.len(),
            restored
        );
    }
    // `admission` holds only the suffix on a hit: the entry already owns the
    // prefix ids, so the pool never reserves a second copy.
    let mut pages = Vec::with_capacity(prefix_pages.len() + admission.ids.len());
    pages.extend_from_slice(prefix_pages);
    pages.extend_from_slice(&admission.ids);
    Ok((pages, admission.lease))
}

impl Serving {
    /// Compose a restore's page list from the pinned entry's ids and the
    /// suffix lease admission already took.
    ///
    /// A miss stages its whole lease unchanged. A hit puts the entry's stored
    /// prefix ids first (the entry owns them, not this request) and appends the
    /// suffix ids leased at admission: the pool never reserved a second copy of
    /// the prefix, so nothing is split or returned here. The composed list has
    /// exactly the request's page count, with arbitrary physical ids in token
    /// order.
    pub(super) fn compose_pool_pages(
        &self,
        resume: &crate::contract_stage::Resume,
        admission: KvPoolAdmission,
    ) -> anyhow::Result<(Vec<i32>, ember_core::PageLease)> {
        let prefix_pages = self
            .cached
            .iter()
            .find(|entry| entry.slot == resume.prefix_slot)
            .map_or(&[][..], |entry| entry.pages.as_slice());
        compose_pool_window(self.page_tokens, resume, prefix_pages, admission)
    }

    pub(super) fn snapshot_scratch_width(&self) -> Option<usize> {
        (!self.mtp_catalog.as_ref().is_some_and(|cat| cat.abi6())).then_some(self.max_batch)
    }

    pub(super) fn fresh_snapshot_slot(
        &mut self,
        lives: &[Live],
        lane: usize,
        ids: &[u32],
        budget: u32,
        page_base: i64,
    ) -> Result<i64, PrefixNoRow> {
        // ABI-6 dedicates the entire block below the snapshot ring to execution.
        // Unlike the dense/ABI-4 layout it did not reserve B scratch rows.
        // `alloc_slot_for` tries the physical GPU hot ring first and, when host-
        // backed virtual snapshot destinations are active, spills seamlessly to
        // a reserved virtual overflow row staged through the carved transfer row.
        if self.snapshot_scratch_width().is_none() {
            if let Some(row) = self.alloc_slot_for(lives, ids, budget, page_base) {
                return Ok(row);
            }
            // A cache-off, unsplit publisher has no snapshot launch. Row 0
            // denotes no destination and cannot release a sibling's row.
            return if !self.prefix_cache && self.prefill_split == 0 {
                Ok(0)
            } else {
                Err(PrefixNoRow)
            };
        }
        // `--snapshot-overflow`: a full hot tier moves its LRU movable exact
        // checkpoint out before the ring evicts or merges one.
        self.demote_for_room();
        let mut released = Vec::new();
        let mut victims = Vec::new();
        let pins = self.pinned_anchor_protected_slots();
        let (slot, removed) = self.snapshot_ring(&mut released, &mut victims).fresh_slot(
            lives,
            lane,
            ids,
            budget,
            page_base,
            pins.as_deref(),
        );
        if slot.is_some_and(|row| (self.slot_lo..=self.slot_hi).contains(&row)) {
            // One ring row handed out: the row account's allocation clock.
            self.ring_alloc_clock += 1;
        }
        self.note_reply_releases(&victims, "ring");
        self.note_reply_releases(&released, "ring");
        // Copy a reclaimed leaf Before its reserved row is reused. A merge-away
        // interior is in `released`, not here, and is not a standalone image.
        self.park_policy_victims(&mut victims);
        self.clear_released_entries_caused(victims, "ring");
        self.clear_released_entries_caused(released, "ring");
        if removed > 0 {
            self.prefix_hook.invalidated(removed as u64);
        }
        match slot {
            Some(row) => Ok(row),
            // `--snapshot-overflow` degrades instead of refusing: a hot tier
            // every lane reserved or pinned runs the turn on its scratch row,
            // as an alias conflict does, and stores no checkpoint for it.
            None => match self.overflow.as_mut() {
                Some(tier) => {
                    tier.scratch_admissions += 1;
                    Ok(scratch_snapshot_row(self.max_batch, lane))
                }
                None => Err(PrefixNoRow),
            },
        }
    }

    /// One real prefix decision for one real request (`docs/68` H1-H4, PX3).
    ///
    /// The policy decides first, from the route and the request facts. Only an
    /// eligible decision reaches the PX1 key comparison; a policy refusal or
    /// bypass, an incomplete package identity, an identity mismatch, an
    /// in-use source or a page-window mismatch all produce a fresh full prefill
    /// with a typed reason. A hit is pinned before its snapshot row is allocated
    /// so ring reclamation cannot take the source the restore will read.
    ///
    /// Every request that receives an admission gets exactly one PX2 ticket;
    /// no counter moves until the caller confirms a hit or a completed miss.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefix_admit(
        &mut self,
        route: PrefixRoute,
        lives: &[Live],
        lane: usize,
        ids: &[u32],
        budget: u32,
        streaming: bool,
        reasoning_expected: bool,
        images: &[ember_core::VisionInputs],
        audio: bool,
        ownership: PrefixOwnership,
        fresh_page_base: i64,
        allow_hit: bool,
    ) -> Result<PrefixAdmission, PrefixNoRow> {
        self.prefix_admit_with_cohort(
            route,
            lives,
            lane,
            ids,
            budget,
            streaming,
            reasoning_expected,
            images,
            audio,
            ownership,
            fresh_page_base,
            allow_hit,
            1,
        )
    }

    /// [`Self::prefix_admit`] with the prefill cohort this request is being
    /// admitted into. Within the mask limit a dense checkpoint cannot
    /// supply the speculative state, so leave it resident for another
    /// reader. Above the limit use the ordinary cache eligibility rules.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefix_admit_with_cohort(
        &mut self,
        route: PrefixRoute,
        lives: &[Live],
        lane: usize,
        ids: &[u32],
        budget: u32,
        streaming: bool,
        reasoning_expected: bool,
        images: &[ember_core::VisionInputs],
        audio: bool,
        ownership: PrefixOwnership,
        fresh_page_base: i64,
        allow_hit: bool,
        cohort: usize,
    ) -> Result<PrefixAdmission, PrefixNoRow> {
        self.prefix_admit_with_cohort_arm(
            route,
            lives,
            lane,
            ids,
            budget,
            streaming,
            reasoning_expected,
            images,
            audio,
            ownership,
            fresh_page_base,
            allow_hit,
            self.requires_spec_checkpoint(cohort, false, false),
        )
    }

    /// [`Self::prefix_admit`] with an optional request-level [`CacheSalt`].
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefix_admit_with_salt(
        &mut self,
        route: PrefixRoute,
        lives: &[Live],
        lane: usize,
        ids: &[u32],
        budget: u32,
        streaming: bool,
        reasoning_expected: bool,
        images: &[ember_core::VisionInputs],
        audio: bool,
        ownership: PrefixOwnership,
        fresh_page_base: i64,
        allow_hit: bool,
        cache_salt: Option<crate::prefix_cache::CacheSalt>,
    ) -> Result<PrefixAdmission, PrefixNoRow> {
        self.prefix_admit_with_cohort_arm_and_salt(
            route,
            lives,
            lane,
            ids,
            budget,
            streaming,
            reasoning_expected,
            images,
            audio,
            ownership,
            fresh_page_base,
            allow_hit,
            self.requires_spec_checkpoint(1, false, false),
            cache_salt,
        )
    }

    /// A request that will prefill dense ([`Self::prefills_dense`]) can reuse
    /// a dense checkpoint even inside the cohort mask: it will never need a
    /// speculative prefill's state block.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefix_admit_with_cohort_arm(
        &mut self,
        route: PrefixRoute,
        lives: &[Live],
        lane: usize,
        ids: &[u32],
        budget: u32,
        streaming: bool,
        reasoning_expected: bool,
        images: &[ember_core::VisionInputs],
        audio: bool,
        ownership: PrefixOwnership,
        fresh_page_base: i64,
        allow_hit: bool,
        requires_spec_checkpoint: bool,
    ) -> Result<PrefixAdmission, PrefixNoRow> {
        self.prefix_admit_with_cohort_arm_and_salt(
            route,
            lives,
            lane,
            ids,
            budget,
            streaming,
            reasoning_expected,
            images,
            audio,
            ownership,
            fresh_page_base,
            allow_hit,
            requires_spec_checkpoint,
            None,
        )
    }

    /// [`Self::prefix_admit_with_cohort_arm`] scoped to an optional request
    /// [`crate::prefix_cache::CacheSalt`].
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefix_admit_with_cohort_arm_and_salt(
        &mut self,
        route: PrefixRoute,
        lives: &[Live],
        lane: usize,
        ids: &[u32],
        budget: u32,
        streaming: bool,
        reasoning_expected: bool,
        images: &[ember_core::VisionInputs],
        audio: bool,
        ownership: PrefixOwnership,
        fresh_page_base: i64,
        allow_hit: bool,
        requires_spec_checkpoint: bool,
        cache_salt: Option<crate::prefix_cache::CacheSalt>,
    ) -> Result<PrefixAdmission, PrefixNoRow> {
        self.prefix_admit_with_cohort_arm_and_salt_vram_gate(
            route,
            lives,
            lane,
            ids,
            budget,
            streaming,
            reasoning_expected,
            images,
            audio,
            ownership,
            fresh_page_base,
            allow_hit,
            requires_spec_checkpoint,
            cache_salt,
            false,
        )
        .map_err(|_| PrefixNoRow)
    }

    /// Variant of [`Self::prefix_admit_with_cohort_arm_and_salt`] that enforces
    /// active-VRAM admission backpressure when `defer_on_vram_busy` is true.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefix_admit_with_cohort_arm_and_salt_vram_gate(
        &mut self,
        route: PrefixRoute,
        lives: &[Live],
        lane: usize,
        ids: &[u32],
        budget: u32,
        streaming: bool,
        reasoning_expected: bool,
        images: &[ember_core::VisionInputs],
        audio: bool,
        ownership: PrefixOwnership,
        fresh_page_base: i64,
        allow_hit: bool,
        requires_spec_checkpoint: bool,
        cache_salt: Option<crate::prefix_cache::CacheSalt>,
        defer_on_vram_busy: bool,
    ) -> Result<PrefixAdmission, PrefixAdmitDefer> {
        let owner = self.cache_events.begin_owner();
        let mut result = self.prefix_admit_inner_checked(
            route,
            lives,
            lane,
            ids,
            budget,
            streaming,
            reasoning_expected,
            images,
            audio,
            ownership,
            fresh_page_base,
            allow_hit,
            requires_spec_checkpoint,
            false,
            cache_salt,
            defer_on_vram_busy,
        );
        match result.as_mut() {
            Ok(admission) => admission.cache_owner = owner,
            Err(_) => self.cache_events.forget(owner),
        }
        self.cache_events.end_owner(owner);
        self.note_session_admission(ids, &result);
        result
    }

    /// A packed DSML reader always stages a speculative sidecar, even at C64
    /// or before the cost table has priced its arm. Speculative-only boots
    /// (`self.speculative_only()`) likewise always execute speculative prefills
    /// and decodes regardless of `cohort_mask_limit`. Reject incompatible dense
    /// cache entries *during lookup*, so the request can take a normal full
    /// prefill.
    pub(super) fn requires_spec_checkpoint(
        &self,
        cohort: usize,
        forced_dense: bool,
        packed_dsml: bool,
    ) -> bool {
        packed_dsml
            || (self.mtp
                && (self.speculative_only() || self.mtp_costs.mask_includes(cohort))
                && !forced_dense)
    }

    /// Whether this request's prefill must take the dense ladder for a routing
    /// reason admission and staging share: the catalog's captured speculative
    /// sampler cannot execute the request's sampling words, or the request asks
    /// for generation logprobs, whose rows only the dense launches write
    /// (`mtp_request_eligible`, `mtp_lane_eligible`).
    ///
    /// A request that prefills dense is not a sidecar reader under the cohort
    /// mask: the dense checkpoint it may restore is its own arm, not the `arm`
    /// miss a sidecar prefiller must take.
    pub(super) fn prefills_dense(
        &self,
        logprobs: bool,
        sampling: &ember_core::stage::Sampling,
    ) -> bool {
        logprobs || !self.mtp_sampling_supported(sampling)
    }

    /// The resident session-cache lookup admission runs for an eligible
    /// request. The live metadata key carries an empty token vector so admission
    /// borrows `ids` directly without copying 170k-340k token IDs per rank, and
    /// matches block chains directly over `self.cached` without rebuilding a
    /// temporary `SessionIndex` `BTreeMap`.
    pub(super) fn resident_prefix_lookup(
        &mut self,
        live_meta: &PackageIdentity,
        live_tokens: &[u32],
        chain: Option<std::sync::Arc<crate::session_cache::BlockChain>>,
        budget: u32,
        dense_reader: bool,
    ) -> PrefixLookup {
        // Any entry this boot stored is restorable by any reader of it, so a
        // lookup takes the boot's widest policy (`Serving::prefix_exact`).
        let exact = self.prefix_exact(true);
        if self.session_cache {
            self.metrics.session_index_builds += 1;
        }
        let Some(boot) = self.prefix_boot.as_ref() else {
            return PrefixLookup {
                index: None,
                reason: "identity",
            };
        };
        self.resident_chain_index.admitted_lookup_with_tokens_for(
            boot,
            &self.cached,
            live_meta,
            live_tokens,
            budget,
            self.page_tokens,
            dense_reader,
            exact,
            self.session_cache,
            chain,
        )
    }

    /// The single-request admission, with the request-level test switches
    /// (`--allow-test-requests`, `serve/test_requests.rs`).
    ///
    /// `test.bypasses_cache()` is PX3's `user_opt_out`: the policy decides
    /// before any key lookup, so the request reads no resident entry. The
    /// fresh ticket it receives is closed by the finalizer without a store
    /// (`publish_request_prefix`), so the request leaves no entry behind
    /// either.
    ///
    /// `dense_reader` keeps the cohort mask's ordinary term and clears it only
    /// for a request that will prefill the dense ladder: that request prefills
    /// ordinary execution bytes, so a dense-staged entry is its own arm, not
    /// the `arm` miss a sidecar prefiller must take. Both routing facts clear
    /// it ([`Self::prefills_dense`]): sampling the catalog's captured
    /// speculative sampler cannot execute, and a generation-logprob request
    /// whose rows only the dense launches write. A request that is neither
    /// keeps exactly the pre-existing mask result.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefix_admit_single(
        &mut self,
        route: PrefixRoute,
        ids: &[u32],
        budget: u32,
        streaming: bool,
        reasoning_expected: bool,
        images: &[ember_core::VisionInputs],
        audio: bool,
        logprobs: bool,
        packed_dsml: bool,
        ownership: PrefixOwnership,
        allow_hit: bool,
        test: TestControls,
        sampling: &ember_core::stage::Sampling,
    ) -> Result<PrefixAdmission, PrefixNoRow> {
        self.prefix_admit_single_with_salt(
            route,
            ids,
            budget,
            streaming,
            reasoning_expected,
            images,
            audio,
            logprobs,
            packed_dsml,
            ownership,
            allow_hit,
            test,
            sampling,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefix_admit_single_with_salt(
        &mut self,
        route: PrefixRoute,
        ids: &[u32],
        budget: u32,
        streaming: bool,
        reasoning_expected: bool,
        images: &[ember_core::VisionInputs],
        audio: bool,
        logprobs: bool,
        packed_dsml: bool,
        ownership: PrefixOwnership,
        allow_hit: bool,
        test: TestControls,
        sampling: &ember_core::stage::Sampling,
        cache_salt: Option<crate::prefix_cache::CacheSalt>,
    ) -> Result<PrefixAdmission, PrefixNoRow> {
        let forced_dense = test.forces_dense() || self.prefills_dense(logprobs, sampling);
        let owner = self.cache_events.begin_owner();
        let mut result = self.prefix_admit_inner(
            route,
            &[],
            0,
            ids,
            budget,
            streaming,
            reasoning_expected,
            images,
            audio,
            ownership,
            0,
            allow_hit,
            self.requires_spec_checkpoint(1, forced_dense, packed_dsml),
            test.bypasses_cache(),
            cache_salt,
        );
        match result.as_mut() {
            Ok(admission) => admission.cache_owner = owner,
            Err(_) => self.cache_events.forget(owner),
        }
        self.cache_events.end_owner(owner);
        self.note_session_admission(ids, &result);
        result
    }

    /// The session-cache admission counters every successful admission moves.
    fn note_session_admission<E>(&mut self, ids: &[u32], result: &Result<PrefixAdmission, E>) {
        if !self.session_cache {
            return;
        }
        // A deferred host return is not a confirmed hit yet: the all-ready
        // step plan may still demote it. Count the admission once, when the
        // post-plan resident re-admission resolves it, so a promoted return is
        // one hit and a refused one is one miss, never a double count.
        if result
            .as_ref()
            .is_ok_and(|admission| admission.resume.prefix_slot == HOST_RETURN_PENDING_SLOT)
        {
            return;
        }
        if let Ok(admission) = result {
            let hit = admission.resume.prefix_len;
            self.metrics.session_hit_tokens += hit as u64;
            self.metrics.session_miss_tokens += ids.len().saturating_sub(hit) as u64;
            self.metrics.session_suffix_tokens += ids.len().saturating_sub(hit) as u64;
            if hit > 0 {
                self.metrics.session_admission_hits += 1;
            } else {
                self.metrics.session_admission_misses += 1;
            }
        }
    }

    /// Ensure a fresh (miss/bypass) admission fits inside GDDR7 VRAM plus the
    /// active decode-growth reserve (`vmm_active_vram_reserve_pages`) before
    /// recording refusal/bypass metrics or reserving a snapshot row.
    ///
    /// Reclaims unpinned VRAM `peer_block_cache` and demotes cold idle VRAM
    /// prefixes into L2 Host-VMM first; defers with `VramTierBusy` only when
    /// active lanes saturate GDDR7 VRAM (`defer_on_vram_busy == !lives.is_empty()`).
    fn ensure_fresh_vram_for_join(
        &mut self,
        ids_len: usize,
        budget: u32,
        ownership: PrefixOwnership,
        defer_on_vram_busy: bool,
    ) -> Result<(), PrefixAdmitDefer> {
        if !defer_on_vram_busy {
            return Ok(());
        }
        let Some(pool) = self
            .kv_pool
            .as_ref()
            .filter(|p| p.has_host_vmm_tier())
            .cloned()
        else {
            return Ok(());
        };
        let want_pages = match ownership {
            PrefixOwnership::Batch { .. } => {
                pooled_admission_pages(self.page_tokens, ids_len, budget, 0, true)
            }
            PrefixOwnership::Single => page_count_for(self.page_tokens, ids_len, budget),
        };
        let mut stats = pool.tier_stats();
        let want_vram_free = self
            .vmm_active_vram_reserve_pages(stats)
            .saturating_add(want_pages);
        if stats.vram_free >= want_vram_free {
            return Ok(());
        }
        if !self.peer_block_cache.is_empty() {
            let need = want_vram_free.saturating_sub(stats.vram_free);
            if self
                .peer_block_cache
                .evict_unpinned_vram(need, stats.vram_capacity as u64)
                > 0
            {
                stats = pool.tier_stats();
                if stats.vram_free >= want_vram_free {
                    return Ok(());
                }
            }
        }
        if stats.host_vmm_free > 0 || stats.host_vmm_in_use > 0 {
            self.reclaim_vram_to_host_vmm_for_admission(want_vram_free);
        }
        if pool.tier_stats().vram_free < want_vram_free {
            return Err(PrefixAdmitDefer::VramTierBusy);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefix_admit_inner(
        &mut self,
        route: PrefixRoute,
        lives: &[Live],
        lane: usize,
        ids: &[u32],
        budget: u32,
        streaming: bool,
        reasoning_expected: bool,
        images: &[ember_core::VisionInputs],
        audio: bool,
        ownership: PrefixOwnership,
        fresh_page_base: i64,
        allow_hit: bool,
        dense_reader: bool,
        opt_out: bool,
        cache_salt: Option<crate::prefix_cache::CacheSalt>,
    ) -> Result<PrefixAdmission, PrefixNoRow> {
        self.prefix_admit_inner_checked(
            route,
            lives,
            lane,
            ids,
            budget,
            streaming,
            reasoning_expected,
            images,
            audio,
            ownership,
            fresh_page_base,
            allow_hit,
            dense_reader,
            opt_out,
            cache_salt,
            false,
        )
        .map_err(|_| PrefixNoRow)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefix_admit_inner_checked(
        &mut self,
        route: PrefixRoute,
        lives: &[Live],
        lane: usize,
        ids: &[u32],
        budget: u32,
        streaming: bool,
        reasoning_expected: bool,
        images: &[ember_core::VisionInputs],
        audio: bool,
        ownership: PrefixOwnership,
        fresh_page_base: i64,
        allow_hit: bool,
        dense_reader: bool,
        opt_out: bool,
        cache_salt: Option<crate::prefix_cache::CacheSalt>,
        defer_on_vram_busy: bool,
    ) -> Result<PrefixAdmission, PrefixAdmitDefer> {
        // Flare's row epoch belongs to the physical request slot, so a wave
        // admitting slots 0 and 1 stages generation 1 in both rows. Every
        // caller passes that slot: the continuous boundary and the replacement
        // path pass a freed slot, a wave's initial admission passes the next
        // dense position, a mid-wave refill also passes a freed slot (wave mode
        // removes a finished lane from `lives` without renumbering, then hands
        // `free_slot_for_lanes`'s lowest hole to `admit_one`), and a single
        // request passes 0 before it has a lane.
        //
        // `lives` is NOT slot-dense whenever it has a hole: a finished lane
        // leaves one in both admission modes, and indexing `lives` with that
        // slot names a different live lane whenever a hole sits below a
        // survivor. Drawing that survivor's counter gave the joiner an epoch
        // the freed slot's device `Generation[slot]` had already passed, so
        // admission could not advance the row and the sampling prefill
        // published nothing (docs/384). The lane's own physical slot is the
        // key.
        let request_slot = lane as i64;
        // Reuse off: today's inert path, no policy, no ticket, no prefix metric.
        if !self.prefix_cache {
            self.ensure_fresh_vram_for_join(ids.len(), budget, ownership, defer_on_vram_busy)?;
            let snapshot_slot =
                self.fresh_snapshot_slot(lives, lane, ids, budget, fresh_page_base)?;
            return Ok(fresh_prefix_admission(
                self.admission_epoch(request_slot),
                None,
                snapshot_slot,
                fresh_page_base,
                None,
            ));
        }
        let facts = prefix_request_facts(
            ids.len(),
            streaming,
            images.len(),
            audio,
            self.kv_pool.is_some(),
            self.page_tokens,
            self.context_limit_tokens(),
            budget,
            ownership,
            opt_out,
        );
        // An MTP boot can only restore a package that declares a restore
        // graph. Without one an entry could still exist (a dense lane wrote
        // it), and both the speculative and dense resume ladders would then
        // fail at their first rung. Bypass every hit instead; a fresh request
        // still runs its ordinary ladder.
        let decision = if self.mtp && !self.prefix_restore_graph_declared() {
            PolicyDecision::Bypass(policy::BypassReason::NoRestoreGraph)
        } else {
            prefix_decision(route, &facts, true)
        };
        if !decision.is_eligible() {
            self.ensure_fresh_vram_for_join(ids.len(), budget, ownership, defer_on_vram_busy)?;
            match decision {
                PolicyDecision::Eligible => {}
                PolicyDecision::Bypass(_) => self.prefix_hook.note_bypass(decision.code()),
                PolicyDecision::Refused(_) => self.prefix_hook.note_refusal(decision.code()),
            }
            let snapshot_slot =
                self.fresh_snapshot_slot(lives, lane, ids, budget, fresh_page_base)?;
            let ticket = self.prefix_hook.grant_fresh();
            return Ok(fresh_prefix_admission(
                self.admission_epoch(request_slot),
                Some(ticket),
                snapshot_slot,
                fresh_page_base,
                Some(PrefixDecisionView::from_policy(decision)),
            ));
        }
        // The wave/join admission plan owns the hit decision. A rank that
        // reported a hit its peers did not has already been outvoted; the miss
        // path here allocates its own window and runs the full ladder, which is
        // exactly the ladder a rank without the prefix runs.
        //
        // SIM4: a configured replay can make this rank's lookup return a miss
        // at one admission, overriding the hit the plan allowed.
        #[cfg(test)]
        let allow_hit = crate::serve::sim4::cache_lookup_allows_hit(allow_hit);
        if !allow_hit {
            self.ensure_fresh_vram_for_join(ids.len(), budget, ownership, defer_on_vram_busy)?;
            self.prefix_hook.note_refusal("plan");
            let snapshot_slot =
                self.fresh_snapshot_slot(lives, lane, ids, budget, fresh_page_base)?;
            let ticket = self.prefix_hook.grant_fresh();
            return Ok(fresh_prefix_admission(
                self.admission_epoch(request_slot),
                Some(ticket),
                snapshot_slot,
                fresh_page_base,
                Some(PrefixDecisionView {
                    decision: "miss",
                    reason: "plan",
                }),
            ));
        }

        // A live hit for an eligible request with complete identity and a whole,
        // page-covering cached span.
        let Some(boot) = self.prefix_boot.as_ref() else {
            self.ensure_fresh_vram_for_join(ids.len(), budget, ownership, defer_on_vram_busy)?;
            self.prefix_hook.note_refusal("identity");
            let snapshot_slot =
                self.fresh_snapshot_slot(lives, lane, ids, budget, fresh_page_base)?;
            let ticket = self.prefix_hook.grant_fresh();
            return Ok(fresh_prefix_admission(
                self.admission_epoch(request_slot),
                Some(ticket),
                snapshot_slot,
                fresh_page_base,
                Some(PrefixDecisionView {
                    decision: "miss",
                    reason: "identity",
                }),
            ));
        };
        let render = prefix_render(reasoning_expected, &self.render);
        // Resident and parked candidates must pass exactly the same key
        // and arm checks. Build the metadata key with an empty token vec
        // and borrow `ids` directly so admission never copies 170k-340k
        // prompt tokens per rank.
        let live = boot.key_with_salt(Vec::new(), render, cache_salt);
        let mode = boot.mode;
        let page_tokens = self.page_tokens.max(1);
        let live_domain = live.domain_digest();
        let reused = self
            .session_cache
            .then(|| {
                self.pending_resident_lookup.take().filter(|c| {
                    c.ring_key == (self.cached.ring_id(), self.cached.epoch())
                        && c.domain == live_domain
                        && c.page_tokens == page_tokens
                        && c.tokens_ptr == ids.as_ptr() as usize
                        && c.tokens_len == ids.len()
                        && c.dense_reader == dense_reader
                        && c.budget == budget
                })
            })
            .flatten();
        let (chain, mut lookup) = if let Some(cached) = reused {
            self.pending_local_chain = None;
            (Some(cached.chain), cached.lookup)
        } else {
            let precomputed_chain = self.pending_local_chain.take();
            let chain = self.session_cache.then(|| {
                precomputed_chain
                    .filter(|c| {
                        c.block_tokens() == page_tokens
                            && c.domain() == live_domain
                            && c.tokens() == ids.len()
                    })
                    .unwrap_or_else(|| {
                        crate::prompt_token_cache::PromptTokenCache::chain_for_mutex(
                            &self.prompt_tokens,
                            ids,
                            page_tokens,
                            live_domain,
                        )
                    })
            });
            let lookup =
                self.resident_prefix_lookup(&live, ids, chain.clone(), budget, dense_reader);
            (chain, lookup)
        };
        let floor = lookup.index.map_or(0, |i| self.cached[i].key.span());
        // A post-plan promotion re-admits the entry `host_restore_finish`
        // just published. Scanning the parked tier again could select a
        // different, older image and start a second restore while the
        // first entry is being pinned; the resident lookup above already
        // names the only hit this admission may consume.
        if let Some(live_chain) = chain
            .as_ref()
            .filter(|_| !self.suppress_host_candidate && floor < ids.len())
        {
            let exact = self.prefix_exact(true);
            let candidate = self.select_best_host_candidate(
                &live,
                ids,
                live_chain,
                floor,
                mode,
                dense_reader,
                exact,
            );
            if let Some((span, id, origin, arm)) = candidate {
                let route = host_restore_route(
                    self.host_restore_defer,
                    self.host_candidate_bytes(id).unwrap_or(u64::MAX),
                    self.host_restore_quantum(),
                );
                match route {
                    HostRoute::Paced => {
                        // A continuous join may not block the world on a
                        // multi-quantum synchronous copy. Enqueue a
                        // per-lane paced ticket; the scheduler feeds one
                        // bounded quantum per real decode round in FIFO
                        // order and the step plan's all-Ready vote
                        // authorises promotion. The lane's sentinel slot
                        // keeps every ordinary prefix path from naming a
                        // row that is not published yet.
                        if self.host_restore_begin(id, request_slot, lives) {
                            return Ok(PrefixAdmission {
                                resume: crate::contract_stage::Resume {
                                    prefix_len: span,
                                    prefix_slot: HOST_RETURN_PENDING_SLOT,
                                    snapshot_slot: HOST_RETURN_PENDING_SLOT,
                                    generation: self.admission_epoch(request_slot),
                                    page_base: fresh_page_base,
                                },
                                ticket: None,
                                view: Some(PrefixDecisionView::hit()),
                                checkpoint_arm: Some(arm),
                                host_origin: Some(origin),
                                cache_owner: 0,
                            });
                        }
                        // A refused preparation can still have retired idle
                        // entries trying to reserve pages. Its previous
                        // resident deque index is no longer safe to consume.
                        lookup = self.resident_prefix_lookup(
                            &live,
                            ids,
                            chain.clone(),
                            budget,
                            dense_reader,
                        );
                    }
                    HostRoute::Sync => {
                        // Non-join admissions (wave start, single request,
                        // C1) have no decoding peers to protect, and an
                        // image within one paced quantum costs a join no
                        // more than one paced slice. Either restores here,
                        // beside any pending paced tickets.
                        //
                        // Even a failed upload may have reclaimed idle
                        // entries. Never keep a deque index across the
                        // reservation. The host record is only offered when
                        // the world can vote on the same fenced origin; the
                        // second lookup sees the restored entry or leaves
                        // the miss it already had.
                        self.host_restore(id, lives);
                        lookup = self.resident_prefix_lookup(
                            &live,
                            ids,
                            chain.clone(),
                            budget,
                            dense_reader,
                        );
                    }
                }
            }
        }
        if let Some(reason) = self
            .prefix_boot
            .as_ref()
            .and_then(|boot| boot.unknown_reason())
        {
            self.ensure_fresh_vram_for_join(ids.len(), budget, ownership, defer_on_vram_busy)?;
            self.prefix_hook.note_refusal(reason);
            let snapshot_slot =
                self.fresh_snapshot_slot(lives, lane, ids, budget, fresh_page_base)?;
            let ticket = self.prefix_hook.grant_fresh();
            return Ok(fresh_prefix_admission(
                self.admission_epoch(request_slot),
                Some(ticket),
                snapshot_slot,
                fresh_page_base,
                Some(PrefixDecisionView::from_policy(decision)),
            ));
        }
        let mut miss_reason = lookup.reason;
        if let Some(index) = lookup.index {
            // The cached entry owns only its stored prefix pages. The
            // request's longer window is read from that source and its
            // suffix is owned independently: `lease_admission` validates
            // it against live lanes and the backing, and evicts only
            // entries whose stored bytes it actually overwrites.
            let source = &self.cached[index];
            let window = restore_destination(
                source,
                ids.len(),
                budget,
                self.page_tokens,
                self.backed_pages(),
                self.prefix_exact(true),
            );
            // The source's own snapshot state is what this restore
            // reads: no destination page may alias it. A pooled entry
            // has an id list rather than a range, and it intersects a
            // live lane only if both leases name the same id -- which
            // the pool cannot grant twice. Checked before pinning so a
            // rejected hit releases nothing.
            let source_pooled = source.pooled();
            let source_state_conflicts = window.is_none_or(|window| {
                if source_pooled {
                    // Dedicated snapshot rows have no KV alias, and the
                    // composed page list is the source's own ids plus a
                    // disjoint suffix.
                    false
                } else {
                    range_overlaps_alias(
                        window.page_base,
                        window.total_pages,
                        &source.snapshot_pages,
                    )
                }
            });
            // A pooled source is an exact id list, so the legacy
            // base/page window arithmetic does not apply. No other
            // lane can own a source id: the entry holds those ids
            // through its own lease, and every live lease is disjoint.
            // A hit's composed window starts with the ids of the entry
            // it restores (read-only); only its suffix lease is owned.
            // Comparing the source against the whole composed list made
            // a lane reading a shared head look like the head's owner,
            // so the next conversation with that head was refused as
            // `window_overlap` and prefilled it (the C4 misses).
            // Compare the owned suffix only; the id check remains as a
            // pool-alias defence. A legacy source still needs the whole
            // destination window checked against the wave (M3).
            let lane_conflicts = if source_pooled {
                let total_lane_pages: usize = lives
                    .iter()
                    .filter(|lane| !lane.pages.is_empty())
                    .map(|lane| live_owned_pages(lane, self.page_tokens).len())
                    .sum();
                if total_lane_pages == 0 || source.pages.is_empty() {
                    false
                } else if source.pages.len().saturating_mul(total_lane_pages) <= 256 {
                    lives.iter().any(|lane| {
                        !lane.pages.is_empty()
                            && source.owns_any(live_owned_pages(lane, self.page_tokens))
                    })
                } else {
                    let owned = PageIdSet::from_slice(&source.pages);
                    lives.iter().any(|lane| {
                        !lane.pages.is_empty()
                            && live_owned_pages(lane, self.page_tokens)
                                .iter()
                                .any(|&page| owned.contains(page))
                    })
                }
            } else {
                let live_windows: Vec<(i64, usize)> = lives
                    .iter()
                    .map(|lane| {
                        let pages = if lane.pages.is_empty() {
                            page_count_for(self.page_tokens, lane.ids.len(), lane.budget)
                        } else {
                            lane.pages.len()
                        };
                        (lane.resume.page_base, pages)
                    })
                    .collect();
                // A hit may be adjacent to a live lane, but it may not
                // share a page with one: the whole destination window
                // (restored prefix plus its new suffix) is a lease this
                // admission will stage. When that window conflicts,
                // take the miss path and let placement find a free
                // base; a valid request must not become
                // `503 page_lease_busy` merely because a cached entry
                // sits next to another lane's live range.
                window.is_some_and(|window| {
                    restore_window_overlaps_live(&window, &live_windows)
                        || live_windows.iter().any(|&(base, pages)| {
                            range_overlaps_alias(base, pages, &source.snapshot_pages)
                        })
                })
            };
            if let Some(window) = window {
                if source_state_conflicts {
                    miss_reason = "aliased_pages";
                } else if lane_conflicts {
                    // The source is not pinned; its destination window
                    // overlaps an already-admitted lane on a static
                    // boot, or a pooled lane's owned suffix names an id
                    // the source's lease already holds (a pool alias).
                    // Naming this `in_use` conflated it with the
                    // pinned-source refusal and made receipts
                    // unattributable.
                    miss_reason = "window_overlap";
                } else {
                    // Promote any `HostVmm`-demoted pages in this hit's
                    // chain back into GDDR7 VRAM before claiming `in_use`
                    // (preserving the urgent VRAM reserve plus this
                    // request's upcoming suffix pages). Batch lanes grow
                    // pages incrementally (`pooled_admission_pages`), so
                    // reserve the actual admission quantum rather than
                    // the full `max_tokens` decode ceiling. May evict
                    // cold idle L2 Host-VMM entries when Host-VMM is
                    // full, so refresh `index` from the returned position.
                    let suffix_pages = if source_pooled {
                        match ownership {
                            PrefixOwnership::Batch { .. } => pooled_admission_pages(
                                self.page_tokens,
                                ids.len(),
                                budget,
                                self.cached[index].pages.len(),
                                true,
                            ),
                            PrefixOwnership::Single => window
                                .total_pages
                                .saturating_sub(self.cached[index].pages.len()),
                        }
                    } else {
                        0
                    };
                    let mut index = if source_pooled {
                        self.promote_cached_chain_on_hit_gated(
                            index,
                            suffix_pages,
                            defer_on_vram_busy,
                        )
                    } else {
                        index
                    };
                    // Active-VRAM admission backpressure: Host-NUMA VMM
                    // is an L2 warm cache for idle sessions, never active
                    // prefill/decode overflow while other lanes are live.
                    // Defer cleanly BEFORE pinning `in_use` or recording
                    // hit/refusal counters if this hit still carries any
                    // `HostVmm` page or GDDR7 VRAM cannot cover its
                    // suffix plus the active decode-growth reserve.
                    if defer_on_vram_busy && source_pooled {
                        if let Some(pool) = self
                            .kv_pool
                            .as_ref()
                            .filter(|p| p.has_host_vmm_tier())
                            .cloned()
                        {
                            let mut stats = pool.tier_stats();
                            let vram_boundary = stats.vram_capacity as u64;
                            let total_capacity =
                                stats.vram_capacity.saturating_add(stats.host_vmm_capacity) as u64;
                            let still_has_host_vmm = self.cached[index].pages.iter().any(|&p| {
                                u64::try_from(p)
                                    .is_ok_and(|pid| pid >= vram_boundary && pid < total_capacity)
                            });
                            if still_has_host_vmm
                                || self.cached_chain_has_unsettled_vmm_promotion(index)
                            {
                                return Err(PrefixAdmitDefer::VramTierBusy);
                            }
                            let want_vram_free = self
                                .vmm_active_vram_reserve_pages(stats)
                                .saturating_add(suffix_pages);
                            if stats.vram_free < want_vram_free {
                                index = self.reclaim_vram_to_host_vmm_excluding_chain(
                                    index,
                                    want_vram_free,
                                );
                                stats = pool.tier_stats();
                                if stats.vram_free < want_vram_free {
                                    return Err(PrefixAdmitDefer::VramTierBusy);
                                }
                            }
                        }
                    }
                    // Promote and pin before allocating: `alloc_slot_for`
                    // may reclaim the row it returns, and it must never
                    // take this source.
                    let shared_read = self.cached[index].in_use;
                    let reuse_row = self.hit_reuses_entry_row(
                        &self.cached[index],
                        shared_read,
                        route,
                        ownership,
                    );
                    if shared_read {
                        self.metrics.session_shared_reads += 1;
                    }
                    self.prefix_seq += 1;
                    let hit_seq = self.prefix_seq;
                    let hit_now_ms = self.cache_now_ms();
                    let (
                        slot,
                        len,
                        checkpoint_arm,
                        host_origin,
                        was_reply,
                        entry_seq,
                        entry_page_base,
                    ) = self.cached.promote_hit_to_front(
                        index,
                        &mut self.resident_chain_index,
                        |entry| {
                            entry.claim_reader();
                            entry.mark_reused();
                            // The entry's own row is this request's destination:
                            // no second reader may attach until the finalizer
                            // commits the extension (or invalidates the entry).
                            entry.row_reuse_inflight = reuse_row;
                            entry.last_used = hit_seq;
                            entry.last_active_ms = hit_now_ms;
                            (
                                entry.slot,
                                entry.key.span(),
                                entry.arm,
                                entry.host_origin,
                                entry.is_reply(),
                                entry.seq,
                                entry
                                    .pages
                                    .first()
                                    .map_or(entry.page_base.max(0), |p| i64::from(*p)),
                            )
                        },
                    );
                    self.host_tier.record_prefix_hit(entry_seq);
                    let page_base = if source_pooled {
                        entry_page_base
                    } else {
                        window.page_base
                    };
                    // A continued reply leaf frees its exact parent's
                    // row before this turn takes its destination row.
                    if !reuse_row {
                        self.take_over_continued_reply(slot);
                    }
                    let destination = if reuse_row {
                        self.metrics.session_row_reuses += 1;
                        Some(slot)
                    } else {
                        self.alloc_slot_for(lives, ids, budget, page_base)
                    };
                    if let Some(snapshot_slot) = destination {
                        if was_reply {
                            self.reply_continue_gate.note_hit();
                        }
                        let ticket = self.prefix_hook.grant_hit();
                        return Ok(PrefixAdmission {
                            resume: crate::contract_stage::Resume {
                                prefix_len: len,
                                prefix_slot: slot,
                                snapshot_slot,
                                generation: self.admission_epoch(request_slot),
                                page_base,
                            },
                            ticket: Some(ticket),
                            view: Some(PrefixDecisionView::hit()),
                            checkpoint_arm: Some(checkpoint_arm),
                            host_origin,
                            cache_owner: 0,
                        });
                    }
                    // No alias row for the hit's destination: release the
                    // source and run the full prefill instead of a 503.
                    // This is main's `cache_hit` fallback, now with the
                    // ticket closed truthfully as a miss.
                    self.release_prefix(slot);
                    self.ensure_fresh_vram_for_join(
                        ids.len(),
                        budget,
                        ownership,
                        defer_on_vram_busy,
                    )?;
                    self.prefix_hook.note_refusal("snapshot_capacity");
                    let snapshot_slot =
                        self.fresh_snapshot_slot(lives, lane, ids, budget, fresh_page_base)?;
                    let ticket = self.prefix_hook.grant_fresh();
                    return Ok(fresh_prefix_admission(
                        self.admission_epoch(request_slot),
                        Some(ticket),
                        snapshot_slot,
                        fresh_page_base,
                        Some(PrefixDecisionView {
                            decision: "miss",
                            reason: "snapshot_capacity",
                        }),
                    ));
                }
            } else {
                miss_reason = "page_window";
            }
        }
        self.ensure_fresh_vram_for_join(ids.len(), budget, ownership, defer_on_vram_busy)?;
        self.prefix_hook.note_refusal(miss_reason);
        let snapshot_slot = self.fresh_snapshot_slot(lives, lane, ids, budget, fresh_page_base)?;
        let ticket = self.prefix_hook.grant_fresh();
        let view = PrefixDecisionView {
            decision: "miss",
            reason: miss_reason,
        };
        Ok(fresh_prefix_admission(
            self.admission_epoch(request_slot),
            Some(ticket),
            snapshot_slot,
            fresh_page_base,
            Some(view),
        ))
    }

    pub(super) fn snapshot_alias(&self, slot: i64) -> Option<std::ops::Range<u32>> {
        snapshot_alias_at(self.snapshot_row_lo, &self.snapshot_pages, slot)
    }

    /// Give a reuse hit a fresh destination row when this request's prefill arm
    /// is not the arm that staged the entry.
    ///
    /// A hit admitted on its entry's own row writes that row with its own split
    /// snapshot, so the arm that runs is the arm the row will hold. The other
    /// arm's write cannot commit (`extend_prefix_in_place` refuses `arm`), and
    /// an uncommitted reuse invalidates the entry — a resident checkpoint lost
    /// for no reason when a fresh row would have left it intact. So the row is
    /// only reused when the arms agree; otherwise the entry keeps its
    /// checkpoint, the request takes a fresh destination row, and the resumed
    /// row stays this request's restore source.
    ///
    /// The arm is a staging fact, not an admission fact: an `--mtp` boot picks a
    /// one-lane lane's arm in `mtp_speculation_arm` after `prefix_admit` ran
    /// (`ArmReason::DenseCheckpoint` already forces the reverse case, a dense
    /// checkpoint read dense). The prefill cohort can also cross the mask
    /// limit after admission; the row actually staged decides reuse.
    ///
    /// Returns whether the destination moved. `resume` and the lane's own
    /// `resume` must both carry the new row: the finalizer releases it and the
    /// reused-row invalidation keys on `prefix_slot == snapshot_slot`.
    pub(super) fn settle_hit_destination_row(
        &mut self,
        resume: &mut crate::contract_stage::Resume,
        entry_arm: Option<StateArm>,
        arm: StateArm,
        ids: &[u32],
        budget: u32,
    ) -> bool {
        if resume.prefix_len == 0
            || resume.snapshot_slot != resume.prefix_slot
            || entry_arm == Some(arm)
        {
            return false;
        }
        // Reuse requires a pooled boot, and `cache_state_rows_for` marks a
        // pooled boot's ring unaliased (`aliased = kv_pool_pages == 0`): the
        // rows alias no KV page. So the fresh row needs no live-lane window
        // check — `reserved_snapshots` already names every live lane's row and
        // `allocate_snapshot_slot_where_releasing` skips cached entry rows. On
        // no free row the reuse is kept: the request is served, and the
        // existing uncommitted-reuse rule invalidates the entry if the split
        // snapshot moved it.
        let page_base = resume.page_base;
        let Ok(slot) = self.fresh_snapshot_slot(&[], 0, ids, budget, page_base) else {
            return false;
        };
        let prefix_slot = resume.prefix_slot;
        self.cached.mutate_metadata_for_slot_matches(
            prefix_slot,
            &mut self.resident_chain_index,
            |entry| entry.row_reuse_inflight = false,
        );
        resume.snapshot_slot = slot;
        serve_err!(
            "[  warn  ] Prefix.  hit at row {prefix_slot} keeps its checkpoint: this \
             request's prefill arm is {arm:?} and the entry's is {entry_arm:?}; its \
             destination row is {slot}"
        );
        true
    }

    /// Whether this boot has a snapshot ring at all. A paged boot without reuse
    /// has none (its only rows are scratch).
    pub(super) fn has_snapshot_ring(&self) -> bool {
        self.snapshot_row_lo > 0 && self.slot_hi >= self.slot_lo
    }

    /// Whether `slot` names a ring row. Dedicated rings have no alias, so this
    /// (not `snapshot_alias`) is the store/restore usability test.
    pub(super) fn snapshot_row_in_ring(&self, slot: i64) -> bool {
        self.has_snapshot_ring() && (self.slot_lo..=self.slot_hi).contains(&slot)
    }

    pub(super) fn live_windows(&self, lives: &[Live]) -> Vec<(i64, usize, i64)> {
        live_windows_for(self.page_tokens, lives)
    }

    /// The field view the shared ring allocator uses. `released` collects the
    /// entries ring pressure invalidated so the caller can clear their bytes.
    pub(super) fn snapshot_ring<'a>(
        &'a mut self,
        released: &'a mut Vec<CachedPrefix>,
        park_victims: &'a mut Vec<CachedPrefix>,
    ) -> SnapshotRing<'a> {
        SnapshotRing {
            slot_lo: self.slot_lo,
            slot_hi: self.slot_hi,
            snapshot_row_lo: self.snapshot_row_lo,
            page_tokens: self.page_tokens,
            max_batch: self.max_batch,
            snapshot_pages: &self.snapshot_pages,
            next_slot: &mut self.next_slot,
            cached: &mut self.cached,
            reserved_snapshots: &mut self.reserved_snapshots,
            released,
            park_victims,
        }
    }

    /// Choose a row that is safe for the candidate and every already admitted
    /// lane. The boot's static-window certificate guarantees this search cannot
    /// make a legal full/max-batch wave fit worse than the dedicated layout.
    pub(super) fn alloc_slot_for(
        &mut self,
        lives: &[Live],
        ids: &[u32],
        budget: u32,
        page_base: i64,
    ) -> Option<i64> {
        self.demote_for_room();
        let mut released = Vec::new();
        let mut victims = Vec::new();
        let pins = self.pinned_anchor_protected_slots();
        let (slot, removed) = self.snapshot_ring(&mut released, &mut victims).alloc_for(
            lives,
            ids,
            budget,
            page_base,
            pins.as_deref(),
        );
        if slot.is_some_and(|row| (self.slot_lo..=self.slot_hi).contains(&row)) {
            // One ring row handed out: the row account's allocation clock.
            self.ring_alloc_clock += 1;
        }
        self.note_reply_releases(&victims, "ring");
        self.note_reply_releases(&released, "ring");
        // Park the reclaimed leaf before any later snapshot writes its row.
        self.park_policy_victims(&mut victims);
        self.clear_released_entries_caused(victims, "ring");
        self.clear_released_entries_caused(released, "ring");
        if removed > 0 {
            // Ring pressure, not capacity policy: the reused row's state was
            // overwritten. Visible, never silent (docs/88 keeps it out of the
            // eviction counter).
            self.prefix_hook.invalidated(removed as u64);
        }
        if slot.is_some() {
            return slot;
        }
        // When every physical hot GPU ring row is reserved or pinned on an
        // ABI-6 boot backed by host overflow rows, allocate a virtual overflow
        // row staged through the carved transfer row instead of refusing 503.
        self.alloc_virtual_snapshot_slot()
    }

    /// Check the candidate against every existing live lane before a fresh
    /// prefill evicts or writes anything. Earlier initial-wave lanes are in
    /// `lives`; continuous admission passes both those lanes and the survivors.
    ///
    /// The decision logic lives in [`lease_admission_with`] so a test can drive
    /// the same production path without a session; this wrapper only supplies
    /// the `Serving` fields and reports the invalidations.
    pub(super) fn lease_admission(
        &mut self,
        lives: &mut [Live],
        ids: &[u32],
        budget: u32,
        resume: &mut crate::contract_stage::Resume,
        ceiling: Option<u64>,
    ) -> Result<()> {
        let mut released = Vec::new();
        let invalidated = lease_admission_with(
            LeaseState {
                page_tokens: self.page_tokens,
                snapshot_row_lo: self.snapshot_row_lo,
                snapshot_pages: &self.snapshot_pages,
                scratch_width: self.snapshot_scratch_width(),
                cached: &mut self.cached,
                reserved_snapshots: &mut self.reserved_snapshots,
                released: &mut released,
            },
            lives,
            ids,
            budget,
            resume,
            ceiling,
        )?;
        self.note_reply_releases(&released, "lease");
        self.clear_released_entries_caused(released, "lease");
        if invalidated > 0 {
            self.prefix_hook.invalidated(invalidated as u64);
        }
        Ok(())
    }

    /// The generation the next request's row carries. It must advance: the
    /// maintenance kernel publishes a completion record only for a command whose epoch
    /// matches the row's, so a server that always sent 1 admitted its first request and
    /// none after it (every later launch reported `valid=0` and sampled nothing).
    ///
    /// `slot` is the **physical** request slot. `Generation[slot]` is the
    /// device's per-slot epoch; the reference admission kernel requires
    /// `epoch > Generation[slot]`
    /// (`ignition/components/sampling.py::_admission_validate`), and a request
    /// that fails is not written to the row. Its sampling prefill then
    /// publishes nothing and the lane ends in the typed
    /// `sampling_no_publication` frame (docs/384). Every admission path
    /// therefore calls this with the slot it was handed, never with a position
    /// into the live-lane vector.
    pub(super) fn next_generation(&mut self, slot: i64) -> i64 {
        // The slot's row starts at generation 1, so its first request claims 1 -
        // not 2. A request whose generation does not match its row's is never
        // admitted: its launches report `valid=0` and the completion stays empty.
        // Per-slot, because a sibling admitted into another slot must not move
        // this row's epoch (Flare stages generation 1 for both fresh slots).
        //
        // On a dual-mode world (`dp_ep_narrow_lanes > 0`), synchronize per-slot
        // epochs across ranks so narrow lockstep `init*`/`restore*` (including
        // in-place owner Phase-2c `restore*`) and post-narrow Wide admissions
        // strictly satisfy `_admission_validate`'s `epoch > Generation[slot]`.
        let cur = self.generations.get(&slot).copied().unwrap_or(0);
        if let Some(dm) = self.rank_world_ref().and_then(|w| w.dual_mode()) {
            let next = dm.alloc_slot_epoch(slot, cur);
            self.generations.insert(slot, next);
            return next;
        }
        advance_generation(self.generations.entry(slot).or_insert(0))
    }

    /// Record an externally agreed dual-mode `Generation[slot]` epoch (from
    /// Phase-2c `restore*` or `NarrowJoin`) into this rank's local per-slot
    /// issuer and regression detector so later Wide admissions advance past it.
    pub(in crate::serve) fn record_slot_epoch(&mut self, slot: i64, epoch: i64) {
        let local = self.generations.entry(slot).or_insert(0);
        if epoch > *local {
            *local = epoch;
        }
        let last = self.last_admitted_epoch.entry(slot).or_insert(0);
        if epoch > *last {
            *last = epoch;
        }
        if let Some(dm) = self.rank_world_ref().and_then(|w| w.dual_mode()) {
            dm.observe_slot_epoch(slot, epoch);
        }
    }

    /// Issue the epoch for an admission in `slot` and check that it advanced
    /// that **physical** slot.
    ///
    /// `slot` is both the key the per-slot issuer advances and the row the
    /// device will gate; taking one value makes it impossible to issue an
    /// epoch from one slot and stage it into another. An epoch that does not
    /// advance the slot's last one is counted and named here instead of
    /// surfacing only as the client's typed `sampling_no_publication`: a
    /// position lookup that returns another lane's slot produced exactly this
    /// (docs/384).
    pub(super) fn admission_epoch(&mut self, slot: i64) -> i64 {
        let epoch = self.next_generation(slot);
        if let Some(previous) = self.last_admitted_epoch.insert(slot, epoch) {
            if epoch <= previous {
                self.metrics.admission_generation_regressions = self
                    .metrics
                    .admission_generation_regressions
                    .saturating_add(1);
                serve_err!(
                    "[  warn  ] Admission. slot {slot} epoch {epoch} does not advance \
                     {previous}; the device refuses the row and the prefill cannot publish \
                     (docs/384)"
                );
            }
        }
        epoch
    }

    /// Count and trace one suppressed session store.
    ///
    /// A `--session-cache off` boot has no session store to attribute: this
    /// returns before the map or the trace switch is touched, so the legacy
    /// `--prefix-cache` path is unchanged. `not_the_checkpoint` is the
    /// exception: it exists on the legacy `--prefix-cache --mtp` arm, whose
    /// store is real even though the session store is off, and a receipt must
    /// be able to attribute it. The counter moves on every other gate in
    /// [`Self::prefix_store`] and on every non-`Stored` insert outcome, one
    /// event per rank that dropped the entry.
    pub(super) fn note_session_store_suppressed(
        &mut self,
        snapshot_slot: i64,
        reason: &'static str,
    ) {
        if !self.session_cache && reason != "not_the_checkpoint" {
            return;
        }
        *self
            .metrics
            .session_store_suppressed
            .entry(reason)
            .or_insert(0) += 1;
        self.cache_events.last_store_suppressed = Some((reason, snapshot_slot));
        crate::serve_log::trace_store_suppressed(self.rank, self.generation, snapshot_slot, reason);
    }

    /// The `return` shape of [`Self::note_session_store_suppressed`].
    pub(super) fn suppress_session_store(
        &mut self,
        snapshot_slot: i64,
        reason: &'static str,
    ) -> bool {
        self.note_session_store_suppressed(snapshot_slot, reason);
        false
    }

    /// Publish the prefix a completed full-prefill request leaves in
    /// `snapshot_slot`, if a reader can use it. This is the only store path.
    ///
    /// Gates are product facts, not heuristics: reuse off, any image, audio, a
    /// resumed request, an incomplete PX1 identity and a prompt with no whole
    /// page all leave the cache untouched. An MTP lane stores from the same
    /// snapshot row its publisher-resume ladder wrote, so `--mtp` is not a
    /// gate here. A capacity refusal is reported as suppressed, never silently
    /// over-committed.
    ///
    /// `arm` is the arm whose prefill wrote that row: the entry records it. A
    /// dense-staged entry is stored on every boot; a one-lane speculative
    /// admission that selects it is forced to the dense prefill by
    /// `ArmReason::DenseCheckpoint`, so the probe's span is restorable instead
    /// of re-prefilled (`prefix_eligible`, docs/442 §4.3).
    ///
    /// `dense_structural` is true when the store's multi-lane prefill ran
    /// dense by construction (`ArmReason::MultiLane`).
    /// It is a debug invariant and the extension's re-stamp permission, not a
    /// store gate: a one-lane dense probe stores too.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefix_store(
        &mut self,
        ids: &[u32],
        cache_boundary: usize,
        session_boundary: usize,
        reasoning_expected: bool,
        snapshot_slot: i64,
        page_base: i64,
        pages: &[i32],
        lease: Option<&mut ember_core::PageLease>,
        page_count: usize,
        arm: StateArm,
        images: &[ember_core::VisionInputs],
        audio: bool,
    ) -> bool {
        self.prefix_store_with_dense_and_salt(
            ids,
            cache_boundary,
            session_boundary,
            reasoning_expected,
            snapshot_slot,
            page_base,
            pages,
            lease,
            page_count,
            arm,
            images,
            audio,
            false,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefix_store_with_salt(
        &mut self,
        ids: &[u32],
        cache_boundary: usize,
        session_boundary: usize,
        reasoning_expected: bool,
        snapshot_slot: i64,
        page_base: i64,
        pages: &[i32],
        lease: Option<&mut ember_core::PageLease>,
        page_count: usize,
        arm: StateArm,
        images: &[ember_core::VisionInputs],
        audio: bool,
        cache_salt: Option<crate::prefix_cache::CacheSalt>,
    ) -> bool {
        self.prefix_store_with_dense_and_salt(
            ids,
            cache_boundary,
            session_boundary,
            reasoning_expected,
            snapshot_slot,
            page_base,
            pages,
            lease,
            page_count,
            arm,
            images,
            audio,
            false,
            cache_salt,
        )
    }

    /// Clear the KV bytes a released snapshot row aliases (`strict` only).
    ///
    /// A row still owned by a cache entry is not released: the entry advertises
    /// the prefix those pages hold, so clearing would destroy a hit. Once no
    /// entry names the alias, the row's bytes are unowned and a later request
    /// must not inherit them. A failed clear is reported and retried on that
    /// later request's first-use pass, so it cannot turn into stale KV silently.
    pub(super) fn strict_release_alias(&mut self, snapshot_slot: i64) {
        // Same stop disposition: the clear fences the serving stream, which an
        // abandoned launch may still be queued on.
        if self.abandoned_launch {
            return;
        }
        if self.hygiene != KvHygiene::Strict {
            return;
        }
        let Some(alias) = self.snapshot_alias(snapshot_slot) else {
            return;
        };
        if alias.is_empty() || self.cached.iter().any(|entry| entry.names_alias(&alias)) {
            return;
        }
        let pool_pages: Vec<u64> = alias.clone().map(u64::from).collect();
        // The pool's dirty set is the fail-closed record for a page that was
        // handed out and released again. Mark the alias before the clear and
        // only clear the mark after the device accepted every memset.
        if let Some(pool) = self.kv_pool.as_ref() {
            let _ = pool.release_alias(&pool_pages);
        }
        match strict_release_alias_with(
            &self.s.cuda,
            self.stream,
            &self.kv_planes,
            Some(alias),
            &self.cached,
        ) {
            Ok(cleared) => {
                if let Some(pool) = self.kv_pool.as_ref() {
                    pool.alias_cleared(&pool_pages);
                }
                self.alias_pages_cleared = self.alias_pages_cleared.saturating_add(cleared);
                self.pages_cleared_on_reuse = self.pages_cleared_on_reuse.saturating_add(cleared);
            }
            Err(error) => serve_err!(
                "[  warn  ] Hygiene.  could not clear released snapshot alias {snapshot_slot}: {error:#}"
            ),
        }
    }

    /// Non-structural O(1) snapshot-alias claim for a stored prefix entry.
    ///
    /// Skips mutable `CachedRing` access completely when `alias` is `None`
    /// (every pooled boot) and otherwise updates `snapshot_pages` via
    /// [`CachedRing::mutate_metadata_by_slot`] so `structural_epoch`,
    /// `ResidentChainIndex`, and `OverflowSyncCache` stay synchronized.
    pub(super) fn claim_cached_snapshot(&mut self, slot: i64, alias: Option<std::ops::Range<u32>>) {
        let Some(alias) = alias else {
            return;
        };
        self.cached
            .mutate_metadata_by_slot(slot, &mut self.resident_chain_index, |entry| {
                entry.snapshot_pages = alias;
            });
    }

    /// Confirm a restore that completed. The hit counters and the reused
    /// tokens/pages move here and nowhere else, and the source pin and snapshot
    /// reservation are returned.
    pub(super) fn prefix_finish_hit(
        &mut self,
        ticket: Option<Ticket>,
        prefix_len: usize,
        prefix_slot: i64,
        snapshot_slot: i64,
    ) {
        // A confirmed hit that did not invalidate its entry keeps that entry
        // resident. If the row was reused and no split snapshot moved it, the
        // in-flight marker must not survive the request: the next reader is
        // ordinary. An extension commit already cleared it; a refusal
        // invalidated the entry before this call.
        if prefix_slot == snapshot_slot {
            let mut cleared_reuse = false;
            self.cached.mutate_metadata_for_slot_matches(
                prefix_slot,
                &mut self.resident_chain_index,
                |entry| {
                    if entry.row_reuse_inflight {
                        cleared_reuse = true;
                    }
                    entry.row_reuse_inflight = false;
                },
            );
            if cleared_reuse {
                // `hit_reuses_entry_row` optimistically retired `prefix_slot`
                // from `DualModeWorldState`; republish it if the row survived
                // un-mutated.
                self.resync_wide_parked_checkpoints();
            }
        }
        if self
            .cached
            .try_release_unpoisoned_reader(prefix_slot, &mut self.resident_chain_index)
            .is_some()
        {
            if let Some(ticket) = ticket {
                let _ = self
                    .prefix_hook
                    .hit(ticket, prefix_len, self.page_tokens as u32);
            }
            self.reserved_snapshots.remove(&snapshot_slot);
        } else {
            let mut released = Vec::new();
            finish_prefix_hit_releasing(
                &mut self.prefix_hook,
                &mut self.cached,
                &mut self.reserved_snapshots,
                ticket,
                prefix_len,
                prefix_slot,
                snapshot_slot,
                self.page_tokens as u32,
                &mut released,
            );
            self.retire_p2p_pinned_entries(&released);
            drop(released);
        }
        let alias = self.snapshot_alias(snapshot_slot);
        self.claim_cached_snapshot(snapshot_slot, alias);
        self.strict_release_alias(snapshot_slot);
    }

    /// [`Self::prefix_finish_hit_session_with_dense`] for a one-lane admission:
    /// an extension by the other arm keeps the old checkpoint.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefix_finish_hit_session(
        &mut self,
        ticket: Option<Ticket>,
        prefix_len: usize,
        prefix_slot: i64,
        snapshot_slot: i64,
        ids: &[u32],
        cache_boundary: usize,
        session_boundary: usize,
        pages: &[i32],
        lease: Option<&mut ember_core::PageLease>,
        reasoning_expected: bool,
        has_media: bool,
        arm: StateArm,
    ) -> bool {
        self.prefix_finish_hit_session_with_dense_and_salt(
            ticket,
            prefix_len,
            prefix_slot,
            snapshot_slot,
            ids,
            cache_boundary,
            session_boundary,
            pages,
            lease,
            reasoning_expected,
            has_media,
            arm,
            false,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefix_finish_hit_session_with_salt(
        &mut self,
        ticket: Option<Ticket>,
        prefix_len: usize,
        prefix_slot: i64,
        snapshot_slot: i64,
        ids: &[u32],
        cache_boundary: usize,
        session_boundary: usize,
        pages: &[i32],
        lease: Option<&mut ember_core::PageLease>,
        reasoning_expected: bool,
        has_media: bool,
        arm: StateArm,
        cache_salt: Option<crate::prefix_cache::CacheSalt>,
    ) -> bool {
        self.prefix_finish_hit_session_with_dense_and_salt(
            ticket,
            prefix_len,
            prefix_slot,
            snapshot_slot,
            ids,
            cache_boundary,
            session_boundary,
            pages,
            lease,
            reasoning_expected,
            has_media,
            arm,
            false,
            cache_salt,
        )
    }

    /// Confirm a completed full prefill. A suppressed store is still a
    /// completed miss; only an inserted entry moves `stores`.
    pub(super) fn prefix_finish_miss(
        &mut self,
        ticket: Option<Ticket>,
        stored: bool,
        snapshot_slot: i64,
    ) {
        finish_prefix_miss(
            &mut self.prefix_hook,
            &mut self.reserved_snapshots,
            ticket,
            stored,
            snapshot_slot,
        );
        self.strict_release_alias(snapshot_slot);
    }

    /// Abandon an admission owned by `lane_slot` BEFORE any GPU launch has
    /// touched its destination snapshot row (e.g. a fail-fast `prefix_cache_miss`
    /// guard right after `prefix_admit`). Because no split snapshot ever ran,
    /// an in-place `row_reuse_inflight` flag clears cleanly instead of
    /// poisoning and destroying the healthy cached prefix entry.
    pub(super) fn prefix_abandon_prelaunch_lane(
        &mut self,
        lane_slot: i64,
        ticket: Option<Ticket>,
        prefix_slot: i64,
        snapshot_slot: i64,
    ) {
        if prefix_slot == HOST_RETURN_PENDING_SLOT {
            self.host_restore_abort_for(lane_slot);
            return;
        }
        if prefix_slot > 0 && prefix_slot == snapshot_slot {
            self.cached.mutate_metadata_for_slot_matches(
                prefix_slot,
                &mut self.resident_chain_index,
                |entry| entry.row_reuse_inflight = false,
            );
        }
        self.prefix_abandon(ticket, prefix_slot, snapshot_slot);
    }

    /// Abandon an admission owned by `lane_slot` without executing it. A
    /// deferred host return aborts only `lane_slot`'s pending ticket, leaving
    /// sibling lanes' tickets intact.
    pub(super) fn prefix_abandon_lane(
        &mut self,
        lane_slot: i64,
        ticket: Option<Ticket>,
        prefix_slot: i64,
        snapshot_slot: i64,
    ) {
        if prefix_slot == HOST_RETURN_PENDING_SLOT {
            self.host_restore_abort_for(lane_slot);
            return;
        }
        self.prefix_abandon(ticket, prefix_slot, snapshot_slot);
    }

    /// Abandon an admission without executing it: a failure, a cancellation or
    /// a lease refusal. The ticket closes as a release, never as a hit or a
    /// miss, and both leases return.
    pub(super) fn prefix_abandon(
        &mut self,
        ticket: Option<Ticket>,
        prefix_slot: i64,
        snapshot_slot: i64,
    ) {
        // Callers holding a `Live` lane route through `prefix_abandon_lane` so
        // only that lane's paced ticket aborts. Keep a defensive fallback here
        // for any caller without a lane slot.
        if prefix_slot == HOST_RETURN_PENDING_SLOT {
            self.host_restore_abort_all();
            return;
        }
        // A hit that moved its entry's own row never reaches the finalizer on
        // this path. The split snapshot may already have rewritten that row,
        // so the entry cannot stay advertised at the old span.
        self.invalidate_reused_row(
            prefix_slot,
            snapshot_slot,
            "its request was abandoned before the extension committed",
        );
        if self
            .cached
            .try_release_unpoisoned_reader(prefix_slot, &mut self.resident_chain_index)
            .is_some()
        {
            if let Some(ticket) = ticket {
                let _ = self.prefix_hook.release(ticket);
            }
            self.reserved_snapshots.remove(&snapshot_slot);
        } else {
            let mut released = Vec::new();
            abandon_prefix_admission_releasing(
                &mut self.prefix_hook,
                &mut self.cached,
                &mut self.reserved_snapshots,
                ticket,
                prefix_slot,
                snapshot_slot,
                &mut released,
            );
            self.retire_p2p_pinned_entries(&released);
            drop(released);
        }
        self.strict_release_alias(snapshot_slot);
    }

    /// Close an admission whose hit the request refused and whose replacement
    /// full prefill completed: the hit ticket closes as a release, the admitted
    /// source slot's read lease returns, and its snapshot row is given back. A
    /// hit ticket cannot be reported as a miss (`prefix_hook` I4), so the
    /// replacement prefill makes no miss claim.
    pub(super) fn finish_prefix_refused(
        &mut self,
        ticket: Option<Ticket>,
        prefix_slot: i64,
        snapshot_slot: i64,
    ) {
        self.invalidate_reused_row(
            prefix_slot,
            snapshot_slot,
            "its restore was refused before the extension committed",
        );
        if self
            .cached
            .try_release_unpoisoned_reader(prefix_slot, &mut self.resident_chain_index)
            .is_some()
        {
            if let Some(ticket) = ticket {
                let _ = self.prefix_hook.release(ticket);
            }
            self.reserved_snapshots.remove(&snapshot_slot);
        } else {
            let mut released = Vec::new();
            finish_prefix_refused_releasing(
                &mut self.prefix_hook,
                &mut self.cached,
                &mut self.reserved_snapshots,
                ticket,
                prefix_slot,
                snapshot_slot,
                &mut released,
            );
            self.retire_p2p_pinned_entries(&released);
            drop(released);
        }
        self.strict_release_alias(snapshot_slot);
    }

    /// The prefix counters plus the gauges derived from the real entries and
    /// the boot's mapped page plane. `None` when caching is off, where the
    /// metrics document must stay the legacy one.
    pub(super) fn prefix_metrics_view(&self) -> Option<PrefixMetricsView> {
        let boot = self.prefix_boot.as_ref()?;
        let mut view =
            prefix_metrics_view_from(&self.cached, self.page_tokens, boot, &self.prefix_hook);
        view.snapshot_rows_reserved = self.reserved_snapshots.len() as u64;
        view.snapshot_backing_pages = unique_snapshot_backing_pages(
            &self.cached,
            &self.reserved_snapshots,
            self.snapshot_row_lo,
            &self.snapshot_pages,
        );
        view.session_cache = self.session_cache && self.contract;
        view.overflow = self.overflow_gauge();
        Some(view)
    }

    /// The `/metrics` view of this boot's hygiene work. The clear counters are
    /// `Serving`'s own because the static allocator has no `PagePool`; only the
    /// reserved-page gauge comes from the pool.
    pub(super) fn hygiene_counters(&self) -> HygieneCounters {
        HygieneCounters {
            active: self.hygiene != KvHygiene::Off,
            pages_cleared_on_reuse: self.pages_cleared_on_reuse,
            alias_pages_cleared: self.alias_pages_cleared,
            reserved_pages: self
                .kv_pool
                .as_ref()
                .map_or(0, |pool| pool.stats().reserved_pages),
        }
    }

    /// Render both `/metrics` documents and hand them to the front's cache.
    ///
    /// The dispatch thread calls this before the poll front starts and after
    /// every wave, so `GET /metrics` is answered on the front's own thread and
    /// does not queue behind a cohort (`docs/520`). Rendering is the same code
    /// the rank route uses, so the two documents cannot drift.
    pub(super) fn publish_metrics_snapshot(&self) {
        let Some(snapshot) = self.metrics_snapshot.as_ref() else {
            return;
        };
        // Refresh the pinned-anchor gauge before the snapshot is captured so
        // TTL expiry is reflected read-only even when no continuation route runs.
        let _ = self.continuations.anchors_active_at(self.cache_now_ms());
        let prefix = self.prefix_metrics_view();
        let hygiene = self.hygiene_counters();
        // The Engram residency series is left out of the published snapshot:
        // the pass moves without a wave, so the front appends its live values
        // when it answers (`serve/front.rs`). Every other counter only moves
        // when the dispatch thread handles a request, which republishes this.
        let perf = self.perf_summary();
        let input = MetricsSnapshotInput::capture(
            &self.metrics,
            self.kv_pool.as_ref().map(PagePool::stats),
            prefix,
            hygiene,
            self.planner_summary.clone(),
            Some(perf),
        );
        snapshot.publish_deferred(input);
    }

    /// Count lanes the front classified into an admission cohort. `initial` is
    /// a wave-start cohort, `join` a lane adopted into a running continuous
    /// wave, and `single` an untagged generation row. The class names the
    /// cohort decision, not whether the rank later admitted the lane.
    pub(super) fn note_admission_class(&mut self, class: &'static str, lanes: usize) {
        if lanes == 0 {
            return;
        }
        let count = self.metrics.admission_classes.entry(class).or_insert(0);
        *count = count.saturating_add(lanes as u64);
    }

    /// End the read lease a hit took on its source entry. The suffix and decode
    /// may have updated pages after the advertised prefix, but the prefix pages
    /// themselves remain the bytes the entry names, so the entry stays reusable.
    pub(super) fn release_prefix(&mut self, prefix_slot: i64) {
        let mut released = Vec::new();
        let retired = self
            .cached
            .try_release_unpoisoned_reader(prefix_slot, &mut self.resident_chain_index)
            .unwrap_or_else(|| {
                unpin_prefix_releasing(&mut self.cached, prefix_slot, &mut released)
            });
        self.retire_p2p_pinned_entries(&released);
        drop(released);
        if retired != 0 {
            self.prefix_hook.invalidated(retired as u64);
        }
    }

    /// Drop an entry whose own row a live reuse hit may have moved.
    ///
    /// Every path that ends such a hit without a committed in-place extension
    /// calls this: an abandon (client gone, wave release), a refused snapshot,
    /// or a finalizer that never attempted the extension. The split snapshot
    /// may already have rewritten the row at the request's later boundary, so
    /// keeping the entry would make the next restore fail its consumed check.
    /// `snapshot_slot == prefix_slot` is the admission shape's proof that the
    /// row is reused; a miss has `prefix_slot == 0`, so it can never name an
    /// unrelated slot-zero entry. Returns whether this call invalidated it.
    pub(super) fn invalidate_reused_row(
        &mut self,
        prefix_slot: i64,
        snapshot_slot: i64,
        reason: &str,
    ) -> bool {
        if prefix_slot != snapshot_slot {
            return false;
        }
        let flagged = self
            .cached
            .iter()
            .any(|entry| entry.slot == prefix_slot && entry.row_reuse_inflight && !entry.poisoned);
        if !flagged {
            return false;
        }
        self.invalidate_prefix_entry(prefix_slot, reason);
        true
    }
}

/// Count unique KV pool page ids covered by a list of `[start, end)` alias ranges.
pub(crate) fn unique_alias_range_pages(mut ranges: Vec<(u32, u32)>) -> u64 {
    ranges.retain(|(start, end)| start < end);
    if ranges.is_empty() {
        return 0;
    }
    ranges.sort_unstable();
    let mut total = 0u64;
    let mut cur_start = ranges[0].0;
    let mut cur_end = ranges[0].1;
    for (start, end) in ranges.into_iter().skip(1) {
        if start <= cur_end {
            cur_end = cur_end.max(end);
        } else {
            total += u64::from(cur_end - cur_start);
            cur_start = start;
            cur_end = end;
        }
    }
    total + u64::from(cur_end - cur_start)
}

/// Count unique KV pool page ids excluded by owned GPU snapshots (live cached
/// entries plus in-flight reserved snapshot rows). Ranges are merged in
/// O(S log S) without allocating a page bitmap, matching `flare_snapshot_backing_pages`.
pub(crate) fn unique_snapshot_backing_pages(
    cached: &std::collections::VecDeque<CachedPrefix>,
    reserved_snapshots: &std::collections::BTreeSet<i64>,
    snapshot_row_lo: i64,
    snapshot_pages: &[std::ops::Range<u32>],
) -> u64 {
    let mut ranges: Vec<(u32, u32)> = Vec::new();
    for entry in cached {
        if entry.snapshot_pages.start < entry.snapshot_pages.end {
            ranges.push((entry.snapshot_pages.start, entry.snapshot_pages.end));
        }
    }
    for &slot in reserved_snapshots {
        if let Some(alias) = snapshot_alias_at(snapshot_row_lo, snapshot_pages, slot) {
            if alias.start < alias.end {
                ranges.push((alias.start, alias.end));
            }
        }
    }
    unique_alias_range_pages(ranges)
}

#[cfg(test)]
pub(crate) fn evict_pages(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    base: i64,
    pages: usize,
) -> usize {
    evict_pages_releasing(cached, base, pages, &mut Vec::new())
}

#[cfg(test)]
pub(crate) fn evict_fresh_pages(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    base: i64,
    pages: usize,
) -> Result<usize> {
    evict_fresh_pages_releasing(cached, base, pages, &mut Vec::new())
}

#[cfg(test)]
pub(crate) fn evict_restore_suffix(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    base: i64,
    pages: usize,
    source_slot: i64,
) -> Result<usize> {
    evict_restore_suffix_releasing(cached, base, pages, source_slot, &mut Vec::new())
}

#[cfg(test)]
pub(crate) fn evict_snapshot_write(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    base: i64,
    pages: usize,
) -> Result<usize> {
    evict_snapshot_write_releasing(cached, base, pages, &mut Vec::new())
}

#[cfg(test)]
pub(crate) fn evict_fresh_lane_pages(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    lives: &[Live],
) -> Result<usize> {
    evict_fresh_lane_pages_releasing(cached, lives, &mut Vec::new())
}

#[cfg(test)]
pub(crate) fn lease_pages(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    active: impl IntoIterator<Item = (i64, usize)>,
    base: i64,
    pages: usize,
    fresh: bool,
) -> Result<usize> {
    lease_pages_releasing(cached, active, base, pages, fresh, &mut Vec::new())
}

#[cfg(test)]
pub(crate) fn allocate_snapshot_slot_where(
    slot_lo: i64,
    slot_hi: i64,
    next_slot: &mut i64,
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    reserved: &mut std::collections::BTreeSet<i64>,
    usable: impl FnMut(i64) -> bool,
) -> Option<i64> {
    allocate_snapshot_slot_where_releasing(
        slot_lo,
        slot_hi,
        next_slot,
        cached,
        reserved,
        usable,
        &mut Vec::new(),
        &mut Vec::new(),
    )
}

#[cfg(test)]
pub(crate) fn invalidate_prefix_cache_for_media(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    base: i64,
    pages: usize,
) -> Result<usize> {
    invalidate_prefix_cache_for_media_releasing(cached, base, pages, &mut Vec::new())
}

#[cfg(test)]
mod tests {
    use super::{host_restore_route, HostRoute};

    #[test]
    fn a_small_image_restores_synchronously_and_a_large_deferred_one_queues_paced() {
        const QUANTUM: usize = 8 << 20;
        let small = QUANTUM as u64;
        let large = small + 1;
        // (defer, image_bytes, quantum) -> route
        let table = [
            // One quantum or less: synchronous even while peers decode.
            (false, small, QUANTUM, HostRoute::Sync),
            (true, small, QUANTUM, HostRoute::Sync),
            (true, 0, QUANTUM, HostRoute::Sync),
            // Larger: synchronous when idle, paced (queued) while peers decode.
            (false, large, QUANTUM, HostRoute::Sync),
            (true, large, QUANTUM, HostRoute::Paced),
            // No transfer engine: nothing counts as small.
            (false, 0, 0, HostRoute::Sync),
            (true, 0, 0, HostRoute::Paced),
        ];
        for (defer, bytes, quantum, want) in table {
            assert_eq!(
                host_restore_route(defer, bytes, quantum),
                want,
                "defer={defer} bytes={bytes} quantum={quantum}"
            );
        }
    }
}
