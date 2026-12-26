//! The cache glue: the `Serving` methods that store, extend and retire a
//! resident prefix checkpoint.
//!
//! `serve::cache` owns the prefix types and the pure helpers; these methods are
//! the serving side that reads the boot geometry, the session/arm policy and the
//! prefix hook, then drives the store, the in-place extension, the session
//! index view and the invalidation of an unusable entry. Moved out of `serve.rs`
//! unchanged (CHECKPOINT CHAIN) so the file-size guard keeps shrinking
//! `serve.rs`.

use super::*;

impl Serving {
    /// Milliseconds since the cache clock's epoch, or the test override.
    ///
    /// The activity window is a ranking input only: a checkpoint touched inside
    /// [`crate::serve::cache::CACHE_ACTIVE_WINDOW_MS`] is evicted after an older
    /// checkpoint, never in preference to one. A test can move the clock without
    /// sleeping by setting `cache_now_override`.
    pub(super) fn cache_now_ms(&self) -> u64 {
        if let Some(now) = self.cache_now_override {
            return now;
        }
        u64::try_from(self.cache_epoch.elapsed().as_millis()).unwrap_or(u64::MAX)
    }

    /// Continuation TTL clock for one HTTP request: honors the world-front
    /// `X-Ember-Continuation-Clock-Ms` stamp when running inside a multi-rank
    /// world so all ranks agree across TTL boundaries, and always uses the
    /// local cache clock on standalone single-rank servers.
    pub(super) fn continuation_now_ms(&self, headers: &str) -> u64 {
        crate::rank_group::continuation_clock::effective_continuation_now_ms(
            self.world,
            headers,
            self.cache_now_ms(),
        )
    }

    /// Build the block-chain index view over the resident entries.
    ///
    /// The `cached` deque remains the single owner of entries, pages and LRU
    /// state. This rebuilds a read-only index from the chain each entry already
    /// holds, so it cannot drift: a dropped or stale index costs a linear scan,
    /// never a wrong hit. `None` when `--session-cache` is off.
    #[cfg(test)]
    #[allow(dead_code)]
    pub(super) fn session_index_view(&mut self) -> Option<crate::session_cache::SessionIndex> {
        if !self.session_cache {
            return None;
        }
        self.metrics.session_index_builds += 1;
        let mut index = crate::session_cache::SessionIndex::new(self.page_tokens.max(1), None);
        for entry in &self.cached {
            let Some(chain) = entry.chain.as_ref() else {
                continue;
            };
            let pages = u32::try_from(entry.pages(self.page_tokens)).unwrap_or(u32::MAX);
            let inserted = match entry.parent_slot() {
                Some(parent) => index.insert_resident_child(
                    entry.slot as u64,
                    parent as u64,
                    std::sync::Arc::clone(chain),
                    pages,
                    entry.in_use,
                    entry.last_used,
                ),
                None => index.insert_resident(
                    entry.slot as u64,
                    std::sync::Arc::clone(chain),
                    pages,
                    entry.in_use,
                    entry.last_used,
                ),
            };
            let _ = inserted;
        }
        Some(index)
    }

    /// Whether a restoring hit may leave its checkpoint in the entry's own
    /// snapshot row instead of reserving a second ring row.
    ///
    /// **A chain checkpoint never does.** Every turn's checkpoint owns its row
    /// (step B's budget counts them), and a replay of that turn or a fork at its
    /// boundary must still find it; rewriting the row would merge the source
    /// turn's checkpoint into the child and lose that boundary. The predicate
    /// therefore returns false for a chain entry and the finalizer adds a child
    /// at a fresh row (`insert_checkpoint_releasing`).
    ///
    /// The conditions below are the legacy grow-in-place path, still exercised
    /// by non-chain fixtures: the restore launch reads the row first; the
    /// session ladder's split snapshot then rewrites it at the new prompt
    /// boundary, and the finalizer commits the extended span in place
    /// (`extend_prefix_in_place`). Every condition is what makes that overwrite
    /// safe:
    ///
    /// * pooled, dedicated rows: the row aliases no KV page, so rewriting it
    ///   cannot touch the entry's stored prefix;
    /// * the entry is pinned by this admission (`!shared_read`): no other
    ///   request reads the row, and an extension is allowed (`may_extend`);
    /// * the session cache owns the boundary rule: `--prefix-cache` without
    ///   `--session-cache` never extends, so its closing snapshot would move
    ///   the row past the advertised span;
    /// * the finalizer will run `prefix_finish_hit_session` (the multi-choice
    ///   completions group finalizes with `prefix_finish_hit`, which never
    ///   extends, so that route keeps its fresh destination row);
    /// * the request's prefill arm is the entry's arm: the row is rewritten by
    ///   this request's own split snapshot, and a row staged by the other arm
    ///   is what `extend_prefix_in_place` refuses (`arm`). An `--mtp` boot
    ///   chooses a one-lane lane's arm after admission
    ///   ([`Self::mtp_speculation_arm`]), so
    ///   [`Self::settle_hit_destination_row`] moves that lane's destination to
    ///   a fresh row when the arms disagree.
    ///
    /// No boot flag gates this. `--mtp` used to: the arm gate and the CACHEROW
    /// row reuse were written when an MTP lane could not hold a page lease at
    /// all (`--kv-pool-pages --mtp` was a boot refusal), so the exclusion
    /// outlived its reason and every hit on an `--mtp` boot restored while the
    /// default boot's session grew in place (docs/442 §4.3). The row's geometry
    /// is the same on both boots: a state transfer copies one row, the ring row
    /// a checkpoint names is that one row whatever the catalogue's execution
    /// block (the block is the lane's *live* rows, `1 + slot * E`), and the
    /// snapshot destination is `Resume::snapshot_slot` either way.
    ///
    /// While a legacy reuse hit is live the entry is marked
    /// `row_reuse_inflight`, so a second same-lineage request is admitted as a
    /// miss rather than a shared reader: the snapshot is about to overwrite the
    /// row it would restore from. A request that never commits the extension
    /// invalidates the entry (`prefix_finish_hit_session`, `prefix_abandon`, the
    /// refused-snapshot path and the wave-release path), never restores from the
    /// moved row. A refused cross-rank snapshot poisons the entry at the
    /// decision; its lease is held until the lane's release retires it, because
    /// that lane may still be decoding from the entry's pages.
    pub(super) fn hit_reuses_entry_row(
        &self,
        entry: &CachedPrefix,
        shared_read: bool,
        route: PrefixRoute,
        ownership: PrefixOwnership,
    ) -> bool {
        let completion_group =
            route == PrefixRoute::Completions && matches!(ownership, PrefixOwnership::Batch { .. });
        self.session_cache
            && self.kv_pool.is_some()
            && !shared_read
            && !completion_group
            && !entry.pages.is_empty()
            && entry.snapshot_pages.is_empty()
            // A chain checkpoint keeps its own state row: a hit always takes a
            // fresh destination and adds a child, so every turn boundary stays
            // restorable. Overwriting the source's row would merge that turn's
            // checkpoint into the child (a single-child compaction) and lose the
            // earlier boundary a fork or replay of that turn needs.
            && !entry.in_chain()
            // An overflow row is not a graph destination: the hit takes a
            // package row and restores through it (`stage_overflow_restore`).
            && !self.overflow_virtual(entry.slot)
            // Atomically retire this slot from `DualModeWorldState` before
            // allowing an in-place forward pass to overwrite it. If a sibling
            // rank holds a BAR1 P2P pin on `entry.slot`, refuse in-place reuse
            // so the hit takes a fresh destination row instead of tearing the
            // peer's in-flight DMA.
            && self.try_retire_parked_slot_for_mutation(entry.slot)
    }

    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn prefix_store_with_dense(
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
        dense_structural: bool,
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
            dense_structural,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefix_store_with_dense_and_salt(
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
        dense_structural: bool,
        cache_salt: Option<crate::prefix_cache::CacheSalt>,
    ) -> bool {
        self.prefix_store_inner(
            ids,
            None,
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
            dense_structural,
            cache_salt,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefix_store_with_dense_and_salt_shared(
        &mut self,
        ids: &std::sync::Arc<Vec<u32>>,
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
        dense_structural: bool,
        cache_salt: Option<crate::prefix_cache::CacheSalt>,
    ) -> bool {
        self.prefix_store_inner(
            ids.as_slice(),
            Some(ids),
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
            dense_structural,
            cache_salt,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn prefix_store_inner(
        &mut self,
        ids: &[u32],
        ids_arc: Option<&std::sync::Arc<Vec<u32>>>,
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
        dense_structural: bool,
        cache_salt: Option<crate::prefix_cache::CacheSalt>,
    ) -> bool {
        #[cfg(test)]
        crate::serve::sim4::trace_store(
            ids.len(),
            cache_boundary,
            session_boundary,
            snapshot_slot,
            self.cached.len(),
        );
        // Read the clock before the insert borrows the cache, the sequence and
        // the hook mutably.
        let now_ms = self.cache_now_ms();
        // A scratch fallback row is not part of the snapshot ring or overflow
        // tier: it aliases a live lane's state row or sits below the ring. A
        // physical ring row or virtual overflow row is storable.
        if !self.snapshot_row_storable(snapshot_slot) {
            return self.suppress_session_store(snapshot_slot, "row_not_in_ring");
        }
        // An MTP boot without a restore graph cannot read an entry back. Do
        // not churn the ring with bytes no admission may use; a dense lane's
        // own hit path needs the same graph and is bypassed at admission.
        if self.mtp && !self.prefix_restore_graph_declared() {
            return self.suppress_session_store(snapshot_slot, "no_restore_graph");
        }
        // A dense checkpoint is stored on every boot, including a one-lane
        // dense probe at C1. The row holds ordinary-execution bytes; a
        // speculative admission that selects it is forced to the dense prefill
        // (`ArmReason::DenseCheckpoint`, `serve/prefill.rs`), so the next one-lane
        // request can restore the probe's span instead of re-prefilling it.
        debug_assert!(
            !dense_structural || arm == StateArm::Dense,
            "a dense-structural store runs the dense arm"
        );
        // No accepted checkpoint, no entry. `cache_boundary == 0` is the
        // ladder's "this turn has no checkpoint" value: either no snapshot was
        // launched, or one was and its row was refused, and
        // `apply_state_transfer_decision` cleared the boundary (on every rank
        // of a cross-rank world, docs/405 §1.6). The legacy `--prefix-cache`
        // rule below derives its span from the prompt length rather than from
        // the boundary, so without this gate it still advertised a
        // `snapshot_slot` that no accepted row holds.
        if cache_boundary == 0 {
            return self.suppress_session_store(snapshot_slot, "no_checkpoint");
        }
        // The session key carries tokens only: `PrefixBoot::key` has no
        // image/audio identity. A media request must take the same product
        // gates as `storable_span` *before* a span is computed or a token-only
        // entry can be published; otherwise a text prompt with the same token
        // prefix could restore KV conditioned on media it never supplied. An
        // MTP lane is not a gate: its resume ladder stages a page-boundary
        // snapshot before the suffix, exactly like the dense session ladder.
        let session_span =
            if self.session_cache && images.is_empty() && !audio && cache_boundary > 0 {
                session_store_span_at(
                    ids.len(),
                    cache_boundary,
                    session_boundary,
                    self.page_tokens,
                    // The ladder snapshotted an unaligned prompt end only for
                    // a request whose render evidence held, so the store
                    // accepts every boundary this boot's policy can produce.
                    self.prefix_exact(true),
                )
            } else {
                None
            };
        // Under `--session-cache` the snapshot row is an exact endpoint. A
        // boundary past the last token every replay reproduces (or not
        // whole-page) stores nothing: falling back to `storable_span` would
        // advertise a span the row does not hold, and a restore would prefill
        // from a state that already consumed those tokens.
        // `--prefix-cache` without the session switch keeps the legacy rule.
        if self.session_cache && session_span.is_none() {
            let reason = if !images.is_empty() || audio {
                "not_storable"
            } else {
                "not_whole_span"
            };
            return self.suppress_session_store(snapshot_slot, reason);
        }
        let (usable, stored_tokens): (usize, &[u32]) = match session_span {
            Some(span) => (span, &ids[..span]),
            None => {
                let Some(usable) = storable_span(
                    self.prefix_cache,
                    !images.is_empty(),
                    audio,
                    ids.len(),
                    self.page_tokens,
                ) else {
                    return self.suppress_session_store(snapshot_slot, "not_storable");
                };
                // An MTP lane must name exactly the endpoint its ladder
                // snapshotted. The publisher ladder's untrimmed shape closes
                // its prefill at the prompt end; storing the page-rounded span
                // from that row would hand the next restore a state that is
                // already ahead of the tokens it is about to prefill.
                //
                // The gate reads the boot (`self.mtp`) because only that ladder
                // stages an untrimmed endpoint: the dense ladders that can reach
                // this store - the session ladder and the legacy page split -
                // round their checkpoint to a page, so `usable == cache_boundary`
                // and a dense-arm lane on an `--mtp` boot still stores.
                if self.mtp && usable != cache_boundary {
                    return self.suppress_session_store(snapshot_slot, "not_the_checkpoint");
                }
                (usable, &[])
            }
        };
        let Some(boot) = self.prefix_boot.as_ref() else {
            return self.suppress_session_store(snapshot_slot, "no_boot");
        };
        // Whole pages only: an exact-end span's partial tail page lives in
        // its row and goes back to the pool with the request's lease.
        let stored_pages = usable / self.page_tokens.max(1);
        // A pooled entry keeps exactly the first `stored_pages` ids of the
        // request's lease. A short list, a missing lease, or a list that is not
        // the lease's prefix is refused before insertion; `insert_prefix`
        // re-checks and reports `lease_too_short` / `lease_mismatch`.
        let page_ids: Vec<i32> = if self.kv_pool.is_some() {
            if lease.is_none() || pages.len() < stored_pages {
                return self.suppress_session_store(snapshot_slot, "lease_too_short");
            }
            pages[..stored_pages].to_vec()
        } else {
            Vec::new()
        };
        // A store whose prefix pages overlap the destination row's own alias
        // would be overwritten by that row's snapshot. Allocation already picks
        // a disjoint row; a row that reaches here aliased stores nothing rather
        // than advertising bytes the row does not keep.
        if let Some(alias) = self.snapshot_alias(snapshot_slot) {
            if page_ids.is_empty() {
                if range_overlaps_alias(page_base, stored_pages, &alias) {
                    return self.suppress_session_store(snapshot_slot, "alias_overlap");
                }
            } else if page_ids.iter().any(|page| {
                let page = *page as u32;
                page >= alias.start && page < alias.end
            }) {
                return self.suppress_session_store(snapshot_slot, "alias_overlap");
            }
        }
        let store_ids: &[u32] = if stored_tokens.is_empty() {
            ids
        } else {
            stored_tokens
        };
        // Under `--session-cache`, `stored_tokens` is always `&ids[..usable]`,
        // so when the caller supplied `ids_arc` (`Live::ids` / `ChatInput::ids`)
        // `store_key_with_salt_shared` slices the exact same prefix with zero
        // copy (bounded by `PrefixTokens::from_arc_prefix`'s 2x slack guard).
        let key_opt = if let Some(arc) = ids_arc {
            store_key_with_salt_shared(
                boot,
                arc,
                reasoning_expected,
                &self.render,
                usable,
                cache_salt,
            )
        } else {
            store_key_with_salt(
                boot,
                store_ids,
                reasoning_expected,
                &self.render,
                usable,
                cache_salt,
            )
        };
        let Some(key) = key_opt else {
            return self.suppress_session_store(snapshot_slot, "key");
        };
        // Each entry owns disjoint ids and a snapshot row. The row's previous
        // owner is an ownership invalidation, not a policy eviction.
        // An **exact-span** store would replace a resident entry with the same
        // token span and no new reusable boundary: the old entry already serves
        // every future turn the new one would. Suppress it instead of churning
        // `replaced` and the ring row (this also covers a repeated full-prefill
        // miss of a conversation whose entry is still exactly as long). A
        // shorter store beside a longer entry is a new boundary a replay of an
        // earlier turn can restore, so it is kept: the old `>=` test hid the
        // shorter checkpoint whenever a later turn's entry was still resident
        // (C4 `omp-05#t2` after `omp-05#t3`). The arm is part of "serves every
        // future turn": a dense store can read either arm's row, while a
        // speculative store needs a speculative-staged span (docs/442 §4.3).
        let store_chain = self.session_cache.then(|| {
            crate::prompt_token_cache::PromptTokenCache::chain_for_mutex(
                &self.prompt_tokens,
                key.prefix.tokens.as_slice(),
                self.page_tokens.max(1),
                key.domain_digest(),
            )
        });
        if self.session_cache && !stored_tokens.is_empty() {
            let redundant = self.resident_chain_index.find_redundant_store_index(
                &self.cached,
                self.page_tokens,
                &key,
                stored_tokens,
                arm,
                store_chain.as_deref(),
            );
            if let Some(index) = redundant {
                // The store is redundant, not the request: the conversation
                // just re-sent a span the resident checkpoint serves. Touch it
                // so the activity window does not retire it as idle.
                self.prefix_seq += 1;
                let seq = self.prefix_seq;
                let mut hit_entry_seq = 0u64;
                self.cached
                    .mutate_metadata_at(index, &mut self.resident_chain_index, |entry| {
                        entry.mark_reused();
                        entry.last_used = seq;
                        entry.last_active_ms = now_ms;
                        hit_entry_seq = entry.seq;
                    });
                self.host_tier.record_prefix_hit(hit_entry_seq);
                return self.suppress_session_store(snapshot_slot, "equal_span");
            }
        }
        let mut released = Vec::new();
        let mut victims = Vec::new();
        let evictions_before = self.prefix_hook.metrics().evictions;
        // A pooled `--session-cache` boot keeps a parent-linked chain: the
        // longest shorter checkpoint of this conversation becomes the parent
        // and this store keeps only the pages after its span. A static-slice
        // session boot and the legacy `--prefix-cache` path have no page ids to
        // share, so they keep one resident copy per lineage and supersede it.
        let chain_store = self.session_cache && self.kv_pool.is_some();
        let mut lineage_positions = Vec::new();
        let mut lineage_saved = Vec::new();
        let pre_len = self.cached.len();
        let pre_ring_id = self.cached.ring_id();
        let pre_overflow_epoch = self.overflow.as_mut().and_then(|tier| {
            tier.reconcile_sync_before_store(&self.cached, self.slot_lo, self.slot_hi)
        });
        let pre_chain_structural_epoch = if chain_store {
            self.resident_chain_index
                .ensure_synced(&self.cached, self.page_tokens);
            Some(self.cached.structural_epoch())
        } else {
            None
        };
        let mut parent_was_reply: Option<(i64, Option<i64>)> = None;
        let mut dropped_prefix_share: Option<ember_core::PageLease> = None;
        let outcome = if chain_store {
            let parent = self.resident_chain_index.find_chain_parent_slot(
                &self.cached,
                self.page_tokens,
                &key,
                store_ids,
                arm,
                store_chain.as_deref(),
            );
            if parent.is_none() && self.resident_chain_index.non_chain_count() > 0 {
                // A lineage with no chain yet (a legacy `--prefix-cache` entry
                // or a test fixture) keeps the one-copy rule: this store's new
                // head replaces it. Chain entries are never superseded, so a
                // conversation's head and every earlier checkpoint survive.
                let positions: Vec<usize> = self
                    .cached
                    .iter()
                    .enumerate()
                    .filter(|(_, entry)| {
                        !entry.in_chain()
                            && same_session_lineage_with_chain(
                                entry,
                                &key,
                                store_ids,
                                store_chain.as_deref(),
                            )
                    })
                    .map(|(index, _)| index)
                    .collect();
                if positions.iter().any(|&index| self.cached[index].in_use) {
                    return self.suppress_session_store(snapshot_slot, "lineage_pinned");
                }
                if !positions.is_empty() {
                    lineage_saved = take_lineage_predecessors(&mut self.cached, &positions);
                    lineage_positions = positions;
                }
            }
            let parent_entry = parent.and_then(|slot| self.cached_entry_by_slot(slot));
            if let Some(entry) = parent_entry.filter(|entry| entry.is_reply()) {
                parent_was_reply = Some((entry.slot, entry.parent_slot()));
            }
            let lease_offset = parent_entry.map_or(0, |entry| entry.stored_pages);
            insert_checkpoint_releasing_with_victims_chain_and_share(
                &mut self.cached,
                self.page_tokens,
                boot.capacity_pages,
                Some(&self.continuations),
                now_ms,
                key,
                snapshot_slot,
                parent,
                page_base,
                page_ids,
                lease,
                lease_offset,
                page_count,
                arm,
                CHECKPOINTS_PER_CONVERSATION,
                &mut self.prefix_seq,
                &mut self.prefix_hook,
                &mut released,
                &mut victims,
                store_chain,
                Some(&mut dropped_prefix_share),
            )
        } else {
            // Move a same-lineage predecessor aside for capacity, but do not
            // drop its lease yet. If the insert is refused the predecessor is
            // put back exactly where it was; a request that had to fall back to
            // a full prefill must not also lose the entry that could have
            // served the next turn. The replacement counters move only on a
            // committed store.
            if self.session_cache && !stored_tokens.is_empty() {
                match session_lineage_predecessors_with_chain(
                    &self.cached,
                    &key,
                    stored_tokens,
                    store_chain.as_deref(),
                ) {
                    Ok(positions) => {
                        if !positions.is_empty() {
                            lineage_saved = take_lineage_predecessors(&mut self.cached, &positions);
                            lineage_positions = positions;
                        }
                    }
                    Err(()) => {
                        return self.suppress_session_store(snapshot_slot, "lineage_pinned");
                    }
                }
            }
            insert_prefix_releasing_at_with_victims_and_chain(
                &mut self.cached,
                self.page_tokens,
                boot.capacity_pages,
                Some(&self.continuations),
                now_ms,
                key,
                snapshot_slot,
                page_base,
                page_ids,
                lease,
                page_count,
                arm,
                &mut self.prefix_seq,
                &mut self.prefix_hook,
                &mut released,
                &mut victims,
                store_chain,
            )
        };
        let stored = outcome == StoreOutcome::Stored;
        // The row account for what this store released under pressure
        // (capacity victims, budget retires, a replaced same-row owner),
        // before the lineage predecessors below join the release list.
        self.note_row_releases(&victims);
        self.note_row_releases(&released);
        if !stored {
            self.note_session_store_suppressed(snapshot_slot, outcome.code());
        }
        if stored {
            if !lineage_saved.is_empty() {
                self.prefix_hook.invalidated(lineage_saved.len() as u64);
                self.metrics.session_replaced += lineage_saved.len() as u64;
                released.append(&mut lineage_saved);
            }
            // Claim the row before clearing the released entries: a same-slot
            // replacement frees the old owner, but this store's entry now names
            // the alias those bytes belong to. Clearing first would zero the
            // row this request just wrote (B4.1).
            //
            // Stamp both `snapshot_pages` and the row-account clocks through
            // `mutate_metadata_at(0, ...)` when the stored entry sits at the
            // front so these metadata-only updates do not bump
            // `structural_epoch`; `notify_push_front` then requires
            // `cached.structural_epoch() == pre_epoch + 1` and fails closed on
            // any unexpected structural mutation inside the insert window.
            let alias = self.snapshot_alias(snapshot_slot);
            if self
                .cached
                .front()
                .is_some_and(|entry| entry.slot == snapshot_slot)
            {
                let alloc_clock = self.ring_alloc_clock;
                let turn_clock = self.turn_clock;
                self.cached
                    .mutate_metadata_at(0, &mut self.resident_chain_index, |entry| {
                        if let Some(alias) = alias {
                            entry.snapshot_pages = alias;
                        }
                        if let Some(link) = entry.link.as_mut() {
                            link.stored_alloc = alloc_clock;
                            link.stored_turns = turn_clock;
                        }
                    });
            } else {
                let alloc_clock = self.ring_alloc_clock;
                let turn_clock = self.turn_clock;
                self.cached.mutate_metadata_by_slot(
                    snapshot_slot,
                    &mut self.resident_chain_index,
                    |entry| {
                        if let Some(alias) = alias {
                            entry.snapshot_pages = alias;
                        }
                        if let Some(link) = entry.link.as_mut() {
                            link.stored_alloc = alloc_clock;
                            link.stored_turns = turn_clock;
                        }
                    },
                );
            }
            let pushed_single_front = released.is_empty()
                && victims.is_empty()
                && lineage_saved.is_empty()
                && self.cached.ring_id() == pre_ring_id
                && self.cached.len() == pre_len + 1
                && self
                    .cached
                    .front()
                    .is_some_and(|entry| entry.slot == snapshot_slot);
            if let Some(pre_structural_epoch) = pre_chain_structural_epoch {
                if pushed_single_front {
                    self.resident_chain_index.on_push_front(
                        &self.cached,
                        self.page_tokens,
                        pre_structural_epoch,
                    );
                }
            }
            if let Some(pre_epoch) = pre_overflow_epoch {
                if pushed_single_front {
                    if let Some(tier) = self.overflow.as_mut() {
                        tier.notify_push_front(
                            &self.cached,
                            self.slot_lo,
                            self.slot_hi,
                            pre_epoch,
                            parent_was_reply,
                        );
                    }
                }
            }
        } else if !lineage_saved.is_empty() {
            restore_lineage_predecessors(&mut self.cached, &lineage_positions, lineage_saved);
        }
        self.park_policy_victims(&mut victims);
        self.clear_released_entries_caused(victims, "capacity");
        self.clear_released_entries_caused(released, "budget");
        if let Some(share) = dropped_prefix_share {
            self.release_leased_pages(share);
        }
        if self.session_cache {
            self.metrics.session_evictions +=
                self.prefix_hook.metrics().evictions - evictions_before;
        }
        if stored {
            self.sync_wide_parked_checkpoints_if_dirty();
        }
        stored
    }

    /// Close a hit and grow its entry along the conversation when the session
    /// ladder captured a later prompt page boundary.
    ///
    /// The entry stays pinned until the request has fully finished (this is the
    /// finalizer). The extension moves the suffix lease's first whole pages
    /// into the entry and makes the request's snapshot row its new state row;
    /// if any check fails the request still completes as a hit at the old span
    /// and the old entry remains exactly as it was. The advertised span is the
    /// new **prompt's** restorable boundary, never the generated answer: the
    /// row at that boundary is the one the ladder's split snapshot wrote, and
    /// `session_boundary` is the last page every replay of this conversation
    /// reproduces.
    ///
    /// `arm` is the arm this request's prefill ran, and the extension stamps
    /// the grown entry with it: the new row is what this request's snapshot
    /// wrote, so it is only what this arm staged (docs/442 §4.3).
    ///
    /// `dense_structural` is true only for a multi-lane prefill that ran the
    /// dense arm (the cohort mask is off); it lets a dense extension re-stamp a
    /// speculative-staged entry so a C4 conversation keeps growing one
    /// checkpoint instead of re-prefilling every turn.
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn prefix_finish_hit_session_with_dense(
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
        dense_structural: bool,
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
            dense_structural,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefix_finish_hit_session_with_dense_and_salt(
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
        dense_structural: bool,
        cache_salt: Option<crate::prefix_cache::CacheSalt>,
    ) -> bool {
        self.prefix_finish_hit_session_inner(
            ticket,
            prefix_len,
            prefix_slot,
            snapshot_slot,
            ids,
            None,
            cache_boundary,
            session_boundary,
            pages,
            lease,
            reasoning_expected,
            has_media,
            arm,
            dense_structural,
            cache_salt,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefix_finish_hit_session_with_dense_and_salt_shared(
        &mut self,
        ticket: Option<Ticket>,
        prefix_len: usize,
        prefix_slot: i64,
        snapshot_slot: i64,
        ids: &std::sync::Arc<Vec<u32>>,
        cache_boundary: usize,
        session_boundary: usize,
        pages: &[i32],
        lease: Option<&mut ember_core::PageLease>,
        reasoning_expected: bool,
        has_media: bool,
        arm: StateArm,
        dense_structural: bool,
        cache_salt: Option<crate::prefix_cache::CacheSalt>,
    ) -> bool {
        self.prefix_finish_hit_session_inner(
            ticket,
            prefix_len,
            prefix_slot,
            snapshot_slot,
            ids.as_slice(),
            Some(ids),
            cache_boundary,
            session_boundary,
            pages,
            lease,
            reasoning_expected,
            has_media,
            arm,
            dense_structural,
            cache_salt,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn prefix_finish_hit_session_inner(
        &mut self,
        ticket: Option<Ticket>,
        prefix_len: usize,
        prefix_slot: i64,
        snapshot_slot: i64,
        ids: &[u32],
        ids_arc: Option<&std::sync::Arc<Vec<u32>>>,
        cache_boundary: usize,
        session_boundary: usize,
        pages: &[i32],
        lease: Option<&mut ember_core::PageLease>,
        reasoning_expected: bool,
        has_media: bool,
        arm: StateArm,
        dense_structural: bool,
        cache_salt: Option<crate::prefix_cache::CacheSalt>,
    ) -> bool {
        // Defence in depth: a media request cannot admit a text prefix, but the
        // extension must not become a second store path if that rule is ever
        // bypassed. The session key has no image/audio identity. An MTP hit
        // grows like any other when its resume ladder snapshotted the new
        // boundary (`mtp_store_boundary`) and the lane owns a pool lease; a
        // static-slice lane has no lease to extend and refuses `not_pooled`.
        let attempted = self.session_cache
            && !has_media
            && cache_boundary > prefix_len
            && self.snapshot_row_storable(snapshot_slot);
        // One O(1) slot lookup serves all three per-hit source predicates
        // below; the single-pass linear fallback preserves exact `.any`/`.find`
        // semantics for an unsynced index or a ring with duplicate slots.
        let (continued_reply, source_chained, source_seq) = match self
            .resident_chain_index
            .try_find_slot_deque_index(&self.cached, prefix_slot)
        {
            Some(Some(index)) => match self.cached.get(index) {
                Some(entry) => (entry.is_reply(), entry.in_chain(), Some(entry.seq)),
                None => (false, false, None),
            },
            Some(None) => (false, false, None),
            None => {
                let mut reply = false;
                let mut chained = false;
                let mut seq = None;
                for entry in self.cached.iter().filter(|e| e.slot == prefix_slot) {
                    reply |= entry.is_reply();
                    chained |= entry.in_chain();
                    seq.get_or_insert(entry.seq);
                }
                (reply, chained, seq)
            }
        };
        let mut extended = false;
        // Fail closed: `extend_prefix_in_place_with_dense` mutates in place
        // without running `precheck_checkpoint_insert` or pushing the child to
        // index 0; only the chain-extension probe branch proves no prior child
        // or duplicate parent slot existed before insertion.
        let mut fold_extra_child = true;
        if attempted {
            let store_span = session_store_span_at(
                ids.len(),
                cache_boundary,
                session_boundary,
                self.page_tokens,
                self.prefix_exact(true),
            );
            // Read the clock before the extension borrows the cache, the
            // sequence and the hook mutably.
            let now_ms = self.cache_now_ms();
            let extension = if self.kv_pool.is_some() {
                match (store_span, self.prefix_boot.as_ref()) {
                    (Some(span), Some(boot)) => {
                        let render = prefix_render(reasoning_expected, &self.render);
                        let alias = self.snapshot_alias(snapshot_slot).unwrap_or(0..0);
                        let mut released = Vec::new();
                        let mut victims = Vec::new();
                        let outcome = if !source_chained || prefix_slot == snapshot_slot {
                            // A non-chain source (the legacy store, or a test
                            // fixture) grows in place exactly as before, and so
                            // does a legacy row-reuse hit: its row was rewritten
                            // and the old checkpoint cannot stay advertised. A
                            // chain hit always takes a fresh row and adds a
                            // child below.
                            self.retire_parked_slot_for_eviction_blocking(prefix_slot);
                            let tokens = ids_arc.map_or_else(
                                || crate::prefix_cache::PrefixTokens::from(&ids[..span]),
                                |arc| {
                                    crate::prefix_cache::PrefixTokens::from_arc_prefix(
                                        std::sync::Arc::clone(arc),
                                        span,
                                    )
                                },
                            );
                            let key = boot.key_with_salt_tokens(tokens, render, cache_salt);
                            let out = extend_prefix_in_place_with_dense(
                                &mut self.cached,
                                self.page_tokens,
                                prefix_slot,
                                snapshot_slot,
                                span,
                                key,
                                pages,
                                lease,
                                alias,
                                boot.capacity_pages,
                                now_ms,
                                arm,
                                dense_structural,
                                &mut self.prefix_seq,
                                &mut released,
                            );
                            if out.extended {
                                if let Some(seq) = source_seq {
                                    self.wide_p2p_hydrated_sources.remove(&seq);
                                }
                            }
                            out
                        } else {
                            // A chain hit with a fresh destination row: add a
                            // child. The parent is the checkpoint this hit
                            // restored; its span must be exactly `prefix_len`,
                            // and the child owns only the pages after it. A
                            // chain head is never moved by this path.
                            let page = self.page_tokens.max(1);
                            let parent_pages = prefix_len / page;
                            let stored_pages = span / page;
                            let tail_tokens = span.saturating_sub(prefix_len);
                            let meta_key = boot.key_with_salt(Vec::new(), render, cache_salt);
                            // Admission already hashed the exact prompt for
                            // this rank. Fetch the prebuilt chain once so both
                            // the equal-span probe below and the exact-prompt
                            // checkpoint insert reuse it without re-locking or
                            // re-hashing.
                            let prompt_chain =
                                self.prompt_tokens.try_lock().ok().and_then(|cache| {
                                    cache.exact_chain(ids, page, meta_key.domain_digest())
                                });
                            // A replay can reach a boundary this cache already
                            // advertises (its first play stored it, or a sibling
                            // session sent the same tokens). Inserting a second
                            // checkpoint at the same span would charge the branch
                            // budget twice and could merge out a boundary the next
                            // replay needs; the existing checkpoint already serves
                            // every later turn, so keep it and release this
                            // request's destination row.
                            let matches_duplicate = |entry: &CachedPrefix| {
                                entry.slot != prefix_slot
                                    && entry.slot != snapshot_slot
                                    && !entry.poisoned
                                    && entry.key.span() == span
                                    && (entry.arm == arm || arm == StateArm::Dense)
                                    && crate::serve::cache::same_session_lineage_with_chain(
                                        entry,
                                        &meta_key,
                                        &ids[..span],
                                        prompt_chain.as_deref(),
                                    )
                            };
                            let mut duplicate = false;
                            let mut indexed_dup_check = false;
                            if stored_pages > 0 {
                                if let Some(target_digest) = prompt_chain
                                    .as_deref()
                                    .filter(|chain| chain.blocks() >= stored_pages)
                                    .map(|chain| &chain.hashes()[stored_pages - 1])
                                {
                                    indexed_dup_check =
                                        self.resident_chain_index.for_each_endpoint_match(
                                            &self.cached,
                                            page,
                                            target_digest,
                                            |idx| {
                                                if !duplicate
                                                    && matches_duplicate(&self.cached[idx])
                                                {
                                                    duplicate = true;
                                                }
                                            },
                                        );
                                }
                            }
                            if !indexed_dup_check {
                                duplicate = self.cached.iter().any(matches_duplicate);
                            }
                            if duplicate {
                                ExtensionOutcome::refused("equal_span")
                            } else {
                                // The lane's window carries the answer tail after
                                // the prompt boundary; the checkpoint names only
                                // its own span.
                                match pages.get(..stored_pages) {
                                    Some(span_pages) => {
                                        let tokens = ids_arc.map_or_else(
                                            || {
                                                crate::prefix_cache::PrefixTokens::from(
                                                    &ids[..span],
                                                )
                                            },
                                            |arc| {
                                                crate::prefix_cache::PrefixTokens::from_arc_prefix(
                                                    std::sync::Arc::clone(arc),
                                                    span,
                                                )
                                            },
                                        );
                                        let key =
                                            boot.key_with_salt_tokens(tokens, render, cache_salt);
                                        let prebuilt_chain =
                                            (span == ids.len()).then_some(prompt_chain).flatten();
                                        let (store_outcome, fold_probe) =
                                            insert_checkpoint_releasing_with_victims_and_chain_fold_probe(
                                                &mut self.cached,
                                                self.page_tokens,
                                                boot.capacity_pages,
                                                Some(&self.continuations),
                                                now_ms,
                                                key,
                                                snapshot_slot,
                                                Some(prefix_slot),
                                                // A pooled source's window is an id list,
                                                // and the hit's own suffix lease starts at
                                                // the parent's span (`compose_pool_window`).
                                                pages.first().map_or(0, |first| i64::from(*first)),
                                                span_pages.to_vec(),
                                                lease,
                                                0,
                                                pages.len(),
                                                arm,
                                                CHECKPOINTS_PER_CONVERSATION,
                                                &mut self.prefix_seq,
                                                &mut self.prefix_hook,
                                                &mut released,
                                                &mut victims,
                                                prebuilt_chain,
                                            );
                                        fold_extra_child = fold_probe;
                                        match store_outcome {
                                            StoreOutcome::Stored => ExtensionOutcome {
                                                extended: true,
                                                pages: stored_pages.saturating_sub(parent_pages),
                                                tokens: tail_tokens,
                                                reason: "extended",
                                            },
                                            other => ExtensionOutcome::refused(other.code()),
                                        }
                                    }
                                    None => ExtensionOutcome::refused("page_window"),
                                }
                            }
                        };
                        // The row account: the pressure this extension's
                        // store released, then the new row's age zero.
                        self.note_row_releases(&victims);
                        self.note_row_releases(&released);
                        if outcome.extended {
                            let alloc_clock = self.ring_alloc_clock;
                            let turn_clock = self.turn_clock;
                            self.cached.mutate_metadata_by_slot(
                                snapshot_slot,
                                &mut self.resident_chain_index,
                                |entry| {
                                    if let Some(link) = entry.link.as_mut() {
                                        link.stored_alloc = alloc_clock;
                                        link.stored_turns = turn_clock;
                                    }
                                },
                            );
                        }
                        let replaced = released.len();
                        self.park_policy_victims(&mut victims);
                        self.clear_released_entries_caused(victims, "capacity");
                        self.clear_released_entries_caused(released, "budget");
                        if replaced > 0 {
                            self.prefix_hook.invalidated(replaced as u64);
                            self.metrics.session_replaced += replaced as u64;
                        }
                        outcome
                    }
                    _ => ExtensionOutcome::refused("identity"),
                }
            } else {
                ExtensionOutcome::refused("not_pooled")
            };
            extended = extension.extended;
            if extension.extended {
                self.metrics.session_extensions += 1;
                self.metrics.session_extension_tokens += extension.tokens as u64;
                self.metrics.session_extension_pages += extension.pages as u64;
            } else {
                self.metrics.session_extension_refusals += 1;
                // A hit that reused its entry's own row (`hit_reuses_entry_row`)
                // had the ladder's split snapshot write that row. If the
                // extension did not commit the same endpoint, the row now
                // holds a longer state than the entry advertises: invalidate
                // instead of leaving an entry whose next restore must be
                // refused. A separate destination row would still hold the
                // entry's old endpoint, so a non-reuse hit is not flagged and
                // the helper is a no-op for it.
                self.invalidate_reused_row(
                    prefix_slot,
                    snapshot_slot,
                    "its row was reused by a request that did not commit the extension",
                );
            }
        } else if cache_boundary == 0 {
            // A refused split snapshot cleared the boundary (`cache_boundary =
            // 0`) after possibly rewriting the entry's own row. The refusal
            // decision already poisoned such an entry; this call is the
            // fail-closed backstop for a lane that reached the finalizer
            // without it. `invalidate_prefix_entry` holds a live reader's
            // lease, so the pages return only in the release below, after the
            // lane's last launch. No entry may advertise a row whose endpoint
            // this request never committed.
            self.invalidate_reused_row(
                prefix_slot,
                snapshot_slot,
                "its reused row was refused at the split snapshot",
            );
        }
        self.prefix_finish_hit(ticket, prefix_len, prefix_slot, snapshot_slot);
        if continued_reply && extended && !self.fold_continued_reply(prefix_slot, fold_extra_child)
        {
            // `insert_checkpoint_releasing_with_victims_and_chain` granted `+1`
            // budget expecting `fold_continued_reply` to merge `prefix_slot`
            // into `snapshot_slot` immediately. When `prefix_slot` stayed
            // pinned by another reader (or forked), re-enforce the exact
            // branch budget so this branch does not remain at 17 exact
            // boundaries and cause decode-end `store_reply_row` to skip with
            // `budget`.
            let now_ms = self.cache_now_ms();
            let mut released = Vec::new();
            cache::enforce_branch_budget(
                &mut self.cached,
                snapshot_slot,
                CHECKPOINTS_PER_CONVERSATION,
                now_ms,
                Some(&self.continuations),
                &mut released,
                &mut self.prefix_hook,
            );
            if !released.is_empty() {
                self.note_row_releases(&released);
                let replaced = released.len();
                self.clear_released_entries_caused(released, "budget");
                self.prefix_hook.invalidated(replaced as u64);
                self.metrics.session_replaced += replaced as u64;
            }
        }
        if extended {
            self.sync_wide_parked_checkpoints_if_dirty();
        }
        extended
    }

    /// Drop a source entry whose pages failed their launch-time tag check.
    ///
    /// A tag mismatch means the row's KV provenance is unproven: the entry may
    /// name pages a later lease wrote. Keeping it would make every following
    /// turn restore the same broken span and fail again, so the entry is
    /// removed, or poisoned until its last reader releases (fail closed, never
    /// reuse). The device bytes are deliberately not cleared: a page that
    /// changed owner belongs to that owner now, and a memset would destroy its
    /// live KV. Dropping the entry's lease returns the ids it still owns.
    ///
    /// A live reader still restoring the same prefix keeps the entry (and its
    /// lease) alive: dropping those pages now could let the pool hand them out
    /// under a live launch. Every entry a live lane still reads is marked
    /// `poisoned` instead: no admission may select it again, and the last
    /// reader to release removes it (`retire_poisoned`). Without the mark, two
    /// concurrent same-lineage requests would each see the other pinned, skip
    /// the removal, and keep restoring the same bad row forever. For a hit that
    /// reused its own row, the lane itself is that reader: a refused snapshot
    /// poisons the entry at the decision, but the lane keeps decoding from the
    /// entry's staged pages until its release retires it.
    ///
    /// `reason` names what made the entry unusable in the log line: a page-tag
    /// mismatch, or a restore whose completion row did not report this request's
    /// endpoint (`run_contract`).
    /// Retire and quarantine the Wide P2P peer source checkpoint that populated
    /// `refused_slot` after its local restore was refused, while forgetting
    /// tracking entries for every invalidated member in `entries` so nothing
    /// leaks. Only `member_slot == refused_slot` is quarantined so healthy
    /// shared-head ancestors and unrelated sibling conversations in the same
    /// chain are never falsely quarantined (`c142316`, `rev#10490`).
    fn quarantine_refused_wide_p2p_sources(
        &mut self,
        refused_slot: i64,
        entries: &[(i64, u64)],
        reason: &str,
    ) {
        if self.wide_p2p_hydrated_sources.is_empty() {
            return;
        }
        let dm = self.rank_world_ref().and_then(|w| w.dual_mode_arc());
        for &(local_slot, seq) in entries {
            let Some(src_cid) = self.wide_p2p_hydrated_sources.remove(&seq) else {
                continue;
            };
            if local_slot != refused_slot {
                continue;
            }
            if let Some(dm) = dm.as_ref() {
                if let Some((owner_rank, owner_row)) = dm.retire_refused_parked_checkpoint(src_cid)
                {
                    serve_err!(
                        "[  warn  ] Wide P2P. rank {} quarantined refused peer checkpoint \
                         {src_cid} (owner rank {owner_rank}, row {owner_row:?}) after local \
                         row {local_slot} refused ({reason})",
                        self.rank
                    );
                }
            }
        }
    }

    pub(super) fn invalidate_prefix_entry(&mut self, slot: i64, reason: &str) {
        // A live hit may have rewritten this entry's own state row with its
        // split snapshot. Any invalidation of that entry is a row-reuse
        // invalidation, whether it came from the finalizer, an abort, a
        // refused snapshot or a refused restore: the counter must not claim
        // only the extension-refusal arm.
        let reused = match self
            .resident_chain_index
            .try_find_slot_deque_index(&self.cached, slot)
        {
            Some(index) => index.is_some_and(|index| {
                self.cached
                    .get(index)
                    .is_some_and(|entry| entry.row_reuse_inflight && !entry.poisoned)
            }),
            None => self
                .cached
                .iter()
                .any(|entry| entry.slot == slot && entry.row_reuse_inflight && !entry.poisoned),
        };
        if reused {
            self.metrics.session_row_reuse_invalidations = self
                .metrics
                .session_row_reuse_invalidations
                .saturating_add(1);
        }
        // A checkpoint is only meaningful with its chain: a replay of the
        // first turn needs the head, and a later turn needs every earlier
        // boundary. A rank-local loss of one checkpoint must therefore lose the
        // whole chain, or this rank reports a shorter hit than its peers and the
        // world plan cannot reconcile the two. A head shared by several
        // conversations goes with them: the world then runs the miss on every
        // rank, which is safe and is the same outvote a one-entry cache got.
        let root = chain_root(&self.cached, slot).unwrap_or(slot);
        let members = chain_members(&self.cached, slot);
        // A pinned entry is one some live lane may still read: its lease backs
        // pages that lane staged. Its whole chain is poisoned now (so no
        // admission selects any member), and `retire_poisoned` removes the
        // chain once the last reader releases. Removing now would drop pages
        // under the lane.
        if members.iter().any(|&index| self.cached[index].in_use) {
            let mut marked = 0u64;
            let mut source_keys: Vec<(i64, u64)> = Vec::new();
            for &index in &members {
                let member_slot = self.cached[index].slot;
                let member_seq = self.cached[index].seq;
                self.cached[index].poisoned = true;
                self.trailing_anchor_gate.forget_slot(member_slot);
                source_keys.push((member_slot, member_seq));
                marked += 1;
            }
            self.prefix_seq = self.prefix_seq.wrapping_add(1);
            self.quarantine_refused_wide_p2p_sources(slot, &source_keys, reason);
            // Immediately retire poisoned entries from `DualModeWorldState`'s Wide
            // P2P lookup (`retain_rank_ids` moves any already-pinned entry to
            // `pinned_retired` without blocking, so in-flight peer DMA keeps its
            // pin while no new sibling rank can acquire the poisoned row).
            self.resync_wide_parked_checkpoints();
            serve_err!(
                "[  warn  ] Prefix.  deferred {} entr{} in the chain at row {slot} ({reason}): \
                 a live lane still reads the span; the chain is dropped when the last \
                 reader releases",
                marked,
                if marked == 1 { "y" } else { "ies" }
            );
            return;
        }
        let removed = take_with_descendants(&mut self.cached, |entry| entry.slot == root);
        if !removed.is_empty() {
            let source_keys: Vec<(i64, u64)> = removed.iter().map(|e| (e.slot, e.seq)).collect();
            self.quarantine_refused_wide_p2p_sources(slot, &source_keys, reason);
            self.prefix_hook.invalidated(removed.len() as u64);
            serve_err!(
                "[  warn  ] Prefix.  invalidated {} entr{} in the chain at row {slot}: {reason}",
                removed.len(),
                if removed.len() == 1 { "y" } else { "ies" }
            );
        }
        // Retire every physical snapshot row from `DualModeWorldState` before
        // dropping KV leases so a sibling rank's BAR1 P2P DMA cannot observe
        // recycled pages or snapshot state mid-copy.
        self.retire_p2p_pinned_entries(&removed);
        // Not cleared (the bytes may belong to a new owner), but released.
        self.note_reply_releases(&removed, "invalidated");
        let replies = removed.iter().filter(|entry| entry.is_reply()).count();
        if replies > 0 {
            self.prefix_hook.reply_released(replies as u64);
        }
        drop(removed);
    }
}

#[cfg(test)]
mod row5_visibility_tests {
    use std::collections::BTreeSet;
    use std::sync::Arc;
    use std::time::Duration;

    use ember_core::{EpCodec, EpExpertLayout, PagePool, ParallelismContract};

    use super::*;
    use crate::dual_mode::p2p_transfer::WidePeerHydrationPolicy;
    use crate::dual_mode::transfer::{PeerMemoryTable, PeerRankMemory, PeerRowPool};
    use crate::dual_mode::{DualModeObservation, ExecutionMode};
    use crate::prefix_cache::CacheSalt;
    use crate::rank_group::RankWorld;
    use crate::serve::reply_continue::ReplyTurn;
    use crate::serve::tests::join_restore_serving;
    use crate::session::KvPlane;
    use crate::session_cache::BlockChain;

    const PAGE_TOKENS: usize = 128;
    const POOL_PAGES: usize = 128;
    const SNAP_ROWS: usize = 16;
    const MAX_BATCH: usize = 4;

    fn make_wide_world() -> (Arc<RankWorld>, Arc<PeerMemoryTable>) {
        let world = RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5))
            .expect("4-rank world");
        let contract = ParallelismContract::dp_ep(
            4,
            EpCodec::Mxfp8,
            EpCodec::Mxfp8,
            EpExpertLayout::Interleaved,
            false,
        )
        .expect("dp4")
        .with_dp_ep_narrow_lanes(4)
        .expect("narrow");
        world.install_parallelism(contract).expect("install");
        world.init_dp_ep_router(MAX_BATCH, 4096);
        let dm = world.dual_mode_arc().expect("dual mode");
        let _ = dm.observe_wave(DualModeObservation {
            active_lanes: 32,
            active_fleet_pages: 0,
            pages_per_rank: POOL_PAGES,
            min_peer_free_pages: POOL_PAGES,
            pending_mirror_pages: 0,
        });
        assert_eq!(dm.active_mode(), ExecutionMode::Wide);
        let ranks: Vec<PeerRankMemory> = (0..4)
            .map(|r| {
                let base = ((r + 1) as u64) << 40;
                PeerRankMemory {
                    rank: r,
                    context: (r + 1) as u64,
                    kv_planes: (0..2u64)
                        .map(|p| KvPlane {
                            va: base + (p + 1) * 0x0100_0000,
                            page_bytes: 64,
                            pages: POOL_PAGES as u64,
                            ..Default::default()
                        })
                        .collect(),
                    state_pool: PeerRowPool {
                        base_va: base + 0x2000_0000,
                        row_stride: 128,
                        rows: SNAP_ROWS,
                    },
                    state_block_rows: 1,
                    histogram_pool: None,
                }
            })
            .collect();
        let table = Arc::new(PeerMemoryTable::new(ranks.clone()).expect("peer table"));
        for rm in ranks {
            let _ = dm.register_peer_memory(rm).expect("register peer");
        }
        (world, table)
    }

    fn make_rank_serving(rank: usize, world: &Arc<RankWorld>) -> Serving {
        let mut s = join_restore_serving(PAGE_TOKENS);
        s.rank = rank;
        s.test_world = Some(Arc::clone(world));
        s.max_batch = MAX_BATCH;
        s.kv_pool = Some(PagePool::new(POOL_PAGES));
        if let Some(boot) = s.prefix_boot.as_mut() {
            boot.capacity_pages = Some(POOL_PAGES as u64);
        }
        s.mtp = true;
        s.prefix_cache = true;
        s.session_cache = true;
        s.exact_resume = true;
        s.exact_continue = true;
        crate::serve::tests::declare_restore_graph(&mut s);
        s.contracts.model.graphs.push(ember_core::GraphContract {
            pending_token: Some("request_pending_token".to_string()),
            name: "resume1".to_string(),
            kind: crate::contract_stage::kind::RESUME,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: Vec::new(),
        });
        s.slot_lo = (MAX_BATCH + 1) as i64;
        s.slot_hi = (SNAP_ROWS - 1) as i64;
        s.snapshot_row_lo = s.slot_lo;
        s.next_slot = s.slot_lo;
        s.snapshot_pages = vec![0..0; SNAP_ROWS];
        s.kv_planes = (0..2u64)
            .map(|p| KvPlane {
                va: (((rank + 1) as u64) << 40) + (p + 1) * 0x0100_0000,
                page_bytes: 64,
                pages: POOL_PAGES as u64,
                ..Default::default()
            })
            .collect();
        s
    }

    #[test]
    fn store_prefix_and_session_extension_immediately_publish_to_sibling_wide_p2p() {
        let (world, _table) = make_wide_world();
        let mut r0 = make_rank_serving(0, &world);
        let dm = world.dual_mode_arc().expect("dual mode");
        let geom = dm.transfer_geometry(PAGE_TOKENS);
        let policy = WidePeerHydrationPolicy::default();
        let dm_domain = CacheSalt::dual_mode_domain(None);

        // 1. Store a 16-page (2,048-token) prefix via `store_prefix` on Rank 0
        //    WITHOUT calling `sync_wide_parked_checkpoints_if_dirty` manually.
        let base_prefix: Vec<u32> = (0..(16 * PAGE_TOKENS) as u32).map(|i| 10_000 + i).collect();
        let mut lease0 = Some(r0.kv_pool.as_ref().unwrap().lease(16).expect("lease0"));
        let pages0: Vec<i32> = lease0
            .as_ref()
            .unwrap()
            .pages()
            .iter()
            .map(|&p| p as i32)
            .collect();
        assert!(r0.prefix_store_with_dense(
            &base_prefix,
            base_prefix.len(),
            base_prefix.len(),
            false,
            6,
            i64::from(pages0[0]),
            &pages0,
            lease0.as_mut(),
            16,
            StateArm::Speculative,
            &[],
            false,
            false,
        ));
        assert!(
            dm.has_wide_peer_parked_checkpoints(1),
            "store_prefix must immediately publish parked checkpoint to sibling ranks"
        );

        let mut prompt1 = base_prefix.clone();
        prompt1.extend((0..32u32).map(|i| 500_000 + i));
        let chain1 = BlockChain::new(PAGE_TOKENS, dm_domain, &prompt1);
        let pinned1 = dm
            .acquire_wide_peer_hydration(
                1,
                6,
                chain1.hashes(),
                prompt1.len(),
                Some(&prompt1),
                0,
                &BTreeSet::new(),
                POOL_PAGES,
                geom,
                policy,
                false,
            )
            .expect("acquire1")
            .expect("sibling rank 1 must immediately see Rank 0's store_prefix checkpoint");
        assert_eq!(pinned1.hit_tokens, base_prefix.len());
        assert_eq!(pinned1.saved_tokens, base_prefix.len());
        drop(pinned1);

        // 2. Extend Rank 0's prefix via `prefix_finish_hit_session_with_dense`
        //    to 28 pages (3,584 tokens) WITHOUT manual sync -> Rank 1 must
        //    immediately discover the deeper 3,584-token checkpoint.
        let mut deeper_prefix = base_prefix.clone();
        deeper_prefix.extend((0..(12 * PAGE_TOKENS) as u32).map(|i| 50_000 + i));
        let mut suffix_lease = Some(
            r0.kv_pool
                .as_ref()
                .unwrap()
                .lease(12)
                .expect("suffix lease"),
        );
        let mut all_pages = pages0;
        all_pages.extend(
            suffix_lease
                .as_ref()
                .unwrap()
                .pages()
                .iter()
                .map(|&p| p as i32),
        );
        // Simulate admission pinning slot 6 before finishing the extended hit.
        r0.cached
            .iter_mut()
            .find(|e| e.slot == 6)
            .expect("slot 6")
            .in_use = true;
        assert!(r0.prefix_finish_hit_session_with_dense(
            None,
            base_prefix.len(),
            6,
            7,
            &deeper_prefix,
            deeper_prefix.len(),
            deeper_prefix.len(),
            &all_pages,
            suffix_lease.as_mut(),
            false,
            false,
            StateArm::Speculative,
            false,
        ));

        let mut prompt2 = deeper_prefix.clone();
        prompt2.extend((0..32u32).map(|i| 600_000 + i));
        let chain2 = BlockChain::new(PAGE_TOKENS, dm_domain, &prompt2);
        let pinned2 = dm
            .acquire_wide_peer_hydration(
                1,
                7,
                chain2.hashes(),
                prompt2.len(),
                Some(&prompt2),
                base_prefix.len(),
                &BTreeSet::new(),
                POOL_PAGES,
                geom,
                policy,
                false,
            )
            .expect("acquire2")
            .expect("sibling rank 1 must immediately see Rank 0's extended session checkpoint");
        assert_eq!(pinned2.hit_tokens, deeper_prefix.len());
        assert_eq!(
            pinned2.saved_tokens,
            deeper_prefix.len() - base_prefix.len()
        );
    }

    #[test]
    fn invalidate_prefix_entry_while_in_use_immediately_retires_poisoned_row_from_wide_p2p() {
        let (world, _table) = make_wide_world();
        let mut r0 = make_rank_serving(0, &world);
        let dm = world.dual_mode_arc().expect("dual mode");
        let geom = dm.transfer_geometry(PAGE_TOKENS);
        let policy = WidePeerHydrationPolicy::default();
        let dm_domain = CacheSalt::dual_mode_domain(None);

        let prefix: Vec<u32> = (0..(16 * PAGE_TOKENS) as u32).map(|i| 20_000 + i).collect();
        let mut lease = Some(r0.kv_pool.as_ref().unwrap().lease(16).expect("lease"));
        let pages: Vec<i32> = lease
            .as_ref()
            .unwrap()
            .pages()
            .iter()
            .map(|&p| p as i32)
            .collect();
        assert!(r0.prefix_store_with_dense(
            &prefix,
            prefix.len(),
            prefix.len(),
            false,
            8,
            i64::from(pages[0]),
            &pages,
            lease.as_mut(),
            16,
            StateArm::Speculative,
            &[],
            false,
            false,
        ));
        let mut prompt = prefix.clone();
        prompt.extend((0..32u32).map(|i| 700_000 + i));
        let chain = BlockChain::new(PAGE_TOKENS, dm_domain, &prompt);

        // Sanity: visible before poisoning, and keep an existing peer P2P pin
        // live across `invalidate_prefix_entry` to prove non-blocking retirement
        // (`pinned_retired`) preserves in-flight peer DMA while hiding the row
        // from any new sibling lookup.
        let existing_pin = dm
            .acquire_wide_peer_hydration(
                1,
                8,
                chain.hashes(),
                prompt.len(),
                Some(&prompt),
                0,
                &BTreeSet::new(),
                POOL_PAGES,
                geom,
                policy,
                false,
            )
            .expect("acquire before poison")
            .expect("peer 1 pins before poison");

        // Mark `in_use = true` and poison via `invalidate_prefix_entry`: entry
        // stays deferred locally while its reader drains, MUST NOT deadlock on
        // `existing_pin`, MUST keep `is_slot_p2p_pinned(8)` true for in-flight
        // DMA, and MUST disappear immediately from `DualModeWorldState` so new
        // sibling lookups cannot acquire the poisoned row.
        r0.cached
            .iter_mut()
            .find(|e| e.slot == 8)
            .expect("slot 8")
            .in_use = true;
        r0.invalidate_prefix_entry(8, "test_poison_in_use");
        assert!(r0.cached.iter().any(|e| e.slot == 8 && e.poisoned));
        assert!(
            r0.is_slot_p2p_pinned(8),
            "in-flight peer P2P pin must remain active until DMA completes"
        );
        assert!(
            dm.acquire_wide_peer_hydration(
                2,
                8,
                chain.hashes(),
                prompt.len(),
                Some(&prompt),
                0,
                &BTreeSet::new(),
                POOL_PAGES,
                geom,
                policy,
                false,
            )
            .expect("acquire after poison")
            .is_none(),
            "poisoned in_use entry must be immediately retired from Wide P2P lookup"
        );
        drop(existing_pin);
        assert!(
            !r0.is_slot_p2p_pinned(8),
            "pin must clear once the in-flight peer guard drops"
        );
    }

    #[test]
    fn store_reply_row_immediately_publishes_to_sibling_wide_p2p() {
        let (world, _table) = make_wide_world();
        let mut r0 = make_rank_serving(0, &world);
        let dm = world.dual_mode_arc().expect("dual mode");
        let geom = dm.transfer_geometry(PAGE_TOKENS);
        let policy = WidePeerHydrationPolicy::default();
        let dm_domain = CacheSalt::dual_mode_domain(None);

        // Park parent prompt checkpoint (16 pages = 2,048 tokens) at slot 6.
        let parent_tokens: Vec<u32> = (0..(16 * PAGE_TOKENS) as u32).map(|i| 30_000 + i).collect();
        let mut parent_lease = Some(
            r0.kv_pool
                .as_ref()
                .unwrap()
                .lease(16)
                .expect("parent lease"),
        );
        let parent_pages: Vec<i32> = parent_lease
            .as_ref()
            .unwrap()
            .pages()
            .iter()
            .map(|&p| p as i32)
            .collect();
        assert!(r0.prefix_store_with_dense(
            &parent_tokens,
            parent_tokens.len(),
            parent_tokens.len(),
            false,
            6,
            i64::from(parent_pages[0]),
            &parent_pages,
            parent_lease.as_mut(),
            16,
            StateArm::Speculative,
            &[],
            false,
            false,
        ));

        // Park a 12-page (1,536-token) reply row at slot 9 via `store_reply_row`
        // WITHOUT calling `sync_wide_parked_checkpoints_if_dirty` manually.
        let reply_tokens: Vec<u32> = (0..(12 * PAGE_TOKENS) as u32).map(|i| 90_000 + i).collect();
        let mut full_tokens = parent_tokens.clone();
        full_tokens.extend_from_slice(&reply_tokens);
        let mut reply_lease = r0.kv_pool.as_ref().unwrap().lease(12).expect("reply lease");
        let mut all_pages = parent_pages;
        all_pages.extend(reply_lease.pages().iter().map(|&p| p as i32));
        let turn = ReplyTurn {
            prompt: &parent_tokens,
            reply: &reply_tokens,
            reasoning_expected: false,
            cache_salt: None,
            page_base: i64::from(all_pages[0]),
            pages: &all_pages,
        };
        let plan = r0
            .reply_plan(&turn, parent_tokens.len())
            .expect("reply plan");
        r0.store_reply_row(9, &turn, plan, Some(&mut reply_lease))
            .expect("store_reply_row");

        // Sibling Rank 1 receiving the next turn (parent + reply + user suffix)
        // must immediately match the full 3,584-token reply checkpoint over P2P.
        let mut next_turn = full_tokens.clone();
        next_turn.extend((0..32u32).map(|i| 800_000 + i));
        let chain = BlockChain::new(PAGE_TOKENS, dm_domain, &next_turn);
        let pinned = dm
            .acquire_wide_peer_hydration(
                1,
                9,
                chain.hashes(),
                next_turn.len(),
                Some(&next_turn),
                parent_tokens.len(),
                &BTreeSet::new(),
                POOL_PAGES,
                geom,
                policy,
                false,
            )
            .expect("acquire reply")
            .expect("sibling rank 1 must immediately see Rank 0's store_reply_row checkpoint");
        assert_eq!(pinned.hit_tokens, full_tokens.len());
        assert_eq!(pinned.saved_tokens, reply_tokens.len());
    }

    #[test]
    fn invalidate_refused_hydrated_entry_quarantines_peer_source_in_both_deferred_and_immediate_paths(
    ) {
        for in_use in [true, false] {
            let (world, _table) = make_wide_world();
            let mut r0 = make_rank_serving(0, &world);
            let mut r1 = make_rank_serving(1, &world);
            let dm = world.dual_mode_arc().expect("dual mode");
            let geom = dm.transfer_geometry(PAGE_TOKENS);
            let policy = WidePeerHydrationPolicy::default();
            let dm_domain = CacheSalt::dual_mode_domain(None);

            // Rank 0 parks a 16-page prefix at slot 8 (published immediately to
            // `DualModeWorldState`).
            let prefix: Vec<u32> = (0..(16 * PAGE_TOKENS) as u32)
                .map(|i| 50_000 + i + if in_use { 0 } else { 10_000 })
                .collect();
            let mut lease0 = Some(r0.kv_pool.as_ref().unwrap().lease(16).expect("lease0"));
            let pages0: Vec<i32> = lease0
                .as_ref()
                .unwrap()
                .pages()
                .iter()
                .map(|&p| p as i32)
                .collect();
            assert!(r0.prefix_store_with_dense(
                &prefix,
                prefix.len(),
                prefix.len(),
                false,
                8,
                i64::from(pages0[0]),
                &pages0,
                lease0.as_mut(),
                16,
                StateArm::Speculative,
                &[],
                false,
                false,
            ));

            let mut prompt = prefix.clone();
            prompt.extend((0..32u32).map(|i| 950_000 + i));
            let chain = BlockChain::new(PAGE_TOKENS, dm_domain, &prompt);

            // Rank 1 acquires Rank 0's checkpoint via Wide P2P and installs a
            // local hydrated entry at slot 8 stamped with `src_cid`.
            let acquired = dm
                .acquire_wide_peer_hydration(
                    1,
                    8,
                    chain.hashes(),
                    prompt.len(),
                    Some(&prompt),
                    0,
                    &BTreeSet::new(),
                    POOL_PAGES,
                    geom,
                    policy,
                    false,
                )
                .expect("acquire")
                .expect("Rank 0 source must be visible before refusal");
            let src_cid = acquired.pin.checkpoint_id();
            drop(acquired);

            let mut lease1 = Some(r1.kv_pool.as_ref().unwrap().lease(16).expect("lease1"));
            let pages1: Vec<i32> = lease1
                .as_ref()
                .unwrap()
                .pages()
                .iter()
                .map(|&p| p as i32)
                .collect();
            assert!(r1.prefix_store_with_dense(
                &prefix,
                prefix.len(),
                prefix.len(),
                false,
                8,
                i64::from(pages1[0]),
                &pages1,
                lease1.as_mut(),
                16,
                StateArm::Speculative,
                &[],
                false,
                false,
            ));
            let local_seq = r1
                .cached
                .iter_mut()
                .find(|e| e.slot == 8)
                .map(|e| {
                    e.in_use = in_use;
                    e.seq
                })
                .expect("r1 slot 8");
            r1.wide_p2p_hydrated_sources.insert(local_seq, src_cid);

            // Simulated `restore1` refusal on Rank 1 invalidates slot 8.
            r1.invalidate_prefix_entry(8, "restore1 status 3, error 72");
            assert!(
                !r1.wide_p2p_hydrated_sources.contains_key(&local_seq),
                "source tracking entry must be consumed on invalidation (in_use={in_use})"
            );

            // Even after Rank 0 forces a full resync, neither Rank 1 (Retry #2)
            // nor Rank 2 may re-hydrate the refused Rank 0 checkpoint.
            r0.resync_wide_parked_checkpoints();
            for dst_rank in [1usize, 2usize] {
                assert!(
                    dm.acquire_wide_peer_hydration(
                        dst_rank,
                        8,
                        chain.hashes(),
                        prompt.len(),
                        Some(&prompt),
                        0,
                        &BTreeSet::new(),
                        POOL_PAGES,
                        geom,
                        policy,
                        false,
                    )
                    .expect("retry acquire")
                    .is_none(),
                    "refused peer source must stay quarantined after Rank 0 resync \
                     (dst_rank={dst_rank}, in_use={in_use})"
                );
            }
        }
    }

    #[test]
    fn invalidate_refused_leaf_does_not_quarantine_healthy_shared_ancestor_peer_source() {
        let (world, _table) = make_wide_world();
        let mut r0 = make_rank_serving(0, &world);
        let mut r1 = make_rank_serving(1, &world);
        let mut r2 = make_rank_serving(2, &world);
        let dm = world.dual_mode_arc().expect("dual mode");
        let geom = dm.transfer_geometry(PAGE_TOKENS);
        let policy = WidePeerHydrationPolicy::default();
        let dm_domain = CacheSalt::dual_mode_domain(None);

        // Rank 0 parks a healthy 16-page shared system-prompt head at slot 6.
        let head_tokens: Vec<u32> = (0..(16 * PAGE_TOKENS) as u32).map(|i| 10_000 + i).collect();
        let mut head_lease0 = Some(r0.kv_pool.as_ref().unwrap().lease(16).expect("head lease0"));
        let head_pages0: Vec<i32> = head_lease0
            .as_ref()
            .unwrap()
            .pages()
            .iter()
            .map(|&p| p as i32)
            .collect();
        assert!(r0.prefix_store_with_dense(
            &head_tokens,
            head_tokens.len(),
            head_tokens.len(),
            false,
            6,
            i64::from(head_pages0[0]),
            &head_pages0,
            head_lease0.as_mut(),
            16,
            StateArm::Speculative,
            &[],
            false,
            false,
        ));

        // Rank 2 parks a 28-page leaf extending `head_tokens` at slot 7.
        let mut leaf_tokens = head_tokens.clone();
        leaf_tokens.extend((0..(12 * PAGE_TOKENS) as u32).map(|i| 40_000 + i));
        let mut leaf_lease2 = Some(r2.kv_pool.as_ref().unwrap().lease(28).expect("leaf lease2"));
        let leaf_pages2: Vec<i32> = leaf_lease2
            .as_ref()
            .unwrap()
            .pages()
            .iter()
            .map(|&p| p as i32)
            .collect();
        assert!(r2.prefix_store_with_dense(
            &leaf_tokens,
            leaf_tokens.len(),
            leaf_tokens.len(),
            false,
            7,
            i64::from(leaf_pages2[0]),
            &leaf_pages2,
            leaf_lease2.as_mut(),
            28,
            StateArm::Speculative,
            &[],
            false,
            false,
        ));

        let mut head_probe = head_tokens.clone();
        head_probe.extend((0..32u32).map(|i| 900_000 + i));
        let head_chain = BlockChain::new(PAGE_TOKENS, dm_domain, &head_probe);
        let head_cid = dm
            .acquire_wide_peer_hydration(
                1,
                6,
                head_chain.hashes(),
                head_probe.len(),
                Some(&head_probe),
                0,
                &BTreeSet::new(),
                POOL_PAGES,
                geom,
                policy,
                false,
            )
            .expect("acquire head")
            .expect("head visible")
            .pin
            .checkpoint_id();

        let mut leaf_probe = leaf_tokens.clone();
        leaf_probe.extend((0..32u32).map(|i| 950_000 + i));
        let leaf_chain = BlockChain::new(PAGE_TOKENS, dm_domain, &leaf_probe);
        let leaf_cid = dm
            .acquire_wide_peer_hydration(
                1,
                7,
                leaf_chain.hashes(),
                leaf_probe.len(),
                Some(&leaf_probe),
                0,
                &BTreeSet::new(),
                POOL_PAGES,
                geom,
                policy,
                false,
            )
            .expect("acquire leaf")
            .expect("leaf visible")
            .pin
            .checkpoint_id();
        assert_ne!(head_cid, leaf_cid);

        // Rank 1 holds a chained parent (slot 6, hydrated from Rank 0 `head_cid`)
        // and child (slot 7, hydrated from Rank 2 `leaf_cid`).
        let mut r1_lease = Some(r1.kv_pool.as_ref().unwrap().lease(28).expect("r1 lease"));
        let r1_pages: Vec<i32> = r1_lease
            .as_ref()
            .unwrap()
            .pages()
            .iter()
            .map(|&p| p as i32)
            .collect();
        assert!(r1.prefix_store_with_dense(
            &head_tokens,
            head_tokens.len(),
            head_tokens.len(),
            false,
            6,
            i64::from(r1_pages[0]),
            &r1_pages[..16],
            r1_lease.as_mut(),
            16,
            StateArm::Speculative,
            &[],
            false,
            false,
        ));
        let head_seq = r1
            .cached
            .iter()
            .find(|e| e.slot == 6)
            .expect("r1 parent slot 6")
            .seq;
        r1.wide_p2p_hydrated_sources.insert(head_seq, head_cid);

        // Add slot 7 as a chain child of slot 6 using the remaining 12 pages.
        let boot = r1.prefix_boot.clone().expect("boot");
        let leaf_key = store_key_with_salt(
            &boot,
            &leaf_tokens,
            false,
            &r1.render,
            leaf_tokens.len(),
            None,
        )
        .expect("leaf key");
        let mut released = Vec::new();
        let mut victims = Vec::new();
        let outcome = insert_checkpoint_releasing_with_victims_and_chain(
            &mut r1.cached,
            PAGE_TOKENS,
            boot.capacity_pages,
            Some(&r1.continuations),
            1,
            leaf_key,
            7,
            Some(6),
            i64::from(r1_pages[0]),
            r1_pages,
            r1_lease.as_mut(),
            0,
            28,
            StateArm::Speculative,
            CHECKPOINTS_PER_CONVERSATION,
            &mut r1.prefix_seq,
            &mut r1.prefix_hook,
            &mut released,
            &mut victims,
            None,
        );
        assert!(matches!(outcome, StoreOutcome::Stored));
        let leaf_seq = r1
            .cached
            .front()
            .filter(|e| e.slot == 7)
            .expect("r1 child slot 7")
            .seq;
        r1.wide_p2p_hydrated_sources.insert(leaf_seq, leaf_cid);

        // Refusing the child leaf (slot 7) invalidates the local chain on Rank 1
        // and clears BOTH tracking entries from `wide_p2p_hydrated_sources`, but
        // MUST quarantine ONLY Rank 2's refused `leaf_cid` while leaving Rank 0's
        // healthy shared-head `head_cid` live and hydratable for sibling Rank 3.
        r1.invalidate_prefix_entry(7, "restore1 status 3, error 72");
        assert!(
            r1.wide_p2p_hydrated_sources.is_empty(),
            "all dropped chain members must be removed from wide_p2p_hydrated_sources"
        );
        r2.resync_wide_parked_checkpoints();
        assert!(
            dm.acquire_wide_peer_hydration(
                3,
                7,
                leaf_chain.hashes(),
                leaf_probe.len(),
                Some(&leaf_probe),
                head_tokens.len(),
                &BTreeSet::new(),
                POOL_PAGES,
                geom,
                policy,
                false,
            )
            .expect("acquire quarantined leaf")
            .is_none(),
            "refused leaf peer source (Rank 2) must be quarantined"
        );
        let head_still_live = dm
            .acquire_wide_peer_hydration(
                3,
                6,
                head_chain.hashes(),
                head_probe.len(),
                Some(&head_probe),
                0,
                &BTreeSet::new(),
                POOL_PAGES,
                geom,
                policy,
                false,
            )
            .expect("acquire healthy head")
            .expect("healthy shared-head ancestor (Rank 0) must NOT be falsely quarantined");
        assert_eq!(head_still_live.pin.checkpoint_id(), head_cid);
    }

    #[test]
    fn session_cache_shared_stores_reuse_live_ids_arc_and_enforce_slack_bound() {
        use std::sync::Arc;

        let mut serving = crate::serve::tests::pooled_hit_serving(4, 32);
        serving.session_cache = true;
        let pool = serving.kv_pool.as_ref().expect("kv pool").clone();

        // 1. Cold miss store under `--session-cache` (`stored_tokens` non-empty):
        //    8 tokens (2 whole pages) stored from a 9-token prompt Arc (1 suffix token).
        let root_ids = Arc::new((100u32..109).collect::<Vec<u32>>());
        let mut lease1 = pool.lease(3).expect("lease 3 pages");
        let pages1: Vec<i32> = lease1.pages().iter().map(|&p| p as i32).collect();
        let stored_root = serving.prefix_store_with_dense_and_salt_shared(
            &root_ids,
            8,
            8,
            false,
            1,
            0,
            &pages1,
            Some(&mut lease1),
            pages1.len(),
            StateArm::Dense,
            &[],
            false,
            false,
            None,
        );
        assert!(stored_root, "cold session-cache store must succeed");
        let root_entry = serving
            .cached
            .iter()
            .find(|e| e.slot == 1)
            .expect("root checkpoint resident");
        assert_eq!(root_entry.key.prefix.tokens.as_slice(), &root_ids[..8]);
        assert!(
            root_entry.key.prefix.tokens.shares_arc(&root_ids),
            "cold --session-cache store must share Live::ids Arc with zero copy"
        );

        // 2. Hit extension under `--session-cache` (`prefix_finish_hit_session_with_dense_and_salt_shared`):
        //    12 tokens (3 whole pages) stored from a 13-token prompt Arc extending slot 1 -> slot 2.
        //    Both leaf and chained ancestor share the extended Arc backing buffer.
        let mut child_vec = Vec::with_capacity(13);
        child_vec.extend_from_slice(&root_ids[..8]);
        child_vec.extend(108u32..113);
        let child_ids = Arc::new(child_vec);
        let mut suffix_lease = pool.lease(2).expect("lease 2 suffix pages");
        let mut pages2 = pages1[..2].to_vec();
        pages2.extend(suffix_lease.pages().iter().map(|&p| p as i32));
        serving
            .cached
            .iter_mut()
            .find(|e| e.slot == 1)
            .unwrap()
            .claim_reader();
        let extended = serving.prefix_finish_hit_session_with_dense_and_salt_shared(
            None,
            8,
            1,
            2,
            &child_ids,
            12,
            12,
            &pages2,
            Some(&mut suffix_lease),
            false,
            false,
            StateArm::Dense,
            false,
            None,
        );
        assert!(extended, "hit extension under --session-cache must succeed");
        let leaf_entry = serving
            .cached
            .iter()
            .find(|e| e.slot == 2)
            .expect("leaf checkpoint resident");
        let ancestor_entry = serving
            .cached
            .iter()
            .find(|e| e.slot == 1)
            .expect("ancestor checkpoint still resident");
        assert_eq!(leaf_entry.key.prefix.tokens.as_slice(), &child_ids[..12]);
        assert!(
            leaf_entry.key.prefix.tokens.shares_arc(&child_ids),
            "hit extension under --session-cache must share Live::ids Arc with zero copy"
        );
        assert!(
            ancestor_entry.key.prefix.tokens.shares_arc(&root_ids)
                && !ancestor_entry.key.prefix.tokens.shares_arc(&child_ids),
            "chain root must stay on its own tight Arc rather than pinning a child leaf buffer"
        );

        // 2b. Second hit extension (slot 2 -> slot 3): 16 tokens from a 17-token
        //     prompt Arc. Now interior ancestor slot 2 (`parent == Some(1)`) rebinds
        //     onto `grandchild_ids`, while root slot 1 stays decoupled.
        let mut grandchild_vec = Vec::with_capacity(17);
        grandchild_vec.extend_from_slice(&child_ids[..12]);
        grandchild_vec.extend(112u32..117);
        let grandchild_ids = Arc::new(grandchild_vec);
        let mut suffix_lease3 = pool.lease(2).expect("lease 2 suffix pages");
        let mut pages3 = pages2[..3].to_vec();
        pages3.extend(suffix_lease3.pages().iter().map(|&p| p as i32));
        serving
            .cached
            .iter_mut()
            .find(|e| e.slot == 2)
            .unwrap()
            .claim_reader();
        let extended2 = serving.prefix_finish_hit_session_with_dense_and_salt_shared(
            None,
            12,
            2,
            3,
            &grandchild_ids,
            16,
            16,
            &pages3,
            Some(&mut suffix_lease3),
            false,
            false,
            StateArm::Dense,
            false,
            None,
        );
        assert!(
            extended2,
            "second hit extension under --session-cache must succeed"
        );
        let grandchild_entry = serving
            .cached
            .iter()
            .find(|e| e.slot == 3)
            .expect("grandchild checkpoint resident");
        let interior_entry = serving
            .cached
            .iter()
            .find(|e| e.slot == 2)
            .expect("interior checkpoint still resident");
        let root_after = serving
            .cached
            .iter()
            .find(|e| e.slot == 1)
            .expect("root checkpoint still resident");
        assert!(
            grandchild_entry
                .key
                .prefix
                .tokens
                .shares_arc(&grandchild_ids),
            "grandchild leaf must share its Live::ids Arc with zero copy"
        );
        assert!(
            interior_entry.key.prefix.tokens.shares_arc(&grandchild_ids),
            "non-root interior ancestor must rebind onto the shared grandchild Arc"
        );
        assert!(
            !root_after.key.prefix.tokens.shares_arc(&grandchild_ids),
            "chain root must remain decoupled from grandchild leaf buffer"
        );

        // 3. Oversized slack (> 2x capacity vs usable span): must NOT pin the
        //    oversized backing Vec under `--session-cache`.
        let mut slack_vec = Vec::with_capacity(64);
        slack_vec.extend(500u32..564);
        let slack_ids = Arc::new(slack_vec);
        let mut lease4 = pool.lease(3).expect("lease 3 pages");
        let pages4: Vec<i32> = lease4.pages().iter().map(|&p| p as i32).collect();
        let stored_slack = serving.prefix_store_with_dense_and_salt_shared(
            &slack_ids,
            8,
            8,
            false,
            4,
            0,
            &pages4,
            Some(&mut lease4),
            pages4.len(),
            StateArm::Dense,
            &[],
            false,
            false,
            None,
        );
        assert!(stored_slack, "slack-bounded store must still succeed");
        let slack_entry = serving
            .cached
            .iter()
            .find(|e| e.slot == 4)
            .expect("slack checkpoint resident");
        assert_eq!(slack_entry.key.prefix.tokens.as_slice(), &slack_ids[..8]);
        assert!(
            !slack_entry.key.prefix.tokens.shares_arc(&slack_ids),
            "slack > 2x must copy into a tight buffer rather than pinning an oversized Arc"
        );
    }

    #[test]
    fn chain_hit_equal_span_duplicate_uses_endpoint_index_and_reuses_prompt_chain() {
        use std::sync::Arc;

        let mut serving = crate::serve::tests::pooled_hit_serving(4, 32);
        serving.session_cache = true;
        serving.exact_resume = true;
        crate::serve::tests::declare_restore_graph(&mut serving);
        serving
            .contracts
            .model
            .graphs
            .push(ember_core::GraphContract {
                pending_token: Some("request_pending_token".to_string()),
                name: "resume1".to_string(),
                kind: crate::contract_stage::kind::RESUME,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs: Vec::new(),
            });
        let pool = serving.kv_pool.as_ref().expect("kv pool").clone();
        let boot = serving.prefix_boot.as_ref().expect("boot").clone();
        let render = prefix_render(false, &serving.render);
        let domain = boot.key_with_salt(Vec::new(), render, None).domain_digest();

        // Encode 16 tokens ("abcdefghijklmnop") into `prompt_tokens` and attach
        // its exact BlockChain so `exact_chain` hits on both exact and prefix spans.
        let ids16 = crate::prompt_token_cache::PromptTokenCache::encode_plain_shared(
            &serving.prompt_tokens,
            &serving.tokenizer,
            "abcdefghijklmnop".to_string(),
        )
        .expect("encode 16 tokens");
        assert_eq!(ids16.len(), 16);
        let ids12 = crate::prompt_token_cache::PromptTokenCache::encode_plain_shared(
            &serving.prompt_tokens,
            &serving.tokenizer,
            "abcdefghijkl".to_string(),
        )
        .expect("encode 12 tokens");
        assert_eq!(ids12.len(), 12);
        let chain12 = serving
            .prompt_tokens
            .lock()
            .unwrap()
            .chain_for(&ids12, 4, domain);
        let _chain16 = serving
            .prompt_tokens
            .lock()
            .unwrap()
            .chain_for(&ids16, 4, domain);

        // Seed root at span 8 (slot 1).
        let mut lease1 = pool.lease(2).expect("lease 2");
        let pages1: Vec<i32> = lease1.pages().iter().map(|&p| p as i32).collect();
        assert!(serving.prefix_store_with_dense_and_salt_shared(
            &ids16,
            8,
            8,
            false,
            1,
            0,
            &pages1,
            Some(&mut lease1),
            pages1.len(),
            StateArm::Dense,
            &[],
            false,
            false,
            None,
        ));

        // 1. Non-duplicate exact-span hit extension (slot 1 -> slot 2, span 12 == ids12.len())
        //    must succeed AND reuse the exact prebuilt BlockChain Arc from `prompt_tokens`.
        let mut suffix2 = pool.lease(1).expect("lease 1");
        let mut pages2 = pages1.clone();
        pages2.extend(suffix2.pages().iter().map(|&p| p as i32));
        serving.cached.mutate_metadata_by_slot(
            1,
            &mut serving.resident_chain_index,
            CachedPrefix::claim_reader,
        );
        serving
            .resident_chain_index
            .ensure_synced(&serving.cached, 4);
        assert!(
            serving.prefix_finish_hit_session_with_dense_and_salt_shared(
                None,
                8,
                1,
                2,
                &ids12,
                12,
                12,
                &pages2,
                Some(&mut suffix2),
                false,
                false,
                StateArm::Dense,
                false,
                None,
            )
        );
        let slot2 = serving.cached_entry_by_slot(2).expect("slot 2 stored");
        assert!(
            Arc::ptr_eq(slot2.chain.as_ref().expect("slot 2 chain"), &chain12),
            "exact-span chain hit must reuse prebuilt prompt_tokens BlockChain Arc"
        );

        // 2. Duplicate exact-span hit (slot 1 -> slot 3, span 12 == ids12.len())
        //    with synced index must refuse via indexed endpoint probe ("equal_span").
        serving
            .resident_chain_index
            .ensure_synced(&serving.cached, 4);
        assert!(serving
            .resident_chain_index
            .is_synced_to_ring_for_page(&serving.cached, 4));
        let mut suffix3 = pool.lease(1).expect("lease 1");
        let mut pages3 = pages1.clone();
        pages3.extend(suffix3.pages().iter().map(|&p| p as i32));
        serving.cached.mutate_metadata_by_slot(
            1,
            &mut serving.resident_chain_index,
            CachedPrefix::claim_reader,
        );
        assert!(
            !serving.prefix_finish_hit_session_with_dense_and_salt_shared(
                None,
                8,
                1,
                3,
                &ids12,
                12,
                12,
                &pages3,
                Some(&mut suffix3),
                false,
                false,
                StateArm::Dense,
                false,
                None,
            ),
            "synced endpoint probe must refuse exact-span duplicate"
        );
        assert!(serving.cached_entry_by_slot(3).is_none());

        // 3. Duplicate sub-prompt prefix span (span 12 < ids16.len()) must also
        //    refuse via indexed endpoint probe using `chain16.hashes()[2]`.
        serving
            .resident_chain_index
            .ensure_synced(&serving.cached, 4);
        let mut suffix4 = pool.lease(1).expect("lease 1");
        let mut pages4 = pages1.clone();
        pages4.extend(suffix4.pages().iter().map(|&p| p as i32));
        serving.cached.mutate_metadata_by_slot(
            1,
            &mut serving.resident_chain_index,
            CachedPrefix::claim_reader,
        );
        assert!(
            !serving.prefix_finish_hit_session_with_dense_and_salt_shared(
                None,
                8,
                1,
                4,
                &ids16,
                12,
                12,
                &pages4,
                Some(&mut suffix4),
                false,
                false,
                StateArm::Dense,
                false,
                None,
            ),
            "synced endpoint probe must refuse sub-prompt prefix duplicate"
        );
        assert!(serving.cached_entry_by_slot(4).is_none());

        // 4. Unindexed (chainless) duplicate resident at slot 2 must still be caught
        //    through `unindexed_slots` even when `resident_chain_index` is synced.
        serving
            .cached
            .iter_mut()
            .find(|e| e.slot == 2)
            .expect("slot 2")
            .chain = None;
        serving
            .resident_chain_index
            .ensure_synced(&serving.cached, 4);
        let mut suffix5 = pool.lease(1).expect("lease 1");
        let mut pages5 = pages1.clone();
        pages5.extend(suffix5.pages().iter().map(|&p| p as i32));
        serving.cached.mutate_metadata_by_slot(
            1,
            &mut serving.resident_chain_index,
            CachedPrefix::claim_reader,
        );
        assert!(
            !serving.prefix_finish_hit_session_with_dense_and_salt_shared(
                None,
                8,
                1,
                5,
                &ids12,
                12,
                12,
                &pages5,
                Some(&mut suffix5),
                false,
                false,
                StateArm::Dense,
                false,
                None,
            ),
            "chainless resident in unindexed_slots must still refuse equal_span duplicate"
        );
        assert!(serving.cached_entry_by_slot(5).is_none());
    }
}
