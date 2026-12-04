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
        #[cfg(test)]
        if let Some(now) = self.cache_now_override {
            return now;
        }
        u64::try_from(self.cache_epoch.elapsed().as_millis()).unwrap_or(u64::MAX)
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
    /// default boot's session grew in place. The row's geometry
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
    }

    #[allow(clippy::too_many_arguments)]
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
        // A scratch fallback row is not part of the snapshot ring: it aliases a
        // live lane's state row or sits below the ring. A ring row is usable
        // whether it is KV-aliased (legacy) or dedicated (paged).
        if !self.snapshot_row_in_ring(snapshot_slot) {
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
        // of a cross-rank world). The legacy `--prefix-cache`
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
        let Some(key) = store_key(boot, store_ids, reasoning_expected, &self.render, usable) else {
            return self.suppress_session_store(snapshot_slot, "key");
        };
        if self.session_cache && !stored_tokens.is_empty() {
            let redundant = self.cached.iter().position(|entry| {
                !entry.poisoned
                    && entry.key.span() == stored_tokens.len()
                    && (entry.arm == arm || arm == StateArm::Dense)
                    && same_session_lineage(entry, &key, stored_tokens)
            });
            if let Some(index) = redundant {
                // The store is redundant, not the request: the conversation
                // just re-sent a span the resident checkpoint serves. Touch it
                // so the activity window does not retire it as idle.
                self.prefix_seq += 1;
                self.cached[index].last_used = self.prefix_seq;
                self.cached[index].last_active_ms = now_ms;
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
        let outcome = if chain_store {
            let parent = chain_parent_slot(&self.cached, &key, store_ids, arm);
            if parent.is_none() {
                // A lineage with no chain yet (a legacy `--prefix-cache` entry
                // or a test fixture) keeps the one-copy rule: this store's new
                // head replaces it. Chain entries are never superseded, so a
                // conversation's head and every earlier checkpoint survive.
                let positions: Vec<usize> = self
                    .cached
                    .iter()
                    .enumerate()
                    .filter(|(_, entry)| {
                        !entry.in_chain() && same_session_lineage(entry, &key, store_ids)
                    })
                    .map(|(index, _)| index)
                    .collect();
                if positions.iter().any(|&index| self.cached[index].in_use) {
                    return self.suppress_session_store(snapshot_slot, "lineage_pinned");
                }
                lineage_saved = take_lineage_predecessors(&mut self.cached, &positions);
                lineage_positions = positions;
            }
            let prebuilt_chain = parent.is_none().then(|| {
                self.prompt_tokens
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .chain_for(
                        key.prefix.tokens.as_slice(),
                        self.page_tokens.max(1),
                        key.domain_digest(),
                    )
            });
            let lease_offset = parent
                .and_then(|slot| self.cached.iter().find(|entry| entry.slot == slot))
                .map_or(0, |entry| entry.stored_pages);
            insert_checkpoint_releasing_with_victims_and_chain(
                &mut self.cached,
                self.page_tokens,
                boot.capacity_pages,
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
                prebuilt_chain,
            )
        } else {
            // Move a same-lineage predecessor aside for capacity, but do not
            // drop its lease yet. If the insert is refused the predecessor is
            // put back exactly where it was; a request that had to fall back to
            // a full prefill must not also lose the entry that could have
            // served the next turn. The replacement counters move only on a
            // committed store.
            if self.session_cache && !stored_tokens.is_empty() {
                match session_lineage_predecessors(&self.cached, &key, stored_tokens) {
                    Ok(positions) => {
                        lineage_saved = take_lineage_predecessors(&mut self.cached, &positions);
                        lineage_positions = positions;
                    }
                    Err(()) => {
                        return self.suppress_session_store(snapshot_slot, "lineage_pinned");
                    }
                }
            }
            let prebuilt_chain = self.session_cache.then(|| {
                self.prompt_tokens
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .chain_for(
                        key.prefix.tokens.as_slice(),
                        self.page_tokens.max(1),
                        key.domain_digest(),
                    )
            });
            insert_prefix_releasing_at_with_victims_and_chain(
                &mut self.cached,
                self.page_tokens,
                boot.capacity_pages,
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
                prebuilt_chain,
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
            let alias = self.snapshot_alias(snapshot_slot);
            claim_prefix_snapshot(&mut self.cached, snapshot_slot, alias);
            // The row account's stamps: this checkpoint's age zero is now.
            if let Some(link) = self
                .cached
                .iter_mut()
                .find(|entry| entry.slot == snapshot_slot)
                .and_then(|entry| entry.link.as_mut())
            {
                link.stored_alloc = self.ring_alloc_clock;
                link.stored_turns = self.turn_clock;
            }
        } else {
            restore_lineage_predecessors(&mut self.cached, &lineage_positions, lineage_saved);
        }
        self.park_policy_victims(&mut victims);
        self.clear_released_entries_caused(victims, "capacity");
        self.clear_released_entries_caused(released, "budget");
        if self.session_cache {
            self.metrics.session_evictions +=
                self.prefix_hook.metrics().evictions - evictions_before;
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
    /// wrote, so it is only what this arm staged.
    ///
    /// `dense_structural` is true only for a multi-lane prefill that ran the
    /// dense arm (the cohort mask is off); it lets a dense extension re-stamp a
    /// speculative-staged entry so a C4 conversation keeps growing one
    /// checkpoint instead of re-prefilling every turn.
    #[allow(clippy::too_many_arguments)]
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
        // Defence in depth: a media request cannot admit a text prefix, but the
        // extension must not become a second store path if that rule is ever
        // bypassed. The session key has no image/audio identity. An MTP hit
        // grows like any other when its resume ladder snapshotted the new
        // boundary (`mtp_store_boundary`) and the lane owns a pool lease; a
        // static-slice lane has no lease to extend and refuses `not_pooled`.
        let attempted = self.session_cache
            && !has_media
            && cache_boundary > prefix_len
            && self.snapshot_row_in_ring(snapshot_slot);
        // A hit restored from a reply leaf (`--reply-continue`): once this
        // turn's exact end is its child, the leaf folds into it.
        let continued_reply = self
            .cached
            .iter()
            .any(|entry| entry.slot == prefix_slot && entry.is_reply());
        let mut extended = false;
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
                        let source_chained = self
                            .cached
                            .iter()
                            .any(|entry| entry.slot == prefix_slot && entry.in_chain());
                        let outcome = if !source_chained || prefix_slot == snapshot_slot {
                            // A non-chain source (the legacy store, or a test
                            // fixture) grows in place exactly as before, and so
                            // does a legacy row-reuse hit: its row was rewritten
                            // and the old checkpoint cannot stay advertised. A
                            // chain hit always takes a fresh row and adds a
                            // child below.
                            let key = boot.key(ids[..span].to_vec(), render);
                            extend_prefix_in_place_with_dense(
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
                            )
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
                            let meta_key = boot.key(Vec::new(), render);
                            // A replay can reach a boundary this cache already
                            // advertises (its first play stored it, or a sibling
                            // session sent the same tokens). Inserting a second
                            // checkpoint at the same span would charge the branch
                            // budget twice and could merge out a boundary the next
                            // replay needs; the existing checkpoint already serves
                            // every later turn, so keep it and release this
                            // request's destination row.
                            let duplicate = self.cached.iter().any(|entry| {
                                entry.slot != prefix_slot
                                    && entry.slot != snapshot_slot
                                    && !entry.poisoned
                                    && entry.key.span() == span
                                    && (entry.arm == arm || arm == StateArm::Dense)
                                    && same_session_lineage(entry, &meta_key, &ids[..span])
                            });
                            if duplicate {
                                ExtensionOutcome::refused("equal_span")
                            } else {
                                // The lane's window carries the answer tail after
                                // the prompt boundary; the checkpoint names only
                                // its own span.
                                match pages.get(..stored_pages) {
                                    Some(span_pages) => {
                                        let key = boot.key(ids[..span].to_vec(), render);
                                        match insert_checkpoint_releasing_with_victims(
                                            &mut self.cached,
                                            self.page_tokens,
                                            boot.capacity_pages,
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
                                        ) {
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
                            if let Some(link) = self
                                .cached
                                .iter_mut()
                                .find(|entry| entry.slot == snapshot_slot)
                                .and_then(|entry| entry.link.as_mut())
                            {
                                link.stored_alloc = self.ring_alloc_clock;
                                link.stored_turns = self.turn_clock;
                            }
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
        if continued_reply && extended {
            self.fold_continued_reply(prefix_slot);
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
    pub(super) fn invalidate_prefix_entry(&mut self, slot: i64, reason: &str) {
        // A live hit may have rewritten this entry's own state row with its
        // split snapshot. Any invalidation of that entry is a row-reuse
        // invalidation, whether it came from the finalizer, an abort, a
        // refused snapshot or a refused restore: the counter must not claim
        // only the extension-refusal arm.
        let reused = self
            .cached
            .iter()
            .any(|entry| entry.slot == slot && entry.row_reuse_inflight && !entry.poisoned);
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
            for &index in &members {
                self.cached[index].poisoned = true;
                marked += 1;
            }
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
            self.prefix_hook.invalidated(removed.len() as u64);
            serve_err!(
                "[  warn  ] Prefix.  invalidated {} entr{} in the chain at row {slot}: {reason}",
                removed.len(),
                if removed.len() == 1 { "y" } else { "ies" }
            );
        }
        // Not cleared (the bytes may belong to a new owner), but released.
        self.note_reply_releases(&removed, "invalidated");
        let replies = removed.iter().filter(|entry| entry.is_reply()).count();
        if replies > 0 {
            self.prefix_hook.reply_released(replies as u64);
        }
        drop(removed);
    }
}
