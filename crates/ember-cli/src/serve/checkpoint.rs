//! The persistent checkpoint tier's serving glue: capture one committed
//! checkpoint into the write-behind queue, and restore the longest persisted
//! prefix when admission misses in memory.
//!
//! Capture runs where the checkpoint becomes committed (`prefix_store_with_dense`
//! and the hit finalizer). The device readback is the one part that cannot move
//! off the serving thread: `Session` owns `Rc<Cuda>`, so the D2H copies run
//! where the context is current, exactly as the warm-restart park does. The
//! encoded file, its hash and the directory I/O run on the store's worker
//! thread behind the request; the queue is bounded and a full queue drops the
//! checkpoint (counted) rather than stalling the lane.
//!
//! Restore is a memory-miss path. `restore_persisted_prefix` asks the store for
//! the longest whole-page prefix of the live prompt whose world-level name
//! exists under this boot's binary, KV layout and per-rank shard directory;
//! `checkpoint_file::read` has already rejected and removed a corrupt or
//! truncated file, and the key's rank domain refuses a peer's shard. The record
//! is then admitted through the same body as a warm-restart record
//! ([`Serving::admit_session_record`]): a fresh page lease, a fresh snapshot
//! row, `warm_restart::write_to`, and one cache entry. The ordinary admission
//! scan runs again and turns that entry into a restore hit, so the suffix
//! prefill starts at the persisted span.
//!
//! Every rank of a same-process `--gpus` world writes one shard with the same
//! name: the name is the world package and a chain over the span seeded with it,
//! and the per-rank KV domain rides in the shard's header. The store's identity
//! path still names the running binary and the mapped KV layout, and the layout
//! digest includes the rank and the world degree, so one rank's directory never
//! holds another's shard; the header refuses a shard copied across anyway. The
//! all-shards agreement is the step-0 admission plan's: each rank's restore is a
//! local reservation, and the plan applies it only when every rank reserved the
//! same non-zero span. A rank that dropped its write, restored a shorter file or
//! failed the read reports the miss it actually has, and the plan demotes the
//! request to a full prefill on every rank.
//!
//! Only the dense arm is persisted in this slice. A dense-staged row is
//! restorable by every boot (`ArmReason::DenseCheckpoint` forces the reading
//! lane dense), while a speculative row is only restorable by a lane whose
//! measured arm is speculative, which admission does not know yet.

use super::*;

impl Serving {
    /// The resident-cache lookup admission runs before and after a disk
    /// restore. Rebuilding the derived index here is deliberate: a restored
    /// entry is resident when the second call runs, and a stale index may only
    /// cost a linear scan, never a wrong hit.
    pub(super) fn resident_prefix_lookup(
        &mut self,
        ids: &[u32],
        render: RenderIdentity,
        chain: Option<std::sync::Arc<crate::session_cache::BlockChain>>,
        budget: u32,
        dense_reader: bool,
    ) -> PrefixLookup {
        let mut session_index = self.session_index_view();
        let Some(boot) = self.prefix_boot.as_ref() else {
            return PrefixLookup {
                index: None,
                reason: "identity",
            };
        };
        match session_index.as_mut() {
            Some(index) => admitted_lookup_with_session_for(
                boot,
                &self.cached,
                ids,
                render,
                budget,
                self.page_tokens,
                dense_reader,
                Some(index),
                chain,
            ),
            None => admitted_lookup_for(
                boot,
                &self.cached,
                ids,
                render,
                budget,
                self.page_tokens,
                dense_reader,
            ),
        }
    }

    /// Capture one resident checkpoint and enqueue its file behind the request.
    ///
    /// Called after the store or extension committed `slot`. The entry must be
    /// resident and own an exact pooled id list; a legacy static entry has no
    /// page ids to read and is skipped. `slot` names both the KV span (the
    /// entry's `pages`) and the state row the checkpoint reads.
    pub(super) fn persist_entry(&mut self, slot: i64) {
        let Some(store) = self.checkpoint_store.as_ref() else {
            return;
        };
        if !self.session_cache || self.kv_pool.is_none() {
            return;
        }
        let Some(entry) = self.cached.iter().find(|entry| entry.slot == slot) else {
            return;
        };
        if entry.poisoned || entry.arm != StateArm::Dense || entry.pages.is_empty() {
            return;
        }
        if entry.pages.len() != entry.stored_pages || self.kv_planes.is_empty() {
            return;
        }
        let Some(state_pool) = crate::decode_state::state_pool(&self.s.plan) else {
            return;
        };
        let page_ids: Vec<u32> = entry
            .pages
            .iter()
            .filter_map(|page| u32::try_from(*page).ok())
            .collect();
        if page_ids.len() != entry.stored_pages {
            return;
        }
        let images: Vec<crate::warm_restart::ImageRecord> = entry
            .key
            .prefix
            .images
            .iter()
            .map(|image| crate::warm_restart::ImageRecord {
                start: image.start as u64,
                len: image.len as u64,
                patches: image.image.patches,
                digest: image.image.digest,
            })
            .collect();
        let spec = crate::warm_restart::SessionSpec {
            tokens: entry.key.prefix.tokens.clone(),
            page_tokens: self.page_tokens as u32,
            render_style: entry.key.prefix.render.style,
            thinking: entry.key.prefix.render.thinking,
            images,
            page_count: u32::try_from(entry.page_count).unwrap_or(u32::MAX),
            last_used: self.cache_now_ms(),
            domain_digest: entry.key.domain_digest(),
            page_ids,
        };
        // The snapshot that wrote this row is a launch on the serving stream.
        // `copy_dtoh` is a synchronous null-stream copy, so fence the serving
        // stream first (the warm park does the same) or the readback can race
        // the kernel that produced the row.
        if let Err(error) = self
            .s
            .cuda
            .stream_sync(self.stream)
            .and_then(|()| self.s.cuda.stream_sync(0))
        {
            serve_err!(
                "[  warn  ] Checkpoint. could not fence slot {slot} before its readback: {error:#}"
            );
            return;
        }
        let widths = self.warm_restart_widths();
        let record = {
            let io = CudaParkIo {
                cuda: self.s.cuda.as_ref(),
                planes: &self.kv_planes,
                state_base: state_pool.base,
                state_bytes: state_pool.bytes,
            };
            crate::warm_restart::capture(&io, &spec, &widths, slot)
        };
        let record = match record {
            Ok(record) => record,
            Err(error) => {
                serve_err!("[  warn  ] Checkpoint. could not read slot {slot} back: {error:#}");
                return;
            }
        };
        // The name is world-level, so the store's worker derives the key from
        // this record and the world package: the resident entry chain cannot
        // supply the head, because its domain is this rank's own KV domain
        // (mapped weights plan included). The worker re-derives and validates
        // the record, including its rank domain, before it publishes.
        let Some(package) = self
            .prefix_boot
            .as_ref()
            .map(|boot| boot.world_domain_digest(entry.key.prefix.render))
        else {
            return;
        };
        if store.enqueue(
            package,
            crate::checkpoint_store::arm_code(StateArm::Dense),
            record,
        ) {
            self.metrics.checkpoint_writes += 1;
        } else {
            self.metrics.checkpoint_write_drops += 1;
        }
    }

    /// Restore the longest persisted whole-page prefix of `ids` on a memory
    /// miss, and return whether the cache now holds it.
    ///
    /// The file names encode `(span, world chain head)`, so the lookup probes
    /// page boundaries from the longest down and reads the first file that
    /// validates; a corrupt, peer-rank or foreign-package file is removed by
    /// the store and the next shorter boundary is tried. The world chain is
    /// rebuilt here because the resident chain's domain is per-rank. Any
    /// failure leaves the request on the cold path: a disk tier never refuses
    /// a request.
    pub(super) fn restore_persisted_prefix(
        &mut self,
        ids: &[u32],
        render: RenderIdentity,
        lives: &[Live],
        budget: u32,
    ) -> bool {
        if self.checkpoint_store.is_none()
            || !self.session_cache
            || self.kv_pool.is_none()
            || self.kv_planes.is_empty()
        {
            return false;
        }
        if crate::decode_state::state_pool(&self.s.plan).is_none() {
            return false;
        }
        if self.mtp && !self.prefix_restore_graph_declared() {
            return false;
        }
        let Some(boot) = self.prefix_boot.as_ref() else {
            return false;
        };
        if !boot.complete() {
            return false;
        }
        let package = boot.world_domain_digest(render);
        let rank = boot.key(Vec::new(), render).domain_digest();
        let page = self.page_tokens.max(1);
        let candidates = crate::checkpoint_store::candidate_keys(
            package,
            rank,
            page,
            ids,
            crate::checkpoint_store::arm_code(StateArm::Dense),
        );
        for key in candidates {
            let restored = {
                let Some(store) = self.checkpoint_store.as_ref() else {
                    return false;
                };
                store.lookup(&key)
            };
            let Some(record) = restored else {
                continue;
            };
            let span = usize::try_from(key.span_tokens).unwrap_or(usize::MAX);
            if span == 0 || span > ids.len() || record.tokens != ids[..span] {
                // The chain head matched but the recorded tokens did not: a
                // forged or stale record, never a restore source.
                continue;
            }
            match self.parked_key(&record) {
                Ok(live) if live.domain_digest() == record.domain_digest => {}
                _ => continue,
            }
            let bytes = record.encoded_len();
            match self.admit_session_record(record, StateArm::Dense, lives, Some(ids), budget) {
                Ok(Some(_)) => {
                    self.metrics.checkpoint_restores += 1;
                    self.metrics.checkpoint_restore_bytes += bytes;
                    serve_out!(
                        "[    OK    ] Checkpoint. restored {span} token(s) ({bytes} B) from the \
                         disk tier"
                    );
                    return true;
                }
                Ok(None) => continue,
                Err(error) => {
                    serve_err!(
                        "[  warn  ] Checkpoint. could not restore {span} token(s): {error:#}"
                    );
                    continue;
                }
            }
        }
        false
    }
}
