//! Explicit dead-session KV prefix reclamation (`DELETE /v1/sessions/{id}`).
//!
//! Tracks which resident [`CachedPrefix`] entries (`CachedPrefix::seq`) were
//! published by requests carrying an explicit session header (`X-Session-Id` or
//! `X-Agent-Replay-Session`), optionally scoped by `X-Ember-Cache-Salt`.
//!
//! When an orchestrator (such as an external supervisor on job finish,
//! cancel, failure, or crash) issues `DELETE /v1/sessions/{id}`, Ember peels
//! only that session's idle, unshared tail checkpoints leaf-up, immediately
//! returning both L1 VRAM and L2 Host-VMM KV pages to [`PagePool`] while
//! preserving every shared/forked anchor, live reader, and ancestor still
//! referenced by any sibling session.

use std::collections::{HashMap, HashSet, VecDeque};
use std::io::Write;
use std::sync::Arc;

use crate::prefix_cache::CacheSalt;

use super::{parse_cache_salt_header, percent_decode, CachedPrefix, Job, NetConn, Serving};

/// Stable identity of an explicit client session: its optional cache salt and
/// the trimmed `X-Session-Id` / `X-Agent-Replay-Session` value.
///
/// Carried with parked [`CachedPrefix`] checkpoints in the host tier so
/// `DELETE /v1/sessions/{id}` can reclaim KV that was evicted from VRAM and a
/// host-tier restore re-attaches ownership to the restored resident entry.
pub(crate) type SessionKey = (Option<CacheSalt>, Arc<str>);

/// Return true iff a recorded `candidate` session key belongs to a
/// `DELETE /v1/sessions/{target}` request:
/// - Identical `CacheSalt` namespace (`candidate.0 == target.0`).
/// - Exact match (`candidate == target`) OR plugin-scoped conversation child
///   (`{target}:conv-<id>`).
///
/// Intentionally stays generic without stripping `/<launch>` from
/// `cell/<cell>/<launch>` targets: cancel/relaunch deletes on an ephemeral
/// launch tag therefore leave `cell/<cell>:conv-*` checkpoints warm for
/// resumed conversations, while permanent cleanup on `DELETE /v1/sessions/cell/<cell>`
/// (or generic `DELETE /v1/sessions/<base>`) reclaims all `:conv-*` children.
#[inline]
fn session_name_matches_delete_target(cand: &str, tgt: &str) -> bool {
    if cand == tgt {
        return true;
    }
    cand.strip_prefix(tgt)
        .is_some_and(|suffix| suffix.starts_with(":conv-") && suffix.len() > ":conv-".len())
}

pub(crate) fn session_key_matches_delete_target(
    candidate: &SessionKey,
    target: &SessionKey,
) -> bool {
    candidate.0 == target.0 && session_name_matches_delete_target(&candidate.1, &target.1)
}

type FastSeqMap<V> = HashMap<u64, V, crate::serve::SlotBuildHasher>;
type FastSeqSet = HashSet<u64, crate::serve::SlotBuildHasher>;

/// Per-rank index mapping explicit session keys to the resident
/// [`CachedPrefix::seq`] checkpoints they stored or extended.
///
/// Partitioned by `Option<CacheSalt>` so `DELETE /v1/sessions/{id}` inspects
/// only the matching tenant namespace and returning turns reuse the interned
/// `Arc<str>` key in one lookup without reallocating.
#[derive(Debug, Default)]
pub(crate) struct SessionOwnershipIndex {
    by_salt: HashMap<Option<CacheSalt>, HashMap<Arc<str>, (Arc<str>, Vec<u64>)>>,
    by_seq: FastSeqMap<SessionKey>,
}

impl SessionOwnershipIndex {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Associate resident checkpoint `seq` with `(salt, session)`.
    ///
    /// Empty or whitespace-only session names are ignored. If `seq` was
    /// previously owned under another key (e.g. legacy non-chain in-place
    /// extension), ownership transfers cleanly so `by_seq` stays 1-to-1.
    pub(crate) fn record(&mut self, session: &str, salt: Option<CacheSalt>, seq: u64) {
        let trimmed = session.trim();
        if trimmed.is_empty() || seq == 0 {
            return;
        }
        if let Some(prev_key) = self.by_seq.get(&seq) {
            if prev_key.0 == salt && prev_key.1.as_ref() == trimmed {
                return;
            }
            let prev_key = prev_key.clone();
            self.remove_seq_from_session(&prev_key, seq);
        }
        let sessions = self.by_salt.entry(salt).or_default();
        let owned_name = if let Some((name, seqs)) = sessions.get_mut(trimmed) {
            seqs.push(seq);
            Arc::clone(name)
        } else {
            let name: Arc<str> = Arc::from(trimmed);
            sessions.insert(Arc::clone(&name), (Arc::clone(&name), vec![seq]));
            name
        };
        self.by_seq.insert(seq, (salt, owned_name));
    }

    /// Forget every `seq` belonging to evicted, invalidated, or released
    /// checkpoints so the index never leaks across long-running soaks.
    pub(crate) fn forget_entries(&mut self, entries: &[CachedPrefix]) {
        if self.by_seq.is_empty() || entries.is_empty() {
            return;
        }
        for entry in entries {
            self.forget_seq(entry.seq);
        }
    }

    /// Forget a single checkpoint `seq`.
    pub(crate) fn forget_seq(&mut self, seq: u64) {
        let Some(key) = self.by_seq.remove(&seq) else {
            return;
        };
        self.remove_seq_from_session(&key, seq);
    }

    /// Snapshot the `seq` set currently recorded for `(salt, session)`,
    /// including plugin-scoped `{session}:conv-*` conversation children.
    pub(crate) fn seqs_for(&self, session: &str, salt: Option<CacheSalt>) -> Option<HashSet<u64>> {
        let trimmed = session.trim();
        if trimmed.is_empty() {
            return None;
        }
        let sessions = self.by_salt.get(&salt)?;
        let mut out = HashSet::new();
        for (candidate, (_, seqs)) in sessions {
            if session_name_matches_delete_target(candidate.as_ref(), trimmed) {
                out.extend(seqs.iter().copied());
            }
        }
        (!out.is_empty()).then_some(out)
    }

    /// The owning session key for resident checkpoint `seq`, if tracked.
    pub(crate) fn key_for_seq(&self, seq: u64) -> Option<SessionKey> {
        self.by_seq.get(&seq).cloned()
    }

    /// Prune any `seq` recorded under `(salt, session)` (and matching scoped
    /// children) that is no longer resident in `cached` (for example after an
    /// interior merge or untracked test mutation).
    pub(crate) fn prune_missing_for(
        &mut self,
        session: &str,
        salt: Option<CacheSalt>,
        cached: &VecDeque<CachedPrefix>,
    ) {
        let trimmed = session.trim();
        if trimmed.is_empty() {
            return;
        }
        let Some(sessions) = self.by_salt.get(&salt) else {
            return;
        };
        let matched_seqs: Vec<u64> = sessions
            .iter()
            .filter(|(candidate, _)| {
                session_name_matches_delete_target(candidate.as_ref(), trimmed)
            })
            .flat_map(|(_, (_, seqs))| seqs.iter().copied())
            .collect();
        if matched_seqs.is_empty() {
            return;
        }
        const INLINE_RESIDENT_CHECK_CAP: usize = 16;
        if matched_seqs.len() <= INLINE_RESIDENT_CHECK_CAP {
            let mut present = [false; INLINE_RESIDENT_CHECK_CAP];
            let mut remaining = matched_seqs.len();
            for entry in cached {
                for (slot, &seq) in matched_seqs.iter().enumerate() {
                    if !present[slot] && entry.seq == seq {
                        present[slot] = true;
                        remaining -= 1;
                    }
                }
                if remaining == 0 {
                    return;
                }
            }
            for (slot, &seq) in matched_seqs.iter().enumerate() {
                if !present[slot] {
                    self.forget_seq(seq);
                }
            }
            return;
        }
        let mut resident = FastSeqSet::with_capacity_and_hasher(
            cached.len(),
            crate::serve::SlotBuildHasher::default(),
        );
        resident.extend(cached.iter().map(|entry| entry.seq));
        for seq in matched_seqs {
            if !resident.contains(&seq) {
                self.forget_seq(seq);
            }
        }
    }

    fn remove_seq_from_session(&mut self, key: &SessionKey, seq: u64) {
        let remove_salt = if let Some(sessions) = self.by_salt.get_mut(&key.0) {
            let remove_session = if let Some((_, seqs)) = sessions.get_mut(key.1.as_ref()) {
                if let Some(pos) = seqs.iter().position(|&s| s == seq) {
                    seqs.swap_remove(pos);
                }
                seqs.is_empty()
            } else {
                false
            };
            if remove_session {
                sessions.remove(key.1.as_ref());
            }
            sessions.is_empty()
        } else {
            false
        };
        if remove_salt {
            self.by_salt.remove(&key.0);
        }
    }

    #[cfg(test)]
    pub(crate) fn tracked_seqs(&self) -> usize {
        self.by_seq.len()
    }

    #[cfg(test)]
    pub(crate) fn tracked_sessions(&self) -> usize {
        self.by_salt.values().map(HashMap::len).sum()
    }

    #[cfg(test)]
    pub(crate) fn tracked_salt_buckets(&self) -> usize {
        self.by_salt.len()
    }
}

/// Summary of one `DELETE /v1/sessions/{id}` reclamation pass on a rank.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SessionDeleteOutcome {
    pub(crate) released_entries: usize,
    pub(crate) resident_entries: usize,
    pub(crate) parked_entries: usize,
    pub(crate) pending_entries: usize,
    pub(crate) freed_pages: u64,
}

/// Format a single-line log note for a non-zero `DELETE /v1/sessions/{id}`
/// reclamation, capping long IDs at 128 UTF-8 characters and escaping control
/// characters via `{:?}` so client input cannot forge log lines.
fn format_session_delete_note(rank: usize, id: &str, outcome: SessionDeleteOutcome) -> String {
    const MAX_ID_CHARS: usize = 128;
    let display_id: std::borrow::Cow<'_, str> = match id.char_indices().nth(MAX_ID_CHARS) {
        Some((cut, _)) => std::borrow::Cow::Owned(format!("{}...", &id[..cut])),
        None => std::borrow::Cow::Borrowed(id),
    };
    format!(
        "[  NOTE  ] Session delete. rank={rank} id={display_id:?} entries={} \
         (resident={}, parked={}, pending={}) pages_freed={}",
        outcome.released_entries,
        outcome.resident_entries,
        outcome.parked_entries,
        outcome.pending_entries,
        outcome.freed_pages,
    )
}

/// Peel idle, unshared checkpoints belonging to `owned_seqs` from `cached` in
/// leaf-first order (one reverse-topological wave pass, `O(|cached|)`).
///
/// Safety invariants preserved unconditionally:
/// - Never removes an entry with `in_use`, `shared_readers > 0`, or
///   `row_reuse_inflight`.
/// - Never removes an entry marked `shared_or_forked` (shared system/repo
///   anchors and multi-branch fork points survive sibling deletion).
/// - Never removes an entry while any remaining entry in `cached` names its
///   slot as `parent_slot()` (so children owned by sibling sessions or active
///   readers always keep their entire ancestor chain intact).
///
/// The previous implementation rebuilt the parent-slot set and rescanned the
/// whole ring on every peeling wave, costing `O(|cached| * depth)` on the
/// synchronous `drain_queued_session_deletes` wave-boundary path. This builds
/// `child_count[slot]` and `slot -> indices` once, then peels every leaf wave
/// by decrementing only the removed entries' parents, preserving the exact
/// leaf-first `(wave asc, original index desc)` removal order.
pub(crate) fn take_session_unshared_tail(
    cached: &mut VecDeque<CachedPrefix>,
    owned_seqs: &HashSet<u64>,
) -> Vec<CachedPrefix> {
    if cached.is_empty() || owned_seqs.is_empty() {
        return Vec::new();
    }
    #[derive(Default)]
    struct Slot {
        children: usize,
        first_eligible: Option<usize>,
    }

    let len = cached.len();
    let mut slots = HashMap::<i64, Slot>::with_capacity(len);
    let mut next_alias = vec![None; len];
    for (idx, entry) in cached.iter().enumerate() {
        if owned_seqs.contains(&entry.seq)
            && !entry.in_use
            && entry.shared_readers == 0
            && !entry.row_reuse_inflight
            && !entry.is_shared_or_forked()
        {
            next_alias[idx] = slots
                .entry(entry.slot)
                .or_default()
                .first_eligible
                .replace(idx);
        }
        // Even an ineligible child prevents its parent's entire alias list
        // from becoming a leaf.
        if let Some(parent) = entry.parent_slot() {
            slots.entry(parent).or_default().children += 1;
        }
    }

    // Each slot starts at zero or reaches zero once. Its eligible aliases
    // therefore enter the queue together, exactly once, even for sparse IDs.
    let mut queue = Vec::new();
    let enqueue = |queue: &mut Vec<usize>, slot: &Slot| {
        let mut alias = slot.first_eligible;
        while let Some(idx) = alias {
            queue.push(idx);
            alias = next_alias[idx];
        }
    };
    for slot in slots.values() {
        if slot.children == 0 {
            enqueue(&mut queue, slot);
        }
    }
    if queue.is_empty() {
        return Vec::new();
    }
    let mut wave = vec![usize::MAX; len];
    let mut ends = Vec::new();
    let mut cursor = 0;
    while cursor < queue.len() {
        let end = queue.len();
        while cursor < end {
            let idx = queue[cursor];
            cursor += 1;
            wave[idx] = ends.len();
            if let Some(parent) = cached[idx].parent_slot() {
                let slot = slots.get_mut(&parent).expect("counted parent");
                slot.children -= 1;
                if slot.children == 0 {
                    enqueue(&mut queue, slot);
                }
            }
        }
        ends.push(end);
    }

    // Reuse the queue for the removal permutation. Counting down from
    // each wave's exclusive end gives descending original index within it.
    let mut removed = Vec::with_capacity(queue.len());
    for w in wave {
        let entry = cached.pop_front().expect("one pass over the original ring");
        if w == usize::MAX {
            cached.push_back(entry);
        } else {
            ends[w] -= 1;
            queue[removed.len()] = ends[w];
            removed.push(entry);
        }
    }
    // Every swap fixes at least one destination. Survivors never leave the
    // original deque allocation and retain their relative order.
    for i in 0..queue.len() {
        while queue[i] != i {
            let dest = queue[i];
            removed.swap(i, dest);
            queue.swap(i, dest);
        }
    }
    removed
}

/// Whether an untagged job can be answered safely between active decode rounds
/// without entering GPU wave/batch admission.
///
/// Never pulls a wave-tagged lane out of its world-agreed delivery group,
/// never pulls a DP-EP join or barrier sentinel, and never pulls a generation
/// route (`POST /v1/chat/completions`, `/v1/completions`, `/v1/messages`,
/// `/v1/responses`, `/api/chat`, `/api/generate`). Every remaining request is
/// pure CPU/metadata/store control or an immediate HTTP error (400/401/404/405/
/// CORS) and must not starve behind a long-running continuous TP or DP-EP epoch.
pub(super) fn is_mid_epoch_control_job(job: &Job) -> bool {
    if job.wave.is_some() {
        return false;
    }
    let Some((method, path, _, headers)) = job.request.as_ref() else {
        return false;
    };
    if super::dp_ep_wave::dp_ep_join_epoch(headers).is_some() {
        return false;
    }
    let route = path.split('?').next().unwrap_or(path);
    if method == "POST" && route == super::dp_ep_wave::DP_EP_BARRIER_PATH {
        return false;
    }
    !super::generation_route(method, route)
}

/// Write the empty-body `204 No Content` (released) or `404 Not Found`
/// (unknown / nothing releasable) reply for `DELETE /v1/sessions/{id}`.
pub(crate) fn write_session_delete_reply(conn: &mut NetConn, released: bool) {
    let status = if released {
        "204 No Content"
    } else {
        "404 Not Found"
    };
    let cors = conn.cors_block();
    let response =
        format!("HTTP/1.1 {status}\r\nContent-Length: 0\r\nConnection: close\r\n{cors}\r\n");
    conn.mark_started();
    if let Err(e) = conn.stream.write_all(response.as_bytes()) {
        serve_err!("[  warn  ] client left before DELETE /v1/sessions reply: {e}");
    }
}

impl Serving {
    /// Record that the checkpoint currently residing at `slot` was stored or
    /// extended by `session` under `salt`.
    pub(crate) fn note_session_slot(
        &mut self,
        session: Option<&str>,
        salt: Option<CacheSalt>,
        slot: i64,
    ) {
        let Some(session) = session.map(str::trim).filter(|s| !s.is_empty()) else {
            return;
        };
        if slot < 0 {
            return;
        }
        if let Some(seq) = self.cached_entry_by_slot(slot).map(|entry| entry.seq) {
            self.session_owners.record(session, salt, seq);
        }
    }

    /// Reclaim all idle, unshared tail checkpoints owned by `(salt, session_id)`
    /// immediately, returning their L1 VRAM and L2 Host-VMM leases to `PagePool`
    /// without parking them into host overflow.
    pub(crate) fn release_session_prefix(
        &mut self,
        session_id: &str,
        salt: Option<CacheSalt>,
    ) -> SessionDeleteOutcome {
        let trimmed = session_id.trim();
        if trimmed.is_empty() {
            return SessionDeleteOutcome::default();
        }
        // Purge any cross-session FleetCorpusSa windows tagged with this
        // tenant salt immediately so deleted sessions' outputs cannot linger
        // in speculative drafting.
        if self
            .mtp_split_depth
            .sa_tail
            .purge_fleet_corpus_for_salt(salt)
            > 0
        {
            self.sync_sa_tail_memory_metrics();
        }
        let key: SessionKey = (salt, Arc::from(trimmed));
        // One pinned-anchor snapshot vetoes both delete surfaces: resident
        // leaves and parked host images. A pinned entry and every alias sharing
        // its slot keep their ownership; remaining child edges already block
        // ancestor peeling in `take_session_unshared_tail`.
        let pins = self
            .continuations
            .snapshot_pinned_anchors(self.cache_now_ms());
        let pin_ctx =
            crate::serve::cache::EvictionContext::default().with_pinned_anchors(pins.as_deref());
        let mut owned_seqs = self.session_owners.seqs_for(trimmed, salt);
        let _ = self
            .host_tier
            .abort_session_prepark(&key, owned_seqs.as_ref(), &pin_ctx);
        let pending_entries = self.abort_deleted_session_pending(&key, &pin_ctx);
        // Purge first: only surviving deltas should veto a resident deletion.
        // A parked-only session has no resident ownership set at all.
        let (purged_entries, purged_pages) = self.host_tier.purge_session_with_ctx(&key, &pin_ctx);
        let removed = if let Some(seqs) = owned_seqs.as_mut() {
            let mut protected = HashSet::new();
            if pins.is_some() {
                protected.extend(
                    self.cached
                        .iter()
                        .filter(|entry| pin_ctx.is_pinned(entry))
                        .map(|entry| entry.slot),
                );
            }
            self.protect_session_delta_bases(&mut protected);
            if !protected.is_empty() {
                for entry in &self.cached {
                    if protected.contains(&entry.slot) {
                        seqs.remove(&entry.seq);
                    }
                }
            }
            take_session_unshared_tail(&mut self.cached, seqs)
        } else {
            Vec::new()
        };
        if removed.is_empty() && purged_entries == 0 && pending_entries == 0 {
            self.session_owners
                .prune_missing_for(trimmed, salt, &self.cached);
            return SessionDeleteOutcome::default();
        }
        let removed_count = removed.len();
        let count = removed_count
            .saturating_add(purged_entries)
            .saturating_add(pending_entries);
        let page = self.page_tokens.max(1);
        let freed_pages: u64 = removed
            .iter()
            .map(|entry| entry.pages(page))
            .sum::<u64>()
            .saturating_add(purged_pages);
        for _ in 0..removed_count {
            self.prefix_hook.evicted();
        }
        if !removed.is_empty() {
            self.note_reply_releases(&removed, "session_delete");
            self.host_tier.prune_prefix_hits(&removed);
            // Do NOT park deleted session pages into host overflow: explicit
            // deletion signals the caller is done with this branch.
            self.clear_released_entries_sequential_caused(removed, "session_delete");
        }
        self.session_owners
            .prune_missing_for(trimmed, salt, &self.cached);
        self.metrics.session_delete_released =
            self.metrics.session_delete_released.saturating_add(1);
        self.metrics.session_delete_entries = self
            .metrics
            .session_delete_entries
            .saturating_add(count as u64);
        self.metrics.session_delete_pages_freed = self
            .metrics
            .session_delete_pages_freed
            .saturating_add(freed_pages);
        SessionDeleteOutcome {
            released_entries: count,
            resident_entries: removed_count,
            parked_entries: purged_entries,
            pending_entries,
            freed_pages,
        }
    }

    /// Execute the `DELETE /v1/sessions/{id}` handler body after route, CORS,
    /// poison, and auth gates have passed.
    pub(crate) fn handle_session_delete_route(
        &mut self,
        conn: &mut NetConn,
        path: &str,
        headers: &str,
    ) {
        let raw_id = path.strip_prefix("/v1/sessions/").unwrap_or("");
        let id = percent_decode(raw_id);
        let salt = parse_cache_salt_header(headers);
        let outcome = self.release_session_prefix(&id, salt);
        if outcome.released_entries > 0 {
            serve_out!("{}", format_session_delete_note(self.rank, &id, outcome));
        }
        write_session_delete_reply(conn, outcome.released_entries > 0);
    }

    /// Drain untagged non-generation requests (session deletes, continuation
    /// CRUD, files, token counts, digest, CORS preflight, and any direct-rank
    /// 404/405) in queue order between active decode rounds. Without this,
    /// non-generation routes that bypass `serve/front.rs` starve for the entire
    /// lifetime of a continuous DP-EP epoch.
    pub(super) fn drain_queued_cache_controls(
        &mut self,
        queue: &mut crate::admission::Queue<Job>,
    ) -> usize {
        // `Queue::is_empty` is `#[cfg(test)]`-only; avoid `clippy::len_zero`.
        let queued = queue.len();
        if queued == 0 {
            return 0;
        }
        let controls = queue.take_matching(is_mid_epoch_control_job);
        let count = controls.len();
        for (_, job) in controls {
            self.dispatch_control_job(job);
        }
        count
    }

    /// Use the normal HTTP gates without resetting the active wave's launch
    /// fingerprint or graph. Dropping the job returns its pending permit.
    pub(super) fn dispatch_control_job(&mut self, job: Job) {
        let (method, path, body, headers) = job.request.expect("selected control has a request");
        let mut conn = NetConn::new(job.stream);
        if let Err(err) = self.handle_request(
            &mut conn,
            method,
            path,
            body,
            headers,
            Some(job.enqueued_at),
        ) {
            serve_err!("[  warn  ] mid-epoch cache control failed: {err:#}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prefix_cache::{PackageIdentity, RenderIdentity, StateArm};
    use crate::serve::api_keys::ApiKeys;
    use crate::serve::cache::ChainLink;
    use ember_core::kv_hygiene::KvHygiene;
    use ember_core::page_pool::{PageAllocPolicy, PagePool};

    fn test_identity(tokens: Vec<u32>, salt: Option<CacheSalt>) -> PackageIdentity {
        let boot = crate::serve::tests::test_boot(0x11, 4);
        boot.key_with_salt(
            tokens,
            RenderIdentity {
                style: 0,
                thinking: false,
            },
            salt,
        )
    }

    fn make_entry(
        pool: &PagePool,
        slot: i64,
        parent: Option<i64>,
        seq: u64,
        total_pages: usize,
        delta_pages: usize,
        shared_or_forked: bool,
        in_use: bool,
        reply: bool,
        salt: Option<CacheSalt>,
    ) -> CachedPrefix {
        let lease = pool.lease(delta_pages).expect("test page lease");
        let mut pages = vec![0i32; total_pages.saturating_sub(delta_pages)];
        pages.extend(lease.pages().iter().map(|&p| p as i32));
        CachedPrefix {
            key: test_identity(vec![1u32; total_pages * 4], salt),
            slot,
            page_base: pages.first().copied().map_or(0, i64::from),
            pages,
            lease: Some(lease),
            stored_pages: total_pages,
            page_count: total_pages,
            snapshot_pages: 0..0,
            in_use,
            shared_readers: 0,
            row_reuse_inflight: false,
            poisoned: false,
            host_origin: None,
            writer: None,
            seq,
            last_used: seq,
            last_active_ms: 1_000,
            arm: StateArm::Speculative,
            chain: None,
            link: Some(ChainLink {
                parent,
                reply,
                stored_alloc: 1,
                stored_turns: 1,
                had_child: false,
                shared_or_forked,
                reused: true,
            }),
        }
    }

    /// Previous fixed-point implementation kept as the differential oracle.
    fn legacy_take_session_unshared_tail(
        cached: &mut VecDeque<CachedPrefix>,
        owned_seqs: &HashSet<u64>,
    ) -> Vec<CachedPrefix> {
        if cached.is_empty() || owned_seqs.is_empty() {
            return Vec::new();
        }
        let mut removed = Vec::new();
        let mut parents: HashSet<i64> = HashSet::new();
        let mut to_remove: Vec<usize> = Vec::new();
        loop {
            parents.clear();
            for entry in cached.iter() {
                if let Some(parent) = entry.parent_slot() {
                    parents.insert(parent);
                }
            }
            to_remove.clear();
            for (idx, entry) in cached.iter().enumerate() {
                if owned_seqs.contains(&entry.seq)
                    && !entry.in_use
                    && entry.shared_readers == 0
                    && !entry.row_reuse_inflight
                    && !entry.is_shared_or_forked()
                    && !parents.contains(&entry.slot)
                {
                    to_remove.push(idx);
                }
            }
            if to_remove.is_empty() {
                break;
            }
            for &idx in to_remove.iter().rev() {
                if let Some(entry) = cached.remove(idx) {
                    removed.push(entry);
                }
            }
        }
        removed
    }

    #[derive(Clone, Copy)]
    struct TailCase {
        slot: i64,
        parent: Option<i64>,
        owned: bool,
        shared_or_forked: bool,
        in_use: bool,
        shared_readers: u32,
        row_reuse_inflight: bool,
    }

    fn materialize_tail_case(pool: &PagePool, cases: &[TailCase]) -> VecDeque<CachedPrefix> {
        let mut cached = VecDeque::with_capacity(cases.len());
        for (idx, case) in cases.iter().enumerate() {
            let mut entry = make_entry(
                pool,
                case.slot,
                case.parent,
                idx as u64 + 1,
                4,
                1,
                case.shared_or_forked,
                case.in_use,
                false,
                None,
            );
            entry.shared_readers = case.shared_readers;
            entry.row_reuse_inflight = case.row_reuse_inflight;
            cached.push_back(entry);
        }
        cached
    }

    #[test]
    fn session_tail_peeling_deep_chain_is_linear_and_preserves_leaf_first_order() {
        let depth = 512i64;
        let pool = PagePool::new(depth as usize + 8);
        let cases: Vec<TailCase> = (0..depth)
            .map(|i| TailCase {
                slot: i + 1,
                parent: (i > 0).then_some(i),
                owned: true,
                shared_or_forked: false,
                in_use: false,
                shared_readers: 0,
                row_reuse_inflight: false,
            })
            .collect();
        let mut cached = materialize_tail_case(&pool, &cases);
        let owned: HashSet<u64> = (1..=depth as u64).collect();
        let removed = take_session_unshared_tail(&mut cached, &owned);
        let removed_slots: Vec<i64> = removed.iter().map(|entry| entry.slot).collect();
        let expected: Vec<i64> = (1..=depth).rev().collect();
        assert_eq!(removed_slots, expected);
        assert!(cached.is_empty());
        drop(removed);
        assert_eq!(pool.in_use(), 0);
    }

    #[test]
    fn session_tail_peeling_interleaves_waves_and_aliases_in_a_wrapped_ring() {
        let pool = PagePool::new(32);
        let mut ring = VecDeque::with_capacity(16);
        let layout = [
            (10, None),
            (30, Some(20)),
            (20, Some(10)),
            (40, None),
            (20, Some(10)),
            (50, Some(40)),
            (60, None),
            (70, None),
        ];
        let entry = |i: usize| {
            let (slot, parent) = layout[i];
            make_entry(
                &pool,
                slot,
                parent,
                i as u64 + 1,
                4,
                1,
                false,
                false,
                false,
                None,
            )
        };
        ring.extend((3..layout.len()).map(entry));
        for i in (0..3).rev() {
            ring.push_front(entry(i));
        }
        let owned = HashSet::from([1, 2, 3, 4, 5, 6]);
        let before = ring.capacity();
        let removed = take_session_unshared_tail(&mut ring, &owned);
        assert_eq!(
            removed.iter().map(|e| e.seq).collect::<Vec<_>>(),
            [6, 2, 5, 4, 3, 1]
        );
        assert_eq!(ring.iter().map(|e| e.seq).collect::<Vec<_>>(), [7, 8]);
        assert_eq!(ring.capacity(), before);
    }

    #[test]
    fn session_tail_peeling_differential_matches_fixed_point_oracle() {
        let cases: [Vec<TailCase>; 3] = [
            // Shared root with two sibling leaves, one in-use barrier, and a
            // duplicate slot aliased by two different sequences.
            vec![
                TailCase {
                    slot: 1,
                    parent: None,
                    owned: true,
                    shared_or_forked: true,
                    in_use: false,
                    shared_readers: 0,
                    row_reuse_inflight: false,
                },
                TailCase {
                    slot: 2,
                    parent: Some(1),
                    owned: true,
                    shared_or_forked: false,
                    in_use: false,
                    shared_readers: 0,
                    row_reuse_inflight: false,
                },
                TailCase {
                    slot: 3,
                    parent: Some(2),
                    owned: true,
                    shared_or_forked: false,
                    in_use: false,
                    shared_readers: 0,
                    row_reuse_inflight: false,
                },
                TailCase {
                    slot: 4,
                    parent: Some(1),
                    owned: false,
                    shared_or_forked: false,
                    in_use: false,
                    shared_readers: 0,
                    row_reuse_inflight: false,
                },
                TailCase {
                    slot: 5,
                    parent: Some(3),
                    owned: true,
                    shared_or_forked: false,
                    in_use: false,
                    shared_readers: 1,
                    row_reuse_inflight: false,
                },
                TailCase {
                    slot: 6,
                    parent: Some(3),
                    owned: true,
                    shared_or_forked: false,
                    in_use: true,
                    shared_readers: 0,
                    row_reuse_inflight: false,
                },
                TailCase {
                    slot: 7,
                    parent: Some(6),
                    owned: true,
                    shared_or_forked: false,
                    in_use: false,
                    shared_readers: 0,
                    row_reuse_inflight: false,
                },
                TailCase {
                    slot: 8,
                    parent: Some(6),
                    owned: true,
                    shared_or_forked: false,
                    in_use: false,
                    shared_readers: 0,
                    row_reuse_inflight: true,
                },
            ],
            // Duplicate slot aliases: both entries share slot 10 and stay
            // until every child of slot 10 has been peeled.
            vec![
                TailCase {
                    slot: 10,
                    parent: None,
                    owned: true,
                    shared_or_forked: false,
                    in_use: false,
                    shared_readers: 0,
                    row_reuse_inflight: false,
                },
                TailCase {
                    slot: 10,
                    parent: Some(1),
                    owned: true,
                    shared_or_forked: false,
                    in_use: false,
                    shared_readers: 0,
                    row_reuse_inflight: false,
                },
                TailCase {
                    slot: 11,
                    parent: Some(10),
                    owned: true,
                    shared_or_forked: false,
                    in_use: false,
                    shared_readers: 0,
                    row_reuse_inflight: false,
                },
                TailCase {
                    slot: 12,
                    parent: Some(10),
                    owned: false,
                    shared_or_forked: false,
                    in_use: false,
                    shared_readers: 0,
                    row_reuse_inflight: false,
                },
            ],
            // Self-parent cycle and an unowned child chain are never peeled.
            vec![
                TailCase {
                    slot: 20,
                    parent: Some(20),
                    owned: true,
                    shared_or_forked: false,
                    in_use: false,
                    shared_readers: 0,
                    row_reuse_inflight: false,
                },
                TailCase {
                    slot: 21,
                    parent: Some(20),
                    owned: true,
                    shared_or_forked: false,
                    in_use: false,
                    shared_readers: 0,
                    row_reuse_inflight: false,
                },
                TailCase {
                    slot: 22,
                    parent: None,
                    owned: false,
                    shared_or_forked: false,
                    in_use: false,
                    shared_readers: 0,
                    row_reuse_inflight: false,
                },
            ],
        ];
        let pool = PagePool::new(64);
        for case in &cases {
            let mut actual = materialize_tail_case(&pool, case);
            let mut expected = materialize_tail_case(&pool, case);
            let owned: HashSet<u64> = case
                .iter()
                .enumerate()
                .filter(|(_, c)| c.owned)
                .map(|(idx, _)| idx as u64 + 1)
                .collect();
            let removed = take_session_unshared_tail(&mut actual, &owned);
            let expected_removed = legacy_take_session_unshared_tail(&mut expected, &owned);
            assert_eq!(
                removed.iter().map(|e| e.seq).collect::<Vec<_>>(),
                expected_removed.iter().map(|e| e.seq).collect::<Vec<_>>(),
                "removed order must match the fixed-point oracle"
            );
            assert_eq!(
                actual.iter().map(|e| e.seq).collect::<Vec<_>>(),
                expected.iter().map(|e| e.seq).collect::<Vec<_>>(),
                "remaining ring order must match the fixed-point oracle"
            );
        }
    }

    #[test]
    fn session_delete_peels_private_tail_but_preserves_shared_anchor_and_sibling_branch() {
        let pool = PagePool::new(64);
        let mut cached = VecDeque::new();
        // Shared root (slot 1, seq 1): marked shared_or_forked AND parent of sibling B.
        cached.push_back(make_entry(
            &pool, 1, None, 1, 4, 4, true, false, false, None,
        ));
        // Session A chain: slot 2 (seq 2) -> slot 3 (seq 3) -> slot 4 reply leaf (seq 4).
        cached.push_back(make_entry(
            &pool,
            2,
            Some(1),
            2,
            8,
            4,
            false,
            false,
            false,
            None,
        ));
        cached.push_back(make_entry(
            &pool,
            3,
            Some(2),
            3,
            12,
            4,
            false,
            false,
            false,
            None,
        ));
        cached.push_back(make_entry(
            &pool,
            4,
            Some(3),
            4,
            14,
            2,
            false,
            false,
            true,
            None,
        ));
        // Sibling B branch under shared root: slot 5 (seq 5).
        cached.push_back(make_entry(
            &pool,
            5,
            Some(1),
            5,
            8,
            4,
            false,
            false,
            false,
            None,
        ));

        assert_eq!(pool.in_use(), 18);

        let mut owners = SessionOwnershipIndex::new();
        for seq in [1, 2, 3, 4] {
            owners.record("cell/worker-001/run-0", None, seq);
        }
        owners.record("cell/worker-002/run-0", None, 5);

        let owned = owners
            .seqs_for("cell/worker-001/run-0", None)
            .expect("session A tracked");
        let removed = take_session_unshared_tail(&mut cached, &owned);

        // Must peel A's leaf (4) -> 3 -> 2 in leaf-first order, stopping before shared root 1.
        let removed_slots: Vec<i64> = removed.iter().map(|e| e.slot).collect();
        assert_eq!(removed_slots, vec![4, 3, 2]);
        let remaining_slots: Vec<i64> = cached.iter().map(|e| e.slot).collect();
        assert_eq!(remaining_slots, vec![1, 5]);

        owners.forget_entries(&removed);
        drop(removed);
        // Only shared root (4 pages) + sibling B (4 pages) remain leased.
        assert_eq!(pool.in_use(), 8);
    }

    #[test]
    fn session_delete_skips_in_use_entry_and_its_ancestors() {
        let pool = PagePool::new(64);
        let mut cached = VecDeque::new();
        // Private chain: 10 -> 11 -> 12 (in_use!), plus separate idle sibling leaf 13 under 10.
        cached.push_back(make_entry(
            &pool, 10, None, 10, 4, 4, false, false, false, None,
        ));
        cached.push_back(make_entry(
            &pool,
            11,
            Some(10),
            11,
            8,
            4,
            false,
            false,
            false,
            None,
        ));
        cached.push_back(make_entry(
            &pool,
            12,
            Some(11),
            12,
            12,
            4,
            false,
            true,
            false,
            None,
        ));
        cached.push_back(make_entry(
            &pool,
            13,
            Some(10),
            13,
            6,
            2,
            false,
            false,
            true,
            None,
        ));

        let owned: HashSet<u64> = [10, 11, 12, 13].into_iter().collect();
        let removed = take_session_unshared_tail(&mut cached, &owned);

        // Only idle leaf 13 can go; 12 is in_use so 11 and 10 must remain pinned as its ancestors.
        let removed_slots: Vec<i64> = removed.iter().map(|e| e.slot).collect();
        assert_eq!(removed_slots, vec![13]);
        let remaining_slots: Vec<i64> = cached.iter().map(|e| e.slot).collect();
        assert_eq!(remaining_slots, vec![10, 11, 12]);
    }

    #[test]
    fn session_delete_frees_entire_unshared_private_chain_including_head() {
        let pool = PagePool::new(64);
        let mut cached = VecDeque::new();
        cached.push_back(make_entry(
            &pool, 1, None, 101, 4, 4, false, false, false, None,
        ));
        cached.push_back(make_entry(
            &pool,
            2,
            Some(1),
            102,
            8,
            4,
            false,
            false,
            false,
            None,
        ));
        assert_eq!(pool.in_use(), 8);

        let owned: HashSet<u64> = [101, 102].into_iter().collect();
        let removed = take_session_unshared_tail(&mut cached, &owned);
        assert_eq!(
            removed.iter().map(|e| e.slot).collect::<Vec<_>>(),
            vec![2, 1]
        );
        assert!(cached.is_empty());
        drop(removed);
        assert_eq!(pool.in_use(), 0);
    }

    #[test]
    fn session_ownership_scopes_by_cache_salt_and_cleans_up_on_forget() {
        let salt_a = CacheSalt::from_raw("tenant-a");
        let salt_b = CacheSalt::from_raw("tenant-b");
        let mut owners = SessionOwnershipIndex::new();
        owners.record("shared-id", salt_a, 10);
        owners.record("shared-id", salt_b, 20);
        owners.record("shared-id", None, 30);

        assert_eq!(
            owners.seqs_for("shared-id", salt_a),
            Some(HashSet::from([10]))
        );
        assert_eq!(
            owners.seqs_for("shared-id", salt_b),
            Some(HashSet::from([20]))
        );
        assert_eq!(
            owners.seqs_for("shared-id", None),
            Some(HashSet::from([30]))
        );
        assert_eq!(owners.tracked_sessions(), 3);
        assert_eq!(owners.tracked_seqs(), 3);

        owners.forget_seq(10);
        assert_eq!(owners.seqs_for("shared-id", salt_a), None);
        assert_eq!(owners.tracked_sessions(), 2);
        assert_eq!(owners.tracked_seqs(), 2);
    }

    #[test]
    fn mid_epoch_crud_releases_capacity_and_unblocks_frozen_delta_dispatch() {
        use crate::rank_group::continuation_clock::WorldContinuationClock;
        use crate::serve::continuations::dispatch::{Dispatch, READ_HEADER};
        use crate::serve::continuations::ContinuationStore;
        use crate::serve::{PendingPermit, WaveTag};
        use std::sync::atomic::{AtomicUsize, Ordering};

        static PENDING: AtomicUsize = AtomicUsize::new(0);
        let clock = Arc::new(WorldContinuationClock::new());
        let mut serving = crate::serve::tests::pooled_hit_serving(4, 16);
        serving.continuations = Arc::new(ContinuationStore::new(Some(clock.clone())));
        serving.continuations.register_authority();
        serving.launch_gate_graph = Some("live".into());
        let mut queue = crate::admission::Queue::new();
        let enqueue = |queue: &mut crate::admission::Queue<Job>,
                       method: &str,
                       path: &str,
                       body: &[u8],
                       wave: Option<WaveTag>| {
            let (client, stream) = tcp_pair();
            let now = std::time::Instant::now();
            queue.push(
                now,
                Job {
                    stream,
                    request: Some((method.into(), path.into(), body.to_vec(), String::new())),
                    enqueued_at: now,
                    wave,
                    wave_checked: true,
                    permit: Some(PendingPermit::acquire(&PENDING, 3).unwrap()),
                },
            );
            client
        };
        let _chat = enqueue(&mut queue, "POST", "/v1/chat/completions", b"{}", None);
        let _tagged = enqueue(
            &mut queue,
            "GET",
            "/v1/continuations/root",
            b"",
            Some(WaveTag {
                id: 7,
                lane: 0,
                lanes: 1,
            }),
        );
        let create = enqueue(&mut queue, "POST", "/v1/continuations?live=1",
            br#"{"name":"root","messages":[{"role":"user","content":"repo"}],"pinned":true,"pin_token_ids":[1,2,3,4]}"#, None);
        assert!(PendingPermit::acquire(&PENDING, 3).is_none());

        let (_dispatch, headers) = std::thread::scope(|scope| {
            let crud = clock.lock_crud();
            let delta = scope.spawn(|| {
                let _guard = clock.lock_crud();
                let mut read = Dispatch::Pending("root".into());
                let ticket = read.freeze(&clock, &[], clock.now_ms());
                (read, format!("{READ_HEADER}: {ticket}\r\n"))
            });
            assert_eq!(serving.drain_queued_cache_controls(&mut queue), 1);
            assert!(read_response(create).starts_with("HTTP/1.1 201 Created"));
            assert!(serving.continuations.snapshot_pinned_anchors(0).is_some());
            assert_eq!(PENDING.load(Ordering::SeqCst), 2);
            drop(crud);
            delta.join().unwrap()
        });
        let delete = enqueue(&mut queue, "DELETE", "/v1/continuations/root", b"", None);
        assert_eq!(serving.drain_queued_cache_controls(&mut queue), 1);
        assert!(read_response(delete).starts_with("HTTP/1.1 200 OK"));
        assert!(serving.continuations.snapshot_pinned_anchors(0).is_none());
        assert_eq!(serving.launch_gate_graph.as_deref(), Some("live"));
        assert_eq!(queue.len(), 2);
        let peer = ContinuationStore::new(Some(clock.clone()));
        let mut delta = serde_json::json!({"continuation_id":"root","messages":[{"role":"user","content":"suffix"}]});
        peer.expand_chat_request(
            &mut delta,
            &crate::serve::files::scope(""),
            &headers,
            clock.now_ms(),
        )
        .unwrap();
        assert_eq!(delta["messages"][0]["content"], "repo");
        assert_eq!(delta["messages"][1]["content"], "suffix");
        drop(queue);
        assert_eq!(PENDING.load(Ordering::SeqCst), 0);
    }

    fn tcp_pair() -> (std::net::TcpStream, std::net::TcpStream) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        let client = std::net::TcpStream::connect(addr).expect("connect loopback");
        let (server, _) = listener.accept().expect("accept loopback");
        (client, server)
    }

    fn read_response(mut client: std::net::TcpStream) -> String {
        use std::io::Read as _;
        let _ = client.set_read_timeout(Some(std::time::Duration::from_secs(2)));
        let mut out = String::new();
        let _ = client.read_to_string(&mut out);
        out
    }

    #[test]
    fn http_delete_session_releases_unshared_tail_returns_204_then_404_and_updates_metrics() {
        let mut serving = crate::serve::tests::pooled_hit_serving(4, 16);
        let pool = serving.kv_pool.as_ref().expect("kv pool").clone();

        // Seed shared root (slot 1, seq 1) + private chain for session A (slots 2, 3) + sibling B (slot 4).
        serving.cached.push_back(make_entry(
            &pool, 1, None, 1, 4, 4, true, false, false, None,
        ));
        serving.cached.push_back(make_entry(
            &pool,
            2,
            Some(1),
            2,
            8,
            4,
            false,
            false,
            false,
            None,
        ));
        serving.cached.push_back(make_entry(
            &pool,
            3,
            Some(2),
            3,
            10,
            2,
            false,
            false,
            true,
            None,
        ));
        serving.cached.push_back(make_entry(
            &pool,
            4,
            Some(1),
            4,
            8,
            4,
            false,
            false,
            false,
            None,
        ));
        for slot in [1, 2, 3] {
            serving.note_session_slot(Some("cell/worker-105/run-0"), None, slot);
        }
        serving.note_session_slot(Some("cell/worker-106/run-0"), None, 4);
        assert_eq!(pool.in_use(), 14);

        // 1. DELETE with percent-encoded slashes frees A's tail (slots 3, 2 = 6 pages) and returns 204.
        let (client, server) = tcp_pair();
        let mut conn = NetConn::new(server);
        serving
            .handle_request(
                &mut conn,
                "DELETE".into(),
                "/v1/sessions/cell%2Fworker-105%2Frun-0".into(),
                Vec::new(),
                String::new(),
                None,
            )
            .expect("DELETE session A");
        drop(conn);
        let resp = read_response(client);
        assert!(resp.starts_with("HTTP/1.1 204 No Content\r\n"), "{resp}");
        assert!(resp.contains("Content-Length: 0\r\n"), "{resp}");
        assert_eq!(
            pool.in_use(),
            8,
            "shared root (4) + sibling B (4) stay leased"
        );
        assert_eq!(serving.metrics.session_delete_released, 1);
        assert_eq!(serving.metrics.session_delete_entries, 2);
        assert_eq!(serving.metrics.session_delete_pages_freed, 6);

        // 2. Idempotent repeat DELETE returns 404.
        let (client, server) = tcp_pair();
        let mut conn = NetConn::new(server);
        serving
            .handle_request(
                &mut conn,
                "DELETE".into(),
                "/v1/sessions/cell/worker-105/run-0".into(),
                Vec::new(),
                String::new(),
                None,
            )
            .expect("repeat DELETE session A");
        drop(conn);
        let resp = read_response(client);
        assert!(resp.starts_with("HTTP/1.1 404 Not Found\r\n"), "{resp}");

        // 3. Raw multi-segment DELETE for sibling B frees B (slot 4 = 4 pages) while preserving shared root 1.
        let (client, server) = tcp_pair();
        let mut conn = NetConn::new(server);
        serving
            .handle_request(
                &mut conn,
                "DELETE".into(),
                "/v1/sessions/cell/worker-106/run-0".into(),
                Vec::new(),
                String::new(),
                None,
            )
            .expect("DELETE session B");
        drop(conn);
        let resp = read_response(client);
        assert!(resp.starts_with("HTTP/1.1 204 No Content\r\n"), "{resp}");
        assert_eq!(
            pool.in_use(),
            4,
            "shared_or_forked root survives even after all children leave"
        );
        assert_eq!(serving.metrics.session_delete_released, 2);
        assert_eq!(serving.metrics.session_delete_entries, 3);
        assert_eq!(serving.metrics.session_delete_pages_freed, 10);

        // 4. GET on /v1/sessions/{id} returns 405 Method Not Allowed with Allow: DELETE.
        let (client, server) = tcp_pair();
        let mut conn = NetConn::new(server);
        serving
            .handle_request(
                &mut conn,
                "GET".into(),
                "/v1/sessions/cell/worker-106/run-0".into(),
                Vec::new(),
                String::new(),
                None,
            )
            .expect("GET /v1/sessions returns 405");
        drop(conn);
        let resp = read_response(client);
        assert!(
            resp.starts_with("HTTP/1.1 405 Method Not Allowed\r\n"),
            "{resp}"
        );
        assert!(resp.contains("Allow: DELETE\r\n"), "{resp}");
    }

    #[test]
    fn http_delete_session_reclaims_tiered_vram_and_host_vmm_pages() {
        let mut serving = crate::serve::tests::pooled_hit_serving(4, 16);
        let tiered = PagePool::with_tiers(4, 16, KvHygiene::Off, PageAllocPolicy::Buddy);
        serving.kv_pool = Some(tiered.clone());

        // Shared root fills all 4 L1 VRAM pages; session A spills 6 pages into L2 Host-VMM.
        serving.cached.push_back(make_entry(
            &tiered, 1, None, 1, 4, 4, true, false, false, None,
        ));
        serving.cached.push_back(make_entry(
            &tiered,
            2,
            Some(1),
            2,
            10,
            6,
            false,
            false,
            false,
            None,
        ));
        serving.note_session_slot(Some("cell/tiered/run-0"), None, 1);
        serving.note_session_slot(Some("cell/tiered/run-0"), None, 2);
        let before = tiered.tier_stats();
        assert_eq!(before.vram_in_use, 4);
        assert_eq!(before.host_vmm_in_use, 6);

        let (client, server) = tcp_pair();
        let mut conn = NetConn::new(server);
        serving
            .handle_request(
                &mut conn,
                "DELETE".into(),
                "/v1/sessions/cell/tiered/run-0".into(),
                Vec::new(),
                String::new(),
                None,
            )
            .expect("DELETE tiered session");
        drop(conn);
        let resp = read_response(client);
        assert!(resp.starts_with("HTTP/1.1 204 No Content\r\n"), "{resp}");
        let after = tiered.tier_stats();
        assert_eq!(after.vram_in_use, 4, "shared VRAM root stays pinned");
        assert_eq!(
            after.host_vmm_in_use, 0,
            "L2 Host-VMM tail pages are returned directly to PagePool"
        );
    }

    #[test]
    fn http_delete_session_enforces_bearer_auth_on_protected_lane() {
        let mut serving = crate::serve::tests::pooled_hit_serving(4, 16);
        serving.api_keys = Some(Arc::new(ApiKeys::from_plain("soak-secret")));
        let pool = serving.kv_pool.as_ref().expect("kv pool").clone();
        serving.cached.push_back(make_entry(
            &pool, 2, None, 11, 4, 4, false, false, false, None,
        ));
        serving.note_session_slot(Some("cell/auth/run-0"), None, 2);
        assert_eq!(pool.in_use(), 4);

        // Missing auth -> 401 and pages stay untouched.
        let (client, server) = tcp_pair();
        let mut conn = NetConn::new(server);
        serving
            .handle_request(
                &mut conn,
                "DELETE".into(),
                "/v1/sessions/cell/auth/run-0".into(),
                Vec::new(),
                String::new(),
                None,
            )
            .expect("unauthenticated DELETE");
        drop(conn);
        let resp = read_response(client);
        assert!(resp.starts_with("HTTP/1.1 401 Unauthorized\r\n"), "{resp}");
        assert_eq!(pool.in_use(), 4);

        // Valid bearer auth -> 204 and pages freed.
        let (client, server) = tcp_pair();
        let mut conn = NetConn::new(server);
        serving
            .handle_request(
                &mut conn,
                "DELETE".into(),
                "/v1/sessions/cell/auth/run-0".into(),
                Vec::new(),
                "Authorization: Bearer soak-secret\r\n".into(),
                None,
            )
            .expect("authenticated DELETE");
        drop(conn);
        let resp = read_response(client);
        assert!(resp.starts_with("HTTP/1.1 204 No Content\r\n"), "{resp}");
        assert_eq!(pool.in_use(), 0);
    }

    #[test]
    fn mid_epoch_session_delete_reclaims_without_touching_wave_jobs() {
        let mut serving = crate::serve::tests::pooled_hit_serving(4, 16);
        let pool = serving.kv_pool.as_ref().expect("kv pool").clone();
        serving.cached.push_back(make_entry(
            &pool, 2, None, 20, 4, 4, false, false, false, None,
        ));
        serving.note_session_slot(Some("cell/lab-42/t0"), None, 2);
        assert_eq!(pool.in_use(), 4);

        let mut queue: crate::admission::Queue<Job> = crate::admission::Queue::new();
        let now = std::time::Instant::now();
        // Enqueue an unrelated generation job plus a DELETE /v1/sessions job.
        let (_gen_client, gen_server) = tcp_pair();
        queue.push(
            now,
            Job {
                stream: gen_server,
                request: Some((
                    "POST".into(),
                    "/v1/chat/completions".into(),
                    b"{}".to_vec(),
                    String::new(),
                )),
                enqueued_at: now,
                wave: None,
                wave_checked: false,
                permit: None,
            },
        );
        let (del_client, del_server) = tcp_pair();
        queue.push(
            now,
            Job {
                stream: del_server,
                request: Some((
                    "DELETE".into(),
                    "/v1/sessions/cell/lab-42/t0".into(),
                    Vec::new(),
                    String::new(),
                )),
                enqueued_at: now,
                wave: None,
                wave_checked: false,
                permit: None,
            },
        );

        let drained = serving.drain_queued_cache_controls(&mut queue);
        assert_eq!(drained, 1);
        assert_eq!(queue.len(), 1, "generation job must stay queued untouched");
        assert_eq!(pool.in_use(), 0, "deleted session KV pages freed live");
        let resp = read_response(del_client);
        assert!(resp.starts_with("HTTP/1.1 204 No Content\r\n"), "{resp}");
    }
    #[test]
    fn session_delete_vetoes_pinned_resident_and_parked_anchors_until_unpinned() {
        use crate::serve::continuations::PinBasis;
        use crate::serve::host_tier::HostTier;
        use crate::serve::tests::replay_serving;
        use crate::session::host_transfer::HostImage;

        let pool = PagePool::new(64);
        let mut serving = replay_serving(false, &[], false);
        serving.page_tokens = 4;
        serving.kv_pool = Some(pool.clone());
        let mut pinned = make_entry(&pool, 7, None, 7, 4, 4, false, false, false, None);
        let chain = Arc::new(crate::session_cache::BlockChain::new(
            4,
            pinned.key.domain_digest(),
            &pinned.key.prefix.tokens,
        ));
        let pin_key = (
            chain.domain(),
            *chain.hashes().last().expect("pinned chain tip"),
        );
        pinned.chain = Some(Arc::clone(&chain));
        serving.cached.push_back(pinned);
        serving.note_session_slot(Some("cell/pinned/run-0"), None, 7);

        let mut parked = make_entry(&pool, 8, None, 8, 4, 4, false, false, false, None);
        parked.chain = Some(chain);
        serving.host_tier = HostTier::test_with_bound(1 << 20);
        let image = HostImage::test_payload(vec![1; 5], vec![1], 4, 1).unwrap();
        let key: SessionKey = (None, Arc::<str>::from("cell/pinned/run-0"));
        let id = serving
            .host_tier
            .test_insert_session([0x55; 32], parked, image, Some(key));
        assert_ne!(id, 0);
        serving
            .continuations
            .create_or_append(
                &serde_json::json!({
                    "name": "pinned-delete",
                    "messages": [{"role": "user", "content": "pinned"}],
                    "pinned": true,
                }),
                None,
                "",
                "",
                serving.cache_now_ms(),
                |_, _, _, _, _| PinBasis {
                    token_count: 16,
                    pin_keys: vec![pin_key],
                },
            )
            .expect("create pinned continuation");

        let blocked = serving.release_session_prefix("cell/pinned/run-0", None);
        assert_eq!(
            blocked.released_entries, 0,
            "a pinned resident or parked anchor is vetoed from DELETE"
        );
        assert_eq!(serving.cached.len(), 1);

        serving
            .continuations
            .delete("pinned-delete", "", serving.cache_now_ms())
            .expect("unpin continuation");
        let released = serving.release_session_prefix("cell/pinned/run-0", None);
        assert_eq!(
            released.released_entries, 2,
            "after unpin DELETE reclaims both the resident leaf and parked copy"
        );
        assert!(serving.cached.is_empty());
        assert_eq!(
            serving
                .release_session_prefix("cell/pinned/run-0", None)
                .released_entries,
            0
        );
    }

    #[test]
    fn session_delete_reclaims_scoped_conv_children_without_crossing_siblings_salts_or_launches() {
        use crate::serve::host_tier::HostTier;
        use crate::serve::tests::replay_serving;
        use crate::session::host_transfer::HostImage;

        let pool = PagePool::new(128);
        let mut serving = replay_serving(false, &[], false);
        serving.page_tokens = 4;
        serving.kv_pool = Some(pool.clone());
        serving.host_tier = HostTier::test_with_bound(1 << 20);
        let salt_b = CacheSalt::from_raw("tenant-b");

        let add_resident =
            |serving: &mut Serving, slot: i64, seq: u64, sess: &str, salt: Option<CacheSalt>| {
                let entry = make_entry(&pool, slot, None, seq, 4, 4, false, false, false, salt);
                serving.cached.push_back(entry);
                serving.note_session_slot(Some(sess), salt, slot);
            };
        let add_parked = |serving: &mut Serving,
                          origin: u8,
                          slot: i64,
                          seq: u64,
                          sess: &str,
                          salt: Option<CacheSalt>| {
            let meta = make_entry(&pool, slot, None, seq, 4, 4, false, false, false, salt);
            let image = HostImage::test_payload(vec![origin; 5], vec![1], 4, 1).unwrap();
            let key: SessionKey = (salt, Arc::<str>::from(sess));
            let id = serving
                .host_tier
                .test_insert_session([origin; 32], meta, image, Some(key));
            assert_ne!(id, 0);
        };

        // 1. Generic session `foo` with exact + two `:conv-*` children (resident + parked),
        //    plus non-matching siblings (`foo2:conv-1`, `foo:other`, `foo:conv-`, salted `foo:conv-1`).
        add_resident(&mut serving, 1, 1, "foo", None);
        add_resident(&mut serving, 2, 2, "foo:conv-aaaa", None);
        add_parked(&mut serving, 0x11, 3, 3, "foo:conv-bbbb", None);
        add_resident(&mut serving, 4, 4, "foo2:conv-aaaa", None);
        add_resident(&mut serving, 5, 5, "foo:other", None);
        add_resident(&mut serving, 6, 6, "foo:conv-", None);
        add_resident(&mut serving, 7, 7, "foo:conv-aaaa", salt_b);

        let out_foo = serving.release_session_prefix("foo", None);
        assert_eq!(
            out_foo.released_entries, 3,
            "DELETE /v1/sessions/foo must reclaim exact + all :conv-* resident and parked children"
        );
        assert!(serving.session_owners.seqs_for("foo", None).is_none());
        assert_eq!(
            serving.session_owners.seqs_for("foo2:conv-aaaa", None),
            Some(HashSet::from([4]))
        );
        assert_eq!(
            serving.session_owners.seqs_for("foo:other", None),
            Some(HashSet::from([5]))
        );
        assert_eq!(
            serving.session_owners.seqs_for("foo:conv-", None),
            Some(HashSet::from([6]))
        );
        assert_eq!(
            serving.session_owners.seqs_for("foo:conv-aaaa", salt_b),
            Some(HashSet::from([7]))
        );

        // 2. orchestrator worker lifecycle:
        //    - Launch-stripped `cell/worker-272:conv-*` SURVIVES ephemeral
        //      cancel/relaunch `DELETE /v1/sessions/cell/worker-272/launch-0`,
        //      while exact `cell/worker-272/launch-0` and its `:conv-*` children
        //      are reclaimed cleanly.
        //    - Permanent cleanup `DELETE /v1/sessions/cell/worker-272` reclaims
        //      all `cell/worker-272:conv-*` children (resident + parked) without
        //      touching `cell/worker-2720:conv-*` or `cell/worker-272/launch-1`.
        add_resident(&mut serving, 10, 10, "cell/worker-272/launch-0", None);
        add_resident(&mut serving, 11, 11, "cell/worker-272:conv-main", None);
        add_parked(
            &mut serving,
            0x22,
            12,
            12,
            "cell/worker-272:conv-sub1",
            None,
        );
        add_resident(&mut serving, 13, 13, "cell/worker-2720:conv-main", None);
        add_resident(&mut serving, 14, 14, "cell/worker-272/launch-1", None);

        let cancel_out = serving.release_session_prefix("cell/worker-272/launch-0", None);
        assert_eq!(
            cancel_out.released_entries, 1,
            "ephemeral launch DELETE must reclaim only that launch and keep launch-stripped conv warm"
        );
        assert_eq!(
            serving
                .session_owners
                .seqs_for("cell/worker-272:conv-main", None),
            Some(HashSet::from([11])),
            "resumed conversation checkpoints must stay warm across cancel/relaunch DELETE"
        );

        let finish_out = serving.release_session_prefix("cell/worker-272", None);
        assert_eq!(
            finish_out.released_entries, 2,
            "permanent DELETE /v1/sessions/cell/<cell> reclaims all resident + parked :conv-* children"
        );
        assert_eq!(finish_out.resident_entries, 1);
        assert_eq!(finish_out.parked_entries, 1);
        assert_eq!(finish_out.pending_entries, 0);
        assert!(serving
            .session_owners
            .seqs_for("cell/worker-272", None)
            .is_none());
        assert_eq!(
            serving
                .session_owners
                .seqs_for("cell/worker-2720:conv-main", None),
            Some(HashSet::from([13])),
            "sibling cell sharing string prefix must remain untouched"
        );
        assert_eq!(
            serving
                .session_owners
                .seqs_for("cell/worker-272/launch-1", None),
            Some(HashSet::from([14])),
            "distinct launch tag must remain untouched"
        );
    }

    #[test]
    fn format_session_delete_note_reports_breakdown_escapes_controls_and_truncates_utf8() {
        let outcome = SessionDeleteOutcome {
            released_entries: 5,
            resident_entries: 3,
            parked_entries: 1,
            pending_entries: 1,
            freed_pages: 420,
        };
        let line = format_session_delete_note(2, "cell/worker-272\nforged", outcome);
        assert!(
            !line.contains('\n'),
            "control chars must be escaped: {line}"
        );
        assert!(line.contains("rank=2"), "{line}");
        assert!(
            line.contains(r#"id="cell/worker-272\nforged""#),
            "{line}"
        );
        assert!(
            line.contains("entries=5 (resident=3, parked=1, pending=1) pages_freed=420"),
            "{line}"
        );

        let long_utf8 = "é".repeat(140);
        let truncated = format_session_delete_note(0, &long_utf8, outcome);
        assert!(truncated.contains("...\""), "{truncated}");
        assert!(truncated.len() < 400, "{truncated}");
    }

    #[test]
    fn mid_epoch_drain_serves_all_non_generation_routes_without_touching_generation_or_joins() {
        use crate::serve::dp_ep_wave::{DP_EP_BARRIER_PATH, DP_EP_JOIN_HEADER};
        use crate::serve::WaveTag;

        let mut serving = crate::serve::tests::pooled_hit_serving(4, 16);
        serving.launch_gate_graph = Some("live-dp-ep".into());
        serving.cors_origins = vec!["http://ui.example".into()];
        let mut queue = crate::admission::Queue::new();
        let now = std::time::Instant::now();

        let enqueue = |queue: &mut crate::admission::Queue<Job>,
                       method: &str,
                       path: &str,
                       body: &[u8],
                       headers: &str,
                       wave: Option<WaveTag>| {
            let (client, stream) = tcp_pair();
            queue.push(
                now,
                Job {
                    stream,
                    request: Some((method.into(), path.into(), body.to_vec(), headers.into())),
                    enqueued_at: now,
                    wave,
                    wave_checked: true,
                    permit: None,
                },
            );
            client
        };

        // Protected jobs that MUST remain untouched in `queue`.
        let _chat = enqueue(&mut queue, "POST", "/v1/chat/completions", b"{}", "", None);
        let _chat_alias = enqueue(&mut queue, "POST", "/chat/completions", b"{}", "", None);
        let _anthropic = enqueue(
            &mut queue,
            "POST",
            "/anthropic/v1/messages",
            b"{}",
            "",
            None,
        );
        let _responses_post = enqueue(&mut queue, "POST", "/v1/responses", b"{}", "", None);
        let _tagged_digest = enqueue(
            &mut queue,
            "GET",
            "/v1/ember/digest",
            b"",
            "",
            Some(WaveTag {
                id: 11,
                lane: 0,
                lanes: 1,
            }),
        );
        let _dp_ep_join = enqueue(
            &mut queue,
            "GET",
            "/v1/ember/digest",
            b"",
            &format!("{DP_EP_JOIN_HEADER}: 7\r\n"),
            None,
        );
        let _dp_ep_barrier = enqueue(&mut queue, "POST", DP_EP_BARRIER_PATH, b"", "", None);

        // All non-generation routes that previously starved mid-epoch (plus
        // continuations and session deletes).
        let digest = enqueue(&mut queue, "GET", "/v1/ember/digest", b"", "", None);
        let responses_get = enqueue(&mut queue, "GET", "/v1/responses", b"", "", None);
        let count_tokens = enqueue(
            &mut queue,
            "POST",
            "/v1/messages/count_tokens",
            br#"{"model":"test","messages":[{"role":"user","content":"hi"}]}"#,
            "Content-Type: application/json\r\nanthropic-version: 2023-06-01\r\n",
            None,
        );
        let files_post = enqueue(&mut queue, "POST", "/v1/files", b"not-multipart", "", None);
        let files_del = enqueue(&mut queue, "DELETE", "/v1/files/missing-id", b"", "", None);
        let preflight = enqueue(
            &mut queue,
            "OPTIONS",
            "/v1/messages",
            b"",
            "Origin: http://ui.example\r\n",
            None,
        );
        let unknown_sessions = enqueue(&mut queue, "GET", "/v1/sessions", b"", "", None);
        let wrong_method_sessions = enqueue(&mut queue, "GET", "/v1/sessions/dead", b"", "", None);
        let delete_session = enqueue(&mut queue, "DELETE", "/v1/sessions/missing", b"", "", None);
        let list_cont = enqueue(&mut queue, "GET", "/v1/continuations", b"", "", None);

        let drained = serving.drain_queued_cache_controls(&mut queue);
        assert_eq!(drained, 10, "every untagged non-generation job must drain");
        assert_eq!(
            queue.len(),
            7,
            "generation, wave-tagged, DP-EP join, and barrier jobs must remain queued"
        );
        assert_eq!(serving.launch_gate_graph.as_deref(), Some("live-dp-ep"));

        assert!(read_response(digest).starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(read_response(responses_get).starts_with("HTTP/1.1 400 Bad Request\r\n"));
        let count_resp = read_response(count_tokens);
        assert!(
            count_resp.starts_with("HTTP/1.1 200 OK\r\n") && count_resp.contains("input_tokens"),
            "POST /v1/messages/count_tokens: {count_resp}"
        );
        assert!(read_response(files_post).starts_with("HTTP/1.1 400 Bad Request\r\n"));
        assert!(read_response(files_del).starts_with("HTTP/1.1 404 Not Found\r\n"));
        let preflight_resp = read_response(preflight);
        assert!(
            preflight_resp.starts_with("HTTP/1.1 204 No Content\r\n")
                && preflight_resp.contains("Access-Control-Allow-Origin: http://ui.example"),
            "OPTIONS preflight: {preflight_resp}"
        );
        assert!(read_response(unknown_sessions).starts_with("HTTP/1.1 404 Not Found\r\n"));
        let wrong_method_resp = read_response(wrong_method_sessions);
        assert!(
            wrong_method_resp.starts_with("HTTP/1.1 405 Method Not Allowed\r\n")
                && wrong_method_resp.contains("Allow: DELETE\r\n"),
            "GET /v1/sessions/dead: {wrong_method_resp}"
        );
        assert!(read_response(delete_session).starts_with("HTTP/1.1 404 Not Found\r\n"));
        assert!(read_response(list_cont).starts_with("HTTP/1.1 200 OK\r\n"));
    }

    #[test]
    fn note_session_slot_handles_synced_hit_miss_and_stale_index_fallback() {
        let mut serving = crate::serve::tests::pooled_hit_serving(4, 16);
        let pool = serving.kv_pool.as_ref().expect("kv pool").clone();
        serving.cached.push_back(make_entry(
            &pool, 1, None, 10, 4, 2, false, false, false, None,
        ));
        serving.cached.push_back(make_entry(
            &pool,
            2,
            Some(1),
            20,
            8,
            2,
            false,
            false,
            false,
            None,
        ));

        // 1. Synced index: hit resolves in O(1), miss does not record.
        serving
            .resident_chain_index
            .ensure_synced(&serving.cached, serving.page_tokens);
        serving.note_session_slot(Some("sess-sync"), None, 2);
        serving.note_session_slot(Some("sess-sync"), None, 99);
        assert_eq!(
            serving.session_owners.seqs_for("sess-sync", None),
            Some(HashSet::from([20]))
        );

        // 2. Unsynced ring mutation (pushing slot 3 without syncing index):
        // falls back accurately to linear scan and records seq 30.
        serving.cached.push_back(make_entry(
            &pool,
            3,
            Some(2),
            30,
            12,
            2,
            false,
            false,
            false,
            None,
        ));
        assert!(
            !serving
                .resident_chain_index
                .is_synced_to_ring(&serving.cached),
            "ring epoch advance must mark index stale"
        );
        serving.note_session_slot(Some("sess-stale"), None, 3);
        serving.note_session_slot(Some("sess-stale"), None, 100);
        assert_eq!(
            serving.session_owners.seqs_for("sess-stale", None),
            Some(HashSet::from([30]))
        );
    }

    #[test]
    fn session_ownership_reuses_interned_arc_cleans_salt_buckets_and_prunes_inline_and_large() {
        let pool = ember_core::PagePool::new(128);
        let salt_a = CacheSalt::from_raw("tenant-a");
        let salt_b = CacheSalt::from_raw("tenant-b");
        let mut idx = SessionOwnershipIndex::new();

        // 1. Returning turns reuse the exact same `Arc<str>` allocation.
        idx.record("cell/reuse", salt_a, 101);
        idx.record("cell/reuse", salt_a, 102);
        let k1 = idx.key_for_seq(101).expect("seq 101");
        let k2 = idx.key_for_seq(102).expect("seq 102");
        assert!(
            Arc::ptr_eq(&k1.1, &k2.1),
            "subsequent turns must reuse the interned Arc<str> session key"
        );
        assert_eq!(idx.tracked_salt_buckets(), 1);

        // 2. Ownership transfer across salts removes empty source salt bucket.
        idx.record("cell/reuse", salt_b, 101);
        idx.record("cell/reuse", salt_b, 102);
        assert_eq!(idx.tracked_salt_buckets(), 1);
        assert_eq!(idx.seqs_for("cell/reuse", salt_a), None);
        assert_eq!(
            idx.seqs_for("cell/reuse", salt_b),
            Some(HashSet::from([101, 102]))
        );

        // 3. Inline `<= 16` stack-mask `prune_missing_for`: keeps resident seqs
        //    (early-exit when all present) and prunes missing seqs cleanly.
        idx.record("cell/reuse:conv-1", salt_b, 103);
        let mut cached = VecDeque::new();
        cached.push_back(make_entry(
            &pool, 1, None, 101, 4, 1, false, false, false, salt_b,
        ));
        cached.push_back(make_entry(
            &pool, 2, None, 103, 4, 1, false, false, false, salt_b,
        ));
        idx.prune_missing_for("cell/reuse", salt_b, &cached);
        assert_eq!(
            idx.seqs_for("cell/reuse", salt_b),
            Some(HashSet::from([101, 103]))
        );
        // All remaining matched seqs are resident -> early-exit preserves both.
        idx.prune_missing_for("cell/reuse", salt_b, &cached);
        assert_eq!(
            idx.seqs_for("cell/reuse", salt_b),
            Some(HashSet::from([101, 103]))
        );

        // 4. `> 16` FastSeqSet fallback path in `prune_missing_for`: record 24
        //    seqs under `salt_a`, keep only even seqs in `cached`, verify exact
        //    pruning and complete bucket cleanup once all are gone.
        let mut big_cached = VecDeque::new();
        for seq in 1..=24u64 {
            idx.record("cell/many", salt_a, 1_000 + seq);
            if seq % 2 == 0 {
                big_cached.push_back(make_entry(
                    &pool,
                    10 + seq as i64,
                    None,
                    1_000 + seq,
                    4,
                    1,
                    false,
                    false,
                    false,
                    salt_a,
                ));
            }
        }
        assert_eq!(idx.tracked_salt_buckets(), 2);
        idx.prune_missing_for("cell/many", salt_a, &big_cached);
        let expected_even: HashSet<u64> = (1..=24u64)
            .filter(|s| s % 2 == 0)
            .map(|s| 1_000 + s)
            .collect();
        assert_eq!(idx.seqs_for("cell/many", salt_a), Some(expected_even));

        // Emptying cached prunes every remaining seq and drops the salt bucket.
        let empty = VecDeque::new();
        idx.prune_missing_for("cell/many", salt_a, &empty);
        assert_eq!(idx.seqs_for("cell/many", salt_a), None);
        assert_eq!(idx.tracked_salt_buckets(), 1);
        idx.prune_missing_for("cell/reuse", salt_b, &empty);
        assert_eq!(idx.tracked_seqs(), 0);
        assert_eq!(idx.tracked_sessions(), 0);
        assert_eq!(idx.tracked_salt_buckets(), 0);
    }
}
