//! `--reply-continue`.
//!
//! A turn's next prompt is its own prompt, the reply the model generated as
//! the template re-renders it, and the new messages. `--exact-continue` keeps
//! the exact prompt end (P); this keeps the decode end (P + G − 1, the
//! terminal EOS is never fed) as a chain child of that entry, so a next turn
//! whose re-render reproduces the reply restores past it and prefills only the
//! EOS and the new messages. A next turn that re-renders the reply differently
//! does not continue the reply entry's tokens and falls back to the exact-P
//! entry, exactly as without the flag.
//!
//! Two parts:
use super::*;

const TOOL_CALL_PLACEHOLDER: &str = ".";

/// The separator the DSML encoder writes between an assistant message's
/// content and its calls block (`render_tool_calls`).
const CALLS_SEPARATOR: &str = "\n\n";

/// Rewrite replayed assistant tool-call turns so the template re-renders the
/// tokens the model generated, and return how many messages changed.
///
/// The model emits `content` + `"\n\n"` + the DSML calls block. Two recorded
/// rewrites of that content break a byte-exact re-render (506/506 recorded
/// replies):
///
/// Only assistant messages with tool calls change; a message without calls
/// has no separator to double and no placeholder.
pub(crate) fn normalise_replayed_replies(messages: &mut [ember_core::Message]) -> usize {
    let mut changed = 0;
    for message in messages
        .iter_mut()
        .filter(|message| message.role == "assistant" && !message.tool_calls.is_empty())
    {
        if message.content == TOOL_CALL_PLACEHOLDER {
            message.content.clear();
            changed += 1;
        } else if let Some(kept) = message.content.strip_suffix(CALLS_SEPARATOR) {
            let kept = kept.len();
            message.content.truncate(kept);
            changed += 1;
        }
    }
    changed
}

impl CachedPrefix {
    /// Whether this entry is a `--reply-continue` decode-end leaf.
    pub(crate) fn is_reply(&self) -> bool {
        self.link.is_some_and(|link| link.reply)
    }
}

/// Whether an interior's only child is a reply leaf. Such an interior is the
/// turn's exact-P checkpoint, the fallback for a next turn that does not
/// re-render the reply, so the budget never merges it into the reply.
#[cfg(test)]
pub(crate) fn only_child_is_reply(
    cached: &std::collections::VecDeque<CachedPrefix>,
    kids: &[i64],
) -> bool {
    matches!(kids, [only] if cached.iter().any(|entry| entry.slot == *only && entry.is_reply()))
}

/// Whether any cached entry names `slot` as its chain parent.
#[inline]
fn slot_has_child(cached: &std::collections::VecDeque<CachedPrefix>, slot: i64) -> bool {
    cached.iter().any(|entry| entry.parent_slot() == Some(slot))
}

/// Sorted, deduplicated `(slot, first_index)` lookup table preserving the
/// first-occurrence semantics of `HashMap::entry(slot).or_insert(...)`.
fn build_first_slot_index(cached: &std::collections::VecDeque<CachedPrefix>) -> Vec<(i64, usize)> {
    let mut index: Vec<(i64, usize)> = cached
        .iter()
        .enumerate()
        .map(|(i, entry)| (entry.slot, i))
        .collect();
    index.sort_unstable();
    index.dedup_by_key(|(slot, _)| *slot);
    index
}

/// Sorted, deduplicated list of parent slots referenced by `cached`.
fn build_sorted_parents(cached: &std::collections::VecDeque<CachedPrefix>) -> Vec<i64> {
    let mut parents: Vec<i64> = cached
        .iter()
        .filter_map(CachedPrefix::parent_slot)
        .collect();
    parents.sort_unstable();
    parents.dedup();
    parents
}

/// The least-recently used reply leaf among `members` (deque indices) that is
/// unpinned, childless and not in `protect`: the first victim of every
/// retirement, ahead of any exact checkpoint.
///
/// Prunes against the running minimum `(last_used, seq, slot)` before checking
/// `protect` or children, avoiding any `HashSet` allocation on typical caches
/// while lazily switching to a sorted parent vector on deep adversarial runs.
pub(crate) fn reply_leaf_victim_iter(
    cached: &std::collections::VecDeque<CachedPrefix>,
    members: impl IntoIterator<Item = usize>,
    protect: &[i64],
) -> Option<usize> {
    const LINEAR_CHILD_BUDGET: usize = 4;
    let mut best: Option<(usize, (u64, u64, i64))> = None;
    let mut child_checks = 0usize;
    let mut sorted_parents: Option<Vec<i64>> = None;
    for index in members {
        let entry = &cached[index];
        if !entry.is_reply() || entry.in_use {
            continue;
        }
        let key = (entry.last_used, entry.seq, entry.slot);
        if let Some((_, best_key)) = best {
            if key >= best_key {
                continue;
            }
        }
        if protect.contains(&entry.slot) {
            continue;
        }
        let has_child = if let Some(parents) = sorted_parents.as_ref() {
            parents.binary_search(&entry.slot).is_ok()
        } else if child_checks < LINEAR_CHILD_BUDGET || cached.len() <= 64 {
            child_checks += 1;
            slot_has_child(cached, entry.slot)
        } else {
            let parents = build_sorted_parents(cached);
            let found = parents.binary_search(&entry.slot).is_ok();
            sorted_parents = Some(parents);
            found
        };
        if !has_child {
            best = Some((index, key));
        }
    }
    best.map(|(index, _)| index)
}

/// The least-recently used reply leaf among `members` (deque indices) that is
/// unpinned, childless and not in `protect`: the first victim of every
/// retirement, ahead of any exact checkpoint.
pub(crate) fn reply_leaf_victim(
    cached: &std::collections::VecDeque<CachedPrefix>,
    members: &[usize],
    protect: &[i64],
) -> Option<usize> {
    reply_leaf_victim_iter(cached, members.iter().copied(), protect)
}

/// Pages currently held by unpinned childless reply leaves (the spare room
/// reply eviction can free without touching any exact checkpoint).
fn spare_reply_leaf_pages(cached: &std::collections::VecDeque<CachedPrefix>, page: usize) -> u64 {
    let mut stack_cands = [(0i64, 0u64); 32];
    let mut stack_len = 0usize;
    let mut heap_cands: Vec<(i64, u64)> = Vec::new();
    for entry in cached {
        if entry.is_reply() && !entry.in_use {
            let item = (entry.slot, entry.pages(page));
            if heap_cands.is_empty() && stack_len < stack_cands.len() {
                stack_cands[stack_len] = item;
                stack_len += 1;
            } else {
                if heap_cands.is_empty() {
                    heap_cands.extend_from_slice(&stack_cands[..stack_len]);
                }
                heap_cands.push(item);
            }
        }
    }
    if stack_len == 0 && heap_cands.is_empty() {
        return 0;
    }
    if heap_cands.is_empty() {
        let mut has_child_mask = 0u32;
        for entry in cached {
            if let Some(p) = entry.parent_slot() {
                for (i, &(slot, _)) in stack_cands[..stack_len].iter().enumerate() {
                    if slot == p {
                        has_child_mask |= 1u32 << i;
                    }
                }
            }
        }
        let mut spare = 0u64;
        for (i, &(_, pages)) in stack_cands[..stack_len].iter().enumerate() {
            if (has_child_mask & (1u32 << i)) == 0 {
                spare += pages;
            }
        }
        return spare;
    }
    let parents = build_sorted_parents(cached);
    heap_cands
        .into_iter()
        .filter(|(slot, _)| parents.binary_search(slot).is_err())
        .map(|(_, pages)| pages)
        .sum()
}

/// The reply leaves a new decode-end row under `parent` supersedes: every
/// unpinned reply leaf hanging off `parent` or one of its ancestors below the
/// shared head. Those are this conversation's earlier replies the next turn
/// did not continue (its exact-P store chose an older parent), and a replay of
/// a turn the conversation already left. A head is shared by every session
/// of the harness, so the walk stops there and never retires another
/// conversation's leaf.
pub(crate) fn stale_reply_leaves(
    cached: &std::collections::VecDeque<CachedPrefix>,
    parent: i64,
) -> Vec<i64> {
    const LINEAR_WALK_BUDGET: usize = 16;
    let mut any_unpinned_reply = false;
    let mut first_parent: Option<(bool, Option<i64>)> = None;
    for entry in cached {
        if entry.is_reply() && !entry.in_use {
            any_unpinned_reply = true;
        }
        if first_parent.is_none() && entry.slot == parent {
            first_parent = Some((entry.is_head(), entry.parent_slot()));
        }
    }
    if !any_unpinned_reply {
        return Vec::new();
    }
    let Some((parent_is_head, mut current)) = first_parent else {
        return Vec::new();
    };
    if parent_is_head {
        return Vec::new();
    }

    let mut path_stack = [0i64; 32];
    path_stack[0] = parent;
    let mut path_len = 1usize;
    let mut path_overflow: Option<std::collections::HashSet<i64>> = None;
    let mut sorted_index: Option<Vec<(i64, usize)>> = None;

    for step in 1..=cached.len() {
        let Some(slot) = current else {
            break;
        };
        let found = if let Some(index) = sorted_index.as_ref() {
            index
                .binary_search_by_key(&slot, |(s, _)| *s)
                .ok()
                .map(|pos| &cached[index[pos].1])
        } else if step < LINEAR_WALK_BUDGET || cached.len() <= 64 {
            cached.iter().find(|entry| entry.slot == slot)
        } else {
            let index = build_first_slot_index(cached);
            let entry = index
                .binary_search_by_key(&slot, |(s, _)| *s)
                .ok()
                .map(|pos| &cached[index[pos].1]);
            sorted_index = Some(index);
            entry
        };
        let Some(entry) = found else {
            break;
        };
        if entry.is_head() {
            break;
        }
        if let Some(set) = path_overflow.as_mut() {
            if !set.insert(slot) {
                break;
            }
        } else if path_stack[..path_len].contains(&slot) {
            break;
        } else if path_len < path_stack.len() {
            path_stack[path_len] = slot;
            path_len += 1;
        } else {
            let mut set = std::collections::HashSet::with_capacity(path_len * 2);
            set.extend(path_stack[..path_len].iter().copied());
            set.insert(slot);
            path_overflow = Some(set);
        }
        current = entry.parent_slot();
    }

    let in_path = |slot: i64| match path_overflow.as_ref() {
        Some(set) => set.contains(&slot),
        None => path_stack[..path_len].contains(&slot),
    };
    let mut stale = Vec::new();
    for entry in cached {
        if entry.is_reply() && !entry.in_use && entry.parent_slot().is_some_and(&in_path) {
            stale.push(entry.slot);
        }
    }
    if stale.is_empty() {
        return stale;
    }
    if stale.len() == 1 {
        if slot_has_child(cached, stale[0]) {
            stale.clear();
        }
        return stale;
    }
    if stale.len() <= 64 {
        let mut has_child_mask = 0u64;
        for entry in cached {
            if let Some(p) = entry.parent_slot() {
                for (i, &cand) in stale.iter().enumerate() {
                    if cand == p {
                        has_child_mask |= 1u64 << i;
                    }
                }
            }
        }
        if has_child_mask != 0 {
            let mut i = 0usize;
            stale.retain(|_| {
                let keep = (has_child_mask & (1u64 << i)) == 0;
                i += 1;
                keep
            });
        }
        return stale;
    }
    let parents = build_sorted_parents(cached);
    stale.retain(|slot| parents.binary_search(slot).is_err());
    stale
}

/// Where the reply row's tail starts inside the lane's lease.
///
/// After the exact-P store the lease holds `pages[parent_pages..]` (the store
/// split the parent's tail off it): offset 0. An exact-P store suppressed as
/// `equal_span` left a full prefill's lease whole: offset `parent_pages`, and
/// the duplicate head returns to the pool exactly as a full-prefill chain
/// store's does. Any other shape is not a chain child of that parent.
pub(crate) fn reply_lease_offset(
    lease: &ember_core::PageLease,
    pages: &[i32],
    parent_pages: usize,
) -> Option<usize> {
    let want = pages
        .get(parent_pages)
        .map(|page| u64::from(*page as u32))?;
    if lease.pages().first() == Some(&want) {
        Some(0)
    } else if lease.pages().get(parent_pages) == Some(&want) {
        Some(parent_pages)
    } else {
        None
    }
}

/// One finished turn's decode end, as the reply store sees it.
pub(crate) struct ReplyTurn<'a> {
    /// The prompt the lane was admitted with (P).
    pub(crate) prompt: &'a [u32],
    /// The reply tokens the device consumed after it: every published token,
    /// never the pending terminal (G − 1).
    pub(crate) reply: &'a [u32],
    pub(crate) reasoning_expected: bool,
    pub(crate) page_base: i64,
    /// The lane's whole page list, prompt and decode.
    pub(crate) pages: &'a [i32],
}

/// The checks a reply store passed: its key and its exact-P parent.
pub(crate) struct ReplyPlan {
    key: PackageIdentity,
    parent: i64,
    parent_pages: usize,
}

/// Why a finished speculative lane stored no reply row (the `Reply.` warn
/// line's reason, and a label on `ember_reply_rows_skipped_by_reason_total`).
pub(crate) type ReplySkip = &'static str;

/// Whether a finished lane's end can key a decode-end reply row.
///
/// A device-clipped EOS ends the fed stream at `P + G`; a spent output budget
/// ends it at `P + G` or one token short, and either span is a prefix of the
/// next turn's render. A host stop string has already committed past the
/// stop, and `End::Device`/`End::Grammar` name no published end, so neither
/// can key a row.
pub(crate) fn reply_end_keeps_row(end: Option<ember_core::mtp::End>, pending_is_eos: bool) -> bool {
    match end {
        Some(ember_core::mtp::End::Stop) => pending_is_eos,
        Some(ember_core::mtp::End::Length) => true,
        None | Some(ember_core::mtp::End::Grammar | ember_core::mtp::End::Device) => false,
    }
}

/// The reply tokens a row at `consumed` holds: the published reply's prefix
/// up to the state row's span.
///
/// The two ends can differ by a token or a few:
///
/// - a spent budget leaves the last sample pending, so the row's cursor is
///   one token *behind* the published text;
/// - a verification round can accept drafts *past* the terminal, so the
///   cursor is ahead of it. `Lane::text` already stops at the terminal, and
///   the KV for positions before it is unchanged, so the prefix is valid.
///
/// A short prefix inside the page the cursor already left is the one shape
/// this row cannot serve: the snapshot wrote its partial page for the later
/// endpoint, and a restore at the shorter span would read the wrong page slot
/// (`snapshot_boundary`). A page-aligned prefix needs no partial page.
pub(crate) fn reply_row_span(
    consumed: usize,
    prompt: usize,
    text: usize,
    page: usize,
) -> Result<usize, ReplySkip> {
    let fed = consumed
        .checked_sub(prompt)
        .ok_or("text_is_not_the_fed_reply")?;
    if fed == 0 || text == 0 {
        return Ok(0);
    }
    let reply = text.min(fed);
    let at = prompt + reply;
    if reply < fed && !at.is_multiple_of(page) && at / page != consumed / page {
        return Err("snapshot_boundary");
    }
    Ok(reply)
}

impl Serving {
    /// Whether this boot keeps decode-end reply rows and normalises replayed
    /// replies (`--reply-continue`). It needs everything `--exact-continue`
    /// needs (the reply row ends inside a page and restores at that unaligned
    /// span) and a speculative boot: only an MTP lane's sidecar names the
    /// exact fed endpoint a finish-time snapshot can write.
    pub(crate) fn reply_continue_allowed(&self) -> bool {
        self.exact_cache_facts()
            .reply_continue_allowed(self.reply_continue, self.mtp)
    }

    /// Keep a finished speculative lane's decode end as a reply leaf under
    /// the exact-P checkpoint `publish_lane_prefix` just stored.
    ///
    /// Runs in the finalizer's success tail, after the prefix publication and
    /// before `release_lane_pages`: the snapshot reads the lane's live state
    /// row and pages, and the store takes the reply's whole pages out of the
    /// lane's lease. Every eligibility check is a rank-independent fact (the
    /// committed record, the flags, the shared cache), so every rank of a
    /// world launches the same snapshot or none.
    pub(crate) fn publish_lane_reply(&mut self, lane: &mut Live) {
        if !self.reply_continue_allowed() || lane.mtp.is_none() {
            return;
        }
        // The answer is complete and queued: end a close-delimited response
        // now, so neither the client nor the world front (which publishes a
        // lane only once every rank's socket reached EOF) waits for the
        // snapshot below.
        lane.sink.end_response();
        let started = std::time::Instant::now();
        // One finished speculative turn: the row account's second age clock.
        self.turn_clock += 1;
        self.keep_lane_reply(lane);
        self.metrics.reply_snapshot_us = self
            .metrics
            .reply_snapshot_us
            .saturating_add(started.elapsed().as_micros() as u64);
    }

    fn keep_lane_reply(&mut self, lane: &mut Live) {
        let consumed = match self.reply_endpoint(lane) {
            Ok(consumed) => consumed,
            Err(reason) => return self.reply_skip(lane.slot, reason),
        };
        let text = match lane.mtp.as_ref() {
            Some(sidecar) => sidecar.lane.text.clone(),
            None => return,
        };
        // The row holds the published reply's prefix: a budget-capped lane
        // can publish one token beyond the committed cursor, and a
        // speculative round can accept drafts past the terminal, leaving the
        // cursor *past* the published text. Both key the row at the valid
        // prefix (`reply_row_span`), which the next render can carry.
        let fed = match reply_row_span(
            consumed,
            lane.ids.len(),
            text.len(),
            self.page_tokens.max(1),
        ) {
            Ok(fed) => fed,
            Err(reason) => return self.reply_skip(lane.slot, reason),
        };
        let reply = &text[..fed];
        let turn = ReplyTurn {
            prompt: &lane.ids,
            reply,
            reasoning_expected: lane.reasoning_expected,
            page_base: lane.resume.page_base,
            pages: &lane.pages,
        };
        let plan = match self.reply_plan(&turn) {
            Ok(plan) => plan,
            Err(reason) => return self.reply_skip(lane.slot, reason),
        };
        let stale = stale_reply_leaves(&self.cached, plan.parent);
        self.retire_reply_slots(&stale, "superseded");
        let Some(row) = self.reply_row() else {
            return self.reply_skip(lane.slot, "no_free_row");
        };
        // A virtual Ember row stages through a package transfer row: the
        // snapshot graph addresses pool rows only (`--snapshot-overflow`).
        let scratch = match self.overflow_scratch_for_store(row) {
            Some(scratch) => Some(scratch),
            None if self.overflow_virtual(row) => return self.reply_skip(lane.slot, "no_scratch"),
            None => None,
        };
        self.reserved_snapshots.insert(row);
        let verified = match self.launch_reply_snapshot(lane, row, scratch, consumed) {
            Ok(None) => true,
            Ok(Some(refusal)) => {
                let world = self.world && self.rank_world().is_some_and(|world| world.degree() > 1);
                if !world {
                    self.reserved_snapshots.remove(&row);
                    self.metrics.reply_rows_refused += 1;
                    serve_err!(
                        "[  warn  ] Reply.   lane {} row {row} refused its decode-end \
                         snapshot at {consumed}: {refusal} ({} refused)",
                        lane.slot,
                        self.metrics.reply_rows_refused
                    );
                    if let Some(scratch) = scratch {
                        self.overflow_release_scratch(scratch);
                    }
                    return self.reply_skip(lane.slot, "refused");
                }
                // A world stores on every rank: one rank's refusal is not a
                // world fact here, and diverging caches would diverge the
                // next admission. The restore-time check is world-coordinated.
                serve_err!(
                    "[  warn  ] Reply.   lane {} row {row} decode-end snapshot at {consumed} \
                     read refused on this rank ({refusal}); stored, the restore check decides",
                    lane.slot
                );
                false
            }
            Err(error) => {
                self.reserved_snapshots.remove(&row);
                serve_err!(
                    "[  warn  ] Reply.   lane {} row {row} decode-end snapshot failed: {error:#}",
                    lane.slot
                );
                if let Some(scratch) = scratch {
                    self.overflow_release_scratch(scratch);
                }
                return self.reply_skip(lane.slot, "launch");
            }
        };
        if let Some(scratch) = scratch {
            self.overflow_release_scratch(scratch);
        }
        let stored = self.store_reply_row(row, &turn, plan, lane.pool_lease.as_mut());
        self.reserved_snapshots.remove(&row);
        if let Err(reason) = stored {
            self.reply_skip(lane.slot, reason);
        } else if verified {
            self.stamp_snapshot_writer(row, lane.slot, lane.resume.generation);
        }
    }

    /// The committed endpoint a finished lane's state row holds, when it is
    /// exactly the prompt followed by the published reply.
    pub(crate) fn reply_endpoint(&self, lane: &Live) -> Result<usize, ReplySkip> {
        let sidecar = lane.mtp.as_ref().ok_or("dense")?;
        if !lane.exact_end_ok {
            return Err("no_render_evidence");
        }
        if lane.failure.is_some() || lane.gone {
            return Err("ended_early");
        }
        if lane.state_arm != StateArm::Speculative {
            return Err("dense_arm");
        }
        // A terminal id the device clipped at, or a spent output budget: the
        // device marked the lane finished, so a round queued behind it
        // executed no transition. A host stop string ends the lane after the
        // device committed past it, and a bare device finish names no
        // published end.
        if sidecar.host_stopped {
            return Err("host_stop");
        }
        let pending_is_eos = sidecar
            .lane
            .pending
            .is_some_and(|token| sidecar.limits.eos_ids.contains(&token));
        if !reply_end_keeps_row(sidecar.lane.end, pending_is_eos) {
            return Err("not_a_terminal_stop");
        }
        // `admission_eos_count = 0` commits stop ids as ordinary tokens.
        if lane.eos.ignore_eos || lane.eos.min_tokens > 0 {
            return Err("eos_policy");
        }
        let consumed = sidecar.lane.snapshot_point();
        let prompt = lane.ids.len();
        if consumed <= prompt {
            return Err("text_is_not_the_fed_reply");
        }
        if !self.has_snapshot_ring() {
            return Err("no_ring");
        }
        if self.context_dead || self.abandoned_launch {
            return Err("device");
        }
        // `finish_lane` already fenced this lane's own staged successor and
        // queued round; anything still pending names other lanes' launches.
        if self.spec_staged.is_some()
            || self.spec_queue.round.is_some()
            || self.dense_inflight.is_some()
        {
            return Err("pipeline_busy");
        }
        // The published reply need not end at the committed cursor: a pending
        // last sample, or drafts a verification round accepted past the
        // terminal. The row is keyed at the valid prefix; a short prefix in a
        // page the cursor already left cannot be restored from this row
        // (`snapshot_boundary`).
        reply_row_span(
            consumed,
            prompt,
            sidecar.lane.text.len(),
            self.page_tokens.max(1),
        )?;
        Ok(consumed)
    }

    /// The reply row's key and its exact-P parent: a resident speculative
    /// chain checkpoint of this conversation whose span is the prompt.
    pub(crate) fn reply_plan(&self, turn: &ReplyTurn<'_>) -> Result<ReplyPlan, ReplySkip> {
        let boot = self.prefix_boot.as_ref().ok_or("no_boot")?;
        let span = turn.prompt.len() + turn.reply.len();
        if boot.unknown_reason().is_some() || span == 0 {
            return Err("key");
        }
        let mut fed = Vec::with_capacity(span);
        fed.extend_from_slice(turn.prompt);
        fed.extend_from_slice(turn.reply);
        let key = boot.key(fed, prefix_render(turn.reasoning_expected, &self.render));
        let fed_slice = key.prefix.tokens.as_slice();
        let parent = self
            .cached
            .iter()
            .find(|entry| {
                entry.in_chain()
                    && !entry.poisoned
                    && entry.lease.is_some()
                    && entry.arm == StateArm::Speculative
                    && entry.key.span() == turn.prompt.len()
                    && same_session_lineage(entry, &key, fed_slice)
            })
            .ok_or("no_exact_parent")?;
        if self
            .cached
            .iter()
            .any(|entry| entry.key.span() == span && same_session_lineage(entry, &key, fed_slice))
        {
            return Err("equal_span");
        }
        Ok(ReplyPlan {
            parent: parent.slot,
            parent_pages: parent.stored_pages,
            key,
        })
    }

    /// Store the reply row `row` (already written) as a reply leaf under
    /// `plan.parent`, taking its tail pages out of `lease`.
    pub(crate) fn store_reply_row(
        &mut self,
        row: i64,
        turn: &ReplyTurn<'_>,
        plan: ReplyPlan,
        lease: Option<&mut ember_core::PageLease>,
    ) -> Result<(), ReplySkip> {
        let capacity_pages = self.prefix_boot.as_ref().ok_or("no_boot")?.capacity_pages;
        let lease = lease.ok_or("no_lease")?;
        let lease_offset =
            reply_lease_offset(lease, turn.pages, plan.parent_pages).ok_or("lease_shape")?;
        let whole = plan.key.span() / self.page_tokens.max(1);
        let page_ids = turn.pages.get(..whole).ok_or("lease_too_short")?.to_vec();
        // The capacity victims a store takes are leaves, reply leaves first:
        // refuse a reply whose pages only an exact leaf's eviction would make
        // room for, so a reply never costs an exact checkpoint its pages.
        if let Some(capacity) = capacity_pages {
            let page = self.page_tokens.max(1);
            let owned = whole.saturating_sub(plan.parent_pages) as u64;
            let resident: u64 = self.cached.iter().map(|entry| entry.pages(page)).sum();
            if resident.saturating_add(owned) > capacity {
                let spare = spare_reply_leaf_pages(&self.cached, page);
                if resident.saturating_sub(spare).saturating_add(owned) > capacity {
                    return Err("page_capacity");
                }
            }
        }
        // The budget: a conversation's branch holds at most
        // `CHECKPOINTS_PER_CONVERSATION` exact boundaries, so this leaf fits
        // the `+ 1` below without a retirement. A branch already over that
        // (a continued leaf whose fold was refused stays an exact boundary)
        // would make the budget retire an exact entry for a reply row, which
        // the invariant forbids unless the retirement finds a reply leaf of
        // its own; refuse the store instead and let the lane run without one.
        if let Some(branch) = crate::serve::cache::chain_branch_root(&self.cached, plan.parent) {
            let members = crate::serve::cache::chain_branch_members(&self.cached, branch);
            if members.len() + 1 > CHECKPOINTS_PER_CONVERSATION + 1
                && reply_leaf_victim(&self.cached, &members, &[]).is_none()
            {
                return Err("budget");
            }
        }
        let parent_branch_state = self
            .cached
            .iter()
            .find(|entry| entry.slot == plan.parent)
            .and_then(|entry| entry.link)
            .map(|link| (link.had_child, link.shared_or_forked));
        let now_ms = self.cache_now_ms();
        let mut released = Vec::new();
        let mut victims = Vec::new();
        let outcome = insert_checkpoint_releasing_with_victims(
            &mut self.cached,
            self.page_tokens,
            capacity_pages,
            now_ms,
            plan.key,
            row,
            Some(plan.parent),
            turn.page_base,
            page_ids,
            Some(lease),
            lease_offset,
            turn.pages.len(),
            StateArm::Speculative,
            // The reply leaf is not a turn boundary the budget should merge
            // an exact checkpoint for.
            CHECKPOINTS_PER_CONVERSATION + 1,
            &mut self.prefix_seq,
            &mut self.prefix_hook,
            &mut released,
            &mut victims,
        );
        // Attaching a speculative reply leaf under a turn prompt is not a
        // conversation fork: keep the parent's exact-branch flags as they were.
        if let Some((had_child, shared_or_forked)) = parent_branch_state {
            if let Some(link) = self
                .cached
                .iter_mut()
                .find(|entry| entry.slot == plan.parent)
                .and_then(|entry| entry.link.as_mut())
            {
                link.had_child = had_child;
                link.shared_or_forked = shared_or_forked;
            }
        }
        // A reply store's releases are reply-driven: they are the account's
        // reply rows and, if any exact or head row with a hit ever left here,
        // a named breach of the displacement invariant (the guards above make
        // that impossible; the counter is the replay's per-window witness).
        self.note_row_releases(&victims);
        self.note_row_releases(&released);
        self.note_reply_displacement(&victims);
        self.note_reply_displacement(&released);
        self.park_policy_victims(&mut victims);
        self.clear_released_entries_caused(victims, "reply_budget");
        self.clear_released_entries_caused(released, "reply_budget");
        if outcome != StoreOutcome::Stored {
            return Err(outcome.code());
        }
        if let Some(link) = self
            .cached
            .iter_mut()
            .find(|entry| entry.slot == row)
            .and_then(|entry| entry.link.as_mut())
        {
            link.reply = true;
            // The row account's stamps: this leaf's age zero is now.
            link.stored_alloc = self.ring_alloc_clock;
            link.stored_turns = self.turn_clock;
        }
        self.metrics.reply_rows_stored += 1;
        self.metrics.reply_tokens_stored += turn.reply.len() as u64;
        Ok(())
    }

    fn reply_skip(&mut self, slot: i64, reason: ReplySkip) {
        self.metrics.reply_rows_skipped += 1;
        *self
            .metrics
            .reply_skips_by_reason
            .entry(reason)
            .or_insert(0) += 1;
        serve_err!(
            "[  warn  ] Reply.   lane {slot} keeps no decode-end row: {reason} ({} skipped)",
            self.metrics.reply_rows_skipped
        );
    }

    /// Count the reply leaves among `entries` (removed from the cache by
    /// `reason`) before the caller releases them, and the row-eviction
    /// account for every chain entry among them.
    pub(crate) fn note_reply_releases(&mut self, entries: &[CachedPrefix], reason: &'static str) {
        for _ in entries.iter().filter(|entry| entry.is_reply()) {
            self.prefix_hook.reply_evicted(reason);
        }
        self.note_row_releases(entries);
    }

    /// The row-eviction account for `entries` (removed from the cache): every
    /// chain row that left under pressure, by kind, hit status and age
    /// (`ember_prefix_rows_evicted_total{kind}` and the replay's histograms).
    /// Ownership invalidations that merely overwrite bytes do not call this.
    pub(crate) fn note_row_releases(&mut self, entries: &[CachedPrefix]) {
        for entry in entries {
            let Some(kind) = entry.row_kind() else {
                continue;
            };
            let ever_hit = entry.was_hit();
            let age = entry.row_age(self.ring_alloc_clock, self.turn_clock);
            self.prefix_hook.row_released(kind, ever_hit);
            super::metrics::RowReleaseAges::record(
                &mut self.metrics.row_release_ages,
                kind,
                ever_hit,
                age,
            );
            // The invariant: a reply row never displaces a prefix row that
            // has been hit. Every reply-driven release site guards this; a
            // released hit exact/head row here means a path lost its guard,
            // so the caller names the displacement.
        }
    }

    /// Count a reply-driven release of a hit exact or head row: the invariant
    /// `reply_row_displacements` breach the replay asserts per window.
    fn note_reply_displacement(&mut self, entries: &[CachedPrefix]) {
        for entry in entries {
            if !entry.is_reply() && entry.row_kind().is_some() && entry.was_hit() {
                self.reply_row_displacements += 1;
            }
        }
    }

    /// Remove the named reply leaves and clear their bytes. `reason` is the
    /// `ember_reply_rows_evicted_total` label.
    pub(crate) fn retire_reply_slots(&mut self, slots: &[i64], reason: &'static str) {
        if slots.is_empty() {
            return;
        }
        let mut released = Vec::with_capacity(slots.len());
        if slots.len() == 1 {
            let slot = slots[0];
            if let Some(index) = self.cached.iter().position(|entry| entry.slot == slot) {
                released.extend(self.cached.remove(index));
                self.prefix_hook.evicted();
                self.prefix_hook.reply_evicted(reason);
            }
        } else if slots.len() <= 16 {
            let mut extracted: [Option<CachedPrefix>; 16] = std::array::from_fn(|_| None);
            let old = std::mem::take(&mut self.cached);
            self.cached.reserve(old.len().saturating_sub(slots.len()));
            for entry in old {
                if let Some(pos) = slots.iter().position(|&slot| slot == entry.slot) {
                    if extracted[pos].is_none() {
                        extracted[pos] = Some(entry);
                        continue;
                    }
                }
                self.cached.push_back(entry);
            }
            for entry in extracted.into_iter().take(slots.len()).flatten() {
                released.push(entry);
                self.prefix_hook.evicted();
                self.prefix_hook.reply_evicted(reason);
            }
        } else {
            let mut order: std::collections::HashMap<i64, usize> =
                std::collections::HashMap::with_capacity(slots.len());
            for (pos, &slot) in slots.iter().enumerate() {
                order.entry(slot).or_insert(pos);
            }
            let mut extracted: Vec<Option<CachedPrefix>> = (0..slots.len()).map(|_| None).collect();
            let old = std::mem::take(&mut self.cached);
            self.cached.reserve(old.len().saturating_sub(slots.len()));
            for entry in old {
                if let Some(&pos) = order.get(&entry.slot) {
                    if extracted[pos].is_none() {
                        extracted[pos] = Some(entry);
                        continue;
                    }
                }
                self.cached.push_back(entry);
            }
            for entry in extracted.into_iter().flatten() {
                released.push(entry);
                self.prefix_hook.evicted();
                self.prefix_hook.reply_evicted(reason);
            }
        }
        self.note_row_releases(&released);
        // A superseded reply is intentionally forgotten, not under pressure.
        // Copying it here would add DMA to an ordinary turn's finish.
        if matches!(reason, "ring" | "reply_row") {
            self.park_policy_victims(&mut released);
        }
        self.clear_released_entries_caused(released, "reply_replaced");
    }

    /// A hit admitted from the reply leaf at `leaf`: the leaf takes over the
    /// row of the exact end it extends. That parent (`P_k`) is merged into
    /// the leaf (`P_k + G − 1`), which absorbs its lease, hangs from its
    /// parent and is an ordinary exact boundary from now on. The parent's row
    /// is free before this turn allocates its own destination row, so the
    /// continued turn holds the rows `--exact-continue` would: one restore
    /// source and one destination.
    ///
    /// Only a full ring takes the row over. While a free row is left the
    /// leaf's extra row costs no other entry anything, and the finish-time
    /// fold keeps `P_k`, which a re-send of turn k restores exactly; after a
    /// takeover that re-send restores the previous boundary and prefills
    /// turn k's new messages.
    ///
    /// The parent stays when merging it would lose a boundary a later
    /// request can still need or touch a reader: pinned, shared, poisoned, a
    /// head, the branch root (a ladder's warm pass replays first turns, the
    /// rule `reclaim_interior_row` keeps), a fork, or a parent a restore has
    /// admitted from since the leaf was stored — the invariant "a reply row
    /// never displaces a prefix row that has been hit": a request came back
    /// for `P_k` itself while the reply row was resident, so merging it would
    /// make that request's next re-send restore the previous boundary. A hit
    /// older than the leaf (turn k's own row-reuse extension, which counts as
    /// a hit) is the history `reclaim_interior_row` ignores too: merging such
    /// a parent is the interior reclaim `--exact-continue` does, paid by the
    /// continued (now hit) leaf, not by a speculative reply row. The
    /// finish-time fold (`fold_continued_reply`) is then the fallback. Every
    /// check is a cache fact, so every rank of a world takes the same
    /// decision.
    pub(crate) fn take_over_continued_reply(&mut self, leaf: i64) -> bool {
        if !self.reply_continue_allowed() || self.overflow.is_some() {
            return false;
        }
        // `--snapshot-overflow` (checked above): a continued leaf holds a
        // virtual Ember row, so no package row is freed by merging the
        // parent — the finish-time fold is the only continue path, and it
        // releases the Ember row.
        if self.free_ring_row().is_some() {
            return false;
        }
        let Some(entry) = self.cached.iter().find(|entry| entry.slot == leaf) else {
            return false;
        };
        if !entry.is_reply() || entry.shared_readers > 0 {
            return false;
        }
        let Some(parent) = entry.parent_slot() else {
            return false;
        };
        let leaf_seq = entry.seq;
        if crate::serve::cache::chain_branch_root(&self.cached, leaf) == Some(parent)
            || self.reserved_snapshots.contains(&parent)
            || !self.cached.iter().any(|entry| {
                entry.slot == parent
                    && !entry.in_use
                    && entry.shared_readers == 0
                    && !entry.poisoned
                    && !entry.row_reuse_inflight
                    && !entry.is_head()
                    && entry.last_used <= leaf_seq
            })
        {
            return false;
        }
        let mut released = Vec::new();
        let merged = merge_interior_slot(&mut self.cached, parent, &mut released);
        self.note_row_releases(&released);
        self.reply_row_displacements += released
            .iter()
            .filter(|entry| !entry.is_reply() && entry.last_used > leaf_seq)
            .count() as u64;
        self.clear_released_entries_caused(released, "reply_takeover");
        if merged {
            self.metrics.reply_rows_taken_over += 1;
        }
        merged
    }

    /// Fold a reply leaf a finished turn continued into that turn's exact
    /// end, its only child: the child absorbs the leaf's pages and hangs from
    /// the exact-P entry again. The fallback for a continued leaf that could
    /// not take over its parent's row at admission
    /// (`take_over_continued_reply`): the chain is then `P_k → P_k+1`, the
    /// shape `--exact-continue` keeps, so the reply costs no row and no slot
    /// of the per-conversation budget once the turn ends; a replay of either
    /// turn still restores its exact end. A leaf with a reader or a second
    /// child stays an ordinary boundary.
    pub(crate) fn fold_continued_reply(&mut self, slot: i64) {
        if !self
            .cached
            .iter()
            .any(|entry| entry.slot == slot && !entry.in_use && entry.shared_readers == 0)
        {
            return;
        }
        let mut released = Vec::new();
        let merged = merge_interior_slot(&mut self.cached, slot, &mut released);
        // The row account before the flag clear below: the folded leaf was a
        // reply leaf, and it was continued (that is why it folds), so the
        // account records a used reply row freed, not a lost one.
        self.note_row_releases(&released);
        if merged {
            self.metrics.reply_rows_folded += 1;
            // The folded leaf lives on in its child's span and lease: its row
            // is free, but no reply was lost, so it is no reply eviction.
            for entry in &mut released {
                if let Some(link) = entry.link.as_mut() {
                    link.reply = false;
                }
            }
        }
        self.clear_released_entries_caused(released, "reply_fold");
    }
}

/// Stack-backed occupancy bitset for package snapshot rings: covers up to 256
/// ring rows with zero heap allocations and falls back to a heap word vector
/// for wider rings.
enum RingBitset {
    Inline([u64; 4]),
    Heap(Vec<u64>),
}

impl RingBitset {
    #[inline]
    fn new(bits: usize) -> Self {
        let words = bits.div_ceil(64);
        if words <= 4 {
            Self::Inline([0u64; 4])
        } else {
            Self::Heap(vec![0u64; words])
        }
    }

    #[inline]
    fn words(&self) -> &[u64] {
        match self {
            Self::Inline(w) => w,
            Self::Heap(v) => v,
        }
    }

    #[inline]
    fn words_mut(&mut self) -> &mut [u64] {
        match self {
            Self::Inline(w) => w,
            Self::Heap(v) => v,
        }
    }

    #[inline]
    fn mark(&mut self, idx: usize) {
        self.words_mut()[idx >> 6] |= 1u64 << (idx & 63);
    }

    /// Scan bit indices in `lo..hi` for the lowest clear bit matching `pred`.
    #[inline]
    fn find_clear_in_range(
        &self,
        lo: usize,
        hi: usize,
        mut pred: impl FnMut(usize) -> bool,
    ) -> Option<usize> {
        if lo >= hi {
            return None;
        }
        let words = self.words();
        let first_word = lo >> 6;
        let last_word = (hi - 1) >> 6;
        for (word_idx, &word) in words
            .iter()
            .enumerate()
            .skip(first_word)
            .take(last_word - first_word + 1)
        {
            let mut free = !word;
            if word_idx == first_word {
                free &= u64::MAX << (lo & 63);
            }
            if word_idx == last_word {
                let end_bit = hi - (word_idx << 6);
                if end_bit < 64 {
                    free &= (1u64 << end_bit) - 1;
                }
            }
            let base = word_idx << 6;
            while free != 0 {
                let bit = free.trailing_zeros() as usize;
                let idx = base + bit;
                if pred(idx) {
                    return Some(idx);
                }
                free &= free - 1;
            }
        }
        None
    }

    /// Search circularly from `start` over `0..span` for the first clear bit
    /// accepted by `pred`.
    #[inline]
    fn find_clear_from(
        &self,
        span: usize,
        start: usize,
        mut pred: impl FnMut(usize) -> bool,
    ) -> Option<usize> {
        self.find_clear_in_range(start, span, &mut pred)
            .or_else(|| self.find_clear_in_range(0, start, &mut pred))
    }
}

/// Outcome of the post-launch overflow copy and single serving-stream fence in
/// [`Serving::launch_reply_snapshot`].
#[derive(Debug, PartialEq, Eq)]
enum ReplySnapshotStreamOutcome<E> {
    /// The snapshot graph and optional overflow copy both completed on the
    /// serving stream and any Engram delivery finished cleanly.
    Ok,
    /// `enqueue_overflow_copy` or `finish_engram` returned an error AFTER the
    /// serving stream was proven drained (`prefill_upload.synced()` ran).
    ErrSynced(E),
    /// The serving stream was NOT proven drained (shutdown skipped recovery or
    /// `sync_stream` itself failed): `prefill_upload` must remain unsynced and
    /// `abandoned_launch` must be raised so nothing reuses the stream or pages.
    ErrAbandoned(E),
}

/// Orchestrate the post-launch overflow copy and single serving-stream fence
/// for a reply snapshot.
///
/// When `has_overflow_scratch` is true, `enqueue_overflow_copy` runs
/// immediately after the snapshot launch on the same serving stream and BEFORE
/// the single `sync_stream` fence — collapsing two sequential
/// `cuStreamSynchronize` stalls into one while preserving strict stream order.
///
/// If `enqueue_overflow_copy` fails AFTER the snapshot graph has already been
/// launched on the stream, we still attempt the stream fence (unless shutdown
/// was requested) and finish any Engram delivery before returning the copy
/// error, so the caller cannot release the scratch row or lane pages while the
/// launched snapshot graph is still executing on the device.
#[allow(clippy::too_many_arguments)]
fn finish_reply_snapshot_stream<Ctx, E>(
    ctx: &mut Ctx,
    has_overflow_scratch: bool,
    has_engram_ticket: bool,
    enqueue_overflow_copy: impl FnOnce(&mut Ctx) -> std::result::Result<(), E>,
    shutdown_requested: impl FnOnce() -> bool,
    sync_stream: impl FnOnce(&mut Ctx) -> std::result::Result<(), E>,
    on_synced: impl FnOnce(&mut Ctx),
    finish_engram: impl FnOnce(&mut Ctx) -> std::result::Result<(), E>,
) -> ReplySnapshotStreamOutcome<E> {
    let copy_result = if has_overflow_scratch {
        enqueue_overflow_copy(ctx)
    } else {
        Ok(())
    };
    if let Err(copy_err) = copy_result {
        if !shutdown_requested() && sync_stream(ctx).is_ok() {
            on_synced(ctx);
            if has_engram_ticket {
                let _ = finish_engram(ctx);
            }
            return ReplySnapshotStreamOutcome::ErrSynced(copy_err);
        }
        return ReplySnapshotStreamOutcome::ErrAbandoned(copy_err);
    }
    if let Err(sync_err) = sync_stream(ctx) {
        return ReplySnapshotStreamOutcome::ErrAbandoned(sync_err);
    }
    on_synced(ctx);
    if has_engram_ticket {
        if let Err(engram_err) = finish_engram(ctx) {
            return ReplySnapshotStreamOutcome::ErrSynced(engram_err);
        }
    }
    ReplySnapshotStreamOutcome::Ok
}

impl Serving {
    /// A ring row no live request reserved, no entry holds and no alias
    /// covers, searched from the allocator's cursor.
    pub(crate) fn free_ring_row(&self) -> Option<i64> {
        if !self.has_snapshot_ring() {
            return None;
        }
        let span_i64 = self
            .slot_hi
            .checked_sub(self.slot_lo)
            .and_then(|d| d.checked_add(1))?;
        let span = usize::try_from(span_i64).ok()?;
        if span == 0 {
            return None;
        }
        let mut occupied = RingBitset::new(span);
        for entry in &self.cached {
            if entry.slot >= self.slot_lo && entry.slot <= self.slot_hi {
                occupied.mark((entry.slot - self.slot_lo) as usize);
            }
        }
        for &slot in &self.reserved_snapshots {
            if slot >= self.slot_lo && slot <= self.slot_hi {
                occupied.mark((slot - self.slot_lo) as usize);
            }
        }
        let start = (self.next_slot.clamp(self.slot_lo, self.slot_hi) - self.slot_lo) as usize;
        occupied
            .find_clear_from(span, start, |rel| {
                let row = self.slot_lo + rel as i64;
                self.snapshot_alias(row).is_none()
            })
            .map(|rel| self.slot_lo + rel as i64)
    }

    /// A ring row for a reply snapshot: a free one, else the least-recently
    /// used reply leaf's. An exact checkpoint is never displaced for a reply.
    /// With `--snapshot-overflow` on, the row is a virtual Ember row
    /// ([`Serving::overflow_reply_row`], which may also take a demoted exact
    /// leaf never hit) and the package ring is not consulted.
    pub(crate) fn reply_row(&mut self) -> Option<i64> {
        if self.overflow.is_some() {
            let row = self.overflow_reply_row()?;
            // One virtual row handed out: the row account's allocation clock
            // ticks once per reserved row, exact or virtual, so a leaf
            // stored into it ages from a defined point.
            self.ring_alloc_clock += 1;
            return Some(row);
        }
        if let Some(row) = self.free_ring_row() {
            // One ring row handed out: the row account's allocation clock
            // ticks once per reserved row, so the leaf stored into it ages
            // from a defined point.
            self.ring_alloc_clock += 1;
            self.next_slot = if row == self.slot_hi {
                self.slot_lo
            } else {
                row + 1
            };
            return Some(row);
        }
        let victim = reply_leaf_victim_iter(&self.cached, 0..self.cached.len(), &[])?;
        let row = self.cached[victim].slot;
        if self.reserved_snapshots.contains(&row) || self.snapshot_alias(row).is_some() {
            return None;
        }
        self.ring_alloc_clock += 1;
        self.retire_reply_slots(&[row], "reply_row");
        Some(row)
    }

    /// Drain an armed `prefill_upload` after a pre-launch failure so the pinned
    /// arena is not left stuck unsynced; if shutdown was requested or the drain
    /// fails, keep the arena unsynced and raise `abandoned_launch`.
    fn recover_unsynced_prefill_upload(&mut self, site: &'static str) {
        if !self.prefill_upload.is_unsynced() {
            return;
        }
        if !super::shutdown::requested()
            && self
                .sync_stream_watched(site, super::stall::RoundShape::prefill(None))
                .is_ok()
        {
            self.prefill_upload.synced();
        } else {
            self.abandoned_launch = true;
        }
    }

    /// Launch the boot's one-lane snapshot graph for `lane`'s live state row
    /// into ring row `row` at the committed endpoint `consumed`, wait for it,
    /// and return the completion row's refusal, if any.
    ///
    /// The launch is the prefill ladder's own snapshot rung (`mtp.rs`
    /// `mtp_prefill_launch`) staged with the lane's page list and a sequence
    /// past every round the lane committed. A CPU replay has no session: the
    /// row reads as the launch would have published it.
    fn launch_reply_snapshot(
        &mut self,
        lane: &Live,
        row: i64,
        scratch: Option<i64>,
        consumed: usize,
    ) -> Result<Option<String>> {
        let sidecar = lane
            .mtp
            .as_ref()
            .context("the reply lane has no speculative sidecar")?;
        let graph = crate::contract_stage::lane_snapshot_graph(&self.contracts)
            .context("the package declares no snapshot graph")?;
        if self.engram_full() && self.engram_consumes(&graph) {
            anyhow::bail!("{graph} consumes Engram rows");
        }
        let resume = crate::contract_stage::Resume {
            prefix_len: 0,
            prefix_slot: lane.resume.prefix_slot,
            // A virtual Ember row cannot be a graph destination: the snapshot
            // writes the transfer row and the copy below moves the bytes in.
            snapshot_slot: scratch.unwrap_or(row),
            generation: sidecar.lane.generation,
            page_base: lane.resume.page_base,
        };
        let execution_rows = self
            .mtp_catalog
            .as_ref()
            .map_or(1, crate::mtp_serve::SpeculativeCatalog::execution_rows);
        let sequence = next_wave_sequence(self.submission, sidecar.lane.last_sequence);
        // The ladder validates the page window for the prompt plus one token;
        // the lane's list is longer and the page-table row below names all of it.
        let (frame, reports) = crate::contract_stage::ladder_at_sequence(
            &self.contracts,
            self.load_plan(),
            &[graph.as_str()],
            &lane.ids,
            Some(resume),
            1,
            &lane.sampling,
            &[Some((consumed, consumed))],
            crate::contract_stage::Placement {
                slot: lane.slot,
                state_slot: lane.state_slot,
                execution_rows,
                page_base: lane.resume.page_base,
                pages: lane.pages.clone(),
                backed_pages: self.backed_pages(),
                feature_slot: -1,
                audio_feature_slot: -1,
                eos_count: None,
            },
            sequence,
        )?;
        self.submission = sequence;
        let report = reports
            .first()
            .context("the reply snapshot ladder staged no launch")?;
        let (kind, facts) = state_transfer_facts(
            &self.contracts.model.graphs,
            report,
            &resume,
            sidecar.lane.generated,
        )
        .context("the reply snapshot is not a state transfer")?;
        let row_header = if self.s.session.is_some() {
            crate::session::write_page_table_row(
                &mut self.s,
                lane.slot.max(0) as usize,
                &lane.pages,
            )?;
            let state_override = state_word_override(&self.s, &graph);
            let staged_zeros =
                self.enqueue_prefill_frame(&frame, 0, state_override, "reply snapshot staging")?;
            if super::state_write_enabled() {
                self.sync_stream_watched(
                    "reply snapshot state override",
                    super::stall::RoundShape::prefill(None),
                )?;
                self.prefill_upload.synced();
                crate::session::apply_state_writes(&mut self.s)?;
            }
            let exec = match self.ensure_built(&graph, false, None, None) {
                Ok(exec) => exec,
                Err(error) => {
                    self.recover_unsynced_prefill_upload("reply snapshot build recovery");
                    return Err(error);
                }
            };
            let ticket = match self.launch_with_engram(exec, &graph, sequence, 0, 0) {
                Ok(ticket) => ticket,
                Err(error) => {
                    self.recover_unsynced_prefill_upload("reply snapshot launch recovery");
                    return Err(error);
                }
            };
            // Enqueue the overflow D2D copy (`--snapshot-overflow`) immediately
            // behind the snapshot graph on `self.stream` and fence both with
            // one `sync_stream_watched` call (-50% stream syncs per turn).
            let shape = super::stall::RoundShape::prefill(Some((report.frame, lane.slot)));
            let stream_outcome = finish_reply_snapshot_stream(
                self,
                scratch.is_some(),
                ticket.is_some(),
                |this| {
                    let scratch = scratch.expect("checked scratch.is_some()");
                    this.overflow_copy(RowAt::Overflow(row), RowAt::Pool(scratch))
                },
                super::shutdown::requested,
                |this| this.sync_stream_watched("reply snapshot", shape),
                |this| {
                    this.prefill_upload.synced();
                },
                |this| this.finish_engram_delivery(),
            );
            drop(staged_zeros);
            drop(ticket);
            match stream_outcome {
                ReplySnapshotStreamOutcome::Ok => {}
                ReplySnapshotStreamOutcome::ErrSynced(error) => return Err(error),
                ReplySnapshotStreamOutcome::ErrAbandoned(error) => {
                    self.abandoned_launch = true;
                    return Err(error);
                }
            }
            let read = || crate::session::read_record_header_at(&self.s, report.frame, lane.slot);
            settle_state_transfer_row(kind, &resume, facts, read(), read)?
        } else {
            // A CPU replay has no session, so its rows read as the launch would
            // have published them; still run `overflow_copy` so `row_copy_probe`
            // sees the row transfer.
            if let Some(scratch) = scratch {
                self.overflow_copy(RowAt::Overflow(row), RowAt::Pool(scratch))?;
            }
            ember_core::completion::RecordHeader {
                generation: facts.generation,
                sequence: facts.sequence,
                consumed: facts.consumed,
                generated: facts.generated,
                sampled: -1,
                status: 2,
                error: 0,
                reserved: 0,
            }
        };
        // A snapshot's status 3 is the device's own failure word: the prefill
        // ladder retries it, a finished lane has nothing to retry with.
        if row_header.status == 3 {
            return Ok(Some(format!(
                "the package refused the transfer (status 3, error {})",
                row_header.error
            )));
        }
        Ok(state_transfer_refusal(kind, &resume, &row_header, facts)
            .map(|refusal| refusal.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_entry(
        slot: i64,
        parent: Option<i64>,
        reply: bool,
        in_use: bool,
        seq: u64,
        last_used: u64,
    ) -> CachedPrefix {
        let pages = 1 + (seq as usize % 5);
        let key = PackageIdentity::new(crate::prefix_cache::PrefixIdentity {
            tokens: vec![1u32; pages * 128],
            render: crate::prefix_cache::RenderIdentity {
                style: 0,
                thinking: false,
            },
            images: Vec::new(),
            page_tokens: 128,
        });
        CachedPrefix {
            key,
            slot,
            page_base: 0,
            pages: Vec::new(),
            lease: None,
            stored_pages: pages,
            page_count: pages,
            snapshot_pages: 0..0,
            in_use,
            shared_readers: 0,
            row_reuse_inflight: false,
            poisoned: false,
            host_origin: None,
            writer: None,
            seq,
            last_used,
            last_active_ms: 0,
            arm: crate::prefix_cache::StateArm::Speculative,
            chain: None,
            link: Some(ChainLink {
                parent,
                reply,
                stored_alloc: seq,
                stored_turns: seq,
                had_child: false,
                shared_or_forked: false,
            }),
        }
    }

    fn oracle_reply_leaf_victim(
        cached: &std::collections::VecDeque<CachedPrefix>,
        members: &[usize],
        protect: &[i64],
    ) -> Option<usize> {
        let parents = slots_with_children(cached);
        members
            .iter()
            .copied()
            .filter(|&index| {
                let entry = &cached[index];
                entry.is_reply()
                    && !entry.in_use
                    && !protect.contains(&entry.slot)
                    && !parents.contains(&entry.slot)
            })
            .min_by_key(|&index| {
                (
                    cached[index].last_used,
                    cached[index].seq,
                    cached[index].slot,
                )
            })
    }

    fn oracle_stale_reply_leaves(
        cached: &std::collections::VecDeque<CachedPrefix>,
        parent: i64,
    ) -> Vec<i64> {
        if !cached.iter().any(|entry| entry.is_reply() && !entry.in_use) {
            return Vec::new();
        }
        let mut slot_info: std::collections::HashMap<i64, (bool, Option<i64>)> =
            std::collections::HashMap::with_capacity(cached.len());
        let mut parents: std::collections::HashSet<i64> = std::collections::HashSet::new();
        for entry in cached {
            slot_info
                .entry(entry.slot)
                .or_insert_with(|| (entry.is_head(), entry.parent_slot()));
            if let Some(p) = entry.parent_slot() {
                parents.insert(p);
            }
        }
        let mut path: std::collections::HashSet<i64> = std::collections::HashSet::new();
        let mut current = Some(parent);
        for _ in 0..=cached.len() {
            let Some(slot) = current else {
                break;
            };
            let Some(&(is_head, next_parent)) = slot_info.get(&slot) else {
                break;
            };
            if is_head {
                break;
            }
            if !path.insert(slot) {
                break;
            }
            current = next_parent;
        }
        if path.is_empty() {
            return Vec::new();
        }
        cached
            .iter()
            .filter(|entry| {
                entry.is_reply()
                    && !entry.in_use
                    && !parents.contains(&entry.slot)
                    && entry.parent_slot().is_some_and(|slot| path.contains(&slot))
            })
            .map(|entry| entry.slot)
            .collect()
    }

    fn oracle_spare_reply_leaf_pages(
        cached: &std::collections::VecDeque<CachedPrefix>,
        page: usize,
    ) -> u64 {
        let parents = slots_with_children(cached);
        cached
            .iter()
            .filter(|entry| entry.is_reply() && !entry.in_use && !parents.contains(&entry.slot))
            .map(|entry| entry.pages(page))
            .sum()
    }

    #[test]
    fn free_ring_row_bitset_matches_hashset_oracle_inline_and_heap() {
        for rows in [1i64, 8, 64, 256, 300] {
            let mut serving = crate::serve::tests::continuation_hit_serving(128, rows);
            let lo = serving.slot_lo;
            let hi = serving.slot_hi;
            let span = hi - lo + 1;
            serving.cached.clear();
            serving.reserved_snapshots.clear();
            // Occupy most slots (plus out-of-range virtual slots) leaving a
            // sparse set of free rows near the start, middle and end.
            let mut free_set = std::collections::HashSet::new();
            free_set.insert(lo);
            free_set.insert(lo + span / 2);
            free_set.insert(hi);
            for slot in lo..=hi {
                if !free_set.contains(&slot) {
                    if (slot - lo) % 7 == 0 {
                        serving.reserved_snapshots.insert(slot);
                    } else {
                        serving
                            .cached
                            .push_back(mk_entry(slot, None, false, false, 1, 1));
                    }
                }
            }
            // Out-of-range entries must be ignored without panicking.
            serving
                .cached
                .push_back(mk_entry(lo - 5, None, false, false, 1, 1));
            serving
                .cached
                .push_back(mk_entry(hi + 50, None, false, false, 1, 1));
            serving.reserved_snapshots.insert(hi + 51);

            let oracle = |s: &Serving| -> Option<i64> {
                let occupied: std::collections::HashSet<i64> = s
                    .cached
                    .iter()
                    .map(|entry| entry.slot)
                    .filter(|&slot| slot >= s.slot_lo && slot <= s.slot_hi)
                    .collect();
                let sp = s.slot_hi - s.slot_lo + 1;
                let st = s.next_slot.clamp(s.slot_lo, s.slot_hi) - s.slot_lo;
                (0..sp)
                    .map(|step| s.slot_lo + (st + step) % sp)
                    .find(|&row| {
                        !s.reserved_snapshots.contains(&row)
                            && s.snapshot_alias(row).is_none()
                            && !occupied.contains(&row)
                    })
            };

            for cursor in [lo - 3, lo, lo + 1, lo + span / 2, hi - 1, hi, hi + 10] {
                serving.next_slot = cursor;
                assert_eq!(
                    serving.free_ring_row(),
                    oracle(&serving),
                    "rows={rows} cursor={cursor}"
                );
            }

            // Full ring must return None.
            for slot in free_set {
                serving.reserved_snapshots.insert(slot);
            }
            serving.next_slot = lo;
            assert_eq!(serving.free_ring_row(), None, "full ring rows={rows}");
        }
    }

    #[test]
    fn reply_leaf_victim_matches_oracle_on_ties_and_adversarial_descending() {
        let mut cached = std::collections::VecDeque::new();
        cached.push_back(mk_entry(10, None, false, false, 1, 1));
        // Build > 64 entries with strictly descending keys so the linear child
        // check budget (4) spills onto `build_sorted_parents`.
        for i in 0..80i64 {
            let slot = 100 + i;
            let reply = i % 3 != 0;
            let in_use = i % 11 == 0;
            let last_used = (100 - i) as u64;
            let seq = (200 - i) as u64;
            cached.push_back(mk_entry(slot, Some(10), reply, in_use, seq, last_used));
        }
        // Make several low-key reply entries non-leaves by attaching children.
        cached.push_back(mk_entry(500, Some(179), false, false, 900, 900));
        cached.push_back(mk_entry(501, Some(178), false, false, 901, 901));
        // Add two equal-key leaves to verify first-index tie breaking.
        cached.push_back(mk_entry(600, Some(10), true, false, 5, 5));
        cached.push_back(mk_entry(600, Some(10), true, false, 5, 5));

        let all: Vec<usize> = (0..cached.len()).collect();
        for protect in [&[][..], &[600], &[600, 176], &[600, 176, 175, 173]] {
            let expected = oracle_reply_leaf_victim(&cached, &all, protect);
            assert_eq!(reply_leaf_victim(&cached, &all, protect), expected);
            assert_eq!(
                reply_leaf_victim_iter(&cached, 0..cached.len(), protect),
                expected
            );
        }
    }

    #[test]
    fn stale_reply_leaves_matches_oracle_across_depths_duplicates_cycles_and_wide() {
        // 1) Deep chain (> 32 hops) triggering both `build_first_slot_index`
        //    (step >= 16) and `path_overflow` (path_len == 32), plus > 64 stale
        //    reply candidates triggering `build_sorted_parents`.
        let mut cached = std::collections::VecDeque::new();
        cached.push_back(mk_entry(1, None, false, false, 1, 1)); // head
        let mut parent = 1i64;
        for step in 2..=48i64 {
            cached.push_back(mk_entry(
                step,
                Some(parent),
                false,
                false,
                step as u64,
                step as u64,
            ));
            parent = step;
        }
        // Attach 70 reply leaves across the chain (> 64 candidate mask spill).
        for k in 0..70i64 {
            let p = 2 + (k % 47);
            let slot = 1000 + k;
            cached.push_back(mk_entry(
                slot,
                Some(p),
                true,
                k % 17 == 0,
                500 + k as u64,
                1,
            ));
        }
        // Give one reply leaf a child and add a duplicate slot for another.
        cached.push_back(mk_entry(2000, Some(1005), false, false, 900, 900));
        cached.push_back(mk_entry(1005, Some(10), true, false, 901, 1));
        // Add a duplicate entry for slot 20 later in the deque that falsely
        // claims `is_head = true`; first-occurrence semantics must ignore it.
        cached.push_back(mk_entry(20, None, false, false, 902, 902));
        // Add an unrelated conversation off head 1 whose reply leaf must NOT be stale.
        cached.push_back(mk_entry(3000, Some(1), false, false, 903, 903));
        cached.push_back(mk_entry(3001, Some(3000), true, false, 904, 904));

        for probe in [1, 2, 10, 20, 48, 3000, 9999] {
            assert_eq!(
                stale_reply_leaves(&cached, probe),
                oracle_stale_reply_leaves(&cached, probe),
                "deep/wide probe={probe}"
            );
        }

        // 2) Cyclic parent links must terminate identically to the oracle.
        let mut cyclic = std::collections::VecDeque::new();
        cyclic.push_back(mk_entry(10, Some(11), false, false, 1, 1));
        cyclic.push_back(mk_entry(11, Some(10), false, false, 2, 2));
        cyclic.push_back(mk_entry(12, Some(10), true, false, 3, 3));
        cyclic.push_back(mk_entry(13, Some(11), true, false, 4, 4));
        assert_eq!(
            stale_reply_leaves(&cyclic, 10),
            oracle_stale_reply_leaves(&cyclic, 10)
        );
    }

    #[test]
    fn spare_reply_leaf_pages_matches_oracle_inline_and_heap() {
        for count in [0usize, 10, 40] {
            let mut cached = std::collections::VecDeque::new();
            cached.push_back(mk_entry(1, None, false, false, 1, 1));
            for i in 0..count {
                let slot = 100 + i as i64;
                cached.push_back(mk_entry(
                    slot,
                    Some(1),
                    true,
                    i % 7 == 0,
                    (i + 2) as u64,
                    (i + 2) as u64,
                ));
            }
            if count > 3 {
                cached.push_back(mk_entry(999, Some(102), false, false, 999, 999));
                // Duplicate slot of a parented reply must also be excluded.
                cached.push_back(mk_entry(102, Some(1), true, false, 1000, 1000));
            }
            assert_eq!(
                spare_reply_leaf_pages(&cached, 128),
                oracle_spare_reply_leaf_pages(&cached, 128),
                "count={count}"
            );
        }
    }

    #[test]
    fn finish_reply_snapshot_stream_single_fence_order_and_error_drains() {
        // Happy path with overflow scratch: D2D copy is enqueued BEFORE the
        // single stream sync, then on_synced and finish_engram run once.
        let mut events: Vec<&'static str> = Vec::new();
        let outcome = finish_reply_snapshot_stream(
            &mut events,
            true,
            true,
            |log| {
                log.push("overflow_copy");
                Ok::<(), &'static str>(())
            },
            || false,
            |log| {
                log.push("sync");
                Ok(())
            },
            |log| log.push("on_synced"),
            |log| {
                log.push("finish_engram");
                Ok(())
            },
        );
        assert_eq!(outcome, ReplySnapshotStreamOutcome::Ok);
        assert_eq!(
            events,
            ["overflow_copy", "sync", "on_synced", "finish_engram"]
        );

        // Happy path without overflow scratch or engram ticket: single sync.
        let mut events: Vec<&'static str> = Vec::new();
        let outcome = finish_reply_snapshot_stream(
            &mut events,
            false,
            false,
            |log| {
                log.push("overflow_copy");
                Ok::<(), &'static str>(())
            },
            || false,
            |log| {
                log.push("sync");
                Ok(())
            },
            |log| log.push("on_synced"),
            |log| {
                log.push("finish_engram");
                Ok(())
            },
        );
        assert_eq!(outcome, ReplySnapshotStreamOutcome::Ok);
        assert_eq!(events, ["sync", "on_synced"]);

        // overflow_copy error with healthy recovery drain: stream is drained,
        // on_synced and finish_engram run, returns ErrSynced.
        let mut events: Vec<&'static str> = Vec::new();
        let outcome = finish_reply_snapshot_stream(
            &mut events,
            true,
            true,
            |log| {
                log.push("overflow_copy");
                Err("copy_err")
            },
            || false,
            |log| {
                log.push("sync");
                Ok(())
            },
            |log| log.push("on_synced"),
            |log| {
                log.push("finish_engram");
                Ok(())
            },
        );
        assert_eq!(outcome, ReplySnapshotStreamOutcome::ErrSynced("copy_err"));
        assert_eq!(
            events,
            ["overflow_copy", "sync", "on_synced", "finish_engram"]
        );

        // overflow_copy error while shutdown is requested: recovery drain is
        // skipped, on_synced does NOT run, returns ErrAbandoned.
        let mut events: Vec<&'static str> = Vec::new();
        let outcome = finish_reply_snapshot_stream(
            &mut events,
            true,
            true,
            |log| {
                log.push("overflow_copy");
                Err("copy_err")
            },
            || true,
            |log| {
                log.push("sync");
                Ok(())
            },
            |log| log.push("on_synced"),
            |log| {
                log.push("finish_engram");
                Ok(())
            },
        );
        assert_eq!(
            outcome,
            ReplySnapshotStreamOutcome::ErrAbandoned("copy_err")
        );
        assert_eq!(events, ["overflow_copy"]);

        // overflow_copy error + recovery sync error: on_synced does NOT run,
        // returns ErrAbandoned with original copy error.
        let mut events: Vec<&'static str> = Vec::new();
        let outcome = finish_reply_snapshot_stream(
            &mut events,
            true,
            true,
            |log| {
                log.push("overflow_copy");
                Err("copy_err")
            },
            || false,
            |log| {
                log.push("sync");
                Err("sync_err")
            },
            |log| log.push("on_synced"),
            |log| {
                log.push("finish_engram");
                Ok(())
            },
        );
        assert_eq!(
            outcome,
            ReplySnapshotStreamOutcome::ErrAbandoned("copy_err")
        );
        assert_eq!(events, ["overflow_copy", "sync"]);

        // Normal sync failure: on_synced and finish_engram do NOT run.
        let mut events: Vec<&'static str> = Vec::new();
        let outcome = finish_reply_snapshot_stream(
            &mut events,
            true,
            true,
            |log| {
                log.push("overflow_copy");
                Ok(())
            },
            || false,
            |log| {
                log.push("sync");
                Err("sync_err")
            },
            |log| log.push("on_synced"),
            |log| {
                log.push("finish_engram");
                Ok(())
            },
        );
        assert_eq!(
            outcome,
            ReplySnapshotStreamOutcome::ErrAbandoned("sync_err")
        );
        assert_eq!(events, ["overflow_copy", "sync"]);

        // Engram delivery failure after proven sync: returns ErrSynced.
        let mut events: Vec<&'static str> = Vec::new();
        let outcome = finish_reply_snapshot_stream(
            &mut events,
            true,
            true,
            |log| {
                log.push("overflow_copy");
                Ok(())
            },
            || false,
            |log| {
                log.push("sync");
                Ok(())
            },
            |log| log.push("on_synced"),
            |log| {
                log.push("finish_engram");
                Err("engram_err")
            },
        );
        assert_eq!(outcome, ReplySnapshotStreamOutcome::ErrSynced("engram_err"));
        assert_eq!(
            events,
            ["overflow_copy", "sync", "on_synced", "finish_engram"]
        );
    }

    #[test]
    fn retire_reply_slots_small_path_preserves_order_and_duplicate_slot_semantics() {
        let mut serving = crate::serve::tests::continuation_hit_serving(128, 16);
        serving.cached.clear();
        for slot in [10, 11, 12, 11, 13, 14] {
            serving
                .cached
                .push_back(mk_entry(slot, None, true, false, slot as u64, slot as u64));
        }
        // Duplicate slot 11 in `slots` and missing slot 99 must retire only the
        // first entry with slot 11 and the single entry with slot 13.
        serving.retire_reply_slots(&[13, 11, 11, 99], "superseded");
        let kept: Vec<i64> = serving.cached.iter().map(|entry| entry.slot).collect();
        assert_eq!(kept, vec![10, 12, 11, 14]);
    }
}
