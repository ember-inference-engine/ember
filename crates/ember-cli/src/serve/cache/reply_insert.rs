//! Reply-continuation fold and shared-precheck insertion entrypoints.

use super::{
    index, insert_checkpoint_releasing_with_victims_chain_and_share_impl, merge_interior_indices,
    CachedPrefix, InsertPrecheck, ServingPrefixHook, StoreOutcome,
};
use crate::prefix_cache::PackageIdentity;

/// Single-pass fallback for [`crate::serve::Serving::fold_continued_reply`]:
/// fuses the idle pre-check (`any(slot && !in_use && shared_readers == 0)`)
/// with [`super::merge_interior_slot`]'s first-slot-match and unique-child
/// semantics in one contiguous scan.
pub(crate) fn merge_idle_interior_slot(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    slot: i64,
    released: &mut Vec<CachedPrefix>,
) -> bool {
    let mut index: Option<usize> = None;
    let mut any_idle = false;
    let mut child_index: Option<usize> = None;
    for (at, entry) in cached.iter().enumerate() {
        #[cfg(test)]
        crate::serve::reply_continue::note_fold_scan_entry();
        if entry.slot == slot {
            if index.is_none() {
                index = Some(at);
            }
            if !entry.in_use && entry.shared_readers == 0 {
                any_idle = true;
            }
        }
        if entry.parent_slot() == Some(slot) {
            if child_index.is_some() {
                return false;
            }
            child_index = Some(at);
        }
    }
    if !any_idle {
        return false;
    }
    let (Some(index), Some(child_index)) = (index, child_index) else {
        return false;
    };
    merge_interior_indices(cached, index, child_index, released)
}

pub(crate) fn precheck_checkpoint_insert_at(
    cached: &std::collections::VecDeque<CachedPrefix>,
    slot: i64,
    parent_slot: Option<i64>,
    capacity_pages: Option<u64>,
    page_tokens: usize,
    budget: usize,
) -> InsertPrecheck {
    index::precheck_checkpoint_insert(
        cached,
        slot,
        parent_slot,
        capacity_pages.is_some(),
        page_tokens.max(1),
        budget,
    )
}

/// Like [`super::insert_checkpoint_releasing_with_victims_and_chain`], also
/// returning a fail-closed non-policy probe (`true` on any early reject before
/// precheck, any prior resident child of `parent_slot`, or any duplicate
/// `parent_slot` alias) so `fold_continued_reply` can take its O(1) adjacent
/// fast path without mutating `ChainLink` eviction-policy flags.
#[allow(clippy::too_many_arguments)]
pub(crate) fn insert_checkpoint_releasing_with_victims_and_chain_fold_probe(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    page_tokens: usize,
    capacity_pages: Option<u64>,
    continuations: Option<&crate::serve::continuations::ContinuationStore>,
    now_ms: u64,
    key: PackageIdentity,
    slot: i64,
    parent_slot: Option<i64>,
    page_base: i64,
    page_ids: Vec<i32>,
    lease: Option<&mut ember_core::PageLease>,
    lease_offset: usize,
    page_count: usize,
    arm: crate::prefix_cache::StateArm,
    budget: usize,
    next_seq: &mut u64,
    hook: &mut ServingPrefixHook,
    released: &mut Vec<CachedPrefix>,
    victims: &mut Vec<CachedPrefix>,
    prebuilt_chain: Option<std::sync::Arc<crate::session_cache::BlockChain>>,
) -> (StoreOutcome, bool) {
    let mut extra_child = true;
    let outcome = insert_checkpoint_releasing_with_victims_chain_and_share_impl(
        cached,
        page_tokens,
        capacity_pages,
        continuations,
        now_ms,
        key,
        slot,
        parent_slot,
        page_base,
        page_ids,
        lease,
        lease_offset,
        page_count,
        arm,
        budget,
        next_seq,
        hook,
        released,
        victims,
        prebuilt_chain,
        None,
        None,
        Some(&mut extra_child),
    );
    (outcome, extra_child)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn insert_reply_checkpoint_releasing_with_victims_chain_and_share(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    page_tokens: usize,
    capacity_pages: Option<u64>,
    continuations: Option<&crate::serve::continuations::ContinuationStore>,
    now_ms: u64,
    key: PackageIdentity,
    slot: i64,
    parent_slot: Option<i64>,
    page_base: i64,
    page_ids: Vec<i32>,
    lease: Option<&mut ember_core::PageLease>,
    lease_offset: usize,
    page_count: usize,
    arm: crate::prefix_cache::StateArm,
    budget: usize,
    next_seq: &mut u64,
    hook: &mut ServingPrefixHook,
    released: &mut Vec<CachedPrefix>,
    victims: &mut Vec<CachedPrefix>,
    prebuilt_chain: Option<std::sync::Arc<crate::session_cache::BlockChain>>,
    dropped_prefix_share: Option<&mut Option<ember_core::PageLease>>,
    precheck: InsertPrecheck,
) -> StoreOutcome {
    insert_checkpoint_releasing_with_victims_chain_and_share_impl(
        cached,
        page_tokens,
        capacity_pages,
        continuations,
        now_ms,
        key,
        slot,
        parent_slot,
        page_base,
        page_ids,
        lease,
        lease_offset,
        page_count,
        arm,
        budget,
        next_seq,
        hook,
        released,
        victims,
        prebuilt_chain,
        dropped_prefix_share,
        Some(precheck),
        None,
    )
}

#[cfg(test)]
std::thread_local! {
    static PREFIX_PAGES_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(super) fn note_prefix_pages_visit() {
    PREFIX_PAGES_VISITS.with(|c| c.set(c.get() + 1));
}

#[cfg(test)]
pub(crate) fn reset_prefix_pages_visits() {
    PREFIX_PAGES_VISITS.with(|c| c.set(0));
}

#[cfg(test)]
pub(crate) fn prefix_pages_visits() -> usize {
    PREFIX_PAGES_VISITS.with(std::cell::Cell::get)
}
