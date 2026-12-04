//! The checkpoint store's tests: chain parents by
//! arm, capacity and branch-budget eviction order, shared-head budgets.

use super::*;
use crate::prefix_cache::ContinuationMode;
use crate::serve::tests::{
    cached, continuation_hit_serving, declare_restore_graph, identity_for,
    store_pooled_entry, synthetic_span, test_boot,
};


/// A speculative store must not choose a dense-staged checkpoint as its
/// chain parent.
///
/// The row a speculative prefill stages is the speculative block base; a
/// dense row's draft regions were never written. Linking the two trips
/// `insert_checkpoint_releasing`'s arm invariant, so the parent search must
/// skip a dense row for a speculative store. A dense store may still
/// continue either arm: it consumes only the ordinary-execution bytes both
/// rows hold.
#[test]
fn a_speculative_store_never_chains_under_a_dense_row() {
    const PAGE: usize = 16;
    #[allow(clippy::too_many_arguments)]
    fn store(
        cached: &mut std::collections::VecDeque<CachedPrefix>,
        pool: &PagePool,
        boot: &PrefixBoot,
        tokens: &[u32],
        slot: i64,
        parent: Option<i64>,
        arm: crate::prefix_cache::StateArm,
        seq: &mut u64,
        hook: &mut ServingPrefixHook,
        released: &mut Vec<CachedPrefix>,
    ) {
        assert!(tokens.len().is_multiple_of(PAGE));
        let mut lease = pool.lease(tokens.len() / PAGE).expect("the window lease");
        let page_ids: Vec<i32> = lease.pages().iter().map(|id| *id as i32).collect();
        let offset = parent
            .and_then(|slot| cached.iter().find(|entry| entry.slot == slot))
            .map_or(0, |entry| entry.stored_pages);
        let key = boot.key(
            tokens.to_vec(),
            prefix_render(false, &ember_core::RenderOptions::default()),
        );
        assert_eq!(
            insert_checkpoint_releasing(
                cached,
                PAGE,
                None,
                0,
                key,
                slot,
                parent,
                0,
                page_ids,
                Some(&mut lease),
                offset,
                tokens.len(),
                arm,
                CHECKPOINTS_PER_CONVERSATION,
                seq,
                hook,
                released,
            ),
            StoreOutcome::Stored
        );
    }

    let pool = PagePool::new(16);
    let boot = test_boot(0x11, PAGE as u32);
    let mut cached = std::collections::VecDeque::new();
    let mut hook = ServingPrefixHook::new();
    let mut seq = 0u64;
    let mut released = Vec::new();
    let dense_head: Vec<u32> = (0..32).collect();
    let dense_child: Vec<u32> = (0..48).collect();
    let spec_head: Vec<u32> = (0..16).collect();
    store(
        &mut cached,
        &pool,
        &boot,
        &dense_head,
        1,
        None,
        crate::prefix_cache::StateArm::Dense,
        &mut seq,
        &mut hook,
        &mut released,
    );
    store(
        &mut cached,
        &pool,
        &boot,
        &dense_child,
        2,
        Some(1),
        crate::prefix_cache::StateArm::Dense,
        &mut seq,
        &mut hook,
        &mut released,
    );
    store(
        &mut cached,
        &pool,
        &boot,
        &spec_head,
        3,
        None,
        crate::prefix_cache::StateArm::Speculative,
        &mut seq,
        &mut hook,
        &mut released,
    );
    let next: Vec<u32> = (0..64).collect();
    let key = boot.key(
        next.clone(),
        prefix_render(false, &ember_core::RenderOptions::default()),
    );
    assert_eq!(
        chain_parent_slot(&cached, &key, &next, crate::prefix_cache::StateArm::Dense),
        Some(2),
        "a dense store takes the longest predecessor, whatever its arm"
    );
    assert_eq!(
        chain_parent_slot(
            &cached,
            &key,
            &next,
            crate::prefix_cache::StateArm::Speculative
        ),
        Some(3),
        "a speculative store skips the longer dense row for its own arm"
    );
    released.extend(cached.drain(..).filter(|entry| entry.slot == 3));
    assert_eq!(
        chain_parent_slot(
            &cached,
            &key,
            &next,
            crate::prefix_cache::StateArm::Speculative
        ),
        None,
        "with no same-arm predecessor a speculative store starts its own chain"
    );
}

/// A capacity eviction takes a checkpoint outside the active window before
/// one a conversation touched a moment ago, even when the LRU clock says
/// the cold entry is newer.
#[test]
fn a_capacity_eviction_takes_a_cold_checkpoint_before_a_hot_one() {
    const PAGE: usize = 16;
    let pool = PagePool::new(8);
    let boot = test_boot(0x11, PAGE as u32);
    let mut cached = std::collections::VecDeque::new();
    let mut hook = ServingPrefixHook::new();
    let mut seq = 0u64;
    let mut released = Vec::new();
    let mut store = |tokens: &[u32], slot: i64, now_ms: u64| {
        let key = boot.key(
            tokens.to_vec(),
            prefix_render(false, &ember_core::RenderOptions::default()),
        );
        let mut lease = pool.lease(1).expect("one page");
        let pages: Vec<i32> = lease.pages().iter().map(|id| *id as i32).collect();
        assert_eq!(
            insert_checkpoint_releasing(
                &mut cached,
                PAGE,
                None,
                now_ms,
                key,
                slot,
                None,
                0,
                pages,
                Some(&mut lease),
                0,
                1,
                crate::prefix_cache::StateArm::Dense,
                CHECKPOINTS_PER_CONVERSATION,
                &mut seq,
                &mut hook,
                &mut released,
            ),
            StoreOutcome::Stored
        );
    };
    store(&(0..16).collect::<Vec<u32>>(), 1, 1_000);
    store(&(100..116).collect::<Vec<u32>>(), 2, 99_500);
    // `cached[0]` is the hot entry and `cached[1]` the cold one. The hot
    // entry is older in the LRU clock; only the activity window
    // distinguishes them, and the cold one must be the victim.
    cached[0].last_used = 1;
    cached[1].last_used = 100;
    assert!(cache_entry_active(&cached[0], 100_000));
    assert!(!cache_entry_active(&cached[1], 100_000));

    let now_ms = 100_000;
    let key = boot.key(
        (200..216).collect::<Vec<u32>>(),
        prefix_render(false, &ember_core::RenderOptions::default()),
    );
    let mut lease = pool.lease(1).expect("one page");
    let pages: Vec<i32> = lease.pages().iter().map(|id| *id as i32).collect();
    released.clear();
    assert_eq!(
        insert_checkpoint_releasing(
            &mut cached,
            PAGE,
            Some(2),
            now_ms,
            key,
            3,
            None,
            0,
            pages,
            Some(&mut lease),
            0,
            1,
            crate::prefix_cache::StateArm::Dense,
            CHECKPOINTS_PER_CONVERSATION,
            &mut seq,
            &mut hook,
            &mut released,
        ),
        StoreOutcome::Stored
    );
    assert_eq!(
        released.iter().map(|entry| entry.slot).collect::<Vec<_>>(),
        vec![1],
        "the cold checkpoint is the victim, not the hot one"
    );
    let slots: Vec<i64> = cached.iter().map(|entry| entry.slot).collect();
    assert!(
        slots.contains(&2),
        "the recently active checkpoint survives"
    );
}

/// The per-branch budget merges a cold interior checkpoint before a hot
/// one, even when the hot interior is older in the LRU clock, and never
/// touches a sibling branch under the same shared head.
#[test]
fn the_branch_budget_merges_a_cold_interior_before_a_hot_one() {
    const PAGE: usize = 16;
    const BUDGET: usize = 4;
    let pool = PagePool::new(64);
    let boot = test_boot(0x11, PAGE as u32);
    let mut cached: std::collections::VecDeque<CachedPrefix> = std::collections::VecDeque::new();
    let mut hook = ServingPrefixHook::new();
    let mut seq = 0u64;
    let mut released = Vec::new();
    #[allow(clippy::too_many_arguments)]
    fn store(
        cached: &mut std::collections::VecDeque<CachedPrefix>,
        pool: &PagePool,
        boot: &PrefixBoot,
        tokens: &[u32],
        slot: i64,
        parent: Option<i64>,
        now_ms: u64,
        budget: usize,
        seq: &mut u64,
        hook: &mut ServingPrefixHook,
        released: &mut Vec<CachedPrefix>,
    ) {
        let key = boot.key(
            tokens.to_vec(),
            prefix_render(false, &ember_core::RenderOptions::default()),
        );
        let mut lease = pool.lease(tokens.len() / PAGE).expect("the span's pages");
        let pages: Vec<i32> = lease.pages().iter().map(|id| *id as i32).collect();
        let offset = parent
            .and_then(|slot| cached.iter().find(|entry| entry.slot == slot))
            .map_or(0, |entry| entry.stored_pages);
        assert_eq!(
            insert_checkpoint_releasing(
                cached,
                PAGE,
                None,
                now_ms,
                key,
                slot,
                parent,
                0,
                pages,
                Some(&mut lease),
                offset,
                tokens.len() / PAGE,
                crate::prefix_cache::StateArm::Dense,
                budget,
                seq,
                hook,
                released,
            ),
            StoreOutcome::Stored
        );
    }
    let head: Vec<u32> = (0..16).collect();
    let span = |extra: u32, pages: u32| {
        let mut tokens = head.clone();
        tokens.extend(extra..extra + pages * 16);
        tokens
    };
    let a0 = span(0, 1);
    let a1 = span(0, 2);
    let a2 = span(0, 3);
    let a3 = span(0, 4);
    let a4 = span(0, 5);
    let b0 = span(100, 1);
    let b1 = span(100, 2);
    store(
        &mut cached,
        &pool,
        &boot,
        &head,
        1,
        None,
        1_000,
        BUDGET,
        &mut seq,
        &mut hook,
        &mut released,
    );
    for (tokens, slot, parent) in [
        (&a0, 2, 1),
        (&a1, 3, 2),
        (&a2, 4, 3),
        (&a3, 5, 4),
        (&b0, 6, 1),
        (&b1, 7, 6),
    ] {
        store(
            &mut cached,
            &pool,
            &boot,
            tokens,
            slot,
            Some(parent),
            1_000,
            BUDGET,
            &mut seq,
            &mut hook,
            &mut released,
        );
    }
    // Branch A is slots 2..=5 (four members, at its budget); branch B is
    // 6..=7. Slot 3 is hot, slot 4 is cold, slot 5 is hot. The next A store
    // leaves A one over budget, so the cold interior merges into its only
    // child. Branch B is a sibling and is not a candidate.
    for (slot, last_used) in [(3, 100), (4, 1), (5, 50)] {
        let at = cached
            .iter()
            .position(|entry| entry.slot == slot)
            .expect("the branch slot is resident");
        cached[at].last_used = last_used;
    }
    released.clear();
    store(
        &mut cached,
        &pool,
        &boot,
        &a4,
        8,
        Some(5),
        99_900,
        BUDGET,
        &mut seq,
        &mut hook,
        &mut released,
    );
    assert_eq!(cached.len(), BUDGET + 3, "head + A's four + B's two");
    assert_eq!(
        released.iter().map(|entry| entry.slot).collect::<Vec<_>>(),
        vec![4],
        "the cold interior in A merges; hot A and sibling B survive"
    );
    for slot in [2, 3, 5, 6, 7, 8] {
        assert!(
            cached.iter().any(|entry| entry.slot == slot),
            "slot {slot} survives"
        );
    }
}

/// A shared preamble's budget grows with its branches: four sessions that
/// adopt one 4,096-token head each keep three turn checkpoints, where the
/// flat eight-checkpoint budget would evict most of them.
#[test]
fn a_shared_preamble_keeps_each_branch_checkpoint() {
    const PAGE: usize = 128;
    const HEAD: usize = 4_096;
    const BUDGET: usize = 8;
    let pool = PagePool::new(512);
    let boot = test_boot(0x11, PAGE as u32);
    let mut cached: std::collections::VecDeque<CachedPrefix> = std::collections::VecDeque::new();
    let mut hook = ServingPrefixHook::new();
    let mut seq = 0u64;
    let mut released = Vec::new();
    let head: Vec<u32> = (0..HEAD as u32).collect();
    let mut store = |tokens: &[u32], slot: i64, parent: Option<i64>, now_ms: u64| {
        let key = boot.key(
            tokens.to_vec(),
            prefix_render(false, &ember_core::RenderOptions::default()),
        );
        let mut lease = pool.lease(tokens.len() / PAGE).expect("the span's pages");
        let pages: Vec<i32> = lease.pages().iter().map(|id| *id as i32).collect();
        let offset = parent
            .and_then(|slot| cached.iter().find(|entry| entry.slot == slot))
            .map_or(0, |entry| entry.stored_pages);
        assert_eq!(
            insert_checkpoint_releasing(
                &mut cached,
                PAGE,
                None,
                now_ms,
                key,
                slot,
                parent,
                0,
                pages,
                Some(&mut lease),
                offset,
                tokens.len() / PAGE,
                crate::prefix_cache::StateArm::Dense,
                BUDGET,
                &mut seq,
                &mut hook,
                &mut released,
            ),
            StoreOutcome::Stored
        );
    };
    store(&head, 1, None, 1_000);
    let mut last_slots = Vec::new();
    for branch in 0..4i64 {
        let base = HEAD as u32 + (branch as u32) * 1_000;
        for turn in 0..3i64 {
            let slot = 10 + branch * 3 + turn;
            let parent = if turn == 0 { Some(1) } else { Some(slot - 1) };
            let mut tokens = head.clone();
            tokens.extend(base..base + (turn as u32 + 1) * PAGE as u32);
            store(&tokens, slot, parent, 2_000 + turn as u64);
            if turn == 2 {
                last_slots.push(slot);
            }
        }
    }
    assert_eq!(
        cached.len(),
        13,
        "the shared preamble keeps four branches of three checkpoints"
    );
    for slot in last_slots {
        assert!(
            cached.iter().any(|entry| entry.slot == slot),
            "branch checkpoint {slot} survives the budget"
        );
    }
}

/// A shorter store beside a longer resident checkpoint is a new reusable
/// boundary, not an equal-span duplicate.
#[test]
fn a_shorter_store_beside_a_longer_checkpoint_is_kept() {
    const PAGE: usize = 16;
    let mut serving = continuation_hit_serving(PAGE, 8);
    declare_restore_graph(&mut serving);
    let boot = serving.prefix_boot.clone().expect("prefix boot");
    let render = prefix_render(false, &serving.render);
    let long: Vec<u32> = (0..64).collect();
    let long_key = boot.key(long[..48].to_vec(), render);
    let mut long_lease = serving
        .kv_pool
        .as_ref()
        .expect("pool")
        .lease(4)
        .expect("long pages");
    let long_pages: Vec<i32> = long_lease
        .pages()
        .iter()
        .take(3)
        .map(|id| *id as i32)
        .collect();
    let mut released = Vec::new();
    assert_eq!(
        insert_checkpoint_releasing(
            &mut serving.cached,
            PAGE,
            None,
            0,
            long_key,
            1,
            None,
            0,
            long_pages,
            Some(&mut long_lease),
            0,
            4,
            StateArm::Dense,
            8,
            &mut serving.prefix_seq,
            &mut serving.prefix_hook,
            &mut released,
        ),
        StoreOutcome::Stored
    );
    assert_eq!(serving.cached[0].key.span(), 48);

    let mut short_lease = serving
        .kv_pool
        .as_ref()
        .expect("pool")
        .lease(4)
        .expect("short pages");
    let short_pages: Vec<i32> = short_lease
        .pages()
        .iter()
        .take(2)
        .map(|id| *id as i32)
        .collect();
    assert!(
        serving.prefix_store(
            &long,
            32,
            32,
            false,
            2,
            0,
            &short_pages,
            Some(&mut short_lease),
            4,
            StateArm::Dense,
            &[],
            false,
        ),
        "the shorter span stored beside the longer checkpoint"
    );
    assert_eq!(
        serving
            .metrics
            .session_store_suppressed
            .get("equal_span")
            .copied()
            .unwrap_or(0),
        0,
        "only an exact-span store is an equal-span duplicate"
    );
    assert_eq!(serving.cached.len(), 2, "the longer checkpoint survived");

    let short_prompt: Vec<u32> = (0..40).collect();
    let short_hit = serving
        .prefix_admit(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            &short_prompt,
            8,
            false,
            false,
            &[],
            false,
            PrefixOwnership::Single,
            0,
            true,
        )
        .expect("the short prompt admits");
    assert_eq!(short_hit.resume.prefix_len, 32);
    serving.prefix_finish_hit(
        short_hit.ticket,
        short_hit.resume.prefix_len,
        short_hit.resume.prefix_slot,
        short_hit.resume.snapshot_slot,
    );

    let long_prompt: Vec<u32> = (0..64).collect();
    let long_hit = serving
        .prefix_admit(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            &long_prompt,
            8,
            false,
            false,
            &[],
            false,
            PrefixOwnership::Single,
            0,
            true,
        )
        .expect("the long prompt admits");
    assert_eq!(long_hit.resume.prefix_len, 48);
}

/// A dense-staged checkpoint is restored under the dense arm.
///
/// The continuation namespace is a boot fact, so both arms of one `--mtp`
/// boot key the same entry — and the default one-lane schedule serves the
/// first turn dense and the second speculative. What they stage differs: the
/// dense arm runs ordinary execution (`Placement::execution_rows = 1`, no
/// draft state), and the speculative restore reads the row as the
/// continuation prefill wrote it. The admission therefore names the row's
/// arm (`checkpoint_arm`), and the arm chooser forces the prefill dense
/// (`ArmReason::DenseCheckpoint`) instead of refusing the checkpoint.
#[test]
fn a_dense_arm_checkpoint_restores_under_the_dense_checkpoint_arm() {
    let page = 16usize;
    let mut serving = continuation_hit_serving(page, 4);
    declare_restore_graph(&mut serving);
    let first: Vec<u32> = (0..80).collect();
    let store = serving.mtp_store_boundary(
        first.len(),
        synthetic_span(first.len(), page),
        0,
        PrefixExact::Off,
    );
    let _lease = store_pooled_entry(
        &mut serving,
        first[..store].to_vec(),
        1,
        store,
        8,
        StateArm::Dense,
    );
    let next: Vec<u32> = (0..96).collect();
    let hit = serving
        .prefix_admit(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            &next,
            8,
            false,
            false,
            &[],
            false,
            PrefixOwnership::Single,
            0,
            true,
        )
        .expect("the dense continuation admits");
    assert_eq!(hit.resume.prefix_len, store, "the dense row restores");
    assert_eq!(
        hit.checkpoint_arm,
        Some(StateArm::Dense),
        "the hit names the arm the prefill must run"
    );
    serving.prefix_finish_hit(
        hit.ticket,
        hit.resume.prefix_len,
        hit.resume.prefix_slot,
        hit.resume.snapshot_slot,
    );

    // The same span staged by the speculative arm is a second candidate.
    // Selection keeps the first on a tie, and the freshly stored entry is
    // at the head of the deque, so a speculative admission now names it.
    let _lease = store_pooled_entry(
        &mut serving,
        first[..store].to_vec(),
        2,
        store,
        8,
        StateArm::Speculative,
    );
    let hit = serving
        .prefix_admit(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            &next,
            8,
            false,
            false,
            &[],
            false,
            PrefixOwnership::Single,
            0,
            true,
        )
        .expect("the continuation admits");
    assert_eq!(hit.resume.prefix_len, store);
    assert_eq!(
        hit.resume.prefix_slot, 2,
        "the speculative-staged entry is the first same-span candidate"
    );
    assert_eq!(hit.checkpoint_arm, Some(StateArm::Speculative));
}

/// An `--mtp` boot stores a one-lane dense probe's checkpoint.
///
/// The row holds ordinary-execution bytes; a one-lane admission that
/// selects it is forced to the dense prefill (`ArmReason::DenseCheckpoint`),
/// so the probe's span is not lost. The dense store attaches as a child of
/// the shorter speculative entry (the conversation's head), not as a
/// replacement for it.
#[test]
fn a_dense_arm_store_is_kept_for_the_dense_checkpoint_arm() {
    let page = 16usize;
    let ids: Vec<u32> = (0..64).collect();
    let span = synthetic_span(ids.len(), page);
    assert_eq!(span, 48, "the fixture needs a whole page and a suffix");
    let suppressed = |serving: &Serving, reason: &str| {
        serving
            .metrics
            .session_store_suppressed
            .get(reason)
            .copied()
            .unwrap_or(0)
    };
    let mut serving = continuation_hit_serving(page, 4);
    declare_restore_graph(&mut serving);
    // The conversation's head is a chain checkpoint: the dense probe must
    // attach under it, not replace it.
    let key = serving
        .prefix_boot
        .as_ref()
        .expect("prefix boot")
        .key(ids[..32].to_vec(), prefix_render(false, &serving.render));
    let mut head_lease = serving
        .kv_pool
        .as_ref()
        .expect("pool")
        .lease(8)
        .expect("head pages");
    let head_pages: Vec<i32> = head_lease
        .pages()
        .iter()
        .take(2)
        .map(|id| *id as i32)
        .collect();
    let mut released = Vec::new();
    assert_eq!(
        insert_checkpoint_releasing(
            &mut serving.cached,
            page,
            None,
            0,
            key,
            1,
            None,
            0,
            head_pages,
            Some(&mut head_lease),
            0,
            8,
            StateArm::Speculative,
            8,
            &mut serving.prefix_seq,
            &mut serving.prefix_hook,
            &mut released,
        ),
        StoreOutcome::Stored,
        "the conversation's speculative head stores"
    );
    assert_eq!(serving.cached[0].key.span(), 32);
    let mut lease = serving
        .kv_pool
        .as_ref()
        .expect("pool")
        .lease(4)
        .expect("suffix pages");
    let pages: Vec<i32> = lease.pages().iter().take(3).map(|id| *id as i32).collect();
    let dense = serving.prefix_store(
        &ids,
        span,
        span,
        false,
        2,
        0,
        &pages,
        Some(&mut lease),
        4,
        StateArm::Dense,
        &[],
        false,
    );
    assert!(dense, "a one-lane dense probe stores its checkpoint");
    assert_eq!(suppressed(&serving, "dense_arm"), 0);
    assert_eq!(
        serving.cached.len(),
        2,
        "the shorter head and the dense child"
    );
    assert_eq!(serving.cached[0].key.span(), 48);
    assert_eq!(serving.cached[0].arm, StateArm::Dense);

    // A one-lane admission reads the dense checkpoint and names the arm
    // its prefill must run.
    let next: Vec<u32> = (0..80).collect();
    let hit = serving
        .prefix_admit(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            &next,
            8,
            false,
            false,
            &[],
            false,
            PrefixOwnership::Single,
            0,
            true,
        )
        .expect("the continuation admits");
    assert_eq!(hit.resume.prefix_len, 48);
    assert_eq!(hit.checkpoint_arm, Some(StateArm::Dense));
    serving.prefix_finish_hit(
        hit.ticket,
        hit.resume.prefix_len,
        hit.resume.prefix_slot,
        hit.resume.snapshot_slot,
    );

    // The speculative arm's own store at the same span is a second
    // checkpoint under the same head: the dense row cannot serve a
    // speculative prefill without forcing it dense, so the chain keeps one
    // child per arm.
    let mut lease = serving
        .kv_pool
        .as_ref()
        .expect("pool")
        .lease(4)
        .expect("suffix pages");
    let pages: Vec<i32> = lease.pages().iter().take(3).map(|id| *id as i32).collect();
    let spec = serving.prefix_store(
        &ids,
        span,
        span,
        false,
        3,
        0,
        &pages,
        Some(&mut lease),
        4,
        StateArm::Speculative,
        &[],
        false,
    );
    assert!(spec, "the speculative arm stores its own span");
    assert_eq!(serving.cached.len(), 3, "head plus one child per arm");
    assert_eq!(serving.cached[0].key.span(), 48);
    assert_eq!(serving.cached[0].arm, StateArm::Speculative);
}

/// A checkpoint longer than the prompt is skipped, not scored as the miss
/// reason. Its common prefix is the whole prompt, so `refusal_rank` would
/// let its generic `prefix` out-rank the pinned entry the request actually
/// continues.
#[test]
fn a_longer_checkpoint_does_not_stamp_the_miss_reason() {
    let page = 16usize;
    let boot = test_boot(0x11, page as u32);
    let live_tokens: Vec<u32> = (0..32).collect();
    let live = identity_for(&boot, &live_tokens);
    let longer = cached(&(0..48).collect::<Vec<u32>>(), 9, 0, 4);
    let matching = CachedPrefix {
        in_use: true,
        ..cached(&live_tokens[..16], 10, 32, 4)
    };
    let entries = std::collections::VecDeque::from([longer, matching]);
    let lookup = select_prefix(
        &entries,
        &live,
        live_tokens.len(),
        8,
        page,
        ContinuationMode::Ordinary,
    );
    assert_eq!(lookup.index, None);
    assert_eq!(
        lookup.reason, "in_use",
        "the longer checkpoint's whole-prompt common prefix must not out-rank the pin"
    );
}

#[test]
fn same_domain_matches_domain_digest_across_every_field() {
    use crate::prefix_cache::{AdapterIdentity, ContentDigest, ContextGeometry, EngramIdentity};
    use crate::serve::tests::test_render;
    let boot = test_boot(0x11, 16);
    let base = boot.key(vec![1, 2, 3], test_render());
    let diff_tokens = boot.key(vec![9, 8, 7, 6], test_render());
    assert!(base.same_domain(&diff_tokens));
    assert_eq!(base.domain_digest(), diff_tokens.domain_digest());

    let mut variants: Vec<PackageIdentity> = Vec::new();
    let mut k = base.clone();
    k.content_id = Some(ContentDigest::new([0x22; 32]));
    variants.push(k);
    let mut k = base.clone();
    k.content_kind = None;
    variants.push(k);
    let mut k = base.clone();
    k.weights = Some(ContentDigest::new([0x33; 32]));
    variants.push(k);
    let mut k = base.clone();
    k.tokenizer = Some(ContentDigest::new([0x44; 32]));
    variants.push(k);
    let mut k = base.clone();
    k.namespace = Some(crate::prefix_cache::CacheNamespace::new("other"));
    variants.push(k);
    let mut k = base.clone();
    k.context = Some(ContextGeometry {
        context_tokens: 8192,
        page_tokens: 16,
    });
    variants.push(k);
    let mut k = base.clone();
    k.adapter = AdapterIdentity::lora(ContentDigest::new([0x55; 32]));
    variants.push(k);
    let mut k = base.clone();
    k.engram = EngramIdentity::Full;
    variants.push(k);
    let mut k = base.clone();
    k.images_unknown = true;
    variants.push(k);
    let mut k = base.clone();
    k.prefix.render.thinking = !k.prefix.render.thinking;
    variants.push(k);
    let mut k = base.clone();
    k.prefix.page_tokens = 32;
    variants.push(k);
    let mut k = base.clone();
    k.prefix.images.push(crate::prefix_cache::ImageSpan {
        start: 0,
        len: 4,
        image: crate::prefix_cache::ImageIdentity {
            patches: 4,
            digest: [0x66; 16],
        },
    });
    variants.push(k);

    for (idx, variant) in variants.iter().enumerate() {
        assert_eq!(
            base.same_domain(variant),
            base.domain_digest() == variant.domain_digest(),
            "variant {idx} disagreed with domain_digest()"
        );
        assert!(!base.same_domain(variant), "variant {idx} should differ");
    }
}

#[test]
fn preferred_chain_match_and_borrowed_lookup_match_session_index_on_hits_and_misses() {
    use crate::serve::tests::test_render;
    let page = 16usize;
    let boot = test_boot(0x11, page as u32);
    let shared_sys: Vec<u32> = (0..64).collect();
    let mut cached = std::collections::VecDeque::new();
    let mut slot = 100i64;
    let mut seq = 1u64;
    let mut conv0_tail = Vec::new();
    for conv in 0..12u32 {
        let mut tokens = shared_sys.clone();
        for turn in 0..4usize {
            let base = 0x1000_0000 + conv * 0x10_000 + (turn as u32) * 64;
            tokens.extend((0..32u32).map(|o| base + o));
            let mut entry = cached_entry(&tokens, slot, seq);
            entry.last_used = seq;
            if conv == 1 && turn == 2 {
                entry.in_use = true;
            }
            if conv == 2 && turn == 2 {
                entry.arm = StateArm::Dense;
            }
            cached.push_front(entry);
            if conv == 0 && turn == 3 {
                conv0_tail = tokens.clone();
            }
            slot += 1;
            seq += 1;
        }
    }

    let build_index = |entries: &std::collections::VecDeque<CachedPrefix>| {
        let mut index = crate::session_cache::SessionIndex::new(page, None);
        for entry in entries {
            let chain = entry.chain.clone().expect("chain");
            let _ = index.insert_resident(
                entry.slot as u64,
                chain,
                entry.stored_pages as u32,
                entry.in_use,
                entry.last_used,
            );
        }
        index
    };

    // 1. Warm hit continuing conv 0's longest checkpoint (with 3 shorter ancestors resident).
    let mut warm = conv0_tail.clone();
    warm.extend(0x9000..0x9020);
    // 2. Exact-continue full prompt hit.
    let exact_prompt = conv0_tail.clone();
    // 3. Cold miss sharing only the 64-token system prefix.
    let mut cold_miss = shared_sys.clone();
    cold_miss.extend(0x8000..0x8080);
    // 4. Pinned continuation miss (conv 1 turn 2 has in_use = true, shorter turn 1 is free).
    let mut pinned_miss = shared_sys.clone();
    for turn in 0..3usize {
        let base = 0x1000_0000 + 0x10_000 + (turn as u32) * 64;
        pinned_miss.extend((0..32u32).map(|o| base + o));
    }
    pinned_miss.push(0x9999);
    // 5. Dense-arm refusal when dense_reader = true (conv 2 turn 2).
    let mut arm_query = shared_sys.clone();
    for turn in 0..3usize {
        let base = 0x1000_0000 + 2 * 0x10_000 + (turn as u32) * 64;
        arm_query.extend((0..32u32).map(|o| base + o));
    }
    arm_query.push(0x9998);

    for (name, ids, dense_reader, exact) in [
        ("warm", &warm, false, PrefixExact::Off),
        ("exact_full", &exact_prompt, false, PrefixExact::Continue),
        ("cold_miss", &cold_miss, false, PrefixExact::Off),
        ("pinned", &pinned_miss, false, PrefixExact::Off),
        ("arm", &arm_query, true, PrefixExact::Off),
    ] {
        let live_owned = boot.key(ids.clone(), test_render());
        let live_meta = boot.key(Vec::new(), test_render());
        let chain = std::sync::Arc::new(crate::session_cache::BlockChain::new(
            page,
            live_meta.domain_digest(),
            ids,
        ));
        let mut idx_ref = build_index(&cached);
        let expected_pref = idx_ref
            .match_longest(&chain, 0)
            .and_then(|hit| cached.iter().position(|e| e.slot == hit.id as i64));
        let got_pref = preferred_chain_match(&cached, &chain);
        assert_eq!(got_pref, expected_pref, "{name}: preferred_chain_match");

        let mut idx_ref = build_index(&cached);
        let expected = admitted_lookup_with_session_for(
            &boot,
            &cached,
            &live_owned,
            0,
            page,
            dense_reader,
            exact,
            Some(&mut idx_ref),
            Some(std::sync::Arc::clone(&chain)),
        );
        let got = admitted_lookup_with_tokens_for(
            &boot,
            &cached,
            &live_meta,
            ids,
            0,
            page,
            dense_reader,
            exact,
            true,
            Some(chain),
        );
        assert_eq!(got.index, expected.index, "{name}: lookup index");
        assert_eq!(got.reason, expected.reason, "{name}: lookup reason");
    }
}

fn cached_entry(tokens: &[u32], slot: i64, seq: u64) -> CachedPrefix {
    let mut entry = super::tests::cached(tokens, slot, 0, tokens.len() / 16);
    entry.seq = seq;
    entry.last_used = seq;
    entry
}

#[test]
fn checkpoint_and_in_place_extend_reuse_parent_chain_byte_identically() {
    use crate::serve::tests::test_render;
    let page = 16usize;
    let boot = test_boot(0x11, page as u32);
    let pool = ember_core::page_pool::PagePool::new(128);
    let mut cached = std::collections::VecDeque::new();
    let mut next_seq = 0u64;
    let mut hook = ServingPrefixHook::new();
    let mut released = Vec::new();
    let mut victims = Vec::new();

    // Turn 1: 64 tokens (4 blocks)
    let turn1: Vec<u32> = (0..64).collect();
    let mut lease1 = pool.lease(4).expect("4 pages");
    let pages1: Vec<i32> = lease1.pages().iter().map(|&p| p as i32).collect();
    let outcome = insert_checkpoint_releasing_with_victims(
        &mut cached,
        page,
        None,
        10,
        boot.key(turn1.clone(), test_render()),
        10,
        None,
        0,
        pages1.clone(),
        Some(&mut lease1),
        0,
        4,
        StateArm::Speculative,
        CHECKPOINTS_PER_CONVERSATION,
        &mut next_seq,
        &mut hook,
        &mut released,
        &mut victims,
    );
    assert_eq!(outcome, StoreOutcome::Stored);

    // Turn 2: 96 tokens (6 blocks -> only 2 new delta blocks past turn 1!)
    let turn2: Vec<u32> = (0..96).collect();
    let mut lease2 = pool.lease(2).expect("2 delta pages");
    let mut pages2 = pages1.clone();
    pages2.extend(lease2.pages().iter().map(|&p| p as i32));
    let key2 = boot.key(turn2.clone(), test_render());
    let expected_chain2 = crate::session_cache::BlockChain::new(page, key2.domain_digest(), &turn2);
    let outcome = insert_checkpoint_releasing_with_victims(
        &mut cached,
        page,
        None,
        20,
        key2,
        11,
        Some(10),
        0,
        pages2,
        Some(&mut lease2),
        0,
        6,
        StateArm::Speculative,
        CHECKPOINTS_PER_CONVERSATION,
        &mut next_seq,
        &mut hook,
        &mut released,
        &mut victims,
    );
    assert_eq!(outcome, StoreOutcome::Stored);
    let stored_chain2 = cached[0].chain.as_ref().expect("stored chain");
    assert_eq!(stored_chain2.hashes(), expected_chain2.hashes());
    assert_eq!(stored_chain2.tokens(), expected_chain2.tokens());
    assert_eq!(
        stored_chain2.hashed_blocks(),
        2,
        "checkpoint insert must extend parent chain and hash only the 2 delta blocks"
    );

    // In-place extend from 64 tokens to 112 tokens (7 blocks -> 3 new delta blocks).
    let mut legacy = std::collections::VecDeque::new();
    let mut lease_a = pool.lease(4).expect("4 pages");
    let pages_a: Vec<i32> = lease_a.pages().iter().map(|&p| p as i32).collect();
    let _ = insert_prefix_releasing_at_with_victims(
        &mut legacy,
        page,
        None,
        10,
        boot.key(turn1.clone(), test_render()),
        20,
        0,
        pages_a.clone(),
        Some(&mut lease_a),
        4,
        StateArm::Dense,
        &mut next_seq,
        &mut hook,
        &mut released,
        &mut victims,
    );
    let turn3: Vec<u32> = (0..112).collect();
    let mut lease_b = pool.lease(3).expect("3 delta pages");
    let mut pages_b = pages_a;
    pages_b.extend(lease_b.pages().iter().map(|&p| p as i32));
    let key3 = boot.key(turn3.clone(), test_render());
    let expected_chain3 = crate::session_cache::BlockChain::new(page, key3.domain_digest(), &turn3);
    let ext = extend_prefix_in_place_with_dense(
        &mut legacy,
        page,
        20,
        20,
        turn3.len(),
        key3,
        &pages_b,
        Some(&mut lease_b),
        0..0,
        None,
        30,
        StateArm::Dense,
        false,
        &mut next_seq,
        &mut released,
    );
    assert!(ext.extended, "in-place extend should succeed");
    let stored_chain3 = legacy[0].chain.as_ref().expect("extended chain");
    assert_eq!(stored_chain3.hashes(), expected_chain3.hashes());
    assert_eq!(stored_chain3.tokens(), expected_chain3.tokens());
    assert_eq!(
        stored_chain3.hashed_blocks(),
        3,
        "in-place extend must hash only the 3 new blocks"
    );
}
