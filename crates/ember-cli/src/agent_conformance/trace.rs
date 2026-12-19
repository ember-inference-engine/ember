//! The recorded trace replays and the checkpoint-chain sessions.
use super::*;

/// Every surviving checkpoint is a restore a `Cacheguard` row check accepts:
/// its advertised pages carry its lease's ownership epoch, and its span is a
/// page-whole prefix that still ends before a live replay of it plus one token.
pub(super) fn assert_trace_checkpoints_restorable(
    serving: &Serving,
    pool: &PagePool,
    prompts: &[TracePrompt],
) {
    let page = serving.page_tokens.max(1);
    let mut owned = 0u64;
    for entry in &serving.cached {
        let lease = entry
            .lease
            .as_ref()
            .unwrap_or_else(|| panic!("a pooled checkpoint owns a lease"));
        assert_eq!(lease.len(), entry.pages(page) as usize);
        owned += entry.pages(page);
        let checks: Vec<ember_core::page_pool::PageTagCheck> = entry
            .pages
            .iter()
            .map(|page| ember_core::page_pool::PageTagCheck {
                row: 0,
                slot: entry.slot,
                page: u64::from(*page as u32),
                expected: lease.tag(),
            })
            .collect();
        assert!(
            pool.verify_all(&checks).is_empty(),
            "checkpoint at row {} fails its ownership check: {:?}",
            entry.slot,
            pool.verify_all(&checks)
        );
        let live = prompts
            .iter()
            .find(|prompt| prompt.ids.starts_with(&entry.key.prefix.tokens))
            .expect("every checkpoint's span is a prompt prefix");
        assert!(entry.key.span() < live.ids.len());
        assert!(entry.key.span().is_multiple_of(page));
    }
    assert_eq!(
        owned,
        pool.in_use() as u64,
        "the cache owns exactly the pool's live pages, no page twice"
    );
    let mut rows: Vec<i64> = serving.cached.iter().map(|entry| entry.slot).collect();
    rows.sort_unstable();
    rows.dedup();
    assert_eq!(rows.len(), serving.cached.len(), "one row per checkpoint");
}

#[test]
fn every_warm_agent_trace_keeps_its_head_checkpoint() {
    let (mut serving, pool) = trace_serving(128);
    let mut heads: Vec<(usize, usize, usize)> = Vec::new();
    for id in TRACE_IDS {
        let prompts = trace_prompts(&serving, id);
        let mut warm_spans = Vec::with_capacity(prompts.len());
        for prompt in &prompts {
            warm_spans.push(replay_trace_turn(&mut serving, &pool, prompt));
        }
        // Measured: the same trace's first prompt must restore the warm pass's
        // first checkpoint, which no later turn may move or remove.
        let admission = serving
            .prefix_admit(
                PrefixRoute::ChatCompletions,
                &[],
                0,
                &prompts[0].ids,
                TRACE_BUDGET,
                false,
                true,
                &[],
                false,
                PrefixOwnership::Single,
                0,
                true,
            )
            .expect("the head replay is admitted");
        let restored = admission.resume.prefix_len;
        serving.prefix_finish_hit(
            admission.ticket,
            restored,
            admission.resume.prefix_slot,
            admission.resume.snapshot_slot,
        );
        heads.push((prompts[0].boundary, restored, warm_spans[0]));
        assert_eq!(restored, warm_spans[0], "{id}: the head span");
    }
    // The head spans are the publisher's tokenization of the eight first
    // prompts (all page-whole): the first four are the traces' own
    // conversation heads; `omp-05`, `omp-06`, `omp-07` and `omp-08` share the
    // 17,408-token system + tool schema head. Their page-rounded first-turn
    // tails (0, 128 or 256 tokens) are all smaller than that head, so every one
    // stores or adopts the shared preamble instead of its private header
    // boundary. `omp-03`'s first prompt is 70,014 tokens, so its last whole
    // page before the one-token suffix is 69,888 (the ticket's 70,016 exceeds
    // the prompt and cannot be a stored span).
    let spans: Vec<usize> = heads.iter().map(|(_, restored, _)| *restored).collect();
    assert_eq!(
        spans,
        vec![21_120, 29_312, 69_888, 20_992, 17_408, 17_408, 17_408, 17_408],
        "the eight first admissions restore their head spans"
    );
    assert_trace_checkpoints_restorable(&serving, &pool, &{
        let mut all = Vec::new();
        for id in TRACE_IDS {
            all.extend(trace_prompts(&serving, id));
        }
        all
    });
}

#[test]
fn every_warm_agent_turn_restores_its_own_checkpoint() {
    let (mut serving, pool) = trace_serving(128);
    let mut all_prompts: Vec<TracePrompt> = Vec::new();
    let mut expected: Vec<usize> = Vec::new();
    for id in TRACE_IDS {
        let prompts = trace_prompts(&serving, id);
        for prompt in &prompts {
            expected.push(replay_trace_turn(&mut serving, &pool, prompt));
        }
        all_prompts.extend(prompts);
    }
    assert_eq!(all_prompts.len(), 25, "the trace set's 25 turns");
    assert_eq!(expected.len(), 25);

    let mut cached_tokens = 0u64;
    let mut prompt_tokens = 0u64;
    for (prompt, want) in all_prompts.iter().zip(&expected) {
        let admission = serving
            .prefix_admit(
                PrefixRoute::ChatCompletions,
                &[],
                0,
                &prompt.ids,
                TRACE_BUDGET,
                false,
                true,
                &[],
                false,
                PrefixOwnership::Single,
                0,
                true,
            )
            .expect("the measured turn is admitted");
        let restored = admission.resume.prefix_len;
        assert_eq!(restored, *want, "the measured turn restores its checkpoint");
        serving.prefix_finish_hit(
            admission.ticket,
            restored,
            admission.resume.prefix_slot,
            admission.resume.snapshot_slot,
        );
        cached_tokens += restored as u64;
        prompt_tokens += prompt.ids.len() as u64;
    }
    let rate = cached_tokens as f64 / prompt_tokens as f64;
    assert!(
        rate >= 0.995,
        "the measured pass cached {cached_tokens}/{prompt_tokens} = {rate:.4}"
    );
    // 25 turn boundaries, less the three first turns (`omp-06`, `omp-07` and
    // `omp-08`) whose prompt continues the 17,408-token system + tool schema
    // head that `omp-05` already stored: an exact token span in the same
    // package/render domain is the same KV, so the new conversation adopts
    // that head as its parent instead of copying the pages. `omp-05`'s third
    // prompt (18,028 tokens) rounds to its second turn's 17,920 boundary, so it
    // restores that checkpoint and stores none.
    assert_eq!(
        serving.cached.len(),
        21,
        "one checkpoint per stored turn boundary; shared heads are not copied"
    );
    assert_eq!(
        serving
            .cached
            .iter()
            .filter(|entry| entry.is_head())
            .count(),
        5,
        "five traces store a head; three adopt the shared 17,408-token head"
    );
    assert_trace_checkpoints_restorable(&serving, &pool, &all_prompts);
}

/// Eight distinct recorded first requests; no assumption about their arrival times.
/// Reset the cache on each pass. Time the cache work, not fixture IO, JSON,
/// rendering, input copies, or the independent full-chain oracle.
#[test]
#[ignore = "CPU timing on recorded agent starts; run optimized with --nocapture"]
fn recorded_first_turn_chain_cost() {
    use crate::prompt_token_cache::PromptTokenCache;
    use crate::recipe_conformance::{dsml_frontend, ember_rendered, tokenizer};
    use crate::session_cache::BlockChain;
    use std::time::{Duration, Instant};

    let tokenizer = tokenizer();
    let front = dsml_frontend();
    let domain = [42; 32];
    let cases: Vec<_> = (1..=8)
        .map(|n| {
            let body = trace_bodies(&format!("real-{n:02}")).remove(0);
            let r = ember_rendered(&front, &body).expect("recorded first turn renders");
            let ids = tokenizer.encode_prompt(&r.text, &r.special_ranges).unwrap();
            let oracle = BlockChain::new(128, domain, &ids);
            (r, ids, oracle)
        })
        .collect();
    let mut samples = Vec::new();
    let mut chain_samples = Vec::new();
    let mut hashed = 0;
    for pass in 0..10 {
        let mut cache = PromptTokenCache::new();
        let mut total = Duration::ZERO;
        let mut chains = Duration::ZERO;
        hashed = 0;
        for (r, ids, oracle) in &cases {
            let (text, ranges) = (r.text.clone(), r.special_ranges.clone());
            let begin = Instant::now();
            let (actual, _, _) = cache
                .encode_with_leading(
                    &tokenizer,
                    text,
                    ranges,
                    r.replay_end.unwrap(),
                    r.leading_system_end,
                )
                .unwrap();
            let encoded = Instant::now();
            let chain = cache.chain_for(&actual, 128, domain);
            let done = Instant::now();
            total += done - begin;
            chains += done - encoded;
            assert_eq!(actual.as_ref(), ids);
            assert_eq!(chain.hashes(), oracle.hashes());
            hashed += chain.hashed_blocks();
        }
        if pass != 0 {
            samples.push(total.as_micros());
            chain_samples.push(chains.as_micros());
        }
    }
    samples.sort_unstable();
    chain_samples.sort_unstable();
    let blocks: usize = cases.iter().map(|(_, _, chain)| chain.blocks()).sum();
    eprintln!("eight starts: hashed={hashed}/{blocks} chain_us={chain_samples:?} encode_plus_chain_us={samples:?}");
}

/// The render identity the synthetic chain tests key under. Any fixed value
/// works: what matters is that every turn of a conversation builds the same
/// domain.
fn chain_render() -> crate::prefix_cache::RenderIdentity {
    crate::prefix_cache::RenderIdentity {
        style: 3,
        thinking: true,
    }
}

/// Store one checkpoint through the production chain insert, with a full
/// prefill's lease: the request owns every page from token zero, the parent's
/// share is a duplicate that returns to the pool, and the entry keeps only the
/// tail since the parent.
#[allow(clippy::too_many_arguments)]
fn chain_store(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    pool: &PagePool,
    boot: &PrefixBoot,
    page: usize,
    prompt: &[u32],
    boundary: usize,
    slot: i64,
    parent: Option<i64>,
    capacity: Option<u64>,
    budget: usize,
    seq: &mut u64,
    hook: &mut ServingPrefixHook,
    released: &mut Vec<CachedPrefix>,
) -> StoreOutcome {
    assert!(boundary.is_multiple_of(page));
    let total = prompt.len().div_ceil(page).max(1);
    let mut lease = pool.lease(total).expect("the request window");
    let page_ids: Vec<i32> = lease
        .pages()
        .iter()
        .take(boundary / page)
        .map(|id| *id as i32)
        .collect();
    let key = boot.key(prompt[..boundary].to_vec(), chain_render());
    let offset = parent
        .and_then(|slot| cached.iter().find(|entry| entry.slot == slot))
        .map_or(0, |entry| entry.stored_pages);
    insert_checkpoint_releasing(
        cached,
        page,
        capacity,
        0,
        key,
        slot,
        parent,
        0,
        page_ids,
        Some(&mut lease),
        offset,
        total,
        StateArm::Dense,
        budget,
        seq,
        hook,
        released,
    )
}

/// Every surviving checkpoint owns the pages it advertises under its lease's
/// tag, and the cache owns exactly the pool's live pages (no page twice).
fn assert_chain_owned(
    cached: &std::collections::VecDeque<CachedPrefix>,
    pool: &PagePool,
    page: usize,
) {
    let mut owned = 0u64;
    for entry in cached {
        let lease = entry.lease.as_ref().expect("a pooled checkpoint lease");
        owned += entry.pages(page);
        let checks: Vec<ember_core::page_pool::PageTagCheck> = entry
            .pages
            .iter()
            .map(|id| ember_core::page_pool::PageTagCheck {
                row: 0,
                slot: entry.slot,
                page: u64::from(*id as u32),
                expected: lease.tag(),
            })
            .collect();
        assert!(
            pool.verify_all(&checks).is_empty(),
            "checkpoint row {} fails its tag check",
            entry.slot
        );
    }
    assert_eq!(owned, pool.in_use() as u64);
    let mut rows: Vec<i64> = cached.iter().map(|entry| entry.slot).collect();
    rows.sort_unstable();
    rows.dedup();
    assert_eq!(rows.len(), cached.len(), "one state row per checkpoint");
}

#[test]
fn a_fork_after_a_grown_turn_still_hits_the_earlier_boundary() {
    const PAGE: usize = 16;
    let pool = PagePool::new(32);
    let boot = super::tests::test_boot(0x11, PAGE as u32);
    let mut cached = std::collections::VecDeque::new();
    let mut hook = ServingPrefixHook::new();
    let mut seq = 0u64;
    let mut released = Vec::new();

    let mut conversation: Vec<u32> = (0..16).collect();
    assert_eq!(
        chain_store(
            &mut cached,
            &pool,
            &boot,
            PAGE,
            &conversation,
            16,
            1,
            None,
            None,
            8,
            &mut seq,
            &mut hook,
            &mut released
        ),
        StoreOutcome::Stored,
        "the head stores"
    );
    for turn in 0..2 {
        conversation = (0..32 + turn as u32 * 16).collect();
        let boundary = conversation.len();
        let parent = cached
            .iter()
            .max_by_key(|entry| entry.key.span())
            .map(|entry| entry.slot);
        assert_eq!(
            chain_store(
                &mut cached,
                &pool,
                &boot,
                PAGE,
                &conversation,
                boundary,
                2 + turn as i64,
                parent,
                None,
                8,
                &mut seq,
                &mut hook,
                &mut released,
            ),
            StoreOutcome::Stored,
            "turn {} stores its child",
            turn + 2
        );
    }
    assert_eq!(cached.len(), 3, "head plus two turn checkpoints");
    assert!(cached.iter().any(CachedPrefix::is_head));

    // The fork re-sends a prefix chain that stops at turn 2's boundary and then
    // diverges: only the 32-token checkpoint is a prefix of it, and the longer
    // checkpoints must not hide it.
    let fork: Vec<u32> = (0..32).chain(500..532).collect();
    let lookup = admitted_lookup(&boot, &cached, &fork, chain_render(), 0, PAGE);
    let index = lookup.index.expect("the fork hits an earlier checkpoint");
    assert_eq!(cached[index].key.span(), 32);
    assert!(
        !cached[index].is_head(),
        "the hit is turn 2's checkpoint, not the head"
    );
    assert_chain_owned(&cached, &pool, PAGE);
}

#[test]
fn a_prompt_that_differs_inside_the_head_span_does_not_hit() {
    const PAGE: usize = 16;
    let mut cached = std::collections::VecDeque::new();
    let mut hook = ServingPrefixHook::new();
    let pool = PagePool::new(16);
    let boot = super::tests::test_boot(0x11, PAGE as u32);
    let mut seq = 0u64;
    let mut released = Vec::new();
    let head: Vec<u32> = (0..32).collect();
    assert_eq!(
        chain_store(
            &mut cached,
            &pool,
            &boot,
            PAGE,
            &head,
            32,
            1,
            None,
            None,
            8,
            &mut seq,
            &mut hook,
            &mut released
        ),
        StoreOutcome::Stored
    );
    let mut replay = head.clone();
    replay.push(1000);
    assert!(
        admitted_lookup(&boot, &cached, &replay, chain_render(), 0, PAGE)
            .index
            .is_some()
    );
    let mut altered = head.clone();
    altered[16] = 999;
    altered.extend(1000..1016);
    let lookup = admitted_lookup(&boot, &cached, &altered, chain_render(), 0, PAGE);
    assert_eq!(
        lookup.index, None,
        "an id difference inside the head span is not a hit"
    );
    assert_eq!(lookup.reason, "prefix");
}

#[test]
fn the_per_branch_budget_merges_the_oldest_interior_and_keeps_the_head() {
    const PAGE: usize = 16;
    // Branch members, excluding the shared head above the branch root.
    const BUDGET: usize = 8;
    let pool = PagePool::new(64);
    let boot = super::tests::test_boot(0x11, PAGE as u32);
    let mut cached = std::collections::VecDeque::new();
    let mut hook = ServingPrefixHook::new();
    let mut seq = 0u64;
    let mut released = Vec::new();
    let mut retired = 0usize;
    let head: Vec<u32> = (0..16).collect();
    assert_eq!(
        chain_store(
            &mut cached,
            &pool,
            &boot,
            PAGE,
            &head,
            16,
            1,
            None,
            None,
            BUDGET,
            &mut seq,
            &mut hook,
            &mut released
        ),
        StoreOutcome::Stored
    );
    let mut prompt = head.clone();
    for turn in 0..12 {
        prompt.extend(100 + turn as u32 * 16..100 + (turn + 1) as u32 * 16);
        let boundary = prompt.len();
        let parent = cached
            .iter()
            .max_by_key(|entry| entry.key.span())
            .map(|entry| entry.slot);
        assert_eq!(
            chain_store(
                &mut cached,
                &pool,
                &boot,
                PAGE,
                &prompt,
                boundary,
                2 + turn as i64,
                parent,
                None,
                BUDGET,
                &mut seq,
                &mut hook,
                &mut released,
            ),
            StoreOutcome::Stored,
            "turn {} stores",
            turn + 2
        );
        assert!(
            cached.len() <= BUDGET + 1,
            "turn {}: {} checkpoints exceed the branch budget plus the head",
            turn + 2,
            cached.len()
        );
        // A retired checkpoint's lease is released by the caller after the
        // device clear; this CPU test has no device, so dropping is the clear.
        retired += released.len();
        released.clear();
        assert!(
            cached.iter().any(CachedPrefix::is_head),
            "turn {}: the head must survive every merge",
            turn + 2
        );
        assert_chain_owned(&cached, &pool, PAGE);
    }
    assert_eq!(cached.len(), BUDGET + 1);
    assert!(
        retired >= 4,
        "twelve branch checkpoints over a budget of eight retire rows"
    );
}

#[test]
fn a_tiny_page_budget_retires_leaves_and_never_a_pinned_parent() {
    const PAGE: usize = 16;
    let pool = PagePool::new(32);
    let boot = super::tests::test_boot(0x11, PAGE as u32);
    let mut cached = std::collections::VecDeque::new();
    let mut hook = ServingPrefixHook::new();
    let mut seq = 0u64;
    let mut released = Vec::new();
    let prompt: Vec<u32> = (0..64).collect();
    // Head: one page. Child: one more page. Grandchild: one more page. The
    // capacity is exactly three, so a fourth page must retire a leaf.
    for (slot, boundary, parent, capacity) in [
        (1, 16, None, Some(3u64)),
        (2, 32, Some(1), Some(3u64)),
        (3, 48, Some(2), Some(3u64)),
    ] {
        assert_eq!(
            chain_store(
                &mut cached,
                &pool,
                &boot,
                PAGE,
                &prompt,
                boundary,
                slot,
                parent,
                capacity,
                8,
                &mut seq,
                &mut hook,
                &mut released,
            ),
            StoreOutcome::Stored,
            "checkpoint {slot} stores"
        );
    }
    // Pin the interior parent. A fork under the head needs one more page; the
    // only unpinned leaf is the grandchild, so it is retired and the pinned
    // parent's pages stay.
    let parent_index = cached.iter().position(|entry| entry.slot == 2).unwrap();
    let parent_pages = cached[parent_index].pages.clone();
    cached[parent_index].in_use = true;
    let fork: Vec<u32> = (0..16).chain(500..532).collect();
    released.clear();
    assert_eq!(
        chain_store(
            &mut cached,
            &pool,
            &boot,
            PAGE,
            &fork,
            32,
            4,
            Some(1),
            Some(3),
            8,
            &mut seq,
            &mut hook,
            &mut released,
        ),
        StoreOutcome::Stored,
        "the fork fits by retiring the leaf"
    );
    for entry in released.drain(..) {
        drop(entry);
    }
    let parent = cached
        .iter()
        .find(|entry| entry.slot == 2)
        .expect("the pinned parent survives");
    assert!(parent.in_use);
    assert_eq!(parent.pages, parent_pages, "the pinned parent did not move");
    assert!(
        !cached.iter().any(|entry| entry.slot == 3),
        "the leaf was retired"
    );
    assert!(cached.iter().any(CachedPrefix::is_head));

    // Pin every remaining leaf and the grandchild's slot is gone: the next
    // store under the same tiny capacity has no eligible victim and is refused
    // without changing the cache.
    for entry in cached.iter_mut() {
        entry.in_use = true;
    }
    let before: Vec<i64> = cached.iter().map(|entry| entry.slot).collect();
    let outcome = chain_store(
        &mut cached,
        &pool,
        &boot,
        PAGE,
        &prompt,
        64,
        5,
        Some(2),
        Some(3),
        8,
        &mut seq,
        &mut hook,
        &mut released,
    );
    assert!(
        matches!(
            outcome,
            StoreOutcome::Rejected(crate::prefix_cache::CacheError::PinDuringEviction { .. })
        ),
        "{outcome:?}"
    );
    assert_eq!(
        cached.iter().map(|entry| entry.slot).collect::<Vec<_>>(),
        before,
        "a refused store leaves the cache unchanged"
    );
}

/// A poisoned chain is retired only when its whole subtree is idle. A pinned
/// descendant keeps its ancestors' pages alive: taking the unpinned head would
/// free the descendant's lease pages and its snapshot row under a live lane.
#[test]
fn a_poisoned_chain_waits_for_its_last_reader() {
    const PAGE: usize = 16;
    let pool = PagePool::new(32);
    let boot = super::tests::test_boot(0x11, PAGE as u32);
    let mut cached = std::collections::VecDeque::new();
    let mut hook = ServingPrefixHook::new();
    let mut seq = 0u64;
    let mut released = Vec::new();
    let prompt: Vec<u32> = (0..32).collect();
    for (slot, boundary, parent) in [(1, 16, None), (2, 32, Some(1))] {
        assert_eq!(
            chain_store(
                &mut cached,
                &pool,
                &boot,
                PAGE,
                &prompt,
                boundary,
                slot,
                parent,
                None,
                8,
                &mut seq,
                &mut hook,
                &mut released,
            ),
            StoreOutcome::Stored,
            "checkpoint {slot} stores"
        );
    }
    for entry in cached.iter_mut() {
        entry.poisoned = true;
    }
    cached
        .iter_mut()
        .find(|entry| entry.slot == 2)
        .unwrap()
        .in_use = true;
    assert_eq!(
        retire_poisoned(&mut cached),
        0,
        "a pinned descendant keeps the whole chain resident"
    );
    assert_eq!(cached.len(), 2);
    assert_eq!(
        pool.in_use(),
        2,
        "neither lease was returned under the lane"
    );

    cached
        .iter_mut()
        .find(|entry| entry.slot == 2)
        .unwrap()
        .in_use = false;
    assert_eq!(
        retire_poisoned(&mut cached),
        2,
        "the last release retires the chain"
    );
    assert!(cached.is_empty());
    assert_eq!(
        pool.in_use(),
        0,
        "both leases returned once the lane was gone"
    );
}

/// A lease refused after the capacity victims were chosen must not have shrunk
/// the cache. The child store validates the request's tail ids before the first
/// victim moves, so a refused store leaves every resident checkpoint in place.
#[test]
fn a_lease_refused_store_does_not_evict_a_capacity_victim() {
    const PAGE: usize = 16;
    let pool = PagePool::new(32);
    let boot = super::tests::test_boot(0x11, PAGE as u32);
    let mut cached = std::collections::VecDeque::new();
    let mut hook = ServingPrefixHook::new();
    let mut seq = 0u64;
    let mut released = Vec::new();
    let first: Vec<u32> = (0..32).collect();
    let other: Vec<u32> = (100..132).collect();
    for (slot, prompt, parent) in [(1, &first, None), (10, &other, None)] {
        assert_eq!(
            chain_store(
                &mut cached,
                &pool,
                &boot,
                PAGE,
                prompt,
                16,
                slot,
                parent,
                Some(2),
                8,
                &mut seq,
                &mut hook,
                &mut released,
            ),
            StoreOutcome::Stored,
            "head {slot} stores"
        );
    }
    let parent_pages = cached
        .iter()
        .find(|entry| entry.slot == 1)
        .expect("the first head")
        .pages
        .clone();
    // The key and parent half are valid; the tail id is not one this lease
    // owns, so the store is refused at the lease check. Its one owned page
    // would have exceeded the two-page capacity after retiring head 10.
    let key = boot.key(first[..32].to_vec(), chain_render());
    let mut lease = pool.lease(2).expect("the request window");
    let page_ids = vec![parent_pages[0], 12_345];
    let outcome = insert_checkpoint_releasing(
        &mut cached,
        PAGE,
        Some(2),
        0,
        key,
        11,
        Some(1),
        0,
        page_ids,
        Some(&mut lease),
        0,
        2,
        StateArm::Dense,
        8,
        &mut seq,
        &mut hook,
        &mut released,
    );
    assert_eq!(
        outcome,
        StoreOutcome::Rejected(crate::prefix_cache::CacheError::LeaseMismatch { pages: 1 })
    );
    let mut slots: Vec<i64> = cached.iter().map(|entry| entry.slot).collect();
    slots.sort_unstable();
    assert_eq!(
        slots,
        vec![1, 10],
        "a lease-refused store leaves the cache unchanged"
    );
    assert!(released.is_empty(), "no victim was moved aside");
}
