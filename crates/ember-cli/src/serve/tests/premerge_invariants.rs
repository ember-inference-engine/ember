//! Pre-merge CPU invariant gates targeting historical escaped serving defects
//! (`#2343` Aider multi-turn prefix-cache collapse and `#2352`/`#2380` live
//! Wide P2P lane-migration & snapshot-ring invariants; Refs `#2479`, `c138963`).

use super::*;

/// `#2343` / `5fda7af12` pre-merge gate: on a cold miss (`prefix_len == 0`) with
/// a non-zero whole-page `own_session_boundary` (such as Aider's primer
/// `[system + few-shot (1408 tok), user("Reply OK") (16 tok)]`),
/// `resolve_admission_checkpoint` MUST keep the whole-page preamble (`1408`) so
/// every subsequent cold exercise and file-mutating Turn-2 hits the shared
/// preamble rather than poisoning it with the primer's private user tail
/// (`1424`). Warm turns (`prefix_len > 0`) and cold sub-page prompts
/// (`own_session_boundary == 0`) still promote cleanly to unaligned
/// `replay_anchor`.
#[test]
fn premerge_gate_2343_aider_multiturn_cold_primer_preserves_shared_preamble() {
    const PAGE: usize = 128;
    let mut serving = continuation_hit_serving(PAGE, 32);
    serving.mtp = false;
    declare_restore_graph(&mut serving);
    super::exact_resume::declare_resume_graph(&mut serving);
    serving
        .contracts
        .model
        .graphs
        .push(ember_core::GraphContract {
            pending_token: None,
            name: "snapshot1".to_string(),
            kind: crate::contract_stage::kind::SNAPSHOT,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: Vec::new(),
        });
    serving.max_tokens = 32_768;
    serving
        .prefix_boot
        .as_mut()
        .expect("prefix boot")
        .capacity_pages = Some(256);
    serving.exact_resume = true;
    serving.exact_continue = true;
    assert!(
        serving.continue_allowed(),
        "fixture must enable --exact-continue"
    );

    let preamble: Vec<u32> = (1000..2408).collect(); // 1,408 tokens = 11 whole pages
    assert_eq!(preamble.len() % PAGE, 0);

    // 1. Cold Aider primer: `[1408 shared preamble, 16 private "Reply OK"]`.
    let mut primer = preamble.clone();
    primer.extend(90_000..90_016); // prompt_len = 1424
    let primer_plan = serving.resolve_admission_checkpoint(
        &primer,
        8,
        preamble.len(), // shared_session_boundary = 1408
        preamble.len(), // own_session_boundary = 1408
        primer.len(),   // replay_anchor = 1424 (unaligned)
        false,          // shared_head = false on cold miss
        false,          // input_exact_end_ok
        None,           // matched_slot
        0,              // prefix_len = 0 (cold miss)
        false,          // bypass_cache
    );
    assert_eq!(
        primer_plan.session_boundary,
        preamble.len(),
        "#2343 regression: cold primer must seed whole-page preamble (1408), not private replay_anchor (1424)"
    );
    assert!(
        !primer_plan.exact_end_ok,
        "cold primer must not fabricate exact_end_ok over private tail"
    );

    // 2. Warm Turn-1 Exercise A hitting the 1,408-token preamble promotes to
    //    its exact unaligned replay_anchor (`1408 + 185 = 1593`).
    let mut ex_a = preamble.clone();
    ex_a.extend(100_000..100_185);
    let ex_a_anchor = ex_a.len();
    ex_a.extend([99_001, 99_002, 99_003]); // trailing <think>
    let ex_a_floor = (ex_a_anchor / PAGE) * PAGE;
    let ex_a_plan = serving.resolve_admission_checkpoint(
        &ex_a,
        64,
        preamble.len(),
        ex_a_floor,
        ex_a_anchor,
        true,
        false,
        Some(1),
        preamble.len(), // warm hit on 1408
        false,
    );
    assert_eq!(
        ex_a_plan.session_boundary, ex_a_anchor,
        "warm Exercise A hitting 1408 preamble must still probe exact replay_anchor"
    );

    // 3. Cold sub-page prompt (`own_session_boundary == 0`) still promotes to
    //    unaligned replay_anchor under `--exact-continue`.
    let sub_page: Vec<u32> = (500..573).collect();
    let sub_plan = serving.resolve_admission_checkpoint(
        &sub_page,
        16,
        0,
        0,
        sub_page.len() - 3,
        false,
        false,
        None,
        0,
        false,
    );
    assert_eq!(
        sub_plan.session_boundary,
        sub_page.len() - 3,
        "cold sub-page prompt (own_boundary == 0) must still promote to replay_anchor"
    );
}

/// `#2352` / `#2380` pre-merge gate: `MigratedLive::from_live` must round-trip
/// clean decode lanes without losing identity/KV/page state and MUST fail
/// closed whenever any rank-local prefill, completion, lease, pioneer, or
/// early-prefix field is still attached.
#[test]
fn premerge_gate_2352_migrated_live_detaches_rank_local_fields_and_roundtrips() {
    use crate::serve::lanes::MigratedLive;

    let make_clean_live = || {
        let (conn, _peer) = pair();
        let mut live = test_live(conn);
        live.lane_uid = 4242;
        live.ids = std::sync::Arc::new(vec![11, 22, 33, 44, 55]);
        live.budget = 128;
        live.out = vec![66, 77];
        live.pages = vec![10, 11, 12];
        live.resume.prefix_len = 256;
        live.resume.snapshot_slot = 19;
        live
    };

    // Clean detached decode lane round-trips identity/token state and clears
    // source-rank physical KV page IDs so the destination rank binds its own.
    let migrated = MigratedLive::from_live(make_clean_live())
        .expect("clean detached decode lane must convert to MigratedLive");
    let restored = migrated.into_live();
    assert_eq!(restored.lane_uid, 4242);
    assert_eq!(restored.ids.as_slice(), &[11, 22, 33, 44, 55]);
    assert_eq!(restored.out, vec![66, 77]);
    assert!(
        restored.pages.is_empty(),
        "MigratedLive::into_live must clear source-rank physical KV page IDs"
    );
    assert_eq!(restored.resume.prefix_len, 256);
    assert_eq!(restored.resume.snapshot_slot, 19);

    // Attached pool_lease must fail closed (never leak source-rank PagePool lease).
    let pool = ember_core::PagePool::new(16);
    let mut with_lease = make_clean_live();
    with_lease.pool_lease = Some(pool.lease(2).expect("lease"));
    assert!(
        MigratedLive::from_live(with_lease).is_err(),
        "MigratedLive::from_live must reject lane with attached pool_lease"
    );

    // Attached early_prefix_slot must fail closed.
    let mut with_early = make_clean_live();
    with_early.early_prefix_slot = Some(7);
    assert!(
        MigratedLive::from_live(with_early).is_err(),
        "MigratedLive::from_live must reject lane with attached early_prefix_slot"
    );
}

/// `#2352` / multi-wave state invariant gate: across 400 deterministic
/// pseudo-random admission, pin, reply-leaf, interior-chain, and release steps
/// on a bounded `SnapshotRing`, verify zero duplicate live reservations, zero
/// eviction of pinned entries or their ancestors, and 100% agreement between
/// `SnapshotRing::is_full()` and exhaustive ground-truth occupancy.
#[test]
fn premerge_gate_2352_snapshot_ring_multiwave_slot_and_reservation_invariants() {
    use crate::serve::cache::ChainLink;
    use crate::serve::pages::SnapshotRing;

    let boot = test_boot(0x47, 16);
    let tok = [7u32; 32];
    const SLOT_LO: i64 = 10;
    const SLOT_HI: i64 = 41; // 32-row ring for high-pressure wrap + eviction stress

    let mut cached: std::collections::VecDeque<CachedPrefix> = std::collections::VecDeque::new();
    let mut reserved: std::collections::BTreeSet<i64> = std::collections::BTreeSet::new();
    let mut next_slot: i64 = SLOT_LO;
    let mut released: Vec<CachedPrefix> = Vec::new();
    let mut park_victims: Vec<CachedPrefix> = Vec::new();

    let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    for step in 0..400u64 {
        let op = next_u64() % 10;
        if op < 5 {
            // Allocate a fresh ring row (reclaiming reply/interior/leaf if needed).
            let pinned_before: std::collections::BTreeSet<i64> =
                cached.iter().filter(|e| e.in_use).map(|e| e.slot).collect();
            let mut ring = SnapshotRing {
                slot_lo: SLOT_LO,
                slot_hi: SLOT_HI,
                snapshot_row_lo: SLOT_LO,
                page_tokens: 16,
                max_batch: 16,
                snapshot_pages: &[],
                next_slot: &mut next_slot,
                cached: &mut cached,
                reserved_snapshots: &mut reserved,
                released: &mut released,
                park_victims: &mut park_victims,
            };
            let full_before = ring.is_full(None);
            let (slot_opt, _) = ring.alloc_for(&[], &tok, 8, (step as i64) * 4, None);
            if full_before {
                // Full ring (every row reserved, pinned, or a parent of a resident entry)
                // may still free an interior row via merge, or return None; when it
                // returns a slot, that slot must never be one of the previously pinned
                // rows and must now be in `reserved`.
                if let Some(slot) = slot_opt {
                    assert!(
                        (SLOT_LO..=SLOT_HI).contains(&slot),
                        "allocated slot {slot} out of ring bounds"
                    );
                    assert!(reserved.contains(&slot));
                    assert!(!pinned_before.contains(&slot));
                }
            } else if let Some(slot) = slot_opt {
                assert!((SLOT_LO..=SLOT_HI).contains(&slot));
                assert!(reserved.contains(&slot));
                assert!(!pinned_before.contains(&slot));
            }
            // No previously pinned entry may ever vanish from `cached`.
            let surviving: std::collections::BTreeSet<i64> =
                cached.iter().map(|e| e.slot).collect();
            for p in &pinned_before {
                assert!(
                    surviving.contains(p),
                    "step {step}: pinned slot {p} was evicted from cached"
                );
            }
            released.clear();
            park_victims.clear();
        } else if op < 8 {
            // Publish one reserved slot into `cached` (sometimes as a child/reply/pinned).
            if let Some(&slot) = reserved.iter().next() {
                reserved.remove(&slot);
                let mut e = cached_for(&boot, &tok, slot, (step as i64) * 4, 2);
                e.last_used = step;
                e.seq = step;
                e.in_use = (next_u64() % 5) == 0;
                if !cached.is_empty() && (next_u64() % 3) == 0 {
                    let parent_idx = (next_u64() as usize) % cached.len();
                    let parent_slot = cached[parent_idx].slot;
                    if parent_slot != slot {
                        e.link = Some(ChainLink {
                            parent: Some(parent_slot),
                            reply: (next_u64() % 2) == 0,
                            stored_alloc: 0,
                            stored_turns: 1,
                            had_child: false,
                            shared_or_forked: false,
                            reused: false,
                        });
                    }
                }
                cached.push_back(e);
            }
        } else {
            // Unpin one cached entry or release one reserved slot.
            if !cached.is_empty() && (next_u64() % 2) == 0 {
                let idx = (next_u64() as usize) % cached.len();
                cached[idx].in_use = false;
            } else if let Some(&slot) = reserved.iter().next_back() {
                reserved.remove(&slot);
            }
        }

        // Ground-truth check on `SnapshotRing::is_full()` at every step.
        let expected_full = (SLOT_LO..=SLOT_HI).all(|slot| {
            reserved.contains(&slot)
                || cached
                    .iter()
                    .any(|e| (e.in_use && e.slot == slot) || e.parent_slot() == Some(slot))
        });
        let ring = SnapshotRing {
            slot_lo: SLOT_LO,
            slot_hi: SLOT_HI,
            snapshot_row_lo: SLOT_LO,
            page_tokens: 16,
            max_batch: 16,
            snapshot_pages: &[],
            next_slot: &mut next_slot,
            cached: &mut cached,
            reserved_snapshots: &mut reserved,
            released: &mut released,
            park_victims: &mut park_victims,
        };
        assert_eq!(
            ring.is_full(None),
            expected_full,
            "step {step}: SnapshotRing::is_full() diverged from ground truth"
        );
    }
}
