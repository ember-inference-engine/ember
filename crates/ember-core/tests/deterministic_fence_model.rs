//! CPU-only executable model of the D2 collective departure fence
//! (`docs/498-deterministic-kernel-mode.md` §3.2).
//!
//! The local-order argument is exhaustive over the horizon that matters: a
//! four-rank world, 86 collectives per launch, two launches per step and three
//! steps give `STEPS * COLLECTIVES * LAUNCHES = 516` barriers. For every one of
//! those barriers the production state machine
//! (`ember_core::deterministic::fence::DepartureFence`) is driven through every
//! arrival order and every departure order (24 x 24), every fast-departure
//! subset of the four ranks (16 subsets), every rotating late rank and peer
//! order (4 x 6), and deterministic mixed schedules. All of them complete with
//! `calls == [516; 4]` and `counters == [516; 4]`, and the driver's
//! arrival-count check never sees a rank depart before all of its peers reached
//! that barrier instance.
//!
//! This file keeps the schedule driver, the old two-slot negative control,
//! the package horizon, and the pure plan fixtures (fence sites and the
//! unhandled-collective refusal); the counter state machine under test is the
//! crate's real one.
//!
//! The old two-slot fence is modelled exactly as the withdrawn first draft
//! wrote it: a rank increments `slots[seq % 2]`, the fourth arriver stores
//! `generation = seq`, and a rank passes when it observed the fourth arrival or
//! when `generation` equals `seq`. `seq` is the graph ordinal `call % 86`, which
//! repeats on every launch, so the old fence both reuses a slot after two
//! collectives and aliases barrier instances across launches.
//!
//! GPU memory ordering (`release`/`acquire` pairs), the single-CTA assumption
//! and the clock bound for the spin are specified in the doc. They are not
//! modelled here: this model assumes sequentially consistent atomics and that
//! every spinning rank eventually observes every store.

use ember_core::deterministic::fence::{is_unfenced_collective, DepartureFence, FencePlan, WORLD};
use ember_core::{CatalogRow, Edge, Graph, Node, Record};

/// Collectives per launch, from the §4 graph (85 `OneshotLaunch` + the tail
/// sampling-broadcast `AllGatherHeadsLaunch`).
const COLLECTIVES: u64 = 86;
/// Decode steps per launch cycle.
const STEPS: u64 = 3;
/// Launches per step; the graph ordinal repeats between them.
const LAUNCHES: u64 = 2;
/// Barriers the model drives: 516.
const FENCES: u64 = STEPS * COLLECTIVES * LAUNCHES;
/// The fourth arrival in a four-rank barrier.
const LAST_ARRIVAL: u64 = WORLD as u64 - 1;
/// Every rank in a four-rank world.
const FULL_MASK: u8 = (1 << WORLD) - 1;

#[derive(Debug, Clone, PartialEq, Eq)]
enum Failure {
    /// No rank could pass the barrier, so the fence can never make progress.
    Deadlocked { call: u64 },
    /// A rank passed `call` while these peers had not arrived at it yet.
    EarlyDeparture {
        rank: usize,
        call: u64,
        missing: Vec<usize>,
    },
}

/// Outcome of a completed run: the barrier count and counter value of every
/// rank, plus how many departure attempts were rejected.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Run {
    calls: [u64; WORLD],
    counters: [u64; WORLD],
    blocked: u64,
}

/// The old two-slot fence from §3.2: `slots[seq % 2]` plus `generation`, both
/// re-used by the ordinal that repeats each launch.
///
/// `reset_by_last_arriver` is *not* the old design; it is the hypothetical
/// repair used only to show that clearing the slots does not fix the
/// repeated-ordinal alias.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SlotFence {
    slots: [u64; 2],
    generation: u64,
    reset_by_last_arriver: bool,
}

impl SlotFence {
    fn new(reset_by_last_arriver: bool) -> Self {
        Self {
            slots: [0; 2],
            generation: u64::MAX,
            reset_by_last_arriver,
        }
    }

    fn with_state(generation: u64, slots: [u64; 2], reset_by_last_arriver: bool) -> Self {
        Self {
            slots,
            generation,
            reset_by_last_arriver,
        }
    }

    /// `arrived = slots[seq % 2]++`; the fourth arriver stores `generation`.
    fn arrive(&mut self, call: u64) -> u64 {
        let seq = call % COLLECTIVES;
        let slot = (seq % 2) as usize;
        let arrived = self.slots[slot];
        self.slots[slot] = arrived + 1;
        if arrived == LAST_ARRIVAL {
            self.generation = seq;
            if self.reset_by_last_arriver {
                self.slots = [0; 2];
            }
        }
        arrived
    }

    /// Pass if this rank saw the last arrival, or if the generation of the
    /// reused slot already names this ordinal.
    fn may_pass(&self, call: u64, arrived: u64) -> bool {
        arrived == LAST_ARRIVAL || self.generation == call % COLLECTIVES
    }
}

/// Per-rank state that lives outside both fence implementations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RankState {
    /// Barriers this rank has passed.
    calls: u64,
    /// Whether the rank has arrived at its current barrier.
    arrived: bool,
    /// The fence token (old: `arrived`, amended: the counter value) for the
    /// current barrier.
    token: u64,
}

/// The driver: per-rank arrival bookkeeping and the early-departure check. The
/// fence state machine is separate so the same driver can run either design.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Snapshot {
    ranks: [RankState; WORLD],
    blocked: u64,
}

impl Snapshot {
    fn new() -> Self {
        Self {
            ranks: [RankState {
                calls: 0,
                arrived: false,
                token: 0,
            }; WORLD],
            blocked: 0,
        }
    }

    fn with_calls(calls: [u64; WORLD]) -> Self {
        Self {
            ranks: calls.map(|calls| RankState {
                calls,
                arrived: false,
                token: 0,
            }),
            blocked: 0,
        }
    }

    /// How many barriers this rank has arrived at: passed plus outstanding.
    fn arrivals(&self, rank: usize) -> u64 {
        self.ranks[rank].calls + u64::from(self.ranks[rank].arrived)
    }

    fn arrive_amended(&mut self, fence: &mut DepartureFence, rank: usize) {
        assert!(
            !self.ranks[rank].arrived,
            "rank {rank} arrived twice at the same barrier"
        );
        self.ranks[rank].token = fence.arrive(rank).expect("fence counter overflow");
        self.ranks[rank].arrived = true;
    }

    fn try_pass_amended(
        &mut self,
        fence: &DepartureFence,
        rank: usize,
        call: u64,
    ) -> Result<bool, Failure> {
        assert!(
            self.ranks[rank].arrived,
            "rank {rank} attempted barrier {call} without arriving"
        );
        if !fence.reached(self.ranks[rank].token) {
            self.blocked += 1;
            return Ok(false);
        }
        self.check_departure(rank, call)?;
        self.ranks[rank].calls += 1;
        self.ranks[rank].arrived = false;
        Ok(true)
    }

    fn arrive_slot(&mut self, fence: &mut SlotFence, rank: usize, call: u64) {
        assert!(
            !self.ranks[rank].arrived,
            "rank {rank} arrived twice at barrier {call}"
        );
        self.ranks[rank].token = fence.arrive(call);
        self.ranks[rank].arrived = true;
    }

    fn try_pass_slot(
        &mut self,
        fence: &SlotFence,
        rank: usize,
        call: u64,
    ) -> Result<bool, Failure> {
        assert!(
            self.ranks[rank].arrived,
            "rank {rank} attempted barrier {call} without arriving"
        );
        if !fence.may_pass(call, self.ranks[rank].token) {
            self.blocked += 1;
            return Ok(false);
        }
        self.check_departure(rank, call)?;
        self.ranks[rank].calls += 1;
        self.ranks[rank].arrived = false;
        Ok(true)
    }

    /// On a successful departure of `call` by `rank`, every peer must have
    /// arrived at barrier `call + 1` barriers' worth of arrival, i.e.
    /// `arrivals(peer) >= call + 1`. This is what notices a cross-launch alias.
    fn check_departure(&self, rank: usize, call: u64) -> Result<(), Failure> {
        let mut missing = Vec::new();
        for peer in 0..WORLD {
            if peer != rank && self.arrivals(peer) < call + 1 {
                missing.push(peer);
            }
        }
        if missing.is_empty() {
            Ok(())
        } else {
            Err(Failure::EarlyDeparture {
                rank,
                call,
                missing,
            })
        }
    }

    fn finish(&self, counters: [u64; WORLD]) -> Run {
        Run {
            calls: self.ranks.map(|state| state.calls),
            counters,
            blocked: self.blocked,
        }
    }
}

/// One barrier's schedule: the arrival order, the departure order and the
/// fast-departure subset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Plan {
    arrival: [usize; WORLD],
    departure: [usize; WORLD],
    /// Bit `r` set means rank `r` departs early and arrives at the next
    /// barrier before its peers.
    fast: u8,
}

fn permutations() -> Vec<[usize; WORLD]> {
    fn walk(prefix: &mut [usize; WORLD], next: usize, out: &mut Vec<[usize; WORLD]>) {
        if next == WORLD {
            out.push(*prefix);
            return;
        }
        for index in next..WORLD {
            prefix.swap(next, index);
            walk(prefix, next + 1, out);
            prefix.swap(next, index);
        }
    }

    let mut out = Vec::with_capacity(24);
    walk(&mut [0, 1, 2, 3], 0, &mut out);
    out
}

/// The six orders of the three peers of `late`, in ascending rank order.
fn peer_orders(late: usize) -> [[usize; WORLD - 1]; 6] {
    let mut peers = [0; WORLD - 1];
    let mut found = 0;
    for rank in 0..WORLD {
        if rank != late {
            peers[found] = rank;
            found += 1;
        }
    }
    assert_eq!(found, WORLD - 1);

    let permutations = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    permutations.map(|permutation| permutation.map(|index| peers[index]))
}

/// Drive the amended fence for all 516 barriers. `plan(call)` supplies the
/// arrival order, the departure order and the fast subset for each barrier.
/// Ranks that were fast at the previous barrier have already arrived; everyone
/// else arrives before its own first departure attempt at this barrier. Fast
/// ranks depart in the departure order, then the rest depart in it.
fn run_amended_planned<F>(mut plan: F) -> Result<Run, Failure>
where
    F: FnMut(u64) -> Plan,
{
    let mut fence = DepartureFence::new();
    let mut snapshot = Snapshot::new();

    for call in 0..FENCES {
        let Plan {
            arrival,
            departure,
            fast,
        } = plan(call);

        for &rank in &arrival {
            assert_eq!(
                snapshot.ranks[rank].calls, call,
                "rank {rank} is at barrier {} but barrier {call} is being run",
                snapshot.ranks[rank].calls
            );
            if !snapshot.ranks[rank].arrived {
                snapshot.arrive_amended(&mut fence, rank);
            }
        }
        for (rank, state) in snapshot.ranks.iter().enumerate() {
            assert!(
                state.arrived,
                "barrier {call}: rank {rank} was not arrived before departure"
            );
        }

        let mut departed = [false; WORLD];
        for &rank in &departure {
            if fast & (1u8 << rank) == 0 {
                continue;
            }
            if !snapshot.try_pass_amended(&fence, rank, call)? {
                panic!(
                    "barrier {call}: fast rank {rank} departed before its peers arrived (fast mask {fast:#06b})"
                );
            }
            departed[rank] = true;
        }

        if call + 1 == FENCES {
            for &rank in &departure {
                if !departed[rank] && !snapshot.try_pass_amended(&fence, rank, call)? {
                    panic!(
                        "last barrier {call}: rank {rank} could not depart after all peers arrived"
                    );
                }
            }
            break;
        }

        // The fast subset immediately arrives at the next barrier ...
        for &rank in &arrival {
            if departed[rank] {
                snapshot.arrive_amended(&mut fence, rank);
            }
        }
        // ... and must not be able to pass it until the rest arrive.
        let proper = (fast.count_ones() as usize) < WORLD;
        if proper {
            for &rank in &departure {
                if departed[rank] && snapshot.try_pass_amended(&fence, rank, call + 1)? {
                    panic!(
                        "barrier {}: fast rank {rank} departed before the rest of the world arrived (fast mask {fast:#06b})",
                        call + 1
                    );
                }
            }
        }
        // Then the rest pass this barrier and arrive at the next one.
        for &rank in &departure {
            if departed[rank] {
                continue;
            }
            if !snapshot.try_pass_amended(&fence, rank, call)? {
                panic!("barrier {call}: rank {rank} could not depart after all peers arrived");
            }
            snapshot.arrive_amended(&mut fence, rank);
        }
    }

    Ok(snapshot.finish(fence.counters()))
}

fn run_amended_rotating_late(late: usize, peers: &[usize; WORLD - 1]) -> Result<Run, Failure> {
    let mut fence = DepartureFence::new();
    let mut snapshot = Snapshot::new();

    for call in 0..FENCES {
        for &rank in peers {
            snapshot.arrive_amended(&mut fence, rank);
            if snapshot.try_pass_amended(&fence, rank, call)? {
                panic!("barrier {call}: rank {rank} departed before late rank {late} arrived");
            }
        }
        snapshot.arrive_amended(&mut fence, late);
        for &rank in peers {
            if !snapshot.try_pass_amended(&fence, rank, call)? {
                panic!("barrier {call}: rank {rank} could not depart after rank {late} arrived");
            }
        }
        if !snapshot.try_pass_amended(&fence, late, call)? {
            panic!("barrier {call}: late rank {late} could not depart");
        }
    }

    Ok(snapshot.finish(fence.counters()))
}

/// Advance every arrived, unpassed rank in `order` until a full sweep makes no
/// progress; the old fence's spin can make later ranks passable.
fn spin_slot(
    snapshot: &mut Snapshot,
    fence: &SlotFence,
    call: u64,
    order: &[usize],
    passed: &mut [bool; WORLD],
) -> Result<(), Failure> {
    loop {
        let mut progress = false;
        for &rank in order {
            if passed[rank] || !snapshot.ranks[rank].arrived {
                continue;
            }
            if snapshot.try_pass_slot(fence, rank, call)? {
                passed[rank] = true;
                progress = true;
            }
        }
        if !progress {
            return Ok(());
        }
    }
}

fn run_old_lockstep(arrival: &[usize; WORLD], departure: &[usize; WORLD]) -> Result<Run, Failure> {
    let mut fence = SlotFence::new(false);
    let mut snapshot = Snapshot::new();

    for call in 0..FENCES {
        for &rank in arrival {
            snapshot.arrive_slot(&mut fence, rank, call);
        }
        let mut passed = [false; WORLD];
        spin_slot(&mut snapshot, &fence, call, departure, &mut passed)?;
        if !passed.iter().all(|&rank_passed| rank_passed) {
            return Err(Failure::Deadlocked { call });
        }
    }

    // The slot fence has no per-rank counters to report.
    Ok(snapshot.finish([0; WORLD]))
}

fn run_old_rotating_late(late: usize, peers: &[usize; WORLD - 1]) -> Result<Run, Failure> {
    let mut fence = SlotFence::new(false);
    let mut snapshot = Snapshot::new();
    let mut order = Vec::with_capacity(WORLD);
    order.extend_from_slice(peers);
    order.push(late);

    for call in 0..FENCES {
        let mut passed = [false; WORLD];
        for &rank in peers {
            snapshot.arrive_slot(&mut fence, rank, call);
        }
        spin_slot(&mut snapshot, &fence, call, &order, &mut passed)?;
        snapshot.arrive_slot(&mut fence, late, call);
        spin_slot(&mut snapshot, &fence, call, &order, &mut passed)?;

        if !passed.iter().all(|&rank_passed| rank_passed) {
            assert!(
                snapshot
                    .ranks
                    .iter()
                    .enumerate()
                    .all(|(rank, state)| state.arrived || passed[rank]),
                "barrier {call}: a rank is neither at the barrier nor past it"
            );
            return Err(Failure::Deadlocked { call });
        }
    }

    Ok(snapshot.finish([0; WORLD]))
}

/// Small deterministic LCG; enough to choose per-barrier orders and subsets.
struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }

    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }
}

fn random_plan(lcg: &mut Lcg) -> Plan {
    let mut arrival = [0, 1, 2, 3];
    let mut departure = [0, 1, 2, 3];
    for index in (1..WORLD).rev() {
        arrival.swap(index, lcg.below(index + 1));
    }
    for index in (1..WORLD).rev() {
        departure.swap(index, lcg.below(index + 1));
    }
    let fast = match (lcg.next() % (1u64 << WORLD)) as u8 {
        0 => 1,
        mask => mask,
    };
    Plan {
        arrival,
        departure,
        fast,
    }
}

#[test]
fn the_amended_fence_completes_every_lockstep_order() {
    let orders = permutations();
    assert_eq!(orders.len(), 24, "a four-rank world has 24 orders");

    for arrival in &orders {
        for departure in &orders {
            let run = run_amended_planned(|_| Plan {
                arrival: *arrival,
                departure: *departure,
                fast: FULL_MASK,
            })
            .unwrap_or_else(|failure| {
                panic!("lockstep arrival {arrival:?} departure {departure:?} failed: {failure:?}")
            });
            assert_eq!(
                run.calls, [FENCES; WORLD],
                "lockstep arrival {arrival:?} departure {departure:?}"
            );
            assert_eq!(
                run.counters, [FENCES; WORLD],
                "lockstep arrival {arrival:?} departure {departure:?}"
            );
            assert_eq!(
                run.blocked, 0,
                "lockstep arrival {arrival:?} departure {departure:?} blocked a departure"
            );
        }
    }
}

#[test]
fn the_amended_fence_completes_every_fast_subset_schedule() {
    let orders = permutations();

    for arrival in &orders {
        // All 16 subsets of the four ranks: masks 1..=15 are the non-empty
        // fast subsets, and mask 0 is the degenerate control where nobody
        // departs early and every rank passes and arrives in turn.
        for mask in 0u8..(1u8 << WORLD) {
            let run = run_amended_planned(|_| Plan {
                arrival: *arrival,
                departure: [0, 1, 2, 3],
                fast: mask,
            })
            .unwrap_or_else(|failure| {
                panic!("fast schedule arrival {arrival:?} mask {mask:#06b} failed: {failure:?}")
            });
            assert_eq!(
                run.calls, [FENCES; WORLD],
                "fast schedule arrival {arrival:?} mask {mask:#06b}"
            );
            assert_eq!(
                run.counters, [FENCES; WORLD],
                "fast schedule arrival {arrival:?} mask {mask:#06b}"
            );
        }
    }
}

#[test]
fn the_amended_fence_blocks_every_peer_until_the_late_rank_arrives() {
    let mut blocked = 0;

    for late in 0..WORLD {
        for peers in peer_orders(late) {
            let run = run_amended_rotating_late(late, &peers)
                .unwrap_or_else(|failure| panic!("late rank {late} peers {peers:?}: {failure:?}"));
            assert_eq!(
                run.calls, [FENCES; WORLD],
                "late rank {late} peers {peers:?}"
            );
            assert_eq!(
                run.counters, [FENCES; WORLD],
                "late rank {late} peers {peers:?}"
            );
            assert_eq!(
                run.blocked,
                3 * FENCES,
                "late rank {late} peers {peers:?} must block three peers at every barrier"
            );
            blocked += run.blocked;
        }
    }

    assert_eq!(blocked, 4 * 6 * 3 * FENCES);
}

#[test]
fn the_amended_fence_completes_mixed_schedules() {
    for seed in 0..8u64 {
        let mut lcg = Lcg::new(seed);
        let run = run_amended_planned(|_| random_plan(&mut lcg))
            .unwrap_or_else(|failure| panic!("mixed schedule seed {seed} failed: {failure:?}"));
        assert_eq!(run.calls, [FENCES; WORLD], "mixed schedule seed {seed}");
        assert_eq!(run.counters, [FENCES; WORLD], "mixed schedule seed {seed}");
    }
}

#[test]
fn the_old_slot_fence_reuses_its_counter_and_deadlocks_at_collective_three() {
    let orders = permutations();

    for arrival in &orders {
        for departure in &orders {
            assert_eq!(
                run_old_lockstep(arrival, departure),
                Err(Failure::Deadlocked { call: 2 }),
                "old fence lockstep arrival {arrival:?} departure {departure:?}"
            );
        }
    }

    for late in 0..WORLD {
        for peers in peer_orders(late) {
            assert_eq!(
                run_old_rotating_late(late, &peers),
                Err(Failure::Deadlocked { call: 2 }),
                "old fence rotating late rank {late} peers {peers:?}"
            );
        }
    }

    // Counter-reuse shape: calls 0 and 1 fill both slots to 4 (arrivals 0..3
    // and again 0..3 after the slot index alternates). Call 2 reuses slot 0 and
    // sees arrivals 4..7, so no rank ever observes `arrived == 3`, no rank
    // stores `generation = 2`, and the spin at collective 2 never completes.
}

#[test]
fn the_old_slot_fence_aliases_an_ordinal_across_launches() {
    // Call 93 is launch 2, seq 7 (93 % 86 == 7). Ranks 1..3 are still in
    // launch 1 at the same seq, so the barrier is keyed only by that ordinal.
    let mut fence = SlotFence::with_state(7, [0, 0], true);
    let mut snapshot = Snapshot::with_calls([93, 7, 7, 7]);

    for &rank in &[1, 2, 0, 3] {
        let call = snapshot.ranks[rank].calls;
        snapshot.arrive_slot(&mut fence, rank, call);
    }

    // Rank 3 is the fourth arriver of seq 7: it stores generation = 7.
    assert_eq!(
        snapshot.try_pass_slot(&fence, 3, 7),
        Ok(true),
        "rank 3 is the last arriver of seq 7 and must pass"
    );
    assert_eq!(
        snapshot.try_pass_slot(&fence, 1, 7),
        Ok(true),
        "rank 1 sees generation == seq 7 and must pass"
    );

    // Rank 0 is at barrier 93, but its slot at seq 7 was filled by the
    // launch-1 arrivals, so the old fence reports the barrier as complete. The
    // driver's arrival counts are what notice the two launches differ.
    assert_eq!(
        snapshot.try_pass_slot(&fence, 0, 93),
        Err(Failure::EarlyDeparture {
            rank: 0,
            call: 93,
            missing: vec![1, 2, 3],
        }),
        "a launch-1 arrival must not complete a launch-2 barrier"
    );
}

#[test]
fn the_amended_fence_separates_the_two_launches_and_waits_for_the_late_rank() {
    // The same snapshot shape, now with monotonic counters: rank 0 is at 93,
    // the others at 7, so rank 0's next barrier is instance 94.
    let mut fence = DepartureFence::with_counters([93, 7, 7, 7]);
    let mut snapshot = Snapshot::with_calls([93, 7, 7, 7]);

    for &rank in &[1, 2, 0, 3] {
        snapshot.arrive_amended(&mut fence, rank);
    }

    assert_eq!(
        snapshot.try_pass_amended(&fence, 3, 7),
        Ok(true),
        "rank 3 is the last arriver of instance 8 and must pass"
    );
    assert_eq!(
        snapshot.try_pass_amended(&fence, 1, 7),
        Ok(true),
        "rank 1's target 8 is reached by every peer counter and must pass"
    );

    // Rank 0 waits: its target is 94 while its peers are only at 8. The
    // counter value, not the ordinal, identifies the barrier instance, so there
    // is no cross-launch alias to notice.
    assert_eq!(
        snapshot.try_pass_amended(&fence, 0, 93),
        Ok(false),
        "rank 0 must wait for its peers to reach instance 94"
    );
    assert_eq!(snapshot.blocked, 1);
    assert_eq!(snapshot.ranks[0].calls, 93);
    assert_eq!(fence.counters(), [94, 8, 8, 8]);
}

/// A synthetic decode graph: two `OneshotLaunch` nodes around one plain node,
/// separated by edge records. The plan must name the two collective ordinals in
/// the builder's non-edge index space and must drive two lockstep barriers;
/// `host` mode must add none.
#[test]
fn the_fence_plan_names_exactly_the_collective_sites() {
    fn node(catalog: u64) -> Record {
        Record::Node(Node {
            catalog,
            grid: [1; 3],
            block: [1; 3],
            shared: 0,
            args: Vec::new(),
            slots: Vec::new(),
        })
    }
    fn edge(from: u64, to: u64) -> Record {
        Record::Edge(Edge {
            from,
            to,
            tag: [0; 8],
        })
    }
    fn row(function: &str) -> CatalogRow {
        CatalogRow {
            module: "ember".into(),
            function: function.into(),
            kinds: Vec::new(),
            attrs: Vec::new(),
        }
    }

    let catalog = vec![
        row("comm_OneshotLaunch"),
        row("elementwise_add"),
        row("comm_OneshotLaunch_b"),
    ];
    let graph = Graph {
        records: vec![
            node(0),
            edge(0, 1),
            node(1),
            edge(1, 2),
            node(2),
            edge(2, 3),
        ],
    };

    let plan = FencePlan::build(&graph, &catalog, true).expect("every node has a catalog row");
    assert_eq!(plan.sites(), &[0, 2]);
    assert_eq!(plan.len(), 2);
    assert!(!plan.is_empty());
    assert!(plan.contains(0));
    assert!(!plan.contains(1), "the plain node is not a collective");
    assert!(plan.contains(2));

    let host = FencePlan::build(&graph, &catalog, false).expect("host mode does not scan");
    assert!(host.is_empty());
    assert_eq!(host.len(), 0);
    assert_eq!(host.sites(), &[] as &[usize]);
}

/// The package has two `AllGatherHeadsLaunch` nodes: the hot logits gather the
/// fast chain replaces, and the tail sampling broadcast. `full` fences both, and
/// the builder drops the replaced record. The scan must use the same non-edge
/// ordinal space as the plan.
#[test]
fn the_fence_plan_fences_both_gathers_and_skips_the_replaced_one() {
    fn node(catalog: u64) -> Record {
        Record::Node(Node {
            catalog,
            grid: [1; 3],
            block: [1; 3],
            shared: 0,
            args: Vec::new(),
            slots: Vec::new(),
        })
    }
    fn row(function: &str) -> CatalogRow {
        CatalogRow {
            module: "ember".into(),
            function: function.into(),
            kinds: Vec::new(),
            attrs: Vec::new(),
        }
    }

    let catalog = vec![
        row("comm_OneshotLaunch"),
        row("elementwise_add"),
        row("comm_AllGatherHeadsLaunch_hot"),
        row("comm_AllGatherHeadsLaunch_broadcast"),
    ];
    let graph = Graph {
        records: vec![
            node(0),
            Record::Edge(Edge {
                from: 0,
                to: 2,
                tag: [0; 8],
            }),
            node(1),
            node(2),
            node(3),
        ],
    };

    let plan = FencePlan::build(&graph, &catalog, true).expect("every node has a catalog row");
    assert_eq!(plan.sites(), &[0, 2, 3]);
    let plan = plan.without(2);
    assert_eq!(
        plan.sites(),
        &[0, 3],
        "record 2 is the fast-replaced hot gather; record 3 is the sampling broadcast"
    );
    assert!(!plan.contains(2));
    assert!(plan.contains(3));
}

/// A cross-rank collective outside the allow-list has no departure rule. The
/// plan must refuse it, not fence what it does not understand.
#[test]
fn a_collective_outside_the_allow_list_refuses() {
    fn node(catalog: u64) -> Record {
        Record::Node(Node {
            catalog,
            grid: [1; 3],
            block: [1; 3],
            shared: 0,
            args: Vec::new(),
            slots: Vec::new(),
        })
    }
    fn row(function: &str) -> CatalogRow {
        CatalogRow {
            module: "ember".into(),
            function: function.into(),
            kinds: Vec::new(),
            attrs: Vec::new(),
        }
    }

    let catalog = vec![
        row("comm_OneshotLaunch"),
        row("comm_AllReduceLaunch"),
        row("comm_AllGatherHeadsLaunch"),
    ];
    let graph = Graph {
        records: vec![node(0), node(1), node(2)],
    };

    assert!(is_unfenced_collective("comm_AllReduceLaunch"));
    assert!(!is_unfenced_collective("comm_AllGatherHeadsLaunch"));
    let error = FencePlan::build(&graph, &catalog, true).expect_err("unhandled collective");
    assert!(
        error.to_string().contains("AllReduceLaunch"),
        "the refusal names the kernel: {error}"
    );
    assert!(
        error.to_string().contains("record 1"),
        "the refusal names the non-edge ordinal: {error}"
    );

    let host = FencePlan::build(&graph, &catalog, false).expect("host mode does not scan");
    assert!(host.is_empty());
}

/// The payload's own PCIe DMA pair, verbatim from the plan table (catalogs
/// 54/56 and 55, `docs/receipts/launch-args-2026-11-09/args/`
/// `rank0-plan.tsv.zst`): cross-rank — the C32 profile counts both among the
/// step's collectives — but no `AllGather`/`AllReduce`/`AllToAll`/
/// `ReduceScatter` substring appears in either name, so the scan must key on
/// the `commpcie` namespace to refuse them.
#[test]
fn the_payloads_pcie_dma_collectives_refuse() {
    fn node(catalog: u64) -> Record {
        Record::Node(Node {
            catalog,
            grid: [1; 3],
            block: [1; 3],
            shared: 0,
            args: Vec::new(),
            slots: Vec::new(),
        })
    }
    fn row(function: &str) -> CatalogRow {
        CatalogRow {
            module: "module-50".into(),
            function: function.into(),
            kinds: Vec::new(),
            attrs: Vec::new(),
        }
    }
    const FLAG: &str = "kernel_cutlass_kernel_b12xcommpcie_dma_kernels_FlagLaunch_\
object_at__tensorptri32gmemo10_tensorptri32gmemo10_0";
    const ADD: &str = "kernel_cutlass_kernel_b12xcommpcie_dma_kernels_AddLaunch_\
object_at__tensorptrbf16gmemalign16o10_tensorptrbf16gmemalign16o10_\
tensorptrbf16gmemalign16o10_cutlasscutecore_Pointerobjectatutla_0";

    assert!(is_unfenced_collective(FLAG));
    assert!(is_unfenced_collective(ADD));
    let catalog = vec![row(FLAG), row(ADD)];
    let graph = Graph {
        records: vec![node(0), node(1)],
    };
    let error = FencePlan::build(&graph, &catalog, true).expect_err("the DMA pair refuses");
    assert!(
        error.to_string().contains("FlagLaunch"),
        "the refusal names the kernel: {error}"
    );
    assert!(
        error.to_string().contains("record 0"),
        "the refusal names the non-edge ordinal: {error}"
    );

    let host = FencePlan::build(&graph, &catalog, false).expect("host mode does not scan");
    assert!(host.is_empty());
}
