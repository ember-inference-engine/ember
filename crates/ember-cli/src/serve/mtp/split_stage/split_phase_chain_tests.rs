use super::*;
use crate::serve::tests::replay_serving;

fn dummy_verifier(packed: usize) -> NamedSpecGraph {
    NamedSpecGraph {
        name: format!("packed-verify4x8-drafts7-tokens{packed}"),
        graph: ember_core::mtp::SpecGraph {
            batch: 4,
            drafts: 7,
            width: 8,
            packed,
        },
        device_prefix: true,
        draft_bindings: false,
        state_rows_per_request: 8,
        draft_cursor_lag: None,
    }
}

#[test]
fn split_chain_decision_enforces_every_fail_closed_gate() {
    let one = [dummy_verifier(13)];
    let two = [dummy_verifier(13), dummy_verifier(32)];

    // 1. World-elected DP-EP (`confidence_verifiers == None`) chains when
    //    unmasked, capture is off, and at most one phase consumes Engram.
    assert_eq!(
        split_chain_decision(true, None, false, false, false),
        SplitChainDecision::Chain {
            verify_index: None,
            reason: SplitVerifyReason::WorldElected,
        }
    );
    assert_eq!(
        split_chain_decision(false, None, false, false, false),
        SplitChainDecision::Chain {
            verify_index: None,
            reason: SplitVerifyReason::WorldElected,
        }
    );

    // 2. Non-DP-EP single-verifier chains with `SingleCandidate`.
    assert_eq!(
        split_chain_decision(false, Some(&one), false, false, false),
        SplitChainDecision::Chain {
            verify_index: Some(0),
            reason: SplitVerifyReason::SingleCandidate,
        }
    );

    // 3. DP-EP midpoint with `Some(&one)` MUST NOT skip `dp_ep_split.agree`
    //    because sibling ranks may hold > 1 candidate.
    assert_eq!(
        split_chain_decision(true, Some(&one), false, false, false),
        SplitChainDecision::MidpointSync
    );

    // 4. Multi-verifier selection always keeps midpoint sync.
    assert_eq!(
        split_chain_decision(false, Some(&two), false, false, false),
        SplitChainDecision::MidpointSync
    );
    assert_eq!(
        split_chain_decision(true, Some(&two), false, false, false),
        SplitChainDecision::MidpointSync
    );

    // 5. Active DSML mask, capture active, or both phases consuming Engram
    //    all fail closed to `MidpointSync`.
    assert_eq!(
        split_chain_decision(true, None, true, false, false),
        SplitChainDecision::MidpointSync
    );
    assert_eq!(
        split_chain_decision(true, None, false, true, false),
        SplitChainDecision::MidpointSync
    );
    assert_eq!(
        split_chain_decision(true, None, false, false, true),
        SplitChainDecision::MidpointSync
    );
    assert_eq!(
        split_chain_decision(false, Some(&one), true, false, false),
        SplitChainDecision::MidpointSync
    );
    assert_eq!(
        split_chain_decision(false, Some(&one), false, true, false),
        SplitChainDecision::MidpointSync
    );
    assert_eq!(
        split_chain_decision(false, Some(&one), false, false, true),
        SplitChainDecision::MidpointSync
    );
}

#[derive(Default)]
struct RecordingSplitChainOps {
    events: Vec<String>,
    syncs: usize,
    launches: Vec<String>,
    invalidated: usize,
    drained_zeros: usize,
    drained_failed_proposals: Vec<bool>,
    fail_masks: bool,
    fail_build: Option<&'static str>,
    fail_proposal: bool,
    fail_verify: bool,
    fail_sync: bool,
}

impl SplitPhaseChainOps for RecordingSplitChainOps {
    type StagedUpload = u64;
    type EngramTicket = ();
    type LaunchEvents = (u64, u64);

    fn publish_neutral_masks(&mut self) -> Result<()> {
        self.events.push("publish_neutral_masks".into());
        if self.fail_masks {
            anyhow::bail!("injected mask failure");
        }
        Ok(())
    }

    fn enqueue_wave_frame(&mut self) -> Result<Self::StagedUpload> {
        self.events.push("enqueue_wave_frame".into());
        Ok(42)
    }

    fn ensure_built(&mut self, name: &str) -> Result<u64> {
        self.events.push(format!("ensure_built:{name}"));
        if self.fail_build == Some(name) {
            anyhow::bail!("injected build failure for {name}");
        }
        Ok(if name.contains("proposal") { 101 } else { 202 })
    }

    fn invalidate_resident(&mut self) {
        self.invalidated += 1;
        self.events.push("invalidate_resident".into());
    }

    fn drain_or_leak_staged_upload(&mut self, upload: Self::StagedUpload) {
        assert_eq!(upload, 42);
        self.drained_zeros += 1;
        self.events.push("drain_or_leak_staged_upload".into());
    }

    fn launch_proposal(&mut self, exec: u64) -> Result<Self::EngramTicket> {
        assert_eq!(exec, 101);
        self.events.push("launch_proposal".into());
        if self.fail_proposal {
            anyhow::bail!("injected proposal launch failure");
        }
        self.launches.push("proposal".into());
        Ok(())
    }

    fn arm_and_launch_verify(
        &mut self,
        exec: u64,
    ) -> (Option<Self::LaunchEvents>, Result<Self::EngramTicket>) {
        assert_eq!(exec, 202);
        self.events.push("launch_verify".into());
        if self.fail_verify {
            return (
                Some((1, 2)),
                Err(anyhow::anyhow!("injected verify launch failure")),
            );
        }
        self.launches.push("verify".into());
        (Some((1, 2)), Ok(()))
    }

    fn drain_failed_proposal(&mut self, upload: Self::StagedUpload, prop_engram_armed: bool) {
        assert_eq!(upload, 42);
        self.drained_failed_proposals.push(prop_engram_armed);
        self.events
            .push(format!("drain_failed_proposal:{prop_engram_armed}"));
    }

    fn post_launch_overlap_and_reads(&mut self) -> (Result<()>, Result<()>, Result<()>, bool) {
        self.events.push("post_launch_overlap_and_reads".into());
        (Ok(()), Ok(()), Ok(()), true)
    }

    fn sync_verify_and_settle(
        &mut self,
        upload: Self::StagedUpload,
        verify_ahead_ok: bool,
        host_return_shadow: bool,
    ) -> Result<()> {
        assert_eq!(upload, 42);
        assert!(verify_ahead_ok);
        assert!(host_return_shadow);
        self.syncs += 1;
        self.events.push("sync_verify_and_settle".into());
        if self.fail_sync {
            anyhow::bail!("injected verify sync failure");
        }
        Ok(())
    }
}

fn fnv1a_launches(launches: &[String]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for s in launches {
        for b in s.as_bytes() {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x100000001b3);
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

#[test]
fn chained_split_phases_halve_serving_syncs_preserve_launch_parity_and_handle_faults() {
    let proposal = "packed-proposal4x8-drafts7";
    let verify = "packed-verify4x8-drafts7-tokens32";

    // 1. Steady 1, 4, 16, and 32 chained rounds: exact 50% serving-sync reduction
    //    (`2*N -> N`) and exact FNV-1a parity on the ordered `[proposal, verify]` stream.
    for rounds in [1usize, 4, 16, 32] {
        let mut ops = RecordingSplitChainOps::default();
        let mut expected_launches = Vec::with_capacity(rounds * 2);
        for _ in 0..rounds {
            let ev = run_chained_split_phases(&mut ops, proposal, verify, false)
                .expect("chained round succeeds");
            assert_eq!(ev, Some((1, 2)));
            expected_launches.push("proposal".to_string());
            expected_launches.push("verify".to_string());
        }
        assert_eq!(
            ops.syncs, rounds,
            "chained rounds must issue 1 sync/round (not 2)"
        );
        assert_eq!(
            fnv1a_launches(&ops.launches),
            fnv1a_launches(&expected_launches)
        );
        assert_eq!(ops.invalidated, 0);
        assert_eq!(ops.drained_zeros, 0);
        assert!(ops.drained_failed_proposals.is_empty());
    }

    // Verify exact single-round driver-call ordering (zero midpoint sync between
    // `launch_proposal` and `launch_verify`).
    let mut ordered = RecordingSplitChainOps::default();
    run_chained_split_phases(&mut ordered, proposal, verify, false).unwrap();
    assert_eq!(
        ordered.events,
        vec![
            "publish_neutral_masks",
            "enqueue_wave_frame",
            "ensure_built:packed-proposal4x8-drafts7",
            "ensure_built:packed-verify4x8-drafts7-tokens32",
            "launch_proposal",
            "launch_verify",
            "post_launch_overlap_and_reads",
            "sync_verify_and_settle",
        ]
    );

    // 2. Mask error returns before H2D or any GPU launch.
    let mut mask_err = RecordingSplitChainOps {
        fail_masks: true,
        ..Default::default()
    };
    assert!(run_chained_split_phases(&mut mask_err, proposal, verify, false).is_err());
    assert_eq!(mask_err.events, vec!["publish_neutral_masks"]);
    assert_eq!(mask_err.syncs, 0);

    // 3. Phase-2 build error invalidates resident tracking and drains/leaks staged zeros
    //    before any GPU launch.
    let mut build_err = RecordingSplitChainOps {
        fail_build: Some(verify),
        ..Default::default()
    };
    assert!(run_chained_split_phases(&mut build_err, proposal, verify, false).is_err());
    assert_eq!(build_err.invalidated, 1);
    assert_eq!(build_err.drained_zeros, 1);
    assert!(build_err.launches.is_empty());

    // 4. Phase-2 launch error after Phase 1 already launched drains the in-flight
    //    proposal stream and passes `prop_engram_armed` to settle/abort cleanly.
    let mut verify_err = RecordingSplitChainOps {
        fail_verify: true,
        ..Default::default()
    };
    assert!(run_chained_split_phases(&mut verify_err, proposal, verify, true).is_err());
    assert_eq!(verify_err.invalidated, 1);
    assert_eq!(verify_err.drained_failed_proposals, vec![true]);
    assert_eq!(verify_err.syncs, 0);
    assert_eq!(verify_err.launches, vec!["proposal"]);

    // 5. Trailing sync error propagates immediately without masking.
    let mut sync_err = RecordingSplitChainOps {
        fail_sync: true,
        ..Default::default()
    };
    assert!(run_chained_split_phases(&mut sync_err, proposal, verify, false).is_err());
    assert_eq!(sync_err.syncs, 1);

    // 6. `observe_split_round_commit` with `chained: true` does not pollute
    //    separate `draft_us` / `verify_us` controller buckets.
    let mut serving = replay_serving(false, &[], false);
    let before_est = serving.mtp_split_depth.estimated_total_us(4, 32);
    let chained_telem = SplitRoundTelemetry {
        batch: 4,
        packed: 32,
        draft_us: 0,
        mid_us: 0,
        verify_us: 99_999,
        steady: true,
        chained: true,
        confidence_ready: false,
        proposal_name: proposal.to_string(),
        verify_name: verify.to_string(),
        reason: SplitVerifyReason::WorldElected,
    };
    serving.observe_split_round_commit(chained_telem, &[], &[], &[], &[], None, None, 16);
    assert_eq!(
        serving.mtp_split_depth.estimated_total_us(4, 32),
        before_est,
        "chained telemetry must not skew separate draft_us/verify_us estimates"
    );
}

#[test]
fn chained_split_error_exits_drain_or_retain_direct_frame_sources_without_zeros() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    };

    struct DropTrackedFrame {
        drops: Arc<AtomicUsize>,
        events: Arc<Mutex<Vec<String>>>,
    }

    impl Drop for DropTrackedFrame {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
            self.events.lock().unwrap().push("frame_drop".into());
        }
    }

    struct FrameOwnershipChainOps {
        frame: Option<DropTrackedFrame>,
        events: Arc<Mutex<Vec<String>>>,
        fail_build: Option<&'static str>,
        fail_proposal: bool,
        fail_verify: bool,
        fail_sync: bool,
        drain_ok: bool,
        shutdown: bool,
    }

    impl SplitPhaseChainOps for FrameOwnershipChainOps {
        type StagedUpload = StagedWaveUpload<DropTrackedFrame>;
        type EngramTicket = ();
        type LaunchEvents = ();

        fn publish_neutral_masks(&mut self) -> Result<()> {
            Ok(())
        }

        fn enqueue_wave_frame(&mut self) -> Result<Self::StagedUpload> {
            self.events
                .lock()
                .unwrap()
                .push("enqueue_direct_frame".into());
            let frame = self.frame.take().expect("frame present");
            // Empty `zeros`: models pageable direct-copy `Some(data)` writes
            // reading from `Frame` storage with no zero/coalesced buffers.
            Ok(StagedWaveUpload::armed(frame, Vec::new()))
        }

        fn ensure_built(&mut self, name: &str) -> Result<u64> {
            self.events
                .lock()
                .unwrap()
                .push(format!("ensure_built:{name}"));
            if self.fail_build == Some(name) {
                anyhow::bail!("injected build failure for {name}");
            }
            Ok(1)
        }

        fn invalidate_resident(&mut self) {
            self.events
                .lock()
                .unwrap()
                .push("invalidate_resident".into());
        }

        fn drain_or_leak_staged_upload(&mut self, upload: Self::StagedUpload) {
            let events = Arc::clone(&self.events);
            let drain_ok = self.drain_ok;
            let _ = drain_or_leak_staged_wave_upload(upload, self.shutdown, || {
                events.lock().unwrap().push("drain_sync".into());
                drain_ok
            });
        }

        fn launch_proposal(&mut self, _exec: u64) -> Result<Self::EngramTicket> {
            self.events.lock().unwrap().push("launch_proposal".into());
            if self.fail_proposal {
                anyhow::bail!("injected proposal launch failure");
            }
            Ok(())
        }

        fn arm_and_launch_verify(
            &mut self,
            _exec: u64,
        ) -> (Option<Self::LaunchEvents>, Result<Self::EngramTicket>) {
            self.events.lock().unwrap().push("launch_verify".into());
            if self.fail_verify {
                return (None, Err(anyhow::anyhow!("injected verify launch failure")));
            }
            (Some(()), Ok(()))
        }

        fn drain_failed_proposal(&mut self, upload: Self::StagedUpload, _prop_engram_armed: bool) {
            let events = Arc::clone(&self.events);
            let drain_ok = self.drain_ok;
            let _ = drain_or_leak_staged_wave_upload(upload, self.shutdown, || {
                events.lock().unwrap().push("proposal_drain_sync".into());
                drain_ok
            });
        }

        fn post_launch_overlap_and_reads(&mut self) -> (Result<()>, Result<()>, Result<()>, bool) {
            (Ok(()), Ok(()), Ok(()), false)
        }

        fn sync_verify_and_settle(
            &mut self,
            upload: Self::StagedUpload,
            _verify_ahead_ok: bool,
            _host_return_shadow: bool,
        ) -> Result<()> {
            self.events.lock().unwrap().push("verify_sync".into());
            let ok = !self.fail_sync;
            settle_staged_wave_upload(upload, ok);
            if !ok {
                anyhow::bail!("injected verify sync failure");
            }
            Ok(())
        }
    }

    let proposal = "packed-proposal4x8-drafts7";
    let verify = "packed-verify4x8-drafts7-tokens32";
    let run = |fail_build, fail_proposal, fail_verify, fail_sync, drain_ok, shutdown| {
        let drops = Arc::new(AtomicUsize::new(0));
        let events = Arc::new(Mutex::new(Vec::new()));
        let mut ops = FrameOwnershipChainOps {
            frame: Some(DropTrackedFrame {
                drops: Arc::clone(&drops),
                events: Arc::clone(&events),
            }),
            events: Arc::clone(&events),
            fail_build,
            fail_proposal,
            fail_verify,
            fail_sync,
            drain_ok,
            shutdown,
        };
        let res = run_chained_split_phases(&mut ops, proposal, verify, false);
        let log = events.lock().unwrap().clone();
        (res.is_ok(), drops.load(Ordering::SeqCst), log)
    };

    // 1. Verify-build failure with empty `zeros` and successful drain:
    //    stream sync MUST complete before `Frame` drops.
    let (ok, drops, log) = run(Some(verify), false, false, false, true, false);
    assert!(!ok);
    assert_eq!(drops, 1);
    let sync_pos = log.iter().position(|e| e == "drain_sync").unwrap();
    let drop_pos = log.iter().position(|e| e == "frame_drop").unwrap();
    assert!(sync_pos < drop_pos, "frame dropped before drain: {log:?}");

    // 2. Verify-build failure with failed drain (and with shutdown skip):
    //    direct `Frame` payload MUST remain retained (not dropped).
    for (drain_ok, shutdown) in [(false, false), (true, true)] {
        let (ok, drops, log) = run(Some(verify), false, false, false, drain_ok, shutdown);
        assert!(!ok);
        assert_eq!(
            drops, 0,
            "frame must stay retained on unproven drain: {log:?}"
        );
    }

    // 3. Verify-launch failure (`drain_failed_proposal`):
    //    - successful drain syncs before frame drop;
    //    - failed drain or shutdown skip retains the direct `Frame` payload.
    let (ok, drops, log) = run(None, false, true, false, true, false);
    assert!(!ok);
    assert_eq!(drops, 1);
    let sync_pos = log.iter().position(|e| e == "proposal_drain_sync").unwrap();
    let drop_pos = log.iter().position(|e| e == "frame_drop").unwrap();
    assert!(
        sync_pos < drop_pos,
        "frame dropped before proposal drain: {log:?}"
    );
    for (drain_ok, shutdown) in [(false, false), (true, true)] {
        let (ok, drops, log) = run(None, false, true, false, drain_ok, shutdown);
        assert!(!ok);
        assert_eq!(
            drops, 0,
            "frame must stay retained on failed proposal drain: {log:?}"
        );
    }

    // 4. Final verify sync failure (`sync_verify_and_settle`):
    //    direct `Frame` payload MUST remain retained.
    let (ok, drops, log) = run(None, false, false, true, true, false);
    assert!(!ok);
    assert_eq!(
        drops, 0,
        "frame must stay retained on verify sync error: {log:?}"
    );

    // 5. Proposal-build and proposal-launch failures with failed drain retain
    //    the direct `Frame` payload; normal success drops only after verify sync.
    for (fb, fp) in [(Some(proposal), false), (None, true)] {
        let (ok, drops, log) = run(fb, fp, false, false, false, false);
        assert!(!ok);
        assert_eq!(
            drops, 0,
            "frame must stay retained on failed drain: {log:?}"
        );
    }
    let (ok, drops, log) = run(None, false, false, false, true, false);
    assert!(ok);
    assert_eq!(drops, 1);
    let sync_pos = log.iter().position(|e| e == "verify_sync").unwrap();
    let drop_pos = log.iter().position(|e| e == "frame_drop").unwrap();
    assert!(
        sync_pos < drop_pos,
        "frame dropped before verify sync: {log:?}"
    );
}

#[test]
fn with_split_mask_rows_handles_inline_128_and_overflow_129_identically() {
    let make_group = |n: usize| -> (Vec<Live>, Vec<crate::mtp_serve::ServingLane>) {
        let lives: Vec<Live> = (0..n)
            .map(|slot| {
                let (mut l, _, _) =
                    crate::serve::tests::mtp_advanced_live(41 + (slot % 17), 7, 512, &[]);
                l.slot = slot as i64;
                l
            })
            .collect();
        let lanes = lives.iter().map(|l| l.mtp.clone().unwrap()).collect();
        (lives, lanes)
    };

    // 1. Contiguous 128-lane C512 wave (inline stack path).
    let (mut group128, lanes128) = make_group(128);
    let submitted128: Vec<usize> = (0..128).collect();
    let lengths128: Vec<Option<usize>> = (0..128).map(|i| Some((i % 8) + 1)).collect();
    let mut seen = Vec::new();
    Serving::with_split_mask_rows(
        &submitted128,
        &lengths128,
        &lanes128,
        &mut group128,
        6,
        |rows| {
            seen = rows
                .iter()
                .map(|r| (r.row, r.limit, r.identity.0))
                .collect();
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(seen.len(), 128);
    assert_eq!(seen[0], (0, 1, 0));
    assert_eq!(seen[7], (7, 6, 7));
    assert_eq!(seen[127], (127, 6, 127));

    // 2. Non-contiguous shuffled subset inside inline 128-lane stack path.
    let shuffled: Vec<usize> = (0..64).rev().map(|i| i * 2 + 1).collect();
    Serving::with_split_mask_rows(
        &shuffled,
        &lengths128,
        &lanes128,
        &mut group128,
        8,
        |rows| {
            seen = rows
                .iter()
                .map(|r| (r.row, r.limit, r.identity.0))
                .collect();
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(seen.len(), 64);
    assert_eq!(seen[0], (0, 8, 127));
    assert_eq!(seen[63], (63, 2, 1));

    // 3. Duplicate and out-of-range indices inside `group.len() <= 128` fail closed.
    let (mut small_group, small_lanes) = make_group(10);
    let small_lengths = vec![Some(4); 10];
    assert!(Serving::with_split_mask_rows(
        &[1, 1],
        &small_lengths,
        &small_lanes,
        &mut small_group,
        8,
        |_| Ok(()),
    )
    .is_err());
    assert!(Serving::with_split_mask_rows(
        &[0, 12],
        &small_lengths,
        &small_lanes,
        &mut small_group,
        8,
        |_| Ok(()),
    )
    .is_err());

    // 4. Contiguous 256-lane (C1024) and 512-lane (C2048) inline waves, plus
    //    513-lane overflow (> INLINE_SPLIT_LANES) heap fallback.
    for n in [256usize, 512, 513] {
        let (mut group_n, lanes_n) = make_group(n);
        let submitted_n: Vec<usize> = (0..n).rev().collect();
        let lengths_n: Vec<Option<usize>> = vec![Some(5); n];
        Serving::with_split_mask_rows(
            &submitted_n,
            &lengths_n,
            &lanes_n,
            &mut group_n,
            8,
            |rows| {
                assert_eq!(rows.len(), n);
                assert_eq!(rows[0].identity.0, (n - 1) as i64);
                assert_eq!(rows[n - 1].identity.0, 0);
                Ok(())
            },
        )
        .unwrap();
    }
}

#[test]
fn with_split_mask_rows_selected_keeps_original_row_indices_inline_and_overflow_and_fails_closed() {
    let make_group = |n: usize| -> (Vec<Live>, Vec<crate::mtp_serve::ServingLane>) {
        let lives: Vec<Live> = (0..n)
            .map(|slot| {
                let (mut l, _, _) =
                    crate::serve::tests::mtp_advanced_live(41 + (slot % 17), 7, 512, &[]);
                l.slot = slot as i64;
                l
            })
            .collect();
        let lanes = lives.iter().map(|l| l.mtp.clone().unwrap()).collect();
        (lives, lanes)
    };

    // Exercise inline contiguous (20), inline reversed (20), inline boundary (128),
    // and heap overflow (129) identically.
    for (n, reverse) in [(20usize, false), (20, true), (128, true), (129, true)] {
        let (mut group, lanes) = make_group(n);
        let submitted: Vec<usize> = if reverse {
            (0..n).rev().collect()
        } else {
            (0..n).collect()
        };
        let lengths = vec![Some(5); n];
        let selected: Vec<bool> = (0..n).map(|row| row % 3 == 0).collect();
        let mut seen = Vec::new();
        Serving::with_split_mask_rows_selected(
            &submitted,
            &lengths,
            &lanes,
            &mut group,
            4,
            &selected,
            |rows| {
                seen = rows
                    .iter()
                    .map(|row| (row.row, row.limit, row.identity.0))
                    .collect();
                Ok(())
            },
        )
        .unwrap();
        let expected_rows: Vec<usize> = (0..n).filter(|row| row % 3 == 0).collect();
        assert_eq!(seen.len(), expected_rows.len(), "n={n} reverse={reverse}");
        for ((row, limit, slot), expected_row) in seen.iter().zip(&expected_rows) {
            assert_eq!(
                row, expected_row,
                "selected row keeps its compact row index (n={n})"
            );
            assert_eq!(*limit, 4, "selected row uses the early mask cap (n={n})");
            let expected_slot = if reverse {
                (n - 1 - *expected_row) as i64
            } else {
                *expected_row as i64
            };
            assert_eq!(
                *slot, expected_slot,
                "selected row keeps its original submitted lane identity (n={n})"
            );
        }
    }

    let (mut group, lanes) = make_group(20);
    let submitted: Vec<usize> = (0..20).rev().collect();
    let lengths = vec![Some(5); 20];
    let none = vec![false; submitted.len()];
    Serving::with_split_mask_rows_selected(
        &submitted,
        &lengths,
        &lanes,
        &mut group,
        8,
        &none,
        |_| panic!("empty selection must not publish a batch"),
    )
    .unwrap();
    assert!(Serving::with_split_mask_rows_selected(
        &submitted,
        &lengths,
        &lanes,
        &mut group,
        8,
        &[true; 3],
        |_| Ok(()),
    )
    .is_err());
    assert!(Serving::with_split_mask_rows_selected(
        &[0usize, 0],
        &lengths,
        &lanes,
        &mut group,
        8,
        &[true, true],
        |_| Ok(()),
    )
    .is_err());
}
