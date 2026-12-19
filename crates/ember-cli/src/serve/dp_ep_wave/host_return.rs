//! Rank-local paced shadow host-tier KV restore lifecycle for DP4-EP4 waves.
//!
//! Under DP4-EP4 each rank owns its own independent sessions, KV pool, and
//! [`crate::serve::host_tier::HostTier`], so a returning multi-turn session
//! never needs a cross-rank `stage_restore` vote. Deferring large host-tier
//! restores onto the async transfer engine on admission lets sibling lanes and
//! peer GPUs keep decoding while the returning checkpoint streams in bounded
//! slices overlapped with GPU decode kernels (`enqueue_host_return_shadow` /
//! `finish_host_return_shadow`) and bounded uncredited drain slices during
//! prefill or zero-live rounds, then promotes locally as soon as the transfer
//! finishes.

use super::*;

impl Serving {
    /// Whether a DP-EP admission may defer a large host-tier KV restore onto
    /// the async transfer engine instead of blocking the entire 4-GPU fleet on
    /// a synchronous H2D copy. Disabled under `--deterministic`.
    #[inline]
    pub(super) fn dp_ep_defers_host_restore(&self) -> bool {
        !self.deterministic
            && !self.rank_world().is_some_and(|w| {
                w.dual_mode()
                    .is_some_and(|dm| dm.active_mode() == crate::dual_mode::ExecutionMode::Narrow)
            })
    }

    /// Admit and stage this rank's local candidates for a new DP-EP wave.
    ///
    /// Returning host-tier sessions whose checkpoint exceeds one transfer
    /// quantum are deferred onto the async host-tier engine (unless
    /// `--deterministic`) so ready siblings and peer ranks begin prefill and
    /// decode immediately instead of stalling behind a synchronous H2D restore.
    #[cfg(test)]
    pub(super) fn admit_dp_ep_initial_wave(
        &mut self,
        candidates: Vec<WaveCandidate>,
        deferred_siblings: usize,
    ) -> Vec<Live> {
        let mut deferred_joins = VecDeque::new();
        self.admit_dp_ep_initial_wave_inner(
            candidates,
            &[],
            false,
            deferred_siblings,
            &mut deferred_joins,
        )
    }

    /// Admit and stage this rank's local candidates for a new DP-EP wave.
    ///
    /// Returning host-tier sessions whose checkpoint exceeds one transfer
    /// quantum are deferred onto the async host-tier engine (unless
    /// `--deterministic`) so ready siblings and peer ranks begin prefill and
    /// decode immediately instead of stalling behind a synchronous H2D restore.
    ///
    /// In continuous mode, if transient ring/slot capacity (`SnapshotCapacity`,
    /// `FeatureSlotCapacity`, or `PageLeaseBusy`) is hit after at least one
    /// candidate has already been admitted, the admitted lanes stay live and
    /// the unadmitted tail is queued onto `deferred_joins` in arrival order
    /// instead of aborting the entire wave with HTTP 503.
    pub(super) fn admit_dp_ep_initial_wave_with_backpressure(
        &mut self,
        candidates: Vec<WaveCandidate>,
        candidate_pioneers: &[Option<SharedHeadKey>],
        continuous: bool,
        deferred_joins: &mut VecDeque<DeferredDpEpJoin>,
    ) -> Vec<Live> {
        let deferred_siblings = deferred_joins.len();
        self.admit_dp_ep_initial_wave_inner(
            candidates,
            candidate_pioneers,
            continuous,
            deferred_siblings,
            deferred_joins,
        )
    }

    fn admit_dp_ep_initial_wave_inner(
        &mut self,
        candidates: Vec<WaveCandidate>,
        candidate_pioneers: &[Option<SharedHeadKey>],
        continuous: bool,
        base_deferred_siblings: usize,
        deferred_joins: &mut VecDeque<DeferredDpEpJoin>,
    ) -> Vec<Live> {
        if candidates.is_empty() {
            return Vec::new();
        }
        self.sync_shared_host_tier();
        self.sync_wide_parked_checkpoints_if_dirty();
        let hydrated_mask = self.try_hydrate_wide_peer_prefixes_for_candidates(&candidates);
        let defer_host_restore = self.dp_ep_defers_host_restore();
        let (mut admitted, deferred_overflow) =
            match self.admit_wave_with_defer(candidates, defer_host_restore) {
                Ok(admitted) => (admitted, Vec::new()),
                Err(failure) => {
                    let WaveAdmissionFailure {
                        error,
                        unadmitted,
                        mut lives,
                    } = failure;
                    let deferrable_capacity = continuous
                        && !lives.is_empty()
                        && (error.is::<SnapshotCapacity>()
                            || error.is::<FeatureSlotCapacity>()
                            || error.is::<PageLeaseBusy>());
                    if deferrable_capacity {
                        (lives, unadmitted)
                    } else {
                        self.host_restore_abort_all();
                        for mut candidate in unadmitted {
                            note_failure(
                                &mut candidate.conn,
                                &mut self.metrics,
                                &error,
                                self.context_dead,
                            );
                        }
                        let dead = self.context_dead;
                        self.abandon_wave_and_clear(
                            &mut lives,
                            std::iter::empty(),
                            Vec::new(),
                            &error,
                            dead,
                            false,
                        );
                        return Vec::new();
                    }
                }
            };
        if !hydrated_mask.is_empty() {
            for (idx, lane) in admitted.iter_mut().enumerate() {
                if hydrated_mask.get(idx).copied().unwrap_or(false) {
                    lane.per_request.peer_hydrated = true;
                }
            }
        }

        let admitted_count = admitted.len();
        let deferred_siblings = base_deferred_siblings.saturating_add(deferred_overflow.len());
        for (slot, lane) in admitted.iter_mut().enumerate() {
            lane.slot = slot as i64;
            lane.state_slot = self.live_state_slot(slot as i64);
            lane.sink.set_slot(slot as i64);
        }
        let mut pending_host: Vec<Live> = admitted
            .extract_if(.., |lane| lane.host_return_pending())
            .collect();
        if !pending_host.is_empty() {
            start_batch_streams(&mut pending_host, self.sse_keepalive);
        }
        let mut stage_err: Option<anyhow::Error> = None;
        if !admitted.is_empty() {
            let abort_all = |serving: &mut Serving,
                             ready: &mut Vec<Live>,
                             pending: &mut Vec<Live>,
                             err: &anyhow::Error,
                             clear_pages: bool| {
                serving.host_restore_abort_all();
                ready.append(pending);
                let dead = serving.context_dead;
                serving.abandon_wave_and_clear(
                    ready,
                    std::iter::empty(),
                    Vec::new(),
                    err,
                    dead,
                    clear_pages,
                );
            };
            if self.kv_pool.is_some() {
                if let Err(err) = self.lease_pooled_wave(&mut admitted) {
                    abort_all(self, &mut admitted, &mut pending_host, &err, false);
                    stage_err = Some(err);
                }
            }
            if stage_err.is_none() {
                if let Err(err) = self.stage_batch(&mut admitted) {
                    abort_all(self, &mut admitted, &mut pending_host, &err, true);
                    stage_err = Some(err);
                }
            }
            if stage_err.is_none() {
                start_batch_streams(&mut admitted, self.sse_keepalive);
                let cohort = admitted.len();
                let total_cohort = cohort.saturating_add(deferred_siblings);
                // When a dual-mode world is currently Narrow and this
                // wave fits inside the Narrow cap, `NarrowJoin` will
                // immediately restage every lane onto its assigned
                // `narrow_slot` and arm chunk-0 Engram symmetrically
                // across all `W` ranks. Skipping the provisional solo
                // Wide `prefetch_first_engram_rung` avoids queuing an
                // abandoned gather on the FIFO prefetch worker.
                let defer_narrow_engram = self.rank_world_ref().is_some_and(|w| {
                    w.dual_mode().is_some_and(|dm| {
                        dm.active_mode() == crate::dual_mode::ExecutionMode::Narrow
                            && total_cohort.saturating_mul(w.degree())
                                <= dm.policy().leave_above_lanes
                    })
                });
                for lane in admitted.iter_mut() {
                    let res = if defer_narrow_engram && !lane.had_images {
                        self.prefill_stage_ladder(lane, cohort)
                    } else {
                        self.prefill_begin(lane, cohort)
                    };
                    if let Err(err) = res {
                        abort_all(self, &mut admitted, &mut pending_host, &err, true);
                        stage_err = Some(err);
                        break;
                    }
                }
            }
        }
        if let Some(err) = stage_err {
            for mut candidate in deferred_overflow {
                note_failure(
                    &mut candidate.conn,
                    &mut self.metrics,
                    &err,
                    self.context_dead,
                );
            }
            return Vec::new();
        }
        if !deferred_overflow.is_empty() {
            // Preserve exact original arrival order ahead of any later-arriving
            // cold-pioneer siblings already queued in `deferred_joins`.
            for (offset, candidate) in deferred_overflow.into_iter().enumerate().rev() {
                let head_key = candidate_pioneers
                    .get(admitted_count.saturating_add(offset))
                    .copied()
                    .flatten();
                let internal_self_test_lane = candidate.input.test.is_self_test();
                deferred_joins.push_front(DeferredDpEpJoin {
                    payload: DeferredDpEpPayload::Prepared {
                        join: Box::new(PreparedBatchJoin {
                            conn: candidate.conn,
                            lane: BatchLane {
                                input: candidate.input,
                                session: candidate.session,
                                req: candidate.req,
                                reply: candidate.reply,
                                stamp: candidate.stamp,
                                precomputed_local_chain: None,
                                precomputed_dm_chain: None,
                            },
                            internal_self_test_lane,
                            enqueued_at: Some(candidate.enqueued_at),
                        }),
                        head_key,
                    },
                    _permit: None,
                });
            }
        }
        if !pending_host.is_empty() {
            admitted.append(&mut pending_host);
            admitted.sort_by_key(|lane| lane.slot);
        }
        admitted
    }

    /// Promote every deferred host-tier return on this rank whose async H2D
    /// transfer has finished, and demote any ticket that failed or rolled back
    /// cleanly to the miss ladder.
    ///
    /// Runs strictly rank-locally before `advance_dp_ep_local_rungs` and
    /// `dp_ep_agree_step` because each DP-EP rank owns an independent KV pool
    /// and host tier. When the hot snapshot ring is transiently full while
    /// active non-pending sibling lanes are still decoding, promotion defers
    /// until a sibling retires and frees a snapshot row instead of killing an
    /// already-200-OK stream with in-stream `snapshot_capacity`. When no active
    /// non-pending sibling remains, capacity refusal still fails closed so the
    /// epoch can never deadlock.
    /// Returns the number of lanes transitioned out of `host_return_pending()`.
    pub(super) fn promote_dp_ep_host_returns(
        &mut self,
        lives: &mut Vec<Live>,
        first_error: &mut Option<anyhow::Error>,
    ) -> usize {
        if !lives.iter().any(Live::host_return_pending) {
            return 0;
        }
        let cohort = lives.len().max(1);
        let mut transitioned = 0usize;
        let mut index = 0usize;
        let mut snapshot_capacity_full = false;
        while index < lives.len() {
            if lives[index].done || !lives[index].host_return_pending() {
                index += 1;
                continue;
            }
            let already_published = lives[index].host_return_published();
            let slot = lives[index].slot;
            let ready_or_failed = if already_published {
                true
            } else {
                match self.host_restore_pending_for(slot) {
                    Some((done, total)) if done < total => {
                        index += 1;
                        continue;
                    }
                    Some(_) => true,
                    None => false,
                }
            };
            let has_active_non_pending = lives
                .iter()
                .enumerate()
                .any(|(i, other)| i != index && !other.done && !other.host_return_pending());
            if snapshot_capacity_full && has_active_non_pending {
                index += 1;
                continue;
            }
            let mut lane = lives.remove(index);
            let result = if ready_or_failed {
                self.promote_host_return_with_defer(lane, lives, cohort, has_active_non_pending)
            } else {
                self.host_restore_abort_for(slot);
                lane.host_origin = None;
                lane.resume.prefix_len = 0;
                lane.resume.prefix_slot = 0;
                lane.resume.snapshot_slot = 0;
                self.demote_host_return_or_hold(lane, lives, cohort)
            };
            match result {
                Ok(mut promoted) => {
                    if let Some(err) = promoted.failure.take() {
                        if err.is::<SnapshotCapacity>() && has_active_non_pending {
                            if let Some(mut lease) = promoted.pool_lease.take() {
                                self.clear_lease_pages(&mut lease);
                            }
                            promoted.pages.clear();
                            promoted.prefix_ticket = None;
                            promoted.mtp = None;
                            promoted.mtp_prefill = None;
                            promoted.resume.prefix_slot = HOST_RETURN_PENDING_SLOT;
                            promoted.resume.snapshot_slot = HOST_RETURN_PENDING_SLOT;
                            lives.insert(index, promoted);
                            index += 1;
                            snapshot_capacity_full = true;
                        } else {
                            self.note_plan_progress();
                            self.retire_failed_dp_ep_host_return(promoted, &err, first_error);
                        }
                    } else if promoted.host_return_pending() {
                        lives.insert(index, promoted);
                        index += 1;
                        snapshot_capacity_full = true;
                    } else {
                        self.note_plan_progress();
                        lives.insert(index, promoted);
                        index += 1;
                        transitioned += 1;
                    }
                }
                Err(failed) => {
                    let (lane, err) = *failed;
                    self.note_plan_progress();
                    self.retire_failed_dp_ep_host_return(lane, &err, first_error);
                }
            }
        }
        transitioned
    }

    /// Retire one DP-EP lane whose host-return promotion and miss fallback both
    /// failed, answering only that lane's client while leaving sibling lanes
    /// and peer ranks intact.
    fn retire_failed_dp_ep_host_return(
        &mut self,
        lane: Live,
        error: &anyhow::Error,
        first_error: &mut Option<anyhow::Error>,
    ) {
        self.host_restore_abort_for(lane.slot);
        let dead = self.context_dead;
        let mut single = vec![lane];
        self.abandon_wave_and_clear(
            &mut single,
            std::iter::empty(),
            Vec::new(),
            error,
            dead,
            true,
        );
        if first_error.is_none() {
            *first_error = Some(anyhow::anyhow!("{error:#}"));
        }
    }

    /// Advance at most one bounded host-return slice after a DP-EP step.
    ///
    /// - After a real local decode or speculative step (`Some(trace_step)`),
    ///   consumes any remaining quantum left over from the shadow-overlapped
    ///   `enqueue_host_return_shadow` transfer (`0` extra work when the shadow
    ///   upload already finished the quantum during GPU kernels).
    /// - After a prefill, zero-live, or `WaitHostReturn` step (`None`),
    ///   consumes any remaining quantum left over from an uncredited shadow
    ///   upload overlapped with the step's GPU launch (`0` extra post-sync
    ///   work when the shadow slice already satisfied the quantum), or moves
    ///   one bounded uncredited drain slice when no GPU launch overlapped it.
    #[inline]
    pub(super) fn advance_dp_ep_host_return_after_step(
        &mut self,
        credited_decode_round: Option<i64>,
        lives: &[Live],
    ) {
        if !self.host_restore_has_pending() {
            return;
        }
        match credited_decode_round {
            Some(round) => self.advance_host_return(round as u64, lives),
            None => self.advance_host_return_uncredited(lives),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::tests::{join_restore_serving, pair, test_live};
    use crate::session::host_transfer::HostImage;

    fn dp_ep_candidate_meta(boot: &PrefixBoot, tokens: Vec<u32>, origin: [u8; 32]) -> CachedPrefix {
        let render = RenderIdentity {
            style: 0,
            thinking: false,
        };
        let pages = tokens.len() / 16;
        CachedPrefix {
            key: boot.key(tokens, render),
            slot: 0,
            page_base: 0,
            pages: Vec::new(),
            lease: None,
            stored_pages: pages,
            page_count: pages,
            snapshot_pages: 0..0,
            in_use: false,
            shared_readers: 0,
            row_reuse_inflight: false,
            poisoned: false,
            host_origin: Some(origin),
            seq: 1,
            last_used: 1,
            last_active_ms: 0,
            arm: StateArm::Dense,
            chain: None,
            link: Some(ChainLink {
                parent: None,
                reply: false,
                stored_alloc: 0,
                stored_turns: 0,
                had_child: false,
                shared_or_forked: false,
                reused: false,
            }),
            writer: Some((1, 1)),
        }
    }

    fn pending_lane(slot: i64, ids: Vec<u32>, budget: u32, origin: [u8; 32]) -> Live {
        let mut lane = test_live(NetConn::new(pair().1));
        lane.slot = slot;
        lane.state_slot = slot + 1;
        lane.ids = ids.into();
        lane.budget = budget;
        lane.host_origin = Some(origin);
        lane.resume.prefix_slot = HOST_RETURN_PENDING_SLOT;
        lane.resume.prefix_len = 0;
        lane.resume.snapshot_slot = 0;
        lane
    }

    #[test]
    fn dp_ep_wait_host_return_keeps_epoch_alive_until_restoring_rank_promotes() {
        let world = super::dp_ep_audit_tests::dp4_world();

        let agree_4 = |reports: [DpEpRankStepReport; 4]| {
            std::thread::scope(|s| {
                let hs: Vec<_> = reports
                    .into_iter()
                    .enumerate()
                    .map(|(rank, rep)| {
                        let w = std::sync::Arc::clone(&world);
                        s.spawn(move || w.dp_ep_agree_step(rank, rep).unwrap().0)
                    })
                    .collect();
                hs.into_iter()
                    .map(|h| h.join().unwrap())
                    .collect::<Vec<_>>()
            })
        };

        // 1. Rank 0 has a restoring HostTier lane while ranks 1..3 have active
        //    decode work: peers immediately run Decode with rank 0 zero-live
        //    (never stalled by rank 0's restore).
        let mk_rep = || {
            let mut rep = DpEpRankStepReport::default();
            rep.generation = 1;
            rep.continuous = true;
            rep
        };
        let mut step1 = [mk_rep(), mk_rep(), mk_rep(), mk_rep()];
        step1[0].pending_host_returns = 1;
        for rep in &mut step1[1..] {
            rep.decode_lanes = 4;
            rep.decode_tokens = 4;
            rep.decode_graph = Some("decode4".into());
        }
        let d1 = agree_4(step1);
        assert!(d1.iter().all(|d| d.kind == DpEpStepKind::Decode));
        assert_eq!(d1[0].active_ranks, vec![false, true, true, true]);

        // 2. Ranks 1..3 drain while rank 0 still has a pending host return
        //    (even with `continuous = false`): world emits `WaitHostReturn`
        //    instead of prematurely exiting with `Done`.
        let mut step2 = [mk_rep(), mk_rep(), mk_rep(), mk_rep()];
        for rep in &mut step2 {
            rep.continuous = false;
        }
        step2[0].pending_host_returns = 1;
        let d2 = agree_4(step2);
        assert!(d2.iter().all(|d| d.kind == DpEpStepKind::WaitHostReturn));

        // 3. Rank 0 promotes locally and reports decode ready: world schedules
        //    rank 0 cleanly and then retires with `Done`.
        let mut step3 = [mk_rep(), mk_rep(), mk_rep(), mk_rep()];
        step3[0].decode_lanes = 1;
        step3[0].decode_tokens = 1;
        step3[0].decode_graph = Some("decode1".into());
        let d3 = agree_4(step3);
        assert!(d3.iter().all(|d| d.kind == DpEpStepKind::Decode));
        assert_eq!(d3[0].active_ranks, vec![true, false, false, false]);

        let step4 = [mk_rep(), mk_rep(), mk_rep(), mk_rep()];
        let d4 = agree_4(step4);
        assert!(d4.iter().all(|d| d.kind == DpEpStepKind::Done));
    }

    #[test]
    fn dp_ep_host_return_classifies_promotes_ready_and_demotes_failed_locally() {
        const PAGE: usize = 16;
        const SLOT_READY: i64 = 0;
        const SLOT_FAIL: i64 = 1;
        const SLOT_QUEUED: i64 = 2;
        const PEER_SLOT: i64 = 3;
        const ORIGIN_0: [u8; 32] = [0x11; 32];
        const ORIGIN_1: [u8; 32] = [0x22; 32];
        const ORIGIN_2: [u8; 32] = [0x33; 32];

        let mut serving = join_restore_serving(PAGE);
        serving.max_batch = 4;
        serving.kv_pool = Some(ember_core::PagePool::new(64));
        assert!(
            serving.dp_ep_defers_host_restore(),
            "non-deterministic DP-EP must defer large host-tier restores by default"
        );
        serving.deterministic = true;
        assert!(
            !serving.dp_ep_defers_host_restore(),
            "--deterministic must keep host-tier restores synchronous"
        );
        serving.deterministic = false;

        let boot = serving.prefix_boot.clone().expect("fixture prefix boot");
        let p0_stored: Vec<u32> = (100..132).collect();
        let p0_prompt: Vec<u32> = (100..148).collect();
        let p1_stored: Vec<u32> = (200..232).collect();
        let p1_prompt: Vec<u32> = (200..248).collect();
        let p2_stored: Vec<u32> = (300..332).collect();
        let p2_prompt: Vec<u32> = (300..348).collect();

        let mut tier = crate::serve::host_tier::HostTier::test_with_bound(1 << 20);
        let id0 = tier.test_insert(
            ORIGIN_0,
            dp_ep_candidate_meta(&boot, p0_stored, ORIGIN_0),
            HostImage::test_payload(vec![0u8; 3], vec![1], PAGE as u32, 1).expect("image 0"),
        );
        let id1 = tier.test_insert(
            ORIGIN_1,
            dp_ep_candidate_meta(&boot, p1_stored, ORIGIN_1),
            HostImage::test_payload(vec![0u8; 3], vec![1], PAGE as u32, 1).expect("image 1"),
        );
        let id2 = tier.test_insert(
            ORIGIN_2,
            dp_ep_candidate_meta(&boot, p2_stored, ORIGIN_2),
            HostImage::test_payload(vec![0u8; 3], vec![1], PAGE as u32, 1).expect("image 2"),
        );
        serving.host_tier = tier;

        // Slot 0 Ready, Slot 1 Active (incomplete -> fails on advance without
        // GPU transfer engine), Slot 2 Queued behind them.
        serving.test_seed_pending_host_restore(id0, SLOT_READY, 4, true);
        serving.test_seed_pending_host_restore(id1, SLOT_FAIL, 5, false);
        serving.test_seed_queued_host_restore(id2, SLOT_QUEUED);

        let mut peer = test_live(NetConn::new(pair().1));
        peer.slot = PEER_SLOT;
        let mut lives = vec![
            pending_lane(SLOT_READY, p0_prompt, 32, ORIGIN_0),
            pending_lane(SLOT_FAIL, p1_prompt, 32, ORIGIN_1),
            pending_lane(SLOT_QUEUED, p2_prompt, 32, ORIGIN_2),
            peer,
        ];

        // Pending host-return lanes must never enter decode/spec/prefill demand.
        let before = DpEpReady::classify(&lives);
        assert_eq!(before.dense, 1);
        assert_eq!(before.spec, 0);
        assert!(!before.has_prefill);
        assert_eq!(before.host_returns, 3);
        assert!(!lane_is_decode_ready(&lives[0]));
        assert!(lane_is_decode_ready(&lives[3]));

        // Drive one post-step slice: skips Ready slot 0, fails slot 1 (no
        // device transfer), leaves slot 0 Ready and slot 2 Queued.
        serving.advance_dp_ep_host_return_after_step(Some(1), &lives);
        assert_eq!(serving.host_restore_pending_for(SLOT_READY), Some((3, 3)));
        assert_eq!(serving.host_restore_pending_for(SLOT_FAIL), None);
        assert_eq!(serving.host_restore_pending_for(SLOT_QUEUED), Some((0, 3)));

        // Rank-local promotion handles Ready slot 0 (on CPU replay without a
        // GPU transfer engine, `host_restore_finish_for` fails closed without
        // losing `id0` in `host_candidates()` and demotes cleanly) AND Failed
        // slot 1 (demoted to miss) while leaving Queued slot 2 pending and
        // Peer slot 3 completely undisturbed.
        let mut first_error = None;
        let transitioned = serving.promote_dp_ep_host_returns(&mut lives, &mut first_error);
        assert_eq!(transitioned, 2);
        assert!(first_error.is_none());
        assert_eq!(lives.len(), 4);

        let lane0 = lives.iter().find(|l| l.slot == SLOT_READY).unwrap();
        assert!(!lane0.host_return_pending());
        assert!(
            serving.host_restore_pending_for(SLOT_READY).is_none(),
            "ready slot 0 ticket must be consumed on promotion attempt"
        );
        assert!(
            serving.host_candidates().any(|(cid, _)| cid == id0),
            "failed terminal fence on CPU replay must preserve candidate id0"
        );
        let lane1 = lives.iter().find(|l| l.slot == SLOT_FAIL).unwrap();
        assert!(!lane1.host_return_pending());
        assert!(
            !serving.host_tier.test_failed_lane(SLOT_FAIL),
            "failed slot 1 mark must clear on demotion"
        );
        assert_eq!(
            lane1.resume.prefix_len, 0,
            "failed slot 1 must demote cleanly to a miss without aborting siblings"
        );
        let lane2 = lives.iter().find(|l| l.slot == SLOT_QUEUED).unwrap();
        assert!(lane2.host_return_pending());
        assert_eq!(serving.host_restore_pending_for(SLOT_QUEUED), Some((0, 3)));

        let after = DpEpReady::classify(&lives);
        assert_eq!(after.host_returns, 1);
        assert_eq!(after.dense, 3);

        // Epoch abort / cleanup returns remaining queued ticket cleanly to host candidates.
        serving.host_restore_abort_all();
        assert!(!serving.host_restore_has_pending());
        assert!(serving.host_candidates().any(|(cid, _)| cid == id2));
    }

    #[test]
    fn dp_ep_host_return_promotion_defers_snapshot_capacity_until_sibling_retires_and_fails_closed_when_alone(
    ) {
        use std::io::Read;

        const PAGE: usize = 16;
        const ORIGIN_0: [u8; 32] = [0x44; 32];
        const ORIGIN_1: [u8; 32] = [0x55; 32];
        const ORIGIN_2: [u8; 32] = [0x66; 32];

        // Subtest A: Published host-tier entry in a 2-row ring (`10..=11`) where
        // row 11 holds the freshly published prefix and active `peer` holds row 10.
        // Promotion hits `PrefixNoRow` on the destination slot and must keep the
        // lane deferred in `host_return_published()` state until `peer` retires,
        // then promote cleanly as a full cache hit without killing the stream.
        let mut serving = join_restore_serving(PAGE);
        serving.max_batch = 4;
        serving.snapshot_row_lo = 10;
        serving.slot_lo = 10;
        serving.slot_hi = 11;
        serving.next_slot = 10;
        let pool = ember_core::PagePool::new(64);
        serving.kv_pool = Some(pool.clone());
        let boot = serving.prefix_boot.clone().expect("fixture prefix boot");

        let p0_stored: Vec<u32> = (100..132).collect();
        let p0_prompt: Vec<u32> = (100..148).collect();
        let lease_pub = pool.lease(2).expect("published prefix lease");
        let pages_pub: Vec<i32> = lease_pub.pages().iter().map(|&p| p as i32).collect();
        let mut cached_pub = dp_ep_candidate_meta(&boot, p0_stored.clone(), ORIGIN_0);
        cached_pub.key = boot.key(p0_stored, prefix_render(false, &serving.render));
        cached_pub.slot = 11;
        cached_pub.page_base = pages_pub[0] as i64;
        cached_pub.pages = pages_pub;
        cached_pub.lease = Some(lease_pub);
        // Active `peer` is already reading the shared published prefix at row 11
        // while occupying destination row 10 — the exact shared-prefix burst
        // geometry where row 11 cannot be reused in place and no destination
        // row exists until `peer` retires.
        cached_pub.in_use = true;
        cached_pub.shared_readers = 1;
        serving.cached.push_back(cached_pub);

        let (mut client0, server0) = pair();
        let mut lane0 = pending_lane(0, p0_prompt, 32, ORIGIN_0);
        lane0.sink = LaneSink::new(NetConn::new(server0));
        lane0.resume.snapshot_slot = HOST_RETURN_PUBLISHED_SNAPSHOT_SLOT;
        assert!(lane0.host_return_published());

        let mut peer = test_live(NetConn::new(pair().1));
        peer.slot = 1;
        peer.resume.prefix_slot = 11;
        peer.resume.prefix_len = 32;
        peer.resume.snapshot_slot = 10;
        serving.reserved_snapshots.insert(10);

        let mut lives = vec![lane0, peer];
        let mut first_error = None;
        let transitioned = serving.promote_dp_ep_host_returns(&mut lives, &mut first_error);
        assert_eq!(transitioned, 0, "saturated ring must defer promotion");
        assert!(first_error.is_none());
        assert_eq!(lives.len(), 2);
        assert!(
            lives[0].host_return_published(),
            "published hit must stay in host_return_published() state while waiting for a row"
        );
        assert!(
            serving.cached.iter().any(|e| e.slot == 11),
            "published prefix row 11 must remain resident while lane0 waits"
        );
        client0
            .stream
            .set_nonblocking(true)
            .expect("set_nonblocking client0");
        let mut probe_buf = [0u8; 64];
        assert!(
            matches!(
                client0.stream.read(&mut probe_buf),
                Err(ref err) if err.kind() == std::io::ErrorKind::WouldBlock
            ),
            "deferred host-return stream must not receive any error bytes while waiting"
        );

        // Retire `peer` (freeing row 10): lane0 now promotes cleanly as a hit!
        lives.retain(|l| l.slot != 1);
        serving.reserved_snapshots.remove(&10);
        let transitioned = serving.promote_dp_ep_host_returns(&mut lives, &mut first_error);
        assert_eq!(transitioned, 1);
        assert!(first_error.is_none());
        assert_eq!(lives.len(), 1);
        assert!(!lives[0].host_return_pending());
        assert!(!lives[0].host_return_published());
        assert_eq!(lives[0].resume.prefix_len, 32);
        assert_eq!(lives[0].resume.prefix_slot, 11);
        assert_eq!(lives[0].resume.snapshot_slot, 10);

        // Subtest B: Failed-activation / miss fallback in a 1-row ring (`10..=10`)
        // defers behind an active sibling, promotes one-by-one as rows free, and
        // still fails closed with in-stream `snapshot_capacity` when 0 active
        // non-pending siblings remain.
        let mut serving_b = join_restore_serving(PAGE);
        serving_b.max_batch = 4;
        serving_b.snapshot_row_lo = 10;
        serving_b.slot_lo = 10;
        serving_b.slot_hi = 10;
        serving_b.next_slot = 10;
        let pool_b = ember_core::PagePool::new(64);
        serving_b.kv_pool = Some(pool_b.clone());

        let (mut client1, server1) = pair();
        let mut lane1 = pending_lane(0, (200..232).collect(), 16, ORIGIN_1);
        lane1.sink = LaneSink::new(NetConn::new(server1));
        let (mut client2, server2) = pair();
        let mut lane2 = pending_lane(1, (300..332).collect(), 16, ORIGIN_2);
        lane2.sink = LaneSink::new(NetConn::new(server2));
        let mut peer_b = test_live(NetConn::new(pair().1));
        peer_b.slot = 2;
        peer_b.resume.snapshot_slot = 10;
        serving_b.reserved_snapshots.insert(10);

        let mut lives_b = vec![lane1, lane2, peer_b];
        let mut first_error_b = None;
        let t1 = serving_b.promote_dp_ep_host_returns(&mut lives_b, &mut first_error_b);
        assert_eq!(t1, 0);
        assert!(first_error_b.is_none());
        assert_eq!(lives_b.len(), 3);
        assert!(lives_b[0].host_return_pending());
        assert!(lives_b[1].host_return_pending());

        // Retire `peer_b` (freeing row 10): lane1 promotes onto row 10, while
        // lane2 sees lane1 active and stays deferred without failing!
        lives_b.retain(|l| l.slot != 2);
        serving_b.reserved_snapshots.remove(&10);
        let t2 = serving_b.promote_dp_ep_host_returns(&mut lives_b, &mut first_error_b);
        assert_eq!(t2, 1);
        assert!(first_error_b.is_none());
        assert_eq!(lives_b.len(), 2);
        assert!(!lives_b[0].host_return_pending());
        assert_eq!(lives_b[0].resume.snapshot_slot, 10);
        assert!(lives_b[1].host_return_pending());
        client1
            .stream
            .set_nonblocking(true)
            .expect("set_nonblocking client1");
        assert!(matches!(
            client1.stream.read(&mut probe_buf),
            Err(ref err) if err.kind() == std::io::ErrorKind::WouldBlock
        ));

        // Now drop lane1 and permanently pin row 10 with 0 active non-pending
        // siblings: lane2 must fail closed with `snapshot_capacity` (no deadlock).
        lives_b.remove(0);
        serving_b.reserved_snapshots.remove(&10);
        let boot_b = serving_b.prefix_boot.clone().expect("boot_b");
        let pin_lease = pool_b.lease(2).expect("pin lease");
        let pin_pages: Vec<i32> = pin_lease.pages().iter().map(|&p| p as i32).collect();
        let mut pinned = dp_ep_candidate_meta(&boot_b, (400..432).collect(), [0x77; 32]);
        pinned.slot = 10;
        pinned.page_base = pin_pages[0] as i64;
        pinned.pages = pin_pages;
        pinned.lease = Some(pin_lease);
        pinned.in_use = true;
        pinned.shared_readers = 1;
        serving_b.cached.push_back(pinned);

        let t3 = serving_b.promote_dp_ep_host_returns(&mut lives_b, &mut first_error_b);
        assert_eq!(t3, 0);
        assert!(
            lives_b.is_empty(),
            "solo pending host-return on permanently full ring must fail closed"
        );
        assert!(
            first_error_b
                .as_ref()
                .is_some_and(|e| e.to_string().contains("snapshot")),
            "fail-closed error must record snapshot capacity, got: {first_error_b:?}"
        );
        let mut resp = String::new();
        let _ = client2.stream.read_to_string(&mut resp);
        assert!(
            resp.contains("snapshot_capacity"),
            "fail-closed retirement must deliver snapshot_capacity error, got: {resp}"
        );
    }
}
