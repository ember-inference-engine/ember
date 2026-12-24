//! Per-lane fault isolation and forensic diagnostics for Narrow lockstep
//! speculative decode steps (`run_narrow_spec_step`).
//!
//! Mirrors Wide `spec_wave.rs` (`LaneCommit::Refused`): when one owned lane's
//! completion record refuses commit (e.g. `RoundFault::Device { code: 1 }` /
//! `"device error 1 suppressed the round"`, `RoundFault::Suppressed`, or a
//! grammar-step refusal), only that offending lane fails cleanly with a rich
//! `[  warn  ] NarrowSpec.` diagnostic and a replayable `narrow_round_fault`
//! dogfood capture bundle. All healthy sibling lanes commit and publish
//! normally, and `NarrowStepOutcome { finished: true }` retires the offending
//! lane's mirrors and CP4 sharded-KV pages across all `W` ranks in lockstep
//! instead of world-aborting the 4-GPU server.

use super::{DualModeEpochState, Live, NarrowOwnedRow, Serving};
use crate::dual_mode::runtime::NarrowStepOutcome;

/// Full per-lane execution context captured on a Narrow speculative commit
/// refusal so operators and `dogfood` captures have exact graph/SA/sharded-KV/
/// mask/sampling/record provenance.
pub(super) struct NarrowSpecFaultContext<'a> {
    pub(super) graph: &'a str,
    pub(super) proposal_graph: Option<&'a str>,
    pub(super) cohort_len: usize,
    pub(super) meta: &'a NarrowOwnedRow,
    pub(super) narrow_slot: usize,
    pub(super) before_consumed: usize,
    pub(super) before_generated: usize,
    pub(super) sa_ext_d: Option<usize>,
    pub(super) sa_offers: Option<(usize, usize)>,
    pub(super) bypass_midpoint: bool,
    pub(super) sharded_kv: bool,
    pub(super) record: &'a ember_core::mtp::Record,
    pub(super) pending_word: i64,
}

/// Format a single-line `[  warn  ] NarrowSpec ...` forensic log entry for a
/// per-lane Narrow speculative commit refusal, extending
/// [`crate::serve::transfer::format_narrow_spec_fault`] with Narrow slot,
/// lane id, SA extension depth, record token count, failure bundle path, and
/// `action=isolate_lane`.
pub(super) fn format_narrow_spec_fault_log_line(
    rank: usize,
    lane: &Live,
    ctx: &NarrowSpecFaultContext<'_>,
    bundle: Option<&str>,
    err: &anyhow::Error,
) -> String {
    let base = crate::serve::transfer::format_narrow_spec_fault(
        &crate::serve::transfer::NarrowSpecFaultDiag {
            rank,
            request_id: lane.public_id(),
            graph: ctx.graph,
            proposal: ctx.proposal_graph,
            slot: ctx.meta.slot,
            generation: ctx.meta.generation,
            cp4: ctx.sharded_kv,
            cohort_len: ctx.cohort_len,
            width: ctx.meta.width,
            consumed: ctx.before_consumed,
            generated: ctx.before_generated,
            pending: ctx.pending_word,
            mask_active: lane
                .packed_mask()
                .is_some_and(crate::serve::mtp::packed_mask::MaskLane::is_active),
            grammar: lane.grammar.is_some(),
            bypass_midpoint: ctx.bypass_midpoint,
            sa_active: ctx.sa_ext_d.is_some(),
            sa_offers: ctx.sa_offers,
            sampling: &lane.sampling,
            record: ctx.record,
            fault: err,
        },
    );
    let bundle_tag = bundle.unwrap_or("none");
    format!(
        "[  warn  ] {base} [narrow_slot={} lane_id={} sa_ext_d={:?} rec_tokens={} \
         bundle={bundle_tag} action=isolate_lane]",
        ctx.narrow_slot,
        ctx.meta.lane_id,
        ctx.sa_ext_d,
        ctx.record.tokens.len(),
    )
}

impl Serving {
    /// Isolate a single-lane Narrow speculative commit refusal (`RoundFault`
    /// or grammar-step refusal) to `lane`, matching Wide's
    /// `LaneCommit::Refused` blast radius so sibling lanes keep serving and
    /// peer ranks drop only the offending mirror in lockstep.
    ///
    /// Takes ownership of the caller's `sidecar` (taken before `commit_*`),
    /// reattaches it while settling any previously-committed owed publication
    /// (required by `publish_mtp_round` for deferred `chat_group` and
    /// `continuous_usage_stats` + non-default `eos` lanes), and drops it once
    /// the lane is marked failed so a later request on the same slot never
    /// replays stale sidecar state.
    pub(super) fn isolate_narrow_spec_lane_fault(
        &mut self,
        epoch: &mut DualModeEpochState,
        lane: &mut Live,
        sidecar: crate::mtp_serve::ServingLane,
        ctx: &NarrowSpecFaultContext<'_>,
        err: anyhow::Error,
    ) -> NarrowStepOutcome {
        lane.mtp = Some(sidecar);
        if lane.sink.owes_publication() {
            if let Err(pub_err) = self.settle_owed_publication(lane) {
                serve_err!(
                    "[  warn  ] NarrowSpec. rank={} req={} slot={} owed publication settle \
                     failed while isolating round fault: {pub_err:#}",
                    self.rank,
                    lane.public_id(),
                    ctx.meta.slot,
                );
            }
        }
        let bundle = self.capture_native_failure_with_provenance(
            &lane.req,
            &lane.out,
            &lane.chunk.model,
            u64::from(lane.budget),
            "narrow_round_fault",
            lane.public_id(),
            lane.session.as_deref(),
            "error",
            lane.native.as_ref().and_then(|n| n.provenance.as_deref()),
        );
        if lane.failure_bundle.is_none() {
            lane.failure_bundle = bundle.clone();
        }
        serve_err!(
            "{}",
            format_narrow_spec_fault_log_line(self.rank, lane, ctx, bundle.as_deref(), &err)
        );
        self.wave_resident.invalidate();
        epoch.narrow_mask_cache.remove(&ctx.meta.lane_id);
        if lane.failure.is_none() {
            lane.failure = Some(err);
        }
        lane.stopped = true;
        lane.done = true;
        // Drop the sidecar so a later request reusing this physical slot
        // builds fresh state from its own admission and never replays this one.
        lane.mtp = None;
        NarrowStepOutcome {
            lane_id: ctx.meta.lane_id,
            accepted_tokens: 0,
            new_pending_token: None,
            finished: true,
            newly_completed_blocks: Vec::new(),
            spec_offered: 0,
            spec_accepted: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::dual_mode::live::{DualModeOutcomeBatch, NarrowGraphMenu};
    use crate::dual_mode::runtime::DualModeWorldState;
    use crate::dual_mode::{DualModePolicy, ExecutionMode};
    use crate::serve::dp_ep_wave::dual_mode_step::{dual_mode_lane_id, LiveMirror};
    use crate::serve::mtp::packed_mask::MaskLane;
    use crate::serve::native::NativeStream;
    use ember_core::mtp::{Record, RoundFault};

    fn make_test_mtp_sidecar(generation: i64, consumed: usize) -> crate::mtp_serve::ServingLane {
        crate::mtp_serve::ServingLane {
            lane: ember_core::mtp::Lane::from_planning_state(
                generation,
                consumed,
                consumed,
                0,
                0,
                Some(42),
                None,
                false,
                Vec::new(),
                Some(3),
            ),
            limits: ember_core::mtp::Limits {
                max_new_tokens: 32,
                context_tokens: 4096,
                eos_ids: vec![1],
                eos: ember_core::mtp::EosPolicy::new(false, 0),
                lag_tokens: Some(0),
                vocab: 129_280,
            },
            host_stop: false,
            host_stopped: false,
            skipped: 0,
            force_width_one: false,
            ledger_committed: false,
            acceptance: Default::default(),
            forecast: Default::default(),
            survival: Default::default(),
        }
    }

    fn make_test_live(
        serving: &Serving,
        slot: i64,
        lane_uid: u64,
        prompt: Vec<u32>,
    ) -> (Live, std::net::TcpStream) {
        let (conn, client) = crate::serve::tests::deferred_pair();
        let mut live = crate::serve::tests::test_live(conn);
        live.slot = slot;
        live.state_slot = serving.live_state_slot(slot);
        live.lane_uid = lane_uid;
        live.ids = Arc::new(prompt);
        live.budget = 256;
        live.resume.generation = 1;
        live.req = Arc::new(serde_json::json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}],
        }));
        (live, client)
    }

    fn make_dsml_parser_config() -> Arc<ember_core::tool_parser::ParserConfig> {
        let mut cfg = ember_core::tool_parser::ParserConfig::new(
            ember_core::tool_parser::NativeToolFormat::Dsml {
                tag_separator: "｜".to_string(),
            },
        );
        cfg.declared_tools = Some(vec!["read_file".to_string()]);
        Arc::new(cfg)
    }

    fn make_dsml_native_stream() -> NativeStream {
        NativeStream::for_admission(
            make_dsml_parser_config(),
            "call_test",
            false,
            true,
            &[1],
            &[],
        )
    }

    #[test]
    fn isolate_narrow_spec_lane_fault_fails_only_offending_lane_captures_bundle_and_drops_peer_mirror(
    ) {
        let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).unwrap();
        let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
            4, 32,
        )));
        let mut owner = crate::serve::sim4::sim::sim_serving(
            &crate::serve::sim4::sim::SimConfig {
                page_tokens: 128,
                ..Default::default()
            },
            0,
            &world,
        );
        let mut peer = crate::serve::sim4::sim::sim_serving(
            &crate::serve::sim4::sim::SimConfig {
                page_tokens: 128,
                ..Default::default()
            },
            1,
            &world,
        );

        let cap_root = std::env::temp_dir().join(format!(
            "ember-narrow-fault-cap-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let cap_dir = cap_root.join("capture");
        let log_path = cap_root.join("request-log.jsonl");
        let capture = Arc::new(
            crate::dogfood::RequestCapture::failures_only(&cap_dir)
                .expect("failures_only capture dir"),
        );
        owner.capture = Some(capture);
        owner.metrics.request_log = Some(Arc::new(
            crate::dogfood::RequestLog::for_test(
                &log_path,
                crate::dogfood::REQUEST_LOG_ROTATE_BYTES,
                "test-narrow-fault",
            )
            .expect("open request log"),
        ));

        let mut owner_epoch = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());
        let mut peer_epoch = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());

        let (conn, mut bad_client) = crate::serve::tests::pair();
        let mut bad_lane = crate::serve::tests::test_live(conn);
        bad_lane.slot = 0;
        bad_lane.state_slot = owner.live_state_slot(0);
        bad_lane.lane_uid = 100;
        bad_lane.ids = Arc::new(vec![7; 256]);
        bad_lane.budget = 256;
        bad_lane.resume.generation = 1;
        bad_lane.req = Arc::new(serde_json::json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}],
        }));
        let (good_lane, _c1) = make_test_live(&owner, 1, 101, vec![8; 256]);
        bad_lane.mtp = Some(make_test_mtp_sidecar(5, 300));
        bad_lane.out = vec![10, 11, 12];
        bad_lane.streaming = true;
        bad_lane.session = Some("dsh-narrow-fault/r0".to_string());
        assert!(crate::serve::ensure_lane_stream(&mut bad_lane).expect("start SSE stream"));
        bad_lane.sink.owe_publication();
        let bad_lid = dual_mode_lane_id(0, bad_lane.lane_uid);
        let good_lid = dual_mode_lane_id(0, good_lane.lane_uid);

        owner_epoch.narrow_slots_by_lane.insert(bad_lid, 0);
        owner_epoch.narrow_slots_by_lane.insert(good_lid, 1);
        owner_epoch.enrolled_lanes.insert(bad_lid);
        owner_epoch.enrolled_lanes.insert(good_lid);
        owner_epoch
            .narrow_mask_cache
            .insert(bad_lid, (0, 5, 3, None));
        owner_epoch
            .narrow_mask_cache
            .insert(good_lid, (1, 1, 0, None));

        // Peer rank 1 holds mirrors for both lanes.
        for (lid, ns) in [(bad_lid, 0usize), (good_lid, 1usize)] {
            peer_epoch.narrow_slots_by_lane.insert(lid, ns);
            peer_epoch.enrolled_lanes.insert(lid);
            peer_epoch.mirrored_lanes.insert(lid);
            peer_epoch.mirrors.insert(
                lid,
                LiveMirror {
                    state_slot: ns as i64,
                    generation: 5,
                    ids: Arc::new(vec![7; 256]),
                    sampling: ember_core::stage::Sampling::default(),
                    budget: 256,
                    eos_count: 1,
                    consumed_tokens: 300,
                    pending_token: 42,
                    pages: vec![10, 11],
                    page_leases: Vec::new(),
                    pinned_blocks: Vec::new(),
                    prompt_blocks: Arc::from([]),
                    block_digests: Vec::new(),
                    grammar_mask: None,
                },
            );
        }

        let meta = NarrowOwnedRow {
            sub_row: 0,
            live_idx: 0,
            lane_id: bad_lid,
            slot: 0,
            width: 16,
            generation: 5,
            last_sequence: Some(17),
        };
        let mut record = Record::with_token_capacity(0);
        record.generation = 5;
        record.sequence = 18;
        record.consumed = 300;
        record.generated = 3;
        record.status = 3;
        record.error = 1;
        record.width = 16;

        let fault_ctx = NarrowSpecFaultContext {
            graph: "cp4_packed-verify1x16-drafts5-tokens16",
            proposal_graph: Some("narrow-packed-proposal1x6-drafts5"),
            cohort_len: 2,
            meta: &meta,
            narrow_slot: 0,
            before_consumed: 300,
            before_generated: 3,
            sa_ext_d: Some(10),
            sa_offers: Some((5, 6)),
            bypass_midpoint: false,
            sharded_kv: true,
            record: &record,
            pending_word: 42,
        };

        let log_line = format_narrow_spec_fault_log_line(
            0,
            &bad_lane,
            &fault_ctx,
            Some("failure-000001.json.gz"),
            &anyhow::Error::from(RoundFault::Device { code: 1 }),
        );
        assert!(
            log_line.contains("[  warn  ] NarrowSpec cp4_packed-verify1x16-drafts5-tokens16 fault")
        );
        assert!(log_line.contains("cp4=true"));
        assert!(log_line.contains("sa_active=true sa_offers=Some((5, 6))"));
        assert!(log_line.contains("sa_ext_d=Some(10)"));
        assert!(log_line.contains("rec_status=3 rec_err=1"));
        assert!(log_line.contains("rec_tokens=0 bundle=failure-000001.json.gz action=isolate_lane"));
        assert!(log_line.contains("device error 1 suppressed the round"));

        let epoch_before = owner.wave_resident.epoch();
        // Exercise the exact `narrow_split.rs` call order: take `lane.mtp`
        // before `commit_*`, then hand `sidecar` into `isolate_narrow_spec_lane_fault`
        // with `continuous_usage_stats` + non-default `eos` and an owed publication
        // so `publish_mtp_round`'s `live.mtp.is_some()` invariant is enforced.
        bad_lane.streaming = true;
        bad_lane.continuous_usage_stats = true;
        bad_lane.eos = ember_core::mtp::EosPolicy::new(true, 0);
        let taken_sidecar = bad_lane
            .mtp
            .take()
            .expect("sidecar present before commit_res");
        assert!(bad_lane.mtp.is_none());
        let outcome = owner.isolate_narrow_spec_lane_fault(
            &mut owner_epoch,
            &mut bad_lane,
            taken_sidecar,
            &fault_ctx,
            anyhow::Error::from(RoundFault::Device { code: 1 }),
        );

        assert_eq!(outcome.lane_id, bad_lid);
        assert!(outcome.finished);
        assert_eq!(outcome.accepted_tokens, 0);
        assert_eq!(outcome.spec_offered, 0);
        assert_eq!(outcome.spec_accepted, 0);
        assert!(outcome.new_pending_token.is_none());
        assert!(bad_lane.done);
        assert!(bad_lane.stopped);
        assert!(bad_lane.mtp.is_none());
        assert!(!bad_lane.sink.owes_publication());
        assert!(bad_lane
            .failure
            .as_ref()
            .is_some_and(|e| e.to_string().contains("device error 1")));
        assert!(!good_lane.done);
        assert!(good_lane.failure.is_none());
        assert_ne!(owner.wave_resident.epoch(), epoch_before);
        assert!(!owner_epoch.narrow_mask_cache.contains_key(&bad_lid));
        assert!(owner_epoch.narrow_mask_cache.contains_key(&good_lid));

        // Verify a replayable failure bundle was captured and wired onto
        // `bad_lane.failure_bundle` so `answer_failed_lane` persists it into
        // `request-log.jsonl` without duplicating a second bundle.
        assert_eq!(
            bad_lane.failure_bundle.as_deref(),
            Some("failure-000001.json.gz"),
            "isolate_narrow_spec_lane_fault must store the captured bundle on lane.failure_bundle"
        );
        let bundle_path = cap_dir.join("failure-000001.json.gz");
        assert!(
            bundle_path.exists(),
            "narrow_round_fault capture bundle must be written"
        );
        let err = bad_lane
            .failure
            .take()
            .expect("isolated fault recorded on lane");
        owner.answer_failed_lane(&mut bad_lane, &err);
        drop(bad_lane);
        let mut wire = Vec::new();
        let _ = std::io::Read::read_to_end(&mut bad_client, &mut wire);
        let wire_text = String::from_utf8_lossy(&wire);
        assert!(
            wire_text.contains("error"),
            "terminal SSE error frame must be emitted: {wire_text}"
        );
        assert!(
            !cap_dir.join("failure-000002.json.gz").exists(),
            "answer_failed_lane must not duplicate the narrow_round_fault bundle"
        );
        let log_body = std::fs::read_to_string(&log_path).expect("read request-log.jsonl");
        let row: serde_json::Value =
            serde_json::from_str(log_body.trim()).expect("valid JSONL row");
        assert_eq!(
            row["failure_bundle"].as_str(),
            Some("failure-000001.json.gz"),
            "request-log.jsonl must preserve narrow_round_fault failure_bundle: {log_body}"
        );
        let _ = std::fs::remove_dir_all(&cap_root);

        // Verify peer rank drops ONLY the offending mirror and keeps healthy sibling.
        peer.apply_mirror_outcomes(
            &mut peer_epoch,
            &DualModeOutcomeBatch {
                outcomes: vec![outcome],
                grammar_masks: Vec::new(),
                max_submission: 18,
            },
        );
        assert!(!peer_epoch.mirrors.contains_key(&bad_lid));
        assert!(!peer_epoch.narrow_slots_by_lane.contains_key(&bad_lid));
        assert!(!peer_epoch.enrolled_lanes.contains(&bad_lid));
        assert!(peer_epoch.mirrors.contains_key(&good_lid));
        assert!(peer_epoch.narrow_slots_by_lane.contains_key(&good_lid));
        assert!(peer_epoch.enrolled_lanes.contains(&good_lid));
    }

    #[test]
    fn build_dual_mode_report_preserves_narrow_dsml_mask_under_sharded_hold() {
        let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).unwrap();
        let policy = DualModePolicy::for_narrow_lanes(4, 32);
        let dm = Arc::new(DualModeWorldState::new(policy));
        dm.reset_to_narrow_on_idle();
        assert_eq!(dm.active_mode(), ExecutionMode::Narrow);

        let serving = crate::serve::sim4::sim::sim_serving(
            &crate::serve::sim4::sim::SimConfig {
                page_tokens: 128,
                ..Default::default()
            },
            0,
            &world,
        );
        let mut menu = NarrowGraphMenu::default();
        menu.split_pairs
            .push(crate::dual_mode::live::NarrowSplitMenuEntry {
                batch: 1,
                proposal_width: 6,
                proposal_graph: "narrow-packed-proposal1x6-drafts5".to_string(),
                verify_graph: "narrow-packed-verify1x6-drafts5-tokens6".to_string(),
                width: 6,
                drafts: 5,
                packed: 6,
            });
        let mut epoch = DualModeEpochState::new(Arc::clone(&dm), menu);

        // Lane A: enrolled Narrow spec-ready DSML lane with a cached MaskLane snapshot.
        let (mut lane_a, _ca) = make_test_live(&serving, 0, 200, vec![1; 256]);
        lane_a.mtp = Some(make_test_mtp_sidecar(1, 256));
        let cfg = make_dsml_parser_config();
        let cached_mask: Arc<MaskLane> =
            Arc::from(MaskLane::new(&cfg, false, &[1], &[]).expect("DSML config builds MaskLane"));
        lane_a.native = Some(make_dsml_native_stream());
        let lid_a = dual_mode_lane_id(0, lane_a.lane_uid);
        epoch.enrolled_lanes.insert(lid_a);
        epoch.mirrored_lanes.insert(lid_a);
        epoch.narrow_slots_by_lane.insert(lid_a, 0);
        epoch
            .narrow_mask_cache
            .insert(lid_a, (0, 1, 0, Some(Arc::clone(&cached_mask))));

        // Lane B: un-enrolled Wide-only image lane on the same rank -> sets `mask_requires_wide = true`.
        let (mut lane_b, _cb) = make_test_live(&serving, 1, 201, vec![2; 64]);
        lane_b.had_images = true;

        // 1. Without active sharded-KV hold: `mask_requires_wide == true` elides mask (immediate widen).
        let mut lives = vec![lane_a, lane_b];
        let rep_no_hold = serving
            .build_dual_mode_report(&mut epoch, &mut lives, 0, true, false, Vec::new())
            .expect("report without sharded hold");
        assert!(rep_no_hold.mask_requires_wide);
        let a_no_hold = rep_no_hold
            .lanes
            .iter()
            .find(|l| l.lane_id == lid_a)
            .expect("lane A reported");
        assert!(
            a_no_hold.mask.is_none(),
            "without sharded hold, immediate widen still elides mask snapshot"
        );

        // 2. With an active CP4 sharded-KV lane on the fleet (`hold_sharded_widen` possible):
        //    `mask_requires_wide` is still reported, AND enrolled lane A MUST retain its DSML mask!
        epoch.sharded_kv_lanes.insert(
            lid_a,
            crate::serve::dp_ep_wave::dual_mode_step::dcp_sharded::ShardedKvLaneState {
                owner_rank: 0,
                group_size: 4,
                logical_pages: 4,
                saved_owner_shared_prefix: Vec::new(),
            },
        );
        let rep_hold = serving
            .build_dual_mode_report(&mut epoch, &mut lives, 0, true, false, Vec::new())
            .expect("report under sharded hold");
        assert!(rep_hold.mask_requires_wide);
        let a_hold = rep_hold
            .lanes
            .iter()
            .find(|l| l.lane_id == lid_a)
            .expect("lane A reported under sharded hold");
        assert!(
            a_hold.mask.is_some(),
            "active CP4 sharded-KV hold MUST preserve DSML tool mask on enrolled Narrow spec lanes"
        );
    }

    #[test]
    fn isolated_fault_skipped_by_split_depth_and_evicted_by_sa_commit() {
        let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).unwrap();
        let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
            4, 32,
        )));
        let mut serving = crate::serve::sim4::sim::sim_serving(
            &crate::serve::sim4::sim::SimConfig {
                page_tokens: 128,
                ..Default::default()
            },
            0,
            &world,
        );
        serving.wave_ahead.set_test_confidence_row(&[0.9, 0.8, 0.7]);
        let mut epoch = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());

        let (mut bad_lane, _c0) = make_test_live(&serving, 0, 300, vec![5; 128]);
        bad_lane.failure = Some(anyhow::Error::from(RoundFault::Device { code: 1 }));
        bad_lane.stopped = true;
        bad_lane.done = true;
        bad_lane.mtp = None;
        let bad_lid = dual_mode_lane_id(0, bad_lane.lane_uid);

        let cohort = [crate::dual_mode::live::NarrowCohortSlot {
            lane_id: bad_lid,
            owner_rank: 0,
            narrow_slot: 0,
            desired_tokens: 4,
            width_one: false,
            mask: None,
        }];
        let stage_meta = [super::super::NarrowStageMeta {
            narrow_slot: 0,
            generation: 1,
            desired_tokens: 4,
        }];
        let telemetry = super::super::NarrowSplitTelemetry {
            batch: 1,
            packed: 4,
            draft_us: 100,
            mid_us: 10,
            verify_us: 200,
            stage_us: 15,
            steady: true,
            chained: false,
            have_confidence: true,
            proposal_name: "narrow-packed-proposal1x6-drafts5".to_string(),
            verify_name: "narrow-packed-verify1x6-drafts5-tokens4".to_string(),
            reason: crate::mtp_serve::split_depth::SplitVerifyReason::Dinkelbach,
        };
        let fault_outcome = NarrowStepOutcome {
            lane_id: bad_lid,
            accepted_tokens: 0,
            new_pending_token: None,
            finished: true,
            newly_completed_blocks: Vec::new(),
            spec_offered: 0,
            spec_accepted: 0,
        };

        // Split-depth controller must not panic or distort acceptance on a
        // fault-isolated zero-offer finished lane.
        serving.observe_narrow_split_commit(
            &epoch,
            &telemetry,
            &cohort,
            &stage_meta,
            std::slice::from_ref(&fault_outcome),
            20,
            None,
        );

        // SA commit observer must treat the failed lane as uncommitted and
        // finished_or_refused without panicking when sidecar is None.
        let owned_meta = [NarrowOwnedRow {
            sub_row: 0,
            live_idx: 0,
            lane_id: bad_lid,
            slot: 0,
            width: 6,
            generation: 1,
            last_sequence: Some(1),
        }];
        let lives = [bad_lane];
        serving.observe_narrow_sa_commit(&owned_meta, std::slice::from_ref(&fault_outcome), &lives);
        // Clean up unused mut warning check on epoch.
        epoch.narrow_mask_cache.clear();
    }
}
