//! #998 FLEET FAULT — wide partition: a boundary whose live set names a lane
//! that already finished must still plan, at every width and transition.
//!
//! The official gb202 package `a60e3d8728bf` ships the hf555 ladder (packed
//! batches 1, 2, 4, 6, 8, 12, 16, 24, 32), so a mask-limit boot carries a wide
//! decision for every cohort of 1..=32 lanes. A continuous boundary adopts a
//! joiner whose prefill already produced its last token (`max_tokens` 1, or a
//! first token that stops) straight into the live set; it is answered only
//! after the plan. No leader decision can cover a finished lane, so a steady
//! masked boundary failed `WideState { rank: 0 }` and the world aborted
//! (`launch plan step 188: wide partition disagrees with rank 0's live rows`).
//!
//! The sweep runs four ranks through the real report path for 1..=32 decoding
//! lanes and every grow/shrink-by-one transition the boundary can see: a
//! fresh joiner, an adopted joiner that finished on its length or on a stop,
//! in a fresh or a reused slot, a cancellation one rank or every rank
//! observed, a lane one rank lost, and a finished joiner beside a
//! cancellation. Each boundary must plan, and so must the fallback board the
//! boundary asks for once the post-plan sweep removed its retired and
//! finished lanes.
use super::protocol::status_line;
use super::*;
use crate::mtp_serve::{RoundKind, SpecSampler, VerificationPolicy};

const RANKS: usize = 4;

/// The hf555 packed rungs (`batch`, prompt-token rungs) the package declares
/// beside one `speculative{batch}x1` graph per batch.
const HF555_RUNGS: [(usize, &[usize]); 9] = [
    (1, &[2, 3, 4, 6, 8]),
    (2, &[3, 4, 5, 7, 11, 16]),
    (4, &[5, 6, 8, 10, 13, 20, 25, 32]),
    (6, &[7, 11, 14, 18, 23, 29, 37, 48]),
    (8, &[9, 12, 15, 19, 24, 31, 39, 50, 64]),
    (12, &[13, 17, 21, 27, 35, 45, 58, 75, 96]),
    (16, &[17, 22, 28, 36, 47, 61, 78, 100, 128]),
    (24, &[25, 38, 57, 85, 128]),
    (32, &[33, 46, 65, 91, 128]),
];

const EOS: u32 = 248044;

fn hf555_names() -> Vec<String> {
    HF555_RUNGS
        .iter()
        .flat_map(|&(batch, rungs)| {
            std::iter::once(format!("speculative{batch}x1")).chain(
                rungs
                    .iter()
                    .map(move |p| format!("packed-speculative{batch}x8-drafts7-tokens{p}")),
            )
        })
        .collect()
}

/// One rank of an hf555 boot. With the vocabulary-parallel verifier the boot
/// masks every cohort the ladder covers (32); without it, the default cohort
/// mask limit (4), the range main exposed before the wide ladder.
fn hf555_rank(rank: usize, vocabulary_parallel: bool, mask_limit: usize) -> Serving {
    let names = hf555_names();
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let catalog =
        crate::mtp_serve::packed_device_catalog(&refs).with_sampler(if vocabulary_parallel {
            SpecSampler::VocabularyUnfiltered
        } else {
            SpecSampler::GatheredLogits
        });
    let policy = VerificationPolicy {
        draft_tokens: 7,
        adaptive: true,
        max_verification_tokens: 128,
        alpha: 0.6,
    };
    let (costs, reason) = crate::mtp_serve::seeded_dense_fallback(&policy, Some(&catalog));
    assert_eq!(costs.cohort_mask_limit, mask_limit, "{reason}");
    let mut serving = replay_serving(false, &[], false);
    serving.world = true;
    serving.rank = rank;
    serving.mtp = true;
    serving.mtp_policy = policy;
    serving.mtp_catalog = Some(catalog);
    serving.mtp_costs = costs;
    // The package declares no dense decode graph.
    serving.dense_decode = false;
    serving.decode_wave = DecodeWave::Batched;
    serving
}

/// Seed the leader's round-cost tables so the planner prices from measured
/// rounds instead of the cold seed.
fn measure_all(serving: &mut Serving, packed_us: u64, x1_us: u64) {
    let catalog = serving.mtp_catalog.clone().expect("an MTP boot");
    let mut costs = crate::mtp_serve::RoundCosts::new().with_ttl(Duration::MAX);
    for named in catalog.graphs() {
        let micros = if named.graph.width == 1 {
            x1_us
        } else {
            packed_us
        };
        for _ in 0..crate::mtp_serve::ROUND_COST_MIN_SAMPLES {
            costs.observe(&named.name, micros, named.graph.batch, RoundKind::Steady);
        }
    }
    serving.mtp_round_costs = costs.clone();
    serving.measured_round_costs = costs;
}

/// How a lane stands at the boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lane {
    /// Decoding, with budget left.
    Decoding,
    /// Adopted at this boundary after a one-token budget (`max_tokens` 1).
    FinishedLength,
    /// Adopted at this boundary after a first token that stops.
    FinishedStop,
}

/// A speculative lane in `slot`, admitted the way the MTP adoption path does
/// it: the sidecar comes from the admission record and `done` is exactly the
/// lane's end (`Serving::install_mtp_lane`).
fn live(socket: &TcpStream, slot: i64, kind: Lane) -> Live {
    let (first, budget) = match kind {
        Lane::Decoding => (41, 64),
        Lane::FinishedLength => (41, 1),
        Lane::FinishedStop => (EOS, 64),
    };
    let (host, _device) = mtp_seam_lane(100 + slot, 16, first, budget, 512);
    let mut live = test_live(NetConn::new(socket.try_clone().expect("lane descriptor")));
    live.sink.set_slot(slot);
    live.slot = slot;
    live.resume.generation = 100 + slot;
    live.ids = vec![1; 16].into();
    live.budget = budget as u32;
    live.out = host.lane.text.clone();
    live.pending = host.lane.pending.map(i64::from).unwrap_or(-1);
    live.generated = host.lane.generated;
    live.stopped = matches!(host.lane.end, Some(ember_core::mtp::End::Stop));
    live.done = host.lane.end.is_some();
    assert_eq!(live.done, kind != Lane::Decoding, "{kind:?}");
    live.mtp = Some(host);
    live.state_arm = StateArm::Speculative;
    live
}

/// One grow/shrink-by-one transition of a cohort of `n` decoding lanes.
#[derive(Clone, Copy, Debug)]
enum Transition {
    Steady,
    /// A joiner is still prefilling behind the cohort.
    Join,
    /// A joiner that finished at prefill was adopted into the live set;
    /// `reused` puts it in slot 0, below the cohort, instead of after it.
    Finished {
        kind: Lane,
        reused: bool,
    },
    /// A client cancelled lane 0; `rank` alone saw it, or every rank did.
    Cancel {
        rank: Option<usize>,
    },
    /// `rank` lost lane 0 locally.
    Lost {
        rank: usize,
    },
    /// A finished joiner arrives as lane 0 is cancelled.
    FinishedAndCancel,
}

const TRANSITIONS: [Transition; 11] = [
    Transition::Steady,
    Transition::Join,
    Transition::Finished {
        kind: Lane::FinishedLength,
        reused: false,
    },
    Transition::Finished {
        kind: Lane::FinishedStop,
        reused: false,
    },
    Transition::Finished {
        kind: Lane::FinishedLength,
        reused: true,
    },
    Transition::Finished {
        kind: Lane::FinishedStop,
        reused: true,
    },
    Transition::Cancel { rank: None },
    Transition::Cancel { rank: Some(0) },
    Transition::Cancel { rank: Some(2) },
    Transition::Lost { rank: 3 },
    Transition::FinishedAndCancel,
];

/// One rank's `(lives, joining)` at the boundary. The cohort decodes in
/// slots 1..=n; slot 0 is free for a reused-slot joiner.
fn boundary(
    socket: &TcpStream,
    rank: usize,
    n: usize,
    transition: Transition,
) -> (Vec<Live>, Vec<Live>) {
    let live = |slot, kind| live(socket, slot, kind);
    let mut lives: Vec<Live> = (1..=n as i64).map(|s| live(s, Lane::Decoding)).collect();
    let mut joining = Vec::new();
    let fresh = n as i64 + 1;
    match transition {
        Transition::Steady => {}
        Transition::Join => joining.push(live(fresh, Lane::Decoding)),
        Transition::Finished { kind, reused } => {
            lives.push(live(if reused { 0 } else { fresh }, kind));
        }
        Transition::Cancel { rank: seen } => {
            if seen.is_none_or(|seen| seen == rank) {
                lives[0].gone = true;
            }
        }
        Transition::Lost { rank: lost } => {
            if lost == rank {
                lives[0].failure = Some(anyhow::anyhow!("rank-local lane failure"));
            }
        }
        Transition::FinishedAndCancel => {
            lives.push(live(fresh, Lane::FinishedLength));
            lives[0].gone = true;
        }
    }
    (lives, joining)
}

/// The decode set the fallback board prices: the boundary's lanes after the
/// plan retired its lanes and `sweep_done_lanes` answered the finished ones,
/// plus a joiner whose ladder landed.
fn after_sweep(
    lives: Vec<Live>,
    joining: Vec<Live>,
    plan: &crate::launch_plan::StepPlan,
) -> Vec<Live> {
    lives
        .into_iter()
        .chain(joining)
        .filter(|lane| !lane.done && !plan.retire.contains_key(&lane.slot))
        .collect()
}

/// Plan every transition at every width on a four-rank boot; return each
/// case the world cannot plan.
fn sweep(vocabulary_parallel: bool, mask_limit: usize) -> Vec<String> {
    let mut failures = Vec::new();
    // Planning consumes lane state, not transport. All lane descriptors can
    // refer to a single connection; a new TCP handshake per row exhausted
    // the host's loopback resources while exercising the very same plans.
    let (server, _client) = pair();
    for timing in ["cold", "packed-fast", "x1-fast"] {
        let mut ranks: Vec<Serving> = (0..RANKS)
            .map(|rank| hf555_rank(rank, vocabulary_parallel, mask_limit))
            .collect();
        match timing {
            "packed-fast" => measure_all(&mut ranks[0], 1_000, 100_000),
            "x1-fast" => measure_all(&mut ranks[0], 100_000, 1_000),
            _ => {}
        }
        for n in 1..=32usize {
            for transition in TRANSITIONS {
                let case = format!("{timing} n={n} {transition:?}");
                let mut boards = Vec::with_capacity(RANKS);
                let mut reports = Vec::with_capacity(RANKS);
                for (rank, serving) in ranks.iter_mut().enumerate() {
                    let (lives, joining) = boundary(&server.stream, rank, n, transition);
                    reports.push(serving.plan_report(
                        &lives,
                        &joining,
                        1,
                        false,
                        &Default::default(),
                    ));
                    boards.push((lives, joining));
                }
                let plan = crate::launch_plan::plan_step(&reports);
                if let Some(failure) = plan.failure.as_ref() {
                    failures.push(format!("{case}: boundary: {failure}"));
                    continue;
                }
                if !plan.fallback_round {
                    continue;
                }
                let mut reports = Vec::with_capacity(RANKS);
                for (serving, (lives, joining)) in ranks.iter_mut().zip(boards) {
                    let survivors = after_sweep(lives, joining, &plan);
                    let mut report =
                        serving.plan_report(&survivors, &[], 1, false, &Default::default());
                    report.fallback_round = true;
                    reports.push(report);
                }
                let fallback = crate::launch_plan::plan_step(&reports);
                if let Some(failure) = fallback.failure.as_ref() {
                    failures.push(format!("{case}: fallback board: {failure}"));
                } else if fallback.fallback_round {
                    failures.push(format!("{case}: the fallback board asked for another"));
                }
            }
        }
    }
    failures
}

/// The property on the wide-ladder boot: every width 1..=32 is masked, and
/// every transition plans on all four ranks.
#[test]
fn every_width_and_transition_plans_on_the_wide_ladder_boot() {
    let failures = sweep(true, 32);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The same property on a boot without the vocabulary-parallel verifier,
/// the default mask limit of 4: the defect was on main before the wide
/// ladder widened its range.
#[test]
fn every_width_and_transition_plans_on_the_default_mask_boot() {
    let failures = sweep(false, crate::mtp_cohort::DEFAULT_COHORT_MASK_LIMIT);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A plan refusal ends its wave, not the world: every rank failed the same
/// step from the same shared plan before any launch. The lanes get a typed
/// retryable 503 (the body names no rank's view, only the plan's), and a
/// report-mode disagreement, a desync, still aborts.
#[test]
fn a_plan_refusal_fails_its_wave_with_a_retryable_503_and_a_mode_desync_aborts() {
    use crate::launch_plan::StepFailure;
    let refused = |failure: StepFailure| {
        anyhow::Error::new(failure)
            .context("launch plan step 188")
            .context("wave 80 failed")
    };
    let wide = refused(StepFailure::WideState { rank: 0 });
    assert!(!crate::serve::wave_error_aborts_world(&wide));
    let failure = BatchFailure::Wave(wide);
    assert!(!crate::serve::wave_failure_aborts_world(&failure));
    let record = crate::serve::wave_failure_record(&failure).expect("a recorded wave failure");
    assert!(record.contains("wide partition disagrees"), "{record}");
    let BatchFailure::Wave(wide) = failure else {
        unreachable!()
    };
    let (status, body) = error_response(&wide, false);
    assert_eq!(status, "503 Service Unavailable");
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&body).expect("a JSON body")["error"]["code"],
        "plan_step_refused"
    );
    assert_eq!(
        error_response(&wide, false),
        error_response(&refused(StepFailure::WideState { rank: 2 }), false),
        "the body must not depend on the reporting rank"
    );
    let (mut server, client) = pair();
    assert!(server.fail_for(WireProtocol::Chat, &wide, false));
    drop(server);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 503"), "{reply}");
    assert!(reply.contains("Retry-After: 1"), "{reply}");

    let mode = BatchFailure::Wave(refused(StepFailure::ReportMode { rank: 1 }));
    assert!(crate::serve::wave_failure_aborts_world(&mode));
    assert!(crate::serve::wave_failure_record(&mode).is_none());
}
