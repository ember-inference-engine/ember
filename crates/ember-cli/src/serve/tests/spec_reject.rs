//! Filtered sampling and terminal failures on the speculative verifier path.
use super::*;
use crate::mtp_serve::SpecSampler;

#[test]
fn spec_reject_is_terminal_for_the_lane_not_a_generic_http_500() {
    use crate::mtp_batch::{PhysicalSlot, WaveRefusal};
    use ember_core::mtp::RoundFault;

    let fault = RoundFault::Device { code: 6 };
    let batch = WaveRefusal::Round {
        lane: 0,
        at: PhysicalSlot { frame: 1, slot: 0 },
        fault,
    };
    assert!(!batch.suppressed());
    for err in [anyhow::Error::new(batch), anyhow::Error::new(fault)] {
        let err = err.context("committing speculative round");
        let (status, body) = error_response(&err, false);
        assert_eq!(status, "503 Service Unavailable");
        let body: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(body["error"]["code"], "invalid_speculation");
        let frame = stream_failure_frame(WireProtocol::Chat, &err, false).unwrap();
        let payload = frame.trim_end().strip_prefix("data: ").unwrap();
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(payload).unwrap(),
            body
        );
        assert_eq!(retry_after_for(&err), None);
    }
}

/// Serve against one boot-classified sampler with a one-lane speculative mask.
fn vocabulary_parallel_serving(sampler: SpecSampler) -> Serving {
    let mut serving = replay_serving(false, &[], false);
    serving.mtp = true;
    serving.contracts.model.vocabulary = 1024;
    let catalog = mtp_seam_catalog().with_sampler(sampler);
    serving.mtp_policy = mtp_seam_policy(&catalog);
    serving.mtp_catalog = Some(catalog);
    // Within the mask a supported one-lane admission takes the sidecar; the
    // contrast is the routing question, not a cold-boot calibration sample.
    serving.mtp_costs.cohort_mask_limit = 1;
    serving
}

fn unfiltered_sampling() -> ember_core::stage::Sampling {
    ember_core::stage::Sampling {
        temperature: 1.0,
        top_k: -1,
        top_p: 1.0,
        min_p: 0.0,
        ..ember_core::stage::Sampling::default()
    }
}

fn filtered_sampling() -> ember_core::stage::Sampling {
    ember_core::stage::Sampling {
        temperature: 0.7,
        top_k: 1,
        top_p: 1.0,
        min_p: 0.0,
        ..ember_core::stage::Sampling::default()
    }
}

/// The routing predicate, per request and per batch lane: a whole-vocabulary
/// verifier refuses the greedy triple (`top_k = 1`), a nucleus
/// cutoff and a min-p floor, and accepts the unfiltered default. The same
/// answer decides the single-request gate and the batched prefill gate.
#[test]
fn a_vocabulary_parallel_catalog_routes_filtered_sampling_to_dense() {
    let mut serving = vocabulary_parallel_serving(SpecSampler::VocabularyUnfiltered);
    let fine = unfiltered_sampling();
    let greedy = filtered_sampling();
    assert!(serving.mtp_sampling_supported(&fine));
    assert!(!serving.mtp_sampling_supported(&greedy));

    let test = TestControls::default();
    assert!(serving.mtp_request_eligible(0, false, test, &fine));
    assert!(
        !serving.mtp_request_eligible(0, false, test, &greedy),
        "a filtered single request takes no speculative arm decision"
    );
    assert!(
        !serving.mtp_request_eligible(0, true, test, &fine),
        "a generation-logprob request is routed dense before the arm decision"
    );

    // The wave-start report prices the prefills it precedes: a supported
    // one-lane cohort keeps the mask's speculative arm, while a filtered one
    // is priced dense before any rung is staged and charges no probe.
    let mut supported = test_live(pair().0);
    supported.ids = vec![1, 2, 3, 4].into();
    supported.budget = 1;
    supported.sampling = fine;
    let report = serving.plan_report(
        std::slice::from_ref(&supported),
        &[],
        0,
        true,
        &std::collections::BTreeSet::new(),
    );
    assert_eq!(
        report.arm,
        Some(crate::mtp_serve::SpecArm::Speculative),
        "the supported control keeps the pre-change arm"
    );
    assert_eq!(
        report.lanes.get(&0).and_then(|lane| lane.arm),
        Some(crate::mtp_serve::SpecArm::Speculative)
    );

    let mut filtered = test_live(pair().0);
    filtered.ids = vec![1, 2, 3, 4].into();
    filtered.budget = 1;
    filtered.sampling = greedy;
    let report = serving.plan_report(
        std::slice::from_ref(&filtered),
        &[],
        0,
        true,
        &std::collections::BTreeSet::new(),
    );
    assert_eq!(report.arm, Some(crate::mtp_serve::SpecArm::Dense));
    assert_eq!(
        report.arm_reason,
        Some(crate::mtp_serve::ArmReason::NotEligible)
    );
    assert_eq!(
        report.lanes.get(&0).and_then(|lane| lane.arm),
        Some(crate::mtp_serve::SpecArm::Dense),
        "the report names the arm the filtered lane's prefill will write"
    );
}

/// A filtered batch lane stages the dense ladder, not the publisher's
/// speculative prefill tail. The lane's own sampling words are unchanged:
/// only the arm changes.
#[test]
fn a_filtered_batch_lane_stages_the_dense_prefill_ladder() {
    let mut serving = vocabulary_parallel_serving(SpecSampler::VocabularyUnfiltered);
    let mut lane = test_live(pair().0);
    lane.ids = (0..16).collect::<Vec<_>>().into();
    lane.budget = 1;
    lane.pages = vec![1, 2, 3, 4];
    lane.sampling = filtered_sampling();
    let staged = serving
        .prefill_stage_ladder(&mut lane, 1)
        .expect("the dense ladder stages on the CPU replay");
    assert!(staged);
    assert!(
        lane.mtp_prefill.is_none(),
        "no speculative prefill is staged for a filtered lane"
    );
    let prefill = lane.prefill.as_ref().expect("the dense prefill is staged");
    assert!(
        prefill.reports.iter().any(|report| report.sample),
        "the dense ladder still samples the admission token"
    );
    assert!(
        prefill
            .reports
            .iter()
            .all(|report| !report.graph.starts_with("speculative")),
        "no speculative rung may reach the launch list: {:?}",
        prefill
            .reports
            .iter()
            .map(|report| &report.graph)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        lane.sampling.top_k, 1,
        "routing must not rewrite the client's sampling words"
    );
    assert_eq!(lane.sampling.min_p, 0.0);
    assert_eq!(lane.sampling.top_p, 1.0);
}

/// A generation-logprob lane takes the dense ladder even when its sampling
/// words are otherwise eligible: the publisher ladder's speculative tail
/// writes the logprob row this boot's signed producer does not cover, and a
/// dense lane installs no sidecar. The dense ladder's own launches are the
/// ones the readback knows.
#[test]
fn a_logprob_batch_lane_stages_the_dense_prefill_ladder() {
    let mut serving = vocabulary_parallel_serving(SpecSampler::VocabularyUnfiltered);
    let mut lane = test_live(pair().0);
    lane.ids = (0..16).collect::<Vec<_>>().into();
    lane.budget = 1;
    lane.pages = vec![1, 2, 3, 4];
    lane.sampling = unfiltered_sampling();
    let sampling_supported = serving.mtp_sampling_supported(&lane.sampling);
    assert!(
        sampling_supported && serving.mtp_lane_eligible(&lane, sampling_supported),
        "the lane's sampling is otherwise eligible"
    );
    lane.logprobs = Some(ChatLogprobRequest {
        plan: ember_core::logprobs::LogprobPlan {
            top: 5,
            selection: false,
        },
        tokens_as_token_ids: false,
        logprob_token_ids: Vec::new(),
    });
    assert!(
        !serving.mtp_lane_eligible(&lane, sampling_supported),
        "a generation-logprob lane never takes a speculative prefill"
    );
    let staged = serving
        .prefill_stage_ladder(&mut lane, 1)
        .expect("the dense ladder stages on the CPU replay");
    assert!(staged);
    assert!(
        lane.mtp_prefill.is_none(),
        "no speculative prefill is staged for a logprob lane"
    );
    let prefill = lane.prefill.as_ref().expect("the dense prefill is staged");
    assert!(
        prefill.reports.iter().any(|report| report.sample),
        "the dense ladder still samples the admission token"
    );
    assert!(
        prefill
            .reports
            .iter()
            .all(|report| !report.graph.starts_with("speculative")),
        "no speculative rung may reach the launch list: {:?}",
        prefill
            .reports
            .iter()
            .map(|report| &report.graph)
            .collect::<Vec<_>>()
    );
}

/// A filtered request on a speculative-only package has no dense fallback.
/// Keep the typed admission refusal for whole-vocabulary frames and pass the
/// same sampling words through to the speculative lane on filter-capable frames.
#[test]
fn speculative_only_filtered_admission_depends_on_the_captured_sampler() {
    let (tokenizer, _) = replay_tokenizer();
    let request = serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0.7, "top_k": 32, "top_p": 0.9, "min_p": 0.05
    });
    for sampler in [
        SpecSampler::VocabularyUnfiltered,
        SpecSampler::VocabularyFiltered,
    ] {
        let mut serving = vocabulary_parallel_serving(sampler);
        serving.dense_decode = false;
        let result = chat_input(&serving, &tokenizer, &request, "/v1/chat/completions");
        if sampler == SpecSampler::VocabularyUnfiltered {
            let Err(error) = result else {
                panic!("whole-vocabulary verifier admitted filters")
            };
            let refusal = error
                .downcast_ref::<crate::serve::SamplingRefusal>()
                .expect("typed 400");
            assert_eq!(refusal.code(), "invalid_request");
            assert!(refusal.message().contains("no dense decode graphs"));
        } else {
            let input = result.expect("all three filters are supported");
            assert_eq!(
                (
                    input.sampling.top_k,
                    input.sampling.top_p,
                    input.sampling.min_p
                ),
                (32, 0.9, 0.05)
            );
            assert!(serving.mtp_request_eligible(0, false, input.test, &input.sampling));
            assert!(!serving.mtp_request_eligible(0, true, input.test, &input.sampling));
        }
    }
}
