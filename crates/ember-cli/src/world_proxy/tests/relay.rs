//! World-front tests: four-rank join cohorts, streaming relays, lane records
//! and terminal error frames.

use super::*;
/// The four-rank TEXT case, unchanged: rank 3 sampled different tokens, its
/// completion record differs, and the world still aborts. This is the guard
/// that the new branch is metadata-only and not "any difference survives".
#[test]
pub(super) fn a_four_rank_initial_text_difference_aborts() {
    const OK: &str = "{\"id\":\"cmpl-ember-aa\",\"choices\":[{\"text\":\" OK\"}]}";
    const WRONG: &str = "{\"id\":\"cmpl-ember-aa\",\"choices\":[{\"text\":\" WRONG\"}]}";
    let ports = [
        fake_rank(OK, "aa"),
        fake_rank(OK, "aa"),
        fake_rank(OK, "aa"),
        fake_rank(WRONG, "bb"),
    ];
    let world = RankWorld::new(world_gpus(4)).unwrap();
    let admission = world.admission();
    assert_eq!(
        admission.announce_cohort(1, 1, &[false]).unwrap(),
        crate::continuous::CohortKind::Initial
    );
    let (wave, clients) = wave_clients(1);
    dispatch_wave_continuous(
        wave,
        &ports,
        &world,
        &admission,
        1,
        crate::continuous::CohortKind::Initial,
    )
    .expect("continuous dispatch");
    let response = read_client(clients.into_iter().next().unwrap());
    assert_retryable_abort(&response);
    assert!(
        !response.contains("WRONG"),
        "no model text may be published: {response}"
    );
    let reason = world.abort_reason().expect("world aborted");
    assert!(reason.contains("rank 3"), "{reason}");
}

/// The four-rank buffered case #517 is about: every body agrees, but rank
/// 3's own lane record differs. The cohort's records, not the shared
/// `/internal/record` table (all four ranks answer the same table digest
/// here), must abort the world before the publish loop; without that read
/// the agreeing bodies publish `200` even though the committed rows
/// diverge.
#[test]
pub(super) fn a_four_rank_buffered_initial_divergent_cohort_record_aborts() {
    const OK: &str = "{\"id\":\"cmpl-ember-aa\",\"choices\":[{\"text\":\" OK\"}]}";
    let ports = [
        rows_rank(OK, None, &[1, 2, 3], "aa").0,
        rows_rank(OK, None, &[1, 2, 3], "aa").0,
        rows_rank(OK, None, &[1, 2, 3], "aa").0,
        rows_rank(OK, None, &[1, 2, 4], "aa").0,
    ];
    let world = RankWorld::new(world_gpus(4)).unwrap();
    let admission = world.admission();
    assert_eq!(
        admission.announce_cohort(1, 1, &[false]).unwrap(),
        crate::continuous::CohortKind::Initial
    );
    let (wave, clients) = wave_clients(1);
    dispatch_wave_continuous(
        wave,
        &ports,
        &world,
        &admission,
        1,
        crate::continuous::CohortKind::Initial,
    )
    .expect("continuous dispatch");
    let response = read_client(clients.into_iter().next().unwrap());
    assert_retryable_abort(&response);
    assert!(response.contains("rank_world_disagrees"), "{response}");
    assert!(
        !response.contains("\"choices\""),
        "no model text may be published when the cohort record diverges: {response}"
    );
    let reason = world
        .abort_reason()
        .expect("a divergent cohort record must abort the world");
    assert!(reason.contains("rank 3"), "{reason}");
    assert!(reason.contains("cohort lane record"), "{reason}");
}

/// A continuous `Initial` cohort whose `/internal/lane` witness *read* fails
/// after every lane answered 200 with agreeing bodies fails only that cohort:
/// the lane gets the retryable typed 503, no text is published, the world
/// stays up, and the front writes no rank record.
#[test]
pub(super) fn a_continuous_cohort_record_read_failure_fails_the_initial_cohort() {
    const OK: &str = "{\"id\":\"cmpl-ember-aa\",\"choices\":[{\"text\":\" OK\"}]}";
    let (port0, _) = rows_rank(OK, None, &[1], "aa");
    let port1 = failing_lane_record_rank(OK, "application/json", "aa");
    let ports = [port0, port1];
    let world = RankWorld::new(world_gpus(2)).unwrap();
    let admission = world.admission();
    assert_eq!(
        admission.announce_cohort(1, 1, &[false]).unwrap(),
        crate::continuous::CohortKind::Initial
    );
    let (wave, mut clients) = wave_clients(1);
    dispatch_wave_continuous(
        wave,
        &ports,
        &world,
        &admission,
        1,
        crate::continuous::CohortKind::Initial,
    )
    .expect("continuous dispatch");
    let response = read_client(clients.remove(0));
    assert!(
        response.starts_with("HTTP/1.1 503 Service Unavailable"),
        "{response}"
    );
    assert!(response.contains("Retry-After: 1"), "{response}");
    assert!(response.contains("rank_world_wave_failed"), "{response}");
    assert!(
        !response.contains("\"choices\""),
        "no model text may be published: {response}"
    );
    assert!(
        world.abort_reason().is_none(),
        "a cohort witness read failure must not abort the world: {:?}",
        world.abort_reason()
    );
    assert_eq!(
        world.wave_failure(1),
        None,
        "a front record read failure writes no rank record"
    );
    // The outside request is byte-identical to a never-failed control.
    let control = RankWorld::new(world_gpus(2)).unwrap();
    let control_ports = [fake_rank(OK, "aa"), fake_rank(OK, "aa")];
    let outside = drive_on(&world, &ports, "GET", "/v1/models", "");
    let control_outside = drive_on(&control, &control_ports, "GET", "/v1/models", "");
    assert_eq!(
        outside, control_outside,
        "an outside request must not observe the failed cohort"
    );
}

/// A clean buffered initial cohort reads one witness per rank, computed
/// from the cohort's own lane records, and never reads the moving
/// whole-table digest. The world stays up and the lane publishes.
#[test]
pub(super) fn a_clean_buffered_initial_reads_one_cohort_witness() {
    const OK: &str = "{\"id\":\"cmpl-ember-aa\",\"choices\":[{\"text\":\" OK\"}]}";
    let (port0, counts0) = rows_rank(OK, None, &[1, 2, 3], "aa");
    let (port1, counts1) = rows_rank(OK, None, &[1, 2, 3], "aa");
    let (port2, counts2) = rows_rank(OK, None, &[1, 2, 3], "aa");
    let (port3, counts3) = rows_rank(OK, None, &[1, 2, 3], "aa");
    let ports = [port0, port1, port2, port3];
    let counts = [counts0, counts1, counts2, counts3];
    let world = RankWorld::new(world_gpus(4)).unwrap();
    let admission = world.admission();
    assert_eq!(
        admission.announce_cohort(1, 1, &[false]).unwrap(),
        crate::continuous::CohortKind::Initial
    );
    let (wave, clients) = wave_clients(1);
    dispatch_wave_continuous(
        wave,
        &ports,
        &world,
        &admission,
        1,
        crate::continuous::CohortKind::Initial,
    )
    .expect("continuous dispatch");
    let response = read_client(clients.into_iter().next().unwrap());
    assert!(response.starts_with("HTTP/1.1 200"), "{response}");
    assert!(response.contains(" OK"), "{response}");
    for (rank, counts) in counts.iter().enumerate() {
        assert_eq!(
            counts.cohort_reads.load(Ordering::SeqCst),
            1,
            "rank {rank} must answer exactly one cohort witness read"
        );
        assert_eq!(
            counts.records.load(Ordering::SeqCst),
            0,
            "rank {rank} must not read the moving whole-table digest"
        );
        assert_eq!(
            counts.generations.load(Ordering::SeqCst),
            1,
            "rank {rank} must receive its lane once"
        );
    }
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

/// A cohort the front announced as a join may have been promoted to the next
/// initial wave when its original wave failed without adopting a lane. The
/// front re-reads the coordinator after the ranks answer: the re-run reads the
/// initial cohort witness (rank 0 publishes the body) even though the dispatch
/// was started with `Join`.
#[test]
pub(super) fn a_promoted_join_is_classified_as_the_initial_cohort_after_it_runs() {
    const OK: &str = "{\"id\":\"cmpl-ember-aa\",\"choices\":[{\"text\":\" OK\"}]}";
    let (port0, counts0) = rows_rank(OK, None, &[1, 2, 3], "aa");
    let (port1, counts1) = rows_rank(OK, None, &[1, 2, 3], "aa");
    let (port2, counts2) = rows_rank(OK, None, &[1, 2, 3], "aa");
    let (port3, counts3) = rows_rank(OK, None, &[1, 2, 3], "aa");
    let ports = [port0, port1, port2, port3];
    let counts = [counts0, counts1, counts2, counts3];
    let world = running_world(4, 10);
    let admission = world.admission();
    assert_eq!(
        admission.announce_cohort(11, 1, &[false]).unwrap(),
        crate::continuous::CohortKind::Join,
        "announced while every rank runs: the front dispatches it as a join"
    );
    assert_eq!(
        admission.promote_pending_joins("the running wave ended"),
        std::collections::BTreeSet::from([11]),
        "the failed wave promotes the unadopted cohort"
    );
    assert_eq!(
        admission.cohort_kind(11),
        Some(crate::continuous::CohortKind::Initial)
    );
    let (wave, clients) = wave_clients(11);
    // The dispatch thread captured `Join` when it announced; the coordinator
    // holds the reclassification the ranks made while it waited.
    dispatch_wave_continuous(
        wave,
        &ports,
        &world,
        &admission,
        11,
        crate::continuous::CohortKind::Join,
    )
    .expect("continuous dispatch");
    let response = read_client(clients.into_iter().next().unwrap());
    assert!(response.starts_with("HTTP/1.1 200"), "{response}");
    assert!(response.contains(" OK"), "{response}");
    for (rank, counts) in counts.iter().enumerate() {
        assert_eq!(
            counts.cohort_reads.load(Ordering::SeqCst),
            1,
            "rank {rank} must answer the initial cohort witness for the promoted re-run"
        );
        assert_eq!(
            counts.records.load(Ordering::SeqCst),
            0,
            "rank {rank} must not read the moving whole-table digest"
        );
    }
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

/// An initial cohort whose bodies cannot be decoded still proves no
/// content agreement: the lane fails typed, publishes no text, and the
/// world stays up when every rank's cohort record agrees.
#[test]
pub(super) fn a_buffered_initial_undecodable_body_fails_typed() {
    const BROKEN: &str = "{\"choices\":[{\"text\":\" OK\"";
    const BROKEN_WRONG: &str = "{\"choices\":[{\"text\":\" WRONG\"";
    let ports = [
        rows_rank(BROKEN, None, &[1], "aa").0,
        rows_rank(BROKEN, None, &[1], "aa").0,
        rows_rank(BROKEN, None, &[1], "aa").0,
        rows_rank(BROKEN, Some((BROKEN_WRONG, 0)), &[1], "aa").0,
    ];
    let world = RankWorld::new(world_gpus(4)).unwrap();
    let admission = world.admission();
    assert_eq!(
        admission.announce_cohort(1, 1, &[false]).unwrap(),
        crate::continuous::CohortKind::Initial
    );
    let (wave, clients) = wave_clients(1);
    dispatch_wave_continuous(
        wave,
        &ports,
        &world,
        &admission,
        1,
        crate::continuous::CohortKind::Initial,
    )
    .expect("continuous dispatch");
    let response = read_client(clients.into_iter().next().unwrap());
    assert!(response.starts_with("HTTP/1.1 502"), "{response}");
    assert!(response.contains("rank_world_unverified"), "{response}");
    assert!(
        !response.contains("WRONG"),
        "no model text may be published: {response}"
    );
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

/// A join has no point-in-time completion-record witness, so its metadata
/// proof is the lane's own sample: four ranks, identical text on one lane, a
/// different unnormalised `model` on rank 3. One lane 502, world up.
#[test]
pub(super) fn a_four_rank_join_metadata_only_difference_costs_one_lane() {
    const OK: &str = "{\"id\":\"cmpl-ember-aa\",\"choices\":[{\"text\":\" OK\"}]}";
    const MODEL_ONLY: &str = "{\"id\":\"cmpl-ember-aa\",\"model\":\"other-model\",\
                                  \"choices\":[{\"text\":\" OK\"}]}";
    let ports = [
        fake_rank(OK, "aa"),
        fake_rank(OK, "aa"),
        fake_rank(OK, "aa"),
        lane_variant_rank(OK, MODEL_ONLY, 1, "aa"),
    ];
    let world = running_world(4, 10);
    let admission = world.admission();
    assert_eq!(
        admission.announce_cohort(11, 2, &[false, false]).unwrap(),
        crate::continuous::CohortKind::Join
    );
    let (wave, clients) = wave_clients(2);
    dispatch_wave_continuous(
        wave,
        &ports,
        &world,
        &admission,
        11,
        crate::continuous::CohortKind::Join,
    )
    .expect("continuous join dispatch");
    let responses: Vec<String> = clients.into_iter().map(read_client).collect();
    assert!(
        responses[0].starts_with("HTTP/1.1 200"),
        "the agreeing lane publishes: {}",
        responses[0]
    );
    assert!(responses[0].ends_with(OK), "{}", responses[0]);
    assert!(
        responses[1].starts_with("HTTP/1.1 502"),
        "the differing join lane is answered typed: {}",
        responses[1]
    );
    assert!(
        responses[1].contains("rank_world_disagrees"),
        "{}",
        responses[1]
    );
    assert!(
        world.abort_reason().is_none(),
        "identical sampled text must leave the world up: {:?}",
        world.abort_reason()
    );
}

/// The join guard: identical metadata is not enough, the sampled text must
/// agree. A rank that sampled a different token on one join lane still ends
/// the world, exactly as before.
#[test]
pub(super) fn a_four_rank_join_text_difference_aborts() {
    const OK: &str = "{\"id\":\"cmpl-ember-aa\",\"choices\":[{\"text\":\" OK\"}]}";
    const WRONG: &str = "{\"id\":\"cmpl-ember-aa\",\"choices\":[{\"text\":\" WRONG\"}]}";
    let ports = [
        fake_rank(OK, "aa"),
        fake_rank(OK, "aa"),
        fake_rank(OK, "aa"),
        lane_variant_rank(OK, WRONG, 1, "aa"),
    ];
    let world = running_world(4, 10);
    let admission = world.admission();
    assert_eq!(
        admission.announce_cohort(11, 2, &[false, false]).unwrap(),
        crate::continuous::CohortKind::Join
    );
    let (wave, clients) = wave_clients(2);
    dispatch_wave_continuous(
        wave,
        &ports,
        &world,
        &admission,
        11,
        crate::continuous::CohortKind::Join,
    )
    .expect("continuous join dispatch");
    let responses: Vec<String> = clients.into_iter().map(read_client).collect();
    assert_retryable_abort(&responses[0]);
    assert!(
        responses.iter().all(|response| !response.contains("WRONG")),
        "no model text may be published: {responses:?}"
    );
    let reason = world.abort_reason().expect("world aborted");
    assert!(reason.contains("rank 3"), "{reason}");
    assert!(reason.contains("lane 1"), "{reason}");
}

/// Review 3315's masked-difference reproducer: rank 1 differs only in
/// metadata and rank 3 rendered different text on the same join lane.
/// Classifying only the first differing rank kept the world up while rank
/// 3 had sampled different tokens. Every differing rank is classified now,
/// so rank 3's text difference aborts.
#[test]
pub(super) fn a_four_rank_join_classifies_every_differing_rank() {
    const OK: &str = "{\"id\":\"cmpl-ember-aa\",\"choices\":[{\"text\":\" OK\"}]}";
    const MODEL_ONLY: &str = "{\"id\":\"cmpl-ember-aa\",\"model\":\"other-model\",\
                                  \"choices\":[{\"text\":\" OK\"}]}";
    const WRONG: &str = "{\"id\":\"cmpl-ember-aa\",\"choices\":[{\"text\":\" WRONG\"}]}";
    let ports = [
        fake_rank(OK, "aa"),
        lane_variant_rank(OK, MODEL_ONLY, 1, "aa"),
        fake_rank(OK, "aa"),
        lane_variant_rank(OK, WRONG, 1, "aa"),
    ];
    let world = running_world(4, 10);
    let admission = world.admission();
    assert_eq!(
        admission.announce_cohort(11, 2, &[false, false]).unwrap(),
        crate::continuous::CohortKind::Join
    );
    let (wave, clients) = wave_clients(2);
    dispatch_wave_continuous(
        wave,
        &ports,
        &world,
        &admission,
        11,
        crate::continuous::CohortKind::Join,
    )
    .expect("continuous join dispatch");
    let responses: Vec<String> = clients.into_iter().map(read_client).collect();
    for response in &responses {
        assert_retryable_abort(response);
    }
    assert!(
        responses
            .iter()
            .all(|response| !response.contains("rank_world_unverified")),
        "a masked text difference aborts every lane: {responses:?}"
    );
    assert!(
        responses.iter().all(|response| !response.contains("WRONG")),
        "no model text may be published: {responses:?}"
    );
    let reason = world.abort_reason().expect("the world aborted");
    assert!(reason.contains("rank 3"), "{reason}");
    assert!(reason.contains("lane 1"), "{reason}");
}

/// The rank-side lane record catches a divergence no body reveals: every
/// rank answers the same bytes, one metadata-only body differs (so the lane
/// is classified), and rank 3's own record says its committed token rows
/// differ. The body gate passes and the record gate aborts naming rank 3.
#[test]
pub(super) fn a_four_rank_join_lane_record_disagreement_aborts() {
    const OK: &str = "{\"id\":\"cmpl-ember-aa\",\"choices\":[{\"text\":\" OK\"}]}";
    const MODEL_ONLY: &str = "{\"id\":\"cmpl-ember-aa\",\"model\":\"other-model\",\
                                  \"choices\":[{\"text\":\" OK\"}]}";
    let ports = [
        lane_record_rank(OK, OK, 1, "aa", "lane-a", 3),
        lane_record_rank(OK, MODEL_ONLY, 1, "aa", "lane-a", 3),
        lane_record_rank(OK, OK, 1, "aa", "lane-a", 3),
        lane_record_rank(OK, OK, 1, "aa", "lane-b", 3),
    ];
    let world = running_world(4, 10);
    let admission = world.admission();
    assert_eq!(
        admission.announce_cohort(11, 2, &[false, false]).unwrap(),
        crate::continuous::CohortKind::Join
    );
    let (wave, clients) = wave_clients(2);
    dispatch_wave_continuous(
        wave,
        &ports,
        &world,
        &admission,
        11,
        crate::continuous::CohortKind::Join,
    )
    .expect("continuous join dispatch");
    let responses: Vec<String> = clients.into_iter().map(read_client).collect();
    for response in &responses {
        assert_retryable_abort(response);
    }
    let reason = world.abort_reason().expect("the world aborted");
    assert!(reason.contains("rank 3"), "{reason}");
    assert!(reason.contains("lane 1"), "{reason}");
    assert!(reason.contains("lane record"), "{reason}");
}

/// The record gate's agreeing case: the bodies differ only in `model`, all
/// four lane records agree, and the lane gets its typed 502 while the world
/// stays up. The reason names the record digest, the primary join witness.
#[test]
pub(super) fn a_four_rank_join_lane_record_agreement_keeps_the_world_up() {
    const OK: &str = "{\"id\":\"cmpl-ember-aa\",\"choices\":[{\"text\":\" OK\"}]}";
    const MODEL_ONLY: &str = "{\"id\":\"cmpl-ember-aa\",\"model\":\"other-model\",\
                                  \"choices\":[{\"text\":\" OK\"}]}";
    let ports = [
        lane_record_rank(OK, OK, 1, "aa", "lane-a", 3),
        lane_record_rank(OK, MODEL_ONLY, 1, "aa", "lane-a", 3),
        lane_record_rank(OK, OK, 1, "aa", "lane-a", 3),
        lane_record_rank(OK, OK, 1, "aa", "lane-a", 3),
    ];
    let world = running_world(4, 10);
    let admission = world.admission();
    assert_eq!(
        admission.announce_cohort(11, 2, &[false, false]).unwrap(),
        crate::continuous::CohortKind::Join
    );
    let (wave, clients) = wave_clients(2);
    dispatch_wave_continuous(
        wave,
        &ports,
        &world,
        &admission,
        11,
        crate::continuous::CohortKind::Join,
    )
    .expect("continuous join dispatch");
    let responses: Vec<String> = clients.into_iter().map(read_client).collect();
    assert!(responses[0].starts_with("HTTP/1.1 200"), "{}", responses[0]);
    assert!(responses[1].starts_with("HTTP/1.1 502"), "{}", responses[1]);
    assert!(
        responses[1].contains("lane record digest"),
        "the typed 502 names the record witness: {}",
        responses[1]
    );
    assert!(
        world.abort_reason().is_none(),
        "an agreeing lane record keeps the world up: {:?}",
        world.abort_reason()
    );
}

/// The join fallback is a whitelist: only rank-minted ids, clocks,
/// measurements, `model` and `sequence_number` may differ. Every other key
/// must match exactly, including `usage`, `finish_reason`, logprobs, a tool
/// call's `function.name` and an unnamed renderer key. An empty sample
/// proves nothing.
#[test]
pub(super) fn a_join_sample_ignores_metadata_and_catches_text_and_token_ids() {
    assert!(
        sampled_content_agrees(
            br#"{"id":"cmpl-ember-aa","created":1700000000,"model":"m","choices":[{"text":" OK"}]}"#,
            br#"{"id":"cmpl-ember-bb","created":1700000001,"model":"other","choices":[{"text":" OK"}]}"#,
        ),
        "a minted id, a clock and an unnormalised model name are metadata"
    );
    assert!(
        !sampled_content_agrees(
            br#"{"choices":[{"text":" OK"}]}"#,
            br#"{"choices":[{"text":" WRONG"}]}"#,
        ),
        "different text is a real sampling difference"
    );
    assert!(
        !sampled_content_agrees(
            br#"{"choices":[{"text":""}]}"#,
            br#"{"choices":[{"text":""}]}"#,
        ),
        "an empty sample proves nothing"
    );
    assert!(
        sampled_content_agrees(
            b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"},\
                  \"sequence_number\":1}]}\n\n",
            b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"},\
                  \"sequence_number\":2}]}\n\n",
        ),
        "a frame's sequence number is metadata; its delta text is the sample"
    );
    assert!(
        sampled_content_agrees(
            b"event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\
                  \"sequence_number\":3,\"delta\":\"Hello\"}\n\n",
            b"event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\
                  \"sequence_number\":4,\"delta\":\"Hello\"}\n\n",
        ),
        "a named-event stream carries its sample in a `delta` string"
    );
    assert!(
        !sampled_content_agrees(
            b"event: response.output_text.delta\ndata: {\"delta\":\"Hello\"}\n\n",
            b"event: response.output_text.delta\ndata: {\"delta\":\"Hellp\"}\n\n",
        ),
        "a named-event text difference is a real difference"
    );
    assert!(
        !sampled_content_agrees(
            br#"{"choices":[{"text":" OK","token_ids":[11,22]}]}"#,
            br#"{"choices":[{"text":" OK","token_ids":[11,23]}]}"#,
        ),
        "published token ids are compared exactly"
    );
    assert!(
        !sampled_content_agrees(
            br#"{"choices":[{"text":" OK","token_ids":[11,22]}]}"#,
            br#"{"choices":[{"text":" OK"}]}"#,
        ),
        "a body that drops the published ids is not the same sample"
    );
    // The two reproducers from review 3315: identical rendered text does
    // not make a different `finish_reason`, usage, tool name or unnamed
    // renderer key metadata.
    assert!(
        !sampled_content_agrees(
            br#"{"choices":[{"text":" OK","finish_reason":"stop"}],"usage":{"completion_tokens":2}}"#,
            br#"{"choices":[{"text":" OK","finish_reason":"length"}],"usage":{"completion_tokens":9}}"#,
        ),
        "a different stop reason and token count are different token rows"
    );
    assert!(
        !sampled_content_agrees(
            br#"{"choices":[{"message":{"tool_calls":[{"function":{"name":"bash","arguments":"{}"}}]}}]}"#,
            br#"{"choices":[{"message":{"tool_calls":[{"function":{"name":"rm_rf","arguments":"{}"}}]}}]}"#,
        ),
        "a sampled function name is content, not metadata"
    );
    assert!(
        !sampled_content_agrees(
            br#"{"choices":[{"content":" OK","answer":" A"}]}"#,
            br#"{"choices":[{"content":" OK","answer":" B"}]}"#,
        ),
        "an unnamed renderer key is compared exactly"
    );
}

/// A multi-rank cohort must be written to every rank before any response
/// is waited on. `enter_wave` is world-wide: a rank cannot answer until
/// every rank holds the cohort, so a per-rank spawn+join waits on rank 0
/// while the remaining ranks never receive their bytes. Each fake rank's
/// barrier turns that deadlock into a 2 s 503, which aborts the world and
/// fails the test; a concurrent fan-out answers every rank.
#[test]
pub(super) fn a_continuous_cohort_reaches_every_rank_before_any_response_is_waited_on() {
    for ranks in [2usize, 4] {
        let met = Arc::new((std::sync::Mutex::new(0), std::sync::Condvar::new()));
        let ports: Vec<u16> = (0..ranks)
            .map(|_| {
                coordinated_rank(
                    Arc::clone(&met),
                    ranks,
                    "{\"choices\":[{\"text\":\" OK\"}]}",
                )
            })
            .collect();
        let world = RankWorld::new(world_gpus(ranks)).unwrap();
        let admission = world.admission();
        let (wave, clients) = wave_clients(1);
        dispatch_wave_continuous(
            wave,
            &ports,
            &world,
            &admission,
            1,
            crate::continuous::CohortKind::Initial,
        )
        .expect("continuous dispatch");
        assert!(
            world.abort_reason().is_none(),
            "{ranks} ranks: {:?}",
            world.abort_reason()
        );
        for client in clients {
            let response = read_client(client);
            assert!(
                response.starts_with("HTTP/1.1 200"),
                "{ranks} ranks: {response}"
            );
            assert!(
                response.ends_with("{\"choices\":[{\"text\":\" OK\"}]}"),
                "{ranks} ranks: {response}"
            );
        }
        assert_eq!(*met.0.lock().unwrap(), ranks);
    }
}

/// Continuous admission keeps `stream: true` at the accept seam: the
/// dispatcher, not the accept loop, decides what can relay. A chat
/// completion lane therefore reaches the cohort queue exactly as sent.
#[test]
pub(super) fn a_streaming_request_in_continuous_mode_keeps_the_relay() {
    let world = RankWorld::new(world_gpus(1)).unwrap();
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let address = listener.local_addr().unwrap();
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    {
        let world = Arc::clone(&world);
        std::thread::spawn(move || {
            accept_loop(
                listener,
                Vec::new(),
                world,
                IncomingSink::Bounded(tx),
                None,
                Arc::new(AcceptedConnections::default()),
            )
        });
    }
    let mut client = TcpStream::connect(address).unwrap();
    let body = br#"{"stream":true,"stream_options":{"include_usage":true},"messages":[]}"#;
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        String::from_utf8_lossy(body)
    );
    client.write_all(request.as_bytes()).unwrap();
    client.flush().unwrap();
    let item = rx
        .recv_timeout(Duration::from_secs(5))
        .expect("the continuous front queues the lane");
    assert!(item.request.stream, "continuous mode keeps the stream flag");
    assert!(
        item.request.relays_stream(),
        "a chat-completion stream is a relay in continuous mode"
    );
    let value: serde_json::Value = serde_json::from_slice(&item.request.body).unwrap();
    assert_eq!(value["stream"], serde_json::Value::Bool(true));
    assert!(
        value.get("stream_options").is_some(),
        "stream_options must reach the dispatcher: {value}"
    );
}

/// Wave mode keeps #321's streaming request intact unchanged.
#[test]
pub(super) fn a_streaming_request_in_wave_mode_stays_a_relay() {
    let world = RankWorld::new(world_gpus(1)).unwrap();
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let address = listener.local_addr().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    {
        let world = Arc::clone(&world);
        std::thread::spawn(move || {
            accept_loop(
                listener,
                Vec::new(),
                world,
                IncomingSink::Unbounded(tx),
                None,
                Arc::new(AcceptedConnections::default()),
            )
        });
    }
    let mut client = TcpStream::connect(address).unwrap();
    let body = br#"{"stream":true,"stream_options":{"include_usage":true},"messages":[]}"#;
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        String::from_utf8_lossy(body)
    );
    client.write_all(request.as_bytes()).unwrap();
    client.flush().unwrap();
    let item = rx
        .recv_timeout(Duration::from_secs(5))
        .expect("the wave front queues the lane");
    assert!(item.request.stream, "wave mode keeps the stream flag");
    let value: serde_json::Value = serde_json::from_slice(&item.request.body).unwrap();
    assert_eq!(value["stream"], serde_json::Value::Bool(true));
    assert!(value.get("stream_options").is_some());
}

/// An empty accept waits on listener readiness; the next accept consumes
/// that arrival without another park. Neither fact is a latency bound.
#[test]
pub(super) fn an_arrival_wakes_the_parked_accept_loop() {
    use super::super::admission::{accept_or_park, wait_readable};
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let address = listener.local_addr().unwrap();
    listener.set_nonblocking(true).unwrap();
    let mut client = None;
    let idle = accept_or_park(&listener, |socket, _| {
        assert!(!wait_readable(socket, Duration::ZERO)?);
        let stream = TcpStream::connect(address)?;
        assert!(wait_readable(socket, Duration::ZERO)?);
        client = Some(stream);
        Ok(true)
    })
    .unwrap();
    assert!(idle.is_none());
    let peer = accept_or_park(&listener, |_, _| panic!("ready backlog parked again"))
        .unwrap()
        .expect("the arrival is accepted");
    assert_eq!(
        peer.peer_addr().unwrap(),
        client.unwrap().local_addr().unwrap()
    );
    assert!(!wait_readable(&listener, Duration::ZERO).unwrap());
}

/// The gather's arrival is the head, not the completed request: a
/// generation head is announced while its body is still on the wire and
/// the announcement is retired when the request is queued.
#[test]
pub(super) fn a_head_is_announced_before_its_body_and_retired_at_the_handoff() {
    let world = RankWorld::new(world_gpus(1)).unwrap();
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let address = listener.local_addr().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    let heads = Arc::new(HeadArrivals::default());
    {
        let world = Arc::clone(&world);
        let heads = Arc::clone(&heads);
        std::thread::spawn(move || {
            accept_loop(
                listener,
                Vec::new(),
                world,
                IncomingSink::Unbounded(tx),
                Some(heads),
                Arc::new(AcceptedConnections::default()),
            )
        });
    }
    let mut client = TcpStream::connect(address).unwrap();
    let body = br#"{"messages":[]}"#;
    let head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n\
             Content-Length: {}\r\n\r\n",
        body.len()
    );
    client.write_all(head.as_bytes()).unwrap();
    client.flush().unwrap();
    wait_for_outstanding(&heads, 1);
    let announced_at = Instant::now();
    client.write_all(body).unwrap();
    client.flush().unwrap();
    let item = rx
        .recv_timeout(Duration::from_secs(5))
        .expect("the request is queued once its body arrives");
    wait_for_outstanding(&heads, 0);
    assert!(
        item.head_at <= announced_at,
        "the arrival instant is the head, before the body was written"
    );
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

/// A body read that fails after the head retires its announcement: a
/// stuck count would hold every later gather open to its cap.
#[test]
pub(super) fn a_body_read_failure_retires_the_head_announcement() {
    let world = RankWorld::new(world_gpus(1)).unwrap();
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let address = listener.local_addr().unwrap();
    let (tx, _rx) = std::sync::mpsc::channel();
    let heads = Arc::new(HeadArrivals::default());
    {
        let world = Arc::clone(&world);
        let heads = Arc::clone(&heads);
        std::thread::spawn(move || {
            accept_loop(
                listener,
                Vec::new(),
                world,
                IncomingSink::Unbounded(tx),
                Some(heads),
                Arc::new(AcceptedConnections::default()),
            )
        });
    }
    let mut client = TcpStream::connect(address).unwrap();
    client
        .write_all(
            b"POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n\
                  Content-Length: 40\r\n\r\n",
        )
        .unwrap();
    client.flush().unwrap();
    wait_for_outstanding(&heads, 1);
    client.shutdown(std::net::Shutdown::Write).unwrap();
    let mut response = Vec::new();
    client.read_to_end(&mut response).unwrap();
    assert!(
        String::from_utf8_lossy(&response).contains("400 Bad Request"),
        "the short body is refused: {}",
        String::from_utf8_lossy(&response)
    );
    wait_for_outstanding(&heads, 0);
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

/// The accept loop answers a declared body past MAX_BODY with the committed
/// `413 request_too_large`, not the generic `400 bad_request`: the client
/// learns the front will not buffer the body, not that its head is
/// unreadable. The value is refused from the declared length alone, so no
/// body byte is read or buffered.
#[test]
pub(super) fn an_oversized_body_is_answered_413_at_the_accept_loop() {
    let world = RankWorld::new(world_gpus(1)).unwrap();
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let address = listener.local_addr().unwrap();
    let (tx, _rx) = std::sync::mpsc::channel();
    {
        let world = Arc::clone(&world);
        std::thread::spawn(move || {
            accept_loop(
                listener,
                Vec::new(),
                world,
                IncomingSink::Unbounded(tx),
                None,
                Arc::new(AcceptedConnections::default()),
            )
        });
    }
    let mut client = TcpStream::connect(address).unwrap();
    let head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n\
             Content-Length: {}\r\n\r\n",
        MAX_BODY + 1
    );
    client.write_all(head.as_bytes()).unwrap();
    client.flush().unwrap();
    let mut response = Vec::new();
    client.read_to_end(&mut response).unwrap();
    let response = String::from_utf8_lossy(&response);
    assert!(
        response.starts_with("HTTP/1.1 413 Payload Too Large"),
        "an oversized body is a typed 413: {response}"
    );
    assert!(response.contains("request_too_large"), "{response}");
    assert!(!response.contains("400 Bad Request"), "{response}");
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

/// One parked pool worker survives while a second reusable worker handles
/// `SLACK + 1` sequential short tasks without spawning extra threads or
/// accumulating handles past `(spawned = 2, active = 1)`, then joins cleanly
/// to `(0, 0)` on `stop()`.
#[test]
pub(super) fn a_long_lived_front_does_not_retain_finished_connection_workers() {
    const SLACK: usize = 64;
    let connections = AcceptedConnections::default();
    let (release, parked) = std::sync::mpsc::channel::<()>();
    connections.spawn(move || {
        let _ = parked.recv();
    });
    let (done, completed) = std::sync::mpsc::channel();
    for i in 0..=SLACK {
        let done = done.clone();
        connections.spawn(move || done.send(i).unwrap());
        assert_eq!(completed.recv_timeout(Duration::from_secs(5)).unwrap(), i);
        // Wait for the short task's worker to return to the pool idle state so
        // only the parked worker remains active.
        let deadline = Instant::now() + Duration::from_secs(5);
        while connections.worker_counts().1 > 1 {
            assert!(Instant::now() < deadline, "worker {i} did not become idle");
            std::thread::yield_now();
        }
        assert_eq!(connections.worker_counts(), (2, 1), "after worker {i}");
    }
    drop(release);
    connections.stop();
    assert_eq!(connections.worker_counts(), (0, 0));
}

/// A real accept worker is parked on an incomplete HTTP body. The front
/// exits on world abort; stopping its registry wakes and joins the worker,
/// which owes this client the typed abort rather than EOF.
#[test]
pub(super) fn stopping_the_front_joins_the_parked_http_worker() {
    let world = RankWorld::new(world_gpus(1)).unwrap();
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let address = listener.local_addr().unwrap();
    let mut client = TcpStream::connect(address).unwrap();
    client
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    client
        .write_all(b"POST /v1/completions HTTP/1.1\r\nHost: test\r\nContent-Length: 1\r\n\r\n")
        .unwrap();
    let (tx, _rx) = std::sync::mpsc::channel();
    let connections = Arc::new(AcceptedConnections::default());
    let heads = Arc::new(HeadArrivals::default());
    let front = {
        let world = Arc::clone(&world);
        let connections = Arc::clone(&connections);
        let heads = Arc::clone(&heads);
        std::thread::spawn(move || {
            accept_loop(
                listener,
                Vec::new(),
                world,
                IncomingSink::Unbounded(tx),
                Some(heads),
                connections,
            )
        })
    };
    wait_for_outstanding(&heads, 1);
    world.abort(0, "parked worker test");
    front.join().expect("accept loop joins on abort");
    let before_stop = (heads.outstanding(), connections.worker_counts());
    connections.stop();
    assert_eq!(before_stop, (1, (1, 1)), "one body was parked at stop");
    assert_eq!(heads.outstanding(), 0);
    assert_eq!(connections.worker_counts(), (0, 0));
    let mut response = String::new();
    client.read_to_string(&mut response).unwrap();
    assert!(response.starts_with("HTTP/1.1 503 "), "{response}");
    assert!(response.contains("rank_world_aborted"), "{response}");
}

/// Wait up to five seconds for the accept seam's announcement count.
pub(super) fn wait_for_outstanding(heads: &HeadArrivals, want: usize) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while heads.outstanding() != want && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(
        heads.outstanding(),
        want,
        "the head announcement count never reached {want}"
    );
}

/// A started join lane aborts even when the only body difference is
/// metadata and every lane record would agree: rank 0's 200 SSE header went
/// out before the comparison, and those bytes cannot be retracted. Four
/// ranks, two lanes; rank 1 (streamed live) and rank 3 differ only in
/// `model`.
#[test]
pub(super) fn a_started_join_lane_aborts_on_a_metadata_only_difference() {
    let (port0, _) = streaming_rank(SSE_FRAMES, "aa");
    let (port1, _) = streaming_rank(SSE_FRAMES_MODEL, "aa");
    let (port2, _) = streaming_rank(SSE_FRAMES, "aa");
    let (port3, _) = streaming_rank(SSE_FRAMES_MODEL, "aa");
    let ports = [port0, port1, port2, port3];
    let world = continuous_running_world(1);
    let admission = world.admission();
    let (wave, clients) = streaming_wave_clients(2);
    assert_eq!(
        admission.announce_cohort(2, 2, &[false, false]).unwrap(),
        crate::continuous::CohortKind::Join
    );
    dispatch_wave_continuous(
        wave,
        &ports,
        &world,
        &admission,
        2,
        crate::continuous::CohortKind::Join,
    )
    .expect("continuous stream dispatch");
    let responses: Vec<String> = clients.into_iter().map(read_client).collect();
    for response in &responses {
        assert!(
            response.starts_with("HTTP/1.1 200 OK"),
            "the relay committed rank 0's header: {response}"
        );
        assert_one_terminal_error_frame(response);
        assert!(
            !response.contains("data: [DONE]"),
            "a started lane never commits on a disagreement: {response}"
        );
    }
    let reason = world.abort_reason().expect("the world aborted");
    assert!(reason.contains("rank 1"), "{reason}");
}

/// A join cohort's streaming lane relays rank 0's frames and publishes
/// exactly one `[DONE]` once both ranks agree. A join reads no
/// completion-record digest, so the streaming rank's record table is never
/// consulted.
#[test]
pub(super) fn a_streaming_join_relays_sse_and_publishes_one_done() {
    let (port0, _) = streaming_rank(SSE_FRAMES, "aa");
    let (port1, _) = streaming_rank(SSE_FRAMES, "aa");
    let ports = [port0, port1];
    let world = continuous_running_world(1);
    let admission = world.admission();
    let (wave, clients) = streaming_wave_clients(1);
    assert_eq!(
        admission.announce_cohort(2, 1, &[false]).unwrap(),
        crate::continuous::CohortKind::Join
    );
    dispatch_wave_continuous(
        wave,
        &ports,
        &world,
        &admission,
        2,
        crate::continuous::CohortKind::Join,
    )
    .expect("continuous stream dispatch");
    let response = read_client(clients.into_iter().next().unwrap());
    assert!(
        response.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream"),
        "{response}"
    );
    assert_eq!(response.matches("data: [DONE]").count(), 1, "{response}");
    assert!(response.ends_with(SSE_FRAMES), "{response}");
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

/// A content-coded chat reaches the client before the rank finishes, not
/// just as an SSE-shaped body buffered until EOF.
#[test]
fn compressed_chat_relays_its_first_delta_before_four_ranks_finish() {
    use std::io::{BufRead, BufReader};

    const DELTA: &str = "data: {\"choices\":[{\"delta\":{\"content\":\"live\"}}]}\n";
    let frames = format!("{DELTA}\ndata: [DONE]\n\n");
    let gate = Arc::new(AnswerGate::default());
    let (started, _started_rx) = std::sync::mpsc::channel();
    let ports: Vec<_> = (0..4)
        .map(|_| gated_streaming_rank(frames.as_str(), "aa", None, gate.clone(), started.clone()))
        .collect();
    let world = RankWorld::new(world_gpus(4)).unwrap();
    world.install_request_auth(None);
    let (mut client, mut server) = pair();
    let body = zstd::encode_all(br#"{"stream":true}"#.as_slice(), 1).unwrap();
    write!(client, "POST /v1/chat/completions HTTP/1.1\r\nContent-Encoding: zstd\r\nContent-Length: {}\r\n\r\n", body.len()).unwrap();
    client.write_all(&body).unwrap();
    let wave = vec![Incoming {
        request: read_request(&mut server).unwrap(),
        stream: ClientStream::tcp(server, false),
        head_at: Instant::now(),
        _lane: crate::serve::drain::Lane::untracked(),
        capture: None,
    }];
    client
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    std::thread::scope(|scope| {
        let dispatch = scope.spawn(|| dispatch_wave(wave, &ports, &world));
        let _release = ReleaseOnDrop(gate.clone());
        let mut reader = BufReader::new(client);
        let mut line = String::new();
        loop {
            line.clear();
            assert_ne!(reader.read_line(&mut line).unwrap(), 0);
            if line == "\r\n" {
                break;
            }
        }
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line, DELTA);
        gate.release();
        let mut tail = String::new();
        reader.read_to_string(&mut tail).unwrap();
        assert_eq!(tail, "\ndata: [DONE]\n\n");
        dispatch.join().unwrap().unwrap();
    });
}

/// A running streaming cohort is not disturbed by a join: the first lane
/// keeps its stream open while the second cohort is dispatched and commits,
/// and both clients end with exactly one `[DONE]`. This needs a rank that
/// holds one wave while serving another concurrently.
#[test]
pub(super) fn a_running_streaming_lane_is_unaffected_by_a_join() {
    let gate = Arc::new(AnswerGate::default());
    let (started_tx, started_rx) = std::sync::mpsc::channel();
    let port0 = gated_streaming_rank(
        SSE_FRAMES,
        "aa",
        Some(11),
        Arc::clone(&gate),
        started_tx.clone(),
    );
    let port1 = gated_streaming_rank(SSE_FRAMES, "aa", Some(11), Arc::clone(&gate), started_tx);
    let ports = [port0, port1];
    let world = continuous_running_world(10);
    let admission = world.admission();
    assert_eq!(
        admission.announce_cohort(11, 1, &[false]).unwrap(),
        crate::continuous::CohortKind::Join
    );
    std::thread::scope(|scope| {
        let first = scope.spawn(|| {
            let (wave, clients) = streaming_wave_clients(1);
            dispatch_wave_continuous(
                wave,
                &ports,
                &world,
                &admission,
                11,
                crate::continuous::CohortKind::Join,
            )
            .expect("first continuous stream dispatch");
            clients.into_iter().next().unwrap()
        });
        // Unblock the scoped dispatch on assertion failure as well.
        let _release = ReleaseOnDrop(Arc::clone(&gate));
        // Both ranks have the first cohort's header and first block on the
        // wire; its relay is now waiting for the rest.
        for _ in 0..2 {
            started_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("both ranks started the held lane");
        }
        let second_wave_id = 12;
        assert_eq!(
            admission
                .announce_cohort(second_wave_id, 1, &[false])
                .unwrap(),
            crate::continuous::CohortKind::Join
        );
        let (wave, clients) = streaming_wave_clients(1);
        dispatch_wave_continuous(
            wave,
            &ports,
            &world,
            &admission,
            second_wave_id,
            crate::continuous::CohortKind::Join,
        )
        .expect("join dispatch while the first stream is open");
        let second = read_client(clients.into_iter().next().unwrap());
        assert_eq!(second.matches("data: [DONE]").count(), 1, "{second}");
        assert!(second.ends_with(SSE_FRAMES), "{second}");
        gate.release();
        let first_client = first.join().expect("first dispatch thread");
        let first_response = read_client(first_client);
        assert!(
            first_response.matches("data: [DONE]").count() == 1,
            "{first_response}"
        );
        assert!(first_response.ends_with(SSE_FRAMES), "{first_response}");
    });
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

/// A continuous disagreement revokes the commit: the started lane keeps the
/// frames already sent, gets exactly one typed terminal error frame, no
/// `[DONE]` and no second status line, and the world aborts naming the
/// disagreeing rank.
#[test]
pub(super) fn a_disagreeing_continuous_stream_withholds_done_and_aborts() {
    let (port0, _) = streaming_rank(SSE_FRAMES, "aa");
    let (port1, _) = streaming_rank(SSE_FRAMES_OTHER, "aa");
    let ports = [port0, port1];
    let world = continuous_running_world(1);
    let admission = world.admission();
    let (wave, clients) = streaming_wave_clients(1);
    assert_eq!(
        admission.announce_cohort(2, 1, &[false]).unwrap(),
        crate::continuous::CohortKind::Join
    );
    dispatch_wave_continuous(
        wave,
        &ports,
        &world,
        &admission,
        2,
        crate::continuous::CohortKind::Join,
    )
    .expect("continuous stream dispatch");
    let response = read_client(clients.into_iter().next().unwrap());
    assert!(response.starts_with("HTTP/1.1 200 OK"), "{response}");
    assert_one_terminal_error_frame(&response);
    assert!(
        response.contains("\"code\":\"rank_world_disagrees\""),
        "the terminal frame names the disagreement: {response}"
    );
    let reason = world.abort_reason().expect("world aborted");
    assert!(reason.contains("rank 1"), "{reason}");
}

/// A streaming lane the front does not relay is rewritten before a
/// continuous cohort reaches the ranks.
#[test]
pub(super) fn non_chat_streaming_continuous_lanes_stay_buffered() {
    const FIXED: &str = "{\"object\":\"buffered\",\"choices\":[{\"text\":\" OK\"}]}";
    const STREAMING: &str = r#"{"stream":true,"stream_options":{"include_usage":true}}"#;
    let (port0, seen0) = recording_rank(FIXED, "aa");
    let (port1, seen1) = recording_rank(FIXED, "aa");
    let ports = [port0, port1];
    let world = RankWorld::new(world_gpus(2)).unwrap();
    let admission = world.admission();
    assert_eq!(
        admission.announce_cohort(1, 2, &[false, false]).unwrap(),
        crate::continuous::CohortKind::Initial
    );
    let mut wave = Vec::new();
    let mut clients = Vec::new();
    for _ in 0..2 {
        let (server, client) = pair();
        wave.push(Incoming {
            stream: ClientStream::tcp(server, false),
            request: Request {
                method: "POST".into(),
                path: "/api/generate".into(),
                headers: Vec::new(),
                body: STREAMING.as_bytes().to_vec(),
                stream: true,
                body_affinity_hash: None,
                body_content_prefixes: None,
            },
            head_at: Instant::now(),
            _lane: crate::serve::drain::Lane::untracked(),
            capture: None,
        });
        clients.push(client);
    }
    dispatch_wave_continuous(
        wave,
        &ports,
        &world,
        &admission,
        1,
        crate::continuous::CohortKind::Initial,
    )
    .expect("continuous buffered dispatch");
    for client in clients {
        let response = read_client(client);
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");
        assert!(!response.contains("data: "), "{response}");
        assert!(response.ends_with(FIXED), "{response}");
    }
    for seen in [&seen0, &seen1] {
        let bodies = seen.lock().unwrap();
        assert_eq!(bodies.len(), 2, "both lanes reached each rank");
        for body in bodies.iter() {
            let value: serde_json::Value = serde_json::from_str(body).unwrap();
            assert_eq!(
                value["stream"],
                serde_json::Value::Bool(false),
                "the rank sees the buffered rewrite"
            );
            assert!(value.get("stream_options").is_none());
        }
    }
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

/// `peer_closed` is the cancellation watcher's only probe and must not
/// consume a pipelined byte.
#[test]
pub(super) fn peer_closed_distinguishes_an_open_client_from_a_closed_one() {
    let (mut server, mut client) = pair();
    server.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    assert!(!peer_closed(&server), "an open client is not canceled");
    client.write_all(b"x").unwrap();
    drop(client);
    let mut byte = [0];
    assert_eq!(server.peek(&mut byte).unwrap(), 1);
    assert!(!peer_closed(&server), "a pending byte is not EOF");
    server.read_exact(&mut byte).unwrap();
    assert_eq!(&byte, b"x", "the cancellation probe did not consume the byte");
    assert_eq!(server.peek(&mut byte).unwrap(), 0, "wait for the peer FIN");
    assert!(peer_closed(&server), "a closed client is observed");
}

/// A lane whose SSE stream started and then lost its commit must carry
/// exactly one status line and one typed terminal error frame — never
/// `[DONE]`, which would claim the answer committed, and never a second
/// status line.
pub(super) fn assert_one_terminal_error_frame(response: &str) {
    assert_eq!(
        response.matches("HTTP/1.1").count(),
        1,
        "a started stream gets exactly one status line: {response}"
    );
    assert!(
        !response.contains("HTTP/1.1 502"),
        "no second status line on a started stream: {response}"
    );
    assert_eq!(
        response.matches("data: {\"error\"").count(),
        1,
        "exactly one typed terminal frame: {response}"
    );
    assert!(response.contains("rank_world_error"), "{response}");
    assert!(!response.contains("[DONE]"), "{response}");
}

/// The abort publish is the seam every abort reaches. A started lane gets
/// exactly one terminal SSE error frame and a broken lane gets nothing;
/// a second publish appends no second frame, and a lane that never started
/// still gets one 502 status line rather than an SSE frame.
#[test]
pub(super) fn publish_stream_error_writes_one_terminal_frame() {
    let request = Request {
        method: "POST".into(),
        path: "/v1/chat/completions".into(),
        headers: Vec::new(),
        body: br#"{"stream":true}"#.to_vec(),
        stream: true,
        body_affinity_hash: None,
        body_content_prefixes: None,
    };
    let mut started_sink = TestSink::default();
    let mut broken_sink = TestSink::default();
    let mut fresh_sink = TestSink::default();
    let relay = |started: bool, broken: bool| LaneRelay {
        responses: Vec::new(),
        error: None,
        started,
        held_commit: Vec::new(),
        next_sequence: 0,
        broken,
        failed_frame: false,
    };
    let mut lanes = [
        StreamLane {
            client: &mut started_sink,
            request: &request,
            capture: None,
        },
        StreamLane {
            client: &mut broken_sink,
            request: &request,
            capture: None,
        },
        StreamLane {
            client: &mut fresh_sink,
            request: &request,
            capture: None,
        },
    ];
    let mut relays = [relay(true, false), relay(true, true), relay(false, false)];
    for _ in 0..2 {
        publish_stream_error(
            &mut lanes,
            &mut relays,
            "rank_world_disagrees",
            "rank 1 disagreed with rank 0",
        );
    }
    let started = String::from_utf8(started_sink.bytes()).expect("utf-8 frame");
    assert_eq!(
        started.matches("data: {\"error\"").count(),
        1,
        "exactly one terminal frame: {started}"
    );
    assert!(
        started.contains("\"type\":\"rank_world_error\""),
        "{started}"
    );
    assert!(
        started.contains("\"code\":\"rank_world_disagrees\""),
        "{started}"
    );
    assert!(!started.contains("[DONE]"), "{started}");
    assert!(
        !started.contains("HTTP/1.1"),
        "no status line on a started lane: {started}"
    );
    assert!(relays[0].failed_frame, "the frame is recorded as sent");
    assert!(broken_sink.bytes().is_empty(), "a broken lane gets nothing");
    let fresh = String::from_utf8(fresh_sink.bytes()).expect("utf-8 error");
    assert_eq!(
        fresh.matches("HTTP/1.1 502 Bad Gateway").count(),
        1,
        "one status line on a lane that never started: {fresh}"
    );
    assert!(
        !fresh.contains("data: "),
        "a lane that never started gets no SSE frame: {fresh}"
    );

    // An Anthropic lane takes that surface's framing in both states: its
    // started stream gets one named `error` event (no `[DONE]` exists
    // there), and a lane that never started gets the `{"type":"error"}`
    // body instead of the front's own envelope.
    let messages = Request {
        method: "POST".into(),
        path: "/anthropic/v1/messages".into(),
        headers: Vec::new(),
        body: br#"{"stream":true}"#.to_vec(),
        stream: true,
        body_affinity_hash: None,
        body_content_prefixes: None,
    };
    let mut messages_started = TestSink::default();
    let mut messages_fresh = TestSink::default();
    let mut messages_lanes = [
        StreamLane {
            client: &mut messages_started,
            request: &messages,
            capture: None,
        },
        StreamLane {
            client: &mut messages_fresh,
            request: &messages,
            capture: None,
        },
    ];
    let mut messages_relays = [relay(true, false), relay(false, false)];
    publish_stream_error(
        &mut messages_lanes,
        &mut messages_relays,
        "rank_world_disagrees",
        "rank 1 disagreed with rank 0",
    );
    let started = String::from_utf8(messages_started.bytes()).expect("utf-8 frame");
    assert_eq!(
        started.matches("event: error\n").count(),
        1,
        "exactly one named error event: {started}"
    );
    assert!(
        started.contains("\"type\":\"error\""),
        "the Anthropic error envelope, not the front's: {started}"
    );
    assert!(!started.contains("[DONE]"), "{started}");
    assert!(
        !started.contains("HTTP/1.1"),
        "no status line on a started lane: {started}"
    );
    let fresh = String::from_utf8(messages_fresh.bytes()).expect("utf-8 error");
    assert!(
        fresh.starts_with("HTTP/1.1 502 Bad Gateway"),
        "one status line: {fresh}"
    );
    assert!(
        fresh.contains("{\"type\":\"error\",\"error\":{\"type\":\"api_error\""),
        "the Anthropic refusal body: {fresh}"
    );
    assert!(
        !fresh.contains("rank_world_error"),
        "the front's envelope has no place on this surface: {fresh}"
    );
}

/// The abort publish is the streaming lane's retryable seam. Before this
/// change an unstarted lane got `502` with no retry header; it now gets
/// `503` + `Retry-After: 1` in its own envelope, while a started lane keeps
/// exactly one terminal error frame (never a second status line).
#[test]
pub(super) fn an_aborted_stream_lane_is_retryable_before_it_starts() {
    let request = Request {
        method: "POST".into(),
        path: "/v1/chat/completions".into(),
        headers: Vec::new(),
        body: br#"{"stream":true}"#.to_vec(),
        stream: true,
        body_affinity_hash: None,
        body_content_prefixes: None,
    };
    let relay = |started: bool| LaneRelay {
        responses: Vec::new(),
        error: None,
        started,
        held_commit: Vec::new(),
        next_sequence: 0,
        broken: false,
        failed_frame: false,
    };
    let mut started_sink = TestSink::default();
    let mut fresh_sink = TestSink::default();
    let mut lanes = [
        StreamLane {
            client: &mut started_sink,
            request: &request,
            capture: None,
        },
        StreamLane {
            client: &mut fresh_sink,
            request: &request,
            capture: None,
        },
    ];
    let mut relays = [relay(true), relay(false)];
    publish_aborted_stream_error(
        &mut lanes,
        &mut relays,
        "rank_world_aborted",
        "rank 1 did not answer",
    );
    let started = String::from_utf8(started_sink.bytes()).expect("utf-8 frame");
    assert_eq!(
        started.matches("data: {\"error\"").count(),
        1,
        "one terminal frame: {started}"
    );
    assert!(
        !started.contains("HTTP/1.1"),
        "no second status line on a started lane: {started}"
    );
    let fresh = String::from_utf8(fresh_sink.bytes()).expect("utf-8 error");
    assert_retryable_abort(&fresh);
    assert!(fresh.contains("\"code\":\"rank_world_aborted\""), "{fresh}");

    // The Anthropic lane keeps its own envelope and the same retry signal.
    let messages = Request {
        method: "POST".into(),
        path: "/v1/messages".into(),
        headers: Vec::new(),
        body: br#"{"stream":true}"#.to_vec(),
        stream: true,
        body_affinity_hash: None,
        body_content_prefixes: None,
    };
    let mut messages_sink = TestSink::default();
    let mut messages_lanes = [StreamLane {
        client: &mut messages_sink,
        request: &messages,
        capture: None,
    }];
    let mut messages_relays = [relay(false)];
    publish_aborted_stream_error(
        &mut messages_lanes,
        &mut messages_relays,
        "rank_world_aborted",
        "rank 1 did not answer",
    );
    let fresh = String::from_utf8(messages_sink.bytes()).expect("utf-8 error");
    assert_retryable_abort(&fresh);
    assert!(
        fresh.contains("{\"type\":\"error\",\"error\":{\"type\":\"api_error\""),
        "the Anthropic envelope: {fresh}"
    );
}

/// The world front's drain over real sockets, against a mock rank
/// (david/ember#998). The world front owns the gate: the admin route needs
/// a configured bearer token, a draining world refuses a new generation with
/// `503 server_draining` and `Retry-After` before any rank sees it, and
/// `/health` still relays to the ranks so the draining `503` keeps their
/// merged fields beside `"state":"draining"`.
#[test]
pub(super) fn a_draining_world_front_refuses_new_lanes_and_relays_health() {
    if !crate::serve::shutdown::test_clock::isolated_drain_test() {
        return;
    }
    const DRAIN_SECS: u64 = 3600;
    static PENDING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static DRAIN: crate::serve::drain::Drain = crate::serve::drain::Drain::new(&PENDING);
    DRAIN.register_gauge(Arc::new(std::sync::atomic::AtomicU64::new(1)));
    DRAIN.configure(Duration::from_secs(DRAIN_SECS));
    DRAIN.set_keys(Arc::new(crate::serve::api_keys::ApiKeys::from_plain("k-1")));
    let world = RankWorld::new(world_gpus(1)).unwrap();
    world.use_drain(&DRAIN);
    let (rank, seen) = recording_rank("{\"status\":\"ok\"}", "aa");
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let address = listener.local_addr().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    {
        let world = Arc::clone(&world);
        std::thread::spawn(move || {
            accept_loop(
                listener,
                vec![rank],
                world,
                IncomingSink::Unbounded(tx),
                None,
                Arc::new(AcceptedConnections::default()),
            )
        });
    }
    let exchange = |request: &str| {
        let mut client = TcpStream::connect(address).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        client.write_all(request.as_bytes()).unwrap();
        let mut raw = Vec::new();
        client.read_to_end(&mut raw).unwrap();
        let raw = String::from_utf8_lossy(&raw).into_owned();
        let (head, body) = raw.split_once("\r\n\r\n").expect("a head block");
        (head.to_string(), body.to_string())
    };
    let retry_after = |head: &str| {
        head.lines().find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.eq_ignore_ascii_case("retry-after")
                .then(|| value.trim().parse::<u64>().expect("seconds"))
        })
    };
    let health = "GET /health HTTP/1.1\r\nHost: test\r\nConnection: close\r\n\r\n";

    let (head, body) = exchange(health);
    assert!(head.starts_with("HTTP/1.1 200"), "{head}");
    let serving: serde_json::Value = serde_json::from_str(&body).expect("health JSON");
    assert_eq!(
        serving["status"], "ok",
        "the ranks' field is relayed: {body}"
    );
    assert_eq!(serving["state"], "serving");
    assert_eq!(serving["active_requests"], 1);
    assert_eq!(retry_after(&head), None);

    let admin = |authorization: &str| {
        exchange(&format!(
            "POST /admin/drain HTTP/1.1\r\nHost: test\r\n{authorization}\
             Content-Length: 0\r\nConnection: close\r\n\r\n"
        ))
    };
    let (head, _) = admin("Authorization: Bearer k-2\r\n");
    assert!(head.starts_with("HTTP/1.1 401"), "{head}");
    assert!(!DRAIN.draining(), "a refused admin call must not drain");
    let (head, body) = admin("Authorization: Bearer k-1\r\n");
    assert!(head.starts_with("HTTP/1.1 202"), "{head}");
    let accepted: serde_json::Value = serde_json::from_str(&body).expect("admin JSON");
    assert_eq!(accepted["state"], "draining");
    assert_eq!(accepted["retry_after_s"], DRAIN_SECS);

    let generation = "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    let (head, body) = exchange(&format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{generation}",
        generation.len()
    ));
    assert!(head.starts_with("HTTP/1.1 503"), "{head}");
    assert_eq!(retry_after(&head), Some(DRAIN_SECS), "{head}");
    let refusal: serde_json::Value = serde_json::from_str(&body).expect("refusal JSON");
    assert_eq!(
        refusal["error"]["code"],
        crate::serve::drain::CODE,
        "{body}"
    );
    // `exchange` read through EOF: the worker no longer owns this client,
    // so it cannot subsequently hand the lane to the cohort queue.
    assert!(
        matches!(rx.try_recv(), Err(std::sync::mpsc::TryRecvError::Empty)),
        "a refused lane must never reach the cohort queue"
    );

    let (head, body) = exchange(health);
    assert!(head.starts_with("HTTP/1.1 503"), "{head}");
    assert_eq!(retry_after(&head), Some(DRAIN_SECS), "{head}");
    let draining: serde_json::Value = serde_json::from_str(&body).expect("health JSON");
    assert_eq!(draining["retry_after_s"], DRAIN_SECS, "{body}");
    assert_eq!(
        draining["status"], "ok",
        "the ranks still serve admitted lanes: {body}"
    );
    assert_eq!(draining["state"], "draining", "{body}");
    assert_eq!(
        draining["error"]["code"],
        crate::serve::drain::CODE,
        "{body}"
    );
    assert_eq!(draining["active_requests"], 1);
    assert!(
        seen.lock()
            .unwrap()
            .iter()
            .all(|body| !body.contains("messages")),
        "no rank saw the refused generation"
    );
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

/// W43: a lane the front accepted but had not put in a cohort gets a typed
/// answer when the world aborts, not a bare FIN.
///
/// Before this change the abort branches of `run_wave` and `run_continuous`
/// returned without touching `deferred` or the accept channel: the queues were
/// dropped and each client's read ended at EOF with no status line. The abort
/// drain answers both queues with the dispatched-lane contract (`502
/// rank_world_aborted` and the reason), in each route's own envelope.
#[test]
pub(super) fn an_aborted_world_answers_queued_lanes_typed_per_envelope() {
    let reason = "rank 2: wave 7 failed: fake rank failure";
    let (plain, plain_sink) = incoming("/v1/completions");
    let (messages, messages_sink) = incoming("/v1/messages");
    let mut deferred = std::collections::VecDeque::from([plain]);
    let (tx, rx) = std::sync::mpsc::sync_channel(4);
    tx.send(messages).expect("queue one lane");
    drop(tx);

    assert_eq!(drain_aborted_lanes(&mut deferred, &rx, reason), 2);
    assert!(deferred.is_empty());

    let plain = String::from_utf8(plain_sink.bytes()).expect("plain lane bytes");
    assert_retryable_abort(&plain);
    let (_, body) = plain.split_once("\r\n\r\n").expect("plain head");
    let refusal: serde_json::Value = serde_json::from_str(body).expect("plain JSON");
    assert_eq!(refusal["error"]["code"], "rank_world_aborted", "{body}");
    assert_eq!(refusal["error"]["message"], reason, "{body}");

    let messages = String::from_utf8(messages_sink.bytes()).expect("messages lane bytes");
    assert_retryable_abort(&messages);
    let (_, body) = messages.split_once("\r\n\r\n").expect("messages head");
    let refusal: serde_json::Value = serde_json::from_str(body).expect("messages JSON");
    assert_eq!(refusal["type"], "error", "{body}");
    assert_eq!(refusal["error"]["message"], reason, "{body}");
    assert!(
        refusal["error"].get("code").is_none(),
        "the Anthropic envelope has no wire code: {body}"
    );
    assert!(
        !messages.contains("rank_world_error"),
        "the front's envelope has no place on this surface: {messages}"
    );
}

#[test]
fn split_sse_blocks_publish_complete_frames_and_hold_the_dispatchable_suffix() {
    let frames: &[&[u8]] = &[
        b"event: response.output_text.delta\ndata: {\"delta\":\"x\"}\n\n",
        b"event: response.function_call_arguments.delta\ndata: {\"delta\":\"{}\"}\n\n",
        b"event: response.function_call_arguments.done\ndata: {}\n\n",
        b"event: response.completed\ndata: {}\n\n",
        b"data: ignored after commit\n\n",
    ];
    let raw = frames.concat();
    let first_end = frames[0].len();
    let second_end = first_end + frames[1].len();
    for width in 1..=raw.len() {
        let mut client = Vec::new();
        let mut held = Vec::new();
        let (mut pos, mut seen, mut seq) = (0, false, 0);
        let mut read = 0;
        for chunk in raw.chunks(width) {
            read += chunk.len();
            pos += drain_sse_blocks(
                &raw[pos..read],
                chunk.len(),
                &mut client,
                StreamCommit::Responses,
                &mut held,
                &mut seen,
                &mut seq,
            )
            .unwrap();
            let sent = if read >= second_end {
                second_end
            } else if read >= first_end {
                first_end
            } else {
                0
            };
            assert_eq!(client, raw[..sent], "width={width} read={read}");
        }
        assert!(seen);
        assert_eq!(seq, 2);
        assert_eq!(held, frames[2..4].concat());
        assert_eq!(pos, raw.len());
    }
}

#[test]
pub(super) fn relay_lane_poll_forwards_sse_and_cancels_stalled_peers_immediately() {
    assert!(header_is_event_stream(
        "HTTP/1.1 200 OK\r\ncontent-type: Text/Event-Stream; charset=utf-8\r\n"
    ));
    assert!(!header_is_event_stream(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
    ));
    assert_eq!(find_double_newline(b"a\nb\n\nc"), Some(3));
    assert_eq!(find_double_newline(b"\n\n"), Some(0));
    assert_eq!(find_double_newline(b"a\nb\n"), None);

    // 4-rank SSE relay forwards rank 0 live, holds [DONE], and collects all 4 responses.
    let raw = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n{}",
        SSE_FRAMES
    );
    let raw_bytes = Arc::new(raw.into_bytes());
    let mut streams = Vec::with_capacity(4);
    let mut writers = Vec::with_capacity(4);
    for _ in 0..4 {
        let (mut tx, rx) = pair();
        let payload = Arc::clone(&raw_bytes);
        writers.push(std::thread::spawn(move || {
            let mid = payload.len() / 2;
            tx.write_all(&payload[..mid]).unwrap();
            tx.write_all(&payload[mid..]).unwrap();
        }));
        streams.push(rx);
    }
    let mut client = Vec::new();
    let relay = relay_lane(
        streams,
        &[18080, 18081, 18082, 18083],
        Some(StreamCommit::Done),
        true,
        &mut client,
    );
    for w in writers {
        w.join().unwrap();
    }
    assert!(relay.error.is_none(), "{:?}", relay.error);
    assert!(relay.started);
    assert!(!relay.broken);
    assert_eq!(relay.responses.len(), 4);
    assert_eq!(relay.held_commit, b"data: [DONE]\n\n");
    let mut full = client;
    full.extend_from_slice(&relay.held_commit);
    assert_eq!(full, *raw_bytes);

    // Keep every rank open: a broken client must close even the silent peers
    // without a rank response, rank timeout, or peer-initiated shutdown.
    struct BrokenClient;
    impl Write for BrokenClient {
        fn write(&mut self, _buf: &[u8]) -> std::io::Result<usize> {
            Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "client gone",
            ))
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut streams = Vec::with_capacity(4);
    let mut hold_peers = Vec::new();
    let (mut tx0, rx0) = pair();
    tx0.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
        .unwrap();
    streams.push(rx0);
    hold_peers.push(tx0);
    for _ in 1..4 {
        let (tx, rx) = pair();
        hold_peers.push(tx);
        streams.push(rx);
    }
    let cancel = std::thread::spawn(move || {
        relay_lane(
            streams,
            &[18080, 18081, 18082, 18083],
            Some(StreamCommit::Done),
            true,
            &mut BrokenClient,
        )
    });
    for (rank, peer) in hold_peers.iter_mut().enumerate() {
        peer.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        assert_eq!(peer.read(&mut [0]).unwrap(), 0, "rank {rank} must see EOF");
    }
    assert!(cancel.join().unwrap().broken);
}

/// Under a cold-arrival burst of 128+ simultaneous connections, the bounded
/// `AcceptedConnections` pool must never spawn more than `max_workers` threads,
/// must complete every queued task, and must join all workers on `stop()`.
#[test]
pub(super) fn accepted_connections_bounds_worker_threads_under_burst_and_drains_cleanly() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let connections = AcceptedConnections::with_max_workers(4);
    let completed = Arc::new(AtomicUsize::new(0));
    let max_active = Arc::new(AtomicUsize::new(0));
    let active = Arc::new(AtomicUsize::new(0));

    for _ in 0..128 {
        let completed = Arc::clone(&completed);
        let max_active = Arc::clone(&max_active);
        let active = Arc::clone(&active);
        connections.spawn(move || {
            let now = active.fetch_add(1, Ordering::SeqCst) + 1;
            max_active.fetch_max(now, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(1));
            active.fetch_sub(1, Ordering::SeqCst);
            completed.fetch_add(1, Ordering::SeqCst);
        });
    }

    let deadline = Instant::now() + Duration::from_secs(10);
    while completed.load(Ordering::SeqCst) < 128 && Instant::now() < deadline {
        assert!(
            connections.worker_counts().0 <= 4,
            "spawned workers exceeded cap: {:?}",
            connections.worker_counts()
        );
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(completed.load(Ordering::SeqCst), 128);
    assert!(
        max_active.load(Ordering::SeqCst) <= 4,
        "concurrent active workers exceeded cap: {}",
        max_active.load(Ordering::SeqCst)
    );
    assert!(connections.worker_counts().0 <= 4);
    connections.stop();
    assert_eq!(connections.worker_counts(), (0, 0));

    // Also verify default production cap under a 256-task burst.
    let prod = AcceptedConnections::default();
    let prod_done = Arc::new(AtomicUsize::new(0));
    for _ in 0..256 {
        let done = Arc::clone(&prod_done);
        prod.spawn(move || {
            std::thread::sleep(Duration::from_millis(1));
            done.fetch_add(1, Ordering::SeqCst);
        });
    }
    let deadline = Instant::now() + Duration::from_secs(10);
    while prod_done.load(Ordering::SeqCst) < 256 && Instant::now() < deadline {
        assert!(
            prod.worker_counts().0 <= MAX_ACCEPT_WORKERS,
            "default pool exceeded MAX_ACCEPT_WORKERS ({MAX_ACCEPT_WORKERS}): {:?}",
            prod.worker_counts()
        );
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(prod_done.load(Ordering::SeqCst), 256);
    assert!(prod.worker_counts().0 <= MAX_ACCEPT_WORKERS);
    prod.stop();
    assert_eq!(prod.worker_counts(), (0, 0));
}

/// Under a bounded accept pool (`max_workers = 2`) with both silent connects
/// and stalled-mid-body clients overflowing into the pending queue, stopping
/// the front after a world abort must wake every active AND queued socket via
/// `SHUT_RD`, answer each client with `503 rank_world_aborted`, and join every
/// pool worker promptly without waiting on the 60 s client read timeout.
#[test]
pub(super) fn stopping_the_front_wakes_active_and_queued_silent_and_stalled_accept_clients() {
    let world = RankWorld::new(world_gpus(1)).unwrap();
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let address = listener.local_addr().unwrap();

    // Two stalled-mid-body clients + two silent-connect clients (> max_workers=2).
    let mut clients = Vec::new();
    for i in 0..4 {
        let mut client = TcpStream::connect(address).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        if i % 2 == 0 {
            client
                .write_all(
                    b"POST /v1/completions HTTP/1.1\r\nHost: test\r\nContent-Length: 4\r\n\r\n",
                )
                .unwrap();
        }
        clients.push(client);
    }

    let (tx, _rx) = std::sync::mpsc::channel();
    let connections = Arc::new(AcceptedConnections::with_max_workers(2));
    let heads = Arc::new(HeadArrivals::default());
    let front = {
        let world = Arc::clone(&world);
        let connections = Arc::clone(&connections);
        let heads = Arc::clone(&heads);
        std::thread::spawn(move || {
            accept_loop(
                listener,
                Vec::new(),
                world,
                IncomingSink::Unbounded(tx),
                Some(heads),
                connections,
            )
        })
    };

    // Wait until accept_loop has tracked all 4 sockets (2 active workers + 2 queued).
    let deadline = Instant::now() + Duration::from_secs(5);
    while connections
        .open
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .len()
        < 4
    {
        assert!(Instant::now() < deadline, "accept_loop did not track all 4 clients");
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(
        connections.worker_counts().0 <= 2,
        "pool exceeded max_workers=2: {:?}",
        connections.worker_counts()
    );

    let stop_start = Instant::now();
    world.abort(0, "bounded accept pool stop test");
    front.join().expect("accept loop joins on abort");
    connections.stop();
    assert!(
        stop_start.elapsed() < Duration::from_secs(5),
        "bounded accept pool stop stalled: {:?}",
        stop_start.elapsed()
    );
    assert_eq!(connections.worker_counts(), (0, 0));
    assert_eq!(heads.outstanding(), 0);
    for (idx, mut client) in clients.into_iter().enumerate() {
        let mut response = String::new();
        client.read_to_string(&mut response).unwrap();
        assert!(
            response.starts_with("HTTP/1.1 503 ") && response.contains("rank_world_aborted"),
            "client {idx} unexpected response: {response:?}"
        );
    }
}

/// On Linux, 64 simultaneous slow-loris connections (32 silent TCP connects +
/// 32 stalled-mid-body POSTs, exceeding `max_workers = 4` by 16x) must sit in
/// the single `world-accept-io` epoll reader without consuming `AcceptPool`
/// worker threads or head-of-line blocking `/health` or complete generation
/// requests.
#[cfg(target_os = "linux")]
#[test]
pub(super) fn slow_loris_clients_do_not_block_health_or_generation_admission() {
    let world = RankWorld::new(world_gpus(1)).unwrap();
    let rank_listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let rank_port = rank_listener.local_addr().unwrap().port();
    let rank_server = std::thread::spawn(move || {
        let (mut sock, _) = rank_listener.accept().unwrap();
        sock.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let req = read_request(&mut sock).unwrap();
        assert_eq!(req.path, "/health");
        let body = r#"{"status":"ok","ready":true,"graphs_seeded":1,"graphs_lazy":0}"#;
        let reply = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        sock.write_all(reply.as_bytes()).unwrap();
    });

    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let address = listener.local_addr().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    let connections = Arc::new(AcceptedConnections::with_max_workers(4));
    let heads = Arc::new(HeadArrivals::default());
    let front = {
        let world = Arc::clone(&world);
        let connections = Arc::clone(&connections);
        let heads = Arc::clone(&heads);
        std::thread::spawn(move || {
            accept_loop(
                listener,
                vec![rank_port],
                world,
                IncomingSink::Unbounded(tx),
                Some(heads),
                connections,
            )
        })
    };

    // Park 64 slow-loris clients (32 silent + 32 stalled mid-body) >> max_workers=4.
    let mut stalled = Vec::with_capacity(64);
    for i in 0..64 {
        let mut client = TcpStream::connect(address).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        if i % 2 == 0 {
            client
                .write_all(
                    b"POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\nContent-Length: 16\r\n\r\n{",
                )
                .unwrap();
        }
        stalled.push(client);
    }

    let deadline = Instant::now() + Duration::from_secs(5);
    while connections
        .open
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .len()
        < 64
    {
        assert!(Instant::now() < deadline, "accept_loop did not track 64 slow-loris clients");
        std::thread::sleep(Duration::from_millis(1));
    }

    // 1. `/health` must answer promptly while all 64 slow-loris sockets are parked.
    let health_start = Instant::now();
    let mut health_client = TcpStream::connect(address).unwrap();
    health_client
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    health_client
        .write_all(b"GET /health HTTP/1.1\r\nHost: test\r\nConnection: close\r\n\r\n")
        .unwrap();
    let mut health_resp = String::new();
    health_client.read_to_string(&mut health_resp).unwrap();
    assert!(
        health_resp.starts_with("HTTP/1.1 200 OK"),
        "health blocked or failed under 64 slow-loris clients: {health_resp:?}"
    );
    assert!(
        health_start.elapsed() < Duration::from_secs(2),
        "health latency stalled behind slow-loris clients: {:?}",
        health_start.elapsed()
    );

    // 2. A complete generation request must reach `IncomingSink` immediately too.
    let gen_start = Instant::now();
    let mut gen_client = TcpStream::connect(address).unwrap();
    let payload = r#"{"messages":[{"role":"user","content":"fast"}],"stream":true}"#;
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\nContent-Length: {}\r\n\r\n{payload}",
        payload.len()
    );
    gen_client.write_all(req.as_bytes()).unwrap();
    let incoming = rx.recv_timeout(Duration::from_secs(2)).expect("generation request admitted");
    assert_eq!(incoming.request.body, payload.as_bytes());
    assert!(
        gen_start.elapsed() < Duration::from_secs(2),
        "generation admission stalled behind slow-loris clients: {:?}",
        gen_start.elapsed()
    );
    drop(incoming);
    drop(gen_client);

    // Thread count stays O(1): 1 `world-accept-io` + at most `max_workers=4` pool threads.
    assert!(
        connections.worker_counts().0 <= 5,
        "accept threads exceeded O(1) bound: {:?}",
        connections.worker_counts()
    );

    rank_server.join().unwrap();
    world.abort(0, "slow-loris cleanup");
    front.join().expect("accept loop joins on abort");
    connections.stop();
    assert_eq!(connections.worker_counts(), (0, 0));
    assert_eq!(heads.outstanding(), 0);
    drop(stalled);
}
