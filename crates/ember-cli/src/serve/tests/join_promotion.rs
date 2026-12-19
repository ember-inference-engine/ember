//! Rehoming a failed wave's announced join cohorts (#998 item 5).
//!
//! A wholly unadopted join cohort is still the request the front wrote: its
//! lanes are in every rank's admission queue and no rank launched or answered
//! them. The failed wave promotes it to the next initial wave; these tests pin
//! the rank-side requeue and the front-side reclassification. The four-rank
//! end-to-end proof lives in `serve/tests/survive_wave.rs`.

use super::admission::queued_test_job;
use super::join::{join_prompt, join_restore_serving, pre_admit_join};
use super::*;

/// A failed wave hands its promoted cohort's held jobs and prepared proposal
/// back to the admission queue before the abort answers them. The proposal's
/// staged slot/pages are released by the conversion, the original wave tag and
/// arrival stamp survive, and a non-promoted held lane stays for the abort.
#[test]
fn a_failed_wave_requeues_promoted_held_and_prepared_jobs() {
    const PAGE: usize = 16;
    let (body, _ids) = join_prompt(PAGE);
    let mut serving = join_restore_serving(PAGE);
    serving.max_batch = 3;
    serving.kv_pool = Some(ember_core::PagePool::new(256));
    serving.join_preadmit = true;
    pre_admit_join(&mut serving, &body);
    let prepared_at = serving.prepared_joins[0].enqueued_at;

    let (promoted_server, _promoted_client) = pair();
    let promoted_at = std::time::Instant::now();
    let (other_server, _other_client) = pair();
    let mut held = std::collections::VecDeque::from([
        Job {
            stream: promoted_server.stream,
            request: Some((
                "POST".to_string(),
                "/v1/chat/completions".to_string(),
                body.clone(),
                String::new(),
            )),
            enqueued_at: promoted_at,
            wave: Some(WaveTag {
                id: 2,
                lane: 0,
                lanes: 1,
            }),
            wave_checked: true,
            permit: None,
        },
        Job {
            stream: other_server.stream,
            request: Some((
                "POST".to_string(),
                "/v1/chat/completions".to_string(),
                body.clone(),
                String::new(),
            )),
            enqueued_at: std::time::Instant::now(),
            wave: Some(WaveTag {
                id: 3,
                lane: 0,
                lanes: 1,
            }),
            wave_checked: true,
            permit: None,
        },
    ]);
    let mut queue = crate::admission::Queue::new();
    serving.requeue_promoted(
        &mut held,
        &std::collections::BTreeSet::from([2]),
        &mut queue,
    );
    assert!(
        serving.prepared_joins.is_empty(),
        "the proposal was requeued"
    );
    assert_eq!(held.len(), 1, "the non-promoted lane stays for the abort");
    assert_eq!(held[0].wave.expect("tagged").id, 3);
    assert_eq!(queue.len(), 2, "held and prepared rows are both queued");
    let mut requeued = Vec::new();
    while let Some((at, job)) = queue.pop_front() {
        requeued.push((at, job.wave.expect("tagged")));
    }
    assert!(
        requeued.iter().all(|(_, tag)| tag.id == 2),
        "only the promoted cohort is requeued: {requeued:?}"
    );
    assert!(
        requeued.iter().any(|(at, _)| *at == prepared_at),
        "the proposal keeps its original arrival stamp"
    );
    assert!(
        requeued.iter().any(|(at, _)| *at == promoted_at),
        "the held row keeps its original arrival stamp"
    );
    // The proposal's lease and staged rung were released by the conversion:
    // no prepared entry survives to be retired a second time.
    assert!(
        serving.prefix_hook.metrics().open_tickets <= 1,
        "at most the test fixture's own ticket remains open"
    );
}

/// The preferred initial wave wins even when an older tagged group is queued,
/// returns `Short` while lanes are missing, and a complete group comes back in
/// lane order. This is the single rule that keeps every rank on the same
/// promoted cohort.
#[test]
fn the_preferred_initial_wave_is_taken_before_an_older_tagged_group() {
    let base = std::time::Instant::now();
    let mut queue = crate::admission::Queue::new();
    queued_test_job(
        &mut queue,
        base,
        "/v1/chat/completions",
        Some(WaveTag {
            id: 70,
            lane: 0,
            lanes: 1,
        }),
    );
    queued_test_job(
        &mut queue,
        base + std::time::Duration::from_micros(10),
        "/v1/chat/completions",
        Some(WaveTag {
            id: 71,
            lane: 1,
            lanes: 2,
        }),
    );
    // Preferred wave 71 is one lane short: the older complete wave 70 must not
    // be taken in its place.
    match take_queued_wave_preferred(&mut queue, Some((71, 2)))
        .expect("a preferred wave is announced")
    {
        QueuedWave::Short { tag, present, .. } => {
            assert_eq!(tag.id, 71);
            assert_eq!(present, 1);
        }
        other => panic!("expected a short preferred wave, got {other:?}"),
    }
    assert_eq!(
        queue.oldest_matching(|job| job.wave).map(|(_, tag)| tag.id),
        Some(70),
        "the older group is untouched while the preferred wave is short"
    );
    queued_test_job(
        &mut queue,
        base + std::time::Duration::from_micros(20),
        "/v1/chat/completions",
        Some(WaveTag {
            id: 71,
            lane: 0,
            lanes: 2,
        }),
    );
    match take_queued_wave_preferred(&mut queue, Some((71, 2)))
        .expect("the preferred wave is complete")
    {
        QueuedWave::Complete { tag, jobs, .. } => {
            assert_eq!(tag.id, 71);
            assert_eq!(
                jobs.iter()
                    .map(|job| job.wave.expect("tagged").lane)
                    .collect::<Vec<_>>(),
                vec![0, 1],
                "the preferred cohort is dispatched in lane order"
            );
        }
        other => panic!("expected the preferred complete wave, got {other:?}"),
    }
    match take_queued_wave_preferred(&mut queue, None).expect("the older wave remains") {
        QueuedWave::Complete { tag, .. } => assert_eq!(tag.id, 70),
        other => panic!("expected the older complete wave, got {other:?}"),
    }
}
