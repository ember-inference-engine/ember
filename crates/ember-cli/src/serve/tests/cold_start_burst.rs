//! Price cold-start fanout, including the first real request in both arms.
//! Counts host-planned token positions, not launches or elapsed device time.
use super::exact_continue_ladder::{admit_turn, boot_for, finish_turn, SEEDED};
use super::*;
use crate::serve::agent_conformance::trace_bodies;

fn admit_burst(serving: &mut Serving, pool: &PagePool, inputs: &[ChatInput]) -> usize {
    // Nobody in the burst can read a checkpoint from an unfinished sibling.
    let width = inputs.len();
    let admissions: Vec<_> = inputs
        .iter()
        .map(|input| admit_turn(serving, input, &input.ids, width).expect("admit first turn"))
        .collect();
    inputs
        .iter()
        .zip(admissions)
        .map(|(input, admission)| {
            let result = finish_turn(
                serving, pool, input, &input.ids, admission, true, None, false, width,
            );
            input.ids.len() - result.cached
        })
        .sum()
}

#[test]
#[ignore = "CPU cache experiment on recorded first turns; run with --nocapture"]
fn recorded_cold_start_burst() {
    let (frontend, _) = boot_for(true, true, true);
    let inputs: Vec<_> = SEEDED[..32]
        .iter()
        .map(|id| {
            let body = trace_bodies(id).remove(0);
            chat_input(
                &frontend,
                frontend.tokenizer.as_ref(),
                &body,
                "/v1/chat/completions",
            )
            .expect("recorded start renders and tokenizes")
        })
        .collect();
    for width in [1, 4, 8, 16, 32] {
        let burst = &inputs[..width];
        let (mut direct, pool) = boot_for(true, true, true);
        let cold = admit_burst(&mut direct, &pool, burst);
        let (mut lead, pool) = boot_for(true, true, true);
        let first = admit_burst(&mut lead, &pool, &burst[..1]);
        let rest = admit_burst(&mut lead, &pool, &burst[1..]);
        let head = burst[0].session_boundary;
        let matches = burst[1..]
            .iter()
            .filter(|input| input.ids.starts_with(&burst[0].ids[..head]))
            .count();
        assert_eq!(cold, burst.iter().map(|i| i.ids.len()).sum::<usize>());
        assert_eq!(cold - first - rest, matches * head);
        eprintln!("C{width} cold={cold} lead_first={first} rest={rest} head={head} peers_restored={matches}");
    }
}

/// With and without a resident head, time only the publication sweeps *after*
/// the first eligible boundary. No device or decode time is included.
#[test]
#[ignore = "CPU replay of post-prefill boundaries; run with --nocapture"]
fn recorded_burst_publication_boundaries() {
    let (frontend, _) = boot_for(true, true, true);
    let inputs: Vec<_> = SEEDED[..32]
        .iter()
        .map(|id| {
            chat_input(
                &frontend,
                frontend.tokenizer.as_ref(),
                &trace_bodies(id)[0],
                "/v1/chat/completions",
            )
            .unwrap()
        })
        .collect();
    for width in [1, 4, 8, 16, 32] {
        for warm in [false, true] {
            price_boundaries(&inputs[..width], warm);
        }
    }
}

fn price_boundaries(inputs: &[ChatInput], warm: bool) {
    let width = inputs.len();
    let (mut serving, pool) = boot_for(true, true, true);
    let head = inputs[0].session_boundary;
    if warm {
        admit_burst(&mut serving, &pool, &inputs[..1]);
    }
    let mut lives = Vec::new();
    for (slot, input) in inputs.iter().enumerate() {
        let admission = admit_turn(&mut serving, input, &input.ids, width).unwrap();
        let restored = admission.resume.prefix_len;
        assert_eq!(restored, if warm { head } else { 0 });
        let exact = serving.keeps_exact_end(
            input.exact_end_ok,
            input.shared_head,
            input.session_boundary,
            restored,
        );
        let mut lane = test_live(pair().0);
        lane.cache_boundary = serving.mtp_store_boundary(
            input.ids.len(),
            input.session_boundary,
            restored,
            serving.prefix_exact(exact),
        );
        lane.session_boundary = input.session_boundary;
        lane.reasoning_expected = input.reasoning_expected;
        lane.state_arm = StateArm::Speculative;
        lane.resume = admission.resume;
        lane.prefix_ticket = admission.ticket;
        lane.ids = input.ids.clone();
        lane.slot = slot as i64;
        if warm {
            lane.pages.extend_from_slice(&serving.cached[0].pages);
        }
        let pages = input.ids.len().div_ceil(128) + 1 - lane.pages.len();
        let lease = pool.lease(pages).unwrap();
        lane.pages.extend(lease.pages().iter().map(|&p| p as i32));
        lane.pool_lease = Some(lease);
        lives.push(lane);
    }
    serving.publish_early_prefill_prefixes(&mut lives);
    let published = lives
        .iter()
        .filter(|l| l.early_prefix_slot.is_some())
        .count();
    let suppressions = |s: &Serving| {
        s.metrics
            .session_store_suppressed
            .get("equal_span")
            .copied()
            .unwrap_or(0)
    };
    let initial = suppressions(&serving);
    if !warm {
        assert_eq!(published, 1);
        assert_eq!(initial as usize, width - 1);
    }
    let start = std::time::Instant::now();
    for _ in 0..32 {
        serving.publish_early_prefill_prefixes(std::hint::black_box(&mut lives));
    }
    let elapsed = start.elapsed();
    eprintln!(
        "C{width} warm={warm} head={head} published={published} boundaries=32 \
         duplicate_stores={} elapsed_ns={}",
        suppressions(&serving) - initial,
        elapsed.as_nanos()
    );
    for lane in &mut lives {
        serving.publish_lane_prefix(lane);
    }
    assert!(serving
        .cached
        .iter()
        .all(|e| !e.in_use && e.shared_readers == 0));
    assert!(serving.reserved_snapshots.is_empty());
}
