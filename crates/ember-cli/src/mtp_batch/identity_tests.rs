//! CPU identity for the packed speculative commit.
//!
//! The pure property is already in `ember_core::mtp::round`. This is its
//! four-lane host wrapper: four distinct target streams carry accepted
//! prefixes of 0, 2, all 7, and 5, and `commit_lanes` must publish each lane's
//! own dense greedy prefix plus correction, never a sibling's.
//!
//! Assumes the verifier supplies the target logits. Only the separate C4
//! device run can check whether the captured graph produces identical token IDs.

use super::tests::{lane, layout, record_table};
use super::*;

const PACKED: &str = "packed-speculative4x8-drafts7-tokens32";
const VOCAB: u32 = 64;

fn logits_row(token: u32) -> Vec<f32> {
    assert!(token < VOCAB);
    let mut row = vec![0.0f32; VOCAB as usize];
    row[token as usize] = 1.0;
    row
}

fn refs(rows: &[Vec<f32>]) -> Vec<&[f32]> {
    rows.iter().map(Vec::as_slice).collect()
}

/// The lane's dense greedy token at each absolute position after the
/// admission token. The per-lane offset makes every lane's stream distinct.
fn target_stream(lane: usize) -> Vec<u32> {
    let mut target = vec![1 + lane as u32];
    for position in 1..16usize {
        target.push((position as u32 * 37 + lane as u32 * 19 + 11) % (VOCAB - 1) + 1);
    }
    target
}

/// A wrong draft at the rejection depth. It is not the target id and it is a
/// legal vocabulary id.
fn wrong_draft(target: u32, lane: usize) -> u32 {
    (target + 1 + lane as u32) % VOCAB
}

#[test]
fn a_packed_four_lane_commit_publishes_each_lanes_dense_greedy_prefix() {
    let catalog = crate::mtp_serve::packed_device_catalog(&[PACKED]);
    let named = catalog.graphs()[0].clone();
    assert_eq!(named.graph.batch, 4);
    let policy = crate::mtp_serve::VerificationPolicy {
        draft_tokens: 7,
        adaptive: true,
        max_verification_tokens: 128,
        alpha: 1.0,
    };
    let costs = crate::mtp_serve::RoundCosts::default();
    let slots = [2usize, 0, 3, 1];
    let accepted_want = [0usize, 2, 7, 5];

    let mut lanes = Vec::with_capacity(4);
    let mut devices = Vec::with_capacity(4);
    let mut targets = Vec::with_capacity(4);
    for index in 0..4usize {
        let prompt = 17 + 9 * index;
        let (host, device) = lane(7 + index as i64, prompt, 1 + index as u32, 32, 512)
            .expect("the synthetic lane admits");
        lanes.push(host);
        devices.push(device);
        targets.push(target_stream(index));
    }
    for left in 0..4 {
        for right in left + 1..4 {
            assert_ne!(
                targets[left][1], targets[right][1],
                "lanes {left} and {right} share a target prefix"
            );
        }
    }

    let plan = catalog
        .plan_with_costs(&lanes, &policy, &costs)
        .expect("the packed four-lane plan");
    assert_eq!(plan.named.name, PACKED);
    assert_eq!(plan.submitted.len(), 4, "the mask submitted every lane");
    for &index in &plan.submitted {
        plan.named.apply_commit_lag(&mut lanes[index].limits);
        assert_eq!(plan.lengths[index], Some(8));
    }

    let layout = layout();
    let mut records: Vec<Option<Record>> = vec![None, None, None, None];
    for &index in &plan.submitted {
        let target = &targets[index];
        let accepted = accepted_want[index];
        // Seven drafts; the first `accepted` agree with the target and the
        // next one (if any) is the correction that stops the walk.
        let drafts: Vec<u32> = (0..7)
            .map(|depth| match depth.cmp(&accepted) {
                std::cmp::Ordering::Less => target[1 + depth],
                std::cmp::Ordering::Equal => wrong_draft(target[1 + depth], index),
                std::cmp::Ordering::Greater => target[1 + depth],
            })
            .collect();
        let draft_rows: Vec<Vec<f32>> = drafts.iter().map(|&token| logits_row(token)).collect();
        assert_eq!(
            ember_core::mtp::round::propose(&refs(&draft_rows)).expect("the staged proposal"),
            drafts
        );
        let verify_rows: Vec<Vec<f32>> =
            (0..=7).map(|depth| logits_row(target[1 + depth])).collect();
        let acceptance = ember_core::mtp::round::accept(&drafts, &refs(&verify_rows))
            .expect("the staged verification");
        assert_eq!(acceptance.accepted, accepted, "lane {index}");
        assert_eq!(
            acceptance.committed,
            target[1..1 + acceptance.committed.len()].to_vec(),
            "lane {index}: acceptance is not the target prefix"
        );

        let device = &mut devices[index];
        device.lag_tokens = lanes[index].limits.lag_tokens;
        assert_eq!(device.generated, lanes[index].lane.generated);
        assert_eq!(Some(device.pending), lanes[index].lane.pending);
        let sample = *acceptance
            .committed
            .last()
            .expect("one correction or bonus");
        let record = device.round(
            &named.graph,
            &lanes[index].limits,
            &drafts,
            acceptance.accepted,
            sample,
        );
        assert_eq!(record.accepted, accepted);
        assert_eq!(
            record.vector().to_vec(),
            acceptance
                .committed
                .iter()
                .map(|&token| i64::from(token))
                .collect::<Vec<_>>()
        );
        records[index] = Some(record);
    }

    let rows: Vec<(usize, usize, Record)> = records
        .iter()
        .enumerate()
        .filter_map(|(index, record)| {
            record
                .as_ref()
                .map(|record| (0, slots[index], record.clone()))
        })
        .collect();
    let table = record_table(&layout, &rows);
    let wave_records = WaveRecords::new(layout, &table);
    let wave: Vec<WaveLane<'_>> = (0..4)
        .map(|index| match &records[index] {
            Some(record) => WaveLane::submitted(0, slots[index], record.sampled),
            None => WaveLane::finished(),
        })
        .collect();
    let commits = commit_lanes(&plan, &mut lanes, &wave, &wave_records)
        .expect("the packed four-lane wave commits");

    for index in 0..4 {
        let LaneCommit::Committed(outcome) = &commits[index] else {
            panic!("lane {index} refused: {:?}", commits[index]);
        };
        let dense = targets[index][1..1 + accepted_want[index] + 1].to_vec();
        assert_eq!(
            outcome.publish.published, dense,
            "lane {index}: packed commit is not its dense greedy prefix"
        );
        assert_eq!(outcome.publish.accepted, accepted_want[index]);
        let mut want = vec![targets[index][0]];
        want.extend_from_slice(&dense);
        assert_eq!(lanes[index].lane.text, want);
    }
}
