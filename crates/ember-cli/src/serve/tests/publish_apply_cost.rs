//! The four-lane apply clock over the real gb202 contract rows.
//!
//! `[ batch ] spec round ... apply_us` is the whole post-launch tail: the four
//! lanes' `apply_mtp_outcome` (append and publish) plus the round bookkeeping.
//! The publication part is pinned byte-for-byte in `publish_buffer`; this
//! ignored harness prints the production tail so a CPU change can be priced
//! before a GPU boot.
use super::*;
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// `cargo test --release --bin ember -- --ignored --nocapture four_lane_spec_apply_cost`
#[test]
#[ignore = "receipt harness; run with --release --ignored --nocapture"]
fn four_lane_spec_apply_cost() {
    let tokenizer = wire_tokenizer();
    let drafts: Vec<u32> = [1u32, 2, 3, 4, 5, 6, 1].to_vec();
    let mut fixtures = Vec::new();
    for slot in 0..4i64 {
        let (mut live, device, plan) = mtp_advanced_live(8, 1, 1_000_000, &[]);
        live.streaming = true;
        live.slot = slot;
        live.state_slot = slot + 1;
        let (conn, client) = pair();
        live.sink = LaneSink::new(conn).at_slot(slot);
        let record = Arc::new(Mutex::new(Vec::new()));
        let sink_record = Arc::clone(&record);
        // The harness runs rounds back to back; a wide queue keeps the clock
        // from measuring its own back-pressure (production publishes one frame
        // per lane per decode round).
        live.sink
            .set_writer(StreamOut::spawn_with(512, move |frame: &[u8]| {
                sink_record
                    .lock()
                    .expect("the test records the frame")
                    .extend_from_slice(frame);
                Ok(())
            }));
        fixtures.push((live, device, plan, client, record));
    }
    let mut metrics = Metrics::default();
    let mut samples = Vec::new();
    for round in 0..80usize {
        let mut elapsed = std::time::Duration::ZERO;
        for (live, device, plan, _client, _record) in fixtures.iter_mut() {
            let graph = plan.named.graph;
            let limits = live.mtp.as_ref().expect("the gb202 sidecar").limits.clone();
            let record = device.round(&graph, &limits, &drafts, 7, 1);
            let outcome = live
                .mtp
                .as_mut()
                .expect("the gb202 sidecar")
                .commit(&graph, graph.width, &record, 1)
                .expect("the real contract round commits");
            let started = Instant::now();
            apply_mtp_outcome(
                live,
                &outcome,
                &tokenizer,
                &mut metrics,
                round as i64,
                &plan.named.name,
            )
            .expect("the four-lane tail applies");
            elapsed += started.elapsed();
        }
        if round >= 20 {
            samples.push(elapsed.as_nanos() as u64);
        }
    }
    samples.sort_unstable();
    println!(
        "four-lane apply (gb202 contracts): n={} p50 {:.1} us, p90 {:.1} us",
        samples.len(),
        samples[samples.len() / 2] as f64 / 1000.0,
        samples[samples.len() * 9 / 10] as f64 / 1000.0
    );
}
