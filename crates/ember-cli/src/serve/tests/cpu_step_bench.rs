//! Steady dense decode on four CPU replay ranks, from step plan through SSE enqueue.
//! Excludes admission, prefill, device work and network I/O. Allocations are summed
//! across rank threads, not writer threads; time is the slowest rank's wall time.
//!
//! `cargo test --release -p ember-cli --bin ember cpu_step_bench -- --ignored --nocapture`

use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::alloc_probe::count_allocations;
use super::publication::{sse_content, sse_frames};
use super::*;
use crate::serve::sim4::sim::{sim_serving, SimConfig};
use crate::serve::sim4::{self, with_hooks, Hooks};

const RANKS: usize = 4;
const WIDTHS: [usize; 3] = [1, 8, 32];
const WARMUP: usize = 64;
const STEPS: usize = 256;
const SINK_FRAMES: usize = WARMUP + 2 * STEPS + 64;

fn boundary(
    serving: &mut Serving,
    lives: &mut Vec<Live>,
    joining: &mut Vec<Live>,
    step: &mut u64,
    width: usize,
) -> anyhow::Result<usize> {
    let plan =
        serving.submit_step_plan(lives, &[], *step, false, &std::collections::BTreeSet::new())?;
    anyhow::ensure!(
        plan.cover.len() == 1
            && plan.cover[0].width == width
            && plan.cover[0].slots.iter().copied().eq(0..width as i64),
        "step {step}: no exact {width}-lane cover"
    );
    anyhow::ensure!(
        plan.lanes.iter().copied().eq(0..width as i64),
        "step {step}: lanes"
    );
    serving.apply_planned_refusals(&plan, lives.as_mut_slice(), joining.as_mut_slice());
    let mut first_error = None;
    serving.retire_planned_lanes(lives, &mut first_error, &plan);
    serving.retire_planned_lanes(joining, &mut first_error, &plan);
    if let Some(error) = first_error {
        return Err(error);
    }
    let done = serving.decode_step_ready(lives, *step as i64)?;
    anyhow::ensure!(done.is_empty(), "step {step}: a lane finished");
    anyhow::ensure!(lives.len() == width, "step {step}: width {}", lives.len());
    *step = step.saturating_add(1);
    Ok(1)
}

type Sink = Arc<Mutex<Vec<u8>>>;
type Lanes = (Vec<Live>, Vec<Sink>, Vec<std::net::TcpStream>);

fn lanes(width: usize) -> Lanes {
    let stamp = RequestStamp::from_headers("X-Ember-Request-Stamp: 1.abcdef\n");
    let mut lives = Vec::with_capacity(width);
    let mut buffers = Vec::with_capacity(width);
    let mut clients = Vec::with_capacity(width);
    for slot in 0..width {
        let (mut conn, client) = pair();
        conn.deferred = Some(Vec::new());
        let mut lane = test_live(conn);
        let slot = slot as i64;
        lane.sink.set_slot(slot);
        lane.slot = slot;
        lane.state_slot = slot + 1;
        lane.budget = u32::MAX;
        lane.pending = i64::from(sim4::decode_token(slot, 0));
        lane.stamp = stamp.clone();
        lane.chunk = ChunkMeta::stamped("test-model", &lane.stamp);
        let buffer = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&buffer);
        lane.sink
            .set_writer(StreamOut::spawn_with(SINK_FRAMES, move |frame| {
                sink.lock()
                    .expect("lane stream buffer")
                    .extend_from_slice(frame);
                Ok(())
            }));
        lives.push(lane);
        buffers.push(buffer);
        clients.push(client);
    }
    (lives, buffers, clients)
}

fn run_rank(
    rank: usize,
    width: usize,
    world: &Arc<crate::rank_group::RankWorld>,
) -> anyhow::Result<(u64, u64, usize)> {
    let hooks = Hooks {
        world: Arc::clone(world),
        rank,
        ordinal: 0,
        launches: Arc::new(Mutex::new(Vec::new())),
        prefill_delay: Duration::ZERO,
        decode_delay: Arc::new(|_| Duration::ZERO),
        refuse_next_state: std::cell::Cell::new(false),
        perturbation: None,
        perturb_calls: std::cell::Cell::new(0),
        perturb_fired: Arc::new(AtomicBool::new(false)),
    };
    with_hooks(hooks, || -> anyhow::Result<(u64, u64, usize)> {
        let mut serving = sim_serving(&SimConfig::default(), rank, world);
        serving.begin_wave(1);
        let (mut lives, buffers, _clients) = lanes(width);
        start_batch_streams(&mut lives, Duration::ZERO);
        let mut joining = Vec::new();
        let mut step = 0u64;
        let mut warm = 0usize;
        let mut timed = 0usize;
        let mut alloc = 0u64;
        let mut allocated_steps = 0usize;
        let mut wall_ns = 0u64;
        sim4::with_quiet_launches(|| -> anyhow::Result<()> {
            for _ in 0..WARMUP {
                warm += boundary(&mut serving, &mut lives, &mut joining, &mut step, width)?;
            }
            let started = Instant::now();
            for _ in 0..STEPS {
                timed += boundary(&mut serving, &mut lives, &mut joining, &mut step, width)?;
            }
            wall_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            for _ in 0..STEPS {
                let (count, decoded) = count_allocations(|| {
                    boundary(&mut serving, &mut lives, &mut joining, &mut step, width)
                });
                alloc = alloc.saturating_add(count.allocations);
                allocated_steps += decoded?;
            }
            anyhow::ensure!(
                timed == allocated_steps,
                "timed {timed} steps but allocated {allocated_steps}"
            );
            let total = warm + timed + allocated_steps;
            let mut texts = Vec::with_capacity(width);
            let mut headers = Vec::with_capacity(width);
            for lane in &lives {
                anyhow::ensure!(
                    lane.steps as usize == total
                        && lane.generated == total
                        && lane.out.len() == total,
                    "lane {} advanced {}/{}/{} for {total}",
                    lane.slot,
                    lane.steps,
                    lane.generated,
                    lane.out.len()
                );
                for (index, token) in lane.out.iter().copied().enumerate() {
                    anyhow::ensure!(
                        token == sim4::decode_token(lane.slot, index),
                        "lane {} token {index} is {token}",
                        lane.slot
                    );
                }
                texts.push(serving.tokenizer.decode_visible(&lane.out)?);
                headers.push(
                    lane.sink
                        .deferred_bytes()
                        .ok_or_else(|| anyhow::anyhow!("lane {} has no SSE header", lane.slot))?
                        .to_vec(),
                );
            }
            drop(lives);
            for ((index, buffer), header) in buffers.iter().enumerate().zip(headers) {
                let body = buffer.lock().expect("lane stream buffer");
                let mut reply = String::from_utf8(header).expect("SSE header is UTF-8");
                reply.push_str(std::str::from_utf8(&body).expect("SSE body is UTF-8"));
                anyhow::ensure!(
                    reply.starts_with("HTTP/1.1 200 OK\r\n")
                        && reply.contains("Content-Type: text/event-stream"),
                    "lane {index}: response is not an SSE stream"
                );
                let frames = sse_frames(&reply);
                anyhow::ensure!(
                    frames.len() == total,
                    "lane {index}: {} frames for {total}",
                    frames.len()
                );
                anyhow::ensure!(
                    sse_content(&frames) == texts[index],
                    "lane {index}: streamed text differs"
                );
            }
            Ok(())
        })?;
        Ok((wall_ns, alloc, timed))
    })
}

fn run_width(width: usize) -> anyhow::Result<(u64, u64, usize)> {
    let world = crate::rank_group::RankWorld::with_gate_timeout(
        (0..RANKS).map(|rank| rank as i32).collect(),
        Duration::from_secs(10),
    )?;
    let mut handles = Vec::new();
    for rank in 0..RANKS {
        let world = Arc::clone(&world);
        handles.push(std::thread::spawn(move || run_rank(rank, width, &world)));
    }
    let mut results = Vec::new();
    for handle in handles {
        results.push(handle.join().expect("rank thread panicked")?);
    }
    let steps = results[0].2;
    anyhow::ensure!(results.iter().all(|result| result.2 == steps));
    let wall_ns = results.iter().map(|result| result.0).max().unwrap_or(0);
    let alloc = results.iter().map(|result| result.1).sum();
    Ok((wall_ns, alloc, steps))
}

#[test]
#[ignore = "opt-in CPU host-step benchmark; see the module command"]
fn cpu_step_bench() {
    println!(
        "# step = one decode_step_ready per rank; width = active lanes per rank; \
         ns_step = slowest rank wall / step; alloc_step = four ranks' summed allocator calls / step"
    );
    for width in WIDTHS {
        let (wall_ns, alloc, steps) =
            run_width(width).unwrap_or_else(|error| panic!("width {width}: {error:#}"));
        println!(
            "width,{width},ranks,{RANKS},steps,{steps},wall_ns,{wall_ns},ns_step,{:.1},alloc_step,{:.2}",
            wall_ns as f64 / steps as f64,
            alloc as f64 / steps as f64
        );
    }
}
