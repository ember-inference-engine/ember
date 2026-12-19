//! CPU-only receipt for stamped TP4 DeepSeek chat preparation. Run the same
//! ignored test on both revisions in release mode. Ranks execute serially:
//! timings measure host work, not parallel latency or serving throughput.
use super::*;
use sha2::{Digest, Sha256};
use std::time::Instant;

#[test]
#[ignore = "release timing on recorded agent starts and returns; no device"]
fn recorded_batch_prep_cost() {
    const PATH: &str = "/v1/chat/completions";
    let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).unwrap();
    let (mut serving, _) = agent_conformance::trace_serving_at_dsv41(128);
    serving.world = true;
    serving.test_world = Some(Arc::clone(&world));
    serving.prompt_tokens = world.prompt_tokens();
    let (mut conn, _client) = pair();
    let sessions: Vec<_> = (1..=64)
        .filter_map(|n| {
            let mut turns = agent_conformance::trace_bodies(&format!("real-{n:02}")).into_iter();
            Some([turns.next()?, turns.next()?].map(|body| {
                let bytes = serde_json::to_vec(&body).unwrap();
                let mut controls = body;
                controls.as_object_mut().unwrap().shift_remove("messages");
                (bytes, controls)
            }))
        })
        .take(32)
        .collect();
    assert_eq!(sessions.len(), 32);
    for width in [1, 4, 8, 16, 32] {
        let mut samples = Vec::new();
        let mut expected_digest = None;
        for pass in 0..8 {
            *serving.prompt_tokens.lock().unwrap() = Default::default();
            let (mut prepare, mut consume) = (Duration::ZERO, Duration::ZERO);
            let (mut allocations, mut bytes) = (0, 0);
            let mut digest = Sha256::new();
            for turn in 0..2 {
                let rows: Vec<_> = sessions[..width]
                    .iter()
                    .enumerate()
                    .map(|(i, session)| {
                        let (body, controls) = &session[turn];
                        let stamp = turn * width + i;
                        (
                            format!("X-Ember-Request-Stamp: 1.{stamp:x}\r\n"),
                            body,
                            controls,
                        )
                    })
                    .collect();
                // A single admitted row is not pre-sharded: its first rank
                // prepares locally and publishes for the other three. Larger
                // groups run each owner's shard, then admit in lane order.
                if width > 1 {
                    let start = Instant::now();
                    for rank in 0..4 {
                        serving.rank = rank;
                        for (headers, body, _) in rows.iter().skip(rank).step_by(4) {
                            pre_prepare_batch_lane_for_cache(&serving, "POST", PATH, body, headers);
                        }
                    }
                    prepare += start.elapsed();
                }
                let mut lanes: [Vec<BatchLane>; 4] =
                    std::array::from_fn(|_| Vec::with_capacity(width));
                let mut materialize = || {
                    for (rank, lanes) in lanes.iter_mut().enumerate() {
                        serving.rank = rank;
                        for (headers, body, _) in &rows {
                            lanes.push(
                                prepare_batch_lane(&mut serving, &mut conn, headers, body, PATH)
                                    .unwrap(),
                            );
                        }
                    }
                };
                if pass == 0 {
                    let (counts, ()) = alloc_probe::count_allocations(materialize);
                    allocations += counts.allocations;
                    bytes += counts.bytes;
                } else {
                    let start = Instant::now();
                    materialize();
                    consume += start.elapsed();
                }
                for (i, (_, _, controls)) in rows.iter().enumerate() {
                    let first = &lanes[0][i].input;
                    for rank in &lanes {
                        let lane = &rank[i];
                        assert_eq!(lane.req.as_ref(), *controls);
                        assert_eq!(lane.input.ids, first.ids);
                        assert!(Arc::ptr_eq(&lane.input.ids, &first.ids));
                        assert_eq!(lane.input.session_boundary, first.session_boundary);
                        // Every rank must see the exact schemas that determine
                        // native argument coercion, not just the same tokens.
                        let schemas = lane
                            .input
                            .native
                            .as_ref()
                            .unwrap()
                            .schemas
                            .as_ref()
                            .unwrap();
                        for tool in controls["tools"].as_array().unwrap() {
                            let function = &tool["function"];
                            assert_eq!(
                                &schemas[function["name"].as_str().unwrap()],
                                &function["parameters"]
                            );
                        }
                    }
                    digest.update(serde_json::to_vec(controls).unwrap());
                    digest.update(first.session_boundary.to_le_bytes());
                    for id in first.ids.iter() {
                        digest.update(id.to_le_bytes());
                    }
                }
            }
            let hash = hex::encode(digest.finalize());
            if pass == 0 {
                println!("width={width} turns={} ranks=4 consume_allocations={allocations} consume_bytes={bytes} digest={hash}", width * 2);
                expected_digest = Some(hash);
            } else {
                assert_eq!(Some(hash), expected_digest);
                samples.push((consume.as_micros(), (prepare + consume).as_micros()));
            }
        }
        samples.sort_unstable_by_key(|s| s.0);
        let consume = samples[samples.len() / 2].0;
        samples.sort_unstable_by_key(|s| s.1);
        println!(
            "width={width} consume_us={consume} prep_plus_consume_us={}",
            samples[samples.len() / 2].1
        );
    }
}

/// Two CPU intervals, not a wall-time simulation: the owner prepares the shard;
/// each of four ranks builds its chain under a distinct modeled weight domain.
/// Seed both caches with the preceding request, not a repeat of the timed body.
#[test]
#[ignore = "release CPU receipt for recorded multi-turn shard preparation"]
fn recorded_return_shard_cost() {
    const PATH: &str = "/v1/chat/completions";
    let (mut serving, _) = exact_continue_ladder::boot_for(true, true, true);
    serving.world = true;
    let (reference, _) = exact_continue_ladder::boot_for(true, true, true);
    for (trace, turn) in [("real-01", 1), ("real-34", 3), ("real-06-k", 12)] {
        let turns = agent_conformance::trace_bodies(trace);
        let prev = serde_json::to_vec(&turns[turn - 1]).unwrap();
        let next = serde_json::to_vec(&turns[turn]).unwrap();
        let expected = chat_input(&reference, &reference.tokenizer, &turns[turn], PATH).unwrap();
        let mut controls = turns[turn].clone();
        controls.as_object_mut().unwrap().shift_remove("messages");
        let mut samples = Vec::new();
        let mut chain_samples = Vec::new();
        for pass in 0..8 {
            let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).unwrap();
            serving.test_world = Some(Arc::clone(&world));
            serving.prompt_tokens = world.prompt_tokens();
            for (i, body) in [&prev, &next].into_iter().enumerate() {
                let headers = format!("X-Ember-Request-Stamp: 1.{:x}\r\n", 2 * pass + i);
                let stamp = RequestStamp::from_headers(&headers).witness_key().unwrap();
                let prepare =
                    || pre_prepare_batch_lane_for_cache(&serving, "POST", PATH, body, &headers);
                if i == 0 {
                    prepare();
                } else if pass == 0 {
                    let (counts, ()) = alloc_probe::count_allocations(prepare);
                    println!("{trace} turn={turn} body_bytes={} ids={} allocations={} requested_bytes={}",
                        next.len(), expected.ids.len(), counts.allocations, counts.bytes);
                } else {
                    let start = Instant::now();
                    prepare();
                    samples.push(start.elapsed().as_micros());
                }
                let mut chain_time = Duration::ZERO;
                let mut hashed = 0;
                for rank in 0..4_u8 {
                    let crate::rank_group::BatchPrepTicket::Hit(prep) =
                        world.batch_prep().acquire((stamp.clone(), PATH.to_owned()))
                    else {
                        panic!("recorded shard did not publish");
                    };
                    let domain = [rank; 32];
                    let start = Instant::now();
                    let chain = serving.prompt_tokens.lock().unwrap().chain_for(
                        &prep.input.ids,
                        128,
                        domain,
                    );
                    chain_time += start.elapsed();
                    hashed += chain.hashed_blocks();
                    if pass == 0 {
                        let full =
                            crate::session_cache::BlockChain::new(128, domain, &prep.input.ids);
                        assert_eq!(chain.hashes(), full.hashes());
                        assert_eq!(chain.tokens(), full.tokens());
                    }
                    if i == 1 {
                        assert_eq!(prep.input.ids, expected.ids);
                        assert_eq!(prep.input.session_boundary, expected.session_boundary);
                        assert_eq!(prep.req.as_ref(), &controls);
                    }
                }
                if i == 1 {
                    if pass == 0 {
                        println!("{trace} turn={turn} tp4_hashed_blocks={hashed}");
                    } else {
                        chain_samples.push(chain_time.as_micros());
                    }
                }
            }
        }
        samples.sort_unstable();
        chain_samples.sort_unstable();
        println!(
            "{trace} turn={turn} shard_us={samples:?} median_us={} tp4_chain_us={chain_samples:?} median_us={}",
            samples[3], chain_samples[3],
        );
    }
}

/// Four independent rank owners preparing distinct recorded requests, sharing
/// the world's token/render cache. Run alone in release mode with
/// EMBER_TOKENIZER_THREADS=1 so thread CPU covers the whole BPE operation.
/// Set EMBER_AGENT_PREP_TOKENIZER to replay with the package's tokenizer JSON.
#[cfg(target_os = "linux")]
#[test]
#[ignore = "four-worker CPU chat_input replay; no device"]
fn recorded_parallel_chat_prep() {
    use crate::prompt_token_cache::PromptTokenCache;
    use std::sync::mpsc;

    fn cpu() -> Duration {
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: ts is writable for one timespec.
        let rc = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
        assert_eq!(rc, 0);
        Duration::new(ts.tv_sec as u64, ts.tv_nsec as u32)
    }

    fn parse(s: &Serving, body: &serde_json::Value) -> ChatInput {
        chat_input(s, &s.tokenizer, body, "/v1/chat/completions").unwrap()
    }

    let bodies = ["real-01", "real-03", "real-05", "real-09"].map(|id| {
        let mut turns = agent_conformance::trace_bodies(id).into_iter();
        [turns.next().unwrap(), turns.next().unwrap()]
    });
    let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).unwrap();
    let cache = world.prompt_tokens();
    let (mut owner, _) = exact_continue_ladder::boot_for(true, true, true);
    if let Some(path) = std::env::var_os("EMBER_AGENT_PREP_TOKENIZER") {
        let bytes = std::fs::read(path).expect("read the requested package tokenizer");
        owner.tokenizer = Arc::new(
            ember_core::tokenizer::Tokenizer::from_json(&bytes).expect("package tokenizer"),
        );
    }
    owner.prompt_tokens = Arc::clone(&cache);
    let expected = bodies.each_ref().map(|turns| {
        turns.each_ref().map(|body| {
            *cache.lock().unwrap() = PromptTokenCache::for_world(4);
            let input = parse(&owner, body);
            (
                input.ids,
                input.session_boundary,
                input.shared_head,
                input.exact_end_ok,
            )
        })
    });
    // One stable cross-revision fingerprint, including the boundaries. The
    // workers also compare every ID against the isolated cold parse below.
    let mut digest = Sha256::new();
    for (ids, boundary, head, exact) in expected.iter().flatten() {
        digest.update((ids.len() as u64).to_le_bytes());
        for id in ids.iter() {
            digest.update(id.to_le_bytes());
        }
        digest.update((*boundary as u64).to_le_bytes());
        digest.update([*head as u8, *exact as u8]);
    }
    println!("parallel_chat_prep fixture_sha256={:x}", digest.finalize());

    std::thread::scope(|scope| {
        let mut workers = Vec::new();
        for turns in &bodies {
            let (send_job, jobs) = mpsc::channel::<usize>();
            let (done, results) = mpsc::channel();
            let (ready, initialized) = mpsc::channel();
            let shared = Arc::clone(&cache);
            let tokenizer = Arc::clone(&owner.tokenizer);
            scope.spawn(move || {
                let (mut serving, _) = exact_continue_ladder::boot_for(true, true, true);
                serving.tokenizer = tokenizer;
                serving.prompt_tokens = shared;
                ready.send(()).unwrap();
                for turn in jobs {
                    let before = cpu();
                    let input = parse(&serving, &turns[turn]);
                    let end = Instant::now();
                    let work = cpu() - before;
                    done.send((
                        end,
                        work,
                        (
                            input.ids,
                            input.session_boundary,
                            input.shared_head,
                            input.exact_end_ok,
                        ),
                    ))
                    .unwrap();
                }
            });
            initialized.recv().unwrap();
            workers.push((send_job, results));
        }

        for (turn, mode) in [(0, "cold_starts"), (1, "seeded_returns")] {
            let mut samples = Vec::new();
            for pass in 0..6 {
                *cache.lock().unwrap() = PromptTokenCache::for_world(4);
                if turn == 1 {
                    for session in &bodies {
                        parse(&owner, &session[0]);
                    }
                }
                let before = cache.lock().unwrap().stats();
                let start = Instant::now();
                for (job, _) in &workers {
                    job.send(turn).unwrap();
                }
                let mut end = start;
                let mut work = Duration::ZERO;
                let outputs: Vec<_> = workers.iter().map(|(_, rx)| rx.recv().unwrap()).collect();
                for ((finished, thread_cpu, actual), reference) in
                    outputs.into_iter().zip(&expected)
                {
                    end = end.max(finished);
                    work += thread_cpu;
                    assert_eq!(actual, reference[turn]);
                }
                let after = cache.lock().unwrap().stats();
                let hits = after.hits - before.hits;
                let misses = after.misses - before.misses;
                assert_eq!(hits + misses, 4);
                if turn == 1 {
                    assert_eq!(hits, 4, "every return has its own preceding turn");
                }
                if pass != 0 {
                    let wall = end - start;
                    samples.push((wall, work));
                    println!("parallel_chat_prep {mode} pass={pass} wall_us={} worker_cpu_us={} hits={hits} misses={misses} encoded={} reused={}",
                        wall.as_micros(), work.as_micros(), after.encoded_tokens - before.encoded_tokens,
                        after.reused_tokens - before.reused_tokens);
                }
            }
            samples.sort_unstable_by_key(|s| s.0);
            let median_wall = samples[2].0;
            samples.sort_unstable_by_key(|s| s.1);
            println!(
                "parallel_chat_prep {mode} workers=4 median_wall_us={} median_worker_cpu_us={}",
                median_wall.as_micros(),
                samples[2].1.as_micros()
            );
        }
    });
}
