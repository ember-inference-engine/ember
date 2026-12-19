//! The C4/C1 agent schedule replay on a continuation boot.
use super::recipe::omp_input;
use super::trace::assert_trace_checkpoints_restorable;
use super::*;

// ---------------------------------------------------------------------------
// Agent schedule fixtures: the C4/C1 trace replay on a continuation boot.
// ---------------------------------------------------------------------------

/// The trace fixture on an `--mtp` boot: continuation namespace, a restore
/// graph and the page pool.
pub(crate) fn trace_serving_mtp(page: usize, capacity_pages: u64) -> (Serving, PagePool) {
    let (mut serving, _) = trace_serving(page);
    serving.mtp = true;
    let boot = serving.prefix_boot.as_mut().expect("trace boot");
    boot.namespace = crate::serve::cache::cache_namespace(&boot.namespace, ContinuationMode::Mtp);
    boot.mode = ContinuationMode::Mtp;
    boot.capacity_pages = Some(capacity_pages);
    serving
        .contracts
        .model
        .graphs
        .push(ember_core::GraphContract {
            pending_token: None,
            name: "restore1".to_string(),
            kind: crate::contract_stage::kind::RESTORE,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: Vec::new(),
        });
    let pool = PagePool::new(16_384);
    serving.kv_pool = Some(pool.clone());
    (serving, pool)
}

pub(crate) fn finish_repro_turn(
    serving: &mut Serving,
    pool: &PagePool,
    prompt: &TracePrompt,
    admission: PrefixAdmission,
    arm: StateArm,
    dense_structural: bool,
) -> (usize, bool) {
    let page = serving.page_tokens.max(1);
    let total = page_count_for(page, prompt.ids.len(), TRACE_BUDGET);
    let restored = admission.resume.prefix_len;
    if restored == 0 {
        let mut lease = pool.lease(total).expect("the prompt window");
        let pages: Vec<i32> = lease.pages().iter().map(|id| *id as i32).collect();
        let stored = serving.prefix_store_with_dense(
            &prompt.ids,
            prompt.boundary,
            prompt.boundary,
            true,
            admission.resume.snapshot_slot,
            admission.resume.page_base,
            &pages,
            Some(&mut lease),
            total,
            arm,
            &[],
            false,
            dense_structural,
        );
        serving.prefix_finish_miss(admission.ticket, stored, admission.resume.snapshot_slot);
        (0, stored)
    } else {
        let restored_pages = restored / page;
        let mut lease = pool
            .lease(total - restored_pages)
            .expect("the turn's suffix pages");
        let source = serving
            .cached
            .iter()
            .find(|entry| entry.slot == admission.resume.prefix_slot)
            .expect("the admitted hit's source is resident")
            .pages
            .clone();
        let mut lane_pages = source;
        lane_pages.extend(lease.pages().iter().map(|id| *id as i32));
        serving.prefix_finish_hit_session_with_dense(
            admission.ticket,
            restored,
            admission.resume.prefix_slot,
            admission.resume.snapshot_slot,
            &prompt.ids,
            prompt.boundary,
            prompt.boundary,
            &lane_pages,
            Some(&mut lease),
            true,
            false,
            arm,
            dense_structural,
        );
        (restored, true)
    }
}

pub(crate) fn repro_admit(
    serving: &mut Serving,
    prompt: &TracePrompt,
    cohort: usize,
) -> PrefixAdmission {
    serving
        .prefix_admit_with_cohort(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            &prompt.ids,
            TRACE_BUDGET,
            false,
            true,
            &[],
            false,
            PrefixOwnership::Single,
            0,
            true,
            cohort,
        )
        .unwrap_or_else(|PrefixNoRow| panic!("the trace turn is admitted"))
}

#[derive(Clone, Debug)]
pub(crate) struct ReproRow {
    pub(crate) label: String,
    pub(crate) prompt: usize,
    pub(crate) cached: usize,
    pub(crate) hit: bool,
}

/// Every committed trace id, in `index.json` order. The index is the pool's
/// own record, so a second recording batch is replayed without editing this
/// test.
pub(crate) fn trace_pool_ids() -> Vec<String> {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tools/agent-replay/traces/index.json");
    let bytes =
        std::fs::read(&path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    let index: Value = serde_json::from_slice(&bytes)
        .unwrap_or_else(|error| panic!("parse {}: {error}", path.display()));
    index["traces"]
        .as_array()
        .unwrap_or_else(|| panic!("{}: traces", path.display()))
        .iter()
        .map(|trace| {
            trace["id"]
                .as_str()
                .unwrap_or_else(|| panic!("{}: trace id", path.display()))
                .to_string()
        })
        .collect()
}

/// One replayed turn of a concurrent session: what the admission restored and
/// the boundary the cache stored for the session.
#[derive(Clone, Debug)]
pub(crate) struct ReproTurn {
    pub(crate) lane: usize,
    pub(crate) turn: usize,
    pub(crate) prompt: usize,
    pub(crate) boundary: usize,
    pub(crate) cached: usize,
}

/// Replay `prompts` as concurrent sessions: every active lane admits its turn
/// before any lane finishes it, exactly as a wave of lanes does on a server.
pub(crate) fn repro_sessions_pass(
    serving: &mut Serving,
    pool: &PagePool,
    prompts: &[Vec<TracePrompt>],
) -> Vec<ReproTurn> {
    let rounds = prompts.iter().map(Vec::len).max().unwrap_or(0);
    let mut turns = Vec::new();
    for round in 0..rounds {
        let active: Vec<usize> = (0..prompts.len())
            .filter(|lane| round < prompts[*lane].len())
            .collect();
        let cohort = active.len();
        let mut admitted = Vec::new();
        for &lane in &active {
            let admission = repro_admit(serving, &prompts[lane][round], cohort);
            admitted.push((lane, admission));
        }
        for (lane, admission) in admitted {
            let prompt = &prompts[lane][round];
            let (cached, _hit) = finish_repro_turn(
                serving,
                pool,
                prompt,
                admission,
                StateArm::Dense,
                cohort > 1,
            );
            turns.push(ReproTurn {
                lane,
                turn: round,
                prompt: prompt.ids.len(),
                boundary: prompt.boundary,
                cached,
            });
        }
    }
    turns
}

/// The trace fixture at the production cache geometry: a 256-row ABI-6 ring
/// (`docs/457`), the 8 GiB / 75,403-page DSV41 pool, and the 113,920 B logical
/// page. Only the device is stubbed; admission, store, merge and eviction are
/// the serving path.
pub(crate) fn trace_serving_at_dsv41(page: usize) -> (Serving, PagePool) {
    let (mut serving, _) = trace_serving(page);
    serving.slot_hi = 256;
    serving.next_slot = 1;
    serving.backed = Some(super::BackedPages {
        pages: 75_403,
        page_bytes: 113_920,
    });
    serving
        .prefix_boot
        .as_mut()
        .expect("trace boot")
        .capacity_pages = Some(75_403);
    let pool = PagePool::new(75_403);
    serving.kv_pool = Some(pool.clone());
    (serving, pool)
}

/// The 32-session replay: the pool's first 32 committed traces, admitted in
/// rounds with every lane's turn in flight before the first finishes.
///
/// The cache must restore each session's own previous boundary (or a longer
/// prefix another session stored) on every turn. A turn that restores less
/// re-prefills tokens the cache had already paid for: that is the L2
/// regression the ladder's `cached share` and `uncached_tokens_per_turn`
/// report.
#[test]
fn the_32_session_replay_keeps_every_returning_turn() {
    let pool_ids = trace_pool_ids();
    assert!(
        pool_ids.len() >= 32,
        "the trace pool needs 32 sessions; got {}",
        pool_ids.len()
    );
    let (tokenizer_serving, _) = trace_serving(128);
    let prompts: Vec<Vec<TracePrompt>> = pool_ids[..32]
        .iter()
        .map(|id| trace_prompts(&tokenizer_serving, id))
        .collect();
    for concurrency in [16usize, 32] {
        let (mut serving, pool) = trace_serving_at_dsv41(128);
        let sessions: Vec<Vec<TracePrompt>> = prompts[..concurrency].to_vec();
        let turns = repro_sessions_pass(&mut serving, &pool, &sessions);
        let mut previous: Vec<Option<usize>> = vec![None; concurrency];
        let mut lost = 0usize;
        let mut reprefill = 0usize;
        for turn in &turns {
            if let Some(restored) = previous[turn.lane] {
                if turn.cached < restored {
                    lost += 1;
                    reprefill += restored - turn.cached;
                }
            }
            previous[turn.lane] = Some(turn.boundary.max(turn.cached));
        }
        let metrics = serving.prefix_hook.metrics();
        assert_eq!(
            lost, 0,
            "C{concurrency}: {reprefill} tokens re-prefilled by {lost} turns whose \
             session lost its checkpoint"
        );
        assert_eq!(
            metrics.open_tickets, 0,
            "C{concurrency}: every ticket closed"
        );
        assert_eq!(
            metrics.hits + metrics.misses,
            turns.len() as u64,
            "C{concurrency}: one confirmed outcome per turn"
        );
        assert!(
            serving.cached.len() <= 256,
            "C{concurrency}: {} checkpoints exceed the 256-row ring",
            serving.cached.len()
        );
        let page = serving.page_tokens;
        let pages: u64 = serving.cached.iter().map(|entry| entry.pages(page)).sum();
        let flat: Vec<TracePrompt> = sessions.iter().flatten().cloned().collect();
        assert_trace_checkpoints_restorable(&serving, &pool, &flat);
        let prompt_tokens: u64 = turns.iter().map(|turn| turn.prompt as u64).sum();
        let cached_tokens: u64 = turns.iter().map(|turn| turn.cached as u64).sum();
        let first_prompt: u64 = turns
            .iter()
            .filter(|turn| turn.turn == 0)
            .map(|turn| turn.prompt as u64)
            .sum();
        let first_cached: u64 = turns
            .iter()
            .filter(|turn| turn.turn == 0)
            .map(|turn| turn.cached as u64)
            .sum();
        assert_eq!(cached_tokens, metrics.reused_tokens);
        println!(
            "C{concurrency}: turns={} entries={} pages={} kv_b={} row_b={} hits={} misses={} \
             cached_pct={:.1} turn1_pct={:.1} later_pct={:.1}",
            turns.len(),
            serving.cached.len(),
            pages,
            pages * 113_920,
            serving.cached.len() as u64 * 3_043_840,
            metrics.hits,
            metrics.misses,
            100.0 * cached_tokens as f64 / prompt_tokens as f64,
            100.0 * first_cached as f64 / first_prompt as f64,
            100.0 * (cached_tokens - first_cached) as f64 / (prompt_tokens - first_prompt) as f64,
        );
    }
}

/// A full snapshot ring must not evict a session's longest prefix while an
/// older turn boundary can be merged into its child.
///
/// The shape is the ladder's: 32 sessions share one system head and run
/// sixteen turns each, so 32 branches name up to 32 x 16 = 512 turn boundaries
/// against a 256-row ring. Without the interior merge the ring is full at
/// round 8 (1 head + 32 x 7 boundaries + 31 live destinations = 256 rows) and
/// the first admission reclaims a resident leaf: the branch's newest
/// checkpoint goes, then its predecessors, until the shared head itself is a
/// leaf. With the merge the ring settles at about eight boundaries per branch:
/// every branch keeps its newest boundary and the shared head, and no turn
/// re-prefills.
#[test]
fn a_full_snapshot_ring_keeps_every_sessions_longest_prefix() {
    const HEAD: usize = 4_096;
    const BRANCHES: usize = 32;
    const TURNS: usize = 16;
    let (mut serving, pool) = trace_serving_at_dsv41(128);
    let page = serving.page_tokens.max(1);
    let base = trace_prompts(&serving, "omp-01-long-tool")[0].ids[..HEAD].to_vec();
    let sessions: Vec<Vec<TracePrompt>> = (0..BRANCHES)
        .map(|branch| {
            let mut ids = base.clone();
            let mut prompts = Vec::with_capacity(TURNS);
            for turn in 0..TURNS {
                ids.extend((0..page).map(|at| 0x9000 + branch as u32 * 4096 + (at as u32 % 4096)));
                let boundary = if turn == 0 { HEAD } else { ids.len() - page };
                prompts.push(TracePrompt {
                    ids: ids.clone(),
                    boundary,
                });
            }
            prompts
        })
        .collect();
    let mut previous: Vec<Option<usize>> = vec![None; BRANCHES];
    for round in 0..TURNS {
        let mut admitted = Vec::with_capacity(BRANCHES);
        for (lane, session) in sessions.iter().enumerate() {
            let prompt = session
                .get(round)
                .expect("every branch has one prompt per turn");
            admitted.push((lane, prompt, repro_admit(&mut serving, prompt, BRANCHES)));
        }
        for (lane, prompt, admission) in admitted {
            let (cached, _hit) = finish_repro_turn(
                &mut serving,
                &pool,
                prompt,
                admission,
                StateArm::Dense,
                true,
            );
            if let Some(restored) = previous[lane] {
                assert!(
                    cached >= restored,
                    "round {round} branch {lane}: restored {cached}, lost its {restored}-token \
                     boundary to ring pressure"
                );
            }
            previous[lane] = Some(prompt.boundary);
        }
    }
    assert!(
        serving.cached.len() <= 256,
        "{} checkpoints exceed the 256-row ring",
        serving.cached.len()
    );
    assert!(
        serving.cached.iter().any(|entry| entry.key.span() == HEAD),
        "the shared {HEAD}-token head must stay resident"
    );
    for (lane, prompts) in sessions.iter().enumerate() {
        let last = prompts.last().expect("a branch has turns");
        let latest = last.boundary;
        let latest_ids = &last.ids[..latest];
        assert!(
            serving.cached.iter().any(|entry| {
                entry.key.span() == latest && entry.key.prefix.tokens.as_slice() == latest_ids
            }),
            "branch {lane}: its longest prefix ({latest}) is not resident"
        );
    }
    let metrics = serving.prefix_hook.metrics();
    println!(
        "C32x16 shared head: entries={} invalidations={} evictions={} hits={} misses={}",
        serving.cached.len(),
        metrics.invalidations,
        metrics.evictions,
        metrics.hits,
        metrics.misses,
    );
}

pub(crate) fn repro_c1_pass(
    serving: &mut Serving,
    pool: &PagePool,
    measured: bool,
    dense: &[(&str, usize)],
) -> Vec<ReproRow> {
    let mut rows = Vec::new();
    for id in TRACE_IDS {
        let prompts = trace_prompts(serving, id);
        for (turn, prompt) in prompts.iter().enumerate() {
            let arm = if dense
                .iter()
                .any(|(name, at)| *name == id && *at == turn + 1)
            {
                StateArm::Dense
            } else {
                StateArm::Speculative
            };
            let admission = repro_admit(serving, prompt, 1);
            let effective = match admission.checkpoint_arm {
                Some(StateArm::Dense) => StateArm::Dense,
                _ => arm,
            };
            let (cached, hit) =
                finish_repro_turn(serving, pool, prompt, admission, effective, false);
            if measured {
                rows.push(ReproRow {
                    label: format!("C1 {id}#t{}", turn + 1),
                    prompt: prompt.ids.len(),
                    cached,
                    hit,
                });
            }
        }
    }
    rows
}

pub(crate) fn repro_c4_pass(
    serving: &mut Serving,
    pool: &PagePool,
    measured: bool,
    dense_lone: &[(&str, usize)],
) -> Vec<ReproRow> {
    let mut rows = Vec::new();
    for wave in 0..2 {
        let ids = if wave == 0 {
            &TRACE_IDS[..4]
        } else {
            &TRACE_IDS[4..]
        };
        let prompts: Vec<Vec<TracePrompt>> =
            ids.iter().map(|id| trace_prompts(serving, id)).collect();
        let rounds = prompts.iter().map(Vec::len).max().unwrap();
        for round in 0..rounds {
            let active: Vec<usize> = (0..ids.len())
                .filter(|lane| round < prompts[*lane].len())
                .collect();
            let cohort = active.len();
            let mut admitted = Vec::new();
            for &lane in &active {
                let admission = repro_admit(serving, &prompts[lane][round], cohort);
                admitted.push((lane, admission));
            }
            for (lane, admission) in admitted {
                let prompt = &prompts[lane][round];
                let arm = if cohort > 1
                    || dense_lone
                        .iter()
                        .any(|(name, at)| *name == ids[lane] && *at == round + 1)
                {
                    StateArm::Dense
                } else {
                    StateArm::Speculative
                };
                let effective = match admission.checkpoint_arm {
                    Some(StateArm::Dense) => StateArm::Dense,
                    _ => arm,
                };
                let (cached, hit) =
                    finish_repro_turn(serving, pool, prompt, admission, effective, cohort > 1);
                if measured {
                    rows.push(ReproRow {
                        label: format!("C4 {}#t{}", ids[lane], round + 1),
                        prompt: prompt.ids.len(),
                        cached,
                        hit,
                    });
                }
            }
        }
    }
    rows
}

/// The warm store's first measured turn is the same as the prefill warm pass's.
///
/// The conformance replay stores each session's head checkpoint, then starts a
/// fresh serving with **only** those heads resident — the state a warm store
/// admits before its first measured turn. Both servings replay the same
/// measured turn 0; its restored span, cached share and uncached token count
/// must be identical. This test pins the cache-level claim the ladder's
/// warm-by-restore arm compares.
#[test]
fn a_warm_store_restores_each_first_measured_turns_cached_share() {
    for level in [4, 8] {
        let (mut warm, warm_pool) = trace_serving(128);
        let mut sessions: Vec<(Vec<u32>, usize, PackageIdentity, usize, usize)> = Vec::new();
        for id in TRACE_IDS.iter().take(level) {
            let prompts = trace_prompts(&warm, id);
            let prompt = &prompts[0];
            replay_trace_turn(&mut warm, &warm_pool, prompt);
            let head = warm
                .cached
                .iter()
                .filter(|entry| {
                    prompt.ids.starts_with(&entry.key.prefix.tokens)
                        && entry.key.span() <= prompt.boundary
                })
                .max_by_key(|entry| entry.key.span())
                .unwrap_or_else(|| panic!("{id}: the warm pass stored a head"));
            sessions.push((
                prompt.ids.clone(),
                prompt.boundary,
                head.key.clone(),
                head.stored_pages,
                head.page_count,
            ));
        }

        // Warm-by-prefill: the same first turn after the head is resident.
        let mut prefill_first = Vec::new();
        for (id, ids, boundary) in TRACE_IDS
            .iter()
            .take(level)
            .zip(sessions.iter())
            .map(|(id, (ids, boundary, _, _, _))| (*id, ids, *boundary))
        {
            let prompt = TracePrompt {
                ids: ids.clone(),
                boundary,
            };
            let restored = replay_trace_turn(&mut warm, &warm_pool, &prompt);
            assert!(restored > 0, "{id}: the prefill warm pass left a head");
            prefill_first.push((prompt.ids.len(), restored));
        }

        // Warm-by-restore: a fresh serving whose only entries are those heads.
        let (mut restored, restored_pool) = trace_serving(128);
        for (index, (_, _, key, pages, page_count)) in sessions.iter().enumerate() {
            let mut lease = restored_pool
                .lease(*pages)
                .expect("the head's prefix pages");
            let page_ids: Vec<i32> = lease.pages().iter().map(|id| *id as i32).collect();
            let page_base = *page_ids.first().expect("a non-empty head") as i64;
            let now_ms = restored.cache_now_ms();
            let capacity_pages = restored
                .prefix_boot
                .as_ref()
                .and_then(|boot| boot.capacity_pages);
            let mut released = Vec::new();
            let outcome = insert_prefix_releasing_at(
                &mut restored.cached,
                restored.page_tokens,
                capacity_pages,
                now_ms,
                key.clone(),
                (index + 1) as i64,
                page_base,
                page_ids,
                Some(&mut lease),
                *page_count,
                StateArm::Dense,
                &mut restored.prefix_seq,
                &mut restored.prefix_hook,
                &mut released,
            );
            assert!(
                matches!(outcome, StoreOutcome::Stored),
                "the restored head is admitted: {outcome:?}"
            );
        }
        assert_eq!(restored.cached.len(), level, "one restored head per lane");

        let mut restore_first = Vec::new();
        for (id, ids, boundary) in TRACE_IDS
            .iter()
            .take(level)
            .zip(sessions.iter())
            .map(|(id, (ids, boundary, _, _, _))| (*id, ids, *boundary))
        {
            let prompt = TracePrompt {
                ids: ids.clone(),
                boundary,
            };
            let restored = replay_trace_turn(&mut restored, &restored_pool, &prompt);
            assert!(restored > 0, "{id}: the restored head is a hit");
            restore_first.push((prompt.ids.len(), restored));
        }

        assert_eq!(prefill_first, restore_first, "C{level}: first turns differ");
        let prompt_tokens: usize = restore_first.iter().map(|(prompt, _)| prompt).sum();
        let cached_tokens: usize = restore_first.iter().map(|(_, cached)| cached).sum();
        println!(
            "C{level}: first measured turn cached {cached_tokens}/{prompt_tokens} = {:.3}% \
             (warm-by-restore == warm-by-prefill, uncached {})",
            100.0 * cached_tokens as f64 / prompt_tokens.max(1) as f64,
            prompt_tokens - cached_tokens
        );
    }
}
/// Measurement probe for the work between a rank reading a request body and
/// its lane's admission: the `queue_us` term in the `[ request ]` line.
///
/// ```text
/// cargo test --release -p ember-cli --bin ember -- \
///     --ignored --nocapture rank_queue_costs
/// ```
///
/// The body is the PREFILL GAP v4 client's (`david/ember#603` c43226): one
/// large reference document, an assistant acknowledgement and a
/// `max_tokens: 1` question. It prints every stage at the two prompt lengths
/// that block measured, so the prompt-linear term can be read directly.
#[test]
#[ignore = "measurement probe: prints rank-queue stage costs, not a test gate"]
fn rank_queue_costs() {
    use std::time::Instant;

    const GEN: &str = "Write an extremely detailed, comprehensive encyclopedia article about the complete history of mathematics from ancient Mesopotamia to 2025. Cover every civilization, every major mathematician, every theorem, proof, and breakthrough. Include detailed biographical information, historical context, and mathematical explanations. Do not summarize - provide maximum detail on every topic.";
    const SENT: &str = "The history of European architecture spans thousands of years and encompasses a wide variety of styles and movements. From the ancient Greek temples to the Gothic cathedrals of the Middle Ages, each era has left its distinctive mark on the built environment. ";

    fn body(total_chars: usize, tag: usize) -> Value {
        let prefix = format!("[BENCH_gap_CTX_{tag}_R0] ");
        let filler: String = SENT.repeat(total_chars / SENT.len() + 1);
        let filler = &filler[..total_chars];
        let doc = format!(
            "Below is a large reference document. Read it carefully, then answer the question \
             that follows.\n\n--- BEGIN REFERENCE DOCUMENT ---\n{prefix}{filler}\n--- END REFERENCE \
             DOCUMENT ---"
        );
        json!({"model": "deepseek", "messages": [
            {"role": "user", "content": doc},
            {"role": "assistant", "content": "I have read the entire reference document. Please ask your question."},
            {"role": "user", "content": GEN}],
            "stream": true, "max_tokens": 1, "stream_options": {"include_usage": true}})
    }

    let front = dsml_frontend();
    let tokenizer = std::sync::Arc::clone(&dsml_serving("", false).tokenizer);
    let host_threads = std::thread::available_parallelism()
        .map(|threads| threads.get())
        .unwrap_or(1)
        .min(8);
    for ctx in [32768usize, 131072] {
        let body = body(ctx * 4, ctx);
        let bytes = serde_json::to_vec(&body).expect("body");
        let start = Instant::now();
        let parsed: Value = serde_json::from_slice(&bytes).expect("parse");
        let parse_us = start.elapsed().as_micros();
        let start = Instant::now();
        let rendered = crate::recipe_conformance::ember_rendered(&front, &parsed).expect("render");
        let render_us = start.elapsed().as_micros();
        let start = Instant::now();
        let full = tokenizer
            .encode_prompt_with_edges(&rendered.text, &rendered.special_ranges)
            .expect("encode");
        let tokenize_us = start.elapsed().as_micros();
        let edges = full.edges.len();
        let ids = full.ids.clone();

        // The sequential tokenizer is the block's control arm; both arms must
        // produce the same ids and edges.
        let saved = std::env::var_os("EMBER_TOKENIZER_THREADS");
        std::env::set_var("EMBER_TOKENIZER_THREADS", "1");
        let start = Instant::now();
        let serial = tokenizer
            .encode_prompt_with_edges(&rendered.text, &rendered.special_ranges)
            .expect("serial encode");
        let serial_us = start.elapsed().as_micros();
        match saved {
            Some(value) => std::env::set_var("EMBER_TOKENIZER_THREADS", value),
            None => std::env::remove_var("EMBER_TOKENIZER_THREADS"),
        }
        assert_eq!(serial.ids, ids, "the serial tokenizer changed the ids");
        assert_eq!(
            serial.edges, full.edges,
            "the serial tokenizer changed the edges"
        );

        let serving = dsml_serving("", false);
        let start = Instant::now();
        let input = omp_input(&serving, &parsed);
        let chat_us = start.elapsed().as_micros();
        assert_eq!(input.ids.as_slice(), ids, "chat_input ids differ");

        // The ticket package's declared page width. The replay contract the
        // probe serves under declares a smaller one, which would multiply the
        // block chain's work by the same factor.
        let page_tokens = 128;
        let render_identity = super::prefix_render(input.reasoning_expected, &serving.render);
        let boot = super::tests::test_boot(0x11, page_tokens as u32);
        let domain = boot.key(Vec::new(), render_identity).domain_digest();
        let start = Instant::now();
        let chain = std::sync::Arc::new(crate::session_cache::BlockChain::new(
            page_tokens,
            domain,
            &ids,
        ));
        let chain_us = start.elapsed().as_micros();
        let cached = std::collections::VecDeque::new();
        let start = Instant::now();
        let _lookup = super::cache::admitted_lookup_with_session_for(
            &boot,
            &cached,
            &boot.key(ids.to_vec(), render_identity),
            input.budget.max(1) as u32,
            page_tokens,
            false,
            super::cache::PrefixExact::Off,
            None,
            Some(std::sync::Arc::clone(&chain)),
        );
        let lookup_us = start.elapsed().as_micros();
        let start = Instant::now();
        let _placement = super::pages::place_page_window(
            page_tokens as u32,
            ids.len(),
            input.budget.max(1) as u32,
            Some(4096),
            &cached,
            &[],
        );
        let place_us = start.elapsed().as_micros();
        let start = Instant::now();
        super::validate_prompt_ids(&ids, tokenizer.id_bound()).expect("prompt ids");
        let _media = crate::modality::span_breakdown(
            &ids,
            &input.images,
            input.audio.as_ref(),
            u32::MAX,
            u32::MAX,
        )
        .expect("media spans");
        let validate_us = start.elapsed().as_micros();

        println!(
            "[ rank-queue ] tokens {} bytes {} threads {host_threads}: parse {parse_us} us  \
             render {render_us} us  tokenize {tokenize_us} us ({:.2} us/token, {edges} edges)  \
             serial {serial_us} us ({:.2} us/token)  chain {chain_us} us  lookup {lookup_us} us  \
             place {place_us} us  validate {validate_us} us  chat_input {chat_us} us",
            ids.len(),
            rendered.text.len(),
            tokenize_us as f64 / ids.len().max(1) as f64,
            serial_us as f64 / ids.len().max(1) as f64,
        );
    }
}

/// The real recipe tokenizer over a production-rendered prompt: the parallel
/// encode must produce the sequential encode's ids and piece edges.
#[test]
fn a_parallel_tokenize_is_identical_to_the_sequential_one() {
    const GEN: &str = "Summarize the document in one sentence.";
    const SENT: &str = "The history of European architecture spans thousands of years and \
        encompasses a wide variety of styles and movements. ";
    let front = dsml_frontend();
    let serving = dsml_serving("", false);
    let tokenizer = serving.tokenizer.as_ref();
    let doc = format!("{SENT}{}", SENT.repeat(700));
    let body = json!({"model": "deepseek", "messages": [
        {"role": "user", "content": doc},
        {"role": "user", "content": GEN}],
        "max_tokens": 1});
    let rendered = crate::recipe_conformance::ember_rendered(&front, &body).expect("render");
    assert!(
        rendered.text.len() > 32 * 1024,
        "the prompt takes the parallel path"
    );

    let saved = std::env::var_os("EMBER_TOKENIZER_THREADS");
    std::env::set_var("EMBER_TOKENIZER_THREADS", "1");
    let sequential = tokenizer
        .encode_prompt_with_edges(&rendered.text, &rendered.special_ranges)
        .expect("sequential");
    std::env::set_var("EMBER_TOKENIZER_THREADS", "4");
    let parallel = tokenizer
        .encode_prompt_with_edges(&rendered.text, &rendered.special_ranges)
        .expect("parallel");
    match saved {
        Some(value) => std::env::set_var("EMBER_TOKENIZER_THREADS", value),
        None => std::env::remove_var("EMBER_TOKENIZER_THREADS"),
    }
    assert_eq!(parallel.ids, sequential.ids, "ids differ");
    assert_eq!(parallel.edges, sequential.edges, "edges differ");
}

// ---------------------------------------------------------------------------
// The official package's tool surface (#998)
// ---------------------------------------------------------------------------

/// [`dsml_serving`] with the frontend the official 2f5e650a package boots: no
/// encoder asset, the signed contract's assistant marker, and the built-in
/// V4.1 encoder selected from the family identity after the tokenizer
/// cross-check. The serving default is the boot's (no thinking override).
fn official_serving(output: &str, stopped: bool) -> Serving {
    let mut serving = dsml_serving(output, stopped);
    let contract = crate::contract_stage::terminal_39dbfb93_contract();
    let chat = crate::chat_frontend::ChatFrontend::select_declared(
        None,
        None,
        &contract.frontend.assistant_marker,
        None,
        true,
        serving.tokenizer.as_ref(),
    )
    .expect("the official package's frontend boots");
    assert!(chat.is_dsml() && chat.refusal().is_none());
    serving.render = ember_core::RenderOptions {
        style: chat.style,
        ..ember_core::RenderOptions::default()
    };
    serving.chat = chat;
    serving
}

/// The request the live 2f5e650a server answered with a 500
/// (`front-results/tool_call.request.json`).
fn live_tool_request(tool_choice: Value) -> Value {
    json!({
        "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant. Use the provided functions when a question calls for them."},
            {"role": "user", "content": "What's the weather like in Beijing?"}
        ],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the weather for a specific location",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {"type": "string", "description": "The city name"},
                        "unit": {
                            "type": "string",
                            "enum": ["celsius", "fahrenheit"],
                            "description": "Temperature unit"
                        }
                    },
                    "required": ["location"],
                    "additionalProperties": false
                }
            }
        }],
        "tool_choice": tool_choice,
        "parallel_tool_calls": false,
        "thinking": {"type": "disabled"},
        "max_tokens": 512
    })
}

const FORCED_PREFIX: &str = "\n\n<｜DSML｜ calls>\n";

fn weather_invoke(city: &str) -> String {
    format!(
        "<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"location\" \
         string=\"true\">{city}</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n"
    )
}

/// What the model continues with once the prompt opened the call block.
fn forced_continuation(cities: &[&str]) -> String {
    let invokes: String = cities.iter().map(|city| weather_invoke(city)).collect();
    format!("{invokes}</｜DSML｜ calls>")
}

fn rendered_tail(serving: &Serving, body: &Value) -> (String, ChatInput) {
    let input = omp_input(serving, body);
    let text = serving
        .tokenizer
        .decode(&input.ids)
        .expect("prompt decodes");
    (text, input)
}

fn assert_weather_calls(buffered: &Value, frames: &[Value], cities: &[&str]) {
    assert_eq!(
        buffered["choices"][0]["finish_reason"], "tool_calls",
        "{buffered}"
    );
    assert_eq!(buffered["choices"][0]["message"]["content"], Value::Null);
    let calls = tool_calls_of(buffered);
    let streamed = streamed_tool_calls(frames);
    assert_eq!(calls.len(), cities.len(), "{buffered}");
    assert_eq!(streamed.len(), cities.len(), "{frames:?}");
    for ((call, streamed), city) in calls.iter().zip(&streamed).zip(cities) {
        assert_eq!(call["function"]["name"], "get_weather");
        let arguments: Value = serde_json::from_str(
            call["function"]["arguments"]
                .as_str()
                .expect("arguments string"),
        )
        .expect("arguments are JSON");
        assert_eq!(arguments, json!({"location": city}));
        assert_eq!(
            call["function"]["arguments"], streamed["function"]["arguments"],
            "buffered and streamed arguments agree"
        );
    }
    assert_eq!(
        sse_finish(frames),
        Some("tool_calls"),
        "the stream completes normally: {frames:?}"
    );
}

/// The live failure: `required` with thinking off renders the opened call
/// block, so the model's output starts at the invoke. It is a call, not
/// content that then fails the choice with a 500. A named choice opens the
/// same block.
#[test]
fn a_forced_choice_on_the_official_package_returns_the_call() {
    for choice in [
        json!("required"),
        json!({"type": "function", "function": {"name": "get_weather"}}),
    ] {
        let output = forced_continuation(&["Beijing"]);
        let mut serving = official_serving(&output, true);
        let body = live_tool_request(choice.clone());
        let (prompt, input) = rendered_tail(&serving, &body);
        assert!(
            prompt.ends_with(&format!("</think>{FORCED_PREFIX}")),
            "{choice}: the prompt opens the call block: {:?}",
            &prompt[prompt.len().saturating_sub(64)..]
        );
        let native = input.native.expect("a native tool lane");
        assert!(native.starts_in_tool_calls, "{choice}");
        assert_eq!(
            native.max_call_bytes,
            Some(ember_core::tool_parser::DSML_MAX_CALL_BYTES)
        );
        let (buffered, content, _finish, frames) =
            handle_buffered_and_stream(&mut serving, "/v1/chat/completions", body);
        assert_weather_calls(&buffered, &frames, &["Beijing"]);
        assert_eq!(content, "", "{choice}: no call markup leaks as content");
    }
}

/// A literal replay did not render an open reasoning block. A later close
/// cannot move an already-published call into a nonexistent preamble.
#[test]
fn a_literal_named_call_survives_a_trailing_reasoning_close() {
    let frame = format!("<｜DSML｜ calls>\n{}", forced_continuation(&["Beijing"]));
    let mut serving = official_serving(&format!("{frame}</think>tail"), true);
    let captured = omp_input(&serving, &live_tool_request(json!("auto"))).ids;
    let mut body = live_tool_request(json!({"type":"function","function":{"name":"get_weather"}}));
    body.as_object_mut().unwrap().remove("messages");
    body["prompt"] = json!(captured.as_slice());

    // First the explicit non-thinking control, then the package default.
    for explicit_off in [true, false] {
        if !explicit_off {
            body.as_object_mut().unwrap().remove("thinking");
        }
        let input = omp_input(&serving, &body);
        assert!(!input.reasoning_expected);
        assert!(!input.native.unwrap().starts_in_tool_calls);
        let (buffered, content, finish, frames) =
            handle_buffered_and_stream(&mut serving, "/v1/chat/completions", body.clone());
        let choice = &buffered["choices"][0];
        assert_eq!(choice["finish_reason"], "tool_calls");
        assert_eq!(finish.as_deref(), Some("tool_calls"));
        assert_eq!(choice["message"]["content"], "</think>tail");
        assert_eq!(content, "</think>tail");
        assert!(choice["message"].get("reasoning_content").is_none());
        let calls = tool_calls_of(&buffered);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        let args: Value = serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap())
            .expect("completed arguments");
        assert_eq!(args, json!({"location":"Beijing"}));
        let streamed = streamed_tool_calls(&frames);
        assert_eq!(streamed.len(), 1);
        assert_eq!(streamed[0]["function"], calls[0]["function"]);
    }
}

#[test]
fn compacted_named_turns_keep_the_admitted_frame_and_reasoning_preamble() {
    let mut serving = official_serving("", true);
    let mut rendered =
        live_tool_request(json!({"type":"function","function":{"name":"get_weather"}}));
    let mut raw = rendered.clone();
    raw.as_object_mut().unwrap().remove("messages");
    raw["prompt"] = json!(omp_input(&serving, &live_tool_request(json!("auto")))
        .ids
        .as_slice());
    let frame = format!("<｜DSML｜ calls>\n{}", forced_continuation(&["Beijing"]));
    let mut finish = |body: &Value, output: &str| {
        let input = omp_input(&serving, body);
        let (conn, _client) = super::tests::pair();
        let mut lane = super::tests::test_live(conn);
        lane.req = crate::serve::batch::compact_shared_req(body.clone(), false);
        assert!(lane.req.get("prompt").is_none() && lane.req.get("messages").is_none());
        lane.native = Some(NativeStream::new(input.native.unwrap(), &lane.chunk.id));
        lane.reasoning_expected = input.reasoning_expected;
        lane.ids = input.ids;
        lane.stopped = true;
        lane.streaming = false;
        lane.out = serving.tokenizer.encode(output).unwrap();
        serving.finish_reply(&mut lane, 0.0)
    };
    // Identical compacted controls. Only the rendered, thinking-off named
    // prompt opened the call block; the literal one needs the full frame.
    assert_eq!(finish(&raw, &frame).unwrap().finish, "tool_calls");
    assert_eq!(
        finish(&rendered, &forced_continuation(&["Beijing"]))
            .unwrap()
            .finish,
        "tool_calls"
    );
    for body in [&mut raw, &mut rendered] {
        body.as_object_mut().unwrap().remove("thinking");
    }
    // With the package default only the rendered turn opens reasoning.
    let before_close = format!("{frame}</think>tail");
    let raw_reply = finish(&raw, &before_close).unwrap();
    assert_eq!(raw_reply.finish, "tool_calls");
    assert_eq!(
        raw_reply.body["choices"][0]["message"]["content"],
        "</think>tail"
    );
    let rendered_reply = finish(&rendered, &format!("looking up</think>{frame}")).unwrap();
    assert_eq!(rendered_reply.finish, "tool_calls");
    assert_eq!(
        rendered_reply.body["choices"][0]["message"]["reasoning_content"],
        "looking up"
    );
    for (body, output) in [(&raw, "only prose"), (&rendered, before_close.as_str())] {
        let err = finish(body, output)
            .err()
            .expect("no completed selected call");
        assert_eq!(
            err.downcast_ref::<NativeToolRefusal>().unwrap().code,
            "tool_choice_unsatisfied"
        );
    }
}

/// `auto` never opens the block: the model opens it itself, or answers.
#[test]
fn an_auto_choice_on_the_official_package_parses_a_call_or_keeps_prose() {
    let body = live_tool_request(json!("auto"));
    let output = format!("<｜DSML｜ calls>\n{}", forced_continuation(&["Paris"]));
    let mut serving = official_serving(&output, true);
    let (prompt, input) = rendered_tail(&serving, &body);
    assert!(prompt.ends_with("</think>"), "{prompt:?}");
    assert!(!input.native.expect("native lane").starts_in_tool_calls);
    let (buffered, _, _, frames) =
        handle_buffered_and_stream(&mut serving, "/v1/chat/completions", body.clone());
    assert_weather_calls(&buffered, &frames, &["Paris"]);

    let mut serving = official_serving("It is sunny.", true);
    let (buffered, content, finish, _) =
        handle_buffered_and_stream(&mut serving, "/v1/chat/completions", body);
    assert_eq!(
        buffered["choices"][0]["finish_reason"], "stop",
        "{buffered}"
    );
    assert_eq!(buffered["choices"][0]["message"]["content"], "It is sunny.");
    assert_eq!(content, "It is sunny.");
    assert_eq!(finish.as_deref(), Some("stop"));
}

/// Official #333: with `parallel_tool_calls: false` a second call is
/// discarded and the response completes normally with the first; with
/// `true` both are returned.
#[test]
fn the_official_parallel_policy_keeps_one_or_every_call() {
    let output = forced_continuation(&["Beijing", "Shanghai"]);
    let mut serving = official_serving(&output, true);
    let (buffered, _, _, frames) = handle_buffered_and_stream(
        &mut serving,
        "/v1/chat/completions",
        live_tool_request(json!("required")),
    );
    assert_weather_calls(&buffered, &frames, &["Beijing"]);

    let mut body = live_tool_request(json!("required"));
    body["parallel_tool_calls"] = json!(true);
    let mut serving = official_serving(&output, true);
    let (buffered, _, _, frames) =
        handle_buffered_and_stream(&mut serving, "/v1/chat/completions", body);
    assert_weather_calls(&buffered, &frames, &["Beijing", "Shanghai"]);
}

/// The production connection path: `handle_request` plus the dispatcher that
/// answers its error, exactly as `Serving::handle` does for a client.
fn dispatched_reply(serving: &mut Serving, body: &Value) -> String {
    let (mut conn, client) = super::tests::pair();
    let outcome = serving.handle_request(
        &mut conn,
        "POST".to_string(),
        "/v1/chat/completions".to_string(),
        serde_json::to_vec(body).expect("request json"),
        String::new(),
        None,
    );
    let _ = dispatch_outcome_for(
        &mut conn,
        &mut serving.metrics,
        WireProtocol::Chat,
        serving.context_dead,
        outcome,
    );
    drop(conn);
    super::tests::read_reply(client)
}

/// A forced choice the model does not satisfy is a typed 422 on both
/// transports, never the official runtime's 500.
#[test]
fn an_unsatisfied_forced_choice_is_a_typed_422() {
    for output in ["</｜DSML｜ calls>", ""] {
        let body = live_tool_request(json!("required"));
        let mut serving = official_serving(output, true);
        let reply = dispatched_reply(&mut serving, &body);
        assert!(
            reply.starts_with("HTTP/1.1 422 Unprocessable Entity"),
            "{output:?}: {reply}"
        );
        let error = response_body(&reply);
        assert_eq!(error["error"]["code"], "tool_choice_unsatisfied", "{error}");
        assert!(
            error["error"]["message"]
                .as_str()
                .is_some_and(|message| message.contains("did not produce a completed tool call")),
            "{error}"
        );

        let mut stream = body;
        stream["stream"] = json!(true);
        let mut serving = official_serving(output, true);
        let reply = dispatched_reply(&mut serving, &stream);
        let frames = sse_frames(&reply);
        let errors: Vec<&Value> = frames
            .iter()
            .filter(|frame: &&Value| frame.get("error").is_some())
            .collect();
        assert_eq!(errors.len(), 1, "{output:?}: one terminal error: {reply}");
        assert_eq!(errors[0]["error"]["code"], "tool_choice_unsatisfied");
        assert!(!reply.contains("internal_error"), "{reply}");
    }
}

/// With thinking on, `required` is `auto` (the official encoder opens the
/// call block only in chat mode): the prompt ends in the open reasoning
/// block, the model's own block is parsed, and a prose answer completes
/// normally on both transports instead of failing the choice.
#[test]
fn a_thinking_required_choice_is_not_forced() {
    let mut body = live_tool_request(json!("required"));
    body["thinking"] = json!({"type": "enabled"});
    let output = format!(
        "Look it up.</think><｜DSML｜ calls>\n{}",
        forced_continuation(&["Beijing"])
    );
    let mut serving = official_serving(&output, true);
    let (prompt, input) = rendered_tail(&serving, &body);
    assert!(prompt.ends_with("<think>"), "{prompt:?}");
    let native = input.native.expect("native lane");
    assert!(!native.starts_in_tool_calls && !native.require_call);
    let (buffered, _, _, frames) =
        handle_buffered_and_stream(&mut serving, "/v1/chat/completions", body.clone());
    assert_weather_calls(&buffered, &frames, &["Beijing"]);
    assert_eq!(
        buffered["choices"][0]["message"]["reasoning_content"],
        "Look it up."
    );

    let mut serving = official_serving("Look it up.</think>It is sunny.", true);
    let (buffered, content, finish, _) =
        handle_buffered_and_stream(&mut serving, "/v1/chat/completions", body);
    assert_eq!(
        buffered["choices"][0]["finish_reason"], "stop",
        "{buffered}"
    );
    assert_eq!(buffered["choices"][0]["message"]["content"], "It is sunny.");
    assert_eq!(content, "It is sunny.");
    assert_eq!(finish.as_deref(), Some("stop"));
}

/// A tool turn cut by `max_tokens` inside the reasoning block the prompt
/// opened: everything the model generated is reasoning. The stream publishes
/// it as `reasoning_content`, so the buffered body and both usages must count
/// it as reasoning too (real-agent ladder, #998: 130 such turns reported
/// `reasoning_tokens: 0`).
#[test]
fn a_tool_turn_cut_inside_its_reasoning_counts_every_token_as_reasoning() {
    let thought = "Let me check the forecast for Beijing first";
    let mut body = live_tool_request(json!("auto"));
    body["thinking"] = json!({"type": "enabled"});
    let mut serving = official_serving(thought, false);
    let (prompt, _) = rendered_tail(&serving, &body);
    assert!(prompt.ends_with("<think>"), "{prompt:?}");
    let generated = serving.tokenizer.encode(thought).expect("encodes").len() as u64;

    let buffered = response_body(&run_handle_request(
        &mut serving,
        "/v1/chat/completions",
        body.clone(),
    ));
    let choice = &buffered["choices"][0];
    assert_eq!(choice["finish_reason"], "length", "{buffered}");
    assert_eq!(
        choice["message"]["reasoning_content"], thought,
        "{buffered}"
    );
    assert!(
        choice["message"]["content"]
            .as_str()
            .unwrap_or("")
            .is_empty(),
        "{buffered}"
    );
    assert_eq!(buffered["usage"]["completion_tokens"], generated);
    assert_eq!(
        buffered["usage"]["completion_tokens_details"]["reasoning_tokens"], generated,
        "{buffered}"
    );

    body["stream"] = json!(true);
    body["stream_options"] = json!({"include_usage": true});
    let frames = sse_frames(&run_handle_request(
        &mut serving,
        "/v1/chat/completions",
        body,
    ));
    let streamed: String = frames
        .iter()
        .filter_map(|frame| frame["choices"][0]["delta"]["reasoning_content"].as_str())
        .collect();
    assert_eq!(streamed, thought, "{frames:?}");
    assert_eq!(sse_finish(&frames), Some("length"));
    let usage = frames
        .iter()
        .rev()
        .find_map(|frame| frame.get("usage").filter(|usage| !usage.is_null()))
        .expect("a usage frame");
    assert_eq!(
        usage["completion_tokens_details"]["reasoning_tokens"], generated,
        "{usage}"
    );
}

/// A call the model opens without closing the prompt's reasoning block: the
/// text before the call marker is reasoning on both transports, not content,
/// and usage counts exactly its tokens on both, even when the same text
/// reappears inside the call's arguments.
#[test]
fn a_call_opened_inside_the_reasoning_block_keeps_the_thought_as_reasoning() {
    // Each thought ends on a letter, so the marker starts a fresh token and the
    // region is exactly the thought's own tokens. "Beijing" is also the
    // `location` argument the call passes.
    for thought in ["Look it up", "Beijing"] {
        let mut body = live_tool_request(json!("auto"));
        body["thinking"] = json!({"type": "enabled"});
        let output = format!(
            "{thought}<｜DSML｜ calls>\n{}",
            forced_continuation(&["Beijing"])
        );
        let mut serving = official_serving(&output, true);
        let reasoning = serving.tokenizer.encode(thought).expect("encodes").len() as u64;
        let (buffered, _, _, frames) =
            handle_buffered_and_stream(&mut serving, "/v1/chat/completions", body.clone());
        assert_weather_calls(&buffered, &frames, &["Beijing"]);
        assert_eq!(
            buffered["choices"][0]["message"]["reasoning_content"], thought,
            "{buffered}"
        );
        let streamed: String = frames
            .iter()
            .filter_map(|frame| frame["choices"][0]["delta"]["reasoning_content"].as_str())
            .collect();
        assert_eq!(streamed, thought, "{frames:?}");
        assert_eq!(
            buffered["usage"]["completion_tokens_details"]["reasoning_tokens"], reasoning,
            "{thought}: {buffered}"
        );

        body["stream"] = json!(true);
        body["stream_options"] = json!({"include_usage": true});
        let frames = sse_frames(&run_handle_request(
            &mut serving,
            "/v1/chat/completions",
            body,
        ));
        let usage = frames
            .iter()
            .rev()
            .find_map(|frame| frame.get("usage").filter(|usage| !usage.is_null()))
            .expect("a usage frame");
        assert_eq!(
            usage["completion_tokens_details"]["reasoning_tokens"], reasoning,
            "{thought}: {usage}"
        );
    }
}

/// A whitespace-only preamble before a call in the open reasoning block is no
/// reasoning region, as `split_reasoning` drops it: no `reasoning_content` and
/// zero reasoning tokens.
#[test]
fn a_whitespace_preamble_before_a_call_is_no_reasoning() {
    let mut body = live_tool_request(json!("auto"));
    body["thinking"] = json!({"type": "enabled"});
    let output = format!("   <｜DSML｜ calls>\n{}", forced_continuation(&["Beijing"]));
    let mut serving = official_serving(&output, true);
    let buffered = response_body(&run_handle_request(
        &mut serving,
        "/v1/chat/completions",
        body,
    ));
    let message = &buffered["choices"][0]["message"];
    assert_eq!(message["tool_calls"][0]["function"]["name"], "get_weather");
    assert!(message.get("reasoning_content").is_none(), "{buffered}");
    assert_eq!(
        buffered["usage"]["completion_tokens_details"]["reasoning_tokens"], 0,
        "{buffered}"
    );
}
