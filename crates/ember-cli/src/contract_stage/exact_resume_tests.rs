//! Exact-prefix resume ladders (`--exact-resume`, docs/998): a whole-prompt
//! hit restores and samples with the resume graph, and an exact-end store
//! keeps the prompt-end snapshot.
use super::publisher::default_ladder_publisher_resume;
use super::{
    default_ladder_full_hit, default_ladder_session, kind, ladder_with_audio,
    mtp_ladder_closes_after_snapshot, mtp_prefill_ladder, resume_graph_name,
    terminal_39dbfb93_contract, with_prefill_chunk_cap, PackageContracts, Placement, Resume,
};
use ember_core::contract::{GraphContract, ModelContract};
use ember_core::plan::LoadPlan;
use ember_core::stage::Sampling;

type Ladder = (Vec<String>, Vec<Option<(usize, usize)>>);

fn real_export() -> PackageContracts {
    PackageContracts {
        path: "terminal-39dbfb93.safetensors".into(),
        model: terminal_39dbfb93_contract(),
        frontend: Default::default(),
        max_sequence_tokens: 32768,
        serving_page_tokens: 128,
        serving_concurrency: 32,
        serving_model_id: String::new(),
        serving_snapshots: 32,
        prefill_chunk_size: 8192,
    }
}

/// `(name, window)` of every prefill and snapshot launch before the first
/// speculative round, in order.
fn prompt_rungs(
    pkg: &PackageContracts,
    (names, windows): &Ladder,
) -> Vec<(String, Option<(usize, usize)>)> {
    let end = names
        .iter()
        .position(|name| {
            pkg.model
                .graphs
                .iter()
                .any(|graph| graph.name == *name && graph.kind == kind::SPECULATIVE)
        })
        .unwrap_or(names.len());
    names[..end]
        .iter()
        .zip(windows.iter().copied())
        .filter(|(name, _)| name.contains("prefill") || name.starts_with("snapshot"))
        .map(|(name, window)| (name.clone(), window))
        .collect()
}

/// The fixture names a resume graph, so a full hit has something to sample
/// with; the ladder is the restore and the resume, and nothing staged.
#[test]
fn a_full_hit_restores_and_resumes_without_prefill() {
    let pkg = real_export();
    assert_eq!(resume_graph_name(&pkg.model).as_deref(), Some("resume1"));
    let (names, windows) = mtp_prefill_ladder(&pkg, 512, 512, 0, 0).expect("a full hit ladders");
    assert_eq!(names, ["restore1", "resume1"]);
    assert!(!mtp_ladder_closes_after_snapshot(&pkg, &names));
    assert_eq!(windows, [None, None], "a full hit stages no prompt window");

    let (names, windows) =
        default_ladder_full_hit(&pkg, 3, true).expect("a dense full hit ladders");
    assert_eq!(names[..2], ["restore1".to_string(), "resume1".to_string()]);
    assert_eq!(
        names.len(),
        4,
        "budget 3: resume samples one, two decodes follow: {names:?}"
    );
    assert!(
        names[2..].iter().all(|name| name.starts_with("decode")),
        "{names:?}"
    );
    assert!(windows.iter().all(Option::is_none));
}

/// A package without a resume graph cannot sample a full hit, so the ladder
/// refuses rather than staging a prefill-less request that samples nothing.
#[test]
fn a_full_hit_needs_a_resume_graph() {
    let mut pkg = real_export();
    pkg.model.graphs.retain(|graph| graph.kind != kind::RESUME);
    assert!(resume_graph_name(&pkg.model).is_none());
    assert!(default_ladder_full_hit(&pkg, 1, false).is_err());
}

/// The exact-end store keeps the fresh builder's prompt-end snapshot: on a
/// hit at 384 the 128-token tail is prefilled and the checkpoint sits at the
/// prompt end (512), not at a page below it.
#[test]
fn an_exact_end_store_snapshots_the_prompt_end() {
    let pkg = real_export();
    let ladder = with_prefill_chunk_cap(Some(8192), || {
        default_ladder_publisher_resume(&pkg, 384, 512, 32, 512)
    })
    .expect("the exact-end hit ladders");
    assert_eq!(ladder.0[0], "restore1");
    assert_eq!(
        prompt_rungs(&pkg, &ladder),
        [
            ("prefill128".to_string(), Some((384, 512))),
            ("snapshot1".to_string(), None)
        ],
        "one tail rung, then the prompt-end checkpoint: {ladder:?}"
    );

    // A fresh request asked to store its exact end keeps the same snapshot.
    let ladder = with_prefill_chunk_cap(Some(8192), || {
        default_ladder_publisher_resume(&pkg, 0, 512, 32, 512)
    })
    .expect("the exact-end fresh ladders");
    let rungs = prompt_rungs(&pkg, &ladder);
    assert_eq!(
        rungs.last().map(|(name, _)| name.as_str()),
        Some("snapshot1"),
        "the last prompt launch is the prompt-end snapshot: {rungs:?}"
    );
    assert_eq!(
        rungs.iter().filter(|(name, _)| name == "snapshot1").count(),
        1,
        "exactly one checkpoint: {rungs:?}"
    );
}

/// `--exact-continue` on the official catalogue: a recorded agent turn
/// (`real-47` turns 1-2, 18478 then 19237 prompt tokens) restores the
/// previous prompt's unaligned end and the speculative ladder prefills only
/// `18478..19237`, then checkpoints the unaligned prompt end once. The floor
/// store the same turn takes without the switch prefills from the restored
/// span to the page below the end, snapshots there and closes with a
/// separate rung.
#[test]
fn an_unaligned_continue_prefills_only_the_new_tokens() {
    let pkg = real_export();
    let (previous, prompt) = (18_478, 19_237);
    let ladder = with_prefill_chunk_cap(Some(1024), || {
        mtp_prefill_ladder(&pkg, prompt, previous, prompt, 0)
    })
    .expect("the exact continue ladders");
    assert_eq!(ladder.0[0], "restore1");
    let rungs = prompt_rungs(&pkg, &ladder);
    let (last, prefills) = rungs.split_last().expect("prompt rungs");
    assert_eq!(last, &("snapshot1".to_string(), None), "{rungs:?}");
    let mut at = previous;
    for (name, window) in prefills {
        let (start, end) = window.unwrap_or_else(|| panic!("{name} without a window: {rungs:?}"));
        assert_eq!(start, at, "{rungs:?}");
        at = end;
    }
    assert_eq!(at, prompt, "the prefill ends at the prompt end: {rungs:?}");
    assert!(
        !mtp_ladder_closes_after_snapshot(&pkg, &ladder.0),
        "the exact end has no closing rung: {rungs:?}"
    );

    let floor = prompt / 128 * 128;
    let split = with_prefill_chunk_cap(Some(1024), || {
        mtp_prefill_ladder(&pkg, prompt, previous, floor, 0)
    })
    .expect("the floor store ladders");
    let split_rungs = prompt_rungs(&pkg, &split);
    let snapshot_at = split_rungs
        .iter()
        .position(|(name, _)| name == "snapshot1")
        .expect("the floor checkpoint");
    assert_eq!(
        split_rungs[snapshot_at - 1].1.map(|window| window.1),
        Some(floor),
        "{split_rungs:?}"
    );
    assert_eq!(
        split_rungs.last().and_then(|(_, window)| *window),
        Some((floor, prompt)),
        "today's closing rung: {split_rungs:?}"
    );
    assert!(
        mtp_ladder_closes_after_snapshot(&pkg, &split.0),
        "the floor store closes: {split_rungs:?}"
    );
}

/// The default (below-the-end) store is unchanged: the prompt-end snapshot
/// is dropped and the checkpoint sits at the store page.
#[test]
fn a_page_store_still_drops_the_prompt_end_snapshot() {
    let pkg = real_export();
    let ladder = with_prefill_chunk_cap(Some(8192), || {
        default_ladder_publisher_resume(&pkg, 0, 512, 32, 384)
    })
    .expect("the page-store ladder");
    let rungs = prompt_rungs(&pkg, &ladder);
    let snapshot_at = rungs
        .iter()
        .position(|(name, _)| name == "snapshot1")
        .expect("one store snapshot");
    assert_eq!(
        rungs.iter().filter(|(name, _)| name == "snapshot1").count(),
        1
    );
    let before: usize = rungs[..snapshot_at]
        .iter()
        .filter_map(|(_, window)| window.map(|(_, end)| end))
        .max()
        .expect("a prefill before the store");
    assert_eq!(
        before, 384,
        "the store snapshot follows the 384 boundary: {rungs:?}"
    );
}

/// The dense session ladder (every non-MTP lane: logprob requests, forced
/// dense routes, boots without `--mtp`) takes the same exact-end checkpoint
/// as the publisher ladder. On the real export a 384 hit of a 512 prompt with
/// no new session page keeps exactly one snapshot, right after the tail
/// prefill and before any decode; without the flag it keeps none.
#[test]
fn the_dense_session_ladder_snapshots_the_exact_end() {
    let pkg = real_export();
    let dense = |exact_end: bool, prompt: usize, prefix: usize, budget: u32, span: usize| {
        with_prefill_chunk_cap(Some(8192), || {
            let exact = if exact_end {
                crate::serve::PrefixExact::Resume
            } else {
                crate::serve::PrefixExact::Off
            };
            default_ladder_session(&pkg, prompt, budget, prefix, 128, span, exact)
        })
        .expect("a dense session ladder")
    };
    let off = dense(false, 512, 384, 32, 384);
    assert_eq!(
        prompt_rungs(&pkg, &off),
        [("prefill128".to_string(), Some((384, 512)))],
        "off, the hit stores nothing: {off:?}"
    );
    let on = dense(true, 512, 384, 32, 384);
    assert_eq!(on.0[0], "restore1");
    assert_eq!(
        prompt_rungs(&pkg, &on),
        [
            ("prefill128".to_string(), Some((384, 512))),
            ("snapshot1".to_string(), None)
        ],
        "one tail rung, then the prompt-end checkpoint: {on:?}"
    );
    let snapshot_at = on.0.iter().position(|name| name == "snapshot1");
    let first_decode = on.0.iter().position(|name| name.starts_with("decode"));
    assert!(
        snapshot_at < first_decode,
        "no generated token is in the row: {on:?}"
    );

    // A batch lane plans the prefill prefix only (budget 1): the trailing
    // close that follows it directly is still dropped.
    let lane = dense(true, 512, 384, 1, 384);
    assert_eq!(
        lane.0.iter().filter(|name| *name == "snapshot1").count(),
        1,
        "{lane:?}"
    );

    // A one-page cold prompt has no session page either; its exact end is
    // the checkpoint.
    let cold = dense(true, 128, 0, 32, 0);
    assert_eq!(
        cold.0.iter().filter(|name| *name == "snapshot1").count(),
        1,
        "{cold:?}"
    );

    // A prompt ending inside a page has no exact-end store.
    let unaligned = dense(true, 500, 384, 32, 384);
    assert!(
        !unaligned.0.iter().any(|name| name == "snapshot1"),
        "{unaligned:?}"
    );

    // A turn that leaves a new session page keeps its page checkpoint.
    let grown = dense(true, 640, 384, 32, 512);
    let rungs = prompt_rungs(&pkg, &grown);
    assert_eq!(
        rungs.iter().filter(|(name, _)| name == "snapshot1").count(),
        1
    );
    assert_eq!(rungs[0], ("prefill128".to_string(), Some((384, 512))));
    assert_eq!(
        rungs[1].0, "snapshot1",
        "the checkpoint is at 512: {rungs:?}"
    );
}

fn resume_graph(pending: bool) -> GraphContract {
    GraphContract {
        pending_token: pending.then(|| "request_pending_token".to_string()),
        name: "resume1".to_string(),
        kind: kind::RESUME,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs: Vec::new(),
    }
}

fn graph(name: &str, kind: u64) -> GraphContract {
    GraphContract {
        pending_token: None,
        name: name.to_string(),
        kind,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs: Vec::new(),
    }
}

fn synthetic(graphs: Vec<GraphContract>) -> PackageContracts {
    PackageContracts {
        path: "synthetic-resume.safetensors".into(),
        model: ModelContract {
            version: 1,
            vocabulary: 128,
            vision: Default::default(),
            cache: Default::default(),
            frontend: Default::default(),
            audio: None,
            graphs,
        },
        frontend: Default::default(),
        max_sequence_tokens: 64,
        serving_page_tokens: 16,
        serving_concurrency: 1,
        serving_model_id: String::new(),
        serving_snapshots: 4,
        prefill_chunk_size: 0,
    }
}

fn empty_plan() -> LoadPlan {
    LoadPlan {
        reservations: Vec::new(),
        allocations: Vec::new(),
        model_bytes: 0,
        stored_bytes: 0,
        modules: 0,
        kernels: 0,
        graphs: 0,
        concurrency: 1,
        state_pool_bytes: 0,
        scheduler_buffers: 0,
        buffers: Vec::new(),
        violations: Vec::new(),
        notes: Vec::new(),
    }
}

fn resume_at(prefix_len: usize) -> Resume {
    Resume {
        prefix_len,
        prefix_slot: 2,
        snapshot_slot: 0,
        generation: 1,
        page_base: 0,
    }
}

/// The resume launch consumes the whole prompt, samples, and stages no
/// prompt token; a restore that does not cover the prompt is refused.
#[test]
fn the_resume_launch_samples_at_the_prompt_end() {
    let pkg = synthetic(vec![
        graph("restore1", kind::RESTORE),
        resume_graph(true),
        graph("decode1", kind::DECODE),
    ]);
    let ids: Vec<u32> = (1..=32).collect();
    let (_, reports) = ladder_with_audio(
        &pkg,
        &empty_plan(),
        &["restore1", "resume1", "decode1"],
        &ids,
        Some(resume_at(32)),
        2,
        &Sampling::default(),
        &[],
        None,
        &[None, None, None],
        Placement::default(),
    )
    .expect("a full-hit ladder stages");
    assert!(!reports[0].sample, "the restore does not sample");
    let resume = &reports[1];
    assert!(resume.sample, "the resume launch samples the first token");
    assert_eq!(
        resume.prompt_start, resume.prompt_end,
        "it stages no prompt window"
    );
    assert!(
        !resume.pending_input,
        "like a closing prefill, the resume sample is the first token: it does not \
         read the pending page, so the fail-closed sentinel is staged before it"
    );

    let short = ladder_with_audio(
        &pkg,
        &empty_plan(),
        &["restore1", "resume1"],
        &ids,
        Some(resume_at(16)),
        1,
        &Sampling::default(),
        &[],
        None,
        &[None, None],
        Placement::default(),
    );
    assert!(
        short.is_err(),
        "a resume after a 16-token restore would sample a state that skipped 16 prompt tokens"
    );
}
