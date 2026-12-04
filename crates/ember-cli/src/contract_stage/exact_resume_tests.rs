use super::{kind, ladder_with_audio, PackageContracts, Placement, Resume};
use ember_core::contract::{GraphContract, ModelContract};
use ember_core::plan::LoadPlan;
use ember_core::stage::Sampling;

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
