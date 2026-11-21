//! Prefill shape selection. Moved out of `contract_stage.rs` unchanged.
use super::*;
use ember_core::contract::{
    CacheContract, ContractInput, FrontendContract, GraphContract, VisionCapacity,
};
use ember_core::plan::{Allocation, BufferBinding};

fn input(name: &str, source: u64) -> ContractInput {
    ContractInput {
        name: name.to_string(),
        source,
        indexing: ember_core::stage_contract::indexing::PACKED_TOKEN,
        value_offset: 0,
        padding: 0,
        tensor: None,
    }
}

fn graph(name: &str, kind: u64, positions: &str) -> GraphContract {
    GraphContract {
        pending_token: None,
        name: name.to_string(),
        kind,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs: if kind == kind::PREFILL {
            vec![input("token_ids", 7), input(positions, 10)]
        } else {
            Vec::new()
        },
    }
}

fn package(graphs: Vec<GraphContract>) -> PackageContracts {
    PackageContracts {
        path: std::path::PathBuf::from("prefill-shape-package"),
        model: ModelContract {
            version: 1,
            vocabulary: 129_280,
            vision: VisionCapacity::default(),
            cache: CacheContract {
                page_tokens: 128,
                ..CacheContract::default()
            },
            frontend: FrontendContract::default(),
            audio: None,
            graphs,
        },
        frontend: ember_core::FrontendSettings::default(),
        max_sequence_tokens: 0,
        serving_page_tokens: 0,
        serving_concurrency: 0,
        serving_model_id: String::new(),
        serving_snapshots: 0,
        prefill_chunk_size: 0,
    }
}

fn plan(buffers: Vec<BufferBinding>) -> LoadPlan {
    LoadPlan {
        reservations: Vec::new(),
        allocations: vec![Allocation {
            name: "device-5".to_string(),
            va: 0x1000_0000,
            size: 1 << 24,
            declared: 1 << 24,
            storage: String::new(),
            extents: 0,
            stored: 0,
            arena: 0,
            memory: ember_core::manifest::Memory::Device,
        }],
        model_bytes: 0,
        stored_bytes: 0,
        modules: 0,
        kernels: 0,
        graphs: 0,
        concurrency: 16,
        state_pool_bytes: 0,
        scheduler_buffers: 0,
        buffers,
        violations: Vec::new(),
        notes: Vec::new(),
    }
}

fn buffer(name: &str, capacity: u64, shape: &[u64]) -> BufferBinding {
    BufferBinding {
        name: name.to_string(),
        capacity,
        dtype: "int64".to_string(),
        shape: shape.to_vec(),
        device: Some("device-5".to_string()),
        offset: Some(0),
        arena_selector: None,
    }
}

/// `prefill256` names 256 but its captured position buffer holds 133.
/// Only that graph is narrow; the 128 and 512 buckets match their names.
fn narrow_package(with_512: bool) -> (PackageContracts, LoadPlan) {
    let mut graphs = vec![
        graph("init1", kind::INIT, ""),
        graph("prefill128", kind::PREFILL, "prefill128_positions"),
        graph("prefill256", kind::PREFILL, "prefill256_positions"),
        graph("snapshot1", kind::SNAPSHOT, ""),
    ];
    let mut buffers = vec![
        buffer("token_ids", 4_096 * 8, &[4_096]),
        buffer("prefill128_positions", 128 * 3 * 8, &[128, 3]),
        // The captured 256 bucket is one row short of its name: 133 tokens.
        buffer("prefill256_positions", 133 * 3 * 8, &[133, 3]),
    ];
    if with_512 {
        graphs.insert(
            3,
            graph("prefill512", kind::PREFILL, "prefill512_positions"),
        );
        buffers.push(buffer("prefill512_positions", 512 * 3 * 8, &[512, 3]));
    }
    (package(graphs), plan(buffers))
}

fn request(pkg: &PackageContracts, plan: &LoadPlan, ids: &[u32]) -> Result<Vec<Report>> {
    let names = [
        "init1".to_string(),
        "prefill256".to_string(),
        "snapshot1".to_string(),
    ];
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let windows = [None, Some((0, ids.len())), None];
    let (_, reports) = ladder(
        pkg,
        plan,
        &refs,
        ids,
        None,
        8,
        &ember_core::stage::Sampling::default(),
        &[],
        &windows,
        Placement::default(),
    )?;
    Ok(reports)
}

/// A prompt one token past the captured 133-row buffer is prefilled by the
/// 512 bucket instead of overflowing `prefill256`. This is the failure:
/// every prompt of 134 or more tokens answered "prefill256 published no
/// token"; the ladder chose the graph by its name, not its staged shape.
#[test]
fn a_window_past_the_captured_shape_uses_a_wider_bucket() {
    let (pkg, plan) = narrow_package(true);
    let ids: Vec<u32> = (0..134).collect();
    let reports = request(&pkg, &plan, &ids).expect("the ladder fits the window");
    assert_eq!(
        reports.iter().map(|r| r.graph.as_str()).collect::<Vec<_>>(),
        ["init1", "prefill512", "snapshot1"],
        "the narrow 256 bucket is replaced, not launched"
    );
    assert_eq!(
        (reports[1].prompt_start, reports[1].prompt_end),
        (0, 134),
        "the whole prompt stays one launch when a bucket is wide enough"
    );
}

/// The final-chunk guard only re-cuts a remainder still on `prefill256`.
/// When the captured-shape fit has already moved a 134..256-token window
/// to a wider bucket, the guard leaves that bucket as the final launch:
/// the narrow-capture package's 133-row `prefill256` becomes
/// one `prefill512`, not a `prefill128` split.
#[test]
fn a_narrow_capture_fit_keeps_its_wider_final_bucket() {
    for len in [134usize, 200, 256] {
        let (pkg, plan) = narrow_package(true);
        let ids: Vec<u32> = (0..len as u32).collect();
        let reports = request(&pkg, &plan, &ids).expect("the ladder fits the prompt");
        assert_eq!(
            reports.iter().map(|r| r.graph.as_str()).collect::<Vec<_>>(),
            ["init1", "prefill512", "snapshot1"],
            "{len} tokens"
        );
        assert!(
            reports[1].sample,
            "the fitted 512 bucket is the final launch"
        );
    }
}

/// When no declared bucket is wide enough, the window is cut at the graph's
/// staged capacity and each piece uses the smallest bucket that holds it.
#[test]
fn a_window_with_no_wide_bucket_is_cut_at_the_captured_shape() {
    let (pkg, plan) = narrow_package(false);
    let ids: Vec<u32> = (0..200).collect();
    let reports = request(&pkg, &plan, &ids).expect("the ladder splits the window");
    assert_eq!(
        reports.iter().map(|r| r.graph.as_str()).collect::<Vec<_>>(),
        ["init1", "prefill256", "prefill128", "snapshot1"],
        "133 rows on the captured bucket, the 67-token tail on the 128 bucket"
    );
    assert_eq!((reports[1].prompt_start, reports[1].prompt_end), (0, 133));
    assert_eq!((reports[2].prompt_start, reports[2].prompt_end), (133, 200));
}

/// A window the named graph cannot hold is split at the captured shape.
/// When that window is the FINAL (sampling) one, the sampling launch is
/// inserted after the pre-fit name count: the serve path must budget its
/// stored ladder by the fitted report count, or it stops before the only
/// launch that publishes and decodes from `pending -1`.
#[test]
fn a_split_final_window_is_the_ladders_sampling_launch() {
    let graphs = vec![
        graph("init1", kind::INIT, ""),
        graph("prefill128", kind::PREFILL, "prefill128_positions"),
        graph("prefill512", kind::PREFILL, "prefill512_positions"),
        graph("snapshot1", kind::SNAPSHOT, ""),
    ];
    let plan = plan(vec![
        buffer("token_ids", 4_096 * 8, &[4_096]),
        buffer("prefill128_positions", 128 * 3 * 8, &[128, 3]),
        // `prefill512` names 512 but its captured position buffer holds
        // 300 rows, and the package declares no rung between 300 and 512.
        buffer("prefill512_positions", 300 * 3 * 8, &[300, 3]),
    ]);
    let pkg = package(graphs);
    let ids: Vec<u32> = (0..400).collect();
    let names = ["init1".to_string(), "prefill512".to_string()];
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let (_, reports) = ladder(
        &pkg,
        &plan,
        &refs,
        &ids,
        None,
        8,
        &ember_core::stage::Sampling::default(),
        &[],
        &[],
        Placement::default(),
    )
    .expect("the 400-token window is split at the captured shape");
    assert_eq!(
        reports.iter().map(|r| r.graph.as_str()).collect::<Vec<_>>(),
        ["init1", "prefill512", "prefill128"],
        "300 rows on the captured bucket, the 100-token tail on prefill128"
    );
    assert!(!reports[1].sample, "the split's first launch is not final");
    assert!(
        reports[2].sample,
        "the inserted trailing launch is the sampling launch"
    );
    assert_eq!((reports[2].prompt_start, reports[2].prompt_end), (300, 400));
    assert!(
        reports.len() > refs.len(),
        "the fitted ladder is longer than the planned names; a pre-fit \
         decode budget stops before the sampler"
    );
}

/// The `default_ladder` form has no explicit windows. The serve path uses
/// it when MTP and prefix cache are off, and that is the path the
/// failures ran on: the fit must reconstruct the window from the graph name
/// rather than assume an explicit window was supplied.
#[test]
fn a_windowless_prefill_is_fitted_from_its_name() {
    let (pkg, plan) = narrow_package(true);
    let ids: Vec<u32> = (0..134).collect();
    let names = vec!["init1", "prefill256", "snapshot1"];
    let (_, reports) = ladder(
        &pkg,
        &plan,
        &names,
        &ids,
        None,
        8,
        &ember_core::stage::Sampling::default(),
        &[],
        &[],
        Placement::default(),
    )
    .expect("the windowless ladder fits the prompt");
    assert_eq!(
        reports.iter().map(|r| r.graph.as_str()).collect::<Vec<_>>(),
        ["init1", "prefill512", "snapshot1"],
        "a 134-token windowless prefill cannot stay on the 133-row bucket"
    );
}

/// A package whose buffers match their names keeps its exact ladder: the
/// fit only changes a window the named graph cannot hold.
#[test]
fn a_matching_shape_keeps_the_named_bucket() {
    let (pkg, plan) = narrow_package(true);
    let ids: Vec<u32> = (0..100).collect();
    let reports = request(&pkg, &plan, &ids).expect("the ladder stages the 100 ids");
    assert_eq!(
        reports.iter().map(|r| r.graph.as_str()).collect::<Vec<_>>(),
        ["init1", "prefill256", "snapshot1"],
        "a 100-token window fits prefill256"
    );
}

/// A final window in 129..=133 fits the captured 133-row buffer, so by
/// default it is one `prefill256` sampling launch. The diagnostic avoidance
/// re-cuts it into two 128-token launches.
#[test]
fn a_final_129_to_133_window_uses_prefill256_unless_the_switch_cuts_it() {
    for len in [129usize, 130, 131, 132, 133] {
        let (pkg, plan) = narrow_package(false);
        let ids: Vec<u32> = (0..len as u32).collect();
        let reports = request(&pkg, &plan, &ids).expect("the ladder stages the prompt");
        assert_eq!(
            reports.iter().map(|r| r.graph.as_str()).collect::<Vec<_>>(),
            ["init1", "prefill256", "snapshot1"],
            "{len} tokens"
        );
        assert_eq!((reports[1].prompt_start, reports[1].prompt_end), (0, len));
        assert!(reports[1].sample, "the package rung is the sampling launch");

        let avoided = crate::prefill_policy::with_prefill256_avoidance(true, || {
            request(&pkg, &plan, &ids)
        })
        .expect("the diagnostic ladder stages the prompt");
        assert_eq!(
            avoided.iter().map(|r| r.graph.as_str()).collect::<Vec<_>>(),
            ["init1", "prefill128", "prefill128", "snapshot1"],
            "{len} tokens under the diagnostic"
        );
        assert_eq!((avoided[1].prompt_start, avoided[1].prompt_end), (0, 128));
        assert_eq!((avoided[2].prompt_start, avoided[2].prompt_end), (128, len));
        assert!(
            !avoided[1].sample,
            "the first 128-token launch is not final"
        );
        assert!(avoided[2].sample, "the trailing prefill128 samples");
    }
}

/// The windowless `default_ladder` form reconstructs the 129-token window
/// from `prefill256`'s name; it uses that rung by default and re-cuts it
/// only under the diagnostic switch.
#[test]
fn a_windowless_final_256_bucket_uses_prefill256_by_default() {
    let (pkg, plan) = narrow_package(false);
    let ids: Vec<u32> = (0..129).collect();
    let names = vec!["init1", "prefill256", "snapshot1"];
    let run = || {
        ladder(
            &pkg,
            &plan,
            &names,
            &ids,
            None,
            8,
            &ember_core::stage::Sampling::default(),
            &[],
            &[],
            Placement::default(),
        )
        .expect("the windowless ladder builds")
    };
    let (_, reports) = run();
    assert_eq!(
        reports.iter().map(|r| r.graph.as_str()).collect::<Vec<_>>(),
        ["init1", "prefill256", "snapshot1"]
    );
    let (_, avoided) = crate::prefill_policy::with_prefill256_avoidance(true, run);
    assert_eq!(
        avoided.iter().map(|r| r.graph.as_str()).collect::<Vec<_>>(),
        ["init1", "prefill128", "prefill128", "snapshot1"]
    );
}

/// The ladder's widest-rung cap uses the captured buffer, not the name:
/// `prefill256` holding 133 rows is a 133-token rung.
#[test]
fn the_widest_captured_rung_uses_the_buffer_not_the_name() {
    let (pkg, plan) = narrow_package(false);
    assert_eq!(pkg.widest_prefill_bucket(), 256, "the names say 256");
    assert_eq!(
        pkg.widest_prefill_capacity(&plan),
        133,
        "the signed capture holds 133 rows"
    );
}

fn scheduler_input(name: &str, source: u64, indexing: u64) -> ContractInput {
    ContractInput {
        name: name.to_string(),
        source,
        indexing,
        value_offset: 0,
        padding: 0,
        tensor: None,
    }
}

/// A prefill graph that stages the scheduler rows this test reads back:
/// its token window, positions, query length, consumed cursor and sample
/// flag.
fn dense_prefill(name: &str, positions: &str) -> GraphContract {
    GraphContract {
        pending_token: None,
        name: name.to_string(),
        kind: kind::PREFILL,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs: vec![
            input("token_ids", 7),
            input(positions, 10),
            scheduler_input(
                "query_lengths",
                5,
                ember_core::stage_contract::indexing::SUBMISSION_ROW,
            ),
            scheduler_input(
                "sample_enabled",
                6,
                ember_core::stage_contract::indexing::SUBMISSION_ROW,
            ),
            scheduler_input(
                "consumed_tokens",
                19,
                ember_core::stage_contract::indexing::SUBMISSION_ROW,
            ),
        ],
    }
}

/// A package with two dense rungs and the whole prompt's token buffer.
/// `prefill4096` is wide enough to take a 4,000-token prompt in one launch;
/// `prefill128` is the fixed-chunk control.
fn dense_rung_package() -> (PackageContracts, LoadPlan) {
    let graphs = vec![
        graph("init1", kind::INIT, ""),
        dense_prefill("prefill128", "prefill128_positions"),
        dense_prefill("prefill4096", "prefill4096_positions"),
        graph("snapshot1", kind::SNAPSHOT, ""),
    ];
    let buffers = vec![
        buffer("token_ids", 4_096 * 8, &[4_096]),
        buffer("prefill128_positions", 128 * 3 * 8, &[128, 3]),
        buffer("prefill4096_positions", 4_096 * 3 * 8, &[4_096, 3]),
        buffer("query_lengths", 8, &[1]),
        buffer("sample_enabled", 4, &[1]),
        buffer("consumed_tokens", 8, &[1]),
    ];
    (package(graphs), plan(buffers))
}

fn stage_chunks(
    pkg: &PackageContracts,
    plan: &LoadPlan,
    ids: &[u32],
    chunks: &[crate::prefill_policy::Chunk],
) -> (ember_core::Frame, Vec<Report>) {
    let mut names = vec!["init1".to_string()];
    let mut windows = vec![None];
    for chunk in chunks {
        names.push(chunk.name.clone());
        windows.push(Some((chunk.start, chunk.end)));
    }
    names.push("snapshot1".to_string());
    windows.push(None);
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    ladder(
        pkg,
        plan,
        &refs,
        ids,
        None,
        1,
        &ember_core::stage::Sampling::default(),
        &[],
        &windows,
        Placement::default(),
    )
    .expect("the dense rungs stage the prompt")
}

fn i64s(write: &ember_core::FrameWrite) -> Vec<i64> {
    write
        .data
        .as_deref()
        .expect("a staging write carries its bytes")
        .as_chunks::<8>()
        .0
        .iter()
        .map(|chunk| i64::from_le_bytes(*chunk))
        .collect()
}

fn i32s(write: &ember_core::FrameWrite) -> Vec<i32> {
    write
        .data
        .as_deref()
        .expect("a staging write carries its bytes")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| i32::from_le_bytes(*chunk))
        .collect()
}

/// The token and state handoff at every prefill boundary is the same on
/// the fixed-128 ladder and a wider chunk ladder: each launch stages its
/// own window, the windows tile the prompt once, only the final prefill
/// samples, and the closing snapshot records the prompt's consumed count.
/// The graph shapes differ, so per-token logits are not promised identical;
/// the request-state chain is what this pins.
#[test]
fn wider_chunks_keep_the_same_token_and_state_handoff() {
    let (pkg, plan) = dense_rung_package();
    let ids: Vec<u32> = (0..4_000).collect();
    let rungs = vec![
        (128usize, "prefill128".to_string()),
        (4096, "prefill4096".to_string()),
    ];
    let fixed = crate::prefill_policy::chunk_ladder(ids.len(), 128, &rungs);
    let ladder = crate::prefill_policy::chunk_ladder(ids.len(), 4096, &rungs);
    assert_eq!(fixed.len(), 32, "4,000 tokens in 128-token launches");
    assert_eq!(ladder.len(), 1, "4,000 tokens fit one 4,096 rung");

    let (fixed_frame, fixed_reports) = stage_chunks(&pkg, &plan, &ids, &fixed);
    let (ladder_frame, ladder_reports) = stage_chunks(&pkg, &plan, &ids, &ladder);

    for (frame, reports, chunks) in [
        (&fixed_frame, &fixed_reports, &fixed),
        (&ladder_frame, &ladder_reports, &ladder),
    ] {
        let prefill: Vec<usize> = reports
            .iter()
            .enumerate()
            .filter(|(_, report)| report.graph.starts_with("prefill"))
            .map(|(index, _)| index)
            .collect();
        assert_eq!(prefill.len(), chunks.len());
        let mut staged = Vec::new();
        for (position, &index) in prefill.iter().enumerate() {
            let chunk = &chunks[position];
            let tokens = frame
                .find(index, "token_ids")
                .map(i64s)
                .expect("every prefill stages its token window");
            let expected: Vec<i64> = ids[chunk.start..chunk.end]
                .iter()
                .map(|token| i64::from(*token))
                .collect();
            assert_eq!(tokens, expected, "launch {position} stages its own window");
            staged.extend(tokens);

            let consumed = frame
                .find(index, "consumed_tokens")
                .map(i64s)
                .expect("the prefill stages its consumed cursor");
            assert_eq!(consumed[0], chunk.start as i64);
            let lengths = frame
                .find(index, "query_lengths")
                .map(i64s)
                .expect("the prefill stages its query length");
            assert_eq!(lengths[0], (chunk.end - chunk.start) as i64);
            let sampled = frame
                .find(index, "sample_enabled")
                .map(i32s)
                .expect("the prefill stages its sample flag");
            assert_eq!(
                sampled[0],
                i32::from(position + 1 == prefill.len()),
                "only the final prefill samples"
            );
            assert_eq!(
                (reports[index].prompt_start, reports[index].prompt_end),
                (chunk.start, chunk.end)
            );
        }
        let staged_ids: Vec<u32> = staged.iter().map(|id| *id as u32).collect();
        assert_eq!(staged_ids, ids, "the prompt is staged once, in order");
        assert!(
            reports
                .last()
                .is_some_and(|report| report.graph == "snapshot1"),
            "the ladder closes with the snapshot that consumes the request state"
        );
    }
}
