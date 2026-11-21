//! The sampler sentinel and pending page. Moved out of `contract_stage.rs` unchanged.
use super::{
    decode_batch, ladder_with_audio, BatchLane, DecodeStaging, PackageContracts, Placement,
};
use ember_core::contract::{GraphContract, ModelContract};
use ember_core::plan::{Allocation, BufferBinding, LoadPlan};
use ember_core::stage::Sampling;
use ember_core::Memory;

fn graph(
    name: &str,
    kind: u64,
    inputs: Vec<ember_core::contract::ContractInput>,
) -> GraphContract {
    GraphContract {
        pending_token: None,
        name: name.to_string(),
        kind,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs,
    }
}

fn package(graphs: Vec<GraphContract>) -> PackageContracts {
    PackageContracts {
        path: "synthetic-grammar.safetensors".into(),
        model: ModelContract {
            version: 1,
            vocabulary: 262_144,
            vision: Default::default(),
            cache: Default::default(),
            frontend: Default::default(),
            audio: None,
            graphs,
        },
        frontend: Default::default(),
        max_sequence_tokens: 2_048,
        serving_page_tokens: 0,
        serving_concurrency: 0,
        serving_model_id: String::new(),
        serving_snapshots: 0,
        prefill_chunk_size: 0,
    }
}

fn plan(pages: u64) -> LoadPlan {
    LoadPlan {
        reservations: Vec::new(),
        allocations: vec![Allocation {
            name: "device-5".to_string(),
            va: 0x1000_0000,
            size: 1 << 30,
            declared: 1 << 30,
            storage: String::new(),
            extents: 0,
            stored: 0,
            arena: 0,
            memory: Memory::Device,
        }],
        model_bytes: 0,
        stored_bytes: 0,
        modules: 0,
        kernels: 0,
        graphs: 0,
        concurrency: 4,
        state_pool_bytes: 0,
        scheduler_buffers: 0,
        buffers: vec![BufferBinding {
            name: "request_pending_token".to_string(),
            capacity: pages * 8,
            dtype: "int64".to_string(),
            shape: vec![pages],
            device: Some("device-5".to_string()),
            offset: Some(0),
            arena_selector: None,
        }],
        violations: Vec::new(),
        notes: Vec::new(),
    }
}

fn sentinel(write: &ember_core::FrameWrite) -> (u64, Vec<u8>) {
    assert_eq!(write.buffer, "request_pending_token");
    assert_eq!(write.len, 8);
    (write.offset, write.data.clone().expect("sentinel bytes"))
}

/// Every sampling launch must start with the fail-closed sentinel in the
/// page the sampler publishes to. Without it a sampler that returns without
/// writing (an all-zero grammar row) leaves 0 in a fresh slot and the
/// completion kernel records token 0; with it the readback can tell that no
/// token was published.
#[test]
fn sampling_launches_stage_the_sampler_sentinel() {
    let pkg = package(vec![
        graph("init1", 1, vec![]),
        graph("prefill64", 4, vec![]),
        graph("decode1", 5, vec![]),
    ]);
    let plan = plan(8);
    let ids = [1u32, 2, 3, 4];
    let (frame, reports) = ladder_with_audio(
        &pkg,
        &plan,
        &["init1", "prefill64", "decode1"],
        &ids,
        None,
        2,
        &Sampling::default(),
        &[],
        None,
        &[None, Some((0, 4)), None],
        Placement::default(),
    )
    .expect("the ladder builds");
    assert!(!reports[0].sample, "init does not sample");
    assert!(reports[1].sample && reports[2].sample);
    let init: Vec<_> = frame
        .block(0)
        .into_iter()
        .filter(|w| w.buffer == "request_pending_token")
        .collect();
    assert!(init.is_empty(), "a non-sampling launch stages no sentinel");
    for launch in [1usize, 2] {
        let writes: Vec<_> = frame
            .block(launch)
            .into_iter()
            .filter(|w| w.buffer == "request_pending_token")
            .collect();
        assert_eq!(
            writes.len(),
            1,
            "launch {launch} needs exactly one sentinel"
        );
        assert_eq!(sentinel(writes[0]).0, 0, "slot 0 page");
        assert_eq!(sentinel(writes[0]).1, (-1i64).to_le_bytes());
    }
}

#[test]
fn the_sentinel_follows_the_request_slot_and_skips_consumed_pages() {
    let pkg = package(vec![graph("prefill64", 4, vec![])]);
    let plan = plan(8);
    let ids = [1u32, 2, 3, 4];
    let (frame, _) = ladder_with_audio(
        &pkg,
        &plan,
        &["prefill64"],
        &ids,
        None,
        1,
        &Sampling::default(),
        &[],
        None,
        &[None],
        Placement {
            slot: 3,
            ..Placement::default()
        },
    )
    .expect("the ladder builds");
    let writes: Vec<_> = frame
        .block(0)
        .into_iter()
        .filter(|w| w.buffer == "request_pending_token")
        .collect();
    assert_eq!(writes.len(), 1);
    assert_eq!(sentinel(writes[0]).0, 3 * 8, "the request's own page");

    // A graph that consumes the page as an input keeps the contract's value:
    // the predicate that suppresses the sentinel names the buffer.
    let consumed = graph(
        "prefill64",
        4,
        vec![ember_core::contract::ContractInput {
            name: "request_pending_token".to_string(),
            source: 8,
            indexing: 0,
            value_offset: 0,
            padding: 0,
            tensor: None,
        }],
    );
    assert!(super::binds_pending_token(&consumed));
    assert!(!super::binds_pending_token(&graph("prefill64", 4, vec![])));
}

/// The batched decode publishes through the same page, one per compact lane
/// row. Both rows must carry the sentinel before the launch. The lane's
/// pending value is a real published token here: a non-negative token id is
/// what the prefill seam hands to decode (the sentinel itself is refused by
/// `a_batched_decode_refuses_the_no_publication_sentinel`).
#[test]
fn a_batched_decode_stages_one_sentinel_per_lane() {
    let pkg = package(vec![graph("decode1", 5, vec![])]);
    let plan = plan(8);
    let lane = |slot: i64| BatchLane {
        slot,
        state_slot: 1,
        generation: 1,
        consumed: 0,
        pending: slot,
        tokens: vec![slot as u32],
        pages: vec![0],
        sampling: Sampling::default(),
        budget: 2,
    };
    let (frame, report) = decode_batch(
        &pkg,
        &plan,
        "decode1",
        &[lane(0), lane(1)],
        &Sampling::default(),
        2,
        &[1, 106],
        7,
        DecodeStaging::PhysicalSlot,
        false,
    )
    .expect("the batch stages");
    assert!(report.sample);
    let writes: Vec<_> = frame
        .block(0)
        .into_iter()
        .filter(|w| w.buffer == "request_pending_token")
        .collect();
    assert_eq!(writes.len(), 2);
    let mut offsets: Vec<u64> = writes.iter().map(|w| sentinel(w).0).collect();
    offsets.sort_unstable();
    assert_eq!(offsets, vec![0, 8]);
    assert!(writes
        .iter()
        .all(|w| sentinel(w).1 == (-1i64).to_le_bytes()));
}

/// A wave is not compact: a lane's physical request slot is where the
/// sampler sentinel must land, whether the slots are an exact-width
/// sub-wave (8+2 writes 8,9) or have a hole (0,2). Staging by the lane's
/// position in the launch would leave those pages stale and overwrite the
/// first sub-wave's rows.
#[test]
fn a_batched_decode_stages_sentinels_at_physical_slots() {
    let pkg = package(vec![graph("decode1", 5, vec![])]);
    let plan = plan(16);
    let lane = |slot: i64| BatchLane {
        slot,
        state_slot: slot,
        generation: 1,
        consumed: 0,
        pending: slot,
        tokens: vec![slot as u32],
        pages: vec![0],
        sampling: Sampling::default(),
        budget: 2,
    };
    let cases: [(Vec<i64>, Vec<u64>); 2] = [
        (vec![8, 9], vec![8 * 8, 9 * 8]),
        (vec![0, 2], vec![0, 2 * 8]),
    ];
    for (slots, expected) in cases {
        let lanes: Vec<BatchLane> = slots.iter().map(|slot| lane(*slot)).collect();
        let (frame, report) = decode_batch(
            &pkg,
            &plan,
            "decode1",
            &lanes,
            &Sampling::default(),
            2,
            &[1, 106],
            7,
            DecodeStaging::PhysicalSlot,
            false,
        )
        .expect("the batch stages");
        assert!(report.sample);
        let writes: Vec<_> = frame
            .block(0)
            .into_iter()
            .filter(|w| w.buffer == "request_pending_token")
            .collect();
        assert_eq!(writes.len(), lanes.len(), "one sentinel per lane");
        assert!(writes
            .iter()
            .all(|w| sentinel(w).1 == (-1i64).to_le_bytes()));
        let mut offsets: Vec<u64> = writes.iter().map(|w| sentinel(w).0).collect();
        offsets.sort_unstable();
        assert_eq!(
            offsets, expected,
            "slots {slots:?} stage at the physical row"
        );
        if slots[0] == 8 {
            assert!(
                !offsets.contains(&0) && !offsets.contains(&8),
                "the compact positions 0,1 are not written: {offsets:?}"
            );
        }
    }
}

/// A batched decode must never stage the prefill no-publication sentinel as
/// a token. The prefill seam settles that lane (grammar stop / named plain
/// failure); this refusal is the last production seam before `token_ids` and
/// `pending_token_ids` are written, so a regression cannot feed -1 to a
/// decode graph. Token 0 is a real publication and is not refused.
#[test]
fn a_batched_decode_refuses_the_no_publication_sentinel() {
    let pkg = package(vec![graph("decode1", 5, vec![])]);
    let plan = plan(8);
    let lane = |pending: i64| BatchLane {
        slot: 0,
        state_slot: 1,
        generation: 1,
        consumed: 0,
        pending,
        tokens: vec![pending.max(0) as u32],
        pages: vec![0],
        sampling: Sampling::default(),
        budget: 2,
    };
    let err = match decode_batch(
        &pkg,
        &plan,
        "decode1",
        &[lane(-1)],
        &Sampling::default(),
        2,
        &[1, 106],
        7,
        DecodeStaging::PhysicalSlot,
        false,
    ) {
        Ok(_) => panic!("the sentinel must be refused before any token is staged"),
        Err(err) => err,
    };
    let message = format!("{err}");
    assert!(message.contains("no published token"), "{message}");
    assert!(message.contains("pending -1"), "{message}");
    // Ordinary token 0 remains a publication and still stages.
    decode_batch(
        &pkg,
        &plan,
        "decode1",
        &[lane(0)],
        &Sampling::default(),
        2,
        &[1, 106],
        7,
        DecodeStaging::PhysicalSlot,
        false,
    )
    .expect("token 0 is a real sampled token, not the sentinel");
}

/// The DSV41 shape: a decode graph names `request_pending_token` in field 7
/// instead of binding it as a host input. The page holds the token the
/// previous launch sampled, and the graph consumes it. Staging the
/// fail-closed sentinel over it makes every decode step consume `-1` and
/// publish nothing; the launch must keep the previous sample instead.
#[test]
fn a_decode_that_names_the_pending_page_is_not_sentinel_overwritten() {
    let mut decode = graph("decode1", 5, vec![]);
    decode.pending_token = Some("request_pending_token".to_string());
    let pkg = package(vec![
        graph("init1", 1, vec![]),
        graph("prefill64", 4, vec![]),
        decode,
    ]);
    let plan = plan(8);
    let ids = [1u32, 2, 3, 4];
    let (frame, reports) = ladder_with_audio(
        &pkg,
        &plan,
        &["init1", "prefill64", "decode1"],
        &ids,
        None,
        2,
        &Sampling::default(),
        &[],
        None,
        &[None, Some((0, 4)), None],
        Placement::default(),
    )
    .expect("the ladder builds");
    assert!(reports[2].pending_input, "decode consumes the page");
    assert!(
        frame
            .block(2)
            .iter()
            .all(|w| w.buffer != "request_pending_token"),
        "the decode launch must not replace the previous sample with the sentinel"
    );
    // The prefill keeps its sentinel: the reference requires pending < 0
    // before a prefill, and the prefill's own sample is the first token.
    let prefill: Vec<_> = frame
        .block(1)
        .into_iter()
        .filter(|w| w.buffer == "request_pending_token")
        .collect();
    assert_eq!(prefill.len(), 1);
    assert_eq!(sentinel(prefill[0]).1, (-1i64).to_le_bytes());
}

/// A prefill that names the pending page still receives the sentinel: the
/// exclusion is for decode-family launches only, because a prefill's own
/// launch publishes the first token and the reference requires the page
/// negative before it runs.
#[test]
fn a_prefill_that_names_the_pending_page_still_gets_the_sentinel() {
    let mut prefill = graph("prefill64", 4, vec![]);
    prefill.pending_token = Some("request_pending_token".to_string());
    let pkg = package(vec![prefill]);
    let plan = plan(8);
    let ids = [1u32, 2, 3, 4];
    let (frame, reports) = ladder_with_audio(
        &pkg,
        &plan,
        &["prefill64"],
        &ids,
        None,
        1,
        &Sampling::default(),
        &[],
        None,
        &[Some((0, 4))],
        Placement::default(),
    )
    .expect("the ladder builds");
    assert!(!reports[0].pending_input);
    let writes: Vec<_> = frame
        .block(0)
        .into_iter()
        .filter(|w| w.buffer == "request_pending_token")
        .collect();
    assert_eq!(writes.len(), 1);
    assert_eq!(sentinel(writes[0]).1, (-1i64).to_le_bytes());
}

/// A decode that names a different page is not a consumer of the sampler
/// output page, so the sentinel still guards its publication.
#[test]
fn a_decode_naming_another_page_keeps_the_sentinel() {
    let mut decode = graph("decode1", 5, vec![]);
    decode.pending_token = Some("draft_token".to_string());
    let pkg = package(vec![graph("prefill64", 4, vec![]), decode]);
    let plan = plan(8);
    let ids = [1u32, 2, 3, 4];
    let (frame, reports) = ladder_with_audio(
        &pkg,
        &plan,
        &["prefill64", "decode1"],
        &ids,
        None,
        2,
        &Sampling::default(),
        &[],
        None,
        &[Some((0, 4)), None],
        Placement::default(),
    )
    .expect("the ladder builds");
    assert!(!reports[1].pending_input);
    let writes: Vec<_> = frame
        .block(1)
        .into_iter()
        .filter(|w| w.buffer == "request_pending_token")
        .collect();
    assert_eq!(writes.len(), 1);
    assert_eq!(sentinel(writes[0]).1, (-1i64).to_le_bytes());
}

/// The batched decode path uses the same predicate: a graph that consumes
/// the page owns it, and the page holds the previous step's token rather
/// than a sentinel.
#[test]
fn a_batched_decode_that_consumes_the_pending_page_stages_no_sentinel() {
    let mut decode = graph("decode1", 5, vec![]);
    decode.pending_token = Some("request_pending_token".to_string());
    let pkg = package(vec![decode]);
    let plan = plan(8);
    let lane = BatchLane {
        slot: 0,
        state_slot: 1,
        generation: 1,
        consumed: 0,
        pending: 7,
        tokens: vec![7],
        pages: vec![0],
        sampling: Sampling::default(),
        budget: 2,
    };
    let (frame, report) = decode_batch(
        &pkg,
        &plan,
        "decode1",
        &[lane],
        &Sampling::default(),
        2,
        &[1, 106],
        7,
        DecodeStaging::PhysicalSlot,
        false,
    )
    .expect("the batch stages");
    assert!(report.pending_input);
    assert!(
        frame
            .block(0)
            .iter()
            .all(|w| w.buffer != "request_pending_token"),
        "the page carries the consumed token, not a sentinel"
    );
}
