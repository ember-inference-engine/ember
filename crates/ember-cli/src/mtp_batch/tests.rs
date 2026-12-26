use super::*;
use crate::mtp_serve::{PackageEligibility, SpecPackageFacts, SpeculativeCatalog};
use ember_core::mtp::{DeviceLane, End, RecordFault, SpecGraph};
use ember_core::{LoadPlan, Metadata};

const EOS: u32 = 248044;
const VOCAB: u32 = 248320;

/// The round frame's static control inputs are written once; only the
/// submission sequence, the frame parity and a changed length row are
/// copied after that. A buffer absent for one round is rewritten when it
/// returns, so a gap cannot preserve a device-side mutation.
#[test]
fn the_round_stager_uploads_only_bytes_that_changed() {
    const PAGE_VA: u64 = 0x1000;
    const STATE_VA: u64 = 0x2000;
    const SLOTS_VA: u64 = 0x3000;
    const LENGTH_VA: u64 = 0x4000;
    const SEQ_VA: u64 = 0x5000;
    const FRAME_VA: u64 = 0x6000;
    let page = vec![7u8; 1024];
    let state = vec![1u8; 64];
    let slots = vec![0xffu8; 128];
    let length = 8i64.to_le_bytes();
    let frame = 0i32.to_le_bytes();
    let mut stager = RoundStager::new();

    stager.begin_round();
    assert!(stager.changed(PAGE_VA, &page));
    assert!(stager.changed(STATE_VA, &state));
    assert!(stager.changed(SLOTS_VA, &slots));
    assert!(stager.changed(LENGTH_VA, &length));
    assert!(stager.changed(SEQ_VA, &1i64.to_le_bytes()));
    assert!(stager.changed(FRAME_VA, &frame));
    stager.end_round();
    assert_eq!(stager.uploads, 6);
    assert_eq!(stager.bytes, 1024 + 64 + 128 + 8 + 8 + 4);
    assert_eq!(stager.skipped, 0);

    // Round 2: only the submission sequence moves.
    stager.begin_round();
    assert!(!stager.changed(PAGE_VA, &page));
    assert!(!stager.changed(STATE_VA, &state));
    assert!(!stager.changed(SLOTS_VA, &slots));
    assert!(!stager.changed(LENGTH_VA, &length));
    assert!(stager.changed(SEQ_VA, &2i64.to_le_bytes()));
    assert!(!stager.changed(FRAME_VA, &frame));
    stager.end_round();
    assert_eq!(stager.uploads, 1);
    assert_eq!(stager.bytes, 8);
    assert_eq!(stager.skipped, 5);
    assert_eq!(stager.skipped_bytes, 1024 + 64 + 128 + 8 + 4);

    // Round 3: the sequence and the frame parity both move.
    stager.begin_round();
    assert!(!stager.changed(PAGE_VA, &page));
    assert!(!stager.changed(STATE_VA, &state));
    assert!(!stager.changed(SLOTS_VA, &slots));
    assert!(!stager.changed(LENGTH_VA, &length));
    assert!(stager.changed(SEQ_VA, &3i64.to_le_bytes()));
    assert!(stager.changed(FRAME_VA, &1i32.to_le_bytes()));
    stager.end_round();
    assert_eq!(stager.uploads, 2);
    assert_eq!(stager.bytes, 12);
    assert_eq!(stager.skipped, 4);

    // Round 4: the state write is absent. Round 5 reintroduces it with the
    // round-1 bytes; it must be copied again because it was not staged in
    // the immediately preceding round.
    stager.begin_round();
    assert!(!stager.changed(PAGE_VA, &page));
    assert!(!stager.changed(SLOTS_VA, &slots));
    assert!(!stager.changed(LENGTH_VA, &length));
    assert!(!stager.changed(SEQ_VA, &3i64.to_le_bytes()));
    assert!(!stager.changed(FRAME_VA, &1i32.to_le_bytes()));
    stager.end_round();
    assert_eq!(stager.uploads, 0);
    assert_eq!(stager.skipped, 5);

    stager.begin_round();
    assert!(!stager.changed(PAGE_VA, &page));
    assert!(stager.changed(STATE_VA, &state));
    assert!(!stager.changed(SLOTS_VA, &slots));
    assert!(!stager.changed(LENGTH_VA, &length));
    assert!(!stager.changed(SEQ_VA, &3i64.to_le_bytes()));
    assert!(!stager.changed(FRAME_VA, &1i32.to_le_bytes()));
    stager.end_round();
    assert_eq!(stager.uploads, 1);
    assert_eq!(stager.bytes, 64);
}

/// A zero-fill write is compared without allocating the fill on a hit and
/// is copied when its length changes.
#[test]
fn the_round_stager_handles_zero_fill_writes() {
    let mut stager = RoundStager::new();
    stager.begin_round();
    assert!(stager.changed_zero(0x7000, 16));
    assert_eq!(stager.bytes, 16);
    stager.end_round();

    stager.begin_round();
    assert!(!stager.changed_zero(0x7000, 16));
    assert_eq!(stager.skipped, 1);
    assert_eq!(stager.skipped_bytes, 16);
    stager.end_round();

    stager.begin_round();
    assert!(stager.changed_zero(0x7000, 8));
    assert_eq!(stager.uploads, 1);
    assert_eq!(stager.bytes, 8);
    stager.end_round();
}

#[test]
fn round_stager_generation_cache_matches_two_map_oracle_across_transitions() {
    #[derive(Default)]
    struct Oracle {
        previous: std::collections::HashMap<u64, Vec<u8>>,
        next: std::collections::HashMap<u64, Vec<u8>>,
        uploads: usize,
        skipped: usize,
        bytes: usize,
        skipped_bytes: usize,
    }
    impl Oracle {
        fn begin_round(&mut self) {
            self.next.clear();
            self.uploads = 0;
            self.skipped = 0;
            self.bytes = 0;
            self.skipped_bytes = 0;
        }
        fn changed(&mut self, va: u64, data: &[u8]) -> bool {
            if let Some(prev) = self.previous.get(&va) {
                if prev.as_slice() == data {
                    self.skipped += 1;
                    self.skipped_bytes += data.len();
                    self.next.insert(va, prev.clone());
                    return false;
                }
            }
            self.uploads += 1;
            self.bytes += data.len();
            self.next.insert(va, data.to_vec());
            true
        }
        fn changed_zero(&mut self, va: u64, len: usize) -> bool {
            if let Some(prev) = self.previous.get(&va) {
                if prev.len() == len && prev.iter().all(|&b| b == 0) {
                    self.skipped += 1;
                    self.skipped_bytes += len;
                    self.next.insert(va, prev.clone());
                    return false;
                }
            }
            self.uploads += 1;
            self.bytes += len;
            self.next.insert(va, vec![0u8; len]);
            true
        }
        fn end_round(&mut self) {
            self.previous = std::mem::take(&mut self.next);
        }
    }

    let mut fast = RoundStager::new();
    let mut oracle = Oracle::default();
    let mut rng = 0x1234_5678_9abc_def0u64;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    for round in 0..240usize {
        fast.begin_round();
        oracle.begin_round();
        if round % 29 == 7 {
            let va = 0x1000;
            let a = fast.changed(va, &[1, 2, 3]);
            let b = oracle.changed(va, &[1, 2, 3]);
            assert_eq!(a, b);
            fast.begin_round();
            oracle.begin_round();
        }
        let ops = if round == 100 { 300 } else { 18 };
        for op in 0..ops {
            let va = if round == 100 {
                0x5000_0000 + (op as u64) * 64
            } else {
                0x1000 + (next_u64() % 10) * 64
            };
            let mode = next_u64() % 5;
            let len = match next_u64() % 4 {
                0 => 0,
                1 => 7,
                2 => 16,
                _ => 35,
            };
            let (got, want) = match mode {
                0 => (fast.changed_zero(va, len), oracle.changed_zero(va, len)),
                1 => {
                    let zeros = vec![0u8; len];
                    (fast.changed(va, &zeros), oracle.changed(va, &zeros))
                }
                _ => {
                    let pat = ((next_u64() % 3) + 1) as u8;
                    let buf = vec![pat; len];
                    (fast.changed(va, &buf), oracle.changed(va, &buf))
                }
            };
            assert_eq!(got, want, "round={round} op={op} va={va:#x} mode={mode}");
            assert_eq!(
                (fast.uploads, fast.skipped, fast.bytes, fast.skipped_bytes),
                (
                    oracle.uploads,
                    oracle.skipped,
                    oracle.bytes,
                    oracle.skipped_bytes,
                ),
                "counter mismatch round={round} op={op}"
            );
        }
        fast.end_round();
        oracle.end_round();
        if round % 37 == 11 {
            fast.end_round();
            oracle.end_round();
        }
    }
}

/// The measured gb202 catalog: real graph selection and real per-lane
/// planning from `SpeculativeCatalog::plan`, not a hand-built wave.
fn catalog() -> SpeculativeCatalog {
    let raw: &'static [u8] = include_bytes!("../../../../fixtures/gb202-manifest.bin");
    let meta = Metadata::parse(raw, u64::MAX).expect("gb202 manifest");
    let model = meta.model_contract().expect("model contract");
    let dir = meta.directory().expect("directory");
    let plan = LoadPlan::build(&dir).expect("load plan");
    let facts = SpecPackageFacts::from_metadata(&meta, VOCAB);
    match SpeculativeCatalog::validate_package(&model, &plan, &facts)
        .expect("the measured gb202 surface validates")
    {
        PackageEligibility::Eligible(catalog) => catalog,
        other => panic!("gb202 must be eligible, got {other:?}"),
    }
}

/// The measured gb202 surface with its four-row graph renamed to the
/// ABI-6 packed four-by-eight shape: the cohort this test commits is the
/// one the GPU pass ran, at the width the record must carry.
fn packed_four_lane_catalog() -> SpeculativeCatalog {
    let raw: &'static [u8] = include_bytes!("../../../../fixtures/gb202-manifest.bin");
    let meta = Metadata::parse(raw, u64::MAX).expect("gb202 manifest");
    let mut model = meta.model_contract().expect("model contract");
    let mut graph = model
        .graphs
        .iter()
        .find(|graph| graph.name == "speculative4x4")
        .expect("the measured four-row graph")
        .clone();
    graph.name = "packed-speculative4x8-drafts7-tokens32".to_string();
    graph.inputs.retain(|input| {
        matches!(input.source, 15 | 2 | 3 | 4 | 5 | 6 | 29)
            || (input.source == 14 && input.name == "page_tables")
    });
    for input in &mut graph.inputs {
        if input.name == "query_lengths" {
            input.name = ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER.to_string();
            input.source = ember_core::contract::SPECULATIVE_PREFIX_LIMIT;
        }
    }
    graph.state_rows_per_request = 8;
    model.graphs = vec![graph];
    model
        .cache
        .page_tables
        .retain(|view| view.buffer == "page_tables");
    model.cache.regions = 1;
    match SpeculativeCatalog::classify(&model) {
        PackageEligibility::Eligible(catalog) => catalog,
        other => panic!("the packed four-lane catalog must be eligible: {other:?}"),
    }
}

fn plan_for(catalog: &SpeculativeCatalog, lanes: &[ServingLane], width: usize) -> RoundPlan {
    catalog
        .plan(lanes, width)
        .expect("the measured catalog plans the wave")
}

fn fixed_policy(catalog: &SpeculativeCatalog) -> VerificationPolicy {
    VerificationPolicy {
        draft_tokens: catalog.max_drafts(),
        adaptive: false,
        max_verification_tokens: 0,
        alpha: 1.0,
    }
}

/// The admission record the prefill write leaves: consumed = prompt,
/// generated = 1, one published/pending token, lag one draft-cache token.
fn admission(generation: i64, prompt: usize, first: u32) -> Record {
    Record {
        generation,
        sequence: 5,
        consumed: prompt as i64,
        generated: 1,
        sampled: first as i64,
        status: 1,
        error: 0,
        emitted: 1,
        offered: 0,
        accepted: 0,
        copy_mask: 0,
        draft_cursor: prompt as i64 - 1,
        width: 1,
        tokens: ember_core::mtp::padded_tokens(
            ember_core::mtp::ABI4_RECORD_TOKENS,
            &[first as i64],
        ),
    }
}

pub(crate) fn lane(
    generation: i64,
    prompt: usize,
    first: u32,
    budget: usize,
    context: usize,
) -> anyhow::Result<(ServingLane, DeviceLane)> {
    let record = admission(generation, prompt, first);
    let host = ServingLane::from_admission_record(
        &record,
        generation,
        prompt,
        first,
        budget,
        context,
        vec![EOS],
        ember_core::mtp::EosPolicy::default(),
        VOCAB,
        false,
        false,
    )?;
    let device = DeviceLane::new(generation, 5, prompt, first, &host.limits);
    Ok((host, device))
}

fn record_words(record: &Record, capacity: usize) -> Vec<i64> {
    let mut w = vec![0i64; 16 + capacity];
    w[0] = record.generation;
    w[1] = record.sequence;
    w[2] = record.consumed;
    w[3] = record.generated;
    w[4] = record.sampled;
    w[5] = record.status;
    w[6] = record.error;
    w[8] = record.emitted as i64;
    w[9] = record.offered as i64;
    w[10] = record.accepted as i64;
    w[11] = record.copy_mask as i64;
    w[12] = -1;
    w[13] = record.draft_cursor;
    w[15] = record.width as i64;
    w[16..16 + capacity].fill(-1);
    let copy_len = record.tokens.len().min(capacity);
    w[16..16 + copy_len].copy_from_slice(&record.tokens[..copy_len]);
    w
}

fn put_record(table: &mut [u8], layout: &RecordLayout, frame: usize, slot: usize, record: &Record) {
    let offset = layout
        .row_offset(frame, slot)
        .expect("the test's physical slot is inside the table");
    let capacity = layout.token_capacity().unwrap_or(8);
    for (index, word) in record_words(record, capacity).iter().enumerate() {
        let start = offset + index * 8;
        table[start..start + 8].copy_from_slice(&word.to_le_bytes());
    }
}

pub(crate) fn record_table(layout: &RecordLayout, rows: &[(usize, usize, Record)]) -> Vec<u8> {
    let mut table = vec![0u8; layout.table_bytes()];
    for (frame, slot, record) in rows {
        put_record(&mut table, layout, *frame, *slot, record);
    }
    table
}

pub(crate) fn layout() -> RecordLayout {
    RecordLayout::from_shape(&[2, 16, 24]).expect("the measured [2,16,24] table")
}

fn assert_lanes_unchanged(lanes: &[ServingLane], before: &[ServingLane]) {
    assert_eq!(lanes.len(), before.len());
    for (lane, before) in lanes.iter().zip(before) {
        assert_eq!(lane.lane, before.lane, "lane state changed on refusal");
        assert_eq!(lane.limits, before.limits);
        assert_eq!(lane.host_stop, before.host_stop);
    }
}

#[test]
fn two_physical_slots_commit_independently_in_lane_order() {
    let catalog = catalog();
    let (a, mut dev_a) = lane(7, 53, 900, 4, 512).unwrap();
    let (b, mut dev_b) = lane(8, 17, 800, 8, 512).unwrap();
    let plan = plan_for(&catalog, &[a.clone(), b.clone()], 3);
    assert_eq!(plan.named.name, "speculative2x3");
    assert_eq!(plan.lengths, vec![Some(3), Some(3)]);

    let graph = plan.named.graph;
    let rec_a = dev_a.round(&graph, &a.limits, &[10, 11], 2, 12);
    let rec_b = dev_b.round(&graph, &b.limits, &[20, 21], 0, 22);
    assert_eq!(rec_a.vector(), &[10, 11, 12]);
    assert_eq!(rec_b.vector(), &[22]);

    let layout = layout();
    // A is physical slot 7 and B is slot 2 even though they are submission
    // rows 0 and 1. Slot 0 holds a structurally valid decoy with another
    // generation: reading admission position instead of the binding would
    // refuse this wave.
    let mut decoy = rec_a.clone();
    decoy.generation = 99;
    let table = record_table(
        &layout,
        &[(0, 7, rec_a.clone()), (0, 2, rec_b.clone()), (0, 0, decoy)],
    );
    let records = WaveRecords::new(layout, &table);
    let wave = [
        WaveLane::submitted(0, 7, rec_a.sampled),
        WaveLane::submitted(0, 2, rec_b.sampled),
    ];
    let mut lanes = [a, b];
    let commit = commit_wave(&plan, &mut lanes, &wave, &records).unwrap();
    let outcomes = commit.outcomes();
    assert_eq!(outcomes.len(), 2);

    let out_a = outcomes[0].as_ref().expect("lane 0 committed");
    let out_b = outcomes[1].as_ref().expect("lane 1 committed");
    assert_eq!(out_a.publish.published, vec![10, 11, 12]);
    assert_eq!(out_b.publish.published, vec![22]);
    assert_eq!(out_a.publish.end, Some(End::Length));
    assert_eq!(out_b.publish.end, None);
    assert_eq!(out_a.published_tokens, 4);
    assert_eq!(out_b.published_tokens, 2);
    assert_eq!(
        out_a.round_tokens, 3,
        "per-round, not the lane's 4-token text"
    );
    assert_eq!(out_b.round_tokens, 1);
    assert_eq!(out_a.snapshot_point, 56);
    assert_eq!(out_b.snapshot_point, 18);
    assert_eq!(lanes[0].lane.text, vec![900, 10, 11, 12]);
    assert_eq!(lanes[1].lane.text, vec![800, 22]);
    assert!(!lanes[1].lane.text.contains(&20));
    assert!(!lanes[1].lane.text.contains(&21));
    assert!(!lanes[0].lane.text.contains(&99));
}

/// The same lane state and the same device record commit to the same
/// publish whether the lane runs alone or as one of four rows of a packed
/// 4x8 round. Different lanes carry different accepted lengths (3/0/2/1),
/// so a cohort that read a sibling's row or shared a verdict fails.
#[test]
fn a_packed_four_lane_wave_commits_each_lane_as_its_solo_round() {
    let catalog = packed_four_lane_catalog();
    let named = catalog.graphs()[0].clone();
    assert_eq!(named.name, "packed-speculative4x8-drafts7-tokens32");
    assert_eq!(named.graph.width, 8);
    assert_eq!(named.graph.drafts, 7);
    let graph = named.graph;
    let accepted = [3usize, 0, 2, 1];
    let mut hosts = Vec::with_capacity(4);
    let mut records = Vec::with_capacity(4);
    for (index, &accepted) in accepted.iter().enumerate() {
        let (host, mut device) = lane(
            7 + index as i64,
            50 + 10 * index,
            900 + index as u32,
            64,
            512,
        )
        .unwrap();
        let drafts: Vec<u32> = (0..7)
            .map(|depth| 1_000 + 100 * index as u32 + depth)
            .collect();
        let record = device.round(
            &graph,
            &host.limits,
            &drafts,
            accepted,
            2_000 + index as u32,
        );
        assert_eq!(record.emitted, accepted + 1);
        assert_eq!(record.offered, 7);
        hosts.push(host);
        records.push(record);
    }
    let layout = layout();
    let rows: Vec<(usize, usize, Record)> = (0..4)
        .map(|index| (0, index, records[index].clone()))
        .collect();
    let table = record_table(&layout, &rows);
    let wave_records = WaveRecords::new(layout, &table);
    let plan = RoundPlan {
        named,
        lengths: vec![Some(8); 4],
        submitted: vec![0, 1, 2, 3],
        total_rows: 32,
        width_reason: None,
        probe: false,
        ledger_decision: None,
    };
    let wave: Vec<WaveLane<'_>> = (0..4)
        .map(|index| WaveLane::submitted(0, index, rows[index].2.sampled))
        .collect();
    let mut lanes = hosts.clone();
    let commits = commit_lanes(&plan, &mut lanes, &wave, &wave_records)
        .expect("the packed four-lane wave commits");
    for index in 0..4 {
        let solo_plan = RoundPlan {
            named: plan.named.clone(),
            lengths: vec![Some(8)],
            submitted: vec![0],
            total_rows: 8,
            width_reason: None,
            probe: false,
            ledger_decision: None,
        };
        let mut solo_lane = vec![hosts[index].clone()];
        let solo_wave = [WaveLane::submitted(0, index, rows[index].2.sampled)];
        let solo = commit_lanes(&solo_plan, &mut solo_lane, &solo_wave, &wave_records)
            .expect("the same lane commits alone");
        let (packed, alone) = match (&commits[index], &solo[0]) {
            (LaneCommit::Committed(packed), LaneCommit::Committed(alone)) => (packed, alone),
            other => panic!("lane {index} refused: {other:?}"),
        };
        assert_eq!(
            packed.publish.published, alone.publish.published,
            "lane {index} published a different vector when packed"
        );
        assert_eq!(packed.publish.accepted, accepted[index]);
        assert_eq!(packed.publish.accepted, alone.publish.accepted);
        assert_eq!(packed.publish.offered, alone.publish.offered);
        assert_eq!(packed.round_tokens, alone.round_tokens);
        assert_eq!(lanes[index].lane, solo_lane[0].lane);
    }
}

/// The same four-lane packed wave with the lanes at permuted physical
/// slots, committed for two rounds. The module's packed test uses slots
/// 0..3, so a row and its slot coincide inside its packed wave; a commit
/// that reads the record by compact row instead of physical slot still
/// fails that test, but only through its solo leg (each solo plan commits
/// one lane at compact row 0 whose physical slot is above 0 for lanes
/// 1..3). Here row `r` binds slot `[2, 0, 3, 1][r]`, so the row-for-slot
/// read picks a sibling's record inside the packed wave itself. The
/// per-lane ceilings `[8, 6, 4, 8]` exercise the plan's ceiling and total
/// validation, not a staged value. Round 1 accepts `[3, 0, 2, 1]` and
/// round 2 accepts `[1, 2, 0, 1]`, so every lane publishes a different
/// per-round verdict and then advances its own counters. Each lane's
/// round-2 commit is compared with the same lane committing alone against
/// the same table.
#[test]
fn a_packed_four_lane_wave_commits_permuted_slots_and_advances_each_lane_alone() {
    let catalog = packed_four_lane_catalog();
    let named = catalog.graphs()[0].clone();
    assert_eq!(named.name, "packed-speculative4x8-drafts7-tokens32");
    assert_eq!(named.graph.width, 8);
    assert_eq!(named.graph.drafts, 7);
    let graph = named.graph;
    let slots = [2usize, 0, 3, 1];
    let accepted = [[3usize, 0, 2, 1], [1, 2, 0, 1]];
    let offered = [[7usize, 5, 3, 7], [7, 5, 3, 7]];
    let ceilings = [8usize, 6, 4, 8];
    let mut hosts = Vec::with_capacity(4);
    let mut devices = Vec::with_capacity(4);
    for (index, _) in slots.iter().enumerate() {
        let (host, device) = lane(
            7 + index as i64,
            50 + 10 * index,
            900 + index as u32,
            64,
            512,
        )
        .unwrap();
        hosts.push(host);
        devices.push(device);
    }
    let layout = layout();
    let round = |devices: &mut [ember_core::mtp::DeviceLane], index: usize, depth: usize| {
        let drafts: Vec<u32> = (0..offered[depth][index] as u32)
            .map(|draft| 1_000 + 100 * index as u32 + 10 * depth as u32 + draft)
            .collect();
        devices[index].round(
            &graph,
            &hosts[index].limits,
            &drafts,
            accepted[depth][index],
            2_000 + 10 * depth as u32 + index as u32,
        )
    };
    let mut hosts_after = hosts.clone();
    for (depth, verdicts) in accepted.iter().enumerate() {
        let records: Vec<Record> = (0..4)
            .map(|index| round(&mut devices, index, depth))
            .collect();
        for (index, record) in records.iter().enumerate() {
            assert_eq!(record.emitted, verdicts[index] + 1);
            assert_eq!(record.offered, offered[depth][index]);
        }
        let rows: Vec<(usize, usize, Record)> = (0..4)
            .map(|index| (depth, slots[index], records[index].clone()))
            .collect();
        let table = record_table(&layout, &rows);
        let wave_records = WaveRecords::new(layout, &table);
        let plan = RoundPlan {
            named: named.clone(),
            lengths: ceilings.iter().map(|ceiling| Some(*ceiling)).collect(),
            submitted: vec![0, 1, 2, 3],
            total_rows: ceilings.iter().sum(),
            width_reason: None,
            probe: false,
            ledger_decision: None,
        };
        let wave: Vec<WaveLane<'_>> = (0..4)
            .map(|index| WaveLane::submitted(depth, slots[index], rows[index].2.sampled))
            .collect();
        let mut lanes = hosts_after.clone();
        let commits = commit_lanes(&plan, &mut lanes, &wave, &wave_records)
            .expect("the packed four-lane wave commits");
        for index in 0..4 {
            let solo_plan = RoundPlan {
                named: plan.named.clone(),
                lengths: vec![Some(ceilings[index])],
                submitted: vec![0],
                total_rows: ceilings[index],
                width_reason: None,
                probe: false,
                ledger_decision: None,
            };
            let mut solo_lane = vec![hosts_after[index].clone()];
            let solo_wave = [WaveLane::submitted(
                depth,
                slots[index],
                rows[index].2.sampled,
            )];
            let solo = commit_lanes(&solo_plan, &mut solo_lane, &solo_wave, &wave_records)
                .expect("the same lane commits alone");
            let (packed, alone) = match (&commits[index], &solo[0]) {
                (LaneCommit::Committed(packed), LaneCommit::Committed(alone)) => (packed, alone),
                other => panic!("round {depth} lane {index} refused: {other:?}"),
            };
            assert_eq!(
                packed.publish.published, alone.publish.published,
                "round {depth} lane {index} published a different vector when packed"
            );
            assert_eq!(
                packed.publish.accepted, verdicts[index],
                "round {depth} lane {index} accepted a sibling's verdict"
            );
            assert_eq!(packed.publish.accepted, alone.publish.accepted);
            assert_eq!(packed.publish.offered, alone.publish.offered);
            assert_eq!(packed.round_tokens, alone.round_tokens);
            assert_eq!(lanes[index].lane, solo_lane[0].lane);
        }
        hosts_after = lanes;
    }
}

/// Host-only: replay the same prebuilt completion tables on both revisions.
/// Four published tokens per lane per round; no planner, CUDA or client clock.
#[test]
#[ignore = "CPU microbenchmark; run optimized with --ignored --nocapture"]
fn c4_commit_history_cost() {
    let catalog = packed_four_lane_catalog();
    let named = catalog.graphs()[0].clone();
    let plan = RoundPlan {
        named,
        lengths: vec![Some(8); 4],
        submitted: (0..4).collect(),
        total_rows: 32,
        width_reason: None,
        probe: false,
        ledger_decision: None,
    };
    let layout = RecordLayout::from_shape(&[2, 4, 24]).unwrap();
    let slots = [2usize, 0, 3, 1];
    let (initial, mut devices): (Vec<_>, Vec<_>) = (0..4)
        .map(|i| lane(10 + i, 64, 42, 16_384, 32_768).unwrap())
        .unzip();
    let tables: Vec<_> = (0..2048)
        .map(|round| {
            let frame = round % 2;
            let rows: Vec<_> = devices
                .iter_mut()
                .enumerate()
                .map(|(i, dev)| {
                    let sample = 100 + i as u32;
                    let rec = dev.round(&plan.named.graph, &initial[i].limits, &[1; 7], 3, sample);
                    (frame, slots[i], rec)
                })
                .collect();
            let wave = std::array::from_fn::<_, 4, _>(|i| {
                WaveLane::submitted(frame, slots[i], rows[i].2.sampled)
            });
            (record_table(&layout, &rows), wave)
        })
        .collect();
    for rounds in [32, 256, 2048] {
        let mut elapsed = std::time::Duration::ZERO;
        for _ in 0..4096 / rounds {
            let mut hosts = initial.clone();
            let start = std::time::Instant::now();
            for (table, wave) in &tables[..rounds] {
                let records = WaveRecords::new(layout, table);
                std::hint::black_box(commit_lanes(&plan, &mut hosts, wave, &records).unwrap());
            }
            elapsed += start.elapsed();
            for (i, host) in hosts.iter().enumerate() {
                assert_eq!(host.lane.text.len(), 1 + rounds * 4);
                assert_eq!(host.lane.text.last(), Some(&(100 + i as u32)));
            }
        }
        eprintln!(
            "C4 commit: {} tokens/lane after admission, {:.3} us/round",
            rounds * 4,
            elapsed.as_secs_f64() * 1e6 / 4096.0
        );
    }
}

#[test]
fn a_shallow_abi6_table_commits_a_three_token_round() {
    // The 4-draft package declares `T = 5`, so each row is 21 words. The
    // commit path must read the same `speculative1x3` round from the
    // shorter vector and publish all three ids.
    let catalog = catalog();
    let (a, mut dev_a) = lane(7, 53, 900, 4, 512).unwrap();
    let plan = plan_for(&catalog, std::slice::from_ref(&a), 3);
    let graph = plan.named.graph;
    let rec = dev_a.round(&graph, &a.limits, &[10, 11], 2, 12);
    assert_eq!(rec.vector(), &[10, 11, 12]);

    let layout = RecordLayout::from_shape(&[2, 16, 21]).expect("a T=5 completion table");
    assert_eq!(layout.token_capacity(), Some(5));
    let table = record_table(&layout, &[(0, 7, rec.clone())]);
    let records = WaveRecords::new(layout, &table);
    let wave = [WaveLane::submitted(0, 7, rec.sampled)];
    let mut lanes = [a];
    let commit = commit_wave(&plan, &mut lanes, &wave, &records).unwrap();
    let outcome = commit.outcomes()[0].as_ref().expect("lane 0 committed");
    assert_eq!(outcome.publish.published, vec![10, 11, 12]);
    assert_eq!(outcome.published_tokens, 4);
    assert_eq!(outcome.round_tokens, 3);
    assert_eq!(lanes[0].lane.text, vec![900, 10, 11, 12]);
}

#[test]
fn a_width_five_round_commits_on_a_t5_table() {
    // The target package declares `T = 5` and its widest graph is
    // `speculative1x5`: four drafts plus the sample fill the five slots.
    let catalog = catalog();
    let (a, mut dev_a) = lane(7, 53, 900, 16, 512).unwrap();
    let plan = plan_for(&catalog, std::slice::from_ref(&a), 5);
    assert_eq!(plan.named.name, "speculative1x5");
    assert_eq!(plan.named.graph.drafts, 4);
    assert_eq!(plan.named.graph.width, 5);
    let graph = plan.named.graph;
    let rec = dev_a.round(&graph, &a.limits, &[10, 11, 12, 13], 4, 14);
    assert_eq!(rec.width, 5);
    assert_eq!(rec.offered, 4);
    assert_eq!(rec.vector(), &[10, 11, 12, 13, 14]);

    let layout = RecordLayout::from_shape(&[2, 16, 21]).expect("a T=5 completion table");
    assert_eq!(layout.token_capacity(), Some(5));
    let table = record_table(&layout, &[(0, 7, rec.clone())]);
    let records = WaveRecords::new(layout, &table);
    let wave = [WaveLane::submitted(0, 7, rec.sampled)];
    let mut lanes = [a];
    let commit = commit_wave(&plan, &mut lanes, &wave, &records).unwrap();
    let outcome = commit.outcomes()[0].as_ref().expect("lane 0 committed");
    assert_eq!(outcome.publish.published, vec![10, 11, 12, 13, 14]);
    assert_eq!(
        outcome.width, 5,
        "the batched trace's width is the committed record's width"
    );
    assert_eq!(outcome.published_tokens, 6);
    assert_eq!(outcome.round_tokens, 5);
    assert_eq!(lanes[0].lane.text, vec![900, 10, 11, 12, 13, 14]);
}

#[test]
fn a_wave_reads_the_bound_frame_not_frame_zero() {
    let catalog = catalog();
    let (a, mut dev_a) = lane(7, 53, 900, 8, 512).unwrap();
    let (b, mut dev_b) = lane(8, 17, 800, 8, 512).unwrap();
    let plan = plan_for(&catalog, &[a.clone(), b.clone()], 3);
    let graph = plan.named.graph;
    let rec_a = dev_a.round(&graph, &a.limits, &[10, 11], 0, 12);
    let rec_b = dev_b.round(&graph, &b.limits, &[20, 21], 0, 22);
    let layout = layout();
    let mut decoy_a = rec_a.clone();
    decoy_a.generation = 99;
    let mut decoy_b = rec_b.clone();
    decoy_b.generation = 99;
    let table = record_table(
        &layout,
        &[
            (1, 7, rec_a.clone()),
            (1, 2, rec_b.clone()),
            (0, 7, decoy_a),
            (0, 2, decoy_b),
        ],
    );
    let records = WaveRecords::new(layout, &table);
    let wave = [
        WaveLane::submitted(1, 7, rec_a.sampled),
        WaveLane::submitted(1, 2, rec_b.sampled),
    ];
    let mut lanes = [a, b];
    let commit = commit_wave(&plan, &mut lanes, &wave, &records).unwrap();
    let outcomes = commit.outcomes();
    assert_eq!(outcomes[0].as_ref().unwrap().publish.published, vec![12]);
    assert_eq!(outcomes[1].as_ref().unwrap().publish.published, vec![22]);
    assert_eq!(lanes[0].lane.text, vec![900, 12]);
    assert_eq!(lanes[1].lane.text, vec![800, 22]);
}

#[test]
fn grammar_tokens_step_advances_without_completing() {
    let catalog = catalog();
    let (a, mut dev_a) = lane(7, 53, 900, 8, 512).unwrap();
    let (mut b, mut dev_b) = lane(8, 17, 800, 8, 512).unwrap();
    b.lane.grammar = true;
    let plan = plan_for(&catalog, &[a.clone(), b.clone()], 3);
    assert_eq!(plan.named.graph.width, 1);
    let graph = plan.named.graph;
    let rec_a = dev_a.round(&graph, &a.limits, &[], 0, 10);
    let rec_b = dev_b.round(&graph, &b.limits, &[], 0, 20);
    let layout = layout();
    let table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 2, rec_b.clone())]);
    let records = WaveRecords::new(layout, &table);
    let steps = [GrammarStep::Tokens(vec![u32::MAX])];
    let mut wave = [
        WaveLane::submitted(0, 7, rec_a.sampled),
        WaveLane::submitted(0, 2, rec_b.sampled),
    ];
    wave[1].grammar = Some(&steps);
    let mut lanes = [a, b];
    let commit = commit_wave(&plan, &mut lanes, &wave, &records).unwrap();
    let outcomes = commit.outcomes();
    assert_eq!(outcomes[0].as_ref().unwrap().publish.published, vec![10]);
    let out_b = outcomes[1].as_ref().unwrap();
    assert_eq!(out_b.publish.published, vec![20]);
    assert_eq!(out_b.publish.end, None);
    assert_eq!(lanes[1].lane.end, None);
    assert_eq!(lanes[1].lane.text, vec![800, 20]);
    assert_eq!(lanes[1].lane.pending, Some(20));
}

#[test]
fn a_refused_grammar_step_rolls_back_the_whole_wave() {
    let catalog = catalog();
    let (a, mut dev_a) = lane(7, 53, 900, 8, 512).unwrap();
    let (mut b, mut dev_b) = lane(8, 17, 800, 8, 512).unwrap();
    b.lane.grammar = true;
    let plan = plan_for(&catalog, &[a.clone(), b.clone()], 3);
    let graph = plan.named.graph;
    let rec_a = dev_a.round(&graph, &a.limits, &[], 0, 10);
    let rec_b = dev_b.round(&graph, &b.limits, &[], 0, 20);
    let layout = layout();
    let table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 2, rec_b.clone())]);
    let records = WaveRecords::new(layout, &table);
    let steps = [GrammarStep::Tokens(vec![0])];
    let mut wave = [
        WaveLane::submitted(0, 7, rec_a.sampled),
        WaveLane::submitted(0, 2, rec_b.sampled),
    ];
    wave[1].grammar = Some(&steps);
    let mut lanes = [a, b];
    let before = lanes.clone();
    let err = commit_wave(&plan, &mut lanes, &wave, &records).unwrap_err();
    assert!(
        matches!(
            err,
            WaveRefusal::Grammar {
                lane: 1,
                at: Some(PhysicalSlot { frame: 0, slot: 2 }),
                ..
            }
        ),
        "unexpected refusal: {err:?}"
    );
    assert_lanes_unchanged(&lanes, &before);
    assert!(!lanes[1].lane.text.contains(&20));
}

#[test]
fn one_lane_length_end_does_not_shrink_or_terminate_a_sibling() {
    let catalog = catalog();
    let (a, mut dev_a) = lane(7, 53, 900, 4, 512).unwrap();
    let (b, mut dev_b) = lane(8, 17, 800, 8, 512).unwrap();
    let plan = plan_for(&catalog, &[a.clone(), b.clone()], 3);
    let graph = plan.named.graph;
    let rec_a = dev_a.round(&graph, &a.limits, &[10, 11], 2, 12);
    let rec_b = dev_b.round(&graph, &b.limits, &[20, 21], 0, 22);

    let layout = layout();
    let table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 2, rec_b.clone())]);
    let records = WaveRecords::new(layout, &table);
    let wave = [
        WaveLane::submitted(0, 7, rec_a.sampled),
        WaveLane::submitted(0, 2, rec_b.sampled),
    ];
    let mut lanes = [a, b];
    let commit = commit_wave(&plan, &mut lanes, &wave, &records).unwrap();
    let outcomes = commit.outcomes();
    let out_a = outcomes[0].as_ref().unwrap();
    let out_b = outcomes[1].as_ref().unwrap();
    assert_eq!(out_a.publish.end, Some(End::Length));
    assert_eq!(out_b.publish.end, None);
    assert_eq!(lanes[0].lane.end, Some(End::Length));
    assert_eq!(lanes[1].lane.end, None);
    assert_eq!(lanes[1].lane.text, vec![800, 22]);

    // A finished lane is skipped by the planner. B keeps its own budget and
    // can end `stop` without A's `length` affecting it.
    let after_first = lanes.clone();
    let next_plan = plan_for(&catalog, lanes.as_ref(), 3);
    assert_eq!(next_plan.lengths, vec![None, Some(3)]);
    assert_eq!(next_plan.submitted, vec![1]);
    let stop = dev_b.round(&next_plan.named.graph, &lanes[1].limits, &[EOS], 0, EOS);
    assert_eq!(stop.vector(), &[EOS as i64]);
    let stop_table = record_table(&layout, &[(0, 2, stop.clone())]);
    let stop_records = WaveRecords::new(layout, &stop_table);
    let stop_wave = [
        WaveLane::finished(),
        WaveLane::submitted(0, 2, stop.sampled),
    ];
    let stop_commit = commit_wave(&next_plan, &mut lanes, &stop_wave, &stop_records).unwrap();
    let stop_outcomes = stop_commit.outcomes();
    assert!(stop_outcomes[0].is_none());
    let out = stop_outcomes[1].as_ref().unwrap();
    assert_eq!(out.publish.published, Vec::<u32>::new());
    assert_eq!(out.publish.end, Some(End::Stop));
    assert_eq!(lanes[0].lane, after_first[0].lane);
    assert_eq!(lanes[1].lane.text, vec![800, 22]);
    assert_eq!(lanes[1].lane.end, Some(End::Stop));
}

#[test]
fn a_bad_second_record_rolls_back_the_first_lane() {
    let catalog = catalog();
    let (a, mut dev_a) = lane(7, 53, 900, 8, 512).unwrap();
    let (b, mut dev_b) = lane(8, 17, 800, 8, 512).unwrap();
    let plan = plan_for(&catalog, &[a.clone(), b.clone()], 3);
    let graph = plan.named.graph;
    let rec_a = dev_a.round(&graph, &a.limits, &[10, 11], 2, 12);
    let rec_b = dev_b.round(&graph, &b.limits, &[20, 21], 0, 22);

    let mut lanes = [a, b];
    let before = lanes.clone();

    // A well-formed row whose counters disagree with the lane: the whole
    // wave must roll back, not commit lane 0 and then report lane 1.
    let mut bad = rec_b.clone();
    bad.consumed += 1;
    let layout = layout();
    let table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 2, bad)]);
    let records = WaveRecords::new(layout, &table);
    let wave = [
        WaveLane::submitted(0, 7, rec_a.sampled),
        WaveLane::submitted(0, 2, rec_b.sampled),
    ];
    let err = commit_wave(&plan, &mut lanes, &wave, &records).unwrap_err();
    assert_eq!(
        err,
        WaveRefusal::Round {
            lane: 1,
            at: PhysicalSlot { frame: 0, slot: 2 },
            fault: RoundFault::ConsumedDelta {
                delta: 2,
                emitted: 1
            },
        }
    );
    assert_lanes_unchanged(&lanes, &before);
    assert_eq!(lanes[0].lane.text, vec![900]);
    assert!(!lanes[0].lane.text.contains(&12));

    // The structural gate refuses before the round probe: a padded id that
    // is not -1.
    let mut malformed = rec_b.clone();
    malformed.tokens[1] = 0;
    let table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 2, malformed)]);
    let records = WaveRecords::new(layout, &table);
    let err = commit_wave(&plan, &mut lanes, &wave, &records).unwrap_err();
    assert!(
        matches!(
            err,
            WaveRefusal::Record {
                lane: 1,
                at: PhysicalSlot { frame: 0, slot: 2 },
                fault: ReadFault::Record(RecordFault::VectorNotPadded),
            }
        ),
        "unexpected refusal: {err:?}"
    );
    assert_lanes_unchanged(&lanes, &before);

    // A device-suppressed round is a refusal, never a partial publish.
    let mut device = rec_b.clone();
    device.status = 3;
    device.error = 6;
    let table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 2, device)]);
    let records = WaveRecords::new(layout, &table);
    let err = commit_wave(&plan, &mut lanes, &wave, &records).unwrap_err();
    assert_eq!(
        err,
        WaveRefusal::Round {
            lane: 1,
            at: PhysicalSlot { frame: 0, slot: 2 },
            fault: RoundFault::Device { code: 6 },
        }
    );
    assert_lanes_unchanged(&lanes, &before);

    // A structurally valid status-0 row on a submitted live slot means the
    // device suppressed the round; it is not a zero-length commit.
    let mut inactive = rec_b.clone();
    inactive.status = 0;
    let table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 2, inactive)]);
    let records = WaveRecords::new(layout, &table);
    let err = commit_wave(&plan, &mut lanes, &wave, &records).unwrap_err();
    assert_eq!(
        err,
        WaveRefusal::Round {
            lane: 1,
            at: PhysicalSlot { frame: 0, slot: 2 },
            fault: RoundFault::Inactive,
        }
    );
    assert_lanes_unchanged(&lanes, &before);
}

#[test]
fn stale_generation_and_sequence_refuse_the_whole_wave() {
    let catalog = catalog();
    let (a, mut dev_a) = lane(7, 53, 900, 8, 512).unwrap();
    let (b, mut dev_b) = lane(8, 17, 800, 8, 512).unwrap();
    let plan = plan_for(&catalog, &[a.clone(), b.clone()], 3);
    let graph = plan.named.graph;
    let rec_a = dev_a.round(&graph, &a.limits, &[10, 11], 2, 12);
    let rec_b = dev_b.round(&graph, &b.limits, &[20, 21], 0, 22);
    let layout = layout();
    let wave = [
        WaveLane::submitted(0, 7, rec_a.sampled),
        WaveLane::submitted(0, 2, rec_b.sampled),
    ];
    let mut lanes = [a, b];
    let before = lanes.clone();

    let mut stale = rec_a.clone();
    stale.generation = 8;
    let table = record_table(&layout, &[(0, 7, stale), (0, 2, rec_b.clone())]);
    let records = WaveRecords::new(layout, &table);
    let err = commit_wave(&plan, &mut lanes, &wave, &records).unwrap_err();
    assert_eq!(
        err,
        WaveRefusal::Round {
            lane: 0,
            at: PhysicalSlot { frame: 0, slot: 7 },
            fault: RoundFault::Epoch { record: 8, lane: 7 },
        }
    );
    assert_lanes_unchanged(&lanes, &before);

    let mut replay = rec_a.clone();
    replay.sequence = 5;
    let table = record_table(&layout, &[(0, 7, replay), (0, 2, rec_b.clone())]);
    let records = WaveRecords::new(layout, &table);
    let err = commit_wave(&plan, &mut lanes, &wave, &records).unwrap_err();
    assert_eq!(
        err,
        WaveRefusal::Round {
            lane: 0,
            at: PhysicalSlot { frame: 0, slot: 7 },
            fault: RoundFault::Sequence { record: 5, last: 5 },
        }
    );
    assert_lanes_unchanged(&lanes, &before);
}

#[test]
fn duplicate_missing_and_out_of_table_slots_are_typed_refusals() {
    let catalog = catalog();
    let (a, mut dev_a) = lane(7, 53, 900, 8, 512).unwrap();
    let (b, mut dev_b) = lane(8, 17, 800, 8, 512).unwrap();
    let plan = plan_for(&catalog, &[a.clone(), b.clone()], 3);
    let graph = plan.named.graph;
    let rec_a = dev_a.round(&graph, &a.limits, &[10, 11], 0, 12);
    let rec_b = dev_b.round(&graph, &b.limits, &[20, 21], 0, 22);
    let layout = layout();
    let table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 2, rec_b.clone())]);
    let records = WaveRecords::new(layout, &table);
    let mut lanes = [a, b];
    let before = lanes.clone();

    let duplicate = [
        WaveLane::submitted(0, 7, rec_a.sampled),
        WaveLane::submitted(0, 7, rec_b.sampled),
    ];
    let err = commit_wave(&plan, &mut lanes, &duplicate, &records).unwrap_err();
    assert_eq!(
        err,
        WaveRefusal::Slot {
            lane: 1,
            at: Some(PhysicalSlot { frame: 0, slot: 7 }),
            fault: SlotFault::Duplicate { other: 0 },
        }
    );
    assert_lanes_unchanged(&lanes, &before);

    let missing = [
        WaveLane::submitted(0, 7, rec_a.sampled),
        WaveLane::finished(),
    ];
    let err = commit_wave(&plan, &mut lanes, &missing, &records).unwrap_err();
    assert_eq!(
        err,
        WaveRefusal::Slot {
            lane: 1,
            at: None,
            fault: SlotFault::Missing,
        }
    );
    assert_lanes_unchanged(&lanes, &before);

    let outside = [
        WaveLane::submitted(0, 7, rec_a.sampled),
        WaveLane::submitted(0, 16, rec_b.sampled),
    ];
    let err = commit_wave(&plan, &mut lanes, &outside, &records).unwrap_err();
    assert_eq!(
        err,
        WaveRefusal::Slot {
            lane: 1,
            at: Some(PhysicalSlot { frame: 0, slot: 16 }),
            fault: SlotFault::OutsideTable,
        }
    );
    assert_lanes_unchanged(&lanes, &before);

    let outside_frame = [
        WaveLane::submitted(0, 7, rec_a.sampled),
        WaveLane::submitted(2, 2, rec_b.sampled),
    ];
    let err = commit_wave(&plan, &mut lanes, &outside_frame, &records).unwrap_err();
    assert_eq!(
        err,
        WaveRefusal::Slot {
            lane: 1,
            at: Some(PhysicalSlot { frame: 2, slot: 2 }),
            fault: SlotFault::OutsideTable,
        }
    );
    assert_lanes_unchanged(&lanes, &before);

    // One launch writes one frame; mixing frames could commit a stale
    // row from the other buffer.
    let mixed = [
        WaveLane::submitted(0, 7, rec_a.sampled),
        WaveLane::submitted(1, 2, rec_b.sampled),
    ];
    let err = commit_wave(&plan, &mut lanes, &mixed, &records).unwrap_err();
    assert_eq!(
        err,
        WaveRefusal::Slot {
            lane: 1,
            at: Some(PhysicalSlot { frame: 1, slot: 2 }),
            fault: SlotFault::MixedFrame { frame: 0, other: 0 },
        }
    );
    assert_lanes_unchanged(&lanes, &before);

    let bad_pending = [
        WaveLane::submitted(0, 7, rec_a.sampled),
        WaveLane::submitted(0, 2, -2),
    ];
    let err = commit_wave(&plan, &mut lanes, &bad_pending, &records).unwrap_err();
    assert_eq!(
        err,
        WaveRefusal::Slot {
            lane: 1,
            at: Some(PhysicalSlot { frame: 0, slot: 2 }),
            fault: SlotFault::InvalidPending,
        }
    );
    assert_lanes_unchanged(&lanes, &before);

    // A word above u32::MAX or outside the vocabulary would be truncated
    // to a plausible terminal id by the core commit.
    for pending in [i64::from(u32::MAX) + 1, i64::from(VOCAB)] {
        let bad_pending = [
            WaveLane::submitted(0, 7, rec_a.sampled),
            WaveLane::submitted(0, 2, pending),
        ];
        let err = commit_wave(&plan, &mut lanes, &bad_pending, &records).unwrap_err();
        assert_eq!(
            err,
            WaveRefusal::Slot {
                lane: 1,
                at: Some(PhysicalSlot { frame: 0, slot: 2 }),
                fault: SlotFault::InvalidPending,
            }
        );
        assert_lanes_unchanged(&lanes, &before);
    }
}

#[test]
fn narrow_and_short_completion_tables_are_record_refusals() {
    let catalog = catalog();
    let (a, _) = lane(7, 53, 900, 8, 512).unwrap();
    let (b, _) = lane(8, 17, 800, 8, 512).unwrap();
    let plan = plan_for(&catalog, &[a.clone(), b.clone()], 3);
    let wave = [WaveLane::submitted(0, 7, 0), WaveLane::submitted(0, 2, 0)];
    let mut lanes = [a, b];
    let before = lanes.clone();

    // A reference-packed `[lanes, 8]` table has no fields 8..24; reading
    // 24 words would cross into the next lane's header.
    let narrow = RecordLayout::from_shape(&[16, 8]).unwrap();
    let table = vec![0u8; narrow.table_bytes()];
    let records = WaveRecords::new(narrow, &table);
    let err = commit_wave(&plan, &mut lanes, &wave, &records).unwrap_err();
    assert_eq!(
        err,
        WaveRefusal::Record {
            lane: 0,
            at: PhysicalSlot { frame: 0, slot: 7 },
            fault: ReadFault::NarrowRow {
                words: 8,
                need: ember_core::completion::MIN_RECORD_WORDS,
            },
        }
    );
    assert_lanes_unchanged(&lanes, &before);

    // A short copy refuses rather than reading a zero record.
    let layout = layout();
    let offset = layout.row_offset(0, 7).unwrap();
    let table = vec![0u8; offset];
    let records = WaveRecords::new(layout, &table);
    let err = commit_wave(&plan, &mut lanes, &wave, &records).unwrap_err();
    assert_eq!(
        err,
        WaveRefusal::Record {
            lane: 0,
            at: PhysicalSlot { frame: 0, slot: 7 },
            fault: ReadFault::ShortBuffer { have: 0, need: 192 },
        }
    );
    assert_lanes_unchanged(&lanes, &before);
}

#[test]
fn stop_string_lane_is_width_one_inside_a_wide_graph() {
    let catalog = catalog();
    let (a, mut dev_a) = lane(7, 53, 900, 8, 512).unwrap();
    let (mut b, mut dev_b) = lane(8, 17, 800, 8, 512).unwrap();
    b.lane.stop_strings = vec![vec![20, 21]];
    let plan = plan_for(&catalog, &[a.clone(), b.clone()], 3);
    assert_eq!(plan.named.graph.width, 3);
    assert_eq!(
        plan.lengths,
        vec![Some(3), Some(1)],
        "the core stop-string lane reserves exactly one input"
    );
    let graph = plan.named.graph;
    let rec_a = dev_a.round(&graph, &a.limits, &[10, 11], 0, 12);
    let rec_b = dev_b.round(&graph, &b.limits, &[20, 21], 2, 22);
    assert_eq!(rec_b.vector(), &[20, 21, 22]);
    let layout = layout();
    let table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 2, rec_b.clone())]);
    let records = WaveRecords::new(layout, &table);
    let wave = [
        WaveLane::submitted(0, 7, rec_a.sampled),
        WaveLane::submitted(0, 2, rec_b.sampled),
    ];
    let mut lanes = [a, b];
    let before = lanes.clone();
    let err = commit_wave(&plan, &mut lanes, &wave, &records).unwrap_err();
    assert_eq!(
        err,
        WaveRefusal::Round {
            lane: 1,
            at: PhysicalSlot { frame: 0, slot: 2 },
            fault: RoundFault::WidthOne { emitted: 3 },
        }
    );
    assert_lanes_unchanged(&lanes, &before);
}

#[test]
fn pending_terminal_stops_the_lane_without_publishing_it() {
    let catalog = catalog();
    let (a, mut dev_a) = lane(7, 53, 900, 8, 512).unwrap();
    let (b, mut dev_b) = lane(8, 17, 800, 8, 512).unwrap();
    let plan = plan_for(&catalog, &[a.clone(), b.clone()], 3);
    let graph = plan.named.graph;
    let rec_a = dev_a.round(&graph, &a.limits, &[10, 11], 0, 12);
    let mut rec_b = dev_b.round(&graph, &b.limits, &[], 0, 22);
    rec_b.status = 2;
    let layout = layout();
    let table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 2, rec_b)]);
    let records = WaveRecords::new(layout, &table);
    let wave = [
        WaveLane::submitted(0, 7, rec_a.sampled),
        WaveLane::submitted(0, 2, EOS as i64),
    ];
    let mut lanes = [a, b];
    let commit = commit_wave(&plan, &mut lanes, &wave, &records).unwrap();
    let outcomes = commit.outcomes();
    let out_a = outcomes[0].as_ref().unwrap();
    let out_b = outcomes[1].as_ref().unwrap();
    assert_eq!(out_a.publish.end, None);
    assert_eq!(out_b.publish.published, vec![22]);
    assert_eq!(out_b.publish.end, Some(End::Stop));
    assert_eq!(lanes[1].lane.pending, Some(EOS));
    assert_eq!(lanes[1].lane.end, Some(End::Stop));
    assert!(!lanes[1].lane.text.contains(&EOS));
    assert_eq!(lanes[1].lane.text, vec![800, 22]);
    assert_eq!(lanes[0].lane.text, vec![900, 12]);
}

#[test]
fn finished_middle_lane_keeps_outcome_ordering() {
    let catalog = catalog();
    let (a, mut dev_a) = lane(7, 53, 900, 8, 512).unwrap();
    let (finished, _) = lane(8, 41, 850, 1, 512).unwrap();
    let (c, mut dev_c) = lane(9, 29, 700, 8, 512).unwrap();
    let plan = plan_for(&catalog, &[a.clone(), finished.clone(), c.clone()], 3);
    assert_eq!(plan.lengths, vec![Some(3), None, Some(3)]);
    assert_eq!(plan.submitted, vec![0, 2]);
    let graph = plan.named.graph;
    let rec_a = dev_a.round(&graph, &a.limits, &[10, 11], 0, 12);
    let rec_c = dev_c.round(&graph, &c.limits, &[30, 31], 0, 32);
    let layout = layout();
    let table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 9, rec_c.clone())]);
    let records = WaveRecords::new(layout, &table);
    let wave = [
        WaveLane::submitted(0, 7, rec_a.sampled),
        WaveLane::finished(),
        WaveLane::submitted(0, 9, rec_c.sampled),
    ];
    let mut lanes = [a, finished, c];
    let commit = commit_wave(&plan, &mut lanes, &wave, &records).unwrap();
    let outcomes = commit.outcomes();
    assert_eq!(outcomes.len(), 3);
    assert_eq!(outcomes[0].as_ref().unwrap().publish.published, vec![12]);
    assert!(outcomes[1].is_none());
    assert_eq!(outcomes[2].as_ref().unwrap().publish.published, vec![32]);
    assert_eq!(lanes[0].lane.text, vec![900, 12]);
    assert_eq!(lanes[1].lane.text, vec![850]);
    assert_eq!(lanes[2].lane.text, vec![700, 32]);
    assert_eq!(lanes[1].lane.end, Some(End::Length));
}

#[test]
fn per_lane_budget_and_context_do_not_shrink_a_sibling() {
    let catalog = catalog();
    // Lane 0's prompt already fills its backed context; lane 1 has room.
    let (a, mut dev_a) = lane(7, 53, 900, 8, 54).unwrap();
    let (b, mut dev_b) = lane(8, 17, 800, 8, 512).unwrap();
    let plan = plan_for(&catalog, &[a.clone(), b.clone()], 3);
    assert_eq!(
        plan.lengths,
        vec![Some(1), Some(3)],
        "the planner's per-lane ceilings must survive the wave"
    );
    let graph = plan.named.graph;
    let rec_a = dev_a.round(&graph, &a.limits, &[], 0, 10);
    let rec_b = dev_b.round(&graph, &b.limits, &[20, 21], 2, 22);
    let layout = layout();
    let table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 2, rec_b.clone())]);
    let records = WaveRecords::new(layout, &table);
    let wave = [
        WaveLane::submitted(0, 7, rec_a.sampled),
        WaveLane::submitted(0, 2, rec_b.sampled),
    ];
    let mut lanes = [a, b];
    let commit = commit_wave(&plan, &mut lanes, &wave, &records).unwrap();
    let outcomes = commit.outcomes();
    let out_a = outcomes[0].as_ref().unwrap();
    let out_b = outcomes[1].as_ref().unwrap();
    assert_eq!(out_a.publish.published, vec![10]);
    assert_eq!(out_a.publish.end, Some(End::Length));
    assert_eq!(out_b.publish.published, vec![20, 21, 22]);
    assert_eq!(out_b.publish.end, None);
    assert_eq!(lanes[1].lane.text, vec![800, 20, 21, 22]);
    assert_eq!(lanes[0].lane.end, Some(End::Length));
    assert_eq!(lanes[1].lane.end, None);
}

#[test]
fn over_reserved_plan_and_over_plan_record_are_refused() {
    let catalog = catalog();
    let (a, mut dev_a) = lane(7, 53, 900, 2, 512).unwrap();
    let (b, mut dev_b) = lane(8, 17, 800, 8, 512).unwrap();
    let plan = plan_for(&catalog, &[a.clone(), b.clone()], 3);
    assert_eq!(plan.lengths, vec![Some(1), Some(3)]);
    let graph = plan.named.graph;

    // Lane 0 has one token of budget left. A plan that reserves two inputs
    // would let a record offer a draft the host never staged; the adapter
    // refuses such an over-reserved plan before reading any row.
    let rec_a = dev_a.round(&graph, &a.limits, &[], 0, 10);
    let rec_b = dev_b.round(&graph, &b.limits, &[20, 21], 0, 22);
    let wave = [
        WaveLane::submitted(0, 7, rec_a.sampled),
        WaveLane::submitted(0, 2, rec_b.sampled),
    ];
    let layout = layout();
    let table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 2, rec_b.clone())]);
    let records = WaveRecords::new(layout, &table);
    let mut lanes = [a, b];
    let before = lanes.clone();

    let mut over_plan = plan.clone();
    over_plan.lengths[0] = Some(2);
    over_plan.total_rows = 5;
    let err = commit_wave(&over_plan, &mut lanes, &wave, &records).unwrap_err();
    assert!(
        matches!(err, WaveRefusal::Plan { lane: Some(0), .. }),
        "unexpected refusal: {err:?}"
    );
    assert_lanes_unchanged(&lanes, &before);

    // A record past the planner's reserved length is refused by the round
    // transaction for the whole wave, even though lane 1 is valid.
    let mut over = rec_a.clone();
    over.emitted = 2;
    over.offered = 1;
    over.accepted = 1;
    over.consumed = 55;
    over.generated = 3;
    over.status = 2;
    over.draft_cursor = 54;
    over.width = 3;
    over.tokens = ember_core::mtp::padded_tokens(over.tokens.len(), &[10, 12]);
    over.sampled = 12;
    let table = record_table(&layout, &[(0, 7, over.clone()), (0, 2, rec_b.clone())]);
    let records = WaveRecords::new(layout, &table);
    let wave = [
        WaveLane::submitted(0, 7, over.sampled),
        WaveLane::submitted(0, 2, rec_b.sampled),
    ];
    let err = commit_wave(&plan, &mut lanes, &wave, &records).unwrap_err();
    assert_eq!(
        err,
        WaveRefusal::Round {
            lane: 0,
            at: PhysicalSlot { frame: 0, slot: 7 },
            fault: RoundFault::BeyondPlan {
                emitted: 2,
                offered: 1,
                planned: 1
            },
        }
    );
    assert_lanes_unchanged(&lanes, &before);
}

#[test]
fn width_one_sibling_uses_the_planner_graph_and_refuses_a_wide_record() {
    let catalog = catalog();
    let (a, mut dev_a) = lane(7, 53, 900, 8, 512).unwrap();
    let (mut b, mut dev_b) = lane(8, 17, 800, 8, 512).unwrap();
    b.lane.grammar = true;
    let plan = plan_for(&catalog, &[a.clone(), b.clone()], 3);
    assert_eq!(plan.named.name, "speculative2x1");
    assert_eq!(plan.named.graph.width, 1);
    assert_eq!(plan.lengths, vec![Some(1), Some(1)]);
    let graph = plan.named.graph;
    let rec_a = dev_a.round(&graph, &a.limits, &[], 0, 10);
    let rec_b = dev_b.round(&graph, &b.limits, &[], 0, 20);
    let layout = layout();
    let grammar_steps = [ember_core::grammar::GrammarStep::Tokens(vec![1])];
    let mut wave_b = WaveLane::submitted(0, 2, rec_b.sampled);
    wave_b.grammar = Some(&grammar_steps);
    let wave = [WaveLane::submitted(0, 7, rec_a.sampled), wave_b];

    let table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 2, rec_b.clone())]);
    let records = WaveRecords::new(layout, &table);
    let mut fresh = [a.clone(), b.clone()];
    let fresh_before = fresh.clone();

    // A hand-built plan that planned a grammar-pinned lane wide is refused
    // before any lane moves. The planner would never produce it.
    let mut wide_plan = plan.clone();
    wide_plan.lengths[1] = Some(3);
    wide_plan.total_rows = 4;
    let err = commit_wave(&wide_plan, &mut fresh, &wave, &records).unwrap_err();
    assert!(
        matches!(err, WaveRefusal::Plan { lane: Some(1), .. }),
        "unexpected refusal: {err:?}"
    );
    assert_lanes_unchanged(&fresh, &fresh_before);

    // A retry-pinned lane may not be run through a wider captured graph,
    // even when the reserved length happens to be one.
    let mut wrong_graph = plan.clone();
    wrong_graph.named.graph = SpecGraph::from_name("speculative2x3").unwrap();
    wrong_graph.total_rows = 2;
    let mut retry = fresh.clone();
    retry[1].force_width_one = true;
    let retry_before = retry.clone();
    let err = commit_wave(&wrong_graph, &mut retry, &wave, &records).unwrap_err();
    assert!(
        matches!(err, WaveRefusal::Plan { lane: Some(1), .. }),
        "unexpected refusal: {err:?}"
    );
    assert_lanes_unchanged(&retry, &retry_before);

    // Even if the table claims width two, the selected width-one graph
    // refuses the record structurally and the sibling stays untouched.
    let mut wide = rec_b.clone();
    wide.width = 2;
    wide.emitted = 2;
    wide.accepted = 1;
    wide.offered = 1;
    wide.tokens[0] = 20;
    wide.tokens[1] = 21;
    wide.sampled = 21;
    let table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 2, wide)]);
    let records = WaveRecords::new(layout, &table);
    let err = commit_wave(&plan, &mut fresh, &wave, &records).unwrap_err();
    assert_eq!(
        err,
        WaveRefusal::Round {
            lane: 1,
            at: PhysicalSlot { frame: 0, slot: 2 },
            fault: RoundFault::Width {
                record: 2,
                graph: 1
            },
        }
    );
    assert_lanes_unchanged(&fresh, &fresh_before);

    let table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 2, rec_b.clone())]);
    let records = WaveRecords::new(layout, &table);
    let mut lanes = [a, b];
    let commit = commit_wave(&plan, &mut lanes, &wave, &records).unwrap();
    let outcomes = commit.outcomes();
    assert_eq!(outcomes[0].as_ref().unwrap().publish.published, vec![10]);
    assert_eq!(outcomes[1].as_ref().unwrap().publish.published, vec![20]);
    assert_eq!(lanes[0].lane.text, vec![900, 10]);
    assert_eq!(lanes[1].lane.text, vec![800, 20]);
}

/// A host-stop lane speculates at full width alongside its sibling: the
/// planner reserves drafts > 1 for both lanes and commits the wide burst.
#[test]
fn host_stop_lane_plans_and_commits_wide_with_sibling() {
    let catalog = catalog();
    let (a, mut dev_a) = lane(7, 53, 900, 8, 512).unwrap();
    let (mut b, mut dev_b) = lane(8, 17, 800, 8, 512).unwrap();
    b.host_stop = true;
    assert!(!b.width_one());
    let plan = plan_for(&catalog, &[a.clone(), b.clone()], 3);
    assert_eq!(plan.named.graph.width, 3);
    assert_eq!(plan.lengths, vec![Some(3), Some(3)]);
    let graph = plan.named.graph;
    let rec_a = dev_a.round(&graph, &a.limits, &[10, 11], 2, 12);
    let rec_b = dev_b.round(&graph, &b.limits, &[20, 21], 2, 22);
    let layout = layout();
    let table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 2, rec_b.clone())]);
    let records = WaveRecords::new(layout, &table);
    let wave = [
        WaveLane::submitted(0, 7, rec_a.sampled),
        WaveLane::submitted(0, 2, rec_b.sampled),
    ];
    let mut lanes = [a, b];
    let commit = commit_wave(&plan, &mut lanes, &wave, &records).unwrap();
    let outcomes = commit.outcomes();
    assert_eq!(
        outcomes[0].as_ref().unwrap().publish.published,
        vec![10, 11, 12]
    );
    assert_eq!(
        outcomes[1].as_ref().unwrap().publish.published,
        vec![20, 21, 22]
    );
    assert_eq!(lanes[1].lane.text, vec![800, 20, 21, 22]);
}

#[test]
fn finished_lane_is_not_submitted_and_publishes_nothing() {
    let catalog = catalog();
    // max_tokens = 1 admits ended; it has no round and publishes only the
    // admission token.
    let (finished, _) = lane(7, 53, 900, 1, 512).unwrap();
    assert_eq!(finished.lane.end, Some(End::Length));
    let (live, mut dev_live) = lane(8, 17, 800, 8, 512).unwrap();
    let plan = plan_for(&catalog, &[finished.clone(), live.clone()], 3);
    assert_eq!(plan.lengths, vec![None, Some(3)]);
    assert_eq!(plan.submitted, vec![1]);
    let rec_live = dev_live.round(&plan.named.graph, &live.limits, &[20, 21], 0, 22);
    let layout = layout();
    // A valid-looking row sits in the finished lane's old physical slot;
    // it is not bound and must not be read or published.
    let mut stale = rec_live.clone();
    stale.generation = 7;
    stale.consumed = 53;
    stale.generated = 1;
    stale.emitted = 1;
    stale.sampled = 900;
    stale.tokens = ember_core::mtp::padded_tokens(stale.tokens.len(), &[900]);
    stale.draft_cursor = 52;
    stale.width = 1;
    stale.status = 1;
    let table = record_table(&layout, &[(0, 0, stale), (0, 2, rec_live.clone())]);
    let records = WaveRecords::new(layout, &table);
    let wave = [
        WaveLane::finished(),
        WaveLane::submitted(0, 2, rec_live.sampled),
    ];
    let mut lanes = [finished, live];
    let commit = commit_wave(&plan, &mut lanes, &wave, &records).unwrap();
    let outcomes = commit.outcomes();
    assert!(outcomes[0].is_none());
    assert_eq!(outcomes[1].as_ref().unwrap().publish.published, vec![22]);
    assert_eq!(lanes[0].lane.text, vec![900]);
    assert_eq!(lanes[0].lane.end, Some(End::Length));
    assert_eq!(lanes[1].lane.text, vec![800, 22]);

    // A record binding for that finished lane is a typed refusal, not a
    // silent read or a second publication.
    let before = lanes.clone();
    let bound_finished = [
        WaveLane::submitted(0, 0, 900),
        WaveLane::submitted(0, 2, rec_live.sampled),
    ];
    let err = commit_wave(&plan, &mut lanes, &bound_finished, &records).unwrap_err();
    assert_eq!(
        err,
        WaveRefusal::Slot {
            lane: 0,
            at: Some(PhysicalSlot { frame: 0, slot: 0 }),
            fault: SlotFault::Unsubmitted,
        }
    );
    assert_lanes_unchanged(&lanes, &before);

    // Dropping the only live lane from `submitted` leaves no lane in the
    // round: that is a plan refusal, never a silent skip.
    let mut skipped = plan.clone();
    skipped.lengths[1] = None;
    skipped.submitted.clear();
    skipped.total_rows = 0;
    let err = commit_wave(&skipped, &mut lanes, &wave, &records).unwrap_err();
    assert_eq!(
        err,
        WaveRefusal::Plan {
            lane: None,
            detail: "a speculative wave needs at least one submitted lane".to_string(),
        }
    );
    assert_lanes_unchanged(&lanes, &before);
}

#[test]
fn a_bad_grammar_binding_rolls_back_the_atomic_wave_but_only_its_own_serving_lane() {
    let catalog = catalog();
    let (a, mut dev_a) = lane(7, 53, 900, 8, 512).unwrap();
    // Budget two: the admitted token leaves one, so the round spends the
    // budget and `commit_round` says Length; a staged Complete upgrades it
    // to Grammar.
    let (mut b, mut dev_b) = lane(8, 17, 800, 2, 512).unwrap();
    b.lane.grammar = true;
    let plan = plan_for(&catalog, &[a.clone(), b.clone()], 3);
    assert_eq!(plan.named.graph.width, 1);
    assert_eq!(plan.lengths, vec![Some(1), Some(1)]);
    let graph = plan.named.graph;
    let rec_a = dev_a.round(&graph, &a.limits, &[], 0, 10);
    let rec_b = dev_b.round(&graph, &b.limits, &[], 0, 20);
    let layout = layout();
    let table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 2, rec_b.clone())]);
    let records = WaveRecords::new(layout, &table);

    let steps = [GrammarStep::Complete];
    let mut fresh = [a.clone(), b.clone()];
    let fresh_before = fresh.clone();

    // The grammar step sequence is validated against the probed published
    // prefix before any lane is swapped: an all-zero mask refuses the whole
    // wave even though lane 0's record alone would have committed.
    let all_zero = [GrammarStep::Tokens(vec![0])];
    let mut bad = [
        WaveLane::submitted(0, 7, rec_a.sampled),
        WaveLane::submitted(0, 2, rec_b.sampled),
    ];
    bad[1].grammar = Some(&all_zero);
    let err = commit_wave(&plan, &mut fresh, &bad, &records).unwrap_err();
    assert_eq!(
        err,
        WaveRefusal::Grammar {
            lane: 1,
            at: Some(PhysicalSlot { frame: 0, slot: 2 }),
            detail: "step 0 is an all-zero mask instead of Complete".to_string(),
        }
    );
    assert_lanes_unchanged(&fresh, &fresh_before);

    let mut isolated = fresh.clone();
    let per_lane = commit_lanes(&plan, &mut isolated, &bad, &records).unwrap();
    assert_eq!(per_lane[1], LaneCommit::Refused(err));
    assert_eq!(isolated[1].lane, fresh_before[1].lane);
    assert_eq!(isolated[0].lane.text, vec![900, 10]);

    // The step count must equal the published prefix, not just be nonzero.
    let too_many = [
        GrammarStep::Tokens(vec![u32::MAX]),
        GrammarStep::Tokens(vec![u32::MAX]),
    ];
    let mut count_bad = [
        WaveLane::submitted(0, 7, rec_a.sampled),
        WaveLane::submitted(0, 2, rec_b.sampled),
    ];
    count_bad[1].grammar = Some(&too_many);
    let err = commit_wave(&plan, &mut fresh, &count_bad, &records).unwrap_err();
    assert_eq!(
        err,
        WaveRefusal::Grammar {
            lane: 1,
            at: Some(PhysicalSlot { frame: 0, slot: 2 }),
            detail: "2 staged grammar step(s) for 1 published token(s)".to_string(),
        }
    );
    assert_lanes_unchanged(&fresh, &fresh_before);

    let mut missing = [
        WaveLane::submitted(0, 7, rec_a.sampled),
        WaveLane::submitted(0, 2, rec_b.sampled),
    ];
    missing[1].grammar = None;
    let err = commit_wave(&plan, &mut fresh, &missing, &records).unwrap_err();
    assert_eq!(
        err,
        WaveRefusal::Grammar {
            lane: 1,
            at: Some(PhysicalSlot { frame: 0, slot: 2 }),
            detail: "a grammar lane requires staged grammar steps".to_string(),
        }
    );
    assert_lanes_unchanged(&fresh, &fresh_before);

    let mut unexpected = [
        WaveLane::submitted(0, 7, rec_a.sampled),
        WaveLane::submitted(0, 2, rec_b.sampled),
    ];
    unexpected[0].grammar = Some(&steps);
    let err = commit_wave(&plan, &mut fresh, &unexpected, &records).unwrap_err();
    assert!(
        matches!(err, WaveRefusal::Grammar { lane: 0, .. }),
        "unexpected refusal: {err:?}"
    );
    assert_lanes_unchanged(&fresh, &fresh_before);

    let mut wave = [
        WaveLane::submitted(0, 7, rec_a.sampled),
        WaveLane::submitted(0, 2, rec_b.sampled),
    ];
    wave[1].grammar = Some(&steps);
    let mut lanes = [a, b];
    let commit = commit_wave(&plan, &mut lanes, &wave, &records).unwrap();
    let outcomes = commit.outcomes();
    assert_eq!(outcomes[1].as_ref().unwrap().publish.published, vec![20]);
    assert_eq!(
        outcomes[1].as_ref().unwrap().publish.end,
        Some(End::Grammar)
    );
    assert_eq!(lanes[1].lane.end, Some(End::Grammar));
    assert_eq!(lanes[1].lane.text, vec![800, 20]);
    assert_eq!(lanes[0].lane.text, vec![900, 10]);

    let per_lane = commit_lanes(&plan, &mut fresh, &wave, &records).unwrap();
    for (i, atomic) in outcomes.iter().enumerate() {
        assert_eq!(per_lane[i], LaneCommit::Committed(atomic.clone().unwrap()));
        assert_eq!(fresh[i].lane, lanes[i].lane);
    }
}

#[test]
fn clean_retry_publishes_each_target_bonus_exactly_once() {
    let catalog = catalog();
    let (a, mut dev_a) = lane(7, 53, 900, 8, 512).unwrap();
    let (b, mut dev_b) = lane(8, 17, 800, 8, 512).unwrap();
    let plan = plan_for(&catalog, &[a.clone(), b.clone()], 3);
    let graph = plan.named.graph;
    let rec_a = dev_a.round(&graph, &a.limits, &[10, 11], 0, 12);
    let rec_b = dev_b.round(&graph, &b.limits, &[20, 21], 0, 22);
    let layout = layout();
    let wave = [
        WaveLane::submitted(0, 7, rec_a.sampled),
        WaveLane::submitted(0, 2, rec_b.sampled),
    ];
    let mut lanes = [a, b];
    let before = lanes.clone();

    let mut bad = rec_b.clone();
    bad.consumed += 1;
    let bad_table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 2, bad)]);
    let bad_records = WaveRecords::new(layout, &bad_table);
    let err = commit_wave(&plan, &mut lanes, &wave, &bad_records).unwrap_err();
    assert!(matches!(
        err,
        WaveRefusal::Round {
            lane: 1,
            fault: RoundFault::ConsumedDelta { .. },
            ..
        }
    ));
    assert_lanes_unchanged(&lanes, &before);
    assert_eq!(lanes[0].lane.text, vec![900]);
    assert_eq!(lanes[1].lane.text, vec![800]);

    let good_table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 2, rec_b.clone())]);
    let good_records = WaveRecords::new(layout, &good_table);
    let commit = commit_wave(&plan, &mut lanes, &wave, &good_records).unwrap();
    let outcomes = commit.outcomes();
    assert_eq!(outcomes[0].as_ref().unwrap().publish.published, vec![12]);
    assert_eq!(outcomes[1].as_ref().unwrap().publish.published, vec![22]);
    assert_eq!(lanes[0].lane.text, vec![900, 12]);
    assert_eq!(lanes[1].lane.text, vec![800, 22]);
    assert_eq!(lanes[0].lane.text.iter().filter(|t| **t == 12).count(), 1);
    assert_eq!(lanes[1].lane.text.iter().filter(|t| **t == 22).count(), 1);
    assert!(!lanes[0].lane.text.contains(&10));
    assert!(!lanes[0].lane.text.contains(&11));
    assert!(!lanes[1].lane.text.contains(&20));
    assert!(!lanes[1].lane.text.contains(&21));

    // Replaying the same wave must refuse (stale sequence) and publish
    // nothing a second time.
    let after = lanes.clone();
    let err = commit_wave(&plan, &mut lanes, &wave, &good_records).unwrap_err();
    assert!(matches!(
        err,
        WaveRefusal::Round {
            lane: 0,
            fault: RoundFault::Sequence { .. },
            ..
        }
    ));
    assert_lanes_unchanged(&lanes, &after);
}

#[test]
fn plan_shape_and_reserved_rows_are_validated_before_any_lane_moves() {
    let catalog = catalog();
    let (a, mut dev_a) = lane(7, 53, 900, 8, 512).unwrap();
    let (b, mut dev_b) = lane(8, 17, 800, 8, 512).unwrap();
    let plan = plan_for(&catalog, &[a.clone(), b.clone()], 3);
    let graph = plan.named.graph;
    let rec_a = dev_a.round(&graph, &a.limits, &[10, 11], 0, 12);
    let rec_b = dev_b.round(&graph, &b.limits, &[20, 21], 0, 22);
    let layout = layout();
    let table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 2, rec_b.clone())]);
    let records = WaveRecords::new(layout, &table);
    let wave = [
        WaveLane::submitted(0, 7, rec_a.sampled),
        WaveLane::submitted(0, 2, rec_b.sampled),
    ];
    let mut lanes = [a, b];
    let before = lanes.clone();

    let mut short = plan.clone();
    short.lengths.pop();
    let err = commit_wave(&short, &mut lanes, &wave, &records).unwrap_err();
    assert!(matches!(err, WaveRefusal::Plan { lane: None, .. }));
    assert_lanes_unchanged(&lanes, &before);

    let mut wrong_total = plan.clone();
    wrong_total.total_rows += 1;
    let err = commit_wave(&wrong_total, &mut lanes, &wave, &records).unwrap_err();
    assert_eq!(
        err,
        WaveRefusal::Plan {
            lane: None,
            detail: "the plan reserves 7 row(s) but its lengths sum to 6".to_string(),
        }
    );
    assert_lanes_unchanged(&lanes, &before);

    let mut reordered = plan.clone();
    reordered.submitted.reverse();
    let err = commit_wave(&reordered, &mut lanes, &wave, &records).unwrap_err();
    assert_eq!(
        err,
        WaveRefusal::Plan {
            lane: None,
            detail: "the submitted lane list is not the planned lanes in admission order"
                .to_string(),
        }
    );
    assert_lanes_unchanged(&lanes, &before);

    // A live lane outside the cohort mask is legal: its length is `None`,
    // it is absent from `submitted`, and its binding is `finished`. The
    // reference submits only the round's mask (`scheduler/rounds.rs:296-436`).
    let mut masked = plan.clone();
    masked.lengths[1] = None;
    masked.submitted = vec![0];
    masked.total_rows = masked.lengths.iter().flatten().copied().sum();
    let mut dangling = masked.clone();
    dangling.submitted = vec![0, 1];
    let err = commit_wave(&dangling, &mut lanes, &wave, &records).unwrap_err();
    assert_eq!(
        err,
        WaveRefusal::Plan {
            lane: None,
            detail: "the submitted lane list is not the planned lanes in admission order"
                .to_string(),
        }
    );
    assert_lanes_unchanged(&lanes, &before);
    let mut too_long = plan.clone();
    too_long.lengths[0] = Some(4);
    too_long.total_rows = 7;
    let err = commit_wave(&too_long, &mut lanes, &wave, &records).unwrap_err();
    assert!(
        matches!(err, WaveRefusal::Plan { lane: Some(0), .. }),
        "unexpected refusal: {err:?}"
    );
    assert_lanes_unchanged(&lanes, &before);

    let mut empty_plan = plan.clone();
    empty_plan.lengths.clear();
    empty_plan.submitted.clear();
    empty_plan.total_rows = 0;
    let mut no_lanes: [ServingLane; 0] = [];
    let err = commit_wave(&empty_plan, &mut no_lanes, &[], &records).unwrap_err();
    assert_eq!(
        err,
        WaveRefusal::Plan {
            lane: None,
            detail: "a speculative wave needs at least one lane".to_string(),
        }
    );

    // The legal mask commits only its submitted lane; the masked-out lane
    // keeps its state and binding.
    let masked_wave = [
        WaveLane::submitted(0, 7, rec_a.sampled),
        WaveLane::finished(),
    ];
    let commit = commit_wave(&masked, &mut lanes, &masked_wave, &records).unwrap();
    assert!(commit.outcomes()[1].is_none());
    assert_ne!(
        lanes[0].lane.text, before[0].lane.text,
        "the submitted lane committed its record"
    );
    assert_eq!(
        lanes[1].lane.text, before[1].lane.text,
        "the masked-out lane is untouched"
    );
}

#[test]
fn device_prefix_ceilings_may_exceed_the_captured_packed_budget() {
    let name = "packed-speculative2x8-drafts7-tokens10";
    let graph = SpecGraph::from_name(name).unwrap();
    let (a, _) = lane(7, 53, 900, 16, 512).unwrap();
    let (b, _) = lane(8, 17, 800, 16, 512).unwrap();
    let plan = RoundPlan {
        named: crate::mtp_serve::NamedSpecGraph {
            name: name.to_string(),
            graph,
            device_prefix: true,
            draft_bindings: true,
            state_rows_per_request: 8,
            draft_cursor_lag: None,
        },
        lengths: vec![Some(8), Some(8)],
        submitted: vec![0, 1],
        total_rows: 16,
        width_reason: None,
        probe: false,
        ledger_decision: None,
    };
    assert!(
        validate_plan(&plan, &[a.clone(), b.clone()]).is_ok(),
        "two eight-row ceilings are legal for a ten-row device-prefix graph"
    );

    let mut host = plan;
    host.named.device_prefix = false;
    let err = validate_plan(&host, &[a, b]).unwrap_err();
    assert!(
        matches!(&err, WaveRefusal::Plan { detail, .. }
            if detail.contains("packed capacity")),
        "a host-allocated plan still has to fit P: {err:?}"
    );
}

#[test]
fn one_refused_record_does_not_roll_back_a_committed_sibling() {
    let catalog = catalog();
    let (a, mut dev_a) = lane(7, 53, 900, 6, 512).unwrap();
    let (b, mut dev_b) = lane(8, 17, 800, 6, 512).unwrap();
    let plan = plan_for(&catalog, &[a.clone(), b.clone()], 3);
    let graph = plan.named.graph;
    let rec_a = dev_a.round(&graph, &a.limits, &[10, 11], 2, 12);
    let rec_b = dev_b.round(&graph, &b.limits, &[20, 21], 0, 22);

    let layout = layout();
    let mut bad = rec_b.clone();
    bad.consumed += 1;
    let table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 2, bad)]);
    let records = WaveRecords::new(layout, &table);
    let wave = [
        WaveLane::submitted(0, 7, rec_a.sampled),
        WaveLane::submitted(0, 2, rec_b.sampled),
    ];
    let mut lanes = [a, b];
    let untouched = lanes[1].clone();
    let outcomes = commit_lanes(&plan, &mut lanes, &wave, &records).unwrap();
    assert!(
        matches!(outcomes[0], LaneCommit::Committed(_)),
        "the valid sibling must commit: {outcomes:?}"
    );
    assert!(
        matches!(
            outcomes[1],
            LaneCommit::Refused(WaveRefusal::Round {
                lane: 1,
                fault: RoundFault::ConsumedDelta { .. },
                ..
            })
        ),
        "the bad record must be refused: {outcomes:?}"
    );
    assert_eq!(lanes[0].lane.text, vec![900, 10, 11, 12]);
    assert_eq!(
        lanes[1].lane, untouched.lane,
        "a refused lane does not move"
    );
    assert_eq!(lanes[1].lane.text, vec![800]);
    assert!(!lanes[0].lane.text.contains(&20));
    assert!(!lanes[0].lane.text.contains(&21));
    assert!(!lanes[1].lane.text.contains(&10));
    assert!(!lanes[1].lane.text.contains(&11));

    // A refused lane is ended by serving, not retried against device state
    // that already advanced. The next wave replans only the sibling and
    // leaves the failed lane's text untouched.
    lanes[1].lane.end = Some(End::Length);
    let retry = plan_for(&catalog, &lanes, 3);
    assert_eq!(retry.submitted, vec![0]);
    assert_eq!(retry.lengths, vec![Some(2), None]);
    let rec_a2 = dev_a.round(&retry.named.graph, &lanes[0].limits, &[13], 1, 14);
    let table = record_table(&layout, &[(0, 7, rec_a2.clone())]);
    let records = WaveRecords::new(layout, &table);
    let wave = [
        WaveLane::submitted(0, 7, rec_a2.sampled),
        WaveLane::finished(),
    ];
    let outcomes = commit_lanes(&retry, &mut lanes, &wave, &records).unwrap();
    assert!(
        matches!(outcomes[0], LaneCommit::Committed(_)),
        "{outcomes:?}"
    );
    assert_eq!(outcomes[1], LaneCommit::Idle);
    assert_eq!(lanes[0].lane.text, vec![900, 10, 11, 12, 13, 14]);
    assert_eq!(lanes[1].lane.text, vec![800]);
}

#[test]
fn one_launch_holds_three_accepted_lengths_without_cross_publication() {
    let catalog = catalog();
    let (a, mut dev_a) = lane(7, 53, 900, 8, 512).unwrap();
    let (b, mut dev_b) = lane(8, 17, 800, 8, 512).unwrap();
    let (c, mut dev_c) = lane(9, 31, 700, 8, 512).unwrap();
    let plan = plan_for(&catalog, &[a.clone(), b.clone(), c.clone()], 4);
    let graph = plan.named.graph;
    // accepted 2 of 2 drafts -> emitted 3; accepted 0 -> emitted 1;
    // accepted 1 of 2 -> emitted 2. One launch, three acceptance lengths.
    let rec_a = dev_a.round(&graph, &a.limits, &[10, 11], 2, 12);
    let rec_b = dev_b.round(&graph, &b.limits, &[20, 21], 0, 22);
    let rec_c = dev_c.round(&graph, &c.limits, &[30, 31], 1, 32);
    assert_eq!(rec_a.emitted, 3);
    assert_eq!(rec_b.emitted, 1);
    assert_eq!(rec_c.emitted, 2);

    let layout = layout();
    let table = record_table(
        &layout,
        &[
            (0, 7, rec_a.clone()),
            (0, 2, rec_b.clone()),
            (0, 5, rec_c.clone()),
        ],
    );
    let records = WaveRecords::new(layout, &table);
    let wave = [
        WaveLane::submitted(0, 7, rec_a.sampled),
        WaveLane::submitted(0, 2, rec_b.sampled),
        WaveLane::submitted(0, 5, rec_c.sampled),
    ];
    let mut lanes = [a, b, c];
    let before = lanes.clone();
    let outcomes = commit_lanes(&plan, &mut lanes, &wave, &records).unwrap();

    let published = |index: usize| {
        let LaneCommit::Committed(outcome) = &outcomes[index] else {
            panic!("lane {index} did not commit: {outcomes:?}");
        };
        outcome
    };
    assert_eq!(published(0).publish.published, vec![10, 11, 12]);
    assert_eq!(published(0).publish.offered, 2);
    assert_eq!(published(0).publish.accepted, 2);
    assert_eq!(published(1).publish.published, vec![22]);
    assert_eq!(published(1).publish.offered, 2);
    assert_eq!(published(1).publish.accepted, 0);
    assert_eq!(published(2).publish.published, vec![30, 32]);
    assert_eq!(published(2).publish.offered, 2);
    assert_eq!(published(2).publish.accepted, 1);

    assert_eq!(lanes[0].lane.text, vec![900, 10, 11, 12]);
    assert_eq!(lanes[1].lane.text, vec![800, 22]);
    assert_eq!(lanes[2].lane.text, vec![700, 30, 32]);
    for (lane, before) in lanes.iter().zip(&before) {
        assert_eq!(
            lane.lane.snapshot_point(),
            lane.lane.consumed,
            "the snapshot cursor is the committed prefix"
        );
        assert_ne!(lane.lane, before.lane);
    }
    // Rejected drafts stay in the device record and never become text.
    for rejected in [20, 21, 31] {
        assert!(!lanes[0].lane.text.contains(&rejected));
        assert!(!lanes[1].lane.text.contains(&rejected));
        assert!(!lanes[2].lane.text.contains(&rejected));
    }
    assert!(!lanes[0].lane.text.contains(&22));
    assert!(!lanes[1].lane.text.contains(&12));
    assert!(!lanes[2].lane.text.contains(&12));
}

#[test]
fn run_wave_plans_launches_once_and_commits_each_lane() {
    let catalog = catalog();
    let (a, mut dev_a) = lane(7, 53, 900, 6, 512).unwrap();
    let (b, mut dev_b) = lane(8, 17, 800, 6, 512).unwrap();
    let mut lanes = [a, b];
    let expected = plan_for(&catalog, &lanes, catalog.max_width());
    let rec_a = dev_a.round(&expected.named.graph, &lanes[0].limits, &[10], 1, 12);
    let rec_b = dev_b.round(&expected.named.graph, &lanes[1].limits, &[20], 1, 22);
    let layout = layout();
    let table = record_table(&layout, &[(0, 7, rec_a.clone()), (0, 2, rec_b.clone())]);
    let mut launches = 0usize;
    let policy = fixed_policy(&catalog);
    let (outcomes, _timings) = run_wave(&catalog, &mut lanes, &[7, 2], &policy, |plan, staged| {
        launches += 1;
        assert_eq!(staged.len(), 2, "one launch carries both lanes");
        assert_eq!(plan.named.name, expected.named.name);
        assert_eq!(plan.lengths, expected.lengths);
        Ok((layout, 0, table.clone(), vec![rec_a.sampled, rec_b.sampled]))
    })
    .unwrap();
    assert_eq!(launches, 1, "one speculative launch for the wave");
    assert!(matches!(outcomes[0], LaneCommit::Committed(_)));
    assert!(matches!(outcomes[1], LaneCommit::Committed(_)));
    assert_eq!(lanes[0].lane.text, vec![900, 10, 12]);
    assert_eq!(lanes[1].lane.text, vec![800, 20, 22]);

    // A launch failure is wave-level: no lane moves and the caller can
    // still answer every client through its abandon path.
    let before = lanes.clone();
    let error = run_wave(&catalog, &mut lanes, &[7, 2], &policy, |_plan, _staged| {
        Err(anyhow::anyhow!("device launch failed"))
    })
    .unwrap_err();
    assert!(error.to_string().contains("device launch failed"));
    assert_lanes_unchanged(&lanes, &before);
}

#[test]
fn a_reused_physical_lane_rejects_the_previous_requests_record() {
    let catalog = catalog();
    // The old request ends `length`; its sidecar is replaced, not edited.
    let (old, mut old_dev) = lane(7, 53, 900, 3, 512).unwrap();
    let plan = plan_for(&catalog, std::slice::from_ref(&old), 2);
    let rec = old_dev.round(&plan.named.graph, &old.limits, &[10], 1, 11);
    let layout = layout();
    let table = record_table(&layout, &[(0, 0, rec.clone())]);
    let records = WaveRecords::new(layout, &table);
    let wave = [WaveLane::submitted(0, 0, rec.sampled)];
    let outcomes = commit_lanes(&plan, &mut [old.clone()], &wave, &records).unwrap();
    assert!(matches!(outcomes[0], LaneCommit::Committed(_)));

    // A new request reuses the physical slot with a new generation and its
    // own admission record. No previous draft/text may survive.
    let admission = admission(8, 10, 55);
    let fresh = ServingLane::from_admission_record(
        &admission,
        8,
        10,
        55,
        5,
        512,
        vec![EOS],
        ember_core::mtp::EosPolicy::default(),
        VOCAB,
        false,
        false,
    )
    .unwrap();
    assert_eq!(fresh.lane.text, vec![55]);
    assert_eq!(fresh.lane.pending, Some(55));
    let plan = plan_for(&catalog, std::slice::from_ref(&fresh), 2);
    // The old generation's row is not a valid transition for the new lane.
    let stale_table = record_table(&layout, &[(0, 0, rec.clone())]);
    let stale_records = WaveRecords::new(layout, &stale_table);
    let stale_wave = [WaveLane::submitted(0, 0, rec.sampled)];
    let before = fresh.clone();
    let outcomes = commit_lanes(&plan, &mut [fresh.clone()], &stale_wave, &stale_records).unwrap();
    assert!(matches!(
        outcomes[0],
        LaneCommit::Refused(WaveRefusal::Round {
            fault: RoundFault::Epoch { .. },
            ..
        })
    ));
    assert_eq!(fresh.lane, before.lane);

    // A valid new record publishes only the new request's token.
    let mut device = DeviceLane::new(8, 5, 10, 55, &fresh.limits);
    let rec = device.round(&plan.named.graph, &fresh.limits, &[66], 0, 67);
    let table = record_table(&layout, &[(0, 0, rec.clone())]);
    let records = WaveRecords::new(layout, &table);
    let wave = [WaveLane::submitted(0, 0, rec.sampled)];
    let mut reused = [fresh.clone()];
    let outcomes = commit_lanes(&plan, &mut reused, &wave, &records).unwrap();
    assert!(
        matches!(outcomes[0], LaneCommit::Committed(_)),
        "{outcomes:?}"
    );
    assert_eq!(reused[0].lane.text, vec![55, 67]);
    assert!(!reused[0].lane.text.contains(&900));
    assert!(!reused[0].lane.text.contains(&10));
    assert!(!reused[0].lane.text.contains(&11));
}

#[test]
fn round_stager_changed_span_diffs_minimal_subranges_and_preserves_duplicates_and_gaps() {
    const VA_PT: u64 = 0x2000;
    const VA_Z: u64 = 0x8000;
    let mut stager = RoundStager::new();
    let mut vram_pt = vec![0xAAu8; 4096];
    let mut vram_z = vec![0xBBu8; 256];

    // Round 1: cold -> full upload.
    let mut pt = vec![0u8; 4096];
    pt[..16].copy_from_slice(&[1u8; 16]);
    stager.begin_round();
    assert_eq!(stager.changed_span(VA_PT, &pt), Some((0, 4096)));
    vram_pt.copy_from_slice(&pt);
    assert_eq!(stager.changed_zero_span(VA_Z, 128), Some((0, 128)));
    vram_z[..128].fill(0);
    stager.end_round();

    // Round 2: identical -> None (0 bytes uploaded).
    stager.begin_round();
    assert_eq!(stager.changed_span(VA_PT, &pt), None);
    assert_eq!(stager.changed_zero_span(VA_Z, 128), None);
    assert_eq!(stager.bytes, 0);
    assert_eq!(stager.skipped_bytes, 4096 + 128);
    stager.end_round();

    // Round 3: append 4 bytes at offset 16 inside 4 KiB buffer -> only (16, 20),
    // and grow zero buffer 128 -> 192 -> only (128, 192).
    pt[16..20].copy_from_slice(&[7, 8, 9, 10]);
    stager.begin_round();
    let span = stager.changed_span(VA_PT, &pt);
    assert_eq!(span, Some((16, 20)));
    if let Some((lo, hi)) = span {
        vram_pt[lo..hi].copy_from_slice(&pt[lo..hi]);
    }
    let zspan = stager.changed_zero_span(VA_Z, 192);
    assert_eq!(zspan, Some((128, 192)));
    if let Some((lo, hi)) = zspan {
        vram_z[lo..hi].fill(0);
    }
    assert_eq!(vram_pt, pt);
    assert!(vram_z[..192].iter().all(|&b| b == 0));
    stager.end_round();

    // Round 4: cross-8-byte edit at offsets 1003..1021, and Bytes -> AllZeros
    // only zeroes the nonzero prefix [0, 20) plus [1003, 1021).
    pt[1003..1021].copy_from_slice(&[0x55u8; 18]);
    stager.begin_round();
    let span = stager.changed_span(VA_PT, &pt);
    assert_eq!(span, Some((1003, 1021)));
    if let Some((lo, hi)) = span {
        vram_pt[lo..hi].copy_from_slice(&pt[lo..hi]);
    }
    assert_eq!(vram_pt, pt);
    stager.end_round();

    // Round 5: zero VA_PT -> minimal nonzero span [0, 1021) instead of 4096 B!
    stager.begin_round();
    let span = stager.changed_zero_span(VA_PT, 4096);
    assert_eq!(span, Some((0, 1021)));
    if let Some((lo, hi)) = span {
        vram_pt[lo..hi].fill(0);
    }
    assert!(vram_pt.iter().all(|&b| b == 0));
    // Duplicate write to same VA within same round must return full (0, len).
    let dup = vec![0x33u8; 64];
    assert_eq!(stager.changed_span(VA_PT, &dup), Some((0, 64)));
    vram_pt[..64].copy_from_slice(&dup);
    stager.end_round();

    // Round 6: gap round (omit VA_PT) -> round 7 must upload full span on return.
    stager.begin_round();
    stager.end_round();
    stager.begin_round();
    assert_eq!(stager.changed_span(VA_PT, &dup), Some((0, 64)));
    stager.end_round();
}

#[test]
fn seen_slots_tracks_inline_and_overflow_slots_per_frame() {
    let f0 = Some((0usize, 0usize));
    let f1 = Some((1usize, 0usize));
    let s3 = PhysicalSlot { frame: 0, slot: 3 };
    let s127 = PhysicalSlot {
        frame: 0,
        slot: 127,
    };
    let s128 = PhysicalSlot {
        frame: 0,
        slot: 128,
    };
    let s511 = PhysicalSlot {
        frame: 0,
        slot: 511,
    };
    let s512 = PhysicalSlot {
        frame: 0,
        slot: 512,
    };
    // 1. Small inline mode (`<= 8` lanes): works for arbitrary slot ids without TLS.
    with_seen_slots(4, |seen| {
        assert!(matches!(seen, SeenSlots::Small { .. }));
        assert_eq!(seen.find(None, s3), None);
        seen.insert(s3, 0);
        seen.insert(s512, 1);
        assert_eq!(seen.find(f0, s3), Some(0));
        assert_eq!(seen.find(f0, s512), Some(1));
        assert_eq!(seen.find(f1, s3), None);
    });
    // 2. Wide generation-stamped TLS mode (`> 8` lanes): O(1) for `0..512`, overflow `>= 512`,
    //    and generation bump isolates consecutive waves cleanly including u32::MAX wraparound.
    with_seen_slots(256, |seen| {
        assert!(matches!(seen, SeenSlots::Wide(_)));
        assert_eq!(seen.find(None, s3), None);
        seen.insert(s3, 0);
        seen.insert(s127, 1);
        seen.insert(s128, 2);
        seen.insert(s511, 3);
        if let SeenSlots::Wide(w) = seen {
            assert!(
                w.overflow.is_empty(),
                "slots 0..512 stay in O(1) generation-stamped table"
            );
        }
        seen.insert(s512, 4);
        assert_eq!(seen.find(f0, s3), Some(0));
        assert_eq!(seen.find(f0, s127), Some(1));
        assert_eq!(seen.find(f0, s128), Some(2));
        assert_eq!(seen.find(f0, s511), Some(3));
        assert_eq!(seen.find(f0, s512), Some(4));
        assert_eq!(seen.find(f0, PhysicalSlot { frame: 0, slot: 4 }), None);
        assert_eq!(
            seen.find(
                f0,
                PhysicalSlot {
                    frame: 0,
                    slot: 256
                }
            ),
            None
        );
        assert_eq!(seen.find(f0, PhysicalSlot { frame: 1, slot: 3 }), None);
        assert_eq!(seen.find(f1, s3), None);
        assert_eq!(seen.find(f1, s511), None);
    });
    // Next wave must not observe previous wave's slots.
    with_seen_slots(256, |seen| {
        assert_eq!(seen.find(f0, s3), None);
        assert_eq!(seen.find(f0, s511), None);
        assert_eq!(seen.find(f0, s512), None);
    });
    // Generation wraparound (`u32::MAX -> 0 -> 1`) resets `slot_gen` cleanly.
    let mut wrap = WideSeenScratch::EMPTY;
    wrap.gen = u32::MAX - 1;
    wrap.begin_wave();
    assert_eq!(wrap.gen, u32::MAX);
    wrap.insert(s3, 7);
    assert_eq!(wrap.find(f0, s3), Some(7));
    wrap.begin_wave();
    assert_eq!(wrap.gen, 1);
    assert_eq!(wrap.find(f0, s3), None);
}

#[test]
fn run_wave_with_plan_reuse_preserves_caller_read_buffers() {
    let catalog = catalog();
    let (lane0, mut dev0) = lane(1, 10, 10, 32, 512).unwrap();
    let (lane1, mut dev1) = lane(2, 10, 20, 32, 512).unwrap();
    let mut lanes = [lane0, lane1];
    let plan = plan_for(&catalog, &lanes, 2);
    let layout = layout();
    let mut table_buf = Vec::with_capacity(layout.table_bytes());
    let mut pending_buf = Vec::with_capacity(8);
    let table_ptr = table_buf.as_ptr();
    let pending_ptr = pending_buf.as_ptr();
    for step in 0..3u32 {
        let rec0 = dev0.round(
            &plan.named.graph,
            &lanes[0].limits,
            &[10 + step],
            0,
            30 + step,
        );
        let rec1 = dev1.round(
            &plan.named.graph,
            &lanes[1].limits,
            &[20 + step],
            0,
            40 + step,
        );
        let expected = record_table(&layout, &[(0, 0, rec0.clone()), (0, 1, rec1.clone())]);
        let (commits, _timings) = run_wave_with_plan_reuse(
            &mut lanes,
            &[0, 1],
            &plan,
            &mut table_buf,
            &mut pending_buf,
            |_plan, _lanes, t, p| {
                t.clear();
                t.extend_from_slice(&expected);
                p.clear();
                p.extend_from_slice(&[rec0.sampled, rec1.sampled]);
                Ok((layout, 0))
            },
        )
        .unwrap();
        assert!(commits
            .iter()
            .all(|c| matches!(c, LaneCommit::Committed(_))));
    }
    assert_eq!(
        table_buf.as_ptr(),
        table_ptr,
        "table buffer must not reallocate"
    );
    assert_eq!(
        pending_buf.as_ptr(),
        pending_ptr,
        "pending buffer must not reallocate"
    );
}

#[test]
fn readback_binds_sparse_lanes_by_physical_slot_and_isolates_refusals() {
    let catalog = catalog();
    let (a, mut dev_a) = lane(7, 53, 900, 6, 512).unwrap();
    let (b, _) = lane(8, 17, 800, 6, 512).unwrap();
    let mut lanes = vec![a, b];
    let mut plan = plan_for(&catalog, &lanes, 2);
    let rec = dev_a.round(&plan.named.graph, &lanes[0].limits, &[10], 1, 12);
    let last_length = plan.lengths.pop().unwrap();
    plan.lengths.resize(64, None);
    plan.lengths.push(last_length);
    plan.submitted[1] = 64;
    lanes.resize(65, lanes[1].clone());
    let layout = layout();
    let mut slots = vec![7; lanes.len()];
    slots[64] = 2;
    let mut pending = vec![rec.sampled; lanes.len()];
    pending[64] = -2;
    let mut table = record_table(&layout, &[(0, 7, rec)]);
    let (commits, _) = run_wave_with_plan_reuse(
        &mut lanes,
        &slots,
        &plan,
        &mut table,
        &mut pending,
        |_, _, _, _| Ok((layout, 0)),
    )
    .unwrap();
    assert_eq!(lanes[0].lane.text, [900, 10, 12]);
    assert!(matches!(commits[0], LaneCommit::Committed(_)));
    assert!(commits[1..64].iter().all(|c| matches!(c, LaneCommit::Idle)));
    assert!(matches!(
        commits[64],
        LaneCommit::Refused(WaveRefusal::Slot {
            lane: 64,
            at: Some(PhysicalSlot { frame: 0, slot: 2 }),
            fault: SlotFault::InvalidPending,
        })
    ));
    assert!(lanes[1..].iter().all(|lane| lane.lane.text == [800]));
}

#[test]
fn round_stager_inline_values_linear_spill_and_in_place_span_patch() {
    let mut stager = RoundStager::new();
    assert!(matches!(stager.slots, StagerStore::Linear { .. }));

    // Exercise inline <=32B buffers, >32B heap buffers, in-place subrange
    // patches, and transitions between Inline / Bytes / AllZeros.
    let mut small = [0u8; 8];
    let mut big = vec![0x11u8; 256];
    let mut vram_small = [0u8; 8];
    let mut vram_big = vec![0u8; 256];

    for round in 0..8u64 {
        small.copy_from_slice(&round.to_le_bytes());
        if round > 0 {
            let off = (round as usize * 17) % 240;
            big[off..off + 4].copy_from_slice(&(round as u32).to_le_bytes());
        }
        stager.begin_round();
        if let Some((lo, hi)) = stager.changed_span(0x1000, &small) {
            vram_small[lo..hi].copy_from_slice(&small[lo..hi]);
        }
        if let Some((lo, hi)) = stager.changed_span(0x2000, &big) {
            vram_big[lo..hi].copy_from_slice(&big[lo..hi]);
        }
        assert_eq!(vram_small, small);
        assert_eq!(vram_big, big);
        stager.end_round();
    }
    assert!(matches!(stager.slots, StagerStore::Linear { .. }));

    // Spill above INLINE_STAGER_LIMIT into Map, then prune back to Linear.
    stager.begin_round();
    for i in 0..270u64 {
        let va = 0x10_0000 + i * 64;
        assert_eq!(stager.changed_span(va, &i.to_le_bytes()), Some((0, 8)));
    }
    stager.end_round();
    assert!(matches!(stager.slots, StagerStore::Map(_)));

    // Keep only 4 active VAs on the next round -> prune collapses Map back to Linear.
    stager.begin_round();
    for i in 0..4u64 {
        let va = 0x10_0000 + i * 64;
        assert_eq!(stager.changed_span(va, &i.to_le_bytes()), None);
    }
    stager.end_round();
    assert!(matches!(stager.slots, StagerStore::Linear { .. }));
}
