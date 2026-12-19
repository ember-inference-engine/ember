//! CPU witness for two upload slots. `measured_packed_gb202` reshapes the
//! recorded four-row contract; this is not a capture of preview b16w8p47.
use super::WaveUpload;
use crate::contract_stage::SpecStageLane;
use ember_core::stage::Sampling;
use ember_core::{Directory, Frame, LoadPlan, Metadata};

const LANES: usize = 16;
const WIDTH: usize = 8;
const EXECUTION_ROWS: u64 = 8;
const GRAPH: &str = "packed-speculative16x8-drafts7-tokens64";

fn c16_frame(sequence: i64) -> (Frame, LoadPlan) {
    let (pkg, plan) = crate::contract_spec::measured_packed_gb202(&[GRAPH]);
    let pages: Vec<Vec<i32>> = (0..LANES)
        .map(|row| vec![1 + i32::try_from(row).expect("a fixture row")])
        .collect();
    let lanes: Vec<SpecStageLane<'_>> = (0..LANES)
        .map(|row| SpecStageLane {
            row,
            slot: i64::try_from(row).expect("a fixture slot"),
            state_slot: crate::contract_stage::speculative_state_slot(
                i64::try_from(row).expect("a fixture slot"),
                EXECUTION_ROWS,
            ),
            generation: 1,
            consumed: 0,
            length: WIDTH,
            pending: -1,
            pages: &pages[row],
            seed: u64::try_from(row).expect("a fixture row"),
            top_k: -1,
            eos_count: 0,
        })
        .collect();
    let sampling = Sampling::default();
    let (frame, _report) = crate::contract_stage::speculative_batch(
        &pkg,
        &plan,
        GRAPH,
        &lanes,
        sequence,
        64,
        &sampling,
        &[],
        EXECUTION_ROWS,
    )
    .expect("the recorded contract stages a C16 speculative frame");
    (frame, plan)
}

/// Check the full byte sequence and every destination range (including
/// merged writes) without materializing a half-million-entry memory map.
fn verify(wave: &WaveUpload, frame: &Frame, plan: &LoadPlan, dir: &Directory) {
    let arena = wave.arena.as_ref().unwrap();
    let mut copies = wave.copies.iter().copied();
    let mut span = None;
    for write in frame.writes.iter().filter(|w| w.launch == 0) {
        let len = write.data.as_ref().map_or(write.len, Vec::len);
        if len == 0 {
            continue;
        }
        let (va, offset, left) = span.take().or_else(|| copies.next()).unwrap();
        assert_eq!(va, crate::session::staging_va(write, plan, dir).unwrap());
        assert!(len <= left);
        let packed = arena.get(offset, len);
        match &write.data {
            Some(data) => assert_eq!(packed, data),
            None => assert!(packed.iter().all(|&b| b == 0)),
        }
        if len < left {
            span = Some((va + len as u64, offset + len, left - len));
        }
    }
    assert!(span.is_none() && copies.next().is_none());
}

#[test]
fn preparing_c16_does_not_overwrite_the_in_flight_upload() {
    let (current, plan) = c16_frame(100);
    let (next, _) = c16_frame(101);
    let dir = Metadata::parse(
        include_bytes!("../../../../../../fixtures/gb202-manifest.bin"),
        u64::MAX,
    )
    .unwrap()
    .directory()
    .unwrap();
    let mut active = WaveUpload::default();
    let mut spare = WaveUpload::default();
    assert!(active.pack_frame(&current, &plan, &dir).unwrap());
    active.unsynced = true;
    assert!(spare.pack_frame(&next, &plan, &dir).unwrap());
    verify(&active, &current, &plan, &dir);
    verify(&spare, &next, &plan, &dir);
    let bytes: usize = spare.copies.iter().map(|&(_, _, len)| len).sum();
    eprintln!(
        "C16 host pack: {} writes, {bytes} bytes, {} boundary copies",
        next.writes.iter().filter(|w| w.launch == 0).count(),
        spare.copies.len()
    );
}

#[test]
fn resident_c16_window_prepack_matches_full_device_image_with_minimal_delta() {
    use super::WaveResident;
    use std::collections::BTreeMap;

    let (pkg, plan) = crate::contract_spec::measured_packed_gb202(&[GRAPH]);
    let dir = Metadata::parse(
        include_bytes!("../../../../../../fixtures/gb202-manifest.bin"),
        u64::MAX,
    )
    .unwrap()
    .directory()
    .unwrap();
    let pages: Vec<Vec<i32>> = (0..LANES)
        .map(|row| vec![1 + i32::try_from(row).expect("a fixture row")])
        .collect();
    let lanes: Vec<SpecStageLane<'_>> = (0..LANES)
        .map(|row| SpecStageLane {
            row,
            slot: i64::try_from(row).expect("a fixture slot"),
            state_slot: crate::contract_stage::speculative_state_slot(
                i64::try_from(row).expect("a fixture slot"),
                EXECUTION_ROWS,
            ),
            generation: 1,
            consumed: 0,
            length: WIDTH,
            pending: -1,
            pages: &pages[row],
            seed: u64::try_from(row).expect("a fixture row"),
            top_k: -1,
            eos_count: 0,
        })
        .collect();
    let sampling = Sampling::default();
    let (r1_full, _) = crate::contract_stage::speculative_batch(
        &pkg,
        &plan,
        GRAPH,
        &lanes,
        100,
        64,
        &sampling,
        &[],
        EXECUTION_ROWS,
    )
    .unwrap();
    let (r2_full, _) = crate::contract_stage::speculative_batch(
        &pkg,
        &plan,
        GRAPH,
        &lanes,
        101,
        64,
        &sampling,
        &[],
        EXECUTION_ROWS,
    )
    .unwrap();

    let apply_frame = |img: &mut BTreeMap<u64, u8>, f: &Frame| {
        for w in f.writes.iter().filter(|w| w.launch == 0) {
            let va = crate::session::staging_va(w, &plan, &dir).unwrap();
            match w.data.as_deref() {
                Some(bytes) => {
                    for (i, &b) in bytes.iter().enumerate() {
                        img.insert(va + i as u64, b);
                    }
                }
                None => {
                    for i in 0..w.len {
                        img.insert(va + i as u64, 0);
                    }
                }
            }
        }
    };
    let apply_wave = |img: &mut BTreeMap<u64, u8>, wave: &WaveUpload| -> usize {
        let arena = wave.arena.as_ref().unwrap();
        let mut total = 0usize;
        for &(va, off, len) in &wave.copies {
            for (i, &b) in arena.get(off, len).iter().enumerate() {
                img.insert(va + i as u64, b);
            }
            total += len;
        }
        total
    };

    let mut ref_img = BTreeMap::new();
    let mut got_img = BTreeMap::new();
    let mut resident = WaveResident::new(true);
    let mut active = WaveUpload::default();
    let mut spare = WaveUpload::default();

    // Round 1 cold upload on real GB202 C16 contract.
    apply_frame(&mut ref_img, &r1_full);
    assert!(active
        .pack_frame_resident(&r1_full, &plan, &dir, &resident, false)
        .unwrap());
    let r1_bytes = apply_wave(&mut got_img, &active);
    assert_eq!(got_img, ref_img);
    let ops = std::mem::take(&mut active.pending_resident);
    resident.set_in_flight(ops);

    // Round 2 window pre-pack while round 1 is in flight (`include_in_flight = true`):
    // skip resident all-ones grammar masks during staging, then diff remaining writes.
    let skip_masks = resident.resident_all_ones_mask_slots(&plan, true);
    assert_eq!(
        skip_masks,
        ember_core::stage_contract::SlotMask::all(LANES),
        "all 16 unconstrained slots must be resident all-ones masks in flight"
    );
    let (r2_fast, _) = crate::contract_stage::speculative_batch_with_resident_masks(
        &pkg,
        &plan,
        GRAPH,
        &lanes,
        101,
        64,
        &sampling,
        &[],
        EXECUTION_ROWS,
        skip_masks,
    )
    .unwrap();
    assert!(
        r2_fast
            .writes
            .iter()
            .all(|w| w.buffer != "sampling_grammar_mask"),
        "resident mask skip must omit all 16 sampling_grammar_mask writes from the staged frame"
    );
    assert!(spare
        .pack_frame_resident(&r2_fast, &plan, &dir, &resident, true)
        .unwrap());
    resident.commit_synced();
    apply_frame(&mut ref_img, &r2_full);
    let r2_bytes = apply_wave(&mut got_img, &spare);
    assert_eq!(
        got_img, ref_img,
        "resident delta must produce identical VRAM"
    );
    assert!(
        r2_bytes <= 16 && r2_bytes * 100 < r1_bytes,
        "expected tiny steady delta on C16 GB202 fixture, got r2={r2_bytes} B vs r1={r1_bytes} B"
    );
}
