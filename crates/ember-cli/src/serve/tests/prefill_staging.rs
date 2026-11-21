//! The dense prefill ladder's staging seam over the real gb202 contract rows.
//!
//! The seam copies every write of a rung from one locked arena into a batch of
//! asynchronous HtoD calls and joins the stream once. These tests pin the copy
//! count, the bytes and the order on the package's own contracts; no GPU is
//! needed because the arena has a CPU stub and the copy closure records.
use super::*;
use ember_core::{LoadPlan, Metadata};

const GB202: &[u8] = include_bytes!("../../../../../fixtures/gb202-manifest.bin");

/// The measured gb202 contracts and load plan, with `frontend` defaults.
fn gb202() -> (
    crate::contract_stage::PackageContracts,
    LoadPlan,
    ember_core::Directory,
) {
    let meta = Metadata::parse(GB202, u64::MAX).expect("gb202 manifest");
    let model = meta.model_contract().expect("model contract");
    let dir = meta.directory().expect("directory");
    let plan = LoadPlan::build(&dir).expect("load plan");
    let pkg = crate::contract_stage::PackageContracts {
        path: std::path::PathBuf::from("gb202"),
        model,
        frontend: Default::default(),
        max_sequence_tokens: 0,
        serving_page_tokens: 0,
        serving_concurrency: 0,
        serving_model_id: String::new(),
        serving_snapshots: 0,
        prefill_chunk_size: 0,
    };
    (pkg, plan, dir)
}

/// Build the real package's prefill ladder for `windows` over `ids`.
fn ladder(
    pkg: &crate::contract_stage::PackageContracts,
    plan: &LoadPlan,
    ids: &[u32],
    windows: &[Option<(usize, usize)>],
) -> (ember_core::Frame, Vec<crate::contract_stage::Report>) {
    let names = vec!["prefill4096".to_string(); windows.len()];
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    crate::contract_stage::ladder(
        pkg,
        plan,
        &refs,
        ids,
        None,
        8,
        &ember_core::stage::Sampling::default(),
        &[],
        windows,
        crate::contract_stage::Placement::default(),
    )
    .expect("the real gb202 prefill ladder stages")
}

/// One rung's expected copies: every write, resolved, in block order.
fn expected(
    frame: &ember_core::Frame,
    plan: &LoadPlan,
    dir: &ember_core::Directory,
    k: usize,
) -> Vec<(u64, Vec<u8>)> {
    frame
        .block(k)
        .into_iter()
        .map(|w| {
            (
                staging_va(w, plan, dir).expect("a frame write resolves"),
                w.data.clone().unwrap_or_else(|| vec![0u8; w.len]),
            )
        })
        .collect()
}

/// A 4,096-token prefill rung on the in-tree gb202 manifest is 17 HtoD
/// writes and 179,436 B. The staging seam copies each write once, in block
/// order, with the frame's own bytes (or its zero fill), and joins once.
#[test]
fn a_prefill_rung_copies_every_real_write_once() {
    let (pkg, plan, dir) = gb202();
    let ids: Vec<u32> = (0..4096).collect();
    let (frame, reports) = ladder(&pkg, &plan, &ids, &[Some((0, 4096))]);
    assert_eq!(reports.len(), 1);
    let want = expected(&frame, &plan, &dir, 0);
    assert_eq!(want.len(), 17, "the measured gb202 rung has 17 HtoD writes");
    let bytes: u64 = want.iter().map(|(_, data)| data.len() as u64).sum();
    assert_eq!(bytes, 179_436, "the measured gb202 rung stages 179,436 B");

    let mut stage = staging::PrefillStage::default();
    let mut copies = Vec::new();
    let mut syncs = 0u32;
    let counts = staging::stage_prefill_block(
        &mut stage,
        &frame.block(0),
        |w| staging_va(w, &plan, &dir),
        |va, data, _label| {
            copies.push((va, data.to_vec()));
            Ok(())
        },
        || {
            syncs += 1;
            Ok(())
        },
    )
    .expect("the rung stages");

    assert_eq!(counts.calls(), 17);
    assert_eq!(counts.bytes(), 179_436);
    assert_eq!(
        copies, want,
        "every write is copied, in order, byte for byte"
    );
    assert_eq!(syncs, 1, "one join per rung");
}

/// A second rung copies its whole block again, including the 11 writes whose
/// address and bytes are identical to the previous rung's. A prefill contract
/// declares no graph outputs, so "the bytes are the same" cannot stand in for
/// "the device buffer still holds them".
#[test]
fn a_second_rung_restages_a_byte_identical_control_write() {
    let (pkg, plan, dir) = gb202();
    let ids: Vec<u32> = (0..8192).collect();
    let (frame, reports) = ladder(&pkg, &plan, &ids, &[Some((0, 4096)), Some((4096, 8192))]);
    assert_eq!(reports.len(), 2);

    let mut stage = staging::PrefillStage::default();
    let mut per_rung = Vec::new();
    let mut declared = Vec::new();
    for k in 0..2 {
        let block = frame.block(k);
        declared.push(block.len());
        let mut copies = Vec::new();
        let counts = staging::stage_prefill_block(
            &mut stage,
            &block,
            |w| staging_va(w, &plan, &dir),
            |va, data, _label| {
                copies.push((va, data.to_vec()));
                Ok(())
            },
            || Ok(()),
        )
        .expect("the rung stages");
        assert_eq!(
            usize::try_from(counts.calls()).expect("a copy count"),
            block.len(),
            "rung {k} copied every write it declared"
        );
        per_rung.push(copies);
    }

    let repeated = per_rung[1]
        .iter()
        .filter(|copy| per_rung[0].contains(copy))
        .count();
    assert!(
        repeated > 0,
        "the fixture must re-stage a byte-identical control write"
    );
    assert_eq!(
        per_rung[1].len(),
        declared[1],
        "a repeated write is copied again, not skipped"
    );
}

/// A length-only capture stages `len` zero bytes, from one buffer that no copy
/// path grows while the batch is in flight. Both the locked arena and the
/// pageable fallback produce the same bytes.
#[test]
fn a_length_only_write_is_zero_filled_on_both_paths() {
    fn length_only(len: usize, addr: u64) -> ember_core::frame::FrameWrite {
        ember_core::frame::FrameWrite {
            launch: 0,
            buffer: "length_only".to_string(),
            offset: 0,
            alloc: None,
            data: None,
            len,
            addr,
            synchronous: false,
            stream: None,
        }
    }

    let writes = [length_only(16, 0x1000), length_only(4, 0x2000)];
    for mut stage in [
        staging::PrefillStage::default(),
        staging::PrefillStage::pageable(),
    ] {
        let block: Vec<&ember_core::frame::FrameWrite> = writes.iter().collect();
        let mut copies = Vec::new();
        let counts = staging::stage_prefill_block(
            &mut stage,
            &block,
            |w| Ok(w.addr),
            |va, data, _label| {
                copies.push((va, data.to_vec()));
                Ok(())
            },
            || Ok(()),
        )
        .expect("a length-only block stages");
        assert_eq!(
            copies,
            vec![(0x1000, vec![0u8; 16]), (0x2000, vec![0u8; 4])]
        );
        assert_eq!(counts.calls(), 2);
        assert_eq!(counts.bytes(), 20);
    }
}
