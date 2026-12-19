//! Speculative batch staging. Moved out of `contract_stage.rs` unchanged.
use super::*;
use ember_core::{LoadPlan, Metadata};

/// Reassemble the bytes a planned buffer received, by the writes' own
/// offsets. A `REQUEST_ROW` input emits one write per lane at that lane's
/// slot, so finding only the first write would read one row.
pub(super) fn staged_buffer(frame: &ember_core::Frame, plan: &LoadPlan, name: &str) -> Vec<u8> {
    let buffer = plan
        .buffers
        .iter()
        .find(|buffer| buffer.name == name)
        .unwrap_or_else(|| panic!("{name} is declared"));
    let base = usize::try_from(buffer.offset.unwrap_or(0)).expect("a buffer offset");
    let mut out = vec![0u8; usize::try_from(buffer.capacity).expect("a buffer capacity")];
    for write in frame.writes.iter().filter(|write| write.buffer == name) {
        let at = usize::try_from(write.offset).expect("a staging offset") - base;
        let data = write
            .data
            .as_deref()
            .expect("a staging write carries its bytes");
        out[at..at + data.len()].copy_from_slice(data);
    }
    out
}

pub(super) fn staged_i32s_in(
    frame: &ember_core::Frame,
    plan: &LoadPlan,
    name: &str,
) -> Vec<i32> {
    staged_buffer(frame, plan, name)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| i32::from_le_bytes(*chunk))
        .collect()
}

pub(super) fn staged_i64s_in(
    frame: &ember_core::Frame,
    plan: &LoadPlan,
    name: &str,
) -> Vec<i64> {
    staged_buffer(frame, plan, name)
        .as_chunks::<8>()
        .0
        .iter()
        .map(|chunk| i64::from_le_bytes(*chunk))
        .collect()
}

/// The measured gb202 contracts and load plan, with `frontend` defaults.
pub(super) fn gb202() -> (PackageContracts, LoadPlan) {
    let raw: &'static [u8] = include_bytes!("../../../../fixtures/gb202-manifest.bin");
    let meta = Metadata::parse(raw, u64::MAX).expect("gb202 manifest");
    let model = meta.model_contract().expect("model contract");
    let dir = meta.directory().expect("directory");
    let plan = LoadPlan::build(&dir).expect("load plan");
    let pkg = PackageContracts {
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
    (pkg, plan)
}

#[rustfmt::skip]
mod decode_staging;
#[rustfmt::skip]
mod wave_staging;
