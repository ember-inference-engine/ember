//! The `stage_contract` staging tests and their shared helpers, moved out of
//! `stage_contract.rs` unchanged; the subject groups live in the submodules.
    use super::*;
    use crate::contract::ContractInput;

    fn sampling() -> Sampling {
        Sampling::default()
    }

    fn ctx<'a>(tokens: &'a [u32], pages: &'a [i32], sampling: &'a Sampling) -> StageCtx<'a> {
        StageCtx {
            slot: 0,
            generation: 1,
            seq: 3,
            tokens,
            prompt: tokens,
            positions_start: 0,
            consumed: 17,
            snapshot_consumed: 17,
            pending: -1,
            pages,
            state_slot: 1,
            execution_rows: 1,
            snapshot_slot: 2,
            prefix_slot: 1,
            concurrency: 16,
            lanes: &[],
            compact_request_rows: false,
            padded_submission_rows: false,
            cache: None,
            image: None,
            images: &[],
            feature_slot: -1,
            feature_offset: 0,
            image_token: crate::stage::IMAGE_TOKEN,
            audio: None,
            audio_feature_slot: -1,
            audio_feature_offset: 0,
            audio_token: 0,
            sampling,
            max_new_tokens: 8,
            eos_ids: &[248046],
            sample: true,
            eos_count: 1,
            grammar: None,
        }
    }

    fn input(name: &str, source: u64, indexing: u64) -> ContractInput {
        ContractInput {
            name: name.to_string(),
            source,
            indexing,
            value_offset: 0,
            padding: 0,
            tensor: None,
        }
    }

    fn buffer(name: &str, dtype: &str, capacity: u64, shape: &[u64]) -> BufferBinding {
        BufferBinding {
            name: name.to_string(),
            capacity,
            dtype: dtype.to_string(),
            shape: shape.to_vec(),
            device: Some("device-5".to_string()),
            offset: Some(0),
            arena_selector: None,
        }
    }

    fn graph(kind: u64) -> GraphContract {
        GraphContract {
            pending_token: None,
            name: "g".to_string(),
            kind,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: Vec::new(),
        }
    }

    /// A plan that carries these buffers on one allocation, so `plan_graph` can
    /// bind them. Mirrors the shapes the publisher's manifest produces.
    fn plan_with(buffers: Vec<BufferBinding>) -> LoadPlan {
        LoadPlan {
            reservations: Vec::new(),
            allocations: vec![crate::plan::Allocation {
                name: "device-5".to_string(),
                va: 0x1000_0000,
                size: 1 << 20,
                declared: 1 << 20,
                storage: String::new(),
                extents: 0,
                stored: 0,
                arena: 0,
                memory: crate::manifest::Memory::Device,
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

    /// Reassemble the bytes a planned buffer received, by the writes' own
    /// offsets. A `REQUEST_ROW` input now emits one write per lane at that
    /// lane's slot, so a test that reads only the first write sees one row.
    fn staged_bytes(planned: &Planned, name: &str) -> Vec<u8> {
        let mut out = Vec::new();
        for write in planned.writes.iter().filter(|write| write.buffer == name) {
            let at = usize::try_from(write.offset).expect("a staging offset fits usize");
            let data = write
                .data
                .as_deref()
                .expect("a staging write carries its bytes");
            if out.len() < at + data.len() {
                out.resize(at + data.len(), 0);
            }
            out[at..at + data.len()].copy_from_slice(data);
        }
        out
    }

    /// The same bytes, padded to a declared capacity so an unwritten row is
    /// observable as zeros instead of being truncated away.
    fn staged_bytes_of(planned: &Planned, name: &str, capacity: usize) -> Vec<u8> {
        let mut out = vec![0u8; capacity];
        for write in planned.writes.iter().filter(|write| write.buffer == name) {
            let at = usize::try_from(write.offset).expect("a staging offset fits usize");
            let data = write
                .data
                .as_deref()
                .expect("a staging write carries its bytes");
            out[at..at + data.len()].copy_from_slice(data);
        }
        out
    }

    fn staged_i64s(planned: &Planned, name: &str) -> Vec<i64> {
        staged_bytes(planned, name)
            .as_chunks::<8>()
            .0
            .iter()
            .map(|bytes| i64::from_le_bytes(*bytes))
            .collect()
    }

    fn staged_i32s(planned: &Planned, name: &str) -> Vec<i32> {
        staged_bytes(planned, name)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| i32::from_le_bytes(*bytes))
            .collect()
    }


#[rustfmt::skip]
mod staging;
#[rustfmt::skip]
mod audio;
#[rustfmt::skip]
mod packed;
#[rustfmt::skip]
mod vision;
mod resident_mask;
mod compiled_single;
