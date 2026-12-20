//! Zero-materialization pinned and pageable uploads for [`LocalStageWrite`]
//! batches (`CompiledGraphStage::plan_local_state`).
//!
//! Single-lane Dual-Mode rank-local state transfers (`init*`, `restore*`,
//! `snapshot*`) and single-lane / serial-fallback reply snapshots (`snapshot*`)
//! previously materialized `517 KiB` `admission_histogram` and `16 KiB`
//! `admission_grammar_mask` fills as heap `Vec<u8>`s via
//! `plan_graph_skip_resident_masks` / `ladder_at_sequence_compiled` before
//! copying them a second time into [`WaveUpload`]. Packing
//! [`LocalWritePayload::Uniform`] fills directly into the persistent pinned
//! [`RoundUploadArena`] via `put_filled` eliminates the per-launch `mmap` /
//! minor-fault / `memcpy` / `munmap` round-trip while producing bit-identical
//! device bytes and coalesced copy spans.

use anyhow::{Context, Result};
use ember_core::stage_contract::{LocalStageWrite, LocalWritePayload};

use super::{
    copies_are_contiguous, settle_pageable_prefill_with_drain, PageableUploadOwner, WaveUpload,
};
use crate::serve::Serving;

impl WaveUpload {
    /// Pack one uniform byte fill of `len` bytes directly into the locked arena
    /// without an intermediate host buffer, coalescing contiguous device spans.
    pub(super) fn put_filled(&mut self, va: u64, len: usize, byte: u8) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let arena = self
            .arena
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("wave upload arena used before its round began"))?;
        let offset = arena.put_filled(len, byte)?;
        if let Some((prev_va, prev_offset, prev_len)) = self.copies.last_mut() {
            if copies_are_contiguous(*prev_va, *prev_offset, *prev_len, va, offset) {
                *prev_len += len;
                return Ok(());
            }
        }
        self.copies.push((va, offset, len));
        Ok(())
    }

    /// Pack one [`LocalWritePayload`] directly into the locked arena without
    /// intermediate heap materialization, coalescing contiguous device spans.
    pub(super) fn put_local_payload(&mut self, va: u64, payload: &LocalWritePayload) -> Result<()> {
        match payload {
            LocalWritePayload::Bytes(data) => self.put(va, Some(data.as_slice()), data.len()),
            LocalWritePayload::Inline { bytes, len } => {
                let n = usize::from(*len).min(bytes.len());
                self.put(va, Some(&bytes[..n]), n)
            }
            LocalWritePayload::Uniform { byte, len } => self.put_filled(va, *len, *byte),
            LocalWritePayload::PrefixUniform {
                head,
                head_len,
                pad_byte,
                total_len,
            } => {
                let n = usize::from(*head_len).min(head.len()).min(*total_len);
                let head_slice = &head[..n];
                let pad = *pad_byte;
                self.put_with(va, *total_len, |dst| {
                    dst[..n].copy_from_slice(head_slice);
                    dst[n..].fill(pad);
                })
            }
        }
    }

    /// Pack a slice of [`LocalStageWrite`]s (plus optional page-table row and
    /// trailing state-word override) into the persistent pinned arena,
    /// reordering disjoint writes into ascending device-VA order for maximal
    /// copy coalescing.
    #[cfg(test)]
    pub(crate) fn pack_local_writes_indexed(
        &mut self,
        writes: &[LocalStageWrite],
        page_table: Option<(u64, &[i32], usize)>,
        extra: Option<(u64, &[u8])>,
        staging: &crate::session::StagingIndex,
    ) -> Result<bool> {
        self.pack_local_writes_with(writes, page_table, extra, |w| {
            staging.staging_va_parts(w.alloc.as_deref(), &w.buffer, w.offset, w.len(), w.addr)
        })
    }

    #[cfg(test)]
    fn pack_local_writes_with<F>(
        &mut self,
        writes: &[LocalStageWrite],
        page_table: Option<(u64, &[i32], usize)>,
        extra: Option<(u64, &[u8])>,
        mut resolve: F,
    ) -> Result<bool>
    where
        F: FnMut(&LocalStageWrite) -> Result<u64>,
    {
        if self.unsynced || (self.arena.is_none() && self.lock_failed) {
            return Ok(false);
        }
        self.pack_order.clear();
        let mut total = 0usize;
        if let Some((va, _, entries)) = page_table {
            let len = entries.saturating_mul(4);
            if len > 0 {
                total = total.saturating_add(len);
                self.pack_order.push((va, len, 0));
            }
        }
        for (idx, w) in writes.iter().enumerate() {
            let va = resolve(w)?;
            let len = w.len();
            if len == 0 {
                continue;
            }
            total = total.saturating_add(len);
            self.pack_order.push((va, len, idx + 1));
        }
        if let Some((va, bytes)) = extra {
            if !bytes.is_empty() {
                total = total.saturating_add(bytes.len());
                self.pack_order.push((va, bytes.len(), usize::MAX));
            }
        }
        if !self.begin_round(total)? {
            return Ok(false);
        }
        self.coalesce_pack_order();
        for i in 0..self.pack_order.len() {
            let (va, len, tag) = self.pack_order[i];
            if tag == 0 {
                let (_, pages, entries) = page_table.expect("tag 0 requires page_table");
                self.put_with(va, len, |dst| {
                    crate::session::fill_page_table_row_bytes(pages, entries, dst);
                })?;
            } else if tag == usize::MAX {
                let (_, bytes) = extra.expect("extra tag requires extra slice");
                self.put(va, Some(bytes), bytes.len())?;
            } else {
                let w = &writes[tag - 1];
                self.put_local_payload(va, &w.payload)?;
            }
        }
        Ok(true)
    }
}

enum PageableLocalPiece<'a> {
    PageTable,
    Bytes(&'a [u8]),
    Uniform(u8),
    PrefixUniform { head: &'a [u8], pad_byte: u8 },
    Extra,
}

fn enqueue_local_writes_pageable_with_page_table<'a, F, G>(
    writes: &'a [LocalStageWrite],
    page_table: Option<(u64, &[i32], usize)>,
    extra: Option<(u64, [u8; 4])>,
    mut resolve: F,
    mut copy: G,
) -> std::result::Result<PageableUploadOwner, (PageableUploadOwner, anyhow::Error)>
where
    F: FnMut(&LocalStageWrite) -> Result<u64>,
    G: FnMut(u64, &[u8]) -> Result<()>,
{
    let mut staged: Vec<(u64, PageableLocalPiece<'a>, usize)> =
        Vec::with_capacity(writes.len() + 2);
    let mut total = 0usize;
    if let Some((va, _, entries)) = page_table {
        let len = entries.saturating_mul(4);
        if len > 0 {
            total = total.saturating_add(len);
            staged.push((va, PageableLocalPiece::PageTable, len));
        }
    }
    for w in writes {
        let va = match resolve(w) {
            Ok(va) => va,
            Err(error) => return Err((PageableUploadOwner::empty(), error)),
        };
        let len = w.len();
        if len == 0 {
            continue;
        }
        total = total.saturating_add(len);
        let piece = match &w.payload {
            LocalWritePayload::Bytes(data) => PageableLocalPiece::Bytes(data.as_slice()),
            LocalWritePayload::Inline { bytes, len } => {
                let n = usize::from(*len).min(bytes.len());
                PageableLocalPiece::Bytes(&bytes[..n])
            }
            LocalWritePayload::Uniform { byte, .. } => PageableLocalPiece::Uniform(*byte),
            LocalWritePayload::PrefixUniform {
                head,
                head_len,
                pad_byte,
                ..
            } => {
                let n = usize::from(*head_len).min(head.len());
                PageableLocalPiece::PrefixUniform {
                    head: &head[..n],
                    pad_byte: *pad_byte,
                }
            }
        };
        staged.push((va, piece, len));
    }
    if let Some((va, bytes)) = extra {
        total = total.saturating_add(bytes.len());
        staged.push((va, PageableLocalPiece::Extra, bytes.len()));
    }
    if staged.is_empty() {
        return Ok(PageableUploadOwner::empty());
    }
    let mut bytes = Vec::with_capacity(total);
    let mut copies: Vec<(u64, usize, usize)> = Vec::with_capacity(staged.len());
    for (va, piece, len) in staged {
        let offset = bytes.len();
        match piece {
            PageableLocalPiece::PageTable => {
                let (_, pages, entries) = page_table.expect("PageTable piece requires page_table");
                bytes.resize(offset + len, 0);
                crate::session::fill_page_table_row_bytes(
                    pages,
                    entries,
                    &mut bytes[offset..offset + len],
                );
            }
            PageableLocalPiece::Bytes(slice) => bytes.extend_from_slice(slice),
            PageableLocalPiece::Uniform(byte) => bytes.resize(offset + len, byte),
            PageableLocalPiece::PrefixUniform { head, pad_byte } => {
                let n = head.len().min(len);
                bytes.extend_from_slice(&head[..n]);
                bytes.resize(offset + len, pad_byte);
            }
            PageableLocalPiece::Extra => {
                let (_, extra_bytes) = extra.expect("Extra piece requires extra");
                bytes.extend_from_slice(&extra_bytes);
            }
        }
        if let Some((prev_va, prev_off, prev_len)) = copies.last_mut() {
            if copies_are_contiguous(*prev_va, *prev_off, *prev_len, va, offset) {
                *prev_len += len;
                continue;
            }
        }
        copies.push((va, offset, len));
    }
    let owner = PageableUploadOwner {
        bytes: Some(bytes),
        enqueued: true,
    };
    let copy_err = {
        let backing = owner.bytes.as_deref().expect("owner holds packed bytes");
        let mut failed = None;
        for &(va, offset, len) in &copies {
            if let Err(error) = copy(va, &backing[offset..offset + len]) {
                failed = Some(error);
                break;
            }
        }
        failed
    };
    match copy_err {
        None => Ok(owner),
        Some(error) => Err((owner, error)),
    }
}

impl Serving {
    /// Enqueue [`LocalStageWrite`]s plus an optional fused `page_tables[slot]`
    /// row directly through the persistent pinned [`WaveUpload`] arena
    /// (falling back to a single-buffer `#563`-safe [`PageableUploadOwner`]
    /// when pinned locking is unavailable).
    pub(crate) fn enqueue_local_stage_writes_opt_page_table(
        &mut self,
        writes: &[LocalStageWrite],
        page_table: Option<(usize, &[i32])>,
        extra: Option<(u64, [u8; 4])>,
        label: &'static str,
    ) -> std::result::Result<PageableUploadOwner, (PageableUploadOwner, anyhow::Error)> {
        let pt_target = match page_table {
            Some((slot, pages)) => {
                match crate::session::page_table_row_target(&self.s, slot, pages) {
                    Ok(target) => target.map(|(va, entries)| (va, pages, entries)),
                    Err(error) => return Err((PageableUploadOwner::empty(), error)),
                }
            }
            None => None,
        };
        let extra_slice = extra.as_ref().map(|(va, bytes)| (*va, bytes.as_slice()));
        let mut adm_shadow = self.wave_resident.begin_admission_burst();
        let mut local_shadow = self.wave_resident.begin_local_state_burst();
        let packed = match self.prefill_upload.pack_local_writes_indexed_admission(
            writes,
            pt_target,
            extra_slice,
            &self.s.staging,
            &self.wave_resident,
            &mut adm_shadow,
            &mut local_shadow,
        ) {
            Ok(packed) => packed,
            Err(error) => {
                self.wave_resident.invalidate();
                return Err((PageableUploadOwner::empty(), error));
            }
        };
        if !packed {
            self.wave_resident.invalidate();
            return enqueue_local_writes_pageable_with_page_table(
                writes,
                pt_target,
                extra,
                |w| {
                    self.s.staging.staging_va_parts(
                        w.alloc.as_deref(),
                        &w.buffer,
                        w.offset,
                        w.len(),
                        w.addr,
                    )
                },
                |va, data| {
                    self.s
                        .cuda
                        .copy_htod_async(self.stream, va, data)
                        .with_context(|| format!("{label} at {va:#x}"))
                },
            );
        }
        if let Err(error) = self
            .prefill_upload
            .enqueue_copies_on(&self.s.cuda, self.stream, label)
        {
            self.wave_resident.invalidate();
            return Err((PageableUploadOwner::empty(), error));
        }
        self.wave_resident
            .invalidate_spans(&self.prefill_upload.copies);
        self.wave_resident.set_pending_admission(adm_shadow);
        self.wave_resident.set_pending_local_state(local_shadow);
        Ok(PageableUploadOwner::empty())
    }

    /// Enqueue [`LocalStageWrite`]s plus an optional fused page-table row and
    /// state override through the persistent pinned [`WaveUpload`] arena,
    /// mirroring [`Serving::enqueue_prefill_frame_with_page_table`] (including
    /// `#563` stop-aware drain on pageable fallback).
    pub(crate) fn enqueue_local_stage_writes_with_page_table(
        &mut self,
        writes: &[LocalStageWrite],
        page_table: Option<(usize, &[i32])>,
        extra: Option<(u64, [u8; 4])>,
        label: &'static str,
    ) -> Result<()> {
        let pt_target = match page_table {
            Some((slot, pages)) => crate::session::page_table_row_target(&self.s, slot, pages)?
                .map(|(va, entries)| (va, pages, entries)),
            None => None,
        };
        let extra_slice = extra.as_ref().map(|(va, bytes)| (*va, bytes.as_slice()));
        let mut adm_shadow = self.wave_resident.begin_admission_burst();
        let mut local_shadow = self.wave_resident.begin_local_state_burst();
        let packed = match self.prefill_upload.pack_local_writes_indexed_admission(
            writes,
            pt_target,
            extra_slice,
            &self.s.staging,
            &self.wave_resident,
            &mut adm_shadow,
            &mut local_shadow,
        ) {
            Ok(packed) => packed,
            Err(error) => {
                self.wave_resident.invalidate();
                return Err(error);
            }
        };
        if !packed {
            self.wave_resident.invalidate();
            let staged = enqueue_local_writes_pageable_with_page_table(
                writes,
                pt_target,
                extra,
                |w| {
                    self.s.staging.staging_va_parts(
                        w.alloc.as_deref(),
                        &w.buffer,
                        w.offset,
                        w.len(),
                        w.addr,
                    )
                },
                |va, data| {
                    self.s
                        .cuda
                        .copy_htod_async(self.stream, va, data)
                        .with_context(|| format!("{label} at {va:#x}"))
                },
            );
            let mut synced_stream = false;
            let settled = settle_pageable_prefill_with_drain(
                staged,
                || {
                    if super::super::super::shutdown::requested() {
                        anyhow::bail!(
                            "{label}: shutdown requested while pageable staging in flight"
                        );
                    }
                    self.sync_stream_watched(
                        label,
                        super::super::super::stall::RoundShape::prefill(None),
                    )
                },
                || {
                    synced_stream = true;
                },
            );
            if synced_stream {
                self.prefill_upload.synced();
            }
            settled?;
            return Ok(());
        }
        if let Err(error) = self
            .prefill_upload
            .enqueue_copies_on(&self.s.cuda, self.stream, label)
        {
            self.wave_resident.invalidate();
            return Err(error);
        }
        self.wave_resident
            .invalidate_spans(&self.prefill_upload.copies);
        self.wave_resident.set_pending_admission(adm_shadow);
        self.wave_resident.set_pending_local_state(local_shadow);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use ember_core::frame::{Frame, FrameWrite};
    use ember_core::plan::{Allocation, BufferBinding, LoadPlan};
    use ember_core::stage_contract::{
        indexing, CompiledGraphStage, LocalStageWrite, LocalWritePayload, SlotMask, StageCtx,
    };
    use ember_core::{ContractInput, GraphContract};

    use super::*;
    use crate::session::{RoundUploadArena, StagingIndex};

    fn arena_available() -> bool {
        RoundUploadArena::new(64).is_ok()
    }

    fn apply(image: &mut BTreeMap<u64, u8>, va: u64, bytes: &[u8]) {
        for (i, &b) in bytes.iter().enumerate() {
            image.insert(va + i as u64, b);
        }
    }

    fn materialize_local_writes(writes: &[LocalStageWrite]) -> Vec<FrameWrite> {
        writes
            .iter()
            .map(|w| FrameWrite {
                launch: 0,
                stream: None,
                synchronous: false,
                buffer: w.buffer.to_string(),
                offset: w.offset,
                len: w.len(),
                data: match &w.payload {
                    LocalWritePayload::Uniform { byte: 0x00, .. } => None,
                    other => Some(other.to_bytes()),
                },
                alloc: w.alloc.as_deref().map(str::to_owned),
                addr: w.addr,
            })
            .collect()
    }

    fn dsv41_local_init_fixture() -> (
        GraphContract,
        LoadPlan,
        StagingIndex,
        ember_core::CacheContract,
    ) {
        let vocab = 129_280u64;
        let mask_words = 4_040u64;
        let concurrency = 32u64;
        let hist_bytes = vocab * 4;
        let mask_bytes = mask_words * 4;
        let mut buffers = Vec::new();
        let mut off = 0u64;
        let mut push_buf = |name: &str, dtype: &str, shape: Vec<u64>, cap: u64| {
            buffers.push(BufferBinding {
                name: name.to_string(),
                dtype: dtype.to_string(),
                shape,
                capacity: cap,
                device: Some("state".to_string()),
                offset: Some(off),
                arena_selector: None,
            });
            off += (cap + 63) & !63;
        };
        push_buf("admission_histogram", "int32", vec![1, vocab], hist_bytes);
        push_buf(
            "admission_grammar_mask",
            "int32",
            vec![concurrency, mask_words],
            mask_bytes * concurrency,
        );
        push_buf(
            "admission_grammar_enabled",
            "int32",
            vec![concurrency],
            concurrency * 4,
        );
        push_buf("admission_parameters", "float32", vec![1, 6], 24);
        push_buf(
            "state_source_slots",
            "int64",
            vec![concurrency],
            concurrency * 8,
        );
        push_buf(
            "state_destination_slots",
            "int64",
            vec![concurrency],
            concurrency * 8,
        );
        push_buf(
            "state_operation",
            "int32",
            vec![concurrency],
            concurrency * 4,
        );
        push_buf(
            "state_expected_consumed",
            "int64",
            vec![concurrency],
            concurrency * 8,
        );
        push_buf("request_slots", "int64", vec![concurrency], concurrency * 8);
        push_buf(
            "request_generations",
            "int64",
            vec![concurrency],
            concurrency * 8,
        );
        push_buf("live_rows", "int32", vec![1], 4);
        push_buf(
            "copy_token_ids",
            "int32",
            vec![concurrency, 8],
            concurrency * 32,
        );
        push_buf(
            "copy_token_count",
            "int32",
            vec![concurrency],
            concurrency * 4,
        );
        push_buf(
            "copy_generation",
            "int64",
            vec![concurrency],
            concurrency * 8,
        );
        push_buf(
            "page_tables",
            "int32",
            vec![concurrency, 128],
            concurrency * 512,
        );
        push_buf("submission_sequence", "int64", vec![1], 8);
        push_buf("frame_index", "int32", vec![1], 4);
        push_buf(
            "completion_records",
            "int64",
            vec![2, concurrency, 8],
            2 * concurrency * 64,
        );

        let scheduler_buffers = buffers.len();
        let plan = LoadPlan {
            reservations: Vec::new(),
            allocations: vec![Allocation {
                name: "state".to_string(),
                va: 0x3000_0000,
                size: off,
                declared: off,
                storage: "state".to_string(),
                extents: 1,
                stored: 0,
                arena: 0,
                memory: ember_core::manifest::Memory::Device,
            }],
            model_bytes: 0,
            stored_bytes: 0,
            modules: 0,
            kernels: 0,
            graphs: 0,
            concurrency,
            state_pool_bytes: 0,
            scheduler_buffers,
            buffers,
            violations: Vec::new(),
            notes: Vec::new(),
        };
        let input = |name: &str, source: u64, idx: u64, padding: i64| ContractInput {
            name: name.to_string(),
            source,
            indexing: idx,
            value_offset: 0,
            padding,
            tensor: None,
        };
        let contract = GraphContract {
            name: "init1".to_string(),
            kind: crate::contract_stage::kind::INIT,
            pending_token: None,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: vec![
                input("admission_histogram", 28, indexing::ACTIVE_ROW, 0),
                input("admission_grammar_mask", 29, indexing::REQUEST_ROW, -1),
                input("admission_grammar_enabled", 30, indexing::SUBMISSION_ROW, 0),
                input("admission_parameters", 23, indexing::ACTIVE_ROW, 0),
                input("state_source_slots", 1, indexing::SUBMISSION_ROW, -1),
                input("state_destination_slots", 2, indexing::SUBMISSION_ROW, -1),
                input("state_operation", 3, indexing::SUBMISSION_ROW, 0),
                input("state_expected_consumed", 4, indexing::SUBMISSION_ROW, 0),
                input("request_slots", 6, indexing::SUBMISSION_ROW, -1),
                input("request_generations", 8, indexing::SUBMISSION_ROW, 0),
                input("live_rows", 16, indexing::SCALAR, 0),
                input("copy_token_ids", 33, indexing::REQUEST_ROW, 0),
                input("copy_token_count", 34, indexing::REQUEST_ROW, 0),
                input("copy_generation", 36, indexing::REQUEST_ROW, 0),
                input("submission_sequence", 14, indexing::SCALAR, 0),
                input("frame_index", 15, indexing::SCALAR, 0),
            ],
        };
        let raw = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/gb202-manifest.bin"
        ))
        .expect("read fixtures/gb202-manifest.bin");
        let dir = ember_core::Manifest::parse(&raw)
            .expect("parse gb202 manifest")
            .directory()
            .expect("gb202 directory");
        let staging = StagingIndex::new(&plan, &dir);
        let cache = crate::contract_stage::terminal_39dbfb93_contract().cache;
        (contract, plan, staging, cache)
    }

    #[test]
    fn pack_local_writes_matches_pack_writes_bit_exact_with_uniform_fills_page_table_and_extra() {
        if !arena_available() {
            return;
        }
        let (contract, plan, staging, cache) = dsv41_local_init_fixture();
        let compiled = CompiledGraphStage::compile(&contract, &plan, Some(&cache));
        let sampling = ember_core::stage::Sampling::default();
        let pages = [10i32, 11, 12, 13, 14, 15];
        let ctx = StageCtx {
            slot: 3,
            generation: 7,
            seq: 41,
            tokens: &[],
            prompt: &[],
            positions_start: 0,
            consumed: 0,
            snapshot_consumed: 0,
            pending: -1,
            pages: &pages,
            state_slot: 3,
            execution_rows: 1,
            snapshot_slot: 3,
            prefix_slot: -1,
            concurrency: plan.concurrency,
            lanes: &[],
            compact_request_rows: false,
            padded_submission_rows: false,
            cache: Some(&cache),
            image: None,
            images: &[],
            feature_slot: -1,
            feature_offset: 0,
            image_token: ember_core::stage::IMAGE_TOKEN,
            audio: None,
            audio_feature_slot: -1,
            audio_feature_offset: 0,
            audio_token: 0,
            sampling: &sampling,
            max_new_tokens: 64,
            eos_ids: &[1],
            eos_count: 1,
            sample: false,
            grammar: None,
        };

        let local = compiled.plan_local_state(&contract, &plan, &ctx);
        assert!(local.writes.iter().any(|w| matches!(
            w.payload,
            LocalWritePayload::Uniform {
                byte: 0x00,
                len: 517_120
            }
        )));
        assert!(local.writes.iter().any(|w| matches!(
            w.payload,
            LocalWritePayload::Uniform {
                byte: 0xFF,
                len: 16_160
            }
        )));

        let planned =
            compiled.plan_graph_skip_resident_masks(&contract, &plan, &ctx, 0, SlotMask::EMPTY);
        let frame = Frame {
            writes: planned.writes,
            ..Frame::default()
        };
        let pt_va = plan
            .buffers
            .iter()
            .find(|b| b.name == "page_tables")
            .and_then(|b| b.offset)
            .expect("page_tables offset")
            + plan.allocations[0].va;
        let pt = Some((pt_va, pages.as_slice(), pages.len()));
        let extra = Some((plan.allocations[0].va + 0x40, [0x11, 0x22, 0x33, 0x44]));
        let extra_slice = extra.as_ref().map(|(va, b)| (*va, b.as_slice()));

        let mut upload_local = WaveUpload::default();
        assert!(upload_local
            .pack_local_writes_indexed(&local.writes, pt, extra_slice, &staging)
            .expect("pack_local_writes_indexed"));

        let mut upload_frame = WaveUpload::default();
        assert!(upload_frame
            .pack_launch_with_page_table_indexed(&frame, 0, pt, extra_slice, &staging)
            .expect("pack_launch_with_page_table_indexed"));

        assert_eq!(
            upload_local.copies.len(),
            upload_frame.copies.len(),
            "coalesced copy descriptor count must match"
        );
        let mut img_local = BTreeMap::new();
        let arena_local = upload_local.arena.as_ref().expect("local arena");
        for &(va, off, len) in &upload_local.copies {
            apply(&mut img_local, va, arena_local.get(off, len));
        }
        let mut img_frame = BTreeMap::new();
        let arena_frame = upload_frame.arena.as_ref().expect("frame arena");
        for &(va, off, len) in &upload_frame.copies {
            apply(&mut img_frame, va, arena_frame.get(off, len));
        }
        assert_eq!(
            img_local, img_frame,
            "device memory image must be bit-exact"
        );
    }

    #[test]
    fn pageable_local_writes_matches_pageable_frame_writes_and_handles_mid_copy_error_under_563() {
        let writes = vec![
            LocalStageWrite {
                buffer: std::sync::Arc::from("a"),
                offset: 0,
                alloc: Some(std::sync::Arc::from("state")),
                addr: 0x1000,
                payload: LocalWritePayload::inline(&[1, 2, 3, 4]),
            },
            LocalStageWrite {
                buffer: std::sync::Arc::from("b"),
                offset: 4,
                alloc: Some(std::sync::Arc::from("state")),
                addr: 0x1004,
                payload: LocalWritePayload::Uniform {
                    byte: 0xFF,
                    len: 12,
                },
            },
            LocalStageWrite {
                buffer: std::sync::Arc::from("c"),
                offset: 32,
                alloc: Some(std::sync::Arc::from("state")),
                addr: 0x1020,
                payload: LocalWritePayload::PrefixUniform {
                    head: [0x55, 0x66, 0x77, 0x88, 0, 0, 0, 0],
                    head_len: 4,
                    pad_byte: 0x00,
                    total_len: 20,
                },
            },
        ];
        let frame_writes = materialize_local_writes(&writes);
        let pages = [7i32, 8, 9];
        let pt = Some((0x2000u64, pages.as_slice(), pages.len()));
        let extra = Some((0x1034u64, [0xAA, 0xBB, 0xCC, 0xDD]));

        let mut local_copies: Vec<(u64, Vec<u8>)> = Vec::new();
        let mut owner_local = enqueue_local_writes_pageable_with_page_table(
            &writes,
            pt,
            extra,
            |w| Ok(w.addr),
            |va, data| {
                local_copies.push((va, data.to_vec()));
                Ok(())
            },
        )
        .expect("pageable local writes");
        assert!(owner_local.is_enqueued());
        owner_local.mark_drained();

        let mut frame_copies: Vec<(u64, Vec<u8>)> = Vec::new();
        let mut owner_frame = super::super::enqueue_prefill_pageable_with_page_table(
            frame_writes.iter(),
            pt,
            extra,
            |w| Ok(w.addr),
            |va, data| {
                frame_copies.push((va, data.to_vec()));
                Ok(())
            },
        )
        .expect("pageable frame writes");
        owner_frame.mark_drained();

        assert_eq!(local_copies, frame_copies);

        // Mid-copy error returns an armed `#563` owner that can be cleanly drained.
        let mut seen = 0usize;
        let err = enqueue_local_writes_pageable_with_page_table(
            &writes,
            pt,
            extra,
            |w| Ok(w.addr),
            |_va, _data| {
                seen += 1;
                if seen == 2 {
                    anyhow::bail!("injected copy failure");
                }
                Ok(())
            },
        )
        .expect_err("mid-copy failure must return armed owner");
        let (mut armed_owner, error) = err;
        assert!(error.to_string().contains("injected copy failure"));
        assert!(armed_owner.is_enqueued());
        armed_owner.mark_drained();
    }

    #[test]
    #[ignore = "microbenchmark: run via --release -- --ignored --nocapture"]
    fn bench_dsv41_single_lane_local_state_stage_and_upload() {
        assert!(arena_available(), "CPU RoundUploadArena must be available");
        let (contract, plan, staging, cache) = dsv41_local_init_fixture();
        let compiled = CompiledGraphStage::compile(&contract, &plan, Some(&cache));
        let sampling = ember_core::stage::Sampling::default();
        let pages: Vec<i32> = (0..32).collect();
        let iters = 400usize;

        let mut upload_local = WaveUpload::default();
        let mut upload_frame = WaveUpload::default();
        let mut digest_local = 0xcbf2_9ce4_8422_2325u64;
        let mut digest_frame = 0xcbf2_9ce4_8422_2325u64;

        let mix = |h: &mut u64, va: u64, bytes: &[u8]| {
            *h = (*h ^ va).wrapping_mul(0x1000_0000_01b3);
            *h = (*h ^ bytes.len() as u64).wrapping_mul(0x1000_0000_01b3);
            if bytes.len() >= 16 {
                let mid = bytes.len() / 2;
                for &b in bytes[..8]
                    .iter()
                    .chain(&bytes[mid..mid + 8])
                    .chain(&bytes[bytes.len() - 8..])
                {
                    *h = (*h ^ u64::from(b)).wrapping_mul(0x1000_0000_01b3);
                }
            } else {
                for &b in bytes {
                    *h = (*h ^ u64::from(b)).wrapping_mul(0x1000_0000_01b3);
                }
            }
        };

        let make_ctx = |seq: i64| StageCtx {
            slot: seq % 32,
            generation: seq,
            seq,
            tokens: &[],
            prompt: &[],
            positions_start: 0,
            consumed: 0,
            snapshot_consumed: 0,
            pending: -1,
            pages: &pages,
            state_slot: seq % 32,
            execution_rows: 1,
            snapshot_slot: seq % 32,
            prefix_slot: -1,
            concurrency: plan.concurrency,
            lanes: &[],
            compact_request_rows: false,
            padded_submission_rows: false,
            cache: Some(&cache),
            image: None,
            images: &[],
            feature_slot: -1,
            feature_offset: 0,
            image_token: ember_core::stage::IMAGE_TOKEN,
            audio: None,
            audio_feature_slot: -1,
            audio_feature_offset: 0,
            audio_token: 0,
            sampling: &sampling,
            max_new_tokens: 64,
            eos_ids: &[1],
            eos_count: 1,
            sample: false,
            grammar: None,
        };

        let t0 = std::time::Instant::now();
        for i in 1..=iters {
            let ctx = make_ctx(i as i64);
            let planned =
                compiled.plan_graph_skip_resident_masks(&contract, &plan, &ctx, 0, SlotMask::EMPTY);
            let refs: Vec<&FrameWrite> = planned.writes.iter().collect();
            assert!(upload_frame
                .pack_writes_indexed(&refs, None, &staging)
                .expect("pack_writes_indexed"));
            let arena = upload_frame.arena.as_ref().expect("arena");
            for &(va, off, len) in &upload_frame.copies {
                mix(&mut digest_frame, va, arena.get(off, len));
            }
            upload_frame.synced();
        }
        let base_us = t0.elapsed().as_micros();

        let t1 = std::time::Instant::now();
        for i in 1..=iters {
            let ctx = make_ctx(i as i64);
            let local = compiled.plan_local_state(&contract, &plan, &ctx);
            assert!(upload_local
                .pack_local_writes_indexed(&local.writes, None, None, &staging)
                .expect("pack_local_writes_indexed"));
            let arena = upload_local.arena.as_ref().expect("arena");
            for &(va, off, len) in &upload_local.copies {
                mix(&mut digest_local, va, arena.get(off, len));
            }
            upload_local.synced();
        }
        let fast_us = t1.elapsed().as_micros();

        assert_eq!(digest_local, digest_frame, "digest mismatch");
        println!(
            "BENCH dsv41_single_lane_local_state base_us={base_us} fast_us={fast_us} digest={digest_local:016x}"
        );
    }

    #[test]
    fn copy_coalescing_rejects_wrapping_ranges() {
        assert!(copies_are_contiguous(0x1000, 0x20, 4, 0x1004, 0x24));
        assert!(!copies_are_contiguous(u64::MAX - 3, 0, 4, u64::MAX, 4));
        assert!(!copies_are_contiguous(
            0x1000,
            usize::MAX - 3,
            4,
            0x1004,
            usize::MAX
        ));
        assert!(!copies_are_contiguous(u64::MAX, 0, 4, 0, 4));
    }
}
