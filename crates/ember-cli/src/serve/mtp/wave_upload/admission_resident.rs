//! Stream-ordered device-resident uniform shadow for read-only admission
//! staging buffers (`admission_histogram` 517 KiB/lane and
//! `admission_grammar_mask` 16 KiB/lane).
//!
//! `init*` and `restore*` graphs read `admission_histogram` (`ValueSource 28`)
//! and `admission_grammar_mask` (`ValueSource 29`) strictly read-only on device;
//! forward, decode, speculative, snapshot, and vision graphs never mutate them.
//! On neutral-penalty unconstrained turns (`repeat_penalty == 1.0`,
//! `presence_penalty == 0.0`, `frequency_penalty == 0.0`, no active grammar),
//! caching confirmed `0x00` / `0xFF` device spans across single-lane and
//! multi-lane (`LocalStateBurstArena`, `narrow_pipeline`, `WaveUpload`)
//! admission bursts elides >99% of admission PCIe H2D DMA bytes while staying
//! fail-closed on non-neutral penalties, active grammar masks, overlapping
//! writes, pageable fallbacks, and enqueue/sync errors.

use std::collections::BTreeMap;

use anyhow::Result;
use ember_core::frame::{Frame, FrameWrite};
use ember_core::stage_contract::{LocalStageWrite, LocalWritePayload};

use super::local_resident::{LocalStateBurstShadow, PageTableUploadSlice};
use super::{is_all_byte, WaveResident, WaveUpload};

/// Strict fail-closed whitelist of pure host-written, GPU read-only admission
/// staging buffers eligible for uniform-row device-resident elision.
#[inline]
pub(crate) fn is_admission_resident_eligible(buffer: &str) -> bool {
    matches!(buffer, "admission_histogram" | "admission_grammar_mask")
}

/// Device-resident uniform shadow for read-only admission buffers (`0x00` for
/// neutral `admission_histogram`, `0xFF` for unconstrained
/// `admission_grammar_mask`).
///
/// Embedded directly inside [`WaveResident`] so every full `invalidate()` and
/// every span-exact `invalidate_spans(copies)` automatically keeps admission
/// residency coherent with zero separate invalidation call sites.
#[derive(Debug, Default)]
pub(super) struct AdmissionResident {
    /// Spans confirmed written to device memory by a completed stream sync:
    /// `device_va -> (byte_len, uniform_byte)`.
    committed: BTreeMap<u64, (usize, u8)>,
    /// Provisional post-launch spans staged on `self.stream` by a single-lane
    /// `enqueue_local_stage_writes` / `enqueue_prefill_*` call, promoted into
    /// `committed` only when [`Self::commit_synced`] observes a clean sync.
    pending: Option<BTreeMap<u64, (usize, u8)>>,
}

impl AdmissionResident {
    #[inline]
    pub(super) fn clear(&mut self) {
        self.committed.clear();
        self.pending = None;
    }

    /// Evict every committed span overlapping any `(va, _, len)` copy range and
    /// drop any uncommitted `pending` shadow (caller sets a fresh `pending`
    /// after its own `invalidate_spans` when desired).
    pub(super) fn invalidate_spans(&mut self, spans: &[(u64, usize, usize)]) {
        self.pending = None;
        if self.committed.is_empty() {
            return;
        }
        for &(va, _, len) in spans {
            if len == 0 {
                continue;
            }
            let Some(end) = va.checked_add(len as u64) else {
                self.committed.clear();
                return;
            };
            evict_overlapping_uniform(&mut self.committed, va, end);
        }
    }

    /// Evict any span overlapping `[va, end)` from both `committed` and
    /// `pending` without discarding disjoint pending admission spans (used by
    /// `invalidate_sampling_grammar_mask_slot` after GPU `_admission_copy`).
    pub(super) fn invalidate_span_preserving_pending(&mut self, va: u64, end: u64) {
        evict_overlapping_uniform(&mut self.committed, va, end);
        if let Some(ref mut pending) = self.pending {
            evict_overlapping_uniform(pending, va, end);
        }
    }

    pub(super) fn begin_burst(&self, enabled: bool) -> AdmissionBurstShadow {
        if !enabled {
            return AdmissionBurstShadow {
                enabled: false,
                spans: BTreeMap::new(),
            };
        }
        AdmissionBurstShadow {
            enabled: true,
            // A prior single-lane staging batch may still be in flight on the
            // same FIFO stream; its provisional spans are the device state this
            // burst starts from, not the older synced `committed` map.
            spans: self
                .pending
                .clone()
                .unwrap_or_else(|| self.committed.clone()),
        }
    }

    pub(super) fn commit_burst(&mut self, shadow: AdmissionBurstShadow) {
        self.pending = None;
        if shadow.enabled {
            self.committed = shadow.spans;
        } else {
            self.committed.clear();
        }
    }

    pub(super) fn set_pending(&mut self, shadow: AdmissionBurstShadow) {
        if shadow.enabled {
            self.pending = Some(shadow.spans);
        } else {
            self.pending = None;
        }
    }

    pub(super) fn commit_synced(&mut self) {
        if let Some(spans) = self.pending.take() {
            self.committed = spans;
        }
    }

    #[cfg(test)]
    pub(super) fn committed_len(&self) -> usize {
        self.committed.len()
    }
}

/// Stream-ordered provisional admission shadow spanning `1..=M` sequential
/// launches on a single FIFO CUDA stream.
///
/// Within one `LocalStateBurstArena` or `narrow_pipeline` burst, lane `0`
/// populates a uniform `0x00`/`0xFF` row once (if not already resident) and
/// updates this shadow immediately so lanes `1..M` on the same row elide; an
/// interleaved non-neutral penalty or constrained grammar lane evicts the row
/// so the next neutral/unconstrained lane re-seeds it before subsequent lanes
/// elide again. The shadow is promoted into [`AdmissionResident::committed`]
/// strictly after `cuStreamSynchronize` returns `Ok(())`.
#[derive(Debug, Clone)]
pub(crate) struct AdmissionBurstShadow {
    enabled: bool,
    spans: BTreeMap<u64, (usize, u8)>,
}

impl AdmissionBurstShadow {
    /// Evict any tracked admission span overlapping `[va, va + len)`.
    pub(crate) fn invalidate_range(&mut self, va: u64, len: usize) {
        if !self.enabled || len == 0 || self.spans.is_empty() {
            return;
        }
        let Some(end) = va.checked_add(len as u64) else {
            self.spans.clear();
            return;
        };
        evict_overlapping_uniform(&mut self.spans, va, end);
    }

    /// Evaluate one [`LocalStageWrite`] at resolved `va`.
    ///
    /// Returns `true` when the caller MUST upload this write, or `false` when
    /// device memory at `[va, va + len)` already holds the identical uniform
    /// byte on this FIFO stream and the upload is safely elided.
    pub(crate) fn filter_local_write(
        &mut self,
        buffer: &str,
        va: u64,
        payload: &LocalWritePayload,
    ) -> bool {
        let len = payload.len();
        if !self.enabled || len == 0 {
            return true;
        }
        if !is_admission_resident_eligible(buffer) {
            self.invalidate_range(va, len);
            return true;
        }
        let uniform = match payload {
            LocalWritePayload::Uniform { byte, .. } => Some(*byte),
            LocalWritePayload::Bytes(bytes) => detect_admission_uniform(buffer, bytes),
            LocalWritePayload::Inline { bytes, len } => {
                let n = usize::from(*len).min(bytes.len());
                detect_admission_uniform(buffer, &bytes[..n])
            }
            LocalWritePayload::PrefixUniform {
                head,
                head_len,
                pad_byte,
                total_len,
            } => {
                let target = match buffer {
                    "admission_histogram" => Some(0x00u8),
                    "admission_grammar_mask" => Some(0xFFu8),
                    _ => None,
                };
                target.filter(|&b| {
                    *total_len > 0 && {
                        let n = usize::from(*head_len).min(head.len()).min(*total_len);
                        head[..n].iter().all(|&x| x == b) && (*total_len <= n || *pad_byte == b)
                    }
                })
            }
        };
        self.filter_eligible_span(va, len, uniform)
    }

    /// Evaluate one [`FrameWrite`] at resolved `va`.
    ///
    /// `data == None` represents a zero-fill of `len` bytes (`0x00`).
    /// Returns `true` when the caller MUST upload this write, or `false` when
    /// safely elided.
    pub(crate) fn filter_frame_write(
        &mut self,
        buffer: &str,
        va: u64,
        data: Option<&[u8]>,
        len: usize,
    ) -> bool {
        if !self.enabled || len == 0 {
            return true;
        }
        if !is_admission_resident_eligible(buffer) {
            self.invalidate_range(va, len);
            return true;
        }
        let uniform = match data {
            None => Some(0x00),
            Some(bytes) => detect_admission_uniform(buffer, bytes),
        };
        self.filter_eligible_span(va, len, uniform)
    }

    fn filter_eligible_span(&mut self, va: u64, len: usize, uniform: Option<u8>) -> bool {
        let Some(end) = va.checked_add(len as u64) else {
            self.spans.clear();
            return true;
        };
        if let Some(byte) = uniform {
            if self.spans.get(&va) == Some(&(len, byte)) {
                return false;
            }
            evict_overlapping_uniform(&mut self.spans, va, end);
            self.spans.insert(va, (len, byte));
            true
        } else {
            evict_overlapping_uniform(&mut self.spans, va, end);
            true
        }
    }
}

#[inline]
fn detect_admission_uniform(buffer: &str, bytes: &[u8]) -> Option<u8> {
    if bytes.is_empty() {
        return None;
    }
    match buffer {
        "admission_histogram" => is_all_byte(bytes, 0x00).then_some(0x00),
        "admission_grammar_mask" => is_all_byte(bytes, 0xFF).then_some(0xFF),
        _ => None,
    }
}

fn evict_overlapping_uniform(map: &mut BTreeMap<u64, (usize, u8)>, va: u64, end: u64) {
    if map.is_empty() {
        return;
    }
    let mut victims: Vec<u64> = Vec::new();
    // At most one key strictly below `va` can extend past `va` (entries are
    // maintained pairwise disjoint).
    if let Some((&prev_va, &(prev_len, _))) = map.range(..va).next_back() {
        if prev_va.saturating_add(prev_len as u64) > va {
            victims.push(prev_va);
        }
    }
    for (&k, _) in map.range(va..end) {
        victims.push(k);
    }
    for k in victims {
        map.remove(&k);
    }
}

impl WaveResident {
    /// Start a stream-ordered provisional admission shadow from the committed
    /// state (disabled whenever `WaveResident` itself is disabled).
    #[must_use]
    pub(crate) fn begin_admission_burst(&self) -> AdmissionBurstShadow {
        self.admission.begin_burst(self.is_enabled())
    }

    /// Commit a completed multi-lane burst's admission shadow after
    /// `cuStreamSynchronize` returns `Ok(())`.
    pub(crate) fn commit_admission_burst(&mut self, shadow: AdmissionBurstShadow) {
        if !self.is_enabled() {
            self.admission.clear();
            return;
        }
        self.admission.commit_burst(shadow);
    }

    /// Record a single-lane admission shadow staged on `self.stream`, to be
    /// promoted into committed residency only after `cuStreamSynchronize`
    /// succeeds via [`Self::commit_admission_synced`].
    pub(crate) fn set_pending_admission(&mut self, shadow: AdmissionBurstShadow) {
        if !self.is_enabled() {
            self.admission.clear();
            return;
        }
        self.admission.set_pending(shadow);
    }

    /// Promote any pending single-lane admission and local-state shadows into
    /// committed residency after `cuStreamSynchronize` returns `Ok(())`.
    pub(crate) fn commit_admission_synced(&mut self) {
        if !self.is_enabled() {
            self.admission.clear();
            self.pending_local = None;
            return;
        }
        self.admission.commit_synced();
        self.commit_pending_local_state();
    }

    /// Surgically evict `sampling_grammar_mask[slot]` after an `init*` or
    /// `restore*` launch executes device-side `_admission_copy`, keeping all
    /// other slots (`~4.12 MiB` on C256/DSV4.1) and any disjoint pending
    /// admission/local-state shadow resident in `WaveResident`.
    pub(crate) fn invalidate_sampling_grammar_mask_slot(
        &mut self,
        staging: &crate::session::StagingIndex,
        slot: i64,
    ) {
        self.invalidate_sampling_grammar_mask_span(staging.grammar_mask, slot);
    }

    /// Span-parameterized core of [`Self::invalidate_sampling_grammar_mask_slot`].
    pub(crate) fn invalidate_sampling_grammar_mask_span(
        &mut self,
        grammar_mask: Option<(u64, usize, u64)>,
        slot: i64,
    ) {
        let Ok(slot_u64) = u64::try_from(slot) else {
            return;
        };
        let Some((base_va, row_bytes, slots)) = grammar_mask else {
            return;
        };
        if slot_u64 >= slots || row_bytes == 0 {
            return;
        }
        let Some(va) = slot_u64
            .checked_mul(row_bytes as u64)
            .and_then(|off| base_va.checked_add(off))
        else {
            self.invalidate();
            return;
        };
        self.invalidate_committed_span_preserving_disjoint_pending(va, row_bytes);
    }

    #[cfg(test)]
    pub(crate) fn admission_committed_len(&self) -> usize {
        self.admission.committed_len()
    }

    #[cfg(test)]
    pub(crate) fn seed_committed_all_ones_for_test(&mut self, va: u64, len: usize) {
        self.committed
            .insert(va, super::ResidentValue::AllOnes(len));
    }

    #[cfg(test)]
    pub(crate) fn has_committed_for_test(&self, va: u64) -> bool {
        self.committed.contains_key(&va)
    }
}

impl WaveUpload {
    /// Pack a launch from `frame` with optional fused `page_table` and `extra`
    /// while eliding device-resident uniform `admission_histogram` and
    /// `admission_grammar_mask` spans tracked in `shadow`.
    pub(super) fn pack_launch_with_page_table_indexed_admission(
        &mut self,
        frame: &Frame,
        launch: usize,
        page_table: Option<(u64, &[i32], usize)>,
        extra: Option<(u64, &[u8])>,
        staging: &crate::session::StagingIndex,
        shadow: &mut AdmissionBurstShadow,
    ) -> Result<bool> {
        if self.unsynced || (self.arena.is_none() && self.lock_failed) {
            return Ok(false);
        }
        self.pack_order.clear();
        let mut total = 0usize;
        if let Some((va, _, entries)) = page_table {
            let len = entries.saturating_mul(4);
            if len > 0 {
                shadow.invalidate_range(va, len);
                total = total.saturating_add(len);
                self.pack_order.push((va, len, 0));
            }
        }
        for (idx, w) in frame.writes.iter().enumerate() {
            if w.launch != launch {
                continue;
            }
            let va = staging.staging_va(w)?;
            let len = w.data.as_ref().map_or(w.len, Vec::len);
            if len == 0 {
                continue;
            }
            if !shadow.filter_frame_write(&w.buffer, va, w.data.as_deref(), len) {
                continue;
            }
            total = total.saturating_add(len);
            self.pack_order.push((va, len, idx + 1));
        }
        if let Some((va, bytes)) = extra {
            if !bytes.is_empty() {
                shadow.invalidate_range(va, bytes.len());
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
                let w = &frame.writes[tag - 1];
                self.put(va, w.data.as_deref(), len)?;
            }
        }
        Ok(true)
    }

    /// Pack borrowed [`FrameWrite`]s with optional `page_table` and `extra`
    /// while eliding device-resident uniform admission spans tracked in
    /// `shadow`.
    pub(super) fn pack_writes_with_page_table_indexed_admission(
        &mut self,
        writes: &[&FrameWrite],
        page_table: Option<(u64, &[i32], usize)>,
        extra: Option<(u64, &[u8])>,
        staging: &crate::session::StagingIndex,
        shadow: &mut AdmissionBurstShadow,
    ) -> Result<bool> {
        if self.unsynced || (self.arena.is_none() && self.lock_failed) {
            return Ok(false);
        }
        self.pack_order.clear();
        let mut total = 0usize;
        if let Some((va, _, entries)) = page_table {
            let len = entries.saturating_mul(4);
            if len > 0 {
                shadow.invalidate_range(va, len);
                total = total.saturating_add(len);
                self.pack_order.push((va, len, 0));
            }
        }
        for (idx, w) in writes.iter().enumerate() {
            let va = staging.staging_va(w)?;
            let len = w.data.as_ref().map_or(w.len, Vec::len);
            if len == 0 {
                continue;
            }
            if !shadow.filter_frame_write(&w.buffer, va, w.data.as_deref(), len) {
                continue;
            }
            total = total.saturating_add(len);
            self.pack_order.push((va, len, idx + 1));
        }
        if let Some((va, bytes)) = extra {
            if !bytes.is_empty() {
                shadow.invalidate_range(va, bytes.len());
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
                let w = writes[tag - 1];
                self.put(va, w.data.as_deref(), len)?;
            }
        }
        Ok(true)
    }

    /// Pack [`LocalStageWrite`]s with optional `page_table` and `extra` while
    /// eliding device-resident uniform admission spans (`shadow`) and diffing /
    /// eliding `page_tables` + `request_state_rows` spans (`local_shadow`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn pack_local_writes_indexed_admission(
        &mut self,
        writes: &[LocalStageWrite],
        page_table: Option<(u64, &[i32], usize)>,
        extra: Option<(u64, &[u8])>,
        staging: &crate::session::StagingIndex,
        resident: &WaveResident,
        shadow: &mut AdmissionBurstShadow,
        local_shadow: &mut LocalStateBurstShadow,
    ) -> Result<bool> {
        if self.unsynced || (self.arena.is_none() && self.lock_failed) {
            return Ok(false);
        }
        self.pack_order.clear();
        let mut total = 0usize;
        let pt_slice = if let Some((va, pages, entries)) = page_table {
            let full_len = entries.saturating_mul(4);
            if full_len > 0 {
                let diff = local_shadow.diff_page_table_row(resident, va, pages, entries);
                if let Some(slice) = PageTableUploadSlice::from_diff(va, pages, entries, diff) {
                    shadow.invalidate_range(slice.device_va(), slice.len());
                    total = total.saturating_add(slice.len());
                    self.pack_order.push((slice.device_va(), slice.len(), 0));
                    Some(slice)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        for (idx, w) in writes.iter().enumerate() {
            let va = staging.staging_va_parts(
                w.alloc.as_deref(),
                &w.buffer,
                w.offset,
                w.len(),
                w.addr,
            )?;
            let len = w.len();
            if len == 0 {
                continue;
            }
            if !shadow.filter_local_write(&w.buffer, va, &w.payload) {
                continue;
            }
            if !local_shadow.filter_local_write(resident, &w.buffer, va, &w.payload) {
                continue;
            }
            total = total.saturating_add(len);
            self.pack_order.push((va, len, idx + 1));
        }
        if let Some((va, bytes)) = extra {
            if !bytes.is_empty() {
                shadow.invalidate_range(va, bytes.len());
                local_shadow.invalidate_range(va, bytes.len());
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
                let slice = pt_slice.expect("tag 0 requires pt_slice");
                self.put_with(va, len, |dst| {
                    slice.fill_into(dst);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::mtp::wave_upload::{ResidentValue, WaveResident};
    use crate::session::StagingIndex;

    const HIST_VA: u64 = 0x1000_0000;
    const HIST_LEN: usize = 129_280 * 4; // 517,120 B (DSV4.1)
    const MASK_VA: u64 = 0x2000_0000;
    const MASK_LEN: usize = 4_040 * 4; // 16,160 B (DSV4.1)
    const OTHER_VA: u64 = 0x3000_0000;

    #[test]
    fn admission_burst_elides_neutral_histogram_and_unconstrained_mask_and_rezeros_after_penalty() {
        let mut resident = WaveResident::new(true);
        let mut shadow = resident.begin_admission_burst();

        // Lane 0 (neutral + unconstrained): first time -> must emit both.
        assert!(shadow.filter_local_write(
            "admission_histogram",
            HIST_VA,
            &LocalWritePayload::Uniform {
                byte: 0x00,
                len: HIST_LEN,
            }
        ));
        assert!(shadow.filter_local_write(
            "admission_grammar_mask",
            MASK_VA,
            &LocalWritePayload::Uniform {
                byte: 0xFF,
                len: MASK_LEN,
            }
        ));

        // Lane 1 (neutral + unconstrained): same FIFO stream -> both elided!
        assert!(!shadow.filter_local_write(
            "admission_histogram",
            HIST_VA,
            &LocalWritePayload::Uniform {
                byte: 0x00,
                len: HIST_LEN,
            }
        ));
        assert!(!shadow.filter_local_write(
            "admission_grammar_mask",
            MASK_VA,
            &LocalWritePayload::Uniform {
                byte: 0xFF,
                len: MASK_LEN,
            }
        ));

        // Lane 2 (active penalties + constrained grammar): must emit both and evict.
        let mut active_hist = vec![0u8; HIST_LEN];
        active_hist[40] = 1;
        let mut constrained_mask = vec![0xFFu8; MASK_LEN];
        constrained_mask[0] = 0x0F;
        assert!(shadow.filter_local_write(
            "admission_histogram",
            HIST_VA,
            &LocalWritePayload::Bytes(active_hist)
        ));
        assert!(shadow.filter_local_write(
            "admission_grammar_mask",
            MASK_VA,
            &LocalWritePayload::Bytes(constrained_mask)
        ));

        // Lane 3 (neutral + unconstrained): must re-upload both once after lane 2.
        assert!(shadow.filter_frame_write("admission_histogram", HIST_VA, None, HIST_LEN));
        assert!(shadow.filter_frame_write(
            "admission_grammar_mask",
            MASK_VA,
            Some(&vec![0xFFu8; MASK_LEN]),
            MASK_LEN
        ));

        // Lane 4 (neutral + unconstrained): elided again!
        assert!(!shadow.filter_frame_write("admission_histogram", HIST_VA, None, HIST_LEN));
        assert!(!shadow.filter_frame_write(
            "admission_grammar_mask",
            MASK_VA,
            Some(&vec![0xFFu8; MASK_LEN]),
            MASK_LEN
        ));

        // Before sync commit, committed shadow is still empty (fail-closed on error).
        assert_eq!(resident.admission_committed_len(), 0);
        resident.commit_admission_burst(shadow);
        assert_eq!(resident.admission_committed_len(), 2);

        // Next burst inherits committed residency and elides lane 0 immediately.
        let mut next = resident.begin_admission_burst();
        assert!(!next.filter_frame_write("admission_histogram", HIST_VA, None, HIST_LEN));
        assert!(!next.filter_local_write(
            "admission_grammar_mask",
            MASK_VA,
            &LocalWritePayload::Uniform {
                byte: 0xFF,
                len: MASK_LEN,
            }
        ));

        // Non-admission write overlapping HIST_VA evicts HIST_VA but leaves MASK_VA intact.
        assert!(next.filter_frame_write("scratch_alias", HIST_VA + 64, Some(&[1, 2, 3, 4]), 4));
        assert!(next.filter_frame_write("admission_histogram", HIST_VA, None, HIST_LEN));
        assert!(!next.filter_local_write(
            "admission_grammar_mask",
            MASK_VA,
            &LocalWritePayload::Uniform {
                byte: 0xFF,
                len: MASK_LEN,
            }
        ));
    }

    #[test]
    fn wave_resident_invalidate_and_spans_keep_admission_coherent_and_disabled_never_elides() {
        let mut resident = WaveResident::new(true);
        let mut shadow = resident.begin_admission_burst();
        assert!(shadow.filter_frame_write("admission_histogram", HIST_VA, None, HIST_LEN));
        assert!(shadow.filter_local_write(
            "admission_grammar_mask",
            MASK_VA,
            &LocalWritePayload::Uniform {
                byte: 0xFF,
                len: MASK_LEN,
            }
        ));
        resident.set_pending_admission(shadow);
        // Unsynced pending shadow must not elide yet.
        assert_eq!(resident.admission_committed_len(), 0);
        resident.commit_admission_synced();
        assert_eq!(resident.admission_committed_len(), 2);

        // Span-exact invalidation covering OTHER_VA leaves both admission spans intact.
        resident.invalidate_spans(&[(OTHER_VA, 0, 128)]);
        assert_eq!(resident.admission_committed_len(), 2);

        // Span-exact invalidation overlapping HIST_VA evicts only HIST_VA.
        resident.invalidate_spans(&[(HIST_VA + 128, 0, 64)]);
        assert_eq!(resident.admission_committed_len(), 1);
        let mut after_span = resident.begin_admission_burst();
        assert!(after_span.filter_frame_write("admission_histogram", HIST_VA, None, HIST_LEN));
        assert!(!after_span.filter_local_write(
            "admission_grammar_mask",
            MASK_VA,
            &LocalWritePayload::Uniform {
                byte: 0xFF,
                len: MASK_LEN,
            }
        ));

        // Full invalidate clears everything.
        resident.invalidate();
        assert_eq!(resident.admission_committed_len(), 0);

        // Disabled WaveResident (--deterministic) never elides.
        let disabled = WaveResident::new(false);
        let mut d_shadow = disabled.begin_admission_burst();
        assert!(d_shadow.filter_frame_write("admission_histogram", HIST_VA, None, HIST_LEN));
        assert!(d_shadow.filter_frame_write("admission_histogram", HIST_VA, None, HIST_LEN));
    }

    #[test]
    fn invalidate_sampling_grammar_mask_slot_evicts_only_admitted_slot() {
        const GB202: &[u8] = include_bytes!("../../../../../../fixtures/gb202-manifest.bin");
        let meta = ember_core::Metadata::parse(GB202, u64::MAX).expect("gb202 manifest");
        let dir = meta.directory().expect("directory");
        let mut plan = ember_core::LoadPlan::build(&dir).expect("load plan");
        if plan
            .buffers
            .iter()
            .all(|b| b.name != "sampling_grammar_mask")
        {
            let base_va = 0x5000_0000u64;
            let total = (MASK_LEN * 16) as u64;
            plan.concurrency = plan.concurrency.max(16);
            plan.allocations.push(ember_core::plan::Allocation {
                name: "test_grammar_state".to_string(),
                va: base_va,
                size: total,
                declared: total,
                storage: "state".to_string(),
                extents: 1,
                stored: 0,
                arena: 0,
                memory: ember_core::manifest::Memory::Device,
            });
            plan.buffers.push(ember_core::plan::BufferBinding {
                name: "sampling_grammar_mask".to_string(),
                dtype: "int32".to_string(),
                shape: vec![16, (MASK_LEN / 4) as u64],
                capacity: total,
                device: Some("test_grammar_state".to_string()),
                offset: Some(0),
                arena_selector: None,
            });
        }
        let staging = StagingIndex::new(&plan, &dir);
        let (base_va, row_bytes, _) = staging
            .grammar_mask
            .expect("sampling_grammar_mask layout must resolve");

        let mut resident = WaveResident::new(true);
        // Seed slots 0..4 as AllOnes in WaveResident::committed.
        let mut ops = (0..4u64)
            .map(|slot| {
                crate::serve::mtp::wave_upload::PendingResidentOp::Set(
                    base_va + slot * row_bytes as u64,
                    ResidentValue::AllOnes(row_bytes),
                )
            })
            .collect::<Vec<_>>();
        resident.set_in_flight_drain(&mut ops);
        resident.commit_synced();

        let before = resident.resident_all_ones_mask_slots_indexed(&staging, false);
        assert!(before.contains(0));
        assert!(before.contains(1));
        assert!(before.contains(2));
        assert!(before.contains(3));

        // Admitting slot 2 via init*/restore* evicts ONLY slot 2 (for GPU `_admission_copy`).
        resident.invalidate_sampling_grammar_mask_slot(&staging, 2);
        let after = resident.resident_all_ones_mask_slots_indexed(&staging, false);
        assert!(after.contains(0));
        assert!(after.contains(1));
        assert!(!after.contains(2), "admitted slot 2 must be evicted");
        assert!(after.contains(3));
    }

    #[test]
    #[ignore = "CPU release A/B benchmark: 64-lane DSV4.1 admission burst H2D bytes & staging latency"]
    fn bench_admission_burst_64_lanes_dsv41_ab() {
        let lanes = 64usize;
        let prompt: Vec<u32> = (0..22_650u32).map(|i| (i * 37) % 129_280).collect();
        let rounds = 40usize;

        // Baseline: unconditional 517 KiB scatter + 16 KiB 0xFF per lane per burst.
        let t0 = std::time::Instant::now();
        let mut base_bytes = 0u64;
        for _ in 0..rounds {
            for _ in 0..lanes {
                let mut hist = vec![0i32; 129_280];
                for &tok in &prompt {
                    hist[tok as usize] += 1;
                }
                let mask = vec![0xFFu8; MASK_LEN];
                base_bytes += (hist.len() * 4 + mask.len()) as u64;
                std::hint::black_box(&hist[0]);
                std::hint::black_box(&mask[0]);
            }
        }
        let base_us = t0.elapsed().as_micros() as f64 / rounds as f64;
        let base_bytes_per_burst = base_bytes / rounds as u64;

        // Optimized: neutral-penalty elision + AdmissionResident across 64-lane burst.
        let mut resident = WaveResident::new(true);
        let t1 = std::time::Instant::now();
        let mut opt_bytes = 0u64;
        for _ in 0..rounds {
            let mut shadow = resident.begin_admission_burst();
            for _ in 0..lanes {
                if shadow.filter_local_write(
                    "admission_histogram",
                    HIST_VA,
                    &LocalWritePayload::Uniform {
                        byte: 0x00,
                        len: HIST_LEN,
                    },
                ) {
                    opt_bytes += HIST_LEN as u64;
                }
                if shadow.filter_local_write(
                    "admission_grammar_mask",
                    MASK_VA,
                    &LocalWritePayload::Uniform {
                        byte: 0xFF,
                        len: MASK_LEN,
                    },
                ) {
                    opt_bytes += MASK_LEN as u64;
                }
                // Typical non-admission scalar/row control writes (~256 B/lane).
                opt_bytes += 256;
            }
            resident.commit_admission_burst(shadow);
        }
        let opt_us = t1.elapsed().as_micros() as f64 / rounds as f64;
        let opt_bytes_per_burst = opt_bytes / rounds as u64;
        println!(
            "bench_admission_burst_64_lanes_dsv41_ab: baseline={base_us:.1} us ({base_bytes_per_burst} B/burst) \
             -> opt={opt_us:.1} us ({opt_bytes_per_burst} B/burst), speedup={:.1}x, byte_reduction={:.1}x",
            base_us / opt_us.max(0.001),
            base_bytes_per_burst as f64 / opt_bytes_per_burst.max(1) as f64,
        );
    }

    #[test]
    fn admission_burst_handles_inline_and_prefix_uniform_payloads_accurately() {
        let resident = WaveResident::new(true);
        let mut shadow = resident.begin_admission_burst();

        // Inline all-zero histogram row (e.g. small test vocab): emits once, then elides.
        let zero_inline = LocalWritePayload::inline(&[0u8; 32]);
        assert!(shadow.filter_local_write("admission_histogram", HIST_VA, &zero_inline));
        assert!(!shadow.filter_local_write("admission_histogram", HIST_VA, &zero_inline));

        // Non-zero Inline histogram row emits and evicts cached residency.
        let mut nonzero = [0u8; 32];
        nonzero[12] = 1;
        assert!(shadow.filter_local_write(
            "admission_histogram",
            HIST_VA,
            &LocalWritePayload::inline(&nonzero)
        ));
        assert!(shadow.filter_local_write("admission_histogram", HIST_VA, &zero_inline));

        // PrefixUniform all-zero (`head=[0;4], pad=0x00`) matches Uniform 0x00 and elides.
        let pref_zero = LocalWritePayload::PrefixUniform {
            head: [0u8; 8],
            head_len: 4,
            pad_byte: 0x00,
            total_len: 32,
        };
        assert!(!shadow.filter_local_write("admission_histogram", HIST_VA, &pref_zero));

        // PrefixUniform with non-zero head emits and evicts.
        let pref_nonzero = LocalWritePayload::PrefixUniform {
            head: [1, 0, 0, 0, 0, 0, 0, 0],
            head_len: 4,
            pad_byte: 0x00,
            total_len: 32,
        };
        assert!(shadow.filter_local_write("admission_histogram", HIST_VA, &pref_nonzero));

        // PrefixUniform with empty head (`head_len == 0`) and `pad_byte == 0xFF` on
        // `admission_grammar_mask` is uniform `0xFF`: emits once, then elides.
        let pref_empty_ones = LocalWritePayload::PrefixUniform {
            head: [0u8; 8],
            head_len: 0,
            pad_byte: 0xFF,
            total_len: MASK_LEN,
        };
        assert!(shadow.filter_local_write("admission_grammar_mask", MASK_VA, &pref_empty_ones));
        assert!(!shadow.filter_local_write("admission_grammar_mask", MASK_VA, &pref_empty_ones));

        // PrefixUniform with `head = 0xFF` but `pad_byte = 0x00` is NOT uniform 0xFF.
        let pref_mixed_mask = LocalWritePayload::PrefixUniform {
            head: [0xFF; 8],
            head_len: 4,
            pad_byte: 0x00,
            total_len: MASK_LEN,
        };
        assert!(shadow.filter_local_write("admission_grammar_mask", MASK_VA, &pref_mixed_mask));
        assert!(shadow.filter_local_write("admission_grammar_mask", MASK_VA, &pref_empty_ones));
    }

    #[test]
    fn admission_burst_uses_pending_unsynced_shadow_as_its_base() {
        let mut resident = WaveResident::new(true);

        // A completed burst confirms neutral histogram bytes on the device.
        let mut committed = resident.begin_admission_burst();
        assert!(committed.filter_local_write(
            "admission_histogram",
            HIST_VA,
            &LocalWritePayload::Uniform {
                byte: 0x00,
                len: HIST_LEN,
            }
        ));
        resident.commit_admission_burst(committed);

        // A second single-lane batch enqueues non-neutral bytes, but is not
        // synced yet: `pending` (not `committed`) now describes the device.
        let mut queued = resident.begin_admission_burst();
        assert!(queued.filter_local_write(
            "admission_histogram",
            HIST_VA,
            &LocalWritePayload::Uniform {
                byte: 0xFF,
                len: HIST_LEN,
            }
        ));
        resident.set_pending_admission(queued);

        // A third burst on the same FIFO stream wants the old neutral bytes back.
        // They are no longer in device memory, so this write must be emitted
        // rather than elided against stale `committed` bytes.
        let mut next = resident.begin_admission_burst();
        assert!(next.filter_local_write(
            "admission_histogram",
            HIST_VA,
            &LocalWritePayload::Uniform {
                byte: 0x00,
                len: HIST_LEN,
            }
        ));
    }
}
