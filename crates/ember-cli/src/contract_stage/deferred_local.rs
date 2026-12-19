//! Zero-materialization storage for local-state ladder rungs (`init*`,
//! `restore*`, `snapshot*`, `resume*`) keyed by ladder launch index.
//!
//! Storing these rungs as [`ember_core::stage_contract::LocalStageWrite`] avoids
//! round-tripping through [`ember_core::FrameWrite`] (which heap-allocates
//! `String` buffer/allocation names and `Vec<u8>` payloads, including the
//! `16 KiB` all-`0xFF` `admission_grammar_mask` row) at admission time, and
//! feeds directly into `LocalStateBurstArena::pack_lane_payloads` and
//! `Serving::enqueue_local_stage_writes_*` with O(1) uniform-payload elision.

use std::sync::{Arc, OnceLock};

#[cfg(test)]
use ember_core::frame::FrameWrite;
use ember_core::stage_contract::{LocalStageWrite, LocalWritePayload};

use super::Report;

fn cached_arc_str(cell: &OnceLock<Arc<str>>, value: &'static str) -> Arc<str> {
    Arc::clone(cell.get_or_init(|| Arc::from(value)))
}

fn admission_mask_name() -> Arc<str> {
    static NAME: OnceLock<Arc<str>> = OnceLock::new();
    cached_arc_str(&NAME, "admission_grammar_mask")
}

fn admission_enabled_name() -> Arc<str> {
    static NAME: OnceLock<Arc<str>> = OnceLock::new();
    cached_arc_str(&NAME, "admission_grammar_enabled")
}

fn sampling_mask_name() -> Arc<str> {
    static NAME: OnceLock<Arc<str>> = OnceLock::new();
    cached_arc_str(&NAME, "sampling_grammar_mask")
}

fn pending_token_name() -> Arc<str> {
    static NAME: OnceLock<Arc<str>> = OnceLock::new();
    cached_arc_str(&NAME, "request_pending_token")
}

/// Zero-materialization `LocalStageWrite` collections for a ladder's
/// local-state rungs (`init*`, `restore*`, `snapshot*`, `resume*`).
///
/// Invariant: for any launch index `k`, either `k` is stored in
/// `DeferredLocalLaunches` (with zero entries for `k` in `Frame.writes`), or
/// `k` is absent here and owned by `Frame.writes` / deferred direct prefill.
#[derive(Default, Clone, Debug)]
pub(crate) struct DeferredLocalLaunches {
    /// Sorted by ascending launch index `k` (typically 1-3 entries: launch 0
    /// `init*`/`restore*`/`resume*`, plus 1 or 2 `snapshot*` rungs).
    entries: Vec<(usize, Vec<LocalStageWrite>)>,
}

impl DeferredLocalLaunches {
    #[cfg(test)]
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub(crate) fn push(&mut self, launch: usize, writes: Vec<LocalStageWrite>) {
        debug_assert!(
            self.entries.last().is_none_or(|&(prev, _)| prev < launch),
            "DeferredLocalLaunches entries must be pushed in strictly ascending launch order"
        );
        self.entries.push((launch, writes));
    }

    #[inline]
    pub(crate) fn get(&self, launch: usize) -> Option<&[LocalStageWrite]> {
        self.entries
            .iter()
            .find(|(l, _)| *l == launch)
            .map(|(_, writes)| writes.as_slice())
    }

    /// Shift all stored launch indices strictly greater than `after_launch` by
    /// `+1`, keeping local-state entries aligned after splicing a sub-chunk
    /// remainder rung at `after_launch + 1`.
    #[inline]
    pub(crate) fn shift_after(&mut self, after_launch: usize) {
        for (launch, _) in &mut self.entries {
            if *launch > after_launch {
                *launch += 1;
            }
        }
    }

    /// Patch `submission_sequence` and `frame_index` writes on every stored
    /// trailing local launch whose report changed in
    /// `bump_trailing_ladder_sequences`, updating `Inline`/`Uniform`/`Bytes`
    /// payloads in place with zero heap allocation.
    pub(crate) fn patch_sequences(
        &mut self,
        reports: &[Report],
        from: usize,
        first_changed: usize,
        last_changed: usize,
        all_contiguous: bool,
        bits: &[u64],
    ) {
        if self.entries.is_empty() {
            return;
        }
        const SEQ_LEN: usize = "submission_sequence".len();
        const FRAME_LEN: usize = "frame_index".len();
        let span = last_changed - first_changed;
        for (launch, writes) in &mut self.entries {
            if launch.wrapping_sub(first_changed) > span {
                continue;
            }
            if !all_contiguous {
                let rel = *launch - from;
                if (bits[rel >> 6] & (1u64 << (rel & 63))) == 0 {
                    continue;
                }
            }
            let report = &reports[*launch];
            for write in writes.iter_mut() {
                let blen = write.buffer.len();
                if blen != SEQ_LEN && blen != FRAME_LEN {
                    continue;
                }
                let value = match write.buffer.as_ref() {
                    "submission_sequence" => report.sequence,
                    "frame_index" => report.frame as i64,
                    _ => continue,
                };
                patch_local_scalar_payload(&mut write.payload, value);
            }
        }
    }

    /// Overlay packed-DSML admission / sampling grammar writes directly onto
    /// launch `launch` when stored here, returning `true` if handled or `false`
    /// if `launch` is not stored in `self` (so the caller should overlay
    /// `Frame.writes` instead).
    ///
    /// Mirrors `packed_mask::overlay_prefill_row` semantics byte-for-byte while
    /// avoiding `16 KiB` heap allocation when `all_ones_admission` is true.
    pub(crate) fn overlay_prefill_row(
        &mut self,
        launch: usize,
        slot: usize,
        row: &[u32],
        admission: bool,
        sampling: bool,
        all_ones_admission: bool,
    ) -> bool {
        let Some((_, writes)) = self.entries.iter_mut().find(|(l, _)| *l == launch) else {
            return false;
        };
        let mut overlay = |write: LocalStageWrite| {
            let wlen = write.len();
            if let Some(old) = writes.iter_mut().rev().find(|old| {
                old.buffer.as_ref() == write.buffer.as_ref()
                    && old.offset == write.offset
                    && old.len() == wlen
            }) {
                *old = write;
            } else {
                writes.push(write);
            }
        };
        if admission {
            let mask_payload = if all_ones_admission {
                LocalWritePayload::Uniform {
                    byte: 0xFF,
                    len: row.len() * 4,
                }
            } else {
                LocalWritePayload::Bytes(pack_u32_slice_le_bytes(row))
            };
            overlay(LocalStageWrite {
                buffer: admission_mask_name(),
                offset: 0,
                alloc: None,
                payload: mask_payload,
                addr: 0,
            });
            overlay(LocalStageWrite {
                buffer: admission_enabled_name(),
                offset: 0,
                alloc: None,
                payload: LocalWritePayload::inline(&1i32.to_le_bytes()),
                addr: 0,
            });
        }
        if sampling {
            overlay(LocalStageWrite {
                buffer: sampling_mask_name(),
                offset: (slot * row.len() * 4) as u64,
                alloc: None,
                payload: LocalWritePayload::Bytes(pack_u32_slice_le_bytes(row)),
                addr: 0,
            });
        }
        true
    }

    #[cfg(test)]
    pub(crate) fn write_count(&self) -> usize {
        self.entries.iter().map(|(_, w)| w.len()).sum()
    }

    #[cfg(test)]
    pub(crate) fn heap_payload_bytes(&self) -> usize {
        self.entries
            .iter()
            .flat_map(|(_, writes)| writes.iter())
            .map(|w| match &w.payload {
                LocalWritePayload::Bytes(bytes) => bytes.len(),
                LocalWritePayload::Uniform { .. }
                | LocalWritePayload::Inline { .. }
                | LocalWritePayload::PrefixUniform { .. } => 0,
            })
            .sum()
    }

    #[cfg(test)]
    pub(crate) fn materialize_all(&self) -> Vec<FrameWrite> {
        let mut out = Vec::with_capacity(self.write_count());
        for (launch, writes) in &self.entries {
            for w in writes {
                out.push(materialize_local_write(*launch, w));
            }
        }
        out
    }
}

/// Zero-alloc `LocalStageWrite` equivalent of
/// `plan::sampler_sentinel_write_for_capacity` (`-1i64` in
/// `request_pending_token[slot]`).
pub(super) fn sampler_sentinel_local_write(capacity: u64, slot: i64) -> Option<LocalStageWrite> {
    let offset = u64::try_from(slot).ok()?.checked_mul(8)?;
    if offset.checked_add(8)? > capacity {
        return None;
    }
    Some(LocalStageWrite {
        buffer: pending_token_name(),
        offset,
        alloc: None,
        payload: LocalWritePayload::inline(&(-1i64).to_le_bytes()),
        addr: 0,
    })
}

/// Build an admission/sampling grammar [`LocalStageWrite`] without allocating a
/// `Vec<u8>` when disabled (`Uniform { byte: 0xFF }`) or boolean (`Inline`).
pub(crate) fn local_admission_mask_write(
    lane: usize,
    words: usize,
    mask: Option<&[u32]>,
) -> LocalStageWrite {
    let byte_len = words * 4;
    let payload = match mask {
        Some(row) => {
            assert_eq!(
                row.len(),
                words,
                "a grammar mask row has the declared width"
            );
            LocalWritePayload::Bytes(pack_u32_slice_le_bytes(row))
        }
        None => LocalWritePayload::Uniform {
            byte: 0xFF,
            len: byte_len,
        },
    };
    LocalStageWrite {
        buffer: admission_mask_name(),
        offset: (lane * byte_len) as u64,
        alloc: None,
        payload,
        addr: 0,
    }
}

pub(crate) fn local_admission_enabled_write(lane: usize, enabled: bool) -> LocalStageWrite {
    LocalStageWrite {
        buffer: admission_enabled_name(),
        offset: (lane * 4) as u64,
        alloc: None,
        payload: LocalWritePayload::inline(&i32::from(enabled).to_le_bytes()),
        addr: 0,
    }
}

pub(crate) fn local_sampling_mask_write(
    row: usize,
    words: usize,
    mask: Option<&[u32]>,
) -> LocalStageWrite {
    let byte_len = words * 4;
    let payload = match mask {
        Some(words_slice) => {
            assert_eq!(
                words_slice.len(),
                words,
                "a grammar mask row has the declared width"
            );
            LocalWritePayload::Bytes(pack_u32_slice_le_bytes(words_slice))
        }
        None => LocalWritePayload::Uniform {
            byte: 0xFF,
            len: byte_len,
        },
    };
    LocalStageWrite {
        buffer: sampling_mask_name(),
        offset: (row * byte_len) as u64,
        alloc: None,
        payload,
        addr: 0,
    }
}

/// Convert one [`LocalStageWrite`] into a [`FrameWrite`], preserving symbolic
/// zero-fill (`Uniform { byte: 0x00, len }` -> `data: None`) for legacy
/// `FrameWrite` consumers (`plan_local_state_as_planned`, dense prebuild, and
/// parity tests).
#[cfg(test)]
pub(crate) fn materialize_local_write(launch: usize, w: &LocalStageWrite) -> FrameWrite {
    let (len, data) = match &w.payload {
        LocalWritePayload::Uniform { byte: 0x00, len } => (*len, None),
        LocalWritePayload::Uniform { byte, len } => (*len, Some(vec![*byte; *len])),
        LocalWritePayload::Inline { bytes, len } => {
            let n = usize::from(*len).min(bytes.len());
            (n, Some(bytes[..n].to_vec()))
        }
        LocalWritePayload::PrefixUniform {
            head,
            head_len,
            pad_byte,
            total_len,
        } => {
            let n = usize::from(*head_len).min(head.len()).min(*total_len);
            let mut buf = vec![*pad_byte; *total_len];
            buf[..n].copy_from_slice(&head[..n]);
            (*total_len, Some(buf))
        }
        LocalWritePayload::Bytes(bytes) => (bytes.len(), Some(bytes.clone())),
    };
    FrameWrite {
        launch,
        buffer: w.buffer.to_string(),
        offset: w.offset,
        alloc: w.alloc.as_deref().map(str::to_string),
        len,
        data,
        addr: w.addr,
        synchronous: false,
        stream: None,
    }
}

#[inline]
fn patch_local_scalar_payload(payload: &mut LocalWritePayload, value: i64) {
    match payload {
        LocalWritePayload::Inline { bytes, len } => match *len {
            8 => bytes[..8].copy_from_slice(&value.to_le_bytes()),
            4 => bytes[..4].copy_from_slice(&(value as i32).to_le_bytes()),
            _ => {}
        },
        LocalWritePayload::Bytes(data) => match data.len() {
            8 => data.copy_from_slice(&value.to_le_bytes()),
            4 => data.copy_from_slice(&(value as i32).to_le_bytes()),
            _ => {}
        },
        LocalWritePayload::Uniform { len, .. } => match *len {
            8 => *payload = LocalWritePayload::inline(&value.to_le_bytes()),
            4 => *payload = LocalWritePayload::inline(&(value as i32).to_le_bytes()),
            _ => {}
        },
        LocalWritePayload::PrefixUniform { head, head_len, .. } => match *head_len {
            8 => head[..8].copy_from_slice(&value.to_le_bytes()),
            4 => head[..4].copy_from_slice(&(value as i32).to_le_bytes()),
            _ => {}
        },
    }
}

fn pack_u32_slice_le_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_report(graph: &str, sequence: i64, frame: usize) -> Report {
        Report {
            graph: graph.to_string(),
            bytes: 0,
            skipped: Vec::new(),
            sample: false,
            pending_input: false,
            prompt_start: 0,
            prompt_end: 0,
            frame,
            sequence,
            boundary: None,
        }
    }

    fn payload_slice(p: &LocalWritePayload) -> Option<&[u8]> {
        match p {
            LocalWritePayload::Inline { bytes, len } => {
                Some(&bytes[..usize::from(*len).min(bytes.len())])
            }
            LocalWritePayload::Bytes(b) => Some(b.as_slice()),
            _ => None,
        }
    }

    #[test]
    fn shift_after_and_patch_sequences_update_inline_uniform_and_bytes_payloads() {
        let mut local = DeferredLocalLaunches::default();
        assert!(local.is_empty());
        local.push(
            0,
            vec![LocalStageWrite {
                buffer: Arc::from("submission_sequence"),
                offset: 0,
                alloc: Some(Arc::from("dev0")),
                payload: LocalWritePayload::inline(&1i64.to_le_bytes()),
                addr: 0x1000,
            }],
        );
        local.push(
            2,
            vec![
                LocalStageWrite {
                    buffer: Arc::from("submission_sequence"),
                    offset: 8,
                    alloc: Some(Arc::from("dev0")),
                    payload: LocalWritePayload::inline(&3i64.to_le_bytes()),
                    addr: 0x2000,
                },
                LocalStageWrite {
                    buffer: Arc::from("frame_index"),
                    offset: 16,
                    alloc: Some(Arc::from("dev0")),
                    // Start as Uniform 0x00 (frame 0) to verify promotion to Inline on bump.
                    payload: LocalWritePayload::Uniform { byte: 0x00, len: 4 },
                    addr: 0x2010,
                },
                LocalStageWrite {
                    buffer: Arc::from("snapshot_state_row"),
                    offset: 24,
                    alloc: Some(Arc::from("dev0")),
                    payload: LocalWritePayload::inline(&7i64.to_le_bytes()),
                    addr: 0x2020,
                },
            ],
        );

        // Splicing a subchunk after launch 1 shifts trailing snapshot from 2 -> 3, leaving launch 0 untouched.
        local.shift_after(1);
        assert!(local.get(0).is_some());
        assert!(local.get(2).is_none());
        assert!(local.get(3).is_some());

        let reports = vec![
            mk_report("init1", 1, 1),
            mk_report("coexec_prefill512", 10, 2),
            mk_report("terminal_prefill512", 11, 3),
            mk_report("snapshot1", 12, 1),
        ];
        // Non-contiguous bitmask where only rel=2 (launch 3 from=1) changed.
        let bits = [1u64 << 2];
        local.patch_sequences(&reports, 1, 3, 3, false, &bits);

        // Launch 0 unchanged.
        assert_eq!(
            payload_slice(&local.get(0).unwrap()[0].payload),
            Some(1i64.to_le_bytes().as_slice())
        );
        // Launch 3 sequence and frame updated in-place without heap allocation.
        let snap = local.get(3).unwrap();
        assert_eq!(
            payload_slice(&snap[0].payload),
            Some(12i64.to_le_bytes().as_slice())
        );
        assert_eq!(
            payload_slice(&snap[1].payload),
            Some(1i32.to_le_bytes().as_slice())
        );
        assert_eq!(
            payload_slice(&snap[2].payload),
            Some(7i64.to_le_bytes().as_slice())
        );
        assert_eq!(local.heap_payload_bytes(), 0);

        // Multi-element PrefixUniform scalar (total_len > head_len) also patches its leading scalar.
        let mut prefix_uni_local = DeferredLocalLaunches::default();
        prefix_uni_local.push(
            0,
            vec![LocalStageWrite {
                buffer: Arc::from("submission_sequence"),
                offset: 0,
                alloc: None,
                payload: LocalWritePayload::PrefixUniform {
                    head: 1i64.to_le_bytes(),
                    head_len: 8,
                    pad_byte: 0x00,
                    total_len: 32,
                },
                addr: 0,
            }],
        );
        let rep_pu = vec![mk_report("init1", 99, 3)];
        prefix_uni_local.patch_sequences(&rep_pu, 0, 0, 0, true, &[]);
        let patched = &prefix_uni_local.get(0).unwrap()[0].payload;
        assert_eq!(
            *patched,
            LocalWritePayload::PrefixUniform {
                head: 99i64.to_le_bytes(),
                head_len: 8,
                pad_byte: 0x00,
                total_len: 32,
            }
        );
    }

    #[test]
    fn overlay_prefill_row_handles_all_ones_zero_alloc_and_live_masks() {
        let mut local = DeferredLocalLaunches::default();
        local.push(
            0,
            vec![
                LocalStageWrite {
                    buffer: Arc::from("admission_grammar_mask"),
                    offset: 0,
                    alloc: None,
                    payload: LocalWritePayload::Uniform {
                        byte: 0xFF,
                        len: 16,
                    },
                    addr: 0,
                },
                LocalStageWrite {
                    buffer: Arc::from("admission_grammar_enabled"),
                    offset: 0,
                    alloc: None,
                    payload: LocalWritePayload::inline(&0i32.to_le_bytes()),
                    addr: 0,
                },
            ],
        );

        // Launch 1 is not local -> returns false so caller overlays Frame.writes.
        assert!(!local.overlay_prefill_row(1, 0, &[u32::MAX; 4], true, false, true));

        // All-ones admission overlay keeps Uniform(0xFF) with zero heap bytes and sets enabled=1.
        assert!(local.overlay_prefill_row(0, 0, &[u32::MAX; 4], true, false, true));
        assert_eq!(local.heap_payload_bytes(), 0);
        let w0 = local.get(0).unwrap();
        assert_eq!(w0.len(), 2);
        assert!(matches!(
            w0[0].payload,
            LocalWritePayload::Uniform {
                byte: 0xFF,
                len: 16
            }
        ));
        assert_eq!(
            payload_slice(&w0[1].payload),
            Some(1i32.to_le_bytes().as_slice())
        );

        // Live mask + sampling overlay replaces admission_grammar_mask and appends sampling_grammar_mask.
        let live_mask = [0x1122_3344u32, 0x5566_7788, 0, 0xDEAD_BEEF];
        assert!(local.overlay_prefill_row(0, 2, &live_mask, true, true, false));
        let w0 = local.get(0).unwrap();
        assert_eq!(w0.len(), 3);
        let want_bytes = pack_u32_slice_le_bytes(&live_mask);
        assert_eq!(payload_slice(&w0[0].payload), Some(want_bytes.as_slice()));
        assert_eq!(w0[2].buffer.as_ref(), "sampling_grammar_mask");
        assert_eq!(w0[2].offset, 32);
        assert_eq!(payload_slice(&w0[2].payload), Some(want_bytes.as_slice()));
    }
}
