//! The admission record a staged MTP ladder's last prefill published.
//!
//! The row is read from the frame that launch staged, not the live
//! `frame_index` word. A copy that admission would refuse (another
//! generation, a failed or undecodable header, or a record
//! [`ServingLane::admission_lag`] refuses) is copied again ([`settle_read`],
//! site `mtp-admission`) before it is decided: under relaxed ordering the
//! waited copy can still hold the staging buffer's previous bytes (see
//! `settle`).
use super::*;
use crate::mtp_serve::ServingLane;
use ember_core::completion::RecordHeader;
use ember_core::mtp::Record;

/// Device address, full row byte length, and mapped-host flag for one staged
/// MTP admission row (`frame`, `slot`).
pub(crate) fn admission_row_span_and_mapped(
    s: &Session,
    frame: usize,
    slot: i64,
) -> Result<(u64, usize, bool)> {
    let (layout, base_va, mapped) = completion_table_span_and_mapped(s)?;
    require_completion_table_capacity(s, &layout)?;
    let slot = usize::try_from(slot)
        .ok()
        .filter(|&slot| slot < layout.lanes())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "completion record slot {slot} is outside the package's {} lanes",
                layout.lanes()
            )
        })?;
    if frame >= layout.frames() {
        anyhow::bail!(
            "completion table has {} frame(s); launch named frame {frame}",
            layout.frames()
        );
    }
    let row = layout.row_offset(frame, slot).ok_or_else(|| {
        anyhow::anyhow!("completion table has no row for frame {frame} slot {slot}")
    })?;
    let row_bytes = layout.row_bytes();
    if row.saturating_add(row_bytes) > layout.table_bytes() {
        anyhow::bail!("completion record row for frame {frame} slot {slot} exceeds table size");
    }
    Ok((base_va + row as u64, row_bytes, mapped))
}

/// Read the admission record row `slot` of `frame` holds for request
/// `generation` over a `prompt_len`-token prompt, keeping initial fallback
/// copies and recopies stream-ordered on `stream` (`Via::Stream` when
/// `stream != 0`) and boundedly recovering wholly or partly unlanded copies
/// once via `writer_stream::recover_header` (matching
/// `read_record_header_on_stream_or_ahead`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn read_admission_record_on_stream_or_ahead(
    s: &Session,
    frame: usize,
    slot: i64,
    generation: i64,
    prompt_len: usize,
    rank: usize,
    stream: u64,
    mut ahead: Option<(readback::Ahead, &mut Option<ember_cuda::Pinned>)>,
) -> Result<Record> {
    let allow_recovery = std::cell::Cell::new(stream != 0);
    admission_record(slot, generation, prompt_len, || {
        read_admission_row_on_stream_or_ahead(
            s,
            frame,
            slot,
            rank,
            stream,
            &allow_recovery,
            ahead.take(),
        )
    })
}

/// Read both the header and full ABI record of one admission row from a single
/// device copy (reusing `ahead` when present and matching, instead of separate
/// 64 B header and 192 B row copies of the same device offset), keeping copies
/// stream-ordered on `stream` when provided and preserving exact capacity-check
/// error order.
fn read_admission_row_on_stream_or_ahead(
    s: &Session,
    frame: usize,
    slot: i64,
    rank: usize,
    stream: u64,
    allow_recovery: &std::cell::Cell<bool>,
    mut ahead: Option<(readback::Ahead, &mut Option<ember_cuda::Pinned>)>,
) -> AdmissionCopy {
    let (va, row, layout) = match record_row_va_at(s, Some(frame), slot) {
        Ok(found) => found,
        Err(error) => return (Err(error), Err(anyhow::anyhow!("admission row skipped"))),
    };
    if let Err(cap_err) = require_completion_table_capacity(s, &layout) {
        let header = if stream != 0 {
            readback::read_record_header_on_stream_or_ahead(
                s,
                frame,
                slot,
                rank,
                stream,
                allow_recovery,
                None,
            )
        } else {
            read_record_header_at(s, frame, slot)
        };
        return (header, Err(cap_err));
    }
    let row_bytes = layout.row_bytes();
    const INLINE_ROW_BYTES: usize = 256;
    let mut stack = [0u8; INLINE_ROW_BYTES];
    let mut heap = Vec::new();
    let dst: &mut [u8] = if row_bytes <= INLINE_ROW_BYTES {
        &mut stack[..row_bytes]
    } else {
        heap.resize(row_bytes, 0);
        &mut heap
    };
    let site = readback::Site::CompletionHeader;
    let read_res = if stream != 0 {
        let first = s
            .readback()
            .read_on_or_ahead(site, Some(stream), ahead.take(), dst, va);
        if first.is_ok() || !allow_recovery.get() {
            first
        } else if let Some(permit) = readback::writer_stream::RecoverySlot::claim(rank) {
            readback::read_mtp_restore_header(
                dst,
                |_| first,
                |buf| {
                    allow_recovery.set(false);
                    readback::writer_stream::recover_header(s, permit, stream, va, buf)
                },
            )
        } else {
            first
        }
    } else {
        readback::read_completion_header(
            dst,
            |buf| s.readback().read_or_ahead(site, ahead.take(), buf, va),
            |buf| {
                s.readback()
                    .read_in_context(site, s.cuda.context_handle(), buf, va)
            },
        )
    };
    if let Err(error) = read_res {
        return (Err(error), Err(anyhow::anyhow!("admission row skipped")));
    }
    let Some(one_row) = RecordLayout::from_shape(&[layout.words() as u64]) else {
        let msg = format!("completion record row shape {} is invalid", layout.words());
        return (Err(anyhow::anyhow!("{msg}")), Err(anyhow::anyhow!("{msg}")));
    };
    decode_admission_row(dst, &layout, &one_row, row)
}

/// Pure decoder for one copied completion row into `(header, record)`, using
/// the same clamped header width as `read_record_header_with`.
fn decode_admission_row(
    raw: &[u8],
    layout: &RecordLayout,
    one_row: &RecordLayout,
    row: usize,
) -> AdmissionCopy {
    let want = record_header_bytes(layout.words(), row, layout.table_bytes()).min(raw.len());
    let header =
        ember_core::completion::read_header(&raw[..want], one_row, 0, 0).map_err(Into::into);
    let record = ember_core::completion::read_record(raw, one_row, 0, 0).map_err(Into::into);
    (header, record)
}

/// One copy of the admission row: its header read and its record read.
type AdmissionCopy = (Result<RecordHeader>, Result<Record>);

/// Settle the copies `copy` takes, then decide the last one: a header that
/// cannot be read is returned as its error, a header with status 3 or an
/// error is the admission's own failure, and a record that still names
/// another generation is refused. A reused slot may hold the previous
/// request's publication, and committing it would answer another prompt. The
/// lane's own admission checks ([`ServingLane::from_admission_record`]) decide
/// the rest of the record.
fn admission_record(
    slot: i64,
    generation: i64,
    prompt_len: usize,
    mut copy: impl FnMut() -> AdmissionCopy,
) -> Result<Record> {
    let stale = |(header, record): &AdmissionCopy| {
        usize::from(match header {
            // A header that does not decode is a stale copy; a device error
            // is not, and is returned below.
            Err(error) => header_does_not_decode(error),
            Ok(header) => {
                header.generation != generation
                    || header.status == 3
                    || header.error != 0
                    || !record.as_ref().is_ok_and(|record| {
                        ServingLane::admission_lag(record, generation, prompt_len).is_ok()
                    })
            }
        })
    };
    let (header, record) = settle_read("mtp-admission", copy(), stale, || Ok(copy()))?;
    let header = header?;
    if header.status == 3 || header.error != 0 {
        anyhow::bail!(
            "MTP admission failed: status {} {}",
            header.status,
            header.error_detail()
        );
    }
    let record = record?;
    if record.generation != generation {
        anyhow::bail!(
            "MTP admission row for slot {slot} names generation {}, expected {generation}",
            record.generation,
        );
    }
    Ok(record)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;

    /// A valid running admission row for `generation` that sampled token 40.
    fn row(generation: i64) -> AdmissionCopy {
        let record = Record {
            generation,
            sequence: 7,
            consumed: 91,
            generated: 1,
            sampled: 40,
            status: 1,
            error: 0,
            emitted: 1,
            offered: 0,
            accepted: 0,
            copy_mask: 0,
            draft_cursor: -1,
            width: 1,
            tokens: ember_core::mtp::padded_tokens(ember_core::mtp::ABI4_RECORD_TOKENS, &[40]),
        };
        let header = RecordHeader {
            generation,
            sequence: 7,
            consumed: 91,
            generated: 1,
            sampled: 40,
            status: 1,
            error: 0,
            reserved: 0,
        };
        (Ok(header), Ok(record))
    }

    /// A copy that still holds the zero-filled destination: neither the
    /// header nor the record decodes, as `read_header` reports it.
    fn zeroed() -> AdmissionCopy {
        let fault = || {
            RecordHeader {
                generation: 0,
                sequence: 0,
                consumed: 0,
                generated: 0,
                sampled: 0,
                status: 0,
                error: 0,
                reserved: 0,
            }
            .check()
            .map_err(ember_core::completion::ReadFault::Record)
            .expect_err("a zeroed header does not decode")
        };
        (Err(fault().into()), Err(fault().into()))
    }

    /// Decide `copies` in order; returns the decision and the copies never taken.
    fn decide(copies: Vec<AdmissionCopy>) -> (Result<Record>, usize) {
        let mut queue = VecDeque::from(copies);
        let decision = admission_record(0, 32, 91, || {
            queue.pop_front().expect("every copy is scripted")
        });
        (decision, queue.len())
    }

    /// This generation's row as an earlier, non-sampling prefill chunk left
    /// it: 64 of the 91 prompt tokens consumed and nothing generated.
    fn earlier_chunk() -> AdmissionCopy {
        let (header, record) = row(32);
        let mut header = header.expect("a valid header");
        let mut record = record.expect("a valid row");
        (header.consumed, header.generated) = (64, 0);
        (record.consumed, record.generated) = (64, 0);
        (Ok(header), Ok(record))
    }

    /// Decide `copies`, then admit the record as `finish_mtp_lane` does.
    fn admit(copies: Vec<AdmissionCopy>) -> (Result<Record>, usize) {
        let (decision, left) = decide(copies);
        let admitted = decision.and_then(|record| {
            ServingLane::admission_lag(&record, 32, 91)?;
            Ok(record)
        });
        (admitted, left)
    }

    /// RO ABORT 3 on #603: `MTP admission row for slot 0 names generation 1,
    /// expected 32` aborted the world at C1@128k. A copy whose record still
    /// shows the staging buffer's old first word is copied again, and the
    /// fresh copy is admitted.
    #[test]
    fn an_admission_copy_that_names_another_generation_is_copied_again() {
        let (fresh_header, fresh) = row(32);
        let torn = (fresh_header, row(1).1);
        let (decision, left) = decide(vec![torn, row(32)]);
        let record = decision.expect("the fresh copy is admitted");
        assert_eq!(record, fresh.expect("a fresh record"));
        assert_eq!(left, 0, "the fresh copy was the one read");
    }

    /// A row that never names this generation is refused after the bound, with
    /// the message the unsettled read gave.
    #[test]
    fn an_admission_row_of_another_generation_is_refused_after_the_bound() {
        let limit = usize::try_from(RECOPY_LIMIT).expect("a small bound");
        let (decision, left) = decide((0..limit + 2).map(|_| row(1)).collect());
        let error = format!("{:#}", decision.expect_err("the old row is refused"));
        assert_eq!(
            error,
            "MTP admission row for slot 0 names generation 1, expected 32"
        );
        assert_eq!(left, 1, "one read and RECOPY_LIMIT copies");
    }

    /// RO READBACK ALL on #603: a copy of this generation's row that still
    /// holds an earlier chunk's counters passed the generation-only settle and
    /// the lane refused it (`admission counters consumed=64 generated=0 do not
    /// match prompt=91 generated=1`). It is copied again, and the fresh copy is
    /// admitted.
    #[test]
    fn an_admission_copy_with_an_earlier_chunks_counters_is_copied_again() {
        let (admitted, left) = admit(vec![earlier_chunk(), row(32)]);
        let record = admitted.expect("the fresh copy is admitted");
        assert_eq!((record.consumed, record.generated), (91, 1));
        assert_eq!(left, 0, "the fresh copy was the one read");
    }

    /// A row that keeps an earlier chunk's counters is refused after the
    /// bound, with the message the lane gave the single copy.
    #[test]
    fn an_admission_row_with_an_earlier_chunks_counters_is_refused_after_the_bound() {
        let limit = usize::try_from(RECOPY_LIMIT).expect("a small bound");
        let (admitted, left) = admit((0..limit + 2).map(|_| earlier_chunk()).collect());
        let error = format!("{:#}", admitted.expect_err("the chunk row is refused"));
        assert_eq!(
            error,
            "admission counters consumed=64 generated=0 do not match prompt=91 generated=1"
        );
        assert_eq!(left, 1, "one read and RECOPY_LIMIT copies");
    }

    /// #1014 off-arm abort class: a waited copy that still holds zeroed bytes
    /// fails to decode (`generation 0 is not positive`). It was returned as
    /// the read's error before the settle loop saw it; it is copied again,
    /// and the fresh copy is admitted.
    #[test]
    fn an_admission_copy_whose_header_does_not_decode_is_copied_again() {
        let (decision, left) = decide(vec![zeroed(), row(32)]);
        let record = decision.expect("the fresh copy is admitted");
        assert_eq!(record, row(32).1.expect("a fresh record"));
        assert_eq!(left, 0, "the fresh copy was the one read");
    }

    /// A row that never decodes fails after the bound with the read's own
    /// message; a device error is not a stale copy and is returned at once.
    #[test]
    fn an_undecodable_admission_row_fails_after_the_bound_and_a_device_error_at_once() {
        let limit = usize::try_from(RECOPY_LIMIT).expect("a small bound");
        let (decision, left) = decide((0..limit + 2).map(|_| zeroed()).collect());
        let error = format!("{:#}", decision.expect_err("the zeroed row fails"));
        assert_eq!(error, "record refused: generation 0 is not positive");
        assert_eq!(left, 1, "one read and RECOPY_LIMIT copies");

        let device = (Err(anyhow::anyhow!("cuMemcpyDtoH failed")), row(32).1);
        let (decision, left) = decide(vec![device, row(32)]);
        let error = format!("{:#}", decision.expect_err("the device error stands"));
        assert_eq!(error, "cuMemcpyDtoH failed");
        assert_eq!(left, 1, "a device error is not copied again");
    }

    #[test]
    fn decode_admission_row_matches_separate_header_and_record_decoders() {
        for words in [24usize, 28usize] {
            let layout = RecordLayout::from_shape(&[2, 32, words as u64]).expect("layout");
            let one_row = RecordLayout::from_shape(&[words as u64]).expect("one_row");
            let mut raw = vec![0u8; layout.row_bytes()];
            let fields: [i64; 16] = [
                32, // 0: generation
                7,  // 1: sequence
                91, // 2: consumed
                1,  // 3: generated
                40, // 4: sampled
                1,  // 5: status
                0,  // 6: error
                0,  // 7: reserved
                1,  // 8: emitted
                0,  // 9: offered
                0,  // 10: accepted
                0,  // 11: copy_mask
                -1, // 12: reserved -1
                -1, // 13: draft_cursor
                0,  // 14: reserved 0
                1,  // 15: width
            ];
            for (idx, val) in fields.iter().enumerate() {
                raw[idx * 8..(idx + 1) * 8].copy_from_slice(&val.to_le_bytes());
            }
            raw[16 * 8..17 * 8].copy_from_slice(&40i64.to_le_bytes());
            for idx in 17..words {
                raw[idx * 8..(idx + 1) * 8].copy_from_slice(&(-1i64).to_le_bytes());
            }

            let row_off = layout.row_offset(1, 5).expect("row_off");
            let (header, record) = decode_admission_row(&raw, &layout, &one_row, row_off);
            let want = record_header_bytes(layout.words(), row_off, layout.table_bytes());
            let ref_header =
                ember_core::completion::read_header(&raw[..want], &one_row, 0, 0).expect("header");
            let ref_record =
                ember_core::completion::read_record(&raw, &one_row, 0, 0).expect("record");
            assert_eq!(header.expect("fused header"), ref_header);
            assert_eq!(record.expect("fused record"), ref_record);

            // Zeroed row fails both header and record identically to separate decoders.
            let zeros = vec![0u8; layout.row_bytes()];
            let (z_header, z_record) = decode_admission_row(&zeros, &layout, &one_row, row_off);
            assert!(header_does_not_decode(&z_header.unwrap_err()));
            assert!(z_record.is_err());
        }
    }

    #[test]
    fn ahead_admission_copy_skips_sync_when_fresh_and_recopies_when_stale() {
        // Fresh read-ahead is consumed on attempt 0 without touching the sync fallback.
        let mut ahead = Some(row(32));
        let mut sync_reads = 0usize;
        let rec = admission_record(0, 32, 91, || {
            ahead.take().unwrap_or_else(|| {
                sync_reads += 1;
                row(32)
            })
        })
        .expect("fresh ahead admitted");
        assert_eq!(rec.generation, 32);
        assert_eq!(rec.sampled, 40);
        assert_eq!(sync_reads, 0, "fresh ahead must not trigger sync D2H");

        // Stale read-ahead (wrong generation, earlier chunk, or zeroed bytes) is
        // consumed once, and `settle_read` retries through the synchronous path.
        for stale_ahead in [row(1), earlier_chunk(), zeroed()] {
            let mut ahead = Some(stale_ahead);
            let mut sync_reads = 0usize;
            let rec = admission_record(0, 32, 91, || {
                ahead.take().unwrap_or_else(|| {
                    sync_reads += 1;
                    row(32)
                })
            })
            .expect("sync retry admits fresh copy");
            assert_eq!(rec.generation, 32);
            assert_eq!(sync_reads, 1, "stale ahead must fall back once to sync D2H");
            assert!(ahead.is_none());
        }
    }
}
