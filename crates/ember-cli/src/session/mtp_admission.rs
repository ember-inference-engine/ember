//! The admission record a staged MTP ladder's last prefill published.
//!
//! The row is read from the frame that launch staged, not the live
//! `frame_index` word. A copy that admission would refuse (another
//! generation, a failed header, or a record [`ServingLane::admission_lag`]
//! refuses) is copied again ([`settle_read`], site `mtp-admission`) before it
//! is decided: under relaxed ordering the waited copy can still hold the
//! staging buffer's previous bytes (see `settle`).
use super::*;
use crate::mtp_serve::ServingLane;
use ember_core::completion::RecordHeader;
use ember_core::mtp::Record;

/// Read the admission record row `slot` of `frame` holds for request
/// `generation` over a `prompt_len`-token prompt.
pub(crate) fn read_admission_record(
    s: &Session,
    frame: usize,
    slot: i64,
    generation: i64,
    prompt_len: usize,
) -> Result<Record> {
    admission_record(slot, generation, prompt_len, || {
        Ok((
            read_record_header_at(s, frame, slot)?,
            read_completion_record_at(s, Some(frame), slot),
        ))
    })
}

/// Settle the copies `copy` takes, then decide the last one: a header with
/// status 3 or an error is the admission's own failure, and a record that
/// still names another generation is refused. A reused slot may hold the
/// previous request's publication, and committing it would answer another
/// prompt. The lane's own admission checks
/// ([`ServingLane::from_admission_record`]) decide the rest of the record.
fn admission_record(
    slot: i64,
    generation: i64,
    prompt_len: usize,
    mut copy: impl FnMut() -> Result<(RecordHeader, Result<Record>)>,
) -> Result<Record> {
    let stale = |(header, record): &(RecordHeader, Result<Record>)| {
        usize::from(
            header.generation != generation
                || header.status == 3
                || header.error != 0
                || !record.as_ref().is_ok_and(|record| {
                    ServingLane::admission_lag(record, generation, prompt_len).is_ok()
                }),
        )
    };
    let (header, record) = settle_read("mtp-admission", copy()?, stale, copy)?;
    if header.status == 3 || header.error != 0 {
        anyhow::bail!(
            "MTP admission failed: status {} error {}",
            header.status,
            header.error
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
    fn row(generation: i64) -> (RecordHeader, Result<Record>) {
        let mut tokens = [-1i64; 8];
        tokens[0] = 40;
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
            tokens,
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
        (header, Ok(record))
    }

    /// Decide `copies` in order; returns the decision and the copies never taken.
    fn decide(copies: Vec<(RecordHeader, Result<Record>)>) -> (Result<Record>, usize) {
        let mut queue = VecDeque::from(copies);
        let decision = admission_record(0, 32, 91, || {
            queue
                .pop_front()
                .ok_or_else(|| anyhow::anyhow!("no copy scripted"))
        });
        (decision, queue.len())
    }

    /// This generation's row as an earlier, non-sampling prefill chunk left
    /// it: 64 of the 91 prompt tokens consumed and nothing generated.
    fn earlier_chunk() -> (RecordHeader, Result<Record>) {
        let (mut header, record) = row(32);
        let mut record = record.expect("a valid row");
        (header.consumed, header.generated) = (64, 0);
        (record.consumed, record.generated) = (64, 0);
        (header, Ok(record))
    }

    /// Decide `copies`, then admit the record as `finish_mtp_lane` does.
    fn admit(copies: Vec<(RecordHeader, Result<Record>)>) -> (Result<Record>, usize) {
        let (decision, left) = decide(copies);
        let admitted = decision.and_then(|record| {
            ServingLane::admission_lag(&record, 32, 91)?;
            Ok(record)
        });
        (admitted, left)
    }

    /// A relaxed-ordering abort at C1@128k: `MTP admission row for slot 0 names generation 1,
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

    /// A copy of this generation's row that still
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
}
