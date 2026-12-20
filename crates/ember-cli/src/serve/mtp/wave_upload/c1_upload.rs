//! Single-lane C1 pipelined upload submission and pageable error-drain helpers.
use anyhow::Result;

use super::{C1PinnedSlot, UploadCounts, WaveUpload};

impl C1PinnedSlot {
    /// Withdraw the previous completion proof before submitting any new DMA.
    /// A failed batch may already be reading the arena. In that case the slot
    /// must stay unsynced and unqueryable, just as for a failed event record.
    pub(in crate::serve::mtp) fn submit_with(
        &mut self,
        enqueue_and_record: impl FnOnce(&mut WaveUpload, Option<u64>) -> Result<u64>,
    ) -> Result<u64> {
        let event = enqueue_and_record(&mut self.upload, self.done_event.take())?;
        self.done_event = Some(event);
        Ok(event)
    }
}

/// Keep both direct frame writes and packed runs until ownership passes to
/// the staged C1 round. Only the stream that submitted them can prove a
/// failed submission safe to release; it may differ from the serving stream.
pub(in crate::serve::mtp) fn finish_c1_pageable<F>(
    frame: F,
    buffers: Vec<Vec<u8>>,
    submitted: Result<UploadCounts>,
    record: impl FnOnce() -> Result<()>,
    drain: impl FnOnce() -> bool,
) -> Result<(F, Vec<Vec<u8>>, UploadCounts)> {
    use super::super::split_stage::{settle_staged_wave_upload, StagedWaveUpload};

    match submitted.and_then(|counts| record().map(|()| counts)) {
        Ok(counts) => Ok((frame, buffers, counts)),
        Err(error) => {
            settle_staged_wave_upload(StagedWaveUpload::armed(frame, buffers), drain());
            Err(error)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_c1_submission_cannot_reuse_a_previous_completion() {
        let mut slot = C1PinnedSlot::default();
        slot.submit_with(|_, _| Ok(17)).unwrap();
        let result = slot.submit_with(|upload, prior| {
            assert_eq!(prior, Some(17));
            // Same transition as enqueue_copies_on before the first driver
            // call. The next run fails before a new record can be issued.
            upload.unsynced = true;
            anyhow::bail!("second copy failed")
        });
        assert!(result.is_err());
        assert!(
            slot.done_event.is_none(),
            "reaper could query a stale event"
        );
        assert!(!slot.upload.begin_round(1).unwrap());
    }

    #[test]
    fn c1_pageable_errors_hold_direct_writes_through_drain() {
        use std::cell::Cell;

        struct Source<'a>(&'a Cell<bool>);
        impl Drop for Source<'_> {
            fn drop(&mut self) {
                self.0.set(true);
            }
        }

        for failed_record in [false, true] {
            for drained in [false, true] {
                let released = Cell::new(false);
                let mut drain_called = false;
                let buffers = if failed_record {
                    vec![vec![0; 8]]
                } else {
                    Vec::new()
                };
                let submitted = if failed_record {
                    Ok(UploadCounts::default())
                } else {
                    Err(anyhow::anyhow!("second direct copy"))
                };
                let result = finish_c1_pageable(
                    Source(&released),
                    buffers,
                    submitted,
                    || {
                        assert!(failed_record);
                        anyhow::bail!("event record")
                    },
                    || {
                        assert!(!released.get());
                        drain_called = true;
                        drained
                    },
                );
                let error = result.err().expect("submission must fail");
                assert_eq!(
                    error.to_string(),
                    if failed_record {
                        "event record"
                    } else {
                        "second direct copy"
                    }
                );
                assert!(drain_called);
                assert_eq!(released.get(), drained);
            }
        }
    }
}
