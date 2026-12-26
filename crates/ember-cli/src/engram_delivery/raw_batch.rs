//! Batched Copy-Engine mailbox plane upload dispatch for Narrow Engram
//! (`[CARD-B7-54]`).

use anyhow::Result;

/// Order a non-empty `(weight, scale)` Engram mailbox plane pair by ascending
/// destination VA so `copy_htod_batch_async_raw` coalesces both planes into one
/// `cuMemcpyBatchAsync_v2` submission. Weight and scale occupy disjoint signed
/// device planes, so relative copy order is semantically invariant.
#[inline]
fn order_mailbox_plane_pair(
    weight: (u64, *const u8, usize),
    scale: (u64, *const u8, usize),
) -> [(u64, *const u8, usize); 2] {
    if weight.0 <= scale.0 {
        [weight, scale]
    } else {
        [scale, weight]
    }
}

/// Dispatch the non-SM Copy-Engine pair upload: when `batch_available`,
/// `stream > 1`, and both planes are non-zero, submit one ascending-dst 2-entry
/// raw batch (`4 -> 2` host submissions per Engram-consuming launch); otherwise
/// emit scalar uploads in the original weight-then-scale order.
#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_non_sm_pair_upload(
    stream: u64,
    batch_available: bool,
    weight_dst: u64,
    weight_src: *const u8,
    weight_bytes: usize,
    scale_dst: u64,
    scale_src: *const u8,
    scale_bytes: usize,
    mut submit_batch: impl FnMut(&[(u64, *const u8, usize)]) -> Result<()>,
    mut submit_scalar: impl FnMut(u64, *const u8, usize, &'static str) -> Result<()>,
) -> Result<()> {
    if batch_available && stream > 1 && weight_bytes > 0 && scale_bytes > 0 {
        let copies = order_mailbox_plane_pair(
            (weight_dst, weight_src, weight_bytes),
            (scale_dst, scale_src, scale_bytes),
        );
        return submit_batch(&copies);
    }
    if weight_bytes > 0 {
        submit_scalar(weight_dst, weight_src, weight_bytes, "weight")?;
    }
    if scale_bytes > 0 {
        submit_scalar(scale_dst, scale_src, scale_bytes, "scale")?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use super::super::{enqueue_frame_copy, FrameTransfer, MailboxGeometry};
    use super::*;

    #[derive(Debug, PartialEq, Eq)]
    enum Event {
        WaitConsumer(u64),
        WaitStaging(u64, u32),
        Batch(Vec<(u64, Vec<u8>)>),
        Scalar(&'static str, u64, Vec<u8>),
        RecordReady,
    }

    struct MockBatchTransfer {
        stream: u64,
        batch_available: bool,
        fail_upload: bool,
        events: RefCell<Vec<Event>>,
    }

    impl FrameTransfer for MockBatchTransfer {
        fn wait_consumer(&self, event: u64) -> Result<()> {
            self.events.borrow_mut().push(Event::WaitConsumer(event));
            Ok(())
        }

        fn wait_staging(&self, addr: u64, generation: u32) -> Result<()> {
            self.events
                .borrow_mut()
                .push(Event::WaitStaging(addr, generation));
            Ok(())
        }

        fn upload(&self, dst: u64, src: *const u8, bytes: usize, what: &'static str) -> Result<()> {
            if self.fail_upload {
                anyhow::bail!("injected scalar upload failure");
            }
            // SAFETY: test staging buffer lives for the entire call.
            let data = unsafe { std::slice::from_raw_parts(src, bytes) }.to_vec();
            self.events
                .borrow_mut()
                .push(Event::Scalar(what, dst, data));
            Ok(())
        }

        fn upload_pair(
            &self,
            weight_dst: u64,
            weight_src: *const u8,
            weight_bytes: usize,
            scale_dst: u64,
            scale_src: *const u8,
            scale_bytes: usize,
            _scale_offset: usize,
        ) -> Result<()> {
            dispatch_non_sm_pair_upload(
                self.stream,
                self.batch_available,
                weight_dst,
                weight_src,
                weight_bytes,
                scale_dst,
                scale_src,
                scale_bytes,
                |copies| {
                    if self.fail_upload {
                        anyhow::bail!("injected batch upload failure");
                    }
                    let mut batch = Vec::with_capacity(copies.len());
                    for &(dst, ptr, len) in copies {
                        // SAFETY: test staging buffer lives for the entire call.
                        let data = unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec();
                        batch.push((dst, data));
                    }
                    self.events.borrow_mut().push(Event::Batch(batch));
                    Ok(())
                },
                |dst, src, bytes, what| self.upload(dst, src, bytes, what),
            )
        }

        fn record_ready(&self) -> Result<()> {
            self.events.borrow_mut().push(Event::RecordReady);
            Ok(())
        }
    }

    fn test_geometry(
        weight_va: u64,
        scale_va: u64,
        weight_row: usize,
        scale_row: usize,
    ) -> MailboxGeometry {
        let row_capacity = 4;
        let scale_offset = row_capacity * weight_row;
        MailboxGeometry {
            heads: 2,
            weight_row,
            scale_row,
            row_capacity,
            ring_words: 8,
            staging_bytes: scale_offset + row_capacity * scale_row,
            scale_offset,
            ring_va: 0x1000,
            weight_va,
            scale_va,
        }
    }

    #[test]
    fn non_sm_upload_pair_batches_ascending_va_and_preserves_ordering_and_fallbacks() {
        let staging: Vec<u8> = (0u8..64).collect();

        // 1. Scale VA < Weight VA: reordered to ascending VA in one 2-entry batch,
        //    strictly after wait_consumer + wait_staging and before record_ready.
        let geom_rev = test_geometry(0x9000, 0x2000, 8, 4);
        let t_batch = MockBatchTransfer {
            stream: 42,
            batch_available: true,
            fail_upload: false,
            events: RefCell::new(Vec::new()),
        };
        enqueue_frame_copy(
            &t_batch,
            0x500,
            7,
            Some(99),
            &geom_rev,
            staging.as_ptr(),
            2,
            true,
        )
        .expect("batched upload");
        assert_eq!(
            *t_batch.events.borrow(),
            vec![
                Event::WaitConsumer(99),
                Event::WaitStaging(0x500, 7),
                Event::Batch(vec![
                    (0x2000, staging[32..40].to_vec()),
                    (0x9000, staging[0..16].to_vec()),
                ]),
                Event::RecordReady,
            ]
        );

        // 2. Two independent tables emit 2 batches total (not 4 scalar submissions).
        let geom_asc = test_geometry(0x3000, 0x7000, 8, 4);
        let t_two = MockBatchTransfer {
            stream: 42,
            batch_available: true,
            fail_upload: false,
            events: RefCell::new(Vec::new()),
        };
        enqueue_frame_copy(
            &t_two,
            0x500,
            1,
            None,
            &geom_asc,
            staging.as_ptr(),
            2,
            false,
        )
        .expect("table 0");
        enqueue_frame_copy(
            &t_two,
            0x600,
            1,
            None,
            &geom_rev,
            staging.as_ptr(),
            2,
            false,
        )
        .expect("table 1");
        let batch_count = t_two
            .events
            .borrow()
            .iter()
            .filter(|e| matches!(e, Event::Batch(v) if v.len() == 2))
            .count();
        let scalar_count = t_two
            .events
            .borrow()
            .iter()
            .filter(|e| matches!(e, Event::Scalar(..)))
            .count();
        assert_eq!((batch_count, scalar_count), (2, 0));

        // 3. Batch unavailable or legacy stream (`<= 1`) falls back to scalar
        //    uploads in original weight-then-scale order.
        for (stream, avail) in [(42, false), (0, true), (1, true)] {
            let t_fb = MockBatchTransfer {
                stream,
                batch_available: avail,
                fail_upload: false,
                events: RefCell::new(Vec::new()),
            };
            enqueue_frame_copy(&t_fb, 0x500, 2, None, &geom_rev, staging.as_ptr(), 2, false)
                .expect("scalar fallback");
            assert_eq!(
                *t_fb.events.borrow(),
                vec![
                    Event::Scalar("weight", 0x9000, staging[0..16].to_vec()),
                    Event::Scalar("scale", 0x2000, staging[32..40].to_vec()),
                    Event::RecordReady,
                ]
            );
        }

        // 4. Zero-byte scale plane emits only one scalar weight upload (no 0-len batch).
        let geom_no_scale = test_geometry(0x3000, 0x7000, 8, 0);
        let t_zero = MockBatchTransfer {
            stream: 42,
            batch_available: true,
            fail_upload: false,
            events: RefCell::new(Vec::new()),
        };
        enqueue_frame_copy(
            &t_zero,
            0x500,
            3,
            None,
            &geom_no_scale,
            staging.as_ptr(),
            2,
            false,
        )
        .expect("zero scale");
        assert_eq!(
            *t_zero.events.borrow(),
            vec![
                Event::Scalar("weight", 0x3000, staging[0..16].to_vec()),
                Event::RecordReady,
            ]
        );

        // 5. Upload error prevents `record_ready()`.
        let t_err = MockBatchTransfer {
            stream: 42,
            batch_available: true,
            fail_upload: true,
            events: RefCell::new(Vec::new()),
        };
        assert!(enqueue_frame_copy(
            &t_err,
            0x500,
            4,
            Some(7),
            &geom_asc,
            staging.as_ptr(),
            2,
            true,
        )
        .is_err());
        assert!(
            !t_err.events.borrow().contains(&Event::RecordReady),
            "upload failure must never call record_ready()"
        );
    }
}
