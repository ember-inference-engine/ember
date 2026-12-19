//! One hand-off per round from the round thread to the lanes' stream writers
//! (#998 HOST TAIL).
//!
//! The round thread renders every owed lane's frames into one batch and gives
//! the whole batch to the publication thread in a single channel send
//! ([`RoundPublisher::hand_off`], `RoundSpan::Handoff`). The publication
//! thread fans the batch out: one `try_send` into each lane's bounded writer
//! queue, the per-lane wake the round thread used to pay. It never blocks on
//! a client: a full or closed queue marks that lane's writer failed, and the
//! lane's next publication on the round thread reports the hang-up and
//! cancels that lane only, exactly as a failed writer does today.
//!
//! Order: one thread delivers the batches in the order they were handed off,
//! so a lane's frames stay in round order. A seam that writes anything else
//! to a lane (a finish, a failure answer, an inline publication) first waits
//! for every batch in flight to be delivered ([`RoundPublisher::drain`]), so
//! no final or terminal byte overtakes a batched frame.
//!
//! Memory: the batch buffers come back over a return channel and are reused,
//! so a steady round allocates nothing, and at most [`BATCHES_IN_FLIGHT`]
//! batches are queued to the publication thread.

#[cfg(test)]
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, SyncSender};
use std::sync::Arc;

/// Batches queued to the publication thread behind the one it is delivering.
/// The thread never waits on a client, so a full channel means it is more
/// than a round behind; the round thread then waits for it rather than grow
/// an unbounded queue.
const BATCHES_IN_FLIGHT: usize = 2;

/// Backing transport for one lane's writer queue.
#[derive(Clone)]
pub(crate) enum LaneQueueKind {
    #[cfg(test)]
    Channel {
        tx: SyncSender<Vec<u8>>,
        failed: Arc<AtomicBool>,
    },
    Thread(Arc<super::stream::ThreadQueue>),
    #[cfg(target_os = "linux")]
    Mux(Arc<super::stream_mux::MuxQueue>),
}

/// One lane's writer queue, as the publication thread reaches it.
#[derive(Clone)]
pub(crate) struct LaneQueue {
    pub(crate) kind: LaneQueueKind,
}

impl LaneQueue {
    /// Queue one frame without waiting. A full queue is a client that cannot
    /// keep up and a closed one is a writer that left: either marks the lane's
    /// writer failed, which the lane's next publication reports. Returns `true`
    /// when a multiplexed queue needs a post-batch wakeup, appending any newly
    /// dirty slot token into `dirty_tokens` so the caller flushes
    /// `StreamMux::dirty_slots` once per round batch instead of once per lane.
    fn deliver(&self, frame: Vec<u8>, dirty_tokens: &mut Vec<u64>) -> bool {
        match &self.kind {
            #[cfg(test)]
            LaneQueueKind::Channel { tx, failed } => {
                let _ = dirty_tokens;
                if tx.try_send(frame).is_err() {
                    failed.store(true, Ordering::Release);
                }
                false
            }
            LaneQueueKind::Thread(queue) => {
                let _ = dirty_tokens;
                queue.deliver_batch(frame);
                false
            }
            #[cfg(target_os = "linux")]
            LaneQueueKind::Mux(queue) => queue.deliver_batch_into(frame, dirty_tokens),
        }
    }
}

/// One round's frames, in lane order.
type Batch = Vec<(LaneQueue, Vec<u8>)>;

/// The round thread's side of the publication thread.
#[derive(Default)]
pub(crate) struct RoundPublisher {
    /// `None` until the first batch is handed off.
    thread: Option<PublicationThread>,
    /// The batch the current render fills.
    staging: Batch,
    /// Delivered batches, emptied, ready for reuse.
    spare: Vec<Batch>,
    /// Batches handed off and not yet returned.
    in_flight: usize,
    /// Batches handed off over this publisher's life.
    #[cfg(test)]
    pub(crate) handed_off: u64,
}

struct PublicationThread {
    tx: Option<SyncSender<Batch>>,
    returned: Receiver<Batch>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl PublicationThread {
    fn spawn() -> Self {
        let (tx, rx) = std::sync::mpsc::sync_channel::<Batch>(BATCHES_IN_FLIGHT);
        let (back, returned) = std::sync::mpsc::channel::<Batch>();
        let handle = std::thread::Builder::new()
            .name("ember-publish".to_string())
            .spawn(move || {
                let mut dirty_tokens: Vec<u64> = Vec::with_capacity(64);
                for mut batch in rx {
                    dirty_tokens.clear();
                    let mut wake_mux = false;
                    for (queue, frame) in batch.drain(..) {
                        if queue.deliver(frame, &mut dirty_tokens) {
                            wake_mux = true;
                        }
                    }
                    #[cfg(target_os = "linux")]
                    if !dirty_tokens.is_empty() || wake_mux {
                        super::stream_mux::flush_dirty_and_wake(&mut dirty_tokens, wake_mux);
                    }
                    #[cfg(not(target_os = "linux"))]
                    let _ = wake_mux;
                    if back.send(batch).is_err() {
                        return;
                    }
                }
            })
            .expect("the publication thread starts");
        Self {
            tx: Some(tx),
            returned,
            handle: Some(handle),
        }
    }
}

impl Drop for PublicationThread {
    fn drop(&mut self) {
        // Closing the channel lets the thread deliver what is queued and exit;
        // a lane writer it still holds a queue clone of closes after that.
        drop(self.tx.take());
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl RoundPublisher {
    /// Add one rendered frame to this round's batch.
    pub(crate) fn stage(&mut self, queue: LaneQueue, frame: Vec<u8>) {
        if self.staging.capacity() == 0 {
            if let Some(spare) = self.spare.pop() {
                self.staging = spare;
            }
        }
        self.staging.push((queue, frame));
    }

    /// Give the round's batch to the publication thread: one channel send,
    /// whatever the number of lanes. A round that rendered nothing sends
    /// nothing.
    pub(crate) fn hand_off(&mut self) {
        if self.staging.is_empty() {
            return;
        }
        self.collect_returned();
        let thread = self.thread.get_or_insert_with(PublicationThread::spawn);
        let next = self.spare.pop().unwrap_or_default();
        let batch = std::mem::replace(&mut self.staging, next);
        let tx = thread.tx.as_ref().expect("the publication channel is open");
        match tx.send(batch) {
            Ok(()) => {
                self.in_flight += 1;
                #[cfg(test)]
                {
                    self.handed_off += 1;
                }
            }
            // The thread is gone (it only exits on a closed channel, so this
            // is a panic): deliver on this thread rather than lose frames.
            Err(std::sync::mpsc::SendError(batch)) => {
                let mut dirty_tokens: Vec<u64> = Vec::with_capacity(batch.len());
                let mut wake_mux = false;
                for (queue, frame) in batch {
                    if queue.deliver(frame, &mut dirty_tokens) {
                        wake_mux = true;
                    }
                }
                #[cfg(target_os = "linux")]
                if !dirty_tokens.is_empty() || wake_mux {
                    super::stream_mux::flush_dirty_and_wake(&mut dirty_tokens, wake_mux);
                }
                #[cfg(not(target_os = "linux"))]
                let _ = wake_mux;
            }
        }
    }

    /// Wait until every handed-off batch is in its lanes' writer queues. The
    /// publication thread never waits on a client, so this is bounded by one
    /// batch's fan-out.
    pub(crate) fn drain(&mut self) {
        while self.in_flight > 0 {
            let Some(thread) = self.thread.as_ref() else {
                self.in_flight = 0;
                return;
            };
            match thread.returned.recv() {
                Ok(batch) => {
                    self.in_flight -= 1;
                    self.spare.push(batch);
                }
                Err(_) => self.in_flight = 0,
            }
        }
    }

    /// Take back the batches the thread has finished with, without waiting.
    fn collect_returned(&mut self) {
        let Some(thread) = self.thread.as_ref() else {
            return;
        };
        while let Ok(batch) = thread.returned.try_recv() {
            self.in_flight = self.in_flight.saturating_sub(1);
            self.spare.push(batch);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lane(capacity: usize) -> (LaneQueue, Arc<AtomicBool>, Receiver<Vec<u8>>) {
        let (tx, rx) = std::sync::mpsc::sync_channel(capacity);
        let failed = Arc::new(AtomicBool::new(false));
        let queue = LaneQueue {
            kind: LaneQueueKind::Channel {
                tx,
                failed: Arc::clone(&failed),
            },
        };
        (queue, failed, rx)
    }

    #[test]
    fn a_round_of_many_lanes_is_one_send_and_keeps_each_lanes_order() {
        let mut publisher = RoundPublisher::default();
        let lanes: Vec<_> = (0..32).map(|_| lane(64)).collect();
        for round in 0..3u8 {
            for (slot, (queue, _, _)) in lanes.iter().enumerate() {
                publisher.stage(queue.clone(), vec![round, slot as u8]);
            }
            publisher.hand_off();
        }
        publisher.drain();
        assert_eq!(publisher.handed_off, 3, "one hand-off per round");
        for (slot, (_, failed, rx)) in lanes.iter().enumerate() {
            let got: Vec<Vec<u8>> = rx.try_iter().collect();
            let want: Vec<Vec<u8>> = (0..3u8).map(|round| vec![round, slot as u8]).collect();
            assert_eq!(got, want, "lane {slot}");
            assert!(!failed.load(Ordering::Acquire));
        }
    }

    #[test]
    fn a_full_queue_fails_only_its_own_lane() {
        let mut publisher = RoundPublisher::default();
        let (slow, slow_failed, slow_rx) = lane(1);
        let (fast, fast_failed, fast_rx) = lane(64);
        for round in 0..4u8 {
            publisher.stage(slow.clone(), vec![round]);
            publisher.stage(fast.clone(), vec![round]);
            publisher.hand_off();
        }
        publisher.drain();
        assert!(slow_failed.load(Ordering::Acquire), "the full lane failed");
        assert_eq!(slow_rx.try_iter().count(), 1, "only its queued frame");
        assert!(
            !fast_failed.load(Ordering::Acquire),
            "the other lane did not"
        );
        assert_eq!(fast_rx.try_iter().count(), 4);
    }

    #[test]
    fn thread_queue_round_publisher_order_isolation_and_recycle() {
        use crate::serve::stream::StreamOut;
        use std::sync::Mutex;

        const LANES: usize = 16;
        const ROUNDS: usize = 6;

        let mut outs = Vec::with_capacity(LANES);
        let mut records = Vec::with_capacity(LANES);
        let mut queues = Vec::with_capacity(LANES);
        for _ in 0..LANES {
            let rec = Arc::new(Mutex::new(Vec::<u8>::new()));
            let rec_writer = Arc::clone(&rec);
            let out = StreamOut::spawn_with(64, move |frame: &[u8]| {
                rec_writer.lock().unwrap().extend_from_slice(frame);
                Ok(())
            });
            queues.push(out.queue().expect("open thread queue"));
            outs.push(out);
            records.push(rec);
        }

        let mut publisher = RoundPublisher::default();
        for round in 0..ROUNDS {
            for (slot, (out, queue)) in outs.iter_mut().zip(&queues).enumerate() {
                let mut frame = out.frame();
                frame.extend_from_slice(format!("r{round}-s{slot};").as_bytes());
                publisher.stage(queue.clone(), frame);
            }
            publisher.hand_off();
        }
        publisher.drain();
        for out in outs {
            assert!(!out.failed(), "healthy thread queue must not fail");
            out.drain_blocking();
        }
        for (slot, rec) in records.iter().enumerate() {
            let mut want = Vec::new();
            for round in 0..ROUNDS {
                want.extend_from_slice(format!("r{round}-s{slot};").as_bytes());
            }
            assert_eq!(*rec.lock().unwrap(), want, "lane {slot} byte mismatch");
        }

        // Steady single-lane send_frame recycles buffers back to the producer
        // once the writer has drained the previous frame.
        let (ack_tx, ack_rx) = std::sync::mpsc::channel::<()>();
        let mut out = StreamOut::spawn_with(64, move |_frame: &[u8]| {
            let _ = ack_tx.send(());
            Ok(())
        });
        for _ in 0..4 {
            let mut f = out.frame();
            f.extend_from_slice(b"data: {\"id\":\"recycle\"}\n\n");
            out.send_frame(f).expect("warm recycle");
            ack_rx.recv().expect("writer consumed warm frame");
        }
        // Give the writer loop one scheduling turn to return the last batch
        // into `inner.recycle` before entering steady state.
        std::thread::sleep(std::time::Duration::from_millis(5));
        let mut reused = 0usize;
        for _ in 0..32 {
            let mut f = out.frame();
            if f.capacity() > 0 {
                reused += 1;
            }
            f.extend_from_slice(b"data: {\"id\":\"recycle\"}\n\n");
            out.send_frame(f).expect("steady recycle");
            ack_rx.recv().expect("writer consumed steady frame");
        }
        assert!(
            reused >= 24,
            "expected recycled buffers in steady state, got {reused}/32"
        );
        assert!(!out.failed());
        out.drain_blocking();

        // Writer error propagates to subsequent sends and failed().
        let mut failing = StreamOut::spawn_with(8, |_frame: &[u8]| {
            Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "synthetic peer reset",
            ))
        });
        let _ = failing.send_frame(b"first".to_vec());
        failing.wait_until_retired();
        assert!(failing.failed(), "failed writer must set failed flag");
        assert!(
            failing.send_frame(b"second".to_vec()).is_err(),
            "send after writer failure must fail"
        );
    }
}
