use super::*;

/// Own the worker until it stops using the fixture's ring and frames. Declare
/// this after its backing storage (or as the first field of a rank fixture).
/// A zero-capacity send acknowledges receipt: accepting a second job proves
/// the worker has finished publishing the preceding job.
pub(super) struct FixtureWorker {
    sender: Option<JobSender>,
    join: Option<JoinHandle<()>>,
    cancel: Arc<AtomicU64>,
}

impl FixtureWorker {
    pub(super) fn new(source: ember_core::engram::RowSource, setup: WorkerSetup) -> Self {
        let (sender, receiver) = job_channel(0);
        let cancel = Arc::new(AtomicU64::new(0));
        let generation = Arc::clone(&cancel);
        let join = thread::spawn(move || {
            worker_loop(
                source,
                setup,
                receiver,
                generation,
                Arc::new(AtomicBool::new(false)),
            )
        });
        Self {
            sender: Some(sender),
            join: Some(join),
            cancel,
        }
    }

    pub(super) fn send(&self, job: Job) {
        self.sender
            .as_ref()
            .expect("open worker")
            .send(job)
            .expect("fixture job");
    }

    pub(super) fn finish(&mut self) {
        drop(self.sender.take());
        self.join
            .take()
            .expect("running worker")
            .join()
            .expect("fixture worker");
    }
}

impl Drop for FixtureWorker {
    fn drop(&mut self) {
        if let Some(join) = self.join.take() {
            // An assertion can unwind before a mailbox is published. Cancel
            // that wait, disconnect the inbox, then join before freeing backing.
            self.cancel.fetch_add(1, Ordering::Release);
            drop(self.sender.take());
            let _ = join.join();
        }
    }
}
