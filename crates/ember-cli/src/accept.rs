//! Shared permit accounting for the HTTP accept side (`docs/57` §2.2/V15,
//! `docs/65-scaling-implementation-plan.md` §1.2).
//!
//! Pure and I/O-free: the bounded poll front (`serve/front.rs`) asks for one
//! permit per accepted, still-reading socket and holds it in that socket's
//! front slot. `drop` releases it when the request is handed to the admission
//! queue or the socket closes, so the bound covers the reading fan-out, not just
//! the queue. The `--max-connections` wiring in `serve.rs` makes this the
//! production path; the unbounded variant is the diagnostics-only escape.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// The permit budget of the HTTP front.
///
/// `Unbounded` is the documented diagnostics-only escape of `docs/57` A0
/// (`--max-connections 0`): it never refuses and reports itself so the caller can
/// print a warning and label the metric. It is never a serving mode.
#[derive(Debug)]
pub(crate) enum Limit {
    Bounded(Arc<Budget>),
    Unbounded,
}

/// The shared counter behind a bounded [`Limit`]. Every thread sees the same one.
#[derive(Debug)]
pub(crate) struct Budget {
    permits: usize,
    active: AtomicUsize,
}

impl Budget {
    fn new(permits: usize) -> Self {
        Self {
            permits,
            active: AtomicUsize::new(0),
        }
    }

    /// Permits currently held, by whichever threads hold them.
    fn active(&self) -> usize {
        self.active.load(Ordering::Acquire)
    }

    /// The configured bound.
    fn permits(&self) -> usize {
        self.permits
    }
}

/// One acquired permit. `Send + 'static`, so the acceptor can move it into the
/// front slot that owns the reading socket; released exactly once, on drop.
#[derive(Debug)]
pub(crate) struct Permit {
    /// `None` for the unbounded diagnostics limit: nothing to release.
    budget: Option<Arc<Budget>>,
}

impl Drop for Permit {
    fn drop(&mut self) {
        if let Some(budget) = &self.budget {
            let previous = budget.active.fetch_sub(1, Ordering::AcqRel);
            debug_assert!(previous > 0, "permit released more than once");
        }
    }
}

impl Limit {
    /// A bounded front. `permits == 0` is a configuration error, not a silent
    /// unbounded mode (`docs/57` §2.2); `--max-connections 0` maps to
    /// [`Limit::unbounded_diagnostics`] instead.
    pub(crate) fn bounded(permits: usize) -> Result<Self, String> {
        if permits == 0 {
            return Err("--max-connections must be at least 1".into());
        }
        Ok(Self::Bounded(Arc::new(Budget::new(permits))))
    }

    /// The `--max-connections 0` diagnostics escape (`docs/57` A0): never refuses.
    pub(crate) fn unbounded_diagnostics() -> Self {
        Self::Unbounded
    }

    pub(crate) fn is_unbounded(&self) -> bool {
        matches!(self, Self::Unbounded)
    }

    /// Permits currently held. Always 0 for the unbounded limit, which holds no
    /// count.
    #[cfg(test)]
    pub(crate) fn active(&self) -> usize {
        match self {
            Self::Bounded(budget) => budget.active(),
            Self::Unbounded => 0,
        }
    }

    /// Non-blocking by construction: takes `&self`, so a caller that already holds
    /// permits can still ask for more, and `None` means "full". The accept loop
    /// must never wait here; it answers 429 instead.
    pub(crate) fn try_acquire(&self) -> Option<Permit> {
        match self {
            Self::Unbounded => Some(Permit { budget: None }),
            Self::Bounded(budget) => {
                let mut active = budget.active();
                while active < budget.permits() {
                    match budget.active.compare_exchange_weak(
                        active,
                        active + 1,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => {
                            return Some(Permit {
                                budget: Some(Arc::clone(budget)),
                            })
                        }
                        Err(current) => active = current,
                    }
                }
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::sync::Barrier;

    fn limit(permits: usize) -> Limit {
        Limit::bounded(permits).expect("permits >= 1")
    }

    fn assert_send_static<T: Send + 'static>() {}

    #[test]
    fn permits_never_exceed_the_bound() {
        let front = limit(2);
        let first = front.try_acquire().expect("first permit");
        let second = front.try_acquire().expect("second permit");
        assert!(
            front.try_acquire().is_none(),
            "a third permit must be refused while two are held"
        );
        assert_eq!(front.active(), 2, "active() must count held permits");
        drop(first);
        assert_eq!(front.active(), 1);
        assert!(front.try_acquire().is_some(), "a released permit is reused");
        drop(second);
    }

    #[test]
    fn a_released_permit_is_reusable_in_any_order() {
        let front = limit(2);
        let first = front.try_acquire().unwrap();
        let second = front.try_acquire().unwrap();
        drop(first);
        let third = front.try_acquire().expect("slot freed by the first");
        drop(second);
        let fourth = front.try_acquire().expect("slot freed by the second");
        assert_eq!(front.active(), 2);
        assert!(front.try_acquire().is_none(), "still bounded at two");
        drop(third);
        drop(fourth);
        assert_eq!(front.active(), 0);
    }

    #[test]
    fn a_dropped_permit_releases_exactly_once() {
        let front = limit(1);
        let only = front.try_acquire().unwrap();
        assert!(front.try_acquire().is_none());
        drop(only);
        let reused = front.try_acquire().expect("one release, one permit");
        assert!(
            front.try_acquire().is_none(),
            "the release must not have granted two"
        );
        drop(reused);
        assert_eq!(front.active(), 0);
    }

    #[test]
    fn permit_is_send_and_moves_to_a_thread() {
        assert_send_static::<Permit>();
        let front = limit(1);
        let permit = front.try_acquire().unwrap();
        assert_eq!(front.active(), 1);
        let worker = std::thread::spawn(move || {
            drop(permit);
        });
        worker.join().unwrap();
        assert_eq!(front.active(), 0, "the worker's drop is the release");
    }

    #[test]
    fn permit_is_send_and_moves_to_the_handler() {
        // The review's named handoff test: the permit is owned by the handler
        // thread, not borrowed from the acceptor, and its drop is the release.
        let front = std::sync::Arc::new(limit(1));
        let permit = front.try_acquire().expect("one permit");
        assert_eq!(front.active(), 1);
        let handler_front = std::sync::Arc::clone(&front);
        let (done_tx, done_rx) = mpsc::channel();
        let handler = std::thread::spawn(move || {
            assert_eq!(
                handler_front.active(),
                1,
                "the handler owns the live permit"
            );
            drop(permit);
            assert_eq!(handler_front.active(), 0, "the handler's drop releases it");
            done_tx.send(()).expect("main is waiting");
        });
        done_rx.recv().expect("handler ran");
        handler.join().expect("handler joined");
        assert_eq!(front.active(), 0);
        assert!(
            front.try_acquire().is_some(),
            "the handler's release makes the slot reusable"
        );
    }

    #[test]
    fn threaded_handoff_releases_at_the_queue_boundary() {
        // The acceptor takes the permit, hands it to the front slot, and the
        // front releases it when the request reaches the admission queue.
        let front = limit(1);
        let permit = front.try_acquire().unwrap();
        assert_eq!(front.active(), 1);
        let (to_reader, from_acceptor) = mpsc::channel::<Permit>();
        let reader = std::thread::spawn(move || {
            let permit = from_acceptor.recv().expect("permit handed off");
            assert!(permit.budget.is_some(), "the bounded permit is live");
            drop(permit);
        });
        to_reader.send(permit).expect("reader alive");
        reader.join().unwrap();
        assert_eq!(
            front.active(),
            0,
            "handoff then drop releases the single permit"
        );
        assert!(
            front.try_acquire().is_some(),
            "the acceptor may take the slot again"
        );
    }

    #[test]
    fn unbounded_diagnostics_never_refuses_and_is_labeled() {
        let front = Limit::unbounded_diagnostics();
        assert!(front.is_unbounded());
        let held: Vec<Permit> = (0..100)
            .map(|_| {
                front
                    .try_acquire()
                    .expect("the diagnostics limit never refuses")
            })
            .collect();
        assert_eq!(front.active(), 0, "unbounded holds no count");
        assert_eq!(held.len(), 100);
    }

    #[test]
    fn zero_is_diagnostics_only_not_a_silent_mode() {
        let err = Limit::bounded(0).expect_err("0 must be a configuration error");
        assert!(
            err.contains("at least 1"),
            "error names the requirement: {err}"
        );
        assert!(
            Limit::unbounded_diagnostics().is_unbounded(),
            "--max-connections 0 is the diagnostics escape, not bounded(0)"
        );
    }

    #[test]
    fn concurrent_acquires_stop_at_the_bound() {
        let front = Arc::new(limit(3));
        let start = Arc::new(Barrier::new(9));
        let (results, collected) = mpsc::channel::<bool>();
        let mut workers = Vec::new();
        for _ in 0..8 {
            let front = Arc::clone(&front);
            let start = Arc::clone(&start);
            let results = results.clone();
            workers.push(std::thread::spawn(move || {
                start.wait();
                let permit = front.try_acquire();
                results.send(permit.is_some()).unwrap();
                start.wait();
                drop(permit);
            }));
        }
        start.wait(); // release the eight contenders
        let granted = (0..8).filter(|_| collected.recv().unwrap()).count();
        assert_eq!(granted, 3, "exactly the bound is granted");
        start.wait(); // let them drop
        for worker in workers {
            worker.join().unwrap();
        }
        assert_eq!(front.active(), 0);
    }
}
