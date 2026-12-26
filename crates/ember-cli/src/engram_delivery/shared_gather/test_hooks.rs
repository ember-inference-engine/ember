//! Test-only rendezvous and abort-propagation hooks for [`super::TableCoalescer`].

use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use super::TableCoalescer;

pub(super) const TEST_HOOK_TIMEOUT: Duration = Duration::from_secs(10);

struct BarrierState {
    arrived: usize,
    aborted_reason: Option<String>,
}

pub(super) struct BoundedBarrier {
    parties: usize,
    state: Mutex<BarrierState>,
    cv: Condvar,
}

impl BoundedBarrier {
    pub(super) fn new(parties: usize) -> Self {
        assert!(parties > 0, "BoundedBarrier requires parties > 0");
        Self {
            parties,
            state: Mutex::new(BarrierState {
                arrived: 0,
                aborted_reason: None,
            }),
            cv: Condvar::new(),
        }
    }

    pub(super) fn wait(&self, label: &str) {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(reason) = st.aborted_reason.as_deref() {
            panic!("test rendezvous `{label}` aborted before arrival: {reason}");
        }
        st.arrived += 1;
        assert!(
            st.arrived <= self.parties,
            "test rendezvous `{label}` received extra waiter ({}/{})",
            st.arrived,
            self.parties
        );
        if st.arrived == self.parties {
            self.cv.notify_all();
            return;
        }
        let deadline = Instant::now() + TEST_HOOK_TIMEOUT;
        while st.arrived < self.parties && st.aborted_reason.is_none() {
            let rem = deadline.saturating_duration_since(Instant::now());
            assert!(
                !rem.is_zero(),
                "timed out after {:?} waiting on test rendezvous `{label}` ({}/{} arrived)",
                TEST_HOOK_TIMEOUT,
                st.arrived,
                self.parties
            );
            let (next, _) = self
                .cv
                .wait_timeout(st, rem)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            st = next;
        }
        if let Some(reason) = st.aborted_reason.as_deref() {
            panic!("test rendezvous `{label}` aborted while waiting: {reason}");
        }
    }

    pub(super) fn abort(&self, reason: impl Into<String>) {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if st.aborted_reason.is_none() {
            st.aborted_reason = Some(reason.into());
        }
        self.cv.notify_all();
    }

    pub(super) fn aborted_reason(&self) -> Option<String> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .aborted_reason
            .clone()
    }
}

struct SignalState {
    signaled: bool,
    aborted_reason: Option<String>,
}

pub(super) struct BoundedSignal {
    state: Mutex<SignalState>,
    cv: Condvar,
}

impl BoundedSignal {
    pub(super) fn new() -> Self {
        Self {
            state: Mutex::new(SignalState {
                signaled: false,
                aborted_reason: None,
            }),
            cv: Condvar::new(),
        }
    }

    pub(super) fn signal(&self) {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.signaled = true;
        self.cv.notify_all();
    }

    pub(super) fn abort(&self, reason: impl Into<String>) {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if st.aborted_reason.is_none() {
            st.aborted_reason = Some(reason.into());
        }
        self.cv.notify_all();
    }

    pub(super) fn wait(&self, label: &str) {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let deadline = Instant::now() + TEST_HOOK_TIMEOUT;
        while !st.signaled && st.aborted_reason.is_none() {
            let rem = deadline.saturating_duration_since(Instant::now());
            assert!(
                !rem.is_zero(),
                "timed out after {:?} waiting on test signal `{label}`",
                TEST_HOOK_TIMEOUT
            );
            let (next, _) = self
                .cv
                .wait_timeout(st, rem)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            st = next;
        }
        if let Some(reason) = st.aborted_reason.as_deref() {
            panic!("test signal `{label}` aborted: {reason}");
        }
    }

    pub(super) fn status(&self) -> (bool, Option<String>) {
        let st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (st.signaled, st.aborted_reason.clone())
    }
}

#[derive(Default)]
pub(super) struct WindowTestHooks {
    /// Deterministic rendezvous between leader (right before `publish_window_ids`)
    /// and followers (right after joining `JoinRole::Follower`).
    pub(super) join_before_publish: Option<Arc<BoundedBarrier>>,
    /// Fired by the leader strictly after completing chunk 0 of the `!has_peers`
    /// solo probe and before calling `try_close_if_solo()`, waking skewed
    /// followers strictly inside the solo-probe window.
    pub(super) solo_probe_ready: Option<Arc<BoundedSignal>>,
    /// Deterministic rendezvous between leader (right before `try_close_if_solo()`
    /// inside `!has_peers`) and skewed followers (right after joining).
    pub(super) solo_probe_join: Option<Arc<BoundedBarrier>>,
}

impl WindowTestHooks {
    pub(super) fn abort_join_before_publish(&self, reason: &str) {
        if let Some(b) = &self.join_before_publish {
            b.abort(reason);
        }
    }

    pub(super) fn abort_solo_probe(&self, reason: &str) {
        if let Some(s) = &self.solo_probe_ready {
            s.abort(reason);
        }
        if let Some(b) = &self.solo_probe_join {
            b.abort(reason);
        }
    }
}

/// RAII drop guard that aborts armed test hooks if the leader exits early or
/// unwinds before releasing waiting followers.
///
/// Flag-ordering invariant: the decoupled `abort_join_before_publish` and
/// `abort_solo_probe` flags rely on the leader phase order in
/// `shared_gather.rs` — `abort_join_before_publish` is cleared once the
/// join-before-publish phase completes (before `solo_probe` hooks are ever
/// consulted), so `(abort_join_before_publish = true, abort_solo_probe = false)`
/// is unreachable while a follower is parked in `solo_probe_join`. Any future
/// hook armed concurrently with `solo_probe` must keep `abort_solo_probe = true`
/// until that phase completes so followers fail fast instead of waiting out
/// `TEST_HOOK_TIMEOUT`.
pub(super) struct WindowHookGuard<'a> {
    pub(super) table: &'a TableCoalescer,
    pub(super) abort_join_before_publish: bool,
    pub(super) abort_solo_probe: bool,
}

impl Drop for WindowHookGuard<'_> {
    fn drop(&mut self) {
        if !self.abort_join_before_publish && !self.abort_solo_probe {
            return;
        }
        let exit_kind = if std::thread::panicking() {
            "panic/unwind"
        } else {
            "early return"
        };
        let hooks = self
            .table
            .test_window_hooks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if self.abort_join_before_publish {
            hooks.abort_join_before_publish(&format!(
                "leader exited ({exit_kind}) before join_before_publish completed"
            ));
        }
        if self.abort_solo_probe {
            hooks.abort_solo_probe(&format!(
                "leader exited ({exit_kind}) before solo_probe hooks completed"
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
        if let Some(s) = payload.downcast_ref::<&str>() {
            (*s).to_string()
        } else if let Some(s) = payload.downcast_ref::<String>() {
            s.clone()
        } else {
            "<non-string panic>".to_string()
        }
    }

    #[test]
    fn bounded_barrier_panics_on_extra_waiter_past_parties() {
        let barrier = Arc::new(BoundedBarrier::new(2));
        std::thread::scope(|scope| {
            let b = Arc::clone(&barrier);
            let h = scope.spawn(move || b.wait("pair"));
            barrier.wait("pair");
            h.join().unwrap();
        });
        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            barrier.wait("pair");
        }))
        .expect_err("third waiter on a 2-party BoundedBarrier must panic");
        let msg = panic_message(err);
        assert!(
            msg.contains("extra waiter (3/2)"),
            "unexpected panic: {msg}"
        );
    }

    #[test]
    fn bounded_barrier_and_signal_preserve_abort_reason_in_waiter_panic() {
        let barrier = BoundedBarrier::new(2);
        barrier.abort("rank 0 hash_fn failed: I/O error");
        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            barrier.wait("join_before_publish");
        }))
        .expect_err("aborted barrier must panic");
        let msg = panic_message(err);
        assert!(
            msg.contains("join_before_publish") && msg.contains("rank 0 hash_fn failed: I/O error"),
            "panic must carry waiter label and abort trigger: {msg}"
        );

        let signal = BoundedSignal::new();
        signal.abort("leader cancelled before chunk 0");
        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            signal.wait("solo_probe_ready");
        }))
        .expect_err("aborted signal must panic");
        let msg = panic_message(err);
        assert!(
            msg.contains("solo_probe_ready") && msg.contains("leader cancelled before chunk 0"),
            "panic must carry waiter label and abort trigger: {msg}"
        );
    }

    #[test]
    fn window_hook_guard_abort_flags_are_independent() {
        for (abort_join, abort_solo) in [(false, false), (true, false), (false, true), (true, true)]
        {
            let table = TableCoalescer::new(1, Arc::default());
            let join = Arc::new(BoundedBarrier::new(2));
            let ready = Arc::new(BoundedSignal::new());
            let solo_join = Arc::new(BoundedBarrier::new(2));
            {
                let mut hooks = table.test_window_hooks.lock().unwrap();
                hooks.join_before_publish = Some(Arc::clone(&join));
                hooks.solo_probe_ready = Some(Arc::clone(&ready));
                hooks.solo_probe_join = Some(Arc::clone(&solo_join));
            }
            {
                let _guard = WindowHookGuard {
                    table: &table,
                    abort_join_before_publish: abort_join,
                    abort_solo_probe: abort_solo,
                };
            }
            assert_eq!(
                join.aborted_reason().is_some(),
                abort_join,
                "abort_join={abort_join} abort_solo={abort_solo}"
            );
            assert_eq!(
                ready.status().1.is_some(),
                abort_solo,
                "abort_join={abort_join} abort_solo={abort_solo}"
            );
            assert_eq!(
                solo_join.aborted_reason().is_some(),
                abort_solo,
                "abort_join={abort_join} abort_solo={abort_solo}"
            );
        }
    }
}
