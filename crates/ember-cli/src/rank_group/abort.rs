//! World-abort state transitions and lock-free abort queries on [`RankWorld`].

use std::sync::atomic::Ordering;
use std::sync::Arc;

use super::{installed, RankWorld};

impl RankWorld {
    pub(crate) fn abort(&self, rank: usize, reason: impl Into<String>) {
        self.record_abort(rank, None, reason.into(), true);
    }

    /// Record a world abort caused by a typed boot `ConfigRefusal` (exit 2).
    ///
    /// Wakes every sibling rank and the world front identically to
    /// [`Self::abort`], but marks `config_refusal_flag` and suppresses/disarms
    /// `Kind::Abort` so a slow sibling teardown cannot race `main`'s exit 2
    /// `[  FAIL  ] Config refusal.` report with a forced `_exit(1)`.
    pub(crate) fn abort_config_refusal(&self, rank: usize, reason: impl Into<String>) {
        self.config_refusal_flag.store(true, Ordering::Release);
        if installed().is_some_and(|world| std::ptr::eq(Arc::as_ptr(&world), self)) {
            crate::serve::shutdown::disarm_world_abort();
        }
        self.record_abort(rank, None, reason.into(), false);
    }

    /// Record a world abort caused by an admitted wave, keeping the wave
    /// beside the reason.
    ///
    /// The text stays exactly what [`Self::abort`] writes (`rank N: wave W
    /// failed: …`), so every existing log reader and test keeps matching. The
    /// structured wave is what lets `/health` and the process's last line name
    /// `wave=W` without parsing the prose.
    pub(crate) fn abort_in_wave(&self, rank: usize, wave: u64, reason: impl Into<String>) {
        self.record_abort(rank, Some(wave), reason.into(), true);
    }

    fn record_abort(&self, rank: usize, wave: Option<u64>, reason: String, arm_deadline: bool) {
        if let Ok(mut state) = self.commits.lock() {
            if state.aborted.is_none() {
                state.aborted = Some(format!("rank {rank}: {reason}"));
                state.wave = wave;
            }
            // A terminal abort dominates every wave-scoped record: a front
            // that reads after this must take the abort path, never a
            // wave-only 503. Clearing here also keeps the map bounded.
            state.waves.clear();
            self.aborted_flag.store(true, Ordering::Release);
            self.commits_cv.notify_all();
        }
        if arm_deadline
            && !self.config_refusal_flag.load(Ordering::Acquire)
            && installed().is_some_and(|world| std::ptr::eq(Arc::as_ptr(&world), self))
        {
            crate::serve::shutdown::arm_world_abort();
        }
        self.gate.abort(format!("rank {rank}: {reason}"));
        // A rank that fails while its peers wait for a step plan releases them
        // typed there too; a plan board timeout would otherwise be the only
        // exit.
        self.step_plan.abort(format!("rank {rank}: {reason}"));
        // The continuous-admission waiters have their own condvar; a rank
        // failure must wake them with the same cause instead of letting a
        // boundary block until its deadline.
        self.admission.abort(format!("rank {rank}: {reason}"));
        self.cp_relay.notify_abort();
        // Wake every other boot barrier, not only graph launches: a rank that
        // fails while a peer waits for contexts, commits or capacities must
        // produce an error there, not a timeout.
        if let Ok(_guard) = self.contexts.lock() {
            self.contexts_cv.notify_all();
        }
        if let Ok(_guard) = self.capacities.lock() {
            self.capacities_cv.notify_all();
        }
        if let Ok(_guard) = self.peer_buffers.buffers.lock() {
            self.peer_buffers.cv.notify_all();
        }
        if let Ok(_guard) = self.gather_draft_buffers.buffers.lock() {
            self.gather_draft_buffers.cv.notify_all();
        }
        if let Ok(_guard) = self.fence_buffers.buffers.lock() {
            self.fence_buffers.cv.notify_all();
        }
        // The pre-staging agreement board is a PlanBoard with its own waiters;
        // a rank that fails elsewhere must wake it with the same cause instead
        // of letting the step sit until the launch-gate deadline.
        self.stage_agreement.abort(format!("rank {rank}: {reason}"));
        self.split_verify.abort(format!("rank {rank}: {reason}"));
        self.packed_mask_boot
            .abort(format!("rank {rank}: {reason}"));
        self.dp_ep_step_board
            .abort(format!("rank {rank}: {reason}"));
        self.dp_ep_split.abort(rank, &reason);
        if let Some(dm) = self.dual_mode.get() {
            dm.abort(format!("rank {rank}: {reason}"));
        }
        if let Ok(mut epoch) = self.dp_ep_epoch.state.lock() {
            epoch.active_wave = None;
            for slot in &mut epoch.pending_joins {
                slot.clear();
            }
            self.dp_ep_epoch.active.store(false, Ordering::Release);
            self.dp_ep_epoch
                .pending_join_count
                .store(0, Ordering::Release);
            self.dp_ep_epoch.cv.notify_all();
        }
    }

    /// Lock-free check for whether this world has recorded a terminal abort.
    pub(crate) fn is_aborted(&self) -> bool {
        self.aborted_flag.load(Ordering::Acquire)
    }

    /// Lock-free check for whether this world aborted due to a runtime fault
    /// (excluding boot `ConfigRefusal` aborts, which exit 2 cleanly).
    pub(crate) fn is_runtime_aborted(&self) -> bool {
        self.is_aborted() && !self.config_refusal_flag.load(Ordering::Acquire)
    }

    pub(crate) fn abort_reason(&self) -> Option<String> {
        if !self.aborted_flag.load(Ordering::Acquire) {
            return None;
        }
        self.commits
            .lock()
            .ok()
            .and_then(|state| state.aborted.clone())
    }

    /// The first abort's admitted wave, when the failure named one.
    ///
    /// `None` for a rank death, a failed front or a watchdog abort, and for
    /// every clean world. The `/health` failed window and the process's last
    /// line publish it beside the reason.
    pub(crate) fn abort_wave(&self) -> Option<u64> {
        if !self.aborted_flag.load(Ordering::Acquire) {
            return None;
        }
        self.commits.lock().ok().and_then(|state| state.wave)
    }
}
