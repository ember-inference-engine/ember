//! The round account's wait census (#998 "host sleeps before small PCIe
//! ops"): how often the rank thread left the CPU in one cycle, and where.
//!
//! A [`ThreadMark`] is one reading of the calling thread's context switches
//! (`getrusage(RUSAGE_THREAD)`: voluntary `ru_nvcsw`, involuntary
//! `ru_nivcsw`) and CPU time (`CLOCK_THREAD_CPUTIME_ID`). The clock reads one
//! at each cut and at the edges of the two driver waits ([`RoundSpan::Sync`]
//! and [`RoundSpan::ReadEnqueue`]): a handful of syscalls per round, and none
//! when the step timeline is off, because the clock does not exist then.
//!
//! The park counts are the barriers' own cumulative per-rank counters (the
//! launch gate, the plan and stage boards, the admission waits), read at the
//! cut and differenced against the previous cut.

use super::RoundSpan;

/// One reading of the calling thread's switches and CPU time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ThreadMark {
    nvcsw: u64,
    nivcsw: u64,
    cpu_ns: u64,
}

impl ThreadMark {
    /// The calling thread's counters now. A failed call reads 0 for its
    /// fields; a later difference saturates instead of wrapping.
    #[cfg(target_os = "linux")]
    pub(crate) fn now() -> Self {
        let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
        // SAFETY: `getrusage` writes one `libc::rusage` for RUSAGE_THREAD into
        // the zeroed buffer it is handed, and it is read only on success.
        let (nvcsw, nivcsw) =
            if unsafe { libc::getrusage(libc::RUSAGE_THREAD, usage.as_mut_ptr()) } == 0 {
                // SAFETY: the call succeeded, so the buffer is initialized.
                let usage = unsafe { usage.assume_init() };
                (
                    u64::try_from(usage.ru_nvcsw).unwrap_or(0),
                    u64::try_from(usage.ru_nivcsw).unwrap_or(0),
                )
            } else {
                (0, 0)
            };
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: `clock_gettime` writes one `timespec` for the calling
        // thread's CPU clock into `ts`.
        let cpu_ns = if unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) } == 0
        {
            u64::try_from(ts.tv_sec)
                .unwrap_or(0)
                .saturating_mul(1_000_000_000)
                .saturating_add(u64::try_from(ts.tv_nsec).unwrap_or(0))
        } else {
            0
        };
        Self {
            nvcsw,
            nivcsw,
            cpu_ns,
        }
    }

    /// No per-thread counters off Linux: every reading is zero.
    #[cfg(not(target_os = "linux"))]
    pub(crate) fn now() -> Self {
        Self::default()
    }

    /// What the thread did between `earlier` and this reading.
    pub(crate) fn since(self, earlier: Self) -> ThreadUse {
        ThreadUse {
            nvcsw: self.nvcsw.saturating_sub(earlier.nvcsw),
            nivcsw: self.nivcsw.saturating_sub(earlier.nivcsw),
            cpu_ns: self.cpu_ns.saturating_sub(earlier.cpu_ns),
        }
    }
}

/// A thread's switches and CPU time over one stretch of wall.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ThreadUse {
    /// Voluntary context switches: the thread blocked (a futex park, a sleep,
    /// a driver wait that yields the CPU).
    pub nvcsw: u64,
    /// Involuntary context switches: the scheduler took the CPU, including a
    /// `sched_yield` that handed it to another runnable thread.
    pub nivcsw: u64,
    /// CPU time the thread ran, in ns.
    pub cpu_ns: u64,
}

impl ThreadUse {
    pub(crate) fn add(self, other: Self) -> Self {
        Self {
            nvcsw: self.nvcsw.saturating_add(other.nvcsw),
            nivcsw: self.nivcsw.saturating_add(other.nivcsw),
            cpu_ns: self.cpu_ns.saturating_add(other.cpu_ns),
        }
    }

    fn write_json(&self, prefix: &str, line: &mut serde_json::Map<String, serde_json::Value>) {
        line.insert(format!("{prefix}_nvcsw"), self.nvcsw.into());
        line.insert(format!("{prefix}_nivcsw"), self.nivcsw.into());
        line.insert(
            format!("{prefix}_cpu_us"),
            ((self.cpu_ns + 500) / 1_000).into(),
        );
    }
}

/// The barriers' cumulative park counters for this rank at one instant.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Parks {
    /// Launch gate: votes and copy fences.
    pub gate: u64,
    /// The step-plan board (also the wide window's board) and the stage
    /// agreement board.
    pub board: u64,
    /// The admission protocol waits.
    pub admit: u64,
}

impl Parks {
    pub(crate) fn since(self, earlier: Self) -> Self {
        Self {
            gate: self.gate.saturating_sub(earlier.gate),
            board: self.board.saturating_sub(earlier.board),
            admit: self.admit.saturating_sub(earlier.admit),
        }
    }
}

/// One cycle's census: the whole cycle, the two driver waits, and the
/// barrier parks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RoundCensus {
    pub cycle: ThreadUse,
    pub read_enqueue: ThreadUse,
    pub sync: ThreadUse,
    pub parks: Parks,
}

impl RoundCensus {
    /// The census as `acct_*` keys on a step-timeline line.
    pub(crate) fn write_json(&self, line: &mut serde_json::Map<String, serde_json::Value>) {
        self.cycle.write_json("acct", line);
        self.read_enqueue.write_json("acct_read_enqueue", line);
        self.sync.write_json("acct_sync", line);
        line.insert("acct_gate_parks".to_string(), self.parks.gate.into());
        line.insert("acct_board_parks".to_string(), self.parks.board.into());
        line.insert("acct_admit_parks".to_string(), self.parks.admit.into());
    }
}

/// The census slot a span's switches and CPU time accumulate in, for the two
/// spans the census watches.
pub(crate) fn watched(span: RoundSpan) -> Option<usize> {
    match span {
        RoundSpan::ReadEnqueue => Some(0),
        RoundSpan::Sync => Some(1),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sleep_is_a_voluntary_switch_and_a_spin_is_cpu_time() {
        let before = ThreadMark::now();
        std::thread::sleep(std::time::Duration::from_millis(2));
        let slept = ThreadMark::now().since(before);
        assert!(slept.nvcsw >= 1, "{slept:?}");

        let before = ThreadMark::now();
        while ThreadMark::now().since(before).cpu_ns < 1_000_000 {
            std::hint::spin_loop();
        }
        assert!(ThreadMark::now().since(before).cpu_ns >= 1_000_000);
    }

    #[test]
    fn a_census_names_every_key() {
        let census = RoundCensus {
            cycle: ThreadUse {
                nvcsw: 3,
                nivcsw: 1,
                cpu_ns: 1_499,
            },
            read_enqueue: ThreadUse {
                nvcsw: 1,
                nivcsw: 0,
                cpu_ns: 500,
            },
            sync: ThreadUse {
                nvcsw: 2,
                nivcsw: 0,
                cpu_ns: 0,
            },
            parks: Parks {
                gate: 1,
                board: 2,
                admit: 0,
            },
        };
        let mut line = serde_json::Map::new();
        census.write_json(&mut line);
        let expect = [
            ("acct_nvcsw", 3),
            ("acct_nivcsw", 1),
            ("acct_cpu_us", 1),
            ("acct_read_enqueue_nvcsw", 1),
            ("acct_read_enqueue_nivcsw", 0),
            ("acct_read_enqueue_cpu_us", 1),
            ("acct_sync_nvcsw", 2),
            ("acct_sync_nivcsw", 0),
            ("acct_sync_cpu_us", 0),
            ("acct_gate_parks", 1),
            ("acct_board_parks", 2),
            ("acct_admit_parks", 0),
        ];
        assert_eq!(line.len(), expect.len());
        for (key, value) in expect {
            assert_eq!(line[key], value, "{key}");
        }
    }
}
