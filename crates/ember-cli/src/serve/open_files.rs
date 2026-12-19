//! The open-file budget of a `--gpus` world.
//!
//! Every lane the world front holds keeps its client socket and a cancel
//! clone of it, and on each rank one front-to-rank socket plus the rank
//! front's accepted end, all in this one process; a request still queued at
//! the front holds its client socket. A rank connect refused with `EMFILE`
//! aborts the whole world (`world_proxy::relay`), so a wide boot under the
//! common 1024 soft limit would fail at its first wide wave. The boot raises
//! the soft limit toward the hard limit before any rank starts, and warns
//! when the hard limit is still short.

/// Descriptors the world holds outside its lanes: listeners, the driver,
/// mapped package and Engram files, logs.
pub(crate) const OPEN_FILE_BASE: u64 = 1024;

/// Descriptors a world of `ranks` needs at `--max-queue max_queue`: every
/// admitted lane holds `2 + 2 * ranks`, and every queue slot one more client.
#[must_use]
pub(crate) fn open_files_needed(max_queue: usize, ranks: usize) -> u64 {
    let lane = 2 + 2 * ranks as u64;
    OPEN_FILE_BASE + max_queue as u64 * (lane + 1)
}

/// The soft limit to set, or `None` when `soft` already covers `needed` or
/// the hard limit leaves no room above it.
#[must_use]
pub(crate) fn soft_limit_target(soft: u64, hard: u64, needed: u64) -> Option<u64> {
    if soft >= needed {
        return None;
    }
    let target = needed.min(hard);
    (target > soft).then_some(target)
}

/// Raise `RLIMIT_NOFILE` for a world of `ranks` at `--max-queue max_queue`.
///
/// Never fails the boot: a refused call or a short hard limit is a warning
/// naming what the operator must raise.
#[cfg(unix)]
pub(crate) fn ensure_open_files(max_queue: usize, ranks: usize) {
    let needed = open_files_needed(max_queue, ranks);
    let mut limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: `limit` is a valid out-pointer for `getrlimit`.
    if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) } != 0 {
        serve_err!(
            "[  warn  ] Files.  cannot read the open-file limit: {}",
            std::io::Error::last_os_error()
        );
        return;
    }
    let hard = limit.rlim_max;
    let mut soft = limit.rlim_cur;
    if let Some(target) = soft_limit_target(soft, hard, needed) {
        limit.rlim_cur = target;
        // SAFETY: `limit` is an initialised `rlimit` with `rlim_cur <= rlim_max`.
        if unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &limit) } != 0 {
            serve_err!(
                "[  warn  ] Files.  cannot raise the open-file limit {soft} -> {target}: {}",
                std::io::Error::last_os_error()
            );
        } else {
            serve_out!(
                "[    OK    ] Files.  open-file limit {soft} -> {target} for --max-queue {max_queue} on {ranks} rank(s)"
            );
            soft = target;
        }
    }
    if soft < needed {
        serve_err!(
            "[  warn  ] Files.  open-file limit {soft} (hard {hard}) is below the {needed} --max-queue {max_queue} on {ranks} rank(s) needs; a wide wave can fail to reach a rank and abort the world (raise ulimit -Hn)"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_c512_world_needs_more_than_the_common_soft_limit() {
        assert_eq!(open_files_needed(64, 4), 1024 + 64 * 11);
        assert_eq!(open_files_needed(512, 4), 1024 + 512 * 11);
        assert_eq!(open_files_needed(16, 1), 1024 + 16 * 5);
    }

    #[test]
    fn the_soft_limit_rises_to_what_is_needed_within_the_hard_limit() {
        assert_eq!(soft_limit_target(1024, 1 << 20, 6656), Some(6656));
        assert_eq!(soft_limit_target(1024, 4096, 6656), Some(4096));
        assert_eq!(soft_limit_target(8192, 1 << 20, 6656), None);
        assert_eq!(soft_limit_target(4096, 4096, 6656), None);
        assert_eq!(soft_limit_target(1024, u64::MAX, 6656), Some(6656));
    }
}
