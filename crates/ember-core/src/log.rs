//! Whole-line emission for diagnostics that share a merged stdio sink.
//!
//! `println!` and `eprintln!` use two different process-wide locks, and
//! `eprintln!` with runtime arguments issues one `write` per format piece.  When
//! a driver redirects `stderr` onto `stdout` (the M3R harness does:
//! `Popen(..., stdout=PIPE, stderr=STDOUT)`), a stdout line can therefore land
//! inside an unfinished stderr line.  The M3R trace parser is line-anchored, so
//! that silently drops a real `[ batch ] enqueue offset_us ...` record.
//!
//! This module is the serving path's single writer: it formats the complete line
//! first, then takes one process-wide lock and writes the whole line (including
//! its newline) with one `write_all`.  A line can no longer be torn or prefixed
//! by another line, and a missing line still stays missing instead of being
//! guessed by a parser.

use std::fmt;
use std::io::Write;
use std::sync::Mutex;

/// Which standard stream a whole line belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stream {
    Out,
    Err,
}

static LINE_LOCK: Mutex<()> = Mutex::new(());

/// Emit one complete line on `stream`.
///
/// The formatted text is built before the lock is taken: `Display`
/// implementations never run inside the critical section, and a nested log call
/// cannot deadlock.  A write error (for example a closed log pipe) is ignored:
/// losing a diagnostic must not abort a request, and the gate's trace-count
/// precondition already fails a run whose enqueue lines are missing.
pub fn line(stream: Stream, args: fmt::Arguments<'_>) {
    let mut text = args.to_string();
    text.push('\n');
    let _guard = LINE_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    match stream {
        Stream::Out => {
            let mut out = std::io::stdout().lock();
            let _ = out.write_all(text.as_bytes());
            let _ = out.flush();
        }
        Stream::Err => {
            let mut err = std::io::stderr().lock();
            let _ = err.write_all(text.as_bytes());
            let _ = err.flush();
        }
    }
}
