//! Private, append-only generation history. Only the serving leader owns a writer.
//! The queue transfers owned request payloads or blocks of observations; it does
//! not render JSON, touch disk, or discard an older request to admit a newer one.

use anyhow::{ensure, Context, Result};
#[cfg(test)]
use base64::Engine as _;
use serde::Serialize;
use std::fs::{DirBuilder, File, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::thread::JoinHandle;
use std::time::{SystemTime, UNIX_EPOCH};

// A retiring C32 wave can publish four independent rows per lane (body,
// reply, engine summary and cache), followed by a round block. Allow the
// writer to drain that burst without putting disk latency on the last lane.
const QUEUE: usize = 32 * 4 + 1;
const DAY_US: u64 = 86_400_000_000;
pub(crate) const SCHEMA: &str = "ember-serve-journal/1";
const JOURNAL_FLUSH_THRESHOLD: usize = 256 * 1024;
const JOURNAL_INIT_BUF_CAPACITY: usize = JOURNAL_FLUSH_THRESHOLD + 64 * 1024;
const MAX_RETAINED_BUF: usize = 4 * 1024 * 1024;

/// Writer-thread output sink pairing a segment `File` with one reusable byte
/// buffer so rows serialize directly into the write buffer and flush to disk
/// without an intermediate `BufWriter` copy.
pub(crate) struct JournalWriter {
    file: File,
    buf: Vec<u8>,
}

impl JournalWriter {
    pub(crate) fn new(file: File) -> Self {
        Self {
            file,
            buf: Vec::with_capacity(JOURNAL_INIT_BUF_CAPACITY),
        }
    }

    fn replace_file(&mut self, file: File) {
        self.file = file;
    }

    pub(crate) fn flush(&mut self) -> io::Result<()> {
        if !self.buf.is_empty() {
            let res = self.file.write_all(&self.buf);
            self.buf.clear();
            if self.buf.capacity() > MAX_RETAINED_BUF {
                self.buf = Vec::with_capacity(JOURNAL_INIT_BUF_CAPACITY);
            }
            res?;
        }
        Ok(())
    }

    /// Format one complete JSON line directly into the write buffer via
    /// `build` (which must end without a trailing newline), append `\n`, and
    /// flush to disk once the buffer reaches `JOURNAL_FLUSH_THRESHOLD`.
    pub(crate) fn write_line_with(
        &mut self,
        build: impl FnOnce(&mut Vec<u8>) -> io::Result<()>,
    ) -> io::Result<()> {
        let start = self.buf.len();
        if let Err(err) = build(&mut self.buf) {
            self.buf.truncate(start);
            return Err(err);
        }
        self.buf.push(b'\n');
        if self.buf.len() >= JOURNAL_FLUSH_THRESHOLD {
            self.flush()?;
        }
        Ok(())
    }
}

impl Drop for JournalWriter {
    fn drop(&mut self) {
        let _ = self.flush();
    }
}

/// The body fields exactly as the journal schema stores them. This runs on the
/// writer thread from the record's owned bytes: the serving thread only moves
/// the payload. A client Content-Encoding forces base64; otherwise valid UTF-8
/// is text and any other byte sequence is base64, never lossy replacement.
#[cfg(test)]
pub(crate) fn payload_fields(
    body: Option<Vec<u8>>,
    force_base64: bool,
) -> (Option<String>, Option<String>) {
    let Some(bytes) = body else {
        return (None, None);
    };
    if force_base64 {
        return (None, Some(base64_text(&bytes)));
    }
    match String::from_utf8(bytes) {
        Ok(text) => (Some(text), None),
        Err(error) => (None, Some(base64_text(error.as_bytes()))),
    }
}

/// Reply wire bytes: status line, Content-Encoding and UTF-8/base64 all read
/// once, on the writer thread.
#[cfg(test)]
pub(crate) fn wire_fields(wire: Vec<u8>) -> (Option<u16>, Option<String>, Option<String>, u64) {
    let len = wire.len() as u64;
    let status = response_status(&wire);
    let force_base64 = wire_is_encoded(&wire);
    let (text, base64) = payload_fields(Some(wire), force_base64);
    (status, text, base64, len)
}

#[cfg(test)]
fn base64_text(bytes: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

pub(crate) fn response_status(wire: &[u8]) -> Option<u16> {
    let end = memchr::memchr(b'\n', wire).unwrap_or(wire.len());
    let line = std::str::from_utf8(&wire[..end]).ok()?;
    let mut parts = line.split_whitespace();
    let _version = parts.next()?;
    parts.next()?.parse().ok()
}

pub(crate) fn wire_is_encoded(wire: &[u8]) -> bool {
    let end = memchr::memmem::find(wire, b"\r\n\r\n").unwrap_or(wire.len());
    let Ok(head) = std::str::from_utf8(&wire[..end]) else {
        return false;
    };
    head.lines().any(|line| {
        let Some((name, value)) = line.split_once(':') else {
            return false;
        };
        name.trim().eq_ignore_ascii_case("content-encoding")
            && !value.trim().eq_ignore_ascii_case("identity")
    })
}

fn now_us() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_micros() as u64
}

fn state_home() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("XDG_STATE_HOME").map(PathBuf::from) {
        if path.is_absolute() {
            return Ok(path);
        }
    }
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .context("request journal needs an absolute HOME or XDG_STATE_HOME on local disk")?;
    Ok(home.join(".local/state"))
}

fn private_directory(parent: &Path) -> Result<PathBuf> {
    DirBuilder::new()
        .mode(0o700)
        .recursive(true)
        .create(parent)?;
    let meta = parent.metadata()?;
    // SAFETY: geteuid has no preconditions and reads only the process identity.
    let uid = unsafe { libc::geteuid() };
    ensure!(
        meta.uid() == uid && meta.mode() & 0o022 == 0,
        "insecure request journal parent: {}",
        parent.display()
    );
    let dir = parent.join("ember-request-records");
    match DirBuilder::new().mode(0o700).create(&dir) {
        Ok(()) => (),
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => (),
        Err(e) => return Err(e.into()),
    }
    let m = dir.symlink_metadata()?;
    ensure!(
        m.is_dir() && m.uid() == uid && m.mode() & 0o077 == 0,
        "request journal directory must be private and not a symlink: {}",
        dir.display()
    );
    Ok(dir)
}

#[derive(Serialize)]
struct Line<T> {
    schema: &'static str,
    ts_us: u64,
    kind: &'static str,
    data: T,
}

/// One queue message: one or more complete JSON lines stamped by the writer.
/// A transport record can carry its body and reply in one message, so the
/// producer pays one queue operation and the writer one wakeup for the pair.
/// `write` consumes the box: the writer thread is the only owner by then, so a
/// transport record can destructure its payload, build the schema event and
/// free the bytes without a serving-thread scan or copy.
pub(crate) trait Row: Send {
    fn ts_us(&self) -> u64;
    fn write(self: Box<Self>, out: &mut JournalWriter) -> io::Result<()>;
}

impl<T: Serialize + Send> Row for Line<T> {
    fn ts_us(&self) -> u64 {
        self.ts_us
    }

    fn write(self: Box<Self>, out: &mut JournalWriter) -> io::Result<()> {
        out.write_line_with(|buf| serde_json::to_writer(buf, &*self).map_err(io::Error::other))
    }
}

/// New segment on boot and UTC day changes. Never append private content to
/// an existing inode, including after PID reuse, clock rollback or a restart.
struct Segments {
    dir: PathBuf,
    boot: String,
    day: u64,
    index: u64,
    out: JournalWriter,
}

impl Segments {
    fn create(dir: &Path, boot: &str, day: u64, index: u64) -> io::Result<File> {
        let path = dir.join(format!("{boot}-day{day}-{index}.jsonl"));
        OpenOptions::new()
            .create_new(true)
            .write(true)
            .mode(0o600)
            .open(path)
    }

    fn open(dir: PathBuf) -> io::Result<Self> {
        let us = now_us();
        let day = us / DAY_US;
        let boot = format!("{us}-{}", std::process::id());
        let out = JournalWriter::new(Self::create(&dir, &boot, day, 0)?);
        Ok(Self {
            dir,
            boot,
            day,
            index: 0,
            out,
        })
    }

    fn append(&mut self, us: u64, row: Box<dyn Row>) -> io::Result<()> {
        let day = us / DAY_US;
        if self.day != day {
            self.out.flush()?;
            self.index += 1;
            self.out
                .replace_file(Self::create(&self.dir, &self.boot, day, self.index)?);
            self.day = day;
        }
        row.write(&mut self.out)
    }
}

type Message = Box<dyn Row>;

#[derive(Debug)]
pub(crate) struct Journal {
    tx: Option<SyncSender<Message>>,
    writer: Option<JoinHandle<()>>,
    full: AtomicU64,
    blocked_us: AtomicU64,
}

impl Journal {
    pub(crate) fn open() -> Result<Self> {
        let state = state_home()?;
        let journal = Self::open_in(&state)?;
        crate::serve_log::err(format_args!(
            "[ journal ] private generation records: {}",
            state.join("ember-request-records").display()
        ));
        Ok(journal)
    }

    pub(crate) fn open_in(parent: &Path) -> Result<Self> {
        let dir = private_directory(parent)?;
        let mut segments = Segments::open(dir)?;
        let (tx, rx) = mpsc::sync_channel::<Message>(QUEUE);
        let writer = std::thread::Builder::new().name("request-journal".into()).spawn(move || {
            let mut write = || -> io::Result<()> {
                while let Ok(row) = rx.recv() {
                    segments.append(row.ts_us(), row)?;
                    for row in rx.try_iter().take(QUEUE) {
                        segments.append(row.ts_us(), row)?;
                    }
                    segments.out.flush()?;
                }
                Ok(())
            };
            if let Err(error) = write() {
                crate::serve_log::err(format_args!("[ FAIL ] request journal stopped; generation records are being lost: {error}"));
            }
        })?;
        Ok(Self {
            tx: Some(tx),
            writer: Some(writer),
            full: AtomicU64::new(0),
            blocked_us: AtomicU64::new(0),
        })
    }

    /// The producer's submission time. A paired transport row stamps both of
    /// its lines with one instant.
    pub(crate) fn submission_time_us(&self) -> u64 {
        now_us()
    }

    pub(crate) fn submit<T: Serialize + Send + 'static>(&self, kind: &'static str, data: T) {
        self.enqueue(Box::new(Line {
            schema: SCHEMA,
            ts_us: now_us(),
            kind,
            data,
        }));
    }

    /// Enqueue one writer-side row, including a paired body/reply record.
    pub(crate) fn submit_row(&self, row: Box<dyn Row>) {
        self.enqueue(row);
    }

    fn enqueue(&self, row: Box<dyn Row>) {
        // Full: apply backpressure, not silent sampling. Disconnected: the
        // writer already reported the I/O failure; keep serving clients.
        let tx = self.tx.as_ref().expect("live journal");
        if let Err(mpsc::TrySendError::Full(message)) = tx.try_send(row) {
            let start = std::time::Instant::now();
            self.full.fetch_add(1, Ordering::Relaxed);
            let _ = tx.send(message);
            self.blocked_us
                .fetch_add(start.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
    }

    /// Public counters only; no request identity, paths or content.
    pub(super) fn counters(&self) -> [(&'static str, &'static str, u64); 3] {
        [
            (
                "ember_journal_queue_full_total",
                "counter",
                self.full.load(Ordering::Relaxed),
            ),
            (
                "ember_journal_queue_wait_microseconds_total",
                "counter",
                self.blocked_us.load(Ordering::Relaxed),
            ),
            (
                "ember_journal_writer_failed",
                "gauge",
                u64::from(self.writer.as_ref().is_some_and(JoinHandle::is_finished)),
            ),
        ]
    }
}

impl Drop for Journal {
    fn drop(&mut self) {
        drop(self.tx.take());
        if self
            .writer
            .take()
            .is_some_and(|writer| writer.join().is_err())
        {
            crate::serve_log::err(format_args!("[ FAIL ] request journal writer panicked"));
        }
    }
}

pub(super) mod direct;
mod summary;
pub(crate) mod wire;

#[cfg(test)]
mod tests;
