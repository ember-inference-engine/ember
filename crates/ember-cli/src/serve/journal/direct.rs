//! Direct-rank transport: retain successful writes, not an approximation made
//! by rendering the logical response again. Cloned SSE writers share the same
//! capture; dropping the last writer submits the record. Unstarted admissions
//! that returned their socket for a retry must not create a second turn.
//!
//! The serving thread only moves the request body and the observed wire bytes
//! into the record. The journal writer thread destructures it, then builds the
//! same body/reply schema events as before: UTF-8 validation, the
//! status/Content-Encoding sniff and base64 never run on the serving path.

use super::{payload_fields, wire_fields, write_record, Journal, Row};
use serde::Serialize;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::sync::{Arc, Mutex};

#[derive(Serialize)]
struct Body {
    plane: &'static str,
    request_id: String,
    path: String,
    method: &'static str,
    headers: Vec<(String, String)>,
    body: Option<String>,
    body_base64: Option<String>,
    body_bytes: usize,
}

#[derive(Serialize)]
struct Reply {
    plane: &'static str,
    request_id: String,
    status: Option<u16>,
    end: &'static str,
    wire_bytes: u64,
    wire: Option<String>,
    wire_base64: Option<String>,
}

/// The transport's terminal verdict before the status line is known. The
/// writer resolves it against the status it parses from the same wire bytes.
#[derive(Clone, Copy)]
enum End {
    ClientGone,
    Error,
    Incomplete,
}

impl End {
    fn resolve(self, status: Option<u16>) -> &'static str {
        match self {
            Self::ClientGone => "client_gone",
            Self::Error => "error",
            Self::Incomplete => match status {
                Some(status) if status < 400 => "finished",
                Some(_) => "error",
                None => "incomplete",
            },
        }
    }
}

/// One body and reply in one queue message: the producer pays one enqueue and
/// the writer one wakeup, and both lines share one submission timestamp.
struct Record {
    ts_us: u64,
    request_id: String,
    path: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
    wire: Vec<u8>,
    end: End,
}

impl Row for Record {
    fn ts_us(&self) -> u64 {
        self.ts_us
    }

    fn write(self: Box<Self>, out: &mut BufWriter<File>) -> io::Result<()> {
        let Self {
            ts_us,
            request_id,
            path,
            headers,
            body,
            wire,
            end,
        } = *self;
        let (status, wire, wire_base64, wire_bytes) = wire_fields(wire);
        let end = end.resolve(status);
        let body_bytes = body.len();
        let (body, body_base64) = payload_fields(Some(body), false);
        write_record(
            out,
            ts_us,
            "body",
            Body {
                plane: "direct",
                request_id: request_id.clone(),
                path,
                method: "POST",
                headers,
                body,
                body_base64,
                body_bytes,
            },
        )?;
        write_record(
            out,
            ts_us,
            "reply",
            Reply {
                plane: "direct",
                request_id,
                status,
                end,
                wire_bytes,
                wire,
                wire_base64,
            },
        )
    }
}

#[derive(Default)]
struct Writes {
    wire: Vec<u8>,
    disconnected: bool,
    error: bool,
    request_id: String,
}

pub(in crate::serve) struct Direct {
    journal: Arc<Journal>,
    path: String,
    headers: Vec<(String, String)>,
    pub(in crate::serve) body: Vec<u8>,
    writes: Mutex<Writes>,
}

impl Direct {
    pub(in crate::serve) fn new(
        journal: &Arc<Journal>,
        path: &str,
        headers: &str,
        body: Vec<u8>,
    ) -> Arc<Self> {
        const SAFE: &[&str] = &[
            "content-type",
            "content-encoding",
            "anthropic-version",
            "anthropic-beta",
            "x-session-id",
        ];
        let headers = SAFE
            .iter()
            .filter_map(|&key| {
                super::super::header_value(headers, key).map(|v| (key.to_owned(), v.to_owned()))
            })
            .collect();
        Arc::new(Self {
            journal: Arc::clone(journal),
            path: path.split('?').next().unwrap_or(path).to_owned(),
            headers,
            body,
            writes: Mutex::default(),
        })
    }

    pub(in crate::serve) fn bind(&self, id: &str) {
        id.clone_into(&mut self.writes.lock().unwrap().request_id);
    }
    pub(in crate::serve) fn failed(&self) {
        self.writes.lock().unwrap().error = true;
    }
    pub(in crate::serve) fn cut(&self) {
        self.writes.lock().unwrap().disconnected = true;
    }
    pub(in crate::serve) fn observe(&self, result: &io::Result<usize>, buf: &[u8]) {
        let mut w = self.writes.lock().unwrap();
        match result {
            Ok(n) => w.wire.extend_from_slice(&buf[..*n]),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => (),
            Err(_) => w.disconnected = true,
        }
    }
}

impl Drop for Direct {
    fn drop(&mut self) {
        let w = self.writes.get_mut().unwrap();
        if w.wire.is_empty() && !w.disconnected && !w.error {
            return;
        }
        let end = if w.disconnected {
            End::ClientGone
        } else if w.error {
            End::Error
        } else {
            End::Incomplete
        };
        let request_id = if w.request_id.is_empty() {
            format!("direct-{}", super::super::direct_mint().1)
        } else {
            std::mem::take(&mut w.request_id)
        };
        self.journal.submit_row(Box::new(Record {
            ts_us: self.journal.submission_time_us(),
            request_id,
            path: std::mem::take(&mut self.path),
            headers: std::mem::take(&mut self.headers),
            body: std::mem::take(&mut self.body),
            wire: std::mem::take(&mut w.wire),
            end,
        }));
    }
}

pub(in crate::serve) struct Writer<W> {
    pub(in crate::serve) socket: W,
    pub(in crate::serve) capture: Option<Arc<Direct>>,
}
impl<W: Write> Write for Writer<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let result = self.socket.write(buf);
        if let Some(capture) = &self.capture {
            capture.observe(&result, buf);
        }
        result
    }
    fn flush(&mut self) -> io::Result<()> {
        self.socket.flush()
    }
}
