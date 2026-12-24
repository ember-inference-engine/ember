//! Direct-rank transport: retain successful writes, not an approximation made
//! by rendering the logical response again. Cloned SSE writers share the same
//! capture; dropping the last writer submits the record. Unstarted admissions
//! that returned their socket for a retry must not create a second turn.
//!
//! The serving thread only moves the request body and the observed wire bytes
//! into the record. The journal writer thread destructures it, then builds the
//! same body/reply schema events as before: UTF-8 validation, the
//! status/Content-Encoding sniff and base64 never run on the serving path.

use super::wire::{
    push_envelope_head, push_headers_pairs, push_json_str, push_opt_u16, push_payload_pair,
    push_u64, push_usize,
};
use super::{response_status, wire_is_encoded, Journal, JournalWriter, Row, SCHEMA};
#[cfg(test)]
use serde::Serialize;
use std::io::{self, Write};
use std::sync::{Arc, Mutex};

#[cfg(test)]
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

#[cfg(test)]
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

    fn write(self: Box<Self>, out: &mut JournalWriter) -> io::Result<()> {
        let Self {
            ts_us,
            request_id,
            path,
            headers,
            body,
            wire,
            end,
        } = *self;
        let wire_bytes = wire.len() as u64;
        let status = response_status(&wire);
        let wire_encoded = wire_is_encoded(&wire);
        let end = end.resolve(status);
        let body_bytes = body.len();
        out.write_line_with(|buf| {
            push_envelope_head(buf, SCHEMA, ts_us, "body");
            buf.extend_from_slice(b"{\"plane\":\"direct\",\"request_id\":");
            push_json_str(buf, &request_id);
            buf.extend_from_slice(b",\"path\":");
            push_json_str(buf, &path);
            buf.extend_from_slice(b",\"method\":\"POST\",\"headers\":");
            push_headers_pairs(buf, &headers);
            push_payload_pair(buf, b",\"body\":", b",\"body_base64\":", Some(&body), false);
            buf.extend_from_slice(b",\"body_bytes\":");
            push_usize(buf, body_bytes);
            buf.extend_from_slice(b"}}");
            Ok(())
        })?;
        drop(body);
        out.write_line_with(|buf| {
            push_envelope_head(buf, SCHEMA, ts_us, "reply");
            buf.extend_from_slice(b"{\"plane\":\"direct\",\"request_id\":");
            push_json_str(buf, &request_id);
            buf.extend_from_slice(b",\"status\":");
            push_opt_u16(buf, status);
            buf.extend_from_slice(b",\"end\":");
            push_json_str(buf, end);
            buf.extend_from_slice(b",\"wire_bytes\":");
            push_u64(buf, wire_bytes);
            push_payload_pair(
                buf,
                b",\"wire\":",
                b",\"wire_base64\":",
                Some(&wire),
                wire_encoded,
            );
            buf.extend_from_slice(b"}}");
            Ok(())
        })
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
            "x-agent-replay-session",
            "x-session-id",
            "x-deepseek-harness-session-id",
        ];
        let headers = if headers.is_empty() {
            Vec::new()
        } else {
            SAFE.iter()
                .filter_map(|&key| {
                    super::super::header_value(headers, key).map(|v| (key.to_owned(), v.to_owned()))
                })
                .collect()
        };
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
            Ok(n) => {
                let slice = &buf[..*n];
                if w.wire.is_empty() && memchr::memmem::find(slice, b"text/event-stream").is_some()
                {
                    w.wire.reserve(16 * 1024);
                }
                w.wire.extend_from_slice(slice);
            }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::journal::{payload_fields, wire_fields};

    #[test]
    fn direct_record_wire_matches_serde_byte_for_byte() {
        #[derive(Serialize)]
        struct RefLine<T> {
            schema: &'static str,
            ts_us: u64,
            kind: &'static str,
            data: T,
        }
        let cases: Vec<(&[u8], &[u8], End)> = vec![
            (
                br#"{"messages":[{"role":"user","content":"hello \"world\"\n"}]}"#,
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: {\"delta\":\"ok\"}\n\n",
                End::Incomplete,
            ),
            (
                &[0xff, 0xfe, 0x00, 0x01],
                b"HTTP/1.1 500 Internal Server Error\r\nContent-Encoding: gzip\r\n\r\n\x1f\x8b\x08",
                End::Error,
            ),
            (
                b"plain body",
                b"HTTP/1.1 200 OK\r\nContent-Encoding: identity\r\n\r\npartial\xff",
                End::ClientGone,
            ),
        ];
        for (idx, (body, wire, end)) in cases.into_iter().enumerate() {
            let ts_us = 123_456_789 + idx as u64;
            let request_id = format!("req-\"id\"-{idx}");
            let path = "/v1/chat/completions".to_string();
            let headers = vec![("content-type".to_string(), "application/json".to_string())];
            let dir = std::env::temp_dir().join(format!(
                "ember-direct-wire-parity-{}-{idx}.jsonl",
                std::process::id()
            ));
            {
                let file = std::fs::File::create(&dir).unwrap();
                let mut writer = JournalWriter::new(file);
                Box::new(Record {
                    ts_us,
                    request_id: request_id.clone(),
                    path: path.clone(),
                    headers: headers.clone(),
                    body: body.to_vec(),
                    wire: wire.to_vec(),
                    end,
                })
                .write(&mut writer)
                .unwrap();
                writer.flush().unwrap();
            }
            let got = std::fs::read(&dir).unwrap();
            let _ = std::fs::remove_file(&dir);

            let (status, wire_text, wire_base64, wire_bytes) = wire_fields(wire.to_vec());
            let end_str = end.resolve(status);
            let (body_text, body_base64) = payload_fields(Some(body.to_vec()), false);
            let mut expected = serde_json::to_vec(&RefLine {
                schema: SCHEMA,
                ts_us,
                kind: "body",
                data: Body {
                    plane: "direct",
                    request_id: request_id.clone(),
                    path,
                    method: "POST",
                    headers,
                    body: body_text,
                    body_base64,
                    body_bytes: body.len(),
                },
            })
            .unwrap();
            expected.push(b'\n');
            expected.extend_from_slice(
                &serde_json::to_vec(&RefLine {
                    schema: SCHEMA,
                    ts_us,
                    kind: "reply",
                    data: Reply {
                        plane: "direct",
                        request_id,
                        status,
                        end: end_str,
                        wire_bytes,
                        wire: wire_text,
                        wire_base64,
                    },
                })
                .unwrap(),
            );
            expected.push(b'\n');
            assert_eq!(got, expected, "direct case {idx}");
        }
    }
}
