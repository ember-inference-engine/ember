//! World-front tests: gather windows, wave headers, stamps and protocol
//! replies.

use super::*;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::Arc;
/// One fake rank server: answers `requests` connections, replying to a
/// generation POST with `body` and to `/internal/record` with `digest`.
pub(super) fn fake_rank(body: &'static str, digest: &'static str) -> u16 {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind fake rank");
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = match stream {
                Ok(stream) => stream,
                Err(_) => continue,
            };
            let mut buf = Vec::new();
            let mut chunk = [0u8; 2048];
            let header_end = loop {
                if let Some(pos) = find_header_end(&buf) {
                    break pos;
                }
                match stream.read(&mut chunk) {
                    Ok(0) | Err(_) => break buf.len(),
                    Ok(n) => buf.extend_from_slice(&chunk[..n]),
                }
            };
            let head = String::from_utf8_lossy(&buf[..header_end.min(buf.len())]).to_string();
            let length = head
                .lines()
                .find_map(|line| {
                    let (name, value) = line.split_once(':')?;
                    name.trim()
                        .eq_ignore_ascii_case("content-length")
                        .then(|| value.trim().parse::<usize>().ok())
                        .flatten()
                })
                .unwrap_or(0);
            let mut have = buf.len().saturating_sub(header_end + 4);
            while have < length {
                match stream.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => have += n,
                }
            }
            let path = head
                .lines()
                .next()
                .and_then(|line| line.split_whitespace().nth(1))
                .unwrap_or("");
            let (status, payload) = if path == "/internal/record" {
                (
                    "200 OK",
                    format!("{{\"rank\":0,\"frame\":0,\"digest\":\"{digest}\"}}"),
                )
            } else if path.starts_with("/internal/lane") {
                // This fake rank keeps no lane witness, so a continuous
                // cohort falls back to body agreement.
                (
                    "404 Not Found",
                    "{\"error\":\"no cohort record\"}".to_string(),
                )
            } else {
                ("200 OK", body.to_string())
            };
            let response = format!(
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\n\
                     Content-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                payload.len()
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    port
}

/// A fake rank that answers every generation with one fixed status and
/// body, and every internal read with an agreeing record. Four of them
/// drive the production front over four replies the real ranks produce
/// from their own allocator state.
pub(super) fn refusal_rank(status: &'static str, body: &'static str, digest: &'static str) -> u16 {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind refusal rank");
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = match stream {
                Ok(stream) => stream,
                Err(_) => continue,
            };
            let head = read_fake_head(&mut stream);
            let path = head
                .lines()
                .next()
                .and_then(|line| line.split_whitespace().nth(1))
                .unwrap_or("");
            let payload = if path == "/internal/record" {
                format!("{{\"rank\":0,\"frame\":0,\"digest\":\"{digest}\"}}")
            } else {
                body.to_string()
            };
            let status = if path == "/internal/record" {
                "200 OK"
            } else {
                status
            };
            let response = format!(
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
                     Connection: close\r\n\r\n{payload}",
                payload.len()
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    port
}

/// A fake rank that runs the rank dispatch's untagged-cohort seam for every
/// request it receives, using the same `refuses_untagged` predicate as
/// `serve.rs`. A tagged generation is a wave lane and answers 200; an
/// untagged generation is the cohort the seam refuses; the world front's own
/// reads (`/internal/record`, `/v1/models`, `/`, `/metrics`) launch nothing
/// and are served. Counts them so a test can prove what reached the rank.
#[derive(Default)]
pub(super) struct SeamCounts {
    pub(super) generations: AtomicUsize,
    pub(super) records: AtomicUsize,
    pub(super) models: AtomicUsize,
    pub(super) refusals: AtomicUsize,
}

pub(super) fn seam_rank(digest: &'static str) -> (u16, Arc<SeamCounts>) {
    let counts = Arc::new(SeamCounts::default());
    let served = Arc::clone(&counts);
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind seam rank");
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = match stream {
                Ok(stream) => stream,
                Err(_) => continue,
            };
            let head = read_fake_head(&mut stream);
            let mut request_line = head.lines().next().unwrap_or("").split_whitespace();
            let method = request_line.next().unwrap_or("");
            let path = request_line.next().unwrap_or("");
            let tagged = ["x-ember-wave-id", "x-ember-wave-lane", "x-ember-wave-lanes"]
                .iter()
                .all(|wanted| {
                    head.lines().skip(1).any(|line| {
                        line.split_once(':').is_some_and(|(name, value)| {
                            name.trim().eq_ignore_ascii_case(wanted) && !value.trim().is_empty()
                        })
                    })
                });
            let refused = !tagged && crate::serve::refuses_untagged(2, method, path);
            let (status, payload) = if refused {
                served.refusals.fetch_add(1, Ordering::SeqCst);
                (
                    "400 Bad Request",
                    "{\"error\":{\"code\":\"untagged_cohort\"}}".to_string(),
                )
            } else if path == "/internal/record" {
                served.records.fetch_add(1, Ordering::SeqCst);
                (
                    "200 OK",
                    format!("{{\"rank\":0,\"frame\":0,\"digest\":\"{digest}\"}}"),
                )
            } else if path == "/v1/models" {
                served.models.fetch_add(1, Ordering::SeqCst);
                ("200 OK", "{\"object\":\"list\",\"data\":[]}".to_string())
            } else if method == "GET" && path == "/" {
                ("200 OK", "<html></html>".to_string())
            } else if path == "/metrics" {
                ("200 OK", "ember_requests_total 0\n".to_string())
            } else {
                served.generations.fetch_add(1, Ordering::SeqCst);
                ("200 OK", "{\"choices\":[{\"text\":\" OK\"}]}".to_string())
            };
            let response = format!(
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
                     Connection: close\r\n\r\n{payload}",
                payload.len()
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    (port, counts)
}

/// Counts for [`rows_rank`]: generation lanes, cohort witness reads, and
/// whole-table `/internal/record` reads.
#[derive(Default)]
pub(super) struct CohortCounts {
    pub(super) generations: AtomicUsize,
    pub(super) cohort_reads: AtomicUsize,
    pub(super) records: AtomicUsize,
}

/// A digest over one lane's fake committed rows, so the witness a test sees
/// is computed from the rows the rank declares, never from a constant.
pub(super) fn rows_digest(rows: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(rows.len() * 4);
    for row in rows {
        bytes.extend_from_slice(&row.to_le_bytes());
    }
    hex::encode(ember_core::crypto::sha256(&bytes))
}

/// The query value for `name` in a request path (`/x?a=b`).
pub(super) fn path_query_value<'a>(path: &'a str, name: &str) -> Option<&'a str> {
    path.split_once('?')
        .map(|(_, query)| query)
        .unwrap_or("")
        .split('&')
        .find_map(|pair| {
            let (key, value) = pair.split_once('=')?;
            (key == name).then_some(value)
        })
}

/// A fake rank the continuous witness can be read from. It answers a
/// generation with `body` (or `variant` on `differ_lane`), records the
/// front's `X-Ember-Request-Stamp` with [`rows_digest`] of the rows it says
/// it committed, and answers `/internal/lane?stamps=a,b` with one digest
/// over exactly those records. `/internal/record` answers a constant
/// `table_digest`, so a test can prove the front never uses the moving
/// whole table as a continuous cohort's witness.
pub(super) fn rows_rank(
    body: &'static str,
    variant: Option<(&'static str, usize)>,
    rows: &'static [u32],
    table_digest: &'static str,
) -> (u16, Arc<CohortCounts>) {
    rows_rank_with_exact(body, variant, rows, table_digest, true)
}

/// [`rows_rank`] with an `exact` flag, so a test can exercise the
/// body-whitelist fallback a suppressed-terminal record leaves.
pub(super) fn rows_rank_with_exact(
    body: &'static str,
    variant: Option<(&'static str, usize)>,
    rows: &'static [u32],
    table_digest: &'static str,
    exact: bool,
) -> (u16, Arc<CohortCounts>) {
    let counts = Arc::new(CohortCounts::default());
    let served = Arc::clone(&counts);
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind rows rank");
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        let mut by_stamp: std::collections::HashMap<String, String> =
            std::collections::HashMap::new();
        for stream in listener.incoming() {
            let mut stream = match stream {
                Ok(stream) => stream,
                Err(_) => continue,
            };
            let head = read_fake_head(&mut stream);
            let mut request_line = head.lines().next().unwrap_or("").split_whitespace();
            let _method = request_line.next().unwrap_or("");
            let path = request_line.next().unwrap_or("");
            let (status, payload) = if path == "/internal/record" {
                served.records.fetch_add(1, Ordering::SeqCst);
                (
                    "200 OK",
                    format!("{{\"rank\":0,\"frame\":0,\"digest\":\"{table_digest}\"}}"),
                )
            } else if path.starts_with("/internal/lane") {
                if let Some(stamps) = path_query_value(path, "stamps") {
                    served.cohort_reads.fetch_add(1, Ordering::SeqCst);
                    let stamps: Vec<&str> = if stamps.is_empty() {
                        Vec::new()
                    } else {
                        stamps.split(',').collect()
                    };
                    let records: Option<Vec<(&str, &String)>> = stamps
                        .iter()
                        .map(|stamp| by_stamp.get(*stamp).map(|digest| (*stamp, digest)))
                        .collect();
                    match records {
                        Some(records) => {
                            let mut bytes = Vec::new();
                            for (stamp, digest) in &records {
                                bytes.extend_from_slice(&(stamp.len() as u64).to_le_bytes());
                                bytes.extend_from_slice(stamp.as_bytes());
                                bytes.extend_from_slice(digest.as_bytes());
                            }
                            (
                                "200 OK",
                                serde_json::json!({
                                    "lanes": records.len(),
                                    "exact": exact,
                                    "digest": hex::encode(ember_core::crypto::sha256(&bytes)),
                                })
                                .to_string(),
                            )
                        }
                        None => (
                            "404 Not Found",
                            "{\"error\":\"no cohort record\"}".to_string(),
                        ),
                    }
                } else if let Some(stamp) = path_query_value(path, "stamp") {
                    match by_stamp.get(stamp) {
                        Some(digest) => (
                            "200 OK",
                            serde_json::json!({
                                "tokens": rows.len(),
                                "usage": rows.len(),
                                "exact": exact,
                                "digest": digest,
                            })
                            .to_string(),
                        ),
                        None => (
                            "404 Not Found",
                            "{\"error\":\"no lane record\"}".to_string(),
                        ),
                    }
                } else {
                    (
                        "404 Not Found",
                        "{\"error\":\"no lane record\"}".to_string(),
                    )
                }
            } else {
                served.generations.fetch_add(1, Ordering::SeqCst);
                if let Some(stamp) = header_of(&head, "x-ember-request-stamp") {
                    by_stamp.insert(stamp.to_string(), rows_digest(rows));
                }
                let lane = header_of(&head, "x-ember-wave-lane")
                    .and_then(|value| value.parse::<usize>().ok())
                    .unwrap_or(usize::MAX);
                let body = match variant {
                    Some((variant, differ_lane)) if lane == differ_lane => variant,
                    _ => body,
                };
                ("200 OK", body.to_string())
            };
            let response = format!(
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
                     Connection: close\r\n\r\n{payload}",
                payload.len()
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    (port, counts)
}

/// [`rows_rank`] for a relayed lane: it answers the generation with a whole
/// SSE stream and still serves the cohort witness `/internal/lane`.
pub(super) fn rows_streaming_rank(
    frames: &'static str,
    rows: &'static [u32],
    table_digest: &'static str,
) -> (u16, Arc<CohortCounts>) {
    let counts = Arc::new(CohortCounts::default());
    let served = Arc::clone(&counts);
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind rows stream rank");
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        let mut by_stamp: std::collections::HashMap<String, String> =
            std::collections::HashMap::new();
        for stream in listener.incoming() {
            let mut stream = match stream {
                Ok(stream) => stream,
                Err(_) => continue,
            };
            let head = read_fake_head(&mut stream);
            let mut request_line = head.lines().next().unwrap_or("").split_whitespace();
            let _method = request_line.next().unwrap_or("");
            let path = request_line.next().unwrap_or("");
            let response = if path == "/internal/record" {
                served.records.fetch_add(1, Ordering::SeqCst);
                let payload =
                    format!("{{\"rank\":0,\"frame\":0,\"digest\":\"{table_digest}\"}}");
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
                         Content-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                    payload.len()
                )
            } else if path.starts_with("/internal/lane") {
                let body = if let Some(stamps) = path_query_value(path, "stamps") {
                    served.cohort_reads.fetch_add(1, Ordering::SeqCst);
                    let stamps: Vec<&str> = if stamps.is_empty() {
                        Vec::new()
                    } else {
                        stamps.split(',').collect()
                    };
                    let records: Option<Vec<(&str, &String)>> = stamps
                        .iter()
                        .map(|stamp| by_stamp.get(*stamp).map(|digest| (*stamp, digest)))
                        .collect();
                    match records {
                        Some(records) => {
                            let mut bytes = Vec::new();
                            for (stamp, digest) in &records {
                                bytes.extend_from_slice(&(stamp.len() as u64).to_le_bytes());
                                bytes.extend_from_slice(stamp.as_bytes());
                                bytes.extend_from_slice(digest.as_bytes());
                            }
                            Some(
                                serde_json::json!({
                                    "lanes": records.len(),
                                    "exact": true,
                                    "digest": hex::encode(ember_core::crypto::sha256(&bytes)),
                                })
                                .to_string(),
                            )
                        }
                        None => None,
                    }
                } else {
                    path_query_value(path, "stamp")
                        .and_then(|stamp| by_stamp.get(stamp))
                        .map(|digest| {
                            serde_json::json!({
                                "tokens": rows.len(),
                                "usage": rows.len(),
                                "exact": true,
                                "digest": digest,
                            })
                            .to_string()
                        })
                };
                match body {
                    Some(body) => format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
                             Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    ),
                    None => "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\
                                 Connection: close\r\n\r\n"
                        .to_string(),
                }
            } else {
                served.generations.fetch_add(1, Ordering::SeqCst);
                if let Some(stamp) = header_of(&head, "x-ember-request-stamp") {
                    by_stamp.insert(stamp.to_string(), rows_digest(rows));
                }
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
                         Cache-Control: no-cache\r\nConnection: close\r\n\r\n{frames}"
                )
            };
            let _ = stream.write_all(response.as_bytes());
            let _ = stream.shutdown(std::net::Shutdown::Write);
        }
    });
    (port, counts)
}

/// A fake rank that answers a generation POST with a complete SSE stream
/// and counts every stream it finished writing. `/internal/record` still
/// answers JSON so the digest witness has a table to compare.
pub(super) fn streaming_rank(frames: &'static str, digest: &'static str) -> (u16, Arc<AtomicUsize>) {
    let served = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&served);
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind streaming rank");
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = match stream {
                Ok(stream) => stream,
                Err(_) => continue,
            };
            let mut buf = Vec::new();
            let mut chunk = [0u8; 2048];
            let header_end = loop {
                if let Some(pos) = find_header_end(&buf) {
                    break pos;
                }
                match stream.read(&mut chunk) {
                    Ok(0) | Err(_) => break buf.len(),
                    Ok(n) => buf.extend_from_slice(&chunk[..n]),
                }
            };
            let head = String::from_utf8_lossy(&buf[..header_end.min(buf.len())]).to_string();
            let length = head
                .lines()
                .find_map(|line| {
                    let (name, value) = line.split_once(':')?;
                    name.trim()
                        .eq_ignore_ascii_case("content-length")
                        .then(|| value.trim().parse::<usize>().ok())
                        .flatten()
                })
                .unwrap_or(0);
            let mut have = buf.len().saturating_sub(header_end + 4);
            while have < length {
                match stream.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => have += n,
                }
            }
            let path = head
                .lines()
                .next()
                .and_then(|line| line.split_whitespace().nth(1))
                .unwrap_or("");
            let record = path.starts_with("/internal/record");
            let response = if record {
                let payload = format!("{{\"rank\":0,\"frame\":0,\"digest\":\"{digest}\"}}");
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
                         Content-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                    payload.len()
                )
            } else {
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
                         Cache-Control: no-cache\r\nConnection: close\r\n\r\n{frames}"
                )
            };
            let _ = stream.write_all(response.as_bytes());
            if !record {
                counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
            let _ = stream.shutdown(std::net::Shutdown::Write);
        }
    });
    (port, served)
}

/// [`streaming_rank`] that records the `X-Ember-Request-Stamp` every lane
/// request carries. A dispatch path that forgets to stamp a cohort leaves
/// the header empty, and each rank then mints its own id - the rank-variant
/// lane identity behind the boot-1 world abort.
pub(super) fn stamping_streaming_rank(
    frames: &'static str,
    digest: &'static str,
) -> (u16, Arc<std::sync::Mutex<Vec<String>>>) {
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let recorded = Arc::clone(&seen);
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind stamping stream rank");
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = match stream {
                Ok(stream) => stream,
                Err(_) => continue,
            };
            let mut buf = Vec::new();
            let mut chunk = [0u8; 2048];
            let header_end = loop {
                if let Some(pos) = find_header_end(&buf) {
                    break pos;
                }
                match stream.read(&mut chunk) {
                    Ok(0) | Err(_) => break buf.len(),
                    Ok(n) => buf.extend_from_slice(&chunk[..n]),
                }
            };
            let head = String::from_utf8_lossy(&buf[..header_end.min(buf.len())]).to_string();
            let length = head
                .lines()
                .find_map(|line| {
                    let (name, value) = line.split_once(':')?;
                    name.trim()
                        .eq_ignore_ascii_case("content-length")
                        .then(|| value.trim().parse::<usize>().ok())
                        .flatten()
                })
                .unwrap_or(0);
            while buf.len() < header_end + 4 + length {
                match stream.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => buf.extend_from_slice(&chunk[..n]),
                }
            }
            let path = head
                .lines()
                .next()
                .and_then(|line| line.split_whitespace().nth(1))
                .unwrap_or("");
            let record = path.starts_with("/internal/record");
            let response = if record {
                let payload = format!("{{\"rank\":0,\"frame\":0,\"digest\":\"{digest}\"}}");
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
                         Content-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                    payload.len()
                )
            } else {
                recorded.lock().unwrap().push(
                    head.lines()
                        .find_map(|line| {
                            let (name, value) = line.split_once(':')?;
                            name.trim()
                                .eq_ignore_ascii_case(STAMP_HEADER)
                                .then(|| value.trim().to_string())
                        })
                        .unwrap_or_default(),
                );
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
                         Cache-Control: no-cache\r\nConnection: close\r\n\r\n{frames}"
                )
            };
            let _ = stream.write_all(response.as_bytes());
            let _ = stream.shutdown(std::net::Shutdown::Write);
        }
    });
    (port, seen)
}

/// A condvar gate for a held streaming lane: the rank writes a header and
/// the first block, then waits for the test to set the flag.
pub(super) type StreamGate = Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>;

/// A streaming rank that serves connections concurrently and can hold one
/// wave's answer until the test releases it. Every held connection signals
/// `started` once its header and first block are on the wire, so a test can
/// prove a running lane is still open while a join completes.
pub(super) fn gated_streaming_rank(
    frames: &'static str,
    digest: &'static str,
    held_wave: u64,
    gate: StreamGate,
    started: std::sync::mpsc::Sender<()>,
) -> u16 {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind gated streaming rank");
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let stream = match stream {
                Ok(stream) => stream,
                Err(_) => continue,
            };
            let gate = Arc::clone(&gate);
            let started = started.clone();
            std::thread::spawn(move || {
                serve_gated_stream(stream, frames, digest, held_wave, gate, started)
            });
        }
    });
    port
}

/// Read one fake rank request head and drain its body.
pub(super) fn read_fake_head(stream: &mut TcpStream) -> String {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 2048];
    let header_end = loop {
        if let Some(pos) = find_header_end(&buf) {
            break pos;
        }
        match stream.read(&mut chunk) {
            Ok(0) | Err(_) => break buf.len(),
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
        }
    };
    let head = String::from_utf8_lossy(&buf[..header_end.min(buf.len())]).to_string();
    let length = head
        .lines()
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.trim()
                .eq_ignore_ascii_case("content-length")
                .then(|| value.trim().parse::<usize>().ok())
                .flatten()
        })
        .unwrap_or(0);
    let mut have = buf.len().saturating_sub(header_end + 4);
    while have < length {
        match stream.read(&mut chunk) {
            Ok(0) | Err(_) => break,
            Ok(n) => have += n,
        }
    }
    head
}

/// Serve one connection of [`gated_streaming_rank`]. A request tagged with
/// `held_wave` gets its header and first SSE block, waits on the gate, and
/// then receives the rest; every other wave is answered whole.
pub(super) fn serve_gated_stream(
    mut stream: TcpStream,
    frames: &'static str,
    digest: &'static str,
    held_wave: u64,
    gate: StreamGate,
    started: std::sync::mpsc::Sender<()>,
) {
    let head = read_fake_head(&mut stream);
    let path = head
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .unwrap_or("");
    if path.starts_with("/internal/record") {
        let payload = format!("{{\"rank\":0,\"frame\":0,\"digest\":\"{digest}\"}}");
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
                 Content-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        );
        let _ = stream.write_all(response.as_bytes());
        let _ = stream.shutdown(std::net::Shutdown::Write);
        return;
    }
    let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
                      Cache-Control: no-cache\r\nConnection: close\r\n\r\n";
    let wave: u64 = header_of(&head, "x-ember-wave-id")
        .and_then(|value| value.parse().ok())
        .unwrap_or(0);
    if wave == held_wave {
        let split = frames.find("\n\n").map_or(frames.len(), |at| at + 2);
        let (first, rest) = frames.split_at(split);
        let _ = stream.write_all(header.as_bytes());
        let _ = stream.write_all(first.as_bytes());
        let _ = stream.flush();
        let _ = started.send(());
        let (lock, released) = &*gate;
        let mut open = lock.lock().expect("stream gate lock");
        // A bounded wait keeps a failed test from pinning this thread.
        let deadline = Instant::now() + Duration::from_secs(10);
        while !*open {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            let (guard, _) = released
                .wait_timeout(open, deadline - now)
                .expect("stream gate wait");
            open = guard;
        }
        let _ = stream.write_all(rest.as_bytes());
        let _ = stream.flush();
    } else {
        let response = format!("{header}{frames}");
        let _ = stream.write_all(response.as_bytes());
        let _ = stream.flush();
    }
    let _ = stream.shutdown(std::net::Shutdown::Write);
}

/// A chat-completions SSE stream: role chunk, one content delta, the stop
/// chunk, and the terminal sentinel.
pub(super) const SSE_FRAMES: &str = concat!(
    "data: {\"id\":\"chatcmpl-ember-aa\",\"object\":\"chat.completion.chunk\",\
         \"created\":1700000000,\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"}}]}\n\n",
    "data: {\"id\":\"chatcmpl-ember-aa\",\"object\":\"chat.completion.chunk\",\
         \"created\":1700000000,\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello\"}}]}\n\n",
    "data: {\"id\":\"chatcmpl-ember-aa\",\"object\":\"chat.completion.chunk\",\
         \"created\":1700000000,\"choices\":[{\"index\":0,\"delta\":{},\
         \"finish_reason\":\"stop\"}]}\n\n",
    "data: [DONE]\n\n",
);

/// The same chat stream with an unnormalised per-rank `model` value. The
/// frames' sampled text is identical, so the difference is metadata-only;
/// a started lane still must not commit on it.
pub(super) const SSE_FRAMES_MODEL: &str = concat!(
    "data: {\"id\":\"chatcmpl-ember-aa\",\"object\":\"chat.completion.chunk\",\
         \"created\":1700000000,\"model\":\"other\",\
         \"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"}}]}\n\n",
    "data: {\"id\":\"chatcmpl-ember-aa\",\"object\":\"chat.completion.chunk\",\
         \"created\":1700000000,\"model\":\"other\",\
         \"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello\"}}]}\n\n",
    "data: {\"id\":\"chatcmpl-ember-aa\",\"object\":\"chat.completion.chunk\",\
         \"created\":1700000000,\"model\":\"other\",\
         \"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
    "data: [DONE]\n\n",
);

/// A fake rank that runs the real CPU staging/sampler simulation for a
/// pending-page decode and answers with the sampled tokens. Every rank is
/// handed the same request, so the world front can require identical
/// multi-token bodies and identical completion-record digests.
pub(super) fn sampling_rank(budget: u32, eos: Vec<u32>) -> u16 {
    use sha2::{Digest, Sha256};
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind sampling rank");
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = match stream {
                Ok(stream) => stream,
                Err(_) => continue,
            };
            let mut buf = Vec::new();
            let mut chunk = [0u8; 2048];
            let header_end = loop {
                if let Some(pos) = find_header_end(&buf) {
                    break pos;
                }
                match stream.read(&mut chunk) {
                    Ok(0) | Err(_) => break buf.len(),
                    Ok(n) => buf.extend_from_slice(&chunk[..n]),
                }
            };
            let head = String::from_utf8_lossy(&buf[..header_end.min(buf.len())]).to_string();
            let length = head
                .lines()
                .find_map(|line| {
                    let (name, value) = line.split_once(':')?;
                    name.trim()
                        .eq_ignore_ascii_case("content-length")
                        .then(|| value.trim().parse::<usize>().ok())
                        .flatten()
                })
                .unwrap_or(0);
            let mut have = buf.len().saturating_sub(header_end + 4);
            while have < length {
                match stream.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => have += n,
                }
            }
            let path = head
                .lines()
                .next()
                .and_then(|line| line.split_whitespace().nth(1))
                .unwrap_or("");
            let completion =
                crate::contract_stage::pending_page_cpu::completions(budget, &eos, 1)
                    .pop()
                    .expect("one rank completion");
            let text: String = completion
                .tokens
                .iter()
                .map(|token| {
                    char::from(
                        b'a' + u8::try_from(
                            token - crate::contract_stage::pending_page_cpu::FIRST_TOKEN,
                        )
                        .expect("the simulated prefix fits a byte"),
                    )
                })
                .collect();
            let mut hash = Sha256::new();
            for token in &completion.tokens {
                hash.update(token.to_le_bytes());
            }
            let digest = format!("{:x}", hash.finalize());
            let payload = if path == "/internal/record" {
                format!("{{\"rank\":0,\"frame\":0,\"digest\":\"{digest}\"}}")
            } else {
                format!(
                    "{{\"choices\":[{{\"text\":\"{text}\",\"finish_reason\":\"{}\",\
                         \"token_ids\":{:?}}}],\"usage\":{{\"completion_tokens\":{}}}}}",
                    if completion.stopped { "stop" } else { "length" },
                    completion.tokens,
                    completion.tokens.len()
                )
            };
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
                     Connection: close\r\n\r\n{payload}",
                payload.len()
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    port
}

/// A fake rank's `enter_wave`: it refuses to answer until `expected`
/// requests have arrived across the world. A sequential forward leaves the
/// first rank waiting and answers 503 after two seconds; a concurrent one
/// meets the barrier. `expected` is the rank degree for a one-lane cohort.
pub(super) fn coordinated_rank(
    met: Arc<(std::sync::Mutex<usize>, std::sync::Condvar)>,
    expected: usize,
    body: &'static str,
) -> u16 {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind coordinated rank");
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = match stream {
                Ok(stream) => stream,
                Err(_) => continue,
            };
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            loop {
                match stream.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => buf.extend_from_slice(&chunk[..n]),
                }
                if let Some(end) = find_header_end(&buf) {
                    let head = String::from_utf8_lossy(&buf[..end]).to_string();
                    let body_len = head
                        .lines()
                        .find_map(|line| {
                            let (name, value) = line.split_once(':')?;
                            name.trim()
                                .eq_ignore_ascii_case("content-length")
                                .then(|| value.trim().parse::<usize>().ok())
                                .flatten()
                        })
                        .unwrap_or(0);
                    if buf.len() >= end + 4 + body_len {
                        break;
                    }
                }
            }
            let head = String::from_utf8_lossy(&buf).to_string();
            let path = head
                .lines()
                .next()
                .and_then(|line| line.split_whitespace().nth(1))
                .unwrap_or("");
            let (status, payload) = if path == "/internal/record" {
                (
                    "200 OK",
                    "{\"rank\":0,\"frame\":0,\"digest\":\"aa\"}".to_string(),
                )
            } else if path.starts_with("/internal/lane") {
                // This rank keeps no lane witness, so the cohort falls back
                // to body agreement; the fan-out this test measures is the
                // generation requests, not the witness read.
                (
                    "404 Not Found",
                    "{\"error\":\"no cohort record\"}".to_string(),
                )
            } else {
                let (lock, cv) = &*met;
                let mut count = lock.lock().unwrap();
                *count += 1;
                cv.notify_all();
                let (count, _) = cv
                    .wait_timeout_while(count, std::time::Duration::from_secs(2), |count| {
                        *count < expected
                    })
                    .unwrap();
                if *count >= expected {
                    ("200 OK", body.to_string())
                } else {
                    (
                        "503 Service Unavailable",
                        "{\"error\":\"peer never arrived\"}".to_string(),
                    )
                }
            };
            let response = format!(
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
                     Connection: close\r\n\r\n{payload}",
                payload.len()
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    port
}

#[test]
pub(super) fn every_rank_receives_the_request_before_a_reply_is_collected() {
    let met = Arc::new((std::sync::Mutex::new(0), std::sync::Condvar::new()));
    let ports = [
        coordinated_rank(Arc::clone(&met), 2, "{\"choices\":[{\"text\":\" OK\"}]}"),
        coordinated_rank(Arc::clone(&met), 2, "{\"choices\":[{\"text\":\" OK\"}]}"),
    ];
    let (response, world) = drive(&ports);
    let text = String::from_utf8_lossy(&response);
    assert!(text.starts_with("HTTP/1.1 200"), "{text}");
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

/// Drive `handle` over a real socket pair and return the client's response.
pub(super) fn drive(ports: &[u16]) -> (Vec<u8>, Arc<RankWorld>) {
    drive_request(ports, "/v1/completions", "{}")
}

/// Drive one request with an explicit path and body.
pub(super) fn drive_request(ports: &[u16], path: &str, body: &str) -> (Vec<u8>, Arc<RankWorld>) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind client pair");
    let address = listener.local_addr().unwrap();
    let mut client = TcpStream::connect(address).expect("connect client");
    let (server, _) = listener.accept().expect("accept client");
    let ports = ports.to_vec();
    let world = RankWorld::new(world_gpus(ports.len())).unwrap();
    let thread = {
        let world = Arc::clone(&world);
        std::thread::spawn(move || handle(server, &ports, &world))
    };
    let request = format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    client.write_all(request.as_bytes()).unwrap();
    let mut response = Vec::new();
    client
        .set_read_timeout(Some(std::time::Duration::from_secs(5)))
        .unwrap();
    let _ = client.read_to_end(&mut response);
    thread.join().unwrap().unwrap();
    (response, world)
}

/// Drive one request through the front's parsed handler against an existing
/// world, so several waves and the reads between them share one world.
pub(super) fn drive_on(
    world: &Arc<RankWorld>,
    ports: &[u16],
    method: &str,
    path: &str,
    body: &str,
) -> Vec<u8> {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind client pair");
    let address = listener.local_addr().unwrap();
    let mut client = TcpStream::connect(address).expect("connect client");
    let (server, _) = listener.accept().expect("accept client");
    let ports = ports.to_vec();
    let world = Arc::clone(world);
    let thread = std::thread::spawn(move || handle(server, &ports, &world));
    let request = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    client.write_all(request.as_bytes()).unwrap();
    let mut response = Vec::new();
    client
        .set_read_timeout(Some(std::time::Duration::from_secs(5)))
        .unwrap();
    let _ = client.read_to_end(&mut response);
    thread.join().unwrap().unwrap();
    response
}

pub(super) fn world_gpus(degree: usize) -> Vec<i32> {
    (0..degree as i32).collect()
}

/// A continuous world that has entered an initial wave and is marked live,
/// so a later cohort is classified as a join. Every rank enters from its
/// own thread: `enter_wave` blocks until the last rank arrives.
pub(super) fn running_world(ranks: usize, initial: u64) -> Arc<RankWorld> {
    let world = RankWorld::new(world_gpus(ranks)).unwrap();
    let admission = world.admission();
    admission.announce_initial(initial, 0, &[]).unwrap();
    std::thread::scope(|scope| {
        for rank in 1..ranks {
            let admission = &admission;
            scope.spawn(move || admission.enter_wave(rank, initial).unwrap());
        }
        admission.enter_wave(0, initial).unwrap();
    });
    for rank in 0..ranks {
        admission.set_live(rank, 1);
    }
    world
}

/// The two-rank case the pre-existing continuous tests use.
pub(super) fn continuous_running_world(initial: u64) -> Arc<RankWorld> {
    running_world(2, initial)
}

#[test]
pub(super) fn identical_rank_bodies_and_record_digests_publish_rank_zero() {
    let ports = [
        fake_rank("{\"choices\":[{\"text\":\" OK\"}]}", "aa"),
        fake_rank("{\"choices\":[{\"text\":\" OK\"}]}", "aa"),
    ];
    let (response, world) = drive(&ports);
    let text = String::from_utf8_lossy(&response);
    assert!(text.starts_with("HTTP/1.1 200"), "{text}");
    assert!(
        text.ends_with("{\"choices\":[{\"text\":\" OK\"}]}"),
        "{text}"
    );
    assert!(world.abort_reason().is_none());
}

///  blocker 1: a two-rank world completes several waves with
/// the front's own untagged reads between them. Every successful wave makes
/// the front read `/internal/record` on each rank (`dispatch_wave`'s record
/// witness), and `GET /v1/models`, `GET /` and `GET /metrics` are the other
/// routes it writes untagged to the rank ports. A seam that refuses every
/// untagged row aborts the world on the first cohort and answers those routes
/// 400; the rank dispatch must refuse only the untagged *generation* cohort.
#[test]
pub(super) fn a_two_rank_world_serves_the_fronts_reads_between_waves() {
    let (port0, counts0) = seam_rank("aa");
    let (port1, counts1) = seam_rank("aa");
    let ports = [port0, port1];
    let world = RankWorld::new(world_gpus(2)).unwrap();
    for wave in 0..3 {
        let sink = TestSink::default();
        let item = Incoming {
            stream: ClientStream::Sink(sink.clone()),
            request: Request {
                method: "POST".into(),
                path: "/v1/completions".into(),
                headers: Vec::new(),
                body: b"{\"prompt\":\"hello\"}".to_vec(),
                stream: false,
            },
            head_at: Instant::now(),
        };
        dispatch_wave(vec![item], &ports, &world).expect("wave dispatch");
        let text = String::from_utf8_lossy(&sink.bytes()).to_string();
        assert!(text.starts_with("HTTP/1.1 200"), "wave {wave}: {text}");
        assert!(!text.contains("untagged_cohort"), "wave {wave}: {text}");
        assert!(
            world.abort_reason().is_none(),
            "wave {wave}: {:?}",
            world.abort_reason()
        );
        // The reads the front writes to the rank ports between cohorts.
        for path in ["/v1/models", "/", "/metrics"] {
            let response = drive_on(&world, &ports, "GET", path, "");
            let text = String::from_utf8_lossy(&response).to_string();
            assert!(
                text.starts_with("HTTP/1.1 200"),
                "{path} after wave {wave}: {text}"
            );
            assert!(
                !text.contains("untagged_cohort"),
                "{path} after wave {wave}: {text}"
            );
            assert!(
                world.abort_reason().is_none(),
                "{path} after wave {wave}: {:?}",
                world.abort_reason()
            );
        }
    }
    for (rank, counts) in [counts0, counts1].iter().enumerate() {
        assert_eq!(
            counts.generations.load(Ordering::SeqCst),
            3,
            "rank {rank}: one lane per wave"
        );
        assert_eq!(
            counts.records.load(Ordering::SeqCst),
            3,
            "rank {rank}: the record witness after every wave"
        );
        assert_eq!(
            counts.models.load(Ordering::SeqCst),
            3,
            "rank {rank}: GET /v1/models between every wave"
        );
        assert_eq!(
            counts.refusals.load(Ordering::SeqCst),
            0,
            "rank {rank}: no untagged row was a cohort"
        );
    }
}

#[test]
pub(super) fn a_multi_token_pending_page_world_publishes_only_on_digest_agreement() {
    // Four same-process ranks run the real contract staging and sampler
    // simulation. Each publishes nine content tokens and a stop id; the
    // front may publish only because every body and record digest agrees.
    let eos = vec![crate::contract_stage::pending_page_cpu::FIRST_TOKEN + 9];
    let ports = [
        sampling_rank(10, eos.clone()),
        sampling_rank(10, eos.clone()),
        sampling_rank(10, eos.clone()),
        sampling_rank(10, eos),
    ];
    let (response, world) = drive(&ports);
    let text = String::from_utf8_lossy(&response);
    assert!(text.starts_with("HTTP/1.1 200"), "{text}");
    assert!(text.contains("\"text\":\"abcdefghi\""), "{text}");
    assert!(text.contains("\"finish_reason\":\"stop\""), "{text}");
    assert!(
        text.contains("\"token_ids\":[66, 67, 68, 69, 70, 71, 72, 73, 74]"),
        "{text}"
    );
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

/// A rank that produced a different multi-token completion revokes the
/// whole world's publication: the front answers 502 and no model text is
/// published, exactly as it does for a disagreeing one-token body.
#[test]
pub(super) fn a_disagreeing_multi_token_rank_publishes_no_text() {
    let eos = vec![crate::contract_stage::pending_page_cpu::FIRST_TOKEN + 9];
    let ports = [sampling_rank(10, eos.clone()), sampling_rank(10, vec![])];
    let (response, world) = drive(&ports);
    let text = String::from_utf8_lossy(&response);
    assert!(text.starts_with("HTTP/1.1 502"), "{text}");
    assert!(text.contains("rank_world_disagrees"), "{text}");
    assert!(
        !text.contains("abcdefghi"),
        "no model text may be published: {text}"
    );
    assert!(world.abort_reason().is_some());
}

#[test]
pub(super) fn per_request_ids_and_timings_do_not_disagree() {
    let rank0 = "{\"id\":\"cmpl-ember-a1\",\"object\":\"text_completion\",\
                     \"created\":1700000000,\"choices\":[{\"text\":\" OK\"}],\
                     \"usage\":{\"prompt_tokens\":1,\"completion_tokens\":2,\"total_tokens\":3},\
                     \"ember\":{\"replay_seconds\":0.25,\"cached_tokens\":0,\"snapshot_slot\":1,\
                       \"ttft_ms\":12.5,\"itl_ms\":[30.0,31.0]}}";
    let rank1 = "{\"id\":\"cmpl-ember-b2\",\"object\":\"text_completion\",\
                     \"created\":1700000001,\"choices\":[{\"text\":\" OK\"}],\
                     \"usage\":{\"prompt_tokens\":1,\"completion_tokens\":2,\"total_tokens\":3},\
                     \"ember\":{\"replay_seconds\":0.5,\"cached_tokens\":0,\"snapshot_slot\":1,\
                       \"ttft_ms\":13.5,\"itl_ms\":[33.0,34.0]}}";
    let ports = [fake_rank(rank0, "aa"), fake_rank(rank1, "aa")];
    let (response, world) = drive(&ports);
    let text = String::from_utf8_lossy(&response);
    assert!(text.starts_with("HTTP/1.1 200"), "{text}");
    assert!(text.ends_with(rank0), "rank 0's body is published: {text}");
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
    assert!(!bodies_agree(
        rank0.as_bytes(),
        rank1.replace("\" OK\"", "\" WRONG\"").as_bytes()
    ));
}

pub(super) fn leaked(body: String) -> &'static str {
    Box::leak(body.into_boxed_str())
}

/// The successful body's `ember` block carries the snapshot row and the
/// prefix decision a rank allocated for itself. The world plan owns the
/// answer, usage and cached span; it does not own those two diagnostics.
/// Four ranks whose answers agree must publish, not abort, even when those
/// local fields differ.
#[test]
pub(super) fn per_rank_admission_diagnostics_do_not_disagree() {
    let body = |snapshot: i64, reason: &str| {
        leaked(format!(
            "{{\"id\":\"cmpl-ember-a1\",\"object\":\"text_completion\",\
                 \"created\":1700000000,\"choices\":[{{\"text\":\" OK\"}}],\
                 \"usage\":{{\"prompt_tokens\":1,\"completion_tokens\":2,\"total_tokens\":3}},\
                 \"ember\":{{\"replay_seconds\":0.25,\"cached_tokens\":0,\
                 \"snapshot_slot\":{snapshot},\"ttft_ms\":12.5,\
                 \"prefix\":{{\"decision\":\"miss\",\"reason\":\"{reason}\"}}}}}}"
        ))
    };
    let ports = [
        fake_rank(body(1, "page_window"), "aa"),
        fake_rank(body(2, "identity"), "aa"),
        fake_rank(body(3, "snapshot_capacity"), "aa"),
        fake_rank(body(4, "page_window"), "aa"),
    ];
    let (response, world) = drive(&ports);
    let text = String::from_utf8_lossy(&response);
    assert!(text.starts_with("HTTP/1.1 200"), "{text}");
    assert!(
        text.contains("\"snapshot_slot\":1"),
        "rank 0's body is published: {text}"
    );
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

/// Four ranks refuse the same request for want of KV pages. Each body names
/// its own free count; the refusal is the same world fact. The front must
/// publish rank 0's 503, not abort on the local numbers.
#[test]
pub(super) fn per_rank_pool_refusal_numbers_do_not_disagree() {
    let body = |free: usize| {
        leaked(format!(
            "{{\"error\":{{\"message\":\"kv pool exhausted: the request needs 32 KV page(s), \
                 {free} are free (short by {}); wait for in-flight requests to finish, lower \
                 max_tokens, or raise the pool capacity\",\"type\":\"server_error\",\
                 \"param\":null,\"code\":\"kv_pool_exhausted\"}}}}",
            32 - free
        ))
    };
    let ports = [
        refusal_rank("503 Service Unavailable", body(31), "aa"),
        refusal_rank("503 Service Unavailable", body(30), "aa"),
        refusal_rank("503 Service Unavailable", body(29), "aa"),
        refusal_rank("503 Service Unavailable", body(28), "aa"),
    ];
    let (response, world) = drive(&ports);
    let text = String::from_utf8_lossy(&response);
    assert!(text.starts_with("HTTP/1.1 503"), "{text}");
    assert!(
        text.contains("31 are free"),
        "rank 0's body is published: {text}"
    );
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

/// The Anthropic envelope has no `error.code` and Ollama puts the message
/// under `error`; the typed text prefix is what makes both surfaces agree
/// across ranks.
#[test]
pub(super) fn non_openai_refusal_envelopes_ignore_rank_local_numbers() {
    let anthropic = |free: usize| {
        format!(
            "{{\"type\":\"error\",\"error\":{{\"type\":\"api_error\",\
                 \"message\":\"kv pool exhausted: the request needs 32 KV page(s), {free} are \
                 free (short by {}); retry after in-flight requests finish\"}}}}",
            32 - free
        )
    };
    let ollama = |page: u64| {
        format!(
            "{{\"error\":\"page tag mismatch at row 0 slot 0: page {page} expected tag 6, \
                 found 7; the row was re-leased\"}}"
        )
    };
    assert!(bodies_agree(
        anthropic(31).as_bytes(),
        anthropic(29).as_bytes()
    ));
    assert!(bodies_agree(ollama(40).as_bytes(), ollama(43).as_bytes()));
    let compose = |pinned: usize| {
        format!(
            "{{\"error\":{{\"message\":\"a hit pins {pinned} prefix page(s) but \
                 advertises 4; refusing to stage a short table\",\"type\":\"server_error\",\
                 \"param\":null,\"code\":\"restore_compose\"}}}}"
        )
    };
    assert!(bodies_agree(compose(3).as_bytes(), compose(2).as_bytes()));
    // `stream_options.include_usage` copies the whole `ember` block into
    // the final SSE frame; the same diagnostics must not split a started
    // stream (an abort, because those bytes cannot be retracted).
    let usage_frame = |snapshot: i64, reason: &str| {
        format!(
            "data: {{\"choices\":[],\"ember\":{{\"snapshot_slot\":{snapshot},\
                 \"prefix\":{{\"decision\":\"miss\",\"reason\":\"{reason}\"}}}}}}\n\n\
                 data: [DONE]\n\n"
        )
    };
    assert!(bodies_agree(
        usage_frame(1, "page_window").as_bytes(),
        usage_frame(2, "identity").as_bytes()
    ));
}

/// The page-tag failure names this rank's page id and pool tags. The typed
/// code and the launch row/slot are the world facts; four ranks that hit
/// the same ownership fault must publish one 500, not abort the world.
#[test]
pub(super) fn per_rank_page_tag_numbers_do_not_disagree() {
    let body = |page: u64, tag: u64| {
        leaked(format!(
            "{{\"error\":{{\"message\":\"page tag mismatch at row 0 slot 0: page {page} \
                 expected tag {}, found {}; the row was re-leased\",\"type\":\"server_error\",\
                 \"param\":null,\"code\":\"page_tag_mismatch\"}}}}",
            tag + 1,
            tag + 2
        ))
    };
    let ports = [
        refusal_rank("500 Internal Server Error", body(40, 5), "aa"),
        refusal_rank("500 Internal Server Error", body(41, 6), "aa"),
        refusal_rank("500 Internal Server Error", body(42, 7), "aa"),
        refusal_rank("500 Internal Server Error", body(43, 8), "aa"),
    ];
    let (response, world) = drive(&ports);
    let text = String::from_utf8_lossy(&response);
    assert!(text.starts_with("HTTP/1.1 500"), "{text}");
    assert!(
        text.contains("page 40 expected tag 6, found 7"),
        "rank 0's body is published: {text}"
    );
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

/// One rank's clock/id/duration book. Two ranks differ in every field the
/// renderers mint, exactly as the real four-rank server does.
#[derive(Clone, Copy)]
pub(super) struct Flavor {
    pub(super) id: &'static str,
    pub(super) created: u64,
    pub(super) stamp: &'static str,
    pub(super) duration: u64,
}

pub(super) const FLAVOR0: Flavor = Flavor {
    id: "aa",
    created: 1_700_000_000,
    stamp: "2026-11-12T06:00:00.000000000Z",
    duration: 111,
};
pub(super) const FLAVOR1: Flavor = Flavor {
    id: "bb",
    created: 1_700_000_001,
    stamp: "2026-11-12T06:00:01.000000000Z",
    duration: 222,
};

pub(super) fn render_frames(frames: &[crate::protocols::SseFrame]) -> Vec<u8> {
    frames
        .iter()
        .map(|frame| frame.render())
        .collect::<String>()
        .into_bytes()
}

pub(super) fn timing(flavor: Flavor) -> crate::protocols::OllamaTiming {
    crate::protocols::OllamaTiming {
        total_duration_ns: flavor.duration,
        load_duration_ns: 0,
        prompt_eval_count: 3,
        prompt_eval_cached_count: 0,
        prompt_eval_duration_ns: flavor.duration / 2,
        eval_count: 2,
        eval_duration_ns: flavor.duration / 3,
    }
}

pub(super) fn flavor_chat(flavor: Flavor, answer: &str) -> serde_json::Value {
    serde_json::json!({
        "id": format!("chatcmpl-ember-{}", flavor.id),
        "object": "chat.completion",
        "created": flavor.created,
        "model": "replay-model",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": answer,
                "tool_calls": [{
                    "id": format!("call_chatcmpl-ember-{}_0", flavor.id),
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{\"q\":1}"}
                }]
            },
            "text": answer,
            "finish_reason": "tool_calls",
            "logprobs": serde_json::Value::Null,
        }],
        "usage": crate::protocols::chat_usage(3, 2, 0, 0),
        "ember": {
            "replay_seconds": flavor.created as f64 / 1e10,
            "ttft_ms": flavor.duration,
            "itl_ms": [flavor.duration, flavor.duration + 1],
            "cached_tokens": 0,
        },
    })
}

pub(super) fn flavor_chat_frames(flavor: Flavor) -> Vec<u8> {
    render_frames(&[
        crate::protocols::SseFrame::data(serde_json::json!({
            "id": format!("chatcmpl-ember-{}", flavor.id),
            "object": "chat.completion.chunk",
            "created": flavor.created,
            "model": "replay-model",
            "choices": [{
                "index": 0,
                "delta": {"role": "assistant", "content": "hi"},
                "finish_reason": serde_json::Value::Null,
            }],
        })),
        crate::protocols::SseFrame::data(serde_json::json!({
            "id": format!("chatcmpl-ember-{}", flavor.id),
            "object": "chat.completion.chunk",
            "created": flavor.created,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        })),
        crate::protocols::SseFrame::done(),
    ])
}

/// A chat reply carrying the fields added to a response: the
/// `x-request-id` header (owned by the rank wrapper) and, when the request
/// asked, the three `return_token_ids` body fields. The measured durations
/// still differ, exactly as on a real four-rank world; the front's stamp
/// keeps the ids and clocks identical.
pub(super) fn request_id_reply(streaming: bool, flavor: Flavor) -> (&'static str, Vec<u8>) {
    let id = format!("chatcmpl-ember-{}", flavor.id);
    if streaming {
        let frames = render_frames(&[
            crate::protocols::SseFrame::data(serde_json::json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": flavor.created,
                "model": "replay-model",
                "choices": [{
                    "index": 0,
                    "delta": {"role": "assistant", "content": "hi"},
                    "token_ids": [11, 22, 33],
                }],
            })),
            crate::protocols::SseFrame::data(serde_json::json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": flavor.created,
                "model": "replay-model",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": crate::protocols::chat_usage(3, 2, 0, 0),
                "ember": {
                    "replay_seconds": flavor.duration as f64 / 1e6,
                    "ttft_ms": flavor.duration,
                    "itl_ms": [flavor.duration, flavor.duration + 1],
                    "cached_tokens": 0,
                },
                "prompt_token_ids": [1, 2, 3],
                "reused_prompt_tokens": 0,
            })),
            crate::protocols::SseFrame::done(),
        ]);
        ("text/event-stream", frames)
    } else {
        let mut value = flavor_chat(flavor, "hi");
        value["prompt_token_ids"] = serde_json::json!([1, 2, 3]);
        value["choices"][0]["token_ids"] = serde_json::json!([11, 22, 33]);
        value["reused_prompt_tokens"] = serde_json::json!(0);
        ("application/json", value.to_string().into_bytes())
    }
}

pub(super) fn flavor_completions(flavor: Flavor) -> serde_json::Value {
    crate::protocols::completions_response(
        &format!("cmpl-ember-{}", flavor.id),
        flavor.created,
        "replay-model",
        &[crate::protocols::CompletionChoice {
            index: 0,
            text: " OK".into(),
            finish_reason: Some("stop".into()),
            logprobs: serde_json::Value::Null,
        }],
        &crate::protocols::completions_usage(1, 2, 0, 0),
    )
}

pub(super) fn flavor_completions_frames(flavor: Flavor) -> Vec<u8> {
    render_frames(&[
        crate::protocols::SseFrame::data(crate::protocols::completions_chunk(
            &format!("cmpl-ember-{}", flavor.id),
            flavor.created,
            "replay-model",
            0,
            " OK",
            None,
            false,
            None,
        )),
        crate::protocols::SseFrame::done(),
    ])
}

pub(super) fn flavor_responses(flavor: Flavor, answer: &str) -> serde_json::Value {
    let id = format!("resp-ember-{}", flavor.id);
    let item = crate::protocols::responses_output_item(
        &id,
        0,
        crate::protocols::ResponsesItemStatus::Completed,
        &crate::protocols::ResponsesOutputKind::Text {
            text: answer.into(),
            logprobs: None,
        },
    );
    crate::protocols::responses_response(
        &id,
        flavor.created,
        "replay-model",
        crate::protocols::ResponsesStatus::Completed,
        &[item],
        Some(&crate::protocols::responses_usage(3, 2, 0, 0)),
        &serde_json::json!({}),
        true,
        &crate::protocols::ResponsesToolChoice::Auto,
        None,
    )
}

pub(super) fn flavor_responses_frames(flavor: Flavor) -> Vec<u8> {
    let id = format!("resp-ember-{}", flavor.id);
    let mut stream = crate::protocols::ResponsesStream::new(
        id,
        flavor.created,
        "replay-model",
        serde_json::json!({}),
        true,
        crate::protocols::ResponsesToolChoice::Auto,
    );
    let mut frames = stream.start();
    frames.extend(stream.delta("hi"));
    stream.set_text("hi");
    frames.extend(stream.finish(
        crate::protocols::ResponsesStatus::Completed,
        Some(&crate::protocols::responses_usage(3, 2, 0, 0)),
        None,
    ));
    render_frames(&frames)
}

pub(super) fn flavor_messages(flavor: Flavor) -> serde_json::Value {
    crate::protocols::messages_response(
        &format!("msg-ember-{}", flavor.id),
        "replay-model",
        "hi",
        "end_turn",
        None,
        &crate::protocols::messages_usage(3, 2, 0),
    )
}

pub(super) fn flavor_messages_frames(flavor: Flavor) -> Vec<u8> {
    let mut stream = crate::protocols::MessagesStream::new(
        format!("msg-ember-{}", flavor.id),
        "replay-model",
        3,
        0,
    );
    let mut frames = stream.start();
    frames.extend(stream.delta("hi"));
    frames.extend(stream.finish("end_turn", None, &crate::protocols::messages_usage(3, 2, 0)));
    render_frames(&frames)
}

pub(super) fn flavor_ollama_chat(flavor: Flavor) -> serde_json::Value {
    crate::protocols::ollama_chat_response(
        "replay-model",
        flavor.stamp,
        "hi",
        "stop",
        &timing(flavor),
    )
}

pub(super) fn flavor_ollama_chat_lines(flavor: Flavor) -> Vec<u8> {
    [
        crate::protocols::ollama_chat_chunk("replay-model", flavor.stamp, "hi"),
        crate::protocols::ollama_chat_done(
            "replay-model",
            flavor.stamp,
            "stop",
            &timing(flavor),
        ),
    ]
    .iter()
    .map(|line| format!("{line}\n"))
    .collect::<String>()
    .into_bytes()
}

pub(super) fn flavor_ollama_generate(flavor: Flavor) -> serde_json::Value {
    crate::protocols::ollama_generate_response(
        "replay-model",
        flavor.stamp,
        "hi",
        "stop",
        &timing(flavor),
    )
}

/// The reply one fake rank renders for a route. `streaming` is the body's
/// `stream` flag after the front's buffering rewrite; only the two relayed
/// routes ever see `true` there.
pub(super) fn flavor_reply(path: &str, streaming: bool, flavor: Flavor) -> (&'static str, Vec<u8>) {
    let json = |value: serde_json::Value| ("application/json", value.to_string().into_bytes());
    match path {
        "/v1/chat/completions" if streaming => {
            ("text/event-stream", flavor_chat_frames(flavor))
        }
        "/v1/chat/completions" => json(flavor_chat(flavor, "hi")),
        "/v1/completions" if streaming => {
            ("text/event-stream", flavor_completions_frames(flavor))
        }
        "/v1/completions" => json(flavor_completions(flavor)),
        "/v1/responses" => json(flavor_responses(flavor, "hi")),
        "/v1/messages" | "/anthropic/v1/messages" => json(flavor_messages(flavor)),
        "/api/chat" => json(flavor_ollama_chat(flavor)),
        "/api/generate" => json(flavor_ollama_generate(flavor)),
        _ => json(serde_json::json!({})),
    }
}

/// A fake rank that renders each generation route with this flavor and
/// answers `/internal/record` with the shared digest `aa`.
pub(super) fn protocol_rank(flavor: Flavor) -> u16 {
    protocol_rank_with(flavor, None)
}

/// A fake rank whose response also carries a fixed `x-request-id` header,
/// as every real rank does when the front stamps the request.
pub(super) fn request_id_rank(flavor: Flavor) -> u16 {
    protocol_rank_with(flavor, Some("x-request-id: chatcmpl-ember-aaaa\r\n"))
}

pub(super) fn protocol_rank_with(flavor: Flavor, extra_header: Option<&'static str>) -> u16 {
    let extra_header = extra_header.unwrap_or("");
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind protocol rank");
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = match stream {
                Ok(stream) => stream,
                Err(_) => continue,
            };
            let mut buf = Vec::new();
            let mut chunk = [0u8; 2048];
            let header_end = loop {
                if let Some(pos) = find_header_end(&buf) {
                    break pos;
                }
                match stream.read(&mut chunk) {
                    Ok(0) | Err(_) => break buf.len(),
                    Ok(n) => buf.extend_from_slice(&chunk[..n]),
                }
            };
            let head = String::from_utf8_lossy(&buf[..header_end.min(buf.len())]).to_string();
            let length = head
                .lines()
                .find_map(|line| {
                    let (name, value) = line.split_once(':')?;
                    name.trim()
                        .eq_ignore_ascii_case("content-length")
                        .then(|| value.trim().parse::<usize>().ok())
                        .flatten()
                })
                .unwrap_or(0);
            let mut body = buf
                .get(header_end.saturating_add(4)..)
                .unwrap_or_default()
                .to_vec();
            while body.len() < length {
                match stream.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => body.extend_from_slice(&chunk[..n]),
                }
            }
            body.truncate(length);
            let path = head
                .lines()
                .next()
                .and_then(|line| line.split_whitespace().nth(1))
                .unwrap_or("");
            let (content_type, payload) = if path == "/internal/record" {
                (
                    "application/json",
                    b"{\"rank\":0,\"frame\":0,\"digest\":\"aa\"}".to_vec(),
                )
            } else {
                let value: serde_json::Value =
                    serde_json::from_slice(&body).unwrap_or(serde_json::Value::Null);
                let streaming = value
                    .get("stream")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false);
                if extra_header.is_empty() {
                    flavor_reply(path, streaming, flavor)
                } else {
                    request_id_reply(streaming, flavor)
                }
            };
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\n{extra_header}\
                     Content-Length: {}\r\nConnection: close\r\n\r\n",
                payload.len()
            );
            let _ = stream.write_all(response.as_bytes());
            let _ = stream.write_all(&payload);
        }
    });
    port
}

/// A fake rank that records the request head of every generation lane and
/// answers a fixed JSON body. `/internal/record` still returns a digest.
pub(super) fn head_recording_rank(
    body: &'static str,
    digest: &'static str,
) -> (u16, Arc<std::sync::Mutex<Vec<String>>>) {
    let heads = Arc::new(std::sync::Mutex::new(Vec::new()));
    let recorded = Arc::clone(&heads);
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind head-recording rank");
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = match stream {
                Ok(stream) => stream,
                Err(_) => continue,
            };
            let mut buf = Vec::new();
            let mut chunk = [0u8; 2048];
            let header_end = loop {
                if let Some(pos) = find_header_end(&buf) {
                    break pos;
                }
                match stream.read(&mut chunk) {
                    Ok(0) | Err(_) => break buf.len(),
                    Ok(n) => buf.extend_from_slice(&chunk[..n]),
                }
            };
            let head = String::from_utf8_lossy(&buf[..header_end.min(buf.len())]).to_string();
            let length = head
                .lines()
                .find_map(|line| {
                    let (name, value) = line.split_once(':')?;
                    name.trim()
                        .eq_ignore_ascii_case("content-length")
                        .then(|| value.trim().parse::<usize>().ok())
                        .flatten()
                })
                .unwrap_or(0);
            // Drain the body before answering: closing with unread bytes
            // resets the connection and the front reports a rank failure.
            let mut have = buf.len().saturating_sub(header_end.saturating_add(4));
            while have < length {
                match stream.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => have += n,
                }
            }
            let path = head
                .lines()
                .next()
                .and_then(|line| line.split_whitespace().nth(1))
                .unwrap_or("");
            let payload = if path == "/internal/record" {
                format!("{{\"rank\":0,\"frame\":0,\"digest\":\"{digest}\"}}")
            } else {
                recorded.lock().unwrap().push(head);
                body.to_string()
            };
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
                     Connection: close\r\n\r\n{payload}",
                payload.len()
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    (port, heads)
}

/// A fake rank that records the `X-Ember-Request-Stamp` of each request it
/// receives and answers a fixed body.
pub(super) fn stamp_recording_rank(digest: &'static str) -> (u16, Arc<std::sync::Mutex<Vec<String>>>) {
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let recorded = Arc::clone(&seen);
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind stamp rank");
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = match stream {
                Ok(stream) => stream,
                Err(_) => continue,
            };
            let mut buf = Vec::new();
            let mut chunk = [0u8; 2048];
            let header_end = loop {
                if let Some(pos) = find_header_end(&buf) {
                    break pos;
                }
                match stream.read(&mut chunk) {
                    Ok(0) | Err(_) => break buf.len(),
                    Ok(n) => buf.extend_from_slice(&chunk[..n]),
                }
            };
            let head = String::from_utf8_lossy(&buf[..header_end.min(buf.len())]).to_string();
            let length = head
                .lines()
                .find_map(|line| {
                    let (name, value) = line.split_once(':')?;
                    name.trim()
                        .eq_ignore_ascii_case("content-length")
                        .then(|| value.trim().parse::<usize>().ok())
                        .flatten()
                })
                .unwrap_or(0);
            while buf.len() < header_end + 4 + length {
                match stream.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => buf.extend_from_slice(&chunk[..n]),
                }
            }
            let path = head
                .lines()
                .next()
                .and_then(|line| line.split_whitespace().nth(1))
                .unwrap_or("");
            let payload = if path == "/internal/record" {
                format!("{{\"rank\":0,\"frame\":0,\"digest\":\"{digest}\"}}")
            } else {
                recorded.lock().unwrap().push(
                    head.lines()
                        .find_map(|line| {
                            let (name, value) = line.split_once(':')?;
                            name.trim()
                                .eq_ignore_ascii_case(STAMP_HEADER)
                                .then(|| value.trim().to_string())
                        })
                        .unwrap_or_default(),
                );
                "{\"ok\":true}".to_string()
            };
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
                     Connection: close\r\n\r\n{payload}",
                payload.len()
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    (port, seen)
}
