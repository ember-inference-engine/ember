//! The front's transport tests; moved out of `front.rs` unchanged.
use super::*;
use std::sync::mpsc::Receiver;

fn spawn_front(
    limit: Arc<Limit>,
    timeout: Duration,
    max_queue: usize,
    capacity: usize,
) -> (
    std::net::SocketAddr,
    Receiver<Job>,
    &'static AtomicUsize,
    Arc<AtomicU64>,
) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (tx, rx) = std::sync::mpsc::sync_channel(capacity);
    let pending: &'static AtomicUsize = Box::leak(Box::new(AtomicUsize::new(0)));
    let malformed = Arc::new(AtomicU64::new(0));
    let config = FrontConfig {
        lane_witness: Default::default(),
        drain: &crate::serve::drain::GLOBAL,
        limit,
        read_timeout: timeout,
        pending_limit: max_queue,
        pending,
        malformed_reads: Arc::clone(&malformed),
        wave_delivery: Arc::new(super::super::WaveDelivery::default()),
        context_dead: Arc::new(AtomicBool::new(false)),
        graphs_ready: Arc::new(crate::serve::GraphSeedStatus::complete()),
        metrics_snapshot: Arc::new(MetricsSnapshot::default()),
        cors_origins: Vec::new(),
        self_test: None,
    };
    std::thread::spawn(move || {
        // These fixtures hold incomplete bodies until the test releases them.
        TEST_READ_AGE.set(Some(|_| Duration::ZERO));
        run_front(listener, tx, config, Instant::now()).expect("front runs");
    });
    (addr, rx, pending, malformed)
}

fn connect(addr: std::net::SocketAddr) -> TcpStream {
    let stream = TcpStream::connect(addr).expect("connect");
    stream
        .set_read_timeout(Some(Duration::from_secs(2)))
        .expect("read timeout");
    stream
}

fn socket_pair() -> (TcpStream, TcpStream) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind");
    let addr = listener.local_addr().expect("addr");
    let client = TcpStream::connect(addr).expect("connect");
    let (server, _) = listener.accept().expect("accept");
    (server, client)
}

fn request(body: &str) -> String {
    format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
}

fn recv_job(rx: &Receiver<Job>) -> Job {
    rx.recv_timeout(Duration::from_secs(3)).expect("job")
}

fn body_of(job: &Job) -> String {
    String::from_utf8_lossy(&job.request.as_ref().expect("request").2).into_owned()
}

fn wait_until(mut condition: impl FnMut() -> bool) {
    for _ in 0..200 {
        if condition() {
            return;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    panic!("condition did not become true");
}

/// The poll front is the rank's only witness that a wave lane was handled:
/// it sets the job's tag and bumps the per-wave delivery count after the
/// handoff attempt. A wave is complete at the announced lane count, so the
/// dispatch loop can tell a lane still being written from one refused at
/// the front.
#[test]
fn a_wave_lane_is_counted_after_its_handoff_and_keeps_its_tag() {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (tx, rx) = std::sync::mpsc::sync_channel(2);
    // A function-local static keeps the `&'static` contract of
    // `FrontConfig::pending` without leaking an allocation per test.
    static WAVE_FRONT_PENDING: AtomicUsize = AtomicUsize::new(0);
    let delivery = Arc::new(super::super::WaveDelivery::default());
    let config = FrontConfig {
        lane_witness: Default::default(),
        drain: &crate::serve::drain::GLOBAL,
        limit: Arc::new(Limit::bounded(8).expect("limit")),
        read_timeout: Duration::from_secs(5),
        pending_limit: 8,
        pending: &WAVE_FRONT_PENDING,
        malformed_reads: Arc::new(AtomicU64::new(0)),
        wave_delivery: Arc::clone(&delivery),
        context_dead: Arc::new(AtomicBool::new(false)),
        graphs_ready: Arc::new(crate::serve::GraphSeedStatus::complete()),
        metrics_snapshot: Arc::new(MetricsSnapshot::default()),
        cors_origins: Vec::new(),
        self_test: None,
    };
    std::thread::spawn(move || {
        run_front(listener, tx, config, Instant::now()).expect("front runs");
    });
    let wave_lane = |lane: usize| {
        format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\n\
             Content-Type: application/json\r\n\
             X-Ember-Wave-Id: 11\r\nX-Ember-Wave-Lane: {lane}\r\n\
             X-Ember-Wave-Lanes: 2\r\nContent-Length: 2\r\n\r\n{{}}"
        )
    };
    let mut lane_one = connect(addr);
    lane_one.write_all(wave_lane(1).as_bytes()).expect("lane 1");
    let one = recv_job(&rx);
    assert_eq!(
        one.wave,
        Some(super::super::WaveTag {
            id: 11,
            lane: 1,
            lanes: 2
        }),
        "the front parses the wave tag once at handoff"
    );
    assert!(
        !delivery.is_complete(11),
        "one of two lanes is not a complete wave"
    );
    let mut lane_zero = connect(addr);
    lane_zero
        .write_all(wave_lane(0).as_bytes())
        .expect("lane 0");
    let zero = recv_job(&rx);
    assert_eq!(zero.wave.expect("tagged").lane, 0);
    // The channel send precedes the count. The same front servicing a later
    // health request proves the handoff turn has finished.
    let (head, _) = exchange(addr, "GET /health HTTP/1.1\r\nHost: test\r\n\r\n");
    assert!(head.starts_with("HTTP/1.1 200"), "{head}");
    assert!(
        delivery.is_complete(11),
        "the second handled lane completes the announced set"
    );
    drop(lane_one);
    drop(lane_zero);
}

/// A lane whose body is still arriving is announced from its header block,
/// and every byte read counts as progress. This is what lets the dispatch
/// loop bound a wave whose first body never completes; waiting for the
/// handoff (which needs the whole body) would leave it with no witness.
#[test]
fn a_partial_tagged_body_announces_its_wave_before_the_handoff() {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (tx, rx) = std::sync::mpsc::sync_channel(4);
    static PARTIAL_FRONT_PENDING: AtomicUsize = AtomicUsize::new(0);
    let delivery = Arc::new(super::super::WaveDelivery::default());
    let config = FrontConfig {
        lane_witness: Default::default(),
        drain: &crate::serve::drain::GLOBAL,
        limit: Arc::new(Limit::bounded(8).expect("limit")),
        read_timeout: Duration::from_secs(5),
        pending_limit: 4,
        pending: &PARTIAL_FRONT_PENDING,
        malformed_reads: Arc::new(AtomicU64::new(0)),
        wave_delivery: Arc::clone(&delivery),
        context_dead: Arc::new(AtomicBool::new(false)),
        graphs_ready: Arc::new(crate::serve::GraphSeedStatus::complete()),
        metrics_snapshot: Arc::new(MetricsSnapshot::default()),
        cors_origins: Vec::new(),
        self_test: None,
    };
    std::thread::spawn(move || {
        TEST_READ_AGE.set(Some(|_| Duration::ZERO));
        run_front(listener, tx, config, Instant::now()).expect("front runs");
    });
    let tag = super::super::WaveTag {
        id: 21,
        lane: 0,
        lanes: 2,
    };
    let mut lane = connect(addr);
    lane.write_all(
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\n\
          X-Ember-Wave-Id: 21\r\nX-Ember-Wave-Lane: 0\r\n\
          X-Ember-Wave-Lanes: 2\r\nContent-Length: 4096\r\n\r\n",
    )
    .expect("header block");
    lane.write_all(&[b'x'; 1024]).expect("partial body");
    wait_until(|| delivery.announced(21) == Some((2, 0)));
    wait_until(|| delivery.activity(21).is_some_and(|bytes| bytes >= 1024));
    assert!(
        rx.try_recv().is_err(),
        "the body is incomplete, so no job may be handed off yet"
    );
    assert!(!delivery.is_complete(21));
    // Finishing the body hands the lane off and completes the announced
    // set (the second lane is counted by the test, as the front would).
    lane.write_all(&[b'x'; 4096 - 1024]).expect("rest of body");
    let job = recv_job(&rx);
    assert_eq!(job.wave, Some(tag));
    delivery.lost(super::super::WaveTag { lane: 1, ..tag });
    wait_until(|| delivery.is_complete(21));
}

/// A comparable old/new parse result. Errors keep the message and the typed
/// malformed fields, so a changed refusal is a differential mismatch too.
#[derive(Debug, PartialEq, Eq)]
enum DiffOutcome {
    Request(Option<HttpRequest>),
    Error {
        message: String,
        malformed: Option<(String, bool)>,
    },
}

fn progress_outcome(result: anyhow::Result<Progress>) -> DiffOutcome {
    match result {
        Ok(Progress::Complete(request)) => DiffOutcome::Request(request),
        Ok(Progress::NeedMore) => DiffOutcome::Error {
            message: "reader made no progress at EOF".into(),
            malformed: None,
        },
        Err(error) => classify(Err(error)),
    }
}

fn classify(result: anyhow::Result<Option<HttpRequest>>) -> DiffOutcome {
    match result {
        Ok(request) => DiffOutcome::Request(request),
        Err(error) => DiffOutcome::Error {
            message: error.to_string(),
            malformed: error
                .downcast_ref::<MalformedRead>()
                .map(|malformed| (malformed.path.clone(), malformed.too_large)),
        },
    }
}

/// Chunk boundaries for one differential run: every 4096 bytes (the old
/// reader's buffer size) plus the requested split. Both sides therefore see
/// the same byte stream, and the old header-limit check is exercised with the
/// same chunking it had in production.
fn chunk_sizes(len: usize, split: usize) -> Vec<usize> {
    let mut bounds = vec![0usize, len.min(split), len];
    let mut at = 4096;
    while at < len {
        bounds.push(at);
        at += 4096;
    }
    bounds.sort_unstable();
    bounds.dedup();
    bounds
        .windows(2)
        .map(|window| window[1] - window[0])
        .filter(|size| *size > 0)
        .collect()
}

/// A `Read` that returns exactly the chunk sizes the differential asked for.
struct SplitReader<'a> {
    data: &'a [u8],
    chunks: Vec<usize>,
    chunk: usize,
    pos: usize,
}

impl Read for SplitReader<'_> {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        while self.chunk < self.chunks.len() && self.chunks[self.chunk] == 0 {
            self.chunk += 1;
        }
        if self.chunk >= self.chunks.len() || self.pos >= self.data.len() {
            return Ok(0);
        }
        let n = self.chunks[self.chunk]
            .min(self.data.len() - self.pos)
            .min(out.len());
        out[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos += n;
        self.chunks[self.chunk] -= n;
        Ok(n)
    }
}

/// The new parser fed exactly the old reader's chunk sequence, then EOF.
fn incremental_outcome(data: &[u8], split: usize) -> DiffOutcome {
    let mut reader = RequestReader::new();
    let mut pos = 0usize;
    for size in chunk_sizes(data.len(), split) {
        let end = pos + size;
        match reader.feed(&data[pos..end]) {
            Ok(Progress::Complete(request)) => return DiffOutcome::Request(request),
            Ok(Progress::NeedMore) => {}
            Err(error) => return classify(Err(error)),
        }
        pos = end;
    }
    progress_outcome(reader.finish())
}

type Oracle = fn(&mut dyn Read) -> anyhow::Result<Option<HttpRequest>>;

fn legacy_oracle(reader: &mut dyn Read) -> anyhow::Result<Option<HttpRequest>> {
    let mut reader = reader;
    old_read_http(&mut reader)
}

/// The old algorithm with a deliberately injected one-byte-short body
/// truncation. Used only to prove the differential reports mismatches; it is
/// never a production path or the oracle for the passing test.
fn mutant_legacy_oracle(reader: &mut dyn Read) -> anyhow::Result<Option<HttpRequest>> {
    let mut result = legacy_oracle(reader)?;
    if let Some(request) = result.as_mut() {
        request.2.pop();
    }
    Ok(result)
}

fn legacy_outcome(data: &[u8], split: usize, oracle: Oracle) -> DiffOutcome {
    let mut reader = SplitReader {
        data,
        chunks: chunk_sizes(data.len(), split),
        chunk: 0,
        pos: 0,
    };
    classify(oracle(&mut reader))
}

fn compare_outcomes(
    case: &str,
    split: usize,
    legacy: DiffOutcome,
    incremental: DiffOutcome,
) -> Option<String> {
    (legacy != incremental).then(|| {
        format!("{case} at split {split}: legacy {legacy:?} != incremental {incremental:?}")
    })
}

fn compare_case(case: &str, data: &[u8], split: usize, oracle: Oracle) -> Option<String> {
    compare_outcomes(
        case,
        split,
        legacy_outcome(data, split, oracle),
        incremental_outcome(data, split),
    )
}

fn all_splits(case: &str, data: &[u8], oracle: Oracle) -> Vec<String> {
    (0..=data.len())
        .filter_map(|split| compare_case(case, data, split, oracle))
        .collect()
}

fn selected_splits(case: &str, data: &[u8], splits: &[usize], oracle: Oracle) -> Vec<String> {
    splits
        .iter()
        .filter_map(|split| compare_case(case, data, *split, oracle))
        .collect()
}

fn differential_cases() -> Vec<(&'static str, Vec<u8>)> {
    let body = r#"{"messages":[{"role":"user","content":"hello"}]}"#;
    let mut cases: Vec<(&'static str, Vec<u8>)> = vec![
        ("simple_get", b"GET / HTTP/1.1\r\nHost: x\r\n\r\n".to_vec()),
        ("simple_post", request(body).into_bytes()),
        (
            "content_length_zero",
            b"POST /x HTTP/1.1\r\nContent-Length: 0\r\n\r\n".to_vec(),
        ),
        (
            "last_content_length_wins",
            b"POST /x HTTP/1.1\r\nContent-Length: 3\r\ncontent-length: 2\r\n\r\nabc".to_vec(),
        ),
        (
            "garbage_content_length_zero",
            b"POST /x HTTP/1.1\r\nContent-Length: 3\r\ncontent-length: nope\r\n\r\nabc"
                .to_vec(),
        ),
        (
            "negative_content_length_zero",
            b"POST /x HTTP/1.1\r\nContent-Length: -1\r\n\r\nabc".to_vec(),
        ),
        (
            "overflow_content_length_zero",
            b"POST /x HTTP/1.1\r\nContent-Length: 999999999999999999999999999999\r\n\r\nabc"
                .to_vec(),
        ),
        (
            "lowercase_header",
            b"POST /x HTTP/1.1\r\ncontent-length: 3\r\n\r\nabc".to_vec(),
        ),
        (
            "header_without_colon",
            b"POST /x HTTP/1.1\r\nNonsense\r\nContent-Length: 1\r\n\r\nabc".to_vec(),
        ),
        (
            "extra_request_line_spaces",
            b"POST   /x   HTTP/1.1\r\nContent-Length: 1\r\n\r\nabc".to_vec(),
        ),
        ("missing_path", b"GET\r\n\r\n".to_vec()),
        (
            "query_path",
            b"GET /v1/models?x=1 HTTP/1.1\r\n\r\n".to_vec(),
        ),
        (
            "eof_mid_body",
            b"POST /x HTTP/1.1\r\nContent-Length: 10\r\n\r\nabc".to_vec(),
        ),
        (
            "exact_body",
            b"POST /x HTTP/1.1\r\nContent-Length: 3\r\n\r\nabc".to_vec(),
        ),
        (
            "pipelined_surplus",
            b"POST /x HTTP/1.1\r\nContent-Length: 3\r\n\r\nabcEXTRA".to_vec(),
        ),
        (
            "body_with_crlf",
            b"POST /x HTTP/1.1\r\nContent-Length: 4\r\n\r\na\r\nb".to_vec(),
        ),
        ("clean_close", Vec::new()),
        ("partial_headers", b"PARTIAL".to_vec()),
        (
            "bare_lf_headers",
            b"POST /x HTTP/1.1\nContent-Length: 1\n\nabc".to_vec(),
        ),
        (
            "lossy_non_utf8_header",
            b"POST /x HTTP/1.1\r\nX: \xff\xfe\r\nContent-Length: 1\r\n\r\na".to_vec(),
        ),
        (
            "content_length_spaces",
            b"POST /x HTTP/1.1\r\nContent-Length:    1   \r\n\r\na".to_vec(),
        ),
        (
            "oversize_declared_body",
            format!(
                "POST /x HTTP/1.1\r\nContent-Length: {}\r\n\r\n",
                MAX_REQUEST_BODY_BYTES + 1
            )
            .into_bytes(),
        ),
        (
            "exactly_max_declared_body_eof",
            format!(
                "POST /x HTTP/1.1\r\nContent-Length: {}\r\n\r\n",
                MAX_REQUEST_BODY_BYTES
            )
            .into_bytes(),
        ),
    ];
    // 1 MiB header-limit boundaries. These are run at selected splits rather
    // than every byte because each run copies the whole buffer.
    let mut ends_at = b"GET / HTTP/1.1\r\nX: ".to_vec();
    ends_at.extend(std::iter::repeat_n(b'a', (1 << 20) - ends_at.len() - 4));
    ends_at.extend_from_slice(b"\r\n\r\n");
    debug_assert_eq!(ends_at.len(), 1 << 20);
    cases.push(("header_terminator_ends_at_limit", ends_at));
    let mut starts_at = b"GET / HTTP/1.1\r\nX: ".to_vec();
    starts_at.extend(std::iter::repeat_n(b'a', (1 << 20) - starts_at.len()));
    starts_at.extend_from_slice(b"\r\n\r\n");
    debug_assert_eq!(starts_at.len(), (1 << 20) + 4);
    cases.push(("header_terminator_starts_at_limit", starts_at));
    let mut past = b"GET / HTTP/1.1\r\nX: ".to_vec();
    past.extend(std::iter::repeat_n(b'a', (1 << 20) + 64));
    past.extend_from_slice(b"\r\n\r\n");
    cases.push(("header_terminator_past_limit", past));
    cases.push(("header_over_limit_no_terminator", vec![b'a'; (1 << 20) + 1]));
    cases.push(("header_exactly_limit_no_terminator", vec![b'a'; 1 << 20]));
    cases
}

/// Compare one case against the frozen oracle at every split (small cases)
/// or at the listed boundary splits (the 1 MiB header cases).
fn case_mismatches(case: &str, data: &[u8]) -> Vec<String> {
    if data.len() <= 512 {
        return all_splits(case, data, legacy_oracle);
    }
    // The frozen old reader rescans its whole buffer for the header
    // terminator after every 4096-byte read, so a 1 MiB case is
    // quadratic on the oracle side. Small cases cover every split;
    // the header-limit cases use only the boundary splits that can
    // change a decision. One past-limit case exercises a split inside
    // and after the terminator; the others need only a full read.
    let len = data.len();
    let splits: Vec<usize> = if case == "header_terminator_past_limit" {
        vec![
            1,
            HEADER_LIMIT.saturating_sub(1),
            HEADER_LIMIT,
            HEADER_LIMIT.saturating_add(1),
            len.saturating_sub(4),
            len.saturating_sub(1),
            len,
        ]
    } else {
        vec![len]
    };
    let mut splits = splits;
    splits.sort_unstable();
    splits.dedup();
    selected_splits(case, data, &splits, legacy_oracle)
}

#[test]
fn parser_matches_frozen_legacy_oracle_for_every_split() {
    // The cases are independent and both oracle sides are pure functions
    // over the moved `Vec<u8>`; spread them over the available cores so the
    // gate's wall time is the slowest bucket, not the sum of every split.
    let cases = differential_cases();
    let workers = std::thread::available_parallelism()
        .map_or(4, std::num::NonZeroUsize::get)
        .min(cases.len())
        .max(1);
    let mut buckets: Vec<Vec<(&'static str, Vec<u8>)>> =
        (0..workers).map(|_| Vec::new()).collect();
    for (index, case) in cases.into_iter().enumerate() {
        buckets[index % workers].push(case);
    }
    let mismatches: Vec<String> = std::thread::scope(|scope| {
        let handles: Vec<_> = buckets
            .into_iter()
            .map(|bucket| {
                scope.spawn(move || {
                    let mut found = Vec::new();
                    for (case, data) in bucket {
                        found.extend(case_mismatches(case, &data));
                    }
                    found
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|handle| handle.join().expect("differential worker"))
            .collect()
    });
    assert!(
        mismatches.is_empty(),
        "the incremental parser and the frozen legacy oracle disagree:\n{}",
        mismatches.join("\n")
    );
}

#[test]
fn the_legacy_differential_reports_a_real_mismatch() {
    // The pre-review test passed under a parser mutation because its
    // "legacy" side was the new parser. This mutant oracle is independent:
    // if the harness were still comparing the new parser with itself, this
    // assertion could not fail.
    let raw = request(r#"{"messages":[]}"#).into_bytes();
    let mismatch = compare_case("mutant", &raw, raw.len(), mutant_legacy_oracle)
        .expect("the mutant oracle must be detected as a mismatch");
    assert!(mismatch.contains("mutant"), "{mismatch}");
    assert!(mismatch.contains("legacy"), "{mismatch}");
}

#[test]
fn the_differential_reports_a_mutated_new_parser() {
    // The review injected exactly this one-byte-short body defect into the
    // new parser. With a genuine oracle the differential must flag it even
    // though the production `RequestReader` is not modified in this test.
    let raw = request(r#"{"messages":[]}"#).into_bytes();
    let legacy = legacy_outcome(&raw, raw.len(), legacy_oracle);
    let mut incremental = incremental_outcome(&raw, raw.len());
    let DiffOutcome::Request(Some(request)) = &mut incremental else {
        panic!("the reference request must parse: {incremental:?}");
    };
    request.2.pop();
    let mismatch = compare_outcomes("mutated_new", raw.len(), legacy, incremental)
        .expect("the mutated new parser must be detected as a mismatch");
    assert!(mismatch.contains("mutated_new"), "{mismatch}");
    assert!(mismatch.contains("incremental"), "{mismatch}");
}

fn chunked_request(chunks: &[&str]) -> Vec<u8> {
    let mut raw = b"POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\n\
                  Transfer-Encoding: chunked\r\n\r\n"
        .to_vec();
    for chunk in chunks {
        raw.extend_from_slice(format!("{:x}\r\n", chunk.len()).as_bytes());
        raw.extend_from_slice(chunk.as_bytes());
        raw.extend_from_slice(b"\r\n");
    }
    raw.extend_from_slice(b"0\r\n\r\n");
    raw
}

/// Feed `raw` in `splits` byte pieces; return the completed request body.
fn chunked_body_at_splits(raw: &[u8], splits: &[usize]) -> Option<(Vec<u8>, Vec<u8>)> {
    let mut reader = RequestReader::new();
    let mut pos = 0usize;
    for size in splits {
        let end = pos + size;
        match reader.feed(&raw[pos..end]).expect("chunked parse") {
            Progress::Complete(Some((_, _, body, _))) => {
                let leftover = raw[end..].to_vec();
                return Some((body, leftover));
            }
            Progress::Complete(None) => panic!("no request"),
            Progress::NeedMore => {}
        }
        pos = end;
    }
    match reader.finish().expect("finish") {
        Progress::Complete(Some((_, _, body, _))) => Some((body, Vec::new())),
        other => panic!("request did not complete: {other:?}"),
    }
}

#[test]
fn chunked_body_decodes_in_one_read_and_at_every_byte_split() {
    let body = r#"{"messages":[{"role":"user","content":"hello"}]}"#;
    let raw = chunked_request(&[&body[..8], &body[8..24], &body[24..]]);
    assert_eq!(
        chunked_body_at_splits(&raw, &[raw.len()]),
        Some((body.as_bytes().to_vec(), Vec::new()))
    );
    for split in 0..=raw.len() {
        assert_eq!(
            chunked_body_at_splits(&raw, &[split, raw.len() - split]),
            Some((body.as_bytes().to_vec(), Vec::new())),
            "split at {split}"
        );
    }
}

#[test]
fn chunked_extension_and_trailer_fields_are_skipped() {
    let raw = b"POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n\
                4;name=value\r\nbody\r\n0\r\nX-Trace: 1\r\nX-More: two\r\n\r\n";
    assert_eq!(
        chunked_body_at_splits(raw, &[raw.len()]),
        Some((b"body".to_vec(), Vec::new()))
    );
    for split in 0..=raw.len() {
        assert_eq!(
            chunked_body_at_splits(raw, &[split, raw.len() - split]),
            Some((b"body".to_vec(), Vec::new())),
            "split at {split}"
        );
    }
}

#[test]
fn chunked_pipelined_request_survives_the_framing() {
    let mut raw = chunked_request(&["one"]);
    let second = b"GET /v1/models HTTP/1.1\r\nHost: test\r\n\r\n";
    raw.extend_from_slice(second);
    let mut reader = RequestReader::new();
    // One byte short of the chunked terminator: the first request is not
    // complete yet, and the same buffer must yield it once the rest lands.
    let split = raw.len() - second.len() - 1;
    assert_eq!(
        reader.feed(&raw[..split]).expect("partial"),
        Progress::NeedMore
    );
    assert!(matches!(
        reader.feed(&raw[split..]).expect("complete"),
        Progress::Complete(Some(_))
    ));
    assert_eq!(
        reader.next_buffered().expect("next").expect("second").1,
        "/v1/models"
    );
}

#[test]
fn invalid_chunked_framing_is_a_malformed_read() {
    for (name, raw) in [
        (
            "bad_size",
            b"POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n".to_vec(),
        ),
        (
            "missing_data_crlf",
            b"POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n1\r\naX".to_vec(),
        ),
        (
            "truncated",
            b"POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n1\r\na\r\n".to_vec(),
        ),
        (
            "unsupported_coding",
            b"POST /x HTTP/1.1\r\nTransfer-Encoding: gzip\r\n\r\n".to_vec(),
        ),
        (
            // `from_str_radix` would accept the sign; RFC 9112 §7.1 and
            // hyper accept HEXDIG only.
            "signed_size",
            b"POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n+4\r\nbody\r\n0\r\n\r\n"
                .to_vec(),
        ),
        (
            // Hyper rejects chunked framing on HTTP/1.0 (role.rs:271-274).
            "http_1_0_chunked",
            b"POST /x HTTP/1.0\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n".to_vec(),
        ),
    ] {
        let mut reader = RequestReader::new();
        let result = reader.feed(&raw).and_then(|progress| {
            if matches!(progress, Progress::NeedMore) {
                reader.finish()
            } else {
                Ok(progress)
            }
        });
        assert!(result.is_err(), "{name} must be malformed: {result:?}");
    }
}

#[test]
fn an_oversized_chunked_body_is_refused_before_it_is_decoded() {
    let raw = format!(
        "POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n",
        MAX_REQUEST_BODY_BYTES + 1
    )
    .into_bytes();
    let mut reader = RequestReader::new();
    let error = reader.feed(&raw).expect_err("oversized chunk");
    let malformed = error
        .downcast_ref::<MalformedRead>()
        .expect("a typed malformed read");
    assert!(malformed.too_large, "{error:#}");
}

#[test]
fn chunked_size_line_dribble_is_linear() {
    let header = b"POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n";
    let mut reader = RequestReader::new();
    assert_eq!(reader.feed(header).expect("header"), Progress::NeedMore);
    let line = [b'a'; 120];
    for (index, byte) in line.iter().enumerate() {
        assert_eq!(
            reader.feed(&[*byte]).expect("dribble"),
            Progress::NeedMore,
            "byte {index} must not complete the size line"
        );
    }
    let scanned = reader.chunked.as_ref().expect("chunked").scanned_bytes;
    assert!(
        scanned <= line.len() + 4,
        "the size-line scan must not rescan the line: {scanned} bytes for {}",
        line.len()
    );
}

#[test]
fn chunked_size_line_over_the_bound_is_a_typed_400() {
    let header = b"POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n";
    for (name, terminated) in [("unterminated", false), ("terminated", true)] {
        let mut raw = header.to_vec();
        raw.extend(std::iter::repeat_n(b'a', MAX_CHUNK_SIZE_LINE + 1));
        if terminated {
            raw.extend_from_slice(b"\r\n");
        }
        let mut reader = RequestReader::new();
        let error = reader.feed(&raw).expect_err(name);
        let malformed = error.downcast_ref::<MalformedRead>().expect("typed");
        assert!(!malformed.too_large, "{name}: {error:#}");
        assert!(!malformed.too_many_headers, "{name}: {error:#}");
        assert!(
            malformed.detail.contains("chunk size line"),
            "{name}: {}",
            malformed.detail
        );
    }
}

#[test]
fn chunked_trailer_line_over_the_bound_is_a_typed_431() {
    let mut raw = b"POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n".to_vec();
    raw.extend_from_slice(b"X-Long: ");
    raw.extend(std::iter::repeat_n(b'a', MAX_TRAILER_LINE));
    raw.extend_from_slice(b"\r\n\r\n");
    let mut reader = RequestReader::new();
    let error = reader.feed(&raw).expect_err("overlong trailer line");
    let malformed = error.downcast_ref::<MalformedRead>().expect("typed");
    assert!(malformed.too_many_headers, "{error:#}");
    assert!(!malformed.too_large, "{error:#}");
    assert!(
        malformed.detail.contains("trailer line"),
        "{}",
        malformed.detail
    );
}

#[test]
fn chunked_trailer_total_over_the_bound_is_a_typed_431() {
    let mut raw = b"POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n".to_vec();
    for index in 0..9 {
        let prefix = format!("X-{index}: ");
        let mut line = prefix.into_bytes();
        line.resize(8 * 1000, b'a');
        raw.extend_from_slice(&line);
        raw.extend_from_slice(b"\r\n");
    }
    raw.extend_from_slice(b"\r\n");
    let mut reader = RequestReader::new();
    let error = reader.feed(&raw).expect_err("oversized trailer block");
    let malformed = error.downcast_ref::<MalformedRead>().expect("typed");
    assert!(malformed.too_many_headers, "{error:#}");
    assert!(!malformed.too_large, "{error:#}");
    assert!(
        malformed.detail.contains("trailer block"),
        "{}",
        malformed.detail
    );

    // A trailer under both bounds still completes.
    let legal = b"POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n\
                  4\r\nbody\r\n0\r\nX-Trace: 1\r\n\r\n";
    assert_eq!(
        chunked_body_at_splits(legal, &[legal.len()]),
        Some((b"body".to_vec(), Vec::new()))
    );
}

/// A CRLF split across two reads must not count the trailing `\r` against
/// the line bounds: a line of exactly the maximum stays legal however the
/// socket happens to deliver it.
#[test]
fn chunked_max_size_line_split_at_cr_is_accepted() {
    // `1;` + a 126-byte extension is exactly `MAX_CHUNK_SIZE_LINE` bytes and
    // declares a one-byte chunk.
    let mut size_line = b"1;".to_vec();
    size_line.extend(std::iter::repeat_n(b'a', MAX_CHUNK_SIZE_LINE - 2));
    assert_eq!(size_line.len(), MAX_CHUNK_SIZE_LINE);
    let header = b"POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n";
    let mut whole = header.to_vec();
    whole.extend_from_slice(&size_line);
    whole.extend_from_slice(b"\r\na\r\n0\r\n\r\n");
    assert_eq!(
        chunked_body_at_splits(&whole, &[whole.len()]),
        Some((b"a".to_vec(), Vec::new()))
    );

    // Same bytes, but the size line's CR and LF arrive in two reads.
    let line_end = header.len() + size_line.len();
    let mut reader = RequestReader::new();
    assert_eq!(
        reader
            .feed(&whole[..line_end + 1])
            .expect("header and line"),
        Progress::NeedMore,
        "the trailing `\\r` of a legal size line must not trip the bound"
    );
    let Progress::Complete(Some((_, _, body, _))) =
        reader.feed(&whole[line_end + 1..]).expect("rest")
    else {
        panic!("the split-at-CR feed must complete the request");
    };
    assert_eq!(body, b"a");
}

#[test]
fn chunked_max_trailer_line_split_at_cr_is_accepted() {
    let mut trailer_line = b"X-".to_vec();
    trailer_line.extend(std::iter::repeat_n(b'a', MAX_TRAILER_LINE - 2));
    assert_eq!(trailer_line.len(), MAX_TRAILER_LINE);
    let header = b"POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n";
    let mut whole = header.to_vec();
    whole.extend_from_slice(&trailer_line);
    whole.extend_from_slice(b"\r\n\r\n");
    assert_eq!(
        chunked_body_at_splits(&whole, &[whole.len()]),
        Some((Vec::new(), Vec::new()))
    );

    // Same bytes, but the trailer line's CR and LF arrive in two reads.
    let line_end = header.len() + trailer_line.len();
    let mut reader = RequestReader::new();
    assert_eq!(
        reader
            .feed(&whole[..line_end + 1])
            .expect("header and line"),
        Progress::NeedMore,
        "the trailing `\\r` of a legal trailer line must not trip the bound"
    );
    let Progress::Complete(Some((_, _, body, _))) =
        reader.feed(&whole[line_end + 1..]).expect("rest")
    else {
        panic!("the split-at-CR feed must complete the request");
    };
    assert!(body.is_empty());
}

#[test]
fn chunked_over_bound_lines_split_at_cr_stay_typed_errors() {
    let header = b"POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n";

    // One byte over the size-line bound, with the CR already in the buffer.
    let mut raw = header.to_vec();
    raw.extend(std::iter::repeat_n(b'a', MAX_CHUNK_SIZE_LINE + 1));
    raw.push(b'\r');
    let mut reader = RequestReader::new();
    let error = reader.feed(&raw).expect_err("overlong split size line");
    let malformed = error.downcast_ref::<MalformedRead>().expect("typed");
    assert!(!malformed.too_large, "{error:#}");
    assert!(!malformed.too_many_headers, "{error:#}");
    assert!(
        malformed.detail.contains("chunk size line"),
        "{}",
        malformed.detail
    );

    // One byte over the trailer-line bound, with the CR already in the buffer.
    let mut raw = header.to_vec();
    raw.extend_from_slice(b"0\r\n");
    raw.extend_from_slice(b"X-");
    raw.extend(std::iter::repeat_n(b'a', MAX_TRAILER_LINE - 1));
    raw.push(b'\r');
    let mut reader = RequestReader::new();
    let error = reader.feed(&raw).expect_err("overlong split trailer line");
    let malformed = error.downcast_ref::<MalformedRead>().expect("typed");
    assert!(!malformed.too_large, "{error:#}");
    assert!(malformed.too_many_headers, "{error:#}");
    assert!(
        malformed.detail.contains("trailer line"),
        "{}",
        malformed.detail
    );
}

#[test]
fn malformed_status_prefers_431_then_413_then_400() {
    use super::super::malformed_status;
    let header = MalformedRead {
        path: "/x".to_string(),
        detail: "chunked trailer line too large".to_string(),
        too_large: false,
        too_many_headers: true,
    };
    assert_eq!(
        malformed_status(Some(&header), &header.detail),
        (
            "431 Request Header Fields Too Large",
            431,
            "request_headers_too_large"
        )
    );
    let body = MalformedRead {
        path: "/x".to_string(),
        detail: "request body of 33554433 bytes is too large".to_string(),
        too_large: true,
        too_many_headers: false,
    };
    assert_eq!(
        malformed_status(Some(&body), &body.detail),
        ("413 Payload Too Large", 413, "request_too_large")
    );
    assert_eq!(
        malformed_status(None, "request body too large"),
        ("413 Payload Too Large", 413, "request_too_large")
    );
    assert_eq!(
        malformed_status(None, "bad chunk size"),
        ("400 Bad Request", 400, "invalid_http")
    );
}

#[test]
fn last_content_length_wins_and_garbage_reads_as_zero() {
    // The old parser's rule: every matching header overwrites `want`, and a
    // value it cannot parse becomes zero. The last header here is garbage,
    // so the body is empty even though `abc` follows the header block.
    let raw = b"POST /x HTTP/1.1\r\nContent-Length: 3\r\ncontent-length: nope\r\n\r\nabc";
    let mut reader = RequestReader::new();
    assert_eq!(
        reader.feed(raw).expect("parse"),
        Progress::Complete(Some((
            "POST".into(),
            "/x".into(),
            Vec::new(),
            "POST /x HTTP/1.1\r\nContent-Length: 3\r\ncontent-length: nope".into(),
        )))
    );
}

#[test]
fn a_zero_byte_close_is_not_a_request_and_a_partial_header_is_an_error() {
    let mut empty = RequestReader::new();
    assert_eq!(empty.finish().expect("empty"), Progress::Complete(None));
    let mut partial = RequestReader::new();
    partial.feed(b"PARTIAL").expect("feed");
    assert!(partial.finish().is_err());
}

#[test]
fn eof_mid_body_keeps_the_short_body() {
    let mut reader = RequestReader::new();
    reader
        .feed(b"POST /x HTTP/1.1\r\nContent-Length: 10\r\n\r\nabc")
        .expect("feed");
    assert_eq!(
        reader.finish().expect("finish"),
        Progress::Complete(Some((
            "POST".into(),
            "/x".into(),
            b"abc".to_vec(),
            "POST /x HTTP/1.1\r\nContent-Length: 10".into(),
        )))
    );
}

#[test]
fn an_oversized_body_is_refused_from_the_header() {
    let mut reader = RequestReader::new();
    let raw = format!(
        "POST /x HTTP/1.1\r\nContent-Length: {}\r\n\r\n",
        MAX_REQUEST_BODY_BYTES + 1
    );
    let error = reader.feed(raw.as_bytes()).expect_err("refused");
    let malformed = error.downcast_ref::<MalformedRead>().expect("typed");
    assert!(malformed.too_large);
    assert_eq!(malformed.path, "/x");
}

#[test]
fn eight_last_byte_releases_enqueue_once_each() {
    let limit = Arc::new(Limit::bounded(16).expect("limit"));
    let (addr, rx, _, _) = spawn_front(Arc::clone(&limit), Duration::from_secs(2), 16, 16);
    let bodies: Vec<String> = (0..8)
        .map(|lane| format!(r#"{{"lane":{lane},"text":"payload-{lane}"}}"#))
        .collect();
    let mut clients: Vec<TcpStream> = (0..8).map(|_| connect(addr)).collect();
    for (client, body) in clients.iter_mut().zip(&bodies) {
        let raw = request(body);
        let (head, last) = raw.as_bytes().split_at(raw.len() - 1);
        client.write_all(head).expect("prefix");
        let _ = last;
    }
    for (client, body) in clients.iter_mut().zip(&bodies) {
        let raw = request(body);
        client
            .write_all(&raw.as_bytes()[raw.len() - 1..])
            .expect("last byte");
    }
    let mut got = Vec::new();
    let mut stamps = Vec::new();
    for _ in 0..8 {
        let job = recv_job(&rx);
        stamps.push(job.enqueued_at);
        got.push(body_of(&job));
    }
    assert!(
        stamps.windows(2).all(|pair| pair[0] <= pair[1]),
        "one front thread stamps in handoff order: {stamps:?}"
    );
    got.sort();
    let mut want = bodies.clone();
    want.sort();
    assert_eq!(got, want, "each lane reached the queue exactly once");
}

#[test]
fn a_slow_client_does_not_stop_complete_requests() {
    let limit = Arc::new(Limit::bounded(16).expect("limit"));
    let (addr, rx, _, _) = spawn_front(Arc::clone(&limit), Duration::from_secs(2), 16, 16);
    let mut slow = connect(addr);
    slow.write_all(b"POST /slow HTTP/1.1\r\nContent-Length: 20\r\n\r\nabc")
        .expect("slow prefix");
    let mut fast = Vec::new();
    for lane in 0..4 {
        let mut client = connect(addr);
        let body = format!(r#"{{"lane":{lane}}}"#);
        client.write_all(request(&body).as_bytes()).expect("fast");
        fast.push((client, body));
    }
    let mut got = Vec::new();
    for _ in 0..4 {
        got.push(body_of(&recv_job(&rx)));
    }
    got.sort();
    let mut want: Vec<String> = fast.iter().map(|(_, body)| body.clone()).collect();
    want.sort();
    assert_eq!(got, want, "the slow socket did not starve the cohort");
    // The slow client is still live and can finish after the others.
    slow.write_all(b"defghijklmnopqrst")
        .expect("slow completion");
    assert_eq!(body_of(&recv_job(&rx)), "abcdefghijklmnopqrst");
}

#[test]
fn disconnects_do_not_enqueue_and_partial_headers_get_one_400() {
    let limit = Arc::new(Limit::bounded(16).expect("limit"));
    let (addr, rx, _, malformed) =
        spawn_front(Arc::clone(&limit), Duration::from_secs(2), 16, 16);
    // A preconnect that never writes is a clean close.
    let mut pre = connect(addr);
    pre.shutdown(std::net::Shutdown::Write).expect("shutdown");
    assert_eq!(pre.read(&mut [0]).expect("front closed the preconnect"), 0);
    let mut partial = connect(addr);
    partial.write_all(b"PARTIAL").expect("partial");
    partial.shutdown(std::net::Shutdown::Write).expect("eof");
    let mut reply = String::new();
    partial.read_to_string(&mut reply).expect("reply");
    assert_eq!(reply.matches("HTTP/1.1").count(), 1, "{reply}");
    assert!(reply.starts_with("HTTP/1.1 400"), "{reply}");
    assert!(
        matches!(rx.try_recv(), Err(std::sync::mpsc::TryRecvError::Empty)),
        "neither close nor malformed read enqueues a job"
    );
    assert_eq!(malformed.load(Ordering::Relaxed), 1);
}

#[test]
fn a_saturated_queue_answers_429_without_enqueuing() {
    let limit = Arc::new(Limit::bounded(16).expect("limit"));
    let (addr, rx, pending, _) = spawn_front(Arc::clone(&limit), Duration::from_secs(2), 1, 1);
    let mut first = connect(addr);
    first
        .write_all(request(r#"{"first":true}"#).as_bytes())
        .expect("first");
    let first_job = recv_job(&rx);
    let mut second = connect(addr);
    second
        .write_all(request(r#"{"second":true}"#).as_bytes())
        .expect("second");
    let mut reply = String::new();
    second.read_to_string(&mut reply).expect("reply");
    assert!(reply.starts_with("HTTP/1.1 429"), "{reply}");
    assert!(reply.contains("\"code\":\"queue_full\""), "{reply}");
    assert!(matches!(rx.try_recv(), Err(std::sync::mpsc::TryRecvError::Empty)));
    assert_eq!(
        pending.load(Ordering::SeqCst),
        1,
        "only the first job holds a slot"
    );
    drop(first_job);
    assert_eq!(pending.load(Ordering::SeqCst), 0);
}

#[test]
fn reject_queue_full_closes_without_blocking() {
    if !crate::serve::tests::run_isolated_test() {
        return;
    }
    // Build a pool whose two worker queues are already full and whose
    // receivers are alive but not draining. This is the deterministic
    // double-saturation path: the front must return immediately, count the
    // dropped frame, and shut the socket down rather than block.
    let (tx0, rx0) = std::sync::mpsc::sync_channel::<Reject>(1);
    let (tx1, rx1) = std::sync::mpsc::sync_channel::<Reject>(1);
    let pool = RejectPool {
        workers: vec![tx0, tx1],
        next: std::cell::Cell::new(0),
        delivery: Arc::new(super::super::WaveDelivery::default()),
    };
    let (first, _first_client) = socket_pair();
    let (second, _second_client) = socket_pair();
    assert!(pool.workers[0].try_send(Reject::Connection(first)).is_ok());
    assert!(pool.workers[1].try_send(Reject::Connection(second)).is_ok());

    let dropped_before = metrics().connection_rejections_dropped;
    let rejections_before = metrics().connection_rejections;
    let (refused, mut refused_client) = socket_pair();
    refused_client
        .set_read_timeout(Some(Duration::from_secs(1)))
        .expect("timeout");
    let reject = std::thread::spawn(move || pool.connection(refused));
    // Neither worker can drain. EOF before either receiver is released proves
    // the front took the nonblocking fallback; the socket timeout guards a hang.
    assert_eq!(
        refused_client.read(&mut [0]).expect("client sees close"),
        0,
        "a dropped frame is closed without a partial write"
    );
    reject.join().expect("front returned from the rejection");
    assert!(
        metrics().connection_rejections > rejections_before,
        "the refused connection is still counted"
    );
    assert_eq!(
        metrics().connection_rejections_dropped,
        dropped_before + 1,
        "exactly one frame is counted as dropped"
    );
    drop((rx0, rx1));
}

#[test]
fn the_unbounded_diagnostics_mode_labels_connections_active() {
    let bounded = FrontMetrics {
        connections_active: 3,
        connection_rejections: 0,
        connection_rejections_dropped: 0,
        http_timeouts: 0,
        unbounded: false,
    };
    assert_eq!(
        connections_active_metric(bounded),
        "ember_connections_active"
    );
    let unbounded = FrontMetrics {
        unbounded: true,
        ..bounded
    };
    assert_eq!(
        connections_active_metric(unbounded),
        "ember_connections_active{limit=\"unbounded\"}"
    );
}

#[test]
fn the_accept_bound_refuses_before_reading_the_body() {
    let limit = Arc::new(Limit::bounded(1).expect("limit"));
    let (addr, rx, _, _) = spawn_front(Arc::clone(&limit), Duration::from_secs(2), 16, 16);
    let mut held = connect(addr);
    wait_until(|| limit.active() == 1);
    let mut refused = connect(addr);
    refused
        .write_all(request(r#"{"refused":true}"#).as_bytes())
        .expect("write");
    let mut reply = String::new();
    refused.read_to_string(&mut reply).expect("reply");
    assert!(reply.starts_with("HTTP/1.1 429"), "{reply}");
    assert!(reply.contains("\"code\":\"connection_limit\""), "{reply}");
    // The held connection still completes and enqueues.
    held.write_all(request(r#"{"held":true}"#).as_bytes())
        .expect("held");
    assert_eq!(body_of(&recv_job(&rx)), r#"{"held":true}"#);
    assert_eq!(limit.active(), 0, "the permit is released before handoff");
}

#[test]
fn the_read_deadline_closes_a_slowloris_and_releases_its_permit() {
    if !crate::serve::tests::run_isolated_test() {
        return;
    }
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind");
    let addr = listener.local_addr().expect("addr");
    let limit = Arc::new(Limit::bounded(1).expect("limit"));
    let config = FrontConfig {
        limit: Arc::clone(&limit),
        read_timeout: Duration::from_millis(100),
        ..probe_config(Arc::default(), Vec::new())
    };
    let before = metrics().http_timeouts;
    // Queue both sockets before the first accept batch. The 429 witnesses
    // the other socket holding the sole permit, even after it has expired.
    let mut clients = [connect(addr), connect(addr)];
    for client in &mut clients {
        client
            .write_all(b"POST / HTTP/1.1\r\nContent-Length: 1\r\n\r\n")
            .expect("send headers but leave the body outstanding");
    }
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    std::thread::spawn(move || {
        // Expire the held socket only after its complete headers have arrived.
        TEST_READ_AGE.set(Some(|reader| {
            if reader.header_end.is_some() { Duration::from_secs(1) } else { Duration::ZERO }
        }));
        run_front(listener, tx, config, Instant::now()).expect("front")
    });

    let mut refused = 0;
    for mut client in clients {
        let mut reply = Vec::new();
        client.read_to_end(&mut reply).expect("front closed the connection");
        if !reply.is_empty() {
            let reply = std::str::from_utf8(&reply).expect("HTTP response");
            assert!(reply.starts_with("HTTP/1.1 429"), "{reply}");
            assert!(reply.contains("\"code\":\"connection_limit\""), "{reply}");
            refused += 1;
        }
    }
    assert_eq!(refused, 1, "the timed-out socket gets no application reply");
    assert_eq!(metrics().http_timeouts, before + 1);
    assert!(matches!(
        rx.try_recv(),
        Err(std::sync::mpsc::TryRecvError::Empty)
    ));
    // shutdown(Both) precedes dropping the slot; wait only for the stable end state.
    wait_until(|| limit.active() == 0);
}

#[test]
fn a_pipelined_surplus_is_not_part_of_the_body() {
    let mut reader = RequestReader::new();
    let raw = b"POST /x HTTP/1.1\r\nContent-Length: 3\r\n\r\nabcEXTRA";
    let Progress::Complete(Some(request)) = reader.feed(raw).expect("parse") else {
        panic!("complete");
    };
    assert_eq!(request.2, b"abc");
}

/// The bytes after one request are the next request, not padding to drop.
/// Dropping them was the shared-connection defect: only the first request
/// on a pooled connection received a response.
#[test]
fn a_pipelined_request_stays_buffered_for_the_next_read() {
    let mut reader = RequestReader::new();
    let raw = format!("{}{}", request(r#"{"lane":0}"#), request(r#"{"lane":1}"#));
    let Progress::Complete(Some(first)) = reader.feed(raw.as_bytes()).expect("parse") else {
        panic!("first request");
    };
    assert_eq!(first.2, br#"{"lane":0}"#);
    let second = reader
        .next_buffered()
        .expect("parse buffered")
        .expect("a second request");
    assert_eq!(second.2, br#"{"lane":1}"#);
}

#[test]
fn rotation_covers_every_ready_slot_once() {
    for len in 1..8 {
        for start in 0..len {
            let order: Vec<usize> = rotated_order(len, start).collect();
            let mut sorted = order.clone();
            sorted.sort_unstable();
            assert_eq!(sorted, (0..len).collect::<Vec<_>>());
            assert_eq!(order[0], start);
        }
    }
}

/// Local mechanism diagnostic, not a gate: 15 trials of the eight-connection
/// one-releaser release through the production front. The enqueue spread is
/// printed for every trial; no outlier is discarded and no timing assertion
/// is made here (the M3R gate owns the microsecond bound).
#[test]
#[ignore = "local CPU diagnostic; prints the enqueue spread"]
fn probe_eight_last_byte_release_spread() {
    let mut spreads = Vec::new();
    for trial in 0..15 {
        let limit = Arc::new(Limit::bounded(16).expect("limit"));
        let (addr, rx, _, _) = spawn_front(Arc::clone(&limit), Duration::from_secs(2), 16, 16);
        let bodies: Vec<String> = (0..8).map(|lane| format!(r#"{{"lane":{lane}}}"#)).collect();
        let mut clients: Vec<TcpStream> = (0..8).map(|_| connect(addr)).collect();
        for (client, body) in clients.iter_mut().zip(&bodies) {
            let raw = request(body);
            let (head, _) = raw.as_bytes().split_at(raw.len() - 1);
            client.write_all(head).expect("prefix");
        }
        let releaser = std::thread::spawn({
            let mut clients: Vec<TcpStream> = clients
                .iter()
                .map(|client| client.try_clone().expect("clone"))
                .collect();
            let bodies = bodies.clone();
            move || {
                for (client, body) in clients.iter_mut().zip(&bodies) {
                    let raw = request(body);
                    client
                        .write_all(&raw.as_bytes()[raw.len() - 1..])
                        .expect("last byte");
                }
            }
        });
        releaser.join().expect("releaser");
        let mut stamps = Vec::new();
        for _ in 0..8 {
            stamps.push(recv_job(&rx).enqueued_at);
        }
        let min = *stamps.iter().min().expect("stamps");
        let max = *stamps.iter().max().expect("stamps");
        let spread = max.saturating_duration_since(min).as_micros();
        println!("front trial {trial}: spread_us {spread}");
        spreads.push(spread);
    }
    spreads.sort_unstable();
    println!(
        "front summary: min_us {} median_us {} max_us {} trials {}",
        spreads.first().copied().unwrap_or(0),
        spreads.get(spreads.len() / 2).copied().unwrap_or(0),
        spreads.last().copied().unwrap_or(0),
        spreads.len()
    );
}

/// Local fail-before comparator: the removed design (one blocking reader
/// thread per connection) measured with the same release script. This test
/// is evidence that the mechanism, not the timestamp or predicate, changed.
/// It is ignored by default and never used by the gate.
#[test]
#[ignore = "local CPU diagnostic; models the removed thread-per-connection reader"]
fn probe_legacy_thread_per_connection_spread() {
    let mut spreads = Vec::new();
    for trial in 0..15 {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind");
        let addr = listener.local_addr().expect("addr");
        let (tx, rx) = std::sync::mpsc::channel();
        let accept = std::thread::spawn(move || {
            let mut streams = Vec::new();
            for _ in 0..8 {
                let (stream, _) = listener.accept().expect("accept");
                streams.push(stream);
            }
            for mut stream in streams {
                let tx = tx.clone();
                std::thread::spawn(move || {
                    stream
                        .set_read_timeout(Some(Duration::from_secs(2)))
                        .expect("timeout");
                    let request = old_read_http(&mut stream).expect("read").expect("request");
                    let _ = request;
                    let _ = tx.send(Instant::now());
                });
            }
        });
        let bodies: Vec<String> = (0..8).map(|lane| format!(r#"{{"lane":{lane}}}"#)).collect();
        let mut clients: Vec<TcpStream> = (0..8).map(|_| connect(addr)).collect();
        for (client, body) in clients.iter_mut().zip(&bodies) {
            let raw = request(body);
            let (head, _) = raw.as_bytes().split_at(raw.len() - 1);
            client.write_all(head).expect("prefix");
        }
        for (client, body) in clients.iter_mut().zip(&bodies) {
            let raw = request(body);
            client
                .write_all(&raw.as_bytes()[raw.len() - 1..])
                .expect("last byte");
        }
        let mut stamps = Vec::new();
        for _ in 0..8 {
            stamps.push(rx.recv_timeout(Duration::from_secs(3)).expect("stamp"));
        }
        accept.join().expect("accept");
        let min = *stamps.iter().min().expect("stamps");
        let max = *stamps.iter().max().expect("stamps");
        let spread = max.saturating_duration_since(min).as_micros();
        println!("legacy trial {trial}: spread_us {spread}");
        spreads.push(spread);
    }
    spreads.sort_unstable();
    println!(
        "legacy summary: min_us {} median_us {} max_us {} trials {}",
        spreads.first().copied().unwrap_or(0),
        spreads.get(spreads.len() / 2).copied().unwrap_or(0),
        spreads.last().copied().unwrap_or(0),
        spreads.len()
    );
}

/// Read one length-delimited JSON response: its head text and body bytes.
fn read_full_response(stream: &mut TcpStream) -> (String, Vec<u8>) {
    let mut head = Vec::new();
    let mut byte = [0u8; 1];
    while !head.ends_with(b"\r\n\r\n") {
        stream.read_exact(&mut byte).expect("response head");
        head.push(byte[0]);
    }
    let head = String::from_utf8_lossy(&head).into_owned();
    assert!(head.starts_with("HTTP/1.1 200"), "{head}");
    let length: usize = head
        .lines()
        .find_map(|line| line.strip_prefix("Content-Length: "))
        .expect("content length")
        .parse()
        .expect("content length value");
    let mut body = vec![0u8; length];
    stream.read_exact(&mut body).expect("response body");
    (head, body)
}

fn read_json_response(stream: &mut TcpStream) -> Vec<u8> {
    read_full_response(stream).1
}

/// A single-request reply and a pipelined reply differ only in the
/// `Connection` value (close vs keep-alive); every other byte must match.
fn normalized_response(stream: &mut TcpStream) -> Vec<u8> {
    let (head, body) = read_full_response(stream);
    let mut response = head
        .replace("Connection: keep-alive", "Connection: close")
        .into_bytes();
    response.extend_from_slice(&body);
    response
}

/// A dispatcher that echoes each request body as its JSON response, through
/// the same `NetConn` the production handler uses. It is deterministic, so
/// a baseline and a pipelined run can be compared byte for byte.
fn spawn_echo_dispatch(work: Receiver<Job>) {
    std::thread::spawn(move || {
        for job in work {
            let body = body_of(&job);
            let mut conn = super::super::NetConn::new(job.stream);
            conn.reply("200 OK", &body);
        }
    });
}

/// N requests written back-to-back on one connection must each receive the
/// same body as a single request for that prompt, and a further request on
/// the same connection must still be answered. Before this, the reader
/// dropped every byte past the first request, so a pooled/pipelined client
/// got one reply and then EOF.
#[test]
fn pipelined_requests_keep_each_response_byte_exact() {
    for lanes in [2usize, 8, 32] {
        let (addr, work, _, _) = spawn_front(
            Arc::new(Limit::bounded(lanes + 8).expect("limit")),
            Duration::from_secs(2),
            64,
            128,
        );
        spawn_echo_dispatch(work);
        let bodies: Vec<String> = (0..lanes)
            .map(|lane| format!(r#"{{"prompt":"lane-{lane}"}}"#))
            .collect();

        let mut baseline = Vec::with_capacity(lanes);
        for body in &bodies {
            let mut client = connect(addr);
            client
                .write_all(request(body).as_bytes())
                .expect("single request");
            baseline.push(normalized_response(&mut client));
        }

        let mut client = connect(addr);
        let pipelined: String = bodies.iter().map(|body| request(body)).collect();
        client
            .write_all(pipelined.as_bytes())
            .expect("pipelined requests");
        for (lane, expected) in baseline.iter().enumerate() {
            let got = normalized_response(&mut client);
            assert_eq!(
                &got, expected,
                "lanes={lanes} lane={lane}: pipelined response differs from the single-request response"
            );
        }

        // The connection is still usable for the next request, not closed
        // after the buffered pipeline.
        let extra = r#"{"prompt":"after-pipeline"}"#;
        client
            .write_all(request(extra).as_bytes())
            .expect("next request");
        assert_eq!(read_json_response(&mut client), extra.as_bytes());
    }
}

/// A rank front with a metrics snapshot and a dispatch channel the test
/// never drains. A tagged lane in the returned receiver has left the front
/// and is exactly what a dispatch thread inside a running wave holds.
fn spawn_probe_front(
    snapshot: Arc<MetricsSnapshot>,
    cors_origins: Vec<String>,
) -> (std::net::SocketAddr, Receiver<Job>) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (tx, rx) = std::sync::mpsc::sync_channel(8);
    let config = probe_config(snapshot, cors_origins);
    std::thread::spawn(move || {
        run_front(listener, tx, config, Instant::now()).expect("front runs");
    });
    (addr, rx)
}

/// A front config over `snapshot`, for tests that answer without a socket.
fn probe_config(snapshot: Arc<MetricsSnapshot>, cors_origins: Vec<String>) -> FrontConfig {
    let pending: &'static AtomicUsize = Box::leak(Box::new(AtomicUsize::new(0)));
    FrontConfig {
        lane_witness: Default::default(),
        drain: &crate::serve::drain::GLOBAL,
        limit: Arc::new(Limit::bounded(16).expect("limit")),
        read_timeout: Duration::from_secs(5),
        pending_limit: 8,
        pending,
        malformed_reads: Arc::new(AtomicU64::new(0)),
        wave_delivery: Arc::new(super::super::WaveDelivery::default()),
        context_dead: Arc::new(AtomicBool::new(false)),
        graphs_ready: Arc::new(crate::serve::GraphSeedStatus::complete()),
        metrics_snapshot: snapshot,
        cors_origins,
        self_test: None,
    }
}

/// Send one request and read the front's whole answer (every answer here
/// closes the connection): head text and body bytes.
fn exchange(addr: std::net::SocketAddr, request: &str) -> (String, String) {
    let mut client = connect(addr);
    client.write_all(request.as_bytes()).expect("request");
    let mut raw = Vec::new();
    client.read_to_end(&mut raw).expect("response");
    let raw = String::from_utf8_lossy(&raw).into_owned();
    let (head, body) = raw.split_once("\r\n\r\n").expect("head block");
    (head.to_string(), body.to_string())
}

fn header<'a>(head: &'a str, name: &str) -> Option<&'a str> {
    head.lines().find_map(|line| {
        let (key, value) = line.split_once(':')?;
        key.eq_ignore_ascii_case(name).then(|| value.trim())
    })
}

/// The public front's drain contract over real sockets:
/// `/health` carries the state fields, the admin route needs a configured
/// bearer token, and once draining a new request gets `503
/// server_draining` with `Retry-After` without reaching dispatch, while
/// `/health` and `/metrics` still answer.
#[test]
fn a_draining_front_refuses_new_work_and_reports_the_state() {
    if !crate::serve::shutdown::test_clock::isolated_drain_test() {
        return;
    }
    static PENDING: AtomicUsize = AtomicUsize::new(0);
    static DRAIN: super::super::drain::Drain = super::super::drain::Drain::new(&PENDING);
    // One in-flight request keeps the isolated, frozen-clock drain active.
    DRAIN.register_gauge(Arc::new(AtomicU64::new(1)));
    DRAIN.configure(Duration::from_secs(3600));
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (tx, rx) = std::sync::mpsc::sync_channel(8);
    let snapshot = Arc::new(MetricsSnapshot::default());
    snapshot.publish("a_series 1\n".to_string(), "{\"a_series\":1}".to_string());
    let mut config = probe_config(snapshot, Vec::new());
    config.drain = &DRAIN;
    std::thread::spawn(move || {
        run_front(listener, tx, config, Instant::now()).expect("front runs");
    });

    let (head, body) = exchange(addr, "GET /health HTTP/1.1\r\nHost: test\r\n\r\n");
    assert!(head.starts_with("HTTP/1.1 200 OK"), "{head}");
    let health: serde_json::Value = serde_json::from_str(&body).expect("health JSON");
    assert_eq!(health["status"], "ok", "the old fields stay: {body}");
    assert_eq!(health["state"], "serving");
    assert_eq!(health["retry_after_s"], 0);
    assert_eq!(health["active_requests"], 1);
    assert_eq!(header(&head, "Retry-After"), None);

    let admin = |authorization: &str| {
        exchange(
            addr,
            &format!(
                "POST /admin/drain HTTP/1.1\r\nHost: test\r\n{authorization}\
                 Content-Length: 0\r\n\r\n"
            ),
        )
    };
    let (head, _) = admin("Authorization: Bearer anything\r\n");
    assert!(
        head.starts_with("HTTP/1.1 403 Forbidden"),
        "no token configured: {head}"
    );
    DRAIN.set_keys(Arc::new(super::super::api_keys::ApiKeys::from_plain("k-1")));
    let (head, _) = admin("");
    assert!(head.starts_with("HTTP/1.1 401 Unauthorized"), "{head}");
    let (head, _) = admin("Authorization: Bearer k-2\r\n");
    assert!(head.starts_with("HTTP/1.1 401 Unauthorized"), "{head}");
    assert!(!DRAIN.draining(), "a refused admin call must not drain");
    let (head, body) = admin("Authorization: Bearer k-1\r\n");
    assert!(head.starts_with("HTTP/1.1 202 Accepted"), "{head}");
    let accepted: serde_json::Value = serde_json::from_str(&body).expect("admin JSON");
    assert_eq!(accepted["state"], "draining");

    let (head, body) = exchange(addr, &request("{\"messages\":[]}"));
    assert!(
        head.starts_with("HTTP/1.1 503 Service Unavailable"),
        "{head}"
    );
    let retry: u64 = header(&head, "Retry-After")
        .expect("a refusal names when to retry")
        .parse()
        .expect("seconds");
    assert_eq!(retry, DRAIN.timeout().as_secs(), "the drain clock hasn't advanced");
    let refusal: serde_json::Value = serde_json::from_str(&body).expect("refusal JSON");
    assert_eq!(
        refusal["error"]["code"],
        super::super::drain::CODE,
        "{body}"
    );
    assert!(
        matches!(rx.try_recv(), Err(std::sync::mpsc::TryRecvError::Empty)),
        "a refused request must never reach dispatch"
    );

    let (head, body) = exchange(addr, "GET /health HTTP/1.1\r\nHost: test\r\n\r\n");
    assert!(
        head.starts_with("HTTP/1.1 503 Service Unavailable"),
        "{head}"
    );
    let health_retry: u64 = header(&head, "Retry-After").expect("health retry header")
        .parse().expect("seconds");
    let health: serde_json::Value = serde_json::from_str(&body).expect("health JSON");
    assert_eq!(health["state"], "draining", "{body}");
    assert_eq!(health["active_requests"], 1);
    assert_eq!(health["retry_after_s"], health_retry, "{body}");
    assert_eq!(health_retry, retry, "the same drain clock answers health");

    let (head, body) = exchange(addr, "GET /metrics HTTP/1.1\r\nHost: test\r\n\r\n");
    assert!(
        head.starts_with("HTTP/1.1 200 OK"),
        "a scrape still answers: {head}"
    );
    assert_eq!(body, "a_series 1\n");
}

/// The front answers `/metrics` from the dispatch thread's snapshot, but
/// the Engram residency series moves without a wave (the boot's pass runs
/// on its own thread), so it is filled in live. A boot without a warm
/// keeps the snapshot's bytes exactly.
#[test]
fn the_resident_fragment_is_appended_live_to_both_metrics_documents() {
    let snapshot = Arc::new(MetricsSnapshot::default());
    snapshot.publish("a_series 1\n".to_string(), "{\"a_series\":1}".to_string());
    let config = probe_config(Arc::clone(&snapshot), Vec::new());

    let none = metrics_response_with(
        "GET",
        "/metrics",
        "",
        &config,
        crate::engram_resident::EngramResidentCounters::default(),
    )
    .expect("the snapshot answers");
    assert!(none.ends_with("a_series 1\n"), "{none}");
    assert!(!none.contains("ember_engram_resident_"), "{none}");

    let running = crate::engram_resident::EngramResidentCounters {
        active: true,
        state: "running",
        total_bytes: 2048,
        warmed_bytes: 1024,
        resident_bytes: 512,
        locked_bytes: 0,
        settle_rounds: 1,
        rewarmed_bytes: 256,
        unsettled_bytes: 0,
    };
    let text = metrics_response_with("GET", "/metrics", "", &config, running).expect("text");
    assert!(
        text.ends_with("ember_engram_warm{state=\"warming\"} 1\n"),
        "the /health token is a gauge:\n{text}"
    );
    assert!(
        text.contains("\nember_engram_resident_state{state=\"running\"} 1\n"),
        "{text}"
    );
    assert!(
        text.contains("\nember_engram_resident_fraction 0.250000\n"),
        "{text}"
    );
    for (name, value) in [
        ("ember_engram_resident_bytes", 512),
        ("ember_engram_resident_total_bytes", 2048),
        ("ember_engram_resident_warmed_bytes_total", 1024),
        ("ember_engram_resident_locked_bytes", 0),
        ("ember_engram_resident_settle_rounds", 1),
        ("ember_engram_resident_rewarmed_bytes_total", 256),
        ("ember_engram_resident_unsettled_bytes", 0),
        ("ember_engram_resident_done", 0),
    ] {
        assert!(
            text.contains(&format!("\n{name} {value}\n")),
            "{name}:\n{text}"
        );
    }
    let json = metrics_response_with("GET", "/metrics?format=json", "", &config, running)
        .expect("json");
    let body = json.split("\r\n\r\n").nth(1).expect("json body");
    let value: serde_json::Value = serde_json::from_str(body).expect("the JSON body parses");
    assert_eq!(value["a_series"], 1);
    assert_eq!(value["ember_engram_resident_bytes"], 512);
    assert_eq!(value["ember_engram_resident_fraction"], 0.25);
    assert_eq!(value["ember_engram_resident_state{state=\"running\"}"], 1);
    assert_eq!(value["ember_engram_resident_rewarmed_bytes_total"], 256);
    assert_eq!(value["ember_engram_warm{state=\"warming\"}"], 1);
}

/// The single-rank `/health` body keeps `status` and carries the warm
/// view, which moves from `warming` to `done` without a status change.
#[test]
fn health_reports_the_engram_warm_state() {
    use crate::engram_resident::EngramResidentCounters;
    // A drain private to this test: the process-wide GLOBAL one collects
    // gauges and request tickets from sibling tests, so its live fields
    // are not this probe's to assert.
    static PENDING: AtomicUsize = AtomicUsize::new(0);
    static DRAIN: super::super::drain::Drain = super::super::drain::Drain::new(&PENDING);
    let mut config = probe_config(Arc::new(MetricsSnapshot::default()), Vec::new());
    config.drain = &DRAIN;
    let warming = EngramResidentCounters {
        active: true,
        state: "running",
        total_bytes: 2048,
        warmed_bytes: 1024,
        resident_bytes: 512,
        locked_bytes: 0,
        ..EngramResidentCounters::default()
    };
    let response =
        health_response_with("GET", "/health", "", &config, Some(warming)).expect("health");
    assert!(response.starts_with("HTTP/1.1 200 OK\r\n"), "{response}");
    let body = response.split_once("\r\n\r\n").expect("body").1;
    let value: serde_json::Value = serde_json::from_str(body).expect("health JSON");
    // The private drain has no gauge, no queued job and no request ticket,
    // so both live fields are this probe's own and belong in the exact
    // document.
    assert_eq!(
        value,
        serde_json::json!({
            "status": "ok",
            "engram_warm": {
                "state": "warming",
                "resident_bytes": 512,
                "total_bytes": 2048,
                "unsettled_bytes": 0,
            },
            "graphs_ready": true,
            "graphs_seeded": 0,
            "graphs_lazy": 0,
            "graphs_lazy_reason": "none",
            "self_test": {"state": "off"},
            "state": "serving",
            "retry_after_s": 0,
            "active_requests": 0,
            "oldest_request_age_ms": 0,
        })
    );

    let done = EngramResidentCounters {
        state: "done",
        ..warming
    };
    let response =
        health_response_with("GET", "/health", "", &config, Some(done)).expect("health");
    assert!(response.starts_with("HTTP/1.1 200 OK\r\n"), "{response}");
    let body = response.split_once("\r\n\r\n").expect("body").1;
    let value: serde_json::Value = serde_json::from_str(body).expect("health JSON");
    assert_eq!(value["status"], "ok");
    assert_eq!(value["engram_warm"]["state"], "done");
    assert_eq!(value["engram_warm"]["resident_bytes"], 512);
}

/// In a four-rank world every front answers `/health` itself, so the four
/// polls sample the shared warm at different instants. The bodies differ
/// in bytes and can straddle the finish; the world comparator must agree,
/// and rank 0's answer is the one the world publishes.
#[test]
fn four_rank_health_warm_views_agree_through_the_world_compare() {
    use crate::engram_resident::EngramResidentCounters;
    // Four polls of one process-wide drain would sample whatever sibling
    // tests held at each instant. A private drain keeps the rank-local
    // fields identical, so the only differences left are the warm bytes
    // the comparator normalizes.
    static PENDING: AtomicUsize = AtomicUsize::new(0);
    static DRAIN: super::super::drain::Drain = super::super::drain::Drain::new(&PENDING);
    let mut config = probe_config(Arc::new(MetricsSnapshot::default()), Vec::new());
    config.drain = &DRAIN;
    for (state, token) in [("running", "warming"), ("done", "done")] {
        let mut bodies = Vec::new();
        for rank in 0..4u64 {
            let counters = EngramResidentCounters {
                active: true,
                state,
                total_bytes: 183 << 30,
                warmed_bytes: rank << 30,
                resident_bytes: rank << 28,
                locked_bytes: 0,
                ..EngramResidentCounters::default()
            };
            let response = health_response_with("GET", "/health", "", &config, Some(counters))
                .expect("health");
            assert!(response.starts_with("HTTP/1.1 200 OK\r\n"), "{response}");
            let body = response.split_once("\r\n\r\n").expect("body").1;
            let value: serde_json::Value = serde_json::from_str(body).expect("health JSON");
            assert_eq!(value["status"], "ok");
            assert_eq!(
                value["active_requests"], 0,
                "rank {rank}: the private drain is idle"
            );
            assert_eq!(value["engram_warm"]["state"], token, "rank {rank}");
            assert_eq!(
                value["engram_warm"]["resident_bytes"],
                rank << 28,
                "rank {rank} reports its own sample"
            );
            bodies.push(body.to_string());
        }
        for rank in 1..bodies.len() {
            assert!(
                crate::world_proxy::bodies_agree(bodies[0].as_bytes(), bodies[rank].as_bytes()),
                "{state}: rank {rank} would abort the world"
            );
        }
    }
}

/// A snapshot that stops parsing is a 500 on the front, not a scrape that
/// falls through to the dispatch queue: the live residency append needs a
/// JSON document to edit, and a queued scrape would hide the breakage.
#[test]
fn a_broken_metrics_snapshot_answers_500() {
    let snapshot = Arc::new(MetricsSnapshot::default());
    snapshot.publish("a_series 1\n".to_string(), "{not json".to_string());
    let config = probe_config(snapshot, Vec::new());
    let running = crate::engram_resident::EngramResidentCounters {
        active: true,
        state: "running",
        total_bytes: 2048,
        warmed_bytes: 1024,
        resident_bytes: 512,
        locked_bytes: 0,
        ..crate::engram_resident::EngramResidentCounters::default()
    };
    let response = metrics_response_with("GET", "/metrics?format=json", "", &config, running)
        .expect("the front answers the broken document");
    assert!(
        response.starts_with("HTTP/1.1 500 Internal Server Error\r\n"),
        "{response}"
    );
    assert!(
        response.ends_with("metrics snapshot unavailable\n"),
        "{response}"
    );
}

fn wave_lane_request(lane: usize, lanes: usize) -> String {
    format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\n\
         Content-Type: application/json\r\n\
         X-Ember-Wave-Id: 41\r\nX-Ember-Wave-Lane: {lane}\r\n\
         X-Ember-Wave-Lanes: {lanes}\r\nContent-Length: 2\r\n\r\n{{}}"
    )
}

fn probe(addr: std::net::SocketAddr, request: &str) -> (String, Vec<u8>) {
    let mut client = connect(addr);
    client.write_all(request.as_bytes()).expect("probe request");
    read_full_response(&mut client)
}

/// A `HEAD` reply: the head and any bytes after it. The front closes the
/// connection after the response, so reading to EOF is bounded.
fn probe_head(addr: std::net::SocketAddr, request: &str) -> (String, Vec<u8>) {
    let mut client = connect(addr);
    client.write_all(request.as_bytes()).expect("probe request");
    let mut raw = Vec::new();
    client.read_to_end(&mut raw).expect("head response");
    let split = raw
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .map(|at| at + 4)
        .expect("head block");
    (
        String::from_utf8_lossy(&raw[..split]).into_owned(),
        raw[split..].to_vec(),
    )
}

/// Four rank fronts, each holding one live 32-lane wave's lane in its
/// dispatch channel, answer `/metrics` and `/health` on their own threads.
///
/// The dispatch consumer is never driven, which is the front's view of a
/// rank inside a wave: the lane has left the front and no response exists
/// yet. A scrape that still went through dispatch would park here for the
/// test's read timeout. The front must answer from the snapshot the
/// dispatch thread published, take no queue slot, and expose the same
/// Prometheus text, JSON and HEAD shapes the rank route does. This is the
/// four-rank CPU check FLIPCHECK risk 12 asks for.
#[test]
fn four_rank_fronts_answer_metrics_while_a_wave_lane_holds_dispatch() {
    const RANKS: usize = 4;
    let mut fronts = Vec::with_capacity(RANKS);
    let mut live_lanes = Vec::with_capacity(RANKS);
    for rank in 0..RANKS {
        let snapshot = Arc::new(MetricsSnapshot::default());
        let text =
            format!("# TYPE ember_requests_total counter\nember_requests_total {rank}\n");
        let json = format!("{{\"ember_requests_total\":{rank}}}");
        snapshot.publish(text, json);
        let published_at = snapshot.load().expect("snapshot was published").rendered_at;
        let (addr, rx) = spawn_probe_front(Arc::clone(&snapshot), Vec::new());
        // Keep the dispatched job live and unanswered throughout the scrapes.
        let mut lane = connect(addr);
        lane.write_all(wave_lane_request(rank, 32).as_bytes())
            .expect("wave lane");
        let job = recv_job(&rx);
        assert_eq!(
            job.wave,
            Some(super::super::WaveTag {
                id: 41,
                lane: rank,
                lanes: 32,
            }),
            "rank {rank}: the held lane is the wave's"
        );
        live_lanes.push((lane, job));
        fronts.push((addr, rx, snapshot, published_at));
    }

    for (rank, (addr, rx, snapshot, published_at)) in fronts.iter().enumerate() {
        let (head, body) = probe(*addr, "GET /metrics HTTP/1.1\r\nHost: test\r\n\r\n");
        assert!(
            head.starts_with("HTTP/1.1 200 OK"),
            "rank {rank}: the scrape is refused: {head}"
        );
        assert!(
            head.contains("Content-Type: text/plain; version=0.0.4"),
            "rank {rank}: wrong metrics content type: {head}"
        );
        assert_eq!(
            body,
            format!("# TYPE ember_requests_total counter\nember_requests_total {rank}\n")
                .as_bytes(),
            "rank {rank}: the scrape names the published snapshot"
        );
        assert!(
            rx.try_recv().is_err(),
            "rank {rank}: the scrape took a dispatch slot"
        );
        assert_eq!(
            snapshot.load().expect("the published snapshot").rendered_at,
            *published_at,
            "rank {rank}: the scrape did not replace the dispatch snapshot"
        );

        let (head, body) = probe(
            *addr,
            "GET /metrics?format=json HTTP/1.1\r\nHost: test\r\n\
             Accept: application/json\r\n\r\n",
        );
        assert!(head.starts_with("HTTP/1.1 200 OK"), "rank {rank}: {head}");
        assert!(
            head.contains("Content-Type: application/json"),
            "rank {rank}: {head}"
        );
        assert_eq!(
            body,
            format!("{{\"ember_requests_total\":{rank}}}").as_bytes(),
            "rank {rank}: the JSON document"
        );

        let text_len =
            format!("# TYPE ember_requests_total counter\nember_requests_total {rank}\n").len();
        let (head, body) = probe_head(*addr, "HEAD /metrics HTTP/1.1\r\nHost: test\r\n\r\n");
        assert!(
            head.starts_with("HTTP/1.1 200 OK")
                && head.contains(&format!("Content-Length: {text_len}")),
            "rank {rank}: HEAD keeps the document's headers: {head}"
        );
        assert!(body.is_empty(), "rank {rank}: HEAD wrote a body");

        let (head, _) = probe(*addr, "GET /health HTTP/1.1\r\nHost: test\r\n\r\n");
        assert!(
            head.starts_with("HTTP/1.1 200 OK"),
            "rank {rank}: health was queued behind the wave: {head}"
        );

        // A republish is visible at once; the front renders nothing.
        snapshot.publish(
            "ember_requests_total 99\n".into(),
            "{\"ember_requests_total\":99}".into(),
        );
        let (_, body) = probe(*addr, "GET /metrics HTTP/1.1\r\nHost: test\r\n\r\n");
        assert_eq!(body, b"ember_requests_total 99\n");
        assert!(
            rx.try_recv().is_err(),
            "rank {rank}: a republished scrape took a dispatch slot"
        );
    }

    // An explicit format the rank route refuses is not silently answered
    // from the cache: it keeps the dispatch path, so the client receives
    // the route's typed 400 rather than a different document.
    let (addr, rx, _, _) = &fronts[0];
    let mut client = connect(*addr);
    client
        .write_all(b"GET /metrics?format=xml HTTP/1.1\r\nHost: test\r\n\r\n")
        .expect("refused-format request");
    let job = recv_job(rx);
    assert_eq!(
        job.request.as_ref().expect("parsed request").1,
        "/metrics?format=xml",
        "an unknown format keeps the rank route's refusal"
    );
    drop(client);
    drop(live_lanes);
}

/// A lane's completion record is readable while the dispatch loop holds a
/// wave: the front answers `/internal/lane` from the shared table, the same
/// shape the dispatch route serves. Without this route the world front's
/// per-lane witness read would queue behind the wave and every lane would
/// still wait for the cohort.
#[test]
fn the_front_serves_a_lane_record_while_a_wave_holds_dispatch() {
    let table = super::super::LaneWitnessTable::default();
    let digest = super::super::lane_witness_digest(&[11, 22], 33, 3);
    table.record(
        "1.abcdef".to_string(),
        super::super::LaneWitnessRecord {
            digest: digest.clone(),
            tokens: 2,
            usage: 3,
            exact: true,
            ambiguous: false,
        },
    );
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (tx, _work) = std::sync::mpsc::sync_channel::<Job>(8);
    let mut config = probe_config(Arc::new(MetricsSnapshot::default()), Vec::new());
    config.lane_witness = table;
    std::thread::spawn(move || {
        run_front(listener, tx, config, Instant::now()).expect("front runs");
    });
    let (head, body) = probe(
        addr,
        "GET /internal/lane?stamp=1.abcdef HTTP/1.1\r\nHost: test\r\n\r\n",
    );
    assert!(head.starts_with("HTTP/1.1 200 OK"), "{head}");
    let record: serde_json::Value = serde_json::from_slice(&body).expect("record JSON");
    assert_eq!(record["tokens"], 2);
    assert_eq!(record["usage"], 3);
    assert_eq!(record["digest"], digest);
    let (head, body) = probe(
        addr,
        "GET /internal/lane?stamps=1.abcdef HTTP/1.1\r\nHost: test\r\n\r\n",
    );
    assert!(head.starts_with("HTTP/1.1 200 OK"), "{head}");
    let cohort: serde_json::Value = serde_json::from_slice(&body).expect("cohort JSON");
    assert_eq!(cohort["lanes"], 1);
    assert_eq!(cohort["exact"], true);
}

/// The front writes `/health` and `/metrics` itself, before dispatch, so
/// their browser grant cannot come from the route writers. The front must
/// read the same `--cors-origin` list: chat-demo's page can poll health
/// and scrape metrics from its own origin, and a missing grant turns a
/// `200` into a network error there. An unlisted or absent `Origin` must
/// leave the bytes unchanged, and a probe must still take no dispatch
/// slot.
#[test]
fn front_probe_answers_carry_the_configured_cors_grant() {
    let snapshot = Arc::new(MetricsSnapshot::default());
    snapshot.publish(
        "ember_requests_total 7\n".into(),
        "{\"ember_requests_total\":7}".into(),
    );
    let (addr, rx) =
        spawn_probe_front(Arc::clone(&snapshot), vec!["http://ui.example".to_string()]);
    for (request, granted) in [
        (
            "GET /health HTTP/1.1\r\nHost: test\r\nOrigin: http://ui.example\r\n\r\n",
            true,
        ),
        (
            "GET /health HTTP/1.1\r\nHost: test\r\nOrigin: http://other.example\r\n\r\n",
            false,
        ),
        ("GET /health HTTP/1.1\r\nHost: test\r\n\r\n", false),
        (
            "GET /metrics HTTP/1.1\r\nHost: test\r\nOrigin: http://ui.example\r\n\r\n",
            true,
        ),
        (
            "GET /metrics HTTP/1.1\r\nHost: test\r\nOrigin: http://other.example\r\n\r\n",
            false,
        ),
    ] {
        let (head, _) = probe(addr, request);
        let echoed = head.lines().any(|line| {
            line.eq_ignore_ascii_case("Access-Control-Allow-Origin: http://ui.example")
        });
        let vary = head
            .lines()
            .any(|line| line.eq_ignore_ascii_case("Vary: Origin"));
        assert_eq!(echoed, granted, "{request}: {head}");
        assert_eq!(vary, granted, "{request}: {head}");
        assert!(
            rx.try_recv().is_err(),
            "{request}: a front probe took a dispatch slot"
        );
    }

    // `HEAD /metrics` keeps the borrowed document's headers, grant included,
    // and writes no body.
    let (head, body) = probe_head(
        addr,
        "HEAD /metrics HTTP/1.1\r\nHost: test\r\nOrigin: http://ui.example\r\n\r\n",
    );
    assert!(head.starts_with("HTTP/1.1 200"), "{head}");
    assert!(
        head.lines().any(|line| {
            line.eq_ignore_ascii_case("Access-Control-Allow-Origin: http://ui.example")
        }),
        "{head}"
    );
    assert!(
        head.lines()
            .any(|line| line.eq_ignore_ascii_case("Vary: Origin")),
        "{head}"
    );
    assert!(body.is_empty(), "HEAD wrote a body");

    // Off remains the default: with no origin configured the probe writes
    // no CORS header and no `Vary`, whatever `Origin` the client sends.
    let (addr, _rx) = spawn_probe_front(snapshot, Vec::new());
    let (head, _) = probe(
        addr,
        "GET /health HTTP/1.1\r\nHost: test\r\nOrigin: http://ui.example\r\n\r\n",
    );
    assert!(
        !head.to_ascii_lowercase().contains("access-control-"),
        "{head}"
    );
    assert!(
        !head.to_ascii_lowercase().contains("vary: origin"),
        "{head}"
    );
}

/// A request that completed at the front after a stop was requested is
/// answered by the front's own typed `503 server_shutdown`, not by
/// dispatch. Its header block is already read, so the front must thread
/// the matched grant into that writer: otherwise a browser sees a network
/// failure instead of the contract's `503`. An unlisted or absent `Origin`
/// keeps the refusal ungranted.
///
/// Drives `refuse_stopped_handoff`, the function both handoff seams call
/// when [`crate::serve::shutdown::requested`] is set: the header block is
/// the test's, and the writer derives the grant from it, so a seam that
/// stopped passing the request cannot stay green here.
#[test]
fn front_shutdown_refusal_carries_the_configured_cors_grant() {
    let config = probe_config(
        Arc::new(MetricsSnapshot::default()),
        vec!["http://ui.example".to_string()],
    );
    for (headers, granted) in [
        ("Origin: http://ui.example\r\n", true),
        ("Origin: http://other.example\r\n", false),
        ("", false),
    ] {
        let (mut front, mut client) = socket_pair();
        let request: super::HttpRequest = (
            "POST".to_string(),
            "/v1/chat/completions".to_string(),
            Vec::new(),
            headers.to_string(),
        );
        refuse_stopped_handoff(&mut front, &request, &config);
        drop(front);
        let mut raw = Vec::new();
        client.read_to_end(&mut raw).expect("shutdown response");
        let response = String::from_utf8_lossy(&raw);
        assert!(
            response.starts_with("HTTP/1.1 503 Service Unavailable\r\n"),
            "{headers}: {response}"
        );
        assert!(
            response.contains("\"code\":\"server_shutdown\""),
            "{headers}: {response}"
        );
        let echoed = response.lines().any(|line| {
            line.eq_ignore_ascii_case("Access-Control-Allow-Origin: http://ui.example")
        });
        let vary = response
            .lines()
            .any(|line| line.eq_ignore_ascii_case("Vary: Origin"));
        assert_eq!(echoed, granted, "{headers}: {response}");
        assert_eq!(vary, granted, "{headers}: {response}");
    }
}

/// The four front-thread series move with sockets, not with the dispatch
/// thread: another test's live connection changes `ember_connections_active`
/// between the eager render and the scrape, and the same is true of the
/// rejection/timeout counters. The deferred snapshot freezes the dispatch
/// data; compare these series by presence, not by their live value.
const LIVE_FRONT_SERIES: [&str; 4] = [
    "ember_connections_active",
    "ember_connection_rejections_total",
    "ember_connection_rejections_dropped_total",
    "ember_http_timeouts_total",
];

fn zero_live_front_text(body: &str) -> String {
    let mut out = String::with_capacity(body.len());
    for line in body.lines() {
        let name = line.split(['{', ' ']).next().unwrap_or("");
        if LIVE_FRONT_SERIES.contains(&name) {
            if let Some((head, _)) = line.rsplit_once(' ') {
                out.push_str(head);
                out.push_str(" 0\n");
                continue;
            }
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

fn zero_live_front_json(value: &mut serde_json::Value) {
    for name in LIVE_FRONT_SERIES {
        if let Some(slot) = value.get_mut(name) {
            *slot = serde_json::json!(0);
        }
    }
}

#[test]
fn deferred_metrics_snapshot_matches_eager_render_and_isolates_later_mutations() {
    let snapshot = Arc::new(MetricsSnapshot::default());
    let mut serving = crate::serve::tests::replay_dsv41_serving(&[], false);
    serving.metrics_snapshot = Some(Arc::clone(&snapshot));
    serving.metrics.requests = 19;
    serving.metrics.prompt_tokens = 2500;
    serving.metrics.completion_tokens = 420;
    serving.metrics.admission_classes.insert("join", 5);
    serving.metrics.token_usage.insert(
        Arc::from("parity-host"),
        super::super::TokenUsage {
            requests: 19,
            prompt_tokens: 2500,
            completion_tokens: 420,
            cached_tokens: 1000,
        },
    );
    let prefix = serving.prefix_metrics_view();
    let hygiene = serving.hygiene_counters();
    let perf = serving.perf_summary();
    let inactive = crate::engram_resident::EngramResidentCounters::default();
    let eager_text = super::super::metrics_body_serving_with_summaries(
        &serving.metrics,
        serving.kv_pool.as_ref(),
        prefix.as_ref(),
        hygiene,
        inactive,
        serving.planner_summary.as_ref(),
        Some(&perf),
    );
    let eager_json = super::super::metrics_json_serving_with_summaries(
        &serving.metrics,
        serving.kv_pool.as_ref(),
        prefix.as_ref(),
        hygiene,
        inactive,
        serving.planner_summary.as_ref(),
        Some(&perf),
    );
    serving.publish_metrics_snapshot();
    // Later mutations on Serving must not bleed into the already-published snapshot.
    serving.metrics.requests = 9999;
    serving.metrics.active_requests.store(77, Ordering::Relaxed);

    let config = probe_config(Arc::clone(&snapshot), Vec::new());
    let resp_text = metrics_response_with("GET", "/metrics", "", &config, inactive).expect("text");
    assert_eq!(
        zero_live_front_text(resp_text.split_once("\r\n\r\n").unwrap().1),
        zero_live_front_text(&eager_text)
    );

    let resp_json =
        metrics_response_with("GET", "/metrics?format=json", "", &config, inactive).expect("json");
    let mut eager_json_value = eager_json.clone();
    zero_live_front_json(&mut eager_json_value);
    let mut resp_json_value: serde_json::Value =
        serde_json::from_str(resp_json.split_once("\r\n\r\n").unwrap().1)
            .expect("the scrape JSON parses");
    zero_live_front_json(&mut resp_json_value);
    assert_eq!(resp_json_value, eager_json_value);

    let running = crate::engram_resident::EngramResidentCounters {
        active: true,
        state: "running",
        total_bytes: 4096,
        warmed_bytes: 2048,
        resident_bytes: 1024,
        locked_bytes: 512,
        settle_rounds: 1,
        rewarmed_bytes: 256,
        unsettled_bytes: 0,
    };
    let mut want_engram_json = eager_json.clone();
    crate::engram_resident::insert_json(&mut want_engram_json, running);
    zero_live_front_json(&mut want_engram_json);
    let resp_engram =
        metrics_response_with("GET", "/metrics?format=json", "", &config, running).expect("engram");
    let mut resp_engram_json: serde_json::Value =
        serde_json::from_str(resp_engram.split_once("\r\n\r\n").unwrap().1)
            .expect("the Engram scrape JSON parses");
    zero_live_front_json(&mut resp_engram_json);
    assert_eq!(resp_engram_json, want_engram_json);

    let mut want_engram_text = eager_text;
    crate::engram_resident::append_text(&mut want_engram_text, running);
    let resp_engram_text =
        metrics_response_with("GET", "/metrics", "", &config, running).expect("engram text");
    assert_eq!(
        zero_live_front_text(resp_engram_text.split_once("\r\n\r\n").unwrap().1),
        zero_live_front_text(&want_engram_text)
    );
}

#[test]
fn lane_witness_direct_json_matches_serde_dom() {
    static LANE_TEST_PENDING: AtomicUsize = AtomicUsize::new(0);
    let witness = super::super::LaneWitnessTable::default();
    witness.record(
        "s1".to_string(),
        super::super::LaneWitnessRecord {
            digest: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".to_string(),
            tokens: 3,
            usage: 3,
            exact: true,
            ambiguous: false,
        },
    );
    witness.record(
        "s2".to_string(),
        super::super::LaneWitnessRecord {
            digest: "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210".to_string(),
            tokens: 2,
            usage: 2,
            exact: false,
            ambiguous: false,
        },
    );
    let config = FrontConfig {
        lane_witness: witness,
        drain: &crate::serve::drain::GLOBAL,
        limit: Arc::new(Limit::unbounded_diagnostics()),
        read_timeout: Duration::from_secs(5),
        pending_limit: 4,
        pending: &LANE_TEST_PENDING,
        malformed_reads: Arc::new(AtomicU64::new(0)),
        wave_delivery: Arc::new(super::super::WaveDelivery::default()),
        context_dead: Arc::new(AtomicBool::new(false)),
        graphs_ready: Arc::new(crate::serve::GraphSeedStatus::complete()),
        metrics_snapshot: Arc::new(MetricsSnapshot::default()),
        cors_origins: Vec::new(),
        self_test: None,
    };
    let rec = config.lane_witness.lookup("s1").unwrap();
    let got_single = lane_witness_response("GET", "/internal/lane?stamp=s1", "", &config).unwrap();
    let want_single_body = serde_json::json!({
        "tokens": rec.tokens,
        "usage": rec.usage,
        "exact": rec.exact,
        "digest": rec.digest,
    })
    .to_string();
    assert_eq!(
        got_single.split_once("\r\n\r\n").unwrap().1,
        want_single_body
    );

    let (cohort_digest, cohort_exact) =
        super::super::cohort_witness_digest(&config.lane_witness, &["s1", "s2"]).unwrap();
    let got_cohort =
        lane_witness_response("GET", "/internal/lane?stamps=s1,s2", "", &config).unwrap();
    let want_cohort_body = serde_json::json!({
        "lanes": 2usize,
        "exact": cohort_exact,
        "digest": cohort_digest,
    })
    .to_string();
    assert_eq!(
        got_cohort.split_once("\r\n\r\n").unwrap().1,
        want_cohort_body
    );
    let got_head =
        lane_witness_response("HEAD", "/internal/lane?stamps=s1,s2", "", &config).unwrap();
    assert!(got_head.ends_with("\r\n\r\n"));
    assert!(got_head.contains(&format!("Content-Length: {}", want_cohort_body.len())));

    // Escaped characters in `push_json_str` match `serde_json::to_string`.
    let mut escaped = String::new();
    push_json_str(&mut escaped, "a\"b\\c\nd");
    assert_eq!(escaped, serde_json::to_string("a\"b\\c\nd").unwrap());
}
