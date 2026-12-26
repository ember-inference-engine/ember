use super::*;
use serde_json::Value;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};

fn json_document(rank: usize) -> String {
    json_document_with_errors(rank, 0)
}

fn json_document_with_errors(rank: usize, errors: u64) -> String {
    let n = (rank + 1) as u64;
    let mut document = serde_json::json!({
        "ember_requests_total": n,
        "ember_errors_total": n + errors,
        "ember_completion_tokens_total": n * 2,
        "ember_active_requests": n,
        "ember_prefill_seconds": n as f64 / 4.0,
        "ember_queue_rejections_total": n * 10,
        "ember_connections_active": n * 20,
        "ember_request_duration_seconds_count": n,
        "ember_request_duration_seconds_sum": n as f64 / 4.0,
        "ember_engram_gather_rows_total": n * 100,
        "ember_planner_world_rounds_total{lanes=\"1\"}": n * 7,
        "ember_gate_degraded_total": n * 5,
        "ember_round_shape_rounds_total{lanes=\"1\",shape=\"dense\"}": n * 9,
        "ember_kv_pool_capacity_pages": n * 10,
        "ember_kv_pool_watermark_pages": ([4, 8, 6, 2][rank]),
        "ember_prefix_live_entries": n,
        "ember_session_cache_admission_hits_total": n * 10,
        "ember_session_cache_world_misses_total": n,
        "ember_session_cache_true_hits_total": n * 1_000,
        "ember_session_cache_session_tokens{slot=\"7\"}": n,
        "ember_step_device_seconds_count": n * 3
    });
    let object = document.as_object_mut().unwrap();
    if rank == 0 {
        object.insert(
            "ember_token_requests_total{token=\"shared\"}".into(),
            Value::from(1),
        );
        object.insert(
            "ember_token_requests_total{token=\"leader\"}".into(),
            Value::from(5),
        );
    } else if rank == 1 {
        object.insert(
            "ember_token_requests_total{token=\"shared\"}".into(),
            Value::from(3),
        );
        object.insert(
            "ember_token_requests_total{token=\"follower\"}".into(),
            Value::from(7),
        );
        object.insert(
            "ember_lazy_instantiations_total{graph=\"decode1\"}".into(),
            Value::from(3),
        );
    } else {
        object.insert("ember_token_requests_total".into(), Value::from(0));
    }
    if rank != 1 {
        object.insert("ember_lazy_instantiations_total".into(), Value::from(0));
    }
    document.to_string()
}

fn prometheus_document(rank: usize) -> String {
    prometheus_document_with_errors(rank, 0)
}

fn prometheus_document_with_errors(rank: usize, errors: u64) -> String {
    let n = (rank + 1) as u64;
    let tokens = match rank {
        0 => "ember_token_requests_total{token=\"shared\"} 1\n\
              ember_token_requests_total{token=\"leader\"} 5\n"
            .to_string(),
        1 => "ember_token_requests_total{token=\"shared\"} 3\n\
              ember_token_requests_total{token=\"follower\"} 7\n"
            .to_string(),
        _ => "ember_token_requests_total 0\n".to_string(),
    };
    let lazy = if rank == 1 {
        "ember_lazy_instantiations_total{graph=\"decode1\"} 3\n"
    } else {
        "ember_lazy_instantiations_total 0\n"
    };
    format!(
        "# HELP ember_requests_total Completed requests.\n\
         # TYPE ember_requests_total counter\n\
         ember_requests_total {n}\n\
         ember_errors_total {}\n\
         ember_completion_tokens_total {}\n\
         ember_active_requests {n}\n\
         ember_prefill_seconds {}\n\
         ember_queue_rejections_total {}\n\
         ember_connections_active {}\n\
         # TYPE ember_request_duration_seconds histogram\n\
         ember_request_duration_seconds_bucket{{le=\"0.01\"}} {n}\n\
         ember_request_duration_seconds_bucket{{le=\"+Inf\"}} {n}\n\
         ember_request_duration_seconds_sum {}\n\
         ember_request_duration_seconds_count {n}\n\
         {tokens}\
         {lazy}\
         ember_engram_gather_rows_total {}\n\
         ember_planner_world_rounds_total{{lanes=\"1\"}} {}\n\
         ember_gate_degraded_total {}\n\
         ember_round_shape_rounds_total{{lanes=\"1\",shape=\"dense\"}} {}\n\
         ember_kv_pool_capacity_pages {}\n\
         ember_kv_pool_watermark_pages {}\n\
         ember_prefix_live_entries {n}\n\
         ember_session_cache_admission_hits_total {}\n\
         ember_session_cache_world_misses_total {n}\n\
         ember_session_cache_true_hits_total {}\n\
         ember_session_cache_session_tokens{{slot=\"7\"}} {n}\n\
         ember_step_device_seconds_count {}\n",
        n + errors,
        n * 2,
        n as f64 / 4.0,
        n * 10,
        n * 20,
        n as f64 / 4.0,
        n * 100,
        n * 7,
        n * 5,
        n * 9,
        n * 10,
        [4, 8, 6, 2][rank],
        n * 10,
        n * 1_000,
        n * 3,
    )
}

fn http_response(method: &str, content_type: &str, body: &str) -> String {
    format!(
        "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n\
         Connection: close\r\nX-Metric-Test: fixed\r\n\r\n{}",
        body.len(),
        if method == "HEAD" { "" } else { body }
    )
}

fn metrics_rank(rank: usize) -> u16 {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind fake rank");
    let port = listener.local_addr().unwrap().port();
    let errors = Arc::new(AtomicU64::new(0));
    std::thread::spawn(move || {
        for stream in listener.incoming().take(64) {
            let Ok(mut stream) = stream else {
                continue;
            };
            let mut request = Vec::new();
            let mut buffer = [0u8; 1024];
            while !request.windows(4).any(|window| window == b"\r\n\r\n") {
                let Ok(read) = stream.read(&mut buffer) else {
                    break;
                };
                if read == 0 {
                    break;
                }
                request.extend_from_slice(&buffer[..read]);
            }
            let request = String::from_utf8_lossy(&request);
            let mut lines = request.split("\r\n");
            let request_line = lines.next().unwrap_or("");
            let mut parts = request_line.split_whitespace();
            let method = parts.next().unwrap_or("");
            let path = parts.next().unwrap_or("");
            let headers: Vec<&str> = lines.collect();
            if matches!(path, "/metrics?format=xml" | "/metrics?%66ormat=xml") {
                errors.fetch_add(1, Ordering::Relaxed);
                let body = "{\"error\":{\"code\":\"unsupported_format\",\"message\":\"xml\"}}";
                let response = format!(
                    "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\n\
                     Content-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    if method == "HEAD" { "" } else { body }
                );
                let _ = stream.write_all(response.as_bytes());
                continue;
            }
            let json = path == "/metrics?format=json"
                || headers.iter().any(|line| {
                    line.split_once(':').is_some_and(|(name, value)| {
                        name.eq_ignore_ascii_case("accept")
                            && value.trim().eq_ignore_ascii_case("application/json")
                    })
                });
            let error_count = errors.load(Ordering::Relaxed);
            let (content_type, body) = if json {
                (
                    "application/json",
                    json_document_with_errors(rank, error_count),
                )
            } else {
                (
                    "text/plain; version=0.0.4",
                    prometheus_document_with_errors(rank, error_count),
                )
            };
            let response = http_response(method, content_type, &body);
            let _ = stream.write_all(response.as_bytes());
        }
    });
    port
}

fn raw_prometheus_rank(declared_length: usize, wire_body: &str) -> u16 {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind raw fake rank");
    let port = listener.local_addr().unwrap().port();
    let response = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4\r\n\
         Content-Length: {declared_length}\r\nConnection: close\r\n\r\n{wire_body}"
    );
    std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept raw metrics scrape");
        let mut request = [0u8; 1024];
        let _ = stream.read(&mut request);
        let _ = stream.write_all(response.as_bytes());
    });
    port
}

fn world(ranks: usize, dp_ep: bool) -> Arc<RankWorld> {
    let world = RankWorld::new((0..ranks as i32).collect()).unwrap();
    if dp_ep {
        world
            .install_parallelism(
                ember_core::ParallelismContract::dp_ep(
                    ranks,
                    ember_core::EpCodec::Mxfp8,
                    ember_core::EpCodec::Mxfp8,
                    ember_core::EpExpertLayout::Interleaved,
                    false,
                )
                .unwrap(),
            )
            .unwrap();
    }
    world
}

fn scrape(
    world: &Arc<RankWorld>,
    ports: &[u16],
    method: &str,
    path: &str,
    accept_json: bool,
) -> Vec<u8> {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind client pair");
    let address = listener.local_addr().unwrap();
    let mut client = TcpStream::connect(address).expect("connect client");
    let (server, _) = listener.accept().expect("accept client");
    let ports = ports.to_vec();
    let world = Arc::clone(world);
    let thread = std::thread::spawn(move || handle(server, &ports, &world));
    let accept = if accept_json {
        "Accept: application/json\r\n"
    } else {
        ""
    };
    let request =
        format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n{accept}Content-Length: 0\r\n\r\n");
    client.write_all(request.as_bytes()).unwrap();
    let mut response = Vec::new();
    client.read_to_end(&mut response).unwrap();
    thread.join().unwrap().unwrap();
    response
}

fn response_body(response: &[u8]) -> &[u8] {
    let end = find_header_end(response).expect("response header end");
    &response[end + 4..]
}

fn response_length(response: &[u8]) -> usize {
    String::from_utf8_lossy(&response[..find_header_end(response).unwrap()])
        .split("\r\n")
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.eq_ignore_ascii_case("content-length")
                .then(|| value.trim().parse().unwrap())
        })
        .unwrap()
}

fn prometheus_value<'a>(body: &'a str, key: &str) -> &'a str {
    body.lines()
        .find_map(|line| line.strip_prefix(key)?.strip_prefix(' '))
        .unwrap_or_else(|| panic!("missing {key}: {body}"))
}

fn assert_merged_json(body: &str) {
    let document: Value = serde_json::from_str(body).unwrap();
    let expected = [
        ("ember_requests_total", 10),
        ("ember_errors_total", 10),
        ("ember_completion_tokens_total", 20),
        ("ember_active_requests", 10),
        ("ember_queue_rejections_total", 10),
        ("ember_connections_active", 20),
        ("ember_request_duration_seconds_count", 10),
        ("ember_engram_gather_rows_total", 100),
        ("ember_planner_world_rounds_total{lanes=\"1\"}", 7),
        ("ember_gate_degraded_total", 5),
        (
            "ember_round_shape_rounds_total{lanes=\"1\",shape=\"dense\"}",
            9,
        ),
        ("ember_kv_pool_capacity_pages", 100),
        ("ember_kv_pool_watermark_pages", 8),
        ("ember_prefix_live_entries", 10),
        ("ember_session_cache_true_hits_total", 90),
        ("ember_session_cache_session_tokens{slot=\"7\"}", 10),
        ("ember_step_device_seconds_count", 3),
        ("ember_token_requests_total{token=\"shared\"}", 4),
        ("ember_token_requests_total{token=\"leader\"}", 5),
        ("ember_token_requests_total{token=\"follower\"}", 7),
        ("ember_lazy_instantiations_total{graph=\"decode1\"}", 3),
    ];
    for (key, value) in expected {
        assert_eq!(document[key], value, "{key}: {document}");
    }
    assert_eq!(document["ember_request_duration_seconds_sum"], 2.5);
    assert_eq!(document["ember_prefill_seconds"], 0.25);
    assert!(document.get("ember_token_requests_total").is_none());
    assert!(document.get("ember_lazy_instantiations_total").is_none());
    assert!(!body.contains("rank="), "no new rank label: {body}");
}

fn assert_merged_prometheus(body: &str) {
    let expected = [
        ("ember_requests_total", "10"),
        ("ember_errors_total", "10"),
        ("ember_completion_tokens_total", "20"),
        ("ember_active_requests", "10"),
        ("ember_queue_rejections_total", "10"),
        ("ember_connections_active", "20"),
        ("ember_request_duration_seconds_bucket{le=\"0.01\"}", "10"),
        ("ember_request_duration_seconds_bucket{le=\"+Inf\"}", "10"),
        ("ember_request_duration_seconds_count", "10"),
        ("ember_engram_gather_rows_total", "100"),
        ("ember_planner_world_rounds_total{lanes=\"1\"}", "7"),
        ("ember_gate_degraded_total", "5"),
        (
            "ember_round_shape_rounds_total{lanes=\"1\",shape=\"dense\"}",
            "9",
        ),
        ("ember_kv_pool_capacity_pages", "100"),
        ("ember_kv_pool_watermark_pages", "8"),
        ("ember_prefix_live_entries", "10"),
        ("ember_session_cache_true_hits_total", "90"),
        ("ember_session_cache_session_tokens{slot=\"7\"}", "10"),
        ("ember_step_device_seconds_count", "3"),
        ("ember_token_requests_total{token=\"shared\"}", "4"),
        ("ember_token_requests_total{token=\"leader\"}", "5"),
        ("ember_token_requests_total{token=\"follower\"}", "7"),
        ("ember_lazy_instantiations_total{graph=\"decode1\"}", "3"),
    ];
    for (key, value) in expected {
        assert_eq!(prometheus_value(body, key), value, "{key}: {body}");
    }
    assert_eq!(
        prometheus_value(body, "ember_request_duration_seconds_sum"),
        "2.5"
    );
    assert_eq!(prometheus_value(body, "ember_prefill_seconds"), "0.25");
    assert!(body.starts_with("# HELP ember_requests_total Completed requests.\n"));
    assert!(!body
        .lines()
        .any(|line| line == "ember_token_requests_total 0"));
    assert!(!body
        .lines()
        .any(|line| line == "ember_lazy_instantiations_total 0"));
    assert!(!body.contains("rank="), "no new rank label: {body}");
}

#[test]
fn dp_ep_public_metrics_merge_every_rank_in_both_formats_and_head() {
    let ports = [
        metrics_rank(0),
        metrics_rank(1),
        metrics_rank(2),
        metrics_rank(3),
    ];
    let world = world(4, true);

    let prometheus = scrape(&world, &ports, "GET", "/metrics", false);
    assert!(prometheus.starts_with(b"HTTP/1.1 200 OK\r\n"));
    let prometheus_body = String::from_utf8(response_body(&prometheus).to_vec()).unwrap();
    assert_merged_prometheus(&prometheus_body);
    let explicit_prometheus = scrape(&world, &ports, "GET", "/metrics?format=prometheus", false);
    assert_eq!(
        response_body(&explicit_prometheus),
        prometheus_body.as_bytes()
    );

    let json = scrape(&world, &ports, "GET", "/metrics", true);
    assert!(json.starts_with(b"HTTP/1.1 200 OK\r\n"));
    let json_body = String::from_utf8(response_body(&json).to_vec()).unwrap();
    assert_merged_json(&json_body);
    let explicit_json = scrape(&world, &ports, "GET", "/metrics?format=json", false);
    assert_eq!(response_body(&explicit_json), json_body.as_bytes());

    let head = scrape(&world, &ports, "HEAD", "/metrics", false);
    assert!(head.starts_with(b"HTTP/1.1 200 OK\r\n"));
    assert!(response_body(&head).is_empty());
    assert_eq!(response_length(&head), prometheus_body.len());
    let json_head = scrape(&world, &ports, "HEAD", "/metrics?format=json", false);
    assert!(response_body(&json_head).is_empty());
    assert_eq!(response_length(&json_head), json_body.len());
}

#[test]
fn tp_and_single_rank_keep_rank_zero_response_bytes() {
    for ranks in [1, 2] {
        let rank0 = metrics_rank(0);
        let (ports, _closed_guard) = if ranks == 1 {
            (vec![rank0], None)
        } else {
            // A closed follower proves that TP does not fan out its scrape.
            let closed = crate::world_proxy::wire::ClosedPortGuard::bind();
            let port = closed.port();
            (vec![rank0, port], Some(closed))
        };
        let world = world(ranks, false);
        for (method, path, json) in [
            ("GET", "/metrics", false),
            ("GET", "/metrics?format=json", true),
            ("HEAD", "/metrics", false),
        ] {
            let response = scrape(&world, &ports, method, path, false);
            let (content_type, body) = if json {
                ("application/json", json_document(0))
            } else {
                ("text/plain; version=0.0.4", prometheus_document(0))
            };
            assert_eq!(
                String::from_utf8(response).unwrap(),
                http_response(method, content_type, &body),
                "{ranks} ranks, {method} {path}"
            );
        }
    }
}

#[test]
fn dp_ep_metrics_fail_instead_of_publishing_a_partial_fleet() {
    let rank0 = metrics_rank(0);
    let closed_guard = crate::world_proxy::wire::ClosedPortGuard::bind();
    let closed = closed_guard.port();
    let world = world(2, true);
    let response = scrape(&world, &[rank0, closed], "GET", "/metrics", false);
    assert!(response.starts_with(b"HTTP/1.1 502 Bad Gateway\r\n"));
    let body: Value = serde_json::from_slice(response_body(&response)).unwrap();
    assert_eq!(body["error"]["code"], "rank_world_aborted");
    assert!(!body.to_string().contains("ember_requests_total"));
    assert!(
        world.abort_reason().is_none(),
        "a scrape failure is not a world abort"
    );

    let head = scrape(&world, &[rank0, closed], "HEAD", "/metrics", false);
    assert!(head.starts_with(b"HTTP/1.1 502 Bad Gateway\r\n"));
    assert!(response_body(&head).is_empty());
    assert_eq!(response_length(&head), response_length(&response));
}

#[test]
fn dp_ep_metrics_preserve_the_typed_unknown_format_error() {
    let ports = [
        metrics_rank(0),
        metrics_rank(1),
        metrics_rank(2),
        metrics_rank(3),
    ];
    let world = world(4, true);
    let baseline = scrape(&world, &ports, "GET", "/metrics", false);
    let baseline = String::from_utf8(response_body(&baseline).to_vec()).unwrap();
    assert_eq!(prometheus_value(&baseline, "ember_errors_total"), "10");

    let response = scrape(&world, &ports, "GET", "/metrics?format=xml", false);
    assert!(response.starts_with(b"HTTP/1.1 400 Bad Request\r\n"));
    let body: Value = serde_json::from_slice(response_body(&response)).unwrap();
    assert_eq!(body["error"]["code"], "unsupported_format");

    // Only rank 0 records the rejected public request. Fanning the invalid
    // format out would make this 14 on a four-rank world instead of 11.
    let merged = scrape(&world, &ports, "GET", "/metrics", false);
    let merged = String::from_utf8(response_body(&merged).to_vec()).unwrap();
    assert_eq!(prometheus_value(&merged, "ember_errors_total"), "11");

    let response = scrape(&world, &ports, "GET", "/metrics?%66ormat=xml", false);
    assert!(response.starts_with(b"HTTP/1.1 400 Bad Request\r\n"));
    let merged = scrape(&world, &ports, "GET", "/metrics", false);
    let merged = std::str::from_utf8(response_body(&merged)).unwrap();
    assert_eq!(prometheus_value(merged, "ember_errors_total"), "12");
}

#[test]
fn dp_ep_rejects_truncated_and_clipped_rank_bodies() {
    let rank0_body = "ember_requests_total 1\n";
    let follower_body = "ember_requests_total 2\n";
    let clipped = format!("{follower_body}ember_future_total 9\n");
    for (declared, wire_body) in [
        (follower_body.len() + 17, follower_body.to_string()),
        (follower_body.len(), clipped),
    ] {
        let rank0 = raw_prometheus_rank(rank0_body.len(), rank0_body);
        let follower = raw_prometheus_rank(declared, &wire_body);
        let world = world(2, true);
        let response = scrape(&world, &[rank0, follower], "GET", "/metrics", false);
        assert!(response.starts_with(b"HTTP/1.1 502 Bad Gateway\r\n"));
        let body: Value = serde_json::from_slice(response_body(&response)).unwrap();
        assert_eq!(body["error"]["code"], "rank_world_aborted");
        assert!(body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("framing mismatch"));
    }
}

#[test]
fn dp_ep_head_suppresses_malformed_merge_error_body() {
    let rank0_body = "ember_requests_total 1\n";
    let follower_body = "ember_requests_total 2\nember_prefix_future_total 2\n";
    let rank0 = raw_prometheus_rank(rank0_body.len(), rank0_body);
    let follower = raw_prometheus_rank(follower_body.len(), follower_body);
    let world = world(2, true);
    let response = scrape(&world, &[rank0, follower], "HEAD", "/metrics", false);
    assert!(response.starts_with(b"HTTP/1.1 502 Bad Gateway\r\n"));
    assert!(response_body(&response).is_empty());
    assert!(response_length(&response) > 0);
}

#[test]
fn follower_only_series_retain_their_prometheus_metadata() {
    let rank0 = parse_response(
        http_response(
            "GET",
            "text/plain; version=0.0.4",
            "ember_requests_total 1\nember_prefix_live_entries 1\n",
        )
        .into_bytes(),
    )
    .unwrap();
    let follower = parse_response(
        http_response(
            "GET",
            "text/plain; version=0.0.4",
            "ember_requests_total 2\n\
             ember_prefix_live_entries 2\n\
             # TYPE ember_session_cache_session_tokens gauge\n\
             ember_session_cache_session_tokens{slot=\"7\"} 4\n",
        )
        .into_bytes(),
    )
    .unwrap();
    let merged = merge_prometheus(&[rank0, follower]).unwrap();
    assert_eq!(
        merged
            .matches("# TYPE ember_session_cache_session_tokens gauge\n")
            .count(),
        1,
        "{merged}"
    );
    let metadata = merged
        .find("# TYPE ember_session_cache_session_tokens gauge\n")
        .unwrap();
    let sample = merged
        .find("\nember_session_cache_session_tokens{slot=\"7\"} 4\n")
        .unwrap();
    assert!(metadata < sample, "{merged}");
}

#[test]
fn every_stock_renderer_series_has_a_merge_rule() {
    let mut text_responses = Vec::new();
    let mut json_responses = Vec::new();
    for rank in 0..4u64 {
        let metrics = crate::serve::Metrics {
            requests: rank,
            ..crate::serve::Metrics::default()
        };
        let pool = ember_core::page_pool::PagePool::new(128);
        let prefix = crate::serve::PrefixMetricsView {
            counters: crate::prefix_hook::PrefixMetrics::default(),
            entries: rank,
            pages_live: rank,
            pages_capacity: Some(4096),
            cache_bytes: rank * 1024,
            cache_bytes_capacity: Some(8192),
            tickets_live: rank,
            tickets_tracked: rank,
            snapshot_rows_reserved: rank,
            snapshot_backing_pages: rank * 33,
            pinned_pages: rank,
            session_cache: true,
            resident_tokens: rank,
            sessions: vec![(7, rank)],
            overflow: Some(crate::serve::OverflowMetrics::default()),
        };
        let text = crate::serve::metrics_body_full(&metrics, Some(&pool), Some(&prefix));
        let json =
            crate::serve::metrics_json_full(&metrics, Some(&pool), Some(&prefix)).to_string();
        text_responses.push(
            parse_response(http_response("GET", "text/plain; version=0.0.4", &text).into_bytes())
                .unwrap(),
        );
        json_responses.push(
            parse_response(http_response("GET", "application/json", &json).into_bytes()).unwrap(),
        );
    }
    let text = merge_prometheus(&text_responses).unwrap();
    assert_eq!(prometheus_value(&text, "ember_requests_total"), "6");
    assert_eq!(
        prometheus_value(&text, "ember_prefix_pages_capacity"),
        "16384"
    );
    let json = merge_json(&json_responses).unwrap();
    let document: Value = serde_json::from_str(&json).unwrap();
    assert_eq!(document["ember_requests_total"], 6);
    assert_eq!(document["ember_prefix_pages_capacity"], 16384);
}

#[test]
fn unknown_series_fail_closed_even_inside_former_wildcard_prefixes() {
    for name in [
        "ember_future_total",
        "ember_gate_future_total",
        "ember_decode_rounds_future_total",
        "ember_planner_future_total",
        "ember_rank0_future_total",
        "ember_journal_future_total",
        "ember_engram_gather_future_total",
        "ember_engram_resident_future_total",
        "ember_engram_warm_future",
        "ember_token_future_total",
        "ember_lazy_instantiations_total_future",
        "ember_admission_class_total_future",
        "ember_kv_pool_future_total",
        "ember_prefix_future_total",
        "ember_mtp_future_total",
        "ember_reply_future_total",
        "ember_snapshot_future_total",
        "ember_session_cache_future_total",
        "ember_session_store_suppressed_total_future",
    ] {
        let responses = [
            parse_response(
                http_response("GET", "text/plain; version=0.0.4", &format!("{name} 1\n"))
                    .into_bytes(),
            )
            .unwrap(),
            parse_response(
                http_response("GET", "text/plain; version=0.0.4", &format!("{name} 2\n"))
                    .into_bytes(),
            )
            .unwrap(),
        ];
        let error = merge_prometheus(&responses).unwrap_err();
        assert!(error.contains("no DP-EP merge rule"), "{name}: {error}");
    }
}

#[test]
fn area02_telemetry_scopes_max_shared_counters_and_sum_rank_owned_values() {
    let rank0 = "\
ember_keep_alive_reused_total 4\n\
ember_keep_alive_connections_closed_total 1\n\
ember_prefix_guard_rejects_total 2\n\
ember_anchors_active 3\n\
ember_continuations_delta_tokens_saved_total 100\n\
ember_continuations_stored_count 25\n\
ember_continuations_stored_bytes 8192\n\
ember_continuations_evictions_total 6\n\
ember_continuations_budget_rejects_total 1\n\
ember_quarantined_unmapped_graphs_total 5\n\
ember_prompt_token_cache_bytes 1048576\n\
ember_prompt_token_cache_limit_bytes 3221225472\n\
ember_raw_prefix_cache_bytes 2097152\n\
ember_raw_prefix_cache_limit_bytes 4294967296\n";
    let rank1 = "\
ember_keep_alive_reused_total 4\n\
ember_keep_alive_connections_closed_total 1\n\
ember_prefix_guard_rejects_total 3\n\
ember_anchors_active 4\n\
ember_continuations_delta_tokens_saved_total 200\n\
ember_continuations_stored_count 26\n\
ember_continuations_stored_bytes 9000\n\
ember_continuations_evictions_total 7\n\
ember_continuations_budget_rejects_total 2\n\
ember_quarantined_unmapped_graphs_total 5\n\
ember_prompt_token_cache_bytes 1048576\n\
ember_prompt_token_cache_limit_bytes 3221225472\n\
ember_raw_prefix_cache_bytes 2097152\n\
ember_raw_prefix_cache_limit_bytes 4294967296\n";
    let responses = [
        parse_response(http_response("GET", "text/plain; version=0.0.4", rank0).into_bytes())
            .unwrap(),
        parse_response(http_response("GET", "text/plain; version=0.0.4", rank1).into_bytes())
            .unwrap(),
    ];
    let merged = merge_prometheus(&responses).expect("merge area-02 telemetry");
    assert_eq!(
        prometheus_value(&merged, "ember_keep_alive_reused_total"),
        "4"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_keep_alive_connections_closed_total"),
        "1"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_prefix_guard_rejects_total"),
        "5"
    );
    assert_eq!(prometheus_value(&merged, "ember_anchors_active"), "3");
    assert_eq!(
        prometheus_value(&merged, "ember_continuations_delta_tokens_saved_total"),
        "300"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_continuations_stored_count"),
        "25"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_continuations_stored_bytes"),
        "8192"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_continuations_evictions_total"),
        "6"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_continuations_budget_rejects_total"),
        "1"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_quarantined_unmapped_graphs_total"),
        "5"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_prompt_token_cache_bytes"),
        "1048576"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_prompt_token_cache_limit_bytes"),
        "3221225472"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_raw_prefix_cache_bytes"),
        "2097152"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_raw_prefix_cache_limit_bytes"),
        "4294967296"
    );

    let json0 = "{\"ember_keep_alive_reused_total\":4,\
\"ember_keep_alive_connections_closed_total\":1,\
\"ember_prefix_guard_rejects_total\":2,\
\"ember_anchors_active\":3,\
\"ember_continuations_delta_tokens_saved_total\":100,\
\"ember_continuations_stored_count\":25,\
\"ember_continuations_stored_bytes\":8192,\
\"ember_continuations_evictions_total\":6,\
\"ember_continuations_budget_rejects_total\":1,\
\"ember_quarantined_unmapped_graphs_total\":5,\
\"ember_prompt_token_cache_bytes\":1048576,\
\"ember_prompt_token_cache_limit_bytes\":3221225472,\
\"ember_raw_prefix_cache_bytes\":2097152,\
\"ember_raw_prefix_cache_limit_bytes\":4294967296}";
    let json1 = "{\"ember_keep_alive_reused_total\":4,\
\"ember_keep_alive_connections_closed_total\":1,\
\"ember_prefix_guard_rejects_total\":3,\
\"ember_anchors_active\":4,\
\"ember_continuations_delta_tokens_saved_total\":200,\
\"ember_continuations_stored_count\":26,\
\"ember_continuations_stored_bytes\":9000,\
\"ember_continuations_evictions_total\":7,\
\"ember_continuations_budget_rejects_total\":2,\
\"ember_quarantined_unmapped_graphs_total\":5,\
\"ember_prompt_token_cache_bytes\":1048576,\
\"ember_prompt_token_cache_limit_bytes\":3221225472,\
\"ember_raw_prefix_cache_bytes\":2097152,\
\"ember_raw_prefix_cache_limit_bytes\":4294967296}";
    let json_responses = [
        parse_response(http_response("GET", "application/json", json0).into_bytes()).unwrap(),
        parse_response(http_response("GET", "application/json", json1).into_bytes()).unwrap(),
    ];
    let merged_json: serde_json::Value =
        serde_json::from_str(&merge_json(&json_responses).expect("merge area-02 JSON"))
            .expect("valid merged JSON");
    assert_eq!(merged_json["ember_keep_alive_reused_total"], 4);
    assert_eq!(merged_json["ember_prefix_guard_rejects_total"], 5);
    assert_eq!(merged_json["ember_anchors_active"], 3);
    assert_eq!(
        merged_json["ember_continuations_delta_tokens_saved_total"],
        300
    );
    assert_eq!(merged_json["ember_continuations_stored_count"], 25);
    assert_eq!(merged_json["ember_continuations_stored_bytes"], 8192);
    assert_eq!(merged_json["ember_continuations_evictions_total"], 6);
    assert_eq!(merged_json["ember_continuations_budget_rejects_total"], 1);
    assert_eq!(merged_json["ember_quarantined_unmapped_graphs_total"], 5);
    assert_eq!(merged_json["ember_prompt_token_cache_bytes"], 1_048_576);
    assert_eq!(
        merged_json["ember_prompt_token_cache_limit_bytes"],
        3_221_225_472u64
    );
    assert_eq!(merged_json["ember_raw_prefix_cache_bytes"], 2_097_152);
    assert_eq!(
        merged_json["ember_raw_prefix_cache_limit_bytes"],
        4_294_967_296u64
    );
}

#[test]
fn dp_ep_metrics_merge_lane_phase_and_snapshot_backing_without_inflating_pending() {
    // 4 ranks sharing a process-global admission queue (`PENDING_JOBS = 10` on
    // rank 0, slightly stale `12` on rank 1). Each rank's `ember_queued_prefill_lanes`
    // is `rank_active_prefill + rank_observed_pending`. Merging must sum each rank's
    // active prefill (`2 + 3 + 4 + 1 = 10`) and add rank 0's pending (`10`) once -> `20`.
    let per_rank = [
        (5u64, 2u64, 10u64, 33u64), // (decode, active_prefill, pending, snapshot_backing)
        (6, 3, 12, 66),
        (7, 4, 10, 99),
        (8, 1, 10, 0),
    ];
    let mut prom_resps = Vec::new();
    let mut json_resps = Vec::new();
    for (decode, active_prefill, pending, backing) in per_rank {
        let queued = active_prefill + pending;
        let prom = format!(
            "ember_active_decode_lanes {decode}\n\
             ember_admission_queue_depth {pending}\n\
             ember_queued_prefill_lanes {queued}\n\
             ember_snapshot_backing_pages {backing}\n"
        );
        let json = serde_json::json!({
            "ember_active_decode_lanes": decode,
            "ember_admission_queue_depth": pending,
            "ember_queued_prefill_lanes": queued,
            "ember_snapshot_backing_pages": backing,
        })
        .to_string();
        prom_resps.push(
            parse_response(http_response("GET", "text/plain; version=0.0.4", &prom).into_bytes())
                .unwrap(),
        );
        json_resps.push(
            parse_response(http_response("GET", "application/json", &json).into_bytes()).unwrap(),
        );
    }
    let merged_prom = merge_prometheus(&prom_resps).unwrap();
    assert_eq!(
        prometheus_value(&merged_prom, "ember_active_decode_lanes"),
        "26"
    );
    assert_eq!(
        prometheus_value(&merged_prom, "ember_admission_queue_depth"),
        "10"
    );
    assert_eq!(
        prometheus_value(&merged_prom, "ember_queued_prefill_lanes"),
        "20"
    );
    assert_eq!(
        prometheus_value(&merged_prom, "ember_snapshot_backing_pages"),
        "198"
    );

    let merged_json: Value = serde_json::from_str(&merge_json(&json_resps).unwrap()).unwrap();
    assert_eq!(merged_json["ember_active_decode_lanes"], 26);
    assert_eq!(merged_json["ember_admission_queue_depth"], 10);
    assert_eq!(merged_json["ember_queued_prefill_lanes"], 20);
    assert_eq!(merged_json["ember_snapshot_backing_pages"], 198);
}

#[test]
fn dp_ep_metrics_merge_phase_active_device_seconds_and_dual_mode_scopes() {
    let rank0_prom = "\
ember_uncached_prompt_tokens_total 4000\n\
ember_prefill_active_seconds_total 0.120000\n\
ember_decode_active_seconds_total 0.340000\n\
ember_hetero_overlap_seconds_total 0.050000\n\
ember_phase_steps_total{phase=\"prefill\"} 4\n\
ember_phase_steps_total{phase=\"decode\"} 10\n\
ember_phase_steps_total{phase=\"hetero\"} 2\n\
ember_prefill_device_seconds_total 0.100000\n\
ember_decode_device_seconds_total 0.300000\n\
ember_dual_mode_narrow_active 1\n\
ember_dual_mode_mirror_in_flight 0\n\
ember_dual_mode_transitions_total{direction=\"narrow_to_wide\"} 2\n\
ember_dual_mode_transitions_total{direction=\"wide_to_narrow\"} 3\n\
ember_dual_mode_widen_by_reason_total{reason=\"lane_count\"} 2\n\
ember_dual_mode_steps_total{mode=\"narrow\",phase=\"decode\"} 7\n\
ember_dual_mode_p2p_bytes_total 8192\n\
ember_dual_mode_checkpoint_hydrations_total 5\n\
ember_wide_peer_hydration_hits_total 3\n\
ember_wide_peer_hydration_hydrated_tokens_total 6144\n\
ember_wide_peer_hydration_recompute_avoided_tokens_total 4608\n\
ember_wide_peer_hydration_bytes_total 9216\n\
ember_wide_peer_hydration_evictions_deferred_total 2\n\
ember_wide_peer_hydration_rollbacks_total 1\n";
    let rank1_prom = "\
ember_uncached_prompt_tokens_total 6000\n\
ember_prefill_active_seconds_total 0.119000\n\
ember_decode_active_seconds_total 0.339000\n\
ember_hetero_overlap_seconds_total 0.049000\n\
ember_phase_steps_total{phase=\"prefill\"} 4\n\
ember_phase_steps_total{phase=\"decode\"} 10\n\
ember_phase_steps_total{phase=\"hetero\"} 2\n\
ember_prefill_device_seconds_total 0.095000\n\
ember_decode_device_seconds_total 0.295000\n\
ember_dual_mode_narrow_active 1\n\
ember_dual_mode_mirror_in_flight 0\n\
ember_dual_mode_transitions_total{direction=\"narrow_to_wide\"} 2\n\
ember_dual_mode_transitions_total{direction=\"wide_to_narrow\"} 3\n\
ember_dual_mode_widen_by_reason_total{reason=\"lane_count\"} 2\n\
ember_dual_mode_steps_total{mode=\"narrow\",phase=\"decode\"} 7\n\
ember_dual_mode_p2p_bytes_total 8192\n\
ember_dual_mode_checkpoint_hydrations_total 5\n\
ember_wide_peer_hydration_hits_total 3\n\
ember_wide_peer_hydration_hydrated_tokens_total 6144\n\
ember_wide_peer_hydration_recompute_avoided_tokens_total 4608\n\
ember_wide_peer_hydration_bytes_total 9216\n\
ember_wide_peer_hydration_evictions_deferred_total 2\n\
ember_wide_peer_hydration_rollbacks_total 1\n";

    let responses = [
        parse_response(http_response("GET", "text/plain; version=0.0.4", rank0_prom).into_bytes())
            .unwrap(),
        parse_response(http_response("GET", "text/plain; version=0.0.4", rank1_prom).into_bytes())
            .unwrap(),
    ];
    let merged = merge_prometheus(&responses).unwrap();
    // Uncached prompt tokens sum across ranks (`4000 + 6000 = 10000`).
    assert_eq!(
        prometheus_value(&merged, "ember_uncached_prompt_tokens_total"),
        "10000"
    );
    // Lockstep world phase/mode series retain rank 0 without 2x inflation.
    assert_eq!(
        prometheus_value(&merged, "ember_prefill_active_seconds_total"),
        "0.12"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_decode_active_seconds_total"),
        "0.34"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_hetero_overlap_seconds_total"),
        "0.05"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_phase_steps_total{phase=\"hetero\"}"),
        "2"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_prefill_device_seconds_total"),
        "0.1"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_decode_device_seconds_total"),
        "0.3"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_dual_mode_narrow_active"),
        "1"
    );
    assert_eq!(
        prometheus_value(
            &merged,
            "ember_dual_mode_transitions_total{direction=\"narrow_to_wide\"}"
        ),
        "2"
    );
    assert_eq!(
        prometheus_value(
            &merged,
            "ember_dual_mode_steps_total{mode=\"narrow\",phase=\"decode\"}"
        ),
        "7"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_dual_mode_p2p_bytes_total"),
        "8192"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_dual_mode_checkpoint_hydrations_total"),
        "5"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_wide_peer_hydration_hits_total"),
        "3"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_wide_peer_hydration_hydrated_tokens_total"),
        "6144"
    );
    assert_eq!(
        prometheus_value(
            &merged,
            "ember_wide_peer_hydration_recompute_avoided_tokens_total"
        ),
        "4608"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_wide_peer_hydration_bytes_total"),
        "9216"
    );
    assert_eq!(
        prometheus_value(
            &merged,
            "ember_wide_peer_hydration_evictions_deferred_total"
        ),
        "2"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_wide_peer_hydration_rollbacks_total"),
        "1"
    );
}

#[test]
fn dp_ep_row5_wide_rebalance_and_hydration_metrics_merge_rank0_across_all_ranks() {
    use std::sync::Arc;
    use std::time::Duration;

    use crate::dual_mode::rebalance::WideRebalanceReason;
    use crate::dual_mode::runtime::{DualModeWorldState, WidePeerHydrationDeclineReason};
    use crate::dual_mode::DualModePolicy;
    use crate::serve::dp_ep_wave::WideRebalanceWorld;
    use crate::serve::phase_metrics::{DualModeMetricsHandle, WideRebalanceMetricsHandle};

    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        4, 16,
    )));
    dm.record_wide_peer_hydration_decline(WidePeerHydrationDeclineReason::NoCandidate);
    dm.record_wide_peer_hydration_decline(WidePeerHydrationDeclineReason::InsufficientHeadroom);
    dm.record_wide_peer_hydration_commit(
        &crate::dual_mode::p2p_transfer::PointToPointTransferReceipt {
            transfer_id: 7,
            src_rank: 0,
            dst_rank: 2,
            dst_page_table: vec![1, 2],
            pinned_blocks: vec![],
            allocated_pages: vec![(0, None, 1), (1, None, 2)],
            kv_dma_ops: 1,
            kv_dma_bytes: 4096,
            state_dma_bytes: 1024,
            histogram_dma_bytes: 0,
            total_dma_ops: 2,
            total_dma_bytes: 5120,
            sync: crate::dual_mode::p2p_transfer::PeerTransferSync::StreamSync,
        },
        4096,
        3072,
    );

    let rb = Arc::new(WideRebalanceWorld::new(4, Duration::from_secs(1)));
    rb.record_commit(
        0,
        1,
        80,
        WideRebalanceReason::BucketDrop {
            bucket_before: 32,
            bucket_after: 16,
        },
        4,
    );

    let mut text_responses = Vec::new();
    let mut json_responses = Vec::new();
    for rank in 0..4u64 {
        let m = crate::serve::Metrics {
            requests: rank + 1,
            dual_mode: Some(DualModeMetricsHandle::new(Arc::clone(&dm))),
            wide_rebalance: Some(WideRebalanceMetricsHandle::new(Arc::clone(&rb))),
            ..crate::serve::Metrics::default()
        };
        let text = crate::serve::metrics_body_full(&m, None, None);
        let json = crate::serve::metrics_json_full(&m, None, None).to_string();
        text_responses.push(
            parse_response(http_response("GET", "text/plain; version=0.0.4", &text).into_bytes())
                .unwrap(),
        );
        json_responses.push(
            parse_response(http_response("GET", "application/json", &json).into_bytes()).unwrap(),
        );
    }

    // World-shared Row 5 counters must merge cleanly under Scope::Rank0 with
    // zero missing-metric errors and zero 4x inflation across all 4 ranks.
    let merged_prom = merge_prometheus(&text_responses).unwrap();
    assert_eq!(prometheus_value(&merged_prom, "ember_requests_total"), "10");
    assert_eq!(
        prometheus_value(&merged_prom, "ember_wide_peer_hydration_hits_total"),
        "1"
    );
    assert_eq!(
        prometheus_value(&merged_prom, "ember_wide_peer_hydration_declines_total"),
        "2"
    );
    assert_eq!(
        prometheus_value(
            &merged_prom,
            "ember_wide_peer_hydration_declines_by_reason_total{reason=\"insufficient_headroom\"}"
        ),
        "1"
    );
    assert_eq!(
        prometheus_value(&merged_prom, "ember_wide_rebalance_migrations_total"),
        "4"
    );
    assert_eq!(
        prometheus_value(
            &merged_prom,
            "ember_wide_rebalance_migrations_by_reason_total{reason=\"bucket_drop\"}"
        ),
        "4"
    );
    assert_eq!(
        prometheus_value(
            &merged_prom,
            "ember_wide_rebalance_plans_by_reason_total{reason=\"kv_pressure\"}"
        ),
        "0"
    );

    let merged_json = merge_json(&json_responses).unwrap();
    let doc: Value = serde_json::from_str(&merged_json).unwrap();
    assert_eq!(doc["ember_requests_total"], 10);
    assert_eq!(doc["ember_wide_peer_hydration_hits_total"], 1);
    assert_eq!(doc["ember_wide_peer_hydration_declines_total"], 2);
    assert_eq!(
        doc["ember_wide_peer_hydration_declines_by_reason_total{reason=\"no_candidate\"}"],
        1
    );
    assert_eq!(doc["ember_wide_rebalance_migrations_total"], 4);
    assert_eq!(
        doc["ember_wide_rebalance_migrations_by_reason_total{reason=\"bucket_drop\"}"],
        4
    );
    assert_eq!(doc["ember_wide_rebalance_aborts_total"], 0);
}

#[test]
fn dp_ep_metrics_sum_sa_tail_counters_across_ranks() {
    let rank0 = "\
ember_sa_tail_rounds_total 10\n\
ember_sa_tail_triggered_lanes_total 24\n\
ember_sa_tail_draft_tokens_total 180\n\
ember_sa_tail_accepted_tokens_total 112\n\
ember_sa_tail_h2d_bytes_total 8192\n\
ember_sa_tail_prefix_cache_bytes 1048576\n\
ember_sa_tail_slot_table_bytes 262144\n";
    let rank1 = "\
ember_sa_tail_rounds_total 10\n\
ember_sa_tail_triggered_lanes_total 16\n\
ember_sa_tail_draft_tokens_total 120\n\
ember_sa_tail_accepted_tokens_total 88\n\
ember_sa_tail_h2d_bytes_total 4096\n\
ember_sa_tail_prefix_cache_bytes 2097152\n\
ember_sa_tail_slot_table_bytes 131072\n";
    let responses = [
        parse_response(http_response("GET", "text/plain; version=0.0.4", rank0).into_bytes())
            .unwrap(),
        parse_response(http_response("GET", "text/plain; version=0.0.4", rank1).into_bytes())
            .unwrap(),
    ];
    let merged = merge_prometheus(&responses).unwrap();
    assert_eq!(
        prometheus_value(&merged, "ember_sa_tail_rounds_total"),
        "20"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_sa_tail_triggered_lanes_total"),
        "40"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_sa_tail_draft_tokens_total"),
        "300"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_sa_tail_accepted_tokens_total"),
        "200"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_sa_tail_h2d_bytes_total"),
        "12288"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_sa_tail_prefix_cache_bytes"),
        "3145728"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_sa_tail_slot_table_bytes"),
        "393216"
    );
}

#[test]
fn dp_ep_metrics_sum_sa_tail_when_followers_are_boot_armed_with_zero_accepted() {
    // Rank 0 records Narrow SA fleet counters while follower ranks 1..3 have
    // zero accepted SA tokens yet. When all ranks arm SA series at boot, every
    // rank emits zeroed `ember_sa_tail_*` counters and WorldProxy `Scope::Sum`
    // merges cleanly without missing-metric errors.
    let rank0 = "\
ember_sa_tail_rounds_total 42\n\
ember_sa_tail_triggered_lanes_total 42\n\
ember_sa_tail_draft_tokens_total 242\n\
ember_sa_tail_accepted_tokens_total 166\n\
ember_sa_tail_h2d_bytes_total 32768\n";
    let follower_armed_zero = "\
ember_sa_tail_rounds_total 0\n\
ember_sa_tail_triggered_lanes_total 0\n\
ember_sa_tail_draft_tokens_total 0\n\
ember_sa_tail_accepted_tokens_total 0\n\
ember_sa_tail_h2d_bytes_total 0\n";
    let responses = [
        parse_response(http_response("GET", "text/plain; version=0.0.4", rank0).into_bytes())
            .unwrap(),
        parse_response(
            http_response("GET", "text/plain; version=0.0.4", follower_armed_zero).into_bytes(),
        )
        .unwrap(),
        parse_response(
            http_response("GET", "text/plain; version=0.0.4", follower_armed_zero).into_bytes(),
        )
        .unwrap(),
        parse_response(
            http_response("GET", "text/plain; version=0.0.4", follower_armed_zero).into_bytes(),
        )
        .unwrap(),
    ];
    let merged = merge_prometheus(&responses).unwrap();
    assert_eq!(
        prometheus_value(&merged, "ember_sa_tail_rounds_total"),
        "42"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_sa_tail_triggered_lanes_total"),
        "42"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_sa_tail_draft_tokens_total"),
        "242"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_sa_tail_accepted_tokens_total"),
        "166"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_sa_tail_h2d_bytes_total"),
        "32768"
    );

    // Without boot-time arming, an unarmed follower rank triggers WorldProxy's
    // Scope::Sum missing-metric rejection on `ember_sa_tail_rounds_total`.
    let unarmed = [
        parse_response(http_response("GET", "text/plain; version=0.0.4", rank0).into_bytes())
            .unwrap(),
        parse_response(
            http_response("GET", "text/plain; version=0.0.4", follower_armed_zero).into_bytes(),
        )
        .unwrap(),
        parse_response(
            http_response(
                "GET",
                "text/plain; version=0.0.4",
                "ember_requests_total 0\n",
            )
            .into_bytes(),
        )
        .unwrap(),
        parse_response(
            http_response("GET", "text/plain; version=0.0.4", follower_armed_zero).into_bytes(),
        )
        .unwrap(),
    ];
    let err = merge_prometheus(&unarmed).unwrap_err();
    assert!(
        err.contains("rank 2 is missing required metric \"ember_sa_tail_rounds_total\""),
        "unexpected error: {err}"
    );
}

#[test]
fn live_prefill_and_decode_token_metrics_sum_across_dp_ep_ranks() {
    let rank0_prom = "\
ember_prefill_tokens_total 4096\n\
ember_decode_tokens_total 128\n\
ember_prefill_cached_tokens_total 2048\n\
ember_live_prefill_tokens_per_second 2500.250000\n\
ember_live_decode_tokens_per_second 110.500000\n";
    let rank1_prom = "\
ember_prefill_tokens_total 8192\n\
ember_decode_tokens_total 256\n\
ember_prefill_cached_tokens_total 1024\n\
ember_live_prefill_tokens_per_second 3500.750000\n\
ember_live_decode_tokens_per_second 139.500000\n";
    let responses = [
        parse_response(http_response("GET", "text/plain; version=0.0.4", rank0_prom).into_bytes())
            .unwrap(),
        parse_response(http_response("GET", "text/plain; version=0.0.4", rank1_prom).into_bytes())
            .unwrap(),
    ];
    let merged = merge_prometheus(&responses).unwrap();
    assert_eq!(
        prometheus_value(&merged, "ember_prefill_tokens_total"),
        "12288"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_decode_tokens_total"),
        "384"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_prefill_cached_tokens_total"),
        "3072"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_live_prefill_tokens_per_second")
            .parse::<f64>()
            .unwrap(),
        6001.0
    );
    assert_eq!(
        prometheus_value(&merged, "ember_live_decode_tokens_per_second")
            .parse::<f64>()
            .unwrap(),
        250.0
    );

    let r0_json = serde_json::json!({
        "ember_prefill_tokens_total": 4096,
        "ember_decode_tokens_total": 128,
        "ember_prefill_cached_tokens_total": 2048,
        "ember_live_prefill_tokens_per_second": 2500.25,
        "ember_live_decode_tokens_per_second": 110.5,
    })
    .to_string();
    let r1_json = serde_json::json!({
        "ember_prefill_tokens_total": 8192,
        "ember_decode_tokens_total": 256,
        "ember_prefill_cached_tokens_total": 1024,
        "ember_live_prefill_tokens_per_second": 3500.75,
        "ember_live_decode_tokens_per_second": 139.5,
    })
    .to_string();
    let json_responses = [
        parse_response(http_response("GET", "application/json", &r0_json).into_bytes()).unwrap(),
        parse_response(http_response("GET", "application/json", &r1_json).into_bytes()).unwrap(),
    ];
    let merged_json: serde_json::Value =
        serde_json::from_str(&merge_json(&json_responses).unwrap()).unwrap();
    assert_eq!(merged_json["ember_prefill_tokens_total"], 12288);
    assert_eq!(merged_json["ember_decode_tokens_total"], 384);
    assert_eq!(merged_json["ember_prefill_cached_tokens_total"], 3072);
    assert_eq!(merged_json["ember_live_prefill_tokens_per_second"], 6001.0);
    assert_eq!(merged_json["ember_live_decode_tokens_per_second"], 250.0);
}

#[test]
#[ignore = "opt-in DP4-EP4 world_proxy metrics merge benchmark"]
fn dp_ep_metrics_merge_bench() {
    const RANKS: usize = 4;
    const SESSIONS_PER_RANK: usize = 64;
    const TOKENS: usize = 16;
    const ITERS: usize = 500;

    fn fnv64(bytes: &[u8]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x1000_0000_01b3);
        }
        h
    }

    let mut text_responses = Vec::with_capacity(RANKS);
    let mut json_responses = Vec::with_capacity(RANKS);
    for rank in 0..RANKS {
        let r = rank as u64 + 1;
        let mut metrics = crate::serve::Metrics {
            requests: r * 1_000,
            prompt_tokens: r * 500_000,
            completion_tokens: r * 120_000,
            cached_tokens: r * 350_000,
            ..crate::serve::Metrics::default()
        };
        for t in 0..TOKENS {
            let name: std::sync::Arc<str> = format!("tok-tenant-{t:02}").into();
            metrics.token_usage.insert(
                name,
                crate::serve::TokenUsage {
                    requests: r * (t as u64 + 1),
                    prompt_tokens: r * 1_000 * (t as u64 + 1),
                    completion_tokens: r * 200 * (t as u64 + 1),
                    cached_tokens: r * 700 * (t as u64 + 1),
                },
            );
        }
        let pool = ember_core::page_pool::PagePool::new(4096);
        let sessions: Vec<(i64, u64)> = (0..SESSIONS_PER_RANK)
            .map(|s| ((rank * SESSIONS_PER_RANK + s) as i64, 4096 + s as u64 * 64))
            .collect();
        let prefix = crate::serve::PrefixMetricsView {
            counters: crate::prefix_hook::PrefixMetrics::default(),
            entries: SESSIONS_PER_RANK as u64,
            pages_live: r * 1024,
            pages_capacity: Some(16_384),
            cache_bytes: r * 64 * 1024 * 1024,
            cache_bytes_capacity: Some(1024 * 1024 * 1024),
            tickets_live: 16,
            tickets_tracked: 64,
            snapshot_rows_reserved: SESSIONS_PER_RANK as u64,
            snapshot_backing_pages: r * 512,
            pinned_pages: r * 128,
            session_cache: true,
            resident_tokens: r * 262_144,
            sessions,
            overflow: Some(crate::serve::OverflowMetrics::default()),
        };
        let text = crate::serve::metrics_body_full(&metrics, Some(&pool), Some(&prefix));
        let json =
            crate::serve::metrics_json_full(&metrics, Some(&pool), Some(&prefix)).to_string();
        text_responses.push(
            parse_response(http_response("GET", "text/plain; version=0.0.4", &text).into_bytes())
                .unwrap(),
        );
        json_responses.push(
            parse_response(http_response("GET", "application/json", &json).into_bytes()).unwrap(),
        );
    }

    // Warmup + capture exact byte-level checksums.
    let warm_prom = merge_prometheus(&text_responses).unwrap();
    let warm_json = merge_json(&json_responses).unwrap();
    let prom_ck = fnv64(warm_prom.as_bytes());
    let json_ck = fnv64(warm_json.as_bytes());
    let prom_len = warm_prom.len();
    let json_len = warm_json.len();

    let t0 = Instant::now();
    let mut prom_acc = 0u64;
    for _ in 0..ITERS {
        let merged = merge_prometheus(&text_responses).unwrap();
        prom_acc ^= merged.len() as u64;
    }
    let prom_us = t0.elapsed().as_nanos() as f64 / (ITERS as f64 * 1000.0);

    let t1 = Instant::now();
    let mut json_acc = 0u64;
    for _ in 0..ITERS {
        let merged = merge_json(&json_responses).unwrap();
        json_acc ^= merged.len() as u64;
    }
    let json_us = t1.elapsed().as_nanos() as f64 / (ITERS as f64 * 1000.0);

    std::hint::black_box((prom_acc, json_acc));
    println!(
        "[world_metrics_bench] prom={prom_us:.2}us/scrape (len={prom_len} ck={prom_ck:#018x}) \
         json={json_us:.2}us/scrape (len={json_len} ck={json_ck:#018x})"
    );
}

#[test]
#[ignore = "opt-in DP4-EP4 lockstep steady-state metrics merge benchmark"]
fn dp_ep_metrics_lockstep_bench() {
    use std::hint::black_box;
    use std::time::Instant;

    const RANKS: usize = 4;
    const SHARED_SESSIONS: usize = 32;
    const TOKENS: usize = 16;
    const ITERS: usize = 600;

    fn fnv64(bytes: &[u8]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x1000_0000_01b3);
        }
        h
    }

    let mut text_responses = Vec::with_capacity(RANKS);
    let mut json_responses = Vec::with_capacity(RANKS);
    for rank in 0..RANKS {
        let r = rank as u64 + 1;
        let mut metrics = crate::serve::Metrics {
            requests: r * 1_000,
            prompt_tokens: r * 500_000,
            completion_tokens: r * 120_000,
            cached_tokens: r * 350_000,
            ..crate::serve::Metrics::default()
        };
        for t in 0..TOKENS {
            let name: std::sync::Arc<str> = format!("tok-tenant-{t:02}").into();
            metrics.token_usage.insert(
                name,
                crate::serve::TokenUsage {
                    requests: r * (t as u64 + 1),
                    prompt_tokens: r * 1_000 * (t as u64 + 1),
                    completion_tokens: r * 200 * (t as u64 + 1),
                    cached_tokens: r * 700 * (t as u64 + 1),
                },
            );
        }
        let pool = ember_core::page_pool::PagePool::new(4096);
        let sessions: Vec<(i64, u64)> = (0..SHARED_SESSIONS)
            .map(|s| (s as i64, 4096 + s as u64 * 64 + r * 16))
            .collect();
        let prefix = crate::serve::PrefixMetricsView {
            counters: crate::prefix_hook::PrefixMetrics::default(),
            entries: SHARED_SESSIONS as u64,
            pages_live: r * 1024,
            pages_capacity: Some(16_384),
            cache_bytes: r * 64 * 1024 * 1024,
            cache_bytes_capacity: Some(1024 * 1024 * 1024),
            tickets_live: 16,
            tickets_tracked: 64,
            snapshot_rows_reserved: SHARED_SESSIONS as u64,
            snapshot_backing_pages: r * 512,
            pinned_pages: r * 128,
            session_cache: true,
            resident_tokens: r * 262_144,
            sessions,
            overflow: Some(crate::serve::OverflowMetrics::default()),
        };
        let text = crate::serve::metrics_body_full(&metrics, Some(&pool), Some(&prefix));
        let json =
            crate::serve::metrics_json_full(&metrics, Some(&pool), Some(&prefix)).to_string();
        text_responses.push(
            parse_response(http_response("GET", "text/plain; version=0.0.4", &text).into_bytes())
                .unwrap(),
        );
        json_responses.push(
            parse_response(http_response("GET", "application/json", &json).into_bytes()).unwrap(),
        );
    }

    let warm_prom = merge_prometheus(&text_responses).unwrap();
    let warm_json = merge_json(&json_responses).unwrap();
    let prom_ck = fnv64(warm_prom.as_bytes());
    let json_ck = fnv64(warm_json.as_bytes());
    let prom_len = warm_prom.len();
    let json_len = warm_json.len();

    let t0 = Instant::now();
    let mut prom_acc = 0u64;
    for _ in 0..ITERS {
        let merged = merge_prometheus(black_box(&text_responses)).unwrap();
        prom_acc ^= merged.len() as u64;
    }
    let prom_us = t0.elapsed().as_nanos() as f64 / (ITERS as f64 * 1000.0);

    let t1 = Instant::now();
    let mut json_acc = 0u64;
    for _ in 0..ITERS {
        let merged = merge_json(black_box(&json_responses)).unwrap();
        json_acc ^= merged.len() as u64;
    }
    let json_us = t1.elapsed().as_nanos() as f64 / (ITERS as f64 * 1000.0);

    black_box((prom_acc, json_acc));
    println!(
        "[world_metrics_lockstep_bench] prom={prom_us:.2}us/scrape (len={prom_len} ck={prom_ck:#018x}) \
         json={json_us:.2}us/scrape (len={json_len} ck={json_ck:#018x})"
    );
}

#[test]
fn zero_copy_json_merge_handles_escapes_errors_duplicates_and_wide_rank_counts() {
    // 1. Escaped keys + mixed int/float + negative integer + duplicate key overwrite.
    let r0 = r#"{"ember_requests_total":1,"ember_requests_total":4,"ember_request_duration_seconds_sum":1,"ember_token_requests_total{token=\"a\\\"b\\\\c\"}":2}"#;
    let r1 = r#"{"ember_requests_total":6,"ember_request_duration_seconds_sum":2.5,"ember_token_requests_total{token=\"a\\\"b\\\\c\"}":5}"#;
    let resps = [
        parse_response(http_response("GET", "application/json", r0).into_bytes()).unwrap(),
        parse_response(http_response("GET", "application/json", r1).into_bytes()).unwrap(),
    ];
    let merged = merge_json(&resps).unwrap();
    let parsed: Value = serde_json::from_str(&merged).unwrap();
    assert_eq!(parsed["ember_requests_total"], 10);
    assert_eq!(parsed["ember_request_duration_seconds_sum"], 3.5);
    assert_eq!(
        parsed["ember_token_requests_total{token=\"a\\\"b\\\\c\"}"],
        7
    );
    // Exact byte-for-byte match with serde_json's own serialization of the parsed map.
    assert_eq!(merged, serde_json::to_string(&parsed).unwrap());

    // 2. Non-object and non-number errors keep exact diagnostics.
    let not_obj =
        [parse_response(http_response("GET", "application/json", "[1,2]").into_bytes()).unwrap()];
    assert!(merge_json(&not_obj)
        .unwrap_err()
        .contains("metrics JSON is not an object"));

    let not_num = [parse_response(
        http_response(
            "GET",
            "application/json",
            r#"{"ember_requests_total":"oops"}"#,
        )
        .into_bytes(),
    )
    .unwrap()];
    assert!(merge_json(&not_num)
        .unwrap_err()
        .contains("is not a number"));

    // 3. >16 ranks exercises heap fallback in `combine` and `rank_cursors`.
    let mut wide_prom = Vec::with_capacity(20);
    let mut wide_json = Vec::with_capacity(20);
    for r in 0..20u64 {
        let p = format!(
            "ember_requests_total {}\nember_kv_pool_watermark_pages {}\n",
            r + 1,
            (r * 7) % 19
        );
        let j = format!(
            "{{\"ember_requests_total\":{},\"ember_kv_pool_watermark_pages\":{}}}",
            r + 1,
            (r * 7) % 19
        );
        wide_prom.push(
            parse_response(http_response("GET", "text/plain; version=0.0.4", &p).into_bytes())
                .unwrap(),
        );
        wide_json.push(
            parse_response(http_response("GET", "application/json", &j).into_bytes()).unwrap(),
        );
    }
    let mp = merge_prometheus(&wide_prom).unwrap();
    assert_eq!(prometheus_value(&mp, "ember_requests_total"), "210");
    assert_eq!(prometheus_value(&mp, "ember_kv_pool_watermark_pages"), "18");
    let mj: Value = serde_json::from_str(&merge_json(&wide_json).unwrap()).unwrap();
    assert_eq!(mj["ember_requests_total"], 210);
    assert_eq!(mj["ember_kv_pool_watermark_pages"], 18);
}

#[test]
fn json_duplicate_key_last_key_wins_between_non_numeric_and_numeric() {
    // `#2421 rev#9468` NOTE 1: duplicate key starting non-numeric then overwritten
    // by a numeric value must succeed with last-key-wins semantics.
    let r0 = r#"{"ember_requests_total":"oops","ember_errors_total":2,"ember_requests_total":7}"#;
    let r1 = r#"{"ember_requests_total":3,"ember_errors_total":5}"#;
    let resps = [
        parse_response(http_response("GET", "application/json", r0).into_bytes()).unwrap(),
        parse_response(http_response("GET", "application/json", r1).into_bytes()).unwrap(),
    ];
    let merged = merge_json(&resps).unwrap();
    let parsed: Value = serde_json::from_str(&merged).unwrap();
    assert_eq!(parsed["ember_requests_total"], 10);
    assert_eq!(parsed["ember_errors_total"], 7);

    // Reverse order: numeric first, then overwritten by non-numeric -> must fail naming key.
    let bad_last = [parse_response(
        http_response(
            "GET",
            "application/json",
            r#"{"ember_requests_total":7,"ember_requests_total":"oops"}"#,
        )
        .into_bytes(),
    )
    .unwrap()];
    let err = merge_json(&bad_last).unwrap_err();
    assert!(
        err.contains("\"ember_requests_total\"") && err.contains("is not a number"),
        "unexpected error: {err}"
    );

    // First bad key recovers via later numeric value; second bad key remains invalid.
    let second_bad = [parse_response(
        http_response(
            "GET",
            "application/json",
            r#"{"ember_requests_total":"bad1","ember_errors_total":"bad2","ember_requests_total":5}"#,
        )
        .into_bytes(),
    )
    .unwrap()];
    let err2 = merge_json(&second_bad).unwrap_err();
    assert!(
        err2.contains("\"ember_errors_total\"") && err2.contains("is not a number"),
        "unexpected error: {err2}"
    );

    // Non-trivial JSON escapes (`\u0061`, `\/`), negative ints, and exponents fall back cleanly.
    let exotic_r0 =
        r#"{"ember_requests_total":1e2,"ember_token_requests_total{token=\"\u0061\/b\"}":4}"#;
    let exotic_r1 = r#"{"ember_requests_total":25,"ember_token_requests_total{token=\"a/b\"}":6}"#;
    let exotic = [
        parse_response(http_response("GET", "application/json", exotic_r0).into_bytes()).unwrap(),
        parse_response(http_response("GET", "application/json", exotic_r1).into_bytes()).unwrap(),
    ];
    let merged_exotic: Value = serde_json::from_str(&merge_json(&exotic).unwrap()).unwrap();
    assert_eq!(merged_exotic["ember_requests_total"], 125.0);
    assert_eq!(
        merged_exotic["ember_token_requests_total{token=\"a/b\"}"],
        10
    );
}

#[test]
fn cursor_lockstep_and_lazy_metadata_match_across_interleaved_scopes_and_drift() {
    // `#2421 rev#9468` NOTE 2 + lockstep/drift + lazy follower metadata parity:
    // Interleave Rank0, synthetic-zero, SessionTrueHits, QueuedPrefillLanes, Sum, and Max.
    let r0_prom = concat!(
        "# HELP ember_prefill_seconds Rank0 prefill seconds.\n",
        "# TYPE ember_prefill_seconds gauge\n",
        "ember_prefill_seconds 1.5\n",
        "ember_requests_total 10\n",
        "ember_token_requests_total 0\n",
        "ember_kv_pool_watermark_pages 7\n",
        "ember_session_cache_admission_hits_total 20\n",
        "ember_session_cache_world_misses_total 3\n",
        "ember_session_cache_true_hits_total 999\n",
        "ember_admission_queue_depth 4\n",
        "ember_queued_prefill_lanes 6\n",
        "ember_errors_total 2\n",
    );
    // Follower 1 keeps lockstep through the prefix, then adds a follower-only family
    // with `# HELP`/`# TYPE` absent from rank 0 AND a labelled token that suppresses rank 0's synthetic zero.
    let r1_prom = concat!(
        "# HELP ember_prefill_seconds Rank0 prefill seconds.\n",
        "# TYPE ember_prefill_seconds gauge\n",
        "ember_prefill_seconds 9.5\n",
        "ember_requests_total 30\n",
        "ember_token_requests_total 0\n",
        "ember_kv_pool_watermark_pages 19\n",
        "ember_session_cache_admission_hits_total 15\n",
        "ember_session_cache_world_misses_total 2\n",
        "ember_session_cache_true_hits_total 888\n",
        "ember_admission_queue_depth 4\n",
        "ember_queued_prefill_lanes 9\n",
        "ember_errors_total 5\n",
        "# HELP ember_token_requests_total Requests by token.\n",
        "# TYPE ember_token_requests_total counter\n",
        "ember_token_requests_total{token=\"f1\"} 11\n",
    );
    let prom_resps = [
        parse_response(http_response("GET", "text/plain; version=0.0.4", r0_prom).into_bytes())
            .unwrap(),
        parse_response(http_response("GET", "text/plain; version=0.0.4", r1_prom).into_bytes())
            .unwrap(),
    ];
    let merged_prom = merge_prometheus(&prom_resps).unwrap();
    assert_eq!(
        prometheus_value(&merged_prom, "ember_prefill_seconds"),
        "1.5"
    );
    assert_eq!(prometheus_value(&merged_prom, "ember_requests_total"), "40");
    assert!(!merged_prom.contains("\nember_token_requests_total 0\n"));
    assert_eq!(
        prometheus_value(&merged_prom, "ember_kv_pool_watermark_pages"),
        "19"
    );
    assert_eq!(
        prometheus_value(&merged_prom, "ember_session_cache_true_hits_total"),
        "30"
    );
    // queued = (6-4) + (9-4) + 4 = 11
    assert_eq!(
        prometheus_value(&merged_prom, "ember_queued_prefill_lanes"),
        "11"
    );
    assert_eq!(prometheus_value(&merged_prom, "ember_errors_total"), "7");
    assert_eq!(
        prometheus_value(&merged_prom, "ember_token_requests_total{token=\"f1\"}"),
        "11"
    );
    // Lazy follower metadata must still emit HELP/TYPE for the follower-only family.
    let help_pos = merged_prom
        .find("# HELP ember_token_requests_total Requests by token.\n")
        .expect("follower-only HELP line must be emitted");
    let type_pos = merged_prom
        .find("# TYPE ember_token_requests_total counter\n")
        .expect("follower-only TYPE line must be emitted");
    let sample_pos = merged_prom
        .find("ember_token_requests_total{token=\"f1\"} 11\n")
        .expect("follower-only sample must be emitted");
    assert!(help_pos < sample_pos && type_pos < sample_pos);

    // Follower duplicate Prometheus key after lockstep prefix must still fail closed.
    let dup_prom = [
        parse_response(
            http_response(
                "GET",
                "text/plain; version=0.0.4",
                "ember_requests_total 1\nember_errors_total 2\n",
            )
            .into_bytes(),
        )
        .unwrap(),
        parse_response(
            http_response(
                "GET",
                "text/plain; version=0.0.4",
                "ember_requests_total 3\nember_requests_total 4\n",
            )
            .into_bytes(),
        )
        .unwrap(),
    ];
    assert!(merge_prometheus(&dup_prom)
        .unwrap_err()
        .contains("repeated Prometheus series"));

    // Pure-lockstep strict-prefix follower missing a required trailing metric must fail closed.
    let prefix_short = [
        parse_response(
            http_response(
                "GET",
                "application/json",
                r#"{"ember_requests_total":1,"ember_errors_total":2}"#,
            )
            .into_bytes(),
        )
        .unwrap(),
        parse_response(
            http_response("GET", "application/json", r#"{"ember_requests_total":3}"#).into_bytes(),
        )
        .unwrap(),
    ];
    let short_err = merge_json(&prefix_short).unwrap_err();
    assert!(
        short_err.contains("rank 1 is missing required metric \"ember_errors_total\""),
        "unexpected error: {short_err}"
    );

    // Pure-lockstep strict-prefix follower missing an optional labelled trailing metric succeeds.
    let prefix_short_labelled = [
        parse_response(
            http_response(
                "GET",
                "application/json",
                r#"{"ember_requests_total":1,"ember_token_requests_total{token=\"a\"}":5}"#,
            )
            .into_bytes(),
        )
        .unwrap(),
        parse_response(
            http_response("GET", "application/json", r#"{"ember_requests_total":3}"#).into_bytes(),
        )
        .unwrap(),
    ];
    let merged_short: Value =
        serde_json::from_str(&merge_json(&prefix_short_labelled).unwrap()).unwrap();
    assert_eq!(merged_short["ember_requests_total"], 4);
    assert_eq!(merged_short["ember_token_requests_total{token=\"a\"}"], 5);
}

#[test]
fn shadow_metrics_merge_world_gauges_from_rank0_and_sum_probe_counters() {
    let make_prom = |rank: u64, launches: u64, hits: u64, elim: u64, oracle: u64| {
        let remote_deflected_bps = 400 + rank * 10;
        let wire_sends_eliminated_bps = 200 + rank * 5;
        let epoch_latency = 0.010 + rank as f64 * 0.001;
        let elapsed_total = 0.100 + rank as f64 * 0.010;
        let swap_mibs = 100.0 + rank as f64 * 10.0;
        format!(
            "\
ember_shadow_mode 2\n\
ember_shadow_slots_per_rank 2\n\
ember_shadow_vram_bytes_per_rank 1504113920\n\
ember_shadow_populated_slots 320\n\
ember_shadow_total_slots 320\n\
ember_shadow_oracle_topk_remote_deflected_bps {oracle}\n\
ember_shadow_oracle_uniform_k1_bps 1800\n\
ember_shadow_oracle_uniform_k2_bps {oracle}\n\
ember_shadow_oracle_uniform_k4_bps 4800\n\
ember_shadow_oracle_uniform_k8_bps 6700\n\
ember_shadow_oracle_uniform_k16_bps 8400\n\
ember_shadow_oracle_elastic_k1_bps 2400\n\
ember_shadow_oracle_elastic_k2_bps 3950\n\
ember_shadow_oracle_elastic_k4_bps 5600\n\
ember_shadow_oracle_elastic_k8_bps 7350\n\
ember_shadow_refresh_epochs_total 4\n\
ember_shadow_swaps_applied_total 128\n\
ember_shadow_swap_p2p_bytes_total 2264924160\n\
ember_shadow_remote_deflected_bps {remote_deflected_bps}\n\
ember_shadow_wire_sends_eliminated_bps {wire_sends_eliminated_bps}\n\
ember_shadow_refresh_epoch_latency_seconds {epoch_latency:.6}\n\
ember_shadow_refresh_elapsed_seconds_total {elapsed_total:.6}\n\
ember_shadow_swap_p2p_mib_per_second {swap_mibs:.6}\n\
ember_shadow_probe_graphs_patched 10\n\
ember_shadow_probe_nodes_patched 400\n\
ember_shadow_route_launches_total {launches}\n\
ember_shadow_routed_tokens_total {}\n\
ember_shadow_native_local_tokens_total {}\n\
ember_shadow_remote_routed_tokens_total {}\n\
ember_shadow_hit_tokens_total {hits}\n\
ember_shadow_baseline_remote_sends_total {}\n\
ember_shadow_actual_remote_sends_total {}\n\
ember_shadow_eliminated_remote_sends_total {elim}\n",
            1000 + rank * 100,
            250 + rank * 25,
            750 + rank * 75,
            500 + rank * 50,
            (500 + rank * 50) - elim,
        )
    };
    let docs = [
        parse_response(
            http_response(
                "GET",
                "text/plain; version=0.0.4",
                &make_prom(0, 40, 100, 30, 3120),
            )
            .into_bytes(),
        )
        .unwrap(),
        parse_response(
            http_response(
                "GET",
                "text/plain; version=0.0.4",
                &make_prom(1, 40, 120, 40, 2900),
            )
            .into_bytes(),
        )
        .unwrap(),
        parse_response(
            http_response(
                "GET",
                "text/plain; version=0.0.4",
                &make_prom(2, 40, 80, 20, 2900),
            )
            .into_bytes(),
        )
        .unwrap(),
        parse_response(
            http_response(
                "GET",
                "text/plain; version=0.0.4",
                &make_prom(3, 40, 110, 35, 2900),
            )
            .into_bytes(),
        )
        .unwrap(),
    ];
    let merged = merge_prometheus(&docs).unwrap();
    // World gauges stay at rank 0 (never multiplied by 4).
    assert_eq!(prometheus_value(&merged, "ember_shadow_mode"), "2");
    assert_eq!(
        prometheus_value(&merged, "ember_shadow_slots_per_rank"),
        "2"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_shadow_vram_bytes_per_rank"),
        "1504113920"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_shadow_populated_slots"),
        "320"
    );
    assert_eq!(prometheus_value(&merged, "ember_shadow_total_slots"), "320");
    assert_eq!(
        prometheus_value(&merged, "ember_shadow_oracle_topk_remote_deflected_bps"),
        "3120"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_shadow_oracle_uniform_k1_bps"),
        "1800"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_shadow_oracle_uniform_k2_bps"),
        "3120"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_shadow_oracle_uniform_k4_bps"),
        "4800"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_shadow_oracle_uniform_k8_bps"),
        "6700"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_shadow_oracle_uniform_k16_bps"),
        "8400"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_shadow_oracle_elastic_k1_bps"),
        "2400"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_shadow_oracle_elastic_k2_bps"),
        "3950"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_shadow_oracle_elastic_k4_bps"),
        "5600"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_shadow_oracle_elastic_k8_bps"),
        "7350"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_shadow_refresh_epochs_total"),
        "4"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_shadow_swaps_applied_total"),
        "128"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_shadow_swap_p2p_bytes_total"),
        "2264924160"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_shadow_remote_deflected_bps"),
        "400"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_shadow_wire_sends_eliminated_bps"),
        "200"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_shadow_refresh_epoch_latency_seconds"),
        "0.01"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_shadow_refresh_elapsed_seconds_total"),
        "0.1"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_shadow_swap_p2p_mib_per_second"),
        "100.0"
    );
    // Per-rank counters sum across all 4 ranks.
    assert_eq!(
        prometheus_value(&merged, "ember_shadow_probe_graphs_patched"),
        "40"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_shadow_probe_nodes_patched"),
        "1600"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_shadow_route_launches_total"),
        "160"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_shadow_hit_tokens_total"),
        "410"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_shadow_eliminated_remote_sends_total"),
        "125"
    );
}

#[test]
fn vmm_tier_metrics_sum_across_dp_ep_ranks_in_prometheus_and_json() {
    let make_prom = |rank: u64| {
        let m = rank + 1;
        format!(
            "ember_requests_total {m}\n\
             ember_vmm_tier_demoted_pages_total {}\n\
             ember_vmm_tier_promoted_pages_total {}\n\
             ember_vmm_tier_demoted_pcie_bytes_total {}\n\
             ember_vmm_tier_promoted_pcie_bytes_total {}\n\
             ember_vmm_tier_gddr7_d2d_bytes_total {}\n\
             ember_vmm_tier_async_migrations_total {}\n\
             ember_vmm_tier_displaced_leases_retired_total {}\n\
             ember_vmm_tier_migration_failures_total {}\n\
             ember_vmm_tier_vram_capacity_pages {}\n\
             ember_vmm_tier_vram_used_pages {}\n\
             ember_vmm_tier_host_capacity_pages {}\n\
             ember_vmm_tier_host_used_pages {}\n",
            m * 100,
            m * 20,
            m * 9_216_000,
            m * 1_843_200,
            m * 2_176_000,
            m * 3,
            m * 2,
            rank % 2,
            65_441,
            m * 10_000,
            157_500,
            m * 25_000,
        )
    };
    let prom_docs: Vec<Response> = (0..4)
        .map(|r| {
            parse_response(
                http_response("GET", "text/plain; version=0.0.4", &make_prom(r)).into_bytes(),
            )
            .unwrap()
        })
        .collect();
    let merged_prom = merge_prometheus(&prom_docs).expect("DP-EP Prometheus VMM merge");
    assert_eq!(
        prometheus_value(&merged_prom, "ember_vmm_tier_demoted_pages_total"),
        "1000"
    );
    assert_eq!(
        prometheus_value(&merged_prom, "ember_vmm_tier_promoted_pages_total"),
        "200"
    );
    assert_eq!(
        prometheus_value(&merged_prom, "ember_vmm_tier_demoted_pcie_bytes_total"),
        "92160000"
    );
    assert_eq!(
        prometheus_value(&merged_prom, "ember_vmm_tier_promoted_pcie_bytes_total"),
        "18432000"
    );
    assert_eq!(
        prometheus_value(&merged_prom, "ember_vmm_tier_gddr7_d2d_bytes_total"),
        "21760000"
    );
    assert_eq!(
        prometheus_value(&merged_prom, "ember_vmm_tier_async_migrations_total"),
        "30"
    );
    assert_eq!(
        prometheus_value(
            &merged_prom,
            "ember_vmm_tier_displaced_leases_retired_total"
        ),
        "20"
    );
    assert_eq!(
        prometheus_value(&merged_prom, "ember_vmm_tier_migration_failures_total"),
        "2"
    );
    assert_eq!(
        prometheus_value(&merged_prom, "ember_vmm_tier_vram_capacity_pages"),
        "261764"
    );
    assert_eq!(
        prometheus_value(&merged_prom, "ember_vmm_tier_vram_used_pages"),
        "100000"
    );
    assert_eq!(
        prometheus_value(&merged_prom, "ember_vmm_tier_host_capacity_pages"),
        "630000"
    );
    assert_eq!(
        prometheus_value(&merged_prom, "ember_vmm_tier_host_used_pages"),
        "250000"
    );

    let json_docs: Vec<Response> = (0..4)
        .map(|r| {
            let m = r + 1;
            let body = serde_json::json!({
                "ember_requests_total": m,
                "ember_vmm_tier_demoted_pages_total": m * 100,
                "ember_vmm_tier_promoted_pages_total": m * 20,
                "ember_vmm_tier_demoted_pcie_bytes_total": m * 9_216_000,
                "ember_vmm_tier_promoted_pcie_bytes_total": m * 1_843_200,
                "ember_vmm_tier_gddr7_d2d_bytes_total": m * 2_176_000,
                "ember_vmm_tier_async_migrations_total": m * 3,
                "ember_vmm_tier_displaced_leases_retired_total": m * 2,
                "ember_vmm_tier_migration_failures_total": r % 2,
                "ember_vmm_tier_vram_capacity_pages": 65_441,
                "ember_vmm_tier_vram_used_pages": m * 10_000,
                "ember_vmm_tier_host_capacity_pages": 157_500,
                "ember_vmm_tier_host_used_pages": m * 25_000,
            })
            .to_string();
            parse_response(http_response("GET", "application/json", &body).into_bytes()).unwrap()
        })
        .collect();
    let merged_json: Value =
        serde_json::from_str(&merge_json(&json_docs).expect("DP-EP JSON VMM merge")).unwrap();
    assert_eq!(merged_json["ember_vmm_tier_demoted_pages_total"], 1000);
    assert_eq!(merged_json["ember_vmm_tier_vram_capacity_pages"], 261_764);
    assert_eq!(merged_json["ember_vmm_tier_vram_used_pages"], 100_000);
    assert_eq!(merged_json["ember_vmm_tier_host_capacity_pages"], 630_000);
    assert_eq!(merged_json["ember_vmm_tier_host_used_pages"], 250_000);
}

#[test]
fn vmm_tier_metrics_merge_cleanly_when_only_a_subset_of_ranks_enabled_vmm() {
    let vmm_prom_tail = |m: u64| {
        format!(
            "# HELP ember_vmm_tier_demoted_pages_total KV pages demoted.\n\
             # TYPE ember_vmm_tier_demoted_pages_total counter\n\
             ember_vmm_tier_demoted_pages_total {}\n\
             # HELP ember_vmm_tier_host_capacity_pages Host-NUMA capacity.\n\
             # TYPE ember_vmm_tier_host_capacity_pages gauge\n\
             ember_vmm_tier_host_capacity_pages {}\n\
             ember_vmm_tier_host_used_pages {}\n",
            m * 100,
            m * 160_232,
            m * 1_500,
        )
    };
    let make_prom = |reqs: u64, vmm_mult: Option<u64>| {
        let mut s = format!("ember_requests_total {reqs}\n");
        if let Some(m) = vmm_mult {
            s.push_str(&vmm_prom_tail(m));
        }
        parse_response(http_response("GET", "text/plain; version=0.0.4", &s).into_bytes()).unwrap()
    };
    let make_json = |reqs: u64, vmm_mult: Option<u64>| {
        let mut obj = serde_json::json!({ "ember_requests_total": reqs });
        if let Some(m) = vmm_mult {
            let map = obj.as_object_mut().unwrap();
            map.insert(
                "ember_vmm_tier_demoted_pages_total".into(),
                (m * 100).into(),
            );
            map.insert(
                "ember_vmm_tier_host_capacity_pages".into(),
                (m * 160_232).into(),
            );
            map.insert("ember_vmm_tier_host_used_pages".into(), (m * 1_500).into());
        }
        parse_response(http_response("GET", "application/json", &obj.to_string()).into_bytes())
            .unwrap()
    };

    // Case A: Rank 0..2 fell back to pure VRAM, only Rank 3 has Host-NUMA VMM active.
    let prom_follower_only = vec![
        make_prom(10, None),
        make_prom(20, None),
        make_prom(30, None),
        make_prom(40, Some(1)),
    ];
    let merged_a = merge_prometheus(&prom_follower_only)
        .expect("follower-only VMM series must not 502 /metrics");
    assert_eq!(prometheus_value(&merged_a, "ember_requests_total"), "100");
    assert_eq!(
        prometheus_value(&merged_a, "ember_vmm_tier_demoted_pages_total"),
        "100"
    );
    assert_eq!(
        prometheus_value(&merged_a, "ember_vmm_tier_host_capacity_pages"),
        "160232"
    );
    assert_eq!(
        prometheus_value(&merged_a, "ember_vmm_tier_host_used_pages"),
        "1500"
    );
    assert!(
        merged_a.contains("# HELP ember_vmm_tier_demoted_pages_total KV pages demoted.\n")
            && merged_a.contains("# TYPE ember_vmm_tier_demoted_pages_total counter\n"),
        "follower-only VMM metadata must be preserved in merged Prometheus output"
    );

    let json_follower_only = vec![
        make_json(10, None),
        make_json(20, None),
        make_json(30, None),
        make_json(40, Some(1)),
    ];
    let merged_json_a: Value = serde_json::from_str(
        &merge_json(&json_follower_only).expect("follower-only JSON VMM merge"),
    )
    .unwrap();
    assert_eq!(merged_json_a["ember_requests_total"], 100);
    assert_eq!(merged_json_a["ember_vmm_tier_demoted_pages_total"], 100);
    assert_eq!(merged_json_a["ember_vmm_tier_host_capacity_pages"], 160_232);
    assert_eq!(merged_json_a["ember_vmm_tier_host_used_pages"], 1_500);

    // Case B: Rank 0 + Rank 2 have Host-NUMA VMM active, Rank 1 + Rank 3 fell back to VRAM.
    let prom_rank0_active = vec![
        make_prom(10, Some(2)),
        make_prom(20, None),
        make_prom(30, Some(3)),
        make_prom(40, None),
    ];
    let merged_b = merge_prometheus(&prom_rank0_active)
        .expect("rank-0 VMM with VRAM-fallback followers must merge cleanly");
    assert_eq!(prometheus_value(&merged_b, "ember_requests_total"), "100");
    assert_eq!(
        prometheus_value(&merged_b, "ember_vmm_tier_demoted_pages_total"),
        "500"
    );
    assert_eq!(
        prometheus_value(&merged_b, "ember_vmm_tier_host_capacity_pages"),
        "801160"
    );
    assert_eq!(
        prometheus_value(&merged_b, "ember_vmm_tier_host_used_pages"),
        "7500"
    );

    let json_rank0_active = vec![
        make_json(10, Some(2)),
        make_json(20, None),
        make_json(30, Some(3)),
        make_json(40, None),
    ];
    let merged_json_b: Value = serde_json::from_str(
        &merge_json(&json_rank0_active)
            .expect("rank-0 JSON VMM merge with VRAM-fallback followers"),
    )
    .unwrap();
    assert_eq!(merged_json_b["ember_vmm_tier_demoted_pages_total"], 500);
    assert_eq!(merged_json_b["ember_vmm_tier_host_capacity_pages"], 801_160);
    assert_eq!(merged_json_b["ember_vmm_tier_host_used_pages"], 7_500);

    // Case C: Non-VMM stock unlabelled series must still fail closed in both directions.
    let stock_follower_only = vec![
        make_prom(1, None),
        parse_response(
            http_response(
                "GET",
                "text/plain; version=0.0.4",
                "ember_requests_total 2\nember_prefix_hits_total 5\n",
            )
            .into_bytes(),
        )
        .unwrap(),
    ];
    let err_a = merge_prometheus(&stock_follower_only).unwrap_err();
    assert!(
        err_a.contains("follower metrics contain unlabelled series"),
        "unexpected error: {err_a}"
    );
    let stock_rank0_only = vec![
        parse_response(
            http_response(
                "GET",
                "text/plain; version=0.0.4",
                "ember_requests_total 1\nember_prefix_hits_total 5\n",
            )
            .into_bytes(),
        )
        .unwrap(),
        make_prom(2, None),
    ];
    let err_b = merge_prometheus(&stock_rank0_only).unwrap_err();
    assert!(
        err_b.contains("missing required metric"),
        "unexpected error: {err_b}"
    );
}

#[test]
fn host_tier_metrics_sum_across_dp_ep_ranks_in_prometheus_and_json() {
    let make_prom = |reqs: u64, mul: Option<u64>| {
        let mut body = format!(
            "# HELP ember_requests_total Requests completed.\n\
             # TYPE ember_requests_total counter\n\
             ember_requests_total {reqs}\n"
        );
        if let Some(m) = mul {
            body.push_str(&format!(
                "# HELP ember_host_tier_records Live parked records.\n\
                 # TYPE ember_host_tier_records gauge\n\
                 ember_host_tier_records {}\n\
                 # HELP ember_host_tier_bytes Live charged bytes.\n\
                 # TYPE ember_host_tier_bytes gauge\n\
                 ember_host_tier_bytes {}\n\
                 # HELP ember_host_tier_records_bytes Live record bytes.\n\
                 # TYPE ember_host_tier_records_bytes gauge\n\
                 ember_host_tier_records_bytes {}\n\
                 # HELP ember_host_tier_preparked_records Preparked records.\n\
                 # TYPE ember_host_tier_preparked_records gauge\n\
                 ember_host_tier_preparked_records {}\n\
                 # HELP ember_host_tier_preparked_bytes Preparked bytes.\n\
                 # TYPE ember_host_tier_preparked_bytes gauge\n\
                 ember_host_tier_preparked_bytes {}\n\
                 # HELP ember_host_tier_bound_bytes Effective bound.\n\
                 # TYPE ember_host_tier_bound_bytes gauge\n\
                 ember_host_tier_bound_bytes {}\n\
                 # HELP ember_host_tier_configured_bound_bytes Configured bound.\n\
                 # TYPE ember_host_tier_configured_bound_bytes gauge\n\
                 ember_host_tier_configured_bound_bytes {}\n\
                 # HELP ember_host_tier_parks_total Parks.\n\
                 # TYPE ember_host_tier_parks_total counter\n\
                 ember_host_tier_parks_total {}\n\
                 # HELP ember_host_tier_parked_bytes_total Parked bytes.\n\
                 # TYPE ember_host_tier_parked_bytes_total counter\n\
                 ember_host_tier_parked_bytes_total {}\n\
                 # HELP ember_host_tier_restores_total Restores.\n\
                 # TYPE ember_host_tier_restores_total counter\n\
                 ember_host_tier_restores_total {}\n\
                 # HELP ember_host_tier_restored_bytes_total Restored bytes.\n\
                 # TYPE ember_host_tier_restored_bytes_total counter\n\
                 ember_host_tier_restored_bytes_total {}\n\
                 # HELP ember_host_tier_evictions_total Evictions.\n\
                 # TYPE ember_host_tier_evictions_total counter\n\
                 ember_host_tier_evictions_total {}\n\
                 # HELP ember_host_tier_headroom_trims_total Headroom trims.\n\
                 # TYPE ember_host_tier_headroom_trims_total counter\n\
                 ember_host_tier_headroom_trims_total {}\n\
                 # HELP ember_host_tier_headroom_declines_total Headroom declines.\n\
                 # TYPE ember_host_tier_headroom_declines_total counter\n\
                 ember_host_tier_headroom_declines_total {}\n",
                m * 10,
                m * 1_000_000,
                m * 800_000,
                m,
                m * 100_000,
                m * 4_000_000,
                m * 8_000_000,
                m * 30,
                m * 5_000_000,
                m * 15,
                m * 2_500_000,
                m * 12,
                m * 4,
                m * 2,
            ));
        }
        parse_response(http_response("GET", "text/plain; version=0.0.4", &body).into_bytes())
            .unwrap()
    };
    let make_json = |reqs: u64, mul: Option<u64>| {
        let mut obj = serde_json::json!({ "ember_requests_total": reqs });
        if let Some(m) = mul {
            let map = obj.as_object_mut().unwrap();
            map.insert("ember_host_tier_records".into(), (m * 10).into());
            map.insert("ember_host_tier_bytes".into(), (m * 1_000_000).into());
            map.insert("ember_host_tier_records_bytes".into(), (m * 800_000).into());
            map.insert("ember_host_tier_preparked_records".into(), m.into());
            map.insert(
                "ember_host_tier_preparked_bytes".into(),
                (m * 100_000).into(),
            );
            map.insert("ember_host_tier_bound_bytes".into(), (m * 4_000_000).into());
            map.insert(
                "ember_host_tier_configured_bound_bytes".into(),
                (m * 8_000_000).into(),
            );
            map.insert("ember_host_tier_parks_total".into(), (m * 30).into());
            map.insert(
                "ember_host_tier_parked_bytes_total".into(),
                (m * 5_000_000).into(),
            );
            map.insert("ember_host_tier_restores_total".into(), (m * 15).into());
            map.insert(
                "ember_host_tier_restored_bytes_total".into(),
                (m * 2_500_000).into(),
            );
            map.insert("ember_host_tier_evictions_total".into(), (m * 12).into());
            map.insert(
                "ember_host_tier_headroom_trims_total".into(),
                (m * 4).into(),
            );
            map.insert(
                "ember_host_tier_headroom_declines_total".into(),
                (m * 2).into(),
            );
        }
        parse_response(http_response("GET", "application/json", &obj.to_string()).into_bytes())
            .unwrap()
    };

    // 4-rank DP-EP world: all ranks active (multipliers 1+2+3+4 = 10).
    let prom_all = vec![
        make_prom(10, Some(1)),
        make_prom(20, Some(2)),
        make_prom(30, Some(3)),
        make_prom(40, Some(4)),
    ];
    let merged = merge_prometheus(&prom_all).expect("4-rank host_tier merge");
    assert_eq!(prometheus_value(&merged, "ember_host_tier_records"), "100");
    assert_eq!(
        prometheus_value(&merged, "ember_host_tier_bytes"),
        "10000000"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_host_tier_bound_bytes"),
        "40000000"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_host_tier_configured_bound_bytes"),
        "80000000"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_host_tier_parks_total"),
        "300"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_host_tier_restores_total"),
        "150"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_host_tier_headroom_trims_total"),
        "40"
    );
    assert_eq!(
        prometheus_value(&merged, "ember_host_tier_headroom_declines_total"),
        "20"
    );

    let json_all = vec![
        make_json(10, Some(1)),
        make_json(20, Some(2)),
        make_json(30, Some(3)),
        make_json(40, Some(4)),
    ];
    let merged_json: Value =
        serde_json::from_str(&merge_json(&json_all).expect("4-rank host_tier JSON merge")).unwrap();
    assert_eq!(merged_json["ember_host_tier_records"], 100);
    assert_eq!(merged_json["ember_host_tier_bytes"], 10_000_000);
    assert_eq!(merged_json["ember_host_tier_records_bytes"], 8_000_000);
    assert_eq!(merged_json["ember_host_tier_preparked_records"], 10);
    assert_eq!(merged_json["ember_host_tier_preparked_bytes"], 1_000_000);
    assert_eq!(merged_json["ember_host_tier_bound_bytes"], 40_000_000);
    assert_eq!(
        merged_json["ember_host_tier_configured_bound_bytes"],
        80_000_000
    );
    assert_eq!(merged_json["ember_host_tier_parks_total"], 300);
    assert_eq!(
        merged_json["ember_host_tier_parked_bytes_total"],
        50_000_000
    );
    assert_eq!(merged_json["ember_host_tier_restores_total"], 150);
    assert_eq!(
        merged_json["ember_host_tier_restored_bytes_total"],
        25_000_000
    );
    assert_eq!(merged_json["ember_host_tier_evictions_total"], 120);
    assert_eq!(merged_json["ember_host_tier_headroom_trims_total"], 40);
    assert_eq!(merged_json["ember_host_tier_headroom_declines_total"], 20);

    // Partial-rank presence (optional per-rank series must not fail closed).
    let prom_partial = vec![
        make_prom(10, None),
        make_prom(20, Some(2)),
        make_prom(30, None),
        make_prom(40, Some(3)),
    ];
    let merged_partial = merge_prometheus(&prom_partial).expect("partial-rank host_tier merge");
    assert_eq!(
        prometheus_value(&merged_partial, "ember_host_tier_records"),
        "50"
    );
    assert_eq!(
        prometheus_value(&merged_partial, "ember_host_tier_headroom_trims_total"),
        "20"
    );
}

#[test]
fn gpu_telemetry_metrics_merge_across_local_world_and_multinode_peers() {
    let make_prom = |reqs: u64, gpu_tail: &str| {
        let body = format!("ember_requests_total {reqs}\n{gpu_tail}");
        parse_response(http_response("GET", "text/plain; version=0.0.4", &body).into_bytes())
            .unwrap()
    };
    let make_json = |obj: serde_json::Value| {
        parse_response(http_response("GET", "application/json", &obj.to_string()).into_bytes())
            .unwrap()
    };

    // Case A: Single-process `--gpus` DP-EP world where rank 0 reports all
    // local GPUs and followers emit no GPU series.
    let rank0_all_prom = "\
# HELP ember_gpu_info Static hardware identity.\n\
# TYPE ember_gpu_info gauge\n\
ember_gpu_info{rank=\"0\",gpu=\"0\",name=\"NVIDIA RTX PRO 6000\"} 1\n\
ember_gpu_info{rank=\"1\",gpu=\"1\",name=\"NVIDIA RTX PRO 6000\"} 1\n\
# HELP ember_gpu_power_watts Instantaneous board power draw.\n\
# TYPE ember_gpu_power_watts gauge\n\
ember_gpu_power_watts{rank=\"0\",gpu=\"0\"} 324.500\n\
ember_gpu_power_watts{rank=\"1\",gpu=\"1\"} 320.250\n\
# HELP ember_gpu_gpc_clock_vf_offset_mhz Core VF offset.\n\
# TYPE ember_gpu_gpc_clock_vf_offset_mhz gauge\n\
ember_gpu_gpc_clock_vf_offset_mhz{rank=\"0\",gpu=\"0\"} 250\n\
ember_gpu_gpc_clock_vf_offset_mhz{rank=\"1\",gpu=\"1\"} -50\n";

    let merged_local = merge_prometheus(&[make_prom(10, rank0_all_prom), make_prom(20, "")])
        .expect("local world rank-0 gpu telemetry must merge cleanly");
    assert_eq!(
        prometheus_value(&merged_local, "ember_requests_total"),
        "30"
    );
    assert_eq!(
        prometheus_value(
            &merged_local,
            "ember_gpu_info{rank=\"0\",gpu=\"0\",name=\"NVIDIA RTX PRO 6000\"}"
        ),
        "1"
    );
    assert_eq!(
        prometheus_value(&merged_local, "ember_gpu_power_watts{rank=\"0\",gpu=\"0\"}"),
        "324.5"
    );
    assert_eq!(
        prometheus_value(&merged_local, "ember_gpu_power_watts{rank=\"1\",gpu=\"1\"}"),
        "320.25"
    );
    assert_eq!(
        prometheus_value(
            &merged_local,
            "ember_gpu_gpc_clock_vf_offset_mhz{rank=\"0\",gpu=\"0\"}"
        ),
        "250"
    );
    assert_eq!(
        prometheus_value(
            &merged_local,
            "ember_gpu_gpc_clock_vf_offset_mhz{rank=\"1\",gpu=\"1\"}"
        ),
        "-50"
    );

    // Case B: Multi-node `--peer` world where each rank node emits its own GPU.
    let rank0_peer_prom = "\
# HELP ember_gpu_power_watts Instantaneous board power draw.\n\
# TYPE ember_gpu_power_watts gauge\n\
ember_gpu_power_watts{rank=\"0\",gpu=\"0\"} 310.000\n\
# HELP ember_gpu_mem_clock_vf_offset_mhz Memory VF offset.\n\
# TYPE ember_gpu_mem_clock_vf_offset_mhz gauge\n\
ember_gpu_mem_clock_vf_offset_mhz{rank=\"0\",gpu=\"0\"} 6000\n";
    let rank1_peer_prom = "\
# HELP ember_gpu_power_watts Instantaneous board power draw.\n\
# TYPE ember_gpu_power_watts gauge\n\
ember_gpu_power_watts{rank=\"1\",gpu=\"0\"} 315.500\n\
# HELP ember_gpu_mem_clock_vf_offset_mhz Memory VF offset.\n\
# TYPE ember_gpu_mem_clock_vf_offset_mhz gauge\n\
ember_gpu_mem_clock_vf_offset_mhz{rank=\"1\",gpu=\"0\"} 6000\n";

    let merged_peer =
        merge_prometheus(&[make_prom(5, rank0_peer_prom), make_prom(7, rank1_peer_prom)])
            .expect("multi-node per-rank gpu telemetry must merge cleanly");
    assert_eq!(prometheus_value(&merged_peer, "ember_requests_total"), "12");
    assert_eq!(
        prometheus_value(&merged_peer, "ember_gpu_power_watts{rank=\"0\",gpu=\"0\"}"),
        "310.0"
    );
    assert_eq!(
        prometheus_value(&merged_peer, "ember_gpu_power_watts{rank=\"1\",gpu=\"0\"}"),
        "315.5"
    );
    assert_eq!(
        prometheus_value(
            &merged_peer,
            "ember_gpu_mem_clock_vf_offset_mhz{rank=\"1\",gpu=\"0\"}"
        ),
        "6000"
    );

    // JSON parity including negative VF offsets and multi-node follower union.
    let merged_json: Value = serde_json::from_str(
        &merge_json(&[
            make_json(serde_json::json!({
                "ember_requests_total": 5,
                "ember_gpu_power_watts{rank=\"0\",gpu=\"0\"}": 310.0,
                "ember_gpu_gpc_clock_vf_offset_mhz{rank=\"0\",gpu=\"0\"}": 250,
            })),
            make_json(serde_json::json!({
                "ember_requests_total": 7,
                "ember_gpu_power_watts{rank=\"1\",gpu=\"0\"}": 315.5,
                "ember_gpu_gpc_clock_vf_offset_mhz{rank=\"1\",gpu=\"0\"}": -50,
            })),
        ])
        .expect("json gpu telemetry merge"),
    )
    .unwrap();
    assert_eq!(merged_json["ember_requests_total"], 12);
    assert_eq!(
        merged_json["ember_gpu_power_watts{rank=\"0\",gpu=\"0\"}"],
        310.0
    );
    assert_eq!(
        merged_json["ember_gpu_power_watts{rank=\"1\",gpu=\"0\"}"],
        315.5
    );
    assert_eq!(
        merged_json["ember_gpu_gpc_clock_vf_offset_mhz{rank=\"0\",gpu=\"0\"}"],
        250
    );
    assert_eq!(
        merged_json["ember_gpu_gpc_clock_vf_offset_mhz{rank=\"1\",gpu=\"0\"}"],
        -50
    );
}
