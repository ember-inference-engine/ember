use super::*;
use serde_json::Value;
use std::fs;
use std::os::unix::fs::{symlink, PermissionsExt};
use std::sync::atomic::{AtomicUsize, Ordering};

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static ID: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "ember-record-test-{}-{}-{}",
            std::process::id(),
            now_us(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        DirBuilder::new().mode(0o700).create(&dir).unwrap();
        Self(dir)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn restart_preserves_both_private_files_and_shutdown_drains_the_queue() {
    let state = Temp::new();
    for boot in 0..2 {
        let j = Journal::open_in(&state.0).unwrap();
        for i in 0..96 {
            j.submit("test", (boot, i, "first\nsecond"));
        }
    }
    let dir = state.0.join("ember-request-records");
    assert_eq!(dir.metadata().unwrap().mode() & 0o777, 0o700);
    let mut boots = Vec::new();
    for file in fs::read_dir(dir).unwrap() {
        let file = file.unwrap();
        assert_eq!(file.metadata().unwrap().mode() & 0o777, 0o600);
        let data = fs::read_to_string(file.path()).unwrap();
        let mut events = data
            .lines()
            .map(|line| serde_json::from_str::<Value>(line).unwrap());
        let first = events.next().unwrap();
        assert_eq!(first["schema"], SCHEMA);
        assert_eq!(first["kind"], "test");
        let boot = first["data"][0].as_u64().unwrap();
        boots.push(boot);
        for i in 1..96 {
            let row = events.next().unwrap();
            assert_eq!(row["data"], serde_json::json!([boot, i, "first\nsecond"]));
        }
        assert!(events.next().is_none());
    }
    boots.sort_unstable();
    assert_eq!(boots, [0, 1]);
}

#[test]
fn refuses_shared_directory_and_symlink_without_touching_destination() {
    let state = Temp::new();
    let target = Temp::new();
    let dir = state.0.join("ember-request-records");
    symlink(&target.0, &dir).unwrap();
    assert!(Journal::open_in(&state.0).is_err());
    assert_eq!(fs::read_dir(&target.0).unwrap().count(), 0);
    fs::remove_file(&dir).unwrap();
    fs::create_dir(&dir).unwrap();
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o755)).unwrap();
    assert!(Journal::open_in(&state.0).is_err());
    assert_eq!(fs::read_dir(dir).unwrap().count(), 0);
}

#[test]
fn utc_day_change_and_clock_rollback_never_overwrite_a_segment() {
    let state = Temp::new();
    let mut segments = Segments::open(state.0.clone()).unwrap();
    let start = segments.day * DAY_US;
    for (index, ts_us) in [start, start + DAY_US, start].into_iter().enumerate() {
        segments
            .append(
                ts_us,
                Box::new(Line {
                    schema: SCHEMA,
                    ts_us,
                    kind: "day",
                    data: index,
                }),
            )
            .unwrap();
    }
    drop(segments);
    let mut values = fs::read_dir(&state.0)
        .unwrap()
        .map(|entry| {
            let data = fs::read(entry.unwrap().path()).unwrap();
            serde_json::from_slice::<Value>(&data).unwrap()["data"]
                .as_u64()
                .unwrap()
        })
        .collect::<Vec<_>>();
    values.sort_unstable();
    assert_eq!(values, [0, 1, 2]);
}

fn summary_record(
    prefill_measured: bool,
    prefill_us: u64,
    ttft_measured: bool,
    ttft_us: u64,
) -> crate::serve_log::RequestRecord<'static> {
    crate::serve_log::RequestRecord {
        rank: 0,
        id: "presence-1",
        prompt: 100,
        cached: 80,
        prefill: 20,
        prefill_us,
        prefill_measured,
        join_runnable: 0,
        queue_us: 7,
        ttft_us,
        ttft_measured,
        first_content_us: 0,
        first_content_measured: false,
        out: 0,
        decode_us: 0,
        width_min: 0,
        width_max: 0,
        gate_degrades: 0,
        gate_degrade_reason: None,
        finish: "error",
        extras: crate::serve_log::RequestExtras::answered("m"),
        internal: false,
    }
}

#[test]
fn summary_presence_flags_keep_a_measured_zero_and_null_an_unmeasured_clock() {
    let state = Temp::new();
    let journal = Journal::open_in(&state.0).unwrap();
    journal.record_summary(&summary_record(false, 0, false, 0));
    journal.record_summary(&summary_record(true, 0, true, 0));
    drop(journal);
    let dir = state.0.join("ember-request-records");
    let file = fs::read_dir(dir).unwrap().next().unwrap().unwrap();
    let data = fs::read_to_string(file.path()).unwrap();
    let rows: Vec<Value> = data
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows.len(), 2);
    assert!(rows[0]["data"]["prefill_us"].is_null());
    assert!(rows[0]["data"]["ttft_us"].is_null());
    assert_eq!(rows[1]["data"]["prefill_us"], 0);
    assert_eq!(rows[1]["data"]["ttft_us"], 0);
}

#[test]
#[ignore = "timed CPU and local disk receipt, not an assertion about GPU throughput"]
fn c32_body_and_stream_writer_cost() {
    use std::sync::Arc;
    use std::time::Instant;
    let state = Temp::new();
    let journal = Arc::new(Journal::open_in(&state.0).unwrap());
    let prompt = serde_json::to_vec(&serde_json::json!({
        "messages": [{"role": "user", "content": "a".repeat(200 * 1024)}],
        "stream": true
    }))
    .unwrap();
    let frames = format!("data: {{\"delta\":\"{}\"}}\n\n", "x".repeat(135));
    // Construct inputs outside the measurement, as the server already owns
    // the HTTP body. Interleave 500 writes per lane, then finish the burst.
    let bodies: Vec<_> = (0..32).map(|_| prompt.clone()).collect();
    let start = Instant::now();
    let lanes: Vec<_> = bodies
        .into_iter()
        .map(|body| {
            let lane = direct::Direct::new(&journal, "/v1/chat/completions", "", body);
            let header = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n";
            lane.observe(&Ok(header.len()), header);
            lane
        })
        .collect();
    for _ in 0..500 {
        for lane in &lanes {
            lane.observe(&Ok(frames.len()), frames.as_bytes());
        }
    }
    let producer = start.elapsed();
    // The transport's finish/enqueue path: `Direct::drop` builds both rows.
    let finish_start = Instant::now();
    drop(lanes);
    let finish = finish_start.elapsed();
    let full = journal.full.load(Ordering::Relaxed);
    let wait_us = journal.blocked_us.load(Ordering::Relaxed);
    // The journal writer's remaining drain after the producer is done. This is
    // the asynchronous CPU/disk side, not serving-thread cost.
    let drain_start = Instant::now();
    drop(journal);
    let drain = drain_start.elapsed();
    let total = start.elapsed();
    let bytes: u64 = fs::read_dir(state.0.join("ember-request-records"))
        .unwrap()
        .map(|e| e.unwrap().metadata().unwrap().len())
        .sum();
    println!("body-journal c32: turns=32 frames=16000 producer_us={} finish_us={} drain_us={} total_us={} queue_full={full} wait_us={wait_us} file_bytes={bytes}",
        producer.as_micros(), finish.as_micros(), drain.as_micros(), total.as_micros());
    assert!(bytes >= 32 * (prompt.len() + 500 * frames.len()) as u64);
}
