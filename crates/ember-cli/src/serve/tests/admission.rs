//! The `admission` serve tests; moved out of `serve.rs` unchanged (wave 3).
use super::protocol::status_line;
use super::*;
mod errors;
mod pool;
mod prefetch;
mod scheduling;
mod surface;
mod wave_front;
mod world;
/// One armed successor: the record `prefetch_dense_successors` left at the
/// previous boundary. `event: None` is what a CPU replay's launch looks
/// like (there is no device to record one), which the fence drains with a
/// stream sync instead.
pub(crate) fn armed_successor(slot: i64) -> DenseInflight {
    DenseInflight {
        sequence: 9,
        frame: 1,
        slots: vec![slot],
        generations: vec![1],
        prefix_tags: vec![0],
        lease_tags: vec![0],
        event: None,
        timeline: None,
        engram: None,
        staged: None,
        plan_us: 0,
        stage_us: 0,
        build_us: 0,
        launch_us: 0,
    }
}

/// The same record with an event that never completes, for the idle-stop
/// fence test. `entered` is set by the event's first `query`.
#[cfg(test)]
pub(crate) fn armed_successor_blocking(
    slot: i64,
    entered: Arc<std::sync::atomic::AtomicBool>,
) -> DenseInflight {
    DenseInflight {
        event: Some(DenseEvent::blocking_probe(entered)),
        ..armed_successor(slot)
    }
}

/// [`armed_successor_blocking`] with the host staging frame an asynchronous
/// launch carries: the frame owns the sources of its `copy_htod_async`
/// calls, so a fence that drops the record frees them (review 3469,
/// blocker 2). Three writes stand in for a decode block.
#[cfg(test)]
pub(crate) fn armed_successor_blocking_staged(
    slot: i64,
    entered: Arc<std::sync::atomic::AtomicBool>,
) -> DenseInflight {
    let writes = (0..3)
        .map(|index| ember_core::FrameWrite {
            launch: 0,
            buffer: format!("staged{index}"),
            offset: 0,
            alloc: None,
            data: Some(vec![index as u8; 8]),
            len: 8,
            addr: 0x1000 + 8 * index as u64,
            synchronous: false,
            stream: None,
        })
        .collect();
    DenseInflight {
        staged: Some(crate::serve::lanes::DenseStaged::frame(ember_core::Frame {
            writes,
            ..ember_core::Frame::default()
        })),
        ..armed_successor_blocking(slot, entered)
    }
}

pub(crate) fn ladder(names: &[&str]) -> (Vec<String>, Vec<Option<(usize, usize)>>) {
    names
        .iter()
        .enumerate()
        .map(|(at, name)| {
            let window = name
                .starts_with("prefill")
                .then_some((at * 128, at * 128 + 128));
            ((*name).to_string(), window)
        })
        .unzip()
}

pub(crate) fn model2_without_numeric() -> ember_core::ModelContract {
    ember_core::ModelContract {
        version: 0,
        vocabulary: 0,
        vision: Default::default(),
        cache: Default::default(),
        frontend: Default::default(),
        audio: None,
        graphs: vec![ember_core::GraphContract {
            pending_token: None,
            name: "decode_step".to_string(),
            kind: 5,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: Vec::new(),
        }],
    }
}

pub(crate) fn queued_test_job(
    queue: &mut crate::admission::Queue<Job>,
    at: std::time::Instant,
    path: &str,
    wave: Option<WaveTag>,
) {
    let (server, client) = pair();
    drop(client);
    queue.push(
        at,
        Job {
            stream: server.stream,
            request: Some((
                "POST".to_string(),
                path.to_string(),
                Vec::new(),
                String::new(),
            )),
            enqueued_at: at,
            wave,
            wave_checked: true,
            permit: None,
        },
    );
}

/// One lane job as the poll front hands it off: the tag is already parsed
/// (the front sets `wave` and counts the lane in `WaveDelivery`).
pub(crate) fn fake_wave_job(tag: WaveTag) -> Job {
    let (server, client) = pair();
    drop(client);
    Job {
        stream: server.stream,
        request: Some((
            "POST".to_string(),
            "/v1/chat/completions".to_string(),
            Vec::new(),
            format!(
                "X-Ember-Wave-Id: {}\r\nX-Ember-Wave-Lane: {}\r\n\
                     X-Ember-Wave-Lanes: {}\r\n",
                tag.id, tag.lane, tag.lanes
            ),
        )),
        enqueued_at: std::time::Instant::now(),
        wave: Some(tag),
        wave_checked: true,
        permit: None,
    }
}

/// Deliver one fake lane exactly as the poll front does: put the job in
/// the rank's reader channel, then record the lane in the delivery count.
/// An accepted lane is therefore in the channel before `complete` flips.
pub(crate) fn deliver_fake_wave_lane(
    tx: &std::sync::mpsc::SyncSender<Job>,
    delivery: &WaveDelivery,
    tag: WaveTag,
) {
    tx.send(fake_wave_job(tag))
        .expect("the rank reader channel");
    delivery.observe(tag);
}

/// Spawn a real poll front whose `WaveDelivery` is visible to the test.
/// `pending` is owned by the calling test so the front can borrow it for
/// the thread's lifetime; a shared static would make parallel tests race
/// on one pending count.
fn spawn_pre_handoff_front(
    listener: std::net::TcpListener,
    limit: std::sync::Arc<crate::accept::Limit>,
    read_age: fn(&front::RequestReader) -> std::time::Duration,
    capacity: usize,
    pending: &'static std::sync::atomic::AtomicUsize,
) -> (
    std::net::SocketAddr,
    std::sync::mpsc::Receiver<Job>,
    std::sync::Arc<WaveDelivery>,
) {
    let addr = listener.local_addr().expect("addr");
    let (tx, work) = std::sync::mpsc::sync_channel(capacity);
    let delivery = std::sync::Arc::new(WaveDelivery::default());
    let config = front::FrontConfig {
        world: None,
        limit,
        read_timeout: std::time::Duration::from_secs(5),
        pending_limit: capacity,
        pending,
        malformed_reads: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
        wave_delivery: std::sync::Arc::clone(&delivery),
        context_dead: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        graphs_ready: std::sync::Arc::new(GraphSeedStatus::complete()),
        metrics_snapshot: std::sync::Arc::new(front::MetricsSnapshot::default()),
        cors_origins: Vec::new(),
        self_test: None,
        lane_witness: Default::default(),
        drain: &crate::serve::drain::GLOBAL,
        dp_ep_pre_prep: None,
        discovery: None,
    };
    std::thread::spawn(move || {
        front::TEST_READ_AGE.set(Some(read_age));
        front::run_front(listener, tx, config, std::time::Instant::now()).expect("front runs");
    });
    (addr, work, delivery)
}

pub(crate) fn tagged_wave_request(id: u64, lane: usize, lanes: usize) -> String {
    format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\n\
             Content-Type: application/json\r\n\
             X-Ember-Wave-Id: {id}\r\nX-Ember-Wave-Lane: {lane}\r\n\
             X-Ember-Wave-Lanes: {lanes}\r\nContent-Length: 2\r\n\r\n{{}}"
    )
}

pub(crate) fn wait_for_pre_handoff(mut condition: impl FnMut() -> bool, what: &str) {
    for _ in 0..600 {
        if condition() {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    panic!("timed out waiting for {what}");
}

pub(crate) fn backed_pages(pages: u64) -> BackedPages {
    BackedPages {
        pages,
        page_bytes: 32_768,
    }
}

pub(crate) fn prompt_buffer(
    name: &str,
    dtype: &str,
    shape: &[u64],
    capacity: u64,
) -> BufferBinding {
    BufferBinding {
        name: name.into(),
        capacity,
        dtype: dtype.into(),
        shape: shape.to_vec(),
        device: Some("stage".into()),
        offset: Some(0),
        arena_selector: None,
    }
}

pub(crate) fn prompt_graph(name: &str, source: u64) -> GraphContract {
    GraphContract {
        pending_token: None,
        name: name.into(),
        kind: SCORED_PREFILL_KIND,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs: vec![ember_core::contract::ContractInput {
            name: PROMPT_TARGET_BUFFER.into(),
            source,
            indexing: 4,
            value_offset: 0,
            padding: 0,
            tensor: None,
        }],
    }
}

pub(crate) fn declared_prompt_surface() -> PromptLogprobSurface {
    let buffers = vec![
        prompt_buffer(PROMPT_TARGET_BUFFER, "int32", &[64], 256),
        prompt_buffer(PROMPT_LOGPROBS_BUFFER, "int32", &[2, 64, 43], 22_016),
    ];
    let graphs = vec![prompt_graph("logprob64", PROMPT_TARGET_SOURCE)];
    PromptLogprobSurface::from_parts(&buffers, &graphs)
}
