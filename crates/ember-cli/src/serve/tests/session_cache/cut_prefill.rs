//! A client that leaves after its prompt was fully prefilled keeps the same
//! prompt checkpoint a normal finish leaves; the next request reuses it.
//!
//! The cut and the finish both run the production `handle_request`, and the
//! assertion is on what a client can observe: the next turn's `cached_tokens`.
//! The generated reply never becomes the stored endpoint. A cut without an
//! accepted prompt checkpoint, and a wave abort, publish nothing.
use super::*;
use std::io::BufRead;

const PATH: &str = "/v1/chat/completions";
const PAGE: usize = 16;
/// The scripted ladder's one visible token; its delta is the cue to close.
const CUE: char = 'x';

fn cut_prompt() -> serde_json::Value {
    serde_json::json!({
        "messages": [{"role": "user", "content": "a".repeat(200)}],
        "temperature": 0.7,
        "top_k": 5,
        "max_tokens": 512,
        "stream": true,
    })
}

/// The acceptance next turn: the original user message, the assistant's `OK.`
/// and a continuation request. The stored prompt endpoint ends before the
/// assistant turn, so this render still reproduces it.
fn extended_prompt() -> serde_json::Value {
    serde_json::json!({
        "messages": [
            {"role": "user", "content": "a".repeat(200)},
            {"role": "assistant", "content": "OK."},
            {"role": "user", "content": "Continue the reference with one short sentence."},
        ],
        "temperature": 0.7,
        "top_k": 5,
        "max_tokens": 1,
    })
}

fn cut_serving(tokens: Vec<u32>) -> Serving {
    let mut serving = replay_serving(false, &tokens, false);
    serving.page_tokens = PAGE;
    serving.prefix_cache = true;
    serving.session_cache = true;
    serving.prefix_boot = Some(test_boot(0x11, PAGE as u32));
    serving.slot_lo = 1;
    serving.slot_hi = 8;
    serving.next_slot = 1;
    serving.snapshot_row_lo = 1;
    serving.backed = Some(BackedPages {
        pages: 256,
        page_bytes: 1024,
    });
    declare_restore_graph(&mut serving);
    serving
}

/// The page boundary the production renderer says a replay reproduces, which
/// is the span a finished request's prompt checkpoint stores. Scripts the
/// accepted snapshot and returns `(boundary, prompt ids)`.
fn script_boundary(serving: &mut Serving, body: &serde_json::Value) -> (usize, Vec<u32>) {
    let (tokenizer, _) = replay_tokenizer();
    let input = chat_input(serving, &tokenizer, body, PATH).expect("the prompt renders");
    let boundary = input.session_boundary;
    assert!(
        boundary > 0 && boundary < input.ids.len(),
        "the fixture prompt must have a whole-page checkpoint below its end: \
         boundary {boundary}, prompt {}",
        input.ids.len()
    );
    serving
        .scripted
        .as_mut()
        .expect("the replay is scripted")
        .cache_boundary = boundary;
    (boundary, std::sync::Arc::unwrap_or_clone(input.ids))
}

/// Bound the loopback buffers so the handler cannot flush the scripted stream
/// into the kernel and finish normally while the reader thread waits to be
/// scheduled. With ~4 KiB each way, the write after the reader's close either
/// hits a full buffer or the closed peer; it cannot complete the run.
fn shrink_socket_buffers(server: &NetConn, client: &std::net::TcpStream) {
    use std::os::fd::AsRawFd;
    let set = |fd: std::os::fd::RawFd, option: libc::c_int| {
        let bytes: libc::c_int = 4096;
        // SAFETY: both fds are live sockets owned by the caller for this
        // call, and the option value points at a live `c_int` of the length
        // passed to setsockopt.
        let rc = unsafe {
            libc::setsockopt(
                fd,
                libc::SOL_SOCKET,
                option,
                &bytes as *const _ as *const libc::c_void,
                std::mem::size_of_val(&bytes) as libc::socklen_t,
            )
        };
        assert_eq!(rc, 0, "setsockopt: {}", std::io::Error::last_os_error());
    };
    set(server.stream.as_raw_fd(), libc::SO_SNDBUF);
    set(client.as_raw_fd(), libc::SO_RCVBUF);
}

/// Read the committed SSE stream line by line and half-close after the first
/// nonempty content delta, before any finish frame. A normal finish or an EOF
/// before content panics: the caller also asserts the offline completion
/// counter, so a silently completed request cannot pass as a cut.
fn close_after_first_content_delta(client: std::net::TcpStream) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        client
            .set_read_timeout(Some(Duration::from_secs(10)))
            .expect("read timeout");
        let mut reader = std::io::BufReader::new(client);
        for line in reader.by_ref().lines() {
            let line = line.expect("read the committed SSE stream");
            let Some(data) = line.strip_prefix("data: ") else {
                continue;
            };
            if data.trim() == "[DONE]" {
                panic!("normal finish before the cut");
            }
            let value: serde_json::Value =
                serde_json::from_str(data.trim()).expect("an SSE JSON frame");
            let choice = &value["choices"][0];
            assert!(
                choice["finish_reason"].is_null(),
                "normal finish before the cut: {line}"
            );
            if choice["delta"]["content"]
                .as_str()
                .is_some_and(|content| !content.is_empty())
            {
                reader
                    .get_ref()
                    .shutdown(std::net::Shutdown::Both)
                    .expect("half-close the SSE reader");
                return;
            }
        }
        panic!("the server closed before the first content delta");
    })
}

/// Run one streaming request through the production handler while a reader
/// closes the socket after the first content delta.
fn run_cut(serving: &mut Serving, body: &serde_json::Value) {
    let (mut conn, client) = pair();
    shrink_socket_buffers(&conn, &client);
    let reader = close_after_first_content_delta(client);
    serving
        .handle_request(
            &mut conn,
            "POST".to_string(),
            PATH.to_string(),
            serde_json::to_vec(body).expect("request bytes"),
            String::new(),
            None,
        )
        .expect("a client cut is not a handler error");
    reader
        .join()
        .expect("the reader saw the first content delta");
}

/// The buffered next turn's `(cached_tokens, prompt_tokens)` through the
/// production handler.
fn next_cached_tokens(serving: &mut Serving) -> (u64, u64) {
    let reply = run_handle_request(serving, PATH, extended_prompt());
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    let body = response_body(&reply);
    let cached = body["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap_or_else(|| panic!("no cached_tokens in {body}"));
    let prompt = body["usage"]["prompt_tokens"]
        .as_u64()
        .expect("prompt_tokens");
    assert!(
        cached < prompt,
        "a hit is a prefix of the next prompt: cached {cached}, prompt {prompt}"
    );
    (cached, prompt)
}

fn entry_record(serving: &Serving) -> Option<(usize, Vec<u32>)> {
    serving
        .cached
        .front()
        .map(|entry| (entry.key.span(), entry.key.prefix.tokens.to_vec()))
}

/// The regression: a cut after the first content token keeps the exact prompt
/// checkpoint a finished request stores, and the next turn's real admission
/// restores it. The generated reply is not the endpoint.
#[test]
fn keep_prefill_cut_keeps_the_finished_prompt_checkpoint() {
    let (_, char_ids) = replay_tokenizer();
    let cue = char_ids[&CUE];
    let body = cut_prompt();

    // Control: the same request finishes normally. Its prompt checkpoint and
    // the next turn's hit are the reference the cut must match exactly.
    let mut finished = cut_serving(vec![cue; 2]);
    let (boundary, ids) = script_boundary(&mut finished, &body);
    let finished_reply = run_handle_request(&mut finished, PATH, body.clone());
    assert!(
        finished_reply.starts_with("HTTP/1.1 200"),
        "{finished_reply}"
    );
    let expected = Some((boundary, ids[..boundary].to_vec()));
    let finished_record = entry_record(&finished);
    assert_eq!(
        finished_record, expected,
        "a normal finish stores the rendered prompt prefix"
    );
    let (finished_next, finished_prompt) = next_cached_tokens(&mut finished);

    // Cut: same request, reader leaves after the first nonempty content delta.
    // The decode is running, so the prompt prefill is done and its boundary
    // snapshot accepted; only the reply is incomplete.
    let mut cut = cut_serving(vec![cue; 512]);
    assert_eq!(script_boundary(&mut cut, &body).0, boundary);
    run_cut(&mut cut, &body);
    assert_eq!(
        cut.metrics.offline_completions, 1,
        "the request must be the client-gone cut, not a normal finish"
    );
    let cut_record = entry_record(&cut);
    cut.scripted.as_mut().expect("the replay").tokens = vec![cue; 2];
    let (cut_next, cut_prompt_tokens) = next_cached_tokens(&mut cut);

    println!(
        "[keep-prefill-cut] boundary={boundary} finish_span={} cut_span={:?} \
         finished_next={finished_next} cut_next={cut_next} \
         finished_prompt={finished_prompt} cut_prompt={cut_prompt_tokens}",
        expected.as_ref().map_or(0, |record| record.0),
        cut_record.as_ref().map(|record| record.0),
    );
    assert_eq!(
        cut_record, finished_record,
        "a cut must keep the same prompt checkpoint as a finish"
    );
    assert_eq!(cut_record, expected, "the checkpoint is the prompt prefix");
    assert_eq!(
        (finished_next, cut_next),
        (boundary as u64, boundary as u64),
        "the cut's next request restores the endpoint a finish restores"
    );
}

/// The negative: a cut that never had an accepted prompt checkpoint (an
/// unfinished prefill, or a refused snapshot) publishes nothing, and the next
/// request's real admission is a miss.
#[test]
fn keep_prefill_cut_without_a_checkpoint_leaves_no_reusable_prefix() {
    let (_, char_ids) = replay_tokenizer();
    let cue = char_ids[&CUE];
    let body = cut_prompt();
    let mut serving = cut_serving(vec![cue; 512]);
    assert_eq!(
        serving
            .scripted
            .as_ref()
            .expect("the replay")
            .cache_boundary,
        0
    );
    run_cut(&mut serving, &body);
    assert_eq!(serving.metrics.offline_completions, 1);
    assert!(
        serving.cached.is_empty(),
        "an unfinished prefill must not create a cache entry: {:?}",
        serving
            .cached
            .iter()
            .map(|entry| entry.key.span())
            .collect::<Vec<_>>()
    );
    assert!(
        serving.reserved_snapshots.is_empty(),
        "the cut still returns its snapshot reservation"
    );
    assert_eq!(
        serving.prefix_hook.open_tickets(),
        0,
        "the cut still closes its prefix ticket"
    );
    serving.scripted.as_mut().expect("the replay").tokens = vec![cue; 2];
    let (next, next_prompt) = next_cached_tokens(&mut serving);
    println!("[keep-prefill-cut] checkpointless_cut next_cached={next} next_prompt={next_prompt}");
    assert_eq!(next, 0, "a checkpointless cut must not be reusable");
}

/// The world abort seam is a release, not a publication: a lane a failed wave
/// abandons returns its ticket and row even when its prompt boundary was
/// staged, and a real admission lookup for that prompt is a miss.
#[test]
fn keep_prefill_cut_wave_abort_releases_and_publishes_nothing() {
    let mut serving = session_store_serving(PAGE);
    declare_restore_graph(&mut serving);
    let ids: Vec<u32> = (0..64).collect();
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.ids = ids.clone().into();
    lane.resume = crate::contract_stage::Resume {
        prefix_len: 0,
        prefix_slot: 0,
        snapshot_slot: 1,
        generation: 1,
        page_base: 0,
    };
    lane.cache_boundary = 16;
    lane.session_boundary = 16;
    lane.gone = true;
    lane.prefix_ticket = Some(serving.prefix_hook.grant_fresh());
    assert!(serving.reserved_snapshots.insert(1));

    release_lane_admissions(
        std::slice::from_mut(&mut lane),
        &mut serving.cached,
        &mut serving.reserved_snapshots,
        &mut serving.prefix_hook,
        &mut serving.metrics,
    );

    let metrics = serving.prefix_hook.metrics();
    assert!(
        serving.cached.is_empty(),
        "a failed wave must not publish the abandoned lane's checkpoint"
    );
    assert!(serving.reserved_snapshots.is_empty());
    assert_eq!(metrics.releases, 1, "the ticket closes as a release");
    assert_eq!((metrics.misses, metrics.stores), (0, 0));
    let lookup = admitted_lookup(
        serving.prefix_boot.as_ref().expect("the boot identity"),
        &serving.cached,
        &ids,
        test_render(),
        8,
        PAGE,
    );
    assert!(
        lookup.index.is_none(),
        "the next request's real admission is a miss: {:?}",
        lookup.reason
    );
}

/// The batch finalizer's cut path without the socket race: a lane whose
/// prefill completed (an accepted boundary, no ladder left) and whose client
/// left finalizes through `finish_lane` and publishes the prompt checkpoint;
/// the next request's real admission restores it.
#[test]
fn keep_prefill_cut_lane_finalizer_publishes_the_prompt_checkpoint() {
    let mut serving = cut_serving(Vec::new());
    let (tokenizer, _) = replay_tokenizer();
    let body = cut_prompt();
    let input = chat_input(&serving, &tokenizer, &body, PATH).expect("the prompt renders");
    let ids = input.ids;
    let boundary = input.session_boundary;
    assert!(
        boundary > 0 && boundary < ids.len(),
        "the fixture prompt must have a whole-page checkpoint below its end"
    );
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.ids = ids.clone();
    lane.resume = crate::contract_stage::Resume {
        prefix_len: 0,
        prefix_slot: 0,
        snapshot_slot: 1,
        generation: 1,
        page_base: 0,
    };
    lane.cache_boundary = boundary;
    lane.session_boundary = boundary;
    // The real lane owns its whole request window; the entry's `page_count`
    // must bound the stored span or admission refuses it as `identity`.
    lane.pages = (0..page_count_for(PAGE, ids.len(), 512) as i32).collect();
    lane.gone = true;
    lane.done = true;
    lane.streaming = false;
    lane.prefix_ticket = Some(serving.prefix_hook.grant_fresh());
    assert!(serving.reserved_snapshots.insert(1));

    let mut first_error = None;
    assert!(serving.finish_lane(lane, &mut first_error).is_none());
    assert!(first_error.is_none(), "a client cut is not an error");

    let record = entry_record(&serving);
    let prefix = serving.prefix_hook.metrics();
    println!(
        "[keep-prefill-cut] lane_finalizer span={:?} misses={} stores={} releases={}",
        record.as_ref().map(|record| record.0),
        prefix.misses,
        prefix.stores,
        prefix.releases
    );
    assert_eq!(
        record,
        Some((boundary, ids[..boundary].to_vec())),
        "the cut lane publishes the prompt checkpoint it prefilled"
    );
    assert_eq!((prefix.misses, prefix.stores), (1, 1));
    assert_eq!(prefix.releases, 0, "nothing is abandoned");
    assert!(serving.reserved_snapshots.is_empty());

    let (next, next_prompt) = next_cached_tokens(&mut serving);
    assert_eq!(
        next, boundary as u64,
        "the next request's real admission restores the cut's prompt endpoint \
         ({next_prompt} prompt tokens)"
    );
}
