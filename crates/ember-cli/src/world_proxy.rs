//! The world front: one HTTP endpoint over N rank servers.
//!
//! `ember serve --gpus 0,1,2,3` runs one rank server per device in this
//! process, each on an internal loopback port. This module is the only client
//! that talks to them. It collects requests up to the selected wave width
//! (one for `--decode-wave serial`, never more than `--max-batch` for any
//! policy), sends the wave to every rank, and publishes rank 0's body only
//! when:
//!
//! * every rank answered with the same status and an equivalent body, or with
//!   a body that has no decoded form (which is not a content difference), and
//! * for a generation wave where every lane answered 200, every rank's live
//!   completion-record table has the same digest.
//!
//! `GET /health` is the one published body the front merges rather than copies:
//! each rank reports its own catalogue-seed progress, and the rank fronts
//! answer the probe at different seed instants, so the four `graphs_*` fields
//! are normalised for the comparison and the published answer is the world
//! merge (`seeded` = min, `lazy` = max, `ready` = every rank ready). See
//! [`health`].
//!
//! A rank that cannot answer, a decodable body difference, a status or
//! content-type difference, or a different record aborts the process world
//! (`RankWorld::abort`) and every request that has produced no output gets the
//! retryable `503` + `Retry-After: 1` `rank_world_aborted` /
//! `rank_world_disagrees` with no model text. A metadata-only disagreement with
//! the world still up keeps its `502 rank_world_disagrees`.
//! A body that has no decoded form on either side proves no content
//! difference: that lane gets one typed `502 rank_world_unverified`, or, when
//! its SSE header already went out and its own completion-record witness ran
//! and agreed, its held commit block; the world stays up. A started lane whose
//! witness did not run, or cannot exist (a continuous join cohort), gets
//! exactly one typed terminal `rank_world_unverified` frame instead: an
//! unproven response is never reported as success.
//! On an abort, a lane whose SSE header already went out cannot take a second
//! status line, so it gets exactly one terminal error frame instead (the chat
//! `data: {"error":…}` body or the Anthropic named `error` event), and never
//! its commit block. A request-level failure (the same non-200 status and body
//! from every rank) is answered on its own lane and does not abort the world;
//! its siblings publish.
//! One wave is in flight at a time: the launch gate is world-wide, and holding
//! the wave set is what keeps every rank on the same lane order.
//!
//! A lane whose chat-completion or Anthropic Messages request asked for
//! `stream: true` is relayed instead of buffered: rank 0's SSE frames go to
//! the client as they arrive, and the lane's commit block - the chat
//! `data: [DONE]` sentinel or the Messages `event: message_stop` - is the only
//! bytes withheld until every rank's copy of that lane agrees on the frames
//! and (for a continuous `Initial` lane) on the lane's own completion record.
//! Each lane publishes and closes on its own relay; a slower sibling never
//! holds another lane's commit. A named frame compares its `event:` line as
//! well as its `data:`
//! payload, so the Anthropic lifecycle is verified like a chat chunk. The
//! Responses stream and the NDJSON Ollama routes are still buffered whole
//! before they reach the ranks. A lane whose client stops reading keeps every
//! rank socket drained to EOF so the ranks are never back-pressured by one slow
//! client.
//!
//! Continuous admission relays the same lanes. A join lane's header appears
//! only when the rank admits it, and its commit block waits for every rank's
//! copy of that lane to agree, exactly as in wave mode. A lane the boundary
//! canceled (its client left while queued) is absence, not a rank failure.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::admission::SettleMode;
use crate::rank_group::RankWorld;

use self::admission::*;
use self::relay::*;
use self::verdict::*;
use self::wave::*;
use self::wire::*;

#[cfg(target_os = "linux")]
mod accept_mux;
#[rustfmt::skip]
mod admission;
mod client_capture;
#[cfg(test)]
mod cohort_gate;
#[cfg(test)]
pub(crate) use cohort_gate::{hold_initial_cohort, initial_cohort};
mod dp_ep;
mod dp_ep_queue;
mod health;
pub(crate) mod json_scan;
pub(crate) mod keep_alive;
mod metrics;
#[rustfmt::skip]
mod relay;
mod relay_mux;
#[cfg(test)]
mod tests;
#[rustfmt::skip]
mod verdict;
#[rustfmt::skip]
mod wave;
#[rustfmt::skip]
mod wire;
#[cfg(test)]
pub(crate) use admission::run_listener;
pub(crate) use admission::{run, GatherPolicy};
#[cfg(test)]
pub(crate) use verdict::{bodies_agree, sse_responses_agree};

/// The maximum header block the front accepts. Same bound as the rank server.
const MAX_HEADER: usize = 64 * 1024;
/// The maximum request body the front accepts. The rank ports already enforce
/// `serve::MAX_REQUEST_BODY_BYTES`; the public front must not buffer a larger
/// body in this process and then forward it, which would make the world front
/// the only unbounded reader in the chain.
const MAX_BODY: usize = 32 << 20;
/// Readiness deadline for the N rank servers. Each authenticates the package
/// (a streaming pass over every rank's stored bytes), maps ~80 GiB, and loads
/// ~75 GiB before it binds. On the DSV41 package that boot measured ~70 min,
/// so the old 60-minute deadline expired after every rank was healthy and the
/// front never bound. Four hours leaves room for a cold page cache.
const READY_TIMEOUT: Duration = Duration::from_secs(4 * 3600);
/// One forwarded request's response deadline (generation waves).
const REQUEST_TIMEOUT: Duration = Duration::from_secs(3600);
/// One forwarded non-generation (control/metadata) request's response
/// deadline. Non-generation routes never run GPU decode; bounding them to
/// 30 s (matching `LANE_WRITE_TIMEOUT` and `DEFAULT_LAUNCH_GATE_TIMEOUT_MS`)
/// ensures a stalled rank or bad request cannot wedge a proxy worker for
/// `REQUEST_TIMEOUT` (3,600 s).
const CONTROL_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
/// A rank lane socket's connect bound. Loopback connects are immediate; a
/// stale port must fail typed instead of parking the world front.
const LANE_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
/// A lane body's write-progress bound. A rank whose front has stopped reading
/// must not park the world front forever in `write_all`: the rank's own
/// no-byte bound aborts the world, and this timeout guarantees the front's
/// per-rank thread returns even if that abort cannot reach it. It matches the
/// rank-side 30 s no-progress bound.
const LANE_WRITE_TIMEOUT: Duration = Duration::from_secs(30);
/// How long the continuous front waits for an already-released companion. The
/// continuous gather is a batching window, not a decode-time hold, so it keeps
/// the old 2 ms bound. The wave front's adaptive gather follows the arrivals
/// instead ([`WAVE_QUIET_GAP`], [`WAVE_GATHER_CAP`]).
const IDLE_GATHER: Duration = Duration::from_millis(2);

/// The continuous join gather. The shipped value stays two milliseconds. The
/// dedicated F1 CPU rehearsal front has to collect a 32-lane cohort whose
/// client processes connect on one host, so it can opt into a longer window
/// with its own test-only switch; no production boot reads it.
fn idle_gather() -> Duration {
    #[cfg(test)]
    if std::env::var_os("SIM4_REHEARSE_F1").is_some() {
        return Duration::from_secs(5);
    }
    IDLE_GATHER
}
/// The wave front's adaptive quiet gap: after an arrival the front keeps
/// collecting while the next head arrives sooner than this.
///
/// A closed-loop benchmark client re-posts one client every 125-300 us
/// (`docs/379` §3), so 700 us is 2.3x the widest measured inter-post gap:
/// client jitter below that does not split a cohort. The cost is the front's
/// only added first-token wait: a lone request pays exactly one quiet gap,
/// which is 1.3 ms less than the 2 ms idle gather it replaces. A post that
/// arrives between one and two quiet gaps after the last one now starts the
/// next cohort instead of joining this one.
pub(crate) const WAVE_QUIET_GAP: Duration = Duration::from_micros(700);
/// The wave front's adaptive cap, measured from the first arrival of the
/// cohort: no gather stays open longer than this, however steady the posts.
///
/// 32 posts 280 us apart span 8.68 ms and the quiet gap closes the cohort at
/// 9.38 ms, so 12 ms covers the measured burst with a 28 % margin. The cost
/// is the worst case for a slow trickle: a front that never goes quiet for
/// one quiet gap keeps a request waiting up to 12 ms before its first decode.
pub(crate) const WAVE_GATHER_CAP: Duration = Duration::from_millis(12);
/// How often an idle collector, accept loop or accept worker re-checks the
/// SIGINT flag and the world abort. Each is otherwise blocked on a call that a
/// flag cannot wake (an mpsc receive, a `poll(2)` on the listener and a socket
/// read); the bound is far inside the 10 s watchdog. An arrival wakes the
/// accept loop's `poll` at once, so this is not a first-token wait.
const SHUTDOWN_POLL: Duration = Duration::from_millis(20);
/// The accept loop's pause after a failed `accept` (EMFILE, ENOBUFS): the
/// connection stays in the backlog, so the listener stays readable and an
/// immediate retry would spin. The rank front backs off the same 10 ms.
const ACCEPT_ERROR_BACKOFF: Duration = Duration::from_millis(10);
/// Busy check interval while a wave is dispatching. That wait overlaps the
/// in-flight decode, so a coarse tick is free.
const BUSY_POLL: Duration = Duration::from_millis(1);
/// A streamed client write that makes no progress for this long is a client
/// that stopped reading. The world front mirrors `serve`'s own bound (that
/// constant is private to the `serve` module) and treats the timeout as a
/// client-gone cancellation: stop publishing, but keep draining the ranks.
const STREAM_WRITE_TIMEOUT: Duration = Duration::from_secs(5);
/// The terminal SSE block both completion streams and the world front use.
const SSE_DONE: &[u8] = b"data: [DONE]\n\n";

mod lane_verdict;

use lane_verdict::{apply_lane_verdict, decide_continuous_lane, LaneDecision, LaneVerdict};

/// A test-only client sink. `cancel` models a client that disconnected while
/// its lane was buffered: the lane still belongs to the wave and every rank
/// must receive it, but the front's publish write fails and is ignored.
#[cfg(test)]
#[derive(Clone, Default)]
struct TestSink {
    bytes: Arc<std::sync::Mutex<Vec<u8>>>,
    cancelled: Arc<std::sync::atomic::AtomicBool>,
}

#[cfg(test)]
impl TestSink {
    fn cancel(&self) {
        self.cancelled
            .store(true, std::sync::atomic::Ordering::SeqCst);
    }

    fn bytes(&self) -> Vec<u8> {
        self.bytes.lock().expect("test sink bytes").clone()
    }
}

#[cfg(test)]
impl Write for TestSink {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if self.cancelled.load(std::sync::atomic::Ordering::SeqCst) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "client cancelled while buffered",
            ));
        }
        self.bytes
            .lock()
            .expect("test sink bytes")
            .extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Test-only count of accepted connections, used by the four-rank SIGINT test
/// to know that its incomplete connections reached a worker before the signal.
#[cfg(test)]
pub(crate) static ACCEPTED_CONNECTIONS: AtomicUsize = AtomicUsize::new(0);
