//! The one publication choke point for a batch lane.
//!
//! A [`crate::serve::Live`] lane owns its client through [`LaneSink`]. The sink
//! keeps the connection and the bounded SSE writer private to this module, so
//! **no code outside this file can write a lane byte**: every delta, finish
//! tail, buffered body, completion choice, usage field and terminal error goes
//! through [`LaneSink::send`] (or [`LaneSink::reply`] / [`LaneSink::terminal`],
//! which build bytes and call it).
//!
//! The gate is the lane's own set of [`LaneFact`]s. A fact is a rank-local
//! decision the world's step plan has not applied yet (a refused restore/init
//! row, a refused snapshot checkpoint). While any fact is held the sink sends
//! **nothing at all** - not a success, not a delta, not a typed terminal error.
//! The plan that carries the fact is the only thing that releases the lane:
//! `apply_planned_refusals` clears a checkpoint fact, and a retirement clears
//! every fact before the finalizer answers the world refusal. This is what
//! makes "a lane with a pending rank-local fact is never answered" structural
//! rather than a rule each reply path has to remember.
//!
//! A refused restore/init is the same gate, one step earlier: the remaining
//! ladder rungs still stage and launch in lockstep with the peers (so the launch
//! sequence cannot split), but none of their bytes reach the client.

use std::io::Write;
use std::net::TcpStream;
use std::time::Duration;

use super::{Metrics, NetConn, StreamOut, WireProtocol};

/// A rank-local fact the world's step plan must apply before this lane may
/// send any byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum LaneFact {
    /// The lane's restore/init completion row was not this request's. The
    /// world retires the lane at the next step plan.
    RestoreRefused,
    /// A snapshot checkpoint this lane wrote was refused. The next step plan
    /// suppresses it on every rank; the answer itself survives.
    CheckpointRefused,
}

/// Every client-visible seam a lane reply can use.
///
/// This enum is the route registry: [`LaneReplyRoute::ALL`] is asserted against
/// a production driver for each route, and [`LaneSink::send`] handles every
/// variant. A new reply seam must add a variant here (and a registry driver),
/// or it has no way to reach a lane socket: the sink's fields are private.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum LaneReplyRoute {
    /// A streamed chat delta: content, reasoning, a native tool fragment or a
    /// logprob-bearing frame.
    ChatDelta,
    /// The final chat reply: a buffered JSON body or the streamed tail and
    /// `[DONE]`.
    ChatFinal,
    /// A streamed `/v1/completions` choice delta or its prompt echo.
    CompletionDelta,
    /// A buffered completion choice or one choice's finish chunk.
    CompletionChoice,
    /// A streamed `/v1/messages` or `/v1/responses` event frame (including the
    /// terminal pair of its named lifecycle).
    ProtocolDelta,
    /// A buffered `/v1/messages` or `/v1/responses` reply body.
    ProtocolFinal,
    /// A typed terminal error: an SSE error frame or a buffered error body.
    Terminal,
}

impl LaneReplyRoute {
    /// The registry. Every variant appears exactly once; the module test fails
    /// if one is missing or duplicated, and the serving test drives each
    /// production seam.
    #[cfg(test)]
    pub(crate) const ALL: [LaneReplyRoute; 7] = [
        LaneReplyRoute::ChatDelta,
        LaneReplyRoute::ChatFinal,
        LaneReplyRoute::CompletionDelta,
        LaneReplyRoute::CompletionChoice,
        LaneReplyRoute::ProtocolDelta,
        LaneReplyRoute::ProtocolFinal,
        LaneReplyRoute::Terminal,
    ];

    /// The registry slot. This match is exhaustive by construction: a new
    /// variant fails to compile here until its author deliberately gives it a
    /// slot, and `ALL` must then name it or the registry test fails.
    #[cfg(test)]
    const fn index(self) -> usize {
        match self {
            LaneReplyRoute::ChatDelta => 0,
            LaneReplyRoute::ChatFinal => 1,
            LaneReplyRoute::CompletionDelta => 2,
            LaneReplyRoute::CompletionChoice => 3,
            LaneReplyRoute::ProtocolDelta => 4,
            LaneReplyRoute::ProtocolFinal => 5,
            LaneReplyRoute::Terminal => 6,
        }
    }

    #[cfg(test)]
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            LaneReplyRoute::ChatDelta => "chat_delta",
            LaneReplyRoute::ChatFinal => "chat_final",
            LaneReplyRoute::CompletionDelta => "completion_delta",
            LaneReplyRoute::CompletionChoice => "completion_choice",
            LaneReplyRoute::ProtocolDelta => "protocol_delta",
            LaneReplyRoute::ProtocolFinal => "protocol_final",
            LaneReplyRoute::Terminal => "terminal",
        }
    }
}

/// The facts one lane holds. Empty means the lane may publish.
///
/// This is also the lane's drop tripwire: a held lane may only be disposed of
/// after its world step plan applies (or after the wave abort, which is the
/// terminal authority when no plan can come). Dropping it any earlier loses
/// the rank's fact, so a debug build panics and a release build logs and
/// counts it (`DROPPED_HELD_LANES`) instead of silently closing the client.
struct LaneHolds {
    restore: bool,
    checkpoint: bool,
    /// The physical request slot, for the tripwire's report. `-1` before the
    /// sink is attached to a lane.
    slot: i64,
}

impl Default for LaneHolds {
    fn default() -> Self {
        Self {
            restore: false,
            checkpoint: false,
            slot: -1,
        }
    }
}

impl LaneHolds {
    fn any(&self) -> bool {
        self.restore || self.checkpoint
    }

    fn pending(&self) -> &'static str {
        match (self.restore, self.checkpoint) {
            (true, true) => "restore refused, checkpoint refused",
            (true, false) => "restore refused",
            (false, true) => "checkpoint refused",
            (false, false) => "none",
        }
    }
}

/// Lanes dropped with a pending world fact. The release build's tripwire
/// reports this in its log line; a test can read the count to prove the
/// tripwire did not fire silently.
#[cfg(not(any(test, debug_assertions)))]
static DROPPED_HELD_LANES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl Drop for LaneHolds {
    fn drop(&mut self) {
        if !self.any() {
            return;
        }
        #[cfg(any(test, debug_assertions))]
        {
            // A test that is already failing must report its own panic, not
            // abort the whole binary with a second one from this destructor.
            if std::thread::panicking() {
                crate::serve_log::err(format_args!(
                    "[  error  ] lane {} was dropped while holding a pending world fact ({}) \
                     during unwind",
                    self.slot,
                    self.pending()
                ));
                return;
            }
            panic!(
                "lane {} was dropped while holding a pending world fact ({}): a held lane must \
                 be adopted until its step plan applies the fact (or the wave abort spends it)",
                self.slot,
                self.pending()
            );
        }
        #[cfg(not(any(test, debug_assertions)))]
        {
            let total = DROPPED_HELD_LANES
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                .saturating_add(1);
            crate::serve_log::err(format_args!(
                "[  error  ] lane {} was dropped while holding a pending world fact ({}); \
                 no step plan applied it, so this rank's fact never reached the world \
                 (ember_dropped_held_lanes_total={total})",
                self.slot,
                self.pending()
            ));
        }
    }
}

/// One lane's client, and the only door its bytes can leave through.
pub(crate) struct LaneSink {
    conn: NetConn,
    /// The bounded SSE writer task once the header is committed. `None` on a
    /// buffered lane and before `start_batch_streams` attaches it.
    out: Option<StreamOut>,
    holds: LaneHolds,
}

impl LaneSink {
    pub(crate) fn new(conn: NetConn) -> Self {
        Self {
            conn,
            out: None,
            holds: LaneHolds::default(),
        }
    }

    /// Name the lane in the fact-drop tripwire's report.
    pub(crate) fn at_slot(mut self, slot: i64) -> Self {
        self.holds.slot = slot;
        self
    }

    /// Rename the lane after the wave assigns its physical slot.
    pub(crate) fn set_slot(&mut self, slot: i64) {
        self.holds.slot = slot;
    }

    /// Record a fact. Returns whether this call newly held the lane (the
    /// caller counts and logs only the first observation).
    pub(crate) fn hold(&mut self, fact: LaneFact) -> bool {
        let held = match fact {
            LaneFact::RestoreRefused => &mut self.holds.restore,
            LaneFact::CheckpointRefused => &mut self.holds.checkpoint,
        };
        let newly = !*held;
        *held = true;
        newly
    }

    /// The plan applied this fact. Returns whether it was held.
    pub(crate) fn release(&mut self, fact: LaneFact) -> bool {
        let held = match fact {
            LaneFact::RestoreRefused => &mut self.holds.restore,
            LaneFact::CheckpointRefused => &mut self.holds.checkpoint,
        };
        std::mem::replace(held, false)
    }

    /// The plan, the wave abort or the group release is the authority for this
    /// lane: every pending fact is spent.
    ///
    /// Clear the flags in place: assigning a fresh [`LaneHolds`] would drop
    /// the held one and trip its own guard.
    pub(crate) fn release_all(&mut self) {
        self.holds.restore = false;
        self.holds.checkpoint = false;
    }

    pub(crate) fn holds(&self, fact: LaneFact) -> bool {
        match fact {
            LaneFact::RestoreRefused => self.holds.restore,
            LaneFact::CheckpointRefused => self.holds.checkpoint,
        }
    }

    /// Whether the lane must not send a byte until its next plan.
    pub(crate) fn is_held(&self) -> bool {
        self.holds.any()
    }

    /// Commit the SSE 200 through the gate.
    ///
    /// In production the header is committed at admission, before any prefill
    /// can read a refused row, so a hold cannot retroactively uncommit it. The
    /// gate still refuses a *later* header: a held lane that has not started
    /// must not put a 200 on the wire either. It retries once the plan releases
    /// the lane, because `started` stays false on the suppressed call.
    pub(crate) fn begin_sse(&mut self) -> anyhow::Result<()> {
        if self.is_held() {
            return Ok(());
        }
        self.conn.begin_sse()
    }

    pub(crate) fn started(&self) -> bool {
        self.conn.started
    }

    pub(crate) fn is_sse(&self) -> bool {
        self.conn.sse
    }

    /// Whether a bounded writer is already attached.
    pub(crate) fn has_writer(&self) -> bool {
        self.out.is_some()
    }

    /// The buffered admission bytes, for a test that proves a delta was held
    /// behind the deferred SSE header.
    #[cfg(test)]
    pub(crate) fn deferred_bytes(&self) -> Option<&[u8]> {
        self.conn.deferred.as_deref()
    }

    /// Install the bounded writer the test harness built (a capacity-1 or
    /// gated queue) in place of the production socket clone.
    #[cfg(test)]
    pub(crate) fn set_writer(&mut self, out: StreamOut) {
        self.out = Some(out);
    }

    /// The attached writer, for the writer-pacing regressions.
    #[cfg(test)]
    pub(crate) fn writer(&mut self) -> Option<&mut StreamOut> {
        self.out.as_mut()
    }

    /// Whether this lane's response bytes are buffered until the world's
    /// admission decision.
    pub(crate) fn deferred(&self) -> bool {
        self.conn.deferred.is_some()
    }

    /// Attach the bounded writer over a socket clone. A failed clone is the
    /// client leaving, never a wave failure.
    pub(crate) fn start_writer(&mut self, keepalive: Duration) -> bool {
        if self.out.is_some() {
            return true;
        }
        match self.conn.stream.try_clone() {
            Ok(socket) => {
                self.out = Some(StreamOut::spawn(socket, keepalive));
                true
            }
            Err(e) => {
                crate::serve_log::err(format_args!("[  warn  ] stream writer clone failed: {e}"));
                false
            }
        }
    }

    /// Send everything buffered by a continuous admission hold.
    pub(crate) fn release_deferred(&mut self) {
        self.conn.release_deferred();
    }

    /// Give the socket back for a re-queued admission. The writer is taken out
    /// before the connection, so its clone cannot outlive the retry.
    pub(crate) fn into_stream(mut self) -> TcpStream {
        drop(self.out.take());
        self.conn.into_stream()
    }

    pub(crate) fn peer_closed(&self) -> bool {
        super::peer_closed(&self.conn.stream)
    }

    /// **The publication choke point.**
    ///
    /// Every lane byte is written here. While any [`LaneFact`] is held the
    /// frame is dropped and `Ok()` is returned: the caller's publication was
    /// not an error, it is simply not this lane's to make yet. The plan that
    /// carries the fact releases it.
    pub(crate) fn send(&mut self, route: LaneReplyRoute, frame: &[u8]) -> std::io::Result<()> {
        let _ = route;
        self.write_gated(frame)
    }

    /// An empty frame buffer for this lane's next publication. A committed
    /// lane's writer returns the previous frame after writing it, so the hot
    /// publisher builds into that allocation instead of a fresh one.
    pub(crate) fn frame(&mut self) -> Vec<u8> {
        match self.out.as_mut() {
            Some(out) => out.frame(),
            None => Vec::new(),
        }
    }

    /// Return a buffer this lane got from [`Self::frame`] without publishing
    /// it (the frame turned out empty, or the lane is held).
    pub(crate) fn recycle_frame(&mut self, frame: Vec<u8>) {
        if let Some(out) = self.out.as_mut() {
            out.recycle_frame(frame);
        }
    }

    /// [`Self::send`] for a caller that owns its frame bytes. The writer takes
    /// the allocation by move: no `to_vec` and no second copy. A held lane
    /// returns the buffer to the pool and publishes nothing.
    pub(crate) fn send_frame(
        &mut self,
        route: LaneReplyRoute,
        frame: Vec<u8>,
    ) -> std::io::Result<()> {
        let _ = route;
        if self.is_held() {
            if let Some(out) = self.out.as_mut() {
                out.recycle_frame(frame);
            }
            return Ok(());
        }
        match self.out.as_mut() {
            Some(out) => out.send_frame(frame),
            None => {
                let result = self.conn.write_all(&frame).and_then(|()| self.conn.flush());
                drop(frame);
                result
            }
        }
    }

    fn write_gated(&mut self, frame: &[u8]) -> std::io::Result<()> {
        if self.is_held() {
            return Ok(());
        }
        let started = super::host_trace::armed().then(std::time::Instant::now);
        let written = match self.out.as_mut() {
            Some(out) => out.write_all(frame),
            None => {
                self.conn.write_all(frame)?;
                self.conn.flush()
            }
        };
        if let Some(started) = started {
            super::host_trace::note_sink(started.elapsed().as_micros() as u64);
        }
        written
    }

    /// Write one complete buffered response through the gate.
    pub(crate) fn reply(&mut self, route: LaneReplyRoute, status: &str, body: &str) {
        if self.is_held() {
            return;
        }
        let cors = self.conn.cors_block();
        let bytes = super::http_response_bytes(
            status,
            body,
            self.conn.keep_alive,
            self.conn.head,
            self.conn.request_id.as_deref(),
            None,
            &cors,
        );
        self.conn.mark_started();
        if let Err(e) = self.send(route, &bytes) {
            crate::serve_log::err(format_args!(
                "[  warn  ] client left before the response: {e}"
            ));
        }
    }

    /// Answer a lane failure through the gate.
    ///
    /// A started SSE stream gets one typed terminal publication in `protocol`'s
    /// named shape (the exactly-once guard lives on the connection). `frame` is
    /// the lane's own rendered terminal bytes when the caller still holds the
    /// protocol state: a Messages lifecycle that must open before its error
    /// event, a Responses ordinal that must continue. `None` renders the
    /// stateless frame. An unstarted lane gets the public error body and status
    /// for the same protocol. A held lane is not counted and not answered: the
    /// plan owns its terminal bytes, not this rank.
    ///
    /// `usage` is the final usage chunk a committed chat stream publishes
    /// immediately before its typed terminal frame (a lane answered with an
    /// error still reports what the client paid for). It is written inside the
    /// same exactly-once branch as the terminal, so no byte can follow a
    /// terminal and no second usage chunk can be published.
    pub(crate) fn terminal(
        &mut self,
        protocol: WireProtocol,
        streams: bool,
        usage: Option<&str>,
        frame: Option<&str>,
        err: &anyhow::Error,
        context_dead: &mut bool,
        metrics: &mut Metrics,
    ) -> bool {
        if self.is_held() {
            return false;
        }
        super::note_cuda_error(context_dead, err);
        let dead = *context_dead;
        let mut wrote = false;
        if streams && self.conn.started && self.conn.sse && !self.conn.stream_failure_sent {
            self.conn.stream_failure_sent = true;
            if let Some(usage) = usage {
                wrote |= self
                    .send(LaneReplyRoute::Terminal, usage.as_bytes())
                    .is_ok();
            }
            match frame {
                Some(frame) => {
                    wrote |= self
                        .send(LaneReplyRoute::Terminal, frame.as_bytes())
                        .is_ok();
                }
                None => {
                    if let Some(frame) = super::lane_terminal_frame(protocol, err, dead) {
                        wrote |= self
                            .send(LaneReplyRoute::Terminal, frame.as_bytes())
                            .is_ok();
                    }
                }
            }
        }
        super::record_error(&mut self.conn, metrics);
        if !self.conn.started {
            let (status, body) = super::error_response_for(protocol, err, dead);
            let retry_after = if dead {
                None
            } else {
                super::retry_after_for(err)
            };
            let cors = self.conn.cors_block();
            let bytes = super::http_response_bytes(
                status,
                &body,
                self.conn.keep_alive,
                self.conn.head,
                self.conn.request_id.as_deref(),
                retry_after,
                &cors,
            );
            wrote |= self.send(LaneReplyRoute::Terminal, &bytes).is_ok();
            self.conn.mark_started();
        }
        wrote
    }
}

#[cfg(test)]
mod tests {
    use super::super::NetConn;
    use super::{LaneFact, LaneReplyRoute, LaneSink};
    use std::io::Read;
    use std::net::{TcpListener, TcpStream};
    use std::time::Duration;

    fn pair() -> (NetConn, TcpStream) {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind");
        let addr = listener.local_addr().expect("addr");
        let client = TcpStream::connect(addr).expect("connect");
        let (server, _) = listener.accept().expect("accept");
        client
            .set_read_timeout(Some(Duration::from_millis(50)))
            .expect("read timeout");
        (NetConn::new(server), client)
    }

    fn read_or_empty(client: &mut TcpStream) -> Vec<u8> {
        let mut bytes = Vec::new();
        let mut chunk = [0u8; 4096];
        loop {
            match client.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => bytes.extend_from_slice(&chunk[..n]),
                Err(error)
                    if matches!(
                        error.kind(),
                        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                    ) =>
                {
                    break;
                }
                Err(error) => panic!("read: {error}"),
            }
        }
        bytes
    }

    /// Every registered route is a gated seam: a released lane sends it, a
    /// held lane sends nothing. A new route variant must be added to `ALL` and
    /// this test drives it.
    #[test]
    fn every_registered_route_is_gated_by_the_choke_point() {
        for route in LaneReplyRoute::ALL {
            let (conn, mut client) = pair();
            let mut sink = LaneSink::new(conn);
            sink.send(route, b"published")
                .expect("released lane writes");
            assert_eq!(
                read_or_empty(&mut client),
                b"published",
                "{}: a released lane publishes",
                route.as_str()
            );

            let (conn, mut client) = pair();
            let mut sink = LaneSink::new(conn);
            assert!(sink.hold(LaneFact::RestoreRefused), "first hold counts");
            sink.send(route, b"refused")
                .expect("a held lane is not an error");
            assert_eq!(
                read_or_empty(&mut client),
                b"",
                "{}: a held lane publishes nothing",
                route.as_str()
            );
            sink.release(LaneFact::RestoreRefused);
            sink.send(route, b"after-plan")
                .expect("the plan released it");
            assert_eq!(
                read_or_empty(&mut client),
                b"after-plan",
                "{}: the plan releases the lane",
                route.as_str()
            );
        }
    }

    /// The registry has one entry per route: a variant cannot be forgotten
    /// without failing this test.
    #[test]
    fn the_route_registry_names_every_variant_once() {
        let mut seen = [false; LaneReplyRoute::ALL.len()];
        for route in LaneReplyRoute::ALL {
            let index = route.index();
            assert!(
                index < seen.len(),
                "{} has no registry slot",
                route.as_str()
            );
            assert!(!seen[index], "{} is registered twice", route.as_str());
            seen[index] = true;
        }
        assert!(
            seen.iter().all(|seen| *seen),
            "a registry slot is missing a route"
        );
    }

    /// A held lane must not commit a 200 either: the sink suppresses the
    /// header and leaves the connection unstarted, so the release can commit it
    /// once.
    #[test]
    fn a_held_lane_commits_no_header_until_the_plan() {
        let (conn, mut client) = pair();
        let mut sink = LaneSink::new(conn);
        sink.hold(LaneFact::RestoreRefused);
        sink.begin_sse().expect("a held header is not an error");
        assert!(!sink.started(), "the 200 was not committed");
        let mut early = [0u8; 64];
        assert!(
            client.read(&mut early).is_err(),
            "a held lane put its header on the wire"
        );
        sink.release(LaneFact::RestoreRefused);
        sink.begin_sse().expect("the release commits the header");
        assert!(sink.started());
        let mut header = [0u8; 64];
        let read = client.read(&mut header).expect("the header is on the wire");
        assert!(
            String::from_utf8_lossy(&header[..read]).starts_with("HTTP/1.1 200 OK"),
            "{:?}",
            String::from_utf8_lossy(&header[..read])
        );
    }

    /// A buffered reply and a terminal body are gated exactly like a delta; the
    /// error counter is not advanced for a held lane.
    #[test]
    fn buffered_replies_and_terminal_errors_wait_for_the_plan() {
        let (conn, mut client) = pair();
        let mut sink = LaneSink::new(conn);
        let mut metrics = super::super::Metrics::default();
        let mut dead = false;
        sink.hold(LaneFact::CheckpointRefused);
        sink.reply(LaneReplyRoute::ChatFinal, "200 OK", "{\"ok\":true}");
        assert!(!sink.terminal(
            super::super::WireProtocol::Chat,
            true,
            None,
            None,
            &anyhow::anyhow!("refused"),
            &mut dead,
            &mut metrics,
        ));
        assert_eq!(read_or_empty(&mut client), b"");
        assert_eq!(metrics.errors, 0, "a held lane is not counted as failed");

        sink.release(LaneFact::CheckpointRefused);
        sink.reply(LaneReplyRoute::ChatFinal, "200 OK", "{\"ok\":true}");
        let bytes = read_or_empty(&mut client);
        assert!(String::from_utf8_lossy(&bytes).contains("{\"ok\":true}"));
        assert!(String::from_utf8_lossy(&bytes).starts_with("HTTP/1.1 200 OK"));
    }

    /// The fact-holding state is a tripwire: a lane that still holds a fact
    /// cannot be dropped. This is the class guard the mid-wave seam needed:
    /// every error path must adopt (or, at a wave abort, explicitly spend)
    /// such a lane before it can leave scope.
    #[test]
    #[should_panic(expected = "dropped while holding a pending world fact (restore refused)")]
    fn a_held_lane_cannot_be_dropped_before_its_plan() {
        let (conn, _client) = pair();
        let mut sink = LaneSink::new(conn).at_slot(7);
        sink.hold(LaneFact::RestoreRefused);
        drop(sink);
    }

    /// The plan's release (and the abort authority's `release_all`) is what
    /// makes the drop silent, so the guard cannot fire on the paths that did
    /// apply the fact.
    #[test]
    fn a_released_lane_drops_without_the_tripwire() {
        let (conn, _client) = pair();
        let mut sink = LaneSink::new(conn).at_slot(3);
        sink.hold(LaneFact::RestoreRefused);
        sink.release_all();
        drop(sink);

        let (conn, _client) = pair();
        let mut sink = LaneSink::new(conn).at_slot(4);
        sink.hold(LaneFact::CheckpointRefused);
        assert!(sink.release(LaneFact::CheckpointRefused));
        drop(sink);
    }
}
