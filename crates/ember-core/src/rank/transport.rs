//! Loopback-first rank rendezvous with a versioned hello handshake.
//!
//! This is the boot-time transport slice: each rank decides whether it has a
//! validated peer set **before** any tensor can move. It is deliberately
//! narrower than `crate::rank_transport` (the coordinator protocol model):
//!
//! * each rank binds a listener (loopback by default, ephemeral port by default);
//! * a [`RankTable`] gives every rank's rendezvous address;
//! * lower-numbered ranks connect to higher-numbered ranks, so each pair has one
//!   connection and there is no connect/connect race;
//! * the only frames this module sends on a connection before the rendezvous
//!   succeeds are a versioned hello and a decision (anything else is a typed
//!   refusal):
//!
//! ```text
//! rank A                              rank B
//! HELLO {world_size, rank,            HELLO {world_size, rank,
//!        protocol_version, model_id}        protocol_version, model_id}
//! ACCEPT / REFUSE                     ACCEPT / REFUSE
//! ```
//!
//! A protocol-version mismatch, world-size mismatch, model-id mismatch,
//! duplicate rank, unexpected rank or malformed frame is a typed
//! [`RendezvousError`] for the rank that observes it, and that rank produces no
//! [`RankLinks`]; the failure does not revoke a certificate another rank already
//! holds. There is no tensor, pointer, CUDA address or package-payload type in
//! this module at all: a successful handshake is the only constructor of the
//! peer table, and a future executor owns the data path after it.
//!
//! Every connection operation is bounded by the rendezvous timeout: the listener
//! is polled with a deadline, higher ranks use `connect_timeout`, and each
//! read/write re-checks the remaining budget. A peer that never appears is
//! [`RendezvousError::MissingPeer`]; a connected peer that stalls is
//! [`RendezvousError::HandshakeTimeout`]. The handshake clears its socket
//! timeouts before handing streams to [`PeerLink`].
//!
//! Refusal is pairwise: in a world larger than two, a rank that is not part of
//! the failing exchange may observe `HandshakeClosed` or `MissingPeer` rather
//! than the original mismatch; ranks still waiting on a dropped connection fail
//! closed. A rank whose own exchanges already completed is **not** revoked: it
//! can hold [`RankLinks`] while another pair fails. The value is only this
//! rank's certificate for its peer set, not a global commit or a failure
//! barrier. Every rank must publish the same [`RankTable`] for those
//! certificates to describe the same world; this module does not verify that
//! precondition. The hello is unauthenticated: the acceptor checks the
//! self-declared rank, never the TCP source against the table, so a local
//! process can claim a rank and [`RankLinks`] is not an identity proof.

use crate::rank::RankId;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::time::{Duration, Instant};

/// Version carried by the hello handshake. A peer with a different value is
/// refused before the link is published.
pub const PROTOCOL_VERSION: u32 = 1;

/// Default bound for the whole rendezvous: accept, connect and handshake.
pub const DEFAULT_RENDEZVOUS_TIMEOUT: Duration = Duration::from_secs(30);

/// Maximum JSON body of one handshake frame. A HELLO carries a model id bounded
/// by [`MAX_MODEL_ID_BYTES`], so this is generous but still bounds allocation.
pub const MAX_HELLO_BYTES: usize = 16 * 1024;

/// Maximum model-id length accepted by [`RendezvousConfig`].
pub const MAX_MODEL_ID_BYTES: usize = 1024;

/// Accept polls the non-blocking listener at this interval while waiting for a
/// lower-ranked peer. It only bounds wake-up latency, not the deadline.
const ACCEPT_POLL: Duration = Duration::from_millis(1);

/// One `(rank, address)` entry in a rendezvous table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RankEndpoint {
    pub rank: RankId,
    pub addr: SocketAddr,
}

impl RankEndpoint {
    pub fn new(rank: RankId, addr: SocketAddr) -> Self {
        Self { rank, addr }
    }
}

/// The addresses the caller must publish for every rank before connecting.
///
/// The table is the actual set of endpoints for this rendezvous. It must name
/// ranks `0..N` exactly once and may not reuse an address. The declared
/// `world_size` in a [`RendezvousConfig`] is checked against each peer in the
/// hello; a table whose size disagrees with a successful hello world is refused
/// as [`RendezvousError::RankTableSizeMismatch`] before links are returned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RankTable {
    entries: BTreeMap<RankId, SocketAddr>,
}

impl RankTable {
    /// Validate a rank table: unique ranks, unique addresses, and exactly the
    /// ranks `0..entries.len()`.
    pub fn new(entries: impl IntoIterator<Item = RankEndpoint>) -> Result<Self, RendezvousError> {
        let entries: Vec<RankEndpoint> = entries.into_iter().collect();
        if entries.is_empty() {
            return Err(RendezvousError::EmptyRankTable);
        }

        let mut by_rank = BTreeMap::new();
        for entry in entries {
            if by_rank.contains_key(&entry.rank) {
                return Err(RendezvousError::DuplicateRank { rank: entry.rank });
            }
            by_rank.insert(entry.rank, entry.addr);
        }

        let world_size = by_rank.len();
        if let Some(rank) = by_rank.keys().copied().find(|rank| *rank >= world_size) {
            return Err(RendezvousError::RankOutOfRange { rank, world_size });
        }
        for rank in 0..world_size {
            if !by_rank.contains_key(&rank) {
                return Err(RendezvousError::MissingRank { rank, world_size });
            }
        }

        let mut addresses = BTreeSet::new();
        for addr in by_rank.values() {
            if !addresses.insert(*addr) {
                return Err(RendezvousError::DuplicateAddress { addr: *addr });
            }
        }

        Ok(Self { entries: by_rank })
    }

    pub fn world_size(&self) -> usize {
        self.entries.len()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn addr(&self, rank: RankId) -> Option<SocketAddr> {
        self.entries.get(&rank).copied()
    }

    pub fn ranks(&self) -> impl Iterator<Item = RankId> + '_ {
        self.entries.keys().copied()
    }
}

/// One rank's rendezvous declaration.
#[derive(Debug, Clone)]
pub struct RendezvousConfig {
    pub rank: RankId,
    pub world_size: usize,
    pub protocol_version: u32,
    pub model_id: String,
    pub timeout: Duration,
    pub bind_addr: SocketAddr,
}

impl RendezvousConfig {
    /// The normal case: bind loopback on an ephemeral port. The caller publishes
    /// the resulting address through [`Rendezvous::local_addr`].
    pub fn loopback(
        rank: RankId,
        world_size: usize,
        protocol_version: u32,
        model_id: impl Into<String>,
    ) -> Self {
        Self {
            rank,
            world_size,
            protocol_version,
            model_id: model_id.into(),
            timeout: DEFAULT_RENDEZVOUS_TIMEOUT,
            bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
        }
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Opt in to a fixed or non-loopback bind address. The default remains
    /// loopback; nothing in this module claims a working multi-host route.
    pub fn with_bind_addr(mut self, bind_addr: SocketAddr) -> Self {
        self.bind_addr = bind_addr;
        self
    }

    fn validate(&self) -> Result<(), RendezvousError> {
        if self.world_size == 0 {
            return Err(RendezvousError::InvalidConfig {
                reason: "world_size must be at least 1".into(),
            });
        }
        if self.rank >= self.world_size {
            return Err(RendezvousError::InvalidConfig {
                reason: format!(
                    "rank {} is outside world_size {}",
                    self.rank, self.world_size
                ),
            });
        }
        if self.timeout.is_zero() {
            return Err(RendezvousError::InvalidConfig {
                reason: "the rendezvous timeout must be non-zero".into(),
            });
        }
        if self.model_id.is_empty() {
            return Err(RendezvousError::InvalidConfig {
                reason: "the model id must be non-empty".into(),
            });
        }
        if self.model_id.len() > MAX_MODEL_ID_BYTES {
            return Err(RendezvousError::InvalidConfig {
                reason: format!(
                    "model id is {} bytes; the maximum is {MAX_MODEL_ID_BYTES}",
                    self.model_id.len()
                ),
            });
        }
        Ok(())
    }
}

/// A bound rank that is ready to rendezvous. Consuming [`Self::handshake`]
/// ensures a rank performs the boot handshake once and cannot keep a listener
/// alive to accept a second, unvalidated peer.
#[derive(Debug)]
pub struct Rendezvous {
    config: RendezvousConfig,
    listener: TcpListener,
    local_addr: SocketAddr,
}

impl Rendezvous {
    /// Bind the local rendezvous listener. The default config binds
    /// `127.0.0.1:0`; no connection is attempted until [`Self::handshake`].
    pub fn bind(config: RendezvousConfig) -> Result<Self, RendezvousError> {
        config.validate()?;
        let listener =
            TcpListener::bind(config.bind_addr).map_err(|source| RendezvousError::Bind {
                rank: config.rank,
                addr: config.bind_addr,
                source,
            })?;
        let local_addr = listener
            .local_addr()
            .map_err(|source| RendezvousError::Bind {
                rank: config.rank,
                addr: config.bind_addr,
                source,
            })?;
        listener
            .set_nonblocking(true)
            .map_err(|source| RendezvousError::Bind {
                rank: config.rank,
                addr: local_addr,
                source,
            })?;
        Ok(Self {
            config,
            listener,
            local_addr,
        })
    }

    /// The address other ranks put in their [`RankTable`].
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    pub fn config(&self) -> &RendezvousConfig {
        &self.config
    }

    /// Establish one connection to every peer in `table` and complete the hello
    /// handshake on each. Lower ranks connect to higher ranks; higher ranks
    /// accept from lower ranks. The call is bounded by `config.timeout`.
    ///
    /// The only success value is [`RankLinks`], and it is returned only when
    /// every claimed peer rank has sent ACCEPT naming this rank on this rank's
    /// own connection. Success is local to this rank: it is not a quorum, and
    /// another pair may fail after this value is returned. No data/tensor frame
    /// is sent or accepted here.
    pub fn handshake(self, table: &RankTable) -> Result<RankLinks, RendezvousError> {
        let config = &self.config;
        if table.addr(config.rank).is_none() {
            return Err(RendezvousError::LocalRankMissing { rank: config.rank });
        }

        let deadline = Instant::now().checked_add(config.timeout).ok_or_else(|| {
            RendezvousError::InvalidConfig {
                reason: "the rendezvous timeout overflows the monotonic clock".into(),
            }
        })?;

        let lower: Vec<RankId> = table.ranks().filter(|rank| *rank < config.rank).collect();
        let higher: Vec<RankId> = table.ranks().filter(|rank| *rank > config.rank).collect();

        let mut links = BTreeMap::new();
        let mut seen = BTreeSet::new();
        let mut missing_lower = lower.clone();

        for _ in 0..lower.len() {
            let (mut stream, remote_addr) = self.accept_one(deadline, &missing_lower)?;
            let peer = exchange(
                &mut stream,
                config,
                ExpectedPeer::Lower(&lower),
                &seen,
                remote_addr,
                deadline,
            )?;
            let peer_addr = table.addr(peer).ok_or(RendezvousError::MissingRank {
                rank: peer,
                world_size: table.world_size(),
            })?;
            if links
                .insert(peer, PeerLink::new(peer, peer_addr, stream))
                .is_some()
            {
                return Err(RendezvousError::DuplicateRank { rank: peer });
            }
            seen.insert(peer);
            missing_lower.retain(|rank| *rank != peer);
        }

        for peer in higher {
            let peer_addr = table.addr(peer).ok_or(RendezvousError::MissingRank {
                rank: peer,
                world_size: table.world_size(),
            })?;
            let mut stream = self.connect_one(peer, peer_addr, deadline)?;
            exchange(
                &mut stream,
                config,
                ExpectedPeer::Exact(peer),
                &seen,
                peer_addr,
                deadline,
            )?;
            if links
                .insert(peer, PeerLink::new(peer, peer_addr, stream))
                .is_some()
            {
                return Err(RendezvousError::DuplicateRank { rank: peer });
            }
            seen.insert(peer);
        }

        if links.len().saturating_add(1) != config.world_size {
            return Err(RendezvousError::RankTableSizeMismatch {
                rank: config.rank,
                declared: config.world_size,
                table: table.world_size(),
            });
        }

        Ok(RankLinks {
            rank: config.rank,
            world_size: config.world_size,
            protocol_version: config.protocol_version,
            model_id: config.model_id.clone(),
            local_addr: self.local_addr,
            peers: links,
        })
    }

    fn accept_one(
        &self,
        deadline: Instant,
        missing: &[RankId],
    ) -> Result<(TcpStream, SocketAddr), RendezvousError> {
        loop {
            match self.listener.accept() {
                Ok((stream, remote_addr)) => {
                    stream
                        .set_nonblocking(false)
                        .map_err(|source| RendezvousError::Accept {
                            rank: self.config.rank,
                            source,
                        })?;
                    return Ok((stream, remote_addr));
                }
                Err(source) if source.kind() == io::ErrorKind::Interrupted => continue,
                Err(source) if source.kind() == io::ErrorKind::WouldBlock => {
                    let now = Instant::now();
                    if now >= deadline {
                        let peer = missing.first().copied().unwrap_or(self.config.rank);
                        return Err(RendezvousError::MissingPeer {
                            peer,
                            timeout: self.config.timeout,
                        });
                    }
                    let remaining = deadline.duration_since(now);
                    std::thread::sleep(remaining.min(ACCEPT_POLL).max(Duration::from_millis(1)));
                }
                Err(source) => {
                    return Err(RendezvousError::Accept {
                        rank: self.config.rank,
                        source,
                    });
                }
            }
        }
    }

    fn connect_one(
        &self,
        peer: RankId,
        addr: SocketAddr,
        deadline: Instant,
    ) -> Result<TcpStream, RendezvousError> {
        let remaining =
            match remaining(deadline, addr, HandshakePhase::Connect, self.config.timeout) {
                Ok(remaining) => remaining,
                Err(RendezvousError::HandshakeTimeout { .. }) => {
                    return Err(RendezvousError::MissingPeer {
                        peer,
                        timeout: self.config.timeout,
                    });
                }
                Err(error) => return Err(error),
            };

        match TcpStream::connect_timeout(&addr, remaining) {
            Ok(stream) => Ok(stream),
            Err(source)
                if source.kind() == io::ErrorKind::TimedOut
                    || source.kind() == io::ErrorKind::WouldBlock =>
            {
                Err(RendezvousError::MissingPeer {
                    peer,
                    timeout: self.config.timeout,
                })
            }
            Err(source) => Err(RendezvousError::Connect {
                rank: self.config.rank,
                peer,
                addr,
                source,
            }),
        }
    }
}

/// The peer table produced by [`Rendezvous::handshake`] after each claimed peer
/// rank's declared world size, protocol version and model id matched on this
/// rank's pairwise handshake. It is this rank's certificate, not proof of
/// identity or of global agreement: peers are self-declared, and a peer may
/// still fail with another rank after this value is returned.
#[derive(Debug)]
pub struct RankLinks {
    rank: RankId,
    world_size: usize,
    protocol_version: u32,
    model_id: String,
    local_addr: SocketAddr,
    peers: BTreeMap<RankId, PeerLink>,
}

impl RankLinks {
    pub fn rank(&self) -> RankId {
        self.rank
    }

    pub fn world_size(&self) -> usize {
        self.world_size
    }

    pub fn protocol_version(&self) -> u32 {
        self.protocol_version
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    pub fn peer(&self, rank: RankId) -> Option<&PeerLink> {
        self.peers.get(&rank)
    }

    pub fn peers(&self) -> impl Iterator<Item = &PeerLink> + '_ {
        self.peers.values()
    }

    pub fn peer_ranks(&self) -> impl Iterator<Item = RankId> + '_ {
        self.peers.keys().copied()
    }

    pub fn len(&self) -> usize {
        self.peers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.peers.is_empty()
    }
}

/// One peer connection whose HELLO validated. The claimed peer rank is not
/// authenticated; the stream is exposed for the future executor, and this module
/// never writes a data frame to it.
#[derive(Debug)]
pub struct PeerLink {
    peer: RankId,
    addr: SocketAddr,
    stream: TcpStream,
}

impl PeerLink {
    fn new(peer: RankId, addr: SocketAddr, stream: TcpStream) -> Self {
        Self { peer, addr, stream }
    }

    pub fn peer(&self) -> RankId {
        self.peer
    }

    /// The table's advertised address for the claimed peer (not the ephemeral
    /// source port). It is copied from the caller's [`RankTable`], not checked
    /// against the connection's TCP source.
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn stream(&self) -> &TcpStream {
        &self.stream
    }

    pub fn stream_mut(&mut self) -> &mut TcpStream {
        &mut self.stream
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExpectedPeer<'a> {
    Exact(RankId),
    Lower(&'a [RankId]),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Hello {
    world_size: usize,
    rank: RankId,
    protocol_version: u32,
    model_id: String,
}

/// The machine-readable reason a peer refused the rendezvous.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RefusalCode {
    ProtocolVersion,
    WorldSize,
    ModelId,
    DuplicateRank,
    UnexpectedRank,
    RankOutOfWorld,
    Malformed,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum HandshakeFrame {
    Hello(Hello),
    Accept {
        rank: RankId,
    },
    Refuse {
        rank: RankId,
        code: RefusalCode,
        detail: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HandshakePhase {
    Connect,
    WriteHello,
    ReadHello,
    WriteDecision,
    ReadDecision,
    Configure,
}

/// Every failure is typed. A mismatch has its own variant and is refused before
/// this rank's [`RankLinks`] exists; another rank may already hold its own.
/// Connection setup and wire errors keep their context.
#[derive(Debug, thiserror::Error)]
pub enum RendezvousError {
    #[error("invalid rendezvous config: {reason}")]
    InvalidConfig { reason: String },
    #[error("rank table is empty")]
    EmptyRankTable,
    #[error("duplicate rank {rank}")]
    DuplicateRank { rank: RankId },
    #[error("rank table: missing rank {rank} for a {world_size}-rank table")]
    MissingRank { rank: RankId, world_size: usize },
    #[error("rank table: rank {rank} is outside 0..{world_size}")]
    RankOutOfRange { rank: RankId, world_size: usize },
    #[error("rank table: duplicate address {addr}")]
    DuplicateAddress { addr: SocketAddr },
    #[error("rank {rank} is not present in the rank table")]
    LocalRankMissing { rank: RankId },
    #[error(
        "rank {rank}: rank table has {table} entries but the declared world_size is {declared}"
    )]
    RankTableSizeMismatch {
        rank: RankId,
        declared: usize,
        table: usize,
    },
    #[error("bind rank {rank} at {addr}: {source}")]
    Bind {
        rank: RankId,
        addr: SocketAddr,
        #[source]
        source: io::Error,
    },
    #[error("connect rank {rank} to rank {peer} at {addr}: {source}")]
    Connect {
        rank: RankId,
        peer: RankId,
        addr: SocketAddr,
        #[source]
        source: io::Error,
    },
    #[error("accept on rank {rank}: {source}")]
    Accept {
        rank: RankId,
        #[source]
        source: io::Error,
    },
    #[error("missing peer rank {peer} after {timeout:?}")]
    MissingPeer { peer: RankId, timeout: Duration },
    #[error("handshake with {addr} at {phase:?} timed out after {timeout:?}")]
    HandshakeTimeout {
        addr: SocketAddr,
        phase: HandshakePhase,
        timeout: Duration,
    },
    #[error("protocol version mismatch with rank {peer}: local {local}, peer {remote}")]
    ProtocolVersionMismatch {
        peer: RankId,
        local: u32,
        remote: u32,
    },
    #[error("world size mismatch with rank {peer}: local {local}, peer {remote}")]
    WorldSizeMismatch {
        peer: RankId,
        local: usize,
        remote: usize,
    },
    #[error("model id mismatch with rank {peer}: local {local:?}, peer {remote:?}")]
    ModelIdMismatch {
        peer: RankId,
        local: String,
        remote: String,
    },
    #[error("unexpected peer rank {peer}; expected {expected:?}")]
    UnexpectedPeer { peer: RankId, expected: Vec<RankId> },
    #[error("peer rank {peer} is outside the world size {world_size}")]
    RankOutOfWorld { peer: RankId, world_size: usize },
    #[error("peer rank {peer} refused the rendezvous ({code:?}): {detail}")]
    PeerRefused {
        peer: RankId,
        code: RefusalCode,
        detail: String,
    },
    #[error("malformed handshake frame from {addr}: {reason}")]
    MalformedFrame { addr: SocketAddr, reason: String },
    #[error("handshake frame from {addr} is {length} bytes; the maximum is {max}")]
    FrameTooLarge {
        addr: SocketAddr,
        length: usize,
        max: usize,
    },
    #[error("handshake with {addr} closed during {phase:?}")]
    HandshakeClosed {
        addr: SocketAddr,
        phase: HandshakePhase,
    },
    #[error("handshake io with {addr} during {phase:?}: {source}")]
    HandshakeIo {
        addr: SocketAddr,
        phase: HandshakePhase,
        #[source]
        source: io::Error,
    },
    #[error("encode handshake frame: {reason}")]
    Encode { reason: String },
}

fn exchange(
    stream: &mut TcpStream,
    config: &RendezvousConfig,
    expected: ExpectedPeer<'_>,
    seen: &BTreeSet<RankId>,
    remote_addr: SocketAddr,
    deadline: Instant,
) -> Result<RankId, RendezvousError> {
    send_frame(
        stream,
        &HandshakeFrame::Hello(Hello {
            world_size: config.world_size,
            rank: config.rank,
            protocol_version: config.protocol_version,
            model_id: config.model_id.clone(),
        }),
        remote_addr,
        HandshakePhase::WriteHello,
        deadline,
        config.timeout,
    )?;

    let frame = match recv_frame(
        stream,
        remote_addr,
        HandshakePhase::ReadHello,
        deadline,
        config.timeout,
    ) {
        Ok(frame) => frame,
        Err(error) => {
            if matches!(
                error,
                RendezvousError::MalformedFrame { .. } | RendezvousError::FrameTooLarge { .. }
            ) {
                send_refusal(stream, config, remote_addr, &error, deadline);
            }
            return Err(error);
        }
    };

    let hello = match frame {
        HandshakeFrame::Hello(hello) => hello,
        HandshakeFrame::Accept { .. } => {
            return Err(RendezvousError::MalformedFrame {
                addr: remote_addr,
                reason: "expected a hello, received an accept".into(),
            });
        }
        HandshakeFrame::Refuse { .. } => {
            return Err(RendezvousError::MalformedFrame {
                addr: remote_addr,
                reason: "expected a hello, received a refusal".into(),
            });
        }
    };

    let peer = match validate_hello(&hello, config, expected, seen) {
        Ok(peer) => peer,
        Err(error) => {
            send_refusal(stream, config, remote_addr, &error, deadline);
            return Err(error);
        }
    };

    send_frame(
        stream,
        &HandshakeFrame::Accept { rank: config.rank },
        remote_addr,
        HandshakePhase::WriteDecision,
        deadline,
        config.timeout,
    )?;

    let decision = recv_frame(
        stream,
        remote_addr,
        HandshakePhase::ReadDecision,
        deadline,
        config.timeout,
    )?;
    match decision {
        HandshakeFrame::Accept { rank } if rank == peer => {
            clear_timeouts(stream, remote_addr)?;
            Ok(peer)
        }
        HandshakeFrame::Refuse { rank, code, detail } if rank == peer => {
            Err(RendezvousError::PeerRefused { peer, code, detail })
        }
        HandshakeFrame::Accept { rank } => Err(RendezvousError::MalformedFrame {
            addr: remote_addr,
            reason: format!("peer accepted as rank {rank}, hello said {peer}"),
        }),
        HandshakeFrame::Refuse { rank, .. } => Err(RendezvousError::MalformedFrame {
            addr: remote_addr,
            reason: format!("peer refused as rank {rank}, hello said {peer}"),
        }),
        HandshakeFrame::Hello(_) => Err(RendezvousError::MalformedFrame {
            addr: remote_addr,
            reason: "peer sent a second hello instead of a decision".into(),
        }),
    }
}

fn clear_timeouts(stream: &mut TcpStream, remote_addr: SocketAddr) -> Result<(), RendezvousError> {
    stream
        .set_read_timeout(None)
        .map_err(|source| RendezvousError::HandshakeIo {
            addr: remote_addr,
            phase: HandshakePhase::Configure,
            source,
        })?;
    stream
        .set_write_timeout(None)
        .map_err(|source| RendezvousError::HandshakeIo {
            addr: remote_addr,
            phase: HandshakePhase::Configure,
            source,
        })?;
    Ok(())
}

fn validate_hello(
    hello: &Hello,
    config: &RendezvousConfig,
    expected: ExpectedPeer<'_>,
    seen: &BTreeSet<RankId>,
) -> Result<RankId, RendezvousError> {
    let peer = hello.rank;

    if hello.protocol_version != config.protocol_version {
        return Err(RendezvousError::ProtocolVersionMismatch {
            peer,
            local: config.protocol_version,
            remote: hello.protocol_version,
        });
    }
    if hello.world_size != config.world_size {
        return Err(RendezvousError::WorldSizeMismatch {
            peer,
            local: config.world_size,
            remote: hello.world_size,
        });
    }
    if hello.model_id != config.model_id {
        return Err(RendezvousError::ModelIdMismatch {
            peer,
            local: config.model_id.clone(),
            remote: hello.model_id.clone(),
        });
    }
    if peer == config.rank || seen.contains(&peer) {
        return Err(RendezvousError::DuplicateRank { rank: peer });
    }
    if peer >= config.world_size {
        return Err(RendezvousError::RankOutOfWorld {
            peer,
            world_size: config.world_size,
        });
    }

    match expected {
        ExpectedPeer::Exact(peer_expected) if peer != peer_expected => {
            return Err(RendezvousError::UnexpectedPeer {
                peer,
                expected: vec![peer_expected],
            });
        }
        ExpectedPeer::Lower(peers) if !peers.contains(&peer) => {
            return Err(RendezvousError::UnexpectedPeer {
                peer,
                expected: peers.to_vec(),
            });
        }
        _ => {}
    }

    Ok(peer)
}

fn send_refusal(
    stream: &mut TcpStream,
    config: &RendezvousConfig,
    remote_addr: SocketAddr,
    error: &RendezvousError,
    deadline: Instant,
) {
    if let Some(code) = refusal_code(error) {
        let frame = HandshakeFrame::Refuse {
            rank: config.rank,
            code,
            detail: error.to_string(),
        };
        // Best effort: the peer may already have closed after its own refusal.
        // The caller still returns the original typed error.
        let _ = send_frame(
            stream,
            &frame,
            remote_addr,
            HandshakePhase::WriteDecision,
            deadline,
            config.timeout,
        );
    }
}

fn refusal_code(error: &RendezvousError) -> Option<RefusalCode> {
    match error {
        RendezvousError::ProtocolVersionMismatch { .. } => Some(RefusalCode::ProtocolVersion),
        RendezvousError::WorldSizeMismatch { .. } => Some(RefusalCode::WorldSize),
        RendezvousError::ModelIdMismatch { .. } => Some(RefusalCode::ModelId),
        RendezvousError::DuplicateRank { .. } => Some(RefusalCode::DuplicateRank),
        RendezvousError::UnexpectedPeer { .. } => Some(RefusalCode::UnexpectedRank),
        RendezvousError::RankOutOfWorld { .. } => Some(RefusalCode::RankOutOfWorld),
        RendezvousError::MalformedFrame { .. } | RendezvousError::FrameTooLarge { .. } => {
            Some(RefusalCode::Malformed)
        }
        _ => None,
    }
}

fn send_frame(
    stream: &mut TcpStream,
    frame: &HandshakeFrame,
    remote_addr: SocketAddr,
    phase: HandshakePhase,
    deadline: Instant,
    timeout: Duration,
) -> Result<(), RendezvousError> {
    let body = serde_json::to_vec(frame).map_err(|source| RendezvousError::Encode {
        reason: source.to_string(),
    })?;
    if body.len() > MAX_HELLO_BYTES {
        return Err(RendezvousError::FrameTooLarge {
            addr: remote_addr,
            length: body.len(),
            max: MAX_HELLO_BYTES,
        });
    }
    let length = u32::try_from(body.len()).map_err(|_| RendezvousError::FrameTooLarge {
        addr: remote_addr,
        length: body.len(),
        max: MAX_HELLO_BYTES,
    })?;

    let mut bytes = Vec::with_capacity(4 + body.len());
    bytes.extend_from_slice(&length.to_be_bytes());
    bytes.extend_from_slice(&body);
    write_all(stream, &bytes, remote_addr, phase, deadline, timeout)
}

fn recv_frame(
    stream: &mut TcpStream,
    remote_addr: SocketAddr,
    phase: HandshakePhase,
    deadline: Instant,
    timeout: Duration,
) -> Result<HandshakeFrame, RendezvousError> {
    let mut header = [0u8; 4];
    read_exact(stream, &mut header, remote_addr, phase, deadline, timeout)?;
    let length = u32::from_be_bytes(header) as usize;
    if length > MAX_HELLO_BYTES {
        return Err(RendezvousError::FrameTooLarge {
            addr: remote_addr,
            length,
            max: MAX_HELLO_BYTES,
        });
    }
    let mut body = vec![0u8; length];
    read_exact(stream, &mut body, remote_addr, phase, deadline, timeout)?;
    serde_json::from_slice(&body).map_err(|source| RendezvousError::MalformedFrame {
        addr: remote_addr,
        reason: source.to_string(),
    })
}

fn read_exact(
    stream: &mut TcpStream,
    buf: &mut [u8],
    remote_addr: SocketAddr,
    phase: HandshakePhase,
    deadline: Instant,
    timeout: Duration,
) -> Result<(), RendezvousError> {
    let mut filled = 0;
    while filled < buf.len() {
        let remaining = remaining(deadline, remote_addr, phase, timeout)?;
        stream.set_read_timeout(Some(remaining)).map_err(|source| {
            RendezvousError::HandshakeIo {
                addr: remote_addr,
                phase,
                source,
            }
        })?;
        match stream.read(&mut buf[filled..]) {
            Ok(0) => {
                return Err(RendezvousError::HandshakeClosed {
                    addr: remote_addr,
                    phase,
                });
            }
            Ok(read) => filled += read,
            Err(source) if source.kind() == io::ErrorKind::Interrupted => continue,
            Err(source) => return Err(io_error(remote_addr, phase, timeout, source)),
        }
    }
    Ok(())
}

fn write_all(
    stream: &mut TcpStream,
    mut bytes: &[u8],
    remote_addr: SocketAddr,
    phase: HandshakePhase,
    deadline: Instant,
    timeout: Duration,
) -> Result<(), RendezvousError> {
    while !bytes.is_empty() {
        let remaining = remaining(deadline, remote_addr, phase, timeout)?;
        stream
            .set_write_timeout(Some(remaining))
            .map_err(|source| RendezvousError::HandshakeIo {
                addr: remote_addr,
                phase,
                source,
            })?;
        match stream.write(bytes) {
            Ok(0) => {
                return Err(RendezvousError::HandshakeClosed {
                    addr: remote_addr,
                    phase,
                });
            }
            Ok(written) => bytes = &bytes[written..],
            Err(source) if source.kind() == io::ErrorKind::Interrupted => continue,
            Err(source) => return Err(io_error(remote_addr, phase, timeout, source)),
        }
    }
    Ok(())
}

fn remaining(
    deadline: Instant,
    remote_addr: SocketAddr,
    phase: HandshakePhase,
    timeout: Duration,
) -> Result<Duration, RendezvousError> {
    #[cfg(test)]
    use super::test_clock as Instant;
    let now = Instant::now();
    if now >= deadline {
        return Err(RendezvousError::HandshakeTimeout {
            addr: remote_addr,
            phase,
            timeout,
        });
    }
    Ok(deadline.duration_since(now).max(Duration::from_millis(1)))
}

fn io_error(
    remote_addr: SocketAddr,
    phase: HandshakePhase,
    timeout: Duration,
    source: io::Error,
) -> RendezvousError {
    match source.kind() {
        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut => RendezvousError::HandshakeTimeout {
            addr: remote_addr,
            phase,
            timeout,
        },
        io::ErrorKind::UnexpectedEof
        | io::ErrorKind::ConnectionReset
        | io::ErrorKind::ConnectionAborted
        | io::ErrorKind::BrokenPipe
        | io::ErrorKind::NotConnected => RendezvousError::HandshakeClosed {
            addr: remote_addr,
            phase,
        },
        _ => RendezvousError::HandshakeIo {
            addr: remote_addr,
            phase,
            source,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    fn config(
        rank: RankId,
        world_size: usize,
        protocol_version: u32,
        model_id: &str,
    ) -> RendezvousConfig {
        RendezvousConfig::loopback(rank, world_size, protocol_version, model_id)
            .with_timeout(Duration::from_secs(2))
    }

    fn table_for(rank0: &Rendezvous, rank1: &Rendezvous) -> RankTable {
        RankTable::new([
            RankEndpoint::new(0, rank0.local_addr()),
            RankEndpoint::new(1, rank1.local_addr()),
        ])
        .expect("two-rank table")
    }

    fn run_two(
        first: RendezvousConfig,
        second: RendezvousConfig,
    ) -> (
        Result<RankLinks, RendezvousError>,
        Result<RankLinks, RendezvousError>,
    ) {
        let rank0 = Rendezvous::bind(first).expect("bind rank 0");
        let rank1 = Rendezvous::bind(second).expect("bind rank 1");
        let table = table_for(&rank0, &rank1);

        let rank0_table = table.clone();
        let rank1_table = table;
        let rank0 = thread::spawn(move || rank0.handshake(&rank0_table));
        let rank1 = thread::spawn(move || rank1.handshake(&rank1_table));

        (
            rank0.join().expect("rank 0 thread"),
            rank1.join().expect("rank 1 thread"),
        )
    }

    fn raw_peer(
        stream: &mut TcpStream,
        world_size: usize,
        rank: RankId,
        model_id: &str,
    ) -> Result<(), RendezvousError> {
        let timeout = Duration::from_secs(2);
        let deadline = Instant::now()
            .checked_add(timeout)
            .expect("test deadline fits the clock");
        let remote = stream.peer_addr().expect("raw peer address");
        send_frame(
            stream,
            &HandshakeFrame::Hello(Hello {
                world_size,
                rank,
                protocol_version: PROTOCOL_VERSION,
                model_id: model_id.into(),
            }),
            remote,
            HandshakePhase::WriteHello,
            deadline,
            timeout,
        )?;
        let peer_hello = recv_frame(stream, remote, HandshakePhase::ReadHello, deadline, timeout)?;
        assert!(
            matches!(peer_hello, HandshakeFrame::Hello(_)),
            "expected the server hello, got {peer_hello:?}"
        );
        send_frame(
            stream,
            &HandshakeFrame::Accept { rank },
            remote,
            HandshakePhase::WriteDecision,
            deadline,
            timeout,
        )?;
        let decision = recv_frame(
            stream,
            remote,
            HandshakePhase::ReadDecision,
            deadline,
            timeout,
        )?;
        assert!(
            matches!(
                decision,
                HandshakeFrame::Accept { .. } | HandshakeFrame::Refuse { .. }
            ),
            "expected an accept or refusal, got {decision:?}"
        );
        Ok(())
    }

    #[test]
    fn transport_two_in_process_ranks_complete_the_hello_handshake() {
        let (rank0, rank1) = run_two(
            config(0, 2, PROTOCOL_VERSION, "model-a"),
            config(1, 2, PROTOCOL_VERSION, "model-a"),
        );
        let rank0 = rank0.expect("rank 0 handshake");
        let rank1 = rank1.expect("rank 1 handshake");

        assert_eq!(rank0.rank(), 0);
        assert_eq!(rank1.rank(), 1);
        assert_eq!(rank0.world_size(), 2);
        assert_eq!(rank1.world_size(), 2);
        assert_eq!(rank0.protocol_version(), PROTOCOL_VERSION);
        assert_eq!(rank1.protocol_version(), PROTOCOL_VERSION);
        assert_eq!(rank0.model_id(), "model-a");
        assert_eq!(rank1.model_id(), "model-a");

        assert_eq!(rank0.len(), 1);
        assert_eq!(rank1.len(), 1);
        assert_eq!(rank0.peer_ranks().collect::<Vec<_>>(), vec![1]);
        assert_eq!(rank1.peer_ranks().collect::<Vec<_>>(), vec![0]);
        assert!(rank0.peer(0).is_none());
        assert!(rank1.peer(1).is_none());

        let peer1 = rank0.peer(1).expect("rank 0 sees rank 1");
        let peer0 = rank1.peer(0).expect("rank 1 sees rank 0");
        assert_eq!(peer1.addr(), rank1.local_addr());
        assert_eq!(peer0.addr(), rank0.local_addr());
        assert_eq!(peer1.peer(), 1);
        assert_eq!(peer0.peer(), 0);
    }

    #[test]
    fn transport_protocol_version_mismatch_is_refused_before_any_tensor() {
        let (rank0, rank1) = run_two(config(0, 2, 1, "model-a"), config(1, 2, 2, "model-a"));
        assert!(matches!(
            rank0,
            Err(RendezvousError::ProtocolVersionMismatch {
                peer: 1,
                local: 1,
                remote: 2
            })
        ));
        assert!(matches!(
            rank1,
            Err(RendezvousError::ProtocolVersionMismatch {
                peer: 0,
                local: 2,
                remote: 1
            })
        ));
    }

    #[test]
    fn transport_world_size_mismatch_is_refused_before_any_tensor() {
        let (rank0, rank1) = run_two(
            config(0, 2, PROTOCOL_VERSION, "model-a"),
            config(1, 3, PROTOCOL_VERSION, "model-a"),
        );
        assert!(matches!(
            rank0,
            Err(RendezvousError::WorldSizeMismatch {
                peer: 1,
                local: 2,
                remote: 3
            })
        ));
        assert!(matches!(
            rank1,
            Err(RendezvousError::WorldSizeMismatch {
                peer: 0,
                local: 3,
                remote: 2
            })
        ));
    }

    #[test]
    fn transport_model_id_mismatch_is_refused_before_any_tensor() {
        let (rank0, rank1) = run_two(
            config(0, 2, PROTOCOL_VERSION, "model-a"),
            config(1, 2, PROTOCOL_VERSION, "model-b"),
        );
        assert!(matches!(
            rank0,
            Err(RendezvousError::ModelIdMismatch {
                peer: 1,
                ref local,
                ref remote
            }) if local == "model-a" && remote == "model-b"
        ));
        assert!(matches!(
            rank1,
            Err(RendezvousError::ModelIdMismatch {
                peer: 0,
                ref local,
                ref remote
            }) if local == "model-b" && remote == "model-a"
        ));
    }

    #[test]
    fn transport_duplicate_rank_is_refused_before_any_tensor() {
        let rank0 =
            Rendezvous::bind(config(0, 2, PROTOCOL_VERSION, "model-a")).expect("bind rank 0");
        let rank1 =
            Rendezvous::bind(config(1, 2, PROTOCOL_VERSION, "model-a")).expect("bind rank 1");

        let error = RankTable::new([
            RankEndpoint::new(0, rank0.local_addr()),
            RankEndpoint::new(0, rank1.local_addr()),
        ])
        .expect_err("duplicate rank must be refused");
        assert!(matches!(error, RendezvousError::DuplicateRank { rank: 0 }));
    }

    #[test]
    fn transport_duplicate_rank_in_the_hello_is_refused_before_any_tensor() {
        let rank1 = Rendezvous::bind(
            config(1, 2, PROTOCOL_VERSION, "model-a").with_timeout(Duration::from_secs(2)),
        )
        .expect("bind rank 1");
        let listener = rank1.local_addr();
        let table = RankTable::new([
            RankEndpoint::new(0, SocketAddr::from(([127, 0, 0, 1], 1))),
            RankEndpoint::new(1, listener),
        ])
        .expect("two-entry table");

        let handle = thread::spawn(move || rank1.handshake(&table));

        let mut peer = TcpStream::connect(listener).expect("raw peer connects");
        let hello = HandshakeFrame::Hello(Hello {
            world_size: 2,
            rank: 1,
            protocol_version: PROTOCOL_VERSION,
            model_id: "model-a".into(),
        });
        let body = serde_json::to_vec(&hello).expect("encode hello");
        let mut frame = Vec::with_capacity(4 + body.len());
        frame.extend_from_slice(&(body.len() as u32).to_be_bytes());
        frame.extend_from_slice(&body);
        peer.write_all(&frame).expect("write duplicate hello");

        let error = handle
            .join()
            .expect("rank 1 thread")
            .expect_err("duplicate hello must be refused");
        assert!(matches!(error, RendezvousError::DuplicateRank { rank: 1 }));
    }

    #[test]
    fn transport_duplicate_rank_from_a_second_connection_is_refused() {
        let rank2 =
            Rendezvous::bind(config(2, 3, PROTOCOL_VERSION, "model-a")).expect("bind rank 2");
        let listener = rank2.local_addr();
        let table = RankTable::new([
            RankEndpoint::new(0, SocketAddr::from(([127, 0, 0, 1], 1))),
            RankEndpoint::new(1, SocketAddr::from(([127, 0, 0, 1], 2))),
            RankEndpoint::new(2, listener),
        ])
        .expect("three-entry table");

        let handle = thread::spawn(move || rank2.handshake(&table));
        let mut peers = Vec::new();
        for _ in 0..2 {
            peers.push(thread::spawn(move || {
                let mut stream = TcpStream::connect(listener).expect("raw peer connects");
                raw_peer(&mut stream, 3, 0, "model-a")
            }));
        }
        for peer in peers {
            peer.join()
                .expect("raw peer thread")
                .expect("raw peer handshake");
        }

        let error = handle
            .join()
            .expect("rank 2 thread")
            .expect_err("the second connection claiming rank 0 must be refused");
        assert!(matches!(error, RendezvousError::DuplicateRank { rank: 0 }));
    }

    #[test]
    fn transport_rank_table_refuses_an_out_of_range_rank() {
        let error = RankTable::new([
            RankEndpoint::new(0, SocketAddr::from(([127, 0, 0, 1], 1))),
            RankEndpoint::new(5, SocketAddr::from(([127, 0, 0, 1], 2))),
        ])
        .expect_err("rank 5 is outside a two-entry table");
        assert!(matches!(
            error,
            RendezvousError::RankOutOfRange {
                rank: 5,
                world_size: 2
            }
        ));
    }

    #[test]
    fn transport_missing_peer_times_out_with_a_named_error() {
        let rank0 =
            Rendezvous::bind(config(0, 2, PROTOCOL_VERSION, "model-a")).expect("bind rank 0");
        let timeout = Duration::from_millis(150);
        let rank1 =
            Rendezvous::bind(config(1, 2, PROTOCOL_VERSION, "model-a").with_timeout(timeout))
                .expect("bind rank 1");
        let table = table_for(&rank0, &rank1);

        let error = rank1
            .handshake(&table)
            .expect_err("a missing peer must time out");

        assert!(matches!(
            error,
            RendezvousError::MissingPeer { peer: 0, timeout: reported } if reported == timeout
        ));
    }

    #[test]
    fn transport_silent_peer_times_out_at_the_hello() {
        let local = config(0, 2, PROTOCOL_VERSION, "model-a");
        let timeout = local.timeout;
        let rank1 =
            Rendezvous::bind(config(1, 2, PROTOCOL_VERSION, "model-a")).expect("bind rank 1");
        let peer_addr = rank1.local_addr();
        // Establish the connection before exercising the exchange. With no
        // reply queued, a nonblocking HELLO read reports WouldBlock (the
        // socket timeout error on Unix), without racing the connect or write.
        let mut stream = TcpStream::connect(peer_addr).expect("connect to silent peer");
        stream.set_nonblocking(true).expect("nonblocking stream");
        // Freeze the application deadline so descheduling before the write
        // cannot masquerade as expiry in a different handshake phase.
        use crate::rank::test_clock;
        let error = test_clock::with(
            |_, _| Duration::ZERO,
            || {
                exchange(
                    &mut stream,
                    &local,
                    ExpectedPeer::Exact(1),
                    &BTreeSet::new(),
                    peer_addr,
                    test_clock::now() + timeout,
                )
            },
        )
        .expect_err("a silent peer must time out");

        assert!(matches!(
            error,
            RendezvousError::HandshakeTimeout {
                addr,
                phase: HandshakePhase::ReadHello,
                timeout: reported,
            } if addr == peer_addr && reported == timeout
        ));
    }
}
