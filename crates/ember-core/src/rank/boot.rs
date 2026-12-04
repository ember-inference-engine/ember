//! N-process boot: one rank's real rendezvous and one real collective.
//!
//! `ember serve --rank r --peer <addr>` (two-rank shorthand) or repeated
//! `--peer <rank>=<addr>` entries verifies the signed rank, then calls
//! [`boot_rank`]. That binds *this* rank's listener at `bind`, completes the
//! versioned HELLO handshake against every peer in the declared rank table with
//! the same signed model id, and runs [`all_reduce_sum`] over one f32 scalar
//! through the bounded tensor-frame codec. Rank `r` contributes `r + 1`, so an
//! N-rank world must observe `N * (N + 1) / 2`: two ranks observe 3, four
//! observe 10. A rank that boots with an incomplete peer table cannot produce
//! that result: its peer table is refused by name, or its handshake fails by
//! name with a missing peer or a handshake timeout.
//!
//! The HELLO validates the declared world size, protocol version, model id and
//! rank; it is not authentication, and `RankLinks` is not an identity proof.
//! "All ranks participated" means every endpoint completed this handshake and
//! the collective, not that any endpoint is a particular machine.
//!
//! The contract is deliberately narrow. Success proves *processes* rendezvoused
//! and exchanged one collective on the real frame plane. It does not create a
//! CUDA context, map package bytes, derive a `RankSchedule` from the signed
//! bundle, lower a graph or launch one. Those remain TP-5's scope (rank-aware
//! graph lowering) and the device's. This module makes the serving path prove
//! the peer half before it refuses execution, instead of refusing before the
//! peers are contacted.
//!
//! Addresses are explicit on both sides: each rank binds a fixed port and is
//! told every peer's fixed address. An ephemeral bind (`port 0`) is refused
//! because the peer's rank table would name a port that does not exist.

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::time::{Duration, Instant};

use thiserror::Error;

use crate::rank::collective::{all_reduce_sum, CollectiveError, Link, Tensor, TensorData};
use crate::rank::tensor_transport::{recv_tensor, send_tensor, FrameError, FrameLimits};
use crate::rank::transport::{
    RankEndpoint, RankLinks, RankTable, Rendezvous, RendezvousConfig, RendezvousError,
    PROTOCOL_VERSION,
};
use crate::rank::RankId;

/// The largest rank world this boot contract supports.
pub const MAX_BOOT_DEGREE: usize = 16;

/// Complete-frame cap for the boot collective. A scalar f32 frame is 36 bytes;
/// the bound is deliberately small because the boot path sends nothing else.
pub const BOOT_FRAME_BYTES: usize = 1024;

/// Where this rank listens and where every peer listens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RankBootOptions {
    /// This rank's fixed rendezvous address. `port 0` is refused.
    pub bind: SocketAddr,
    /// Two-rank shorthand: address of the single other rank.
    pub peer: Option<SocketAddr>,
    /// Explicit ranked peers for any degree (including two, without `peer`).
    pub peers: Vec<RankEndpoint>,
    /// One deadline for the handshake and the collective.
    pub timeout: Duration,
}

impl RankBootOptions {
    /// Two-rank shorthand: one fixed local bind and one fixed peer address.
    pub fn two_rank(bind: SocketAddr, peer: SocketAddr, timeout: Duration) -> Self {
        Self {
            bind,
            peer: Some(peer),
            peers: Vec::new(),
            timeout,
        }
    }
}

/// What a successful boot proved.
#[derive(Debug, Clone, PartialEq)]
pub struct RankBootEvidence {
    pub rank: RankId,
    /// Every other rank in the world, ascending.
    pub peers: Vec<RankId>,
    pub model_id: String,
    pub protocol_version: u32,
    pub local_addr: SocketAddr,
    /// Every other rank's rendezvous address, ascending by rank.
    pub peer_addrs: Vec<(RankId, SocketAddr)>,
    /// Rank-major reduced values. Every rank must report the same total.
    pub reduced: Vec<f64>,
    pub elapsed: Duration,
}

/// Why a rank could not complete the boot.
#[derive(Debug, Error)]
pub enum RankBootError {
    #[error("a boot world of {degree} ranks is unsupported; the maximum is {max}")]
    UnsupportedDegree { degree: usize, max: usize },

    #[error("rank {rank} is outside the {degree}-rank boot world (0..{degree})")]
    RankOutsideWorld { rank: RankId, degree: usize },

    #[error("rank {rank} cannot use itself as its peer at {peer}")]
    SelfPeer { rank: RankId, peer: SocketAddr },

    #[error("rank {rank} cannot list itself in the peer table")]
    SelfPeerRank { rank: RankId },

    #[error("peer rank {rank} is outside the {degree}-rank boot world")]
    PeerOutsideWorld { rank: RankId, degree: usize },

    #[error("set either `peer` (the two-rank shorthand) or `peers`, not both")]
    AmbiguousPeers,

    #[error(
        "the two-rank `peer` shorthand cannot describe a {degree}-rank world; \
         pass one ranked peer per other rank"
    )]
    WrongPeerSet { degree: usize },

    #[error("the peer table names rank {rank} more than once")]
    DuplicatePeer { rank: RankId },

    #[error(
        "the peer table needs exactly ranks 0..{degree} minus this rank; \
         missing {missing:?}"
    )]
    MissingPeer { missing: Vec<RankId>, degree: usize },

    #[error(
        "rank {rank} needs a fixed rendezvous port, but --rendezvous-bind is {bind}; \
         a peer cannot dial port 0. Pass --rendezvous-bind <host>:<port>"
    )]
    UnfixedBind { rank: RankId, bind: SocketAddr },

    #[error(
        "rank {rank} cannot publish the unspecified bind address {bind}; \
         use a concrete local address"
    )]
    UnspecifiedBind { rank: RankId, bind: SocketAddr },

    #[error("the boot timeout must be non-zero")]
    ZeroTimeout,

    #[error("the boot timeout overflows the monotonic clock")]
    InvalidTimeout,

    #[error(transparent)]
    Rendezvous(#[from] RendezvousError),

    #[error(transparent)]
    Frame(#[from] FrameError),

    #[error(transparent)]
    Collective(#[from] CollectiveError),

    #[error(
        "rank {rank} reduced {actual:?}; this boot requires [{expected}] \
         (rank r contributes r + 1)"
    )]
    UnexpectedSum {
        rank: RankId,
        actual: Vec<f64>,
        expected: f64,
    },
}

/// Bind this rank's listener, rendezvous with every peer, and all-reduce one
/// scalar over the established links.
///
/// The returned evidence names every peer address and the reduced value; it is
/// proof that all processes reached the collective, not a serving claim.
pub fn boot_rank(
    rank: RankId,
    degree: usize,
    model_id: &str,
    options: RankBootOptions,
) -> Result<RankBootEvidence, RankBootError> {
    let peer_addrs = resolve_peers(rank, degree, &options)?;
    let config = RendezvousConfig::loopback(rank, degree, PROTOCOL_VERSION, model_id)
        .with_timeout(options.timeout)
        .with_bind_addr(options.bind);
    let rendezvous = Rendezvous::bind(config)?;
    finish_boot(rendezvous, peer_addrs, options.timeout)
}

/// Run the same collective as [`boot_rank`] on a listener the caller has
/// already published. Rank identity and deadline come from that listener.
pub fn boot_listening_rank(
    rendezvous: Rendezvous,
    peers: Vec<RankEndpoint>,
) -> Result<RankBootEvidence, RankBootError> {
    let config = rendezvous.config();
    let options = RankBootOptions {
        bind: rendezvous.local_addr(),
        peer: None,
        peers,
        timeout: config.timeout,
    };
    boot_bound(rendezvous, options)
}

/// The testable half of [`boot_rank`] over an already-bound listener.
fn boot_bound(
    rendezvous: Rendezvous,
    options: RankBootOptions,
) -> Result<RankBootEvidence, RankBootError> {
    let config = rendezvous.config();
    let peer_addrs = resolve_peers(config.rank, config.world_size, &options)?;
    finish_boot(rendezvous, peer_addrs, options.timeout)
}

fn finish_boot(
    rendezvous: Rendezvous,
    peer_addrs: BTreeMap<RankId, SocketAddr>,
    timeout: Duration,
) -> Result<RankBootEvidence, RankBootError> {
    let rank = rendezvous.config().rank;
    let degree = rendezvous.config().world_size;
    let mut entries = Vec::with_capacity(degree);
    entries.push(RankEndpoint::new(rank, rendezvous.local_addr()));
    entries.extend(
        peer_addrs
            .iter()
            .map(|(peer, addr)| RankEndpoint::new(*peer, *addr)),
    );
    // Duplicate addresses (including one that repeats this rank's bind) are
    // refused here by the rank table, before any socket is dialed.
    let table = RankTable::new(entries)?;
    let started = Instant::now();
    let links = rendezvous.handshake(&table)?;
    let limits = FrameLimits::new(BOOT_FRAME_BYTES)?;
    let local = Tensor::f32([], vec![rank as f32 + 1.0])?;
    let end = started
        .checked_add(timeout)
        .ok_or(RankBootError::InvalidTimeout)?;
    let mut link = BootLink {
        links: &links,
        rank,
        degree,
        limits,
        end,
        total: timeout,
    };
    let reduced = all_reduce_sum(&mut link, &local, timeout)?;
    let values = tensor_values(&reduced);
    let expected = contribution_total(degree);
    if values != [expected] {
        return Err(RankBootError::UnexpectedSum {
            rank,
            actual: values,
            expected,
        });
    }
    Ok(RankBootEvidence {
        rank,
        peers: other_ranks(rank, degree),
        model_id: links.model_id().to_owned(),
        protocol_version: links.protocol_version(),
        local_addr: links.local_addr(),
        peer_addrs: peer_addrs.into_iter().collect(),
        reduced: values,
        elapsed: started.elapsed(),
    })
}

/// `N * (N + 1) / 2`: the sum of `rank + 1` over ranks `0..N`.
fn contribution_total(degree: usize) -> f64 {
    (degree * (degree + 1)) as f64 / 2.0
}

fn other_ranks(rank: RankId, degree: usize) -> Vec<RankId> {
    (0..degree).filter(|peer| *peer != rank).collect()
}

/// Validate the world declaration and resolve every other rank's address.
///
/// This runs before any listener is bound, so a bad degree, rank, bind or peer
/// table is refused without creating a socket. Address collisions are left to
/// [`RankTable::new`] so they keep the rendezvous `DuplicateAddress` variant.
fn resolve_peers(
    rank: RankId,
    degree: usize,
    options: &RankBootOptions,
) -> Result<BTreeMap<RankId, SocketAddr>, RankBootError> {
    if degree == 0 || degree > MAX_BOOT_DEGREE {
        return Err(RankBootError::UnsupportedDegree {
            degree,
            max: MAX_BOOT_DEGREE,
        });
    }
    if rank >= degree {
        return Err(RankBootError::RankOutsideWorld { rank, degree });
    }
    if options.timeout.is_zero() {
        return Err(RankBootError::ZeroTimeout);
    }
    if options.bind.port() == 0 {
        return Err(RankBootError::UnfixedBind {
            rank,
            bind: options.bind,
        });
    }
    if options.bind.ip().is_unspecified() {
        return Err(RankBootError::UnspecifiedBind {
            rank,
            bind: options.bind,
        });
    }

    if options.peer.is_some() && !options.peers.is_empty() {
        return Err(RankBootError::AmbiguousPeers);
    }

    let mut by_rank = BTreeMap::new();
    if let Some(peer) = options.peer {
        if degree != 2 {
            return Err(RankBootError::WrongPeerSet { degree });
        }
        if peer == options.bind {
            return Err(RankBootError::SelfPeer { rank, peer });
        }
        by_rank.insert(1 - rank, peer);
    } else {
        for endpoint in &options.peers {
            if endpoint.rank >= degree {
                return Err(RankBootError::PeerOutsideWorld {
                    rank: endpoint.rank,
                    degree,
                });
            }
            if endpoint.rank == rank {
                return Err(RankBootError::SelfPeerRank {
                    rank: endpoint.rank,
                });
            }
            if by_rank.insert(endpoint.rank, endpoint.addr).is_some() {
                return Err(RankBootError::DuplicatePeer {
                    rank: endpoint.rank,
                });
            }
        }
    }

    let missing: Vec<RankId> = (0..degree)
        .filter(|peer| *peer != rank && !by_rank.contains_key(peer))
        .collect();
    if !missing.is_empty() {
        return Err(RankBootError::MissingPeer { missing, degree });
    }
    Ok(by_rank)
}

fn tensor_values(tensor: &Tensor) -> Vec<f64> {
    match tensor.data() {
        TensorData::F32(values) => values.iter().map(|value| f64::from(*value)).collect(),
        TensorData::F64(values) => values.clone(),
        TensorData::I32(values) => values.iter().map(|value| f64::from(*value)).collect(),
        TensorData::I64(values) => values.iter().map(|value| *value as f64).collect(),
    }
}

/// The collective module's `Link` over the bounded tensor-frame plane.
///
/// This is the same send/receive codec the executor uses; only the schedule
/// validation differs, because a boot does not claim the package's tensor
/// views.
struct BootLink<'a> {
    links: &'a RankLinks,
    rank: RankId,
    degree: usize,
    limits: FrameLimits,
    end: Instant,
    total: Duration,
}

impl BootLink<'_> {
    fn budget(&self) -> Result<Duration, CollectiveError> {
        let left = self.end.saturating_duration_since(Instant::now());
        if left.is_zero() {
            Err(CollectiveError::Timeout(self.total))
        } else {
            Ok(left)
        }
    }
}

impl Link for BootLink<'_> {
    fn rank(&self) -> RankId {
        self.rank
    }

    fn world(&self) -> usize {
        self.degree
    }

    fn send(&mut self, peer: RankId, tensor: Tensor) -> Result<(), CollectiveError> {
        self.check_peer(peer)?;
        let budget = self.budget()?;
        send_tensor(self.links, peer, &tensor, self.limits, budget)
            .map_err(|error| frame_error(self.rank, peer, self.degree, error))
    }

    fn recv(&mut self, peer: RankId, _timeout: Duration) -> Result<Tensor, CollectiveError> {
        self.check_peer(peer)?;
        let budget = self.budget()?;
        recv_tensor(self.links, peer, self.limits, None, budget)
            .map_err(|error| frame_error(self.rank, peer, self.degree, error))
    }
}

fn frame_error(rank: RankId, peer: RankId, degree: usize, error: FrameError) -> CollectiveError {
    match error {
        FrameError::Timeout { budget, .. } => CollectiveError::Timeout(budget),
        FrameError::WrongPeer { .. } | FrameError::UnknownPeer { .. } => {
            CollectiveError::WrongPeer {
                rank,
                peer,
                world: degree,
            }
        }
        FrameError::SelfPeer { .. } => CollectiveError::SelfPeer { rank },
        _ => CollectiveError::Closed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    const MODEL: &str = "boot-test-model";
    const TIMEOUT: Duration = Duration::from_secs(5);

    fn bound(rank: RankId, degree: usize, model: &str) -> Rendezvous {
        Rendezvous::bind(
            RendezvousConfig::loopback(rank, degree, PROTOCOL_VERSION, model).with_timeout(TIMEOUT),
        )
        .expect("bind test listener")
    }

    fn shorthand(bind: SocketAddr, peer: SocketAddr) -> RankBootOptions {
        RankBootOptions::two_rank(bind, peer, TIMEOUT)
    }

    fn ranked(bind: SocketAddr, others: &[(RankId, SocketAddr)]) -> RankBootOptions {
        RankBootOptions {
            bind,
            peer: None,
            peers: others
                .iter()
                .map(|(rank, addr)| RankEndpoint::new(*rank, *addr))
                .collect(),
            timeout: TIMEOUT,
        }
    }

    fn pair() -> (Rendezvous, Rendezvous, RankBootOptions, RankBootOptions) {
        let first = bound(0, 2, MODEL);
        let second = bound(1, 2, MODEL);
        let first_options = shorthand(first.local_addr(), second.local_addr());
        let second_options = shorthand(second.local_addr(), first.local_addr());
        (first, second, first_options, second_options)
    }

    #[test]
    fn two_processes_rendezvous_and_all_reduce_to_three() {
        let (first, second, first_options, second_options) = pair();
        let one = thread::spawn(move || boot_bound(first, first_options));
        let two = thread::spawn(move || boot_bound(second, second_options));
        let first = one.join().expect("rank 0 thread").expect("rank 0 boot");
        let second = two.join().expect("rank 1 thread").expect("rank 1 boot");
        assert_eq!(first.rank, 0);
        assert_eq!(second.rank, 1);
        assert_eq!(first.peers, [1]);
        assert_eq!(second.peers, [0]);
        assert_eq!(first.reduced, [3.0]);
        assert_eq!(second.reduced, [3.0]);
        assert_eq!(first.model_id, MODEL);
        assert_eq!(first.protocol_version, PROTOCOL_VERSION);
        assert_eq!(first.peer_addrs, [(1, second.local_addr)]);
        assert_eq!(second.peer_addrs, [(0, first.local_addr)]);
    }

    #[test]
    fn four_processes_rendezvous_and_all_reduce_to_ten() {
        let listeners: Vec<Rendezvous> = (0..4).map(|rank| bound(rank, 4, MODEL)).collect();
        let addrs: Vec<SocketAddr> = listeners.iter().map(Rendezvous::local_addr).collect();
        let mut handles = Vec::new();
        for (rank, listener) in listeners.into_iter().enumerate() {
            let addrs = addrs.clone();
            let others: Vec<(RankId, SocketAddr)> = (0..4)
                .filter(|peer| *peer != rank)
                .map(|peer| (peer, addrs[peer]))
                .collect();
            let options = ranked(addrs[rank], &others);
            handles.push(thread::spawn(move || boot_bound(listener, options)));
        }
        let mut evidence = Vec::new();
        for handle in handles {
            evidence.push(handle.join().expect("boot thread").expect("boot"));
        }
        for (rank, boot) in evidence.iter().enumerate() {
            let expected_peers: Vec<RankId> = (0..4).filter(|peer| *peer != rank).collect();
            let expected_addrs: Vec<(RankId, SocketAddr)> = expected_peers
                .iter()
                .map(|peer| (*peer, addrs[*peer]))
                .collect();
            assert_eq!(boot.rank, rank);
            assert_eq!(boot.peers, expected_peers);
            assert_eq!(boot.peer_addrs, expected_addrs);
            assert_eq!(boot.reduced, [10.0]);
        }
    }

    #[test]
    fn a_four_rank_boot_with_two_peers_is_refused_without_evidence() {
        let first = bound(0, 4, MODEL);
        let addrs: Vec<SocketAddr> = (0..4)
            .map(|rank| {
                if rank == 0 {
                    first.local_addr()
                } else {
                    bound(rank, 4, MODEL).local_addr()
                }
            })
            .collect();
        let options = ranked(first.local_addr(), &[(1, addrs[1]), (2, addrs[2])]);
        let error = boot_bound(first, options).expect_err("peer table is incomplete");
        assert!(
            matches!(
                error,
                RankBootError::MissingPeer {
                    ref missing,
                    degree: 4
                } if missing == &[3]
            ),
            "{error}"
        );
    }

    #[test]
    fn a_duplicate_peer_rank_is_refused_without_evidence() {
        let first = bound(0, 3, MODEL);
        let second = bound(1, 3, MODEL);
        let third = bound(2, 3, MODEL);
        let options = RankBootOptions {
            bind: first.local_addr(),
            peer: None,
            peers: vec![
                RankEndpoint::new(1, second.local_addr()),
                RankEndpoint::new(1, third.local_addr()),
                RankEndpoint::new(2, third.local_addr()),
            ],
            timeout: TIMEOUT,
        };
        let error = boot_bound(first, options).expect_err("duplicate rank");
        assert!(
            matches!(error, RankBootError::DuplicatePeer { rank: 1 }),
            "{error}"
        );
    }

    #[test]
    fn a_duplicate_peer_address_keeps_the_rendezvous_refusal() {
        let first = bound(0, 3, MODEL);
        let second = bound(1, 3, MODEL);
        let options = RankBootOptions {
            bind: first.local_addr(),
            peer: None,
            peers: vec![
                RankEndpoint::new(1, second.local_addr()),
                RankEndpoint::new(2, second.local_addr()),
            ],
            timeout: TIMEOUT,
        };
        let error = boot_bound(first, options).expect_err("duplicate address");
        assert!(
            matches!(
                error,
                RankBootError::Rendezvous(RendezvousError::DuplicateAddress { .. })
            ),
            "{error}"
        );
    }

    #[test]
    fn a_degree_above_the_maximum_is_refused_without_evidence() {
        let error = boot_rank(
            0,
            MAX_BOOT_DEGREE + 1,
            MODEL,
            RankBootOptions {
                bind: "127.0.0.1:9600".parse().unwrap(),
                peer: None,
                peers: Vec::new(),
                timeout: TIMEOUT,
            },
        )
        .expect_err("degree 17 must be refused");
        assert!(
            matches!(
                error,
                RankBootError::UnsupportedDegree {
                    degree: 17,
                    max: MAX_BOOT_DEGREE
                }
            ),
            "{error}"
        );
    }

    #[test]
    fn the_two_rank_shorthand_cannot_describe_a_three_rank_world() {
        let first = bound(0, 3, MODEL);
        let second = bound(1, 3, MODEL);
        let options = shorthand(first.local_addr(), second.local_addr());
        let error = boot_bound(first, options).expect_err("wrong peer set");
        assert!(
            matches!(error, RankBootError::WrongPeerSet { degree: 3 }),
            "{error}"
        );
    }

    #[test]
    fn a_peer_and_peers_together_are_ambiguous() {
        let first = bound(0, 2, MODEL);
        let second = bound(1, 2, MODEL);
        let options = RankBootOptions {
            bind: first.local_addr(),
            peer: Some(second.local_addr()),
            peers: vec![RankEndpoint::new(1, second.local_addr())],
            timeout: TIMEOUT,
        };
        let error = boot_bound(first, options).expect_err("ambiguous peer table");
        assert!(matches!(error, RankBootError::AmbiguousPeers), "{error}");
    }

    #[test]
    fn a_missing_peer_is_a_typed_handshake_timeout() {
        let timeout = Duration::from_millis(150);
        let first = Rendezvous::bind(
            RendezvousConfig::loopback(0, 2, PROTOCOL_VERSION, MODEL).with_timeout(timeout),
        )
        .expect("bind rank 0");
        // No handshake reply is possible. Expiry before the dial names the
        // missing rank; expiry during HELLO names the endpoint and phase.
        let silent = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("silent listener");
        let addr = silent.local_addr().expect("silent address");
        let options = RankBootOptions::two_rank(first.local_addr(), addr, timeout);
        let error = boot_bound(first, options).expect_err("peer must be absent");
        match error {
            RankBootError::Rendezvous(RendezvousError::HandshakeTimeout {
                addr: peer_addr,
                phase:
                    crate::rank::transport::HandshakePhase::WriteHello
                    | crate::rank::transport::HandshakePhase::ReadHello,
                timeout: reported,
            }) => assert_eq!((peer_addr, reported), (addr, timeout)),
            RankBootError::Rendezvous(RendezvousError::MissingPeer {
                peer,
                timeout: reported,
            }) => {
                assert_eq!((peer, reported), (1, timeout));
            }
            other => panic!("expected a rendezvous timeout for rank 1 at {addr}, got {other}"),
        }
    }

    #[test]
    fn a_peer_with_a_different_model_id_is_refused() {
        let first = bound(0, 2, "model-a");
        let second = bound(1, 2, "model-b");
        let first_options = shorthand(first.local_addr(), second.local_addr());
        let second_options = shorthand(second.local_addr(), first.local_addr());
        let one = thread::spawn(move || boot_bound(first, first_options));
        let two = thread::spawn(move || boot_bound(second, second_options));
        let first = one.join().expect("rank 0 thread").expect_err("mismatch");
        let second = two.join().expect("rank 1 thread").expect_err("mismatch");
        assert!(first.to_string().contains("model id mismatch"), "{first}");
        assert!(second.to_string().contains("model id mismatch"), "{second}");
    }

    #[test]
    fn a_zero_port_bind_is_refused_before_a_socket_exists() {
        let error = boot_rank(
            0,
            2,
            MODEL,
            RankBootOptions::two_rank(
                "127.0.0.1:0".parse().unwrap(),
                "127.0.0.1:9".parse().unwrap(),
                TIMEOUT,
            ),
        )
        .expect_err("port 0 must be refused");
        assert!(
            matches!(error, RankBootError::UnfixedBind { .. }),
            "{error}"
        );
    }

    #[test]
    fn a_rank_outside_the_world_is_refused() {
        let error = boot_rank(
            2,
            2,
            MODEL,
            RankBootOptions::two_rank(
                "127.0.0.1:1".parse().unwrap(),
                "127.0.0.1:2".parse().unwrap(),
                TIMEOUT,
            ),
        )
        .expect_err("rank 2 must be refused");
        assert!(
            matches!(
                error,
                RankBootError::RankOutsideWorld { rank: 2, degree: 2 }
            ),
            "{error}"
        );
    }

    #[test]
    fn an_unspecified_bind_is_refused() {
        let error = boot_rank(
            0,
            2,
            MODEL,
            RankBootOptions::two_rank(
                "0.0.0.0:9600".parse().unwrap(),
                "127.0.0.1:9601".parse().unwrap(),
                TIMEOUT,
            ),
        )
        .expect_err("unspecified bind must be refused");
        assert!(
            matches!(error, RankBootError::UnspecifiedBind { .. }),
            "{error}"
        );
    }

    #[test]
    fn a_self_peer_is_refused() {
        let bind: SocketAddr = "127.0.0.1:9600".parse().unwrap();
        let error = boot_rank(0, 2, MODEL, RankBootOptions::two_rank(bind, bind, TIMEOUT))
            .expect_err("self peer must be refused");
        assert!(
            matches!(error, RankBootError::SelfPeer { rank: 0, .. }),
            "{error}"
        );
    }
}
