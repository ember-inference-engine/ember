//! CPU reference collectives over a rank link.
//!
//! This module is the deterministic, single-process reference for the
//! collectives sketched: all-reduce sum,
//! all-gather and pairwise send/receive. It exists so the CPU implementation and
//! tests can share one interface with future transport implementations.
//!
//! # Ordering
//!
//! Peer iteration is always ascending by [`RankId`]. Every rank first sends its
//! local tensor to each peer in ascending rank order and then receives from each
//! peer in ascending rank order. [`all_reduce_sum`] combines contributions in
//! ascending rank order (rank 0 first), and [`all_gather`] returns one tensor per
//! rank in rank order. This ordering is part of the contract: it lets every rank
//! independently detect the same bad dtype or shape, and it fixes the reduction
//! order that makes results reproducible.
//!
//! # Non-claims
//!
//! * This is a CPU reference only: no CUDA, no NCCL and no socket/network
//!   transport.
//! * It is not wired into the product serving path and makes no device-safety
//!   claims.
//! * Beyond the documented rank-ascending `+=` order, nothing here claims
//!   floating-point associativity. [`all_reduce_sum`] is deterministic for the
//!   same inputs and rank order; it is not associativity-independent.
//! * Linked implementations are trusted for ordered, per-peer delivery; this
//!   module only fixes the reference semantics layered on top of [`Link`].

use crate::rank::RankId;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};
use thiserror::Error;

/// Result type used by every collective operation.
pub type CollectiveResult<T> = std::result::Result<T, CollectiveError>;

/// Element type of a [`Tensor`], independent of the backing storage variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    F32,
    F64,
    I32,
    I64,
}

impl DType {
    /// The short name used in diagnostics.
    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::I32 => "i32",
            Self::I64 => "i64",
        }
    }
}

/// The typed storage of a [`Tensor`].
#[derive(Debug, Clone, PartialEq)]
pub enum TensorData {
    F32(Vec<f32>),
    F64(Vec<f64>),
    I32(Vec<i32>),
    I64(Vec<i64>),
}

impl TensorData {
    /// The dtype of the storage variant.
    pub fn dtype(&self) -> DType {
        match self {
            Self::F32(_) => DType::F32,
            Self::F64(_) => DType::F64,
            Self::I32(_) => DType::I32,
            Self::I64(_) => DType::I64,
        }
    }

    /// Number of elements in the storage variant.
    ///
    /// `TensorData` is always backed by a `Vec`, so emptiness is the same
    /// question; the fixed collective contract only asks for `len`.
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        match self {
            Self::F32(values) => values.len(),
            Self::F64(values) => values.len(),
            Self::I32(values) => values.len(),
            Self::I64(values) => values.len(),
        }
    }
}

/// A dense, row-major tensor with a dtype tag, shape and typed storage.
///
/// `new` and the dtype constructors enforce the invariant used by the
/// collectives: the dtype tag matches the [`TensorData`] variant and the number
/// of elements in the shape equals the storage length.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    dtype: DType,
    shape: Vec<usize>,
    data: TensorData,
}

impl Tensor {
    /// Build a tensor after validating the dtype tag and element count.
    ///
    /// A shape of `[]` is a scalar with one element; any zero dimension makes
    /// the element count zero. A checked product that overflows is
    /// [`CollectiveError::ShapeOverflow`].
    pub fn new(dtype: DType, shape: Vec<usize>, data: TensorData) -> CollectiveResult<Self> {
        let data_dtype = data.dtype();
        if data_dtype != dtype {
            return Err(CollectiveError::DtypeTagMismatch {
                dtype,
                data: data_dtype,
            });
        }
        let expected = checked_numel(&shape)?;
        let actual = data.len();
        if expected != actual {
            return Err(CollectiveError::NumelMismatch {
                shape,
                expected,
                actual,
            });
        }
        Ok(Self { dtype, shape, data })
    }

    /// Build an `f32` tensor.
    pub fn f32(shape: impl Into<Vec<usize>>, data: Vec<f32>) -> CollectiveResult<Self> {
        Self::new(DType::F32, shape.into(), TensorData::F32(data))
    }

    /// Build an `f64` tensor.
    pub fn f64(shape: impl Into<Vec<usize>>, data: Vec<f64>) -> CollectiveResult<Self> {
        Self::new(DType::F64, shape.into(), TensorData::F64(data))
    }

    /// Build an `i32` tensor.
    pub fn i32(shape: impl Into<Vec<usize>>, data: Vec<i32>) -> CollectiveResult<Self> {
        Self::new(DType::I32, shape.into(), TensorData::I32(data))
    }

    /// Build an `i64` tensor.
    pub fn i64(shape: impl Into<Vec<usize>>, data: Vec<i64>) -> CollectiveResult<Self> {
        Self::new(DType::I64, shape.into(), TensorData::I64(data))
    }

    /// The tensor's dtype tag.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// The tensor's shape, in row-major order.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// The number of elements described by the shape.
    pub fn numel(&self) -> usize {
        self.data.len()
    }

    /// The typed backing storage.
    pub fn data(&self) -> &TensorData {
        &self.data
    }
}

/// One rank's endpoint of a collective world.
///
/// Implementations provide ordered, per-peer delivery:
///
/// * [`Link::send`] **enqueues** the tensor without waiting for the peer to
///   receive it; messages from one sender to one receiver are FIFO per
///   `(from, to)` pair;
/// * [`Link::recv`] is bounded by the caller's timeout;
/// * both reject a peer outside the world or the rank itself through
///   [`Link::check_peer`] before touching a queue;
/// * collectives in this module send to every peer before receiving from any
///   peer, so an unbounded-enqueue implementation cannot deadlock on its own.
///
/// `check_peer`'s default implementation is the shared validation rule; the
/// built-in links call it at the start of every `send` and `recv`.
pub trait Link: Send {
    /// This endpoint's rank.
    fn rank(&self) -> RankId;

    /// The number of ranks in the world.
    fn world(&self) -> usize;

    /// Enqueue `tensor` for `peer` without waiting for the peer.
    fn send(&mut self, peer: RankId, tensor: Tensor) -> CollectiveResult<()>;

    /// Receive one tensor from `peer`, waiting at most `timeout`.
    fn recv(&mut self, peer: RankId, timeout: Duration) -> CollectiveResult<Tensor>;

    /// Validate that `peer` is another rank inside the world.
    ///
    /// A peer at or past the world size is [`CollectiveError::WrongPeer`]; the
    /// sender's own rank is [`CollectiveError::SelfPeer`].
    fn check_peer(&self, peer: RankId) -> CollectiveResult<()> {
        let rank = self.rank();
        let world = self.world();
        if peer >= world {
            return Err(CollectiveError::WrongPeer { rank, peer, world });
        }
        if peer == rank {
            return Err(CollectiveError::SelfPeer { rank });
        }
        Ok(())
    }
}

/// An in-process [`Link`] backed by one unbounded channel per ordered pair.
///
/// `new_world` creates one link per rank and one `std::sync::mpsc` channel for
/// every `(from, to)` pair with `from != to`. `send` enqueues and never waits
/// for the peer; `recv` uses `recv_timeout`. A channel whose other end has been
/// dropped reports [`CollectiveError::Closed`], and a live but silent peer
/// reports [`CollectiveError::Timeout`].
#[derive(Debug)]
pub struct RingLink {
    rank: RankId,
    world: usize,
    senders: Vec<Option<Sender<Tensor>>>,
    receivers: Vec<Option<Receiver<Tensor>>>,
}

impl RingLink {
    /// Build `world` linked endpoints. `world == 0` is [`CollectiveError::EmptyWorld`];
    /// `world == 1` is a valid world with no peers.
    pub fn new_world(world: usize) -> CollectiveResult<Vec<Self>> {
        if world == 0 {
            return Err(CollectiveError::EmptyWorld);
        }

        let mut links = (0..world)
            .map(|rank| Self {
                rank,
                world,
                senders: (0..world).map(|_| None).collect(),
                receivers: (0..world).map(|_| None).collect(),
            })
            .collect::<Vec<_>>();

        for from in 0..world {
            for to in 0..world {
                if from != to {
                    let (sender, receiver) = mpsc::channel();
                    links[from].senders[to] = Some(sender);
                    links[to].receivers[from] = Some(receiver);
                }
            }
        }

        Ok(links)
    }
}

impl Link for RingLink {
    fn rank(&self) -> RankId {
        self.rank
    }

    fn world(&self) -> usize {
        self.world
    }

    fn send(&mut self, peer: RankId, tensor: Tensor) -> CollectiveResult<()> {
        self.check_peer(peer)?;
        let sender = self.senders[peer].as_ref().ok_or(CollectiveError::Closed)?;
        sender.send(tensor).map_err(|_| CollectiveError::Closed)
    }

    fn recv(&mut self, peer: RankId, timeout: Duration) -> CollectiveResult<Tensor> {
        self.check_peer(peer)?;
        let receiver = self.receivers[peer]
            .as_ref()
            .ok_or(CollectiveError::Closed)?;
        receiver.recv_timeout(timeout).map_err(|error| match error {
            RecvTimeoutError::Timeout => CollectiveError::Timeout(timeout),
            RecvTimeoutError::Disconnected => CollectiveError::Closed,
        })
    }
}

/// One mailbox per ordered `(from, to)` pair: queued tensors plus a wakeup.
#[derive(Debug, Default)]
struct Mailbox {
    queue: Mutex<VecDeque<Tensor>>,
    ready: Condvar,
}

#[derive(Debug)]
struct LocalRefWorld {
    mailboxes: Vec<Vec<Mailbox>>,
    active: Vec<AtomicBool>,
}

/// An in-process [`Link`] backed by shared mailboxes, without internal threads.
///
/// Every ordered `(from, to)` pair has a `Mutex<VecDeque<Tensor>>` plus a
/// `Condvar`. `send` appends and notifies; `recv` pops immediately when a tensor
/// is present and otherwise waits on the condvar for at most the remaining
/// timeout, handling spurious wakeups and mutex poison without panicking. All
/// endpoints returned by `new_world` share one [`Arc`]. Dropping an endpoint
/// marks its rank inactive and wakes every waiter; sends to that rank and
/// receives from it then report [`CollectiveError::Closed`] after any tensors
/// already queued have been delivered.
#[derive(Debug)]
pub struct LocalRef {
    rank: RankId,
    shared: Arc<LocalRefWorld>,
}

impl LocalRef {
    /// Build `world` endpoints sharing one mailbox table. `world == 0` is
    /// [`CollectiveError::EmptyWorld`]; `world == 1` is a valid world.
    pub fn new_world(world: usize) -> CollectiveResult<Vec<Self>> {
        if world == 0 {
            return Err(CollectiveError::EmptyWorld);
        }

        let mailboxes = (0..world)
            .map(|_| (0..world).map(|_| Mailbox::default()).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let active = (0..world).map(|_| AtomicBool::new(true)).collect();
        let shared = Arc::new(LocalRefWorld { mailboxes, active });

        Ok((0..world)
            .map(|rank| Self {
                rank,
                shared: Arc::clone(&shared),
            })
            .collect())
    }
}

impl Link for LocalRef {
    fn rank(&self) -> RankId {
        self.rank
    }

    fn world(&self) -> usize {
        self.shared.mailboxes.len()
    }

    fn send(&mut self, peer: RankId, tensor: Tensor) -> CollectiveResult<()> {
        self.check_peer(peer)?;
        if !self.shared.active[peer].load(Ordering::SeqCst) {
            return Err(CollectiveError::Closed);
        }
        let mailbox = &self.shared.mailboxes[self.rank][peer];
        let mut queue = mailbox
            .queue
            .lock()
            .map_err(|_| CollectiveError::LinkPoisoned)?;
        queue.push_back(tensor);
        drop(queue);
        mailbox.ready.notify_one();
        Ok(())
    }

    fn recv(&mut self, peer: RankId, timeout: Duration) -> CollectiveResult<Tensor> {
        self.check_peer(peer)?;
        let mailbox = &self.shared.mailboxes[peer][self.rank];
        let started = Instant::now();
        let mut queue = mailbox
            .queue
            .lock()
            .map_err(|_| CollectiveError::LinkPoisoned)?;

        loop {
            if let Some(tensor) = queue.pop_front() {
                return Ok(tensor);
            }
            if !self.shared.active[peer].load(Ordering::SeqCst) {
                return Err(CollectiveError::Closed);
            }
            let elapsed = started.elapsed();
            if elapsed >= timeout {
                return Err(CollectiveError::Timeout(timeout));
            }
            let remaining = timeout - elapsed;
            let (next, _timed_out) = mailbox
                .ready
                .wait_timeout(queue, remaining)
                .map_err(|_| CollectiveError::LinkPoisoned)?;
            queue = next;
        }
    }
}

impl Drop for LocalRef {
    fn drop(&mut self) {
        self.shared.active[self.rank].store(false, Ordering::SeqCst);
        // Notify under each waiter's mailbox lock. A receiver checks `active`
        // and then waits while holding that lock, so either it observes the
        // false flag or it is registered as a waiter before this notify.
        // Notifying without the lock can lose the wakeup and stretch a closed
        // link into a full-timeout wait.
        for mailbox in &self.shared.mailboxes[self.rank] {
            let _queue = mailbox
                .queue
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            mailbox.ready.notify_all();
        }
    }
}

/// Typed refusal returned by tensor construction and collective operations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CollectiveError {
    /// The peer's receiving end has gone away.
    #[error("collective link is closed")]
    Closed,
    /// A mailbox mutex or condvar was poisoned by a panicking thread.
    #[error("collective link mailbox is poisoned")]
    LinkPoisoned,
    /// No message arrived within the caller's timeout.
    #[error("collective operation timed out after {0:?}")]
    Timeout(Duration),
    /// A world must contain at least one rank.
    #[error("collective world must not be empty")]
    EmptyWorld,
    /// The link's own rank is outside its world.
    #[error("rank {rank} is outside a world of {world}")]
    InvalidRank { rank: RankId, world: usize },
    /// The addressed peer is outside the world.
    #[error("rank {rank} cannot address peer {peer} in a world of {world}")]
    WrongPeer {
        rank: RankId,
        peer: RankId,
        world: usize,
    },
    /// The addressed peer is the link's own rank.
    #[error("rank {rank} cannot address itself as a peer")]
    SelfPeer { rank: RankId },
    /// The explicit dtype tag disagrees with the storage variant.
    #[error("tensor dtype tag {dtype:?} does not match data dtype {data:?}")]
    DtypeTagMismatch { dtype: DType, data: DType },
    /// The shape's element count disagrees with the storage length.
    #[error("shape {shape:?} describes {expected} elements but the data has {actual}")]
    NumelMismatch {
        shape: Vec<usize>,
        expected: usize,
        actual: usize,
    },
    /// The shape's checked element-count product overflowed `usize`.
    #[error("shape element count overflows usize")]
    ShapeOverflow,
    /// Two ranks disagree on the tensor dtype.
    #[error("rank {local_rank} has dtype {local:?} but peer {peer} has dtype {remote:?}")]
    DtypeMismatch {
        local_rank: RankId,
        peer: RankId,
        local: DType,
        remote: DType,
    },
    /// Two ranks disagree on the tensor shape.
    #[error("rank {local_rank} has shape {local:?} but peer {peer} has shape {remote:?}")]
    ShapeMismatch {
        local_rank: RankId,
        peer: RankId,
        local: Vec<usize>,
        remote: Vec<usize>,
    },
    /// Checked integer addition overflowed while reducing.
    #[error("checked arithmetic overflow in {dtype:?} at element {index}")]
    Overflow { dtype: DType, index: usize },
}

/// Sum every rank's tensor.
///
/// Each rank sends `local` to every other rank in ascending rank order, receives
/// from every other rank in ascending rank order, and combines the tensors in
/// ascending rank order (rank 0 first). Every received tensor must match
/// `local`'s dtype, then shape. `f32`/`f64` use ordinary `+=`; `i32`/`i64` use
/// checked addition and report [`CollectiveError::Overflow`] with the element
/// index of the first overflow. The result is bit-identical on every rank for
/// the same inputs and rank order.
pub fn all_reduce_sum<L: Link>(
    link: &mut L,
    local: &Tensor,
    timeout: Duration,
) -> CollectiveResult<Tensor> {
    validate_link(link)?;
    let rank = link.rank();
    let world = link.world();

    for peer in 0..world {
        if peer != rank {
            link.send(peer, local.clone())?;
        }
    }

    let mut received = Vec::with_capacity(world - 1);
    for peer in 0..world {
        if peer != rank {
            let tensor = link.recv(peer, timeout)?;
            require_same_layout(rank, peer, local, &tensor)?;
            received.push(tensor);
        }
    }

    let mut received = received.into_iter();
    let mut combined: Option<Tensor> = None;
    for peer in 0..world {
        let tensor = if peer == rank {
            local.clone()
        } else {
            received.next().ok_or(CollectiveError::Closed)?
        };
        match combined.as_mut() {
            Some(accumulator) => sum_into(accumulator, &tensor)?,
            None => combined = Some(tensor),
        }
    }
    combined.ok_or(CollectiveError::InvalidRank { rank, world })
}

/// Gather every rank's tensor into a `Vec` indexed by rank.
///
/// Each rank sends `local` to every other rank in ascending rank order, then
/// receives and stores tensors in ascending rank order, with `local` at
/// `link.rank()`. Every received tensor must match `local`'s dtype, then shape;
/// the returned vector always contains exactly `link.world()` tensors.
pub fn all_gather<L: Link>(
    link: &mut L,
    local: &Tensor,
    timeout: Duration,
) -> CollectiveResult<Vec<Tensor>> {
    validate_link(link)?;
    let rank = link.rank();
    let world = link.world();

    for peer in 0..world {
        if peer != rank {
            link.send(peer, local.clone())?;
        }
    }

    let mut gathered = Vec::with_capacity(world);
    for peer in 0..world {
        if peer == rank {
            gathered.push(local.clone());
        } else {
            let tensor = link.recv(peer, timeout)?;
            require_same_layout(rank, peer, local, &tensor)?;
            gathered.push(tensor);
        }
    }
    Ok(gathered)
}

/// Send `local` to `peer`, then receive the peer's tensor with `timeout`.
///
/// `peer` is validated against the world before anything is sent. The received
/// tensor must match `local`'s dtype, then shape.
pub fn send_recv<L: Link>(
    link: &mut L,
    peer: RankId,
    local: &Tensor,
    timeout: Duration,
) -> CollectiveResult<Tensor> {
    validate_link(link)?;
    link.check_peer(peer)?;
    let rank = link.rank();
    link.send(peer, local.clone())?;
    let remote = link.recv(peer, timeout)?;
    require_same_layout(rank, peer, local, &remote)?;
    Ok(remote)
}

fn validate_link<L: Link>(link: &L) -> CollectiveResult<()> {
    let rank = link.rank();
    let world = link.world();
    if rank >= world {
        return Err(CollectiveError::InvalidRank { rank, world });
    }
    Ok(())
}

fn checked_numel(shape: &[usize]) -> CollectiveResult<usize> {
    if shape.contains(&0) {
        return Ok(0);
    }
    shape.iter().try_fold(1usize, |elements, &dimension| {
        elements
            .checked_mul(dimension)
            .ok_or(CollectiveError::ShapeOverflow)
    })
}

fn require_same_layout(
    rank: RankId,
    peer: RankId,
    local: &Tensor,
    remote: &Tensor,
) -> CollectiveResult<()> {
    if remote.dtype() != local.dtype() {
        return Err(CollectiveError::DtypeMismatch {
            local_rank: rank,
            peer,
            local: local.dtype(),
            remote: remote.dtype(),
        });
    }
    if remote.shape() != local.shape() {
        return Err(CollectiveError::ShapeMismatch {
            local_rank: rank,
            peer,
            local: local.shape().to_vec(),
            remote: remote.shape().to_vec(),
        });
    }
    Ok(())
}

fn sum_into(accumulator: &mut Tensor, next: &Tensor) -> CollectiveResult<()> {
    let dtype = accumulator.dtype();
    match (&mut accumulator.data, &next.data) {
        (TensorData::F32(accumulator), TensorData::F32(next)) => {
            for (accumulated, value) in accumulator.iter_mut().zip(next) {
                *accumulated += *value;
            }
        }
        (TensorData::F64(accumulator), TensorData::F64(next)) => {
            for (accumulated, value) in accumulator.iter_mut().zip(next) {
                *accumulated += *value;
            }
        }
        (TensorData::I32(accumulator), TensorData::I32(next)) => {
            for (index, (accumulated, value)) in accumulator.iter_mut().zip(next).enumerate() {
                *accumulated =
                    (*accumulated)
                        .checked_add(*value)
                        .ok_or(CollectiveError::Overflow {
                            dtype: DType::I32,
                            index,
                        })?;
            }
        }
        (TensorData::I64(accumulator), TensorData::I64(next)) => {
            for (index, (accumulated, value)) in accumulator.iter_mut().zip(next).enumerate() {
                *accumulated =
                    (*accumulated)
                        .checked_add(*value)
                        .ok_or(CollectiveError::Overflow {
                            dtype: DType::I64,
                            index,
                        })?;
            }
        }
        _ => {
            return Err(CollectiveError::DtypeTagMismatch {
                dtype,
                data: next.dtype(),
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::thread::JoinHandle;

    const TIMEOUT: Duration = Duration::from_secs(2);

    fn join_ranks<T: Send + 'static>(
        handles: Vec<JoinHandle<(RankId, CollectiveResult<T>)>>,
    ) -> Vec<(RankId, CollectiveResult<T>)> {
        handles
            .into_iter()
            .map(|handle| handle.join().expect("rank thread must not panic"))
            .collect()
    }

    fn run_world<L, T, F>(links: Vec<L>, op: F) -> Vec<(RankId, CollectiveResult<T>)>
    where
        L: Link + 'static,
        T: Send + 'static,
        F: Fn(RankId, &mut L) -> CollectiveResult<T> + Send + Sync + 'static,
    {
        let op = Arc::new(op);
        let handles = links
            .into_iter()
            .map(|mut link| {
                let op = Arc::clone(&op);
                std::thread::spawn(move || {
                    let op = op.as_ref();
                    let rank = link.rank();
                    let result = op(rank, &mut link);
                    (rank, result)
                })
            })
            .collect::<Vec<_>>();
        join_ranks(handles)
    }

    fn f32_input(rank: RankId) -> Tensor {
        let base = rank as f32;
        Tensor::f32(
            vec![2, 2],
            vec![base + 0.5, 1.0 - base, -2.0 * base + 0.25, base + 3.25],
        )
        .expect("valid f32 tensor")
    }

    fn f64_input(rank: RankId) -> Tensor {
        let base = rank as f64;
        Tensor::f64(
            vec![3],
            vec![base + 0.125, 4.0 - base * 0.5, base * 2.0 - 0.75],
        )
        .expect("valid f64 tensor")
    }

    fn i32_input(rank: RankId) -> Tensor {
        let base = rank as i32;
        Tensor::i32(vec![2, 2], vec![base, base + 1, -base, 10 - base]).expect("valid i32 tensor")
    }

    fn reference_sum(tensors: &[Tensor]) -> Tensor {
        let first = tensors
            .first()
            .expect("reference needs at least one tensor");
        match first.dtype() {
            DType::F32 => {
                let TensorData::F32(seed) = first.data() else {
                    panic!("reference_sum expected f32 storage");
                };
                let mut elements = seed.clone();
                for tensor in &tensors[1..] {
                    if let TensorData::F32(values) = tensor.data() {
                        for (accumulated, value) in elements.iter_mut().zip(values) {
                            *accumulated += *value;
                        }
                    } else {
                        panic!("reference_sum expected f32 storage");
                    }
                }
                Tensor::f32(first.shape().to_vec(), elements).expect("valid f32 reference")
            }
            DType::F64 => {
                let TensorData::F64(seed) = first.data() else {
                    panic!("reference_sum expected f64 storage");
                };
                let mut elements = seed.clone();
                for tensor in &tensors[1..] {
                    if let TensorData::F64(values) = tensor.data() {
                        for (accumulated, value) in elements.iter_mut().zip(values) {
                            *accumulated += *value;
                        }
                    } else {
                        panic!("reference_sum expected f64 storage");
                    }
                }
                Tensor::f64(first.shape().to_vec(), elements).expect("valid f64 reference")
            }
            dtype => panic!("reference_sum does not support {}", dtype.name()),
        }
    }

    fn assert_peer_validation<L: Link>(links: Vec<L>) {
        for mut link in links {
            let rank = link.rank();
            let world = link.world();
            let tensor = f32_input(rank);
            let wrong = CollectiveError::WrongPeer {
                rank,
                peer: world,
                world,
            };
            let own = CollectiveError::SelfPeer { rank };

            assert_eq!(link.check_peer(world), Err(wrong.clone()));
            assert_eq!(link.send(world, tensor.clone()), Err(wrong.clone()));
            assert_eq!(link.recv(world, TIMEOUT), Err(wrong));

            assert_eq!(link.check_peer(rank), Err(own.clone()));
            assert_eq!(link.send(rank, tensor), Err(own.clone()));
            assert_eq!(link.recv(rank, TIMEOUT), Err(own));
        }
    }

    #[test]
    fn collective_tensor_construction_validates_metadata() {
        assert_eq!(
            Tensor::new(DType::F32, vec![2], TensorData::F64(vec![1.0, 2.0])),
            Err(CollectiveError::DtypeTagMismatch {
                dtype: DType::F32,
                data: DType::F64,
            })
        );
        assert_eq!(
            Tensor::new(DType::I32, vec![2, 2], TensorData::I32(vec![1, 2, 3])),
            Err(CollectiveError::NumelMismatch {
                shape: vec![2, 2],
                expected: 4,
                actual: 3,
            })
        );
        assert_eq!(
            Tensor::new(DType::F32, vec![usize::MAX, 2], TensorData::F32(Vec::new())),
            Err(CollectiveError::ShapeOverflow)
        );

        let scalar = Tensor::f32(Vec::new(), vec![2.5]).expect("scalar tensor");
        assert_eq!(scalar.dtype(), DType::F32);
        assert_eq!(scalar.shape(), &[] as &[usize]);
        assert_eq!(scalar.numel(), 1);
        assert_eq!(scalar.data(), &TensorData::F32(vec![2.5]));

        let empty = Tensor::i64(vec![0, 3], Vec::new()).expect("zero-element tensor");
        assert_eq!(empty.dtype(), DType::I64);
        assert_eq!(empty.shape(), &[0, 3]);
        assert_eq!(empty.numel(), 0);
        assert_eq!(empty.data().len(), 0);

        assert_eq!(DType::F32.name(), "f32");
        assert_eq!(DType::F64.name(), "f64");
        assert_eq!(DType::I32.name(), "i32");
        assert_eq!(DType::I64.name(), "i64");
        assert_eq!(TensorData::I32(vec![1, 2, 3]).len(), 3);
    }

    #[test]
    fn collective_world_construction_validates_empty_and_single_rank() {
        assert_eq!(
            RingLink::new_world(0).unwrap_err(),
            CollectiveError::EmptyWorld
        );
        assert_eq!(
            LocalRef::new_world(0).unwrap_err(),
            CollectiveError::EmptyWorld
        );

        let ring = RingLink::new_world(1).expect("single-rank ring world");
        assert_eq!(ring.len(), 1);
        assert_eq!(ring[0].rank(), 0);
        assert_eq!(ring[0].world(), 1);

        let local = LocalRef::new_world(1).expect("single-rank local world");
        assert_eq!(local.len(), 1);
        assert_eq!(local[0].rank(), 0);
        assert_eq!(local[0].world(), 1);
    }

    #[test]
    fn collective_single_rank_world_returns_the_local_tensor() {
        let local = f32_input(0);
        let mut ring = RingLink::new_world(1)
            .expect("single-rank ring world")
            .remove(0);
        assert_eq!(
            all_reduce_sum(&mut ring, &local, TIMEOUT),
            Ok(local.clone())
        );
        assert_eq!(
            all_gather(&mut ring, &local, TIMEOUT),
            Ok(vec![local.clone()])
        );

        let mut local_ref = LocalRef::new_world(1)
            .expect("single-rank local world")
            .remove(0);
        assert_eq!(
            all_reduce_sum(&mut local_ref, &local, TIMEOUT),
            Ok(local.clone())
        );
        assert_eq!(
            all_gather(&mut local_ref, &local, TIMEOUT),
            Ok(vec![local.clone()])
        );
    }

    #[test]
    fn collective_all_reduce_sum_two_rank_ring_f32_matches_reference() {
        let world = 2;
        let results = run_world(
            RingLink::new_world(world).expect("ring world"),
            |rank, link| {
                let local = f32_input(rank);
                all_reduce_sum(link, &local, TIMEOUT)
            },
        );

        let inputs: Vec<Tensor> = (0..world).map(f32_input).collect();
        let expected = reference_sum(&inputs);
        assert_eq!(results.len(), world);
        for (rank, result) in &results {
            assert_eq!(
                result.as_ref().expect("all_reduce must succeed"),
                &expected,
                "rank {rank} must reduce in rank order"
            );
        }

        let first = results[0].1.as_ref().expect("first result");
        for (rank, result) in &results[1..] {
            assert_eq!(
                result.as_ref().expect("result"),
                first,
                "rank {rank} differs from rank 0"
            );
        }
    }

    #[test]
    fn collective_all_reduce_sum_four_rank_ring_f64_is_identical_everywhere() {
        let world = 4;
        let results = run_world(
            RingLink::new_world(world).expect("ring world"),
            |rank, link| {
                let local = f64_input(rank);
                all_reduce_sum(link, &local, TIMEOUT)
            },
        );

        let inputs: Vec<Tensor> = (0..world).map(f64_input).collect();
        let expected = reference_sum(&inputs);
        assert_eq!(results.len(), world);
        let mut tensors = Vec::with_capacity(world);
        for (rank, result) in results {
            let tensor = result.expect("all_reduce must succeed");
            assert_eq!(tensor, expected, "rank {rank} must reduce in rank order");
            tensors.push(tensor);
        }
        for tensor in &tensors[1..] {
            assert_eq!(
                tensor, &tensors[0],
                "every rank must return the same tensor"
            );
        }
    }

    #[test]
    fn collective_all_reduce_sum_reduction_order_is_rank_ascending() {
        // In f32, 1e16 + -1e16 is 0, so ascending reduces to 1.0 while
        // descending reduces 1 + -1e16 to -1e16 and then to 0.0.
        let world = 3;
        let results = run_world(
            RingLink::new_world(world).expect("ring world"),
            |rank, link| {
                let value = match rank {
                    0 => 1.0e16,
                    1 => -1.0e16,
                    _ => 1.0,
                };
                let local = Tensor::f32(vec![1], vec![value]).expect("order fixture");
                all_reduce_sum(link, &local, TIMEOUT)
            },
        );

        let inputs: Vec<Tensor> = [1.0e16f32, -1.0e16, 1.0]
            .into_iter()
            .map(|value| Tensor::f32(vec![1], vec![value]).expect("order fixture"))
            .collect();
        let expected = reference_sum(&inputs);
        assert_eq!(expected, Tensor::f32(vec![1], vec![1.0]).expect("1.0"));

        assert_eq!(results.len(), world);
        for (rank, result) in results {
            assert_eq!(
                result.expect("all_reduce must succeed"),
                expected,
                "rank {rank} must combine in ascending rank order"
            );
        }
    }

    #[test]
    fn collective_all_gather_three_rank_ring_returns_rank_order() {
        let world = 3;
        let results = run_world(
            RingLink::new_world(world).expect("ring world"),
            |rank, link| {
                let local = i32_input(rank);
                all_gather(link, &local, TIMEOUT)
            },
        );

        let expected: Vec<Tensor> = (0..world).map(i32_input).collect();
        assert_eq!(results.len(), world);
        for (rank, result) in results {
            let gathered = result.expect("all_gather must succeed");
            assert_eq!(gathered.len(), world);
            assert_eq!(
                gathered, expected,
                "rank {rank} must gather tensors in rank order"
            );
        }
    }

    #[test]
    fn collective_local_ref_matches_ring_link_all_reduce() {
        let world = 4;
        let ring = run_world(
            RingLink::new_world(world).expect("ring world"),
            |rank, link| {
                let local = f32_input(rank);
                all_reduce_sum(link, &local, TIMEOUT)
            },
        );
        let local_ref = run_world(
            LocalRef::new_world(world).expect("local world"),
            |rank, link| {
                let local = f32_input(rank);
                all_reduce_sum(link, &local, TIMEOUT)
            },
        );
        assert_eq!(ring, local_ref, "RingLink and LocalRef must agree");

        let inputs: Vec<Tensor> = (0..world).map(f32_input).collect();
        let expected = reference_sum(&inputs);
        for (rank, result) in ring {
            assert_eq!(
                result.expect("all_reduce must succeed"),
                expected,
                "rank {rank} must match the rank-ordered reference"
            );
        }
    }

    #[test]
    fn collective_all_reduce_sum_dtype_mismatch_is_typed_on_every_rank() {
        let started = Instant::now();
        let results = run_world(RingLink::new_world(2).expect("ring world"), |rank, link| {
            let local = if rank == 0 {
                Tensor::f32(vec![2], vec![1.0, 2.0]).expect("f32 tensor")
            } else {
                Tensor::f64(vec![2], vec![1.0, 2.0]).expect("f64 tensor")
            };
            all_reduce_sum(link, &local, TIMEOUT)
        });

        assert_eq!(results.len(), 2);
        for (rank, result) in results {
            let (peer, local, remote) = if rank == 0 {
                (1, DType::F32, DType::F64)
            } else {
                (0, DType::F64, DType::F32)
            };
            assert_eq!(
                result,
                Err(CollectiveError::DtypeMismatch {
                    local_rank: rank,
                    peer,
                    local,
                    remote,
                }),
                "rank {rank}"
            );
        }
        assert!(
            started.elapsed() < TIMEOUT,
            "dtype refusal must not wait for the recv timeout"
        );
    }

    #[test]
    fn collective_all_reduce_sum_shape_mismatch_is_typed_on_every_rank() {
        let started = Instant::now();
        let results = run_world(RingLink::new_world(2).expect("ring world"), |rank, link| {
            let local = if rank == 0 {
                Tensor::f32(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]).expect("rank zero tensor")
            } else {
                Tensor::f32(vec![4], vec![1.0, 2.0, 3.0, 4.0]).expect("rank one tensor")
            };
            all_reduce_sum(link, &local, TIMEOUT)
        });

        assert_eq!(results.len(), 2);
        for (rank, result) in results {
            let (peer, local, remote) = if rank == 0 {
                (1, vec![2, 2], vec![4])
            } else {
                (0, vec![4], vec![2, 2])
            };
            assert_eq!(
                result,
                Err(CollectiveError::ShapeMismatch {
                    local_rank: rank,
                    peer,
                    local,
                    remote,
                }),
                "rank {rank}"
            );
        }
        assert!(
            started.elapsed() < TIMEOUT,
            "shape refusal must not wait for the recv timeout"
        );
    }

    #[test]
    fn collective_wrong_peer_and_self_peer_are_typed_for_both_links() {
        assert_peer_validation(RingLink::new_world(2).expect("ring world"));
        assert_peer_validation(LocalRef::new_world(2).expect("local world"));
    }

    #[test]
    fn collective_closed_ring_link_fails_fast() {
        let mut links = RingLink::new_world(2).expect("ring world");
        let mut rank_zero = links.remove(0);
        drop(links);

        let started = Instant::now();
        let sent = rank_zero.send(1, f32_input(0));
        assert_eq!(sent, Err(CollectiveError::Closed));
        assert!(
            started.elapsed() < Duration::from_millis(500),
            "closed send must not block"
        );

        let started = Instant::now();
        let received = rank_zero.recv(1, TIMEOUT);
        assert_eq!(received, Err(CollectiveError::Closed));
        assert!(
            started.elapsed() < Duration::from_millis(500),
            "closed recv must report Closed instead of waiting for the timeout"
        );

        let started = Instant::now();
        let local = f32_input(0);
        let reduced = all_reduce_sum(&mut rank_zero, &local, TIMEOUT);
        assert_eq!(reduced, Err(CollectiveError::Closed));
        assert!(
            started.elapsed() < Duration::from_millis(500),
            "closed collective must not block"
        );
    }

    #[test]
    fn collective_ring_link_recv_timeout_is_bounded() {
        let mut links = RingLink::new_world(2).expect("ring world");
        let mut rank_zero = links.remove(0);
        let _rank_one = links.remove(0);

        let timeout = Duration::from_millis(25);
        let started = Instant::now();
        let received = rank_zero.recv(1, timeout);
        assert_eq!(received, Err(CollectiveError::Timeout(timeout)));
        assert!(
            started.elapsed() < Duration::from_millis(500),
            "recv timeout must be bounded"
        );
    }

    #[test]
    fn collective_local_ref_recv_timeout_is_bounded() {
        let mut links = LocalRef::new_world(2).expect("local world");
        let mut rank_zero = links.remove(0);
        let _rank_one = links.remove(0);

        assert_eq!(
            rank_zero.recv(1, Duration::ZERO),
            Err(CollectiveError::Timeout(Duration::ZERO)),
            "a zero timeout must not underflow the remaining-time calculation"
        );

        let timeout = Duration::from_millis(25);
        let started = Instant::now();
        let received = rank_zero.recv(1, timeout);
        assert_eq!(received, Err(CollectiveError::Timeout(timeout)));
        assert!(
            started.elapsed() < Duration::from_millis(500),
            "LocalRef recv timeout must be bounded"
        );
    }

    #[test]
    fn collective_closed_local_ref_fails_fast_after_queued_delivery() {
        let mut links = LocalRef::new_world(2).expect("local world");
        let mut rank_zero = links.remove(0);
        let mut rank_one = links.remove(0);
        let queued = f32_input(1);
        rank_one.send(0, queued.clone()).expect("queue one tensor");
        drop(rank_one);

        assert_eq!(
            rank_zero.recv(1, TIMEOUT),
            Ok(queued),
            "a tensor queued before the drop must still be delivered"
        );

        let started = Instant::now();
        assert_eq!(rank_zero.recv(1, TIMEOUT), Err(CollectiveError::Closed));
        assert_eq!(
            rank_zero.send(1, f32_input(0)),
            Err(CollectiveError::Closed)
        );
        let reduced = all_reduce_sum(&mut rank_zero, &f32_input(0), TIMEOUT);
        assert_eq!(reduced, Err(CollectiveError::Closed));
        assert!(
            started.elapsed() < Duration::from_millis(500),
            "closed LocalRef operations must not block"
        );
    }

    #[test]
    fn collective_local_ref_drop_wakes_a_waiting_receiver() {
        let mut links = LocalRef::new_world(2).expect("local world");
        let mut rank_zero = links.remove(0);
        let rank_one = links.remove(0);

        let handle = std::thread::spawn(move || rank_zero.recv(1, TIMEOUT));
        std::thread::sleep(Duration::from_millis(25));

        let started = Instant::now();
        drop(rank_one);
        assert_eq!(
            handle.join().expect("receiver thread must not panic"),
            Err(CollectiveError::Closed)
        );
        assert!(
            started.elapsed() < Duration::from_millis(500),
            "drop must wake a waiting recv instead of waiting out its timeout"
        );
    }

    #[test]
    fn collective_send_recv_round_trips_between_two_ranks() {
        let world = 2;
        let results = run_world(
            RingLink::new_world(world).expect("ring world"),
            move |rank, link| {
                let local = f32_input(rank);
                send_recv(link, world - 1 - rank, &local, TIMEOUT)
            },
        );

        assert_eq!(results.len(), world);
        for (rank, result) in results {
            let received = result.expect("send_recv must succeed");
            assert_eq!(
                received,
                f32_input(world - 1 - rank),
                "rank {rank} received the wrong tensor"
            );
        }
    }

    #[test]
    fn collective_send_recv_shape_mismatch_is_typed() {
        let results = run_world(RingLink::new_world(2).expect("ring world"), |rank, link| {
            let local = if rank == 0 {
                Tensor::f32(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]).expect("rank zero tensor")
            } else {
                Tensor::f32(vec![4], vec![1.0, 2.0, 3.0, 4.0]).expect("rank one tensor")
            };
            send_recv(link, 1 - rank, &local, TIMEOUT)
        });

        assert_eq!(results.len(), 2);
        for (rank, result) in results {
            let (peer, local, remote) = if rank == 0 {
                (1, vec![2, 2], vec![4])
            } else {
                (0, vec![4], vec![2, 2])
            };
            assert_eq!(
                result,
                Err(CollectiveError::ShapeMismatch {
                    local_rank: rank,
                    peer,
                    local,
                    remote,
                }),
                "rank {rank}"
            );
        }
    }

    #[test]
    fn collective_all_reduce_sum_four_rank_local_ref_is_rank_ordered_everywhere() {
        let world = 4;
        let results = run_world(
            LocalRef::new_world(world).expect("local world"),
            |rank, link| {
                let local = f32_input(rank);
                all_reduce_sum(link, &local, TIMEOUT)
            },
        );

        let inputs: Vec<Tensor> = (0..world).map(f32_input).collect();
        for (rank, tensor) in inputs.iter().enumerate() {
            for (other, peer) in inputs.iter().enumerate().skip(rank + 1) {
                assert_ne!(
                    tensor, peer,
                    "ranks {rank} and {other} must contribute distinct values"
                );
            }
        }
        // Explicit rank-ascending sum of the four per-rank contributions:
        // element-wise sums of [r + 0.5, 1 - r, -2r + 0.25, r + 3.25].
        let expected = Tensor::f32(vec![2, 2], vec![8.0, -2.0, -11.0, 19.0])
            .expect("explicit rank-ordered sum");
        assert_eq!(reference_sum(&inputs), expected);

        assert_eq!(results.len(), world);
        let mut tensors = Vec::with_capacity(world);
        for (rank, result) in results {
            let tensor = result.expect("all_reduce must succeed");
            assert_eq!(
                tensor, expected,
                "rank {rank} must reduce to the rank-ordered sum"
            );
            tensors.push(tensor);
        }
        for (rank, tensor) in tensors.iter().enumerate().skip(1) {
            assert_eq!(
                tensor, &tensors[0],
                "rank {rank} must observe the same sum as rank 0"
            );
        }
    }

    #[test]
    fn collective_all_gather_four_rank_local_ref_returns_rank_order() {
        let world = 4;
        let results = run_world(
            LocalRef::new_world(world).expect("local world"),
            |rank, link| all_gather(link, &i32_input(rank), TIMEOUT),
        );

        let expected: Vec<Tensor> = (0..world).map(i32_input).collect();
        assert_eq!(results.len(), world);
        for (rank, result) in results {
            let gathered = result.expect("all_gather must succeed");
            assert_eq!(gathered.len(), world);
            assert_eq!(
                gathered, expected,
                "rank {rank} must gather tensors in rank order"
            );
            assert_eq!(
                gathered[rank],
                i32_input(rank),
                "rank {rank} must find its own tensor at index {rank}"
            );
        }
    }

    #[test]
    fn collective_all_gather_four_rank_ring_returns_rank_order() {
        let world = 4;
        let results = run_world(
            RingLink::new_world(world).expect("ring world"),
            |rank, link| all_gather(link, &f32_input(rank), TIMEOUT),
        );

        let expected: Vec<Tensor> = (0..world).map(f32_input).collect();
        assert_eq!(results.len(), world);
        for (rank, result) in results {
            let gathered = result.expect("all_gather must succeed");
            assert_eq!(gathered.len(), world);
            assert_eq!(
                gathered, expected,
                "rank {rank} must gather tensors in rank order"
            );
            assert_eq!(
                gathered[rank],
                f32_input(rank),
                "rank {rank} must find its own tensor at index {rank}"
            );
        }
    }

    #[test]
    fn collective_all_reduce_four_rank_dtype_mismatch_is_typed_on_every_rank() {
        // Rank 2 contributes f64 while everyone else contributes f32. Every rank
        // must report the typed refusal naming the peer that disagrees; the
        // barrier keeps all links alive so no rank can fail with `Closed`
        // because a peer finished and dropped its endpoint first.
        let world = 4;
        let barrier = Arc::new(std::sync::Barrier::new(world));
        let started = Instant::now();
        let handles = LocalRef::new_world(world)
            .expect("local world")
            .into_iter()
            .map(|mut link| {
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    let rank = link.rank();
                    let local = if rank == 2 {
                        Tensor::f64(vec![2], vec![1.0, 2.0]).expect("f64 tensor")
                    } else {
                        Tensor::f32(vec![2], vec![1.0, 2.0]).expect("f32 tensor")
                    };
                    let result = all_reduce_sum(&mut link, &local, TIMEOUT);
                    barrier.wait();
                    (rank, result)
                })
            })
            .collect::<Vec<_>>();

        let results = join_ranks(handles);
        assert_eq!(results.len(), world);
        for (rank, result) in results {
            let (peer, local, remote) = if rank == 2 {
                (0, DType::F64, DType::F32)
            } else {
                (2, DType::F32, DType::F64)
            };
            assert_eq!(
                result,
                Err(CollectiveError::DtypeMismatch {
                    local_rank: rank,
                    peer,
                    local,
                    remote,
                }),
                "rank {rank}"
            );
        }
        assert!(
            started.elapsed() < TIMEOUT,
            "dtype refusal must not wait out the recv timeout"
        );
    }

    #[test]
    fn collective_all_reduce_sum_integer_overflow_is_typed_on_every_rank() {
        for dtype in [DType::I32, DType::I64] {
            let results = run_world(
                RingLink::new_world(2).expect("ring world"),
                move |rank, link| {
                    let local = match dtype {
                        DType::I32 => Tensor::i32(
                            vec![2],
                            if rank == 0 {
                                vec![i32::MAX, 0]
                            } else {
                                vec![1, 0]
                            },
                        )
                        .expect("i32 tensor"),
                        DType::I64 => Tensor::i64(
                            vec![2],
                            if rank == 0 {
                                vec![i64::MAX, 0]
                            } else {
                                vec![1, 0]
                            },
                        )
                        .expect("i64 tensor"),
                        _ => unreachable!("only integer dtypes are exercised here"),
                    };
                    all_reduce_sum(link, &local, TIMEOUT)
                },
            );

            assert_eq!(results.len(), 2);
            for (rank, result) in results {
                assert_eq!(
                    result,
                    Err(CollectiveError::Overflow { dtype, index: 0 }),
                    "rank {rank} dtype {}",
                    dtype.name()
                );
            }
        }
    }
}
