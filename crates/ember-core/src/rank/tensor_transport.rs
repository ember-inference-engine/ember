//! Bounded tensor frames over an already-established rendezvous link.
//!
//! [`send_tensor`] and [`recv_tensor`] move the existing [`Tensor`] values over a
//! [`PeerLink`] that already belongs to a [`RankLinks`]. This module never
//! binds, connects, accepts or handshakes a socket: the caller must have
//! completed [`Rendezvous::handshake`](crate::rank::transport::Rendezvous::handshake)
//! and hold the resulting link table before a tensor can cross.
//!
//! # Canonical frame
//!
//! One frame is a fixed header, the shape dimensions, then the payload. Every
//! multi-byte integer and every scalar is little-endian. The layout is:
//!
//! ```text
//! offset              size        field
//! 0                   8           magic, exactly b"EMBER-TF"
//! 8                   2           frame protocol version, u16 = 1
//! 10                  1           dtype tag, u8 (0=f32, 1=f64, 2=i32, 3=i64)
//! 11                  1           tensor rank, u8 (number of shape dimensions)
//! 12                  4           sender rank, u32
//! 16                  8           element count, u64 (the checked shape product)
//! 24                  8           payload length in bytes, u64
//! 32                  8 * rank    shape dimensions, each u64
//! 32 + 8 * rank       payload_len payload bytes, element-wise little-endian
//! ```
//!
//! A scalar tensor has rank 0 and one element: the header is followed
//! immediately by its payload. A shape containing zero has element count zero
//! and therefore a zero-length payload. `payload_len` must equal
//! `element count * dtype width` exactly; a declaration that is larger
//! (trailing payload bytes) or smaller (truncated payload) is refused before
//! any payload is allocated or read. A frame is self-delimiting: bytes after a
//! completed frame are the next frame on the link, and this module never skips
//! them silently.
//!
//! The frame version is independent of the rendezvous
//! [`PROTOCOL_VERSION`](crate::rank::transport::PROTOCOL_VERSION). A peer that
//! negotiated a link can still send an unsupported frame version or dtype, so
//! every frame carries and is checked for both.
//!
//! # Bounds and validation
//!
//! The caller supplies [`FrameLimits`], a hard cap on the complete on-wire frame
//! (header + shape + payload). [`TensorDescriptor`] validates the tensor rank,
//! the checked shape product, the checked payload width and the checked total
//! frame size before any byte is written. On receive, the header and shape are
//! parsed first; a declared frame over the cap is
//! [`FrameError::OversizedFrame`] before a payload buffer is reserved. Payload
//! buffers use `try_reserve_exact`, so an allocation failure is a typed
//! [`FrameError::AllocationFailed`] rather than a panic or an abort.
//!
//! The sender rank in the header is self-declared. It is compared with the
//! link's peer rank ([`FrameError::WrongPeer`]) and is **not** authentication:
//! the rendezvous handshake validates only the declared HELLO fields (world
//! size, protocol version, model id and rank) and does not authenticate
//! identity, and [`RankLinks`] is not an identity proof. This module adds no
//! authentication, no global failure barrier and no abort of a peer set.
//!
//! A send that fails after writing part of a frame leaves a partial frame on the
//! link, and a receive that refuses a declared frame leaves its unread bytes on
//! the link. The caller must discard that link; this module never skips bytes or
//! attempts to resynchronise a frame stream.
//!
//! # Deadline
//!
//! Each send or receive call computes one deadline from its caller-supplied
//! budget. Every individual read and write, including every retry after partial
//! progress, recomputes the remaining budget and installs it as the socket
//! timeout. A peer that trickles bytes therefore cannot extend a frame past the
//! deadline. Socket timeouts that were present before the call are restored when
//! it returns, including on error, so a caller's stream policy is unchanged
//! outside the operation. Operations on one link must be serialised by the
//! caller.
//!
//! # Non-claims
//!
//! This is a CPU-only data plane. It does not create a CUDA context, address,
//! peer mapping or stream, and it references no NCCL/RDMA symbol. The frame is
//! structural only: it has no checksum, signature or encryption, so payload
//! corruption is not detected and the sender-rank check is not authentication.
//! It is not wired into the collectives, any executor, `serve` or `infer`, and
//! it makes no throughput, bandwidth, latency, GPU or product-path claim.
//! Collectives still use their own [`Link`](crate::rank::collective::Link)
//! reference transports; this module is not one of them.

use crate::rank::collective::{DType, Tensor, TensorData};
use crate::rank::transport::{PeerLink, RankLinks};
use crate::rank::RankId;
use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};
use thiserror::Error;

/// Frame magic: the first eight bytes of every tensor frame.
pub const FRAME_MAGIC: [u8; 8] = *b"EMBER-TF";

/// Version of the tensor-frame encoding. This is separate from the rendezvous
/// hello [`PROTOCOL_VERSION`](crate::rank::transport::PROTOCOL_VERSION).
pub const FRAME_VERSION: u16 = 1;

/// Bytes in the fixed part of a frame header, before the shape dimensions.
pub const FRAME_HEADER_BYTES: usize = 32;

/// Maximum number of tensor dimensions a frame may carry. Bounding the rank
/// bounds the shape prefix and the size of the stack buffers used to parse it.
pub const MAX_FRAME_RANK: usize = 8;

/// Absolute cap on [`FrameLimits::max_frame_bytes`]. A caller may choose any
/// non-zero limit up to this value; the cap keeps one CPU-reference frame
/// bounded even if a caller passes an accidentally huge limit.
pub const MAX_FRAME_BYTES: usize = 1 << 30;

/// Bytes encoded per read/write chunk. A frame payload is streamed through a
/// stack buffer of this size, so a whole frame is never allocated twice.
const IO_CHUNK_BYTES: usize = 8 * 1024;

/// Smallest socket timeout installed for one read or write. A zero or
/// sub-microsecond `SO_RCVTIMEO`/`SO_SNDTIMEO` can truncate to a zero timeval,
/// which the kernel treats as "no timeout"; the floor keeps each syscall
/// bounded. The deadline is still checked before every call, so the overshoot is
/// at most this floor.
const MIN_IO_TIMEOUT: Duration = Duration::from_millis(1);

/// A caller-selected hard bound on one complete on-wire frame.
///
/// The bound covers the 32-byte header, the 8-byte-per-dimension shape prefix
/// and the payload. It is checked on send before any byte is written and on
/// receive before any payload allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameLimits {
    max_frame_bytes: usize,
}

impl FrameLimits {
    /// Create a limit of `max_frame_bytes` complete frame bytes.
    ///
    /// Zero is refused because no frame could ever fit, and a value above
    /// [`MAX_FRAME_BYTES`] is refused so one frame cannot silently become an
    /// unbounded allocation request.
    pub fn new(max_frame_bytes: usize) -> Result<Self, FrameError> {
        if max_frame_bytes == 0 {
            return Err(FrameError::InvalidConfig {
                reason: "frame byte limit must be non-zero",
            });
        }
        if max_frame_bytes > MAX_FRAME_BYTES {
            return Err(FrameError::InvalidConfig {
                reason: "frame byte limit exceeds MAX_FRAME_BYTES",
            });
        }
        Ok(Self { max_frame_bytes })
    }

    /// The complete frame-size cap in bytes.
    pub fn max_frame_bytes(self) -> usize {
        self.max_frame_bytes
    }
}

/// A validated dtype/shape pair used to declare or check a frame.
///
/// Construction checks the tensor rank, the checked shape product, the checked
/// payload width and the checked total frame size, so the accessors cannot
/// overflow. The descriptor does not own or reference the payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorDescriptor {
    dtype: DType,
    shape: [usize; MAX_FRAME_RANK],
    rank: u8,
    numel: usize,
    payload_bytes: usize,
    frame_bytes: usize,
}

impl TensorDescriptor {
    /// Build a descriptor, refusing an oversized rank, an overflowing shape
    /// product or an overflowing frame size.
    pub fn new(dtype: DType, shape: Vec<usize>) -> Result<Self, FrameError> {
        Self::from_slice(dtype, &shape)
    }

    fn from_slice(dtype: DType, shape: &[usize]) -> Result<Self, FrameError> {
        if shape.len() > MAX_FRAME_RANK {
            return Err(FrameError::RankTooLarge {
                rank: shape.len(),
                max: MAX_FRAME_RANK,
            });
        }
        let rank = u8::try_from(shape.len()).map_err(|_| FrameError::RankTooLarge {
            rank: shape.len(),
            max: MAX_FRAME_RANK,
        })?;
        let mut stored = [0usize; MAX_FRAME_RANK];
        let target = stored
            .get_mut(..shape.len())
            .ok_or(FrameError::RankTooLarge {
                rank: shape.len(),
                max: MAX_FRAME_RANK,
            })?;
        target.copy_from_slice(shape);
        let numel = checked_numel(shape)?;
        let payload_bytes = numel
            .checked_mul(dtype_width(dtype))
            .ok_or(FrameError::ShapeOverflow)?;
        let frame_bytes = FRAME_HEADER_BYTES
            .checked_add(
                shape
                    .len()
                    .checked_mul(8)
                    .ok_or(FrameError::FrameSizeOverflow)?,
            )
            .and_then(|prefix| prefix.checked_add(payload_bytes))
            .ok_or(FrameError::FrameSizeOverflow)?;
        Ok(Self {
            dtype,
            shape: stored,
            rank,
            numel,
            payload_bytes,
            frame_bytes,
        })
    }

    /// Build the descriptor of an existing tensor, after the same validation.
    pub fn from_tensor(tensor: &Tensor) -> Result<Self, FrameError> {
        let descriptor = Self::from_slice(tensor.dtype(), tensor.shape())?;
        if descriptor.numel() != tensor.numel() {
            return Err(FrameError::TensorInvalid {
                reason: "tensor element count disagrees with its shape".into(),
            });
        }
        Ok(descriptor)
    }

    /// The scalar type carried by the frame.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// The shape dimensions, in row-major order. Empty for a scalar.
    pub fn shape(&self) -> &[usize] {
        self.shape
            .get(..usize::from(self.rank))
            .unwrap_or(&self.shape[..0])
    }

    /// The checked number of elements.
    pub fn numel(&self) -> usize {
        self.numel
    }

    /// The checked payload length in bytes.
    pub fn payload_bytes(&self) -> usize {
        self.payload_bytes
    }

    /// The complete frame length in bytes: header + shape + payload.
    pub fn frame_bytes(&self) -> usize {
        self.frame_bytes
    }
}

/// Which part of a frame operation failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FramePhase {
    /// The fixed 32-byte header.
    Header,
    /// The shape-dimension prefix.
    Shape,
    /// The tensor payload.
    Payload,
}

/// Typed refusal from tensor-frame encoding, transport or validation.
///
/// Every malformed, oversized, mismatched, timed-out or closed path is one of
/// these variants. No payload length is trusted for allocation before a
/// limit check, and no path panics on peer-controlled input.
#[derive(Debug, Error)]
pub enum FrameError {
    /// A local configuration value cannot be used for a frame operation.
    #[error("invalid tensor-frame configuration: {reason}")]
    InvalidConfig { reason: &'static str },
    /// The fixed header does not start with [`FRAME_MAGIC`].
    #[error("tensor frame magic is not EMBER-TF")]
    BadMagic,
    /// The frame version is not [`FRAME_VERSION`].
    #[error("unsupported tensor-frame version {version}; this build supports {supported}")]
    UnsupportedVersion { version: u16, supported: u16 },
    /// The dtype tag is not one of the four defined tags.
    #[error("unsupported tensor-frame dtype tag {tag}")]
    UnsupportedDtype { tag: u8 },
    /// The wire tensor rank exceeds [`MAX_FRAME_RANK`].
    #[error("tensor rank {rank} exceeds the supported maximum {max}")]
    RankTooLarge { rank: usize, max: usize },
    /// A shape dimension does not fit this platform's `usize`.
    #[error("shape dimension {index} ({dim}) does not fit this platform")]
    DimensionTooLarge { index: usize, dim: u64 },
    /// A checked shape product or payload width overflowed `usize`.
    #[error("shape element count overflows usize")]
    ShapeOverflow,
    /// The complete header + shape + payload length overflowed `usize`.
    #[error("frame size overflows usize")]
    FrameSizeOverflow,
    /// The frame's sender rank does not match the link's declared peer rank.
    ///
    /// This is a descriptor check, not authentication: both values are
    /// self-declared.
    #[error("frame declares sender rank {sender} but the link peer is rank {peer}")]
    WrongPeer { sender: u32, peer: RankId },
    /// The requested peer is not in this rank's link table.
    #[error("rank {rank} has no link to peer {peer} in a world of {world}")]
    UnknownPeer {
        rank: RankId,
        peer: RankId,
        world: usize,
    },
    /// The caller addressed its own rank.
    #[error("rank {rank} cannot transfer a tensor to itself")]
    SelfPeer { rank: RankId },
    /// The declared complete frame exceeds the caller's hard byte bound.
    #[error("frame needs {declared} bytes but the limit is {limit}")]
    OversizedFrame { declared: usize, limit: usize },
    /// A bounded payload allocation was refused by the allocator.
    #[error("cannot allocate {bytes} bytes for the frame payload")]
    AllocationFailed { bytes: usize },
    /// The shape product does not equal the declared element count.
    #[error("shape {shape:?} describes {shape_numel} elements but the frame declares {declared}")]
    NumelMismatch {
        shape: Vec<usize>,
        shape_numel: usize,
        declared: u64,
    },
    /// The declared payload length is not exactly `numel * dtype width`.
    ///
    /// A larger declaration is trailing payload bytes; a smaller declaration is
    /// a truncated payload. A length that is not a whole number of scalar
    /// elements also lands here.
    #[error("payload length {declared} does not match {expected} bytes for {dtype:?} x {numel}")]
    PayloadLengthMismatch {
        dtype: DType,
        numel: usize,
        declared: u64,
        expected: u64,
    },
    /// The frame dtype differs from the caller's expected descriptor.
    #[error("expected dtype {expected:?} but the frame declares {actual:?}")]
    DtypeMismatch { expected: DType, actual: DType },
    /// The frame shape differs from the caller's expected descriptor.
    #[error("expected shape {expected:?} but the frame declares {actual:?}")]
    ShapeMismatch {
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    /// The peer closed after part of a frame had been read.
    #[error("frame truncated: read {received} of {expected} bytes")]
    Truncated { expected: usize, received: usize },
    /// A structural frame field is invalid for a reason not covered above.
    #[error("malformed tensor frame: {reason}")]
    Malformed { reason: &'static str },
    /// A decoded tensor failed the collective type's own invariant checks.
    #[error("decoded tensor is invalid: {reason}")]
    TensorInvalid { reason: String },
    /// The frame operation did not finish within its one deadline.
    #[error("tensor frame {peer} {phase:?} timed out after {budget:?}")]
    Timeout {
        peer: RankId,
        phase: FramePhase,
        budget: Duration,
    },
    /// The link was closed before or during the frame operation.
    #[error("link to peer {peer} closed during frame {phase:?}")]
    Closed { peer: RankId, phase: FramePhase },
    /// A non-timeout, non-close socket error occurred.
    #[error("io error on link to peer {peer} during frame {phase:?}: {source}")]
    Io {
        peer: RankId,
        phase: FramePhase,
        #[source]
        source: io::Error,
    },
}

/// Send `tensor` to `peer` over this rank's established [`RankLinks`].
///
/// The tensor is encoded with the canonical frame layout, preflighted against
/// `limits` before any byte is written, and streamed through a fixed stack
/// buffer. `budget` is one deadline for the whole frame; partial writes
/// recompute the remaining budget. The peer is addressed through `links`, so a
/// missing peer, the caller itself, or a rank outside the world is a typed
/// refusal before the socket is touched.
pub fn send_tensor(
    links: &RankLinks,
    peer: RankId,
    tensor: &Tensor,
    limits: FrameLimits,
    budget: Duration,
) -> Result<(), FrameError> {
    let link = link_for(links, peer)?;
    let descriptor = TensorDescriptor::from_tensor(tensor)?;
    if descriptor.frame_bytes() > limits.max_frame_bytes() {
        return Err(FrameError::OversizedFrame {
            declared: descriptor.frame_bytes(),
            limit: limits.max_frame_bytes(),
        });
    }
    let header = FrameHeader::from_descriptor(&descriptor, links.rank())?;
    let deadline = Deadline::new(budget)?;
    let _restore = TimeoutRestore::capture(link.stream());

    write_frame_header(link.stream(), &header, &descriptor, peer, &deadline)?;
    write_frame_payload(link.stream(), tensor.data(), &descriptor, peer, &deadline)?;
    Ok(())
}

/// Receive one tensor from `peer` over this rank's established [`RankLinks`].
///
/// `expected` is the caller's optional descriptor check: when present, the
/// frame's dtype is compared first, then its shape. The declared frame is
/// checked against `limits` before any payload allocation, and the payload
/// length must match the dtype and element count exactly. `budget` is one
/// deadline for the whole frame; a trickling peer cannot extend it.
pub fn recv_tensor(
    links: &RankLinks,
    peer: RankId,
    limits: FrameLimits,
    expected: Option<&TensorDescriptor>,
    budget: Duration,
) -> Result<Tensor, FrameError> {
    let link = link_for(links, peer)?;
    let deadline = Deadline::new(budget)?;
    let _restore = TimeoutRestore::capture(link.stream());

    let mut header_bytes = [0u8; FRAME_HEADER_BYTES];
    read_exact_frame(
        link.stream(),
        &mut header_bytes,
        peer,
        FramePhase::Header,
        &deadline,
        true,
    )?;
    let header = FrameHeader::decode(&header_bytes)?;

    if usize::try_from(header.sender).ok() != Some(peer) {
        return Err(FrameError::WrongPeer {
            sender: header.sender,
            peer,
        });
    }

    let mut shape_bytes = [0u8; MAX_FRAME_RANK * 8];
    let ndim = header.ndim as usize;
    let shape_len = ndim.checked_mul(8).ok_or(FrameError::FrameSizeOverflow)?;
    read_exact_frame(
        link.stream(),
        &mut shape_bytes[..shape_len],
        peer,
        FramePhase::Shape,
        &deadline,
        false,
    )?;
    let (shape, shape_rank) = decode_shape(&shape_bytes[..shape_len], ndim)?;
    let descriptor = TensorDescriptor::from_slice(header.dtype, &shape[..shape_rank])?;

    let declared_numel =
        u64::try_from(descriptor.numel()).map_err(|_| FrameError::FrameSizeOverflow)?;
    if declared_numel != header.numel {
        return Err(FrameError::NumelMismatch {
            shape: descriptor.shape().to_vec(),
            shape_numel: descriptor.numel(),
            declared: header.numel,
        });
    }
    let expected_payload =
        u64::try_from(descriptor.payload_bytes()).map_err(|_| FrameError::FrameSizeOverflow)?;
    if header.payload_len != expected_payload {
        return Err(FrameError::PayloadLengthMismatch {
            dtype: descriptor.dtype(),
            numel: descriptor.numel(),
            declared: header.payload_len,
            expected: expected_payload,
        });
    }
    if descriptor.frame_bytes() > limits.max_frame_bytes() {
        return Err(FrameError::OversizedFrame {
            declared: descriptor.frame_bytes(),
            limit: limits.max_frame_bytes(),
        });
    }
    check_expected(&descriptor, expected)?;

    read_frame_payload(link.stream(), &descriptor, peer, &deadline)
}

/// Resolve the peer link, refusing self-addressing and absent peers.
fn link_for(links: &RankLinks, peer: RankId) -> Result<&PeerLink, FrameError> {
    if peer == links.rank() {
        return Err(FrameError::SelfPeer { rank: links.rank() });
    }
    links.peer(peer).ok_or(FrameError::UnknownPeer {
        rank: links.rank(),
        peer,
        world: links.world_size(),
    })
}

fn check_expected(
    descriptor: &TensorDescriptor,
    expected: Option<&TensorDescriptor>,
) -> Result<(), FrameError> {
    if let Some(expected) = expected {
        if expected.dtype() != descriptor.dtype() {
            return Err(FrameError::DtypeMismatch {
                expected: expected.dtype(),
                actual: descriptor.dtype(),
            });
        }
        if expected.shape() != descriptor.shape() {
            return Err(FrameError::ShapeMismatch {
                expected: expected.shape().to_vec(),
                actual: descriptor.shape().to_vec(),
            });
        }
    }
    Ok(())
}

/// The fixed portion of one frame header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FrameHeader {
    version: u16,
    dtype: DType,
    ndim: u8,
    sender: u32,
    numel: u64,
    payload_len: u64,
}

impl FrameHeader {
    fn from_descriptor(descriptor: &TensorDescriptor, sender: RankId) -> Result<Self, FrameError> {
        let sender = u32::try_from(sender).map_err(|_| FrameError::InvalidConfig {
            reason: "sender rank does not fit the frame header",
        })?;
        let ndim =
            u8::try_from(descriptor.shape().len()).map_err(|_| FrameError::RankTooLarge {
                rank: descriptor.shape().len(),
                max: MAX_FRAME_RANK,
            })?;
        let numel = u64::try_from(descriptor.numel()).map_err(|_| FrameError::FrameSizeOverflow)?;
        let payload_len =
            u64::try_from(descriptor.payload_bytes()).map_err(|_| FrameError::FrameSizeOverflow)?;
        Ok(Self {
            version: FRAME_VERSION,
            dtype: descriptor.dtype(),
            ndim,
            sender,
            numel,
            payload_len,
        })
    }

    fn encode(&self) -> [u8; FRAME_HEADER_BYTES] {
        let mut out = [0u8; FRAME_HEADER_BYTES];
        out[..FRAME_MAGIC.len()].copy_from_slice(&FRAME_MAGIC);
        out[8..10].copy_from_slice(&self.version.to_le_bytes());
        out[10] = dtype_tag(self.dtype);
        out[11] = self.ndim;
        out[12..16].copy_from_slice(&self.sender.to_le_bytes());
        out[16..24].copy_from_slice(&self.numel.to_le_bytes());
        out[24..32].copy_from_slice(&self.payload_len.to_le_bytes());
        out
    }

    fn decode(bytes: &[u8; FRAME_HEADER_BYTES]) -> Result<Self, FrameError> {
        if bytes[..FRAME_MAGIC.len()] != FRAME_MAGIC[..] {
            return Err(FrameError::BadMagic);
        }
        let version = u16::from_le_bytes(fixed::<2>(&bytes[8..10])?);
        if version != FRAME_VERSION {
            return Err(FrameError::UnsupportedVersion {
                version,
                supported: FRAME_VERSION,
            });
        }
        let dtype = dtype_from_tag(bytes[10])?;
        let ndim = usize::from(bytes[11]);
        if ndim > MAX_FRAME_RANK {
            return Err(FrameError::RankTooLarge {
                rank: ndim,
                max: MAX_FRAME_RANK,
            });
        }
        let sender = u32::from_le_bytes(fixed::<4>(&bytes[12..16])?);
        let numel = u64::from_le_bytes(fixed::<8>(&bytes[16..24])?);
        let payload_len = u64::from_le_bytes(fixed::<8>(&bytes[24..32])?);
        Ok(Self {
            version,
            dtype,
            ndim: ndim as u8,
            sender,
            numel,
            payload_len,
        })
    }
}

fn encode_shape(descriptor: &TensorDescriptor, out: &mut [u8]) -> Result<usize, FrameError> {
    let needed = descriptor
        .shape()
        .len()
        .checked_mul(8)
        .ok_or(FrameError::FrameSizeOverflow)?;
    if out.len() < needed {
        return Err(FrameError::Malformed {
            reason: "shape buffer is smaller than the descriptor rank",
        });
    }
    for (index, &dim) in descriptor.shape().iter().enumerate() {
        let wire = u64::try_from(dim).map_err(|_| FrameError::Malformed {
            reason: "shape dimension does not fit the wire u64",
        })?;
        out[index * 8..index * 8 + 8].copy_from_slice(&wire.to_le_bytes());
    }
    Ok(needed)
}

fn decode_shape(bytes: &[u8], ndim: usize) -> Result<([usize; MAX_FRAME_RANK], usize), FrameError> {
    let needed = ndim.checked_mul(8).ok_or(FrameError::FrameSizeOverflow)?;
    if bytes.len() != needed {
        return Err(FrameError::Malformed {
            reason: "shape prefix has the wrong length",
        });
    }
    let mut shape = [0usize; MAX_FRAME_RANK];
    let target = shape.get_mut(..ndim).ok_or(FrameError::RankTooLarge {
        rank: ndim,
        max: MAX_FRAME_RANK,
    })?;
    for (index, slot) in target.iter_mut().enumerate() {
        let dim = u64::from_le_bytes(fixed::<8>(&bytes[index * 8..index * 8 + 8])?);
        *slot = usize::try_from(dim).map_err(|_| FrameError::DimensionTooLarge { index, dim })?;
    }
    Ok((shape, ndim))
}

fn write_frame_header(
    stream: &TcpStream,
    header: &FrameHeader,
    descriptor: &TensorDescriptor,
    peer: RankId,
    deadline: &Deadline,
) -> Result<(), FrameError> {
    let bytes = header.encode();
    write_all_frame(stream, &bytes, peer, FramePhase::Header, deadline)?;

    let mut shape = [0u8; MAX_FRAME_RANK * 8];
    let len = encode_shape(descriptor, &mut shape)?;
    write_all_frame(stream, &shape[..len], peer, FramePhase::Shape, deadline)?;
    Ok(())
}

fn write_frame_payload(
    stream: &TcpStream,
    data: &TensorData,
    descriptor: &TensorDescriptor,
    peer: RankId,
    deadline: &Deadline,
) -> Result<(), FrameError> {
    if data.dtype() != descriptor.dtype() {
        return Err(FrameError::DtypeMismatch {
            expected: descriptor.dtype(),
            actual: data.dtype(),
        });
    }
    let width = dtype_width(descriptor.dtype());
    let per_chunk = IO_CHUNK_BYTES / width;
    let mut encoded = [0u8; IO_CHUNK_BYTES];
    let mut index = 0usize;
    while index < descriptor.numel() {
        let elements = per_chunk.min(descriptor.numel() - index);
        let bytes = elements * width;
        encode_elements(data, index, elements, &mut encoded[..bytes])?;
        write_all_frame(
            stream,
            &encoded[..bytes],
            peer,
            FramePhase::Payload,
            deadline,
        )?;
        index += elements;
    }
    Ok(())
}

fn read_frame_payload(
    stream: &TcpStream,
    descriptor: &TensorDescriptor,
    peer: RankId,
    deadline: &Deadline,
) -> Result<Tensor, FrameError> {
    let mut data = allocate_tensor_data(descriptor)?;
    let width = dtype_width(descriptor.dtype());
    let per_chunk = IO_CHUNK_BYTES / width;
    let mut encoded = [0u8; IO_CHUNK_BYTES];
    let mut index = 0usize;
    while index < descriptor.numel() {
        let elements = per_chunk.min(descriptor.numel() - index);
        let bytes = elements * width;
        match read_exact_frame(
            stream,
            &mut encoded[..bytes],
            peer,
            FramePhase::Payload,
            deadline,
            false,
        ) {
            Ok(()) => {}
            Err(FrameError::Truncated { received, .. }) => {
                let prior = index
                    .checked_mul(width)
                    .ok_or(FrameError::FrameSizeOverflow)?;
                return Err(FrameError::Truncated {
                    expected: descriptor.payload_bytes(),
                    received: prior.saturating_add(received),
                });
            }
            Err(error) => return Err(error),
        }
        decode_elements(&mut data, elements, &encoded[..bytes])?;
        index += elements;
    }
    Tensor::new(descriptor.dtype(), descriptor.shape().to_vec(), data).map_err(|source| {
        FrameError::TensorInvalid {
            reason: source.to_string(),
        }
    })
}

fn allocate_tensor_data(descriptor: &TensorDescriptor) -> Result<TensorData, FrameError> {
    let numel = descriptor.numel();
    let bytes = descriptor.payload_bytes();
    macro_rules! allocate {
        ($variant:path, $ty:ty) => {{
            let mut values: Vec<$ty> = Vec::new();
            values
                .try_reserve_exact(numel)
                .map_err(|_| FrameError::AllocationFailed { bytes })?;
            Ok($variant(values))
        }};
    }
    match descriptor.dtype() {
        DType::F32 => allocate!(TensorData::F32, f32),
        DType::F64 => allocate!(TensorData::F64, f64),
        DType::I32 => allocate!(TensorData::I32, i32),
        DType::I64 => allocate!(TensorData::I64, i64),
    }
}

fn encode_elements(
    data: &TensorData,
    start: usize,
    count: usize,
    out: &mut [u8],
) -> Result<(), FrameError> {
    let width = dtype_width(data.dtype());
    let expected = count.checked_mul(width).ok_or(FrameError::ShapeOverflow)?;
    if out.len() != expected {
        return Err(FrameError::Malformed {
            reason: "payload chunk length disagrees with its element count",
        });
    }
    match data {
        TensorData::F32(values) => {
            let values =
                values
                    .get(start..start.saturating_add(count))
                    .ok_or(FrameError::Malformed {
                        reason: "tensor payload is shorter than its descriptor",
                    })?;
            for (chunk, value) in out.chunks_exact_mut(4).zip(values) {
                chunk.copy_from_slice(&value.to_le_bytes());
            }
        }
        TensorData::F64(values) => {
            let values =
                values
                    .get(start..start.saturating_add(count))
                    .ok_or(FrameError::Malformed {
                        reason: "tensor payload is shorter than its descriptor",
                    })?;
            for (chunk, value) in out.chunks_exact_mut(8).zip(values) {
                chunk.copy_from_slice(&value.to_le_bytes());
            }
        }
        TensorData::I32(values) => {
            let values =
                values
                    .get(start..start.saturating_add(count))
                    .ok_or(FrameError::Malformed {
                        reason: "tensor payload is shorter than its descriptor",
                    })?;
            for (chunk, value) in out.chunks_exact_mut(4).zip(values) {
                chunk.copy_from_slice(&value.to_le_bytes());
            }
        }
        TensorData::I64(values) => {
            let values =
                values
                    .get(start..start.saturating_add(count))
                    .ok_or(FrameError::Malformed {
                        reason: "tensor payload is shorter than its descriptor",
                    })?;
            for (chunk, value) in out.chunks_exact_mut(8).zip(values) {
                chunk.copy_from_slice(&value.to_le_bytes());
            }
        }
    }
    Ok(())
}

fn decode_elements(data: &mut TensorData, count: usize, bytes: &[u8]) -> Result<(), FrameError> {
    let width = dtype_width(data.dtype());
    let expected = count.checked_mul(width).ok_or(FrameError::ShapeOverflow)?;
    if bytes.len() != expected {
        return Err(FrameError::Malformed {
            reason: "payload chunk length disagrees with its element count",
        });
    }
    match data {
        TensorData::F32(values) => {
            for chunk in bytes.chunks_exact(4) {
                values.push(f32::from_le_bytes(fixed::<4>(chunk)?));
            }
        }
        TensorData::F64(values) => {
            for chunk in bytes.chunks_exact(8) {
                values.push(f64::from_le_bytes(fixed::<8>(chunk)?));
            }
        }
        TensorData::I32(values) => {
            for chunk in bytes.chunks_exact(4) {
                values.push(i32::from_le_bytes(fixed::<4>(chunk)?));
            }
        }
        TensorData::I64(values) => {
            for chunk in bytes.chunks_exact(8) {
                values.push(i64::from_le_bytes(fixed::<8>(chunk)?));
            }
        }
    }
    Ok(())
}

fn dtype_tag(dtype: DType) -> u8 {
    match dtype {
        DType::F32 => 0,
        DType::F64 => 1,
        DType::I32 => 2,
        DType::I64 => 3,
    }
}

fn dtype_from_tag(tag: u8) -> Result<DType, FrameError> {
    match tag {
        0 => Ok(DType::F32),
        1 => Ok(DType::F64),
        2 => Ok(DType::I32),
        3 => Ok(DType::I64),
        other => Err(FrameError::UnsupportedDtype { tag: other }),
    }
}

fn dtype_width(dtype: DType) -> usize {
    match dtype {
        DType::F32 | DType::I32 => 4,
        DType::F64 | DType::I64 => 8,
    }
}

fn checked_numel(shape: &[usize]) -> Result<usize, FrameError> {
    if shape.contains(&0) {
        return Ok(0);
    }
    shape.iter().try_fold(1usize, |elements, &dimension| {
        elements
            .checked_mul(dimension)
            .ok_or(FrameError::ShapeOverflow)
    })
}

fn fixed<const N: usize>(bytes: &[u8]) -> Result<[u8; N], FrameError> {
    <[u8; N]>::try_from(bytes).map_err(|_| FrameError::Malformed {
        reason: "fixed-width field has the wrong length",
    })
}

/// One deadline shared by every read and write of a single frame operation.
struct Deadline {
    end: Instant,
    budget: Duration,
}

impl Deadline {
    fn new(budget: Duration) -> Result<Self, FrameError> {
        #[cfg(test)]
        use super::test_clock as Instant;
        let end = Instant::now()
            .checked_add(budget)
            .ok_or(FrameError::InvalidConfig {
                reason: "frame timeout budget overflows the monotonic clock",
            })?;
        Ok(Self { end, budget })
    }

    fn remaining(&self, peer: RankId, phase: FramePhase) -> Result<Duration, FrameError> {
        #[cfg(test)]
        use super::test_clock as Instant;
        let remaining = self.end.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(FrameError::Timeout {
                peer,
                phase,
                budget: self.budget,
            });
        }
        Ok(remaining)
    }
}

/// Restore the link's prior socket timeouts when the frame operation returns.
struct TimeoutRestore<'a> {
    stream: &'a TcpStream,
    read: Option<Duration>,
    write: Option<Duration>,
}

impl<'a> TimeoutRestore<'a> {
    fn capture(stream: &'a TcpStream) -> Self {
        Self {
            stream,
            read: stream.read_timeout().ok().flatten(),
            write: stream.write_timeout().ok().flatten(),
        }
    }
}

impl Drop for TimeoutRestore<'_> {
    fn drop(&mut self) {
        let _ = self.stream.set_read_timeout(self.read);
        let _ = self.stream.set_write_timeout(self.write);
    }
}

fn read_exact_frame(
    mut stream: &TcpStream,
    buf: &mut [u8],
    peer: RankId,
    phase: FramePhase,
    deadline: &Deadline,
    empty_is_closed: bool,
) -> Result<(), FrameError> {
    let mut filled = 0usize;
    while filled < buf.len() {
        #[cfg(test)]
        super::test_clock::before_read(phase, filled);
        let remaining = deadline.remaining(peer, phase)?;
        stream
            .set_read_timeout(Some(remaining.max(MIN_IO_TIMEOUT)))
            .map_err(|source| FrameError::Io {
                peer,
                phase,
                source,
            })?;
        match stream.read(&mut buf[filled..]) {
            Ok(0) => {
                if filled == 0 && empty_is_closed {
                    return Err(FrameError::Closed { peer, phase });
                }
                return Err(FrameError::Truncated {
                    expected: buf.len(),
                    received: filled,
                });
            }
            Ok(read) => filled = filled.saturating_add(read),
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) if is_timeout(&error) => {
                #[cfg(test)]
                super::test_clock::assert_not_scripted("frame read");
                if error.kind() == io::ErrorKind::WouldBlock {
                    std::thread::sleep(remaining.min(MIN_IO_TIMEOUT));
                }
                // Recompute the one deadline; a spurious short timeout must not
                // reset the budget, and an exhausted deadline is typed.
                let _ = deadline.remaining(peer, phase)?;
            }
            Err(error) => return Err(closed_or_io(peer, phase, error)),
        }
    }
    Ok(())
}

fn write_all_frame(
    mut stream: &TcpStream,
    buf: &[u8],
    peer: RankId,
    phase: FramePhase,
    deadline: &Deadline,
) -> Result<(), FrameError> {
    let mut written = 0usize;
    while written < buf.len() {
        let remaining = deadline.remaining(peer, phase)?;
        stream
            .set_write_timeout(Some(remaining.max(MIN_IO_TIMEOUT)))
            .map_err(|source| FrameError::Io {
                peer,
                phase,
                source,
            })?;
        match stream.write(&buf[written..]) {
            Ok(0) => {
                return Err(FrameError::Closed { peer, phase });
            }
            Ok(wrote) => written = written.saturating_add(wrote),
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) if is_timeout(&error) => {
                #[cfg(test)]
                super::test_clock::assert_not_scripted("frame write");
                if error.kind() == io::ErrorKind::WouldBlock {
                    std::thread::sleep(remaining.min(MIN_IO_TIMEOUT));
                }
                let _ = deadline.remaining(peer, phase)?;
            }
            Err(error) => return Err(closed_or_io(peer, phase, error)),
        }
    }
    Ok(())
}

fn is_timeout(error: &io::Error) -> bool {
    matches!(
        error.kind(),
        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
    )
}

fn closed_or_io(peer: RankId, phase: FramePhase, error: io::Error) -> FrameError {
    match error.kind() {
        io::ErrorKind::UnexpectedEof
        | io::ErrorKind::ConnectionReset
        | io::ErrorKind::ConnectionAborted
        | io::ErrorKind::BrokenPipe
        | io::ErrorKind::NotConnected => FrameError::Closed { peer, phase },
        _ => FrameError::Io {
            peer,
            phase,
            source: error,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rank::transport::{
        RankEndpoint, RankTable, Rendezvous, RendezvousConfig, PROTOCOL_VERSION,
    };
    use std::thread;

    const FIXTURE_BUDGET: Duration = Duration::from_secs(2);

    /// A committed byte fixture for an f32 `[2]` tensor `[1.0, -2.5]` sent by
    /// rank 0. Changing the encoder, field order, width or endianness must break
    /// this array, so an accidental wire change cannot pass the suite.
    const WIRE_FIXTURE: [u8; 48] = [
        b'E', b'M', b'B', b'E', b'R', b'-', b'T', b'F', // magic
        0x01, 0x00, // version 1
        0x00, // dtype f32
        0x01, // tensor rank 1
        0x00, 0x00, 0x00, 0x00, // sender rank 0
        0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // numel 2
        0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // payload bytes 8
        0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // shape [2]
        0x00, 0x00, 0x80, 0x3f, // 1.0f32
        0x00, 0x00, 0x20, 0xc0, // -2.5f32
    ];

    fn limits(bytes: usize) -> FrameLimits {
        FrameLimits::new(bytes).expect("valid test frame limit")
    }

    fn two_links(model: &str) -> (RankLinks, RankLinks) {
        let rank0 = Rendezvous::bind(
            RendezvousConfig::loopback(0, 2, PROTOCOL_VERSION, model)
                .with_timeout(Duration::from_secs(2)),
        )
        .expect("bind rank 0");
        let rank1 = Rendezvous::bind(
            RendezvousConfig::loopback(1, 2, PROTOCOL_VERSION, model)
                .with_timeout(Duration::from_secs(2)),
        )
        .expect("bind rank 1");
        let table = RankTable::new([
            RankEndpoint::new(0, rank0.local_addr()),
            RankEndpoint::new(1, rank1.local_addr()),
        ])
        .expect("two-rank table");

        let table0 = table.clone();
        let table1 = table;
        let handle0 = thread::spawn(move || rank0.handshake(&table0));
        let handle1 = thread::spawn(move || rank1.handshake(&table1));
        let links0 = handle0
            .join()
            .expect("rank 0 thread")
            .expect("rank 0 links");
        let links1 = handle1
            .join()
            .expect("rank 1 thread")
            .expect("rank 1 links");
        (links0, links1)
    }

    fn header_for(descriptor: &TensorDescriptor, sender: RankId) -> FrameHeader {
        FrameHeader::from_descriptor(descriptor, sender).expect("test header")
    }

    fn prefix_for(descriptor: &TensorDescriptor, sender: RankId) -> Vec<u8> {
        let header = header_for(descriptor, sender);
        let mut bytes = header.encode().to_vec();
        let mut shape = [0u8; MAX_FRAME_RANK * 8];
        let len = encode_shape(descriptor, &mut shape).expect("test shape encoding");
        bytes.extend_from_slice(&shape[..len]);
        bytes
    }

    fn raw_header(
        version: u16,
        dtype_tag: u8,
        ndim: u8,
        sender: u32,
        numel: u64,
        payload_len: u64,
    ) -> [u8; FRAME_HEADER_BYTES] {
        let mut out = [0u8; FRAME_HEADER_BYTES];
        out[..8].copy_from_slice(&FRAME_MAGIC);
        out[8..10].copy_from_slice(&version.to_le_bytes());
        out[10] = dtype_tag;
        out[11] = ndim;
        out[12..16].copy_from_slice(&sender.to_le_bytes());
        out[16..24].copy_from_slice(&numel.to_le_bytes());
        out[24..32].copy_from_slice(&payload_len.to_le_bytes());
        out
    }

    fn raw_peer_bytes(rank0: RankLinks, bytes: Vec<u8>) -> thread::JoinHandle<()> {
        thread::spawn(move || {
            let peer = rank0.peer(1).expect("rank 0 sees rank 1");
            let mut stream = peer.stream();
            stream.write_all(&bytes).expect("raw frame write");
        })
    }

    fn receive_raw_error(
        bytes: Vec<u8>,
        expected: Option<TensorDescriptor>,
        limit_bytes: usize,
        budget: Duration,
    ) -> FrameError {
        let (rank0, rank1) = two_links("raw-frame-model");
        let writer = raw_peer_bytes(rank0, bytes);
        let error = recv_tensor(&rank1, 0, limits(limit_bytes), expected.as_ref(), budget)
            .expect_err("raw frame must be refused");
        writer.join().expect("raw writer thread");
        error
    }

    fn assert_tensors_identical(actual: &Tensor, expected: &Tensor) {
        assert_eq!(actual.dtype(), expected.dtype(), "dtype");
        assert_eq!(actual.shape(), expected.shape(), "shape");
        match (actual.data(), expected.data()) {
            (TensorData::F32(actual), TensorData::F32(expected)) => {
                assert_eq!(actual.len(), expected.len(), "f32 length");
                for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                    assert_eq!(
                        actual.to_bits(),
                        expected.to_bits(),
                        "f32 element {index} is not byte-identical"
                    );
                }
            }
            (TensorData::F64(actual), TensorData::F64(expected)) => {
                assert_eq!(actual.len(), expected.len(), "f64 length");
                for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                    assert_eq!(
                        actual.to_bits(),
                        expected.to_bits(),
                        "f64 element {index} is not byte-identical"
                    );
                }
            }
            (TensorData::I32(actual), TensorData::I32(expected)) => {
                assert_eq!(actual, expected, "i32 payload")
            }
            (TensorData::I64(actual), TensorData::I64(expected)) => {
                assert_eq!(actual, expected, "i64 payload")
            }
            (actual, expected) => panic!(
                "dtype variants disagree: {:?} vs {:?}",
                actual.dtype(),
                expected.dtype()
            ),
        }
    }

    fn sample_tensors() -> Vec<Tensor> {
        vec![
            Tensor::f32(
                vec![2, 2],
                vec![1.0, -0.0, f32::from_bits(0x7fc0_0001), 3.5],
            )
            .expect("f32 tensor"),
            Tensor::f64(
                vec![3],
                vec![f64::from_bits(0x7ff8_0000_0000_0001), -2.5, 0.0],
            )
            .expect("f64 tensor"),
            Tensor::i32(vec![2, 1, 2], vec![i32::MIN, -1, 0, i32::MAX]).expect("i32 tensor"),
            Tensor::i64(vec![1], vec![i64::MIN]).expect("i64 tensor"),
            Tensor::f64(vec![], vec![42.25]).expect("f64 scalar"),
            Tensor::i32(vec![0, 3], vec![]).expect("empty tensor"),
        ]
    }

    #[test]
    fn tensor_transport_round_trips_every_dtype_and_a_scalar_in_order() {
        let (rank0, rank1) = two_links("tensor-round-trip");
        let tensors = sample_tensors();
        let descriptors: Vec<TensorDescriptor> = tensors
            .iter()
            .map(|tensor| TensorDescriptor::from_tensor(tensor).expect("descriptor"))
            .collect();
        let frame_limit = limits(4096);

        let sender = {
            let tensors = tensors.clone();
            let descriptors = descriptors.clone();
            thread::spawn(move || -> Result<(), FrameError> {
                for (tensor, descriptor) in tensors.iter().zip(&descriptors) {
                    send_tensor(&rank0, 1, tensor, frame_limit, FIXTURE_BUDGET)?;
                    let echoed =
                        recv_tensor(&rank0, 1, frame_limit, Some(descriptor), FIXTURE_BUDGET)?;
                    assert_tensors_identical(&echoed, tensor);
                }
                Ok(())
            })
        };

        for (tensor, descriptor) in tensors.iter().zip(&descriptors) {
            let received = recv_tensor(&rank1, 0, frame_limit, Some(descriptor), FIXTURE_BUDGET)
                .expect("receive frame");
            assert_tensors_identical(&received, tensor);
            send_tensor(&rank1, 0, &received, frame_limit, FIXTURE_BUDGET).expect("echo frame");
        }
        sender
            .join()
            .expect("sender thread")
            .expect("sender result");
    }

    #[test]
    fn tensor_transport_many_ordered_frames_are_delivered_byte_for_byte() {
        let (rank0, rank1) = two_links("tensor-many-frames");
        let frame_limit = limits(8192);
        let expected: Vec<Tensor> = (0..24)
            .map(|index| {
                let values: Vec<i64> = (0..(index + 1))
                    .map(|value| (value as i64) * 1_000_003 - index as i64)
                    .collect();
                Tensor::i64(vec![index + 1], values).expect("ordered tensor")
            })
            .collect();
        let descriptors: Vec<TensorDescriptor> = expected
            .iter()
            .map(|tensor| TensorDescriptor::from_tensor(tensor).expect("descriptor"))
            .collect();

        let sender = {
            let expected = expected.clone();
            thread::spawn(move || -> Result<(), FrameError> {
                for tensor in &expected {
                    send_tensor(&rank0, 1, tensor, frame_limit, FIXTURE_BUDGET)?;
                }
                Ok(())
            })
        };
        for (tensor, descriptor) in expected.iter().zip(&descriptors) {
            let received = recv_tensor(&rank1, 0, frame_limit, Some(descriptor), FIXTURE_BUDGET)
                .expect("ordered frame");
            assert_tensors_identical(&received, tensor);
        }
        sender
            .join()
            .expect("sender thread")
            .expect("sender result");
    }

    #[test]
    fn tensor_transport_streams_a_payload_larger_than_one_io_chunk() {
        let (rank0, rank1) = two_links("tensor-large-payload");
        let elements = 2 * 1024 * 1024;
        let values: Vec<f32> = (0..elements)
            .map(|index| (index as f32) * 0.5 - 7.25)
            .collect();
        let tensor = Tensor::f32(vec![elements / 2, 2], values).expect("large f32 tensor");
        let descriptor = TensorDescriptor::from_tensor(&tensor).expect("descriptor");
        let frame_limit = limits(16 * 1024 * 1024);
        // This checks multi-chunk delivery, not throughput. A sender using the
        // small fixture deadline can close mid-frame while the receiver waits.
        let transfer_budget = Duration::from_secs(10);
        let sender = {
            let tensor = tensor.clone();
            thread::spawn(move || send_tensor(&rank0, 1, &tensor, frame_limit, transfer_budget))
        };
        let received = recv_tensor(&rank1, 0, frame_limit, Some(&descriptor), transfer_budget)
            .expect("large frame");
        assert_tensors_identical(&received, &tensor);
        sender
            .join()
            .expect("sender thread")
            .expect("sender result");
    }

    #[test]
    fn tensor_transport_send_produces_the_committed_wire_fixture() {
        let (rank0, rank1) = two_links("tensor-fixture-send");
        let tensor = Tensor::f32(vec![2], vec![1.0, -2.5]).expect("fixture tensor");
        let sender = thread::spawn(move || -> Result<(), FrameError> {
            send_tensor(&rank0, 1, &tensor, limits(256), FIXTURE_BUDGET)
        });

        let peer = rank1.peer(0).expect("rank 1 sees rank 0");
        peer.stream()
            .set_read_timeout(Some(FIXTURE_BUDGET))
            .expect("set fixture read timeout");
        let mut stream = peer.stream();
        let mut bytes = [0u8; WIRE_FIXTURE.len()];
        stream.read_exact(&mut bytes).expect("read fixture frame");
        assert_eq!(bytes, WIRE_FIXTURE, "canonical wire fixture changed");
        sender
            .join()
            .expect("sender thread")
            .expect("sender result");
    }

    #[test]
    fn tensor_transport_receives_the_committed_wire_fixture() {
        let (rank0, rank1) = two_links("tensor-fixture-recv");
        let writer = raw_peer_bytes(rank0, WIRE_FIXTURE.to_vec());
        let stream = rank1.peer(0).expect("rank 1 sees rank 0").stream();
        stream
            .set_read_timeout(Some(Duration::from_millis(37)))
            .expect("set prior read timeout");
        stream
            .set_write_timeout(Some(Duration::from_millis(41)))
            .expect("set prior write timeout");
        // The kernel may round a SO_RCVTIMEO/SO_SNDTIMEO request (37 ms can be
        // reported as 40 ms). Capture what the socket actually accepted and
        // assert the frame operation restored exactly that, not the request.
        let prior_read = stream.read_timeout().expect("read timeout");
        let prior_write = stream.write_timeout().expect("write timeout");
        let descriptor = TensorDescriptor::new(DType::F32, vec![2]).expect("fixture descriptor");
        let received = recv_tensor(&rank1, 0, limits(256), Some(&descriptor), FIXTURE_BUDGET)
            .expect("decoded fixture");
        assert_tensors_identical(
            &received,
            &Tensor::f32(vec![2], vec![1.0, -2.5]).expect("fixture tensor"),
        );
        assert_eq!(
            stream.read_timeout().expect("read timeout"),
            prior_read,
            "frame operation changed the link read timeout"
        );
        assert_eq!(
            stream.write_timeout().expect("write timeout"),
            prior_write,
            "frame operation changed the link write timeout"
        );
        writer.join().expect("raw writer thread");
    }

    #[test]
    fn tensor_transport_refuses_an_unsupported_frame_version() {
        let descriptor = TensorDescriptor::new(DType::F32, vec![2]).expect("descriptor");
        let mut bytes = prefix_for(&descriptor, 0);
        let mut header = header_for(&descriptor, 0).encode();
        header[8..10].copy_from_slice(&2u16.to_le_bytes());
        bytes[..FRAME_HEADER_BYTES].copy_from_slice(&header);

        let error = receive_raw_error(bytes, None, 256, FIXTURE_BUDGET);
        assert!(
            matches!(
                error,
                FrameError::UnsupportedVersion {
                    version: 2,
                    supported: FRAME_VERSION
                }
            ),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn tensor_transport_refuses_an_unsupported_dtype_tag() {
        let bytes = raw_header(FRAME_VERSION, 9, 0, 0, 0, 0).to_vec();
        let error = receive_raw_error(bytes, None, 256, FIXTURE_BUDGET);
        assert!(
            matches!(error, FrameError::UnsupportedDtype { tag: 9 }),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn tensor_transport_refuses_wrong_peer_rank() {
        let bytes = raw_header(FRAME_VERSION, 0, 0, 99, 0, 0).to_vec();
        let error = receive_raw_error(bytes, None, 256, FIXTURE_BUDGET);
        assert!(
            matches!(
                error,
                FrameError::WrongPeer {
                    sender: 99,
                    peer: 0
                }
            ),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn tensor_transport_refuses_a_dtype_descriptor_mismatch() {
        let (rank0, rank1) = two_links("tensor-dtype-mismatch");
        let tensor = Tensor::f64(vec![2], vec![1.0, 2.0]).expect("f64 tensor");
        let sender = thread::spawn(move || -> Result<(), FrameError> {
            send_tensor(&rank0, 1, &tensor, limits(256), FIXTURE_BUDGET)
        });
        let expected = TensorDescriptor::new(DType::F32, vec![2]).expect("f32 descriptor");
        let error = recv_tensor(&rank1, 0, limits(256), Some(&expected), FIXTURE_BUDGET)
            .expect_err("dtype mismatch must be refused");
        assert!(
            matches!(
                error,
                FrameError::DtypeMismatch {
                    expected: DType::F32,
                    actual: DType::F64
                }
            ),
            "unexpected error: {error}"
        );
        sender
            .join()
            .expect("sender thread")
            .expect("sender result");
    }

    #[test]
    fn tensor_transport_refuses_a_shape_descriptor_mismatch() {
        let (rank0, rank1) = two_links("tensor-shape-mismatch");
        let tensor = Tensor::f32(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]).expect("f32 tensor");
        let sender = thread::spawn(move || -> Result<(), FrameError> {
            send_tensor(&rank0, 1, &tensor, limits(256), FIXTURE_BUDGET)
        });
        let expected = TensorDescriptor::new(DType::F32, vec![4]).expect("descriptor");
        let error = recv_tensor(&rank1, 0, limits(256), Some(&expected), FIXTURE_BUDGET)
            .expect_err("shape mismatch must be refused");
        assert!(
            matches!(
                error,
                FrameError::ShapeMismatch {
                    ref expected,
                    ref actual
                } if expected == &vec![4] && actual == &vec![2, 2]
            ),
            "unexpected error: {error}"
        );
        sender
            .join()
            .expect("sender thread")
            .expect("sender result");
    }

    #[test]
    fn tensor_transport_refuses_a_shape_numel_mismatch() {
        let descriptor = TensorDescriptor::new(DType::F32, vec![2]).expect("descriptor");
        let mut bytes = prefix_for(&descriptor, 0);
        bytes[16..24].copy_from_slice(&3u64.to_le_bytes());

        let error = receive_raw_error(bytes, None, 256, FIXTURE_BUDGET);
        assert!(
            matches!(
                error,
                FrameError::NumelMismatch {
                    shape_numel: 2,
                    declared: 3,
                    ..
                }
            ),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn tensor_transport_refuses_trailing_payload_bytes() {
        let descriptor = TensorDescriptor::new(DType::F32, vec![2]).expect("descriptor");
        let mut bytes = prefix_for(&descriptor, 0);
        bytes[24..32].copy_from_slice(&12u64.to_le_bytes());

        let error = receive_raw_error(bytes, None, 256, FIXTURE_BUDGET);
        assert!(
            matches!(
                error,
                FrameError::PayloadLengthMismatch {
                    numel: 2,
                    declared: 12,
                    expected: 8,
                    ..
                }
            ),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn tensor_transport_refuses_a_truncated_payload_declaration() {
        let descriptor = TensorDescriptor::new(DType::F32, vec![2]).expect("descriptor");
        let mut bytes = prefix_for(&descriptor, 0);
        bytes[24..32].copy_from_slice(&5u64.to_le_bytes());

        // 5 bytes is also not a whole number of f32 scalars.
        let error = receive_raw_error(bytes, None, 256, FIXTURE_BUDGET);
        assert!(
            matches!(
                error,
                FrameError::PayloadLengthMismatch {
                    declared: 5,
                    expected: 8,
                    ..
                }
            ),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn tensor_transport_refuses_a_truncated_header() {
        let descriptor = TensorDescriptor::new(DType::F32, vec![2]).expect("descriptor");
        let bytes = prefix_for(&descriptor, 0)[..10].to_vec();

        let error = receive_raw_error(bytes, None, 256, FIXTURE_BUDGET);
        assert!(
            matches!(
                error,
                FrameError::Truncated {
                    expected: FRAME_HEADER_BYTES,
                    received: 10
                }
            ),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn tensor_transport_refuses_an_invalid_scalar_payload() {
        let descriptor = TensorDescriptor::new(DType::F32, vec![]).expect("scalar descriptor");
        let mut bytes = prefix_for(&descriptor, 0);
        // A scalar has exactly one element, so its payload must be 4 bytes, not
        // the zero declared here.
        bytes[24..32].copy_from_slice(&0u64.to_le_bytes());

        let error = receive_raw_error(bytes, None, 256, FIXTURE_BUDGET);
        assert!(
            matches!(
                error,
                FrameError::PayloadLengthMismatch {
                    numel: 1,
                    declared: 0,
                    expected: 4,
                    ..
                }
            ),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn tensor_transport_accepts_a_frame_exactly_at_the_limit() {
        let (rank0, rank1) = two_links("tensor-exact-bound");
        let tensor = Tensor::f32(vec![2], vec![1.0, -2.5]).expect("tensor");
        let descriptor = TensorDescriptor::from_tensor(&tensor).expect("descriptor");
        assert_eq!(descriptor.frame_bytes(), 48);
        let exact = limits(descriptor.frame_bytes());
        assert!(send_tensor(&rank0, 1, &tensor, exact, FIXTURE_BUDGET).is_ok());
        let received = recv_tensor(&rank1, 0, exact, Some(&descriptor), FIXTURE_BUDGET)
            .expect("exact-bound receive");
        assert_tensors_identical(&received, &tensor);

        let too_small = limits(descriptor.frame_bytes() - 1);
        let error = send_tensor(&rank0, 1, &tensor, too_small, FIXTURE_BUDGET)
            .expect_err("limit below the frame size must refuse");
        assert!(
            matches!(
                error,
                FrameError::OversizedFrame {
                    declared: 48,
                    limit: 47
                }
            ),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn tensor_transport_refuses_a_truncated_socket_payload() {
        let descriptor = TensorDescriptor::new(DType::F32, vec![2]).expect("descriptor");
        let mut bytes = prefix_for(&descriptor, 0);
        bytes.extend_from_slice(&[0x00, 0x00, 0x80]); // 3 of 8 payload bytes

        let error = receive_raw_error(bytes, Some(descriptor), 256, FIXTURE_BUDGET);
        assert!(
            matches!(
                error,
                FrameError::Truncated {
                    expected: 8,
                    received: 3
                }
            ),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn tensor_transport_refuses_an_oversized_declared_frame_before_allocation() {
        let descriptor = TensorDescriptor::new(DType::F32, vec![1024]).expect("descriptor");
        let bytes = prefix_for(&descriptor, 0);
        // The header and shape are only 40 bytes; the declared 4 KiB payload
        // would exceed the 64-byte limit. The receiver must not reserve it.
        let error = receive_raw_error(bytes, None, 64, FIXTURE_BUDGET);
        assert!(
            matches!(
                error,
                FrameError::OversizedFrame {
                    declared: 4136,
                    limit: 64
                }
            ),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn tensor_transport_refuses_an_oversized_tensor_before_writing() {
        let (rank0, rank1) = two_links("tensor-oversized-send");
        let tensor = Tensor::f32(vec![1024], vec![0.0; 1024]).expect("oversized tensor");
        let error = send_tensor(&rank0, 1, &tensor, limits(64), FIXTURE_BUDGET)
            .expect_err("oversized tensor must be refused");
        assert!(
            matches!(
                error,
                FrameError::OversizedFrame {
                    declared: 4136,
                    limit: 64
                }
            ),
            "unexpected error: {error}"
        );
        // End the stream after the synchronous refusal. Only an empty header
        // read reports Closed; even one byte would give a different error.
        rank0
            .peer(1)
            .unwrap()
            .stream()
            .shutdown(std::net::Shutdown::Write)
            .unwrap();
        let error = recv_tensor(&rank1, 0, limits(64), None, FIXTURE_BUDGET)
            .expect_err("peer must see EOF without a frame");
        assert!(
            matches!(
                error,
                FrameError::Closed {
                    peer: 0,
                    phase: FramePhase::Header,
                    ..
                }
            ),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn tensor_transport_refuses_an_absurd_shape_product() {
        // This product wraps to zero if the checked multiply is removed, which
        // keeps `numel * dtype width` from masking the missing check with a
        // second ShapeOverflow. Only the checked product can refuse it.
        let dim = u64::try_from(usize::MAX / 2 + 1).expect("test dimension fits u64");
        let mut bytes = raw_header(FRAME_VERSION, 0, 2, 0, 0, 0).to_vec();
        bytes.extend_from_slice(&dim.to_le_bytes());
        bytes.extend_from_slice(&2u64.to_le_bytes());

        let error = receive_raw_error(bytes, None, MAX_FRAME_BYTES, FIXTURE_BUDGET);
        assert!(
            matches!(error, FrameError::ShapeOverflow),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn tensor_transport_refuses_a_rank_above_the_wire_maximum() {
        let bytes = raw_header(FRAME_VERSION, 0, (MAX_FRAME_RANK + 1) as u8, 0, 0, 0).to_vec();
        let error = receive_raw_error(bytes, None, 256, FIXTURE_BUDGET);
        assert!(
            matches!(
                error,
                FrameError::RankTooLarge {
                    rank,
                    max: MAX_FRAME_RANK
                } if rank == MAX_FRAME_RANK + 1
            ),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn tensor_transport_refuses_bad_magic() {
        let mut bytes = raw_header(FRAME_VERSION, 0, 0, 0, 0, 0).to_vec();
        bytes[0] = b'X';
        let error = receive_raw_error(bytes, None, 256, FIXTURE_BUDGET);
        assert!(
            matches!(error, FrameError::BadMagic),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn tensor_transport_refuses_a_silent_peer_at_the_deadline() {
        let (_rank0, rank1) = two_links("tensor-silent-peer");
        let stream = rank1.peer(0).expect("rank 1 sees rank 0").stream();
        stream
            .set_read_timeout(Some(Duration::from_millis(53)))
            .expect("set prior read timeout");
        stream
            .set_write_timeout(Some(Duration::from_millis(59)))
            .expect("set prior write timeout");
        let prior_read = stream.read_timeout().expect("read timeout");
        let prior_write = stream.write_timeout().expect("write timeout");
        let budget = Duration::from_millis(150);
        let error = recv_tensor(&rank1, 0, limits(256), None, budget)
            .expect_err("silent peer must time out");
        assert!(
            matches!(
                error,
                FrameError::Timeout {
                    peer: 0,
                    phase: FramePhase::Header,
                    budget: reported
                } if reported == budget
            ),
            "unexpected error: {error}"
        );
        assert_eq!(
            stream.read_timeout().expect("read timeout"),
            prior_read,
            "timed-out frame operation changed the link read timeout"
        );
        assert_eq!(
            stream.write_timeout().expect("write timeout"),
            prior_write,
            "timed-out frame operation changed the link write timeout"
        );
    }

    #[test]
    fn tensor_transport_deadline_bounds_a_trickling_peer() {
        let (rank0, rank1) = two_links("tensor-trickle");
        let budget = FIXTURE_BUDGET;
        let mut writer = rank0.peer(1).expect("rank 0 sees rank 1").stream();
        writer.write_all(&FRAME_MAGIC[..1]).expect("first byte");
        writer
            .shutdown(std::net::Shutdown::Write)
            .expect("end of input");
        // Spend half the budget on the first byte, then half waiting for
        // another. A deadline reset after progress would read EOF instead.
        use crate::rank::test_clock::{self, Event};
        let error = test_clock::with(
            |_, event| match event {
                Event::Read(FramePhase::Header, 0 | 1) => FIXTURE_BUDGET / 2,
                _ => Duration::ZERO,
            },
            || recv_tensor(&rank1, 0, limits(256), None, budget),
        )
        .expect_err("trickling peer must time out");
        assert!(
            matches!(
                error,
                FrameError::Timeout {
                    phase: FramePhase::Header,
                    peer: 0,
                    budget: reported,
                } if reported == budget
            ),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn tensor_transport_refuses_a_closed_link() {
        let (rank0, rank1) = two_links("tensor-closed");
        drop(rank0);
        let error = recv_tensor(&rank1, 0, limits(256), None, Duration::from_secs(1))
            .expect_err("closed link must be typed");
        assert!(
            matches!(
                error,
                FrameError::Closed {
                    peer: 0,
                    phase: FramePhase::Header
                }
            ),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn tensor_transport_refuses_unknown_and_self_peers() {
        let (rank0, _rank1) = two_links("tensor-peer-checks");
        let tensor = Tensor::f32(vec![1], vec![1.0]).expect("tensor");
        let error = send_tensor(&rank0, 0, &tensor, limits(256), FIXTURE_BUDGET)
            .expect_err("self peer must be refused");
        assert!(
            matches!(error, FrameError::SelfPeer { rank: 0 }),
            "unexpected error: {error}"
        );
        let error = send_tensor(&rank0, 2, &tensor, limits(256), FIXTURE_BUDGET)
            .expect_err("unknown peer must be refused");
        assert!(
            matches!(
                error,
                FrameError::UnknownPeer {
                    rank: 0,
                    peer: 2,
                    world: 2
                }
            ),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn tensor_transport_rejects_invalid_limits_and_descriptors() {
        let error = FrameLimits::new(0).expect_err("zero limit must be refused");
        assert!(
            matches!(error, FrameError::InvalidConfig { .. }),
            "unexpected error: {error}"
        );
        let error = FrameLimits::new(MAX_FRAME_BYTES + 1)
            .expect_err("limit above the absolute cap must be refused");
        assert!(
            matches!(error, FrameError::InvalidConfig { .. }),
            "unexpected error: {error}"
        );
        let error = TensorDescriptor::new(DType::F32, vec![1; MAX_FRAME_RANK + 1])
            .expect_err("too many dimensions must be refused");
        assert!(
            matches!(
                error,
                FrameError::RankTooLarge {
                    rank,
                    max: MAX_FRAME_RANK
                } if rank == MAX_FRAME_RANK + 1
            ),
            "unexpected error: {error}"
        );
        let error = TensorDescriptor::new(DType::F32, vec![usize::MAX / 2 + 1, 2])
            .expect_err("overflowing shape must be refused");
        assert!(
            matches!(error, FrameError::ShapeOverflow),
            "unexpected error: {error}"
        );
    }
}
