//! Take one real kernel launch out of a serving session, keep the bytes it
//! read and wrote, and run it alone.
//!
//! Ember launches whole CUDA graphs, and a graph node's argument block is fixed
//! when the graph is instantiated. This crate therefore has two halves:
//!
//! * [`live`] is fed node metadata and module hashes while a graph is built,
//!   and is called immediately before `cuGraphLaunch` and after the following
//!   stream synchronisation. It writes a directory containing `record.json`
//!   and one file per pointer argument's before/after image, or (with
//!   `EMBER_CAPTURE_DIGEST=1`) only `digest.json` with per-argument SHA-256.
//! * [`relocate`], [`diff`] and [`replay`] are the offline half. Replay
//!   allocates fresh buffers, copies the recorded before-images into them,
//!   rewrites every pointer argument (including interior and peer pointers),
//!   loads the same cubin from the package (or a substitute), launches once
//!   and compares every output byte.
//!
//! The record format is text plus binary sidecars so a diff is reviewable and
//! no byte is rounded through a JSON number. `record.json` is the manifest;
//! `bytes/` holds the images.
//!
//! Capture is off unless `EMBER_CAPTURE` is set. The only branch on the live
//! path is `Option::is_some` in the session and the two `if let` hooks in
//! [`ember_cuda`]; an unset variable costs one `Option` check per graph node
//! build and one per launch.

pub mod diff;
pub mod live;
pub mod package;
pub mod record;
pub mod relocate;
pub mod replay;

pub use diff::{diff, ArgDiff, ByteDiff, DiffReport};
pub use live::{
    Config, LiveCapture, NodeSelector, NodeSpec, Region, RegionKind, Selection, WindowSpec,
    ENV_ARG_MAX_BYTES, ENV_CAPTURE, ENV_CAPTURE_DIR, ENV_DIGEST, ENV_MAX_BYTES, ENV_UNKNOWN_BYTES,
    ENV_WINDOWS,
};
pub use record::{
    AllocationRecord, ArgRecord, DigestArg, DigestRecord, Loaded, PackageRef, PointerRecord,
    RangeRecord, Record, DIGEST_FORMAT, FORMAT,
};
pub use relocate::{apply, plan, BufferPlan, Relocated};
pub use replay::{ReplayOptions, ReplayReport};

/// The largest single capture this crate will take unless the caller raises
/// `EMBER_CAPTURE_MAX_BYTES`. A pointer into a cache plane can otherwise name
/// tens of GiB; refusing is cheaper than filling the disk.
pub const DEFAULT_MAX_BYTES: u64 = 2 << 30;

/// A value above this is treated as an address when it is outside every
/// recorded allocation. Token ids, flags and lengths are far below it; on a
/// 64-bit device no user allocation is below it either.
pub const ADDRESS_FLOOR: u64 = 0x1_0000_0000;

pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    hex::encode(Sha256::digest(bytes))
}

pub(crate) fn parse_env_u64(name: &str) -> anyhow::Result<Option<u64>> {
    match std::env::var(name) {
        Ok(value) => {
            let value = value.trim();
            if value.is_empty() {
                return Ok(None);
            }
            value
                .parse::<u64>()
                .map(Some)
                .map_err(|error| anyhow::anyhow!("{name}={value:?} is not a byte count: {error}"))
        }
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(error) => Err(anyhow::anyhow!("{name}: {error}")),
    }
}
