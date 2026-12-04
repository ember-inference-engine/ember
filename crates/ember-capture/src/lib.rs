//! Capture the arguments of a live serving launch.

pub mod live;
pub mod record;
#[cfg(test)]
mod relocate;

pub use live::{
    Config, LiveCapture, NodeSelector, NodeSpec, Region, RegionKind, Selection, WindowSpec,
    ENV_ARG_MAX_BYTES, ENV_CAPTURE, ENV_CAPTURE_DIR, ENV_DIGEST, ENV_UNKNOWN_BYTES, ENV_WINDOWS,
};
pub use record::{
    AllocationRecord, ArgRecord, DigestArg, DigestRecord, Loaded, PackageRef, PointerRecord,
    RangeRecord, Record, DIGEST_FORMAT, FORMAT,
};

/// The largest single capture this crate will take. A pointer into a cache
/// plane can otherwise name tens of GiB; refusing is cheaper than filling the
/// disk.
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
