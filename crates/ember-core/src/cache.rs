//! The KV cache: where it lives, and the package tables that must be told.
//!
//! The cache is the one piece of GPU memory that is *not* in the package. The
//! plan declares 603 allocations (74.8 GiB) and the graphs name none of the cache
//! addresses (`ember gaps` finds zero unmapped references in every deployed
//! graph), so the cache is reached indirectly: the runtime patches data blobs
//! inside the package with the addresses it chose, and the kernels read those.
//!
//! Measured on the publisher's boot (`docs/10`):
//!
//! * 13 blocks, one per cache group, stride `0x1d3e00000`, first block at
//!   `0x897c0000000`, all inside the third reservation;
//! * within a block: a K plane at `+0`, a V plane at `+0xdc200000`, and a
//!   compressed-K plane at `+0x1b8400000`;
//! * plane sizes are `262 144 × 2 688 B` (672 MiB) for K and V and
//!   `262 144 × 360 B` (90 MiB) for compressed K — one page of 262 144 tokens;
//!
//! These are token *geometries*, not the mapped extents. The VMM trace (`vmm.rs`,
//! `fixtures/gb202-vmm.txt`) shows 640 MiB mapped per K/V plane as one 66 MiB
//! chunk plus 287 two-MiB pages, 80 MiB per compressed-K plane, and all 7 447 of
//! those pages aliased into a 16.48 GiB pool at the reservation's base; the
//! snapshot kernels address the cache through that pool. `ember infer --vmm`
//! replays the trace, and this module stays for the geometry and the patch
//! records, which are still exact.
//! * 180 patch records (90 of 192 B carrying twelve pointers, 90 of 16 B carrying
//!   one) land in the layer blobs at `device-543` / `device-544`.
//!
//! Reproducing the publisher's *layout* rather than inventing one is deliberate:
//! the patch records are then exactly the ones it wrote, so the replay does not
//! have to derive their unknown second column.

use crate::error::{Error, Result};

pub const FIRST_BLOCK: u64 = 0x0897_c000_0000;
pub const BLOCK_STRIDE: u64 = 0x1_d3e0_0000;
pub const BLOCKS: usize = 13;

pub const K_OFFSET: u64 = 0;
pub const V_OFFSET: u64 = 0x_dc20_0000;
pub const C_OFFSET: u64 = 0x1_b840_0000;

pub const KV_PLANE_BYTES: u64 = 704_643_072; // 262 144 tokens × 2 688 B
pub const C_PLANE_BYTES: u64 = 94_371_840; // 262 144 tokens × 360 B

/// The shared snapshot slots, mapped at the base of the third reservation.
pub const SNAPSHOT_BASE: u64 = 0x0880_0000_0000;
pub const SNAPSHOT_BYTES: u64 = 245_366_784; // 234 MiB

/// Bounds of the third reservation, used to check every address we touch.
pub const RESERVATION3: (u64, u64) = (0x0880_0000_0000, 205_084_688_384);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum PlaneKind {
    Key,
    Value,
    CompressedKey,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Plane {
    pub block: usize,
    pub kind: PlaneKind,
    pub va: u64,
    pub bytes: u64,
}

/// Every cache mapping the publisher makes, in address order.
pub fn planes() -> Vec<Plane> {
    let mut out = Vec::with_capacity(BLOCKS * 3);
    for block in 0..BLOCKS {
        let base = FIRST_BLOCK + block as u64 * BLOCK_STRIDE;
        out.push(Plane {
            block,
            kind: PlaneKind::Key,
            va: base + K_OFFSET,
            bytes: KV_PLANE_BYTES,
        });
        out.push(Plane {
            block,
            kind: PlaneKind::Value,
            va: base + V_OFFSET,
            bytes: KV_PLANE_BYTES,
        });
        out.push(Plane {
            block,
            kind: PlaneKind::CompressedKey,
            va: base + C_OFFSET,
            bytes: C_PLANE_BYTES,
        });
    }
    out
}

/// A captured host-to-device write that installs cache addresses.
#[derive(Debug, Clone)]
pub struct Patch {
    pub va: u64,
    pub bytes: Vec<u8>,
}

impl Patch {
    #[must_use]
    pub fn pointers(&self) -> Vec<u64> {
        self.bytes
            .as_chunks::<16>()
            .0
            .iter()
            .map(|c| u64::from_le_bytes(c[..8].try_into().unwrap()))
            .collect()
    }
}

/// Parse the captured patch records (`<hex addr> <len> <hex bytes>` per line).
pub fn parse_patches(text: &str) -> Result<Vec<Patch>> {
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut it = line.split_whitespace();
        let (Some(addr), Some(len), Some(data)) = (it.next(), it.next(), it.next()) else {
            return Err(Error::Format(format!(
                "patch line {}: expected 3 fields",
                n + 1
            )));
        };
        let va = u64::from_str_radix(addr, 16)
            .map_err(|_| Error::Format(format!("patch line {}: bad address", n + 1)))?;
        let len: usize = len
            .parse()
            .map_err(|_| Error::Format(format!("patch line {}: bad length", n + 1)))?;
        let bytes = crate::frame::decode_hex(data)
            .map_err(|_| Error::Format(format!("patch line {}: bad hex", n + 1)))?;
        if bytes.len() != len {
            return Err(Error::Format(format!(
                "patch line {}: length {len} but {} bytes",
                n + 1,
                bytes.len()
            )));
        }
        out.push(Patch { va, bytes });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn patches() -> Vec<Patch> {
        let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
        let text = std::fs::read_to_string(format!("{base}/gb202-cache-patches.txt")).unwrap();
        parse_patches(&text).unwrap()
    }

    /// The layout is regular, so the arithmetic has to close: each block starts
    /// one stride after the last, and the three planes sit at fixed offsets.
    #[test]
    fn the_layout_is_thirteen_blocks_apart() {
        let p = planes();
        assert_eq!(p.len(), BLOCKS * 3);
        for block in 1..BLOCKS {
            let a = p[block * 3].va;
            let b = p[(block - 1) * 3].va;
            assert_eq!(a - b, BLOCK_STRIDE, "block {block}");
        }
        // 672 MiB and 90 MiB are exact token counts, not rounded megabytes.
        assert_eq!(KV_PLANE_BYTES, 262_144 * 2_688);
        assert_eq!(C_PLANE_BYTES, 262_144 * 360);
        let total: u64 = p.iter().map(|x| x.bytes).sum();
        assert_eq!(total, 13 * (2 * KV_PLANE_BYTES + C_PLANE_BYTES));
    }

    /// Every plane we map lies inside the reservation the package declares, so a
    /// replay cannot collide with the model's own addresses.
    #[test]
    fn every_plane_is_inside_the_third_reservation() {
        let (lo, size) = RESERVATION3;
        for pl in planes() {
            assert!(pl.va >= lo && pl.va + pl.bytes <= lo + size, "{pl:?}");
        }
        assert!(SNAPSHOT_BASE >= lo && SNAPSHOT_BASE + SNAPSHOT_BYTES <= lo + size);
    }

    /// The captured records are the publisher's own: 90 twelve-pointer records and
    /// 90 single-pointer records, every pointer landing on a plane we map.
    #[test]
    fn the_captured_patches_name_the_planes_we_map() {
        let ps = patches();
        assert_eq!(ps.len(), 180);
        assert_eq!(ps.iter().filter(|p| p.bytes.len() == 192).count(), 90);
        assert_eq!(ps.iter().filter(|p| p.bytes.len() == 16).count(), 90);

        let known: std::collections::BTreeSet<u64> = planes().iter().map(|p| p.va).collect();
        let mut unknown = 0usize;
        for p in &ps {
            for ptr in p.pointers() {
                if !known.contains(&ptr) {
                    unknown += 1;
                }
            }
        }
        assert_eq!(unknown, 0, "patches point at addresses we do not map");

        // The twelve-pointer records step by exactly one block stride - the fact
        // that made the layout legible.
        let twelve = ps.iter().find(|p| p.bytes.len() == 192).unwrap();
        let steps: Vec<u64> = twelve.pointers().windows(2).map(|w| w[1] - w[0]).collect();
        assert!(steps.iter().all(|s| *s == BLOCK_STRIDE), "{steps:x?}");
    }
}
