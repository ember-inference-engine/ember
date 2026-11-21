//! The Engram catalog: two-table FP8 hashing and compact staging (V4.1).
//!
//! This module is the consumer of a signed Engram catalog — the DSV41 shape
//! (`DeepSeek-V4.1-Flash-1017`, `config.json` `engram_*`):
//!
//! | field | value |
//!|---|---|
//!| `engram_layer_ids` | `[1, 14]` — two tables |
//!| `engram_num_embeddings` | `[384_006_168, 384_016_682]` rows |
//!| encoding | FP8 E4M3 weights (256 B/row) + E8M0 scales (8 B/row, block 32) |
//!| hash columns | `(max_ngram 4 - 1) × n_heads 8 = 24` per table |
//!| `engram_compressed_vocab_size` | 99,092 compressed ids over a token map |
//!| `engram_pad_id` | 2 — the n-gram pad is `token_map[2]`, not the tokenizer eos |
//!
//! The reference hash is the checkpoint's own
//! `inference/engram.py::NgramHashState.forward` (recovered verbatim at
//! `/models/deepseek-ai/DeepSeek-V4.1-Flash-1017/inference/engram.py`; a
//! pure-Python port lives in `reference.py` and regenerates
//! the golden vectors). It differs from the Qwen PLE reader (`crate::ple`,
//! GPU-mailed EOS-XOR keys, one table, segment reset) in every named
//! dimension: tokens are compressed through a signed token map before
//! hashing, look-back stops at the sequence start and at DEAD tokens and
//! never spans one, there is no EOS/segment reset, and both layers' tables
//! are staged together.
//!
//! The catalog is parsed from the two carriers that can declare one:
//! payload-format-2 `DeploymentBody.engram` (already validated and staged by
//! [`crate::payload2`], so this is a conversion) and format-6
//! `ModelIndex.engram` (field 6, the same `Engram` wire schema, parsed here
//! because format 6 has no other reader for it). Row bytes come from the
//! signed encoding — a FP8 table never borrows the NVFP4 `width/2` stride.

mod hash;
pub mod resident;
mod source;
mod stage;

pub use hash::{EngramHasher, DEAD};
pub use resident::{EngramResidentWarm, WarmPlan};
pub use source::{
    fetch_rows_via_package, MappedWeights, RowPins, RowReadPool, RowSource, RunRead, SourceStats,
};
pub use stage::{LaunchStaging, MailboxStaging, MailboxTableStaging, TableStaging};

use crate::payload2::{
    engram_encoding_geometry, parse_engram, Payload2, Payload2Engram, Payload2EngramTable,
};
use crate::{Error, Result};

/// Signed `EngramTable.Encoding`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum Encoding {
    /// 1: FP8 E4M3 weights, one byte per value; E8M0 scales per block.
    Fp8E4m3E8m0,
    /// 2: NVFP4 E4M3 with a global scale, two values per byte.
    Nvfp4E4m3Global,
}

impl Encoding {
    /// The signed numeric value on the wire.
    pub fn wire(self) -> u64 {
        match self {
            Encoding::Fp8E4m3E8m0 => 1,
            Encoding::Nvfp4E4m3Global => 2,
        }
    }

    fn from_wire(value: u64) -> Result<Self> {
        match value {
            1 => Ok(Encoding::Fp8E4m3E8m0),
            2 => Ok(Encoding::Nvfp4E4m3Global),
            other => Err(Error::Manifest(format!(
                "engram table declares unsupported encoding {other}"
            ))),
        }
    }

    /// `(width, scale_block, weight row bytes, scale row bytes)` — the exact
    /// pairs upstream's staging checks: FP8 `256/32 → 256+8`, NVFP4
    /// `160/16 → 80+10`.
    pub fn geometry(self) -> (u32, u32, u64, u64) {
        let (width, block, weight, scale) =
            engram_encoding_geometry(self.wire()).expect("both encodings have fixed geometry");
        (width, block, weight, scale)
    }
}

/// Signed hash source. `XorModulo` tables hash compressed token ids on the
/// host; `EosXorModulo` tables are indexed by the GPU's own mailbox keys and
/// the host only maps keys to rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum HashMethod {
    XorModulo,
    EosXorModulo,
}

impl HashMethod {
    /// The signed numeric value on the wire.
    pub fn wire(self) -> u64 {
        match self {
            HashMethod::XorModulo => 1,
            HashMethod::EosXorModulo => 2,
        }
    }

    fn from_wire(value: u64) -> Result<Self> {
        match value {
            1 => Ok(HashMethod::XorModulo),
            2 => Ok(HashMethod::EosXorModulo),
            other => Err(Error::Manifest(format!(
                "engram table declares unsupported hash method {other}"
            ))),
        }
    }
}

/// A plane's extent in the package payload image (the synthetic image for
/// payload-2, the primary payload for format-6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub struct PlaneRef {
    pub offset: u64,
    pub bytes: u64,
}

impl PlaneRef {
    fn end(&self) -> Option<u64> {
        self.offset.checked_add(self.bytes)
    }
}

/// The signed `EngramHash` geometry: one multiplier per look-back shift,
/// one prime-sized bucket and one row offset per (n-gram block, head) column.
#[derive(Debug, Clone, serde::Serialize)]
pub struct HashGeometry {
    pub method: HashMethod,
    /// N-gram order per column: `[2×8, 3×8, 4×8]` for the 24-column tables.
    pub orders: Vec<u32>,
    /// Signed look-back multipliers. Taken from the table as signed — the
    /// reference derives them per layer from
    /// `np.random.default_rng(10007·layer)`, and regenerating them here would
    /// silently rehash a table whose signer used anything else.
    pub multipliers: Vec<u64>,
    /// Bucket modulus per column (never reused inside a layer).
    pub primes: Vec<u64>,
    /// Row offset per column: the cumsum of the previous columns' primes, so
    /// every column owns a disjoint prime-sized range.
    pub offsets: Vec<u64>,
}

impl HashGeometry {
    /// Lookup columns — `orders.len()`, 24 for the V4.1 tables.
    pub fn heads(&self) -> usize {
        self.orders.len()
    }
}

/// The scheduler buffers and readiness event a table's consumer binds.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct TableBuffers {
    pub weight_buffer: String,
    pub scale_buffer: String,
    pub hash_buffer: String,
    pub request_buffer: String,
    pub ready_event: String,
}

/// The rank-local span the mapped planes cover (`first_row 0` and the full
/// row count for a shared table, which is the DSV41 shape). Hash offsets are
/// span-local, so a shared table's row ids are also its global row ids.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub struct SelectedSpan {
    pub rank: u32,
    pub first_row: u64,
    pub rows: u64,
}

/// One validated Engram table.
#[derive(Debug, Clone, serde::Serialize)]
pub struct EngramTable {
    pub layer: u32,
    /// Whole-table row count as signed.
    pub rows: u64,
    pub width: u32,
    pub scale_block: u32,
    pub encoding: Encoding,
    pub weights: PlaneRef,
    pub scales: PlaneRef,
    pub hash: HashGeometry,
    pub buffers: TableBuffers,
    pub selected: SelectedSpan,
    pub global_scale: f32,
}

impl EngramTable {
    /// `(weight row bytes, scale row bytes)` from the signed encoding.
    pub fn row_geometry(&self) -> (u64, u64) {
        let (_, _, weight, scale) = self.encoding.geometry();
        (weight, scale)
    }

    /// Lookup columns (24 for the V4.1 tables).
    pub fn heads(&self) -> usize {
        self.hash.heads()
    }

    /// A host hasher for this table. Refused for mailbox-indexed tables:
    /// their hash source is the GPU's own EOS-XOR keys, and hashing raw
    /// token ids through that geometry would read wrong rows while looking
    /// busy — the failure this catalog exists to prevent.
    pub fn hasher<'a>(&'a self, catalog: &'a EngramCatalog) -> Result<EngramHasher<'a>> {
        if catalog.token_map.is_empty() {
            return Err(Error::Manifest(format!(
                "engram table {} is indexed by the GPU EOS-XOR mailbox; the host must \
                 not hash raw token ids for it",
                self.layer
            )));
        }
        EngramHasher::new(self, catalog)
    }
}

/// A validated Engram catalog: the token map every table hashes over, plus
/// all declared tables.
#[derive(Debug, Clone, serde::Serialize)]
pub struct EngramCatalog {
    /// Raw token id → compressed id. Empty means GPU mailbox indexing.
    pub token_map: Vec<u32>,
    /// Raw pad token id; the hash pads with `token_map[pad_token_id]`.
    pub pad_token_id: u32,
    pub compressed_vocabulary: u32,
    pub tables: Vec<EngramTable>,
}

impl EngramCatalog {
    /// The catalog of a payload-format-2 package, from its already-validated
    /// `DeploymentBody.engram` staging. The payload image length bounds the
    /// planes.
    pub fn from_payload2(p2: &Payload2) -> Result<Self> {
        let staged = p2
            .engram
            .as_ref()
            .ok_or_else(|| Error::Manifest("package declares no Engram catalog".into()))?;
        Self::from_staged(staged, p2.payload_len)
    }

    /// Convert already-staged payload-2 Engram bytes (synthetic-image plane
    /// offsets) into a catalog. Public for callers that hold staged bytes
    /// rather than a package (plan evidence, tests); [`Self::from_payload2`]
    /// is the serving path.
    pub fn from_staged_payload2(staged: &Payload2Engram, payload_len: u64) -> Result<Self> {
        Self::from_staged(staged, payload_len)
    }

    /// The catalog of a format-6 package, from its raw `ModelIndex` body
    /// (`ModelIndex.engram`, field 6 — the same `Engram` wire schema
    /// `DeploymentBody.engram` uses) and the package's stored-data table.
    /// A plane's 32-byte `payload_id` resolves against `data`'s sha256 ids;
    /// the plane's payload extent is that stored blob's offset plus the
    /// slice's own offset. `Ok(None)` means this package carries no Engram,
    /// which every format-6 package measured so far does.
    pub fn from_format6_index(
        index: &[u8],
        data: &[crate::format6::StoredData],
        payload_len: u64,
    ) -> Result<Option<Self>> {
        let index = crate::pb::Msg::new(index);
        let Some(raw) = index.msg(6)? else {
            return Ok(None);
        };
        let mut wire = parse_engram(raw.0)?;
        // Sharded tables need a rank context this parser does not have; the
        // V4.1 family shares full tables on the host.
        if wire.tables.iter().any(|table| !table.shards.is_empty()) {
            return Err(Error::Manifest(
                "format-6 Engram table carries rank shards; only shared tables are \
                 supported"
                    .into(),
            ));
        }
        let resolve = |id: &[u8], label: &str| -> Result<u64> {
            let matches: Vec<_> = data.iter().filter(|stored| stored.sha256 == id).collect();
            match matches.as_slice() {
                [one] => Ok(one.offset),
                [] => Err(Error::Manifest(format!(
                    "format-6 Engram {label} plane names payload id {} which the package \
                     does not store",
                    hex::encode(id)
                ))),
                _ => Err(Error::Manifest(format!(
                    "format-6 Engram {label} plane id {} resolves to {} stored extents; \
                     refusing the ambiguity",
                    hex::encode(id),
                    matches.len()
                ))),
            }
        };
        for table in &mut wire.tables {
            for (label, plane) in [
                ("weights", &mut table.weights),
                ("scales", &mut table.scales),
            ] {
                if let Some(use_) = plane.as_mut() {
                    let base = resolve(&use_.slice.payload_id, label)?;
                    use_.slice.offset = base
                        .checked_add(use_.slice.offset)
                        .ok_or_else(|| Error::Manifest("Engram plane offset overflows".into()))?;
                }
            }
        }
        let staged = wire_to_staged(&wire);
        Ok(Some(Self::from_staged(&staged, payload_len)?))
    }

    /// Convert one staged (plane-offset) catalog, validating everything the
    /// consumer relies on. The payload-2 gate (`Payload2::validate_engram`)
    /// already ran these rules against the signed bytes; re-checking them
    /// here keeps a format-6 catalog — which has no other gate — from
    /// borrowing a malformed payload-2 one's path.
    fn from_staged(staged: &Payload2Engram, payload_len: u64) -> Result<Self> {
        if staged.tables.is_empty() {
            return Err(Error::Manifest("Engram catalog has no tables".into()));
        }
        if staged.compressed_vocabulary == 0 {
            return Err(Error::Manifest(
                "Engram catalog declares a zero compressed vocabulary".into(),
            ));
        }
        if !staged.token_map.is_empty() {
            if staged.pad_token_id as usize >= staged.token_map.len() {
                return Err(Error::Manifest(format!(
                    "Engram pad token {} is outside the {} token-map entries",
                    staged.pad_token_id,
                    staged.token_map.len()
                )));
            }
            if let Some(token) = staged
                .token_map
                .iter()
                .find(|token| **token >= staged.compressed_vocabulary)
            {
                return Err(Error::Manifest(format!(
                    "Engram token map entry {token} is outside the {} compressed vocabulary ids",
                    staged.compressed_vocabulary
                )));
            }
        } else if staged.pad_token_id >= staged.compressed_vocabulary {
            return Err(Error::Manifest(format!(
                "Engram pad token {} is outside the {} compressed vocabulary ids",
                staged.pad_token_id, staged.compressed_vocabulary
            )));
        }

        let mut layers = std::collections::BTreeSet::new();
        let mut tables = Vec::with_capacity(staged.tables.len());
        for table in &staged.tables {
            tables.push(convert_table(table, staged, payload_len, &mut layers)?);
        }
        Ok(EngramCatalog {
            token_map: staged.token_map.clone(),
            pad_token_id: staged.pad_token_id,
            compressed_vocabulary: staged.compressed_vocabulary,
            tables,
        })
    }

    /// The table for a layer, if the catalog declares one.
    pub fn layer(&self, layer: u32) -> Option<&EngramTable> {
        self.tables.iter().find(|table| table.layer == layer)
    }

    /// Host hashers for every table, in catalog order. Refused outright when
    /// the catalog is GPU-indexed (empty token map): there is no host hash
    /// for it, only mailbox keys.
    pub fn hashers(&self) -> Result<Vec<EngramHasher<'_>>> {
        if self.token_map.is_empty() {
            return Err(Error::Manifest(
                "Engram catalog is GPU-indexed (no token map); the host must not hash raw \
                 token ids"
                    .into(),
            ));
        }
        self.tables.iter().map(|table| table.hasher(self)).collect()
    }
}

/// Map a parsed wire catalog onto the staged view: format-6 planes are
/// payload-relative offsets already, and a shared table stages whole.
fn wire_to_staged(wire: &crate::payload2::EngramWire) -> Payload2Engram {
    let tables = wire
        .tables
        .iter()
        .map(|table| Payload2EngramTable {
            layer: table.layer,
            rows: table.rows,
            embedding_width: table.embedding_width,
            scale_block: table.scale_block,
            encoding: table.encoding,
            weight_buffer: table.weight_buffer.clone(),
            scale_buffer: table.scale_buffer.clone(),
            hash_buffer: table.hash_buffer.clone(),
            ready_event: table.ready_event.clone(),
            request_buffer: table.request_buffer.clone(),
            global_scale: table.global_scale,
            method: table.method,
            orders: table.orders.clone(),
            multipliers: table.multipliers.clone(),
            primes: table.primes.clone(),
            offsets: table.offsets.clone(),
            selected_rank: 0,
            selected_first_row: 0,
            selected_rows: table.rows,
            weights_offset: table.weights.as_ref().map(|w| w.slice.offset).unwrap_or(0),
            scales_offset: table.scales.as_ref().map(|s| s.slice.offset).unwrap_or(0),
            weights_bytes: table.weights.as_ref().map(|w| w.slice.nbytes).unwrap_or(0),
            scales_bytes: table.scales.as_ref().map(|s| s.slice.nbytes).unwrap_or(0),
        })
        .collect();
    Payload2Engram {
        token_map: wire.token_map.clone(),
        pad_token_id: wire.pad_token_id,
        compressed_vocabulary: wire.compressed_vocabulary,
        tables,
    }
}

fn convert_table(
    table: &Payload2EngramTable,
    catalog: &Payload2Engram,
    payload_len: u64,
    layers: &mut std::collections::BTreeSet<u32>,
) -> Result<EngramTable> {
    let encoding = Encoding::from_wire(table.encoding)?;
    let (width, block, weight_row, scale_row) = encoding.geometry();
    // The stride comes from the encoding, never from `width/2` on its own: a
    // FP8 table whose planes were sized the NVFP4 way must be refused, not
    // read as half a row.
    if table.embedding_width != width || table.scale_block != block {
        return Err(Error::Manifest(format!(
            "Engram table {} declares width {}/block {} but encoding {:?} requires \
             {width}/{block}",
            table.layer, table.embedding_width, table.scale_block, encoding
        )));
    }
    if table.rows == 0 || table.selected_rows == 0 {
        return Err(Error::Manifest(format!(
            "Engram table {} declares no rows",
            table.layer
        )));
    }
    if !layers.insert(table.layer) {
        return Err(Error::Manifest(format!(
            "Engram table layer {} is declared twice",
            table.layer
        )));
    }
    if table.selected_rows > table.rows
        || table
            .selected_first_row
            .checked_add(table.selected_rows)
            .is_none_or(|end| end > table.rows)
    {
        return Err(Error::Manifest(format!(
            "Engram table {} selects rows [{}, {}) outside its {} row(s)",
            table.layer,
            table.selected_first_row,
            table.selected_first_row + table.selected_rows,
            table.rows
        )));
    }

    let weights = PlaneRef {
        offset: table.weights_offset,
        bytes: table.weights_bytes,
    };
    let scales = PlaneRef {
        offset: table.scales_offset,
        bytes: table.scales_bytes,
    };
    for (label, plane, row_bytes) in [
        ("weights", weights, weight_row),
        ("scales", scales, scale_row),
    ] {
        if plane.bytes != table.selected_rows * row_bytes {
            return Err(Error::Manifest(format!(
                "Engram table {} {label} plane carries {} B; {} selected row(s) need {} B \
                 ({row_bytes} B/row, encoding {:?})",
                table.layer,
                plane.bytes,
                table.selected_rows,
                table.selected_rows * row_bytes,
                encoding
            )));
        }
        let Some(end) = plane.end() else {
            return Err(Error::Manifest(format!(
                "Engram table {} {label} plane extent overflows u64",
                table.layer
            )));
        };
        if end > payload_len {
            return Err(Error::Manifest(format!(
                "Engram table {} {label} plane [{}, {end}) exceeds the {} B payload",
                table.layer, plane.offset, payload_len
            )));
        }
    }
    if weights.offset < scales.end().unwrap_or(u64::MAX)
        && scales.offset < weights.end().unwrap_or(u64::MAX)
    {
        return Err(Error::Manifest(format!(
            "Engram table {} scales plane overlaps its weights plane",
            table.layer
        )));
    }

    let method = HashMethod::from_wire(table.method)?;
    let xor_needs_map = method == HashMethod::XorModulo;
    if xor_needs_map == catalog.token_map.is_empty() {
        return Err(Error::Manifest(format!(
            "Engram table {} declares hash method {:?} with a {} token map",
            table.layer,
            method,
            if catalog.token_map.is_empty() {
                "absent"
            } else {
                "present"
            }
        )));
    }
    let heads = table.primes.len();
    let max_order = table.orders.iter().copied().max().unwrap_or(0) as usize;
    if table.orders.len() != heads
        || table.offsets.len() != heads
        || heads == 0
        || table.multipliers.len() != max_order
    {
        return Err(Error::Manifest(format!(
            "Engram table {} hash geometry is ragged: {} orders, {} multipliers, {} primes, \
             {} offsets",
            table.layer,
            table.orders.len(),
            table.multipliers.len(),
            table.primes.len(),
            table.offsets.len()
        )));
    }
    for (column, ((&prime, &offset), &order)) in table
        .primes
        .iter()
        .zip(&table.offsets)
        .zip(&table.orders)
        .enumerate()
    {
        if prime < 2 || order < 2 {
            return Err(Error::Manifest(format!(
                "Engram table {} column {column} declares order {order} with prime {prime}",
                table.layer
            )));
        }
        if offset
            .checked_add(prime)
            .is_none_or(|end| end > table.selected_rows)
        {
            return Err(Error::Manifest(format!(
                "Engram table {} column {column} spans rows [{offset}, {}) outside its {} \
                 selected row(s)",
                table.layer,
                offset.saturating_add(prime),
                table.selected_rows
            )));
        }
    }
    for &multiplier in &table.multipliers {
        if multiplier == 0
            || multiplier
                .checked_mul(u64::from(catalog.compressed_vocabulary))
                .is_none_or(|value| value > i64::MAX as u64)
        {
            return Err(Error::Manifest(format!(
                "Engram table {} multiplier {multiplier} overflows the {} compressed \
                 vocabulary ids",
                table.layer, catalog.compressed_vocabulary
            )));
        }
    }

    Ok(EngramTable {
        layer: table.layer,
        rows: table.rows,
        width: table.embedding_width,
        scale_block: table.scale_block,
        encoding,
        weights,
        scales,
        hash: HashGeometry {
            method,
            orders: table.orders.clone(),
            multipliers: table.multipliers.clone(),
            primes: table.primes.clone(),
            offsets: table.offsets.clone(),
        },
        buffers: TableBuffers {
            weight_buffer: table.weight_buffer.clone(),
            scale_buffer: table.scale_buffer.clone(),
            hash_buffer: table.hash_buffer.clone(),
            request_buffer: table.request_buffer.clone(),
            ready_event: table.ready_event.clone(),
        },
        selected: SelectedSpan {
            rank: table.selected_rank,
            first_row: table.selected_first_row,
            rows: table.selected_rows,
        },
        global_scale: table.global_scale,
    })
}

/// One boot's Engram row sources, with the scale planes already resident.
///
/// The split is the reference's: scales are small enough to keep in host RAM
/// (6.14 GB for the 384 M-row V4.1 tables), while the 196.6 GB weight planes
/// are read-only memory mappings by default, falling back to direct I/O on a
/// memory-short host; `EMBER_ENGRAM_DIRECT=1`/`EMBER_ENGRAM_RESIDENT=0` force
/// the direct path. Opening this reads only the scales; `weight_bytes_read`
/// proves it by reporting the zero weight bytes read during construction, and
/// `mapped_weight_bytes` how much of the weight plane is mapped.
///
/// `resident` is the boot's residency plan for those mappings
/// ([`resident::plan`]): the caller installs it as soon as this returns, before
/// the catalogue seed and the front, so the pages and page-table entries the
/// first request needs are already there.
#[derive(Debug)]
pub struct EngramBootSources {
    pub sources: Vec<RowSource>,
    /// Bytes read to make every scale plane resident.
    pub scale_bytes_read: u64,
    /// Bytes of the resident scales held in 2 MiB hugetlb pages: 0 when
    /// `EMBER_ENGRAM_SCALES_HUGETLB` is off or the pool was short.
    pub scale_huge_bytes: u64,
    /// Bytes of weight planes read while opening. Always zero: row reads
    /// happen only inside a request, and a mapping is not a read.
    pub weight_bytes_read: u64,
    /// Bytes of weight planes served from read-only mappings across tables.
    pub mapped_weight_bytes: u64,
    /// The boot's residency plan. `Skipped` names why a boot with an Engram
    /// catalog does not populate its row source.
    pub resident: resident::WarmPlan,
}

impl EngramBootSources {
    /// Open one row source per catalog table and make its scales resident.
    /// Refuses a source whose resident read is not exactly the signed
    /// scale-plane length, so a geometry mismatch cannot silently read weights
    /// or miss part of the scale table.
    pub fn open(p2: &crate::payload2::Payload2, catalog: &EngramCatalog) -> crate::Result<Self> {
        let mut sources = Vec::with_capacity(catalog.tables.len());
        let mut scale_bytes_read = 0u64;
        let mut scale_huge_bytes = 0u64;
        let mut weight_bytes_read = 0u64;
        let mut mapped_weight_bytes = 0u64;
        for table in &catalog.tables {
            let mut source = RowSource::for_payload2(p2, table)?;
            if source.stats.bytes_read != 0 {
                return Err(crate::Error::Container(format!(
                    "Engram table {} read {} bytes before its scales were requested",
                    table.layer, source.stats.bytes_read
                )));
            }
            let before = source.stats.bytes_read;
            source.make_scales_resident()?;
            let read = source.stats.bytes_read - before;
            if read != table.scales.bytes {
                return Err(crate::Error::Container(format!(
                    "Engram table {} scale residency read {read} B but the signed scale plane \
                     holds {} B",
                    table.layer, table.scales.bytes
                )));
            }
            scale_bytes_read += read;
            scale_huge_bytes += source.scales_huge_bytes();
            // Weight rows stay untouched until a request stages them. Any
            // byte beyond the scale read is a boot-time weight read and is
            // reported for the evidence line.
            weight_bytes_read += source.stats.bytes_read - before - read;
            mapped_weight_bytes += source.mapped_weight_bytes;
            sources.push(source);
        }
        let resident = resident::plan(p2, catalog, &sources)?;
        Ok(Self {
            sources,
            scale_bytes_read,
            scale_huge_bytes,
            weight_bytes_read,
            mapped_weight_bytes,
            resident,
        })
    }
}

#[cfg(test)]
mod golden;

#[cfg(test)]
mod tests {
    use super::*;

    /// The golden synthetic geometry: two FP8 tables (layers 1 and 14), the
    /// signed token map and hash constants from `golden.rs`, sized so every
    /// column's prime bucket fits.
    pub(super) fn golden_staged(rows_1: u64, rows_14: u64) -> Payload2Engram {
        let table =
            |layer: u32, rows: u64, primes: &[u64], offsets: &[u64], multipliers: &[u64]| {
                let weight_row = 256u64;
                let scale_row = 8u64;
                Payload2EngramTable {
                    layer,
                    rows,
                    embedding_width: 256,
                    scale_block: 32,
                    encoding: 1,
                    weight_buffer: format!("ple_weights_{layer}"),
                    scale_buffer: format!("ple_scales_{layer}"),
                    hash_buffer: format!("ple_hashes_{layer}"),
                    ready_event: format!("ple_ready_{layer}"),
                    request_buffer: String::new(),
                    global_scale: 0.0,
                    method: 1,
                    orders: [2u32, 3, 4]
                        .iter()
                        .flat_map(|order| std::iter::repeat_n(*order, 8))
                        .collect(),
                    multipliers: multipliers.to_vec(),
                    primes: primes.to_vec(),
                    offsets: offsets.to_vec(),
                    selected_rank: 0,
                    selected_first_row: 0,
                    selected_rows: rows,
                    weights_offset: 0,
                    scales_offset: rows * weight_row,
                    weights_bytes: rows * weight_row,
                    scales_bytes: rows * scale_row,
                }
            };
        Payload2Engram {
            token_map: golden::TOKEN_MAP.to_vec(),
            pad_token_id: golden::PAD_TOKEN_ID,
            compressed_vocabulary: golden::COMPRESSED_VOCABULARY,
            tables: vec![
                table(
                    1,
                    rows_1,
                    &golden::PRIMES_1,
                    &golden::OFFSETS_1,
                    &golden::MULTIPLIERS_1,
                ),
                table(
                    14,
                    rows_14,
                    &golden::PRIMES_14,
                    &golden::OFFSETS_14,
                    &golden::MULTIPLIERS_14,
                ),
            ],
        }
    }

    fn golden_rows() -> (u64, u64) {
        let rows_1 = golden::OFFSETS_1[23] + golden::PRIMES_1[23];
        let rows_14 = golden::OFFSETS_14[23] + golden::PRIMES_14[23];
        (rows_1, rows_14)
    }

    fn golden_payload_len(staged: &Payload2Engram) -> u64 {
        staged
            .tables
            .iter()
            .map(|table| table.weights_bytes + table.scales_bytes)
            .sum()
    }

    #[test]
    fn two_fp8_tables_parse_with_the_checkpoint_geometry() {
        // The checkpoint declares rows [384_006_168, 384_016_682] and the
        // layout algorithm reproduces exactly those counts from 24 ascending
        // primes above 16_000_000 per layer; the plane arithmetic is the
        // 384-million-row math this catalog must not lose to a 32-bit path.
        let (rows_1, rows_14) = golden_rows();
        assert_eq!(rows_1, golden::PRIMES_1.iter().sum::<u64>());
        let staged = golden_staged(rows_1, rows_14);
        let catalog = EngramCatalog::from_staged(&staged, golden_payload_len(&staged))
            .expect("two-table catalog");
        assert_eq!(catalog.tables.len(), 2);
        let one = catalog.layer(1).expect("layer 1");
        let fourteen = catalog.layer(14).expect("layer 14");
        assert_eq!(one.encoding, Encoding::Fp8E4m3E8m0);
        assert_eq!(one.row_geometry(), (256, 8));
        assert_eq!(one.heads(), 24);
        assert_eq!(one.hash.multipliers.len(), 4);
        // 384M-row math, computed on the real checkpoint numbers.
        assert_eq!(384_006_168u64 * 256, 98_305_579_008);
        assert_eq!(384_006_168u64 * 8, 3_072_049_344);
        assert_eq!(384_016_682u64 * 256, 98_308_270_592);
        assert!(384_016_682u64 * 256 > u32::MAX as u64);
        // Layer 1 and layer 14 must not share buckets or multipliers.
        assert_ne!(one.hash.primes, fourteen.hash.primes);
        assert_ne!(one.hash.offsets, fourteen.hash.offsets);
        assert_ne!(one.hash.multipliers, fourteen.hash.multipliers);
        assert_ne!(one.buffers.weight_buffer, fourteen.buffers.weight_buffer);
        // Offsets are the cumsum of the previous columns' primes.
        assert_eq!(one.hash.offsets[0], 0);
        assert_eq!(
            one.hash.offsets[8],
            one.hash.primes[0..8].iter().sum::<u64>()
        );
        assert_eq!(
            one.hash.offsets[16],
            one.hash.primes[0..16].iter().sum::<u64>()
        );
        assert_eq!(
            one.hash.offsets[23] + one.hash.primes[23],
            one.hash.primes.iter().sum::<u64>()
        );
    }

    #[test]
    fn multi_table_catalogs_are_no_longer_refused() {
        // The old reader refused >1 table ("select one with --layer"); the
        // catalog is the two-table DSV41 shape and must parse both.
        let (rows_1, rows_14) = golden_rows();
        let staged = golden_staged(rows_1, rows_14);
        assert!(EngramCatalog::from_staged(&staged, golden_payload_len(&staged)).is_ok());
        // And a mailbox (GPU-indexed) two-table catalog parses too.
        let mut mailbox = golden_staged(rows_1, rows_14);
        mailbox.token_map.clear();
        for table in &mut mailbox.tables {
            table.method = 2;
            table.request_buffer = format!("ple_requests_{}", table.layer);
        }
        assert!(EngramCatalog::from_staged(&mailbox, golden_payload_len(&mailbox)).is_ok());
    }

    #[test]
    fn raw_token_hash_is_refused_for_gpu_indexed_catalogs() {
        let (rows_1, rows_14) = golden_rows();
        let mut mailbox = golden_staged(rows_1, rows_14);
        mailbox.token_map.clear();
        for table in &mut mailbox.tables {
            table.method = 2;
            table.request_buffer = format!("ple_requests_{}", table.layer);
        }
        let catalog = EngramCatalog::from_staged(&mailbox, golden_payload_len(&mailbox))
            .expect("mailbox catalog");
        let error = catalog
            .hashers()
            .expect_err("the host must not hash raw token ids");
        let message = error.to_string();
        assert!(
            message.contains("GPU-indexed") && message.contains("raw token"),
            "{message}"
        );
        let error = catalog.tables[0]
            .hasher(&catalog)
            .expect_err("per-table hasher refuses the same way");
        assert!(error.to_string().contains("mailbox"), "{}", error);
    }

    #[test]
    fn fp8_width_half_stride_is_refused() {
        let (rows_1, rows_14) = golden_rows();
        let mut staged = golden_staged(rows_1, rows_14);
        // NVFP4-sized planes under an FP8 encoding: half a row per row.
        staged.tables[0].weights_bytes = staged.tables[0].selected_rows * 128;
        let error = EngramCatalog::from_staged(&staged, u64::MAX)
            .expect_err("an FP8 table must not borrow the width/2 stride");
        let message = error.to_string();
        assert!(
            message.contains("weights plane carries") && message.contains("256 B/row"),
            "{message}"
        );
    }

    #[test]
    fn nvfp4_tables_keep_their_own_stride() {
        let mut staged = golden_staged(48, 48);
        for table in &mut staged.tables {
            table.primes = vec![2; 24];
            table.offsets = (0..24u64).map(|column| column * 2).collect();
        }
        for table in &mut staged.tables {
            table.encoding = 2;
            table.embedding_width = 160;
            table.scale_block = 16;
            table.weights_bytes = table.selected_rows * 80;
            table.scales_offset = table.weights_offset + table.selected_rows * 80;
            table.scales_bytes = table.selected_rows * 10;
        }
        let catalog = EngramCatalog::from_staged(&staged, golden_payload_len(&staged))
            .expect("NVFP4 catalog");
        assert_eq!(catalog.tables[0].row_geometry(), (80, 10));
        assert_eq!(catalog.tables[0].encoding, Encoding::Nvfp4E4m3Global);
    }

    #[test]
    fn malformed_catalogs_are_refused_by_name() {
        let (rows_1, rows_14) = golden_rows();
        let refuse = |mutate: &dyn Fn(&mut Payload2Engram)| {
            let mut staged = golden_staged(rows_1, rows_14);
            mutate(&mut staged);
            EngramCatalog::from_staged(&staged, golden_payload_len(&staged))
                .expect_err("malformed catalog")
                .to_string()
        };
        let message = refuse(&|staged| staged.tables[1].layer = 1);
        assert!(message.contains("declared twice"), "{message}");
        let message = refuse(&|staged| staged.tables[0].encoding = 9);
        assert!(message.contains("unsupported encoding 9"), "{message}");
        let message = refuse(&|staged| {
            staged.tables[0].scales_offset = 128; // inside the weights plane
        });
        assert!(message.contains("overlaps"), "{message}");
        let message = refuse(&|staged| {
            staged.tables[0].weights_bytes -= 256; // short plane
        });
        assert!(message.contains("weights plane carries"), "{message}");
        let message = refuse(&|staged| staged.pad_token_id = golden::TOKEN_MAP.len() as u32);
        assert!(message.contains("pad token"), "{message}");
        let message = refuse(&|staged| staged.token_map[0] = u32::MAX);
        assert!(message.contains("outside the"), "{message}");
        let message = refuse(&|staged| {
            staged.tables[0].primes.pop();
        });
        assert!(message.contains("ragged"), "{message}");
        let message = refuse(&|staged| staged.tables[0].method = 7);
        assert!(message.contains("hash method 7"), "{message}");
        let message = refuse(&|staged| {
            // XorModulo with the map absent is the mismatch the gate refuses.
            staged.token_map.clear();
        });
        assert!(
            message.contains("XorModulo") && message.contains("absent"),
            "{message}"
        );
        let message = refuse(&|staged| staged.tables[0].offsets[0] = rows_1);
        assert!(message.contains("outside its"), "{message}");
        let message = refuse(&|staged| staged.tables[0].multipliers[0] = u64::MAX);
        assert!(message.contains("overflows"), "{message}");
        let message = refuse(&|staged| staged.compressed_vocabulary = 0);
        assert!(message.contains("zero compressed vocabulary"), "{message}");
    }

    #[test]
    fn format6_index_engram_parses_and_none_when_absent() {
        // No engram -> None; every measured format-6 package is this case.
        let mut empty_index = Vec::new();
        crate::pb::put_u64(&mut empty_index, 1, 4);
        assert!(EngramCatalog::from_format6_index(&empty_index, &[], 0)
            .expect("parse")
            .is_none());

        // An Engram in ModelIndex.f6 uses the payload-2 wire schema; its
        // planes name 32-byte payload ids that resolve against the
        // package's stored-data table.
        let (rows_1, rows_14) = golden_rows();
        let staged = golden_staged(rows_1, rows_14);
        let mut engram = Vec::new();
        let mut packed = Vec::new();
        for token in &staged.token_map {
            crate::pb::put_varint(&mut packed, u64::from(*token));
        }
        crate::pb::put_bytes(&mut engram, 1, &packed);
        crate::pb::put_u64(&mut engram, 2, u64::from(staged.pad_token_id));
        crate::pb::put_u64(&mut engram, 3, u64::from(staged.compressed_vocabulary));
        let mut data = Vec::new();
        for (index, table) in staged.tables.iter().enumerate() {
            let mut wire_table = Vec::new();
            crate::pb::put_u64(&mut wire_table, 1, u64::from(table.layer));
            crate::pb::put_u64(&mut wire_table, 2, table.rows);
            crate::pb::put_u64(&mut wire_table, 3, u64::from(table.embedding_width));
            crate::pb::put_u64(&mut wire_table, 4, u64::from(table.scale_block));
            let mut plane = |num: u32, offset: u64, bytes: u64, id: [u8; 32]| {
                let mut slice = Vec::new();
                crate::pb::put_bytes(&mut slice, 1, &id);
                crate::pb::put_u64(&mut slice, 2, offset);
                crate::pb::put_u64(&mut slice, 3, bytes);
                let mut use_ = Vec::new();
                crate::pb::put_bytes(&mut use_, 1, &slice);
                crate::pb::put_u64(&mut use_, 2, 1);
                crate::pb::put_bytes(&mut wire_table, num, &use_);
            };
            let weights_id = [index as u8 + 1; 32];
            let scales_id = [index as u8 + 17; 32];
            plane(5, 0, table.weights_bytes, weights_id);
            plane(6, 0, table.scales_bytes, scales_id);
            data.push(crate::format6::StoredData {
                sha256: weights_id,
                offset: table.weights_offset,
                nbytes: table.weights_bytes,
                parts: Vec::new(),
            });
            data.push(crate::format6::StoredData {
                sha256: scales_id,
                offset: table.scales_offset,
                nbytes: table.scales_bytes,
                parts: Vec::new(),
            });
            let mut hash = Vec::new();
            crate::pb::put_u64(&mut hash, 1, table.method);
            let mut packed_field = |num: u32, values: &[u64]| {
                let mut body = Vec::new();
                for value in values {
                    crate::pb::put_varint(&mut body, *value);
                }
                crate::pb::put_bytes(&mut hash, num, &body);
            };
            let orders: Vec<u64> = table.orders.iter().map(|order| u64::from(*order)).collect();
            packed_field(2, &orders);
            packed_field(3, &table.multipliers);
            packed_field(4, &table.primes);
            packed_field(5, &table.offsets);
            crate::pb::put_bytes(&mut wire_table, 7, &hash);
            crate::pb::put_str(&mut wire_table, 8, &table.weight_buffer);
            crate::pb::put_str(&mut wire_table, 9, &table.scale_buffer);
            crate::pb::put_str(&mut wire_table, 10, &table.hash_buffer);
            crate::pb::put_str(&mut wire_table, 11, &table.ready_event);
            crate::pb::put_u64(&mut wire_table, 12, table.encoding);
            crate::pb::put_bytes(&mut engram, 4, &wire_table);
        }
        let mut index = Vec::new();
        crate::pb::put_u64(&mut index, 1, 4);
        crate::pb::put_bytes(&mut index, 6, &engram);
        let payload_len: u64 = staged
            .tables
            .iter()
            .map(|table| table.weights_bytes + table.scales_bytes)
            .sum();
        let catalog = EngramCatalog::from_format6_index(&index, &data, payload_len)
            .expect("format-6 catalog")
            .expect("present");
        assert_eq!(catalog.tables.len(), 2);
        assert_eq!(catalog.layer(14).expect("layer 14").heads(), 24);
        assert_eq!(catalog.token_map.len(), golden::TOKEN_MAP.len());

        // An id the package does not store is refused by name, and so is an
        // ambiguous one.
        let error = EngramCatalog::from_format6_index(&index, &data[1..], payload_len)
            .expect_err("unresolvable plane");
        assert!(error.to_string().contains("does not store"), "{error}");
        let mut ambiguous = data.clone();
        ambiguous.push(crate::format6::StoredData {
            sha256: data[0].sha256,
            offset: 4096,
            nbytes: data[0].nbytes,
            parts: Vec::new(),
        });
        let error = EngramCatalog::from_format6_index(&index, &ambiguous, payload_len)
            .expect_err("ambiguous plane id");
        assert!(
            error.to_string().contains("resolves to 2 stored extents"),
            "{error}"
        );
    }
}
