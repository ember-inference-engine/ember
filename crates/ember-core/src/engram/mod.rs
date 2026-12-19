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
//! The reference hash is the checkpoint's rule
//! `inference/engram.py::NgramHashState.forward` (recovered at
//! `/models/deepseek-ai/DeepSeek-V4.1-Flash-1017/inference/engram.py`).
//! Ember's own implementation of that rule lives in
//! `tools/engram-v41/reference.py` and regenerates the golden vectors. It
//! differs from the Qwen PLE reader (`crate::ple`,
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

mod facts;
mod hash;
pub mod placement;
pub mod resident;
mod source;
mod stage;

pub use crate::payload2::EngramRowLayout;
pub use hash::{CompiledEngramHasher, EngramHasher, DEAD, DEAD_ROW};
pub use placement::{
    EngramPlacementPlan, EngramPlacementPolicy, TableBacking, TablePlacement,
    AUTO_HYBRID_MIN_WEIGHT_BYTES,
};
pub use resident::{EngramResidentWarm, WarmPlan};
pub use source::{
    fetch_rows_via_package, thread_major_faults, ForegroundGatherGuard, MappedWeights,
    PopulatedPlaneSlices, RowPins, RowReadPool, RowSource, RunRead, SharedBackingKey,
    SharedEngramPlanes, SourceStats,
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
/// row count for a shared table, which is the DSV41 shape). A span-local
/// table's hash offsets index this span directly, so a shared table's row ids
/// are also its global row ids; a head-partitioned table's offsets are global
/// and [`EngramTable::span_offset`] rebases them.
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
    /// How the signed hash offsets address the selected span. Not serialized
    /// for the span-local layout, so existing catalogs print unchanged.
    #[serde(skip_serializing_if = "EngramRowLayout::is_span_local")]
    pub row_layout: EngramRowLayout,
    /// Canonical hash columns this rank stages, ascending, when the package
    /// stages a rank-local compact width. `None` is the full layout (every
    /// canonical column, owned or DEAD). Not serialized for the full layout,
    /// so existing catalogs print unchanged.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub staged: Option<Box<[u32]>>,
}

impl EngramTable {
    /// The selected span's row offset for hash `column`, or `None` when
    /// another rank owns that head (head-partitioned tables only). Hashed rows
    /// of an unowned head are [`DEAD_ROW`]; the device request remap
    /// publishes -1 for them and the consumer reads zero rows.
    pub fn span_offset(&self, column: usize) -> Option<u64> {
        let offset = self.hash.offsets[column];
        match self.row_layout {
            EngramRowLayout::SpanLocal => Some(offset),
            EngramRowLayout::HeadPartitioned => offset
                .checked_sub(self.selected.first_row)
                .filter(|local| *local < self.selected.rows),
        }
    }

    /// `(weight row bytes, scale row bytes)` from the signed encoding.
    pub fn row_geometry(&self) -> (u64, u64) {
        let (_, _, weight, scale) = self.encoding.geometry();
        (weight, scale)
    }

    /// Canonical lookup columns (24 for the V4.1 tables). A compact table
    /// still hashes over this geometry; [`Self::staged_heads`] is what it
    /// stages.
    pub fn heads(&self) -> usize {
        self.hash.heads()
    }

    /// Hash columns this rank stages: the compact width when the package
    /// declares one, else the canonical head count.
    pub fn staged_heads(&self) -> usize {
        self.staged
            .as_ref()
            .map_or(self.heads(), |columns| columns.len())
    }

    /// Canonical columns this rank stages, ascending. Every canonical column
    /// for the full layout; the owned subset for compact.
    pub fn staged_columns(&self) -> impl Iterator<Item = usize> + '_ {
        let owned = self.staged.as_deref();
        (0..self.heads()).filter(move |column| {
            owned.is_none_or(|owned| owned.iter().any(|&owned| owned as usize == *column))
        })
    }

    /// Whether this rank stages a compact subset of the canonical columns
    /// instead of the full 24-head layout.
    pub fn is_compact(&self) -> bool {
        self.staged.is_some()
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

    /// Compile and cache this table's host hash reciprocals for reuse across
    /// launches without borrowing `self` or `catalog`.
    pub fn compile_hasher(&self, catalog: &EngramCatalog) -> Result<CompiledEngramHasher> {
        if catalog.token_map.is_empty() {
            return Err(Error::Manifest(format!(
                "engram table {} is indexed by the GPU EOS-XOR mailbox; the host must \
                 not hash raw token ids for it",
                self.layer
            )));
        }
        CompiledEngramHasher::new(self, catalog)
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
    /// The catalog `rank` serves, from that rank's already-validated
    /// `DeploymentBody.engram` staging. A partitioned table stages a
    /// different span and shard planes per rank; rank 0's staging bounds
    /// only rank 0's row ids. The payload image length bounds the planes.
    pub fn from_payload2(p2: &Payload2, rank: u32) -> Result<Self> {
        let staged = p2
            .rank_view(rank)?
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
            // Format 6 declares no partitions (`from_format6_index` refuses
            // shards), so its offsets index the whole table and it never has
            // a compact width.
            row_layout: EngramRowLayout::SpanLocal,
            staged_heads: None,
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
            u128::from(table.selected_first_row) + u128::from(table.selected_rows),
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
        let expected_bytes = u128::from(table.selected_rows) * u128::from(row_bytes);
        if u128::from(plane.bytes) != expected_bytes {
            return Err(Error::Manifest(format!(
                "Engram table {} {label} plane carries {} B; {} selected row(s) need \
                 {expected_bytes} B ({row_bytes} B/row, encoding {:?})",
                table.layer, plane.bytes, table.selected_rows, encoding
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
    let mut owned_heads = 0usize;
    let mut owned_columns: Vec<u32> = Vec::new();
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
        match table.row_layout {
            EngramRowLayout::SpanLocal => {
                if offset
                    .checked_add(prime)
                    .is_none_or(|end| end > table.selected_rows)
                {
                    return Err(Error::Manifest(format!(
                        "Engram table {} column {column} spans rows [{offset}, {}) outside its \
                         {} selected row(s)",
                        table.layer,
                        offset.saturating_add(prime),
                        table.selected_rows
                    )));
                }
            }
            EngramRowLayout::HeadPartitioned => {
                // A head is read whole by one rank: it lies inside the
                // selected span or entirely outside it, never across it.
                let start = table.selected_first_row;
                let end_of_span = start + table.selected_rows;
                let inside = offset >= start && offset < end_of_span;
                let fits = offset.checked_add(prime).is_some_and(|end| {
                    end <= table.rows
                        && if inside {
                            end <= end_of_span
                        } else {
                            end <= start || offset >= end_of_span
                        }
                });
                if !fits {
                    return Err(Error::Manifest(format!(
                        "Engram table {} column {column} spans rows [{offset}, {}) across rank \
                         {}'s head partition [{start}, {end_of_span}) of {} row(s)",
                        table.layer,
                        offset.saturating_add(prime),
                        table.selected_rank,
                        table.rows
                    )));
                }
                owned_heads += usize::from(inside);
                if inside {
                    owned_columns
                        .push(u32::try_from(column).expect("an Engram table has at most 24 heads"));
                }
            }
        }
    }
    if table.row_layout == EngramRowLayout::HeadPartitioned && owned_heads == 0 {
        return Err(Error::Manifest(format!(
            "Engram table {} rank {} partition owns no hash head",
            table.layer, table.selected_rank
        )));
    }
    // `None` is the full layout. A declared compact width must be exactly the
    // columns the shard span owns; that is the same derivation the plan and
    // the payload gate use, with no head-index table anywhere.
    let staged = if table.staged_heads.is_none() || table.staged_heads() == heads {
        None
    } else {
        let declared = table.staged_heads();
        if table.row_layout != EngramRowLayout::HeadPartitioned {
            return Err(Error::Manifest(format!(
                "Engram table {} declares compact {declared} hash column(s) but its row layout \
                 is {:?}; only a head-partitioned table stages a subset of its canonical heads",
                table.layer, table.row_layout
            )));
        }
        if declared == 0 || declared > heads {
            return Err(Error::Manifest(format!(
                "Engram table {} declares compact {declared} hash column(s) outside its \
                 {heads} canonical head(s)",
                table.layer
            )));
        }
        if owned_columns.len() != declared {
            return Err(Error::Manifest(format!(
                "Engram table {} declares compact {declared} hash column(s) but its selected \
                 span owns {}; the shard offsets do not agree with the declared width",
                table.layer,
                owned_columns.len()
            )));
        }
        Some(owned_columns.into_boxed_slice())
    };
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
        row_layout: table.row_layout,
        staged,
    })
}

/// One boot's Engram row sources, with the scale planes already resident.
///
/// The split is the reference's: scales are small enough to keep in host RAM
/// (6.14 GB for the 384 M-row V4.1 tables), while the 196.6 GB weight planes
/// are read-only memory mappings by default, automatically spilling overflowing
/// tables to direct I/O on a memory-short host (or when `--engram-ram-budget`
/// caps host RAM). Opening this reads only the scales; `weight_bytes_read`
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
    /// Bytes of the resident scales held in 2 MiB hugetlb/THP pages: 0 when
    /// 2 MiB pages could not be confirmed by the kernel.
    pub scale_huge_bytes: u64,
    /// Bytes of weight planes read while opening. Always zero: row reads
    /// happen only inside a request, and a mapping is not a read.
    pub weight_bytes_read: u64,
    /// Bytes of weight planes served from read-only mappings across tables.
    pub mapped_weight_bytes: u64,
    /// Bytes of weight planes routed to direct disk I/O across tables.
    pub disk_weight_bytes: u64,
    /// Per-table RAM vs disk placement plan applied at open time.
    pub placement: EngramPlacementPlan,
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
        Self::open_shared(p2, catalog, None)
    }

    /// Open one row source per catalog table in parallel across tables,
    /// optionally deduplicating identical read-only weight mappings and
    /// resident scale planes across ranks via `shared` under default auto-fit
    /// placement.
    pub fn open_shared(
        p2: &crate::payload2::Payload2,
        catalog: &EngramCatalog,
        shared: Option<&SharedEngramPlanes>,
    ) -> crate::Result<Self> {
        let policy = EngramPlacementPolicy::default();
        Self::open_shared_with_policy(p2, catalog, shared, &policy)
    }

    /// Open one row source per catalog table in parallel under an explicit
    /// [`EngramPlacementPolicy`], preserving exact catalog table order and
    /// deterministic lowest-table-index error precedence.
    pub fn open_shared_with_policy(
        p2: &crate::payload2::Payload2,
        catalog: &EngramCatalog,
        shared: Option<&SharedEngramPlanes>,
        policy: &EngramPlacementPolicy,
    ) -> crate::Result<Self> {
        let placement = match shared {
            Some(cache) => {
                let (avail, cgroup) = cache.host_memory_snapshot();
                EngramPlacementPlan::plan_for_host(catalog, policy, avail, cgroup)?
            }
            None => EngramPlacementPlan::plan_auto(catalog, policy)?,
        };
        struct OpenedTable {
            source: RowSource,
            scale_resident: u64,
            scale_huge: u64,
            weight_read: u64,
            mapped_weight: u64,
            disk_weight: u64,
        }
        let open_one = |table: &EngramTable| -> crate::Result<OpenedTable> {
            let backing = placement.backing_for_layer(table.layer);
            let (mut source, pre_resident) =
                RowSource::for_payload2_shared_with_backing(p2, table, shared, backing)?;
            let (scale_resident, weight_read) = if pre_resident {
                let len = source.scales_len();
                if len != table.scales.bytes {
                    return Err(crate::Error::Container(format!(
                        "Engram table {} scale residency holds {len} B but the signed scale \
                         plane holds {} B",
                        table.layer, table.scales.bytes
                    )));
                }
                if source.stats.bytes_read != 0 && source.stats.bytes_read != table.scales.bytes {
                    return Err(crate::Error::Container(format!(
                        "Engram table {} scale residency read {} B but the signed scale plane \
                         holds {} B",
                        table.layer, source.stats.bytes_read, table.scales.bytes
                    )));
                }
                (table.scales.bytes, 0)
            } else {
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
                        "Engram table {} scale residency read {read} B but the signed scale \
                         plane holds {} B",
                        table.layer, table.scales.bytes
                    )));
                }
                (read, source.stats.bytes_read - before - read)
            };
            let scale_huge = source.scales_huge_bytes();
            let mapped_weight = source.mapped_weight_bytes;
            let disk_weight = table.weights.bytes.saturating_sub(mapped_weight);
            Ok(OpenedTable {
                source,
                scale_resident,
                scale_huge,
                weight_read,
                mapped_weight,
                disk_weight,
            })
        };

        let results: Vec<crate::Result<OpenedTable>> = if catalog.tables.len() <= 1 {
            catalog.tables.iter().map(open_one).collect()
        } else {
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(catalog.tables.len() - 1);
                for table in &catalog.tables[1..] {
                    handles.push(scope.spawn(move || open_one(table)));
                }
                let first = open_one(&catalog.tables[0]);
                let mut out = Vec::with_capacity(catalog.tables.len());
                out.push(first);
                for handle in handles {
                    out.push(handle.join().expect("Engram table boot worker panicked"));
                }
                out
            })
        };

        let mut sources = Vec::with_capacity(catalog.tables.len());
        let mut scale_bytes_read = 0u64;
        let mut scale_huge_bytes = 0u64;
        let mut weight_bytes_read = 0u64;
        let mut mapped_weight_bytes = 0u64;
        let mut disk_weight_bytes = 0u64;
        for result in results {
            let opened = result?;
            scale_bytes_read += opened.scale_resident;
            scale_huge_bytes += opened.scale_huge;
            weight_bytes_read += opened.weight_read;
            mapped_weight_bytes += opened.mapped_weight;
            disk_weight_bytes += opened.disk_weight;
            sources.push(opened.source);
        }
        let resident = resident::plan(p2, catalog, &sources)?;
        Ok(Self {
            sources,
            scale_bytes_read,
            scale_huge_bytes,
            weight_bytes_read,
            mapped_weight_bytes,
            disk_weight_bytes,
            placement,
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
    /// synthetic token map and hash constants from `golden.rs`, sized so every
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
                    row_layout: Default::default(),
                    staged_heads: None,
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

    /// Wave-6's TP4 Engram layout (hyperflare-recipes
    /// `components/embedding_partition.py`): rank `r` owns heads `r, r+W, …`,
    /// packed in head order from its partition's first row. Returns each
    /// rank's `(first_row, rows)` and every head's global offset.
    fn head_partitions(primes: &[u64], world: usize) -> (Vec<(u64, u64)>, Vec<u64>) {
        let mut spans = Vec::with_capacity(world);
        let mut offsets = vec![0; primes.len()];
        let mut first_row = 0;
        for rank in 0..world {
            let mut rows = 0;
            for head in (rank..primes.len()).step_by(world) {
                offsets[head] = first_row + rows;
                rows += primes[head];
            }
            spans.push((first_row, rows));
            first_row += rows;
        }
        (spans, offsets)
    }

    /// Layer 1 of the golden catalog, re-laid out head-partitioned and
    /// selected for `rank` of `world`.
    fn head_partitioned_rank(rank: usize, world: usize) -> (Payload2Engram, Vec<u64>) {
        let (rows_1, rows_14) = golden_rows();
        let (spans, offsets) = head_partitions(&golden::PRIMES_1, world);
        let mut staged = golden_staged(rows_1, rows_14);
        staged.tables.truncate(1);
        let table = &mut staged.tables[0];
        let (first_row, rows) = spans[rank];
        table.row_layout =
            EngramRowLayout::classify(spans.iter().map(|&(_, rows)| rows), &table.primes, &offsets);
        table.offsets = offsets.clone();
        table.selected_rank = rank as u32;
        table.selected_first_row = first_row;
        table.selected_rows = rows;
        table.weights_bytes = rows * 256;
        table.scales_offset = rows * 256;
        table.scales_bytes = rows * 8;
        (staged, offsets)
    }

    #[test]
    fn wave6_partition_reproduces_the_signed_tp4_offsets() {
        // Layer 1 of voipmonitor's gb202 TP4 package (HF rev 72a332e7): the
        // signed primes, offsets and shard rows. Stock Ember refused it
        // because head 1 starts at row 96_001_386, past rank 0's partition.
        const PRIMES: [u64; 24] = [
            16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183,
            16000189, 16000207, 16000211, 16000253, 16000277, 16000289, 16000307, 16000321,
            16000339, 16000381, 16000393, 16000399, 16000403, 16000409, 16000447, 16000463,
        ];
        const OFFSETS: [u64; 24] = [
            0, 96001386, 192002880, 288004452, 16000057, 112001465, 208002961, 304004549, 32000178,
            128001594, 224003094, 320004732, 48000367, 144001801, 240003305, 336004985, 64000644,
            160002090, 256003612, 352005306, 80000983, 176002471, 272004005, 368005705,
        ];
        let (spans, offsets) = head_partitions(&PRIMES, 4);
        assert_eq!(offsets, OFFSETS);
        assert_eq!(
            spans,
            [
                (0, 96001386),
                (96001386, 96001494),
                (192002880, 96001572),
                (288004452, 96001716)
            ]
        );
        let rows = spans.iter().map(|&(_, rows)| rows);
        assert_eq!(
            EngramRowLayout::classify(rows.clone(), &PRIMES, &OFFSETS),
            EngramRowLayout::HeadPartitioned
        );
        // The same primes laid out as one cumulative span are span-local.
        let cumulative: Vec<u64> = PRIMES
            .iter()
            .scan(0, |end, &prime| {
                *end += prime;
                Some(*end - prime)
            })
            .collect();
        assert_eq!(
            EngramRowLayout::classify(std::iter::once(384_006_168), &PRIMES, &cumulative),
            EngramRowLayout::SpanLocal
        );
    }

    #[test]
    fn head_partitioned_rows_are_the_device_remap_of_the_canonical_hash() {
        // The device mailbox publishes `canonical + destination - canon_first`
        // for an owned head and -1 otherwise (upstream
        // `test_deepseek41_dspark_cuda.py`); the host ids must be the same
        // rows, so the rank-local id is `offsets[h] - first_row + x`.
        const WORLD: usize = 4;
        let (rows_1, rows_14) = golden_rows();
        let canonical = golden_staged(rows_1, rows_14);
        let canonical = EngramCatalog::from_staged(&canonical, golden_payload_len(&canonical))
            .expect("canonical catalog");
        let pad = i64::from(golden::PAD_TOKEN_ID);
        let tokens = [5, 8, 13, pad, 21, 34, 8];
        let expected = canonical.tables[0]
            .hasher(&canonical)
            .and_then(|hasher| hasher.row_ids(&tokens))
            .expect("canonical rows");
        let heads = golden::PRIMES_1.len();
        let mut owners = vec![0usize; expected.len()];
        for rank in 0..WORLD {
            let (staged, offsets) = head_partitioned_rank(rank, WORLD);
            assert_eq!(
                staged.tables[0].row_layout,
                EngramRowLayout::HeadPartitioned
            );
            let first_row = staged.tables[0].selected_first_row;
            let catalog = EngramCatalog::from_staged(&staged, golden_payload_len(&staged))
                .expect("rank catalog");
            let rows = catalog.tables[0]
                .hasher(&catalog)
                .and_then(|hasher| hasher.row_ids(&tokens))
                .expect("rank rows");
            assert_eq!(rows.len(), expected.len());
            for (index, (&row, &canonical)) in rows.iter().zip(&expected).enumerate() {
                let head = index % heads;
                if head % WORLD == rank {
                    owners[index] += 1;
                    let local = canonical - golden::OFFSETS_1[head] + offsets[head] - first_row;
                    assert_eq!(row, local, "rank {rank} position {index}");
                    assert!(row < staged.tables[0].selected_rows);
                } else {
                    assert_eq!(row, DEAD_ROW, "rank {rank} position {index}");
                }
            }
        }
        assert!(owners.iter().all(|&count| count == 1), "{owners:?}");
    }

    #[test]
    fn head_partitioned_spans_must_hold_whole_heads() {
        let (mut staged, _) = head_partitioned_rank(1, 4);
        let table = &mut staged.tables[0];
        table.selected_first_row += 1;
        let error = EngramCatalog::from_staged(&staged, golden_payload_len(&staged))
            .expect_err("a head straddles the selected span");
        assert!(error.to_string().contains("across rank 1"), "{error}");

        // A span past every head owns none of them.
        let (mut staged, _) = head_partitioned_rank(3, 4);
        let table = &mut staged.tables[0];
        table.rows += 64;
        table.selected_first_row = table.rows - 64;
        table.selected_rows = 64;
        table.weights_bytes = 64 * 256;
        table.scales_offset = 64 * 256;
        table.scales_bytes = 64 * 8;
        let error = EngramCatalog::from_staged(&staged, golden_payload_len(&staged))
            .expect_err("a rank with no head");
        assert!(error.to_string().contains("owns no hash head"), "{error}");
    }

    #[test]
    fn convert_table_rejects_overflowing_selection_and_byte_extents_without_panicking() {
        let (rows_1, rows_14) = golden_rows();
        let mut staged = golden_staged(rows_1, rows_14);
        staged.tables[0].selected_first_row = u64::MAX - 4;
        staged.tables[0].selected_rows = 16;
        let err = EngramCatalog::from_staged(&staged, golden_payload_len(&staged))
            .expect_err("overflowing selected_first_row + selected_rows must error cleanly");
        assert!(err.to_string().contains("outside its"), "{err}");

        let mut staged2 = golden_staged(rows_1, rows_14);
        staged2.tables[0].rows = u64::MAX;
        staged2.tables[0].selected_first_row = 0;
        staged2.tables[0].selected_rows = u64::MAX;
        let err2 = EngramCatalog::from_staged(&staged2, golden_payload_len(&staged2))
            .expect_err("overflowing selected_rows * row_bytes must error cleanly");
        assert!(err2.to_string().contains("weights plane carries"), "{err2}");
    }
}
