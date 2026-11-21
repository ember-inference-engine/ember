//! The PLE / Engram hash table: geometry from the package, rows from the planes.
//!
//! The package declares the table completely (manifest section 1 → `Info` →
//! `Engram` → plan → table):
//!
//! | field | meaning | this package |
//! |---|---|---|
//! | plan.2 | rows (padded) | 320,001,536 |
//! | plan.3 | embedding width | 160 |
//! | plan.4 | scale block | 16 |
//! | table.2 | n-gram order per head | `[2×8, 3×8]` |
//! | table.3 | multipliers | 23,703,573,157,769 / 20,109,073,645,365 / 8,052,911,324,071 |
//! | table.4 | prime size per head | 20,000,003 … 20,000,171 |
//! | table.5 | row offset per head | 0, 20,000,003, … |
//!
//! A token produces one row per head: for a head of order `o` ending at token
//! `t[i]`, the mixed value is `XOR` over `lag` of `t[i-lag] · multiplier[lag]`,
//! and the row is `offset[head] + mixed mod prime[head]`. That is b12x's
//! `ple_hash_ids_reference`, and the multipliers are reproducible from
//! `splitmix64(1234 + 10007·layer + gamma·(lag+1))` — which this module checks
//! against the stored ones, so a geometry mismatch is caught rather than
//! silently producing the wrong rows.
//!
//! Row bytes: weights are `embedding_width/2` bytes (NVFP4 packs two 4-bit
//! values per byte, so 160 → 80) and scales are `scale_block` × 10 / 8… see
//! [`PleTable::row_geometry`] — measured from the capture, 1,280 B of weights and
//! 160 B of scales per token for 16 rows.

use crate::{Error, Manifest, Result};
use serde::Serialize;

const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;

fn splitmix64(mut v: u64) -> u64 {
    v = v.wrapping_add(SPLITMIX_GAMMA);
    v = (v ^ (v >> 30)).wrapping_mul(SPLITMIX_M1);
    v = (v ^ (v >> 27)).wrapping_mul(SPLITMIX_M2);
    v ^ (v >> 31)
}

/// Deterministic odd multipliers, b12x's `ple_multipliers`.
pub fn multipliers(vocab_size: u64, max_order: usize, dense_layer_ordinal: u64) -> Vec<u64> {
    let max_multiplier = u64::MAX / 2 / vocab_size.max(1);
    let half_bound = (max_multiplier / 2).max(1);
    let base_seed = 1234 + 10_007 * dense_layer_ordinal;
    (0..max_order)
        .map(|i| {
            let source = base_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul(i as u64 + 1));
            2 * (splitmix64(source) % half_bound) + 1
        })
        .collect()
}

#[derive(Debug, Clone, Serialize)]
pub struct PleTable {
    /// Layer whose table this view stages (`EngramTable.layer`).
    pub layer: u32,
    /// n-gram order per head (2 or 3 here).
    pub orders: Vec<u32>,
    pub primes: Vec<u64>,
    pub offsets: Vec<u64>,
    pub multipliers: Vec<u64>,
    pub rows: u64,
    pub embedding_width: u64,
    pub scale_block: u64,
    pub vocab: u64,
    /// Engram `pad_token_id` (manifest field 2 of the Engram message). The
    /// n-gram windows of the first tokens of a segment are padded with this,
    /// **not** with the tokenizer's eos — measured against the publisher's own
    /// staged rows, which is the difference between 24 wrong rows and none.
    pub pad_token: u64,
    pub weights_offset: u64,
    pub scales_offset: u64,
    pub weights_bytes: u64,
    pub scales_bytes: u64,
    /// Bytes one row occupies in each plane. Derived from the signed geometry:
    /// NVFP4 packs two values per byte (80+10 for Qwen), FP8 is one byte per
    /// value (256+8). Kept explicit so an encoding never borrows another's
    /// stride.
    pub weight_row_bytes: u64,
    pub scale_row_bytes: u64,
    /// Whether the stored multipliers match the derived ones.
    pub multipliers_checked: bool,
}

impl PleTable {
    /// Parse the geometry from a package's metadata, whichever format it uses.
    pub fn from_metadata(metadata: &crate::payload::Metadata<'_>) -> Result<Self> {
        match metadata {
            crate::payload::Metadata::V4(m) => Self::from_manifest(m),
            // Format 6 carries the embedding tables as `ModelIndex.engram`
            // (field 6). That catalog — any table count, token-mapped or
            // GPU-indexed — is parsed and staged by
            // [`crate::engram::EngramCatalog::from_format6_index`]; this
            // single-table mailbox reader is not it.
            crate::payload::Metadata::V6(_) => Err(Error::Manifest(
                "format-6 embedding tables are read by \
                 ember_core::engram::EngramCatalog::from_format6_index, not PleTable"
                    .into(),
            )),
            crate::payload::Metadata::P2(p2) => Self::from_payload2(p2, None),
        }
    }

    /// Parse one payload-format-2 `DeploymentBody.engram` table.
    ///
    /// The unsharded case has one table; a partitioned package exposes one
    /// entry per layer and the caller must name one. The geometry is signed
    /// (`Payload2::validate_engram` already checked it before the synthetic
    /// image was published); this function only maps the selected rank's
    /// already-staged planes into the row reader's offsets.
    ///
    /// A signed token map (`XOR_MODULO` hash source) changes row selection:
    /// those catalogs are hashed on the host by
    /// [`crate::engram::EngramCatalog`], and this mailbox reader refuses them
    /// by name rather than hashing raw token ids and reading the wrong rows.
    pub fn from_payload2(p2: &crate::payload2::Payload2, layer: Option<u32>) -> Result<Self> {
        Self::from_payload2_rank(p2, layer, 0)
    }

    /// Parse one rank's already-planned Engram table. A two-rank package
    /// stages a different shard per rank; selecting rank 0 for both would read
    /// one partition twice and leave the other unauthenticated.
    pub fn from_payload2_rank(
        p2: &crate::payload2::Payload2,
        layer: Option<u32>,
        rank: u32,
    ) -> Result<Self> {
        let view = p2.rank_view(rank)?;
        let engram = view
            .engram
            .as_ref()
            .ok_or_else(|| Error::Manifest(format!("rank {rank} has no Engram section")))?;
        Self::from_payload2_catalog(engram, layer)
    }

    fn from_payload2_catalog(
        engram: &crate::payload2::Payload2Engram,
        layer: Option<u32>,
    ) -> Result<Self> {
        if !engram.token_map.is_empty() {
            return Err(Error::Manifest(format!(
                "payload-format-2 Engram token map ({} entries, XOR_MODULO hash source) is not \
                 read by PleTable (the GPU mailbox reader); a catalog with a token map is \
                 hashed on the host by ember_core::engram::EngramCatalog",
                engram.token_map.len()
            )));
        }
        let table = match layer {
            Some(layer) => engram
                .tables
                .iter()
                .find(|table| table.layer == layer)
                .ok_or_else(|| {
                    Error::Manifest(format!(
                        "payload-format-2 package has no Engram table for layer {layer}; \
                         declared layers {:?}",
                        engram
                            .tables
                            .iter()
                            .map(|table| table.layer)
                            .collect::<Vec<_>>()
                    ))
                })?,
            None if engram.tables.len() == 1 => &engram.tables[0],
            None => {
                return Err(Error::Manifest(format!(
                    "payload-format-2 package declares {} Engram tables (layers {:?}); \
                     select one with --layer",
                    engram.tables.len(),
                    engram
                        .tables
                        .iter()
                        .map(|table| table.layer)
                        .collect::<Vec<_>>()
                )))
            }
        };
        let (weight_bytes, scale_bytes) = table.row_geometry();
        if table.weights_bytes != table.selected_rows * weight_bytes
            || table.scales_bytes != table.selected_rows * scale_bytes
        {
            return Err(Error::Manifest(format!(
                "Engram table {} selected planes do not match {} row(s) of \
                 {weight_bytes}+{scale_bytes} B",
                table.layer, table.selected_rows
            )));
        }
        let max_order = table.orders.iter().copied().max().unwrap_or(2) as usize;
        let derived = multipliers(u64::from(engram.compressed_vocabulary).max(1), max_order, 0);
        let multipliers_checked = derived == table.multipliers;
        Ok(PleTable {
            layer: table.layer,
            orders: table.orders.clone(),
            primes: table.primes.clone(),
            offsets: table.offsets.clone(),
            multipliers: if multipliers_checked {
                derived
            } else {
                table.multipliers.clone()
            },
            rows: table.selected_rows,
            embedding_width: u64::from(table.embedding_width),
            scale_block: u64::from(table.scale_block),
            vocab: u64::from(engram.compressed_vocabulary),
            pad_token: u64::from(engram.pad_token_id),
            weights_offset: table.weights_offset,
            scales_offset: table.scales_offset,
            weights_bytes: table.weights_bytes,
            scales_bytes: table.scales_bytes,
            weight_row_bytes: weight_bytes,
            scale_row_bytes: scale_bytes,
            multipliers_checked,
        })
    }

    /// Parse the geometry from the manifest's Engram section.
    pub fn from_manifest(man: &Manifest<'_>) -> Result<Self> {
        // `Facts::parse` walks to Info, but the table geometry lives in
        // sub-messages it does not model, so walk the raw messages here.
        let info = crate::pb::Msg::new(man.section(1)?)
            .msg(1)?
            .ok_or_else(|| Error::Manifest("no Info message".into()))?;
        let engram = info
            .msg(6)?
            .ok_or_else(|| Error::Manifest("package has no Engram section".into()))?;
        let plan = engram
            .msg(4)?
            .ok_or_else(|| Error::Manifest("Engram has no plan".into()))?;
        let table = plan
            .msg(7)?
            .ok_or_else(|| Error::Manifest("Engram plan has no table".into()))?;

        let packed = |m: &crate::pb::Msg<'_>, num: u32| -> Result<Vec<u64>> {
            let Some(bytes) = m.bytes(num)? else {
                return Ok(Vec::new());
            };
            let mut out = Vec::new();
            let mut i = 0;
            while i < bytes.len() {
                let v = crate::pb::read_varint(bytes, &mut i)?;
                out.push(v);
            }
            Ok(out)
        };

        let orders: Vec<u32> = packed(&table, 2)?.into_iter().map(|v| v as u32).collect();
        let multipliers_stored = packed(&table, 3)?;
        let primes = packed(&table, 4)?;
        let offsets = packed(&table, 5)?;
        if orders.is_empty() || primes.is_empty() || offsets.is_empty() {
            return Err(Error::Manifest("Engram table geometry is empty".into()));
        }
        if orders.len() != primes.len() || primes.len() != offsets.len() {
            return Err(Error::Manifest(format!(
                "Engram table geometry is ragged: {} orders, {} primes, {} offsets",
                orders.len(),
                primes.len(),
                offsets.len()
            )));
        }

        let vocab = engram.u64_or(3, 0)?;
        let pad_token = engram.u64_or(2, 0)?;
        // The two planes are the leading bytes of the payload: weights first,
        // then scales, each declared as a message whose field 2 is its size.
        let plane_bytes = |num: u32| -> Result<u64> {
            let mut total = 0;
            for p in plan.msgs(num)? {
                total += p.u64_or(2, 0)?;
            }
            Ok(total)
        };
        let weights_bytes = plane_bytes(5)?;
        let scales_bytes = plane_bytes(6)?;
        let max_order = orders.iter().copied().max().unwrap_or(2) as usize;
        let derived = multipliers(vocab.max(1), max_order, 0);
        let multipliers_checked = derived == multipliers_stored;
        let embedding_width = plan.u64_or(3, 0)?;
        let scale_block = plan.u64_or(4, 0)?;

        Ok(PleTable {
            layer: 0,
            orders,
            primes,
            offsets,
            multipliers: if multipliers_checked {
                derived
            } else {
                multipliers_stored
            },
            rows: plan.u64_or(2, 0)?,
            embedding_width,
            scale_block,
            vocab,
            pad_token,
            weights_offset: 0,
            scales_offset: weights_bytes,
            weights_bytes,
            scales_bytes,
            weight_row_bytes: embedding_width / 2,
            scale_row_bytes: (embedding_width / scale_block.max(1)).max(1),
            multipliers_checked,
        })
    }

    pub fn heads(&self) -> usize {
        self.orders.len()
    }

    /// Bytes per row in each plane, from the declared geometry.
    pub fn row_geometry(&self) -> (u64, u64) {
        (self.weight_row_bytes, self.scale_row_bytes)
    }

    /// Read the rows for `token_rows` (as produced by [`Self::rows_for`]) from
    /// the package's two planes: `embedding_width/2` bytes of weights and
    /// `embedding_width/scale_block` bytes of scales per row, concatenated in
    /// the order the rows were requested (token-major, head-minor).
    pub fn fetch_rows(
        &self,
        pkg: &mut crate::Package,
        token_rows: &[Vec<u64>],
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        let (wb, sb) = self.row_geometry();
        let mut weights = Vec::new();
        let mut scales = Vec::new();
        for per_token in token_rows {
            for &row in per_token {
                weights.extend_from_slice(&pkg.read_payload(self.weights_offset + row * wb, wb)?);
                scales.extend_from_slice(&pkg.read_payload(self.scales_offset + row * sb, sb)?);
            }
        }
        Ok((weights, scales))
    }

    /// The rows a launch's mailbox keys name. The producer publishes n-gram *keys*,
    /// not row ids - `0x45ea77` against a 4,096-row cache would write 4.5 GiB past the
    /// plane - and each head maps a key into its own range the same way [`Self::rows_for`]
    /// maps a token window: `offsets[h] + key % primes[h]`. Every row is clamped to the
    /// table's row count, so a malformed key cannot produce a wild address.
    pub fn rows_for_keys(&self, keys: &[u64]) -> Vec<u64> {
        let mut out = Vec::with_capacity(keys.len() * self.heads().max(1));
        for &key in keys {
            for (h, &prime) in self.primes.iter().enumerate() {
                if prime == 0 {
                    continue;
                }
                let offset = self.offsets.get(h).copied().unwrap_or(0);
                out.push((offset + key % prime).min(self.rows.saturating_sub(1)));
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// One row id per head for the n-gram windows ending at each token.
    /// Positions before the start of a segment use `eos` as the predecessor
    /// (b12x's `eos_bounded_windows`).
    pub fn rows_for(&self, tokens: &[i64]) -> Vec<Vec<u64>> {
        self.rows_for_padded(tokens, self.pad_token as i64)
    }

    /// As [`Self::rows_for`] with an explicit pad token (for experiments).
    pub fn rows_for_padded(&self, tokens: &[i64], eos: i64) -> Vec<Vec<u64>> {
        let max_order = self.orders.iter().copied().max().unwrap_or(2) as usize;
        let mut out = Vec::with_capacity(tokens.len());
        let mut segment_start = 0usize;
        for i in 0..tokens.len() {
            let mut per_head = Vec::with_capacity(self.heads());
            for (h, &order) in self.orders.iter().enumerate() {
                let order = order as usize;
                let mut mixed: u64 = 0;
                for lag in 0..order {
                    let pos = i as i64 - lag as i64;
                    let tok = if pos >= segment_start as i64 && pos >= 0 {
                        tokens[pos as usize] as u64
                    } else {
                        eos as u64
                    };
                    let mult = *self.multipliers.get(lag).unwrap_or(&1);
                    let term = tok.wrapping_mul(mult);
                    mixed = if lag == 0 { term } else { mixed ^ term };
                }
                let _ = max_order;
                per_head.push(self.offsets[h] + mixed % self.primes[h].max(1));
            }
            out.push(per_head);
            if tokens[i] == eos {
                segment_start = i + 1;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::payload2::{Payload2Engram, Payload2EngramTable};

    fn catalog_table(encoding: u64, width: u32, block: u32) -> Payload2EngramTable {
        let (weight_row, scale_row) = match encoding {
            1 => (u64::from(width), u64::from(width) / u64::from(block)),
            2 => (u64::from(width) / 2, u64::from(width) / u64::from(block)),
            _ => (0, 0),
        };
        let rows = 48;
        Payload2EngramTable {
            layer: 1,
            rows,
            embedding_width: width,
            scale_block: block,
            encoding,
            weight_buffer: "ple_weights".into(),
            scale_buffer: "ple_scales".into(),
            hash_buffer: "ple_hashes".into(),
            ready_event: "ple_ready".into(),
            request_buffer: "ple_requests".into(),
            global_scale: if encoding == 2 { 1.0 } else { 0.0 },
            method: 2,
            orders: (2..=3u32)
                .flat_map(|order| std::iter::repeat_n(order, 8))
                .collect(),
            multipliers: vec![1, 3, 5],
            primes: vec![2; 16],
            offsets: (0..16).collect(),
            selected_rank: 0,
            selected_first_row: 0,
            selected_rows: rows,
            weights_offset: 0,
            scales_offset: rows * weight_row,
            weights_bytes: rows * weight_row,
            scales_bytes: rows * scale_row,
        }
    }

    fn catalog(table: Payload2EngramTable) -> Payload2Engram {
        Payload2Engram {
            token_map: Vec::new(),
            pad_token_id: 2,
            compressed_vocabulary: 32,
            tables: vec![table],
        }
    }

    #[test]
    fn fp8_and_nvfp4_tables_keep_their_own_row_strides() {
        let fp8 = PleTable::from_payload2_catalog(&catalog(catalog_table(1, 256, 32)), None)
            .expect("FP8 table");
        assert_eq!(fp8.row_geometry(), (256, 8));
        assert_eq!(
            fp8.row_geometry(),
            (fp8.weight_row_bytes, fp8.scale_row_bytes)
        );
        assert_eq!((fp8.weights_bytes, fp8.scales_bytes), (48 * 256, 48 * 8));
        assert_eq!(catalog_table(1, 256, 32).encoding_label(), "FP8_E4M3_E8M0");

        let nvfp4 = PleTable::from_payload2_catalog(&catalog(catalog_table(2, 160, 16)), None)
            .expect("NVFP4 table");
        assert_eq!(nvfp4.row_geometry(), (80, 10));
        assert_eq!(
            (nvfp4.weights_bytes, nvfp4.scales_bytes),
            (48 * 80, 48 * 10)
        );
        assert_ne!(nvfp4.weight_row_bytes, fp8.weight_row_bytes);
        assert_ne!(nvfp4.scale_row_bytes, fp8.scale_row_bytes);
        assert_eq!(
            catalog_table(2, 160, 16).encoding_label(),
            "NVFP4_E4M3_GLOBAL"
        );
        assert_eq!(
            catalog_table(9, 160, 16).encoding_label(),
            "UNSUPPORTED_ENCODING(9)"
        );
    }

    #[test]
    fn a_token_mapped_catalog_is_redirected_to_the_engram_module() {
        let mut engram = catalog(catalog_table(1, 256, 32));
        engram.token_map = vec![0, 1, 2, 3];
        let error = PleTable::from_payload2_catalog(&engram, None)
            .expect_err("a token-mapped table must not be read as raw-token rows");
        let message = error.to_string();
        assert!(
            message.contains("token map") && message.contains("engram::EngramCatalog"),
            "{message}"
        );
    }

    #[test]
    fn multipliers_reproduce_the_package() {
        // The values the reference package stores in its Engram table.
        let got = multipliers(248_320, 3, 0);
        assert_eq!(
            got,
            vec![23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]
        );
    }

    #[test]
    fn splitmix_is_stable() {
        assert_eq!(splitmix64(0), 0xE220_A839_7B1D_CDAF);
    }
}
