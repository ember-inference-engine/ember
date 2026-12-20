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
//! A token produces one row per head. A head is the signed triple — its
//! n-gram order `o`, its prime `p` and the first row `b` of its bucket — plus
//! the table's signed multipliers `m[0..o]`. The row for the window ending at
//! token `t[i]` is
//!
//! ```text
//! mixed = XOR over lag in 0..o of t[i-lag] · m[lag]
//! row   = b + mixed mod p
//! ```
//!
//! The multipliers are the package's own signed values and are used verbatim:
//! the package is the authority for its hash arithmetic, so this module does
//! not regenerate them from a seed or check them against one. A window that
//! runs off the start of a segment — the first tokens, or the tokens after one
//! equal to [`PleTable::pad_token`] — uses the Engram pad id, not the
//! tokenizer's eos.
//!
//! Row bytes: weights are `embedding_width/2` bytes (NVFP4 packs two 4-bit
//! values per byte, so 160 → 80) and scales are `scale_block` × 10 / 8… see
//! [`PleTable::row_geometry`] — measured from the capture, 1,280 B of weights and
//! 160 B of scales per token for 16 rows.

use crate::{Error, Manifest, Result};
use serde::Serialize;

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
}

/// Check the signed hash columns once, before any row can be computed.
///
/// The rule needs one multiplier per look-back shift, a prime of at least 2
/// per head and one offset per head. A table that failed this would otherwise
/// hash a window with a missing multiplier or reduce modulo zero, so it is
/// refused by name instead of producing plausible rows.
fn check_hash_geometry(
    orders: &[u32],
    multipliers: &[u64],
    primes: &[u64],
    offsets: &[u64],
) -> Result<()> {
    let heads = orders.len();
    if heads == 0 {
        return Err(Error::Manifest("Engram table geometry is empty".into()));
    }
    if primes.len() != heads || offsets.len() != heads {
        return Err(Error::Manifest(format!(
            "Engram table geometry is ragged: {heads} orders, {} primes, {} offsets",
            primes.len(),
            offsets.len()
        )));
    }
    let max_order = orders.iter().copied().max().unwrap_or(0) as usize;
    if max_order == 0 || multipliers.len() < max_order {
        return Err(Error::Manifest(format!(
            "Engram table declares {max_order} look-back shift(s) but {} multiplier(s)",
            multipliers.len()
        )));
    }
    if let Some(lag) = multipliers.iter().position(|&multiplier| multiplier == 0) {
        return Err(Error::Manifest(format!(
            "Engram table multiplier {lag} is zero"
        )));
    }
    if let Some((head, &prime)) = primes.iter().enumerate().find(|(_, &prime)| prime < 2) {
        return Err(Error::Manifest(format!(
            "Engram table head {head} has prime {prime}; a head needs a prime of at least 2"
        )));
    }
    Ok(())
}

/// Exact `x % d` using precomputed `recip = floor(2^64 / d)` for `d >= 2`.
#[inline(always)]
fn fast_mod(x: u64, d: u64, recip: u64) -> u64 {
    if d <= 1 {
        return 0;
    }
    let q = ((u128::from(x) * u128::from(recip)) >> 64) as u64;
    let rem = x.wrapping_sub(q.wrapping_mul(d));
    if rem >= d {
        rem - d
    } else {
        rem
    }
}

#[inline(always)]
fn barrett_recip(prime: u64) -> u64 {
    if prime >= 2 {
        ((1u128 << 64) / u128::from(prime)) as u64
    } else {
        0
    }
}

#[derive(Clone, Copy)]
struct HeadMod {
    order: usize,
    prime: u64,
    recip: u64,
    offset: u64,
}

/// Invoke `f(start_row, run_len)` for each maximal contiguous ascending run of
/// row ids across `token_rows`, with zero heap allocation.
#[inline]
fn for_each_contiguous_run<S: AsRef<[u64]>>(
    token_rows: &[S],
    mut f: impl FnMut(u64, usize) -> Result<()>,
) -> Result<()> {
    let mut cur: Option<(u64, usize)> = None;
    for slice in token_rows {
        for &row in slice.as_ref() {
            match cur {
                Some((start, count)) if start.checked_add(count as u64) == Some(row) => {
                    cur = Some((start, count + 1));
                }
                Some((start, count)) => {
                    f(start, count)?;
                    cur = Some((row, 1));
                }
                None => cur = Some((row, 1)),
            }
        }
    }
    if let Some((start, count)) = cur {
        f(start, count)?;
    }
    Ok(())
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
        check_hash_geometry(
            &table.orders,
            &table.multipliers,
            &table.primes,
            &table.offsets,
        )?;
        Ok(PleTable {
            layer: table.layer,
            orders: table.orders.clone(),
            primes: table.primes.clone(),
            offsets: table.offsets.clone(),
            multipliers: table.multipliers.clone(),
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

        let orders: Vec<u32> = packed(&table, 2)?
            .into_iter()
            .enumerate()
            .map(|(head, value)| {
                u32::try_from(value).map_err(|_| {
                    Error::Manifest(format!(
                        "Engram hash order at head {head} is {value}, wider than u32"
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let multipliers = packed(&table, 3)?;
        let primes = packed(&table, 4)?;
        let offsets = packed(&table, 5)?;
        check_hash_geometry(&orders, &multipliers, &primes, &offsets)?;
        let rows = plan.u64_or(2, 0)?;
        for (head, (&prime, &offset)) in primes.iter().zip(&offsets).enumerate() {
            if offset.checked_add(prime).is_none_or(|end| end > rows) {
                return Err(Error::Manifest(format!(
                    "Engram table head {head} maps rows {offset}..+{prime} outside the {rows} \
                     declared row(s)"
                )));
            }
        }

        let vocab = engram.u64_or(3, 0)?;
        let pad_token = engram.u64_or(2, 0)?;
        // The two planes are the leading bytes of the payload: weights first,
        // then scales, each declared as a message whose field 2 is its size.
        let plane_bytes = |num: u32| -> Result<u64> {
            let mut total = 0u64;
            for p in plan.msgs(num)? {
                let size = p.u64_or(2, 0)?;
                total = total.checked_add(size).ok_or_else(|| {
                    Error::Manifest("Engram plane byte total overflows u64".into())
                })?;
            }
            Ok(total)
        };
        let weights_bytes = plane_bytes(5)?;
        let scales_bytes = plane_bytes(6)?;
        let embedding_width = plan.u64_or(3, 0)?;
        let scale_block = plan.u64_or(4, 0)?;

        Ok(PleTable {
            layer: 0,
            orders,
            primes,
            offsets,
            multipliers,
            rows,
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
    ///
    /// Contiguous row runs (`row[i+1] == row[i] + 1`, including across token
    /// boundaries) are coalesced into one read per run and each plane is read
    /// in its own contiguous pass to keep sequential locality.
    pub fn fetch_rows(
        &self,
        pkg: &mut crate::Package,
        token_rows: &[Vec<u64>],
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        let mut weights = Vec::new();
        let mut scales = Vec::new();
        self.fetch_slices_into(pkg, token_rows, &mut weights, &mut scales)?;
        Ok((weights, scales))
    }

    /// Read a flat slice of row ids into caller-owned `weights` and `scales`
    /// buffers, reusing their heap allocations across decode steps.
    pub fn fetch_rows_into(
        &self,
        pkg: &mut crate::Package,
        rows: &[u64],
        weights: &mut Vec<u8>,
        scales: &mut Vec<u8>,
    ) -> Result<()> {
        self.fetch_slices_into(pkg, std::slice::from_ref(&rows), weights, scales)
    }

    /// Read a flat slice of row ids into newly allocated `(weights, scales)`
    /// buffers without requiring a `&[Vec<u64>]` wrapper.
    pub fn fetch_rows_slice(
        &self,
        pkg: &mut crate::Package,
        rows: &[u64],
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        let mut weights = Vec::new();
        let mut scales = Vec::new();
        self.fetch_rows_into(pkg, rows, &mut weights, &mut scales)?;
        Ok((weights, scales))
    }

    fn fetch_slices_into<S: AsRef<[u64]>>(
        &self,
        pkg: &mut crate::Package,
        token_rows: &[S],
        weights: &mut Vec<u8>,
        scales: &mut Vec<u8>,
    ) -> Result<()> {
        let (wb, sb) = self.row_geometry();
        let total_rows: usize = token_rows.iter().map(|s| s.as_ref().len()).sum();
        let wb_usize = usize::try_from(wb).map_err(|_| {
            Error::Container("PLE weight row width exceeds host address space".into())
        })?;
        let sb_usize = usize::try_from(sb).map_err(|_| {
            Error::Container("PLE scale row width exceeds host address space".into())
        })?;
        let total_w = total_rows.checked_mul(wb_usize).ok_or_else(|| {
            Error::Container("PLE weight buffer length overflows host address space".into())
        })?;
        let total_s = total_rows.checked_mul(sb_usize).ok_or_else(|| {
            Error::Container("PLE scale buffer length overflows host address space".into())
        })?;
        if weights.capacity() < total_w {
            weights.clear();
            weights.try_reserve_exact(total_w).map_err(|e| {
                Error::Container(format!("cannot allocate {total_w} B for PLE weights: {e}"))
            })?;
        }
        weights.resize(total_w, 0);
        if scales.capacity() < total_s {
            scales.clear();
            scales.try_reserve_exact(total_s).map_err(|e| {
                Error::Container(format!("cannot allocate {total_s} B for PLE scales: {e}"))
            })?;
        }
        scales.resize(total_s, 0);
        if total_rows == 0 {
            return Ok(());
        }

        // Pass 1: weights plane, coalescing adjacent row indices into one read.
        let mut w_pos = 0usize;
        for_each_contiguous_run(token_rows, |start_row, run_rows| {
            let byte_len = run_rows * wb_usize;
            let row_off = start_row
                .checked_mul(wb)
                .and_then(|o| self.weights_offset.checked_add(o))
                .ok_or_else(|| Error::Container("PLE weight row offset overflows u64".into()))?;
            pkg.read_payload_into(row_off, &mut weights[w_pos..w_pos + byte_len])?;
            w_pos += byte_len;
            Ok(())
        })?;

        // Pass 2: scales plane, keeping each plane's reads contiguous and locality-coherent.
        let mut s_pos = 0usize;
        for_each_contiguous_run(token_rows, |start_row, run_rows| {
            let byte_len = run_rows * sb_usize;
            let row_off = start_row
                .checked_mul(sb)
                .and_then(|o| self.scales_offset.checked_add(o))
                .ok_or_else(|| Error::Container("PLE scale row offset overflows u64".into()))?;
            pkg.read_payload_into(row_off, &mut scales[s_pos..s_pos + byte_len])?;
            s_pos += byte_len;
            Ok(())
        })?;
        Ok(())
    }

    /// The rows a launch's mailbox keys name. The producer publishes n-gram *keys*,
    /// not row ids - `0x45ea77` against a 4,096-row cache would write 4.5 GiB past the
    /// plane - and each head maps a key into its own range the same way [`Self::rows_for`]
    /// maps a token window: `offsets[h] + key % primes[h]`. Every row is clamped to the
    /// table's row count, so a malformed key cannot produce a wild address.
    pub fn rows_for_keys(&self, keys: &[u64]) -> Vec<u64> {
        let max_row = self.rows.saturating_sub(1);
        let active: Vec<(u64, u64, u64)> = self
            .primes
            .iter()
            .enumerate()
            .filter_map(|(h, &prime)| {
                if prime == 0 {
                    None
                } else {
                    let offset = self.offsets.get(h).copied().unwrap_or(0);
                    Some((prime, barrett_recip(prime), offset))
                }
            })
            .collect();
        if keys.is_empty() || active.is_empty() {
            return Vec::new();
        }
        // When every active head maps into strictly increasing, disjoint ranges
        // below `max_row`, hashing and sorting per head keeps each bucket L2-resident
        // and produces the exact globally sorted, deduplicated output in place.
        let disjoint_increasing = active.windows(2).all(|pair| {
            let (p0, _, o0) = pair[0];
            let (_, _, o1) = pair[1];
            o0.checked_add(p0 - 1)
                .is_some_and(|hi| hi < o1 && hi < max_row)
        });
        let mut out = Vec::with_capacity(keys.len() * active.len());
        if disjoint_increasing {
            for &(prime, recip, offset) in &active {
                let start = out.len();
                let unclamped = offset
                    .checked_add(prime - 1)
                    .is_some_and(|hi| hi <= max_row);
                if unclamped {
                    for &key in keys {
                        out.push(offset + fast_mod(key, prime, recip));
                    }
                } else {
                    for &key in keys {
                        out.push((offset + fast_mod(key, prime, recip)).min(max_row));
                    }
                }
                let bucket = &mut out[start..];
                bucket.sort_unstable();
                let mut write = 0usize;
                for read in 0..bucket.len() {
                    if write == 0 || bucket[read] != bucket[write - 1] {
                        bucket[write] = bucket[read];
                        write += 1;
                    }
                }
                out.truncate(start + write);
            }
            return out;
        }
        for &(prime, recip, offset) in &active {
            for &key in keys {
                out.push((offset + fast_mod(key, prime, recip)).min(max_row));
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// One row id per head for the n-gram windows ending at each token.
    /// A window that runs off the start of its segment uses
    /// [`Self::pad_token`] as the predecessor; a token equal to it starts the
    /// next segment.
    pub fn rows_for(&self, tokens: &[i64]) -> Vec<Vec<u64>> {
        self.rows_for_padded(tokens, self.pad_token as i64)
    }

    /// As [`Self::rows_for`] with an explicit pad token (for experiments).
    ///
    /// One product per look-back shift is shared by every head, so a table
    /// whose heads mix order 2 and order 3 multiplies each token once per lag
    /// rather than once per head. The geometry is checked when the table is
    /// built, so the shift count and the multiplier slice agree here.
    pub fn rows_for_padded(&self, tokens: &[i64], pad: i64) -> Vec<Vec<u64>> {
        let heads = self
            .orders
            .len()
            .min(self.primes.len())
            .min(self.offsets.len());
        let mut head_mods = Vec::with_capacity(heads);
        let mut max_order = 0usize;
        for h in 0..heads {
            let order = self.orders[h] as usize;
            let prime = self.primes[h];
            max_order = max_order.max(order);
            head_mods.push(HeadMod {
                order,
                prime,
                recip: barrett_recip(prime),
                offset: self.offsets[h],
            });
        }
        let mut out = Vec::with_capacity(tokens.len());
        let pad_u64 = pad as u64;

        // Fast path for the standard 3-lag (orders <= 3) Engram table:
        // rolling token history in registers + precomputed prefix XORs +
        // 128-bit Barrett modulo (zero hardware DIV in the inner loop).
        if max_order <= 3 && self.multipliers.len() >= max_order {
            let m0 = self.multipliers.first().copied().unwrap_or(0);
            let m1 = self.multipliers.get(1).copied().unwrap_or(0);
            let m2 = self.multipliers.get(2).copied().unwrap_or(0);
            let mut prev1 = pad_u64;
            let mut prev2 = pad_u64;
            for &token in tokens {
                let v0 = token as u64;
                let x1 = v0.wrapping_mul(m0);
                let x2 = x1 ^ prev1.wrapping_mul(m1);
                let x3 = x2 ^ prev2.wrapping_mul(m2);
                let xors = [0u64, x1, x2, x3];
                let mut per_head = Vec::with_capacity(heads);
                for hm in &head_mods {
                    per_head.push(hm.offset + fast_mod(xors[hm.order], hm.prime, hm.recip));
                }
                out.push(per_head);
                if token == pad {
                    prev1 = pad_u64;
                    prev2 = pad_u64;
                } else {
                    prev2 = prev1;
                    prev1 = v0;
                }
            }
            return out;
        }

        let mut prefix_xor = vec![0u64; max_order + 1];
        let mut segment_start = 0usize;
        for (position, &token) in tokens.iter().enumerate() {
            let mut acc = 0u64;
            for lag in 0..max_order {
                let source = position
                    .checked_sub(lag)
                    .filter(|&source| source >= segment_start);
                let value = source.map_or(pad_u64, |source| tokens[source] as u64);
                acc ^= value.wrapping_mul(self.multipliers[lag]);
                prefix_xor[lag + 1] = acc;
            }
            let mut per_head = Vec::with_capacity(heads);
            for hm in &head_mods {
                per_head.push(hm.offset + fast_mod(prefix_xor[hm.order], hm.prime, hm.recip));
            }
            out.push(per_head);
            if token == pad {
                segment_start = position + 1;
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
            row_layout: Default::default(),
            staged_heads: None,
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

    /// A table over a small synthetic geometry, for the arithmetic tests.
    fn table(
        orders: Vec<u32>,
        multipliers: Vec<u64>,
        primes: Vec<u64>,
        offsets: Vec<u64>,
        pad_token: u64,
        rows: u64,
    ) -> PleTable {
        PleTable {
            layer: 0,
            orders,
            primes,
            offsets,
            multipliers,
            rows,
            embedding_width: 160,
            scale_block: 16,
            vocab: 248_320,
            pad_token,
            weights_offset: 0,
            scales_offset: rows * 80,
            weights_bytes: rows * 80,
            scales_bytes: rows * 10,
            weight_row_bytes: 80,
            scale_row_bytes: 10,
        }
    }

    /// The row rule computed by bit-plane parity instead of a running XOR:
    /// for each output bit, count the products that have it set and keep the
    /// parity. This shares no step with `rows_for_padded` beyond the
    /// definition of the hash.
    fn bit_plane_rows(
        orders: &[u32],
        multipliers: &[u64],
        primes: &[u64],
        offsets: &[u64],
        tokens: &[i64],
        pad: i64,
    ) -> Vec<Vec<u64>> {
        let max_order = orders.iter().copied().max().unwrap_or(0) as usize;
        let mut out = Vec::with_capacity(tokens.len());
        let mut segment_start = 0usize;
        for position in 0..tokens.len() {
            let mut values = Vec::with_capacity(max_order);
            for lag in 0..max_order {
                let source = position
                    .checked_sub(lag)
                    .filter(|&source| source >= segment_start);
                values.push(source.map_or(pad as u64, |source| tokens[source] as u64));
            }
            let mut per_head = Vec::with_capacity(orders.len());
            for head in 0..orders.len() {
                let order = orders[head] as usize;
                let mut mixed = 0u64;
                for bit in 0..64 {
                    let mut parity = 0u64;
                    for lag in 0..order {
                        let product = values[lag].wrapping_mul(multipliers[lag]);
                        parity ^= (product >> bit) & 1;
                    }
                    mixed |= parity << bit;
                }
                per_head.push(offsets[head] + mixed % primes[head]);
            }
            out.push(per_head);
            if tokens[position] == pad {
                segment_start = position + 1;
            }
        }
        out
    }

    #[test]
    fn the_row_hash_matches_a_bit_plane_parity_oracle() {
        let orders = vec![2, 2, 3, 3];
        let primes = vec![101, 103, 107, 109];
        let offsets = vec![0, 101, 204, 311];
        let multipliers = vec![
            0x1234_5678_9abc_def1,
            0xfedc_ba98_7654_3211,
            0x0f1e_2d3c_4b5a_6979,
        ];
        let table = table(
            orders.clone(),
            multipliers.clone(),
            primes.clone(),
            offsets.clone(),
            7,
            1000,
        );
        for tokens in [
            vec![],
            vec![0],
            vec![1, 2, 3],
            vec![1, 2, 7, 3, 4, 5],
            vec![7, 7, 7],
            vec![248_045, 8678, 198, 24_342, 286],
            vec![-1, 2, -3, 7, 4],
        ] {
            assert_eq!(
                table.rows_for(&tokens),
                bit_plane_rows(&orders, &multipliers, &primes, &offsets, &tokens, 7),
                "{tokens:?}"
            );
        }
    }

    #[test]
    fn a_head_reads_only_its_declared_lags() {
        let orders = vec![2, 3];
        let primes = vec![97, 89];
        let offsets = vec![0, 97];
        let tokens = [3, 5, 8, 13, 21];
        let short = table(
            orders.clone(),
            vec![5, 7, 11],
            primes.clone(),
            offsets.clone(),
            7,
            500,
        );
        let long = table(orders, vec![5, 7, 13], primes, offsets, 7, 500);
        let a = short.rows_for(&tokens);
        let b = long.rows_for(&tokens);
        for (a, b) in a.iter().zip(&b) {
            assert_eq!(a[0], b[0], "order-2 head ignores the third lag");
            assert_ne!(a[1], b[1], "order-3 head reads the third lag");
        }
    }

    #[test]
    fn the_window_restarts_after_the_pad_token() {
        let table = table(
            vec![2, 3],
            vec![
                0x9e37_79b9_7f4a_7c15,
                0xbf58_476d_1ce4_e5b9,
                0x94d0_49bb_1331_11eb,
            ],
            vec![97, 89],
            vec![0, 97],
            7,
            500,
        );
        let tokens = [3, 5, 7, 11, 13, 17];
        let rows = table.rows_for(&tokens);
        // The token equal to the pad id ends its segment; the next token's
        // window reads the pad id, not the token before the boundary.
        assert_eq!(&rows[..3], &table.rows_for(&tokens[..3])[..]);
        assert_eq!(&rows[3..], &table.rows_for(&tokens[3..])[..]);
        // A different pad id is a different segment rule, so the rows move.
        let mut other_pad = table.clone();
        other_pad.pad_token = 11;
        assert_ne!(rows, other_pad.rows_for(&tokens));
    }

    #[test]
    fn geometry_is_refused_before_it_can_hash() {
        let refused = |payload: Payload2EngramTable, needle: &str| {
            let error = PleTable::from_payload2_catalog(&catalog(payload), None)
                .expect_err("malformed hash geometry");
            assert!(
                error.to_string().contains(needle),
                "{needle:?} not in {error}"
            );
        };
        let mut empty = catalog_table(1, 256, 32);
        empty.orders.clear();
        refused(empty, "geometry is empty");

        let mut ragged = catalog_table(1, 256, 32);
        ragged.primes.pop();
        refused(ragged, "ragged");

        let mut no_multiplier = catalog_table(1, 256, 32);
        no_multiplier.multipliers.clear();
        refused(no_multiplier, "look-back shift");

        let mut zero_multiplier = catalog_table(1, 256, 32);
        zero_multiplier.multipliers[1] = 0;
        refused(zero_multiplier, "multiplier 1 is zero");

        let mut zero_prime = catalog_table(1, 256, 32);
        zero_prime.primes[2] = 1;
        refused(zero_prime, "head 2 has prime 1");
    }

    #[test]
    fn barrett_ple_rows_for_keys_and_fetch_match_naive_reference() {
        let naive_rows_for_padded = |t: &PleTable, tokens: &[i64], pad: i64| -> Vec<Vec<u64>> {
            let max_order = t.orders.iter().copied().max().unwrap_or(0) as usize;
            let mut products = vec![0u64; max_order];
            let mut out = Vec::with_capacity(tokens.len());
            let mut seg = 0usize;
            for (pos, &tok) in tokens.iter().enumerate() {
                for (lag, prod) in products.iter_mut().enumerate() {
                    let src = pos.checked_sub(lag).filter(|&s| s >= seg);
                    let val = src.map_or(pad as u64, |s| tokens[s] as u64);
                    *prod = val.wrapping_mul(t.multipliers[lag]);
                }
                let per_head = t
                    .orders
                    .iter()
                    .zip(&t.primes)
                    .zip(&t.offsets)
                    .map(|((&o, &p), &off)| {
                        let mixed = products[..o as usize].iter().fold(0u64, |a, &b| a ^ b);
                        off + mixed % p
                    })
                    .collect();
                out.push(per_head);
                if tok == pad {
                    seg = pos + 1;
                }
            }
            out
        };
        let naive_rows_for_keys = |t: &PleTable, keys: &[u64]| -> Vec<u64> {
            let mut out = Vec::new();
            for &key in keys {
                for (h, &prime) in t.primes.iter().enumerate() {
                    if prime == 0 {
                        continue;
                    }
                    let offset = t.offsets.get(h).copied().unwrap_or(0);
                    out.push((offset + key % prime).min(t.rows.saturating_sub(1)));
                }
            }
            out.sort_unstable();
            out.dedup();
            out
        };

        // 1. Disjoint-increasing order<=3 table + overlapping/clamped order==5 table.
        let disjoint = PleTable {
            layer: 0,
            orders: vec![1, 2, 2, 3, 3],
            primes: vec![1, 2, 17, 20_000_003, 20_000_023],
            offsets: vec![0, 1, 3, 20, 20_000_023],
            multipliers: vec![23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071],
            rows: 40_000_046,
            embedding_width: 160,
            scale_block: 16,
            vocab: 129_280,
            pad_token: 7,
            weights_offset: 0,
            scales_offset: 0,
            weights_bytes: 0,
            scales_bytes: 0,
            weight_row_bytes: 80,
            scale_row_bytes: 10,
        };
        let wide_overlap = PleTable {
            orders: vec![2, 3, 4, 5],
            primes: vec![13, 19, 17, 23],
            offsets: vec![10, 5, 10, 0],
            multipliers: vec![3, 5, 7, 11, 13],
            rows: 22,
            ..disjoint.clone()
        };
        let tokens = [0, 7, 1, 2, 3, 7, 7, -1, 129_279, 42, 99, 7, 100];
        assert_eq!(
            disjoint.rows_for_padded(&tokens, 7),
            naive_rows_for_padded(&disjoint, &tokens, 7)
        );
        assert_eq!(
            wide_overlap.rows_for_padded(&tokens, 7),
            naive_rows_for_padded(&wide_overlap, &tokens, 7)
        );
        let keys = [
            0u64,
            1,
            2,
            17,
            19_999_999,
            20_000_003,
            u64::MAX - 1,
            u64::MAX,
            0xdead_beef_cafe_babe,
        ];
        assert_eq!(
            disjoint.rows_for_keys(&keys),
            naive_rows_for_keys(&disjoint, &keys)
        );
        assert_eq!(
            wide_overlap.rows_for_keys(&keys),
            naive_rows_for_keys(&wide_overlap, &keys)
        );
        // Zero prime + clamp edge case.
        let mut with_zero_prime = wide_overlap.clone();
        with_zero_prime.primes[1] = 0;
        assert_eq!(
            with_zero_prime.rows_for_keys(&keys),
            naive_rows_for_keys(&with_zero_prime, &keys)
        );

        // 2. fetch_rows matches naive per-row read_payload exactly.
        let n_rows = 32u64;
        let wb = 16u64;
        let sb = 4u64;
        let payload: Vec<u8> = (0..(n_rows * (wb + sb)) as usize)
            .map(|i| ((i.wrapping_mul(41) ^ (i >> 3)) & 0xff) as u8)
            .collect();
        let mut man = Vec::new();
        crate::pb::put_u64(&mut man, 1, 4);
        crate::pb::put_bytes(&mut man, 2, &[0x11; 32]);
        crate::pb::put_bytes(&mut man, 3, &[0x22; 32]);
        let hdr = serde_json::json!({
            "__metadata__": {"format": "flare"},
            "flare.payload": {
                "dtype": "U8",
                "shape": [payload.len()],
                "data_offsets": [0, payload.len()],
            },
            "flare.metadata": {
                "dtype": "U8",
                "shape": [man.len()],
                "data_offsets": [payload.len(), payload.len() + man.len()],
            },
        });
        let hdr_bytes = serde_json::to_vec(&hdr).unwrap();
        let mut file_bytes = Vec::new();
        file_bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&hdr_bytes);
        file_bytes.extend_from_slice(&payload);
        file_bytes.extend_from_slice(&man);
        let tmp_path = std::env::temp_dir().join(format!(
            "ember-ple-fetch-test-{}.safetensors",
            std::process::id()
        ));
        std::fs::write(&tmp_path, &file_bytes).unwrap();
        let mut pkg = crate::Package::open(&tmp_path).unwrap();
        let fetch_table = PleTable {
            rows: n_rows,
            weights_offset: 0,
            scales_offset: n_rows * wb,
            weights_bytes: n_rows * wb,
            scales_bytes: n_rows * sb,
            weight_row_bytes: wb,
            scale_row_bytes: sb,
            ..disjoint
        };
        let req = vec![vec![0, 5, 31], vec![12, 0]];
        let (got_w, got_s) = fetch_table.fetch_rows(&mut pkg, &req).unwrap();
        let mut want_w = Vec::new();
        let mut want_s = Vec::new();
        for per in &req {
            for &r in per {
                want_w.extend_from_slice(&pkg.read_payload(r * wb, wb).unwrap());
                want_s.extend_from_slice(&pkg.read_payload(n_rows * wb + r * sb, sb).unwrap());
            }
        }
        let _ = std::fs::remove_file(&tmp_path);
        assert_eq!(got_w, want_w);
        assert_eq!(got_s, want_s);
    }

    #[test]
    fn fetch_rows_coalesced_and_into_match_naive_across_run_patterns() {
        let n_rows = 64u64;
        let wb = 32u64;
        let sb = 8u64;
        let payload: Vec<u8> = (0..(n_rows * (wb + sb)) as usize)
            .map(|i| ((i.wrapping_mul(73) ^ (i >> 4)) & 0xff) as u8)
            .collect();
        let mut man = Vec::new();
        crate::pb::put_u64(&mut man, 1, 4);
        crate::pb::put_bytes(&mut man, 2, &[0x11; 32]);
        crate::pb::put_bytes(&mut man, 3, &[0x22; 32]);
        let hdr = serde_json::json!({
            "__metadata__": {"format": "flare"},
            "flare.payload": {
                "dtype": "U8",
                "shape": [payload.len()],
                "data_offsets": [0, payload.len()],
            },
            "flare.metadata": {
                "dtype": "U8",
                "shape": [man.len()],
                "data_offsets": [payload.len(), payload.len() + man.len()],
            },
        });
        let hdr_bytes = serde_json::to_vec(&hdr).unwrap();
        let mut file_bytes = Vec::new();
        file_bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&hdr_bytes);
        file_bytes.extend_from_slice(&payload);
        file_bytes.extend_from_slice(&man);
        let tmp_path = std::env::temp_dir().join(format!(
            "ember-ple-coalesce-test-{}.safetensors",
            std::process::id()
        ));
        std::fs::write(&tmp_path, &file_bytes).unwrap();
        let mut pkg = crate::Package::open(&tmp_path).unwrap();
        let table = PleTable {
            layer: 0,
            orders: vec![2, 2],
            primes: vec![17, 19],
            offsets: vec![0, 17],
            multipliers: vec![3, 5],
            rows: n_rows,
            embedding_width: wb * 2,
            scale_block: (wb * 2) / sb,
            vocab: 1024,
            pad_token: 0,
            weights_offset: 0,
            scales_offset: n_rows * wb,
            weights_bytes: n_rows * wb,
            scales_bytes: n_rows * sb,
            weight_row_bytes: wb,
            scale_row_bytes: sb,
        };

        let cases: Vec<Vec<Vec<u64>>> = vec![
            vec![],
            vec![vec![], vec![]],
            vec![vec![7]],
            vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]], // contiguous across token boundary
            vec![vec![10, 11, 11, 12, 3, 2, 1], vec![0, 1, 63, 0]], // dups + descending + wrap
            vec![(0..n_rows).collect()],
        ];
        let mut reuse_w = Vec::new();
        let mut reuse_s = Vec::new();
        for case in &cases {
            let (got_w, got_s) = table.fetch_rows(&mut pkg, case).unwrap();
            let flat: Vec<u64> = case.iter().flat_map(|v| v.iter().copied()).collect();
            let (slice_w, slice_s) = table.fetch_rows_slice(&mut pkg, &flat).unwrap();
            table
                .fetch_rows_into(&mut pkg, &flat, &mut reuse_w, &mut reuse_s)
                .unwrap();
            let mut want_w = Vec::new();
            let mut want_s = Vec::new();
            for &r in &flat {
                want_w.extend_from_slice(&pkg.read_payload(r * wb, wb).unwrap());
                want_s.extend_from_slice(&pkg.read_payload(n_rows * wb + r * sb, sb).unwrap());
            }
            assert_eq!(got_w, want_w);
            assert_eq!(got_s, want_s);
            assert_eq!(slice_w, want_w);
            assert_eq!(slice_s, want_s);
            assert_eq!(reuse_w, want_w);
            assert_eq!(reuse_s, want_s);
        }
        // Shrinking after a large fetch must truncate cleanly.
        table
            .fetch_rows_into(&mut pkg, &[5, 6], &mut reuse_w, &mut reuse_s)
            .unwrap();
        assert_eq!(reuse_w.len(), 2 * wb as usize);
        assert_eq!(reuse_s.len(), 2 * sb as usize);
        // Overflowing row index returns a typed Container error rather than panicking.
        assert!(table.fetch_rows_slice(&mut pkg, &[u64::MAX]).is_err());
        let _ = std::fs::remove_file(&tmp_path);
    }

    fn synthetic_table(
        orders: &[u64],
        multipliers: &[u64],
        primes: &[u64],
        offsets: &[u64],
    ) -> Vec<u8> {
        let packed = |values: &[u64]| {
            let mut bytes = Vec::new();
            for &value in values {
                crate::pb::put_varint(&mut bytes, value);
            }
            bytes
        };
        let mut table = Vec::new();
        crate::pb::put_bytes(&mut table, 2, &packed(orders));
        crate::pb::put_bytes(&mut table, 3, &packed(multipliers));
        crate::pb::put_bytes(&mut table, 4, &packed(primes));
        crate::pb::put_bytes(&mut table, 5, &packed(offsets));
        table
    }

    fn synthetic_manifest(rows: u64, planes: &[(u32, u64)], table: &[u8]) -> Vec<u8> {
        let mut plan = Vec::new();
        crate::pb::put_u64(&mut plan, 2, rows);
        crate::pb::put_u64(&mut plan, 3, 160);
        crate::pb::put_u64(&mut plan, 4, 16);
        for &(field, size) in planes {
            let mut plane = Vec::new();
            crate::pb::put_u64(&mut plane, 2, size);
            crate::pb::put_msg(&mut plan, field, &plane);
        }
        crate::pb::put_msg(&mut plan, 7, table);

        let mut engram = Vec::new();
        crate::pb::put_u64(&mut engram, 2, 2);
        crate::pb::put_u64(&mut engram, 3, 32);
        crate::pb::put_msg(&mut engram, 4, &plan);

        let mut info = Vec::new();
        crate::pb::put_msg(&mut info, 6, &engram);

        let mut facts = Vec::new();
        crate::pb::put_msg(&mut facts, 1, &info);

        let mut manifest = Vec::new();
        crate::pb::put_u64(&mut manifest, 1, 4);
        crate::pb::put_bytes(&mut manifest, 2, &[0x11; 32]);
        crate::pb::put_bytes(&mut manifest, 3, &[0x22; 32]);
        for id in 1u64..=4 {
            let payload = if id == 1 { facts.as_slice() } else { &[] };
            let mut section = Vec::new();
            crate::pb::put_u64(&mut section, 1, id);
            crate::pb::put_bytes(&mut section, 2, payload);
            crate::pb::put_msg(&mut manifest, 4, &section);
        }
        manifest
    }

    #[test]
    fn manifest_hash_geometry_and_plane_sums_are_bounded() {
        let wide = synthetic_table(&[(1u64 << 32) + 2], &[1, 3], &[101], &[0]);
        let raw = synthetic_manifest(1000, &[(5, 80), (6, 10)], &wide);
        let manifest = crate::manifest::Manifest::parse(&raw).unwrap();
        let error = PleTable::from_manifest(&manifest)
            .expect_err("an order wider than u32 must be refused, not truncated to 2");
        assert!(error.to_string().contains("wider than u32"), "{error}");

        let valid = synthetic_table(&[2], &[1, 3], &[101], &[0]);
        let raw = synthetic_manifest(1000, &[(5, u64::MAX), (5, u64::MAX), (6, 10)], &valid);
        let manifest = crate::manifest::Manifest::parse(&raw).unwrap();
        let error = PleTable::from_manifest(&manifest)
            .expect_err("plane sizes whose sum overflows u64 must be refused");
        assert!(error.to_string().contains("overflows u64"), "{error}");

        let out_of_range = synthetic_table(&[2], &[1, 3], &[101], &[50]);
        let raw = synthetic_manifest(100, &[(5, 80), (6, 10)], &out_of_range);
        let manifest = crate::manifest::Manifest::parse(&raw).unwrap();
        let error = PleTable::from_manifest(&manifest)
            .expect_err("a head range ending past the declared rows must be refused");
        let message = error.to_string();
        assert!(
            message.contains("outside the 100 declared row(s)"),
            "{message}"
        );
    }
}
