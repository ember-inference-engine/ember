//! Compact staging: one launch's rows, per table, in token order.
//!
//! For each table the consuming launch binds three buffers (all validated by
//! the package gate as `[tokens·heads, row]`, `[tokens·heads, scale]` and
//! `[tokens, heads]` i64):
//!
//! * `weight_buffer` — every requested row's weight bytes, **sequentially**:
//!   position `p`, column `c` lands at `(p·heads + c)·row_bytes`, never at
//!   `row_id·row_bytes` (that scatter is the Qwen row-cache contract, a
//!   different family);
//! * `scale_buffer` — the same layout for scale bytes;
//! * `hash_buffer` — the row ids themselves as little-endian i64 words,
//!   `[position][column]`.
//!
//! Order and duplicates are preserved: two equal tokens stage the same row
//! twice, at both of their positions.

use super::{EngramCatalog, RowReadPool, RowSource, DEAD_ROW};
use crate::Result;

/// One table's staged launch.
#[derive(Debug, Clone)]
pub struct TableStaging {
    /// The table's signed layer.
    pub layer: u32,
    /// Row ids per position, row-major `[position][column]`.
    pub row_ids: Vec<u64>,
    /// `(weight buffer bytes, scale buffer bytes)` in compact layout.
    pub weights: Vec<u8>,
    pub scales: Vec<u8>,
    /// Little-endian i64 words for the hash buffer: the row ids in the same
    /// order.
    pub hash_words: Vec<u8>,
}

/// Every table's staged launch, in catalog order.
#[derive(Debug, Clone, Default)]
pub struct LaunchStaging {
    pub tables: Vec<TableStaging>,
}

/// One table's mailbox staging: the rows a device hash window names.
#[derive(Debug, Clone, Default)]
pub struct MailboxTableStaging {
    /// The table's signed layer.
    pub layer: u32,
    /// Positions this staging covers (`ids.len() / heads`).
    pub rows: usize,
    /// `(weight buffer bytes, scale buffer bytes)` in compact layout.
    pub weights: Vec<u8>,
    pub scales: Vec<u8>,
}

/// Every table's mailbox staging, in catalog order.
#[derive(Debug, Clone, Default)]
pub struct MailboxStaging {
    pub tables: Vec<MailboxTableStaging>,
}

impl TableStaging {
    /// Token positions this staging covers.
    #[must_use]
    pub fn positions(&self, heads: usize) -> usize {
        self.row_ids.len() / heads.max(1)
    }

    /// Heap bytes this staging owns (weights, scales, ids and hash words).
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.row_ids.len() * 8 + self.weights.len() + self.scales.len() + self.hash_words.len()
    }

    /// Append another staging of the same table, preserving position order.
    /// Both sides must come from the same contiguous block sequence; this is
    /// how a range spanning two read-ahead blocks becomes one launch.
    pub fn append(&mut self, other: &Self) {
        debug_assert_eq!(self.layer, other.layer);
        self.row_ids.extend_from_slice(&other.row_ids);
        self.weights.extend_from_slice(&other.weights);
        self.scales.extend_from_slice(&other.scales);
        self.hash_words.extend_from_slice(&other.hash_words);
    }

    /// Slice token positions `[start, end)` out of this compact staging.
    ///
    /// The layout is `[position][column]`, so a ladder chunk that consumed
    /// rows `[start, end)` of the prompt is one contiguous byte range per
    /// buffer. This is what lets one submitted gather produce a whole
    /// prompt's rows and each prefill launch stage only its own chunk.
    #[must_use]
    pub fn slice_positions(&self, heads: usize, start: usize, end: usize) -> Self {
        let heads = heads.max(1);
        let positions = self.positions(heads);
        let start = start.min(positions);
        let end = end.min(positions).max(start);
        let weight_row = if self.row_ids.is_empty() {
            0
        } else {
            self.weights.len() / self.row_ids.len()
        };
        let scale_row = if self.row_ids.is_empty() {
            0
        } else {
            self.scales.len() / self.row_ids.len()
        };
        let ids = &self.row_ids[start * heads..end * heads];
        let hash = &self.hash_words[start * heads * 8..end * heads * 8];
        Self {
            layer: self.layer,
            row_ids: ids.to_vec(),
            weights: self.weights[start * heads * weight_row..end * heads * weight_row].to_vec(),
            scales: self.scales[start * heads * scale_row..end * heads * scale_row].to_vec(),
            hash_words: hash.to_vec(),
        }
    }
}

impl LaunchStaging {
    /// Slice token positions `[start, end)` out of every table's staging.
    #[must_use]
    pub fn slice_positions(&self, catalog: &EngramCatalog, start: usize, end: usize) -> Self {
        let mut tables = Vec::with_capacity(self.tables.len());
        for table in &self.tables {
            let heads = catalog
                .layer(table.layer)
                .map_or(1, |catalog_table| catalog_table.staged_heads());
            tables.push(table.slice_positions(heads, start, end));
        }
        Self { tables }
    }
}

impl LaunchStaging {
    /// The staging for one table, from its hasher and row source.
    pub fn one(
        layer: u32,
        row_ids: Vec<u64>,
        heads: usize,
        source: &mut RowSource,
    ) -> Result<TableStaging> {
        let (weights, scales) = stage_live_rows(&row_ids, |rows| source.stage(rows))?;
        Ok(Self::table(layer, row_ids, heads, weights, scales))
    }

    /// The staging for one table, with its coalesced misses read by `pool`.
    pub fn one_pooled(
        layer: u32,
        row_ids: Vec<u64>,
        heads: usize,
        source: &mut RowSource,
        pool: &RowReadPool,
    ) -> Result<TableStaging> {
        let (weights, scales) = stage_live_rows(&row_ids, |rows| source.stage_pooled(rows, pool))?;
        Ok(Self::table(layer, row_ids, heads, weights, scales))
    }

    fn table(
        layer: u32,
        row_ids: Vec<u64>,
        heads: usize,
        weights: Vec<u8>,
        scales: Vec<u8>,
    ) -> TableStaging {
        // `DEAD_ROW as i64` is -1, the id the device publishes for a head
        // this rank does not own.
        let mut hash_words = vec![0u8; row_ids.len() * 8];
        for (dst, &row) in hash_words.chunks_exact_mut(8).zip(&row_ids) {
            dst.copy_from_slice(&(row as i64).to_le_bytes());
        }
        debug_assert_eq!(row_ids.len() % heads.max(1), 0);
        TableStaging {
            layer,
            row_ids,
            weights,
            scales,
            hash_words,
        }
    }
}

/// Stage `row_ids` through `stage`, zero-filling every [`DEAD_ROW`] position
/// (a head another rank owns) in both planes. Ids without such a position
/// stage exactly as before, with no copy.
fn stage_live_rows(
    row_ids: &[u64],
    stage: impl FnOnce(&[u64]) -> Result<(Vec<u8>, Vec<u8>)>,
) -> Result<(Vec<u8>, Vec<u8>)> {
    if !row_ids.contains(&DEAD_ROW) {
        return stage(row_ids);
    }
    // A dead position reads selected row 0 and is then zeroed: the stager keeps
    // one output row per id, so substituting a real row is cheaper than a
    // second gather path. Row 0 always exists (`selected_rows > 0`).
    let live: Vec<u64> = row_ids
        .iter()
        .map(|&row| if row == DEAD_ROW { 0 } else { row })
        .collect();
    let (mut weights, mut scales) = stage(&live)?;
    let weight_row = weights.len() / row_ids.len();
    let scale_row = scales.len() / row_ids.len();
    for (position, _) in row_ids
        .iter()
        .enumerate()
        .filter(|(_, &row)| row == DEAD_ROW)
    {
        weights[position * weight_row..(position + 1) * weight_row].fill(0);
        scales[position * scale_row..(position + 1) * scale_row].fill(0);
    }
    Ok((weights, scales))
}

/// Minimum token/window count to justify fanning out multi-table Engram
/// staging across threads.
const PARALLEL_TABLE_MIN_ITEMS: usize = 16;

impl EngramCatalog {
    /// Hash `tokens` and stage every table's rows for one consuming launch.
    /// `sources` must be in catalog order (one per table); a DEAD token is a
    /// negative id (see [`super::DEAD`]).
    pub fn stage_launch(&self, sources: &mut [RowSource], tokens: &[i64]) -> Result<LaunchStaging> {
        let hashers = self.hashers()?;
        if sources.len() != hashers.len() {
            return Err(crate::Error::Manifest(format!(
                "Engram catalog declares {} table(s) but {} row source(s) were given",
                hashers.len(),
                sources.len()
            )));
        }
        if hashers.len() >= 2 && tokens.len() >= PARALLEL_TABLE_MIN_ITEMS {
            let results: Vec<Result<TableStaging>> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(hashers.len());
                for (hasher, source) in hashers.iter().zip(sources.iter_mut()) {
                    handles.push(scope.spawn(move || {
                        let row_ids = hasher.row_ids(tokens)?;
                        LaunchStaging::one(hasher.layer(), row_ids, hasher.heads(), source)
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().expect("engram stage_launch worker panicked"))
                    .collect()
            });
            let tables = results.into_iter().collect::<Result<Vec<_>>>()?;
            return Ok(LaunchStaging { tables });
        }
        let mut tables = Vec::with_capacity(hashers.len());
        for (hasher, source) in hashers.iter().zip(sources.iter_mut()) {
            let row_ids = hasher.row_ids(tokens)?;
            let staged = LaunchStaging::one(hasher.layer(), row_ids, hasher.heads(), source)?;
            tables.push(staged);
        }
        Ok(LaunchStaging { tables })
    }
}

impl EngramCatalog {
    /// Stage the compact rows a device hash window names. `ids` is row-major
    /// `[position][column]` with DEAD = -1; the count must divide by each
    /// table's heads. The hash buffer is device-written and not produced here.
    ///
    /// This is the mailbox path: the device hashes, so no token map or hasher
    /// is consulted and only the catalog's per-table geometry is used.
    pub fn stage_mailbox(&self, sources: &mut [RowSource], ids: &[i64]) -> Result<MailboxStaging> {
        if sources.len() != self.tables.len() {
            return Err(crate::Error::Manifest(format!(
                "Engram catalog declares {} table(s) but {} row source(s) were given",
                self.tables.len(),
                sources.len()
            )));
        }
        for table in &self.tables {
            let heads = table.staged_heads().max(1);
            if !ids.len().is_multiple_of(heads) {
                return Err(crate::Error::Manifest(format!(
                    "Engram table {} hash count {} is not divisible by its {heads} head(s)",
                    table.layer,
                    ids.len()
                )));
            }
        }
        if self.tables.len() >= 2 && ids.len() >= PARALLEL_TABLE_MIN_ITEMS {
            let results: Vec<Result<MailboxTableStaging>> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(self.tables.len());
                for (table, source) in self.tables.iter().zip(sources.iter_mut()) {
                    let heads = table.staged_heads().max(1);
                    let layer = table.layer;
                    handles.push(scope.spawn(move || {
                        let (weights, scales) = source.stage_ids(ids)?;
                        Ok(MailboxTableStaging {
                            layer,
                            rows: ids.len() / heads,
                            weights,
                            scales,
                        })
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().expect("engram stage_mailbox worker panicked"))
                    .collect()
            });
            let tables = results.into_iter().collect::<Result<Vec<_>>>()?;
            return Ok(MailboxStaging { tables });
        }
        let mut tables = Vec::with_capacity(self.tables.len());
        for (table, source) in self.tables.iter().zip(sources.iter_mut()) {
            let heads = table.staged_heads().max(1);
            let (weights, scales) = source.stage_ids(ids)?;
            tables.push(MailboxTableStaging {
                layer: table.layer,
                rows: ids.len() / heads,
                weights,
                scales,
            });
        }
        Ok(MailboxStaging { tables })
    }
}

impl EngramCatalog {
    /// Hash independent token windows and stage every table's rows for one
    /// batched consuming launch. Each window hashes with its own sequence
    /// start (the reference hashes batch rows independently); the staged
    /// layout is the concatenation `[window 0 positions, window 1, …]`,
    /// which is exactly the `[packed tokens · heads, row]` shape a batch
    /// launch binds.
    pub fn stage_launch_windows(
        &self,
        sources: &mut [RowSource],
        windows: &[&[i64]],
    ) -> Result<LaunchStaging> {
        let hashers = self.hashers()?;
        if sources.len() != hashers.len() {
            return Err(crate::Error::Manifest(format!(
                "Engram catalog declares {} table(s) but {} row source(s) were given",
                hashers.len(),
                sources.len()
            )));
        }
        let total_tokens: usize = windows.iter().map(|window| window.len()).sum();
        if hashers.len() >= 2 && total_tokens >= PARALLEL_TABLE_MIN_ITEMS {
            let results: Vec<Result<TableStaging>> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(hashers.len());
                for (hasher, source) in hashers.iter().zip(sources.iter_mut()) {
                    handles.push(scope.spawn(move || {
                        let mut row_ids = Vec::with_capacity(total_tokens * hasher.heads());
                        for window in windows {
                            hasher.push_row_ids(window, &mut row_ids)?;
                        }
                        LaunchStaging::one(hasher.layer(), row_ids, hasher.heads(), source)
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| {
                        h.join()
                            .expect("engram stage_launch_windows worker panicked")
                    })
                    .collect()
            });
            let tables = results.into_iter().collect::<Result<Vec<_>>>()?;
            return Ok(LaunchStaging { tables });
        }
        let mut tables = Vec::with_capacity(hashers.len());
        for (hasher, source) in hashers.iter().zip(sources.iter_mut()) {
            let mut row_ids = Vec::with_capacity(total_tokens * hasher.heads());
            for window in windows {
                hasher.push_row_ids(window, &mut row_ids)?;
            }
            tables.push(LaunchStaging::one(
                hasher.layer(),
                row_ids,
                hasher.heads(),
                source,
            )?);
        }
        Ok(LaunchStaging { tables })
    }

    /// Stage **one row per window**, the hash of that window's last position.
    ///
    /// A speculative launch reads the table at its packed token positions. A
    /// width-one continuation packs exactly one token per lane, so lane `r`
    /// reads compact position `r`; a one-lane packed round reads position 0.
    /// In both cases the only row the host can know before the launch is the
    /// pending token's, and this method produces exactly that row per window
    /// (the window is the pending token plus up to three committed
    /// predecessors, so its last position has the reference's n-gram
    /// context). Draft positions are generated inside the captured program
    /// and belong to the `engram_<layer>_requests` mailbox
    /// (`helios/src/engram.rs:660-700`).
    pub fn stage_launch_pending_rows(
        &self,
        sources: &mut [RowSource],
        windows: &[&[i64]],
    ) -> Result<LaunchStaging> {
        let hashers = self.hashers()?;
        if sources.len() != hashers.len() {
            return Err(crate::Error::Manifest(format!(
                "Engram catalog declares {} table(s) but {} row source(s) were given",
                hashers.len(),
                sources.len()
            )));
        }
        for (at, window) in windows.iter().enumerate() {
            if window.is_empty() {
                return Err(crate::Error::Manifest(format!(
                    "Engram pending window {at} is empty; the pending token is missing"
                )));
            }
        }
        if hashers.len() >= 2 && windows.len() >= PARALLEL_TABLE_MIN_ITEMS {
            let results: Vec<Result<TableStaging>> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(hashers.len());
                for (hasher, source) in hashers.iter().zip(sources.iter_mut()) {
                    handles.push(scope.spawn(move || {
                        let heads = hasher.heads().max(1);
                        let mut row_ids = Vec::with_capacity(windows.len() * heads);
                        for window in windows {
                            let before = row_ids.len();
                            hasher.push_row_ids_last(window, &mut row_ids)?;
                            debug_assert_eq!(row_ids.len() - before, heads);
                        }
                        LaunchStaging::one(hasher.layer(), row_ids, heads, source)
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| {
                        h.join()
                            .expect("engram stage_launch_pending_rows worker panicked")
                    })
                    .collect()
            });
            let tables = results.into_iter().collect::<Result<Vec<_>>>()?;
            return Ok(LaunchStaging { tables });
        }
        let mut tables = Vec::with_capacity(hashers.len());
        for (hasher, source) in hashers.iter().zip(sources.iter_mut()) {
            let heads = hasher.heads().max(1);
            let mut row_ids = Vec::with_capacity(windows.len() * heads);
            for window in windows {
                let before = row_ids.len();
                hasher.push_row_ids_last(window, &mut row_ids)?;
                debug_assert_eq!(row_ids.len() - before, heads);
            }
            tables.push(LaunchStaging::one(hasher.layer(), row_ids, heads, source)?);
        }
        Ok(LaunchStaging { tables })
    }

    /// [`Self::stage_launch_pending_rows`], with each table's coalesced
    /// misses read by its [`RowReadPool`]. `pools` is in catalog order, one
    /// pool per table; staging order, row ids and bytes are identical to the
    /// sequential method.
    pub fn stage_launch_pending_rows_pooled(
        &self,
        sources: &mut [RowSource],
        pools: &[RowReadPool],
        windows: &[&[i64]],
    ) -> Result<LaunchStaging> {
        let hashers = self.hashers()?;
        if sources.len() != hashers.len() {
            return Err(crate::Error::Manifest(format!(
                "Engram catalog declares {} table(s) but {} row source(s) were given",
                hashers.len(),
                sources.len()
            )));
        }
        if pools.len() != hashers.len() {
            return Err(crate::Error::Manifest(format!(
                "Engram catalog declares {} table(s) but {} row read pool(s) were given",
                hashers.len(),
                pools.len()
            )));
        }
        for (at, window) in windows.iter().enumerate() {
            if window.is_empty() {
                return Err(crate::Error::Manifest(format!(
                    "Engram pending window {at} is empty; the pending token is missing"
                )));
            }
        }
        if hashers.len() >= 2 && windows.len() >= PARALLEL_TABLE_MIN_ITEMS {
            let results: Vec<Result<TableStaging>> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(hashers.len());
                for ((hasher, source), pool) in
                    hashers.iter().zip(sources.iter_mut()).zip(pools.iter())
                {
                    handles.push(scope.spawn(move || {
                        let heads = hasher.heads().max(1);
                        let mut row_ids = Vec::with_capacity(windows.len() * heads);
                        for window in windows {
                            let before = row_ids.len();
                            hasher.push_row_ids_last(window, &mut row_ids)?;
                            debug_assert_eq!(row_ids.len() - before, heads);
                        }
                        LaunchStaging::one_pooled(hasher.layer(), row_ids, heads, source, pool)
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| {
                        h.join()
                            .expect("engram stage_launch_pending_rows_pooled worker panicked")
                    })
                    .collect()
            });
            let tables = results.into_iter().collect::<Result<Vec<_>>>()?;
            return Ok(LaunchStaging { tables });
        }
        let mut tables = Vec::with_capacity(hashers.len());
        for ((hasher, source), pool) in hashers.iter().zip(sources.iter_mut()).zip(pools.iter()) {
            let heads = hasher.heads().max(1);
            let mut row_ids = Vec::with_capacity(windows.len() * heads);
            for window in windows {
                let before = row_ids.len();
                hasher.push_row_ids_last(window, &mut row_ids)?;
                debug_assert_eq!(row_ids.len() - before, heads);
            }
            tables.push(LaunchStaging::one_pooled(
                hasher.layer(),
                row_ids,
                heads,
                source,
                pool,
            )?);
        }
        Ok(LaunchStaging { tables })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engram::{
        Encoding, EngramRowLayout, EngramTable, HashGeometry, HashMethod, PlaneRef,
    };

    /// Two tiny FP8 tables with pattern planes, hashed through the golden
    /// constants but with 2-value primes so both tables stay small.
    fn small_catalog() -> (EngramCatalog, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
        let rows = 96u64;
        let make = |seed: u64| -> Vec<u8> {
            (0..rows)
                .flat_map(|row| std::iter::repeat_n((row % 251) as u8 ^ seed as u8, 256))
                .collect()
        };
        let weights_1 = make(1);
        let scales_1 = (0..rows)
            .flat_map(|row| std::iter::repeat_n(row as u8, 8))
            .collect();
        let weights_14 = make(2);
        let scales_14 = (0..rows)
            .flat_map(|row| std::iter::repeat_n((row ^ 0x5a) as u8, 8))
            .collect();
        let mut primes = Vec::new();
        let mut offsets = Vec::new();
        let mut running = 0u64;
        for _ in 0..24 {
            primes.push(2u64);
            offsets.push(running);
            running += 2;
        }
        let table = |layer: u32| EngramTable {
            layer,
            rows,
            width: 256,
            scale_block: 32,
            encoding: Encoding::Fp8E4m3E8m0,
            weights: PlaneRef {
                offset: 0,
                bytes: rows * 256,
            },
            scales: PlaneRef {
                offset: rows * 256,
                bytes: rows * 8,
            },
            hash: HashGeometry {
                method: HashMethod::XorModulo,
                orders: [2u32, 3, 4]
                    .iter()
                    .flat_map(|order| std::iter::repeat_n(*order, 8))
                    .collect(),
                multipliers: vec![1 + u64::from(layer), 3 + u64::from(layer), 5, 7],
                primes: primes.clone(),
                offsets: offsets.clone(),
            },
            buffers: Default::default(),
            selected: crate::engram::SelectedSpan {
                rank: 0,
                first_row: 0,
                rows,
            },
            global_scale: 0.0,
            row_layout: Default::default(),
            staged: None,
        };
        let token_map: Vec<u32> = (0..48).map(|token| (token * 7) % 96 / 3).collect();
        let catalog = EngramCatalog {
            token_map: token_map.clone(),
            pad_token_id: 2,
            compressed_vocabulary: 32,
            tables: vec![table(1), table(14)],
        };
        (catalog, weights_1, scales_1, weights_14, scales_14)
    }

    #[test]
    fn stage_launch_is_compact_and_byte_equal_for_both_tables() {
        let (catalog, weights_1, scales_1, weights_14, scales_14) = small_catalog();
        let mut sources = vec![
            crate::engram::RowSource::ram(1, 96, 256, 8, weights_1.clone(), scales_1.clone())
                .expect("source"),
            crate::engram::RowSource::ram(14, 96, 256, 8, weights_14.clone(), scales_14.clone())
                .expect("source"),
        ];
        let tokens = [3i64, 4, 3, 9];
        let staged = catalog
            .stage_launch(&mut sources, &tokens)
            .expect("staging");
        assert_eq!(staged.tables.len(), 2);
        assert_eq!(staged.tables[0].layer, 1);
        assert_eq!(staged.tables[1].layer, 14);
        for (table, weights, scales) in [
            (&staged.tables[0], &weights_1, &scales_1),
            (&staged.tables[1], &weights_14, &scales_14),
        ] {
            assert_eq!(table.row_ids.len(), tokens.len() * 24);
            assert_eq!(table.weights.len(), tokens.len() * 24 * 256);
            assert_eq!(table.scales.len(), tokens.len() * 24 * 8);
            assert_eq!(table.hash_words.len(), tokens.len() * 24 * 8);
            for (index, &row) in table.row_ids.iter().enumerate() {
                assert_eq!(
                    &table.weights[index * 256..(index + 1) * 256],
                    &weights[row as usize * 256..(row as usize + 1) * 256],
                    "weights of staged position {index} (row {row})"
                );
                assert_eq!(
                    &table.scales[index * 8..(index + 1) * 8],
                    &scales[row as usize * 8..(row as usize + 1) * 8],
                    "scales of staged position {index} (row {row})"
                );
                let word = i64::from_le_bytes(
                    table.hash_words[index * 8..(index + 1) * 8]
                        .try_into()
                        .unwrap(),
                );
                assert_eq!(word, row as i64);
            }
            // Sequential, not row-id scattered: two positions hashing the
            // same row keep both copies, in order.
            if table.row_ids[0] == table.row_ids[2 * 24] {
                assert_eq!(
                    &table.weights[0..256],
                    &table.weights[2 * 24 * 256..2 * 24 * 256 + 256]
                );
            }
        }
    }

    #[test]
    fn unowned_heads_stage_zero_rows_and_the_device_dead_id() {
        // Rank 0 of a head-partitioned table whose span holds heads 0..12:
        // heads 12..24 belong to another rank and stage as zero rows with
        // hash word -1, the id the device remap publishes for them.
        let (mut catalog, weights_1, scales_1, weights_14, scales_14) = small_catalog();
        catalog.tables[0].row_layout = crate::engram::EngramRowLayout::HeadPartitioned;
        catalog.tables[0].selected.rows = 24;
        let mut sources = vec![
            crate::engram::RowSource::ram(1, 96, 256, 8, weights_1.clone(), scales_1.clone())
                .expect("source"),
            crate::engram::RowSource::ram(14, 96, 256, 8, weights_14, scales_14).expect("source"),
        ];
        let tokens = [3i64, 4, 3, 9];
        let staged = catalog
            .stage_launch(&mut sources, &tokens)
            .expect("staging");
        let table = &staged.tables[0];
        assert_eq!(table.row_ids.len(), tokens.len() * 24);
        for (index, &row) in table.row_ids.iter().enumerate() {
            let word = i64::from_le_bytes(
                table.hash_words[index * 8..(index + 1) * 8]
                    .try_into()
                    .unwrap(),
            );
            let weights = &table.weights[index * 256..(index + 1) * 256];
            let scales = &table.scales[index * 8..(index + 1) * 8];
            if index % 24 < 12 {
                assert!(row < 24, "owned position {index} row {row}");
                assert_eq!(word, row as i64);
                assert_eq!(
                    weights,
                    &weights_1[row as usize * 256..(row as usize + 1) * 256]
                );
                assert_eq!(scales, &scales_1[row as usize * 8..(row as usize + 1) * 8]);
            } else {
                assert_eq!(row, DEAD_ROW, "unowned position {index}");
                assert_eq!(word, -1);
                assert!(weights.iter().chain(scales).all(|&byte| byte == 0));
            }
        }
        // The span-local table beside it stages every head.
        assert!(!staged.tables[1].row_ids.contains(&DEAD_ROW));
    }

    #[test]
    fn pending_rows_are_one_per_window_and_the_last_position() {
        let (catalog, weights_1, scales_1, weights_14, scales_14) = small_catalog();
        let a = [3i64, 4, 5, 9];
        let b = [7i64, 8, 9, 9];
        let mut full_sources = vec![
            crate::engram::RowSource::ram(1, 96, 256, 8, weights_1.clone(), scales_1.clone())
                .expect("source"),
            crate::engram::RowSource::ram(14, 96, 256, 8, weights_14.clone(), scales_14.clone())
                .expect("source"),
        ];
        let full = catalog
            .stage_launch_windows(&mut full_sources, &[&a, &b])
            .expect("full staging");
        let mut pending_sources = vec![
            crate::engram::RowSource::ram(1, 96, 256, 8, weights_1, scales_1).expect("source"),
            crate::engram::RowSource::ram(14, 96, 256, 8, weights_14, scales_14).expect("source"),
        ];
        let pending = catalog
            .stage_launch_pending_rows(&mut pending_sources, &[&a, &b])
            .expect("pending staging");
        assert_eq!(pending.tables.len(), 2);
        for (table, full) in pending.tables.iter().zip(&full.tables) {
            let heads = 24;
            assert_eq!(table.row_ids.len(), 2 * heads);
            assert_eq!(table.weights.len(), 2 * heads * 256);
            assert_eq!(table.scales.len(), 2 * heads * 8);
            assert_eq!(table.hash_words.len(), 2 * heads * 8);
            assert_eq!(
                &table.row_ids[..heads],
                &full.row_ids[(a.len() - 1) * heads..a.len() * heads],
                "window a's last position"
            );
            assert_eq!(
                &table.row_ids[heads..],
                &full.row_ids[(a.len() + b.len() - 1) * heads..(a.len() + b.len()) * heads],
                "window b's last position"
            );
        }
    }

    #[test]
    fn slice_positions_is_the_compact_range_for_its_tokens() {
        // Two tokens × two heads, distinct bytes per position and column.
        let heads = 2usize;
        let staging = TableStaging {
            layer: 7,
            row_ids: vec![10, 11, 12, 13],
            // Four bytes of weights per row (two rows per position).
            weights: (0u8..16).collect(),
            // 2-byte scales per row, same order.
            scales: vec![1, 2, 3, 4, 5, 6, 7, 8],
            hash_words: vec![
                10, 0, 0, 0, 0, 0, 0, 0, 11, 0, 0, 0, 0, 0, 0, 0, 12, 0, 0, 0, 0, 0, 0, 0, 13, 0,
                0, 0, 0, 0, 0, 0,
            ],
        };
        let second = staging.slice_positions(heads, 1, 2);
        assert_eq!(second.layer, 7);
        assert_eq!(second.row_ids, vec![12, 13]);
        assert_eq!(second.weights, vec![8, 9, 10, 11, 12, 13, 14, 15]);
        assert_eq!(second.scales, vec![5, 6, 7, 8]);
        assert_eq!(second.hash_words.len(), 16);
        // Slicing a block out of a larger staging and appending the next
        // block reproduces the larger staging's buffers in position order.
        let mut joined = staging.slice_positions(heads, 0, 1);
        joined.append(&second);
        assert_eq!(joined.row_ids, staging.row_ids);
        assert_eq!(joined.weights, staging.weights);
        assert_eq!(joined.scales, staging.scales);
    }

    #[test]
    fn batch_windows_hash_independently_and_stage_concatenated() {
        let (catalog, weights_1, scales_1, weights_14, scales_14) = small_catalog();
        let mut sources = vec![
            crate::engram::RowSource::ram(1, 96, 256, 8, weights_1, scales_1).expect("source"),
            crate::engram::RowSource::ram(14, 96, 256, 8, weights_14, scales_14).expect("source"),
        ];
        let lanes: [&[i64]; 2] = [&[3, 4, 5], &[9, 3, 4, 5]];
        let batched = catalog
            .stage_launch_windows(&mut sources, &lanes)
            .expect("batched staging");
        // Each lane alone must produce its own rows: the batched output is
        // the concatenation, and lane 0's block is identical either way.
        let alone = catalog
            .stage_launch(&mut sources, lanes[0])
            .expect("solo staging");
        for (batched_table, alone_table) in batched.tables.iter().zip(alone.tables.iter()) {
            assert_eq!(batched_table.layer, alone_table.layer);
            assert_eq!(batched_table.row_ids.len(), 7 * 24);
            assert_eq!(&batched_table.row_ids[0..3 * 24], &alone_table.row_ids[..]);
        }
        // The second lane starts fresh: its first position pads its
        // look-backs even though lane 0 supplied predecessors.
        let lane1_batched = &batched.tables[0].row_ids[3 * 24..];
        let lane1_alone = catalog.tables[0]
            .hasher(&catalog)
            .expect("hasher")
            .row_ids(lanes[1])
            .expect("rows");
        assert_eq!(lane1_batched, &lane1_alone[..]);
    }

    #[test]
    fn pooled_pending_staging_matches_the_sequential_method() {
        let (catalog, weights_1, scales_1, weights_14, scales_14) = small_catalog();
        let a = [3i64, 4, 5, 9];
        // A one-token window is a legitimate pending launch.
        let b = [7i64];
        let windows: [&[i64]; 2] = [&a, &b];

        let mut sequential_sources = vec![
            crate::engram::RowSource::ram(1, 96, 256, 8, weights_1.clone(), scales_1.clone())
                .expect("source"),
            crate::engram::RowSource::ram(14, 96, 256, 8, weights_14.clone(), scales_14.clone())
                .expect("source"),
        ];
        let expected = catalog
            .stage_launch_pending_rows(&mut sequential_sources, &windows)
            .expect("sequential pending staging");

        let mut pooled_sources = vec![
            crate::engram::RowSource::ram(1, 96, 256, 8, weights_1, scales_1).expect("source"),
            crate::engram::RowSource::ram(14, 96, 256, 8, weights_14, scales_14).expect("source"),
        ];
        let pools: Vec<crate::engram::RowReadPool> = pooled_sources
            .iter()
            .map(|source| crate::engram::RowReadPool::new(source, 4).expect("pool"))
            .collect();
        let staged = catalog
            .stage_launch_pending_rows_pooled(&mut pooled_sources, &pools, &windows)
            .expect("pooled pending staging");

        assert_eq!(staged.tables.len(), expected.tables.len());
        for (got, want) in staged.tables.iter().zip(&expected.tables) {
            assert_eq!(got.layer, want.layer, "table order");
            assert_eq!(got.row_ids, want.row_ids, "row ids");
            assert_eq!(got.weights, want.weights, "weight bytes");
            assert_eq!(got.scales, want.scales, "scale bytes");
            assert_eq!(got.hash_words, want.hash_words, "hash words");
        }
        // Each table's rows are the last position of each window, in order.
        let hashers = catalog.hashers().expect("hashers");
        for (table, hasher) in staged.tables.iter().zip(&hashers) {
            let heads = hasher.heads();
            assert_eq!(table.row_ids.len(), windows.len() * heads);
            assert_eq!(
                &table.row_ids[..heads],
                hasher.row_ids_last(&a).expect("last rows").as_slice()
            );
            assert_eq!(
                &table.row_ids[heads..],
                hasher.row_ids_last(&b).expect("last rows").as_slice()
            );
        }
    }
    #[test]
    fn mailbox_staging_keeps_launch_order_and_zero_fills_dead_positions() {
        let (catalog, weights_1, scales_1, weights_14, scales_14) = small_catalog();
        let mut sources = vec![
            crate::engram::RowSource::ram(1, 96, 256, 8, weights_1.clone(), scales_1.clone())
                .expect("source"),
            crate::engram::RowSource::ram(14, 96, 256, 8, weights_14.clone(), scales_14.clone())
                .expect("source"),
        ];
        let heads = catalog.tables[0].heads();
        assert_eq!(heads, 24);
        // Launch order: row 5 at two positions with a DEAD position between
        // them, then row 5 again. Duplicates stay in order and DEAD keeps its
        // place without shortening the staging.
        let positions: [i64; 3] = [5, -1, 5];
        let ids: Vec<i64> = positions
            .iter()
            .flat_map(|&row| std::iter::repeat_n(row, heads))
            .collect();
        let staged = catalog
            .stage_mailbox(&mut sources, &ids)
            .expect("mailbox staging");
        assert_eq!(staged.tables.len(), 2, "one entry per table");
        assert_eq!(staged.tables[0].layer, 1);
        assert_eq!(staged.tables[1].layer, 14);
        for (table, weights, scales) in [
            (&staged.tables[0], &weights_1, &scales_1),
            (&staged.tables[1], &weights_14, &scales_14),
        ] {
            assert_eq!(table.rows, positions.len());
            assert_eq!(table.weights.len(), ids.len() * 256);
            assert_eq!(table.scales.len(), ids.len() * 8);
            for (position, &row) in positions.iter().enumerate() {
                for column in 0..heads {
                    let index = position * heads + column;
                    let weight = &table.weights[index * 256..(index + 1) * 256];
                    let scale = &table.scales[index * 8..(index + 1) * 8];
                    if row < 0 {
                        assert!(
                            weight.iter().all(|&byte| byte == 0),
                            "DEAD weights at position {index}"
                        );
                        assert!(
                            scale.iter().all(|&byte| byte == 0),
                            "DEAD scales at position {index}"
                        );
                    } else {
                        let row = row as usize;
                        assert_eq!(weight, &weights[row * 256..(row + 1) * 256]);
                        assert_eq!(scale, &scales[row * 8..(row + 1) * 8]);
                    }
                }
            }
            // The two row-5 positions are equal; the DEAD block sits between
            // them in the compact buffers.
            assert_eq!(
                &table.weights[..heads * 256],
                &table.weights[2 * heads * 256..]
            );
            assert_eq!(&table.scales[..heads * 8], &table.scales[2 * heads * 8..]);
        }
    }

    /// A wide/packed verify window has one block per packed position: a lane
    /// that retires mid-wave and a padded graph's dead tail both appear as
    /// DEAD blocks in launch order and are zero-filled in both planes. The
    /// staging length is exactly `positions * heads`; there is no tail row
    /// from the previous launch in the returned bytes.
    #[test]
    fn mailbox_staging_covers_a_packed_or_padded_window_without_a_tail() {
        let (catalog, weights_1, scales_1, weights_14, scales_14) = small_catalog();
        let mut sources = vec![
            crate::engram::RowSource::ram(1, 96, 256, 8, weights_1, scales_1).expect("source"),
            crate::engram::RowSource::ram(14, 96, 256, 8, weights_14, scales_14).expect("source"),
        ];
        let heads = catalog.tables[0].heads();
        // Four packed positions: two live lanes and two dead (a retiring lane
        // and a padded tail).
        let positions = [3i64, 7, -1, -1];
        let ids: Vec<i64> = positions
            .iter()
            .flat_map(|&row| std::iter::repeat_n(row, heads))
            .collect();
        let staged = catalog.stage_mailbox(&mut sources, &ids).expect("staging");
        for table in &staged.tables {
            assert_eq!(table.rows, positions.len());
            assert_eq!(table.weights.len(), positions.len() * heads * 256);
            assert_eq!(table.scales.len(), positions.len() * heads * 8);
            for (position, &row) in positions.iter().enumerate() {
                let byte = position * heads * 256;
                if row < 0 {
                    assert!(table.weights[byte..byte + heads * 256]
                        .iter()
                        .all(|b| *b == 0));
                    assert!(
                        table.scales[position * heads * 8..(position + 1) * heads * 8]
                            .iter()
                            .all(|b| *b == 0)
                    );
                }
            }
        }
    }

    #[test]
    fn mailbox_staging_rejects_a_bad_hash_count_and_a_source_count_mismatch() {
        let (catalog, weights_1, scales_1, weights_14, scales_14) = small_catalog();
        let mut sources = vec![
            crate::engram::RowSource::ram(1, 96, 256, 8, weights_1.clone(), scales_1.clone())
                .expect("source"),
            crate::engram::RowSource::ram(14, 96, 256, 8, weights_14, scales_14).expect("source"),
        ];
        // 24 heads: one extra id cannot form a whole position.
        let misaligned = vec![-1i64; 24 * 2 + 1];
        let error = catalog
            .stage_mailbox(&mut sources, &misaligned)
            .expect_err("a partial position is refused");
        assert!(error.to_string().contains("divisible"), "{error}");

        let mut one = vec![
            crate::engram::RowSource::ram(1, 96, 256, 8, weights_1, scales_1).expect("source"),
        ];
        let ids = vec![-1i64; 24];
        let error = catalog
            .stage_mailbox(&mut one, &ids)
            .expect_err("one source cannot serve two tables");
        assert!(error.to_string().contains("row source"), "{error}");
    }

    /// A 24-head table over four ranks with tiny prime buckets and the
    /// recipe's head packing (rank r owns heads r, r+4, …), plus the plane
    /// bytes for the selected rank. `compact` sets the staged columns to the
    /// owned set; otherwise the table is the full 24-head layout.
    fn partitioned_catalog(rank: u32, compact: bool) -> (EngramCatalog, Vec<u8>, Vec<u8>) {
        const WORLD: usize = 4;
        const HEADS: usize = 24;
        let primes = vec![2u64; HEADS];
        let mut offsets = vec![0u64; HEADS];
        let mut spans = Vec::new();
        let mut first_row = 0u64;
        for partition in 0..WORLD {
            let mut rows = 0u64;
            for head in (partition..HEADS).step_by(WORLD) {
                offsets[head] = first_row + rows;
                rows += primes[head];
            }
            spans.push((first_row, rows));
            first_row += rows;
        }
        let (selected_first_row, selected_rows) = spans[rank as usize];
        let weights: Vec<u8> = (0..selected_rows * 256)
            .map(|index| (index / 256 * 17 + index % 251) as u8)
            .collect();
        let scales: Vec<u8> = (0..selected_rows * 8)
            .map(|index| (index / 8 * 31 + index % 7) as u8)
            .collect();
        let owned: Vec<u32> = (rank as usize..HEADS)
            .step_by(WORLD)
            .map(|column| column as u32)
            .collect();
        let table = EngramTable {
            layer: 1,
            rows: first_row,
            width: 256,
            scale_block: 32,
            encoding: Encoding::Fp8E4m3E8m0,
            weights: PlaneRef {
                offset: 0,
                bytes: selected_rows * 256,
            },
            scales: PlaneRef {
                offset: selected_rows * 256,
                bytes: selected_rows * 8,
            },
            hash: HashGeometry {
                method: HashMethod::XorModulo,
                orders: [2u32, 3, 4]
                    .iter()
                    .flat_map(|order| std::iter::repeat_n(*order, 8))
                    .collect(),
                multipliers: vec![1, 3, 5, 7],
                primes,
                offsets,
            },
            buffers: Default::default(),
            selected: crate::engram::SelectedSpan {
                rank,
                first_row: selected_first_row,
                rows: selected_rows,
            },
            global_scale: 0.0,
            row_layout: EngramRowLayout::HeadPartitioned,
            staged: compact.then(|| owned.into_boxed_slice()),
        };
        let token_map: Vec<u32> = (0..48).map(|token| (token * 7) % 96 / 3).collect();
        let catalog = EngramCatalog {
            token_map,
            pad_token_id: 2,
            compressed_vocabulary: 32,
            tables: vec![table],
        };
        (catalog, weights, scales)
    }

    fn partitioned_sources(
        catalog: &EngramCatalog,
        weights: Vec<u8>,
        scales: Vec<u8>,
    ) -> Vec<RowSource> {
        let table = &catalog.tables[0];
        vec![
            crate::engram::RowSource::ram(1, table.selected.rows, 256, 8, weights, scales)
                .expect("source"),
        ]
    }

    /// The key compact equivalence: the rank-local 6-column staging is
    /// byte-identical to the full 24-column staging restricted to the columns
    /// this rank owns. The full layout emits DEAD_ROW there and zero-fills
    /// them; compact never emits the position at all.
    #[test]
    fn compact_staging_equals_the_full_layout_restricted_to_owned_heads() {
        let tokens = [3i64, 4, 3, 9];
        let (full_catalog, full_weights, full_scales) = partitioned_catalog(0, false);
        let (compact_catalog, compact_weights, compact_scales) = partitioned_catalog(0, true);
        let owned: Vec<usize> = compact_catalog.tables[0].staged_columns().collect();
        assert_eq!(owned, vec![0, 4, 8, 12, 16, 20]);

        let mut full_sources = partitioned_sources(&full_catalog, full_weights, full_scales);
        let mut compact_sources =
            partitioned_sources(&compact_catalog, compact_weights, compact_scales);
        let full = full_catalog
            .stage_launch(&mut full_sources, &tokens)
            .expect("full staging");
        let compact = compact_catalog
            .stage_launch(&mut compact_sources, &tokens)
            .expect("compact staging");
        let full = &full.tables[0];
        let compact = &compact.tables[0];

        assert_eq!(full.row_ids.len(), tokens.len() * 24);
        assert_eq!(compact.row_ids.len(), tokens.len() * 6);
        assert!(!compact.row_ids.contains(&DEAD_ROW));
        assert_eq!(compact.weights.len(), tokens.len() * 6 * 256);
        assert_eq!(compact.scales.len(), tokens.len() * 6 * 8);
        assert_eq!(compact.hash_words.len(), tokens.len() * 6 * 8);
        assert_eq!(full.weights.len(), tokens.len() * 24 * 256);

        for position in 0..tokens.len() {
            for (slot, &column) in owned.iter().enumerate() {
                let full_position = position * 24 + column;
                let compact_position = position * 6 + slot;
                assert_eq!(
                    compact.row_ids[compact_position], full.row_ids[full_position],
                    "position {position} column {column}"
                );
                assert_eq!(
                    &compact.weights[compact_position * 256..(compact_position + 1) * 256],
                    &full.weights[full_position * 256..(full_position + 1) * 256],
                    "weights position {position} column {column}"
                );
                assert_eq!(
                    &compact.scales[compact_position * 8..(compact_position + 1) * 8],
                    &full.scales[full_position * 8..(full_position + 1) * 8],
                    "scales position {position} column {column}"
                );
                assert_eq!(
                    &compact.hash_words[compact_position * 8..(compact_position + 1) * 8],
                    &full.hash_words[full_position * 8..(full_position + 1) * 8],
                    "hash word position {position} column {column}"
                );
            }
            // Every unowned full position is the dead id and stages zeros.
            for column in 0..24 {
                if !owned.contains(&column) {
                    let position = position * 24 + column;
                    assert_eq!(full.row_ids[position], DEAD_ROW);
                    assert!(full.weights[position * 256..(position + 1) * 256]
                        .iter()
                        .all(|&byte| byte == 0));
                }
            }
        }
    }

    /// The mailbox path's row count and bytes are the staged width; the full
    /// layout's mailbox output restricted to owned columns matches it.
    #[test]
    fn compact_mailbox_staging_and_slicing_use_the_staged_width() {
        let tokens = [3i64, 4, 3, 9];
        let (full_catalog, full_weights, full_scales) = partitioned_catalog(1, false);
        let (compact_catalog, compact_weights, compact_scales) = partitioned_catalog(1, true);
        let owned: Vec<usize> = compact_catalog.tables[0].staged_columns().collect();
        assert_eq!(owned, vec![1, 5, 9, 13, 17, 21]);

        let mut full_sources =
            partitioned_sources(&full_catalog, full_weights.clone(), full_scales.clone());
        let mut compact_sources = partitioned_sources(
            &compact_catalog,
            compact_weights.clone(),
            compact_scales.clone(),
        );
        let full_launch = full_catalog
            .stage_launch(&mut full_sources, &tokens)
            .expect("full staging");
        let compact_launch = compact_catalog
            .stage_launch(&mut compact_sources, &tokens)
            .expect("compact staging");
        let full_ids: Vec<i64> = full_launch.tables[0]
            .row_ids
            .iter()
            .map(|&row| row as i64)
            .collect();
        let compact_ids: Vec<i64> = compact_launch.tables[0]
            .row_ids
            .iter()
            .map(|&row| row as i64)
            .collect();

        let mut full_mailbox_sources =
            partitioned_sources(&full_catalog, full_weights, full_scales);
        let mut compact_mailbox_sources =
            partitioned_sources(&compact_catalog, compact_weights, compact_scales);
        let full = full_catalog
            .stage_mailbox(&mut full_mailbox_sources, &full_ids)
            .expect("full mailbox");
        let compact = compact_catalog
            .stage_mailbox(&mut compact_mailbox_sources, &compact_ids)
            .expect("compact mailbox");
        assert_eq!(compact.tables[0].rows, tokens.len());
        assert_eq!(compact.tables[0].weights.len(), tokens.len() * 6 * 256);
        assert_eq!(compact.tables[0].scales.len(), tokens.len() * 6 * 8);
        for position in 0..tokens.len() {
            for (slot, &column) in owned.iter().enumerate() {
                let full_position = position * 24 + column;
                let compact_position = position * 6 + slot;
                assert_eq!(
                    &compact.tables[0].weights
                        [compact_position * 256..(compact_position + 1) * 256],
                    &full.tables[0].weights[full_position * 256..(full_position + 1) * 256],
                );
                assert_eq!(
                    &compact.tables[0].scales[compact_position * 8..(compact_position + 1) * 8],
                    &full.tables[0].scales[full_position * 8..(full_position + 1) * 8],
                );
            }
        }

        // `slice_positions` chunks a compact launch by six rows per token.
        let sliced = compact_launch.slice_positions(&compact_catalog, 1, 3);
        assert_eq!(
            sliced.tables[0].row_ids,
            compact_launch.tables[0].row_ids[6..18].to_vec()
        );
        assert_eq!(
            sliced.tables[0].weights,
            compact_launch.tables[0].weights[6 * 256..18 * 256].to_vec()
        );
        // The full launch still chunks by 24, byte for byte.
        let sliced_full = full_launch.slice_positions(&full_catalog, 1, 3);
        assert_eq!(
            sliced_full.tables[0].row_ids,
            full_launch.tables[0].row_ids[24..72].to_vec()
        );
        assert_eq!(sliced_full.tables[0].weights.len(), 2 * 24 * 256);
    }

    /// The full 24-head staging bytes are pinned by digest, computed from the
    /// code before compact support existed. Nothing in the full path may move.
    #[test]
    fn full_staging_bytes_are_unchanged() {
        let (catalog, weights_1, scales_1, weights_14, scales_14) = small_catalog();
        let mut sources = vec![
            crate::engram::RowSource::ram(1, 96, 256, 8, weights_1, scales_1).expect("source"),
            crate::engram::RowSource::ram(14, 96, 256, 8, weights_14, scales_14).expect("source"),
        ];
        let tokens = [3i64, 4, 3, 9];
        let staged = catalog
            .stage_launch(&mut sources, &tokens)
            .expect("staging");
        let mut bytes = Vec::new();
        for table in &staged.tables {
            for &row in &table.row_ids {
                bytes.extend_from_slice(&row.to_le_bytes());
            }
            bytes.extend_from_slice(&table.weights);
            bytes.extend_from_slice(&table.scales);
            bytes.extend_from_slice(&table.hash_words);
        }
        assert_eq!(bytes.len(), 53_760);
        use sha2::{Digest, Sha256};
        let mut hasher = Sha256::new();
        hasher.update(&bytes);
        assert_eq!(
            hex::encode(hasher.finalize()),
            "3546f257955b933cefa3b8d3b1adb8d2d74b586691c172cf4d0f1cc6213fdafd"
        );
    }
}
