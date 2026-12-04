//! The n-gram hash's format facts are in `facts`; the hasher state and
//! row-id limits here are Ember's own.

use super::facts;
pub use super::facts::{DEAD, DEAD_ROW};
use super::{EngramCatalog, EngramTable};
use crate::{Error, Result};

/// Precomputed column parameters for exact Lemire/Barrett 128-bit modulo
/// reduction without a runtime 64-bit hardware division instruction.
#[derive(Debug, Clone, Copy, Default)]
struct ColumnHash {
    prime: u64,
    /// `floor(2^64 / prime)` for `prime >= 2`, or `0` for `prime <= 1`.
    recip: u64,
    /// Span-local row offset, or `None` when another rank owns this column.
    offset: Option<u64>,
    /// True when `offset + prime <= span_rows`, guaranteeing `row < span_rows`
    /// without a per-token branch.
    in_bounds: bool,
}

impl ColumnHash {
    #[inline]
    fn new(prime: u64, offset: Option<u64>, span_rows: u64) -> Self {
        // Exact `floor(2^64 / prime)` using one 64-bit division instead of
        // software 128-bit `__udivti3`: for `prime >= 2`,
        // `0u64.wrapping_sub(prime) == 2^64 - prime`, and
        // `floor((2^64 - prime) / prime) + 1 == floor(2^64 / prime)`.
        let recip = if prime >= 2 {
            0u64.wrapping_sub(prime) / prime + 1
        } else {
            0
        };
        let in_bounds = offset.is_some_and(|off| off.saturating_add(prime) <= span_rows);
        Self {
            prime,
            recip,
            offset,
            in_bounds,
        }
    }

    /// Exact `x % self.prime` for all `u64` values of `x` (`prime >= 1`).
    ///
    /// Proof: for `d >= 2`, `m = floor(2^64 / d)` satisfies
    /// `m <= 2^64 / d < m + 1`, so `q = floor(x * m / 2^64)` satisfies
    /// `q <= floor(x / d) <= q + 1` for every `x < 2^64`. Subtracting `q * d`
    /// therefore yields `x % d` or `x % d + d`, corrected by one branch.
    #[inline(always)]
    fn modulo(self, x: u64) -> u64 {
        let d = self.prime;
        if d <= 1 {
            return 0;
        }
        let q = ((u128::from(x) * u128::from(self.recip)) >> 64) as u64;
        let rem = x.wrapping_sub(q.wrapping_mul(d));
        if rem >= d {
            rem - d
        } else {
            rem
        }
    }
}

/// Compact branchless column parameters for owned columns with `prime >= 2`
/// and `offset + prime <= span_rows`.
#[derive(Debug, Clone, Copy, Default)]
struct OwnedCol {
    prime: u64,
    recip: u64,
    offset: u64,
}

/// Inline column capacity covering DSV4.1's 24 canonical heads (and up to 32)
/// with zero heap allocations in [`EngramHasher::new`].
const INLINE_MAX_COLUMNS: usize = 32;
/// Inline per-block capacity for the 3-block order-4 fast path (`3 * 16 >= 32`).
const INLINE_MAX_BLOCK: usize = 16;

#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
enum ColumnStorage {
    Inline {
        buf: [ColumnHash; INLINE_MAX_COLUMNS],
        len: u8,
    },
    Heap(Vec<ColumnHash>),
}

impl ColumnStorage {
    #[inline]
    fn as_slice(&self) -> &[ColumnHash] {
        match self {
            Self::Inline { buf, len } => &buf[..usize::from(*len)],
            Self::Heap(vec) => vec.as_slice(),
        }
    }
}

#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
enum FastBlocks {
    Inline {
        blocks: [[OwnedCol; INLINE_MAX_BLOCK]; 3],
        lens: [u8; 3],
    },
    Heap([Vec<OwnedCol>; 3]),
}

impl FastBlocks {
    #[inline]
    fn slices(&self) -> [&[OwnedCol]; 3] {
        match self {
            Self::Inline { blocks, lens } => [
                &blocks[0][..usize::from(lens[0])],
                &blocks[1][..usize::from(lens[1])],
                &blocks[2][..usize::from(lens[2])],
            ],
            Self::Heap([b0, b1, b2]) => [b0.as_slice(), b1.as_slice(), b2.as_slice()],
        }
    }
}

#[inline(always)]
fn reduce_owned_block(rolling: u64, cols: &[OwnedCol], out: &mut [u64]) {
    for (slot, c) in out.iter_mut().zip(cols) {
        let q = ((u128::from(rolling) * u128::from(c.recip)) >> 64) as u64;
        let rem = rolling.wrapping_sub(q.wrapping_mul(c.prime));
        let m = if rem >= c.prime { rem - c.prime } else { rem };
        *slot = c.offset + m;
    }
}

#[inline(always)]
fn reduce_owned_block_i64(rolling: u64, cols: &[OwnedCol], out: &mut [i64]) {
    for (slot, c) in out.iter_mut().zip(cols) {
        let q = ((u128::from(rolling) * u128::from(c.recip)) >> 64) as u64;
        let rem = rolling.wrapping_sub(q.wrapping_mul(c.prime));
        let m = if rem >= c.prime { rem - c.prime } else { rem };
        *slot = (c.offset + m) as i64;
    }
}

/// Fast single-pass `u32 -> i64` window hash for the order-4 (`multipliers.len() == 4`)
/// prefill lookahead path when all owned columns are statically in bounds (`<= i64::MAX`).
/// Seeds the 4-token rolling history from `prompt[context..start]` without computing
/// discarded lookback reductions, writes directly to `Vec<i64>` without intermediate
/// `Vec<i64>`/`Vec<u64>` buffers, and emits `-1` inline for out-of-vocabulary positions.
fn hash_window_u32_to_i64_fast(
    token_map: &[u32],
    pad: u64,
    multipliers: [u64; 4],
    fast_blocks: [&[OwnedCol]; 3],
    heads: usize,
    prompt: &[u32],
    window: std::ops::Range<usize>,
) -> Vec<i64> {
    // Two columns per n-gram order on compact TP4. Resolve their widths once
    // so the inner reductions unroll without variable-length slice splits.
    if let [a @ [_, _], b @ [_, _], c @ [_, _]] = fast_blocks {
        return hash_window_order4(token_map, pad, multipliers, [a, b, c], 6, prompt, window);
    }
    hash_window_order4(
        token_map,
        pad,
        multipliers,
        fast_blocks,
        heads,
        prompt,
        window,
    )
}

#[inline(always)]
fn hash_window_order4(
    token_map: &[u32],
    pad: u64,
    multipliers: [u64; 4],
    fast_blocks: [&[OwnedCol]; 3],
    heads: usize,
    prompt: &[u32],
    window: std::ops::Range<usize>,
) -> Vec<i64> {
    let start = window.start;
    let end = window.end;
    let [m0, m1, m2, m3] = multipliers;
    let [f0, f1, f2] = fast_blocks;
    let context = start.saturating_sub(3);
    // Only the consecutive valid suffix can contribute to the next n-gram.
    // Resetting all three predecessors at a dead token is equivalent to
    // checking each look-back for a blocking boundary at every position.
    let mut history = [pad; 3];
    for &tok in &prompt[context..start] {
        history = match token_map.get(tok as usize) {
            Some(&c) => [u64::from(c), history[0], history[1]],
            None => [pad; 3],
        };
    }
    let live_len = end - start;
    let mut out = vec![0i64; live_len * heads];
    for (&tok, row_out) in prompt[start..end].iter().zip(out.chunks_exact_mut(heads)) {
        let Some(&c) = token_map.get(tok as usize) else {
            history = [pad; 3];
            row_out.fill(-1);
            continue;
        };
        let c = u64::from(c);
        let r1 = c.wrapping_mul(m0) ^ history[0].wrapping_mul(m1);
        let r2 = r1 ^ history[1].wrapping_mul(m2);
        let r3 = r2 ^ history[2].wrapping_mul(m3);
        history = [c, history[0], history[1]];

        let (s0, rest) = row_out.split_at_mut(f0.len());
        let (s1, s2) = rest.split_at_mut(f1.len());
        reduce_owned_block_i64(r1, f0, s0);
        reduce_owned_block_i64(r2, f1, s1);
        reduce_owned_block_i64(r3, f2, s2);
    }
    out
}

/// Fast path for the 4-multiplier (orders 2, 3, 4) DSV41 Engram hash over a
/// whole token slice: keeps a 4-element rolling compressed-token window and
/// precomputed column reciprocals/offsets, avoiding per-head hardware division
/// and per-position table-offset lookups.
#[allow(clippy::too_many_arguments)]
fn hash_slice_order4(
    token_map: &[u32],
    pad: u64,
    multipliers: &[u64; 4],
    columns: &[ColumnHash],
    fast_blocks: Option<[&[OwnedCol]; 3]>,
    head_width: usize,
    heads: usize,
    compact: bool,
    span_rows: u64,
    layer: u32,
    tokens: &[i64],
    out: &mut Vec<u64>,
) -> Result<()> {
    let map_len = token_map.len() as i64;
    let [m0, m1, m2, m3] = *multipliers;
    if let Some([f0, f1, f2]) = fast_blocks {
        let start = out.len();
        out.resize(start + tokens.len() * heads, 0);
        let dst = &mut out[start..];
        let mut c_hist = [None::<u64>; 4];
        for (&tok, row_out) in tokens.iter().zip(dst.chunks_exact_mut(heads)) {
            c_hist[3] = c_hist[2];
            c_hist[2] = c_hist[1];
            c_hist[1] = c_hist[0];
            c_hist[0] = if tok >= 0 && tok < map_len {
                Some(u64::from(token_map[tok as usize]))
            } else {
                None
            };
            let mut blocked = c_hist[0].is_none();
            let p0 = c_hist[0].unwrap_or(pad).wrapping_mul(m0);
            blocked |= c_hist[1].is_none();
            let r1 = p0 ^ (if blocked { pad } else { c_hist[1].unwrap() }).wrapping_mul(m1);
            blocked |= c_hist[2].is_none();
            let r2 = r1 ^ (if blocked { pad } else { c_hist[2].unwrap() }).wrapping_mul(m2);
            blocked |= c_hist[3].is_none();
            let r3 = r2 ^ (if blocked { pad } else { c_hist[3].unwrap() }).wrapping_mul(m3);

            let (s0, rest) = row_out.split_at_mut(f0.len());
            let (s1, s2) = rest.split_at_mut(f1.len());
            reduce_owned_block(r1, f0, s0);
            reduce_owned_block(r2, f1, s1);
            reduce_owned_block(r3, f2, s2);
        }
        return Ok(());
    }
    let b0 = &columns[..head_width];
    let b1 = &columns[head_width..2 * head_width];
    let b2 = &columns[2 * head_width..3 * head_width];
    let all_guaranteed = columns.iter().all(|c| c.offset.is_none() || c.in_bounds);
    let mut c_hist = [None::<u64>; 4];
    for &tok in tokens {
        c_hist[3] = c_hist[2];
        c_hist[2] = c_hist[1];
        c_hist[1] = c_hist[0];
        c_hist[0] = if tok >= 0 && tok < map_len {
            Some(u64::from(token_map[tok as usize]))
        } else {
            None
        };
        let mut blocked = c_hist[0].is_none();
        let p0 = c_hist[0].unwrap_or(pad).wrapping_mul(m0);
        blocked |= c_hist[1].is_none();
        let r1 = p0 ^ (if blocked { pad } else { c_hist[1].unwrap() }).wrapping_mul(m1);
        blocked |= c_hist[2].is_none();
        let r2 = r1 ^ (if blocked { pad } else { c_hist[2].unwrap() }).wrapping_mul(m2);
        blocked |= c_hist[3].is_none();
        let r3 = r2 ^ (if blocked { pad } else { c_hist[3].unwrap() }).wrapping_mul(m3);

        if all_guaranteed {
            for &(rolling, slice) in &[(r1, b0), (r2, b1), (r3, b2)] {
                for &col in slice {
                    match col.offset {
                        Some(offset) => out.push(offset + col.modulo(rolling)),
                        None if !compact => out.push(DEAD_ROW),
                        None => {}
                    }
                }
            }
        } else {
            for (block_idx, &(rolling, slice)) in [(r1, b0), (r2, b1), (r3, b2)].iter().enumerate()
            {
                let base_col = block_idx * head_width;
                for (head, &col) in slice.iter().enumerate() {
                    let Some(offset) = col.offset else {
                        if !compact {
                            out.push(DEAD_ROW);
                        }
                        continue;
                    };
                    let row = offset + col.modulo(rolling);
                    if row >= span_rows {
                        return Err(Error::Manifest(format!(
                            "engram table {} column {} hashed row {row} outside its \
                             {} staged row(s)",
                            layer,
                            base_col + head,
                            span_rows
                        )));
                    }
                    out.push(row);
                }
            }
        }
    }
    Ok(())
}

/// Precomputed, lifetime-free table hash parameters (Lemire reciprocals and
/// branchless block layout) compiled once at boot and reused across every
/// prefill lookahead rung without repeating per-column 64-bit divisions.
#[derive(Debug, Clone)]
pub struct CompiledEngramHasher {
    pad: u64,
    columns: ColumnStorage,
    fast_blocks: Option<FastBlocks>,
    heads: usize,
    head_width: usize,
    compact: bool,
    span_rows: u64,
    layer: u32,
}

impl CompiledEngramHasher {
    pub(super) fn new(table: &EngramTable, catalog: &EngramCatalog) -> Result<Self> {
        let hasher = EngramHasher::new(table, catalog)?;
        Ok(Self {
            pad: hasher.pad,
            columns: hasher.columns,
            fast_blocks: hasher.fast_blocks,
            heads: hasher.heads,
            head_width: hasher.head_width,
            compact: hasher.compact,
            span_rows: hasher.span_rows,
            layer: hasher.layer,
        })
    }

    /// Hash `prompt[start..end]` directly into compact `i64` row ids (with `-1`
    /// for out-of-vocabulary positions) using the precomputed reciprocals.
    pub fn hash_window_u32_to_i64(
        &self,
        catalog: &EngramCatalog,
        table: &EngramTable,
        prompt: &[u32],
        start: usize,
        end: usize,
    ) -> Result<Vec<i64>> {
        if let (Ok(&multipliers), Some(fb)) = (
            <&[u64; 4]>::try_from(table.hash.multipliers.as_slice()),
            self.fast_blocks.as_ref(),
        ) {
            if self.span_rows <= i64::MAX as u64 {
                return Ok(hash_window_u32_to_i64_fast(
                    &catalog.token_map,
                    self.pad,
                    multipliers,
                    fb.slices(),
                    self.heads,
                    prompt,
                    start..end,
                ));
            }
        }
        let hasher = EngramHasher {
            token_map: &catalog.token_map,
            pad: self.pad,
            multipliers: &table.hash.multipliers,
            primes: &table.hash.primes,
            table,
            columns: self.columns.clone(),
            fast_blocks: self.fast_blocks.clone(),
            heads: self.heads,
            head_width: self.head_width,
            compact: self.compact,
            span_rows: self.span_rows,
            layer: self.layer,
        };
        hasher.hash_window_u32_to_i64(prompt, start, end)
    }
}

/// One table's host hasher over the catalog's shared token map.
#[derive(Debug, Clone)]
pub struct EngramHasher<'a> {
    token_map: &'a [u32],
    pad: u64,
    multipliers: &'a [u64],
    primes: &'a [u64],
    /// Per-column span offsets come from [`EngramTable::span_offset`].
    table: &'a EngramTable,
    /// Precomputed per-column fast-modulo parameters for every canonical head.
    columns: ColumnStorage,
    /// Pre-filtered branchless blocks when `multipliers.len() == 4`, all owned
    /// columns satisfy `prime >= 2` and `offset + prime <= span_rows`, and
    /// either `compact` is set or every canonical column is owned.
    fast_blocks: Option<FastBlocks>,
    /// Columns this rank stages per position: canonical for the full layout,
    /// the rank-local compact width otherwise.
    heads: usize,
    /// Columns per canonical n-gram block
    /// (`orders.len() / (multipliers.len() - 1)`), the reference's `n_heads`.
    /// Always derived from the canonical geometry, never from the staged
    /// width: compact stages a subset of these columns per block.
    head_width: usize,
    /// Whether unowned canonical columns are skipped (compact) instead of
    /// emitted as [`DEAD_ROW`] (full head-partitioned layout).
    compact: bool,
    span_rows: u64,
    layer: u32,
}

impl<'a> EngramHasher<'a> {
    pub(super) fn new(table: &'a EngramTable, catalog: &'a EngramCatalog) -> Result<Self> {
        let pad = u64::from(catalog.token_map[catalog.pad_token_id as usize]);
        if table.hash.multipliers.len() < 2 {
            return Err(Error::Manifest(format!(
                "engram table {} declares {} multiplier(s); an n-gram hash needs one per \
                 look-back shift",
                table.layer,
                table.hash.multipliers.len()
            )));
        }
        let canonical = table.hash.heads();
        let blocks = table.hash.multipliers.len() - 1;
        if canonical == 0 || blocks == 0 || !canonical.is_multiple_of(blocks) {
            return Err(Error::Manifest(format!(
                "engram table {} hash geometry does not divide {canonical} column(s) into \
                 {blocks} n-gram block(s)",
                table.layer
            )));
        }
        let heads = table.staged_heads();
        if heads == 0 || heads > canonical {
            return Err(Error::Manifest(format!(
                "engram table {} stages {heads} of its {canonical} hash column(s)",
                table.layer
            )));
        }
        let head_width = canonical / blocks;
        let compact = table.is_compact();
        let (columns, fast_blocks) = if canonical <= INLINE_MAX_COLUMNS {
            let mut col_buf = [ColumnHash::default(); INLINE_MAX_COLUMNS];
            let mut blk_buf = [[OwnedCol::default(); INLINE_MAX_BLOCK]; 3];
            let mut blk_lens = [0u8; 3];
            let mut fast_ok = blocks == 3 && head_width <= INLINE_MAX_BLOCK;
            let mut owned_total = 0usize;
            for (col, slot) in col_buf.iter_mut().enumerate().take(canonical) {
                let c = ColumnHash::new(
                    table.hash.primes[col],
                    table.span_offset(col),
                    table.selected.rows,
                );
                *slot = c;
                if fast_ok {
                    match c.offset {
                        Some(offset) if c.in_bounds && c.prime >= 2 => {
                            let b = col / head_width;
                            let idx = usize::from(blk_lens[b]);
                            blk_buf[b][idx] = OwnedCol {
                                prime: c.prime,
                                recip: c.recip,
                                offset,
                            };
                            blk_lens[b] += 1;
                            owned_total += 1;
                        }
                        None if compact => {}
                        _ => fast_ok = false,
                    }
                }
            }
            let fast = if fast_ok && owned_total == heads {
                Some(FastBlocks::Inline {
                    blocks: blk_buf,
                    lens: blk_lens,
                })
            } else {
                None
            };
            (
                ColumnStorage::Inline {
                    buf: col_buf,
                    len: canonical as u8,
                },
                fast,
            )
        } else {
            let columns: Vec<ColumnHash> = (0..canonical)
                .map(|col| {
                    ColumnHash::new(
                        table.hash.primes[col],
                        table.span_offset(col),
                        table.selected.rows,
                    )
                })
                .collect();
            let fast = if blocks == 3
                && columns
                    .iter()
                    .all(|c| c.offset.is_none() || (c.in_bounds && c.prime >= 2))
                && (compact || columns.iter().all(|c| c.offset.is_some()))
            {
                let collect_block = |slice: &[ColumnHash]| -> Vec<OwnedCol> {
                    slice
                        .iter()
                        .filter_map(|c| {
                            c.offset.map(|offset| OwnedCol {
                                prime: c.prime,
                                recip: c.recip,
                                offset,
                            })
                        })
                        .collect()
                };
                let b0 = collect_block(&columns[..head_width]);
                let b1 = collect_block(&columns[head_width..2 * head_width]);
                let b2 = collect_block(&columns[2 * head_width..3 * head_width]);
                if b0.len() + b1.len() + b2.len() == heads {
                    Some(FastBlocks::Heap([b0, b1, b2]))
                } else {
                    None
                }
            } else {
                None
            };
            (ColumnStorage::Heap(columns), fast)
        };
        Ok(EngramHasher {
            token_map: &catalog.token_map,
            pad,
            multipliers: &table.hash.multipliers,
            primes: &table.hash.primes,
            table,
            columns,
            fast_blocks,
            heads,
            head_width,
            compact,
            span_rows: table.selected.rows,
            layer: table.layer,
        })
    }

    /// Lookup columns this hasher produces per position: the staged width
    /// (canonical 24 for the full layout, `canonical / world` for compact).
    pub fn heads(&self) -> usize {
        self.heads
    }

    /// The table this hasher reduces into.
    pub fn layer(&self) -> u32 {
        self.layer
    }

    /// The compressed pad id hashed for blocked look-backs.
    pub fn pad(&self) -> u64 {
        self.pad
    }

    /// Row ids for every position, row-major `[position][column]` flattened
    /// (`len == tokens.len() * heads`), in request order with duplicates
    /// preserved. Row ids are span-local; a shared table's span is the whole
    /// table, so they are also global row ids. A full head-partitioned
    /// table's heads owned by another rank are [`DEAD_ROW`]; a compact table
    /// skips those columns entirely and emits only its owned heads, in
    /// ascending canonical order.
    ///
    /// `tokens` are raw tokenizer ids. A negative value is the reference's
    /// DEAD marker (an image span), and an id at or beyond the token map is
    /// dead too: `ignition/recipes/deepseek41/engram.py:131-132` maps every
    /// raw id outside the map to `-1` (`text = (raw >= 0) & (raw <
    /// self.token_map.numel()`, and DSV41's prepared image span
    /// 129_280..=129_283 is outside the 129_280-entry text map, so an image
    /// boundary stops every n-gram instead of failing the request. A dead row
    /// is zero-filled by the reader (`helios/src/engram/reader.rs:449-457`).
    /// Append the row ids of every position in `tokens` directly onto `out`
    /// without allocating an intermediate `Vec<u64>`.
    pub fn push_row_ids(&self, tokens: &[i64], out: &mut Vec<u64>) -> Result<()> {
        if let Ok(multipliers) = <&[u64; 4]>::try_from(self.multipliers) {
            return hash_slice_order4(
                self.token_map,
                self.pad,
                multipliers,
                self.columns.as_slice(),
                self.fast_blocks.as_ref().map(FastBlocks::slices),
                self.head_width,
                self.heads,
                self.compact,
                self.span_rows,
                self.layer,
                tokens,
                out,
            );
        }
        // `products[0]` is the current token, `products[s]` the s-th back.
        let mut products = vec![0u64; self.multipliers.len()];
        for position in 0..tokens.len() {
            self.hash_position(tokens, position, &mut products, out)?;
        }
        Ok(())
    }

    pub fn row_ids(&self, tokens: &[i64]) -> Result<Vec<u64>> {
        let mut out = Vec::with_capacity(tokens.len() * self.heads);
        self.push_row_ids(tokens, &mut out)?;
        Ok(out)
    }

    /// Hash `prompt[start..end]` directly into compact `i64` row ids (with `-1`
    /// for out-of-vocabulary positions), seeding lookback from `prompt[..start]`
    /// without allocating intermediate `Vec<i64>`/`Vec<u64>` buffers on the
    /// order-4 fast path.
    pub fn hash_window_u32_to_i64(
        &self,
        prompt: &[u32],
        start: usize,
        end: usize,
    ) -> Result<Vec<i64>> {
        if let (Ok(&multipliers), Some(fb)) = (
            <&[u64; 4]>::try_from(self.multipliers),
            self.fast_blocks.as_ref(),
        ) {
            if self.span_rows <= i64::MAX as u64 {
                return Ok(hash_window_u32_to_i64_fast(
                    self.token_map,
                    self.pad,
                    multipliers,
                    fb.slices(),
                    self.heads,
                    prompt,
                    start..end,
                ));
            }
        }
        let lookback = self.multipliers.len().saturating_sub(1);
        let context = start.saturating_sub(lookback);
        let window: Vec<i64> = prompt[context..end].iter().map(|t| i64::from(*t)).collect();
        let rows = self.row_ids(&window)?;
        let from = (start - context) * self.heads;
        let to = (end - context) * self.heads;
        if to > rows.len() {
            return Err(Error::Manifest(format!(
                "engram table {} hashed {} row(s) for {} window token(s)",
                self.layer,
                rows.len(),
                window.len()
            )));
        }
        let mut out: Vec<i64> = rows[from..to]
            .iter()
            .map(|row| i64::try_from(*row).unwrap_or(-1))
            .collect();
        let map_len = self.token_map.len();
        for (position, &token) in prompt[start..end].iter().enumerate() {
            if (token as usize) >= map_len {
                let base = position * self.heads;
                out[base..base + self.heads].fill(-1);
            }
        }
        Ok(out)
    }

    /// Append the row ids of the **last** token position directly onto `out`,
    /// avoiding per-lane temporary allocations and hardware 64-bit divisions on
    /// the order-4 fast path.
    pub fn push_row_ids_last(&self, tokens: &[i64], out: &mut Vec<u64>) -> Result<()> {
        let Some(pos) = tokens.len().checked_sub(1) else {
            return Ok(());
        };
        if let Ok(&[m0, m1, m2, m3]) = <&[u64; 4]>::try_from(self.multipliers) {
            let map_len = self.token_map.len() as i64;
            let lookup = |idx: usize| -> Option<u64> {
                let tok = tokens[idx];
                if tok >= 0 && tok < map_len {
                    Some(u64::from(self.token_map[tok as usize]))
                } else {
                    None
                }
            };
            let c0 = lookup(pos);
            let c1 = if pos >= 1 { lookup(pos - 1) } else { None };
            let c2 = if pos >= 2 { lookup(pos - 2) } else { None };
            let c3 = if pos >= 3 { lookup(pos - 3) } else { None };
            let pad = self.pad;
            let mut blocked = c0.is_none();
            let p0 = c0.unwrap_or(pad).wrapping_mul(m0);
            blocked |= c1.is_none();
            let r1 = p0 ^ (if blocked { pad } else { c1.unwrap() }).wrapping_mul(m1);
            blocked |= c2.is_none();
            let r2 = r1 ^ (if blocked { pad } else { c2.unwrap() }).wrapping_mul(m2);
            blocked |= c3.is_none();
            let r3 = r2 ^ (if blocked { pad } else { c3.unwrap() }).wrapping_mul(m3);

            if let Some(fb) = self.fast_blocks.as_ref() {
                let [f0, f1, f2] = fb.slices();
                let start = out.len();
                out.resize(start + self.heads, 0);
                let row_out = &mut out[start..];
                let (s0, rest) = row_out.split_at_mut(f0.len());
                let (s1, s2) = rest.split_at_mut(f1.len());
                reduce_owned_block(r1, f0, s0);
                reduce_owned_block(r2, f1, s1);
                reduce_owned_block(r3, f2, s2);
                return Ok(());
            }

            let columns = self.columns.as_slice();
            let hw = self.head_width;
            let b0 = &columns[..hw];
            let b1 = &columns[hw..2 * hw];
            let b2 = &columns[2 * hw..3 * hw];
            for (block_idx, &(rolling, slice)) in [(r1, b0), (r2, b1), (r3, b2)].iter().enumerate()
            {
                let base_col = block_idx * hw;
                for (head, &col) in slice.iter().enumerate() {
                    let Some(offset) = col.offset else {
                        if !self.compact {
                            out.push(DEAD_ROW);
                        }
                        continue;
                    };
                    let row = offset + col.modulo(rolling);
                    if !col.in_bounds && row >= self.span_rows {
                        return Err(Error::Manifest(format!(
                            "engram table {} column {} hashed row {row} outside its \
                             {} staged row(s)",
                            self.layer,
                            base_col + head,
                            self.span_rows
                        )));
                    }
                    out.push(row);
                }
            }
            return Ok(());
        }
        let mut products = vec![0u64; self.multipliers.len()];
        self.hash_position(tokens, pos, &mut products, out)
    }

    /// The row ids of the **last** token position only, in the same column
    /// order as the tail of [`Self::row_ids`]: exactly
    /// `row_ids(tokens)[tokens.len()·heads - heads..]`. Empty input has no
    /// position and yields an empty vector.
    ///
    /// This is the speculative pending launch's whole hash: the host knows
    /// the pending token and its committed predecessors, so only that
    /// position's rows can be staged before the launch.
    pub fn row_ids_last(&self, tokens: &[i64]) -> Result<Vec<u64>> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(self.heads);
        self.push_row_ids_last(tokens, &mut out)?;
        Ok(out)
    }

    /// Emit one position's `heads` row ids. Both [`Self::row_ids`] and
    /// [`Self::row_ids_last`] go through this, so their column order and
    /// padding cannot drift.
    fn hash_position(
        &self,
        tokens: &[i64],
        position: usize,
        products: &mut [u64],
        out: &mut Vec<u64>,
    ) -> Result<()> {
        facts::hash_position(
            self.token_map,
            self.pad,
            self.multipliers,
            self.primes,
            self.table,
            self.head_width,
            self.compact,
            self.span_rows,
            self.layer,
            tokens,
            position,
            products,
            out,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engram::tests::golden_staged;
    use crate::engram::{Encoding, EngramCatalog, HashGeometry, HashMethod, PlaneRef};

    /// A catalog with the golden constants, hashed directly through the
    /// public structs (the catalog conversion has its own tests).
    fn golden_catalog() -> EngramCatalog {
        let table = |layer: u32, primes: &[u64], offsets: &[u64], multipliers: &[u64]| {
            let rows = offsets[23] + primes[23];
            EngramTable {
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
                    multipliers: multipliers.to_vec(),
                    primes: primes.to_vec(),
                    offsets: offsets.to_vec(),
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
            }
        };
        EngramCatalog {
            token_map: crate::engram::golden::TOKEN_MAP.to_vec(),
            pad_token_id: crate::engram::golden::PAD_TOKEN_ID,
            compressed_vocabulary: crate::engram::golden::COMPRESSED_VOCABULARY,
            tables: vec![
                table(
                    1,
                    &crate::engram::golden::PRIMES_1,
                    &crate::engram::golden::OFFSETS_1,
                    &crate::engram::golden::MULTIPLIERS_1,
                ),
                table(
                    14,
                    &crate::engram::golden::PRIMES_14,
                    &crate::engram::golden::OFFSETS_14,
                    &crate::engram::golden::MULTIPLIERS_14,
                ),
            ],
        }
    }

    #[test]
    fn hash_matches_the_reference_golden_vectors() {
        let catalog = golden_catalog();
        let hashers = catalog.hashers().expect("host hashers");
        assert_eq!(hashers.len(), 2);
        for case in crate::engram::golden::CASES {
            let ids: Vec<i64> = case.ids.to_vec();
            let dead: Vec<bool> = if case.dead.is_empty() {
                vec![false; ids.len()]
            } else {
                case.dead.to_vec()
            };
            // The public API takes raw ids; DEAD is a negative id at the
            // masked positions.
            let tokens: Vec<i64> = ids
                .iter()
                .zip(&dead)
                .map(|(&id, &dead)| if dead { DEAD } else { id })
                .collect();
            let rows_1 = hashers[0].row_ids(&tokens).expect("layer 1 rows");
            let rows_14 = hashers[1].row_ids(&tokens).expect("layer 14 rows");
            assert_eq!(
                rows_1, case.rows_1,
                "layer 1 golden mismatch in case {:?}",
                case.name
            );
            assert_eq!(
                rows_14, case.rows_14,
                "layer 14 golden mismatch in case {:?}",
                case.name
            );
        }
    }

    #[test]
    fn every_position_yields_its_heads_and_duplicates_repeat() {
        let catalog = golden_catalog();
        let hasher = catalog.tables[0].hasher(&catalog).expect("hasher");
        assert_eq!(hasher.heads(), 24);
        let rows = hasher.row_ids(&[21, 21, 21, 21, 21]).expect("rows");
        assert_eq!(rows.len(), 5 * 24);
        // Identical tokens at different offsets hash identically once no
        // look-back leaves the sequence; position 3 is the first such
        // position (shifts 0..3 reach 0..3), so position 4 matches it.
        for position in 4..5 {
            assert_eq!(
                &rows[position * 24..(position + 1) * 24],
                &rows[3 * 24..4 * 24],
                "position {position} must match the unblocked position 3"
            );
        }
        // Position 0 pads its look-backs with the compressed pad; it must
        // differ from an unblocked position (the pad is not token 21's
        // compressed id).
        assert_ne!(&rows[0..24], &rows[3 * 24..4 * 24]);
    }

    #[test]
    fn start_padding_uses_the_compressed_pad_not_the_raw_pad_id() {
        let catalog = golden_catalog();
        let hasher = catalog.tables[0].hasher(&catalog).expect("hasher");
        // token_map[2] = 32 for the golden map; the raw pad id is 2 itself.
        assert_eq!(hasher.pad(), 32);
        assert_ne!(hasher.pad(), 2);
    }

    #[test]
    fn dead_positions_block_their_whole_window_and_nothing_before() {
        let catalog = golden_catalog();
        let hasher = catalog.tables[0].hasher(&catalog).expect("hasher");
        let clean = hasher.row_ids(&[7, 8, 9, 10, 11]).expect("rows");
        // DEAD at position 2: positions 2, 3, 4 have windows spanning it;
        // positions 0 and 1 do not and must be unaffected.
        let masked = hasher.row_ids(&[7, 8, DEAD, 10, 11]).expect("rows");
        assert_eq!(&masked[0..48], &clean[0..48], "before the DEAD token");
        assert_ne!(&masked[2 * 24..3 * 24], &clean[2 * 24..3 * 24]);
        assert_ne!(&masked[3 * 24..4 * 24], &clean[3 * 24..4 * 24]);
        // A DEAD position blocks every window that reaches it: with
        // max_order 4 (shifts 0..3) the DEAD at position 2 still taints
        // position 5's 4-gram — only its 2-gram (first block) is clean.
        let far = hasher.row_ids(&[7, 8, DEAD, 10, 11, 12]).expect("rows");
        let far_clean = hasher.row_ids(&[7, 8, 9, 10, 11, 12]).expect("rows");
        assert_eq!(
            &far[5 * 24..5 * 24 + 8],
            &far_clean[5 * 24..5 * 24 + 8],
            "the 2-gram at position 5 does not span the DEAD token"
        );
        assert_ne!(&far[5 * 24..], &far_clean[5 * 24..]);
    }

    #[test]
    fn there_is_no_eos_or_segment_reset() {
        let catalog = golden_catalog();
        let hasher = catalog.tables[0].hasher(&catalog).expect("hasher");
        // The pad token id (2) sits mid-sequence: the old Qwen reader reset
        // its segment at the eos/pad, hashing what followed as a fresh start.
        // The reference does not: position 4+ must see token 2 as an
        // ordinary predecessor.
        let with_pad = hasher.row_ids(&[50, 2, 51, 52, 5]).expect("rows");
        let with_other = hasher.row_ids(&[50, 9, 51, 52, 5]).expect("rows");
        assert_ne!(&with_pad[4 * 24..], &with_other[4 * 24..]);
        // And a fresh-start hash of [51, 52, 5] differs from the continuing
        // one, proving no reset happened.
        let fresh = hasher.row_ids(&[51, 52, 5]).expect("rows");
        assert_ne!(&with_pad[2 * 24..], &fresh[0..24]);
    }

    /// DSV41's prepared image span: `129280` start, `129281` feature,
    /// `129282` newline, `129283` end;
    /// `ignition/recipes/deepseek41/contract.py:24-25`). The ids are produced
    /// by the image expansion inside the 129,284-token prepared input
    /// vocabulary, but the Engram map is the 129,280-entry text vocabulary, so
    /// every span id is outside it. The placeholder (`129264`) is inside the
    /// text vocabulary and is not this case. The golden test map is 64
    /// entries; all four ids are outside either map by construction.
    const DSV41_IMAGE_SPAN: [i64; 4] = [129_280, 129_281, 129_282, 129_283];

    #[test]
    fn ids_outside_the_token_map_hash_like_dead() {
        let catalog = golden_catalog();
        let hasher = catalog.tables[0].hasher(&catalog).expect("hasher");
        assert!(
            DSV41_IMAGE_SPAN
                .iter()
                .all(|&id| (id as u64) >= catalog.token_map.len() as u64 && id != DEAD),
            "every prepared image id must be outside the map for this test to mean anything"
        );
        let tokens = [
            7,
            8,
            DSV41_IMAGE_SPAN[0],
            10,
            DSV41_IMAGE_SPAN[1],
            12,
            DSV41_IMAGE_SPAN[2],
            14,
            DSV41_IMAGE_SPAN[3],
        ];
        let masked = hasher
            .row_ids(&tokens)
            .expect("an out-of-map id is dead, not an error");
        let mut dead_tokens = tokens;
        for position in [2, 4, 6, 8] {
            dead_tokens[position] = DEAD;
        }
        let dead = hasher.row_ids(&dead_tokens).expect("rows");
        assert_eq!(masked, dead, "both vectors must be identical");
    }

    #[test]
    fn an_out_of_map_token_blocks_every_later_position_that_reaches_it() {
        let catalog = golden_catalog();
        let hasher = catalog.tables[0].hasher(&catalog).expect("hasher");
        let heads = hasher.heads();
        let masked = hasher
            .row_ids(&[7, 8, DSV41_IMAGE_SPAN[0], 10, 11, 12])
            .expect("rows");
        let dead = hasher.row_ids(&[7, 8, DEAD, 10, 11, 12]).expect("rows");
        assert_eq!(masked, dead);
        // Positions 2..=5 have a window reaching the marker, so they are
        // blocked; position 1 and earlier are untouched.
        let clean = hasher.row_ids(&[7, 8, 9, 10, 11, 12]).expect("rows");
        assert_eq!(&masked[0..2 * heads], &clean[0..2 * heads]);
        for position in 2..6 {
            assert_ne!(
                &masked[position * heads..(position + 1) * heads],
                &clean[position * heads..(position + 1) * heads],
                "position {position} must be blocked by the dead token"
            );
        }
        assert!(
            masked.iter().all(|&row| row < hasher.span_rows),
            "every row must stay inside {} staged row(s)",
            hasher.span_rows
        );
    }

    #[test]
    fn golden_staged_catalog_hashers_agree_with_direct_construction() {
        // The conversion path (Payload2Engram -> EngramCatalog) must produce
        // the same hashers as the direct construction above.
        let rows_1 = crate::engram::golden::OFFSETS_1[23] + crate::engram::golden::PRIMES_1[23];
        let rows_14 = crate::engram::golden::OFFSETS_14[23] + crate::engram::golden::PRIMES_14[23];
        let staged = golden_staged(rows_1, rows_14);
        let payload_len = staged
            .tables
            .iter()
            .map(|table| table.weights_bytes + table.scales_bytes)
            .sum::<u64>();
        let catalog = EngramCatalog::from_staged(&staged, payload_len).expect("catalog");
        let direct = golden_catalog();
        for (converted, hand) in catalog
            .hashers()
            .expect("hashers")
            .iter()
            .zip(direct.hashers().expect("hashers").iter())
        {
            let tokens = [5i64, 8, 13, 21, 34];
            assert_eq!(
                converted.row_ids(&tokens).expect("rows"),
                hand.row_ids(&tokens).expect("rows")
            );
        }
    }

    #[test]
    fn row_ids_last_is_the_tail_of_row_ids() {
        let catalog = golden_catalog();
        let pad = i64::from(crate::engram::golden::PAD_TOKEN_ID);
        let windows: Vec<Vec<i64>> = vec![
            vec![],
            vec![DEAD],
            vec![pad],
            vec![DEAD, pad],
            vec![21, DEAD],
            vec![5, 8, DEAD, 21],
            vec![pad, 8, 13, 21],
        ];
        for hasher in catalog.hashers().expect("hashers") {
            let heads = hasher.heads();
            for tokens in &windows {
                let all = hasher.row_ids(tokens).expect("all rows");
                let last = hasher.row_ids_last(tokens).expect("last rows");
                if tokens.is_empty() {
                    assert!(last.is_empty(), "an empty window has no position");
                    assert!(all.is_empty());
                    continue;
                }
                assert_eq!(last.len(), heads);
                assert_eq!(
                    last,
                    all[tokens.len() * heads - heads..],
                    "window {tokens:?} of table {}",
                    hasher.layer()
                );
            }
        }
    }

    #[test]
    fn fast_modulo_and_order4_slice_match_reference_position_hash() {
        let primes = [
            1u64,
            2,
            3,
            5,
            17,
            65_537,
            16_000_057,
            16_001_009,
            1_000_000_007,
            u64::MAX,
        ];
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        for &d in &primes {
            let col = ColumnHash::new(d, Some(0), u64::MAX);
            for &edge in &[
                0u64,
                1,
                d.saturating_sub(1),
                d,
                d.saturating_add(1),
                u64::MAX - 1,
                u64::MAX,
            ] {
                assert_eq!(col.modulo(edge), edge % d, "edge={edge} d={d}");
            }
            for _ in 0..256 {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                assert_eq!(col.modulo(x), x % d, "x={x} d={d}");
            }
        }

        let catalog = golden_catalog();
        let tokens: Vec<i64> = vec![DEAD, 5, 8, 13, 999_999, 21, 34, 55, DEAD, 2, 8, 13, 21];
        for hasher in catalog.hashers().expect("hashers") {
            let fast = hasher.row_ids(&tokens).expect("fast order4 rows");
            let mut slow = Vec::with_capacity(tokens.len() * hasher.heads());
            let mut products = vec![0u64; hasher.multipliers.len()];
            for pos in 0..tokens.len() {
                hasher
                    .hash_position(&tokens, pos, &mut products, &mut slow)
                    .expect("slow ref");
            }
            assert_eq!(
                fast,
                slow,
                "order4 fast path drifted on table {}",
                hasher.layer()
            );
        }
    }

    #[test]
    fn push_row_ids_last_matches_row_ids_tail_for_fast_and_head_partitioned() {
        let mut catalog = golden_catalog();
        // Also exercise the non-fast-blocks head-partitioned path (DEAD_ROW for unowned heads).
        catalog.tables[1].row_layout = crate::engram::EngramRowLayout::HeadPartitioned;
        catalog.tables[1].selected.rows = catalog.tables[1].hash.offsets[12];
        let cases: &[&[i64]] = &[
            &[],
            &[7],
            &[DEAD],
            &[7, 8],
            &[7, DEAD, 9],
            &[7, 8, 9, 10],
            &[7, 8, 9, 10, 11, 12],
            &[7, 999_999, 9, 10, 11],
        ];
        for hasher in catalog.hashers().expect("hashers") {
            let heads = hasher.heads();
            for &tokens in cases {
                let all = hasher.row_ids(tokens).expect("all");
                let mut pushed = vec![0xdead_beefu64];
                hasher.push_row_ids_last(tokens, &mut pushed).expect("push");
                let expected = if tokens.is_empty() {
                    &[][..]
                } else {
                    &all[all.len() - heads..]
                };
                assert_eq!(&pushed[1..], expected);
                assert_eq!(hasher.row_ids_last(tokens).expect("last"), expected);
            }
        }
    }

    #[test]
    fn column_hash_64bit_reciprocal_matches_128bit_division_across_edge_primes() {
        let primes = [
            2u64,
            3,
            5,
            7,
            11,
            257,
            65_537,
            1_000_003,
            u64::from(u32::MAX),
            (1u64 << 63) - 1,
            1u64 << 63,
            u64::MAX - 1,
            u64::MAX,
        ];
        for p in primes {
            let col = ColumnHash::new(p, Some(0), u64::MAX);
            let expected = ((1u128 << 64) / u128::from(p)) as u64;
            assert_eq!(col.recip, expected, "reciprocal drift for prime={p}");
            for x in [
                0u64,
                1,
                p - 1,
                p,
                p.saturating_add(1),
                u64::MAX / 2,
                u64::MAX,
            ] {
                assert_eq!(col.modulo(x), x % p, "modulo drift for x={x} p={p}");
            }
        }
        let deg0 = ColumnHash::new(0, Some(0), 10);
        let deg1 = ColumnHash::new(1, Some(0), 10);
        assert_eq!(deg0.recip, 0);
        assert_eq!(deg1.recip, 0);
        assert_eq!(deg1.modulo(12345), 0);
    }

    #[test]
    fn engram_hasher_inline_and_heap_storage_parity_and_push_row_ids() {
        let catalog = golden_catalog();
        let tokens: Vec<i64> = (0..40)
            .map(|i| if i % 11 == 0 { DEAD } else { i * 3 + 5 })
            .collect();

        // Inline storage (24 heads <= INLINE_MAX_COLUMNS=32): verify push_row_ids
        // appends exact bytes matching row_ids without clobbering existing prefix.
        for hasher in catalog.hashers().expect("hashers") {
            let expected = hasher.row_ids(&tokens).expect("row_ids");
            let mut buf = vec![0x1122_3344_5566_7788u64];
            hasher
                .push_row_ids(&tokens, &mut buf)
                .expect("push_row_ids");
            assert_eq!(&buf[1..], expected.as_slice());
            assert_eq!(buf[0], 0x1122_3344_5566_7788u64);
        }

        // Heap fallback: 60 canonical heads (3 * 20 > INLINE_MAX_COLUMNS=32 and
        // per-block 20 > INLINE_MAX_BLOCK=16) must match scalar reference.
        let mut wide = catalog.clone();
        let table = &mut wide.tables[0];
        let mut primes = Vec::with_capacity(60);
        let mut offsets = Vec::with_capacity(60);
        let mut off = 0u64;
        for i in 0..60u64 {
            let p = 101 + i * 2;
            primes.push(p);
            offsets.push(off);
            off += p;
        }
        table.hash.orders = (0..60).map(|i| (i / 20 + 2) as u32).collect();
        table.hash.primes = primes;
        table.hash.offsets = offsets;
        table.selected.rows = off;
        let hasher = wide.tables[0].hasher(&wide).expect("wide heap hasher");
        assert!(matches!(hasher.columns, ColumnStorage::Heap(_)));
        assert!(matches!(hasher.fast_blocks, Some(FastBlocks::Heap(_))));
        let fast = hasher.row_ids(&tokens).expect("fast wide");
        let mut pushed = Vec::new();
        hasher
            .push_row_ids(&tokens, &mut pushed)
            .expect("pushed wide");
        assert_eq!(fast, pushed);
        let mut slow_hasher = hasher.clone();
        slow_hasher.fast_blocks = None;
        let slow = slow_hasher.row_ids(&tokens).expect("slow wide");
        assert_eq!(fast, slow, "heap fast-blocks drifted from scalar reference");
        for pos in 0..tokens.len() {
            let last = hasher.row_ids_last(&tokens[..=pos]).expect("last wide");
            assert_eq!(last, &fast[pos * 60..(pos + 1) * 60]);
        }
    }

    #[test]
    fn compiled_hash_window_u32_to_i64_matches_row_ids_across_lookback_and_oov() {
        let catalog = golden_catalog();
        let oov = catalog.token_map.len() as u32 + 7;
        let prompt: Vec<u32> = vec![12, 21, 5, oov, 9, 14, 21, 21, 3, 8, oov, oov, 17, 4, 2, 19];
        let reference = |table: &EngramTable, start: usize, end: usize| -> Vec<i64> {
            let lookback = table.hash.multipliers.len().saturating_sub(1);
            let context = start.saturating_sub(lookback);
            let window: Vec<i64> = prompt[context..end].iter().map(|&t| i64::from(t)).collect();
            let hasher = table.hasher(&catalog).expect("hasher");
            let heads = table.staged_heads();
            let rows = hasher.row_ids(&window).expect("row_ids");
            let mut out: Vec<i64> = rows[(start - context) * heads..(end - context) * heads]
                .iter()
                .map(|r| i64::try_from(*r).unwrap_or(-1))
                .collect();
            let map_len = catalog.token_map.len();
            for (pos, &tok) in prompt[start..end].iter().enumerate() {
                if (tok as usize) >= map_len {
                    out[pos * heads..(pos + 1) * heads].fill(-1);
                }
            }
            out
        };
        for table in &catalog.tables {
            let hasher = table.hasher(&catalog).expect("hasher");
            let compiled = table.compile_hasher(&catalog).expect("compiled");
            for (start, end) in [(0, 1), (0, 6), (1, 8), (3, 12), (4, 16), (10, 16)] {
                let want = reference(table, start, end);
                assert_eq!(
                    hasher.hash_window_u32_to_i64(&prompt, start, end).unwrap(),
                    want,
                    "borrowed hasher window {start}..{end} layer {}",
                    table.layer
                );
                assert_eq!(
                    compiled
                        .hash_window_u32_to_i64(&catalog, table, &prompt, start, end)
                        .unwrap(),
                    want,
                    "compiled hasher window {start}..{end} layer {}",
                    table.layer
                );
            }
        }
    }
}
