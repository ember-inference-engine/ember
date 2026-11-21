//! The reference n-gram hash, ported from the checkpoint's
//! `inference/engram.py::NgramHashState.forward`.
//!
//! Per position `i` and look-back shift `s` in `0..max_ngram`:
//!
//! * `source = tokens[i - s]` (`DEAD` when `i - s` is before the sequence
//!   start or the position is dead;
//! * `blocked` is **sticky**: once the start or a DEAD token blocks a shift,
//!   every larger shift stays blocked, so an n-gram never spans a DEAD token;
//! * a blocked shift hashes `pad = token_map[pad_token_id]`, never the
//!   tokenizer's eos;
//! * `product[s] = chosen · multipliers[s]`, and the running XOR after
//!   including shift `i` is the hash of the `(i+1)`-gram, reduced into its
//!   own prime bucket: `offsets[c] + rolling % primes[c]` for column
//!   `c = block·heads + head`.
//!
//! There is no EOS/segment reset anywhere: a token equal to the eos or the
//! pad id is an ordinary token. Duplicate tokens hash identically at
//! identical offsets, and the caller keeps order.

use super::{EngramCatalog, EngramTable};
use crate::{Error, Result};

/// The reference's dead-token sentinel (`NgramHashState.DEAD`): a position
/// that takes no part in any n-gram (an image span, cached as DEAD).
pub const DEAD: i64 = -1;

/// One table's host hasher over the catalog's shared token map.
#[derive(Debug, Clone)]
pub struct EngramHasher<'a> {
    token_map: &'a [u32],
    pad: u64,
    multipliers: &'a [u64],
    primes: &'a [u64],
    offsets: &'a [u64],
    /// Total lookup columns (`orders.len()`).
    heads: usize,
    /// Columns per n-gram block (`orders.len() / (multipliers.len() - 1)`),
    /// the reference's `n_heads`.
    head_width: usize,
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
        let heads = table.hash.heads();
        let blocks = table.hash.multipliers.len() - 1;
        if heads == 0 || blocks == 0 || !heads.is_multiple_of(blocks) {
            return Err(Error::Manifest(format!(
                "engram table {} hash geometry does not divide {heads} column(s) into \
                 {blocks} n-gram block(s)",
                table.layer
            )));
        }
        Ok(EngramHasher {
            token_map: &catalog.token_map,
            pad,
            multipliers: &table.hash.multipliers,
            primes: &table.hash.primes,
            offsets: &table.hash.offsets,
            heads,
            head_width: heads / blocks,
            span_rows: table.selected.rows,
            layer: table.layer,
        })
    }

    /// Lookup columns this hasher produces per position.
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
    /// table, so they are also global row ids.
    ///
    /// `tokens` are raw tokenizer ids. A negative value is the reference's
    /// DEAD marker (an image span), and an id at or beyond the token map is
    /// dead too: `ignition/recipes/deepseek41/engram.py:131-132` maps every
    /// raw id outside the map to `-1` (`text = (raw >= 0) & (raw <
    /// self.token_map.numel()`, and DSV41's prepared image span
    /// 129_280..=129_283 is outside the 129_280-entry text map, so an image
    /// boundary stops every n-gram instead of failing the request. A dead row
    /// is zero-filled by the reader (`helios/src/engram/reader.rs:449-457`).
    pub fn row_ids(&self, tokens: &[i64]) -> Result<Vec<u64>> {
        let mut out = Vec::with_capacity(tokens.len() * self.heads);
        // `products[0]` is the current token, `products[s]` the s-th back.
        let mut products = vec![0u64; self.multipliers.len()];
        for position in 0..tokens.len() {
            self.hash_position(tokens, position, &mut products, &mut out)?;
        }
        Ok(out)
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
        let Some(position) = tokens.len().checked_sub(1) else {
            return Ok(Vec::new());
        };
        let mut products = vec![0u64; self.multipliers.len()];
        let mut out = Vec::with_capacity(self.heads);
        self.hash_position(tokens, position, &mut products, &mut out)?;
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
        let mut blocked = false;
        for (shift, product) in products.iter_mut().enumerate() {
            let source = position as i64 - shift as i64;
            let value = if source < 0 {
                DEAD
            } else {
                tokens[source as usize]
            };
            // `engram.py:131-132`: only ids inside the map are text; every
            // other id (negative, or past the map - DSV41's prepared image
            // span, 129_280..=129_283) becomes the dead marker, so the image
            // boundary stops the window exactly like a cached DEAD position.
            let outside_map = !(0..self.token_map.len() as i64).contains(&value);
            blocked = blocked || outside_map;
            let compressed = if blocked {
                self.pad
            } else {
                u64::from(self.token_map[value as usize])
            };
            *product = compressed.wrapping_mul(self.multipliers[shift]);
        }
        let mut rolling = products[0];
        for (shift_minus_one, product) in products[1..].iter().enumerate() {
            rolling ^= product;
            let shift = shift_minus_one + 1;
            let block = (shift - 1) * self.head_width;
            for head in 0..self.head_width {
                let column = block + head;
                let row = self.offsets[column] + rolling % self.primes[column];
                if row >= self.span_rows {
                    return Err(Error::Manifest(format!(
                        "engram table {} column {column} hashed row {row} outside its \
                         {} staged row(s)",
                        self.layer, self.span_rows
                    )));
                }
                out.push(row);
            }
        }
        Ok(())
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
}
