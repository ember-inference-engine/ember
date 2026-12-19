//! Format facts: Engram n-gram hash.
//!
//! Every item below is a fact of the format, read from the upstream file named
//! beside it at the named commit. The logic that consumes these facts lives in
//! `hash`; this module states what the format itself declares.
//!
//! Sources and licence (one line per fact group):
//! * n-gram hash — `inference/engram.py::NgramHashState.forward` in the
//!   DeepSeek-V4.1-Flash-1017 checkpoint release; the release's `encoding/`
//!   directory is MIT, but no licence for `inference/engram.py` is stated in
//!   this repository; read 2026-11-27.
//!
//! Kernel-exact (c) arithmetic, proved against recorded rows and tensors:
//! * the hashed rows — `hash_matches_the_reference_golden_vectors` (both
//!   layers' recorded golden rows at every position and column).
//! * every position's columns — `every_position_yields_its_heads_and_duplicates_repeat`
//!   (24 head rows per position; identical tokens hash identically).
//! * the blocked look-back pad — `start_padding_uses_the_compressed_pad_not_the_raw_pad_id`
//!   (the compressed pad id, not the raw pad token id).
//! * DEAD blocking — `dead_positions_block_their_whole_window_and_nothing_before`
//!   (a DEAD token taints every window reaching it and nothing earlier).
//! * out-of-map blocking — `an_out_of_map_token_blocks_every_later_position_that_reaches_it`
//!   (an id outside the token map is DEAD, not an error).
//! * the recorded prompt's rows — `ple_independence` (the 44-token prompt's
//!   704 row ids).

use super::EngramTable;
use crate::{Error, Result};

/// The reference's dead-token sentinel (`NgramHashState.DEAD`): a position
/// that takes no part in any n-gram (an image span, cached as DEAD).
pub const DEAD: i64 = -1;

/// The row id of a head another rank owns in a head-partitioned table
/// (`DEAD as u64`). Staging zero-fills it and its hash word is -1, which is
/// the id the device request remap publishes for an unowned head.
pub const DEAD_ROW: u64 = DEAD as u64;

/// Per position `i` and look-back shift `s` in `0..max_ngram`:
///
/// * `source = tokens[i - s]` (`DEAD` when `i - s` is before the sequence
///   start or the position is dead);
/// * `blocked` is **sticky**: once the start or a DEAD token blocks a shift,
///   every larger shift stays blocked, so an n-gram never spans a DEAD token;
/// * a blocked shift hashes `pad = token_map[pad_token_id]`, never the
///   tokenizer's eos;
/// * `product[s] = chosen · multipliers[s]`, and the running XOR after
///   including shift `i` is the hash of the `(i+1)`-gram, reduced into its
///   own prime bucket: `offsets[c] + rolling % primes[c]` for column
///   `c = block·heads + head`.
///
/// There is no EOS/segment reset anywhere: a token equal to the eos or the
/// pad id is an ordinary token. Duplicate tokens hash identically at
/// identical offsets, and the caller keeps order.
#[allow(clippy::too_many_arguments)]
pub(super) fn hash_position(
    token_map: &[u32],
    pad: u64,
    multipliers: &[u64],
    primes: &[u64],
    table: &EngramTable,
    head_width: usize,
    compact: bool,
    span_rows: u64,
    layer: u32,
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
        let outside_map = !(0..token_map.len() as i64).contains(&value);
        blocked = blocked || outside_map;
        let compressed = if blocked {
            pad
        } else {
            u64::from(token_map[value as usize])
        };
        *product = compressed.wrapping_mul(multipliers[shift]);
    }
    let mut rolling = products[0];
    for (shift_minus_one, product) in products[1..].iter().enumerate() {
        rolling ^= product;
        let shift = shift_minus_one + 1;
        let block = (shift - 1) * head_width;
        for head in 0..head_width {
            let column = block + head;
            let Some(offset) = table.span_offset(column) else {
                if compact {
                    // Compact stages only the owned columns; the device
                    // request remap never sees an unowned position.
                    continue;
                }
                out.push(DEAD_ROW);
                continue;
            };
            let row = offset + rolling % primes[column];
            if row >= span_rows {
                return Err(Error::Manifest(format!(
                    "engram table {} column {column} hashed row {row} outside its \
                     {} staged row(s)",
                    layer, span_rows
                )));
            }
            out.push(row);
        }
    }
    Ok(())
}
