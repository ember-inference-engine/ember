//! The rank-local compact head layout: a compact rank stages `24 / world`
//! canonical columns, so its mailbox, planes and host lookahead count
//! `tokens * staged_heads` rows. Split from `tests` to keep
//! `engram_delivery.rs` under the source-size limit.

use super::*;
use ember_core::engram::EngramRowLayout;

/// The DSV41 table with the rank-local six-head compact staging (owned
/// canonical columns 0, 4, 8, 12, 16, 20).
fn compact_table(layer: u32) -> EngramTable {
    let mut table = table(layer);
    let rows = DSV41_TOKENS * 6;
    table.rows = rows as u64;
    table.weights.bytes = (rows * DSV41_WEIGHT_ROW) as u64;
    table.scales.offset = table.weights.bytes;
    table.scales.bytes = (rows * DSV41_SCALE_ROW) as u64;
    table.selected.rows = rows as u64;
    table.staged = Some(vec![0u32, 4, 8, 12, 16, 20].into_boxed_slice());
    table
}

/// A small 24-head head-partitioned table with 2-row prime buckets. The
/// selected span holds canonical columns 0, 4, 8, 12, 16, 20; every other
/// column starts outside it. `compact` stages only the owned columns.
fn hashing_table(compact: bool) -> EngramTable {
    const OWNED: [usize; 6] = [0, 4, 8, 12, 16, 20];
    let mut table = table(1);
    let mut offsets = vec![1_000u64; 24];
    for (slot, &column) in OWNED.iter().enumerate() {
        offsets[column] = slot as u64 * 2;
    }
    table.rows = 2_000;
    table.selected = SelectedSpan {
        rank: 0,
        first_row: 0,
        rows: 12,
    };
    table.weights = PlaneRef {
        offset: 0,
        bytes: 12 * DSV41_WEIGHT_ROW as u64,
    };
    table.scales = PlaneRef {
        offset: 12 * DSV41_WEIGHT_ROW as u64,
        bytes: 12 * DSV41_SCALE_ROW as u64,
    };
    table.hash = HashGeometry {
        method: HashMethod::XorModulo,
        orders: vec![2u32, 3, 4]
            .into_iter()
            .flat_map(|order| std::iter::repeat_n(order, 8))
            .collect(),
        multipliers: vec![1, 3, 5, 7],
        primes: vec![2u64; 24],
        offsets,
    };
    table.row_layout = EngramRowLayout::HeadPartitioned;
    table.staged = compact.then(|| {
        OWNED
            .iter()
            .map(|&column| column as u32)
            .collect::<Vec<_>>()
            .into_boxed_slice()
    });
    table
}

/// A compact rank stages six columns, so one four-token launch hashes 24
/// compact rows and the ring/planes are sized for `tokens * 6`, not
/// `tokens * 24`.
#[test]
fn a_compact_mailbox_holds_tokens_times_local_heads() {
    let (dir, plan) = rank_plan_with_heads(0, 6);
    let table = compact_table(1);
    assert_eq!(table.staged_heads(), 6);
    let geometry = MailboxGeometry::resolve(&dir, &plan, &table).expect("compact mailbox geometry");
    assert_eq!(geometry.heads, 6);
    assert_eq!(geometry.row_capacity, DSV41_TOKENS * 6);
    assert_eq!(
        geometry.staging_bytes,
        DSV41_TOKENS * 6 * (DSV41_WEIGHT_ROW + DSV41_SCALE_ROW)
    );
    let rows = geometry
        .rows_for_tokens(DSV41_TOKENS)
        .expect("the compact launch fits");
    assert_eq!(rows, DSV41_TOKENS * 6);
    assert_eq!(geometry.weight_bytes(rows), DSV41_TOKENS * 6 * 256);
    assert_eq!(geometry.scale_bytes(rows), DSV41_TOKENS * 6 * 8);
    // One token more than the signed compact capacity is refused.
    assert!(geometry.rows_for_tokens(DSV41_TOKENS + 1).is_err());
}

/// The host prefill lookahead lays out six ids per token and slices its
/// window by the staged width. The compact output is exactly the full
/// 24-column hash restricted to the owned columns.
#[test]
fn a_compact_lookahead_hashes_six_ids_per_token() {
    const OWNED: [usize; 6] = [0, 4, 8, 12, 16, 20];
    let catalog_for = |table: EngramTable| EngramCatalog {
        token_map: (0..96).map(|token| (token * 7) % 96 / 3).collect(),
        pad_token_id: 2,
        compressed_vocabulary: 32,
        tables: vec![table],
    };
    let full = hashing_table(false);
    let compact = hashing_table(true);
    let full_catalog = catalog_for(full.clone());
    let compact_catalog = catalog_for(compact.clone());

    let prompt: Vec<u32> = (0..8).collect();
    let window: Vec<i64> = prompt[1..].iter().map(|&token| i64::from(token)).collect();
    let full_ids = full
        .hasher(&full_catalog)
        .expect("full hasher")
        .row_ids(&window)
        .expect("full hash");
    let compact_ids = compact
        .hasher(&compact_catalog)
        .expect("compact hasher")
        .row_ids(&window)
        .expect("compact hash");
    assert_eq!(compact_ids.len(), window.len() * 6);
    for position in 0..window.len() {
        for (slot, &column) in OWNED.iter().enumerate() {
            assert_eq!(
                compact_ids[position * 6 + slot],
                full_ids[position * 24 + column],
                "window position {position} column {column}"
            );
        }
    }

    let host = host_prefill_rows(&compact_catalog, &compact, &prompt, 4, 8)
        .expect("compact prefill lookahead");
    assert_eq!(host.len(), 4 * 6);
    let expected: Vec<i64> = compact_ids[(4 - 1) * 6..(8 - 1) * 6]
        .iter()
        .map(|&row| row as i64)
        .collect();
    assert_eq!(host, expected);
}
