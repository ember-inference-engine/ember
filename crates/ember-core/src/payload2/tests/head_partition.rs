//! Head-partition layout tests, moved out of `tests.rs` unchanged.

use super::*;
/// Four partitions of rows `[10, 12, 9, 11]` with eight heads, head `h` owned
/// by partition `h % 4` and packed in head order (Wave-6's TP4 layout).
fn head_partitioned_table() -> (Payload2EngramTable, Vec<EngramShardWire>) {
    let primes = vec![5u64, 7, 2, 5, 5, 5, 7, 6];
    let mut offsets = vec![0u64; primes.len()];
    let mut shards = Vec::new();
    let mut first_row = 0u64;
    for rank in 0..4u32 {
        let mut rows = 0;
        for head in (rank as usize..primes.len()).step_by(4) {
            offsets[head] = first_row + rows;
            rows += primes[head];
        }
        shards.push(EngramShardWire {
            rank,
            first_row,
            rows,
            weights: None,
            scales: None,
        });
        first_row += rows;
    }
    let table = Payload2EngramTable {
        layer: 1,
        rows: first_row,
        embedding_width: 256,
        scale_block: 32,
        encoding: 1,
        weight_buffer: String::new(),
        scale_buffer: String::new(),
        hash_buffer: String::new(),
        ready_event: String::new(),
        request_buffer: String::new(),
        global_scale: 0.0,
        method: 1,
        orders: vec![2; primes.len()],
        multipliers: vec![3, 5],
        row_layout: EngramRowLayout::classify(shards.iter().map(|s| s.rows), &primes, &offsets),
        primes,
        offsets,
        selected_rank: 0,
        selected_first_row: 0,
        selected_rows: shards[0].rows,
        weights_offset: 0,
        scales_offset: 0,
        weights_bytes: 0,
        scales_bytes: 0,
        staged_heads: None,
    };
    (table, shards)
}

#[test]
fn head_partitions_hold_whole_heads_and_every_partition_owns_one() {
    let (table, shards) = head_partitioned_table();
    assert_eq!(table.row_layout, EngramRowLayout::HeadPartitioned);
    assert_eq!(
        shards.iter().map(|s| s.rows).collect::<Vec<_>>(),
        [10, 12, 9, 11]
    );
    validate::validate_head_partitions(&table, &shards, true).expect("Wave-6 layout");

    // The same layout behind the GPU mailbox (no token map) is refused: the
    // `PleTable` reader indexes span-local rows and has no head remap.
    let error = validate::validate_head_partitions(&table, &shards, false)
        .expect_err("a head-partitioned mailbox table");
    assert!(
        matches!(
            &error,
            Error::Unsupported {
                feature: "engram-head-partitions",
                ..
            }
        ),
        "{error}"
    );

    // Head 1 moved one row down straddles partitions 0 and 1.
    let mut straddling = table.clone();
    straddling.offsets[1] -= 1;
    let error = validate::validate_head_partitions(&straddling, &shards, true)
        .expect_err("a head across two partitions");
    assert!(
        error.to_string().contains("head 1 spans rows [9, 16)"),
        "{error}"
    );

    // A degenerate prime is refused even inside one partition.
    let mut degenerate = table.clone();
    degenerate.primes[0] = 1;
    assert!(validate::validate_head_partitions(&degenerate, &shards, true).is_err());

    // A trailing partition past every head owns none of them.
    let mut split = shards.clone();
    split.push(EngramShardWire {
        rank: 4,
        first_row: 42,
        rows: 2,
        weights: None,
        scales: None,
    });
    let error =
        validate::validate_head_partitions(&table, &split, true).expect_err("an empty partition");
    assert!(
        error.to_string().contains("partition 4 owns no hash head"),
        "{error}"
    );
}
