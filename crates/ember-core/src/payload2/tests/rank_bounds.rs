//! Per-rank engram row-id bounds, moved out of `tests.rs` unchanged.

use super::*;
/// The Wave-6 rank-1 abort (`#603`, `gpu/arms/ember-b1/server.log`): rank 1's
/// device published table-14 row 96004029, which its own partition holds, and
/// the host refused it against rank 0's 96003988 staged rows.
#[test]
fn each_rank_bounds_its_engram_row_ids_by_its_own_head_partition() {
    use crate::engram::{EngramCatalog, RowSource, SelectedSpan};

    // Any two-rank package carries per-rank views; plant table 14 in each.
    let (dir, path) = write(&fixture_file("abi5-ple-spec-tp2.safetensors"));
    let mut file = File::open(&path).unwrap();
    let layout = container::read_header(&mut file).unwrap();
    let mut p2 = Payload2::open(&path, &layout, &mut file).unwrap();
    for view in &mut p2.rank_views {
        view.engram = Some(Payload2Engram {
            token_map: vec![0, 1],
            pad_token_id: 0,
            compressed_vocabulary: 99_092,
            tables: vec![wave6_table14(view.rank)],
        });
    }
    // `Payload2::open` copies rank 0's staging to the package-wide field.
    p2.engram = p2.rank_views[0].engram.clone();
    p2.payload_len = 1 << 40;

    // A source over sparse planes of exactly the staged span's size.
    let planes = dir.join("table-14.planes");
    let source_for = |catalog: &EngramCatalog| {
        let table = catalog.layer(14).unwrap();
        let (weight_row, scale_row) = table.row_geometry();
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&planes)
            .unwrap();
        file.set_len(table.weights.bytes + table.scales.bytes)
            .unwrap();
        RowSource::disk(
            14,
            table.selected.rows,
            weight_row,
            scale_row,
            table.weights,
            table.scales,
            file,
        )
        .unwrap()
    };

    // Head 21 belongs to rank 1; its row 16000772 (prime 16000877) is
    // span-local id 96004029 on rank 1, inside rank 1's 96004134 rows.
    let id = 96_004_029;
    let rank1 = EngramCatalog::from_payload2(&p2, 1).unwrap();
    let table = rank1.layer(14).unwrap();
    let (weights, scales) = source_for(&rank1)
        .stage_ids(&[id as i64])
        .expect("rank 1 stages a row of its own partition");
    assert_eq!((weights.len(), scales.len()), (256, 8));
    assert_eq!(table.row_layout, EngramRowLayout::HeadPartitioned);
    assert_eq!(
        table.selected,
        SelectedSpan {
            rank: 1,
            first_row: 96_003_988,
            rows: 96_004_134,
        }
    );
    assert_eq!(table.span_offset(21).unwrap() + 16_000_772, id);

    // Rank 0's staging holds 41 rows fewer and not head 21; bounding rank 1's
    // id by it is the Wave-6 error, byte for byte.
    let rank0 = EngramCatalog::from_payload2(&p2, 0).unwrap();
    let table0 = rank0.layer(14).unwrap();
    assert_eq!(
        table0.selected,
        SelectedSpan {
            rank: 0,
            first_row: 0,
            rows: 96_003_988,
        }
    );
    assert_eq!(table0.span_offset(21), None);
    let error = source_for(&rank0).stage_ids(&[id as i64]).unwrap_err();
    assert_eq!(
        error.to_string(),
        "container: engram table 14 row 96004029 is outside its 96003988 staged row(s)"
    );
    std::fs::remove_dir_all(dir).unwrap();
}
