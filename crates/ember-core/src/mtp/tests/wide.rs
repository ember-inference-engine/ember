use super::*;
use crate::completion::{read_record, RecordLayout};

fn wide_row(
    capacity: usize,
    emitted: usize,
    offered: usize,
    accepted: usize,
    width: usize,
    tokens: &[i64],
) -> Vec<i64> {
    assert_eq!(tokens.len(), emitted);
    let mut w = vec![0i64; RECORD_FIELD_WORDS + capacity];
    w[0] = 7;
    w[1] = 12;
    w[2] = 53 + emitted as i64;
    w[3] = 1 + emitted as i64;
    w[4] = tokens.last().copied().unwrap_or(-1);
    w[5] = 1;
    w[8] = emitted as i64;
    w[9] = offered as i64;
    w[10] = accepted as i64;
    w[12] = -1;
    w[13] = 52 + emitted as i64;
    w[15] = width as i64;
    w[RECORD_FIELD_WORDS..RECORD_FIELD_WORDS + emitted].copy_from_slice(tokens);
    w[RECORD_FIELD_WORDS + emitted..].fill(-1);
    w
}

#[test]
fn spec_graph_from_name_accepts_wide_horizons_and_refuses_out_of_bounds() {
    assert_eq!(
        SpecGraph::from_name("packed-speculative1x32-drafts31-tokens32"),
        Some(SpecGraph {
            batch: 1,
            drafts: 31,
            width: 32,
            packed: 32,
        })
    );
    assert_eq!(
        SpecGraph::from_name("packed-speculative1x128-drafts127-tokens128"),
        Some(SpecGraph {
            batch: 1,
            drafts: 127,
            width: 128,
            packed: 128,
        })
    );
    assert_eq!(
        SpecGraph::from_name("speculative1x64"),
        Some(SpecGraph {
            batch: 1,
            drafts: 63,
            width: 64,
            packed: 64,
        })
    );

    for bad in [
        "speculative1x0",
        "speculative1x129",
        "packed-speculative1x0-drafts0-tokens1",
        "packed-speculative1x129-drafts128-tokens129",
        "packed-speculative1x129-drafts127-tokens129",
    ] {
        assert!(SpecGraph::from_name(bad).is_none(), "{bad} must be refused");
    }
}

#[test]
fn wide_records_parse_while_from_words_remains_strict_abi4() {
    for capacity in [16usize, 32, 64, 128] {
        let full_tokens: Vec<i64> = (200..200 + capacity as i64).collect();
        let row = wide_row(
            capacity,
            capacity,
            capacity - 1,
            capacity - 1,
            capacity,
            &full_tokens,
        );
        assert_eq!(row.len(), RECORD_FIELD_WORDS + capacity);

        let parsed = Record::from_row_words(&row).unwrap();
        assert_eq!(parsed.tokens.len(), capacity);
        assert_eq!(parsed.vector(), &full_tokens[..]);

        let bytes: Vec<u8> = row.iter().flat_map(|w| w.to_le_bytes()).collect();
        let layout = RecordLayout::from_shape(&[row.len() as u64]).unwrap();
        let read = read_record(&bytes, &layout, 0, 0).unwrap();
        assert_eq!(read, parsed);

        // Partial emission inside a wide row keeps -1 padding.
        let partial_emitted = capacity / 2;
        let partial_tokens = &full_tokens[..partial_emitted];
        let partial_row = wide_row(
            capacity,
            partial_emitted,
            capacity - 1,
            partial_emitted - 1,
            capacity,
            partial_tokens,
        );
        let partial = Record::from_row_words(&partial_row).unwrap();
        assert_eq!(partial.vector(), partial_tokens);
        assert!(partial.tokens[partial_emitted..].iter().all(|&t| t == -1));

        // Strict ABI-4 constructor still refuses every non-24-word row.
        assert_eq!(
            Record::from_words(&row),
            Err(RecordFault::WrongWordCount(RECORD_FIELD_WORDS + capacity))
        );
    }

    // Strict ABI-4 constructor also refuses width > 8 on a 24-word row.
    let mut abi4_row = wide_row(8, 1, 0, 0, 8, &[42]);
    assert!(Record::from_words(&abi4_row).is_ok());
    abi4_row[15] = 9;
    assert_eq!(
        Record::from_words(&abi4_row),
        Err(RecordFault::WidthExceedsCapacity {
            width: 9,
            capacity: 8,
        })
    );
    assert_eq!(
        Record::from_words(&abi4_row[..23]),
        Err(RecordFault::WrongWordCount(23))
    );

    // T = 129 (145 words) is refused.
    let too_wide = wide_row(129, 1, 0, 0, 128, &[42]);
    assert_eq!(
        Record::from_row_words(&too_wide),
        Err(RecordFault::WrongWordCount(145))
    );
}

#[test]
fn wide_rounds_commit_cleanly_and_handle_copy_mask_above_32_offered() {
    let lim = limits(256);
    let g64 = SpecGraph::from_name("speculative1x64").unwrap();
    let mut ln = lane(&lim, 900);
    let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
    let drafts: Vec<u32> = (1000..1063).collect();
    let mut rec = dev.round(&g64, &lim, &drafts, 63, 2000);
    rec.copy_mask = u32::MAX;
    assert!(rec.check().is_ok());

    let p = commit_round(&mut ln, &lim, &g64, 64, &rec, rec.sampled).unwrap();
    assert_eq!(p.published.len(), 64);
    assert_eq!(p.copy_mask, u32::MAX);
    assert_eq!(ln.consumed, 53 + 64);
    assert_eq!(ln.generated, 1 + 64);

    let g128 = SpecGraph::from_name("packed-speculative1x128-drafts127-tokens128").unwrap();
    let mut ln = lane(&lim, 900);
    let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
    let drafts: Vec<u32> = (100..227).collect();
    let rec = dev.round(&g128, &lim, &drafts, 127, 999);
    assert_eq!(rec.tokens.len(), 128);
    let roundtrip = Record::from_row_words(&words(&rec)).unwrap();
    assert_eq!(roundtrip, rec);

    let p = commit_round(&mut ln, &lim, &g128, 128, &rec, rec.sampled).unwrap();
    assert_eq!(p.published.len(), 128);
    assert_eq!(ln.consumed, 53 + 128);
    assert_eq!(ln.generated, 1 + 128);
}

#[test]
fn padded_tokens_pads_prefix_with_minus_one() {
    let tokens = padded_tokens(16, &[10, 20, 30]);
    assert_eq!(tokens.len(), 16);
    assert_eq!(&tokens[..3], &[10, 20, 30]);
    assert!(tokens[3..].iter().all(|&t| t == -1));
}
