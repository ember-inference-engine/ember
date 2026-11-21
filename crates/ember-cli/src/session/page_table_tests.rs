use super::page_table_row;

#[test]
fn a_request_row_holds_its_pages_and_marks_the_rest_unowned() {
    let row = page_table_row(&[0, 1, 2, 3], 8);
    assert_eq!(row, vec![0, 1, 2, 3, -1, -1, -1, -1]);
}

#[test]
fn a_prompt_longer_than_the_row_is_cut_not_aliased() {
    // The bug this guards: a row that stops early and leaves zeros makes every later
    // page alias page 0, so the cache silently holds the wrong KV.
    let row = page_table_row(&[0, 1, 2, 3, 4, 5], 4);
    assert_eq!(row, vec![0, 1, 2, 3]);
    assert!(!row.contains(&-1), "a full row carries no sentinel");
}

#[test]
fn an_empty_request_still_has_its_whole_row_invalid() {
    assert_eq!(page_table_row(&[], 4), vec![-1, -1, -1, -1]);
}

#[test]
fn a_multi_row_page_table_stages_one_row_not_all_of_them() {
    // The ABI5 payload package declares page_tables as `[4, 1024]` int32:
    // capacity 16,384 B. Reading capacity / 4 gave 4,096 entries and wrote
    // lane 0's pages over lanes 1..3, so a four-lane decode read lane 0's
    // KV for every lane.
    use ember_core::plan::BufferBinding;
    let table = BufferBinding {
        name: "page_tables".into(),
        capacity: 4 * 1024 * 4,
        dtype: "int32".into(),
        shape: vec![4, 1024],
        device: None,
        offset: None,
        arena_selector: None,
    };
    assert_eq!(super::page_table_entries(&table), 1024);
    let flat = BufferBinding {
        capacity: 4096,
        shape: vec![],
        ..table
    };
    assert_eq!(super::page_table_entries(&flat), 1024);
}
