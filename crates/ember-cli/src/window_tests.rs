use super::*;

/// Staging is skipped only for explicitly named buffers or addresses.
#[test]
fn staging_is_skipped_for_recomputed_buffers() {
    let mk = |name: &str| ember_core::FrameWrite {
        launch: 5,
        buffer: name.to_string(),
        alloc: None,
        offset: 0,
        data: None,
        len: 160,
        addr: 0x81197ab4000,
        synchronous: false,
        stream: None,
    };
    assert!(
        !skip_staging_named("", &mk("ple_scales")),
        "nothing skipped by default"
    );
    assert!(!skip_staging_named("", &mk("row_slot_ids")));
    // An explicit address matches too.
    assert!(skip_staging_named("0x81197ab4000", &mk("anything")));
    // An explicit name matches that buffer and only that buffer.
    assert!(skip_staging_named("ple_scales", &mk("ple_scales")));
    assert!(!skip_staging_named("ple_scales", &mk("row_slot_ids")));
    // A trimmed comma list names either entry, and no prefix of a name.
    assert!(skip_staging_named(
        " ple_scales , 0x81197ab4000 ",
        &mk("anything")
    ));
    assert!(!skip_staging_named("ple", &mk("ple_scales")));
}

#[test]
fn ldump_line_matches_the_hook_format() {
    let line = ldump_line(3, 0x81185fffe00, &[0xc6, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(
        line,
        "LDump[3] addr=0x81185fffe00 len=8 data=c600000000000000"
    );
}
