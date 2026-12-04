use super::parse_read_bytes;

#[test]
fn the_proc_io_read_bytes_field_is_parsed() {
    assert_eq!(
        parse_read_bytes("rchar: 90\nwchar: 8\nsyscr: 2\nread_bytes: 123456\nwrite_bytes: 0\n"),
        Some(123456)
    );
    assert_eq!(parse_read_bytes("rchar: 90\n"), None);
    assert_eq!(parse_read_bytes("read_bytes: not-a-number\n"), None);
}
