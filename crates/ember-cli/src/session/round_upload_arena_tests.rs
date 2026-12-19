use super::RoundUploadArena;

/// Offsets advance, bytes read back from the locked region, and a new
/// round resets the cursor (growing the allocation when it must). A host
/// without a CUDA context cannot lock memory; the arena then reports an
/// error and the round falls back to pageable copies, so the test skips.
#[test]
fn the_round_upload_arena_reuses_its_pinned_bytes() {
    let Ok(mut arena) = RoundUploadArena::new(64) else {
        return;
    };
    arena.begin_round(12).expect("reserve a round");
    let first = arena.put(b"abcdefgh").expect("first write");
    let second = arena.put(b"ijkl").expect("second write");
    assert_eq!(first, 0);
    assert_eq!(second, 8);
    assert_eq!(arena.get(first, 8), b"abcdefgh");
    assert_eq!(arena.get(second, 4), b"ijkl");
    assert_eq!(arena.staged_bytes(), b"abcdefghijkl");

    arena.begin_round(80).expect("grow for a wider round");
    assert!(arena.staged_bytes().is_empty());
    let wide = arena.put(&[7u8; 80]).expect("wide write");
    assert_eq!(wide, 0);
    assert_eq!(arena.get(wide, 80), &[7u8; 80]);
}
