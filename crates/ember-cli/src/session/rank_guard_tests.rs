use super::*;
use ember_core::pb::{put_bytes, put_msg, put_u64};
use std::sync::atomic::{AtomicUsize, Ordering};

struct TempDir(std::path::PathBuf);

impl TempDir {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("ember-rank-guard-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        TempDir(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Manifest with one rank record per entry of `records` (a `None` is a
/// record with no rank field, i.e. rank 0). Mirrors the fixture in
/// ember-core's rank tests.
fn manifest_bytes(records: &[Option<u64>]) -> Vec<u8> {
    let mut man = Vec::new();
    put_u64(&mut man, 1, 4);
    put_bytes(&mut man, 2, &[0x11; 32]);
    put_bytes(&mut man, 3, &[0x22; 32]);
    for (id, payload) in [(1u64, &[][..]), (2, &[][..]), (3, &[][..])] {
        let mut body = Vec::new();
        put_u64(&mut body, 1, id);
        put_bytes(&mut body, 2, payload);
        put_msg(&mut man, 4, &body);
    }
    for rank in records {
        let mut bundle = Vec::new();
        put_bytes(&mut bundle, 1, b"\x0c\x00");
        put_msg(&mut bundle, 8, &[]);
        let mut payload = Vec::new();
        if let Some(rank) = rank {
            put_u64(&mut payload, 1, *rank);
        }
        put_msg(&mut payload, 2, &bundle);
        let mut record = Vec::new();
        put_u64(&mut record, 1, 4);
        put_bytes(&mut record, 2, &payload);
        put_bytes(&mut record, 3, &[0u8; 64]);
        put_msg(&mut man, 5, &record);
    }
    man
}

fn write_package(dir: &TempDir, records: &[Option<u64>]) -> std::path::PathBuf {
    let payload = [1u8, 2, 3, 4];
    let manifest = manifest_bytes(records);
    let header = serde_json::json!({
        "__metadata__": {"format": "flare"},
        "flare.payload": {
            "dtype": "U8",
            "shape": [payload.len()],
            "data_offsets": [0, payload.len()],
        },
        "flare.metadata": {
            "dtype": "U8",
            "shape": [manifest.len()],
            "data_offsets": [payload.len(), payload.len() + manifest.len()],
        },
    });
    let header = serde_json::to_vec(&header).unwrap();
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&header);
    bytes.extend_from_slice(&payload);
    bytes.extend_from_slice(&manifest);
    let path = dir.path().join("pkg.safetensors");
    std::fs::write(&path, bytes).unwrap();
    path
}

#[test]
fn a_multi_rank_package_is_refused_before_the_publisher_is_read() {
    let dir = TempDir::new();
    let pkg = write_package(&dir, &[None, Some(1)]);
    // The package must be well-formed enough to reach the guard.
    let raw = Package::open(&pkg).unwrap();
    Metadata::parse(&raw.manifest_raw, raw.payload_len().unwrap()).unwrap();
    let err = match prepare_session_with(
        &pkg,
        Path::new("publisher-that-must-not-be-read"),
        "ns",
        0,
        true,
        None,
        None,
    ) {
        Ok(_) => panic!("multi-rank package must be refused"),
        Err(e) => e.to_string(),
    };
    assert!(
        err.contains("tensor-parallel package (2 ranks)") && err.contains("--rank"),
        "unexpected error: {err}"
    );
}

#[test]
fn a_single_rank_package_gets_past_the_guard() {
    let dir = TempDir::new();
    let pkg = write_package(&dir, &[None]);
    let err = match prepare_session_with(
        &pkg,
        Path::new("publisher-that-must-not-be-read"),
        "ns",
        0,
        true,
        None,
        None,
    ) {
        Ok(_) => panic!("expected a publisher-related error"),
        Err(e) => e.to_string(),
    };
    assert!(
        !err.contains("tensor-parallel"),
        "single-rank package must not trip the TP guard: {err}"
    );
    // The guard has passed; the next step is the publisher key, and the
    // path we gave does not exist.
    assert!(
        err.to_lowercase().contains("publisher") || err.contains("No such file"),
        "expected a publisher-related error, got: {err}"
    );
}
