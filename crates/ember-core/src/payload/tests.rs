//! The `payload` tests, moved out of `payload.rs` unchanged.

#[test]
fn archive_lru_companion_cache_and_binary_search_handle_eviction_straddling_and_zeros() {
    let dir = TempDir::new();
    let mut layout_parts: Vec<serde_json::Value> = Vec::new();
    let mut expected = Vec::new();
    // 48 companions (> MAX_OPEN_COMPANIONS = 32) plus interleaved zero-fill gaps.
    for i in 0..48usize {
        if i % 6 == 2 {
            layout_parts.push(serde_json::json!([128u64, ""]));
            expected.extend(std::iter::repeat_n(0u8, 128));
        }
        let cname = format!("shard-{i:03}.safetensors");
        let payload: Vec<u8> = (0..512usize)
            .map(|j| ((i.wrapping_mul(31) ^ j.wrapping_mul(17)) & 0xff) as u8)
            .collect();
        let hdr = serde_json::json!({
            "__metadata__": {"format": "flare-data"},
            "flare.payload": {
                "dtype": "U8",
                "shape": [payload.len()],
                "data_offsets": [0, payload.len()],
            }
        });
        let hdr_bytes = serde_json::to_vec(&hdr).unwrap();
        let mut blob_file = Vec::with_capacity(8 + hdr_bytes.len() + payload.len());
        blob_file.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        blob_file.extend_from_slice(&hdr_bytes);
        blob_file.extend_from_slice(&payload);
        std::fs::write(dir.path().join(&cname), &blob_file).unwrap();
        layout_parts.push(serde_json::json!([512u64, cname]));
        expected.extend_from_slice(&payload);
    }
    let layout_json = serde_json::to_vec(&serde_json::json!({
        "version": 1,
        "files": { "": layout_parts }
    }))
    .unwrap();
    let man = manifest(&[], &[]);
    let primary_hdr = serde_json::json!({
        "__metadata__": {"format": "flare"},
        "flare.metadata": {
            "dtype": "U8",
            "shape": [man.len()],
            "data_offsets": [0, man.len()],
        },
        "flare.layout": {
            "dtype": "U8",
            "shape": [layout_json.len()],
            "data_offsets": [man.len(), man.len() + layout_json.len()],
        },
    });
    let ph_bytes = serde_json::to_vec(&primary_hdr).unwrap();
    let mut primary = Vec::new();
    primary.extend_from_slice(&(ph_bytes.len() as u64).to_le_bytes());
    primary.extend_from_slice(&ph_bytes);
    primary.extend_from_slice(&man);
    primary.extend_from_slice(&layout_json);
    let primary_path = dir.path().join("model.safetensors");
    std::fs::write(&primary_path, &primary).unwrap();

    let mut pkg = Package::open(&primary_path).unwrap();
    assert_eq!(pkg.payload_len().unwrap(), expected.len() as u64);

    // Empty read succeeds at any in-bounds offset.
    pkg.read_payload_into(expected.len() as u64, &mut [])
        .unwrap();
    // Out-of-bounds read refuses cleanly.
    assert!(pkg
        .read_payload_into(expected.len() as u64, &mut [0u8; 1])
        .is_err());

    // Scattered reads spanning all 48 companions (forcing LRU evictions),
    // zero gaps, and multi-part straddles.
    let mut buf = vec![0u8; 700];
    for step in 0..96usize {
        let off = (step * 271) % (expected.len() - 700);
        let len = 1 + ((step * 97) % 700);
        pkg.read_payload_into(off as u64, &mut buf[..len]).unwrap();
        assert_eq!(
            &buf[..len],
            &expected[off..off + len],
            "mismatch at step {step}"
        );
    }
    // Verify bounded FD cache never exceeded MAX_OPEN_COMPANIONS.
    assert!(pkg.companions.entries.len() <= MAX_OPEN_COMPANIONS);
}

    use super::*;
    use crate::pb::{put_bytes, put_msg, put_str, put_u64};
    use sha2::Digest;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn digest(bytes: &[u8]) -> [u8; 32] {
        sha2::Sha256::digest(bytes).into()
    }

    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("ember-assets-{}-{n}", std::process::id()));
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

    fn asset(name: &str, offset: u64, size: u64, sha: &[u8; 32]) -> Vec<u8> {
        let mut span = Vec::new();
        put_u64(&mut span, 1, offset);
        put_u64(&mut span, 2, size);
        let mut record = Vec::new();
        put_str(&mut record, 1, name);
        put_msg(&mut record, 2, &span);
        put_str(&mut record, 3, &hex::encode(sha));
        record
    }

    fn row(offset: u64, size: u64, sha: &[u8; 32]) -> Vec<u8> {
        let mut row = Vec::new();
        put_u64(&mut row, 1, offset);
        put_u64(&mut row, 2, size);
        put_u64(&mut row, 3, size);
        put_bytes(&mut row, 4, sha);
        row
    }

    fn manifest(assets: &[Vec<u8>], rows: &[Vec<u8>]) -> Vec<u8> {
        let mut sec1 = Vec::new();
        let mut info = Vec::new();
        put_u64(&mut info, 1, 1);
        for record in assets {
            put_msg(&mut info, 5, record);
        }
        put_msg(&mut sec1, 1, &info);

        let mut sec2 = Vec::new();
        for record in rows {
            put_msg(&mut sec2, 1, record);
        }

        let mut man = Vec::new();
        put_u64(&mut man, 1, 4);
        put_bytes(&mut man, 2, &[0x11; 32]);
        put_bytes(&mut man, 3, &[0x22; 32]);
        for (id, payload) in [(1u64, &sec1), (2, &sec2), (3, &vec![]), (4, &vec![])] {
            let mut rec = Vec::new();
            put_u64(&mut rec, 1, id);
            put_bytes(&mut rec, 2, payload);
            put_msg(&mut man, 4, &rec);
        }
        man
    }

    fn container(payload: &[u8], manifest: &[u8]) -> Vec<u8> {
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
        bytes.extend_from_slice(payload);
        bytes.extend_from_slice(manifest);
        bytes
    }

    fn open(payload: &[u8], manifest: &[u8]) -> (TempDir, Package) {
        let dir = TempDir::new();
        let path = dir.path().join("pkg.safetensors");
        std::fs::write(&path, container(payload, manifest)).unwrap();
        let package = Package::open(&path).unwrap();
        (dir, package)
    }

    #[test]
    fn a_directory_opens_its_model_safetensors_primary() {
        let dir = TempDir::new();
        let primary = dir.path().join("model.safetensors");
        let manifest = manifest(&[], &[]);
        std::fs::write(&primary, container(&[1, 2, 3, 4], &manifest)).unwrap();

        let package = Package::open(dir.path()).unwrap();

        assert_eq!(package.path, primary);
        assert_eq!(package.manifest_raw, manifest);
    }

    fn companion(path: &Path, data: &[u8]) {
        let header = serde_json::json!({
            "__metadata__": {"format": "flare-data"},
            "flare.payload": {
                "dtype": "U8",
                "shape": [data.len()],
                "data_offsets": [0, data.len()],
            },
        });
        let header = serde_json::to_vec(&header).unwrap();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&header);
        bytes.extend_from_slice(data);
        std::fs::write(path, bytes).unwrap();
    }

    fn archive(manifest: &[u8], declared: u64, companion_bytes: &[u8]) -> (TempDir, Package) {
        let dir = TempDir::new();
        let layout = serde_json::json!({
            "version": 1,
            "files": {"": [[declared, "part.safetensors"]]},
        });
        let layout = serde_json::to_vec(&layout).unwrap();
        let header = serde_json::json!({
            "__metadata__": {"format": "flare"},
            "flare.payload": {"dtype": "U8", "shape": [0], "data_offsets": [0, 0]},
            "flare.metadata": {
                "dtype": "U8",
                "shape": [manifest.len()],
                "data_offsets": [0, manifest.len()],
            },
            "flare.layout": {
                "dtype": "U8",
                "shape": [layout.len()],
                "data_offsets": [manifest.len(), manifest.len() + layout.len()],
            },
        });
        let header = serde_json::to_vec(&header).unwrap();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&header);
        bytes.extend_from_slice(manifest);
        bytes.extend_from_slice(&layout);
        let path = dir.path().join("pkg.safetensors");
        std::fs::write(&path, bytes).unwrap();
        companion(&dir.path().join("part.safetensors"), companion_bytes);
        let package = Package::open(&path).unwrap();
        (dir, package)
    }

    #[test]
    fn reads_a_valid_asset_and_verifies_its_digest() {
        let payload = b"0123456789";
        let sha = digest(b"23456");
        let (_dir, mut package) = open(
            payload,
            &manifest(&[asset("tokenizer", 2, 5, &sha)], &[row(2, 5, &sha)]),
        );
        assert_eq!(package.payload_len().unwrap(), 10);
        assert_eq!(package.assets().unwrap().len(), 1);
        assert_eq!(package.asset("tokenizer").unwrap().offset, 2);
        assert_eq!(package.read_asset("tokenizer").unwrap(), b"23456");
        assert_eq!(package.read_blob("tokenizer").unwrap(), b"23456");
        package.validate_assets().unwrap();
        package.verify_assets().unwrap();
    }

    #[test]
    fn reads_multiple_assets() {
        let payload = b"AAAABBBB";
        let (a, b) = (digest(b"AAAA"), digest(b"BBBB"));
        let (_dir, mut package) = open(
            payload,
            &manifest(
                &[
                    asset("tokenizer", 0, 4, &a),
                    asset("chat_template", 4, 4, &b),
                ],
                &[row(0, 4, &a), row(4, 4, &b)],
            ),
        );
        assert_eq!(package.assets().unwrap().len(), 2);
        assert_eq!(package.read_asset("tokenizer").unwrap(), b"AAAA");
        assert_eq!(package.read_asset("chat_template").unwrap(), b"BBBB");
    }

    #[test]
    fn out_of_bounds_asset_is_rejected() {
        let payload = b"0123456789";
        let sha = digest(b"23456");
        let (_dir, mut package) = open(
            payload,
            &manifest(&[asset("tokenizer", 8, 5, &sha)], &[row(8, 5, &sha)]),
        );
        let err = package.validate_assets().unwrap_err().to_string();
        assert!(err.contains("ends at 13 B"), "{err}");
        let err = package.read_asset("tokenizer").unwrap_err().to_string();
        assert!(err.contains("ends at 13 B"), "{err}");
    }

    #[test]
    fn overflowing_asset_span_is_rejected_at_manifest_join() {
        let sha = digest(b"x");
        let (_dir, mut package) = open(
            b"0123456789",
            &manifest(
                &[asset("tokenizer", u64::MAX, 2, &sha)],
                &[row(u64::MAX, 2, &sha)],
            ),
        );
        // Overflow is a manifest-record error, so both the metadata view and
        // the read path fail here, before the payload-length guard is reached.
        let err = package.assets().unwrap_err().to_string();
        assert!(err.contains("overflows u64"), "{err}");
        let err = package.read_asset("tokenizer").unwrap_err().to_string();
        assert!(err.contains("overflows u64"), "{err}");
    }

    #[test]
    fn bad_digest_is_rejected_instead_of_returning_bytes() {
        let payload = b"hello";
        let wrong = digest(b"other");
        let (_dir, mut package) = open(
            payload,
            &manifest(&[asset("tokenizer", 0, 5, &wrong)], &[row(0, 5, &wrong)]),
        );
        // The manifest is internally consistent; only the payload disagrees.
        package.validate_assets().unwrap();
        let err = package.read_asset("tokenizer").unwrap_err().to_string();
        assert!(err.contains("sha256 mismatch"), "{err}");
        assert!(err.contains(&hex::encode(digest(b"hello"))), "{err}");
        assert!(package.verify_assets().is_err());
    }

    #[test]
    fn package_without_assets_reads_no_bytes() {
        let (_dir, mut package) = open(b"weights", &manifest(&[], &[]));
        assert!(package.assets().unwrap().is_empty());
        package.validate_assets().unwrap();
        let err = package.read_asset("tokenizer").unwrap_err().to_string();
        assert!(err.contains("no asset tokenizer"), "{err}");
    }

    #[test]
    fn asset_in_an_archive_companion_is_read_logically() {
        let payload = b"the-logical-payload";
        let sha = digest(b"logical");
        let man = manifest(&[asset("tokenizer", 4, 7, &sha)], &[row(4, 7, &sha)]);
        let (_dir, mut package) = archive(&man, payload.len() as u64, payload);
        assert_eq!(package.payload_len().unwrap(), payload.len() as u64);
        assert_eq!(package.read_asset("tokenizer").unwrap(), b"logical");
    }

    #[test]
    fn short_archive_companion_is_rejected() {
        let sha = digest(b"logical");
        let man = manifest(&[asset("tokenizer", 4, 7, &sha)], &[row(4, 7, &sha)]);
        // The layout claims 20 bytes; the companion holds 11. The span itself
        // is inside the declared logical payload, so only the actual read can
        // discover the truncation.
        let (_dir, mut package) = archive(&man, 20, b"the-logical");
        let err = package.read_asset("tokenizer").unwrap_err().to_string();
        assert!(err.contains("holds 11 bytes"), "{err}");
    }

    #[test]
    fn archive_layout_refuses_companion_names_that_escape_the_package_directory() {
        for name in [
            "../outside.safetensors",
            "/etc/passwd",
            "sub/part.safetensors",
            "..\\part.safetensors",
            ".",
            "..",
        ] {
            let layout = serde_json::to_vec(&serde_json::json!({
                "version": 1,
                "files": {"": [[4u64, name]]},
            }))
            .unwrap();
            let err = Archive::parse(&layout).expect_err(name);
            let msg = err.to_string();
            assert!(
                msg.contains("escapes the package directory")
                    && msg.contains(&format!("{name:?}")),
                "{name:?}: {msg}"
            );
        }
        for name in ["part.safetensors", ""] {
            let layout = serde_json::to_vec(&serde_json::json!({
                "version": 1,
                "files": {"": [[4u64, name]]},
            }))
            .unwrap();
            Archive::parse(&layout).unwrap_or_else(|e| panic!("{name:?} must parse: {e}"));
        }
    }
