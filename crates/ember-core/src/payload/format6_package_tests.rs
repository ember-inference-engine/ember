//! The `format6_package_tests`, moved out of `payload.rs` unchanged.
    use super::*;
    use crate::format6::tests::{build, Opts};

    fn container_bytes(payload: &[u8], manifest: &[u8]) -> Vec<u8> {
        let header = serde_json::json!({
            "__metadata__": {"format": "flare"},
            "flare.payload": {
                "dtype": "U8", "shape": [payload.len()],
                "data_offsets": [0, payload.len()],
            },
            "flare.metadata": {
                "dtype": "U8", "shape": [manifest.len()],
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

    fn write_package(dir: &Path, payload: &[u8], envelope: &[u8]) -> PathBuf {
        let path = dir.join("pkg6.safetensors");
        std::fs::write(&path, container_bytes(payload, envelope)).unwrap();
        path
    }

    fn temp_dir() -> PathBuf {
        let dir = std::env::temp_dir().join(format!("ember-v6-{}-{}", std::process::id(), {
            use std::sync::atomic::{AtomicUsize, Ordering};
            static N: AtomicUsize = AtomicUsize::new(0);
            N.fetch_add(1, Ordering::Relaxed)
        }));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn a_format6_package_round_trips_through_the_facade() {
        let dir = temp_dir();
        let f = build(Opts::default());
        let path = write_package(&dir, &f.payload, &f.envelope);
        let mut pkg = Package::open(&path).unwrap();

        let meta = pkg.metadata().unwrap();
        assert!(meta.as_format6().is_some());
        assert_eq!(meta.version(), 6);
        assert_eq!(meta.hash_a(), [0x42u8; 32]);

        let key = f.signing.verifying_key().to_bytes();
        assert_eq!(pkg.verify_signatures(&key).unwrap(), 4);
        pkg.verify_payload().unwrap();

        // Assets read through the signed catalog; executables through the
        // chunk digests and the zstd decoder.
        assert_eq!(pkg.read_asset("tokenizer").unwrap(), f.asset);
        let exe_stored = {
            let meta = pkg.metadata().unwrap();
            let f6 = meta.as_format6().unwrap();
            f6.resources[&f.exe_offsets[0]].1.stored_bytes
        };
        // The documented caller pattern: parse from the owned copy so the
        // read below can take `&mut pkg`.
        let raw = pkg.manifest_raw.clone();
        let meta = Metadata::parse(&raw, pkg.payload_len().unwrap()).unwrap();
        assert_eq!(
            pkg.read_resource(&meta, f.exe_offsets[0], exe_stored)
                .unwrap(),
            f.graph_plain
        );

        // The directory view is the rank-0 bundle: the graph row resolves and
        // the facts carry the contract's model id.
        let dir_view = meta.directory().unwrap();
        assert_eq!(dir_view.graph("decode1").unwrap().file, "graph.bin");
        assert_eq!(
            meta.facts().unwrap().info.base.unwrap().id,
            "test/tiny-model"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_flipped_payload_byte_in_a_real_container_fails_closed() {
        let dir = temp_dir();
        let f = build(Opts::default());
        let mut payload = f.payload.clone();
        payload[f.exe_offsets[0] as usize + 5] ^= 0xff;
        let path = write_package(&dir, &payload, &f.envelope);
        let mut pkg = Package::open(&path).unwrap();
        let err = pkg.verify_payload().unwrap_err().to_string();
        assert!(err.contains("stored chunk 0 digest mismatch"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_truncated_container_names_the_metadata_tensor() {
        let dir = temp_dir();
        let f = build(Opts::default());
        let mut bytes = container_bytes(&f.payload, &f.envelope);
        bytes.truncate(bytes.len() - 16);
        let path = dir.join("pkg6-truncated.safetensors");
        std::fs::write(&path, &bytes).unwrap();
        let err = Package::open(&path)
            .err()
            .expect("truncated opens must fail")
            .to_string();
        assert!(err.contains("truncated package"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn metadata_dispatch_keeps_format4_on_its_own_path() {
        // The gb202 fixture is a real format-4 manifest: the facade must send
        // it down the unchanged v4 arm, where its own tests already parse it.
        let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
        let raw = std::fs::read(format!("{base}/gb202-manifest.bin")).unwrap();
        let meta = Metadata::parse(&raw, u64::MAX).unwrap();
        assert!(meta.as_manifest().is_some());
        assert!(meta.as_format6().is_none());
        assert_eq!(meta.version(), 4);
        // and the fixture's real id:
        let man = Manifest::parse(&raw).unwrap();
        assert_eq!(meta.hash_a(), man.hash_a);
        assert_eq!(meta.hash_b(), man.hash_b);
        assert_eq!(
            meta.directory().unwrap().graphs.len(),
            man.directory().unwrap().graphs.len()
        );
    }

    // The serving-path verification entry (B0.2, docs/81): `serve`/`infer`
    // call `verify_serving` before any plan, CUDA context or session exists.
    // The matrix here is the format-6 half; the CLI seam in ember-cli proves
    // the ordering with signed format-4 fixtures.

    #[test]
    fn a_valid_format6_package_verifies_for_serving() {
        let dir = temp_dir();
        let f = build(Opts::default());
        let path = write_package(&dir, &f.payload, &f.envelope);
        let mut pkg = Package::open(&path).unwrap();
        pkg.verify_serving(&f.signing.verifying_key().to_bytes())
            .unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn serving_verification_selects_rank_one_and_requires_every_rank() {
        let dir = temp_dir();
        let f = crate::format6::tests::build_two_rank();
        let path = write_package(&dir, &f.payload, &f.envelope);
        let key = f.signing.verifying_key().to_bytes();
        let mut pkg = Package::open(&path).unwrap();
        pkg.verify_serving_rank(&key, 0).unwrap();
        pkg.verify_serving_rank(&key, 1).unwrap();
        let err = pkg.verify_serving_rank(&key, 2).unwrap_err().to_string();
        assert!(err.contains("no signed rank group covers rank 2"), "{err}");
        assert_eq!(pkg.verify_serving_all_ranks(&key).unwrap(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn serving_verification_refuses_a_foreign_publisher() {
        let dir = temp_dir();
        let f = build(Opts::default());
        let path = write_package(&dir, &f.payload, &f.envelope);
        let mut pkg = Package::open(&path).unwrap();
        let stranger = ed25519_dalek::SigningKey::from_bytes(&[77u8; 32])
            .verifying_key()
            .to_bytes();
        let err = pkg.verify_serving(&stranger).unwrap_err().to_string();
        assert!(err.contains("does not sign this package"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn serving_verification_refuses_tampered_stored_data() {
        // The weights are stored data: flipping one byte inside them must
        // refuse serving, not surface later during upload.
        let dir = temp_dir();
        let f = build(Opts::default());
        let mut payload = f.payload.clone();
        payload[100] ^= 0xff;
        let path = write_package(&dir, &payload, &f.envelope);
        let mut pkg = Package::open(&path).unwrap();
        let err = pkg
            .verify_serving(&f.signing.verifying_key().to_bytes())
            .unwrap_err()
            .to_string();
        assert!(err.contains("stored-data digest mismatch"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }
