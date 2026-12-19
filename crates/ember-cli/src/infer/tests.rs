//! The `infer` tests, moved out of `infer.rs` unchanged.
use super::*;
#[cfg(test)]
mod followup_tests {
    use super::*;
    use ember_core::frame::{Frame, FrameWrite};

    /// The completion record wins over the legacy pending row, and a package that
    /// dropped that row still feeds the next step.
    #[test]
    fn a_decode_step_consumes_what_the_record_published() {
        assert_eq!(feedback_token(&[760, 6511], 999), 6511);
        // No record token: the row is all there is.
        assert_eq!(feedback_token(&[], 4271), 4271);
        // No record token and no row (a package that dropped it): nothing sampled.
        assert_eq!(feedback_token(&[], -1), -1);
    }

    fn frame_with(dest: &[i64], consumed: &[i64]) -> Frame {
        let mut writes = Vec::new();
        for (buffer, values) in [
            ("state_destination_slots", dest),
            ("state_expected_consumed", consumed),
        ] {
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            writes.push(FrameWrite {
                launch: 0,
                buffer: buffer.to_string(),
                offset: 0,
                alloc: None,
                len: bytes.len(),
                data: Some(bytes),
                addr: 0,
                synchronous: false,
                stream: None,
            });
        }
        Frame {
            writes,
            host: Vec::new(),
            launch_streams: vec![None],
            launches: 1,
            unresolved: Vec::new(),
        }
    }

    #[test]
    fn the_destination_advances_past_the_first_request_and_its_closing_snapshot() {
        let f = frame_with(&[2, 3, 4, -1], &[44]);
        let first = followup_plan(0, &f, None);
        assert_eq!((first.generation, first.dest, first.consumed), (2, 6, 44));
        let second = followup_plan(1, &f, None);
        assert_eq!((second.generation, second.dest), (3, 7));
    }

    #[test]
    fn the_resumed_prefix_defaults_to_what_the_first_request_cached() {
        let f = frame_with(&[2, -1], &[44, -1]);
        assert_eq!(followup_plan(0, &f, None).consumed, 44);
        assert_eq!(followup_plan(0, &f, Some(32)).consumed, 32);
        // A frame that staged no endpoint keeps the historical default.
        let bare = frame_with(&[2], &[]);
        assert_eq!(followup_plan(0, &bare, None).consumed, 44);
    }
}
// `EMBER_RANK` is process-global, while cargo runs the tests of one binary on
// parallel threads. Every test in this file that makes `infer` resolve a rank
// holds this lock, and the guard restores the prior value on drop (including
// during unwinding).
#[cfg(test)]
mod test_env {
    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    pub(super) struct RankEnv {
        prior: Option<std::ffi::OsString>,
        _lock: std::sync::MutexGuard<'static, ()>,
    }

    impl RankEnv {
        /// Hold `EMBER_RANK` at `value` (`None` removes it) until dropped.
        pub(super) fn hold(value: Option<&str>) -> Self {
            let lock = ENV_LOCK.lock().unwrap_or_else(|error| error.into_inner());
            let prior = std::env::var_os("EMBER_RANK");
            match value {
                Some(value) => std::env::set_var("EMBER_RANK", value),
                None => std::env::remove_var("EMBER_RANK"),
            }
            RankEnv { prior, _lock: lock }
        }
    }

    impl Drop for RankEnv {
        fn drop(&mut self) {
            match self.prior.take() {
                Some(value) => std::env::set_var("EMBER_RANK", value),
                None => std::env::remove_var("EMBER_RANK"),
            }
        }
    }
}

// CLI-seam tests for the multi-rank guard (docs/65 §2.3 R10): removing the
// `refuse_multi_rank` call from `infer` must fail these, while the green
// suites stay silent about it.
#[cfg(test)]
mod rank_guard_tests {
    use super::*;
    use ember_core::pb::{put_bytes, put_msg, put_u64};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct TempDir(std::path::PathBuf);

    impl TempDir {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("ember-infer-rank-guard-{}-{n}", std::process::id()));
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

    fn call_infer(pkg: &std::path::Path, publisher: &std::path::Path) -> Result<()> {
        infer(
            pkg,
            None, // frame_path
            publisher,
            "ns",
            0,
            true,
            None,
            false,
            None,
            false,
            None,
            &[],
            None,
            None,
            None,
            None,
            None, // spec_steps
            0,
            None,
            None,
            None,
            None,
            false,
            false,
            false,
            false,
            None,
            std::path::Path::new(""),
            &[],
            None,
            false,
            None,
            None,
            None,
            None,
            None,
            ember_core::KvHygiene::Off,
            None,
        )
    }

    #[test]
    fn a_multi_rank_package_is_refused_before_the_publisher_is_read() {
        // No selection anywhere: an `EMBER_RANK` from a sibling test must not
        // turn this refusal into a selected-rank one.
        let _env = test_env::RankEnv::hold(None);
        let dir = TempDir::new();
        let pkg = write_package(&dir, &[None, Some(1)]);
        // The package must be well-formed enough to reach the guard.
        let raw = Package::open(&pkg).unwrap();
        ember_core::Metadata::parse(&raw.manifest_raw, raw.payload_len().unwrap()).unwrap();
        let err = call_infer(&pkg, Path::new("publisher-that-must-not-be-read"))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("tensor-parallel package (2 ranks)") && err.contains("--rank"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn a_single_rank_package_gets_past_the_guard() {
        let _env = test_env::RankEnv::hold(None);
        let dir = TempDir::new();
        let f = crate::signed_fixture::build(crate::signed_fixture::Opts::default());
        let pkg = dir.path().join("pkg.safetensors");
        std::fs::write(&pkg, f.container()).unwrap();
        let publisher = dir.path().join("publisher.json");
        std::fs::write(&publisher, f.publisher_profile()).unwrap();
        let err = call_infer(&pkg, &publisher).unwrap_err().to_string();
        assert!(
            !err.contains("tensor-parallel"),
            "single-rank package must not trip the TP guard: {err}"
        );
        // The guard has passed; with neither --frame nor --synth the very
        // next step fails, which proves infer got past open/parse/plan.
        assert!(
            err.contains("--frame or --synth is required"),
            "expected the post-guard missing-input error: {err}"
        );
    }
}

// The same seam from the `infer` command itself (B0.2, docs/81): a
// verification failure must leave no session and serve no request. `--contract`
// with no prompt skips capture staging entirely, so the run reaches the loader
// and nothing else.
#[cfg(test)]
mod verify_guard_tests {
    use super::*;
    use crate::signed_fixture::{self, Opts, SECTION_BODIES};

    struct TempDir(std::path::PathBuf);

    impl TempDir {
        fn new() -> Self {
            static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("ember-infer-verify-{}-{n}", std::process::id()));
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

    fn call_infer_verified(
        pkg: &std::path::Path,
        publisher: &std::path::Path,
        rank: Option<usize>,
    ) -> Result<()> {
        infer(
            pkg,
            None,      // frame_path
            publisher, // the real profile
            "ns",
            0,
            true, // skip_upload
            None,
            false,
            None,
            false,
            None,
            &[],
            None,
            None,
            None, // prompt
            None,
            None,
            0,
            None,
            None,
            None,
            None,
            false,
            false,
            true, // contract: no capture needed
            false,
            None,
            std::path::Path::new(""),
            &[],
            None,
            false,
            None,
            None,
            None,
            None,
            None,
            ember_core::KvHygiene::Off,
            rank,
        )
    }

    #[test]
    fn a_selected_rank_is_verified_then_refused_before_the_frame() {
        // A valid two-rank package with an explicit rank must pass selection
        // and per-rank verification, then refuse execution by name. If this
        // fails, infer either planned rank 1 before verifying it or silently
        // took rank 0.
        let _env = super::test_env::RankEnv::hold(None);
        let dir = TempDir::new();
        let f = signed_fixture::build(Opts {
            ranks: vec![None, Some(1)],
            ..Opts::default()
        });
        let pkg = dir.path().join("pkg.safetensors");
        std::fs::write(&pkg, f.container()).unwrap();
        let publisher = dir.path().join("publisher.json");
        std::fs::write(&publisher, f.publisher_profile()).unwrap();
        let err = call_infer_verified(&pkg, &publisher, Some(1))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("rank 1 of 2") && err.contains("cannot execute a tensor-parallel rank"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn a_four_rank_package_reaches_the_degree_generic_refusal() {
        // The no-boot infer refusal must stay degree-generic: a 4-rank package
        // is refused as an unexecutable tensor-parallel rank (Unavailable),
        // never as a degree-support refusal, and the refusal fires before the
        // publisher is read or any device work happens.
        let _env = super::test_env::RankEnv::hold(None);
        let dir = TempDir::new();
        let f = signed_fixture::build(Opts {
            ranks: vec![None, Some(1), Some(2), Some(3)],
            ..Opts::default()
        });
        let pkg = dir.path().join("pkg.safetensors");
        std::fs::write(&pkg, f.container()).unwrap();
        let err = call_infer_verified(&pkg, Path::new("publisher-that-must-not-be-read"), Some(0))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("rank 0 of 4") && err.contains("cannot execute a tensor-parallel rank"),
            "unexpected error: {err}"
        );
        assert!(
            !err.contains("supports"),
            "a degree-4 package must not be refused by degree support: {err}"
        );
        assert!(
            !err.to_lowercase().contains("publisher")
                && !err.contains("without the `cuda` feature"),
            "the refusal must fire before publisher or device work: {err}"
        );
    }

    #[test]
    fn infer_honours_ember_rank_fallback() {
        // Review item on david/ember#175: the dispatcher passes the raw flag to
        // `infer`, so `infer` itself must read `EMBER_RANK`. Without that, a
        // two-rank package is refused as unselected even though the environment
        // selected rank 1.
        let _env = super::test_env::RankEnv::hold(Some("1"));
        let dir = TempDir::new();
        let f = signed_fixture::build(Opts {
            ranks: vec![None, Some(1)],
            ..Opts::default()
        });
        let pkg = dir.path().join("pkg.safetensors");
        std::fs::write(&pkg, f.container()).unwrap();
        let publisher = dir.path().join("publisher.json");
        std::fs::write(&publisher, f.publisher_profile()).unwrap();
        let err = call_infer_verified(&pkg, &publisher, None)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("rank 1 of 2") && err.contains("cannot execute a tensor-parallel rank"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn a_tampered_package_serves_no_request_from_infer() {
        let _env = super::test_env::RankEnv::hold(None);
        let dir = TempDir::new();
        let f = signed_fixture::build(Opts::default());
        let mut manifest = f.manifest.clone();
        signed_fixture::flip_byte_inside(&mut manifest, SECTION_BODIES[0]);
        let pkg = dir.path().join("pkg.safetensors");
        std::fs::write(&pkg, signed_fixture::container(&f.payload, &manifest)).unwrap();
        let publisher = dir.path().join("publisher.json");
        std::fs::write(&publisher, f.publisher_profile()).unwrap();

        let err = call_infer_verified(&pkg, &publisher, None)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("group 1 signature invalid"),
            "unexpected error: {err}"
        );
        #[cfg(not(feature = "cuda"))]
        assert!(
            !err.contains("without the `cuda` feature"),
            "the refusal must fire before the GPU stage: {err}"
        );
    }

    #[test]
    fn a_valid_signed_package_gets_past_verification_in_infer() {
        let _env = super::test_env::RankEnv::hold(None);
        let dir = TempDir::new();
        let f = signed_fixture::build(Opts::default());
        let pkg = dir.path().join("pkg.safetensors");
        std::fs::write(&pkg, f.container()).unwrap();
        let publisher = dir.path().join("publisher.json");
        std::fs::write(&publisher, f.publisher_profile()).unwrap();

        // The cuda build panics inside cudarc on a driver-less cell when the
        // loader reaches `Cuda::new`; either way the run must have passed
        // verification first.
        let out =
            match signed_fixture::catch_gpu_panic(|| call_infer_verified(&pkg, &publisher, None)) {
                Ok(Ok(())) => "infer completed".to_string(),
                Ok(Err(e)) => e.to_string(),
                Err(panic) => panic,
            };
        assert!(
            !out.contains("signature") && !out.contains("carries no"),
            "a valid signed package must not fail verification: {out}"
        );
    }
}
