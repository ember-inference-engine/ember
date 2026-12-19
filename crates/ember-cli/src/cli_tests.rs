use super::*;

#[test]
fn the_namespace_comes_from_the_publisher_profile() {
    let dir = std::env::temp_dir().join(format!("ember-ns-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let profile = dir.join("publishers.json");
    std::fs::write(
        &profile,
        r#"[{"name":"flarepack","namespace":"local-development","public_key":[1]}]"#,
    )
    .unwrap();
    // No flag: the profile decides, which is the whole point - the wrong
    // namespace fails as `InvalidTag`, not as an argument error.
    assert_eq!(namespace_for(&profile, None), "local-development");
    // An explicit flag still wins, including the reference default.
    assert_eq!(
        namespace_for(&profile, Some("local-inference-lab")),
        "local-inference-lab"
    );
    // A profile that predates the field falls back to the reference's own.
    let bare = dir.join("bare.json");
    std::fs::write(&bare, r#"[{"name":"x","public_key":[1]}]"#).unwrap();
    assert_eq!(namespace_for(&bare, None), "local-inference-lab");
    // A missing profile must not panic; it falls back.
    assert_eq!(
        namespace_for(&dir.join("nope.json"), None),
        "local-inference-lab"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn verify_enforces_payload2_content_id() {
    let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
    let positive = std::path::Path::new(base).join("abi5-payload2-content-id.safetensors");
    let control = std::path::Path::new(base).join("abi5-payload2-control.safetensors");
    let publisher = std::path::Path::new(base).join("publisher-abi5-fixture.json");

    verify(&positive, &publisher, "abi5-fixture", true, false, None).unwrap();
    let error = verify(&control, &publisher, "abi5-fixture", true, false, None)
        .unwrap_err()
        .to_string();
    assert!(error.contains("no content_id"), "{error}");
    // The unextended control stays valid when the requirement is off.
    verify(&control, &publisher, "abi5-fixture", false, false, None).unwrap();

    // Review 2139 residual: a two-rank envelope with no declaration must
    // also be refused by the authenticated path, not just by
    // `--require-content-id`. The rank guard runs after signature/
    // commitment verification and before any image is materialized.
    let two_rank = std::path::Path::new(base).join("abi5-payload2-two-rank-unextended.safetensors");
    let error = verify(&two_rank, &publisher, "abi5-fixture", false, false, None)
        .expect_err("verify must refuse a two-rank envelope")
        .to_string();
    assert!(
        error.contains("tensor-parallel package (2 ranks)"),
        "{error}"
    );

    // A genuine coherent ABI5 two-rank package authenticates both ranks.
    let genuine = std::path::Path::new(base).join("abi5-ple-spec-tp2.safetensors");
    verify(&genuine, &publisher, "abi5-fixture", false, false, None).unwrap();
    let error = verify(&genuine, &publisher, "abi5-fixture", true, false, None)
        .expect_err("the genuine fixture declares no content id")
        .to_string();
    assert!(error.contains("no content_id"), "{error}");
    let v2 = std::path::Path::new(base).join("abi5-ple-spec-tp2-content-id-v2.safetensors");
    verify(&v2, &publisher, "abi5-fixture", true, false, None).unwrap();
}

/// A never-committed, per-test production seed: the key material is derived
/// on the fly so no production private key can leak into the diff or
/// history. `tag` only disambiguates call sites within one process.
fn ephemeral_seed(tag: u64) -> [u8; 32] {
    use std::time::{SystemTime, UNIX_EPOCH};
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| u64::from(d.subsec_nanos()))
        .unwrap_or(0);
    let mut seed = [0u8; 32];
    seed[..8].copy_from_slice(&tag.to_le_bytes());
    seed[8..16].copy_from_slice(&nanos.to_le_bytes());
    seed[16..24].copy_from_slice(&(std::process::id() as u64).to_le_bytes());
    for (i, b) in seed.iter_mut().enumerate() {
        *b ^= (i as u8)
            .wrapping_mul(31)
            .wrapping_add((tag >> (i % 8)) as u8);
    }
    seed
}

/// Write a signed format-4 fixture and a publisher profile for `seed`.
/// Development fixtures use the reserved `local-development` namespace.
fn write_signed_fixture(
    dir: &std::path::Path,
    seed: &[u8; 32],
    development: bool,
) -> (std::path::PathBuf, std::path::PathBuf, [u8; 32]) {
    let fixture = signed_fixture::build_with_seed(seed, signed_fixture::Opts::default());
    let key = fixture.public_key();
    let package = dir.join("package.safetensors");
    std::fs::write(&package, fixture.container()).unwrap();
    let profile = dir.join("publisher.json");
    let (name, namespace) = if development {
        ("dev-signer", "local-development")
    } else {
        ("prod-signer", "ember-production")
    };
    std::fs::write(
        &profile,
        signed_fixture::publisher_profile_with(&key, name, namespace, development),
    )
    .unwrap();
    (package, profile, key)
}

#[test]
fn production_trust_accepts_a_pinned_production_signer() {
    let dir = std::env::temp_dir().join(format!("ember-prod-accept-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let seed = ephemeral_seed(1);
    let (package, profile, key) = write_signed_fixture(&dir, &seed, false);
    let root = dir.join("root.json");
    std::fs::write(
        &root,
        signed_fixture::trust_root(&[("prod-signer", "ember-production", &key, false, false)]),
    )
    .unwrap();
    verify(
        &package,
        &profile,
        "ember-production",
        false,
        false,
        Some(&root),
    )
    .unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn production_trust_refuses_a_development_signer() {
    let dir = std::env::temp_dir().join(format!("ember-prod-dev-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let seed = ephemeral_seed(2);
    let (package, profile, key) = write_signed_fixture(&dir, &seed, true);
    let root = dir.join("root.json");
    std::fs::write(
        &root,
        signed_fixture::trust_root(&[("dev-signer", "local-development", &key, true, false)]),
    )
    .unwrap();
    let error = verify(
        &package,
        &profile,
        "local-development",
        false,
        false,
        Some(&root),
    )
    .expect_err("development signer must be refused in production mode")
    .to_string();
    assert!(error.contains("development signer"), "{error}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn production_trust_refuses_the_reserved_test_namespace() {
    let dir = std::env::temp_dir().join(format!("ember-prod-ns-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let seed = ephemeral_seed(3);
    let (package, profile, key) = write_signed_fixture(&dir, &seed, true);
    let root = dir.join("root.json");
    // The entry forgot `development: true` but still names the reserved
    // test namespace, so production mode must refuse it.
    std::fs::write(
        &root,
        signed_fixture::trust_root(&[("dev-signer", "local-development", &key, false, false)]),
    )
    .unwrap();
    let error = verify(
        &package,
        &profile,
        "local-development",
        false,
        false,
        Some(&root),
    )
    .expect_err("local-development signer must be refused in production mode")
    .to_string();
    assert!(error.contains("local-development"), "{error}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn production_trust_refuses_an_unknown_fingerprint() {
    let dir = std::env::temp_dir().join(format!("ember-prod-unknown-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let seed = ephemeral_seed(4);
    let (package, profile, _key) = write_signed_fixture(&dir, &seed, false);
    let stranger = [9u8; 32];
    let root = dir.join("root.json");
    std::fs::write(
        &root,
        signed_fixture::trust_root(&[(
            "someone-else",
            "ember-production",
            &stranger,
            false,
            false,
        )]),
    )
    .unwrap();
    let error = verify(
        &package,
        &profile,
        "ember-production",
        false,
        false,
        Some(&root),
    )
    .expect_err("unknown fingerprint must be refused in production mode")
    .to_string();
    assert!(error.contains("not listed"), "{error}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn production_trust_refuses_an_old_key_after_rotation() {
    let dir = std::env::temp_dir().join(format!("ember-prod-rot-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let old_seed = ephemeral_seed(5);
    let new_seed = ephemeral_seed(6);
    let (package, profile, _old_key) = write_signed_fixture(&dir, &old_seed, false);
    let new_key =
        signed_fixture::build_with_seed(&new_seed, signed_fixture::Opts::default()).public_key();
    let root = dir.join("root.json");
    // Rotation: the root lists only the new key, so the old key is unknown.
    std::fs::write(
        &root,
        signed_fixture::trust_root(&[(
            "new-prod-signer",
            "ember-production",
            &new_key,
            false,
            false,
        )]),
    )
    .unwrap();
    let error = verify(
        &package,
        &profile,
        "ember-production",
        false,
        false,
        Some(&root),
    )
    .expect_err("rotated-out key must be refused once the root lists only the new key")
    .to_string();
    assert!(error.contains("not listed"), "{error}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn production_trust_refuses_a_revoked_publisher() {
    let dir = std::env::temp_dir().join(format!("ember-prod-revoked-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let seed = ephemeral_seed(7);
    let (package, profile, key) = write_signed_fixture(&dir, &seed, false);
    let root = dir.join("root.json");
    std::fs::write(
        &root,
        signed_fixture::trust_root(&[("revoked-prod", "ember-production", &key, false, true)]),
    )
    .unwrap();
    let error = verify(
        &package,
        &profile,
        "ember-production",
        false,
        false,
        Some(&root),
    )
    .expect_err("revoked publisher must be refused in production mode")
    .to_string();
    assert!(error.contains("revoked"), "{error}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn production_trust_refuses_a_mismatched_publisher_key() {
    let dir = std::env::temp_dir().join(format!("ember-prod-mismatch-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let seed = ephemeral_seed(8);
    let (package, _profile, key) = write_signed_fixture(&dir, &seed, false);
    // A profile that names a different key than the package's signer.
    let wrong_key = ephemeral_seed(9);
    let profile = dir.join("wrong-publisher.json");
    std::fs::write(
        &profile,
        signed_fixture::publisher_profile_with(
            &wrong_key,
            "prod-signer",
            "ember-production",
            false,
        ),
    )
    .unwrap();
    let root = dir.join("root.json");
    std::fs::write(
        &root,
        signed_fixture::trust_root(&[("prod-signer", "ember-production", &key, false, false)]),
    )
    .unwrap();
    let error = verify(
        &package,
        &profile,
        "ember-production",
        false,
        false,
        Some(&root),
    )
    .expect_err("a publisher key that does not match the package signer must be refused")
    .to_string();
    assert!(error.contains("declares signer"), "{error}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn production_trust_refuses_tampered_signed_bytes() {
    let dir = std::env::temp_dir().join(format!("ember-prod-tamper-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let seed = ephemeral_seed(10);
    let mut fixture = signed_fixture::build_with_seed(&seed, signed_fixture::Opts::default());
    let key = fixture.public_key();
    signed_fixture::flip_byte_inside(&mut fixture.manifest, signed_fixture::SECTION_BODIES[0]);
    let package = dir.join("package.safetensors");
    std::fs::write(
        &package,
        signed_fixture::container(&fixture.payload, &fixture.manifest),
    )
    .unwrap();
    let profile = dir.join("publisher.json");
    std::fs::write(
        &profile,
        signed_fixture::publisher_profile_with(&key, "prod-signer", "ember-production", false),
    )
    .unwrap();
    let root = dir.join("root.json");
    std::fs::write(
        &root,
        signed_fixture::trust_root(&[("prod-signer", "ember-production", &key, false, false)]),
    )
    .unwrap();
    let error = verify(
        &package,
        &profile,
        "ember-production",
        false,
        false,
        Some(&root),
    )
    .expect_err("tampered signed bytes must still be refused in production mode")
    .to_string();
    assert!(error.contains("signature verification failed"), "{error}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn tokens_authenticates_a_payload2_package_before_reading_assets() {
    // The reviewed head opened the package and called `read_blob`
    // immediately, so every payload-2 tokenizer command (including
    // `--info`, `--dump` and chat rendering) died on the unauthenticated
    // read guard. The command now takes `--publisher` and authenticates
    // before the first asset read, exactly like `infer`/`load`.
    let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
    let package = std::path::Path::new(base).join("abi5-payload2-control.safetensors");
    let publisher = std::path::Path::new(base).join("publisher-abi5-fixture.json");

    let mut pkg =
        open_authenticated_for_assets(&package, Some(&publisher), false, None, false).unwrap();
    assert!(pkg.payload2_shared().unwrap().is_authenticated());
    assert_eq!(
        pkg.read_blob("tokenizer").unwrap(),
        b"{\"tokenizer\":\"abi5-fixture\"}"
    );

    // Without the profile the same command fails closed and says how to
    // authenticate; it never falls back to an unverified read.
    let error = match open_authenticated_for_assets(&package, None, false, None, false) {
        Ok(_) => panic!("an unauthenticated payload-2 read must be refused"),
        Err(error) => error.to_string(),
    };
    assert!(error.contains("--publisher"), "{error}");
    assert!(error.contains("must be authenticated"), "{error}");
}

fn write(launch: usize, buffer: &str, len: usize, value: i64) -> ember_core::FrameWrite {
    let mut data = vec![0u8; len];
    if len >= 8 {
        data[..8].copy_from_slice(&value.to_le_bytes());
    }
    ember_core::FrameWrite {
        launch,
        buffer: buffer.to_string(),
        alloc: None,
        offset: 0,
        data: Some(data),
        len,
        addr: 0,
        synchronous: true,
        stream: None,
    }
}

/// A frame stages one snapshot per prefill chunk; the cached slot for a token
/// count is the destination of the snapshot that established it.
#[test]
fn cached_slot_finds_the_snapshot_for_a_token_count() {
    let frame = ember_core::Frame {
        writes: vec![
            write(0, "state_request_slots", 128, 0),
            write(2, "state_destination_slots", 128, 2),
            write(2, "state_expected_consumed", 128, 44),
            write(4, "state_destination_slots", 128, 3),
            write(4, "state_expected_consumed", 128, 53),
        ],
        host: Vec::new(),
        launch_streams: Vec::new(),
        launches: 5,
        unresolved: Vec::new(),
    };
    assert_eq!(cached_slot(&frame, 44), Some(2));
    assert_eq!(cached_slot(&frame, 53), Some(3));
    assert_eq!(cached_slot(&frame, 7), None, "no snapshot at 7 tokens");
}

/// The speculative widths come from the graph names the package declares.
#[test]
fn speculative_width_reads_the_graph_name() {
    assert_eq!(speculative_width("speculative1x3"), Some(3));
    assert_eq!(speculative_width("speculative1x1"), Some(1));
    assert_eq!(speculative_width("decode1"), None);
    assert_eq!(speculative_width("speculative1x"), None);
    // A zero width is not a width ABI 5/6 can run; the parser refuses it
    // rather than defaulting a replay's PLE rows to zero.
    assert_eq!(speculative_width("speculative1x0"), None);
    // The packed spelling names the same width.
    assert_eq!(
        speculative_width("packed-speculative16x8-drafts7-tokens61"),
        Some(8)
    );
    // Malformed packed names refuse by name: no width is invented. D = W
    // is a legal confidence program; D = 9 is past the width.
    assert_eq!(
        speculative_width("packed-speculative16x8-drafts9-tokens61"),
        None
    );
    assert_eq!(
        speculative_width("packed-speculative16x8-drafts7-tokens200"),
        None
    );
}

/// The dogfood collectors are off unless the operator names a path, and the
/// flags take the path verbatim (no implicit directory is invented).
#[test]
fn dogfood_collectors_are_off_by_default_and_take_their_paths() {
    let cli = parse_cli_from(["ember", "serve", "package.safetensors"]).expect("serve parses");
    let Cmd::Serve {
        request_log,
        capture_dir,
        capture_max_mib,
        ..
    } = cli.cmd
    else {
        panic!("the serve subcommand must parse");
    };
    assert!(request_log.is_none(), "the request log is off by default");
    assert!(capture_dir.is_none(), "request capture is off by default");
    assert_eq!(
        capture_max_mib,
        crate::dogfood::CAPTURE_DEFAULT_MIB,
        "capture cap defaults to 8 GiB"
    );

    let cli = parse_cli_from([
        "ember",
        "serve",
        "package.safetensors",
        "--request-log",
        "/var/lib/ember/requests/requests.jsonl",
        "--capture-dir",
        "/var/lib/ember/capture",
        "--capture-max-mib",
        "0",
    ])
    .expect("both collectors parse");
    let Cmd::Serve {
        request_log,
        capture_dir,
        capture_max_mib,
        ..
    } = cli.cmd
    else {
        panic!("the serve subcommand must parse");
    };
    assert_eq!(
        request_log.as_deref(),
        Some(std::path::Path::new(
            "/var/lib/ember/requests/requests.jsonl"
        ))
    );
    assert_eq!(
        capture_dir.as_deref(),
        Some(std::path::Path::new("/var/lib/ember/capture"))
    );
    assert_eq!(capture_max_mib, 0, "0 selects unlimited capture");
}

/// `--cors-origin` is repeatable and off by default; a trailing slash is
/// absorbed (an `Origin` never has one) and a path or missing scheme is
/// refused at parse time rather than granting nothing at runtime.
#[test]
fn cors_origins_are_repeatable_and_parse_strictly() {
    let cli = parse_cli_from(["ember", "serve", "package.safetensors"]).expect("serve parses");
    let Cmd::Serve { cors_origin, .. } = cli.cmd else {
        panic!("the serve subcommand must parse");
    };
    assert!(cors_origin.is_empty(), "browser access is off by default");

    let cli = parse_cli_from([
        "ember",
        "serve",
        "package.safetensors",
        "--cors-origin",
        "http://127.0.0.1:8080/",
        "--cors-origin",
        "https://chat.example",
    ])
    .expect("two origins parse");
    let Cmd::Serve { cors_origin, .. } = cli.cmd else {
        panic!("the serve subcommand must parse");
    };
    assert_eq!(
        cors_origin,
        vec![
            "http://127.0.0.1:8080".to_string(),
            "https://chat.example".to_string()
        ]
    );

    for bad in ["127.0.0.1:8080", "http://host/path", "https://host name"] {
        assert!(
            parse_cli_from([
                "ember",
                "serve",
                "package.safetensors",
                "--cors-origin",
                bad
            ])
            .is_err(),
            "{bad} must not parse"
        );
    }
}

/// The warm restart is opt-in: no directory or bound by default, and an
/// explicit directory/bound reaches the serve config unchanged.
#[test]
fn warm_restart_flags_are_opt_in() {
    let cli = parse_cli_from(["ember", "serve", "package.safetensors"])
        .expect("the default serve command parses");
    let Cmd::Serve {
        warm_restart_dir,
        warm_restart_bytes,
        ..
    } = cli.cmd
    else {
        panic!("the serve subcommand must parse");
    };
    assert!(warm_restart_dir.is_none(), "the store is off by default");
    assert_eq!(warm_restart_bytes, crate::warm_restart::DEFAULT_LIMIT_BYTES);

    let cli = parse_cli_from([
        "ember",
        "serve",
        "package.safetensors",
        "--warm-restart-dir",
        "/tmp/ember-warm",
        "--warm-restart-bytes",
        "1234",
    ])
    .expect("the warm-restart flags parse");
    let Cmd::Serve {
        warm_restart_dir,
        warm_restart_bytes,
        ..
    } = cli.cmd
    else {
        panic!("the serve subcommand must parse");
    };
    assert_eq!(warm_restart_dir, Some(PathBuf::from("/tmp/ember-warm")));
    assert_eq!(warm_restart_bytes, 1234);
}

/// The measured-harmful `--decode-state-base shift` arm (PR #286) is gone:
/// the parser has no such argument, while the default package boot still
/// parses.
#[test]
fn the_shifted_state_base_flag_is_gone() {
    parse_cli_from(["ember", "serve", "package.safetensors"])
        .expect("the default package boot parses");
    let error = parse_cli_from([
        "ember",
        "serve",
        "package.safetensors",
        "--decode-state-base",
        "shift",
    ])
    .err()
    .expect("the removed shift arm must not parse");
    assert_eq!(
        error.kind(),
        clap::error::ErrorKind::UnknownArgument,
        "the removed flag is an unknown argument, not a value error: {error}"
    );
}

/// The fleet line is the serving path: its controls are not command-line
/// switches, and naming one is an unknown argument rather than an ignored
/// setting. The bare package boot parses without them.
#[test]
fn the_retired_fleet_flags_do_not_parse() {
    parse_cli_from(["ember", "serve", "package.safetensors"])
        .expect("the plain package boot parses");
    for flag in [
        "--exact-resume",
        "--exact-continue",
        "--reply-continue",
        "--no-reply-continue",
        "--snapshot-overflow",
        "--no-snapshot-overflow",
        "--session-cache",
        "--mtp",
        "--no-mtp",
        "--mtp-draft-tokens",
        "--mtp-adaptive-verification",
        "--no-mtp-adaptive-verification",
        "--mtp-max-verification-token-budget",
        "--mtp-adaptive-verification-alpha",
        "--copy-drafts",
        "--checkpoint-dir",
    ] {
        let error = parse_cli_from(["ember", "serve", "package.safetensors", flag])
            .err()
            .unwrap_or_else(|| panic!("{flag} must not parse"));
        assert_eq!(
            error.kind(),
            clap::error::ErrorKind::UnknownArgument,
            "{flag} is retired, not a value error: {error}"
        );
    }
}

#[test]
fn self_test_under_tokens_is_explicit() {
    use crate::serve::self_test::BootMode::{Off, Run, SkippedTokens};

    for (flags, expected) in [
        ("", Run),
        ("--self-test on", Run),
        ("--self-test off", Off),
        ("--token-hashes hashes", SkippedTokens),
        ("--token-hashes hashes --self-test off", Off),
    ] {
        let args = ["ember", "serve", "absent-package"]
            .into_iter()
            .chain(flags.split_whitespace());
        let Cmd::Serve { self_test_mode, .. } = parse_cli_from(args).unwrap().cmd else {
            panic!("expected serve")
        };
        assert_eq!(self_test_mode, expected, "{flags}");
    }

    for flags in [
        "--self-test on --token-hashes absent-file",
        "--token-hashes absent-file --self-test=on",
    ] {
        let args = ["ember", "serve", "absent-package"]
            .into_iter()
            .chain(flags.split_whitespace());
        let error = parse_cli_from(args).err().expect("expected a refusal");
        assert_eq!(error.kind(), clap::error::ErrorKind::ArgumentConflict);
        assert_eq!(error.exit_code(), 2);
        let message = error.to_string();
        assert!(message.contains("--self-test") && message.contains("--token-hashes"));
    }
}

#[test]
fn the_test_request_switch_defaults_off_and_parses_on() {
    let cli = parse_cli_from(["ember", "serve", "package.safetensors"])
        .expect("the default serve command parses");
    let Cmd::Serve {
        allow_test_requests,
        ..
    } = cli.cmd
    else {
        panic!("the serve subcommand must parse");
    };
    assert!(
        !allow_test_requests,
        "the request-level ember_test object is refused unless the boot opts in"
    );

    let cli = parse_cli_from([
        "ember",
        "serve",
        "package.safetensors",
        "--allow-test-requests",
    ])
    .expect("the test-request switch parses");
    let Cmd::Serve {
        allow_test_requests,
        ..
    } = cli.cmd
    else {
        panic!("the serve subcommand must parse");
    };
    assert!(allow_test_requests);
}

#[test]
fn the_connection_limit_defaults_from_queue_and_batch() {
    let cli = parse_cli_from(["ember", "serve", "package.safetensors"])
        .expect("the default serve command parses");
    let Cmd::Serve {
        max_connections, ..
    } = cli.cmd
    else {
        panic!("the serve subcommand must parse");
    };
    assert_eq!(
        max_connections, None,
        "an omitted --max-connections is derived at boot, not fixed in the parser"
    );

    let cli = parse_cli_from([
        "ember",
        "serve",
        "package.safetensors",
        "--max-connections",
        "128",
    ])
    .expect("an explicit connection limit parses");
    let Cmd::Serve {
        max_connections, ..
    } = cli.cmd
    else {
        panic!("the serve subcommand must parse");
    };
    assert_eq!(max_connections, Some(128));

    assert!(parse_cli_from([
        "ember",
        "serve",
        "package.safetensors",
        "--max-connections",
        "many",
    ])
    .is_err());
}

#[test]
fn kernel_overlay_is_opt_in() {
    for (extra, expected) in [
        (vec![], None),
        (vec!["--overlay", "experiment"], Some("experiment")),
    ] {
        let cli = parse_cli_from(["ember", "serve", "base"].into_iter().chain(extra)).unwrap();
        let Cmd::Serve { overlay, .. } = cli.cmd else {
            unreachable!()
        };
        assert_eq!(overlay.as_deref(), expected.map(std::path::Path::new));
    }
}

/// `--engram` is a real flag with a default: `full` (the official model)
/// unless the operator names the non-conformant `skip` image. The help
/// lists both values, so the switch is discoverable without a doc hunt.
#[test]
fn serve_engram_defaults_full_and_parses_skip() {
    let cli = parse_cli_from(["ember", "serve", "package.safetensors"]).expect("serve parses");
    let Cmd::Serve { engram, .. } = cli.cmd else {
        panic!("the serve subcommand must parse");
    };
    assert_eq!(
        engram,
        crate::engram_delivery::EngramMode::Full,
        "the default arm computes the official model"
    );
    let cli = parse_cli_from(["ember", "serve", "package.safetensors", "--engram", "skip"])
        .expect("skip is an explicit arm");
    let Cmd::Serve { engram, .. } = cli.cmd else {
        panic!("the serve subcommand must parse");
    };
    assert_eq!(engram, crate::engram_delivery::EngramMode::Skip);
    assert!(parse_cli_from(["ember", "serve", "package.safetensors", "--engram", "off",]).is_err());
    let mut root = cli_command();
    let help = root
        .find_subcommand_mut("serve")
        .expect("serve subcommand")
        .render_help()
        .to_string();
    assert!(help.contains("--engram <full|skip>"), "{help}");
    assert!(help.contains("full"), "{help}");
    assert!(help.contains("skip"), "{help}");
}

#[test]
fn serve_decode_wave_parses_the_supported_policies() {
    let cli = parse_cli_from(["ember", "serve", "package.safetensors"]).expect("serve parses");
    let Cmd::Serve { decode_wave, .. } = cli.cmd else {
        panic!("the serve subcommand must parse");
    };
    assert_eq!(
        decode_wave,
        serve::DecodeWave::Cover,
        "the default wave is the cheapest cover"
    );

    let cli = parse_cli_from([
        "ember",
        "serve",
        "package.safetensors",
        "--decode-wave",
        "serial",
    ])
    .expect("a serial wave parses");
    let Cmd::Serve { decode_wave, .. } = cli.cmd else {
        panic!("the serve subcommand must parse");
    };
    assert_eq!(decode_wave, serve::DecodeWave::Serial);

    let cli = parse_cli_from([
        "ember",
        "serve",
        "package.safetensors",
        "--decode-wave",
        "cover",
    ])
    .expect("a cover wave parses");
    let Cmd::Serve { decode_wave, .. } = cli.cmd else {
        panic!("the serve subcommand must parse");
    };
    assert_eq!(decode_wave, serve::DecodeWave::Cover);

    let cli = parse_cli_from([
        "ember",
        "serve",
        "package.safetensors",
        "--decode-wave",
        "padded",
    ])
    .expect("a padded wave parses");
    let Cmd::Serve { decode_wave, .. } = cli.cmd else {
        panic!("the serve subcommand must parse");
    };
    assert_eq!(decode_wave, serve::DecodeWave::Padded);

    assert!(
        parse_cli_from([
            "ember",
            "serve",
            "package.safetensors",
            "--decode-wave",
            "padded-up",
        ])
        .is_err(),
        "the removed padded-up detour is not a wave mode"
    );

    let cli = parse_cli_from([
        "ember",
        "serve",
        "package.safetensors",
        "--decode-wave",
        "batched",
    ])
    .expect("a batched wave parses");
    let Cmd::Serve { decode_wave, .. } = cli.cmd else {
        panic!("the serve subcommand must parse");
    };
    assert_eq!(decode_wave, serve::DecodeWave::Batched);
}

#[test]
fn serve_rejects_the_retired_attention_and_wave_switches() {
    for option in [
        "--batched-decode",
        "--prefill-attn=paged",
        "--decode-attn=package",
        "--decode-step=ember",
        "--decode-exclude-widths=8",
        "--prefill-policy=package",
        "--prefill-split=64",
        "--admission-prefill-chunk=1024",
        "--duration-cache-path=/tmp/d.json",
        "--vmm=fixtures/gb202-vmm.txt",
        "--synth-template=fixtures/t.log",
    ] {
        let error = parse_cli_from(["ember", "serve", "package.safetensors", option])
            .err()
            .unwrap_or_else(|| panic!("retired serve option {option} must not parse"));
        assert_eq!(error.kind(), clap::error::ErrorKind::UnknownArgument, "{option}");
    }
    // `ember infer` retains --vmm, --synth-template, and --prefill-split for parity replay.
    assert!(parse_cli_from([
        "ember",
        "infer",
        "package.safetensors",
        "--vmm",
        "fixtures/gb202-vmm.txt",
        "--synth-template",
        "fixtures/t.log",
        "--prefill-split",
        "64",
    ])
    .is_ok());
}

#[test]
fn serve_decode_exclusions_parse_internal_helper() {
    let cli = parse_cli_from(["ember", "serve", "package.safetensors"]).expect("serve parses");
    let Cmd::Serve { decode_wave, .. } = cli.cmd else {
        panic!("the serve subcommand must parse");
    };
    assert_eq!(decode_wave, serve::DecodeWave::Cover);

    let excluded = serve::DecodeExclusions::parse("8,16").expect("the list parses");
    assert!(excluded.contains(8) && excluded.contains(16));
    assert!(!excluded.contains(4));
    assert_eq!(excluded.as_list(), "8,16");

    let none = serve::DecodeExclusions::parse("none").expect("none parses");
    assert!(none.is_empty());
    assert!(serve::DecodeExclusions::parse("0").is_err());
    assert!(serve::DecodeExclusions::parse("eight").is_err());
}

#[test]
fn serve_admission_flags_parse_and_default_to_fast() {
    let cli = parse_cli_from(["ember", "serve", "package.safetensors"]).expect("serve parses");
    let Cmd::Serve {
        paranoid,
        receipt_cache,
        no_receipts,
        ..
    } = cli.cmd
    else {
        panic!("the serve subcommand must parse");
    };
    assert!(!paranoid, "the serving boot defaults to fast admission");
    assert!(receipt_cache.is_none());
    assert!(!no_receipts);
    let options = ember_core::payload2::AdmissionOptions::for_serve(
        paranoid,
        receipt_cache.or_else(ember_core::payload2::default_receipt_path),
    );
    assert_eq!(
        options.mode,
        ember_core::payload2::AdmissionMode::Fast,
        "serve defaults to signature-gated admission"
    );

    let cli = parse_cli_from([
        "ember",
        "serve",
        "package.safetensors",
        "--paranoid",
        "--receipt-cache",
        "/tmp/receipts.json",
    ])
    .expect("the audit flags parse");
    let Cmd::Serve {
        paranoid,
        receipt_cache,
        no_receipts,
        ..
    } = cli.cmd
    else {
        panic!("the serve subcommand must parse");
    };
    assert!(paranoid);
    assert_eq!(
        receipt_cache.as_deref(),
        Some(Path::new("/tmp/receipts.json"))
    );
    assert!(!no_receipts);
    let options = ember_core::payload2::AdmissionOptions::for_serve(paranoid, receipt_cache);
    assert_eq!(options.mode, ember_core::payload2::AdmissionMode::Paranoid);
    assert!(options.receipts.is_none(), "paranoid does not use a cache");
}

#[test]
fn deterministic_defaults_off_and_accepts_the_alias_and_levels() {
    use crate::deterministic::Level;

    let cli = parse_cli_from(["ember", "serve", "package.safetensors"]).expect("serve parses");
    let Cmd::Serve { deterministic, .. } = cli.cmd else {
        panic!("the serve subcommand must parse");
    };
    assert_eq!(
        deterministic, None,
        "determinism is a diagnostic, not a default"
    );

    for flag in ["--deterministic", "--deterministic-run"] {
        let cli = parse_cli_from(["ember", "serve", "package.safetensors", flag])
            .expect("the deterministic switch parses");
        let Cmd::Serve { deterministic, .. } = cli.cmd else {
            panic!("the serve subcommand must parse");
        };
        assert_eq!(
            deterministic,
            Some(Level::Full),
            "{flag} without a level selects the kernel rules"
        );
    }

    for (arg, expected) in [
        ("--deterministic=host", Level::Host),
        ("--deterministic=full", Level::Full),
        ("--deterministic-run=host", Level::Host),
        ("--deterministic-run=full", Level::Full),
    ] {
        let cli = parse_cli_from(["ember", "serve", "package.safetensors", arg])
            .expect("an explicit deterministic level parses");
        let Cmd::Serve { deterministic, .. } = cli.cmd else {
            panic!("the serve subcommand must parse");
        };
        assert_eq!(deterministic, Some(expected), "{arg}");
    }

    // The optional level is attached with `=`, so the bare flag before the
    // package positional must not consume the path as a level.
    for flag in ["--deterministic", "--deterministic-run"] {
        let cli = parse_cli_from(["ember", "serve", flag, "package.safetensors"])
            .expect("the bare switch before the package parses");
        let Cmd::Serve {
            deterministic,
            package,
            ..
        } = cli.cmd
        else {
            panic!("the serve subcommand must parse");
        };
        assert_eq!(deterministic, Some(Level::Full), "{flag}");
        assert_eq!(package, PathBuf::from("package.safetensors"));
    }

    assert!(
        parse_cli_from([
            "ember",
            "serve",
            "package.safetensors",
            "--deterministic=host=extra",
        ])
        .is_err(),
        "an unknown level is a parse error, not a silent full"
    );
    assert!(
        parse_cli_from([
            "ember",
            "serve",
            "package.safetensors",
            "--deterministic",
            "host"
        ])
        .is_err(),
        "a space-separated level is refused: it would be read as another positional"
    );
}

#[test]
fn diagnostic_forced_decode_defaults_off_and_parses() {
    let cli = parse_cli_from(["ember", "serve", "package.safetensors"]).expect("serve parses");
    let Cmd::Serve {
        diagnostic_forced_decode,
        ..
    } = cli.cmd
    else {
        panic!("the serve subcommand must parse");
    };
    assert!(!diagnostic_forced_decode);

    let cli = parse_cli_from([
        "ember",
        "serve",
        "package.safetensors",
        "--diagnostic-forced-decode",
    ])
    .expect("the forced-decode switch parses");
    let Cmd::Serve {
        diagnostic_forced_decode,
        ..
    } = cli.cmd
    else {
        panic!("the serve subcommand must parse");
    };
    assert!(diagnostic_forced_decode);
}

#[test]
fn prefill_policy_defaults_to_the_ladder_except_on_the_reference_layout() {
    let cli = parse_cli_from(["ember", "serve", "package.safetensors"]).expect("serve parses");
    let Cmd::Serve { prefill_chunk, .. } = cli.cmd else {
        panic!("the serve subcommand must parse");
    };
    assert_eq!(
        serve::PrefillPolicy::for_layout(false),
        serve::PrefillPolicy::Ladder
    );
    assert_eq!(
        serve::PrefillPolicy::for_layout(true),
        serve::PrefillPolicy::Package
    );
    assert!(prefill_chunk.is_none(), "the policy chooses the default");

    assert!(
        parse_cli_from([
            "ember",
            "serve",
            "package.safetensors",
            "--prefill-avoid-prefill256",
        ])
        .is_err(),
        "retired --prefill-avoid-prefill256 must be rejected"
    );
    assert!(
        parse_cli_from([
            "ember",
            "serve",
            "package.safetensors",
            "--prefill-policy",
            "fixed128",
        ])
        .is_err(),
        "the old value name must not parse"
    );
}

#[test]
fn kv_hygiene_defaults_reuse_async_and_accepts_the_four_documented_modes() {
    let cli = parse_cli_from(["ember", "serve", "package.safetensors"]).expect("serve parses");
    assert_eq!(cli.kv_hygiene, ember_core::KvHygiene::ReuseAsync);

    for (spelling, expected) in [
        ("off", ember_core::KvHygiene::Off),
        ("boot", ember_core::KvHygiene::Boot),
        ("reuse-async", ember_core::KvHygiene::ReuseAsync),
        ("strict", ember_core::KvHygiene::Strict),
    ] {
        let cli = parse_cli_from([
            "ember",
            "serve",
            "package.safetensors",
            "--kv-hygiene",
            spelling,
        ])
        .expect("a documented hygiene mode parses");
        assert_eq!(cli.kv_hygiene, expected);
    }

    assert!(
        parse_cli_from([
            "ember",
            "serve",
            "package.safetensors",
            "--kv-hygiene",
            "sometimes",
        ])
        .is_err(),
        "an unknown hygiene mode must be refused"
    );
}

/// Adaptive settle is the only serving mode; retired pre-adaptive `--*-settle-mode`
/// A/B flags are rejected while `--wave-settle-us` retains its 2000 us default.
#[test]
fn serve_settle_mode_flags_are_retired() {
    let cli = parse_cli_from(["ember", "serve", "package.safetensors"]).expect("serve parses");
    let Cmd::Serve { wave_settle_us, .. } = cli.cmd else {
        panic!("the serve subcommand must parse");
    };
    assert_eq!(wave_settle_us, 2000);

    for retired in ["--batch-settle-mode", "--wave-settle-mode"] {
        assert!(
            parse_cli_from(["ember", "serve", "package.safetensors", retired, "fixed"]).is_err(),
            "retired {retired} must be rejected"
        );
    }
}

/// Resolve CPU CLI fixtures against an ordinary single-rank package.
fn parse_serving_world<const N: usize>(argv: [&'static str; N]) -> Result<Cli> {
    let mut cli = parse_cli_from(argv)?;
    cli.resolve_serve_world(false, |_, _| Ok(None))?;
    Ok(cli)
}

#[test]
fn implicit_tp_uses_the_world_defaults_and_respects_placement_overrides() {
    let mut cli = parse_cli_from(["ember", "serve", "pkg"]).unwrap();
    let devices = cli
        .resolve_serve_world(false, |_, _| {
            Ok(Some(session::ImplicitWorld {
                devices: vec![0, 1],
                declared_rank_slots: None,
                declared_fleet_slots: None,
            }))
        })
        .unwrap();
    assert_eq!(devices, Some(vec![0, 1]));
    let Cmd::Serve {
        admission,
        max_batch,
        max_queue,
        ..
    } = cli.cmd
    else {
        unreachable!()
    };
    assert_eq!(
        admission,
        Some(crate::continuous::AdmissionMode::Continuous)
    );
    assert_eq!((max_batch, max_queue), (Some(32), Some(64)));
    for (args, launcher_ranked) in [
        (&["--gpu", "0"][..], false),
        (&["--rank", "0"][..], false),
        (&["--peer", "127.0.0.1:9901"][..], false),
        (&[][..], true),
        (&["--gpus", "3,1"][..], false),
    ] {
        let argv = ["ember", "serve", "pkg"]
            .into_iter()
            .chain(args.iter().copied());
        let mut cli = parse_cli_from(argv).unwrap();
        let devices = cli
            .resolve_serve_world(launcher_ranked, |_, _| {
                panic!("explicit allocation queried CUDA")
            })
            .unwrap();
        assert_eq!(
            devices,
            (args.first() == Some(&"--gpus")).then(|| vec![3, 1])
        );
    }
}

#[test]
fn implicit_dp_ep_uses_signed_admission_unless_overridden() {
    for (args, expected) in [
        (&[][..], (128, 512)),
        (&["--max-batch", "32"][..], (32, 512)),
        (&["--max-queue", "640"][..], (128, 640)),
        (
            &["--max-batch", "32", "--max-queue", "64"][..],
            (32, 64),
        ),
    ] {
        let argv = ["ember", "serve", "pkg"]
            .into_iter()
            .chain(args.iter().copied());
        let mut cli = parse_cli_from(argv).unwrap();
        let devices = cli
            .resolve_serve_world(false, |_, _| {
                Ok(Some(session::ImplicitWorld {
                    devices: vec![0, 1, 2, 3],
                    declared_rank_slots: Some(128),
                    declared_fleet_slots: Some(512),
                }))
            })
            .unwrap();
        assert_eq!(devices, Some(vec![0, 1, 2, 3]));
        let Cmd::Serve {
            admission,
            max_batch,
            max_queue,
            ..
        } = cli.cmd
        else {
            unreachable!()
        };
        assert_eq!(admission, Some(crate::continuous::AdmissionMode::Continuous));
        assert_eq!((max_batch, max_queue), (Some(expected.0), Some(expected.1)));
    }
}

/// The replay-7 shape — `continuous`, batch 32, queue 64 — is a multi-rank
/// `--gpus` world's default (docs/481 §5, docs/491). A single-rank boot keeps
/// the pre-flip `wave`/1/16 path: continuous admission needs a world front,
/// and every committed single-GPU harness boots unchanged. An explicit flag
/// always wins; a typo is refused.
#[test]
fn serve_defaults_follow_the_world_size_and_parse_explicit_flags() {
    let cli = parse_serving_world(["ember", "serve", "package.safetensors"]).expect("serve parses");
    let Cmd::Serve {
        admission,
        max_batch,
        max_queue,
        ..
    } = cli.cmd
    else {
        panic!("the serve subcommand must parse");
    };
    assert_eq!(
        admission,
        Some(crate::continuous::AdmissionMode::Wave),
        "a single-rank boot keeps the pre-flip wave path"
    );
    assert_eq!(max_batch, Some(1), "the single-rank one-lane default");
    assert_eq!(max_queue, Some(16), "the pre-flip single-rank queue");

    let cli = parse_serving_world(["ember", "serve", "package.safetensors", "--gpus", "0,1,2,3"])
        .expect("the four-rank acceptance boot parses");
    let Cmd::Serve {
        admission,
        max_batch,
        max_queue,
        ..
    } = cli.cmd
    else {
        panic!("the serve subcommand must parse");
    };
    assert_eq!(
        admission,
        Some(crate::continuous::AdmissionMode::Continuous),
        "a multi-rank world installs continuous admission"
    );
    assert_eq!(
        (max_batch, max_queue),
        (
            Some(crate::serve::DEFAULT_MAX_BATCH),
            Some(crate::serve::DEFAULT_MAX_QUEUE)
        ),
        "the multi-rank world takes the constants boot derives from"
    );
    assert_eq!(max_batch, Some(32), "the replay-7 cohort ceiling");
    assert_eq!(max_queue, Some(64), "the replay-7 admission queue");
    assert!(
        max_queue.unwrap() >= 32 + max_batch.unwrap(),
        "the world queue must hold the replay's 32 clients beside one cohort"
    );

    let cli = parse_serving_world(["ember", "serve", "package.safetensors", "--gpus", "0"])
        .expect("the one-device world parses");
    let Cmd::Serve {
        admission,
        max_batch,
        max_queue,
        ..
    } = cli.cmd
    else {
        panic!("the serve subcommand must parse");
    };
    assert_eq!(
        (admission, max_batch, max_queue),
        (
            Some(crate::continuous::AdmissionMode::Wave),
            Some(1),
            Some(16)
        ),
        "one GPU is the existing single-rank path"
    );

    let cli = parse_serving_world([
        "ember",
        "serve",
        "package.safetensors",
        "--gpus",
        "0,1,2,3",
        "--deterministic",
    ])
    .expect("the deterministic world parses");
    let Cmd::Serve {
        admission,
        max_batch,
        ..
    } = cli.cmd
    else {
        panic!("the serve subcommand must parse");
    };
    assert_eq!(
        admission,
        Some(crate::continuous::AdmissionMode::Wave),
        "--deterministic keeps the single-rank diagnostic defaults"
    );
    assert_eq!(max_batch, Some(1));

    let cli = parse_serving_world([
        "ember",
        "serve",
        "package.safetensors",
        "--gpus",
        "0,1,2,3",
        "--admission",
        "wave",
        "--max-batch",
        "4",
        "--max-queue",
        "40",
    ])
    .expect("the wave control arm parses");
    let Cmd::Serve {
        admission,
        max_batch,
        max_queue,
        ..
    } = cli.cmd
    else {
        panic!("the serve subcommand must parse");
    };
    assert_eq!(admission, Some(crate::continuous::AdmissionMode::Wave));
    assert_eq!((max_batch, max_queue), (Some(4), Some(40)));

    assert!(parse_cli_from([
        "ember",
        "serve",
        "package.safetensors",
        "--admission",
        "sometimes",
    ])
    .is_err());
}

/// The ticket's acceptance boot: a plain `ember serve <pkg> --gpus 0,1,2,3`
/// takes the replay-7 shape without naming any of the flags that produced it
/// (docs/491).
#[test]
fn a_plain_gpu_serve_boot_takes_the_replay_seven_shape() {
    let cli = parse_serving_world(["ember", "serve", "package.safetensors", "--gpus", "0,1,2,3"])
        .expect("the acceptance boot parses");
    let Cmd::Serve {
        gpus,
        admission,
        max_batch,
        max_queue,
        max_connections,
        ..
    } = cli.cmd
    else {
        panic!("the serve subcommand must parse");
    };
    assert_eq!(gpus.as_deref(), Some("0,1,2,3"));
    assert_eq!(
        admission,
        Some(crate::continuous::AdmissionMode::Continuous),
        "a plain multi-rank GPU boot must install continuous admission"
    );
    assert_eq!(max_batch, Some(32), "replay 7 booted --max-batch 32");
    assert_eq!(max_queue, Some(64), "replay 7 booted --max-queue 64");
    assert_eq!(
        max_connections, None,
        "the connection limit stays derived at boot"
    );
    assert_eq!(
        crate::serve::default_max_connections(max_queue.unwrap(), max_batch.unwrap()),
        128,
        "the replay-7 derived connection limit"
    );
}

#[test]
fn ep_shadow_mode_defaults_to_auto_and_parses_probe_and_off() {
    use crate::dual_mode::shadow_eplb::EpShadowMode;

    let cli = parse_cli_from(["ember", "serve", "package.safetensors"]).expect("serve parses");
    let Cmd::Serve { ep_shadow, .. } = cli.cmd else {
        panic!("serve subcommand");
    };
    assert_eq!(ep_shadow, EpShadowMode::Auto);

    for (args, expected) in [
        (vec!["ember", "serve", "pkg", "--ep-shadow=auto"], EpShadowMode::Auto),
        (vec!["ember", "serve", "pkg", "--ep-shadow=probe"], EpShadowMode::Probe),
        (vec!["ember", "serve", "pkg", "--ep-shadow", "probe"], EpShadowMode::Probe),
        (vec!["ember", "serve", "pkg", "--ep-shadow=static"], EpShadowMode::Static),
        (vec!["ember", "serve", "pkg", "--ep-shadow", "static"], EpShadowMode::Static),
        (vec!["ember", "serve", "pkg", "--ep-shadow=off"], EpShadowMode::Off),
        (vec!["ember", "serve", "pkg", "--ep-shadow", "off"], EpShadowMode::Off),
    ] {
        let cli = parse_cli_from(args).expect("ep-shadow parses");
        let Cmd::Serve { ep_shadow, .. } = cli.cmd else {
            panic!("serve subcommand");
        };
        assert_eq!(ep_shadow, expected);
    }

    assert!(parse_cli_from(["ember", "serve", "pkg", "--ep-shadow=bogus"]).is_err());
}
