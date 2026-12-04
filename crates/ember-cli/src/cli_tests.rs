use super::*;

#[test]
fn the_namespace_comes_from_the_publisher_profile() {
    let dir = std::env::temp_dir().join(format!("ember-ns-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let profile = dir.join("publishers.json");
    std::fs::write(
        &profile,
        r#"[{"name":"packager","namespace":"local-development","public_key":[1]}]"#,
    )
    .unwrap();
    // No flag: the profile decides, which is the whole point - the wrong
    // namespace fails as `InvalidTag`, not as an argument error.
    assert_eq!(namespace_for(&profile), "local-development");
    // A profile that predates the field falls back to the reference's own.
    let bare = dir.join("bare.json");
    std::fs::write(&bare, r#"[{"name":"x","public_key":[1]}]"#).unwrap();
    assert_eq!(namespace_for(&bare), "local-inference-lab");
    // A missing profile must not panic; it falls back.
    assert_eq!(
        namespace_for(&dir.join("nope.json")),
        "local-inference-lab"
    );
    let _ = std::fs::remove_dir_all(&dir);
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

/// The request_capture collectors are off unless the operator names a path, and the
/// flags take the path verbatim (no implicit directory is invented).
#[test]
fn request_capture_collectors_are_off_by_default_and_take_their_paths() {
    let cli = parse_cli_from(["ember", "serve", "package.safetensors"]).expect("serve parses");
    let Cmd::Serve {
        request_log,
        capture_dir,
        ..
    } = cli.cmd;
    assert!(request_log.is_none(), "the request log is off by default");
    assert!(capture_dir.is_none(), "request capture is off by default");

    let cli = parse_cli_from([
        "ember",
        "serve",
        "package.safetensors",
        "--request-log",
        "/var/lib/ember/requests/requests.jsonl",
        "--capture-dir",
        "/var/lib/ember/capture",
    ])
    .expect("both collectors parse");
    let Cmd::Serve {
        request_log,
        capture_dir,
        ..
    } = cli.cmd;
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
}

/// `--cors-origin` is repeatable and off by default; a trailing slash is
/// absorbed (an `Origin` never has one) and a path or missing scheme is
/// refused at parse time rather than granting nothing at runtime.
#[test]
fn cors_origins_are_repeatable_and_parse_strictly() {
    let cli = parse_cli_from(["ember", "serve", "package.safetensors"]).expect("serve parses");
    let Cmd::Serve { cors_origin, .. } = cli.cmd;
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
    let Cmd::Serve { cors_origin, .. } = cli.cmd;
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
    } = cli.cmd;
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
    } = cli.cmd;
    assert_eq!(warm_restart_dir, Some(PathBuf::from("/tmp/ember-warm")));
    assert_eq!(warm_restart_bytes, 1234);
}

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
        let Cmd::Serve { self_test_mode, .. } = parse_cli_from(args).unwrap().cmd;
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
    } = cli.cmd;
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
    } = cli.cmd;
    assert!(allow_test_requests);
}

#[test]
fn the_connection_limit_defaults_from_queue_and_batch() {
    let cli = parse_cli_from(["ember", "serve", "package.safetensors"])
        .expect("the default serve command parses");
    let Cmd::Serve {
        max_connections, ..
    } = cli.cmd;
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
    } = cli.cmd;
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

/// `--engram` is a real flag with a default: `full` (the official model)
/// unless the operator names the non-conformant `skip` image. The help
/// lists both values, so the switch is discoverable without a doc hunt.
#[test]
fn serve_engram_defaults_full_and_parses_skip() {
    let cli = parse_cli_from(["ember", "serve", "package.safetensors"]).expect("serve parses");
    let Cmd::Serve { engram, .. } = cli.cmd;
    assert_eq!(
        engram,
        crate::engram_delivery::EngramMode::Full,
        "the default arm computes the official model"
    );
    let cli = parse_cli_from(["ember", "serve", "package.safetensors", "--engram", "skip"])
        .expect("skip is an explicit arm");
    let Cmd::Serve { engram, .. } = cli.cmd;
    assert_eq!(engram, crate::engram_delivery::EngramMode::Skip);
    assert!(parse_cli_from(["ember", "serve", "package.safetensors", "--engram", "off",]).is_err());
    use clap::CommandFactory;
    let help = std::thread::Builder::new()
        .stack_size(CLI_PARSE_STACK)
        .spawn(|| Cli::command().find_subcommand_mut("serve").unwrap().render_help().to_string())
        .unwrap()
        .join()
        .unwrap();
    assert!(help.contains("--engram <full|skip>"), "{help}");
    assert!(help.contains("full"), "{help}");
    assert!(help.contains("skip"), "{help}");
}

#[test]
fn serve_decode_wave_parses_the_supported_policies() {
    let cli = parse_cli_from(["ember", "serve", "package.safetensors"]).expect("serve parses");
    let Cmd::Serve { decode_wave, .. } = cli.cmd;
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
    let Cmd::Serve { decode_wave, .. } = cli.cmd;
    assert_eq!(decode_wave, serve::DecodeWave::Serial);

    let cli = parse_cli_from([
        "ember",
        "serve",
        "package.safetensors",
        "--decode-wave",
        "cover",
    ])
    .expect("a cover wave parses");
    let Cmd::Serve { decode_wave, .. } = cli.cmd;
    assert_eq!(decode_wave, serve::DecodeWave::Cover);

    let cli = parse_cli_from([
        "ember",
        "serve",
        "package.safetensors",
        "--decode-wave",
        "padded",
    ])
    .expect("a padded wave parses");
    let Cmd::Serve { decode_wave, .. } = cli.cmd;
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
    let Cmd::Serve { decode_wave, .. } = cli.cmd;
    assert_eq!(decode_wave, serve::DecodeWave::Batched);
}

#[test]
fn serve_rejects_the_retired_attention_and_wave_switches() {
    for option in ["--batched-decode", "--prefill-attn=paged"] {
        let error = parse_cli_from(["ember", "serve", "package.safetensors", option])
            .err()
            .expect("the retired option must not parse");
        assert_eq!(error.kind(), clap::error::ErrorKind::UnknownArgument);
    }
}

#[test]
fn serve_decode_exclude_widths_parses() {
    let cli = parse_cli_from(["ember", "serve", "package.safetensors"]).expect("serve parses");
    let Cmd::Serve {
        decode_exclude_widths,
        decode_wave,
        ..
    } = cli.cmd;
    assert_eq!(decode_exclude_widths, None);
    assert_eq!(decode_wave, serve::DecodeWave::Cover);

    let cli = parse_cli_from([
        "ember",
        "serve",
        "package.safetensors",
        "--decode-wave",
        "batched",
        "--decode-exclude-widths",
        "8,16",
    ])
    .expect("an exclusion list parses");
    let Cmd::Serve {
        decode_exclude_widths,
        ..
    } = cli.cmd;
    let list = decode_exclude_widths.expect("the flag is present");
    let excluded = serve::DecodeExclusions::parse(&list).expect("the list parses");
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
    } = cli.cmd;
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
    } = cli.cmd;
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
    let Cmd::Serve { deterministic, .. } = cli.cmd;
    assert_eq!(
        deterministic, None,
        "determinism is a diagnostic, not a default"
    );

    for flag in ["--deterministic", "--deterministic-run"] {
        let cli = parse_cli_from(["ember", "serve", "package.safetensors", flag])
            .expect("the deterministic switch parses");
        let Cmd::Serve { deterministic, .. } = cli.cmd;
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
        let Cmd::Serve { deterministic, .. } = cli.cmd;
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
        } = cli.cmd;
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
    } = cli.cmd;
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
    } = cli.cmd;
    assert!(diagnostic_forced_decode);
}

#[test]
fn prefill_policy_defaults_to_the_package_chunk() {
    let cli = parse_cli_from(["ember", "serve", "package.safetensors"]).expect("serve parses");
    let Cmd::Serve {
        prefill_policy,
        prefill_chunk,
        prefill_avoid_prefill256,
        ..
    } = cli.cmd;
    assert_eq!(prefill_policy, serve::PrefillPolicy::Package);
    assert!(prefill_chunk.is_none(), "the policy chooses the default");
    assert!(
        !prefill_avoid_prefill256,
        "the package's own final rung is used by default"
    );

    let cli = parse_cli_from([
        "ember",
        "serve",
        "package.safetensors",
        "--prefill-avoid-prefill256",
    ])
    .expect("the diagnostic switch parses");
    let Cmd::Serve {
        prefill_avoid_prefill256,
        ..
    } = cli.cmd;
    assert!(prefill_avoid_prefill256);

    let cli = parse_cli_from([
        "ember",
        "serve",
        "package.safetensors",
        "--prefill-policy",
        "ladder",
    ])
    .expect("the ladder policy parses");
    let Cmd::Serve { prefill_policy, .. } = cli.cmd;
    assert_eq!(prefill_policy, serve::PrefillPolicy::Ladder);

    let cli = parse_cli_from([
        "ember",
        "serve",
        "package.safetensors",
        "--prefill-policy",
        "package",
    ])
    .expect("the explicit control spelling parses");
    let Cmd::Serve { prefill_policy, .. } = cli.cmd;
    assert_eq!(prefill_policy, serve::PrefillPolicy::Package);

    assert!(
        parse_cli_from([
            "ember",
            "serve",
            "package.safetensors",
            "--prefill-policy",
            "widest",
        ])
        .is_err(),
        "only the two documented spellings parse"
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
fn kv_hygiene_defaults_off_and_accepts_the_three_documented_modes() {
    let cli = parse_cli_from(["ember", "serve", "package.safetensors"]).expect("serve parses");
    assert_eq!(cli.kv_hygiene, ember_core::KvHygiene::Off);

    for (spelling, expected) in [
        ("off", ember_core::KvHygiene::Off),
        ("boot", ember_core::KvHygiene::Boot),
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

/// Both settle knobs default to adaptive; `fixed` is the explicit
/// pre-adaptive control arm on either side. The adaptive gather's own
/// defaults are the collector's constants: a 700 us quiet gap (below the
/// 2 ms idle gather it replaces) and a 12 ms cap.
#[test]
fn serve_settle_modes_default_adaptive_and_parse_fixed() {
    let cli = parse_cli_from(["ember", "serve", "package.safetensors"]).expect("serve parses");
    let Cmd::Serve {
        batch_settle_mode,
        wave_settle_mode,
        wave_settle_us,
        ..
    } = cli.cmd;
    assert_eq!(batch_settle_mode, crate::admission::SettleMode::Adaptive);
    assert_eq!(wave_settle_mode, crate::admission::SettleMode::Adaptive);
    assert_eq!(wave_settle_us, 2000);

    let cli = parse_cli_from([
        "ember",
        "serve",
        "package.safetensors",
        "--batch-settle-mode",
        "fixed",
        "--wave-settle-mode",
        "fixed",
    ])
    .expect("the fixed arms parse");
    let Cmd::Serve {
        batch_settle_mode,
        wave_settle_mode,
        ..
    } = cli.cmd;
    assert_eq!(batch_settle_mode, crate::admission::SettleMode::Fixed);
    assert_eq!(wave_settle_mode, crate::admission::SettleMode::Fixed);
    assert!(parse_cli_from([
        "ember",
        "serve",
        "package.safetensors",
        "--wave-settle-mode",
        "sometimes",
    ])
    .is_err());
}

#[test]
fn serve_defaults_follow_the_world_size_and_parse_explicit_flags() {
    let cli = parse_cli_from(["ember", "serve", "package.safetensors"]).expect("serve parses");
    let Cmd::Serve {
        admission,
        admission_prefill_chunk,
        max_batch,
        max_queue,
        ..
    } = cli.cmd;
    assert_eq!(
        admission,
        Some(crate::continuous::AdmissionMode::Wave),
        "a single-rank boot keeps the pre-flip wave path"
    );
    assert_eq!(admission_prefill_chunk, 1024);
    assert_eq!(max_batch, Some(1), "the single-rank one-lane default");
    assert_eq!(max_queue, Some(16), "the pre-flip single-rank queue");

    let cli = parse_cli_from(["ember", "serve", "package.safetensors", "--gpus", "0,1,2,3"])
        .expect("the four-rank acceptance boot parses");
    let Cmd::Serve {
        admission,
        max_batch,
        max_queue,
        ..
    } = cli.cmd;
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
    assert_eq!(max_batch, Some(32), "the multi-rank cohort ceiling");
    assert_eq!(max_queue, Some(64), "the multi-rank admission queue");
    assert!(
        max_queue.unwrap() >= 32 + max_batch.unwrap(),
        "the world queue must hold the replay's 32 clients beside one cohort"
    );

    let cli = parse_cli_from(["ember", "serve", "package.safetensors", "--gpus", "0"])
        .expect("the one-device world parses");
    let Cmd::Serve {
        admission,
        max_batch,
        max_queue,
        ..
    } = cli.cmd;
    assert_eq!(
        (admission, max_batch, max_queue),
        (
            Some(crate::continuous::AdmissionMode::Wave),
            Some(1),
            Some(16)
        ),
        "one GPU is the existing single-rank path"
    );

    let cli = parse_cli_from([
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
    } = cli.cmd;
    assert_eq!(
        admission,
        Some(crate::continuous::AdmissionMode::Wave),
        "--deterministic keeps the single-rank diagnostic defaults"
    );
    assert_eq!(max_batch, Some(1));

    let cli = parse_cli_from([
        "ember",
        "serve",
        "package.safetensors",
        "--gpus",
        "0,1,2,3",
        "--admission",
        "wave",
        "--admission-prefill-chunk",
        "64",
        "--max-batch",
        "4",
        "--max-queue",
        "40",
    ])
    .expect("the wave control arm parses");
    let Cmd::Serve {
        admission,
        admission_prefill_chunk,
        max_batch,
        max_queue,
        ..
    } = cli.cmd;
    assert_eq!(admission, Some(crate::continuous::AdmissionMode::Wave));
    assert_eq!(admission_prefill_chunk, 64);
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

#[test]
fn a_plain_gpu_serve_boot_takes_the_multi_rank_defaults() {
    let cli = parse_cli_from(["ember", "serve", "package.safetensors", "--gpus", "0,1,2,3"])
        .expect("the acceptance boot parses");
    let Cmd::Serve {
        gpus,
        admission,
        max_batch,
        max_queue,
        max_connections,
        ..
    } = cli.cmd;
    assert_eq!(gpus.as_deref(), Some("0,1,2,3"));
    assert_eq!(
        admission,
        Some(crate::continuous::AdmissionMode::Continuous),
        "a plain multi-rank GPU boot must install continuous admission"
    );
    assert_eq!(max_batch, Some(32), "the multi-rank default is --max-batch 32");
    assert_eq!(max_queue, Some(64), "the multi-rank default is --max-queue 64");
    assert_eq!(
        max_connections, None,
        "the connection limit stays derived at boot"
    );
    assert_eq!(
        crate::serve::default_max_connections(max_queue.unwrap(), max_batch.unwrap()),
        128,
        "the multi-rank derived connection limit"
    );
}
