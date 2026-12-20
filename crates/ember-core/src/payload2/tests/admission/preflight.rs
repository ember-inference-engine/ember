//! Direct-read, preflight, planning and encoding tests from `admission.rs`.
use super::*;
#[test]
fn direct_reads_match_the_synthetic_image_and_leave_it_empty() {
    let (_dir, mut pkg) = open(&Opts::good()).unwrap();
    authenticate(&mut pkg);
    let p2 = pkg.payload2_shared().unwrap();
    let step = p2
        .steps
        .iter()
        .find(|step| matches!(step.op, MaterializeOp::Slice(_)))
        .cloned()
        .expect("the fixture plans a stored slice");
    let mut direct = vec![0u8; step.size as usize];
    pkg.read_payload_direct_into(step.offset, &mut direct)
        .unwrap();
    assert_eq!(
        std::fs::metadata(p2.synthetic_path()).unwrap().len(),
        0,
        "the direct read must not materialize the image"
    );
    let synthetic = pkg.read_payload(step.offset, step.size).unwrap();
    assert_eq!(direct, synthetic);
}

#[test]
fn a_boot_reader_reads_module_globals_without_the_image() {
    let (_dir, mut pkg) = open(&Opts::good()).unwrap();
    authenticate(&mut pkg);
    let p2 = pkg.payload2_shared().unwrap();
    let meta = pkg.metadata().unwrap();
    let dir = meta.directory().unwrap();
    let global = dir.modules[0].globals[0].clone();
    let file = dir.file(&global.file).unwrap().clone();
    drop(meta);
    let mut reader = p2.reader().unwrap();
    let direct = reader
        .try_read_slice(file.offset, file.size)
        .unwrap()
        .expect("a module global is a raw stored slice");
    assert_eq!(
        std::fs::metadata(p2.synthetic_path()).unwrap().len(),
        0,
        "the boot reader must not materialize the image"
    );
    let image = pkg.read_file(&dir, &global.file).unwrap();
    assert_eq!(direct, image);
    assert_eq!(direct.len() as u64, file.size);
}

#[test]
fn a_boot_reader_refuses_to_bypass_a_resource_or_asset_step() {
    let (_dir, mut pkg) = open(&Opts::good()).unwrap();
    authenticate(&mut pkg);
    let p2 = pkg.payload2_shared().unwrap();
    let meta = pkg.metadata().unwrap();
    let dir = meta.directory().unwrap();
    let resource = dir
        .files
        .iter()
        .find(|file| file.name.starts_with("resource-"))
        .cloned()
        .unwrap();
    let asset = dir
        .files
        .iter()
        .find(|file| file.name.starts_with("asset-"))
        .cloned()
        .unwrap();
    drop(meta);
    let mut reader = p2.reader().unwrap();
    assert!(
        reader
            .try_read_slice(resource.offset, resource.size)
            .unwrap()
            .is_none(),
        "a resource must keep the decode/chunk-check path"
    );
    assert!(
        reader
            .try_read_slice(asset.offset, asset.size)
            .unwrap()
            .is_none(),
        "an asset must keep the independent digest path"
    );
}

#[test]
fn a_payload2_resource_read_does_not_materialize_the_image() {
    let (_dir, mut pkg) = open(&Opts::good()).unwrap();
    authenticate(&mut pkg);
    let p2 = pkg.payload2_shared().unwrap();
    let step = p2
        .steps
        .iter()
        .find(|step| matches!(step.op, MaterializeOp::Resource(_)))
        .cloned()
        .expect("the fixture plans a resource");
    let direct = p2
        .read_resource(step.offset, step.size)
        .expect("direct resource read");
    assert_eq!(direct.len() as u64, step.size);
    assert_eq!(
        std::fs::metadata(p2.synthetic_path()).unwrap().len(),
        0,
        "a resource read must not write the synthetic image"
    );
    let synthetic = pkg.read_payload(step.offset, step.size).unwrap();
    assert_eq!(direct, synthetic, "the direct bytes are the image bytes");
}

/// A resource whose stored bytes changed under the package is refused by
/// the chunk digest before any decode, exactly as the official reader hashes
/// each compressed chunk before zstd consumes it
/// (`helios/src/package/protection.rs:1045-1066`). The module cubins used to
/// take an unverified path, so a byte flip reached the driver.
#[test]
fn a_resource_byte_flip_is_refused_before_decode() {
    let (dir, mut pkg) = open(&Opts::good()).unwrap();
    authenticate(&mut pkg);
    let p2 = pkg.payload2_shared().unwrap();
    let step = p2
        .steps
        .iter()
        .find(|step| matches!(step.op, MaterializeOp::Resource(_)))
        .cloned()
        .expect("the fixture plans a resource");
    let (resource, scope) = p2.planned_resource(step.offset, step.size).unwrap();
    let resource = resource.clone();
    let descriptors = p2.descriptors_for_scope(scope).unwrap();
    let mut sources = Sources::new(&p2.primary).unwrap();
    let (file, absolute) = sources
        .locate(&resource.stored, descriptors, &p2.locations)
        .unwrap();
    let path = if file.is_empty() {
        p2.primary.clone()
    } else {
        p2.primary.parent().unwrap_or(std::path::Path::new(".")).join(&file)
    };
    let mut bytes = std::fs::read(&path).unwrap();
    bytes[absolute as usize] ^= 0xff;
    std::fs::write(&path, &bytes).unwrap();

    let mut fresh = Sources::new(&p2.primary).unwrap();
    let error = fresh
        .decompress_resource(&resource, descriptors, &p2.locations)
        .expect_err("a flipped stored byte must be refused");
    assert!(
        error.to_string().contains("sha256 mismatch"),
        "expected a chunk digest refusal, got {error}"
    );
    drop(dir);
}

/// The signed `GraphIndex.flags` word is validated the way the official
/// package validator does it (`format.rs:490-497`): only bits 0x1 and 0x8
/// survive; anything else refuses the package.
#[test]
fn a_graph_instantiate_flag_word_is_validated() {
    for flags in [0u64, 1, 8, 9] {
        validate_graph_flags("decode2", flags).expect("flags the official format admits");
    }
    for flags in [2u64, 0x10, u64::MAX] {
        let error = validate_graph_flags("decode2", flags)
            .expect_err("a reserved flag bit is refused");
        assert!(
            error.to_string().contains("instantiate flags"),
            "{flags:#x}: {error}"
        );
    }
}

/// Every payload-2 graph row carries the signed flag word. `None` means the
/// carrier has no such field (format 4/6); a payload-2 row that read as
/// `None` would silently fall back to the global instantiate default.
#[test]
fn a_payload2_graph_row_carries_its_flag_word() {
    let (_dir, pkg) = open(&Opts::good()).unwrap();
    let p2 = pkg.payload2_shared().unwrap();
    let directory = p2.directory_for_rank(0).unwrap();
    assert!(!directory.graphs.is_empty(), "the fixture declares graphs");
    for row in &directory.graphs {
        assert_eq!(
            row.flags,
            Some(1),
            "graph {} must carry its signed flag word (the fixture declares 1)",
            row.name
        );
    }
}

#[test]
fn direct_reads_fall_back_to_the_image_for_an_executable_resource() {
    let (_dir, mut pkg) = open(&Opts::good()).unwrap();
    authenticate(&mut pkg);
    let p2 = pkg.payload2_shared().unwrap();
    let step = p2
        .steps
        .iter()
        .find(|step| matches!(step.op, MaterializeOp::Resource(_)))
        .cloned()
        .expect("the fixture plans a resource");
    let mut direct = vec![0u8; step.size as usize];
    pkg.read_payload_direct_into(step.offset, &mut direct)
        .unwrap();
    assert!(
        std::fs::metadata(p2.synthetic_path()).unwrap().len() > 0,
        "a resource range must materialize through the lazy image"
    );
    let synthetic = pkg.read_payload(step.offset, step.size).unwrap();
    assert_eq!(direct, synthetic);
}

#[test]
#[ignore = "on-demand boot-timing bench; run with --release --ignored --nocapture"]
fn payload2_admission_boot_timing_bench() {
    let mib: usize = 512;
    let fixture = fixture(&Opts {
        weights_bytes: mib << 20,
        ..Opts::good()
    });
    let (dir, path) = write(&fixture.bytes);
    drop(fixture);
    let receipts = dir.join("receipts.json");
    let key = signing_key().verifying_key().to_bytes();

    let t = std::time::Instant::now();
    let pkg = crate::Package::open(&path).unwrap();
    let open = t.elapsed();
    let t = std::time::Instant::now();
    let cold = pkg
        .admit_payload2(&key, AdmissionOptions::fast_with_receipts(&receipts))
        .unwrap();
    let cold_admit = t.elapsed();
    let t = std::time::Instant::now();
    let status = pkg
        .payload2_shared()
        .unwrap()
        .wait_for_verification(Duration::from_secs(300));
    let background = t.elapsed();
    drop(pkg);

    let t = std::time::Instant::now();
    let pkg = crate::Package::open(&path).unwrap();
    let warm_open = t.elapsed();
    let t = std::time::Instant::now();
    let warm = pkg
        .admit_payload2(&key, AdmissionOptions::fast_with_receipts(&receipts))
        .unwrap();
    let warm_admit = t.elapsed();
    drop(pkg);

    let pkg = crate::Package::open(&path).unwrap();
    let t = std::time::Instant::now();
    pkg.admit_payload2(&key, AdmissionOptions::paranoid())
        .unwrap();
    let paranoid = t.elapsed();
    drop(pkg);

    eprintln!(
        "payload2 boot bench: {} MiB weights · open {:.3} s · cold fast admit {:.3} s \
         ({:?}, deferred={}) · background verify {:.3} s ({status:?}) · warm open {:.3} s \
         · warm admit {:.3} s ({:?}, deferred={}) · paranoid {:.3} s",
        mib,
        open.as_secs_f64(),
        cold_admit.as_secs_f64(),
        cold.receipts,
        cold.deferred,
        background.as_secs_f64(),
        warm_open.as_secs_f64(),
        warm_admit.as_secs_f64(),
        warm.receipts,
        warm.deferred,
        paranoid.as_secs_f64(),
    );
    assert_eq!(warm.receipts, ReceiptStatus::Warm);
    assert!(!warm.deferred);
    assert_eq!(cold.receipts, ReceiptStatus::Cold);
    assert!(cold.deferred);
    assert_eq!(cold.bytes_hashed, 0, "fast admission must not hash weights");
    assert_eq!(status, VerificationStatus::Verified);
}

/// Direct-I/O budget bench: open, fast admit, then read every weight slice
/// through the same unbuffered path `serve` uses. Release only:
/// `cargo test -p ember-core --release --lib
/// payload2::tests::payload2_direct_io_budget_bench -- --ignored --nocapture`
#[test]
#[ignore = "on-demand direct-I/O budget bench; run with --release --ignored --nocapture"]
fn payload2_direct_io_budget_bench() {
    let mib: usize = 512;
    let fixture = fixture(&Opts {
        weights_bytes: mib << 20,
        ..Opts::good()
    });
    let (_dir, path) = write(&fixture.bytes);
    drop(fixture);
    let key = signing_key().verifying_key().to_bytes();
    let pkg = crate::Package::open(&path).unwrap();
    let t = std::time::Instant::now();
    pkg.authenticate_payload2(&key).unwrap();
    let authenticate = t.elapsed();
    let meta = pkg.metadata().unwrap();
    let dir = meta.directory().unwrap();
    let load_plan = crate::LoadPlan::build(&dir).unwrap();
    let schedule = crate::LoadSchedule::build(&dir, &load_plan).unwrap();
    let p2 = pkg.payload2_shared().unwrap();
    let read_plan = p2.stored_read_plan(&schedule).unwrap();
    drop(meta);
    let chunk: usize = 64 << 20;
    // A CUDA pinned slot is page-aligned in practice. Use the same shape
    // here so the measured path is the one an upload takes; an unaligned
    // `Vec` would force the bounce buffer for every piece.
    let layout = std::alloc::Layout::from_size_align(chunk, 4096).unwrap();
    // SAFETY: `layout` has a non-zero size (chunk is MiB-scaled) and a
    // power-of-two alignment; the null result is checked before the slice
    // is formed.
    let raw = unsafe { std::alloc::alloc(layout) };
    assert!(!raw.is_null());
    // SAFETY: `raw` was just allocated with exactly `chunk` bytes and is
    // not aliased elsewhere; the slice is `chunk` long and only read/written
    // through this test's reader.
    let buffer = unsafe { std::slice::from_raw_parts_mut(raw, chunk) };
    let mut reader = p2.reader().unwrap();
    let t = std::time::Instant::now();
    let mut read = 0u64;
    for run in &read_plan.runs {
        let mut done = 0u64;
        while done < run.bytes {
            let n = ((run.bytes - done) as usize).min(chunk);
            reader
                .read_stored(&run.source, run.offset + done, &mut buffer[..n])
                .unwrap();
            done += n as u64;
            read += n as u64;
        }
    }
    let direct = t.elapsed();
    assert_eq!(read, read_plan.logical_bytes);
    let stats = reader.io_stats();
    assert_eq!(stats.requested_bytes, read_plan.stored_bytes);
    let rate = read as f64 / direct.as_secs_f64() / (1u64 << 30) as f64;
    let boot_floor = 327.5 / rate;
    eprintln!(
        "payload2 direct-I/O bench: {mib} MiB weights · authenticate {:.3} s · \
         direct read {:.3} s ({rate:.2} GiB/s) · {} run(s) · logical {} B · stored {} B · \
         fetched {} B · {:.3}× · 327.5 GB boot-resident floor {boot_floor:.1} s · \
         526 GB package floor {:.1} s",
        authenticate.as_secs_f64(),
        direct.as_secs_f64(),
        read_plan.runs.len(),
        read_plan.logical_bytes,
        read_plan.stored_bytes,
        stats.fetched_bytes,
        stats.amplification(),
        526.0 / rate
    );
    // SAFETY: `raw` came from `alloc(layout)` above with this exact layout
    // and `buffer` is not used after this point.
    unsafe { std::alloc::dealloc(raw, layout) };
}

#[test]
fn a_payload2_package_without_a_package_signature_is_refused() {
    let (_dir, mut pkg) = open(&Opts {
        omit_package_signature: true,
        ..Opts::good()
    })
    .unwrap();
    let err = pkg
        .verify_serving(&signing_key().verifying_key().to_bytes())
        .unwrap_err();
    assert!(matches!(err, Error::Crypto(_)), "{err:?}");
    assert!(err.to_string().contains("wrong length: 0 B"), "{err}");
}

#[test]
fn a_foreign_key_does_not_verify_a_payload2_package() {
    let (_dir, mut pkg) = open(&Opts::good()).unwrap();
    let err = pkg.verify_serving(&[0xAAu8; 32]).unwrap_err();
    assert!(matches!(err, Error::Crypto(_)), "{err:?}");
    assert!(
        err.to_string().contains("does not sign this package"),
        "{err}"
    );
}

#[test]
fn a_payload2_destination_offset_overflow_is_refused_without_a_panic() {
    let err = error(&Opts {
        overflow_init: true,
        ..Opts::good()
    });
    assert!(matches!(err, Error::Manifest(_)), "{err:?}");
    assert!(err.to_string().contains("overflows u64"), "{err}");
}

#[test]
fn a_zero_length_payload_descriptor_is_refused() {
    let err = error(&Opts {
        zero_descriptor: true,
        ..Opts::good()
    });
    assert!(err.to_string().contains("zero length"), "{err}");
}

#[test]
fn an_unaligned_allocation_is_refused() {
    let err = error(&Opts {
        bad_alignment: true,
        ..Opts::good()
    });
    assert!(err.to_string().contains("power of two"), "{err}");
}

#[test]
fn a_deployment_without_a_compute_capability_is_refused() {
    let err = error(&Opts {
        bad_arch: true,
        ..Opts::good()
    });
    assert!(err.to_string().contains("compute capability"), "{err}");
}

#[test]
fn wide_deployment_architecture_entries_are_refused_not_aliased() {
    for (unpacked, values) in [
        (false, vec![12, 1u64 << 32]),
        (true, vec![12, (1u64 << 32) + 12]),
    ] {
        let err = error(&Opts {
            architecture: Some(values),
            architecture_unpacked: unpacked,
            ..Opts::good()
        });
        let message = err.to_string();
        assert!(
            message.contains("architecture entry") && message.contains("wider than i32"),
            "{message}"
        );
    }
}

/// A new export carries its tensor-parallel width only in the preparation
/// record; that width must still agree with the ranks the deployment signs.
#[test]
fn a_preparation_width_disagreeing_with_the_signed_ranks_is_refused() {
    let err = error(&Opts {
        preparation_tp: Some(4),
        ..Opts::good()
    });
    assert!(
        err.to_string()
            .contains("the preparation manifest declares tensor parallel 4"),
        "{err}"
    );
    open(&Opts {
        preparation_tp: Some(1),
        ..Opts::good()
    })
    .expect("an agreeing preparation width opens");
}

#[test]
fn a_graph_naming_a_cubin_is_refused() {
    let err = error(&Opts {
        graph_named_cubin: true,
        ..Opts::good()
    });
    assert!(err.to_string().contains("not a graph resource"), "{err}");
}

#[test]
fn a_module_cubin_naming_a_graph_is_refused() {
    let err = error(&Opts {
        module_cubin_graph: true,
        ..Opts::good()
    });
    assert!(err.to_string().contains("not a cubin resource"), "{err}");
}

#[test]
fn a_duplicate_resource_id_is_refused() {
    let err = error(&Opts {
        duplicate_resource_id: true,
        ..Opts::good()
    });
    assert!(err.to_string().contains("nonzero and unique"), "{err}");
}

#[test]
fn a_graph_with_no_nodes_is_refused() {
    let err = error(&Opts {
        graph_nodes_zero: true,
        ..Opts::good()
    });
    assert!(err.to_string().contains("has no nodes"), "{err}");
}

#[test]
fn an_initializer_with_an_unknown_role_is_refused() {
    let err = error(&Opts {
        init_role: Some(0),
        ..Opts::good()
    });
    assert!(err.to_string().contains("payload role"), "{err}");
}

#[test]
fn an_asset_with_a_non_frontend_role_is_refused() {
    let err = error(&Opts {
        asset_role: Some(1),
        ..Opts::good()
    });
    assert!(
        err.to_string().contains("frontend assets use role 6"),
        "{err}"
    );
}

#[test]
fn a_malformed_location_hint_is_refused() {
    let mut locations = Vec::new();
    put_u64(&mut locations, 1, 2);
    put_bytes(&mut locations, 3, &[0xff]);
    let err = parse_locations(&locations).unwrap_err();
    assert!(err.to_string().contains("not UTF-8"), "{err}");
}

#[test]
fn an_invalid_eos_set_is_refused() {
    for eos in [vec![], vec![1, 1], (1..=9).collect::<Vec<u64>>()] {
        let err = preflight_error(&Opts {
            eos: Some(eos),
            ..Opts::good()
        });
        assert!(err.to_string().contains("distinct EOS token ids"), "{err}");
    }
}

#[test]
fn a_siglip_profile_is_not_mistaken_for_qwen() {
    let image = crate::contract::ImageSettings {
        siglip: Some(crate::contract::SiglipImage {
            image_size: 448,
            patch: 14,
            image_token_id: Some(1),
            image_seq_length: 64,
        }),
        image_token_id: Some(1),
        ..Default::default()
    };
    validate_frontend_image(Some(image)).unwrap();
}

/// The accessor `PackageContracts::load_signed` uses must return the signed
/// package-body field 6: stop ids, the image placeholder and the image
/// profile. A tail scan cannot see any of it on payload 2.
#[test]
fn the_engine_frontend_settings_are_the_signed_package_body_record() {
    let (_dir, mut pkg) = open(&Opts {
        deepseek_image: true,
        ..Opts::good()
    })
    .unwrap();
    authenticate(&mut pkg);
    let raw = pkg.manifest_raw.clone();
    let metadata = pkg.metadata_of(&raw).unwrap();
    let settings = metadata.frontend_settings().unwrap();
    assert_eq!(settings.eos_token_ids, vec![1, 2]);
    assert_eq!(settings.image_placeholder_token, Some(129_264));
    let image = settings.image.expect("image settings");
    let deepseek = image.deepseek_row_major.expect("row-major arm");
    assert_eq!(deepseek.min_pixels, 295_936);
    assert_eq!(deepseek.max_tokens, 1024);
    deepseek.validate().expect("valid row-major profile");
}

#[test]
fn an_invalid_image_profile_is_refused() {
    let err = preflight_error(&Opts {
        bad_image: true,
        ..Opts::good()
    });
    assert!(
        err.to_string()
            .contains("invalid prepared Qwen image settings"),
        "{err}"
    );
}

#[test]
fn a_valid_clip_patch_merge_profile_is_accepted() {
    let image = crate::contract::ImageSettings {
        patch_merge: Some(crate::contract::PatchMergeImage {
            patch_size: 14,
            min_pixels: 3136,
            max_pixels: 451_584,
            mean_is_finite: true,
            std_is_positive: true,
            tokens_are_distinct: true,
        }),
        ..Default::default()
    };
    validate_frontend_image(Some(image)).expect("CLIP normalisation is valid upstream");
}

#[test]
fn upstream_invalid_patch_merge_profiles_are_refused_by_preflight() {
    let good = crate::contract::PatchMergeImage {
        patch_size: 14,
        min_pixels: 3136,
        max_pixels: 451_584,
        mean_is_finite: true,
        std_is_positive: true,
        tokens_are_distinct: true,
    };
    for profile in [
        crate::contract::PatchMergeImage {
            patch_size: 15,
            ..good
        },
        crate::contract::PatchMergeImage {
            min_pixels: 0,
            ..good
        },
        crate::contract::PatchMergeImage {
            max_pixels: 1024,
            ..good
        },
        crate::contract::PatchMergeImage {
            mean_is_finite: false,
            ..good
        },
        crate::contract::PatchMergeImage {
            std_is_positive: false,
            ..good
        },
        crate::contract::PatchMergeImage {
            tokens_are_distinct: false,
            ..good
        },
    ] {
        let image = crate::contract::ImageSettings {
            patch_merge: Some(profile),
            ..Default::default()
        };
        let err = validate_frontend_image(Some(image))
            .expect_err("upstream-invalid profile")
            .to_string();
        assert!(err.contains("invalid temporal patch-merge"), "{err}");
    }
}

#[test]
fn an_all_zero_declared_qwen_arm_is_refused_by_preflight() {
    let image = crate::contract::ImageSettings {
        qwen: Some(crate::contract::QwenImage::default()),
        ..Default::default()
    };
    let err = validate_frontend_image(Some(image))
        .expect_err("a declared zero arm must fail closed")
        .to_string();
    assert!(
        err.contains("invalid prepared Qwen image settings"),
        "{err}"
    );
}

#[test]
fn an_unknown_execution_graph_kind_is_refused() {
    let err = preflight_error(&Opts {
        exec_kind: Some("bogus"),
        ..Opts::good()
    });
    assert!(err.to_string().contains("unsupported kind"), "{err}");
}

#[test]
fn a_reserved_contract_graph_kind_is_refused() {
    let err = preflight_error(&Opts {
        contract_kind: Some(13),
        ..Opts::good()
    });
    assert!(matches!(
        &err,
        Error::Unsupported {
            feature: "graph-operation",
            ..
        }
    ));
    assert!(err.to_string().contains("supports 1-9, 12 and 14"), "{err}");
}

/// The Wave-7 refusal: `terminal_prefill8192 declares unsupported kind
/// "terminal_prefill"`. Upstream assigns the execution kind and
/// `GraphOperation` 14 (`TERMINAL_PREFILL`), so both catalogs must admit it.
#[test]
fn a_terminal_prefill_graph_is_admitted() {
    let (_dir, mut pkg) = open(&Opts {
        exec_kind: Some("terminal_prefill"),
        contract_kind: Some(crate::contract::TERMINAL_PREFILL),
        ..Opts::good()
    })
    .unwrap();
    authenticate(&mut pkg);
    pkg.metadata().unwrap().preflight().unwrap();
}

/// `TERMINAL_PREFILL` postdates the ABI-4 contract-2 pairing.
#[test]
fn a_terminal_prefill_graph_in_contract_2_is_refused() {
    let err = preflight_error(&Opts {
        abi: 4,
        contract: 2,
        exec_kind: Some("terminal_prefill"),
        contract_kind: Some(crate::contract::TERMINAL_PREFILL),
        ..Opts::good()
    });
    assert!(
        matches!(
            &err,
            Error::Unsupported {
                feature: "graph-operation",
                ..
            }
        ),
        "{err}"
    );
    assert!(err.to_string().contains("contract 2"), "{err}");
}

/// Field 10 is upstream's contract-4 minimum. Serving a contract-3 package
/// on 129 while it declares another value would ignore a signed field, so it
/// is refused.
#[test]
fn a_declared_terminal_prefill_minimum_is_refused() {
    let err = preflight_error(&Opts {
        exec_kind: Some("terminal_prefill"),
        contract_kind: Some(crate::contract::TERMINAL_PREFILL),
        contract_min_tokens: Some(129),
        ..Opts::good()
    });
    assert!(
        matches!(
            &err,
            Error::Unsupported {
                feature: "terminal-prefill-min-tokens",
                ..
            }
        ),
        "{err}"
    );
}

#[test]
fn payload2_is_detected_by_tensor_presence() {
    let (_dir, pkg) = open(&Opts::good()).unwrap();
    let meta = pkg.metadata().unwrap();
    assert!(meta.as_payload2().is_some());
    assert_eq!(meta.version(), 2);
    assert_eq!(meta.abi_version(), Some(5));
    assert_eq!(meta.contract_version(), Some(3));
    assert_eq!(meta.ranks(), 1);
    let p2 = meta.as_payload2().unwrap();
    assert_eq!(p2.execution_abi, 5);
    assert_eq!(p2.contract_version, 3);
    assert_eq!(p2.model_id, "test/model");
    assert_eq!(p2.pages, 8);
    assert_eq!(p2.state_rows, 3);
    assert_eq!(p2.snapshots, 1);
    assert_eq!(p2.page_tokens, 128);
    assert_eq!(p2.prefill_chunk_size, 4096);
    // The exact signed contract parses into the same graph run the tail scan
    // was built for.
    let contract = p2.model_contract().unwrap();
    assert_eq!(contract.version, 3);
    assert_eq!(contract.graphs.len(), 1);
    assert_eq!(contract.graphs[0].name, "decode");
    assert_eq!(contract.graphs[0].kind, 5);
    assert_eq!(contract.graphs[0].inputs.len(), 1);
    assert_eq!(contract.graphs[0].inputs[0].name, "frame_index");
}

#[test]
fn versions_are_refused_by_name() {
    let e = error(&Opts {
        envelope_version: 3,
        ..Opts::good()
    });
    assert!(matches!(
        &e,
        Error::Unsupported {
            feature: "payload-format",
            ..
        }
    ));
    assert!(e.to_string().contains('3'), "{e}");

    let e = error(&Opts {
        body_version: 4,
        ..Opts::good()
    });
    assert!(matches!(
        &e,
        Error::Unsupported {
            feature: "payload-format",
            ..
        }
    ));
    assert!(e.to_string().contains('4'), "{e}");

    let e = error(&Opts {
        locations_version: 7,
        ..Opts::good()
    });
    assert!(matches!(
        &e,
        Error::Unsupported {
            feature: "locations-format",
            ..
        }
    ));
    assert!(e.to_string().contains('7'), "{e}");
}

#[test]
fn runtime_sized_allocations_are_declared_planes() {
    let (_dir, pkg) = open(&Opts::good()).unwrap();
    let meta = pkg.metadata().unwrap();
    let p2 = meta.as_payload2().unwrap();
    assert_eq!(p2.state_rows, 3);
    assert_eq!(p2.pages, 8);
    let dir = meta.directory().unwrap();
    // Declared planes keep size 0 so ember's mapper sizes them from the
    // scheduler buffers; Sizing must not be multiplied into the mapping.
    for name in ["continuations", "kv-0"] {
        let plane = dir.device(name).unwrap();
        assert_eq!(plane.size, 0, "{name}");
        assert_eq!(plane.size2, 0, "{name}");
        assert_ne!(plane.va, 0, "{name}");
    }
    let scheduler = dir.scheduler.as_ref().unwrap();
    // The state_pool execution buffer wins (64 x 5), not unit*state_rows
    // (64 x 3) and not unit*maximum (64 x 40).
    assert_eq!(scheduler.state_pool_bytes, 64 * 5);
    assert_ne!(scheduler.state_pool_bytes, 64 * 3);
    assert_ne!(scheduler.state_pool_bytes, 64 * 40);
    let plan = crate::LoadPlan::build(&dir).unwrap();
    assert_eq!(plan.model_bytes, 16);
    for name in ["continuations", "kv-0"] {
        let allocation = plan.allocations.iter().find(|a| a.name == name).unwrap();
        assert_eq!(allocation.size, 0, "{name}");
        assert_ne!(allocation.va, 0, "{name}");
    }
}

/// The payload-2 adapter must not collapse an absent `Reference.offset`
/// into `Backing::Device{offset: 0}`. A `kv-*` allocation with
/// `nbytes == 0` is sized by its scheduler row through `arena_selector`;
/// with the old conversion that selector was `None`, so the runtime fell
/// back to the allocation's declared 2 MiB (or zero) and mapped the wrong
/// geometry. No `cache.kv-*` alias row exists here: the package's own row
/// is the only link.
#[test]
fn a_payload2_kv_selector_without_an_offset_keeps_its_arena_selector() {
    let (_dir, pkg) = open(&Opts {
        kv_plane: true,
        ..Opts::good()
    })
    .unwrap();
    let meta = pkg.metadata().unwrap();
    let dir = meta.directory().unwrap();
    let scheduler = dir.scheduler.as_ref().unwrap();
    let row = scheduler
        .buffers
        .iter()
        .find(|b| b.name == "cache.0.main_k_cache")
        .unwrap();
    assert!(
        matches!(&row.backing, Backing::Kv { selector } if selector == "kv-0-key"),
        "an absent offset on a kv-* name is a selector: {:?}",
        row.backing
    );
    assert!(
        !scheduler
            .buffers
            .iter()
            .any(|b| b.name.starts_with("cache.kv-")),
        "the fixture deliberately has no producer-side alias row"
    );

    let plan = crate::LoadPlan::build(&dir).unwrap();
    let binding = plan
        .buffers
        .iter()
        .find(|b| b.name == "cache.0.main_k_cache")
        .unwrap();
    assert_eq!(binding.arena_selector.as_deref(), Some("kv-0-key"));
    assert_eq!(binding.capacity, 4096);
    assert_eq!(binding.shape, vec![32, 128]);
    // The scheduler row, not the allocation's zero `nbytes`, is the
    // mapping geometry: 4 KiB with a 128 B page is 32 pages.
    assert_eq!(binding.capacity / binding.shape[0], 128);
    assert_eq!(
        plan.allocations
            .iter()
            .filter(|a| a.name == "kv-0-key")
            .count(),
        1
    );
    assert_eq!(
        plan.allocations
            .iter()
            .find(|a| a.name == "kv-0-key")
            .unwrap()
            .size,
        0
    );

    // A non-kv reference with an absent offset keeps the adapter's
    // historical `Device{offset: 0}` so `RequestFrame::address` still
    // resolves it; only a `kv-*` absent offset becomes a selector.
    let scheduler_frame = scheduler
        .buffers
        .iter()
        .find(|b| b.name == "frame_index")
        .unwrap();
    assert!(matches!(
        &scheduler_frame.backing,
        Backing::Device { device, offset: 0 } if device == "device-0"
    ));
    let frame = plan
        .buffers
        .iter()
        .find(|b| b.name == "frame_index")
        .unwrap();
    assert_eq!(frame.device.as_deref(), Some("device-0"));
    assert_eq!(frame.offset, Some(0));
    assert_eq!(frame.arena_selector, None);

    // The classifier itself: explicit zero is a device, absent is a
    // selector. This is the one rule both readers share.
    assert!(matches!(
        Backing::from_reference("kv-0-key".into(), Some(0), Vec::new()),
        Backing::Device { .. }
    ));
    assert!(matches!(
        Backing::from_reference("kv-0-key".into(), None, Vec::new()),
        Backing::Kv { .. }
    ));
    assert!(matches!(
        Backing::from_reference("device-0".into(), None, vec![7]),
        Backing::Other { name, extra } if name == "device-0" && extra == vec![7]
    ));
}

#[test]
fn initializers_are_grouped_in_destination_order() {
    let (_dir, mut pkg) = open(&Opts::good()).unwrap();
    authenticate(&mut pkg);
    let meta = pkg.metadata().unwrap();
    let dir = meta.directory().unwrap();
    let device = dir.device("device-0").unwrap();
    assert_eq!(device.size, 16);
    assert_eq!(
        device
            .extents
            .iter()
            .map(|e| (e.dst_offset, e.length))
            .collect::<Vec<_>>(),
        vec![(0, 4), (4, 4), (8, 4)]
    );
    let file = dir.file(&device.storage).unwrap().clone();
    assert_eq!(file.size, 12);
    drop(meta);
    let bytes = pkg.read_file(&dir, &file.name).unwrap();
    assert_eq!(bytes, b"AAAABBBBDDDD");
    // The load schedule reads that file sequentially.
    let plan = crate::LoadPlan::build(&dir).unwrap();
    let schedule = crate::LoadSchedule::build(&dir, &plan).unwrap();
    let steps: Vec<_> = schedule
        .steps
        .iter()
        .filter(|s| s.allocation == "device-0")
        .map(|s| (s.dst_offset, s.payload_offset))
        .collect();
    assert_eq!(
        steps,
        vec![(0, file.offset), (4, file.offset + 4), (8, file.offset + 8)]
    );
}

#[test]
fn stored_read_plan_coalesces_physical_neighbours_and_preserves_destinations() {
    let (_dir, mut pkg) = open(&Opts::good()).unwrap();
    authenticate(&mut pkg);
    let meta = pkg.metadata().unwrap();
    let rank = crate::rank::plan_rank(&meta, Some(0)).unwrap();
    let schedule = &rank.load.schedule;
    assert_eq!(schedule.bytes, 12);
    let p2 = pkg.payload2_shared().unwrap();
    // The fixture stores the three 4 B initializers at physical offsets
    // 0..4, 4..8 and 12..16 (destination order is 8, 0, 4). The first two
    // are adjacent; the four-byte gap to the third is larger than the
    // plan's default 15 % extra-byte cap, so it stays a separate run.
    let plan = p2.stored_read_plan(schedule).unwrap();
    assert_eq!(plan.logical_bytes, 12);
    assert_eq!(plan.runs.len(), 2, "{plan:?}");
    assert_eq!(plan.runs[0].bytes, 8);
    assert_eq!(plan.runs[1].bytes, 4);
    assert_eq!(
        plan.runs[0]
            .pieces
            .iter()
            .map(|piece| (piece.run_offset, piece.bytes))
            .collect::<Vec<_>>(),
        vec![(0, 4), (4, 4)]
    );
    assert_eq!(
        plan.runs[1]
            .pieces
            .iter()
            .map(|piece| (piece.run_offset, piece.bytes))
            .collect::<Vec<_>>(),
        vec![(0, 4)]
    );
    assert_eq!(plan.amplification(), 1.0);

    // A caller that allows the gap to be read merges the whole tensor.
    let merged = p2
        .stored_read_plan_with(
            schedule,
            crate::payload2::StoredReadPlanOptions {
                merge_gap: 4,
                max_extra_percent: 100,
            },
        )
        .unwrap();
    assert_eq!(merged.runs.len(), 1, "{merged:?}");
    assert_eq!(merged.stored_bytes, 16);
    assert!((merged.amplification() - 16.0 / 12.0).abs() < 1e-12);

    // The plan reads the same bytes the schedule named, into the same
    // destinations: run -> scatter -> [dst 0, dst 4, dst 8].
    let mut reader = p2.reader().unwrap();
    let mut uploaded = [0u8; 16];
    for run in &plan.runs {
        let mut bytes = vec![0u8; run.bytes as usize];
        reader
            .read_stored(&run.source, run.offset, &mut bytes)
            .unwrap();
        for piece in &run.pieces {
            let from = piece.run_offset as usize;
            let to = (piece.destination - 0x1000) as usize;
            uploaded[to..to + piece.bytes as usize]
                .copy_from_slice(&bytes[from..from + piece.bytes as usize]);
        }
    }
    assert_eq!(&uploaded[..12], b"AAAABBBBDDDD");
}

#[test]
fn a_two_rank_fixture_plans_each_rank_separately() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/abi5-ple-spec-tp2-prepared.safetensors"
    );
    let pkg = crate::Package::open(path).unwrap();
    // The fixture publisher profile's ed25519 public key.
    let publisher = [
        234u8, 74, 108, 99, 226, 156, 82, 10, 190, 245, 80, 123, 19, 46, 197, 249, 149, 71,
        118, 174, 190, 190, 123, 146, 66, 30, 234, 105, 20, 70, 210, 44,
    ];
    pkg.authenticate_payload2(&publisher).unwrap();
    let meta = pkg.metadata().unwrap();
    assert_eq!(meta.ranks(), 2);
    let p2 = pkg.payload2_shared().unwrap();
    let mut total = 0u64;
    for rank in 0..2 {
        let rank_plan = crate::rank::plan_rank(&meta, Some(rank)).unwrap();
        let plan = p2
            .stored_read_plan(&rank_plan.load.schedule)
            .unwrap_or_else(|error| panic!("rank {rank} plan: {error}"));
        assert_eq!(plan.logical_bytes, rank_plan.load.schedule.bytes);
        assert!(!plan.runs.is_empty(), "rank {rank} has no stored run");
        total += plan.logical_bytes;
    }
    assert!(total > 0, "the two-rank fixture stores no weight bytes");
}

#[test]
fn resources_are_decompressed_and_authenticated() {
    let fixture = fixture(&Opts::good());
    let plaintext = fixture.plaintext.clone();
    let (dir, path) = write(&fixture.bytes);
    let mut pkg = crate::Package::open(&path).unwrap();
    authenticate(&mut pkg);
    let meta = pkg.metadata().unwrap();
    let directory = meta.directory().unwrap();
    let module = &directory.modules[0];
    let file = directory.file(&module.cubin).unwrap().clone();
    assert_eq!(file.size, plaintext.len() as u64);
    drop(meta);
    let bytes = pkg.read_file(&directory, &file.name).unwrap();
    assert_eq!(bytes, plaintext);
    let _ = dir;
}

/// Real packages store thousands of module cubins as partial spans of one
/// shared payload, so `verify_resource_stored` asks for the whole-payload
/// digest once per module. The memo must hash it once per package: N spans
/// cost one whole-payload hash, not N.
#[test]
fn module_spans_hash_the_shared_payload_once() {
    const N: usize = 8;
    let fixture = fixture(&Opts {
        shared_module_spans: N,
        ..Opts::good()
    });
    let (_dir, path) = write(&fixture.bytes);
    let mut pkg = crate::Package::open(&path).unwrap();
    authenticate(&mut pkg);

    let p2 = pkg.payload2_shared().unwrap();
    let after_auth = p2.payload_digest_hashes();
    let directory = p2.directory_for_rank(0).unwrap();
    assert_eq!(directory.modules.len(), N);

    // The spans are genuinely partial: each stores one compressed frame,
    // never the whole signed descriptor, so each read consults the digest.
    let view = p2.rank_view(0).unwrap();
    let cubins: Vec<&Resource> = view
        .body
        .resources
        .iter()
        .filter(|resource| resource.kind == 1)
        .collect();
    assert_eq!(cubins.len(), N);
    for resource in cubins {
        let declared = view.descriptors[&resource.stored.payload_id];
        assert!(
            resource.stored.offset != 0 || resource.stored.nbytes != declared,
            "resource {} stores the whole {declared} B payload, not a span",
            resource.resource_id
        );
    }

    for (index, module) in directory.modules.iter().enumerate() {
        let file = directory.file(&module.cubin).unwrap();
        let (offset, size) = (file.offset, file.size);
        let plaintext = pkg.read_payload2_resource(offset, size).unwrap();
        assert_eq!(plaintext, fixture.module_plaintexts[index]);
    }
    // Reading every span reused the one verdict; nothing was re-hashed.
    assert_eq!(p2.payload_digest_hashes(), after_auth);
    assert_eq!(after_auth, 2, "weights + the shared module payload");
}

/// Four same-process rank threads read spans out of one payload during a
/// boot. The memo must let one of them hash it while the others wait, then
/// share the verdict: four callers, one hash, no deadlock.
#[test]
fn concurrent_payload_digest_checks_hash_once() {
    const THREADS: usize = 4;
    let (waiting, waits) = std::sync::mpsc::channel();
    let digests = PayloadDigests {
        on_wait: Some(waiting),
        ..PayloadDigests::default()
    };
    let key = (digest(7).to_vec(), 64u64);
    let hashes = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        digests
            .verify_once(key.clone(), true, || {
                hashes.fetch_add(1, Ordering::Relaxed);
                for _ in 1..THREADS {
                    scope.spawn(|| {
                        digests
                            .verify_once(key.clone(), true, || {
                                hashes.fetch_add(1, Ordering::Relaxed);
                                Ok(())
                            })
                            .unwrap();
                    });
                }
                // A spurious wake may report the same waiter twice. Keep the
                // owner in flight until each distinct reader has found it.
                let mut readers = HashSet::new();
                while readers.len() != THREADS - 1 {
                    readers.insert(
                        waits
                            .recv_timeout(Duration::from_secs(30))
                            .expect("a reader never reached the in-flight digest"),
                    );
                }
                Ok(())
            })
            .unwrap();
    });
    assert_eq!(hashes.load(Ordering::Relaxed), 1);
    assert_eq!(digests.hashes.load(Ordering::Relaxed), 1);
}

/// A foreground reader must not wait for the deferred pass's paced hash:
/// during boot the pass is held off before it can read and the reader
/// holds the shared I/O lease, so waiting there would deadlock the boot
/// that owns the hold. The reader hashes the payload itself instead (one
/// duplicate payload read, never one per span).
#[test]
fn a_foreground_reader_does_not_wait_for_a_paced_owner() {
    let (tx, progress) = std::sync::mpsc::channel();
    let digests = PayloadDigests {
        on_wait: Some(tx.clone()),
        ..PayloadDigests::default()
    };
    let key = (digest(8).to_vec(), 64u64);
    let hashes = AtomicUsize::new(0);
    let returned = AtomicBool::new(false);
    std::thread::scope(|scope| {
        digests
            .verify_once(key.clone(), false, || {
                hashes.fetch_add(1, Ordering::Relaxed);
                scope.spawn(|| {
                    digests
                        .verify_once(key.clone(), true, || {
                            hashes.fetch_add(1, Ordering::Relaxed);
                            Ok(())
                        })
                        .unwrap();
                    returned.store(true, Ordering::Release);
                    tx.send(std::thread::current().id()).unwrap();
                });
                // Either path signals: the reader returned, or it tried to
                // wait for this owner. No deadlock even on the latter path.
                progress
                    .recv_timeout(Duration::from_secs(30))
                    .expect("no reader progress");
                assert!(
                    returned.load(Ordering::Acquire),
                    "a foreground reader waited for a paced owner"
                );
                Ok(())
            })
            .unwrap();
    });
    assert_eq!(hashes.load(Ordering::Relaxed), 2);
    assert_eq!(digests.hashes.load(Ordering::Relaxed), 2);
}

/// A corrupt shared payload must fail admission before any module read and
/// stay unreadable afterwards.
#[test]
fn a_corrupt_shared_payload_is_refused_before_a_module_read() {
    const N: usize = 2;
    let fixture = fixture(&Opts {
        shared_module_spans: N,
        ..Opts::good()
    });
    let (_dir, path) = write(&fixture.bytes);
    // Corrupt a span the first module read does not touch. Its own chunk
    // digest still matches, so only the whole-payload digest can refuse
    // it: this exercises the memo's check, not the per-resource chunk
    // chain that runs first.
    flip_tensor_byte(&path, "payloads.1", fixture.module_frames[1].0 as u64);
    let mut pkg = crate::Package::open(&path).unwrap();
    let key = signing_key().verifying_key().to_bytes();
    let payload = pkg.payload2_shared().unwrap();
    // Park the deferred pass exactly as the boot does, so the first module
    // read is the one that proves the payload.
    let hold = payload.foreground_hold();
    pkg.admit_payload2(&key, AdmissionOptions::fast()).unwrap();
    let directory = payload.directory_for_rank(0).unwrap();
    let file = directory
        .file(&directory.modules[0].cubin)
        .unwrap()
        .clone();
    let err = pkg
        .read_payload2_resource(file.offset, file.size)
        .unwrap_err();
    assert!(
        err.to_string().contains("content verification failed"),
        "{err}"
    );
    // The failure is not memoized: the next read hashes and refuses again
    // instead of serving the corrupted payload.
    let again = pkg
        .read_payload2_resource(file.offset, file.size)
        .unwrap_err();
    assert!(
        again.to_string().contains("content verification failed"),
        "{again}"
    );
    drop(hold);
}

#[test]
fn decoded_length_is_validated() {
    let e = auth_error(&Opts {
        decoded_extra: 1,
        ..Opts::good()
    });
    assert!(e.to_string().contains("decodes to"), "{e}");
}

#[test]
fn a_bad_chunk_digest_is_refused() {
    let e = auth_error(&Opts {
        corrupt_chunk: true,
        ..Opts::good()
    });
    assert!(e.to_string().contains("chunk 0 sha256 mismatch"), "{e}");
}

#[test]
fn preflight_refuses_to_consume_an_unauthenticated_contract() {
    let (_dir, pkg) = open(&Opts::good()).unwrap();
    let error = pkg.metadata().unwrap().preflight().unwrap_err().to_string();
    assert!(error.contains("has not been authenticated"), "{error}");
}

#[test]
fn abi5_contract3_without_tuning_preflights() {
    let (_dir, mut pkg) = open(&Opts::good()).unwrap();
    authenticate(&mut pkg);
    let meta = pkg.metadata().unwrap();
    meta.preflight().unwrap();
    assert!(meta
        .directory()
        .unwrap()
        .scheduler
        .unwrap()
        .tuning_graphs
        .is_empty());
}

#[test]
fn derivations_are_refused_instead_of_ignored() {
    let err = auth_error(&Opts {
        derivations: true,
        ..Opts::good()
    });
    assert!(matches!(
        &err,
        Error::Unsupported {
            feature: "payload-derivations",
            ..
        }
    ));
    assert!(err.to_string().contains("verified derivation"), "{err}");
}

#[test]
fn relocations_are_refused_instead_of_copied_verbatim() {
    let err = auth_error(&Opts {
        relocation: true,
        ..Opts::good()
    });
    assert!(matches!(
        &err,
        Error::Unsupported {
            feature: "payload-relocations",
            ..
        }
    ));
    assert!(err.to_string().contains("validated relocation"), "{err}");
}

#[test]
fn abi5_requires_contract3() {
    let e = error(&Opts {
        abi: 5,
        contract: 2,
        ..Opts::good()
    });
    assert!(matches!(
        &e,
        Error::Unsupported {
            feature: "execution-contract-pair",
            ..
        }
    ));
    let text = e.to_string();
    assert!(
        text.contains("ABI 5") && text.contains("contract 2"),
        "{text}"
    );
}

#[test]
fn abi4_with_contract2_is_accepted() {
    let (_dir, mut pkg) = open(&Opts {
        abi: 4,
        contract: 2,
        ..Opts::good()
    })
    .unwrap();
    authenticate(&mut pkg);
    let meta = pkg.metadata().unwrap();
    meta.preflight().unwrap();
    // No referenced producer: a non-serving launcher boots it.
    meta.refuse_startup_tuning(0).unwrap();
    assert_eq!(meta.abi_version(), Some(4));
    assert_eq!(meta.contract_version(), Some(2));
}

#[test]
fn unknown_abi_is_refused_by_name() {
    let e = error(&Opts {
        abi: 7,
        ..Opts::good()
    });
    assert!(matches!(
        &e,
        Error::Unsupported {
            feature: "execution-abi",
            ..
        }
    ));
    assert!(e.to_string().contains("ABI 7"), "{e}");
}

#[test]
fn referenced_tuning_graphs_preflight_for_the_startup_pass() {
    let (_dir, mut pkg) = open(&Opts {
        tuning: true,
        ..Opts::good()
    })
    .unwrap();
    authenticate(&mut pkg);
    let meta = pkg.metadata().unwrap();
    let p2 = meta.as_payload2().unwrap();
    assert_eq!(p2.referenced_tuning_graphs(), vec!["tune0"]);
    // A referenced producer is a boot step (`serve` launches it), not a
    // preflight refusal; every non-serving launcher refuses it by name.
    meta.preflight()
        .expect("a referenced tuning graph preflights");
    let refused = meta.refuse_startup_tuning(0).unwrap_err();
    assert!(
        matches!(
            &refused,
            Error::Unsupported {
                feature: "tuning-graph",
                ..
            }
        ),
        "{refused}"
    );
    assert!(
        refused.to_string().contains("run only by ember serve"),
        "{refused}"
    );
    assert!(refused.to_string().contains("tune0"), "{refused}");
    let directory = p2.directory_for_rank(0).unwrap();
    let scheduler = directory.scheduler.as_ref().unwrap();
    let startup = scheduler.referenced_tuning_graphs();
    assert_eq!(startup.len(), 1);
    assert_eq!(startup[0].name, "tune0");
    assert!(scheduler
        .buffers
        .iter()
        .any(|buffer| buffer.name == startup[0].status_buffer));
}

#[test]
fn a_binding_must_name_its_producer() {
    let (_dir, mut pkg) = open(&Opts {
        tuning: true,
        producer_mismatch: true,
        ..Opts::good()
    })
    .unwrap();
    authenticate(&mut pkg);
    let e = pkg.metadata().unwrap().preflight().unwrap_err();
    assert!(e
        .to_string()
        .contains("tuned bindings must name their exact persistent output producer"));
}

#[test]
fn semantic_and_physical_bindings_must_match() {
    let (_dir, mut pkg) = open(&Opts {
        tuning: true,
        semantic_mismatch: true,
        ..Opts::good()
    })
    .unwrap();
    authenticate(&mut pkg);
    let e = pkg.metadata().unwrap().preflight().unwrap_err();
    assert!(e
        .to_string()
        .contains("semantic tuned bindings differ from the execution catalog"));
}

#[test]
fn no_tuning_producers_does_not_excuse_dangling_bindings_or_duplicate_buffers() {
    let (dir, pkg) = open(&Opts { tuning: true, ..Opts::good() }).unwrap();
    let p2 = pkg.payload2_shared().unwrap();
    let mut directory = p2.directory.clone();
    let mut contract = p2.contract.clone();
    directory.scheduler.as_mut().unwrap().tuning_graphs.clear();
    let refusal = |directory: &Directory, contract: &SemanticContract| {
        validate::validate_tuning(directory, contract).unwrap_err().to_string()
    };
    assert!(refusal(&directory, &contract).contains("exact persistent output producer"));

    directory.scheduler.as_mut().unwrap().graphs[0].tuned_bindings.clear();
    assert!(refusal(&directory, &contract).contains("semantic tuned bindings differ"));

    contract.graphs[0].tuned_bindings.clear();
    let buffers = &mut directory.scheduler.as_mut().unwrap().buffers;
    buffers.push(buffers[0].clone());
    assert!(refusal(&directory, &contract).contains("buffer names must be nonempty and unique"));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn module_globals_are_materialized() {
    let (_dir, mut pkg) = open(&Opts::good()).unwrap();
    authenticate(&mut pkg);
    let dir = pkg.metadata().unwrap().directory().unwrap();
    let module = &dir.modules[0];
    assert_eq!(module.name, "ember");
    assert_eq!(module.globals.len(), 2);
    let string = &module.globals[0];
    let pointer = &module.globals[1];
    assert_eq!(string.symbol, "_$_str");
    assert_eq!(string.size, 11);
    assert_eq!(pointer.symbol, "_$_ptr");
    assert_eq!(pointer.size, 8);
    assert_eq!(
        (string.file.as_str(), pointer.file.as_str()),
        ("global-0-0-_$_str", "global-0-1-_$_ptr")
    );
    assert_eq!(pkg.read_file(&dir, &string.file).unwrap(), b"AAAABBBBCCC");
    assert_eq!(pkg.read_file(&dir, &pointer.file).unwrap(), b"CCCCDDDD");

    let e = auth_error(&Opts {
        global_size_mismatch: true,
        ..Opts::good()
    });
    let text = e.to_string();
    assert!(text.contains("declares 9 B"), "{text}");
    assert!(text.contains("carries 8 B"), "{text}");
}

#[test]
fn parameter_widths_are_not_truncated() {
    let (_dir, pkg) = open(&Opts::good()).unwrap();
    let dir = pkg.metadata().unwrap().directory().unwrap();
    let row = &dir.catalog[0];
    assert_eq!(row.module, "ember");
    assert_eq!(row.function, "main_kernel");
    assert_eq!(row.kinds, vec![8, 8, 440, 4]);
    assert!(row.kinds.contains(&440));
}

#[test]
fn assets_are_served_with_a_digest_check() {
    let (_dir, mut pkg) = open(&Opts::good()).unwrap();
    authenticate(&mut pkg);
    assert_eq!(
        pkg.read_asset("tokenizer").unwrap(),
        b"{\"tokenizer\":true}"
    );
    assert!(pkg.read_asset("chat_template").is_err());
}

#[test]
fn reused_zstd_decoder_recovers_after_corrupt_and_overlong_frames() {
    let (_dir, mut pkg) = open(&Opts {
        shared_module_spans: 8,
        ..Opts::good()
    })
    .unwrap();
    authenticate(&mut pkg);
    let p2 = pkg.payload2_shared().unwrap();
    let mut sources = p2.new_sources().unwrap();
    let res_steps: Vec<MaterializeStep> = p2
        .steps
        .iter()
        .filter(|step| matches!(step.op, MaterializeOp::Resource(_)))
        .cloned()
        .collect();
    assert!(res_steps.len() >= 4);

    // 1. Decode valid resource 0 cleanly.
    let (res0, scope0) = p2
        .planned_resource(res_steps[0].offset, res_steps[0].size)
        .unwrap();
    let desc0 = p2.descriptors_for_scope(scope0).unwrap();
    let plain0 = sources
        .decompress_resource(res0, desc0, &p2.locations)
        .unwrap();
    assert_eq!(plain0.len() as u64, res0.decoded_nbytes);

    // 2. Feed an overlong-declaration mismatch on the same Sources instance.
    let mut bad_len = res0.clone();
    bad_len.decoded_nbytes = plain0.len().saturating_sub(1).max(1) as u64;
    let err = sources
        .decompress_resource(&bad_len, desc0, &p2.locations)
        .expect_err("overlong decoded frame must be refused");
    assert!(
        err.to_string().contains("decodes to") && err.to_string().contains("manifest declares"),
        "unexpected error: {err}"
    );

    // 3. Feed a truncated zstd frame through decode_resource_chunks directly on the same Sources.
    let mut truncated = res0.clone();
    truncated.stored.nbytes = truncated.stored.nbytes.saturating_sub(4).max(1);
    let trunc_err = sources
        .decode_resource_chunks(&truncated, desc0, &p2.locations, |_| Ok(()))
        .expect_err("truncated zstd frame must be refused");
    assert!(
        trunc_err.to_string().contains("does not decode"),
        "unexpected error: {trunc_err}"
    );

    // 4. Subsequent valid resources still decode byte-identically after errors.
    for step in &res_steps[1..4] {
        let (res, scope) = p2.planned_resource(step.offset, step.size).unwrap();
        let desc = p2.descriptors_for_scope(scope).unwrap();
        let plain = sources
            .decompress_resource(res, desc, &p2.locations)
            .unwrap();
        let expected = pkg.read_payload(step.offset, step.size).unwrap();
        assert_eq!(plain, expected);
    }
}

#[test]
fn single_pass_shared_module_spans_match_image_and_io_stats() {
    let (_dir, mut pkg) = open(&Opts {
        shared_module_spans: 16,
        ..Opts::good()
    })
    .unwrap();
    authenticate(&mut pkg);
    let p2 = pkg.payload2_shared().unwrap();
    let hashes_after_auth = p2.payload_digest_hashes();
    let mut reader = p2.reader().unwrap();
    let mut expected_requested = 0u64;
    for step in &p2.steps {
        if !matches!(step.op, MaterializeOp::Resource(_)) {
            continue;
        }
        let (res, _) = p2.planned_resource(step.offset, step.size).unwrap();
        expected_requested += res.stored.nbytes;
        let direct = reader.read_resource(step.offset, step.size).unwrap();
        let synthetic = pkg.read_payload(step.offset, step.size).unwrap();
        assert_eq!(direct, synthetic);
    }
    let stats = reader.io_stats();
    assert_eq!(stats.requested_bytes, expected_requested);
    assert!(stats.fetched_bytes >= stats.requested_bytes);
    assert_eq!(
        p2.payload_digest_hashes(),
        hashes_after_auth,
        "shared payload must not be re-hashed during resource reads"
    );
}

#[test]
fn poisoned_atomic_mirrors_verification_status() {
    let (_dir, mut pkg) = open(&Opts::good()).unwrap();
    authenticate(&mut pkg);
    let p2 = pkg.payload2_shared().unwrap();
    assert!(!p2.is_poisoned());
    assert_eq!(p2.poison_error(), None);
    p2.require_authenticated().unwrap();

    p2.poison("synthetic corruption".to_string());
    assert!(p2.is_poisoned());
    assert_eq!(p2.poison_error().as_deref(), Some("synthetic corruption"));
    assert!(!p2.is_authenticated());
    let err = p2.require_authenticated().unwrap_err();
    assert!(
        err.to_string().contains("synthetic corruption"),
        "unexpected error: {err}"
    );
}

#[test]
fn panicking_resource_verification_worker_is_refused_and_never_succeeds() {
    let (_dir, mut pkg) = open(&Opts {
        shared_module_spans: 4,
        ..Opts::good()
    })
    .unwrap();
    authenticate(&mut pkg);
    let p2 = pkg.payload2_shared().unwrap();
    let jobs: Vec<(StepScope, usize)> = p2
        .steps
        .iter()
        .filter_map(|step| match step.op {
            MaterializeOp::Resource(idx) => Some((step.scope, idx)),
            _ => None,
        })
        .collect();
    assert!(jobs.len() >= 2);
    let mut sources = p2.new_sources().unwrap();
    let err = p2
        .run_resource_workers(&mut sources, &jobs, 2, |reader, scope, idx| {
            if idx == jobs[jobs.len() - 1].1 {
                panic!("simulated worker panic");
            }
            let body = p2.body_for_scope(scope)?;
            let resource = &body.resources[idx];
            let desc = p2.descriptors_for_scope(scope)?;
            reader.verify_resource(resource, desc, &p2.locations)
        })
        .expect_err("a panicked resource verification worker must never return Ok(())");
    assert!(
        err.to_string().contains("panicked"),
        "expected panic refusal, got: {err}"
    );

    // Earlier-index deterministic failure still takes precedence over a later worker panic.
    let err_earliest = p2
        .run_resource_workers(&mut sources, &jobs, 2, |_reader, _scope, idx| {
            if idx == jobs[0].1 {
                return Err(Error::Crypto("earliest refusal".into()));
            }
            if idx == jobs[jobs.len() - 1].1 {
                panic!("simulated later worker panic");
            }
            Ok(())
        })
        .expect_err("earliest refusal must win");
    assert!(
        err_earliest.to_string().contains("earliest refusal"),
        "expected earliest refusal, got: {err_earliest}"
    );
}

#[test]
fn decode_resource_chunks_physical_eof_and_foreground_hold_match_streaming_contract() {
    let (_dir, mut pkg) = open(&Opts {
        shared_module_spans: 2,
        ..Opts::good()
    })
    .unwrap();
    authenticate(&mut pkg);
    let p2 = pkg.payload2_shared().unwrap();
    let res_step = p2
        .steps
        .iter()
        .find(|step| matches!(step.op, MaterializeOp::Resource(_)))
        .expect("resource step");
    let (res, scope) = p2.planned_resource(res_step.offset, res_step.size).unwrap();
    let desc = p2.descriptors_for_scope(scope).unwrap();

    // 1. Background decode_resource_chunks must wait behind a ForegroundHold.
    let (tx, event) = std::sync::mpsc::sync_channel(1);
    let mut pacing = VerifyPacing::with_rate(0);
    pacing.on_contention = Some(tx.clone());
    let pacing = Arc::new(pacing);
    let mut bg = Sources::new_background(
        &p2.primary,
        Arc::clone(&p2.primary_layout),
        Arc::clone(&pacing),
        Arc::clone(&p2.payload_digests),
        Arc::clone(&p2.location_index),
    )
    .unwrap();
    let hold = pacing.enter();
    let decoded_flag = Arc::new(AtomicBool::new(false));
    let decoded_clone = Arc::clone(&decoded_flag);
    let res_owned = res.clone();
    let desc_owned = desc.clone();
    let locs_owned = p2.locations.clone();
    let worker = std::thread::spawn(move || {
        bg.decode_resource_chunks(&res_owned, &desc_owned, &locs_owned, |_| Ok(()))
            .unwrap();
        decoded_clone.store(true, Ordering::SeqCst);
        let _ = tx.try_send(());
    });
    // Both contention and completion wake the observer. Only the former
    // may happen while the foreground lease is held.
    event
        .recv_timeout(Duration::from_secs(30))
        .expect("no decoder progress");
    assert!(
        !decoded_flag.load(Ordering::SeqCst),
        "small-resource decode_resource_chunks must not bypass ForegroundHold"
    );
    drop(hold);
    worker.join().unwrap();
    assert!(decoded_flag.load(Ordering::SeqCst));

    // 2. Physical EOF mid-resource wraps as Container("... does not decode: incomplete frame").
    let mut sources = p2.new_sources().unwrap();
    let file_len = std::fs::metadata(&p2.primary).unwrap().len();
    let loc = p2.find_location(&res.stored.payload_id).unwrap();
    let (tensor_abs, _) = p2.primary_layout.tensor_abs(&loc.tensor).unwrap();
    let start_abs = tensor_abs + res.stored.offset;
    assert!(start_abs + 4 < file_len);
    std::fs::OpenOptions::new()
        .write(true)
        .open(&p2.primary)
        .unwrap()
        .set_len(start_abs + 4)
        .unwrap();
    let err = sources
        .decode_resource_chunks(res, desc, &p2.locations, |_| Ok(()))
        .expect_err("physical EOF mid-resource must be refused");
    assert!(
        matches!(&err, Error::Container(msg) if msg.contains("does not decode: incomplete frame")),
        "expected Container incomplete frame error, got: {err:?}"
    );
}

#[test]
fn multi_chunk_resource_bad_first_chunk_stops_before_reading_second_chunk() {
    let (dir, _pkg) = open(&Opts::good()).unwrap();

    // Build a synthetic 2-chunk (5 MiB) compressed span inside a temp safetensors container.
    let total_len: usize = MAX_CHUNK + 64 * 1024;
    let payload_bytes = vec![0x5Au8; total_len];
    let payload_id = sha256(&payload_bytes).to_vec();
    let path = dir.join("two_chunk.safetensors");
    let header_json = format!(
        "{{\"blob\":{{\"dtype\":\"U8\",\"shape\":[{total_len}],\"data_offsets\":[0,{total_len}]}}}}"
    );
    let mut raw = Vec::with_capacity(8 + header_json.len() + total_len);
    raw.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
    raw.extend_from_slice(header_json.as_bytes());
    raw.extend_from_slice(&payload_bytes);
    std::fs::write(&path, &raw).unwrap();

    let mut sources = Sources::new(&path).unwrap();
    let mut descriptors = BTreeMap::new();
    descriptors.insert(payload_id.clone(), total_len as u64);
    let locations = vec![Location {
        id: payload_id.clone(),
        file: String::new(),
        tensor: "blob".to_string(),
    }];
    let bad_chunk0_digest = [0xFFu8; 32];
    let chunk1_digest = sha256(&payload_bytes[MAX_CHUNK..]);
    let resource = Resource {
        resource_id: 99,
        kind: 1,
        decoded_nbytes: 16,
        chunk_nbytes: MAX_CHUNK as u32,
        stored: PayloadSlice {
            payload_id,
            offset: 0,
            nbytes: total_len as u64,
        },
        chunk_sha256: vec![bad_chunk0_digest, chunk1_digest],
    };
    let err = sources
        .verify_resource(&resource, &descriptors, &locations)
        .expect_err("corrupt chunk 0 must be refused");
    assert!(
        err.to_string().contains("chunk 0 sha256 mismatch"),
        "unexpected error: {err}"
    );
    assert_eq!(
        sources.io_stats().requested,
        MAX_CHUNK as u64,
        "must stop after authenticating chunk 0 without reading chunk 1"
    );
    let _ = std::fs::remove_file(&path);
}

#[test]
fn corrupt_checksum_overlong_frame_reports_decode_error_before_length_error() {
    // A 5,000-byte single zstd frame with content checksum enabled, flipped checksum byte,
    // and manifest declaring 4,096 B: with a 1 MiB output buffer (matching streaming zstd),
    // checksum verification fails before the overlength check triggers.
    let (dir, _pkg) = open(&Opts::good()).unwrap();
    let plain = vec![0x42u8; 5_000];
    let mut encoder = zstd::stream::write::Encoder::new(Vec::new(), 1).unwrap();
    encoder.include_checksum(true).unwrap();
    encoder
        .set_pledged_src_size(Some(plain.len() as u64))
        .unwrap();
    std::io::Write::write_all(&mut encoder, &plain).unwrap();
    let mut frame = encoder.finish().unwrap();
    let last = frame.len() - 1;
    frame[last] ^= 0x01;

    let payload_id = sha256(&frame).to_vec();
    let path = dir.join("bad_cksum.safetensors");
    let header_json = format!(
        "{{\"blob\":{{\"dtype\":\"U8\",\"shape\":[{}],\"data_offsets\":[0,{}]}}}}",
        frame.len(),
        frame.len()
    );
    let mut raw = Vec::with_capacity(8 + header_json.len() + frame.len());
    raw.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
    raw.extend_from_slice(header_json.as_bytes());
    raw.extend_from_slice(&frame);
    std::fs::write(&path, &raw).unwrap();

    let mut sources = Sources::new(&path).unwrap();
    let mut descriptors = BTreeMap::new();
    descriptors.insert(payload_id.clone(), frame.len() as u64);
    let locations = vec![Location {
        id: payload_id.clone(),
        file: String::new(),
        tensor: "blob".to_string(),
    }];
    let resource = Resource {
        resource_id: 100,
        kind: 1,
        decoded_nbytes: 4_096,
        chunk_nbytes: MAX_CHUNK as u32,
        stored: PayloadSlice {
            payload_id,
            offset: 0,
            nbytes: frame.len() as u64,
        },
        chunk_sha256: vec![sha256(&frame)],
    };
    let err = sources
        .decode_resource_chunks(&resource, &descriptors, &locations, |_| Ok(()))
        .expect_err("corrupt checksum frame must be refused");
    assert!(
        err.to_string().contains("does not decode:"),
        "expected zstd checksum decode error before overlength error, got: {err}"
    );
    let _ = std::fs::remove_file(&path);
}

#[test]
fn stored_read_plan_coalesces_repeated_step_slices_and_direct_read_matches() {
    let (_dir, mut pkg) = open(&Opts::good()).unwrap();
    authenticate(&mut pkg);
    let p2 = pkg.payload2_shared().unwrap();
    let step = p2
        .steps
        .iter()
        .find(|step| matches!(step.op, MaterializeOp::Slice(_)) && step.size >= 4)
        .cloned()
        .expect("fixture has a stored slice >= 4 B");
    let q1 = step.size / 4;
    let mid = step.size / 2;
    let q3 = (step.size * 3) / 4;
    let ranges = [
        (mid, q3 - mid),
        (0, q1),
        (q3, step.size - q3),
        (q1, mid - q1),
    ];
    let schedule = crate::LoadSchedule {
        bytes: step.size,
        steps: ranges
            .iter()
            .map(|&(rel, len)| crate::UploadStep {
                allocation: "weights".to_string(),
                storage: "storage-0.bin".to_string(),
                va: 0x1000_0000,
                dst_offset: rel,
                payload_offset: step.offset + rel,
                len,
            })
            .collect(),
        empty_allocations: 0,
    };
    let plan = p2.stored_read_plan(&schedule).unwrap();
    assert_eq!(plan.logical_bytes, step.size);
    assert_eq!(
        plan.runs.len(),
        1,
        "contiguous sub-slices coalesce into 1 run"
    );
    assert_eq!(plan.runs[0].bytes, step.size);
    let piece_offsets: Vec<u64> = plan.runs[0].pieces.iter().map(|p| p.run_offset).collect();
    assert_eq!(piece_offsets, vec![0, q1, mid, q3]);

    // Single-step fast path of `read_direct_into` matches the synthetic payload.
    let mut direct = vec![0u8; (q3 - q1) as usize];
    assert!(p2.read_direct_into(step.offset + q1, &mut direct).unwrap());
    let expected = pkg.read_payload(step.offset + q1, q3 - q1).unwrap();
    assert_eq!(direct, expected);
}
