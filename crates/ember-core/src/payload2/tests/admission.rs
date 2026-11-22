//! Admission, receipts, direct reads and preflight tests.

use super::*;

#[test]
fn a_valid_payload2_package_verifies_for_serving() {
    let (_dir, mut pkg) = open(&Opts::good()).unwrap();
    let key = signing_key().verifying_key().to_bytes();
    assert_eq!(pkg.verify_signatures(&key).unwrap(), 3);
    pkg.verify_serving(&key).unwrap();
    let dir = pkg.metadata().unwrap().directory().unwrap();
    let plan = crate::LoadPlan::build(&dir).unwrap();
    assert!(plan.violations.is_empty(), "{:?}", plan.violations);
    let schedule = crate::LoadSchedule::build(&dir, &plan).unwrap();
    assert_eq!(schedule.bytes, 12);
}

#[test]
fn a_tampered_payload2_body_is_refused_with_a_signature_error() {
    let mut fixture = fixture(&Opts::good());
    // "test/model" is the package body's model identity; it appears first
    // in the container, inside the signed `PackageBody`.
    let needle = b"test/model";
    let at = fixture
        .bytes
        .windows(needle.len())
        .position(|w| w == needle)
        .unwrap();
    fixture.bytes[at] = b'Z';
    let (_dir, path) = write(&fixture.bytes);
    let mut pkg = crate::Package::open(&path).unwrap();
    let err = pkg
        .verify_serving(&signing_key().verifying_key().to_bytes())
        .unwrap_err();
    assert!(matches!(err, Error::Crypto(_)), "{err:?}");
    assert!(err.to_string().contains("payload-format-2"), "{err}");
}

#[test]
fn a_parallel_payload_pass_refuses_a_tampered_payload_by_name() {
    const N: usize = 4;
    const WEIGHT: usize = 64 * 1024;
    let fixture = fixture(&Opts {
        weight_payloads: N,
        weights_bytes: WEIGHT,
        ..Opts::good()
    });
    let (_dir, path) = write(&fixture.bytes);
    // The fourth payload is the tampered one; the first three must not hide
    // it. Its descriptor id is the SHA-256 of the untampered bytes.
    let mut expected = vec![0x5A; WEIGHT];
    expected[0] = (N - 1) as u8;
    let tampered_id = hex::encode(sha256(&expected));
    flip_tensor_byte(&path, &format!("weights.{}", N - 1), 7);
    let pkg = crate::Package::open(&path).unwrap();
    let p2 = pkg.payload2_shared().unwrap();
    p2.set_payload_hash_workers(N);
    let key = signing_key().verifying_key().to_bytes();
    let error = pkg
        .admit_payload2(&key, AdmissionOptions::paranoid())
        .unwrap_err();
    let text = error.to_string();
    assert!(
        text.contains("content verification failed"),
        "the parallel pass must refuse the corrupted byte: {text}"
    );
    assert!(
        text.contains(&tampered_id),
        "the refusal must name the payload whose bytes changed: {text}"
    );
    assert!(!p2.is_authenticated());
}

#[test]
fn a_parallel_payload_pass_hashes_each_payload_once() {
    const N: usize = 4;
    const WEIGHT: usize = 64 * 1024;
    let fixture = fixture(&Opts {
        weight_payloads: N,
        weights_bytes: WEIGHT,
        ..Opts::good()
    });
    let (dir, path) = write(&fixture.bytes);
    let pkg = crate::Package::open(&path).unwrap();
    let p2 = pkg.payload2_shared().unwrap();
    p2.set_payload_hash_workers(N);
    let key = signing_key().verifying_key().to_bytes();
    pkg.admit_payload2(&key, AdmissionOptions::paranoid())
        .unwrap();
    assert_eq!(p2.verification_status(), VerificationStatus::Verified);
    assert_eq!(
        p2.payload_digest_hashes(),
        N,
        "one whole-payload hash per signed descriptor"
    );
    assert!(
        p2.full_pass_bytes() >= (N * WEIGHT) as u64,
        "the pass must actually stream the weights: {} B",
        p2.full_pass_bytes()
    );
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn a_v21_full_pass_reuses_the_already_hashed_whole_payload() {
    const N: usize = 4;
    const WEIGHT: usize = 256 * 1024;
    let built = fixture(&Opts {
        weight_payloads: N,
        weights_bytes: WEIGHT,
        ..Opts::good()
    });
    let bytes = declare_v21(&built.bytes);
    let (dir, path) = write(&bytes);
    let pkg = crate::Package::open(&path).unwrap();
    let p2 = pkg.payload2_shared().unwrap();
    p2.set_payload_hash_workers(N);
    let report = pkg
        .admit_payload2(&builder_publisher_key(), AdmissionOptions::paranoid())
        .unwrap();
    let weights = (N * WEIGHT) as u64;
    assert_eq!(p2.payload_digest_hashes(), N, "one hash per payload");
    assert!(
        report.bytes_hashed >= weights,
        "the stored-byte pass must stream the weights: {} B",
        report.bytes_hashed
    );
    assert!(
        report.bytes_hashed < weights + weights / 2,
        "the v2.1 full pass streamed {} B for {weights} B of weights; the \
         whole-payload digest must not be read twice",
        report.bytes_hashed
    );
    assert_eq!(p2.verification_status(), VerificationStatus::Verified);
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn a_tampered_payload2_weight_byte_is_refused() {
    let mut fixture = fixture(&Opts::good());
    let needle = b"AAAABBBBCCCCDDDD";
    let at = fixture
        .bytes
        .windows(needle.len())
        .position(|w| w == needle)
        .unwrap();
    fixture.bytes[at] = b'Z';
    let (_dir, path) = write(&fixture.bytes);
    let mut pkg = crate::Package::open(&path).expect("parsing must not materialize");
    let err = pkg
        .verify_serving(&signing_key().verifying_key().to_bytes())
        .unwrap_err();
    assert!(matches!(err, Error::Crypto(_)), "{err:?}");
    assert!(
        err.to_string().contains("content verification failed"),
        "{err}"
    );
    assert!(!pkg.payload2_shared().unwrap().is_authenticated());
}

#[test]
fn fast_admission_does_not_read_a_weight_and_background_verification_poisons_it() {
    let fixture = fixture(&Opts::good());
    let (_dir, path) = write(&fixture.bytes);
    // Flip a weight byte *after* the signed package is on disk. The
    // signature chain still verifies: it binds descriptors and content-id,
    // not the weight bytes themselves.
    flip_tensor_byte(&path, "weights.0", 0);
    let mut pkg = crate::Package::open(&path).expect("tampered weights still parse");
    let key = signing_key().verifying_key().to_bytes();
    let report = pkg
        .admit_payload2(&key, AdmissionOptions::fast())
        .expect("signature-gated admission must not hash the tampered weight");
    assert_eq!(report.mode, AdmissionMode::Fast);
    assert!(report.deferred, "{report:?}");
    assert_eq!(report.receipts, ReceiptStatus::Disabled);
    let p2 = pkg.payload2_shared().unwrap();
    assert!(p2.is_authenticated(), "the world admitted on signatures");
    let error = assert_poisoned(p2.wait_for_verification(Duration::from_secs(20)));
    assert!(error.contains("content verification failed"), "{error}");
    assert!(p2.is_poisoned());
    assert!(!p2.is_authenticated());
    let read_error = pkg.read_payload(0, 4).unwrap_err();
    assert!(matches!(read_error, Error::Admission(_)), "{read_error:?}");
    assert!(read_error.to_string().contains("poisoned"), "{read_error}");
}

#[test]
fn paranoid_admission_refuses_a_tampered_weight_before_boot() {
    let fixture = fixture(&Opts::good());
    let (_dir, path) = write(&fixture.bytes);
    flip_tensor_byte(&path, "weights.0", 1);
    let pkg = crate::Package::open(&path).unwrap();
    let key = signing_key().verifying_key().to_bytes();
    let error = pkg
        .admit_payload2(&key, AdmissionOptions::paranoid())
        .unwrap_err();
    assert!(matches!(error, Error::Crypto(_)), "{error:?}");
    assert!(
        error.to_string().contains("content verification failed"),
        "{error}"
    );
    let p2 = pkg.payload2_shared().unwrap();
    assert!(!p2.is_authenticated());
    assert_eq!(p2.verification_status(), VerificationStatus::NotAdmitted);
}

#[test]
fn a_cold_receipt_becomes_warm_and_skips_the_background_pass() {
    let fixture = fixture(&Opts::good());
    let (dir, path) = write(&fixture.bytes);
    let receipts = dir.join("receipts.json");
    let key = signing_key().verifying_key().to_bytes();

    let pkg = crate::Package::open(&path).unwrap();
    let cold = pkg
        .admit_payload2(&key, AdmissionOptions::fast_with_receipts(&receipts))
        .unwrap();
    assert_eq!(cold.receipts, ReceiptStatus::Cold);
    assert!(cold.deferred);
    let p2 = pkg.payload2_shared().unwrap();
    assert_eq!(
        p2.wait_for_verification(Duration::from_secs(20)),
        VerificationStatus::Verified
    );
    assert!(receipts.exists(), "a verified boot writes its receipt");
    drop(pkg);

    let pkg = crate::Package::open(&path).unwrap();
    let warm = pkg
        .admit_payload2(&key, AdmissionOptions::fast_with_receipts(&receipts))
        .unwrap();
    assert_eq!(warm.receipts, ReceiptStatus::Warm, "{warm:?}");
    assert!(!warm.deferred, "a warm receipt starts no background pass");
    assert!(warm.verified);
    let p2 = pkg.payload2_shared().unwrap();
    assert_eq!(p2.verification_status(), VerificationStatus::Cached);
    assert_eq!(
        p2.wait_for_verification(Duration::ZERO),
        VerificationStatus::Cached
    );
}

#[test]
fn an_install_seal_skips_the_next_cold_background_pass() {
    let fixture = fixture(&Opts::good());
    let (dir, path) = write(&fixture.bytes);
    let receipts = dir.join("receipts.json");
    let key = signing_key().verifying_key().to_bytes();

    let pkg = crate::Package::open(&path).unwrap();
    let bodies = pkg.seal_payload2(&key, &receipts).unwrap();
    assert!(bodies >= 1);
    let p2 = pkg.payload2_shared().unwrap();
    assert_eq!(p2.verification_status(), VerificationStatus::Verified);
    assert!(p2.is_fully_verified());
    let book: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&receipts).unwrap()).unwrap();
    let entry = &book["packages"]
        .as_object()
        .unwrap()
        .values()
        .next()
        .unwrap();
    assert_eq!(entry["sealed"], true);
    drop(pkg);

    // The first serving boot sees the sealed receipt and starts no byte
    // pass; this is the install-time skip the ticket asks for.
    let pkg = crate::Package::open(&path).unwrap();
    let report = pkg
        .admit_payload2(&key, AdmissionOptions::fast_with_receipts(&receipts))
        .unwrap();
    assert_eq!(report.receipts, ReceiptStatus::Sealed, "{report:?}");
    assert!(!report.deferred);
    assert!(report.verified);
    assert_eq!(
        pkg.payload2_shared().unwrap().verification_status(),
        VerificationStatus::Cached
    );
}

#[test]
fn readonly_admission_uses_a_sealed_receipt_without_hashing() {
    let fixture = fixture(&Opts::good());
    let (dir, path) = write(&fixture.bytes);
    let receipts = dir.join("receipts.json");
    let key = signing_key().verifying_key().to_bytes();

    let pkg = crate::Package::open(&path).unwrap();
    pkg.seal_payload2(&key, &receipts).unwrap();
    drop(pkg);

    let pkg = crate::Package::open(&path).unwrap();
    let report = pkg
        .admit_payload2(&key, AdmissionOptions::readonly(Some(receipts.clone())))
        .unwrap();
    assert_eq!(report.receipts, ReceiptStatus::Sealed, "{report:?}");
    assert!(!report.deferred, "{report:?}");
    assert!(report.verified, "{report:?}");
    assert_eq!(report.bytes_hashed, 0, "{report:?}");
    let p2 = pkg.payload2_shared().unwrap();
    assert_eq!(p2.verification_status(), VerificationStatus::Cached);
    assert!(p2.is_fully_verified());
}

#[test]
fn readonly_admission_without_a_receipt_runs_the_full_pass() {
    let fixture = fixture(&Opts::good());
    let (dir, path) = write(&fixture.bytes);
    let receipts = dir.join("receipts.json");
    assert!(!receipts.exists(), "the receipt path starts absent");
    let key = signing_key().verifying_key().to_bytes();

    let pkg = crate::Package::open(&path).unwrap();
    let report = pkg
        .admit_payload2(&key, AdmissionOptions::readonly(Some(receipts.clone())))
        .unwrap();
    assert!(
        matches!(
            report.receipts,
            ReceiptStatus::Written { invalidated: None }
        ),
        "{report:?}"
    );
    assert!(!report.deferred, "{report:?}");
    assert!(report.verified, "{report:?}");
    assert!(report.bytes_hashed > 0, "{report:?}");
    let p2 = pkg.payload2_shared().unwrap();
    assert_eq!(p2.verification_status(), VerificationStatus::Verified);
    assert!(p2.is_fully_verified());
    assert_eq!(report.bytes_hashed, p2.full_pass_bytes());
    assert!(
        receipts.exists(),
        "a completed read-only pass writes the receipt the next reader uses"
    );
    drop(pkg);

    // The same process re-opened next pays nothing: the receipt is warm.
    let pkg = crate::Package::open(&path).unwrap();
    let warm = pkg
        .admit_payload2(&key, AdmissionOptions::readonly(Some(receipts.clone())))
        .unwrap();
    assert_eq!(warm.receipts, ReceiptStatus::Warm, "{warm:?}");
    assert_eq!(warm.bytes_hashed, 0, "{warm:?}");
    assert!(warm.verified, "{warm:?}");
    assert_eq!(
        pkg.payload2_shared().unwrap().verification_status(),
        VerificationStatus::Cached
    );
}

#[test]
fn readonly_admission_reuses_a_same_content_receipt_under_another_package_id() {
    let key = authenticity_key();
    let (dir, path) = write(&fixture_package("content-id-v2"));
    let receipts = dir.join("receipts.json");

    let pkg = crate::Package::open(&path).unwrap();
    pkg.seal_payload2(&key, &receipts).unwrap();
    drop(pkg);

    // A re-signed or re-cut package keeps the signed content identity. The
    // package-id key no longer matches, but the content id, signer and every
    // span stamp do, so the byte proof still applies.
    let mut book: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&receipts).unwrap()).unwrap();
    let existing = book["packages"]
        .as_object()
        .unwrap()
        .keys()
        .next()
        .unwrap()
        .clone();
    let signer = existing.split(':').nth(1).unwrap().to_owned();
    let entry = book["packages"][existing.as_str()].clone();
    let mut packages = serde_json::Map::new();
    packages.insert(format!("{}:{signer}", "ab".repeat(32)), entry);
    book["packages"] = serde_json::Value::Object(packages);
    std::fs::write(&receipts, serde_json::to_vec(&book).unwrap()).unwrap();

    let pkg = crate::Package::open(&path).unwrap();
    let report = pkg
        .admit_payload2(&key, AdmissionOptions::readonly(Some(receipts.clone())))
        .unwrap();
    assert!(report.receipts == ReceiptStatus::Sealed, "{report:?}");
    assert_eq!(report.bytes_hashed, 0, "{report:?}");
    assert_eq!(
        pkg.payload2_shared().unwrap().verification_status(),
        VerificationStatus::Cached
    );
}

#[test]
fn readonly_admission_refuses_a_receipt_for_another_content_id() {
    // Both fixtures are signed by the same key. The v2.1 fixture declares a
    // different content id, so the v2 receipt must not prove it.
    let key = authenticity_key();
    let first = fixture_package("content-id-v2");
    let second = fixture_package("content-id-v21");
    let (dir, path) = write(&first);
    let receipts = dir.join("receipts.json");
    let pkg = crate::Package::open(&path).unwrap();
    pkg.seal_payload2(&key, &receipts).unwrap();
    drop(pkg);

    let (_dir2, path2) = write(&second);
    let pkg = crate::Package::open(&path2).unwrap();
    let report = pkg
        .admit_payload2(&key, AdmissionOptions::readonly(Some(receipts.clone())))
        .unwrap();
    assert!(
        !matches!(report.receipts, ReceiptStatus::Warm | ReceiptStatus::Sealed),
        "a receipt for another content id must not prove this package: {report:?}"
    );
    assert_eq!(
        pkg.payload2_shared().unwrap().verification_status(),
        VerificationStatus::Declared,
        "the v2.1 table is the proof this package needs"
    );
}

#[test]
fn readonly_admission_runs_the_full_pass_when_paranoid() {
    let fixture = fixture(&Opts::good());
    let (dir, path) = write(&fixture.bytes);
    let receipts = dir.join("receipts.json");
    let key = signing_key().verifying_key().to_bytes();

    let pkg = crate::Package::open(&path).unwrap();
    pkg.seal_payload2(&key, &receipts).unwrap();
    drop(pkg);

    let pkg = crate::Package::open(&path).unwrap();
    let report = pkg
        .admit_payload2(&key, AdmissionOptions::for_serve(true, Some(receipts)))
        .unwrap();
    assert_eq!(report.mode, AdmissionMode::Paranoid, "{report:?}");
    assert_eq!(
        report.receipts,
        ReceiptStatus::Disabled,
        "paranoid admission never consults a receipt: {report:?}"
    );
    assert!(report.bytes_hashed > 0, "{report:?}");
    assert_eq!(
        pkg.payload2_shared().unwrap().verification_status(),
        VerificationStatus::Verified
    );
}

#[test]
fn readonly_admission_refuses_a_tampered_package() {
    let fixture = fixture(&Opts::good());
    let (dir, path) = write(&fixture.bytes);
    let receipts = dir.join("receipts.json");
    let key = signing_key().verifying_key().to_bytes();

    let pkg = crate::Package::open(&path).unwrap();
    pkg.seal_payload2(&key, &receipts).unwrap();
    drop(pkg);

    flip_tensor_byte(&path, "weights.0", 4);
    let pkg = crate::Package::open(&path).unwrap();
    let error = pkg
        .admit_payload2(&key, AdmissionOptions::readonly(Some(receipts)))
        .unwrap_err();
    assert!(matches!(error, Error::Crypto(_)), "{error:?}");
    let p2 = pkg.payload2_shared().unwrap();
    assert_eq!(
        p2.verification_status(),
        VerificationStatus::NotAdmitted,
        "a stale receipt must never be trusted, even when its content check fails"
    );
    assert!(!p2.is_fully_verified());
    assert_ne!(p2.verification_status(), VerificationStatus::Cached);
}

#[test]
fn a_changed_weight_invalidates_the_receipt_and_poisons_the_world() {
    let fixture = fixture(&Opts::good());
    let (dir, path) = write(&fixture.bytes);
    let receipts = dir.join("receipts.json");
    let key = signing_key().verifying_key().to_bytes();
    let pkg = crate::Package::open(&path).unwrap();
    pkg.admit_payload2(&key, AdmissionOptions::fast_with_receipts(&receipts))
        .unwrap();
    let p2 = pkg.payload2_shared().unwrap();
    assert_eq!(
        p2.wait_for_verification(Duration::from_secs(20)),
        VerificationStatus::Verified
    );
    drop(pkg);

    flip_tensor_byte(&path, "weights.0", 2);
    let pkg = crate::Package::open(&path).unwrap();
    let report = pkg
        .admit_payload2(&key, AdmissionOptions::fast_with_receipts(&receipts))
        .unwrap();
    match &report.receipts {
        ReceiptStatus::Invalid(reason) => {
            assert!(reason.contains("changed"), "{reason}");
        }
        other => panic!("expected an invalidated receipt, got {other:?}"),
    }
    assert!(report.deferred);
    let p2 = pkg.payload2_shared().unwrap();
    let error = assert_poisoned(p2.wait_for_verification(Duration::from_secs(20)));
    assert!(error.contains("content verification failed"), "{error}");
    let cached: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&receipts).unwrap()).unwrap();
    assert!(cached["packages"].as_object().unwrap().is_empty());
}

#[test]
fn a_weight_change_after_a_warm_boot_poisons_the_next_read() {
    let fixture = fixture(&Opts::good());
    let (dir, path) = write(&fixture.bytes);
    let receipts = dir.join("receipts.json");
    let key = signing_key().verifying_key().to_bytes();
    let pkg = crate::Package::open(&path).unwrap();
    pkg.admit_payload2(&key, AdmissionOptions::fast_with_receipts(&receipts))
        .unwrap();
    assert_eq!(
        pkg.payload2_shared()
            .unwrap()
            .wait_for_verification(Duration::from_secs(20)),
        VerificationStatus::Verified
    );
    drop(pkg);

    let mut pkg = crate::Package::open(&path).unwrap();
    let warm = pkg
        .admit_payload2(&key, AdmissionOptions::fast_with_receipts(&receipts))
        .unwrap();
    assert_eq!(warm.receipts, ReceiptStatus::Warm);
    let p2 = pkg.payload2_shared().unwrap();
    let step = p2
        .steps
        .iter()
        .find(|step| matches!(step.op, MaterializeOp::Slice(_)))
        .cloned()
        .unwrap();
    // The package was already admitted warm; change its bytes behind the
    // cache and read. The on-fault stamp check must poison, not serve.
    flip_tensor_byte(&path, "weights.0", 3);
    let error = pkg.read_payload(step.offset, step.size).unwrap_err();
    assert!(matches!(error, Error::Admission(_)), "{error:?}");
    assert!(
        error.to_string().contains("changed after admission"),
        "{error}"
    );
    assert!(p2.is_poisoned());
}

#[test]
fn a_corrupt_receipt_is_cold_and_is_rewritten_after_verification() {
    let fixture = fixture(&Opts::good());
    let (dir, path) = write(&fixture.bytes);
    let receipts = dir.join("receipts.json");
    std::fs::write(&receipts, b"not a receipt").unwrap();
    let key = signing_key().verifying_key().to_bytes();
    let pkg = crate::Package::open(&path).unwrap();
    let report = pkg
        .admit_payload2(&key, AdmissionOptions::fast_with_receipts(&receipts))
        .unwrap();
    assert_eq!(report.receipts, ReceiptStatus::Cold);
    let p2 = pkg.payload2_shared().unwrap();
    assert_eq!(
        p2.wait_for_verification(Duration::from_secs(20)),
        VerificationStatus::Verified
    );
    let book: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&receipts).unwrap()).unwrap();
    assert_eq!(book["version"], RECEIPT_VERSION);
    assert_eq!(book["packages"].as_object().unwrap().len(), 1);
}

#[test]
fn the_background_pass_pauses_while_a_foreground_read_is_live() {
    let pacing = Arc::new(VerifyPacing::with_rate(0));
    let (sent, received) = std::sync::mpsc::channel();
    let worker = Arc::clone(&pacing);
    let handle = std::thread::spawn(move || {
        let _lease = worker.background_lease();
        sent.send(()).unwrap();
    });
    let guard = pacing.enter();
    assert!(
        received.recv_timeout(Duration::from_millis(50)).is_err(),
        "the deferred pass must not pass the gate while a foreground read is live"
    );
    drop(guard);
    received
        .recv_timeout(Duration::from_secs(2))
        .expect("the deferred pass resumes once the foreground read ends");
    handle.join().unwrap();
}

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
    let mib: usize = std::env::var("EMBER_BENCH_MIB")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(512);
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
    assert!(
        cold_admit < background,
        "fast admission must not hash weights"
    );
}

/// Direct-I/O budget bench: open, fast admit, then read every weight slice
/// through the same unbuffered path `serve` uses. Release only:
/// `EMBER_BENCH_MIB=512 cargo test -p ember-core --release --lib
/// payload2::tests::payload2_direct_io_budget_bench -- --ignored --nocapture`
#[test]
#[ignore = "on-demand direct-I/O budget bench; run with --release --ignored --nocapture"]
fn payload2_direct_io_budget_bench() {
    let mib: usize = std::env::var("EMBER_BENCH_MIB")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(512);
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
    let chunk: usize = std::env::var("EMBER_BENCH_CHUNK_MIB")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(64)
        << 20;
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
    assert!(err.to_string().contains("reserves 10, 11"), "{err}");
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
        "/../../fixtures/packages/abi5-ple-spec-tp2-prepared.safetensors"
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
    let digests = PayloadDigests::default();
    let key = (digest(7).to_vec(), 64u64);
    let hashes = AtomicUsize::new(0);
    let start = std::sync::Barrier::new(THREADS);
    std::thread::scope(|scope| {
        for _ in 0..THREADS {
            scope.spawn(|| {
                start.wait();
                digests
                    .verify_once(key.clone(), true, || {
                        hashes.fetch_add(1, Ordering::Relaxed);
                        // Keep the first hash in flight so the others find
                        // it and exercise the wait path.
                        std::thread::sleep(Duration::from_millis(20));
                        Ok(())
                    })
                    .unwrap();
            });
        }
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
    let digests = PayloadDigests::default();
    let key = (digest(8).to_vec(), 64u64);
    let hashes = AtomicUsize::new(0);
    let started = std::sync::Barrier::new(2);
    let release = Arc::new((Mutex::new(false), Condvar::new()));
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::scope(|scope| {
        let owner_release = Arc::clone(&release);
        let owner_digests = &digests;
        let owner_key = key.clone();
        let owner_hashes = &hashes;
        let owner_started = &started;
        scope.spawn(move || {
            owner_digests
                .verify_once(owner_key, false, || {
                    owner_started.wait();
                    let (lock, ready) = &*owner_release;
                    let mut released = lock.lock().unwrap();
                    while !*released {
                        released = ready.wait(released).unwrap();
                    }
                    owner_hashes.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                })
                .unwrap();
        });
        started.wait();
        let reader_digests = &digests;
        let reader_key = key.clone();
        let reader_hashes = &hashes;
        scope.spawn(move || {
            let returned = reader_digests
                .verify_once(reader_key, true, || {
                    reader_hashes.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                })
                .is_ok();
            tx.send(returned).unwrap();
        });
        let returned = rx.recv_timeout(Duration::from_secs(2)).unwrap_or(false);
        // Release the paced owner even when the reader blocked, so a
        // regression reports instead of hanging the suite.
        *release.0.lock().unwrap() = true;
        release.1.notify_all();
        assert!(returned, "a foreground reader waited for a paced owner");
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
fn referenced_tuning_graphs_are_refused() {
    let (_dir, mut pkg) = open(&Opts {
        tuning: true,
        ..Opts::good()
    })
    .unwrap();
    authenticate(&mut pkg);
    let meta = pkg.metadata().unwrap();
    assert_eq!(
        meta.as_payload2().unwrap().referenced_tuning_graphs(),
        vec!["tune0"]
    );
    let e = meta.preflight().unwrap_err();
    assert!(matches!(
        &e,
        Error::Unsupported {
            feature: "tuning-graph",
            ..
        }
    ));
    let text = e.to_string();
    assert!(
        text.contains("startup tuning graphs are not executed by ember")
            && text.contains("found 1 referenced: tune0"),
        "{text}"
    );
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
