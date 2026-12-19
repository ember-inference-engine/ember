//! Admission, receipts and background-verification tests from `admission.rs`.
use super::*;
#[test]
fn the_exported_abi5_manifest_verifies_all_signed_bodies() {
    let raw = exported_manifest();
    let env = Msg::new(&raw);
    let package_id = fixed_digest(env.bytes(2).unwrap().unwrap(), "package id").unwrap();
    let signer = fixed_digest(env.bytes(3).unwrap().unwrap(), "signer").unwrap();
    assert_eq!(signer, sha256(&EXPORTED_PUBLISHER));
    let package_body = env.bytes(4).unwrap().unwrap();
    let package_sig = env.bytes(5).unwrap().unwrap();
    crate::crypto::verify_signature_v5(
        &package_id,
        &signer,
        1,
        0,
        0,
        package_body,
        package_sig,
        &EXPORTED_PUBLISHER,
    )
    .unwrap();

    let commitments = Msg::new(package_body).msgs(10).unwrap();
    assert_eq!(commitments.len(), 1);
    let commitment = &commitments[0];
    let deployment_id = commitment.str_or(1, "").unwrap();
    let digest = fixed_digest(
        commitment.bytes(2).unwrap().unwrap(),
        "deployment body digest",
    )
    .unwrap();
    let deployments = env.msgs(6).unwrap();
    assert_eq!(deployments.len(), 1);
    let signed = &deployments[0];
    let index = signed.u64_or(1, 0).unwrap() as usize;
    let deployment_body = signed.bytes(2).unwrap().unwrap();
    assert_eq!(index, 0);
    assert_eq!(sha256(deployment_body), digest);
    assert_eq!(
        Msg::new(deployment_body).str_or(1, "").unwrap(),
        deployment_id
    );
    crate::crypto::verify_signature_v5(
        &package_id,
        &signer,
        2,
        index as u32,
        0,
        deployment_body,
        signed.bytes(3).unwrap().unwrap(),
        &EXPORTED_PUBLISHER,
    )
    .unwrap();

    let ranks = env.msgs(7).unwrap();
    assert_eq!(ranks.len(), 1);
    let rank = &ranks[0];
    let rank_id = rank.u64_or(2, 0).unwrap() as u32;
    let rank_body = rank.bytes(3).unwrap().unwrap();
    let rank_commitment = Msg::new(deployment_body).msgs(9).unwrap();
    assert_eq!(rank_commitment.len(), 1);
    let committed = fixed_digest(
        rank_commitment[0].bytes(2).unwrap().unwrap(),
        "rank body digest",
    )
    .unwrap();
    assert_eq!(sha256(rank_body), committed);
    assert_eq!(Msg::new(rank_body).u64_or(1, 0).unwrap() as u32, rank_id);
    crate::crypto::verify_signature_v5(
        &package_id,
        &signer,
        3,
        index as u32,
        rank_id,
        rank_body,
        rank.bytes(4).unwrap().unwrap(),
        &EXPORTED_PUBLISHER,
    )
    .unwrap();
}

#[test]
fn a_flipped_byte_in_the_exported_package_body_is_refused() {
    let raw = exported_manifest();
    let env = Msg::new(&raw);
    let package_id = fixed_digest(env.bytes(2).unwrap().unwrap(), "package id").unwrap();
    let signer = fixed_digest(env.bytes(3).unwrap().unwrap(), "signer").unwrap();
    let mut package_body = env.bytes(4).unwrap().unwrap().to_vec();
    let signature = env.bytes(5).unwrap().unwrap();
    // "google/gemma-4-E2B-it" is the signed model identity (PackageBody.f3).
    let needle = b"google/gemma-4-E2B-it";
    let at = package_body
        .windows(needle.len())
        .position(|w| w == needle)
        .unwrap();
    package_body[at] ^= 1;
    let err = crate::crypto::verify_signature_v5(
        &package_id,
        &signer,
        1,
        0,
        0,
        &package_body,
        signature,
        &EXPORTED_PUBLISHER,
    )
    .unwrap_err();
    assert!(matches!(err, Error::Crypto(_)), "{err:?}");
    assert!(err.to_string().contains("payload-format-2"), "{err}");
}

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
fn repeated_serving_rank_admission_still_checks_key_rank_and_live_package_body() {
    let (_dir, path) = write(&fixture(&Opts::good()).bytes);
    let key = signing_key().verifying_key().to_bytes();
    let mut first = crate::Package::open(&path).unwrap();
    first
        .admit_serving_rank(&key, 0, AdmissionOptions::paranoid())
        .unwrap();
    let mut view = first.payload2_shared().unwrap();
    let mut next = crate::Package::from_payload2(&path, view.clone()).unwrap();
    let wrong_key = next
        .admit_serving_rank(&[0xaa; 32], 0, AdmissionOptions::fast())
        .unwrap_err();
    assert!(matches!(wrong_key, Error::Crypto(_)), "{wrong_key}");
    let unsigned = next
        .admit_serving_rank(&key, 1, AdmissionOptions::fast())
        .unwrap_err();
    assert!(
        unsigned.to_string().contains("no signed rank group covers rank 1"),
        "{unsigned}"
    );
    drop(next);
    drop(first);

    // The public raw envelope is mutable when we own the last strong handle.
    // Change an actual signed package-body byte, retaining its framing, key,
    // package id, path, and admission state.
    let p2 = std::sync::Arc::get_mut(&mut view).unwrap();
    let body = Msg::new(&p2.raw).bytes(4).unwrap().unwrap();
    let end = body.as_ptr() as usize - p2.raw.as_ptr() as usize + body.len();
    p2.raw[end - 1] ^= 1;
    let mut changed = crate::Package::from_payload2(&path, view).unwrap();
    let error = changed
        .admit_serving_rank(&key, 0, AdmissionOptions::fast())
        .unwrap_err();
    assert!(matches!(error, Error::Crypto(_)), "{error}");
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
    let p2 = pkg.payload2_shared().unwrap();
    let hold = p2.foreground_hold();
    let report = pkg
        .admit_serving_rank(&key, 0, AdmissionOptions::fast())
        .expect("signature-gated admission must not hash the tampered weight");
    assert_eq!(report.mode, AdmissionMode::Fast);
    assert!(report.deferred, "{report:?}");
    assert_eq!(report.receipts, ReceiptStatus::Disabled);
    assert!(p2.is_authenticated(), "the world admitted on signatures");
    drop(hold);
    let error = assert_poisoned(p2.wait_for_verification(Duration::from_secs(20)));
    assert!(error.contains("content verification failed"), "{error}");
    assert!(p2.is_poisoned());
    assert!(!p2.is_authenticated());
    let read_error = pkg.read_payload(0, 4).unwrap_err();
    assert!(matches!(read_error, Error::Admission(_)), "{read_error:?}");
    assert!(read_error.to_string().contains("poisoned"), "{read_error}");
    let admission_error = pkg
        .admit_serving_rank(&key, 0, AdmissionOptions::fast())
        .unwrap_err();
    assert!(
        matches!(admission_error, Error::Admission(_)),
        "{admission_error}"
    );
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
fn a_hard_link_keeps_the_receipt_warm_and_a_changed_byte_still_invalidates_it() {
    let fixture = fixture(&Opts::good());
    let (dir, path) = write(&fixture.bytes);
    let receipts = dir.join("receipts.json");
    let key = signing_key().verifying_key().to_bytes();
    let pkg = crate::Package::open(&path).unwrap();
    pkg.seal_payload2(&key, &receipts).unwrap();
    drop(pkg);

    // A `--reuse-weights` pack hard-links its package's stored files instead
    // of copying them: the shared inode's ctime changes, no byte does.
    let link = dir.join("reused-weights.safetensors");
    std::fs::hard_link(&path, &link).unwrap();

    let pkg = crate::Package::open(&path).unwrap();
    let report = pkg
        .admit_payload2(&key, AdmissionOptions::fast_with_receipts(&receipts))
        .unwrap();
    assert_eq!(report.receipts, ReceiptStatus::Sealed, "{report:?}");
    assert!(!report.deferred, "{report:?}");
    assert_eq!(report.bytes_hashed, 0, "{report:?}");
    drop(pkg);

    flip_tensor_byte(&link, "weights.0", 5);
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
    let p2 = pkg.payload2_shared().unwrap();
    let error = assert_poisoned(p2.wait_for_verification(Duration::from_secs(20)));
    assert!(error.contains("content verification failed"), "{error}");
}

#[test]
fn a_receipt_with_the_old_ctime_stamp_still_loads_warm() {
    let fixture = fixture(&Opts::good());
    let (dir, path) = write(&fixture.bytes);
    let receipts = dir.join("receipts.json");
    let key = signing_key().verifying_key().to_bytes();
    let pkg = crate::Package::open(&path).unwrap();
    pkg.seal_payload2(&key, &receipts).unwrap();
    drop(pkg);

    // A book written by a binary whose span stamp still carried `ctime` must
    // keep loading: the extra keys are ignored, so this upgrade does not
    // cold-start every package once.
    let mut book: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&receipts).unwrap()).unwrap();
    let mut stamped = 0;
    for package in book["packages"].as_object_mut().unwrap().values_mut() {
        for span in package["spans"].as_object_mut().unwrap().values_mut() {
            span["stamp"]["ctime_s"] = serde_json::json!(1_700_000_000_i64);
            span["stamp"]["ctime_ns"] = serde_json::json!(1_i64);
            stamped += 1;
        }
    }
    assert!(stamped > 0, "the sealed book records at least one span");
    std::fs::write(&receipts, serde_json::to_vec(&book).unwrap()).unwrap();

    let pkg = crate::Package::open(&path).unwrap();
    let report = pkg
        .admit_payload2(&key, AdmissionOptions::fast_with_receipts(&receipts))
        .unwrap();
    assert_eq!(report.receipts, ReceiptStatus::Sealed, "{report:?}");
    assert_eq!(report.bytes_hashed, 0, "{report:?}");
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
    let p2 = pkg.payload2_shared().unwrap();
    // The cold verifier publishes its verdict after writing the receipt.
    assert_eq!(
        *p2.verification_ready
            .wait_while(p2.verification.lock().unwrap(), |status| {
                matches!(status, VerificationStatus::Deferred)
            })
            .unwrap(),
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
    let pacing = VerifyPacing::with_rate(0);
    let mut read = Some(pacing.enter());
    // Release the foreground read only when the verifier actually contends.
    let _lease = pacing.background_lease_with(|_| {
        drop(read.take().expect("one live read blocks the first attempt"));
    });
    assert!(read.is_none(), "the verifier bypassed the live read");
}

#[test]
fn parallel_content_id_and_skewed_lpt_verify_match_single_worker() {
    // Parallel flat-slab resource decoding must produce the exact same
    // content-id digest as single-worker streaming.
    let mod_fixture = fixture(&Opts {
        shared_module_spans: 16,
        module_bytes: 4096,
        ..Opts::good()
    });
    let (_mod_dir, mod_path) = write(&mod_fixture.bytes);
    let mod_pkg = crate::Package::open(&mod_path).unwrap();
    let mod_p2 = mod_pkg.payload2_shared().unwrap();
    mod_p2.set_payload_hash_workers(1);
    let cid_1 = mod_p2.recompute_content_id().unwrap();
    mod_p2.set_payload_hash_workers(4);
    let cid_4 = mod_p2.recompute_content_id().unwrap();
    assert_eq!(
        cid_1, cid_4,
        "parallel resource window must match 1-worker content id"
    );

    // Skewed LPT dynamic work-stealing must accept valid packages and report
    // the exact same lowest-index refusal when both a large and a small
    // payload are corrupted.
    let sizes = vec![65536, 4096, 65536, 4096, 65536, 4096, 65536, 4096];
    let skew_fixture = fixture(&Opts {
        skewed_weight_sizes: sizes,
        ..Opts::good()
    });
    let (_skew_dir, skew_path) = write(&skew_fixture.bytes);
    let key = signing_key().verifying_key().to_bytes();
    let pkg_ok = crate::Package::open(&skew_path).unwrap();
    pkg_ok
        .payload2_shared()
        .unwrap()
        .set_payload_hash_workers(4);
    pkg_ok
        .admit_payload2(&key, AdmissionOptions::paranoid())
        .unwrap();

    // Corrupt one large payload (weights.0) and one small payload (weights.1).
    flip_tensor_byte(&skew_path, "weights.0", 32);
    flip_tensor_byte(&skew_path, "weights.1", 32);
    let pkg_1 = crate::Package::open(&skew_path).unwrap();
    pkg_1.payload2_shared().unwrap().set_payload_hash_workers(1);
    let err_1 = pkg_1
        .admit_payload2(&key, AdmissionOptions::paranoid())
        .unwrap_err()
        .to_string();
    let pkg_4 = crate::Package::open(&skew_path).unwrap();
    pkg_4.payload2_shared().unwrap().set_payload_hash_workers(4);
    let err_4 = pkg_4
        .admit_payload2(&key, AdmissionOptions::paranoid())
        .unwrap_err()
        .to_string();
    assert_eq!(
        err_1, err_4,
        "LPT parallel verification must report the exact same lowest-index refusal as 1 worker"
    );
}

#[test]
fn warm_and_sealed_receipt_packed_resource_reads_skip_whole_payload_rehash_and_keep_guards() {
    const N: usize = 8;
    let built = fixture(&Opts {
        shared_module_spans: N,
        module_bytes: 32 * 1024,
        ..Opts::good()
    });
    let (dir, path) = write(&built.bytes);
    let receipts = dir.join("receipts.json");
    let key = signing_key().verifying_key().to_bytes();

    // Seal once, then open fresh under the sealed receipt (`VerificationStatus::Cached`).
    {
        let pkg = crate::Package::open(&path).unwrap();
        pkg.seal_payload2(&key, &receipts).unwrap();
    }

    let mut pkg = crate::Package::open(&path).unwrap();
    let report = pkg
        .admit_payload2(&key, AdmissionOptions::fast_with_receipts(&receipts))
        .unwrap();
    assert_eq!(report.receipts, ReceiptStatus::Sealed);
    let p2 = pkg.payload2_shared().unwrap();
    assert_eq!(p2.verification_status(), VerificationStatus::Cached);
    assert!(p2.trusts_receipt_whole_payload());

    let directory = p2.directory_for_rank(0).unwrap();
    let view = p2.rank_view(0).unwrap();
    let first_res = view
        .body
        .resources
        .iter()
        .find(|r| r.kind == 1)
        .expect("packed module resource");
    let packed_payload_size = view.descriptors[&first_res.stored.payload_id];

    // 1. Reading every packed span via `PayloadReader::read_resource`,
    //    `Package::read_payload2_resource`, and `Package::read_payload` (lazy
    //    image) must return exact plaintexts with ZERO whole-payload hashes.
    let mut reader = p2.reader().unwrap();
    let file0 = directory.file(&directory.modules[0].cubin).unwrap();
    let plain0 = reader.read_resource(file0.offset, file0.size).unwrap();
    assert_eq!(plain0, built.module_plaintexts[0]);
    assert_eq!(
        p2.payload_digest_hashes(),
        0,
        "sealed receipt must not re-hash the enclosing packed payload"
    );
    assert!(
        reader.io_stats().fetched_bytes < packed_payload_size,
        "reading 1 of {N} spans must not fetch the whole {packed_payload_size} B payload (fetched {})",
        reader.io_stats().fetched_bytes
    );

    for (index, module) in directory.modules.iter().enumerate() {
        let file = directory.file(&module.cubin).unwrap();
        let via_reader = reader.read_resource(file.offset, file.size).unwrap();
        let via_direct = pkg.read_payload2_resource(file.offset, file.size).unwrap();
        let via_image = pkg.read_payload(file.offset, file.size).unwrap();
        assert_eq!(via_reader, built.module_plaintexts[index]);
        assert_eq!(via_direct, built.module_plaintexts[index]);
        assert_eq!(via_image, built.module_plaintexts[index]);
    }
    assert_eq!(p2.payload_digest_hashes(), 0);

    // 2. Even with `verify_whole_payload == false`, `decompress_resource_checked`
    //    still enforces every signed chunk digest and declared decoded length.
    let mut sources = p2.new_sources().unwrap();
    let mut bad_chunk = first_res.clone();
    bad_chunk.chunk_sha256[0][0] ^= 0xff;
    let err = sources
        .decompress_resource_checked(&bad_chunk, &view.descriptors, &p2.locations, false)
        .expect_err("corrupted chunk digest must still be refused");
    assert!(
        err.to_string().contains("chunk 0 sha256 mismatch"),
        "unexpected error: {err}"
    );
    let mut bad_len = first_res.clone();
    bad_len.decoded_nbytes = first_res.decoded_nbytes.saturating_sub(1).max(1);
    let err = sources
        .decompress_resource_checked(&bad_len, &view.descriptors, &p2.locations, false)
        .expect_err("decoded length mismatch must still be refused");
    assert!(
        err.to_string().contains("decodes to") && err.to_string().contains("manifest declares"),
        "unexpected error: {err}"
    );

    // 3. Explicit `authenticate` / paranoid audit on the same package ignores
    //    the cached receipt and hashes every stored payload descriptor.
    let paranoid = pkg
        .admit_payload2(&key, AdmissionOptions::paranoid())
        .unwrap();
    assert_eq!(paranoid.mode, AdmissionMode::Paranoid);
    assert_eq!(p2.verification_status(), VerificationStatus::Verified);
    assert!(!p2.trusts_receipt_whole_payload());
    assert!(
        p2.payload_digest_hashes() >= 2,
        "explicit audit must hash weights and packed payload, got {}",
        p2.payload_digest_hashes()
    );
    drop(pkg);

    // 4. Post-admission modification of the packed payload on disk must still
    //    poison and refuse the next warm-receipt resource read.
    let mut pkg_tamper = crate::Package::open(&path).unwrap();
    let warm = pkg_tamper
        .admit_payload2(&key, AdmissionOptions::fast_with_receipts(&receipts))
        .unwrap();
    assert_eq!(warm.receipts, ReceiptStatus::Sealed);
    let p2_tamper = pkg_tamper.payload2_shared().unwrap();
    let dir_tamper = p2_tamper.directory_for_rank(0).unwrap();
    let file_t = dir_tamper.file(&dir_tamper.modules[0].cubin).unwrap();
    flip_tensor_byte(&path, "payloads.1", built.module_frames[0].0 as u64);
    let err = pkg_tamper
        .read_payload2_resource(file_t.offset, file_t.size)
        .expect_err("post-admission file tampering must be refused");
    assert!(
        matches!(err, Error::Admission(_)) && err.to_string().contains("changed after admission"),
        "unexpected error: {err}"
    );
    assert!(p2_tamper.is_poisoned());
    assert!(!p2_tamper.trusts_receipt_whole_payload());
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn parallel_resource_batch_decodes_parity_and_poisons_on_post_admission_tamper() {
    let built = fixture(&Opts {
        shared_module_spans: 8,
        ..Opts::good()
    });
    let (dir, path) = write(&built.bytes);
    let key = signing_key().verifying_key().to_bytes();

    let mut pkg = crate::Package::open(&path).unwrap();
    pkg.verify_serving(&key).unwrap();
    let p2 = pkg.payload2_shared().unwrap();
    let dir0 = p2.directory_for_rank(0).unwrap();
    let spans: Vec<(u64, u64)> = dir0
        .modules
        .iter()
        .map(|m| {
            let f = dir0.file(&m.cubin).unwrap();
            (f.offset, f.size)
        })
        .collect();
    assert!(spans.len() >= 8);

    // 1. Parallel batch matches single-resource read byte-for-byte.
    let batch = p2
        .try_read_resources_parallel_with_max_workers(&spans, 4)
        .unwrap();
    assert_eq!(batch.len(), spans.len());
    for (i, (&(off, len), item)) in spans.iter().zip(batch).enumerate() {
        let got = item.unwrap().expect("resource span");
        let want = p2.read_resource(off, len).unwrap();
        assert_eq!(got, want, "resource {i} parity mismatch");
    }

    // 2. Post-admission file tampering is caught by the deduplicated batch stamp
    //    check and poisons the Payload2 before worker dispatch.
    flip_tensor_byte(&path, "payloads.1", built.module_frames[0].0 as u64);
    let err = p2
        .try_read_resources_parallel_with_max_workers(&spans, 4)
        .expect_err("tampered file must fail parallel resource batch");
    assert!(
        matches!(err, Error::Admission(_)) && err.to_string().contains("changed after admission"),
        "unexpected error: {err}"
    );
    assert!(p2.is_poisoned());
    std::fs::remove_dir_all(dir).ok();
}
