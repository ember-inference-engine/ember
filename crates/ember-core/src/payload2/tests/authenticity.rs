//! Declared content identity and publisher tests.

use super::*;

// ---------------------------------------------------- authentic fixtures
//
// `fixtures/abi5-payload2-*.safetensors` are published by upstream's own
// `flare-helios` export + pack pipeline (`export::publish` then
// `conversion::pack`) at NVIDIA `90b5c6d3`, with a test-only Ed25519 key
// (seed `[7;32]`). The signed bodies, zstd executable resources, payload
// descriptors, locations and container framing are therefore upstream
// artifacts; only the emitted identity/content is fixture-local.

// ---- streaming authentication and the lazily bounded image ---------

#[test]
fn a_v21_duplicate_storage_name_is_framed_with_the_slice_length() {
    // The builder's default allocation carries three initializers, so the
    // storage section repeats `alloc-0-device-0` three times. The v2.1
    // record contributes only its 32-byte digest but is framed with the
    // slice's `nbytes`; the reference composition uses the same rule
    // without `stream_named_section`.
    let built = fixture(&Opts::good());
    let bytes = declare_v21(&built.bytes);
    let (dir, path) = write(&bytes);
    let pkg = crate::Package::open(&path).expect("duplicate fixture parses");
    let p2 = pkg.payload2_shared().unwrap();
    let declared = p2.content_identity().expect("signed declaration");
    let mut names = std::collections::BTreeMap::new();
    for item in &declared.items {
        *names.entry(item.name.clone()).or_insert(0usize) += 1;
    }
    assert!(
        names.values().any(|count| *count > 1),
        "fixture must repeat a storage name: {names:?}"
    );
    let expected = reference_v21_digest(&p2).unwrap();
    assert_eq!(declared.digest, expected);
    let report = pkg
        .admit_payload2(&builder_publisher_key(), AdmissionOptions::readonly(None))
        .expect("duplicate-name table admits");
    assert!(report.verified);
    let bodies = pkg.authenticate_payload2(&builder_publisher_key()).unwrap();
    assert!(bodies >= 3);
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn the_upstream_payload2_control_authenticates_end_to_end() {
    let bytes = fixture_package("control");
    assert_eq!(
        hex::encode(sha256(&bytes)),
        "ae8ef9b087b0671eb37d56e7237abc39e1500af7d5362783ebfe0b5a3e1f97ac"
    );
    let (_dir, mut pkg) = open_fixture_package("control");
    let p2 = pkg.payload2_shared().unwrap();
    assert!(!p2.is_authenticated());
    // Parsing is not materializing.
    assert_eq!(
        std::fs::metadata(p2.synthetic_path()).unwrap().len(),
        0,
        "opening must not materialize unverified bytes"
    );
    let before = hex::encode(sha256(&bytes));
    let verified = pkg.authenticate_payload2(&authenticity_key()).unwrap();
    assert_eq!(verified, 3);
    assert!(p2.is_authenticated());
    let published = p2.synthetic_path();
    // Authentication is pure verification: it streams every stored byte
    // and writes nothing. The image exists only once a consumer reads.
    assert_eq!(
        std::fs::metadata(published).unwrap().len(),
        0,
        "authentication itself must not materialize the image"
    );
    assert!(
        !published.with_extension("partial").exists(),
        "lazy materialization never leaves a partial sibling"
    );
    assert_eq!(
        hex::encode(sha256(&fixture_package("control"))),
        before,
        "authentication must not modify the package bytes"
    );
    assert_eq!(
        pkg.read_asset("tokenizer").unwrap(),
        b"{\"tokenizer\":\"abi5-fixture\"}"
    );
    // The first read materialized exactly the asset's range.
    let asset = pkg.metadata().unwrap().as_payload2().unwrap().assets[0].clone();
    assert_eq!(
        std::fs::metadata(published).unwrap().len(),
        asset.offset + asset.size,
        "the first asset read publishes only the asset's bytes"
    );
    let dir = pkg.metadata().unwrap().directory().unwrap();
    let plan = crate::LoadPlan::build(&dir).unwrap();
    assert!(plan.violations.is_empty(), "{:?}", plan.violations);
}

#[test]
fn the_authentic_content_id_fixture_verifies_before_materialization() {
    let bytes = fixture_package("content-id");
    assert_eq!(
        hex::encode(sha256(&bytes)),
        "6557c06c84793ed41fb3967766bcbd22faf1052de6d464b2ccf02a4bc91d502b"
    );
    let (_dir, mut pkg) = open_fixture_package("content-id");
    let p2 = pkg.payload2_shared().unwrap();
    let declared = p2.content_identity().expect("signed declaration");
    assert_eq!(declared.hex(), AUTH_CONTENT_ID);
    assert_eq!(declared.version, crate::content::VERSION);
    assert_eq!(declared.algorithm, crate::content::ALGORITHM);
    assert_eq!(declared.sections, crate::content::SECTIONS);
    assert!(!p2.is_authenticated());
    assert_eq!(
        std::fs::metadata(p2.synthetic_path()).unwrap().len(),
        0,
        "parsing a declaration must not materialize the image"
    );

    let content = pkg.verify_content(&authenticity_key()).unwrap();
    assert!(content.verified);
    assert_eq!(content.declared_hex().as_deref(), Some(AUTH_CONTENT_ID));
    assert_eq!(content.recomputed_hex().as_deref(), Some(AUTH_CONTENT_ID));
    assert!(p2.is_authenticated());
    // Verification is streaming: the recomputed digest matches without
    // materializing a byte.
    assert_eq!(
        std::fs::metadata(p2.synthetic_path()).unwrap().len(),
        0,
        "a verified content id must not materialize the image"
    );
    assert_eq!(
        pkg.read_asset("tokenizer").unwrap(),
        b"{\"tokenizer\":\"abi5-fixture\"}"
    );
}

#[test]
fn the_signed_two_rank_fixture_is_refused_before_authentication() {
    let bytes = fixture_package("content-id-two-rank");
    assert_eq!(
        hex::encode(sha256(&bytes)),
        "712f6bfae383b44bd2bdf46d467d3b8f511728ece700e8e5366011364496289d"
    );
    let (_dir, mut pkg) = open_fixture_package("content-id-two-rank");
    let p2 = pkg.payload2_shared().unwrap();
    assert_eq!(p2.ranks, 2);
    assert!(!p2.is_authenticated());
    assert_eq!(
        std::fs::metadata(p2.synthetic_path()).unwrap().len(),
        0,
        "opening a two-rank package must not materialize an image"
    );

    let synthetic = p2.synthetic_path().to_path_buf();
    let partial = synthetic.with_extension("partial");
    let assert_unpublished = |p2: &Payload2| {
        assert!(!p2.is_authenticated());
        assert_eq!(std::fs::metadata(&synthetic).unwrap().len(), 0);
        assert!(!partial.exists(), "no partial image may remain");
    };

    // The direct payload authenticator is the gate used by verify, plan,
    // tokens and the publisher-backed inspect path.
    let error = p2
        .authenticate(&authenticity_key())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("tensor-parallel package (2 ranks)"),
        "{error}"
    );
    assert_unpublished(&p2);
    // Package::authenticate_payload2 is the explicit CLI verify entry point.
    let error = pkg
        .authenticate_payload2(&authenticity_key())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("tensor-parallel package (2 ranks)"),
        "{error}"
    );
    assert_unpublished(&p2);
    // The content verifier delegates to the same pre-authentication gate.
    let error = pkg
        .verify_content(&authenticity_key())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("tensor-parallel package (2 ranks)"),
        "{error}"
    );
    assert_unpublished(&p2);
    // inspect without a publisher calls the recompute path directly; it
    // must refuse instead of printing a rank-0 MATCH for the package.
    let error = p2.recompute_content_id().unwrap_err().to_string();
    assert!(
        error.contains("tensor-parallel package (2 ranks)"),
        "{error}"
    );
    assert_unpublished(&p2);
    assert_eq!(
        hex::encode(sha256(&fixture_package("content-id-two-rank"))),
        hex::encode(sha256(&bytes)),
        "refusal must not modify the package bytes"
    );
}

#[test]
fn the_unextended_two_rank_fixture_is_refused_before_authentication() {
    // Review 2139 residual: `inspect` without a publisher never entered
    // `recompute_content_id` when the package declared no content id, so
    // an unextended two-rank envelope printed a read-only manifest view.
    // The rank boundary is a package-shape fact, not a declared-id fact;
    // every consumer must refuse it whether or not an id is present.
    let bytes = fixture_package("two-rank-unextended");
    assert_eq!(
        hex::encode(sha256(&bytes)),
        "08510c5d5bf928395352cccff81b4cf94c09694c62c9af49b1a7e6356d620fb9"
    );
    let (_dir, mut pkg) = open_fixture_package("two-rank-unextended");
    let p2 = pkg.payload2_shared().unwrap();
    assert_eq!(p2.content_identity(), None, "the control declares no id");
    assert_eq!(p2.deployments, 1);
    assert_eq!(p2.ranks, 2);
    assert_eq!(p2.rank_ids, vec![0, 1]);
    assert!(!p2.is_authenticated());
    assert_eq!(
        std::fs::metadata(p2.synthetic_path()).unwrap().len(),
        0,
        "opening an unextended two-rank package must not materialize an image"
    );

    let synthetic = p2.synthetic_path().to_path_buf();
    let partial = synthetic.with_extension("partial");
    let assert_unpublished = |p2: &Payload2| {
        assert!(!p2.is_authenticated());
        assert_eq!(std::fs::metadata(&synthetic).unwrap().len(), 0);
        assert!(!partial.exists(), "no partial image may remain");
    };

    // `inspect` without a publisher reaches `refuse_multi_rank` directly,
    // before recomputing an absent id or printing MATCH.
    let error = p2.refuse_multi_rank().unwrap_err().to_string();
    assert!(
        error.contains("tensor-parallel package (2 ranks)"),
        "{error}"
    );
    // The four authenticated entry points share `Payload2::authenticate`,
    // which applies the same guard after signature/commitment verification.
    let error = p2
        .authenticate(&authenticity_key())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("tensor-parallel package (2 ranks)"),
        "{error}"
    );
    assert_unpublished(&p2);
    let error = pkg
        .authenticate_payload2(&authenticity_key())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("tensor-parallel package (2 ranks)"),
        "{error}"
    );
    assert_unpublished(&p2);
    let error = pkg
        .verify_content(&authenticity_key())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("tensor-parallel package (2 ranks)"),
        "{error}"
    );
    assert_unpublished(&p2);
    let error = p2.recompute_content_id().unwrap_err().to_string();
    assert!(
        error.contains("tensor-parallel package (2 ranks)"),
        "{error}"
    );
    assert_unpublished(&p2);
    assert_eq!(
        hex::encode(sha256(&fixture_package("two-rank-unextended"))),
        hex::encode(sha256(&bytes)),
        "refusal must not modify the package bytes"
    );
}

#[test]
fn a_multi_rank_signature_failure_keeps_its_named_domain() {
    // Review 2139 required signature/parent failures to keep precedence
    // over the subset refusal. Move the guard after signature/commitment
    // verification; a corrupt rank-1 signature must still be named as a
    // signature failure, not silently converted into a rank refusal.
    let tensors = tensors(&fixture_package("content-id-two-rank"));
    let manifest = &tensors.iter().find(|(name, _)| name == MANIFEST).unwrap().1;
    let envelope = Msg::new(manifest);
    let ranks = envelope.msgs(7).unwrap();
    assert_eq!(ranks.len(), 2, "fixture carries two signed rank bodies");
    let signature = ranks[1].bytes(4).unwrap().unwrap().to_vec();
    let at = manifest
        .windows(signature.len())
        .position(|window| window == signature)
        .expect("rank-1 signature is present verbatim");
    let mutant = mutate_tensor(tensors, MANIFEST, |manifest| manifest[at] ^= 1);
    let (_dir, pkg, result) = authenticate_bytes(&mutant);
    let error = result.unwrap_err().to_string();
    assert!(
        error.contains("payload-format-2 signature invalid"),
        "signature failure must win over the rank guard: {error}"
    );
    assert!(
        !error.contains("tensor-parallel package"),
        "the rank guard must not mask a malformed signed body: {error}"
    );
    let p2 = pkg.payload2_shared().unwrap();
    assert!(!p2.is_authenticated());
    assert_eq!(std::fs::metadata(p2.synthetic_path()).unwrap().len(), 0);
    assert!(!p2.synthetic_path().with_extension("partial").exists());
}

#[test]
fn the_multi_deployment_second_rank_fixture_is_refused_before_authentication() {
    // A validly signed envelope with one rank in deployment `sm120-tp1`
    // and one rank in deployment `sm120-alt`. The selected deployment has
    // `rank_ids.len() == 1`, but the envelope commits two signed ranks, so
    // content-id v1 (which covers selected deployment rank 0 only) must
    // fail closed before authentication or materialization.
    let bytes = fixture_package("content-id-multi-deployment");
    assert_eq!(
        hex::encode(sha256(&bytes)),
        "549a1027043927497d6e8660835db2dda9d0ee86ef7c1276351bfac969713fc7"
    );
    let (_dir, mut pkg) = open_fixture_package("content-id-multi-deployment");
    let p2 = pkg.payload2_shared().unwrap();
    assert_eq!(p2.deployments, 2);
    assert_eq!(p2.ranks, 2);
    assert_eq!(
        p2.rank_ids,
        vec![0],
        "the selected deployment still signs exactly one rank"
    );
    assert!(!p2.is_authenticated());
    assert_eq!(
        std::fs::metadata(p2.synthetic_path()).unwrap().len(),
        0,
        "opening a multi-deployment package must not materialize an image"
    );

    let synthetic = p2.synthetic_path().to_path_buf();
    let partial = synthetic.with_extension("partial");
    let assert_unpublished = |p2: &Payload2| {
        assert!(!p2.is_authenticated());
        assert_eq!(std::fs::metadata(&synthetic).unwrap().len(), 0);
        assert!(!partial.exists(), "no partial image may remain");
    };

    let error = p2
        .authenticate(&authenticity_key())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("tensor-parallel package (2 ranks)"),
        "{error}"
    );
    assert_unpublished(&p2);
    let error = pkg
        .authenticate_payload2(&authenticity_key())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("tensor-parallel package (2 ranks)"),
        "{error}"
    );
    assert_unpublished(&p2);
    let error = pkg
        .verify_content(&authenticity_key())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("tensor-parallel package (2 ranks)"),
        "{error}"
    );
    assert_unpublished(&p2);
    let error = p2.recompute_content_id().unwrap_err().to_string();
    assert!(
        error.contains("tensor-parallel package (2 ranks)"),
        "{error}"
    );
    assert_unpublished(&p2);
    assert_eq!(
        hex::encode(sha256(&fixture_package("content-id-multi-deployment"))),
        hex::encode(sha256(&bytes)),
        "refusal must not modify the package bytes"
    );
}

#[test]
fn the_unextended_abi5_control_reports_an_absent_content_id() {
    let (_dir, mut pkg) = open_fixture_package("control");
    let p2 = pkg.payload2_shared().unwrap();
    assert!(p2.content_identity().is_none());
    let content = pkg.verify_content(&authenticity_key()).unwrap();
    assert!(content.declared.is_none());
    assert!(content.recomputed.is_none());
    assert!(!content.verified);
    assert!(p2.is_authenticated());
}

#[test]
fn a_duplicate_content_id_declaration_is_refused_at_open() {
    let bytes = declaration_mutant(
        |publisher, digest| {
            let declaration = content_declaration(
                1,
                "sha256",
                digest,
                &["plan", "graphs", "kernels", "assets", "capacities"],
            );
            put_msg(publisher, 13, &declaration);
            put_msg(publisher, 13, &declaration);
        },
        true,
    );
    let (_dir, path) = write(&bytes);
    let error = match crate::Package::open(&path) {
        Ok(_) => panic!("duplicate declaration must fail open"),
        Err(error) => error.to_string(),
    };
    assert!(
        error.contains("content identity field occurs more than once"),
        "{error}"
    );
}

#[test]
fn a_malformed_content_id_digest_is_refused_at_open() {
    let bytes = declaration_mutant(
        |publisher, _| {
            let declaration = content_declaration(
                1,
                "sha256",
                &[0u8; 31],
                &["plan", "graphs", "kernels", "assets", "capacities"],
            );
            put_msg(publisher, 13, &declaration);
        },
        true,
    );
    let (_dir, path) = write(&bytes);
    let error = match crate::Package::open(&path) {
        Ok(_) => panic!("malformed declaration must fail open"),
        Err(error) => error.to_string(),
    };
    assert!(error.contains("digest is 31 bytes"), "{error}");
}

#[test]
fn a_content_id_with_the_wrong_digest_is_refused_before_materialization() {
    let bytes = declaration_mutant(
        |publisher, digest| {
            let mut wrong = *digest;
            wrong[0] ^= 1;
            let declaration = content_declaration(
                1,
                "sha256",
                &wrong,
                &["plan", "graphs", "kernels", "assets", "capacities"],
            );
            put_msg(publisher, 13, &declaration);
        },
        true,
    );
    let (_dir, pkg, result) = authenticate_bytes(&bytes);
    let error = result.unwrap_err().to_string();
    assert!(error.contains("content_id mismatch"), "{error}");
    assert!(error.contains(AUTH_CONTENT_ID), "{error}");
    let p2 = pkg.payload2_shared().unwrap();
    assert!(!p2.is_authenticated());
    assert_eq!(std::fs::metadata(p2.synthetic_path()).unwrap().len(), 0);
}

#[test]
fn a_content_id_unsigned_by_the_package_body_is_refused() {
    let bytes = declaration_mutant(
        |publisher, digest| {
            let declaration = content_declaration(
                1,
                "sha256",
                digest,
                &["plan", "graphs", "kernels", "assets", "capacities"],
            );
            put_msg(publisher, 13, &declaration);
        },
        false,
    );
    let (_dir, pkg, result) = authenticate_bytes(&bytes);
    let error = result.unwrap_err().to_string();
    assert!(
        error.contains("payload-format-2 signature invalid"),
        "{error}"
    );
    let p2 = pkg.payload2_shared().unwrap();
    assert!(!p2.is_authenticated());
    assert_eq!(std::fs::metadata(p2.synthetic_path()).unwrap().len(), 0);
}

#[test]
fn a_content_id_version_or_section_list_the_reader_does_not_implement_is_refused() {
    for (version, algorithm, sections) in [
        (
            2u64,
            "sha256",
            vec!["plan", "graphs", "kernels", "assets", "capacities"],
        ),
        (
            1u64,
            "sha512",
            vec!["plan", "graphs", "kernels", "assets", "capacities"],
        ),
        (1u64, "sha256", vec!["plan", "graphs", "kernels", "assets"]),
    ] {
        let bytes = declaration_mutant(
            |publisher, digest| {
                let declaration = content_declaration(version, algorithm, digest, &sections);
                put_msg(publisher, 13, &declaration);
            },
            true,
        );
        let (_dir, pkg, result) = authenticate_bytes(&bytes);
        let error = result.unwrap_err().to_string();
        assert!(
            error.contains("unsupported") || error.contains("do not match"),
            "{error}"
        );
        let p2 = pkg.payload2_shared().unwrap();
        assert!(!p2.is_authenticated());
        assert_eq!(std::fs::metadata(p2.synthetic_path()).unwrap().len(), 0);
    }
}

#[test]
fn an_absent_content_id_is_never_invented() {
    let (_dir, mut pkg) = open_fixture_package("control");
    let content = pkg.verify_content(&authenticity_key()).unwrap();
    assert_eq!(content.declared, None);
    assert_eq!(content.recomputed, None);
    assert!(!content.verified);
}

#[test]
fn a_v21_signed_table_admits_read_only_without_streaming_the_payload() {
    let bytes = fixture_package("content-id-v21");
    assert_eq!(
        hex::encode(sha256(&bytes)),
        "d6c4886ea47c18767a71871815b6b26f3a50a8f6c8cddd3cf92119cdeec907d3"
    );
    let (_dir, mut pkg) = open_fixture_package("content-id-v21");
    let p2 = pkg.payload2_shared().unwrap();
    let declared = p2.content_identity().expect("signed v2.1 declaration");
    assert_eq!(declared.version, crate::content::VERSION_V21);
    assert_eq!(declared.sections, crate::content::SECTIONS_V2.to_vec());
    assert_eq!(declared.items.len(), 5);
    assert_eq!(declared.hex(), AUTH_CONTENT_ID_V21);
    assert!(!p2.is_authenticated());

    let report = pkg
        .admit_payload2(&authenticity_key(), AdmissionOptions::readonly(None))
        .expect("v2.1 table admits");
    assert!(report.verified);
    assert!(!report.deferred);
    assert_eq!(p2.verification_status(), VerificationStatus::Declared);
    assert!(p2.is_authenticated());
    assert!(
        !p2.is_fully_verified(),
        "a table+witness proof is not the full streaming pass"
    );
    assert_eq!(
        p2.full_pass_bytes(),
        0,
        "the cheap path must not run the complete streaming pass"
    );
    assert!(
        report.bytes_hashed < 64 * 1024,
        "the signed table path read {} B",
        report.bytes_hashed
    );
    assert_eq!(
        std::fs::metadata(p2.synthetic_path()).unwrap().len(),
        0,
        "table admission must not materialize the image"
    );
    let content = pkg.verify_content(&authenticity_key()).unwrap();
    assert!(content.verified);
    assert_eq!(content.declared_hex().as_deref(), Some(AUTH_CONTENT_ID_V21));
    assert_eq!(
        content.recomputed_hex().as_deref(),
        Some(AUTH_CONTENT_ID_V21)
    );

    // The explicit full pass still re-derives every slice and records the
    // volume it actually read.
    let bodies = pkg.authenticate_payload2(&authenticity_key()).unwrap();
    assert_eq!(bodies, 4);
    assert_eq!(p2.verification_status(), VerificationStatus::Verified);
    assert!(p2.full_pass_bytes() > 0);
}

#[test]
fn a_tampered_v21_witness_is_refused_before_the_digest_is_accepted() {
    let bytes = fixture_package("content-id-v21");
    let (dir, path) = write(&bytes);
    let pkg = crate::Package::open(&path).expect("fixture parses");
    let p2 = pkg.payload2_shared().unwrap();
    let declared = p2.content_identity().expect("signed declaration");
    let item = declared
        .items
        .iter()
        .find(|item| item.section == "storage" && item.nbytes >= 1)
        .expect("fixture has a storage record");
    let location = p2
        .locations
        .iter()
        .find(|location| location.id == item.payload_id)
        .expect("the record names a located payload");
    let tensor = location.tensor.clone();
    let offset = usize::try_from(item.offset).unwrap();
    std::fs::remove_dir_all(dir).ok();

    for (edge, delta) in [("prefix", 0u64), ("suffix", item.nbytes - 1)] {
        let mutant = mutate_tensor(tensors(&bytes), &tensor, |data| {
            data[offset + usize::try_from(delta).unwrap()] ^= 1;
        });
        let (dir, path) = write(&mutant);
        let pkg = crate::Package::open(&path).expect("mutant parses");
        let error = pkg
            .admit_payload2(&authenticity_key(), AdmissionOptions::readonly(None))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("differs from its recorded") && error.contains("witness"),
            "{edge} witness: {error}"
        );
        assert!(
            !pkg.payload2_shared().unwrap().is_authenticated(),
            "a refused {edge} witness must not admit the package"
        );
        std::fs::remove_dir_all(dir).ok();
    }
}

#[test]
fn a_re_signed_v21_table_that_does_not_compose_is_refused() {
    let mutant = v21_declaration_mutant(|declaration| {
        declaration.items[0].digest[0] ^= 1;
    });
    let (dir, path) = write(&mutant);
    let pkg = crate::Package::open(&path).expect("mutant parses");
    let error = pkg
        .admit_payload2(&authenticity_key(), AdmissionOptions::readonly(None))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("v2.1 digest does not match its recorded per-slice digests"),
        "{error}"
    );
    assert!(!pkg.payload2_shared().unwrap().is_authenticated());
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn a_v21_table_with_an_extra_or_missing_record_is_refused() {
    let extra = v21_declaration_mutant(|declaration| {
        let mut record = declaration.items[0].clone();
        record.name = "zzz-extra".into();
        declaration.items.push(record);
        crate::content::sort_identity_items(&mut declaration.items);
    });
    let (dir, path) = write(&extra);
    let pkg = crate::Package::open(&path).expect("extra-record mutant parses");
    let error = pkg
        .admit_payload2(&authenticity_key(), AdmissionOptions::readonly(None))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("does not describe exactly the package's slices"),
        "{error}"
    );
    std::fs::remove_dir_all(dir).ok();

    let missing = v21_declaration_mutant(|declaration| {
        declaration.items.remove(0);
    });
    let (dir, path) = write(&missing);
    let pkg = crate::Package::open(&path).expect("missing-record mutant parses");
    let error = pkg
        .admit_payload2(&authenticity_key(), AdmissionOptions::readonly(None))
        .unwrap_err()
        .to_string();
    assert!(error.contains("has no digest record"), "{error}");
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn a_v21_asset_digest_disagreement_is_refused() {
    let mutant = v21_declaration_mutant(|declaration| {
        let asset = declaration
            .items
            .iter_mut()
            .find(|item| item.section == "assets")
            .expect("fixture has an asset record");
        asset.digest[0] ^= 1;
    });
    let (dir, path) = write(&mutant);
    let pkg = crate::Package::open(&path).expect("asset mutant parses");
    let error = pkg
        .admit_payload2(&authenticity_key(), AdmissionOptions::readonly(None))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("asset tokenizer: sha256 mismatch"),
        "{error}"
    );
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn v21_carrier_rules_are_refused_at_open() {
    let v3 = content_declaration(
        crate::content::VERSION_V21,
        "sha256",
        &[0u8; 32],
        &crate::content::SECTIONS_V2,
    );
    let in_field_13 = resign_publisher(&fixture_package("control"), |publisher| {
        put_bytes(publisher, 13, &v3);
    });
    let (_dir, path) = write(&in_field_13);
    let error = match crate::Package::open(&path) {
        Ok(_) => panic!("v2.1 in field 13 must fail open"),
        Err(error) => error.to_string(),
    };
    assert!(error.contains("v2.1 is carried in field 13"), "{error}");

    let v2 = content_declaration(
        crate::content::VERSION_V2,
        "sha256",
        &[0u8; 32],
        &crate::content::SECTIONS_V2,
    );
    let in_field_14 = resign_publisher(&fixture_package("control"), |publisher| {
        put_bytes(publisher, 14, &v2);
    });
    let (_dir, path) = write(&in_field_14);
    let error = match crate::Package::open(&path) {
        Ok(_) => panic!("v2 in field 14 must fail open"),
        Err(error) => error.to_string(),
    };
    assert!(error.contains("is carried in the v2.1 field"), "{error}");

    let both = resign_publisher(&fixture_package("control"), |publisher| {
        put_bytes(publisher, 13, &v2);
        put_bytes(publisher, 14, &v3);
    });
    let (_dir, path) = write(&both);
    let error = match crate::Package::open(&path) {
        Ok(_) => panic!("two declarations must fail open"),
        Err(error) => error.to_string(),
    };
    assert!(error.contains("occurs more than once"), "{error}");
}

#[test]
fn v1_and_v2_declarations_keep_the_full_streaming_pass() {
    for (name, version, digest) in [
        ("content-id", crate::content::VERSION, AUTH_CONTENT_ID),
        (
            "content-id-v2",
            crate::content::VERSION_V2,
            AUTH_CONTENT_ID_V2,
        ),
    ] {
        let (_dir, mut pkg) = open_fixture_package(name);
        let p2 = pkg.payload2_shared().unwrap();
        let declared = p2.content_identity().expect("signed declaration");
        assert_eq!(declared.version, version, "{name} version");
        assert_eq!(declared.hex(), digest, "{name} digest");
        assert!(declared.items.is_empty(), "{name} carries no v2.1 table");
        let report = pkg
            .admit_payload2(&authenticity_key(), AdmissionOptions::readonly(None))
            .expect("v1/v2 admission");
        assert!(report.verified, "{name}");
        assert!(
            report.bytes_hashed > 0,
            "{name} must still hash the stored bytes"
        );
        assert_eq!(
            p2.verification_status(),
            VerificationStatus::Verified,
            "{name}"
        );
        let content = pkg.verify_content(&authenticity_key()).unwrap();
        assert!(content.verified, "{name}");
        assert_eq!(content.declared_hex().as_deref(), Some(digest), "{name}");
    }
}

/// The 1 GiB synthetic from flarepack #169's harness: a v2.1 package whose
/// weight body is 1 GiB. The cheap admission must read only the signed
/// table and the witness windows, while `authenticate` must stream the
/// whole payload. Ignored by default because it allocates 1 GiB; run with
/// `cargo test --release -p ember-core -- --ignored a_one_gib_v21`.
#[test]
#[ignore = "1 GiB synthetic; run explicitly with --ignored"]
fn a_one_gib_v21_package_admits_without_streaming_its_weights() {
    let built = fixture(&Opts {
        weights_bytes: 1 << 30,
        ..Opts::good()
    });
    let bytes = declare_v21(&built.bytes);
    let (dir, path) = write(&bytes);
    let pkg = crate::Package::open(&path).expect("1 GiB fixture parses");
    let p2 = pkg.payload2_shared().unwrap();
    assert!(p2.payload_len >= 1 << 30);
    let report = pkg
        .admit_payload2(&builder_publisher_key(), AdmissionOptions::readonly(None))
        .expect("v2.1 table admits 1 GiB");
    assert!(report.verified);
    assert_eq!(p2.verification_status(), VerificationStatus::Declared);
    assert_eq!(p2.full_pass_bytes(), 0);
    assert!(
        report.bytes_hashed < 64 << 20,
        "cheap admission read {} B of a {} B payload",
        report.bytes_hashed,
        p2.payload_len
    );
    let bodies = pkg.authenticate_payload2(&builder_publisher_key()).unwrap();
    assert!(bodies >= 3);
    assert!(
        p2.full_pass_bytes() >= 1 << 30,
        "the explicit full pass must stream the weight body: {} B",
        p2.full_pass_bytes()
    );
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn the_exported_abi5_manifest_passes_the_signed_schema_before_payload_lookup() {
    // The real Gemma 4 E2B export's manifest only; its 9.3 GB payload is
    // not committed. Authentication must accept the signed package,
    // deployment and rank bodies and then fail on the missing payload
    // location, never on a schema rule.
    let manifest = exported_manifest();
    let mut locations = Vec::new();
    put_u64(&mut locations, 1, FORMAT_VERSION as u64);
    let bytes = build_container(&manifest, &locations, None, &[]);
    let (_dir, path) = write(&bytes);
    let mut pkg = crate::Package::open(&path).expect("real manifest parses");
    let error = pkg
        .verify_serving(&EXPORTED_PUBLISHER)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("no location") || error.contains("which the container does not hold"),
        "{error}"
    );
    assert!(!pkg.payload2_shared().unwrap().is_authenticated());
}

#[test]
fn a_cached_authentication_does_not_accept_a_second_publisher() {
    let (_dir, pkg) = open_fixture_package("control");
    pkg.authenticate_payload2(&authenticity_key()).unwrap();
    let error = pkg
        .authenticate_payload2(&[0xABu8; 32])
        .unwrap_err()
        .to_string();
    assert!(error.contains("does not sign this package"), "{error}");
    assert!(pkg.payload2_shared().unwrap().is_authenticated());
}

#[test]
fn a_rank_the_payload_does_not_sign_is_refused_before_authentication() {
    let (_dir, mut pkg) = open_fixture_package("control");
    let error = pkg
        .verify_serving_rank(&authenticity_key(), 1)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("no signed rank group covers rank 1"),
        "{error}"
    );
    assert!(
        !pkg.payload2_shared().unwrap().is_authenticated(),
        "the rank check runs before materialization"
    );
}

#[test]
fn a_wrong_publisher_does_not_authenticate_the_control() {
    let (_dir, pkg) = open_fixture_package("control");
    let error = pkg
        .authenticate_payload2(&[0xABu8; 32])
        .unwrap_err()
        .to_string();
    assert!(error.contains("does not sign this package"), "{error}");
    assert!(!pkg.payload2_shared().unwrap().is_authenticated());
}

#[test]
fn a_flipped_signature_byte_is_refused_by_name() {
    let raw = fixture_package("control");
    let tensors = tensors(&raw);
    let manifest = &tensors.iter().find(|(name, _)| name == MANIFEST).unwrap().1;
    let envelope = Msg::new(manifest);
    let signature = envelope.msgs(7).unwrap()[0]
        .bytes(4)
        .unwrap()
        .unwrap()
        .to_vec();
    let at = manifest
        .windows(signature.len())
        .position(|window| window == signature)
        .expect("rank signature is present verbatim");
    let mutant = mutate_tensor(tensors, MANIFEST, |manifest| manifest[at] ^= 1);
    let (_dir, pkg, result) = authenticate_bytes(&mutant);
    let error = result.unwrap_err().to_string();
    assert!(
        error.contains("payload-format-2 signature invalid"),
        "{error}"
    );
    assert!(!pkg.payload2_shared().unwrap().is_authenticated());
}

#[test]
fn a_flipped_signed_body_byte_is_refused_by_name() {
    let raw = fixture_package("control");
    let tensors = tensors(&raw);
    let mutant = mutate_tensor(tensors, MANIFEST, |manifest| {
        let needle = b"upstream/fixture-payload2";
        let at = manifest
            .windows(needle.len())
            .position(|window| window == needle)
            .expect("signed model identity is present");
        manifest[at] ^= 1;
    });
    let (_dir, pkg, result) = authenticate_bytes(&mutant);
    let error = result.unwrap_err().to_string();
    assert!(
        error.contains("payload-format-2 signature invalid"),
        "{error}"
    );
    assert!(!pkg.payload2_shared().unwrap().is_authenticated());
}

#[test]
fn a_flipped_weight_byte_is_refused_by_name() {
    let raw = fixture_package("control");
    let tensors = tensors(&raw);
    let mutant = mutate_tensor(tensors, "weights", |weights| weights[0] ^= 1);
    let (_dir, pkg, result) = authenticate_bytes(&mutant);
    let error = result.unwrap_err().to_string();
    assert!(error.contains("content verification failed"), "{error}");
    assert!(!pkg.payload2_shared().unwrap().is_authenticated());
}

#[test]
fn a_flipped_initializer_global_byte_is_refused_by_name() {
    let raw = fixture_package("control");
    let tensors = tensors(&raw);
    let mutant = mutate_tensor(tensors, "global", |global| global[0] ^= 1);
    let (_dir, pkg, result) = authenticate_bytes(&mutant);
    let error = result.unwrap_err().to_string();
    assert!(error.contains("content verification failed"), "{error}");
    assert!(!pkg.payload2_shared().unwrap().is_authenticated());
}

#[test]
fn a_flipped_zstd_chunk_is_refused_before_decode() {
    let raw = fixture_package("control");
    let tensors = tensors(&raw);
    let mutant = mutate_tensor(tensors, "deployments.sm120-tp1.rank-0.graphs", |graph| {
        graph[0] ^= 1
    });
    let (_dir, pkg, result) = authenticate_bytes(&mutant);
    let error = result.unwrap_err().to_string();
    assert!(error.contains("chunk 0 sha256 mismatch"), "{error}");
    let p2 = pkg.payload2_shared().unwrap();
    assert!(!p2.is_authenticated());
    // Verification streams every stored byte before any write, so a bad
    // chunk is refused with nothing materialized — where the old
    // interleaved write loop left the 120-byte initializer prefix
    // readable through `synthetic_path()`.
    assert_eq!(
        std::fs::metadata(p2.synthetic_path()).unwrap().len(),
        0,
        "a late resource failure must not publish a partial image"
    );
    assert!(!p2.synthetic_path().with_extension("partial").exists());
}

#[test]
fn a_truncated_executable_resource_is_refused_by_name() {
    let raw = fixture_package("control");
    let tensors = tensors(&raw);
    let mutant = mutate_tensor(tensors, "deployments.sm120-tp1.rank-0.graphs", |graph| {
        graph.truncate(10)
    });
    let (_dir, pkg, result) = authenticate_bytes(&mutant);
    let error = result.unwrap_err().to_string();
    assert!(error.contains("executable resource 2"), "{error}");
    assert!(error.contains("holds 10 B"), "{error}");
    // The resource extent is discovered while the stored chain streams,
    // before any byte is written: the published image stays the empty
    // file created at open.
    let p2 = pkg.payload2_shared().unwrap();
    assert!(!p2.is_authenticated());
    assert_eq!(
        std::fs::metadata(p2.synthetic_path()).unwrap().len(),
        0,
        "a truncated resource must not publish a partial image"
    );
    assert!(!p2.synthetic_path().with_extension("partial").exists());
}

#[test]
fn witness_ring_matches_direct_windows_across_sizes_and_splits() {
    let w = crate::content::WITNESS_BYTES as usize;
    let sizes = [0usize, 1, 7, w - 1, w, w + 1, 2 * w - 1, 2 * w, 2 * w + 1, 65_536 + 17];
    let splits = [1usize, 13, 512, w - 1, w, w + 1, 16_384];
    for size in sizes {
        let data: Vec<u8> = (0..size)
            .map(|i| ((i.wrapping_mul(131) ^ (i >> 3) ^ 0x5a) & 0xff) as u8)
            .collect();
        let digest = sha256(&data);
        let win = size.min(w);
        let expected_prefix = sha256(&data[..win]);
        let expected_suffix = sha256(&data[size - win..]);
        for split in splits {
            let mut ring = WitnessRing::new();
            for chunk in data.chunks(split) {
                ring.update(chunk);
            }
            let (prefix, suffix) = ring.finish_with_digest(digest);
            assert_eq!(
                prefix, expected_prefix,
                "prefix mismatch for size={size} split={split}"
            );
            assert_eq!(
                suffix, expected_suffix,
                "suffix mismatch for size={size} split={split}"
            );
        }
    }
}

#[test]
fn v21_parallel_storage_slices_match_sequential_and_preserve_error_precedence() {
    // 24 independent 2 KiB slices (>= 16 triggers parallel witness workers and
    // exercises the <= WITNESS_BYTES single-read deduplication).
    let built = fixture(&Opts {
        weight_payloads: 24,
        weights_bytes: 2048,
        ..Opts::good()
    });
    let bytes = declare_v21(&built.bytes);
    let (dir, path) = write(&bytes);
    let key = builder_publisher_key();

    // Exact parity between 1 worker and 4 workers in both full (table=None)
    // and table+witness (table=Some) modes.
    let pkg_seq = crate::Package::open(&path).unwrap();
    let p2_seq = pkg_seq.payload2_shared().unwrap();
    let decl = p2_seq.content_identity().unwrap();
    p2_seq.set_payload_hash_workers(1);
    let mut s_seq = p2_seq.new_sources().unwrap();
    let (full_seq, mut recs_seq) = p2_seq.content_id_v21_over_sources(&mut s_seq, None).unwrap();
    let (tbl_seq, mut tbl_recs_seq) = p2_seq
        .content_id_v21_over_sources(&mut s_seq, Some(&decl.items))
        .unwrap();

    let pkg_par = crate::Package::open(&path).unwrap();
    let p2_par = pkg_par.payload2_shared().unwrap();
    p2_par.set_payload_hash_workers(4);
    let mut s_par = p2_par.new_sources().unwrap();
    let (full_par, mut recs_par) = p2_par.content_id_v21_over_sources(&mut s_par, None).unwrap();
    let (tbl_par, mut tbl_recs_par) = p2_par
        .content_id_v21_over_sources(&mut s_par, Some(&decl.items))
        .unwrap();

    crate::content::sort_identity_items(&mut recs_seq);
    crate::content::sort_identity_items(&mut recs_par);
    crate::content::sort_identity_items(&mut tbl_recs_seq);
    crate::content::sort_identity_items(&mut tbl_recs_par);
    assert_eq!(full_seq, full_par);
    assert_eq!(recs_seq, recs_par);
    assert_eq!(tbl_seq, tbl_par);
    assert_eq!(tbl_recs_seq, tbl_recs_par);
    assert_eq!(full_par, decl.digest);
    assert_eq!(tbl_par, decl.digest);

    // Small <= 4 KiB slices are read once (not twice) during readonly admission.
    let pkg_admit = crate::Package::open(&path).unwrap();
    pkg_admit.payload2_shared().unwrap().set_payload_hash_workers(4);
    let report = pkg_admit
        .admit_payload2(&key, AdmissionOptions::readonly(None))
        .unwrap();
    assert!(report.bytes_hashed > 0);
    assert!(
        report.bytes_hashed < 24 * 2048 + 4096,
        "24 x 2 KiB slices must not be read twice: read {} B",
        report.bytes_hashed
    );

    // Full authenticate caches witnesses in PayloadDigests so step 6 does not
    // re-read any whole-payload witness from disk.
    let pkg_auth = crate::Package::open(&path).unwrap();
    let p2_auth = pkg_auth.payload2_shared().unwrap();
    p2_auth.set_payload_hash_workers(4);
    pkg_auth.authenticate_payload2(&key).unwrap();
    let s_auth = p2_auth.new_sources().unwrap();
    let rank0_descs = &p2_auth.rank_views()[0].descriptors;
    let whole_slices: Vec<&PayloadSlice> = p2_auth
        .rank_views()[0]
        .steps
        .iter()
        .filter_map(|step| match &step.op {
            MaterializeOp::Slice(src)
                if src.slice.offset == 0
                    && rank0_descs.get(&src.slice.payload_id) == Some(&src.slice.nbytes) =>
            {
                Some(&src.slice)
            }
            _ => None,
        })
        .collect();
    assert!(
        whole_slices.len() >= 24,
        "expected >= 24 whole-payload slices, got {}",
        whole_slices.len()
    );
    assert_eq!(
        s_auth.uncached_v21_slice_count(whole_slices, rank0_descs),
        0,
        "authenticate must populate cached witnesses for every whole-payload slice"
    );

    // Lowest-index error precedence when two distinct storage slices fail in
    // parallel: choose two slices with distinct error tags and backing tensors.
    let rank0 = &p2_seq.rank_views()[0];
    let storage_steps: Vec<(&str, &PayloadSlice)> = rank0
        .steps
        .iter()
        .filter_map(|step| match &step.op {
            MaterializeOp::Slice(src) => Some((step.file.as_str(), &src.slice)),
            _ => None,
        })
        .collect();
    let tag_of = |name: &str, slice: &PayloadSlice| {
        format!(
            "storage/{name} ({}..{})",
            slice.offset,
            slice.offset + slice.nbytes
        )
    };
    let (high_name, high_slice) = *storage_steps.last().unwrap();
    let high_tag = tag_of(high_name, high_slice);
    let (low_name, low_slice) = storage_steps
        .iter()
        .copied()
        .find(|&(name, slice)| {
            slice.payload_id != high_slice.payload_id && tag_of(name, slice) != high_tag
        })
        .expect("fixture has two distinguishable storage slices");
    let low_tag = tag_of(low_name, low_slice);
    let low_tensor = p2_seq
        .locations
        .iter()
        .find(|l| l.id == low_slice.payload_id)
        .unwrap()
        .tensor
        .clone();
    let high_tensor = p2_seq
        .locations
        .iter()
        .find(|l| l.id == high_slice.payload_id)
        .unwrap()
        .tensor
        .clone();
    let low_off = usize::try_from(low_slice.offset).unwrap();
    let high_off = usize::try_from(high_slice.offset).unwrap();
    let mutant = mutate_tensor(
        tensors(&mutate_tensor(tensors(&bytes), &low_tensor, |d| {
            d[low_off] ^= 1;
        })),
        &high_tensor,
        |d| d[high_off] ^= 1,
    );
    let (mdir, mpath) = write(&mutant);
    let mpkg_seq = crate::Package::open(&mpath).unwrap();
    mpkg_seq.payload2_shared().unwrap().set_payload_hash_workers(1);
    let err_seq = mpkg_seq
        .admit_payload2(&key, AdmissionOptions::readonly(None))
        .unwrap_err()
        .to_string();
    let mpkg_par = crate::Package::open(&mpath).unwrap();
    mpkg_par.payload2_shared().unwrap().set_payload_hash_workers(4);
    let err_par = mpkg_par
        .admit_payload2(&key, AdmissionOptions::readonly(None))
        .unwrap_err()
        .to_string();
    assert_eq!(err_par, err_seq, "parallel error must match sequential");
    assert!(
        err_par.contains(&low_tag) && !err_par.contains(&high_tag),
        "parallel v2.1 witness must report lowest failing slice {low_tag}, not {high_tag}: {err_par}"
    );
    std::fs::remove_dir_all(dir).ok();
    std::fs::remove_dir_all(mdir).ok();
}

#[test]
fn v21_large_resources_above_4mib_match_sequential_and_preserve_error_precedence() {
    // 3 x 5 MiB decoded modules exceed the old 4 MiB parallel cliff and exercise
    // the 16 MiB / 64 MiB pipelined parallel resource window.
    let built = fixture(&Opts {
        shared_module_spans: 3,
        module_bytes: 5 * 1024 * 1024,
        ..Opts::good()
    });
    let bytes = declare_v21(&built.bytes);
    let (dir, path) = write(&bytes);

    let pkg_seq = crate::Package::open(&path).unwrap();
    let p2_seq = pkg_seq.payload2_shared().unwrap();
    let decl = p2_seq.content_identity().unwrap();
    p2_seq.set_payload_hash_workers(1);
    let mut s_seq = p2_seq.new_sources().unwrap();
    let (d_seq, _) = p2_seq
        .content_id_v21_over_sources(&mut s_seq, Some(&decl.items))
        .unwrap();

    let pkg_par = crate::Package::open(&path).unwrap();
    let p2_par = pkg_par.payload2_shared().unwrap();
    p2_par.set_payload_hash_workers(3);
    let mut s_par = p2_par.new_sources().unwrap();
    let (d_par, _) = p2_par
        .content_id_v21_over_sources(&mut s_par, Some(&decl.items))
        .unwrap();
    assert_eq!(d_seq, d_par);
    assert_eq!(d_par, decl.digest);

    // Corrupt two different compressed module spans in the shared kernel tensor
    // and assert the pipelined parallel decoder reports the lower-index module.
    let rank0 = &p2_seq.rank_views()[0];
    let mut modules: Vec<(&str, &Resource)> = rank0
        .body
        .modules
        .iter()
        .map(|m| (m.name.as_str(), &rank0.body.resources[m.cubin as usize]))
        .collect();
    modules.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
    let low_res = modules[0].1;
    let high_res = modules[2].1;
    assert_eq!(low_res.stored.payload_id, high_res.stored.payload_id);
    let tensor_name = p2_seq
        .locations
        .iter()
        .find(|l| l.id == low_res.stored.payload_id)
        .unwrap()
        .tensor
        .clone();
    let low_off = usize::try_from(low_res.stored.offset).unwrap();
    let high_off = usize::try_from(high_res.stored.offset).unwrap();
    let low_id = low_res.resource_id;
    let high_id = high_res.resource_id;
    let mutant = mutate_tensor(tensors(&bytes), &tensor_name, |d| {
        d[low_off] ^= 0xff;
        d[high_off] ^= 0xff;
    });
    let (mdir, mpath) = write(&mutant);
    let mpkg = crate::Package::open(&mpath).unwrap();
    let mp2 = mpkg.payload2_shared().unwrap();
    mp2.set_payload_hash_workers(3);
    let mut ms = mp2.new_sources().unwrap();
    let err = mp2
        .content_id_v21_over_sources(&mut ms, Some(&decl.items))
        .unwrap_err()
        .to_string();
    assert!(
        err.contains(&format!("executable resource {low_id}"))
            && !err.contains(&format!("executable resource {high_id}")),
        "pipelined window must report lower-index resource {low_id}, not {high_id}: {err}"
    );
    std::fs::remove_dir_all(dir).ok();
    std::fs::remove_dir_all(mdir).ok();
}
