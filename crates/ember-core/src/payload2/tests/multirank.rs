//! Derived identity, multi-rank and ABI-6 tests.

use super::*;

#[test]
fn the_derived_identity_hashes_signed_digests_and_changes_with_each_one() {
    let (base_dir, base) = derived_fixture(&Opts::good());
    assert_eq!(base.identity.version, crate::content::VERSION_V2);
    assert_eq!(base.kind(), crate::content::DERIVED_KIND);
    assert_eq!(base.identity.sections, crate::content::SECTIONS_V2.to_vec());
    // Metadata only: the tiny fixture is mostly signed metadata, but the
    // derivation reads no stored payload byte and hashes only ~100 B of
    // digest material per item. The real package's exact volume is printed
    // by its boot line.
    assert!(base.bytes_hashed < 4096, "{}", base.bytes_hashed);

    let variants = [
        (
            "a changed graph digest",
            Opts {
                graph_chunk_seed: Some(0x91),
                ..Opts::good()
            },
        ),
        (
            "a changed kernel digest",
            Opts {
                kernel_chunk_seed: Some(0x92),
                ..Opts::good()
            },
        ),
        (
            "a changed asset digest",
            Opts {
                asset_sha_seed: Some(0x93),
                ..Opts::good()
            },
        ),
        (
            "a changed declared capacity",
            Opts {
                page_tokens: Some(256),
                ..Opts::good()
            },
        ),
        (
            "a changed executable payload descriptor digest",
            Opts {
                resource_descriptor_seed: Some(0x94),
                ..Opts::good()
            },
        ),
        (
            "a changed weight payload descriptor digest",
            Opts {
                weights_descriptor_seed: Some(0x95),
                ..Opts::good()
            },
        ),
    ];
    let mut seen = std::collections::BTreeSet::from([base.identity.digest]);
    for (what, opts) in variants {
        let (_dir, derived) = derived_fixture(&opts);
        assert!(
            seen.insert(derived.identity.digest),
            "{what} did not change the derived identity"
        );
        assert_eq!(derived.bytes_hashed, base.bytes_hashed);
    }
    let _ = base_dir;
}

#[test]
fn the_derived_rank_set_identity_agrees_across_rank_processes_and_is_not_the_declared_id() {
    let base = fixture_file("abi5-ple-spec-tp2.safetensors");
    let (first_dir, first_path) = write(&base);
    let first_pkg = crate::Package::open(&first_path).expect("fixture parses");
    let first = first_pkg
        .payload2_shared()
        .expect("payload-2")
        .derive_content_id()
        .expect("derive rank 0 process");
    assert_eq!(first.identity.version, crate::content::VERSION_V2);
    assert_eq!(first.identity.sections, crate::content::SECTIONS_V2.to_vec());
    assert_eq!(first.kind(), crate::content::DERIVED_KIND);
    assert_eq!(
        first_pkg.payload2_shared().unwrap().rank_views().len(),
        2,
        "the fixture is the two-rank set"
    );
    // The v2 derivation is metadata-only even for a package whose
    // materialized storage is orders of magnitude larger.
    assert!(
        first.bytes_hashed < 65536,
        "the rank-set derivation hashed {} B of metadata",
        first.bytes_hashed
    );

    // A second rank process opens the same signed package independently
    // and derives the same package-wide value without hashing its own
    // view. This is the two-rank agreement proof.
    let (second_dir, second_path) = write(&base);
    let second_pkg = crate::Package::open(&second_path).expect("fixture parses");
    let second = second_pkg
        .payload2_shared()
        .expect("payload-2")
        .derive_content_id()
        .expect("derive rank 1 process");
    assert_eq!(
        first.identity.digest, second.identity.digest,
        "both rank processes must derive one package-wide value"
    );
    assert_eq!(first.bytes_hashed, second.bytes_hashed);

    // The derived digest is a different identity kind from the plaintext
    // v2 declaration; a declared package keeps its declaration and this
    // fast path never shadows it.
    let first_p2 = first_pkg.payload2_shared().unwrap();
    let mut sources = Sources::new(&first_p2.primary).expect("sources");
    let recomputed = first_p2
        .content_id_v2_over_sources(&mut sources)
        .expect("plaintext v2 computation")
        .0;
    assert_ne!(
        first.identity.digest, recomputed,
        "derived-v2 must not masquerade as the plaintext v2 declaration"
    );

    // Rank 1 is part of the derived rank set: changing its signed chunk
    // digest changes the package-wide value, so rank 1's process does not
    // need to hash its own view to be represented.
    let mutant = repack(
        tensors(&base)
            .into_iter()
            .map(|(name, data)| {
                if name == MANIFEST {
                    (name, mutate_second_rank_chunk(&data))
                } else {
                    (name, data)
                }
            })
            .collect(),
    );
    let (third_dir, third_path) = write(&mutant);
    let third_pkg = crate::Package::open(&third_path).expect("mutant parses");
    let third = third_pkg
        .payload2_shared()
        .expect("payload-2")
        .derive_content_id()
        .expect("derive mutant");
    assert_ne!(
        first.identity.digest, third.identity.digest,
        "rank 1's signed digest must be part of the rank-set identity"
    );
    let _ = (first_dir, second_dir, third_dir);
}

#[test]
fn streaming_digests_match_the_materialized_digests() {
    // v1: the exported single-rank control and the declared fixture.
    for name in ["control", "content-id"] {
        let (_dir, pkg) = open_fixture_package(name);
        let p2 = pkg.payload2_shared().unwrap();
        let streamed = p2.recompute_content_id().unwrap();
        let materialized = in_memory_content_id(p2.as_ref()).unwrap();
        assert_eq!(streamed, materialized, "streamed != materialized: {name}");
    }
    // v2: the signed two-rank prepared package. Authentication streams
    // the whole rank set; its digest must equal both the signed
    // declaration and the materialized computation.
    let (_dir, pkg) = write_fixture_file("abi5-ple-spec-tp2-prepared.safetensors");
    pkg.authenticate_payload2(&tp2_key()).unwrap();
    let p2 = pkg.payload2_shared().unwrap();
    let verification = p2.content_verification();
    assert!(
        verification.verified,
        "the prepared fixture declares its id"
    );
    let materialized = in_memory_content_id(p2.as_ref()).unwrap();
    assert_eq!(
        verification.recomputed,
        Some(materialized),
        "the streamed rank-set digest differs from the materialized one"
    );
}

#[test]
fn lazily_materialized_bytes_match_the_source_slices() {
    // The lazy image must publish byte-identical content to the old
    // whole-image materialization: every planned step of the selected
    // rank, read back through `Package::read_payload`, equals the bytes
    // the old materializer copied or decompressed for that step.
    let (_dir, mut pkg) = write_fixture_file("abi5-ple-spec-tp2.safetensors");
    pkg.authenticate_payload2(&tp2_key()).unwrap();
    let p2 = pkg.payload2_shared().unwrap();
    let mut sources = Sources::new(&p2.primary).unwrap();
    for view in p2.rank_views() {
        for step in &view.steps {
            let mut expected = Vec::new();
            match &step.op {
                MaterializeOp::Slice(slice) => sources
                    .copy_slice_into(
                        &slice.slice,
                        &view.descriptors,
                        &p2.locations,
                        &mut expected,
                    )
                    .unwrap(),
                MaterializeOp::Resource(index) => {
                    expected = sources
                        .decompress_resource(
                            &view.body.resources[*index],
                            &view.descriptors,
                            &p2.locations,
                        )
                        .unwrap();
                }
                MaterializeOp::Asset(index) => {
                    let plan = &p2.asset_plans[*index];
                    sources
                        .copy_slice_into(
                            &plan.source.slice,
                            &p2.descriptors,
                            &p2.locations,
                            &mut expected,
                        )
                        .unwrap();
                }
            }
            let materialized = pkg.read_payload(step.offset, step.size).unwrap();
            assert_eq!(
                materialized, expected,
                "rank {} step {} differs from its source bytes",
                view.rank, step.file
            );
        }
    }
}

#[test]
fn a_tampered_second_rank_slice_fails_by_name() {
    for (tensor, rank) in [("engram.weights-rank-0", 0), ("engram.weights-rank-1", 1)] {
        let tensors = tensors(&fixture_file("abi5-ple-spec-tp2.safetensors"));
        let mutant = mutate_tensor(tensors, tensor, |weights| weights[0] ^= 1);
        let (_dir, path) = write(&mutant);
        let pkg = crate::Package::open(&path).unwrap();
        let error = pkg
            .authenticate_payload2(&tp2_key())
            .unwrap_err()
            .to_string();
        assert!(
            error.contains(&format!("rank {rank} payload")),
            "the refusal must name the tampered rank: {error}"
        );
        assert!(error.contains("content verification failed"), "{error}");
        let p2 = pkg.payload2_shared().unwrap();
        assert!(!p2.is_authenticated());
        assert_eq!(std::fs::metadata(p2.synthetic_path()).unwrap().len(), 0);
    }
}

#[test]
fn a_tampered_second_rank_resource_chunk_fails_by_name() {
    // Corrupt one stored byte of rank 1's first executable resource, at
    // the exact offset its signed slice names. The refusal must name the
    // chunk chain by resource; the two ranks share this stored payload
    // (one cubin tensor), so the failure is attributed to the first rank
    // whose step reads it, and either attribution proves the byte was
    // authenticated rather than skipped.
    let bytes = fixture_file("abi5-ple-spec-tp2.safetensors");
    let (_dir, path) = write(&bytes);
    let pkg = crate::Package::open(&path).unwrap();
    let p2 = pkg.payload2_shared().unwrap();
    let view = p2.rank_view(1).unwrap();
    let resource = &view.body.resources[0];
    let location = p2
        .locations
        .iter()
        .find(|location| location.id == resource.stored.payload_id)
        .expect("the resource payload has a location");
    let mut file = File::open(&path).unwrap();
    let layout = container::read_header(&mut file).unwrap();
    let (tensor_offset, tensor_len) = layout.tensor_abs(&location.tensor).unwrap();
    assert!(
        resource.stored.offset < tensor_len && resource.stored.nbytes <= tensor_len,
        "the slice lies inside its tensor"
    );
    let absolute = tensor_offset + resource.stored.offset;
    let shared = p2
        .rank_view(0)
        .unwrap()
        .body
        .resources
        .iter()
        .any(|candidate| candidate.stored.payload_id == resource.stored.payload_id);
    drop(file);
    let mut bytes = std::fs::read(&path).unwrap();
    bytes[absolute as usize] ^= 1;
    std::fs::write(&path, bytes).unwrap();
    drop(p2);
    drop(pkg);

    let pkg = crate::Package::open(&path).unwrap();
    let error = pkg
        .authenticate_payload2(&tp2_key())
        .unwrap_err()
        .to_string();
    let expected_rank = usize::from(!shared);
    assert!(
        error.contains(&format!("rank {expected_rank} payload"))
            || error.contains("rank 1 payload"),
        "the refusal must name the rank whose step reads the payload: {error}"
    );
    assert!(
        error.contains("executable resource") && error.contains("chunk 0 sha256 mismatch"),
        "{error}"
    );
    assert!(!pkg.payload2_shared().unwrap().is_authenticated());
    assert_eq!(
        std::fs::metadata(pkg.payload2_shared().unwrap().synthetic_path())
            .unwrap()
            .len(),
        0
    );
}

#[test]
fn out_of_order_signed_rank_bodies_are_refused_by_name() {
    // Re-encode the envelope with the two signed rank messages swapped.
    // Both bodies and signatures stay byte-identical and validly signed;
    // only the rank order breaks, and it must be refused by name before
    let manifest = tensors(&fixture_file("abi5-ple-spec-tp2.safetensors"))
        .into_iter()
        .find(|(name, _)| name == MANIFEST)
        .map(|(_, data)| data)
        .unwrap();
    assert_eq!(Msg::new(&manifest).msgs(7).unwrap().len(), 2);
    let signed_ranks: Vec<Vec<u8>> = fields(&manifest)
        .unwrap()
        .iter()
        .filter(|field| field.num == 7)
        .map(|field| field.as_bytes().unwrap().to_vec())
        .collect();
    assert_eq!(signed_ranks.len(), 2);
    let mut swapped = Vec::new();
    let mut emitted = 0usize;
    for field in fields(&manifest).unwrap() {
        if field.num == 7 {
            // Reversed order: the rank-1 message is emitted first.
            let body = &signed_ranks[signed_ranks.len() - 1 - emitted];
            emitted += 1;
            put_bytes(&mut swapped, 7, body);
        } else {
            put_raw_field(&mut swapped, &field);
        }
    }
    assert_eq!(emitted, signed_ranks.len());
    let repacked = repack(
        tensors(&fixture_file("abi5-ple-spec-tp2.safetensors"))
            .into_iter()
            .map(|(name, data)| {
                if name == MANIFEST {
                    (name, swapped.clone())
                } else {
                    (name, data)
                }
            })
            .collect(),
    );
    let (_dir, path) = write(&repacked);
    let pkg = crate::Package::open(&path).unwrap();
    let error = pkg
        .authenticate_payload2(&tp2_key())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("signed rank body 0 declares rank 1")
            || error.contains("signed rank body 1 declares rank 0"),
        "the reordered rank set must be refused by name: {error}"
    );
    assert!(!pkg.payload2_shared().unwrap().is_authenticated());
}

#[test]
fn the_temporary_image_is_bounded_to_the_rank_that_reads() {
    use std::os::unix::fs::MetadataExt;

    let (_dir, mut pkg) = write_fixture_file("abi5-ple-spec-tp2.safetensors");
    let p2 = pkg.payload2_shared().unwrap().clone();
    // A package-wide check authenticates every rank and writes nothing.
    assert_eq!(pkg.verify_serving_all_ranks(&tp2_key()).unwrap(), 2);
    assert_eq!(
        std::fs::metadata(p2.synthetic_path()).unwrap().len(),
        0,
        "verifying every rank must not materialize an image"
    );
    let full_len = p2.payload_len;

    // A rank-1 reader materializes only the step its read intersects:
    // rank 1's weights plane. The file keeps the planned package-global
    // offsets, so its length is the end of that step — never the
    // two-rank layout — and the disk it occupies is one plane's pages.
    let rank1 = p2.rank_view(1).unwrap();
    let table = &rank1.engram.as_ref().unwrap().tables[0];
    let row = table.row_geometry().0;
    let read = pkg.read_payload(table.weights_offset, row).unwrap();
    assert!(!read.is_empty());
    let meta = std::fs::metadata(p2.synthetic_path()).unwrap();
    let plane_end = table.weights_offset + table.weights_bytes;
    assert_eq!(meta.len(), plane_end, "the image ends with the read step");
    assert!(
        plane_end < full_len,
        "a rank-1 read must not touch the rest of the layout"
    );
    assert!(
        meta.blocks() * 512 <= plane_end.div_ceil(4096) * 4096 + 4096,
        "the temp file must cost one plane plus a page of metadata, not {} blocks",
        meta.blocks()
    );

    // A rank-0 reader on a fresh package materializes only rank 0's
    // region, which ends before rank 1's bytes: the image is strictly
    // smaller than the two-rank layout.
    let (_dir2, mut pkg0) = write_fixture_file("abi5-ple-spec-tp2.safetensors");
    pkg0.authenticate_payload2(&tp2_key()).unwrap();
    let p20 = pkg0.payload2_shared().unwrap();
    let rank0 = p20.rank_view(0).unwrap();
    let table0 = &rank0.engram.as_ref().unwrap().tables[0];
    let read0 = pkg0.read_payload(table0.weights_offset, row).unwrap();
    assert!(!read0.is_empty());
    // One row materialized one step: the image ends with that step, not
    // with the rank's whole region.
    let meta0 = std::fs::metadata(p20.synthetic_path()).unwrap();
    assert_eq!(
        meta0.len(),
        table0.weights_offset + table0.weights_bytes,
        "the image ends with the read step"
    );
    // A rank-0 serve reads its whole region; the image then ends with
    // rank 0's last step, still strictly inside the two-rank layout.
    for step in &rank0.steps {
        let bytes = pkg0.read_payload(step.offset, step.size).unwrap();
        assert_eq!(bytes.len() as u64, step.size);
    }
    let rank0_end = p20
        .steps
        .iter()
        .filter(|step| match step.scope {
            StepScope::Rank(rank) => rank == 0,
            StepScope::Package => true,
        })
        .map(|step| step.offset + step.size)
        .max()
        .unwrap();
    let meta0 = std::fs::metadata(p20.synthetic_path()).unwrap();
    assert_eq!(meta0.len(), rank0_end);
    assert!(
        rank0_end < p20.payload_len,
        "a rank-0 read must not touch rank 1's region"
    );
    // Reading the other rank afterwards is legal and grows the image.
    let other = pkg0.read_payload(table.weights_offset, row).unwrap();
    assert_eq!(read0.len(), other.len());
    assert_ne!(read0, other, "the two ranks stage different shards");
}

#[test]
fn an_unplanned_range_is_refused_rather_than_served_as_holes() {
    let (_dir, mut pkg) = write_fixture_file("abi5-ple-spec-tp2.safetensors");
    pkg.authenticate_payload2(&tp2_key()).unwrap();
    let p2 = pkg.payload2_shared().unwrap();
    // A gapless planned layout covers every in-bounds range, so an
    // out-of-image read is the only shape left: past the last step.
    let error = pkg
        .read_payload(p2.payload_len + 1, 4)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("ends at") && error.contains("payload is"),
        "{error}"
    );
}

#[test]
fn an_authentic_wrong_decoded_length_is_refused_by_name() {
    let error = fixture_error("wrong-decoded-length").to_string();
    assert!(error.contains("decodes to"), "{error}");
    assert!(error.contains("29 B"), "{error}");
}

#[test]
fn validated_relocations_are_refused_by_name() {
    let error = fixture_error("relocation-valid").to_string();
    assert!(error.contains("payload-relocations"), "{error}");
    assert!(error.contains("1 validated relocation"), "{error}");
}

#[test]
fn an_invalid_relocation_is_refused_by_name() {
    let error = fixture_error("relocation-invalid").to_string();
    assert!(error.contains("payload-relocation"), "{error}");
    assert!(error.contains("outside its"), "{error}");
}

#[test]
fn an_unknown_signature_group_is_refused_by_name() {
    let error = fixture_error("unknown-group").to_string();
    assert!(error.contains("deployment 9"), "{error}");
    assert!(error.contains("signed rank 0"), "{error}");
}

#[test]
fn a_missing_signed_rank_is_refused_by_name() {
    let error = fixture_error("missing-rank").to_string();
    assert!(error.contains("signs no rank"), "{error}");
}

#[test]
fn an_unknown_payload_role_is_refused_by_name() {
    let error = fixture_error("unknown-role").to_string();
    assert!(error.contains("unknown payload role 9"), "{error}");
}

#[test]
fn a_missing_asset_is_refused_by_name() {
    let error = fixture_error("missing-asset").to_string();
    assert!(error.contains("frontend asset tokenizer"), "{error}");
    assert!(error.contains("no location"), "{error}");
}

#[test]
fn verified_derivations_are_refused_and_a_wrong_output_is_named() {
    let valid = fixture_error("derivation-valid").to_string();
    assert!(valid.contains("payload-derivations"), "{valid}");
    assert!(valid.contains("1 verified derivation"), "{valid}");
    let wrong = fixture_error("derivation-wrong-output").to_string();
    assert!(wrong.contains("payload-derivations"), "{wrong}");
    assert!(wrong.contains("content verification failed"), "{wrong}");
}

#[test]
fn abi6_contract3_with_a_24_word_completion_table_preflights() {
    let opts = Opts {
        abi: 6,
        contract: 3,
        completion_capacity: Some(8),
        completion_records: Some(("int64", vec![2, 4, 24])),
        ..Opts::good()
    };
    let (_dir, mut pkg) = open(&opts).unwrap();
    authenticate(&mut pkg);
    let meta = pkg.metadata().unwrap();
    meta.preflight().unwrap();
    assert_eq!(meta.abi_version(), Some(6));
    assert_eq!(meta.as_payload2().unwrap().completion_token_capacity, 8);
}

#[test]
fn abi6_missing_completion_token_capacity_defaults_to_eight() {
    let opts = Opts {
        abi: 6,
        contract: 3,
        completion_records: Some(("int64", vec![2, 4, 24])),
        ..Opts::good()
    };
    let (_dir, mut pkg) = open(&opts).unwrap();
    authenticate(&mut pkg);
    let meta = pkg.metadata().unwrap();
    meta.preflight().unwrap();
    assert_eq!(meta.as_payload2().unwrap().completion_token_capacity, 8);
}

#[test]
fn abi6_zero_completion_token_capacity_means_eight() {
    let opts = Opts {
        abi: 6,
        contract: 3,
        completion_capacity: Some(0),
        completion_records: Some(("int64", vec![2, 4, 24])),
        ..Opts::good()
    };
    let (_dir, mut pkg) = open(&opts).unwrap();
    authenticate(&mut pkg);
    let meta = pkg.metadata().unwrap();
    meta.preflight().unwrap();
    assert_eq!(meta.as_payload2().unwrap().completion_token_capacity, 8);
}

#[test]
fn abi6_declared_capacity_sizes_the_record_row() {
    // `T` is the number of token slots, so the row is `16 + T` words. One,
    // five and eight are the shallowest legal row, the 4-draft package's
    // declaration, and the ABI-5 implicit width.
    for capacity in [1u64, 5, 8] {
        let opts = Opts {
            abi: 6,
            contract: 3,
            completion_capacity: Some(capacity),
            completion_records: Some(("int64", vec![2, 4, 16 + capacity])),
            ..Opts::good()
        };
        let (_dir, mut pkg) = open(&opts).unwrap();
        authenticate(&mut pkg);
        let meta = pkg.metadata().unwrap();
        meta.preflight().unwrap();
        assert_eq!(
            meta.as_payload2().unwrap().completion_token_capacity,
            capacity,
            "T={capacity} opens and preflights"
        );
    }
}

#[test]
fn abi6_shallow_capacity_sizes_the_optional_completion_frames() {
    // The survival frame is one row per draft depth (`T - 1`) and the
    // logprob frame is one position per token slot (`T`).
    let opts = Opts {
        abi: 6,
        contract: 3,
        completion_capacity: Some(5),
        completion_records: Some(("int64", vec![2, 4, 21])),
        completion_survival: Some(vec![2, 4, 4]),
        completion_logprobs: Some(vec![2, 4, 5, 8]),
        ..Opts::good()
    };
    let (_dir, mut pkg) = open(&opts).unwrap();
    authenticate(&mut pkg);
    pkg.metadata().unwrap().preflight().unwrap();

    // The old fixed depth (7) is too wide for a `T = 5` table.
    let err = preflight_error(&Opts {
        abi: 6,
        contract: 3,
        completion_capacity: Some(5),
        completion_records: Some(("int64", vec![2, 4, 21])),
        completion_survival: Some(vec![2, 4, 7]),
        ..Opts::good()
    });
    let text = err.to_string();
    assert!(text.contains("completion_speculative_survival"), "{text}");
    assert!(text.contains("[2, 4, 4]"), "{text}");
}

/// A capacity above eight is a package-level fact an unserved wide graph can
/// force (recipes #49 declares `T = 24` for its W=16/24 copy rounds). The row
/// is still the declared `16 + T`; a served graph wider than the capacity is
/// refused by the execution-shape checks, not by the capacity bound.
#[test]
fn abi6_capacity_above_eight_sizes_a_wider_row() {
    for capacity in [9u64, 16, 24] {
        let (_dir, mut pkg) = open(&Opts {
            abi: 6,
            contract: 3,
            completion_capacity: Some(capacity),
            completion_records: Some(("int64", vec![2, 4, 16 + capacity])),
            ..Opts::good()
        })
        .unwrap();
        authenticate(&mut pkg);
        pkg.metadata().unwrap().preflight().unwrap();
    }
    // A declared capacity with no completion table is not gated on a shape.
    let (_dir, mut pkg) = open(&Opts {
        abi: 6,
        contract: 3,
        completion_capacity: Some(9),
        ..Opts::good()
    })
    .unwrap();
    authenticate(&mut pkg);
    pkg.metadata().unwrap().preflight().unwrap();
}

#[test]
fn abi6_shallow_capacity_refuses_a_wider_record_geometry() {
    let err = preflight_error(&Opts {
        abi: 6,
        contract: 3,
        completion_capacity: Some(5),
        completion_records: Some(("int64", vec![2, 4, 24])),
        ..Opts::good()
    });
    let text = err.to_string();
    assert!(text.contains("completion_records"), "{text}");
    assert!(text.contains("[2, 4, 21]"), "{text}");
}

#[test]
fn abi6_wrong_completion_record_shape_is_refused() {
    let err = preflight_error(&Opts {
        abi: 6,
        contract: 3,
        completion_capacity: Some(8),
        completion_records: Some(("int64", vec![2, 4, 16])),
        ..Opts::good()
    });
    let text = err.to_string();
    assert!(text.contains("completion_records"), "{text}");
    assert!(text.contains("[2, 4, 24]"), "{text}");
}

#[test]
fn abi6_malformed_completion_token_capacity_is_refused() {
    let err = error(&Opts {
        abi: 6,
        contract: 3,
        completion_capacity_malformed: true,
        ..Opts::good()
    });
    assert!(matches!(err, Error::Manifest(_)), "{err:?}");
    assert!(
        err.to_string().contains("completion_token_capacity"),
        "{err}"
    );
}

#[test]
fn abi6_without_a_completion_records_buffer_is_not_gated() {
    let opts = Opts {
        abi: 6,
        contract: 3,
        completion_capacity: Some(8),
        ..Opts::good()
    };
    let (_dir, mut pkg) = open(&opts).unwrap();
    authenticate(&mut pkg);
    pkg.metadata().unwrap().preflight().unwrap();
}

#[test]
fn abi5_completion_record_width_is_fixed() {
    let err = preflight_error(&Opts {
        abi: 5,
        contract: 3,
        completion_capacity: Some(4),
        completion_records: Some(("int64", vec![2, 4, 16])),
        ..Opts::good()
    });
    let text = err.to_string();
    assert!(text.contains("completion_records"), "{text}");
    assert!(
        text.contains("ABI 5")
            && text.contains("24-word record")
            && text.contains("8-word header-only row"),
        "{text}"
    );

    for width in [8, 24] {
        let opts = Opts {
            abi: 5,
            contract: 3,
            completion_capacity: Some(4),
            completion_records: Some(("int64", vec![2, 4, width])),
            ..Opts::good()
        };
        let (_dir, mut pkg) = open(&opts).unwrap();
        authenticate(&mut pkg);
        pkg.metadata().unwrap().preflight().unwrap();
    }
}

#[test]
fn abi6_optional_survival_and_logprobs_must_match_the_geometry() {
    let opts = Opts {
        abi: 6,
        contract: 3,
        completion_capacity: Some(8),
        completion_records: Some(("int64", vec![2, 4, 24])),
        completion_survival: Some(vec![2, 4, 7]),
        completion_logprobs: Some(vec![2, 4, 8, 42]),
        ..Opts::good()
    };
    let (_dir, mut pkg) = open(&opts).unwrap();
    authenticate(&mut pkg);
    pkg.metadata().unwrap().preflight().unwrap();

    let err = preflight_error(&Opts {
        completion_survival: Some(vec![2, 4, 8]),
        ..opts
    });
    assert!(
        err.to_string().contains("completion_speculative_survival"),
        "{err}"
    );
}

#[test]
fn abi6_requires_contract3() {
    let e = error(&Opts {
        abi: 6,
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
        text.contains("ABI 6") && text.contains("contract 2"),
        "{text}"
    );
}

/// Open the two-rank handoff fixture without authenticating it.
fn tp2_fixture() -> (PathBuf, Payload2) {
    let (dir, path) = write(&fixture_file("abi5-ple-spec-tp2.safetensors"));
    let mut file = File::open(&path).unwrap();
    let layout = container::read_header(&mut file).unwrap();
    let p2 = Payload2::open(&path, &layout, &mut file).unwrap();
    (dir, p2)
}

/// Each field mutation below is a package the signed schema must refuse by
/// name. The parse-time walk is the same one rank 0 and every view use, so a
/// rewrite that drops a rule fails here even when the official fixture still
/// admits.
#[test]
fn rank_schema_field_mutations_keep_their_named_refusals() {
    type Mutation = fn(&mut Rank);
    let cases: Vec<(&str, Mutation)> = vec![
        ("power of two", |rank| rank.allocations[0].alignment = 3),
        ("nonzero and unique", |rank| {
            rank.resources[1].resource_id = rank.resources[0].resource_id;
        }),
        ("not a cubin resource", |rank| {
            rank.modules[0].cubin = rank.graphs[0].resource;
        }),
        ("not a graph resource", |rank| {
            rank.graphs[0].resource = rank.modules[0].cubin;
        }),
        ("has no nodes", |rank| rank.graphs[0].node_count = 0),
        ("payload role", |rank| {
            let allocation = rank.allocations[0].name.clone();
            rank.initializers.push(Initializer {
                allocation,
                destination_offset: 0,
                source: PayloadUse {
                    slice: PayloadSlice {
                        payload_id: vec![0; 32],
                        offset: 0,
                        nbytes: 1,
                    },
                    role: 0,
                },
            });
        }),
        ("nonempty and unique", |rank| rank.graphs[0].name.clear()),
        ("nonempty and unique", |rank| {
            rank.modules[0].globals.push(ModuleGlobal {
                symbol: String::new(),
                nbytes: 0,
                contents: PayloadUse {
                    slice: PayloadSlice {
                        payload_id: vec![0; 32],
                        offset: 0,
                        nbytes: 0,
                    },
                    role: 3,
                },
                relocations: Vec::new(),
            });
        }),
        ("invalid symbol", |rank| rank.functions[0].symbol.clear()),
        ("absent module", |rank| {
            rank.functions[0].module = "no-such-module".into();
        }),
        ("no extent", |rank| rank.allocations[0].nbytes = 0),
        ("nonempty and unique", |rank| {
            rank.allocations[0].name.clear()
        }),
    ];
    for (wanted, mutate) in cases {
        let (dir, p2) = tp2_fixture();
        let mut rank = p2.rank_views[0].body.clone();
        mutate(&mut rank);
        let error = super::validation::validate_rank(&rank).expect_err(wanted);
        assert!(
            error.to_string().contains(wanted),
            "wanted {wanted:?}, got {error}"
        );
        std::fs::remove_dir_all(dir).unwrap();
    }
}

/// A view is validated under its own descriptor scope. A slice that rank 0
/// may use but rank 1's signed descriptors do not name must be refused before
/// any page is mapped, and the refusal carries the view's rank.
#[test]
fn a_rank_view_refuses_a_slice_outside_its_own_descriptor_scope() {
    let (dir, mut p2) = tp2_fixture();
    let unknown = [0xA5u8; 32];
    p2.rank_views[1].body.resources[0].stored.payload_id = unknown.to_vec();
    let error = super::validation::validate_rank_view(&p2, &p2.rank_views[1])
        .expect_err("rank 1's scope does not name the slice");
    let message = error.to_string();
    assert!(message.contains("payload"), "{message}");
    std::fs::remove_dir_all(dir).unwrap();
}

/// The view walk carries the view's rank in rank-local refusals and still
/// runs the execution-shape gate after the signed schema.
#[test]
fn a_rank_view_names_its_rank_in_a_placement_refusal() {
    let (dir, mut p2) = tp2_fixture();
    p2.rank_views[1].body.allocations[0].alignment = 3;
    let error = super::validation::validate_rank_view(&p2, &p2.rank_views[1])
        .expect_err("misaligned rank-1 allocation");
    assert!(error.to_string().contains("rank 1 allocation"), "{error}");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn parallel_verify_signatures_preserves_deterministic_first_rank_error() {
    let (dir, mut p2) = tp2_fixture();
    let sk = signing_key();
    let pk = sk.verifying_key().to_bytes();
    let signer = signer_fingerprint();
    let pkg_id = p2.package_id;
    let dep_id = p2.package_commitments[0].deployment_id.clone();

    // 4 x 24 KiB = 96 KiB > PARALLEL_VERIFY_MIN_BYTES exercises parallel path.
    let mut rank_commitments = Vec::new();
    let mut signed_ranks = Vec::new();
    for r in 0..4u32 {
        let mut rb = Vec::with_capacity(24 * 1024);
        put_u64(&mut rb, 1, r as u64);
        put_str(&mut rb, 2, &dep_id);
        put_bytes(&mut rb, 99, &vec![0x55u8.wrapping_add(r as u8); 24 * 1024]);
        let dig = sha256(&rb);
        let sig = sign_body(&pkg_id, &signer, 3, 0, r, &rb);
        rank_commitments.push(RankCommitment {
            rank: r,
            digest: dig,
        });
        signed_ranks.push(SignedRank {
            deployment: 0,
            rank: r,
            body: rb,
            signature: sig,
        });
    }
    let mut dep_body = Vec::new();
    put_str(&mut dep_body, 1, &dep_id);
    let dep_dig = sha256(&dep_body);
    let dep_sig = sign_body(&pkg_id, &signer, 2, 0, 0, &dep_body);
    let mut pkg_body = Vec::new();
    put_bytes(&mut pkg_body, 2, &pkg_id);
    let pkg_sig = sign_body(&pkg_id, &signer, 1, 0, 0, &pkg_body);
    let mut raw = Vec::new();
    put_bytes(&mut raw, 4, &pkg_body);

    p2.raw = raw;
    p2.signer = signer;
    p2.package_signature = pkg_sig;
    p2.package_commitments = vec![BodyCommitment {
        deployment_id: dep_id,
        digest: dep_dig,
    }];
    p2.signed_deployments = vec![SignedDeployment {
        index: 0,
        body: dep_body,
        signature: dep_sig,
        rank_commitments,
    }];
    p2.signed_ranks = signed_ranks;

    assert_eq!(p2.verify_signatures(&pk).expect("verify tp4"), 6);

    // Tampering both rank 1 and rank 3 must deterministically report rank 1.
    p2.signed_ranks[1].body[100] ^= 1;
    p2.signed_ranks[3].body[100] ^= 1;
    let err = p2.verify_signatures(&pk).unwrap_err().to_string();
    assert!(
        err.contains("rank 1 body differs from its commitment"),
        "{err}"
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn parallel_validate_rank_zero_preserves_rank_zero_error_precedence() {
    let (dir, mut p2) = tp2_fixture();
    // Corrupt both rank 0 and rank 1; parallel validation must always report
    // rank 0's placement refusal first.
    p2.selected_rank.allocations[0].alignment = 3;
    p2.rank_views[1].body.allocations[0].alignment = 3;
    for _ in 0..4 {
        let err = super::validation::validate_rank_zero(&p2)
            .expect_err("corrupt rank 0 and rank 1 must fail")
            .to_string();
        assert!(
            err.contains("is not a power of two") && !err.contains("rank 1 allocation"),
            "expected rank 0 refusal first, got {err}"
        );
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn parse_rank_with_descriptors_preserves_interleaved_descriptor_error_precedence() {
    let id = [0x42u8; 32];
    let mut valid_desc = Vec::new();
    put_bytes(&mut valid_desc, 1, &id);
    put_u64(&mut valid_desc, 2, 128);

    let mut zero_desc = Vec::new();
    put_bytes(&mut zero_desc, 1, &[0x99u8; 32]);
    put_u64(&mut zero_desc, 2, 0);

    let mut raw = Vec::new();
    put_u64(&mut raw, 1, 0);
    put_str(&mut raw, 2, "dep-0");
    put_bytes(&mut raw, 7, &valid_desc);
    put_bytes(&mut raw, 7, &zero_desc);

    let parsed = parse_rank_with_descriptors(&raw).expect("empty stub passes rank schema");
    assert_eq!(parsed.descriptors, vec![(id, 128)]);
    assert!(parsed.descriptor_error.is_some());

    // When a prior map already describes `id` with a different size, the
    // conflict on the first descriptor fires before `descriptor_error` on the
    // second descriptor.
    let mut map = BTreeMap::new();
    map.insert(id.to_vec(), 256);
    let mut first_err = None;
    for &(desc_id, nbytes) in &parsed.descriptors {
        if let Err(err) = add_parsed_descriptor(&mut map, &desc_id, nbytes) {
            first_err = Some(err);
            break;
        }
    }
    let err = first_err.or(parsed.descriptor_error).unwrap().to_string();
    assert!(
        err.contains("described with both 256 B and 128 B"),
        "expected descriptor conflict before zero-length error, got {err}"
    );
}

#[test]
fn rank0_single_pass_metadata_matches_plan_rank_view_and_rank_directory_borrows() {
    let (dir, p2) = tp2_fixture();
    let borrowed0 = p2.rank_directory(0).unwrap();
    let owned0 = p2.directory_for_rank(0).unwrap();
    assert_eq!(borrowed0.devices.len(), owned0.devices.len());
    assert_eq!(borrowed0.modules.len(), owned0.modules.len());
    assert_eq!(borrowed0.catalog.len(), owned0.catalog.len());
    assert_eq!(borrowed0.graphs.len(), owned0.graphs.len());
    assert_eq!(borrowed0.files.len(), owned0.files.len());
    assert_eq!(p2.rank_views[0].rank, 0);
    assert!(!p2.rank_views[0].storage_extents.is_empty());
    assert!(
        p2.rank_views[0]
            .storage_extents
            .iter()
            .any(|ext| ext.name.starts_with("rank-0-resource-")),
        "rank 0 storage_extents must keep world>1 qualified resource names"
    );
    assert!(
        p2.directory
            .files
            .iter()
            .any(|f| f.name.starts_with("resource-0-")),
        "rank 0 historical FileRow resource names remain unqualified"
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn rank_body_parses_signed_cuda_context_and_rejects_invalid_configs() {
    let encode_limit = |id: u64, value: u64| {
        let mut out = Vec::new();
        put_u64(&mut out, 1, id);
        put_u64(&mut out, 2, value);
        out
    };
    let encode_ctx = |flags: u64, cache: u64, limits: &[(u64, u64)]| {
        let mut out = Vec::new();
        put_u64(&mut out, 1, flags);
        put_u64(&mut out, 2, cache);
        for &(id, value) in limits {
            put_bytes(&mut out, 3, &encode_limit(id, value));
        }
        out
    };

    // 1. Omitted field 3 preserves the default empty context for legacy fixtures.
    let mut bare = Vec::new();
    put_u64(&mut bare, 1, 0);
    put_str(&mut bare, 2, "dep-0");
    let parsed_bare = parse_rank(&bare).expect("omitted context defaults cleanly");
    assert_eq!(parsed_bare.context, CudaContext::default());

    // 2. Signed field 3 (typical SM120 DSV41 context) round-trips verbatim.
    let limits = [
        (0, 1024),
        (1, 9_240_576),
        (2, 8_388_608),
        (4, 2048),
        (5, 64),
        (6, 25_165_824),
    ];
    let mut with_ctx = bare.clone();
    put_bytes(&mut with_ctx, 3, &encode_ctx(24, 0, &limits));
    let parsed = parse_rank(&with_ctx).expect("valid context parses");
    assert_eq!(parsed.context.flags, 24);
    assert_eq!(parsed.context.cache, 0);
    assert_eq!(
        parsed.context.limits,
        limits
            .iter()
            .map(|&(id, value)| crate::manifest::CudaLimit { id, value })
            .collect::<Vec<_>>()
    );
    assert_eq!(
        crate::stack_limit::recorded_stack_limit(&parsed.context.limits),
        Some(1024)
    );

    // 3. Invalid cache mode (> 3) and invalid limit id (> 6) fail closed at parse time.
    for bad_ctx in [encode_ctx(0, 4, &[]), encode_ctx(0, 0, &[(7, 1)])] {
        let mut raw = bare.clone();
        put_bytes(&mut raw, 3, &bad_ctx);
        let err = parse_rank(&raw)
            .expect_err("invalid RankBody.context must be refused")
            .to_string();
        assert!(
            err.contains("unsupported CUDA context configuration"),
            "unexpected error: {err}"
        );
    }

    // 4. Both rank-0 `directory()` and `plan_rank_view` (`rank_view(r)` /
    //    `directory_for_rank(r)`) must forward a non-default signed
    //    `RankBody.context` verbatim (never dropping it to `CudaContext::default()`).
    let expected_ctx = crate::manifest::CudaContext {
        flags: 24,
        cache: 1,
        limits: limits
            .iter()
            .map(|&(id, value)| crate::manifest::CudaLimit { id, value })
            .collect(),
    };
    let (ctx_dir, pkg) = open(&Opts {
        rank_context: Some(encode_ctx(24, 1, &limits)),
        ..Opts::good()
    })
    .expect("package with signed RankBody.context opens");
    let p2_ctx = pkg.payload2_shared().expect("payload-2");
    assert_eq!(p2_ctx.directory.context, expected_ctx);
    assert_eq!(
        p2_ctx.rank_view(0).unwrap().directory.context,
        expected_ctx
    );
    assert_eq!(p2_ctx.directory_for_rank(0).unwrap().context, expected_ctx);
    assert_eq!(
        crate::stack_limit::recorded_stack_limit(&p2_ctx.directory.context.limits),
        Some(1024)
    );
    drop(p2_ctx);
    drop(pkg);
    std::fs::remove_dir_all(ctx_dir).unwrap();

    // 5. Multi-rank `tp2_fixture` views stay consistent with their rank bodies.
    let (dir, p2) = tp2_fixture();
    assert_eq!(p2.directory.context, p2.selected_rank.context);
    for r in 0..p2.rank_views.len() {
        let view = p2.rank_view(r as u32).unwrap();
        assert_eq!(view.directory.context, view.body.context);
    }
    std::fs::remove_dir_all(dir).unwrap();
}
