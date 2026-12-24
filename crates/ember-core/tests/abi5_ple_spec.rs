//! End-to-end carrier checks for the PLE/Engram and speculative ABI5 fixtures.
//!
//! The positive packages are produced by upstream `export::publish` +
//! `conversion::pack` at `3444332267d36cfb76c403b0d545272e03b88777`; the
//! hostile rows are validly re-signed body mutations or unsigned stored-byte
//! flips. Every single-rank refusal must happen in authentication, before a
//! PLE row can be fetched from the device row cache. Multi-rank packages are
//! refused by #205 before authentication, so their rank-local shard geometry
//! is evidenced through the non-authenticating `validate_engram_geometry()`
//! plan path instead.

use ember_core::rank::graph::{LowerContext, RankGraphError};
use ember_core::rank::schedule::RankSchedule;
use ember_core::{LoadPlan, Package, PleTable};
use std::path::{Path, PathBuf};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures")
}

fn publisher_key(path: &Path) -> [u8; 32] {
    let raw = std::fs::read(path).expect("publisher profile");
    let value: serde_json::Value = serde_json::from_slice(&raw).expect("publisher JSON");
    let entry = value.as_array().map(|a| a[0].clone()).unwrap_or(value);
    let key = entry["public_key"].as_array().expect("public_key array");
    let mut out = [0u8; 32];
    for (index, byte) in key.iter().enumerate() {
        out[index] = u8::try_from(byte.as_u64().expect("key byte")).expect("key byte range");
    }
    out
}

fn key() -> [u8; 32] {
    publisher_key(&fixtures().join("publisher-abi5-fixture.json"))
}

fn open(name: &str) -> Package {
    Package::open(fixtures().join(name)).expect("fixture opens")
}

fn authenticate(pkg: &mut Package) -> Result<(), ember_core::Error> {
    pkg.verify_serving(&key())
}

fn with_ple(name: &str) -> (Package, PleTable) {
    let mut pkg = open(name);
    authenticate(&mut pkg).expect("fixture authenticates");
    let raw = pkg.manifest_raw.clone();
    let meta = pkg.metadata_of(&raw).expect("metadata");
    let table = PleTable::from_metadata(&meta).expect("PLE table");
    (pkg, table)
}

#[test]
fn a_single_host_tp_package_may_omit_the_cluster_block() {
    let pkg = open("tp2-mutants/world-missing.safetensors");
    let raw = pkg.manifest_raw.clone();
    let meta = pkg.metadata_of(&raw).expect("metadata");
    meta.as_payload2()
        .expect("payload-2")
        .validate_rank_set()
        .expect("signed tensor-parallel rank set is sufficient without a cluster block");
}

#[test]
fn the_positive_package_authenticates_and_stages_one_ple_table() {
    let mut pkg = open("abi5-ple-spec.safetensors");
    assert!(authenticate(&mut pkg).is_ok());
    let raw = pkg.manifest_raw.clone();
    let meta = pkg.metadata_of(&raw).expect("metadata");
    let p2 = meta.as_payload2().expect("payload-2");
    let engram = p2.engram.as_ref().expect("Engram catalog");
    assert_eq!(engram.tables.len(), 1);
    assert_eq!(engram.compressed_vocabulary, 32);
    assert_eq!(engram.pad_token_id, 2);
    let table = &engram.tables[0];
    assert_eq!(table.layer, 1);
    assert_eq!(table.rows, 48);
    assert_eq!(table.selected_rows, 48);
    assert_eq!(table.embedding_width, 256);
    assert_eq!(table.scale_block, 32);
    assert_eq!(table.encoding, 1);
    assert_eq!(table.row_geometry(), (256, 8));
    assert_eq!(table.weights_bytes, 48 * 256);
    assert_eq!(table.scales_bytes, 48 * 8);
    assert_eq!(table.heads(), 16);
    assert_eq!(p2.speculative_widths, vec![1, 2, 4]);
    assert_eq!(p2.execution_abi, 5);
    assert_eq!(p2.contract_version, 3);
    assert_eq!(p2.serving_identity, "ab".repeat(32));

    let contract = &p2.contract;
    let spec = contract
        .graphs
        .iter()
        .find(|graph| graph.name == "speculative1x4")
        .expect("speculative contract");
    assert_eq!(spec.kind, 8);
    assert_eq!(spec.embedding_tables, vec![0]);
    assert!(spec.draft_cursor.is_some());
    let plan = LoadPlan::build(&meta.directory().expect("directory")).expect("load plan");
    assert!(plan.violations.is_empty(), "{:?}", plan.violations);
}

#[test]
fn the_positive_package_reads_the_staged_ple_rows() {
    let (mut pkg, table) = with_ple("abi5-ple-spec.safetensors");
    assert_eq!(table.layer, 1);
    assert_eq!(table.row_geometry(), (256, 8));
    assert_eq!(
        table.rows_for_padded(&[0], 2),
        vec![(0..16).map(|h| h * 2).collect::<Vec<_>>()]
    );
    let rows = table
        .fetch_rows(&mut pkg, &[vec![0, 2]])
        .expect("staged rows");
    assert_eq!(rows.0.len(), 2 * 256);
    assert_eq!(rows.1.len(), 2 * 8);
    // The fixture writer fills row `r` with `(r*7 + column) mod 256`, so the
    // first staged row is 0..=255 and the second starts at 14.
    assert_eq!(&rows.0[..256], &(0u8..=255).collect::<Vec<_>>());
    assert_eq!(rows.0[256], 14);
    assert_eq!(&rows.1[..8], &[0, 1, 2, 3, 4, 5, 6, 7]);
}

#[test]
fn ple_reads_are_refused_before_authentication() {
    let mut pkg = open("abi5-ple-spec.safetensors");
    let raw = pkg.manifest_raw.clone();
    let meta = pkg.metadata_of(&raw).expect("metadata");
    let table = PleTable::from_metadata(&meta).expect("geometry is parseable");
    let error = table
        .fetch_rows(&mut pkg, &[vec![0]])
        .expect_err("an unauthenticated package has no staged rows");
    assert!(
        error.to_string().contains("has not been authenticated"),
        "{error}"
    );
}

#[test]
fn the_two_rank_package_authenticates_both_ranks_and_plans_rank_local_work() {
    let mut pkg = open("abi5-ple-spec-tp2.safetensors");
    let raw = pkg.manifest_raw.clone();
    let meta = pkg.metadata_of(&raw).expect("metadata");
    let p2 = meta.as_payload2().expect("payload-2");

    // The signed rank set is complete and coherent; authentication covers
    // every body and every rank's stored slices.
    assert_eq!(p2.ranks, 2);
    assert_eq!(p2.world(), 2);
    assert_eq!(p2.rank_set(), vec![0, 1]);
    p2.validate_rank_set().expect("complete ordered rank set");
    assert_eq!(p2.authenticate(&key()).expect("both ranks authenticate"), 4);
    assert!(p2.is_authenticated());
    // Authenticating every rank's bytes is a streaming check: it proves both
    // rank bodies and both ranks' stored slices without materializing the
    // synthetic image.
    assert_eq!(
        std::fs::metadata(p2.synthetic_path()).unwrap().len(),
        0,
        "all-rank authentication must not materialize the image"
    );

    // The v1 content-id consumer guard still refuses a package-wide verdict:
    // no v1 declaration may claim the whole two-rank envelope.
    let refusal = p2.refuse_multi_rank().expect_err("v1 is rank-0-only");
    assert!(
        refusal
            .to_string()
            .contains("tensor-parallel package (2 ranks)"),
        "{refusal}"
    );

    // Both ranks have their own signed body and rank-local PLE shard.
    let rank0 = p2.rank_view(0).expect("rank 0 view");
    let rank1 = p2.rank_view(1).expect("rank 1 view");
    assert_ne!(rank0.body_sha256, rank1.body_sha256);
    assert_eq!((rank0.ple[0].first_row, rank0.ple[0].rows), (0, 24));
    assert_eq!((rank1.ple[0].first_row, rank1.ple[0].rows), (24, 24));
    assert!(rank0.graphs.iter().any(|graph| graph.name == "decode1"));
    assert!(rank1.graphs.iter().any(|graph| graph.name == "decode1"));
    assert!(rank0.speculation.is_some());
    assert!(rank1.speculation.is_some());
    assert!(rank0.tensor("engram.1.rank-0.weights").is_some());
    assert!(rank1.tensor("engram.1.rank-1.weights").is_some());

    p2.validate_engram_geometry()
        .expect("rank-local shard geometry");
    assert_eq!(
        p2.engram_shard_spans(),
        vec![
            ember_core::payload2::Payload2EngramShard {
                layer: 1,
                rank: 0,
                first_row: 0,
                rows: 24,
            },
            ember_core::payload2::Payload2EngramShard {
                layer: 1,
                rank: 1,
                first_row: 24,
                rows: 24,
            },
        ]
    );
    let table0 = &p2
        .rank_view(0)
        .unwrap()
        .engram
        .as_ref()
        .expect("rank 0 Engram catalog")
        .tables[0];
    assert_eq!(table0.layer, 1);
    assert_eq!(table0.row_geometry(), (256, 8));
    assert_eq!((table0.selected_first_row, table0.selected_rows), (0, 24));
    assert_eq!(table0.weights_bytes, 24 * 256);
    assert_eq!(table0.scales_bytes, 24 * 8);
    let table1 = &p2
        .rank_view(1)
        .unwrap()
        .engram
        .as_ref()
        .expect("rank 1 Engram catalog")
        .tables[0];
    assert_eq!((table1.selected_first_row, table1.selected_rows), (24, 24));

    let rank0 = PleTable::from_payload2(p2, None).expect("rank-0 plan");
    let rank1 = PleTable::from_payload2_rank(p2, None, 1).expect("rank-1 plan");
    assert_eq!(rank0.rows, 24);
    assert_eq!(rank1.rows, 24);
    assert_eq!(rank0.weights_offset, table0.weights_offset);
    assert_eq!(rank1.weights_offset, table1.weights_offset);
    assert_ne!(rank0.weights_offset, rank1.weights_offset);
    let (weights0, _) = rank0.fetch_rows(&mut pkg, &[vec![0]]).expect("rank-0 rows");
    let (weights1, _) = rank1.fetch_rows(&mut pkg, &[vec![0]]).expect("rank-1 rows");
    assert_eq!((weights0.len(), weights1.len()), (256, 256));
    assert_ne!(weights0, weights1);

    // Rank-selected serving verification accepts both signed ranks; the
    // package-level verify path authenticates the whole set too.
    pkg.verify_serving_rank(&key(), 1).expect("rank 1 verifies");
    pkg.verify_serving(&key()).expect("rank 0 verifies");
}

#[test]
fn the_tp2_wrong_span_mutant_is_refused_by_the_plan_path() {
    let pkg = open("abi5-ple-spec-tp2-wrong-span.safetensors");
    let raw = pkg.manifest_raw.clone();
    let meta = pkg.metadata_of(&raw).expect("metadata");
    let p2 = meta.as_payload2().expect("payload-2");
    let error = p2
        .validate_engram_geometry()
        .expect_err("a broken rank-1 span must be refused by name");
    assert!(
        error
            .to_string()
            .contains("partition 1 must start at row 24"),
        "{error}"
    );
    let auth = p2
        .authenticate(&key())
        .expect_err("the signed shard geometry must refuse authentication");
    assert!(
        auth.to_string()
            .contains("partition 1 must start at row 24"),
        "{auth}"
    );
    assert!(!p2.is_authenticated());
    assert_eq!(std::fs::metadata(p2.synthetic_path()).unwrap().len(), 0);
}

#[test]
fn the_prepared_tp2_handoff_fixture_authenticates_rank_local_weights() {
    let mut pkg = open("abi5-ple-spec-tp2-prepared.safetensors");
    let raw = pkg.manifest_raw.clone();
    let meta = pkg.metadata_of(&raw).expect("metadata");
    let p2 = meta.as_payload2().expect("payload-2");
    p2.validate_rank_set().expect("coherent rank set");
    assert_eq!(p2.authenticate(&key()).expect("both ranks"), 4);
    assert!(p2.content_verification().verified);
    let rank0 = p2.rank_view(0).expect("rank 0");
    let rank1 = p2.rank_view(1).expect("rank 1");
    assert_eq!(rank0.allocations[0].address, Some(0x1000));
    assert_eq!(rank1.allocations[0].address, Some(0x40000));
    for name in [
        "engram.layer-1.rank-0.weights",
        "engram.layer-1.rank-1.weights",
        "engram.layer-1.rank-0.scales",
        "engram.layer-1.rank-1.scales",
    ] {
        assert!(
            p2.rank_view(if name.contains("rank-1") { 1 } else { 0 })
                .unwrap()
                .tensor(name)
                .is_some(),
            "missing prepared tensor {name}"
        );
    }
    let schedules = ember_core::rank::schedule::RankSchedule::for_payload2_world(p2.rank_views())
        .expect("rank-local schedules");
    assert_eq!(schedules.len(), 2);
    assert!(schedules[0].steps.iter().any(|step| matches!(
        step,
        ember_core::rank::schedule::ScheduleStep::ViewPayload { .. }
    )));
    assert_eq!(schedules[1].rank, 1);
    pkg.verify_serving_rank(&key(), 1).expect("rank 1 verifies");
}

#[test]
fn engram_scales_become_resident_while_weight_planes_are_mapped() {
    let pkg = open("abi5-ple-spec-tp2.safetensors");
    let p2 = pkg.payload2_shared().expect("payload-2 view");
    p2.authenticate(&key()).expect("fixture authenticates");
    let catalog =
        ember_core::engram::EngramCatalog::from_payload2(p2.as_ref(), 0).expect("Engram catalog");
    let table = &catalog.tables[0];
    let (weight_row, scale_row) = table.row_geometry();
    assert_eq!(table.scales.bytes, 24 * 8);
    assert_eq!(table.weights.bytes, 24 * 256);

    // Opening the boot source reads only the scale plane; constructing it does
    // not materialize the synthetic image and does not touch a weight byte.
    let image_before = std::fs::metadata(p2.synthetic_path()).unwrap().len();
    let mut boot =
        ember_core::engram::EngramBootSources::open(p2.as_ref(), &catalog).expect("boot sources");
    assert_eq!(boot.scale_bytes_read, table.scales.bytes);
    assert_eq!(boot.weight_bytes_read, 0, "no weight byte at boot");
    assert_eq!(
        boot.mapped_weight_bytes, table.weights.bytes,
        "the weight plane is mapped: it is what a boot-time warm fills and what a \
         request reads rows through"
    );
    assert_eq!(boot.sources.len(), 1);
    assert_eq!(boot.sources[0].stats.bytes_read, table.scales.bytes);
    assert!(
        !matches!(boot.resident, ember_core::engram::WarmPlan::Absent),
        "a catalog boot must install a warm plan"
    );
    if let ember_core::engram::WarmPlan::Skipped(reason) = &boot.resident {
        assert_eq!(
            *reason, "memory",
            "the only host-dependent refusal is the memory reserve; got {reason:?}"
        );
    }
    // Supply the memory input so the plan's admission is deterministic: a
    // roomy host plans exactly the weight plane, and a short one refuses with
    // the memory token (never a silent skip).
    let host = |available: Option<u64>| {
        move || ember_core::engram::resident::HostMemory {
            available,
            ..ember_core::engram::resident::HostMemory::read()
        }
    };
    let roomy = ember_core::engram::resident::plan_with_host(
        p2.as_ref(),
        &catalog,
        &boot.sources,
        host(Some(64 << 30)),
    )
    .expect("roomy plan");
    match roomy {
        ember_core::engram::WarmPlan::Planned(warm) => assert_eq!(
            warm.total_bytes(),
            table.weights.bytes,
            "a mapped boot plans the page-cache warm of exactly its weight planes"
        ),
        other => panic!("a roomy host must plan the warm, got {other:?}"),
    }
    let short = ember_core::engram::resident::plan_with_host(
        p2.as_ref(),
        &catalog,
        &boot.sources,
        host(None),
    )
    .expect("short plan");
    assert!(
        matches!(short, ember_core::engram::WarmPlan::Skipped("memory")),
        "a host with no MemAvailable must refuse with memory, got {short:?}"
    );
    assert_eq!(
        std::fs::metadata(p2.synthetic_path()).unwrap().len(),
        image_before,
        "direct Engram sources must not write the synthetic image"
    );

    // A request stages two rows. Only those weight rows plus the already
    // resident scales are read; the staged bytes equal the signed planes.
    let source = &mut boot.sources[0];
    let rows = [0u64, 3];
    let before = source.stats.bytes_read;
    let reads_before = source.stats.reads;
    let (weights, scales) = source.stage(&rows).expect("stage rows");
    assert_eq!(weights.len(), rows.len() * weight_row as usize);
    assert_eq!(scales.len(), rows.len() * scale_row as usize);
    assert_eq!(
        source.stats.bytes_read - before,
        (weights.len() + scales.len()) as u64,
        "only the requested row bytes are staged"
    );
    assert_eq!(
        source.stats.reads - reads_before,
        0,
        "a mapped warm source reads no file byte for a request: weights come out \
         of page cache and the scales are already resident"
    );
    for (position, row) in rows.iter().enumerate() {
        let mut expected_weights = vec![0u8; weight_row as usize];
        assert!(p2
            .read_direct_into(
                table.weights.offset + row * weight_row,
                &mut expected_weights
            )
            .expect("direct weight read"));
        assert_eq!(
            &weights[position * weight_row as usize..(position + 1) * weight_row as usize],
            &expected_weights[..]
        );
        let mut expected_scales = vec![0u8; scale_row as usize];
        assert!(p2
            .read_direct_into(table.scales.offset + row * scale_row, &mut expected_scales)
            .expect("direct scale read"));
        assert_eq!(
            &scales[position * scale_row as usize..(position + 1) * scale_row as usize],
            &expected_scales[..]
        );
    }
}

/// A same-process rank world opens one Engram source per rank: each must stage
/// its own rank's span and shard bytes, never rank 0's.
#[test]
fn each_rank_stages_its_own_engram_shard() {
    let mut pkg = open("abi5-ple-spec-tp2.safetensors");
    let p2 = pkg.payload2_shared().expect("payload-2 view");
    p2.authenticate(&key()).expect("fixture authenticates");
    let rows = [0u64, 23];
    let mut staged = Vec::new();
    for rank in [0u32, 1] {
        let catalog = ember_core::engram::EngramCatalog::from_payload2(p2.as_ref(), rank)
            .expect("Engram catalog");
        let table = &catalog.tables[0];
        assert_eq!(
            table.selected,
            ember_core::engram::SelectedSpan {
                rank,
                first_row: 24 * u64::from(rank),
                rows: 24,
            }
        );
        let mut boot = ember_core::engram::EngramBootSources::open(p2.as_ref(), &catalog)
            .expect("boot sources");
        let (weights, scales) = boot.sources[0].stage(&rows).expect("stage rows");
        let signed = PleTable::from_payload2_rank(p2.as_ref(), None, rank)
            .expect("rank plan")
            .fetch_rows(&mut pkg, &[rows.to_vec()])
            .expect("signed rows");
        assert_eq!(
            (&weights, &scales),
            (&signed.0, &signed.1),
            "rank {rank} stages its own shard"
        );
        staged.push(weights);
    }
    assert_ne!(staged[0], staged[1], "the two ranks hold different rows");
}

#[test]
fn the_rank_scoped_content_id_covers_both_ranks() {
    let mut pkg = open("abi5-ple-spec-tp2-content-id-v2.safetensors");
    assert_eq!(pkg.verify_serving(&key()).expect("v2 package"), ());
    let raw = pkg.manifest_raw.clone();
    let meta = pkg.metadata_of(&raw).expect("metadata");
    let p2 = meta.as_payload2().expect("payload-2");
    let check = p2.content_verification();
    assert!(check.verified);
    assert_eq!(
        check.declared.as_ref().unwrap().digest,
        check.recomputed.unwrap()
    );
    assert_eq!(
        check.declared.unwrap().version,
        ember_core::content::VERSION_V2
    );
}

#[test]
fn a_declared_identity_is_not_the_derived_identity() {
    let mut declared_pkg = open("abi5-payload2-content-id.safetensors");
    declared_pkg
        .authenticate_payload2(&key())
        .expect("declared v1 fixture authenticates");
    let declared = declared_pkg
        .verify_content(&key())
        .expect("declared verification")
        .declared
        .expect("the fixture declares an id");
    assert_eq!(declared.version, ember_core::content::VERSION);

    // The control is the same package without the additive declaration. The
    // declaration hashes plaintext; derived-v2 hashes signed digests, so the
    // two identities are deliberately different kinds.
    let mut legacy_pkg = open("abi5-payload2-control.safetensors");
    legacy_pkg
        .authenticate_payload2(&key())
        .expect("control authenticates");
    let raw = legacy_pkg.manifest_raw.clone();
    let meta = legacy_pkg.metadata_of(&raw).expect("metadata");
    let derived = ember_core::content::derive(&mut legacy_pkg, &meta, &key())
        .expect("legacy package derives an id");
    // Every payload-2 package derives the v2 rank-set form, even one rank.
    assert_eq!(derived.identity.version, ember_core::content::VERSION_V2);
    assert_eq!(derived.kind(), ember_core::content::DERIVED_KIND);
    assert_ne!(
        derived.identity.digest, declared.digest,
        "a plaintext declaration and a signed-metadata derivation are different identities"
    );
    assert!(
        derived.bytes_hashed < 65536,
        "the derivation hashed {} B of metadata",
        derived.bytes_hashed
    );
}

#[test]
fn a_declared_rank_set_identity_is_not_the_derived_v2_identity() {
    let mut declared_pkg = open("abi5-ple-spec-tp2-content-id-v2.safetensors");
    authenticate(&mut declared_pkg).expect("declared v2 fixture authenticates");
    let declared = declared_pkg
        .verify_content(&key())
        .expect("declared verification")
        .declared
        .expect("the fixture declares an id");
    assert_eq!(declared.version, ember_core::content::VERSION_V2);

    let mut legacy_pkg = open("abi5-ple-spec-tp2.safetensors");
    authenticate(&mut legacy_pkg).expect("unextended two-rank fixture authenticates");
    let raw = legacy_pkg.manifest_raw.clone();
    let meta = legacy_pkg.metadata_of(&raw).expect("metadata");
    assert_eq!(meta.as_payload2().expect("payload-2").rank_views().len(), 2);
    let derived = ember_core::content::derive(&mut legacy_pkg, &meta, &key())
        .expect("two-rank package derives a package-wide id");
    assert_eq!(
        derived.identity.version,
        ember_core::content::VERSION_V2,
        "a multi-rank package must derive the rank-set form"
    );
    assert_eq!(derived.kind(), ember_core::content::DERIVED_KIND);
    assert_ne!(
        derived.identity.digest, declared.digest,
        "the derived-v2 rank-set digest is not the plaintext v2 declaration"
    );
    assert!(
        derived.bytes_hashed < 65536,
        "the rank-set derivation hashed {} B of metadata",
        derived.bytes_hashed
    );
}

#[test]
fn a_derived_identity_never_shadows_a_declaration() {
    let mut pkg = open("abi5-payload2-content-id.safetensors");
    pkg.authenticate_payload2(&key())
        .expect("declared fixture authenticates");
    let raw = pkg.manifest_raw.clone();
    let meta = pkg.metadata_of(&raw).expect("metadata");
    let error = ember_core::content::derive(&mut pkg, &meta, &key())
        .expect_err("a declared package must not be derived");
    assert!(
        error.to_string().contains("declares a content identity"),
        "{error}"
    );
}

#[test]
fn a_v1_declaration_on_a_two_rank_package_is_refused() {
    let mut pkg = open("abi5-ple-spec-tp2-content-id-v1-hostile.safetensors");
    let error = pkg
        .verify_serving(&key())
        .expect_err("v1 must not claim a two-rank package");
    assert!(
        error
            .to_string()
            .contains("content-id v1 commits only rank 0"),
        "{error}"
    );
    let raw = pkg.manifest_raw.clone();
    let meta = pkg.metadata_of(&raw).expect("metadata");
    assert!(!meta.as_payload2().expect("payload-2").is_authenticated());
}

#[test]
fn the_tp2_rank_set_hostile_matrix_fails_closed_by_name() {
    let cases = [
        (
            "world-3.safetensors",
            "signed cluster declares world 3",
            false,
        ),
        (
            "ranks-reordered.safetensors",
            "rank commitment 0 declares rank 1",
            false,
        ),
        (
            "rank-1-missing.safetensors",
            "declares tensor parallel 2",
            true,
        ),
        (
            "rank-extra.safetensors",
            "is reused across the signed ranks",
            true,
        ),
        (
            "ranks-duplicated.safetensors",
            "duplicate signed rank body for deployment 0 rank 0",
            false,
        ),
        (
            "rank-1-truncated-weights.safetensors",
            "partition 1 weights plane carries 6143 B",
            false,
        ),
        ("rank-1-zero-bytes.safetensors", "has zero length", true),
        (
            "rank-1-wrong-parent.safetensors",
            "names deployment \"other-deployment\"",
            true,
        ),
        (
            "rank-1-missing-ple-buffer.safetensors",
            "names hash buffer ple_hashes which the rank does not declare",
            false,
        ),
        (
            "rank-1-speculation-disabled.safetensors",
            "enabled Some(false)",
            false,
        ),
        (
            "cross-rank-span.safetensors",
            "exceeds the signed 6144 B descriptor",
            false,
        ),
        (
            "content-id-v2-wrong-digest.safetensors",
            "content_id mismatch",
            false,
        ),
    ];
    for (name, expected, open_refuses) in cases {
        let path = fixtures().join("tp2-mutants").join(name);
        match Package::open(&path) {
            Err(error) => {
                assert!(open_refuses, "{name}: open refused unexpectedly: {error}");
                assert!(error.to_string().contains(expected), "{name}: {error}");
            }
            Ok(mut pkg) => {
                assert!(!open_refuses, "{name}: open should have refused");
                let error = pkg
                    .verify_serving(&key())
                    .expect_err("hostile rank-set row must refuse");
                assert!(
                    error.to_string().contains(expected),
                    "{name}: expected {expected:?}, got {error}"
                );
                assert!(!pkg.payload2_shared().expect("payload-2").is_authenticated());
            }
        }
    }
}

#[test]
fn the_positive_nvfp4_table_uses_its_own_geometry() {
    let (mut pkg, table) = with_ple("abi5-ple-spec-nvfp4.safetensors");
    assert_eq!(table.row_geometry(), (80, 10));
    assert_eq!(
        (table.weights_bytes, table.scales_bytes),
        (48 * 80, 48 * 10)
    );
    let rows = table
        .fetch_rows(&mut pkg, &[vec![0]])
        .expect("staged NVFP4 rows");
    assert_eq!(rows.0.len(), 80);
    assert_eq!(rows.1.len(), 10);
    assert_eq!(rows.0, (0u8..80).collect::<Vec<_>>());
    assert_eq!(rows.1, (0u8..10).collect::<Vec<_>>());
    let raw = pkg.manifest_raw.clone();
    let meta = pkg.metadata_of(&raw).expect("metadata");
    let p2 = meta.as_payload2().expect("payload-2");
    let table = &p2.engram.as_ref().expect("Engram catalog").tables[0];
    assert_eq!(
        (table.encoding, table.embedding_width, table.scale_block),
        (2, 160, 16)
    );
    assert_eq!(table.global_scale, 1.0);
    assert_eq!(table.encoding_label(), "NVFP4_E4M3_GLOBAL");
}

#[test]
fn unextended_abi5_and_abi4_controls_still_parse_and_verify() {
    for (name, abi, contract) in [
        ("abi5-plain.safetensors", 5, 3),
        ("abi4-contract2.safetensors", 4, 2),
    ] {
        let mut pkg = open(name);
        authenticate(&mut pkg).expect(name);
        let raw = pkg.manifest_raw.clone();
        let meta = pkg.metadata_of(&raw).expect("metadata");
        let p2 = meta.as_payload2().expect("payload-2");
        assert_eq!(p2.execution_abi, abi);
        assert_eq!(p2.contract_version, contract);
        assert!(p2.engram.is_none());
        assert!(p2.speculative_widths.is_empty());
        assert!(PleTable::from_metadata(&meta).is_err());
    }
}

#[test]
fn every_hostile_carrier_row_fails_by_name_before_staging() {
    let cases = [
        (
            "abi5-ple-spec-missing-ple.safetensors",
            "consumes embedding table 0",
        ),
        (
            "abi5-ple-spec-truncated-ple.safetensors",
            "weights plane carries 12287 B",
        ),
        (
            "abi5-ple-spec-overlap-ple.safetensors",
            "scales overlaps Engram table 1 weights",
        ),
        (
            "abi5-ple-spec-out-of-span.safetensors",
            "exceeds the signed 12288 B descriptor",
        ),
        (
            "abi5-ple-spec-bad-encoding.safetensors",
            "unsupported encoding 9",
        ),
        (
            "abi5-ple-spec-stale-signature.safetensors",
            "signature invalid",
        ),
        (
            "abi5-ple-spec-stale-content.safetensors",
            "content verification failed",
        ),
    ];
    for (name, expected) in cases {
        let mut pkg = open(name);
        let error = authenticate(&mut pkg).expect_err(name);
        assert!(
            error.to_string().contains(expected),
            "{name}: expected {expected:?}, got {error}"
        );
        let raw = pkg.manifest_raw.clone();
        let meta = pkg.metadata_of(&raw).expect("metadata");
        let p2 = meta.as_payload2().expect("payload-2");
        assert_eq!(
            std::fs::metadata(p2.synthetic_path()).unwrap().len(),
            0,
            "{name}: a failed authentication must leave the synthetic image empty"
        );
    }
}

#[test]
fn inspect_style_label_does_not_call_an_unknown_encoding_nvfp4() {
    let pkg = open("abi5-ple-spec-bad-encoding.safetensors");
    let raw = pkg.manifest_raw.clone();
    let meta = pkg.metadata_of(&raw).expect("metadata");
    let p2 = meta.as_payload2().expect("payload-2");
    let table = &p2.engram.as_ref().expect("Engram catalog").tables[0];
    assert_eq!(table.encoding, 9);
    assert_eq!(table.encoding_label(), "UNSUPPORTED_ENCODING(9)");
}

#[test]
fn the_tp2_fixture_loads_rank_local_graphs_and_placeholder_lowering_names_the_rank() {
    for fixture in [
        "abi5-ple-spec-tp2.safetensors",
        "abi5-ple-spec-tp2-prepared.safetensors",
    ] {
        let mut pkg = open(fixture);
        let raw = pkg.manifest_raw.clone();
        let meta = pkg.metadata_of(&raw).expect("metadata");
        let p2 = meta.as_payload2().expect("payload-2");

        for rank in 0u32..2 {
            let graphs = pkg
                .graphs_for_rank(&meta, &key(), "abi5-ple-spec", rank as usize)
                .unwrap_or_else(|error| panic!("{fixture} rank {rank}: {error}"));
            let names: Vec<&str> = graphs.iter().map(|graph| graph.name.as_str()).collect();
            assert_eq!(
                names,
                vec!["decode1", "speculative1x4"],
                "{fixture} rank {rank}: signed graph names"
            );

            // The rank's own directory supplied the rows: rank 1's graph file
            // is not rank 0's graph file.
            if fixture.contains("prepared") {
                let expected_file = if rank == 0 {
                    "resource-1-2"
                } else {
                    "rank-1-resource-1-4"
                };
                assert_eq!(
                    graphs[0].row.file, expected_file,
                    "{fixture} rank {rank}: rank-local graph row"
                );
            }

            let view = p2.rank_view(rank).expect("rank view");
            let rank_zero = p2.directory_for_rank(0).expect("rank 0 directory");
            let schedule = RankSchedule::for_payload2_rank(view).expect("rank schedule");
            let context = LowerContext::from_rank_view(view, &rank_zero, &schedule);
            for graph in &graphs {
                // The fixture stores a zstd-compressed placeholder instead of a
                // real graph blob. Loading returns the signed name; lowering is
                // where the placeholder is parsed, and the refusal must say
                // which rank and graph it came from.
                let error = graph
                    .lower(&context)
                    .expect_err("placeholder bytes must not lower");
                assert!(
                    matches!(
                        error,
                        RankGraphError::GraphParse {
                            rank: error_rank,
                            graph: ref graph_name,
                            ..
                        } if error_rank == rank as usize && graph_name == &graph.name
                    ),
                    "{fixture} rank {rank} graph {}: {error}",
                    graph.name
                );
                let text = error.to_string();
                assert!(text.contains(&format!("rank {rank}")), "{fixture}: {text}");
                assert!(text.contains(&graph.name), "{fixture}: {text}");
            }

            // Singular loading selects the same rank-local row.
            let one = pkg
                .graph_for_rank(&meta, &key(), "abi5-ple-spec", rank as usize, "decode1")
                .expect("single rank graph");
            assert_eq!(one.name, "decode1");
            assert_eq!(one.rank, rank as usize);
        }
    }
}

#[test]
fn graph_loading_authenticates_before_it_reads_a_rank_directory() {
    let mut pkg = open("abi5-ple-spec-tp2.safetensors");
    let raw = pkg.manifest_raw.clone();
    let meta = pkg.metadata_of(&raw).expect("metadata");
    let error = pkg
        .graphs_for_rank(&meta, &[0u8; 32], "abi5-ple-spec", 1)
        .expect_err("a foreign publisher must be refused before any graph read");
    assert!(
        error.to_string().contains("does not sign this package"),
        "expected a signature refusal, got {error}"
    );
    assert!(!meta.as_payload2().expect("payload-2").is_authenticated());
}

#[test]
fn shared_engram_planes_deduplicate_scale_reads_and_weight_mappings_across_ranks() {
    let pkg = open("abi5-ple-spec-tp2.safetensors");
    let p2 = pkg.payload2_shared().expect("payload-2 view");
    p2.authenticate(&key()).expect("fixture authenticates");
    let catalog =
        ember_core::engram::EngramCatalog::from_payload2(p2.as_ref(), 0).expect("Engram catalog");
    let table = &catalog.tables[0];

    let mut unshared =
        ember_core::engram::EngramBootSources::open(p2.as_ref(), &catalog).expect("unshared open");
    let sample_rows: Vec<u64> = (0..table.selected.rows).collect();
    let (expected_w, expected_s) = unshared.sources[0]
        .stage(&sample_rows)
        .expect("unshared stage");

    let shared = std::sync::Arc::new(ember_core::engram::SharedEngramPlanes::default());
    let barrier = std::sync::Arc::new(std::sync::Barrier::new(4));
    let mut boots: Vec<ember_core::engram::EngramBootSources> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..4 {
            let p2 = std::sync::Arc::clone(&p2);
            let catalog = &catalog;
            let shared = std::sync::Arc::clone(&shared);
            let barrier = std::sync::Arc::clone(&barrier);
            handles.push(scope.spawn(move || {
                barrier.wait();
                ember_core::engram::EngramBootSources::open_shared(
                    p2.as_ref(),
                    catalog,
                    Some(&shared),
                )
                .expect("shared boot sources")
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut total_disk_bytes = 0u64;
    let first_map = boots[0].sources[0]
        .mapped_weights()
        .expect("mapped weights");
    for boot in &mut boots {
        assert_eq!(boot.scale_bytes_read, table.scales.bytes);
        assert_eq!(boot.weight_bytes_read, 0);
        assert_eq!(boot.mapped_weight_bytes, table.weights.bytes);
        total_disk_bytes += boot.sources[0].stats.bytes_read;
        let map = boot.sources[0].mapped_weights().expect("mapped weights");
        assert!(
            first_map.same_mapping(&map),
            "ranks sharing an Engram extent must share the exact same Arc<MappedPlane>"
        );
        let (w, s) = boot.sources[0].stage(&sample_rows).expect("shared stage");
        assert_eq!(w, expected_w);
        assert_eq!(s, expected_s);
    }
    assert_eq!(
        total_disk_bytes, table.scales.bytes,
        "four concurrent ranks must read the shared scale plane from disk exactly once"
    );
}

#[test]
fn hybrid_engram_placement_routes_disk_tables_direct_and_warms_resident_tables() {
    let pkg = open("abi5-ple-spec-tp2.safetensors");
    let p2 = pkg.payload2_shared().expect("payload-2 view");
    p2.authenticate(&key()).expect("fixture authenticates");
    let catalog =
        ember_core::engram::EngramCatalog::from_payload2(p2.as_ref(), 0).expect("Engram catalog");
    assert!(!catalog.tables.is_empty());
    let layer0 = catalog.tables[0].layer;
    let table0 = &catalog.tables[0];
    let sample_rows: Vec<u64> = (0..table0.selected.rows).collect();

    // 1. Default (resident) reference bytes.
    let mut all_ram =
        ember_core::engram::EngramBootSources::open(p2.as_ref(), &catalog).expect("all-ram open");
    let (expected_w0, expected_s0) = all_ram.sources[0]
        .stage(&sample_rows)
        .expect("all-ram stage");
    assert_eq!(all_ram.mapped_weight_bytes, table0.weights.bytes);
    assert_eq!(all_ram.disk_weight_bytes, 0);

    // 2. Zero-budget policy spills table 0 to direct disk I/O (0 mapped bytes,
    //    warm skipped as "direct") while serving bit-exact rows via RowCache/pread.
    let zero_policy = ember_core::engram::EngramPlacementPolicy {
        ram_budget_bytes: Some(0),
        pinned_layers: Vec::new(),
    };
    let mut all_disk = ember_core::engram::EngramBootSources::open_shared_with_policy(
        p2.as_ref(),
        &catalog,
        None,
        &zero_policy,
    )
    .expect("zero-budget open");
    assert_eq!(all_disk.mapped_weight_bytes, 0);
    assert_eq!(all_disk.disk_weight_bytes, table0.weights.bytes);
    assert!(all_disk.sources[0].mapped_weights().is_none());
    assert_eq!(all_disk.resident.label(), "skipped (direct)");
    let (disk_w0, disk_s0) = all_disk.sources[0].stage(&sample_rows).expect("disk stage");
    assert_eq!(disk_w0, expected_w0);
    assert_eq!(disk_s0, expected_s0);

    // 2b. Multi-rank `SharedEngramPlanes` shares ONE scan-resistant SLRU hot
    //     row cache across peer ranks opening the same disk-backed `FileExtent`,
    //     so rows fetched by rank 0 hit immediately on rank 1 with zero disk I/O.
    let shared_disk = ember_core::engram::SharedEngramPlanes::default();
    let mut rank0_disk = ember_core::engram::EngramBootSources::open_shared_with_policy(
        p2.as_ref(),
        &catalog,
        Some(&shared_disk),
        &zero_policy,
    )
    .expect("rank0 shared disk open");
    let mut rank1_disk = ember_core::engram::EngramBootSources::open_shared_with_policy(
        p2.as_ref(),
        &catalog,
        Some(&shared_disk),
        &zero_policy,
    )
    .expect("rank1 shared disk open");
    rank0_disk.sources[0].stats = Default::default();
    rank1_disk.sources[0].stats = Default::default();
    let (r0_w, r0_s) = rank0_disk.sources[0]
        .stage(&sample_rows)
        .expect("rank0 disk stage");
    assert_eq!(r0_w, expected_w0);
    assert_eq!(r0_s, expected_s0);
    assert!(rank0_disk.sources[0].stats.reads > 0);
    let (r1_w, r1_s) = rank1_disk.sources[0]
        .stage(&sample_rows)
        .expect("rank1 shared-cache hit");
    assert_eq!(r1_w, expected_w0);
    assert_eq!(r1_s, expected_s0);
    assert_eq!(
        rank1_disk.sources[0].stats.reads, 0,
        "peer rank must hit shared cross-rank disk SLRU cache with zero disk reads"
    );
    assert_eq!(
        rank1_disk.sources[0].stats.cache_hits,
        sample_rows.len() as u64
    );

    // 3. Two-table hybrid catalog view (same table duplicated across a second
    //    synthetic source slot where table 0 is Resident/mapped and table 1 is
    //    Disk/direct): `resident::plan_with_host` MUST still plan a warm pass
    //    covering table 0 instead of returning `Skipped("direct")`.
    let mut hybrid_catalog = catalog.clone();
    let mut second = hybrid_catalog.tables[0].clone();
    second.layer = layer0;
    hybrid_catalog.tables.push(second);
    let hybrid_sources = vec![all_ram.sources.remove(0), all_disk.sources.remove(0)];
    let host = ember_core::engram::resident::HostMemory {
        available: Some(64 << 30),
        cgroup: ember_core::engram::resident::CgroupHeadroom::Unlimited,
        lock_limit: Some(0),
        locked_vm: Some(0),
    };
    let plan = ember_core::engram::resident::plan_with_host(
        p2.as_ref(),
        &hybrid_catalog,
        &hybrid_sources,
        || host,
    )
    .expect("hybrid warm plan");
    match plan {
        ember_core::engram::WarmPlan::Planned(warm) => {
            let report = warm.run(|_| {});
            assert_eq!(report.snapshot.total_bytes, table0.weights.bytes);
            assert_eq!(
                report.snapshot.state,
                ember_core::engram::resident::WarmState::Done
            );
        }
        other => panic!("expected Planned warm for resident half of hybrid boot, got {other:?}"),
    }
}
