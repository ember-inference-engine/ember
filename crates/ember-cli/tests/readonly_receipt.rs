//! End-to-end contract for payload-2 receipts on the read-only verbs.
//!
//! Every test spawns the built `ember` binary, because the receipt contract is
//! a process-level promise: a matching receipt prints one STDERR line and
//! leaves STDOUT byte-for-byte identical to `--paranoid`, while a stale or
//! absent receipt runs the full streaming pass. A cold pass writes the receipt
//! when a cache path is configured, so the next reader starts warm.

use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Every fixture path is resolved from the crate manifest, so the tests run
/// from any working directory.
fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/packages")
        .join(name)
}

/// A created, unique directory under the system temp dir. Callers remove it
/// with [`remove_dir`] when the test finishes; a panic skips that best-effort
/// cleanup rather than masking the failure.
fn unique_dir(tag: &str) -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "ember-readonly-receipt-{tag}-{}-{n}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create the per-test temp dir");
    dir
}

fn remove_dir(dir: &Path) {
    let _ = std::fs::remove_dir_all(dir);
}

fn run(args: &[&OsStr]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ember"))
        .args(args)
        .output()
        .expect("spawn the ember binary")
}

/// `run` for argument vectors assembled at runtime.
fn run_owned(args: &[OsString]) -> Output {
    let refs: Vec<&OsStr> = args.iter().map(OsString::as_os_str).collect();
    run(&refs)
}

fn seal(pkg: &Path, receipt: &Path) -> Output {
    let publisher = fixture("publisher-abi5-fixture.json");
    run(&[
        OsStr::new("seal"),
        pkg.as_os_str(),
        OsStr::new("--publisher"),
        publisher.as_os_str(),
        OsStr::new("--receipt-cache"),
        receipt.as_os_str(),
    ])
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn assert_success(output: &Output, what: &str) {
    assert!(
        output.status.success(),
        "{what} failed with {}: {}",
        output.status,
        stderr(output)
    );
}

/// The 64-hex package id both ABI5 fixtures declare: every byte is `0x5a`.
fn package_id_hex() -> String {
    "5a".repeat(32)
}

/// The prepared fixture carries a content id; the state-rows fixture does not.
const PREPARED_CONTENT_ID: &str =
    "9d3ee2826dbe7d429de15fba3086f3504256f5a02f9431ea9c6b712f9cb62324";

fn prepared_fixture() -> PathBuf {
    fixture("abi5-ple-spec-tp2-prepared.safetensors")
}

fn publisher_fixture() -> PathBuf {
    fixture("publisher-abi5-fixture.json")
}

fn plan_args(package: &Path) -> Vec<OsString> {
    vec![
        "plan".into(),
        package.as_os_str().to_owned(),
        "--publisher".into(),
        publisher_fixture().into_os_string(),
        "--rank".into(),
        "0".into(),
    ]
}

/// Flip bit 0 of the byte 16 bytes into `tensor`'s data. The safetensors
/// header is an 8-byte little-endian length followed by that many JSON bytes,
/// and every tensor's `data_offsets` are relative to the end of the header.
fn tamper_tensor(package: &Path, tensor: &str) {
    let mut bytes = std::fs::read(package).expect("read the package copy");
    let header_len = u64::from_le_bytes(
        bytes[..8]
            .try_into()
            .expect("the safetensors header length prefix"),
    ) as usize;
    let header: serde_json::Value =
        serde_json::from_slice(&bytes[8..8 + header_len]).expect("parse the safetensors header");
    let entry = header.get(tensor).unwrap_or_else(|| {
        let names: Vec<&str> = header
            .as_object()
            .map(|object| object.keys().map(String::as_str).collect())
            .unwrap_or_default();
        panic!("no {tensor} tensor in the header; available: {names:?}")
    });
    let data_start = entry["data_offsets"][0]
        .as_u64()
        .unwrap_or_else(|| panic!("{tensor} has no data_offsets[0]")) as usize;
    let target = 8 + header_len + data_start + 16;
    assert!(target < bytes.len(), "tamper offset is inside the payload");
    bytes[target] ^= 0x01;
    std::fs::write(package, bytes).expect("write the tampered copy");
}

#[test]
fn sealed_receipt_matches_paranoid_output_on_all_four_verbs() {
    let dir = unique_dir("sealed-parity");
    let receipt = dir.join("receipts.json");
    let prepared = prepared_fixture();
    let publisher = publisher_fixture();

    assert_success(&seal(&prepared, &receipt), "seal");

    let verbs: Vec<Vec<OsString>> = vec![
        plan_args(&prepared),
        vec![
            "inspect".into(),
            prepared.as_os_str().to_owned(),
            "--publisher".into(),
            publisher.clone().into_os_string(),
        ],
        vec![
            "contract".into(),
            prepared.as_os_str().to_owned(),
            "--publisher".into(),
            publisher.clone().into_os_string(),
        ],
        vec![
            "decrypt".into(),
            prepared.as_os_str().to_owned(),
            "--publisher".into(),
            publisher.into_os_string(),
            "--name".into(),
            "resource-1-2".into(),
        ],
    ];

    let package_id = package_id_hex();
    for verb in verbs {
        let label = format!("{:?}", verb.first());

        let mut with_receipt = verb.clone();
        with_receipt.push("--receipt-cache".into());
        with_receipt.push(receipt.as_os_str().to_owned());
        let with_receipt = run_owned(&with_receipt);

        let mut paranoid_args = verb.clone();
        paranoid_args.push("--paranoid".into());
        let paranoid = run_owned(&paranoid_args);

        assert_success(&with_receipt, &format!("{label} with a receipt"));
        assert_success(&paranoid, &format!("{label} --paranoid"));
        assert_eq!(
            with_receipt.stdout, paranoid.stdout,
            "{label}: stdout must be identical with a receipt and --paranoid"
        );

        let receipt_stderr = stderr(&with_receipt);
        assert!(
            receipt_stderr.contains("payload receipt  used"),
            "{label}: {receipt_stderr}"
        );
        assert!(
            receipt_stderr.contains(&receipt.display().to_string()),
            "{label}: {receipt_stderr}"
        );
        assert!(
            receipt_stderr.contains(&package_id),
            "{label}: {receipt_stderr}"
        );
        assert!(
            receipt_stderr.contains(PREPARED_CONTENT_ID),
            "{label}: {receipt_stderr}"
        );
        assert!(
            receipt_stderr.contains("sealed"),
            "{label}: {receipt_stderr}"
        );

        let paranoid_stderr = stderr(&paranoid);
        assert!(
            !paranoid_stderr.contains("payload receipt  used"),
            "{label} --paranoid: {paranoid_stderr}"
        );
    }

    remove_dir(&dir);
}

#[test]
fn different_package_receipt_falls_back_to_the_full_pass() {
    let dir = unique_dir("different-package");
    let receipt = dir.join("r.json");
    let prepared = prepared_fixture();
    let state_rows = fixture("abi5-payload2-state-rows.safetensors");

    // The state-rows fixture shares the package id and signer but declares no
    // content id, so its receipt exists and still does not match the prepared
    // package's content declaration.
    assert_success(&seal(&state_rows, &receipt), "seal state-rows");

    let mut plan = plan_args(&prepared);
    plan.push("--receipt-cache".into());
    plan.push(receipt.as_os_str().to_owned());
    let mismatched = run_owned(&plan);
    assert_success(&mismatched, "plan with a foreign receipt");
    let mismatched_stderr = stderr(&mismatched);
    assert!(mismatched_stderr.contains("warning"), "{mismatched_stderr}");
    assert!(
        mismatched_stderr.contains("did not match"),
        "{mismatched_stderr}"
    );
    assert!(
        mismatched_stderr.contains("running the full byte pass"),
        "{mismatched_stderr}"
    );
    assert!(
        mismatched_stderr.contains("payload receipt  wrote"),
        "the full pass writes its own receipt: {mismatched_stderr}"
    );
    assert!(
        !mismatched_stderr.contains("payload receipt  used"),
        "{mismatched_stderr}"
    );

    let mut paranoid_args = plan_args(&prepared);
    paranoid_args.push("--paranoid".into());
    let paranoid = run_owned(&paranoid_args);
    assert_success(&paranoid, "plan --paranoid");
    assert_eq!(
        mismatched.stdout, paranoid.stdout,
        "a rejected receipt must not change the answer"
    );

    // The invalid entry is dropped from the cache by design, so restore a
    // valid receipt before rewriting its key.
    assert_success(&seal(&state_rows, &receipt), "re-seal state-rows");

    let mut book: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&receipt).expect("read the receipt cache"))
            .expect("parse the receipt cache");
    let packages = book["packages"]
        .as_object_mut()
        .expect("the receipt cache has a packages object");
    // The mismatched run wrote its own correct receipt, so keep only the
    // state-rows entry (no content id) and rewrite its package key.
    let (key, entry) = packages
        .iter()
        .find(|(_, entry)| entry["content_id"].is_null())
        .map(|(key, entry)| (key.clone(), entry.clone()))
        .unwrap_or_else(|| panic!("no state-rows receipt in {book}"));
    let (_, signer_suffix) = key
        .split_once(':')
        .expect("a receipt key is package-id:signer");
    let rewritten = format!("{}:{signer_suffix}", "ab".repeat(32));
    let mut rewritten_packages = serde_json::Map::new();
    rewritten_packages.insert(rewritten, entry);
    book["packages"] = serde_json::Value::Object(rewritten_packages);
    std::fs::write(
        &receipt,
        serde_json::to_vec(&book).expect("serialize the book"),
    )
    .expect("write the rewritten receipt cache");

    let rewritten_run = run_owned(&plan);
    assert_success(&rewritten_run, "plan with a rewritten receipt key");
    let rewritten_stderr = stderr(&rewritten_run);
    assert!(
        rewritten_stderr.contains("payload receipt  wrote"),
        "{rewritten_stderr}"
    );
    assert!(
        !rewritten_stderr.contains("payload receipt  used"),
        "{rewritten_stderr}"
    );
    assert_eq!(
        rewritten_run.stdout, paranoid.stdout,
        "a cold receipt must not change the answer"
    );

    remove_dir(&dir);
}

#[test]
fn paranoid_ignores_a_valid_receipt() {
    let dir = unique_dir("paranoid");
    let receipt = dir.join("receipts.json");
    let prepared = prepared_fixture();

    assert_success(&seal(&prepared, &receipt), "seal");

    let mut with_receipt = plan_args(&prepared);
    with_receipt.push("--receipt-cache".into());
    with_receipt.push(receipt.as_os_str().to_owned());
    let admitted = run_owned(&with_receipt);
    assert_success(&admitted, "plan with a valid receipt (sanity)");
    assert!(
        stderr(&admitted).contains("payload receipt  used"),
        "sanity: a valid receipt must be used: {}",
        stderr(&admitted)
    );

    let mut with_both = plan_args(&prepared);
    with_both.push("--receipt-cache".into());
    with_both.push(receipt.as_os_str().to_owned());
    with_both.push("--paranoid".into());
    let both = run_owned(&with_both);
    assert_success(&both, "plan with a valid receipt and --paranoid");
    assert!(
        !stderr(&both).contains("payload receipt  used"),
        "--paranoid must not consult the receipt: {}",
        stderr(&both)
    );

    let mut paranoid_args = plan_args(&prepared);
    paranoid_args.push("--paranoid".into());
    let paranoid = run_owned(&paranoid_args);
    assert_success(&paranoid, "plan --paranoid");
    assert_eq!(
        both.stdout, paranoid.stdout,
        "--paranoid with a receipt must equal a plain --paranoid run"
    );

    remove_dir(&dir);
}

#[test]
fn a_cold_readonly_pass_writes_the_receipt_the_next_reader_uses() {
    let dir = unique_dir("cold-receipt");
    let receipt = dir.join("cold.json");
    let prepared = prepared_fixture();
    let publisher = publisher_fixture();
    assert!(!receipt.exists(), "the receipt path starts absent");

    let mut with_receipt = plan_args(&prepared);
    with_receipt.push("--receipt-cache".into());
    with_receipt.push(receipt.as_os_str().to_owned());
    let cold = run_owned(&with_receipt);
    assert_success(&cold, "plan with an absent receipt");

    let wrote = stderr(&cold);
    assert!(wrote.contains("payload receipt  wrote"), "{wrote}");
    assert!(
        wrote.contains(&receipt.display().to_string()),
        "the line names the exact cache path: {wrote}"
    );
    assert!(
        wrote.contains(&package_id_hex()),
        "the line names the package id: {wrote}"
    );
    assert!(
        wrote.contains(PREPARED_CONTENT_ID),
        "the line names the content id: {wrote}"
    );
    assert!(
        receipt.exists(),
        "a completed read-only pass writes the receipt cache"
    );

    let mut paranoid_args = plan_args(&prepared);
    paranoid_args.push("--paranoid".into());
    let paranoid = run_owned(&paranoid_args);
    assert_success(&paranoid, "plan --paranoid");
    assert_eq!(
        cold.stdout, paranoid.stdout,
        "a cold receipt must not change the answer"
    );

    // The same command, same cache, second process: no stored byte is read.
    let warm = run_owned(&with_receipt);
    assert_success(&warm, "plan with the written receipt");
    let used = stderr(&warm);
    assert!(used.contains("payload receipt  used"), "{used}");
    assert!(used.contains("warm"), "{used}");
    assert_eq!(
        warm.stdout, paranoid.stdout,
        "a warm receipt must not change the answer"
    );

    let _ = publisher;
    remove_dir(&dir);
}

#[test]
fn a_tampered_package_is_never_admitted_on_a_stale_receipt() {
    let dir = unique_dir("tampered");

    // A stale receipt on a tampered payload span: the stamps no longer match,
    // so the receipt is dropped and announced before the full pass refuses the
    // bytes. Weight data is not a signed body, so signature verification still
    // passes and check_receipts is reached.
    let weights_copy = dir.join("weights-copy.safetensors");
    let weights_receipt = dir.join("weights.json");
    std::fs::copy(prepared_fixture(), &weights_copy).expect("copy the prepared fixture");
    assert_success(&seal(&weights_copy, &weights_receipt), "seal the copy");
    tamper_tensor(&weights_copy, "engram.weights-rank-0");

    let mut weights_plan = plan_args(&weights_copy);
    weights_plan.push("--receipt-cache".into());
    weights_plan.push(weights_receipt.as_os_str().to_owned());
    let tampered = run_owned(&weights_plan);
    assert!(
        !tampered.status.success(),
        "a tampered package must fail: {}",
        stderr(&tampered)
    );
    let tampered_stderr = stderr(&tampered);
    assert!(
        tampered_stderr.contains("warning          receipt at"),
        "{tampered_stderr}"
    );
    assert!(
        tampered_stderr.contains("did not match"),
        "{tampered_stderr}"
    );
    assert!(
        tampered_stderr.contains("running the full byte pass"),
        "{tampered_stderr}"
    );
    assert!(
        tampered_stderr.contains("run: ember seal"),
        "{tampered_stderr}"
    );
    assert!(
        !tampered_stderr.contains("payload receipt  used"),
        "a stale receipt must never admit the tampered copy: {tampered_stderr}"
    );

    // A tampered signed body is refused before receipts are consulted at all:
    // no warning is owed, but the receipt is likewise never trusted.
    let manifest_copy = dir.join("manifest-copy.safetensors");
    let manifest_receipt = dir.join("manifest.json");
    std::fs::copy(prepared_fixture(), &manifest_copy).expect("copy the prepared fixture");
    assert_success(
        &seal(&manifest_copy, &manifest_receipt),
        "seal the manifest copy",
    );
    tamper_tensor(&manifest_copy, "flare.manifest");

    let mut manifest_plan = plan_args(&manifest_copy);
    manifest_plan.push("--receipt-cache".into());
    manifest_plan.push(manifest_receipt.as_os_str().to_owned());
    let signature_refused = run_owned(&manifest_plan);
    assert!(
        !signature_refused.status.success(),
        "a tampered signed body must fail: {}",
        stderr(&signature_refused)
    );
    assert!(
        !stderr(&signature_refused).contains("payload receipt  used"),
        "a signature-failed package must never be admitted through a receipt: {}",
        stderr(&signature_refused)
    );

    remove_dir(&dir);
}

/// The v2.1 fixture (packed, seed-7 publisher): a two-rank package whose
/// declaration is `PublisherMetadata.f14`.
fn v21_fixture() -> PathBuf {
    fixture("abi5-payload2-content-id-v21.safetensors")
}

#[test]
fn verify_uses_the_v21_table_by_default_and_streams_with_full() {
    let publisher = publisher_fixture();
    let fast = run(&[
        OsStr::new("verify"),
        v21_fixture().as_os_str(),
        OsStr::new("--publisher"),
        publisher.as_os_str(),
        OsStr::new("--require-content-id"),
    ]);
    assert_success(&fast, "verify (v2.1 table)");
    let fast_stdout = String::from_utf8_lossy(&fast.stdout);
    assert!(
        fast_stdout.contains("signed v2.1 slice table"),
        "{fast_stdout}"
    );
    assert!(
        fast_stdout.contains("content         VERIFIED"),
        "{fast_stdout}"
    );

    let full = run(&[
        OsStr::new("verify"),
        v21_fixture().as_os_str(),
        OsStr::new("--publisher"),
        publisher.as_os_str(),
        OsStr::new("--require-content-id"),
        OsStr::new("--full"),
    ]);
    assert_success(&full, "verify --full");
    let full_stdout = String::from_utf8_lossy(&full.stdout);
    assert!(
        full_stdout.contains("streamed and re-hashed"),
        "{full_stdout}"
    );
    assert!(
        !full_stdout.contains("signed v2.1 slice table"),
        "{full_stdout}"
    );
}

#[test]
fn readonly_verbs_admit_v21_from_the_table_with_identical_stdout() {
    let publisher = publisher_fixture();
    let cache_dir = unique_dir("v21-readonly");
    let cache = cache_dir.join("receipts.json");
    let cases: Vec<(String, Vec<OsString>)> = vec![
        (
            "plan".into(),
            vec![
                "plan".into(),
                "--boot".into(),
                v21_fixture().into_os_string(),
                "--publisher".into(),
                publisher.clone().into_os_string(),
                "--receipt-cache".into(),
                cache.clone().into_os_string(),
                "--rank".into(),
                "0".into(),
            ],
        ),
        (
            "inspect".into(),
            vec![
                "inspect".into(),
                v21_fixture().into_os_string(),
                "--publisher".into(),
                publisher.clone().into_os_string(),
                "--receipt-cache".into(),
                cache.clone().into_os_string(),
                "--json".into(),
            ],
        ),
        (
            "graphs".into(),
            vec![
                "graphs".into(),
                v21_fixture().into_os_string(),
                "--publisher".into(),
                publisher.clone().into_os_string(),
                "--receipt-cache".into(),
                cache.clone().into_os_string(),
                "--json".into(),
            ],
        ),
    ];
    for (label, args) in cases {
        let fast = run_owned(&args);
        assert_success(&fast, &format!("{label} (v2.1 table)"));
        assert!(
            stderr(&fast).contains("payload table   used"),
            "{label}: {}",
            stderr(&fast)
        );

        let mut full_args = args.clone();
        full_args.push("--full".into());
        let full = run_owned(&full_args);
        assert_success(&full, &format!("{label} --full"));
        assert!(
            !stderr(&full).contains("payload table   used"),
            "{label} --full: {}",
            stderr(&full)
        );
        assert_eq!(
            fast.stdout, full.stdout,
            "{label}: the table and full proofs must print identical stdout"
        );
    }
    remove_dir(&cache_dir);
}
