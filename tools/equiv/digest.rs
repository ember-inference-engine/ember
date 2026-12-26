//! Equivalence digest: everything Ember computes on the host before a graph
//! runs, and what it does to tokens after.
//!
//! This file is **injected** into a checkout as
//! `crates/ember-cli/src/equiv_digest.rs` by `tools/equiv/run.sh`. It is not
//! linked into the shipped binary: the runner adds `#[cfg(test)] mod
//! equiv_digest;` to `main.rs` in a throwaway worktree, so the digest can be
//! taken at any commit, including ones that predate the tool.
//!
//! The test reads:
//!
//! * `EMBER_EQUIV_REQUESTS` — a request directory, a `.json`, `.jsonl` or
//!   gzip `ember-agent-replay/1` trace, or a golden-cases file;
//! * `EMBER_EQUIV_PACKAGE` — a package path (optional);
//! * `EMBER_EQUIV_MANIFEST` — a bare signed `flare.metadata` blob (optional;
//!   defaults to `fixtures/gb202-manifest.bin`);
//! * `EMBER_EQUIV_PUBLISHER` — a publisher profile for payload-2 admission
//!   (optional);
//! * `EMBER_EQUIV_OVERLAY` — an overlay directory (optional);
//! * `EMBER_EQUIV_OUT` — where to write the digest (optional: not written);
//! * `EMBER_EQUIV_BUDGET` — an upper bound on a request's decode budget
//!   (0/absent: the request's own `max_tokens`/`max_completion_tokens`);
//! * `EMBER_EQUIV_SAMPLE` — plan only the first N cases of a deterministic
//!   `EMBER_EQUIV_SEED` selection (absent: every case);
//! * `EMBER_EQUIV_SEED` — the selection seed (default 1);
//! * `EMBER_EQUIV_THREADS` — request workers (default: available parallelism,
//!   capped at 8);
//! * `EMBER_EQUIV_DETERMINISM` — `1` builds the digest twice and compares;
//! * `EMBER_EQUIV_COVERAGE` — where to write the branch ledger (optional).
//!
//! Every line is one `(scope, request, stage)` row of hashed fields. Hashes,
//! never contents: prompts and completions stay where they were captured.

use std::collections::BTreeMap;
use std::io::Read as _;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use sha2::{Digest as _, Sha256};

use crate::equiv_digest_coverage::{enter, hit, with_case};

#[path = "digest_parser.rs"]
mod equiv_digest_parser;

const FORMAT: &str = "ember-equiv/1";
const DEFAULT_BUDGET: u32 = 8;
const DEFAULT_SEED: u64 = 1;

// ---------------------------------------------------------------------------
// Hashing helpers

fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

/// Sort every object key before hashing, so a field inserted in another order
/// in another commit cannot produce a false difference.
fn canonical(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut out = serde_json::Map::new();
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            for key in keys {
                out.insert(key.clone(), canonical(&map[key]));
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(canonical).collect()),
        other => other.clone(),
    }
}

fn hash_value(value: &Value) -> String {
    match serde_json::to_vec(&canonical(value)) {
        Ok(bytes) => sha256_hex(&bytes),
        Err(error) => sha256_hex(format!("unserializable: {error}").as_bytes()),
    }
}

fn digest_of<T: serde::Serialize>(value: &T) -> String {
    match serde_json::to_value(value) {
        Ok(value) => hash_value(&value),
        Err(error) => sha256_hex(format!("unserializable: {error}").as_bytes()),
    }
}

fn text_hash(text: &str) -> String {
    sha256_hex(text.as_bytes())
}

/// A refusal message hashed with the worktree path replaced. The same package
/// and request are digested in two different throwaway worktrees; a message
/// that quotes its own repository root must not become a false difference.
fn error_sha(error: impl std::fmt::Display) -> String {
    let mut text = error.to_string();
    let root = repo_root().display().to_string();
    if !root.is_empty() {
        text = text.replace(&root, "<repo>");
    }
    text_hash(&text)
}

/// A field value for a refusal. Its text is hashed, never printed: it can
/// quote the request.
fn refusal(error: impl std::fmt::Display) -> Value {
    json!({"refused": error_sha(error), "kind": "error"})
}

// ---------------------------------------------------------------------------
// Configuration

struct Config {
    package: Option<PathBuf>,
    manifest: Option<PathBuf>,
    requests: PathBuf,
    publisher: Option<PathBuf>,
    overlay: Option<PathBuf>,
    out: Option<PathBuf>,
    /// Non-zero: clamp every request's own budget to this many tokens.
    budget_cap: u32,
    sample: Option<usize>,
    seed: u64,
    threads: usize,
    determinism: bool,
    coverage: Option<PathBuf>,
    parser_corpus: PathBuf,
    parser_skeletons: PathBuf,
}

impl Config {
    fn from_env() -> Result<Self, String> {
        let root = repo_root();
        let requests = match std::env::var_os("EMBER_EQUIV_REQUESTS") {
            Some(path) if !path.is_empty() => PathBuf::from(path),
            _ => {
                let own = root.join("tools/equiv/fixtures/requests.json");
                if own.is_file() {
                    own
                } else {
                    root.join("fixtures/dsv41-prompt-golden/requests.json")
                }
            }
        };
        let manifest = match std::env::var_os("EMBER_EQUIV_MANIFEST") {
            Some(path) if !path.is_empty() => Some(PathBuf::from(path)),
            _ => {
                let bundled = root.join("fixtures/gb202-manifest.bin");
                bundled.is_file().then_some(bundled)
            }
        };
        let opt = |name: &str| {
            std::env::var_os(name)
                .filter(|value| !value.is_empty())
                .map(PathBuf::from)
        };
        let budget_cap = std::env::var("EMBER_EQUIV_BUDGET")
            .ok()
            .and_then(|value| value.parse::<u32>().ok())
            .unwrap_or(0);
        let sample = std::env::var("EMBER_EQUIV_SAMPLE")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|value| *value > 0);
        let seed = std::env::var("EMBER_EQUIV_SEED")
            .ok()
            .and_then(|value| value.parse::<u64>().ok())
            .unwrap_or(DEFAULT_SEED);
        let threads = std::env::var("EMBER_EQUIV_THREADS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|value| *value > 0)
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(std::num::NonZeroUsize::get)
                    .unwrap_or(1)
                    .min(8)
            });
        Ok(Self {
            package: opt("EMBER_EQUIV_PACKAGE"),
            manifest,
            requests,
            publisher: opt("EMBER_EQUIV_PUBLISHER"),
            overlay: opt("EMBER_EQUIV_OVERLAY"),
            out: opt("EMBER_EQUIV_OUT"),
            budget_cap,
            sample,
            seed,
            threads,
            determinism: std::env::var("EMBER_EQUIV_DETERMINISM").as_deref() == Ok("1"),
            coverage: opt("EMBER_EQUIV_COVERAGE"),
            parser_corpus: std::env::var_os("EMBER_EQUIV_PARSER_CORPUS")
                .filter(|value| !value.is_empty())
                .map(PathBuf::from)
                .unwrap_or_else(|| root.join("tools/equiv/fixtures/parser-corpus.json")),
            parser_skeletons: std::env::var_os("EMBER_EQUIV_PARSER_SKELETONS")
                .filter(|value| !value.is_empty())
                .map(PathBuf::from)
                .unwrap_or_else(|| root.join("tools/equiv/fixtures/tool-frame-skeletons.txt")),
        })
    }

    fn describe(&self) -> Value {
        json!({
            "requests_sha256": self
                .requests
                .is_file()
                .then(|| std::fs::read(&self.requests).map(|b| sha256_hex(&b)).unwrap_or_default()),
            "parser_corpus_sha256": self
                .parser_corpus
                .is_file()
                .then(|| std::fs::read(&self.parser_corpus).map(|b| sha256_hex(&b)).unwrap_or_default()),
            "has_package": self.package.is_some(),
            "has_manifest": self.manifest.is_some(),
            "publisher": self.publisher.is_some(),
            "overlay": self.overlay.is_some(),
            "budget_cap": self.budget_cap,
            "sample": self.sample,
            "seed": self.seed,
            "threads": self.threads,
        })
    }
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn repo_path(relative: &str) -> PathBuf {
    repo_root().join(relative)
}

fn manifest_path(cfg: &Config) -> Option<PathBuf> {
    cfg.manifest.clone().or_else(|| {
        let bundled = repo_path("fixtures/gb202-manifest.bin");
        bundled.is_file().then_some(bundled)
    })
}

// ---------------------------------------------------------------------------
// Request loading

#[derive(Debug, Clone)]
struct Case {
    id: String,
    body: Value,
    raw_completion: Option<String>,
    budget: Option<u32>,
}

fn read_maybe_gzip(path: &Path) -> Result<Vec<u8>, String> {
    let raw = std::fs::read(path).map_err(|error| format!("read {}: {error}", path.display()))?;
    if path.extension().and_then(|e| e.to_str()) == Some("gz") {
        let mut out = Vec::new();
        flate2::read::GzDecoder::new(&raw[..])
            .read_to_end(&mut out)
            .map_err(|error| format!("gunzip {}: {error}", path.display()))?;
        Ok(out)
    } else {
        Ok(raw)
    }
}

fn stem(path: &Path) -> String {
    path.file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("request")
        .to_owned()
}

fn cases_from_value(value: &Value, fallback_id: &str) -> Result<Vec<Case>, String> {
    if let Some(cases) = value.get("cases").and_then(Value::as_array) {
        hit("requests.cases");
        return cases
            .iter()
            .enumerate()
            .map(|(index, case)| {
                let id = case
                    .get("id")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("{fallback_id}#{index}"));
                let body = case.get("body").cloned().unwrap_or_else(|| case.clone());
                Ok(Case {
                    id,
                    raw_completion: case
                        .get("raw_completion")
                        .and_then(Value::as_str)
                        .or_else(|| body.get("raw_completion").and_then(Value::as_str))
                        .map(str::to_owned),
                    budget: case
                        .get("budget")
                        .and_then(Value::as_u64)
                        .map(|value| value as u32),
                    body,
                })
            })
            .collect();
    }
    if let Some(cases) = value.get("requests").and_then(Value::as_array) {
        hit("requests.array");
        return cases_from_value(&json!({"cases": cases}), fallback_id);
    }
    // An `ember-agent-replay/1` trace: one request per turn, the recorded raw
    // completion attached to the failing (last) turn.
    if value.get("schema").and_then(Value::as_str) == Some("ember-agent-replay/1") {
        hit("requests.replay");
        let base = value
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or(fallback_id)
            .to_owned();
        let shared = value.get("request").cloned().unwrap_or(json!({}));
        let raw_completion = value
            .get("source")
            .and_then(|source| source.get("raw_completion"))
            .and_then(Value::as_str)
            .map(str::to_owned);
        let turns = value
            .get("turns")
            .and_then(Value::as_array)
            .ok_or_else(|| "trace has no turns".to_owned())?;
        let last = turns.len().saturating_sub(1);
        return turns
            .iter()
            .enumerate()
            .map(|(index, turn)| {
                let mut body = shared.clone();
                if let (Some(dst), Some(src)) = (body.as_object_mut(), turn.as_object()) {
                    for (key, value) in src {
                        if key != "recorded" {
                            dst.insert(key.clone(), value.clone());
                        }
                    }
                }
                Ok(Case {
                    id: format!("{base}#turn{index}"),
                    body,
                    raw_completion: (index == last).then(|| raw_completion.clone()).flatten(),
                    budget: turn.get("budget").and_then(Value::as_u64).map(|v| v as u32),
                })
            })
            .collect();
    }
    if value.get("body").is_some() {
        hit("requests.body");
        return Ok(vec![Case {
            id: value
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or(fallback_id)
                .to_owned(),
            body: value["body"].clone(),
            raw_completion: value
                .get("raw_completion")
                .and_then(Value::as_str)
                .map(str::to_owned),
            budget: value
                .get("budget")
                .and_then(Value::as_u64)
                .map(|v| v as u32),
        }]);
    }
    hit("requests.flat");
    Ok(vec![Case {
        id: fallback_id.to_owned(),
        raw_completion: value
            .get("raw_completion")
            .and_then(Value::as_str)
            .map(str::to_owned),
        budget: value
            .get("max_tokens")
            .and_then(Value::as_u64)
            .map(|v| v as u32),
        body: value.clone(),
    }])
}

fn looks_jsonl(bytes: &[u8], path: &Path) -> bool {
    if path.extension().and_then(|e| e.to_str()) == Some("jsonl") {
        return true;
    }
    match std::str::from_utf8(bytes) {
        Ok(text) => {
            let mut lines = text.lines().filter(|line| !line.trim().is_empty());
            let first = lines.next().unwrap_or_default().trim_start();
            let rest = lines.all(|line| line.trim_start().starts_with('{'));
            first.starts_with('{') && rest && text.lines().count() > 1
        }
        Err(_) => false,
    }
}

fn load_cases(path: &Path) -> Result<Vec<Case>, String> {
    if path.is_dir() {
        hit("requests.directory");
        let mut files: Vec<PathBuf> = std::fs::read_dir(path)
            .map_err(|error| format!("read dir {}: {error}", path.display()))?
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|entry| entry.is_file())
            .filter(|entry| {
                matches!(
                    entry.extension().and_then(|e| e.to_str()),
                    Some("json" | "jsonl" | "gz")
                )
            })
            .collect();
        files.sort();
        let mut cases = Vec::new();
        for file in files {
            cases.extend(load_cases(&file)?);
        }
        if cases.is_empty() {
            return Err(format!("no request files under {}", path.display()));
        }
        return Ok(cases);
    }
    let bytes = read_maybe_gzip(path)?;
    if looks_jsonl(&bytes, path) {
        hit("requests.jsonl");
        let text = String::from_utf8(bytes).map_err(|error| error.to_string())?;
        let mut cases = Vec::new();
        for (index, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let value: Value = serde_json::from_str(line)
                .map_err(|error| format!("{}:{index}: {error}", path.display()))?;
            cases.extend(cases_from_value(
                &value,
                &format!("{}#{index}", stem(path)),
            )?);
        }
        return Ok(cases);
    }
    hit("requests.json");
    let value: Value = serde_json::from_slice(&bytes)
        .map_err(|error| format!("parse {}: {error}", path.display()))?;
    cases_from_value(&value, &stem(path))
}

// ---------------------------------------------------------------------------
// Digest construction

/// A deterministic `--sample N --seed S` subset: rank every case by
/// `sha256(seed || id)` and keep the first N, then restore the corpus order so
/// the digest's line order still follows the request file.
fn sample_cases(cases: Vec<Case>, sample: Option<usize>, seed: u64) -> Vec<Case> {
    let Some(limit) = sample.filter(|limit| *limit < cases.len()) else {
        hit("sample.all");
        return cases;
    };
    hit("sample.subset");
    let mut ranked: Vec<(String, usize)> = cases
        .iter()
        .enumerate()
        .map(|(index, case)| {
            let mut hasher = Sha256::new();
            hasher.update(seed.to_le_bytes());
            hasher.update(case.id.as_bytes());
            (hex::encode(hasher.finalize()), index)
        })
        .collect();
    ranked.sort();
    ranked.truncate(limit);
    let mut kept: Vec<usize> = ranked.into_iter().map(|(_, index)| index).collect();
    kept.sort_unstable();
    let mut selected = Vec::with_capacity(kept.len());
    let mut cases: Vec<Option<Case>> = cases.into_iter().map(Some).collect();
    for index in kept {
        if let Some(case) = cases.get_mut(index).and_then(Option::take) {
            selected.push(case);
        }
    }
    selected
}

/// The decode budget this request really asks for, clamped only by `--budget`.
fn request_budget(case: &Case, cfg: &Config) -> u32 {
    let body = &case.body;
    let asked = if let Some(value) = body.get("max_completion_tokens").and_then(Value::as_u64) {
        hit("request.budget.max_completion_tokens");
        value as u32
    } else if let Some(value) = body.get("max_tokens").and_then(Value::as_u64) {
        hit("request.budget.max_tokens");
        value as u32
    } else if let Some(value) = case.budget {
        hit("request.budget.case");
        value
    } else {
        hit("request.budget.default");
        DEFAULT_BUDGET
    }
    .max(1);
    if cfg.budget_cap > 0 {
        hit("request.budget.capped");
        asked.min(cfg.budget_cap).max(1)
    } else {
        hit("request.budget.uncapped");
        asked
    }
}

fn push_line(
    lines: &mut Vec<Value>,
    scope: &str,
    request: Option<&str>,
    stage: &str,
    fields: Value,
) {
    lines.push(json!({
        "scope": scope,
        "request": request,
        "stage": stage,
        "fields": fields,
    }));
}

fn sampling_request(body: &Value) -> ember_core::SamplingRequest {
    let integer = |value: &Value| -> Option<i128> {
        value
            .as_i64()
            .map(i128::from)
            .or_else(|| value.as_u64().map(i128::from))
            .or_else(|| {
                value
                    .as_f64()
                    .filter(|v| v.fract() == 0.0)
                    .map(|v| v as i128)
            })
    };
    ember_core::SamplingRequest {
        seed: body.get("seed").and_then(Value::as_u64),
        temperature: body.get("temperature").and_then(Value::as_f64),
        top_k: body.get("top_k").and_then(integer),
        top_p: body.get("top_p").and_then(Value::as_f64),
        min_p: body.get("min_p").and_then(Value::as_f64),
        repetition_penalty: body.get("repetition_penalty").and_then(Value::as_f64),
        presence_penalty: body.get("presence_penalty").and_then(Value::as_f64),
        frequency_penalty: body.get("frequency_penalty").and_then(Value::as_f64),
    }
}

#[derive(Clone)]
enum EngramView {
    Catalog(ember_core::engram::EngramCatalog),
    Mailbox(ember_core::PleTable),
    Unavailable(String),
}

struct BootPackage {
    contracts: crate::contract_stage::PackageContracts,
    plan: ember_core::LoadPlan,
    directory: Value,
    ranks: usize,
    p2: Option<std::sync::Arc<ember_core::Payload2>>,
    /// One view per signed rank. The catalog's selected span is rank-local;
    /// hashing rank 0's view for every row would hide a per-rank difference.
    engram: Vec<EngramView>,
    sampling: Option<ember_core::manifest::Sampling>,
    spec_facts: crate::mtp_serve::SpecPackageFacts,
    content: Option<ember_core::ContentIdentity>,
    namespace: String,
    package_sha256: String,
    manifest_sha256: String,
    manifest_id: [u8; 32],
    admission: Value,
    admitted: bool,
    rank_rows: Vec<Value>,
}

fn open_boot(
    cfg: &Config,
    package: Option<&mut ember_core::Package>,
) -> Result<BootPackage, String> {
    let (raw, package_sha256) = if let Some(pkg) = package.as_ref() {
        hit("boot.input.package");
        (
            pkg.manifest_raw.clone(),
            sha256_hex(
                &std::fs::read(&pkg.path)
                    .map_err(|error| format!("read {}: {error}", pkg.path.display()))?,
            ),
        )
    } else if let Some(path) = manifest_path(cfg) {
        hit("boot.input.manifest");
        (
            std::fs::read(&path).map_err(|error| format!("read {}: {error}", path.display()))?,
            "manifest-only".to_owned(),
        )
    } else {
        hit("boot.input.absent");
        return Err("no package or manifest configured".into());
    };
    let manifest_sha256 = sha256_hex(&raw);

    let meta = match package.as_deref() {
        Some(pkg) => pkg
            .metadata_of(&raw)
            .map_err(|error| format!("metadata: {error}"))?,
        None => ember_core::Metadata::parse(&raw, u64::MAX)
            .map_err(|error| format!("manifest: {error}"))?,
    };
    let model = meta
        .model_contract()
        .map_err(|error| format!("model contract: {error}"))?;
    let frontend = meta.frontend_settings().unwrap_or_default();
    let serving = meta.serving_contract().ok();
    hit(if serving.is_some() {
        "boot.serving.declared"
    } else {
        "boot.serving.absent"
    });
    let path = cfg
        .package
        .clone()
        .map(|p| ember_core::Package::primary_path(&p))
        .unwrap_or_else(|| manifest_path(cfg).unwrap_or_else(|| PathBuf::from("gb202")));
    let contracts = crate::contract_stage::PackageContracts {
        path: path.clone(),
        model,
        frontend,
        max_sequence_tokens: serving.as_ref().map_or(0, |s| s.max_sequence_tokens),
        serving_page_tokens: serving.as_ref().map_or(0, |s| s.page_tokens),
        serving_concurrency: serving.as_ref().map_or(0, |s| s.max_active),
        serving_model_id: serving
            .as_ref()
            .map_or_else(String::new, |s| s.model_id.clone()),
        serving_snapshots: serving.as_ref().map_or(0, |s| s.snapshots),
        prefill_chunk_size: serving.as_ref().map_or(0, |s| s.prefill_chunk_size),
    };
    let dir = meta
        .directory()
        .map_err(|error| format!("directory: {error}"))?;
    let plan = ember_core::LoadPlan::build(&dir).map_err(|error| format!("load plan: {error}"))?;
    let directory =
        serde_json::to_value(&dir).map_err(|error| format!("directory json: {error}"))?;
    let facts = meta.facts().ok();
    let sampling = facts.as_ref().and_then(|facts| facts.info.sampling);
    let namespace = facts
        .as_ref()
        .map(|facts| facts.namespace.clone())
        .unwrap_or_default();
    let content = meta.content().ok().flatten();
    let spec_facts = crate::mtp_serve::SpecPackageFacts::from_metadata(&meta, 0);
    let p2: Option<std::sync::Arc<ember_core::Payload2>> = match &meta {
        ember_core::Metadata::P2(p2) => Some(p2.clone()),
        _ => None,
    };
    let mut engram = Vec::new();
    for rank in 0..meta.ranks().max(1) {
        engram.push(match &p2 {
            Some(p2) => match ember_core::engram::EngramCatalog::from_payload2(p2, rank as u32) {
                Ok(catalog) => {
                    hit("boot.engram.catalog");
                    EngramView::Catalog(catalog)
                }
                Err(error) => {
                    hit("boot.engram.catalog_refused");
                    EngramView::Unavailable(error.to_string())
                }
            },
            None => match ember_core::PleTable::from_metadata(&meta) {
                Ok(table) => {
                    hit("boot.engram.mailbox");
                    EngramView::Mailbox(table)
                }
                Err(error) => {
                    hit("boot.engram.mailbox_refused");
                    EngramView::Unavailable(error.to_string())
                }
            },
        });
    }

    // Admission runs once, on the handle the asset and row reads use. A
    // second `Package::open` would have a fresh, unauthenticated `Payload2`
    // and refuse the tokenizer (the real run's hour-long panic).
    let admission = match (&p2, &cfg.publisher) {
        (Some(p2), Some(publisher)) => match crate::publisher_key(publisher) {
            Ok(key) => match p2.admit(&key, ember_core::payload2::AdmissionOptions::paranoid()) {
                Ok(report) => {
                    hit("boot.admission.admitted");
                    json!({
                        "mode": format!("{:?}", report.mode),
                        "bodies": report.bodies,
                        "receipts": format!("{:?}", report.receipts),
                        "deferred": report.deferred,
                        "verified": report.verified,
                        "bytes_hashed": report.bytes_hashed,
                    })
                }
                Err(error) => {
                    hit("boot.admission.refused");
                    refusal(error)
                }
            },
            Err(error) => {
                hit("boot.admission.key_refused");
                refusal(error)
            }
        },
        (Some(_), None) => {
            hit("boot.admission.no_publisher");
            json!({"skipped": "no_publisher"})
        }
        (None, _) => {
            hit("boot.admission.not_payload2");
            json!({"skipped": "not_payload2"})
        }
    };
    let admitted = admission.get("mode").is_some();

    let mut rank_rows = Vec::new();
    for rank in 0..meta.ranks().max(1) {
        match meta.directory_for_rank(rank) {
            Ok(rank_dir) => {
                hit("boot.rank.directory");
                let rank_plan = ember_core::LoadPlan::build(&rank_dir);
                hit(if rank_plan.is_ok() {
                    "boot.rank.plan"
                } else {
                    "boot.rank.plan_refused"
                });
                let directory = serde_json::to_value(&rank_dir).ok();
                let engram_tables = match engram.get(rank) {
                    Some(EngramView::Catalog(catalog)) => catalog.tables.len(),
                    Some(EngramView::Mailbox(_)) => 1,
                    _ => 0,
                };
                rank_rows.push(json!({
                    "rank": rank,
                    "rank_count": meta.ranks().max(1),
                    "directory_sha256": directory.as_ref().map(hash_value),
                    "load_plan_sha256": rank_plan.as_ref().ok().map(digest_of),
                    "load_plan_refused": rank_plan.as_ref().err().map(|error| error_sha(&error)),
                    "engram_tables": engram_tables,
                }));
            }
            Err(error) => {
                hit("boot.rank.directory_refused");
                rank_rows.push(json!({
                    "rank": rank,
                    "rank_count": meta.ranks().max(1),
                    "refused": error_sha(&error),
                }))
            }
        }
    }
    let manifest_id = meta.hash_a();
    Ok(BootPackage {
        contracts,
        plan,
        directory,
        ranks: meta.ranks().max(1),
        p2,
        engram,
        sampling,
        spec_facts,
        content,
        namespace,
        package_sha256,
        manifest_sha256,
        manifest_id,
        admission,
        admitted,
        rank_rows,
    })
}

fn contract_json(boot: &BootPackage) -> Value {
    // `ModelContract` has no `Serialize`; its `Debug` form is the complete
    // field list (Vec/Option only, no maps, so the order is deterministic) and
    // a newly added contract field changes the hash without this table needing
    // an edit.
    json!({
        "model": format!("{:?}", boot.contracts.model),
        "frontend": format!("{:?}", boot.contracts.frontend),
        "serving": {
            "max_sequence_tokens": boot.contracts.max_sequence_tokens,
            "page_tokens": boot.contracts.serving_page_tokens,
            "concurrency": boot.contracts.serving_concurrency,
            "model_id": boot.contracts.serving_model_id,
            "snapshots": boot.contracts.serving_snapshots,
            "prefill_chunk_size": boot.contracts.prefill_chunk_size,
        },
    })
}

fn sampling_policy_json(policy: &ember_core::SamplingPolicy) -> Value {
    let defaults = policy.defaults;
    json!({
        "pinned": policy.pinned,
        "seed": defaults.seed,
        "temperature_bits": defaults.temperature.to_bits(),
        "top_k": defaults.top_k,
        "top_p_bits": defaults.top_p.to_bits(),
        "min_p_bits": defaults.min_p.to_bits(),
        "repeat_penalty_bits": defaults.repeat_penalty.to_bits(),
        "presence_penalty_bits": defaults.presence_penalty.to_bits(),
        "frequency_penalty_bits": defaults.frequency_penalty.to_bits(),
        "ranges": format!("{:?}", defaults.ranges),
    })
}

fn sampling_resolution(policy: &ember_core::SamplingPolicy, body: &Value) -> Value {
    let request = sampling_request(body);
    match policy.resolve(&request) {
        Ok(resolved) => {
            hit("request.sampling.ok");
            json!({
            "seed": resolved.seed,
            "temperature_bits": resolved.sampling.temperature.to_bits(),
            "top_k": resolved.sampling.top_k,
            "top_p_bits": resolved.sampling.top_p.to_bits(),
            "min_p_bits": resolved.sampling.min_p.to_bits(),
            "repeat_penalty_bits": resolved.sampling.repeat_penalty.to_bits(),
            "presence_penalty_bits": resolved.sampling.presence_penalty.to_bits(),
            "frequency_penalty_bits": resolved.sampling.frequency_penalty.to_bits(),
            "zero_is_greedy": policy.zero_is_greedy(&request),
            })
        }
        Err(error) => {
            hit("request.sampling.refused");
            refusal(error)
        }
    }
}

fn spec_catalog_fields(boot: &BootPackage, facts: &crate::mtp_serve::SpecPackageFacts) -> Value {
    use crate::mtp_serve::{PackageEligibility, SpeculativeCatalog};
    match SpeculativeCatalog::validate_package(&boot.contracts.model, &boot.plan, facts) {
        Ok(PackageEligibility::Eligible(catalog)) => {
            hit("boot.spec.eligible");
            json!({
            "eligible": true,
            "graphs": catalog.graphs().iter().map(|graph| json!({
                "name": graph.name,
                "batch": graph.graph.batch,
                "drafts": graph.graph.drafts,
                "width": graph.graph.width,
                "packed": graph.graph.packed,
                "state_rows_per_request": graph.state_rows_per_request,
            })).collect::<Vec<_>>(),
            "max_batch": catalog.max_batch(),
            "max_width": catalog.max_width(),
            "max_drafts": catalog.max_drafts(),
            "execution_rows": catalog.execution_rows(),
            "abi6": catalog.abi6(),
            "packed": catalog.is_packed(),
            })
        }
        Ok(PackageEligibility::NoSpeculativeGraphs) => {
            hit("boot.spec.no_graphs");
            json!({
                "eligible": false,
                "reason": "no_speculative_graphs",
            })
        }
        Ok(PackageEligibility::Unusable(refusal)) => {
            hit("boot.spec.unusable");
            json!({
                "eligible": false,
                "reason": refusal.to_string(),
            })
        }
        Err(refusal) => {
            hit("boot.spec.error");
            json!({
                "eligible": false,
                "reason": refusal.to_string(),
            })
        }
    }
}

fn boot_lines(cfg: &Config, boot: &BootPackage, lines: &mut Vec<Value>) {
    push_line(
        lines,
        "boot",
        None,
        "package",
        json!({
            "format": FORMAT,
            "package_sha256": boot.package_sha256,
            "manifest_sha256": boot.manifest_sha256,
            "signed_manifest_id": hex::encode(boot.manifest_id),
            "ranks": boot.ranks,
            "contract_sha256": hash_value(&contract_json(boot)),
            "directory_sha256": hash_value(&boot.directory),
            "load_plan_sha256": digest_of(&boot.plan),
            "graph_count": boot.contracts.model.graphs.len(),
        }),
    );

    // One row per rank. The request column carries the rank id: four ranks
    // previously collapsed onto the same `(boot, None, rank)` key, which the
    // comparer refused as a duplicate row on the real package.
    for rank in boot.rank_rows.clone() {
        let id = rank["rank"].as_u64().unwrap_or_default();
        push_line(lines, "boot", Some(&format!("rank{id}")), "rank", rank);
    }

    push_line(
        lines,
        "boot",
        None,
        "admission",
        json!({"digest": hash_value(&boot.admission), "detail": boot.admission}),
    );

    let overlay = match &cfg.overlay {
        Some(dir) => match crate::overlay::Overlay::load(dir) {
            Ok(overlay) => {
                hit("boot.overlay.loaded");
                json!({
                "manifest_sha256": std::fs::read(dir.join("overlay.json"))
                    .map(|raw| sha256_hex(&raw))
                    .unwrap_or_default(),
                "manifest_digest": hash_value(
                    &serde_json::from_slice::<Value>(&std::fs::read(dir.join("overlay.json")).unwrap_or_default())
                        .unwrap_or(Value::Null)
                ),
                "base_primary_sha256": overlay.base_primary_sha256(),
                "deployment": overlay.deployment(),
                "nodes_replaced": overlay.nodes_replaced(),
                })
            }
            Err(error) => {
                hit("boot.overlay.refused");
                refusal(error)
            }
        },
        None => {
            hit("boot.overlay.none");
            json!({"skipped": "no_overlay"})
        }
    };
    push_line(
        lines,
        "boot",
        None,
        "overlay",
        json!({"digest": hash_value(&overlay), "detail": overlay}),
    );

    push_line(
        lines,
        "boot",
        None,
        "sampling_policy",
        json!({
            "digest": hash_value(&sampling_policy_json(&sampling_policy(boot))),
        }),
    );
}

fn sampling_policy(boot: &BootPackage) -> ember_core::SamplingPolicy {
    match boot.sampling {
        Some(sampling) => {
            hit("boot.sampling.package");
            ember_core::SamplingPolicy::package(sampling)
        }
        None => {
            hit("boot.sampling.fallback");
            ember_core::SamplingPolicy::fallback(ember_core::manifest::Sampling::default())
        }
    }
}

fn frame_json(frame: &ember_core::Frame, reports: &[crate::contract_stage::Report]) -> Value {
    let mut writes = Vec::new();
    for launch in 0..=frame.launches {
        for write in frame.block(launch) {
            writes.push(json!({
                "launch": launch,
                "buffer": write.buffer,
                "offset": write.offset,
                "len": write.len,
                "addr": write.addr,
                "data_sha256": write.data.as_ref().map(|d| sha256_hex(d)),
                "synchronous": write.synchronous,
                "stream": write.stream,
            }));
        }
    }
    let host: Vec<Value> = frame
        .host
        .iter()
        .map(|stage| {
            json!({
                "launch": stage.launch,
                "addr": stage.addr,
                "bytes_sha256": sha256_hex(&stage.bytes),
            })
        })
        .collect();
    let reports: Vec<Value> = reports
        .iter()
        .map(|report| {
            json!({
                "graph": report.graph,
                "bytes": report.bytes,
                "skipped": report.skipped,
                "sample": report.sample,
                "pending_input": report.pending_input,
                "prompt_start": report.prompt_start,
                "prompt_end": report.prompt_end,
                "frame": report.frame,
                "sequence": report.sequence,
                "boundary": report.boundary,
            })
        })
        .collect();
    json!({
        "launches": frame.launches,
        "writes": writes,
        "host": host,
        "launch_streams": frame.launch_streams,
        "unresolved": frame.unresolved,
        "reports": reports,
    })
}

fn prompt_fields(
    body: &Value,
    tokenizer: &ember_core::Tokenizer,
    front: &crate::chat_frontend::ChatFrontend,
) -> (Value, Vec<u32>) {
    match crate::recipe_conformance::ember_golden_prompt(front, tokenizer, body) {
        Ok((text, ids)) => {
            hit("request.render.ok");
            (
                json!({
                    "prompt_sha256": text_hash(&text),
                    "prompt_bytes": text.len(),
                    "tokens_sha256": hash_value(&json!(ids)),
                    "tokens": ids.len(),
                }),
                ids,
            )
        }
        Err(error) => {
            hit("request.render.refused");
            (refusal(error), Vec::new())
        }
    }
}

/// Resolve repository-relative local image paths (a fixture names one; a
/// fleet capture may too) without changing inline base64 or data URLs. Cargo
/// runs a test with the crate directory as its working directory, not the
/// repository root.
fn resolve_image_paths(body: &Value) -> Value {
    let mut body = body.clone();
    let resolve = |value: &mut Value| {
        if let Some(path) = value.as_str() {
            if !path.starts_with("data:")
                && !path.starts_with("http")
                && !Path::new(path).is_absolute()
            {
                *value = Value::String(repo_path(path).display().to_string());
            }
        }
    };
    if let Some(value) = body.get_mut("image_path") {
        resolve(value);
    }
    if let Some(list) = body.get_mut("images").and_then(Value::as_array_mut) {
        for entry in list {
            resolve(entry);
        }
    }
    if let Some(messages) = body.get_mut("messages").and_then(Value::as_array_mut) {
        for message in messages {
            if let Some(parts) = message.get_mut("content").and_then(Value::as_array_mut) {
                for part in parts {
                    if let Some(url) = part.get_mut("image_url").and_then(|u| u.get_mut("url")) {
                        resolve(url);
                    }
                }
            }
        }
    }
    body
}

fn image_fields(
    boot: &BootPackage,
    body: &Value,
) -> Option<(Value, Vec<ember_core::VisionInputs>)> {
    let max_images = boot.contracts.model.vision.max_images.max(1);
    let body = &resolve_image_paths(body);
    let images =
        match crate::serve::request_images(body, true, max_images, false, "/v1/chat/completions") {
            Ok(images) => images,
            Err(error) => {
                let count = crate::modality::request_image_count(body);
                hit(if count > 0 {
                    "request.vision.request_refused"
                } else {
                    "request.vision.no_images"
                });
                return (count > 0).then(|| {
                    (
                        json!({"refused_at": "request", "refused": error_sha(&error)}),
                        Vec::new(),
                    )
                });
            }
        };
    if images.is_empty() {
        hit("request.vision.none");
        return None;
    }
    let geometry = match crate::contract_stage::image_geometry(&boot.contracts) {
        Ok(geometry) => geometry,
        Err(error) => {
            hit("request.vision.geometry_refused");
            return Some((
                json!({"refused_at": "geometry", "refused": error_sha(&error)}),
                Vec::new(),
            ));
        }
    };
    let bounds = match crate::contract_stage::image_bounds(&boot.contracts) {
        Ok(bounds) => bounds,
        Err(error) => {
            hit("request.vision.bounds_refused");
            return Some((
                json!({"refused_at": "bounds", "refused": error_sha(&error)}),
                Vec::new(),
            ));
        }
    };
    let mut out = Vec::new();
    let mut inputs_for_plan = Vec::new();
    for (width, height, rgb) in images {
        match crate::contract_stage::preprocess_image(
            &boot.contracts,
            &rgb,
            width,
            height,
            geometry,
            bounds,
        ) {
            Ok(inputs) => {
                hit("request.vision.preprocessed");
                inputs_for_plan.push(inputs.clone());
                out.push(json!({
                "width": inputs.width,
                "height": inputs.height,
                "patches": inputs.num_patches,
                "positions": format!("{:?}", inputs.positions),
                "image_tokens": inputs.image_tokens,
                "published_features": inputs.published_features,
                "cu_seqlens": inputs.cu_seqlens,
                "pixel_sha256": hash_value(&json!(inputs.pixel_values)),
                "position_ids_sha256": hash_value(&json!(inputs.position_ids)),
                "interpolation_indices_sha256": hash_value(&json!(inputs.interpolation_indices)),
                "interpolation_weights_sha256": hash_value(&json!(inputs.interpolation_weights)),
                "merge_indices_sha256": hash_value(&json!(inputs.merge_indices)),
            }));
            }
            Err(error) => {
                hit("request.vision.preprocess_refused");
                out.push(json!({
                    "refused_at": "preprocess",
                    "refused": error_sha(&error),
                }))
            }
        }
    }
    Some((json!({"images": out}), inputs_for_plan))
}

fn audio_fields(boot: &BootPackage, body: &Value) -> Option<Value> {
    match crate::serve::request_audio_with_floor(
        body,
        boot.contracts.model.audio.as_ref(),
        ember_core::audio::NO_SPEECH_RMS_FLOOR,
    ) {
        Ok(Some(upload)) => {
            hit("request.audio.present");
            Some(json!({
                "num_frames": upload.inputs.num_frames,
                "num_tokens": upload.inputs.num_tokens,
                "features_sha256": hash_value(&json!(upload.inputs.features)),
                "mask_sha256": hash_value(&json!(&upload.inputs.feature_mask)),
                "message": upload.message,
            }))
        }
        Ok(None) => {
            hit("request.audio.none");
            None
        }
        Err(error) => {
            hit("request.audio.refused");
            Some(refusal(error))
        }
    }
}

fn engram_bytes(
    boot: &BootPackage,
    table: &ember_core::engram::EngramTable,
    rows: &[u64],
) -> Value {
    let Some(p2) = &boot.p2 else {
        hit("request.engram.bytes.not_payload2");
        return json!({"skipped": "not_payload2"});
    };
    if !boot.admitted {
        hit("request.engram.bytes.unauthenticated");
        return json!({"skipped": "unauthenticated"});
    }
    let mut source = match ember_core::engram::RowSource::for_payload2(p2, table) {
        Ok(source) => source,
        Err(error) => {
            hit("request.engram.bytes.source_refused");
            return refusal(error);
        }
    };
    match source.stage(rows) {
        Ok((weights, scales)) => {
            hit("request.engram.bytes.staged");
            json!({
                "weights": weights.len(),
                "weights_sha256": sha256_hex(&weights),
                "scales": scales.len(),
                "scales_sha256": sha256_hex(&scales),
            })
        }
        Err(error) => {
            hit("request.engram.bytes.stage_refused");
            refusal(error)
        }
    }
}

fn engram_fields(boot: &BootPackage, ids: &[u32], rank: usize) -> Value {
    let ids_i64: Vec<i64> = ids.iter().map(|id| i64::from(*id)).collect();
    match boot.engram.get(rank) {
        Some(EngramView::Catalog(catalog)) => {
            hit("request.engram.catalog");
            let mut tables = Vec::new();
            for table in &catalog.tables {
                let hasher = match table.hasher(catalog) {
                    Ok(hasher) => hasher,
                    Err(error) => {
                        hit("request.engram.hasher_refused");
                        return refusal(error);
                    }
                };
                let rows = match hasher.row_ids(&ids_i64) {
                    Ok(rows) => rows,
                    Err(error) => {
                        hit("request.engram.rows_refused");
                        return refusal(error);
                    }
                };
                tables.push(json!({
                    "layer": table.layer,
                    "heads": table.heads(),
                    "staged_heads": table.staged_heads(),
                    "selected_rows": table.selected.rows,
                    "rows": rows.len(),
                    "ids_sha256": hash_value(&json!(rows)),
                    "bytes": engram_bytes(boot, table, &rows),
                }));
            }
            json!({"rank": rank, "catalog": tables})
        }
        Some(EngramView::Mailbox(table)) => {
            hit("request.engram.mailbox");
            let rows = table.rows_for_padded(&ids_i64, table.pad_token as i64);
            json!({
                "rank": rank,
                "mailbox": {
                    "layer": table.layer,
                    "heads": table.heads(),
                    "rows": rows.len(),
                    "ids_sha256": hash_value(&json!(rows)),
                }
            })
        }
        Some(EngramView::Unavailable(error)) => {
            hit("request.engram.unavailable");
            json!({
                "rank": rank,
                "unavailable": text_hash(error),
            })
        }
        None => {
            hit("request.engram.no_rank");
            json!({"rank": rank, "unavailable": "no_rank_view"})
        }
    }
}

struct Harness {
    boot: BootPackage,
    tokenizer: ember_core::Tokenizer,
    front: crate::chat_frontend::ChatFrontend,
    prefix: crate::serve::PrefixBoot,
    spec: Option<crate::mtp_serve::SpeculativeCatalog>,
    frontend_fields: Value,
    template_fields: Value,
}

fn render_identity(
    front: &crate::chat_frontend::ChatFrontend,
    body: &Value,
) -> crate::prefix_cache::RenderIdentity {
    let thinking = body
        .get("thinking")
        .and_then(Value::as_bool)
        .unwrap_or_else(|| front.prompt_opens_thinking(None));
    crate::serve::prefix_render(thinking, &ember_core::RenderOptions::default())
}

fn key_fields(key: &crate::prefix_cache::PackageIdentity) -> Value {
    json!({
        "span": key.span(),
        "domain_sha256": hex::encode(key.domain_digest()),
        // Debug is the complete field list; a new key field changes the hash
        // without this table needing an edit.
        "key_sha256": text_hash(&format!("{key:?}")),
    })
}

fn spec_fields(harness: &Harness, ids: &[u32], budget: u32) -> Value {
    let Some(catalog) = &harness.spec else {
        hit("request.spec.not_eligible");
        return json!({"skipped": "not_eligible"});
    };
    if ids.is_empty() {
        hit("request.spec.no_tokens");
        return json!({"skipped": "no_tokens"});
    }
    let sampling = match sampling_policy(&harness.boot).resolve(&ember_core::SamplingRequest {
        seed: None,
        temperature: None,
        top_k: None,
        top_p: None,
        min_p: None,
        repetition_penalty: None,
        presence_penalty: None,
        frequency_penalty: None,
    }) {
        Ok(resolved) => resolved.sampling,
        Err(error) => {
            hit("request.spec.sampling_refused");
            return refusal(error);
        }
    };
    let width = catalog.max_width();
    let policy = crate::mtp_serve::VerificationPolicy {
        draft_tokens: width.saturating_sub(1).min(catalog.max_drafts()),
        adaptive: true,
        max_verification_tokens: width,
        alpha: 0.6,
    };
    if let Err(error) = policy.validate() {
        hit("request.spec.policy_refused");
        return refusal(error);
    }
    let first = *ids.last().expect("non-empty ids");
    let mut record_words = [0i64; 24];
    record_words[0] = 1;
    record_words[1] = 5;
    record_words[2] = ids.len() as i64;
    record_words[3] = 1;
    record_words[4] = i64::from(first);
    record_words[5] = 1;
    record_words[8] = 1;
    record_words[12] = -1;
    record_words[13] = ids.len().saturating_sub(1) as i64;
    record_words[15] = 1;
    record_words[16] = i64::from(first);
    for slot in &mut record_words[17..24] {
        *slot = -1;
    }
    let record =
        ember_core::mtp::Record::from_words(&record_words).expect("valid admission record");
    let context = harness
        .boot
        .contracts
        .max_sequence_tokens
        .max(ids.len() as u64 + budget as u64);
    let lane = match crate::mtp_serve::ServingLane::from_admission_record(
        &record,
        1,
        ids.len(),
        first,
        budget as usize,
        context as usize,
        Vec::new(),
        ember_core::mtp::EosPolicy::default(),
        harness.boot.contracts.model.vocabulary as u32,
        false,
        false,
    ) {
        Ok(lane) => lane,
        Err(error) => {
            hit("request.spec.lane_refused");
            return refusal(error);
        }
    };
    let planned = match catalog.plan(std::slice::from_ref(&lane), width) {
        Ok(plan) => plan,
        Err(error) => {
            hit("request.spec.plan_refused");
            return refusal(error);
        }
    };
    let graph = planned.named.name.clone();
    let length = planned
        .lengths
        .first()
        .copied()
        .flatten()
        .unwrap_or_else(|| planned.named.graph.width)
        .max(1);
    let pages: Vec<i32> = (0..8).collect();
    let stage_lane = crate::contract_stage::SpecStageLane {
        row: 0,
        slot: 0,
        state_slot: crate::contract_stage::speculative_state_slot(0, catalog.execution_rows()),
        generation: 1,
        consumed: ids.len() as i64,
        length,
        pending: i64::from(first),
        pages: &pages,
        seed: sampling.seed,
        top_k: sampling.top_k,
        eos_count: 0,
    };
    let staging = match crate::contract_stage::speculative_round(
        &harness.boot.contracts,
        &harness.boot.plan,
        &graph,
        stage_lane,
        5,
        budget,
        &sampling,
        &[],
        catalog.execution_rows(),
    ) {
        Ok((frame, report)) => {
            hit("request.spec.staged");
            frame_json(&frame, &[report])
        }
        Err(error) => {
            hit("request.spec.stage_refused");
            json!({"refused": error_sha(&error)})
        }
    };
    json!({
        "policy": {
            "draft_tokens": policy.draft_tokens,
            "adaptive": policy.adaptive,
            "max_verification_tokens": policy.max_verification_tokens,
            "alpha_bits": policy.alpha.to_bits(),
        },
        "graph": graph,
        "lengths": planned.lengths,
        "submitted": planned.submitted,
        "total_rows": planned.total_rows,
        "graph_width": planned.named.graph.width,
        "graph_batch": planned.named.graph.batch,
        "graph_drafts": planned.named.graph.drafts,
        "staging_sha256": hash_value(&staging),
        "staging": staging,
    })
}

fn prefix_fields(harness: &Harness, body: &Value, ids: &[u32], budget: u32) -> Value {
    if ids.is_empty() {
        hit("request.prefix.no_tokens");
        return json!({"skipped": "no_tokens"});
    }
    hit("request.prefix.ok");
    let render = render_identity(&harness.front, body);
    let key = harness.prefix.key(ids.to_vec(), render);
    let page_tokens = harness.boot.contracts.serving_page_tokens.max(1) as usize;
    let replay = ids.len().saturating_sub(1);
    let boundary = crate::serve::session_prompt_span(ids.len(), page_tokens, replay);
    let stored = crate::serve::session_store_tokens_at(
        ids,
        boundary,
        boundary,
        page_tokens,
        crate::serve::PrefixExact::Off,
    );
    let resume = match crate::contract_stage::default_ladder_resume(
        &harness.boot.contracts,
        boundary,
        ids.len(),
        budget,
        None,
    ) {
        Ok(names) => json!({"ladder": names}),
        Err(error) => {
            hit("request.prefix.resume_refused");
            json!({"refused": error_sha(&error)})
        }
    };
    let session = match crate::contract_stage::default_ladder_session(
        &harness.boot.contracts,
        ids.len(),
        budget,
        boundary,
        page_tokens,
        boundary,
        crate::serve::PrefixExact::Off,
    ) {
        Ok((names, windows)) => json!({"ladder": names, "windows": windows}),
        Err(error) => {
            hit("request.prefix.session_refused");
            json!({"refused": error_sha(&error)})
        }
    };
    let block_tokens = 16usize;
    let chain = crate::session_cache::BlockChain::new(block_tokens, key.domain_digest(), ids);
    json!({
        "unknown": harness.prefix.unknown_reason(),
        "key": key_fields(&key),
        "session_boundary": boundary,
        "stored_tokens": stored.as_ref().map(Vec::len),
        "resume": resume,
        "session": session,
        "chain_blocks": chain.blocks(),
    })
}

fn reply_fields(harness: &Harness, body: &Value, ids: &[u32], raw: &str) -> Value {
    let reply = match harness.tokenizer.encode(raw) {
        Ok(reply) => {
            hit("request.reply.encoded");
            reply
        }
        Err(error) => {
            hit("request.reply.refused");
            return refusal(error);
        }
    };
    let mut fed = Vec::with_capacity(ids.len() + reply.len());
    fed.extend_from_slice(ids);
    fed.extend_from_slice(&reply);
    let render = render_identity(&harness.front, body);
    let key = harness.prefix.key(fed, render);
    json!({
        "reply_tokens": reply.len(),
        "stored_tokens": ids.len() + reply.len().saturating_sub(1),
        "key": key_fields(&key),
    })
}

fn plan_fields(
    boot: &BootPackage,
    body: &Value,
    ids: &[u32],
    budget: u32,
    prefill_chunk: usize,
    images: &[ember_core::VisionInputs],
) -> Value {
    let policy = sampling_policy(boot);
    let sampling = match policy.resolve(&sampling_request(body)) {
        Ok(resolved) => resolved.sampling,
        Err(error) => {
            hit("request.plan.sampling_refused");
            return json!({"refused": error_sha(&error)});
        }
    };
    let names = match crate::contract_stage::with_prefill_chunk_cap(Some(prefill_chunk), || {
        crate::contract_stage::default_ladder(&boot.contracts, ids.len(), budget)
    }) {
        Ok(names) => names,
        Err(error) => {
            hit("request.plan.ladder_refused");
            return refusal(error);
        }
    };
    let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let windows = vec![None; name_refs.len()];
    match crate::contract_stage::with_prefill_chunk_cap(Some(prefill_chunk), || {
        crate::contract_stage::ladder(
            &boot.contracts,
            &boot.plan,
            &name_refs,
            ids,
            None,
            budget,
            &sampling,
            images,
            &windows,
            crate::contract_stage::Placement::default(),
        )
    }) {
        Ok((frame, reports)) => {
            hit("request.plan.staged");
            let staging = frame_json(&frame, &reports);
            json!({
                "ladder": names,
                "ladder_sha256": hash_value(&json!(names)),
                "staging_sha256": hash_value(&staging),
                "launches": frame.launches,
                "bytes": reports.iter().map(|r| r.bytes).sum::<usize>(),
            })
        }
        Err(error) => {
            hit("request.plan.stage_refused");
            json!({
                "ladder": names,
                "refused": error_sha(&error),
            })
        }
    }
}

fn frontend_kind_name(front: &crate::chat_frontend::ChatFrontend) -> String {
    match &front.kind {
        crate::chat_frontend::ChatFrontendKind::Legacy(format) => format!("legacy:{format:?}"),
        crate::chat_frontend::ChatFrontendKind::Native(family) => format!("native:{family:?}"),
    }
}

fn sha256_array(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

fn load_frontend(
    cfg: &Config,
    mut package: Option<&mut ember_core::Package>,
    boot: &BootPackage,
) -> (
    ember_core::Tokenizer,
    crate::chat_frontend::ChatFrontend,
    Value,
    Value,
    [u8; 32],
) {
    let fixture = || {
        let bytes = crate::recipe_conformance::fixture_bytes("tokenizer.json.zst");
        match ember_core::Tokenizer::from_json(&bytes) {
            Ok(tokenizer) => (
                tokenizer,
                crate::recipe_conformance::dsml_frontend(),
                "fixture",
                None::<Vec<u8>>,
            ),
            Err(error) => panic!("the checked-in fixture tokenizer must parse: {error}"),
        }
    };
    let mut template_fields = json!({"skipped": "no_package"});
    let (tokenizer, front, source, blob) = match (cfg.package.as_ref(), package.as_deref_mut()) {
        (Some(_), Some(pkg)) => {
            hit("boot.frontend.package");
            let blob = match pkg.read_blob("tokenizer") {
                Ok(blob) => blob,
                Err(error) => {
                    hit("boot.frontend.tokenizer_read_refused");
                    let (tokenizer, front, _, _) = fixture();
                    let frontend = json!({
                        "source": "fixture-tokenizer-refused",
                        "refusal_sha256": error_sha(&error),
                    });
                    let fields = json!({
                        "source": "fixture-tokenizer-refused",
                        "tokenizer_id_space": tokenizer.id_space(),
                        "tokenizer_vocab_len": tokenizer.vocab_len(),
                        "frontend_refusal_sha256": text_hash(&format!("{:?}", front.refusal())),
                        "frontend_kind": frontend_kind_name(&front),
                        "frontend_style": format!("{:?}", front.style),
                        "refusal_sha256": frontend["refusal_sha256"].clone(),
                    });
                    return (tokenizer, front, fields, template_fields, [0u8; 32]);
                }
            };
            let tokenizer = match ember_core::Tokenizer::from_json(&blob) {
                Ok(tokenizer) => tokenizer,
                Err(error) => {
                    hit("boot.frontend.tokenizer_parse_refused");
                    let (tokenizer, front, _, _) = fixture();
                    let fields = json!({
                        "source": "fixture-tokenizer-refused",
                        "refusal_sha256": error_sha(&error),
                        "tokenizer_id_space": tokenizer.id_space(),
                        "tokenizer_vocab_len": tokenizer.vocab_len(),
                    });
                    return (tokenizer, front, fields, template_fields, [0u8; 32]);
                }
            };
            let front = match crate::chat_frontend::load(pkg, &boot.contracts, &tokenizer) {
                Ok(front) => {
                    hit("boot.frontend.loaded");
                    front
                }
                Err(error) => {
                    hit("boot.frontend.refused");
                    // A refused frontend still renders nothing; keep the
                    // refusal in the digest instead of aborting the run.
                    let mut fields =
                        json!({"source": "package", "frontend_refusal_sha256": error_sha(&error)});
                    fields["frontend_kind"] = json!("refused");
                    fields["frontend_style"] = json!("refused");
                    fields["tokenizer_id_space"] = json!(tokenizer.id_space());
                    fields["tokenizer_vocab_len"] = json!(tokenizer.vocab_len());
                    return (
                        tokenizer,
                        crate::recipe_conformance::dsml_frontend(),
                        fields,
                        template_fields,
                        sha256_array(&blob),
                    );
                }
            };
            (tokenizer, front, "package", Some(blob))
        }
        _ => {
            hit("boot.frontend.fixture");
            let (tokenizer, front, source, _) = fixture();
            (tokenizer, front, source, None)
        }
    };

    let mut asset = json!({"skipped": "not_payload2"});
    if let Some(pkg) = package.as_deref_mut() {
        let mut template = json!({"skipped": "no_chat_template"});
        if pkg.asset("chat_template").is_ok() {
            match pkg.read_blob("chat_template") {
                Ok(bytes) => {
                    hit("boot.template.asset");
                    template = json!({
                        "bytes": bytes.len(),
                        "sha256": sha256_hex(&bytes),
                    });
                }
                Err(error) => {
                    hit("boot.template.read_refused");
                    template = json!({"refused": error_sha(&error)});
                }
            }
        } else {
            hit("boot.template.no_asset");
        }
        let encoder = if pkg.asset("deepseek_encoder").is_ok() {
            hit("boot.encoder.asset");
            pkg.read_blob("deepseek_encoder")
                .map(|bytes| json!({"bytes": bytes.len(), "sha256": sha256_hex(&bytes)}))
                .unwrap_or_else(|error| {
                    hit("boot.encoder.read_refused");
                    json!({"refused": error_sha(&error)})
                })
        } else {
            hit("boot.encoder.no_asset");
            json!({"skipped": "no_deepseek_encoder"})
        };
        asset = json!({
            "chat_template": template,
            "deepseek_encoder": encoder,
        });
        template_fields = asset.clone();
    } else {
        hit("boot.template.not_payload2");
    }
    let tokenizer_sha = blob.as_deref().map(sha256_array).unwrap_or([0u8; 32]);
    let frontend_fields = json!({
        "source": source,
        "tokenizer_id_space": tokenizer.id_space(),
        "tokenizer_vocab_len": tokenizer.vocab_len(),
        "tokenizer_sha256": blob.as_deref().map(sha256_hex),
        "frontend_refusal_sha256": text_hash(&format!("{:?}", front.refusal())),
        "frontend_kind": match &front.kind {
            crate::chat_frontend::ChatFrontendKind::Legacy(format) => format!("legacy:{format:?}"),
            crate::chat_frontend::ChatFrontendKind::Native(family) => format!("native:{family:?}"),
        },
        "frontend_style": format!("{:?}", front.style),
        "assets": asset,
    });
    (
        tokenizer,
        front,
        frontend_fields,
        template_fields,
        tokenizer_sha,
    )
}

fn build_prefix_boot(
    boot: &BootPackage,
    tokenizer_sha: [u8; 32],
    speculative: bool,
) -> crate::serve::PrefixBoot {
    let content = boot.content.as_ref();
    let weights =
        crate::serve::prefix_model_digest(content, &boot.contracts.serving_model_id, &boot.plan);
    let engram = if matches!(boot.engram.first(), Some(EngramView::Catalog(_))) {
        crate::prefix_cache::EngramIdentity::Full
    } else {
        crate::prefix_cache::EngramIdentity::Legacy
    };
    crate::serve::PrefixBoot {
        content_id: content.map(|content| crate::prefix_cache::ContentDigest::new(content.digest)),
        content_origin: content.map(|_| crate::serve::ContentOrigin::Declared),
        weights: Some(weights),
        tokenizer: Some(crate::prefix_cache::ContentDigest::new(tokenizer_sha)),
        namespace: if boot.namespace.is_empty() {
            "equiv".to_owned()
        } else {
            boot.namespace.clone()
        },
        mode: if speculative {
            crate::prefix_cache::ContinuationMode::Mtp
        } else {
            crate::prefix_cache::ContinuationMode::Ordinary
        },
        context: crate::prefix_cache::ContextGeometry {
            context_tokens: boot.contracts.max_sequence_tokens.min(u32::MAX as u64) as u32,
            page_tokens: boot.contracts.serving_page_tokens.min(u32::MAX as u64) as u32,
        },
        adapter: crate::prefix_cache::AdapterIdentity::Base,
        engram,
        capacity_pages: None,
        page_bytes: 0,
    }
}

fn case_lines(harness: &Harness, case: &Case, cfg: &Config, prefill_chunk: usize) -> Vec<Value> {
    let _case = enter(&case.id);
    let mut lines = Vec::new();
    let budget = request_budget(case, cfg);
    push_line(
        &mut lines,
        "request",
        Some(&case.id),
        "request",
        json!({
            "id_sha256": text_hash(&case.id),
            "budget": budget,
            "max_tokens": case.body.get("max_tokens").cloned().unwrap_or(Value::Null),
            "max_completion_tokens": case.body.get("max_completion_tokens").cloned().unwrap_or(Value::Null),
            "has_raw_completion": case.raw_completion.is_some(),
            "body_sha256": hash_value(&case.body),
        }),
    );
    let (render, ids) = prompt_fields(&case.body, &harness.tokenizer, &harness.front);
    push_line(&mut lines, "request", Some(&case.id), "render", render);
    push_line(
        &mut lines,
        "request",
        Some(&case.id),
        "engram",
        engram_fields(&harness.boot, &ids, 0),
    );
    push_line(
        &mut lines,
        "request",
        Some(&case.id),
        "sampling",
        sampling_resolution(&sampling_policy(&harness.boot), &case.body),
    );
    push_line(
        &mut lines,
        "request",
        Some(&case.id),
        "prefix",
        prefix_fields(harness, &case.body, &ids, budget),
    );
    if let Some(raw) = &case.raw_completion {
        hit("request.reply.present");
        push_line(
            &mut lines,
            "request",
            Some(&case.id),
            "reply",
            reply_fields(harness, &case.body, &ids, raw),
        );
    } else {
        hit("request.reply.absent");
    }
    push_line(
        &mut lines,
        "request",
        Some(&case.id),
        "spec",
        spec_fields(harness, &ids, budget),
    );
    let vision = image_fields(&harness.boot, &case.body);
    let vision_inputs = match &vision {
        Some((_, inputs)) => inputs.clone(),
        None => Vec::new(),
    };
    if let Some((fields, _)) = &vision {
        push_line(
            &mut lines,
            "request",
            Some(&case.id),
            "vision",
            fields.clone(),
        );
    }
    if let Some(audio) = audio_fields(&harness.boot, &case.body) {
        push_line(&mut lines, "request", Some(&case.id), "audio", audio);
    }
    if ids.is_empty() {
        hit("request.plan.no_tokens");
        push_line(
            &mut lines,
            "request",
            Some(&case.id),
            "plan",
            json!({"skipped": "no_tokens"}),
        );
    } else {
        push_line(
            &mut lines,
            "request",
            Some(&case.id),
            "plan",
            plan_fields(
                &harness.boot,
                &case.body,
                &ids,
                budget,
                prefill_chunk,
                &vision_inputs,
            ),
        );
    }
    if let Some(raw) = &case.raw_completion {
        hit("request.parser.present");
        push_line(
            &mut lines,
            "request",
            Some(&case.id),
            "parser",
            equiv_digest_parser::parser_fields(&case.body, raw),
        );
    } else {
        hit("request.parser.absent");
    }
    lines
}

fn build(cfg: &Config) -> Result<Vec<Value>, String> {
    let cases = sample_cases(load_cases(&cfg.requests)?, cfg.sample, cfg.seed);
    if cases.is_empty() {
        return Err("no requests".into());
    }
    let mut package = match &cfg.package {
        Some(path) => Some(
            ember_core::Package::open(ember_core::Package::primary_path(path))
                .map_err(|error| format!("open {}: {error}", path.display()))?,
        ),
        None => None,
    };
    let mut boot = open_boot(cfg, package.as_mut())?;
    let (tokenizer, front, frontend_fields, template_fields, tokenizer_sha) =
        load_frontend(cfg, package.as_mut(), &boot);

    // The tokenizer blob's id space is part of the speculative facts; rebuild
    // the facts after the asset is authenticated and revalidate the catalog.
    let mut spec_facts = boot.spec_facts.clone();
    spec_facts.tokenizer_id_space = tokenizer.id_space();
    let spec_catalog = {
        use crate::mtp_serve::{PackageEligibility, SpeculativeCatalog};
        match SpeculativeCatalog::validate_package(&boot.contracts.model, &boot.plan, &spec_facts) {
            Ok(PackageEligibility::Eligible(catalog)) => Some(catalog),
            _ => None,
        }
    };
    let spec_boot = spec_catalog_fields(&boot, &spec_facts);
    let speculative = spec_catalog.is_some();
    let prefix = build_prefix_boot(&boot, tokenizer_sha, speculative);
    boot.spec_facts = spec_facts;
    let harness = Harness {
        boot,
        tokenizer,
        front,
        prefix,
        spec: spec_catalog,
        frontend_fields,
        template_fields,
    };

    let mut lines = Vec::new();
    push_line(&mut lines, "meta", None, "run", cfg.describe());
    push_line(
        &mut lines,
        "meta",
        None,
        "requests",
        json!({
            "count": cases.len(),
            "ids_sha256": hash_value(&json!(cases.iter().map(|case| &case.id).collect::<Vec<_>>())),
            "raw_completions": cases.iter().filter(|case| case.raw_completion.is_some()).count(),
        }),
    );
    boot_lines(cfg, &harness.boot, &mut lines);
    push_line(
        &mut lines,
        "boot",
        None,
        "frontend",
        harness.frontend_fields.clone(),
    );
    push_line(
        &mut lines,
        "boot",
        None,
        "template",
        harness.template_fields.clone(),
    );
    push_line(&mut lines, "boot", None, "spec_catalog", spec_boot);
    push_line(
        &mut lines,
        "boot",
        None,
        "parser_corpus",
        equiv_digest_parser::parser_corpus_fields(cfg),
    );

    let prefill_chunk = harness.boot.contracts.default_prefill_chunk(false).max(1);
    let mut built: Vec<(usize, Vec<Value>)> = Vec::new();
    let threads = cfg.threads.max(1).min(cases.len().max(1));
    if threads == 1 {
        for (index, case) in cases.iter().enumerate() {
            built.push((index, case_lines(&harness, case, cfg, prefill_chunk)));
        }
    } else {
        let chunk = cases.len().div_ceil(threads);
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for (chunk_index, slice) in cases.chunks(chunk).enumerate() {
                let first = chunk_index * chunk;
                let harness = &harness;
                handles.push(scope.spawn(move || {
                    slice
                        .iter()
                        .enumerate()
                        .map(|(offset, case)| {
                            (
                                first + offset,
                                case_lines(harness, case, cfg, prefill_chunk),
                            )
                        })
                        .collect::<Vec<_>>()
                }));
            }
            for handle in handles {
                built.extend(handle.join().expect("a request worker panicked"));
            }
        });
        built.sort_by_key(|(index, _)| *index);
    }
    for (_, chunk) in built {
        lines.extend(chunk);
    }
    Ok(lines)
}

// ---------------------------------------------------------------------------
// Tests

fn write_digest(cfg: &Config) -> Result<(usize, String), String> {
    let lines = build(cfg)?;
    let mut text = String::new();
    for line in &lines {
        text.push_str(&serde_json::to_string(&canonical(line)).map_err(|e| e.to_string())?);
        text.push('\n');
    }
    if let Some(out) = &cfg.out {
        if let Some(parent) = out.parent() {
            std::fs::create_dir_all(parent).map_err(|error| error.to_string())?;
        }
        let tmp = out.with_extension("tmp");
        std::fs::write(&tmp, &text).map_err(|error| format!("write {}: {error}", tmp.display()))?;
        std::fs::rename(&tmp, out).map_err(|error| format!("rename {}: {error}", out.display()))?;
    }
    Ok((lines.len(), sha256_hex(text.as_bytes())))
}

#[test]
fn equiv_digest_writes_the_digest() {
    let cfg = Config::from_env().expect("equiv configuration");
    let (lines, digest) = write_digest(&cfg).expect("build the equivalence digest");
    if let Some(path) = &cfg.coverage {
        crate::equiv_digest_coverage::write(path).expect("write the branch ledger");
        eprintln!("equiv: branch ledger {}", path.display());
    }
    eprintln!("equiv: {lines} lines, digest sha256 {digest}");
}

#[test]
fn equiv_digest_is_deterministic_on_the_fixtures() {
    let cfg = Config::from_env().expect("equiv configuration");
    // A second admission on the real package is the hour the ticket exists to
    // remove. The default run builds once; `EMBER_EQUIV_DETERMINISM=1` asks
    // for the deliberate two-build check.
    if !cfg.determinism {
        eprintln!("equiv: determinism build skipped (EMBER_EQUIV_DETERMINISM is not 1)");
        return;
    }
    let first = build(&cfg).expect("first digest");
    let second = build(&cfg).expect("second digest");
    assert_eq!(first.len(), second.len(), "two builds write the same lines");
    assert_eq!(first, second, "every line and field is deterministic");
    let stages: BTreeMap<&str, usize> = first
        .iter()
        .filter_map(|line| line.get("stage").and_then(Value::as_str))
        .fold(BTreeMap::new(), |mut counts, stage| {
            *counts.entry(stage).or_default() += 1;
            counts
        });
    assert!(
        stages.contains_key("package"),
        "boot package line: {stages:?}"
    );
    assert!(
        stages.contains_key("render"),
        "a render line per request: {stages:?}"
    );
    assert!(
        stages.contains_key("plan"),
        "a plan line per request: {stages:?}"
    );
    assert!(
        stages.contains_key("sampling"),
        "a sampling line per request: {stages:?}"
    );
    assert!(
        stages.contains_key("prefix"),
        "a prefix key line per request: {stages:?}"
    );
    assert!(
        stages.contains_key("spec"),
        "a speculative plan line per request: {stages:?}"
    );
    assert!(
        stages.contains_key("template"),
        "the rendered-template asset line: {stages:?}"
    );
    assert!(
        stages.contains_key("spec_catalog"),
        "the speculative catalog line: {stages:?}"
    );
    assert!(
        stages.contains_key("parser_corpus"),
        "the 258-row + 25-skeleton parser line: {stages:?}"
    );
}
