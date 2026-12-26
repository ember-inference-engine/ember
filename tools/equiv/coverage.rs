//! The digester's branch ledger.
//!
//! `digest.rs` calls `hit("...")` at every decision outcome it takes. A branch
//! id is a stable, content-free name (`request.vision.refused_at_geometry`),
//! never a source line: the ledger answers "did this fixture take that
//! decision?", not "how many files did it touch?".
//!
//! `tools/equiv/not-in-gate.tsv` names the input-shape branches (a bare
//! manifest, an unauthenticated payload, a refused package asset) the gate
//! fixture cannot reach; `coverage.py --exempt` subtracts them and requires
//! every remaining marker.
//!
//! Attribution is per case: `case_lines` wraps one request in
//! `with_case(<id>, ..)`, and the parser corpus wraps one row. Boot decisions
//! land under `boot`. The ledger is a process-global set guarded by a mutex, so
//! request workers can run in parallel; the report is deterministic because
//! every set is ordered.
//!
//! This file is copied beside `digest.rs` by `tools/equiv/run.sh` and is only
//! compiled into the injected `#[cfg(test)]` module: it never reaches the
//! shipped binary.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::{LazyLock, Mutex};

use serde_json::{json, Value};

thread_local! {
    static CASE: RefCell<Option<String>> = const { RefCell::new(None) };
}

fn ledger() -> &'static Mutex<BTreeMap<String, BTreeSet<String>>> {
    static LEDGER: LazyLock<Mutex<BTreeMap<String, BTreeSet<String>>>> =
        LazyLock::new(|| Mutex::new(BTreeMap::new()));
    &LEDGER
}

/// Run `f` with every branch attributed to `id`.
pub(crate) fn with_case<R>(id: &str, f: impl FnOnce() -> R) -> R {
    let _scope = enter(id);
    f()
}

/// Attribute every branch until the guard drops to `id`.
pub(crate) fn enter(id: &str) -> CaseScope {
    CaseScope(CASE.with(|case| case.replace(Some(id.to_owned()))))
}

pub(crate) struct CaseScope(Option<String>);

impl Drop for CaseScope {
    fn drop(&mut self) {
        let previous = self.0.take();
        CASE.with(|case| *case.borrow_mut() = previous);
    }
}

pub(crate) fn hit(branch: &str) {
    let case = CASE
        .with(|case| case.borrow().clone())
        .unwrap_or_else(|| "boot".to_owned());
    ledger()
        .lock()
        .expect("the coverage ledger is not poisoned")
        .entry(case)
        .or_default()
        .insert(branch.to_owned());
}

pub(crate) fn report() -> Value {
    let ledger = ledger()
        .lock()
        .expect("the coverage ledger is not poisoned");
    let mut branches = BTreeSet::new();
    let mut cases = BTreeMap::new();
    for (case, hits) in ledger.iter() {
        branches.extend(hits.iter().cloned());
        cases.insert(case.clone(), hits.iter().cloned().collect::<Vec<_>>());
    }
    json!({
        "format": "ember-equiv-coverage/1",
        "branches": branches,
        "cases": cases,
    })
}

pub(crate) fn write(path: &Path) -> Result<(), String> {
    let text = serde_json::to_string_pretty(&report()).map_err(|error| error.to_string())?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, text + "\n")
        .map_err(|error| format!("write {}: {error}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|error| format!("rename {}: {error}", path.display()))?;
    Ok(())
}
