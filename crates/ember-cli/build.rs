//! Stamp the commit this binary was built from into the digest.
//!
//! `GET /v1/ember/digest` reports the build commit beside the boot flags. A
//! deployed binary must not need a checkout to answer it, so the build script
//! resolves the commit once and bakes it in; `EMBER_SOURCE_COMMIT` overrides
//! the checkout, matching the `ember build` receipt's precedence.

use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-env-changed=EMBER_SOURCE_COMMIT");
    println!("cargo:rerun-if-changed=build.rs");

    // Resolve git metadata paths via `git rev-parse --git-path` so linked git
    // worktrees (where `../../.git` is a gitfile rather than a directory) watch
    // their actual existing `HEAD` / ref files instead of nonexistent
    // `../../.git/HEAD` paths that would force Cargo to re-run `build.rs` and
    // recompile `ember-cli` on every invocation.
    let repo_root = Path::new("../..");
    let dot_git = repo_root.join(".git");
    // Only watch `../../.git` when it is a linked-worktree gitfile (a regular
    // file pointing at `.git/worktrees/<name>`). Watching a normal `.git`
    // directory would broaden Cargo's rerun inputs to all git metadata.
    if dot_git.is_file() {
        println!("cargo:rerun-if-changed={}", dot_git.display());
    }
    emit_git_path(repo_root, "HEAD");
    if let Some(symref) = git_symbolic_head(repo_root) {
        emit_git_path(repo_root, &symref);
    }
    emit_git_path(repo_root, "refs/heads");
    emit_git_path(repo_root, "refs/tags");
    emit_git_path(repo_root, "packed-refs");

    let commit = std::env::var("EMBER_SOURCE_COMMIT")
        .ok()
        .and_then(|value| normalize(&value))
        .or_else(git_head);
    if let Some(commit) = commit {
        println!("cargo:rustc-env=EMBER_BUILD_COMMIT={commit}");
    }
}

fn emit_git_path(repo_root: &Path, git_rel: &str) {
    if let Some(path) = resolve_git_path(repo_root, git_rel) {
        if path.exists() {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
}

fn resolve_git_path(repo_root: &Path, git_rel: &str) -> Option<PathBuf> {
    let output = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["rev-parse", "--git-path", git_rel])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let raw = std::str::from_utf8(&output.stdout).ok()?.trim();
    if raw.is_empty() {
        return None;
    }
    Some(repo_root.join(raw))
}

fn git_symbolic_head(repo_root: &Path) -> Option<String> {
    let output = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["symbolic-ref", "-q", "HEAD"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let sym = std::str::from_utf8(&output.stdout).ok()?.trim();
    (!sym.is_empty()).then(|| sym.to_string())
}

fn git_head() -> Option<String> {
    let output = Command::new("git")
        .args(["-C", "../..", "rev-parse", "--verify", "HEAD"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    normalize(std::str::from_utf8(&output.stdout).ok()?)
}

fn normalize(value: &str) -> Option<String> {
    let value = value.trim().to_ascii_lowercase();
    (value.len() == 40 && value.bytes().all(|byte| byte.is_ascii_hexdigit())).then_some(value)
}
