//! Stamp the commit this binary was built from into the digest.
//!
//! `GET /v1/ember/digest` reports the build commit beside the boot flags. A
//! deployed binary must not need a checkout to answer it, so the build script
//! resolves the commit once and bakes it in; `EMBER_SOURCE_COMMIT` overrides
//! the checkout, matching the `ember build` receipt's precedence.

use std::process::Command;

fn main() {
    println!("cargo:rerun-if-env-changed=EMBER_SOURCE_COMMIT");
    println!("cargo:rerun-if-changed=../../.git/HEAD");
    println!("cargo:rerun-if-changed=../../.git/refs/heads");
    println!("cargo:rerun-if-changed=../../.git/refs/tags");

    let commit = std::env::var("EMBER_SOURCE_COMMIT")
        .ok()
        .and_then(|value| normalize(&value))
        .or_else(git_head);
    if let Some(commit) = commit {
        println!("cargo:rustc-env=EMBER_BUILD_COMMIT={commit}");
    }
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
