//! The serving runbook's operator names are executable contracts.
//!
//! `docs/runbooks/serving.md` tells an operator which flags to type and which
//! metrics to read. A renamed clap flag or a metric that only exists in prose
//! is a runbook that fails at 03:00, so this test checks the document against
//! the binary and the metric renderers:
//!
//! * every `--flag` in the runbook appears in `ember --help`,
//!   `ember serve --help` or `ember plan --help` (the three command surfaces the
//!   runbook uses), except the cargo build flags in its build example;
//! * every `ember_*` name in the runbook appears in the serving metric
//!   renderers, and a family such as `ember_engram_*` has at least one member.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Flags the runbook's `cargo build` example names. Cargo, not Ember, owns
/// them; the help check skips them by name so a typo in Ember's own flags is
/// still caught.
const CARGO_FLAGS: &[&str] = &["--features", "--locked", "--release"];

/// Flags a current document names that belong to another program (cargo, git,
/// docker, a tools/ harness). `tools/check-docs.sh` reads the same list; the
/// test keeps its own copy so a runbook that adds a tool flag to both stays
/// honest, and an Ember flag can never be excused by editing this list alone.
fn nonember_flags(root: &Path) -> BTreeSet<String> {
    std::fs::read_to_string(root.join("tools/docs-nonember-flags.txt"))
        .unwrap_or_default()
        .lines()
        .map(str::trim)
        .filter(|line| line.starts_with("--"))
        .map(ToString::to_string)
        .collect()
}

/// The files that render `/metrics`. Keeping the metric check to these files
/// makes a name in the runbook point at a series a scrape really emits, not at
/// a comment or a test.
const METRIC_RENDERERS: &[&str] = &[
    "crates/ember-cli/src/serve/metrics.rs",
    "crates/ember-cli/src/serve/journal.rs",
    "crates/ember-cli/src/engram_resident.rs",
];

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Every run of `prefix` followed by the words `[a-z0-9]`, `-` or `_` that
/// start at the prefix. The caller passes the alphabet its surface uses;
/// values (`=`, spaces, commas) always stop the token.
fn names_with_prefix(text: &str, prefix: &str, alphabet: impl Fn(u8) -> bool) -> BTreeSet<String> {
    let bytes = text.as_bytes();
    let mut names = BTreeSet::new();
    let mut at = 0;
    while at + prefix.len() <= bytes.len() {
        if bytes[at..at + prefix.len()] == prefix.as_bytes()[..] {
            let mut end = at + prefix.len();
            while end < bytes.len() && alphabet(bytes[end]) {
                end += 1;
            }
            let name = &text[at..end];
            // A flag's trailing `-` is the tokenizer's stop, not part of a
            // name. A metric family keeps its trailing `_` (`ember_x_*`), so
            // the callee can recognise it by that suffix.
            let name = if prefix == "--" {
                name.trim_end_matches('-')
            } else {
                name
            };
            if name.len() > prefix.len() {
                names.insert(name.to_string());
            }
            at = end.max(at + 1);
        } else {
            at += 1;
        }
    }
    names
}

fn help(args: &[&str]) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_ember"))
        .args(args)
        .output()
        .unwrap_or_else(|error| panic!("spawn ember {args:?}: {error}"));
    assert!(
        output.status.success(),
        "ember {args:?} --help failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

#[test]
fn the_runbook_names_only_real_serve_flags_and_metrics() {
    let root = root();
    let runbook = std::fs::read_to_string(root.join("docs/runbooks/serving.md"))
        .expect("the serving runbook exists");

    let documented_flags = names_with_prefix(&runbook, "--", |byte| {
        byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-'
    });
    assert!(
        documented_flags.len() >= 10,
        "the runbook should name the serve flags; found {documented_flags:?}"
    );

    let help_text = format!(
        "{}\n{}\n{}",
        help(&["--help"]),
        help(&["serve", "--help"]),
        help(&["plan", "--help"])
    );
    let real_flags = names_with_prefix(&help_text, "--", |byte| {
        byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-'
    });
    let other_programs = nonember_flags(&root);
    for flag in &documented_flags {
        if CARGO_FLAGS.contains(&flag.as_str()) || other_programs.contains(flag) {
            continue;
        }
        assert!(
            real_flags.contains(flag),
            "the serving runbook names {flag}, but no ember help surface has it"
        );
    }

    let renderers = METRIC_RENDERERS
        .iter()
        .map(|relative| {
            std::fs::read_to_string(root.join(relative))
                .unwrap_or_else(|error| panic!("read {relative}: {error}"))
        })
        .collect::<Vec<_>>()
        .join("\n");
    let documented_metrics = names_with_prefix(&runbook, "ember_", |byte| {
        byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_'
    });
    assert!(
        documented_metrics.len() >= 10,
        "the runbook should name the serving metrics; found {documented_metrics:?}"
    );
    for metric in &documented_metrics {
        match metric.strip_suffix('_') {
            // A family in the runbook (`ember_engram_*`) is a prefix; the
            // renderer must have at least one concrete member.
            Some(prefix) => assert!(
                renderers.contains(prefix),
                "the runbook names the {prefix}* family, but the metric renderers have no member"
            ),
            None => assert!(
                renderers.contains(metric),
                "the runbook names {metric}, but no serving metric renderer emits it"
            ),
        }
    }
}
