//! The boot's accepted bearer tokens: the SHA-256 digests a `--token-hashes`
//! file lists.
//!
//! A read-only container cannot keep a secret, so the operator mints one
//! bearer token per host and publishes only `sha256(token)` lines to the
//! server. With no file every route is open.
//!
//! [`ApiKeys::check`](Self::check) hashes the presented token once and
//! compares the digest against **every** entry with a fixed-width
//! constant-time compare that never exits early: the loop always visits every
//! entry and selects the match under a mask, so the check's timing carries no
//! bit of which entry matched, how many entries there are near a probe's
//! value, or where the first difference sat. Construction refuses duplicate
//! digests, so at most one entry can match and the masked index is exact.
//!
//! Names are public, hashes are not. The token-hashes file's first column is
//! a host-choosable label (`[A-Za-z0-9_.-]{1,64}`), the per-token `/metrics`
//! series carry only those names, and every parse error names the file and
//! the 1-based line but never echoes a digest.

use anyhow::{ensure, Context, Result};
use sha2::{Digest, Sha256};
use std::path::Path;
use std::sync::Arc;

/// One accepted token: its public name and the SHA-256 digest of its bytes.
struct Entry {
    name: Arc<str>,
    digest: [u8; 32],
}

/// The tokens one boot accepts, built once before any listener.
///
/// Invariant: at least one entry (every constructor refuses an empty set), and
/// no name or digest appears twice.
pub(crate) struct ApiKeys {
    entries: Vec<Entry>,
}

impl ApiKeys {
    /// One digest-only entry for the auth tests that exercise a guarded
    /// route without a file.
    #[cfg(test)]
    pub(crate) fn from_plain(token: &str) -> Self {
        Self {
            entries: vec![Entry {
                name: "default".into(),
                digest: Sha256::digest(token.as_bytes()).into(),
            }],
        }
    }

    /// Parse a `--token-hashes` file: UTF-8 lines of `name sha256hex`
    /// separated by ASCII whitespace, with blank lines and `#` comments
    /// ignored. Refuses a file that is unreadable, non-UTF-8, malformed, uses
    /// a bad name or hex, repeats a name or a digest, or holds no entry at
    /// all; each error names the file and the 1-based line and never echoes a
    /// digest.
    pub(crate) fn from_token_hashes_file(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("cannot read the token-hashes file {}", path.display()))?;
        let mut entries = Vec::new();
        let mut names = std::collections::HashSet::new();
        let mut first_line_of = std::collections::HashMap::new();
        for (index, raw) in text.lines().enumerate() {
            let line = index + 1;
            let row = raw.trim();
            if row.is_empty() || row.starts_with('#') {
                continue;
            }
            let mut fields = row.split_ascii_whitespace();
            let name = fields.next().unwrap_or_default();
            let digest_text = fields.next().unwrap_or_default();
            ensure!(
                !digest_text.is_empty(),
                "{}:{line}: a token-hashes row is `name sha256hex`; this row has no digest",
                path.display()
            );
            ensure!(
                fields.next().is_none(),
                "{}:{line}: a token-hashes row is `name sha256hex`; this row has more fields",
                path.display()
            );
            ensure!(
                !name.is_empty()
                    && name.len() <= 64
                    && name
                        .bytes()
                        .all(|byte| byte.is_ascii_alphanumeric()
                            || matches!(byte, b'_' | b'.' | b'-')),
                "{}:{line}: the token name must be 1-64 of A-Za-z0-9_.-",
                path.display()
            );
            ensure!(
                digest_text.len() == 64 && digest_text.bytes().all(|byte| byte.is_ascii_hexdigit()),
                "{}:{line}: the digest must be exactly 64 hexadecimal characters",
                path.display()
            );
            // `hex::decode` takes both cases; the length check above makes the
            // slice and array conversions exact.
            let digest: [u8; 32] = hex::decode(digest_text)
                .expect("64 ascii hex digits decode to 32 bytes")
                .try_into()
                .expect("32 bytes fit the digest array");
            ensure!(
                names.insert(name.to_string()),
                "{}:{line}: the token name `{name}` appears more than once",
                path.display()
            );
            if let Some(first) = first_line_of.insert(digest, line) {
                ensure!(
                    false,
                    "{}:{line}: this digest already appeared on line {first} (name `{name}`); \
                     one token must not be listed under two names",
                    path.display()
                );
            }
            entries.push(Entry {
                name: name.into(),
                digest,
            });
        }
        ensure!(
            !entries.is_empty(),
            "the token-hashes file {} holds no `name sha256hex` row",
            path.display()
        );
        Ok(Self { entries })
    }

    /// Hash `presented` once and return the name of the token it equals.
    ///
    /// The scan is constant-time in shape: every entry is compared with the
    /// same fixed-width fold (no length branch, no early exit) and the match
    /// index is accumulated under a mask, so which entry matched — or that
    /// none did — cannot be read from the timing.
    pub(crate) fn check(&self, presented: &str) -> Option<Arc<str>> {
        let digest: [u8; 32] = Sha256::digest(presented.as_bytes()).into();
        // `usize::MAX` marks "no entry matched"; construction refuses
        // duplicate digests, so a match overwrites nothing but the marker.
        let mut matched = usize::MAX;
        for (index, entry) in self.entries.iter().enumerate() {
            let differs = entry
                .digest
                .iter()
                .zip(&digest)
                .fold(0u8, |difference, (a, b)| difference | (a ^ b));
            // All-ones when the digests are equal, zero otherwise; the masked
            // select keeps the loop free of a data-dependent branch.
            let mask = usize::from(differs == 0).wrapping_neg();
            matched = (matched & !mask) | (index & mask);
        }
        if matched == usize::MAX {
            None
        } else {
            Some(Arc::clone(&self.entries[matched].name))
        }
    }
}

/// Debug shows the accepted names and the entry count, never a digest: the
/// hashes are the only form of the credentials this process holds, and even
/// they stay out of logs and test-failure output.
impl std::fmt::Debug for ApiKeys {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ApiKeys")
            .field(
                "names",
                &self
                    .entries
                    .iter()
                    .map(|e| e.name.as_ref())
                    .collect::<Vec<_>>(),
            )
            .finish()
    }
}

/// Build the boot's keys from the `--token-hashes` file, once, before any
/// listener: a bad file refuses boot (a configuration refusal, exit 2), not
/// the first request. No file leaves the routes open (`None`).
pub(crate) fn build(token_hashes: Option<&Path>) -> Result<Option<Arc<ApiKeys>>> {
    Ok(token_hashes
        .map(ApiKeys::from_token_hashes_file)
        .transpose()
        .map_err(crate::serve::config_refusal)?
        .map(Arc::new))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A `--token-hashes` file that cannot be read or parsed is a boot-time
    /// configuration refusal (exit 2), not a runtime failure a supervisor
    /// would retry.
    #[test]
    fn a_bad_token_file_is_a_config_refusal() {
        let missing = Path::new("/no/such/ember/token-hashes-file");
        let error = match build(Some(missing)) {
            Ok(_) => panic!("an unreadable token-hashes file refuses the boot"),
            Err(error) => error,
        };
        assert!(
            error
                .downcast_ref::<crate::serve::ConfigRefusal>()
                .is_some(),
            "{error:#}"
        );
    }

    /// A unique temp path per test, removed if a previous run left it.
    fn temp_path(name: &str) -> std::path::PathBuf {
        let path =
            std::env::temp_dir().join(format!("ember-api-keys-{name}-{}", std::process::id()));
        let _ = std::fs::remove_file(&path);
        path
    }

    fn digest_hex(token: &str) -> String {
        hex::encode(Sha256::digest(token.as_bytes()))
    }

    #[test]
    fn a_hashes_file_parses_comments_blanks_and_both_hex_cases() {
        let path = temp_path("parse-ok");
        std::fs::write(
            &path,
            format!(
                "# one row per host\n\
                 \n\
                 host-a {}\n\
                   host-b  {}  \r\n\
                 # trailing comment\n",
                digest_hex("token-a"),
                digest_hex("token-b").to_uppercase(),
            ),
        )
        .expect("write");
        let keys = ApiKeys::from_token_hashes_file(&path).expect("file parses");
        assert_eq!(keys.check("token-a").as_deref(), Some("host-a"));
        assert_eq!(keys.check("token-b").as_deref(), Some("host-b"));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn check_finds_the_one_name_among_many() {
        let path = temp_path("many");
        std::fs::write(
            &path,
            format!(
                "a {}\nb {}\nc {}\nd {}\n",
                digest_hex("tok-a"),
                digest_hex("tok-b"),
                digest_hex("tok-c"),
                digest_hex("tok-d"),
            ),
        )
        .expect("write");
        let keys = ApiKeys::from_token_hashes_file(&path).expect("file parses");
        for (token, name) in [
            ("tok-a", "a"),
            ("tok-b", "b"),
            ("tok-c", "c"),
            ("tok-d", "d"),
        ] {
            assert_eq!(keys.check(token).as_deref(), Some(name), "{token}");
        }
        assert_eq!(keys.check("tok-e"), None);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn an_unreadable_hashes_file_is_refused() {
        let path = temp_path("missing");
        let error = ApiKeys::from_token_hashes_file(&path)
            .expect_err("the file does not exist")
            .to_string();
        assert!(error.contains(&path.display().to_string()), "{error}");
    }

    #[test]
    fn malformed_rows_are_refused_with_file_and_line() {
        let cases: [(&str, &str, &str); 6] = [
            ("one-field", "host-a\n", "no digest"),
            ("three-fields", "host-a 00 extra\n", "more fields"),
            (
                "bad-name",
                "host/a 0000000000000000000000000000000000000000000000000000000000000000\n",
                "1-64 of A-Za-z0-9_.-",
            ),
            (
                "long-name",
                &format!("{} {}\n", "a".repeat(65), digest_hex("t")),
                "1-64 of A-Za-z0-9_.-",
            ),
            ("short-hex", "host-a 00\n", "64 hexadecimal"),
            ("bad-hex", "host-a zz*\n", "64 hexadecimal"),
        ];
        for (name, text, expected) in cases {
            let path = temp_path(name);
            std::fs::write(&path, text).expect("write");
            let error = ApiKeys::from_token_hashes_file(&path)
                .expect_err(name)
                .to_string();
            assert!(error.contains(":1:"), "{name}: {error}");
            assert!(
                error.contains(&path.display().to_string()),
                "{name}: {error}"
            );
            assert!(error.contains(expected), "{name}: {error}");
            let _ = std::fs::remove_file(&path);
        }
    }

    #[test]
    fn a_bad_row_reports_its_own_line_number() {
        let path = temp_path("line-three");
        std::fs::write(
            &path,
            format!("# header\n\nhost-a {}\nhost-b nothex\n", digest_hex("t")),
        )
        .expect("write");
        let error = ApiKeys::from_token_hashes_file(&path)
            .expect_err("row four is malformed")
            .to_string();
        assert!(error.contains(":4:"), "{error}");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn duplicate_names_and_digests_are_refused_without_echoing_the_digest() {
        let digest = digest_hex("tok");
        let path = temp_path("dup-name");
        std::fs::write(&path, format!("host-a {digest}\nhost-a {digest}\n")).expect("write");
        let error = ApiKeys::from_token_hashes_file(&path)
            .expect_err("the name repeats")
            .to_string();
        assert!(error.contains(":2:"), "{error}");
        assert!(error.contains("host-a"), "{error}");
        assert!(
            !error.contains(&digest),
            "the digest stays private: {error}"
        );
        let _ = std::fs::remove_file(&path);

        let path = temp_path("dup-digest");
        std::fs::write(&path, format!("host-a {}\nhost-b {}\n", digest, digest)).expect("write");
        let error = ApiKeys::from_token_hashes_file(&path)
            .expect_err("the digest repeats")
            .to_string();
        assert!(error.contains(":2:"), "{error}");
        assert!(
            !error.contains(&digest),
            "the digest stays private: {error}"
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_hashes_file_with_no_rows_is_refused() {
        let path = temp_path("empty");
        std::fs::write(&path, "# only a comment\n\n").expect("write");
        let error = ApiKeys::from_token_hashes_file(&path)
            .expect_err("no rows")
            .to_string();
        assert!(error.contains("no `name sha256hex` row"), "{error}");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn no_token_hashes_file_leaves_the_routes_open() {
        assert!(build(None).expect("open boot").is_none());
    }
}
