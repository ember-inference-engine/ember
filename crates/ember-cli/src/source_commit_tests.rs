use super::*;
use std::sync::atomic::{AtomicU32, Ordering};

const HEX_UPPER: &str = "A1B2C3D4E5F60718293A4B5C6D7E8F9012345678";
const HEX_LOWER: &str = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678";
const HEX_ALT: &str = "b1b2c3d4e5f60718293a4b5c6d7e8f9012345678";

/// A fresh directory under the system temp dir, removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let unique = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir()
            .join(format!("ember-cli-{tag}-{}-{unique}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn normalize_source_commit_trims_and_lowercases() {
    let padded = format!("  {HEX_UPPER}\n");
    assert_eq!(normalize_source_commit(&padded).unwrap(), HEX_LOWER);
}

#[test]
fn normalize_source_commit_rejects_bad_length_and_non_hex() {
    assert!(normalize_source_commit(&HEX_UPPER[..39]).is_err());
    assert!(normalize_source_commit(&format!("{HEX_UPPER}a")).is_err());
    assert!(normalize_source_commit(&"g".repeat(SOURCE_COMMIT_HEX_LEN)).is_err());
}

#[test]
fn flag_wins_over_env_and_git() {
    let (commit, source) = resolve_source_commit_with(Some(HEX_UPPER), Some(HEX_ALT), || {
        panic!("git must not run")
    })
    .unwrap();
    assert_eq!(commit.as_deref(), Some(HEX_LOWER));
    assert_eq!(source, SourceCommitSource::Flag);
}

#[test]
fn env_wins_over_git() {
    let (commit, source) =
        resolve_source_commit_with(None, Some(HEX_UPPER), || panic!("git must not run"))
            .unwrap();
    assert_eq!(commit.as_deref(), Some(HEX_LOWER));
    assert_eq!(source, SourceCommitSource::Env);
}

#[test]
fn git_is_used_without_flag_or_env() {
    let (commit, source) =
        resolve_source_commit_with(None, None, || Some(HEX_ALT.to_string())).unwrap();
    assert_eq!(commit.as_deref(), Some(HEX_ALT));
    assert_eq!(source, SourceCommitSource::Git);
}

#[test]
fn unavailable_when_nothing_resolves() {
    let (commit, source) = resolve_source_commit_with(None, None, || None).unwrap();
    assert_eq!(commit, None);
    assert_eq!(source, SourceCommitSource::Unavailable);
}

#[test]
fn empty_env_falls_through_to_git() {
    let (commit, source) =
        resolve_source_commit_with(None, Some("  "), || Some(HEX_ALT.to_string())).unwrap();
    assert_eq!(commit.as_deref(), Some(HEX_ALT));
    assert_eq!(source, SourceCommitSource::Git);
}

#[test]
fn git_head_in_reads_head_of_a_temp_repo() {
    let dir = TempDir::new("head");
    let git = |args: &[&str]| {
        let output = std::process::Command::new("git")
            .arg("-C")
            .arg(&dir.0)
            .args(args)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "git {args:?} failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        output
    };
    git(&["init", "-q"]);
    git(&[
        "-c",
        "user.name=ember",
        "-c",
        "user.email=ember@example.invalid",
        "commit",
        "--allow-empty",
        "-qm",
        "t",
    ]);
    let expected = String::from_utf8(git(&["rev-parse", "HEAD"]).stdout)
        .unwrap()
        .trim()
        .to_ascii_lowercase();
    assert_eq!(git_head_in(&dir.0), Some(expected));
}

#[test]
fn git_head_in_is_none_outside_a_repository() {
    let dir = TempDir::new("norepo");
    let sub = dir.0.join("nested");
    std::fs::create_dir_all(&sub).unwrap();
    assert_eq!(git_head_in(&sub), None);
}
