//! The synthetic image's live-owner marker and the stale-directory sweep.

use super::super::image::{lock_payload_file, sweep_stale_temp_payloads_in};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

/// A private directory standing in for `$TMPDIR`, removed when the test ends.
struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "ember-payload2-sweep-{tag}-{}-{n}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create the private TMPDIR");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn a_claimed_same_pid_dir_is_kept_and_an_unclaimed_one_is_removed() {
    let scratch = Scratch::new("claim");
    let dir = scratch
        .path()
        .join(format!("ember-payload2-{}-0", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create the image dir");
    let file = File::create(dir.join("payload.bin")).expect("create the image");
    let claim = lock_payload_file(&file).expect("the new image takes its lock");

    sweep_stale_temp_payloads_in(scratch.path());
    assert!(dir.exists(), "a live claim was swept");

    // The claim and the writer are two descriptors of one open file
    // description, so `flock` stays held until both close.
    drop(claim);
    drop(file);
    sweep_stale_temp_payloads_in(scratch.path());
    assert!(
        !dir.exists(),
        "an unclaimed directory with our own pid survived the sweep"
    );
}
