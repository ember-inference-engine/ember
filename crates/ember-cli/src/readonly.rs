//! One shared payload-2 admission path for the read-only verbs.
//!
//! A matching receipt admits the package through the same code path `serve`
//! uses; without one the complete streaming pass runs now, because these
//! commands have no lifetime to defer it into. The only thing a verb sees is
//! the one-line status on STDERR: stdout is byte-for-byte identical to
//! `--paranoid` either way.

use std::path::Path;

use anyhow::Result;
use ember_core::payload2::{AdmissionOptions, ReceiptStatus};

/// The receipt policy shared by every read-only verb.
#[derive(clap::Args, Clone, Debug)]
pub(crate) struct Args {
    /// Persistent payload-2 verification receipts, keyed by package id and
    /// span content id. Defaults to $EMBER_RECEIPT_CACHE, else
    /// $XDG_CACHE_HOME/ember/payload2-receipts.json, else
    /// $HOME/.cache/ember/payload2-receipts.json. A matching receipt skips the
    /// stored-byte proof; without one a v2.1 package uses its signed slice
    /// table and every other package runs the full streaming pass now.
    #[arg(long, value_name = "PATH")]
    pub receipt_cache: Option<std::path::PathBuf>,
    /// Ignore any receipt or v2.1 slice table and run the complete streaming
    /// payload-2 pass. `--full` is the same switch.
    #[arg(long, visible_alias = "full")]
    pub paranoid: bool,
}

/// Admit a package before a read-only verb reads signed bytes.
///
/// Formats 4 and 6 have no payload-2 admission and return immediately. A
/// `--paranoid` call runs today's full streaming pass and prints nothing.
pub(crate) fn admit_readonly(
    pkg: &ember_core::Package,
    publisher_key: &[u8; 32],
    package: &Path,
    publisher: &Path,
    receipt_cache: Option<&Path>,
    paranoid: bool,
) -> Result<()> {
    if pkg.payload2_shared().is_none() {
        return Ok(());
    }
    if paranoid {
        pkg.admit_payload2(publisher_key, AdmissionOptions::paranoid())?;
        return Ok(());
    }
    // The cache is resolved only on the receipt path; a paranoid run never
    // consults it, so it never touches the environment for one.
    let cache = receipt_cache
        .map(Path::to_path_buf)
        .or_else(ember_core::payload2::default_receipt_path);
    let outcome = pkg.admit_payload2(publisher_key, AdmissionOptions::readonly(cache.clone()));
    let report = match outcome {
        Ok(report) => report,
        Err(error) => {
            // An invalid receipt is dropped before the pass that replaces it
            // runs. If that pass then fails, the operator still needs to see
            // that the receipt was ignored, never trusted.
            if let Some(ReceiptStatus::Invalid(reason)) = pkg
                .payload2_shared()
                .map(|payload2| payload2.receipt_status())
            {
                print_invalid(cache.as_deref(), &reason);
                print_seal_hint(package, publisher, cache.as_deref());
            }
            return Err(error.into());
        }
    };
    print_receipt(&report.receipts, cache.as_deref(), pkg, package, publisher);
    Ok(())
}

/// One status line for a completed read-only admission.
fn print_receipt(
    status: &ReceiptStatus,
    cache: Option<&Path>,
    pkg: &ember_core::Package,
    package: &Path,
    publisher: &Path,
) {
    let cache_label = cache.map_or_else(
        || "(no receipt cache path)".to_string(),
        |path| path.display().to_string(),
    );
    if let Some(payload2) = pkg.payload2_shared() {
        if payload2.verification_status() == ember_core::payload2::VerificationStatus::Declared {
            if let ReceiptStatus::Invalid(reason) = status {
                eprintln!(
                    "warning          receipt at {cache_label} did not match ({reason}); \
                     using the v2.1 signed slice table"
                );
            }
            let content = payload2
                .content_verification()
                .declared
                .as_ref()
                .map_or_else(|| "none".to_string(), ember_core::ContentIdentity::hex);
            eprintln!(
                "payload table   used  package {}  content {content}  v2.1 signed slice table",
                hex::encode(payload2.package_id)
            );
            return;
        }
    }
    match status {
        ReceiptStatus::Warm | ReceiptStatus::Sealed => {
            let payload2 = pkg.payload2_shared().expect("payload-2 checked above");
            let content = payload2
                .content_verification()
                .declared
                .as_ref()
                .map_or_else(|| "none".to_string(), ember_core::ContentIdentity::hex);
            let kind = if *status == ReceiptStatus::Sealed {
                "sealed"
            } else {
                "warm"
            };
            eprintln!(
                "payload receipt  used  {cache_label}  package {}  content {content}  {kind}",
                hex::encode(payload2.package_id)
            );
        }
        ReceiptStatus::Written { invalidated } => {
            if let Some(reason) = invalidated {
                print_invalid(cache, reason);
            }
            let payload2 = pkg.payload2_shared().expect("payload-2 checked above");
            let content = payload2
                .content_verification()
                .declared
                .as_ref()
                .map_or_else(|| "none".to_string(), ember_core::ContentIdentity::hex);
            eprintln!(
                "payload receipt  wrote  {cache_label}  package {}  content {content}  warm",
                hex::encode(payload2.package_id)
            );
        }
        ReceiptStatus::Invalid(reason) => {
            print_invalid(cache, reason);
            print_seal_hint(package, publisher, cache);
        }
        ReceiptStatus::Cold | ReceiptStatus::Disabled => {
            print_seal_hint(package, publisher, cache);
        }
    }
}

/// The warning for a receipt that did not match this package; the caller then
/// runs (or has run) the full byte pass.
fn print_invalid(cache: Option<&Path>, reason: &str) {
    let cache_label = cache.map_or_else(
        || "(no receipt cache path)".to_string(),
        |path| path.display().to_string(),
    );
    eprintln!(
        "warning          receipt at {cache_label} did not match ({reason}); \
         running the full byte pass"
    );
}

/// The one hint line naming the exact command that would seal a receipt.
fn print_seal_hint(package: &Path, publisher: &Path, cache: Option<&Path>) {
    match cache {
        Some(cache) => eprintln!(
            "payload receipt  none  run: ember seal {} --publisher {} --receipt-cache {}",
            package.display(),
            publisher.display(),
            cache.display()
        ),
        None => eprintln!(
            "payload receipt  none  (no receipt cache path)  run: ember seal {} --publisher {}",
            package.display(),
            publisher.display()
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::admit_readonly;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Wrap the real format-4 manifest in the safetensors container shape
    /// `Package::open` reads (`flare.metadata`, no `flare.manifest`). The
    /// committed fixture named `abi4-contract2.safetensors` is a payload-2
    /// carrier whose *execution ABI* is 4, so it cannot exercise this guard.
    fn format_four_package() -> (PathBuf, PathBuf) {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("ember-readonly-format4-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let manifest = std::fs::read(
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/gb202-manifest.bin"),
        )
        .unwrap();
        let header = serde_json::json!({
            "__metadata__": {"format": "flare"},
            "flare.payload": {
                "dtype": "U8",
                "shape": [0],
                "data_offsets": [0, 0],
            },
            "flare.metadata": {
                "dtype": "U8",
                "shape": [manifest.len()],
                "data_offsets": [0, manifest.len()],
            },
        });
        let header = serde_json::to_vec(&header).unwrap();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&header);
        bytes.extend_from_slice(&manifest);
        let path = dir.join("model.safetensors");
        std::fs::write(&path, bytes).unwrap();
        (path, dir)
    }

    #[test]
    fn readonly_admission_is_a_no_op_for_format_four() {
        let (package, dir) = format_four_package();
        let pkg = ember_core::Package::open(&package).unwrap();
        assert!(pkg.payload2_shared().is_none());
        // Formats 4/6 never read the key, the publisher profile or the cache.
        admit_readonly(&pkg, &[0u8; 32], &package, Path::new("unused"), None, false).unwrap();
        let _ = std::fs::remove_dir_all(dir);
    }
}
