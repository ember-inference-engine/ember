//! Boot-only checks for local, unsigned experiment code. Never consulted by a stock boot.
use crate::overlay::Overlay;
use anyhow::{ensure, Context, Result};
use ember_core::Package;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io;
use std::path::Path;

pub(crate) fn load(dir: &Path, package: &Path) -> Result<Overlay> {
    let mut primary =
        File::open(Package::primary_path(package)).context("open overlay base primary")?;
    ensure!(
        primary.metadata()?.is_file(),
        "expected regular package primary"
    );
    let overlay = Overlay::load(dir)?;
    let mut hash = Sha256::new();
    io::copy(&mut primary, &mut hash).context("hash overlay base primary")?;
    ensure!(
        hex::encode(hash.finalize()) == overlay.base_primary_sha256(),
        "--overlay base_primary_sha256 does not match the boot package"
    );
    Ok(overlay)
}

/// Print the one loud line a successful experimental boot must show.
pub(crate) fn log_boot_line(overlay: &Overlay) {
    serve_out!(
        "Overlay ON: {} nodes replaced on package {} — experimental",
        overlay.nodes_replaced(),
        overlay.base_primary_sha256()
    );
}
