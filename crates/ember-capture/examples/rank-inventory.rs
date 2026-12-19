//! Print one package's serving inventory: every rank, every graph, its signed
//! bytes, the catalogue rows it launches and the content of every kernel it
//! launches. CPU-only, one admission, one JSON document.
//!
//! ```sh
//! cargo run --release --example rank-inventory -- <package> \
//!     --publisher <profile> [--namespace <ns>]
//! ```

use anyhow::Result;
use clap::Parser;
use std::path::PathBuf;

/// One package's per-rank graph and kernel inventory (CPU, no device).
#[derive(Parser)]
struct Args {
    /// Package container (a directory is its `model.safetensors`).
    package: PathBuf,
    /// Publisher profile. Required: graph bytes are read through the
    /// authenticated carrier.
    #[arg(long)]
    publisher: PathBuf,
    /// Namespace to read under. Defaults to the profile's own.
    #[arg(long)]
    namespace: Option<String>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let document = ember_capture::package::rank_inventory(
        &args.package,
        Some(&args.publisher),
        args.namespace.as_deref(),
    )?;
    println!("{}", serde_json::to_string_pretty(&document)?);
    Ok(())
}
