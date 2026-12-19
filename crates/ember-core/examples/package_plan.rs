//! Diagnostic: print a payload-2 package's rank-local allocations, scheduler
//! buffers, graph table and kernel catalog, with no GPU and no admission.
//!
//! Usage: `cargo run --release -p ember-core --example package_plan -- <package> [rank]`
//!
//! Output is tab-separated so a graph-argument diff can resolve each 8-byte
//! pointer to a named allocation plus byte offset:
//!
//! ```text
//! DEVICE <name> <va> <size> <declared>
//! BUFFER <name> <dtype> <capacity> <device> <offset>
//! GRAPH  <name> <non-edge records> <edge records>
//! CATALOG <index> <module> <function> <kinds>
//! ```
//!
//! `VA` and `offset` are printed in decimal; a consumer may format them as hex.

use std::process::ExitCode;

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let Some(path) = args.next() else {
        eprintln!("usage: package_plan <package> [rank]");
        return ExitCode::from(2);
    };
    let rank: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(0);
    let pkg = match ember_core::payload::Package::open(&path) {
        Ok(pkg) => pkg,
        Err(e) => {
            eprintln!("open: {e}");
            return ExitCode::FAILURE;
        }
    };
    let raw = pkg.manifest_raw.clone();
    let meta = match pkg.metadata_of(&raw) {
        Ok(meta) => meta,
        Err(e) => {
            eprintln!("metadata: {e}");
            return ExitCode::FAILURE;
        }
    };
    let dir = match meta.directory_for_rank(rank) {
        Ok(dir) => dir,
        Err(e) => {
            eprintln!("directory rank {rank}: {e}");
            return ExitCode::FAILURE;
        }
    };
    let plan = match ember_core::LoadPlan::build(&dir) {
        Ok(plan) => plan,
        Err(e) => {
            eprintln!("plan rank {rank}: {e}");
            return ExitCode::FAILURE;
        }
    };
    for device in &dir.devices {
        println!(
            "DEVICE\t{}\t{}\t{}\t{}",
            device.name, device.va, device.size, device.size2
        );
    }
    for buffer in &plan.buffers {
        println!(
            "BUFFER\t{}\t{}\t{}\t{}\t{}",
            buffer.name,
            buffer.dtype,
            buffer.capacity,
            buffer.device.as_deref().unwrap_or("-"),
            buffer
                .offset
                .map(|o| o.to_string())
                .unwrap_or_else(|| "-".into())
        );
    }
    for graph in &dir.graphs {
        println!(
            "GRAPH\t{}\t{}\t{}",
            graph.name, graph.non_edge_records, graph.edge_records
        );
    }
    for (index, row) in dir.catalog.iter().enumerate() {
        println!(
            "CATALOG\t{index}\t{}\t{}\t{:?}",
            row.module, row.function, row.kinds
        );
    }
    ExitCode::SUCCESS
}
