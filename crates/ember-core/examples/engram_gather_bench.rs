//! CPU-only microbenchmark of the Engram row gather over a sparse mapped
//! plane at the live DSV41 table geometry.
//!
//! One prefill window is `tokens × heads` compact rows (8,192 × 24 =
//! 196,608), each a 256-byte FP8 weight row plus an 8-byte E8M0 scale row.
//! The table is 384,000,000 rows, so a window touches 0.05 % of it — a scatter
//! over a 98 GB weight plane whose rows the boot-time resident pass makes
//! resident in page cache.
//!
//! Every variant is measured because they answer different questions about
//! the serving path:
//!
//! * `stage` is the pre-change reference: a dedup map plus per-run buffers
//!   plus a scatter, kept only when the mapping is not marked populated.
//! * `stage_ids_until` is what a request asks for once the mapping is
//!   populated: allocate both planes, one copy per position.
//! * `stage_ids_into` removes those per-request allocations by filling a
//!   caller-owned staging frame in place.
//! * `stage_ids_parallel_into` splits the same rows across forked readers, to
//!   see whether the page-cache copies parallelise at all.
//!
//! Run with the live geometry:
//!
//! ```text
//! cargo run -p ember-core --release --example engram_gather_bench -- \
//!     --rows 384000000 --window-tokens 8192 --heads 24 \
//!     --weight-row 256 --scale-row 8 --iterations 3
//! ```

use std::collections::HashSet;
use std::fs::{File, OpenOptions};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use ember_core::engram::{PlaneRef, RowSource};

/// The live DSV41 geometry the defaults describe; only the flags are read.
const LAYER: u32 = 1;

struct Args {
    rows: u64,
    window_tokens: u64,
    heads: u64,
    weight_row: u64,
    scale_row: u64,
    iterations: usize,
    plane_dir: PathBuf,
    keep: bool,
}

impl Default for Args {
    fn default() -> Self {
        Args {
            rows: 384_000_000,
            window_tokens: 8_192,
            heads: 24,
            weight_row: 256,
            scale_row: 8,
            iterations: 3,
            plane_dir: std::env::temp_dir(),
            keep: false,
        }
    }
}

fn parse_u64(flag: &str, value: &str) -> Result<u64, String> {
    value
        .parse()
        .map_err(|_| format!("{flag} needs a positive integer, got {value:?}"))
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args::default();
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = |name: &str| -> Result<String, String> {
            it.next().ok_or_else(|| format!("{name} needs a value"))
        };
        match flag.as_str() {
            "--rows" => args.rows = parse_u64(&flag, &value(&flag)?)?,
            "--window-tokens" => args.window_tokens = parse_u64(&flag, &value(&flag)?)?,
            "--heads" => args.heads = parse_u64(&flag, &value(&flag)?)?,
            "--weight-row" => args.weight_row = parse_u64(&flag, &value(&flag)?)?,
            "--scale-row" => args.scale_row = parse_u64(&flag, &value(&flag)?)?,
            "--iterations" => {
                let n = parse_u64(&flag, &value(&flag)?)?;
                args.iterations = usize::try_from(n)
                    .map_err(|_| "--iterations does not fit a usize".to_string())?;
            }
            "--plane-dir" => args.plane_dir = PathBuf::from(value(&flag)?),
            "--keep" => args.keep = true,
            other => return Err(format!("unknown flag {other:?}")),
        }
    }
    if args.rows == 0 {
        return Err("--rows must be at least 1".to_string());
    }
    if args.weight_row == 0 || args.scale_row == 0 {
        return Err("--weight-row and --scale-row must be at least 1".to_string());
    }
    if args.window_tokens == 0 || args.heads == 0 {
        return Err("--window-tokens and --heads must be at least 1".to_string());
    }
    if args.iterations == 0 {
        return Err("--iterations must be at least 1".to_string());
    }
    Ok(args)
}

/// xorshift64: deterministic row ids and row bytes, no dependency and no
/// per-run entropy. The state is never zero.
fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

/// Fill one row with bytes that depend on the row number, so a reference and
/// a direct read agree only if they read the same rows.
fn fill_pattern(buf: &mut [u8], row: u64, salt: u64) {
    let mut x = row ^ 0x9E37_79B9_7F4A_7C15 ^ salt;
    for byte in buf {
        *byte = xorshift64(&mut x) as u8;
    }
}

/// Delete the plane file however the benchmark ends, unless `--keep` asked
/// for it.
struct TempPlane {
    path: PathBuf,
    keep: bool,
}

impl Drop for TempPlane {
    fn drop(&mut self) {
        if !self.keep {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

fn create_sparse_plane(
    dir: &Path,
    total_bytes: u64,
    keep: bool,
) -> std::io::Result<(File, TempPlane)> {
    let path = dir.join(format!("engram-gather-bench-{}.sparse", std::process::id()));
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(&path)?;
    file.set_len(total_bytes)?;
    Ok((file, TempPlane { path, keep }))
}

/// Ids of one prefill window: uniform over the table, with a few repeated
/// positions (a real prompt's n-gram columns can collide) and a few DEAD
/// markers, which both gather paths must zero.
fn window_ids(window_rows: usize, rows: u64, seed: u64) -> Vec<i64> {
    let mut rng = seed;
    let mut ids = Vec::with_capacity(window_rows);
    for position in 0..window_rows {
        let id = if position % 16_384 == 7 {
            -1
        } else if position % 4_096 == 11 && position > 128 {
            ids[position - 128]
        } else {
            (xorshift64(&mut rng) % rows) as i64
        };
        ids.push(id);
    }
    ids
}

fn median_ms(samples: &[u128]) -> f64 {
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let mid = sorted.len() / 2;
    let nanos = if sorted.len() % 2 == 1 {
        sorted[mid] as f64
    } else {
        (sorted[mid - 1] as f64 + sorted[mid] as f64) / 2.0
    };
    nanos / 1e6
}

fn bytes_equal(reference: &(Vec<u8>, Vec<u8>), weights: &[u8], scales: &[u8]) -> bool {
    reference.0.as_slice() == weights && reference.1.as_slice() == scales
}

fn describe_bytes(bytes: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    format!("{:.2} GiB", bytes as f64 / GIB)
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => ExitCode::from(code),
        Err(err) => {
            eprintln!("engram_gather_bench: {err}");
            ExitCode::from(1)
        }
    }
}

fn run() -> Result<u8, Box<dyn std::error::Error>> {
    let args = parse_args().map_err(std::io::Error::other)?;
    let window_rows = usize::try_from(
        args.window_tokens
            .checked_mul(args.heads)
            .ok_or_else(|| std::io::Error::other("window-tokens * heads overflows u64"))?,
    )
    .map_err(|_| std::io::Error::other("window-tokens * heads does not fit a usize"))?;
    let weights_bytes = args
        .rows
        .checked_mul(args.weight_row)
        .ok_or_else(|| std::io::Error::other("rows * weight-row overflows u64"))?;
    let scales_bytes = args
        .rows
        .checked_mul(args.scale_row)
        .ok_or_else(|| std::io::Error::other("rows * scale-row overflows u64"))?;
    let total_bytes = weights_bytes
        .checked_add(scales_bytes)
        .ok_or_else(|| std::io::Error::other("plane extents overflow u64"))?;
    let weight_row = usize::try_from(args.weight_row)?;
    let scale_row = usize::try_from(args.scale_row)?;
    let bytes_per_row = args.weight_row + args.scale_row;

    println!("Engram row-gather microbench (CPU only, sparse mapped planes)");
    println!(
        "rows={} window-tokens={} heads={} rows/window={} weight-row={} scale-row={} bytes/row={} iterations={}",
        args.rows,
        args.window_tokens,
        args.heads,
        window_rows,
        args.weight_row,
        args.scale_row,
        bytes_per_row,
        args.iterations
    );
    println!(
        "planes: weights @ 0 ({}), scales @ {} ({}), total {}",
        weights_bytes,
        weights_bytes,
        scales_bytes,
        describe_bytes(total_bytes)
    );

    let ids = window_ids(window_rows, args.rows, 0xD1B5_4A32_D192_ED03);
    let dead_positions: Vec<usize> = ids
        .iter()
        .enumerate()
        .filter_map(|(position, &id)| (id < 0).then_some(position))
        .collect();
    let reference_rows: Vec<u64> = ids
        .iter()
        .map(|&id| if id < 0 { 0 } else { id as u64 })
        .collect();
    let distinct: HashSet<u64> = reference_rows.iter().copied().collect();
    let duplicates = reference_rows.len() - distinct.len();
    println!(
        "window ids: {} positions, {} distinct rows, {} duplicate positions, {} DEAD",
        ids.len(),
        distinct.len(),
        duplicates,
        dead_positions.len()
    );

    let (file, plane_guard) = create_sparse_plane(&args.plane_dir, total_bytes, args.keep)?;
    let plane_path = plane_guard.path.clone();
    println!("sparse plane: {}", plane_path.display());

    // pwrite one real row per sampled id into each plane. Without these the
    // sparse file is all holes: the mapping works but every read is a
    // zero-page hit, which would not measure page-cache row reads.
    let mut weight_buf = vec![0u8; weight_row];
    let mut scale_buf = vec![0u8; scale_row];
    for &row in &distinct {
        fill_pattern(&mut weight_buf, row, 0xA5);
        fill_pattern(&mut scale_buf, row, 0x5A);
        file.write_all_at(&weight_buf, row * args.weight_row)?;
        file.write_all_at(&scale_buf, weights_bytes + row * args.scale_row)?;
    }

    let weights_plane = PlaneRef {
        offset: 0,
        bytes: weights_bytes,
    };
    let scales_plane = PlaneRef {
        offset: weights_bytes,
        bytes: scales_bytes,
    };
    let open = |file: &File| -> Result<RowSource, Box<dyn std::error::Error>> {
        Ok(RowSource::mapped(
            LAYER,
            args.rows,
            args.weight_row,
            args.scale_row,
            weights_plane,
            scales_plane,
            file.try_clone()?,
        )?)
    };

    // The request path: the boot warm has published the mapping, and the rows
    // this window asks for are read once so their pages are resident.
    let mut base = open(&file)?;
    base.mapped_weights().unwrap().mark_populated();
    let mut warm_weights = vec![0u8; ids.len() * weight_row];
    let mut warm_scales = vec![0u8; ids.len() * scale_row];
    base.stage_ids_into(&ids, &mut warm_weights, &mut warm_scales, &|| false)?;
    drop(warm_weights);
    drop(warm_scales);

    // The pre-change reference path is only taken by a source whose mapping
    // was not marked populated, so it gets its own mapping of the same file.
    // It is warmed the same way: the comparison is the gather cost, not one
    // source's page-table faults.
    let mut cold = open(&file)?;
    let mut cold_weights = vec![0u8; ids.len() * weight_row];
    let mut cold_scales = vec![0u8; ids.len() * scale_row];
    cold.stage_ids_into(&ids, &mut cold_weights, &mut cold_scales, &|| false)?;

    let mut stage_reference_samples = Vec::with_capacity(args.iterations);
    let mut stage_until_samples = Vec::with_capacity(args.iterations);
    let mut stage_into_samples = Vec::with_capacity(args.iterations);
    let mut stage_parallel2_samples = Vec::with_capacity(args.iterations);
    let mut stage_parallel4_samples = Vec::with_capacity(args.iterations);
    let mut until_pass = true;
    let mut into_pass = true;
    let mut parallel2_pass = true;
    let mut parallel4_pass = true;

    let mut into_weights = vec![0u8; ids.len() * weight_row];
    let mut into_scales = vec![0u8; ids.len() * scale_row];
    let mut par2_weights = vec![0u8; ids.len() * weight_row];
    let mut par2_scales = vec![0u8; ids.len() * scale_row];
    let mut par4_weights = vec![0u8; ids.len() * weight_row];
    let mut par4_scales = vec![0u8; ids.len() * scale_row];

    for _ in 0..args.iterations {
        let started = Instant::now();
        let (mut weights, mut scales) = cold.stage(&reference_rows)?;
        stage_reference_samples.push(started.elapsed().as_nanos());
        for &position in &dead_positions {
            weights[position * weight_row..(position + 1) * weight_row].fill(0);
            scales[position * scale_row..(position + 1) * scale_row].fill(0);
        }
        let reference = (weights, scales);

        let started = Instant::now();
        let (weights, scales) = base.stage_ids_until(&ids, &|| false)?;
        stage_until_samples.push(started.elapsed().as_nanos());
        until_pass &= bytes_equal(&reference, &weights, &scales);

        let started = Instant::now();
        base.stage_ids_into(&ids, &mut into_weights, &mut into_scales, &|| false)?;
        stage_into_samples.push(started.elapsed().as_nanos());
        into_pass &= bytes_equal(&reference, &into_weights, &into_scales);

        let started = Instant::now();
        base.stage_ids_parallel_into(&ids, &mut par2_weights, &mut par2_scales, 2, &|| false)?;
        stage_parallel2_samples.push(started.elapsed().as_nanos());
        parallel2_pass &= bytes_equal(&reference, &par2_weights, &par2_scales);

        let started = Instant::now();
        base.stage_ids_parallel_into(&ids, &mut par4_weights, &mut par4_scales, 4, &|| false)?;
        stage_parallel4_samples.push(started.elapsed().as_nanos());
        parallel4_pass &= bytes_equal(&reference, &par4_weights, &par4_scales);
    }

    let output_bytes = ids.len() as u64 * bytes_per_row;
    let rows_f = window_rows as f64;
    let variant = |name: &str, samples: &[u128], pass: Option<bool>| {
        let median = median_ms(samples);
        let ns_per_row = median * 1e6 / rows_f;
        let verdict = match pass {
            Some(true) => "PASS",
            Some(false) => "FAIL",
            None => "reference",
        };
        println!(
            "{:<28} {:>10.3} ms {:>10.1} ns/row {:>12} B  {}",
            name, median, ns_per_row, output_bytes, verdict
        );
    };

    println!();
    println!(
        "{:<28} {:>13} {:>16} {:>14}  exactness",
        "variant", "median", "ns/row", "bytes"
    );
    variant("stage (cached/dedup)", &stage_reference_samples, None);
    variant("stage_ids_until", &stage_until_samples, Some(until_pass));
    variant("stage_ids_into", &stage_into_samples, Some(into_pass));
    variant(
        "stage_ids_parallel_into w=2",
        &stage_parallel2_samples,
        Some(parallel2_pass),
    );
    variant(
        "stage_ids_parallel_into w=4",
        &stage_parallel4_samples,
        Some(parallel4_pass),
    );

    println!();
    let verdict = |pass: bool| if pass { "PASS" } else { "FAIL" };
    println!(
        "{} stage_ids_until == stage reference ({output_bytes} B, {window_rows} rows)",
        verdict(until_pass)
    );
    println!(
        "{} stage_ids_into == stage reference ({output_bytes} B, {window_rows} rows)",
        verdict(into_pass)
    );
    println!(
        "{} stage_ids_parallel_into w=2 == stage reference ({output_bytes} B, {window_rows} rows)",
        verdict(parallel2_pass)
    );
    println!(
        "{} stage_ids_parallel_into w=4 == stage reference ({output_bytes} B, {window_rows} rows)",
        verdict(parallel4_pass)
    );

    let exact = until_pass && into_pass && parallel2_pass && parallel4_pass;
    let reference_ms = median_ms(&stage_reference_samples);
    let until_ms = median_ms(&stage_until_samples);
    let into_ms = median_ms(&stage_into_samples);
    let parallel2_ms = median_ms(&stage_parallel2_samples);
    let parallel4_ms = median_ms(&stage_parallel4_samples);
    let ns = |median: f64| median * 1e6 / rows_f;
    let summary = format!(
        "summary: rows/window={window_rows} bytes/row={bytes_per_row} \
         stage={reference_ms:.3}ms/{:.1}ns_per_row stage_ids_until={until_ms:.3}ms/{:.1}ns_per_row \
         stage_ids_into={into_ms:.3}ms/{:.1}ns_per_row parallel2={parallel2_ms:.3}ms/{:.1}ns_per_row \
         parallel4={parallel4_ms:.3}ms/{:.1}ns_per_row exactness={}",
        ns(reference_ms),
        ns(until_ms),
        ns(into_ms),
        ns(parallel2_ms),
        ns(parallel4_ms),
        if exact { "PASS" } else { "FAIL" },
    );
    println!("{summary}");
    if args.keep {
        println!("kept sparse plane at {}", plane_guard.path.display());
    }

    if exact {
        Ok(0)
    } else {
        eprintln!("FAIL: at least one gather variant diverged from the stage reference");
        Ok(1)
    }
}
