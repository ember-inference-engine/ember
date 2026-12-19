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
//! `--residency` measures the state the boot's resident pass leaves behind
//! instead of the pre-change variants: a synthetic plane at the live 264 B row
//! geometry (weights then scales, as `RowSource::mapped` lays them out) is
//! mapped, the scales are made RAM-resident the way a serving boot does, the
//! weight mapping is populated and marked populated, and 96-row (C1) and
//! 768-row (C32) decode rounds are timed in four states:
//!
//! * `hot` — after the warm, the mapping's page tables and page cache full;
//! * `evict` — after [`MappedWeights::evict`] dropped the plane, so the first
//!   rounds pay the major faults the c45205 receipt showed on the mailbox
//!   worker;
//! * `settle` — after the same evict and a settle-gate equivalent
//!   ([`SETTLE_ROUNDS`] rounds of `evicted_windows(4 MiB)` + `populate`), which
//!   is supposed to match `hot`;
//! * `mlock` — a 60 MiB weight window (under the 64 MiB `RLIMIT_MEMLOCK`) is
//!   locked after an evict, and rows are drawn only from that window; the
//!   `hot-window` rows are the same ids measured before the evict.
//!
//! Each state reports p50/p90/p99/max gather time, the
//! `getrusage(RUSAGE_THREAD).ru_majflt` delta and `SourceStats::major_faults`
//! per concurrency (1–4 concurrent gather workers, each with its own forked
//! reader over the same mapping; the cold prefix is each worker's first N
//! rounds). It also times a full `evicted_windows` scan of the resident and
//! the evicted plane and extrapolates that cost linearly to the live 45.78 GiB
//! per-rank weight plane.
//!
//! Run the gather comparison with the live geometry:
//!
//! ```text
//! cargo run -p ember-core --release --example engram_gather_bench -- \
//!     --rows 384000000 --window-tokens 8192 --heads 24 \
//!     --weight-row 256 --scale-row 8 --iterations 3
//! ```
//!
//! Run the residency comparison (a ~2 GiB plane; `--plane-gib` is capped at
//! the 8 GiB cgroup's ~4 GiB):
//!
//! ```text
//! cargo run -p ember-core --release --example engram_gather_bench -- \
//!     --residency --plane-gib 2 --plane-dir /cache/scratch/work \
//!     --c1-rounds 2000 --c32-rounds 300 --concurrency 1,2,4
//! ```

use std::collections::HashSet;
use std::fs::{File, OpenOptions};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Barrier;
use std::time::Instant;

use ember_core::engram::resident::{SETTLE_ROUNDS, WARM_CHUNK_BYTES};
use ember_core::engram::{MappedWeights, PlaneRef, RowSource};

/// The live DSV41 geometry the defaults describe; only the flags are read.
const LAYER: u32 = 1;

/// Rows one C1 decode round gathers: 4 tokens × 24 heads.
const C1_ROWS: usize = 96;

/// Rows one C32 decode round gathers: 32 tokens × 24 heads.
const C32_ROWS: usize = 768;

/// Weight-plane bytes the mlocked mode pins. Below the 64 MiB default
/// `RLIMIT_MEMLOCK`, so page-rounding and the process's own pages cannot push
/// the lock over the limit.
const LOCK_WINDOW_BYTES: u64 = 60 << 20;

/// The live per-rank weight plane the scan cost is extrapolated to.
const LIVE_PLANE_GIB: f64 = 45.78;

const GIB_BYTES: f64 = 1024.0 * 1024.0 * 1024.0;

struct Args {
    rows: u64,
    window_tokens: u64,
    heads: u64,
    weight_row: u64,
    scale_row: u64,
    iterations: usize,
    plane_dir: PathBuf,
    keep: bool,
    residency: bool,
    plane_gib: u64,
    c1_rounds: usize,
    c32_rounds: usize,
    concurrency: Vec<usize>,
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
            residency: false,
            plane_gib: 2,
            c1_rounds: 2_000,
            c32_rounds: 300,
            concurrency: vec![1, 2, 4],
        }
    }
}

fn parse_u64(flag: &str, value: &str) -> Result<u64, String> {
    value
        .parse()
        .map_err(|_| format!("{flag} needs a positive integer, got {value:?}"))
}

/// Parse `--concurrency` as a comma-separated list of worker counts.
fn parse_concurrency(value: &str) -> Result<Vec<usize>, String> {
    let mut workers = Vec::new();
    for part in value.split(',') {
        let count = part.trim().parse::<u64>().map_err(|_| {
            format!("--concurrency needs comma-separated positive integers, got {value:?}")
        })?;
        let count = usize::try_from(count)
            .map_err(|_| "--concurrency worker count does not fit a usize".to_string())?;
        if count == 0 {
            return Err("--concurrency worker counts must be at least 1".to_string());
        }
        workers.push(count);
    }
    if workers.is_empty() {
        return Err("--concurrency needs at least one worker count".to_string());
    }
    Ok(workers)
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
            "--residency" => args.residency = true,
            "--plane-gib" => args.plane_gib = parse_u64(&flag, &value(&flag)?)?,
            "--c1-rounds" => {
                let n = parse_u64(&flag, &value(&flag)?)?;
                args.c1_rounds = usize::try_from(n)
                    .map_err(|_| "--c1-rounds does not fit a usize".to_string())?;
            }
            "--c32-rounds" => {
                let n = parse_u64(&flag, &value(&flag)?)?;
                args.c32_rounds = usize::try_from(n)
                    .map_err(|_| "--c32-rounds does not fit a usize".to_string())?;
            }
            "--concurrency" => args.concurrency = parse_concurrency(&value(&flag)?)?,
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
    if args.plane_gib == 0 || args.plane_gib > 4 {
        return Err("--plane-gib must be 1..=4 (the sandbox cgroup holds 8 GiB)".to_string());
    }
    if args.c1_rounds == 0 || args.c32_rounds == 0 {
        return Err("--c1-rounds and --c32-rounds must be at least 1".to_string());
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
    if args.residency {
        return run_residency(&args);
    }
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

// ---------------------------------------------------------------------------
// Residency mode: what the boot's resident pass leaves the first request.
// ---------------------------------------------------------------------------

/// Rounds counted as the cold prefix of a C1 combination.
const COLD_C1_ROUNDS: usize = 256;

/// Rounds counted as the cold prefix of a C32 combination.
const COLD_C32_ROUNDS: usize = 64;

/// The calling thread's major page faults (`ru_majflt` for `RUSAGE_THREAD`).
/// `SourceStats::major_faults` accumulates the same count around a stage;
/// ember-core's helper is private to its module, so the example reads it
/// directly.
fn thread_major_faults() -> u64 {
    #[cfg(target_os = "linux")]
    {
        let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
        // SAFETY: `getrusage` writes one `libc::rusage` for RUSAGE_THREAD into
        // the live, correctly sized `usage` and touches nothing else.
        let status = unsafe { libc::getrusage(libc::RUSAGE_THREAD, usage.as_mut_ptr()) };
        if status != 0 {
            return 0;
        }
        // SAFETY: `getrusage` returned 0, so it initialised the whole struct.
        let usage = unsafe { usage.assume_init() };
        u64::try_from(usage.ru_majflt).unwrap_or(0)
    }
    #[cfg(not(target_os = "linux"))]
    {
        0
    }
}

/// Write real file-backed bytes over the whole plane and fsync it, so an
/// evicted page refaults data instead of a hole.
fn fill_plane(file: &File, total_bytes: u64) -> std::io::Result<()> {
    const CHUNK: usize = 8 << 20;
    let mut block = vec![0u8; CHUNK];
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    for word in block.chunks_exact_mut(8) {
        word.copy_from_slice(&xorshift64(&mut state).to_le_bytes());
    }
    let mut offset = 0u64;
    while offset < total_bytes {
        let len = usize::try_from((total_bytes - offset).min(CHUNK as u64)).unwrap_or(CHUNK);
        // Stamp the chunk's offset so no two blocks are byte-identical.
        block[..8].copy_from_slice(&offset.to_le_bytes());
        file.write_all_at(&block[..len], offset)?;
        offset += len as u64;
    }
    file.sync_all()
}

/// Populate the whole mapped weight plane in the boot pass's chunk size.
fn warm_weight_plane(mapped: &MappedWeights) -> Result<f64, Box<dyn std::error::Error>> {
    let started = Instant::now();
    let mut offset = 0u64;
    while offset < mapped.len() {
        let len = WARM_CHUNK_BYTES.min(mapped.len() - offset);
        mapped.populate(offset, len)?;
        offset += len;
    }
    Ok(started.elapsed().as_secs_f64())
}

struct ScanTiming {
    windows: usize,
    seconds: f64,
}

/// One full `mincore` scan of the plane, in the settle gate's window size.
fn scan_windows(mapped: &MappedWeights) -> ScanTiming {
    let started = Instant::now();
    let evicted = mapped.evicted_windows(WARM_CHUNK_BYTES);
    ScanTiming {
        windows: evicted.len(),
        seconds: started.elapsed().as_secs_f64(),
    }
}

fn print_scan(label: &str, plane_bytes: u64, scan: &ScanTiming) {
    let total_windows = plane_bytes.div_ceil(WARM_CHUNK_BYTES.max(1));
    let mib_per_second = plane_bytes as f64 / (1024.0 * 1024.0) / scan.seconds.max(1e-9);
    let extrapolated_ms = scan.seconds * 1e3 * LIVE_PLANE_GIB * GIB_BYTES / plane_bytes as f64;
    println!(
        "scan {label}: {}/{} window(s) evicted in {:.3} ms ({:.0} MiB/s); \
         45.78 GiB extrapolation {:.1} ms",
        scan.windows,
        total_windows,
        scan.seconds * 1e3,
        mib_per_second,
        extrapolated_ms
    );
}

fn evict_weight_plane(
    mapped: &MappedWeights,
    file: &File,
) -> Result<f64, Box<dyn std::error::Error>> {
    let started = Instant::now();
    mapped.evict(file)?;
    Ok(started.elapsed().as_secs_f64())
}

struct SettleOutcome {
    rounds: u64,
    rewarmed: u64,
    unsettled: u64,
    seconds: f64,
}

/// The boot's settle gate (`EngramResidentWarm::settle`) over one plane:
/// scan `mincore` in `WARM_CHUNK_BYTES` windows and re-populate every window
/// holding an evicted page, at most `SETTLE_ROUNDS` times.
fn settle_gate(mapped: &MappedWeights) -> Result<SettleOutcome, Box<dyn std::error::Error>> {
    let started = Instant::now();
    let mut rounds = 0u64;
    let mut rewarmed = 0u64;
    loop {
        let windows = mapped.evicted_windows(WARM_CHUNK_BYTES);
        let unsettled: u64 = windows.iter().map(|&(_, len)| len).sum();
        if unsettled == 0 || rounds == SETTLE_ROUNDS {
            return Ok(SettleOutcome {
                rounds,
                rewarmed,
                unsettled,
                seconds: started.elapsed().as_secs_f64(),
            });
        }
        rounds += 1;
        for (offset, len) in windows {
            mapped.populate(offset, len)?;
            rewarmed += len;
        }
    }
}

/// Deterministic row ids uniform over `row_lo..row_hi`.
fn random_ids(count: usize, row_lo: u64, row_hi: u64, seed: u64) -> Vec<i64> {
    let span = row_hi - row_lo;
    let mut state = seed | 1;
    let mut ids = Vec::with_capacity(count);
    for _ in 0..count {
        ids.push((row_lo + xorshift64(&mut state) % span) as i64);
    }
    ids
}

struct ShapePlan {
    label: &'static str,
    rows_per_round: usize,
    rounds: usize,
    cold_rounds: usize,
    weight_row: usize,
    scale_row: usize,
    ids: Vec<i64>,
}

fn build_plans(
    args: &Args,
    row_lo: u64,
    row_hi: u64,
    seed: u64,
) -> Result<Vec<ShapePlan>, Box<dyn std::error::Error>> {
    if row_hi <= row_lo {
        return Err(std::io::Error::other("residency row range is empty").into());
    }
    let weight_row = usize::try_from(args.weight_row)?;
    let scale_row = usize::try_from(args.scale_row)?;
    let mut plans = Vec::with_capacity(2);
    for (label, rows_per_round, rounds, cold_rounds, salt) in [
        ("C1", C1_ROWS, args.c1_rounds, COLD_C1_ROUNDS, 0xC1u64),
        ("C32", C32_ROWS, args.c32_rounds, COLD_C32_ROUNDS, 0xC32u64),
    ] {
        let count = rows_per_round
            .checked_mul(rounds)
            .ok_or_else(|| std::io::Error::other("round row count overflows usize"))?;
        plans.push(ShapePlan {
            label,
            rows_per_round,
            rounds,
            cold_rounds: cold_rounds.min(rounds),
            weight_row,
            scale_row,
            ids: random_ids(count, row_lo, row_hi, seed ^ salt),
        });
    }
    Ok(plans)
}

#[derive(Clone, Copy)]
struct RoundSample {
    /// Index of the round inside its worker's own sequence, so the cold
    /// prefix means "this worker's first N rounds" at every concurrency.
    step: usize,
    nanos: u128,
    faults: u64,
}

struct WorkerOutcome {
    samples: Vec<RoundSample>,
    major_faults: u64,
}

/// Replay `plan` across `workers` concurrent gather threads. Each worker owns
/// a forked reader over the same mapping (so it sees the same populated flag
/// and page tables) and its rounds are timed one gather at a time.
fn gather_rounds(
    source: &RowSource,
    plan: &ShapePlan,
    workers: usize,
) -> Result<Vec<WorkerOutcome>, Box<dyn std::error::Error>> {
    let workers = workers.min(plan.rounds).max(1);
    let barrier = Barrier::new(workers);
    let mut forks = Vec::with_capacity(workers);
    for _ in 0..workers {
        forks.push(source.fork_readers()?);
    }
    let per = plan.rounds.div_ceil(workers);
    let mut outcomes = Vec::with_capacity(workers);
    std::thread::scope(|scope| -> Result<(), Box<dyn std::error::Error>> {
        let mut handles = Vec::with_capacity(workers);
        for (worker, fork) in forks.into_iter().enumerate() {
            let lo = (worker * per).min(plan.rounds);
            let hi = ((worker + 1) * per).min(plan.rounds);
            let barrier = &barrier;
            let ids = &plan.ids;
            let rows_per_round = plan.rows_per_round;
            let weight_row = plan.weight_row;
            let scale_row = plan.scale_row;
            handles.push(scope.spawn(move || -> Result<WorkerOutcome, String> {
                let mut fork = fork;
                let mut weights = vec![0u8; rows_per_round * weight_row];
                let mut scales = vec![0u8; rows_per_round * scale_row];
                // Fault the output pages before the start barrier, so the
                // first timed round is the plane read, not the frame's first
                // touch.
                weights.fill(0);
                scales.fill(0);
                let stats_before = fork.stats;
                barrier.wait();
                let mut samples = Vec::with_capacity(hi - lo);
                for round in lo..hi {
                    let first = round * rows_per_round;
                    let round_ids = &ids[first..first + rows_per_round];
                    let faults_before = thread_major_faults();
                    let started = Instant::now();
                    fork.stage_ids_into(round_ids, &mut weights, &mut scales, &|| false)
                        .map_err(|error| error.to_string())?;
                    let nanos = started.elapsed().as_nanos();
                    samples.push(RoundSample {
                        step: round - lo,
                        nanos,
                        faults: thread_major_faults().saturating_sub(faults_before),
                    });
                }
                Ok(WorkerOutcome {
                    samples,
                    major_faults: fork
                        .stats
                        .major_faults
                        .saturating_sub(stats_before.major_faults),
                })
            }));
        }
        for handle in handles {
            let outcome = handle
                .join()
                .map_err(|_| std::io::Error::other("gather worker panicked"))?
                .map_err(std::io::Error::other)?;
            outcomes.push(outcome);
        }
        Ok(())
    })?;
    Ok(outcomes)
}

#[derive(Clone, Copy)]
struct Distribution {
    rounds: usize,
    p50_us: f64,
    p90_us: f64,
    p99_us: f64,
    max_us: f64,
    faults: u64,
}

/// Nearest-rank percentiles over the rounds whose per-worker step is below
/// `step_limit`; `nanos` is converted to microseconds so the tables read as
/// `gather_us`.
fn distribution(samples: &[RoundSample], step_limit: usize) -> Distribution {
    let mut nanos = Vec::with_capacity(samples.len());
    let mut faults = 0u64;
    for sample in samples {
        if sample.step < step_limit {
            nanos.push(sample.nanos);
            faults += sample.faults;
        }
    }
    nanos.sort_unstable();
    let micros = |percent: usize| -> f64 {
        if nanos.is_empty() {
            0.0
        } else {
            let rank = (nanos.len() * percent).div_ceil(100).saturating_sub(1);
            nanos[rank.min(nanos.len() - 1)] as f64 / 1e3
        }
    };
    Distribution {
        rounds: nanos.len(),
        p50_us: micros(50),
        p90_us: micros(90),
        p99_us: micros(99),
        max_us: nanos.last().map_or(0.0, |nanos| *nanos as f64 / 1e3),
        faults,
    }
}

struct ResidencyRow {
    mode: &'static str,
    shape: &'static str,
    workers: usize,
    all: Distribution,
    cold: Distribution,
    cold_per_worker: usize,
    stats_faults: u64,
    resident_bytes: u64,
}

fn measure(
    report: &mut Vec<ResidencyRow>,
    source: &RowSource,
    mapped: &MappedWeights,
    mode: &'static str,
    workers: usize,
    plan: &ShapePlan,
) -> Result<(), Box<dyn std::error::Error>> {
    let workers = workers.min(plan.rounds).max(1);
    let outcomes = gather_rounds(source, plan, workers)?;
    let mut samples = Vec::with_capacity(plan.rounds);
    let mut stats_faults = 0u64;
    for outcome in &outcomes {
        samples.extend(outcome.samples.iter().copied());
        stats_faults += outcome.major_faults;
    }
    if samples.len() != plan.rounds {
        return Err(std::io::Error::other(format!(
            "residency {} gather covered {} of {} rounds",
            plan.label,
            samples.len(),
            plan.rounds
        ))
        .into());
    }
    report.push(ResidencyRow {
        mode,
        shape: plan.label,
        workers,
        all: distribution(&samples, plan.rounds),
        cold: distribution(&samples, plan.cold_rounds),
        cold_per_worker: plan.cold_rounds,
        stats_faults,
        resident_bytes: mapped.resident_bytes(),
    });
    Ok(())
}

fn print_residency_rows(report: &[ResidencyRow]) {
    println!();
    println!("Residency gathers, all rounds (gather_us; majflt is ru_majflt per thread, summed)");
    println!(
        "{:<10} {:<4} {:>4} {:>6} {:>9} {:>9} {:>9} {:>9} {:>9} {:>13} {:>10}",
        "mode",
        "shape",
        "conc",
        "rounds",
        "p50",
        "p90",
        "p99",
        "max",
        "majflt",
        "stats_majflt",
        "residentGiB"
    );
    for row in report {
        println!(
            "{:<10} {:<4} {:>4} {:>6} {:>9.3} {:>9.3} {:>9.3} {:>9.3} {:>9} {:>13} {:>10.2}",
            row.mode,
            row.shape,
            row.workers,
            row.all.rounds,
            row.all.p50_us,
            row.all.p90_us,
            row.all.p99_us,
            row.all.max_us,
            row.all.faults,
            row.stats_faults,
            row.resident_bytes as f64 / GIB_BYTES,
        );
    }
    println!();
    println!("Residency gathers, cold prefix (each worker's first N rounds; samples = N × conc)");
    println!(
        "{:<10} {:<4} {:>4} {:>9} {:>7} {:>9} {:>9} {:>9} {:>9} {:>9}",
        "mode", "shape", "conc", "N/worker", "samples", "p50", "p90", "p99", "max", "majflt"
    );
    for row in report {
        println!(
            "{:<10} {:<4} {:>4} {:>9} {:>7} {:>9.3} {:>9.3} {:>9.3} {:>9.3} {:>9}",
            row.mode,
            row.shape,
            row.workers,
            row.cold_per_worker,
            row.cold.rounds,
            row.cold.p50_us,
            row.cold.p90_us,
            row.cold.p99_us,
            row.cold.max_us,
            row.cold.faults,
        );
    }
}

fn print_host_limits() {
    let memory_max = std::fs::read_to_string("/sys/fs/cgroup/memory.max")
        .ok()
        .map(|value| value.trim().to_string())
        .unwrap_or_else(|| "unknown".to_string());
    let memory_label = memory_max
        .parse::<u64>()
        .map(describe_bytes)
        .unwrap_or(memory_max);
    let lock_limit = match MappedWeights::lock_limit_bytes() {
        Some(u64::MAX) => "unlimited (CAP_IPC_LOCK)".to_string(),
        Some(bytes) => describe_bytes(bytes),
        None => "unknown".to_string(),
    };
    println!("host: cgroup memory.max={memory_label}; RLIMIT_MEMLOCK={lock_limit}");
}

struct LockWindow {
    offset: u64,
    bytes: u64,
    row_lo: u64,
    row_hi: u64,
}

/// A page-aligned weight-plane window the mlocked mode can pin: `60 MiB`, or
/// what the host's locked-memory limit leaves after 1 MiB of headroom for the
/// page rounding `MappedWeights::lock` does.
fn lock_window(limit: u64, plane_bytes: u64, rows: u64, weight_row: u64) -> Option<LockWindow> {
    let limit = if limit == u64::MAX { 64 << 20 } else { limit };
    let bytes = LOCK_WINDOW_BYTES.min(limit.saturating_sub(1 << 20));
    // Aligned for every base page size Linux uses (4 KiB through 64 KiB).
    let bytes = (bytes / 65_536) * 65_536;
    if bytes < (1 << 20) {
        return None;
    }
    let window_rows = bytes / weight_row;
    if window_rows == 0 || window_rows > rows {
        return None;
    }
    let row_lo = (rows - window_rows) / 2;
    let offset = row_lo * weight_row;
    if offset.checked_add(window_rows * weight_row)? > plane_bytes {
        return None;
    }
    Some(LockWindow {
        offset,
        bytes: window_rows * weight_row,
        row_lo,
        row_hi: row_lo + window_rows,
    })
}

fn run_residency(args: &Args) -> Result<u8, Box<dyn std::error::Error>> {
    let bytes_per_row = args
        .weight_row
        .checked_add(args.scale_row)
        .ok_or_else(|| std::io::Error::other("row geometry overflows u64"))?;
    let rows = (args.plane_gib * (1 << 30)) / bytes_per_row;
    if rows == 0 {
        return Err(std::io::Error::other("--plane-gib does not hold one row").into());
    }
    let weights_bytes = rows * args.weight_row;
    let scales_bytes = rows * args.scale_row;
    let total_bytes = weights_bytes
        .checked_add(scales_bytes)
        .ok_or_else(|| std::io::Error::other("plane extents overflow u64"))?;

    println!("Engram residency gather bench (CPU only, synthetic mapped plane)");
    println!(
        "command: engram_gather_bench {}",
        std::env::args().skip(1).collect::<Vec<_>>().join(" ")
    );
    println!(
        "rows={rows} weight-row={} scale-row={} bytes/row={bytes_per_row}",
        args.weight_row, args.scale_row
    );
    println!(
        "plane: weights @ 0 ({}), scales @ {} ({}), total {} ({} B)",
        describe_bytes(weights_bytes),
        weights_bytes,
        describe_bytes(scales_bytes),
        describe_bytes(total_bytes),
        total_bytes
    );
    println!(
        "rounds: C1={} ({} rows/round) C32={} ({} rows/round) cold-prefix C1={} C32={} concurrency={:?}",
        args.c1_rounds,
        C1_ROWS,
        args.c32_rounds,
        C32_ROWS,
        COLD_C1_ROUNDS.min(args.c1_rounds),
        COLD_C32_ROUNDS.min(args.c32_rounds),
        args.concurrency
    );
    print_host_limits();

    let (file, plane_guard) = create_sparse_plane(&args.plane_dir, total_bytes, args.keep)?;
    println!("plane path: {}", plane_guard.path.display());
    let write_started = Instant::now();
    fill_plane(&file, total_bytes)?;
    let write_seconds = write_started.elapsed().as_secs_f64();
    println!(
        "plane written and fsynced: {} in {:.3} s ({:.0} MiB/s)",
        describe_bytes(total_bytes),
        write_seconds,
        total_bytes as f64 / (1024.0 * 1024.0) / write_seconds.max(1e-9)
    );

    let weights_plane = PlaneRef {
        offset: 0,
        bytes: weights_bytes,
    };
    let scales_plane = PlaneRef {
        offset: weights_bytes,
        bytes: scales_bytes,
    };
    let mut source = RowSource::mapped(
        LAYER,
        rows,
        args.weight_row,
        args.scale_row,
        weights_plane,
        scales_plane,
        file.try_clone()?,
    )?;
    let scales_started = Instant::now();
    source.make_scales_resident()?;
    println!(
        "scales made RAM-resident: {} in {:.3} s (what the serving boot does)",
        describe_bytes(scales_bytes),
        scales_started.elapsed().as_secs_f64()
    );
    let mapped = source
        .mapped_weights()
        .ok_or_else(|| std::io::Error::other("residency mode needs a mapped weight plane"))?;
    mapped.mark_populated();
    println!(
        "mapping: marked populated (is_populated={}); gathers take the direct copy path",
        mapped.is_populated()
    );

    let warm_seconds = warm_weight_plane(&mapped)?;
    println!(
        "warm: populated {} in {:.3} s (page tables over the just-written page cache); resident {}",
        describe_bytes(weights_bytes),
        warm_seconds,
        describe_bytes(mapped.resident_bytes())
    );
    let resident_scan = scan_windows(&mapped);
    print_scan("resident", weights_bytes, &resident_scan);

    let full_plans = build_plans(args, 0, rows, 0xD1B5_4A32_D192_ED03)?;
    let mut report = Vec::new();

    // (a) hot: the boot warm finished and nothing dropped the plane.
    for plan in &full_plans {
        for &workers in &args.concurrency {
            measure(&mut report, &source, &mapped, "hot", workers, plan)?;
        }
    }

    // (b) evicted: what memory pressure does to an unlocked plane.
    let evict_seconds = evict_weight_plane(&mapped, &file)?;
    println!(
        "evict: {} in {:.3} s (MADV_DONTNEED + POSIX_FADV_DONTNEED)",
        describe_bytes(weights_bytes),
        evict_seconds
    );
    let evicted_scan = scan_windows(&mapped);
    print_scan("evicted", weights_bytes, &evicted_scan);
    let mut prepared = true;
    for plan in &full_plans {
        for &workers in &args.concurrency {
            if !prepared {
                evict_weight_plane(&mapped, &file)?;
            }
            prepared = false;
            measure(&mut report, &source, &mapped, "evict", workers, plan)?;
        }
    }

    // (d) evicted then settled: the gate the boot runs before `done`.
    for plan in &full_plans {
        for &workers in &args.concurrency {
            evict_weight_plane(&mapped, &file)?;
            let settled = settle_gate(&mapped)?;
            println!(
                "settle: shape={} conc={} after evict: {} round(s), {} re-warmed, \
                 {} unsettled, {:.3} s",
                plan.label,
                workers,
                settled.rounds,
                describe_bytes(settled.rewarmed),
                describe_bytes(settled.unsettled),
                settled.seconds
            );
            measure(&mut report, &source, &mapped, "settle", workers, plan)?;
        }
    }

    // (c) hot window vs the same window locked after an evict. The settled
    // runs left the plane resident, so the baseline starts hot.
    let warm_again = warm_weight_plane(&mapped)?;
    println!(
        "hot-window baseline: re-populated {} in {:.3} s; resident {}",
        describe_bytes(weights_bytes),
        warm_again,
        describe_bytes(mapped.resident_bytes())
    );
    let pre_lock_scan = scan_windows(&mapped);
    print_scan("pre-lock resident", weights_bytes, &pre_lock_scan);

    let window = MappedWeights::lock_limit_bytes()
        .and_then(|limit| lock_window(limit, mapped.len(), rows, args.weight_row));
    if let Some(window) = &window {
        let window_plans = build_plans(args, window.row_lo, window.row_hi, 0x5EED_1CE5_EED1_CE15)?;
        println!(
            "mlock window: rows [{}..{}) at plane offset {}, {}",
            window.row_lo,
            window.row_hi,
            window.offset,
            describe_bytes(window.bytes)
        );
        for plan in &window_plans {
            for &workers in &args.concurrency {
                measure(&mut report, &source, &mapped, "hot-window", workers, plan)?;
            }
        }
        evict_weight_plane(&mapped, &file)?;
        match mapped.lock(window.offset, window.bytes) {
            Ok(()) => {
                println!(
                    "mlock: locked {} at plane offset {}; resident {}",
                    describe_bytes(window.bytes),
                    window.offset,
                    describe_bytes(mapped.resident_bytes())
                );
                for plan in &window_plans {
                    for &workers in &args.concurrency {
                        measure(&mut report, &source, &mapped, "mlock", workers, plan)?;
                    }
                }
            }
            Err(error) => println!("mlock: skipped, lock failed: {error}"),
        }
    } else {
        println!("mlock: skipped (no readable locked-memory limit, or too small for a window)");
    }

    print_residency_rows(&report);

    let extrapolation = LIVE_PLANE_GIB * GIB_BYTES / weights_bytes as f64;
    println!();
    println!(
        "residency: scan extrapolation to {}: resident {:.1} ms, evicted {:.1} ms \
         (linear in pages over the {} plane)",
        describe_bytes((LIVE_PLANE_GIB * GIB_BYTES) as u64),
        resident_scan.seconds * 1e3 * extrapolation,
        evicted_scan.seconds * 1e3 * extrapolation,
        describe_bytes(weights_bytes)
    );
    println!(
        "residency: plane {} ({})",
        if args.keep {
            "kept"
        } else {
            "deleted when the guard drops at exit"
        },
        plane_guard.path.display()
    );
    Ok(0)
}
