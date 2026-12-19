//! Host-only comparison of the resident scale backing. No card or package required.
//! From the repo root, build once with `cargo test --release -p ember-core --lib --no-run`.
//! Run the resulting test binary as `taskset -c CPU BINARY scale_page_gather --ignored --nocapture`.
//! `HT_BENCH_MODE=preflight` probes allocations and the PMU only; default `strict` requires
//! explicit hugetlb and a working, unmultiplexed dTLB-load-misses event. `thp` is diagnostic
//! ONLY: a verified anonymous PMD mapping, not the production hugetlb allocation. It allows
//! timing without a PMU. No mode times a fallback. `HT_BENCH_TOKENS=164000` measures the whole
//! target in 8192-token rungs, not an extrapolation. `HT_BENCH_PAIRS` defaults to 8 (full: 2,
//! ABBA). Strict timing needs 367 available 2 MiB hugetlb pages. Allow 6 GiB memory headroom
//! for the full shape. Cold flushes every indexed input line in both planes; repeated runs
//! immediately reuse the identical ID order without a flush, not necessarily with hot data.
//! One caller, rank 0, layer 1: host gather wall time, not TTFT or a multi-rank serving result.

use super::{gather_direct_slices, Backing, HugePlane, RowSource};
use std::fs::{self, File};
use std::hint::black_box;
use std::io::{self, Read};
use std::os::fd::FromRawFd;
use std::os::unix::fs::FileExt;
use std::time::Instant;

const PMD: usize = 2 << 20;
const FLAGS: i32 = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS;
// Signed layer-1 Wave-6 TP4 prime buckets for the six live rank-0 heads
// (0,4,8,12,16,20). See wave6_partition_reproduces_the_signed_tp4_offsets.
const PRIMES: [u64; 6] = [16000057, 16000121, 16000189, 16000277, 16000339, 16000403];
const ROWS: usize = 96_001_386;
const W: usize = 256;
const S: usize = 8;
const WINDOW: usize = 8192 * PRIMES.len();

type Result<T, E = Box<dyn std::error::Error>> = std::result::Result<T, E>;

fn advise(bytes: &mut [u8], advice: i32) -> io::Result<()> {
    // SAFETY: bytes is a live writable page-aligned anonymous mapping in every caller.
    if unsafe { libc::madvise(bytes.as_mut_ptr().cast(), bytes.len(), advice) } == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

enum Plane {
    Heap(Vec<u8>),
    Hugetlb(HugePlane),
    Thp {
        map: HugePlane,
        offset: usize,
        len: usize,
    },
}

impl Plane {
    fn new(kind: &str, len: usize) -> Result<Self> {
        let rounded = len.next_multiple_of(PMD);
        let mut plane = match kind {
            "heap" => Self::Heap(vec![0xa5; len]),
            "hugetlb" => Self::Hugetlb(HugePlane::new(len).ok_or_else(io::Error::last_os_error)?),
            "thp" => {
                let mut map = HugePlane::with_flags(rounded + PMD, FLAGS)
                    .ok_or_else(io::Error::last_os_error)?;
                let offset = map.as_ptr().align_offset(PMD);
                let range = &mut map.as_mut_slice()[offset..offset + rounded];
                advise(range, libc::MADV_HUGEPAGE)?;
                range.fill(0xa5); // fault private physical pages, not the huge zero page
                                  // MADV_COLLAPSE (Linux 6.1+); the smaps check below, not the hint, decides.
                if let Err(e) = advise(range, 25) {
                    println!("MADV_COLLAPSE: {e}");
                }
                Self::Thp { map, offset, len }
            }
            _ => unreachable!(),
        };
        if let Self::Hugetlb(map) = &mut plane {
            map.as_mut_slice().fill(0xa5);
        }
        plane.verify()?;
        Ok(plane)
    }

    fn bytes(&self) -> &[u8] {
        match self {
            Self::Heap(v) => v,
            Self::Hugetlb(m) => m,
            Self::Thp { map, offset, len } => &map[*offset..offset + len],
        }
    }

    fn bytes_mut(&mut self) -> &mut [u8] {
        match self {
            Self::Heap(v) => v,
            Self::Hugetlb(m) => m.as_mut_slice(),
            Self::Thp { map, offset, len } => &mut map.as_mut_slice()[*offset..*offset + *len],
        }
    }

    fn verify(&self) -> Result<()> {
        let bytes = self.bytes();
        let addr = bytes.as_ptr() as usize;
        let maps = fs::read_to_string("/proc/self/smaps")?;
        let mut lines = maps.lines();
        while let Some(line) = lines.next() {
            let Some((a, b)) = line
                .split_whitespace()
                .next()
                .and_then(|s| s.split_once('-'))
            else {
                continue;
            };
            let (a, b) = (usize::from_str_radix(a, 16)?, usize::from_str_radix(b, 16)?);
            if addr < a || addr + bytes.len() > b {
                continue;
            }
            let fields: Vec<_> = lines
                .by_ref()
                .take_while(|s| !s.starts_with("VmFlags:"))
                .collect();
            let kib = |key: &str| -> Result<usize> {
                Ok(fields
                    .iter()
                    .find_map(|s| s.strip_prefix(key))
                    .ok_or(key.to_owned())?
                    .split_whitespace()
                    .next()
                    .ok_or("missing smaps value")?
                    .parse()?)
            };
            let (k, mmu, thp, ht, shared_ht) = (
                kib("KernelPageSize:")?,
                kib("MMUPageSize:")?,
                kib("AnonHugePages:")?,
                kib("Private_Hugetlb:")?,
                kib("Shared_Hugetlb:")?,
            );
            let span = (b - a) / 1024;
            let (kind, ok) = match self {
                Self::Heap(_) => (
                    "heap",
                    k == 4 && mmu == 4 && thp == 0 && ht + shared_ht == 0,
                ),
                Self::Hugetlb(_) => (
                    "hugetlb",
                    k == 2048 && mmu == 2048 && ht == span && thp == 0,
                ),
                Self::Thp { .. } => (
                    "anonymous-THP",
                    ht + shared_ht == 0
                        && thp == span
                        && fs::read_to_string(
                            "/sys/kernel/mm/transparent_hugepage/hpage_pmd_size",
                        )?
                        .trim()
                            == "2097152",
                ),
            };
            println!("smaps kind={kind} vma_KiB={span} KernelPageSize={k} MMUPageSize={mmu} AnonHugePages={thp} Private_Hugetlb={ht} Shared_Hugetlb={shared_ht} verified={ok}");
            return if ok {
                Ok(())
            } else {
                Err(format!("wrong or partial {kind} backing").into())
            };
        }
        Err("scale extent not in one verifiable smaps VMA".into())
    }
}

// perf_event_attr ABI v0, linux/perf_event.h. Pinned per-thread event; count userspace
// only. No raw vendor event, software proxy, sampled count or multiplex scaling.
#[repr(C)]
struct Attr {
    ty: u32,
    size: u32,
    config: u64,
    period: u64,
    sample: u64,
    format: u64,
    flags: u64,
    wakeup: u32,
    bp_type: u32,
    bp_addr: u64,
}

struct Counter(File);
impl Counter {
    fn open() -> io::Result<Self> {
        let attr = Attr {
            ty: 3,
            size: size_of::<Attr>() as u32,
            config: 3 | (1 << 16), // PERF_COUNT_HW_CACHE_DTLB / OP_READ / RESULT_MISS
            period: 0,
            sample: 0,
            format: 3, // TOTAL_TIME_ENABLED | TOTAL_TIME_RUNNING
            flags: (1 << 2) | (1 << 5) | (1 << 6), // pinned, exclude_kernel, exclude_hv
            wakeup: 0,
            bp_type: 0,
            bp_addr: 0,
        };
        // SAFETY: attr matches the kernel ABI; pid=0 selects this thread, cpu=-1 any CPU.
        let fd = unsafe { libc::syscall(libc::SYS_perf_event_open, &attr, 0, -1, -1, 8) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: the successful syscall returned a newly owned descriptor.
        Ok(Self(unsafe { File::from_raw_fd(fd as i32) }))
    }

    fn sample(&mut self) -> io::Result<[u64; 3]> {
        let mut data = [0u8; 24];
        self.0.read_exact(&mut data)?;
        Ok(std::array::from_fn(|i| {
            u64::from_ne_bytes(data[8 * i..8 * i + 8].try_into().unwrap())
        }))
    }
}

fn misses(a: [u64; 3], b: [u64; 3]) -> Result<u64> {
    let enabled = b[1] - a[1];
    if enabled == 0 || b[2] - a[2] != enabled {
        return Err("DTLB PMU event did not run continuously".into());
    }
    Ok(b[0] - a[0])
}

fn scrub(arena: &[u8]) {
    // Before a cold run, perturb translations after CLFLUSH (which translates its
    // operand). 16,384 resident base pages; this is not a promise of an empty TLB.
    for i in 0..16_384 {
        black_box(arena[((i * 7919) % 16_384) * 4096 + i % 64 * 64]);
    }
}

fn rng(x: &mut u64) -> u64 {
    *x ^= *x << 13;
    *x ^= *x >> 7;
    *x ^= *x << 17;
    *x
}

fn ids(tokens: usize) -> Vec<i64> {
    let mut seed = 0x12ae_a6c4_691d_6401;
    let mut ids = Vec::with_capacity(tokens * PRIMES.len());
    for _ in 0..tokens {
        let mut base = 0;
        for pair in PRIMES.chunks_exact(2) {
            // The two local heads of each n-gram order reduce the same rolling word.
            let word = rng(&mut seed);
            for &prime in pair {
                ids.push((base + word % prime) as i64);
                base += prime;
            }
        }
    }
    ids
}

fn weight(row: i64) -> [u8; W] {
    [(row ^ (row >> 8)) as u8; W]
}
fn scale(row: i64) -> [u8; S] {
    row.to_ne_bytes()
}

fn weights(ids: &[i64]) -> Result<Backing> {
    // SAFETY: the literal is a terminated name; the new memfd has no external users.
    let fd = unsafe { libc::memfd_create(c"engram-scale-gather".as_ptr(), libc::MFD_CLOEXEC) };
    if fd < 0 {
        return Err(io::Error::last_os_error().into());
    }
    // SAFETY: fd was just created for this function.
    let f = unsafe { File::from_raw_fd(fd) };
    f.set_len((ROWS * W) as u64)?;
    // Materialize the actual source rows; sparse holes / a shared zero page are not a
    // substitute for distinct cache lines. Both arms use the very same file mapping.
    for &r in ids {
        f.write_all_at(&weight(r), r as u64 * W as u64)?;
    }
    Ok(Backing::map_plane(&f, 0, (ROWS * W) as u64)?)
}

fn flush(ids: &[i64], w: &[u8], s: &[u8]) {
    for &r in ids {
        let r = r as usize;
        // SAFETY: ids names valid rows; CPUID checked below. Each address is within a
        // live plane. Cover both ends of an 8-byte scale even on a misaligned heap.
        unsafe {
            for line in (0..W).step_by(64) {
                std::arch::x86_64::_mm_clflush(&w[r * W + line]);
            }
            std::arch::x86_64::_mm_clflush(&s[r * S]);
            if (s.as_ptr() as usize + r * S) % 64 > 64 - S {
                std::arch::x86_64::_mm_clflush(&s[r * S + S - 1]);
            }
        }
    }
    // SAFETY: mfence is baseline on x86_64 and completes preceding CLFLUSH operations.
    unsafe { std::arch::x86_64::_mm_mfence() };
}

struct Frame {
    w: Vec<u8>,
    s: Vec<u8>,
}
impl Frame {
    fn gather(&mut self, ids: &[i64], weights: &[u8], scales: &[u8], check: bool) {
        for rung in ids.chunks(WINDOW) {
            let w = &mut self.w[..rung.len() * W];
            let s = &mut self.s[..rung.len() * S];
            let (n, status) = gather_direct_slices(
                rung,
                weights,
                scales,
                w,
                s,
                W,
                S,
                ROWS as u64,
                1,
                RowSource::chunk_rows(W as u64, S as u64) as usize,
                &|| false,
            );
            status.unwrap();
            assert_eq!(n, rung.len() as u64);
            if check {
                for ((&id, w), s) in rung.iter().zip(w.chunks_exact(W)).zip(s.chunks_exact(S)) {
                    assert_eq!(w, weight(id));
                    assert_eq!(s, scale(id));
                }
            }
            black_box((&*w, &*s));
        }
    }
}

fn measure(f: impl FnOnce(), perf: &mut Option<Counter>) -> Result<(f64, Option<u64>)> {
    let before = perf.as_mut().map(Counter::sample).transpose()?;
    let t = Instant::now();
    f();
    let us = t.elapsed().as_secs_f64() * 1e6;
    let after = perf.as_mut().map(Counter::sample).transpose()?;
    Ok((
        us,
        before.zip(after).map(|(a, b)| misses(a, b)).transpose()?,
    ))
}

#[test]
#[ignore = "manual host PMU and page-backing benchmark"]
fn scale_page_gather() -> Result<()> {
    let cpuid = std::arch::x86_64::__cpuid(1);
    assert!(
        cpuid.edx & (1 << 19) != 0 && (cpuid.ebx >> 8) & 255 == 8,
        "need 64-byte CLFLUSH"
    );
    let mode = std::env::var("HT_BENCH_MODE").unwrap_or_else(|_| "strict".into());
    assert!(matches!(mode.as_str(), "preflight" | "strict" | "thp"));
    let heap = Plane::new("heap", PMD).map(drop);
    let ht = Plane::new("hugetlb", PMD).map(drop);
    let thp = Plane::new("thp", PMD).map(drop);
    let mut arena = HugePlane::with_flags(64 << 20, FLAGS).ok_or_else(io::Error::last_os_error)?;
    advise(arena.as_mut_slice(), libc::MADV_NOHUGEPAGE)?;
    arena.as_mut_slice().fill(1);
    let perf: Result<Counter> = (|| {
        let mut c = Counter::open()?;
        let a = c.sample()?;
        scrub(&arena);
        let n = misses(a, c.sample()?)?;
        if n == 0 {
            return Err("DTLB positive control returned zero".into());
        }
        println!("dTLB-load-misses positive_control={n}");
        Ok(c)
    })();
    for (name, err) in [
        ("4KiB", heap.as_ref().err()),
        ("hugetlb-2MiB", ht.as_ref().err()),
        ("anonymous-THP-2MiB", thp.as_ref().err()),
        ("dTLB-load-misses", perf.as_ref().err()),
    ] {
        println!(
            "preflight {name}: {}",
            err.map_or_else(|| "ok".into(), ToString::to_string)
        );
    }
    heap?;
    if mode == "preflight" {
        ht?;
        perf?;
        return Ok(());
    }
    let (kind, mut counter) = if mode == "strict" {
        ht?;
        ("hugetlb", Some(perf?))
    } else {
        thp?;
        ("thp", perf.ok())
    };
    if cfg!(debug_assertions) {
        return Err("build with --release".into());
    }
    let status = fs::read_to_string("/proc/thread-self/status")?;
    let cpu = status
        .lines()
        .find_map(|s| s.strip_prefix("Cpus_allowed_list:"))
        .unwrap()
        .trim();
    let cpu: u32 = cpu
        .parse()
        .map_err(|_| "pin this process to one CPU with taskset -c CPU")?;
    let tokens: usize = std::env::var("HT_BENCH_TOKENS")
        .unwrap_or_else(|_| "8192".into())
        .parse()?;
    assert!(matches!(tokens, 8192 | 164000));
    let pairs: usize = std::env::var("HT_BENCH_PAIRS")
        .map_or(Ok(if tokens == 8192 { 8 } else { 2 }), |s| s.parse())?;
    assert!((1..=100).contains(&pairs));
    let ids = ids(tokens);
    let backing = weights(&ids)?;
    let w = backing.as_slice().ok_or("weights not mapped")?;
    let mut arms = [Plane::new("heap", ROWS * S)?, Plane::new(kind, ROWS * S)?];
    let mut frame = Frame {
        w: vec![0; WINDOW * W],
        s: vec![0; WINDOW * S],
    };
    for plane in &mut arms {
        let s = plane.bytes_mut();
        for &r in &ids {
            s[r as usize * S..][..S].copy_from_slice(&scale(r));
        }
        frame.gather(&ids, w, s, true); // installs PTEs and checks both complete outputs
        plane.verify()?;
    }
    println!("mode={mode} cpu={cpu} tokens={tokens} rank=0 layer=1 heads=6 indexed_rows={} plane_rows={ROWS} weights_B=256 scales_B=8 rung_tokens=8192 pairs={pairs} workers=1", ids.len());
    let mut observations = Vec::with_capacity(pairs * 4);
    for pair in 0..pairs {
        for arm in [pair % 2, 1 - pair % 2] {
            let s = arms[arm].bytes();
            flush(&ids, w, s);
            scrub(&arena);
            for state in ["cold", "repeated"] {
                let (us, misses) = measure(|| frame.gather(&ids, w, s, false), &mut counter)?;
                observations.push((
                    pair + 1,
                    if arm == 0 { "heap" } else { kind },
                    state,
                    us,
                    misses,
                ));
            }
        }
    }
    for arm in &arms {
        arm.verify()?;
    }
    println!("pair,backing,state,gather_us_per_prefill,dTLB_load_misses_per_prefill");
    for (pair, arm, state, us, misses) in observations {
        println!(
            "{pair},{arm},{state},{us:.3},{}",
            misses.map_or_else(|| "NA".into(), |n| n.to_string())
        );
    }
    Ok(())
}
