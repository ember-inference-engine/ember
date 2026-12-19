//! Does an Engram row gather get slower when the row's page-cache page sits on
//! the other NUMA node? (david/ember#998)
//!
//! On Super (2-socket EPYC 72F3, all four cards on node 1) one Ember boot left
//! 57.6 GiB of the 183 GiB Engram weight-plane page cache on node 0. Decode
//! gathers run single-threaded on the `engram-<layer>-mailbox` thread through
//! `RowSource::stage_ids_into`, copying 256 B FP8 rows out of a read-only file
//! mapping. This probe measures, on the real plane files and without any
//! privilege, how much a remote-node page costs that copy loop.
//!
//! Method:
//!
//! 1. Host facts: nodes, their CPUs and meminfo, `zone_reclaim_mode`, and the
//!    probe's own CPU/memory allowance (so "local" and "remote" are defined).
//! 2. Classification without moving or reading pages: every file is mapped
//!    in `--window-mib` windows (each its own VMA, separated by a `PROT_NONE`
//!    page so the kernel cannot merge them). `mincore` says which pages are
//!    cached; a fully cached window is populated (`MADV_POPULATE_READ`, a
//!    pure page-table install), a partially cached one has only its cached
//!    pages touched, an uncached one is left alone (`MADV_RANDOM` stops
//!    readahead). `/proc/self/numa_maps` then reports `N<k>=` page counts per
//!    window VMA. A window is `node k` when it is fully cached and >= 99 % of
//!    its pages are on k. Docker's default seccomp profile blocks
//!    `move_pages`/`get_mempolicy`, which is why the node comes from
//!    `numa_maps` per window rather than per page.
//! 3. Gather: the serving path itself. `RowSource::mapped` maps the plane,
//!    scales are made RAM-resident (production keeps them as an anon copy),
//!    only the fully cached windows are `MappedWeights::populate`d and the
//!    mapping is marked populated, so `stage_ids_into` takes the direct copy
//!    path and never faults to disk. Row pools: rows inside node-k windows
//!    for every node present, plus `mixed` = uniform over every fully cached
//!    window (the live share). Pools are interleaved round by round to cancel
//!    drift; shapes >= 8192 rows also time `stage_ids_parallel_into` with 2
//!    workers. Major faults are counted per round and must be zero.
//!
//! Run on Super, in the builder container, after an Ember boot on
//! package-export6 left the plane pages cached:
//!
//! ```text
//! cargo run -p ember-core --release --example engram_node_gather -- \
//!     --plane-file .../engram-0-shard-0-weights.safetensors \
//!     --plane-file .../engram-1-shard-0-weights.safetensors --json out.json
//! ```
//!
//! Host/root control with pages forced onto each node (`--cpus 8-15,24-31`
//! or `taskset` pins the probe to node 1, where the cards are):
//!
//! ```text
//! numactl --membind=0 dd if=/dev/urandom of=/tmp/n0.bin bs=1M count=16384
//! numactl --membind=1 dd if=/dev/urandom of=/tmp/n1.bin bs=1M count=16384
//! taskset -c 8-15,24-31 cargo run -p ember-core --release \
//!     --example engram_node_gather -- --raw \
//!     --plane-file /tmp/n0.bin --plane-file /tmp/n1.bin --json control.json
//! ```

#[cfg(not(target_os = "linux"))]
fn main() -> std::process::ExitCode {
    eprintln!("engram_node_gather needs Linux (mincore, numa_maps, sched_setaffinity)");
    std::process::ExitCode::from(2)
}

#[cfg(target_os = "linux")]
fn main() -> std::process::ExitCode {
    probe::main()
}

#[cfg(target_os = "linux")]
mod probe {
    use std::collections::{BTreeMap, BTreeSet, HashMap};
    use std::fs::File;
    use std::io::Read;
    use std::os::fd::AsRawFd;
    use std::path::PathBuf;
    use std::process::ExitCode;
    use std::time::Instant;

    use ember_core::engram::{PlaneRef, RowSource};
    use serde_json::{json, Value};

    const WEIGHT_ROW: u64 = 256;
    const SCALE_ROW: u64 = 8;
    const LAYER: u32 = 0;
    /// Rows at which the mailbox splits a gather over 2 workers.
    const PARALLEL_MIN_ROWS: usize = 8_192;
    const WARMUP_ROUNDS: usize = 3;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

    const USAGE: &str = "\
usage: engram_node_gather --plane-file PATH [--plane-file PATH ...] [options]

  --plane-file PATH      Engram weight-plane file (repeatable, required)
  --raw                  the whole file is the plane (no safetensors header)
  --weights-offset N     plane start in the file (overrides detection)
  --weights-bytes N      plane length (default: rest of the file)
  --window-mib N         classification window (default 64)
  --rounds N             timed rounds per shape per pool (default 400)
  --shapes LIST          rows per round (default 96,192,768,1536,24576)
  --seed N               id seed (default 998)
  --cpus LIST            pin the probe to these CPUs first (e.g. 8-15,24-31)
  --json PATH            write host facts, classification and stats as JSON
  --help                 this text";

    struct Args {
        files: Vec<PathBuf>,
        raw: bool,
        weights_offset: Option<u64>,
        weights_bytes: Option<u64>,
        window_mib: u64,
        rounds: usize,
        shapes: Vec<usize>,
        seed: u64,
        cpus: Option<Vec<usize>>,
        json: Option<PathBuf>,
    }

    fn parse_u64(flag: &str, value: &str) -> Result<u64, String> {
        value
            .parse()
            .map_err(|_| format!("{flag} needs a non-negative integer, got {value:?}"))
    }

    /// Parse a kernel-style cpulist (`0-7,16-23`).
    fn parse_list(value: &str) -> Result<Vec<usize>, String> {
        let mut out = Vec::new();
        for part in value.trim().split(',').filter(|p| !p.is_empty()) {
            let bad = || format!("bad list element {part:?} in {value:?}");
            match part.split_once('-') {
                Some((a, b)) => {
                    let a: usize = a.trim().parse().map_err(|_| bad())?;
                    let b: usize = b.trim().parse().map_err(|_| bad())?;
                    if b < a {
                        return Err(bad());
                    }
                    out.extend(a..=b);
                }
                None => out.push(part.trim().parse().map_err(|_| bad())?),
            }
        }
        Ok(out)
    }

    fn parse_args() -> Result<Option<Args>, String> {
        let mut args = Args {
            files: Vec::new(),
            raw: false,
            weights_offset: None,
            weights_bytes: None,
            window_mib: 64,
            rounds: 400,
            shapes: vec![96, 192, 768, 1536, 24_576],
            seed: 998,
            cpus: None,
            json: None,
        };
        let mut it = std::env::args().skip(1);
        while let Some(flag) = it.next() {
            let mut value = |name: &str| -> Result<String, String> {
                it.next().ok_or_else(|| format!("{name} needs a value"))
            };
            match flag.as_str() {
                "--help" | "-h" => return Ok(None),
                "--plane-file" => args.files.push(PathBuf::from(value(&flag)?)),
                "--raw" => args.raw = true,
                "--weights-offset" => args.weights_offset = Some(parse_u64(&flag, &value(&flag)?)?),
                "--weights-bytes" => args.weights_bytes = Some(parse_u64(&flag, &value(&flag)?)?),
                "--window-mib" => args.window_mib = parse_u64(&flag, &value(&flag)?)?,
                "--rounds" => args.rounds = parse_u64(&flag, &value(&flag)?)? as usize,
                "--shapes" => args.shapes = parse_list(&value(&flag)?)?,
                "--seed" => args.seed = parse_u64(&flag, &value(&flag)?)?,
                "--cpus" => args.cpus = Some(parse_list(&value(&flag)?)?),
                "--json" => args.json = Some(PathBuf::from(value(&flag)?)),
                other => return Err(format!("unknown flag {other:?}")),
            }
        }
        if args.files.is_empty() {
            return Err("at least one --plane-file is required".to_string());
        }
        if args.window_mib == 0 || args.rounds == 0 {
            return Err("--window-mib and --rounds must be at least 1".to_string());
        }
        if args.shapes.is_empty() || args.shapes.contains(&0) {
            return Err("--shapes needs positive row counts".to_string());
        }
        if args.cpus.as_ref().is_some_and(Vec::is_empty) {
            return Err("--cpus needs at least one CPU".to_string());
        }
        Ok(Some(args))
    }

    pub fn main() -> ExitCode {
        let args = match parse_args() {
            Ok(Some(args)) => args,
            Ok(None) => {
                println!("{USAGE}");
                return ExitCode::SUCCESS;
            }
            Err(message) => {
                eprintln!("error: {message}\n\n{USAGE}");
                return ExitCode::from(2);
            }
        };
        match run(&args) {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("error: {error}");
                ExitCode::FAILURE
            }
        }
    }

    type Res<T> = Result<T, Box<dyn std::error::Error>>;

    fn other(message: String) -> Box<dyn std::error::Error> {
        std::io::Error::other(message).into()
    }

    // ---------------------------------------------------------------- host

    struct Host {
        /// node -> cpulist.
        nodes: BTreeMap<u32, String>,
        meminfo: BTreeMap<u32, BTreeMap<String, u64>>,
        zone_reclaim_mode: String,
        cpus_allowed: String,
        mems_allowed: String,
        probe_nodes: BTreeSet<u32>,
    }

    fn read_trim(path: &str) -> String {
        std::fs::read_to_string(path)
            .map(|s| s.trim().to_string())
            .unwrap_or_else(|_| "?".to_string())
    }

    fn pin_cpus(cpus: &[usize]) -> Res<()> {
        // SAFETY: `cpu_set_t` is a plain bitmask; all-zero is the empty set.
        let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        for &cpu in cpus {
            if cpu >= libc::CPU_SETSIZE as usize {
                return Err(other(format!("CPU {cpu} exceeds CPU_SETSIZE")));
            }
            // SAFETY: `cpu < CPU_SETSIZE`, so the bit is inside `set`.
            unsafe { libc::CPU_SET(cpu, &mut set) };
        }
        // SAFETY: `set` is a live, initialised `cpu_set_t` of the size passed;
        // pid 0 is the calling (only) thread.
        let status =
            unsafe { libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) };
        if status != 0 {
            return Err(other(format!(
                "sched_setaffinity({cpus:?}): {}",
                std::io::Error::last_os_error()
            )));
        }
        Ok(())
    }

    fn host_facts() -> Host {
        let online = parse_list(&read_trim("/sys/devices/system/node/online")).unwrap_or_default();
        let mut nodes = BTreeMap::new();
        let mut meminfo = BTreeMap::new();
        for node in online {
            let node = node as u32;
            let base = format!("/sys/devices/system/node/node{node}");
            nodes.insert(node, read_trim(&format!("{base}/cpulist")));
            let mut info = BTreeMap::new();
            for line in std::fs::read_to_string(format!("{base}/meminfo"))
                .unwrap_or_default()
                .lines()
            {
                // "Node 0 MemTotal:       65843024 kB"
                let mut words = line.split_whitespace().skip(2);
                if let (Some(key), Some(kb)) = (words.next(), words.next()) {
                    let key = key.trim_end_matches(':');
                    if ["MemTotal", "MemFree", "FilePages", "Mlocked"].contains(&key) {
                        info.insert(key.to_string(), kb.parse().unwrap_or(0));
                    }
                }
            }
            meminfo.insert(node, info);
        }
        let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        let field = |name: &str| {
            status
                .lines()
                .find_map(|l| l.strip_prefix(name))
                .map(|v| v.trim().to_string())
                .unwrap_or_else(|| "?".to_string())
        };
        let cpus_allowed = field("Cpus_allowed_list:");
        let probe_cpus = parse_list(&cpus_allowed).unwrap_or_default();
        let probe_nodes = nodes
            .iter()
            .filter(|(_, cpus)| {
                let cpus = parse_list(cpus).unwrap_or_default();
                cpus.iter().any(|c| probe_cpus.contains(c))
            })
            .map(|(&n, _)| n)
            .collect();
        Host {
            nodes,
            meminfo,
            zone_reclaim_mode: read_trim("/proc/sys/vm/zone_reclaim_mode"),
            cpus_allowed,
            mems_allowed: field("Mems_allowed_list:"),
            probe_nodes,
        }
    }

    fn print_host(host: &Host) {
        println!("== host");
        for (node, cpus) in &host.nodes {
            let info = &host.meminfo[node];
            let gib = |k: &str| info.get(k).copied().unwrap_or(0) as f64 * 1024.0 / GIB;
            println!(
                "node{node}: cpus {}  MemTotal {:.1} GiB  MemFree {:.1} GiB  FilePages {:.1} GiB  \
                 Mlocked {:.2} GiB",
                cpus,
                gib("MemTotal"),
                gib("MemFree"),
                gib("FilePages"),
                gib("Mlocked")
            );
        }
        println!("zone_reclaim_mode: {}", host.zone_reclaim_mode);
        println!(
            "probe: Cpus_allowed_list {}  Mems_allowed_list {}  -> CPUs on node(s) {:?}",
            host.cpus_allowed, host.mems_allowed, host.probe_nodes
        );
        if host.probe_nodes.len() > 1 {
            println!(
                "note: probe CPUs span several nodes; pin with --cpus for a clean local/remote split"
            );
        }
    }

    // ------------------------------------------------------- classification

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Class {
        Node(u32),
        /// Fully cached, no node holds >= 99 % of it.
        Mixed,
        /// Some pages cached.
        Partial,
        /// No page cached.
        Cold,
    }

    impl Class {
        fn label(self) -> String {
            match self {
                Class::Node(n) => format!("node{n}"),
                Class::Mixed => "mixed".to_string(),
                Class::Partial => "partial".to_string(),
                Class::Cold => "cold".to_string(),
            }
        }
    }

    struct Window {
        /// File offset (page aligned) and length.
        offset: u64,
        len: u64,
        pages: u64,
        resident: u64,
        /// node -> bytes `numa_maps` reports mapped there.
        node_bytes: BTreeMap<u32, u64>,
        class: Class,
    }

    struct FilePlan {
        path: PathBuf,
        file_len: u64,
        start: u64,
        plane_bytes: u64,
        window: u64,
        window_note: Option<String>,
        windows: Vec<Window>,
    }

    fn page_size() -> u64 {
        // SAFETY: `sysconf` reads a process constant.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        u64::try_from(page).unwrap_or(4096).max(1)
    }

    /// Where the plane starts: after a safetensors header if the file has
    /// one (8-byte LE length, then `{`), else at 0.
    fn detect_start(file: &mut File, file_len: u64) -> u64 {
        let mut head = [0u8; 9];
        if file_len < 9 || file.read_exact(&mut head).is_err() {
            return 0;
        }
        let header = u64::from_le_bytes(head[..8].try_into().unwrap_or([0; 8]));
        if head[8] == b'{' && header < 100 << 20 && 8 + header <= file_len {
            8 + header
        } else {
            0
        }
    }

    fn map_count() -> u64 {
        std::fs::read_to_string("/proc/self/maps")
            .map(|s| s.lines().count() as u64)
            .unwrap_or(0)
    }

    /// Map one file in windows, learn residency and node of every window,
    /// unmap again. Reads no uncached page and moves nothing.
    fn classify(args: &Args, path: &PathBuf) -> Res<FilePlan> {
        let mut file = File::open(path)?;
        let file_len = file.metadata()?.len();
        let start = match args.weights_offset {
            Some(offset) => offset,
            None if args.raw => 0,
            None => detect_start(&mut file, file_len),
        };
        if start >= file_len {
            return Err(other(format!(
                "{}: plane start {start} is past the {file_len} B file",
                path.display()
            )));
        }
        let available = file_len - start;
        let plane_bytes = args.weights_bytes.unwrap_or(available).min(available);
        let plane_bytes = plane_bytes / WEIGHT_ROW * WEIGHT_ROW;
        if plane_bytes == 0 {
            return Err(other(format!(
                "{}: plane holds no 256 B row",
                path.display()
            )));
        }
        let page = page_size();
        let lo = start / page * page;
        let hi = (start + plane_bytes).div_ceil(page) * page;
        let mut window = (args.window_mib << 20).div_ceil(page) * page;
        let mut window_note = None;
        let max_maps: u64 = read_trim("/proc/sys/vm/max_map_count")
            .parse()
            .unwrap_or(65_530);
        let used = map_count();
        while used + 2 * (hi - lo).div_ceil(window) + 1024 > max_maps {
            window *= 2;
            window_note = Some(format!(
                "vm.max_map_count {max_maps} ({used} in use): window enlarged to {} MiB",
                window >> 20
            ));
        }
        let count = (hi - lo).div_ceil(window);
        let stride = window + page;
        let reserve = usize::try_from(count * stride + page)?;
        // SAFETY: an anonymous PROT_NONE reservation at a kernel-chosen
        // address; nothing aliases it.
        let base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                reserve,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                -1,
                0,
            )
        };
        if base == libc::MAP_FAILED {
            return Err(other(format!(
                "reserve {reserve} B: {}",
                std::io::Error::last_os_error()
            )));
        }
        let base = base as usize;
        let result = map_windows(&file, base, lo, hi, window, stride, page);
        // SAFETY: `base..base+reserve` is the reservation made above; the
        // windows inside it were MAP_FIXED over it and nothing references
        // them past `map_windows`.
        unsafe { libc::munmap(base as *mut libc::c_void, reserve) };
        Ok(FilePlan {
            path: path.clone(),
            file_len,
            start,
            plane_bytes,
            window,
            window_note,
            windows: result?,
        })
    }

    fn map_windows(
        file: &File,
        base: usize,
        lo: u64,
        hi: u64,
        window: u64,
        stride: u64,
        page: u64,
    ) -> Res<Vec<Window>> {
        let count = (hi - lo).div_ceil(window);
        let mut windows = Vec::with_capacity(count as usize);
        let mut by_addr = HashMap::new();
        let mut vec = vec![0u8; (window / page) as usize];
        for i in 0..count {
            let offset = lo + i * window;
            let len = window.min(hi - offset);
            let addr = base + (page + i * stride) as usize;
            // SAFETY: `addr..addr+len` lies inside the PROT_NONE reservation
            // (`page + i*stride + len <= count*stride + page`), so MAP_FIXED
            // replaces only memory this function owns.
            let mapped = unsafe {
                libc::mmap(
                    addr as *mut libc::c_void,
                    len as usize,
                    libc::PROT_READ,
                    libc::MAP_PRIVATE | libc::MAP_FIXED,
                    file.as_raw_fd(),
                    offset as libc::off_t,
                )
            };
            if mapped == libc::MAP_FAILED {
                return Err(other(format!(
                    "map window at {offset}: {}",
                    std::io::Error::last_os_error()
                )));
            }
            let pages = len / page;
            // SAFETY: the window mapping above covers `addr..addr+len`;
            // MADV_RANDOM only changes readahead policy.
            unsafe { libc::madvise(mapped, len as usize, libc::MADV_RANDOM) };
            // SAFETY: page-aligned live mapping of `len` bytes; `vec` holds
            // `window/page >= pages` bytes.
            let status = unsafe { libc::mincore(mapped, len as usize, vec.as_mut_ptr()) };
            if status != 0 {
                return Err(other(format!(
                    "mincore: {}",
                    std::io::Error::last_os_error()
                )));
            }
            let resident = vec[..pages as usize]
                .iter()
                .filter(|b| **b & 1 != 0)
                .count() as u64;
            if resident == pages {
                // SAFETY: as above; POPULATE_READ installs entries for pages
                // the page cache already holds.
                let status =
                    unsafe { libc::madvise(mapped, len as usize, libc::MADV_POPULATE_READ) };
                if status != 0 {
                    touch_pages(addr, page, (0..pages).collect::<Vec<_>>().as_slice());
                }
            } else if resident > 0 {
                let cached: Vec<u64> = (0..pages).filter(|&p| vec[p as usize] & 1 != 0).collect();
                touch_pages(addr, page, &cached);
            }
            by_addr.insert(addr, windows.len());
            windows.push(Window {
                offset,
                len,
                pages,
                resident,
                node_bytes: BTreeMap::new(),
                class: Class::Cold,
            });
        }
        for line in std::fs::read_to_string("/proc/self/numa_maps")?.lines() {
            let mut words = line.split_whitespace();
            let Some(addr) = words.next().and_then(|a| usize::from_str_radix(a, 16).ok()) else {
                continue;
            };
            let Some(&index) = by_addr.get(&addr) else {
                continue;
            };
            let mut page_kb = page / 1024;
            let mut counts = Vec::new();
            for word in words {
                if let Some(kb) = word.strip_prefix("kernelpagesize_kB=") {
                    page_kb = kb.parse().unwrap_or(page_kb);
                } else if let Some((node, n)) = word
                    .strip_prefix('N')
                    .and_then(|w| w.split_once('='))
                    .and_then(|(k, v)| Some((k.parse::<u32>().ok()?, v.parse::<u64>().ok()?)))
                {
                    counts.push((node, n));
                }
            }
            let window = &mut windows[index];
            for (node, n) in counts {
                *window.node_bytes.entry(node).or_default() += n * page_kb * 1024;
            }
        }
        for window in &mut windows {
            window.class = if window.resident == window.pages {
                window
                    .node_bytes
                    .iter()
                    .find(|(_, &bytes)| bytes * 100 >= window.len * 99)
                    .map_or(Class::Mixed, |(&node, _)| Class::Node(node))
            } else if window.resident > 0 {
                Class::Partial
            } else {
                Class::Cold
            };
        }
        Ok(windows)
    }

    /// Read one byte of each listed (cached) page so its entry is installed.
    fn touch_pages(addr: usize, page: u64, pages: &[u64]) {
        for &p in pages {
            // SAFETY: `p < pages-in-window`, so the byte is inside the live,
            // readable window mapping; only cached pages are listed.
            let byte =
                unsafe { std::ptr::read_volatile((addr + (p * page) as usize) as *const u8) };
            std::hint::black_box(byte);
        }
    }

    fn print_plan(plan: &FilePlan) -> Value {
        println!("\n== file {}", plan.path.display());
        println!(
            "plane: start {} B, {:.2} GiB ({} rows), window {} MiB",
            plan.start,
            plan.plane_bytes as f64 / GIB,
            plan.plane_bytes / WEIGHT_ROW,
            plan.window >> 20
        );
        if let Some(note) = &plan.window_note {
            println!("note: {note}");
        }
        let mut per_node: BTreeMap<u32, u64> = BTreeMap::new();
        let mut per_class: BTreeMap<String, (u64, u64)> = BTreeMap::new();
        let mut cached = 0u64;
        for w in &plan.windows {
            for (&node, &bytes) in &w.node_bytes {
                *per_node.entry(node).or_default() += bytes;
            }
            let entry = per_class.entry(w.class.label()).or_default();
            entry.0 += 1;
            entry.1 += w.len;
            cached += w.resident * page_size();
        }
        println!(
            "cached (mincore): {:.2} GiB of {:.2} GiB",
            cached as f64 / GIB,
            plan.windows.iter().map(|w| w.len).sum::<u64>() as f64 / GIB
        );
        for (node, bytes) in &per_node {
            println!("  node{node}: {:.2} GiB mapped", *bytes as f64 / GIB);
        }
        for (class, (count, bytes)) in &per_class {
            println!(
                "  {class:>8}: {count} window(s), {:.2} GiB",
                *bytes as f64 / GIB
            );
        }
        json!({
            "path": plan.path.display().to_string(),
            "file_bytes": plan.file_len,
            "plane_start": plan.start,
            "plane_bytes": plan.plane_bytes,
            "window_bytes": plan.window,
            "window_note": plan.window_note,
            "cached_bytes": cached,
            "node_bytes": per_node.iter().map(|(k, v)| (format!("node{k}"), *v)).collect::<BTreeMap<_, _>>(),
            "classes": per_class.iter().map(|(k, (c, b))| (k.clone(), json!({"windows": c, "bytes": b}))).collect::<BTreeMap<_, _>>(),
        })
    }

    // --------------------------------------------------------------- gather

    /// Row ranges a pool draws from, with cumulative sizes for sampling.
    struct Pool {
        label: String,
        node: Option<u32>,
        ranges: Vec<(u64, u64)>,
        ends: Vec<u64>,
    }

    impl Pool {
        fn new(label: String, node: Option<u32>, ranges: Vec<(u64, u64)>) -> Self {
            let mut total = 0;
            let ends = ranges
                .iter()
                .map(|(a, b)| {
                    total += b - a;
                    total
                })
                .collect();
            Pool {
                label,
                node,
                ranges,
                ends,
            }
        }

        fn rows(&self) -> u64 {
            self.ends.last().copied().unwrap_or(0)
        }

        fn fill(&self, ids: &mut [i64], state: &mut u64) {
            let total = self.rows();
            for id in ids {
                let pick = xorshift64(state) % total;
                let index = self.ends.partition_point(|&end| end <= pick);
                let before = if index == 0 { 0 } else { self.ends[index - 1] };
                *id = (self.ranges[index].0 + pick - before) as i64;
            }
        }
    }

    fn xorshift64(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    /// Rows whose whole 256 B lies inside window `w`.
    fn window_rows(plan: &FilePlan, w: &Window) -> Option<(u64, u64)> {
        let a = w.offset.max(plan.start);
        let b = (w.offset + w.len).min(plan.start + plan.plane_bytes);
        let first = (a - plan.start).div_ceil(WEIGHT_ROW);
        let last = b.saturating_sub(plan.start) / WEIGHT_ROW;
        (b > a && last > first).then_some((first, last))
    }

    struct Arm {
        label: String,
        pool: usize,
        parallel: bool,
        nanos: Vec<u64>,
        faults: u64,
    }

    struct Stats {
        p50: f64,
        p90: f64,
        mean: f64,
    }

    fn stats(nanos: &[u64]) -> Stats {
        let mut sorted = nanos.to_vec();
        sorted.sort_unstable();
        let at = |q: usize| sorted[(sorted.len() - 1) * q / 100] as f64 / 1e3;
        Stats {
            p50: at(50),
            p90: at(90),
            mean: sorted.iter().sum::<u64>() as f64 / sorted.len() as f64 / 1e3,
        }
    }

    fn gather(args: &Args, host: &Host, plan: &FilePlan, file_index: u64) -> Res<Value> {
        let rows = plan.plane_bytes / WEIGHT_ROW;
        let resident: Vec<&Window> = plan
            .windows
            .iter()
            .filter(|w| w.resident == w.pages)
            .collect();
        let mut by_node: BTreeMap<u32, Vec<(u64, u64)>> = BTreeMap::new();
        let mut all = Vec::new();
        for w in &resident {
            let Some(range) = window_rows(plan, w) else {
                continue;
            };
            all.push(range);
            if let Class::Node(node) = w.class {
                by_node.entry(node).or_default().push(range);
            }
        }
        if all.is_empty() {
            println!("no fully cached window: nothing to gather from");
            return Ok(json!({"skipped": "no fully cached window"}));
        }
        let mut pools: Vec<Pool> = by_node
            .into_iter()
            .map(|(node, ranges)| Pool::new(format!("node{node}"), Some(node), ranges))
            .collect();
        let mut skipped = Vec::new();
        for node in host.nodes.keys() {
            if !pools.iter().any(|p| p.node == Some(*node)) {
                println!("node{node}: no fully cached window on this node; pool skipped");
                skipped.push(format!("node{node}"));
            }
        }
        if pools.len() < 2 {
            println!(
                "note: {} online node(s), {} with pure windows: no cross-node ratio possible",
                host.nodes.len(),
                pools.len()
            );
        }
        pools.push(Pool::new("mixed".to_string(), None, all));
        for pool in &pools {
            println!(
                "pool {:>6}: {:.2} GiB of rows{}",
                pool.label,
                (pool.rows() * WEIGHT_ROW) as f64 / GIB,
                match pool.node {
                    Some(n) if host.probe_nodes.contains(&n) && host.probe_nodes.len() == 1 =>
                        " (local to probe CPUs)",
                    Some(_) if host.probe_nodes.len() == 1 => " (remote to probe CPUs)",
                    _ => "",
                }
            );
        }

        // Scales: production keeps them as an anon copy. Copy them from the
        // longest fully cached run so making them resident reads no disk.
        let scale_bytes = rows * SCALE_ROW;
        let mut best = (plan.start, 0u64);
        let mut run = (0u64, 0u64);
        for w in &plan.windows {
            if w.resident == w.pages {
                if run.1 == 0 || run.0 + run.1 != w.offset {
                    run = (w.offset, 0);
                }
                run.1 += w.len;
                if run.1 > best.1 {
                    best = run;
                }
            } else {
                run = (0, 0);
            }
        }
        let scale_offset = if best.1 >= scale_bytes && best.0 + scale_bytes <= plan.file_len {
            best.0
        } else {
            println!(
                "note: no cached run of {:.2} GiB for the scales copy; it may read from disk",
                scale_bytes as f64 / GIB
            );
            plan.start.min(plan.file_len - scale_bytes)
        };
        let file = File::open(&plan.path)?;
        // SAFETY: plain advisory call on an open descriptor.
        unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM) };
        let mut source = RowSource::mapped(
            LAYER,
            rows,
            WEIGHT_ROW,
            SCALE_ROW,
            PlaneRef {
                offset: plan.start,
                bytes: plan.plane_bytes,
            },
            PlaneRef {
                offset: scale_offset,
                bytes: scale_bytes,
            },
            file,
        )?;
        source.make_scales_resident()?;
        let mapped = source
            .mapped_weights()
            .ok_or_else(|| other("weight plane is not mapped".to_string()))?;
        let populate_started = Instant::now();
        let mut populated = 0u64;
        for w in &resident {
            let a = w.offset.max(plan.start);
            let b = (w.offset + w.len).min(plan.start + plan.plane_bytes);
            if b > a {
                mapped.populate(a - plan.start, b - a)?;
                populated += b - a;
            }
        }
        mapped.mark_populated();
        println!(
            "populated {:.2} GiB of cached windows in {:.2} s; mapping marked populated",
            populated as f64 / GIB,
            populate_started.elapsed().as_secs_f64()
        );

        let reference = match host.probe_nodes.iter().collect::<Vec<_>>().as_slice() {
            [only] if pools.iter().any(|p| p.node == Some(**only)) => Some(**only),
            _ => pools.iter().filter_map(|p| p.node).max(),
        };
        let stop = || false;
        let mut shapes_json = Vec::new();
        for &shape in &args.shapes {
            let mut arms = Vec::new();
            for parallel in [false, true] {
                if parallel && shape < PARALLEL_MIN_ROWS {
                    continue;
                }
                for (index, pool) in pools.iter().enumerate() {
                    arms.push(Arm {
                        label: if parallel {
                            format!("{}-par2", pool.label)
                        } else {
                            pool.label.clone()
                        },
                        pool: index,
                        parallel,
                        nanos: Vec::with_capacity(args.rounds),
                        faults: 0,
                    });
                }
            }
            let mut weights = vec![1u8; shape * WEIGHT_ROW as usize];
            let mut scales = vec![1u8; shape * SCALE_ROW as usize];
            let mut ids = vec![0i64; shape];
            let mut seeds: Vec<u64> = (0..arms.len() as u64)
                .map(|arm| {
                    (args.seed ^ (file_index << 56) ^ ((shape as u64) << 16) ^ (arm << 8))
                        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        | 1
                })
                .collect();
            for round in 0..WARMUP_ROUNDS + args.rounds {
                for (arm, state) in arms.iter_mut().zip(seeds.iter_mut()) {
                    pools[arm.pool].fill(&mut ids, state);
                    let faults_before = source.stats.major_faults;
                    let thread_before = thread_major_faults();
                    let started = Instant::now();
                    if arm.parallel {
                        source.stage_ids_parallel_into(
                            &ids,
                            &mut weights,
                            &mut scales,
                            2,
                            &stop,
                        )?;
                    } else {
                        source.stage_ids_into(&ids, &mut weights, &mut scales, &stop)?;
                    }
                    let nanos = started.elapsed().as_nanos() as u64;
                    let faults = (source.stats.major_faults - faults_before)
                        .max(thread_major_faults() - thread_before);
                    if round >= WARMUP_ROUNDS {
                        arm.nanos.push(nanos);
                    }
                    arm.faults += faults;
                }
            }
            std::hint::black_box((&weights, &scales));
            shapes_json.push(report_shape(shape, &arms, &pools, reference));
        }
        Ok(json!({
            "rows": rows,
            "scales_offset": scale_offset,
            "populated_bytes": populated,
            "pools": pools.iter().map(|p| json!({"pool": p.label, "rows": p.rows()})).collect::<Vec<_>>(),
            "reference_node": reference,
            "skipped_pools": skipped,
            "shapes": shapes_json,
        }))
    }

    fn report_shape(shape: usize, arms: &[Arm], pools: &[Pool], reference: Option<u32>) -> Value {
        println!("\n-- shape {shape} rows/round");
        println!(
            "{:>12} {:>6} {:>10} {:>10} {:>10} {:>8} {:>6}",
            "pool", "rounds", "p50 us", "p90 us", "mean us", "ns/row", "majflt"
        );
        let mut rows_json = Vec::new();
        let mut by_label = HashMap::new();
        for arm in arms {
            let s = stats(&arm.nanos);
            let ns_row = s.mean * 1e3 / shape as f64;
            println!(
                "{:>12} {:>6} {:>10.1} {:>10.1} {:>10.1} {:>8.2} {:>6}",
                arm.label,
                arm.nanos.len(),
                s.p50,
                s.p90,
                s.mean,
                ns_row,
                arm.faults
            );
            if arm.faults != 0 {
                println!("  WARNING: {} major fault(s) in {}", arm.faults, arm.label);
            }
            rows_json.push(json!({
                "pool": arm.label, "parallel": arm.parallel, "rounds": arm.nanos.len(),
                "p50_us": s.p50, "p90_us": s.p90, "mean_us": s.mean, "ns_per_row": ns_row,
                "major_faults": arm.faults,
            }));
            by_label.insert(arm.label.clone(), s);
        }
        let mut ratios = Vec::new();
        if let Some(reference) = reference {
            for suffix in ["", "-par2"] {
                let base = format!("node{reference}{suffix}");
                let Some(denominator) = by_label.get(&base) else {
                    continue;
                };
                for pool in pools.iter().filter(|p| p.node != Some(reference)) {
                    let label = format!("{}{suffix}", pool.label);
                    if let Some(numerator) = by_label.get(&label) {
                        let p50 = numerator.p50 / denominator.p50;
                        let mean = numerator.mean / denominator.mean;
                        println!("  ratio {label}/{base}: p50 {p50:.3}  mean {mean:.3}");
                        ratios.push(
                            json!({"ratio": format!("{label}/{base}"), "p50": p50, "mean": mean}),
                        );
                    }
                }
            }
        }
        json!({"rows_per_round": shape, "arms": rows_json, "ratios": ratios})
    }

    /// The calling thread's major page faults (`RUSAGE_THREAD` `ru_majflt`).
    fn thread_major_faults() -> u64 {
        let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
        // SAFETY: `getrusage` writes one `rusage` into the live `usage`.
        let status = unsafe { libc::getrusage(libc::RUSAGE_THREAD, usage.as_mut_ptr()) };
        if status != 0 {
            return 0;
        }
        // SAFETY: `getrusage` returned 0, so it initialised the struct.
        let usage = unsafe { usage.assume_init() };
        u64::try_from(usage.ru_majflt).unwrap_or(0)
    }

    // ------------------------------------------------------------------ run

    fn run(args: &Args) -> Res<()> {
        if let Some(cpus) = &args.cpus {
            pin_cpus(cpus)?;
        }
        let host = host_facts();
        print_host(&host);
        let mut files_json = Vec::new();
        for (index, path) in args.files.iter().enumerate() {
            let plan = classify(args, path)?;
            let classification = print_plan(&plan);
            let gathered = gather(args, &host, &plan, index as u64)?;
            files_json.push(json!({"classification": classification, "gather": gathered}));
        }
        if let Some(path) = &args.json {
            let doc = json!({
                "issue": "david/ember#998",
                "host": {
                    "nodes": host.nodes.iter().map(|(n, cpus)| json!({
                        "node": n, "cpus": cpus, "meminfo_kb": host.meminfo[n],
                    })).collect::<Vec<_>>(),
                    "zone_reclaim_mode": host.zone_reclaim_mode,
                    "cpus_allowed": host.cpus_allowed,
                    "mems_allowed": host.mems_allowed,
                    "probe_nodes": host.probe_nodes,
                },
                "args": {
                    "window_mib": args.window_mib, "rounds": args.rounds,
                    "shapes": args.shapes, "seed": args.seed,
                },
                "files": files_json,
            });
            std::fs::write(path, serde_json::to_string_pretty(&doc)?)?;
            println!("\nwrote {}", path.display());
        }
        Ok(())
    }
}
