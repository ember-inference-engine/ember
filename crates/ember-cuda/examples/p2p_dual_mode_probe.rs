//! Four-GPU PCIe P2P topology & DSV4.1 dual-mode flip-pause probe (Refs #998).
//!
//! Exercises the exact `ember-cuda` VMM allocation (`reserve` + `map_at` +
//! `set_access`), peer enablement (`can_access_peer` + `enable_peer_access`),
//! and `cuMemcpyPeerAsync` (`Cuda::copy_peer_async`) path used by dual-mode
//! `Wide -> Narrow` state mirroring (`docs/1186-one-package-dual-mode.md` §3).
//!
//! Requires no signed package export (~160 MiB VRAM/GPU).
//!
//! Usage:
//!   cargo run --locked --release --features cuda -p ember-cuda \
//!     --example p2p_dual_mode_probe -- --gpus 0,1,2,3

use anyhow::{bail, Context, Result};
use ember_cuda::{Cuda, Pinned};
use std::sync::{Arc, Barrier, Mutex};
use std::time::Instant;

/// DSV4.1 continuation state row size (`0x2e7200` B, docs/1186 §3).
const STATE_ROW_BYTES: usize = 3_043_840;
/// DSV4.1 single-head MLA KV page bytes across 8 planes (`113,920 B/page`).
const MLA_PLANES: usize = 8;
const KV_PLANE_PAGE_BYTES: usize = 14_240;
const KV_PAGE_BYTES: usize = MLA_PLANES * KV_PLANE_PAGE_BYTES;
/// Maximum slots per rank exercised (covers C16 = 4 owner slots/rank).
const MAX_SLOTS_PER_RANK: usize = 4;
/// Maximum contiguous pages exercised per plane (256 pages = 32,768 tokens).
const MAX_PAGES_PER_PLANE: usize = 256;

#[derive(Clone, Debug)]
struct RankArena {
    rank: usize,
    device: i32,
    name: String,
    pci_bus_id: String,
    cc_major: i32,
    cc_minor: i32,
    ctx_handle: u64,
    src_state_va: u64,
    src_kv_planes: [u64; MLA_PLANES],
    can_access: Vec<bool>,
    peer_enabled: Vec<bool>,
}

type VerifyEntry = (usize, usize, bool, String);

#[derive(Clone, Debug)]
struct LatencyStats {
    min_us: f64,
    median_us: f64,
    p95_us: f64,
    bytes: usize,
    median_gb_s: f64,
}

impl LatencyStats {
    fn from_samples(mut samples_us: Vec<f64>, bytes: usize) -> Self {
        samples_us.sort_by(|a, b| a.total_cmp(b));
        let n = samples_us.len();
        let min_us = samples_us.first().copied().unwrap_or(0.0);
        let median_us = if n == 0 {
            0.0
        } else if n % 2 == 1 {
            samples_us[n / 2]
        } else {
            0.5 * (samples_us[n / 2 - 1] + samples_us[n / 2])
        };
        let p95_idx = ((n.saturating_mul(95)) / 100).min(n.saturating_sub(1));
        let p95_us = samples_us.get(p95_idx).copied().unwrap_or(0.0);
        let median_gb_s = if median_us > 0.0 {
            (bytes as f64) / (median_us * 1_000.0)
        } else {
            0.0
        };
        Self {
            min_us,
            median_us,
            p95_us,
            bytes,
            median_gb_s,
        }
    }
}

fn parse_gpus(args: &[String]) -> Result<(Vec<i32>, usize, usize)> {
    let mut gpus: Option<Vec<i32>> = None;
    let mut iters: usize = 25;
    let mut warmup: usize = 5;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--gpus" => {
                i += 1;
                let raw = args.get(i).context("--gpus requires a comma list")?;
                let parsed: Vec<i32> = raw
                    .split(',')
                    .map(|s| s.trim().parse::<i32>().context("invalid GPU ordinal"))
                    .collect::<Result<_>>()?;
                gpus = Some(parsed);
            }
            "--iters" => {
                i += 1;
                iters = args
                    .get(i)
                    .context("--iters requires an integer")?
                    .parse()
                    .context("invalid --iters")?;
            }
            "--warmup" => {
                i += 1;
                warmup = args
                    .get(i)
                    .context("--warmup requires an integer")?
                    .parse()
                    .context("invalid --warmup")?;
            }
            "--help" | "-h" => {
                println!("Usage: p2p_dual_mode_probe [--gpus 0,1,2,3] [--iters 25] [--warmup 5]");
                std::process::exit(0);
            }
            other => bail!("unknown argument: {other}"),
        }
        i += 1;
    }
    let gpus = gpus.unwrap_or_else(|| vec![0, 1, 2, 3]);
    if gpus.len() < 2 {
        bail!("probe requires at least 2 GPUs, got {}", gpus.len());
    }
    if iters == 0 {
        bail!("--iters must be >= 1");
    }
    Ok((gpus, iters, warmup))
}

fn fill_pattern(buf: &mut [u8], tag: u64) {
    let mut state = tag.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A_1234_5678;
    for chunk in buf.chunks_exact_mut(8) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        chunk.copy_from_slice(&state.to_le_bytes());
    }
    let rem = buf.len() % 8;
    if rem > 0 {
        let start = buf.len() - rem;
        for (k, b) in buf[start..].iter_mut().enumerate() {
            *b = ((state >> (k * 8)) & 0xff) as u8;
        }
    }
}

fn alloc_vmm(cuda: &Cuda, bytes: usize) -> Result<u64> {
    let gran = cuda.granularity()? as u64;
    let rounded = (bytes as u64).div_ceil(gran) * gran;
    let va = cuda.reserve(rounded, 0)?;
    let _handle = cuda.map_at(va, rounded)?;
    Ok(va)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let (gpus, iters, warmup) = parse_gpus(&args)?;
    let world = gpus.len();

    assert_eq!(KV_PAGE_BYTES, 113_920);

    let barrier = Arc::new(Barrier::new(world));
    let ctx_table: Arc<Mutex<Vec<u64>>> = Arc::new(Mutex::new(vec![0; world]));
    let arena_table: Arc<Mutex<Vec<Option<RankArena>>>> = Arc::new(Mutex::new(vec![None; world]));
    let verify_results: Arc<Mutex<Vec<VerifyEntry>>> = Arc::new(Mutex::new(Vec::new()));
    let pairwise_state: Arc<Mutex<Vec<(usize, usize, LatencyStats)>>> =
        Arc::new(Mutex::new(Vec::new()));
    let pairwise_kv64: Arc<Mutex<Vec<(usize, usize, LatencyStats)>>> =
        Arc::new(Mutex::new(Vec::new()));
    let fanout_results: Arc<Mutex<Vec<(String, LatencyStats)>>> = Arc::new(Mutex::new(Vec::new()));
    let bounce_results: Arc<Mutex<Vec<(String, LatencyStats)>>> = Arc::new(Mutex::new(Vec::new()));
    let host_bounce_slots: Arc<Mutex<Vec<Vec<u8>>>> =
        Arc::new(Mutex::new(vec![vec![0u8; STATE_ROW_BYTES]; world]));

    let mut handles = Vec::with_capacity(world);
    for (rank, &dev) in gpus.iter().enumerate() {
        let gpus = gpus.clone();
        let barrier = Arc::clone(&barrier);
        let ctx_table = Arc::clone(&ctx_table);
        let arena_table = Arc::clone(&arena_table);
        let verify_results = Arc::clone(&verify_results);
        let pairwise_state = Arc::clone(&pairwise_state);
        let pairwise_kv64 = Arc::clone(&pairwise_kv64);
        let fanout_results = Arc::clone(&fanout_results);
        let bounce_results = Arc::clone(&bounce_results);
        let host_bounce_slots = Arc::clone(&host_bounce_slots);

        handles.push(std::thread::spawn(move || -> Result<()> {
            let mut cuda =
                Cuda::new(dev).with_context(|| format!("rank {rank} opening GPU {dev}"))?;
            let info = cuda.info()?;
            let pci_bus_id = Cuda::pci_bus_id(dev).unwrap_or_else(|_| "unknown".to_string());

            let mut can_access = vec![false; world];
            let mut accessible_devs = Vec::new();
            for (peer_rank, &peer_dev) in gpus.iter().enumerate() {
                if peer_rank == rank {
                    can_access[peer_rank] = true;
                    continue;
                }
                let ok = cuda.can_access_peer(peer_dev).unwrap_or(false);
                can_access[peer_rank] = ok;
                if ok {
                    accessible_devs.push(peer_dev);
                }
            }
            cuda.set_peer_devices(accessible_devs);

            let ctx_handle = cuda.context_handle();
            ctx_table.lock().unwrap()[rank] = ctx_handle;
            barrier.wait();

            let all_ctxs = ctx_table.lock().unwrap().clone();
            let mut peer_enabled = vec![false; world];
            for peer_rank in 0..world {
                if peer_rank == rank {
                    peer_enabled[peer_rank] = true;
                    continue;
                }
                if can_access[peer_rank] {
                    peer_enabled[peer_rank] = cuda.enable_peer_access(all_ctxs[peer_rank]).is_ok();
                }
            }

            // Allocate VMM state rows (MAX_SLOTS_PER_RANK source + world*MAX_SLOTS dst)
            // and 8 MLA KV planes (MAX_PAGES_PER_PLANE src + dst).
            let src_state_bytes = MAX_SLOTS_PER_RANK * STATE_ROW_BYTES;
            let dst_state_bytes = world * MAX_SLOTS_PER_RANK * STATE_ROW_BYTES;
            let src_state_va = alloc_vmm(&cuda, src_state_bytes)?;
            let dst_state_va = alloc_vmm(&cuda, dst_state_bytes)?;

            let src_plane_bytes = MAX_PAGES_PER_PLANE * KV_PLANE_PAGE_BYTES;
            let dst_plane_bytes = (world * 64).max(MAX_PAGES_PER_PLANE) * KV_PLANE_PAGE_BYTES;
            let mut src_kv_planes = [0u64; MLA_PLANES];
            let mut dst_kv_planes = [0u64; MLA_PLANES];
            for p in 0..MLA_PLANES {
                src_kv_planes[p] = alloc_vmm(&cuda, src_plane_bytes)?;
                dst_kv_planes[p] = alloc_vmm(&cuda, dst_plane_bytes)?;
            }

            // Seed deterministic source patterns on each rank.
            let mut row_buf = vec![0u8; STATE_ROW_BYTES];
            for slot in 0..MAX_SLOTS_PER_RANK {
                fill_pattern(&mut row_buf, ((rank as u64) << 16) | (slot as u64) | 1);
                cuda.copy_htod(src_state_va + (slot * STATE_ROW_BYTES) as u64, &row_buf)?;
            }
            let mut plane_seed = vec![0u8; 16 * KV_PLANE_PAGE_BYTES];
            for (p, &va) in src_kv_planes.iter().enumerate() {
                fill_pattern(
                    &mut plane_seed,
                    ((rank as u64) << 24) | ((p as u64) << 8) | 0x55,
                );
                cuda.copy_htod(va, &plane_seed)?;
            }

            // One non-blocking stream per peer for concurrent fan-out pulls.
            let mut peer_streams = Vec::with_capacity(world);
            for _ in 0..world {
                peer_streams.push(cuda.stream_create()?);
            }

            arena_table.lock().unwrap()[rank] = Some(RankArena {
                rank,
                device: dev,
                name: info.name,
                pci_bus_id,
                cc_major: info.cc_major,
                cc_minor: info.cc_minor,
                ctx_handle,
                src_state_va,
                src_kv_planes,
                can_access: can_access.clone(),
                peer_enabled: peer_enabled.clone(),
            });
            barrier.wait();

            let arenas: Vec<RankArena> = arena_table
                .lock()
                .unwrap()
                .iter()
                .map(|a| a.clone().unwrap())
                .collect();

            // 1. Bit-exactness check across all accessible (src -> dst=rank) pairs.
            let mut verify_row = vec![0u8; STATE_ROW_BYTES];
            let mut expected_row = vec![0u8; STATE_ROW_BYTES];
            let mut verify_plane = vec![0u8; 16 * KV_PLANE_PAGE_BYTES];
            let mut expected_plane = vec![0u8; 16 * KV_PLANE_PAGE_BYTES];
            for (src_rank, src) in arenas.iter().enumerate() {
                if src_rank == rank {
                    continue;
                }
                if !peer_enabled[src_rank] {
                    verify_results.lock().unwrap().push((
                        src_rank,
                        rank,
                        false,
                        "peer access unavailable".to_string(),
                    ));
                    continue;
                }
                let dst_slot_va = dst_state_va + (src_rank * STATE_ROW_BYTES) as u64;
                cuda.copy_peer_async(
                    peer_streams[src_rank],
                    dst_slot_va,
                    ctx_handle,
                    src.src_state_va,
                    src.ctx_handle,
                    STATE_ROW_BYTES,
                )?;
                for (&dst_p, &src_p) in dst_kv_planes.iter().zip(src.src_kv_planes.iter()) {
                    cuda.copy_peer_async(
                        peer_streams[src_rank],
                        dst_p,
                        ctx_handle,
                        src_p,
                        src.ctx_handle,
                        16 * KV_PLANE_PAGE_BYTES,
                    )?;
                }
                cuda.stream_sync(peer_streams[src_rank])?;

                cuda.copy_dtoh(&mut verify_row, dst_slot_va)?;
                fill_pattern(&mut expected_row, ((src_rank as u64) << 16) | 1);
                let mut ok = verify_row == expected_row;
                let mut detail = if ok {
                    "state+8x16pg bit-exact".to_string()
                } else {
                    "state row mismatch".to_string()
                };
                if ok {
                    for (p, &dst_va) in dst_kv_planes.iter().enumerate() {
                        cuda.copy_dtoh(&mut verify_plane, dst_va)?;
                        fill_pattern(
                            &mut expected_plane,
                            ((src_rank as u64) << 24) | ((p as u64) << 8) | 0x55,
                        );
                        if verify_plane != expected_plane {
                            ok = false;
                            detail = format!("kv plane {p} mismatch");
                            break;
                        }
                    }
                }
                verify_results
                    .lock()
                    .unwrap()
                    .push((src_rank, rank, ok, detail));
            }
            barrier.wait();

            // 2. Pairwise unidirectional latency (serialized one pair at a time).
            for dst_r in 0..world {
                for src_r in 0..world {
                    barrier.wait();
                    if dst_r == src_r || rank != dst_r || !peer_enabled[src_r] {
                        continue;
                    }
                    let src = &arenas[src_r];
                    let stream = peer_streams[src_r];

                    // 2a. Single SWA continuation row (3,043,840 B)
                    let mut samples = Vec::with_capacity(iters);
                    for iter in 0..(warmup + iters) {
                        let t0 = Instant::now();
                        cuda.copy_peer_async(
                            stream,
                            dst_state_va,
                            ctx_handle,
                            src.src_state_va,
                            src.ctx_handle,
                            STATE_ROW_BYTES,
                        )?;
                        cuda.stream_sync(stream)?;
                        if iter >= warmup {
                            samples.push(t0.elapsed().as_secs_f64() * 1e6);
                        }
                    }
                    pairwise_state.lock().unwrap().push((
                        src_r,
                        dst_r,
                        LatencyStats::from_samples(samples, STATE_ROW_BYTES),
                    ));

                    // 2b. 64 coalesced KV pages across 8 MLA planes (8k tokens = 7,290,880 B)
                    let bytes_per_plane = 64 * KV_PLANE_PAGE_BYTES;
                    let total_bytes = MLA_PLANES * bytes_per_plane;
                    let mut kv_samples = Vec::with_capacity(iters);
                    for iter in 0..(warmup + iters) {
                        let t0 = Instant::now();
                        for (&dst_p, &src_p) in dst_kv_planes.iter().zip(src.src_kv_planes.iter()) {
                            cuda.copy_peer_async(
                                stream,
                                dst_p,
                                ctx_handle,
                                src_p,
                                src.ctx_handle,
                                bytes_per_plane,
                            )?;
                        }
                        cuda.stream_sync(stream)?;
                        if iter >= warmup {
                            kv_samples.push(t0.elapsed().as_secs_f64() * 1e6);
                        }
                    }
                    pairwise_kv64.lock().unwrap().push((
                        src_r,
                        dst_r,
                        LatencyStats::from_samples(kv_samples, total_bytes),
                    ));
                }
            }
            barrier.wait();

            let all_pairs_p2p = arenas.iter().all(|a| a.peer_enabled.iter().all(|&ok| ok));

            // 3. Simultaneous DSV4.1 Wide -> Narrow fan-out benchmarks (when full P2P enabled).
            if all_pairs_p2p {
                // 3a. C1 Phase-2b flip pause (rank 0 -> peers 1..W: 1 SWA row + 1 tail KV page)
                let mut c1_p2_samples = Vec::with_capacity(iters);
                let c1_p2_bytes = (world - 1) * (STATE_ROW_BYTES + KV_PAGE_BYTES);
                for iter in 0..(warmup + iters) {
                    barrier.wait();
                    let t0 = Instant::now();
                    if rank != 0 {
                        let src = &arenas[0];
                        let s = peer_streams[0];
                        cuda.copy_peer_async(
                            s,
                            dst_state_va,
                            ctx_handle,
                            src.src_state_va,
                            src.ctx_handle,
                            STATE_ROW_BYTES,
                        )?;
                        for (&dst_p, &src_p) in dst_kv_planes.iter().zip(src.src_kv_planes.iter()) {
                            cuda.copy_peer_async(
                                s,
                                dst_p,
                                ctx_handle,
                                src_p,
                                src.ctx_handle,
                                KV_PLANE_PAGE_BYTES,
                            )?;
                        }
                        cuda.stream_sync(s)?;
                    }
                    barrier.wait();
                    if rank == 0 && iter >= warmup {
                        c1_p2_samples.push(t0.elapsed().as_secs_f64() * 1e6);
                    }
                }
                if rank == 0 {
                    fanout_results.lock().unwrap().push((
                        "C1_phase2b_1to3_swa_plus_tail".to_string(),
                        LatencyStats::from_samples(c1_p2_samples, c1_p2_bytes),
                    ));
                }

                // 3b. C1 Phase-1 background mirror (rank 0 -> peers 1..W: 64 pg / 8k & 256 pg / 32k)
                for (label, pages) in [
                    ("C1_phase1_1to3_kv64pg_8k", 64usize),
                    ("C1_phase1_1to3_kv256pg_32k", 256usize),
                ] {
                    let mut samples = Vec::with_capacity(iters);
                    let total_bytes = (world - 1) * pages * KV_PAGE_BYTES;
                    let plane_bytes = pages * KV_PLANE_PAGE_BYTES;
                    for iter in 0..(warmup + iters) {
                        barrier.wait();
                        let t0 = Instant::now();
                        if rank != 0 {
                            let src = &arenas[0];
                            let s = peer_streams[0];
                            for (&dst_p, &src_p) in
                                dst_kv_planes.iter().zip(src.src_kv_planes.iter())
                            {
                                cuda.copy_peer_async(
                                    s,
                                    dst_p,
                                    ctx_handle,
                                    src_p,
                                    src.ctx_handle,
                                    plane_bytes,
                                )?;
                            }
                            cuda.stream_sync(s)?;
                        }
                        barrier.wait();
                        if rank == 0 && iter >= warmup {
                            samples.push(t0.elapsed().as_secs_f64() * 1e6);
                        }
                    }
                    if rank == 0 {
                        fanout_results.lock().unwrap().push((
                            label.to_string(),
                            LatencyStats::from_samples(samples, total_bytes),
                        ));
                    }
                }

                // 3c. C4 / C8 / C16 Phase-2b simultaneous all-to-all flip pause
                //     (each rank pulls `slots_per_rank` SWA rows + tail KV pages from all W-1 peers)
                for (label, slots_per_rank) in [
                    ("C4_phase2b_alltoall_1slot_per_rank", 1usize),
                    ("C8_phase2b_alltoall_2slots_per_rank", 2usize),
                    ("C16_phase2b_alltoall_4slots_per_rank", 4usize),
                ] {
                    let mut samples = Vec::with_capacity(iters);
                    let total_bytes =
                        world * (world - 1) * slots_per_rank * (STATE_ROW_BYTES + KV_PAGE_BYTES);
                    let dst_kv_stride = MAX_SLOTS_PER_RANK * KV_PLANE_PAGE_BYTES;
                    for iter in 0..(warmup + iters) {
                        barrier.wait();
                        let t0 = Instant::now();
                        for (src_r, src) in arenas.iter().enumerate() {
                            if src_r == rank {
                                continue;
                            }
                            let s = peer_streams[src_r];
                            let dst_base = dst_state_va
                                + (src_r * MAX_SLOTS_PER_RANK * STATE_ROW_BYTES) as u64;
                            cuda.copy_peer_async(
                                s,
                                dst_base,
                                ctx_handle,
                                src.src_state_va,
                                src.ctx_handle,
                                slots_per_rank * STATE_ROW_BYTES,
                            )?;
                            for (&dst_p, &src_p) in
                                dst_kv_planes.iter().zip(src.src_kv_planes.iter())
                            {
                                cuda.copy_peer_async(
                                    s,
                                    dst_p + (src_r * dst_kv_stride) as u64,
                                    ctx_handle,
                                    src_p,
                                    src.ctx_handle,
                                    slots_per_rank * KV_PLANE_PAGE_BYTES,
                                )?;
                            }
                        }
                        for (src_r, &s) in peer_streams.iter().enumerate() {
                            if src_r != rank {
                                cuda.stream_sync(s)?;
                            }
                        }
                        barrier.wait();
                        if rank == 0 && iter >= warmup {
                            samples.push(t0.elapsed().as_secs_f64() * 1e6);
                        }
                    }
                    if rank == 0 {
                        fanout_results.lock().unwrap().push((
                            label.to_string(),
                            LatencyStats::from_samples(samples, total_bytes),
                        ));
                    }
                }

                // 3d. C4 Phase-1 all-to-all KV mirror (each rank pulls 64 coalesced pages = 8k ctx from W-1 peers)
                let mut c4_p1_samples = Vec::with_capacity(iters);
                let c4_p1_bytes = world * (world - 1) * 64 * KV_PAGE_BYTES;
                let plane_bytes = 64 * KV_PLANE_PAGE_BYTES;
                for iter in 0..(warmup + iters) {
                    barrier.wait();
                    let t0 = Instant::now();
                    for (src_r, src) in arenas.iter().enumerate() {
                        if src_r == rank {
                            continue;
                        }
                        let s = peer_streams[src_r];
                        for (&dst_p, &src_p) in dst_kv_planes.iter().zip(src.src_kv_planes.iter()) {
                            cuda.copy_peer_async(
                                s,
                                dst_p + (src_r * plane_bytes) as u64,
                                ctx_handle,
                                src_p,
                                src.ctx_handle,
                                plane_bytes,
                            )?;
                        }
                    }
                    for (src_r, &s) in peer_streams.iter().enumerate() {
                        if src_r != rank {
                            cuda.stream_sync(s)?;
                        }
                    }
                    barrier.wait();
                    if rank == 0 && iter >= warmup {
                        c4_p1_samples.push(t0.elapsed().as_secs_f64() * 1e6);
                    }
                }
                if rank == 0 {
                    fanout_results.lock().unwrap().push((
                        "C4_phase1_alltoall_kv64pg_8k".to_string(),
                        LatencyStats::from_samples(c4_p1_samples, c4_p1_bytes),
                    ));
                }
            }

            // 4. Pinned-host bounce comparison (C4 Phase-2b SWA row all-to-all via pinned RAM)
            let mut local_pinned = Pinned::new(STATE_ROW_BYTES)?;
            let mut bounce_samples = Vec::with_capacity(iters);
            let bounce_total_bytes = world * (world - 1) * STATE_ROW_BYTES;
            for iter in 0..(warmup + iters) {
                barrier.wait();
                let t0 = Instant::now();
                cuda.copy_dtoh_async(
                    peer_streams[rank],
                    local_pinned.as_mut_slice(),
                    src_state_va,
                )?;
                cuda.stream_sync(peer_streams[rank])?;
                host_bounce_slots.lock().unwrap()[rank].copy_from_slice(local_pinned.as_slice());
                barrier.wait();
                for src_r in 0..world {
                    if src_r == rank {
                        continue;
                    }
                    {
                        let slots = host_bounce_slots.lock().unwrap();
                        local_pinned.as_mut_slice().copy_from_slice(&slots[src_r]);
                    }
                    let dst_base = dst_state_va + (src_r * STATE_ROW_BYTES) as u64;
                    cuda.copy_htod_async(peer_streams[rank], dst_base, local_pinned.as_slice())?;
                    cuda.stream_sync(peer_streams[rank])?;
                }
                barrier.wait();
                if rank == 0 && iter >= warmup {
                    bounce_samples.push(t0.elapsed().as_secs_f64() * 1e6);
                }
            }
            if rank == 0 {
                bounce_results.lock().unwrap().push((
                    "C4_phase2b_pinned_host_bounce_swa_only".to_string(),
                    LatencyStats::from_samples(bounce_samples, bounce_total_bytes),
                ));
            }

            for s in peer_streams {
                let _ = cuda.stream_destroy(s);
            }
            Ok(())
        }));
    }

    for h in handles {
        h.join()
            .map_err(|_| anyhow::anyhow!("probe worker thread panicked"))??;
    }

    let arenas: Vec<RankArena> = arena_table
        .lock()
        .unwrap()
        .iter()
        .map(|a| a.clone().unwrap())
        .collect();
    let mut verify = verify_results.lock().unwrap().clone();
    verify.sort_by_key(|(s, d, _, _)| (*s, *d));
    let mut pw_state = pairwise_state.lock().unwrap().clone();
    pw_state.sort_by_key(|(s, d, _)| (*s, *d));
    let mut pw_kv = pairwise_kv64.lock().unwrap().clone();
    pw_kv.sort_by_key(|(s, d, _)| (*s, *d));
    let fanouts = fanout_results.lock().unwrap().clone();
    let bounces = bounce_results.lock().unwrap().clone();

    println!("=== Ember Dual-Mode 4-GPU P2P Hardware Probe ===");
    println!("GPUs: {gpus:?} | warmup={warmup} | iters={iters}");
    for a in &arenas {
        println!(
            "  rank {} -> gpu {} | {} (sm_{}{}) | pci={}",
            a.rank, a.device, a.name, a.cc_major, a.cc_minor, a.pci_bus_id
        );
    }

    println!("\n--- cuDeviceCanAccessPeer / cuCtxEnablePeerAccess Matrix ---");
    for a in &arenas {
        let row: Vec<String> = (0..world)
            .map(|j| {
                if j == a.rank {
                    "  -  ".to_string()
                } else {
                    format!(
                        "{}/{}",
                        usize::from(a.can_access[j]),
                        usize::from(a.peer_enabled[j])
                    )
                }
            })
            .collect();
        println!("  rank {}: [ {} ]", a.rank, row.join(" , "));
    }

    let exact_pass = verify.iter().filter(|(_, _, ok, _)| *ok).count();
    println!(
        "\n--- Bit-Exact VMM cuMemcpyPeerAsync Verification ({exact_pass}/{} directed pairs) ---",
        verify.len()
    );
    for (s, d, ok, detail) in &verify {
        println!(
            "  {} -> {}: {} ({detail})",
            s,
            d,
            if *ok { "PASS" } else { "FAIL" }
        );
    }

    println!("\n--- Pairwise Unidirectional Latency (SWA 3.04 MiB | Coalesced 8-plane 64pg KV 7.29 MiB) ---");
    for ((s, d, st), (_, _, kv)) in pw_state.iter().zip(pw_kv.iter()) {
        println!(
            "  {} -> {}: SWA med={:.1} us (p95={:.1} us, {:.2} GB/s) | KV64 med={:.1} us (p95={:.1} us, {:.2} GB/s)",
            s,
            d,
            st.median_us,
            st.p95_us,
            st.median_gb_s,
            kv.median_us,
            kv.p95_us,
            kv.median_gb_s
        );
    }

    println!("\n--- Simultaneous DSV4.1 Wide -> Narrow Fan-Out (World Wall Barrier) ---");
    for (label, st) in &fanouts {
        println!(
            "  {label:<40} min={:.1} us  med={:.1} us ({:.3} ms)  p95={:.1} us  agg={:.2} GB/s  ({} B)",
            st.min_us,
            st.median_us,
            st.median_us / 1000.0,
            st.p95_us,
            st.median_gb_s,
            st.bytes
        );
    }

    println!("\n--- Pinned-Host Bounce Comparison ---");
    for (label, st) in &bounces {
        println!(
            "  {label:<40} min={:.1} us  med={:.1} us ({:.3} ms)  p95={:.1} us  agg={:.2} GB/s  ({} B)",
            st.min_us,
            st.median_us,
            st.median_us / 1000.0,
            st.p95_us,
            st.median_gb_s,
            st.bytes
        );
    }

    if verify.iter().any(|(_, _, ok, _)| !*ok) {
        let enabled_count = arenas
            .iter()
            .flat_map(|a| a.peer_enabled.iter().copied())
            .filter(|&x| x)
            .count();
        if enabled_count == world * world {
            bail!("bit-exact P2P verification failed on one or more enabled GPU pairs");
        }
    }

    Ok(())
}
