use super::*;
use std::sync::atomic::AtomicUsize;
use std::thread::ThreadId;

#[test]
fn off_step_invariant_and_early_main_configuration_source_guard() {
    let main_src = include_str!("main.rs");
    let main_fn = main_src
        .split("fn main() -> std::process::ExitCode {")
        .nth(1)
        .expect("main.rs must define fn main()");
    let main_body = main_fn
        .split("\nfn run() -> Result<()> {")
        .next()
        .expect("main.rs must define fn run() after fn main()");

    let arena_call = main_body
        .find("allocator::configure_glibc_arenas()")
        .expect("main() must call allocator::configure_glibc_arenas()");
    let cleanup_pos = main_body
        .find("let _payload_temp_cleanup")
        .expect("main() must construct PayloadTempCleanup");
    let run_call = main_body
        .find("match run()")
        .expect("main() must call run()");
    assert!(
        arena_call < cleanup_pos && arena_call < run_call,
        "allocator::configure_glibc_arenas() must run as the first statement of main() before any thread spawns"
    );

    let run_body = main_src
        .split("\nfn run() -> Result<()> {")
        .nth(1)
        .expect("main.rs must define fn run()");
    let cuda_env_pos = run_body
        .rfind("cuda_env::apply_multi_gpu_cuda_connections_default(")
        .expect("run() must apply CUDA_DEVICE_MAX_CONNECTIONS default while single-threaded");
    let resolve_world_pos = run_body
        .find("cli.resolve_serve_world(")
        .expect("run() must call cli.resolve_serve_world");
    let trimmer_pos = run_body
        .find("allocator::start_background_trimmer()")
        .expect("run() must start the dedicated serve-mode background allocator trimmer");
    let serve_pos = run_body
        .find("let outcome = serve(")
        .expect("run() must invoke serve()");
    assert!(
        trimmer_pos > cuda_env_pos && trimmer_pos > resolve_world_pos && trimmer_pos < serve_pos,
        "allocator::start_background_trimmer() must spawn strictly after single-threaded cuda_env/resolve_serve_world setup and before serve()"
    );

    // Off-step invariant: neither wave maintenance nor serving step loops may call
    // `malloc_trim`, `mallopt`, or `trim_once` synchronously.
    for (name, src) in [
        (
            "serve/snapshot_overflow.rs",
            include_str!("serve/snapshot_overflow.rs"),
        ),
        (
            "serve/host_tier/headroom.rs",
            include_str!("serve/host_tier/headroom.rs"),
        ),
        ("serve/dp_ep_wave.rs", include_str!("serve/dp_ep_wave.rs")),
    ] {
        for forbidden in [
            "malloc_trim",
            "mallopt",
            "trim_once",
            "configure_glibc_arenas",
        ] {
            assert!(
                !src.contains(forbidden),
                "{name} must never invoke `{forbidden}` on a rank/wave serving thread"
            );
        }
    }
}

#[test]
fn background_trimmer_runs_off_calling_thread_and_stops_cleanly_on_drop() {
    let caller_id = std::thread::current().id();
    let ticks = Arc::new(AtomicUsize::new(0));
    let worker_id: Arc<Mutex<Option<ThreadId>>> = Arc::new(Mutex::new(None));
    let ready = Arc::new((Mutex::new(false), Condvar::new()));

    let ticks_w = Arc::clone(&ticks);
    let worker_id_w = Arc::clone(&worker_id);
    let ready_w = Arc::clone(&ready);

    let guard = start_background_trimmer_with_interval(Duration::from_millis(10), move || {
        ticks_w.fetch_add(1, Ordering::Relaxed);
        *worker_id_w
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(std::thread::current().id());
        let (lock, cvar) = &*ready_w;
        *lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = true;
        cvar.notify_all();
    });

    let (lock, cvar) = &*ready;
    let fired = lock
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (fired, _) = cvar
        .wait_timeout_while(fired, Duration::from_secs(2), |done| !*done)
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert!(*fired, "background trimmer must fire off-thread");
    drop(fired);

    let seen_id = worker_id
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .expect("worker recorded ThreadId");
    assert_ne!(
        seen_id, caller_id,
        "trimmer callback must execute on the dedicated background thread, not the caller thread"
    );

    drop(guard);
    let count_after_drop = ticks.load(Ordering::Relaxed);
    assert!(count_after_drop >= 1);
    std::thread::sleep(Duration::from_millis(40));
    assert_eq!(
        ticks.load(Ordering::Relaxed),
        count_after_drop,
        "dropping BackgroundTrimmerGuard must stop and join the worker cleanly"
    );
}

#[test]
fn default_arena_cap_respects_explicit_malloc_arena_max_override() {
    use std::ffi::OsStr;
    assert!(should_apply_default_arena_cap(None));
    assert!(should_apply_default_arena_cap(Some(OsStr::new(""))));
    assert!(should_apply_default_arena_cap(Some(OsStr::new("   "))));
    assert!(!should_apply_default_arena_cap(Some(OsStr::new("4"))));
    assert!(!should_apply_default_arena_cap(Some(OsStr::new("16"))));
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn read_vm_rss_kib() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            return rest.split_whitespace().next()?.parse::<u64>().ok();
        }
    }
    None
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
#[test]
fn glibc_arena_cap_and_trim_once_release_burst_pages() {
    // Note: in `cargo test`, the libtest harness spawns worker threads before
    // this unit test executes; production startup-before-threads ordering is
    // pinned by `off_step_invariant_and_early_main_configuration_source_guard`.
    let expect_applied =
        should_apply_default_arena_cap(std::env::var_os("MALLOC_ARENA_MAX").as_deref());
    assert_eq!(
        configure_glibc_arenas(),
        expect_applied,
        "configure_glibc_arenas() must apply mallopt(M_ARENA_MAX, {GLIBC_ARENA_MAX}) unless MALLOC_ARENA_MAX is explicitly set"
    );
    assert_eq!(
        configure_glibc_arenas(),
        expect_applied,
        "configure_glibc_arenas() must be idempotent"
    );
    assert!(
        read_vm_rss_kib().is_some_and(|kib| kib > 0),
        "/proc/self/status VmRSS must be readable before burst"
    );

    // 64 short-lived threads each fault in 16 x 65_000 B (~66 MiB total) of
    // sub-mmap chunks and free them on exit so glibc retains arena pages until
    // `trim_once()` runs.
    std::thread::scope(|scope| {
        for thread_idx in 0..64usize {
            scope.spawn(move || {
                let mut chunks: Vec<Vec<u8>> = (0..16)
                    .map(|chunk_idx| {
                        let mut buf = vec![0u8; 65_000];
                        for off in (0..buf.len()).step_by(4096) {
                            buf[off] = (thread_idx ^ chunk_idx) as u8;
                        }
                        buf
                    })
                    .collect();
                std::hint::black_box(&mut chunks);
            });
        }
    });

    assert!(
        trim_once(),
        "trim_once() (`malloc_trim(0)`) must release freed pages after multi-thread burst"
    );
    assert!(
        read_vm_rss_kib().is_some_and(|kib| kib > 0),
        "/proc/self/status VmRSS must remain readable after trim_once()"
    );
}
