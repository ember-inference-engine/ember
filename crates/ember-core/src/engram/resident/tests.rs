    use super::*;
    use crate::engram::PlaneRef;

    /// Serializes the one test that reads `EMBER_ENGRAM_WARM` through the
    /// process environment.
    static WARM_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn the_warm_is_on_when_unset_and_off_when_disabled() {
        let _guard = WARM_ENV_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let previous = std::env::var_os("EMBER_ENGRAM_WARM");
        std::env::remove_var("EMBER_ENGRAM_WARM");
        assert!(warm_enabled(), "unset must leave the warm on");
        for value in ["0", "off", "false", "typo"] {
            std::env::set_var("EMBER_ENGRAM_WARM", value);
            assert!(!warm_enabled(), "{value} must turn the warm off");
        }
        for value in ["1", "on", "true"] {
            std::env::set_var("EMBER_ENGRAM_WARM", value);
            assert!(warm_enabled(), "{value} must turn the warm on");
        }
        match previous {
            Some(value) => std::env::set_var("EMBER_ENGRAM_WARM", value),
            None => std::env::remove_var("EMBER_ENGRAM_WARM"),
        }
    }

    impl EngramResidentWarm {
        /// The planes, for a test that re-plans them under another policy.
        fn into_planes(mut self) -> Vec<WarmPlane> {
            std::mem::take(&mut self.planes)
        }

        fn run_with_pacing_clock(&mut self, plan_to_pass: Duration) -> (WarmReport, Duration) {
            let pass_start = Instant::now() + plan_to_pass;
            self.hooks.pacing_clock = Some(std::sync::Mutex::new(pass_start));
            let report = self.run(|_| {});
            let finish = *self.hooks.pacing_clock.as_ref().unwrap().lock().unwrap();
            (report, finish.duration_since(pass_start))
        }
    }

    /// A plane file plus the mapped source the request path would read: the
    /// residency assertions then measure what a request measures.
    fn plane(name: &str, weights_bytes: u64) -> (EngramResidentWarm, PathBuf) {
        use std::io::Write;
        let dir =
            std::env::temp_dir().join(format!("engram-resident-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("planes.bin");
        let weight_row = 16u64;
        let scale_row = 2u64;
        let rows = weights_bytes.div_ceil(weight_row);
        let mut file = std::fs::File::create(&path).expect("create");
        let weights: Vec<u8> = (0..rows * weight_row).map(|i| i as u8).collect();
        file.write_all(&weights).expect("weights");
        file.write_all(&vec![7u8; (rows * scale_row) as usize])
            .expect("scales");
        drop(file);
        let plane = map_weights(&path, weights_bytes);
        let policy = WarmPolicy {
            bytes_per_second: 0,
            chunk_bytes: WARM_CHUNK_BYTES,
            page_lock: PageLock::Off,
        };
        (EngramResidentWarm::new(vec![plane], policy), path)
    }

    /// A new mapping of the weight plane [`plane`] wrote at `path`: what a
    /// second rank of a shared table opens.
    fn map_weights(path: &std::path::Path, weights_bytes: u64) -> WarmPlane {
        let weight_row = 16u64;
        let scale_row = 2u64;
        let rows = weights_bytes.div_ceil(weight_row);
        let weights_span = PlaneRef {
            offset: 0,
            bytes: rows * weight_row,
        };
        let scales_span = PlaneRef {
            offset: weights_span.bytes,
            bytes: rows * scale_row,
        };
        let source = RowSource::mapped(
            1,
            rows,
            weight_row,
            scale_row,
            weights_span,
            scales_span,
            std::fs::File::open(path).expect("open"),
        )
        .expect("mapped source");
        WarmPlane {
            file: path.to_path_buf(),
            offset: 0,
            bytes: weights_span.bytes,
            mapped: source.mapped_weights().expect("mapped weights"),
        }
    }

    fn uncapped() -> WarmPolicy {
        WarmPolicy {
            bytes_per_second: 0,
            chunk_bytes: WARM_CHUNK_BYTES,
            page_lock: PageLock::Off,
        }
    }

    #[test]
    fn a_warm_pass_reads_every_plane_byte() {
        let (warm, path) = plane("whole", 32 * 16);
        let total = warm.total_bytes();
        assert!(
            !warm.planes[0].mapped.is_populated(),
            "a planned pass starts with the mapping unpopulated"
        );
        let report = warm.run(|_| {});
        assert_eq!(report.error, None, "{report:?}");
        assert_eq!(report.snapshot.state, WarmState::Done);
        assert_eq!(report.snapshot.warmed_bytes, total);
        assert!(report.snapshot.done());
        assert!(
            warm.planes[0].mapped.is_populated(),
            "a done pass publishes the populated mapping to the row source"
        );
        std::fs::remove_file(&path).ok();
    }

    /// A caller can name a shorter extent than the mapping holds. The pass
    /// then read only that extent, so it must not vouch for the rest of the
    /// mapping's rows.
    #[test]
    fn a_pass_does_not_publish_a_mapping_it_did_not_cover() {
        let (mut warm, path) = plane("partial-cover", 32 * 16);
        warm.planes[0].bytes = 16;
        let report = warm.run(|_| {});
        assert_eq!(report.snapshot.state, WarmState::Done);
        assert!(
            !warm.planes[0].mapped.is_populated(),
            "a short planned extent must leave the row cache in use"
        );
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn a_pass_covers_only_the_mapping_it_warms() {
        let (same, path) = plane("covers-same", 32 * 16);
        let (other, _) = plane("covers-other", 32 * 16);
        let (mut shifted, _) = plane("covers-shifted", 32 * 16);
        shifted.planes[0].offset = 4096;
        assert!(same.covers(&same), "a pass covers its own mapping");
        // A clone of the handle shares the `mmap`: one populate installs the
        // entries for both.
        let same_map = EngramResidentWarm::new(
            vec![WarmPlane {
                file: same.planes[0].file.clone(),
                offset: same.planes[0].offset,
                bytes: same.planes[0].bytes,
                mapped: same.planes[0].mapped.clone(),
            }],
            uncapped(),
        );
        assert!(same.covers(&same_map), "one mapping is warmed once");
        // A second mapping of the same file extent has its own page tables.
        let twin = EngramResidentWarm::new(vec![mapped_plane(&path, 32 * 16)], uncapped());
        assert!(
            !same.covers(&twin),
            "two mappings of one extent need two passes"
        );
        assert!(
            !same.covers(&other),
            "two packages' planes are different mappings"
        );
        assert!(
            !same.covers(&shifted),
            "a rank's shard starts at its own offset in the file"
        );
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn a_cancelled_pass_stops_before_it_reads_everything() {
        let (warm, path) = plane("cancel", 4 << 20);
        warm.cancel();
        let report = warm.run(|_| {});
        assert_eq!(report.snapshot.state, WarmState::Cancelled);
        assert_eq!(
            report.snapshot.warmed_bytes, 0,
            "cancel is checked before a chunk"
        );
        assert!(!report.snapshot.done());
        assert!(
            !warm.planes[0].mapped.is_populated(),
            "a pass that read nothing must leave the row cache in use"
        );
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn a_paced_pass_cannot_outrun_its_budget() {
        // Sixteen chunks at 32 KiB/s owe the logical clock two seconds.
        let (warm, path) = plane("paced", 64 << 10);
        let mut warm = EngramResidentWarm::new(
            warm.into_planes(),
            WarmPolicy {
                bytes_per_second: 32 << 10,
                chunk_bytes: 4 << 10,
                page_lock: PageLock::Off,
            },
        );
        let (report, slept) = warm.run_with_pacing_clock(Duration::ZERO);
        assert_eq!(report.snapshot.state, WarmState::Done);
        assert_eq!(report.snapshot.warmed_bytes, 64 << 10);
        assert_eq!(slept, Duration::from_secs(2));
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn an_unpaced_pass_is_not_held_back() {
        let (mut warm, path) = plane("unpaced", 64 << 10);
        let (report, slept) = warm.run_with_pacing_clock(Duration::ZERO);
        assert_eq!(report.snapshot.warmed_bytes, 64 << 10);
        assert_eq!(slept, Duration::ZERO, "unpaced must not sleep");
        std::fs::remove_file(&path).ok();
    }

    /// The budget is measured from the pass, not from the plan. Boot plans the
    /// warm when it opens the row sources and starts it from the same site, but
    /// a plan-to-pass gap longer than the budget must not erase the debt and
    /// let the pass read at device speed.
    #[test]
    fn the_pacing_clock_starts_when_the_pass_starts() {
        let (warm, path) = plane("pacing-clock", 64 << 10);
        let mut warm = EngramResidentWarm::new(
            warm.into_planes(),
            WarmPolicy {
                bytes_per_second: 64 << 10,
                chunk_bytes: 4 << 10,
                page_lock: PageLock::Off,
            },
        );
        // The pass starts after the entire byte budget would have expired
        // on a clock captured during planning.
        assert!(warm.started.get().is_none());
        let (report, slept) = warm.run_with_pacing_clock(Duration::from_secs(2));
        assert_eq!(report.snapshot.state, WarmState::Done);
        assert_eq!(report.snapshot.warmed_bytes, 64 << 10);
        assert_eq!(slept, Duration::from_secs(1));
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn the_pacing_target_is_the_byte_count_over_the_budget() {
        assert_eq!(pace_target(0, 1 << 30), Duration::ZERO);
        assert_eq!(pace_target(1 << 30, 1 << 30), Duration::from_secs(1));
        assert_eq!(pace_target(1 << 29, 1 << 30), Duration::from_millis(500));
        assert_eq!(pace_target(1 << 30, 0), Duration::ZERO, "zero is unpaced");
        assert_eq!(
            pace_shortfall(1 << 29, 1 << 30, Duration::from_millis(200)),
            Duration::from_millis(300)
        );
        assert_eq!(
            pace_shortfall(1 << 30, 1 << 30, Duration::from_secs(2)),
            Duration::ZERO,
            "a pass already behind its budget owes no sleep"
        );
    }

    #[test]
    fn the_budget_refuses_an_unparsable_or_overflowing_value() {
        assert_eq!(
            parse_warm_budget(None),
            Ok(DEFAULT_WARM_MIB_PER_SECOND << 20)
        );
        assert_eq!(parse_warm_budget(Some("0")), Ok(0), "zero is unpaced");
        assert_eq!(
            parse_warm_budget(Some(" 2048 ")),
            Ok(2048 << 20),
            "an explicit budget still applies"
        );
        assert_eq!(parse_warm_budget(Some("fast")), Err("mbps"));
        assert_eq!(parse_warm_budget(Some("")), Err("mbps"));
        assert_eq!(
            parse_warm_budget(Some(&(1u64 << 44).to_string())),
            Err("mbps"),
            "a shift that would land on zero is refused, not read as unpaced"
        );
    }

    #[test]
    fn a_plan_labels_a_skip_by_its_reason() {
        assert_eq!(WarmPlan::Absent.label(), "absent");
        assert_eq!(WarmPlan::Skipped("memory").label(), "skipped (memory)");
        assert_eq!(WarmPlan::Skipped("mbps").label(), "skipped (mbps)");
        let (warm, path) = plane("label", 16);
        assert_eq!(WarmPlan::Planned(warm).label(), "unpaced");
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn a_short_host_is_refused_and_a_roomy_one_accepted() {
        let gib = 1u64 << 30;
        assert_eq!(warm_reserve(400 * gib), 50 * gib);
        assert_eq!(warm_reserve(32 * gib), 16 * gib, "the floor is 16 GiB");
        // 196.6 GB of planes on the measured host: 425 GB of page cache.
        assert_eq!(warm_admission(197 * gib, Some(460 * gib)), Ok(()));
        // Same planes, a host that cannot also keep its reserve.
        assert_eq!(warm_admission(197 * gib, Some(200 * gib)), Err("memory"));
        // The reserve floor is 16 GiB: 16 GiB available cannot also hold 1 GiB
        // of planes, 20 GiB can.
        assert_eq!(warm_admission(gib, Some(16 * gib)), Err("memory"));
        assert_eq!(warm_admission(gib, Some(20 * gib)), Ok(()));
        assert_eq!(warm_admission(gib, None), Err("memory"));
    }

    /// A host with no cgroup limit and no other locked pages.
    fn host(lock_limit: Option<u64>, available: Option<u64>) -> HostMemory {
        HostMemory {
            available,
            cgroup: CgroupHeadroom::Unlimited,
            lock_limit,
            locked_vm: Some(0),
        }
    }

    #[test]
    fn the_lock_is_refused_without_the_locked_memory_limit_or_the_ram() {
        let gib = 1u64 << 30;
        let none = LockBudget::default();
        assert_eq!(
            lock_admission(196 * gib, host(Some(4 * gib), Some(460 * gib)), none),
            Err("mlock-limit")
        );
        assert_eq!(
            lock_admission(196 * gib, host(None, Some(460 * gib)), none),
            Err("mlock-limit")
        );
        assert_eq!(
            lock_admission(196 * gib, host(Some(200 * gib), Some(210 * gib)), none),
            Err("mlock-memory")
        );
        assert_eq!(
            lock_admission(196 * gib, host(Some(200 * gib), Some(460 * gib)), none),
            Ok(())
        );
        assert_eq!(
            lock_admission(
                196 * gib,
                HostMemory {
                    locked_vm: None,
                    ..host(Some(200 * gib), Some(460 * gib))
                },
                none
            ),
            Err("mlock-limit"),
            "an unreadable VmLck cannot prove the limit's headroom"
        );
        assert_eq!(
            lock_admission(
                196 * gib,
                HostMemory {
                    cgroup: CgroupHeadroom::Unknown,
                    ..host(Some(200 * gib), Some(460 * gib))
                },
                none
            ),
            Err("mlock-cgroup"),
            "a cgroup whose limit cannot be read is refused, not read as unlimited"
        );
    }

    /// `RLIMIT_MEMLOCK` is charged with every lock the process holds, not
    /// only Engram's: `ember-cuda` pins host blocks too. `VmLck` counts both,
    /// and Engram's own locked pages are already in the budget.
    #[test]
    fn the_lock_limit_counts_the_process_s_other_locks() {
        let gib = 1u64 << 30;
        let limit = Some(100 * gib);
        let roomy = Some(460 * gib);
        assert_eq!(
            lock_admission(90 * gib, host(limit, roomy), LockBudget::default()),
            Ok(())
        );
        assert_eq!(
            lock_admission(
                90 * gib,
                HostMemory {
                    locked_vm: Some(20 * gib),
                    ..host(limit, roomy)
                },
                LockBudget::default()
            ),
            Err("mlock-limit"),
            "20 GiB of pinned host blocks leave 80 GiB of the limit"
        );
        // 40 GiB locked of which 30 GiB is Engram's own (already reserved):
        // the other locks are 10 GiB, and 30 + 10 + 60 = 100 GiB fits.
        let engram = LockBudget {
            reserved: 30 * gib,
            locked: 30 * gib,
        };
        let locked = HostMemory {
            locked_vm: Some(40 * gib),
            ..host(limit, roomy)
        };
        assert_eq!(lock_admission(60 * gib, locked, engram), Ok(()));
        assert_eq!(lock_admission(61 * gib, locked, engram), Err("mlock-limit"));
    }

    /// A `--gpus` world plans one warm per rank in one process. Each rank's
    /// admission must see the earlier ranks' reservations against the one
    /// `RLIMIT_MEMLOCK` and the one pool of free memory, or four ranks each
    /// admitted against the whole pool would lock four times what it holds.
    #[test]
    fn a_world_admits_its_ranks_against_one_budget() {
        let gib = 1u64 << 30;
        let plane = 45 * gib + 799 * (gib / 1000);
        let admitted = |limit: u64, available: u64| {
            let mut budget = LockBudget::default();
            let mut ranks = 0;
            for _ in 0..4 {
                if lock_admission(plane, host(Some(limit), Some(available)), budget).is_err() {
                    break;
                }
                budget.reserved += plane;
                ranks += 1;
            }
            ranks
        };
        // The builder: a 384 GiB cgroup with ~40 GiB of anon/pinned memory
        // at plan time holds all four (183.2 GiB locked, 160.8 GiB left).
        assert_eq!(admitted(u64::MAX, 344 * gib), 4);
        // The same world in a 180 GiB budget: the fourth rank would leave
        // less than its reserve, so it is refused and runs unlocked.
        assert_eq!(admitted(u64::MAX, 180 * gib), 3);
        // A 100 GiB RLIMIT_MEMLOCK is per process, not per rank.
        assert_eq!(admitted(100 * gib, 460 * gib), 2);
        // Locking moves bytes out of MemAvailable and VmLck; the budget adds
        // them back, so admission does not depend on whether a rank already
        // locked.
        let reserved = LockBudget {
            reserved: plane,
            locked: 0,
        };
        let locked = LockBudget {
            reserved: plane,
            locked: plane,
        };
        assert_eq!(
            lock_admission(plane, host(Some(u64::MAX), Some(120 * gib)), reserved),
            lock_admission(
                plane,
                HostMemory {
                    locked_vm: Some(plane),
                    ..host(Some(u64::MAX), Some(120 * gib - plane))
                },
                locked
            ),
        );
    }

    /// Serializes the tests that move the process-wide [`LOCK_RESERVED`] and
    /// [`LOCK_HELD`] counters.
    static LOCK_COUNTERS: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// The production admission sequence for a four-rank world: [`admit`]
    /// (the step `plan` ends in) per rank, its reservation, and the pass's
    /// chunked `mlock`, against one cgroup that is charged for every locked
    /// page. The host is read under [`LOCK_ADMISSION`] (the closure checks),
    /// and the world admits the same three ranks whether each rank locks
    /// before the next plans or all four plan before any locks.
    #[test]
    fn four_planned_ranks_share_one_lock_budget_whatever_order_they_lock_in() {
        let _serial = LOCK_COUNTERS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let requested = WarmPolicy {
            bytes_per_second: 0,
            chunk_bytes: WARM_CHUNK_BYTES,
            page_lock: PageLock::Requested,
        };
        let world = |name: &str| -> Vec<(Vec<WarmPlane>, PathBuf)> {
            (0..4)
                .map(|rank| {
                    let (warm, path) = plane(&format!("{name}-{rank}"), 64 << 10);
                    (warm.into_planes(), path)
                })
                .collect()
        };
        let plane_bytes = 64u64 << 10;
        // Room for three planes and the 16 GiB reserve, not four.
        let cgroup_room = MIN_RESERVE_BYTES + 3 * plane_bytes + plane_bytes / 2;
        let host = || {
            assert!(
                matches!(
                    LOCK_ADMISSION.try_lock(),
                    Err(std::sync::TryLockError::WouldBlock)
                ),
                "the host must be read under the admission lock"
            );
            let held = LOCK_HELD.load(Ordering::Acquire);
            HostMemory {
                available: Some(1 << 40),
                cgroup: CgroupHeadroom::Limited(cgroup_room - held),
                lock_limit: Some(u64::MAX),
                locked_vm: Some(held),
            }
        };
        let admitted = |warm: &EngramResidentWarm| warm.policy().page_lock;
        let expected = [
            PageLock::On,
            PageLock::On,
            PageLock::On,
            PageLock::Refused("mlock-memory"),
        ];

        // Each rank locks before the next one plans.
        let mut warms = Vec::new();
        let mut paths = Vec::new();
        for (planes, path) in world("world-lock-first") {
            let WarmPlan::Planned(warm) = admit(planes, requested, 0, host).expect("admit") else {
                panic!("a roomy host plans the warm");
            };
            let report = warm.run(|_| {});
            if let Some(error) = report.lock_error {
                eprintln!("skip: this host refuses a 64 KiB mlock ({error})");
                return;
            }
            warms.push(warm);
            paths.push(path);
        }
        assert_eq!(warms.iter().map(admitted).collect::<Vec<_>>(), expected);
        assert_eq!(LOCK_HELD.load(Ordering::Acquire), 3 * plane_bytes);
        assert_eq!(LOCK_RESERVED.load(Ordering::Acquire), 3 * plane_bytes);
        drop(warms);
        assert_eq!(
            LOCK_HELD.load(Ordering::Acquire),
            0,
            "a dropped warm unlocks"
        );
        assert_eq!(LOCK_RESERVED.load(Ordering::Acquire), 0);

        // Every rank plans before any locks.
        let mut warms = Vec::new();
        for (planes, path) in world("world-plan-first") {
            let WarmPlan::Planned(warm) = admit(planes, requested, 0, host).expect("admit") else {
                panic!("a roomy host plans the warm");
            };
            warms.push(warm);
            paths.push(path);
        }
        assert_eq!(warms.iter().map(admitted).collect::<Vec<_>>(), expected);
        assert_eq!(LOCK_RESERVED.load(Ordering::Acquire), 3 * plane_bytes);
        for warm in &warms {
            assert_eq!(warm.run(|_| {}).lock_error, None);
        }
        assert_eq!(LOCK_HELD.load(Ordering::Acquire), 3 * plane_bytes);
        drop(warms);
        for path in paths {
            std::fs::remove_file(&path).ok();
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn ranks_mapping_one_file_extent_share_its_lock() {
        let _serial = LOCK_COUNTERS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let requested = WarmPolicy {
            bytes_per_second: 0,
            chunk_bytes: WARM_CHUNK_BYTES,
            page_lock: PageLock::Requested,
        };
        let plane_bytes = 64u64 << 10;
        // Room for one plane and the 16 GiB reserve, not two.
        let cgroup_room = MIN_RESERVE_BYTES + plane_bytes + plane_bytes / 2;
        let host = || {
            let held = LOCK_HELD.load(Ordering::Acquire);
            HostMemory {
                available: Some(1 << 40),
                cgroup: CgroupHeadroom::Limited(cgroup_room - held),
                lock_limit: Some(u64::MAX),
                locked_vm: Some(held),
            }
        };
        let plan = |planes: Vec<WarmPlane>, rank: u32| {
            let WarmPlan::Planned(warm) = admit(planes, requested, rank, host).expect("admit")
            else {
                panic!("a roomy host plans the warm");
            };
            warm
        };
        let (first, path) = plane("shared-extent", plane_bytes);
        let mut ranks = vec![plan(first.into_planes(), 0)];
        for rank in 1..4 {
            ranks.push(plan(vec![map_weights(&path, plane_bytes)], rank));
        }
        assert!(
            !ranks[0].planes[0]
                .mapped
                .same_mapping(&ranks[1].planes[0].mapped),
            "each rank maps the file itself, as a --gpus world does"
        );
        assert_eq!(
            ranks
                .iter()
                .map(|warm| warm.policy().page_lock)
                .collect::<Vec<_>>(),
            [
                PageLock::On,
                PageLock::Shared { rank: 0 },
                PageLock::Shared { rank: 0 },
                PageLock::Shared { rank: 0 },
            ]
        );
        assert_eq!(
            LOCK_RESERVED.load(Ordering::Acquire),
            plane_bytes,
            "the shared pages are reserved once"
        );
        for warm in &ranks {
            let report = warm.run(|_| {});
            if let Some(error) = report.lock_error {
                eprintln!("skip: this host refuses a 64 KiB mlock ({error})");
                return;
            }
            assert_eq!(report.snapshot.state, WarmState::Done);
        }
        assert_eq!(
            ranks
                .iter()
                .map(|warm| warm.snapshot().locked_bytes)
                .collect::<Vec<_>>(),
            [plane_bytes, 0, 0, 0],
            "only the owner locks"
        );
        assert_eq!(LOCK_HELD.load(Ordering::Acquire), plane_bytes);

        // The same size and offset of another file are other pages.
        let (other, other_path) = plane("shared-extent-other", plane_bytes);
        assert_eq!(
            plan(other.into_planes(), 4).policy().page_lock,
            PageLock::Refused("mlock-memory")
        );

        // The owner dropping first leaves its lock to the ranks sharing it:
        // its mapping stays locked, and charged, until the last of them drops.
        let locked_vm = || locked_vm_bytes().expect("VmLck");
        let owner_locked = locked_vm();
        drop(ranks.remove(0));
        assert_eq!(
            locked_vm(),
            owner_locked,
            "the sharers keep the dropped owner's pages locked"
        );
        assert_eq!(LOCK_HELD.load(Ordering::Acquire), plane_bytes);
        assert_eq!(LOCK_RESERVED.load(Ordering::Acquire), plane_bytes);
        assert_eq!(
            plan(vec![map_weights(&path, plane_bytes)], 8)
                .policy()
                .page_lock,
            PageLock::Shared { rank: 0 },
            "a later rank still shares the dropped owner's lock"
        );
        drop(ranks);
        assert_eq!(
            locked_vm(),
            owner_locked - plane_bytes,
            "the last sharer unlocks"
        );
        assert_eq!(LOCK_HELD.load(Ordering::Acquire), 0);
        assert_eq!(LOCK_RESERVED.load(Ordering::Acquire), 0);
        let owner = plan(vec![map_weights(&path, plane_bytes)], 5);
        assert_eq!(owner.policy().page_lock, PageLock::On);
        assert_eq!(
            plan(vec![map_weights(&path, plane_bytes)], 6)
                .policy()
                .page_lock,
            PageLock::Shared { rank: 5 }
        );
        // A lock that stops short (here: cancelled before its first chunk)
        // pins nothing more, so the next rank is charged again.
        owner.cancel();
        let _ = owner.run(|_| {});
        assert_eq!(
            plan(vec![map_weights(&path, plane_bytes)], 7)
                .policy()
                .page_lock,
            PageLock::On
        );
        // An owner dropped before it locks (a plan the boot discarded) pins
        // nothing: the rank sharing it says so, and the next rank is charged.
        let unrun = plan(vec![map_weights(&path, plane_bytes)], 9);
        assert_eq!(unrun.policy().page_lock, PageLock::On);
        let sharer = plan(vec![map_weights(&path, plane_bytes)], 10);
        assert_eq!(sharer.policy().page_lock, PageLock::Shared { rank: 9 });
        drop(unrun);
        assert_eq!(LOCK_RESERVED.load(Ordering::Acquire), 0);
        let report = sharer.run(|_| {});
        assert!(
            report
                .lock_error
                .as_deref()
                .is_some_and(|error| error.starts_with("rank 9's page lock stopped short")),
            "{report:?}"
        );
        assert_eq!(
            plan(vec![map_weights(&path, plane_bytes)], 11)
                .policy()
                .page_lock,
            PageLock::On
        );
        drop(sharer);
        drop(owner);
        std::fs::remove_file(&path).ok();
        std::fs::remove_file(&other_path).ok();
    }

    #[test]
    fn the_lock_is_requested_unless_turned_off() {
        assert_eq!(lock_requested(None), PageLock::Requested, "unset is on");
        for value in ["1", "on", "true", "yes", " ON "] {
            assert_eq!(lock_requested(Some(value)), PageLock::Requested, "{value}");
        }
        for value in ["0", "off", "false", "no", "typo", ""] {
            assert_eq!(lock_requested(Some(value)), PageLock::Off, "{value}");
        }
    }

    #[test]
    fn the_lock_sees_the_smaller_of_meminfo_and_the_cgroup() {
        let gib = 1u64 << 30;
        let limited = CgroupHeadroom::Limited(344 * gib);
        assert_eq!(lock_available(Some(460 * gib), limited), Some(344 * gib));
        assert_eq!(lock_available(Some(100 * gib), limited), Some(100 * gib));
        assert_eq!(
            lock_available(Some(100 * gib), CgroupHeadroom::Unlimited),
            Some(100 * gib)
        );
        assert_eq!(
            lock_available(None, limited),
            None,
            "no MemAvailable still refuses"
        );
        assert_eq!(
            lock_available(Some(100 * gib), CgroupHeadroom::Unknown),
            None,
            "an unreadable cgroup is not host RAM"
        );
    }

    /// The settle gate: pages the kernel reclaims between the last chunk and
    /// `done` are found by a full `mincore` scan and populated again before
    /// the pass publishes `done`, so `done` means every page is resident.
    ///
    /// The test drops the plane's pages (`MADV_DONTNEED` on the mapping, then
    /// `POSIX_FADV_DONTNEED` on the file) at the point the gate runs. A
    /// filesystem whose page cache `fadvise` cannot drop (tmpfs) leaves the
    /// pages resident; the test then has nothing to observe and says so.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_settle_gate_rewarms_what_was_evicted_before_done() {
        let (warm, path) = evicting_plane("settle", 16 << 20);
        let total = warm.total_bytes();
        let report = warm.run(|_| {});
        assert_eq!(report.error, None, "{report:?}");
        assert_eq!(report.snapshot.state, WarmState::Done);
        let evicted = warm.hooks.evicted_at_settle.load(Ordering::Acquire);
        if evicted == 0 {
            eprintln!(
                "skip: {} keeps the pages after DONTNEED; the gate had nothing to re-warm",
                path.display()
            );
            std::fs::remove_file(&path).ok();
            return;
        }
        assert!(
            report.snapshot.settle_rounds >= 1,
            "an evicted window must cost a settle round: {report:?}"
        );
        assert!(
            report.snapshot.rewarmed_bytes >= evicted,
            "every evicted window is re-populated: {report:?}"
        );
        assert_eq!(
            report.snapshot.unsettled_bytes, 0,
            "nothing is left evicted at done: {report:?}"
        );
        assert_eq!(report.snapshot.resident_bytes, total);
        assert!(
            warm.planes[0]
                .mapped
                .evicted_windows(WARM_CHUNK_BYTES)
                .is_empty(),
            "the full scan agrees with the sampled one"
        );
        std::fs::remove_file(&path).ok();
    }

    /// A plane that stayed resident costs the gate one scan and no re-warm.
    #[test]
    fn the_settle_gate_is_one_scan_when_nothing_was_evicted() {
        let (warm, path) = plane("settle-clean", 8 << 20);
        let report = warm.run(|_| {});
        assert_eq!(report.snapshot.state, WarmState::Done);
        assert_eq!(report.snapshot.settle_rounds, 0);
        assert_eq!(report.snapshot.rewarmed_bytes, 0);
        assert_eq!(report.snapshot.unsettled_bytes, 0);
        std::fs::remove_file(&path).ok();
    }

    /// An evicting plane for the settle tests: the fixture is written back
    /// first (a dirty page cannot be dropped) and handed to the pass's
    /// eviction hook.
    #[cfg(target_os = "linux")]
    fn evicting_plane(name: &str, weights_bytes: u64) -> (EngramResidentWarm, PathBuf) {
        let (warm, path) = plane(name, weights_bytes);
        let file = std::fs::File::open(&path).expect("open");
        file.sync_all().expect("fsync the fixture");
        *warm
            .hooks
            .evict_before_settle
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(file);
        (warm, path)
    }

    /// A host that evicts the plane again before every scan never lets the
    /// gate finish. After [`SETTLE_ROUNDS`] re-populations the pass must end
    /// `unsettled` with the evicted bytes, never `done`, and must not hand
    /// the row source a mapping it cannot vouch for: at the old head this
    /// published `done` with `unsettled_bytes > 0` and a populated mapping.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_gate_that_never_settles_ends_unsettled_not_done() {
        let (warm, path) = evicting_plane("settle-exhausted", 16 << 20);
        warm.hooks.evict_every_scan.store(true, Ordering::Release);
        let report = warm.run(|_| {});
        assert_eq!(report.error, None, "{report:?}");
        if warm.hooks.evicted_at_settle.load(Ordering::Acquire) == 0 {
            eprintln!(
                "skip: {} keeps the pages after DONTNEED; the gate had nothing to re-warm",
                path.display()
            );
            std::fs::remove_file(&path).ok();
            return;
        }
        assert_eq!(report.snapshot.state, WarmState::Unsettled, "{report:?}");
        assert!(!report.snapshot.done());
        assert_eq!(report.snapshot.settle_rounds, SETTLE_ROUNDS, "{report:?}");
        assert!(report.snapshot.unsettled_bytes > 0, "{report:?}");
        assert!(
            !warm.planes[0].mapped.is_populated(),
            "an unsettled pass must leave the row cache in front of the mapping"
        );
        assert_eq!(
            warm.published_snapshot().state,
            WarmState::Unsettled,
            "/health reads the published state"
        );
        std::fs::remove_file(&path).ok();
    }

    /// A cancel (SIGINT) that lands while the gate re-populates must end the
    /// pass `cancelled`: the walk read every byte, but the gate did not
    /// finish, so `done` would claim residency nobody checked.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_cancel_inside_the_settle_gate_is_not_done() {
        let (warm, path) = evicting_plane("settle-cancel", 16 << 20);
        warm.hooks.cancel_in_settle.store(true, Ordering::Release);
        let report = warm.run(|_| {});
        assert_eq!(report.error, None, "{report:?}");
        if warm.hooks.evicted_at_settle.load(Ordering::Acquire) == 0 {
            eprintln!(
                "skip: {} keeps the pages after DONTNEED; the gate had nothing to re-warm",
                path.display()
            );
            std::fs::remove_file(&path).ok();
            return;
        }
        assert_eq!(report.snapshot.state, WarmState::Cancelled, "{report:?}");
        assert_eq!(
            report.snapshot.warmed_bytes,
            warm.total_bytes(),
            "the walk itself finished"
        );
        assert_eq!(
            report.snapshot.rewarmed_bytes, 0,
            "the cancel stops the gate before its first re-populate"
        );
        assert!(report.snapshot.unsettled_bytes > 0, "{report:?}");
        assert!(!warm.planes[0].mapped.is_populated());
        std::fs::remove_file(&path).ok();
    }

    /// A lock reservation the pass did not use is returned when the pass
    /// ends, so a later rank's admission can use it.
    #[test]
    fn a_warm_returns_its_lock_reservation() {
        let _serial = LOCK_COUNTERS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (warm, path) = plane("reservation", 64 << 10);
        // `PageLock::Off`: the pass locks nothing, so a reservation held
        // for it is returned in full at the end of the pass.
        warm.hold_lock_reservation(1 << 20);
        assert_eq!(warm.lock_hold.reserved.load(Ordering::Acquire), 1 << 20);
        let report = warm.run(|_| {});
        assert_eq!(report.snapshot.state, WarmState::Done);
        assert_eq!(warm.lock_hold.reserved.load(Ordering::Acquire), 0);
        std::fs::remove_file(&path).ok();
    }

    /// The residency probe is what `/metrics` reports, so it has to move with
    /// the mapping's pages. The plane is sparse, so no page of it is in the
    /// page cache until the pass populates it.
    #[test]
    fn the_residency_probe_moves_with_the_pages_the_pass_read() {
        let (warm, path) = sparse_plane("resident", 4 << 20);
        let plane = &warm.planes[0];
        assert_eq!(
            plane.mapped.resident_bytes(),
            0,
            "a sparse, never-read plane must sample as empty"
        );
        let total = warm.total_bytes();
        let report = warm.run(|_| {});
        assert_eq!(report.snapshot.state, WarmState::Done);
        assert_eq!(
            report.snapshot.resident_bytes, total,
            "every byte the pass read must be resident in the mapping"
        );
        std::fs::remove_file(&path).ok();
    }

    /// The pass must populate the request mapping's page tables, not just the
    /// page cache. `mincore` cannot tell the two apart (a `pread` warms the
    /// page cache but a fresh mapping's first access still faults), so this
    /// reads the mapping's `Rss` from `/proc/self/smaps`: a mapping whose PTEs
    /// are installed counts its pages there, and one warmed only by a file read
    /// counts zero. The plane is sparse, so it starts with neither.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_warm_populates_the_request_mappings_page_tables() {
        let (warm, path) = sparse_plane("mapping-pte", 4 << 20);
        let total = warm.total_bytes();
        let (addr, _) = warm.planes[0].mapped.mapping_extent();
        assert_eq!(
            mapped_rss(addr),
            0,
            "a sparse mapping no thread has touched must map no page"
        );
        let report = warm.run(|_| {});
        assert_eq!(report.snapshot.state, WarmState::Done, "{report:?}");
        assert_eq!(report.snapshot.warmed_bytes, total);
        assert_eq!(report.snapshot.resident_bytes, total);
        assert!(
            mapped_rss(addr) >= total,
            "the pass must install the mapping's page tables (Rss {} of {total} B)",
            mapped_rss(addr)
        );
        std::fs::remove_file(&path).ok();
    }

    /// Two ranks map the same package shard with separate `mmap`s: the page
    /// cache is shared, the page tables are not. A pass must install only its
    /// own mapping's entries; the second mapping needs its own pass, which is
    /// why `covers` keys on the mapping identity.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_warm_populates_each_mapping_it_is_planned_with() {
        let dir =
            std::env::temp_dir().join(format!("engram-resident-two-maps-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("sparse.bin");
        let weights_bytes: u64 = 4 << 20;
        let rows = weights_bytes.div_ceil(16);
        let file = std::fs::File::create(&path).expect("create");
        file.set_len(rows * 18).expect("sparse length");
        drop(file);
        let first = EngramResidentWarm::new(vec![mapped_plane(&path, weights_bytes)], uncapped());
        let second = EngramResidentWarm::new(vec![mapped_plane(&path, weights_bytes)], uncapped());
        let (a, _) = first.planes[0].mapped.mapping_extent();
        let (b, _) = second.planes[0].mapped.mapping_extent();
        assert_ne!(a, b, "the test needs two mappings");
        assert_eq!(mapped_rss(a), 0);
        assert_eq!(mapped_rss(b), 0);
        let report = first.run(|_| {});
        assert_eq!(report.snapshot.state, WarmState::Done, "{report:?}");
        assert!(mapped_rss(a) >= weights_bytes);
        assert_eq!(
            mapped_rss(b),
            0,
            "populating one mapping must not install another mapping's entries"
        );
        let report = second.run(|_| {});
        assert_eq!(report.snapshot.state, WarmState::Done, "{report:?}");
        assert!(mapped_rss(b) >= weights_bytes);
        std::fs::remove_file(&path).ok();
    }

    /// The mapped `Rss` of the VMA containing `addr`, from `/proc/self/smaps`.
    #[cfg(target_os = "linux")]
    fn mapped_rss(addr: usize) -> u64 {
        let text = std::fs::read_to_string("/proc/self/smaps").expect("smaps");
        let mut inside = false;
        for line in text.lines() {
            if let Some((range, _)) = line.split_once(' ') {
                if let Some((start, end)) = range.split_once('-') {
                    if let (Ok(start), Ok(end)) =
                        (u64::from_str_radix(start, 16), u64::from_str_radix(end, 16))
                    {
                        inside = start <= addr as u64 && (addr as u64) < end;
                        continue;
                    }
                }
            }
            if inside {
                if let Some(value) = line.strip_prefix("Rss:") {
                    return value
                        .trim()
                        .trim_end_matches(" kB")
                        .parse::<u64>()
                        .unwrap_or(0)
                        * 1024;
                }
            }
        }
        0
    }

    /// `/health` must never report `done` with the previous pass's sample: the
    /// final sample is published before the terminal state word, so a poller
    /// that observes `done` also observes the finished `resident_bytes`.
    ///
    /// Probe `/health` immediately before publication of the final sample,
    /// when an early `done` would expose the previous value.
    #[test]
    fn health_cannot_observe_done_before_the_final_sample_is_published() {
        let (mut warm, path) = sparse_plane("done-order", 4 << 20);
        let total = warm.total_bytes();
        warm.hooks.before_final_publish = Some(|warm| {
            let snapshot = warm.published_snapshot();
            assert_eq!(snapshot.warmed_bytes, warm.total_bytes());
            assert_eq!(snapshot.state, WarmState::Running, "{snapshot:?}");
        });
        let report = warm.run(|_| {});
        assert_eq!(report.snapshot.state, WarmState::Done);
        let observed = warm.published_snapshot();
        assert_eq!(observed.state, WarmState::Done);
        assert_eq!(observed.resident_bytes, total);
        std::fs::remove_file(&path).ok();
    }

    /// A second independent mapping of an existing sparse file's weight plane.
    fn mapped_plane(path: &std::path::Path, weights_bytes: u64) -> WarmPlane {
        let weight_row = 16u64;
        let scale_row = 2u64;
        let rows = weights_bytes.div_ceil(weight_row);
        let weights_span = PlaneRef {
            offset: 0,
            bytes: rows * weight_row,
        };
        let scales_span = PlaneRef {
            offset: weights_span.bytes,
            bytes: rows * scale_row,
        };
        let source = RowSource::mapped(
            1,
            rows,
            weight_row,
            scale_row,
            weights_span,
            scales_span,
            std::fs::File::open(path).expect("open"),
        )
        .expect("mapped source");
        WarmPlane {
            file: path.to_path_buf(),
            offset: 0,
            bytes: weights_span.bytes,
            mapped: source.mapped_weights().expect("mapped weights"),
        }
    }

    /// A plane whose bytes are a hole: mapped, never in the page cache.
    fn sparse_plane(name: &str, weights_bytes: u64) -> (EngramResidentWarm, PathBuf) {
        let dir =
            std::env::temp_dir().join(format!("engram-resident-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("sparse.bin");
        let weight_row = 16u64;
        let scale_row = 2u64;
        let rows = weights_bytes.div_ceil(weight_row);
        let file = std::fs::File::create(&path).expect("create");
        file.set_len(rows * (weight_row + scale_row))
            .expect("sparse length");
        drop(file);
        let weights_span = PlaneRef {
            offset: 0,
            bytes: rows * weight_row,
        };
        let scales_span = PlaneRef {
            offset: weights_span.bytes,
            bytes: rows * scale_row,
        };
        let source = RowSource::mapped(
            1,
            rows,
            weight_row,
            scale_row,
            weights_span,
            scales_span,
            std::fs::File::open(&path).expect("open"),
        )
        .expect("mapped source");
        let plane = WarmPlane {
            file: path.clone(),
            offset: 0,
            bytes: weights_span.bytes,
            mapped: source.mapped_weights().expect("mapped weights"),
        };
        (EngramResidentWarm::new(vec![plane], uncapped()), path)
    }

#[test]
fn multi_plane_unpaced_parallel_warm_populates_and_honors_cancel() {
    use std::io::Write;
    let dir = std::env::temp_dir().join(format!(
        "engram-resident-multi-plane-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("dir");
    let plane_bytes: u64 = 64 * 1024;
    let weight_row = 16u64;
    let scale_row = 2u64;
    let rows = plane_bytes / weight_row;
    let mut paths = Vec::new();
    let weights = vec![0x5Au8; plane_bytes as usize];
    let scales = vec![7u8; (rows * scale_row) as usize];
    for p in 0..4 {
        let path = dir.join(format!("plane-{p}.bin"));
        let mut f = std::fs::File::create(&path).expect("create");
        f.write_all(&weights).expect("weights");
        f.write_all(&scales).expect("scales");
        paths.push(path);
    }

    let planes: Vec<WarmPlane> = paths.iter().map(|p| map_weights(p, plane_bytes)).collect();
    let policy = WarmPolicy {
        bytes_per_second: 0,
        chunk_bytes: 8 * 1024,
        page_lock: PageLock::Off,
    };
    let warm = EngramResidentWarm::new(planes, policy);
    let total = warm.total_bytes();
    let report = warm.run(|_| {});
    assert_eq!(report.error, None, "{report:?}");
    assert_eq!(report.snapshot.state, WarmState::Done);
    assert_eq!(report.snapshot.warmed_bytes, total);
    assert_eq!(report.snapshot.resident_bytes, total);
    assert!(warm.planes.iter().all(|p| p.mapped.is_populated()));

    // A pre-canceled multi-plane warm stops before warming the planes.
    let planes: Vec<WarmPlane> = paths.iter().map(|p| map_weights(p, plane_bytes)).collect();
    let cancelled = EngramResidentWarm::new(planes, policy);
    cancelled.cancel();
    let report = cancelled.run(|_| {});
    assert_eq!(report.error, None, "{report:?}");
    assert_eq!(report.snapshot.state, WarmState::Cancelled);
    assert_eq!(report.snapshot.warmed_bytes, 0);
    assert!(cancelled.planes.iter().all(|p| !p.mapped.is_populated()));

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(target_os = "linux")]
#[test]
fn batched_parallel_mlock_locks_all_planes_with_reduced_syscalls_and_multi_batch_frontier() {
    use std::io::Write;
    let _serial = LOCK_COUNTERS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = std::env::temp_dir().join(format!(
        "engram-resident-batched-mlock-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("dir");

    let write_plane = |name: &str, bytes: u64| -> PathBuf {
        let path = dir.join(name);
        let weight_row = 16u64;
        let scale_row = 2u64;
        let rows = bytes / weight_row;
        let mut f = std::fs::File::create(&path).expect("create");
        f.write_all(&vec![0xA5u8; bytes as usize]).expect("weights");
        f.write_all(&vec![3u8; (rows * scale_row) as usize])
            .expect("scales");
        path
    };

    // Case 1: 4 planes x 256 KiB, chunk = 16 KiB (64 chunks -> 16 stripes).
    // With default 256 MiB batch, each plane locks once at completion (<= 4
    // mlock syscalls instead of 64).
    let paths_small: Vec<PathBuf> = (0..4)
        .map(|i| write_plane(&format!("small-{i}.bin"), 256 << 10))
        .collect();
    let planes: Vec<WarmPlane> = paths_small
        .iter()
        .map(|p| map_weights(p, 256 << 10))
        .collect();
    let policy = WarmPolicy {
        bytes_per_second: 0,
        chunk_bytes: 16 << 10,
        page_lock: PageLock::On,
    };
    let warm = EngramResidentWarm::new(planes, policy);
    let total = warm.total_bytes();
    let report = warm.run(|_| {});
    if let Some(error) = report.lock_error {
        eprintln!("skip: this host refuses mlock ({error})");
        drop(warm);
        let _ = std::fs::remove_dir_all(&dir);
        return;
    }
    assert_eq!(report.error, None, "{report:?}");
    assert_eq!(report.snapshot.state, WarmState::Done);
    assert_eq!(report.snapshot.warmed_bytes, total);
    assert_eq!(report.snapshot.locked_bytes, total);
    assert_eq!(report.snapshot.resident_bytes, total);
    assert!(warm.planes.iter().all(|p| p.mapped.is_populated()));
    let calls_case1 = warm.hooks.lock_calls.load(Ordering::Acquire);
    assert!(
        (1..=4).contains(&calls_case1),
        "expected <= 4 batched mlock calls for 4 planes (64 chunks), got {calls_case1}"
    );
    drop(warm);
    assert_eq!(LOCK_HELD.load(Ordering::Acquire), 0);

    // Case 2: Multi-batch contiguous frontier advancement: 2 planes x 1 MiB,
    // chunk = 16 KiB (128 chunks -> 32 stripes), batch = 256 KiB.
    let paths_multi: Vec<PathBuf> = (0..2)
        .map(|i| write_plane(&format!("multi-{i}.bin"), 1 << 20))
        .collect();
    let planes: Vec<WarmPlane> = paths_multi
        .iter()
        .map(|p| map_weights(p, 1 << 20))
        .collect();
    let warm = EngramResidentWarm::new(planes, policy);
    warm.hooks
        .mlock_batch_bytes
        .store(256 << 10, Ordering::Release);
    let total = warm.total_bytes();
    let report = warm.run(|_| {});
    assert_eq!(report.error, None, "{report:?}");
    assert_eq!(report.lock_error, None, "{report:?}");
    assert_eq!(report.snapshot.state, WarmState::Done);
    assert_eq!(report.snapshot.locked_bytes, total);
    assert_eq!(report.snapshot.resident_bytes, total);
    let calls_case2 = warm.hooks.lock_calls.load(Ordering::Acquire);
    assert!(
        (2..=8).contains(&calls_case2),
        "expected 2..=8 batched mlock calls for 2 x 1 MiB at 256 KiB batch (128 chunks), got {calls_case2}"
    );
    drop(warm);
    assert_eq!(LOCK_HELD.load(Ordering::Acquire), 0);

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(target_os = "linux")]
#[test]
fn parallel_settle_rewarms_multiple_evicted_planes_and_honors_cancel() {
    use std::io::Write;
    let dir = std::env::temp_dir().join(format!(
        "engram-resident-par-settle-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("dir");

    let plane_bytes = 4u64 << 20;
    let weight_row = 16u64;
    let scale_row = 2u64;
    let rows = plane_bytes / weight_row;
    let weights = vec![0x5Au8; plane_bytes as usize];
    let scales = vec![7u8; (rows * scale_row) as usize];
    let mut paths = Vec::new();
    for p in 0..4 {
        let path = dir.join(format!("settle-{p}.bin"));
        let mut f = std::fs::File::create(&path).expect("create");
        f.write_all(&weights).expect("weights");
        f.write_all(&scales).expect("scales");
        f.sync_all().expect("fsync");
        paths.push(path);
    }

    let policy = WarmPolicy {
        bytes_per_second: 0,
        chunk_bytes: 256 << 10,
        page_lock: PageLock::Off,
    };
    let planes: Vec<WarmPlane> = paths.iter().map(|p| map_weights(p, plane_bytes)).collect();
    let warm = EngramResidentWarm::new(planes, policy);
    let total = warm.total_bytes();
    for (plane, path) in warm.planes.iter().zip(&paths) {
        let f = std::fs::File::open(path).expect("open");
        plane.mapped.evict(&f).expect("evict");
    }

    // Verify `evicted_windows_range` matches full `evicted_windows` exactly
    // across arbitrary window-aligned slice boundaries.
    let full = warm.planes[0].mapped.evicted_windows(256 << 10);
    let mut sharded = Vec::new();
    for slice in 0..4u64 {
        let start = slice * (1 << 20);
        let end = (slice + 1) * (1 << 20);
        sharded.extend(warm.planes[0].mapped.evicted_windows_range(start, end, 256 << 10));
    }
    assert_eq!(sharded, full, "sharded mincore must match full scan exactly");

    if full.is_empty() {
        eprintln!("skip: tmpfs/host keeps pages after DONTNEED");
        let _ = std::fs::remove_dir_all(&dir);
        return;
    }

    let state = warm.settle().expect("settle");
    assert_eq!(state, WarmState::Done);
    assert_eq!(warm.rewarmed.load(Ordering::Acquire), total);
    assert_eq!(warm.unsettled.load(Ordering::Acquire), 0);
    assert!(warm
        .planes
        .iter()
        .all(|p| p.mapped.evicted_windows(256 << 10).is_empty()));
    drop(warm);

    // Verify cancel_in_settle stops parallel settle before any re-populate.
    let planes: Vec<WarmPlane> = paths.iter().map(|p| map_weights(p, plane_bytes)).collect();
    let cancelled = EngramResidentWarm::new(planes, policy);
    for (plane, path) in cancelled.planes.iter().zip(&paths) {
        let f = std::fs::File::open(path).expect("open");
        plane.mapped.evict(&f).expect("evict");
    }
    cancelled.hooks.cancel_in_settle.store(true, Ordering::Release);
    let state = cancelled.settle().expect("cancelled settle");
    assert_eq!(state, WarmState::Cancelled);
    assert_eq!(cancelled.rewarmed.load(Ordering::Acquire), 0);

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(target_os = "linux")]
#[test]
fn shared_mapping_lock_sharer_reports_shares_lock_owner_mapping() {
    let _serial = LOCK_COUNTERS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let requested = WarmPolicy {
        bytes_per_second: 0,
        chunk_bytes: WARM_CHUNK_BYTES,
        page_lock: PageLock::Requested,
    };
    let plane_bytes = 64u64 << 10;
    let host = || {
        let held = LOCK_HELD.load(Ordering::Acquire);
        HostMemory {
            available: Some(1 << 40),
            cgroup: CgroupHeadroom::Unlimited,
            lock_limit: Some(u64::MAX),
            locked_vm: Some(held),
        }
    };
    let (first, path) = plane("shared-mapping-owner", plane_bytes);
    let shared_plane = first.into_planes();
    let shared_clone = vec![WarmPlane {
        file: shared_plane[0].file.clone(),
        offset: shared_plane[0].offset,
        bytes: shared_plane[0].bytes,
        mapped: shared_plane[0].mapped.clone(),
    }];
    let distinct_map = vec![map_weights(&path, plane_bytes)];

    let WarmPlan::Planned(owner) = admit(shared_plane, requested, 0, host).expect("owner admit")
    else {
        panic!("expected planned owner");
    };
    assert_eq!(owner.policy().page_lock, PageLock::On);
    assert!(
        !owner.shares_lock_owner_mapping(),
        "the PageLock::On owner never skips itself"
    );

    let WarmPlan::Planned(sharer_same_map) =
        admit(shared_clone, requested, 1, host).expect("same-map sharer admit")
    else {
        panic!("expected planned same-map sharer");
    };
    assert_eq!(
        sharer_same_map.policy().page_lock,
        PageLock::Shared { rank: 0 }
    );
    assert!(
        sharer_same_map.shares_lock_owner_mapping(),
        "a PageLock::Shared warm over the exact same Arc<MappedPlane> must report shared owner mapping"
    );
    assert!(owner.covers(&sharer_same_map));

    let WarmPlan::Planned(sharer_distinct_map) =
        admit(distinct_map, requested, 2, host).expect("distinct-map sharer admit")
    else {
        panic!("expected planned distinct-map sharer");
    };
    assert_eq!(
        sharer_distinct_map.policy().page_lock,
        PageLock::Shared { rank: 0 }
    );
    assert!(
        !sharer_distinct_map.shares_lock_owner_mapping(),
        "a distinct mmap over the same file extent still needs its own PTE population"
    );
    assert!(!owner.covers(&sharer_distinct_map));

    drop(sharer_distinct_map);
    drop(sharer_same_map);
    drop(owner);
    let _ = std::fs::remove_file(&path);
}
