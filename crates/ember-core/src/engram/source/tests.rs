//! The `source` tests, moved out of `source.rs` unchanged.
    use super::*;

    const ROWS: u64 = 32;
    const WEIGHT_ROW: u64 = 16;
    const SCALE_ROW: u64 = 2;

    /// Pattern planes: weights of row r are r repeated WEIGHT_ROW times,
    /// scales are r repeated SCALE_ROW times — byte equality is then a row
    /// identity check.
    fn pattern_planes() -> (Vec<u8>, Vec<u8>) {
        let mut weights = Vec::new();
        let mut scales = Vec::new();
        for row in 0..ROWS {
            for _ in 0..WEIGHT_ROW {
                weights.push(row as u8);
            }
            for _ in 0..SCALE_ROW {
                scales.push(row as u8);
            }
        }
        (weights, scales)
    }

    fn ram_source() -> RowSource {
        let (weights, scales) = pattern_planes();
        RowSource::ram(1, ROWS, WEIGHT_ROW, SCALE_ROW, weights, scales).expect("ram source")
    }

    #[test]
    fn ram_staging_is_compact_ordered_and_byte_equal() {
        let mut source = ram_source();
        let (weights, scales) = source.stage(&[3, 5, 3, 0, 9]).expect("stage");
        assert_eq!(weights.len(), 5 * WEIGHT_ROW as usize);
        assert_eq!(scales.len(), 5 * SCALE_ROW as usize);
        for (position, row) in [3u64, 5, 3, 0, 9].iter().enumerate() {
            let weight_row = vec![*row as u8; WEIGHT_ROW as usize];
            let scale_row = vec![*row as u8; SCALE_ROW as usize];
            let at = position * WEIGHT_ROW as usize;
            assert_eq!(&weights[at..at + WEIGHT_ROW as usize], &weight_row);
            let at = position * SCALE_ROW as usize;
            assert_eq!(&scales[at..at + SCALE_ROW as usize], &scale_row);
        }
        // The duplicate row 3 appears at both of its positions, not once.
        assert_eq!(
            &weights[0..WEIGHT_ROW as usize],
            &weights[2 * WEIGHT_ROW as usize..3 * WEIGHT_ROW as usize]
        );
        assert_ne!(
            &weights[0..1],
            &weights[WEIGHT_ROW as usize..WEIGHT_ROW as usize + 1]
        );
    }

    #[test]
    fn out_of_range_rows_are_refused() {
        let mut source = ram_source();
        let error = source.stage(&[ROWS]).expect_err("row past the plane");
        assert!(error.to_string().contains("outside its"), "{}", error);
    }

    #[test]
    fn recency_keeps_a_hit_and_pins_survive_a_full_cache() {
        let mut cache = RowCache::new(2);
        cache.insert(1, vec![1], vec![1]);
        cache.insert(2, vec![2], vec![2]);
        // Touch row 1, then insert row 3: the least-recently-used row 2 goes.
        assert!(cache.get(1).is_some());
        cache.insert(3, vec![3], vec![3]);
        assert!(cache.get(2).is_none(), "row 2 was least recently used");
        assert!(cache.get(1).is_some());
        // Pin a row past the bound: it must survive until the gather that
        // owns it is consumed.
        let mut cache = RowCache::new(1);
        cache.insert(7, vec![7], vec![7]);
        let pinned = cache.pin(&[7]);
        assert_eq!(pinned, vec![7]);
        cache.insert(8, vec![8], vec![8]);
        assert!(cache.get(7).is_some(), "a pinned row is never evicted");
        cache.unpin(&pinned);
        cache.insert(9, vec![9], vec![9]);
        assert!(cache.get(7).is_none(), "unpinned rows become evictable");
        assert!(cache.get(9).is_some(), "the newcomer survives the trim");
    }

    /// A populated mapping makes the cache unreachable: the rows a mid-pass
    /// request inserted must be released, but a row an in-flight gather pinned
    /// must survive until its guard drops.
    #[test]
    fn clearing_unpinned_rows_keeps_a_pin() {
        let mut cache = RowCache::new(8);
        for row in 0..5u64 {
            cache.insert(row, vec![row as u8], vec![row as u8]);
        }
        let pinned = cache.pin(&[2]);
        assert_eq!(pinned, vec![2]);
        assert_eq!(cache.clear_unpinned(), 4);
        assert_eq!(cache.clear_unpinned(), 0);
        assert!(cache.get(2).is_some(), "a pinned row survives the clear");
        assert!(cache.get(0).is_none(), "an unpinned row is released");
        cache.unpin(&pinned);
    }

    #[test]
    fn duplicate_rows_are_read_once() {
        let mut source = ram_source();
        source.stage(&[7, 7, 7]).expect("stage");
        assert_eq!(source.stats.row_reads, 1, "one row read for three asks");
        assert_eq!(source.stats.reads, 0, "a RAM plane issues no file reads");
    }

    /// A stop between two coalesced runs stages nothing and reads no further.
    ///
    /// This is the SIGINT shape: the Engram mailbox worker's gather runs on a
    /// thread the drain joins, so it must return between runs instead of
    /// reading the rest of the prompt's rows. Before the stop check the same
    /// call read all four runs and returned `Ok` (see docs/601 §6's mutation
    /// row).
    #[test]
    fn a_stopped_gather_reads_no_further_run() {
        let (mut source, path) = disk_source("stop-run", false);
        let calls = std::cell::Cell::new(0u32);
        let stop = || {
            calls.set(calls.get() + 1);
            calls.get() > 1
        };
        // 0, 2, 4 and 6 are not adjacent, so each is its own coalesced run.
        let Err(error) = source.stage_until(&[0, 2, 4, 6], &stop) else {
            panic!(
                "a stopped gather must fail; it read {} row(s)",
                source.stats.row_reads
            );
        };
        assert!(
            error.to_string().contains("gather stopped"),
            "the refusal names the stopped gather: {error}"
        );
        assert_eq!(
            source.stats.row_reads, 1,
            "the first run was read; the stop must land before the second"
        );
        std::fs::remove_file(&path).ok();
    }

    /// A stop inside one long run lands at a chunk boundary, not at the end.
    ///
    /// A coalesced run can cover tens of megabytes; one `pread` of that size is
    /// not interruptible. With a 1 MiB weight row and a 4 MiB chunk a run of
    /// eight rows is two chunks, so a stop on the second consult leaves the
    /// first four rows read — not all eight.
    #[test]
    fn a_stopped_gather_leaves_a_long_run_at_its_chunk() {
        const BIG_ROW: u64 = 1 << 20;
        let rows = 8u64;
        let mut source = RowSource::ram(
            1,
            rows,
            BIG_ROW,
            8,
            vec![0u8; (rows * BIG_ROW) as usize],
            vec![0u8; (rows * 8) as usize],
        )
        .expect("a wide-row RAM source");
        let calls = std::cell::Cell::new(0u32);
        let stop = || {
            calls.set(calls.get() + 1);
            calls.get() > 1
        };
        let Err(error) = source.stage_until(&[0, 1, 2, 3, 4, 5, 6, 7], &stop) else {
            panic!(
                "a stopped gather must fail; it read {} row(s)",
                source.stats.row_reads
            );
        };
        assert!(error.to_string().contains("gather stopped"), "{error}");
        assert_eq!(
            source.stats.row_reads, 4,
            "one chunk of the eight-row run, not the whole run"
        );
    }

    /// A disk source over both pattern planes in one file, optionally one
    /// byte short.
    fn disk_source(name: &str, truncate: bool) -> (RowSource, std::path::PathBuf) {
        let dir = std::env::temp_dir().join(format!("engram-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("planes.bin");
        let (weights, scales) = pattern_planes();
        let mut file = Vec::new();
        file.extend_from_slice(&weights);
        file.extend_from_slice(&scales);
        if truncate {
            file.pop();
        }
        std::fs::write(&path, &file).expect("write planes");
        let planes = std::fs::OpenOptions::new()
            .read(true)
            .open(&path)
            .expect("open");
        let source = RowSource::disk(
            1,
            ROWS,
            WEIGHT_ROW,
            SCALE_ROW,
            PlaneRef {
                offset: 0,
                bytes: weights.len() as u64,
            },
            PlaneRef {
                offset: weights.len() as u64,
                bytes: scales.len() as u64,
            },
            planes,
        )
        .expect("disk source");
        (source, path)
    }

    /// A file holding the pattern planes after `padding` zero bytes, so the
    /// weight plane can start at an unaligned offset. Returns the file path and
    /// the two plane extents.
    fn write_planes_file(name: &str, padding: usize) -> (std::path::PathBuf, PlaneRef, PlaneRef) {
        let dir = std::env::temp_dir().join(format!("engram-mapped-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("planes.bin");
        let (weights, scales) = pattern_planes();
        let mut file = vec![0u8; padding];
        file.extend_from_slice(&weights);
        let weights_offset = padding as u64;
        let scales_offset = weights_offset + weights.len() as u64;
        file.extend_from_slice(&scales);
        std::fs::write(&path, &file).expect("write planes");
        (
            path,
            PlaneRef {
                offset: weights_offset,
                bytes: weights.len() as u64,
            },
            PlaneRef {
                offset: scales_offset,
                bytes: scales.len() as u64,
            },
        )
    }

    fn open_planes(path: &std::path::Path) -> File {
        std::fs::OpenOptions::new()
            .read(true)
            .open(path)
            .expect("open planes")
    }

    /// A `RowSource::mapped` over both pattern planes of a fresh file.
    fn mapped_source(name: &str, padding: usize) -> (RowSource, std::path::PathBuf) {
        let (path, weights, scales) = write_planes_file(name, padding);
        let source = RowSource::mapped(
            1,
            ROWS,
            WEIGHT_ROW,
            SCALE_ROW,
            weights,
            scales,
            open_planes(&path),
        )
        .expect("mapped source");
        (source, path)
    }

    /// A file holding two planes over `rows` rows, after `padding` zero bytes.
    /// Every row has a distinct byte pattern, so a read that crosses a plane
    /// boundary changes the bytes rather than repeating the last row.
    fn write_wide_planes_file(
        name: &str,
        rows: u64,
        weight_row: u64,
        scale_row: u64,
        padding: usize,
    ) -> (std::path::PathBuf, PlaneRef, PlaneRef) {
        let dir = std::env::temp_dir().join(format!("engram-wide-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("planes.bin");
        let plane = |row_bytes: u64| {
            let mut bytes = vec![0u8; (rows * row_bytes) as usize];
            for row in 0..rows {
                for byte in 0..row_bytes {
                    bytes[(row * row_bytes + byte) as usize] = (row as u8)
                        .wrapping_mul(17)
                        .wrapping_add((byte as u8).wrapping_mul(3));
                }
            }
            bytes
        };
        let weights = plane(weight_row);
        let scales = plane(scale_row);
        let mut file = vec![0u8; padding];
        let weights_offset = padding as u64;
        file.extend_from_slice(&weights);
        let scales_offset = weights_offset + weights.len() as u64;
        file.extend_from_slice(&scales);
        std::fs::write(&path, &file).expect("write planes");
        (
            path,
            PlaneRef {
                offset: weights_offset,
                bytes: weights.len() as u64,
            },
            PlaneRef {
                offset: scales_offset,
                bytes: scales.len() as u64,
            },
        )
    }

    #[test]
    fn mapped_rows_match_disk_reads() {
        let rows = [3u64, 5, 3, 0, 9];
        let (path, weights, scales) = write_planes_file("match", 0);
        let mut disk = RowSource::disk(
            1,
            ROWS,
            WEIGHT_ROW,
            SCALE_ROW,
            weights,
            scales,
            open_planes(&path),
        )
        .expect("disk source");
        let mut mapped = RowSource::mapped(
            1,
            ROWS,
            WEIGHT_ROW,
            SCALE_ROW,
            weights,
            scales,
            open_planes(&path),
        )
        .expect("mapped source");

        let (disk_weights, disk_scales) = disk.stage(&rows).expect("disk stage");
        let (mapped_weights, mapped_scales) = mapped.stage(&rows).expect("mapped stage");
        assert_eq!(mapped_weights, disk_weights, "weight bytes and order");
        assert_eq!(mapped_scales, disk_scales, "scale bytes and order");
        assert_eq!(mapped.stats.row_reads, disk.stats.row_reads);
        assert_eq!(mapped.stats.bytes_read, disk.stats.bytes_read);
        assert!(disk.stats.reads > 0, "the disk source preads");
        assert_eq!(mapped.stats.reads, 0, "a mapping issues no file reads");
        assert_eq!(mapped.mapped_weight_bytes, ROWS * WEIGHT_ROW);
        assert!(
            mapped.mapped_weights().is_some(),
            "a mapped source exposes the extent a boot-time warm has to fill"
        );
        std::fs::remove_file(&path).ok();
    }

    /// An evicted page of a populated mapping is a major fault on the thread
    /// that stages the row: `SourceStats::major_faults` counts it, the full
    /// `mincore` scan names its window, and once the page is back neither
    /// does. The weight plane starts mid-page to cover `page_span`'s skew.
    #[cfg(target_os = "linux")]
    #[test]
    fn an_evicted_mapping_counts_major_faults_and_names_its_windows() {
        let rows = 8192u64;
        let (path, weights, scales) = write_wide_planes_file("majflt", rows, 256, 8, 100);
        let file = open_planes(&path);
        file.sync_all().expect("fsync the fixture");
        let mut source = RowSource::mapped(1, rows, 256, 8, weights, scales, open_planes(&path))
            .expect("mapped source");
        let mapped = source.mapped_weights().expect("mapped weights");
        mapped.populate(0, mapped.len()).expect("populate");
        mapped.mark_populated();
        assert!(
            mapped.evicted_windows(64 << 10).is_empty(),
            "a populated plane has no evicted window"
        );
        let ids: Vec<i64> = (0..rows as i64).step_by(97).collect();
        let mut out_weights = vec![0u8; ids.len() * 256];
        let mut out_scales = vec![0u8; ids.len() * 8];
        source
            .stage_ids_into(&ids, &mut out_weights, &mut out_scales, &|| false)
            .expect("stage resident rows");
        assert_eq!(source.stats.major_faults, 0, "resident rows do not fault");

        mapped.evict(&file).expect("evict");
        let windows = mapped.evicted_windows(64 << 10);
        if windows.is_empty() {
            eprintln!("skip: {} keeps its pages after DONTNEED", path.display());
            std::fs::remove_file(&path).ok();
            return;
        }
        assert_eq!(windows[0].0, 0, "windows are plane offsets");
        assert_eq!(
            windows.iter().map(|&(_, len)| len).sum::<u64>(),
            mapped.len(),
            "a dropped plane is evicted in every window"
        );
        source
            .stage_ids_into(&ids, &mut out_weights, &mut out_scales, &|| false)
            .expect("stage evicted rows");
        assert!(
            source.stats.major_faults > 0,
            "an evicted populated mapping must fault on the staging thread"
        );
        let faulted = source.stats.major_faults;
        source
            .stage_ids_into(&ids, &mut out_weights, &mut out_scales, &|| false)
            .expect("stage the rows again");
        assert_eq!(
            source.stats.major_faults, faulted,
            "the faulted pages are resident again"
        );
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn the_cgroup_headroom_counts_reclaimable_page_cache() {
        let gib = 1u64 << 30;
        let stat = format!(
            "anon {}\nfile {}\nactive_file {}\ninactive_file {}\n",
            30 * gib,
            300 * gib,
            200 * gib,
            100 * gib
        );
        let limited = |max: u64, current: u64, stat: &str| {
            cgroup_level_headroom(&format!("{max}\n"), Some(&current.to_string()), Some(stat))
        };
        // 384 GiB limit, 340 GiB charged of which 300 GiB is page cache.
        assert_eq!(
            limited(384 * gib, 340 * gib, &stat),
            CgroupHeadroom::Limited(344 * gib)
        );
        assert_eq!(
            cgroup_level_headroom("max\n", Some("1"), Some(&stat)),
            CgroupHeadroom::Unlimited
        );
        assert_eq!(
            limited(1024, 4096, "active_file 0\n"),
            CgroupHeadroom::Limited(0),
            "an over-limit cgroup has no headroom"
        );
        // 3 KiB over the limit with 3.5 KiB of page cache: reclaiming the
        // cache first pays the overrun, and only the rest is headroom.
        assert_eq!(
            limited(1024, 4096, "active_file 2048\ninactive_file 1536\n"),
            CgroupHeadroom::Limited(512),
            "an over-limit cgroup's page cache first pays the overrun"
        );
        assert_eq!(
            limited(1024, 4096, "active_file 2048\n"),
            CgroupHeadroom::Limited(0),
            "page cache smaller than the overrun leaves nothing"
        );
        assert_eq!(
            limited(1024, 1024, "active_file 4096\n"),
            CgroupHeadroom::Limited(1024),
            "headroom never exceeds the limit"
        );
        // A limited level whose usage cannot be read is unknown, not free.
        assert_eq!(
            cgroup_level_headroom("1024", None, Some(&stat)),
            CgroupHeadroom::Unknown
        );
        assert_eq!(
            cgroup_level_headroom("1024", Some("1"), None),
            CgroupHeadroom::Unknown
        );
        assert_eq!(
            cgroup_level_headroom("garbage", Some("1"), Some(&stat)),
            CgroupHeadroom::Unknown
        );
        // Reclaimable kernel slab (dentry/inode caches from builds/logs) counts
        // as reclaimable headroom; unreclaimable slab does not.
        let slab_stat = format!(
            "anon {}\nfile {}\nactive_file {}\ninactive_file {}\n\
             slab_reclaimable {}\nslab_unreclaimable {}\n",
            120 * gib,
            190 * gib,
            gib,
            5 * gib,
            12 * gib,
            2 * gib,
        );
        assert_eq!(
            limited(448 * gib, 392 * gib, &slab_stat),
            CgroupHeadroom::Limited(74 * gib),
            "slab_reclaimable must count as reclaimable headroom while slab_unreclaimable stays excluded"
        );
        assert_eq!(
            limited(1024, 1024, "active_file 512\nslab_reclaimable 2048\n"),
            CgroupHeadroom::Limited(1024),
            "reclaimable slab headroom still clamps to memory.max"
        );
    }

    /// A v1 (or hybrid) memory controller hides the container's limit from
    /// the v2 files, so it must read as unknown rather than as no limit.
    #[test]
    fn a_cgroup_v1_memory_controller_is_not_read_as_unlimited() {
        assert_eq!(
            cgroup_v2_path("0::/user.slice/ember\n"),
            Some("/user.slice/ember")
        );
        assert_eq!(
            cgroup_v2_path("12:cpu,cpuacct:/docker/x\n0::/docker/x\n"),
            Some("/docker/x"),
            "a v1 hierarchy without the memory controller leaves v2 in charge"
        );
        assert_eq!(
            cgroup_v2_path("9:memory:/docker/x\n0::/docker/x\n"),
            None,
            "a hybrid host's v1 memory controller holds the limit"
        );
        assert_eq!(cgroup_v2_path("4:memory:/docker/x\n"), None, "pure v1");
        assert_eq!(cgroup_v2_path(""), None, "no entry at all");
    }

    #[test]
    fn mapped_reads_refuse_bytes_past_the_plane() {
        let (mut source, path) = mapped_source("bounds", 0);
        let error = source.stage(&[ROWS]).expect_err("row past the plane");
        assert!(error.to_string().contains("outside its"), "{error}");

        // The backing refusal is the same one the other planes use: the plane
        // length, not the mapping's page-rounded length, bounds a read.
        let len = source.weights.len();
        let error = source
            .weights
            .read(len - WEIGHT_ROW + 1, WEIGHT_ROW * 2, "weights", 1)
            .expect_err("read past the plane extent");
        assert!(error.to_string().contains("exceeds its"), "{error}");
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn mapping_a_plane_past_eof_is_refused() {
        let dir = std::env::temp_dir().join(format!("engram-mapped-eof-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("short.bin");
        // A partial final page: mapping to the exact EOF is valid and must not
        // fault, while one declared byte past EOF would SIGBUS on access.
        let len = 4096 + 512 + 64usize;
        std::fs::write(&path, vec![0x5au8; len]).expect("write short file");
        let file = open_planes(&path);

        let error = Backing::map_plane(&file, 0, len as u64 + 1)
            .expect_err("a declared plane past EOF must be refused");
        assert!(
            error.to_string().contains("exceeds its")
                && error.to_string().contains("SIGBUS"),
            "{error}"
        );
        let error = Backing::map_plane(&file, 4096, (len - 4096) as u64 + 1)
            .expect_err("an unaligned plane past EOF must be refused");
        assert!(error.to_string().contains("exceeds its"), "{error}");

        let exact = Backing::map_plane(&file, 4096 + 512, 64).expect("plane ending at EOF maps");
        assert!(matches!(exact, Backing::Mapped { .. }));
        let whole = Backing::map_plane(&file, 0, len as u64).expect("whole file maps");
        assert!(matches!(whole, Backing::Mapped { .. }));
        std::fs::remove_file(&path).ok();
        std::fs::remove_dir(&dir).ok();
    }

    #[test]
    fn mapping_is_page_aligned_for_an_unaligned_plane_offset() {
        let padding = 4096 + 128;
        let (path, weights, scales) = write_planes_file("unaligned", padding);
        assert_ne!(
            weights.offset % page_size(),
            0,
            "the fixture plane is unaligned"
        );
        let mut disk = RowSource::disk(
            1,
            ROWS,
            WEIGHT_ROW,
            SCALE_ROW,
            weights,
            scales,
            open_planes(&path),
        )
        .expect("disk source");
        let mut mapped = RowSource::mapped(
            1,
            ROWS,
            WEIGHT_ROW,
            SCALE_ROW,
            weights,
            scales,
            open_planes(&path),
        )
        .expect("mapped source");

        let rows = [1u64, 2, 6, ROWS - 1];
        let (disk_weights, disk_scales) = disk.stage(&rows).expect("disk stage");
        let (mapped_weights, mapped_scales) = mapped.stage(&rows).expect("mapped stage");
        assert_eq!(mapped_weights, disk_weights);
        assert_eq!(mapped_scales, disk_scales);

        match &mapped.weights {
            Backing::Mapped { map, base, .. } => {
                assert_eq!(map.map_start % page_size(), 0, "mmap offset alignment");
                assert_eq!(map.map_start, weights.offset & !(page_size() - 1));
                assert!(*base >= map.map_start);
            }
            other => panic!("expected a mapped weight plane, got {other:?}"),
        }
        // `mincore` and `mlock` require page-aligned addresses: an unaligned
        // plane's covering pages must still be probed, not refused with EINVAL.
        let mapped_weights = mapped.mapped_weights().expect("mapped weights");
        assert!(
            mapped_weights.resident_bytes() > 0,
            "an unaligned mapped plane's residency probe must reach its pages"
        );
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn weight_plane_maps_by_default_and_spills_direct_when_disallowed() {
        let (path, weights, _) = write_planes_file("backing-mode", 0);
        let span = crate::payload2::EngramPlaneSpan {
            file: path.clone(),
            offset: weights.offset,
            bytes: weights.bytes,
        };
        let mapped = open_weight_plane(&span).expect("default mapped backing");
        assert!(
            matches!(mapped, Backing::Mapped { .. }),
            "resident weight planes must map by default"
        );
        let (direct, _) =
            open_weight_plane_shared_with(&span, None, false).expect("disk-placed direct backing");
        assert!(
            matches!(direct, Backing::Direct { .. }),
            "disk-placed tables must use direct reads without mapping"
        );
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn repeated_hits_do_not_grow_the_eviction_heap_without_bound() {
        let mut cache = RowCache::new(16);
        cache.insert(1, vec![1], vec![1]);
        for _ in 0..20_000 {
            let _ = cache.get(1);
        }
        assert_eq!(cache.reentered.len(), 0);
        assert_eq!(cache.lru_nodes.len(), cache.rows.len());
    }

    #[test]
    fn source_pins_are_visible_and_released_with_the_guard() {
        let mut source = ram_source();
        source.stage(&[1, 2, 3]).expect("stage");
        let pins = source.pin_rows(&[1, 2]);
        assert_eq!(source.pinned_rows(), 2);
        drop(pins);
        assert_eq!(source.pinned_rows(), 0);
    }

    #[test]
    fn adjacent_rows_coalesce_into_one_read() {
        let (mut source, path) = disk_source("coalesce", false);
        source.stage(&[3, 4, 5, 7]).expect("stage");
        // [3,4,5] is one contiguous run; 7 is another: one file read per
        // plane per run.
        assert_eq!(source.stats.reads, 4);
        assert_eq!(source.stats.row_reads, 4);
        // Boundaries: 5 and 7 are not adjacent, 9 and 10 are — three runs.
        let (mut source, path2) = disk_source("coalesce2", false);
        source.stage(&[5, 7, 9, 10]).expect("stage");
        assert_eq!(source.stats.reads, 6, "runs [5], [7], [9,10]");
        std::fs::remove_file(&path).ok();
        std::fs::remove_file(&path2).ok();
    }

    /// After the boot's resident pass finishes this mapping, a staging call
    /// must read the mapping, not populate or consult the row cache: the
    /// cache would add a copy per row and the first request's insert per row
    /// on top of a page table the pass already filled.
    ///
    /// This is the failing-before test for FIRST REQUEST 4: on the head before
    /// the fix the pass finishes without marking the mapping, so the second
    /// stage is a cache hit (`cache_hits > 0`) instead of a read.
    #[test]
    fn a_warmed_mapping_stages_without_the_row_cache() {
        let (mut source, path) = mapped_source("warm-bypass", 0);
        let mapped = source.mapped_weights().expect("mapped weights");
        let warm = crate::engram::resident::EngramResidentWarm::new(
            vec![crate::engram::resident::WarmPlane {
                file: path.clone(),
                offset: 0,
                bytes: mapped.len(),
                mapped,
            }],
            crate::engram::resident::WarmPolicy {
                bytes_per_second: 0,
                chunk_bytes: crate::engram::resident::WARM_CHUNK_BYTES,
                page_lock: crate::engram::resident::PageLock::Off,
            },
        );
        let report = warm.run(|_| {});
        assert_eq!(
            report.snapshot.state,
            crate::engram::resident::WarmState::Done,
            "{report:?}"
        );

        let rows = [3u64, 5, 3, 0, 9, 11, 12];
        let (first_weights, first_scales) = source.stage(&rows).expect("first stage");
        source.stats = Default::default();
        let (second_weights, second_scales) = source.stage(&rows).expect("second stage");
        assert_eq!(first_weights, second_weights, "weight bytes and order");
        assert_eq!(first_scales, second_scales, "scale bytes and order");
        assert_eq!(
            source.stats.cache_hits, 0,
            "a populated mapping must not consult the row cache"
        );
        assert!(
            source.stats.row_reads > 0,
            "the stage reads the populated mapping"
        );
        std::fs::remove_file(&path).ok();
    }

    /// The direct populated-mapping path must stage exactly the bytes the
    /// cached path stages: request order, duplicates repeated, and every DEAD
    /// id zero-filled.
    #[test]
    fn a_populated_mapping_stages_the_same_bytes_straight_into_a_slice() {
        let ids = [3i64, 5, 3, 0, 9, -1, 7, 7, 2, -5];
        let mut cached = ram_source();
        let (want_weights, want_scales) = cached.stage_ids(&ids).expect("cached stage");

        let (mut direct, path) = mapped_source("direct-bytes", 0);
        direct
            .mapped_weights()
            .expect("mapped weights")
            .mark_populated();
        let mut weights = vec![0u8; ids.len() * WEIGHT_ROW as usize];
        let mut scales = vec![0u8; ids.len() * SCALE_ROW as usize];
        direct
            .stage_ids_into(&ids, &mut weights, &mut scales, &|| false)
            .expect("direct stage");
        assert_eq!(weights, want_weights, "weight bytes and order");
        assert_eq!(scales, want_scales, "scale bytes and order");
        assert_eq!(
            direct.stats.row_reads,
            ids.len() as u64,
            "the direct path reads one row per position"
        );
        std::fs::remove_file(&path).ok();
    }

    /// Four forked readers must produce the same request-order bytes as the
    /// sequential direct path, including duplicate rows and DEAD positions.
    #[test]
    fn a_split_stage_matches_the_sequential_direct_stage() {
        let ids: Vec<i64> = (0..10_000)
            .map(|index| {
                if index % 97 == 0 {
                    -1
                } else {
                    ((index * 37) % 32) as i64
                }
            })
            .collect();
        let (mut sequential, sequential_path) = mapped_source("split-seq", 0);
        sequential
            .mapped_weights()
            .expect("mapped weights")
            .mark_populated();
        let (want_weights, want_scales) = sequential.stage_ids(&ids).expect("sequential");

        let (mut split, split_path) = mapped_source("split-par", 0);
        split
            .mapped_weights()
            .expect("mapped weights")
            .mark_populated();
        let mut weights = vec![0u8; ids.len() * WEIGHT_ROW as usize];
        let mut scales = vec![0u8; ids.len() * SCALE_ROW as usize];
        split
            .stage_ids_parallel_into(&ids, &mut weights, &mut scales, 4, &|| false)
            .expect("split stage");
        assert_eq!(weights, want_weights, "weight bytes and order");
        assert_eq!(scales, want_scales, "scale bytes and order");
        assert_eq!(
            split.stats.row_reads, sequential.stats.row_reads,
            "the split and sequential paths report the same row count"
        );
        std::fs::remove_file(&sequential_path).ok();
        std::fs::remove_file(&split_path).ok();
    }

    /// A stop lands at the next 4 MiB chunk of the direct path too, so a SIGINT
    /// drain is not held by the whole gather.
    #[test]
    fn a_stopped_direct_stage_returns_at_its_next_chunk() {
        let (mut source, path) = mapped_source("direct-stop", 0);
        source
            .mapped_weights()
            .expect("mapped weights")
            .mark_populated();
        let ids = vec![1i64; 300_000];
        let mut weights = vec![0u8; ids.len() * WEIGHT_ROW as usize];
        let mut scales = vec![0u8; ids.len() * SCALE_ROW as usize];
        let calls = std::cell::Cell::new(0u32);
        let stop = || {
            calls.set(calls.get() + 1);
            calls.get() > 1
        };
        let error = source
            .stage_ids_into(&ids, &mut weights, &mut scales, &stop)
            .expect_err("the second chunk must stop");
        assert!(error.to_string().contains("gather stopped"), "{error}");
        std::fs::remove_file(&path).ok();
    }

    /// A destination shorter than the requested rows is refused before any
    /// row is read: the frame it names would otherwise be overwritten with a
    /// stale tail.
    #[test]
    fn a_short_stage_destination_is_refused() {
        let (mut source, path) = mapped_source("short-dest", 0);
        source
            .mapped_weights()
            .expect("mapped weights")
            .mark_populated();
        let ids = [1i64, 2, 3];
        let mut weights = vec![0u8; 2 * WEIGHT_ROW as usize];
        let mut scales = vec![0u8; ids.len() * SCALE_ROW as usize];
        let error = source
            .stage_ids_into(&ids, &mut weights, &mut scales, &|| false)
            .expect_err("a short destination");
        assert!(error.to_string().contains("stage destination"), "{error}");
        assert_eq!(source.stats.row_reads, 0, "no row was read");
        std::fs::remove_file(&path).ok();
    }

    /// A mapping the resident pass has not finished keeps the cache: a hit
    /// there still avoids the page fault the pass has not paid.
    #[test]
    fn a_cold_mapping_still_uses_the_row_cache() {
        let (mut source, path) = mapped_source("cold-cache", 0);
        let rows = [3u64, 5, 3, 0, 9, 11, 12];
        source.stage(&rows).expect("first stage");
        assert_eq!(source.stats.cache_hits, 0);
        source.stage(&rows).expect("second stage");
        assert_eq!(
            source.stats.cache_hits, 7,
            "an unpopulated mapping must keep the row cache"
        );
        std::fs::remove_file(&path).ok();
    }

    /// The path that consults the cache and the path that reads a populated
    /// mapping must stage identical bytes: duplicates and out-of-order rows,
    /// a window longer than one `STAGE_CHUNK_BYTES` read, a scattered window,
    /// and both ends of both planes.
    #[test]
    fn cached_and_populated_mapping_paths_stage_identical_bytes() {
        const WIDE_ROWS: u64 = 20_000;
        const WIDE_WEIGHT_ROW: u64 = 256;
        const WIDE_SCALE_ROW: u64 = 8;
        const PADDING: usize = 7;
        let (path, weights, scales) = write_wide_planes_file(
            "cross-path",
            WIDE_ROWS,
            WIDE_WEIGHT_ROW,
            WIDE_SCALE_ROW,
            PADDING,
        );
        let file_bytes = std::fs::read(&path).expect("read planes");
        let mut source = RowSource::mapped(
            1,
            WIDE_ROWS,
            WIDE_WEIGHT_ROW,
            WIDE_SCALE_ROW,
            weights,
            scales,
            open_planes(&path),
        )
        .expect("mapped source");
        let windows = [
            vec![3u64, 5, 3, 0, 9, 11, 12],
            (0..WIDE_ROWS).collect::<Vec<_>>(),
            (0..4_000u64)
                .map(|index| (index * 7_919) % WIDE_ROWS)
                .collect::<Vec<_>>(),
            vec![WIDE_ROWS - 1, WIDE_ROWS - 2, WIDE_ROWS / 2, 0, 1],
        ];
        let cached: Vec<_> = windows
            .iter()
            .map(|window| source.stage(window).expect("cached stage"))
            .collect();
        source.stats = Default::default();
        source.stage(&windows[0]).expect("cached repeat");
        assert!(
            source.stats.cache_hits > 0,
            "the cold path must populate the row cache"
        );

        source
            .mapped_weights()
            .expect("mapped weights")
            .mark_populated();
        source.stats = Default::default();
        for (window, (want_weights, want_scales)) in windows.iter().zip(&cached) {
            let (got_weights, got_scales) = source.stage(window).expect("populated stage");
            assert_eq!(&got_weights, want_weights, "weight bytes and order");
            assert_eq!(&got_scales, want_scales, "scale bytes and order");
        }
        assert_eq!(
            source.stats.cache_hits, 0,
            "the populated path must bypass the row cache"
        );

        // The independent file bytes at both ends, so a cross-plane read is
        // visible as a mismatch rather than as a matching repeat.
        let (weights, scales) = source.stage(&[WIDE_ROWS - 1, 0]).expect("boundary stage");
        let last_weight = PADDING + (WIDE_ROWS as usize - 1) * WIDE_WEIGHT_ROW as usize;
        assert_eq!(
            &weights[..WIDE_WEIGHT_ROW as usize],
            &file_bytes[last_weight..last_weight + WIDE_WEIGHT_ROW as usize],
            "the table's last weight row"
        );
        assert_eq!(
            &weights[WIDE_WEIGHT_ROW as usize..],
            &file_bytes[PADDING..PADDING + WIDE_WEIGHT_ROW as usize],
            "row 0 is the first weight-plane row"
        );
        let scales_start = PADDING + WIDE_ROWS as usize * WIDE_WEIGHT_ROW as usize;
        let last_scale = scales_start + (WIDE_ROWS as usize - 1) * WIDE_SCALE_ROW as usize;
        assert_eq!(
            &scales[..WIDE_SCALE_ROW as usize],
            &file_bytes[last_scale..last_scale + WIDE_SCALE_ROW as usize],
            "the table's last scale row"
        );
        assert_eq!(
            &scales[WIDE_SCALE_ROW as usize..],
            &file_bytes[scales_start..scales_start + WIDE_SCALE_ROW as usize],
            "row 0 is the first scale-plane row"
        );
        std::fs::remove_file(&path).ok();
    }

    /// A request that ran mid-pass fills the cache; the first populated stage
    /// releases the unpinned rows but keeps a pin an in-flight gather owns.
    #[test]
    fn a_populated_stage_keeps_a_mid_pass_pin() {
        let (mut source, path) = mapped_source("mid-pass-pin", 0);
        let rows = [3u64, 5, 3, 0, 9, 11, 12];
        source.stage(&rows).expect("mid-pass stage");
        let pins = source.pin_rows(&[3, 5]);
        assert_eq!(source.pinned_rows(), 2);
        source
            .mapped_weights()
            .expect("mapped weights")
            .mark_populated();
        source.stage(&[3, 5, 7]).expect("populated stage");
        assert_eq!(
            source.pinned_rows(),
            2,
            "a pin survives the populated stage"
        );
        drop(pins);
        assert_eq!(source.pinned_rows(), 0);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn cache_hits_across_calls_and_keeps_a_prompt_working_set() {
        let mut source = ram_source();
        source.stage(&[1, 2, 3, 4]).expect("stage");
        assert_eq!(source.stats.cache_hits, 0);
        let stats = source.stats;
        source.stage(&[1, 2, 3, 4]).expect("stage");
        assert_eq!(source.stats.cache_hits, 4);
        assert_eq!(source.stats.reads, stats.reads, "no new I/O");
        // Rows survive other inserts: a prompt's ~10k-row working set must not
        // be evicted by the few rows of the next lane.
        source.stage(&[5, 6, 7, 8]).expect("stage");
        let stats = source.stats;
        source.stats = Default::default();
        source.stage(&[1, 2, 3, 4, 5]).expect("stage");
        assert_eq!(source.stats.cache_hits, 5, "the first working set survived");
        assert_eq!(source.stats.reads, stats.reads, "still no new I/O");
    }

    #[test]
    fn disk_source_preads_and_refuses_short_reads() {
        let dir = std::env::temp_dir().join(format!("engram-src-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("planes.bin");
        let (weights, scales) = pattern_planes();
        let mut file = Vec::new();
        file.extend_from_slice(&weights);
        file.extend_from_slice(&scales);
        std::fs::write(&path, &file[..file.len() - 1]).expect("write truncated planes");

        let planes = std::fs::OpenOptions::new()
            .read(true)
            .open(&path)
            .expect("open");
        let mut source = RowSource::disk(
            1,
            ROWS,
            WEIGHT_ROW,
            SCALE_ROW,
            PlaneRef {
                offset: 0,
                bytes: weights.len() as u64,
            },
            PlaneRef {
                offset: weights.len() as u64,
                bytes: scales.len() as u64,
            },
            planes,
        )
        .expect("disk source");
        // The last scale row is one byte short: reading it must refuse.
        let error = source.stage(&[ROWS - 1]).expect_err("short read");
        let message = error.to_string();
        assert!(
            message.contains("short read") || message.contains("exceeds its"),
            "{message}"
        );
        let error = source
            .make_scales_resident()
            .expect_err("short resident scale plane");
        assert!(error.to_string().contains("short read"), "{error}");
        // Every other row still reads positionally, byte-equal to the RAM
        // source's output.
        let (disk_weights, _) = source.stage(&[0, 4, 4]).expect("stage");
        let mut ram = ram_source();
        let (ram_weights, _) = ram.stage(&[0, 4, 4]).expect("stage");
        assert_eq!(disk_weights, ram_weights);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn resident_scales_never_touch_the_disk_plane() {
        let dir = std::env::temp_dir().join(format!("engram-res-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("planes.bin");
        let (weights, scales) = pattern_planes();
        let mut file = Vec::new();
        file.extend_from_slice(&weights);
        file.extend_from_slice(&scales);
        std::fs::write(&path, &file).expect("write planes");
        let planes = std::fs::OpenOptions::new()
            .read(true)
            .open(&path)
            .expect("open");
        let mut source = RowSource::disk(
            1,
            ROWS,
            WEIGHT_ROW,
            SCALE_ROW,
            PlaneRef {
                offset: 0,
                bytes: weights.len() as u64,
            },
            PlaneRef {
                offset: weights.len() as u64,
                bytes: scales.len() as u64,
            },
            planes,
        )
        .expect("disk source");
        source.make_scales_resident().expect("resident scales");
        source.make_scales_resident().expect("already resident");
        assert_eq!(source.stats.reads, 1);
        assert_eq!(source.stats.bytes_read, scales.len() as u64);
        source.stats = Default::default();
        let (_, disk_scales) = source.stage(&[2, 6]).expect("stage");
        // Only the weights plane was read: rows 2 and 6 are two runs, so two
        // file reads total — the resident scales plane contributed none.
        assert_eq!(source.stats.reads, 2);
        let mut ram = ram_source();
        let (_, ram_scales) = ram.stage(&[2, 6]).expect("stage");
        assert_eq!(disk_scales, ram_scales);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn hugepage_scales_gather_the_same_bytes() {
        let rows = [7u64, 2, 31, 2, 0];
        let mut ram = ram_source();
        let (ram_weights, ram_scales) = ram.stage(&rows).expect("ram stage");

        let (mut huge, huge_path) = disk_source("huge-on", false);
        huge.make_scales_resident().expect("resident scales");
        let (huge_weights, huge_scales) = huge.stage(&rows).expect("huge stage");

        assert_eq!(huge_weights, ram_weights, "weight bytes");
        assert_eq!(huge_scales, ram_scales, "the same scale bytes, gathered");
        assert!(
            huge.scales_huge_bytes() == 0 || huge.scales_huge_bytes() == ROWS * SCALE_ROW,
            "a huge scales plane reports its own length, not a rounded page"
        );
        std::fs::remove_file(&huge_path).ok();
    }

    #[test]
    fn huge_plane_rounds_the_length_and_reads_back_every_byte() {
        // A plain anonymous mapping: the hugepage flag pair is the only part
        // of this constructor a host without a pool cannot exercise, and the
        // C arm of the same `mmap` ran on the host that has one.
        let len = 3 * page_size() as usize + 7;
        let mut plane = HugePlane::with_flags(len, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS)
            .expect("plain anonymous mapping");
        assert_eq!(plane.len(), len, "the plane, not the rounded mapping");
        for (at, byte) in plane.as_mut_slice().iter_mut().enumerate() {
            *byte = at as u8;
        }
        let expected: Vec<u8> = (0..len).map(|at| at as u8).collect();
        assert_eq!(&plane[..], expected.as_slice());
        assert_eq!(plane[len - 1], (len - 1) as u8, "the last plane byte");
    }

    /// A larger disk fixture for the pool: 96 rows, 32 B weights and 4 B
    /// scales, with a row-dependent pattern so byte equality identifies rows.
    const POOL_ROWS: u64 = 96;
    const POOL_WEIGHT_ROW: u64 = 32;
    const POOL_SCALE_ROW: u64 = 4;

    fn pool_pattern_planes() -> (Vec<u8>, Vec<u8>) {
        let mut weights = Vec::with_capacity((POOL_ROWS * POOL_WEIGHT_ROW) as usize);
        let mut scales = Vec::with_capacity((POOL_ROWS * POOL_SCALE_ROW) as usize);
        for row in 0..POOL_ROWS {
            for column in 0..POOL_WEIGHT_ROW {
                weights.push((row as u8).wrapping_mul(37).wrapping_add(column as u8));
            }
            for column in 0..POOL_SCALE_ROW {
                scales.push((row as u8) ^ 0xa5 ^ column as u8);
            }
        }
        (weights, scales)
    }

    /// A disk source over the pool fixture's two planes.
    fn pool_disk_source(name: &str) -> (RowSource, std::path::PathBuf) {
        let path =
            std::env::temp_dir().join(format!("engram-pool-{name}-{}.bin", std::process::id()));
        let (weights, scales) = pool_pattern_planes();
        let mut file = Vec::new();
        file.extend_from_slice(&weights);
        file.extend_from_slice(&scales);
        std::fs::write(&path, &file).expect("write pool planes");
        let planes = std::fs::OpenOptions::new()
            .read(true)
            .open(&path)
            .expect("open pool planes");
        let source = RowSource::disk(
            3,
            POOL_ROWS,
            POOL_WEIGHT_ROW,
            POOL_SCALE_ROW,
            PlaneRef {
                offset: 0,
                bytes: weights.len() as u64,
            },
            PlaneRef {
                offset: weights.len() as u64,
                bytes: scales.len() as u64,
            },
            planes,
        )
        .expect("pool disk source");
        (source, path)
    }

    /// A deterministic shuffle of the fixture's rows with duplicates injected,
    /// so the request has many coalesced runs and repeated rows.
    fn pooled_request() -> Vec<u64> {
        let mut rows: Vec<u64> = (0..POOL_ROWS).collect();
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        for index in (1..rows.len()).rev() {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let swap = ((state >> 33) as usize) % (index + 1);
            rows.swap(index, swap);
        }
        rows.truncate(48);
        rows.extend_from_slice(&[7, 7, 41, 95, 0, 95]);
        rows
    }

    #[test]
    fn pooled_reads_match_sequential_bytes_and_stats() {
        let rows = pooled_request();
        let (mut sequential, sequential_path) = pool_disk_source("seq");
        let (sequential_weights, sequential_scales) =
            sequential.stage(&rows).expect("sequential stage");
        let (mut pooled, pooled_path) = pool_disk_source("pool");
        let pool = RowReadPool::new(&pooled, 4).expect("pool");
        assert_eq!(pool.workers(), 4);

        let (weights, scales) = pooled.stage_pooled(&rows, &pool).expect("pooled stage");
        assert_eq!(weights, sequential_weights, "weight bytes");
        assert_eq!(scales, sequential_scales, "scale bytes");
        assert_eq!(pooled.stats.row_reads, sequential.stats.row_reads);
        assert_eq!(pooled.stats.bytes_read, sequential.stats.bytes_read);
        assert_eq!(pooled.stats.reads, sequential.stats.reads);

        // Every row is now cached: a second pooled call issues no read and is
        // still byte-equal.
        let before = pooled.stats;
        let (again_weights, again_scales) = pooled
            .stage_pooled(&rows, &pool)
            .expect("second pooled stage");
        assert_eq!(again_weights, sequential_weights);
        assert_eq!(again_scales, sequential_scales);
        assert_eq!(pooled.stats.reads, before.reads, "no new file reads");
        assert_eq!(pooled.stats.row_reads, before.row_reads, "no new row reads");
        assert_eq!(pooled.stats.bytes_read, before.bytes_read, "no new bytes");
        assert!(pooled.stats.cache_hits > before.cache_hits);

        drop(pool);
        std::fs::remove_file(&sequential_path).ok();
        std::fs::remove_file(&pooled_path).ok();
    }

    #[test]
    fn pooled_single_row_request_uses_the_sequential_path() {
        let (mut sequential, sequential_path) = pool_disk_source("seq-one");
        let (sequential_weights, sequential_scales) =
            sequential.stage(&[41]).expect("sequential stage");
        let (mut pooled, pooled_path) = pool_disk_source("pool-one");
        let pool = RowReadPool::new(&pooled, 4).expect("pool");
        let (weights, scales) = pooled.stage_pooled(&[41], &pool).expect("pooled stage");
        assert_eq!(weights, sequential_weights);
        assert_eq!(scales, sequential_scales);
        assert_eq!(pooled.stats.reads, sequential.stats.reads);
        assert_eq!(pooled.stats.row_reads, sequential.stats.row_reads);
        assert_eq!(pooled.stats.bytes_read, sequential.stats.bytes_read);
        drop(pool);
        std::fs::remove_file(&sequential_path).ok();
        std::fs::remove_file(&pooled_path).ok();
    }

    #[test]
    fn swar_mincore_helpers_and_batched_residency_handle_skew_and_window_sizes() {
        // Exhaustive bit-0 / upper-bit parity across lengths 0..=25 (covering
        // all 8-byte SWAR chunk + remainder combinations).
        for len in 0..=25usize {
            let mut all_resident = vec![0xffu8; len];
            for (i, b) in all_resident.iter_mut().enumerate() {
                *b = ((i as u8) << 1) | 1; // varied upper bits, bit 0 = 1
            }
            assert!(!backing::has_evicted_page(&all_resident));
            assert_eq!(backing::count_resident_pages(&all_resident), len as u64);

            for evict_pos in 0..len {
                let mut one_evicted = all_resident.clone();
                one_evicted[evict_pos] = 0xfe; // all upper bits set, bit 0 = 0
                assert!(backing::has_evicted_page(&one_evicted));
                assert_eq!(
                    backing::count_resident_pages(&one_evicted),
                    (len - 1) as u64
                );
            }

            let mut mixed = vec![0u8; len];
            let mut expected_res = 0u64;
            for (i, b) in mixed.iter_mut().enumerate() {
                let bit0 = ((i * 7 + 3) % 3 == 0) as u8;
                *b = ((i as u8).wrapping_mul(29) & 0xfe) | bit0;
                expected_res += u64::from(bit0);
            }
            assert_eq!(
                backing::has_evicted_page(&mixed),
                expected_res < len as u64
            );
            assert_eq!(backing::count_resident_pages(&mixed), expected_res);
        }

        #[cfg(target_os = "linux")]
        {
            let rows = 8192u64; // 2 MiB weight plane with mid-page skew
            let (path, weights, scales) =
                write_wide_planes_file("batched_mincore", rows, 256, 8, 100);
            let file = open_planes(&path);
            file.sync_all().expect("fsync");
            let source = RowSource::mapped(1, rows, 256, 8, weights, scales, open_planes(&path))
                .expect("mapped source");
            let mapped = source.mapped_weights().expect("mapped weights");
            mapped.populate(0, mapped.len()).expect("populate");
            mapped.mark_populated();

            assert_eq!(mapped.resident_bytes(), mapped.len());
            for window in [4096u64, 64 << 10, 1 << 20, 512 << 20] {
                assert!(
                    mapped.evicted_windows(window).is_empty(),
                    "populated plane must have no evicted windows at window={window}"
                );
            }

            mapped.evict(&file).expect("evict");
            let ev64 = mapped.evicted_windows(64 << 10);
            if !ev64.is_empty() {
                assert_eq!(ev64[0].0, 0);
                assert_eq!(
                    ev64.iter().map(|&(_, l)| l).sum::<u64>(),
                    mapped.len(),
                    "evicted 64 KiB windows must cover the full plane"
                );
                let ev_huge = mapped.evicted_windows(512 << 20);
                assert_eq!(ev_huge, vec![(0, mapped.len())]);
            }
            std::fs::remove_file(&path).ok();
        }
    }

    #[test]
    fn persistent_direct_gather_pool_matches_sequential_across_widths_and_nt_threshold() {
        // Table large enough to cross the 4 MiB per-slice NT streaming-store
        // threshold (20,480 rows * 256 B = 5.24 MiB on 1 worker / 2.62 MiB on
        // 2 workers; 36,864 rows * 256 B = 9.44 MiB -> >4 MiB/slice on w=2).
        let table_rows = 4_096u64;
        let (path, weights_ref, scales_ref) =
            write_wide_planes_file("persistent_pool_nt", table_rows, 256, 8, 91);
        let mut seq =
            RowSource::mapped(1, table_rows, 256, 8, weights_ref, scales_ref, open_planes(&path))
                .expect("seq mapped source");
        let mut par =
            RowSource::mapped(1, table_rows, 256, 8, weights_ref, scales_ref, open_planes(&path))
                .expect("par mapped source");
        for src in [&seq, &par] {
            let m = src.mapped_weights().expect("mapped weights");
            m.populate(0, m.len()).expect("populate");
            m.mark_populated();
        }

        // Exercise worker count transitions (2 -> 4 -> 2 -> 1) and both below-
        // and above-4 MiB per-slice lengths, including DEAD (-1) rows.
        for &(n_rows, workers) in &[
            (10_000usize, 2usize), // below NT threshold per slice
            (36_864usize, 2usize), // > 4 MiB per slice (NT streaming stores)
            (36_864usize, 4usize), // grow pool 1 -> 3 helpers
            (12_288usize, 2usize), // shrink active helpers 3 -> 1 (tests notify_all)
            (768usize, 2usize),    // sequential decode fast path
        ] {
            let ids: Vec<i64> = (0..n_rows)
                .map(|i| {
                    if i % 41 == 0 {
                        -1
                    } else {
                        ((i * 131 + workers * 17) as u64 % table_rows) as i64
                    }
                })
                .collect();
            let mut want_w = vec![0xA5u8; n_rows * 256];
            let mut want_s = vec![0xA5u8; n_rows * 8];
            let mut got_w = vec![0x5Au8; n_rows * 256];
            let mut got_s = vec![0x5Au8; n_rows * 8];
            seq.stage_ids_into(&ids, &mut want_w, &mut want_s, &|| false)
                .expect("sequential stage");
            par.stage_ids_parallel_into(&ids, &mut got_w, &mut got_s, workers, &|| false)
                .expect("parallel stage");
            assert_eq!(got_w, want_w, "weights mismatch for n={n_rows} w={workers}");
            assert_eq!(got_s, want_s, "scales mismatch for n={n_rows} w={workers}");
        }
        assert_eq!(par.stats.row_reads, seq.stats.row_reads);
        assert_eq!(par.stats.bytes_read, seq.stats.bytes_read);

        // Out-of-bounds id in a helper slice must fail cleanly with exact message.
        let mut bad_ids = vec![0i64; 10_000];
        bad_ids[9_999] = table_rows as i64;
        let mut bw = vec![0u8; bad_ids.len() * 256];
        let mut bs = vec![0u8; bad_ids.len() * 8];
        let err = par
            .stage_ids_parallel_into(&bad_ids, &mut bw, &mut bs, 4, &|| false)
            .expect_err("oob row must fail");
        assert!(err.to_string().contains("outside its"), "{err}");

        // Cancellation through `stop` on the parallel pool must stop cleanly.
        let stop_ids = vec![1i64; 40_000];
        let mut sw = vec![0u8; stop_ids.len() * 256];
        let mut ss = vec![0u8; stop_ids.len() * 8];
        let err = par
            .stage_ids_parallel_into(&stop_ids, &mut sw, &mut ss, 2, &|| true)
            .expect_err("cancelled gather must stop");
        assert!(err.to_string().contains("gather stopped"), "{err}");

        drop(par);
        drop(seq);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn concurrent_multi_row_source_gathers_share_bounded_global_pool_cleanly() {
        const CALLERS: usize = 16;
        const ROUNDS: usize = 6;
        const N_ROWS: usize = 4_096;
        const TABLE_ROWS: u64 = 1_024;
        assert_eq!(HELPER_SPIN_ITERS, 1_024);
        let cap = global_gather_pool_cap();
        assert!((2..=12).contains(&cap), "unexpected global cap: {cap}");

        let (path, weights_ref, scales_ref) =
            write_wide_planes_file("global_pool_multi_src", TABLE_ROWS, 256, 8, 73);
        let mut ref_src =
            RowSource::mapped(1, TABLE_ROWS, 256, 8, weights_ref, scales_ref, open_planes(&path))
                .expect("ref mapped source");
        if let Some(m) = ref_src.mapped_weights() {
            m.populate(0, m.len()).expect("populate");
            m.mark_populated();
        }

        let mut sources = Vec::with_capacity(CALLERS);
        for _ in 0..CALLERS {
            let src = ref_src.fork_readers().expect("fork reader");
            sources.push(src);
        }

        // Precompute per-caller distinct row-id vectors and sequential reference outputs.
        let mut caller_work = Vec::with_capacity(CALLERS);
        for cid in 0..CALLERS {
            let ids: Vec<i64> = (0..N_ROWS)
                .map(|i| {
                    if (i + cid) % 53 == 0 {
                        -1
                    } else {
                        ((i * 37 + cid * 19 + 7) as u64 % TABLE_ROWS) as i64
                    }
                })
                .collect();
            let mut want_w = vec![0u8; N_ROWS * 256];
            let mut want_s = vec![0u8; N_ROWS * 8];
            ref_src
                .stage_ids_into(&ids, &mut want_w, &mut want_s, &|| false)
                .expect("sequential oracle");
            caller_work.push((ids, want_w, want_s));
        }

        let barrier = std::sync::Barrier::new(CALLERS);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(CALLERS);
            for (cid, (mut src, (ids, want_w, want_s))) in
                sources.into_iter().zip(caller_work.into_iter()).enumerate()
            {
                let barrier = &barrier;
                handles.push(scope.spawn(move || {
                    let mut got_w = vec![0xA5u8; N_ROWS * 256];
                    let mut got_s = vec![0x5Au8; N_ROWS * 8];
                    barrier.wait();
                    for round in 0..ROUNDS {
                        let workers = [2usize, 4, 6, 4][(cid + round) % 4];
                        got_w.fill((round ^ cid) as u8);
                        got_s.fill(((round + cid) * 3) as u8);
                        src.stage_ids_parallel_into(&ids, &mut got_w, &mut got_s, workers, &|| {
                            false
                        })
                        .expect("concurrent parallel gather");
                        assert_eq!(got_w, want_w, "caller {cid} round {round} weights mismatch");
                        assert_eq!(got_s, want_s, "caller {cid} round {round} scales mismatch");
                    }
                    assert_eq!(src.stats.row_reads, (N_ROWS * ROUNDS) as u64);
                    assert_eq!(src.stats.bytes_read, (N_ROWS * ROUNDS * (256 + 8)) as u64);

                    // Mix cancellation and OOB error into concurrent load without
                    // perturbing sibling callers.
                    if cid == 0 {
                        let err = src
                            .stage_ids_parallel_into(&ids, &mut got_w, &mut got_s, 4, &|| true)
                            .expect_err("cancelled gather must fail");
                        assert!(err.to_string().contains("gather stopped"), "{err}");
                    } else if cid == 1 {
                        let mut bad = ids.clone();
                        bad[N_ROWS - 1] = TABLE_ROWS as i64;
                        let err = src
                            .stage_ids_parallel_into(&bad, &mut got_w, &mut got_s, 4, &|| false)
                            .expect_err("oob row must fail");
                        assert!(err.to_string().contains("outside its"), "{err}");
                    }
                }));
            }
            for h in handles {
                h.join().expect("caller thread panicked");
            }
        });

        let spawned = GlobalGatherPool::global().spawned_helpers();
        assert!(
            spawned >= 1 && spawned <= cap,
            "global gather pool spawned {spawned} threads, expected 1..={cap}"
        );

        drop(ref_src);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn bounded_global_gather_pool_oversubscribed_concurrent_callers_never_deadlock_or_leak() {
        const CAP: usize = 2;
        const CALLERS: usize = 8;
        const ROUNDS: usize = 40;
        const W: usize = 64;
        const S: usize = 8;
        const TABLE_ROWS: u64 = 128;

        let w_plane: Vec<u8> = (0..(TABLE_ROWS as usize) * W)
            .map(|i| ((i.wrapping_mul(43).wrapping_add(11)) & 0xff) as u8)
            .collect();
        let s_plane: Vec<u8> = (0..(TABLE_ROWS as usize) * S)
            .map(|i| ((i.wrapping_mul(23).wrapping_add(5)) & 0xff) as u8)
            .collect();
        let ids: Vec<i64> = (0..512)
            .map(|i| {
                if i % 37 == 0 {
                    -1
                } else {
                    ((i * 19 + 3) % TABLE_ROWS as usize) as i64
                }
            })
            .collect();
        let mut w_ref = vec![0u8; ids.len() * W];
        let mut s_ref = vec![0u8; ids.len() * S];
        let (ref_done, ref_res) = gather_direct_slices(
            &ids,
            &w_plane,
            &s_plane,
            &mut w_ref,
            &mut s_ref,
            W,
            S,
            TABLE_ROWS,
            1,
            256,
            &|| false,
        );
        assert!(ref_res.is_ok());

        let pool = Arc::new(GlobalGatherPool::with_cap(CAP));
        let barrier = std::sync::Barrier::new(CALLERS);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(CALLERS);
            for cid in 0..CALLERS {
                let pool = Arc::clone(&pool);
                let barrier = &barrier;
                let ids = &ids;
                let w_plane = &w_plane;
                let s_plane = &s_plane;
                let w_ref = &w_ref;
                let s_ref = &s_ref;
                handles.push(scope.spawn(move || {
                    let mut w_out = vec![0u8; ids.len() * W];
                    let mut s_out = vec![0u8; ids.len() * S];
                    barrier.wait();
                    for round in 0..ROUNDS {
                        if round == ROUNDS / 2 && cid == 0 {
                            // Exercise idle park + wake under shared contention.
                            std::thread::sleep(std::time::Duration::from_millis(2));
                        }
                        let workers = [1usize, 2, 4, 6][(cid + round) % 4];
                        w_out.fill(0xEE);
                        s_out.fill(0xDD);
                        let (done, _, res) = pool.execute(
                            ids,
                            w_plane,
                            s_plane,
                            &mut w_out,
                            &mut s_out,
                            W,
                            S,
                            TABLE_ROWS,
                            1,
                            256,
                            workers,
                            false,
                            &|| false,
                        );
                        assert!(res.is_ok(), "cid={cid} round={round}: {res:?}");
                        assert_eq!(done, ref_done);
                        assert_eq!(&w_out, w_ref);
                        assert_eq!(&s_out, s_ref);
                    }
                    // Deterministic lowest-slice error even when caller steals slices.
                    let mut bad_ids = ids.clone();
                    bad_ids[200] = 300;
                    bad_ids[400] = 400;
                    let (_, _, err) = pool.execute(
                        &bad_ids,
                        w_plane,
                        s_plane,
                        &mut w_out,
                        &mut s_out,
                        W,
                        S,
                        TABLE_ROWS,
                        1,
                        256,
                        4,
                        false,
                        &|| false,
                    );
                    let msg = err.unwrap_err().to_string();
                    assert!(
                        msg.contains("row 300"),
                        "expected lowest slice error row 300, got: {msg}"
                    );
                }));
            }
            for h in handles {
                h.join().expect("oversubscribed caller panicked");
            }
        });

        assert!(
            pool.spawned_helpers() <= CAP,
            "isolated pool spawned {} helpers, cap is {CAP}",
            pool.spawned_helpers()
        );
        // Unwrap and drop owned pool: joins every helper thread cleanly.
        let owned = Arc::try_unwrap(pool).expect("no helper or guard may retain pool Arc");
        drop(owned);
    }

    #[test]
    fn prologue_prefetch_small_and_medium_batches_match_reference_and_track_locked_flag() {
        let table_rows = 256u64;
        let (path, weights_ref, scales_ref) =
            write_wide_planes_file("prologue_prefetch_locked", table_rows, 256, 8, 53);
        let mut ref_src =
            RowSource::mapped(1, table_rows, 256, 8, weights_ref, scales_ref, open_planes(&path))
                .expect("ref mapped source");
        let mut fast_src =
            RowSource::mapped(1, table_rows, 256, 8, weights_ref, scales_ref, open_planes(&path))
                .expect("fast mapped source");

        let fast_map = fast_src.mapped_weights().expect("mapped weights");
        assert!(!fast_map.is_locked());
        fast_map.populate(0, fast_map.len()).expect("populate");
        fast_map.mark_populated();

        // Shared lock flag starts false, reflects true while live, and clears when dropped/reset.
        let shared_flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        fast_map.attach_shared_lock(std::sync::Arc::clone(&shared_flag));
        assert!(!fast_map.is_locked());
        shared_flag.store(true, std::sync::atomic::Ordering::Release);
        assert!(fast_map.is_locked());
        shared_flag.store(false, std::sync::atomic::Ordering::Release);
        assert!(!fast_map.is_locked());
        fast_map.mark_locked();
        assert!(fast_map.is_locked());

        // Exercise widths below, at, and above PREFETCH_LOOKAHEAD (16), including
        // DSV41 C=1 dense (6), C=1 spec w=2 (12), w=4 (24), w=8 (48), and C=8 (384).
        for n in [1usize, 6, 12, 15, 16, 17, 24, 48, 384] {
            let ids: Vec<i64> = (0..n)
                .map(|i| {
                    if i % 7 == 3 {
                        -1
                    } else {
                        ((i * 37 + n * 11) as u64 % table_rows) as i64
                    }
                })
                .collect();
            let mut want_w = vec![0xAAu8; n * 256];
            let mut want_s = vec![0xAAu8; n * 8];
            let mut got_w = vec![0x55u8; n * 256];
            let mut got_s = vec![0x55u8; n * 8];
            ref_src
                .stage_ids_into(&ids, &mut want_w, &mut want_s, &|| false)
                .expect("reference stage");
            fast_src
                .stage_ids_into(&ids, &mut got_w, &mut got_s, &|| false)
                .expect("direct stage");
            assert_eq!(got_w, want_w, "weights mismatch at n={n}");
            assert_eq!(got_s, want_s, "scales mismatch at n={n}");
        }
        assert_eq!(fast_src.stats.major_faults, 0);

        drop(fast_src);
        drop(ref_src);
        std::fs::remove_file(&path).ok();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn huge_plane_aligned_thp_is_2mib_aligned_and_preserves_unaligned_tail_bytes() {
        const PMD: usize = 2 << 20;
        for len in [4096 + 17, PMD, 2 * PMD + 3408] {
            let mut plane =
                HugePlane::new_aligned_thp(len).expect("2 MiB-aligned THP anonymous mapping");
            assert_eq!(plane.len(), len);
            assert_eq!(
                (plane.as_ptr() as usize) % PMD,
                0,
                "THP plane base must be 2 MiB-aligned for len={len}"
            );
            let slice = plane.as_mut_slice();
            slice[0] = 0xA1;
            slice[len / 2] = 0xB2;
            slice[len - 1] = 0xC3;
            let _ = plane.try_collapse();
            assert_eq!(plane[0], 0xA1);
            assert_eq!(plane[len / 2], 0xB2);
            assert_eq!(plane[len - 1], 0xC3);
        }
    }

    #[test]
    fn parallel_striped_direct_and_disk_scale_fill_matches_bytes_and_nonblock_tail() {
        // 20 MiB + 3408 B exercises `copy_into_parallel` (>16 MiB threshold) AND
        // DSV4.1's exact non-4KiB tail remainder (`3408 B`), across both aligned
        // (`4096`) and unaligned (`123`) file base offsets.
        const PAYLOAD_LEN: usize = (20 << 20) + 3408;
        const PREFIX_LEN: usize = 4096;
        let path = std::env::temp_dir()
            .join(format!("ember-engram-parallel-scale-fill-{}.bin", std::process::id()));
        let mut raw = vec![0u8; PREFIX_LEN + PAYLOAD_LEN + 64];
        for (i, byte) in raw.iter_mut().enumerate() {
            *byte = ((i.wrapping_mul(131) ^ (i >> 8)) & 0xff) as u8;
        }
        std::fs::write(&path, &raw).expect("write parallel fixture");

        for base_off in [4096u64, 123u64] {
            let expected = &raw[base_off as usize..base_off as usize + PAYLOAD_LEN];
            // 1. Direct backing parallel striped fill into a 2 MiB-aligned HugePlane.
            let mut direct = Backing::Direct {
                reader: crate::direct_io::DirectReader::open(&path).expect("direct open"),
                base: base_off,
                len: PAYLOAD_LEN as u64,
            };
            let mut plane =
                HugePlane::new_preferred(PAYLOAD_LEN).expect("preferred 2 MiB-aligned plane");
            direct
                .copy_into_parallel(0, plane.as_mut_slice(), "scales", 1)
                .expect("direct parallel fill");
            plane.try_collapse();
            assert_eq!(&plane[..], expected, "direct parallel mismatch at base={base_off}");

            // 2. Disk backing parallel striped fill.
            let mut disk = Backing::Disk {
                file: File::open(&path).expect("disk open"),
                base: base_off,
                len: PAYLOAD_LEN as u64,
            };
            let mut disk_plane =
                HugePlane::new_preferred(PAYLOAD_LEN).expect("preferred disk plane");
            disk.copy_into_parallel(0, disk_plane.as_mut_slice(), "scales", 14)
                .expect("disk parallel fill");
            assert_eq!(
                &disk_plane[..],
                expected,
                "disk parallel mismatch at base={base_off}"
            );
        }
        std::fs::remove_file(&path).ok();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn make_scales_resident_uses_2mib_aligned_plane() {
        const SCALE_LEN: usize = (4 << 20) + 1216;
        const TEST_ROWS: u64 = (SCALE_LEN / 8) as u64;
        const WEIGHT_LEN: usize = 4096;
        let path = std::env::temp_dir()
            .join(format!("ember-engram-resident-thp-default-{}.bin", std::process::id()));
        let mut bytes = vec![0u8; WEIGHT_LEN + SCALE_LEN];
        for (i, b) in bytes[WEIGHT_LEN..].iter_mut().enumerate() {
            *b = ((i.wrapping_mul(37) + 11) & 0xff) as u8;
        }
        std::fs::write(&path, &bytes).expect("write fixture");

        let mut default_src = RowSource {
            layer: 1,
            rows: TEST_ROWS,
            weight_row: 8,
            scale_row: 8,
            weights: Backing::Ram(Arc::new(vec![0u8; (TEST_ROWS * 8) as usize])),
            scales: Backing::Direct {
                reader: crate::direct_io::DirectReader::open(&path).expect("direct open"),
                base: WEIGHT_LEN as u64,
                len: SCALE_LEN as u64,
            },
            cache: Arc::new(SharedRowCache::with_capacity(0)),
            pacing: None,
            stats: SourceStats::default(),
            mapped_weight_bytes: 0,
            stage_scratch: StageScratch::default(),
            backing_id: (next_backing_id(), next_backing_id()),
        };
        default_src
            .make_scales_resident()
            .expect("default resident scales");
        assert!(
            matches!(default_src.scales, Backing::Huge(_)),
            "default path must install 2 MiB-aligned HugePlane even without static hugetlb"
        );
        let slice = default_src.scales.as_slice().expect("resident slice");
        assert_eq!(slice.len(), SCALE_LEN);
        assert_eq!((slice.as_ptr() as usize) % (2 << 20), 0);
        assert_eq!(slice, &bytes[WEIGHT_LEN..]);
        assert_eq!(default_src.stats.reads, 1);
        assert_eq!(default_src.stats.bytes_read, SCALE_LEN as u64);

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn unpopulated_mapped_parallel_gather_matches_reference_tracks_faults_and_honors_stop() {
        // Exact 1214 self-test `tool` shape: 271 tokens * 24 heads = 6,504 rows
        // on an unpopulated `MappedPlane` (`!is_weights_populated()`), where
        // `stage_ids_parallel_into` scales to `COLD_PARALLEL_WORKERS` instead
        // of falling back to single-threaded `stage_ids_into`.
        const TABLE_ROWS: u64 = 16_384;
        const TOOL_ROWS: usize = 271 * 24;
        let (path, weights_ref, scales_ref) =
            write_wide_planes_file("unpopulated_parallel_tool", TABLE_ROWS, 256, 8, 73);
        let mut ref_src =
            RowSource::mapped(1, TABLE_ROWS, 256, 8, weights_ref, scales_ref, open_planes(&path))
                .expect("ref source");
        let mut par_src =
            RowSource::mapped(1, TABLE_ROWS, 256, 8, weights_ref, scales_ref, open_planes(&path))
                .expect("par source");
        assert!(!par_src.is_weights_populated());
        assert!(par_src.slice_backed_planes().is_some());
        assert!(par_src.populated_plane_slices().is_none());

        let ids: Vec<i64> = (0..TOOL_ROWS)
            .map(|i| {
                if i % 97 == 0 {
                    -1
                } else {
                    (((i as u64).wrapping_mul(7_919) + 17) % TABLE_ROWS) as i64
                }
            })
            .collect();
        let mut want_w = vec![0xAAu8; TOOL_ROWS * 256];
        let mut want_s = vec![0xBBu8; TOOL_ROWS * 8];
        ref_src
            .stage_ids_into(&ids, &mut want_w, &mut want_s, &|| false)
            .expect("reference stage");

        // Evict page cache before running unpopulated parallel gather so Linux
        // exercises real cold major faults under `MADV_RANDOM`.
        let file = open_planes(&path);
        par_src
            .mapped_weights()
            .expect("mapped weights")
            .evict(&file)
            .expect("evict");
        drop(file);

        let mut got_w = vec![0x55u8; TOOL_ROWS * 256];
        let mut got_s = vec![0x66u8; TOOL_ROWS * 8];
        par_src
            .stage_ids_parallel_into(&ids, &mut got_w, &mut got_s, 2, &|| false)
            .expect("unpopulated parallel stage");
        assert_eq!(got_w, want_w, "unpopulated parallel weights mismatch");
        assert_eq!(got_s, want_s, "unpopulated parallel scales mismatch");
        assert_eq!(par_src.stats.row_reads, TOOL_ROWS as u64);
        assert_eq!(par_src.stats.bytes_read, (TOOL_ROWS as u64) * (256 + 8));

        // Out-of-bounds id fails closed.
        let mut bad_ids = ids.clone();
        bad_ids[TOOL_ROWS - 1] = TABLE_ROWS as i64;
        let err = par_src
            .stage_ids_parallel_into(&bad_ids, &mut got_w, &mut got_s, 2, &|| false)
            .expect_err("oob row must fail closed");
        assert!(err.to_string().contains("outside its"), "{err}");

        // Cancellation through `stop` aborts promptly on unpopulated mappings.
        let err = par_src
            .stage_ids_parallel_into(&ids, &mut got_w, &mut got_s, 2, &|| true)
            .expect_err("cancelled unpopulated parallel gather must stop");
        assert!(err.to_string().contains("gather stopped"), "{err}");

        drop(par_src);
        drop(ref_src);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn populated_direct_and_parallel_stages_reclaim_unpinned_row_cache_and_shrink() {
        // 1. Direct path (`< PARALLEL_MIN_ROWS`) reclaims boot-overlap RowCache entries
        //    and shrinks map/slab backing once `mapped_populated()` flips true.
        let (mut src, path) = mapped_source("reclaim-direct", 0);
        let ids: Vec<i64> = (0..16i64).collect();
        let mut w = vec![0u8; ids.len() * WEIGHT_ROW as usize];
        let mut s = vec![0u8; ids.len() * SCALE_ROW as usize];
        src.stage_ids_into(&ids, &mut w, &mut s, &|| false)
            .expect("boot-overlap cached stage");
        assert_eq!(src.cached_rows(), 16);
        let pin = src.pin_rows(&[3, 7]);
        assert_eq!(src.pinned_rows(), 2);

        src.mapped_weights()
            .expect("mapped weights")
            .mark_populated();
        src.stage_ids_into(&ids, &mut w, &mut s, &|| false)
            .expect("direct populated stage");
        assert_eq!(
            src.cached_rows(),
            2,
            "direct stage must drop all 14 unpinned rows while keeping 2 pinned"
        );
        assert_eq!(src.pinned_rows(), 2);

        // Once the in-flight pin drops, the next direct stage drops the remaining
        // rows and shrinks HashMap + slab capacities down to 0.
        drop(pin);
        assert_eq!(src.pinned_rows(), 0);
        src.stage_ids_into(&ids, &mut w, &mut s, &|| false)
            .expect("direct stage after pin drop");
        assert_eq!(src.cached_rows(), 0);
        assert_eq!(
            src.cached_map_and_slab_capacity(),
            (0, 0, 0),
            "empty RowCache must shrink map and slabs to 0 capacity"
        );
        drop(src);
        std::fs::remove_file(&path).ok();

        // 2. Parallel path (`>= PARALLEL_MIN_ROWS`) also reclaims boot-overlap rows.
        const TABLE_ROWS: u64 = 4_096;
        const BATCH_ROWS: usize = 2_400;
        let (path_par, wref, sref) = write_wide_planes_file("reclaim-par", TABLE_ROWS, 256, 8, 7);
        let mut par = RowSource::mapped(
            1,
            TABLE_ROWS,
            256,
            8,
            wref,
            sref,
            open_planes(&path_par),
        )
        .expect("mapped parallel source");
        let small_ids: Vec<i64> = (0..64i64).collect();
        let mut sw = vec![0u8; small_ids.len() * 256];
        let mut ss = vec![0u8; small_ids.len() * 8];
        par.stage_ids_into(&small_ids, &mut sw, &mut ss, &|| false)
            .expect("boot-overlap small decode fills cache");
        assert_eq!(par.cached_rows(), 64);

        par.mapped_weights()
            .expect("mapped weights")
            .mark_populated();
        let big_ids: Vec<i64> = (0..BATCH_ROWS as i64).map(|i| (i * 13) % TABLE_ROWS as i64).collect();
        let mut bw = vec![0u8; BATCH_ROWS * 256];
        let mut bs = vec![0u8; BATCH_ROWS * 8];
        par.stage_ids_parallel_into(&big_ids, &mut bw, &mut bs, 2, &|| false)
            .expect("parallel populated stage");
        assert_eq!(
            par.cached_rows(),
            0,
            "parallel populated gather must reclaim boot-overlap RowCache"
        );
        assert_eq!(par.cached_map_and_slab_capacity(), (0, 0, 0));
        drop(par);
        std::fs::remove_file(&path_par).ok();
    }

    #[test]
    fn duplicate_and_overlapping_pins_balance_on_drop() {
        let mut src = ram_source();
        let _ = src.stage(&[1, 2, 3, 4]).expect("seed cache");
        assert_eq!(src.cached_rows(), 4);

        // Duplicate row IDs inside one `pin_rows` call + overlapping `pin_rows` guards.
        let g1 = src.pin_rows(&[1, 1, 2, 1, 99]);
        assert_eq!(src.pinned_rows(), 2);
        let g2 = src.pin_rows(&[1, 2, 3]);
        assert_eq!(src.pinned_rows(), 3);

        drop(g1);
        assert_eq!(src.pinned_rows(), 3, "g2 still pins 1, 2, 3");
        drop(g2);
        assert_eq!(
            src.pinned_rows(),
            0,
            "every pin increment must balance on guard drop with zero leak"
        );
    }

    #[test]
    fn cached_stage_ids_into_skips_dead_row_zero_and_matches_direct_bit_exact() {
        let mut cached = ram_source();
        // Pure DEAD ids must read 0 rows and leave RowCache empty (no wasted row-0 read).
        let dead_only = [-1i64, -5, i64::MIN, -1];
        let mut dw = vec![0xAAu8; dead_only.len() * WEIGHT_ROW as usize];
        let mut ds = vec![0xBBu8; dead_only.len() * SCALE_ROW as usize];
        cached
            .stage_ids_into(&dead_only, &mut dw, &mut ds, &|| false)
            .expect("dead-only cached stage");
        assert!(dw.iter().all(|&b| b == 0));
        assert!(ds.iter().all(|&b| b == 0));
        assert_eq!(cached.stats.row_reads, 0, "DEAD ids must not read row 0");
        assert_eq!(cached.cached_rows(), 0, "DEAD ids must not pollute cache");

        // Mixed live + duplicate + adjacent runs + DEAD positions must match populated
        // direct gather bit-for-bit across both cold misses and warm cache hits.
        let ids = [-1i64, 5, 6, 7, -3, 5, 12, 13, 2, -1, 7, 15, 0, 2];
        let (mut direct, path) = mapped_source("cached-vs-direct", 0);
        direct
            .mapped_weights()
            .expect("mapped weights")
            .mark_populated();
        let (want_w, want_s) = direct.stage_ids(&ids).expect("direct ref");

        let mut got_w = vec![0x55u8; ids.len() * WEIGHT_ROW as usize];
        let mut got_s = vec![0x66u8; ids.len() * SCALE_ROW as usize];
        cached
            .stage_ids_into(&ids, &mut got_w, &mut got_s, &|| false)
            .expect("cold cached stage_ids_into");
        assert_eq!(got_w, want_w);
        assert_eq!(got_s, want_s);
        // Second call exercises warm RowCache hits + DEAD zeroing over dirty buffers.
        got_w.fill(0x77);
        got_s.fill(0x88);
        cached
            .stage_ids_into(&ids, &mut got_w, &mut got_s, &|| false)
            .expect("warm cached stage_ids_into");
        assert_eq!(got_w, want_w);
        assert_eq!(got_s, want_s);
        assert!(cached.stats.cache_hits > 0);
        drop(direct);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    #[ignore = "CPU release A/B microbenchmark: direct reusable StageScratch stage_ids_into vs legacy temp-alloc per-run pattern"]
    fn bench_engram_cached_stage_ids_into_ab() {
        use std::time::Instant;
        const TABLE_ROWS: u64 = 65_536;
        const BATCH_ROWS: usize = 16_384;
        const W_ROW: usize = 256;
        const S_ROW: usize = 8;
        const ITERS: usize = 25;

        let weights_plane: Vec<u8> = (0..(TABLE_ROWS as usize * W_ROW))
            .map(|i| (i.wrapping_mul(31) ^ (i >> 8)) as u8)
            .collect();
        let scales_plane: Vec<u8> = (0..(TABLE_ROWS as usize * S_ROW))
            .map(|i| (i.wrapping_mul(17) ^ (i >> 5)) as u8)
            .collect();
        let ids: Vec<i64> = (0..BATCH_ROWS)
            .map(|i| {
                if i % 4 == 0 {
                    -1
                } else {
                    ((i.wrapping_mul(2654435761) >> 16) % TABLE_ROWS as usize) as i64
                }
            })
            .collect();

        // New path: direct `stage_ids_into` reusing `StageScratch` + batched cache insert +
        // zero temp plane alloc + zero per-run alloc + DEAD skip.
        let mut src_new = RowSource::ram(
            1,
            TABLE_ROWS,
            W_ROW as u64,
            S_ROW as u64,
            weights_plane.clone(),
            scales_plane.clone(),
        )
        .expect("ram source");
        let mut out_w = vec![0u8; BATCH_ROWS * W_ROW];
        let mut out_s = vec![0u8; BATCH_ROWS * S_ROW];

        // Warm once to measure cold-miss (resetting cache) vs baseline cleanly.
        let mut new_cold_us = 0.0f64;
        for _ in 0..ITERS {
            src_new.cache.lock().clear_unpinned();
            let t = Instant::now();
            src_new
                .stage_ids_into(&ids, &mut out_w, &mut out_s, &|| false)
                .expect("new stage_ids_into");
            new_cold_us += t.elapsed().as_secs_f64() * 1e6;
            std::hint::black_box(&out_w);
        }
        new_cold_us /= ITERS as f64;

        // Baseline model replicating the old `stage_ids_into -> stage_ids_until -> stage_with`
        // pattern: temp `mapped` + zeroed 4.2 MiB temp planes + per-run `Vec` allocs +
        // per-run mutex lock + binary search + DEAD row-0 scatter & zero + final copy_from_slice.
        let mut src_old = RowSource::ram(
            1,
            TABLE_ROWS,
            W_ROW as u64,
            S_ROW as u64,
            weights_plane,
            scales_plane,
        )
        .expect("ram source old");
        let mut ref_w = vec![0u8; BATCH_ROWS * W_ROW];
        let mut ref_s = vec![0u8; BATCH_ROWS * S_ROW];
        let mut old_cold_us = 0.0f64;
        for _ in 0..ITERS {
            src_old.cache.lock().clear_unpinned();
            let t = Instant::now();
            let mapped: Vec<u64> = ids
                .iter()
                .map(|&id| if id < 0 { 0 } else { id as u64 })
                .collect();
            let mut tmp_w = vec![0u8; mapped.len() * W_ROW];
            let mut tmp_s = vec![0u8; mapped.len() * S_ROW];
            let mut wanted: Vec<(u64, usize)> = mapped
                .iter()
                .enumerate()
                .map(|(p, &r)| (r, p))
                .collect();
            wanted.sort_unstable_by_key(|&(r, _)| r);
            let mut misses = Vec::new();
            {
                let mut cache = src_old.cache.lock();
                let mut c = 0usize;
                while c < wanted.len() {
                    let row = wanted[c].0;
                    let mut end = c + 1;
                    while end < wanted.len() && wanted[end].0 == row {
                        end += 1;
                    }
                    if let Some((cw, cs)) = cache.get(row) {
                        for &(_, pos) in &wanted[c..end] {
                            tmp_w[pos * W_ROW..(pos + 1) * W_ROW].copy_from_slice(cw);
                            tmp_s[pos * S_ROW..(pos + 1) * S_ROW].copy_from_slice(cs);
                        }
                    } else {
                        misses.push(row);
                    }
                    c = end;
                }
            }
            let mut runs = Vec::new();
            let mut rs = 0usize;
            for idx in 1..=misses.len() {
                if !(idx < misses.len() && misses[idx] == misses[idx - 1] + 1) {
                    runs.push((misses[rs], (idx - rs) as u64));
                    rs = idx;
                }
            }
            for (first, count) in runs {
                let (wb, sb, _, _) = src_old.read_run_bytes(first, count).unwrap();
                let mut cache = src_old.cache.lock();
                let mut cur = wanted.partition_point(|&(r, _)| r < first);
                for off in 0..count as usize {
                    let row = first + off as u64;
                    let w = &wb[off * W_ROW..(off + 1) * W_ROW];
                    let s = &sb[off * S_ROW..(off + 1) * S_ROW];
                    while cur < wanted.len() && wanted[cur].0 < row {
                        cur += 1;
                    }
                    while cur < wanted.len() && wanted[cur].0 == row {
                        let pos = wanted[cur].1;
                        tmp_w[pos * W_ROW..(pos + 1) * W_ROW].copy_from_slice(w);
                        tmp_s[pos * S_ROW..(pos + 1) * S_ROW].copy_from_slice(s);
                        cur += 1;
                    }
                    cache.insert(row, w, s);
                }
            }
            for (pos, &id) in ids.iter().enumerate() {
                if id < 0 {
                    tmp_w[pos * W_ROW..(pos + 1) * W_ROW].fill(0);
                    tmp_s[pos * S_ROW..(pos + 1) * S_ROW].fill(0);
                }
            }
            ref_w.copy_from_slice(&tmp_w);
            ref_s.copy_from_slice(&tmp_s);
            old_cold_us += t.elapsed().as_secs_f64() * 1e6;
            std::hint::black_box(&ref_w);
        }
        old_cold_us /= ITERS as f64;
        assert_eq!(out_w, ref_w);
        assert_eq!(out_s, ref_s);
        println!(
            "EMBER_BENCH_ENGRAM_CACHED_STAGE_16K rows={BATCH_ROWS} old_us={old_cold_us:.1} new_us={new_cold_us:.1} speedup={:.2}x",
            old_cold_us / new_cold_us.max(0.001)
        );
    }

    #[test]
    fn direct_batched_row_source_matches_mapped_honors_stop_and_retains_hot_slru_rows() {
        const TABLE_ROWS: u64 = 1_024;
        const W_ROW: u64 = 256;
        const S_ROW: u64 = 8;
        let (path, w_ref, s_ref) =
            write_wide_planes_file("direct_batch_slru_e2e", TABLE_ROWS, W_ROW, S_ROW, 128);

        let mut ref_src = RowSource::mapped(
            1,
            TABLE_ROWS,
            W_ROW,
            S_ROW,
            w_ref,
            s_ref,
            open_planes(&path),
        )
        .expect("mapped ref");
        ref_src
            .mapped_weights()
            .expect("mapped")
            .mark_populated();

        // Direct weight plane + resident HugePlane scales + small SLRU RowCache (128 rows).
        let mut direct_src = RowSource {
            layer: 1,
            rows: TABLE_ROWS,
            weight_row: W_ROW,
            scale_row: S_ROW,
            weights: Backing::Direct {
                reader: crate::direct_io::DirectReader::open(&path).expect("direct weights"),
                base: w_ref.offset,
                len: w_ref.bytes,
            },
            scales: Backing::Direct {
                reader: crate::direct_io::DirectReader::open(&path).expect("direct scales"),
                base: s_ref.offset,
                len: s_ref.bytes,
            },
            cache: Arc::new(SharedRowCache::new_slru(128)),
            pacing: None,
            stats: SourceStats::default(),
            mapped_weight_bytes: 0,
            stage_scratch: StageScratch::default(),
            backing_id: (next_backing_id(), next_backing_id()),
        };
        direct_src
            .make_scales_resident()
            .expect("make scales resident");
        direct_src.stats = SourceStats::default();

        // 1. Seed 48 hot Zipfian decode rows and hit them a second time to promote
        //    into SLRU Protected.
        let hot_ids: Vec<i64> = (0..48i64).map(|i| i * 3 + 1).collect();
        let mut ref_w = vec![0u8; hot_ids.len() * W_ROW as usize];
        let mut ref_s = vec![0u8; hot_ids.len() * S_ROW as usize];
        ref_src
            .stage_ids_into(&hot_ids, &mut ref_w, &mut ref_s, &|| false)
            .expect("ref hot");

        let mut got_w = vec![0xAAu8; hot_ids.len() * W_ROW as usize];
        let mut got_s = vec![0xBBu8; hot_ids.len() * S_ROW as usize];
        direct_src
            .stage_ids_into(&hot_ids, &mut got_w, &mut got_s, &|| false)
            .expect("cold hot direct");
        assert_eq!(got_w, ref_w);
        assert_eq!(got_s, ref_s);
        // Same-block coalescing: 48 rows at stride 3 cover 144 rows = ~9-10 4 KiB
        // blocks, strictly fewer than 48 individual disk reads!
        assert!(
            direct_src.stats.reads < hot_ids.len() as u64,
            "expected block-coalesced reads < {}, got {}",
            hot_ids.len(),
            direct_src.stats.reads
        );

        // Second pass promotes all 48 hot rows into SLRU Protected with 0 new disk reads.
        let reads_before_warm = direct_src.stats.reads;
        direct_src
            .stage_ids_into(&hot_ids, &mut got_w, &mut got_s, &|| false)
            .expect("warm hot direct");
        assert_eq!(direct_src.stats.reads, reads_before_warm);
        assert_eq!(direct_src.stats.cache_hits, hot_ids.len() as u64);

        // 2. Run a 4x-capacity one-shot cold prefill scan (512 distinct rows,
        //    mixed with DEAD -1 ids and duplicates) across multiple batches.
        let mut scan_ids: Vec<i64> = (300..812i64).collect();
        scan_ids.push(-1);
        scan_ids.push(300);
        let mut scan_ref_w = vec![0u8; scan_ids.len() * W_ROW as usize];
        let mut scan_ref_s = vec![0u8; scan_ids.len() * S_ROW as usize];
        ref_src
            .stage_ids_into(&scan_ids, &mut scan_ref_w, &mut scan_ref_s, &|| false)
            .expect("ref scan");
        let mut scan_got_w = vec![0xCCu8; scan_ids.len() * W_ROW as usize];
        let mut scan_got_s = vec![0xDDu8; scan_ids.len() * S_ROW as usize];
        direct_src
            .stage_ids_into(&scan_ids, &mut scan_got_w, &mut scan_got_s, &|| false)
            .expect("direct scan");
        assert_eq!(scan_got_w, scan_ref_w);
        assert_eq!(scan_got_s, scan_ref_s);

        // 3. Re-query the 48 hot decode rows: 100% must still hit SLRU Protected
        //    with ZERO disk reads after the 4x cold prefill scan!
        let reads_after_scan = direct_src.stats.reads;
        let hits_after_scan = direct_src.stats.cache_hits;
        direct_src
            .stage_ids_into(&hot_ids, &mut got_w, &mut got_s, &|| false)
            .expect("post-scan hot direct");
        assert_eq!(got_w, ref_w);
        assert_eq!(got_s, ref_s);
        assert_eq!(
            direct_src.stats.reads, reads_after_scan,
            "SLRU Protected hot rows must survive 4x cold prefill scan with zero disk reads"
        );
        assert_eq!(
            direct_src.stats.cache_hits,
            hits_after_scan + hot_ids.len() as u64
        );

        // 4. Stop callback cancels cleanly between batches on uncached rows.
        let uncached: Vec<i64> = (820..1_024i64).step_by(2).collect();
        let mut uw = vec![0u8; uncached.len() * W_ROW as usize];
        let mut us = vec![0u8; uncached.len() * S_ROW as usize];
        let err = direct_src
            .stage_ids_into(&uncached, &mut uw, &mut us, &|| true)
            .expect_err("cancelled direct batch must stop");
        assert!(err.to_string().contains("gather stopped"), "{err}");

        drop(direct_src);
        drop(ref_src);
        std::fs::remove_file(&path).ok();
    }
