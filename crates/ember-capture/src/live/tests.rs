//! The `live` tests, moved out of `live.rs` unchanged.
    use super::*;
    use std::collections::BTreeMap;

    #[derive(Default)]
    struct Fake {
        memory: BTreeMap<(i32, u64), Vec<u8>>,
        reads: std::cell::Cell<usize>,
    }

    impl Fake {
        fn with(device: i32, base: u64, bytes: &[u8]) -> Self {
            let mut fake = Self::default();
            fake.add(device, base, bytes);
            fake
        }

        fn add(&mut self, device: i32, base: u64, bytes: &[u8]) {
            self.memory.insert((device, base), bytes.to_vec());
        }

        fn set(&mut self, device: i32, base: u64, bytes: &[u8]) {
            self.memory.insert((device, base), bytes.to_vec());
        }

        fn reads(&self) -> usize {
            self.reads.get()
        }
    }

    impl Reader for Fake {
        fn read(&self, device: i32, address: u64, length: usize) -> Result<Vec<u8>> {
            self.reads.set(self.reads.get() + 1);
            for ((d, base), bytes) in &self.memory {
                if *d == device
                    && address >= *base
                    && address + length as u64 <= base + bytes.len() as u64
                {
                    let offset = (address - base) as usize;
                    return Ok(bytes[offset..offset + length].to_vec());
                }
            }
            bail!("fake device {device}: no bytes at {address:#x}+{length}")
        }
    }

    fn package() -> PackageRef {
        PackageRef {
            path: "/tmp/pkg".into(),
            package_id: "00".into(),
            format: 6,
            rank: 0,
        }
    }

    fn config(selection: &str, output_dir: PathBuf) -> Config {
        Config {
            selections: Selection::parse_list(selection).unwrap(),
            output_dir,
            unknown_bytes: None,
            max_bytes: 1 << 20,
            arg_max_bytes: None,
            windows: Vec::new(),
            digest: false,
            device: 0,
            package: package(),
        }
    }

    fn node(ordinal: u64, function: &str, arg: u64) -> NodeSpec {
        node_args(ordinal, function, &[arg])
    }

    fn node_args(ordinal: u64, function: &str, args: &[u64]) -> NodeSpec {
        NodeSpec {
            ordinal,
            catalog: 1,
            module: "module-3".into(),
            function: function.into(),
            entry: function.into(),
            grid: [1, 1, 1],
            block: [128, 1, 1],
            shared: 0,
            args: args.iter().map(|arg| arg.to_le_bytes().to_vec()).collect(),
        }
    }

    fn temp(name: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "ember-capture-live-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&path);
        path
    }

    fn setup(
        selection: &str,
        dir: PathBuf,
        function: &str,
        arg: u64,
        region: Region,
    ) -> (LiveCapture, Fake) {
        let capture = LiveCapture::new(
            config(selection, dir),
            vec![region.clone()],
            vec![(region.base, region.size)],
        );
        capture.register_module("module-3", b"\x7fELF fake");
        capture.note_node(0x100, "decode8", node(5, function, arg));
        capture.register_exec(0x200, 0x100);
        let fake = Fake::with(region.device, region.base, &(0u8..=255).collect::<Vec<_>>());
        (capture, fake)
    }

    fn region() -> Region {
        Region {
            name: "device-3".into(),
            base: 0x1000,
            size: 256,
            kind: RegionKind::Device,
            device: 0,
        }
    }

    #[test]
    fn one_selected_launch_writes_a_record_with_both_images() {
        let dir = temp("record");
        let (capture, fake) = setup("decode8:kernel:0", dir.clone(), "kernel", 0x1000, region());
        assert_eq!(capture.before_launch(0x200, 7, &fake).unwrap(), Some(0));
        let written = capture.after_sync(7, &fake).unwrap();
        assert_eq!(written, vec![dir.clone()]);
        let loaded = Record::load(&dir).unwrap();
        let allocation = &loaded.record.allocations[0];
        assert_eq!(allocation.base, 0x1000);
        assert_eq!(allocation.size, 256);
        assert_eq!(allocation.captured, 256);
        assert_eq!(allocation.ranges.len(), 1);
        assert_eq!(loaded.record.args[0].pointer.as_ref().unwrap().extent, 256);
        assert_eq!(loaded.before_of(0).unwrap()[0], 0);
        assert_eq!(loaded.after_of(0).unwrap()[0], 0);
        assert_eq!(loaded.record.node.ordinal, 5);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_interior_pointer_records_the_whole_allocation_from_its_base() {
        let dir = temp("interior");
        let region = region();
        let capture = LiveCapture::new(
            config("decode8:kernel", dir.clone()),
            vec![region.clone()],
            vec![(region.base, region.size)],
        );
        capture.note_node(0x100, "decode8", node(0, "kernel", 0x1010));
        capture.register_exec(0x200, 0x100);
        let fake = Fake::with(0, 0x1000, &(0u8..=255).collect::<Vec<_>>());
        capture.before_launch(0x200, 7, &fake).unwrap();
        capture.after_sync(7, &fake).unwrap();
        let loaded = Record::load(&dir).unwrap();
        let pointer = loaded.record.args[0].pointer.as_ref().unwrap();
        assert_eq!(pointer.offset, 16);
        assert_eq!(pointer.extent, 240);
        assert_eq!(loaded.record.allocations[0].captured, 256);
        // The bytes below the pointer are part of the before-image.
        assert_eq!(loaded.allocation_before(0).unwrap()[0], 0);
        assert_eq!(loaded.before_of(0).unwrap()[0], 16);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_interior_pointer_replays_the_bytes_below_it() {
        let dir = temp("interior-replay");
        let region = region();
        let capture = LiveCapture::new(
            config("decode8:kernel", dir.clone()),
            vec![region.clone()],
            vec![(region.base, region.size)],
        );
        capture.note_node(0x100, "decode8", node(0, "kernel", 0x1010));
        capture.register_exec(0x200, 0x100);
        let fake = Fake::with(0, 0x1000, &(0u8..=255).collect::<Vec<_>>());
        capture.before_launch(0x200, 7, &fake).unwrap();
        capture.after_sync(7, &fake).unwrap();
        let loaded = Record::load(&dir).unwrap();
        let plans = crate::relocate::plan(&loaded).unwrap();
        assert_eq!(plans.len(), 1);
        assert_eq!(plans[0].data, (0u8..=255).collect::<Vec<_>>());
        let relocated = crate::relocate::apply(
            &loaded,
            &[crate::relocate::Assignment {
                device: 0,
                old_base: 0x1000,
                new_base: 0x9000,
                size: 256,
            }],
        )
        .unwrap();
        let pointer = u64::from_le_bytes(relocated.args[0][..8].try_into().unwrap());
        assert_eq!(pointer, 0x9010);
        let below = &plans[0].data[..16];
        assert_eq!(below, &(0u8..16).collect::<Vec<_>>());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn two_arguments_into_one_allocation_store_it_once() {
        let dir = temp("dedup-args");
        let region = region();
        let capture = LiveCapture::new(
            config("decode8:kernel", dir.clone()),
            vec![region.clone()],
            vec![(region.base, region.size)],
        );
        capture.note_node(
            0x100,
            "decode8",
            node_args(0, "kernel", &[0x1000, 0x1010, 0x1040]),
        );
        capture.register_exec(0x200, 0x100);
        let fake = Fake::with(0, 0x1000, &(0u8..=255).collect::<Vec<_>>());
        capture.before_launch(0x200, 7, &fake).unwrap();
        capture.after_sync(7, &fake).unwrap();
        let loaded = Record::load(&dir).unwrap();
        assert_eq!(loaded.record.allocations.len(), 1);
        assert_eq!(loaded.before.len(), 1);
        assert_eq!(loaded.record.args[1].pointer.as_ref().unwrap().offset, 16);
        assert_eq!(loaded.record.args[2].pointer.as_ref().unwrap().offset, 64);
        let files = std::fs::read_dir(dir.join("bytes")).unwrap().count();
        assert_eq!(files, 2, "one before and one after sidecar");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn peer_views_of_one_buffer_are_stored_once() {
        let dir = temp("dedup-peer");
        let mut region = region();
        region.size = 512;
        region.kind = RegionKind::Peer;
        region.device = 3;
        let capture = LiveCapture::new(
            config("decode8:kernel", dir.clone()),
            vec![region.clone()],
            vec![(region.base, region.size)],
        );
        let args: Vec<u64> = (0..34).map(|index| 0x1000 + index * 8).collect();
        capture.note_node(0x100, "decode8", node_args(0, "kernel", &args));
        capture.register_exec(0x200, 0x100);
        let fake = Fake::with(3, 0x1000, &[0xaa; 512]);
        capture.before_launch(0x200, 7, &fake).unwrap();
        capture.after_sync(7, &fake).unwrap();
        let loaded = Record::load(&dir).unwrap();
        assert_eq!(loaded.record.allocations.len(), 1);
        assert_eq!(loaded.record.allocations[0].device, 3);
        assert!(loaded
            .record
            .args
            .iter()
            .all(|arg| arg.pointer.as_ref().unwrap().device == 3));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_event_synced_launch_writes_the_record_without_stream_sync() {
        let dir = temp("event-sync");
        let (capture, fake) = setup("decode8:kernel", dir.clone(), "kernel", 0x1000, region());
        capture.before_launch(0x200, 7, &fake).unwrap();
        assert_eq!(capture.pending_stream(), Some(7));
        let written = capture.after_event_sync(&fake).unwrap();
        assert_eq!(written, vec![dir.clone()]);
        assert!(Record::load(&dir).is_ok());
        assert!(capture.pending_reason().is_none());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_pending_capture_makes_the_next_launch_refuse_loudly() {
        let dir = temp("pending-refuse");
        let (capture, fake) = setup("decode8:kernel", dir.clone(), "kernel", 0x1000, region());
        capture.before_launch(0x200, 7, &fake).unwrap();
        let error = capture.before_launch(0x200, 7, &fake).expect_err("refused");
        assert!(error.to_string().contains("synchronised"), "{error}");
        assert!(capture.refusal().is_some());
        assert!(!dir.exists());
        // The after-image would be read after the second launch, so the
        // already-taken before-image is dropped, not published.
        assert!(capture.after_sync(7, &fake).unwrap().is_empty());
        assert!(capture.after_event_sync(&fake).unwrap().is_empty());
        assert!(!dir.exists());
        assert!(capture.pending_reason().unwrap().contains("never matched"));
    }

    #[test]
    fn a_caller_window_captures_only_that_range() {
        let dir = temp("window");
        let mut config = config("decode8:kernel", dir.clone());
        config.unknown_bytes = None;
        config.windows = WindowSpec::parse_list("0:8:4").unwrap();
        let capture = LiveCapture::new(config, Vec::new(), vec![(0x2_0000_0000, 0x1000)]);
        capture.note_node(0x100, "decode8", node(0, "kernel", 0x2_0000_0000));
        capture.register_exec(0x200, 0x100);
        let mut memory = [0u8; 16];
        memory[8..12].copy_from_slice(&[7, 8, 9, 10]);
        let fake = Fake::with(0, 0x2_0000_0000, &memory);
        capture.before_launch(0x200, 7, &fake).unwrap();
        capture.after_sync(7, &fake).unwrap();
        let loaded = Record::load(&dir).unwrap();
        let allocation = &loaded.record.allocations[0];
        assert!(!allocation.size_known);
        assert_eq!(allocation.base, 0x2_0000_0000);
        assert_eq!(allocation.captured, 12);
        assert_eq!(
            allocation.ranges,
            vec![RangeRecord {
                offset: 8,
                length: 4
            }]
        );
        assert_eq!(&loaded.allocation_before(0).unwrap()[8..12], &[7, 8, 9, 10]);
        assert_eq!(loaded.record.args[0].pointer.as_ref().unwrap().extent, 12);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn unmapped_pages_inside_a_window_are_recorded_not_read() {
        let dir = temp("unmapped");
        let mut config = config("decode8:kernel", dir.clone());
        config.windows = WindowSpec::parse_list("0:0:8192").unwrap();
        let capture = LiveCapture::new(config, Vec::new(), vec![(0x2_0000_0000, 0x10000)]);
        capture.note_node(0x100, "decode8", node(0, "kernel", 0x2_0000_0000));
        capture.register_exec(0x200, 0x100);
        // Only the first 4 KiB page exists; the second half of the window is a
        // hole, as the real 1.56 GB state_pool has.
        let fake = Fake::with(0, 0x2_0000_0000, &[0x5a; 4096]);
        capture.before_launch(0x200, 7, &fake).unwrap();
        capture.after_sync(7, &fake).unwrap();
        let loaded = Record::load(&dir).unwrap();
        let allocation = &loaded.record.allocations[0];
        assert_eq!(
            allocation.ranges,
            vec![RangeRecord {
                offset: 0,
                length: 4096
            }]
        );
        assert_eq!(
            allocation.unmapped,
            vec![RangeRecord {
                offset: 4096,
                length: 4096
            }]
        );
        assert_eq!(allocation.captured, 4096);
        // The argument is clamped to the readable prefix.
        assert_eq!(loaded.record.args[0].pointer.as_ref().unwrap().extent, 4096);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_per_argument_cap_truncates_the_allocation_from_its_base() {
        let dir = temp("cap");
        let mut config = config("decode8:kernel", dir.clone());
        config.arg_max_bytes = Some(64);
        let region = region();
        let capture = LiveCapture::new(
            config,
            vec![region.clone()],
            vec![(region.base, region.size)],
        );
        capture.note_node(0x100, "decode8", node(0, "kernel", 0x1010));
        capture.register_exec(0x200, 0x100);
        let fake = Fake::with(0, 0x1000, &(0u8..=255).collect::<Vec<_>>());
        capture.before_launch(0x200, 7, &fake).unwrap();
        capture.after_sync(7, &fake).unwrap();
        let loaded = Record::load(&dir).unwrap();
        let allocation = &loaded.record.allocations[0];
        assert_eq!(allocation.captured, 64);
        assert_eq!(allocation.size, 256);
        assert_eq!(loaded.record.args[0].pointer.as_ref().unwrap().extent, 48);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_allocation_above_the_ceiling_refuses_without_an_explicit_cap() {
        let dir = temp("ceiling");
        let mut config = config("decode8:kernel", dir.clone());
        config.max_bytes = 128;
        let region = region();
        let capture = LiveCapture::new(config, vec![region.clone()], Vec::new());
        capture.note_node(0x100, "decode8", node(0, "kernel", 0x1000));
        capture.register_exec(0x200, 0x100);
        let fake = Fake::with(0, 0x1000, &[0; 256]);
        let error = capture.before_launch(0x200, 7, &fake).expect_err("refused");
        assert!(
            error.to_string().contains("EMBER_CAPTURE_ARG_MAX_BYTES"),
            "{error}"
        );
        assert!(!dir.exists());
    }

    #[test]
    fn a_pointer_beyond_the_cap_is_refused_with_the_window_hint() {
        let dir = temp("cap-refused");
        let mut config = config("decode8:kernel", dir.clone());
        config.arg_max_bytes = Some(16);
        let region = region();
        let capture = LiveCapture::new(config, vec![region], Vec::new());
        capture.note_node(0x100, "decode8", node(0, "kernel", 0x1020));
        capture.register_exec(0x200, 0x100);
        let fake = Fake::with(0, 0x1000, &[0; 256]);
        let error = capture.before_launch(0x200, 7, &fake).expect_err("refused");
        assert!(
            error.to_string().contains("EMBER_CAPTURE_WINDOWS"),
            "{error}"
        );
        assert!(!dir.exists());
    }

    #[test]
    fn a_three_node_list_captures_three_records_on_one_launch() {
        let dir = temp("list");
        let region = region();
        let capture = LiveCapture::new(
            config("decode8:1-3", dir.clone()),
            vec![region.clone()],
            vec![(region.base, region.size)],
        );
        capture.note_node(0x100, "decode8", node(1, "kernel-a", 0x1000));
        capture.note_node(0x100, "decode8", node(2, "kernel-b", 0x1010));
        capture.note_node(0x100, "decode8", node(3, "kernel-c", 0x1020));
        capture.register_exec(0x200, 0x100);
        let fake = Fake::with(0, 0x1000, &(0u8..=255).collect::<Vec<_>>());
        assert_eq!(capture.before_launch(0x200, 7, &fake).unwrap(), Some(0));
        let written = capture.after_sync(7, &fake).unwrap();
        assert_eq!(written.len(), 3);
        for path in &written {
            let loaded = Record::load(path).unwrap();
            assert!(loaded.record.node.ordinal >= 1 && loaded.record.node.ordinal <= 3);
        }
        assert!(capture.finished());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_node_range_and_windows_parse() {
        let selections = Selection::parse_list("decode8:10-12,decode16:kernel:1").unwrap();
        assert_eq!(selections.len(), 4);
        assert_eq!(selections[0].node, NodeSelector::Ordinal(10));
        assert_eq!(selections[2].node, NodeSelector::Ordinal(12));
        assert_eq!(selections[3].graph, "decode16");
        assert_eq!(selections[3].occurrence, 1);
        let windows = WindowSpec::parse_list("1:0:24354816;2:0x1000:4096").unwrap();
        assert_eq!(windows[0].arg, 1);
        assert_eq!(windows[0].length, 24_354_816);
        assert_eq!(windows[1].offset, 0x1000);
        assert!(WindowSpec::parse_list("1:0:0").is_err());
        assert!(WindowSpec::parse_list("1:0:1,1:0:2").is_err());

        let launches =
            Selection::parse_list("decode8:10-12@launch=3,4,5,decode16:*@launch=0").unwrap();
        assert_eq!(launches.len(), 4);
        for selection in &launches[..3] {
            assert_eq!(selection.launches, vec![3, 4, 5]);
            assert!(selection.launch_explicit);
            let NodeSelector::Ordinal(ordinal) = &selection.node else {
                panic!("expected an ordinal selection");
            };
            assert_eq!(selection.describe_node(), format!("decode8:#{ordinal}"));
        }
        assert_eq!(launches[3].node, NodeSelector::All);
        assert_eq!(launches[3].launches, vec![0]);
        assert!(launches[3].launch_explicit);
        assert_eq!(launches[3].describe(), "decode16:*@launch=0");
        let single = Selection::parse("decode8:kernel@launch=3,4,5").unwrap();
        assert_eq!(single.launches, vec![3, 4, 5]);
        assert_eq!(single.describe(), "decode8:kernel@launch=3,4,5");
        assert!(Selection::parse_list("decode8:0@launch=3,3").is_err());
        assert!(Selection::parse_list("decode8:0@launch=").is_err());
        assert!(Selection::parse_list("decode8:*:1").is_err());
        assert!(Selection::parse_list("decode8:0@step=3").is_err());
    }

    #[test]
    fn the_named_node_occurrence_is_the_one_captured() {
        let dir = temp("occurrence");
        let capture = LiveCapture::new(
            config("decode8:kernel:2", dir.clone()),
            vec![region()],
            vec![(region().base, region().size)],
        );
        capture.register_module("module-3", b"elf");
        for ordinal in 0..3 {
            capture.note_node(0x100, "decode8", node(ordinal, "kernel", 0x1000));
        }
        capture.register_exec(0x200, 0x100);
        let fake = Fake::with(0, 0x1000, &(0u8..=255).collect::<Vec<_>>());
        assert_eq!(capture.before_launch(0x200, 7, &fake).unwrap(), Some(0));
        assert_eq!(capture.after_sync(7, &fake).unwrap(), vec![dir.clone()]);
        let loaded = Record::load(&dir).unwrap();
        assert_eq!(loaded.record.node.ordinal, 2);
        // One record per selection per process: a later launch of the same
        // graph is not captured even when it matches the same node.
        assert_eq!(capture.before_launch(0x200, 7, &fake).unwrap(), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_occurrence_past_the_matching_nodes_is_refused() {
        let dir = temp("occurrence-past");
        let capture = LiveCapture::new(
            config("decode8:kernel:3", dir.clone()),
            vec![region()],
            Vec::new(),
        );
        capture.note_node(0x100, "decode8", node(0, "kernel", 0x1000));
        capture.register_exec(0x200, 0x100);
        let fake = Fake::with(0, 0x1000, &[0; 8]);
        let error = capture.before_launch(0x200, 7, &fake).expect_err("refused");
        assert!(error.to_string().contains("not occurrence 3"), "{error}");
    }

    #[test]
    fn an_unknown_extent_without_a_caller_length_is_refused_and_writes_nothing() {
        let dir = temp("unknown");
        let capture = LiveCapture::new(
            config("decode8:kernel", dir.clone()),
            Vec::new(),
            vec![(0x2_0000_0000, 0x1000)],
        );
        // The address is inside a reservation but in no allocation.
        capture.note_node(0x100, "decode8", node(0, "kernel", 0x2_0000_0000));
        capture.register_exec(0x200, 0x100);
        let fake = Fake::default();
        let error = capture.before_launch(0x200, 7, &fake).expect_err("refused");
        assert!(
            error.to_string().contains("unknown extent")
                || error.to_string().contains("inside no allocation"),
            "{error}"
        );
        assert!(!dir.exists());
        assert!(capture.refusal().is_some());
    }

    #[test]
    fn a_caller_length_captures_an_unknown_extent_as_such() {
        let dir = temp("unknown-sized");
        let mut config = config("decode8:kernel", dir.clone());
        config.unknown_bytes = Some(8);
        let capture = LiveCapture::new(config, Vec::new(), Vec::new());
        capture.register_module("module-3", b"elf");
        capture.note_node(0x100, "decode8", node(0, "kernel", 0x2_0000_0000));
        capture.register_exec(0x200, 0x100);
        let fake = Fake::with(0, 0x2_0000_0000, &[1, 2, 3, 4, 5, 6, 7, 8]);
        capture.before_launch(0x200, 7, &fake).unwrap();
        capture.after_sync(7, &fake).unwrap();
        let loaded = Record::load(&dir).unwrap();
        let allocation = &loaded.record.allocations[0];
        assert!(!allocation.size_known);
        assert_eq!(allocation.size, 8);
        assert_eq!(allocation.captured, 8);
        assert_eq!(allocation.memory, "device");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_peer_allocation_is_captured_from_its_owning_device() {
        let dir = temp("peer");
        let mut region = region();
        region.kind = RegionKind::Peer;
        region.device = 3;
        let (capture, fake) = setup("decode8:kernel", dir.clone(), "kernel", 0x1000, region);
        capture.before_launch(0x200, 7, &fake).unwrap();
        capture.after_sync(7, &fake).unwrap();
        let loaded = Record::load(&dir).unwrap();
        assert_eq!(loaded.record.allocations[0].device, 3);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn repeated_kernel_names_take_the_first_occurrence_by_default() {
        let dir = temp("ambiguous");
        let capture = LiveCapture::new(
            config("decode8:kernel", dir.clone()),
            vec![region()],
            Vec::new(),
        );
        capture.note_node(0x100, "decode8", node(4, "kernel", 0x1000));
        capture.note_node(0x100, "decode8", node(5, "kernel", 0x1000));
        capture.register_exec(0x200, 0x100);
        let fake = Fake::with(0, 0x1000, &[1; 256]);
        assert_eq!(capture.before_launch(0x200, 7, &fake).unwrap(), Some(0));
        capture.after_sync(7, &fake).unwrap();
        let loaded = Record::load(&dir).unwrap();
        assert_eq!(loaded.record.node.ordinal, 4);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_failed_read_refuses_the_capture_instead_of_dropping_the_argument() {
        let dir = temp("read-failure");
        let (capture, _) = setup("decode8:kernel", dir.clone(), "kernel", 0x1000, region());
        let error = capture
            .before_launch(0x200, 7, &Fake::default())
            .expect_err("refused");
        assert!(error.to_string().contains("before-image"), "{error}");
        assert!(!dir.exists());
        assert!(capture.refusal().is_some());
    }

    #[test]
    fn a_selected_launch_is_captured_at_launch_three() {
        let dir = temp("launch-three");
        let (capture, mut fake) = setup(
            "decode8:kernel@launch=3",
            dir.clone(),
            "kernel",
            0x1000,
            region(),
        );
        for launch in 0..3 {
            assert_eq!(capture.before_launch(0x200, 7, &fake).unwrap(), None);
            assert!(capture.after_sync(7, &fake).unwrap().is_empty());
            assert!(capture.pending_stream().is_none());
            assert!(!dir.exists());
            fake.set(0, 0x1000, &[launch as u8 + 1; 256]);
        }
        assert_eq!(fake.reads(), 0, "earlier launches must not read buffers");
        assert_eq!(capture.before_launch(0x200, 7, &fake).unwrap(), Some(3));
        assert_eq!(capture.pending_stream(), Some(7));
        fake.set(0, 0x1000, &[0x55; 256]);
        assert_eq!(capture.after_sync(7, &fake).unwrap(), vec![dir.clone()]);
        let loaded = Record::load(&dir).unwrap();
        assert_eq!(loaded.record.launch_index, 3);
        assert_eq!(loaded.before_of(0).unwrap()[0], 3);
        assert_eq!(loaded.after_of(0).unwrap()[0], 0x55);
        assert!(fake.reads() > 0);
        assert!(capture.finished());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_launch_list_captures_each_launch_in_one_process() {
        let dir = temp("launch-list");
        let (capture, mut fake) = setup(
            "decode8:kernel@launch=1,3",
            dir.clone(),
            "kernel",
            0x1000,
            region(),
        );
        assert_eq!(capture.before_launch(0x200, 7, &fake).unwrap(), None);
        assert!(capture.after_sync(7, &fake).unwrap().is_empty());
        fake.set(0, 0x1000, &[0xa1; 256]);
        assert_eq!(capture.before_launch(0x200, 7, &fake).unwrap(), Some(1));
        fake.set(0, 0x1000, &[0xa2; 256]);
        let first = capture.after_sync(7, &fake).unwrap();
        assert_eq!(first.len(), 1);
        assert!(first[0]
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .contains("-launch1"));
        assert_eq!(capture.before_launch(0x200, 7, &fake).unwrap(), None);
        assert!(capture.after_sync(7, &fake).unwrap().is_empty());
        fake.set(0, 0x1000, &[0xb1; 256]);
        assert_eq!(capture.before_launch(0x200, 7, &fake).unwrap(), Some(3));
        fake.set(0, 0x1000, &[0xb2; 256]);
        let second = capture.after_sync(7, &fake).unwrap();
        assert_eq!(second.len(), 1);
        assert!(second[0]
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .contains("-launch3"));
        let one = Record::load(&first[0]).unwrap();
        assert_eq!(one.record.launch_index, 1);
        assert_eq!(one.before_of(0).unwrap()[0], 0xa1);
        assert_eq!(one.after_of(0).unwrap()[0], 0xa2);
        let three = Record::load(&second[0]).unwrap();
        assert_eq!(three.record.launch_index, 3);
        assert_eq!(three.before_of(0).unwrap()[0], 0xb1);
        assert_eq!(three.after_of(0).unwrap()[0], 0xb2);
        assert!(capture.finished());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn digest_mode_writes_only_argument_hashes() {
        let dir = temp("digest");
        let mut config = config("decode8:kernel@launch=2", dir.clone());
        config.digest = true;
        let region = region();
        let capture = LiveCapture::new(
            config,
            vec![region.clone()],
            vec![(region.base, region.size)],
        );
        capture.register_module("module-3", b"elf");
        capture.note_node(0x100, "decode8", node(5, "kernel", 0x1000));
        capture.register_exec(0x200, 0x100);
        let mut fake = Fake::with(0, 0x1000, &(0u8..=255).collect::<Vec<_>>());
        assert_eq!(capture.before_launch(0x200, 7, &fake).unwrap(), None);
        assert!(capture.after_sync(7, &fake).unwrap().is_empty());
        assert_eq!(capture.before_launch(0x200, 7, &fake).unwrap(), None);
        assert!(capture.after_sync(7, &fake).unwrap().is_empty());
        fake.set(0, 0x1000, &[0x11; 256]);
        assert_eq!(capture.before_launch(0x200, 7, &fake).unwrap(), Some(2));
        fake.set(0, 0x1000, &[0x22; 256]);
        assert_eq!(capture.after_sync(7, &fake).unwrap(), vec![dir.clone()]);
        let digest = DigestRecord::load(&dir).unwrap();
        assert_eq!(digest.format, DIGEST_FORMAT);
        assert_eq!(digest.graph, "decode8");
        assert_eq!(digest.launch_index, 2);
        assert_eq!(digest.device, 0);
        assert_eq!(digest.package_id, "00");
        assert_eq!(digest.node.ordinal, 5);
        assert_eq!(digest.arguments.len(), 1);
        let arg = &digest.arguments[0];
        assert_eq!(arg.index, 0);
        assert_eq!(arg.width, 8);
        assert_eq!(arg.offset, 0);
        assert_eq!(arg.length, 256);
        assert_eq!(arg.before_sha256, sha256_hex(&[0x11; 256]));
        assert_eq!(arg.after_sha256, sha256_hex(&[0x22; 256]));
        assert!(dir.join("digest.json").is_file());
        assert!(!dir.join("record.json").exists());
        assert!(!dir.join("bytes").exists());
        assert!(capture.finished());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn digest_hashes_only_the_caller_window() {
        let dir = temp("digest-window");
        let mut config = config("decode8:kernel@launch=1", dir.clone());
        config.digest = true;
        config.windows = WindowSpec::parse_list("0:4:4").unwrap();
        let region = region();
        let capture = LiveCapture::new(
            config,
            vec![region.clone()],
            vec![(region.base, region.size)],
        );
        capture.register_module("module-3", b"elf");
        capture.note_node(0x100, "decode8", node(5, "kernel", 0x1010));
        capture.register_exec(0x200, 0x100);
        let mut fake = Fake::with(0, 0x1000, &(0u8..=255).collect::<Vec<_>>());
        assert_eq!(capture.before_launch(0x200, 7, &fake).unwrap(), None);
        assert!(capture.after_sync(7, &fake).unwrap().is_empty());
        assert_eq!(capture.before_launch(0x200, 7, &fake).unwrap(), Some(1));
        let mut after = vec![0xee; 256];
        after[20..24].copy_from_slice(&[9, 9, 9, 9]);
        fake.set(0, 0x1000, &after);
        assert_eq!(capture.after_sync(7, &fake).unwrap(), vec![dir.clone()]);
        let digest = DigestRecord::load(&dir).unwrap();
        let arg = &digest.arguments[0];
        assert_eq!(arg.offset, 20);
        assert_eq!(arg.length, 4);
        assert_eq!(arg.before_sha256, sha256_hex(&[20, 21, 22, 23]));
        assert_eq!(arg.after_sha256, sha256_hex(&[9, 9, 9, 9]));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn launch_indexes_are_counted_per_graph() {
        let dir = temp("per-graph");
        let region = region();
        let capture = LiveCapture::new(
            config("decode8:kernel@launch=2", dir.clone()),
            vec![region.clone()],
            vec![(region.base, region.size)],
        );
        capture.note_node(0x100, "decode8", node(0, "kernel", 0x1000));
        capture.note_node(0x101, "decode16", node(0, "other", 0x1000));
        capture.register_exec(0x200, 0x100);
        capture.register_exec(0x300, 0x101);
        let fake = Fake::with(0, 0x1000, &(0u8..=255).collect::<Vec<_>>());
        for _ in 0..3 {
            assert_eq!(capture.before_launch(0x300, 7, &fake).unwrap(), None);
            assert!(capture.after_sync(7, &fake).unwrap().is_empty());
        }
        assert_eq!(capture.before_launch(0x200, 7, &fake).unwrap(), None);
        assert!(capture.after_sync(7, &fake).unwrap().is_empty());
        assert_eq!(capture.before_launch(0x200, 7, &fake).unwrap(), None);
        assert_eq!(capture.before_launch(0x200, 7, &fake).unwrap(), Some(2));
        assert_eq!(capture.after_sync(7, &fake).unwrap(), vec![dir.clone()]);
        assert_eq!(Record::load(&dir).unwrap().record.launch_index, 2);
        assert!(capture.finished());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_star_digest_sweep_covers_every_node_at_the_selected_launch() {
        let dir = temp("all-nodes");
        let mut config = config("decode8:*@launch=1", dir.clone());
        config.digest = true;
        let region = region();
        let capture = LiveCapture::new(
            config,
            vec![region.clone()],
            vec![(region.base, region.size)],
        );
        capture.note_node(0x100, "decode8", node(1, "kernel-a", 0x1000));
        capture.note_node(0x100, "decode8", node(2, "kernel-b", 0x1010));
        capture.register_exec(0x200, 0x100);
        let fake = Fake::with(0, 0x1000, &(0u8..=255).collect::<Vec<_>>());
        assert_eq!(capture.before_launch(0x200, 7, &fake).unwrap(), None);
        assert_eq!(capture.before_launch(0x200, 7, &fake).unwrap(), Some(1));
        let written = capture.after_sync(7, &fake).unwrap();
        assert_eq!(written.len(), 2);
        let mut ordinals: Vec<u64> = written
            .iter()
            .map(|path| DigestRecord::load(path).unwrap().node.ordinal)
            .collect();
        ordinals.sort_unstable();
        assert_eq!(ordinals, vec![1, 2]);
        for path in &written {
            assert!(path
                .file_name()
                .unwrap()
                .to_str()
                .unwrap()
                .contains("-launch1"));
            let digest = DigestRecord::load(path).unwrap();
            assert_eq!(digest.launch_index, 1);
            assert_eq!(digest.arguments.len(), 1);
            assert!(path.join("digest.json").is_file());
            assert!(!path.join("record.json").exists());
        }
        assert!(capture.finished());
        std::fs::remove_dir_all(&dir).unwrap();
    }
