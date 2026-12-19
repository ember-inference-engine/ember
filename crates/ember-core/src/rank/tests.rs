//! The `rank` module tests, moved out of `rank/mod.rs` unchanged.
    use super::*;
    use crate::manifest::{
        Backing, Footer, GraphRow, Reservation, SchedulerBuffer, SchedulerLayout,
    };
    use crate::pb::{put_bytes, put_msg, put_str, put_u64};

    // ---------------------------------------------------------- fixtures

    fn manifest_bytes(records: &[Option<u64>], tp: Option<u64>) -> Vec<u8> {
        let mut man = Vec::new();
        put_u64(&mut man, 1, 4);
        put_bytes(&mut man, 2, &[0x11; 32]);
        put_bytes(&mut man, 3, &[0x22; 32]);

        let mut sec1 = Vec::new();
        if let Some(tp) = tp {
            let mut plan = Vec::new();
            put_u64(&mut plan, 1, tp);
            let mut base = Vec::new();
            put_str(&mut base, 1, "synthetic");
            put_msg(&mut base, 3, &plan);
            let mut info = Vec::new();
            put_u64(&mut info, 1, 1);
            put_msg(&mut info, 10, &base);
            put_msg(&mut sec1, 1, &info);
        }
        for (id, payload) in [(1u64, sec1.as_slice()), (2, &[][..]), (3, &[][..])] {
            let mut body = Vec::new();
            put_u64(&mut body, 1, id);
            put_bytes(&mut body, 2, payload);
            put_msg(&mut man, 4, &body);
        }

        for rank in records {
            let mut bundle = Vec::new();
            put_bytes(&mut bundle, 1, b"\x0c\x00");
            let mut execution = Vec::new();
            put_u64(&mut execution, 1, 3);
            put_msg(&mut bundle, 7, &execution);
            put_msg(&mut bundle, 8, &[]);
            let mut payload = Vec::new();
            if let Some(rank) = rank {
                put_u64(&mut payload, 1, *rank);
            }
            put_msg(&mut payload, 2, &bundle);
            let mut record = Vec::new();
            put_u64(&mut record, 1, 4);
            put_bytes(&mut record, 2, &payload);
            put_bytes(&mut record, 3, &[0u8; 64]);
            put_msg(&mut man, 5, &record);
        }
        man
    }

    fn directory(
        graphs: Vec<GraphRow>,
        buffers: Vec<SchedulerBuffer>,
        reservations: Vec<Reservation>,
    ) -> Directory {
        Directory {
            magic: vec![0x0c, 0],
            reservations,
            context: Default::default(),
            scheduler: Some(SchedulerLayout {
                abi_version: 1,
                concurrency: 4,
                state_pool_bytes: 1024,
                buffers,
                graphs: Vec::new(),
                tuning_graphs: Vec::new(),
            }),
            devices: Vec::new(),
            modules: Vec::new(),
            catalog: Vec::new(),
            graphs,
            files: Vec::new(),
            table3: Vec::new(),
            table4: Vec::new(),
            footer: Footer {
                total: 0,
                hash: [0u8; 32],
                external: 0,
            },
            reservations_sha: String::new(),
        }
    }

    fn graph(name: &str, kind: u64) -> GraphRow {
        GraphRow {
            name: name.into(),
            kind,
            flags: None,
            file: String::new(),
            non_edge_records: 11,
            edge_records: 22,
            kernel_ids: Vec::new(),
        }
    }

    fn buffer(name: &str, capacity: u64) -> SchedulerBuffer {
        SchedulerBuffer {
            name: name.into(),
            capacity,
            dtype: "u32".into(),
            shape: vec![capacity / 4],
            layout: Vec::new(),
            backing: Backing::Other {
                name: String::new(),
                extra: Vec::new(),
            },
        }
    }

    fn rank_plan(rank: RankId, reservations: Vec<Reservation>) -> LoadRankPlan {
        let directory = directory(Vec::new(), Vec::new(), reservations);
        let plan = LoadPlan::build(&directory).unwrap();
        let schedule = LoadSchedule::build(&directory, &plan).unwrap();
        LoadRankPlan {
            rank,
            directory,
            plan,
            schedule,
        }
    }

    // ---------------------------------------------------------- rank set

    #[test]
    fn rank_zero_omits_the_field_and_is_selected_by_field_not_position() {
        // Section order deliberately differs from rank order.
        let raw = manifest_bytes(&[Some(1), None, Some(3), Some(2)], None);
        let manifest = Manifest::parse(&raw).unwrap();
        let set = RankSet::from_manifest(&manifest).unwrap();
        assert_eq!(set.degree(), 4);
        assert_eq!(set.rank_ids().collect::<Vec<_>>(), vec![0, 1, 2, 3]);
        for rank in 0..4 {
            assert_eq!(set.get(rank).unwrap().rank, rank);
        }
        // Rank 0 is the record whose field was omitted, not the first record.
        assert_eq!(
            set.get(0).unwrap().payload,
            RankPayload::Directory(manifest.directories()[1].1)
        );
    }

    #[test]
    fn duplicate_rank_is_refused_including_none_plus_some_zero() {
        let raw = manifest_bytes(&[None, Some(0)], None);
        let manifest = Manifest::parse(&raw).unwrap();
        let error = RankSet::from_manifest(&manifest).unwrap_err().to_string();
        assert!(error.contains("repeat rank"), "{error}");
        assert!(error.contains('0'), "{error}");

        let raw = manifest_bytes(&[Some(1), Some(1), Some(0), Some(2)], None);
        let manifest = Manifest::parse(&raw).unwrap();
        let error = RankSet::from_manifest(&manifest).unwrap_err().to_string();
        assert!(error.contains("repeat rank"), "{error}");
        assert!(error.contains('1'), "{error}");
    }

    #[test]
    fn missing_and_out_of_range_ranks_are_refused() {
        let raw = manifest_bytes(&[Some(0), Some(2)], None);
        let manifest = Manifest::parse(&raw).unwrap();
        let error = RankSet::from_manifest(&manifest).unwrap_err().to_string();
        assert!(error.contains("out-of-range"), "{error}");
        assert!(error.contains('2'), "{error}");
        assert!(error.contains("missing"), "{error}");
        assert!(error.contains('1'), "{error}");

        let raw = manifest_bytes(&[Some(0), Some(1), Some(2), Some(3), Some(5)], None);
        let manifest = Manifest::parse(&raw).unwrap();
        let error = RankSet::from_manifest(&manifest).unwrap_err().to_string();
        assert!(error.contains('5'), "{error}");
        assert!(error.contains('4'), "{error}");
    }

    #[test]
    fn degree_is_the_directory_count_not_plan_tp() {
        // A tp4 package declares plan.tp = 1 in the official packages; here the
        // contrast is explicit in both directions.
        let raw = manifest_bytes(&[None, Some(1), Some(2), Some(3)], Some(1));
        let manifest = Manifest::parse(&raw).unwrap();
        let set = RankSet::from_manifest(&manifest).unwrap();
        assert_eq!(set.degree(), 4);
        assert_eq!(
            manifest.facts().unwrap().info.base.unwrap().plan.tp,
            1,
            "the package really declares tp = 1"
        );

        let raw = manifest_bytes(&[None], Some(4));
        let manifest = Manifest::parse(&raw).unwrap();
        let set = RankSet::from_manifest(&manifest).unwrap();
        assert_eq!(set.degree(), 1);
        assert_eq!(
            manifest.facts().unwrap().info.base.unwrap().plan.tp,
            4,
            "plan.tp is a mismatch to report, never a rank count"
        );
        assert_eq!(
            Topology::classify(set.degree(), None).unwrap(),
            Topology::SingleRank
        );
    }

    #[test]
    fn single_rank_package_selects_the_same_parsed_directory_as_today() {
        let raw = manifest_bytes(&[None], None);
        let manifest = Manifest::parse(&raw).unwrap();
        let set = RankSet::from_manifest(&manifest).unwrap();
        assert_eq!(set.degree(), 1);
        let selected = set.get(0).unwrap().directory().unwrap();
        let today = manifest.directory().unwrap();
        assert_eq!(
            serde_json::to_string(&selected).unwrap(),
            serde_json::to_string(&today).unwrap(),
            "single-rank selection must be byte-identical to Metadata::directory()"
        );

        let metadata = Metadata::parse(&raw, u64::MAX).unwrap();
        assert!(refuse_multi_rank(&metadata).is_ok());
    }

    #[test]
    fn format6_single_rank_selects_the_same_parsed_directory_as_today() {
        let fixture = crate::format6::tests::build(crate::format6::tests::Opts::default());
        let envelope =
            crate::format6::Format6::parse(&fixture.envelope, fixture.payload.len() as u64)
                .unwrap();
        let set = RankSet::from_format6(&envelope).unwrap();
        assert_eq!(set.degree(), 1);
        let selected = set.get(0).unwrap().directory().unwrap();
        let today = envelope.directory().unwrap();
        assert_eq!(
            serde_json::to_string(&selected).unwrap(),
            serde_json::to_string(&today).unwrap(),
            "format-6 single-rank selection must match Format6::directory()"
        );
    }

    #[test]
    fn serve_refuses_a_multi_rank_package_with_the_count() {
        let raw = manifest_bytes(&[None, Some(1), Some(2), Some(3)], Some(1));
        let metadata = Metadata::parse(&raw, u64::MAX).unwrap();
        let error = refuse_multi_rank(&metadata).unwrap_err().to_string();
        assert!(error.contains("4 ranks"), "{error}");
        assert!(error.contains("refusing"), "{error}");
        assert!(error.contains("rank 0"), "{error}");
    }

    /// Like [`manifest_bytes`] for a single directory record, but the payload's
    /// field-1 bytes are written by `rank_fields`, so tests can emit malformed
    /// rank fields the valid-only fixture cannot express.
    fn manifest_bytes_raw(rank_fields: impl FnOnce(&mut Vec<u8>)) -> Vec<u8> {
        let mut man = manifest_bytes(&[], None);
        let mut bundle = Vec::new();
        put_bytes(&mut bundle, 1, b"\x0c\x00");
        put_msg(&mut bundle, 8, &[]);
        let mut payload = Vec::new();
        rank_fields(&mut payload);
        put_msg(&mut payload, 2, &bundle);
        let mut record = Vec::new();
        put_u64(&mut record, 1, 4);
        put_bytes(&mut record, 2, &payload);
        put_bytes(&mut record, 3, &[0u8; 64]);
        put_msg(&mut man, 5, &record);
        man
    }

    #[test]
    fn malformed_rank_field_of_wrong_wire_type_fails_closed_at_parse() {
        let raw = manifest_bytes_raw(|payload| {
            put_bytes(payload, 1, b"x");
        });
        let error = Manifest::parse(&raw).unwrap_err().to_string();
        assert!(
            error.contains("directory record 1 carries rank field 1 as wire type 2, not a varint"),
            "{error}"
        );

        let error = crate::Metadata::parse(&raw, u64::MAX)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("directory record 1 carries rank field 1 as wire type 2, not a varint"),
            "{error}"
        );
    }

    #[test]
    fn repeated_rank_field_fails_closed_at_parse() {
        let raw = manifest_bytes_raw(|payload| {
            put_u64(payload, 1, 0);
            put_u64(payload, 1, 3);
        });
        let error = Manifest::parse(&raw).unwrap_err().to_string();
        assert!(
            error.contains(
                "directory record 1 repeats rank field 1 (varint then varint); the rank field may appear at most once"
            ),
            "{error}"
        );

        let error = crate::Metadata::parse(&raw, u64::MAX)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains(
                "directory record 1 repeats rank field 1 (varint then varint); the rank field may appear at most once"
            ),
            "{error}"
        );
    }

    #[test]
    fn present_varint_rank_field_is_honored_and_omission_still_means_rank_0() {
        let raw = manifest_bytes(&[Some(3)], None);
        let manifest = Manifest::parse(&raw).unwrap();
        let directories = manifest.directories();
        assert_eq!(directories.len(), 1);
        assert_eq!(directories[0].0, Some(3));
        let directory = RankRecord {
            rank: 3,
            payload: RankPayload::Directory(directories[0].1),
        }
        .directory()
        .unwrap();
        assert_eq!(directory.magic, vec![0x0c, 0]);

        let raw = manifest_bytes(&[None], None);
        let manifest = Manifest::parse(&raw).unwrap();
        assert_eq!(manifest.directories()[0].0, None);
    }

    // ---------------------------------------------------------- devices

    #[test]
    fn devices_must_match_the_degree() {
        assert!(choose_devices(&[0, 1], 2, None).is_ok());
        assert!(choose_devices(&[0], 2, None).is_err(), "fewer than degree");
        assert!(
            choose_devices(&[0, 1, 2], 2, Some(&[0])).is_err(),
            "fewer requested"
        );
        assert!(
            choose_devices(&[0, 1, 2], 2, Some(&[0, 1, 2])).is_err(),
            "more than degree is replication"
        );
        assert!(
            choose_devices(&[0, 1], 2, Some(&[1, 1])).is_err(),
            "duplicate"
        );
        assert!(
            choose_devices(&[0, 1], 2, Some(&[0, 9])).is_err(),
            "not visible"
        );
        assert!(
            choose_devices(&[0, 1], 2, Some(&[0, -1])).is_err(),
            "negative"
        );
        assert!(
            choose_devices(&[0, 0], 2, None).is_err(),
            "duplicate visible"
        );
        assert!(choose_devices(&[], 1, None).is_err(), "no visible device");
        assert!(choose_devices(&[0], 0, None).is_err(), "degree 0");
        assert!(
            choose_devices(&[-1, 0], 1, None).is_err(),
            "negative visible"
        );
    }

    #[test]
    fn default_devices_are_the_first_visible_ordinals() {
        let set = choose_devices(&[7, 8, 9], 2, None).unwrap();
        assert_eq!(set.ordinals(), &[7, 8]);
        assert_eq!(set.ordinal(0).unwrap(), 7);
        assert_eq!(set.ordinal(1).unwrap(), 8);
        assert_eq!(set.owner(8), Some(1));
        assert_eq!(set.owner(9), None);
        assert!(set.ordinal(2).is_err());
    }

    #[test]
    fn topology_classification_is_fail_closed() {
        assert_eq!(Topology::classify(1, None).unwrap(), Topology::SingleRank);
        assert!(Topology::classify(1, Some(Topology::SameProcessTp)).is_err());
        assert!(
            Topology::classify(2, None).is_err(),
            "no topology is not TP"
        );
        assert_eq!(
            Topology::classify(2, Some(Topology::SameProcessTp)).unwrap(),
            Topology::SameProcessTp
        );
        assert_eq!(
            Topology::classify(2, Some(Topology::MultiHost { hosts: 2 })).unwrap(),
            Topology::MultiHost { hosts: 2 }
        );
        assert!(Topology::classify(2, Some(Topology::MultiHost { hosts: 3 })).is_err());
        assert!(Topology::classify(2, Some(Topology::SingleRank)).is_err());
        assert!(Topology::classify(0, None).is_err());
        assert!(Topology::SingleRank.execution_supported());
        assert!(!Topology::SameProcessTp.execution_supported());
        assert!(!Topology::MultiHost { hosts: 2 }.execution_supported());
        assert!(Topology::SameProcessTp
            .require_execution_supported()
            .is_err());
        assert_eq!(Topology::MultiHost { hosts: 2 }.api_owner(), 0);
    }

    // ---------------------------------------------------------- layout

    #[test]
    fn layout_agreement_names_the_first_difference_and_both_ranks() {
        let base = directory(
            vec![graph("decode1", 1)],
            vec![buffer("page_tables", 64)],
            Vec::new(),
        );

        let mut other = base.clone();
        other.graphs[0].kind = 2;
        let error = agree_layout(&base, &other, 0, 1).unwrap_err().to_string();
        assert!(error.contains("decode1"), "{error}");
        assert!(error.contains("rank 0"), "{error}");
        assert!(error.contains("rank 1"), "{error}");
        assert!(error.contains("kind 1"), "{error}");

        let mut other = base.clone();
        other.scheduler.as_mut().unwrap().buffers[0].capacity = 128;
        let error = agree_layout(&base, &other, 0, 1).unwrap_err().to_string();
        assert!(error.contains("page_tables"), "{error}");
        assert!(error.contains("capacity 64"), "{error}");
        assert!(error.contains("capacity 128"), "{error}");

        let mut other = base.clone();
        other.scheduler.as_mut().unwrap().concurrency = 8;
        let error = agree_layout(&base, &other, 0, 1).unwrap_err().to_string();
        assert!(error.contains("concurrency 4"), "{error}");
        assert!(error.contains("concurrency 8"), "{error}");

        let mut other = base.clone();
        other.graphs.push(graph("decode2", 1));
        let error = agree_layout(&base, &other, 0, 1).unwrap_err().to_string();
        assert!(error.contains("decode2"), "{error}");
    }

    #[test]
    fn layout_duplicate_names_are_refused() {
        let base = directory(
            vec![graph("decode1", 1)],
            vec![buffer("page_tables", 64)],
            Vec::new(),
        );
        let mut dup_graph = base.clone();
        dup_graph.graphs.push(dup_graph.graphs[0].clone());
        assert!(LayoutDigest::from_directory(&dup_graph).is_err());

        let mut dup_buffer = base;
        let duplicate = dup_buffer.scheduler.as_ref().unwrap().buffers[0].clone();
        dup_buffer
            .scheduler
            .as_mut()
            .unwrap()
            .buffers
            .push(duplicate);
        assert!(LayoutDigest::from_directory(&dup_buffer).is_err());
    }

    // ---------------------------------------------------------- poison / plans

    #[test]
    fn poison_is_permanent_and_idempotent() {
        let mut world = World::new();
        assert!(world.admits());
        assert!(world.on_rank_error(1, "refused state command"));
        assert!(!world.admits());
        assert_eq!(world.poisoned_by(), Some((1, "refused state command")));
        assert!(!world.on_rank_error(2, "later error"));
        assert_eq!(world.poisoned_by(), Some((1, "refused state command")));
    }

    #[test]
    fn per_rank_va_sets_are_disjoint_and_only_the_owner_may_touch() {
        let a = rank_plan(
            0,
            vec![Reservation {
                base: 0x1000,
                size: 0x1000,
            }],
        );
        let b = rank_plan(
            1,
            vec![Reservation {
                base: 0x2000,
                size: 0x1000,
            }],
        );
        assert!(va_sets_are_disjoint(&[a.clone(), b.clone()]).is_ok());
        assert!(a.may_touch(0));
        assert!(!a.may_touch(1));

        let overlap = rank_plan(
            1,
            vec![Reservation {
                base: 0x1800,
                size: 0x1000,
            }],
        );
        let error = va_sets_are_disjoint(&[a, overlap]).unwrap_err().to_string();
        assert!(error.contains("overlaps"), "{error}");
        assert!(error.contains("disjoint"), "{error}");

        let duplicate = rank_plan(0, Vec::new());
        assert!(va_sets_are_disjoint(&[rank_plan(0, Vec::new()), duplicate]).is_err());
    }

    // ---------------------------------------------------------- host-scoped placements

    #[test]
    fn host_scoped_placements_allow_the_same_ordinal_on_different_hosts() {
        let placements = RankPlacements::multi_host(&[0, 0, 0]).expect("one GPU per host");
        assert_eq!(placements.degree(), 3);
        assert_eq!(placements.hosts(), 3);
        assert_eq!(placements.get(1).unwrap(), DevicePlacement::new(1, 0));
        assert_eq!(placements.owner(0, 0), Some(0));
        assert_eq!(placements.owner(1, 0), Some(1));
        assert_eq!(placements.owner(2, 0), Some(2));
        assert_eq!(placements.rank_on_host(2), Some(2));
        assert!(
            placements.as_device_set().is_err(),
            "three ordinal-0 devices cannot be one global DeviceSet"
        );
    }

    #[test]
    fn same_process_placements_refuse_a_duplicate_ordinal() {
        let error = RankPlacements::same_process(&[0, 0])
            .unwrap_err()
            .to_string();
        assert!(error.contains("more than one rank"), "{error}");
        let error = RankPlacements::same_process(&[0, -1])
            .unwrap_err()
            .to_string();
        assert!(error.contains("negative"), "{error}");
        assert_eq!(
            RankPlacements::same_process(&[0, 1])
                .unwrap()
                .as_device_set()
                .unwrap()
                .ordinals(),
            &[0, 1]
        );
    }

    #[test]
    fn multi_host_placements_refuse_two_ranks_on_one_host() {
        let error = RankPlacements::validate(
            Topology::MultiHost { hosts: 2 },
            vec![DevicePlacement::new(0, 0), DevicePlacement::new(0, 1)],
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("each host runs exactly one rank"), "{error}");

        let error = RankPlacements::validate(
            Topology::MultiHost { hosts: 2 },
            vec![DevicePlacement::new(0, 0), DevicePlacement::new(2, 0)],
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("outside 0..2"), "{error}");

        let error = RankPlacements::validate(
            Topology::MultiHost { hosts: 3 },
            vec![DevicePlacement::new(0, 0), DevicePlacement::new(1, 0)],
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("exactly one rank"), "{error}");
    }

    #[test]
    fn choose_placements_defaults_and_checks_visibility_per_host() {
        let hosts = vec![vec![2, 4], vec![7], vec![9, 11]];
        let placements =
            RankPlacements::choose(Topology::MultiHost { hosts: 3 }, &hosts, 3, None).unwrap();
        assert_eq!(placements.get(0).unwrap(), DevicePlacement::new(0, 2));
        assert_eq!(placements.get(1).unwrap(), DevicePlacement::new(1, 7));
        assert_eq!(placements.get(2).unwrap(), DevicePlacement::new(2, 9));

        let requested = [
            DevicePlacement::new(0, 4),
            DevicePlacement::new(1, 7),
            DevicePlacement::new(2, 11),
        ];
        let placements = RankPlacements::choose(
            Topology::MultiHost { hosts: 3 },
            &hosts,
            3,
            Some(&requested),
        )
        .unwrap();
        assert_eq!(placements.ordinal(0).unwrap(), 4);
        assert_eq!(placements.ordinal(2).unwrap(), 11);

        let invisible = [
            DevicePlacement::new(0, 7),
            DevicePlacement::new(1, 7),
            DevicePlacement::new(2, 9),
        ];
        let error = RankPlacements::choose(
            Topology::MultiHost { hosts: 3 },
            &hosts,
            3,
            Some(&invisible),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("not visible on host 0"), "{error}");

        let same = RankPlacements::choose(Topology::SameProcessTp, &[vec![3, 1]], 2, None).unwrap();
        assert_eq!(same.ordinals(), &[3, 1]);
        let too_many = [
            DevicePlacement::new(0, 3),
            DevicePlacement::new(0, 1),
            DevicePlacement::new(0, 2),
        ];
        let error = RankPlacements::choose(
            Topology::SameProcessTp,
            &[vec![3, 1, 2]],
            2,
            Some(&too_many),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("replication"), "{error}");
    }

    #[test]
    fn placements_refuse_a_topology_mismatch() {
        let error = RankPlacements::choose(
            Topology::MultiHost { hosts: 2 },
            &[vec![0], vec![0]],
            3,
            None,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("each host runs exactly one rank"), "{error}");

        let error = RankPlacements::choose(Topology::SameProcessTp, &[vec![0], vec![1]], 2, None)
            .unwrap_err()
            .to_string();
        assert!(error.contains("needs 1 host"), "{error}");

        let one = choose_devices(&[0], 1, None).unwrap();
        let error = RankPlacements::from_device_set(Topology::MultiHost { hosts: 2 }, &one)
            .unwrap_err()
            .to_string();
        assert!(error.contains("2 host(s) but 1 device"), "{error}");
    }

    // ------------------------------------------------- verify_rank (B0.2)

    /// A signed single-rank manifest whose section bodies are distinctive, so
    /// a tamper test can flip a byte that is provably inside a signed body.
    /// The signatures are computed over the real
    /// `flare-package-signature-v4` transcript (`crypto::signature_message`).
    fn signed_manifest(records: &[Option<u64>], skip_id_4: bool) -> Vec<u8> {
        signed_manifest_with(records, skip_id_4, true)
    }

    fn signed_manifest_with(
        records: &[Option<u64>],
        skip_id_4: bool,
        with_execution: bool,
    ) -> Vec<u8> {
        use ed25519_dalek::SigningKey;
        let key = SigningKey::from_bytes(&[21u8; 32]);
        let hash_a = [0x51u8; 32];
        let hash_b = [0x52u8; 32];
        let mut man = Vec::new();
        put_u64(&mut man, 1, 4);
        put_bytes(&mut man, 2, &hash_a);
        put_bytes(&mut man, 3, &hash_b);
        // Section 1 must be a valid `Facts` message now that the trust path
        // reads the signed declaration. The marker is its signed namespace.
        let mut facts = Vec::new();
        put_str(&mut facts, 2, "verify-rank-section-one");
        for (id, payload) in [
            (1u64, facts.as_slice()),
            (2, b"verify-rank-section-two".as_slice()),
            (3, b"verify-rank-section-three".as_slice()),
        ] {
            let mut body = Vec::new();
            put_u64(&mut body, 1, id);
            put_bytes(&mut body, 2, payload);
            put_bytes(&mut body, 3, &sign_v4(&key, &hash_a, &hash_b, id, payload));
            put_msg(&mut man, 4, &body);
        }
        if skip_id_4 {
            // Four sections, none of them a directory record: parse accepts,
            // so only `verify_rank`'s coverage rule can refuse it.
            let payload = b"verify-rank-section-two".as_slice();
            let mut body = Vec::new();
            put_u64(&mut body, 1, 2);
            put_bytes(&mut body, 2, payload);
            put_bytes(&mut body, 3, &sign_v4(&key, &hash_a, &hash_b, 2, payload));
            put_msg(&mut man, 4, &body);
            return man;
        }
        for rank in records {
            let mut bundle = Vec::new();
            put_bytes(&mut bundle, 1, b"\x0c\x00");
            if with_execution {
                let mut execution = Vec::new();
                put_u64(&mut execution, 1, 3);
                put_msg(&mut bundle, 7, &execution);
            }
            put_msg(&mut bundle, 8, &[]);
            let mut payload = Vec::new();
            if let Some(rank) = rank {
                put_u64(&mut payload, 1, *rank);
            }
            put_msg(&mut payload, 2, &bundle);
            let mut record = Vec::new();
            put_u64(&mut record, 1, 4);
            put_bytes(&mut record, 2, &payload);
            put_bytes(
                &mut record,
                3,
                &sign_v4(&key, &hash_a, &hash_b, 4, &payload),
            );
            put_msg(&mut man, 5, &record);
        }
        man
    }

    fn sign_v4(
        key: &ed25519_dalek::SigningKey,
        hash_a: &[u8; 32],
        hash_b: &[u8; 32],
        id: u64,
        payload: &[u8],
    ) -> [u8; 64] {
        use ed25519_dalek::Signer;
        let mut m = Vec::new();
        crate::crypto::frame(&mut m, b"flare-package-signature-v4");
        crate::crypto::frame(&mut m, &4u32.to_le_bytes());
        crate::crypto::frame(&mut m, hash_a);
        crate::crypto::frame(&mut m, hash_b);
        crate::crypto::frame(&mut m, &(id as u32).to_le_bytes());
        crate::crypto::frame(&mut m, payload);
        key.sign(&m).to_bytes()
    }

    fn signed_key() -> [u8; 32] {
        ed25519_dalek::SigningKey::from_bytes(&[21u8; 32])
            .verifying_key()
            .to_bytes()
    }

    fn parse_v4(raw: &[u8]) -> Metadata<'_> {
        Metadata::parse(raw, u64::MAX).unwrap()
    }

    #[test]
    fn verify_rank_accepts_a_signed_single_rank_package() {
        let raw = signed_manifest(&[None], false);
        let meta = parse_v4(&raw);
        verify_rank(&meta, &signed_key(), 0).unwrap();
        // The reference fixture: a real signed format-4 manifest verified
        // against the real publisher profile (same pair as crypto's
        // all_four_groups_verify, plus the rank-0 coverage rule).
        let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
        let raw = std::fs::read(format!("{base}/gb202-manifest.bin")).unwrap();
        let v: serde_json::Value =
            serde_json::from_slice(&std::fs::read(format!("{base}/publisher.json")).unwrap())
                .unwrap();
        let entry = v.as_array().map(|a| a[0].clone()).unwrap_or(v);
        let mut pk = [0u8; 32];
        for (i, x) in entry["public_key"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
            .take(32)
        {
            pk[i] = x.as_u64().unwrap() as u8;
        }
        let meta = parse_v4(&raw);
        verify_rank(&meta, &pk, 0).unwrap();
    }

    #[test]
    fn verify_rank_refuses_a_tampered_group_body() {
        let mut raw = signed_manifest(&[None], false);
        let marker = b"verify-rank-section-two";
        let at = raw
            .windows(marker.len())
            .position(|w| w == marker)
            .expect("marker inside the manifest");
        raw[at] ^= 0xff;
        let meta = parse_v4(&raw);
        let err = verify_rank(&meta, &signed_key(), 0)
            .unwrap_err()
            .to_string();
        assert!(err.contains("group 2 signature invalid"), "{err}");
    }

    #[test]
    fn verify_rank_refuses_a_v4_package_without_an_execution_block() {
        let raw = signed_manifest_with(&[None], false, false);
        let meta = parse_v4(&raw);
        let err = verify_rank(&meta, &signed_key(), 0)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("no execution block") && err.contains("ABI 3"),
            "{err}"
        );
    }

    #[test]
    fn verify_rank_refuses_a_foreign_publisher_key() {
        let raw = signed_manifest(&[None], false);
        let meta = parse_v4(&raw);
        let stranger = ed25519_dalek::SigningKey::from_bytes(&[77u8; 32])
            .verifying_key()
            .to_bytes();
        let err = verify_rank(&meta, &stranger, 0).unwrap_err().to_string();
        assert!(err.contains("signature invalid"), "{err}");
    }

    #[test]
    fn verify_rank_refuses_a_rank_the_package_does_not_sign() {
        // Four signed sections but no id-4 record at all: every signature is
        // valid, so only the coverage rule refuses.
        let raw = signed_manifest(&[], true);
        let meta = parse_v4(&raw);
        let err = verify_rank(&meta, &signed_key(), 0)
            .unwrap_err()
            .to_string();
        // A package without an id-4 record also has the wrong section-id
        // sequence; the format gate names that before the coverage rule.
        assert!(err.contains("section ids are"), "{err}");
        // A multi-rank package signs ranks 0 and 1; rank 3 is outside it.
        let raw = signed_manifest(&[None, Some(1)], false);
        let meta = parse_v4(&raw);
        let err = verify_rank(&meta, &signed_key(), 3)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("no signed directory record covers rank 3"),
            "{err}"
        );
        // The serving order still refuses the whole package as multi-rank
        // before verification is reached.
        let err = refuse_multi_rank(&meta).unwrap_err().to_string();
        assert!(err.contains("tensor-parallel"), "{err}");
    }

    #[test]
    fn verify_rank_covers_the_format6_envelope() {
        let f = crate::format6::tests::build(crate::format6::tests::Opts::default());
        let f6 = Format6::parse(&f.envelope, f.payload.len() as u64).unwrap();
        let meta = Metadata::V6(f6);
        let key = f.signing.verifying_key().to_bytes();
        verify_rank(&meta, &key, 0).unwrap();

        // Unknown publisher: the signer fingerprint rule fires first.
        let stranger = ed25519_dalek::SigningKey::from_bytes(&[77u8; 32])
            .verifying_key()
            .to_bytes();
        let err = verify_rank(&meta, &stranger, 0).unwrap_err().to_string();
        assert!(err.contains("does not sign this package"), "{err}");

        // A rank the package does not carry: coverage refuses.
        let err = verify_rank(&meta, &key, 5).unwrap_err().to_string();
        assert!(err.contains("no signed rank group covers rank 5"), "{err}");
    }
