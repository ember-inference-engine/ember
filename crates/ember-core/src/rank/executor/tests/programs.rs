//! Executed programs, placement and preflight refusals.
use super::*;
use std::collections::BTreeSet;
    // ------------------------------------------------------ valid execution

    #[test]
    fn every_dtype_all_reduces_and_all_gathers_in_rank_order() {
        let (links0, links1) = two_links();
        let schedule = schedules();

        let first = spawn_executor(0, links0, schedule.clone(), DEADLINE, |executor| {
            let t32 = f32_tensor(&[4], &[1.0, 2.0, 3.0, 4.0]);
            let t64 = f64_tensor(&[2], &[1.5, -2.5]);
            let ti32 = i32_tensor(&[3], &[1, 2, 3]);
            let ti64 = i64_tensor(&[2], &[10, 20]);
            let steps = [
                ExchangeStep::AllReduceSum {
                    view: "w_f32",
                    tensor: &t32,
                },
                ExchangeStep::AllReduceSum {
                    view: "w_f64",
                    tensor: &t64,
                },
                ExchangeStep::AllReduceSum {
                    view: "w_i32",
                    tensor: &ti32,
                },
                ExchangeStep::AllReduceSum {
                    view: "w_i64",
                    tensor: &ti64,
                },
                ExchangeStep::AllGather {
                    view: "w_f32",
                    tensor: &t32,
                },
                ExchangeStep::AllGather {
                    view: "w_f64",
                    tensor: &t64,
                },
                ExchangeStep::AllGather {
                    view: "w_i32",
                    tensor: &ti32,
                },
                ExchangeStep::AllGather {
                    view: "w_i64",
                    tensor: &ti64,
                },
            ];
            executor.run(&steps)
        });
        let second = spawn_executor(1, links1, schedule, DEADLINE, |executor| {
            let t32 = f32_tensor(&[4], &[10.0, 20.0, 30.0, 40.0]);
            let t64 = f64_tensor(&[2], &[0.5, 2.5]);
            let ti32 = i32_tensor(&[3], &[10, 20, 30]);
            let ti64 = i64_tensor(&[2], &[1, 2]);
            let steps = [
                ExchangeStep::AllReduceSum {
                    view: "w1_f32",
                    tensor: &t32,
                },
                ExchangeStep::AllReduceSum {
                    view: "w1_f64",
                    tensor: &t64,
                },
                ExchangeStep::AllReduceSum {
                    view: "w1_i32",
                    tensor: &ti32,
                },
                ExchangeStep::AllReduceSum {
                    view: "w1_i64",
                    tensor: &ti64,
                },
                ExchangeStep::AllGather {
                    view: "w1_f32",
                    tensor: &t32,
                },
                ExchangeStep::AllGather {
                    view: "w1_f64",
                    tensor: &t64,
                },
                ExchangeStep::AllGather {
                    view: "w1_i32",
                    tensor: &ti32,
                },
                ExchangeStep::AllGather {
                    view: "w1_i64",
                    tensor: &ti64,
                },
            ];
            executor.run(&steps)
        });

        let output0 = first.join().expect("rank 0 thread").expect("rank 0 run");
        let output1 = second.join().expect("rank 1 thread").expect("rank 1 run");
        assert_eq!(output0.rank, 0);
        assert_eq!(output1.rank, 1);
        assert_eq!(output0.steps.len(), 8);
        assert_eq!(output1.steps.len(), 8);

        assert_f32(
            reduced(&output0.steps[0], "w_f32"),
            &[4],
            &[11.0, 22.0, 33.0, 44.0],
        );
        assert_f64(reduced(&output0.steps[1], "w_f64"), &[2], &[2.0, 0.0]);
        assert_i32(reduced(&output0.steps[2], "w_i32"), &[3], &[11, 22, 33]);
        assert_i64(reduced(&output0.steps[3], "w_i64"), &[2], &[11, 22]);

        assert_eq!(
            gathered(&output0.steps[4], "w_f32"),
            &[
                f32_tensor(&[4], &[1.0, 2.0, 3.0, 4.0]),
                f32_tensor(&[4], &[10.0, 20.0, 30.0, 40.0]),
            ]
        );
        assert_eq!(
            gathered(&output0.steps[5], "w_f64"),
            &[
                f64_tensor(&[2], &[1.5, -2.5]),
                f64_tensor(&[2], &[0.5, 2.5]),
            ]
        );
        assert_eq!(
            gathered(&output0.steps[6], "w_i32"),
            &[
                i32_tensor(&[3], &[1, 2, 3]),
                i32_tensor(&[3], &[10, 20, 30]),
            ]
        );
        assert_eq!(
            gathered(&output0.steps[7], "w_i64"),
            &[i64_tensor(&[2], &[10, 20]), i64_tensor(&[2], &[1, 2])]
        );

        assert_f32(
            reduced(&output1.steps[0], "w1_f32"),
            &[4],
            &[11.0, 22.0, 33.0, 44.0],
        );
        assert_f64(reduced(&output1.steps[1], "w1_f64"), &[2], &[2.0, 0.0]);
        assert_i32(reduced(&output1.steps[2], "w1_i32"), &[3], &[11, 22, 33]);
        assert_i64(reduced(&output1.steps[3], "w1_i64"), &[2], &[11, 22]);
        assert_eq!(
            gathered(&output1.steps[4], "w1_f32"),
            &[
                f32_tensor(&[4], &[1.0, 2.0, 3.0, 4.0]),
                f32_tensor(&[4], &[10.0, 20.0, 30.0, 40.0]),
            ]
        );
        assert_eq!(
            gathered(&output1.steps[5], "w1_f64"),
            &[
                f64_tensor(&[2], &[1.5, -2.5]),
                f64_tensor(&[2], &[0.5, 2.5]),
            ]
        );
        assert_eq!(
            gathered(&output1.steps[6], "w1_i32"),
            &[
                i32_tensor(&[3], &[1, 2, 3]),
                i32_tensor(&[3], &[10, 20, 30]),
            ]
        );
        assert_eq!(
            gathered(&output1.steps[7], "w1_i64"),
            &[i64_tensor(&[2], &[10, 20]), i64_tensor(&[2], &[1, 2])]
        );
    }

    #[test]
    fn mixed_send_and_receive_steps_preserve_program_order_and_every_dtype() {
        let (links0, links1) = two_links();
        let schedule = schedules();

        let first = spawn_executor(0, links0, schedule.clone(), DEADLINE, |executor| {
            let f64 = f64_tensor(&[2], &[1.5, -2.5]);
            let i64 = i64_tensor(&[2], &[7, 8]);
            let i32_expected = TensorDescriptor::new(DType::I32, vec![3]).unwrap();
            let f32_expected = TensorDescriptor::new(DType::F32, vec![4]).unwrap();
            let steps = [
                ExchangeStep::Send {
                    peer: 1,
                    view: "w_f64",
                    tensor: &f64,
                },
                ExchangeStep::Recv {
                    peer: 1,
                    view: "w_i32",
                    expected: &i32_expected,
                },
                ExchangeStep::Send {
                    peer: 1,
                    view: "w_i64",
                    tensor: &i64,
                },
                ExchangeStep::Recv {
                    peer: 1,
                    view: "w_shape",
                    expected: &f32_expected,
                },
            ];
            executor.run(&steps)
        });
        let second = spawn_executor(1, links1, schedule, DEADLINE, |executor| {
            let i32 = i32_tensor(&[3], &[3, 4, 5]);
            let f32 = f32_tensor(&[4], &[9.0, 8.0, 7.0, 6.0]);
            let f64_expected = TensorDescriptor::new(DType::F64, vec![2]).unwrap();
            let i64_expected = TensorDescriptor::new(DType::I64, vec![2]).unwrap();
            let steps = [
                ExchangeStep::Recv {
                    peer: 0,
                    view: "w1_f64",
                    expected: &f64_expected,
                },
                ExchangeStep::Send {
                    peer: 0,
                    view: "w1_i32",
                    tensor: &i32,
                },
                ExchangeStep::Recv {
                    peer: 0,
                    view: "w1_i64",
                    expected: &i64_expected,
                },
                ExchangeStep::Send {
                    peer: 0,
                    view: "w1_f32",
                    tensor: &f32,
                },
            ];
            executor.run(&steps)
        });

        let output0 = first.join().expect("rank 0 thread").expect("rank 0 run");
        let output1 = second.join().expect("rank 1 thread").expect("rank 1 run");

        sent(&output0.steps[0], "w_f64");
        assert_i32(received(&output0.steps[1], "w_i32"), &[3], &[3, 4, 5]);
        sent(&output0.steps[2], "w_i64");
        assert_f32(
            received(&output0.steps[3], "w_shape"),
            &[4],
            &[9.0, 8.0, 7.0, 6.0],
        );

        assert_f64(received(&output1.steps[0], "w1_f64"), &[2], &[1.5, -2.5]);
        sent(&output1.steps[1], "w1_i32");
        assert_i64(received(&output1.steps[2], "w1_i64"), &[2], &[7, 8]);
        sent(&output1.steps[3], "w1_f32");
    }

    #[test]
    fn placement_matches_the_independent_schedule_and_ownership_is_disjoint() {
        let schedule = schedules();
        let (links0, links1) = two_links();
        let output0 = spawn_executor(0, links0, schedule.clone(), DEADLINE, |executor| {
            executor.run(&[])
        })
        .join()
        .expect("thread")
        .expect("run");
        let output1 = spawn_executor(1, links1, schedule.clone(), DEADLINE, |executor| {
            executor.run(&[])
        })
        .join()
        .expect("thread")
        .expect("run");

        for (rank, output) in [(0, &output0), (1, &output1)] {
            assert_eq!(output.placement.rank, rank);
            assert_eq!(
                output
                    .placement
                    .views
                    .iter()
                    .map(|view| view.tensor.name.as_str())
                    .collect::<Vec<_>>(),
                view_names(&schedule[rank])
            );
            for (expected, placed) in schedule[rank]
                .steps
                .iter()
                .filter_map(|step| match step {
                    ScheduleStep::View { tensor } => Some(tensor),
                    _ => None,
                })
                .zip(&output.placement.views)
            {
                assert_eq!(&placed.tensor, expected);
                let allocation_index = placed
                    .allocation_index
                    .expect("this test's views are allocation-backed");
                let allocation = &output.placement.allocations[allocation_index];
                assert_eq!(allocation.allocation.name, placed.tensor.allocation);
                if let Some(va) = placed.tensor.va {
                    assert_eq!(
                        va,
                        VaRange::new(
                            allocation.allocation.va + placed.tensor.offset,
                            placed.tensor.bytes
                        )
                    );
                }
            }
        }

        assert_eq!(
            output0.placement.reservations,
            vec![VaRange::new(0x1_0000, 0x1000)]
        );
        assert_eq!(
            output1.placement.reservations,
            vec![VaRange::new(0x2_0000, 0x1000)]
        );
        assert!(!output0
            .placement
            .allocations
            .iter()
            .any(|allocation| allocation.peer));
        let mapped = output1
            .placement
            .allocations
            .iter()
            .find(|allocation| allocation.peer)
            .expect("rank 1 maps a peer allocation");
        assert_eq!(mapped.allocation.name, "peer0");
        assert_eq!(mapped.allocation.va, 0x1_0000);
        assert_eq!(mapped.allocation.bytes, 0x100);
        let owner = output0
            .placement
            .allocations
            .iter()
            .find(|allocation| allocation.allocation.name == "a0")
            .expect("rank 0 owns a0");
        assert_eq!(owner.allocation.va, mapped.allocation.va);
        assert_eq!(owner.allocation.bytes, mapped.allocation.bytes);

        let names0: BTreeSet<&str> = view_names(&schedule[0]).into_iter().collect();
        let names1: BTreeSet<&str> = view_names(&schedule[1]).into_iter().collect();
        assert!(names0.is_disjoint(&names1));
        assert_eq!(
            names0.len(),
            schedule[0]
                .steps
                .iter()
                .filter(|step| matches!(step, ScheduleStep::View { .. }))
                .count()
        );
    }

    #[test]
    fn four_rank_all_reduce_and_all_gather_are_rank_ordered() {
        let schedules = four_schedules();
        let mut links = four_links().into_iter();
        let mut handles = Vec::new();
        for rank in 0..4 {
            let rank_links = links.next().expect("rank links");
            let schedules = schedules.clone();
            handles.push(spawn_executor_world(
                rank,
                4,
                rank_links,
                schedules,
                DEADLINE,
                move |executor| {
                    let peers: Vec<RankId> = executor.peer_ranks().collect();
                    assert_eq!(
                        peers,
                        (0..4).filter(|peer| *peer != rank).collect::<Vec<_>>()
                    );
                    assert_eq!(executor.schedule().rank, rank);
                    assert_eq!(
                        executor.schedule_of(rank).map(|schedule| schedule.rank),
                        Some(rank)
                    );
                    assert_eq!(
                        executor
                            .schedule_of((rank + 1) % 4)
                            .map(|schedule| schedule.rank),
                        Some((rank + 1) % 4)
                    );
                    assert!(executor.schedule_of(4).is_none());

                    let view = format!("w{rank}");
                    let data: Vec<f32> =
                        (0..4).map(|index| (rank * 4 + index + 1) as f32).collect();
                    let tensor = f32_tensor(&[4], &data);
                    let steps = [
                        ExchangeStep::AllReduceSum {
                            view: &view,
                            tensor: &tensor,
                        },
                        ExchangeStep::AllGather {
                            view: &view,
                            tensor: &tensor,
                        },
                    ];
                    executor.run(&steps)
                },
            ));
        }

        let mut outputs = Vec::new();
        for handle in handles {
            outputs.push(handle.join().expect("rank thread").expect("rank run"));
        }

        let expected: Vec<DataTensor> = (0..4)
            .map(|rank| {
                let data: Vec<f32> = (0..4).map(|index| (rank * 4 + index + 1) as f32).collect();
                f32_tensor(&[4], &data)
            })
            .collect();

        for (rank, output) in outputs.iter().enumerate() {
            assert_eq!(output.rank, rank);
            assert_eq!(output.steps.len(), 2);
            let view = format!("w{rank}");
            assert_f32(
                reduced(&output.steps[0], &view),
                &[4],
                &[28.0, 32.0, 36.0, 40.0],
            );
            let gathered = gathered(&output.steps[1], &view);
            assert_eq!(gathered, expected.as_slice());
            assert_eq!(&gathered[rank], &expected[rank]);
        }
    }

    // ------------------------------------------------------ construction refusals

    #[test]
    fn wrong_rank_is_refused_before_any_exchange() {
        let (links0, _links1) = two_links();
        let error = Executor::new(config(1, DEADLINE), links0, schedules()).unwrap_err();
        assert!(
            matches!(
                error,
                ExecutorError::RankMismatch {
                    expected: 1,
                    actual: 0,
                    origin: "rendezvous links"
                }
            ),
            "{error}"
        );
    }

    #[test]
    fn wrong_world_protocol_and_model_are_refused_before_any_exchange() {
        let (links, _) = two_links();
        let error =
            Executor::new(config(0, DEADLINE).with_world_size(0), links, schedules()).unwrap_err();
        assert!(
            matches!(
                error,
                ExecutorError::UnsupportedWorld {
                    expected: 1,
                    actual: 0
                }
            ),
            "{error}"
        );

        let (links, _) = two_links();
        let error =
            Executor::new(config(0, DEADLINE).with_world_size(3), links, schedules()).unwrap_err();
        assert!(
            matches!(
                error,
                ExecutorError::WorldSizeMismatch {
                    expected: 3,
                    actual: 2
                }
            ),
            "{error}"
        );

        let (links, _) = two_links();
        let error = Executor::new(
            config(0, DEADLINE).with_protocol_version(PROTOCOL_VERSION + 1),
            links,
            schedules(),
        )
        .unwrap_err();
        assert!(
            matches!(error, ExecutorError::ProtocolMismatch { .. }),
            "{error}"
        );

        let (links, _) = two_links();
        let error = Executor::new(
            config(0, DEADLINE).with_model_id("other-model"),
            links,
            schedules(),
        )
        .unwrap_err();
        assert!(
            matches!(error, ExecutorError::ModelMismatch { .. }),
            "{error}"
        );
    }

    #[test]
    fn incomplete_peer_set_is_refused() {
        // A production RankLinks is only returned after every peer completed
        // the handshake, so an incomplete live value cannot be constructed.
        // The constructor's exact-set check is exercised directly, and the
        // full set from real loopback links is accepted.
        let error = validate_peer_set(0, 2, &[]).unwrap_err();
        assert!(
            matches!(error, ExecutorError::IncompletePeerSet { .. }),
            "{error}"
        );
        let error = validate_peer_set(0, 2, &[0]).unwrap_err();
        assert!(
            matches!(error, ExecutorError::IncompletePeerSet { .. }),
            "{error}"
        );
        let error = validate_peer_set(0, 2, &[1, 1]).unwrap_err();
        assert!(
            matches!(error, ExecutorError::IncompletePeerSet { .. }),
            "{error}"
        );
        validate_peer_set(0, 2, &[1]).unwrap();
        validate_peer_set(1, 2, &[0]).unwrap();

        // N-rank: every other rank exactly once, whatever the input order.
        validate_peer_set(0, 4, &[3, 1, 2]).unwrap();
        validate_peer_set(2, 4, &[0, 1, 3]).unwrap();
        for (rank, actual) in [
            (0, vec![1, 2]),
            (0, vec![1, 2, 2, 3]),
            (3, vec![0, 1, 2, 3]),
            (1, vec![0, 2, 3, 4]),
        ] {
            let error = validate_peer_set(rank, 4, &actual).unwrap_err();
            assert!(
                matches!(error, ExecutorError::IncompletePeerSet { .. }),
                "{error}"
            );
        }

        let (links0, links1) = two_links();
        validate_peer_set(0, 2, &links0.peer_ranks().collect::<Vec<_>>()).unwrap();
        validate_peer_set(1, 2, &links1.peer_ranks().collect::<Vec<_>>()).unwrap();

        // Exercise the constructor's own peer-set arm with a real link value
        // and the only peer snapshot that production transport cannot produce.
        let (links0, _links1) = two_links();
        let error = Executor::build(config(0, DEADLINE), links0, schedules(), &[]).unwrap_err();
        assert!(
            matches!(error, ExecutorError::IncompletePeerSet { .. }),
            "{error}"
        );
    }

    #[test]
    fn links_from_a_three_rank_world_are_refused_by_world_size() {
        let mut links = three_links();
        let rank0 = links.remove(0);
        let error = Executor::new(config(0, DEADLINE), rank0, schedules()).unwrap_err();
        assert!(
            matches!(
                error,
                ExecutorError::WorldSizeMismatch {
                    expected: 2,
                    actual: 3
                }
            ),
            "{error}"
        );
    }

    #[test]
    fn invalid_schedules_are_refused_without_exchange() {
        let out_of_order = RankSchedule {
            rank: 0,
            steps: vec![
                ScheduleStep::Allocate {
                    allocation: allocation("a", 0x1000, 0x100, 0),
                },
                ScheduleStep::Reserve {
                    range: VaRange::new(0x1000, 0x1000),
                },
                ScheduleStep::View {
                    tensor: view("v", "f32", 4, "a", 0, 0x1000),
                },
            ],
        };
        assert!(matches!(
            parse_schedule(&out_of_order),
            Err(ExecutorError::InvalidSchedule { .. })
        ));

        let unknown_view = RankSchedule {
            rank: 0,
            steps: vec![
                ScheduleStep::Reserve {
                    range: VaRange::new(0x1000, 0x1000),
                },
                ScheduleStep::View {
                    tensor: view("v", "f32", 4, "missing", 0, 0x1000),
                },
            ],
        };
        assert!(matches!(
            parse_schedule(&unknown_view),
            Err(ExecutorError::InvalidSchedule { .. })
        ));

        let bad_peer = RankSchedule {
            rank: 1,
            steps: vec![
                ScheduleStep::Reserve {
                    range: VaRange::new(0x2_0000, 0x1000),
                },
                ScheduleStep::MapPeer {
                    allocation: allocation("ghost", 0x9_0000, 0x100, 2),
                },
                ScheduleStep::View {
                    tensor: view("ghost_view", "f32", 4, "ghost", 0, 0x9_0000),
                },
            ],
        };
        let (links, _) = two_links();
        let error = Executor::new(
            config(0, DEADLINE),
            links,
            vec![
                simple_schedule(0, 0x1_0000, "a0", 0x1_0000, "local"),
                bad_peer,
            ],
        )
        .unwrap_err();
        assert!(
            matches!(error, ExecutorError::UnbackedPeerMapping { .. }),
            "{error}"
        );

        let outside_allocation = RankSchedule {
            rank: 0,
            steps: vec![
                ScheduleStep::Reserve {
                    range: VaRange::new(0x1000, 0x1000),
                },
                ScheduleStep::Allocate {
                    allocation: allocation("a", 0x1000, 16, 0),
                },
                ScheduleStep::View {
                    tensor: view("v", "f32", 32, "a", 0, 0x1000),
                },
            ],
        };
        assert!(matches!(
            parse_schedule(&outside_allocation),
            Err(ExecutorError::InvalidSchedule { .. })
        ));

        let wrong_va = RankSchedule {
            rank: 0,
            steps: vec![
                ScheduleStep::Reserve {
                    range: VaRange::new(0x1000, 0x1000),
                },
                ScheduleStep::Allocate {
                    allocation: allocation("a", 0x1000, 0x100, 0),
                },
                ScheduleStep::View {
                    tensor: view("v", "f32", 4, "a", 0, 0x2000),
                },
            ],
        };
        assert!(matches!(
            parse_schedule(&wrong_va),
            Err(ExecutorError::InvalidSchedule { .. })
        ));

        let (links, _) = two_links();
        let error = Executor::new(
            config(0, DEADLINE),
            links,
            vec![
                simple_schedule(0, 0x1_0000, "a0", 0x1_0000, "shared"),
                simple_schedule(1, 0x2_0000, "a1", 0x2_0000, "shared"),
            ],
        )
        .unwrap_err();
        assert!(
            matches!(
                error,
                ExecutorError::DuplicateTensorOwnership {
                    first_rank: 0,
                    second_rank: 1,
                    ..
                }
            ),
            "{error}"
        );

        let (links, _) = two_links();
        let error = Executor::new(
            config(0, DEADLINE),
            links,
            vec![
                simple_schedule(1, 0x2_0000, "a1", 0x2_0000, "one"),
                simple_schedule(0, 0x1_0000, "a0", 0x1_0000, "zero"),
            ],
        )
        .unwrap_err();
        assert!(
            matches!(
                error,
                ExecutorError::ScheduleSlotMismatch {
                    slot: 0,
                    expected: 0,
                    actual: 1
                }
            ),
            "{error}"
        );

        // Negative controls: a missing rank schedule, an empty table and a
        // duplicated rank schedule.
        let (links, _) = two_links();
        let error = Executor::new(
            config(0, DEADLINE),
            links,
            vec![simple_schedule(0, 0x1_0000, "a0", 0x1_0000, "solo")],
        )
        .unwrap_err();
        assert!(
            matches!(
                error,
                ExecutorError::ScheduleCount {
                    expected: 2,
                    actual: 1
                }
            ),
            "{error}"
        );

        let (links, _) = two_links();
        let error =
            Executor::new(config(0, DEADLINE), links, Vec::<RankSchedule>::new()).unwrap_err();
        assert!(
            matches!(
                error,
                ExecutorError::ScheduleCount {
                    expected: 2,
                    actual: 0
                }
            ),
            "{error}"
        );

        let duplicated = simple_schedule(0, 0x1_0000, "a0", 0x1_0000, "again");
        let (links, _) = two_links();
        let error = Executor::new(
            config(0, DEADLINE),
            links,
            vec![duplicated.clone(), duplicated],
        )
        .unwrap_err();
        assert!(
            matches!(
                error,
                ExecutorError::ScheduleSlotMismatch {
                    slot: 1,
                    expected: 1,
                    actual: 0
                }
            ),
            "{error}"
        );
    }

    #[test]
    fn shared_va_mode_still_refuses_unbacked_peer_mapping() {
        // Review 2266: `shared_va_across_ranks` skipped the whole world check,
        // so an unbacked PEER mapping was accepted in the ABI5/rank-check
        // mode. Only same-process VA disjointness may be skipped.
        let unbacked_peer = RankSchedule {
            rank: 1,
            steps: vec![
                ScheduleStep::Reserve {
                    range: VaRange::new(0x2_0000, 0x1000),
                },
                ScheduleStep::MapPeer {
                    allocation: allocation("ghost", 0x9_0000, 0x100, 2),
                },
                ScheduleStep::View {
                    tensor: view("ghost_view", "f32", 4, "ghost", 0, 0x9_0000),
                },
            ],
        };
        let (_, links) = two_links();
        let error = Executor::new(
            config(1, DEADLINE).with_shared_va_across_ranks(true),
            links,
            vec![
                simple_schedule(0, 0x1_0000, "a0", 0x1_0000, "local"),
                unbacked_peer,
            ],
        )
        .unwrap_err();
        assert!(
            matches!(error, ExecutorError::UnbackedPeerMapping { .. }),
            "shared-VA mode accepted an unbacked PEER mapping: {error}"
        );
    }

    #[test]
    fn shared_va_mode_accepts_a_backed_peer_mapping() {
        // The positive control: the same mode that refuses an unbacked
        // mapping still accepts a PEER mapping owned by another rank.
        let (_, links) = two_links();
        let executor = Executor::new(
            config(1, DEADLINE).with_shared_va_across_ranks(true),
            links,
            schedules(),
        )
        .expect("a backed PEER mapping remains valid in shared-VA mode");
        let peer = executor
            .placement
            .allocations
            .iter()
            .find(|allocation| allocation.peer)
            .expect("rank 1 maps rank 0's a0 as PEER");
        assert_eq!(peer.allocation.name, "peer0");
        assert_eq!(peer.allocation.va, 0x1_0000);
    }

    #[test]
    fn shared_va_mode_skips_only_same_process_va_disjointness() {
        // Two ranks with identical reservations and owned VAs are invalid in
        // one process and legitimate when each rank has its own address space.
        let same_va = vec![
            simple_schedule(0, 0x1_0000, "a0", 0x1_0000, "left"),
            simple_schedule(1, 0x1_0000, "a1", 0x1_0000, "right"),
        ];
        let (links, _) = two_links();
        let error = Executor::new(config(0, DEADLINE), links, same_va.clone()).unwrap_err();
        assert!(
            matches!(
                error,
                ExecutorError::InvalidSchedule { ref detail, .. }
                    if detail.contains("reservation overlaps")
            ),
            "{error}"
        );

        let (links, _) = two_links();
        Executor::new(
            config(0, DEADLINE).with_shared_va_across_ranks(true),
            links,
            same_va,
        )
        .expect("separate-process ranks may map the same VA");
    }

    #[test]
    fn shared_va_mode_uses_rank_local_tensor_names() {
        // ABI5 rank bodies legitimately reuse buffer names (for example
        // `completion_records`), so ownership is one-owner-per-name *within*
        // a rank. The same-process namespace still refuses a duplicate.
        let duplicate_names = vec![
            simple_schedule(0, 0x1_0000, "a0", 0x1_0000, "completion_records"),
            simple_schedule(1, 0x2_0000, "a1", 0x2_0000, "completion_records"),
        ];
        let (links, _) = two_links();
        let error = Executor::new(config(0, DEADLINE), links, duplicate_names.clone()).unwrap_err();
        assert!(
            matches!(
                error,
                ExecutorError::DuplicateTensorOwnership {
                    first_rank: 0,
                    second_rank: 1,
                    ..
                }
            ),
            "{error}"
        );

        let (links, _) = two_links();
        Executor::new(
            config(0, DEADLINE).with_shared_va_across_ranks(true),
            links,
            duplicate_names,
        )
        .expect("separate-process ranks may reuse a rank-local tensor name");
    }

    #[test]
    fn a_wrong_schedule_count_is_refused_in_a_four_rank_world() {
        let links = four_links();
        let mut links = links.into_iter();
        let rank0 = links.next().expect("rank 0 links");
        let full = four_schedules();
        let short = full[..3].to_vec();
        let error = Executor::new(config_for(0, 4, DEADLINE), rank0, short).unwrap_err();
        assert!(
            matches!(
                error,
                ExecutorError::ScheduleCount {
                    expected: 4,
                    actual: 3
                }
            ),
            "{error}"
        );
    }

    #[test]
    fn wrong_exchange_peers_are_refused_before_any_exchange() {
        let (links0, links1) = two_links();
        let mut executor =
            Executor::new(config(0, DEADLINE), links0, schedules()).expect("valid executor");
        let tensor = f32_tensor(&[4], &[1.0, 2.0, 3.0, 4.0]);

        // Self.
        let error = executor
            .run(&[ExchangeStep::Send {
                peer: 0,
                view: "w_f32",
                tensor: &tensor,
            }])
            .unwrap_err();
        assert!(
            matches!(
                error,
                ExecutorError::InvalidPeer {
                    step: 0,
                    rank: 0,
                    peer: 0,
                    world: 2
                }
            ),
            "{error}"
        );
        assert_no_bytes(&executor.links, &links1);

        // Out of the declared world.
        let expected = TensorDescriptor::new(DType::F32, vec![4]).unwrap();
        let error = executor
            .run(&[ExchangeStep::Recv {
                peer: 7,
                view: "w_f32",
                expected: &expected,
            }])
            .unwrap_err();
        assert!(
            matches!(
                error,
                ExecutorError::InvalidPeer {
                    step: 0,
                    rank: 0,
                    peer: 7,
                    world: 2
                }
            ),
            "{error}"
        );
        assert_no_bytes(&executor.links, &links1);

        // Someone inside the world but absent from this link table. Production
        // transport returns a link to every other rank, so the decision
        // function is exercised directly with a smaller peer snapshot.
        let error = check_exchange_peer(3, 0, 2, 4, &[1, 3]).unwrap_err();
        assert!(
            matches!(
                error,
                ExecutorError::InvalidPeer {
                    step: 3,
                    rank: 0,
                    peer: 2,
                    world: 4
                }
            ),
            "{error}"
        );
        check_exchange_peer(0, 0, 1, 2, &[1]).unwrap();
        check_exchange_peer(0, 2, 3, 4, &[0, 1, 3]).unwrap();

        // The refusal did not poison the executor: a valid peer still works.
        let output = executor
            .run(&[ExchangeStep::Send {
                peer: 1,
                view: "w_f32",
                tensor: &tensor,
            }])
            .expect("a valid peer still exchanges");
        sent(&output.steps[0], "w_f32");
    }

    // ------------------------------------------------------ program preflight

    #[test]
    fn peer_owned_and_mismatched_views_are_refused_before_exchange() {
        let (links0, links1) = two_links();
        let mut executor =
            Executor::new(config(0, DEADLINE), links0, schedules()).expect("valid executor");
        let tensor = f32_tensor(&[4], &[1.0, 2.0, 3.0, 4.0]);
        let error = executor
            .run(&[ExchangeStep::Send {
                peer: 1,
                view: "w1_only",
                tensor: &tensor,
            }])
            .unwrap_err();
        assert!(
            matches!(
                error,
                ExecutorError::UnknownView {
                    step: 0,
                    rank: 0,
                    ..
                }
            ),
            "{error}"
        );

        // The local refusal wrote nothing; the peer's socket has no bytes.
        assert_no_bytes(&executor.links, &links1);

        let (links0, _links1) = two_links();
        let mut executor =
            Executor::new(config(0, DEADLINE), links0, schedules()).expect("valid executor");
        let wrong_dtype = f64_tensor(&[2], &[1.0, 2.0]);
        let error = executor
            .run(&[ExchangeStep::Send {
                peer: 1,
                view: "w_f32",
                tensor: &wrong_dtype,
            }])
            .unwrap_err();
        assert!(
            matches!(error, ExecutorError::ViewTensorMismatch { .. }),
            "{error}"
        );

        let (links0, _links1) = two_links();
        let mut executor =
            Executor::new(config(0, DEADLINE), links0, schedules()).expect("valid executor");
        let wrong_bytes = f32_tensor(&[3], &[1.0, 2.0, 3.0]);
        let error = executor
            .run(&[ExchangeStep::Send {
                peer: 1,
                view: "w_f32",
                tensor: &wrong_bytes,
            }])
            .unwrap_err();
        assert!(
            matches!(error, ExecutorError::ViewTensorMismatch { .. }),
            "{error}"
        );
    }

    #[test]
    fn whole_program_preflight_refuses_a_late_invalid_step_without_writing() {
        let (links0, links1) = two_links();
        let mut executor =
            Executor::new(config(0, DEADLINE), links0, schedules()).expect("valid executor");
        let tensor = f32_tensor(&[4], &[1.0, 2.0, 3.0, 4.0]);
        let error = executor
            .run(&[
                ExchangeStep::Send {
                    peer: 1,
                    view: "w_f32",
                    tensor: &tensor,
                },
                ExchangeStep::Send {
                    peer: 1,
                    view: "w1_only",
                    tensor: &tensor,
                },
            ])
            .unwrap_err();
        assert!(
            matches!(
                &error,
                ExecutorError::UnknownView {
                    step: 1,
                    rank: 0,
                    ..
                }
            ),
            "{error}"
        );
        assert_no_bytes(&executor.links, &links1);

        // A preflight refusal happens before any exchange and does not poison;
        // a corrected program can still exchange on the same links, proving the
        // refused program left the stream synchronised at a frame boundary.
        let output = executor
            .run(&[ExchangeStep::Send {
                peer: 1,
                view: "w_f32",
                tensor: &tensor,
            }])
            .expect("corrected program runs on the same links");
        sent(&output.steps[0], "w_f32");
    }

    #[test]
    fn unclassified_dtype_descriptor_mismatch_and_frame_limit_are_refused() {
        let (links0, links1) = two_links();
        let mut executor = Executor::new(
            config(0, DEADLINE),
            links0,
            vec![
                simple_schedule_view(0, 0x1_0000, "a0", 0x1_0000, "bf16_view", "bf16", 16),
                simple_schedule(1, 0x2_0000, "a1", 0x2_0000, "peer_view"),
            ],
        )
        .expect("valid bf16 schedule");
        let tensor = f32_tensor(&[4], &[1.0, 2.0, 3.0, 4.0]);
        let error = executor
            .run(&[ExchangeStep::Send {
                peer: 1,
                view: "bf16_view",
                tensor: &tensor,
            }])
            .unwrap_err();
        assert!(
            matches!(&error, ExecutorError::UnsupportedViewDtype { step: 0, .. }),
            "{error}"
        );
        assert_no_bytes(&executor.links, &links1);

        let (links0, links1) = two_links();
        let mut executor =
            Executor::new(config(0, DEADLINE), links0, schedules()).expect("valid executor");
        let expected = TensorDescriptor::new(DType::F64, vec![2]).expect("descriptor");
        let error = executor
            .run(&[ExchangeStep::Recv {
                peer: 1,
                view: "w_f32",
                expected: &expected,
            }])
            .unwrap_err();
        assert!(
            matches!(
                &error,
                ExecutorError::ViewDescriptorMismatch { step: 0, .. }
            ),
            "{error}"
        );
        assert_no_bytes(&executor.links, &links1);

        let (links0, links1) = two_links();
        let mut executor = Executor::new(
            config(0, DEADLINE).with_limits(FrameLimits::new(8).expect("limit")),
            links0,
            schedules(),
        )
        .expect("valid executor");
        let tensor = f32_tensor(&[4], &[1.0, 2.0, 3.0, 4.0]);
        let error = executor
            .run(&[ExchangeStep::Send {
                peer: 1,
                view: "w_f32",
                tensor: &tensor,
            }])
            .unwrap_err();
        assert!(
            matches!(
                &error,
                ExecutorError::Frame { step: 0, source, .. }
                    if matches!(source.as_ref(), FrameError::OversizedFrame { .. })
            ),
            "{error}"
        );
        assert_no_bytes(&executor.links, &links1);
    }

