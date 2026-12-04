//! Frame failures, poisoning and deadline behaviour.
use super::*;
    use crate::rank::tensor_transport::FramePhase;
    use crate::rank::test_clock::{self, Event};

    fn expire_on_header_read(_: usize, event: Event) -> Duration {
        match event {
            Event::Read(FramePhase::Header, 0) => DEADLINE,
            _ => Duration::ZERO,
        }
    }

    #[test]
    fn collective_transport_failures_are_frame_errors_and_poison() {
        let (links0, links1) = two_links();
        let mut executor =
            Executor::new(config(1, DEADLINE), links1, schedules())
                .expect("valid executor");
        let tensor = f32_tensor(&[4], &[1.0, 2.0, 3.0, 4.0]);
        let error = test_clock::with(expire_on_header_read, || {
            executor.run(&[ExchangeStep::AllReduceSum {
                view: "w1_f32",
                tensor: &tensor,
            }])
        })
        .unwrap_err();
        assert!(
            matches!(
                &error,
                ExecutorError::Frame { step: 0, source, .. }
                    if matches!(source.as_ref(), FrameError::Timeout { .. })
            ),
            "{error}"
        );
        assert!(matches!(
            executor.run(&[]).unwrap_err(),
            ExecutorError::Poisoned
        ));
        drop(links0);

        let (links0, links1) = two_links();
        drop(links0);
        let mut executor =
            Executor::new(config(1, DEADLINE), links1, schedules()).expect("valid executor");
        let error = executor
            .run(&[ExchangeStep::AllReduceSum {
                view: "w1_f32",
                tensor: &tensor,
            }])
            .unwrap_err();
        assert!(
            matches!(
                &error,
                ExecutorError::Frame { step: 0, source, .. }
                    if matches!(
                        source.as_ref(),
                        FrameError::Closed { .. }
                            | FrameError::Truncated { .. }
                            | FrameError::Io { .. }
                    )
            ),
            "{error}"
        );

        let (links0, links1) = two_links();
        let mut writer = links0
            .peer(1)
            .expect("peer")
            .stream()
            .try_clone()
            .expect("clone");
        writer
            .write_all(&[0u8; 32])
            .expect("write malformed header");
        let mut executor =
            Executor::new(config(1, DEADLINE), links1, schedules()).expect("valid executor");
        let error = executor
            .run(&[ExchangeStep::AllReduceSum {
                view: "w1_f32",
                tensor: &tensor,
            }])
            .unwrap_err();
        assert!(
            matches!(
                &error,
                ExecutorError::Frame { step: 0, source, .. }
                    if matches!(source.as_ref(), FrameError::BadMagic)
            ),
            "{error}"
        );
    }

    #[test]
    fn deadline_expired_before_the_first_step_is_typed() {
        let (links0, _links1) = two_links();
        let mut executor = Executor::new(config(0, DEADLINE), links0, schedules())
            .expect("valid executor");
        let tensor = f32_tensor(&[4], &[1.0, 2.0, 3.0, 4.0]);
        let error = test_clock::with(
            |_, event| match event {
                Event::StepStart => DEADLINE,
                _ => Duration::ZERO,
            },
            || executor.run(&[ExchangeStep::Send {
                peer: 1,
                view: "w_f32",
                tensor: &tensor,
            }]),
        )
        .unwrap_err();
        assert!(
            matches!(&error, ExecutorError::DeadlineExpired { step: 0, .. }),
            "{error}"
        );
    }

    #[test]
    fn collective_adapter_reports_expired_deadline_without_a_frame_error() {
        let (mut links0, _links1) = two_links();
        let end = Instant::now()
            .checked_sub(Duration::from_millis(1))
            .expect("a past instant");
        let mut link = ExecutorLink::new(&mut links0, 0, 2, limits(), end, DEADLINE);
        let error = link.budget(1).unwrap_err();
        assert_eq!(error, CollectiveError::Timeout(DEADLINE));
        assert!(link.deadline_expired());
        assert!(link.take_frame_error().is_none());
    }

    #[test]
    fn invalid_config_values_are_refused() {
        let (links0, _links1) = two_links();
        let error =
            Executor::new(config(0, DEADLINE).with_world_size(0), links0, schedules()).unwrap_err();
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

        let (links0, _links1) = two_links();
        let error = Executor::new(config_for(4, 4, DEADLINE), links0, schedules()).unwrap_err();
        assert!(
            matches!(error, ExecutorError::ConfigRank { rank: 4, world: 4 }),
            "{error}"
        );

        let (links0, _links1) = two_links();
        let error = Executor::new(
            ExecutorConfig {
                rank: 2,
                ..config(0, DEADLINE)
            },
            links0,
            schedules(),
        )
        .unwrap_err();
        assert!(matches!(error, ExecutorError::ConfigRank { .. }), "{error}");

        let (links0, _links1) = two_links();
        let error =
            Executor::new(config(0, DEADLINE).with_model_id(""), links0, schedules()).unwrap_err();
        assert!(matches!(error, ExecutorError::EmptyModelId), "{error}");

        let (links0, _links1) = two_links();
        let error = Executor::new(
            config(0, DEADLINE).with_deadline(Duration::ZERO),
            links0,
            schedules(),
        )
        .unwrap_err();
        assert!(matches!(error, ExecutorError::InvalidDeadline), "{error}");
    }

    // ------------------------------------------------------ transport failures

    #[test]
    fn malformed_frame_aborts_and_publishes_nothing() {
        let (links0, links1) = two_links();
        let mut writer = links0
            .peer(1)
            .expect("peer")
            .stream()
            .try_clone()
            .expect("clone");
        writer
            .write_all(&[0u8; 32])
            .expect("write malformed header");

        let mut executor =
            Executor::new(config(1, DEADLINE), links1, schedules()).expect("valid executor");
        let expected = TensorDescriptor::new(DType::F32, vec![4]).unwrap();
        let error = executor
            .run(&[ExchangeStep::Recv {
                peer: 0,
                view: "w1_f32",
                expected: &expected,
            }])
            .unwrap_err();
        assert!(
            matches!(
                &error,
                ExecutorError::Frame { step: 0, source, .. }
                    if matches!(source.as_ref(), FrameError::BadMagic)
            ),
            "{error}"
        );
        assert!(matches!(
            executor.run(&[]).unwrap_err(),
            ExecutorError::Poisoned
        ));
    }

    #[test]
    fn wrong_dtype_and_shape_abort_without_output() {
        let (links0, links1) = two_links();
        let sender = spawn_executor(0, links0, schedules(), DEADLINE, |executor| {
            let tensor = f32_tensor(&[4], &[1.0, 2.0, 3.0, 4.0]);
            executor.run(&[ExchangeStep::Send {
                peer: 1,
                view: "w_f32",
                tensor: &tensor,
            }])
        });
        let receiver = spawn_executor(1, links1, schedules(), DEADLINE, |executor| {
            let expected = TensorDescriptor::new(DType::F64, vec![2]).unwrap();
            executor.run(&[ExchangeStep::Recv {
                peer: 0,
                view: "w1_f64",
                expected: &expected,
            }])
        });
        let sender = sender.join().expect("sender thread");
        let error = receiver.join().expect("receiver thread").unwrap_err();
        assert!(
            matches!(
                &error,
                ExecutorError::Frame { source, .. }
                    if matches!(source.as_ref(), FrameError::DtypeMismatch { .. })
            ),
            "{error}"
        );
        // Pairwise: the sender may have completed its own step. It makes no
        // claim that the receiver committed.
        let _ = sender;

        let (links0, links1) = two_links();
        let sender = spawn_executor(0, links0, schedules(), DEADLINE, |executor| {
            let tensor = f32_tensor(&[4], &[1.0, 2.0, 3.0, 4.0]);
            executor.run(&[ExchangeStep::Send {
                peer: 1,
                view: "w_f32",
                tensor: &tensor,
            }])
        });
        let receiver = spawn_executor(1, links1, schedules(), DEADLINE, |executor| {
            let expected = TensorDescriptor::new(DType::F32, vec![2, 2]).unwrap();
            executor.run(&[ExchangeStep::Recv {
                peer: 0,
                view: "w1_shape",
                expected: &expected,
            }])
        });
        let _ = sender.join().expect("sender thread");
        let error = receiver.join().expect("receiver thread").unwrap_err();
        assert!(
            matches!(
                &error,
                ExecutorError::Frame { source, .. }
                    if matches!(source.as_ref(), FrameError::ShapeMismatch { .. })
            ),
            "{error}"
        );
    }

    #[test]
    fn collective_dtype_mismatch_aborts_both_ranks() {
        let (links0, links1) = two_links();
        let first = spawn_executor(0, links0, schedules(), DEADLINE, |executor| {
            let tensor = f32_tensor(&[4], &[1.0, 2.0, 3.0, 4.0]);
            executor.run(&[ExchangeStep::AllReduceSum {
                view: "w_f32",
                tensor: &tensor,
            }])
        });
        let second = spawn_executor(1, links1, schedules(), DEADLINE, |executor| {
            let tensor = f64_tensor(&[2], &[1.0, 2.0]);
            executor.run(&[ExchangeStep::AllReduceSum {
                view: "w1_f64",
                tensor: &tensor,
            }])
        });
        let error0 = first.join().expect("thread").unwrap_err();
        let error1 = second.join().expect("thread").unwrap_err();
        for error in [error0, error1] {
            assert!(
                matches!(
                    &error,
                    ExecutorError::Collective { source, .. }
                        if matches!(source.as_ref(), CollectiveError::DtypeMismatch { .. })
                ),
                "{error}"
            );
        }

        let (links0, links1) = two_links();
        let first = spawn_executor(0, links0, schedules(), DEADLINE, |executor| {
            let tensor = f32_tensor(&[4], &[1.0, 2.0, 3.0, 4.0]);
            executor.run(&[ExchangeStep::AllReduceSum {
                view: "w_f32",
                tensor: &tensor,
            }])
        });
        let second = spawn_executor(1, links1, schedules(), DEADLINE, |executor| {
            let tensor = f32_tensor(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
            executor.run(&[ExchangeStep::AllReduceSum {
                view: "w1_shape",
                tensor: &tensor,
            }])
        });
        let error0 = first.join().expect("thread").unwrap_err();
        let error1 = second.join().expect("thread").unwrap_err();
        for error in [error0, error1] {
            assert!(
                matches!(
                    &error,
                    ExecutorError::Collective { source, .. }
                        if matches!(source.as_ref(), CollectiveError::ShapeMismatch { .. })
                ),
                "{error}"
            );
        }
    }

    #[test]
    fn timeout_and_closed_link_abort_without_output() {
        let (links0, links1) = two_links();
        let mut executor =
            Executor::new(config(1, DEADLINE), links1, schedules())
                .expect("valid executor");
        let expected = TensorDescriptor::new(DType::F32, vec![4]).unwrap();
        let error = test_clock::with(expire_on_header_read, || {
            executor.run(&[ExchangeStep::Recv {
                peer: 0,
                view: "w1_f32",
                expected: &expected,
            }])
        })
        .unwrap_err();
        assert!(
            matches!(
                &error,
                ExecutorError::Frame { source, .. }
                    if matches!(source.as_ref(), FrameError::Timeout { .. })
            ),
            "{error}"
        );
        drop(links0);

        let (links0, links1) = two_links();
        drop(links0);
        let mut executor =
            Executor::new(config(1, DEADLINE), links1, schedules()).expect("valid executor");
        let expected = TensorDescriptor::new(DType::F32, vec![4]).unwrap();
        let error = executor
            .run(&[ExchangeStep::Recv {
                peer: 0,
                view: "w1_f32",
                expected: &expected,
            }])
            .unwrap_err();
        assert!(
            matches!(
                &error,
                ExecutorError::Frame { source, .. }
                    if matches!(
                        source.as_ref(),
                        FrameError::Closed { .. } | FrameError::Io { .. }
                    )
            ),
            "{error}"
        );
    }

    #[test]
    fn later_step_timeout_publishes_nothing_while_the_peer_may_complete() {
        let (links0, links1) = two_links();
        // Own rank 0's executor here so its link stays open until after rank
        // 1's second step. EOF is not a possible substitute for the timeout.
        let mut first =
            Executor::new(config(0, DEADLINE), links0, schedules()).expect("valid executor");
        let second = spawn_executor(
            1,
            links1,
            schedules(),
            DEADLINE,
            |executor| {
                let tensor = f32_tensor(&[4], &[10.0, 20.0, 30.0, 40.0]);
                let expected = TensorDescriptor::new(DType::F32, vec![4]).unwrap();
                let steps = [
                    ExchangeStep::AllReduceSum {
                        view: "w1_f32",
                        tensor: &tensor,
                    },
                    ExchangeStep::Recv {
                        peer: 0,
                        view: "w1_f32",
                        expected: &expected,
                    },
                ];
                test_clock::with(
                    |step, event| if step == 1 { expire_on_header_read(step, event) } else { Duration::ZERO },
                    || executor.run(&steps),
                )
            },
        );
        let tensor = f32_tensor(&[4], &[1.0, 2.0, 3.0, 4.0]);
        let output0 = first.run(&[ExchangeStep::AllReduceSum {
            view: "w_f32",
            tensor: &tensor,
        }]).expect("rank 0 run");
        let error = second.join().expect("thread").unwrap_err();
        assert_eq!(output0.steps.len(), 1);
        assert_f32(
            reduced(&output0.steps[0], "w_f32"),
            &[4],
            &[11.0, 22.0, 33.0, 44.0],
        );
        assert!(
            matches!(
                &error,
                ExecutorError::Frame { step: 1, source, .. }
                    if matches!(source.as_ref(), FrameError::Timeout { .. })
            ),
            "{error}"
        );
    }

    #[test]
    fn one_deadline_covers_the_whole_run() {
        let (links0, links1) = two_links();
        // Both frames are ready. A fresh budget per step would receive both.
        let tensor = f32_tensor(&[4], &[1.0, 2.0, 3.0, 4.0]);
        for _ in 0..2 {
            send_tensor(&links0, 1, &tensor, limits(), DEADLINE).expect("queue tensor");
        }
        let mut executor = Executor::new(config(1, DEADLINE), links1, schedules())
            .expect("valid executor");
        let expected = TensorDescriptor::new(DType::F32, vec![4]).unwrap();
        let steps = [
            ExchangeStep::Recv {
                peer: 0,
                view: "w1_f32",
                expected: &expected,
            },
            ExchangeStep::Recv {
                peer: 0,
                view: "w1_f32",
                expected: &expected,
            },
        ];
        const COST: Duration = Duration::from_secs(3);
        let error = test_clock::with(
            |step, event| match (step, event) {
                (0, Event::StepStart) | (1, Event::Read(FramePhase::Header, 0)) => COST,
                _ => Duration::ZERO,
            },
            || executor.run(&steps),
        )
        .unwrap_err();
        assert!(
            matches!(
                &error,
                ExecutorError::Frame { step: 1, source, .. }
                    if matches!(source.as_ref(), FrameError::Timeout { budget, .. } if *budget == DEADLINE - COST)
            ),
            "{error}"
        );
    }
