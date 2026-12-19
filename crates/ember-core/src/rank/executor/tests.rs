//! The `executor` tests, moved out of `executor.rs` unchanged.
    use super::*;
    use crate::rank::collective::TensorData;
    use crate::rank::plan::{RankSection, RankTable as PlanTable};
    use crate::rank::transport::{
        RankEndpoint, RankTable, Rendezvous, RendezvousConfig, PROTOCOL_VERSION,
    };
    use std::io::{Read, Write};
    use std::thread;

    const MODEL: &str = "executor-test-model";
    const DEADLINE: Duration = Duration::from_secs(5);

    fn limits() -> FrameLimits {
        FrameLimits::new(1 << 20).expect("valid test frame limit")
    }

    fn config(rank: RankId, deadline: Duration) -> ExecutorConfig {
        ExecutorConfig::two_rank(rank, MODEL, limits()).with_deadline(deadline)
    }

    fn config_for(rank: RankId, world: usize, deadline: Duration) -> ExecutorConfig {
        ExecutorConfig::for_world(rank, world, MODEL, limits()).with_deadline(deadline)
    }

    fn two_links() -> (RankLinks, RankLinks) {
        let rank0 = Rendezvous::bind(
            RendezvousConfig::loopback(0, 2, PROTOCOL_VERSION, MODEL)
                .with_timeout(Duration::from_secs(2)),
        )
        .expect("bind rank 0");
        let rank1 = Rendezvous::bind(
            RendezvousConfig::loopback(1, 2, PROTOCOL_VERSION, MODEL)
                .with_timeout(Duration::from_secs(2)),
        )
        .expect("bind rank 1");
        let table = RankTable::new([
            RankEndpoint::new(0, rank0.local_addr()),
            RankEndpoint::new(1, rank1.local_addr()),
        ])
        .expect("two-rank table");

        let table0 = table.clone();
        let table1 = table;
        let handle0 = thread::spawn(move || rank0.handshake(&table0));
        let handle1 = thread::spawn(move || rank1.handshake(&table1));
        (
            handle0
                .join()
                .expect("rank 0 thread")
                .expect("rank 0 links"),
            handle1
                .join()
                .expect("rank 1 thread")
                .expect("rank 1 links"),
        )
    }

    fn three_links() -> Vec<RankLinks> {
        let mut rendezvous = Vec::new();
        for rank in 0..3 {
            rendezvous.push(
                Rendezvous::bind(
                    RendezvousConfig::loopback(rank, 3, PROTOCOL_VERSION, MODEL)
                        .with_timeout(Duration::from_secs(2)),
                )
                .expect("bind rank"),
            );
        }
        let table = RankTable::new(
            rendezvous
                .iter()
                .enumerate()
                .map(|(rank, bound)| RankEndpoint::new(rank, bound.local_addr())),
        )
        .expect("three-rank table");
        let handles: Vec<_> = rendezvous
            .into_iter()
            .map(|bound| {
                let table = table.clone();
                thread::spawn(move || bound.handshake(&table))
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("rank thread").expect("rank links"))
            .collect()
    }

    fn four_links() -> Vec<RankLinks> {
        let mut rendezvous = Vec::new();
        for rank in 0..4 {
            rendezvous.push(
                Rendezvous::bind(
                    RendezvousConfig::loopback(rank, 4, PROTOCOL_VERSION, MODEL)
                        .with_timeout(Duration::from_secs(2)),
                )
                .expect("bind rank"),
            );
        }
        let table = RankTable::new(
            rendezvous
                .iter()
                .enumerate()
                .map(|(rank, bound)| RankEndpoint::new(rank, bound.local_addr())),
        )
        .expect("four-rank table");
        let handles: Vec<_> = rendezvous
            .into_iter()
            .map(|bound| {
                let table = table.clone();
                thread::spawn(move || bound.handshake(&table))
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("rank thread").expect("rank links"))
            .collect()
    }

    fn spawn_executor<F>(
        rank: RankId,
        links: RankLinks,
        schedules: Vec<RankSchedule>,
        deadline: Duration,
        body: F,
    ) -> thread::JoinHandle<Result<RunOutput, ExecutorError>>
    where
        F: FnOnce(&mut Executor) -> Result<RunOutput, ExecutorError> + Send + 'static,
    {
        spawn_executor_world(rank, 2, links, schedules, deadline, body)
    }

    fn spawn_executor_world<F>(
        rank: RankId,
        world: usize,
        links: RankLinks,
        schedules: Vec<RankSchedule>,
        deadline: Duration,
        body: F,
    ) -> thread::JoinHandle<Result<RunOutput, ExecutorError>>
    where
        F: FnOnce(&mut Executor) -> Result<RunOutput, ExecutorError> + Send + 'static,
    {
        thread::spawn(move || {
            let mut executor = Executor::new(config_for(rank, world, deadline), links, schedules)?;
            body(&mut executor)
        })
    }

    fn allocation(name: &str, va: u64, bytes: u64, memory: u64) -> DeviceRange {
        DeviceRange {
            name: name.into(),
            va,
            bytes,
            memory,
        }
    }

    fn view(
        name: &str,
        dtype: &str,
        bytes: u64,
        allocation: &str,
        offset: u64,
        va: u64,
    ) -> ScheduledTensor {
        ScheduledTensor {
            name: name.into(),
            dtype: dtype.into(),
            bytes,
            allocation: allocation.into(),
            offset,
            va: Some(VaRange::new(va, bytes)),
        }
    }

    fn section(
        rank: RankId,
        tensors: Vec<ScheduledTensor>,
        devices: Vec<DeviceRange>,
        va_ranges: Vec<VaRange>,
    ) -> RankSection {
        RankSection {
            rank,
            tensors,
            devices,
            va_ranges,
        }
    }

    /// A valid two-rank world: four dtypes on each rank, a distinct view set per
    /// rank, disjoint reservations and owned allocations, and rank 1 mapping
    /// rank 0's first allocation as PEER.
    fn world_table() -> PlanTable {
        let first = section(
            0,
            vec![
                view("w_f32", "f32", 16, "a0", 0, 0x1_0000),
                view("w_f64", "f64", 16, "b0", 0, 0x1_0100),
                view("w_i32", "i32", 12, "c0", 0, 0x1_0200),
                view("w_i64", "i64", 16, "d0", 0, 0x1_0300),
                view("w_shape", "f32", 16, "a0", 16, 0x1_0010),
            ],
            vec![
                allocation("a0", 0x1_0000, 0x100, 0),
                allocation("b0", 0x1_0100, 0x100, 0),
                allocation("c0", 0x1_0200, 0x100, 0),
                allocation("d0", 0x1_0300, 0x100, 0),
            ],
            vec![VaRange::new(0x1_0000, 0x1000)],
        );
        let second = section(
            1,
            vec![
                view("w1_f32", "f32", 16, "a1", 0, 0x2_0000),
                view("w1_f64", "f64", 16, "b1", 0, 0x2_0100),
                view("w1_i32", "i32", 12, "c1", 0, 0x2_0200),
                view("w1_i64", "i64", 16, "d1", 0, 0x2_0300),
                view("w1_shape", "f32", 16, "a1", 16, 0x2_0010),
                view("w1_only", "f32", 16, "e1", 0, 0x2_0400),
                view("w1_peer", "f32", 16, "peer0", 0, 0x1_0000),
            ],
            vec![
                allocation("a1", 0x2_0000, 0x100, 0),
                allocation("b1", 0x2_0100, 0x100, 0),
                allocation("c1", 0x2_0200, 0x100, 0),
                allocation("d1", 0x2_0300, 0x100, 0),
                allocation("e1", 0x2_0400, 0x100, 0),
                allocation("peer0", 0x1_0000, 0x100, 2),
            ],
            vec![VaRange::new(0x2_0000, 0x1000)],
        );
        PlanTable {
            declared_tp: 2,
            sections: vec![first, second],
        }
    }

    fn schedules() -> Vec<RankSchedule> {
        RankSchedule::for_world(&world_table())
            .expect("valid two-rank schedule")
            .to_vec()
    }

    /// A valid four-rank world: each rank owns one disjoint reservation and
    /// allocation, and rank 3 maps rank 0's allocation as PEER, proving that a
    /// peer mapping may be backed by any other rank.
    fn four_schedules() -> Vec<RankSchedule> {
        let mut schedules = Vec::new();
        for rank in 0..4usize {
            let base = 0x1_0000 + rank as u64 * 0x1_0000;
            let mut steps = vec![
                ScheduleStep::Reserve {
                    range: VaRange::new(base, 0x1000),
                },
                ScheduleStep::Allocate {
                    allocation: allocation(&format!("a{rank}"), base, 0x100, 0),
                },
            ];
            if rank == 3 {
                steps.push(ScheduleStep::MapPeer {
                    allocation: allocation("peer0", 0x1_0000, 0x100, 2),
                });
            }
            steps.push(ScheduleStep::View {
                tensor: view(&format!("w{rank}"), "f32", 16, &format!("a{rank}"), 0, base),
            });
            if rank == 3 {
                steps.push(ScheduleStep::View {
                    tensor: view("w3_peer", "f32", 16, "peer0", 0, 0x1_0000),
                });
            }
            schedules.push(RankSchedule { rank, steps });
        }
        schedules
    }

    fn view_names(schedule: &RankSchedule) -> Vec<&str> {
        schedule
            .steps
            .iter()
            .filter_map(|step| match step {
                ScheduleStep::View { tensor } => Some(tensor.name.as_str()),
                _ => None,
            })
            .collect()
    }

    fn reduced<'a>(output: &'a ExchangeOutput, view: &str) -> &'a DataTensor {
        match output {
            ExchangeOutput::Reduced { view: name, tensor } if name == view => tensor,
            other => panic!("expected reduced {view}, got {other:?}"),
        }
    }

    fn gathered<'a>(output: &'a ExchangeOutput, view: &str) -> &'a [DataTensor] {
        match output {
            ExchangeOutput::Gathered {
                view: name,
                tensors,
            } if name == view => tensors,
            other => panic!("expected gathered {view}, got {other:?}"),
        }
    }

    fn received<'a>(output: &'a ExchangeOutput, view: &str) -> &'a DataTensor {
        match output {
            ExchangeOutput::Received { view: name, tensor } if name == view => tensor,
            other => panic!("expected received {view}, got {other:?}"),
        }
    }

    fn sent(output: &ExchangeOutput, view: &str) {
        match output {
            ExchangeOutput::Sent { view: name } if name == view => {}
            other => panic!("expected sent {view}, got {other:?}"),
        }
    }

    fn f32_tensor(shape: &[usize], data: &[f32]) -> DataTensor {
        DataTensor::f32(shape.to_vec(), data.to_vec()).expect("valid f32 tensor")
    }

    fn f64_tensor(shape: &[usize], data: &[f64]) -> DataTensor {
        DataTensor::f64(shape.to_vec(), data.to_vec()).expect("valid f64 tensor")
    }

    fn i32_tensor(shape: &[usize], data: &[i32]) -> DataTensor {
        DataTensor::i32(shape.to_vec(), data.to_vec()).expect("valid i32 tensor")
    }

    fn i64_tensor(shape: &[usize], data: &[i64]) -> DataTensor {
        DataTensor::i64(shape.to_vec(), data.to_vec()).expect("valid i64 tensor")
    }

    fn assert_f32(tensor: &DataTensor, shape: &[usize], data: &[f32]) {
        assert_eq!(tensor.dtype(), DType::F32);
        assert_eq!(tensor.shape(), shape);
        match tensor.data() {
            TensorData::F32(values) => assert_eq!(values, data),
            other => panic!("expected f32 data, got {other:?}"),
        }
    }

    fn assert_f64(tensor: &DataTensor, shape: &[usize], data: &[f64]) {
        assert_eq!(tensor.dtype(), DType::F64);
        assert_eq!(tensor.shape(), shape);
        match tensor.data() {
            TensorData::F64(values) => assert_eq!(values, data),
            other => panic!("expected f64 data, got {other:?}"),
        }
    }

    fn assert_i32(tensor: &DataTensor, shape: &[usize], data: &[i32]) {
        assert_eq!(tensor.dtype(), DType::I32);
        assert_eq!(tensor.shape(), shape);
        match tensor.data() {
            TensorData::I32(values) => assert_eq!(values, data),
            other => panic!("expected i32 data, got {other:?}"),
        }
    }

    fn assert_i64(tensor: &DataTensor, shape: &[usize], data: &[i64]) {
        assert_eq!(tensor.dtype(), DType::I64);
        assert_eq!(tensor.shape(), shape);
        match tensor.data() {
            TensorData::I64(values) => assert_eq!(values, data),
            other => panic!("expected i64 data, got {other:?}"),
        }
    }

    fn simple_schedule(
        rank: RankId,
        reservation_base: u64,
        allocation_name: &str,
        allocation_base: u64,
        tensor_name: &str,
    ) -> RankSchedule {
        simple_schedule_view(
            rank,
            reservation_base,
            allocation_name,
            allocation_base,
            tensor_name,
            "f32",
            4,
        )
    }

    fn simple_schedule_view(
        rank: RankId,
        reservation_base: u64,
        allocation_name: &str,
        allocation_base: u64,
        tensor_name: &str,
        dtype: &str,
        bytes: u64,
    ) -> RankSchedule {
        let allocation = allocation(allocation_name, allocation_base, 0x100, 0);
        let tensor = view(
            tensor_name,
            dtype,
            bytes,
            allocation_name,
            0,
            allocation_base,
        );
        RankSchedule {
            rank,
            steps: vec![
                ScheduleStep::Reserve {
                    range: VaRange::new(reservation_base, 0x1000),
                },
                ScheduleStep::Allocate {
                    allocation: allocation.clone(),
                },
                ScheduleStep::View { tensor },
            ],
        }
    }

    fn assert_no_bytes(sender: &RankLinks, receiver: &RankLinks) {
        // The refused run finished synchronously. A marker on that same
        // stream comes after anything it wrote; a tensor frame starts with E.
        let mut tx = sender.peer(receiver.rank()).expect("sender link").stream();
        let mut rx = receiver.peer(sender.rank()).expect("receiver link").stream();
        rx.set_read_timeout(Some(DEADLINE)).expect("read watchdog");
        tx.write_all(&[0xff]).expect("send marker");
        let mut byte = [0];
        rx.read_exact(&mut byte).expect("read marker");
        assert_eq!(byte, [0xff], "a refused program wrote a frame before the marker");
    }
    #[rustfmt::skip]
    mod programs;
    #[rustfmt::skip]
    mod failures;

