//! Coordinator-state tests using direct and wire transports over CPU rank threads.
use super::*;
use crate::manifest::{Backing, Directory, Footer, GraphRow, SchedulerBuffer, SchedulerLayout};
use crate::rank::choose_devices;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::{self, JoinHandle};

// ---------------------------------------------------------- fixtures

fn test_layout(kind: u64) -> LayoutDigest {
    let directory = Directory {
        magic: vec![0x0c, 0],
        reservations: Vec::new(),
        context: Default::default(),
        scheduler: Some(SchedulerLayout {
            abi_version: 1,
            concurrency: 4,
            state_pool_bytes: 1024,
            buffers: vec![SchedulerBuffer {
                name: "page_tables".into(),
                capacity: 64,
                dtype: "u32".into(),
                shape: vec![16],
                layout: Vec::new(),
                backing: Backing::Other {
                    name: String::new(),
                    extra: Vec::new(),
                },
            }],
            graphs: Vec::new(),
            tuning_graphs: Vec::new(),
        }),
        devices: Vec::new(),
        modules: Vec::new(),
        catalog: Vec::new(),
        graphs: vec![GraphRow {
            name: "decode1".into(),
            kind,
            flags: None,
            file: String::new(),
            non_edge_records: 11,
            edge_records: 22,
            kernel_ids: Vec::new(),
        }],
        files: Vec::new(),
        table3: Vec::new(),
        table4: Vec::new(),
        footer: Footer {
            total: 0,
            hash: [0u8; 32],
            external: 0,
        },
        reservations_sha: String::new(),
    };
    LayoutDigest::from_directory(&directory).unwrap()
}

fn records() -> StepRecords {
    StepRecords::new(vec![
        LaneRecord {
            slot: 0,
            generation: 1,
            consumed: 4,
            status: 0,
            error_code: 0,
        },
        LaneRecord {
            slot: 1,
            generation: 1,
            consumed: 7,
            status: 0,
            error_code: 0,
        },
    ])
}

fn other_records() -> StepRecords {
    let mut records = records();
    records.lanes[1].consumed = 8;
    records
}

fn devices(n: usize) -> DeviceSet {
    let visible: Vec<i32> = (0..n as i32).collect();
    choose_devices(&visible, n, None).unwrap()
}

// ------------------------------------------------ CPU test transports

#[derive(Clone, Debug)]
enum Behavior {
    Normal,
    FailHello(String),
    WrongDegree,
    LayoutMismatch,
    FailPrepare(String),
    SilentPrepare,
    WrongRank,
    WrongStep,
    ExtraReady,
    EarlyComplete,
    FailCommit(String),
    FailComplete(String),
    SilentComplete,
    WrongRecords(StepRecords),
    FailDrain(String),
}

#[derive(Clone, Debug)]
struct Script {
    behavior: Behavior,
    records: StepRecords,
}

impl Script {
    fn normal(records: StepRecords) -> Self {
        Self {
            behavior: Behavior::Normal,
            records,
        }
    }

    fn with(behavior: Behavior, records: StepRecords) -> Self {
        Self { behavior, records }
    }
}

enum Frame {
    Direct(Message),
    Wire(Vec<u8>),
    /// A rank fixture's outcome, never a protocol message: the script
    /// models a peer that never answered, so `recv` takes the
    /// coordinator's ordinary Timeout branch without a wall-clock wait.
    ScriptedTimeout,
}

#[derive(Debug)]
struct ThreadTransport {
    kind: LinkKind,
    senders: Vec<Sender<Frame>>,
    receivers: Vec<Receiver<Frame>>,
    handles: Option<Vec<JoinHandle<()>>>,
    sent: Vec<Vec<Message>>,
}

impl ThreadTransport {
    fn new(kind: LinkKind, layout: LayoutDigest, scripts: Vec<Script>) -> Self {
        let degree = scripts.len();
        let mut senders = Vec::new();
        let mut receivers = Vec::new();
        let mut handles = Vec::new();
        for (rank, script) in scripts.into_iter().enumerate() {
            let (rtx, rrx) = mpsc::channel();
            let (ctx, crx) = mpsc::channel();
            senders.push(rtx);
            receivers.push(crx);
            let layout = layout.clone();
            let wire = kind == LinkKind::MultiHost;
            handles.push(thread::spawn(move || {
                rank_loop(rank, degree, wire, layout, script, rrx, ctx)
            }));
        }
        Self {
            kind,
            senders,
            receivers,
            handles: Some(handles),
            sent: vec![vec![]; degree],
        }
    }

    fn sent(&self, rank: RankId) -> &[Message] {
        &self.sent[rank]
    }
}

impl Transport for ThreadTransport {
    fn kind(&self) -> LinkKind {
        self.kind
    }

    fn send(&mut self, message: Message) -> Result<(), TransportError> {
        let rank = message.rank();
        if rank >= self.senders.len() {
            return Err(TransportError::Protocol(format!(
                "message targets rank {rank}, but this world has {} ranks",
                self.senders.len()
            )));
        }
        if let Message::Prepare { staging, .. } = &message {
            if !staging.fits(self.kind) {
                return Err(match self.kind {
                    LinkKind::SameProcess => TransportError::Protocol(format!(
                        "same-process rank cannot carry {}",
                        staging.kind().name()
                    )),
                    LinkKind::MultiHost => TransportError::Wire(format!(
                        "multi-host wire cannot carry {}",
                        staging.kind().name()
                    )),
                });
            }
        }
        self.sent[rank].push(message.clone());
        let frame = encode(self.kind, message)?;
        self.senders[rank]
            .send(frame)
            .map_err(|_| TransportError::Closed)
    }

    fn recv(&mut self, rank: RankId, timeout: Duration) -> Result<Message, TransportError> {
        let frame = self.receivers[rank]
            .recv_timeout(timeout)
            .map_err(|error| match error {
                // A real deadline is a broken fixture, not the scripted
                // outcome: `ScriptedTimeout` is how a silent rank says
                // "no reply" without waiting on the scheduler.
                mpsc::RecvTimeoutError::Timeout => TransportError::Protocol(format!(
                    "fixture hang: rank {rank} produced no reply within {timeout:?}"
                )),
                mpsc::RecvTimeoutError::Disconnected => TransportError::Closed,
            })?;
        let message = match frame {
            Frame::ScriptedTimeout => return Err(TransportError::Timeout),
            frame => decode(self.kind, frame)?,
        };
        if message.rank() != rank {
            return Err(TransportError::Protocol(format!(
                "a message for rank {} arrived on rank {rank}'s link",
                message.rank()
            )));
        }
        Ok(message)
    }
}

impl Drop for ThreadTransport {
    fn drop(&mut self) {
        for (rank, sender) in self.senders.iter().enumerate() {
            let message = Message::Release { rank, step: 0 };
            if let Ok(frame) = encode(self.kind, message) {
                let _ = sender.send(frame);
            }
        }
        if let Some(handles) = self.handles.take() {
            for handle in handles {
                let _ = handle.join();
            }
        }
    }
}

fn encode(kind: LinkKind, message: Message) -> Result<Frame, TransportError> {
    match kind {
        LinkKind::SameProcess => Ok(Frame::Direct(message)),
        LinkKind::MultiHost => serde_json::to_vec(&message)
            .map(Frame::Wire)
            .map_err(|error| TransportError::Wire(error.to_string())),
    }
}

fn decode(kind: LinkKind, frame: Frame) -> Result<Message, TransportError> {
    match (kind, frame) {
        (LinkKind::SameProcess, Frame::Direct(message)) => Ok(message),
        (LinkKind::MultiHost, Frame::Wire(bytes)) => {
            serde_json::from_slice(&bytes).map_err(|error| TransportError::Wire(error.to_string()))
        }
        _ => Err(TransportError::Protocol(
            "frame kind does not match the transport kind".into(),
        )),
    }
}

fn send_frame(tx: &Sender<Frame>, wire: bool, message: Message) {
    let frame = if wire {
        Frame::Wire(serde_json::to_vec(&message).expect("wire encode"))
    } else {
        Frame::Direct(message)
    };
    let _ = tx.send(frame);
}

fn send_failed(
    tx: &Sender<Frame>,
    wire: bool,
    rank: RankId,
    step: Option<StepId>,
    reason: impl Into<String>,
) {
    send_frame(
        tx,
        wire,
        Message::Failed {
            rank,
            step,
            reason: reason.into(),
        },
    );
}

fn decode_frame(wire: bool, frame: Frame) -> Result<Message, String> {
    match (wire, frame) {
        (false, Frame::Direct(message)) => Ok(message),
        (true, Frame::Wire(bytes)) => {
            serde_json::from_slice(&bytes).map_err(|error| error.to_string())
        }
        _ => Err("frame kind does not match the rank loop".into()),
    }
}

fn rank_loop(
    rank: RankId,
    degree: usize,
    wire: bool,
    layout: LayoutDigest,
    script: Script,
    rx: Receiver<Frame>,
    tx: Sender<Frame>,
) {
    while let Ok(frame) = rx.recv() {
        let message = match decode_frame(wire, frame) {
            Ok(message) => message,
            Err(reason) => {
                send_failed(&tx, wire, rank, None, reason);
                break;
            }
        };
        match message {
            Message::Hello { rank: got, .. } => {
                if got != rank {
                    send_failed(
                        &tx,
                        wire,
                        rank,
                        None,
                        format!("HELLO for rank {got} arrived on rank {rank}"),
                    );
                    continue;
                }
                match &script.behavior {
                    Behavior::FailHello(reason) => {
                        send_failed(&tx, wire, rank, None, reason.clone())
                    }
                    Behavior::WrongDegree => send_frame(
                        &tx,
                        wire,
                        Message::HelloAck {
                            rank,
                            degree: degree + 1,
                            layout: layout.clone(),
                        },
                    ),
                    Behavior::LayoutMismatch => {
                        let mut layout = layout.clone();
                        if let Some(graph) = layout.graphs.first_mut() {
                            graph.kind += 1;
                        }
                        send_frame(
                            &tx,
                            wire,
                            Message::HelloAck {
                                rank,
                                degree,
                                layout,
                            },
                        );
                    }
                    _ => send_frame(
                        &tx,
                        wire,
                        Message::HelloAck {
                            rank,
                            degree,
                            layout: layout.clone(),
                        },
                    ),
                }
            }
            Message::Prepare {
                rank: got,
                step,
                fence,
                ..
            } => {
                if got != rank {
                    send_failed(
                        &tx,
                        wire,
                        rank,
                        Some(step),
                        format!("PREPARE for rank {got} arrived on rank {rank}"),
                    );
                    continue;
                }
                match &script.behavior {
                    Behavior::FailPrepare(reason) => {
                        send_failed(&tx, wire, rank, Some(step), reason.clone())
                    }
                    Behavior::SilentPrepare => {
                        // Signal the fixture's outcome on the test
                        // channel; no Message is put on the wire.
                        let _ = tx.send(Frame::ScriptedTimeout);
                    }
                    Behavior::WrongRank => send_frame(
                        &tx,
                        wire,
                        Message::Ready {
                            rank: rank + 1,
                            step,
                            fence,
                        },
                    ),
                    Behavior::WrongStep => send_frame(
                        &tx,
                        wire,
                        Message::Ready {
                            rank,
                            step: step + 1,
                            fence,
                        },
                    ),
                    Behavior::ExtraReady => {
                        send_frame(&tx, wire, Message::Ready { rank, step, fence });
                        send_frame(&tx, wire, Message::Ready { rank, step, fence });
                    }
                    Behavior::EarlyComplete => send_frame(
                        &tx,
                        wire,
                        Message::Complete {
                            rank,
                            step,
                            fence,
                            records: script.records.clone(),
                        },
                    ),
                    _ => send_frame(&tx, wire, Message::Ready { rank, step, fence }),
                }
            }
            Message::Commit {
                rank: got,
                step,
                fence,
            } => {
                if got != rank {
                    send_failed(
                        &tx,
                        wire,
                        rank,
                        Some(step),
                        format!("COMMIT for rank {got} arrived on rank {rank}"),
                    );
                    continue;
                }
                match &script.behavior {
                    Behavior::FailCommit(reason) | Behavior::FailComplete(reason) => {
                        send_failed(&tx, wire, rank, Some(step), reason.clone())
                    }
                    Behavior::SilentComplete => {
                        // Signal the fixture's outcome on the test
                        // channel; no Message is put on the wire.
                        let _ = tx.send(Frame::ScriptedTimeout);
                    }
                    Behavior::WrongRecords(records) => send_frame(
                        &tx,
                        wire,
                        Message::Complete {
                            rank,
                            step,
                            fence,
                            records: records.clone(),
                        },
                    ),
                    _ => send_frame(
                        &tx,
                        wire,
                        Message::Complete {
                            rank,
                            step,
                            fence,
                            records: script.records.clone(),
                        },
                    ),
                }
            }
            Message::Drain { rank: got, step } => {
                if got != rank {
                    send_failed(
                        &tx,
                        wire,
                        rank,
                        Some(step),
                        format!("DRAIN for rank {got} arrived on rank {rank}"),
                    );
                    continue;
                }
                match &script.behavior {
                    Behavior::FailDrain(reason) => {
                        send_failed(&tx, wire, rank, Some(step), reason.clone())
                    }
                    _ => send_frame(&tx, wire, Message::Drained { rank, step }),
                }
            }
            Message::Abort { .. } | Message::Release { .. } => break,
            _ => {}
        }
    }
}

fn coordinator(kind: LinkKind, scripts: Vec<Script>) -> Coordinator<ThreadTransport> {
    let layout = test_layout(1);
    let degree = scripts.len();
    let topology = match kind {
        LinkKind::SameProcess => Topology::SameProcessTp,
        LinkKind::MultiHost => Topology::MultiHost { hosts: degree },
    };
    let transport = ThreadTransport::new(kind, layout.clone(), scripts);
    Coordinator::new(
        topology,
        devices(degree),
        layout,
        // A hang watchdog for a broken fixture. A scripted silent rank
        // signals `Frame::ScriptedTimeout` immediately; if this fires, the
        // transport reports a distinct fixture hang, never the expected
        // Timeout branch.
        Duration::from_secs(30),
        transport,
    )
    .expect("coordinator config")
}

fn staging(kind: LinkKind) -> Staging {
    match kind {
        LinkKind::SameProcess => Staging::SharedHostBytes { bytes: 4096 },
        LinkKind::MultiHost => Staging::WireDescriptor {
            uploads: 4,
            grammar: true,
        },
    }
}

fn assert_happy(kind: LinkKind) {
    let records = records();
    let mut coordinator = coordinator(
        kind,
        vec![
            Script::normal(records.clone()),
            Script::normal(records.clone()),
        ],
    );
    coordinator.hello().expect("layout agrees");
    let got = coordinator
        .step(1, 10, "decode1", staging(kind))
        .expect("all ranks ready, then complete");
    assert_eq!(got, records);
    assert_eq!(coordinator.phase(), Phase::Idle);
    assert_eq!(coordinator.last_fence(), Some(10));
    assert_eq!(coordinator.last_step(), Some(1));
    for rank in 0..2 {
        let sent = coordinator.transport().sent(rank);
        assert!(sent.iter().any(|m| matches!(m, Message::Prepare { .. })));
        assert!(sent.iter().any(|m| matches!(m, Message::Commit { .. })));
        assert!(!sent.iter().any(|m| matches!(m, Message::Drain { .. })));
    }
    coordinator.drain().expect("drain after a completed step");
    assert_eq!(coordinator.phase(), Phase::Released);
    for rank in 0..2 {
        let sent = coordinator.transport().sent(rank);
        assert!(sent.iter().any(|m| matches!(m, Message::Drain { .. })));
    }
}

// ---------------------------------------------------------- tests

#[test]
fn same_process_path_reaches_commit_and_agrees_records() {
    assert_happy(LinkKind::SameProcess);
}

#[test]
fn multi_host_path_reaches_commit_and_agrees_records() {
    assert_happy(LinkKind::MultiHost);
}

#[test]
fn same_process_refuses_a_wire_descriptor_before_prepare() {
    let records = records();
    let mut coordinator = coordinator(
        LinkKind::SameProcess,
        vec![Script::normal(records.clone()), Script::normal(records)],
    );
    coordinator.hello().unwrap();
    let before: usize = (0..2)
        .map(|rank| coordinator.transport().sent(rank).len())
        .sum();
    let error = coordinator
        .step(
            1,
            10,
            "decode1",
            Staging::WireDescriptor {
                uploads: 1,
                grammar: false,
            },
        )
        .unwrap_err();
    assert!(matches!(error, LaunchError::Protocol(_)), "{error:?}");
    let after: usize = (0..2)
        .map(|rank| coordinator.transport().sent(rank).len())
        .sum();
    assert_eq!(before, after, "a staging mismatch must not send PREPARE");
}

#[test]
fn multi_host_refuses_shared_host_staging_before_prepare() {
    let records = records();
    let mut coordinator = coordinator(
        LinkKind::MultiHost,
        vec![Script::normal(records.clone()), Script::normal(records)],
    );
    coordinator.hello().unwrap();
    let before: usize = (0..2)
        .map(|rank| coordinator.transport().sent(rank).len())
        .sum();
    let error = coordinator
        .step(1, 10, "decode1", Staging::SharedHostBytes { bytes: 4096 })
        .unwrap_err();
    assert!(matches!(error, LaunchError::Protocol(_)), "{error:?}");
    let after: usize = (0..2)
        .map(|rank| coordinator.transport().sent(rank).len())
        .sum();
    assert_eq!(before, after, "a staging mismatch must not send PREPARE");
}

#[test]
fn partial_ready_failure_sends_no_commit_and_poisons() {
    let records = records();
    let mut coordinator = coordinator(
        LinkKind::SameProcess,
        vec![
            Script::normal(records.clone()),
            Script::with(Behavior::FailPrepare("refused".into()), records),
        ],
    );
    coordinator.hello().unwrap();
    let error = coordinator
        .step(1, 10, "decode1", Staging::SharedHostBytes { bytes: 4096 })
        .unwrap_err();
    match error {
        LaunchError::PartialRank { rank, step, .. } => {
            assert_eq!(rank, 1);
            assert_eq!(step, 1);
        }
        other => panic!("expected PartialRank, got {other:?}"),
    }
    assert_eq!(coordinator.phase(), Phase::Refused);
    assert!(!coordinator.world().admits());
    for rank in 0..2 {
        let sent = coordinator.transport().sent(rank);
        assert!(
            !sent.iter().any(|m| matches!(m, Message::Commit { .. })),
            "no rank may receive COMMIT after a failed READY"
        );
        assert!(
            sent.iter().any(|m| matches!(m, Message::Abort { .. })),
            "peers are aborted"
        );
    }
    let step_error = coordinator
        .step(2, 11, "decode1", Staging::SharedHostBytes { bytes: 4096 })
        .unwrap_err();
    assert!(
        matches!(step_error, LaunchError::Poisoned { rank: 1, .. }),
        "{step_error:?}"
    );
    let drain_before: usize = (0..2)
        .map(|rank| coordinator.transport().sent(rank).len())
        .sum();
    let drain_error = coordinator.drain().unwrap_err();
    assert!(
        matches!(drain_error, LaunchError::Poisoned { rank: 1, .. }),
        "{drain_error:?}"
    );
    let drain_after: usize = (0..2)
        .map(|rank| coordinator.transport().sent(rank).len())
        .sum();
    assert_eq!(
        drain_before, drain_after,
        "DRAIN sends nothing after poison"
    );
}

#[test]
fn partial_complete_failure_does_not_publish_or_drain() {
    let records = records();
    let mut coordinator = coordinator(
        LinkKind::MultiHost,
        vec![
            Script::normal(records.clone()),
            Script::with(Behavior::FailComplete("device lost".into()), records),
        ],
    );
    coordinator.hello().unwrap();
    let error = coordinator
        .step(
            1,
            10,
            "decode1",
            Staging::WireDescriptor {
                uploads: 1,
                grammar: false,
            },
        )
        .unwrap_err();
    match error {
        LaunchError::PartialRank { rank, .. } => assert_eq!(rank, 1),
        other => panic!("expected PartialRank, got {other:?}"),
    }
    assert!(!coordinator.world().admits());
    for rank in 0..2 {
        let sent = coordinator.transport().sent(rank);
        assert!(
            sent.iter().any(|m| matches!(m, Message::Commit { .. })),
            "COMMIT was sent before the complete failure"
        );
        assert!(
            !sent.iter().any(|m| matches!(m, Message::Drain { .. })),
            "a failed step is never drained"
        );
    }
    assert_eq!(coordinator.phase(), Phase::Refused);
}

#[test]
fn commit_failure_does_not_publish_or_drain() {
    let records = records();
    let mut coordinator = coordinator(
        LinkKind::SameProcess,
        vec![
            Script::normal(records.clone()),
            Script::with(Behavior::FailCommit("commit refused".into()), records),
        ],
    );
    coordinator.hello().unwrap();
    let error = coordinator
        .step(1, 10, "decode1", Staging::SharedHostBytes { bytes: 4096 })
        .unwrap_err();
    match error {
        LaunchError::PartialRank { rank, .. } => assert_eq!(rank, 1),
        other => panic!("expected PartialRank, got {other:?}"),
    }
    assert!(!coordinator.world().admits());
    for rank in 0..2 {
        assert!(
            !coordinator
                .transport()
                .sent(rank)
                .iter()
                .any(|m| matches!(m, Message::Drain { .. })),
            "a failed COMMIT is never drained"
        );
    }
}

#[test]
fn silent_complete_is_a_partial_failure() {
    let records = records();
    let mut coordinator = coordinator(
        LinkKind::MultiHost,
        vec![
            Script::normal(records.clone()),
            Script::with(Behavior::SilentComplete, records),
        ],
    );
    coordinator.hello().unwrap();
    let error = coordinator
        .step(
            1,
            10,
            "decode1",
            Staging::WireDescriptor {
                uploads: 1,
                grammar: false,
            },
        )
        .unwrap_err();
    match error {
        LaunchError::PartialRank { rank, step, reason } => {
            assert_eq!(rank, 1);
            assert_eq!(step, 1);
            assert_eq!(
                reason, "timeout",
                "a silent COMPLETE must surface the transport timeout, not a fixture hang"
            );
        }
        other => panic!("expected PartialRank, got {other:?}"),
    }
    assert!(!coordinator.world().admits());
    assert_eq!(coordinator.phase(), Phase::Refused);
}

#[test]
fn wrong_step_in_a_ready_is_a_partial_failure_before_commit() {
    let records = records();
    let mut coordinator = coordinator(
        LinkKind::SameProcess,
        vec![
            Script::normal(records.clone()),
            Script::with(Behavior::WrongStep, records),
        ],
    );
    coordinator.hello().unwrap();
    let error = coordinator
        .step(1, 10, "decode1", Staging::SharedHostBytes { bytes: 4096 })
        .unwrap_err();
    match error {
        LaunchError::PartialRank { rank, .. } => assert_eq!(rank, 1),
        other => panic!("expected PartialRank, got {other:?}"),
    }
    for rank in 0..2 {
        assert!(
            !coordinator
                .transport()
                .sent(rank)
                .iter()
                .any(|m| matches!(m, Message::Commit { .. })),
            "no COMMIT after a wrong-step READY"
        );
    }
}

#[test]
fn duplicate_ready_is_rejected_at_complete_before_publish() {
    let records = records();
    let mut coordinator = coordinator(
        LinkKind::SameProcess,
        vec![
            Script::normal(records.clone()),
            Script::with(Behavior::ExtraReady, records),
        ],
    );
    coordinator.hello().unwrap();
    let error = coordinator
        .step(1, 10, "decode1", Staging::SharedHostBytes { bytes: 4096 })
        .unwrap_err();
    match error {
        LaunchError::PartialRank { rank, .. } => assert_eq!(rank, 1),
        other => panic!("expected PartialRank, got {other:?}"),
    }
    assert!(!coordinator.world().admits());
}

#[test]
fn complete_before_ready_is_rejected_before_commit() {
    let records = records();
    let mut coordinator = coordinator(
        LinkKind::SameProcess,
        vec![
            Script::normal(records.clone()),
            Script::with(Behavior::EarlyComplete, records),
        ],
    );
    coordinator.hello().unwrap();
    let error = coordinator
        .step(1, 10, "decode1", Staging::SharedHostBytes { bytes: 4096 })
        .unwrap_err();
    match error {
        LaunchError::PartialRank { rank, .. } => assert_eq!(rank, 1),
        other => panic!("expected PartialRank, got {other:?}"),
    }
    for rank in 0..2 {
        assert!(
            !coordinator
                .transport()
                .sent(rank)
                .iter()
                .any(|m| matches!(m, Message::Commit { .. })),
            "no COMMIT after an unsolicited COMPLETE"
        );
    }
}

#[test]
fn malformed_complete_records_are_refused_before_publish() {
    let agreed = records();
    let duplicate = StepRecords {
        lanes: vec![
            LaneRecord {
                slot: 0,
                generation: 1,
                consumed: 1,
                status: 0,
                error_code: 0,
            },
            LaneRecord {
                slot: 0,
                generation: 1,
                consumed: 2,
                status: 0,
                error_code: 0,
            },
        ],
    };
    let mut coordinator = coordinator(
        LinkKind::MultiHost,
        vec![
            Script::normal(agreed),
            Script::with(Behavior::WrongRecords(duplicate), records()),
        ],
    );
    coordinator.hello().unwrap();
    let error = coordinator
        .step(
            1,
            10,
            "decode1",
            Staging::WireDescriptor {
                uploads: 1,
                grammar: false,
            },
        )
        .unwrap_err();
    match error {
        LaunchError::PartialRank { rank, .. } => assert_eq!(rank, 1),
        other => panic!("expected PartialRank, got {other:?}"),
    }
    assert!(!coordinator.world().admits());
}

#[test]
fn three_rank_disagreement_reports_the_lowest_differing_rank() {
    let records = records();
    let mut coordinator = coordinator(
        LinkKind::MultiHost,
        vec![
            Script::normal(records.clone()),
            Script::with(Behavior::WrongRecords(other_records()), records.clone()),
            Script::with(Behavior::WrongRecords(other_records()), records),
        ],
    );
    coordinator.hello().unwrap();
    let error = coordinator
        .step(
            1,
            10,
            "decode1",
            Staging::WireDescriptor {
                uploads: 1,
                grammar: false,
            },
        )
        .unwrap_err();
    match error {
        LaunchError::RankDisagreement { rank, .. } => assert_eq!(rank, 1),
        other => panic!("expected RankDisagreement, got {other:?}"),
    }
}

#[test]
fn partial_ready_failure_is_deterministic_by_lowest_rank() {
    let records = records();
    let mut coordinator = coordinator(
        LinkKind::SameProcess,
        vec![
            Script::with(Behavior::SilentPrepare, records.clone()),
            Script::normal(records.clone()),
            Script::with(Behavior::FailPrepare("late refusal".into()), records),
        ],
    );
    coordinator.hello().unwrap();
    let error = coordinator
        .step(3, 10, "decode1", Staging::SharedHostBytes { bytes: 4096 })
        .unwrap_err();
    match error {
        LaunchError::PartialRank { rank, step, reason } => {
            assert_eq!(rank, 0, "the lowest failing rank wins, not the first reply");
            assert_eq!(step, 3);
            assert_eq!(
                reason, "timeout",
                "the silent rank's failure must be the transport timeout, not a fixture hang"
            );
        }
        other => panic!("expected PartialRank, got {other:?}"),
    }
}

#[test]
fn layout_disagreement_refuses_at_boot_with_zero_launches() {
    let records = records();
    let mut coordinator = coordinator(
        LinkKind::SameProcess,
        vec![
            Script::normal(records.clone()),
            Script::with(Behavior::LayoutMismatch, records),
        ],
    );
    let error = coordinator.hello().unwrap_err();
    match error {
        LaunchError::BootRefused { rank, .. } => assert_eq!(rank, 1),
        other => panic!("expected BootRefused, got {other:?}"),
    }
    assert_eq!(coordinator.phase(), Phase::Refused);
    assert!(!coordinator.world().admits());
    for rank in 0..2 {
        let sent = coordinator.transport().sent(rank);
        assert!(sent.iter().any(|m| matches!(m, Message::Hello { .. })));
        assert!(
            !sent.iter().any(|m| matches!(m, Message::Prepare { .. })),
            "layout disagreement must not launch"
        );
        assert!(
            sent.iter().any(|m| matches!(m, Message::Abort { .. })),
            "a boot layout disagreement broadcasts ABORT"
        );
    }
}

#[test]
fn records_disagreement_poisons_before_publish() {
    let records = records();
    let mut coordinator = coordinator(
        LinkKind::MultiHost,
        vec![
            Script::normal(records.clone()),
            Script::with(Behavior::WrongRecords(other_records()), records),
        ],
    );
    coordinator.hello().unwrap();
    let error = coordinator
        .step(
            1,
            10,
            "decode1",
            Staging::WireDescriptor {
                uploads: 1,
                grammar: false,
            },
        )
        .unwrap_err();
    match error {
        LaunchError::RankDisagreement { rank, reason, .. } => {
            assert_eq!(rank, 1);
            assert!(
                reason.contains("slot 1") && reason.contains("consumed"),
                "reason must name the first differing slot/field: {reason}"
            );
        }
        other => panic!("expected RankDisagreement, got {other:?}"),
    }
    assert!(!coordinator.world().admits());
    assert_eq!(coordinator.phase(), Phase::Refused);
    let error = coordinator
        .step(
            2,
            11,
            "decode1",
            Staging::WireDescriptor {
                uploads: 1,
                grammar: false,
            },
        )
        .unwrap_err();
    assert!(matches!(error, LaunchError::Poisoned { .. }), "{error:?}");
}

#[test]
fn records_disagreement_reason_names_the_first_differing_lane_only() {
    let records = records();
    let mut other = records.clone();
    other.lanes[0].error_code = 9;
    other.lanes[1].status = 3;
    assert_eq!(
        first_record_difference(&records, &other).as_deref(),
        Some("slot 0 differs (error_code 0!=9)")
    );

    let mut coordinator = coordinator(
        LinkKind::MultiHost,
        vec![
            Script::normal(records.clone()),
            Script::with(Behavior::WrongRecords(other), records),
        ],
    );
    coordinator.hello().unwrap();
    let error = coordinator
        .step(
            1,
            10,
            "decode1",
            Staging::WireDescriptor {
                uploads: 1,
                grammar: false,
            },
        )
        .unwrap_err();
    match error {
        LaunchError::RankDisagreement { reason, .. } => {
            assert!(
                reason.contains("slot 0") && reason.contains("error_code"),
                "reason must name the first differing slot/field: {reason}"
            );
            assert!(
                !reason.contains("slot 1"),
                "reason must be first-only: {reason}"
            );
        }
        other => panic!("expected RankDisagreement, got {other:?}"),
    }
}

#[test]
fn records_disagreement_reason_names_a_missing_slot() {
    let records = records();
    let mut extra = records.clone();
    extra.lanes.push(LaneRecord {
        slot: 5,
        generation: 1,
        consumed: 1,
        status: 0,
        error_code: 0,
    });
    assert_eq!(
        first_record_difference(&records, &extra).as_deref(),
        Some("record count differs (2 != 3); slot 5 present only in other")
    );

    let mut coordinator = coordinator(
        LinkKind::MultiHost,
        vec![
            Script::normal(records.clone()),
            Script::with(Behavior::WrongRecords(extra), records),
        ],
    );
    coordinator.hello().unwrap();
    let error = coordinator
        .step(
            1,
            10,
            "decode1",
            Staging::WireDescriptor {
                uploads: 1,
                grammar: false,
            },
        )
        .unwrap_err();
    match error {
            LaunchError::RankDisagreement { reason, .. } => assert_eq!(
                reason,
                "per-slot records differ from rank 0: record count differs (2 != 3); slot 5 present only in other"
            ),
            other => panic!("expected RankDisagreement, got {other:?}"),
        }
}

#[test]
fn records_disagreement_reason_distinguishes_a_slot_set_mismatch_from_a_count_mismatch() {
    let records = records();
    // Equal lane counts, different slot ids: the count clause must not
    // appear (2 == 2 would be a false statement).
    let mut other = records.clone();
    other.lanes[1].slot = 2;
    assert_eq!(
        first_record_difference(&records, &other).as_deref(),
        Some("slot 1 present only in reference")
    );
    assert_eq!(
        first_record_difference(&other, &records).as_deref(),
        Some("slot 1 present only in other")
    );

    // Unequal lane counts keep the count clause alongside the slot.
    let mut fewer = records.clone();
    fewer.lanes.pop();
    assert_eq!(
        first_record_difference(&records, &fewer).as_deref(),
        Some("record count differs (2 != 1); slot 1 present only in reference")
    );
}

#[test]
fn wrong_rank_in_a_ready_is_a_partial_failure_of_the_expected_rank() {
    let records = records();
    let mut coordinator = coordinator(
        LinkKind::SameProcess,
        vec![
            Script::normal(records.clone()),
            Script::with(Behavior::WrongRank, records),
        ],
    );
    coordinator.hello().unwrap();
    let error = coordinator
        .step(1, 10, "decode1", Staging::SharedHostBytes { bytes: 4096 })
        .unwrap_err();
    match error {
        LaunchError::PartialRank { rank, .. } => assert_eq!(rank, 1),
        other => panic!("expected PartialRank, got {other:?}"),
    }
}

#[test]
fn fences_must_strictly_increase_and_a_bad_fence_sends_nothing() {
    let records = records();
    let mut coordinator = coordinator(
        LinkKind::SameProcess,
        vec![Script::normal(records.clone()), Script::normal(records)],
    );
    coordinator.hello().unwrap();
    coordinator
        .step(1, 10, "decode1", Staging::SharedHostBytes { bytes: 4096 })
        .unwrap();
    let before: usize = (0..2)
        .map(|rank| coordinator.transport().sent(rank).len())
        .sum();
    let error = coordinator
        .step(2, 10, "decode1", Staging::SharedHostBytes { bytes: 4096 })
        .unwrap_err();
    assert!(matches!(error, LaunchError::Protocol(_)), "{error:?}");
    let after: usize = (0..2)
        .map(|rank| coordinator.transport().sent(rank).len())
        .sum();
    assert_eq!(before, after);
}

#[test]
fn drain_after_poison_sends_nothing() {
    let records = records();
    let mut coordinator = coordinator(
        LinkKind::SameProcess,
        vec![Script::normal(records.clone()), Script::normal(records)],
    );
    coordinator.hello().unwrap();
    coordinator.on_rank_error(0, "external");
    let before: usize = (0..2)
        .map(|rank| coordinator.transport().sent(rank).len())
        .sum();
    let error = coordinator.drain().unwrap_err();
    assert!(
        matches!(error, LaunchError::Poisoned { rank: 0, .. }),
        "{error:?}"
    );
    let after: usize = (0..2)
        .map(|rank| coordinator.transport().sent(rank).len())
        .sum();
    assert_eq!(before, after);
}

#[test]
fn hello_degree_mismatch_refuses_the_boot() {
    let records = records();
    let mut coordinator = coordinator(
        LinkKind::MultiHost,
        vec![
            Script::normal(records.clone()),
            Script::with(Behavior::WrongDegree, records),
        ],
    );
    let error = coordinator.hello().unwrap_err();
    match error {
        LaunchError::BootRefused { rank, .. } => assert_eq!(rank, 1),
        other => panic!("expected BootRefused, got {other:?}"),
    }
}

#[test]
fn hello_failure_refuses_boot_before_any_prepare() {
    let records = records();
    let mut coordinator = coordinator(
        LinkKind::SameProcess,
        vec![
            Script::normal(records.clone()),
            Script::with(Behavior::FailHello("layout unavailable".into()), records),
        ],
    );
    let error = coordinator.hello().unwrap_err();
    match error {
        LaunchError::BootRefused { rank, .. } => assert_eq!(rank, 1),
        other => panic!("expected BootRefused, got {other:?}"),
    }
    for rank in 0..2 {
        let sent = coordinator.transport().sent(rank);
        assert!(
            !sent.iter().any(|m| matches!(m, Message::Prepare { .. })),
            "a failed HELLO must not prepare a step"
        );
        assert!(
            sent.iter().any(|m| matches!(m, Message::Abort { .. })),
            "a failed HELLO broadcasts ABORT"
        );
    }
}

#[test]
fn drain_failure_poisons_and_sends_no_release() {
    let records = records();
    let mut coordinator = coordinator(
        LinkKind::MultiHost,
        vec![
            Script::normal(records.clone()),
            Script::with(Behavior::FailDrain("cannot drain".into()), records),
        ],
    );
    coordinator.hello().unwrap();
    coordinator
        .step(
            1,
            10,
            "decode1",
            Staging::WireDescriptor {
                uploads: 1,
                grammar: false,
            },
        )
        .unwrap();
    let error = coordinator.drain().unwrap_err();
    match error {
        LaunchError::PartialRank { rank, .. } => assert_eq!(rank, 1),
        other => panic!("expected PartialRank, got {other:?}"),
    }
    assert!(!coordinator.world().admits());
    assert_eq!(coordinator.phase(), Phase::Refused);
    for rank in 0..2 {
        let sent = coordinator.transport().sent(rank);
        assert!(sent.iter().any(|m| matches!(m, Message::Drain { .. })));
        assert!(
            !sent.iter().any(|m| matches!(m, Message::Release { .. })),
            "a failed drain must leak, not release"
        );
    }
}

#[test]
fn single_rank_topology_never_enters_the_protocol() {
    let layout = test_layout(1);
    let transport = ThreadTransport::new(
        LinkKind::SameProcess,
        layout.clone(),
        vec![Script::normal(records())],
    );
    let error = Coordinator::new(
        Topology::SingleRank,
        devices(1),
        layout,
        Duration::from_millis(10),
        transport,
    )
    .unwrap_err();
    assert!(
        matches!(error, LaunchError::UnsupportedTopology(_)),
        "{error:?}"
    );
}

#[test]
fn topology_and_transport_must_agree() {
    let layout = test_layout(1);
    let transport = ThreadTransport::new(
        LinkKind::MultiHost,
        layout.clone(),
        vec![Script::normal(records()), Script::normal(records())],
    );
    let error = Coordinator::new(
        Topology::SameProcessTp,
        devices(2),
        layout,
        Duration::from_millis(10),
        transport,
    )
    .unwrap_err();
    assert!(matches!(error, LaunchError::Topology(_)), "{error:?}");

    let layout = test_layout(1);
    let transport = ThreadTransport::new(
        LinkKind::MultiHost,
        layout.clone(),
        vec![Script::normal(records()), Script::normal(records())],
    );
    let error = Coordinator::new(
        Topology::MultiHost { hosts: 3 },
        devices(2),
        layout,
        Duration::from_millis(10),
        transport,
    )
    .unwrap_err();
    assert!(matches!(error, LaunchError::Topology(_)), "{error:?}");
}

#[test]
fn the_multi_host_wire_roundtrips_only_the_descriptor() {
    let message = Message::Prepare {
        rank: 0,
        step: 1,
        fence: 10,
        graph: "decode1".into(),
        staging: Staging::WireDescriptor {
            uploads: 4,
            grammar: true,
        },
    };
    let bytes = serde_json::to_vec(&message).unwrap();
    let decoded: Message = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(decoded, message);
    let json = serde_json::to_string(&message).unwrap();
    assert!(json.contains("\"uploads\":4"), "{json}");
    assert!(json.contains("\"grammar\":true"), "{json}");
    assert!(!json.contains("SharedHostBytes"), "{json}");
    assert!(!json.contains("\"va\""), "{json}");
}
