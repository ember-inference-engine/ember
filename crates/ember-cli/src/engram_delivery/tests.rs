//! The `engram_delivery` tests, moved out of `engram_delivery.rs` unchanged.
#[cfg(not(feature = "cuda"))]
mod abort_fuzz;
#[cfg(not(feature = "cuda"))]
mod abort_lookahead;
mod compact;
#[cfg(not(feature = "cuda"))]
mod first_wave;
mod fixture_worker;
use fixture_worker::FixtureWorker;

use super::*;
use ember_core::engram::{
    Encoding, EngramCatalog, EngramTable, HashGeometry, HashMethod, PlaneRef, SelectedSpan,
    TableBuffers,
};
use ember_core::manifest::{
    Backing, CudaContext, Device, Footer, Memory, Reservation, SchedulerBuffer, SchedulerLayout,
};
use ember_core::{Directory, LoadPlan};

/// The receipted DSV41 geometry (`docs/397-engram-prefill.md:29-32`): two
/// FP8 tables, 24 heads, 256 B weight row + 8 B scale row, a 4,096-token
/// mailbox.
const DSV41_HEADS: usize = 24;
const DSV41_WEIGHT_ROW: usize = 256;
const DSV41_SCALE_ROW: usize = 8;
const DSV41_TOKENS: usize = 4096;
const DSV41_ROWS: usize = DSV41_TOKENS * DSV41_HEADS;

fn table(layer: u32) -> EngramTable {
    EngramTable {
        layer,
        rows: DSV41_ROWS as u64,
        width: 256,
        scale_block: 32,
        encoding: Encoding::Fp8E4m3E8m0,
        weights: PlaneRef {
            offset: 0,
            bytes: (DSV41_ROWS * DSV41_WEIGHT_ROW) as u64,
        },
        scales: PlaneRef {
            offset: (DSV41_ROWS * DSV41_WEIGHT_ROW) as u64,
            bytes: (DSV41_ROWS * DSV41_SCALE_ROW) as u64,
        },
        hash: HashGeometry {
            method: HashMethod::XorModulo,
            orders: vec![2, 3, 4]
                .into_iter()
                .flat_map(|order| std::iter::repeat_n(order, 8))
                .collect(),
            multipliers: Vec::new(),
            primes: Vec::new(),
            offsets: Vec::new(),
        },
        buffers: TableBuffers {
            weight_buffer: format!("engram_{layer}_weights"),
            scale_buffer: format!("engram_{layer}_scales"),
            hash_buffer: format!("engram_{layer}_hashes"),
            request_buffer: format!("engram_{layer}_requests"),
            ready_event: format!("engram_{layer}_ready"),
        },
        selected: SelectedSpan {
            rank: 0,
            first_row: 0,
            rows: DSV41_ROWS as u64,
        },
        global_scale: 0.0,
        row_layout: Default::default(),
        staged: None,
    }
}

fn device(name: &str, va: u64, size: u64, memory: Memory) -> Device {
    Device {
        name: name.to_string(),
        size,
        size2: size,
        storage: String::new(),
        extents: Vec::new(),
        va,
        memory,
        relocations: 0,
    }
}

fn buffer(name: &str, backing: Backing, capacity: u64) -> SchedulerBuffer {
    SchedulerBuffer {
        name: name.to_string(),
        capacity,
        dtype: "u8".to_string(),
        shape: Vec::new(),
        layout: Vec::new(),
        backing,
    }
}

/// One rank's signed directory: its own `host-0`/`host-1` rings, its own
/// weights and scales, and the scheduler buffers that name them. The host
/// base carries the 1 TiB rank stride `docs/350` records.
fn rank_plan(rank: u64) -> (Directory, LoadPlan) {
    rank_plan_with_heads(rank, DSV41_HEADS)
}

/// [`rank_plan`] with the signed plane/ring capacities of a `heads`-wide
/// compact layout (`DSV41_TOKENS * heads` compact rows per table).
fn rank_plan_with_heads(rank: u64, heads: usize) -> (Directory, LoadPlan) {
    let rows = DSV41_TOKENS * heads;
    let host_base = 0xc000_0000_0000 + rank * 0x100_0000_0000;
    let device_base = 0x1000_0000_0000 + rank * 0x1000_0000_0000;
    let ring_bytes = ((rows + 1) * 8) as u64;
    // A mapped-host allocation is page-granular (`LoadPlan` refuses
    // anything else); the ring is the buffer inside it, not its size.
    let host_bytes = ring_bytes.div_ceil(4096) * 4096;
    let weight_bytes = (rows * DSV41_WEIGHT_ROW) as u64;
    let scale_bytes = (rows * DSV41_SCALE_ROW) as u64;
    let devices = vec![
        device("host-0", host_base, host_bytes, Memory::MappedHost),
        device(
            "host-1",
            host_base + host_bytes,
            host_bytes,
            Memory::MappedHost,
        ),
        device("device-1", device_base, weight_bytes, Memory::Device),
        device(
            "device-2",
            device_base + weight_bytes,
            scale_bytes,
            Memory::Device,
        ),
        device(
            "device-14",
            device_base + weight_bytes + scale_bytes,
            weight_bytes,
            Memory::Device,
        ),
        device(
            "device-15",
            device_base + 2 * weight_bytes + scale_bytes,
            scale_bytes,
            Memory::Device,
        ),
    ];
    let scheduler = SchedulerLayout {
        abi_version: 1,
        concurrency: 32,
        state_pool_bytes: 0,
        buffers: vec![
            buffer(
                "engram_1_requests",
                Backing::Device {
                    device: "host-0".to_string(),
                    offset: 0,
                },
                ring_bytes,
            ),
            buffer(
                "engram_14_requests",
                Backing::Device {
                    device: "host-1".to_string(),
                    offset: 0,
                },
                ring_bytes,
            ),
            buffer(
                "engram_1_weights",
                Backing::Device {
                    device: "device-1".to_string(),
                    offset: 0,
                },
                weight_bytes,
            ),
            buffer(
                "engram_1_scales",
                Backing::Device {
                    device: "device-2".to_string(),
                    offset: 0,
                },
                scale_bytes,
            ),
            buffer(
                "engram_14_weights",
                Backing::Device {
                    device: "device-14".to_string(),
                    offset: 0,
                },
                weight_bytes,
            ),
            buffer(
                "engram_14_scales",
                Backing::Device {
                    device: "device-15".to_string(),
                    offset: 0,
                },
                scale_bytes,
            ),
        ],
        graphs: Vec::new(),
        tuning_graphs: Vec::new(),
    };
    let dir = Directory {
        magic: Vec::new(),
        reservations: vec![Reservation {
            base: device_base,
            size: 0x1000_0000_0000,
        }],
        scheduler: Some(scheduler),
        context: CudaContext::default(),
        devices,
        modules: Vec::new(),
        catalog: Vec::new(),
        graphs: Vec::new(),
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
    let plan = LoadPlan::build(&dir).expect("synthetic rank plan");
    assert!(plan.violations.is_empty(), "{:?}", plan.violations);
    (dir, plan)
}

/// Deterministic plane bytes: row `r`, byte `b` is `(r * 17 + b) as u8`.
fn plane(rows: usize, row_bytes: usize) -> Vec<u8> {
    (0..rows * row_bytes)
        .map(|index| (index / row_bytes * 17 + index % row_bytes) as u8)
        .collect()
}

fn small_geometry(heads: usize, row_capacity: usize) -> MailboxGeometry {
    MailboxGeometry::checked(
        heads,
        8,
        2,
        row_capacity * 8,
        row_capacity * 2,
        0x2000,
        0x3000,
        0x4000,
        row_capacity + 1,
    )
    .expect("geometry")
}

/// The B1 arithmetic in one place: a `prefill4096` launch fits the plane
/// and uploads every compact row.
#[test]
fn a_prefill4096_launch_fits_and_uploads_every_compact_row() {
    let (dir, plan) = rank_plan(0);
    let geometry = MailboxGeometry::resolve(&dir, &plan, &table(1)).expect("geometry");
    assert_eq!(geometry.row_capacity, DSV41_ROWS);
    assert_eq!(geometry.row_capacity / geometry.heads, DSV41_TOKENS);
    assert_eq!(
        geometry.staging_bytes,
        DSV41_ROWS * (DSV41_WEIGHT_ROW + DSV41_SCALE_ROW)
    );
    assert_eq!(geometry.staging_bytes, 25_952_256);
    assert_eq!(geometry.scale_offset, 25_165_824);

    let rows = geometry.rows_for_tokens(DSV41_TOKENS).expect("fits");
    assert_eq!(rows, DSV41_ROWS);
    assert_eq!(geometry.weight_bytes(rows), 25_165_824);
    assert_eq!(geometry.scale_bytes(rows), 786_432);
    assert_eq!(
        geometry.weight_bytes(rows) + geometry.scale_bytes(rows),
        geometry.staging_bytes
    );
    // The plane is sized for the graph's full capacity x heads, not for
    // `capacity` compact rows.
    assert_eq!(
        geometry.staging_bytes / (DSV41_WEIGHT_ROW + DSV41_SCALE_ROW),
        DSV41_ROWS
    );
    assert!(geometry.rows_for_tokens(DSV41_TOKENS + 1).is_err());
}

/// The piped prefill width is one launch: 8,192 prompt tokens = two
/// 4,096-row lane groups in one captured graph. A plane signed for that
/// width must accept the whole `8192 * 24` compact rows and refuse one
/// token more, because the check is per launch, not per lane group.
#[test]
fn an_8192_token_plane_fits_the_piped_width_and_a_4096_plane_does_not() {
    let piped_tokens = 8192;
    let piped_rows = piped_tokens * DSV41_HEADS;
    assert_eq!(piped_rows, 196_608);

    let geometry = small_geometry(DSV41_HEADS, piped_rows);
    assert_eq!(
        geometry
            .rows_for_tokens(piped_tokens)
            .expect("piped launch fits"),
        piped_rows
    );
    assert!(geometry.rows_for_tokens(piped_tokens + 1).is_err());

    // The shipped 4,096-token plane must refuse the same launch before a
    // worker is armed: one 8,192-row gather does not fit a 4,096-token
    // plane.
    let current = small_geometry(DSV41_HEADS, DSV41_ROWS);
    let error = current
        .rows_for_tokens(piped_tokens)
        .expect_err("the 4,096-token plane refuses the piped launch");
    let message = format!("{error:#}");
    assert!(message.contains("196608"), "{message}");
    assert!(message.contains("4096"), "{message}");
}

fn frames(
    geometry: &MailboxGeometry,
) -> (
    [std::sync::atomic::AtomicU32; STAGING_FRAMES],
    [Vec<u8>; STAGING_FRAMES],
) {
    (
        std::array::from_fn(|_| std::sync::atomic::AtomicU32::new(0)),
        std::array::from_fn(|_| vec![0xAAu8; geometry.staging_bytes]),
    )
}

/// The worker's owned pointers for one synthetic ring/frames harness.
#[allow(clippy::type_complexity)]
fn setup_frames(
    layer: u32,
    geometry: MailboxGeometry,
    ring: &mut [i64],
    rows: usize,
    flags: &mut [std::sync::atomic::AtomicU32; STAGING_FRAMES],
    staging: &mut [Vec<u8>; STAGING_FRAMES],
) -> (
    WorkerSetup,
    Arc<AtomicU64>,
    Arc<ErrorSlots>,
    Arc<[Stats; STAGING_FRAMES]>,
) {
    let ring_consumed = Arc::new(AtomicU64::new(0));
    let error = Arc::new(ErrorSlots::new());
    let stats: Arc<[Stats; STAGING_FRAMES]> = Arc::new(std::array::from_fn(|_| Stats::default()));
    let setup = WorkerSetup {
        layer,
        geometry,
        ring: ring.as_mut_ptr() as usize,
        // SAFETY: `ring` is a `Vec<i64>` of `rows + 1` initialized elements,
        // so `add(rows)` addresses its last element; the vector lives in the
        // test's `Rank` for the worker's whole life.
        ring_flag: unsafe { ring.as_mut_ptr().add(rows) } as usize,
        staging_flag: [
            (&mut flags[0] as *mut std::sync::atomic::AtomicU32) as usize,
            (&mut flags[1] as *mut std::sync::atomic::AtomicU32) as usize,
        ],
        staging: Arc::new([
            AtomicUsize::new(staging[0].as_mut_ptr() as usize),
            AtomicUsize::new(staging[1].as_mut_ptr() as usize),
        ]),
        ring_consumed: Arc::clone(&ring_consumed),
        error: Arc::clone(&error),
        stats: Arc::clone(&stats),
        prefetch: vec![0u8; geometry.staging_bytes],
        gather: Arc::default(),
        shared: None,
        ring_timeout: MAILBOX_TIMEOUT,
        expire_ring_generation: None,
    };
    (setup, ring_consumed, error, stats)
}

/// Records the transfer-stream call order instead of issuing CUDA work.
#[derive(Default)]
struct RecordingTransfer {
    calls: std::cell::RefCell<Vec<&'static str>>,
    fail_staging: bool,
}

impl FrameTransfer for RecordingTransfer {
    fn wait_consumer(&self, _event: u64) -> Result<()> {
        self.calls.borrow_mut().push("consumer");
        Ok(())
    }

    fn wait_staging(&self, _addr: u64, _generation: u32) -> Result<()> {
        self.calls.borrow_mut().push("staging");
        anyhow::ensure!(!self.fail_staging, "staging wait failed");
        Ok(())
    }

    fn upload(&self, _dst: u64, _src: *const u8, bytes: usize, what: &'static str) -> Result<()> {
        assert!(bytes > 0, "a zero-byte upload is not enqueued");
        self.calls.borrow_mut().push(what);
        Ok(())
    }

    fn record_ready(&self) -> Result<()> {
        self.calls.borrow_mut().push("ready");
        Ok(())
    }
}

#[test]
fn failed_staging_wait_never_dispatches_and_closed_worker_releases_wait() {
    let job = || Job {
        sequence: 11,
        rows: 1,
        generation: 7,
        frame: 0,
        cancel_generation: 0,
        ids: None,
        prefetch: None,
        coalesce: CoalesceHint::Auto,
    };
    let flag = AtomicU32::new(0);
    let (tx, rx) = job_channel(1);
    let rejected = RecordingTransfer {
        fail_staging: true,
        ..Default::default()
    };
    assert!(dispatch_staging_job(&rejected, Some(9), 42, &flag, &tx, job()).is_err());
    drop(tx);
    assert!(
        rx.recv().is_none(),
        "a worker could write an unfenced frame"
    );
    assert_eq!(flag.load(Ordering::Acquire), 7);

    let flag = AtomicU32::new(0);
    let (tx, rx) = job_channel(1);
    drop(rx);
    let transfer = RecordingTransfer::default();
    assert!(dispatch_staging_job(&transfer, Some(9), 42, &flag, &tx, job()).is_err());
    assert_eq!(*transfer.calls.borrow(), ["consumer", "staging"]);
    assert_eq!(flag.load(Ordering::Acquire), 7, "abort must not hang");
}

#[test]
fn pageable_prefetch_copy_fences_write_combined_staging_before_htod() {
    // Two heads, 4-byte weight/scale rows, 16/16/15-row weight/scale/ring
    // capacities -> 15 compact rows in a 120-byte staging plane.
    let geometry = MailboxGeometry::checked(2, 4, 4, 64, 64, 0, 0, 0, 16).unwrap();
    let src: Vec<u8> = (0..geometry.staging_bytes)
        .map(|i| (i as u8).wrapping_mul(7).wrapping_add(3))
        .collect();
    let mut dst = vec![0xA5u8; geometry.staging_bytes];

    WC_FENCE_CALLS.with(|calls| calls.set(0));
    // SAFETY: both buffers hold `geometry.staging_bytes`, and the source
    // and destination row spans fit `geometry.row_capacity` (15 rows).
    unsafe {
        copy_prefetch_rows_to_staging(&geometry, src.as_ptr(), dst.as_mut_ptr(), 1, 4, 3);
    }
    assert_eq!(
        WC_FENCE_CALLS.with(|calls| calls.get()),
        1,
        "copying into the write-combined staging plane must fence before HtoD"
    );

    let weight_src = geometry.weight_bytes(1);
    let weight_dst = geometry.weight_bytes(4);
    let weight_len = geometry.weight_bytes(3);
    let scale_src = geometry.scale_offset + geometry.scale_bytes(1);
    let scale_dst = geometry.scale_offset + geometry.scale_bytes(4);
    let scale_len = geometry.scale_bytes(3);
    assert_eq!(
        &dst[weight_dst..weight_dst + weight_len],
        &src[weight_src..weight_src + weight_len]
    );
    assert_eq!(
        &dst[scale_dst..scale_dst + scale_len],
        &src[scale_src..scale_src + scale_len]
    );
    assert!(dst[..weight_dst].iter().all(|&b| b == 0xA5));
    assert!(dst[weight_dst + weight_len..scale_dst]
        .iter()
        .all(|&b| b == 0xA5));
    assert!(dst[scale_dst + scale_len..].iter().all(|&b| b == 0xA5));
}

/// The race the two host frames did not close: a successor's HtoD must be
/// ordered after the previous graph's consumer-completed event. The
/// enqueue order is the safety property, so it is pinned without CUDA.
#[test]
fn a_successor_copy_waits_for_the_previous_consumer_event_before_the_htod() {
    let geometry = small_geometry(4, 8);
    let frame = vec![0u8; geometry.staging_bytes];
    let transfer = RecordingTransfer::default();
    enqueue_frame_copy(
        &transfer,
        0x1000,
        7,
        Some(0x9000),
        &geometry,
        frame.as_ptr(),
        3,
        true,
    )
    .expect("enqueue");
    assert_eq!(
        *transfer.calls.borrow(),
        ["consumer", "staging", "weight", "scale", "ready"],
        "the consumer wait precedes both HtoD copies"
    );

    // The first launch has no previous consumer and keeps the old chain.
    let first = RecordingTransfer::default();
    enqueue_frame_copy(&first, 0x1000, 7, None, &geometry, frame.as_ptr(), 3, true)
        .expect("first enqueue");
    assert_eq!(
        *first.calls.borrow(),
        ["staging", "weight", "scale", "ready"]
    );

    // The deferred form's frame was filled on the serving thread, so it
    // queues no staging wait; the consumer edge still comes first.
    let deferred = RecordingTransfer::default();
    enqueue_frame_copy(
        &deferred,
        0x1000,
        7,
        Some(0x9000),
        &geometry,
        frame.as_ptr(),
        3,
        false,
    )
    .expect("deferred enqueue");
    assert_eq!(
        *deferred.calls.borrow(),
        ["consumer", "weight", "scale", "ready"],
        "a deferred frame waits for the previous consumer but not for a worker"
    );
}

/// A launch with no live rows records the readiness event without a copy,
/// but still waits for the previous consumer: the zero-row launch must not
/// race the previous graph either.
#[test]
fn a_zero_row_launch_still_waits_for_the_previous_consumer() {
    // dpx3 prefill128 binds the shared 4,096-position packed-token buffer.
    // An idle EP participant still launches it, but consumes none of its rows.
    let (dir, plan) = rank_plan(2);
    let geometry = MailboxGeometry::resolve(&dir, &plan, &table(1)).expect("shared layer 1");
    assert_eq!(geometry.rows_for_tokens(4096).unwrap(), 98_304);
    let live_rows = geometry
        .rows_for_tokens(0)
        .expect("Engram layer 1 live prefix");
    let frame = vec![0u8; geometry.staging_bytes];
    let transfer = RecordingTransfer::default();
    enqueue_frame_copy(
        &transfer,
        0x1000,
        7,
        Some(0x9000),
        &geometry,
        frame.as_ptr(),
        live_rows,
        true,
    )
    .expect("enqueue");
    assert_eq!(*transfer.calls.borrow(), ["consumer", "staging", "ready"]);
}

/// Records fused `upload_pair` calls to verify `enqueue_frame_copy` submits
/// one combined weight+scale transfer in the exact consumer -> staging ->
/// upload_pair -> ready order with matching pointers, byte counts and offset.
#[derive(Default)]
struct PairRecordingTransfer {
    calls: std::cell::RefCell<Vec<&'static str>>,
    pairs: std::cell::RefCell<Vec<(u64, usize, usize, u64, usize, usize, usize)>>,
}

impl FrameTransfer for PairRecordingTransfer {
    fn wait_consumer(&self, _event: u64) -> Result<()> {
        self.calls.borrow_mut().push("consumer");
        Ok(())
    }

    fn wait_staging(&self, _addr: u64, _generation: u32) -> Result<()> {
        self.calls.borrow_mut().push("staging");
        Ok(())
    }

    fn upload(&self, _dst: u64, _src: *const u8, _bytes: usize, _what: &'static str) -> Result<()> {
        panic!("PairRecordingTransfer expects fused upload_pair, not separate upload");
    }

    fn upload_pair(
        &self,
        weight_dst: u64,
        weight_src: *const u8,
        weight_bytes: usize,
        scale_dst: u64,
        scale_src: *const u8,
        scale_bytes: usize,
        scale_offset: usize,
    ) -> Result<()> {
        self.calls.borrow_mut().push("pair");
        self.pairs.borrow_mut().push((
            weight_dst,
            weight_src as usize,
            weight_bytes,
            scale_dst,
            scale_src as usize,
            scale_bytes,
            scale_offset,
        ));
        Ok(())
    }

    fn record_ready(&self) -> Result<()> {
        self.calls.borrow_mut().push("ready");
        Ok(())
    }
}

#[test]
fn enqueue_frame_copy_dispatches_single_fused_pair_transfer_with_exact_geometry() {
    let geometry = small_geometry(4, 8);
    let frame = vec![0u8; geometry.staging_bytes];
    let transfer = PairRecordingTransfer::default();
    enqueue_frame_copy(
        &transfer,
        0x1000,
        7,
        Some(0x9000),
        &geometry,
        frame.as_ptr(),
        3,
        true,
    )
    .expect("fused enqueue");
    assert_eq!(
        *transfer.calls.borrow(),
        ["consumer", "staging", "pair", "ready"]
    );
    let pairs = transfer.pairs.borrow();
    assert_eq!(pairs.len(), 1);
    assert_eq!(
        pairs[0],
        (
            geometry.weight_va,
            frame.as_ptr() as usize,
            geometry.weight_bytes(3),
            geometry.scale_va,
            frame.as_ptr() as usize + geometry.scale_offset,
            geometry.scale_bytes(3),
            geometry.scale_offset,
        )
    );

    // Zero rows skips `upload_pair` while preserving wait/ready ordering.
    let empty = PairRecordingTransfer::default();
    enqueue_frame_copy(
        &empty,
        0x1000,
        7,
        Some(0x9000),
        &geometry,
        frame.as_ptr(),
        0,
        true,
    )
    .expect("zero-row enqueue");
    assert_eq!(*empty.calls.borrow(), ["consumer", "staging", "ready"]);
    assert!(empty.pairs.borrow().is_empty());
}

/// A launch guard owns exactly one of `finish` and `abort`: after its
/// ticket was finished, dropping the guard must not abort the next
/// request's still-armed ticket; when its ticket is still armed, drop must
/// abort it.
#[test]
fn a_launch_guard_finishes_or_aborts_exactly_once() {
    let mut delivery = MailboxDelivery::empty_for_test();
    let first = delivery.arm_for_test("first");
    let second = delivery.arm_for_test("second");
    assert_eq!(delivery.pending_graph_for_test().as_deref(), Some("first"));

    delivery.finish().expect("first finishes");
    drop(first);
    assert_eq!(
        delivery.pending_graph_for_test().as_deref(),
        Some("second"),
        "a finished launch's guard does not abort its successor"
    );

    drop(second);
    assert_eq!(
        delivery.pending_graph_for_test(),
        None,
        "an abandoned launch's guard clears the armed ticket"
    );
}

/// A 51-token prompt in the 4,096-token mailbox uploads its live prefix,
/// not the chunk: 1,224 rows/table, 323,136 B/table, 646,272 B both. The
/// capacity still validates against the signed bound.
#[test]
fn a_short_prefill_uploads_only_its_live_prefix() {
    let (dir, plan) = rank_plan(0);
    let geometry = MailboxGeometry::resolve(&dir, &plan, &table(1)).expect("geometry");
    let rows = geometry.rows_for_tokens(51).expect("51 live tokens fit");
    assert_eq!(rows, 51 * DSV41_HEADS);
    assert_eq!(geometry.weight_bytes(rows), 313_344);
    assert_eq!(geometry.scale_bytes(rows), 9_792);
    assert_eq!(
        geometry.weight_bytes(rows) + geometry.scale_bytes(rows),
        323_136
    );
    assert_eq!(2 * (313_344 + 9_792), 646_272);
    // The capacity check still uses the graph's packed extent.
    assert_eq!(
        geometry.rows_for_tokens(DSV41_TOKENS).expect("capacity"),
        DSV41_ROWS
    );
    assert!(geometry.rows_for_tokens(DSV41_TOKENS + 1).is_err());
}

/// The worker copies all 24 rows of every token it is told to deliver, not
/// position 0's share. A decode launch's whole cohort is one job: the 32
/// lanes' rows arrive in one gather, not one job per lane.
#[test]
fn a_32_token_decode_job_delivers_every_positions_rows() {
    let heads = 24;
    let tokens = 32;
    let rows = tokens * heads;
    let geometry = small_geometry(heads, rows);
    let source_rows = 800;
    let weights = plane(source_rows, 8);
    let scales = plane(source_rows, 2);
    let source = ember_core::engram::RowSource::ram(
        1,
        source_rows as u64,
        8,
        2,
        weights.clone(),
        scales.clone(),
    )
    .expect("source");
    // Distinct rows per (position, head): row = 1 + packed index.
    let ids: Vec<i64> = (0..rows).map(|index| 1 + index as i64).collect();
    let reference_weights = reference_rows(&weights, 8, &ids);
    let reference_scales = reference_rows(&scales, 2, &ids);

    let mut ring = vec![0i64; rows + 1];
    ring[..rows].copy_from_slice(&ids);
    let (mut flags, mut staging) = frames(&geometry);
    let (setup, consumed, error, _stats) =
        setup_frames(1, geometry, &mut ring, rows, &mut flags, &mut staging);
    let ring_flag = setup.ring_flag as *mut i64;
    let mut worker = FixtureWorker::new(source, setup);
    worker.send(Job {
        sequence: 7,
        rows,
        generation: 1,
        frame: 0,

        cancel_generation: 0,
        ids: None,
        prefetch: None,
        coalesce: CoalesceHint::Auto,
    });
    // The worker has received the job; publish its device sequence.
    // SAFETY: `setup.ring_flag` is `&ring[rows]` of the live `Vec<i64>`
    // above, and the worker only reads that word atomically.
    unsafe { AtomicI64::from_ptr(ring_flag) }.store(7, Ordering::Release);
    worker.finish();
    assert_eq!(flags[0].load(Ordering::Acquire), 1);
    assert_eq!(consumed.load(Ordering::Acquire), 1);
    assert!(error.peek(0).is_none());
    assert_eq!(
        &staging[0][..geometry.weight_bytes(rows)],
        reference_weights.as_slice()
    );
    assert_eq!(
        &staging[0][geometry.scale_offset..geometry.scale_offset + geometry.scale_bytes(rows)],
        reference_scales.as_slice()
    );
    assert_eq!(reference_weights.len(), rows * 8);
    assert_eq!(reference_scales.len(), rows * 2);
}

/// A piped prefill launch stages 8,192 prompt tokens as one job and one
/// mailbox generation. The two 4,096-row lane groups share that gather, so
/// the frame must hold all `8192 * 24` compact rows before the successor's
/// `wait_for_ring_consumed` edge can clear the shared sequence word.
#[test]
fn an_8192_token_job_gathers_every_compact_row() {
    let heads = DSV41_HEADS;
    let tokens = 8192;
    let rows = tokens * heads;
    assert_eq!(rows, 196_608);
    let geometry = small_geometry(heads, rows);
    // The source is the plane itself: every compact row exists exactly
    // once, and a source shorter than the gather would fail the job.
    let weights = plane(rows, 8);
    let scales = plane(rows, 2);
    let source =
        ember_core::engram::RowSource::ram(1, rows as u64, 8, 2, weights.clone(), scales.clone())
            .expect("source");
    // Reversed ids name every compact row exactly once, so a gather that
    // ignored the ring and copied the plane in order cannot pass.
    let ids: Vec<i64> = (0..rows).map(|index| (rows - 1 - index) as i64).collect();
    let reference_weights = reference_rows(&weights, 8, &ids);
    let reference_scales = reference_rows(&scales, 2, &ids);

    let mut ring = vec![0i64; rows + 1];
    ring[..rows].copy_from_slice(&ids);
    let (mut flags, mut staging) = frames(&geometry);
    let (setup, consumed, error, _stats) =
        setup_frames(1, geometry, &mut ring, rows, &mut flags, &mut staging);
    let ring_flag = setup.ring_flag as *mut i64;
    let mut worker = FixtureWorker::new(source, setup);
    worker.send(Job {
        sequence: 7,
        rows,
        generation: 1,
        frame: 0,

        cancel_generation: 0,
        ids: None,
        prefetch: None,
        coalesce: CoalesceHint::Auto,
    });
    // The worker has received the job; publish its device sequence.
    // SAFETY: `setup.ring_flag` is `&ring[rows]` of the live `Vec<i64>`
    // above, and the worker only reads that word atomically.
    unsafe { AtomicI64::from_ptr(ring_flag) }.store(7, Ordering::Release);
    worker.finish();
    assert_eq!(flags[0].load(Ordering::Acquire), 1);
    assert_eq!(consumed.load(Ordering::Acquire), 1);
    assert!(error.peek(0).is_none());
    assert_eq!(
        &staging[0][..geometry.weight_bytes(rows)],
        reference_weights.as_slice()
    );
    assert_eq!(
        &staging[0][geometry.scale_offset..geometry.scale_offset + geometry.scale_bytes(rows)],
        reference_scales.as_slice()
    );
    assert_eq!(reference_weights.len(), rows * 8);
    assert_eq!(reference_scales.len(), rows * 2);
}

// A second schedule oracle includes the other consumers, not just background
// progress: two 3-window joined lanes, a captured decode, alternating host
// frames, and one shared compact device plane per physical table. CUDA
// copy/readiness/consumer edges execute atomically at simulated launch.
#[test]
fn ef885_million_join_decode_consumers() {
    const N: usize = 3;
    fn bytes(req: usize, win: usize, pos: usize, table: usize) -> (u32, u32) {
        let tag = (1 + pos + 4 * (win + 4 * (req + 4 * table))) as u32;
        (tag, tag ^ 0xe411_9abc)
    }
    let slot = [PrefetchSlot::new(0), PrefetchSlot::new(0)];
    let mut pref = [[(0, 0); N]; 2];
    let mut frames = [[[(0, 0); N]; 2]; 2];
    let mut compact = [[(0, 0); N]; 2];
    let mut state = 0x885c_d32a_66f8_123bu64;
    let mut rand = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let (mut deliveries, mut decodes, mut busy, mut cancelled, mut aborts, mut partial) =
        (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    for schedule in 0..1_000_000u64 {
        let mut next = [0, 0];
        let mut delivered = [0u8; 2];
        let mut owner: Option<(usize, usize, u64)> = None;
        let mut written = [false; 2];
        let mut turn = 0usize;
        let mut seq = schedule * 16;
        let mut decode_index = 0;
        while next != [3, 3] {
            let r = rand();
            let who = if next[0] == 3 {
                1
            } else if next[1] == 3 {
                0
            } else {
                (r & 1) as usize
            };
            let win = next[who];
            if owner.is_none() {
                seq += 1;
                for s in &slot {
                    assert!(s.arm(seq));
                }
                owner = Some((who, win, seq));
                written = [false; 2];
            }
            let (req, w, stamp) = owner.unwrap();
            let extent = if w == 2 { 1 } else { N };
            let mut fill = |t: usize| {
                if !written[t] {
                    for (p, cell) in pref[t][..extent].iter_mut().enumerate() {
                        *cell = bytes(req, w, p, t);
                    }
                    slot[t].publish(PrearmDone {
                        generation: stamp,
                        rows: extent,
                        failure: None,
                        gather_ns: 0,
                        gather_start_ns: 0,
                        gather_end_ns: 0,
                    });
                    written[t] = true;
                }
            };
            if r & 2 != 0 {
                fill(0);
            }
            if r & 4 != 0 {
                fill(1);
            }
            // Cancel/abort may follow an early completion on just one table.
            if r % 97 == 0 || r % 41 == 0 {
                for s in &slot {
                    s.abandon(stamp);
                }
                owner = None;
                if r % 97 == 0 {
                    aborts += 1;
                    break;
                }
                cancelled += 1;
                next[req] = 3;
                continue;
            }
            let decode = (r >> 4) % 5 == 0;
            let (consumer, cwin, rows) = if decode {
                (2, decode_index % 4, 1)
            } else {
                (who, win, if win == 2 { 1 } else { N })
            };
            let use_pref = !decode && who == req;
            if use_pref {
                fill(0);
                fill(1);
            } else if !decode {
                busy += 1;
                for s in &slot {
                    assert!(!s.arm(stamp + 1));
                }
            }
            let frame = turn % 2;
            for t in 0..2 {
                if use_pref {
                    assert_eq!(slot[t].wait(stamp).unwrap().rows, rows);
                    frames[t][frame][..rows].copy_from_slice(&pref[t][..rows]);
                } else {
                    // Captured mailbox publication for this consumer. Frame
                    // and compact plane may change while `pref` stays armed.
                    for (p, cell) in frames[t][frame][..rows].iter_mut().enumerate() {
                        *cell = bytes(consumer, cwin, p, t);
                    }
                }
                compact[t][..rows].copy_from_slice(&frames[t][frame][..rows]);
                for (p, cell) in compact[t][..rows].iter().enumerate() {
                    assert_eq!(*cell, bytes(consumer, cwin, p, t),
                        "schedule={schedule} turn={turn} consumer={consumer} window={cwin} row={p} table={t}");
                }
            }
            turn += 1;
            if decode {
                decode_index += 1;
                decodes += 1;
                continue;
            }
            if use_pref {
                owner = None;
            }
            assert_eq!(
                delivered[who] & (1 << win),
                0,
                "duplicate schedule={schedule} lane={who} window={win}"
            );
            delivered[who] |= 1 << win;
            next[who] += 1;
            deliveries += 1;
            if rows < N {
                partial += 1;
            }
        }
        assert!(slot.iter().all(|s| !s.is_armed()));
    }
    eprintln!("join-model seed=0x885cd32a66f8123b schedules=1000000 deliveries={deliveries} decodes={decodes} busy_fallbacks={busy} cancellations={cancelled} terminal_aborts={aborts} partial_windows={partial}");
}

#[test]
fn ef885_window_ids_vs_pinned_graph_equation() {
    let mut catalog = lookahead_catalog();
    let mut other = catalog.tables[0].clone();
    other.layer = 14;
    other.hash.multipliers = vec![5, 9, 13, 17];
    catalog.tables.push(other);
    let mut prompt: Vec<u32> = (0..16_389).map(|i| (i * 23 % 64) as u32).collect();
    for pos in [0, 8191, 8193, 16384] {
        prompt[pos] = 64;
    }
    let mut text = 0;
    let mut image = 0;
    for t in &catalog.tables {
        let mut history = [2i64; 3];
        for (start, end) in [(0, 8192), (8192, 16384), (16384, 16389)] {
            let actual = host_prefill_rows(&catalog, t, &prompt, start, end).unwrap();
            // CPU scalar transcription of pinned flashinfer's _compress +
            // _hash. Carry committed history between launches, rather than
            // recomputing a slice of the prompt via Ember's own hasher.
            for (idx, &raw) in prompt[start..end].iter().enumerate() {
                let current = catalog
                    .token_map
                    .get(raw as usize)
                    .map(|&v| i64::from(v))
                    .unwrap_or(-1);
                for head in 0..24 {
                    let mut blocked = false;
                    let mut mixed = 0u64;
                    for (lag, v) in [current, history[2], history[1], history[0]]
                        .into_iter()
                        .take(2 + head / 8)
                        .enumerate()
                    {
                        blocked |= v == -1;
                        let v = if blocked {
                            catalog.token_map[2] as u64
                        } else {
                            v as u64
                        };
                        mixed ^= v * t.hash.multipliers[lag];
                    }
                    let graph = (t.hash.offsets[head] + mixed % t.hash.primes[head]) as i64;
                    let host = actual[idx * 24 + head];
                    if current >= 0 {
                        assert_eq!(
                            host,
                            graph,
                            "text pos {} layer {} head {head}",
                            start + idx,
                            t.layer
                        );
                        text += 1;
                    } else {
                        assert_eq!(host, -1);
                        assert!(graph >= 0);
                        if image == 0 {
                            eprintln!(
                                "first OOV pos={} layer={} head={head} host={host} graph={graph}",
                                start + idx,
                                t.layer
                            );
                        }
                        image += 1;
                    }
                }
                history = [history[1], history[2], current];
            }
        }
    }
    assert_eq!(text, (prompt.len() - 4) * 48);
    assert_eq!(image, 4 * 48);
    eprintln!("text head IDs equal={text}; live OOV head IDs different={image}");
}

#[test]
fn ef885_real_mailbox_interleaves_two_joins_and_decode() {
    let mut catalog = lookahead_catalog();
    let mut other = catalog.tables[0].clone();
    other.layer = 14;
    other.hash.multipliers = vec![5, 9, 13, 17];
    catalog.tables.push(other);
    // Table-specific, disjoint head buckets; independent consumer expectation
    // uses the whole prompt. An out-of-map position must zero both planes.
    for table in &mut catalog.tables {
        table.hash.primes.fill(61);
        table.hash.offsets = (0..24).map(|h| 61 * h).collect();
        table.rows = 24 * 61;
        table.selected.rows = table.rows;
    }
    let oracle = |table: &EngramTable, prompt: &[u32], pos: usize, head: usize| {
        if prompt[pos] >= 64 {
            return -1;
        }
        let mut value = 0u64;
        let mut blocked = false;
        for shift in 0..(2 + head / 8) {
            let raw = pos.checked_sub(shift).map(|i| prompt[i]).unwrap_or(64);
            blocked |= raw >= 64;
            value ^= u64::from(if blocked { 2 } else { raw }) * table.hash.multipliers[shift];
        }
        (head as u64 * 61 + value % 61) as i64
    };
    const H: usize = 24;
    const N: usize = 4 * H;
    let a = [3, 15, 19, 22, 73, 34, 61];
    let b = [19, 11, 26, 29, 7, 54, 22, 33];
    let decode = [4, 9, 13, 26, 17];
    for table in &catalog.tables {
        let g = small_geometry(H, N);
        let label = |row: usize| table.layer as u16 * 2048 + row as u16 + 1;
        let weights = (0..table.rows as usize)
            .flat_map(|row| (0x0fed_cbaa_0000_0000u64 | u64::from(label(row))).to_le_bytes())
            .collect();
        let scales = (0..table.rows as usize)
            .flat_map(|row| label(row).to_le_bytes())
            .collect();
        let mut source =
            ember_core::engram::RowSource::ram(table.layer, table.rows, 8, 2, weights, scales)
                .unwrap();
        let mut ring = vec![0i64; N + 1];
        let (mut flags, mut staging) = frames(&g);
        let (mut setup, consumed, _, _) =
            setup_frames(table.layer, g, &mut ring, N, &mut flags, &mut staging);
        let slot = Arc::new(PrefetchSlot::new(setup.prefetch.as_ptr() as usize));
        let cancel = AtomicU64::new(0);
        let check = |buf: &[u8], prompt: &[u32], start: usize, end: usize| {
            for pos in start..end {
                for head in 0..H {
                    let i = (pos - start) * H + head;
                    let row = oracle(table, prompt, pos, head);
                    let (w, s) = if row < 0 {
                        (0, 0)
                    } else {
                        let s = label(row as usize);
                        (0x0fed_cbaa_0000_0000 | u64::from(s), s)
                    };
                    assert_eq!(
                        &buf[i * 8..i * 8 + 8],
                        &w.to_le_bytes(),
                        "weight L{} pos={pos} h={head}",
                        table.layer
                    );
                    let k = g.scale_offset + i * 2;
                    assert_eq!(
                        &buf[k..k + 2],
                        &s.to_le_bytes(),
                        "scale L{} pos={pos} h={head}",
                        table.layer
                    );
                }
            }
        };
        for (window, (start, end)) in [(0, 4), (4, 7)].into_iter().enumerate() {
            let stamp = window as u64 + 1;
            assert!(slot.arm(stamp));
            let ids = host_prefill_rows(&catalog, table, &a, start, end).unwrap();
            process_job(
                &mut source,
                &mut setup,
                &Job {
                    generation: 0,
                    sequence: 0,
                    rows: ids.len(),
                    frame: 0,

                    cancel_generation: 0,
                    ids: Some(JobIds::Ready(ids)),
                    prefetch: Some(PrefetchJob {
                        generation: stamp,
                        slot: Arc::clone(&slot),
                    }),
                    coalesce: CoalesceHint::Auto,
                },
                &cancel,
            )
            .unwrap();
            // B's join cannot acquire A's finished-but-unconsumed slot;
            // B and decode therefore both publish their own mailbox rows.
            assert!(!slot.arm(100 + stamp));
            for (frame, (prompt, from, to)) in
                [(&b[..], window * 4, window * 4 + 4), (&decode[..], 4, 5)]
                    .into_iter()
                    .enumerate()
            {
                let count = (to - from) * H;
                for (i, cell) in ring[..count].iter_mut().enumerate() {
                    *cell = oracle(table, prompt, from + i / H, i % H);
                }
                ring[N] = 1; // Publish identical sequence, different IDs.
                let generation = (1 + window * 2 + frame) as u32;
                process_job(
                    &mut source,
                    &mut setup,
                    &Job {
                        generation,
                        sequence: 1,
                        rows: count,
                        frame,
                        cancel_generation: 0,
                        ids: None,
                        prefetch: None,
                        coalesce: CoalesceHint::Auto,
                    },
                    &cancel,
                )
                .unwrap();
                assert_eq!(consumed.load(Ordering::Acquire), u64::from(generation));
                check(&staging[frame], prompt, from, to);
                ring[N] = 0;
            }
            let done = slot.wait(stamp).unwrap();
            assert!(done.failure.is_none());
            assert_eq!(done.rows, (end - start) * H);
            check(&setup.prefetch, &a, start, end);
        }
    }
}

/// A deferred host prefetch fills the slot's buffer, publishes its timing
/// and touches no device-visible word: the staging flag stays clear and
/// the ring-consumed publication stays zero. That is what makes it safe
/// across the decode launches a chunk-stepped join interleaves.
#[test]
fn a_host_prefetch_job_fills_its_slot_without_touching_the_device() {
    let heads = 24;
    let tokens = 8;
    let rows = tokens * heads;
    let geometry = small_geometry(heads, rows);
    let source_rows = 800;
    let weights = plane(source_rows, 8);
    let scales = plane(source_rows, 2);
    let source = ember_core::engram::RowSource::ram(
        1,
        source_rows as u64,
        8,
        2,
        weights.clone(),
        scales.clone(),
    )
    .expect("source");
    let ids: Vec<i64> = (0..rows).map(|index| 1 + index as i64).collect();
    let reference_weights = reference_rows(&weights, 8, &ids);
    let reference_scales = reference_rows(&scales, 2, &ids);
    let mut ring = vec![0i64; rows + 1];
    let (mut flags, mut staging) = frames(&geometry);
    let (setup, consumed, error, _stats) =
        setup_frames(1, geometry, &mut ring, rows, &mut flags, &mut staging);
    let slot_generation = 11;
    let buffer_ptr = setup.prefetch.as_ptr();
    let slot = Arc::new(PrefetchSlot::new(buffer_ptr as usize));
    assert!(slot.arm(slot_generation), "an idle slot arms");
    assert!(
        !slot.arm(slot_generation + 1),
        "a slot with a gather in flight must refuse a second arm"
    );
    let mut worker = FixtureWorker::new(source, setup);
    worker.send(Job {
        sequence: 0,
        rows,
        generation: 0,
        frame: 0,

        cancel_generation: 0,
        ids: Some(JobIds::Ready(ids)),
        prefetch: Some(PrefetchJob {
            slot: Arc::clone(&slot),
            generation: slot_generation,
        }),
        coalesce: CoalesceHint::Auto,
    });
    let done = slot.wait(slot_generation).expect("the gather completes");
    assert!(done.failure.is_none(), "{:?}", done.failure);
    assert_eq!(done.rows, rows);
    assert!(
        done.gather_end_ns >= done.gather_start_ns,
        "the completion carries its host interval"
    );
    // SAFETY: the worker owns `setup.prefetch` until the join below and has
    // finished writing it (`wait` returned this generation's completion).
    let buffer = unsafe { std::slice::from_raw_parts(buffer_ptr, geometry.staging_bytes) };
    assert_eq!(
        &buffer[..geometry.weight_bytes(rows)],
        reference_weights.as_slice()
    );
    assert_eq!(
        &buffer[geometry.scale_offset..geometry.scale_offset + geometry.scale_bytes(rows)],
        reference_scales.as_slice()
    );
    assert_eq!(flags[0].load(Ordering::Acquire), 0, "no staging flag");
    assert_eq!(consumed.load(Ordering::Acquire), 0, "no ring publication");
    assert!(error.peek(0).is_none());
    worker.finish();
}

/// An abandoned arm's late completion is discarded: the next lane's arm
/// must not read the previous lane's rows, and a waiter for the abandoned
/// stamp must fail instead of hanging.
#[test]
fn an_abandoned_prefetch_discards_its_completion() {
    let slot = PrefetchSlot::new(0);
    assert!(slot.arm(5));
    slot.abandon(5);
    slot.publish(PrearmDone {
        generation: 5,
        rows: 1,
        failure: None,
        gather_ns: 1,
        gather_start_ns: 1,
        gather_end_ns: 2,
    });
    assert!(
        slot.wait(5).is_err(),
        "an abandoned generation must not be delivered"
    );
    assert!(slot.arm(6), "the slot is free after an abandonment");
    assert!(slot.is_armed());
}

/// Every successful deferred window owns two vectors and one slot ref per
/// table. The old success path forgot the whole pending and leaked both
/// windows' vectors; this runs the real completion 1,000 times and counts
/// the live slot allocations back to their baseline each time.
#[cfg(not(feature = "cuda"))]
#[test]
fn a_thousand_completed_prefetch_windows_release_their_pending_allocations() {
    fn table(layer: u32) -> (MailboxTable, Arc<PrefetchSlot>, Vec<u8>) {
        let geometry = small_geometry(1, 1);
        let mut buffer = vec![0u8; geometry.staging_bytes];
        let slot = Arc::new(PrefetchSlot::new(buffer.as_mut_ptr() as usize));
        let staging: [ember_cuda::Pinned; STAGING_FRAMES] = std::array::from_fn(|_| {
            ember_cuda::Pinned::new(geometry.staging_bytes).expect("staging plane")
        });
        let staging_ptrs = Arc::new([
            AtomicUsize::new(staging[0].as_ptr() as usize),
            AtomicUsize::new(staging[1].as_ptr() as usize),
        ]);
        let prefetch_cancel = Arc::clone(&slot.cancel);
        let table = MailboxTable {
            layer,
            geometry,
            ring: 0,
            stream: 0,
            event: 0,
            staging_flag: std::array::from_fn(|_| {
                ember_cuda::Pinned::new_mapped(4).expect("staging flag")
            }),
            staging_flag_dev: [0; STAGING_FRAMES],
            staging,
            staging_ptrs,
            sender: None,
            worker: None,
            prefetch_sender: None,
            prefetch_worker: None,
            cancel_generation: Arc::new(AtomicU64::new(0)),
            prefetch_cancel,
            error: Arc::new(ErrorSlots::new()),
            stats: Arc::new(std::array::from_fn(|_| Stats::default())),
            ring_consumed: Arc::new(AtomicU64::new(0)),
            prefetch_pool: vec![PrefetchBuffer {
                slot: Arc::clone(&slot),
                backing: PrefetchBacking::External,
            }],
            prefetch_max_slots: 1,
        };
        (table, slot, buffer)
    }

    let mut delivery = MailboxDelivery::empty_for_test();
    let mut buffers = Vec::new();
    let mut slots = Vec::new();
    for layer in 1..=2 {
        let (table, slot, buffer) = table(layer);
        buffers.push(buffer);
        slots.push(slot);
        delivery.tables.push(table);
    }
    let baseline: Vec<usize> = slots.iter().map(Arc::strong_count).collect();
    for window in 0..1_000u64 {
        let generation = window + 1;
        for slot in &slots {
            assert!(slot.arm(generation), "window {window} arm");
        }
        let pending = PendingPrefetch {
            generation,
            tokens: 1,
            live_tokens: 1,
            rows: vec![1; slots.len()],
            tables: slots
                .iter()
                .enumerate()
                .map(|(index, slot)| (index as u32 + 1, 0, Arc::clone(slot)))
                .collect(),
            window: None,
            cp_shard: None,
            consumed_tokens: 0,
            settled: false,
        };
        for slot in &slots {
            slot.publish(PrearmDone {
                generation,
                rows: 1,
                failure: None,
                gather_ns: 1,
                gather_start_ns: 1,
                gather_end_ns: 2,
            });
        }
        let mut enqueued = 0;
        delivery
            .complete_prefetch_with(
                "prefill",
                1,
                pending,
                |_table, _generation, _frame, _consumer, rows| {
                    assert_eq!(rows, 1);
                    enqueued += 1;
                    Ok(())
                },
            )
            .expect("completion");
        assert_eq!(enqueued, slots.len());
        // The caller's `finish` consumes the ticket; the test does not
        // launch a graph, so clear the arm it leaves here.
        delivery.state.borrow_mut().tickets.clear();
        for (index, slot) in slots.iter().enumerate() {
            assert_eq!(
                Arc::strong_count(slot),
                baseline[index],
                "window {window} retained layer {index}'s pending slot ref"
            );
        }
    }
    drop(buffers);
}

/// A lookahead job carries its own row ids. It must not wait for the
/// graph's mailbox publication, and it must still publish the generation
/// word the next mailbox launch's `begin` clears the ring after.
#[test]
fn a_host_lookahead_job_never_waits_for_the_mailbox() {
    let heads = 24;
    let tokens = 4;
    let rows = tokens * heads;
    let geometry = small_geometry(heads, rows);
    let source_rows = 800;
    let weights = plane(source_rows, 8);
    let scales = plane(source_rows, 2);
    let source = ember_core::engram::RowSource::ram(
        1,
        source_rows as u64,
        8,
        2,
        weights.clone(),
        scales.clone(),
    )
    .expect("source");
    let ids: Vec<i64> = (0..rows).map(|index| 1 + index as i64).collect();
    let reference_weights = reference_rows(&weights, 8, &ids);
    let reference_scales = reference_rows(&scales, 2, &ids);

    // Deliberately leave the ring sequence at zero: a host job does not
    // read it, so the worker must release the staging flag anyway.
    let mut ring = vec![0i64; rows + 1];
    let (mut flags, mut staging) = frames(&geometry);
    let (setup, consumed, error, _stats) =
        setup_frames(1, geometry, &mut ring, rows, &mut flags, &mut staging);
    let mut worker = FixtureWorker::new(source, setup);
    worker.send(Job {
        sequence: 7,
        rows,
        generation: 1,
        frame: 0,

        cancel_generation: 0,
        ids: Some(JobIds::Ready(ids)),
        prefetch: None,
        coalesce: CoalesceHint::Auto,
    });
    worker.finish();
    assert_eq!(flags[0].load(Ordering::Acquire), 1);
    // Host-hashed lookahead never reads or clears the device ring, so it leaves
    // `ring_consumed` untouched for any preceding captured launch.
    assert_eq!(consumed.load(Ordering::Acquire), 0);
    assert!(error.peek(0).is_none());
    assert_eq!(
        &staging[0][..geometry.weight_bytes(rows)],
        reference_weights.as_slice()
    );
    assert_eq!(
        &staging[0][geometry.scale_offset..geometry.scale_offset + geometry.scale_bytes(rows)],
        reference_scales.as_slice()
    );
}

/// A padded cover launch (`decode16` for five live rows) hashes all 16
/// positions, but this launch consumes only the five-position live prefix.
/// The worker gathers `5 x heads` rows and never writes the dead tail:
/// positions 5..16 keep whatever the frame held (the harness's 0xAA shows
/// the bytes are untouched), and their `-1` hashes / `clear_tail` rule make
/// the lookup mask them. In production that tail may hold a wider earlier
/// launch's stale rows.
#[test]
fn a_padded_cover_job_uploads_only_the_live_prefix_and_leaves_the_dead_tail() {
    let heads = 24;
    let width = 16;
    let live = 5;
    let capacity_rows = width * heads;
    let rows = live * heads;
    let geometry = small_geometry(heads, capacity_rows);
    assert_eq!(
        geometry
            .rows_for_tokens(width)
            .expect("the launched width fits"),
        capacity_rows,
        "the capacity check is the graph's hash extent"
    );
    assert_eq!(
        geometry.rows_for_tokens(live).expect("live rows fit"),
        rows,
        "the upload is the live prefix x heads"
    );
    assert_eq!(geometry.weight_bytes(rows), 960);
    assert_eq!(geometry.scale_bytes(rows), 240);

    let source_rows = 400;
    let weights = plane(source_rows, 8);
    let scales = plane(source_rows, 2);
    let source = ember_core::engram::RowSource::ram(
        1,
        source_rows as u64,
        8,
        2,
        weights.clone(),
        scales.clone(),
    )
    .expect("source");
    let ids: Vec<i64> = (0..capacity_rows)
        .map(|index| if index < rows { 1 + index as i64 } else { -1 })
        .collect();
    let reference_weights = reference_rows(&weights, 8, &ids[..rows]);
    let reference_scales = reference_rows(&scales, 2, &ids[..rows]);

    let mut ring = vec![0i64; capacity_rows + 1];
    ring[..capacity_rows].copy_from_slice(&ids);
    let (mut flags, mut staging) = frames(&geometry);
    let (setup, _consumed, error, _stats) = setup_frames(
        1,
        geometry,
        &mut ring,
        capacity_rows,
        &mut flags,
        &mut staging,
    );
    let ring_flag = setup.ring_flag as *mut i64;
    let mut worker = FixtureWorker::new(source, setup);
    worker.send(Job {
        sequence: 7,
        rows,
        generation: 1,
        frame: 0,

        cancel_generation: 0,
        ids: None,
        prefetch: None,
        coalesce: CoalesceHint::Auto,
    });
    // SAFETY: `setup.ring_flag` is `&ring[rows]` of the live `Vec<i64>`
    // above, and the worker only reads that word atomically.
    unsafe { AtomicI64::from_ptr(ring_flag) }.store(7, Ordering::Release);
    worker.finish();
    assert_eq!(flags[0].load(Ordering::Acquire), 1);
    assert!(error.peek(0).is_none());
    assert_eq!(
        &staging[0][..geometry.weight_bytes(rows)],
        reference_weights.as_slice()
    );
    assert_eq!(
        &staging[0][geometry.scale_offset..geometry.scale_offset + geometry.scale_bytes(rows)],
        reference_scales.as_slice()
    );
    // The dead tail is not this launch's upload: the harness pattern shows
    // the bytes are untouched. In production it may hold a wider earlier
    // launch's stale rows, which the package's -1/clear_tail rule masks.
    assert!(staging[0][rows * 8..capacity_rows * 8]
        .iter()
        .all(|byte| *byte == 0xAA));
    assert!(staging[0]
        [geometry.scale_offset + rows * 2..geometry.scale_offset + capacity_rows * 2]
        .iter()
        .all(|byte| *byte == 0xAA));
}

/// Two frames are what compose with the dense successor: a second job may
/// be armed and delivered before the first `finish`. Each job fills its
/// own frame and publishes its own staging flag; the ring word is consumed
/// in launch order.
#[test]
fn two_frames_deliver_a_successor_before_the_first_finish() {
    let heads = 4;
    let tokens = 2;
    let rows = tokens * heads;
    let geometry = small_geometry(heads, tokens * heads);
    let source_rows = 64;
    let weights = plane(source_rows, 8);
    let scales = plane(source_rows, 2);
    let source = ember_core::engram::RowSource::ram(
        1,
        source_rows as u64,
        8,
        2,
        weights.clone(),
        scales.clone(),
    )
    .expect("source");
    // The first launch's ids then the second launch's ids share one ring.
    let ids: Vec<i64> = (0..rows as i64).map(|index| 1 + index).collect();
    let ids2: Vec<i64> = (0..rows as i64)
        .map(|index| 1 + index + rows as i64)
        .collect();
    let mut ring = vec![0i64; rows * 2 + 1];
    ring[..rows].copy_from_slice(&ids);
    ring[rows..rows * 2].copy_from_slice(&ids2);
    let (mut flags, mut staging) = frames(&geometry);
    let (setup, consumed, error, _stats) =
        setup_frames(1, geometry, &mut ring, rows, &mut flags, &mut staging);
    let ring_flag = setup.ring_flag as *mut i64;
    let mut worker = FixtureWorker::new(source, setup);
    worker.send(Job {
        sequence: 3,
        rows,
        generation: 1,
        frame: 0,

        cancel_generation: 0,
        ids: None,
        prefetch: None,
        coalesce: CoalesceHint::Auto,
    });
    // SAFETY: `setup.ring_flag` is `&ring[rows]` of the live `Vec<i64>`
    // above; the worker reads that word atomically.
    unsafe { AtomicI64::from_ptr(ring_flag) }.store(3, Ordering::Release);
    // Receiving the successor acknowledges the completed first job. It
    // cannot read the new IDs until the producer publishes sequence 4.
    worker.send(Job {
        sequence: 4,
        rows,
        generation: 2,
        frame: 1,
        cancel_generation: 0,
        ids: None,
        prefetch: None,
        coalesce: CoalesceHint::Auto,
    });
    assert_eq!(flags[0].load(Ordering::Acquire), 1);
    assert_eq!(consumed.load(Ordering::Acquire), 1);
    // The caller may now clear the ring word, write the successor's ids at
    // the ring start (one launch's ids always start at 0) and publish.
    // SAFETY: `ring_flag` is the live ring's sequence word. The first
    // job has finished and the successor awaits sequence 4.
    unsafe { AtomicI64::from_ptr(ring_flag).store(0, Ordering::Release) };
    ring[..rows].copy_from_slice(&ids2);
    // SAFETY: `setup.ring_flag` is `&ring[rows]` of the live `Vec<i64>`
    // above; the worker reads that word atomically.
    unsafe { AtomicI64::from_ptr(ring_flag) }.store(4, Ordering::Release);
    worker.finish();
    assert_eq!(flags[1].load(Ordering::Acquire), 2);
    assert_eq!(consumed.load(Ordering::Acquire), 2);
    assert!(error.is_all_none());
    let want = reference_rows(&weights, 8, &ids);
    let want2 = reference_rows(&weights, 8, &ids2);
    assert_eq!(&staging[0][..geometry.weight_bytes(rows)], want.as_slice());
    assert_eq!(&staging[1][..geometry.weight_bytes(rows)], want2.as_slice());
}

fn reference_rows(plane: &[u8], row_bytes: usize, ids: &[i64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(ids.len() * row_bytes);
    for &id in ids {
        let row = if id < 0 { 0 } else { id as usize };
        out.extend_from_slice(&plane[row * row_bytes..(row + 1) * row_bytes]);
        if id < 0 {
            let start = out.len() - row_bytes;
            out[start..].fill(0);
        }
    }
    out
}

/// A gather error (a bad id is the I/O-error shape) releases the stream
/// with a typed failure and leaves no stale bytes.
#[test]
fn a_failed_gather_zeroes_the_plane_and_publishes_a_failure() {
    let heads = 4;
    let rows = 4 * heads;
    let geometry = small_geometry(heads, rows);
    let weights = plane(8, 8);
    let scales = plane(8, 2);
    let source = ember_core::engram::RowSource::ram(1, 8, 8, 2, weights, scales).expect("source");
    // 100 is outside the 8-row source: `stage_ids` must fail.
    let ids = vec![100i64; rows];
    let mut ring = vec![0i64; rows + 1];
    ring[..rows].copy_from_slice(&ids);
    let (mut flags, mut staging) = frames(&geometry);
    let (setup, consumed, error, _stats) =
        setup_frames(1, geometry, &mut ring, rows, &mut flags, &mut staging);
    let ring_flag = setup.ring_flag as *mut i64;
    let mut worker = FixtureWorker::new(source, setup);
    worker.send(Job {
        sequence: 9,
        rows,
        generation: 3,
        frame: 0,

        cancel_generation: 0,
        ids: None,
        prefetch: None,
        coalesce: CoalesceHint::Auto,
    });
    // SAFETY: `setup.ring_flag` is `&ring[rows]` of the live `Vec<i64>`
    // above; the worker reads that word atomically.
    unsafe { AtomicI64::from_ptr(ring_flag) }.store(9, Ordering::Release);
    worker.finish();
    assert_eq!(flags[0].load(Ordering::Acquire), 3);
    assert_eq!(consumed.load(Ordering::Acquire), 3);
    let recorded = error.peek(0).expect("typed failure recorded");
    assert!(matches!(recorded, Failure::Gather(_)));
    assert!(staging[0].iter().all(|byte| *byte == 0));
}

/// A panicking worker must still publish its generation and record a
/// failure; otherwise the graph waits on an event nobody will record.
#[test]
fn a_panicking_worker_releases_the_device_with_a_typed_failure() {
    let geometry = small_geometry(4, 8);
    let mut staging = vec![0xAAu8; geometry.staging_bytes];
    let mut flag = std::sync::atomic::AtomicU32::new(0);
    let ring_consumed = Arc::new(AtomicU64::new(0));
    let error = Arc::new(ErrorSlots::new());
    let setup = WorkerSetup {
        layer: 1,
        geometry,
        ring: 0x1000,
        ring_flag: 0x1008,
        staging_flag: [(&mut flag as *mut std::sync::atomic::AtomicU32) as usize, 0],
        staging: Arc::new([
            AtomicUsize::new(staging.as_mut_ptr() as usize),
            AtomicUsize::new(0),
        ]),
        ring_consumed: Arc::clone(&ring_consumed),
        error: Arc::clone(&error),
        stats: Arc::new(std::array::from_fn(|_| Stats::default())),
        prefetch: vec![0u8; geometry.staging_bytes],
        gather: Arc::default(),
        shared: None,
        ring_timeout: MAILBOX_TIMEOUT,
        expire_ring_generation: None,
    };
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        panic!("synthetic worker panic");
    }));
    if let Err(payload) = outcome {
        zero_staging(&setup.geometry, &setup.staging, 0, geometry.row_capacity);
        record_failure(
            &error,
            0,
            Failure::Panicked(panic_message(payload.as_ref())),
        );
        signal(setup.staging_flag[0], 4);
    }
    assert_eq!(flag.load(Ordering::Acquire), 4);
    assert!(staging.iter().all(|byte| *byte == 0));
    let recorded = error.peek(0).expect("failure");
    assert!(recorded.to_string().contains("panicked"));
}

/// Failures are per frame: an aborted launch's error cannot fail the
/// successor armed in the other frame.
#[test]
fn a_failed_frame_does_not_fail_its_successors_frame() {
    let error = ErrorSlots::new();
    record_failure(&error, 0, Failure::Cancelled);
    assert_eq!(take_failure(&error, 1), None);
    assert_eq!(take_failure(&error, 0), Some(Failure::Cancelled));
    assert_eq!(take_failure(&error, 0), None);
    // Clearing a populated slot suppresses a late error without touching its sibling.
    record_failure(&error, 0, Failure::Cancelled);
    record_failure(&error, 1, Failure::WorkerGone);
    error.clear(0);
    assert_eq!(take_failure(&error, 0), None);
    assert_eq!(take_failure(&error, 1), Some(Failure::WorkerGone));
    error.clear(1);
    assert!(error.is_all_none());
}

/// Four ranks, each with its own signed `host-0`/`host-1` rings: every
/// rank resolves its own ring, and no rank's flag releases another rank's
/// launch. The DSV41 package is not mounted in this cell, so each rank
/// view is built from the signed-directory shape with the 1 TiB host
/// stride `docs/350` records; `MailboxGeometry::resolve` receives only
/// this rank's `Directory`/`LoadPlan`, the same inputs `Session` gets from
/// `plan_rank`/`directory_for_rank`.
#[test]
fn four_ranks_deliver_independently_and_never_release_a_peers_launch() {
    let heads = 4;
    let tokens = 2;
    let rows = tokens * heads;
    let geometry = small_geometry(heads, rows);
    let mut resolutions = Vec::new();
    for rank in 0..4u64 {
        let (dir, plan) = rank_plan(rank);
        let layer_1 = MailboxGeometry::resolve(&dir, &plan, &table(1)).expect("layer 1");
        let layer_14 = MailboxGeometry::resolve(&dir, &plan, &table(14)).expect("layer 14");
        let host_base = 0xc000_0000_0000 + rank * 0x100_0000_0000;
        let ring_bytes = ((DSV41_ROWS + 1) * 8) as u64;
        let host_bytes = ring_bytes.div_ceil(4096) * 4096;
        let (device, offset) =
            ember_core::RequestFrame::address(&dir, "engram_1_requests").expect("ring buffer");
        assert_eq!(device, "host-0", "rank {rank} layer 1 ring allocation");
        let allocation = plan
            .allocations
            .iter()
            .find(|allocation| allocation.name == device)
            .expect("host-0 allocation");
        assert_eq!(
            allocation.va + offset,
            host_base,
            "rank {rank} resolves host-0 in its own plan"
        );
        assert_eq!(allocation.memory, Memory::MappedHost);
        assert_eq!(layer_1.ring_va, host_base, "rank {rank} host-0");
        assert_eq!(
            layer_14.ring_va,
            host_base + host_bytes,
            "rank {rank} host-1"
        );
        resolutions.push((layer_1.ring_va, layer_14.ring_va));
    }
    let mut distinct = std::collections::BTreeSet::new();
    for (rank, (ring_1, ring_14)) in resolutions.iter().enumerate() {
        assert_ne!(ring_1, ring_14, "rank {rank} tables must not share a ring");
        assert!(distinct.insert(*ring_1));
        assert!(distinct.insert(*ring_14));
    }
    assert_eq!(distinct.len(), 8, "four ranks x two tables are rank-local");

    // Four independent workers, one per rank, with distinct inputs. Only
    // rank 0's ring is published first.
    struct Rank {
        // Drop before every buffer it borrows, including on unwind.
        worker: FixtureWorker,
        flags: Box<[std::sync::atomic::AtomicU32; STAGING_FRAMES]>,
        staging: Box<[Vec<u8>; STAGING_FRAMES]>,
        _ring: Vec<i64>,
        ids: Vec<i64>,
        ring_flag: usize,
        weights: Vec<u8>,
        scales: Vec<u8>,
        error: Arc<ErrorSlots>,
    }
    let mut ranks = Vec::new();
    for rank in 0..4usize {
        let source_rows = 128;
        let weights = plane(source_rows, 8);
        let scales = plane(source_rows, 2);
        let source = ember_core::engram::RowSource::ram(
            rank as u32,
            source_rows as u64,
            8,
            2,
            weights.clone(),
            scales.clone(),
        )
        .expect("source");
        let ids: Vec<i64> = (0..rows)
            .map(|index| 1 + rank as i64 * 16 + index as i64)
            .collect();
        let mut ring = vec![0i64; rows + 1];
        ring[..rows].copy_from_slice(&ids);
        let mut flags: Box<[std::sync::atomic::AtomicU32; STAGING_FRAMES]> =
            Box::new(std::array::from_fn(|_| {
                std::sync::atomic::AtomicU32::new(0)
            }));
        let mut staging: Box<[Vec<u8>; STAGING_FRAMES]> =
            Box::new(std::array::from_fn(|_| vec![0u8; geometry.staging_bytes]));
        let (setup, _consumed, error, _stats) = setup_frames(
            rank as u32,
            geometry,
            &mut ring,
            rows,
            &mut flags,
            &mut staging,
        );
        let ring_flag = setup.ring_flag;
        let worker = FixtureWorker::new(source, setup);
        ranks.push(Rank {
            worker,
            flags,
            staging,
            _ring: ring,
            ids,
            ring_flag,
            weights,
            scales,
            error,
        });
    }
    // Arm every rank's launch.
    for (rank, slot) in ranks.iter().enumerate() {
        slot.worker.send(Job {
            sequence: 40 + rank as i64,
            rows,
            generation: 1,
            frame: 0,

            cancel_generation: 0,
            ids: None,
            prefetch: None,
            coalesce: CoalesceHint::Auto,
        });
    }
    // Publish only rank 0. Its flag must release; the other three must
    // stay unsignalled, so no rank's event can release a peer's launch.
    // SAFETY: rank 0's `setup.ring_flag` is `&ring[rows]` of that rank's
    // live `Vec<i64>`; only its worker reads the word.
    unsafe { AtomicI64::from_ptr(ranks[0].ring_flag as *mut i64) }.store(40, Ordering::Release);
    ranks[0].worker.finish();
    assert_eq!(ranks[0].flags[0].load(Ordering::Acquire), 1);
    for (rank, slot) in ranks.iter().enumerate().skip(1) {
        assert_eq!(
            slot.flags[0].load(Ordering::Acquire),
            0,
            "rank {rank}'s staging flag was released by rank 0's mailbox"
        );
    }
    // Publish the rest; every rank delivers its own rows.
    for (rank, slot) in ranks.iter().enumerate().skip(1) {
        // SAFETY: `slot.setup.ring_flag` is `&ring[rows]` of that rank's
        // live `Vec<i64>`; only its worker reads the word.
        unsafe { AtomicI64::from_ptr(slot.ring_flag as *mut i64) }
            .store(40 + rank as i64, Ordering::Release);
    }
    for slot in ranks.iter_mut().skip(1) {
        slot.worker.finish();
        assert_eq!(slot.flags[0].load(Ordering::Acquire), 1);
    }
    for slot in &ranks {
        let want_weights = reference_rows(&slot.weights, 8, &slot.ids);
        let want_scales = reference_rows(&slot.scales, 2, &slot.ids);
        assert_eq!(
            &slot.staging[0][..geometry.weight_bytes(rows)],
            want_weights
        );
        assert_eq!(
            &slot.staging[0]
                [geometry.scale_offset..geometry.scale_offset + geometry.scale_bytes(rows)],
            want_scales
        );
        assert!(slot.error.is_all_none());
    }
}

fn lookahead_catalog() -> EngramCatalog {
    let mut table = table(1);
    table.hash.multipliers = vec![1, 3, 7, 11];
    table.hash.primes = vec![101; DSV41_HEADS];
    table.hash.offsets = vec![0; DSV41_HEADS];
    table.selected.rows = 1000;
    table.rows = 1000;
    EngramCatalog {
        token_map: (0..64).collect(),
        pad_token_id: 2,
        compressed_vocabulary: 64,
        tables: vec![table],
    }
}

#[test]
fn the_prefill_lookahead_hashes_the_same_window_as_the_reference() {
    let catalog = lookahead_catalog();
    let table = &catalog.tables[0];
    let prompt = [4, 5, 6, 7, 8, 9, 10];
    let (start, end) = (5, 7);
    let context = start - ENGRAM_LOOKBACK;
    let whole: Vec<i64> = prompt[context..end].iter().map(|&t| i64::from(t)).collect();
    let expected = table
        .hasher(&catalog)
        .expect("host hasher")
        .row_ids(&whole)
        .expect("rows");
    let from = (start - context) * table.heads();
    let to = (end - context) * table.heads();
    let got = host_prefill_rows(&catalog, table, &prompt, start, end).expect("lookahead");
    let want: Vec<i64> = expected[from..to].iter().map(|&row| row as i64).collect();
    assert_eq!(got, want);
    assert_eq!(got.len(), (end - start) * table.heads());
}

/// Window 0 is the first whole prefill window: the admission prefetch
/// hashes it from token 0 with no look-back context, and it must name the
/// same rows the device `_hash` node produces for that packed window. This
/// is the 8,192-token piped width at the DSV41 head count, the shape the
/// tier's receipt measures.
#[test]
fn the_admission_prefetch_hashes_window_zero_like_the_reference() {
    let catalog = lookahead_catalog();
    let table = &catalog.tables[0];
    let prompt: Vec<u32> = (0..8192).map(|index| (index % 64) as u32).collect();
    let whole: Vec<i64> = prompt.iter().map(|&token| i64::from(token)).collect();
    let expected = table
        .hasher(&catalog)
        .expect("host hasher")
        .row_ids(&whole)
        .expect("rows");
    let got = host_prefill_rows(&catalog, table, &prompt, 0, prompt.len()).expect("window 0");
    let want: Vec<i64> = expected.iter().map(|&row| row as i64).collect();
    assert_eq!(got.len(), 8192 * table.heads());
    assert_eq!(got, want);
}

#[test]
fn a_dead_lookahead_position_is_zero_filled() {
    let catalog = lookahead_catalog();
    let table = &catalog.tables[0];
    let prompt = [4, 200, 6, 7];
    let got = host_prefill_rows(&catalog, table, &prompt, 1, 4).expect("lookahead");
    let heads = table.heads();
    assert_eq!(&got[..heads], vec![-1; heads]);
    assert_ne!(&got[heads..2 * heads], vec![-1; heads]);
}

#[test]
fn only_full_opens_the_row_sources() {
    assert!(boots_row_sources(EngramMode::Full));
    assert!(!boots_row_sources(EngramMode::Skip));
}

#[test]
fn full_is_the_default_and_skip_is_the_labelled_nonconformant_arm() {
    assert_eq!(EngramMode::default(), EngramMode::Full);
    assert!(EngramMode::Full.full());
    assert!(!EngramMode::Full.skip());
    assert!(EngramMode::Full.conformant());
    assert_eq!(EngramMode::Full.as_str(), "full");
    assert!(EngramMode::Full.receipt().contains("official model"));
    assert!(EngramMode::Skip.skip());
    assert!(!EngramMode::Skip.full());
    assert!(!EngramMode::Skip.conformant());
    assert_eq!(EngramMode::Skip.as_str(), "skip");
    assert!(EngramMode::Skip.receipt().contains("NON-CONFORMANT"));
}

/// The arm a rung's tail always takes: a whole ladder stages the successor's
/// frame and queues its HtoD early; a chunk-stepped continuous join
/// interleaves decode steps between rungs, so it only gathers the rows
/// into the host buffer and copies them at the rung's own launch.
#[test]
fn the_arm_form_follows_the_ladder_shape() {
    assert_eq!(prefill_lookahead_arm(true), PrefillLookahead::Staged);
    assert_eq!(prefill_lookahead_arm(false), PrefillLookahead::Deferred);
}

/// The stop's join must set the disposition every worker reads before it
/// drops its table's `RowSource`.
///
/// Without the store the workers take the normal close and unmap their
/// 183.11 GiB of weight planes inside `join_at_stop`, which is the #608
/// receipt's 4.8-9.8 s between the rank STOP lines and `Exit.` (#601
/// follow-up). The mapping needs a device-free witness, so the store is
/// asserted here and the unmapped/leaked plane in
/// `a_stop_join_leaks_the_row_source_mapping`.
#[test]
fn the_stop_join_sets_the_row_source_disposition() {
    let mut delivery = MailboxDelivery::empty_for_test();
    assert!(!delivery.leak_row_sources.load(Ordering::Acquire));
    delivery.join_at_stop();
    assert!(
        delivery.leak_row_sources.load(Ordering::Acquire),
        "a stop's join must tell every mailbox worker to leak its row source: \
         the process is about to _exit(0), and the unmap of the Engram weight plane \
         is seconds of the stop's own path"
    );
}

/// A stop's join must leave the row source's weight-plane mapping in the
/// process; a normal close must unmap it.
///
/// `worker_loop` owns its table's `RowSource`, whose `weights` backing is a
/// real `mmap` of the engine plane: dropping the source runs
/// `MappedPlane::drop` -> `munmap` (#601 follow-up). A joined stop worker
/// therefore used to pay that unmap before `[  STOP  ] Exit.`; the receipt
/// that named the cost saw the mailbox workers in `__vm_munmap` at the
/// join, and the four rank threads waited 4.8 s (`--mtp`) and 9.8 s
/// (dense) for it. `/proc/self/maps` is the witness: the mapping is a real
/// mapping of the temp file, so its line exists exactly while it is live.
#[test]
fn a_stop_join_leaks_the_row_source_mapping() {
    let (stopped, stopped_path) = mapped_source("stop");
    assert!(
        mapped_file_present(&stopped_path),
        "a mapped RowSource must map its plane file"
    );
    run_worker_once(stopped, true);
    assert!(
        mapped_file_present(&stopped_path),
        "a stop's join must forget the row source instead of unmapping its plane: \
         the mapping is process state and _exit(0) reclaims it anyway"
    );

    // The control: the same source on a normal close is unmapped, so the
    // assertion above is about the disposition, not about /proc.
    let (closed, closed_path) = mapped_source("close");
    assert!(mapped_file_present(&closed_path));
    run_worker_once(closed, false);
    assert!(
        !mapped_file_present(&closed_path),
        "a normal close must drop the row source and unmap its plane"
    );

    let _ = std::fs::remove_file(&stopped_path);
    let _ = std::fs::remove_file(&closed_path);
}

/// Run one mailbox worker with no jobs and the given stop disposition.
///
/// The channel's sender is dropped before the call, so `recv` ends the
/// loop at once; no job means `setup`'s raw pointers are never read.
fn run_worker_once(source: ember_core::engram::RowSource, leak_row_source: bool) {
    let geometry = small_geometry(1, 4);
    let mut ring = vec![0i64; 1];
    let (mut flags, mut staging) = frames(&geometry);
    let (setup, _consumed, _error, _stats) =
        setup_frames(1, geometry, &mut ring, 0, &mut flags, &mut staging);
    let (sender, receiver) = job_channel(STAGING_FRAMES);
    drop(sender);
    worker_loop(
        source,
        setup,
        receiver,
        Arc::new(AtomicU64::new(0)),
        Arc::new(AtomicBool::new(leak_row_source)),
    );
}

/// A mapped `RowSource` over a small temp file, plus the path its mapping
/// shows in `/proc/self/maps`.
fn mapped_source(tag: &str) -> (ember_core::engram::RowSource, std::path::PathBuf) {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("system clock")
        .as_nanos();
    let path = std::env::temp_dir().join(format!(
        "ember-engram-stop-signal-{tag}-{}-{stamp}.bin",
        std::process::id()
    ));
    let rows = 4u64;
    // 8 KiB holds both planes: weights at 0 (4 x 8 B), scales on the next
    // page at 4096 (4 x 2 B).
    std::fs::write(&path, vec![0u8; 8 * 1024]).expect("temp plane file");
    let file = std::fs::File::open(&path).expect("open temp plane file");
    let source = ember_core::engram::RowSource::mapped(
        1,
        rows,
        8,
        2,
        PlaneRef {
            offset: 0,
            bytes: rows * 8,
        },
        PlaneRef {
            offset: 4096,
            bytes: rows * 2,
        },
        file,
    )
    .expect("mapped source");
    (source, path)
}

/// Whether `/proc/self/maps` still lists a mapping of `path`.
fn mapped_file_present(path: &std::path::Path) -> bool {
    let maps = std::fs::read_to_string("/proc/self/maps").expect("/proc/self/maps");
    maps.contains(path.to_str().expect("utf-8 temp path"))
}

#[test]
fn mailbox_ring_scratch_reuses_allocation_and_interns_ticket_graph() {
    let rows = 8usize;
    let geometry = MailboxGeometry {
        heads: 4,
        weight_row: 8,
        scale_row: 2,
        row_capacity: 16,
        ring_words: 17,
        staging_bytes: 16 * (8 + 2),
        scale_offset: 16 * 8,
        ring_va: 0,
        weight_va: 0,
        scale_va: 0,
    };
    let table_rows = 32usize;
    let weights: Vec<u8> = (0..table_rows)
        .flat_map(|r| (0x1000_0000_0000_0000u64 | r as u64).to_le_bytes())
        .collect();
    let scales: Vec<u8> = (0..table_rows)
        .flat_map(|r| (0x5000u16 | r as u16).to_le_bytes())
        .collect();
    let mut source = ember_core::engram::RowSource::ram(
        1,
        table_rows as u64,
        8,
        2,
        weights.clone(),
        scales.clone(),
    )
    .expect("ram source");

    let mut ring = vec![0i64; geometry.row_capacity + 1];
    let mut staging = [
        vec![0u8; geometry.staging_bytes],
        vec![0u8; geometry.staging_bytes],
    ];
    let flags = [AtomicU32::new(0), AtomicU32::new(0)];
    let ring_consumed = Arc::new(AtomicU64::new(0));
    let mut setup = WorkerSetup {
        layer: 1,
        geometry,
        ring: ring.as_ptr() as usize,
        ring_flag: (&ring[geometry.row_capacity] as *const i64) as usize,
        staging_flag: [
            (&flags[0] as *const AtomicU32) as usize,
            (&flags[1] as *const AtomicU32) as usize,
        ],
        staging: Arc::new([
            AtomicUsize::new(staging[0].as_mut_ptr() as usize),
            AtomicUsize::new(staging[1].as_mut_ptr() as usize),
        ]),
        ring_consumed: Arc::clone(&ring_consumed),
        error: Arc::new(ErrorSlots::new()),
        stats: Arc::new([Stats::default(), Stats::default()]),
        prefetch: Vec::new(),
        gather: Arc::new(EngramGatherCounters::default()),
        shared: None,
        ring_timeout: Duration::from_secs(1),
        expire_ring_generation: None,
    };
    let cancel = AtomicU64::new(0);
    let mut scratch: Vec<i64> = Vec::new();

    // Job 1: 8 captured ring ids including DEAD (-1).
    let ids1 = [3i64, -1, 7, 0, 15, 2, -1, 31];
    ring[..rows].copy_from_slice(&ids1);
    ring[geometry.row_capacity] = 10;
    process_job_with_scratch(
        &mut source,
        &mut setup,
        &Job {
            sequence: 10,
            rows,
            generation: 1,
            frame: 0,
            cancel_generation: 0,
            ids: None,
            prefetch: None,
            coalesce: CoalesceHint::Auto,
        },
        &cancel,
        &mut scratch,
    )
    .expect("job 1");
    let ptr_after_1 = scratch.as_ptr();
    let cap_after_1 = scratch.capacity();
    assert_eq!(ring_consumed.load(Ordering::Acquire), 1);
    assert_eq!(
        &staging[0][..geometry.weight_bytes(rows)],
        reference_rows(&weights, 8, &ids1)
    );
    assert_eq!(
        &staging[0][geometry.scale_offset..geometry.scale_offset + geometry.scale_bytes(rows)],
        reference_rows(&scales, 2, &ids1)
    );

    // Job 2: same row count must reuse `scratch` with zero reallocation.
    let ids2 = [11i64, 4, 22, 1, -1, 9, 14, 6];
    ring[..rows].copy_from_slice(&ids2);
    ring[geometry.row_capacity] = 11;
    process_job_with_scratch(
        &mut source,
        &mut setup,
        &Job {
            sequence: 11,
            rows,
            generation: 2,
            frame: 1,
            cancel_generation: 0,
            ids: None,
            prefetch: None,
            coalesce: CoalesceHint::Auto,
        },
        &cancel,
        &mut scratch,
    )
    .expect("job 2");
    assert_eq!(
        scratch.as_ptr(),
        ptr_after_1,
        "ring scratch reused in place"
    );
    assert_eq!(scratch.capacity(), cap_after_1);
    assert_eq!(ring_consumed.load(Ordering::Acquire), 2);
    assert_eq!(
        &staging[1][..geometry.weight_bytes(rows)],
        reference_rows(&weights, 8, &ids2)
    );
    assert_eq!(
        &staging[1][geometry.scale_offset..geometry.scale_offset + geometry.scale_bytes(rows)],
        reference_rows(&scales, 2, &ids2)
    );

    // Zero-row launch must succeed without reading `setup.ring`.
    ring[geometry.row_capacity] = 12;
    setup.ring = 0;
    process_job_with_scratch(
        &mut source,
        &mut setup,
        &Job {
            sequence: 12,
            rows: 0,
            generation: 3,
            frame: 0,
            cancel_generation: 0,
            ids: None,
            prefetch: None,
            coalesce: CoalesceHint::Auto,
        },
        &cancel,
        &mut scratch,
    )
    .expect("zero-row job");
    assert_eq!(ring_consumed.load(Ordering::Acquire), 3);

    // Oversized row count must fail before copying from `setup.ring`.
    ring[geometry.row_capacity] = 13;
    let err = process_job_with_scratch(
        &mut source,
        &mut setup,
        &Job {
            sequence: 13,
            rows: geometry.row_capacity + 1,
            generation: 4,
            frame: 0,
            cancel_generation: 0,
            ids: None,
            prefetch: None,
            coalesce: CoalesceHint::Auto,
        },
        &cancel,
        &mut scratch,
    )
    .expect_err("oversized row count must be refused");
    assert!(matches!(err, Failure::Gather(_)), "{err:?}");

    // `TicketState::intern_graph` shares the same `Arc<str>` across repeated
    // decode steps on the same graph name.
    let mut ts = TicketState::default();
    let g1 = ts.intern_graph("decode16");
    let g2 = ts.intern_graph("decode16");
    let g3 = ts.intern_graph("decode8");
    assert!(std::rc::Rc::ptr_eq(&g1, &g2));
    assert!(!std::rc::Rc::ptr_eq(&g1, &g3));
    assert_eq!(&*g3, "decode8");
}

#[test]
fn wait_predictor_tracks_rolling_min_and_separates_row_buckets() {
    let mut pred = WaitPredictor::default();
    assert!(pred.spin_window(768).is_none());

    // A single observation keeps the conservative 120 us lead.
    pred.record(768, 800_000);
    let (wake, end) = pred.spin_window(768).expect("warm decode bucket");
    assert_eq!(wake, Duration::from_micros(680));
    assert_eq!(end, wake + MIN_PREDICTED_SPIN);

    // Jitter in the same bucket widens the spin window without exceeding MAX_PREDICTED_SPIN.
    pred.record(768, 950_000);
    pred.record(768, 750_000);
    let (wake, end) = pred.spin_window(768).expect("jittered decode bucket");
    assert_eq!(wake, Duration::from_micros(630));
    assert!(end >= Duration::from_micros(950));
    assert!(end <= wake + MAX_PREDICTED_SPIN);

    // Prefill and C=1 decode buckets stay isolated from C=32 decode.
    assert!(pred.spin_window(24).is_none());
    assert!(pred.spin_window(98_304).is_none());
    pred.record(98_304, 50_000_000);
    let (prefill_wake, prefill_end) = pred.spin_window(98_304).expect("prefill bucket");
    assert_eq!(prefill_wake, Duration::from_micros(49_880));
    assert_eq!(prefill_end, prefill_wake + MIN_PREDICTED_SPIN);
    assert_eq!(pred.spin_window(768), Some((wake, end)));

    // Very short waits saturate wake_at to zero without underflow.
    pred.record(24, 40_000);
    let (short_wake, short_end) = pred.spin_window(24).expect("short bucket");
    assert_eq!(short_wake, Duration::ZERO);
    assert_eq!(short_end, MIN_PREDICTED_SPIN);

    // Rolling past WAIT_HISTORY evicts the stale fast floor when the regime shifts slower.
    for _ in 0..WAIT_HISTORY {
        pred.record(768, 2_000_000);
    }
    let (shifted_wake, shifted_end) = pred.spin_window(768).expect("shifted bucket");
    assert_eq!(shifted_wake, Duration::from_micros(1_960));
    assert_eq!(shifted_end, shifted_wake + MIN_PREDICTED_SPIN);
}

#[test]
fn engram_gather_counters_integer_buckets_match_f64_cumulative_bounds_and_roundtrip() {
    let counters = EngramGatherCounters::default();
    let mut ref_buckets = [0u64; ENGRAM_GATHER_BUCKETS.len()];
    let mut ref_count = 0u64;
    let mut ref_sum_ns = 0u64;
    let mut ref_max_ns = 0u64;
    let mut ref_rows = 0u64;
    let mut ref_faults = 0u64;

    // Test every exact nanosecond boundary (bound - 1, bound, bound + 1) plus 0 and > 5 s (+Inf).
    let mut samples = vec![0u64, 1, 6_000_000_000, u64::MAX / 4];
    for &b in &ENGRAM_GATHER_BUCKETS_NS {
        samples.push(b - 1);
        samples.push(b);
        samples.push(b + 1);
    }
    for (idx, &ns) in samples.iter().enumerate() {
        let rows = if idx % 3 == 0 {
            0
        } else {
            (idx as u64 + 1) * 24
        };
        let faults = if idx % 5 == 0 { 2 } else { 0 };
        counters.observe(ns, rows, faults);

        let secs = ns as f64 / 1e9;
        for (slot, &bound) in ref_buckets.iter_mut().zip(&ENGRAM_GATHER_BUCKETS) {
            if secs <= bound {
                *slot += 1;
            }
        }
        ref_count += 1;
        ref_sum_ns += ns;
        ref_max_ns = ref_max_ns.max(ns);
        ref_rows += rows;
        ref_faults += faults;
    }

    let hist = counters.histogram();
    assert_eq!(hist.buckets, ref_buckets);
    assert_eq!(hist.count, ref_count);
    assert_eq!(hist.sum, ref_sum_ns as f64 / 1e9);
    assert_eq!(counters.max_seconds(), ref_max_ns as f64 / 1e9);
    assert_eq!(counters.rows(), ref_rows);
    assert_eq!(counters.major_faults(), ref_faults);

    // Snapshot/restore preserves exact histogram output across a reset.
    let saved = counters.snapshot();
    counters.observe(10_000, 48, 1);
    assert_eq!(counters.histogram().count, ref_count + 1);
    counters.restore(&saved);
    let restored = counters.histogram();
    assert_eq!(restored.buckets, ref_buckets);
    assert_eq!(restored.count, ref_count);
    assert_eq!(counters.rows(), ref_rows);
    assert_eq!(counters.major_faults(), ref_faults);
}

#[test]
fn engram_gather_registry_aggregates_ranks_deduplicates_arcs_and_saturates() {
    // Empty inputs omit the series altogether.
    let empty_registry = EngramGatherRegistry::default();
    assert!(EngramGatherCounters::aggregate(None, None).is_none());
    assert!(EngramGatherCounters::aggregate(None, Some(&empty_registry)).is_none());

    // Four distinct rank stores, with rank 0 registered twice and also passed
    // as `primary`, must never double-count rank 0.
    let ranks: Vec<Arc<EngramGatherCounters>> = (0..4)
        .map(|_| Arc::new(EngramGatherCounters::default()))
        .collect();
    let registry = EngramGatherRegistry::default();
    for r in &ranks {
        registry.register(Arc::clone(r));
    }
    registry.register(Arc::clone(&ranks[0]));

    ranks[0].observe(20_000, 48, 0); // <= 25 us
    ranks[1].observe(40_000, 96, 1); // <= 50 us
    ranks[2].observe(3_000_000, 144, 5); // <= 10 ms
    ranks[3].observe(6_000_000_000, 192, 11); // > 5 s (+Inf)

    let agg = EngramGatherCounters::aggregate(Some(&ranks[0]), Some(&registry))
        .expect("four registered rank stores aggregate");
    assert_eq!(agg.histogram.count, 4);
    assert_eq!(agg.histogram.buckets[0], 1); // le=0.000025
    assert_eq!(agg.histogram.buckets[1], 2); // le=0.00005
    assert_eq!(agg.histogram.buckets[6], 2); // le=0.0025
    assert_eq!(agg.histogram.buckets[7], 3); // le=0.01
    assert_eq!(agg.histogram.buckets[11], 3); // le=5
    assert_eq!(
        agg.histogram.sum,
        (20_000u64 + 40_000 + 3_000_000 + 6_000_000_000) as f64 / 1e9
    );
    assert_eq!(agg.max_seconds, 6.0);
    assert_eq!(agg.rows, 48 + 96 + 144 + 192);
    assert_eq!(agg.major_faults, 1 + 5 + 11);

    // Single-store aggregation matches single-rank direct readings byte-for-byte.
    let single = EngramGatherCounters::aggregate(Some(&ranks[2]), None).unwrap();
    assert_eq!(single.histogram.buckets, ranks[2].histogram().buckets);
    assert_eq!(single.histogram.count, ranks[2].histogram().count);
    assert_eq!(single.histogram.sum, ranks[2].histogram().sum);
    assert_eq!(single.max_seconds, ranks[2].max_seconds());
    assert_eq!(single.rows, ranks[2].rows());
    assert_eq!(single.major_faults, ranks[2].major_faults());

    // Saturating addition prevents wraparound across overflowing rank totals.
    let hi0 = Arc::new(EngramGatherCounters::default());
    let hi1 = Arc::new(EngramGatherCounters::default());
    hi0.rows.store(u64::MAX - 5, Ordering::Relaxed);
    hi1.rows.store(100, Ordering::Relaxed);
    hi0.major_faults.store(u64::MAX - 2, Ordering::Relaxed);
    hi1.major_faults.store(10, Ordering::Relaxed);
    let sat_reg = EngramGatherRegistry::default();
    sat_reg.register(Arc::clone(&hi0));
    sat_reg.register(Arc::clone(&hi1));
    let sat = EngramGatherCounters::aggregate(Some(&hi0), Some(&sat_reg)).unwrap();
    assert_eq!(sat.rows, u64::MAX);
    assert_eq!(sat.major_faults, u64::MAX);
}

#[test]
fn early_signal_publishes_staging_flag_and_graph_rows_cache_reuses_entries() {
    let delivery = MailboxDelivery::empty_for_test();
    assert_eq!(delivery.cached_graph_rows("decode1"), None);
    delivery.cache_graph_rows("decode1", 1);
    delivery.cache_graph_rows("speculative4x4", 16);
    assert_eq!(delivery.cached_graph_rows("decode1"), Some(1));
    assert_eq!(delivery.cached_graph_rows("speculative4x4"), Some(16));
    assert_eq!(delivery.cached_graph_rows("decode8"), None);

    // `process_job_with_state(..., signal_early = true)` signals staging_flag
    // directly on the non-prefetch, non-trace success path and updates counters.
    let geometry = small_geometry(4, 16);
    let weights: Vec<u8> = (0..32usize)
        .flat_map(|r| [(r as u8).wrapping_mul(7); 8])
        .collect();
    let scales: Vec<u8> = (0..32usize).flat_map(|r| [(r as u8) ^ 0x5A; 2]).collect();
    let mut source =
        ember_core::engram::RowSource::ram(1, 32, 8, 2, weights.clone(), scales.clone()).unwrap();
    let mut ring = vec![0i64; geometry.row_capacity + 1];
    let mut staging = [
        vec![0u8; geometry.staging_bytes],
        vec![0u8; geometry.staging_bytes],
    ];
    let flags = [AtomicU32::new(0), AtomicU32::new(0)];
    let ring_consumed = Arc::new(AtomicU64::new(0));
    let mut setup = WorkerSetup {
        layer: 1,
        geometry,
        ring: ring.as_ptr() as usize,
        ring_flag: (&ring[geometry.row_capacity] as *const i64) as usize,
        staging_flag: [
            (&flags[0] as *const AtomicU32) as usize,
            (&flags[1] as *const AtomicU32) as usize,
        ],
        staging: Arc::new([
            AtomicUsize::new(staging[0].as_mut_ptr() as usize),
            AtomicUsize::new(staging[1].as_mut_ptr() as usize),
        ]),
        ring_consumed: Arc::clone(&ring_consumed),
        error: Arc::new(ErrorSlots::new()),
        stats: Arc::new([Stats::default(), Stats::default()]),
        prefetch: Vec::new(),
        gather: Arc::new(EngramGatherCounters::default()),
        shared: None,
        ring_timeout: Duration::from_secs(1),
        expire_ring_generation: None,
    };
    let cancel = AtomicU64::new(0);
    let mut scratch = Vec::new();
    let mut predictor = WaitPredictor::default();
    let ids = [2i64, -1, 5, 9];
    ring[..4].copy_from_slice(&ids);
    ring[geometry.row_capacity] = 42;
    let signaled = process_job_with_state(
        &mut source,
        &mut setup,
        &Job {
            sequence: 42,
            rows: 4,
            generation: 7,
            frame: 0,
            cancel_generation: 0,
            ids: None,
            prefetch: None,
            coalesce: CoalesceHint::Auto,
        },
        &cancel,
        &mut scratch,
        &mut predictor,
        true,
    )
    .expect("early-signal job succeeds");
    assert_eq!(signaled, !trace_engram_enabled());
    if signaled {
        assert_eq!(flags[0].load(Ordering::Acquire), 7);
    }
    assert_eq!(ring_consumed.load(Ordering::Acquire), 7);
    assert_eq!(setup.gather.histogram().count, 1);
    assert_eq!(setup.gather.rows(), 4);
    assert_eq!(
        &staging[0][..geometry.weight_bytes(4)],
        reference_rows(&weights, 8, &ids)
    );
}

fn dummy_job(seq: i64) -> Job {
    Job {
        sequence: seq,
        rows: seq as usize,
        generation: seq as u32,
        frame: (seq as usize) & 1,
        cancel_generation: 0,
        ids: None,
        prefetch: None,
        coalesce: CoalesceHint::Auto,
    }
}

#[test]
fn spsc_job_channel_preserves_order_rendezvous_and_close_semantics() {
    // 1. Bounded SPSC ring (`STAGING_FRAMES`) burst + idle wakeups + drain on close.
    let (tx, rx) = job_channel(STAGING_FRAMES);
    let consumer = thread::spawn(move || {
        let mut got = Vec::with_capacity(4_000);
        while let Some(job) = rx.recv() {
            got.push(job.sequence);
            if job.sequence == 1_000 {
                // Force the producer to exercise backpressure while we pause.
                thread::sleep(Duration::from_millis(2));
            }
        }
        got
    });
    for seq in 1..=4_000i64 {
        if seq == 2_000 {
            // Force the consumer to park on its condvar, verifying zero lost wakes.
            thread::sleep(Duration::from_millis(2));
        }
        tx.send(dummy_job(seq)).expect("open channel accepts job");
    }
    drop(tx);
    let got = consumer.join().expect("consumer exited cleanly");
    assert_eq!(got.len(), 4_000);
    assert!(got.iter().copied().eq(1..=4_000i64));

    // 2. Capacity-0 rendezvous: `send` returns only after `recv` pops the item.
    let (tx0, rx0) = job_channel(0);
    let popped = Arc::new(AtomicBool::new(false));
    let popped_c = Arc::clone(&popped);
    let h = thread::spawn(move || {
        thread::sleep(Duration::from_millis(5));
        let job = rx0.recv().expect("rendezvous job");
        popped_c.store(true, Ordering::Release);
        job.sequence
    });
    tx0.send(dummy_job(77)).expect("rendezvous succeeds");
    assert!(popped.load(Ordering::Acquire) || h.join().unwrap() == 77);

    // 3. Dropped receiver refuses sends immediately.
    let (tx_dead, rx_dead) = job_channel(STAGING_FRAMES);
    drop(rx_dead);
    assert!(tx_dead.send(dummy_job(1)).is_err());
}

#[test]
fn job_receiver_spin_budget_stays_high_for_burst_and_drops_after_idle_park() {
    // An observed backlog behind the popped item keeps the active spin budget.
    let (tx, rx) = job_channel(STAGING_FRAMES);
    tx.send(dummy_job(1)).expect("first queued job");
    tx.send(dummy_job(2)).expect("backlog job");
    rx.recv_spin.set(WORKER_IDLE_RECV_SPINS);
    assert_eq!(rx.recv().expect("first pop").sequence, 1);
    assert_eq!(rx.recv_spin.get(), WORKER_RECV_SPINS);
    assert_eq!(rx.recv().expect("second pop").sequence, 2);

    // A receive that actually parks on an empty queue lowers the next empty
    // check's probe budget, so quiet inter-step gaps stop burning 1024 pauses.
    let (tx, rx) = job_channel(1);
    let consumer = thread::spawn(move || {
        let job = rx.recv().expect("woken job");
        assert_eq!(job.sequence, 7);
        rx
    });
    // Observe the flag under the park mutex: the consumer has released it
    // inside wait(), not merely announced its intention to park.
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let guard = tx.queue.park_mu.lock().unwrap();
        if tx.queue.consumer_parked.load(Ordering::Acquire) {
            break;
        }
        drop(guard);
        assert!(Instant::now() < deadline, "receiver never parked");
        thread::yield_now();
    }
    tx.send(dummy_job(7)).expect("wake parked receiver");
    let rx = consumer.join().expect("consumer joined");
    assert_eq!(rx.recv_spin.get(), WORKER_IDLE_RECV_SPINS);
    drop(tx);
}

#[test]
fn offloaded_hash_window_reuses_worker_scratch_and_matches_ready_ids() {
    assert_eq!(gather_workers_for_rows(6_144), GATHER_WORKERS);
    assert_eq!(gather_workers_for_rows(12_288), GATHER_WORKERS);
    assert_eq!(gather_workers_for_rows(16_384), PREFILL_GATHER_WORKERS);
    assert_eq!(gather_workers_for_rows(24_576), PREFILL_GATHER_WORKERS);

    let catalog = Arc::new(lookahead_catalog());
    let table = &catalog.tables[0];
    let compiled = Arc::new(table.compile_hasher(&catalog).expect("compile hasher"));
    assert!(compiled.is_infallible_window_hash(table));
    let prompt: Vec<u32> = vec![3, 1, 4, 1, 5, 999_999, 2, 6, 5, 3, 5, 8];

    // Verify zero-allocation scratch reuse across chunks including 3-token look-back.
    let mut scratch = Vec::with_capacity(prompt.len() * table.staged_heads());
    let initial_ptr = scratch.as_ptr();
    for (start, end) in [(0usize, 6usize), (4, 10), (7, 12)] {
        let context = start.saturating_sub(3);
        let shared: Arc<[u32]> = Arc::from(&prompt[context..end]);
        let expected_rows = (end - start) * table.staged_heads();
        let job_ids = JobIds::HashWindow(HashWindowJob {
            catalog: Arc::clone(&catalog),
            hasher: Arc::clone(&compiled),
            layer: table.layer,
            tokens: shared,
            start: start - context,
            end: end - context,
            expected_rows,
        });
        assert_eq!(job_ids.expected_len(), expected_rows);
        let got = resolve_job_ids(&job_ids, &mut scratch, expected_rows, table.layer)
            .expect("resolve offloaded window");
        let want = host_prefill_rows(&catalog, table, &prompt, start, end).expect("sync hash");
        assert_eq!(got, want.as_slice(), "window {start}..{end}");
        assert_eq!(scratch.as_ptr(), initial_ptr, "scratch must be reused");
    }

    // Verify end-to-end worker staging via `process_prefetch_job` matches `JobIds::Ready`.
    let start = 4usize;
    let end = 10usize;
    let context = start.saturating_sub(3);
    let rows = (end - start) * table.staged_heads();
    let sync_ids = host_prefill_rows(&catalog, table, &prompt, start, end).expect("sync hash");
    let max_row = sync_ids
        .iter()
        .copied()
        .filter(|&id| id >= 0)
        .max()
        .unwrap_or(0) as usize
        + 1;
    let weights = plane(max_row, 8);
    let scales = plane(max_row, 2);
    let mut source_offload = ember_core::engram::RowSource::ram(
        table.layer,
        max_row as u64,
        8,
        2,
        weights.clone(),
        scales.clone(),
    )
    .expect("offload source");
    let mut source_sync =
        ember_core::engram::RowSource::ram(table.layer, max_row as u64, 8, 2, weights, scales)
            .expect("sync source");
    let geometry = small_geometry(table.staged_heads(), rows);

    let slot_offload = Arc::new(PrefetchSlot::new(0));
    let slot_sync = Arc::new(PrefetchSlot::new(0));
    assert!(slot_offload.arm(1));
    assert!(slot_sync.arm(1));
    let mut setup_offload = PrefetchWorkerSetup {
        layer: table.layer,
        geometry,
        prefetch: vec![0u8; geometry.staging_bytes],
        gather: Arc::default(),
        shared: None,
        before_gather: None,
    };
    let mut setup_sync = PrefetchWorkerSetup {
        layer: table.layer,
        geometry,
        prefetch: vec![0u8; geometry.staging_bytes],
        gather: Arc::default(),
        shared: None,
        before_gather: None,
    };
    let job_offload = Job {
        sequence: 0,
        rows,
        generation: 0,
        frame: 0,
        cancel_generation: 0,
        ids: Some(JobIds::HashWindow(HashWindowJob {
            catalog: Arc::clone(&catalog),
            hasher: Arc::clone(&compiled),
            layer: table.layer,
            tokens: Arc::from(&prompt[context..end]),
            start: start - context,
            end: end - context,
            expected_rows: rows,
        })),
        prefetch: Some(PrefetchJob {
            slot: Arc::clone(&slot_offload),
            generation: 1,
        }),
        coalesce: CoalesceHint::Auto,
    };
    let job_sync = Job {
        sequence: 0,
        rows,
        generation: 0,
        frame: 0,
        cancel_generation: 0,
        ids: Some(JobIds::Ready(sync_ids)),
        prefetch: Some(PrefetchJob {
            slot: Arc::clone(&slot_sync),
            generation: 1,
        }),
        coalesce: CoalesceHint::Auto,
    };
    process_prefetch_job(
        &mut source_offload,
        &mut setup_offload,
        &job_offload,
        job_offload.prefetch.as_ref().unwrap(),
        &mut scratch,
    )
    .expect("offloaded prefetch job");
    process_prefetch_job(
        &mut source_sync,
        &mut setup_sync,
        &job_sync,
        job_sync.prefetch.as_ref().unwrap(),
        &mut Vec::new(),
    )
    .expect("sync prefetch job");
    assert_eq!(setup_offload.prefetch, setup_sync.prefetch);
}
