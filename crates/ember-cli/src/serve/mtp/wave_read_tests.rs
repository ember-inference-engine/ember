//! [`AheadSet::enqueue_spans`] driven by a recording [`AheadOps`]: the
//! readback-stream route's event order, coalesced Pass-0/Pass-1 batch
//! submissions, settled bytes and the #563 in-flight protocol around its waits.
use super::*;
use crate::session::readback::{
    enqueue_ahead_batch_with, settle_ahead_slot_at, AheadBatchSpec, PinnedD2hOps,
};

const SERVING: u64 = 0x5e;
const READBACK: u64 = 0x7b;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Call {
    EventCreate(u64),
    EventRecord {
        event: u64,
        stream: u64,
    },
    StreamWaitEvent {
        stream: u64,
        event: u64,
    },
    Batch {
        stream: u64,
        count: usize,
    },
    Copy {
        stream: u64,
        site: Site,
        src: u64,
        len: usize,
    },
}

/// Records every call and drives the production `enqueue_ahead_batch_with`
/// through [`PinnedD2hOps`], landing each copy from `device` into the shared
/// pinned slab while checking disjoint host offsets per batch submission.
#[derive(Default)]
struct Fake {
    calls: Vec<Call>,
    device: Vec<(u64, Vec<u8>)>,
    site_by_src: Vec<(u64, Site)>,
    next_event: u64,
    fail_on_batch: Option<usize>,
    batch_submissions: usize,
}

impl Fake {
    fn bytes(&self, src: u64) -> &[u8] {
        let (_, bytes) = self
            .device
            .iter()
            .find(|(at, _)| *at == src)
            .expect("a device span");
        bytes
    }

    fn site_for(&self, src: u64) -> Site {
        self.site_by_src
            .iter()
            .find(|(at, _)| *at == src)
            .map(|&(_, site)| site)
            .expect("registered site for device span")
    }

    fn copies(&self) -> Vec<Call> {
        self.calls
            .iter()
            .copied()
            .filter(|call| matches!(call, Call::Copy { .. }))
            .collect()
    }

    fn batches(&self) -> Vec<(u64, usize)> {
        self.calls
            .iter()
            .filter_map(|call| match *call {
                Call::Batch { stream, count } => Some((stream, count)),
                _ => None,
            })
            .collect()
    }

    fn count(&self, wanted: impl Fn(&Call) -> bool) -> usize {
        self.calls.iter().filter(|call| wanted(call)).count()
    }
}

impl PinnedD2hOps for Fake {
    fn copy_dtoh_async(&mut self, _stream: u64, _dst: &mut [u8], _src: u64) -> Result<()> {
        unreachable!("enqueue_ahead_batch_with submits through copy_dtoh_batch_async")
    }

    fn copy_dtoh_batch_async(
        &mut self,
        stream: u64,
        dst: &mut [u8],
        copies: &[(usize, u64, usize)],
    ) -> Result<()> {
        self.batch_submissions += 1;
        if self.fail_on_batch == Some(self.batch_submissions) {
            anyhow::bail!("injected batch submit failure #{}", self.batch_submissions);
        }
        self.calls.push(Call::Batch {
            stream,
            count: copies.len(),
        });
        // Every entry inside one `cuMemcpyBatchAsync_v2` call must target a
        // strictly disjoint host offset range.
        let mut ranges: Vec<(usize, usize)> = copies
            .iter()
            .map(|&(offset, _, len)| (offset, offset + len))
            .collect();
        ranges.sort_unstable();
        for pair in ranges.windows(2) {
            assert!(
                pair[0].1 <= pair[1].0,
                "overlapping host destinations in single D2H batch: {ranges:?}"
            );
        }
        for &(offset, src, len) in copies {
            let site = self.site_for(src);
            let bytes = self.bytes(src).to_vec();
            assert_eq!(bytes.len(), len);
            self.calls.push(Call::Copy {
                stream,
                site,
                src,
                len,
            });
            dst[offset..offset + len].copy_from_slice(&bytes);
        }
        Ok(())
    }

    fn event_record(&mut self, _event: u64, _stream: u64) -> Result<()> {
        unreachable!()
    }

    fn event_sync(&mut self, _event: u64) -> Result<()> {
        unreachable!()
    }

    fn stream_sync(&mut self, _stream: u64) -> Result<()> {
        unreachable!()
    }
}

impl AheadOps for Fake {
    type Token = Ahead;

    fn event_create(&mut self) -> Result<u64> {
        self.next_event += 1;
        let event = 0xe0 + self.next_event;
        self.calls.push(Call::EventCreate(event));
        Ok(event)
    }

    fn event_record(&mut self, event: u64, stream: u64) -> Result<()> {
        self.calls.push(Call::EventRecord { event, stream });
        Ok(())
    }

    fn stream_wait_event(&mut self, stream: u64, event: u64) -> Result<()> {
        self.calls.push(Call::StreamWaitEvent { stream, event });
        Ok(())
    }

    fn enqueue_ahead(
        &mut self,
        site: Site,
        stream: u64,
        arena: &mut Option<Pinned>,
        src: u64,
        len: usize,
    ) -> Result<Option<Ahead>> {
        let [ahead] = enqueue_ahead_batch_with(self, stream, arena, &[Some((site, src, len, 0))])?;
        Ok(ahead)
    }

    fn enqueue_ahead_batch<const N: usize>(
        &mut self,
        stream: u64,
        slab: &mut Option<Pinned>,
        specs: &[Option<AheadBatchSpec>; N],
    ) -> Result<[Option<Ahead>; N]> {
        enqueue_ahead_batch_with(self, stream, slab, specs)
    }
}

/// A wave reading every span: table frame, pending page, confidence and
/// survival frames, with distinct non-sentinel device bytes behind each.
fn wave() -> (Fake, AheadSpans) {
    let spans = AheadSpans {
        table: Some((Site::CompletionTable, 0x1000, 192)),
        table_min_bytes: 0,
        pending: Some((Site::PendingWords, 0x2000, 256)),
        pending_min_bytes: 0,
        confidence: Some((Site::FeedbackFrame, 0x3000, 96)),
        survival: Some((Site::FeedbackFrame, 0x4000, 128)),
    };
    let mut fake = Fake::default();
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    for (site, src, len) in [spans.table, spans.pending, spans.confidence, spans.survival]
        .into_iter()
        .flatten()
    {
        let bytes = (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (state >> 33) as u8
            })
            .collect();
        fake.device.push((src, bytes));
        fake.site_by_src.push((src, site));
    }
    (fake, spans)
}

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// Settle one taken read from its own copies inside the shared slab (a recopy
/// fails the test) and hash the accepted half.
fn settled(taken: Option<(Ahead, &mut Option<Pinned>)>) -> u64 {
    let (ahead, arena) = taken.expect("a read-ahead to take");
    let accepted = settle_ahead_slot_at(ahead.site(), arena, ahead.offset(), ahead.len(), |_| {
        anyhow::bail!("the enqueued copies did not settle")
    })
    .expect("settled from the enqueued copies");
    let arena = arena.as_ref().expect("the arena stays");
    fnv1a(&arena.as_slice()[accepted..accepted + ahead.len()])
}

fn hashes(set: &mut AheadSet<Ahead>) -> [u64; 4] {
    [
        settled(set.table()),
        settled(set.pending()),
        settled(set.confidence_ahead()),
        settled(set.survival_ahead()),
    ]
}

fn slab_ptr(set: &AheadSet<Ahead>) -> Option<*const u8> {
    set.slab.as_ref().map(Pinned::as_ptr)
}

const BEHIND: AheadRoute = AheadRoute::Behind {
    serving: SERVING,
    readback: READBACK,
};

#[test]
fn behind_records_then_waits_then_copies_on_readback() {
    let (mut fake, spans) = wave();
    let mut set = AheadSet::<Ahead>::default();
    set.enqueue_spans(&mut fake, BEHIND, spans).unwrap();
    let Call::EventCreate(event) = fake.calls[0] else {
        panic!("the event is created first: {:?}", fake.calls);
    };
    let record = fake
        .calls
        .iter()
        .position(|call| {
            *call
                == Call::EventRecord {
                    event,
                    stream: SERVING,
                }
        })
        .expect("the event is recorded on the serving stream");
    let wait = fake
        .calls
        .iter()
        .position(|call| {
            *call
                == Call::StreamWaitEvent {
                    stream: READBACK,
                    event,
                }
        })
        .expect("the readback stream waits the event");
    let first_batch = fake
        .calls
        .iter()
        .position(|call| matches!(call, Call::Batch { .. }))
        .expect("batches enqueued");
    assert!(record < wait && wait < first_batch, "{:?}", fake.calls);
    assert_eq!(
        fake.batches(),
        vec![(READBACK, 4), (READBACK, 3)],
        "Pass 0 coalesces all 4 first halves, Pass 1 coalesces the 3 Agree second halves"
    );
    let copies = fake.copies();
    assert_eq!(copies.len(), 7);
    for copy in copies {
        let Call::Copy { stream, .. } = copy else {
            unreachable!()
        };
        assert_eq!(stream, READBACK, "{copy:?}");
    }
    assert!(set.is_in_flight());
}

#[test]
fn behind_copies_as_many_as_the_serving_route_and_creates_one_event() {
    let (mut on_fake, spans) = wave();
    let (mut behind_fake, _) = wave();
    let mut on = AheadSet::<Ahead>::default();
    let mut behind = AheadSet::<Ahead>::default();
    let rounds = 12;
    for _ in 0..rounds {
        on.enqueue_spans(&mut on_fake, AheadRoute::On(SERVING), spans)
            .unwrap();
        on.passed(true);
        behind
            .enqueue_spans(&mut behind_fake, BEHIND, spans)
            .unwrap();
        let waited = behind.readback_wait(Ok(()), || Ok(()));
        behind.passed(waited.is_ok());
    }
    // Table frame (Landed) 1 + pending page (Agree) 2 + two feedback frames
    // (Agree) 2 each, per round, coalesced into 2 batches (4 + 3) on either route.
    let per_round = 1 + 2 + 2 + 2;
    let span = |call: &Call| match *call {
        Call::Copy { site, src, len, .. } => (site, src, len),
        _ => unreachable!(),
    };
    let on_copies: Vec<_> = on_fake.copies().iter().map(span).collect();
    let behind_copies: Vec<_> = behind_fake.copies().iter().map(span).collect();
    assert_eq!(on_copies.len(), per_round * rounds);
    assert_eq!(behind_copies, on_copies);
    assert_eq!(on_fake.batches().len(), 2 * rounds);
    assert_eq!(behind_fake.batches().len(), 2 * rounds);
    assert!(on_fake.copies().iter().all(|call| matches!(
        call,
        Call::Copy {
            stream: SERVING,
            ..
        }
    )));
    assert_eq!(
        on_fake.count(|call| !matches!(call, Call::Copy { .. } | Call::Batch { .. })),
        0
    );
    assert_eq!(
        behind_fake.count(|call| matches!(call, Call::EventCreate(_))),
        1
    );
    assert_eq!(
        behind_fake.count(|call| matches!(call, Call::EventRecord { .. })),
        rounds
    );
    assert_eq!(
        behind_fake.count(|call| matches!(call, Call::StreamWaitEvent { .. })),
        rounds
    );
}

#[test]
fn behind_settles_the_device_bytes_the_serving_route_settles() {
    let (mut on_fake, spans) = wave();
    let (mut behind_fake, _) = wave();
    let mut on = AheadSet::<Ahead>::default();
    let mut behind = AheadSet::<Ahead>::default();
    on.enqueue_spans(&mut on_fake, AheadRoute::On(SERVING), spans)
        .unwrap();
    on.passed(true);
    behind
        .enqueue_spans(&mut behind_fake, BEHIND, spans)
        .unwrap();
    let waited = behind.readback_wait(Ok(()), || Ok(()));
    behind.passed(waited.is_ok());
    let device = [spans.table, spans.pending, spans.confidence, spans.survival]
        .map(|span| fnv1a(behind_fake.bytes(span.expect("a span").1)));
    let from_behind = hashes(&mut behind);
    assert_eq!(from_behind, device);
    assert_eq!(from_behind, hashes(&mut on));
}

#[test]
fn failed_readback_wait_keeps_the_arenas_in_flight() {
    let (mut fake, spans) = wave();
    let mut set = AheadSet::<Ahead>::default();
    set.enqueue_spans(&mut fake, BEHIND, spans).unwrap();
    let slab = slab_ptr(&set);
    assert!(slab.is_some());
    let mut waited_readback = false;
    let waited = set.readback_wait(Ok(()), || {
        waited_readback = true;
        Err(anyhow::anyhow!("injected stream stall"))
    });
    assert!(waited_readback);
    set.passed(waited.is_ok());
    assert!(waited.is_err());
    assert!(set.is_in_flight());
    assert!(set.table().is_none());
    assert!(set.pending().is_none());
    assert!(set.confidence_ahead().is_none());
    assert!(set.survival_ahead().is_none());
    // The next round neither records, waits nor copies into the unproven
    // slab, and the slab is the same allocation.
    let calls = fake.calls.len();
    set.enqueue_spans(&mut fake, BEHIND, spans).unwrap();
    assert_eq!(fake.calls.len(), calls);
    assert_eq!(slab_ptr(&set), slab);
    assert!(set.is_in_flight());
    // A stop leaks it rather than freeing a possible DMA target.
    set.leak_if_inflight();
    assert!(!set.is_in_flight());
    assert_eq!(slab_ptr(&set), None);
}

#[test]
fn failed_serving_wait_skips_the_readback_wait_and_stays_in_flight() {
    let (mut fake, spans) = wave();
    let mut set = AheadSet::<Ahead>::default();
    set.enqueue_spans(&mut fake, BEHIND, spans).unwrap();
    let waited = set.readback_wait(Err(anyhow::anyhow!("serving stall")), || {
        panic!("the readback stream is not waited after a failed serving wait")
    });
    set.passed(waited.is_ok());
    assert!(waited.is_err());
    assert!(set.is_in_flight());
    assert!(set.table().is_none());
    set.leak_if_inflight();
}

#[test]
fn readback_wait_is_skipped_with_nothing_in_flight() {
    let set = AheadSet::<Ahead>::default();
    let waited = set.readback_wait(Ok(()), || panic!("nothing was enqueued"));
    assert!(waited.is_ok());
}

#[test]
fn wait_behind_single_stream_waits_only_on_readback_when_in_flight() {
    let (mut fake, spans) = wave();
    let mut set = AheadSet::<Ahead>::default();
    set.enqueue_spans(&mut fake, BEHIND, spans).unwrap();
    let mut serving_waits = 0usize;
    let mut readback_waits = 0usize;
    let waited = set.wait_behind(
        true,
        || {
            serving_waits += 1;
            Ok(())
        },
        || {
            readback_waits += 1;
            Ok(())
        },
    );
    assert!(waited.is_ok());
    assert_eq!(
        serving_waits, 0,
        "single-stream skips redundant serving wait"
    );
    assert_eq!(
        readback_waits, 1,
        "waits once on the ordered readback stream"
    );
    set.passed(waited.is_ok());
    assert!(!set.is_in_flight());
    assert!(set.table().is_some());
    assert!(set.pending().is_some());
}

#[test]
fn wait_behind_falls_back_to_two_syncs_when_disabled_or_uninflight_and_preserves_error_leak_guard()
{
    // Nothing in flight: single_stream=true still waits on serving stream once.
    let empty = AheadSet::<Ahead>::default();
    let mut serving = 0usize;
    let mut readback = 0usize;
    let res = empty.wait_behind(
        true,
        || {
            serving += 1;
            Ok(())
        },
        || {
            readback += 1;
            Ok(())
        },
    );
    assert!(res.is_ok());
    assert_eq!((serving, readback), (1, 0));

    // single_stream=false (e.g. EMBER_CAPTURE, ahead.is_err(), or shared stream):
    // waits on serving then readback in order.
    let (mut fake, spans) = wave();
    let mut set = AheadSet::<Ahead>::default();
    set.enqueue_spans(&mut fake, BEHIND, spans).unwrap();
    let order = std::cell::RefCell::new(Vec::new());
    let res = set.wait_behind(
        false,
        || {
            order.borrow_mut().push("serving");
            Ok(())
        },
        || {
            order.borrow_mut().push("readback");
            Ok(())
        },
    );
    assert!(res.is_ok());
    assert_eq!(*order.borrow(), ["serving", "readback"]);
    set.passed(true);

    // Failed single-stream readback wait leaves slab in_flight for leak_if_inflight,
    // and clears ordered_behind so a subsequent round whose enqueue_spans skips
    // event_record/stream_wait_event falls back to syncing serving first.
    set.enqueue_spans(&mut fake, BEHIND, spans).unwrap();
    let slab = slab_ptr(&set);
    let err = set.wait_behind(
        true,
        || panic!("single-stream does not wait serving stream first"),
        || Err(anyhow::anyhow!("readback stall")),
    );
    set.passed(err.is_ok());
    assert!(err.is_err());
    assert!(set.is_in_flight());
    assert_eq!(slab_ptr(&set), slab);
    set.enqueue_spans(&mut fake, BEHIND, spans).unwrap();
    let stale_order = std::cell::RefCell::new(Vec::new());
    let stale_res = set.wait_behind(
        true,
        || {
            stale_order.borrow_mut().push("serving");
            Ok(())
        },
        || {
            stale_order.borrow_mut().push("readback");
            Ok(())
        },
    );
    assert!(stale_res.is_ok());
    assert_eq!(*stale_order.borrow(), ["serving", "readback"]);
    set.leak_if_inflight();
    assert!(!set.is_in_flight());

    // AheadRoute::On is not ordered behind a separate serving stream: even with
    // single_stream=true, wait_behind falls back to syncing serving first.
    set.enqueue_spans(&mut fake, AheadRoute::On(SERVING), spans)
        .unwrap();
    let on_order = std::cell::RefCell::new(Vec::new());
    let on_res = set.wait_behind(
        true,
        || {
            on_order.borrow_mut().push("serving");
            Ok(())
        },
        || {
            on_order.borrow_mut().push("readback");
            Ok(())
        },
    );
    assert!(on_res.is_ok());
    assert_eq!(*on_order.borrow(), ["serving", "readback"]);
    set.passed(true);
}

#[test]
fn a_mapped_host_span_is_not_copied_ahead_and_device_spans_still_are() {
    let (mut fake, spans) = wave();
    let (_, mapped_src, _) = spans.confidence.expect("a confidence span");
    let spans = spans.device_only(|src, _| src == mapped_src);
    assert_eq!(spans.confidence, None);
    let mut set = AheadSet::<Ahead>::default();
    set.enqueue_spans(&mut fake, BEHIND, spans).unwrap();
    let wait = fake
        .calls
        .iter()
        .position(|call| matches!(call, Call::StreamWaitEvent { .. }))
        .expect("the readback stream waits the event");
    let first_copy = fake
        .calls
        .iter()
        .position(|call| matches!(call, Call::Copy { .. }))
        .expect("copies enqueued");
    assert!(wait < first_copy, "{:?}", fake.calls);
    assert_eq!(fake.batches(), vec![(READBACK, 3), (READBACK, 2)]);
    let copied: Vec<(Site, u64)> = fake
        .copies()
        .into_iter()
        .map(|call| {
            let Call::Copy {
                stream, site, src, ..
            } = call
            else {
                unreachable!()
            };
            assert_eq!(stream, READBACK, "{call:?}");
            (site, src)
        })
        .collect();
    assert_eq!(
        copied,
        [
            // Pass 0: all active spans' first halves
            (Site::CompletionTable, 0x1000),
            (Site::PendingWords, 0x2000),
            (Site::FeedbackFrame, 0x4000),
            // Pass 1: Witness::Agree second halves, strictly stream-ordered after Pass 0
            (Site::PendingWords, 0x2000),
            (Site::FeedbackFrame, 0x4000),
        ]
    );
    set.passed(true);
    assert!(set.confidence_ahead().is_none());
    assert_eq!(settled(set.table()), fnv1a(fake.bytes(0x1000)));
    assert_eq!(settled(set.pending()), fnv1a(fake.bytes(0x2000)));
    assert_eq!(settled(set.survival_ahead()), fnv1a(fake.bytes(0x4000)));
}

#[test]
fn split_two_phase_behind_readback_isolates_confidence_and_verify_spans() {
    let (mut fake, full) = wave();
    let mut set = AheadSet::<Ahead>::default();

    // Phase 1a: mapped-host `proposal_confidence` produces empty device spans;
    // zero events/copies are queued and `wait_behind` syncs serving directly.
    set.enqueue_spans(&mut fake, BEHIND, AheadSpans::default())
        .unwrap();
    assert!(fake.calls.is_empty());
    let (mut srv, mut rb) = (0usize, 0usize);
    set.wait_behind(
        true,
        || {
            srv += 1;
            Ok(())
        },
        || {
            rb += 1;
            Ok(())
        },
    )
    .unwrap();
    assert_eq!((srv, rb), (1, 0));
    set.passed(true);

    // Phase 1b: device-memory `proposal_confidence` queues on READBACK behind
    // SERVING's event and drains in a single READBACK sync.
    let phase1 = AheadSpans {
        confidence: full.confidence,
        ..AheadSpans::default()
    };
    set.enqueue_spans(&mut fake, BEHIND, phase1).unwrap();
    let (mut srv, mut rb) = (0usize, 0usize);
    set.wait_behind(
        true,
        || {
            srv += 1;
            Ok(())
        },
        || {
            rb += 1;
            Ok(())
        },
    )
    .unwrap();
    assert_eq!((srv, rb), (0, 1));
    set.passed(true);
    assert_eq!(settled(set.confidence_ahead()), fnv1a(fake.bytes(0x3000)));
    assert!(set.table().is_none());
    assert!(set.pending().is_none());
    assert!(set.survival_ahead().is_none());

    // Phase 2 (`packed-verify`): queues table + pending + survival (no
    // confidence) on READBACK reusing the same event, and drains in one sync.
    fake.calls.clear();
    let phase2 = AheadSpans {
        table: full.table,
        table_min_bytes: full.table_min_bytes,
        pending: full.pending,
        pending_min_bytes: full.pending_min_bytes,
        confidence: None,
        survival: full.survival,
    };
    set.enqueue_spans(&mut fake, BEHIND, phase2).unwrap();
    assert!(
        !fake
            .calls
            .iter()
            .any(|call| matches!(call, Call::EventCreate(_))),
        "reuses phase 1's event"
    );
    assert_eq!(fake.batches(), vec![(READBACK, 3), (READBACK, 2)]);
    for copy in fake.copies() {
        let Call::Copy { stream, src, .. } = copy else {
            unreachable!()
        };
        assert_eq!(stream, READBACK);
        assert_ne!(src, 0x3000, "phase 2 must not re-copy proposal_confidence");
    }
    let (mut srv, mut rb) = (0usize, 0usize);
    set.wait_behind(
        true,
        || {
            srv += 1;
            Ok(())
        },
        || {
            rb += 1;
            Ok(())
        },
    )
    .unwrap();
    assert_eq!((srv, rb), (0, 1));
    set.passed(true);
    assert!(set.confidence_ahead().is_none());
    assert_eq!(settled(set.table()), fnv1a(fake.bytes(0x1000)));
    assert_eq!(settled(set.pending()), fnv1a(fake.bytes(0x2000)));
    assert_eq!(settled(set.survival_ahead()), fnv1a(fake.bytes(0x4000)));
}

#[test]
fn mid_batch_pass1_failure_leaves_slab_in_flight_and_leaks_under_563() {
    let (mut fake, spans) = wave();
    fake.fail_on_batch = Some(2);
    let mut set = AheadSet::<Ahead>::default();
    let err = set.enqueue_spans(&mut fake, BEHIND, spans).unwrap_err();
    assert!(err.to_string().contains("injected batch submit failure #2"));
    // Pass 0 already submitted DMA into `slab`, so `in_flight` stays armed,
    // `ordered_behind` stays false, no token is handed out, and `leak_if_inflight`
    // forgets the unproven slab instead of freeing it.
    assert!(set.is_in_flight());
    assert!(slab_ptr(&set).is_some());
    assert!(set.table().is_none());
    assert!(set.pending().is_none());
    let mut srv = 0usize;
    let mut rb = 0usize;
    set.wait_behind(
        true,
        || {
            srv += 1;
            Ok(())
        },
        || {
            rb += 1;
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(
        (srv, rb),
        (1, 1),
        "failed Pass 1 falls back to syncing serving then readback"
    );
    set.leak_if_inflight();
    assert!(!set.is_in_flight());
    assert_eq!(slab_ptr(&set), None);
}

#[test]
fn landed_only_wave_emits_a_single_batch_submission() {
    let (mut fake, full) = wave();
    let landed_only = AheadSpans {
        table: full.table,
        table_min_bytes: full.table_min_bytes,
        ..AheadSpans::default()
    };
    let mut set = AheadSet::<Ahead>::default();
    set.enqueue_spans(&mut fake, BEHIND, landed_only).unwrap();
    assert_eq!(fake.batches(), vec![(READBACK, 1)]);
    set.passed(true);
    assert_eq!(settled(set.table()), fnv1a(fake.bytes(0x1000)));
}

#[test]
fn survival_only_behind_stages_only_survival_and_handles_absent_span() {
    let (mut fake, full) = wave();
    let mut set = AheadSet::<Ahead>::default();
    set.enqueue_survival_only_behind_with(&mut fake, SERVING, READBACK, full.survival)
        .unwrap();
    // Survival uses `Witness::Agree`, so Pass 0 and Pass 1 each stage only the
    // survival feedback span on `READBACK` (no table, pending, or confidence).
    assert_eq!(fake.batches(), vec![(READBACK, 1), (READBACK, 1)]);
    assert!(fake
        .copies()
        .iter()
        .all(|call| matches!(call, Call::Copy { src: 0x4000, .. })));
    set.passed(true);
    assert!(set.table().is_none());
    assert!(set.pending().is_none());
    assert!(set.confidence_ahead().is_none());
    assert_eq!(settled(set.survival_ahead()), fnv1a(fake.bytes(0x4000)));

    let batches_before = fake.batches().len();
    set.enqueue_survival_only_behind_with(&mut fake, SERVING, READBACK, None)
        .unwrap();
    assert_eq!(fake.batches().len(), batches_before);
    assert!(set.survival_ahead().is_none());
}
