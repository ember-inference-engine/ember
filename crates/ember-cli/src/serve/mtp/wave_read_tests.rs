//! [`AheadSet::enqueue_spans`] driven by a recording [`AheadOps`]: the
//! readback-stream route's event order, copy counts, settled bytes and the
//! in-flight protocol around its two waits.
use super::*;
use crate::session::readback::{settle_ahead_slot, Witness};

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
    Copy {
        stream: u64,
        site: Site,
        src: u64,
        len: usize,
    },
}

/// What the fake hands back per read: the span its copies took.
#[derive(Debug, PartialEq, Eq)]
struct Token(AheadSpan);

/// Records every call and lands each copy at once from `device`, mirroring
/// `Device::enqueue_ahead`: `site`'s witness copies into consecutive halves.
#[derive(Default)]
struct Fake {
    calls: Vec<Call>,
    device: Vec<(u64, Vec<u8>)>,
    next_event: u64,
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

    fn copies(&self) -> Vec<Call> {
        self.calls
            .iter()
            .copied()
            .filter(|call| matches!(call, Call::Copy { .. }))
            .collect()
    }

    fn count(&self, wanted: impl Fn(&Call) -> bool) -> usize {
        self.calls.iter().filter(|call| wanted(call)).count()
    }
}

impl AheadOps for Fake {
    type Token = Token;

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
    ) -> Result<Option<Token>> {
        let want = (2 * len).max(4096);
        if arena.as_ref().is_none_or(|arena| arena.len() < want) {
            *arena = Some(Pinned::new(want.next_power_of_two())?);
        }
        let copies = match site.witness() {
            Witness::Landed => 1,
            Witness::Agree => 2,
        };
        let bytes = self.bytes(src).to_vec();
        let arena = arena.as_mut().expect("allocated above");
        for half in arena.as_mut_slice()[..2 * len]
            .chunks_exact_mut(len)
            .take(copies)
        {
            self.calls.push(Call::Copy {
                stream,
                site,
                src,
                len,
            });
            half.copy_from_slice(&bytes);
        }
        Ok(Some(Token((site, src, len))))
    }
}

/// A wave reading every span: table frame, pending page, confidence and
/// survival frames, with distinct non-sentinel device bytes behind each.
fn wave() -> (Fake, AheadSpans) {
    let spans = AheadSpans {
        table: Some((Site::CompletionTable, 0x1000, 192)),
        pending: Some((Site::PendingWords, 0x2000, 256)),
        confidence: Some((Site::FeedbackFrame, 0x3000, 96)),
        survival: Some((Site::FeedbackFrame, 0x4000, 128)),
    };
    let mut fake = Fake::default();
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    for (_, src, len) in [spans.table, spans.pending, spans.confidence, spans.survival]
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
    }
    (fake, spans)
}

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// Settle one taken read from its own copies (a recopy fails the test) and
/// hash the accepted half.
fn settled(taken: Option<(Token, &mut Option<Pinned>)>) -> u64 {
    let (Token((site, _, len)), arena) = taken.expect("a read-ahead to take");
    let accepted = settle_ahead_slot(site, arena, len, |_| {
        anyhow::bail!("the enqueued copies did not settle")
    })
    .expect("settled from the enqueued copies");
    let arena = arena.as_ref().expect("the arena stays");
    fnv1a(&arena.as_slice()[accepted..accepted + len])
}

fn hashes(set: &mut AheadSet<Token>) -> [u64; 4] {
    [
        settled(set.table()),
        settled(set.pending()),
        settled(set.confidence_ahead()),
        settled(set.survival_ahead()),
    ]
}

fn arena_ptrs(set: &AheadSet<Token>) -> [Option<*const u8>; 4] {
    [&set.table, &set.pending, &set.confidence, &set.survival]
        .map(|slot| slot.arena.as_ref().map(Pinned::as_ptr))
}

const BEHIND: AheadRoute = AheadRoute::Behind {
    serving: SERVING,
    readback: READBACK,
};

#[test]
fn behind_records_then_waits_then_copies_on_readback() {
    let (mut fake, spans) = wave();
    let mut set = AheadSet::<Token>::default();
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
    let first_copy = fake
        .calls
        .iter()
        .position(|call| matches!(call, Call::Copy { .. }))
        .expect("copies enqueued");
    assert!(record < wait && wait < first_copy, "{:?}", fake.calls);
    let copies = fake.copies();
    assert!(!copies.is_empty());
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
    let mut on = AheadSet::<Token>::default();
    let mut behind = AheadSet::<Token>::default();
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
    // (Agree) 2 each, per round, on either route.
    let per_round = 1 + 2 + 2 + 2;
    let span = |call: &Call| match *call {
        Call::Copy { site, src, len, .. } => (site, src, len),
        _ => unreachable!(),
    };
    let on_copies: Vec<_> = on_fake.copies().iter().map(span).collect();
    let behind_copies: Vec<_> = behind_fake.copies().iter().map(span).collect();
    assert_eq!(on_copies.len(), per_round * rounds);
    assert_eq!(behind_copies, on_copies);
    assert!(on_fake.copies().iter().all(|call| matches!(
        call,
        Call::Copy {
            stream: SERVING,
            ..
        }
    )));
    assert_eq!(on_fake.count(|call| !matches!(call, Call::Copy { .. })), 0);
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
    let mut on = AheadSet::<Token>::default();
    let mut behind = AheadSet::<Token>::default();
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
    let mut set = AheadSet::<Token>::default();
    set.enqueue_spans(&mut fake, BEHIND, spans).unwrap();
    let arenas = arena_ptrs(&set);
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
    // arenas, and the arenas are the same allocations.
    let calls = fake.calls.len();
    set.enqueue_spans(&mut fake, BEHIND, spans).unwrap();
    assert_eq!(fake.calls.len(), calls);
    assert_eq!(arena_ptrs(&set), arenas);
    assert!(set.is_in_flight());
    // A stop leaks them rather than freeing a possible DMA target.
    set.leak_if_inflight();
    assert!(!set.is_in_flight());
    assert_eq!(arena_ptrs(&set), [None; 4]);
}

#[test]
fn failed_serving_wait_skips_the_readback_wait_and_stays_in_flight() {
    let (mut fake, spans) = wave();
    let mut set = AheadSet::<Token>::default();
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
    let set = AheadSet::<Token>::default();
    let waited = set.readback_wait(Ok(()), || panic!("nothing was enqueued"));
    assert!(waited.is_ok());
}

#[test]
fn wait_behind_single_stream_waits_only_on_readback_when_in_flight() {
    let (mut fake, spans) = wave();
    let mut set = AheadSet::<Token>::default();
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
    let empty = AheadSet::<Token>::default();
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
    let mut set = AheadSet::<Token>::default();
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

    // Failed single-stream readback wait leaves arenas in_flight for leak_if_inflight,
    // and clears ordered_behind so a subsequent round whose enqueue_spans skips
    // event_record/stream_wait_event falls back to syncing serving first.
    set.enqueue_spans(&mut fake, BEHIND, spans).unwrap();
    let arenas = arena_ptrs(&set);
    let err = set.wait_behind(
        true,
        || panic!("single-stream does not wait serving stream first"),
        || Err(anyhow::anyhow!("readback stall")),
    );
    set.passed(err.is_ok());
    assert!(err.is_err());
    assert!(set.is_in_flight());
    assert_eq!(arena_ptrs(&set), arenas);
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
    let mut set = AheadSet::<Token>::default();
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
            (Site::CompletionTable, 0x1000),
            (Site::PendingWords, 0x2000),
            (Site::PendingWords, 0x2000),
            (Site::FeedbackFrame, 0x4000),
            (Site::FeedbackFrame, 0x4000),
        ]
    );
    set.passed(true);
    assert!(set.confidence_ahead().is_none());
    assert_eq!(settled(set.table()), fnv1a(fake.bytes(0x1000)));
    assert_eq!(settled(set.pending()), fnv1a(fake.bytes(0x2000)));
    assert_eq!(settled(set.survival_ahead()), fnv1a(fake.bytes(0x4000)));
}
