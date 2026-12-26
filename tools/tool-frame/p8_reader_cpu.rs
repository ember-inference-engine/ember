// Compiled by p8_reader_cpu.py together with items from the native tree under test.
use std::sync::{
    atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
    mpsc, Mutex,
};
type Result<T, E = String> = std::result::Result<T, E>;
// CPU backing for the fields accessed by Shared::{start,finish} and WorkerFrame::signal.
struct Table {
    heads: usize,
}
struct Index {
    tables: Vec<Table>,
}
struct Staging {
    error: Mutex<Option<String>>,
}
struct Layer {
    staging: [Staging; STAGING_FRAMES],
    sender: Option<mpsc::SyncSender<Job>>,
    state: Mutex<[State; STAGING_FRAMES]>,
}
struct Shared {
    index: Index,
    layers: Vec<Layer>,
    ranks: usize,
    max_tokens: usize,
}
struct WorkerFrame<'a> {
    ready: &'a AtomicU32,
}

const A: &str = "packed-speculative1x8-drafts7-tokens8";
const PROPOSE: &str = "packed-proposal1x8-drafts7";
const VERIFY: &str = "packed-verify1x8-drafts7-tokens8";
pub(crate) struct GraphDescriptor {
    name: String,
    kind: GraphKind,
    batch_capacity: usize,
    token_capacity: usize,
    packed_token_capacity: usize,
    draft_tokens: usize,
    confidence_width: usize,
}
fn descriptor(name: &str, packed: usize, confidence: usize) -> GraphDescriptor {
    GraphDescriptor {
        name: name.into(),
        kind: GraphKind::Speculative,
        batch_capacity: 1,
        token_capacity: 8,
        packed_token_capacity: packed,
        draft_tokens: 7,
        confidence_width: confidence,
    }
}
#[derive(Clone, Copy)]
struct ResolvedUpload {
    host_offset: usize,
    nbytes: usize,
}
struct Upload<'a> {
    bytes: &'a [u8],
}
struct ResolvedUploads<'a> {
    uploads: &'a [Upload<'a>],
    bindings: &'a [ResolvedUpload],
    frame_index: ResolvedUpload,
    submission_sequence: ResolvedUpload,
}
struct Rank {
    shared: Shared,
    receiver: mpsc::Receiver<Job>,
    held: Option<Job>,
    flag: Box<AtomicU64>,
    ids: Box<[i64; 8]>,
    mask: Vec<bool>,
    controls: [u8; 12],
    ready: [AtomicU32; STAGING_FRAMES],
}
impl Rank {
    fn new() -> Self {
        let (sender, receiver) = mpsc::sync_channel(STAGING_FRAMES);
        Self {
            shared: Shared {
                index: Index {
                    tables: vec![Table { heads: 1 }],
                },
                ranks: 1,
                max_tokens: 8,
                layers: vec![Layer {
                    sender: Some(sender),
                    staging: std::array::from_fn(|_| Staging {
                        error: Mutex::new(None),
                    }),
                    state: Mutex::new([State::default(); STAGING_FRAMES]),
                }],
            },
            receiver,
            held: None,
            flag: Box::default(),
            ids: Box::new([17; 8]),
            ready: Default::default(),
            mask: selection(&[
                descriptor(A, 8, 7),
                descriptor(PROPOSE, 1, 7),
                descriptor(VERIFY, 8, 0),
            ]),
            controls: [0; 12],
        }
    }
    fn submit(&mut self, graph: usize, fence: u64) {
        let frame = (fence as usize % STAGING_FRAMES) as i32;
        ResolvedUploads {
            uploads: &[],
            bindings: &[],
            frame_index: ResolvedUpload {
                host_offset: 0,
                nbytes: 4,
            },
            submission_sequence: ResolvedUpload {
                host_offset: 4,
                nbytes: 8,
            },
        }
        .stage(&mut self.controls, frame, fence as i64);
        assert_eq!(self.controls[..4], frame.to_le_bytes());
        assert_eq!(self.controls[4..], fence.to_le_bytes());
        if self.mask[graph] {
            let rows = [8, 1, 8][graph];
            self.shared
                .start(
                    0,
                    0,
                    fence,
                    Requests::Device {
                        address: self.ids.as_ptr() as usize,
                        flag: &*self.flag as *const _ as usize,
                        sequence: fence,
                        rows,
                        advisory: None,
                    },
                )
                .unwrap();
        }
    }
    fn retire(&self, graph: usize, fence: u64) {
        if self.mask[graph] {
            self.shared.finish(0, fence).unwrap();
        }
    }
    fn publish_staged_sequence(&self) {
        let sequence = u64::from_le_bytes(self.controls[4..].try_into().unwrap());
        self.flag.store(sequence, Ordering::Release);
    }
    fn tick(&mut self) -> ReaderAction {
        next_reader_action(
            &mut self.held,
            &self.receiver,
            false,
            &AtomicBool::new(false),
        )
    }
    fn held_fence(&self) -> u64 {
        match &self.held.as_ref().unwrap().requests {
            Requests::Device { sequence, .. } => *sequence,
            _ => panic!("expected device mailbox"),
        }
    }
    fn gather(&mut self, fence: u64) {
        assert_eq!(self.tick(), ReaderAction::Gather);
        assert_eq!(self.held_fence(), fence);
        let job = self.held.take().unwrap();
        assert_eq!(
            job.requests.read(&AtomicBool::new(false)).unwrap(),
            self.ids[..]
        );
        assert_ne!(
            self.ready[job.frame].load(Ordering::Acquire),
            job.generation
        );
        WorkerFrame {
            ready: &self.ready[job.frame],
        }
        .signal(job.generation);
        assert_eq!(
            self.ready[job.frame].load(Ordering::Acquire),
            job.generation
        );
    }
}
fn main() {
    let mut ranks: [Rank; 4] = std::array::from_fn(|_| Rank::new());
    for rank in &mut ranks {
        rank.submit(0, 32);
        assert_eq!(rank.tick(), ReaderAction::WaitReady);
        rank.publish_staged_sequence();
        rank.gather(32);
        rank.retire(0, 32);
    }
    for rank in &mut ranks {
        rank.submit(1, 33);
        // Noncommitting graph acknowledgement, no target lookup and no mailbox publication.
        rank.retire(1, 33);
        rank.submit(2, 34);
        assert_eq!(rank.tick(), ReaderAction::WaitReady);
        assert_eq!(rank.held_fence(), if BEFORE { 33 } else { 34 });
        assert_eq!(rank.flag.load(Ordering::Acquire), 32);
        rank.publish_staged_sequence();
    }
    for (i, rank) in ranks.iter_mut().enumerate() {
        if BEFORE {
            for _ in 0..3 {
                assert_eq!(rank.tick(), ReaderAction::WaitReady);
            }
            assert_eq!(rank.held_fence(), 33);
            let queued = rank.receiver.try_recv().unwrap();
            assert!(matches!(
                queued.requests,
                Requests::Device { sequence: 34, .. }
            ));
            println!("rank={i} A=32:gathered PROPOSE=33:retired published=34 held=33 queued=34 action=WaitReady");
        } else {
            rank.gather(34);
            assert!(rank.shared.finish(0, 32).is_err()); // stale completion, same staging frame
            rank.retire(2, 34);
            assert_eq!(rank.tick(), ReaderAction::BlockRecv);
            println!("rank={i} A=32:gathered PROPOSE=33:bypassed published=34 stale32=rejected VERIFY=34:gathered,signalled,retired fifo=empty");
        }
    }
}
