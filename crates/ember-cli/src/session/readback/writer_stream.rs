//! One fresh, bounded D2H copy on the producer's stream, shared with the
//! failure probe. The caller chooses its sentinel and validates its own bytes.
use super::{copy_landed_restore_header, fill_with, RESTORE_HEADER_SENTINEL};
use anyhow::Result;
use ember_cuda::Pinned;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

const TIMEOUT: Duration = Duration::from_millis(500);
const POLL: Duration = Duration::from_micros(100);

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Transport {
    Completed,
    TimedOut,
    Failed {
        stage: &'static str,
        fatal: bool,
        error: String,
    },
}

pub(super) struct StreamCopy {
    pub(super) transport: Transport,
    pub(super) pinned: Option<Pinned>,
    pub(super) leaked: bool,
}

/// A timed-out or failed fence cannot exclude a late DMA. Keep the destination
/// alive; the caller latches the rank against another such allocation.
pub(super) fn copy_on_stream(
    s: &crate::Session,
    stream: u64,
    source: u64,
    len: usize,
    sentinel: &[u8],
) -> StreamCopy {
    let cuda = &s.cuda;
    if len == 0 {
        return failed("length", "a zero-byte copy has no completion".into(), false);
    }
    let event = match cuda.event_create_disable_timing() {
        Ok(event) => event,
        Err(error) => return failed("event-create", format!("{error:#}"), false),
    };
    let mut pinned = match Pinned::new(len) {
        Ok(pinned) => pinned,
        Err(error) => {
            let _ = cuda.event_destroy(event);
            return failed("alloc", format!("{error:#}"), false);
        }
    };
    fill_with(pinned.as_mut_slice(), sentinel);
    let enqueued = s
        .readback()
        .enqueue_async(stream, pinned.as_mut_slice(), source)
        .err()
        .map(|error| format!("{error:#}"));
    // Even a failed enqueue may have submitted work. Fence before disposal.
    if let Err(error) = cuda.event_record(event, stream) {
        // CUDA defers event resource release until pending work completes.
        // Destroying the event does not prove its DMA destination is safe.
        let _ = cuda.event_destroy(event);
        std::mem::forget(pinned);
        return failed("record", format!("{error:#}"), true);
    }
    let deadline = Instant::now() + TIMEOUT;
    loop {
        match cuda.event_query(event) {
            Ok(true) => break,
            Ok(false) if Instant::now() >= deadline => {
                let _ = cuda.event_destroy(event);
                std::mem::forget(pinned);
                return StreamCopy {
                    transport: Transport::TimedOut,
                    pinned: None,
                    leaked: true,
                };
            }
            Ok(false) => std::thread::sleep(POLL),
            Err(error) => {
                let _ = cuda.event_destroy(event);
                std::mem::forget(pinned);
                return failed("poll", format!("{error:#}"), true);
            }
        }
    }
    let _ = cuda.event_destroy(event);
    StreamCopy {
        transport: match enqueued {
            None => Transport::Completed,
            Some(error) => failed("enqueue", error, true).transport,
        },
        pinned: Some(pinned),
        leaked: false,
    }
}

fn failed(stage: &'static str, error: String, leaked: bool) -> StreamCopy {
    StreamCopy {
        transport: Transport::Failed {
            stage,
            fatal: fatal_driver_error(&error),
            error,
        },
        pinned: None,
        leaked,
    }
}

pub(super) fn fatal_driver_error(error: &str) -> bool {
    const FATAL: [&str; 9] = [
        "CUDA_ERROR_INVALID_CONTEXT",
        "CUDA_ERROR_CONTEXT_IS_DESTROYED",
        "CUDA_ERROR_ILLEGAL_STATE",
        "CUDA_ERROR_ILLEGAL_ADDRESS",
        "CUDA_ERROR_ILLEGAL_INSTRUCTION",
        "CUDA_ERROR_LAUNCH_FAILED",
        "CUDA_ERROR_DEVICE_LOST",
        "CUDA_ERROR_NOT_PERMITTED",
        "CUDA_ERROR_UNKNOWN",
    ];
    FATAL.iter().any(|name| error.contains(name))
}

/// At most one unproven recovery DMA destination per rank, including if the
/// rank boots again in the same process. The diagnostic probe has its own latch.
static UNAVAILABLE: AtomicU64 = AtomicU64::new(0);

pub(in crate::session) struct RecoverySlot(u64);

impl RecoverySlot {
    pub(in crate::session) fn claim(rank: usize) -> Option<Self> {
        if rank >= u64::BITS as usize {
            return None;
        }
        let bit = 1u64 << rank;
        if UNAVAILABLE.fetch_or(bit, Ordering::Relaxed) & bit == 0 {
            Some(Self(bit))
        } else {
            None
        }
    }
}

impl Drop for RecoverySlot {
    fn drop(&mut self) {
        UNAVAILABLE.fetch_and(!self.0, Ordering::Relaxed);
    }
}

#[derive(Debug, thiserror::Error)]
#[error("restore header recovery unavailable at {stage}: {error}")]
pub(super) struct Unavailable {
    stage: &'static str,
    error: String,
}

/// The caller supplies the *same row VA and length* as the exhausted read.
/// Never consult the diagnostic scan or combine words from different copies.
pub(in crate::session) fn recover_header(
    s: &crate::Session,
    permit: RecoverySlot,
    stream: u64,
    source: u64,
    dst: &mut [u8],
) -> Result<()> {
    anyhow::ensure!(
        s.cuda.current_context()? == s.cuda.context_handle(),
        "restore header recovery: the current context is not the rank's context"
    );
    let copy = copy_on_stream(
        s,
        stream,
        source,
        dst.len(),
        &RESTORE_HEADER_SENTINEL.to_le_bytes(),
    );
    let mut leaked = copy.leaked;
    let result = match (copy.transport, copy.pinned) {
        (Transport::Completed, Some(pinned)) => {
            let result = copy_landed_restore_header(dst, pinned.as_slice());
            if result.is_err() {
                std::mem::forget(pinned);
                leaked = true;
            }
            result
        }
        (
            Transport::Failed {
                stage,
                fatal,
                error,
            },
            pinned,
        ) => {
            if let Some(pinned) = pinned {
                std::mem::forget(pinned);
                leaked = true;
            }
            // CUDA calls may also surface asynchronous errors from earlier
            // work. Downgrade only recognized resource/argument refusals;
            // unknown driver errors stay terminal.
            let unavailable = [
                "CUDA_ERROR_OUT_OF_MEMORY",
                "CUDA_ERROR_NOT_SUPPORTED",
                "CUDA_ERROR_INVALID_VALUE",
            ]
            .iter()
            .any(|name| error.contains(name));
            if !fatal && unavailable && matches!(stage, "event-create" | "alloc" | "enqueue") {
                // No DMA, or an enqueue rejection with a completed fence.
                // The original header remains unvalidated, not a world fault.
                Err(Unavailable { stage, error }.into())
            } else {
                Err(anyhow::anyhow!("restore header recovery {stage}: {error}"))
            }
        }
        (Transport::TimedOut, _) => Err(anyhow::anyhow!(
            "restore header recovery timed out on the writer stream"
        )),
        (Transport::Completed, None) => Err(anyhow::anyhow!(
            "completed restore header copy has no destination"
        )),
    };
    if leaked {
        std::mem::forget(permit);
    }
    result
}
