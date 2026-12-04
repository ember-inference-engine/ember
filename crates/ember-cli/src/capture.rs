//! The session's launch-capture glue.
//!
//! `ember_capture` owns the record format and the before/after logic; this
//! module owns the two facts it cannot know from a cubin: where the package's
//! allocations are and which device owns a peer view. It is the only place in
//! `ember-cli` that reads `EMBER_CAPTURE`.
//!
//! When the variable is unset, [`from_env`] returns `None` and the session
//! never installs a sink. The launch hook in `ember-cuda` is then one `if let`
//! over `None`; no buffer is visited.

use anyhow::{Context, Result};
use ember_capture::live::{NodeSpec, Reader};
use ember_capture::{Config, LiveCapture, NodeSelector, PackageRef, Region, RegionKind};
use ember_cuda::{CaptureSink, Cuda};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

/// A live capture plus the peer contexts a peer pointer is read from.
pub(crate) struct Capture {
    live: LiveCapture,
    /// `(device ordinal, context)` for every rank in the same-process world.
    peer_contexts: Vec<(i32, u64)>,
    /// Event recorded on the launch stream right after a captured launch.
    /// A step that event-syncs instead of stream-syncing waits on this event,
    /// so its after-image is read only once the launch has finished.
    event: Mutex<Option<u64>>,
    /// The arena capture reads stage through (`session::readback`).
    readback: crate::session::readback::Staging,
}

/// Build the capture before any module is loaded, so the module loop can hash
/// the exact cubin image it hands the driver.
#[allow(clippy::too_many_arguments)]
pub(crate) fn from_env(
    package: &Path,
    package_id: &str,
    format: u64,
    rank: usize,
    device: i32,
    world: bool,
    plan: &ember_core::LoadPlan,
    peer_owners: &HashMap<u64, usize>,
    gpus: &[i32],
    contexts: &[(usize, u64)],
) -> Result<Option<Arc<Capture>>> {
    let package = PackageRef {
        path: package.display().to_string(),
        package_id: package_id.to_string(),
        format,
        rank: rank as u32,
    };
    let Some(config) = Config::from_env(package, device, rank as u32, world)? else {
        return Ok(None);
    };
    let mut regions = Vec::with_capacity(plan.allocations.len());
    for allocation in &plan.allocations {
        let (kind, device) = match allocation.memory {
            ember_core::Memory::Device => (RegionKind::Device, device),
            ember_core::Memory::MappedHost => (RegionKind::MappedHost, device),
            ember_core::Memory::Peer => {
                let owner = peer_owners.get(&allocation.va).with_context(|| {
                    format!(
                        "capture: peer allocation {} at {:#x} has no owner in this world",
                        allocation.name, allocation.va
                    )
                })?;
                let device = *gpus.get(*owner).with_context(|| {
                    format!(
                        "capture: peer allocation {} names rank {owner}, outside the world",
                        allocation.name
                    )
                })?;
                (RegionKind::Peer, device)
            }
        };
        regions.push(Region {
            name: allocation.name.clone(),
            base: allocation.va,
            size: allocation.size,
            kind,
            device,
        });
    }
    let reservations = plan
        .reservations
        .iter()
        .map(|reservation| (reservation.base, reservation.size))
        .collect();
    let peer_contexts = contexts
        .iter()
        .filter_map(|(rank, context)| Some((*gpus.get(*rank)?, *context)))
        .collect();
    let live = LiveCapture::new(config, regions, reservations);
    let config = live.config();
    let dir = config.output_dir.display();
    if config.selections.len() == 1 {
        serve_out!(
            "[ capture ] armed: {} -> {dir}",
            config.selections[0].describe()
        );
    } else {
        for selection in &config.selections {
            serve_out!("[ capture ] armed: {} -> {dir}", selection.describe());
        }
    }
    let per_record = config.selections.len() > 1
        || config.selections.iter().any(|selection| {
            selection.launches.len() > 1 || matches!(selection.node, NodeSelector::All)
        });
    if per_record {
        serve_out!("[ capture ] records go to per-record subdirectories under {dir}");
    }
    if config.digest {
        serve_out!("[ capture ] digest only: argument SHA-256, no bytes");
    }
    Ok(Some(Arc::new(Capture {
        live,
        peer_contexts,
        event: Mutex::new(None),
        readback: Default::default(),
    })))
}

impl Capture {
    pub(crate) fn register_module(&self, name: &str, image: &[u8]) {
        self.live.register_module(name, image);
    }

    pub(crate) fn note_node(&self, graph: u64, graph_name: &str, node: NodeSpec) {
        self.live.note_node(graph, graph_name, node);
    }

    pub(crate) fn register_exec(&self, exec: u64, graph: u64) {
        self.live.register_exec(exec, graph);
    }
}

impl Capture {
    /// Remove the stored event, if any.
    fn take_event(&self) -> Option<u64> {
        self.event.lock().unwrap_or_else(|e| e.into_inner()).take()
    }

    /// Print one line per record the capture just wrote.
    fn report(&self, written: Vec<std::path::PathBuf>) {
        for path in written {
            serve_out!("[ capture ] wrote {}", path.display());
        }
    }
}

impl CaptureSink for Capture {
    fn before_launch(&self, cuda: &Cuda, exec: u64, stream: u64) {
        let reader = CaptureReader {
            cuda,
            device: crate::session::readback::Device::new(cuda, &self.readback),
            peers: &self.peer_contexts,
        };
        if let Err(error) = self.live.before_launch(exec, stream, &reader) {
            serve_err!("[ capture ] refused: {error:#}");
        }
    }

    fn after_launch(&self, cuda: &Cuda, stream: u64) {
        // Only the pending launch gets an event: a launch on any other stream
        // has no before-image waiting for an after-image.
        if self.live.pending_stream() != Some(stream) {
            return;
        }
        let event = match cuda.event_create() {
            Ok(event) => event,
            Err(error) => {
                serve_err!("[ capture ] refused: creating the capture event: {error:#}");
                return;
            }
        };
        if let Err(error) = cuda.event_record(event, stream) {
            serve_err!("[ capture ] refused: recording the capture event: {error:#}");
            let _ = cuda.event_destroy(event);
            return;
        }
        if let Some(previous) = self
            .event
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .replace(event)
        {
            let _ = cuda.event_destroy(previous);
        }
    }

    fn after_sync(&self, cuda: &Cuda, stream: u64) {
        // Only the captured launch's stream retires the event. A sync of some
        // other stream must leave it in place: the decode step may still wait
        // this event instead of the stream.
        if self.live.pending_stream() == Some(stream) {
            if let Some(event) = self.take_event() {
                let _ = cuda.event_destroy(event);
            }
        }
        let reader = CaptureReader {
            cuda,
            device: crate::session::readback::Device::new(cuda, &self.readback),
            peers: &self.peer_contexts,
        };
        match self.live.after_sync(stream, &reader) {
            Ok(written) => self.report(written),
            Err(error) => serve_err!("[ capture ] refused: {error:#}"),
        }
    }

    fn after_event_sync(&self, cuda: &Cuda) {
        // Take the event before waiting: the wait itself re-enters this hook
        // through `Cuda::event_sync`, which must find no event and return.
        let Some(event) = self.take_event() else {
            return;
        };
        let waited = cuda.event_sync(event);
        if let Err(error) = &waited {
            serve_err!("[ capture ] refused: waiting for the capture event: {error:#}");
        } else {
            let reader = CaptureReader {
                cuda,
                device: crate::session::readback::Device::new(cuda, &self.readback),
                peers: &self.peer_contexts,
            };
            match self.live.after_event_sync(&reader) {
                Ok(written) => self.report(written),
                Err(error) => serve_err!("[ capture ] refused: {error:#}"),
            }
        }
        if let Err(error) = cuda.event_destroy(event) {
            serve_err!("[ capture ] destroying the capture event failed: {error:#}");
        }
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        // A capture that never wrote must say why instead of exiting silently.
        if let Some(reason) = self.live.pending_reason() {
            serve_err!("[ capture ] refused: {reason}");
        }
    }
}

/// Read a buffer from the context that owns it.
struct CaptureReader<'a> {
    cuda: &'a Cuda,
    device: crate::session::readback::Device<'a>,
    peers: &'a [(i32, u64)],
}

impl Reader for CaptureReader<'_> {
    fn read(&self, device: i32, address: u64, length: usize) -> Result<Vec<u8>> {
        let mut bytes = vec![0u8; length];
        if device == self.cuda.device_index() {
            self.device
                .read(crate::session::readback::Site::Capture, &mut bytes, address)?;
        } else {
            let (_, context) = self
                .peers
                .iter()
                .find(|(ordinal, _)| *ordinal == device)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "capture: no context for owning device {device} (local device {})",
                        self.cuda.device_index()
                    )
                })?;
            self.device.read_in_context(
                crate::session::readback::Site::Capture,
                *context,
                &mut bytes,
                address,
            )?;
        }
        Ok(bytes)
    }
}
