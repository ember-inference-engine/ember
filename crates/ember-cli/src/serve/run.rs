//! The boot/dispatch loop, its process-state types and the prefill-free helpers; moved out of `serve.rs` unchanged (wave 2).
use super::*;

/// A deterministic boot-time configuration refusal (exit 2).
///
/// Only use this for a value that is wrong by construction: a flag conflict, a
/// range check, a malformed `EMBER_*` switch, a bad package declaration, an
/// occupied requested port. A transient device/CUDA/IO failure must stay a
/// plain error (exit 1) so a supervisor retries the boot.
macro_rules! config_bail {
    ($($arg:tt)*) => {
        return Err(crate::serve::config_refusal_message(format!($($arg)*)))
    };
}

/// A generation request's presence in `ember_active_requests`. Held for the
/// whole request (or batch lane) and dropped on every path, including a client
/// disconnect, so the gauge is the leak witness.
///
/// The same guard registers the request's start instant in the drain's
/// in-flight registry ([`crate::serve::drain::Drain::request`]): `/health`'s
/// `oldest_request_age_ms` therefore keeps growing while the request is
/// parked, unlike `ember_active_requests`, which `/metrics` renders from the
/// dispatch thread's last published snapshot (#998).
pub(crate) struct ActiveRequests {
    gauge: std::sync::Arc<std::sync::atomic::AtomicU64>,
    decode_gauge: std::sync::Arc<std::sync::atomic::AtomicU64>,
    prefill_gauge: std::sync::Arc<std::sync::atomic::AtomicU64>,
    in_decode: bool,
    _ticket: crate::serve::drain::RequestTicket,
}

impl ActiveRequests {
    pub(crate) fn enter(metrics: &Metrics) -> Self {
        metrics
            .active_requests
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        metrics
            .active_prefill_lanes
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Self {
            gauge: std::sync::Arc::clone(&metrics.active_requests),
            decode_gauge: std::sync::Arc::clone(&metrics.active_decode_lanes),
            prefill_gauge: std::sync::Arc::clone(&metrics.active_prefill_lanes),
            in_decode: false,
            _ticket: crate::serve::drain::GLOBAL.request(),
        }
    }

    /// Transition this request from prefill/waiting-for-first-token into
    /// active decode once its first output token has been generated.
    pub(crate) fn enter_decode(&mut self) {
        if !self.in_decode {
            self.in_decode = true;
            self.prefill_gauge
                .fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
            self.decode_gauge
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Re-bind this request's active-request and phase-lane gauges onto
    /// `metrics` after a live cross-rank lane migration, preserving both
    /// `in_decode` and the original `_ticket` (`oldest_request_age_ms`).
    pub(crate) fn transfer_to(&mut self, metrics: &Metrics) {
        self.gauge
            .fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        metrics
            .active_requests
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if self.in_decode {
            self.decode_gauge
                .fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
            metrics
                .active_decode_lanes
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        } else {
            self.prefill_gauge
                .fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
            metrics
                .active_prefill_lanes
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        self.gauge = std::sync::Arc::clone(&metrics.active_requests);
        self.decode_gauge = std::sync::Arc::clone(&metrics.active_decode_lanes);
        self.prefill_gauge = std::sync::Arc::clone(&metrics.active_prefill_lanes);
    }
}

impl Drop for ActiveRequests {
    fn drop(&mut self) {
        self.gauge
            .fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        if self.in_decode {
            self.decode_gauge
                .fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        } else {
            self.prefill_gauge
                .fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// A write to a client that is no longer there. It is not a server failure: the
/// handler stops decoding and treats the request as an offline completion, so
/// the remaining budget is not spent on nobody (`docs/94`).
#[derive(Debug)]
pub(crate) struct ClientGone;

impl std::fmt::Display for ClientGone {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("client disconnected during the stream")
    }
}

impl std::error::Error for ClientGone {}

/// The prefill facts a single run carries when an orderly client cut stops it.
///
/// The boundary is the accepted prompt snapshot (`0` when the run never
/// accepted one), and `resume`/`hit_refused` are the effective admission the
/// run actually executed (a refused restore re-plans with a zero prefix).
/// The handler settles these exactly as a finish would and publishes no reply.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CutCheckpoint {
    pub(crate) cache_boundary: usize,
    pub(crate) resume: crate::contract_stage::Resume,
    pub(crate) hit_refused: bool,
}

impl CutCheckpoint {
    /// Attach these facts to a failed sink write.
    ///
    /// `anyhow::Error::context` keeps the original error downcastable, so a
    /// caller that only knows [`ClientGone`] (every existing sink arm and
    /// test) still sees it, while the serving handler downcasts this context
    /// to settle the prompt checkpoint. Any other error is returned unchanged.
    pub(crate) fn on_write_error(self, error: anyhow::Error) -> anyhow::Error {
        if error.is::<ClientGone>() {
            error.context(self)
        } else {
            error
        }
    }
}

impl std::fmt::Display for CutCheckpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "client disconnected after prefill boundary {}",
            self.cache_boundary
        )
    }
}

pub(crate) fn client_gone() -> anyhow::Error {
    anyhow::Error::new(ClientGone)
}

/// Whether a prepared first rung's write must be copied at its launch instead
/// of at prebuild.
///
/// A prepared rung is built while its lane is a proposal and launched at a
/// later plan, with other launches between. Three classes of write carry a
/// value another launch replaces in that window:
///
/// * the `state_*` command block and the grammar rows are shared submission
///   arrays, not lane-scoped ones;
/// * a write that spans its whole buffer (`capacity <= write.len`) is
///   launch-wide, not lane-scoped: a one-lane launch stages a shared submission
///   array in full (`stage_contract`'s `SUBMISSION_ROW` count is the configured
///   request capacity for a single request), so the next launch's rows
///   overwrite it. `live_rows` is the scalar form of the same rule;
/// * `frame_index` and `submission_sequence` select the completion frame and
///   sequence this launch writes. Copying them at prebuild makes the graph
///   publish into the frame a *later* launch selected, while the host reads the
///   frame `Report::frame` staged for this one. The row this request never
///   wrote is then read as `BadGeneration(0)` at the state-transfer seam
///   (#570's first-cohort abort).
///
/// A lane-indexed write (page table, per-row buffer) is a partial block at
/// this lane's slot. The slot is not reserved, so another lane can be admitted
/// into it between the proposal and the plan and stage its own rows there; the
/// copy above is only valid because the commit compares the slot's admission
/// epoch and discards the rung — admitting the request synchronously — when the
/// slot changed hands (`PreparedOutcome::Lane`'s commit in
/// `continuous_boundary`). A `PACKED_TOKEN` prompt row is not lane-indexed: it
/// stages at offset 0, and a chunked prefill's `token_ids` /
/// `prefill_positions` write is partial for its buffer. Rung 0 on the current
/// packages is `init`/`restore` and carries no token write, so a prepared first
/// rung never copies one; a package whose first rung is a prefill chunk must
/// defer those rows (the whole-buffer rule only catches a full chunk).
pub(crate) fn prebuild_defers(
    plan: &ember_core::LoadPlan,
    write: &ember_core::frame::FrameWrite,
) -> bool {
    if write.buffer.starts_with("state_") || write.buffer.contains("grammar") {
        return true;
    }
    // The two executor-reserved words select this launch's completion frame and
    // sequence. They are deferred by name as well as by shape: a package that
    // declares either as a multi-element buffer still stages one selector at
    // offset 0, and a later launch replacing it is the #570 abort regardless of
    // how the buffer is sized.
    if matches!(write.buffer.as_str(), "frame_index" | "submission_sequence") {
        return true;
    }
    plan.buffers
        .iter()
        .find(|buffer| buffer.name == write.buffer)
        .is_none_or(|buffer| buffer.capacity <= write.len as u64)
}

/// Log one bounded offline completion and count it. The id is truncated so a
/// hostile client cannot make the log grow, and the line carries only counts.
pub(crate) fn note_offline_completion(metrics: &mut Metrics, id: &str, tokens: usize) {
    metrics.offline_completions += 1;
    let id: String = id.chars().take(64).collect();
    serve_err!("[  info  ] stream. offline completion {id} tokens={tokens}; request freed");
}

/// A client that has already closed its write side (FIN) or reset the socket
/// (RST) cannot receive a status line or an event. `peek` does not consume a
/// request's unread bytes; a non-blocking probe is restored immediately. Only
/// `WouldBlock` / `Interrupted` or readable bytes (`n > 0`) indicate a live
/// peer.
pub(crate) fn peer_closed(stream: &std::net::TcpStream) -> bool {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        let mut byte = 0u8;
        // SAFETY: `stream` owns an open socket fd for the duration of this
        // borrow and `&mut byte` is a valid 1-byte writable buffer.
        // `MSG_PEEK | MSG_DONTWAIT` probes EOF/RST in one syscall without
        // mutating `O_NONBLOCK` on the shared open file description.
        let n = unsafe {
            libc::recv(
                stream.as_raw_fd(),
                (&mut byte as *mut u8).cast::<libc::c_void>(),
                1,
                libc::MSG_PEEK | libc::MSG_DONTWAIT,
            )
        };
        if n == 0 {
            return true;
        }
        if n > 0 {
            return false;
        }
        !matches!(
            std::io::Error::last_os_error().kind(),
            std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted
        )
    }
    #[cfg(not(target_os = "linux"))]
    {
        if stream.set_nonblocking(true).is_err() {
            return false;
        }
        let mut byte = [0u8; 1];
        let closed = match stream.peek(&mut byte) {
            Ok(0) => true,
            Ok(_) => false,
            Err(e) => !matches!(
                e.kind(),
                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted
            ),
        };
        let _ = stream.set_nonblocking(false);
        closed
    }
}

/// Per-server request defaults, so the handler needs no captured environment.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Defaults {
    /// Operator cap on the output budget; `None` leaves it to the request and
    /// the declared window.
    pub(crate) max_new_tokens: Option<i64>,
    pub(crate) temperature: f32,
    pub(crate) top_p: f32,
    pub(crate) top_k: i32,
    pub(crate) prefix_tokens: Option<usize>,
}

/// The loaded CUDA session, or no session in a CPU replay test.
///
/// Production always holds `Some`. The CPU contract-replay regressions drive
/// the real `Serving::handle_request` path with `None` and a scripted
/// generation, so the HTTP request seam, admission, the real sink, `chat_reply`
/// and the terminal writers execute against loopback sockets without a GPU.
/// Every production read still goes through the same `Deref` as before.
pub(crate) struct SessionSlot {
    pub(crate) session: Option<Session>,
    /// A CPU test's strong reference to the owner a stop leaks instead of
    /// dropping. The production field is absent; the witness observes the one
    /// disposition that matters at a stop: the session (and with it `Drop for
    /// Cuda`) is never dropped.
    #[cfg(test)]
    pub(crate) leak_witness: Option<std::rc::Rc<()>>,
}

impl SessionSlot {
    /// The one production constructor: a loaded session.
    pub(crate) fn loaded(session: Session) -> Self {
        Self {
            session: Some(session),
            #[cfg(test)]
            leak_witness: None,
        }
    }

    /// A CPU replay's absent session.
    pub(crate) fn empty() -> Self {
        Self {
            session: None,
            #[cfg(test)]
            leak_witness: None,
        }
    }

    /// Leak the session instead of dropping it.
    ///
    /// A SIGINT stop may not run `Drop for Cuda` (`cuCtxDestroy_v2`): that
    /// call destroys a context holding the package's whole virtual mapping,
    /// every module and every built graph exec, has no timeout, and can hold
    /// the rank thread past the drain bound. The process is exiting; the
    /// driver reclaims the context when the process's device handle closes.
    pub(crate) fn forget_for_stop(&mut self) {
        if let Some(session) = self.session.take() {
            std::mem::forget(session);
        }
        #[cfg(test)]
        if let Some(witness) = self.leak_witness.take() {
            std::mem::forget(witness);
        }
    }
}

impl std::ops::Deref for SessionSlot {
    type Target = Session;

    fn deref(&self) -> &Session {
        // `SessionSlot::loaded` is the only production constructor, and
        // `SessionSlot::empty` is test-only; a CPU replay dispatches no
        // request against its deref. A production `Serving` therefore always
        // holds a session, so a client request cannot reach this `expect`.
        self.session
            .as_ref()
            .expect("a GPU session is required outside a scripted CPU replay")
    }
}

impl std::ops::DerefMut for SessionSlot {
    fn deref_mut(&mut self) -> &mut Session {
        // Same construction invariant as `deref`: only the serving path builds
        // a loaded slot, and it is the only path that mutates a `Serving` for
        // a request.
        self.session
            .as_mut()
            .expect("a GPU session is required outside a scripted CPU replay")
    }
}

impl crate::logprobs_live::LogprobRead for SessionSlot {
    fn row(
        &self,
        slot: usize,
        frame: usize,
        generation: i64,
        sequence: Option<i64>,
    ) -> Result<crate::logprobs_live::LogprobRow> {
        crate::logprobs_live::LogprobRead::row(&**self, slot, frame, generation, sequence)
    }

    fn frame(&self) -> Result<usize> {
        crate::logprobs_live::LogprobRead::frame(&**self)
    }

    fn table(&self, bytes: usize) -> Result<Vec<u8>> {
        crate::logprobs_live::LogprobRead::table(&**self, bytes)
    }

    fn frame_table(&self, geometry: &LogprobGeometry, frame: usize) -> Result<Vec<u8>> {
        crate::logprobs_live::LogprobRead::frame_table(&**self, geometry, frame)
    }

    fn read_frame_table_into(
        &self,
        geometry: &LogprobGeometry,
        frame: usize,
        dst: &mut Vec<u8>,
    ) -> Result<()> {
        crate::logprobs_live::LogprobRead::read_frame_table_into(&**self, geometry, frame, dst)
    }
}

/// The opt-in cache-preserving restart store: the directory, bound and the
/// exact package/binary/layout identity a record must match.
pub(crate) struct WarmRestartState {
    pub(crate) config: crate::warm_restart::Config,
    pub(crate) identity: crate::warm_restart::StoreIdentity,
}

/// The production `ParkIo`: synchronous page and state-row copies.
///
/// The park is taken only after the SIGINT drain has stopped admission and the
/// model stream has been fenced, so every launch that could write these pages
/// has returned. Copies are synchronous; the first slice deliberately avoids a
/// second stream and its ordering proof.
pub(crate) struct CudaParkIo<'a> {
    pub(crate) cuda: &'a ember_cuda::Cuda,
    pub(crate) readback: &'a crate::session::readback::Staging,
    pub(crate) planes: &'a [crate::session::KvPlane],
    pub(crate) state_base: u64,
    pub(crate) state_bytes: u64,
    /// The automatic overflow tier: a cache entry demoted out of the package
    /// ring holds a virtual row whose bytes live in the tier's buffer; the
    /// park reads it there. `None` when the tier is off.
    pub(crate) overflow: Option<&'a SnapshotOverflow>,
    /// Optional reusable double-buffered pinned staging window. When `Some`,
    /// `read_record_planes_and_row` and `write_record_planes_and_row` run
    /// batched async DMA on the serving stream instead of per-plane synchronous
    /// null-stream copies.
    pub(crate) staging:
        Option<&'a std::cell::RefCell<crate::warm_restart::transfer::ParkTransferStaging>>,
}

impl CudaParkIo<'_> {
    fn device(&self) -> crate::session::readback::Device<'_> {
        crate::session::readback::Device::new(self.cuda, self.readback)
    }

    pub(crate) fn page_va(&self, plane: usize, page: u32) -> Result<u64> {
        let plane = self
            .planes
            .get(plane)
            .ok_or_else(|| anyhow::anyhow!("park plane {plane} is not mapped"))?;
        if u64::from(page) >= plane.pages {
            anyhow::bail!(
                "park page {page} is past plane {}'s {} page(s)",
                plane.va,
                plane.pages
            );
        }
        plane
            .va
            .checked_add(u64::from(page).saturating_mul(plane.page_bytes))
            .ok_or_else(|| anyhow::anyhow!("park address overflows"))
    }

    /// Validate that a contiguous run stays inside the mapped plane.
    pub(crate) fn run_va(&self, plane: usize, first_page: u32, len: usize) -> Result<()> {
        let mapped = self
            .planes
            .get(plane)
            .ok_or_else(|| anyhow::anyhow!("park plane {plane} is not mapped"))?;
        let pages = (len as u64).div_ceil(mapped.page_bytes.max(1));
        let end = u64::from(first_page)
            .checked_add(pages)
            .ok_or_else(|| anyhow::anyhow!("a plane run's page range overflows"))?;
        if end > mapped.pages {
            anyhow::bail!(
                "plane run {first_page}..{end} is past the plane's {} page(s)",
                mapped.pages
            );
        }
        Ok(())
    }

    pub(crate) fn row_va(&self, slot: i64) -> Result<u64> {
        if let Some(tier) = self.overflow.filter(|tier| tier.is_virtual(slot)) {
            return tier
                .row_va(slot)
                .ok_or_else(|| anyhow::anyhow!("virtual state row {slot} has no overflow row"));
        }
        let slot = u64::try_from(slot).map_err(|_| anyhow::anyhow!("negative state row {slot}"))?;
        let offset = slot
            .checked_mul(crate::warm_restart::STATE_ROW_BYTES)
            .ok_or_else(|| anyhow::anyhow!("state row address overflows"))?;
        let end = offset
            .checked_add(crate::warm_restart::STATE_ROW_BYTES)
            .ok_or_else(|| anyhow::anyhow!("state row size overflows"))?;
        if end > self.state_bytes {
            anyhow::bail!(
                "state row {slot} ends at {end} B, past the state pool's {} B",
                self.state_bytes
            );
        }
        self.state_base
            .checked_add(offset)
            .ok_or_else(|| anyhow::anyhow!("state row address overflows"))
    }
}

impl crate::warm_restart::ParkIo for CudaParkIo<'_> {
    fn read_plane_page(&self, plane: usize, page: u32, out: &mut [u8]) -> Result<()> {
        self.device().read(
            crate::session::readback::Site::ParkPlane,
            out,
            self.page_va(plane, page)?,
        )
    }

    fn write_plane_page(&self, plane: usize, page: u32, src: &[u8]) -> Result<()> {
        self.cuda.copy_htod(self.page_va(plane, page)?, src)
    }

    fn read_plane_run(
        &self,
        plane: usize,
        first_page: u32,
        page_bytes: usize,
        out: &mut [u8],
    ) -> Result<()> {
        if page_bytes == 0 || !out.len().is_multiple_of(page_bytes) {
            anyhow::bail!("a plane run is not a whole number of pages");
        }
        self.run_va(plane, first_page, out.len())?;
        self.device().read(
            crate::session::readback::Site::ParkPlane,
            out,
            self.page_va(plane, first_page)?,
        )
    }

    fn write_plane_run(
        &self,
        plane: usize,
        first_page: u32,
        page_bytes: usize,
        src: &[u8],
    ) -> Result<()> {
        if page_bytes == 0 || !src.len().is_multiple_of(page_bytes) {
            anyhow::bail!("a plane run is not a whole number of pages");
        }
        self.run_va(plane, first_page, src.len())?;
        self.cuda.copy_htod(self.page_va(plane, first_page)?, src)
    }

    fn read_state_row(&self, slot: i64, out: &mut [u8]) -> Result<()> {
        self.device().read(
            crate::session::readback::Site::ParkStateRow,
            out,
            self.row_va(slot)?,
        )
    }

    fn write_state_row(&self, slot: i64, src: &[u8]) -> Result<()> {
        self.cuda.copy_htod(self.row_va(slot)?, src)
    }

    fn read_record_planes_and_row(
        &self,
        page_ids: &[u32],
        plane_widths: &[u64],
        row_slot: i64,
        row_bytes: usize,
        planes: &mut Vec<Vec<u8>>,
        row: &mut Vec<u8>,
    ) -> Result<()> {
        if let Some(cell) = self.staging {
            let mut ops = self.cuda;
            return cell.borrow_mut().capture_record_with(
                &mut ops,
                page_ids,
                plane_widths,
                row_slot,
                row_bytes,
                planes,
                row,
                |plane, first_page, bytes| {
                    self.run_va(plane, first_page, bytes)?;
                    self.page_va(plane, first_page)
                },
                |slot| self.row_va(slot),
            );
        }
        crate::warm_restart::default_read_record_planes_and_row(
            self,
            page_ids,
            plane_widths,
            row_slot,
            row_bytes,
            planes,
            row,
        )
    }

    fn write_record_planes_and_row(
        &self,
        page_ids: &[u32],
        plane_widths: &[u64],
        row_slot: i64,
        planes: &[Vec<u8>],
        row: &[u8],
    ) -> Result<()> {
        if let Some(cell) = self.staging {
            let mut ops = self.cuda;
            return cell.borrow_mut().restore_record_with(
                &mut ops,
                page_ids,
                plane_widths,
                row_slot,
                planes,
                row,
                |plane, first_page, bytes| {
                    self.run_va(plane, first_page, bytes)?;
                    self.page_va(plane, first_page)
                },
                |slot| self.row_va(slot),
            );
        }
        crate::warm_restart::default_write_record_planes_and_row(
            self,
            page_ids,
            plane_widths,
            row_slot,
            planes,
            row,
        )
    }
}

/// Number of speculative graphs decoded and zero-alloc scanned per parallel
/// chunk when proving concordant filter support across a multi-graph
/// catalogue, bounding peak host memory while saturating CPU cores.
const SPEC_SAMPLER_GRAPH_BATCH: usize = 16;

/// Resolve the sampler shared by the reachable speculative frames. All ranks
/// use the signed rank-0 directory so routing cannot diverge across devices.
fn spec_sampler_from_rank_zero(
    pkg: &mut ember_core::Package,
    metadata: &ember_core::Metadata<'_>,
    publisher_key: &[u8; 32],
    namespace: &str,
    directory: &ember_core::Directory,
    catalog: &crate::mtp_serve::SpeculativeCatalog,
) -> Result<crate::mtp_serve::SpecSampler> {
    use crate::mtp_serve::{
        scan_spec_sampler_blobs_parallel, SpecCatalogTags, SpecSampler, VOCABULARY_FILTER_CUTOFF,
        VOCABULARY_PARALLEL_COMPLETE,
    };

    let (first_name, rest_names) = catalog.classify_sampler_targets()?;

    // Without either target marker no frame can launch the sharded verifier
    // or an orphan cutoff. Gathered-only packages need no decryption here,
    // while still confirming every reachable target exists in the signed
    // rank-0 directory in exact catalogue order.
    let inspect_frames = directory.catalog.iter().any(|row| {
        matches!(
            row.function.as_str(),
            VOCABULARY_PARALLEL_COMPLETE | VOCABULARY_FILTER_CUTOFF
        )
    });
    if !inspect_frames {
        for name in std::iter::once(first_name).chain(rest_names.iter().copied()) {
            if directory.graph(name).is_none() {
                anyhow::bail!(
                    "the verified rank-0 directory has no speculative graph {name} to classify"
                );
            }
        }
        return Ok(SpecSampler::GatheredLogits);
    }

    let mut classify_all = || -> Result<SpecSampler> {
        let tags = SpecCatalogTags::from_catalog(&directory.catalog);
        catalog.classify_sampler_batched(SPEC_SAMPLER_GRAPH_BATCH, |chunk| {
            let mut present_names: Vec<&str> = Vec::with_capacity(chunk.len());
            let mut present_declared: Vec<u64> = Vec::with_capacity(chunk.len());
            let mut missing_name: Option<&str> = None;
            for &name in chunk {
                if let Some(row) = directory.graph(name) {
                    present_names.push(name);
                    present_declared.push(row.non_edge_records.saturating_add(row.edge_records));
                } else {
                    missing_name = Some(name);
                    break;
                }
            }
            let mut results = if present_names.is_empty() {
                Vec::with_capacity(1)
            } else {
                let blobs = pkg
                    .graph_blobs_batch(metadata, publisher_key, namespace, &present_names)
                    .with_context(|| {
                        format!(
                            "reading the verified rank-0 speculative graph {} for its sampler",
                            present_names[0]
                        )
                    })?;
                let items: Vec<(&str, u64, ember_core::Result<Vec<u8>>)> = present_names
                    .iter()
                    .copied()
                    .zip(present_declared)
                    .zip(blobs)
                    .map(|((name, declared), blob)| (name, declared, blob))
                    .collect();
                scan_spec_sampler_blobs_parallel(items, &tags)
            };
            if let Some(missing) = missing_name {
                results.push(Err(anyhow::anyhow!(
                    "the verified rank-0 directory has no speculative graph {missing} to classify"
                )));
            }
            Ok(results)
        })
    };

    let can_share_world = metadata.as_payload2().is_none_or(|p2| !p2.is_poisoned());
    if can_share_world {
        if let Some(world) = crate::rank_group::installed_ref() {
            let mut targets = Vec::with_capacity(1 + rest_names.len());
            targets.push(first_name);
            targets.extend_from_slice(&rest_names);
            return world.boot_spec_sampler(namespace, &targets, classify_all);
        }
    }
    classify_all()
}

/// Match `dp_ep_decode_graph`: bare `decode` / `decode_step` aliases
/// declare no positive lockstep width, even for a one-lane wave.
fn dp_ep_dense_width(name: &str) -> Option<usize> {
    let width = crate::decode_batch::graph_width(name).map_or_else(
        || super::dp_ep_wave::parse_prefill_capacity(name),
        |width| width as usize,
    );
    (width > 0).then_some(width)
}

/// The DP-EP coordinator asks for one covering graph on every dense step.
/// All lanes may require dense decode (including agent turns that cannot
/// speculate), so neither split verifiers nor a wider speculative ladder
/// can make a narrower dense graph cover additional lanes.
fn dp_ep_batch_cap(
    slots: usize,
    requested: usize,
    dense: Option<usize>,
    fused: Option<usize>,
) -> Result<usize> {
    let width = dense.or(fused).filter(|&width| width != 0).ok_or_else(|| {
        crate::serve::config_refusal_message(
            "DP-EP lockstep decode requires a covering dense or fused speculative graph",
        )
    })?;
    Ok(slots.min(requested).min(width).max(1))
}

/// Construct the boot's packed-mask owner. Implicit loss of split execution
/// still refuses an attested mask ABI rather than silently dropping target
/// masks.
#[cfg(test)]
pub(crate) fn packed_masks_for_boot(
    layout: Option<crate::packed_mask_contract::Layout>,
    split_enabled: bool,
    tokenizer: &Arc<ember_core::Tokenizer>,
) -> Result<Option<mtp::packed_mask::PackedMasks>> {
    packed_masks_for_boot_with_width_one(layout, false, split_enabled, tokenizer)
}

pub(crate) fn packed_masks_for_boot_with_width_one(
    layout: Option<crate::packed_mask_contract::Layout>,
    width_one_attested: bool,
    split_enabled: bool,
    tokenizer: &Arc<ember_core::Tokenizer>,
) -> Result<Option<mtp::packed_mask::PackedMasks>> {
    mtp::packed_mask::PackedMasks::for_boot_with_width_one(
        layout,
        width_one_attested,
        split_enabled,
        tokenizer,
    )
}

#[cfg(test)]
#[test]
fn dp_ep_batch_cap_uses_only_lockstep_graphs() {
    assert_eq!(dp_ep_batch_cap(64, 64, None, Some(32)).unwrap(), 32);
    assert_eq!(dp_ep_batch_cap(64, 64, Some(8), Some(32)).unwrap(), 8);
    assert_eq!(dp_ep_batch_cap(32, 64, Some(64), None).unwrap(), 32);
    assert_eq!(dp_ep_batch_cap(64, 8, None, Some(32)).unwrap(), 8);
    for alias in ["decode", "decode_step"] {
        let dense = dp_ep_dense_width(alias);
        assert_eq!(dp_ep_batch_cap(64, 64, dense, Some(32)).unwrap(), 32);
        assert!(dp_ep_batch_cap(64, 64, dense, None).is_err());
    }
    assert!(dp_ep_batch_cap(64, 32, None, None).is_err());
}

fn persist_dp_ep_duration_cache_on_exit(
    binding: Option<&crate::rank_group::duration_cache::DurationCacheBinding>,
    context_dead: bool,
) {
    let Some(world) = crate::rank_group::installed_ref() else {
        return;
    };
    let Some(outcome) = crate::rank_group::duration_cache::save_dp_ep_duration_cache_on_exit(
        binding,
        world,
        context_dead,
    ) else {
        return;
    };
    let target = binding
        .map(|b| b.path.display().to_string())
        .unwrap_or_default();
    match outcome {
        crate::rank_group::duration_cache::CacheSaveOutcome::Saved { entries } => {
            serve_out!("[    OK    ] DurationCache.  saved {entries} graph curve(s) to {target}");
        }
        crate::rank_group::duration_cache::CacheSaveOutcome::SkippedEmpty => {}
        other => {
            serve_err!("[  warn  ] DurationCache.  save skipped ({other:?}) for {target}");
        }
    }
}

/// Proven joiner prefill chunk for continuous admission (#415).
pub(crate) const DEFAULT_ADMISSION_PREFILL_CHUNK: usize = 2048;

/// `ember serve`: load once, then answer requests over HTTP.
#[allow(clippy::too_many_arguments)]
pub(crate) fn serve(
    package: &Path,
    publisher: &Path,
    gpu: i32,
    rank: Option<usize>,
    hygiene: KvHygiene,
    _contract_mode: bool,
    engram_choice: crate::engram_delivery::EngramMode,
    engram_placement: &ember_core::engram::EngramPlacementPolicy,
    no_thinking: bool,
    api_keys: Option<&std::sync::Arc<super::api_keys::ApiKeys>>,
    request_log: Option<&Path>,
    capture_dir: Option<&Path>,
    capture_max_bytes: u64,
    cors_origins: &[String],
    prefix_cache: bool,
    allow_ignore_eos: bool,
    allow_test_requests: bool,
    greedy: bool,
    // Run the boot self-test before any client is served. `Off` leaves the
    // boot byte-identical to the pre-self-test path.
    self_test: crate::serve::self_test::Handle,
    prefill_chunk: Option<usize>,
    prefill_batch: PrefillBatch,
    kindle: crate::kindle::Mode,
    overlay: Option<&crate::overlay::Overlay>,
    max_batch: usize,
    // Dense wave scheduler. `serial` is #272's one-request-per-wave path;
    // `batched` is the failing multi-row arm (docs/169); `per-lane` keeps the
    // wide wave and launches one `decode1` per lane.
    decode_wave: DecodeWave,
    // Diagnostic determinism mode. Off by default; when set, the scheduling and
    // boot state below are forced and the normal path is byte-identical.
    // `full` additionally inserts the D2 departure fence (`docs/498` §3.2).
    deterministic: Option<crate::deterministic::Level>,
    // Runtime control for package-declared `--ep-shadow-experts` (`david/ember#2479`).
    ep_shadow_mode: crate::dual_mode::shadow_eplb::EpShadowMode,
    // Diagnostic teacher-forcing for `/v1/completions`; refuses
    // `forced_tokens` everywhere else. Off by default.
    diagnostic_forced_decode: bool,
    batch_settle_us: u64,
    batch_hold_us: u64,
    wave_settle_us: u64,
    // The adaptive wave gather: the quiet gap after the last head arrival and
    // the cap from the first arrival. Both zero under `--deterministic`.
    wave_quiet_gap_us: u64,
    wave_gather_cap_us: u64,
    admission_mode: crate::continuous::AdmissionMode,
    max_queue: usize,
    max_connections: Option<usize>,
    http_read_timeout: u64,
    sse_keepalive: u64,
    // How long one rank may wait at the world launch gate for its peers. The
    // serving default is 30 s; the old literal was 600 s, which turned a
    // desynchronised world into a ten-minute stall.
    launch_gate_timeout_ms: u64,
    cache_gib: u64,
    kv_pool_pages: usize,
    snapshot_rows_cap: u64,
    warm_restart: Option<crate::warm_restart::Config>,
    bind: &str,
    namespace: &str,
    port: u16,
    prefix_tokens: Option<usize>,
    max_new_tokens: Option<i64>,
    temperature: f32,
    audio_silence_rms: f32,
    top_p: f32,
    top_k: i32,
    peer: &[String],
    rendezvous_bind: std::net::SocketAddr,
    rendezvous_timeout_ms: u64,
    gpus: Option<Vec<i32>>,
    admission: ember_core::payload2::AdmissionOptions,
) -> Result<()> {
    // Install the SIGINT disposition before any listener or rank thread starts.
    // A server launched as a background job inherits SIGINT ignored; without
    // this call `kill -INT` never reached Ember (replay 7, #360 receipt).
    shutdown::install()?;
    // Deterministic diagnostic mode: every scheduling input below is forced to
    // the value that makes the boot a function of the request sequence. The
    // default path shadows nothing and stays byte-identical.
    let deterministic_level = deterministic;
    let deterministic = deterministic.is_some();
    let deterministic_full = deterministic_level.is_some_and(crate::deterministic::Level::is_full);
    if deterministic {
        if deterministic_full && crate::logits_gather::verify_enabled() {
            config_bail!(
                "Determinism. full cannot combine with EMBER_LOGITS_VERIFY=1: the verify arm \
                 inserts a second package AllGatherHeadsLaunch after the departure-fence plan \
                 is built, so that collective would run outside the plan; unset it or use \
                 --deterministic host"
            );
        }
        serve_err!(
            "[  warn  ] Determinism. speculation -> off (speculative drafts are not a \
             deterministic control)"
        );
        serve_err!(
            "[  warn  ] Determinism. prefix/session cache -> off (a restore changes the \
             prefill boundary)"
        );
        if kv_pool_pages != 0 {
            serve_err!(
                "[  warn  ] Determinism. --kv-pool-pages {kv_pool_pages} -> 0 (static windows \
                 keep page ids a function of the slot)"
            );
        }
        if admission_mode.is_continuous() {
            serve_err!(
                "[  warn  ] Determinism. --admission continuous -> wave (a join changes the live \
                 lane set mid-step)"
            );
        }
        serve_out!(
            "[    OK    ] Determinism. one wave at a time · canonical request order · one prefill \
             at a time · no prefix/session cache · no MTP · no cohort prefill · no KV pool · \
             boot zeroing forced and fenced"
        );
        if deterministic_full {
            serve_out!(
                "[    OK    ] Determinism. D2 departure fence: world 4 · monotonic 64-bit \
                 counters · spin bound {} cycles",
                ember_core::deterministic::fence::SPIN_LIMIT_CYCLES
            );
        }
    }
    // `strict` withholds physical page 0 and changes no arithmetic, but it is a
    // different memory map; the deterministic control is `boot` (clear every
    // mapped byte once, then fence). A caller that asked for `strict` is told.
    if deterministic && hygiene == KvHygiene::Strict {
        serve_err!("[  warn  ] Determinism. --kv-hygiene strict -> boot (page 0 stays leased)");
    }
    let hygiene = if deterministic {
        KvHygiene::Boot
    } else {
        hygiene
    };
    // The speculative ladder is how a capable package is served; the boot
    // falls back to the dense ladder when the package has no signed
    // speculative graph. `--deterministic` is the only retained dense control.
    let mtp = !deterministic;
    // `--prefix-cache` is the operator's legacy single-entry control. Keep
    // that raw choice for the per-rank recursion below; the effective resident
    // reuse used by this boot is the legacy entry OR the default block-chain
    // session cache. `--deterministic` keeps its uncached diagnostic boot.
    let legacy_prefix_cache = prefix_cache && !deterministic;
    let mut session_cache_enabled = !deterministic && !legacy_prefix_cache;
    let mut prefix_cache = legacy_prefix_cache || session_cache_enabled;
    let prefill_batch = if deterministic {
        PrefillBatch::Off
    } else {
        prefill_batch
    };
    let kv_pool_pages = if deterministic { 0 } else { kv_pool_pages };
    let admission_mode = if deterministic {
        crate::continuous::AdmissionMode::Wave
    } else {
        admission_mode
    };
    let batch_settle_us = if deterministic { 0 } else { batch_settle_us };
    let batch_hold_us = if deterministic {
        DETERMINISTIC_HOLD_US
    } else {
        batch_hold_us
    };
    let batch_settle_mode = crate::admission::SettleMode::Adaptive;
    let wave_settle_us = if deterministic { 0 } else { wave_settle_us };
    let wave_settle_mode = crate::admission::SettleMode::Adaptive;
    // The adaptive gather is a clocked cohort decision, so the deterministic
    // control removes it as well; `--wave-settle-us 0` alone already takes
    // whatever is queued.
    let wave_quiet_gap_us = if deterministic { 0 } else { wave_quiet_gap_us };
    let wave_gather_cap_us = if deterministic { 0 } else { wave_gather_cap_us };
    // The effective reuse above turns the existing prefix page/state machinery
    // on for the block-chain session cache; the legacy --prefix-cache spelling
    // keeps its single-entry control.
    // The warm restart is a store over the resident session cache. It is
    // deliberately single-rank in this slice: the record layout names a rank,
    // and the SIGINT park has no step-0 admission plan to agree its shards
    // (the checkpoint tier below does).
    let mut warm_restart = if deterministic {
        if warm_restart.is_some() {
            serve_err!(
                "[  NOTE  ] Warm restart. disabled: --deterministic forces the cache and pool off"
            );
        }
        None
    } else {
        warm_restart
    };
    if warm_restart.is_some() && !session_cache_enabled {
        config_bail!(
            "--warm-restart-dir requires the resident session cache; --prefix-cache selects \
             the legacy single-entry path, which keeps no record to park"
        );
    }
    warm_restart = if warm_restart.is_some()
        && (gpus.is_some()
            || rank.is_some()
            || !peer.is_empty()
            || crate::rank_group::installed().is_some())
    {
        serve_err!(
            "[  NOTE  ] Warm restart. single-rank store only; disabled on this multi-rank boot"
        );
        None
    } else {
        warm_restart
    };
    // An external rank child or peer world runs one process per rank, where
    // this process cannot see the peers' reservations. The host tier publishes
    // only into the step-0 admission plan, so keep it off there; a same-process
    // `--gpus` world is the shape that plan covers.
    let external_rank = rank.is_some() && crate::rank_group::installed().is_none();
    // `ember serve` always stages request frames from the package's signed
    // declarations (`PackageContracts::load_signed`); a package without them
    // refuses boot instead of serving an empty frame.
    let contract_mode = true;
    // A bounded accept front whose permits are below the admission bounds
    // cannot even tell a client to wait: the queue plus the wave occupy every
    // permit. The default keeps those two bounds plus headroom, with the
    // historical 64 floor, so the boot warning never fires on defaults.
    let connections_requested = max_connections;
    let connections_derived = connections_requested.is_none();
    let max_connections = connections_requested
        .unwrap_or_else(|| default_max_connections(max_queue.max(1), max_batch));
    if let Some(devices) = gpus {
        // One process, N rank servers, one lockstep gate. Each rank is an
        // ordinary `serve` call on its own device and internal port; the world
        // front is the only surface a client sees, and it publishes nothing
        // until every rank agreed.
        if rank.is_some() {
            config_bail!("--gpus runs every rank in this process; do not also pass --rank");
        }
        if !peer.is_empty() {
            config_bail!(
                "--gpus is a same-process world and uses its own lockstep gate; --peer is the                  separate-process rendezvous and cannot be combined with it"
            );
        }
        // A one-device world is a valid front: it is how the seconds-scale
        // single-5090 continuous A/B reaches the same `world_proxy` admission
        // path as a four-rank boot. It adds one loopback hop, not a second
        // rank.
        let world = crate::rank_group::install(
            devices.clone(),
            std::time::Duration::from_millis(launch_gate_timeout_ms),
            request_log.is_some() || capture_dir.is_some(),
        )
        .map_err(crate::serve::config_refusal)?;
        if let Some(state) = self_test.state() {
            world.install_self_test(std::sync::Arc::clone(state));
        }
        let internal: Vec<u16> = (0..devices.len())
            .map(|rank| {
                port.checked_add(1 + rank as u16).ok_or_else(|| {
                    anyhow::anyhow!(
                        "--port {port} leaves no room for {} internal ranks",
                        devices.len()
                    )
                })
            })
            .collect::<Result<Vec<_>>>()
            .map_err(crate::serve::config_refusal)?;
        serve_out!(
            "[    OK    ] World.  {} ranks on devices {:?}; internal ports {:?}; launch gate {} ms",
            devices.len(),
            devices,
            internal,
            launch_gate_timeout_ms
        );
        // Before any rank thread exists: resolve NUMA placement so each rank
        // pins itself below before it opens its context
        // (docs/numa-placement-998.md).
        let placement = crate::serve::placement::WorldPlacement::resolve_world(&devices);
        if let Some(detail) = placement.summary() {
            if placement.degraded() {
                serve_err!("[  warn  ] Placement.  {detail}");
            } else {
                serve_out!("[    OK    ] Placement.  {detail}");
            }
        }
        // Before any rank calls `engram_resident::start`: the warm thread a
        // rank spawns reads this to pin itself to the cards' node.
        crate::serve::placement::install_engram_placement(&devices);
        let placement = &placement;
        // Before any rank or front socket exists: every lane holds sockets on
        // every rank in this one process, and a refused rank connect aborts
        // the world.
        #[cfg(unix)]
        crate::serve::open_files::ensure_open_files(max_queue.max(1), devices.len());
        crate::va_guard::set_expected_ranks(devices.len());
        return std::thread::scope(|scope| -> Result<()> {
            // Keep every rank handle: a rank's late configuration refusal
            // (a bad package, an occupied internal port) must reach `main` as
            // the typed marker, not only as the world abort it causes.
            let mut ranks = Vec::with_capacity(devices.len());
            for (rank, gpu) in devices.iter().enumerate() {
                let internal_port = internal[rank];
                let world = std::sync::Arc::clone(&world);
                let admission = admission.clone();
                let warm_restart = warm_restart.clone();
                let self_test = self_test.clone();
                let handle = crate::serve::spawn_rank(scope, rank, move || {
                    if let Some(warning) = placement.pin_rank(rank) {
                        serve_err!("[  warn  ] Placement.  {warning}");
                    }
                    run_rank_body(rank, &world, || {
                        serve(
                            package,
                            publisher,
                            *gpu,
                            Some(rank),
                            hygiene,
                            contract_mode,
                            engram_choice,
                            engram_placement,
                            no_thinking,
                            api_keys,
                            request_log,
                            capture_dir,
                            capture_max_bytes,
                            cors_origins,
                            legacy_prefix_cache,
                            allow_ignore_eos,
                            allow_test_requests,
                            greedy,
                            self_test.clone(),
                            prefill_chunk,
                            prefill_batch,
                            kindle,
                            overlay,
                            max_batch,
                            decode_wave,
                            deterministic_level,
                            ep_shadow_mode,
                            diagnostic_forced_decode,
                            batch_settle_us,
                            batch_hold_us,
                            wave_settle_us,
                            wave_quiet_gap_us,
                            wave_gather_cap_us,
                            admission_mode,
                            max_queue,
                            // Pass the operator's option unchanged: an omitted
                            // --max-connections stays derived on every rank,
                            // so the receipt keeps its `(derived: ...)` marker
                            // and every rank computes the same value.
                            connections_requested,
                            http_read_timeout,
                            sse_keepalive,
                            launch_gate_timeout_ms,
                            cache_gib,
                            kv_pool_pages,
                            snapshot_rows_cap,
                            warm_restart.clone(),
                            "127.0.0.1",
                            namespace,
                            internal_port,
                            prefix_tokens,
                            max_new_tokens,
                            temperature,
                            audio_silence_rms,
                            top_p,
                            top_k,
                            &[],
                            rendezvous_bind,
                            rendezvous_timeout_ms,
                            None,
                            admission,
                        )
                    })
                })
                .expect("spawning the rank thread");
                ranks.push(handle);
            }
            if let Some(probe) = crate::serve::dual_mode_probe::active_probe() {
                let mut config_error = None;
                let mut first_error = None;
                for handle in ranks {
                    match handle.join() {
                        Ok(Ok(())) => {}
                        Ok(Err(error)) => {
                            if error
                                .downcast_ref::<crate::serve::ConfigRefusal>()
                                .is_some()
                                && config_error.is_none()
                            {
                                config_error = Some(error);
                            } else if first_error.is_none() {
                                first_error = Some(error);
                            }
                        }
                        Err(_) => {
                            if first_error.is_none() {
                                first_error =
                                    Some(anyhow::anyhow!("a dual-mode probe rank thread panicked"));
                            }
                        }
                    }
                }
                if let Some(error) = config_error {
                    return Err(error);
                }
                if let Some(error) = first_error {
                    return Err(error);
                }
                return probe.emit_report_and_verify();
            }
            let outcome = crate::world_proxy::run(
                bind,
                port,
                &internal,
                world.clone(),
                max_batch,
                decode_wave.wave_width(max_batch),
                crate::world_proxy::GatherPolicy {
                    settle: std::time::Duration::from_micros(wave_settle_us),
                    mode: wave_settle_mode,
                    quiet_gap: std::time::Duration::from_micros(wave_quiet_gap_us),
                    cap: std::time::Duration::from_micros(wave_gather_cap_us),
                },
                admission_mode,
                max_queue,
                overlay,
            );
            if let Err(error) = &outcome {
                if shutdown::requested() {
                    // SIGINT is a requested stop: the front and every rank
                    // returned through their shutdown drain. Do not poison the
                    // world with a failure cause or print a FAIL line for it,
                    // but keep the returned cause: a real failure that
                    // coincided with the stop must not vanish.
                    serve_err!("[  STOP  ] Serve.  four-rank world stopped on SIGINT: {error:#}");
                } else {
                    // A front that cannot bind or time out must not leave four
                    // rank servers running behind a silent `thread::scope` join.
                    // Poison the world so their fronts return, and surface the
                    // real cause instead of hanging the process.
                    if error
                        .downcast_ref::<crate::serve::ConfigRefusal>()
                        .is_some()
                    {
                        world.abort_config_refusal(0, format!("world front failed: {error:#}"));
                    } else {
                        world.abort(0, format!("world front failed: {error:#}"));
                    }
                    serve_err!("[  FAIL  ] Serve.  {error:#}");
                }
            }
            // The front returns only after every rank stopped, so the joins
            // are complete here (the scope would join them anyway). A typed
            // configuration refusal from any rank outranks the world-abort
            // error it caused; a device/IO refusal stays exit 1.
            let mut config_error = None;
            for handle in ranks {
                if let Ok(Err(error)) = handle.join() {
                    if error
                        .downcast_ref::<crate::serve::ConfigRefusal>()
                        .is_some()
                        && config_error.is_none()
                    {
                        config_error = Some(error);
                    }
                }
            }
            if shutdown::requested() {
                Ok(())
            } else if let Some(error) = config_error {
                Err(error)
            } else {
                outcome
            }
        });
    }
    if let Some(reason) =
        continuous_world_refusal(admission_mode, crate::rank_group::installed().is_some())
    {
        config_bail!("{reason}");
    }
    // A direct boot owns its one card; a `--gpus` rank resolved the world's
    // Engram placement above, before any rank existed.
    if crate::rank_group::installed().is_none() {
        crate::serve::placement::install_engram_placement(&[gpu]);
    }
    // This is a direct boot: the handle's one state is this process's whole
    // self-test. A `--gpus` world returns above and carries the same handle
    // into every rank and its front.
    let self_test = self_test.into_state();
    // Parse the peer table before any package read or listener bind. An empty
    // list is the typed "no peer was named" refusal; malformed entries stop
    // here instead of reaching `boot_rank`.
    let boot = if peer.is_empty() {
        crate::session::RankBootMode::Required(None)
    } else {
        crate::session::RankBootMode::Required(Some(
            parse_peer_options(peer, rendezvous_bind, rendezvous_timeout_ms)
                .map_err(crate::serve::config_refusal)?,
        ))
    };
    let vmm: Option<ember_core::VmmPlan> = None;
    // Package validation, not device work. An incompatible package is
    // refused before the CUDA context exists or a cache page is mapped.
    let mtp_preflight = if mtp {
        Some(preflight_mtp(package, publisher, &admission).map_err(crate::serve::config_refusal)?)
    } else {
        None
    };
    let t0 = std::time::Instant::now();
    // The receipt book path is the calibration sidecar's directory; the
    // admission options move into the session loader.
    let receipt_cache = admission.receipts.clone();
    let mut s = crate::session::prepare_session_admitted(
        package,
        publisher,
        namespace,
        gpu,
        // Serve always uploads the payload; the loader verbs keep --skip-upload.
        false,
        vmm.as_ref(),
        &["tokenizer"],
        rank,
        boot,
        admission,
        kindle,
        overlay,
        deterministic_level,
    )?;
    crate::va_guard::note_rank_allocated();
    serve_out!(
        "[    OK    ] Load.  {:.1} GiB · {} modules · {:.1}s",
        ember_core::LoadPlan::gib(s.plan.stored_bytes),
        s.modules.len(),
        t0.elapsed().as_secs_f32()
    );
    if let Some(line) = crate::session::load_io_line(&s.load_io) {
        serve_out!("{line}");
    }
    // Cache mapping needs the final lane count: rows 0..=batch_cap are the only
    // dedicated state rows. The declared snapshot rows retain their logical ids
    // but borrow KV physical pages below. All serving declarations come from
    // the signed envelope: the old tail scan could be shadowed by bytes
    // appended after `flare.metadata`.
    let man_raw = s.man_raw.clone();
    let meta = s
        .pkg
        .metadata_of(&man_raw)
        .map_err(crate::serve::config_refusal)?;
    let parallelism = meta.parallelism().map_err(crate::serve::config_refusal)?;
    if let Some(world) = crate::rank_group::installed() {
        world
            .install_parallelism(parallelism)
            .map_err(crate::serve::config_refusal)?;
    } else if parallelism.is_dp_ep() {
        config_bail!("DP-EP serving requires a same-process --gpus world for the lockstep router");
    }
    if parallelism.is_dp_ep() && rank.unwrap_or(0) == 0 {
        serve_out!(
            "[    OK    ] Parallelism.  {} · {}",
            parallelism.concurrency_summary(s.plan.concurrency.max(1) as usize),
            parallelism.summary()
        );
    }
    let boot_shadow = crate::dual_mode::shadow_probe::init_boot_ep_shadow(
        &mut s,
        package,
        namespace,
        rank,
        &parallelism,
        ep_shadow_mode,
        deterministic,
    )?;
    let duration_cache_dir = if deterministic || overlay.is_some() {
        None
    } else {
        crate::rank_group::duration_cache::default_cache_dir(receipt_cache.as_deref())
    };
    let dp_ep_duration_cache = if parallelism.is_dp_ep() && rank.unwrap_or(0) == 0 {
        if let (Some(raw_path), Some(world)) = (
            duration_cache_dir.as_deref(),
            crate::rank_group::installed_ref(),
        ) {
            let device_arch = s
                .cuda
                .info()
                .ok()
                .as_ref()
                .map(crate::mtp_calibration::card_key)
                .unwrap_or_else(|| "unknown".to_string());
            let power_cap_w =
                crate::rank_group::duration_cache::detect_world_power_cap_w(world.gpus());
            crate::rank_group::duration_cache::boot_dp_ep_duration_cache(
                Some(raw_path),
                rank,
                true,
                deterministic,
                overlay.is_some(),
                world,
                &s.man_raw,
                &device_arch,
                power_cap_w,
            )
            .map(|(binding, outcome)| {
                match outcome {
                    crate::rank_group::duration_cache::CacheLoadOutcome::Loaded { seeded } => {
                        serve_out!(
                            "[    OK    ] DurationCache.  loaded {seeded} graph curve(s) from {} (world={}, arch={}, power_bucket={}W)",
                            binding.path.display(),
                            binding.key.world_size,
                            binding.key.device_arch,
                            binding.key.power_cap_bucket_w,
                        );
                    }
                    other => {
                        serve_out!(
                            "[  NOTE  ] DurationCache.  cold start ({other:?}) at {} (world={}, arch={}, power_bucket={}W)",
                            binding.path.display(),
                            binding.key.world_size,
                            binding.key.device_arch,
                            binding.key.power_cap_bucket_w,
                        );
                    }
                }
                binding
            })
        } else {
            None
        }
    } else {
        None
    };
    let contracts = crate::contract_stage::PackageContracts::load_signed(package, &meta)
        .map_err(crate::serve::config_refusal)?;
    if parallelism.supports_narrow_mode() {
        let sched = s.dir.scheduler.as_ref().ok_or_else(|| {
            crate::serve::config_refusal(anyhow::anyhow!(
                "dual-mode package declares dp_ep_narrow_lanes but carries no scheduler table"
            ))
        })?;
        let narrow_partition = crate::dual_mode::NarrowCatalogPartition::from_execution_graphs(
            &sched.graphs,
            &parallelism,
        )
        .map_err(crate::serve::config_refusal)?;
        crate::contract_stage::check_narrow_grammar_indexing(&contracts.model)
            .map_err(crate::serve::config_refusal)?;
        if let crate::mtp_serve::PackageEligibility::Unusable(refusal) =
            crate::mtp_serve::SpeculativeCatalog::classify_narrow(&contracts.model)
        {
            config_bail!("invalid narrow speculative catalog: {refusal}");
        }
        if let Some(cp_sharded) = parallelism.cp_sharded_kv_decode {
            if let crate::mtp_serve::PackageEligibility::Unusable(refusal) =
                crate::mtp_serve::SpeculativeCatalog::classify_cp_decode(
                    &contracts.model,
                    cp_sharded.group_size,
                )
            {
                config_bail!("invalid CP sharded-KV decode speculative catalog: {refusal}");
            }
        }
        if let Some(dm) = crate::rank_group::installed_ref().and_then(|w| w.dual_mode()) {
            dm.install_narrow_catalog(narrow_partition.clone())
                .map_err(crate::serve::config_refusal)?;
        }
        if rank.unwrap_or(0) == 0 {
            let signed_narrow = parallelism.narrow_max_lanes();
            let effective_narrow = crate::dual_mode::DualModePolicy::from_contract(&parallelism)
                .map_or(signed_narrow, |p| p.leave_above_lanes);
            if effective_narrow < signed_narrow {
                serve_out!(
                    "[    OK    ] Dual-mode.  narrow<={} (signed <={}) · {}",
                    effective_narrow,
                    signed_narrow,
                    narrow_partition.summary()
                );
            } else {
                serve_out!(
                    "[    OK    ] Dual-mode.  narrow<={} · {}",
                    effective_narrow,
                    narrow_partition.summary()
                );
            }
        }
    }
    // Graphs this build does not serve: `copy-speculative{B}x{W}` from recipes
    // #49, or any later export's graph outside every served name family. They
    // loaded with the package; no catalogue or ladder may select one. The
    // classifier is the same one the payload-2 preflight used, so this list is
    // exactly the set the validation skipped.
    if let Some(payload2) = meta.as_payload2() {
        for graph in payload2.unserved_graphs() {
            if (parallelism.supports_narrow_mode() && ember_core::is_narrow_graph_name(&graph.name))
                || (parallelism.supports_cp_sharded_kv_decode()
                    && ember_core::is_cp_decode_graph_name(&graph.name))
            {
                continue;
            }
            serve_out!(
                "[    NOTE  ] Graphs.   {} present, not used ({})",
                graph.name,
                graph.reason
            );
        }
    }
    // Decided from the package's graph contracts, not its name: an
    // `--mtp-only` export declares no `decode`/`decodeN` graph at all.
    let lockstep_dense = if parallelism.is_dp_ep() {
        contracts
            .model
            .graphs
            .iter()
            .filter(|graph| graph.kind == crate::contract_stage::kind::DECODE)
            .filter_map(|graph| dp_ep_dense_width(&graph.name))
            .max()
    } else {
        None
    };
    // The generic lookup accepts bare aliases. A DP-EP boot that can only
    // cover speculative lanes must also refuse requests that force dense.
    let dense_decode = (!parallelism.is_dp_ep() || lockstep_dense.is_some())
        && crate::serve::decode_graph_name_for(&contracts.model, 1).is_some();
    if !dense_decode {
        let speculative = matches!(
            crate::mtp_serve::SpeculativeCatalog::classify(&contracts.model),
            crate::mtp_serve::PackageEligibility::Eligible(_)
        );
        if let Some(refusal) =
            super::speculative_only::boot_refusal(super::speculative_only::BootFacts {
                dense_decode,
                deterministic,
                speculative,
            })
        {
            config_bail!("refusing the boot: {refusal}");
        }
        serve_out!(
            "[    NOTE  ] MTP.     package declares no dense decode graph covering a lane; every step runs on \
             the speculative catalog (width one where a dense step would run)"
        );
    }
    let model_id = contracts.serving_model_id.clone();
    let max_tokens = contracts.max_sequence_tokens;
    let serving_page_tokens = contracts.serving_page_tokens;
    require_declared_window(contract_mode, max_tokens).map_err(crate::serve::config_refusal)?;
    let serving_concurrency = s.plan.concurrency.max(1);
    if contracts.serving_concurrency != 0 && contracts.serving_concurrency != s.plan.concurrency {
        config_bail!(
            "the serving contract declares max_active {} but the execution block declares {}; \
             a package must not be served at a concurrency it did not sign",
            contracts.serving_concurrency,
            s.plan.concurrency
        );
    }
    if max_batch as u64 > serving_concurrency {
        if parallelism.is_dp_ep() {
            let summary = parallelism.concurrency_summary(serving_concurrency as usize);
            serve_out!(
                "[    NOTE  ] Batch.  --max-batch {max_batch} exceeds the package's {summary} request slots; capping"
            );
        } else {
            serve_out!(
                "[    NOTE  ] Batch.  --max-batch {max_batch} exceeds the package's {serving_concurrency} request slots; capping"
            );
        }
    }
    // A batched wave cannot exceed the widest declared decodeN: it would
    // stage more rows than the graph computes (the P0 uncomputed-lane
    // corruption). An MTP boot may also use the catalog's captured
    // speculative batch, which does not run the dense decode graph.
    let (batch_cap, graph_bound) = if parallelism.is_dp_ep() {
        let fused = match mtp_preflight.as_ref() {
            Some(crate::mtp_serve::PackageEligibility::Eligible(catalog)) => {
                let width = catalog.graphs().iter().map(|graph| graph.graph.batch).max();
                if width.is_none() {
                    config_bail!(
                        "DP-EP lockstep execution does not support split-only speculative graphs"
                    );
                }
                width
            }
            _ => None,
        };
        let cap = dp_ep_batch_cap(
            serving_concurrency as usize,
            max_batch,
            lockstep_dense,
            fused,
        )?;
        if let Some(world) = crate::rank_group::installed_ref() {
            world
                .install_effective_max_batch(cap)
                .map_err(crate::serve::config_refusal)?;
            let mut wide_buckets: Vec<usize> = match mtp_preflight.as_ref() {
                Some(crate::mtp_serve::PackageEligibility::Eligible(catalog)) => {
                    let draft_batches: Vec<usize> = catalog
                        .planning_graphs()
                        .iter()
                        .filter(|g| g.graph.width > 1 && g.graph.drafts > 0)
                        .map(|g| g.graph.batch)
                        .collect();
                    if draft_batches.is_empty() {
                        catalog
                            .planning_graphs()
                            .iter()
                            .map(|g| g.graph.batch)
                            .collect()
                    } else {
                        draft_batches
                    }
                }
                _ => contracts
                    .model
                    .graphs
                    .iter()
                    .filter(|graph| graph.kind == crate::contract_stage::kind::DECODE)
                    .filter_map(|graph| dp_ep_dense_width(&graph.name))
                    .collect(),
            };
            wide_buckets.retain(|&b| b > 0 && b <= cap);
            world
                .install_dp_ep_wide_batch_buckets(wide_buckets)
                .map_err(crate::serve::config_refusal)?;
        }
        (
            cap,
            lockstep_dense
                .or(fused)
                .is_some_and(|width| width < max_batch),
        )
    } else {
        let spec_cap = mtp_preflight
            .as_ref()
            .and_then(|eligibility| match eligibility {
                crate::mtp_serve::PackageEligibility::Eligible(catalog) => {
                    Some(catalog.max_batch())
                }
                _ => None,
            });
        // A per-lane wave launches `decode1` once per lane.
        let dense_width = if decode_wave.per_lane() {
            None
        } else {
            decode_width(&contracts.model)
        };
        (
            batch_cap_with_spec(
                serving_concurrency as usize,
                dense_width,
                spec_cap,
                max_batch,
            ),
            dense_width.is_some_and(|width| width < max_batch) || spec_cap.is_some(),
        )
    };
    if max_batch > batch_cap && graph_bound {
        serve_out!(
            "[    NOTE  ] Batch.  --max-batch {max_batch} exceeds the widest usable decode/speculative batch; capping to {batch_cap}"
        );
    }
    // One layout for every launch on an MTP boot: Flare's
    // `state_slot = 1 + slot * execution_rows`. The dense and ABI-4 paths keep
    // the two-row geometry; an ABI-6 catalogue drives the block, including a
    // legal catalogue whose graphs all declare one row.
    let mtp_execution_block = mtp_preflight
        .as_ref()
        .and_then(|eligibility| match eligibility {
            crate::mtp_serve::PackageEligibility::Eligible(catalog) => {
                catalog.abi6().then(|| catalog.execution_rows())
            }
            _ => None,
        });
    let has_page_tables = s.plan.buffers.iter().any(|b| b.name == "page_tables");
    let auto_pool_initial = session_cache_auto_pool(
        kv_pool_pages,
        session_cache_enabled,
        contract_mode,
        contracts.model.cache.page_tokens,
        serving_page_tokens,
        has_page_tables,
    );
    // The state pool's row stride is one virtual row's bytes; both the
    // auto-clamp device reserve and the overflow tier's host rows size by it.
    let overflow_row_bytes = s
        .plan
        .buffers
        .iter()
        .find(|buffer| buffer.name == "state_pool")
        .and_then(|buffer| buffer.shape.get(1).copied())
        .filter(|stride| *stride > 0);
    let overflow_host_rows = overflow_row_bytes.map_or(0, |stride| {
        let degree = crate::rank_group::installed().map_or(1, |world| world.degree());
        let target_host_rows = super::cache_boot::default_host_overflow_rows_for_batch(batch_cap);
        super::cache_boot::boot_host_overflow_rows_for(target_host_rows, stride, degree)
    });
    let has_restore_graph = contracts
        .model
        .graphs
        .iter()
        .any(|graph| graph.kind == crate::contract_stage::kind::RESTORE);
    let has_resume_graph = crate::contract_stage::resume_graph_name(&contracts.model).is_some();
    let has_restore_and_resume = has_restore_graph && has_resume_graph;
    let mtp_serving_expected = mtp
        && matches!(
            mtp_preflight,
            Some(crate::mtp_serve::PackageEligibility::Eligible(_))
        );
    let reply_rows_expected = super::kv_boot::virtual_ring_reply_rows_allowed(
        deterministic,
        prefix_cache,
        session_cache_enabled,
        kv_pool_pages != 0 || auto_pool_initial,
        has_restore_graph,
        has_resume_graph,
        mtp_serving_expected,
        contracts.serving_snapshots > super::snapshot_overflow::TRANSFER_ROWS as u64,
        true,
    );
    // Only shrink the physical GPU snapshot ring to `AUTO_VIRTUAL_SNAPSHOT_RING_ROWS`
    // (33 rows = 32 hot + 1 transfer) when `reply_rows` will actually carve
    // `SnapshotOverflow`, host RAM has room for the boot-seed slice, AND the
    // required host overflow slabs are already pinned cleanly before any GPU
    // snapshot ring shrink or KV-plane mapping occurs. Any pin failure fails
    // closed to the full legacy physical snapshot ring (`384`/`768`) and full
    // `256`-row device overflow reserve.
    let mut prepinned_host_overflow: Option<super::cache_boot::PrepinnedHostOverflow> = None;
    let mut host_pin_failed_early = false;
    let mut overflow_host_rows_for_reserve = overflow_host_rows;
    let virtual_ring_host_rows = if reply_rows_expected
        && snapshot_rows_cap == 0
        && mtp_execution_block.is_some()
        && batch_cap >= super::kv_boot::AUTO_SNAPSHOT_CAP_MIN_BATCH
        && contracts.serving_snapshots > super::kv_boot::AUTO_VIRTUAL_SNAPSHOT_RING_ROWS
        && overflow_host_rows >= super::kv_boot::min_virtual_snapshot_host_rows(batch_cap)
    {
        let stride = overflow_row_bytes.unwrap_or(0);
        let seed_rows = crate::serve::kv_boot::boot_seed_host_overflow_rows(
            overflow_host_rows,
            batch_cap,
            stride,
            super::snapshot_overflow::HOST_SLAB_TARGET_BYTES,
        );
        let degree = crate::rank_group::installed().map_or(1, |world| world.degree()) as u64;
        let world_seed_bytes = seed_rows.saturating_mul(stride).saturating_mul(degree);
        let room_ok = seed_rows == 0
            || super::snapshot_overflow::host_pin_room(
                world_seed_bytes,
                ember_core::engram::resident::HostMemory::read(),
            )
            .is_ok();
        if room_ok && stride > 0 {
            let defer_host_pin = crate::engram_resident::placement_active();
            match super::cache_boot::prepin_virtual_ring_host_overflow(
                overflow_host_rows,
                batch_cap,
                stride,
                defer_host_pin,
            ) {
                Ok(prepinned) => {
                    prepinned_host_overflow = Some(prepinned);
                    overflow_host_rows
                }
                Err(error) => {
                    serve_err!(
                        "[  warn  ] Overflow. could not pre-pin host rows for virtual snapshot \
                         ring: {error:#}; keeping legacy physical snapshot ring and full device \
                         overflow reserve"
                    );
                    host_pin_failed_early = true;
                    overflow_host_rows_for_reserve = 0;
                    0
                }
            }
        } else {
            0
        }
    } else {
        0
    };
    let effective_snapshot_cap = crate::serve::kv_boot::auto_snapshot_rows_cap_with_host_overflow(
        contracts.serving_snapshots,
        snapshot_rows_cap,
        batch_cap,
        mtp_execution_block,
        prefix_cache && (kv_pool_pages != 0 || auto_pool_initial),
        virtual_ring_host_rows,
    );
    let snapshots = configured_snapshots_for(
        contracts.serving_snapshots,
        effective_snapshot_cap,
        batch_cap,
        mtp_execution_block,
    );
    // The automatic session cache must not make a package unbootable that the
    // previous no-reuse default served: a declared shared ring with fewer than
    // two rows above the live block cannot hold resident checkpoint entries.
    // Fall back to the no-reuse path for the automatic arm only; an explicit
    // --prefix-cache or --snapshot-rows keeps its typed geometry refusal, and a
    // page-size disagreement between the signed contracts still refuses below.
    if session_cache_enabled
        && snapshot_rows_cap == 0
        && snapshots <= i64::MAX as u64
        && snapshot_ring_for_boot(true, snapshots, batch_cap, mtp_execution_block).is_err()
    {
        serve_err!(
            "[  NOTE  ] Cache.  this package's declared snapshot ring cannot hold the resident \
             cache; the plain boot keeps the no-reuse path"
        );
        session_cache_enabled = false;
        prefix_cache = false;
        if warm_restart.is_some() {
            serve_err!(
                "[  NOTE  ] Warm restart. disabled: this package's declared snapshot ring \
                 cannot hold the resident cache"
            );
            warm_restart = None;
        }
    }
    // The session cache leases through the fixed KV pool by default. The
    // pool is the only allocator that can hand a request's suffix pages to the
    // resident entry, so without it a hit can restore but never grow. This is
    // an allocator choice over the pages the package already maps, not a
    // second KV allocation; an explicit --kv-pool-pages always wins.
    let auto_pool_possible = session_cache_enabled && auto_pool_initial;
    // The session cache with no explicit capacity must never keep the static
    // path silently: the note below names the package fact that stopped the
    // auto arm. Only the missing-prerequisite arm has no `kv_pool_boot` error
    // to borrow, so this is computed here and printed with the other two.
    let auto_pool_blocker = if session_cache_enabled && kv_pool_pages == 0 && !auto_pool_possible {
        session_cache_auto_pool_blocker(
            contract_mode,
            contracts.model.cache.page_tokens,
            serving_page_tokens,
            has_page_tables,
        )
    } else {
        None
    };
    if session_cache_enabled
        && snapshot_rows_cap == 0
        && effective_snapshot_cap > 0
        && snapshots < contracts.serving_snapshots
    {
        serve_out!(
            "[    NOTE  ] Cache.  auto-capped dedicated device snapshot ring {} -> {} rows \
             for max_batch {} to preserve KV pool (--snapshot-rows overrides)",
            contracts.serving_snapshots,
            snapshots,
            batch_cap
        );
    }
    let cache_state_rows = cache_state_rows_for(
        contract_mode,
        batch_cap,
        snapshots,
        if kv_pool_pages != 0 || auto_pool_possible {
            1
        } else {
            0
        },
        prefix_cache,
        mtp_execution_block,
    )
    .map_err(crate::serve::config_refusal)?;

    let pre_cache_graph_seed = super::cache_boot::pre_cache_graph_seed_eligible(
        contract_mode,
        vmm.is_some(),
        crate::session::plan_is_reference_layout(&s.plan),
    );
    // Overlap CPU/disk boot stages (Payload-2 Engram catalog + resident scales,
    // tokenizer hash/parse, and grammar-engine compilation) with CUDA VMM cache
    // mapping and boot-time KV zeroing (or, on pre-cache contract boots, with
    // mailbox setup before graph pre-instantiation). `Drop` joins any unconsumed
    // worker cleanly if an earlier boot gate fails.
    let mut boot_overlap = super::boot_overlap::BootOverlap::spawn(
        &mut s.pkg,
        &meta,
        &s.plan,
        &contracts,
        rank,
        engram_choice,
        engram_placement,
        contract_mode,
        crate::rank_group::installed(),
    );

    let has_exact_snapshot_ring = cache_state_rows.is_none_or(|sr| {
        sr.rows.saturating_sub(sr.execution) > super::snapshot_overflow::TRANSFER_ROWS as u64
    });
    let exact_overflow_prereqs = cache_gib == 0
        && !deterministic
        && prefix_cache
        && session_cache_enabled
        && (kv_pool_pages != 0 || auto_pool_possible)
        && has_exact_snapshot_ring
        && has_restore_and_resume;

    let allow_default_auto_host_vmm = cache_gib == 0
        && !deterministic
        && prefix_cache
        && session_cache_enabled
        && (kv_pool_pages != 0 || auto_pool_possible);
    // Pre-create the async Two-Tier Host-NUMA VMM copy stream strictly before
    // either early or post-seed `map_boot_cache_planes` claims remaining VRAM,
    // so `VmmTierRuntime` never fails `cuStreamCreate: out of memory` under
    // tight `POST_GRAPH_FREE_MARGIN`.
    if crate::session::vmm_tier::HostVmmTierConfig::from_env_with_default_auto(
        allow_default_auto_host_vmm,
    )
    .is_ok_and(|cfg| cfg.enabled())
    {
        s.vmm_copy_stream = Some(crate::session::vmm_controller::VmmCopyStream::create(
            std::rc::Rc::clone(&s.cuda),
        )?);
    }

    let early_mapped = if !pre_cache_graph_seed {
        let early_overflow_reserve = super::kv_boot::device_overflow_reserve_bytes_for_boot(
            exact_overflow_prereqs && mtp_execution_block.is_some(),
            overflow_row_bytes,
            s.cuda.mem_info().ok().map(|(free, _)| free),
            crate::session::PLANE_FREE_MARGIN,
            overflow_host_rows_for_reserve,
        );
        let early_vmm_ctx = crate::session::vmm_tier::HostVmmBootContext {
            allow_default_auto: allow_default_auto_host_vmm,
            planned_engram_host_bytes:
                crate::session::vmm_tier::planned_engram_host_bytes_for_metadata(
                    &meta,
                    rank,
                    engram_choice,
                    engram_placement,
                ),
        };
        Some(super::cache_boot::map_boot_cache_planes(
            &mut s,
            vmm.as_ref(),
            cache_gib,
            cache_state_rows,
            hygiene,
            rank,
            mtp_execution_block,
            crate::session::PLANE_FREE_MARGIN.saturating_add(early_overflow_reserve),
            ep_shadow_mode,
            early_vmm_ctx,
        )?)
    } else {
        None
    };

    let names: Vec<String> = crate::DEFAULT_SEQUENCE
        .split(',')
        .map(|g| g.trim().to_string())
        .collect();
    let name_refs: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
    // A contract server derives each request's ladder, so it cannot know the graph
    // list up front and must not instantiate the reference package's default
    // sequence - `init1` may not even exist in this package. Graphs are built on
    // demand instead.
    let built = if contract_mode {
        std::collections::BTreeMap::new()
    } else {
        build_graphs(&mut s, &name_refs, namespace)?
    };

    // A contract-only server needs no capture: the frame for each request is
    // derived from the package's own graphs. The template stays as an empty frame
    // so the resume path's bookkeeping has somewhere to look.
    let template = ember_core::Frame {
        writes: Vec::new(),
        launch_streams: Vec::new(),
        launches: 0,
        host: Vec::new(),
        unresolved: Vec::new(),
    };

    let stream = s.cuda.stream_create()?;
    // A separate stream for the lookahead readback: its copy waits on the
    // in-flight step's event, not on the prefetched graph on `stream`.
    let readback_stream = s.cuda.stream_create()?;
    // Pre-create the persistent speculative-upload and dual-mode P2P streams
    // and events here, before `kv_pool_boot` claims remaining VRAM down to
    // `POST_GRAPH_FREE_MARGIN`, so Wide->Narrow transitions and C1 uploads
    // never fail `cuStreamCreate: out of memory` under a full KV pool.
    let spec_upload_stream = Some(s.cuda.stream_create()?);
    let spec_consumer_event = Some(s.cuda.event_create_disable_timing()?);
    let spec_upload_event = Some(s.cuda.event_create_disable_timing()?);
    let dual_mode_p2p_stream = Some(s.cuda.stream_create()?);
    let dual_mode_phase1_event = Some(s.cuda.event_create_disable_timing()?);
    let hash_va = match ember_core::RequestFrame::address(&s.dir, "ple_hashes") {
        Some((dev, off)) => s
            .plan
            .allocations
            .iter()
            .find(|a| a.name == dev)
            .map(|a| a.va + off),
        None => None,
    };
    let metadata = s.pkg.metadata_of(&s.man_raw).ok();
    // The Engram catalog is parsed from whichever carrier declares it —
    // payload-2 `DeploymentBody.engram` (any table count, token-mapped or
    // GPU-indexed) or format-6 `ModelIndex.engram`. Two tables are the DSV41
    // shape and are staged together; the one-table `PleTable` below remains
    // the Qwen mailbox reader and the format-4 path.
    let (engram, mut prebuilt_engram_sources) = match boot_overlap.take_engram() {
        Some(super::boot_overlap::EngramOverlapOutcome::Ready { catalog, sources }) => {
            (Some(catalog), sources)
        }
        Some(super::boot_overlap::EngramOverlapOutcome::CatalogErr(error)) => {
            config_bail!("Engram catalog: {error}");
        }
        None => match metadata.as_ref().map_or(Ok(None), |m| match m {
            // Each rank stages its own span of a partitioned table: rank 1's
            // device ids run past rank 0's row count, so a catalog built from rank
            // 0's staging refuses them and hashes rank 0's heads on the host.
            ember_core::Metadata::P2(p2) => ember_core::engram::EngramCatalog::from_payload2(
                p2.as_ref(),
                rank.unwrap_or(0) as u32,
            )
            .map(Some),
            ember_core::Metadata::V6(f6) => ember_core::engram::EngramCatalog::from_format6_index(
                f6.index,
                &f6.data,
                f6.payload_len,
            ),
            ember_core::Metadata::V4(_) => Ok(None),
        }) {
            Ok(catalog) => (catalog, None),
            Err(error) => config_bail!("Engram catalog: {error}"),
        },
    };
    let engram_mode = engram_choice;
    if engram_mode.full() && !contract_mode {
        // The pre-change boot instantiates its graphs before the Engram
        // catalog is parsed, so the captured readiness waits would be lowered
        // as empty nodes. Full delivery is defined on the contract ladder,
        // which builds each graph after the delivery is armed.
        config_bail!(
            "--engram full (the default) requires --contract: the non-contract boot builds \
             its graphs before the Engram mailbox is armed; pass --engram skip for a \
             non-conformant diagnostic boot"
        );
    }
    serve_out!("[    OK    ] Engram.  --engram {}", engram_mode.receipt());
    if let Some(catalog) = &engram {
        serve_out!(
            "[    OK    ] Engram catalog.  {} table(s), layer(s) {:?}, {} token-map \
             entries, {}",
            catalog.tables.len(),
            catalog
                .tables
                .iter()
                .map(|table| table.layer)
                .collect::<Vec<_>>(),
            catalog.token_map.len(),
            if catalog.token_map.is_empty() {
                "GPU-indexed".to_string()
            } else {
                "host-hashed".to_string()
            }
        );
    }
    // Token-mapped catalogs hash on the host. Their scales become resident
    // now; the weight planes are mapped read-only, so a request reads rows
    // through the page cache and the boot's warm can pre-touch them. A
    // GPU-indexed catalog opens nothing under `--engram skip`; `full` opens
    // its row sources for the mailbox workers.
    let engram_boot = if let Some(sources) = prebuilt_engram_sources.take() {
        Some(sources.with_context(|| "opening the resident Engram scale planes")?)
    } else {
        match (&engram, metadata.as_ref()) {
            (Some(catalog), Some(ember_core::Metadata::P2(p2)))
                if crate::engram_delivery::boots_row_sources(engram_mode) =>
            {
                let shared = crate::rank_group::installed()
                    .map(|world| std::sync::Arc::clone(world.engram_planes()));
                Some(
                    ember_core::engram::EngramBootSources::open_shared_with_policy(
                        p2,
                        catalog,
                        shared.as_deref(),
                        engram_placement,
                    )
                    .with_context(|| "opening the resident Engram scale planes")?,
                )
            }
            _ => None,
        }
    };
    if let Some(boot) = &engram_boot {
        // Name the pages only when the scales really took the hugepage arm;
        // the default-off line stays byte-for-byte the one boot already logs.
        let huge = if boot.scale_huge_bytes > 0 {
            format!(
                " ({} GiB in 2 MiB pages)",
                ember_core::LoadPlan::gib(boot.scale_huge_bytes)
            )
        } else {
            String::new()
        };
        if boot.mapped_weight_bytes > 0 && boot.disk_weight_bytes > 0 {
            serve_out!(
                "[    OK    ] Engram planes.  hybrid placement: scales resident {:.2} GiB over \
                 {} table(s){huge}; RAM layers {:?} ({:.2} GiB mapped, warm {}); disk layers \
                 {:?} ({:.2} GiB direct I/O, {} B read at boot)",
                ember_core::LoadPlan::gib(boot.scale_bytes_read),
                boot.sources.len(),
                boot.placement.resident_layers(),
                ember_core::LoadPlan::gib(boot.mapped_weight_bytes),
                boot.resident.label(),
                boot.placement.disk_layers(),
                ember_core::LoadPlan::gib(boot.disk_weight_bytes),
                boot.weight_bytes_read,
            );
        } else if boot.mapped_weight_bytes > 0 {
            serve_out!(
                "[    OK    ] Engram planes.  scales resident {:.2} GiB over {} table(s){huge}; \
                 weight planes mapped {:.2} GiB ({} B read at boot, warm {})",
                ember_core::LoadPlan::gib(boot.scale_bytes_read),
                boot.sources.len(),
                ember_core::LoadPlan::gib(boot.mapped_weight_bytes),
                boot.weight_bytes_read,
                boot.resident.label()
            );
        } else {
            serve_out!(
                "[    OK    ] Engram planes.  scales resident {:.2} GiB over {} table(s){huge}; \
                 weight planes lazy on disk ({} B read at boot, warm {})",
                ember_core::LoadPlan::gib(boot.scale_bytes_read),
                boot.sources.len(),
                boot.weight_bytes_read,
                boot.resident.label()
            );
        }
    }
    let table = metadata
        .as_ref()
        .and_then(|m| ember_core::PleTable::from_metadata(m).ok());
    // The catalog and PLE table are copied out; release the manifest borrow so
    // the mailbox construction can take `&mut s` for streams and events.
    drop(metadata);
    // The residency pass starts either right after the mailbox's host pinnings
    // (below) or just before the listener bind, once the overflow tier has
    // pinned its host rows; `engram_warm_early` says which.
    let engram_planned_unwarmed_bytes = engram_boot
        .as_ref()
        .map_or(0, |boot| boot.mapped_weight_bytes);
    let (mut engram_resident_pass, mut engram_sources) = match engram_boot {
        Some(boot) => (Some(boot.resident), boot.sources),
        None => (None, Vec::new()),
    };
    // Full delivery owns the row sources in its mailbox workers. Off stages no
    // rows at all and zeroes the compact planes, so a dense decode cannot read
    // a previous request's Engram term.
    let mut engram_delivery = None;
    if let Some(catalog) = &engram {
        if engram_mode.full() {
            if engram_sources.len() != catalog.tables.len() {
                config_bail!(
                    "--engram full needs one opened Engram row source per table ({} of {}); \
                     this package's catalog has no payload-2 planes",
                    engram_sources.len(),
                    catalog.tables.len()
                );
            }
            s.engram_ready_events = catalog
                .tables
                .iter()
                .map(|table| table.buffers.ready_event.clone())
                .filter(|event| !event.is_empty())
                .collect();
            s.engram_ready_graphs = contracts
                .model
                .graphs
                .iter()
                // Prefill (4), Decode (5), Speculative (8), Mixed (9) and
                // ScoredPrefill (12): the official runtime's consuming kinds
                // (`helios/src/engram.rs:723-731`); plus TerminalPrefill (14),
                // the full prefill a terminal export launches. A graph outside
                // every served family is present/not used and never launches,
                // so it gets no readiness mailbox.
                .filter(|graph| {
                    let wide_consumer = ember_core::is_served_graph_name(&graph.name)
                        && !ember_core::is_narrow_graph_name(&graph.name)
                        && !ember_core::is_cp_decode_graph_name(&graph.name)
                        && !graph.name.starts_with("packed-proposal");
                    let narrow_consumer = parallelism.supports_narrow_mode()
                        && ember_core::strip_narrow_graph_prefix(&graph.name)
                            .is_some_and(|tail| !tail.starts_with("packed-proposal"));
                    let cp_decode_consumer = parallelism.supports_cp_sharded_kv_decode()
                        && ember_core::strip_cp_decode_graph_prefix(&graph.name)
                            .is_some_and(|(_, tail)| !tail.starts_with("packed-proposal"));
                    (wide_consumer || narrow_consumer || cp_decode_consumer)
                        && matches!(graph.kind, 4 | 5 | 8 | 9 | 12 | 14)
                })
                .map(|graph| graph.name.clone())
                .collect();
            crate::engram_delivery::zero_compact_planes(&s, catalog)?;
            let sources = std::mem::take(&mut engram_sources);
            engram_delivery = Some(crate::engram_delivery::MailboxDelivery::new(
                &mut s,
                catalog,
                sources,
                rank.unwrap_or(0),
            )?);
        } else if engram_mode.skip() {
            s.engram_ready_events.clear();
            s.engram_ready_graphs.clear();
            crate::engram_delivery::zero_compact_planes(&s, catalog)?;
            engram_sources.clear();
            serve_out!(
                "[    OK    ] Engram skip.  compact planes zeroed; no row delivery on any launch"
            );
        }
    }

    // Pre-create the host-tier D2H/H2D CUDA streams and events here, before
    // `kv_pool_boot` claims remaining VRAM down to `POST_GRAPH_FREE_MARGIN`,
    // so cold high-concurrency pressure never calls `cuStreamCreate` mid-serve
    // (#2516 c140896). Host-RAM pinned staging remains lazy until first park.
    let host_transfer_handles =
        if !external_rank && peer.is_empty() && prefix_cache && session_cache_enabled {
            Some(crate::session::host_transfer::HostTransferHandles::create(
                &s.cuda,
            )?)
        } else {
            None
        };

    // Start the residency pass here, while its planes are only just mapped
    // and the mailbox's host pinnings have landed, unless the overflow tier
    // below still pins host rows inline (`EMBER_ENGRAM_PLACEMENT=off`): the
    // planes' `mlock` contended with `cuMemHostAlloc` on `mm->mmap_lock`
    // write locks. Under the default `cards` placement those rows wait for the
    // warm, so the tokenizer, MTP, cache and KV-pool work below overlaps the
    // pass instead of running before it. On the DP4-EP4 package the pass was
    // the boot's last readiness gate: 12.0 s of faulting in 183 GiB that began
    // only after that work (david/ember#2008, comment 105020). The overflow
    // host-row count is read once per process from free host memory, which the
    // pass's `mlock` removes as it goes, so that reading is taken first. It
    // cannot wait for the tier, whose size is only known further down: a boot
    // without the tier memoises a count nobody reads.
    let engram_warm_early =
        engram_resident_pass.is_some() && crate::engram_resident::placement_active();
    if engram_warm_early {
        let degree = crate::rank_group::installed().map_or(1, |world| world.degree());
        if let Some(stride) = overflow_row_bytes {
            let target_host_rows =
                super::cache_boot::default_host_overflow_rows_for_batch(batch_cap);
            if target_host_rows == super::snapshot_overflow::DEFAULT_HOST_OVERFLOW_ROWS {
                let _ = boot_host_overflow_rows(stride, degree);
            } else {
                let _ = super::cache_boot::boot_host_overflow_rows_for(
                    target_host_rows,
                    stride,
                    degree,
                );
            }
        }
        if let Some(resident) = engram_resident_pass.take() {
            crate::engram_resident::start(resident);
        }
        super::snapshot_overflow::note_engram_started();
    }

    let (tokenizer, tokenizer_digest) = match boot_overlap.take_tokenizer() {
        Some(result) => result.map_err(crate::serve::config_refusal)?,
        None => {
            let mut load_tokenizer =
                || -> Result<(std::sync::Arc<ember_core::Tokenizer>, [u8; 32])> {
                    let blob = s.pkg.read_blob("tokenizer")?;
                    super::boot_overlap::parse_tokenizer_bytes(&blob)
                };
            if let Some(world) = crate::rank_group::installed() {
                world
                    .boot_tokenizer(load_tokenizer)
                    .map_err(crate::serve::config_refusal)?
            } else {
                load_tokenizer().map_err(crate::serve::config_refusal)?
            }
        }
    };
    // `mtp_preflight` refused an incompatible package before any device work.
    // The session then verified the signature and built the plan it actually
    // mapped; validate the verified declarations again so a file swap between
    // the two reads cannot serve extents the signature did not cover. A
    // preflight `Unusable` is an error, never a fallback.
    // A token-mapped Engram catalog is staged by this host; the package has no
    // `engram_<layer>_requests` mailbox for the captured program to name its
    // own packed positions. Wide multi-lane rounds then cannot place the draft
    // rows from the host, so the catalog keeps those cohorts at width one.
    // No arm stages Engram rows on the host any more: `full` delivers through
    // the mailbox workers and `skip` stages nothing. Wide speculative rounds
    // are therefore never restricted for a missing host row placement.
    let host_staged_engram = false;
    let mtp_catalog = match mtp_preflight {
        Some(crate::mtp_serve::PackageEligibility::Eligible(_)) => {
            let facts =
                crate::mtp_serve::SpecPackageFacts::from_metadata(&meta, tokenizer.id_space());
            match crate::mtp_serve::SpeculativeCatalog::validate_package(
                &contracts.model,
                &s.plan,
                &facts,
            ) {
                Ok(crate::mtp_serve::PackageEligibility::Eligible(catalog)) => {
                    crate::mtp_serve::require_abi4_records(&s.plan)?;
                    if catalog.has_split() {
                        serve_out!(
                            "[    OK    ] MTP.     {} speculative graph(s) (+{} split proposal, {} split verify), max batch {}, max width {}",
                            catalog.graphs().len(),
                            catalog.split_proposals().len(),
                            catalog.split_verifiers().len(),
                            catalog.max_batch(),
                            catalog.max_width()
                        );
                    } else {
                        serve_out!(
                            "[    OK    ] MTP.     {} speculative graph(s), max batch {}, max width {}",
                            catalog.graphs().len(),
                            catalog.max_batch(),
                            catalog.max_width()
                        );
                    }
                    use crate::mtp_serve::SpecSampler;
                    let legacy_directory;
                    let rank_zero = match meta.as_payload2() {
                        Some(p2) => &p2.directory,
                        None => {
                            legacy_directory = meta.directory()?;
                            &legacy_directory
                        }
                    };
                    let sampler = spec_sampler_from_rank_zero(
                        &mut s.pkg, &meta, &s.pk, namespace, rank_zero, &catalog,
                    )
                    .map_err(crate::serve::config_refusal)?;
                    match sampler {
                        SpecSampler::GatheredLogits => {}
                        SpecSampler::VocabularyUnfiltered => serve_out!(
                            "[    NOTE  ] MTP.     vocabulary-parallel verifier: unfiltered \
                             sampling only; 0 < top_k < V, top_p != 1 or min_p != 0 requires a \
                             dense decode graph"
                        ),
                        SpecSampler::VocabularyFiltered => serve_out!(
                            "[    NOTE  ] MTP.     vocabulary-parallel verifier: top_k, top_p \
                             and min_p supported on every speculative rung"
                        ),
                    }
                    Some(
                        catalog
                            .with_host_staged_engram(host_staged_engram)
                            .with_sampler(sampler),
                    )
                }
                Ok(crate::mtp_serve::PackageEligibility::NoSpeculativeGraphs) => {
                    config_bail!(
                        "refusing the speculative boot: the verified package declares no \
                         speculative graph although preflight saw one",
                    )
                }
                Ok(crate::mtp_serve::PackageEligibility::Unusable(refusal)) => {
                    config_bail!("refusing the speculative boot after verification: {refusal}")
                }
                Err(refusal) => {
                    config_bail!("refusing the speculative boot after verification: {refusal}")
                }
            }
        }
        Some(crate::mtp_serve::PackageEligibility::NoSpeculativeGraphs) => {
            match crate::mtp_serve::SpeculativeCatalog::classify(&contracts.model) {
                crate::mtp_serve::PackageEligibility::NoSpeculativeGraphs => {
                    serve_out!(
                        "[    NOTE  ] MTP.     package declares no usable speculative graph; \
                         requests use the dense ladder (no speculation is claimed)"
                    );
                    None
                }
                crate::mtp_serve::PackageEligibility::Unusable(refusal) => {
                    config_bail!("refusing the speculative boot after verification: {refusal}")
                }
                crate::mtp_serve::PackageEligibility::Eligible(_) => {
                    config_bail!(
                        "refusing the speculative boot: the verified package declares \
                         speculative graphs that preflight did not see; no silent dense fallback",
                    )
                }
            }
        }
        Some(crate::mtp_serve::PackageEligibility::Unusable(refusal)) => {
            config_bail!("refusing the speculative boot: {refusal}")
        }
        None => None,
    };
    let narrow_mtp_catalog = if parallelism.supports_narrow_mode() && mtp {
        let facts = crate::mtp_serve::SpecPackageFacts::from_metadata(&meta, tokenizer.id_space());
        match crate::mtp_serve::SpeculativeCatalog::validate_package_narrow(
            &contracts.model,
            &s.plan,
            &facts,
        ) {
            Ok(crate::mtp_serve::PackageEligibility::Eligible(catalog)) => {
                crate::mtp_serve::require_abi4_records(&s.plan)?;
                let wide_block = mtp_execution_block.unwrap_or(1);
                if catalog.abi6() && catalog.execution_rows() != wide_block {
                    config_bail!(
                        "narrow speculative catalog state_rows_per_request ({}) disagrees with \
                         wide execution block ({wide_block})",
                        catalog.execution_rows()
                    );
                }
                let legacy_directory;
                let rank_zero = match meta.as_payload2() {
                    Some(p2) => &p2.directory,
                    None => {
                        legacy_directory = meta.directory()?;
                        &legacy_directory
                    }
                };
                let sampler = spec_sampler_from_rank_zero(
                    &mut s.pkg, &meta, &s.pk, namespace, rank_zero, &catalog,
                )
                .map_err(crate::serve::config_refusal)?;
                if rank.unwrap_or(0) == 0 {
                    serve_out!(
                        "[    OK    ] Narrow MTP.  {} width-1/fused · {} split proposal · \
                         {} split verify · max batch {} · max width {}",
                        catalog.graphs().len(),
                        catalog.split_proposals().len(),
                        catalog.split_verifiers().len(),
                        catalog.max_batch(),
                        catalog.max_width(),
                    );
                }
                Some(
                    catalog
                        .with_host_staged_engram(host_staged_engram)
                        .with_sampler(sampler),
                )
            }
            Ok(crate::mtp_serve::PackageEligibility::NoSpeculativeGraphs) => None,
            Ok(crate::mtp_serve::PackageEligibility::Unusable(refusal)) => {
                config_bail!(
                    "refusing dual-mode boot: invalid narrow speculative catalog: {refusal}"
                )
            }
            Err(refusal) => {
                config_bail!(
                    "refusing dual-mode boot: invalid narrow speculative catalog: {refusal}"
                )
            }
        }
    } else {
        None
    };
    let cp_decode_mtp_catalog = if let Some(cp_sharded) = parallelism
        .cp_sharded_kv_decode
        .filter(|_| parallelism.supports_cp_sharded_kv_decode() && mtp)
    {
        let facts = crate::mtp_serve::SpecPackageFacts::from_metadata(&meta, tokenizer.id_space());
        match crate::mtp_serve::SpeculativeCatalog::validate_package_cp_decode(
            &contracts.model,
            &s.plan,
            &facts,
            cp_sharded.group_size,
        ) {
            Ok(crate::mtp_serve::PackageEligibility::Eligible(catalog)) => {
                crate::mtp_serve::require_abi4_records(&s.plan)?;
                let wide_block = mtp_execution_block.unwrap_or(1);
                if catalog.abi6() && catalog.execution_rows() != wide_block {
                    config_bail!(
                        "CP sharded-KV decode speculative catalog state_rows_per_request ({}) \
                         disagrees with wide execution block ({wide_block})",
                        catalog.execution_rows()
                    );
                }
                let legacy_directory;
                let rank_zero = match meta.as_payload2() {
                    Some(p2) => &p2.directory,
                    None => {
                        legacy_directory = meta.directory()?;
                        &legacy_directory
                    }
                };
                let sampler = spec_sampler_from_rank_zero(
                    &mut s.pkg, &meta, &s.pk, namespace, rank_zero, &catalog,
                )
                .map_err(crate::serve::config_refusal)?;
                if rank.unwrap_or(0) == 0 {
                    serve_out!(
                        "[    OK    ] CP{} Sharded-KV MTP.  {} width-1/fused · {} split proposal · \
                         {} split verify · max batch {} · max width {}",
                        cp_sharded.group_size,
                        catalog.graphs().len(),
                        catalog.split_proposals().len(),
                        catalog.split_verifiers().len(),
                        catalog.max_batch(),
                        catalog.max_width(),
                    );
                }
                Some(
                    catalog
                        .with_host_staged_engram(host_staged_engram)
                        .with_sampler(sampler),
                )
            }
            Ok(crate::mtp_serve::PackageEligibility::NoSpeculativeGraphs) => None,
            Ok(crate::mtp_serve::PackageEligibility::Unusable(refusal)) => {
                config_bail!(
                    "refusing dual-mode boot: invalid CP sharded-KV decode speculative catalog: {refusal}"
                )
            }
            Err(refusal) => {
                config_bail!(
                    "refusing dual-mode boot: invalid CP sharded-KV decode speculative catalog: {refusal}"
                )
            }
        }
    } else {
        None
    };
    // A zero-graph package is served dense in every respect. The field
    // controls cache reuse, prefix publication and the ladder branch, so
    // leaving it true would make the fallback differ from the same package
    // booted as a dense fallback (no cached prefix, `cached_tokens = 0`).
    let mtp_serving = mtp && mtp_catalog.is_some();
    // The cache's state mode. A speculation-capable boot writes and reads the
    // continuation namespace; a zero-graph package is dense in every respect
    // and must key exactly like the same package on the dense fallback.
    let continuation_mode = if mtp_serving {
        ContinuationMode::Mtp
    } else {
        ContinuationMode::Ordinary
    };
    // One-lane speculative rounds read 24 hashed Engram rows per table every
    // round. The pool turns that into a few concurrent O_DIRECT reads instead
    // of a sequential chain; it exists only on a speculative boot, so a dense
    // boot keeps exactly the threads and descriptors it had. A pool that
    // cannot open is a warning, not a boot failure: the round falls back to
    // the sequential staging it used before.
    let mtp_policy = if let Some(catalog) = &mtp_catalog {
        let policy = crate::mtp_serve::VerificationPolicy::for_catalog(catalog);
        serve_out!(
            "[    OK    ] MTP.     policy {} · {} draft token(s) · budget {} · alpha {}",
            if policy.adaptive { "adaptive" } else { "fixed" },
            policy.draft_tokens,
            if policy.max_verification_tokens == 0 {
                "captured".to_string()
            } else {
                policy.max_verification_tokens.to_string()
            },
            policy.alpha
        );
        policy
    } else {
        crate::mtp_serve::VerificationPolicy::default()
    };
    let image_bounds =
        crate::contract_stage::image_bounds(&contracts).map_err(crate::serve::config_refusal)?;
    let image_geometry =
        crate::contract_stage::image_geometry(&contracts).map_err(crate::serve::config_refusal)?;
    let vision_feature_slots = contracts.model.vision.feature_slots.max(1);
    let page_tokens = contracts
        .require_agreeing_page_tokens()
        .map_err(crate::serve::config_refusal)?;
    // The row bound an addressable sequence gets from `page_tables` applies
    // only when the plan has the buffer. `page_table_reach` answers 1 for an
    // absent buffer - a real row width, not a "no bound" sentinel - and a
    // contract/static-slice boot without the buffer must keep the declared
    // window (docs/368 §1.1), exactly as `kv_pool_boot` does.
    let declares_page_tables = s.plan.buffers.iter().any(|b| b.name == "page_tables");
    let page_table_reach = crate::session::page_table_reach(&s.plan);
    let page_table_row_bound = page_table_row_bound(&s.plan);
    let addressable_tokens =
        effective_context(max_tokens, page_table_row_bound, page_tokens as u64);
    // PX1's package content identity, built once from the verified package
    // facts so journal, planner ledger, and `PrefixBoot` share it without
    // repeating `content::derive`.
    let prefix_identity = super::cache_boot::derive_prefix_content_identity(
        &mut s,
        &meta,
        package,
        &contracts.serving_model_id,
        prefix_cache,
    )?;
    // A carried dense window can price a speculative probe on the first
    // request. The first real dense measurement replaces the prior.
    let (mut mtp_costs, cohort_reason) =
        crate::mtp_serve::seeded_dense_fallback(&mtp_policy, mtp_catalog.as_ref());
    // The package and card identities are computed once and only on an MTP
    // boot: the calibration sidecar and the measured-wide profile must prove
    // the same boot, and a dense boot keeps exactly its old work and I/O. A
    // profile keyed by the primary container hash instead of the signed
    // manifest digest is a foreign file, not a prior.
    let mtp_package_key = mtp_serving.then(|| crate::mtp_calibration::package_key(&s.man_raw));
    let mtp_card_key = if mtp_serving {
        s.cuda
            .info()
            .ok()
            .as_ref()
            .map(crate::mtp_calibration::card_key)
    } else {
        None
    };
    let mut measured_round_costs = crate::mtp_serve::RoundCosts::new();
    if rank.unwrap_or(0) == 0 && mtp_policy.adaptive && mtp_policy.draft_tokens == 7 {
        if let (Some(package), Some(card)) = (meta.as_payload2(), mtp_card_key.as_deref()) {
            let ranks = crate::rank_group::installed().map_or(1, |world| world.degree());
            measured_round_costs.calibrate_one_lane(package, card, ranks, &s.pk)?;
        }
    }
    let mtp_calibration = if mtp_serving {
        let package = mtp_package_key
            .as_deref()
            .expect("an MTP-serving boot keys its calibration");
        let card = mtp_card_key.as_deref();
        let eligible_card = card.filter(|_| dense_decode && meta.as_payload2().is_some());
        crate::mtp_calibration::boot(
            crate::mtp_calibration::Store::path(receipt_cache.as_deref(), package, eligible_card),
            package,
            card,
            &mut mtp_costs,
        )
    } else {
        None
    };
    // Every init/restore/snapshot row is validated against the launch's own
    // attribution (helios/src/scheduler.rs:2381-2397). A refused restore is a
    // refused hit that costs the full prefill it was meant to avoid; a refused
    // snapshot costs the turn's checkpoint. Both are counted and logged, and
    // the boot line names the counters before the first refusal. A
    // template-replay boot stages no contract row, so it prints nothing.
    if contract_mode {
        serve_err!(
            "[    OK    ] Cacheguard. state-transfer rows validated on every init, restore and \
             snapshot; a refused restore increments ember_prefix_refused_restores_total, a \
             world-suppressed checkpoint increments ember_prefix_refused_snapshots_total"
        );
    }
    // Choose the default only after the package's signed layout is known.
    let reference_layout = crate::session::plan_is_reference_layout(&s.plan);
    let prefill_policy = PrefillPolicy::for_layout(reference_layout);
    let prefill_chunk_explicit = prefill_chunk.is_some();
    let package_chunk =
        prefill_chunk.unwrap_or_else(|| contracts.default_prefill_chunk(reference_layout));
    let widest_prefill = contracts.widest_prefill_capacity(&s.plan);
    let prefill_chunk = crate::prefill_policy::effective_chunk(
        prefill_policy,
        package_chunk,
        widest_prefill,
        prefill_chunk_explicit,
    );
    let admission_prefill_chunk = DEFAULT_ADMISSION_PREFILL_CHUNK;
    if admission_mode.is_continuous() {
        if parallelism.is_dp_ep() {
            serve_out!(
                "[    OK    ] Admission.  continuous: joiner prefill chunk {}, boot chunk {}, \
                 width {}",
                admission_prefill_chunk,
                prefill_chunk,
                parallelism.concurrency_summary(max_batch)
            );
        } else {
            serve_out!(
                "[    OK    ] Admission.  continuous: joiner prefill chunk {}, boot chunk {}, \
                 width {}",
                admission_prefill_chunk,
                prefill_chunk,
                max_batch
            );
        }
    }
    crate::contract_stage::set_prefill_chunk(prefill_chunk);
    serve_out!(
        "[    OK    ] Prefill. policy {}, chunk {} ({} {}, widest captured rung {}), final chunk {}",
        prefill_policy.as_str(),
        prefill_chunk,
        if prefill_chunk_explicit {
            "operator --prefill-chunk"
        } else {
            "package default"
        },
        package_chunk,
        widest_prefill,
        "package ladder, prefill256 allowed"
    );
    let eos = contracts.eos_ids();
    // Selection reads the package's own authenticated declarations, and for a
    // raw official DeepSeek V4.1 export, the package tokenizer that must carry
    // the family's built-in markers. A shipped Qwen/GLM template is executed by
    // the embedded Jinja engine; an unknown or absent declaration is stored as
    // a typed refusal, never rendered ImStart.
    let chat = crate::chat_frontend::load(&mut s.pkg, &contracts, &tokenizer)?;
    let render = ember_core::RenderOptions {
        enable_thinking: if no_thinking { Some(false) } else { None },
        style: chat.style,
        ..ember_core::RenderOptions::default()
    };

    // Computed from the package's own contracts: a decode graph that binds a
    // sampling input stages it once for the whole batch, so mixed settings must
    // be refused at admission. Packages whose decode graphs bind none (every
    // store package today) keep honoring settings per lane.
    let decode_shared_sampling =
        contract_mode && crate::contract_stage::decode_binds_shared_sampling(&contracts);
    let (logprob_geometry, logprob_surface_error) = match crate::logprobs_claim::classify(&s.plan) {
        Ok(Some(_)) if !dense_decode => {
            // The proven writer rides the dense launches; this package has
            // none, and `run_mtp` reads no logprob rows
            // (docs/design/mtp-only-packages.md).
            let error = crate::logprobs_claim::SurfaceError::speculative_only();
            serve_err!(
                "[  warn  ] Logprobs disabled ({}): {}",
                error.code,
                error.detail
            );
            (None, Some(error))
        }
        Ok(Some(geometry)) => {
            match crate::logprobs_claim::prove(&mut s, namespace, &geometry, &contracts.model) {
                Ok(()) => {
                    serve_out!(
                    "[    OK    ] Logprobs. signed producer proven · top_k {} · {} lanes · table {} B",
                    geometry.top_k,
                    geometry.lanes,
                    geometry.table_bytes()
                );
                    (Some(geometry), None)
                }
                Err(error) => {
                    // Ordinary unconstrained requests can still be served. Any
                    // logprob request is refused before admission with this exact
                    // package defect; the table is never read.
                    serve_err!(
                        "[  warn  ] Logprobs disabled ({}): {}",
                        error.code,
                        error.detail
                    );
                    (None, Some(error))
                }
            }
        }
        Ok(None) => (None, None),
        Err(error) => {
            serve_err!(
                "[  warn  ] Logprobs disabled ({}): {}",
                error.code,
                error.detail
            );
            (None, Some(error))
        }
    };
    let prompt_logprob_surface =
        PromptLogprobSurface::from_parts(&s.plan.buffers, &contracts.model.graphs);
    match &prompt_logprob_surface {
        PromptLogprobSurface::Declared(geometry) => serve_out!(
            "[    NOTE  ] Logprobs. scored-prefill surface declared (top_k {}, fields {}, \
             capacity {}, graphs {}); not servable: no graph node writes {} (docs/87)",
            geometry.top_k,
            geometry.fields,
            geometry.capacity,
            geometry.graphs.join(", "),
            PROMPT_LOGPROBS_BUFFER
        ),
        PromptLogprobSurface::Malformed(detail) => {
            serve_err!("[  warn  ] Scored-prefill logprobs disabled: {detail}");
        }
        PromptLogprobSurface::Absent => {}
    }
    let logits_dump =
        crate::logprobs_live::LogitsDump::detect().map_err(crate::serve::config_refusal)?;
    let grammar = crate::grammar_serve::detect(
        &mut s,
        &contracts,
        namespace,
        boot_overlap.take_grammar_engine(),
    )
    .map_err(|error| {
        crate::serve::config_refusal(format!(
            "validating the package's grammar capability: {error:#}"
        ))
    })?;

    // On legacy/reference/VMM boots (`!pre_cache_graph_seed`), finalize the
    // snapshot ring, KV pool, overflow tier, and warm-restart state now; on
    // contract declared-plane boots those run right after pre-cache graph
    // instantiation so `cuMemGetInfo()` reflects all resident graph executables.
    let mut deferred_host_rows = None;
    let early_finalized = if let Some(mapped) = early_mapped.as_ref() {
        let mut finalized = super::cache_boot::finalize_boot_cache_state(
            &mut s,
            super::cache_boot::FinalizeBootCacheArgs {
                vmm: vmm.as_ref(),
                contracts: &contracts,
                mapped,
                prefix_identity: prefix_identity.as_ref(),
                contract_mode,
                prefix_cache,
                session_cache_enabled,
                deterministic,
                mtp_serving,
                self_test_enabled: self_test.is_some(),
                continuation_mode,
                engram_mode,
                namespace,
                tokenizer_digest,
                batch_cap,
                snapshots,
                snapshot_rows_cap,
                mtp_execution_block,
                page_tokens,
                serving_page_tokens,
                declares_page_tables,
                page_table_reach,
                max_tokens,
                addressable_tokens,
                prefill_chunk,
                kv_pool_pages,
                auto_pool_possible,
                auto_pool_blocker,
                hygiene,
                overflow_row_bytes,
                overflow_free_margin: crate::session::PLANE_FREE_MARGIN,
                prepinned_host_overflow: prepinned_host_overflow.take(),
                host_pin_failed_early,
                warm_restart: warm_restart.take(),
                rank,
            },
        )?;
        deferred_host_rows = finalized.deferred_host_rows.take();
        if let Some(resident) = engram_resident_pass.take() {
            crate::engram_resident::start(resident);
        }
        // A rank that started its pass early noted that above; every other rank
        // notes it here, with a pass or without. Each rank notes exactly once: a
        // deferred overflow pin trusts `wait_warm_end` only once the whole world
        // has installed its passes.
        if !engram_warm_early {
            super::snapshot_overflow::note_engram_started();
        }
        Some(finalized)
    } else {
        None
    };
    // Every flarepack cubin carries the whole kernel module; a package built
    // from a different packaging line may not. Decide once, not per build,
    // probing only modules whose catalog declares `attn_paged_kernel` (and
    // warming `kernel_meta.lane_funcs` on those modules).
    let lane_attn_available =
        s.kernel_meta
            .probe_lane_attn_available(&s.dir.catalog, &s.modules, |module| {
                s.cuda.function(module, "attn_prefill_kernel").ok()
            });
    if !lane_attn_available {
        serve_err!(
            "[  warn  ] Attention. this package exports no attn_prefill_kernel; \
             prefill uses the catalog's paged kernel"
        );
    }
    serve_out!(
        "[    OK    ] Attention. prefill lane kernel {}",
        if lane_attn_available {
            "available"
        } else {
            "absent"
        }
    );
    let decode_attn = DecodeAttn::Auto;
    let decode_step = DecodeStep::Package;
    let decode_exclude = DecodeExclusions::default();
    let prefill_split = 0usize;
    serve_out!(
        "[    OK    ] Attention. decode heads kernel available through this binary; \
         policy {}",
        decode_attn.as_str()
    );
    serve_out!(
        "[    OK    ] Decode wave.  policy {}: {}",
        decode_wave.as_str(),
        match decode_wave {
            DecodeWave::Cover => {
                "cheapest cover per step: one padded launch of the next captured width or an \
                 exact-width decomposition, priced by the seed table"
            }
            DecodeWave::Serial => "one request per generation wave (single-lane path)",
            DecodeWave::Batched => {
                "up to --max-batch lanes in one decodeN launch per exact captured width"
            }
            DecodeWave::PerLane => "up to --max-batch lanes, one decode1 launch per lane",
            DecodeWave::Padded => {
                "one decodeN launch per step: smallest captured width covering the live cohort"
            }
        }
    );
    if decode_wave.cover() {
        let widths = usable_widths(&contracts.model, &decode_exclude);
        if widths.is_empty() && decode_widths(&contracts.model).is_empty() {
            serve_err!(
                "[  warn  ] Decode cover.  the package declares no captured decodeN width; \
                 the cover keeps one lane-count group"
            );
        } else {
            let costs = crate::decode_cover::CoverCosts::new();
            let table = widths
                .iter()
                .map(|width| {
                    format!(
                        "{width}:{:.2}",
                        costs.micros(*width, *width) as f64 / 1000.0
                    )
                })
                .collect::<Vec<_>>()
                .join(" ");
            serve_out!(
                "[    OK    ] Decode cover.  table (ms per launch, seed) {table}; a single \
                 launch wins unless a decomposition is {}% cheaper",
                crate::decode_cover::SINGLE_LAUNCH_MARGIN_PCT
            );
            let ranges = crate::decode_cover::expected_ranges(batch_cap, &widths, &costs);
            let expected = ranges
                .iter()
                .map(|(low, high, cover)| {
                    let label = match cover {
                        Some(widths) => crate::decode_cover::cover_label(widths),
                        None => "refused".to_string(),
                    };
                    if low == high {
                        format!("{low}->{label}")
                    } else {
                        format!("{low}-{high}->{label}")
                    }
                })
                .collect::<Vec<_>>()
                .join(" ");
            serve_out!("[    OK    ] Decode cover.  expected launches {expected}");
        }
    }
    // The only source of a prefill graph's width is the signed execution table.
    // A `batch_capacity: 1` graph stages one prompt row set; this boot refuses
    // to pretend otherwise, and `require` turns the refusal into a boot error.
    let prefill_batches = s
        .dir
        .scheduler
        .as_ref()
        .map(|scheduler| BatchGraph::from_execution(&scheduler.graphs))
        .unwrap_or_default();
    let narrow_prefill_batches = if parallelism.supports_narrow_mode() {
        s.dir
            .scheduler
            .as_ref()
            .map(|scheduler| BatchGraph::from_execution_narrow(&scheduler.graphs))
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let prefill_shared_sampling = prefill_batch != PrefillBatch::Off
        && packed_prefill::packed_graphs_bind_shared_sampling(
            &prefill_batches,
            &contracts.model.graphs,
        );
    if prefill_batch != PrefillBatch::Off {
        if let Some(graph) = prefill_batches.first() {
            let width_tiers = crate::prefill_batch::PackedWidthTiers::build(&prefill_batches);
            serve_out!(
                "[    OK    ] Prefill batch.  {} wide prefill graph(s); smallest {} \
                 (batch {}, {}); cohorting: {}",
                prefill_batches.len(),
                graph.name,
                graph.batch,
                graph.tokens,
                width_tiers.boot_summary()
            );
        } else {
            serve_err!(
                "[  warn  ] Prefill batch.  {}",
                crate::prefill_batch::Refusal::NoWidePrefill.reason()
            );
        }
    }
    let mtp_confidence = s
        .plan
        .buffers
        .iter()
        .any(|buffer| buffer.name == "proposal_confidence");
    let mtp_split_enabled =
        if let Some(catalog) = mtp_catalog.as_ref().filter(|catalog| catalog.has_split()) {
            if parallelism.is_dp_ep() {
                // DP-EP elects a fixed verifier across owners, not a
                // confidence-selected verifier on the TP leader.
                false
            } else if !mtp_confidence {
                if !catalog.has_fused_draft() {
                    config_bail!(
                        "refusing the speculative boot: split speculative graphs require the \
                     proposal_confidence buffer"
                    );
                }
                serve_out!(
                    "[  NOTE  ] MTP.     split depth-by-confidence inactive: proposal_confidence \
                 absent; using fused packed graphs"
                );
                false
            } else {
                serve_out!(
                "[    OK    ] MTP.     split depth-by-confidence active: {} proposal graph(s), \
                 {} verify graph(s)",
                catalog.split_proposals().len(),
                catalog.split_verifiers().len()
            );
                true
            }
        } else {
            false
        };
    let mask_detected =
        crate::packed_mask_contract::detect(&mut s, &contracts, namespace, &tokenizer)
            .inspect_err(|error| {
                if let Some(world) = crate::rank_group::installed_ref() {
                    world.abort(
                        rank.unwrap_or(0),
                        format!("packed mask attestation: {error:#}"),
                    );
                }
            })?;
    let mask_layout = mask_detected.as_ref().map(|(layout, _)| *layout);
    let mask_width_one_attested = mask_detected.as_ref().is_some_and(|(_, w1)| w1.attested);
    let mask_width_one_reason = mask_detected
        .as_ref()
        .and_then(|(_, w1)| w1.reason.as_deref());
    if let Some(world) = crate::rank_group::installed_ref() {
        world.agree_packed_mask_boot(
            rank.unwrap_or(0),
            mask_layout
                .as_ref()
                .map(|l| [l.batch, l.depth, l.width, l.words]),
        )?;
    }
    let dp_mask_split = parallelism.is_dp_ep()
        && mtp_catalog
            .as_ref()
            .is_some_and(|catalog| catalog.has_split());
    let packed_masks = packed_masks_for_boot_with_width_one(
        mask_layout,
        mask_width_one_attested,
        mtp_split_enabled || dp_mask_split,
        &tokenizer,
    )?;
    if rank.unwrap_or(0) == 0 && chat.is_dsml() {
        if let Some(layout) = mask_layout {
            if parallelism.is_dp_ep() {
                if mask_width_one_attested {
                    serve_out!(
                        "[    OK    ] DSML.    rank-local packed masks active on lockstep proposal/verify rounds: batch={} width={} words={} width_one_hetero=on",
                        layout.batch,
                        layout.width,
                        layout.words
                    );
                } else if let Some(reason) = mask_width_one_reason {
                    serve_out!(
                        "[    OK    ] DSML.    rank-local packed masks active on lockstep proposal/verify rounds: batch={} width={} words={} width_one_hetero=off ({reason})",
                        layout.batch,
                        layout.width,
                        layout.words
                    );
                } else {
                    serve_out!(
                        "[    OK    ] DSML.    rank-local packed masks active on lockstep proposal/verify rounds: batch={} width={} words={} width_one_hetero=off",
                        layout.batch,
                        layout.width,
                        layout.words
                    );
                }
            } else {
                serve_out!(
                    "[    OK    ] DSML.    packed tool-frame masks active: batch={} width={} words={}",
                    layout.batch,
                    layout.width,
                    layout.words
                );
            }
        } else {
            serve_out!(
                "[  NOTE  ] DSML.    no signed packed target-mask ABI; native tool turns use the parser without generation-time masks"
            );
        }
    }
    let crowded_pricing = crate::mtp_serve::crowded::Pricing::for_boot(
        rank.unwrap_or(0) == 0,
        mtp_confidence,
        mtp_catalog.as_ref(),
    );
    // Preflight has succeeded. Use the same world-wide identity on every rank.
    let served_overlay = overlay.map(|overlay| ServedOverlay {
        package: overlay.base_primary_sha256().to_string(),
        deployment: overlay.deployment().to_string(),
        nodes_replaced: overlay.nodes_replaced(),
    });
    // The boot's accepted tokens, shared by every rank of this process through
    // one `Arc`: `Serving` owns its clone, and later seams (the HTTP fronts)
    // can take this same local without rebuilding from the files.
    let api_keys = api_keys.cloned();
    // Resolve the served sampling policy before logging the boot line and
    // journal entry so both report the package's declared defaults and ranges
    // (when present) rather than the unused CLI fallback (0.7 / 0.95 / 20).
    let model_defaults = read_model_defaults(package)?;
    let boot_defaults = Defaults {
        max_new_tokens,
        temperature,
        top_p,
        top_k,
        prefix_tokens,
    };
    let sampling_policy = model_defaults.policy(&boot_defaults);
    // One archive per served world; follower loopback copies are not clients.
    let journal = if rank.unwrap_or(0) == 0 {
        serve_out!(
            "{}",
            crate::serve_log::format_sampling_boot_line(&sampling_policy, greedy)
        );
        let eff = sampling_policy.defaults;
        let journal = std::sync::Arc::new(journal::Journal::open()?);
        journal.submit("boot", serde_json::json!({
            "host": crate::dogfood::hostname(), "model": model_id,
            "package_content_id": prefix_identity.as_ref().and_then(|b| b.content_id).map(|d| hex::encode(d.as_bytes())),
            "world_size": crate::rank_group::installed().map_or(1, |w| w.degree()),
            "continuous": admission_mode.is_continuous(), "max_batch": batch_cap,
            "mtp": mtp_serving, "greedy": greedy, "max_tokens": max_new_tokens,
            "sampling_declared": sampling_policy.pinned,
            "temperature": eff.temperature, "top_p": eff.top_p, "top_k": eff.top_k,
            "min_p": eff.min_p, "repetition_penalty": eff.repeat_penalty,
            "presence_penalty": eff.presence_penalty, "frequency_penalty": eff.frequency_penalty,
            "seed": eff.seed,
            "sampling_ranges": sampling_policy.pinned.then_some(eff.ranges),
            "no_thinking": no_thinking,
        }));
        if let Some(world) = crate::rank_group::installed() {
            world.install_request_auth(api_keys.clone());
            world.install_request_journal(std::sync::Arc::clone(&journal));
        }
        Some(journal)
    } else {
        None
    };
    let journal_enabled = journal.is_some();
    let crate::dogfood::RequestCollectors {
        log: request_log,
        capture,
    } = match crate::rank_group::installed() {
        Some(world) => world.rank_request_collectors(
            rank.unwrap_or(0),
            request_log,
            capture_dir,
            capture_max_bytes,
        )?,
        None => {
            crate::dogfood::RequestCollectors::open(request_log, capture_dir, capture_max_bytes)?
        }
    };
    // Owner: agent-ember-mtp (#998). Remove when planner changes no longer
    // require exact main-boot replay or an equivalent permanent recorder lands.
    let full_ledger = std::env::var_os("EMBER_MTP_PLANNER_LEDGER");
    let fleet_ledger = std::env::var_os("EMBER_MTP_PLANNER_FLEET");
    anyhow::ensure!(
        !(full_ledger.is_some() && fleet_ledger.is_some()),
        "EMBER_MTP_PLANNER_LEDGER and EMBER_MTP_PLANNER_FLEET are mutually exclusive"
    );
    let ledger = if full_ledger.is_some() || fleet_ledger.is_some() {
        if let Some(dir) = full_ledger.as_ref() {
            anyhow::ensure!(
                !dir.is_empty(),
                "EMBER_MTP_PLANNER_LEDGER needs a boot directory"
            );
        }
        if let Some(dir) = fleet_ledger.as_ref() {
            anyhow::ensure!(
                !dir.is_empty(),
                "EMBER_MTP_PLANNER_FLEET needs a boot directory"
            );
        }
        let content = match prefix_identity.as_ref().and_then(|boot| boot.content_id) {
            Some(digest) => hex::encode(digest.as_bytes()),
            None => match meta.content()? {
                Some(content) => hex::encode(content.digest),
                None => {
                    let verified = ember_core::content::derive(&mut s.pkg, &meta, &s.pk)?;
                    hex::encode(verified.identity.digest)
                }
            },
        };
        let header = serde_json::json!({
            "package_content_id":content, "world_size":crate::rank_group::installed().map_or(1, |w| w.degree()),
            "catalogue":crate::planner_ledger::catalogue(mtp_catalog.as_ref()),
            "decode_widths":usable_widths(&contracts.model, &decode_exclude),
            "decode_wave":decode_wave.as_str(), "mtp":mtp_serving, "max_batch":batch_cap,
            "adaptive":mtp_policy.adaptive, "draft_tokens":mtp_policy.draft_tokens,
            "max_verification_tokens":mtp_policy.max_verification_tokens, "alpha_bits":mtp_policy.alpha.to_bits(),
            "wide":mtp_costs.wide_cohort, "c4":mtp_costs.c4_policy, "mask_limit":mtp_costs.cohort_mask_limit,
            "confidence":mtp_confidence,"crowded_pricing":crowded_pricing.is_some(),
            "host_staged_engram":mtp_catalog.as_ref().is_some_and(|c| c.host_staged_engram()),
            "dense_margin_bits":mtp_costs.margin.to_bits(),"probe_interval":mtp_costs.probe_interval,
            "dense_seeded":mtp_costs.dense_seeded,"max_queue":max_queue,"greedy":greedy,
            "continuous":admission_mode.is_continuous(), "context_limit":addressable_tokens
        });
        let binary_sha = hex::encode(crate::warm_restart::binary_digest()?);
        if let Some(dir) = full_ledger {
            Some(crate::planner_ledger::Recorder::Full(
                crate::planner_ledger::open_at(
                    Path::new(&dir),
                    rank.unwrap_or(0),
                    header,
                    &binary_sha,
                )?,
            ))
        } else {
            let dir = fleet_ledger.expect("fleet directory checked above");
            let cap = std::env::var_os("EMBER_MTP_PLANNER_FLEET_BYTES")
                .map(|value| -> Result<u64> {
                    value
                        .to_string_lossy()
                        .parse()
                        .context("EMBER_MTP_PLANNER_FLEET_BYTES must be an unsigned byte count")
                })
                .transpose()?
                .unwrap_or(256 * 1024 * 1024);
            let sample = std::env::var_os("EMBER_MTP_PLANNER_FLEET_SAMPLE")
                .map(|value| -> Result<u32> {
                    value
                        .to_string_lossy()
                        .parse()
                        .context("EMBER_MTP_PLANNER_FLEET_SAMPLE must be a positive wave interval")
                })
                .transpose()?
                .unwrap_or(64);
            Some(crate::planner_ledger::Recorder::Fleet(
                crate::planner_ledger::fleet::open(
                    Path::new(&dir),
                    rank.unwrap_or(0),
                    header,
                    &binary_sha,
                    cap,
                    sample,
                )?,
            ))
        }
    } else {
        None
    };
    let vmm_aliased_staging = false;
    let (
        init_backed,
        init_kv_planes,
        init_world_pages,
        init_slot_lo,
        init_slot_hi,
        init_snapshot_row_lo,
        init_snapshot_pages,
        init_reserved_snapshots,
        init_prefix_boot,
        init_kv_pool,
        init_exact_resume,
        init_exact_continue,
        init_reply_continue,
        init_overflow,
        init_warm_restart,
    ) = match (early_mapped, early_finalized) {
        (Some(mapped), Some(finalized)) => (
            mapped.backed,
            mapped.kv_planes,
            mapped.world_pages,
            finalized.slot_lo,
            finalized.slot_hi,
            finalized.snapshot_row_lo,
            finalized.snapshot_pages,
            finalized.reserved_snapshots,
            finalized.prefix_boot,
            finalized.kv_pool,
            finalized.exact_resume,
            finalized.exact_continue,
            finalized.reply_continue,
            finalized.overflow,
            finalized.warm_restart,
        ),
        _ => (
            None,
            Vec::new(),
            None,
            0,
            -1,
            0,
            Vec::new(),
            std::collections::BTreeSet::new(),
            None,
            None,
            false,
            false,
            false,
            None,
            None,
        ),
    };
    let sa_upload =
        mtp::split_stage::sa_pinned_upload::PinnedSaStaging::for_boot(s.staging.sa_extension);
    let mut serving = Serving {
        s: SessionSlot::loaded(s),
        capture,
        lane_attn_available,
        logprob_geometry,
        logprob_surface_error,
        prompt_logprob_surface,
        logits_dump,
        grammar,
        contract: contract_mode,
        contracts,
        namespace: Box::leak(namespace.to_string().into_boxed_str()),
        model_id,
        overlay: served_overlay,
        discovery_created: *DISCOVERY_CREATED,
        max_tokens,
        page_table_reach: page_table_row_bound,
        sse_keepalive: stream_keepalive_for_rank(
            rank,
            crate::rank_group::installed().is_some_and(|world| !world.parallelism().is_dp_ep()),
            sse_keepalive,
        ),
        prefill_chunk: prefill_chunk as u64,
        prefill_batch,
        prefill_batches,
        prefill_shared_sampling,
        cohort_logged: false,
        decode_attn,
        decode_step,
        decode_wave,
        decode_exclude,
        decode_step_refusals: std::collections::BTreeSet::new(),
        image_bounds,
        image_geometry,
        audio_silence_rms,
        feature_slots: FeatureSlotPool::new(vision_feature_slots),
        tokenizer,
        native_schemas: std::sync::Arc::new(Default::default()),
        dp_ep_pre_prep_active: false,
        pending_resident_lookup: None,
        pending_local_chain: None,
        prompt_tokens: crate::rank_group::installed()
            .map(|w| w.prompt_tokens())
            .unwrap_or_else(|| std::sync::Arc::new(std::sync::Mutex::new(Default::default()))),
        raw_body_cache: crate::rank_group::installed()
            .map(|w| w.raw_body_cache())
            .unwrap_or_else(|| std::sync::Arc::new(raw_body_cache::RawChatPrefixCache::new())),
        lane_witness: LaneWitnessTable::default(),
        model_defaults,
        cached: CachedRing::new(),
        resident_chain_index: ResidentChainIndex::new(),
        peer_block_cache: crate::dual_mode::peer_block_cache::DualModePeerBlockCache::default(),
        dual_mode_digests: crate::dual_mode::digest_cache::DualModeDigestCache::default(),
        slot_lo: init_slot_lo,
        slot_hi: init_slot_hi,
        next_slot: init_slot_lo,
        snapshot_row_lo: init_snapshot_row_lo,
        snapshot_pages: init_snapshot_pages,
        reserved_snapshots: init_reserved_snapshots,
        generations: std::collections::HashMap::new(),
        last_admitted_epoch: std::collections::HashMap::new(),
        prefix_boot: init_prefix_boot,
        prefix_hook: ServingPrefixHook::new(),
        cache_events: cache_events::CacheEvents::new(journal_enabled, journal.clone()),
        prefix_seq: 0,
        cache_epoch: std::time::Instant::now(),
        cache_now_override: None,
        ring_alloc_clock: 0,
        turn_clock: 0,
        reply_row_displacements: 0,
        page_tokens,
        eos,
        allow_ignore_eos,
        exact_resume: init_exact_resume,
        exact_continue: init_exact_continue,
        reply_continue: init_reply_continue,
        reply_continue_gate: super::reply_continue::ReplyContinueGate::default(),
        trailing_anchor_gate: super::cache::TrailingAnchorGate::default(),
        overflow: init_overflow,
        host_tier: host_tier::HostTier::new(!external_rank && peer.is_empty())
            .with_precreated_handles(host_transfer_handles),
        allow_test_requests,
        greedy,
        api_keys,
        cors_origins: cors_origins.to_vec(),
        files: std::sync::Arc::new(files::FileStore::default()),
        prefix_cache,
        session_cache: session_cache_enabled,
        mtp: mtp_serving,
        mtp_catalog,
        narrow_mtp_catalog,
        cp_decode_mtp_catalog,
        narrow_prefill_batches,
        mtp_policy,
        // The boot's calibration seed; built before `mtp_policy` was moved and
        // carried here instead of re-derived, so the loaded prior is kept.
        mtp_costs,
        // The official scheduler's cold-start acceptance profile
        // (`speculation.rs:102-106`): without it the one-lane arm abstains
        // until a speculative round has already committed, which is the
        // circularity that kept a lone request dense (`docs/440`).
        mtp_acceptance: crate::mtp_serve::AcceptanceEstimate::official_prior(),
        mtp_round_costs: measured_round_costs.clone(),
        mtp_calibration,
        measured_round_costs,
        spec_round: None,
        wide_round: None,
        legacy_round: None,
        fallback_round: false,
        projected_wide: None,
        graph_builds: 0,
        mtp_forecast_prior: (0..crate::mtp_serve::MAX_SPECULATIVE_DRAFTS)
            .map(|depth| 0.5f32.powi(depth as i32 + 1))
            .collect(),
        mtp_forecast_observed: false,
        mtp_confidence,
        mtp_split_enabled,
        packed_masks,
        wave_delivery: None,
        mtp_split_depth: crate::mtp_serve::split_depth::SplitDepthController::new(),
        last_split_round: None,
        crowded_pricing,
        spec_stage_us: 0,
        wave_upload: Default::default(),
        sa_upload,
        wide_p2p_hydrated_sources: std::collections::HashMap::new(),
        prefill_upload: Default::default(),
        prefill_upload_alt: Default::default(),
        local_state_burst: Default::default(),
        wave_resident: mtp::wave_upload::WaveResident::from_boot(deterministic),
        spec_upload_us: 0,
        spec_upload_counts: Default::default(),
        spec_sync_us: 0,
        spec_read_us: 0,
        spec_build_us: 0,
        spec_launch_us: 0,
        spec_gate_us: 0,
        spec_wake_us: None,
        plan_board_wait_us: 0,
        plan_board_wake_us: 0,
        boundary_plan_us: 0,
        window_plan_us: 0,
        window_discards: 0,
        wide_stage: Default::default(),
        spec_ready_at: None,
        spec_idle: IdleWindow::default(),
        round_publisher: Default::default(),
        round_trace: WorldRoundTrace::from_env(),
        // Filled right below from the leader's journal handle. The handle is
        // cloned out of `Metrics` because continuous decode moves the metrics
        // out of `Serving` while a world round closes.
        round_journal: RoundJournal::default(),
        census: RoundCensus::for_rank(rank.unwrap_or(0)),
        round_lanes: 0,
        round_spec: false,
        round_prepared: None,
        planner_summary: PlannerSummary::for_rank(rank.unwrap_or(0)),
        dense_launch_graphs: std::collections::BTreeMap::new(),
        prepared_step_plan: None,
        spec_staged: None,
        spec_fenced: Vec::new(),
        spec_boundary_waits: SpecBoundaryWaits::default(),
        spec_inflight: false,
        spec_inflight_round: None,
        spec_queue: Default::default(),
        pending_page: None,
        wave_ahead: Default::default(),
        spec_upload_stream,
        spec_consumer_event,
        spec_upload_event,
        dual_mode_p2p_stream,
        dual_mode_phase1_event,
        phase1_source_hold: Phase1SourceHold::default(),
        spec_frame_probe: std::collections::BTreeMap::new(),
        spec_next_step: None,
        spec_next_pool: std::collections::BTreeSet::new(),
        spec_boundary_prepares: 0,
        spec_post_sync_tail: PostSyncTail::default(),
        spec_prepared_step_used: false,
        spec_post_sync_start: None,
        spec_frames_built_during_flight: 0,
        spec_frames_built_after_sync: 0,
        spec_post_sync_reads: 0,
        spec_post_sync_launches: 0,
        prefill_split,
        // A batch lane is a physical slot: its state row, its page window and its
        // completion record are all indexed by it, and the package declares how many
        // slots it has. Asking for more lanes than slots would stage a lane whose
        // record row does not exist, so the capacity wins and says so.
        max_batch: batch_cap,
        decode_costs: crate::decode_cover::CoverCosts::new(),
        deterministic,
        diagnostic_forced_decode,
        state_block_rows: mtp_execution_block
            .map_or(1, |rows| i64::try_from(rows).unwrap_or(i64::MAX)),
        step_log: crate::profile::StepLog::detect(rank.unwrap_or(0)),
        step_timeline: crate::step_timeline::StepTimeline::detect(),
        timeline_gap: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        dp_ep_step_boundary_started: None,
        timeline_launch: std::cell::Cell::new(None),
        timeline_gate_ns: std::cell::Cell::new(0),
        timeline_events_ok: std::cell::Cell::new(false),
        retired_timeline_end: None,
        spec_timeline_event_pool: None,
        perf: DevicePerf::default(),
        pending_perf: None,
        event_pool: Vec::new(),
        dense_upload_arenas: Vec::new(),
        dense_upload_arena_failed: false,
        dense_resident: dense::DenseResident::from_boot(deterministic, vmm_aliased_staging),
        dense_zero_buf: Vec::new(),
        dense_disabled_grammar_mask: Vec::new(),
        mtp_upload_arena: None,
        mtp_upload_arena_failed: false,
        contract_stage: staging::PrefillStage::default(),
        trace_tokens: std::env::var_os("EMBER_TRACE_TOKENS").is_some(),
        trace_batch: std::env::var_os("EMBER_TRACE_BATCH").is_some(),
        dense_launch_started: Vec::new(),
        decode_graph: None,
        decode_graph_arc: None,
        cached_prefetch_graph: None,
        cached_single_cover: None,
        dense_inflight: None,
        pending_page_scratch: None,
        retired_launches: Vec::new(),
        abandoned_launch: false,
        stop_disposition: false,
        launch_fingerprint: None,
        launch_gate_graph: None,
        world_pages: init_world_pages,
        current_plan: None,
        planned_prefill_slots: std::collections::BTreeSet::new(),
        prepared_joins: Vec::new(),
        // A one-device world is still a rank world, but the default is only
        // claimed for a boot with peers: a join boundary exists to move work
        // off a cross-rank decision, and the receipt covers four ranks.
        join_preadmit: admission_mode == crate::continuous::AdmissionMode::Continuous
            && crate::rank_group::installed().is_some_and(|world| world.degree() > 1),
        pre_admitting: false,
        generation: crate::launch_plan::UNTAGGED_GENERATION,
        gate_skew: super::gate_skew::from_boot(rank.unwrap_or(0))?,
        #[cfg(test)]
        forced_admission_refusal: None,
        gate_entries: std::cell::Cell::new(0),
        rank: rank.unwrap_or(0),
        world: crate::rank_group::installed().is_some(),
        #[cfg(test)]
        test_world: None,
        #[cfg(test)]
        prefix_refusal_log: Vec::new(),
        #[cfg(test)]
        join_cohorts: Vec::new(),
        #[cfg(test)]
        prefill_turns: Vec::new(),
        #[cfg(test)]
        packed_prefill_launches: Vec::new(),
        #[cfg(test)]
        deferred_drain_at: None,
        #[cfg(test)]
        scripted_decode: false,
        #[cfg(test)]
        scripted_dense_us: 0,
        #[cfg(test)]
        scripted_sigint_at_step: None,
        #[cfg(test)]
        test_lookahead_session: None,
        plan_seq: 0,
        admission_mode,
        admission_prefill_chunk,
        admission_join_active: false,
        world_join_pending: false,
        host_pacing_armed: false,
        host_restore_defer: false,
        suppress_host_candidate: false,
        decode_shared_sampling,
        dense_decode,
        submission: 0,
        backed: init_backed,
        kv_pool: init_kv_pool,
        hygiene,
        kv_planes: init_kv_planes,
        warm_restart: init_warm_restart,
        pages_cleared_on_reuse: 0,
        alias_pages_cleared: 0,
        context_dead: false,
        metrics: {
            let engram_gather = engram_delivery
                .as_ref()
                .map(crate::engram_delivery::MailboxDelivery::gather_counters);
            let engram_gather_registry = crate::rank_group::installed().map(|world| {
                if let Some(counters) = engram_gather.as_ref() {
                    world.register_engram_gather(std::sync::Arc::clone(counters));
                }
                std::sync::Arc::clone(world.engram_gather_registry())
            });
            Metrics {
                request_log,
                journal,
                engram_gather,
                engram_gather_registry,
                ..Metrics::default()
            }
        },
        self_test: self_test.clone(),
        self_test_window: crate::serve::self_test::Window::default(),
        metrics_snapshot: None,
        prefill_launches: 0,
        prefill_rung_costs: crate::launch_plan::PrefillCostTracker::default(),
        graph_uploads: 0,
        defaults: boot_defaults,
        built,
        names,
        request_ready: false,
        graphs_ready: std::sync::Arc::new(GraphSeedStatus::default()),
        template,
        stream,
        readback_stream,
        hash_va,
        table,
        engram_mode,
        engram_delivery,
        // The first request is a plain full prefill: it is the one that puts a
        // state row in slot 1. Every later request, hit or refused, goes through
        // the resume path (a refused hit resumes at zero tokens), because that
        // path advances the row's generation and publishes its record while a
        // bare full prefill after the first request publishes nothing.
        cache: None,
        prefix: Vec::new(),
        prefix_tokens,
        render,
        chat,
        profile_seq: 0,
        #[cfg(test)]
        pending_snapshot_probe: None,
        #[cfg(test)]
        scripted: None,
        #[cfg(test)]
        plan_override: None,
        #[cfg(test)]
        clear_probe: None,
        #[cfg(test)]
        row_copy_probe: None,
    };
    serving.round_journal = RoundJournal::new(serving.metrics.journal.clone(), serving.rank);
    serving.metrics.peer_block_cache = Some(serving.peer_block_cache.metrics_handle());
    serving.metrics.dual_mode = serving
        .rank_world_ref()
        .and_then(|w| w.dual_mode_arc())
        .map(super::phase_metrics::DualModeMetricsHandle::new);
    serving.metrics.wide_rebalance = serving
        .rank_world_ref()
        .filter(|w| w.parallelism().is_dp_ep())
        .map(|w| {
            super::phase_metrics::WideRebalanceMetricsHandle::new(Arc::clone(w.wide_rebalance()))
        });
    if super::phase_metrics::sa_tail_boot_supported(
        serving.s.staging.sa_extension.is_some(),
        serving
            .mtp_catalog
            .as_ref()
            .map_or(0, |c| c.sa_extension_depth()),
        serving
            .narrow_mtp_catalog
            .as_ref()
            .map_or(0, |c| c.sa_extension_depth()),
        serving
            .cp_decode_mtp_catalog
            .as_ref()
            .map_or(0, |c| c.sa_extension_depth()),
    ) {
        serving.metrics.phase.arm_sa_tail();
    }
    if let Some(sh) = boot_shadow {
        serving.metrics.phase.arm_shadow_metrics(
            sh.mode,
            sh.slots_per_rank,
            sh.vram_bytes_per_rank,
            sh.populated_slots,
            sh.total_slots,
        );
    }
    if pre_cache_graph_seed {
        // Instantiate and upload every boot graph before mapping runtime-sized
        // KV planes (matching upstream `helios`), so `cuMemGetInfo()` reflects
        // the exact driver memory of every graph executable and cache sizing
        // holds only post-graph headroom instead of stranding the pre-graph
        // 2 GiB allocator margin.
        let cache_margin = serving.preinstantiate_boot_graphs_pre_cache(
            cache_gib << 30,
            cache_state_rows,
            rank,
        )?;
        let overflow_reserve = super::kv_boot::device_overflow_reserve_bytes_for_boot(
            exact_overflow_prereqs && mtp_serving,
            overflow_row_bytes,
            serving.s.cuda.mem_info().ok().map(|(free, _)| free),
            cache_margin,
            overflow_host_rows_for_reserve,
        );
        let mapped = super::cache_boot::map_boot_cache_planes(
            &mut serving.s,
            vmm.as_ref(),
            cache_gib,
            cache_state_rows,
            hygiene,
            rank,
            mtp_execution_block,
            cache_margin.saturating_add(overflow_reserve),
            ep_shadow_mode,
            crate::session::vmm_tier::HostVmmBootContext {
                allow_default_auto: allow_default_auto_host_vmm,
                planned_engram_host_bytes: engram_planned_unwarmed_bytes,
            },
        )?;
        let finalized = super::cache_boot::finalize_boot_cache_state(
            &mut serving.s,
            super::cache_boot::FinalizeBootCacheArgs {
                vmm: vmm.as_ref(),
                contracts: &serving.contracts,
                mapped: &mapped,
                prefix_identity: prefix_identity.as_ref(),
                contract_mode,
                prefix_cache,
                session_cache_enabled,
                deterministic,
                mtp_serving,
                self_test_enabled: self_test.is_some(),
                continuation_mode,
                engram_mode,
                namespace,
                tokenizer_digest,
                batch_cap,
                snapshots,
                snapshot_rows_cap,
                mtp_execution_block,
                page_tokens,
                serving_page_tokens,
                declares_page_tables,
                page_table_reach,
                max_tokens,
                addressable_tokens,
                prefill_chunk,
                kv_pool_pages,
                auto_pool_possible,
                auto_pool_blocker,
                hygiene,
                overflow_row_bytes,
                overflow_free_margin: cache_margin,
                prepinned_host_overflow: prepinned_host_overflow.take(),
                host_pin_failed_early,
                warm_restart: warm_restart.take(),
                rank,
            },
        )?;
        deferred_host_rows = serving.apply_boot_cache(mapped, finalized);
        if let Some(resident) = engram_resident_pass.take() {
            crate::engram_resident::start(resident);
        }
        // A rank that started its pass early noted that above; every other rank
        // notes it here, with a pass or without. Each rank notes exactly once: a
        // deferred overflow pin trusts `wait_warm_end` only once the whole world
        // has installed its passes.
        if !engram_warm_early {
            super::snapshot_overflow::note_engram_started();
        }
    }
    // SAFETY: the guard is declared after `serving`, so it drops first on
    // every exit — return, `?`, unwind — and `serving` is never moved out of
    // this function. A guard held in the tier would not do: `Serving`'s
    // fields drop in declaration order, and its session (whose `Cuda`
    // destroys the rank's context) drops before its overflow tier. A SIGINT
    // stop leaks the session, and the context with it, so the guard is then
    // merely early.
    let _host_pin_guard = deferred_host_rows
        .take()
        .and_then(|deferred| unsafe { serving.spawn_deferred_host_pin(deferred) });
    // The digest repeats the resolved boot once, so its numbers can be read
    // against the flags that produced them. This is a boot-time render, not a
    // per-request one; `GET /v1/ember/digest` only serialises the counters.
    let deterministic_flag =
        deterministic_level.map(|level| if level.is_full() { "full" } else { "host" });
    serving.metrics.digest.set_boot(crate::serve::DigestBoot {
        model: serving.model_id.clone(),
        rank: serving.rank,
        degree: crate::rank_group::installed().map_or(1, |world| world.degree()),
        build_commit: crate::serve::digest::build_commit(),
        flags: serde_json::json!({
            "admission": if admission_mode.is_continuous() { "continuous" } else { "wave" },
            "max_batch": serving.max_batch,
            "max_queue": max_queue.max(1),
            "session_cache": session_cache_enabled,
            "prefix_cache": prefix_cache,
            "mtp": mtp_serving,
            "exact_resume": serving.exact_resume,
            "exact_continue": serving.exact_continue,
            "deterministic": deterministic_flag,
            "decode_wave": decode_wave.as_str(),
            "greedy": greedy,
            "no_thinking": no_thinking,
            "prefill_chunk": serving.prefill_chunk,
            "kv_pool_pages": kv_pool_pages,
            "snapshot_rows": snapshot_rows_cap,
            "cache_gib": cache_gib,
        }),
    });
    // The self-test's optional shapes are a package property: report whether
    // this boot can stage a tiny image and a function tool. Each rank reports
    // the same package; the world front's driver reads the process value.
    let capabilities = crate::serve::ollama_discovery(&serving);
    crate::serve::self_test::report_capabilities(
        self_test.as_deref(),
        capabilities.vision,
        capabilities.tools,
    );
    // The startup producers write the persistent buffers serving graphs read
    // through `tuned_bindings`, so they run before any other launch, on every
    // rank, and a failure ends the boot (Flare's startup order).
    serving.run_startup_tuning()?;
    if !pre_cache_graph_seed {
        // Legacy/reference/VMM boot order: cache mapping already ran before
        // `Serving`, so seed each ladder and tier-1 catalogue here against the
        // existing 2 GiB allocator margin.
        serving.preinstantiate_decode_ladder();
        serving.probe_spec_frames();
        serving.preinstantiate_restore_graph();
    }
    // The exact-end chain is enabled only where its prerequisites held, so
    // each line reports the automatic path rather than a missing flag.
    if serving.exact_resume {
        serve_out!(
            "[    OK    ] Exact resume.  on: aligned prompt ends are checkpointed and a \
             whole-prompt hit samples with restore + resume (docs/998)"
        );
    }
    if serving.exact_continue {
        serve_out!(
            "[    OK    ] Exact continue.  on: a turn whose reply re-renders with its \
             prompt's last marker checkpoints its exact prompt end, inside a page too \
             (docs/998 turnover 2)"
        );
    }
    if serving.reply_continue {
        serve_out!(
            "[    OK    ] Reply continue.  on: a speculative turn keeps its decode end \
             under its exact prompt end, and replayed tool-call replies render as \
             generated (docs/1049-reply-continue.md)"
        );
    }
    if !pre_cache_graph_seed {
        serving.preinstantiate_joiner_prefill_ladder();
        serving.preinstantiate_speculative_ladder();
        serving.preinstantiate_speculative_twins();
    }
    if mtp_serving {
        let costs = &serving.mtp_costs;
        let early = if !serving.spec_queue.twins_complete
            || serving.logits_dump.is_some()
            || serving.gathers_repeat_logits()
        {
            "off (boot ineligible)"
        } else {
            "on when eligible"
        };
        serve_out!(
            "[    OK    ] MTP.     wide cohort cap {} ({cohort_reason}); four-request policy {}; \
             one-request early launch {early}",
            costs.cohort_mask_limit,
            if costs.c4_policy {
                "on when eligible"
            } else {
                "off"
            }
        );
    }
    if !pre_cache_graph_seed {
        serving.preinstantiate_catalogue();
    }
    // Re-admit the previous SIGINT's parked sessions before the front thread
    // exists, so `/health` cannot report ready until this boot has either
    // restored them or refused the store and gone cold.
    serving.restore_warm_restart();
    crate::logits_gather::log_boot_line(&mut serving.s);
    // The effective configuration in one place. The lines above this one carry
    // the detail (ladder, routes, pages, admission chunk); these two are what a
    // copied boot log needs to say which arm ran. A `--gpus` world boot runs
    // one rank per device in this process and every rank prints its own boot
    // lines; print the summary once, from rank 0.
    if rank.unwrap_or(0) == 0 {
        let receipt = crate::serving_receipt::EffectiveServing {
            decode_wave: decode_wave.as_str(),
            admission: if admission_mode.is_continuous() {
                "continuous"
            } else {
                "wave"
            },
            cache: if cache_gib == 0 {
                "package geometry, clamped to free memory".to_string()
            } else {
                format!("--cache-gib {cache_gib} GiB")
            },
            engram: engram_mode.as_str(),
            logits_gather: crate::logits_gather::effective_label(&serving.s),
            max_batch: serving.max_batch,
            max_queue: max_queue.max(1),
            max_connections,
            connections_derived,
        };
        for line in receipt.lines() {
            serve_out!("{line}");
        }
    }

    // One profile note at boot, under the same opt-in flag: what one call of the
    // per-request package-tail read+parse costs (`contracts()` in
    // contract_stage.rs). It is paid per request today; the number here is what
    // the request lines' `plan_ladder`/`ladder_build` stages are made of.
    if crate::profile::Profile::detect().enabled() {
        match crate::profile::time_contract_parse(package) {
            Some((read_us, parse_us, tail)) => serve_err!(
                "[ profile ] contract tail: read {read_us} us + parse {parse_us} us \
                 ({tail} B) per contracts() call"
            ),
            None => serve_err!("[ profile ] contract tail parse probe failed"),
        }
    }

    // Reading happens on one dedicated poll(2) front; the request itself is
    // handed to the owning thread. A single already-running reader takes the
    // whole last-byte cohort in one wakeup instead of waking one thread per
    // connection, while a slow client only occupies its own bounded slot. The
    // front hands malformed reads and queue-full requests to the bounded
    // rejection pool, at the same points and with the same bodies the
    // per-connection readers used.
    let max_queue = max_queue.max(1);
    validate_serving_limits(max_queue, serving.max_batch, launch_gate_timeout_ms)?;
    let limit = if max_connections == 0 {
        serve_err!("[  warn  ] accept: --max-connections 0 is the diagnostics-only unbounded mode");
        crate::accept::Limit::unbounded_diagnostics()
    } else {
        crate::accept::Limit::bounded(max_connections).map_err(crate::serve::config_refusal)?
    };
    if !limit.is_unbounded() && max_connections < max_queue.saturating_add(serving.max_batch) {
        serve_err!(
            "[  warn  ] accept: --max-connections ({max_connections}) is below \
             --max-queue + --max-batch ({}); a full queue can also starve readers",
            max_queue.saturating_add(serving.max_batch)
        );
    }
    let (jobs, work) = std::sync::mpsc::sync_channel::<Job>(max_queue);
    // Per-rank count of the lane requests its own front has handled for each
    // world wave. The dispatch loop uses it to distinguish a lane that is
    // still being written from one the front dropped (see `WaveDelivery`).
    let wave_delivery = std::sync::Arc::new(WaveDelivery::default());
    serving.wave_delivery = Some(std::sync::Arc::clone(&wave_delivery));
    // The front answers `GET /health` on its own thread; mirror the dispatch
    // thread's context state so that answer stays truthful while a wave holds
    // the dispatch loop.
    let front_context_dead =
        std::sync::Arc::new(std::sync::atomic::AtomicBool::new(serving.context_dead));
    // The front answers a `/metrics` scrape from this snapshot, beside
    // `/health`, so a scrape takes no admission slot and cannot queue behind
    // the wave (`docs/520`). Publish the boot state before the listener serves
    // its first connection; every later wave republishes.
    let metrics_snapshot = std::sync::Arc::new(front::MetricsSnapshot::default());
    if let Some(vmm_metrics) = serving.vmm_tier_metrics_handle() {
        metrics_snapshot.attach_vmm_tier_metrics(vmm_metrics);
    }
    serving.metrics_snapshot = Some(std::sync::Arc::clone(&metrics_snapshot));
    serving.sync_shadow_metrics_from_state();
    serving.publish_metrics_snapshot();
    // The drain waits for this loop's requests to finish (`serve/drain.rs`).
    super::drain::GLOBAL.register_gauge(std::sync::Arc::clone(&serving.metrics.active_requests));
    let world = crate::rank_group::installed();
    let public_front = world.is_none();
    let mut front_config = front::FrontConfig {
        lane_witness: serving.lane_witness.clone(),
        drain: &super::drain::GLOBAL,
        limit: std::sync::Arc::new(limit),
        read_timeout: std::time::Duration::from_secs(http_read_timeout),
        // One process may own the whole rank world; the pending counter is
        // process-wide, so its bound is the per-rank queue times the degree.
        pending_limit: max_queue.saturating_mul(world.as_ref().map_or(1, |world| world.degree())),
        world: world.clone(),
        pending: &PENDING_JOBS,
        malformed_reads: serving.metrics.malformed_reads.clone(),
        wave_delivery: std::sync::Arc::clone(&wave_delivery),
        context_dead: std::sync::Arc::clone(&front_context_dead),
        graphs_ready: std::sync::Arc::clone(&serving.graphs_ready),
        metrics_snapshot,
        // The front answers `/health` and `/metrics` itself; give it the
        // boot's browser allow-list so those answers carry the same grant as
        // dispatch's.
        cors_origins: serving.cors_origins.clone(),
        self_test: self_test.clone(),
        dp_ep_pre_prep: None,
        discovery: Some(std::sync::Arc::new(front::DiscoverySnapshot::from_serving(
            &serving,
        ))),
    };
    let listener = bind_serving_listener(bind, port)?;
    // The driver dials the bound listener: port 0 (a test or an ephemeral
    // boot) needs the kernel's real port, and a bind to one interface accepts
    // only on that interface.
    let self_test_bound = listener
        .local_addr()
        .map_err(|error| anyhow::anyhow!("reading the serving listener's address: {error}"))?;
    // The one boot gate on the request-level test switches. Logged on every
    // boot, not only when on: a receipt that shows the line false is the proof
    // a client's `ember_test` object is refused, and the model card repeats it.
    serve_out!(
        "[    OK    ] Test requests.  ember_test {{session_cache, mtp, greedy}} {}",
        if allow_test_requests {
            "allowed (--allow-test-requests)"
        } else {
            "refused (--allow-test-requests off)"
        }
    );
    serve_out!("[    OK    ] Serve.  listening on http://{bind}:{port}");
    if !cors_origins.is_empty() {
        serve_out!(
            "[    OK    ] CORS.   {} origin(s): {}",
            cors_origins.len(),
            cors_origins.join(", ")
        );
    }
    let epoch = std::time::Instant::now();
    if let Some(probe) = crate::serve::dual_mode_probe::active_probe() {
        drop(listener);
        if !pre_cache_graph_seed {
            serving.preinstantiate_catalogue_deferred();
        }
        serving.request_ready = true;
        return probe.run_rank(&mut serving);
    }
    if let Some(dp_world) = world.filter(|w| w.degree() > 1 && w.parallelism().is_dp_ep()) {
        let env = serving.batch_prep_env(std::sync::Arc::clone(&front_context_dead));
        front_config.dp_ep_pre_prep = Some(dp_ep_prep::DpEpPrePrepHandle::spawn(
            env, dp_world, max_queue,
        ));
        serving.dp_ep_pre_prep_active = true;
    }
    start_front(listener, jobs, front_config, epoch);
    // One driver per process. A rank of a same-process world has the world
    // front's driver; a direct boot drives its own public front.
    if public_front {
        if let Some(state) = self_test.as_ref() {
            crate::serve::self_test::start_driver(state, self_test_bound, 1);
        }
    }
    // The one loud line a successful experimental boot must not hide. A
    // `--gpus` world has its own front and a failed rank must not leave this
    // rank's line behind, so the world front prints it once every rank is
    // ready; a direct boot has no world front and prints it here, once its
    // front is running. The per-rank `Overlay.` audit rows above are unchanged
    // and remain the site-level proof.
    if public_front {
        if let Some(overlay) = overlay {
            crate::overlay_boot::log_boot_line(overlay);
        }
    }
    // On legacy/reference/VMM boots, tier two runs after `/health` answers so
    // the front opens first while the remaining catalogue graphs seed. On
    // contract declared-plane boots (`pre_cache_graph_seed`), both tiers
    // already finished before `map_boot_cache_planes` and `/health` reports
    // `graphs_ready: true` immediately.
    if !pre_cache_graph_seed {
        serving.preinstantiate_catalogue_deferred();
    }
    serving.request_ready = true;
    let policy =
        crate::admission::Policy::with_mode(batch_settle_us, batch_hold_us, batch_settle_mode);
    let mut queue: crate::admission::Queue<Job> = crate::admission::Queue::new();
    'dispatch: loop {
        // SIGINT is a requested stop, not a failure: leave the loop to the
        // bounded drain below. Checked before the world abort so the shutdown's
        // own abort reason is never reported as a rank failure.
        if shutdown::requested() {
            break 'dispatch;
        }
        // A world abort (a poisoned launch gate, a failed rank, a dead front)
        // ends every rank. Continuing to serve kept the process alive behind a
        // dead front: wave mode stayed up and refused connections after the
        // gate timed out, so `main` never saw a non-zero exit. Break to the one
        // `[ FAIL ] Rank.` line below, which returns the cause and lets the
        // rank thread end, the process scope join, and `main` exit non-zero.
        // Continuous admission already returns the abort from its front; this
        // is the same guarantee for the ranks in both modes.
        if let Some(world) = crate::rank_group::installed() {
            if world.abort_reason().is_some() {
                break 'dispatch;
            }
        }
        // The boot self-test's window: snapshot before the first internal
        // request, restore after the driver has every answer, and fail the
        // rank (exit 2) when the driver named a step.
        crate::serve::self_test::dispatch_step(&mut serving)?;
        front_context_dead.store(serving.context_dead, std::sync::atomic::Ordering::Release);
        // The deferred overflow host rows (`EMBER_ENGRAM_PLACEMENT=cards`)
        // are adopted here once pinned; the loop also turns when idle. No
        // host row exists before they land, so no copy in flight names one.
        serving.adopt_deferred_host_rows();
        // Ingest everything currently in the bounded channel, preserving each
        // job's stamped arrival. This is also what makes the wave trace's
        // `queued` count include the backlog, not only what an earlier settle
        // drain happened to pull.
        for job in work.try_iter() {
            ingest_job(&mut queue, &mut serving.metrics, job);
        }
        // A world front writes its wave (`X-Ember-Wave-*`) into the request
        // headers. The scan looks past an untagged job at the head: a direct
        // client or a diagnostic probe may be queued in front of a wave, and
        // taking the ordinary path there would let `queue.next` pull tagged
        // lanes unsorted (or only part of the group). Wait until every lane of
        // the oldest tagged wave is queued, then dispatch it in lane order: all
        // ranks stage the same lane set in the same order, which the world
        // launch gate requires.
        // A direct client has no tag and keeps the ordinary settle policy below.
        // A continuous world first takes the coordinator's announced initial
        // wave: after a failed wave promoted its unadopted join cohorts, every
        // rank must start that exact wave next even when an older tagged group
        // is queued in front of it.
        let installed_admission = crate::rank_group::installed()
            .filter(|world| !world.parallelism().is_dp_ep())
            .map(|world| world.admission())
            .filter(|_| serving.admission_mode.is_continuous());
        let preferred_initial = installed_admission
            .as_ref()
            .and_then(|admission| admission.next_initial());
        let is_dp_ep = serving.is_dp_ep_world();
        if let Some(wave) = take_queued_wave_for(&mut queue, preferred_initial, is_dp_ep) {
            let tag = match &wave {
                QueuedWave::Complete { tag, .. } | QueuedWave::Short { tag, .. } => *tag,
            };
            if tag.lanes > serving.max_batch {
                anyhow::bail!(
                    "wave {} names {} lanes but --max-batch is {}; the world front and every \
                     rank must use the same batch width",
                    tag.id,
                    tag.lanes,
                    serving.max_batch
                );
            }
            match wave {
                QueuedWave::Complete { tag, arrived, jobs } => {
                    // The wave left the queue; its delivery count has done its
                    // job. A running server would otherwise keep one map entry
                    // per wave forever.
                    wave_delivery.forget(tag.id);
                    let waited = std::time::Instant::now().saturating_duration_since(arrived);
                    // A continuous world enters the initial wave on every rank
                    // before any prefill launch. Wave mode has no context and
                    // takes the unchanged path.
                    let continuous =
                        installed_admission
                            .as_ref()
                            .map(|admission| WaveAdmissionContext {
                                admission,
                                rank: rank.unwrap_or(0),
                                wave: tag.id,
                            });
                    if serving.trace_batch {
                        serve_out!(
                            "[ batch ] wave {} lanes {} waited_us {}",
                            tag.id,
                            jobs.len(),
                            waited.as_micros()
                        );
                    }
                    record_admission_wave(
                        serving
                            .self_test
                            .as_ref()
                            .is_some_and(|state| state.armed()),
                        jobs.len(),
                        waited,
                    );
                    // The wave's live set is dispatched as one batch. `decode_step`
                    // partitions it into exact declared decode widths per step
                    // (32 -> decode32; 10 -> decode8+decode2; a shrinking wave ->
                    // 16+8+4+2+1), and each sub-launch publishes at its lanes'
                    // physical slots, so a partial width cannot overwrite another
                    // group's records.
                    let mut batch = Vec::with_capacity(jobs.len());
                    for Job {
                        stream,
                        request,
                        enqueued_at,
                        wave,
                        wave_checked: _,
                        permit: _,
                    } in jobs
                    {
                        // A lane the front canceled before the boundary is not
                        // admitted by any rank. Dropping the stream closes the
                        // front's read; the coordinator's mask is the membership
                        // decision on every rank.
                        if let (Some(ctx), Some(tag)) = (&continuous, wave) {
                            if ctx
                                .admission
                                .is_canceled(crate::continuous::LaneKey::new(tag.id, tag.lane))
                            {
                                drop(stream);
                                continue;
                            }
                        }
                        let Some((method, path, body, headers)) = request else {
                            serving.metrics.errors += 1;
                            drop(stream);
                            continue;
                        };
                        batch.push(BatchRow {
                            stream,
                            method,
                            path,
                            body,
                            headers,
                            enqueued_at,
                        });
                    }
                    serving.note_admission_class("initial", batch.len());
                    if batch.is_empty() {
                        // A fully canceled cohort (including the join lanes a
                        // stale boundary refused) must not call `enter_wave`: it
                        // would demand a generation the front had already
                        // reclassified and poison the world with "entered wave
                        // N while wave M was still running". The one exception
                        // is the announced initial wave, whose announcement only
                        // `enter_wave` clears; every rank filters the same empty
                        // set, so entering and leaving is the no-launch release.
                        // The exception covers any announced initial wave, not
                        // only the queue's front: a promoted cohort behind an
                        // explicit next initial must still clear its
                        // announcement when every lane was canceled.
                        if let Some(ctx) = &continuous {
                            if ctx.admission.is_initial_pending(tag.id) {
                                if let Err(error) = ctx.admission.enter_wave(ctx.rank, ctx.wave) {
                                    // A stop released this wait; it is the
                                    // operator's stop, not a wave failure.
                                    if shutdown::requested() {
                                        break 'dispatch;
                                    }
                                    if let Some(world) = crate::rank_group::installed() {
                                        world.abort(
                                            ctx.rank,
                                            format!("wave {} could not start: {error}", tag.id),
                                        );
                                    }
                                    anyhow::bail!("wave {} could not start: {error}", tag.id);
                                }
                                let _ = ctx.admission.leave_wave(ctx.rank, ctx.wave);
                            }
                        }
                        continue 'dispatch;
                    }
                    if let Some(ctx) = &continuous {
                        if let Err(error) = ctx.admission.enter_wave(ctx.rank, ctx.wave) {
                            if shutdown::requested() {
                                break 'dispatch;
                            }
                            if let Some(world) = crate::rank_group::installed() {
                                world.abort(
                                    ctx.rank,
                                    format!("wave {} could not start: {error}", tag.id),
                                );
                            }
                            anyhow::bail!("wave {} could not start: {error}", tag.id);
                        }
                    }
                    // Every gated launch of this wave carries the front's wave
                    // id, so a rank still in an earlier wave fails the barrier
                    // typed instead of pairing two different launches.
                    serving.begin_wave(tag.id);
                    let outcome =
                        serving.handle_batch(batch, &work, &mut queue, continuous.as_ref());
                    let wave_ok = outcome.is_ok();
                    if let Err(failure) = outcome {
                        let abort_world = wave_failure_aborts_world(&failure);
                        // A PlanTimeout / wave-scoped gate error is detected at
                        // a shared lockstep point: every rank failed the same
                        // wave before launching the failed entry. Record it so
                        // the front answers this wave typed instead of aborting
                        // on a rank-local body difference. `abort_world` leaves
                        // it unrecorded for every terminal cause.
                        let record = crate::serve::wave_failure_record(&failure);
                        let e = match failure {
                            BatchFailure::Lane(e) | BatchFailure::Wave(e) => e,
                        };
                        // SIGINT released the boundary/plan wait or the wave's
                        // own stop check. The wave error is the stop, not a new
                        // failure to report or abort: every rank takes the same
                        // clean stop at the drain, and the stop itself already
                        // logged its cause (review 3465 NOTE: the warning must
                        // not read as a second, unrelated failure).
                        if shutdown::requested() {
                            break 'dispatch;
                        }
                        // The failing lane answered its own socket; a wave
                        // failure may leave ranks on different lane sets. Only
                        // the latter fails the world closed.
                        serve_err!("[  warn  ] request: {e:#}");
                        let mut dead = serving.context_dead;
                        note_cuda_error(&mut dead, &e);
                        serving.context_dead = dead;
                        if abort_world {
                            if let Some(world) = crate::rank_group::installed() {
                                world.abort_in_wave(
                                    rank.unwrap_or(0),
                                    tag.id,
                                    format!("wave {} failed: {e:#}", tag.id),
                                );
                            }
                        } else {
                            if let (Some(world), Some(reason)) =
                                (crate::rank_group::installed(), record)
                            {
                                world.fail_wave(tag.id, reason);
                            }
                            if let Some(ctx) = &continuous {
                                // The wave is ending without a boundary that could
                                // adopt an announced join. A cohort no rank adopted
                                // becomes the next initial wave (same wave id, same
                                // requests); only a partially adopted one is
                                // refused so `leave_wave` does not wait the leave
                                // grace and abort the world. This is the difference
                                // between "this wave failed" and "the continuous
                                // front stopped".
                                ctx.admission.promote_pending_joins(WAVE_ENDED_JOIN_REASON);
                            }
                        }
                    }
                    if let Some(ctx) = &continuous {
                        if let Err(error) = ctx.admission.leave_wave(ctx.rank, ctx.wave) {
                            if shutdown::requested() {
                                break 'dispatch;
                            }
                            if let Some(world) = crate::rank_group::installed() {
                                world.abort(ctx.rank, error.to_string());
                            }
                            anyhow::bail!("wave {} could not leave: {error}", tag.id);
                        }
                    }
                    // The wave is over: close the fleet sample (seal only when
                    // the whole wave is clean and attempt-closed), then publish
                    // the counters it moved for the next scrape.
                    crate::planner_ledger::fleet::end_wave(wave_ok);
                    serving.publish_metrics_snapshot();
                    continue 'dispatch;
                }
                QueuedWave::Short {
                    tag,
                    arrived,
                    present,
                } => {
                    // The wave is short. The world front writes every lane of
                    // a wave to every rank before it reads any response; the
                    // admission hold is a *batching* window, not a lane
                    // delivery deadline. A rank that read `oldest + hold` as
                    // proof of loss aborted the world on a handoff spread of
                    // a few milliseconds (`wave 41 delivered 23 of 27 lanes`,
                    // #360 §4). Wait for the announced set instead, and only
                    // call a lane lost once this rank's own front has handled
                    // every lane the front announced.
                    if serving.trace_batch {
                        serve_out!(
                            "[ batch ] wave {} short {} of {} lanes waited_us {}; waiting for \
                             the front's write set, not the hold",
                            tag.id,
                            present,
                            tag.lanes,
                            std::time::Instant::now()
                                .saturating_duration_since(arrived)
                                .as_micros()
                        );
                    }
                    let reason = match await_announced_wave(
                        &mut queue,
                        &work,
                        &mut serving.metrics,
                        &wave_delivery,
                        tag,
                        WAVE_LANE_DEADLINE,
                    ) {
                        WaveWait::Ready => continue 'dispatch,
                        WaveWait::Disconnected => break 'dispatch,
                        // The end-of-serve world check prints the one loud
                        // `[ FAIL ] Rank.` line and returns the cause.
                        WaveWait::Aborted(_) => break 'dispatch,
                        WaveWait::Lost { present } => format!(
                            "wave {} lost {} of {} lanes after the world front wrote them to \
                             this rank; refusing to launch a lane set the world front did not \
                             form",
                            tag.id,
                            tag.lanes.saturating_sub(present),
                            tag.lanes
                        ),
                        WaveWait::Deadline { present } => format!(
                            "wave {} delivered {present} of {} lanes and this rank's front has \
                             read no byte for {}s; refusing to wait on a front that is not \
                             writing the announced set",
                            tag.id,
                            tag.lanes,
                            WAVE_LANE_DEADLINE.as_secs()
                        ),
                        WaveWait::Overfull { present } => format!(
                            "wave {} queued {present} lanes but announced {}; refusing to \
                             launch a set the world front did not form",
                            tag.id, tag.lanes
                        ),
                    };
                    if let Some(world) = crate::rank_group::installed() {
                        world.abort(rank.unwrap_or(0), reason);
                        break 'dispatch;
                    }
                    anyhow::bail!(reason);
                }
            }
        }
        // DP-EP only: no initial tagged wave is queued. Purge any stale
        // mid-wave join whose epoch has already cleared/ended (or whose orphan
        // wait exceeded its bound) so it never hangs the client or blocks
        // untagged admission; wait briefly only while a live epoch's initial
        // wave is still arriving over loopback.
        if is_dp_ep {
            let world = crate::rank_group::installed();
            let active_epoch = world.as_ref().and_then(|w| w.dp_ep_active_epoch());
            let purged = crate::serve::dp_ep_wave::purge_stale_dp_ep_joins(
                &mut queue,
                &mut serving.metrics,
                Some(wave_delivery.as_ref()),
                world.as_deref(),
                rank.unwrap_or(0),
                active_epoch,
                std::time::Instant::now(),
            );
            if purged > 0 {
                continue 'dispatch;
            }
            if queue
                .oldest_matching(|job| {
                    job.wave
                        .filter(|_| crate::serve::dp_ep_wave::job_is_dp_ep_join(job))
                })
                .is_some()
            {
                match work.recv_timeout(WAVE_IDLE_POLL) {
                    Ok(job) => {
                        ingest_job(&mut queue, &mut serving.metrics, job);
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                }
                continue 'dispatch;
            }
        }
        // No tagged job is queued: ordinary admission cannot split a wave.
        // Deferred untagged jobs behind a wave resume here once it is dispatched.
        let (items, _remaining, waited) =
            match queue.next(std::time::Instant::now(), serving.max_batch, policy, false) {
                crate::admission::Launch::Now {
                    items,
                    queued,
                    waited,
                } => (items, queued, waited),
                crate::admission::Launch::WaitUntil(deadline) => {
                    // A batching hold is normally milliseconds, but an
                    // operator-set `--batch-hold-us` can be long. Cap the wait
                    // at the idle poll so the loop's top-of-iteration SIGINT
                    // check runs inside the stop bound; the admission deadline
                    // itself is unchanged and is re-derived on the next pass.
                    let timeout = deadline
                        .saturating_duration_since(std::time::Instant::now())
                        .min(WAVE_IDLE_POLL);
                    match work.recv_timeout(timeout) {
                        Ok(job) => {
                            ingest_job(&mut queue, &mut serving.metrics, job);
                            continue;
                        }
                        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                }
                crate::admission::Launch::Idle => {
                    // A landed overflow pin wakes an idle rank too, so its
                    // rows (and their boot line) do not wait for a request.
                    let idle_wake = || {
                        serving
                            .self_test
                            .as_ref()
                            .is_some_and(|state| state.needs_dispatch_poll())
                            || serving.deferred_host_rows_landed()
                    };
                    match wait_for_idle_job_wake(
                        &work,
                        &wave_delivery,
                        WAVE_LANE_DEADLINE,
                        &idle_wake,
                    ) {
                        IdleWake::Job(job) => {
                            ingest_job(&mut queue, &mut serving.metrics, job);
                            continue;
                        }
                        IdleWake::Stalled(reason) => {
                            // An announced wave whose bytes stopped arriving is
                            // not a normal idle front: no job may ever come,
                            // and the rank would otherwise wait forever. The
                            // same fail-closed shape as the short-wave arm.
                            if let Some(world) = crate::rank_group::installed() {
                                world.abort(rank.unwrap_or(0), reason);
                                break 'dispatch;
                            }
                            anyhow::bail!(reason);
                        }
                        IdleWake::Poll => continue,
                        IdleWake::Shutdown => break 'dispatch,
                        IdleWake::Disconnected => break,
                    }
                }
            };
        // The wave leaves the admission queue here; those slots are free for new
        // readers immediately (the in-flight lanes are bounded by max_batch).
        // `permit: _` drops each job's slot at the destructure, so the bound is
        // released for the whole wave even if a lane below is filtered out.
        let mut jobs = Vec::with_capacity(items.len());
        for Job {
            stream,
            request,
            enqueued_at,
            wave: _,
            wave_checked: _,
            permit: _,
        } in items
        {
            // `ingest_job` filters malformed jobs today, so this is defence in
            // depth on a network-fed path: skip and count rather than panic if a
            // future push site forgets the filter.
            let Some((method, path, body, headers)) = request else {
                serving.metrics.errors += 1;
                drop(stream);
                continue;
            };
            jobs.push(BatchRow {
                stream,
                method,
                path,
                body,
                headers,
                enqueued_at,
            });
        }
        // Count what is queued **at wave start**: the wave's dispatched (valid)
        // lanes plus everything already in the queue and the channel backlog.
        // Pulling the backlog into the queue here does not join this wave (its
        // launch was already decided); it makes the R2.5 witness complete.
        for job in work.try_iter() {
            ingest_job(&mut queue, &mut serving.metrics, job);
        }
        let queued_at_wave_start = jobs.len() + queue.len();
        // Docs/62 R2.5 witness: post-filter dispatched lanes, jobs queued at
        // wave start, and the oldest job's real wait.
        if serving.trace_batch {
            serve_out!(
                "[ batch ] wave lanes {} queued {} waited_us {}",
                jobs.len(),
                queued_at_wave_start,
                waited.as_micros()
            );
        }
        if jobs.is_empty() {
            continue;
        }
        // A cohort the world front did not tag has no peers in the world's
        // ordered launch stream: its gate entries carry `UNTAGGED_GENERATION`,
        // which no tagged wave can pair. The refusal is the same one SIM4
        // exercises at the rank port (see `serve_untagged_dispatch`).
        if serve_untagged_dispatch(&mut serving, &mut jobs) {
            continue;
        }
        // An untagged dispatch has no wave id; every rank that serves it carries
        // the same reserved generation and the ordinal still separates the
        // launches. The generation rows in it are the `single` admission class;
        // a read (`/metrics`, `/v1/models`) claims no admission and is not
        // counted.
        let single_lanes = jobs
            .iter()
            .filter(|row| generation_route(&row.method, &row.path))
            .count();
        serving.note_admission_class("single", single_lanes);
        serving.begin_wave(UNTAGGED_WAVE);
        // Count the wave only once it has lanes: an all-malformed take is not a
        // dispatch and would inflate the wave count.
        record_admission_wave(
            serving
                .self_test
                .as_ref()
                .is_some_and(|state| state.armed()),
            jobs.len(),
            waited,
        );
        let outcome: std::result::Result<(), BatchFailure> = if jobs.len() == 1 {
            let row = jobs.pop().expect("one job");
            serving
                .handle(
                    row.stream,
                    row.method,
                    row.path,
                    row.body,
                    row.headers,
                    Some(row.enqueued_at),
                )
                .map_err(BatchFailure::Lane)
        } else {
            serving.handle_batch(jobs, &work, &mut queue, None)
        };
        let wave_ok = outcome.is_ok();
        if let Err(failure) = outcome {
            // The dispatch layer counted the failed request(s) and wrote a public
            // error where it still could; here we keep the detailed server log and
            // remember a context-killing CUDA error for /health and later requests.
            let e = match failure {
                BatchFailure::Lane(e) | BatchFailure::Wave(e) => e,
            };
            // Keep the real cause even during a stop: the client is answered
            // with the typed shutdown code, but an operator must still see a
            // dead context or a launch-gate timeout that happened to coincide
            // with SIGINT.
            serve_err!("[  warn  ] request: {e:#}");
            let mut dead = serving.context_dead;
            note_cuda_error(&mut dead, &e);
            serving.context_dead = dead;
        }
        // The dispatch wave ended: close the fleet sample, then refresh the
        // front's `/metrics` snapshot now, including the error counters. The
        // next scrape costs no queue slot.
        crate::planner_ledger::fleet::end_wave(wave_ok);
        serving.publish_metrics_snapshot();
    }
    // The signal asked for the stop, so this is a clean exit: every lane the
    // front already handed off is answered typed before the rank returns. The
    // wave that was executing has already been failed by the world abort and
    // answered by `abandon_wave`.
    if shutdown::requested() {
        // The warm is a detached background pass; stop it at its next chunk
        // before the rank drains and leaves, so a shutdown does not wait on a
        // plane read it will never use.
        crate::engram_resident::cancel_all();
        let answered = drain_shutdown(
            &mut queue,
            &work,
            &mut serving.metrics,
            &serving.cors_origins,
        );
        // The last (partial) census minute is part of the boot's receipt: a
        // builder's cell can stop before a 60 s boundary. The aborted round is
        // already discarded by the flush.
        serving.flush_round_journal();
        serving.flush_census();
        serve_err!(
            "[  STOP  ] Rank.  rank {} stopped on SIGINT; drained {answered} queued lane(s)",
            rank.unwrap_or(0)
        );
        // The rank is about to leave through the field drops. Mark the stop
        // before the park: after this line every remaining device-touching
        // destructor (`cuCtxDestroy_v2`, the mailbox worker joins, the pinned
        // plane frees) is an unbounded wait the exit does not need (#563
        // follow-up). The park below is the last producer that may use the
        // session; it keeps its own `abandoned_launch` guard, which is a
        // different question (whether the stream may still hold a launch).
        serving.stop_disposition = true;
        // The drain has stopped admission and the wave is aborted; the model
        // stream is fenced inside the park. This is the only trigger in this
        // slice: SIGTERM stays the immediate hard path. A stop that abandoned
        // an unproven launch makes the park keep the previous store instead:
        // that launch may still own the stream, so fencing it would be the
        // unbounded wait this drain exists to avoid.
        serving.park_warm_restart();
        persist_dp_ep_duration_cache_on_exit(dp_ep_duration_cache.as_ref(), serving.context_dead);
        // A queued launch still retained when the ledger seals has no read or
        // commit coming. Record its factual retirement on this rank; this does
        // not wait on or free the device owner.
        serving.retire_queued_for_ledger("stop");
        if let Some(recorder) = ledger {
            if let Some(stats) = recorder.finish()? {
                crate::serve::log_planner_fleet_stats(rank.unwrap_or(0), stats);
            }
        }
        return Ok(());
    }
    // A rank stops serving because its peers aborted the world, not because
    // the workload finished. Returning Ok here made the process exit 0 with no
    // error line; keep the cause and fail the rank so the supervisor's front
    // and `main` see it.
    if let Some(world) = crate::rank_group::installed() {
        if let Some(reason) = world.abort_reason() {
            let rank = rank.unwrap_or(0);
            if world.is_runtime_aborted() {
                crate::engram_resident::cancel_all();
                // The process is exiting on a runtime world abort (`main` takes
                // `_exit(1)` after printing `[  FAIL  ] World abort.`). Mark
                // stop disposition so `Serving::drop` joins Engram mailbox
                // workers and leaks the CUDA context, pinned staging, and
                // overflow buffers instead of entering unbounded
                // `cuStreamSynchronize` / `cuCtxDestroy_v2` / `cuMemFreeHost`
                // calls on a faulted GPU context (#2516 c140896).
                serving.stop_disposition = true;
            }
            serve_err!("[  FAIL  ] Rank.  rank {rank} stopped: {reason}");
            serving.flush_round_journal();
            serving.flush_census();
            anyhow::bail!("rank {rank} stopped: {reason}");
        }
    }
    serving.flush_round_journal();
    persist_dp_ep_duration_cache_on_exit(dp_ep_duration_cache.as_ref(), serving.context_dead);
    serving.retire_queued_for_ledger("end");
    if let Some(recorder) = ledger {
        if let Some(stats) = recorder.finish()? {
            crate::serve::log_planner_fleet_stats(rank.unwrap_or(0), stats);
        }
    }
    Ok(())
}

#[cfg(test)]
mod logprob_read_forwarding_tests {
    use super::*;
    use crate::logprobs_live::{LogprobRead, LogprobRow};
    use ember_core::logprobs::LogprobGeometry;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingReader {
        frame_bytes: Vec<u8>,
        alloc_calls: AtomicUsize,
        reuse_calls: AtomicUsize,
    }

    impl CountingReader {
        fn new(bytes: usize) -> Self {
            Self {
                frame_bytes: vec![0u8; bytes],
                alloc_calls: AtomicUsize::new(0),
                reuse_calls: AtomicUsize::new(0),
            }
        }
    }

    impl LogprobRead for CountingReader {
        fn row(
            &self,
            _slot: usize,
            _frame: usize,
            generation: i64,
            sequence: Option<i64>,
        ) -> Result<LogprobRow> {
            Ok(LogprobRow {
                tokens: vec![1],
                status: 0,
                generation,
                sequence: sequence.unwrap_or(1),
            })
        }

        fn frame(&self) -> Result<usize> {
            Ok(0)
        }

        fn table(&self, bytes: usize) -> Result<Vec<u8>> {
            Ok(vec![0u8; bytes])
        }

        fn frame_table(&self, geometry: &LogprobGeometry, frame: usize) -> Result<Vec<u8>> {
            self.alloc_calls.fetch_add(1, Ordering::Relaxed);
            let mut raw = Vec::new();
            self.read_frame_table_into(geometry, frame, &mut raw)?;
            Ok(raw)
        }

        fn read_frame_table_into(
            &self,
            geometry: &LogprobGeometry,
            _frame: usize,
            dst: &mut Vec<u8>,
        ) -> Result<()> {
            self.reuse_calls.fetch_add(1, Ordering::Relaxed);
            let len = geometry.frame_bytes();
            if dst.len() != len {
                dst.resize(len, 0);
            }
            dst[..len].copy_from_slice(&self.frame_bytes[..len]);
            Ok(())
        }
    }

    /// Simulates the legacy `SessionSlot` wrapper that omitted `read_frame_table_into`
    /// and therefore fell back to `LogprobRead`'s default `*dst = self.frame_table(..)`.
    struct LegacyNonForwardingWrapper<'a>(&'a CountingReader);

    impl LogprobRead for LegacyNonForwardingWrapper<'_> {
        fn row(
            &self,
            slot: usize,
            frame: usize,
            generation: i64,
            sequence: Option<i64>,
        ) -> Result<LogprobRow> {
            self.0.row(slot, frame, generation, sequence)
        }

        fn frame(&self) -> Result<usize> {
            self.0.frame()
        }

        fn table(&self, bytes: usize) -> Result<Vec<u8>> {
            self.0.table(bytes)
        }

        fn frame_table(&self, geometry: &LogprobGeometry, frame: usize) -> Result<Vec<u8>> {
            self.0.frame_table(geometry, frame)
        }
    }

    /// Mirrors `SessionSlot`'s fixed `LogprobRead` forwarding impl.
    struct ForwardingWrapper<'a>(&'a CountingReader);

    impl LogprobRead for ForwardingWrapper<'_> {
        fn row(
            &self,
            slot: usize,
            frame: usize,
            generation: i64,
            sequence: Option<i64>,
        ) -> Result<LogprobRow> {
            self.0.row(slot, frame, generation, sequence)
        }

        fn frame(&self) -> Result<usize> {
            self.0.frame()
        }

        fn table(&self, bytes: usize) -> Result<Vec<u8>> {
            self.0.table(bytes)
        }

        fn frame_table(&self, geometry: &LogprobGeometry, frame: usize) -> Result<Vec<u8>> {
            self.0.frame_table(geometry, frame)
        }

        fn read_frame_table_into(
            &self,
            geometry: &LogprobGeometry,
            frame: usize,
            dst: &mut Vec<u8>,
        ) -> Result<()> {
            self.0.read_frame_table_into(geometry, frame, dst)
        }
    }

    #[test]
    fn forwarding_read_frame_table_into_reuses_scratch_without_realloc() {
        let geometry = LogprobGeometry {
            frames: 2,
            lanes: 256,
            positions: 6,
            fields: 42,
            top_k: 20,
            selection_ids: false,
        };
        let frame_bytes = geometry.frame_bytes();
        let reader = CountingReader::new(frame_bytes);
        let fwd = ForwardingWrapper(&reader);
        let legacy = LegacyNonForwardingWrapper(&reader);

        let mut scratch = Vec::new();
        fwd.read_frame_table_into(&geometry, 0, &mut scratch)
            .unwrap();
        let ptr_before = scratch.as_ptr();
        let cap_before = scratch.capacity();
        for _ in 0..8 {
            fwd.read_frame_table_into(&geometry, 0, &mut scratch)
                .unwrap();
            assert_eq!(scratch.as_ptr(), ptr_before);
            assert_eq!(scratch.capacity(), cap_before);
        }
        assert_eq!(reader.alloc_calls.load(Ordering::Relaxed), 0);
        assert_eq!(reader.reuse_calls.load(Ordering::Relaxed), 9);

        // Contrast: omitting `read_frame_table_into` forces a fresh allocation every call.
        legacy
            .read_frame_table_into(&geometry, 0, &mut scratch)
            .unwrap();
        assert_eq!(reader.alloc_calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    #[ignore = "CPU release microbenchmark: run with --release -- --ignored --nocapture"]
    fn bench_logprob_frame_table_scratch_reuse_vs_alloc_fallback() {
        for (label, lanes, positions) in [
            ("C256_d6_258KiB", 256usize, 6usize),
            ("C512_d6_516KiB", 512, 6),
            ("C1024_d6_1MiB", 1024, 6),
            ("C1024_d24_4MiB", 1024, 24),
        ] {
            let geometry = LogprobGeometry {
                frames: 2,
                lanes,
                positions,
                fields: 42,
                top_k: 20,
                selection_ids: false,
            };
            let frame_bytes = geometry.frame_bytes();
            let reader = CountingReader::new(frame_bytes);
            let legacy = LegacyNonForwardingWrapper(&reader);
            let fwd = ForwardingWrapper(&reader);
            let iters = if frame_bytes >= 1_000_000 { 400 } else { 1500 };

            let mut scratch = Vec::new();
            // Warm up once.
            fwd.read_frame_table_into(&geometry, 0, &mut scratch)
                .unwrap();
            let mut sum_legacy = 0u64;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                legacy
                    .read_frame_table_into(&geometry, 0, &mut scratch)
                    .unwrap();
                sum_legacy = sum_legacy.wrapping_add(u64::from(scratch[0]));
            }
            let legacy_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

            let mut sum_fwd = 0u64;
            let t1 = std::time::Instant::now();
            for _ in 0..iters {
                fwd.read_frame_table_into(&geometry, 0, &mut scratch)
                    .unwrap();
                sum_fwd = sum_fwd.wrapping_add(u64::from(scratch[0]));
            }
            let fwd_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
            assert_eq!(sum_legacy, sum_fwd);
            eprintln!(
                "[bench_logprob_scratch] {label} ({frame_bytes} B): legacy_fallback={legacy_us:.2} us/step -> fwd_reuse={fwd_us:.2} us/step ({:.2}x)",
                legacy_us / fwd_us.max(1e-9)
            );
        }
    }
}
