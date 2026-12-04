//! The boot/dispatch loop, its process-state types and the prefill-free helpers; moved out of `serve.rs` unchanged (wave 2).
use super::plan::ExactCacheFacts;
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
/// dispatch thread's last published snapshot.
pub(crate) struct ActiveRequests {
    gauge: std::sync::Arc<std::sync::atomic::AtomicU64>,
    _ticket: crate::serve::drain::RequestTicket,
}

impl ActiveRequests {
    pub(crate) fn enter(metrics: &Metrics) -> Self {
        metrics
            .active_requests
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Self {
            gauge: std::sync::Arc::clone(&metrics.active_requests),
            _ticket: crate::serve::drain::GLOBAL.request(),
        }
    }
}

impl Drop for ActiveRequests {
    fn drop(&mut self) {
        self.gauge
            .fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// A write to a client that is no longer there. It is not a server failure: the
/// handler stops decoding and treats the request as an offline completion, so
/// the remaining budget is not spent on nobody.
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

/// Drop host writes the operator asked the runtime to skip.
///
/// `EMBER_SKIP_STAGING` is the same diagnostic the replay path uses: a buffer
/// whose value the package/device produces (or the acceptance harness pokes) is
/// not overwritten by the frame. Empty by default, so nothing changes in a
/// normal boot.
pub(crate) fn unskipped<'a>(
    writes: Vec<&'a ember_core::frame::FrameWrite>,
    dir: &ember_core::Directory,
) -> Vec<&'a ember_core::frame::FrameWrite> {
    if std::env::var_os("EMBER_SKIP_STAGING").is_none() {
        return writes;
    }
    writes
        .into_iter()
        .filter(|w| !crate::skip_staging(w, dir))
        .collect()
}

/// Populate `out` with unskipped frame writes, reusing `out`'s buffer and
/// taking a pre-checked `skip_enabled` flag so hot launch loops avoid repeated
/// `EMBER_SKIP_STAGING` environment lookups and `Vec` allocations.
pub(crate) fn unskipped_into<'a>(
    writes: impl IntoIterator<Item = &'a ember_core::frame::FrameWrite>,
    dir: &ember_core::Directory,
    skip_enabled: bool,
    out: &mut Vec<&'a ember_core::frame::FrameWrite>,
) {
    out.clear();
    if !skip_enabled {
        out.extend(writes);
    } else {
        out.extend(writes.into_iter().filter(|w| !crate::skip_staging(w, dir)));
    }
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
///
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

/// A client that has already closed its write side (FIN) cannot receive a
/// status line or an event. `peek` does not consume a request's unread bytes;
/// a non-blocking probe is restored immediately. An unreadable probe is not
/// evidence of a close, so only `Ok(0)` counts.
pub(crate) fn peer_closed(stream: &std::net::TcpStream) -> bool {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        let mut byte = 0u8;
        // SAFETY: `stream` owns an open socket fd for the duration of this
        // borrow and `&mut byte` is a valid 1-byte writable buffer.
        // `MSG_PEEK | MSG_DONTWAIT` probes EOF in one syscall without mutating
        // `O_NONBLOCK` on the shared open file description.
        let n = unsafe {
            libc::recv(
                stream.as_raw_fd(),
                (&mut byte as *mut u8).cast::<libc::c_void>(),
                1,
                libc::MSG_PEEK | libc::MSG_DONTWAIT,
            )
        };
        n == 0
    }
    #[cfg(not(target_os = "linux"))]
    {
        if stream.set_nonblocking(true).is_err() {
            return false;
        }
        let mut byte = [0u8; 1];
        let closed = matches!(stream.peek(&mut byte), Ok(0));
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
    #[cfg(test)]
    pub(crate) fn empty() -> Self {
        Self {
            session: None,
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
    use crate::mtp_serve::{SpecSampler, VOCABULARY_FILTER_CUTOFF, VOCABULARY_PARALLEL_COMPLETE};

    // Without either target marker no frame can launch the sharded verifier
    // or an orphan cutoff. Gathered-only packages need no decryption here.
    let inspect_frames = directory.catalog.iter().any(|row| {
        matches!(
            row.function.as_str(),
            VOCABULARY_PARALLEL_COMPLETE | VOCABULARY_FILTER_CUTOFF
        )
    });
    catalog.classify_sampler(|graph_name| {
        let row = directory.graph(graph_name).ok_or_else(|| {
            anyhow::anyhow!(
                "the verified rank-0 directory has no speculative graph {graph_name} to classify"
            )
        })?;
        if !inspect_frames {
            return Ok(SpecSampler::GatheredLogits);
        }
        let mut check = || {
            let graph = pkg
                .graph(metadata, publisher_key, namespace, graph_name)
                .with_context(|| {
                    format!("reading the verified rank-0 speculative graph {graph_name} for its sampler")
                })?;
            let declared = row.non_edge_records.saturating_add(row.edge_records);
            if declared != 0 && graph.records.len() as u64 != declared {
                anyhow::bail!(
                    "the verified rank-0 frame {graph_name} has {} record(s) but its signed row \
                     declares {declared}; the frame and catalogue cannot be matched",
                    graph.records.len()
                );
            }
            crate::mtp_serve::spec_sampler_from_frame(&graph, &directory.catalog).with_context(|| {
                format!("resolving the verified rank-0 frame {graph_name} against its catalogue")
            })
        };
        if let Some(world) = crate::rank_group::installed_ref() {
            world.boot_spec_verifier(namespace, graph_name, check)
        } else {
            check()
        }
    })
}

/// `ember serve`: load once, then answer requests over HTTP.
#[allow(clippy::too_many_arguments)]
pub(crate) fn serve(
    package: &Path,
    publisher: &Path,
    gpu: i32,
    rank: Option<usize>,
    vmm: Option<&Path>,
    hygiene: KvHygiene,
    template_path: Option<&Path>,
    contract_mode: bool,
    engram_choice: crate::engram_delivery::EngramMode,
    no_thinking: bool,
    api_keys: Option<&std::sync::Arc<super::api_keys::ApiKeys>>,
    request_log: Option<&Path>,
    capture_dir: Option<&Path>,
    cors_origins: &[String],
    prefix_cache: bool,
    allow_ignore_eos: bool,
    allow_test_requests: bool,
    greedy: bool,
    // Run the boot self-test before any client is served. `Off` leaves the
    // boot byte-identical to the pre-self-test path.
    self_test: crate::serve::self_test::Handle,
    prefill_split: usize,
    prefill_chunk: Option<usize>,
    prefill_policy: PrefillPolicy,
    prefill_avoid_prefill256: bool,
    prefill_batch: PrefillBatch,
    decode_attn: DecodeAttn,
    decode_step: DecodeStep,
    max_batch: usize,
    decode_wave: DecodeWave,
    // Captured widths the batched exact-width ladder must not select. Empty by
    // default on every wave; an explicit list is a diagnostic for `batched`.
    decode_exclude: DecodeExclusions,
    // Diagnostic determinism mode. Off by default; when set, the scheduling and
    // boot state below are forced and the normal path is byte-identical.
    // `full` additionally inserts the D2 departure fence.
    deterministic: Option<crate::deterministic::Level>,
    // Diagnostic teacher-forcing for `/v1/completions`; refuses
    // `forced_tokens` everywhere else. Off by default.
    diagnostic_forced_decode: bool,
    batch_settle_us: u64,
    batch_hold_us: u64,
    batch_settle_mode: crate::admission::SettleMode,
    wave_settle_us: u64,
    wave_settle_mode: crate::admission::SettleMode,
    // The adaptive wave gather: the quiet gap after the last head arrival and
    // the cap from the first arrival. Both zero `--deterministic`; the fixed
    // arm ignores them.
    wave_quiet_gap_us: u64,
    wave_gather_cap_us: u64,
    admission_mode: crate::continuous::AdmissionMode,
    admission_prefill_chunk: usize,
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
    gpus: Option<&str>,
    admission: ember_core::payload2::AdmissionOptions,
) -> Result<()> {
    shutdown::install()?;
    // Deterministic diagnostic mode: every scheduling input below is forced to
    // the value that makes the boot a function of the request sequence. The
    // default path shadows nothing and stays byte-identical.
    let deterministic_level = deterministic;
    let deterministic = deterministic.is_some();
    let deterministic_full = deterministic_level.is_some_and(crate::deterministic::Level::is_full);
    if deterministic {
        if vmm.is_some() {
            config_bail!(
                "--deterministic cannot combine with --vmm: the trace maps weights and cache \
                 as one allocation set, so the boot pass cannot zero it"
            );
        }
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
    let batch_settle_mode = if deterministic {
        crate::admission::SettleMode::Adaptive
    } else {
        batch_settle_mode
    };
    let wave_settle_us = if deterministic { 0 } else { wave_settle_us };
    let wave_settle_mode = if deterministic {
        crate::admission::SettleMode::Adaptive
    } else {
        wave_settle_mode
    };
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
    // A raw signed export carries no capture template: without one, template
    // replay has no writes to synthesize a request frame from, so the empty
    // frame serves nothing. Contract staging is then the only request-frame
    // source, and it is selected here rather than left to an operator flag the
    // package itself requires. The declarations are checked immediately after
    // load (`PackageContracts::load_signed`); a package without them refuses
    // boot instead of serving an empty frame.
    let contract_auto = !contract_mode && template_path.is_none();
    let contract_mode = contract_staging_selected(contract_mode, template_path);
    if contract_auto {
        serve_out!(
            "[    NOTE  ] Contract.  no --synth-template; staging from the package's signed \
             declarations"
        );
    }
    // A bounded accept front whose permits are below the admission bounds
    // cannot even tell a client to wait: the queue plus the wave occupy every
    // permit. The default keeps those two bounds plus headroom, with the
    // historical 64 floor, so the boot warning never fires on defaults.
    let connections_requested = max_connections;
    let connections_derived = connections_requested.is_none();
    let max_connections = connections_requested
        .unwrap_or_else(|| default_max_connections(max_queue.max(1), max_batch));
    if let Some(list) = gpus {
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
        let devices = parse_gpu_list(list).map_err(crate::serve::config_refusal)?;
        // A one-device world is a valid front: it is how the seconds-scale
        // single-5090 continuous A/B reaches the same `world_proxy` admission
        // path as a four-rank boot. It adds one loopback hop, not a second
        // rank.
        let world = crate::rank_group::install(
            devices.clone(),
            std::time::Duration::from_millis(launch_gate_timeout_ms),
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
        // Before any rank thread exists: `process` moves every current thread
        // onto the cards' nodes, and each rank pins itself below before it
        // opens its context.
        let placement = crate::serve::placement::WorldPlacement::from_env(&devices)
            .map_err(crate::serve::config_refusal)?;
        if let Some(detail) = placement.summary() {
            if placement.degraded() {
                serve_err!("[  warn  ] Placement.  {detail}");
            } else {
                serve_out!("[    OK    ] Placement.  {detail}");
            }
        }
        if let Err(error) = placement.apply_process() {
            serve_err!("[  warn  ] Placement.  process left unpinned: {error}");
        }
        // Before any rank calls `engram_resident::start`: the warm thread a
        // rank spawns reads this to pin itself to the cards' node.
        crate::serve::placement::install_engram_placement(&devices)
            .map_err(crate::serve::config_refusal)?;
        let placement = &placement;
        return std::thread::scope(|scope| -> Result<()> {
            // Keep every rank handle: a rank's late configuration refusal
            // (a bad package, an occupied internal port) must reach `main` as
            // the typed marker, not only as the world abort it causes.
            let mut ranks = Vec::with_capacity(devices.len());
            for (rank, gpu) in devices.iter().enumerate() {
                let internal_port = internal[rank];
                let world = std::sync::Arc::clone(&world);
                let admission = admission.clone();
                let decode_exclude = decode_exclude.clone();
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
                            vmm,
                            hygiene,
                            template_path,
                            contract_mode,
                            engram_choice,
                            no_thinking,
                            api_keys,
                            // One collector per process: rank 0 owns the log
                            // and capture; a sibling rank's records would
                            // interleave without adding a rank-local fact the
                            // log already carries.
                            (rank == 0).then_some(request_log).flatten(),
                            (rank == 0).then_some(capture_dir).flatten(),
                            cors_origins,
                            legacy_prefix_cache,
                            allow_ignore_eos,
                            allow_test_requests,
                            greedy,
                            self_test.clone(),
                            prefill_split,
                            prefill_chunk,
                            prefill_policy,
                            prefill_avoid_prefill256,
                            prefill_batch,
                            decode_attn,
                            decode_step,
                            max_batch,
                            decode_wave,
                            decode_exclude.clone(),
                            deterministic_level,
                            diagnostic_forced_decode,
                            batch_settle_us,
                            batch_hold_us,
                            batch_settle_mode,
                            wave_settle_us,
                            wave_settle_mode,
                            wave_quiet_gap_us,
                            wave_gather_cap_us,
                            admission_mode,
                            admission_prefill_chunk,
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
                    world.abort(0, format!("world front failed: {error:#}"));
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
        crate::serve::placement::install_engram_placement(&[gpu])
            .map_err(crate::serve::config_refusal)?;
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
    let vmm = match vmm {
        Some(path) => {
            let text = std::fs::read_to_string(path).map_err(|error| match error.kind() {
                // A named file that is absent or unreadable is configuration;
                // any other IO failure is transient and stays exit 1.
                std::io::ErrorKind::NotFound
                | std::io::ErrorKind::PermissionDenied
                | std::io::ErrorKind::InvalidInput => crate::serve::config_refusal(format!(
                    "reading --vmm {}: {error}",
                    path.display()
                )),
                _ => anyhow::Error::new(error).context(format!("reading --vmm {}", path.display())),
            })?;
            Some(ember_core::vmm::parse_vmm(&text).map_err(crate::serve::config_refusal)?)
        }
        None => None,
    };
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
        deterministic_level,
    )?;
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
    let contracts = crate::contract_stage::PackageContracts::load_signed(package, &meta)
        .map_err(crate::serve::config_refusal)?;
    if let Some(payload2) = meta.as_payload2() {
        for graph in payload2.unserved_graphs() {
            serve_out!(
                "[    NOTE  ] Graphs.   {} present, not used ({})",
                graph.name,
                graph.reason
            );
        }
    }
    // Decided from the package's graph contracts, not its name: an
    // `--mtp-only` export declares no `decode`/`decodeN` graph at all.
    let dense_decode = crate::serve::decode_graph_for(&contracts.model, 1).is_some();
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
            "[    NOTE  ] MTP.     package declares no dense decode graph; every step runs on \
             the speculative catalog (width one where a dense step would run)"
        );
    }
    let model_id = contracts.serving_model_id.clone();
    let max_tokens = contracts.max_sequence_tokens;
    let snapshots = contracts.serving_snapshots;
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
        serve_out!(
            "[    NOTE  ] Batch.  --max-batch {max_batch} exceeds the package's {serving_concurrency} request slots; capping"
        );
    }
    // A batched wave cannot exceed the widest declared decodeN: it would
    // stage more rows than the graph computes (the P0 uncomputed-lane
    // corruption). An MTP boot may also use the catalog's captured
    // speculative batch, which does not run the dense decode graph.
    let spec_cap = mtp_preflight
        .as_ref()
        .and_then(|eligibility| match eligibility {
            crate::mtp_serve::PackageEligibility::Eligible(catalog) => Some(catalog.max_batch()),
            _ => None,
        });
    // A per-lane wave launches `decode1` once per lane, so the widest
    // declared `decodeN` does not bound its lane count; the package's request
    // slots and the speculative catalog still do.
    let dense_width = if decode_wave.per_lane() {
        None
    } else {
        decode_width(&contracts.model)
    };
    let batch_cap = batch_cap_with_spec(
        serving_concurrency as usize,
        dense_width,
        spec_cap,
        max_batch,
    );
    if max_batch > batch_cap
        && (dense_width.is_some_and(|width| width < max_batch) || spec_cap.is_some())
    {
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
    // The automatic session cache must not make a package unbootable that the
    // previous no-reuse default served: a declared shared ring with fewer than
    // two rows above the live block cannot hold resident checkpoint entries.
    // Fall back to the no-reuse path for the automatic arm only; an explicit
    // --prefix-cache keeps its typed geometry refusal, and a page-size
    // disagreement between the signed contracts still refuses below.
    if session_cache_enabled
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
    let auto_pool_possible = session_cache_auto_pool(
        kv_pool_pages,
        session_cache_enabled,
        contract_mode,
        contracts.model.cache.page_tokens,
        serving_page_tokens,
        s.plan.buffers.iter().any(|b| b.name == "page_tables"),
    );
    // The session cache with no explicit capacity must never keep the static
    // path silently: the note below names the package fact that stopped the
    // auto arm. Only the missing-prerequisite arm has no `kv_pool_boot` error
    // to borrow, so this is computed here and printed with the other two.
    let auto_pool_blocker = if session_cache_enabled && kv_pool_pages == 0 && !auto_pool_possible {
        session_cache_auto_pool_blocker(
            contract_mode,
            contracts.model.cache.page_tokens,
            serving_page_tokens,
            s.plan.buffers.iter().any(|b| b.name == "page_tables"),
        )
    } else {
        None
    };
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

    let (declared, mut hygiene_boot) = map_cache_and_patch(
        &mut s,
        vmm.as_ref(),
        // No operator patch table: a reference-layout package auto-selects the
        // gb202 table, and every other package maps its own declared planes.
        None,
        false,
        cache_gib << 30,
        cache_state_rows,
        hygiene,
    )?;
    // One page count bounds every request: the narrowest plane the declared-plane mapper
    // mapped, or - on a boot that mapper did not run - the region the runtime places.
    let mut backed = declared.as_ref().and_then(Declared::backed);
    let mut kv_planes: Vec<crate::session::KvPlane> = declared
        .as_ref()
        .map(|d| d.kv_planes.clone())
        .unwrap_or_default();
    let region_owner = crate::session::explicit_region_mapper_runs(declared.as_ref());
    // A reference-packed package leaves its planes unplaced: the allocation table says
    // `va = 0` and the graphs carry one arena-base argument instead of pointers, so the
    // runtime maps the region and tells the scheduler how many pages it got.
    crate::session::apply_state_writes(&mut s)?;
    if cache_gib > 0 {
        if let Some(declared) = declared.as_ref() {
            serve_out!(
                "[    OK    ] Cache.  --cache-gib {cache_gib} GiB applied to the package's \
                 own {} planes: {} pages of {} B per plane (memory_capacity)",
                declared.mapped,
                declared.pages,
                declared.page_bytes
            );
        } else if region_owner {
            if let Some(region) = crate::session::map_cache_region(
                &s.cuda,
                &s.plan,
                cache_gib << 30,
                hygiene,
                &mut hygiene_boot,
            )? {
                backed = Some(BackedPages {
                    pages: region.pages,
                    page_bytes: region.page_bytes,
                });
                kv_planes = region.planes.clone();
                crate::session::write_buffer_i64s(
                    &mut s,
                    "memory_capacity",
                    &[region.states as i64, region.pages as i64],
                )?;
                // Read it back: a write that lands somewhere the kernels do not read looks
                // exactly like a package that ignores it, and the value the package was
                // exported with (a small export-time pool) stays there instead.
                if let Ok(back) = crate::session::read_i64s(&s, "memory_capacity", 2) {
                    serve_out!("[    OK    ] Cache.  memory_capacity reads back {back:?}");
                }
                serve_out!(
                    "[    OK    ] Cache.  memory_capacity = [{} state rows, {} pages], page 0 at {:#x}",
                    region.states, region.pages, region.base
                );
                // The schedule table: a reference-packed init graph binds neither of these,
                // but its maintenance kernel reads `Slots[row]` and `Epochs[row]` to decide
                // whether a command is valid, so they are the runtime's to write. Left
                // uninitialised they are device garbage and every init is refused with
                // 64 + INVALID_COMMAND = 72.
                let concurrency = s.plan.concurrency.max(1) as usize;
                let slots: Vec<i32> = (0..concurrency as i32).collect();
                if crate::session::write_buffer_i32s(&mut s, "row_slot_ids", &slots).is_err() {
                    serve_err!("[  warn  ] Schedule. no row_slot_ids in this package");
                }
                let generations: Vec<i64> = vec![1; concurrency];
                if crate::session::write_buffer_i64s(&mut s, "row_generations", &generations)
                    .is_err()
                {
                    serve_err!("[  warn  ] Schedule. no row_generations in this package");
                }
            }
        }
    }
    if hygiene.zeroes_at_boot() {
        if kv_planes.is_empty() {
            serve_err!(
                "[  warn  ] Hygiene.  --kv-hygiene {hygiene} has no mapped KV plane geometry \
                 for this boot; first-use and reuse clears are inactive (the boot-time pass \
                 still ran). A reference-layout serve needs a declared or region-mapped \
                 plane to clear a page id"
            );
        }
        hygiene_boot.finish(&s.cuda, hygiene, 0)?;
    }
    if let Some(b) = backed {
        serve_out!(
            "[    OK    ] Cache.  request window bounded by {} pages of {} B per plane",
            b.pages,
            b.page_bytes
        );
    }
    let mut world_pages: Option<u64> = None;
    if let Some(world) = crate::rank_group::installed() {
        // The request window is a world property: a page id is backed on every
        // rank, so the minimum page count over ranks is the whole world's
        // window. Bytes are not comparable here when ranks report a declared
        // extent (106,496 pages) beside a mapped one (94,063): the minimum byte
        // total then names the wrong rank, and every rank would admit a
        // different length.
        let kv_bytes = backed
            .map(|b| b.pages.saturating_mul(b.page_bytes))
            .or_else(|| {
                declared
                    .as_ref()
                    .map(|d| d.pages.saturating_mul(d.page_bytes))
            })
            .unwrap_or(0);
        let local_pages = backed.map_or(0, |b| b.pages);
        let state_bytes = crate::session::state_pool_bytes(&s.plan);
        let capacity = world
            .report_capacity(rank.unwrap_or(0), kv_bytes, local_pages, state_bytes)
            .map_err(|error| anyhow::anyhow!("{error}"))?;
        world_pages = Some(capacity.kv_pages);
        serve_out!(
            "[    OK    ] World capacity.  KV {:.2} GiB / {} page(s) (rank {} limiting) · \
             state {:.2} GiB (rank {} limiting) · this rank mapped {:.2} GiB KV",
            capacity.kv_bytes as f64 / (1u64 << 30) as f64,
            capacity.kv_pages,
            capacity.kv_limiting_rank,
            capacity.state_bytes as f64 / (1u64 << 30) as f64,
            capacity.state_limiting_rank,
            kv_bytes as f64 / (1u64 << 30) as f64,
        );
        // Placement reads `backed_pages()` for every page window, restore
        // window and snapshot decision, and the auto pool / the
        // `--kv-pool-pages` bound read the same backing. Clamp the local
        // backing to the world minimum here, once, so every page decision and
        // both pool arms size from the same count: a rank that mapped 18 more
        // pages cannot place a window or lease a pool page its peers cannot
        // back.
        let local_pages = backed.map_or(0, |local| local.pages);
        backed = world_clamped_backing(backed, world_pages);
        if let Some(after) = backed {
            if after.pages < local_pages {
                serve_out!(
                    "[    OK    ] World capacity.  placement and the KV pool clamped from \
                     {} to {} pages (the world minimum)",
                    local_pages,
                    after.pages
                );
            }
        }
    }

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
    let template = match template_path {
        Some(path) if !contract_mode => {
            let text = std::fs::read_to_string(path)?;
            ember_core::parse_frame(&text, &s.plan, &s.dir)?
        }
        _ => ember_core::Frame {
            writes: Vec::new(),
            launch_streams: Vec::new(),
            launches: 0,
            host: Vec::new(),
            unresolved: Vec::new(),
        },
    };

    let stream = s.cuda.stream_create()?;
    // A separate stream for the lookahead readback: its copy waits on the
    // in-flight step's event, not on the prefetched graph on `stream`.
    let readback_stream = s.cuda.stream_create()?;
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
    let engram = match metadata.as_ref().map_or(Ok(None), |m| match m {
        // Each rank stages its own span of a partitioned table: rank 1's
        // device ids run past rank 0's row count, so a catalog built from rank
        // 0's staging refuses them and hashes rank 0's heads on the host.
        ember_core::Metadata::P2(p2) => {
            ember_core::engram::EngramCatalog::from_payload2(p2.as_ref(), rank.unwrap_or(0) as u32)
                .map(Some)
        }
        ember_core::Metadata::V6(f6) => ember_core::engram::EngramCatalog::from_format6_index(
            f6.index,
            &f6.data,
            f6.payload_len,
        ),
        ember_core::Metadata::V4(_) => Ok(None),
    }) {
        Ok(catalog) => catalog,
        Err(error) => config_bail!("Engram catalog: {error}"),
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
    let engram_boot = match (&engram, metadata.as_ref()) {
        (Some(catalog), Some(ember_core::Metadata::P2(p2)))
            if crate::engram_delivery::boots_row_sources(engram_mode) =>
        {
            let shared = crate::rank_group::installed()
                .map(|world| std::sync::Arc::clone(world.engram_planes()));
            Some(
                ember_core::engram::EngramBootSources::open_shared(p2, catalog, shared.as_deref())
                    .with_context(|| "opening the resident Engram scale planes")?,
            )
        }
        _ => None,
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
        if boot.mapped_weight_bytes > 0 {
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
    // Hold the residency plan until `MailboxDelivery` and `SnapshotOverflow`
    // finish their `cuMemHostAlloc(DEVICEMAP)` host pinnings: starting
    // `mlock(196.6 GB)` before those allocations contended on Linux
    // `mm->mmap_lock` write locks. The pass still launches before listener
    // bind, catalogue seed, and `/health` 200.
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
                //; plus TerminalPrefill (14),
                // the full prefill a terminal export launches. A graph outside
                // every served family is present/not used and never launches,
                // so it gets no readiness mailbox.
                .filter(|graph| {
                    ember_core::is_served_graph_name(&graph.name)
                        && !graph.name.starts_with("packed-proposal")
                        && matches!(graph.kind, 4 | 5 | 8 | 9 | 12 | 14)
                })
                .map(|graph| graph.name.clone())
                .collect();
            crate::engram_delivery::zero_compact_planes(&s, catalog)?;
            let sources = std::mem::take(&mut engram_sources);
            engram_delivery = Some(crate::engram_delivery::MailboxDelivery::new(
                &mut s, catalog, sources,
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

    let (tokenizer, tokenizer_digest) = {
        let mut load_tokenizer = || -> Result<(std::sync::Arc<ember_core::Tokenizer>, [u8; 32])> {
            let blob = s.pkg.read_blob("tokenizer")?;
            let mut digest = [0u8; 32];
            digest.copy_from_slice(&Sha256::digest(&blob));
            let tok = ember_core::Tokenizer::from_json(&blob)?;
            Ok((std::sync::Arc::new(tok), digest))
        };
        if let Some(world) = crate::rank_group::installed() {
            world
                .boot_tokenizer(load_tokenizer)
                .map_err(crate::serve::config_refusal)?
        } else {
            load_tokenizer().map_err(crate::serve::config_refusal)?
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
    let page_tokens = contracts
        .require_agreeing_page_tokens()
        .map_err(crate::serve::config_refusal)?;
    // The row bound an addressable sequence gets from `page_tables` applies
    // only when the plan has the buffer. `page_table_reach` answers 1 for an
    // absent buffer - a real row width, not a "no bound" sentinel - and a
    // contract/static-slice boot without the buffer must keep the declared
    // window, exactly as `kv_pool_boot` does.
    let declares_page_tables = s.plan.buffers.iter().any(|b| b.name == "page_tables");
    let page_table_reach = crate::session::page_table_reach(&s.plan);
    let page_table_row_bound = page_table_row_bound(&s.plan);
    let addressable_tokens =
        effective_context(max_tokens, page_table_row_bound, page_tokens as u64);
    // PX1's package/namespace identity, built from the verified package facts.
    // With reuse off it is `None`: no identity is computed, no policy runs and
    // the metrics document stays the legacy one.
    let prefix_boot = if prefix_cache {
        let content = meta.content()?;
        // A legacy package carries no signed declaration. Reuse is opt-in, so
        // derive the identity only here: a boot with reuse off computes
        // nothing. Formats 4/6 use their v1 sections over signed table/catalog
        // digests. Every payload-2 package, including a single-rank one, uses
        // the v2 rank set under the derived domain, so the digest is
        // package-wide and never equals a declaration's v1/v2 digest.
        let (content_id, content_origin) = match content.as_ref() {
            Some(declared) => (
                Some(ContentDigest::new(declared.digest)),
                Some(ContentOrigin::Declared),
            ),
            None => {
                // The derived-v2 pass hashes signed metadata digests only, so
                // it completes in seconds even on the 490 GB package. Time it
                // and report the exact bytes in the one Prefix line below.
                let started = std::time::Instant::now();
                let derived =
                    ember_core::content::derive(&mut s.pkg, &meta, &s.pk).with_context(|| {
                        format!(
                            "deriving the package content identity of {} for prefix reuse",
                            package.display()
                        )
                    })?;
                let elapsed_ms = started.elapsed().as_millis() as u64;
                (
                    Some(ContentDigest::new(derived.identity.digest)),
                    Some(ContentOrigin::DerivedV2 {
                        bytes_hashed: derived.bytes_hashed,
                        elapsed_ms,
                    }),
                )
            }
        };
        Some(PrefixBoot {
            content_id,
            content_origin,
            weights: Some(prefix_model_digest(
                content.as_ref(),
                &contracts.serving_model_id,
                &s.plan,
            )),
            tokenizer: Some(ContentDigest::new(tokenizer_digest)),
            // The state mode is part of the cache identity: see
            // `cache_namespace`. A dense boot keeps the operator's namespace
            // byte-for-byte; a speculation-capable boot appends the
            // continuation suffix, so an entry written by one mode is never a
            // candidate for the other.
            namespace: crate::serve::cache::cache_namespace(namespace, continuation_mode),
            // The same fact at selection time: a restore on this boot demands a
            // row the speculative arm staged (`prefix_eligible`).
            mode: continuation_mode,
            context: ContextGeometry {
                // The prefix key names the sequence this boot can address, not
                // the declared window alone: a page row narrower than the
                // declaration cannot key a prefix it could never serve.
                context_tokens: addressable_tokens.min(u32::MAX as u64) as u32,
                page_tokens: page_tokens as u32,
            },
            // This build has no adapter/LoRA identity to prove.
            adapter: AdapterIdentity::Base,
            engram: match engram_mode {
                crate::engram_delivery::EngramMode::Full => EngramIdentity::Full,
                crate::engram_delivery::EngramMode::Skip => EngramIdentity::Off,
            },
            capacity_pages: backed.map(|pages| pages.pages),
            page_bytes: backed.map_or(0, |pages| pages.page_bytes),
        })
    } else {
        None
    };
    if let Some(boot) = prefix_boot.as_ref() {
        serve_out!(
            "[    OK    ] Prefix. identity {} · {} capacity page(s) of {} B · adapter {} · \
             state mode {}",
            boot.identity_description(),
            boot.capacity_pages
                .map_or("unbounded".to_string(), |pages| pages.to_string()),
            boot.page_bytes,
            if matches!(boot.adapter, AdapterIdentity::Base) {
                "base"
            } else {
                "unsupported"
            },
            continuation_mode.code()
        );
    }
    // The previous boot's one-lane dense step, carried at the path
    // EMBER_MTP_CALIBRATION names. The sidecar is opt-in: unset keeps the
    // default dense calibration. When enabled it lets the first one-lane
    // request take the speculative probe; the first real dense step of this
    // boot replaces it. A boot with no receipt path has no record, and a
    // missing, foreign, corrupt or out-of-bounds record is cold. The load
    // prints this boot's one `calibration:` line.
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
        crate::mtp_calibration::boot(
            crate::mtp_calibration::Store::path(receipt_cache.as_deref()),
            mtp_package_key
                .as_deref()
                .expect("an MTP-serving boot keys its calibration"),
            mtp_card_key.as_deref(),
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
    // The chunk width follows the package's own serving declaration (what the
    // reference runtime prefills with), bounded by the widest prefill bucket it
    // declares. A package that declares neither keeps the layout default:
    // instantiation is lazy, so the only cost of a wide rung is the first prompt
    // that needs it - 13 ms for the store's rungs, and on the reference package's
    // gb202 rungs more than nine minutes for one 2,048-token graph. That is why
    // the reference layout still falls back to 128, and the default is decided
    // here, where the plan and the signed declaration are both known.
    let reference_layout = crate::session::plan_is_reference_layout(&s.plan);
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
    if admission_mode.is_continuous() {
        if admission_prefill_chunk == 0 {
            config_bail!("--admission-prefill-chunk must be at least 1 token");
        }
        serve_out!(
            "[    OK    ] Admission.  continuous: joiner prefill chunk {}, boot chunk {}, \
             width {}",
            admission_prefill_chunk,
            prefill_chunk,
            max_batch
        );
    }
    crate::contract_stage::set_prefill_chunk(prefill_chunk);
    crate::prefill_policy::set_avoid_prefill256_final(prefill_avoid_prefill256);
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
        if prefill_avoid_prefill256 {
            "avoids prefill256 (diagnostic)"
        } else {
            "package ladder, prefill256 allowed"
        }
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
            //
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
             capacity {}, graphs {}); not servable: no graph node writes {}",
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
    let grammar = crate::grammar_serve::detect(&mut s, &contracts, namespace).map_err(|error| {
        crate::serve::config_refusal(format!(
            "validating the package's grammar capability: {error:#}"
        ))
    })?;

    // I9: live state rows and snapshot rows are one pool index space. Validate
    // the ring, and the two page-size declarations reuse depends on, before the
    // listener exists, so a boot that would alias roles or restore physical
    // pages at the wrong stride refuses instead of serving. With reuse on the
    // ring also needs the two rows I8 assumes; the declared ring is never
    // widened.
    let shared = declared.as_ref().is_some_and(|d| d.snapshot_row_lo > 0);
    if contract_mode && !shared {
        let (va, rows, bytes) =
            crate::session::scratch_state_requirement(&s.plan, batch_cap, mtp_execution_block)?;
        let end = va
            .checked_add(bytes)
            .ok_or_else(|| anyhow::anyhow!("scratch state range address overflows"))?;
        let mapped = declared.as_ref().is_some_and(|d| {
            d.ranges
                .iter()
                .any(|(name, start, stop)| name == "continuations" && *start <= va && *stop >= end)
        }) || vmm.as_ref().is_some_and(|v| v.covers(va, bytes))
            || reference_snapshot_pool_covers(
                crate::session::plan_is_reference_layout(&s.plan),
                vmm.is_some(),
                // Serve always maps the cache; --no-cache is gone.
                true,
                va,
                bytes,
                ember_core::cache::SNAPSHOT_BYTES,
            );
        if !mapped {
            config_bail!(
                "dedicated snapshot fallback does not map null/live/scratch state through row {}",
                rows - 1
            );
        }
        let capacity = crate::session::read_i64s(&s, "memory_capacity", 2)?;
        if capacity.first().copied().unwrap_or(0) < rows as i64 {
            crate::session::write_buffer_i64s(
                &mut s,
                "memory_capacity",
                &[rows as i64, capacity.get(1).copied().unwrap_or(0)],
            )?;
        }
        let effective = crate::session::read_i64s(&s, "memory_capacity", 2)?;
        if effective.first().copied().unwrap_or(0) < rows as i64 {
            config_bail!(
                "memory_capacity covers {} state rows, but scratch snapshots require {rows}",
                effective.first().copied().unwrap_or(0)
            );
        }
    }
    let boot = if shared {
        boot_cache(
            prefix_cache,
            page_tokens,
            serving_page_tokens,
            snapshots,
            batch_cap,
            mtp_execution_block,
        )
        .map_err(crate::serve::config_refusal)?
    } else {
        let per_request = mtp_execution_block.unwrap_or(2);
        let slot_lo = (batch_cap as i64)
            .saturating_mul(i64::try_from(per_request).unwrap_or(i64::MAX))
            .saturating_add(1);
        BootCache {
            slot_lo,
            slot_hi: slot_lo - 1,
        }
    };
    let (slot_lo, declared_hi) = (boot.slot_lo, boot.slot_hi);
    // The mapper clipped the ring to the rows the state pool and the aliasable
    // KV planes can actually back. Intersect the boot's declared range with
    // that capacity so no allocator can name an unbacked row; with no mapped
    // shared ring (`snapshot_pages` empty) the ring is empty.
    let backed_ring = declared
        .as_ref()
        .filter(|declared| declared.snapshot_row_lo > 0)
        .map(|declared| declared.snapshot_pages.len() as i64);
    let slot_hi = backed_snapshot_hi(slot_lo, declared_hi, backed_ring);
    let snapshot_rows = slot_hi.saturating_sub(slot_lo).saturating_add(1);

    // The paged path is opt-in and fails closed: an unknown page size, a plan
    // without page tables, an unmapped cache, or a combination the slice does
    // not support is refused by name before the port opens. The automatic
    // session cache with `--kv-pool-pages 0` is the auto arm: the
    // capacity is every page the boot mapped in its narrowest KV plane. The
    // pool allocates from that existing mapping, so it adds no device KV
    // memory; the auto decision is disclosed on the boot line.
    let auto_pool_capacity = if auto_pool_possible {
        session_auto_pool_capacity(backed, world_pages)
    } else {
        0
    };
    let auto_pool = auto_pool_possible && auto_pool_capacity > 0;
    let (pool_boot, auto_pool_fallback) = match kv_pool_boot(
        if auto_pool {
            auto_pool_capacity
        } else {
            kv_pool_pages
        },
        contract_mode,
        prefix_cache,
        contracts.model.cache.page_tokens,
        serving_page_tokens,
        declares_page_tables,
        page_table_reach,
        max_tokens,
        backed,
    ) {
        Ok(boot) => (boot, None),
        Err(error) if auto_pool_possible && kv_pool_pages == 0 => (None, Some(error)),
        Err(error) => return Err(crate::serve::config_refusal(error)),
    };
    if let Some(error) = auto_pool_fallback {
        serve_err!(
            "[  NOTE  ] KV pool. the session cache could not auto-page this package \
             ({error}); it stays on the legacy static slices and its hits will restore \
             but not grow"
        );
    } else if auto_pool_possible && auto_pool_capacity == 0 {
        serve_err!(
            "[  NOTE  ] KV pool. the session cache found no mapped KV pages to auto-page; \
             it stays on the legacy static slices and its hits will restore but not grow"
        );
    } else if let Some(missing) = auto_pool_blocker {
        serve_err!("{}", session_cache_auto_pool_note(missing));
    }
    let kv_pool = pool_boot.map(|boot| PagePool::with_hygiene(boot.capacity_pages, hygiene));
    if let Some(boot) = pool_boot {
        let backing = backed.map_or(0, |b| b.pages);
        let suffix = if backing > boot.capacity_pages as u64 {
            format!(" ({} of {backing} mapped pages)", boot.capacity_pages)
        } else {
            String::new()
        };
        serve_out!(
            "[    OK    ] KV pool. {} pages x {} tokens, fixed capacity, first-fit leases{suffix}",
            boot.capacity_pages,
            boot.page_tokens
        );
        if auto_pool {
            let mib = (boot.capacity_pages as u64)
                .saturating_mul(backed.map_or(0, |b| b.page_bytes))
                / (1024 * 1024);
            serve_out!(
                "[    OK    ] KV pool. session cache auto-paged {mib} MiB of the package's \
                 mapped KV ({} page(s) x {} tokens); no extra KV allocation, \
                 --kv-pool-pages overrides",
                boot.capacity_pages,
                boot.page_tokens
            );
        }
        if hygiene.reserves_page_zero() && boot.capacity_pages > 0 {
            serve_out!(
                "[    OK    ] KV pool. physical page 0 withheld under --kv-hygiene strict; \
                 {} usable page(s) (cost: one page per plane)",
                boot.capacity_pages - 1
            );
        }
    } else if !kv_planes.is_empty() && hygiene.reserves_page_zero() {
        serve_out!(
            "[    NOTE  ] Hygiene.  --kv-hygiene strict reserves page 0 only in the paged \
             --kv-pool-pages allocator; the legacy static windows start at page 0"
        );
    }

    // Enable the exact-end chain only where this boot can actually keep and
    // restore the checkpoint: the resident session cache, the paged pool, and
    // both signed graphs. `--prefix-cache` is the legacy single-entry control
    // and stays outside the chain; `--deterministic` is the uncached control.
    let restore_graph = contracts
        .model
        .graphs
        .iter()
        .any(|graph| graph.kind == crate::contract_stage::kind::RESTORE);
    let resume_graph = crate::contract_stage::resume_graph_name(&contracts.model).is_some();
    let exact_capable =
        prefix_cache && session_cache_enabled && kv_pool.is_some() && restore_graph && resume_graph;
    let exact_resume = !deterministic && exact_capable;
    let exact_continue = exact_resume;
    // The reply row needs an eligible speculative continuation and the one
    // transfer row a reply store writes before the tier copy.
    let reply_continue = exact_continue && mtp_serving && snapshot_rows > TRANSFER_ROWS;
    let reply_rows = ExactCacheFacts {
        exact_resume,
        exact_continue,
        prefix_cache,
        session_cache: session_cache_enabled,
        kv_pool: kv_pool.is_some(),
        restore_graph,
        resume_graph,
    }
    .reply_continue_allowed(reply_continue, mtp_serving);
    let snapshot_overflow = snapshot_overflow_rows(reply_rows, snapshot_rows);
    // Key the overflow tier's virtual ids above the pre-carve top, so no
    // virtual id ever names a package row. When reply rows are kept, carve
    // the transfer row a reply store's snapshot graph writes off the top of
    // the declared ring; it stays reserved for the boot's life. Exact
    // demotions and restores copy between settled rows and need no carve.
    let transfer_rows: Vec<i64> = if snapshot_overflow > 0 && reply_rows {
        anyhow::ensure!(
            snapshot_rows > TRANSFER_ROWS,
            "the declared {snapshot_rows}-row ring is too small to carve a transfer row \
             for the reply store"
        );
        ((slot_hi - TRANSFER_ROWS + 1)..=slot_hi).collect()
    } else {
        Vec::new()
    };
    let overflow_base = slot_hi;
    let slot_hi = slot_hi - transfer_rows.len() as i64;
    let snapshot_rows = snapshot_rows.saturating_sub(transfer_rows.len() as i64);
    // The state pool's row stride is one virtual row's bytes; a package
    // without the declared buffer cannot back the tier.
    let overflow_row_bytes = s
        .plan
        .buffers
        .iter()
        .find(|buffer| buffer.name == "state_pool")
        .and_then(|buffer| buffer.shape.get(1).copied())
        .filter(|stride| *stride > 0);
    // The overflow host rows a rank pins after the Engram warm instead of at
    // boot (`EMBER_ENGRAM_PLACEMENT=cards`); started once the `Serving` exists.
    let mut deferred_host_rows = None;
    let mut overflow_state = match (snapshot_overflow, overflow_row_bytes) {
        (0, _) => None,
        (_, Some(stride)) => {
            // Budget the tier out of the memory the plane margin leaves,
            // after the package mapping: a card short on free memory keeps a
            // smaller tier rather than refusing the boot. The clamp compares
            // the checked product, so a count whose bytes overflow `u64`
            // clamps instead of wrapping past the check; with no free-memory
            // reading, `SnapshotOverflow::new` refuses a count that overflows.
            let room = s
                .cuda
                .mem_info()
                .ok()
                .map(|(free, _)| free.saturating_sub(crate::session::PLANE_FREE_MARGIN));
            let rows = overflow_rows(snapshot_overflow, stride, room);
            if rows < snapshot_overflow {
                serve_err!(
                    "[  NOTE  ] Overflow. clamped to {rows} of the declared {snapshot_overflow} \
                     row(s): {:.1} GiB free after the plane margin",
                    room.unwrap_or(0) as f64 / (1024.0 * 1024.0 * 1024.0),
                );
            }
            let mut tier = SnapshotOverflow::new(
                i64::try_from(snapshot_overflow).unwrap_or(i64::MAX),
                i64::try_from(rows)
                    .with_context(|| format!("the overflow tier's {rows} rows overflow the ids"))?,
                overflow_base,
                &transfer_rows,
                stride,
            )?;
            // The device buffer allocates after every package mapping; an
            // allocation failure refuses the boot (fail closed, like the
            // other admission flags).
            let buf = ember_cuda::DeviceBuffer::new(tier.bytes() as usize)?;
            tier.attach(buf);
            let degree = crate::rank_group::installed().map_or(1, |world| world.degree());
            let host_rows = boot_host_overflow_rows(stride, degree);
            if host_rows > 0 && crate::engram_resident::placement_active() {
                // Pinned pages cannot move: pinned now, the rows would take
                // the cards' node's room the Engram warm re-homes the weight
                // planes into. Register them, so the host
                // session tier's budget already counts them, and pin them
                // after the warm; the rows only keep idle checkpoints, so
                // until then the tier serves on its device rows alone.
                deferred_host_rows = Some(super::snapshot_overflow::DeferredHostRows::register(
                    &tier,
                    i64::try_from(host_rows).with_context(|| {
                        format!("the overflow tier's {host_rows} host rows overflow the ids")
                    })?,
                )?);
            } else if host_rows > 0 {
                match ember_cuda::Pinned::new_mapped((host_rows * stride) as usize) {
                    Ok(pinned) => {
                        tier =
                            tier.with_host_rows(i64::try_from(host_rows).with_context(|| {
                                format!(
                                    "the overflow tier's {host_rows} host rows overflow the ids"
                                )
                            })?)?;
                        tier.attach_host(pinned)?;
                    }
                    Err(error) => serve_err!(
                        "[  warn  ] Overflow. could not pin {host_rows} host row(s): {error:#}; \
                         the tier keeps its device rows alone"
                    ),
                }
            } else if DEFAULT_HOST_OVERFLOW_ROWS > 0 {
                serve_err!(
                    "[  NOTE  ] Overflow. no pinned host rows: usable host memory is unknown \
                     or below one row per rank"
                );
            }
            Some(tier)
        }
        (_, None) => {
            anyhow::bail!(
                "the automatic overflow tier needs the package's declared state_pool row stride"
            )
        }
    };

    if let Some(resident) = engram_resident_pass.take() {
        crate::engram_resident::start(resident);
    }
    // Every rank passes here once, with a pass or without: a deferred
    // overflow pin trusts `wait_warm_end` only once the whole world has
    // installed its passes.
    super::snapshot_overflow::note_engram_started();

    let listener = bind_serving_listener(bind, port)?;
    // The driver dials the bound listener: port 0 (a test or an ephemeral
    // boot) needs the kernel's real port, and a bind to one interface accepts
    // only on that interface.
    let self_test_bound = listener
        .local_addr()
        .map_err(|error| anyhow::anyhow!("reading the serving listener's address: {error}"))?;
    serve_out!(
        "[    OK    ] Cache.  page_tokens {page_tokens}, {snapshot_rows} snapshot rows \
         ({slot_lo}..={slot_hi}), prefill chunk {prefill_chunk}, prefix cache {}",
        if shared && prefix_cache {
            "on"
        } else {
            "off (scratch recompute)"
        }
    );
    if let Some(tier) = overflow_state.as_ref() {
        let gib = |bytes: u64| bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        if let Some(deferred) = deferred_host_rows.as_ref() {
            serve_out!(
                "[    OK    ] Overflow. {} Ember rows ({:.2} GiB/rank) + {} host row(s) \
                 pending the Engram warm ({:.2} GiB/rank) + {} transfer row(s); \
                 hot tier {slot_lo}..={slot_hi}",
                tier.rows() - tier.host_rows(),
                gib(tier.bytes()),
                deferred.rows(),
                gib(deferred.bytes()),
                transfer_rows.len()
            );
        } else {
            serve_out!(
                "[    OK    ] Overflow. {} Ember rows ({:.2} GiB/rank) + {} host row(s) \
                 ({:.2} GiB/rank pinned) + {} transfer row(s); hot tier {slot_lo}..={slot_hi}",
                tier.rows() - tier.host_rows(),
                gib(tier.bytes()),
                tier.host_rows(),
                gib(tier.host_bytes()),
                transfer_rows.len()
            );
        }
    }
    // A ring smaller than the widest wave can legitimately refuse a fresh
    // admission once every row is reserved: make that mode visible at boot
    // instead of surfacing only as a 503 under load. The condition is the ring
    // this boot actually mapped, not `prefix_cache`: the no-reuse branch also
    // allocates a snapshot destination, and a ring clipped to zero rows cannot
    // reach the refusal at all.
    if snapshot_rows > 0 && snapshot_rows < batch_cap as i64 {
        serve_out!(
            "[  NOTE  ] Cache.  the {snapshot_rows}-row ring is smaller than --max-batch \
             {batch_cap}: a full ring answers 503 snapshot_capacity"
        );
    }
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
    // Every package exporter cubin carries the whole kernel module; a package built
    // from a different packaging line may not. Decide once, not per build.
    let lane_attn_available = {
        let modules: Vec<ember_cuda::Module> = s.modules.values().copied().collect();
        modules
            .iter()
            .any(|module| s.cuda.function(module, "attn_prefill_kernel").is_ok())
    };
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
    if !decode_exclude.is_empty() {
        let declared = decode_widths(&contracts.model);
        for line in decode_exclusion_boot(&decode_exclude, &declared, decode_wave)? {
            match line {
                DecodeExclusionBoot::Applied(message) => serve_out!("[    OK    ] {message}"),
                DecodeExclusionBoot::Warn(message) => serve_err!("[  warn  ] {message}"),
            }
        }
    }
    if decode_step.ember() {
        serve_out!(
            "[    OK    ] Decode step.  policy {}: a decodeN graph whose width, \
             split/fold ABI and FP8 nodes all validate runs the Ember kernels; every \
             other graph keeps the signed ones",
            decode_step.as_str()
        );
        if !matches!(
            decode_wave,
            DecodeWave::Cover | DecodeWave::Batched | DecodeWave::Padded
        ) {
            serve_err!(
                "[  warn  ] Decode step.  decode wave is {}: the world front does not run \
                 a multi-row launch, so the owned step has no multi-row work",
                decode_wave.as_str()
            );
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
    if prefill_batch != PrefillBatch::Off {
        if let Some(graph) = prefill_batches.first() {
            serve_out!(
                "[    OK    ] Prefill batch.  {} wide prefill graph(s); smallest {} \
                 (batch {}, {})",
                prefill_batches.len(),
                graph.name,
                graph.batch,
                graph.tokens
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
            if !mtp_confidence {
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
            } else if crate::mtp_serve::split_depth::split_disabled_by_env() {
                if !catalog.has_fused_draft() {
                    config_bail!(
                        "refusing EMBER_MTP_SPLIT=0: this package declares only split speculative \
                     graphs and has no fused draft-bearing graphs to fall back to"
                    );
                }
                serve_out!(
                    "[  NOTE  ] MTP.     split depth-by-confidence disabled by EMBER_MTP_SPLIT=0; \
                 using fused packed graphs"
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
    let crowded_pricing = crate::mtp_serve::crowded::Pricing::for_boot(
        rank.unwrap_or(0) == 0,
        mtp_confidence,
        mtp_catalog.as_ref(),
    );
    // Build the store identity once. A package or layout this boot cannot
    // prove disables the store rather than writing a record a later boot would
    // accept on a name match alone.
    let warm_restart_state = match warm_restart {
        Some(config) => {
            let identity = (|| -> Result<WarmRestartState> {
                let boot = prefix_boot
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("the prefix identity is incomplete"))?;
                if !boot.complete() {
                    anyhow::bail!(
                        "the prefix identity is incomplete ({})",
                        boot.unknown_reason().unwrap_or("unknown")
                    );
                }
                let content_id = boot
                    .content_id
                    .ok_or_else(|| anyhow::anyhow!("the package content id is absent"))?;
                let content_kind = match boot.content_origin {
                    Some(ContentOrigin::Declared) => 1,
                    Some(ContentOrigin::DerivedV2 { .. }) => 2,
                    None => anyhow::bail!("the content-id origin is absent"),
                };
                let package_domain = boot
                    .key(
                        Vec::new(),
                        RenderIdentity {
                            style: 0,
                            thinking: false,
                        },
                    )
                    .domain_digest();
                let widths: Vec<u64> = kv_planes.iter().map(|plane| plane.page_bytes).collect();
                if widths.is_empty() {
                    anyhow::bail!("no KV plane is mapped");
                }
                // The record and `CudaParkIo` address a row at the constant
                // stride, while the snapshot ring uses the mapped
                // `state_pool.shape[1]`. Disable the store when the mapping is
                // a different geometry; the header would otherwise hash the
                // constant and accept a store that reads the wrong window.
                let state_row_bytes = crate::warm_restart::store_row_bytes(
                    s.plan
                        .buffers
                        .iter()
                        .find(|buffer| buffer.name == "state_pool")
                        .and_then(|buffer| buffer.shape.get(1).copied()),
                )?;
                let world = crate::rank_group::installed().map_or(1, |world| world.degree());
                let layout = crate::warm_restart::layout_digest(
                    page_tokens as u32,
                    state_row_bytes,
                    rank.unwrap_or(0) as u16,
                    world as u16,
                    &widths,
                );
                Ok(WarmRestartState {
                    config,
                    identity: crate::warm_restart::StoreIdentity {
                        content_id: *content_id.as_bytes(),
                        content_kind,
                        package_domain,
                        binary_digest: crate::warm_restart::binary_digest()?,
                        layout_digest: layout,
                        page_tokens: page_tokens as u32,
                        state_row_bytes: u32::try_from(state_row_bytes)
                            .context("the state row does not fit u32")?,
                        rank: rank.unwrap_or(0) as u16,
                        world: world as u16,
                    },
                })
            })();
            match identity {
                Ok(state) => Some(state),
                Err(error) => {
                    serve_err!("[  NOTE  ] Warm restart. disabled: {error:#}; booting cold");
                    None
                }
            }
        }
        None => None,
    };
    // The boot's accepted tokens, shared by every rank of this process through
    // one `Arc`: `Serving` owns its clone, and later seams (the HTTP fronts)
    // can take this same local without rebuilding from the files.
    let api_keys = api_keys.cloned();
    // One archive per served world; follower loopback copies are not clients.
    let journal = if rank.unwrap_or(0) == 0 {
        let journal = std::sync::Arc::new(journal::Journal::open()?);
        journal.submit("boot", serde_json::json!({
            "host": crate::request_capture::hostname(), "model": model_id,
            "package_content_id": prefix_boot.as_ref().and_then(|b| b.content_id).map(|d| hex::encode(d.as_bytes())),
            "world_size": crate::rank_group::installed().map_or(1, |w| w.degree()),
            "continuous": admission_mode.is_continuous(), "max_batch": batch_cap,
            "mtp": mtp_serving, "greedy": greedy, "max_tokens": max_new_tokens,
            "temperature": temperature, "top_p": top_p, "top_k": top_k,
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
    // The request collectors are opened before the serving state so a bad
    // path refuses boot rather than silently dropping every record. Both are
    // `None` on the default boot: no file, no directory, no reader.
    let request_log_path = request_log;
    let request_log = request_log_path
        .map(|path| {
            crate::request_capture::RequestLog::open(path, crate::request_capture::REQUEST_LOG_ROTATE_BYTES)
        })
        .transpose()?
        .map(std::sync::Arc::new);
    // With no general capture directory, `--request-log` still creates the
    // failure-only collector beside the log: a native tool parse failure must
    // leave a replayable body and completion (bounded by its own budget).
    let capture = match capture_dir {
        Some(dir) => Some(crate::request_capture::RequestCapture::open(
            dir,
            crate::request_capture::CAPTURE_DEFAULT_BYTES,
        )?),
        None => request_log_path
            .and_then(Path::parent)
            .map(|parent| {
                crate::request_capture::RequestCapture::failures_only(&parent.join("request-failures"))
            })
            .transpose()?,
    };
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
        let content = match prefix_boot.as_ref().and_then(|boot| boot.content_id) {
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
    let vmm_aliased_staging = vmm
        .as_ref()
        .is_some_and(|v| dense::vmm_has_aliased_staging(v, &s.plan, &s.dir));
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
        discovery_created: *DISCOVERY_CREATED,
        max_tokens,
        page_table_reach: page_table_row_bound,
        sse_keepalive: stream_keepalive_for_rank(
            rank,
            crate::rank_group::installed().is_some(),
            sse_keepalive,
        ),
        prefill_chunk: prefill_chunk as u64,
        prefill_batch,
        prefill_batches,
        cohort_logged: false,
        decode_attn,
        decode_step,
        decode_wave,
        decode_exclude,
        decode_step_refusals: std::collections::BTreeSet::new(),
        image_bounds,
        image_geometry,
        audio_silence_rms,
        feature_slots: FeatureSlotPool::new(1),
        tokenizer,
        prompt_tokens: crate::rank_group::installed()
            .map(|w| w.prompt_tokens())
            .unwrap_or_else(|| std::sync::Arc::new(std::sync::Mutex::new(Default::default()))),
        lane_witness: LaneWitnessTable::default(),
        model_defaults: read_model_defaults(package)?,
        cached: std::collections::VecDeque::new(),
        slot_lo,
        slot_hi,
        next_slot: slot_lo,
        snapshot_row_lo: declared.as_ref().map_or(0, |d| d.snapshot_row_lo),
        snapshot_pages: declared
            .as_ref()
            .map(|d| d.snapshot_pages.clone())
            .unwrap_or_default(),
        reserved_snapshots: transfer_rows.iter().copied().collect(),
        generations: std::collections::HashMap::new(),
        last_admitted_epoch: std::collections::HashMap::new(),
        prefix_boot,
        prefix_hook: ServingPrefixHook::new(),
        cache_events: cache_events::CacheEvents::new(journal_enabled, journal.clone()),
        prefix_seq: 0,
        cache_epoch: std::time::Instant::now(),
        #[cfg(test)]
        cache_now_override: None,
        ring_alloc_clock: 0,
        turn_clock: 0,
        reply_row_displacements: 0,
        page_tokens,
        eos,
        allow_ignore_eos,
        exact_resume,
        exact_continue,
        reply_continue,
        overflow: overflow_state.take(),
        host_tier: host_tier::HostTier::new(!external_rank && peer.is_empty()),
        allow_test_requests,
        greedy,
        api_keys,
        cors_origins: cors_origins.to_vec(),
        files: files::FileStore::default(),
        prefix_cache,
        session_cache: session_cache_enabled,
        mtp: mtp_serving,
        mtp_catalog,
        mtp_policy,
        // The boot's calibration seed; built before `mtp_policy` was moved and
        // carried here instead of re-derived, so the loaded prior is kept.
        mtp_costs,
        // The official scheduler's cold-start acceptance profile
        // (`speculation.rs:102-106`): without it the one-lane arm abstains
        // until a speculative round has already committed, which is the
        // circularity that kept a lone request dense.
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
        mtp_split_depth: crate::mtp_serve::split_depth::SplitDepthController::new(),
        last_split_round: None,
        crowded_pricing,
        spec_stage_us: 0,
        wave_upload: Default::default(),
        prefill_upload: Default::default(),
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
        census: RoundCensus::from_env(rank.unwrap_or(0)),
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
        spec_upload_stream: None,
        spec_consumer_event: None,
        spec_upload_event: None,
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
        dense_inflight: None,
        pending_page_scratch: None,
        retired_launches: Vec::new(),
        abandoned_launch: false,
        stop_disposition: false,
        launch_fingerprint: None,
        world_pages,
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
        backed,
        kv_pool,
        hygiene,
        kv_planes,
        warm_restart: warm_restart_state,
        pages_cleared_on_reuse: 0,
        alias_pages_cleared: 0,
        context_dead: false,
        ple: None,
        metrics: Metrics {
            request_log,
            journal,
            engram_gather: engram_delivery
                .as_ref()
                .map(crate::engram_delivery::MailboxDelivery::gather_counters),
            ..Metrics::default()
        },
        self_test: self_test.clone(),
        self_test_window: crate::serve::self_test::Window::default(),
        metrics_snapshot: None,
        prefill_launches: 0,
        graph_uploads: 0,
        defaults: Defaults {
            max_new_tokens,
            temperature,
            top_p,
            top_k,
            prefix_tokens,
        },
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
            "exact_resume": exact_resume,
            "exact_continue": exact_continue,
            "deterministic": deterministic_flag,
            "decode_wave": decode_wave.as_str(),
            "greedy": greedy,
            "no_thinking": no_thinking,
            "prefill_chunk": serving.prefill_chunk,
            "kv_pool_pages": kv_pool_pages,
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
    // Pre-instantiate the captured decode widths before the listener accepts a
    // request. The gate keeps the existing allocator margin; a refusal rolls
    // the ladder back and leaves the lazy path in place.
    serving.preinstantiate_decode_ladder();
    // The host-boundary probe runs once, before the listener: a captured graph
    // whose next frame reads the accepted count or the pending token keeps the
    // post-sync order for the whole boot, and the boot line names it.
    serving.probe_spec_frames();
    // The restore graph is the one executable a cached turn reaches that no
    // cold turn ever builds: seed it here too, or the boot's first resume pays
    // its build inside the request path (see the method's comment for the
    // measured cost). Same gates and same rollback-to-lazy rule as the ladder.
    serving.preinstantiate_restore_graph();
    // The exact-end chain is enabled only where its prerequisites held, so
    // each line reports the automatic path rather than a missing flag.
    if exact_resume {
        serve_out!(
            "[    OK    ] Exact resume.  on: aligned prompt ends are checkpointed and a \
             whole-prompt hit samples with restore + resume"
        );
    }
    if exact_continue {
        serve_out!(
            "[    OK    ] Exact continue.  on: a turn whose reply re-renders with its \
             prompt's last marker checkpoints its exact prompt end, inside a page too"
        );
    }
    if reply_continue {
        serve_out!(
            "[    OK    ] Reply continue.  on: a speculative turn keeps its decode end \
             under its exact prompt end, and replayed tool-call replies render as \
             generated"
        );
    }
    // The joiner-capped prefill rungs are the other executable family a cached
    // turn reaches that the boot's own cold ladder never names: seed them here
    // too, or the boot's first join pays each rung's build inside the restore
    // launch's tail (see the method's comment for the measured cost). Same
    // gates and same rollback-to-lazy rule as the ladders above.
    serving.preinstantiate_joiner_prefill_ladder();
    // The packed-speculative graphs are the executable family only a
    // speculative round reaches: no cold turn names one, so the first
    // speculative request after boot paid each captured width's one-time build
    // inside the round
    // (see the method's comment for the measured cost). Same gates and same
    // rollback-to-lazy rule as the ladders above.
    serving.preinstantiate_speculative_ladder();
    serving.preinstantiate_speculative_twins();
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
    // The four ladders above seed the families a first turn reaches on this
    // boot; this pass adds the state family and the 4k rung a first request
    // names, under the exact keys its launches read. It runs before the
    // listener accepts, so `/health` 200 means those are resident. Every other
    // request-nameable graph is tier two and seeds after the front is up.
    serving.preinstantiate_catalogue();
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
    // The front answers `GET /health` on its own thread; mirror the dispatch
    // thread's context state so that answer stays truthful while a wave holds
    // the dispatch loop.
    let front_context_dead =
        std::sync::Arc::new(std::sync::atomic::AtomicBool::new(serving.context_dead));
    // The front answers a `/metrics` scrape from this snapshot, beside
    // `/health`, so a scrape takes no admission slot and cannot queue behind
    // the wave. Publish the boot state before the listener serves
    // its first connection; every later wave republishes.
    let metrics_snapshot = std::sync::Arc::new(front::MetricsSnapshot::default());
    serving.metrics_snapshot = Some(std::sync::Arc::clone(&metrics_snapshot));
    serving.publish_metrics_snapshot();
    // The drain waits for this loop's requests to finish (`serve/drain.rs`).
    super::drain::GLOBAL.register_gauge(std::sync::Arc::clone(&serving.metrics.active_requests));
    let front_config = front::FrontConfig {
        lane_witness: serving.lane_witness.clone(),
        drain: &super::drain::GLOBAL,
        limit: std::sync::Arc::new(limit),
        read_timeout: std::time::Duration::from_secs(http_read_timeout),
        // One process may own the whole rank world; the pending counter is
        // process-wide, so its bound is the per-rank queue times the degree.
        pending_limit: max_queue
            .saturating_mul(crate::rank_group::installed().map_or(1, |world| world.degree())),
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
    };
    let epoch = std::time::Instant::now();
    start_front(listener, jobs, front_config, epoch);
    // One driver per process. A rank of a same-process world has the world
    // front's driver; a direct boot drives its own public front.
    if crate::rank_group::installed().is_none() {
        if let Some(state) = self_test.as_ref() {
            crate::serve::self_test::start_driver(state, self_test_bound, 1);
        }
    }
    // The front answers `/health` from here on; the tier-two seed is the one
    // boot cost large enough to matter to that 200 (the other prefill rungs,
    // vision/audio and the reference catalogue's 70 speculative shapes). Seed
    // it on this thread, before the first job is pulled, so an early request
    // queues rather than instantiating its graph; `/health` reports
    // `graphs_ready:false` with the seeded/lazy counts until the pass ends,
    // and keeps reporting them if the memory margin left a graph lazy.
    serving.preinstantiate_catalogue_deferred();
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
            .map(|world| world.admission())
            .filter(|_| serving.admission_mode.is_continuous());
        let preferred_initial = installed_admission
            .as_ref()
            .and_then(|admission| admission.next_initial());
        if let Some(wave) = take_queued_wave_preferred(&mut queue, preferred_initial) {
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
        for job in work.try_iter() {
            ingest_job(&mut queue, &mut serving.metrics, job);
        }
        let queued_at_wave_start = jobs.len() + queue.len();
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
        serving.flush_round_journal();
        serving.flush_census();
        serve_err!(
            "[  STOP  ] Rank.  rank {} stopped on SIGINT; drained {answered} queued lane(s)",
            rank.unwrap_or(0)
        );
        serving.stop_disposition = true;
        // The drain has stopped admission and the wave is aborted; the model
        // stream is fenced inside the park. This is the only trigger in this
        // slice: SIGTERM stays the immediate hard path. A stop that abandoned
        // an unproven launch makes the park keep the previous store instead:
        // that launch may still own the stream, so fencing it would be the
        // unbounded wait this drain exists to avoid.
        serving.park_warm_restart();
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
            serve_err!("[  FAIL  ] Rank.  rank {rank} stopped: {reason}");
            serving.flush_round_journal();
            serving.flush_census();
            anyhow::bail!("rank {rank} stopped: {reason}");
        }
    }
    serving.flush_round_journal();
    serving.retire_queued_for_ledger("end");
    if let Some(recorder) = ledger {
        if let Some(stats) = recorder.finish()? {
            crate::serve::log_planner_fleet_stats(rank.unwrap_or(0), stats);
        }
    }
    Ok(())
}
