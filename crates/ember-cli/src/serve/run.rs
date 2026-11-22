//! The boot/dispatch loop, its process-state types and the prefill-free helpers; moved out of `serve.rs` unchanged (wave 2).
use super::*;

/// A generation request's presence in `ember_active_requests`. Held for the
/// whole request (or batch lane) and dropped on every path, including a client
/// disconnect, so the gauge is the leak witness.
pub(crate) struct ActiveRequests(pub(crate) std::sync::Arc<std::sync::atomic::AtomicU64>);

impl ActiveRequests {
    pub(crate) fn enter(metrics: &Metrics) -> Self {
        metrics
            .active_requests
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Self(std::sync::Arc::clone(&metrics.active_requests))
    }
}

impl Drop for ActiveRequests {
    fn drop(&mut self) {
        self.0.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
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

pub(crate) fn client_gone() -> anyhow::Error {
    anyhow::Error::new(ClientGone)
}

/// Only an explicit online-wide boot may extend sidecar admission beyond
/// the stock cap. A measured profile keeps its own sparse width set.
pub(crate) fn online_wide_for_boot(
    costs: &mut crate::mtp_serve::DenseFallbackPolicy,
    policy: &crate::mtp_serve::VerificationPolicy,
    catalog: Option<&crate::mtp_serve::SpeculativeCatalog>,
    profile_active: bool,
    online_switch: Option<&str>,
) -> Option<crate::mtp_cohort::round::online::OnlineWide> {
    if online_switch != Some("1")
        || profile_active
        || costs.cohort_mask_limit == 0
        || costs.force_dense
    {
        return None;
    }
    let online = crate::mtp_cohort::round::online::OnlineWide::new(catalog?, policy)?;
    costs.cohort_mask_limit = online.max_lanes();
    Some(online)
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
///   .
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
    // offset 0, and a later launch replacing it is the abort regardless of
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

/// A client that has already closed its write side (FIN) cannot receive a
/// status line or an event. `peek` does not consume a request's unread bytes;
/// a non-blocking probe is restored immediately. An unreadable probe is not
/// evidence of a close, so only `Ok(0)` counts.
pub(crate) fn peer_closed(stream: &std::net::TcpStream) -> bool {
    if stream.set_nonblocking(true).is_err() {
        return false;
    }
    let mut byte = [0u8; 1];
    let closed = matches!(stream.peek(&mut byte), Ok(0));
    let _ = stream.set_nonblocking(false);
    closed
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
    pub(crate) planes: &'a [crate::session::KvPlane],
    pub(crate) state_base: u64,
    pub(crate) state_bytes: u64,
}

impl CudaParkIo<'_> {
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
        self.cuda.copy_dtoh(out, self.page_va(plane, page)?)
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
        self.cuda.copy_dtoh(out, self.page_va(plane, first_page)?)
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
        self.cuda.copy_dtoh(out, self.row_va(slot)?)
    }

    fn write_state_row(&self, slot: i64, src: &[u8]) -> Result<()> {
        self.cuda.copy_htod(self.row_va(slot)?, src)
    }
}

/// `ember serve`: load once, then answer requests over HTTP.
#[allow(clippy::too_many_arguments)]
pub(crate) fn serve(
    package: &Path,
    publisher: &Path,
    gpu: i32,
    rank: Option<usize>,
    skip_upload: bool,
    vmm: Option<&Path>,
    graphs: &str,
    patches: Option<&std::path::PathBuf>,
    no_cache: bool,
    hygiene: KvHygiene,
    template_path: Option<&Path>,
    contract_mode: bool,
    engram_choice: crate::engram_delivery::EngramMode,
    no_thinking: bool,
    api_key: Option<&str>,
    cors_origins: &[String],
    prefix_cache: bool,
    allow_ignore_eos: bool,
    allow_test_requests: bool,
    greedy: bool,
    session_cache: bool,
    mtp: bool,
    prefill_split: usize,
    mtp_draft_tokens: Option<usize>,
    mtp_adaptive_verification: bool,
    no_mtp_adaptive_verification: bool,
    mtp_max_verification_token_budget: Option<usize>,
    mtp_adaptive_verification_alpha: Option<f32>,
    prefill_chunk: Option<usize>,
    prefill_policy: PrefillPolicy,
    prefill_avoid_prefill256: bool,
    prefill_attn: PrefillAttn,
    prefill_batch: PrefillBatch,
    decode_attn: DecodeAttn,
    decode_step: DecodeStep,
    decode_state_base: DecodeStateBase,
    max_batch: usize,
    // Dense wave scheduler. `serial` is the one-request-per-wave path;
    // `batched` is the failing multi-row arm; `per-lane` keeps the
    // wide wave and launches one `decode1` per lane. The staged-input probe's
    // EMBER_WAVE_MAX can widen the wave independently.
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
    checkpoint_dir: Option<std::path::PathBuf>,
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
    // Install the SIGINT disposition before any listener or rank thread starts.
    // A server launched as a background job inherits SIGINT ignored; without
    // this call `kill -INT` never reached Ember.
    shutdown::install()?;
    if let Some(cap) = max_new_tokens {
        anyhow::ensure!(
            cap > 0,
            "--max-new-tokens must be a positive integer (got {cap}); omit it to serve \
             the remaining window this boot backs"
        );
    }
    // Deterministic diagnostic mode: every scheduling input below is forced to
    // the value that makes the boot a function of the request sequence. The
    // default path shadows nothing and stays byte-identical.
    let deterministic_level = deterministic;
    let deterministic = deterministic.is_some();
    let deterministic_full = deterministic_level.is_some_and(crate::deterministic::Level::is_full);
    if deterministic {
        if vmm.is_some() {
            anyhow::bail!(
                "--deterministic cannot combine with --vmm: the trace maps weights and cache \
                 as one allocation set, so the boot pass cannot zero it"
            );
        }
        if prefill_batch == PrefillBatch::Require {
            anyhow::bail!(
                "--deterministic cannot combine with --prefill-batch require: one prefill at \
                 a time is the point of the deterministic run"
            );
        }
        if deterministic_full && crate::logits_gather::verify_enabled() {
            anyhow::bail!(
                "Determinism. full cannot combine with EMBER_LOGITS_VERIFY=1: the verify arm \
                 inserts a second package AllGatherHeadsLaunch after the departure-fence plan \
                 is built, so that collective would run outside the plan; unset it or use \
                 --deterministic host"
            );
        }
        if mtp {
            serve_err!(
                "[  warn  ] Determinism. speculation -> off (speculative drafts are not a \
                 deterministic control)"
            );
        }
        if prefix_cache || session_cache {
            serve_err!(
                "[  warn  ] Determinism. prefix/session cache -> off (a restore changes the \
                 prefill boundary)"
            );
        }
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
    let mtp = mtp && !deterministic;
    let prefix_cache = prefix_cache && !deterministic;
    let session_cache = session_cache && !deterministic;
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
    // `--session-cache on` is the block-chain front for the same resident
    // cache: it must turn the existing prefix page/state machinery on, while
    // the legacy `--prefix-cache` spelling keeps working unchanged.
    let session_cache_enabled = session_cache;
    let prefix_cache = prefix_cache || session_cache;
    // The warm restart is a store over the resident session cache. It is
    // deliberately single-rank in this slice: the record layout names a rank,
    // and the SIGINT park has no step-0 admission plan to agree its shards
    // (the checkpoint tier below does).
    let warm_restart = if deterministic {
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
        anyhow::bail!(
            "--warm-restart-dir requires --session-cache on: there is no resident \
             session-cache record to park"
        );
    }
    let warm_restart = if warm_restart.is_some()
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
    // The persistent checkpoint tier is the resident session cache's disk
    // sibling, so it takes the same product gates: off with `--deterministic`
    // (which already forces the cache off) and a typed refusal without
    // `--session-cache on`. Every rank of a same-process `--gpus` world owns
    // its own shard directory (the layout digest names the rank and the world),
    // and the step-0 admission plan applies a restore only when every rank
    // reserved the same span. An external `--rank`/`--peer` world has no such
    // in-process plan, so it stays refused.
    let checkpoint_dir = if deterministic {
        if checkpoint_dir.is_some() {
            serve_err!(
                "[  NOTE  ] Checkpoint. disabled: --deterministic forces the cache and pool off"
            );
        }
        None
    } else {
        checkpoint_dir
    };
    if checkpoint_dir.is_some() && !session_cache_enabled {
        anyhow::bail!(
            "--checkpoint-dir requires --session-cache on: there is no resident \
             checkpoint to persist or restore"
        );
    }
    // An external rank child or peer world runs one process per rank, where
    // this process cannot see the peers' reservations. Keep the tier off there;
    // a same-process `--gpus` world is the shape the step-0 admission plan
    // covers.
    let external_rank = rank.is_some() && crate::rank_group::installed().is_none();
    let checkpoint_dir = if checkpoint_dir.is_some() && (external_rank || !peer.is_empty()) {
        serve_err!("[  NOTE  ] Checkpoint. no same-process rank world on this boot; disabled");
        None
    } else {
        checkpoint_dir
    };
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
            anyhow::bail!("--gpus runs every rank in this process; do not also pass --rank");
        }
        if !peer.is_empty() {
            anyhow::bail!(
                "--gpus is a same-process world and uses its own lockstep gate; --peer is the                  separate-process rendezvous and cannot be combined with it"
            );
        }
        let devices = parse_gpu_list(list)?;
        // A one-device world is a valid front: it is how the seconds-scale
        // single-5090 continuous A/B reaches the same `world_proxy` admission
        // path as a four-rank boot. It adds one loopback hop, not a second
        // rank.
        let world = crate::rank_group::install(
            devices.clone(),
            std::time::Duration::from_millis(launch_gate_timeout_ms),
        )?;
        let internal: Vec<u16> = (0..devices.len())
            .map(|rank| {
                port.checked_add(1 + rank as u16).ok_or_else(|| {
                    anyhow::anyhow!(
                        "--port {port} leaves no room for {} internal ranks",
                        devices.len()
                    )
                })
            })
            .collect::<Result<Vec<_>>>()?;
        serve_out!(
            "[    OK    ] World.  {} ranks on devices {:?}; internal ports {:?}; launch gate {} ms",
            devices.len(),
            devices,
            internal,
            launch_gate_timeout_ms
        );
        return std::thread::scope(|scope| -> Result<()> {
            for (rank, gpu) in devices.iter().enumerate() {
                let internal_port = internal[rank];
                let world = std::sync::Arc::clone(&world);
                let admission = admission.clone();
                let decode_exclude = decode_exclude.clone();
                let warm_restart = warm_restart.clone();
                let checkpoint_dir = checkpoint_dir.clone();
                crate::serve::spawn_rank(scope, rank, move || {
                    run_rank_body(rank, &world, || {
                        serve(
                            package,
                            publisher,
                            *gpu,
                            Some(rank),
                            skip_upload,
                            vmm,
                            graphs,
                            patches,
                            no_cache,
                            hygiene,
                            template_path,
                            contract_mode,
                            engram_choice,
                            no_thinking,
                            api_key,
                            cors_origins,
                            prefix_cache,
                            allow_ignore_eos,
                            allow_test_requests,
                            greedy,
                            session_cache,
                            mtp,
                            prefill_split,
                            mtp_draft_tokens,
                            mtp_adaptive_verification,
                            no_mtp_adaptive_verification,
                            mtp_max_verification_token_budget,
                            mtp_adaptive_verification_alpha,
                            prefill_chunk,
                            prefill_policy,
                            prefill_avoid_prefill256,
                            prefill_attn,
                            prefill_batch,
                            decode_attn,
                            decode_step,
                            decode_state_base,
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
                            // so the receipt keeps its `(derived:...)` marker
                            // and every rank computes the same value.
                            connections_requested,
                            http_read_timeout,
                            sse_keepalive,
                            launch_gate_timeout_ms,
                            cache_gib,
                            kv_pool_pages,
                            warm_restart.clone(),
                            checkpoint_dir.clone(),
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
            if shutdown::requested() {
                Ok(())
            } else {
                outcome
            }
        });
    }
    if let Some(reason) =
        continuous_world_refusal(admission_mode, crate::rank_group::installed().is_some())
    {
        anyhow::bail!(reason);
    }
    if !audio_silence_rms.is_finite() || audio_silence_rms < 0.0 {
        anyhow::bail!("--audio-silence-rms must be finite and nonnegative (0 disables the gate)");
    }
    // Parse the peer table before any package read or listener bind. An empty
    // list is the typed "no peer was named" refusal; malformed entries stop
    // here instead of reaching `boot_rank`.
    let boot = if peer.is_empty() {
        crate::session::RankBootMode::Required(None)
    } else {
        crate::session::RankBootMode::Required(Some(parse_peer_options(
            peer,
            rendezvous_bind,
            rendezvous_timeout_ms,
        )?))
    };
    let vmm = match vmm {
        Some(path) => {
            let text = std::fs::read_to_string(path)?;
            Some(ember_core::vmm::parse_vmm(&text)?)
        }
        None => None,
    };
    // The policy flags are validated before the package is read. A flag that
    // could never apply (a --no-mtp boot), a zero-draft conflict, or a budget on the
    // fixed-width arm is a typed refusal, not a silently ignored setting.
    let verification_request = crate::mtp_serve::VerificationRequest {
        draft_tokens: mtp_draft_tokens,
        adaptive: if no_mtp_adaptive_verification {
            Some(false)
        } else if mtp_adaptive_verification {
            Some(true)
        } else {
            None
        },
        max_verification_tokens: mtp_max_verification_token_budget,
        alpha: mtp_adaptive_verification_alpha,
    };
    verification_request
        .validate(mtp)
        .context("refusing the MTP verification policy")?;
    // Package validation, not device work. An incompatible --mtp package is
    // refused before the CUDA context exists or a cache page is mapped.
    // `--mtp-draft-tokens 0` is the ordinary graph path: the package is not
    // preflighted as a speculative package and no speculative graph is used.
    let mtp_preflight = if mtp && !verification_request.is_dense() {
        Some(preflight_mtp(package, publisher, &admission)?)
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
        skip_upload,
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
    let meta = s.pkg.metadata_of(&man_raw)?;
    let contracts = crate::contract_stage::PackageContracts::load_signed(package, &meta)?;
    let model_id = contracts.serving_model_id.clone();
    let max_tokens = contracts.max_sequence_tokens;
    let snapshots = contracts.serving_snapshots;
    let serving_page_tokens = contracts.serving_page_tokens;
    require_declared_window(contract_mode, max_tokens)?;
    let serving_concurrency = s.plan.concurrency.max(1);
    if contracts.serving_concurrency != 0 && contracts.serving_concurrency != s.plan.concurrency {
        anyhow::bail!(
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
    // `EMBER_STATE_BLOCK_ROWS=1` is the same numbering and boot geometry without
    // `--mtp`, for the investigation: the official runtime spaces every
    // dense launch by `execution_rows` too (`ignition/direct/packing.py`,
    // `helios/src/scheduler.rs`). Only an ABI-6 catalogue has an execution block,
    // so the switch is a disclosed no-op on ABI-4 and on a package with no
    // usable speculative catalogue.
    let block_rows_request = std::env::var("EMBER_STATE_BLOCK_ROWS").ok();
    let env_execution_block = if mtp_execution_block.is_none() {
        let rows = state_block_rows_opt_in(block_rows_request.as_deref(), &contracts.model);
        if rows.is_none() && block_rows_request.as_deref() == Some("1") {
            serve_out!(
                "[    NOTE  ] State.  EMBER_STATE_BLOCK_ROWS=1 needs an eligible ABI-6 package; \
                 this boot keeps the one-row number"
            );
        }
        rows
    } else {
        None
    };
    let execution_block = mtp_execution_block.or(env_execution_block);
    // A small ring is allowed for testing the wrap, but it selects the
    // dedicated state-pool geometry instead of a smaller shared ring: a
    // shrunken ring invalidates the full-ring static-window certificate, so
    // this diagnostic configuration keeps the original dedicated geometry (see
    // `cache_state_rows` below and `snapshot_ring_for_boot`, which still never
    // widens a declaration).
    let slots_override = if deterministic {
        None
    } else {
        std::env::var("EMBER_CACHE_SLOTS")
            .ok()
            .and_then(|v| v.parse::<i64>().ok())
    };
    // `--session-cache on` leases through the fixed KV pool by default. The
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
    // `--session-cache on` with no explicit capacity must never keep the static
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
    // A shrunken ring invalidates the full-ring static-window certificate.
    // Keep this diagnostic configuration on the original dedicated geometry.
    let cache_state_rows = if slots_override.is_some() {
        None
    } else {
        cache_state_rows_for(
            contract_mode,
            batch_cap,
            snapshots,
            if kv_pool_pages != 0 || auto_pool_possible {
                1
            } else {
                0
            },
            prefix_cache,
            execution_block,
        )
        .map_err(|e| anyhow::anyhow!(e))?
    };

    let (declared, mut hygiene_boot) = map_cache_and_patch(
        &mut s,
        vmm.as_ref(),
        patches.map(|p| p.as_path()),
        no_cache,
        cache_gib << 30,
        cache_state_rows,
        hygiene,
    )?;
    // Diagnostic parity with the replay path: a raw mask row (or another
    // device-produced buffer) can be supplied before the listener exists. Unset
    // by default.
    crate::apply_poke_file(&s)?;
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
        // a package that declares its planes has already had this budget split
        // across them by `map_declared_planes`, which also wrote `memory_capacity` for
        // the pages it mapped. Mapping a region at the same VAs afterwards maps them a
        // second time - `cuMemMap` refuses it with `CUDA_ERROR_INVALID_VALUE` - and the
        // region's page arithmetic is not the declared planes' arithmetic, so its
        // `memory_capacity` would not describe the mapping either. The region mapper
        // therefore runs only where the declared-plane mapper did not.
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
                // `EMBER_NO_EXTRA_STATE=1` leaves every word the reference does not stage
                // alone, so a package can be compared against the reference without ember's
                // own additions in the way.
                if std::env::var("EMBER_NO_EXTRA_STATE").is_err() {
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

    let names: Vec<String> = graphs.split(',').map(|g| g.trim().to_string()).collect();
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
        ember_core::Metadata::P2(p2) => {
            ember_core::engram::EngramCatalog::from_payload2(p2.as_ref()).map(Some)
        }
        ember_core::Metadata::V6(f6) => ember_core::engram::EngramCatalog::from_format6_index(
            f6.index,
            &f6.data,
            f6.payload_len,
        ),
        ember_core::Metadata::V4(_) => Ok(None),
    }) {
        Ok(catalog) => catalog,
        Err(error) => anyhow::bail!("Engram catalog: {error}"),
    };
    let engram_mode = engram_choice;
    if engram_mode.full() && !contract_mode {
        // The pre-change boot instantiates its graphs before the Engram
        // catalog is parsed, so the captured readiness waits would be lowered
        // as empty nodes. Full delivery is defined on the contract ladder,
        // which builds each graph after the delivery is armed.
        anyhow::bail!(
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
            Some(
                ember_core::engram::EngramBootSources::open(p2, catalog)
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
    // Start the residency pass here, before the catalogue seed and before the
    // front answers `/health`: the page-table population is boot work, and
    // starting it at `start_front` only shortened the window a boot has to
    // finish it. `/health` still answers while it runs (`engram_warm.state` is
    // `warming`); a request waits for no pass.
    let mut engram_sources = match engram_boot {
        Some(boot) => {
            crate::engram_resident::start(boot.resident);
            boot.sources
        }
        None => Vec::new(),
    };
    // Full delivery owns the row sources in its mailbox workers. Off stages no
    // rows at all and zeroes the compact planes, so a dense decode cannot read
    // a previous request's Engram term.
    let mut engram_delivery = None;
    if let Some(catalog) = &engram {
        if engram_mode.full() {
            if engram_sources.len() != catalog.tables.len() {
                anyhow::bail!(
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
                // (`helios/src/engram.rs:723-731`).
                .filter(|graph| matches!(graph.kind, 4 | 5 | 8 | 9 | 12))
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
        let blob = s.pkg.read_blob("tokenizer")?;
        let mut digest = [0u8; 32];
        digest.copy_from_slice(&Sha256::digest(&blob));
        (ember_core::Tokenizer::from_json(&blob)?, digest)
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
                    serve_out!(
                        "[    OK    ] MTP.     {} speculative graph(s), max batch {}, max width {}",
                        catalog.graphs().len(),
                        catalog.max_batch(),
                        catalog.max_width()
                    );
                    Some(catalog.with_host_staged_engram(host_staged_engram))
                }
                Ok(crate::mtp_serve::PackageEligibility::NoSpeculativeGraphs) => {
                    anyhow::bail!(
                        "refusing the speculative boot: the verified package declares no \
                         speculative graph although preflight saw one",
                    )
                }
                Ok(crate::mtp_serve::PackageEligibility::Unusable(refusal)) => {
                    anyhow::bail!("refusing the speculative boot after verification: {refusal}")
                }
                Err(refusal) => {
                    anyhow::bail!("refusing the speculative boot after verification: {refusal}")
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
                    anyhow::bail!("refusing the speculative boot after verification: {refusal}")
                }
                crate::mtp_serve::PackageEligibility::Eligible(_) => {
                    anyhow::bail!(
                        "refusing the speculative boot: the verified package declares \
                         speculative graphs that preflight did not see; no silent dense fallback",
                    )
                }
            }
        }
        Some(crate::mtp_serve::PackageEligibility::Unusable(refusal)) => {
            anyhow::bail!("refusing the speculative boot: {refusal}")
        }
        None => None,
    };
    // A zero-graph package is served dense in every respect. The field
    // controls cache reuse, prefix publication and the ladder branch, so
    // leaving it true would make the fallback differ from the same package
    // under `--no-mtp` (no cached prefix, `cached_tokens = 0`).
    let mtp_serving = mtp && mtp_catalog.is_some();
    // The cache's state mode. A speculation-capable boot writes and reads the
    // continuation namespace; a zero-graph package is dense in every respect
    // and must key exactly like the same package booted `--no-mtp`.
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
        let policy = verification_request
            .resolve(catalog)
            .context("resolving the MTP verification policy against the catalog")?;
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
        if mtp && verification_request.is_dense() {
            serve_out!(
                "[    NOTE  ] MTP.     --mtp-draft-tokens 0 selects the ordinary graphs; \
                 no speculative round runs"
            );
        }
        crate::mtp_serve::VerificationPolicy::default()
    };
    let image_bounds = crate::contract_stage::image_bounds(&contracts)?;
    let image_geometry = crate::contract_stage::image_geometry(&contracts)?;
    let page_tokens = contracts.require_agreeing_page_tokens()?;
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
            // This build has no adapter/LoRA identity to prove. A patched boot
            // is explicitly unsupported, which makes every comparison `Unknown`
            // and refuses restore and store; it is never treated as base.
            adapter: if patches.is_some() {
                AdapterIdentity::Unsupported
            } else {
                AdapterIdentity::Base
            },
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
    let mut mtp_costs = crate::mtp_serve::seeded_dense_fallback(&mtp_policy);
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
    if rank.unwrap_or(0) == 0
        && mtp_policy.adaptive
        && mtp_policy.draft_tokens == 7
        && measured_round_costs.width_controller()
        && crate::mtp_serve::prior_override().is_none()
    {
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
    // The opt-in measured-wide template profile. It is read only by a
    // mask-enabled adaptive MTP boot with drafts: every other boot keeps the
    // shipped mask/dense behavior, including `--deterministic` (which has no
    // MTP at all). A profile that cannot prove this boot's package, card and
    // actual dense staging policy refuses boot; it is never repaired from a
    // graph median or a cold sample. The tag is reported by every rank, so a
    // world whose ranks read different files fails its first board instead of
    // pairing two price tables.
    let mtp_wide_profile = match std::env::var_os(WIDE_PROFILE_ENV) {
        Some(path) if !path.is_empty() => {
            if mtp_serving
                && mtp_policy.adaptive
                && mtp_policy.draft_tokens != 0
                && crate::mtp_cohort::cohort_mask_enabled()
            {
                let catalog = mtp_catalog
                    .as_ref()
                    .expect("an MTP-serving boot carries its catalog");
                let graph_names: Vec<String> = catalog
                    .graphs()
                    .iter()
                    .map(|named| named.name.clone())
                    .collect();
                let card_key = mtp_card_key.as_deref().ok_or_else(|| {
                    anyhow::anyhow!(
                        "{} {}: this boot cannot read the card identity the profile was \
                         measured under",
                        WIDE_PROFILE_ENV,
                        Path::new(&path).display()
                    )
                })?;
                let dense_policy = crate::serve::dense_policy_key(decode_wave, &decode_exclude);
                let package_key = mtp_package_key
                    .as_deref()
                    .expect("an active profile implies an MTP-serving boot");
                let profile = crate::serve::ActiveWideProfile::load(
                    Path::new(&path),
                    package_key,
                    card_key,
                    &dense_policy,
                    &graph_names,
                )?;
                serve_out!(
                    "[    OK    ] MTP.     wide profile {} · identity {} · widths {:?} · \
                     dense policy {} · decisions only at the explicit widths",
                    profile.path().display(),
                    &profile.fingerprint_hex()[..16],
                    profile.priced_widths(),
                    dense_policy
                );
                Some(profile)
            } else {
                serve_err!(
                    "[  NOTE  ] MTP.     wide profile {} ignored: the measured-wide path needs \
                     EMBER_MTP_COHORT_MASK on, adaptive verification and drafts on an MTP boot",
                    Path::new(&path).display()
                );
                None
            }
        }
        _ => None,
    };
    // The sidecar-prefill/admission mask includes exactly the profile's
    // explicit measured widths. It is a *separate* bitset from the shipped
    // one-to-four cap: an unpriced width keeps the stock dense admission rule,
    // and a profile never activates the legacy mask above its cap.
    if let Some(profile) = mtp_wide_profile.as_ref() {
        mtp_costs.mask_widths = profile.widths();
    }
    let online_wide = online_wide_for_boot(
        &mut mtp_costs,
        &mtp_policy,
        mtp_catalog.as_ref(),
        mtp_wide_profile.is_some(),
        std::env::var("EMBER_MTP_ONLINE_WIDE").ok().as_deref(),
    );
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
    // A continuous boot keeps the package/CLI chunk for a cold prompt and the
    // initial wave: instantiation is lazy and the boot's own ladder is the
    // package's shape. Only a lane admitted from a continuous join boundary is
    // capped, at --admission-prefill-chunk, so a join stalls the running lanes
    // by at most one launch (plus the decode share's steps when set). Wave
    // mode keeps the package/CLI chunk everywhere.
    if admission_mode.is_continuous() {
        if admission_prefill_chunk == 0 {
            anyhow::bail!("--admission-prefill-chunk must be at least 1 token");
        }
        // The opt-in share is a continuous-join policy: it raises the decode
        // steps between two join rungs. Unset keeps the one-step sequence.
        let decode_share = crate::decode_share::decode_share_from_env()
            .map_err(|reason| anyhow::anyhow!(reason))?;
        crate::decode_share::set_decode_share_ppm(decode_share);
        serve_out!(
            "[    OK    ] Admission.  continuous: joiner prefill chunk {}, boot chunk {}, \
             width {}, decode share {}",
            admission_prefill_chunk,
            prefill_chunk,
            max_batch,
            decode_share.map_or_else(|| "off".to_string(), crate::decode_share::share_text)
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
    // the family's built-in markers. A package's Qwen/GLM template is executed by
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
    let logits_dump = crate::logprobs_live::LogitsDump::detect()?;
    let grammar = crate::grammar_serve::detect(&mut s, &contracts, namespace)
        .context("validating the package's grammar capability")?;

    // I9: live state rows and snapshot rows are one pool index space. Validate
    // the ring, and the two page-size declarations reuse depends on, before the
    // listener exists, so a boot that would alias roles or restore physical
    // pages at the wrong stride refuses instead of serving. With reuse on the
    // ring also needs the two rows I8 assumes; `EMBER_CACHE_SLOTS` may shrink
    // the declared ring but never widen it.
    let shared = declared.as_ref().is_some_and(|d| d.snapshot_row_lo > 0);
    if contract_mode && !shared {
        let (va, rows, bytes) =
            crate::session::scratch_state_requirement(&s.plan, batch_cap, execution_block)?;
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
                !no_cache,
                va,
                bytes,
                std::env::var("EMBER_POOL_BYTES")
                    .ok()
                    .and_then(|v| v.trim().parse::<u64>().ok())
                    .unwrap_or(ember_core::cache::SNAPSHOT_BYTES),
            );
        if !mapped {
            anyhow::bail!(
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
            anyhow::bail!(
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
            slots_override,
            batch_cap,
            execution_block,
        )
        .map_err(|e| anyhow::anyhow!(e))?
    } else {
        let per_request = execution_block.unwrap_or(2);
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
    // not support is refused by name before the port opens. An explicit
    // `--kv-pool-pages 0` under `--session-cache on` is the auto arm: the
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
        Err(error) => return Err(anyhow::anyhow!(error)),
    };
    if let Some(error) = auto_pool_fallback {
        serve_err!(
            "[  NOTE  ] KV pool. --session-cache on could not auto-page this package \
             ({error}); the session cache stays on the legacy static slices and its hits \
             will restore but not grow"
        );
    } else if auto_pool_possible && auto_pool_capacity == 0 {
        serve_err!(
            "[  NOTE  ] KV pool. --session-cache on found no mapped KV pages to auto-page; \
             the session cache stays on the legacy static slices and its hits will restore \
             but not grow"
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

    let listener = std::net::TcpListener::bind((bind, port))
        .with_context(|| format!("binding 127.0.0.1:{port}"))?;
    serve_out!(
        "[    OK    ] Cache.  page_tokens {page_tokens}, {snapshot_rows} snapshot rows \
         ({slot_lo}..={slot_hi}), prefill chunk {prefill_chunk}, prefix cache {}",
        if shared && prefix_cache {
            "on"
        } else {
            "off (scratch recompute)"
        }
    );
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
    // Every packager cubin carries the whole kernel module; a package built
    // from a different packaging line may not. Decide once, not per build.
    let lane_attn_available = {
        let modules: Vec<ember_cuda::Module> = s.modules.values().copied().collect();
        modules
            .iter()
            .any(|module| s.cuda.function(module, "attn_prefill_kernel").is_ok())
    };
    if prefill_attn.uses_lane() && !lane_attn_available {
        serve_err!(
            "[  warn  ] Attention. this package exports no attn_prefill_kernel; \
             --prefill-attn falls back to the catalog's paged kernel"
        );
    }
    serve_out!(
        "[    OK    ] Attention. prefill lane kernel {}; policy {}",
        if lane_attn_available {
            "available"
        } else {
            "absent"
        },
        match prefill_attn {
            PrefillAttn::Auto => "auto",
            PrefillAttn::Paged => "paged",
            PrefillAttn::Lane => "lane",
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
                 a multi-row launch, so the owned step has no multi-row work (the \
                 probe-only EMBER_WAVE_MAX can force a wider wave)",
                decode_wave.as_str()
            );
        }
    }
    if decode_state_base.shift() {
        serve_out!(
            "[    OK    ] State base.  policy {}: every decodeN (N >= 2) \
             UnifiedDecodeKernel state base moves by one row stride ({:#x})",
            decode_state_base.as_str(),
            crate::decode_state::STATE_ROW_STRIDE
        );
        if !matches!(
            decode_wave,
            DecodeWave::Cover | DecodeWave::Batched | DecodeWave::Padded
        ) {
            serve_err!(
                "[  warn  ] State base.  decode wave is {}: no multi-row wave reaches \
                 the shift",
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
    if prefill_batches.is_empty() && prefill_batch == PrefillBatch::Require {
        anyhow::bail!(
            "--prefill-batch require: {}",
            crate::prefill_batch::Refusal::NoWidePrefill.reason()
        );
    }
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
    // Build the persistent tier's identity once. The path names the running
    // binary and the mapped KV layout, and the checkpoint's own namespace names
    // the package domain, so a different binary, layout or package can never
    // read these files. A boot that cannot prove one of those facts serves
    // cold rather than writing a file a later boot might trust by name.
    let checkpoint_store = match checkpoint_dir {
        Some(dir) => {
            let built = (|| -> Result<crate::checkpoint_store::Store> {
                if kv_pool.is_none() {
                    anyhow::bail!("no pooled KV mapping");
                }
                let Some(boot) = prefix_boot.as_ref() else {
                    anyhow::bail!("the prefix identity is incomplete");
                };
                if !boot.complete() {
                    anyhow::bail!(
                        "the prefix identity is incomplete ({})",
                        boot.unknown_reason().unwrap_or("unknown")
                    );
                }
                let widths: Vec<u64> = kv_planes.iter().map(|plane| plane.page_bytes).collect();
                if widths.is_empty() {
                    anyhow::bail!("no KV plane is mapped");
                }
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
                let binary = crate::warm_restart::binary_digest()?;
                crate::checkpoint_store::Store::open(
                    dir,
                    binary,
                    layout,
                    crate::checkpoint_store::DEFAULT_LIMIT_BYTES,
                )
            })();
            match built {
                Ok(store) => {
                    serve_out!(
                        "[    OK    ] Checkpoint. disk tier under {} · {} B budget · {} day TTL \
                         · dense arm only",
                        store.root().display(),
                        store.limit_bytes(),
                        crate::checkpoint_store::TTL.as_secs() / (24 * 60 * 60)
                    );
                    Some(store)
                }
                Err(error) => {
                    serve_err!(
                        "[  NOTE  ] Checkpoint. disabled: {error:#}; every request boots cold"
                    );
                    None
                }
            }
        }
        None => None,
    };
    let mut serving = Serving {
        s: SessionSlot::loaded(s),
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
        prefill_attn,
        prefill_batch,
        prefill_batches,
        cohort_logged: false,
        decode_attn,
        decode_step,
        decode_state_base,
        decode_wave,
        decode_exclude,
        decode_step_refusals: std::collections::BTreeSet::new(),
        image_bounds,
        image_geometry,
        audio_silence_rms,
        feature_slots: FeatureSlotPool::new(1),
        tokenizer: std::sync::Arc::new(tokenizer),
        prompt_tokens: std::cell::RefCell::new(Default::default()),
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
        reserved_snapshots: std::collections::BTreeSet::new(),
        generations: std::collections::HashMap::new(),
        last_admitted_epoch: std::collections::HashMap::new(),
        prefix_boot,
        prefix_hook: ServingPrefixHook::new(),
        prefix_seq: 0,
        cache_epoch: std::time::Instant::now(),
        #[cfg(test)]
        cache_now_override: None,
        page_tokens,
        eos,
        allow_ignore_eos,
        allow_test_requests,
        greedy,
        api_key: api_key.map(str::to_string),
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
        mtp_wide_profile,
        online_wide,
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
        stretch_step: 0,
        stretch_steps: 1,
        projected_wide: None,
        graph_builds: 0,
        mtp_forecast_prior: (0..7).map(|depth| 0.5f32.powi(depth + 1)).collect(),
        mtp_forecast_observed: false,
        mtp_confidence,
        spec_stage_us: 0,
        spec_sync_us: 0,
        spec_read_us: 0,
        spec_ready_at: None,
        spec_idle: IdleWindow::default(),
        round_trace: WorldRoundTrace::from_env(),
        dense_launch_graphs: std::collections::BTreeMap::new(),
        prepared_step_plan: None,
        spec_staged: None,
        spec_fenced: Vec::new(),
        spec_boundary_waits: SpecBoundaryWaits::default(),
        spec_inflight: false,
        spec_inflight_round: None,
        spec_queue: Default::default(),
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
        state_block_rows: execution_block.map_or(1, |rows| i64::try_from(rows).unwrap_or(i64::MAX)),
        step_log: crate::profile::StepLog::detect(rank.unwrap_or(0)),
        step_timeline: crate::step_timeline::StepTimeline::detect(rank.unwrap_or(0)),
        timeline_launch: std::cell::Cell::new(None),
        timeline_gate_ns: std::cell::Cell::new(0),
        timeline_events_ok: std::cell::Cell::new(false),
        retired_timeline_end: None,
        decode_graph: None,
        dense_inflight: None,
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
        decode_shared_sampling,
        submission: 0,
        backed,
        kv_pool,
        hygiene,
        kv_planes,
        warm_restart: warm_restart_state,
        checkpoint_store,
        pages_cleared_on_reuse: 0,
        alias_pages_cleared: 0,
        context_dead: false,
        ple: None,
        metrics: Metrics::default(),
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
        scripted: None,
        #[cfg(test)]
        plan_override: None,
        #[cfg(test)]
        clear_probe: None,
    };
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
    // The joiner-capped prefill rungs are the other executable family a cached
    // turn reaches that the boot's own cold ladder never names: seed them here
    // too, or the boot's first join pays each rung's build inside the restore
    // launch's tail (see the method's comment for the measured cost). Same
    // gates and same rollback-to-lazy rule as the ladders above.
    serving.preinstantiate_joiner_prefill_ladder();
    // The packed-speculative graphs are the executable family only an `--mtp`
    // round reaches: no cold turn names one, so the first speculative request
    // after boot paid each captured width's one-time build inside the round
    // (see the method's comment for the measured cost). Same gates and same
    // rollback-to-lazy rule as the ladders above.
    serving.preinstantiate_speculative_ladder();
    // A round launched behind the running one needs a second executable of its
    // graph: launched the executable in flight and waited a round for it.
    serving.preinstantiate_speculative_twins();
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
    // per-request package-tail read+parse costs `contracts()` in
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
    if max_queue < serving.max_batch {
        anyhow::bail!(
            "--max-queue ({max_queue}) must be >= --max-batch ({})",
            serving.max_batch
        );
    }
    if http_read_timeout == 0 {
        anyhow::bail!("--http-read-timeout must be at least 1 second");
    }
    // A gate deadline is a liveness backstop, not a policy threshold: a
    // sub-second value would trip on a legitimate first-use graph
    // instantiation, and a zero would never expire.
    if !(100..=3_600_000).contains(&launch_gate_timeout_ms) {
        anyhow::bail!(
            "--launch-gate-timeout-ms ({launch_gate_timeout_ms}) must be between 100 and 3600000"
        );
    }
    let limit = if max_connections == 0 {
        serve_err!("[  warn  ] accept: --max-connections 0 is the diagnostics-only unbounded mode");
        crate::accept::Limit::unbounded_diagnostics()
    } else {
        crate::accept::Limit::bounded(max_connections).map_err(|error| anyhow::anyhow!(error))?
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
    let front_config = front::FrontConfig {
        lane_witness: serving.lane_witness.clone(),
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
    };
    let epoch = std::time::Instant::now();
    start_front(listener, jobs, front_config, epoch);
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
        front_context_dead.store(serving.context_dead, std::sync::atomic::Ordering::Release);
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
        if let Some(wave) = take_queued_wave(&mut queue) {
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
                    let installed_admission = crate::rank_group::installed()
                        .map(|world| world.admission())
                        .filter(|_| serving.admission_mode.is_continuous());
                    let continuous =
                        installed_admission
                            .as_ref()
                            .map(|admission| WaveAdmissionContext {
                                admission,
                                rank: rank.unwrap_or(0),
                                wave: tag.id,
                            });
                    if std::env::var("EMBER_TRACE_BATCH").is_ok() {
                        serve_out!(
                            "[ batch ] wave {} lanes {} waited_us {}",
                            tag.id,
                            jobs.len(),
                            waited.as_micros()
                        );
                    }
                    record_admission_wave(jobs.len(), waited);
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
                        if let Some(ctx) = &continuous {
                            if ctx.admission.outstanding_initial() == Some(tag.id) {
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
                    if let Err(failure) = outcome {
                        let abort_world = wave_failure_aborts_world(&failure);
                        let e = match failure {
                            BatchFailure::Lane(e) | BatchFailure::Wave(e) => e,
                        };
                        // SIGINT released the boundary/plan wait or the wave's
                        // own stop check. The wave error is the stop, not a new
                        // failure to report or abort: every rank takes the same
                        // clean stop at the drain, and the stop itself already
                        // logged its cause NOTE: the warning must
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
                                world.abort(
                                    rank.unwrap_or(0),
                                    format!("wave {} failed: {e:#}", tag.id),
                                );
                            }
                        } else if let Some(ctx) = &continuous {
                            // The wave is ending without a boundary that could
                            // adopt an announced join. Refuse those lanes so
                            // `leave_wave` does not wait the leave grace and
                            // abort the world. The front answers a buffered
                            // lane, and a stream before its 200 header, with
                            // one typed 500; a stream that already started is
                            // closed (truncated, not a hang). This is the
                            // difference between "this wave failed" and
                            // "the continuous front stopped".
                            ctx.admission.fail_pending_joins(
                                "the running wave ended before this join could be admitted",
                            );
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
                    // The wave is over: publish the counters it moved so the
                    // next front-answered scrape names them.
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
                    // a few milliseconds
                    // . Wait for the announced set instead, and only
                    // call a lane lost once this rank's own front has handled
                    // every lane the front announced.
                    if std::env::var("EMBER_TRACE_BATCH").is_ok() {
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
                    match wait_for_idle_job(&work, &wave_delivery, WAVE_LANE_DEADLINE) {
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
        if std::env::var("EMBER_TRACE_BATCH").is_ok() {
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
        record_admission_wave(jobs.len(), waited);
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
        // The dispatch wave ended: refresh the front's `/metrics` snapshot now,
        // including the error counters. The next scrape costs no queue slot.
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
        serve_err!(
            "[  STOP  ] Rank.  rank {} stopped on SIGINT; drained {answered} queued lane(s)",
            rank.unwrap_or(0)
        );
        // The rank is about to leave through the field drops. Mark the stop
        // before the park: after this line every remaining device-touching
        // destructor (`cuCtxDestroy_v2`, the mailbox worker joins, the pinned
        // plane frees is an unbounded wait the exit does not need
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
            anyhow::bail!("rank {rank} stopped: {reason}");
        }
    }
    Ok(())
}
