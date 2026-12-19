//! Staging an MTP lane's prefill ladder, text or media.
//!
//! A text lane stages the publisher ladder (`contract_stage::mtp_prefill_ladder`).
//! An image request reaches the speculative arm only on a package with no dense
//! decode graphs (david/ember#998, `1a828e72`): the one-request path stages the
//! media prefill (`contract_stage::mtp_media_prefill_ladder`) and the
//! speculative rounds decode from its admission record
//! (`docs/design/mtp-only-packages.md`).
use super::*;

/// The media a lane's prefill stages: its images and the vision feature slot
/// the request leased. A text lane stages none and no slot.
#[derive(Clone, Copy)]
pub(crate) struct MtpMedia<'a> {
    pub(crate) images: &'a [ember_core::VisionInputs],
    pub(crate) feature_slot: i64,
}

impl MtpMedia<'static> {
    pub(crate) const TEXT: Self = Self {
        images: &[],
        feature_slot: -1,
    };
}

impl Serving {
    /// Stage a named MTP prefill ladder without launching it (host-only, as
    /// [`Self::stage_mtp_lane`]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stage_mtp_ladder(
        &mut self,
        names: &[String],
        windows: &[Option<(usize, usize)>],
        media: MtpMedia<'_>,
        ids: &[u32],
        budget: u32,
        resume: crate::contract_stage::Resume,
        window: &[i32],
        slot: i64,
        state_slot: i64,
        execution_rows: u64,
        sampling: &ember_core::stage::Sampling,
        policy: EosPolicy,
        host_stop: bool,
        cohort: usize,
    ) -> Result<MtpPrefillState> {
        // The publisher's own prefill expects the request's page table row to
        // exist before the first launch. Validate bounds purely on the host
        // here (preserving staging-time refusals) and fuse the row copy into
        // launch 0's stream-ordered pinned H2D batch instead of issuing a
        // synchronous legacy stream-0 copy before the ladder launches.
        if let Some(s) = self.s.session.as_ref() {
            let _ = crate::session::page_table_row_target(s, slot.max(0) as usize, window)?;
        }
        let refs: Vec<&str> = names.iter().map(|name| name.as_str()).collect();
        // `--snapshot-overflow`: translate virtual overflow restore/snapshot
        // slots to valid physical `state_pool` indices (using the carved
        // transfer row for launch-time `HtoD`/`DtoH` when `snapshot_slot` is
        // virtual, or preserving `stage_overflow_restore` when physical).
        // `state.resume` keeps the logical virtual slots for finalization.
        let mut staged = resume;
        let virtual_transfers = self.stage_overflow_transfers(&mut staged)?;
        let backed_pages = self.backed_pages();
        let elide_neutral_hist = !self.deterministic;
        let (contracts, plan, _, cache) = self.contract_stage_parts();
        let (frame, local_launches, reports) =
            crate::contract_stage::ladder_compiled_serving_deferred(
                cache,
                contracts,
                plan,
                &refs,
                ids,
                Some(staged),
                budget,
                sampling,
                media.images,
                windows,
                crate::contract_stage::Placement {
                    slot,
                    state_slot,
                    execution_rows: execution_rows.max(1),
                    page_base: resume.page_base,
                    pages: window,
                    backed_pages,
                    // Logprobs and grammar are refused before an MTP admission,
                    // and a batch lane is text-only (media is deferred off the
                    // batch path): it stages the dense batch prefill's "no feature
                    // slot", never slot 0. A one-request media lane stages the
                    // slot its request leased.
                    feature_slot: media.feature_slot,
                    audio_feature_slot: -1,
                    // The admission launch writes the request state every
                    // speculative round reads. The official `ignore_eos` spelling
                    // is `admission_eos_count = 0`; `min_tokens` has no device
                    // control, so it takes the same count and the host enforces the
                    // window at the completion record.
                    eos_count: (policy.ignore_eos || policy.min_tokens > 0).then_some(0),
                },
                elide_neutral_hist,
            )?;
        let mut state = self.finalize_mtp_prefill_state(
            frame,
            local_launches,
            reports,
            !media.images.is_empty(),
            ids.len(),
            budget,
            resume,
            window.len(),
            slot,
            state_slot,
            execution_rows,
            policy,
            host_stop,
            cohort,
        )?;
        state.virtual_transfers = virtual_transfers;
        Ok(state)
    }

    /// Finalize an already-staged `(frame, reports)` pair into an
    /// [`MtpPrefillState`], computing `last_prefill` and per-launch Engram row
    /// counts identically for single-checkpoint and dual-checkpoint MTP ladders.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn finalize_mtp_prefill_state(
        &self,
        frame: ember_core::Frame,
        local_launches: crate::contract_stage::DeferredLocalLaunches,
        reports: Vec<crate::contract_stage::Report>,
        media: bool,
        prompt_len: usize,
        budget: u32,
        resume: crate::contract_stage::Resume,
        page_table_window_len: usize,
        slot: i64,
        state_slot: i64,
        execution_rows: u64,
        policy: EosPolicy,
        host_stop: bool,
        cohort: usize,
    ) -> Result<MtpPrefillState> {
        // The fitted report list is authoritative: `fit_prefill_windows` can
        // split a window the named graph cannot hold, so the last suffix
        // prefill may be a report the name list does not enumerate. Use the
        // reports, not `names`, for both the admission read and the plan's
        // launch count.
        // A full hit (`--exact-resume`) has no prefill: its resume rung samples
        // the first token and publishes the admission record instead.
        let last_prefill = reports
            .iter()
            .rposition(|report| crate::prefill_policy::prefill_rung_tail(&report.graph).is_some())
            .or_else(|| {
                reports.iter().rposition(|report| {
                    self.contracts.model.graphs.iter().any(|graph| {
                        graph.name == report.graph
                            && graph.kind == crate::contract_stage::kind::RESUME
                    })
                })
            })
            .ok_or_else(|| anyhow::anyhow!("the MTP prefill ladder has no prefill launch"))?;
        // The compact Engram rows each report's launch stages. The plan takes
        // this count as part of the world-agreed MTP state; computing it once
        // at staging keeps a snapshot rung from reporting a count it does not
        // consume.
        let mut engram_rows = Vec::with_capacity(reports.len());
        for report in &reports {
            // A CPU replay has no session to ask which graphs consume Engram;
            // its synthetic admission carries no device rows.
            #[cfg(test)]
            let consuming = self.scripted.is_none()
                && self.engram_full()
                && self.engram_consumes(&report.graph);
            #[cfg(not(test))]
            let consuming = self.engram_full() && self.engram_consumes(&report.graph);
            engram_rows.push(if consuming {
                self.engram_rows_for(&report.graph)?
            } else {
                0
            });
        }
        Ok(MtpPrefillState {
            frame,
            local_launches,
            reports,
            next: 0,
            last_prefill,
            resume,
            slot,
            state_slot,
            execution_rows: execution_rows.max(1),
            prompt_len,
            budget,
            eos: policy,
            host_stop,
            cache_boundary: resume.prefix_len,
            admission: None,
            first_token: -1,
            engram_rows,
            prearmed: None,
            // A DP-EP rung may be interrupted by a peer's collective; keep
            // Engram lookahead host-deferred until this lane actually launches.
            whole_ladder: !self.is_dp_ep_world(),
            cohort,
            hit_refused: false,
            refusal: None,
            media,
            published: None,
            page_table_window_len,
            virtual_transfers: Default::default(),
        })
    }

    /// Stage a media MTP prefill ladder for a wave/join lane or single request
    /// (`init* -> vision* -> [terminal_]prefill*`, no snapshot or prefix store).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stage_mtp_media_lane(
        &mut self,
        media: MtpMedia<'_>,
        ids: &[u32],
        budget: u32,
        resume: crate::contract_stage::Resume,
        window: &[i32],
        slot: i64,
        state_slot: i64,
        execution_rows: u64,
        sampling: &ember_core::stage::Sampling,
        policy: EosPolicy,
        host_stop: bool,
        cohort: usize,
    ) -> Result<MtpPrefillState> {
        anyhow::ensure!(
            !media.images.is_empty(),
            "stage_mtp_media_lane requires at least one image"
        );
        // Media owns its page window and never restores a text prefix
        // (`plan_ladder` refuses the same shape for the dense ladder).
        anyhow::ensure!(
            resume.prefix_len == 0,
            "image requests cannot resume a text prefix; the media path must start fresh"
        );
        self.ensure_images_servable(media.images)?;
        let (names, windows) = crate::contract_stage::mtp_media_prefill_ladder(
            &self.contracts,
            ids.len(),
            media.images,
        )?;
        self.stage_mtp_ladder(
            &names,
            &windows,
            media,
            ids,
            budget,
            resume,
            window,
            slot,
            state_slot,
            execution_rows,
            sampling,
            policy,
            host_stop,
            cohort,
        )
    }

    /// Stage the one-request path's MTP prefill: the media ladder for a
    /// request with images, otherwise the publisher ladder.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stage_mtp_request(
        &mut self,
        media: MtpMedia<'_>,
        ids: &[u32],
        budget: u32,
        resume: crate::contract_stage::Resume,
        window: &[i32],
        slot: i64,
        state_slot: i64,
        execution_rows: u64,
        sampling: &ember_core::stage::Sampling,
        policy: EosPolicy,
        host_stop: bool,
        store_boundary: usize,
    ) -> Result<MtpPrefillState> {
        if media.images.is_empty() {
            return self.stage_mtp_lane(
                ids,
                budget,
                resume,
                window,
                slot,
                state_slot,
                execution_rows,
                sampling,
                policy,
                host_stop,
                store_boundary,
                0,
            );
        }
        self.stage_mtp_media_lane(
            media,
            ids,
            budget,
            resume,
            window,
            slot,
            state_slot,
            execution_rows,
            sampling,
            policy,
            host_stop,
            0,
        )
    }

    /// CPU replay of [`Self::run_mtp`]: the production staging of the
    /// request's prefill ladder, then the script's tokens in place of the
    /// device rounds. The staged rung names and the image count are recorded
    /// on the script, as the dense replay does in `run_contract`.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_mtp_scripted(
        &mut self,
        media: MtpMedia<'_>,
        ids: &[u32],
        budget: u32,
        resume: crate::contract_stage::Resume,
        window: &[i32],
        sampling: &ember_core::stage::Sampling,
        policy: EosPolicy,
        mut host_stop_scan: Option<super::host_stop::HostStopScanner>,
        store_boundary: usize,
        mut on_token: impl FnMut(&[u32]) -> Result<()>,
    ) -> Result<(
        Vec<u32>,
        bool,
        usize,
        usize,
        crate::contract_stage::Resume,
        bool,
    )> {
        let host_stop = host_stop_scan.is_some();
        let execution_rows = self
            .mtp_catalog
            .as_ref()
            .map_or(1, crate::mtp_serve::SpeculativeCatalog::execution_rows);
        let state = self.stage_mtp_request(
            media,
            ids,
            budget,
            resume,
            window,
            0,
            1,
            execution_rows,
            sampling,
            policy,
            host_stop,
            store_boundary,
        )?;
        let (script_tokens, script_stopped) = {
            let script = self.scripted.as_mut().expect("a scripted replay");
            script.seen_images = media.images.len();
            script.prefill_graphs = state
                .reports
                .iter()
                .map(|report| report.graph.clone())
                .collect();
            (script.tokens.clone(), script.stopped)
        };
        let mut out = Vec::new();
        let mut host_stopped = false;
        for token in script_tokens {
            if out.len() >= budget as usize {
                break;
            }
            let prev_len = out.len();
            out.push(token);
            if let Some(scanner) = host_stop_scan.as_mut() {
                if let Some(keep_len) = scanner.scan_burst(&self.tokenizer, &out, prev_len)? {
                    out.truncate(keep_len);
                    on_token(&out)?;
                    host_stopped = true;
                    break;
                }
            }
            on_token(&out)?;
        }
        let stopped = script_stopped || host_stopped;
        let generated = out.len();
        Ok((out, stopped, generated, 0, resume, false))
    }

    /// Stage and enqueue MTP prefill rung `k`, streaming deferred direct-eligible
    /// text prefill rungs straight into `self.prefill_upload`'s pinned arena via
    /// [`Self::stage_single_prefill_into_upload`] with zero intermediate
    /// `FrameWrite` heap allocations, or using `state.frame` for eagerly staged
    /// rungs (`init*`, `restore*`, `snapshot*`, media, or non-direct graphs).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn enqueue_mtp_prefill_rung_direct_or_frame(
        &mut self,
        state: &MtpPrefillState,
        k: usize,
        ids: &[u32],
        pages: &[i32],
        sampling: &ember_core::stage::Sampling,
        page_table: Option<(usize, &[i32])>,
        state_override: Option<(u64, [u8; 4])>,
        label: &'static str,
    ) -> Result<()> {
        if let Some(local_writes) = state.local_launches.get(k) {
            self.enqueue_local_stage_writes_with_page_table(
                local_writes,
                page_table,
                state_override,
                label,
            )?;
            return Ok(());
        }
        let report = &state.reports[k];
        let is_deferred_direct = report.bytes > 0
            && !state.media
            && report.prompt_end > report.prompt_start
            && report.prompt_end <= ids.len()
            && self.contracts.model.graphs.iter().any(|g| {
                g.name == report.graph
                    && matches!(
                        g.kind,
                        crate::contract_stage::kind::PREFILL
                            | crate::contract_stage::kind::TERMINAL_PREFILL
                    )
            })
            && !state
                .frame
                .writes
                .iter()
                .any(|w| w.launch == k && w.buffer != "sampling_grammar_mask");
        if !is_deferred_direct {
            self.enqueue_prefill_frame_with_page_table(
                &state.frame,
                k,
                page_table,
                state_override,
                label,
            )?;
            return Ok(());
        }
        let eos_count = if state.eos.ignore_eos || state.eos.min_tokens > 0 {
            0
        } else {
            self.eos.len()
        };
        let lane_ref = crate::contract_stage::PrefillBatchLaneRef {
            slot: state.slot,
            state_slot: state.state_slot,
            generation: state.resume.generation,
            tokens: &ids[report.prompt_start..report.prompt_end],
            consumed: report.prompt_start as i64,
            pages,
            sampling,
            budget: state.budget,
            eos_count,
            sample: report.sample,
        };
        let has_mask_overlay = state.frame.writes.iter().any(|w| w.launch == k);
        if !has_mask_overlay {
            let allow_direct = page_table.is_none() && state_override.is_none();
            let (fallback_frame, _) = self.stage_single_prefill_into_upload(
                &report.graph,
                &lane_ref,
                ids,
                report.sequence,
                state.execution_rows,
                allow_direct,
            )?;
            if let Some(frame) = fallback_frame {
                self.enqueue_prefill_frame_with_page_table(
                    &frame,
                    0,
                    page_table,
                    state_override,
                    label,
                )?;
            } else {
                self.enqueue_packed_prefill_upload(label)
                    .map_err(|(_, err)| err)?;
            }
            return Ok(());
        }
        let (fallback_frame, _) = self.stage_single_prefill_into_upload(
            &report.graph,
            &lane_ref,
            ids,
            report.sequence,
            state.execution_rows,
            false,
        )?;
        let mut frame = fallback_frame.expect("allow_direct=false always returns fallback Frame");
        for overlay in state.frame.writes.iter().filter(|w| w.launch == k) {
            let mut w = overlay.clone();
            w.launch = 0;
            if let Some(old) = frame.writes.iter_mut().rev().find(|old| {
                old.launch == 0
                    && old.buffer == w.buffer
                    && old.offset == w.offset
                    && old.len == w.len
            }) {
                *old = w;
            } else {
                frame.writes.push(w);
            }
        }
        self.enqueue_prefill_frame_with_page_table(&frame, 0, page_table, state_override, label)?;
        Ok(())
    }
}
