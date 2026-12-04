//! Staging an MTP lane's prefill ladder, text or media.
//!
//! A text lane stages the publisher ladder (`contract_stage::mtp_prefill_ladder`).
//! An image request reaches the speculative arm only on a package with no dense
//! decode graphs: the one-request path stages the
//! media prefill (`contract_stage::mtp_media_prefill_ladder`) and the
//! speculative rounds decode from its admission record.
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
        // exist before the first launch. The single-request path writes the
        // whole table from row 0; a batch lane writes only its own row. A CPU
        // replay has no session, so it stages the frame without the device
        // write (the page ids are the same list the replay asserts on).
        #[cfg(not(test))]
        crate::session::write_page_table_row(&mut self.s, slot.max(0) as usize, window)?;
        #[cfg(test)]
        if self.scripted.is_none() {
            crate::session::write_page_table_row(&mut self.s, slot.max(0) as usize, window)?;
        }
        let refs: Vec<&str> = names.iter().map(|name| name.as_str()).collect();
        // `--snapshot-overflow`: a hit on a virtual row stages its restore
        // through the turn's own destination row (`stage_overflow_restore`);
        // the state keeps the entry's virtual slot for the finalizer.
        let mut staged = resume;
        self.stage_overflow_restore(&mut staged);
        let (frame, reports) = crate::contract_stage::ladder(
            &self.contracts,
            self.load_plan(),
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
                pages: window.to_vec(),
                backed_pages: self.backed_pages(),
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
        )?;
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
            reports,
            next: 0,
            last_prefill,
            resume,
            slot,
            state_slot,
            execution_rows: execution_rows.max(1),
            prompt_len: ids.len(),
            budget,
            eos: policy,
            host_stop,
            cache_boundary: resume.prefix_len,
            admission: None,
            first_token: -1,
            engram_rows,
            prearmed: None,
            whole_ladder: true,
            cohort,
            hit_refused: false,
            refusal: None,
            media: !media.images.is_empty(),
            published: None,
        })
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
}
