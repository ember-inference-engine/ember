//! The loaded plan, page geometry and MTP arm accessors; moved out of
//! `serve.rs` unchanged (wave 1).
use super::*;

/// The facts the automatic exact-checkpoint chain asks
/// of a boot.
///
/// [`Serving`] answers from its fields. The boot resolves the same predicate
/// before the serving cache exists, because the automatic 256-row overflow
/// default applies only where reply rows can actually be kept.
/// One definition, so the boot's answer and the cache's cannot drift.
#[derive(Clone, Copy)]
pub(crate) struct ExactCacheFacts {
    pub(crate) exact_resume: bool,
    pub(crate) exact_continue: bool,
    pub(crate) prefix_cache: bool,
    pub(crate) session_cache: bool,
    pub(crate) kv_pool: bool,
    pub(crate) restore_graph: bool,
    pub(crate) resume_graph: bool,
}

impl ExactCacheFacts {
    /// Whether a request whose whole prompt is a resident checkpoint may be
    /// served by `restore` + `resume`.
    pub(crate) fn full_hit_allowed(&self) -> bool {
        self.exact_resume
            && self.prefix_cache
            && self.session_cache
            && self.kv_pool
            && self.restore_graph
            && self.resume_graph
    }

    /// Whether this boot may checkpoint and restore spans that end inside a
    /// page.
    pub(crate) fn continue_allowed(&self) -> bool {
        self.exact_continue && self.full_hit_allowed()
    }

    /// Whether this boot keeps decode-end reply rows. It needs
    /// the whole exact-continue chain and a speculative boot: only an MTP
    /// lane's sidecar names the exact fed endpoint a finish-time snapshot can
    /// write.
    pub(crate) fn reply_continue_allowed(&self, reply_continue: bool, mtp: bool) -> bool {
        reply_continue && mtp && self.continue_allowed()
    }
}

impl Serving {
    /// This boot's [`ExactCacheFacts`].
    pub(super) fn exact_cache_facts(&self) -> ExactCacheFacts {
        ExactCacheFacts {
            exact_resume: self.exact_resume,
            exact_continue: self.exact_continue,
            prefix_cache: self.prefix_cache,
            session_cache: self.session_cache,
            kv_pool: self.kv_pool.is_some(),
            restore_graph: self.prefix_restore_graph_declared(),
            resume_graph: crate::contract_stage::resume_graph_name(&self.contracts.model).is_some(),
        }
    }

    /// The loaded plan, or the CPU replay's stand-in for an audio admission
    /// test. Production has no override.
    pub(super) fn load_plan(&self) -> &ember_core::LoadPlan {
        #[cfg(test)]
        if let Some(plan) = self.plan_override.as_ref() {
            return plan;
        }
        &self.s.plan
    }

    /// The sequence length every admission check uses: the package's declared
    /// context, bounded by the page ids one table row can name. A chunked
    /// ladder stages one window per launch, so the *row*, not the token buffer,
    /// is the addressable bound; the declared value is already the model
    /// contract.
    pub(super) fn context_limit_tokens(&self) -> u64 {
        effective_context(
            self.max_tokens,
            self.page_table_reach,
            self.page_tokens as u64,
        )
    }

    /// The remaining window an omitted output limit may use: the declared
    /// context, lowered to the tokens this boot's KV actually backs.
    ///
    /// The static path and the single-request/`/v1/completions` arms reserve
    /// the whole `prompt + budget` window up front, so a
    /// boot whose mapped pool is smaller than its declared context must lower
    /// the budget instead of refusing with `context_limit` a request the old
    /// 64-token default admitted. The pool arithmetic is the same one
    /// `check_page_window` applies.
    pub(super) fn request_window_tokens(&self) -> u64 {
        let declared = self.context_limit_tokens();
        let backed = self.backed_pages().map_or(0, |pages| {
            pages.saturating_mul(self.page_tokens.max(1) as u64)
        });
        match (declared, backed) {
            (0, 0) => 0,
            (0, backed) => backed,
            (declared, 0) => declared,
            (declared, backed) => declared.min(backed),
        }
    }

    /// The pages this boot backs, as `page_window` wants them. In a world the
    /// bound is the minimum page count over every rank: a page id must name a
    /// page in all four planes, so admitting against this rank's own backing
    /// would let one rank proceed past a length a peer cannot hold.
    pub(super) fn backed_pages(&self) -> Option<u64> {
        let local = self.backed.map(|b| b.pages);
        // Two cross-rank bounds beyond this rank's mapping: the front's world
        // request window and the step plan's backing minimum. The boot
        // clamp already made `backed` the minimum, so the plan is a second
        // bound: a plan that saw a smaller peer after the boot cannot be
        // exceeded by placement.
        let world = match (
            self.world_pages,
            self.current_plan
                .as_ref()
                .and_then(|plan| plan.backing_pages),
        ) {
            (Some(boot), Some(planned)) => Some(boot.min(planned)),
            (boot, planned) => boot.or(planned),
        };
        match (local, world) {
            // A rank that mapped no plane has no page to check; another rank's
            // minimum must not be presented as this rank's backing.
            (None, _) => None,
            (Some(local), Some(world)) => Some(local.min(world)),
            (local, None) => local,
        }
    }

    /// Refuse a request whose page window would name a page this boot never mapped.
    ///
    /// The same bound `page_window` enforces, but at a seam that can still write a
    /// status line: once a streaming request's SSE header is out there is no status
    /// left to send, and a request that cannot fit is the client's to fix.
    /// The default page slice one request owns: the backing divided by the
    /// package's concurrent request slots, not the declared page-table row.
    /// Two requests sharing a window would write each other's KV, which is the
    /// whole reason a batch needs a starting stride; admission may give a lane
    /// a larger window when the request asks for one.
    pub(super) fn pages_per_request(&self) -> i64 {
        let width = self
            .load_plan()
            .buffers
            .iter()
            .find(|b| b.name == "page_tables")
            .and_then(|b| b.shape.get(1).copied())
            .unwrap_or(0) as i64;
        let concurrency = self.load_plan().concurrency.max(1) as i64;
        pages_per_request_for(width, concurrency, self.backed_pages())
    }

    /// The page-id ceiling for one lane. Demand placement chooses a disjoint
    /// base, so the lane is bounded by the whole backing, not by the end of a
    /// static slot slice; a page id past the backing has no mapping.
    pub(super) fn lane_page_ceiling(&self, lane: usize) -> Option<u64> {
        lane_page_ceiling_for(self.backed_pages(), self.pages_per_request(), lane)
    }

    /// The arm a measured table chooses for `cohort`, without probe steering.
    /// Pure over `(costs, acceptance)`, so the step report (leader's live
    /// table) and the admission seam (every rank, from the plan's installed
    /// tables) reach the same answer and cannot diverge by rank.
    ///
    /// A multi-lane admission with no device observation yet (`offered == 0`,
    /// which covers both the official prior and the empty default) is priced
    /// by the recorded agent-text block
    /// ([`crate::mtp_serve::AcceptanceEstimate::multi_lane_agent_text`]): the
    /// one-lane prose prior prices a P32 round below dense. The one-lane path
    /// keeps the passed estimate.
    pub(super) fn arm_from(
        &self,
        costs: &crate::mtp_serve::DenseFallbackPolicy,
        acceptance: crate::mtp_serve::AcceptanceEstimate,
        cohort: usize,
    ) -> Option<(crate::mtp_serve::SpecArm, crate::mtp_serve::ArmReason)> {
        use crate::mtp_serve::{AcceptanceEstimate, DenseFallbackPolicy};
        let catalog = self.mtp_catalog.as_ref()?;
        let depth = self.mtp_policy.draft_tokens.min(catalog.max_drafts());
        let acceptance = if cohort > 1 && acceptance.offered == 0 {
            AcceptanceEstimate::multi_lane_agent_text()
        } else {
            acceptance
        };
        let expected = DenseFallbackPolicy::expected_emitted_for(cohort, depth, acceptance);
        Some(costs.arm(cohort, expected))
    }

    /// [`Self::arm_from`] over this rank's live tables. The width chooser's
    /// best measured spec rate rides the dense policy, so the arm is not
    /// carried by a rung the chooser has retired.
    pub(super) fn arm_for(
        &self,
        cohort: usize,
    ) -> Option<(crate::mtp_serve::SpecArm, crate::mtp_serve::ArmReason)> {
        let costs = self.mtp_costs.with_width_model(&self.mtp_round_costs);
        self.arm_from(&costs, self.mtp_acceptance, cohort)
    }

    /// Whether the speculative catalog's captured sampler can execute this
    /// request's sampling words unchanged.
    ///
    /// The catalog owns the boot-time detection of the verifier's filter
    /// support; serving only asks. `true` when there is no catalog,
    /// because no speculative arm exists to filter. A `false` answer is a
    /// routing fact, never a reason to change the request's sampling words:
    /// the dense ladder stages exactly what the client asked for.
    pub(super) fn mtp_sampling_supported(&self, sampling: &ember_core::stage::Sampling) -> bool {
        self.mtp_catalog.as_ref().is_none_or(|catalog| {
            catalog.supports_sampling(sampling, self.contracts.model.vocabulary)
        })
    }

    /// Whether one single request may enter the speculative arm decision.
    ///
    /// The catalog, the text-only rule, the catalog sampler's support for the
    /// resolved sampling words, the absence of a generation-logprob request,
    /// and the request's `ember_test.mtp: false` decide it before
    /// `mtp_speculation_arm` runs, so a request forced dense takes no probe and
    /// the boot's measured arm is not consulted for it. A package that declares
    /// audio never speculates a single request: the audio lane has no packed
    /// speculative launch. The text-only rule holds while the package has a
    /// dense decode graph; without one, the dense media ladder samples only the
    /// prefill's token, so an image request prefills on the media ladder and
    /// decodes speculatively (`run_mtp`'s `media`).
    ///
    /// `logprobs` is `true` when the request asks for generation logprobs. That
    /// request must run the dense ladder: its launches carry the logprob
    /// writer this boot's signed producer was proven for, while `run_mtp` has
    /// no logprob readback and the speculative tail is not covered by the
    /// proof.
    pub(super) fn mtp_request_eligible(
        &self,
        images: usize,
        logprobs: bool,
        test: TestControls,
        sampling: &ember_core::stage::Sampling,
    ) -> bool {
        self.mtp_catalog.is_some()
            && (images == 0 || !self.dense_decode)
            && !logprobs
            && self.contracts.model.audio.is_none()
            && !test.forces_dense()
            && self.mtp_sampling_supported(sampling)
    }

    /// Choose the decode arm for one MTP-eligible admission.
    ///
    /// The mask admits sidecars up to the boot limit. Above it the ordinary
    /// multi-lane arm is dense. A subsequent decode boundary uses the actual
    /// live count, not this admission count. When the plan names a prefill
    /// it carries the arm; otherwise use the installed leader tables.
    ///
    /// `slot` is the physical request slot being prefilled. A lane the current
    /// plan does not name is a new admission (a joiner): the prior plan cannot
    /// have priced its prefill, so the plan's tables decide it here instead of
    /// carrying a stale arm.
    pub(super) fn mtp_speculation_arm(
        &mut self,
        cohort: usize,
        slot: i64,
    ) -> (crate::mtp_serve::SpecArm, crate::mtp_serve::ArmReason) {
        use crate::mtp_serve::ArmReason;
        // A speculative-only package has no dense arm to pick. The fact is
        // the package's own, so every rank (planned or not) takes the same arm.
        if self.speculative_only() {
            return (
                crate::mtp_serve::SpecArm::Speculative,
                ArmReason::SpeculativeOnly,
            );
        }
        // A world without a step plan is the single-request path: it has no
        // rendezvous for an arm, so it takes the dense ladder on every rank
        // rather than letting each rank's local table pick a speculative
        // graph (and a different launch shape) for itself.
        if self.world && self.current_plan.is_none() {
            return (crate::mtp_serve::SpecArm::Dense, ArmReason::WorldUnplanned);
        }
        if let Some(plan) = self.current_plan.as_ref() {
            // This lane is part of the planned cohort and its prefill is the
            // one the plan priced (step 0 of a wave).
            if plan.arm_cohort == Some(cohort)
                && plan.launches_lane(slot)
                && self.planned_prefill_slots.contains(&slot)
            {
                if let Some(arm) = plan.arm {
                    return (arm, plan.arm_reason.unwrap_or(ArmReason::Planned));
                }
            }
            // A new admission or a different cohort. The plan installed the
            // leader's measured tables on every rank; derive the arm from those
            // copies, so no rank's local timing can choose a different graph.
            let Some(costs) = plan.costs.as_ref() else {
                return (crate::mtp_serve::SpecArm::Dense, ArmReason::NotEligible);
            };
            let acceptance = plan.acceptance.unwrap_or(self.mtp_acceptance);
            let Some((arm, reason)) = self.arm_from(costs, acceptance, cohort) else {
                return (crate::mtp_serve::SpecArm::Dense, ArmReason::NotEligible);
            };
            return (arm, reason);
        }
        let Some((mut arm, mut reason)) = self.arm_for(cohort) else {
            return (crate::mtp_serve::SpecArm::Dense, ArmReason::NotEligible);
        };
        if let Some(sample) = self
            .is_leader()
            .then(|| self.mtp_costs.take_probe(cohort, arm))
            .flatten()
        {
            arm = sample;
            reason = match sample {
                crate::mtp_serve::SpecArm::Speculative => ArmReason::ProbeSpeculative,
                crate::mtp_serve::SpecArm::Dense => ArmReason::ProbeDense,
            };
        }
        (arm, reason)
    }

    /// The page boundary an MTP ladder may snapshot for the cache.
    ///
    /// A fresh request advertises the same boundary the dense paths do: the
    /// session boundary under `--session-cache`, or the legacy whole-page span
    /// under `--prefix-cache`. A hit advertises that boundary only when it lies
    /// past its admitted prefix: the resume ladder then places its single
    /// checkpoint there, the lane's suffix prefill writes it, and
    /// `prefix_finish_hit_session` adopts that row. A suffix that leaves no new
    /// whole page asks for no snapshot, so an ordinary agent turn still restores
    /// without re-snapshotting.
    ///
    /// `0` means the ladder takes no snapshot. It is returned when reuse is
    /// off, the package declares no restore rung, or the request cannot name a
    /// boundary past its admitted prefix.
    ///
    /// `exact` is the request's exact-prefix policy ([`Self::prefix_exact`]).
    /// `Continue` replaces the whole rule: the turn's single checkpoint is the
    /// prompt's exact end, aligned or not, because the request's render
    /// evidence says the next turn reproduces every prompt token. The ladder
    /// then takes its snapshot at the prompt end - no split, no closing rung -
    /// and the finalizer stores that span.
    pub(super) fn mtp_store_boundary(
        &self,
        prompt_len: usize,
        session_boundary: usize,
        prefix_len: usize,
        exact: PrefixExact,
    ) -> usize {
        if !self.prefix_cache || !self.prefix_restore_graph_declared() {
            return 0;
        }
        let page = self.page_tokens.max(1);
        // The exact continue: one checkpoint, at the prompt's own end.
        if exact == PrefixExact::Continue && prompt_len > prefix_len {
            return prompt_len;
        }
        let usable = if self.session_cache {
            session_boundary.min(prompt_len.saturating_sub(1))
        } else {
            storable_span(true, false, false, prompt_len, self.page_tokens).unwrap_or(0)
        };
        let boundary = usable / page * page;
        // Only `--session-cache` adopts a hit's checkpoint (the extension moves
        // the row into the resident entry). The legacy `--prefix-cache` arm
        // stores fresh spans only, so a hit there asks for no snapshot.
        if boundary > prefix_len && (prefix_len == 0 || self.session_cache) {
            boundary
        } else if exact.full_hit()
            && prompt_len > prefix_len
            && (prompt_len.is_multiple_of(page) || exact.unaligned())
        {
            // `--exact-resume`: the turn leaves no new session page, but its
            // whole prompt ends on a page boundary. Checkpoint the prompt's
            // exact end so the next identical prompt restores it and samples
            // with the resume graph instead of prefilling its last page.
            prompt_len
        } else {
            0
        }
    }

    /// Whether a request whose whole prompt is a resident checkpoint may be
    /// served by `restore` + `resume` (`--exact-resume`).
    ///
    /// Off by default. It needs the session cache (the prompt-end entry is a
    /// chain child the next turn can still reuse as a prefix), the paged pool
    /// (the restored prefix pages are the entry's own ids), and both graphs.
    pub(crate) fn full_hit_allowed(&self) -> bool {
        self.exact_cache_facts().full_hit_allowed()
    }

    pub(crate) fn continue_allowed(&self) -> bool {
        self.exact_cache_facts().continue_allowed()
    }

    /// The exact-prefix policy for one request. `exact_end_ok` is the
    /// request's render evidence (`ChatInput::exact_end_ok`); a lookup passes
    /// `true`, because every entry a `Continue` boot stored is restorable by
    /// any reader of this boot, evidence or not.
    pub(crate) fn prefix_exact(&self, exact_end_ok: bool) -> PrefixExact {
        if exact_end_ok && self.continue_allowed() {
            PrefixExact::Continue
        } else if self.full_hit_allowed() {
            PrefixExact::Resume
        } else {
            PrefixExact::Off
        }
    }

    /// Whether an admitted turn checkpoints its exact prompt end: the
    /// request's render evidence (`ChatInput::exact_end_ok`), unless the turn
    /// is a new conversation whose session boundary is the shared harness
    /// head (`ChatInput::shared_head`) and its admission restored less than
    /// that head.
    pub(crate) fn keeps_exact_end(
        &self,
        exact_end_ok: bool,
        shared_head: bool,
        session_boundary: usize,
        prefix_len: usize,
    ) -> bool {
        exact_end_ok && !(shared_head && prefix_len < session_boundary)
    }

    /// The store boundary a single speculative request's prefill plans from.
    ///
    /// A request-level cache bypass takes the cacheless ladder even when the
    /// boot has both caches on: the speculative prefill stages no
    /// store-boundary snapshot, and the finalizer suppresses any store it
    /// could name anyway. A batch lane never carries the bypass; it is
    /// deferred to this path.
    pub(super) fn mtp_request_store_boundary(
        &self,
        prompt_len: usize,
        session_boundary: usize,
        prefix_len: usize,
        bypass_cache: bool,
        exact: PrefixExact,
    ) -> usize {
        if bypass_cache {
            0
        } else {
            self.mtp_store_boundary(prompt_len, session_boundary, prefix_len, exact)
        }
    }

    /// Whether the package declares a restore rung the prefix ladders need.
    ///
    /// Both the dense resume ladder and the publisher-resume ladder replace
    /// init with this graph. A package without one can still serve fresh
    /// requests; it just cannot restore a resident entry.
    pub(super) fn prefix_restore_graph_declared(&self) -> bool {
        self.contracts
            .model
            .graphs
            .iter()
            .any(|graph| graph.kind == crate::contract_stage::kind::RESTORE)
    }

    /// Whether this lane is served by captured speculative rounds inside the
    /// batch. A logprob lane is routed dense: its readback covers the dense
    /// launches and the speculative writer is not part of the package proof.
    /// Grammar lanes are refused with `--mtp` before admission. Both checks
    /// stay here so an unservable combination can never reach a wide
    /// speculative launch. A cached prefix is not a gate: `prepare_mtp_lane`
    /// restores its block base and prefills the suffix through the
    /// publisher-resume ladder. Reuse the sampling decision needed by the
    /// dense-tail gate before staging the prefill.
    pub(super) fn mtp_lane_eligible(&self, live: &Live, sampling_supported: bool) -> bool {
        mtp_lane_eligible_for(
            self.mtp_catalog.is_some(),
            live.gone,
            live.logprobs.is_some(),
            live.grammar.is_some(),
        ) && sampling_supported
    }
}
