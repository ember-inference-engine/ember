//! A serving lane's record/commit transaction and stop-aware text streaming.
use super::*;
/// One request's host transaction state. `host_stop` is intentionally separate
/// from `Lane::stop_strings`: HTTP stops are matched on decoded text, not on a
/// guessed standalone tokenisation. It still pins graph selection to width one.
#[derive(Clone, Debug)]
pub struct ServingLane {
    pub lane: Lane,
    pub limits: Limits,
    pub host_stop: bool,
    /// Rounds this lane was live for but left out of the packed mask. The
    /// cohort policy's decode-age term (`mtp_cohort`), reset by a committed
    /// round; it keeps a low-forecast lane from being pinned out forever.
    pub skipped: u32,
    /// A suppressed round set this lane to width one for its next round. The
    /// device declined a wide round without advancing the lane; the width-one
    /// graph carries the guaranteed target token and needs no verification
    /// state, so it is the documented recovery, `mtp.rs`'s
    /// `device_error_suppresses_the_round` recovery).
    pub force_width_one: bool,
    /// What the last committed round actually accepted. The adaptive policy
    /// reads this before the next round; a refused commit never changes it.
    pub acceptance: AcceptanceEstimate,
    /// The reference's `Forecasts.requests` profile: per-depth prefix survival
    /// from the device's `proposal_confidence` frame. A device-prefix package
    /// updates it every round; a package without that frame leaves it on the
    /// population prior. A refused commit leaves it untouched.
    pub forecast: AcceptanceProfile,
    /// The reference's `LiveRequest.acceptance` profile: per-depth survival
    /// from the completion record, using `completion_speculative_survival`
    /// when the package writes it and the binary accepted prefix otherwise.
    /// Host-allocated prefixes are ranked from this curve.
    pub survival: AcceptanceProfile,
}

impl ServingLane {
    /// Admit from the last real prefill/snapshot record. The draft-cache lag is
    /// derived from that record's own consumed/cursor pair and then checked on
    /// every round; it is not guessed from the model family.
    #[allow(clippy::too_many_arguments)]
    pub fn from_admission_record(
        record: &Record,
        generation: i64,
        prompt_tokens: usize,
        first_token: u32,
        max_new_tokens: usize,
        context_tokens: usize,
        eos_ids: Vec<u32>,
        eos: EosPolicy,
        vocab: u32,
        host_stop: bool,
        grammar: bool,
    ) -> Result<Self> {
        let lag_tokens = Self::admission_lag(record, generation, prompt_tokens)?;
        if first_token >= vocab {
            bail!("admission token {first_token} is outside the {vocab}-entry vocabulary");
        }
        let limits = Limits {
            max_new_tokens,
            context_tokens,
            eos_ids,
            eos,
            lag_tokens,
            vocab,
        };
        let mut lane = Lane::admit(generation, prompt_tokens, first_token, &limits);
        lane.last_sequence = Some(record.sequence);
        lane.grammar = grammar;
        let first_suppressed = limits.eos_ids.contains(&first_token) && limits.eos.suppresses(0);
        if lane.end.is_none() && record.status == 2 && !first_suppressed {
            lane.end = Some(mtp::End::Device);
        }
        Ok(Self {
            lane,
            limits,
            host_stop,
            skipped: 0,
            force_width_one: false,
            acceptance: AcceptanceEstimate::default(),
            forecast: AcceptanceProfile::default(),
            survival: AcceptanceProfile::default(),
        })
    }

    /// The draft-cache lag the admission record of request `generation` over
    /// a `prompt_tokens` prompt carries, or why `record` is not that
    /// admission.
    pub fn admission_lag(
        record: &Record,
        generation: i64,
        prompt_tokens: usize,
    ) -> Result<Option<usize>> {
        if record.generation != generation {
            bail!(
                "admission record generation {} != request generation {generation}",
                record.generation
            );
        }
        if record.sequence <= 0 {
            bail!(
                "admission submission sequence {} is not positive",
                record.sequence
            );
        }
        if record.status == 0 || record.status == 3 || record.error != 0 {
            bail!(
                "admission did not complete: status {} error {}",
                record.status,
                record.error
            );
        }
        if record.consumed != prompt_tokens as i64 || record.generated != 1 {
            bail!(
                "admission counters consumed={} generated={} do not match prompt={} generated=1",
                record.consumed,
                record.generated,
                prompt_tokens
            );
        }
        Ok(match record.draft_cursor {
            -1 => None,
            cursor if cursor >= 0 && cursor <= record.consumed => {
                Some((record.consumed - cursor) as usize)
            }
            cursor => bail!(
                "admission draft cursor {cursor} is outside 0..={} and is not -1",
                record.consumed
            ),
        })
    }

    pub fn width_one(&self) -> bool {
        self.force_width_one || self.host_stop || self.lane.grammar
    }

    /// Whether a round can still be staged for this lane: a pending token,
    /// budget left, and a context slot free. This is the predicate
    /// [`SpeculativeCatalog::plan_inner`] refuses a live lane on, and the one
    /// a successor reads before planning from its predecessor's ceiling view
    /// — that view legitimately spends a request's last budget token (or its
    /// last context slot), and a spent premise is the request's end, not a
    /// wave fault.
    pub fn has_legal_transition(&self) -> bool {
        self.lane.pending.is_some()
            && self.lane.remaining(&self.limits) > 0
            && self.limits.context_tokens > self.lane.consumed
    }

    /// The `admission_eos_count` this lane's launch stages.
    ///
    /// `0` when the request policy makes a stop id ordinary (`ignore_eos` or
    /// `min_tokens`), the declared count otherwise. With the stop ids active
    /// the graph clips the verification vector at a pending stop and answers
    /// `status 2, emitted 0`; the official runtime's spelling of `ignore_eos`
    /// is this same zero count (`helios/src/model/packing.rs:670`). The
    /// admission launch writes it into the request state; the speculative
    /// graphs bind no `EosCount` input of their own.
    #[must_use]
    pub fn device_eos_count(&self) -> usize {
        mtp::device_eos_count(&self.limits)
    }

    /// Seed this lane's forecast from the boot's population prior when it has
    /// no round of its own yet. A request admitted later starts from the
    /// prior the completed confidence frames taught, observed at the request's
    /// current generated count, as `Forecast::new` does
    /// (`helios/src/scheduler/rounds.rs:18-22`).
    pub fn seed_forecast(&mut self, prior: &[f32], generated: u32) {
        if self.forecast.rounds() == 0 {
            self.forecast = AcceptanceProfile::from_prior_at(prior, generated);
        }
    }

    /// Observe one committed round's device `proposal_confidence` frame.
    /// `generated` is the count before the round
    /// (`rounds.rs:213`).
    pub fn observe_confidence(&mut self, confidence: &[f32], planned: usize, generated: u32) {
        self.forecast
            .observe_confidence(confidence, planned, generated);
    }

    /// Observe one committed round's completion record and optional survival
    /// row. This updates the host-prefix profile; it never changes the
    /// confidence forecast.
    pub fn observe_round(
        &mut self,
        offered: usize,
        accepted: usize,
        rejected: bool,
        generated: u32,
        survival: Option<&[f32]>,
    ) {
        self.survival
            .observe_round(offered, accepted, rejected, generated, survival);
    }

    /// Commit without a grammar. A grammar-marked lane refuses this entry
    /// point rather than running with uncertain completion state.
    pub fn commit(
        &mut self,
        graph: &SpecGraph,
        planned: usize,
        record: &Record,
        pending_word: i64,
    ) -> Result<CommitOutcome> {
        if self.lane.grammar {
            bail!("a grammar lane cannot commit without its grammar state");
        }
        self.commit_with_grammar(graph, planned, record, pending_word, None)
    }

    /// Commit, then advance grammar only over tokens that actually published.
    /// The lane itself is cloned until every grammar step succeeds, so a record
    /// or grammar refusal cannot partially advance host state or a snapshot.
    pub fn commit_with_grammar(
        &mut self,
        graph: &SpecGraph,
        planned: usize,
        record: &Record,
        pending_word: i64,
        mut grammar: Option<&mut dyn FnMut(u32) -> Result<GrammarStep>>,
    ) -> Result<CommitOutcome> {
        if grammar.is_some() != self.lane.grammar {
            bail!("grammar state presence does not match the lane's grammar flag");
        }
        let mut next = self.lane.clone();
        let mut publish = mtp::commit_round(
            &mut next,
            &self.limits,
            graph,
            planned,
            record,
            pending_word,
        )
        .map_err(anyhow::Error::new)
        .with_context(|| format!("refusing speculative round {}", record.sequence))?;
        let published = publish.published.clone();
        for (index, token) in published.iter().copied().enumerate() {
            if let Some(callback) = grammar.as_deref_mut() {
                match callback(token)? {
                    GrammarStep::Tokens(mask) => {
                        if mask.iter().all(|word| *word == 0) {
                            bail!("grammar returned an all-zero Tokens row instead of Complete");
                        }
                    }
                    GrammarStep::Complete => {
                        if index + 1 != published.len() {
                            bail!("grammar completed before the end of a committed publication");
                        }
                        next.note_grammar_complete();
                    }
                }
            }
        }
        publish.end = next.end;
        self.acceptance.observe(publish.offered, publish.accepted);
        self.lane = next;
        let round_tokens = published.len();
        Ok(CommitOutcome {
            width: record.width,
            publish,
            snapshot_point: self.lane.snapshot_point(),
            published_tokens: self.lane.text.len(),
            round_tokens,
        })
    }
}

/// The only round result serving may publish or account. Rejected/offered ids
/// remain in the device record and never become a text/logprob/snapshot event.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CommitOutcome {
    /// Declared graph width of the completion row this round read (`record.width`).
    /// The batched `[mtp] round=` trace reports it, so a C32 wave proves the
    /// declared width without decoding a second layout.
    pub width: usize,
    pub publish: Publish,
    pub snapshot_point: usize,
    /// The lane's whole committed text length. This is cumulative and is not a
    /// per-round token count; the round trace must use [`Self::round_tokens`].
    pub published_tokens: usize,
    /// Tokens this round published. The round-rate trace and the measured
    /// dense-versus-speculative policy both price one round, not a context.
    pub round_tokens: usize,
}

/// Text safe to put on an SSE wire now. A suffix that is a proper prefix of a
/// stop string stays buffered across rounds; a complete match cuts the stream.
/// At finalisation an unmatched suffix flushes. Matching is on UTF-8 text and
/// every returned index is a character boundary.
pub fn streamable_text<'a>(text: &'a str, stops: &[String], finalizing: bool) -> &'a str {
    if let Some(cut) = stops
        .iter()
        .filter(|stop| !stop.is_empty())
        .filter_map(|stop| text.find(stop))
        .min()
    {
        return &text[..cut];
    }
    if finalizing || stops.iter().all(String::is_empty) {
        return text;
    }
    let mut safe = text.len();
    for at in text
        .char_indices()
        .map(|(index, _)| index)
        .chain(std::iter::once(text.len()))
    {
        let suffix = &text[at..];
        if suffix.is_empty() {
            continue;
        }
        if stops
            .iter()
            .any(|stop| !stop.is_empty() && suffix.len() < stop.len() && stop.starts_with(suffix))
        {
            safe = safe.min(at);
        }
    }
    &text[..safe]
}
