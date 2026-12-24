//! A serving lane's record/commit transaction and stop-aware text streaming.
use super::*;
/// One request's host transaction state. `host_stop` is intentionally separate
/// from `Lane::stop_strings`: HTTP stops are matched incrementally on decoded
/// text across multi-token bursts, so the lane speculates at full width and
/// uses two-frame pipelining.
#[derive(Clone, Debug)]
pub struct ServingLane {
    pub lane: Lane,
    pub limits: Limits,
    pub host_stop: bool,
    /// Whether an incremental host-stop scan ended this lane mid-burst.
    pub host_stopped: bool,
    /// Rounds this lane was live for but left out of the packed mask. The
    /// cohort policy's decode-age term (`mtp_cohort`), reset by a committed
    /// round; it keeps a low-forecast lane from being pinned out forever.
    pub skipped: u32,
    /// A suppressed round set this lane to width one for its next round. The
    /// device declined a wide round without advancing the lane; the width-one
    /// graph carries the guaranteed target token and needs no verification
    /// state, so it is the documented recovery (`docs/440`, `mtp.rs`'s
    /// `device_error_suppresses_the_round` recovery).
    pub force_width_one: bool,
    /// At least one committed speculative round has advanced this sidecar, so
    /// a profile `ledger_end` may key to `(lane.generation, lane.last_sequence)`
    /// and a matching committed row exists. Admission alone does not set it.
    pub(crate) ledger_committed: bool,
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

/// Grammar callback result after the packed mask has been checked for
/// non-zero words, avoiding an owned copy of the full mask row per token.
enum GrammarAdvance {
    Complete,
    Tokens { nonzero: bool },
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
            host_stopped: false,
            skipped: 0,
            force_width_one: false,
            ledger_committed: false,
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
                "admission did not complete: status {} {}",
                record.status,
                ember_core::completion::format_record_error(record.error)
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

    /// The lane verifies one input per round: a grammar or the
    /// suppressed-retry pin. A host-stop lane speculates wide and truncates any
    /// burst at the first matching stop boundary.
    pub fn width_one(&self) -> bool {
        self.force_width_one || self.lane.grammar
    }

    /// The lane's one-input round must launch on a width-one graph. A grammar
    /// has no draft-row mask (`ember_core::mtp::lane_ceiling`) and a
    /// suppressed retry needs the graph that carries no verification state
    /// (`docs/440`).
    pub fn width_one_graph(&self) -> bool {
        self.force_width_one || self.lane.grammar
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

    /// Clone this serving lane while moving `lane.text`, `lane.stop_strings`
    /// and `limits.eos_ids` out so a speculative group wave does not
    /// heap-allocate `O(T)` published tokens, stop-string token sequences or
    /// per-lane EOS token lists on every round (none of their payloads are read
    /// while the wave is in flight). Pair with [`Self::restore_moved_text`] on
    /// any early error path before write-back.
    #[cfg(test)]
    pub(crate) fn clone_moving_text(&mut self) -> Self {
        self.clone_moving_for_wave(true)
    }

    /// [`Self::clone_moving_text`] with control over whether `self` retains a
    /// non-empty stop-string presence sentinel for in-flight planning/ledger
    /// snapshots. When neither a window plan nor the planner ledger will
    /// inspect `self` during the launch, passing `false` avoids even that
    /// sentinel allocation.
    pub(crate) fn clone_moving_for_wave(&mut self, preserve_stop_presence: bool) -> Self {
        let eos_ids = std::mem::take(&mut self.limits.eos_ids);
        let stop_strings = std::mem::take(&mut self.lane.stop_strings);
        let mut lane = self.lane.clone_moving_text();
        if preserve_stop_presence && stop_strings.iter().any(|s| !s.is_empty()) {
            self.lane.stop_strings = vec![vec![0]];
        }
        lane.stop_strings = stop_strings;
        let limits = Limits {
            max_new_tokens: self.limits.max_new_tokens,
            context_tokens: self.limits.context_tokens,
            eos_ids,
            eos: self.limits.eos,
            lag_tokens: self.limits.lag_tokens,
            vocab: self.limits.vocab,
        };
        Self {
            lane,
            limits,
            host_stop: self.host_stop,
            host_stopped: self.host_stopped,
            skipped: self.skipped,
            force_width_one: self.force_width_one,
            ledger_committed: self.ledger_committed,
            acceptance: self.acceptance,
            forecast: self.forecast.clone(),
            survival: self.survival.clone(),
        }
    }

    /// Restore `lane.text`, `lane.stop_strings` and `limits.eos_ids` moved out
    /// by [`Self::clone_moving_text`] / [`Self::clone_moving_for_wave`].
    pub(crate) fn restore_moved_text(&mut self, from: &mut Self) {
        self.lane.restore_moved_text(&mut from.lane);
        self.lane.stop_strings = std::mem::take(&mut from.lane.stop_strings);
        self.limits.eos_ids = std::mem::take(&mut from.limits.eos_ids);
    }

    /// Clone only the planning-visible fields of this lane without copying
    /// `lane.text` (`O(T)` published tokens), stop-string payloads, or EOS id
    /// lists. Selectors and planner-ledger snapshots read only counters,
    /// presence bits, limits and acceptance curves (`ServingLaneSnapshot::of`).
    pub(crate) fn clone_for_planning(&self) -> Self {
        let has_stop_strings = self.lane.stop_strings.iter().any(|s| !s.is_empty());
        Self {
            lane: Lane::from_planning_state(
                self.lane.generation,
                self.lane.prompt_tokens,
                self.lane.consumed,
                self.lane.generated,
                self.lane.usage,
                self.lane.pending,
                self.lane.end,
                self.lane.grammar,
                if has_stop_strings {
                    vec![vec![0]]
                } else {
                    Vec::new()
                },
                self.lane.last_sequence,
            ),
            limits: Limits {
                max_new_tokens: self.limits.max_new_tokens,
                context_tokens: self.limits.context_tokens,
                eos_ids: Vec::new(),
                eos: self.limits.eos,
                lag_tokens: self.limits.lag_tokens,
                vocab: self.limits.vocab,
            },
            host_stop: self.host_stop,
            host_stopped: self.host_stopped,
            skipped: self.skipped,
            force_width_one: self.force_width_one,
            ledger_committed: self.ledger_committed,
            acceptance: self.acceptance,
            forecast: self.forecast.clone(),
            survival: self.survival.clone(),
        }
    }

    /// Commit without a grammar, returning the typed core [`mtp::RoundFault`]
    /// directly without boxing through `anyhow::Error`.
    pub(crate) fn commit_plain_typed(
        &mut self,
        graph: &SpecGraph,
        planned: usize,
        record: &Record,
        pending_word: i64,
    ) -> std::result::Result<CommitOutcome, mtp::RoundFault> {
        debug_assert!(!self.lane.grammar);
        let mut publish = mtp::commit_round(
            &mut self.lane,
            &self.limits,
            graph,
            planned,
            record,
            pending_word,
        )?;
        if self.lane.end == Some(mtp::End::Grammar) {
            publish.cause = mtp::CommitCause::Grammar;
        }
        publish.end = publish.cause.end();
        self.acceptance.observe(publish.offered, publish.accepted);
        self.ledger_committed = true;
        let round_tokens = publish.published.len();
        Ok(CommitOutcome {
            width: record.width,
            publish,
            snapshot_point: self.lane.snapshot_point(),
            published_tokens: self.lane.text.len(),
            round_tokens,
        })
    }

    /// Commit a grammar-constrained lane in a single core transaction,
    /// validating the staged grammar steps against the exact published tokens
    /// before finalizing.
    ///
    /// When `stop_strings` is empty, runs in place and rolls back in `O(1)` if
    /// `validate` refuses, eliminating both the `O(T)` `Lane::text` probe clone
    /// and a second `mtp::commit_round` pass.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn commit_validated_grammar_steps<E>(
        &mut self,
        graph: &SpecGraph,
        planned: usize,
        record: &Record,
        pending_word: i64,
        completes_grammar: bool,
        validate: impl FnOnce(&[u32]) -> std::result::Result<(), E>,
        map_round_fault: impl FnOnce(mtp::RoundFault) -> E,
    ) -> std::result::Result<CommitOutcome, E> {
        debug_assert!(self.lane.grammar);
        let needs_clone = !self.lane.stop_strings.is_empty();
        let saved = (!needs_clone).then_some((
            self.lane.text.len(),
            self.lane.consumed,
            self.lane.generated,
            self.lane.usage,
            self.lane.pending,
            self.lane.last_sequence,
            self.lane.end,
        ));
        let mut cloned = needs_clone.then(|| self.lane.clone());
        let candidate = cloned.as_mut().unwrap_or(&mut self.lane);
        let mut publish = mtp::commit_round(
            candidate,
            &self.limits,
            graph,
            planned,
            record,
            pending_word,
        )
        .map_err(map_round_fault)?;
        if let Err(err) = validate(&publish.published) {
            if let Some((text_len, consumed, generated, usage, pending, last_sequence, end)) = saved
            {
                candidate.text.truncate(text_len);
                candidate.consumed = consumed;
                candidate.generated = generated;
                candidate.usage = usage;
                candidate.pending = pending;
                candidate.last_sequence = last_sequence;
                candidate.end = end;
            }
            return Err(err);
        }
        if completes_grammar && !publish.published.is_empty() {
            candidate.note_grammar_complete();
        }
        if candidate.end == Some(mtp::End::Grammar) {
            publish.cause = mtp::CommitCause::Grammar;
        }
        publish.end = publish.cause.end();
        self.acceptance.observe(publish.offered, publish.accepted);
        if let Some(next) = cloned {
            self.lane = next;
        }
        self.ledger_committed = true;
        let round_tokens = publish.published.len();
        Ok(CommitOutcome {
            width: record.width,
            publish,
            snapshot_point: self.lane.snapshot_point(),
            published_tokens: self.lane.text.len(),
            round_tokens,
        })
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
        self.commit_plain_typed(graph, planned, record, pending_word)
            .map_err(anyhow::Error::new)
            .with_context(|| format!("refusing speculative round {}", record.sequence))
    }

    /// Commit, then advance grammar only over tokens that actually published.
    /// A grammar lane is cloned until every grammar step succeeds, so a record
    /// or grammar refusal cannot partially advance host state or a snapshot.
    /// A lane with no grammar commits the live state in place: the core
    /// transaction's rollback contract covers every fallible validation, and
    /// no callback can fail after it returns.
    fn commit_with_grammar_advance(
        &mut self,
        graph: &SpecGraph,
        planned: usize,
        record: &Record,
        pending_word: i64,
        grammar: Option<&mut dyn FnMut(u32) -> Result<GrammarAdvance>>,
    ) -> Result<CommitOutcome> {
        if grammar.is_some() != self.lane.grammar {
            bail!("grammar state presence does not match the lane's grammar flag");
        }
        // No callback can fail after `commit_round` returns, and
        // `commit_round` documents that on `Err` the lane is untouched. When
        // `stop_strings` is empty, `commit_round` only appends to `lane.text`
        // and updates scalar counters, so even a grammar lane can commit in
        // place and roll back in `O(1)` (`text.truncate` + restoring the six
        // scalar fields) if the grammar callback refuses — avoiding an `O(T)`
        // deep clone of `lane.text` on every token. Only the combined
        // grammar + `stop_strings` case (where stop truncation can shorten
        // `lane.text`) falls back to cloning `self.lane`.
        let needs_clone = grammar.is_some() && !self.lane.stop_strings.is_empty();
        let saved = (grammar.is_some() && !needs_clone).then_some((
            self.lane.text.len(),
            self.lane.consumed,
            self.lane.generated,
            self.lane.usage,
            self.lane.pending,
            self.lane.last_sequence,
            self.lane.end,
        ));
        let mut cloned = needs_clone.then(|| self.lane.clone());
        let candidate = cloned.as_mut().unwrap_or(&mut self.lane);
        let mut publish = mtp::commit_round(
            candidate,
            &self.limits,
            graph,
            planned,
            record,
            pending_word,
        )
        .map_err(anyhow::Error::new)
        .with_context(|| format!("refusing speculative round {}", record.sequence))?;
        if let Some(callback) = grammar {
            let advance: Result<()> = (|| {
                for (index, token) in publish.published.iter().copied().enumerate() {
                    match callback(token)? {
                        GrammarAdvance::Tokens { nonzero } => {
                            if !nonzero {
                                bail!(
                                    "grammar returned an all-zero Tokens row instead of Complete"
                                );
                            }
                        }
                        GrammarAdvance::Complete => {
                            if index + 1 != publish.published.len() {
                                bail!(
                                    "grammar completed before the end of a committed publication"
                                );
                            }
                            candidate.note_grammar_complete();
                        }
                    }
                }
                Ok(())
            })();
            if let Err(err) = advance {
                if let Some((text_len, consumed, generated, usage, pending, last_sequence, end)) =
                    saved
                {
                    candidate.text.truncate(text_len);
                    candidate.consumed = consumed;
                    candidate.generated = generated;
                    candidate.usage = usage;
                    candidate.pending = pending;
                    candidate.last_sequence = last_sequence;
                    candidate.end = end;
                }
                return Err(err);
            }
        }
        if candidate.end == Some(mtp::End::Grammar) {
            publish.cause = mtp::CommitCause::Grammar;
        }
        publish.end = publish.cause.end();
        self.acceptance.observe(publish.offered, publish.accepted);
        if let Some(next) = cloned {
            self.lane = next;
        }
        self.ledger_committed = true;
        let round_tokens = publish.published.len();
        Ok(CommitOutcome {
            width: record.width,
            publish,
            snapshot_point: self.lane.snapshot_point(),
            published_tokens: self.lane.text.len(),
            round_tokens,
        })
    }

    /// Commit, then advance grammar only over tokens that actually published.
    /// A grammar lane is cloned until every grammar step succeeds, so a record
    /// or grammar refusal cannot partially advance host state or a snapshot.
    /// A lane with no grammar commits the live state in place: the core
    /// transaction's rollback contract covers every fallible validation, and
    /// no callback can fail after it returns.
    pub fn commit_with_grammar(
        &mut self,
        graph: &SpecGraph,
        planned: usize,
        record: &Record,
        pending_word: i64,
        grammar: Option<&mut dyn FnMut(u32) -> Result<GrammarStep>>,
    ) -> Result<CommitOutcome> {
        let mut adapted = grammar.map(|callback| {
            move |token: u32| -> Result<GrammarAdvance> {
                match callback(token)? {
                    GrammarStep::Tokens(mask) => Ok(GrammarAdvance::Tokens {
                        nonzero: mask.iter().any(|word| *word != 0),
                    }),
                    GrammarStep::Complete => Ok(GrammarAdvance::Complete),
                }
            }
        });
        let grammar_advance: Option<&mut dyn FnMut(u32) -> Result<GrammarAdvance>> = adapted
            .as_mut()
            .map(|callback| -> &mut dyn FnMut(u32) -> Result<GrammarAdvance> { callback });
        self.commit_with_grammar_advance(graph, planned, record, pending_word, grammar_advance)
    }

    /// Narrow-round grammar advance without materializing an owned mask row:
    /// `Ok(true)` means the grammar completed, and `Ok(false)` means it
    /// returned a Tokens step whose mask the caller already checked non-zero.
    pub(crate) fn commit_with_grammar_flag(
        &mut self,
        graph: &SpecGraph,
        planned: usize,
        record: &Record,
        pending_word: i64,
        grammar: Option<&mut dyn FnMut(u32) -> Result<bool>>,
    ) -> Result<CommitOutcome> {
        let mut adapted = grammar.map(|callback| {
            move |token: u32| -> Result<GrammarAdvance> {
                Ok(if callback(token)? {
                    GrammarAdvance::Complete
                } else {
                    GrammarAdvance::Tokens { nonzero: true }
                })
            }
        });
        let grammar_advance: Option<&mut dyn FnMut(u32) -> Result<GrammarAdvance>> = adapted
            .as_mut()
            .map(|callback| -> &mut dyn FnMut(u32) -> Result<GrammarAdvance> { callback });
        self.commit_with_grammar_advance(graph, planned, record, pending_word, grammar_advance)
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

impl CommitOutcome {
    /// Confidence is sampled before generation. Suppressed EOS and truncated
    /// tails advance the device counter even when they publish no content.
    pub(crate) fn generated_before(&self, generated_after: usize) -> u32 {
        u32::try_from(generated_after.saturating_sub(self.publish.device_emitted))
            .unwrap_or(u32::MAX)
    }
}

/// Text safe to put on an SSE wire now. A suffix that is a proper prefix of a
/// stop string stays buffered across rounds; a complete match cuts the stream.
/// At finalisation an unmatched suffix flushes. Matching is on UTF-8 text and
/// every returned index is a character boundary.
#[cfg(test)]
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

/// Serializable form of one selection input lane.
///
/// The selector's exact lane input, without any user token material.
///
/// The planner reads counters, terminal/pending **presence**, grammar/stop
/// **presence**, limits and both acceptance profiles. Text, stop strings,
/// pending/eos token ids and output text never enter this record: a replay
/// needs none of them, and they must never reach disk. [`Self::to_lane`]
/// reconstructs a lane whose every selection predicate evaluates as the
/// recorded one did, with placeholder token ids that no selector reads.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub(crate) struct ServingLaneSnapshot {
    pub(crate) lane: LaneSnapshot,
    pub(crate) limits: LimitsSnapshot,
    pub(crate) host_stop: bool,
    #[serde(default)]
    pub(crate) host_stopped: bool,
    pub(crate) skipped: u32,
    pub(crate) force_width_one: bool,
    pub(crate) acceptance: super::AcceptanceEstimateSnapshot,
    pub(crate) forecast: super::AcceptanceProfileSnapshot,
    pub(crate) survival: super::AcceptanceProfileSnapshot,
}

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub(crate) struct LaneSnapshot {
    pub(crate) generation: i64,
    pub(crate) consumed: usize,
    pub(crate) generated: usize,
    pub(crate) pending: bool,
    pub(crate) finished: bool,
    pub(crate) grammar: bool,
    pub(crate) stop_strings: bool,
}

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub(crate) struct LimitsSnapshot {
    pub(crate) max_new_tokens: usize,
    pub(crate) context_tokens: usize,
}

impl ServingLaneSnapshot {
    /// Stream the exact [`ServingLaneSnapshot`] JSON directly from `lane` into
    /// `out` with zero intermediate `Vec<PrefixEstimateSnapshot>` allocations.
    pub(crate) fn write_json<W: std::io::Write + ?Sized>(
        lane: &ServingLane,
        out: &mut W,
    ) -> std::io::Result<()> {
        use crate::planner_ledger::json_wire::{write_bool, write_i64, write_u32, write_usize};
        out.write_all(b"{\"lane\":{\"generation\":")?;
        write_i64(out, lane.lane.generation)?;
        out.write_all(b",\"consumed\":")?;
        write_usize(out, lane.lane.consumed)?;
        out.write_all(b",\"generated\":")?;
        write_usize(out, lane.lane.generated)?;
        out.write_all(b",\"pending\":")?;
        write_bool(out, lane.lane.pending.is_some())?;
        out.write_all(b",\"finished\":")?;
        write_bool(out, lane.lane.is_finished())?;
        out.write_all(b",\"grammar\":")?;
        write_bool(out, lane.lane.grammar)?;
        out.write_all(b",\"stop_strings\":")?;
        write_bool(
            out,
            lane.lane.stop_strings.iter().any(|stop| !stop.is_empty()),
        )?;
        out.write_all(b"},\"limits\":{\"max_new_tokens\":")?;
        write_usize(out, lane.limits.max_new_tokens)?;
        out.write_all(b",\"context_tokens\":")?;
        write_usize(out, lane.limits.context_tokens)?;
        out.write_all(b"},\"host_stop\":")?;
        write_bool(out, lane.host_stop)?;
        out.write_all(b",\"host_stopped\":")?;
        write_bool(out, lane.host_stopped)?;
        out.write_all(b",\"skipped\":")?;
        write_u32(out, lane.skipped)?;
        out.write_all(b",\"force_width_one\":")?;
        write_bool(out, lane.force_width_one)?;
        out.write_all(b",\"acceptance\":{\"offered\":")?;
        write_u32(out, lane.acceptance.offered)?;
        out.write_all(b",\"accepted\":")?;
        write_u32(out, lane.acceptance.accepted)?;
        out.write_all(b",\"prior\":")?;
        write_bool(out, lane.acceptance.prior)?;
        out.write_all(b"},\"forecast\":")?;
        lane.forecast.write_snapshot_json(out)?;
        out.write_all(b",\"survival\":")?;
        lane.survival.write_snapshot_json(out)?;
        out.write_all(b"}")
    }

    pub(crate) fn of(lane: &ServingLane) -> Self {
        Self {
            lane: LaneSnapshot {
                generation: lane.lane.generation,
                consumed: lane.lane.consumed,
                generated: lane.lane.generated,
                pending: lane.lane.pending.is_some(),
                finished: lane.lane.is_finished(),
                grammar: lane.lane.grammar,
                stop_strings: lane.lane.stop_strings.iter().any(|stop| !stop.is_empty()),
            },
            limits: LimitsSnapshot {
                max_new_tokens: lane.limits.max_new_tokens,
                context_tokens: lane.limits.context_tokens,
            },
            host_stop: lane.host_stop,
            host_stopped: lane.host_stopped,
            skipped: lane.skipped,
            force_width_one: lane.force_width_one,
            acceptance: super::AcceptanceEstimateSnapshot::of(&lane.acceptance),
            forecast: lane.forecast.snapshot(),
            survival: lane.survival.snapshot(),
        }
    }

    pub(crate) fn to_lane(&self) -> ServingLane {
        ServingLane {
            // Placeholders for fields no selector reads. `lane_ceiling`
            // and `has_legal_transition` read only the presence bits,
            // counters and limits restored below.
            lane: Lane::from_planning_state(
                self.lane.generation,
                0,
                self.lane.consumed,
                self.lane.generated,
                self.lane.generated,
                self.lane.pending.then_some(0),
                self.lane.finished.then_some(mtp::End::Device),
                self.lane.grammar,
                if self.lane.stop_strings {
                    vec![vec![0]]
                } else {
                    Vec::new()
                },
                None,
            ),
            limits: Limits {
                max_new_tokens: self.limits.max_new_tokens,
                context_tokens: self.limits.context_tokens,
                eos_ids: Vec::new(),
                eos: EosPolicy::new(false, 0),
                lag_tokens: None,
                vocab: 1,
            },
            host_stop: self.host_stop,
            host_stopped: self.host_stopped,
            skipped: self.skipped,
            force_width_one: self.force_width_one,
            ledger_committed: false,
            acceptance: self.acceptance.to_estimate(),
            forecast: super::AcceptanceProfile::from_snapshot(&self.forecast),
            survival: super::AcceptanceProfile::from_snapshot(&self.survival),
        }
    }
}

#[cfg(test)]
mod rollback_and_clone_tests {
    use super::*;

    fn sample_lane(grammar: bool, stop_strings: Vec<Vec<u32>>) -> (ServingLane, Record, SpecGraph) {
        let graph = SpecGraph::from_name("speculative1x1").unwrap();
        let admission = Record {
            generation: 7,
            sequence: 1,
            consumed: 10,
            generated: 1,
            sampled: 100,
            status: 1,
            error: 0,
            emitted: 1,
            offered: 0,
            accepted: 0,
            copy_mask: 0,
            draft_cursor: -1,
            width: 1,
            tokens: vec![100, -1, -1, -1, -1, -1, -1, -1],
        };
        let mut lane = ServingLane::from_admission_record(
            &admission,
            7,
            10,
            100,
            128,
            256,
            vec![2],
            EosPolicy::default(),
            1000,
            false,
            grammar,
        )
        .unwrap();
        lane.lane.stop_strings = stop_strings;
        let round = Record {
            generation: 7,
            sequence: 2,
            consumed: 11,
            generated: 2,
            sampled: 101,
            status: 1,
            error: 0,
            emitted: 1,
            offered: 0,
            accepted: 0,
            copy_mask: 0,
            draft_cursor: -1,
            width: 1,
            tokens: vec![101, -1, -1, -1, -1, -1, -1, -1],
        };
        (lane, round, graph)
    }

    #[test]
    fn grammar_in_place_rollback_restores_exact_lane_state() {
        for stops in [Vec::new(), vec![vec![998, 999]]] {
            let (mut lane, round, graph) = sample_lane(true, stops);
            let before = lane.lane.clone();

            // Callback error must leave lane untouched.
            let mut err_cb =
                |_tok: u32| -> Result<GrammarStep> { bail!("synthetic grammar error") };
            assert!(lane
                .commit_with_grammar(&graph, 1, &round, -1, Some(&mut err_cb))
                .is_err());
            assert_eq!(lane.lane, before);
            assert!(!lane.ledger_committed);

            // All-zero mask row must also roll back cleanly.
            let mut zero_cb = |_tok: u32| Ok(GrammarStep::Tokens(vec![0, 0]));
            assert!(lane
                .commit_with_grammar(&graph, 1, &round, -1, Some(&mut zero_cb))
                .is_err());
            assert_eq!(lane.lane, before);
            assert!(!lane.ledger_committed);
        }
    }

    #[test]
    fn grammar_flag_commit_matches_grammar_step_without_mask_copy() {
        for complete in [false, true] {
            let (mut fast, round, graph) = sample_lane(true, Vec::new());
            let (mut reference, _, _) = sample_lane(true, Vec::new());

            let mut flag_cb = |_tok: u32| -> Result<bool> { Ok(complete) };
            let got = fast
                .commit_with_grammar_flag(&graph, 1, &round, -1, Some(&mut flag_cb))
                .expect("flag grammar commit");

            let mut step_cb = |_tok: u32| -> Result<GrammarStep> {
                Ok(if complete {
                    GrammarStep::Complete
                } else {
                    GrammarStep::Tokens(vec![u32::MAX])
                })
            };
            let want = reference
                .commit_with_grammar(&graph, 1, &round, -1, Some(&mut step_cb))
                .expect("grammar step commit");

            assert_eq!(got, want);
            assert_eq!(fast.lane, reference.lane);
            assert_eq!(fast.ledger_committed, reference.ledger_committed);
        }
    }

    #[test]
    fn move_and_planning_clones_preserve_invariants() {
        let (mut lane, _, _) = sample_lane(false, vec![vec![50, 51]]);
        lane.lane.text = vec![10, 20, 30, 40];
        let snap_full = serde_json::to_string(&ServingLaneSnapshot::of(&lane)).unwrap();
        let planned = lane.clone_for_planning();
        assert!(planned.lane.text.is_empty());
        assert_eq!(
            serde_json::to_string(&ServingLaneSnapshot::of(&planned)).unwrap(),
            snap_full
        );

        let text_ptr = lane.lane.text.as_ptr();
        let eos_ptr = lane.limits.eos_ids.as_ptr();
        let stops_ptr = lane.lane.stop_strings.as_ptr();
        let eos_orig = lane.limits.eos_ids.clone();
        let stops_orig = lane.lane.stop_strings.clone();
        let mut moved = lane.clone_moving_text();
        assert!(lane.lane.text.is_empty());
        assert!(lane.limits.eos_ids.is_empty());
        assert_eq!(
            serde_json::to_string(&ServingLaneSnapshot::of(&lane)).unwrap(),
            snap_full
        );
        assert_eq!(moved.lane.text, vec![10, 20, 30, 40]);
        assert_eq!(moved.lane.text.as_ptr(), text_ptr);
        assert_eq!(moved.limits.eos_ids, eos_orig);
        assert_eq!(moved.limits.eos_ids.as_ptr(), eos_ptr);
        assert_eq!(moved.lane.stop_strings, stops_orig);
        assert_eq!(moved.lane.stop_strings.as_ptr(), stops_ptr);
        lane.restore_moved_text(&mut moved);
        assert_eq!(lane.lane.text, vec![10, 20, 30, 40]);
        assert_eq!(lane.lane.text.as_ptr(), text_ptr);
        assert_eq!(lane.limits.eos_ids, eos_orig);
        assert_eq!(lane.limits.eos_ids.as_ptr(), eos_ptr);
        assert_eq!(lane.lane.stop_strings, stops_orig);
        assert_eq!(lane.lane.stop_strings.as_ptr(), stops_ptr);
        assert!(moved.lane.text.is_empty());
        assert!(moved.limits.eos_ids.is_empty());
        assert!(moved.lane.stop_strings.is_empty());

        let mut moved_no_sentinel = lane.clone_moving_for_wave(false);
        assert!(lane.lane.stop_strings.is_empty());
        assert_eq!(moved_no_sentinel.lane.stop_strings.as_ptr(), stops_ptr);
        lane.restore_moved_text(&mut moved_no_sentinel);
        assert_eq!(lane.lane.stop_strings, stops_orig);
        assert_eq!(lane.lane.stop_strings.as_ptr(), stops_ptr);
    }

    #[test]
    fn single_pass_validated_grammar_commit_matches_callback_and_rolls_back() {
        for stops in [Vec::new(), vec![vec![998, 999]]] {
            let (mut fast, round, graph) = sample_lane(true, stops.clone());
            let (mut ref_lane, _, _) = sample_lane(true, stops);
            let before = fast.lane.clone();

            // Validation failure rolls back completely without touching state.
            let refused = fast.commit_validated_grammar_steps(
                &graph,
                1,
                &round,
                -1,
                false,
                |_published| Err("bad grammar step"),
                |_fault| "round fault",
            );
            assert_eq!(refused, Err("bad grammar step"));
            assert_eq!(fast.lane, before);
            assert!(!fast.ledger_committed);

            // Successful completing grammar commit matches `commit_with_grammar`.
            let got = fast
                .commit_validated_grammar_steps(
                    &graph,
                    1,
                    &round,
                    -1,
                    true,
                    |published| {
                        assert_eq!(published, &[101]);
                        Ok::<(), &'static str>(())
                    },
                    |_fault| "round fault",
                )
                .unwrap();
            let mut cb = |_tok: u32| Ok(GrammarStep::Complete);
            let want = ref_lane
                .commit_with_grammar(&graph, 1, &round, -1, Some(&mut cb))
                .unwrap();
            assert_eq!(got, want);
            assert_eq!(fast.lane, ref_lane.lane);
            assert_eq!(fast.ledger_committed, ref_lane.ledger_committed);
        }

        // Plain typed commit matches `commit`.
        let (mut fast, round, graph) = sample_lane(false, Vec::new());
        let (mut ref_lane, _, _) = sample_lane(false, Vec::new());
        let got = fast.commit_plain_typed(&graph, 1, &round, -1).unwrap();
        let want = ref_lane.commit(&graph, 1, &round, -1).unwrap();
        assert_eq!(got, want);
        assert_eq!(fast.lane, ref_lane.lane);
    }
}
