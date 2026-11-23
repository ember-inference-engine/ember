//! Portions derived from NVIDIA hyperflare-inference (Apache-2.0), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES and Flare contributors; modified.
//!
//! Answer hold-back, sampling/pending application, `split_answer`, the Ollama/NDJSON/SSE reply writers and the CUDA-context-death helpers; moved out of `serve.rs` unchanged (wave 0).
use super::*;

/// The official token-stop hold-back (`helios/src/server/stops.rs:9-57`).
///
/// `push` releases only the tokens that cannot be the start of a client stop
/// sequence. A sequence that completes drops every token it matched; a suffix
/// that still could become a stop stays `held` and is released by `finish`
/// when generation ends without a match. The answer vector is therefore
/// append-only: a sink that already consumed it never sees a shrunken prefix.
///
/// `entries` is parallel to `held` so a logprob publication's token and entry
/// vectors stay aligned while a suffix waits.
#[derive(Default)]
pub(crate) struct TokenHoldback {
    pub(crate) sequences: Vec<Vec<u32>>,
    pub(crate) held: Vec<u32>,
    pub(crate) entries: Vec<Option<TokenLogprob>>,
}

impl TokenHoldback {
    pub(crate) fn new(sequences: &[Vec<u32>]) -> Self {
        Self {
            sequences: sequences.to_vec(),
            held: Vec::with_capacity(64),
            entries: Vec::with_capacity(64),
        }
    }

    /// Whether this request has any client token stop. The empty case keeps
    /// the per-token path allocation-free.
    pub(crate) fn enabled(&self) -> bool {
        !self.sequences.is_empty()
    }

    /// Push one sampled token. Returns the tokens that became publishable and
    /// whether this token completed a stop sequence.
    pub(crate) fn push(
        &mut self,
        token: u32,
        entry: Option<TokenLogprob>,
    ) -> (Vec<(u32, Option<TokenLogprob>)>, bool) {
        self.held.push(token);
        self.entries.push(entry);
        if !self.sequences.is_empty() {
            if let Some(length) = self
                .sequences
                .iter()
                .filter(|sequence| !sequence.is_empty() && self.held.ends_with(sequence))
                .map(Vec::len)
                .max()
            {
                // The matched sequence is the stop, not content: release the
                // tokens before it and drop the rest, exactly as the official
                // `push` drains `held.len() - length` and clears.
                let visible = self.held.len() - length;
                let released = self.drain_visible(visible);
                self.held.clear();
                self.entries.clear();
                return (released, true);
            }
        }
        let retain = self
            .sequences
            .iter()
            .flat_map(|sequence| {
                (1..sequence.len())
                    .rev()
                    .filter(|length| self.held.ends_with(&sequence[..*length]))
                    .take(1)
            })
            .max()
            .unwrap_or(0);
        let visible = self.held.len().saturating_sub(retain);
        (self.drain_visible(visible), false)
    }

    /// Release every held token: a suffix that never became a stop is content.
    pub(crate) fn finish(&mut self) -> Vec<(u32, Option<TokenLogprob>)> {
        let released = self.drain_visible(self.held.len());
        self.entries.clear();
        released
    }

    pub(crate) fn drain_visible(&mut self, count: usize) -> Vec<(u32, Option<TokenLogprob>)> {
        self.held
            .drain(..count)
            .zip(self.entries.drain(..count))
            .collect()
    }
}

/// Append the publishable tokens of a hold-back step, keeping a logprob entry
/// beside each token when the lane requested them.
pub(crate) fn append_answer_tokens(
    out: &mut Vec<u32>,
    entries: Option<&mut Vec<TokenLogprob>>,
    visible: Vec<(u32, Option<TokenLogprob>)>,
) {
    let mut entries = entries;
    for (token, entry) in visible {
        out.push(token);
        if let Some(entries) = entries.as_deref_mut() {
            // A logprob lane holds one entry per token; the callers that can
            // reach here without one fail the later length invariant with a
            // typed error. Never panic the rank over a bookkeeping mismatch.
            if let Some(entry) = entry {
                entries.push(entry);
            }
        }
    }
}

/// [`extend_answer`] under a request's EOS policy.
///
/// `generated` is the number of tokens already sampled for this request. A
/// terminal id at token index `i` is suppressed while
/// `policy.suppresses(generated + i)`; it is counted as sampled but never added
/// to the visible answer, exactly as the default path never publishes its
/// terminal id. Returns `(ended, sampled, suppressed)`.
///
/// Client token stops go through [`TokenHoldback`]: only the prefix that cannot
/// be the start of a stop is appended, so `out` never refers to a token that a
/// later cut would have to retract.
pub(crate) fn extend_answer_with(
    out: &mut Vec<u32>,
    toks: &[u32],
    eos: &[u32],
    holdback: &mut TokenHoldback,
    policy: EosPolicy,
    generated: usize,
) -> (bool, usize, usize) {
    let mut sampled = 0usize;
    let mut suppressed = 0usize;
    for t in toks {
        if eos.contains(t) {
            sampled += 1;
            if policy.suppresses(generated + sampled - 1) {
                suppressed += 1;
                continue;
            }
            return (true, sampled, suppressed);
        }
        sampled += 1;
        if !holdback.enabled() {
            out.push(*t);
            continue;
        }
        let (visible, matched) = holdback.push(*t, None);
        append_answer_tokens(out, None, visible);
        if matched {
            return (true, sampled, suppressed);
        }
    }
    (false, sampled, suppressed)
}

pub(crate) fn token_stop_is_terminal(token_stops: &[Vec<u32>], token: u32) -> bool {
    token_stops
        .iter()
        .any(|sequence| sequence.len() == 1 && sequence[0] == token)
}

/// Whether a launch that consumes `request_pending_token` as its input published
/// nothing.
///
/// Such a launch has no staged sentinel to read back, so the page still holds the
/// consumed token. The completion record is the publication: an empty token
/// vector with a non-terminal status is the sampler's fail-closed return. A stop
/// id can be omitted from the record while status 2 marks the launch finished,
/// so a terminal status is not a failure.
pub(crate) fn pending_input_published_nothing(
    sample: bool,
    record_tokens: &[u32],
    record_status: i64,
    hit_stop: bool,
) -> bool {
    sample && record_tokens.is_empty() && !hit_stop && record_status != 2
}

/// Whether the pending slot's token ends the answer after this launch.
///
/// Only a launch that samples publishes `request_pending_token`. Init, restore,
/// snapshot, vision and intermediate prefill chunks leave whatever the previous
/// request wrote there, so consulting the slot after one of them would let a
/// stale stop id end the next answer before it generated anything. The answer
/// may be empty here: a first-token stop is a legitimate empty stop, not
/// `length`.
#[cfg(test)]
pub(crate) fn pending_ends_answer(sample: bool, pending: i64, eos: &[u32]) -> bool {
    pending_is_terminal(sample, pending, eos, &[])
}

/// Whether the pending slot holds a freshly sampled terminal id. This says
/// nothing about whether the request's EOS policy lets it finish.
pub(crate) fn pending_is_terminal(
    sample: bool,
    pending: i64,
    eos: &[u32],
    token_stops: &[Vec<u32>],
) -> bool {
    sample
        && pending >= 0
        && (eos.contains(&(pending as u32)) || token_stop_is_terminal(token_stops, pending as u32))
}

/// One newly published pending token in the template-replay path.
pub(crate) enum TemplateSample {
    /// Ordinary content, to append unless a client token stop holds it back.
    Content(u32),
    /// A terminal the request policy suppresses: counted and kept pending, but
    /// not content and not an end.
    Suppressed,
    /// A terminal the policy honours.
    Stop,
}

/// Classify one new pending token for template replay and count it. The caller
/// distinguishes a real new sample from a snapshot's republished token by the
/// launch kind, never by the token value: a model may sample the same id twice.
pub(crate) fn template_sampled_token(
    pending: u32,
    eos: &[u32],
    policy: EosPolicy,
    generated: &mut usize,
) -> TemplateSample {
    *generated += 1;
    if !eos.contains(&pending) {
        return TemplateSample::Content(pending);
    }
    if policy.suppresses(*generated - 1) {
        TemplateSample::Suppressed
    } else {
        TemplateSample::Stop
    }
}

/// What one template-replay launch's pending slot contributed.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum TemplatePending {
    /// The launch did not sample, or the slot held no token.
    Ignored,
    /// A sampled token was handled; a held stop prefix may append nothing.
    Handled,
    /// The token ended the answer.
    Stop,
}

/// Apply one launch's pending token to a template-replay answer.
///
/// Only a launch that samples publishes `request_pending_token`; snapshot and
/// restore launches republish the previous value. The launch kind, not token
/// equality, is what distinguishes a republish from a model that sampled the
/// same id twice, so a repeated token still reaches the stop hold-back.
pub(crate) fn apply_template_pending(
    pending: i64,
    sampling_launch: bool,
    eos: &[u32],
    policy: EosPolicy,
    holdback: &mut TokenHoldback,
    out: &mut Vec<u32>,
    generated: &mut usize,
) -> TemplatePending {
    if !sampling_launch || pending < 0 {
        return TemplatePending::Ignored;
    }
    match template_sampled_token(pending as u32, eos, policy, generated) {
        TemplateSample::Content(token) => {
            let (visible, matched) = holdback.push(token, None);
            append_answer_tokens(out, None, visible);
            if matched {
                TemplatePending::Stop
            } else {
                TemplatePending::Handled
            }
        }
        TemplateSample::Suppressed => TemplatePending::Handled,
        TemplateSample::Stop => TemplatePending::Stop,
    }
}

/// Whether template replay's top-of-loop completion status ends the request.
///
/// Status 3 is a device failure and always ends the loop (it is not a
/// suppressed stop). Status 2 is a terminal at the last counted position, so
/// the policy applies at `generated - 1`; using `generated` would end one token
/// before a `min_tokens` window whose last slot was the terminal.
pub(crate) fn template_status_ends(status: i64, generated: usize, policy: EosPolicy) -> bool {
    status >= 3 || (status == 2 && !policy.suppresses(generated.saturating_sub(1)))
}

/// Whether the planner says this launch samples a token. The graph's name or
/// kind is not enough: a chunked prefill graph samples only on its final chunk.
pub(crate) fn launch_samples(reports: &[crate::contract_stage::Report], index: usize) -> bool {
    reports.get(index).is_some_and(|report| report.sample)
}

/// The tokens one batched prefill launch may add to its lane.
///
/// A sampling launch is the only one that publishes. Its completion row is
/// authoritative only when the row's request generation is the lane's; a row
/// left by a previous request in the same slot is not this lane's answer. When
/// the row is stale or carries no vector, the pending page is the sampler's own
/// write, staged with the `-1` fail-closed sentinel before the launch: a
/// non-negative value is this launch's sample and recovers a package that
/// publishes there instead of in the record. A graph that consumes the pending
/// page as its next-token input owns that value, so it is never a publication.
pub(crate) fn sampled_prefill_tokens(
    record: Option<(Vec<u32>, i64)>,
    lane_generation: i64,
    pending: i64,
    sampled: bool,
    pending_input: bool,
) -> Vec<u32> {
    if !sampled {
        return Vec::new();
    }
    if let Some((tokens, generation)) = &record {
        if *generation == lane_generation && !tokens.is_empty() {
            return tokens.clone();
        }
    }
    if !pending_input && pending >= 0 {
        return vec![pending as u32];
    }
    match record {
        Some((tokens, generation)) if generation == lane_generation => tokens,
        _ => Vec::new(),
    }
}

/// Apply one launch's pending-token stop to a live lane. The pending row is
/// only this launch's fresh sample when `sampled` is true; an intermediate
/// prefill must not read the previous occupant's stop id. `stopped_here` says
/// the record/publication already counted this launch's stop token, so the
/// pending-only path does not count it twice.
#[cfg(test)]
pub(crate) fn apply_sampled_pending_stop(
    live: &mut Live,
    sampled: bool,
    eos: &[u32],
    token_stops: &[Vec<u32>],
    stopped_here: bool,
) {
    apply_sampled_pending_stop_with(
        live,
        sampled,
        eos,
        token_stops,
        stopped_here,
        EosPolicy::default(),
    );
}

/// [`apply_sampled_pending_stop`] under a request's EOS policy. A suppressed
/// terminal is counted (unless the record already counted it) and stays
/// pending as the next input; the lane does not finish.
pub(crate) fn apply_sampled_pending_stop_with(
    live: &mut Live,
    sampled: bool,
    eos: &[u32],
    token_stops: &[Vec<u32>],
    stopped_here: bool,
    policy: EosPolicy,
) {
    if !pending_is_terminal(sampled, live.pending, eos, token_stops) {
        return;
    }
    if !stopped_here {
        // A first-token stop appears only in the pending slot.
        live.generated += 1;
    }
    if policy.suppresses(live.generated.saturating_sub(1)) {
        return;
    }
    live.stopped = true;
    live.done = true;
}

/// Whether this launch completed an active grammar without publishing a token.
///
/// The runtime stages `request_pending_token` with `-1` before every sampling
/// launch. A sampler that publishes nothing - every valid logit forced to `-inf`
/// by an all-zero grammar row - leaves that sentinel, and the record reader
/// reports no publication. For a constrained lane that is grammar completion:
/// it must finish with `stop` and add no content and no completion tokens, not
/// publish token 0 (the zero-initialised slot's old `<pad>` outcome).
pub(crate) fn grammar_completed_without_token(
    sample: bool,
    pending: i64,
    grammar_active: bool,
) -> bool {
    grammar_active && sample && pending == -1
}

/// Settle the single-path no-publication decision at the batched prefill seam.
///
/// The batched prefill samples before the first dense decode. A sampler that
/// leaves the staged `-1` sentinel published no token, so the lane must be
/// settled here - before `decode_dense_step` can stage that sentinel into a
/// token input. An active grammar lane completes with `stop` and adds no token;
/// a plain lane becomes a named per-lane failure that `finish_lane` answers
/// while its siblings keep decoding. A real published token, including token 0,
/// is ordinary and continues to decode.
///
/// `sentinel_staged` is whether the package declares `request_pending_token`.
/// Without that page a leftover `-1` cannot mean "the sampler published
/// nothing", so it is not treated as completion or failure. Returns whether
/// the grammar lane completed at this prefill.
pub(crate) fn settle_sampled_prefill(
    live: &mut Live,
    sampled: bool,
    sentinel_staged: bool,
    graph: &str,
    published: bool,
) -> bool {
    // A launch can publish its token into the completion record while leaving
    // the pending page at the input/sentinel value. That is a publication, not
    // the fail-closed return: the DSV41 prefill writes its first token to the
    // record row and does not bind `request_pending_token`, so treating the
    // page alone as the verdict failed every prompt on a real package.
    if !sampled || published || live.pending != -1 || !sentinel_staged {
        return false;
    }
    if grammar_completed_without_token(sampled, live.pending, live.grammar.is_some()) {
        if let Some(lane) = live.grammar.as_mut() {
            lane.complete = true;
        }
        live.stopped = true;
        live.done = true;
        return true;
    }
    // A plain sampling prefill must publish a token. Name this lane and leave
    // it finished so the wave never launches a decode with the sentinel; the
    // ordinary `finish_lane` path releases its prefix ticket and snapshot row.
    // The error is typed (`sampling_no_publication`) so a streamed lane's
    // terminal frame names the cause instead of the generic internal error.
    live.failure = Some(anyhow::Error::new(SamplingNoPublication::prefill(
        graph, live.slot,
    )));
    live.done = true;
    false
}

/// The dense prefill one single contract request stages before its stream
/// header exists. The frame and reports are what `run_contract` launches; the
/// page window is already cleared and written into the page table when this is
/// returned. Every refusal this build can produce (the context window, the page
/// window, `ContextStage`, a graph-plan error) therefore happens while a typed
/// status line is still answerable.
pub(crate) struct StagedContract {
    pub(crate) frame: ember_core::Frame,
    pub(crate) reports: Vec<crate::contract_stage::Report>,
}

/// Re-create the park's eviction order in the entries this boot admitted.
///
/// Admission gives each record the boot's next `(last_used, seq)` in file
/// order, but the file is the park's resident order and `cached` is not a
/// recency order: a hit moves an entry to the front, while an in-place
/// extension advances `last_used` without moving it. The parked clock is
/// therefore applied as a rank: the oldest parked survivor gets `1`, the
/// newest gets the survivor count, and `seq` keeps the admission order as the
/// tie-break. `boot_clock` is the boot counter after the restore pass; every
/// rank must stay below it, so the next admission is newer than every restored
/// entry. Both victim selectors (`idle_victim_index` and the capacity picker)
/// sort on `(last_used, seq, slot)`, so the victim order then follows the order
/// the previous process would have evicted in.
pub(crate) fn apply_parked_recency(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    boot_clock: u64,
    mut restored: Vec<(u64, u64)>,
) -> usize {
    debug_assert!(
        boot_clock >= restored.len() as u64,
        "the restore pass must advance the boot clock once per admitted record"
    );
    restored.sort_by_key(|(parked, seq)| (*parked, *seq));
    let mut survivors = 0usize;
    for (rank, (_, seq)) in restored.into_iter().enumerate() {
        if let Some(entry) = cached.iter_mut().find(|entry| entry.seq == seq) {
            entry.last_used = rank as u64 + 1;
            survivors += 1;
        }
    }
    survivors
}

/// What a server says when its CUDA context is gone. An illegal-address error is not
/// recoverable in-process: the context has to be recreated, which means a restart.
pub(crate) const CONTEXT_DEAD: &str =
    "CUDA context is dead (illegal memory access); restart the server";

/// Remember a context-killing CUDA error so `/health` and later requests can say so.
pub(crate) fn cuda_context_is_dead(text: &str) -> bool {
    text.contains("illegal memory access") || text.contains("ILLEGAL_ADDRESS")
}

pub(crate) fn note_cuda_error(dead: &mut bool, err: &anyhow::Error) {
    let text = format!("{err:#}");
    if cuda_context_is_dead(&text) {
        if !*dead {
            serve_err!("[  ERR   ] cuda: {CONTEXT_DEAD}");
        }
        *dead = true;
    }
}

/// Split a model's reasoning preamble from its answer.
///
/// The reference package closes its reasoning with `</think>` and then answers; some
/// templates use `<｜end▁of▁thinking｜>`. Either way the marker is a control token, so it belongs in
/// `reasoning_content` and not in `content` - an OpenAI-shaped client renders the two
/// separately, and one that reads only `content` gets the answer without the marker.
/// Split model output into what the model thought and what it answered.
///
/// Two families, two shapes. Qwen writes its thinking inline and closes it with
/// `</think>`, so the text is enough. Gemma 4 opens a `<|channel>thought` block and
/// closes it with `<channel|>`, and both markers are special tokens - `decode_visible`
/// removes them, leaving the word "thought" sitting in the answer, which is exactly
/// what a Gemma 4 answer looked like before this function existed. So the channel is
/// decided from the ids, and only its content is decoded.
pub(crate) fn split_answer(
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
) -> Result<(Option<String>, String)> {
    let text = tokenizer.decode_visible(ids)?;
    let (reasoning, answer) = split_reasoning(&text);
    if reasoning.is_some() {
        return Ok((reasoning, answer));
    }
    let (Some(open), Some(close)) = (
        tokenizer.special_id("<|channel>"),
        tokenizer.special_id("<channel|>"),
    ) else {
        return Ok((None, answer));
    };
    let Some(at) = ids.iter().position(|id| *id == open) else {
        return Ok((None, answer));
    };
    let after = &ids[at + 1..];
    let (thought, rest) = match after.iter().position(|id| *id == close) {
        Some(k) => (&after[..k], &after[k + 1..]),
        None => (after, &[][..]),
    };
    // The channel names itself: `<|channel>thought\n`.
    let thought = tokenizer.decode_visible(thought)?;
    let thought = thought
        .strip_prefix("thought\n")
        .unwrap_or(&thought)
        .to_string();
    Ok((
        Some(thought).filter(|r| !r.trim().is_empty()),
        tokenizer.decode_visible(rest)?,
    ))
}

pub(crate) fn split_reasoning(text: &str) -> (Option<String>, String) {
    // Whichever close marker completes first closes the reasoning; array order
    // must not make a later `</think>` override an earlier end-marker form.
    let Some((at, len)) = earliest_text_marker(text) else {
        return (None, text.to_string());
    };
    (
        Some(text[..at].trim_end().to_string()).filter(|r| !r.is_empty()),
        answer_after_marker(text, at, len),
    )
}

/// The id index of the token that completes the earliest text close marker.
///
/// The marker may be split across token boundaries, so the search runs over the
/// concatenated token bytes (the same bytes `decode_visible` renders before its
/// lossy UTF-8 conversion) and credits every token up to the one that completes
/// it. A close delimiter belongs to the reasoning region: the parser consumes
/// it in that mode, matching the reference decoder's delimiter precedent.
pub(crate) fn text_marker_token_end(
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
) -> Option<usize> {
    let mut raw = Vec::new();
    let mut ends = Vec::with_capacity(ids.len());
    for &id in ids {
        if !tokenizer.is_special(id) {
            raw.extend_from_slice(&tokenizer.token_bytes(id).unwrap_or_default());
        }
        ends.push(raw.len());
    }
    let (start, len) = RESPONSES_TEXT_MARKERS
        .iter()
        .filter_map(|marker| {
            raw.windows(marker.len())
                .position(|window| window == marker.as_bytes())
                .map(|at| (at, marker.len()))
        })
        .min_by_key(|(at, _)| *at)?;
    let end = start + len;
    ends.iter().position(|bytes| *bytes >= end)
}

/// Generated tokens the output pipeline published as reasoning.
///
/// This is region membership, not a token-id depth. Tokens before a close
/// delimiter were published as the reasoning preamble (including delimiter
/// tokens the parser withheld while it ruled one out), and the close token
/// itself is consumed by the reasoning region. Tokens after it are answer
/// content, so they never join the count. A parser-dropped or terminal token is
/// outside `ids` and is never credited; a response with no reasoning region
/// returns zero rather than inventing one.
///
/// `earliest_close` selects the close event by token position, which is what the
/// Responses projection uses. Chat keeps `split_answer`'s text-marker priority,
/// because that is the region boundary its `reasoning_content` publishes.
pub(crate) fn reasoning_token_count(
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    earliest_close: bool,
) -> usize {
    let Ok((reasoning, _)) = split_answer(tokenizer, ids) else {
        return 0;
    };
    if reasoning.is_none() {
        return 0;
    }
    let text_end = text_marker_token_end(tokenizer, ids);
    let channel_open = tokenizer
        .special_id("<|channel>")
        .and_then(|open| ids.iter().position(|id| *id == open));
    let channel_end = channel_close_index(tokenizer, ids);
    let channel_start = channel_open.unwrap_or(0);
    let text = text_end.map(|end| (0, end));
    let channel = channel_end.map(|end| (channel_start, end));
    let boundary = if earliest_close {
        match (text, channel) {
            (Some(t), Some(c)) if c.1 < t.1 => Some(c),
            (Some(t), _) => Some(t),
            (None, c) => c,
        }
    } else {
        text.or(channel)
    };
    let Some((start, end)) = boundary else {
        // An opened thinking channel with no close publishes its content as
        // reasoning and answers nothing, exactly as `split_answer` does.
        return channel_open.map_or(0, |open| ids.len() - open);
    };
    // A close delimiter with nothing before it publishes no reasoning event;
    // the reference decoder credits no token in that case.
    let Ok((at_boundary, _)) = split_answer(tokenizer, &ids[..=end]) else {
        return 0;
    };
    if at_boundary.is_none() {
        return 0;
    }
    end.saturating_sub(start) + 1
}

/// The id index of the token that completes a published text span. This is used
/// only for a native parser's unclosed reasoning prefix, which has no close
/// delimiter for `reasoning_token_count` to find.
pub(crate) fn text_span_token_end(
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    text: &str,
) -> Option<usize> {
    if text.is_empty() {
        return None;
    }
    let mut raw = Vec::new();
    let mut ends = Vec::with_capacity(ids.len());
    for &id in ids {
        if !tokenizer.is_special(id) {
            raw.extend_from_slice(&tokenizer.token_bytes(id).unwrap_or_default());
        }
        ends.push(raw.len());
    }
    // The opener can contain the reasoning text (`<think>hi` contains "hi"
    // inside "think"); an unclosed native reasoning span runs to the end, so
    // the last match is the published content, not a substring of the marker.
    let at = raw
        .windows(text.len())
        .rposition(|window| window == text.as_bytes())?;
    let end = at + text.len();
    ends.iter().position(|bytes| *bytes >= end)
}

/// Chat usage's reasoning count for one reply. The reply's published
/// `reasoning_content` is the authority: no reasoning content means no region,
/// even if the model emitted a marker before a tool call. A native parser can
/// publish an unclosed reasoning prefix that `split_answer` cannot see; credit
/// the tokens through that published text, matching the reference terminal-flush
/// attribution.
pub(crate) fn chat_reasoning_tokens_for_reply(
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    reasoning: Option<&str>,
) -> u64 {
    let Some(reasoning) = reasoning.filter(|text| !text.trim().is_empty()) else {
        return 0;
    };
    let closed = reasoning_token_count(tokenizer, ids, false) as u64;
    if closed > 0 {
        return closed;
    }
    text_span_token_end(tokenizer, ids, reasoning).map_or(0, |end| (end + 1) as u64)
}

/// One Ollama streamed response's content offset and plan. The plan owns the
/// wire route (generate/chat) and the one `created_at` every chunk repeats.
pub(crate) struct OllamaStreamState<'a> {
    pub(crate) plan: &'a protocols::OllamaGeneration,
    pub(crate) sent: usize,
    /// Chat uses the package's reasoning split; generate is a literal
    /// completion and never withholds a preamble as thinking.
    pub(crate) reasoning: bool,
}

/// The buffered/terminal material for one Ollama request.
pub(crate) struct OllamaReply<'a> {
    pub(crate) plan: &'a protocols::OllamaGeneration,
    pub(crate) answer: String,
    pub(crate) done_reason: &'static str,
    pub(crate) timing: protocols::OllamaTiming,
}

/// Commit the response framing for a generation route: SSE for the `/v1`
/// surfaces, NDJSON for the Ollama generation routes.
pub(crate) fn begin_stream(conn: &mut NetConn, ndjson: bool) -> Result<()> {
    if ndjson {
        conn.begin_ndjson()
    } else {
        conn.begin_sse()
    }
}

pub(crate) fn nanos(duration: std::time::Duration) -> u64 {
    duration.as_nanos().min(u64::MAX as u128) as u64
}

/// Ollama's duration/count block, measured from this request. `load_duration`
/// is a true zero: the package is loaded at boot, not per request.
pub(crate) fn ollama_timing(
    started: std::time::Instant,
    first_token: Option<std::time::Instant>,
    finished: std::time::Instant,
    prompt_eval_count: usize,
    eval_count: usize,
    prompt_eval_cached_count: usize,
) -> protocols::OllamaTiming {
    let total = finished.saturating_duration_since(started);
    let prompt_eval = first_token
        .map(|first| first.saturating_duration_since(started))
        .unwrap_or(total);
    let eval = first_token
        .map(|first| finished.saturating_duration_since(first))
        .unwrap_or_default();
    protocols::OllamaTiming {
        total_duration_ns: nanos(total),
        load_duration_ns: 0,
        prompt_eval_count: prompt_eval_count as u64,
        prompt_eval_cached_count: prompt_eval_cached_count as u64,
        prompt_eval_duration_ns: nanos(prompt_eval),
        eval_count: eval_count as u64,
        eval_duration_ns: nanos(eval),
    }
}

/// One NDJSON line, newline-terminated and flushed. The flush is what makes a
/// slow reader's stall visible to the stream write timeout.
pub(crate) fn write_ndjson_line<W: std::io::Write + ?Sized>(
    stream: &mut W,
    line: &str,
) -> std::io::Result<()> {
    stream.write_all(line.as_bytes())?;
    stream.write_all(b"\n")?;
    stream.flush()
}

pub(crate) fn write_ollama_chunk(
    stream: &mut std::net::TcpStream,
    plan: &protocols::OllamaGeneration,
    delta: &str,
) -> std::io::Result<()> {
    let value = match plan.route {
        protocols::OllamaGenerationRoute::Generate => {
            protocols::ollama_generate_chunk(&plan.model, &plan.created_at, delta)
        }
        protocols::OllamaGenerationRoute::Chat => {
            protocols::ollama_chat_chunk(&plan.model, &plan.created_at, delta)
        }
    };
    write_ndjson_line(stream, &value.to_string())
}

/// A chunk write failure is the client-gone cancellation the rest of the
/// streaming path already handles; no device or protocol failure is inferred
/// from a socket error.
pub(crate) fn stream_ollama_chunk(
    stream: &mut std::net::TcpStream,
    plan: &protocols::OllamaGeneration,
    delta: &str,
) -> Result<()> {
    write_ollama_chunk(stream, plan, delta).map_err(|_| client_gone())
}

/// The terminal `done` object. A failed write is a client-gone cancellation;
/// the caller has already recorded the answer, and the writer only logs.
pub(crate) fn write_ollama_done(stream: &mut std::net::TcpStream, reply: &OllamaReply<'_>) {
    let value = match reply.plan.route {
        protocols::OllamaGenerationRoute::Generate => protocols::ollama_generate_done(
            &reply.plan.model,
            &reply.plan.created_at,
            reply.done_reason,
            &reply.timing,
        ),
        protocols::OllamaGenerationRoute::Chat => protocols::ollama_chat_done(
            &reply.plan.model,
            &reply.plan.created_at,
            reply.done_reason,
            &reply.timing,
        ),
    };
    if let Err(e) = write_ndjson_line(stream, &value.to_string()) {
        serve_err!("[  warn  ] client left before the Ollama done chunk: {e}");
    }
}

/// A post-header Ollama failure is one `{"error":...}` line, never a second
/// status line and never a `done:true` success object.
pub(crate) fn write_ollama_failure(
    conn: &mut NetConn,
    err: &anyhow::Error,
    context_dead: bool,
) -> bool {
    if conn.stream_failure_sent {
        return false;
    }
    let (_, body) = error_response_for(WireProtocol::Ollama, err, context_dead);
    conn.stream_failure_sent = true;
    if let Err(e) = write_ndjson_line(conn, &body) {
        serve_err!("[  warn  ] client left before the Ollama error line: {e}");
        return false;
    }
    true
}

/// NDJSON response headers for an Ollama generation stream.
pub(crate) fn write_ndjson_headers<W: std::io::Write + ?Sized>(
    stream: &mut W,
    request_id: Option<&str>,
    cors: &str,
) -> Result<()> {
    let request_id = request_id
        .map(|id| format!("x-request-id: {id}\r\n"))
        .unwrap_or_default();
    stream.write_all(
        format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nCache-Control: no-cache\r\n\
             Connection: close\r\n{request_id}{cors}\r\n"
        )
        .as_bytes(),
    )?;
    stream.flush()?;
    Ok(())
}

/// SSE response headers for a streamed completion. `cors` is the pre-rendered
/// grant, so a browser client's stream carries the same header a buffered reply
/// does.
pub(crate) fn write_sse_headers<W: std::io::Write + ?Sized>(
    stream: &mut W,
    request_id: Option<&str>,
    cors: &str,
) -> Result<()> {
    let request_id = request_id
        .map(|id| format!("x-request-id: {id}\r\n"))
        .unwrap_or_default();
    stream.write_all(
        format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n\
             Connection: close\r\n{request_id}{cors}\r\n"
        )
        .as_bytes(),
    )?;
    stream.flush()?;
    Ok(())
}
