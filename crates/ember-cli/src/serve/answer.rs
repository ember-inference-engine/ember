//! Answer hold-back, sampling/pending application, `split_answer`, the Ollama/NDJSON/SSE reply writers and the CUDA-context-death helpers; moved out of `serve.rs` unchanged (wave 0).
use super::*;

/// One node in the compact CSR Aho-Corasick stop automaton.
#[derive(Clone, Copy, Default)]
struct TrieNode {
    edges_start: u32,
    edges_len: u32,
    fail: u32,
    depth: u32,
    /// Length of the longest declared stop ending at this state (0 = none).
    match_len: u32,
}

/// Compact CSR Aho-Corasick automaton for the declared client stop sequences.
///
/// Every non-empty stop sequence is inserted into a flat trie with BFS failure
/// links and propagated longest-match lengths (`match_len`). Tracking the
/// automaton's current state turns both "does a stop end here?" and "how long
/// is the longest held suffix that still starts a stop?" into O(1) table
/// lookups per token regardless of the number or length of stop sequences.
#[derive(Default)]
struct StopIndex {
    nodes: Vec<TrieNode>,
    edges: Vec<(u32, u32)>,
    longest: usize,
}

impl StopIndex {
    fn new(sequences: &[Vec<u32>]) -> Self {
        let mut total_tokens = 0usize;
        let mut longest = 0usize;
        for sequence in sequences {
            if !sequence.is_empty() {
                total_tokens = total_tokens.saturating_add(sequence.len());
                longest = longest.max(sequence.len());
            }
        }
        if longest == 0 {
            return Self::default();
        }

        // Build trie adjacency lists first, then pack into a single flat CSR
        // edge vector so runtime lookups touch one contiguous cache-hot array.
        let mut adj: Vec<Vec<(u32, u32)>> = Vec::with_capacity(total_tokens.saturating_add(1));
        let mut nodes: Vec<TrieNode> = Vec::with_capacity(total_tokens.saturating_add(1));
        adj.push(Vec::new());
        nodes.push(TrieNode::default());

        for sequence in sequences.iter().filter(|sequence| !sequence.is_empty()) {
            let mut cur = 0usize;
            for (i, &token) in sequence.iter().enumerate() {
                let next = match adj[cur].binary_search_by_key(&token, |&(k, _)| k) {
                    Ok(pos) => adj[cur][pos].1 as usize,
                    Err(pos) => {
                        let id = nodes.len() as u32;
                        adj[cur].insert(pos, (token, id));
                        adj.push(Vec::new());
                        nodes.push(TrieNode {
                            depth: (i + 1) as u32,
                            ..TrieNode::default()
                        });
                        id as usize
                    }
                };
                cur = next;
            }
            let seq_len = sequence.len() as u32;
            if seq_len > nodes[cur].match_len {
                nodes[cur].match_len = seq_len;
            }
        }

        let mut edges = Vec::with_capacity(nodes.len().saturating_sub(1));
        for (idx, children) in adj.into_iter().enumerate() {
            nodes[idx].edges_start = edges.len() as u32;
            nodes[idx].edges_len = children.len() as u32;
            edges.extend(children);
        }

        let mut index = Self {
            nodes,
            edges,
            longest,
        };
        index.build_failure_links();
        index
    }

    fn build_failure_links(&mut self) {
        let mut queue = std::collections::VecDeque::new();
        let root_start = self.nodes[0].edges_start as usize;
        let root_end = root_start + self.nodes[0].edges_len as usize;
        for i in root_start..root_end {
            let child = self.edges[i].1;
            self.nodes[child as usize].fail = 0;
            queue.push_back(child);
        }
        while let Some(u) = queue.pop_front() {
            let start = self.nodes[u as usize].edges_start as usize;
            let end = start + self.nodes[u as usize].edges_len as usize;
            let u_fail = self.nodes[u as usize].fail;
            for i in start..end {
                let (token, child) = self.edges[i];
                let mut f = u_fail;
                let fail_state = loop {
                    if let Some(next) = self.child_of(f, token) {
                        break next;
                    }
                    if f == 0 {
                        break 0;
                    }
                    f = self.nodes[f as usize].fail;
                };
                self.nodes[child as usize].fail = fail_state;
                let inherited = self.nodes[fail_state as usize].match_len;
                if inherited > self.nodes[child as usize].match_len {
                    self.nodes[child as usize].match_len = inherited;
                }
                queue.push_back(child);
            }
        }
    }

    #[inline]
    fn child_of(&self, state: u32, token: u32) -> Option<u32> {
        let node = self.nodes[state as usize];
        let start = node.edges_start as usize;
        let len = node.edges_len as usize;
        let slice = &self.edges[start..start + len];
        if len <= 8 {
            for &(k, next) in slice {
                if k == token {
                    return Some(next);
                }
                if k > token {
                    return None;
                }
            }
            None
        } else {
            slice
                .binary_search_by_key(&token, |&(k, _)| k)
                .ok()
                .map(|pos| slice[pos].1)
        }
    }

    /// Advance from `state` on `token`, returning `(next_state, match_len, depth)`.
    #[inline]
    fn step(&self, mut state: u32, token: u32) -> (u32, usize, usize) {
        if self.nodes.is_empty() {
            return (0, 0, 0);
        }
        loop {
            if let Some(next) = self.child_of(state, token) {
                let node = self.nodes[next as usize];
                return (next, node.match_len as usize, node.depth as usize);
            }
            if state == 0 {
                return (0, 0, 0);
            }
            state = self.nodes[state as usize].fail;
        }
    }
}

/// The client token-stop hold-back.
///
/// A stop is a contiguous run of answer tokens. `push_into` / `push` publishes
/// only what can no longer begin one: the longest suffix that is still a prefix
/// of a declared sequence waits, everything before it is content. When a whole
/// sequence ends at the new token, its ids are the stop and not content: the
/// tokens before them are published and the matched ids are dropped. `finish`
/// publishes a waiting suffix that never completed a stop. The answer vector is
/// therefore append-only: a sink that already consumed it never sees a
/// retracted prefix.
///
/// `entries` is parallel to `held` so a logprob publication's token and row
/// vectors stay aligned while a suffix waits.
#[derive(Default)]
pub(crate) struct TokenHoldback {
    pub(crate) sequences: Vec<Vec<u32>>,
    pub(crate) held: Vec<u32>,
    pub(crate) entries: Vec<Option<TokenLogprob>>,
    index: StopIndex,
    state: u32,
}

impl TokenHoldback {
    pub(crate) fn new(sequences: &[Vec<u32>]) -> Self {
        if sequences.is_empty() {
            return Self::default();
        }
        let index = StopIndex::new(sequences);
        let cap = index.longest.min(64);
        Self {
            sequences: sequences.to_vec(),
            held: Vec::with_capacity(cap),
            entries: Vec::with_capacity(cap),
            index,
            state: 0,
        }
    }

    /// Whether this request has any client token stop. The empty case keeps
    /// the per-token path allocation-free.
    pub(crate) fn enabled(&self) -> bool {
        !self.sequences.is_empty()
    }

    /// Push one sampled token, appending any newly publishable tokens directly
    /// into `out` (and optional parallel `rows`) with zero intermediate `Vec`
    /// allocation. Returns whether this token completed a stop sequence.
    #[inline]
    pub(crate) fn push_into(
        &mut self,
        token: u32,
        entry: Option<TokenLogprob>,
        out: &mut Vec<u32>,
        rows: Option<&mut Vec<TokenLogprob>>,
    ) -> bool {
        if self.held.is_empty() && self.state == 0 {
            let (next_state, match_len, depth) = self.index.step(0, token);
            if match_len > 0 {
                return true;
            }
            if depth == 0 {
                out.push(token);
                if let (Some(rows), Some(entry)) = (rows, entry) {
                    rows.push(entry);
                }
                return false;
            }
            self.state = next_state;
            self.held.push(token);
            self.entries.push(entry);
            return false;
        }
        self.held.push(token);
        self.entries.push(entry);
        let (next_state, match_len, depth) = self.index.step(self.state, token);
        if match_len > 0 {
            let before_stop = self.held.len() - match_len;
            self.drain_visible_into(before_stop, out, rows);
            self.held.clear();
            self.entries.clear();
            self.state = 0;
            return true;
        }
        self.state = next_state;
        let visible = self.held.len() - depth;
        if visible > 0 {
            self.drain_visible_into(visible, out, rows);
        }
        false
    }

    /// Release every held token directly into `out` (and optional `rows`).
    /// Returns the number of tokens released.
    pub(crate) fn finish_into(
        &mut self,
        out: &mut Vec<u32>,
        rows: Option<&mut Vec<TokenLogprob>>,
    ) -> usize {
        self.state = 0;
        let count = self.held.len();
        if count > 0 {
            self.drain_visible_into(count, out, rows);
        }
        count
    }

    /// Push one sampled token. Returns the tokens that became publishable and
    /// whether this token completed a stop sequence.
    #[cfg(test)]
    pub(crate) fn push(
        &mut self,
        token: u32,
        entry: Option<TokenLogprob>,
    ) -> (Vec<(u32, Option<TokenLogprob>)>, bool) {
        if self.held.is_empty() && self.state == 0 {
            let (next_state, match_len, depth) = self.index.step(0, token);
            if match_len > 0 {
                return (Vec::new(), true);
            }
            if depth == 0 {
                return (vec![(token, entry)], false);
            }
            self.state = next_state;
            self.held.push(token);
            self.entries.push(entry);
            return (Vec::new(), false);
        }
        self.held.push(token);
        self.entries.push(entry);
        let (next_state, match_len, depth) = self.index.step(self.state, token);
        if match_len > 0 {
            let before_stop = self.held.len() - match_len;
            let released = self.drain_visible(before_stop);
            self.held.clear();
            self.entries.clear();
            self.state = 0;
            return (released, true);
        }
        self.state = next_state;
        let visible = self.held.len() - depth;
        (self.drain_visible(visible), false)
    }

    /// Release every held token: a suffix that never became a stop is content.
    #[cfg(test)]
    pub(crate) fn finish(&mut self) -> Vec<(u32, Option<TokenLogprob>)> {
        self.state = 0;
        self.drain_visible(self.held.len())
    }

    fn drain_visible_into(
        &mut self,
        count: usize,
        out: &mut Vec<u32>,
        mut rows: Option<&mut Vec<TokenLogprob>>,
    ) {
        for (token, entry) in self.held.drain(..count).zip(self.entries.drain(..count)) {
            out.push(token);
            if let Some(rows) = rows.as_deref_mut() {
                if let Some(entry) = entry {
                    rows.push(entry);
                }
            }
        }
    }

    #[cfg(test)]
    fn drain_visible(&mut self, count: usize) -> Vec<(u32, Option<TokenLogprob>)> {
        self.held
            .drain(..count)
            .zip(self.entries.drain(..count))
            .collect()
    }
}

/// Append the publishable tokens of a hold-back step, keeping a logprob entry
/// beside each token when the lane requested them.
#[cfg(test)]
pub(crate) fn append_answer_tokens(
    out: &mut Vec<u32>,
    mut rows: Option<&mut Vec<TokenLogprob>>,
    visible: Vec<(u32, Option<TokenLogprob>)>,
) {
    for (token, entry) in visible {
        out.push(token);
        if let Some(rows) = rows.as_deref_mut() {
            // A logprob lane holds one row per token; a caller that cannot
            // supply one fails the later length invariant with a typed error,
            // so this never panics the rank over a bookkeeping mismatch.
            if let Some(entry) = entry {
                rows.push(entry);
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
    let stops_enabled = holdback.enabled();
    for &token in toks {
        sampled += 1;
        if eos.contains(&token) {
            if policy.suppresses(generated + sampled - 1) {
                suppressed += 1;
                continue;
            }
            return (true, sampled, suppressed);
        }
        if stops_enabled {
            if holdback.push_into(token, None, out, None) {
                return (true, sampled, suppressed);
            }
        } else {
            out.push(token);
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
            if holdback.push_into(token, None, out, None) {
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
    pub(crate) virtual_transfers: crate::serve::snapshot_overflow::VirtualTransferPlan,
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
    if cached.len() >= 16 {
        let mut by_seq = std::collections::HashMap::with_capacity(cached.len());
        for (idx, entry) in cached.iter().enumerate() {
            by_seq.entry(entry.seq).or_insert(idx);
        }
        for (rank, (_, seq)) in restored.into_iter().enumerate() {
            if let Some(&idx) = by_seq.get(&seq) {
                cached[idx].last_used = rank as u64 + 1;
                survivors += 1;
            }
        }
    } else {
        for (rank, (_, seq)) in restored.into_iter().enumerate() {
            if let Some(entry) = cached.iter_mut().find(|entry| entry.seq == seq) {
                entry.last_used = rank as u64 + 1;
                survivors += 1;
            }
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
    let (_, reasoning, answer) = split_answer_close(tokenizer, ids)?;
    Ok((reasoning, answer))
}

/// [`split_answer`] with the close it used. The Responses projection and the
/// reasoning-token count need the same boundary the chat body publishes.
///
/// The text close is decided by [`ember_core::reasoning::reasoning_close`]:
/// the first marker that is not an exact single-backtick inline citation.
/// When this tokenizer carries a close marker as an added token, the marker
/// must also arrive as that added token; a spelling made of ordinary BPE
/// tokens is text, exactly as the frame parser treats its markers.
pub(crate) fn split_answer_close(
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
) -> Result<(
    Option<ember_core::reasoning::ReasoningClose>,
    Option<String>,
    String,
)> {
    let text = tokenizer.decode_visible(ids)?;
    let added = ember_core::reasoning::added_close_offsets(tokenizer, ids);
    split_answer_close_from(tokenizer, ids, &text, added.as_deref())
}

/// [`split_answer_close`] reusing an already-decoded visible string and
/// precomputed added-close offsets.
pub(crate) fn split_answer_close_from(
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    text: &str,
    added: Option<&[usize]>,
) -> Result<(
    Option<ember_core::reasoning::ReasoningClose>,
    Option<String>,
    String,
)> {
    let close = ember_core::reasoning::reasoning_close_with_tokens(text, added);
    if let Some(close) = close {
        let reasoning = text[..close.at].trim_end().to_string();
        let answer = answer_after_marker(text, close.at, close.len);
        return Ok((
            Some(close),
            Some(reasoning).filter(|text| !text.is_empty()),
            answer,
        ));
    }
    let (Some(open), Some(channel_close)) = (
        tokenizer.special_id("<|channel>"),
        tokenizer.special_id("<channel|>"),
    ) else {
        return Ok((None, None, text.to_owned()));
    };
    let Some(at) = ids.iter().position(|id| *id == open) else {
        return Ok((None, None, text.to_owned()));
    };
    let after = &ids[at + 1..];
    let (thought, rest) = match after.iter().position(|id| *id == channel_close) {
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
        None,
        Some(thought).filter(|r| !r.trim().is_empty()),
        tokenizer.decode_visible(rest)?,
    ))
}

/// Owned variant of [`split_answer_close_from`] that moves `text` directly on
/// the common plain-answer path without allocating a duplicate `String`.
pub(crate) fn split_answer_close_owned(
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    text: String,
    added: Option<&[usize]>,
) -> Result<(
    Option<ember_core::reasoning::ReasoningClose>,
    Option<String>,
    String,
)> {
    let close = ember_core::reasoning::reasoning_close_with_tokens(&text, added);
    if let Some(close) = close {
        let reasoning = text[..close.at].trim_end().to_string();
        let answer = answer_after_marker(&text, close.at, close.len);
        return Ok((
            Some(close),
            Some(reasoning).filter(|text| !text.is_empty()),
            answer,
        ));
    }
    let (Some(open), Some(channel_close)) = (
        tokenizer.special_id("<|channel>"),
        tokenizer.special_id("<channel|>"),
    ) else {
        return Ok((None, None, text));
    };
    let Some(at) = ids.iter().position(|id| *id == open) else {
        return Ok((None, None, text));
    };
    let after = &ids[at + 1..];
    let (thought, rest) = match after.iter().position(|id| *id == channel_close) {
        Some(k) => (&after[..k], &after[k + 1..]),
        None => (after, &[][..]),
    };
    let thought = tokenizer.decode_visible(thought)?;
    let thought = thought
        .strip_prefix("thought\n")
        .unwrap_or(&thought)
        .to_string();
    Ok((
        None,
        Some(thought).filter(|r| !r.trim().is_empty()),
        tokenizer.decode_visible(rest)?,
    ))
}

/// The id index of the token that completes UTF-8 byte offset `end_byte` in
/// `tokenizer.decode_visible(ids)`.
///
/// Uses [`ember_core::reasoning::VisibleByteOffset`] so valid UTF-8 runs take
/// the O(1) precomputed length path while an invalid preceding byte sequence
/// matches `decode_visible`'s lossy `U+FFFD` expansion.
pub(crate) fn visible_byte_token_end(
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    end_byte: usize,
) -> Option<usize> {
    if end_byte == 0 {
        return None;
    }
    let mut cursor = ember_core::reasoning::VisibleByteOffset::default();
    for (index, &id) in ids.iter().enumerate() {
        cursor.push_token(tokenizer, id)?;
        if cursor.confirmed_len() >= end_byte {
            return Some(index);
        }
    }
    if cursor.finalized_len()? >= end_byte {
        ids.len().checked_sub(1)
    } else {
        None
    }
}

/// The id index of the token that completes `close`.
///
/// The marker may be split across token boundaries, so the search tracks
/// `decode_visible`'s UTF-8 byte offset and credits every token up to the one
/// that completes it. A close delimiter belongs to the reasoning region: the
/// parser consumes it in that mode, matching the reference decoder's delimiter
/// precedent.
pub(crate) fn close_token_end(
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    close: ember_core::reasoning::ReasoningClose,
) -> Option<usize> {
    visible_byte_token_end(tokenizer, ids, close.end())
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
    let Ok((close, reasoning, _)) = split_answer_close(tokenizer, ids) else {
        return 0;
    };
    reasoning_token_count_from(tokenizer, ids, close, reasoning.is_some(), earliest_close)
}

pub(crate) fn reasoning_token_count_from(
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    close: Option<ember_core::reasoning::ReasoningClose>,
    has_reasoning: bool,
    earliest_close: bool,
) -> usize {
    if !has_reasoning {
        return 0;
    }
    let text_end = close.and_then(|close| close_token_end(tokenizer, ids, close));
    if !earliest_close {
        if let Some(end) = text_end {
            return end + 1;
        }
    }
    let channel_open = tokenizer
        .special_id("<|channel>")
        .and_then(|open| ids.iter().position(|id| *id == open));
    let channel_end = channel_close_index(tokenizer, ids);
    let channel_start = channel_open.unwrap_or(0);
    let text = text_end.map(|end| (0, end));
    let channel = channel_end.map(|end| (channel_start, end));
    let (boundary, from_text) = if earliest_close {
        match (text, channel) {
            (Some(t), Some(c)) if c.1 < t.1 => (Some(c), false),
            (Some(t), _) => (Some(t), true),
            (None, c) => (c, false),
        }
    } else {
        match text {
            Some(t) => (Some(t), true),
            None => (channel, false),
        }
    };
    let Some((start, end)) = boundary else {
        // An opened thinking channel with no close publishes its content as
        // reasoning and answers nothing, exactly as `split_answer` does.
        return channel_open.map_or(0, |open| ids.len() - open);
    };
    if from_text {
        return end.saturating_sub(start) + 1;
    }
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
/// delimiter for `reasoning_token_count` to find. That prefix ends at the first
/// native tool marker (`chat_reply` cuts it there), or at the end of the
/// generated text when no call was opened.
pub(crate) fn text_span_token_end(
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    text: &str,
) -> Option<usize> {
    if text.is_empty() {
        return None;
    }
    let init_cap = ids.len().min(4_096);
    let mut raw = Vec::with_capacity(init_cap.saturating_mul(4));
    let mut ends = Vec::with_capacity(init_cap);
    for &id in ids {
        if tokenizer.is_special(id) {
            if tokenizer.token_bytes_slice(id).is_some_and(|bytes| {
                NATIVE_TOOL_MARKERS
                    .iter()
                    .any(|marker| memchr::memmem::find(bytes, marker.as_bytes()).is_some())
            }) {
                // Any match before this special tool opener ends at or before
                // `raw.len()`, so decoding later tokens cannot affect `bound`
                // or the returned token index.
                break;
            }
        } else if let Some(bytes) = tokenizer.token_bytes_slice(id) {
            raw.extend_from_slice(bytes);
        }
        ends.push(raw.len());
    }
    // Bound the search by the earliest native tool marker (whether emitted as
    // visible text or as a special token), so the same text repeated inside a
    // tool call's name or arguments is never mistaken for the reasoning.
    let mut bound = raw.len();
    for marker in NATIVE_TOOL_MARKERS {
        let search_end = bound
            .saturating_add(marker.len().saturating_sub(1))
            .min(raw.len());
        if let Some(pos) = memchr::memmem::find(&raw[..search_end], marker.as_bytes()) {
            if pos < bound {
                bound = pos;
            }
        }
    }
    // The opener can contain the reasoning text (`<think>hi` contains "hi"
    // inside "think"); the span runs to that bound, so the last match before
    // it is the published content, not a substring of the marker.
    let at = memchr::memmem::rfind(&raw[..bound], text.as_bytes())?;
    let end = at + text.len();
    let pos = ends.partition_point(|&bytes| bytes < end);
    (pos < ends.len()).then_some(pos)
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

/// [`chat_reasoning_tokens_for_reply`] reusing an already-computed close
/// boundary from [`split_answer_close_from`].
pub(crate) fn chat_reasoning_tokens_for_reply_from(
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    close: Option<ember_core::reasoning::ReasoningClose>,
    base_has_reasoning: bool,
    reasoning: Option<&str>,
) -> u64 {
    let Some(reasoning) = reasoning.filter(|text| !text.trim().is_empty()) else {
        return 0;
    };
    let closed =
        reasoning_token_count_from(tokenizer, ids, close, base_has_reasoning, false) as u64;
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
    /// Incremental publication cursors so Ollama NDJSON streaming advances in
    /// O(1) amortized time per token instead of re-decoding the prefix.
    pub(crate) publication: PublicationState,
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
    stream: &mut dyn std::io::Write,
    plan: &protocols::OllamaGeneration,
    delta: &str,
) -> std::io::Result<()> {
    protocols::with_wire_buf(|line| {
        match plan.route {
            protocols::OllamaGenerationRoute::Generate => {
                protocols::write_ollama_generate_chunk_into(
                    line,
                    &plan.model,
                    &plan.created_at,
                    delta,
                );
            }
            protocols::OllamaGenerationRoute::Chat => {
                protocols::write_ollama_chat_chunk_into(line, &plan.model, &plan.created_at, delta);
            }
        }
        stream.write_all(line)?;
        stream.flush()
    })
}

/// A chunk write failure is the client-gone cancellation the rest of the
/// streaming path already handles; no device or protocol failure is inferred
/// from a socket error.
pub(crate) fn stream_ollama_chunk(
    stream: &mut dyn std::io::Write,
    plan: &protocols::OllamaGeneration,
    delta: &str,
) -> Result<()> {
    write_ollama_chunk(stream, plan, delta).map_err(|_| client_gone())
}

/// The terminal `done` object. A failed write is a client-gone cancellation;
/// the caller has already recorded the answer, and the writer only logs.
pub(crate) fn write_ollama_done(stream: &mut dyn std::io::Write, reply: &OllamaReply<'_>) {
    let res = protocols::with_wire_buf(|out| {
        match reply.plan.route {
            protocols::OllamaGenerationRoute::Generate => {
                protocols::write_ollama_generate_done_into(
                    out,
                    &reply.plan.model,
                    &reply.plan.created_at,
                    reply.done_reason,
                    &reply.timing,
                )
            }
            protocols::OllamaGenerationRoute::Chat => protocols::write_ollama_chat_done_into(
                out,
                &reply.plan.model,
                &reply.plan.created_at,
                reply.done_reason,
                &reply.timing,
            ),
        }
        stream.write_all(out)?;
        stream.flush()
    });
    if let Err(e) = res {
        serve_err!("[  warn  ] client left before the Ollama done chunk: {e}");
    }
}

/// A post-header Ollama failure is one `{"error": ...}` line, never a second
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

#[cfg(test)]
mod answer_span_tests {
    use super::*;

    fn legacy_text_span_token_end(
        tokenizer: &ember_core::Tokenizer,
        ids: &[u32],
        text: &str,
    ) -> Option<usize> {
        if text.is_empty() {
            return None;
        }
        let mut raw = Vec::new();
        let mut ends = Vec::with_capacity(ids.len());
        let mut first_special_tool_bound: Option<usize> = None;
        for &id in ids {
            if tokenizer.is_special(id) {
                if first_special_tool_bound.is_none()
                    && tokenizer.token_bytes_slice(id).is_some_and(|bytes| {
                        NATIVE_TOOL_MARKERS.iter().any(|marker| {
                            bytes
                                .windows(marker.len())
                                .any(|window| window == marker.as_bytes())
                        })
                    })
                {
                    first_special_tool_bound = Some(raw.len());
                }
            } else if let Some(bytes) = tokenizer.token_bytes_slice(id) {
                raw.extend_from_slice(bytes);
            }
            ends.push(raw.len());
        }
        let visible_bound = NATIVE_TOOL_MARKERS
            .iter()
            .filter_map(|marker| {
                raw.windows(marker.len())
                    .position(|window| window == marker.as_bytes())
            })
            .min()
            .unwrap_or(raw.len());
        let bound =
            first_special_tool_bound.map_or(visible_bound, |special| visible_bound.min(special));
        let at = raw[..bound]
            .windows(text.len())
            .rposition(|window| window == text.as_bytes())?;
        let end = at + text.len();
        ends.iter().position(|bytes| *bytes >= end)
    }

    #[test]
    fn text_span_token_end_matches_legacy_oracle_and_handles_repetitive_inputs_linearly() {
        let tok = ember_core::Tokenizer::from_json(
            r#"{
                "model": {
                    "type": "WordLevel",
                    "vocab": {
                        "hi": 0,
                        " ": 1,
                        "think": 2,
                        "<tool_call>": 3,
                        "<｜DSML｜": 4,
                        "arg": 5,
                        "aaaa": 6,
                        "b": 7
                    },
                    "unk_token": "hi"
                },
                "added_tokens": [
                    {"id": 8, "content": "<think>", "special": true},
                    {"id": 9, "content": "<tool_call>", "special": true},
                    {"id": 10, "content": "<｜DSML｜function_calls>", "special": true}
                ]
            }"#
            .as_bytes(),
        )
        .expect("test tokenizer");

        // Differential parity across empty, duplicates, special non-tool tokens,
        // both visible tool markers (either order), and both special tool markers.
        let cases: [(&str, Vec<u32>, &str); 10] = [
            ("empty_text", vec![0, 1, 2], ""),
            ("empty_ids", vec![], "hi"),
            ("miss", vec![2, 1, 5], "hi"),
            ("rightmost_in_opener", vec![8, 2, 1, 0, 1, 0], "hi"),
            ("mid_token_match", vec![8, 2], "hi"),
            ("visible_tool_call_first", vec![8, 0, 1, 3, 0, 4, 0], "hi"),
            ("visible_dsml_first", vec![8, 0, 1, 4, 0, 3, 0], "hi"),
            ("special_tool_call", vec![8, 0, 1, 9, 1, 0, 5], "hi"),
            ("special_dsml", vec![8, 0, 1, 10, 1, 0, 5], "hi"),
            ("special_tool_at_start", vec![9, 0, 1, 0], "hi"),
        ];
        for (name, ids, text) in cases {
            assert_eq!(
                text_span_token_end(&tok, &ids, text),
                legacy_text_span_token_end(&tok, &ids, text),
                "mismatch on case {name}"
            );
        }

        // Adversarial repetitive input (16 KiB of 'a's + 4 KiB needle): O(N + M)
        // Two-Way search completes instantaneously on both miss and rightmost hit.
        let mut long_ids = vec![8u32];
        long_ids.extend(std::iter::repeat_n(6u32, 4_096)); // 16,384 'a' bytes
        long_ids.push(7); // 'b' at index 4_097
        long_ids.extend(std::iter::repeat_n(6u32, 1_024));
        long_ids.push(10); // special DSML tool opener at 5_122
        long_ids.extend(std::iter::repeat_n(6u32, 8_192)); // huge tool call body skipped on break

        let mut hit_needle = "a".repeat(4_096);
        hit_needle.push('b');
        assert_eq!(
            text_span_token_end(&tok, &long_ids, &hit_needle),
            Some(4_097)
        );

        let mut miss_needle = "a".repeat(4_096);
        miss_needle.push('c');
        assert_eq!(text_span_token_end(&tok, &long_ids, &miss_needle), None);
    }
}
