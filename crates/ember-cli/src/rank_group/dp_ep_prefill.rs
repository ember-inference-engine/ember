//! Heterogeneous DP-EP prefill wave election and EP collective strip policy.
//!
//! Covers single-strip (`ep_hetero_recv_tokens`) and two-strip TBO
//! (`ep_tbo_hetero_recv_tokens`, `ep_prefill_tbo_min_tokens`) wave formation
//! for both single-lane (`Prefill`) and multi-request packed (`PackedPrefill`)
//! anchors across `FullMainOnly` and `EncoderOnly` collective classes.

use super::{
    dp_ep_step_fingerprint, DpEpRankAction, DpEpRankStepReport, DpEpStepDecision, DpEpStepKind,
};

/// Matches `decoder.py:_choose_ep_strip_tokens` and `bootstrap.py`
/// (`EP_MAX_LOCAL_TOKENS = 4096`, `EP_PING_PONG_MAX_LOCAL_TOKENS = 2048`):
/// a graph executes a single EP collective strip per MoE layer iff its token
/// capacity stays within the non-stripped limit.
pub(super) fn ep_single_strip(capacity: usize, ep_ping_pong: bool) -> bool {
    if ep_ping_pong {
        capacity < 2048
    } else {
        capacity <= 4096
    }
}

/// Default decoder-suffix sliding window (`decoder_prefill.py:decoder_suffix_capacity`).
const DECODER_SUFFIX_WINDOW: usize = 128;

/// EP collective strip count signature across YOCO encoder layers (`0..20`) and
/// decoder suffix layers (`20..40`, `0` for `EncoderOnly` graphs).
///
/// Under `--dp-ep-prefill-tbo` (`ep_prefill_tbo_min_tokens = 1024`), single-lane
/// `terminal_prefill{1024..4096}` and `packed-terminal-prefill-b{2,4}-*` pack
/// their decoder suffix to `<= 512` tokens (`(2, 1)` = 60 EP collectives), while
/// `packed-terminal-prefill-b{8,16}-*` (`p >= 1024`) keep `>= 1024` decoder-suffix
/// tokens (`(2, 2)` = 80 EP collectives, switching suffix layers to `prefill_ep_runtime`).
/// Ranks in a heterogeneous wave must match **both** `encoder` and `suffix` strip
/// counts or layer 20 deadlocks in PCIe EP All-to-All.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PrefillStripSig {
    pub(crate) encoder: u8,
    pub(crate) suffix: u8,
}

/// Parse compact `packed-terminal-prefill-b{B}-w{W}-p{P}[-no-mtp]` into `(B, W, P)`.
fn parse_compact_packed_terminal_shape(graph: &str) -> Option<(usize, usize, usize)> {
    let logical = graph
        .strip_prefix(ember_core::NARROW_GRAPH_PREFIX)
        .unwrap_or(graph);
    let rest = logical.strip_prefix("packed-terminal-prefill-")?;
    let rest = rest.strip_suffix("-no-mtp").unwrap_or(rest);
    let mut parts = rest.split('-');
    let b = parts.next()?.strip_prefix('b')?.parse::<usize>().ok()?;
    let w = parts.next()?.strip_prefix('w')?.parse::<usize>().ok()?;
    let p = parts.next()?.strip_prefix('p')?.parse::<usize>().ok()?;
    if parts.next().is_some() || b == 0 || w == 0 || p == 0 {
        return None;
    }
    Some((b, w, p))
}

/// Parse legacy `terminal_packed_prefill{B}x{P}[-no-mtp]` into `(B, P)`.
fn parse_legacy_packed_terminal_shape(graph: &str) -> Option<(usize, usize)> {
    let logical = graph
        .strip_prefix(ember_core::NARROW_GRAPH_PREFIX)
        .unwrap_or(graph);
    let rest = logical.strip_prefix("terminal_packed_prefill")?;
    let rest = rest.strip_suffix("-no-mtp").unwrap_or(rest);
    let (b_str, p_str) = rest.split_once('x')?;
    let b = b_str.parse::<usize>().ok()?;
    let p = p_str.parse::<usize>().ok()?;
    if b == 0 || p == 0 {
        return None;
    }
    Some((b, p))
}

/// Exact decoder-suffix token count executed by layers `20..40` of a terminal
/// prefill graph, mirroring `decoder_prefill.py:decoder_suffix_capacity(window=128)`.
fn terminal_prefill_suffix_tokens(graph: &str, capacity: usize) -> usize {
    if let Some((batch, req_tokens, packed_tokens)) = parse_compact_packed_terminal_shape(graph) {
        if batch <= 1 {
            return packed_tokens.min(DECODER_SUFFIX_WINDOW);
        }
        if packed_tokens <= DECODER_SUFFIX_WINDOW {
            return packed_tokens;
        }
        if req_tokens > DECODER_SUFFIX_WINDOW {
            return packed_tokens.min(batch.saturating_mul(DECODER_SUFFIX_WINDOW));
        }
        // `req_tokens <= window`: `decoder_suffix_capacity` returns 0 (no suffix
        // packing), so decoder suffix layers execute all `packed_tokens`.
        return packed_tokens;
    }
    if let Some((batch, packed_tokens)) = parse_legacy_packed_terminal_shape(graph) {
        if batch <= 1 {
            return packed_tokens.min(DECODER_SUFFIX_WINDOW);
        }
        if packed_tokens <= DECODER_SUFFIX_WINDOW {
            return packed_tokens;
        }
        return packed_tokens.min(batch.saturating_mul(DECODER_SUFFIX_WINDOW));
    }
    if crate::prefill_policy::is_packed_prefill(graph) {
        // Conservative fail-closed fallback for any unknown packed terminal name.
        return capacity;
    }
    // Single-lane `terminal_prefill{C}`: `batch == 1` packs suffix to `window = 128`.
    capacity.min(DECODER_SUFFIX_WINDOW)
}

/// Package-signed EP collective strip classification and per-strip receive
/// budget policy for lockstep heterogeneous DP-EP wave election.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct EpStripPolicy {
    pub(super) ep_ping_pong: bool,
    pub(super) ep_max_local_tokens: usize,
    pub(super) ep_tbo_hetero_recv_tokens: usize,
    pub(super) ep_prefill_tbo_min_tokens: usize,
    pub(super) ep_coexec_prefill_max_tokens: usize,
}

impl EpStripPolicy {
    pub(crate) fn from_reports(reports: &[DpEpRankStepReport]) -> Self {
        let ep_ping_pong = reports.iter().any(|r| r.ep_ping_pong);
        let ep_max_local_tokens = reports
            .iter()
            .filter(|r| r.ep_max_local_tokens > 0)
            .map(|r| r.ep_max_local_tokens)
            .min()
            .unwrap_or(0);
        let ep_tbo_hetero_recv_tokens = reports
            .iter()
            .map(|r| r.ep_tbo_hetero_recv_tokens)
            .min()
            .unwrap_or(0);
        let ep_prefill_tbo_min_tokens = reports
            .iter()
            .filter(|r| r.ep_prefill_tbo_min_tokens > 0)
            .map(|r| r.ep_prefill_tbo_min_tokens)
            .min()
            .unwrap_or(0);
        let ep_coexec_prefill_max_tokens = reports
            .iter()
            .map(|r| r.ep_coexec_prefill_max_tokens)
            .min()
            .unwrap_or(0);
        Self {
            ep_ping_pong,
            ep_max_local_tokens,
            ep_tbo_hetero_recv_tokens,
            ep_prefill_tbo_min_tokens,
            ep_coexec_prefill_max_tokens,
        }
    }

    /// True when a prefill graph of `capacity` tokens executes a single EP
    /// collective strip per MoE layer.
    #[inline]
    pub(super) fn is_single_strip(self, capacity: usize) -> bool {
        if self.is_two_strip_prefill(capacity) {
            return false;
        }
        self.is_single_strip_non_prefill_base(capacity)
    }

    /// Base single-strip check against `ep_max_local_tokens` (or legacy
    /// `ep_single_strip`), without applying `--dp-ep-prefill-tbo`.
    #[inline]
    fn is_single_strip_non_prefill_base(self, capacity: usize) -> bool {
        if self.ep_max_local_tokens > 0 {
            capacity <= self.ep_max_local_tokens
        } else {
            ep_single_strip(capacity, self.ep_ping_pong)
        }
    }

    /// True when a non-prefill graph (dense decode, width-one spec, or split
    /// verifier) of `capacity` tokens executes a single EP collective strip
    /// per MoE layer.
    ///
    /// `--dp-ep-prefill-tbo` only splits `mode == "prefill"` graphs
    /// (`decoder.py:_dp_ep_tbo_strip_plan`), while clamping the shared manifest
    /// `ep_max_local_tokens` down to `ep_prefill_tbo_min_tokens - 1` (`1023`).
    /// When `dp_ep_verify_tbo` is NOT active (`ep_max_local_tokens > 626`,
    /// equal to `ep_prefill_tbo_min_tokens - 1`), any non-prefill graph within
    /// the manifest-proven primary EP slab ceiling (`ep_coexec_prefill_max_tokens`,
    /// which is bounded by `ep_slab_max_local_tokens`) still executes 1 EP
    /// strip and may pair with single-strip `coexec_prefill*` / decode waves.
    /// Verify-TBO packages clamp `ep_max_local_tokens <= 626` and fail closed.
    #[inline]
    pub(super) fn is_single_strip_non_prefill(self, capacity: usize) -> bool {
        const VERIFY_TBO_CEILING: usize = 626;
        if self.ep_max_local_tokens > 0 {
            let cap = if self.ep_prefill_tbo_min_tokens > VERIFY_TBO_CEILING + 1
                && self.ep_max_local_tokens == self.ep_prefill_tbo_min_tokens - 1
            {
                self.ep_max_local_tokens
                    .max(self.ep_coexec_prefill_max_tokens)
            } else {
                self.ep_max_local_tokens
            };
            capacity <= cap
        } else {
            ep_single_strip(capacity, self.ep_ping_pong)
        }
    }

    /// True when a prefill graph of `capacity` tokens executes two EP strips
    /// per MoE layer under `--dp-ep-prefill-tbo`.
    #[inline]
    pub(super) fn is_two_strip_prefill(self, capacity: usize) -> bool {
        self.ep_prefill_tbo_min_tokens > 0
            && capacity >= self.ep_prefill_tbo_min_tokens
            && capacity.is_multiple_of(2)
    }

    /// Strip count (`Some(1)` or `Some(2)`) for a prefill graph of `capacity`
    /// tokens, or `None` when homogeneous-only.
    #[inline]
    pub(super) fn prefill_strips(self, capacity: usize) -> Option<u8> {
        if self.is_two_strip_prefill(capacity) {
            Some(2)
        } else if self.is_single_strip(capacity) {
            Some(1)
        } else {
            None
        }
    }

    /// Graph-aware strip count: signed co-execution prefill families
    /// (`coexec_prefill*`, `coexec_terminal_prefill*`, and
    /// `coexec_packed_terminal_prefill-*`) always execute 1 EP strip
    /// (`FullMainOnly`, base wire codecs) even on `--dp-ep-prefill-tbo`
    /// packages where `ep_max_local_tokens < T`, provided
    /// `0 < T <= ep_coexec_prefill_max_tokens`.
    #[inline]
    pub(super) fn prefill_strips_for_graph(self, graph: &str, capacity: usize) -> Option<u8> {
        if crate::prefill_policy::is_coexec_prefill(graph)
            || crate::prefill_policy::is_coexec_packed_terminal_prefill(graph)
        {
            return (self.ep_coexec_prefill_max_tokens > 0
                && capacity > 0
                && capacity <= self.ep_coexec_prefill_max_tokens)
                .then_some(1);
        }
        self.prefill_strips(capacity)
    }

    /// Full `(encoder, suffix)` EP collective strip signature for a prefill
    /// graph of `capacity` tokens (`complete == true` = `FullMainOnly` running
    /// encoder + decoder suffix layers, `false` = `EncoderOnly`).
    #[inline]
    pub(crate) fn prefill_strip_sig(
        self,
        graph: &str,
        capacity: usize,
        complete: bool,
    ) -> Option<PrefillStripSig> {
        let encoder = self.prefill_strips_for_graph(graph, capacity)?;
        if !complete
            || crate::prefill_policy::is_coexec_prefill(graph)
            || crate::prefill_policy::is_coexec_packed_terminal_prefill(graph)
        {
            return Some(PrefillStripSig {
                encoder,
                suffix: if complete { 1 } else { 0 },
            });
        }
        let suffix_tokens = terminal_prefill_suffix_tokens(graph, capacity);
        let suffix = self.prefill_strips(suffix_tokens)?;
        Some(PrefillStripSig { encoder, suffix })
    }

    /// Per-strip heterogeneous EP receive budget for a `strips`-strip wave.
    #[inline]
    pub(super) fn strip_budget(self, strips: u8, hetero_cap: usize) -> usize {
        match strips {
            1 => hetero_cap,
            2 => self.ep_tbo_hetero_recv_tokens,
            _ => 0,
        }
    }

    /// Per-strip worst-case token cost for `tokens` live rows in a `capacity`
    /// prefill graph (`min(tokens, capacity / 2)` on two-strip TBO waves since
    /// strip 0 takes `min(tokens, S)` and strip 1 takes `tokens - strip0 <= strip0`).
    #[inline]
    pub(super) fn strip_token_cost(self, strips: u8, tokens: usize, capacity: usize) -> usize {
        match strips {
            2 => tokens.min(capacity / 2),
            _ => tokens,
        }
    }
}

fn zero_live_anchor_for<'a>(
    r: &'a DpEpRankStepReport,
    win_complete: bool,
    win_sig: PrefillStripSig,
    fallback: &'a str,
) -> &'a str {
    let preferred = match (win_sig.encoder, win_sig.suffix, win_complete) {
        (2, 1, true) => r.zero_live_full_main_two_strip_graph.as_deref(),
        // `zero_live_full_main_two_strip_graph` is single-lane `(2, 1)`; a `(2, 2)`
        // two-strip-suffix packed terminal prefill must use its own `(2, 2)` fallback.
        (2, 2, true) => None,
        (2, _, false) => r.zero_live_encoder_two_strip_graph.as_deref(),
        (_, _, true) => r.zero_live_full_main_graph.as_deref(),
        (_, _, false) => r.zero_live_encoder_graph.as_deref(),
    };
    preferred.unwrap_or(fallback)
}

/// Finalize unassigned ranks in a heterogeneous prefill wave in two strict
/// priority passes before falling back to [`DpEpRankAction::ZeroLive`]:
///
/// 1. **Pass 3a (native idle-graph rows):** Across ALL unassigned continuous
///    ranks first, rescue any exact-fit `c.native` candidate targeting
///    `idle_graph` within `remaining` strip budget so native rows always take
///    priority over padded upcasts when budget is tight.
/// 2. **Pass 3b (compatible `!c.native` upcast rescue):** For continuous ranks
///    still unassigned after Pass 3a, rescue the smallest-capacity compatible
///    `!c.native` upcast candidate matching `(win_complete, win_sig)` within
///    `remaining` strip budget (e.g. upgrading a ready `< 1024`-token tool
///    output onto two-strip TBO `terminal_prefill1024` / `prefill1024`). On
///    single-strip `FullMainOnly` waves (`single_strip_full_main == true`),
///    ranks carrying active speculative lanes (`r.spec_lanes > 0`) stay
///    `ZeroLive` so `try_upgrade_hetero_to_split` can still overlap multi-token
///    `SplitVerify` on them.
#[allow(clippy::too_many_arguments)]
fn finalize_hetero_zero_live_actions(
    reports: &[DpEpRankStepReport],
    actions: &mut [Option<DpEpRankAction>],
    local_live_tokens: &mut [usize],
    winner_graph: &str,
    win_complete: bool,
    win_sig: PrefillStripSig,
    win_strips: u8,
    single_strip_full_main: bool,
    mut remaining: usize,
    strip_policy: EpStripPolicy,
) -> Vec<DpEpRankAction> {
    // Pass 3a: native exact-fit idle-graph rows across all unassigned ranks.
    if remaining > 0 {
        for (rank, r) in reports.iter().enumerate() {
            if actions[rank].is_some() || !r.continuous || remaining == 0 {
                continue;
            }
            let idle_graph = zero_live_anchor_for(r, win_complete, win_sig, winner_graph);
            if let Some(c) = r.prefill_candidates.iter().find(|c| {
                c.native
                    && c.graph == idle_graph
                    && c.complete == win_complete
                    && strip_policy.prefill_strip_sig(&c.graph, c.capacity, win_complete)
                        == Some(win_sig)
                    && strip_policy.strip_token_cost(win_strips, c.tokens.max(1), c.capacity)
                        <= remaining
            }) {
                let tokens = c.tokens.max(1);
                let cost = strip_policy.strip_token_cost(win_strips, tokens, c.capacity);
                remaining -= cost;
                local_live_tokens[rank] = tokens;
                actions[rank] = Some(DpEpRankAction::Prefill(c.graph.clone()));
            }
        }
    }

    // Pass 3b: compatible `!c.native` upcast rescue for remaining unassigned ranks.
    if remaining > 0 {
        for (rank, r) in reports.iter().enumerate() {
            if actions[rank].is_some() || !r.continuous || remaining == 0 {
                continue;
            }
            if single_strip_full_main && r.spec_lanes > 0 {
                continue;
            }
            let idle_graph = zero_live_anchor_for(r, win_complete, win_sig, winner_graph);
            if let Some(c) = r
                .prefill_candidates
                .iter()
                .filter(|c| {
                    !c.native
                        && c.complete == win_complete
                        && strip_policy.prefill_strip_sig(&c.graph, c.capacity, win_complete)
                            == Some(win_sig)
                        && strip_policy.strip_token_cost(win_strips, c.tokens.max(1), c.capacity)
                            <= remaining
                })
                .max_by(|a, b| {
                    (
                        std::cmp::Reverse(a.capacity),
                        a.graph == idle_graph,
                        a.tokens,
                        a.graph.as_str(),
                    )
                        .cmp(&(
                            std::cmp::Reverse(b.capacity),
                            b.graph == idle_graph,
                            b.tokens,
                            b.graph.as_str(),
                        ))
                })
            {
                let tokens = c.tokens.max(1);
                let cost = strip_policy.strip_token_cost(win_strips, tokens, c.capacity);
                remaining -= cost;
                local_live_tokens[rank] = tokens;
                actions[rank] = Some(DpEpRankAction::Prefill(c.graph.clone()));
            }
        }
    }

    reports
        .iter()
        .enumerate()
        .map(|(rank, r)| {
            actions[rank].take().unwrap_or_else(|| {
                let idle_graph = zero_live_anchor_for(r, win_complete, win_sig, winner_graph);
                DpEpRankAction::ZeroLive(idle_graph.to_string())
            })
        })
        .collect()
}

/// Select the best fitting packed prefill offer on `r` matching collective
/// class (`win_complete`) and `(encoder, suffix)` strip signature (`win_sig`)
/// within `remaining` strip-budget tokens. Returns `(graph, actual_live_tokens, strip_cost)`.
fn best_matching_packed_offer<'a>(
    r: &'a DpEpRankStepReport,
    win_complete: bool,
    win_sig: PrefillStripSig,
    remaining: usize,
    strip_policy: EpStripPolicy,
) -> Option<(String, usize, usize, bool)> {
    let mut best: Option<(bool, usize, usize, &'a str, usize)> = None;
    let mut consider = |graph: &'a str, capacity: usize, tokens: usize, interactive: bool| {
        if crate::prefill_policy::is_terminal_prefill(graph) != win_complete
            || strip_policy.prefill_strip_sig(graph, capacity, win_complete) != Some(win_sig)
        {
            return;
        }
        let toks = tokens.max(1);
        let cost = strip_policy.strip_token_cost(win_sig.encoder, toks, capacity);
        if cost > remaining {
            return;
        }
        let replace = match best {
            None => true,
            Some((bi, bt, bc, bg, _)) => (interactive, toks, capacity, graph) > (bi, bt, bc, bg),
        };
        if replace {
            best = Some((interactive, toks, capacity, graph, cost));
        }
    };
    if let Some(p) = r.packed_prefill.as_ref() {
        consider(
            &p.graph,
            p.capacity as usize,
            p.tokens,
            crate::dp_ep_schedule::packed_trigger_is_interactive(r),
        );
    }
    for (idx, c) in r.packed_prefill_candidates.iter().enumerate() {
        consider(
            &c.graph,
            c.capacity,
            c.tokens,
            crate::dp_ep_schedule::packed_candidate_is_interactive(r, idx),
        );
    }
    best.map(|(interactive, toks, _, graph, cost)| (graph.to_owned(), toks, cost, interactive))
}

/// Try to form a deadlock-free [`DpEpStepKind::HeteroMain`] step anchored by
/// the winning single-lane prefill's collective class (`win_complete`:
/// `true` = `FullMainOnly`, `false` = `EncoderOnly`) and strip signature (`(1, 1)`
/// / `(1, 0)` under `ep_hetero_recv_tokens`, or `(2, 1)` / `(2, 0)` under
/// `ep_tbo_hetero_recv_tokens`).
#[allow(clippy::too_many_arguments)]
pub(super) fn try_decide_hetero_prefill(
    reports: &[DpEpRankStepReport],
    generation: u64,
    world_step: u64,
    winner_graph: &str,
    win_cap: usize,
    win_complete: bool,
    hetero_cap: usize,
    strip_policy: EpStripPolicy,
) -> Option<DpEpStepDecision> {
    let win_sig = strip_policy.prefill_strip_sig(winner_graph, win_cap, win_complete)?;
    let win_strips = win_sig.encoder;
    let single_strip_full_main = win_complete
        && win_sig
            == PrefillStripSig {
                encoder: 1,
                suffix: 1,
            };
    let strip_budget = strip_policy.strip_budget(win_strips, hetero_cap);
    if strip_budget == 0 {
        return None;
    }
    let world = reports.len();
    let continuous = reports.iter().any(|r| r.continuous);
    let decode_active = continuous && crate::dp_ep_schedule::has_runnable_decode(reports);
    let rescue_active = continuous && crate::dp_ep_schedule::hetero_prefill_rescue_active(reports);
    let allow_interactive_jump =
        continuous && crate::dp_ep_schedule::interactive_prefill_jump_ahead_active(reports);
    // Require the triggering rank's native winning prefill to fit strictly
    // inside `strip_budget`; oversized chunks cleanly stay on the homogeneous
    // path where `default_max_ep = W * chunk` covers them.
    let trigger_rank = reports
        .iter()
        .enumerate()
        .filter_map(|(rank, r)| {
            r.prefill_candidates
                .iter()
                .enumerate()
                .filter(|(_, c)| c.native && c.graph == winner_graph && c.complete == win_complete)
                .map(|(idx, c)| {
                    let wait = crate::dp_ep_schedule::candidate_wait(r, idx);
                    let interactive = crate::dp_ep_schedule::candidate_is_interactive(r, idx);
                    let interactive_jump = allow_interactive_jump && interactive;
                    let starved =
                        rescue_active && wait >= crate::dp_ep_schedule::DP_EP_PREFILL_STARVE_STEPS;
                    (
                        interactive_jump,
                        starved,
                        if starved { wait } else { 0 },
                        interactive,
                        wait,
                        c.tokens.max(1),
                        std::cmp::Reverse(rank),
                    )
                })
                .max()
                .map(|(ij, st, sw, inter, wait, toks, _)| (rank, ij, st, sw, inter, wait, toks))
        })
        .max_by_key(|&(rank, ij, st, sw, inter, wait, toks)| {
            (ij, st, sw, inter, wait, toks, std::cmp::Reverse(rank))
        })
        .map(|(rank, _, _, _, _, _, toks)| (rank, toks))?;
    if strip_policy.strip_token_cost(win_strips, trigger_rank.1, win_cap) > strip_budget {
        return None;
    }

    let mut actions: Vec<Option<DpEpRankAction>> = vec![None; world];
    let mut local_live_tokens: Vec<usize> = vec![0; world];
    let mut remaining = strip_budget;

    // Pass 1: assign the triggering rank (locked to `winner_graph`) and any
    // sibling ranks with native same-strip prefills of the exact same
    // collective class (`win_complete`) and strip signature (`win_sig`),
    // honoring bounded `8:1` interactive jump-ahead, starvation rescue, and
    // shortest-completing-first ordering on active-decode `FullMainOnly` steps.
    struct HeteroPrefillRank {
        rank: usize,
        graph: String,
        toks: usize,
        cost: usize,
        interactive_jump: bool,
        starved: bool,
        starved_wait: u32,
        interactive: bool,
        cap_order: usize,
        wait: u32,
    }
    let mut prefill_ranks: Vec<HeteroPrefillRank> = reports
        .iter()
        .enumerate()
        .filter_map(|(rank, r)| {
            let picked = if rank == trigger_rank.0 {
                r.prefill_candidates.iter().enumerate().find(|(_, c)| {
                    c.native
                        && c.graph == winner_graph
                        && c.complete == win_complete
                        && strip_policy.prefill_strip_sig(&c.graph, c.capacity, win_complete)
                            == Some(win_sig)
                })
            } else {
                r.prefill_candidates
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| {
                        c.native
                            && c.complete == win_complete
                            && strip_policy.prefill_strip_sig(&c.graph, c.capacity, win_complete)
                                == Some(win_sig)
                    })
                    .max_by(|&(ai, a), &(bi, b)| {
                        let aw = crate::dp_ep_schedule::candidate_wait(r, ai);
                        let bw = crate::dp_ep_schedule::candidate_wait(r, bi);
                        let a_inter = crate::dp_ep_schedule::candidate_is_interactive(r, ai);
                        let b_inter = crate::dp_ep_schedule::candidate_is_interactive(r, bi);
                        let a_jump = allow_interactive_jump && a_inter;
                        let b_jump = allow_interactive_jump && b_inter;
                        let a_starved = rescue_active
                            && aw >= crate::dp_ep_schedule::DP_EP_PREFILL_STARVE_STEPS;
                        let b_starved = rescue_active
                            && bw >= crate::dp_ep_schedule::DP_EP_PREFILL_STARVE_STEPS;
                        let a_cap = crate::dp_ep_schedule::hetero_capacity_order(
                            a.capacity,
                            a.complete,
                            decode_active,
                        );
                        let b_cap = crate::dp_ep_schedule::hetero_capacity_order(
                            b.capacity,
                            b.complete,
                            decode_active,
                        );
                        (
                            a_jump,
                            a_starved,
                            if a_starved { aw } else { 0 },
                            a_inter,
                            a_cap,
                            aw,
                            a.tokens,
                            a.graph.as_str(),
                        )
                            .cmp(&(
                                b_jump,
                                b_starved,
                                if b_starved { bw } else { 0 },
                                b_inter,
                                b_cap,
                                bw,
                                b.tokens,
                                b.graph.as_str(),
                            ))
                    })
            };
            picked.map(|(idx, c)| {
                let wait = crate::dp_ep_schedule::candidate_wait(r, idx);
                let interactive = crate::dp_ep_schedule::candidate_is_interactive(r, idx);
                let interactive_jump = allow_interactive_jump && interactive;
                let starved =
                    rescue_active && wait >= crate::dp_ep_schedule::DP_EP_PREFILL_STARVE_STEPS;
                let cap_order = crate::dp_ep_schedule::hetero_capacity_order(
                    c.capacity,
                    c.complete,
                    decode_active,
                );
                let toks = c.tokens.max(1);
                let cost = strip_policy.strip_token_cost(win_strips, toks, c.capacity);
                HeteroPrefillRank {
                    rank,
                    graph: c.graph.clone(),
                    toks,
                    cost,
                    interactive_jump,
                    starved,
                    starved_wait: if starved { wait } else { 0 },
                    interactive,
                    cap_order,
                    wait,
                }
            })
        })
        .collect();
    prefill_ranks.sort_by(|a, b| {
        (b.rank == trigger_rank.0)
            .cmp(&(a.rank == trigger_rank.0))
            .then_with(|| b.interactive_jump.cmp(&a.interactive_jump))
            .then_with(|| b.starved.cmp(&a.starved))
            .then_with(|| b.starved_wait.cmp(&a.starved_wait))
            .then_with(|| b.interactive.cmp(&a.interactive))
            .then_with(|| b.cap_order.cmp(&a.cap_order))
            .then_with(|| b.wait.cmp(&a.wait))
            .then_with(|| b.toks.cmp(&a.toks))
            .then_with(|| a.rank.cmp(&b.rank))
    });
    for entry in prefill_ranks {
        let HeteroPrefillRank {
            rank,
            graph,
            toks,
            cost,
            ..
        } = entry;
        if cost <= remaining {
            actions[rank] = Some(DpEpRankAction::Prefill(graph));
            local_live_tokens[rank] = toks;
            remaining -= cost;
        }
    }

    // Pass 1.5: unassigned sibling ranks that hold a matching-class,
    // matching-strip packed prefill (e.g. auto-packed peers or peers bypassed
    // when a starved single-lane prefill preempted packed election) ride in
    // the same collective instead of sitting ZeroLive. On single-strip
    // `FullMainOnly` waves, unassigned prefill-only siblings can also ride via
    // a fitting `coexec_prefill{T}` offer without crowding out sibling decode.
    let mut coexec_pacer: Option<CoexecItlPacer> = None;
    for (rank, r) in reports.iter().enumerate() {
        if actions[rank].is_some() {
            continue;
        }
        if let Some((graph, toks, cost, _)) =
            best_matching_packed_offer(r, win_complete, win_sig, remaining, strip_policy)
        {
            actions[rank] = Some(DpEpRankAction::PackedPrefill(graph));
            local_live_tokens[rank] = toks;
            remaining -= cost;
            continue;
        }
        if single_strip_full_main
            && strip_policy.ep_coexec_prefill_max_tokens > 0
            && !r.coexec_prefill_candidates.is_empty()
            && !rank_has_single_strip_decode(r, strip_policy)
        {
            let reserve = sibling_decode_reserve(reports, &actions, rank, strip_policy);
            let max_cost = remaining.saturating_sub(reserve);
            let pacer = coexec_pacer.get_or_insert_with(|| {
                CoexecItlPacer::from_reports(reports, &local_live_tokens, strip_policy)
            });
            if let Some((graph, toks)) = best_coexec_offer(
                r,
                max_cost,
                strip_policy,
                decode_active,
                rescue_active,
                allow_interactive_jump,
                pacer,
            ) {
                actions[rank] = Some(DpEpRankAction::Prefill(graph));
                local_live_tokens[rank] = toks;
                remaining -= toks;
            }
        }
    }

    // Pass 2 (single-strip `FullMainOnly` only!): overlap dense `decode*` or
    // width-1 `speculative*x1` (`self.draft = None`, 0 draft collective calls,
    // exact 40 main MoE layers) on sibling ranks that have no matching prefill
    // ready. NEVER mix decode/speculative with `EncoderOnly` or two-strip TBO
    // prefills!
    if single_strip_full_main {
        for (rank, r) in reports.iter().enumerate() {
            if actions[rank].is_some() {
                continue;
            }
            if r.decode_lanes > 0 {
                if let Some(ref g) = r.decode_graph {
                    let toks = r.decode_tokens.max(r.decode_lanes);
                    if strip_policy.is_single_strip_non_prefill(toks) && toks <= remaining {
                        actions[rank] = Some(DpEpRankAction::Decode(g.clone()));
                        local_live_tokens[rank] = toks;
                        remaining -= toks;
                        continue;
                    }
                }
            }
            if r.spec_lanes > 0 && (!r.native_masked_spec || r.width_one_masked_ok) {
                if let Some(ref g) = r.spec_width_one_graph {
                    let toks = r.spec_lanes;
                    if strip_policy.is_single_strip_non_prefill(toks) && toks <= remaining {
                        actions[rank] = Some(DpEpRankAction::SpecWidthOne(g.clone()));
                        local_live_tokens[rank] = toks;
                        remaining -= toks;
                    }
                }
            }
        }
    }

    // A sibling whose single-strip dense decode fitted the wire but not the
    // leftover budget loses that graph: it runs width-one speculation if that
    // still fits, else a zero-live graph. Its dense decode is parked either
    // way. Counted here, before the idle pass, and only beside a single-strip
    // complete owner: next to an encoder-only or two-strip TBO prefill nothing
    // may mix, whatever the budget.
    let parked_decode = if single_strip_full_main {
        reports
            .iter()
            .zip(&actions)
            .filter(|(report, action)| {
                let rows = report.decode_tokens.max(report.decode_lanes);
                !matches!(
                    action,
                    Some(
                        DpEpRankAction::Prefill(_)
                            | DpEpRankAction::PackedPrefill(_)
                            | DpEpRankAction::Decode(_)
                    )
                ) && report.decode_lanes > 0
                    && report.decode_graph.is_some()
                    && strip_policy.is_single_strip_non_prefill(rows)
            })
            .count()
    } else {
        0
    };

    // Mixing idle graphs is not worth an extra collective. If every active
    // action still runs the winner, a homogeneous launch can also serve the
    // native owners parked solely by the mixed-graph receive budget.
    if actions
        .iter()
        .flatten()
        .all(|action| matches!(action, DpEpRankAction::Prefill(graph) if graph == winner_graph))
        && reports.iter().zip(&actions).any(|(report, action)| {
            action.is_none()
                && report
                    .prefill_candidates
                    .iter()
                    .any(|c| c.native && c.graph == winner_graph)
        })
    {
        return None;
    }

    // A continuous owner can have a second native row for the very graph it
    // would otherwise run empty, and any unassigned rank can rescue a
    // compatible `!c.native` upcast candidate (e.g. a `< 1024`-token tool
    // output riding in a two-strip TBO `terminal_prefill1024` / `prefill1024`
    // collective instead of running `ZeroLive`). Use only capacity left after
    // native prefills, packed offers, and live decode.
    let per_rank_actions = finalize_hetero_zero_live_actions(
        reports,
        &mut actions,
        &mut local_live_tokens,
        winner_graph,
        win_complete,
        win_sig,
        win_strips,
        single_strip_full_main,
        remaining,
        strip_policy,
    );

    // If every rank ended up running `winner_graph` with only Prefill/ZeroLive,
    // prefer the standard homogeneous `Prefill` decision (keeps exact gate labels
    // identical to homogeneous DP4-EP4 when no heterogeneity occurred).
    let is_homogeneous = per_rank_actions.iter().all(|a| {
        a.graph() == winner_graph
            && matches!(a, DpEpRankAction::Prefill(_) | DpEpRankAction::ZeroLive(_))
    });
    if is_homogeneous {
        return None;
    }

    let gate_label = format!(
        "hetero:{}",
        per_rank_actions
            .iter()
            .map(DpEpRankAction::graph)
            .collect::<Vec<_>>()
            .join("|")
    );
    let active_ranks = local_live_tokens.iter().map(|&t| t > 0).collect();
    let fingerprint = dp_ep_step_fingerprint(5, world_step, &gate_label, &local_live_tokens);
    Some(DpEpStepDecision {
        kind: DpEpStepKind::HeteroMain,
        generation,
        world_step,
        graph: gate_label,
        per_rank_actions,
        local_live_tokens,
        active_ranks,
        fingerprint,
        split_midpoint_verify: None,
        hetero_parked_decode: parked_decode,
        fleet_live_lanes: 0,
        hetero_split: None,
        cp_prefill: None,
    })
}

/// Try to form a deadlock-free [`DpEpStepKind::HeteroMain`] step anchored by a
/// packed prefill (`terminal_packed_prefill*` / `packed-terminal-prefill*` for
/// `FullMainOnly`, or `packed_prefill*` / `packed-prefill-*` for `EncoderOnly`),
/// supporting both single-strip (`ep_hetero_recv_tokens`) and two-strip TBO
/// (`ep_tbo_hetero_recv_tokens`) waves.
///
/// Unassigned sibling ranks run their own matching-class, matching-strip packed
/// or single-lane prefill (and, on single-strip `FullMainOnly` waves only,
/// dense decode or width-1 speculation) instead of sitting zero-live idle.
/// Oversized homogeneous 4×4K packed waves whose summed strip cost exceeds
/// `strip_budget` return `None` to rescue onto homogeneous `PackedPrefill`.
pub(super) fn try_decide_hetero_packed_prefill(
    reports: &[DpEpRankStepReport],
    generation: u64,
    world_step: u64,
    winner_graph: &str,
    packed_live_tokens: &[usize],
    hetero_cap: usize,
    strip_policy: EpStripPolicy,
) -> Option<DpEpStepDecision> {
    let win_complete = crate::prefill_policy::is_terminal_prefill(winner_graph);
    let win_cap = reports.iter().find_map(|r| {
        r.packed_prefill
            .as_ref()
            .filter(|p| p.graph == winner_graph)
            .map(|p| p.capacity as usize)
            .or_else(|| {
                r.packed_prefill_candidates
                    .iter()
                    .find(|c| c.graph == winner_graph)
                    .map(|c| c.capacity)
            })
    })?;
    let win_sig = strip_policy.prefill_strip_sig(winner_graph, win_cap, win_complete)?;
    let win_strips = win_sig.encoder;
    let single_strip_full_main = win_complete
        && win_sig
            == PrefillStripSig {
                encoder: 1,
                suffix: 1,
            };
    let strip_budget = strip_policy.strip_budget(win_strips, hetero_cap);
    if strip_budget == 0 {
        return None;
    }
    let packed_strip_total: usize = packed_live_tokens
        .iter()
        .copied()
        .filter(|&t| t > 0)
        .map(|t| strip_policy.strip_token_cost(win_strips, t, win_cap))
        .fold(0usize, usize::saturating_add);
    if packed_strip_total == 0 || packed_strip_total > strip_budget {
        return None;
    }
    let world = reports.len();
    let mut actions: Vec<Option<DpEpRankAction>> = vec![None; world];
    let mut local_live_tokens: Vec<usize> = vec![0; world];
    let mut remaining = strip_budget - packed_strip_total;

    // Pass 1: every rank participating in the elected packed prefill.
    for (rank, &toks) in packed_live_tokens.iter().enumerate() {
        if toks > 0 {
            actions[rank] = Some(DpEpRankAction::PackedPrefill(winner_graph.to_owned()));
            local_live_tokens[rank] = toks;
        }
    }

    // Pass 2: unassigned sibling ranks run their own matching-class,
    // matching-strip-signature packed prefill, single-lane prefill, or (on
    // single-strip `FullMainOnly` only!) dense decode / width-1 speculation.
    let continuous = reports.iter().any(|r| r.continuous);
    let decode_active = continuous && crate::dp_ep_schedule::has_runnable_decode(reports);
    let rescue_active = continuous && crate::dp_ep_schedule::hetero_prefill_rescue_active(reports);
    let allow_interactive_jump =
        continuous && crate::dp_ep_schedule::interactive_prefill_jump_ahead_active(reports);
    let mut coexec_pacer: Option<CoexecItlPacer> = None;
    for (rank, r) in reports.iter().enumerate() {
        if actions[rank].is_some() {
            continue;
        }
        let packed_offer =
            best_matching_packed_offer(r, win_complete, win_sig, remaining, strip_policy);
        let single_offer = r
            .prefill_candidates
            .iter()
            .enumerate()
            .filter(|(_, c)| {
                c.native
                    && c.complete == win_complete
                    && strip_policy.prefill_strip_sig(&c.graph, c.capacity, win_complete)
                        == Some(win_sig)
                    && strip_policy.strip_token_cost(win_strips, c.tokens.max(1), c.capacity)
                        <= remaining
            })
            .max_by(|&(ai, a), &(bi, b)| {
                let aw = crate::dp_ep_schedule::candidate_wait(r, ai);
                let bw = crate::dp_ep_schedule::candidate_wait(r, bi);
                let a_inter = crate::dp_ep_schedule::candidate_is_interactive(r, ai);
                let b_inter = crate::dp_ep_schedule::candidate_is_interactive(r, bi);
                let a_jump = allow_interactive_jump && a_inter;
                let b_jump = allow_interactive_jump && b_inter;
                let a_starved =
                    rescue_active && aw >= crate::dp_ep_schedule::DP_EP_PREFILL_STARVE_STEPS;
                let b_starved =
                    rescue_active && bw >= crate::dp_ep_schedule::DP_EP_PREFILL_STARVE_STEPS;
                let a_cap = crate::dp_ep_schedule::hetero_capacity_order(
                    a.capacity,
                    a.complete,
                    decode_active,
                );
                let b_cap = crate::dp_ep_schedule::hetero_capacity_order(
                    b.capacity,
                    b.complete,
                    decode_active,
                );
                (
                    a_jump,
                    a_starved,
                    if a_starved { aw } else { 0 },
                    a_inter,
                    a_cap,
                    aw,
                    a.tokens,
                    a.graph.as_str(),
                )
                    .cmp(&(
                        b_jump,
                        b_starved,
                        if b_starved { bw } else { 0 },
                        b_inter,
                        b_cap,
                        bw,
                        b.tokens,
                        b.graph.as_str(),
                    ))
            })
            .map(|(idx, c)| {
                let toks = c.tokens.max(1);
                let cost = strip_policy.strip_token_cost(win_strips, toks, c.capacity);
                let inter = crate::dp_ep_schedule::candidate_is_interactive(r, idx);
                (c.graph.clone(), toks, cost, inter)
            });
        let single_preempts_packed = single_offer
            .as_ref()
            .is_some_and(|(_, _, _, si)| *si && allow_interactive_jump)
            && packed_offer.as_ref().is_none_or(|(_, _, _, pi)| !*pi);
        if !single_preempts_packed {
            if let Some((graph, toks, cost, _)) = packed_offer {
                actions[rank] = Some(DpEpRankAction::PackedPrefill(graph));
                local_live_tokens[rank] = toks;
                remaining -= cost;
                continue;
            }
        }
        if let Some((graph, toks, cost, _)) = single_offer {
            actions[rank] = Some(DpEpRankAction::Prefill(graph));
            local_live_tokens[rank] = toks;
            remaining -= cost;
            continue;
        }
        if single_strip_full_main {
            if strip_policy.ep_coexec_prefill_max_tokens > 0
                && !r.coexec_prefill_candidates.is_empty()
                && !rank_has_single_strip_decode(r, strip_policy)
            {
                let reserve = sibling_decode_reserve(reports, &actions, rank, strip_policy);
                let max_cost = remaining.saturating_sub(reserve);
                let pacer = coexec_pacer.get_or_insert_with(|| {
                    CoexecItlPacer::from_reports(reports, &local_live_tokens, strip_policy)
                });
                if let Some((graph, toks)) = best_coexec_offer(
                    r,
                    max_cost,
                    strip_policy,
                    decode_active,
                    rescue_active,
                    allow_interactive_jump,
                    pacer,
                ) {
                    actions[rank] = Some(DpEpRankAction::Prefill(graph));
                    local_live_tokens[rank] = toks;
                    remaining -= toks;
                    continue;
                }
            }
            if r.decode_lanes > 0 {
                if let Some(ref g) = r.decode_graph {
                    let toks = r.decode_tokens.max(r.decode_lanes);
                    if strip_policy.is_single_strip_non_prefill(toks) && toks <= remaining {
                        actions[rank] = Some(DpEpRankAction::Decode(g.clone()));
                        local_live_tokens[rank] = toks;
                        remaining -= toks;
                        continue;
                    }
                }
            }
            if r.spec_lanes > 0 && (!r.native_masked_spec || r.width_one_masked_ok) {
                if let Some(ref g) = r.spec_width_one_graph {
                    let toks = r.spec_lanes;
                    if strip_policy.is_single_strip_non_prefill(toks) && toks <= remaining {
                        actions[rank] = Some(DpEpRankAction::SpecWidthOne(g.clone()));
                        local_live_tokens[rank] = toks;
                        remaining -= toks;
                    }
                }
            }
        }
    }

    let parked_decode = if single_strip_full_main {
        reports
            .iter()
            .zip(&actions)
            .filter(|(report, action)| {
                let rows = report.decode_tokens.max(report.decode_lanes);
                !matches!(
                    action,
                    Some(
                        DpEpRankAction::Prefill(_)
                            | DpEpRankAction::PackedPrefill(_)
                            | DpEpRankAction::Decode(_)
                    )
                ) && report.decode_lanes > 0
                    && report.decode_graph.is_some()
                    && strip_policy.is_single_strip_non_prefill(rows)
            })
            .count()
    } else {
        0
    };

    let per_rank_actions = finalize_hetero_zero_live_actions(
        reports,
        &mut actions,
        &mut local_live_tokens,
        winner_graph,
        win_complete,
        win_sig,
        win_strips,
        single_strip_full_main,
        remaining,
        strip_policy,
    );

    let is_homogeneous = per_rank_actions.iter().all(|a| {
        a.graph() == winner_graph
            && matches!(
                a,
                DpEpRankAction::PackedPrefill(_) | DpEpRankAction::ZeroLive(_)
            )
    });
    if is_homogeneous {
        return None;
    }

    let gate_label = format!(
        "hetero:{}",
        per_rank_actions
            .iter()
            .map(DpEpRankAction::graph)
            .collect::<Vec<_>>()
            .join("|")
    );
    let active_ranks = local_live_tokens.iter().map(|&t| t > 0).collect();
    let fingerprint = dp_ep_step_fingerprint(5, world_step, &gate_label, &local_live_tokens);
    Some(DpEpStepDecision {
        kind: DpEpStepKind::HeteroMain,
        generation,
        world_step,
        graph: gate_label,
        per_rank_actions,
        local_live_tokens,
        active_ranks,
        fingerprint,
        split_midpoint_verify: None,
        hetero_parked_decode: parked_decode,
        fleet_live_lanes: 0,
        hetero_split: None,
        cp_prefill: None,
    })
}

fn coexec_candidate_wait(r: &DpEpRankStepReport, idx: usize) -> u32 {
    r.coexec_prefill_candidate_waits
        .get(idx)
        .copied()
        .unwrap_or(0)
}

fn coexec_candidate_kv_context(r: &DpEpRankStepReport, idx: usize) -> usize {
    r.coexec_prefill_candidate_kv_contexts
        .get(idx)
        .copied()
        .unwrap_or(0)
}

/// Minimum token demand required on `r` to execute one single-strip `Decode`,
/// `SplitVerify`, or `SpecWidthOne` decode action alongside `coexec_prefill`.
fn rank_single_strip_decode_demand(r: &DpEpRankStepReport, strip_policy: EpStripPolicy) -> usize {
    if r.decode_lanes > 0 && r.decode_graph.is_some() {
        let toks = r.decode_tokens.max(r.decode_lanes);
        if strip_policy.is_single_strip_non_prefill(toks) {
            return toks;
        }
    }
    if r.spec_lanes > 0 {
        if r.pending_only_batch == 0 && r.split_tokens > r.spec_lanes {
            if let Some(verifiers) = r.hetero_split_verifiers.as_ref() {
                let mut best_covering: Option<usize> = None;
                let mut max_fitting: usize = 0;
                for v in verifiers.iter() {
                    let s = v.graph;
                    if !v.device_prefix
                        || s.width <= 1
                        || s.drafts == 0
                        || !strip_policy.is_single_strip_non_prefill(s.packed)
                    {
                        continue;
                    }
                    if s.packed >= r.split_tokens {
                        best_covering = Some(best_covering.map_or(s.packed, |b| b.min(s.packed)));
                    }
                    max_fitting = max_fitting.max(s.packed);
                }
                let demand = best_covering.unwrap_or(max_fitting);
                if demand > r.spec_lanes {
                    return demand;
                }
            }
        }
        if (!r.native_masked_spec || r.width_one_masked_ok)
            && r.spec_width_one_graph.is_some()
            && strip_policy.is_single_strip_non_prefill(r.spec_lanes)
        {
            return r.spec_lanes;
        }
    }
    0
}

#[inline]
fn rank_has_single_strip_decode(r: &DpEpRankStepReport, strip_policy: EpStripPolicy) -> bool {
    rank_single_strip_decode_demand(r, strip_policy) > 0
}

fn sibling_decode_reserve(
    reports: &[DpEpRankStepReport],
    actions: &[Option<DpEpRankAction>],
    exclude_rank: usize,
    strip_policy: EpStripPolicy,
) -> usize {
    reports
        .iter()
        .enumerate()
        .filter(|&(rank, _)| rank != exclude_rank && actions[rank].is_none())
        .map(|(_, r)| rank_single_strip_decode_demand(r, strip_policy))
        .fold(0usize, usize::saturating_add)
}

/// Isochronous ITL pacing constants for `coexec_prefill{T}` alongside active
/// sibling decoders (`Refs #2334`).
///
/// Allow up to `1.25x` sibling decode step latency (or `+15 ms` jitter margin,
/// floored at `30 ms`) so `coexec_prefill{512,1024,2048}` picks the widest
/// chunk that fits cleanly inside the live decode step instead of stalling
/// interactive decoders behind an oversized `2048`-token prefill.
const COEXEC_ITL_HEADROOM_NUM: u64 = 5;
const COEXEC_ITL_HEADROOM_DEN: u64 = 4;
const COEXEC_ITL_JITTER_MARGIN_US: u64 = 15_000;
const COEXEC_ITL_FLOOR_US: u64 = 30_000;
const COEXEC_FIXED_OVERHEAD_US: u64 = 12_000;

/// Number of KV-context length buckets tracked per `coexec_prefill{T}` graph:
/// - `0`: `< 16k` tokens (short turns / subagent starts; attention cheap)
/// - `1`: `16k .. 48k` tokens (mid-session growth)
/// - `2`: `48k .. 96k` tokens (long agent sessions where 1-GPU attention/indexer grows)
/// - `3`: `>= 96k` tokens (deep 100k+ sessions)
pub(super) const COEXEC_CTX_BUCKETS: usize = 4;
const COEXEC_CTX_BUCKET_1_MIN: usize = 16_384;
const COEXEC_CTX_BUCKET_2_MIN: usize = 49_152;
const COEXEC_CTX_BUCKET_3_MIN: usize = 98_304;

/// Map post-chunk KV context length (`prompt_end`) to its `0..COEXEC_CTX_BUCKETS` bucket.
#[inline]
pub(super) const fn coexec_ctx_bucket(kv_context_tokens: usize) -> usize {
    if kv_context_tokens < COEXEC_CTX_BUCKET_1_MIN {
        0
    } else if kv_context_tokens < COEXEC_CTX_BUCKET_2_MIN {
        1
    } else if kv_context_tokens < COEXEC_CTX_BUCKET_3_MIN {
        2
    } else {
        3
    }
}

/// Distinct timing series for chunks vs sampling terminals, each with and
/// without MTP. Never interpolate from a different graph family.
#[inline]
fn coexec_series(graph: &str) -> usize {
    2 * usize::from(crate::prefill_policy::is_coexec_terminal_prefill(graph))
        + usize::from(graph.ends_with("-no-mtp"))
}

#[inline]
fn coexec_graph_slot(graph: &str) -> Option<(usize, usize, usize)> {
    let series = coexec_series(graph);
    let (slot, &(cap, _, _)) = COEXEC_LADDERS[series]
        .iter()
        .enumerate()
        .find(|(_, (_, name, _))| *name == graph)?;
    Some((series, slot, cap))
}

pub(super) type CoexecContextTable<T> =
    [[[Option<T>; COEXEC_CTX_BUCKETS]; 4]; COEXEC_LADDERS.len()];

/// Inline, zero-allocation KV-context-bucketed EMA table for both signed
/// co-execution prefill families.
///
/// Unlike `DpEpGraphDurationTracker::hetero_min_us` (a permanent all-time
/// minimum that latches to the first fast short-context or partial-fill step
/// and discards every subsequent `64k+` observation), each `(flavor, cap,
/// ctx_bucket)` entry tracks a winsorized, sibling-guarded EMA so
/// `CoexecItlPacer` and `HeteroSplit` `prefill_floor_us` adapt accurately across
/// short (`<16k`) and long (`48k–128k+`) contexts without sibling-decode
/// pollution.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct CoexecContextEmaTable {
    ema_us: CoexecContextTable<f64>,
}

impl CoexecContextEmaTable {
    /// Record one executed `coexec_prefill` observation.
    ///
    /// - Skips tiny partial tails (`0 < run_tokens < cap / 2`) so a short tail
    ///   never pulls down a full-chunk bucket's duration estimate.
    /// - When an exact sibling `Decode`/`SpecWidthOne` duration is known and
    ///   `us <= sibling_decode_us`, the sibling rank dominated or tied the EP
    ///   barrier: seed if cold (`<= sibling_decode_us < itl_ceiling_us`) or
    ///   pull downward if faster, but never push an established faster estimate
    ///   upward due to sibling decode latency.
    /// - When prefill dominated (or no exact sibling bound exists), update with
    ///   asymmetric winsorized EMA (`alpha_up = 0.25` capped at `1.75x` per
    ///   wave so an isolated slow `SplitVerify` SA wave cannot blow up a fast
    ///   bucket, `alpha_down = 0.35`).
    pub(super) fn record(
        &mut self,
        graph: &str,
        kv_context_tokens: usize,
        run_tokens: usize,
        us: u64,
        sibling_decode_us: Option<u64>,
    ) {
        if us == 0 {
            return;
        }
        let Some((nm, cap_idx, cap)) = coexec_graph_slot(graph) else {
            return;
        };
        if run_tokens > 0 && run_tokens.saturating_mul(2) < cap {
            return;
        }
        let bucket = coexec_ctx_bucket(kv_context_tokens);
        let sample = us as f64;
        // Treat waves within +12.5% of an exact sibling decode/verify duration
        // as sibling-dominated (still strictly below `CoexecItlPacer`'s 1.25x /
        // +15 ms ceiling) so normal sibling jitter cannot drift fast `<16k`
        // coexec buckets upward during `HeteroSplit` or `HeteroMain`.
        let sibling_dominated =
            sibling_decode_us.is_some_and(|sib| sib > 0 && us <= sib.saturating_add(sib / 8));
        match &mut self.ema_us[nm][cap_idx][bucket] {
            None => {
                self.ema_us[nm][cap_idx][bucket] = Some(sample);
            }
            Some(ema) => {
                if sibling_dominated {
                    if sample < *ema {
                        *ema = *ema * 0.65 + sample * 0.35;
                    }
                } else if sample > *ema {
                    let capped = sample.min(*ema * 1.75);
                    *ema = *ema * 0.75 + capped * 0.25;
                } else {
                    *ema = *ema * 0.65 + sample * 0.35;
                }
            }
        }
    }

    /// Look up the measured EMA for `graph` at `kv_context_tokens`, falling back
    /// monotonically to the nearest lower measured context bucket (`b <= bucket`)
    /// so a slow `96k+` bucket never over-estimates a short `<16k` prompt.
    pub(super) fn lookup_us_or_lower(&self, graph: &str, kv_context_tokens: usize) -> Option<u64> {
        let (nm, cap_idx, _) = coexec_graph_slot(graph)?;
        let bucket = coexec_ctx_bucket(kv_context_tokens);
        for b in (0..=bucket).rev() {
            if let Some(ema) = self.ema_us[nm][cap_idx][b] {
                let v = ema.round().max(1.0) as u64;
                if v > 0 {
                    return Some(v);
                }
            }
        }
        None
    }

    /// Stack-copied rounded snapshot of all context-bucketed EMA entries.
    pub(super) fn snapshot(&self) -> CoexecContextTable<u64> {
        let mut out = CoexecContextTable::default();
        for (src_nm, dst_nm) in self.ema_us.iter().zip(out.iter_mut()) {
            for (src_cap, dst_cap) in src_nm.iter().zip(dst_nm.iter_mut()) {
                for (src_b, dst_b) in src_cap.iter().zip(dst_cap.iter_mut()) {
                    if let Some(ema) = *src_b {
                        let v = ema.round().max(1.0) as u64;
                        if v > 0 {
                            *dst_b = Some(v);
                        }
                    }
                }
            }
        }
        out
    }
}

/// `(capacity, signed graph, cold-start native fallback)` in ascending order.
const COEXEC_LADDERS: [&[(usize, &str, &str)]; 4] = [
    &[
        (512, "coexec_prefill512", "terminal_prefill512"),
        (1024, "coexec_prefill1024", "terminal_prefill1024"),
        (2048, "coexec_prefill2048", "terminal_prefill2048"),
        (4096, "coexec_prefill4096", "terminal_prefill4096"),
    ],
    &[
        (
            512,
            "coexec_prefill512-no-mtp",
            "terminal_prefill512-no-mtp",
        ),
        (
            1024,
            "coexec_prefill1024-no-mtp",
            "terminal_prefill1024-no-mtp",
        ),
        (
            2048,
            "coexec_prefill2048-no-mtp",
            "terminal_prefill2048-no-mtp",
        ),
        (
            4096,
            "coexec_prefill4096-no-mtp",
            "terminal_prefill4096-no-mtp",
        ),
    ],
    &[
        (256, "coexec_terminal_prefill256", "terminal_prefill256"),
        (512, "coexec_terminal_prefill512", "terminal_prefill512"),
        (1024, "coexec_terminal_prefill1024", "terminal_prefill1024"),
    ],
    &[
        (
            256,
            "coexec_terminal_prefill256-no-mtp",
            "terminal_prefill256-no-mtp",
        ),
        (
            512,
            "coexec_terminal_prefill512-no-mtp",
            "terminal_prefill512-no-mtp",
        ),
        (
            1024,
            "coexec_terminal_prefill1024-no-mtp",
            "terminal_prefill1024-no-mtp",
        ),
    ],
];

#[derive(Clone, Copy, Debug, Default)]
struct CoexecItlPacer {
    itl_ceiling_us: Option<u64>,
    stall_cap_tokens: Option<usize>,
    ctx_us: CoexecContextTable<u64>,
    /// Legacy/disk-seeded observations per series and rung.
    direct_us: [[Option<u64>; 4]; COEXEC_LADDERS.len()],
    /// Widest measured rung per series for affine cold-start scaling.
    anchor: [Option<(usize, u64)>; COEXEC_LADDERS.len()],
}

impl CoexecItlPacer {
    fn from_reports(
        reports: &[DpEpRankStepReport],
        enc_live: &[usize],
        strip_policy: EpStripPolicy,
    ) -> Self {
        Self::from_reports_with_stall_decision(reports, enc_live, strip_policy, None)
    }

    fn from_reports_with_stall_decision(
        reports: &[DpEpRankStepReport],
        enc_live: &[usize],
        strip_policy: EpStripPolicy,
        stall_decision: Option<crate::prefill_policy::stall_slicer::StallSliceDecision>,
    ) -> Self {
        let mut pacer = Self::from_reports_base(reports, enc_live, strip_policy);
        if let Some(dec) = stall_decision {
            if dec.allowed_tokens > 0 {
                pacer.itl_ceiling_us =
                    Some(pacer.itl_ceiling_us.map_or(dec.target_envelope_us, |cur| {
                        cur.min(dec.target_envelope_us)
                    }));
                pacer.stall_cap_tokens = Some(dec.chosen_rung.unwrap_or(dec.allowed_tokens).max(1));
            }
        }
        pacer
    }

    fn from_reports_base(
        reports: &[DpEpRankStepReport],
        enc_live: &[usize],
        strip_policy: EpStripPolicy,
    ) -> Self {
        let Some(tracker) = reports
            .iter()
            .find_map(|r| r.dp_ep_graph_durations.as_ref())
        else {
            return Self::default();
        };
        let guard = tracker
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        // Measure the slowest zero-live sibling decode rank that this coexec
        // wave will overlap with (all ranks wait on the wave's lockstep max).
        let mut max_decode_us: Option<u64> = None;
        for (rank, r) in reports.iter().enumerate() {
            if enc_live.get(rank).copied().unwrap_or(0) > 0
                || !rank_has_single_strip_decode(r, strip_policy)
            {
                continue;
            }
            let mut rank_us = r.spec_graph.as_deref().and_then(|g| guard.duration_us(g));
            if rank_us.is_none() && r.spec_lanes > 0 {
                if let Some(ref verifiers) = r.hetero_split_verifiers {
                    let target = r.split_tokens.max(r.spec_lanes);
                    let picked = verifiers
                        .iter()
                        .filter(|v| {
                            v.graph.batch >= r.spec_lanes
                                && strip_policy.is_single_strip_non_prefill(v.graph.packed)
                                && v.graph.packed >= target
                        })
                        .min_by_key(|v| v.graph.packed)
                        .or_else(|| {
                            verifiers
                                .iter()
                                .filter(|v| {
                                    v.graph.batch >= r.spec_lanes
                                        && strip_policy.is_single_strip_non_prefill(v.graph.packed)
                                })
                                .max_by_key(|v| v.graph.packed)
                        });
                    rank_us = picked.and_then(|v| guard.duration_us(&v.name));
                }
            }
            if rank_us.is_none() {
                rank_us = r.decode_graph.as_deref().and_then(|g| guard.duration_us(g));
            }
            if rank_us.is_none() {
                rank_us = r
                    .spec_width_one_graph
                    .as_deref()
                    .and_then(|g| guard.duration_us(g));
            }
            if let Some(us) = rank_us {
                max_decode_us = Some(max_decode_us.map_or(us, |cur| cur.max(us)));
            }
        }
        let Some(decode_us) = max_decode_us else {
            return Self::default();
        };
        let scaled = decode_us.saturating_mul(COEXEC_ITL_HEADROOM_NUM) / COEXEC_ITL_HEADROOM_DEN;
        let ceiling = scaled
            .max(decode_us.saturating_add(COEXEC_ITL_JITTER_MARGIN_US))
            .max(COEXEC_ITL_FLOOR_US);

        let ctx_us = guard.coexec_ctx_snapshot();
        let mut direct_us = [[None; 4]; COEXEC_LADDERS.len()];
        let mut anchor = [None; COEXEC_LADDERS.len()];
        for (series, names) in COEXEC_LADDERS.iter().enumerate() {
            for (i, &(cap, c_name, t_name)) in names.iter().enumerate() {
                let measured = guard
                    .duration_us(c_name)
                    .or_else(|| guard.duration_us(t_name));
                direct_us[series][i] = measured;
                if let Some(us) = measured {
                    anchor[series] = Some((cap, us));
                }
            }
        }

        Self {
            itl_ceiling_us: Some(ceiling),
            stall_cap_tokens: None,
            ctx_us,
            direct_us,
            anchor,
        }
    }

    #[inline]
    fn scale_from_anchor(
        anchor_cap: usize,
        anchor_us: u64,
        capacity: usize,
        tokens: usize,
    ) -> Option<u64> {
        if anchor_cap == 0 {
            return None;
        }
        let fixed = COEXEC_FIXED_OVERHEAD_US.min(anchor_us / 2);
        let variable = anchor_us.saturating_sub(fixed);
        let eff_tokens = tokens.max(1).min(capacity.max(1)) as u128;
        let scaled_var = (variable as u128).saturating_mul(eff_tokens) / (anchor_cap as u128);
        Some(fixed.saturating_add(u64::try_from(scaled_var).unwrap_or(u64::MAX)))
    }

    /// Nearest measured capacity anchor in one `(series, bucket)` slice (breaking
    /// ties toward the wider capacity for stability).
    #[inline]
    fn bucket_anchor(&self, series: usize, bucket: usize, capacity: usize) -> Option<(usize, u64)> {
        let mut best: Option<(usize, usize, u64)> = None;
        for (i, &(cap, _, _)) in COEXEC_LADDERS[series].iter().enumerate() {
            if let Some(us) = self.ctx_us[series][i][bucket] {
                let dist = cap.abs_diff(capacity);
                let better = match best {
                    None => true,
                    Some((best_dist, best_cap, _)) => {
                        dist < best_dist || (dist == best_dist && cap > best_cap)
                    }
                };
                if better {
                    best = Some((dist, cap, us));
                }
            }
        }
        best.map(|(_, cap, us)| (cap, us))
    }

    fn estimate_us(
        &self,
        graph: &str,
        capacity: usize,
        tokens: usize,
        kv_context_tokens: usize,
    ) -> Option<u64> {
        let (series, slot, _) = coexec_graph_slot(graph)?;
        let bucket = coexec_ctx_bucket(kv_context_tokens);

        // 1. Exact KV-context bucket EMA, then affine anchor within the same
        //    bucket, then monotonic lower-bucket fallback (`b < bucket`) so a
        //    slow deep-context bucket never falsely throttles a short prompt
        //    while an unmeasured deep bucket probes once and calibrates fast.
        for b in (0..=bucket).rev() {
            if let Some(us) = self.ctx_us[series][slot][b] {
                return Some(us);
            }
            if let Some((anchor_cap, anchor_us)) = self.bucket_anchor(series, b, capacity) {
                return Self::scale_from_anchor(anchor_cap, anchor_us, capacity, tokens);
            }
        }

        // 2. Legacy / disk-seeded fallback (`homog_ema_us` / `hetero_min_us` /
        //    `terminal_prefill{T}`) before any context-bucketed sample lands.
        if let Some(us) = self.direct_us[series][slot] {
            return Some(us);
        }
        let (anchor_cap, anchor_us) = self.anchor[series]?;
        Self::scale_from_anchor(anchor_cap, anchor_us, capacity, tokens)
    }

    /// Isochronous pacing sort key (higher is better):
    /// - When a closed-loop `StallSliceDecision` bounds `stall_cap_tokens`,
    ///   candidates with `capacity <= cap` strictly outrank wider rungs.
    /// - With no pacing signal, prefer finishing a signed terminal tail to
    ///   splitting off a prefix. Keep the existing chunk order otherwise.
    /// - Isochronous fits (`est_us <= itl_ceiling_us`) strictly outrank
    ///   overflowing buckets, preferring the widest fitting chunk (`tokens`).
    /// - When every bucket exceeds `itl_ceiling_us`, prefers the fastest /
    ///   narrowest bucket to minimize sibling decode ITL spikes.
    #[inline]
    fn candidate_key(
        &self,
        graph: &str,
        capacity: usize,
        tokens: usize,
        kv_context_tokens: usize,
        starved: bool,
    ) -> (bool, bool, usize, u64, usize) {
        let within_stall_cap = self
            .stall_cap_tokens
            .is_none_or(|cap| capacity <= cap && tokens.max(1) <= cap);
        let unpaced = || {
            if crate::prefill_policy::is_coexec_terminal_prefill(graph) {
                (within_stall_cap, true, tokens, 0, 0)
            } else {
                (within_stall_cap, false, 0, 0, 0)
            }
        };
        if starved && self.stall_cap_tokens.is_none() {
            return unpaced();
        }
        let Some(ceiling) = self.itl_ceiling_us else {
            return if self.stall_cap_tokens.is_some() {
                if within_stall_cap {
                    (true, true, tokens.max(1), 0, capacity)
                } else {
                    (false, false, 0, 0, usize::MAX.saturating_sub(capacity))
                }
            } else {
                unpaced()
            };
        };
        let Some(est_us) = self.estimate_us(graph, capacity, tokens, kv_context_tokens) else {
            return if self.stall_cap_tokens.is_some() {
                if within_stall_cap {
                    (true, true, tokens.max(1), 0, capacity)
                } else {
                    (false, false, 0, 0, usize::MAX.saturating_sub(capacity))
                }
            } else {
                unpaced()
            };
        };
        if est_us <= ceiling {
            (within_stall_cap, true, tokens.max(1), 0, capacity)
        } else {
            (
                within_stall_cap,
                false,
                0,
                u64::MAX.saturating_sub(est_us),
                usize::MAX.saturating_sub(capacity),
            )
        }
    }
}

fn best_coexec_offer(
    r: &DpEpRankStepReport,
    max_tokens: usize,
    strip_policy: EpStripPolicy,
    decode_active: bool,
    rescue_active: bool,
    allow_interactive_jump: bool,
    pacer: &CoexecItlPacer,
) -> Option<(String, usize)> {
    if max_tokens == 0 {
        return None;
    }
    r.coexec_prefill_candidates
        .iter()
        .enumerate()
        .filter(|(_, c)| {
            c.complete
                && crate::prefill_policy::is_coexec_prefill(&c.graph)
                && strip_policy.prefill_strips_for_graph(&c.graph, c.capacity) == Some(1)
                && c.tokens.max(1) <= max_tokens
        })
        .max_by(|&(ai, a), &(bi, b)| {
            let aw = coexec_candidate_wait(r, ai);
            let bw = coexec_candidate_wait(r, bi);
            let a_inter = crate::dp_ep_schedule::coexec_candidate_is_interactive(r, ai);
            let b_inter = crate::dp_ep_schedule::coexec_candidate_is_interactive(r, bi);
            let a_jump = allow_interactive_jump && a_inter;
            let b_jump = allow_interactive_jump && b_inter;
            let a_ctx = coexec_candidate_kv_context(r, ai);
            let b_ctx = coexec_candidate_kv_context(r, bi);
            let a_starved =
                rescue_active && aw >= crate::dp_ep_schedule::DP_EP_PREFILL_STARVE_STEPS;
            let b_starved =
                rescue_active && bw >= crate::dp_ep_schedule::DP_EP_PREFILL_STARVE_STEPS;
            let a_pace = pacer.candidate_key(&a.graph, a.capacity, a.tokens, a_ctx, a_starved);
            let b_pace = pacer.candidate_key(&b.graph, b.capacity, b.tokens, b_ctx, b_starved);
            let a_cap = crate::dp_ep_schedule::hetero_capacity_order(
                a.capacity,
                true,
                decode_active && !a_starved,
            );
            let b_cap = crate::dp_ep_schedule::hetero_capacity_order(
                b.capacity,
                true,
                decode_active && !b_starved,
            );
            (
                a_jump,
                a_starved,
                if a_starved { aw } else { 0 },
                a_inter,
                a_pace,
                a_cap,
                aw,
                a.tokens,
                a.graph.as_str(),
            )
                .cmp(&(
                    b_jump,
                    b_starved,
                    if b_starved { bw } else { 0 },
                    b_inter,
                    b_pace,
                    b_cap,
                    bw,
                    b.tokens,
                    b.graph.as_str(),
                ))
        })
        .map(|(_, c)| (c.graph.clone(), c.tokens.max(1)))
}

/// Try to convert an `EncoderOnly`-anchored prefill step into an elastic
/// in-node PD co-execution wave (`1P+3D` / `2P+2D` / `3P+1D`) using wide
/// `coexec_prefill{T}` graphs (`recipes#196`).
///
/// Returns `(coexec_elected, coexec_base)` where `coexec_elected` carries
/// `complete: true` (`FullMainOnly`, single EP strip on base wire codecs) so
/// `split_grammar::try_upgrade_hetero_to_split` can upgrade sibling decode
/// ranks into `SplitVerify` even when `spec_width_one_graph` is absent or the
/// package enables `--dp-ep-prefill-tbo`. Callers must keep the returned wave
/// only when at least one sibling rank executes `Decode`, `SpecWidthOne`,
/// `SplitVerify`, or a non-coexec `FullMainOnly` prefill.
#[cfg(test)]
pub(super) fn try_decide_coexec_prefill(
    reports: &[DpEpRankStepReport],
    enc_live: &[usize],
    generation: u64,
    world_step: u64,
    hetero_cap: usize,
    strip_policy: EpStripPolicy,
) -> Option<(
    crate::dp_ep_schedule::ElectedDpEpPrefill,
    Option<DpEpStepDecision>,
)> {
    try_decide_coexec_prefill_with_stall(
        reports,
        enc_live,
        generation,
        world_step,
        hetero_cap,
        strip_policy,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_decide_coexec_prefill_with_stall(
    reports: &[DpEpRankStepReport],
    enc_live: &[usize],
    generation: u64,
    world_step: u64,
    hetero_cap: usize,
    strip_policy: EpStripPolicy,
    stall_decision: Option<crate::prefill_policy::stall_slicer::StallSliceDecision>,
) -> Option<(
    crate::dp_ep_schedule::ElectedDpEpPrefill,
    Option<DpEpStepDecision>,
)> {
    if hetero_cap == 0 || strip_policy.ep_coexec_prefill_max_tokens == 0 {
        return None;
    }
    let world = reports.len();
    let continuous = reports.iter().any(|r| r.continuous);
    let decode_active = continuous && crate::dp_ep_schedule::has_runnable_decode(reports);
    let rescue_active = continuous && crate::dp_ep_schedule::hetero_prefill_rescue_active(reports);
    let allow_interactive_jump =
        continuous && crate::dp_ep_schedule::interactive_prefill_jump_ahead_active(reports);
    let pacer = CoexecItlPacer::from_reports_with_stall_decision(
        reports,
        enc_live,
        strip_policy,
        stall_decision,
    );

    // Pick the triggering rank + `coexec_prefill{T}` candidate that leaves room
    // for at least one sibling rank that would have sat `ZeroLive` in the
    // `EncoderOnly` wave to run a single-strip decode / split-verify step.
    let (trigger_rank, winner_graph, win_cap, trigger_toks) = reports
        .iter()
        .enumerate()
        .filter_map(|(rank, r)| {
            let min_sibling_decode = reports
                .iter()
                .enumerate()
                .filter(|&(other, _)| {
                    other != rank && enc_live.get(other).copied().unwrap_or(0) == 0
                })
                .map(|(_, o)| rank_single_strip_decode_demand(o, strip_policy))
                .filter(|&d| d > 0)
                .min()?;
            let max_trigger_toks = hetero_cap.checked_sub(min_sibling_decode)?;
            if max_trigger_toks == 0 {
                return None;
            }
            r.coexec_prefill_candidates
                .iter()
                .enumerate()
                .filter(|(_, c)| {
                    c.complete
                        && crate::prefill_policy::is_coexec_prefill(&c.graph)
                        && strip_policy.prefill_strips_for_graph(&c.graph, c.capacity) == Some(1)
                        && c.tokens.max(1) <= max_trigger_toks
                })
                .map(|(idx, c)| {
                    let wait = coexec_candidate_wait(r, idx);
                    let kv_ctx = coexec_candidate_kv_context(r, idx);
                    let starved =
                        rescue_active && wait >= crate::dp_ep_schedule::DP_EP_PREFILL_STARVE_STEPS;
                    let pace = pacer.candidate_key(&c.graph, c.capacity, c.tokens, kv_ctx, starved);
                    let cap_order = crate::dp_ep_schedule::hetero_capacity_order(
                        c.capacity,
                        true,
                        decode_active && !starved,
                    );
                    let toks = c.tokens.max(1);
                    let was_enc_owner = enc_live.get(rank).copied().unwrap_or(0) > 0;
                    let is_interactive =
                        crate::dp_ep_schedule::coexec_candidate_is_interactive(r, idx);
                    let interactive_jump = allow_interactive_jump && is_interactive;
                    (
                        (
                            interactive_jump,
                            was_enc_owner,
                            starved,
                            if starved { wait } else { 0 },
                            is_interactive,
                            !rank_has_single_strip_decode(r, strip_policy),
                            pace,
                            cap_order,
                            wait,
                            toks,
                            std::cmp::Reverse(rank),
                        ),
                        (rank, c.graph.clone(), c.capacity, toks),
                    )
                })
                .max_by(|a, b| a.0.cmp(&b.0))
        })
        .max_by(|a, b| a.0.cmp(&b.0))
        .map(|(_, chosen)| chosen)?;

    let mut actions: Vec<Option<DpEpRankAction>> = vec![None; world];
    let mut local_live_tokens: Vec<usize> = vec![0; world];
    let mut remaining = hetero_cap - trigger_toks;

    actions[trigger_rank] = Some(DpEpRankAction::Prefill(winner_graph.clone()));
    local_live_tokens[trigger_rank] = trigger_toks;

    // Pass 1b: preserve all sibling prefill owners from the `EncoderOnly` wave
    // (`was_enc_owner`, even if they also carry local decode lanes) plus any
    // prefill-only sibling ranks, while reserving decode headroom strictly for
    // sibling ranks that would have sat `ZeroLive` in the `EncoderOnly` wave.
    for (rank, r) in reports.iter().enumerate() {
        if actions[rank].is_some() {
            continue;
        }
        let was_enc_owner = enc_live.get(rank).copied().unwrap_or(0) > 0;
        let has_decode = rank_has_single_strip_decode(r, strip_policy);
        let reserve: usize = reports
            .iter()
            .enumerate()
            .filter(|&(other, _)| {
                other != rank
                    && actions[other].is_none()
                    && enc_live.get(other).copied().unwrap_or(0) == 0
            })
            .map(|(_, o)| rank_single_strip_decode_demand(o, strip_policy))
            .fold(0usize, usize::saturating_add);
        let max_cost = remaining.saturating_sub(reserve);
        if max_cost == 0 {
            continue;
        }
        let other_decode_sibling = reports.iter().enumerate().any(|(other, o)| {
            other != rank
                && actions[other].is_none()
                && enc_live.get(other).copied().unwrap_or(0) == 0
                && rank_has_single_strip_decode(o, strip_policy)
        });
        let allow_single_strip_ride = !has_decode
            || (other_decode_sibling
                && r.local_prefill_streak == 0
                && r.coexec_prefill_streak == 0);
        if allow_single_strip_ride {
            let single_sig = PrefillStripSig {
                encoder: 1,
                suffix: 1,
            };
            let packed_offer =
                best_matching_packed_offer(r, true, single_sig, max_cost, strip_policy);
            let single_offer = r
                .prefill_candidates
                .iter()
                .enumerate()
                .filter(|(_, c)| {
                    c.native
                        && c.complete
                        && strip_policy.prefill_strip_sig(&c.graph, c.capacity, true)
                            == Some(single_sig)
                        && c.tokens.max(1) <= max_cost
                })
                .max_by(|&(ai, a), &(bi, b)| {
                    let aw = crate::dp_ep_schedule::candidate_wait(r, ai);
                    let bw = crate::dp_ep_schedule::candidate_wait(r, bi);
                    let a_inter = crate::dp_ep_schedule::candidate_is_interactive(r, ai);
                    let b_inter = crate::dp_ep_schedule::candidate_is_interactive(r, bi);
                    let a_jump = allow_interactive_jump && a_inter;
                    let b_jump = allow_interactive_jump && b_inter;
                    let a_starved =
                        rescue_active && aw >= crate::dp_ep_schedule::DP_EP_PREFILL_STARVE_STEPS;
                    let b_starved =
                        rescue_active && bw >= crate::dp_ep_schedule::DP_EP_PREFILL_STARVE_STEPS;
                    (
                        a_jump,
                        a_starved,
                        if a_starved { aw } else { 0 },
                        a_inter,
                        aw,
                        a.tokens,
                        a.graph.as_str(),
                    )
                        .cmp(&(
                            b_jump,
                            b_starved,
                            if b_starved { bw } else { 0 },
                            b_inter,
                            bw,
                            b.tokens,
                            b.graph.as_str(),
                        ))
                })
                .map(|(idx, c)| {
                    (
                        c.graph.clone(),
                        c.tokens.max(1),
                        crate::dp_ep_schedule::candidate_is_interactive(r, idx),
                    )
                });
            let single_preempts_packed = single_offer
                .as_ref()
                .is_some_and(|(_, _, si)| *si && allow_interactive_jump)
                && packed_offer.as_ref().is_none_or(|(_, _, _, pi)| !*pi);
            if !single_preempts_packed {
                if let Some((graph, toks, cost, _)) = packed_offer {
                    actions[rank] = Some(DpEpRankAction::PackedPrefill(graph));
                    local_live_tokens[rank] = toks;
                    remaining -= cost;
                    continue;
                }
            }
            if let Some((graph, toks, _)) = single_offer {
                actions[rank] = Some(DpEpRankAction::Prefill(graph));
                local_live_tokens[rank] = toks;
                remaining -= toks;
                continue;
            }
        }
        let starved_coexec = rescue_active
            && r.coexec_prefill_candidate_waits
                .iter()
                .any(|&w| w >= crate::dp_ep_schedule::DP_EP_PREFILL_STARVE_STEPS);
        let interactive_coexec =
            allow_interactive_jump && r.coexec_prefill_candidate_interactive_mask != 0;
        if was_enc_owner || !has_decode || starved_coexec || interactive_coexec {
            if let Some((graph, toks)) = best_coexec_offer(
                r,
                max_cost,
                strip_policy,
                decode_active,
                rescue_active,
                allow_interactive_jump,
                &pacer,
            ) {
                actions[rank] = Some(DpEpRankAction::Prefill(graph));
                local_live_tokens[rank] = toks;
                remaining -= toks;
            }
        }
    }

    // Snapshot the pure-prefill token vector for `coexec_elected` so
    // `try_upgrade_hetero_to_split` can synthesize `HeteroSplit` even if
    // sibling decode ranks have no dense `Decode` or `SpecWidthOne` graph.
    let elected_live_tokens = local_live_tokens.clone();
    let coexec_elected = crate::dp_ep_schedule::ElectedDpEpPrefill::Single {
        graph: winner_graph.clone(),
        capacity: win_cap,
        complete: true,
        local_live_tokens: elected_live_tokens,
    };

    // Pass 2: overlap single-strip `Decode` or `SpecWidthOne` on unassigned
    // sibling ranks (which `try_upgrade_hetero_to_split` may then upgrade to
    // multi-token `SplitVerify`).
    for (rank, r) in reports.iter().enumerate() {
        if actions[rank].is_some() {
            continue;
        }
        if r.decode_lanes > 0 {
            if let Some(ref g) = r.decode_graph {
                let toks = r.decode_tokens.max(r.decode_lanes);
                if strip_policy.is_single_strip_non_prefill(toks) && toks <= remaining {
                    actions[rank] = Some(DpEpRankAction::Decode(g.clone()));
                    local_live_tokens[rank] = toks;
                    remaining -= toks;
                    continue;
                }
            }
        }
        if r.spec_lanes > 0 && (!r.native_masked_spec || r.width_one_masked_ok) {
            if let Some(ref g) = r.spec_width_one_graph {
                let toks = r.spec_lanes;
                if strip_policy.is_single_strip_non_prefill(toks) && toks <= remaining {
                    actions[rank] = Some(DpEpRankAction::SpecWidthOne(g.clone()));
                    local_live_tokens[rank] = toks;
                    remaining -= toks;
                }
            }
        }
    }

    let parked_decode = reports
        .iter()
        .zip(&actions)
        .filter(|(report, action)| {
            let rows = report.decode_tokens.max(report.decode_lanes);
            !matches!(
                action,
                Some(
                    DpEpRankAction::Prefill(_)
                        | DpEpRankAction::PackedPrefill(_)
                        | DpEpRankAction::Decode(_)
                )
            ) && report.decode_lanes > 0
                && report.decode_graph.is_some()
                && strip_policy.is_single_strip_non_prefill(rows)
        })
        .count();

    let single_strip_sig = PrefillStripSig {
        encoder: 1,
        suffix: 1,
    };
    let per_rank_actions = finalize_hetero_zero_live_actions(
        reports,
        &mut actions,
        &mut local_live_tokens,
        &winner_graph,
        true,
        single_strip_sig,
        1,
        true,
        remaining,
        strip_policy,
    );

    let is_homogeneous = per_rank_actions.iter().all(|a| {
        a.graph() == winner_graph
            && matches!(a, DpEpRankAction::Prefill(_) | DpEpRankAction::ZeroLive(_))
    });
    if is_homogeneous {
        return Some((coexec_elected, None));
    }

    let gate_label = format!(
        "hetero:{}",
        per_rank_actions
            .iter()
            .map(DpEpRankAction::graph)
            .collect::<Vec<_>>()
            .join("|")
    );
    let active_ranks = local_live_tokens.iter().map(|&t| t > 0).collect();
    let fingerprint = dp_ep_step_fingerprint(5, world_step, &gate_label, &local_live_tokens);
    let decision = DpEpStepDecision {
        kind: DpEpStepKind::HeteroMain,
        generation,
        world_step,
        graph: gate_label,
        per_rank_actions,
        local_live_tokens,
        active_ranks,
        fingerprint,
        split_midpoint_verify: None,
        hetero_parked_decode: parked_decode,
        fleet_live_lanes: 0,
        hetero_split: None,
        cp_prefill: None,
    };
    Some((coexec_elected, Some(decision)))
}

/// Replace a non-single-strip packed prefill wave (e.g. 2-strip TBO
/// `packed-terminal-prefill-b2-w2048-p4096`) with a signed single-strip
/// `coexec_packed_terminal_prefill-*` (`recipes#92`) when at least one
/// `ZeroLive` sibling rank can overlap single-strip decode / split-verify
/// within `hetero_cap` and `ep_coexec_prefill_max_tokens`.
pub(super) fn try_decide_coexec_packed_prefill(
    reports: &[DpEpRankStepReport],
    enc_live: &[usize],
    generation: u64,
    world_step: u64,
    hetero_cap: usize,
    strip_policy: EpStripPolicy,
) -> Option<(
    crate::dp_ep_schedule::ElectedDpEpPrefill,
    Option<DpEpStepDecision>,
)> {
    if hetero_cap == 0 || strip_policy.ep_coexec_prefill_max_tokens == 0 {
        return None;
    }
    let world = reports.len();
    let (trigger_rank, winner_graph, _win_cap, trigger_toks, min_sibling_decode) = reports
        .iter()
        .enumerate()
        .filter_map(|(rank, r)| {
            let min_sib = reports
                .iter()
                .enumerate()
                .filter(|&(other, _)| {
                    other != rank && enc_live.get(other).copied().unwrap_or(0) == 0
                })
                .map(|(_, o)| rank_single_strip_decode_demand(o, strip_policy))
                .filter(|&d| d > 0)
                .min()?;
            let max_trigger_toks = hetero_cap.checked_sub(min_sib)?;
            if max_trigger_toks == 0 {
                return None;
            }
            let was_enc_owner = enc_live.get(rank).copied().unwrap_or(0) > 0;
            r.packed_prefill_candidates
                .iter()
                .filter(|c| {
                    crate::prefill_policy::is_coexec_packed_terminal_prefill(&c.graph)
                        && strip_policy.prefill_strips_for_graph(&c.graph, c.capacity) == Some(1)
                        && c.tokens > 0
                        && c.tokens <= max_trigger_toks
                })
                .map(|c| {
                    (
                        (
                            was_enc_owner,
                            c.tokens,
                            c.capacity,
                            std::cmp::Reverse(rank),
                            c.graph.as_str(),
                        ),
                        (rank, c.graph.clone(), c.capacity, c.tokens, min_sib),
                    )
                })
                .max_by(|a, b| a.0.cmp(&b.0))
        })
        .max_by(|a, b| a.0.cmp(&b.0))
        .map(|(_, chosen)| chosen)?;

    let mut packed_live_tokens = vec![0usize; world];
    packed_live_tokens[trigger_rank] = trigger_toks;
    let mut used = trigger_toks;
    // Keep other original prefill owners offering the same co-exec packed graph
    // whenever leaving room for at least one sibling decoder.
    let budget_for_owners = hetero_cap.saturating_sub(min_sibling_decode);
    for (rank, r) in reports.iter().enumerate() {
        if rank == trigger_rank || enc_live.get(rank).copied().unwrap_or(0) == 0 {
            continue;
        }
        if let Some(c) = r
            .packed_prefill_candidates
            .iter()
            .find(|c| c.graph == winner_graph && c.tokens > 0)
        {
            if used.saturating_add(c.tokens) <= budget_for_owners {
                packed_live_tokens[rank] = c.tokens;
                used = used.saturating_add(c.tokens);
            }
        }
    }

    let decision = try_decide_hetero_packed_prefill(
        reports,
        generation,
        world_step,
        &winner_graph,
        &packed_live_tokens,
        hetero_cap,
        strip_policy,
    )?;
    let elected = crate::dp_ep_schedule::ElectedDpEpPrefill::Packed {
        graph: winner_graph,
        local_live_tokens: packed_live_tokens,
    };
    Some((elected, Some(decision)))
}

/// Minimum fleet decode-ready lanes (`spec_lanes + decode_lanes`) at which a
/// severe (`>= 4x`) `coexec_prefill` token collapse on a mixed two-strip TBO
/// rank (`4096 -> 512/1024`) yields to native W4A4-MX TBO prefill + low-occupancy
/// coalescing instead of burning `4x–8x` 40-layer 8-bit `coexec_prefill` waves
/// interleaved with mandatory `#2535` mixed-rank decode yields.
///
/// Below `64` fleet decode lanes (`< 16` lanes/rank, e.g. interactive R3 C1+N),
/// lone-rank `1P+3D` `coexec_prefill` continues to protect interactive decode ITL.
const COEXEC_HEAVY_SWARM_DECODE_LANES: usize = 64;

/// Count ranks holding at least one ready non-overlapping prefill offer
/// (non-single-strip packed prefill, `EncoderOnly` chunk, or two-strip TBO
/// `terminal_prefill*`). Single-strip `(1, 1)` turns drain immediately via
/// `overlap_priority` and never count as heavy prefill backlog.
fn ready_non_overlap_prefill_ranks(
    reports: &[DpEpRankStepReport],
    strip_policy: EpStripPolicy,
) -> usize {
    let single_full_sig = Some(PrefillStripSig {
        encoder: 1,
        suffix: 1,
    });
    reports
        .iter()
        .filter(|r| {
            let packed_heavy = |graph: &str, cap: usize| {
                !crate::prefill_policy::is_terminal_prefill(graph)
                    || strip_policy.prefill_strip_sig(graph, cap, true) != single_full_sig
            };
            r.packed_prefill
                .as_ref()
                .is_some_and(|p| packed_heavy(&p.graph, p.capacity as usize))
                || r.packed_prefill_candidates
                    .iter()
                    .any(|c| packed_heavy(&c.graph, c.capacity))
                || r.prefill_candidates.iter().any(|c| {
                    c.native
                        && (!c.complete
                            || strip_policy.prefill_strip_sig(&c.graph, c.capacity, true)
                                != single_full_sig)
                })
        })
        .count()
}

/// Work-efficiency and backlog-aware acceptance gate for replacing an
/// `EncoderOnly` or two-strip TBO prefill wave with `coexec_prefill` (`Refs #2516`).
///
/// Keeps `coexec_prefill` only when:
/// 1. Prefill parallelism is preserved (`coexec_prefill_owners >= enc_owners`)
///    and at least one `ZeroLive` sibling is rescued into productive work;
/// 2. Multi-rank waves (`enc_owners >= 2`) never lose live prefill tokens on the
///    original prefill owners (`enc_owner_coexec_tokens >= enc_tokens`), and on
///    `--dp-ep-prefill-tbo` packages never downgrade mixed multi-rank W4A4-MX
///    TBO waves into 8-bit 40-layer `coexec_prefill` + `#2535` decode yields;
/// 3. Lone-rank (`enc_owners == 1`) waves refuse `>= 2x` token shrinkage under
///    multi-rank heavy prefill backlog (`ready_heavy >= 2`) and refuse `>= 4x`
///    token collapse (`4096 -> 512/1024`) on high-occupancy (`>= 64` fleet
///    decode lanes) mixed TBO ranks so low-occupancy coalescing can assemble
///    `2P–4P` W4A4-MX TBO `prefill4096` waves (`c141933`).
pub(super) fn should_accept_coexec_prefill(
    reports: &[DpEpRankStepReport],
    enc_live: &[usize],
    coexec_decision: &DpEpStepDecision,
    strip_policy: EpStripPolicy,
    stall_bounded_qos: bool,
) -> bool {
    let enc_owners = enc_live.iter().filter(|&&t| t > 0).count();
    let enc_tokens: usize = enc_live.iter().copied().sum();

    let mut coexec_prefill_owners = 0usize;
    let mut enc_owner_coexec_tokens = 0usize;
    let mut rescued_zero_live = false;
    let mut any_coexec_rank_has_local_decode = false;

    for (rank, action) in coexec_decision.per_rank_actions.iter().enumerate() {
        let was_zero_live = enc_live.get(rank).copied().unwrap_or(0) == 0;
        let rank_live = coexec_decision
            .local_live_tokens
            .get(rank)
            .copied()
            .unwrap_or(0);
        match action {
            DpEpRankAction::Prefill(g) => {
                coexec_prefill_owners += 1;
                if !was_zero_live {
                    enc_owner_coexec_tokens = enc_owner_coexec_tokens.saturating_add(rank_live);
                }
                if crate::prefill_policy::is_coexec_prefill(g) {
                    // Sampling terminals finish the turn without introducing
                    // the mandatory mixed-rank yield of a prefix chunk.
                    if !crate::prefill_policy::is_coexec_terminal_prefill(g)
                        && reports
                            .get(rank)
                            .is_some_and(|r| r.decode_lanes > 0 || r.spec_lanes > 0)
                    {
                        any_coexec_rank_has_local_decode = true;
                    }
                } else if was_zero_live {
                    rescued_zero_live = true;
                }
            }
            DpEpRankAction::PackedPrefill(g) => {
                coexec_prefill_owners += 1;
                if !was_zero_live {
                    enc_owner_coexec_tokens = enc_owner_coexec_tokens.saturating_add(rank_live);
                }
                if was_zero_live && crate::prefill_policy::is_terminal_prefill(g) {
                    rescued_zero_live = true;
                }
            }
            DpEpRankAction::Decode(_)
            | DpEpRankAction::SpecWidthOne(_)
            | DpEpRankAction::SplitVerify { .. } => {
                if was_zero_live {
                    rescued_zero_live = true;
                }
            }
            DpEpRankAction::ZeroLive(_) => {}
        }
    }

    if coexec_prefill_owners < enc_owners || !rescued_zero_live {
        return false;
    }
    // When closed-loop stall slicing intentionally narrowed a non-interactive
    // prefill chunk into a smaller `coexec_prefill` rung to honor the active
    // interactive/background ITL envelope, accept the sliced co-exec wave
    // instead of rejecting it back to an oversized un-sliced `EncoderOnly`
    // chunk.
    if stall_bounded_qos {
        return true;
    }

    let tbo_active = strip_policy.ep_prefill_tbo_min_tokens > 0;
    if enc_owners >= 2 {
        if enc_owner_coexec_tokens < enc_tokens || (tbo_active && any_coexec_rank_has_local_decode)
        {
            return false;
        }
    } else if enc_owners == 1 && enc_owner_coexec_tokens < enc_tokens {
        if ready_non_overlap_prefill_ranks(reports, strip_policy) >= 2
            && enc_owner_coexec_tokens.saturating_mul(2) <= enc_tokens
        {
            return false;
        }
        let total_decode: usize = reports
            .iter()
            .map(|r| r.spec_lanes.saturating_add(r.decode_lanes))
            .sum();
        if tbo_active
            && any_coexec_rank_has_local_decode
            && total_decode >= COEXEC_HEAVY_SWARM_DECODE_LANES
            && enc_owner_coexec_tokens.saturating_mul(4) <= enc_tokens
        {
            return false;
        }
    }

    true
}

#[cfg(test)]
mod wide_prefill_work_efficiency_tests {
    use std::sync::{Arc, Mutex};

    use super::*;
    use crate::rank_group::{
        decide_dp_ep_step, DpEpGraphDurationTracker, DpEpPackedPrefill, DpEpPrefillCandidate,
    };

    fn mk_export1_tbo_rank(
        tracker: Option<Arc<Mutex<DpEpGraphDurationTracker>>>,
        decode_lanes: usize,
    ) -> DpEpRankStepReport {
        DpEpRankStepReport {
            generation: 1,
            continuous: true,
            ep_hetero_recv_tokens: 8_192,
            ep_max_local_tokens: 1_023,
            ep_tbo_hetero_recv_tokens: 8_192,
            ep_prefill_tbo_min_tokens: 1_024,
            ep_coexec_prefill_max_tokens: 2_048,
            zero_live_full_main_graph: Some(Arc::from("speculative1x1")),
            zero_live_full_main_two_strip_graph: Some(Arc::from("terminal_prefill1024")),
            zero_live_encoder_graph: Some(Arc::from("prefill256")),
            zero_live_encoder_two_strip_graph: Some(Arc::from("prefill1024")),
            decode_lanes,
            decode_tokens: decode_lanes,
            decode_graph: (decode_lanes > 0).then(|| format!("decode{decode_lanes}")),
            dp_ep_graph_durations: tracker,
            ..Default::default()
        }
    }

    fn push_coexec_ladder(r: &mut DpEpRankStepReport, remaining: usize) {
        for cap in [512usize, 1_024, 2_048] {
            let toks = remaining.min(cap);
            if toks > 0 {
                r.coexec_prefill_candidates.push(DpEpPrefillCandidate {
                    graph: format!("coexec_prefill{cap}"),
                    capacity: cap,
                    tokens: toks,
                    complete: true,
                    native: true,
                });
                r.coexec_prefill_candidate_waits.push(0);
            }
        }
    }

    fn terminal_rank(capacity: usize, tokens: usize, suffix: &str) -> DpEpRankStepReport {
        let mut r = mk_export1_tbo_rank(None, 0);
        r.prefill_candidates.push(DpEpPrefillCandidate {
            graph: format!("terminal_prefill1024{suffix}"),
            capacity: 1024,
            tokens,
            complete: true,
            native: true,
        });
        r.coexec_prefill_candidates.push(DpEpPrefillCandidate {
            graph: format!("coexec_terminal_prefill{capacity}{suffix}"),
            capacity,
            tokens,
            complete: true,
            native: true,
        });
        r
    }

    #[test]
    fn sim4_coexec_terminal_prefill_finishes_one_to_three_owners_beside_decode() {
        for (cap, tokens) in [(256, 129), (512, 391), (1024, 961)] {
            for suffix in ["", "-no-mtp"] {
                for owners in 1..=3 {
                    let reports = std::array::from_fn::<_, 4, _>(|rank| {
                        let mut r = if rank < owners {
                            let mut r = terminal_rank(cap, tokens, suffix);
                            if cap == 1024 {
                                // A cheaper prefix is available but leaves another turn.
                                r.coexec_prefill_candidates.push(DpEpPrefillCandidate {
                                    graph: format!("coexec_prefill512{suffix}"),
                                    capacity: 512,
                                    tokens: 512,
                                    complete: true,
                                    native: true,
                                });
                            }
                            r
                        } else {
                            mk_export1_tbo_rank(None, 4)
                        };
                        r.ep_hetero_recv_tokens = owners * tokens + (4 - owners) * 4;
                        r
                    });
                    let d = decide_dp_ep_step(&reports);
                    assert_eq!(d.kind, DpEpStepKind::HeteroMain);
                    for rank in 0..owners {
                        assert_eq!(
                            d.per_rank_actions[rank],
                            DpEpRankAction::Prefill(format!(
                                "coexec_terminal_prefill{cap}{suffix}"
                            ))
                        );
                        assert_eq!(d.local_live_tokens[rank], tokens);
                        assert_eq!(d.next_coexec_prefill_streak(rank, 1, true), 0);
                        assert_eq!(d.next_local_prefill_streak(rank, 1, true), 2);
                    }
                    for rank in owners..4 {
                        assert_eq!(
                            d.per_rank_actions[rank],
                            DpEpRankAction::Decode("decode4".into())
                        );
                        assert_eq!(d.local_live_tokens[rank], 4);
                    }
                }
            }
        }
    }

    #[test]
    fn sim4_coexec_terminal_prefill_respects_budget_and_legacy_fallback() {
        let mut reports = [
            terminal_rank(1024, 900, ""),
            mk_export1_tbo_rank(None, 1),
            mk_export1_tbo_rank(None, 1),
            mk_export1_tbo_rank(None, 1),
        ];
        for r in &mut reports {
            r.ep_hetero_recv_tokens = 900;
        }
        let native = decide_dp_ep_step(&reports);
        assert_eq!(native.kind, DpEpStepKind::Prefill);
        assert_eq!(native.graph, "terminal_prefill1024");
        assert_eq!(native.local_live_tokens, [900, 0, 0, 0]);

        // A separately offered prefix can fit. Never truncate the signed tail.
        reports[0]
            .coexec_prefill_candidates
            .push(DpEpPrefillCandidate {
                graph: "coexec_prefill512".into(),
                capacity: 512,
                tokens: 512,
                complete: true,
                native: true,
            });
        let prefix = decide_dp_ep_step(&reports);
        assert_eq!(prefix.local_live_tokens, [512, 1, 1, 1]);
        assert_eq!(
            prefix.per_rank_actions[0],
            DpEpRankAction::Prefill("coexec_prefill512".into())
        );

        reports[0].coexec_prefill_candidates.remove(0);
        for r in &mut reports {
            r.ep_hetero_recv_tokens = 8192;
        }
        assert_eq!(
            decide_dp_ep_step(&reports).per_rank_actions,
            prefix.per_rank_actions
        );
    }

    #[test]
    fn sim4_coexec_terminal_prefill_preserves_native_overlap_and_mixed_rank_fairness() {
        let mut reports = [
            terminal_rank(512, 391, ""),
            mk_export1_tbo_rank(None, 1),
            mk_export1_tbo_rank(None, 1),
            mk_export1_tbo_rank(None, 1),
        ];
        let c = &mut reports[0].prefill_candidates[0];
        c.graph = "terminal_prefill512".into();
        c.capacity = 512;
        let native = decide_dp_ep_step(&reports);
        assert_eq!(
            native.per_rank_actions[0],
            DpEpRankAction::Prefill("terminal_prefill512".into())
        );

        reports[0] = terminal_rank(1024, 800, "");
        reports[1] = terminal_rank(1024, 900, "");
        reports[0].decode_lanes = 1;
        reports[0].decode_graph = Some("decode1".into());
        reports[0].coexec_prefill_streak = 1;
        reports[0].local_prefill_streak = 1;
        let mixed = decide_dp_ep_step(&reports);
        assert_eq!(mixed.local_live_tokens, [800, 900, 1, 1]);
        assert_eq!(mixed.next_coexec_prefill_streak(0, 1, true), 0);
        reports[0].local_prefill_streak = crate::dp_ep_schedule::DP_EP_MAX_PREFILL_STREAK;
        let due = decide_dp_ep_step(&reports);
        assert_eq!(due.local_live_tokens, [1, 0, 1, 1]);
        assert_eq!(
            due.per_rank_actions[0],
            DpEpRankAction::Decode("decode1".into())
        );
    }

    #[test]
    fn sim4_coexec_terminal_prefill_needs_a_signed_slab_when_native_is_clamped() {
        let mut reports = [
            terminal_rank(1024, 853, ""),
            mk_export1_tbo_rank(None, 1),
            mk_export1_tbo_rank(None, 1),
            mk_export1_tbo_rank(None, 1),
        ];
        for r in &mut reports {
            r.ep_prefill_tbo_min_tokens = 0;
            r.ep_tbo_hetero_recv_tokens = 0;
            r.ep_max_local_tokens = 626;
        }
        let mixed = decide_dp_ep_step(&reports);
        assert_eq!(mixed.local_live_tokens, [853, 1, 1, 1]);
        assert_eq!(
            mixed.per_rank_actions[0],
            DpEpRankAction::Prefill("coexec_terminal_prefill1024".into())
        );
        // The world is limited by its smallest signed slab.
        reports[3].ep_coexec_prefill_max_tokens = 512;
        let native = decide_dp_ep_step(&reports);
        assert_eq!(native.graph, "terminal_prefill1024");
        assert_eq!(native.local_live_tokens, [853, 0, 0, 0]);
    }

    fn mk_long_ctx_swarm_tracker() -> Arc<Mutex<DpEpGraphDurationTracker>> {
        // Mirrors live Super Export #1 (`c141887` / `c141933`):
        // b64 decode ~65 ms -> ITL ceiling = 81.25 ms -> pacer paces `coexec`
        // down to `coexec_prefill512` (~78 ms) vs `1024` (~120 ms) and `2048` (~180 ms).
        let tracker = Arc::new(Mutex::new(DpEpGraphDurationTracker::default()));
        {
            let mut g = tracker.lock().unwrap();
            g.record("decode64", 65_000, true);
            g.record("decode4", 22_000, true);
            g.record("coexec_prefill512", 78_000, true);
            g.record("coexec_prefill1024", 120_000, true);
            g.record("coexec_prefill2048", 180_000, true);
        }
        tracker
    }

    #[test]
    fn two_strip_terminal_does_not_preempt_three_rank_tbo_encoder_while_single_strip_still_overlaps(
    ) {
        let tracker = mk_long_ctx_swarm_tracker();

        // 1. Rank 0 has two-strip `(2, 1)` `terminal_prefill4096` (3,000 tok) while
        //    Ranks 1..3 have two-strip `(2, 0)` `prefill4096` (4,096 tok each).
        //    `terminal_prefill4096` CANNOT overlap decode, so 3-rank W4A4-MX TBO
        //    `prefill4096` (12,288 tok) must win instead of letting 1-rank terminal
        //    get hijacked into `coexec_prefill512` (`c141933`).
        let mut reports: Vec<DpEpRankStepReport> = (0..4)
            .map(|r| mk_export1_tbo_rank((r == 0).then(|| Arc::clone(&tracker)), 64))
            .collect();
        reports[0].prefill_candidates.push(DpEpPrefillCandidate {
            graph: "terminal_prefill4096".into(),
            capacity: 4_096,
            tokens: 3_000,
            complete: true,
            native: true,
        });
        push_coexec_ladder(&mut reports[0], 3_000);
        for r in &mut reports[1..] {
            r.prefill_candidates.push(DpEpPrefillCandidate {
                graph: "prefill4096".into(),
                capacity: 4_096,
                tokens: 4_096,
                complete: false,
                native: true,
            });
            push_coexec_ladder(r, 4_096);
        }
        let d_enc = decide_dp_ep_step(&reports);
        assert_eq!(
            d_enc.kind,
            DpEpStepKind::HeteroMain,
            "3-rank two-strip TBO prefill4096 must execute natively (not coexec512): {d_enc:?}"
        );
        assert_eq!(
            d_enc.per_rank_actions,
            vec![
                DpEpRankAction::ZeroLive("prefill1024".into()),
                DpEpRankAction::Prefill("prefill4096".into()),
                DpEpRankAction::Prefill("prefill4096".into()),
                DpEpRankAction::Prefill("prefill4096".into()),
            ]
        );
        assert_eq!(d_enc.local_live_tokens, vec![0, 4_096, 4_096, 4_096]);

        // 2. Once Rank 0 hits `DP_EP_PREFILL_BYPASS_CAP` (2), its `(2, 1)`
        //    `terminal_prefill4096` (3,000 tok) is rescued cleanly AND refuses
        //    `coexec_prefill512` downgrade under multi-rank heavy backlog,
        //    finishing all 3,000 tokens in ONE W4A4-MX TBO wave instead of 6!
        reports[0].prefill_bypassed = crate::dp_ep_schedule::DP_EP_PREFILL_BYPASS_CAP;
        let d_term = decide_dp_ep_step(&reports);
        assert_eq!(
            d_term.kind,
            DpEpStepKind::HeteroMain,
            "bypass-starved 3,000-tok two-strip terminal must finish in one native TBO wave: {d_term:?}"
        );
        assert_eq!(
            d_term.per_rank_actions,
            vec![
                DpEpRankAction::Prefill("terminal_prefill4096".into()),
                DpEpRankAction::ZeroLive("terminal_prefill1024".into()),
                DpEpRankAction::ZeroLive("terminal_prefill1024".into()),
                DpEpRankAction::ZeroLive("terminal_prefill1024".into()),
            ]
        );

        // 3. True single-strip `(1, 1)` `terminal_prefill512` on Rank 0 STILL
        //    has `overlap_priority = true`, beating `prefill4096` and draining
        //    immediately alongside 3× `decode64` with zero decode pause.
        reports[0].prefill_bypassed = 0;
        reports[0].prefill_candidates.clear();
        reports[0].coexec_prefill_candidates.clear();
        reports[0].prefill_candidates.push(DpEpPrefillCandidate {
            graph: "terminal_prefill512".into(),
            capacity: 512,
            tokens: 400,
            complete: true,
            native: true,
        });
        let d_short = decide_dp_ep_step(&reports);
        assert_eq!(d_short.kind, DpEpStepKind::HeteroMain);
        assert_eq!(
            d_short.per_rank_actions,
            vec![
                DpEpRankAction::Prefill("terminal_prefill512".into()),
                DpEpRankAction::Decode("decode64".into()),
                DpEpRankAction::Decode("decode64".into()),
                DpEpRankAction::Decode("decode64".into()),
            ]
        );
    }

    #[test]
    fn packed_tbo_and_multi_rank_tbo_never_downgrade_to_coexec_prefill() {
        let tracker = mk_long_ctx_swarm_tracker();

        // 1. Multi-request W4A4-MX TBO `packed-terminal-prefill-b4-w1024-p4096`
        //    (3,600 tok across 4 requests) must NEVER be hijacked into single-request
        //    8-bit `coexec_prefill*`.
        let mut packed_reports: Vec<DpEpRankStepReport> = (0..4)
            .map(|r| mk_export1_tbo_rank((r == 0).then(|| Arc::clone(&tracker)), 64))
            .collect();
        packed_reports[0].packed_prefill = Some(DpEpPackedPrefill {
            graph: "packed-terminal-prefill-b4-w1024-p4096".into(),
            batch: 4,
            capacity: 4_096,
            tokens: 3_600,
        });
        packed_reports[0].prefill_waited = 2;
        push_coexec_ladder(&mut packed_reports[0], 1_024);
        let d_packed = decide_dp_ep_step(&packed_reports);
        assert_eq!(
            d_packed.kind,
            DpEpStepKind::HeteroMain,
            "packed TBO terminal must stay native packed (never coexec_prefill): {d_packed:?}"
        );
        assert_eq!(
            d_packed.per_rank_actions[0],
            DpEpRankAction::PackedPrefill("packed-terminal-prefill-b4-w1024-p4096".into())
        );

        // 2. 2P+2D mixed TBO `prefill4096` (8,192 tok) must NOT shrink to 2× `coexec_prefill512`
        //    (1,024 tok, 8x collapse) or 2× `coexec_prefill2048` (4,096 tok, 2x collapse).
        let mut two_p: Vec<DpEpRankStepReport> = (0..4)
            .map(|r| mk_export1_tbo_rank((r == 0).then(|| Arc::clone(&tracker)), 64))
            .collect();
        for r in &mut two_p[..2] {
            r.prefill_candidates.push(DpEpPrefillCandidate {
                graph: "prefill4096".into(),
                capacity: 4_096,
                tokens: 4_096,
                complete: false,
                native: true,
            });
            r.prefill_waited = 2;
            push_coexec_ladder(r, 4_096);
        }
        let d_two_p = decide_dp_ep_step(&two_p);
        assert_eq!(d_two_p.kind, DpEpStepKind::HeteroMain);
        assert_eq!(
            d_two_p.per_rank_actions,
            vec![
                DpEpRankAction::Prefill("prefill4096".into()),
                DpEpRankAction::Prefill("prefill4096".into()),
                DpEpRankAction::ZeroLive("prefill1024".into()),
                DpEpRankAction::ZeroLive("prefill1024".into()),
            ]
        );
    }

    #[test]
    fn lone_mixed_tbo_rank_refuses_4x_coexec512_collapse_at_c64_plus_while_light_c16_keeps_itl_coexec(
    ) {
        let tracker = mk_long_ctx_swarm_tracker();

        // 1. Heavy swarm (`C=256`, 64 decode lanes/rank, `prefill_waited = 0`):
        //    Rank 0 has 4,096-tok `prefill4096` paced down to `coexec_prefill512` (8x collapse).
        //    Refusing `coexec_prefill512` lets `should_coalesce_low_occupancy_prefill`
        //    run full-fleet `Decode` for up to 2 rounds to coalesce arriving turns into
        //    multi-rank W4A4-MX TBO `prefill4096`, then launch native `prefill4096` on round 3!
        let mut heavy: Vec<DpEpRankStepReport> = (0..4)
            .map(|r| mk_export1_tbo_rank((r == 0).then(|| Arc::clone(&tracker)), 64))
            .collect();
        heavy[0].prefill_candidates.push(DpEpPrefillCandidate {
            graph: "prefill4096".into(),
            capacity: 4_096,
            tokens: 4_096,
            complete: false,
            native: true,
        });
        push_coexec_ladder(&mut heavy[0], 4_096);

        let d_coalesce = decide_dp_ep_step(&heavy);
        assert_eq!(
            d_coalesce.kind,
            DpEpStepKind::Decode,
            "heavy swarm lone 4096->512 collapse must defer to coalesce into multi-rank W4A4-MX TBO: {d_coalesce:?}"
        );

        heavy[0].prefill_waited = crate::dp_ep_schedule::DP_EP_COALESCE_SINGLE_OWNER_DECODE_ROUNDS;
        let d_fire = decide_dp_ep_step(&heavy);
        assert_eq!(d_fire.kind, DpEpStepKind::HeteroMain);
        assert_eq!(
            d_fire.per_rank_actions[0],
            DpEpRankAction::Prefill("prefill4096".into()),
            "after bounded coalescing wait, heavy swarm must run native W4A4-MX TBO prefill4096: {d_fire:?}"
        );

        // 2. Light interactive R3 (`C=16`, 4 decode lanes/rank < 64 fleet threshold):
        //    Lone Rank 0 with 4,096-tok `prefill4096` STILL accepts `coexec_prefill512`
        //    so interactive siblings stream tokens without a ~190 ms prefill freeze!
        let mut light: Vec<DpEpRankStepReport> = (0..4)
            .map(|r| mk_export1_tbo_rank((r == 0).then(|| Arc::clone(&tracker)), 4))
            .collect();
        light[0].prefill_candidates.push(DpEpPrefillCandidate {
            graph: "prefill4096".into(),
            capacity: 4_096,
            tokens: 4_096,
            complete: false,
            native: true,
        });
        push_coexec_ladder(&mut light[0], 4_096);
        let d_light = decide_dp_ep_step(&light);
        assert_eq!(d_light.kind, DpEpStepKind::HeteroMain);
        assert_eq!(
            d_light.per_rank_actions,
            vec![
                DpEpRankAction::Prefill("coexec_prefill512".into()),
                DpEpRankAction::Decode("decode4".into()),
                DpEpRankAction::Decode("decode4".into()),
                DpEpRankAction::Decode("decode4".into()),
            ]
        );
    }

    #[test]
    fn coexec_pass1b_rides_ready_single_strip_short_turn_on_mixed_sibling_without_starving_decode()
    {
        let tracker = mk_long_ctx_swarm_tracker();
        let mut reports: Vec<DpEpRankStepReport> = (0..4)
            .map(|r| mk_export1_tbo_rank((r == 0).then(|| Arc::clone(&tracker)), 4))
            .collect();
        reports[0].prefill_candidates.push(DpEpPrefillCandidate {
            graph: "prefill4096".into(),
            capacity: 4_096,
            tokens: 4_096,
            complete: false,
            native: true,
        });
        push_coexec_ladder(&mut reports[0], 4_096);
        reports[1].prefill_candidates.push(DpEpPrefillCandidate {
            graph: "terminal_prefill512".into(),
            capacity: 512,
            tokens: 320,
            complete: true,
            native: true,
        });

        let enc_live = [4_096, 0, 0, 0];
        let strip = EpStripPolicy::from_reports(&reports);
        let (_, dec) = try_decide_coexec_prefill(&reports, &enc_live, 1, 50, 8_192, strip)
            .expect("coexec with short-turn ride-along");
        let dec = dec.expect("hetero coexec");
        assert_eq!(
            dec.per_rank_actions,
            vec![
                DpEpRankAction::Prefill("coexec_prefill512".into()),
                DpEpRankAction::Prefill("terminal_prefill512".into()),
                DpEpRankAction::Decode("decode4".into()),
                DpEpRankAction::Decode("decode4".into()),
            ],
            "mixed sibling with streak=0 should co-launch ready single-strip terminal_prefill512 while siblings decode"
        );

        // Once Rank 1 already ran a local prefill (`local_prefill_streak >= 1`), it
        // runs local `Decode` instead of starving its local decoders.
        reports[1].local_prefill_streak = 1;
        let (_, dec_yield) = try_decide_coexec_prefill(&reports, &enc_live, 1, 51, 8_192, strip)
            .expect("coexec respecting sibling local_prefill_streak");
        assert_eq!(
            dec_yield.expect("hetero coexec").per_rank_actions[1],
            DpEpRankAction::Decode("decode4".into())
        );
    }
}

#[cfg(test)]
mod coexec_pacing_tests {
    use std::sync::{Arc, Mutex};

    use super::*;
    use crate::rank_group::{DpEpGraphDurationTracker, DpEpPackedPrefill, DpEpPrefillCandidate};

    fn mk_paced_reports(
        tracker: Option<Arc<Mutex<DpEpGraphDurationTracker>>>,
        decode_graph: &str,
        prefill_wait: u32,
    ) -> Vec<DpEpRankStepReport> {
        let mut reports: Vec<DpEpRankStepReport> = (0..4)
            .map(|r| DpEpRankStepReport {
                continuous: true,
                ep_hetero_recv_tokens: 8_192,
                ep_coexec_prefill_max_tokens: 2_048,
                zero_live_full_main_graph: Some(Arc::from("speculative1x1")),
                zero_live_encoder_graph: Some(Arc::from("prefill128")),
                dp_ep_graph_durations: (r == 0).then(|| tracker.clone()).flatten(),
                ..DpEpRankStepReport::default()
            })
            .collect();
        for cap in [512usize, 1_024, 2_048] {
            reports[0]
                .coexec_prefill_candidates
                .push(DpEpPrefillCandidate {
                    graph: format!("coexec_prefill{cap}"),
                    capacity: cap,
                    tokens: cap,
                    complete: true,
                    native: true,
                });
            reports[0].coexec_prefill_candidate_waits.push(prefill_wait);
        }
        for rep in &mut reports[1..] {
            rep.decode_lanes = 16;
            rep.decode_tokens = 16;
            rep.decode_graph = Some(decode_graph.to_string());
        }
        reports
    }

    #[test]
    fn coexec_itl_pacer_matches_sibling_decode_duration_across_light_medium_heavy_and_starved() {
        let tracker = Arc::new(Mutex::new(DpEpGraphDurationTracker::default()));
        {
            let mut g = tracker.lock().unwrap();
            g.record("coexec_prefill512", 48_000, true);
            g.record("coexec_prefill1024", 92_000, true);
            g.record("coexec_prefill2048", 180_000, true);
            g.record("decode_ultra_fast", 25_000, true); // ceiling 40 ms -> picks 512 (narrowest)
            g.record("decode_light", 55_000, true); // ceiling 70 ms -> picks 512 (48 ms <= 70 ms)
            g.record("decode_medium", 95_000, true); // ceiling 118.75 ms -> picks 1024 (92 ms <= 118.75 ms)
            g.record("decode_heavy", 160_000, true); // ceiling 200 ms -> picks 2048 (180 ms <= 200 ms)
        }

        let enc_live = [4_096, 0, 0, 0];
        for (decode_graph, expected_coexec) in [
            ("decode_ultra_fast", "coexec_prefill512"),
            ("decode_light", "coexec_prefill512"),
            ("decode_medium", "coexec_prefill1024"),
            ("decode_heavy", "coexec_prefill2048"),
        ] {
            let reports = mk_paced_reports(Some(Arc::clone(&tracker)), decode_graph, 0);
            let strip = EpStripPolicy::from_reports(&reports);
            let (elected, dec) =
                try_decide_coexec_prefill(&reports, &enc_live, 1, 10, 8_192, strip)
                    .expect("coexec wave");
            let dec = dec.expect("hetero coexec decision");
            assert_eq!(
                dec.per_rank_actions[0],
                DpEpRankAction::Prefill(expected_coexec.to_string()),
                "decode_graph={decode_graph} should pace to {expected_coexec}"
            );
            assert!(matches!(
                elected,
                crate::dp_ep_schedule::ElectedDpEpPrefill::Single { ref graph, .. }
                    if graph == expected_coexec
            ));
        }

        // Starved prefill overrides ITL pacing so cold prompts never starve behind light decode.
        let mut starved_reports = mk_paced_reports(
            Some(Arc::clone(&tracker)),
            "decode_light",
            crate::dp_ep_schedule::DP_EP_PREFILL_STARVE_STEPS,
        );
        starved_reports[0]
            .prefill_candidates
            .push(DpEpPrefillCandidate {
                graph: "prefill4096".to_string(),
                capacity: 4_096,
                tokens: 4_096,
                complete: false,
                native: true,
            });
        starved_reports[0]
            .prefill_candidate_waits
            .push(crate::dp_ep_schedule::DP_EP_PREFILL_STARVE_STEPS);
        starved_reports[0].prefill_waited = 4;
        let strip = EpStripPolicy::from_reports(&starved_reports);
        let (_, dec) = try_decide_coexec_prefill(&starved_reports, &enc_live, 1, 11, 8_192, strip)
            .expect("starved coexec wave");
        assert_eq!(
            dec.expect("starved hetero").per_rank_actions[0],
            DpEpRankAction::Prefill("coexec_prefill2048".to_string())
        );
    }

    #[test]
    fn coexec_itl_pacer_scales_from_single_anchor_and_falls_back_cleanly_when_uncalibrated() {
        // Cold-start affine scaling: only `terminal_prefill2048` (180 ms) + `decode_light` (55 ms)
        // observed; pacer still estimates `coexec_prefill512` (~54 ms <= 70 ms) and picks 512.
        let tracker = Arc::new(Mutex::new(DpEpGraphDurationTracker::default()));
        {
            let mut g = tracker.lock().unwrap();
            g.record("terminal_prefill2048", 180_000, true);
            g.record("decode_light", 55_000, true);
        }
        let enc_live = [4_096, 0, 0, 0];
        let reports = mk_paced_reports(Some(Arc::clone(&tracker)), "decode_light", 0);
        let strip = EpStripPolicy::from_reports(&reports);
        let (_, dec) =
            try_decide_coexec_prefill(&reports, &enc_live, 1, 20, 8_192, strip).expect("coexec");
        assert_eq!(
            dec.expect("scaled coexec").per_rank_actions[0],
            DpEpRankAction::Prefill("coexec_prefill512".to_string())
        );

        // Uncalibrated (no tracker): preserves legacy `hetero_capacity_order`
        // (`decode_active = true` prefers smallest bucket `coexec_prefill512`).
        let uncal = mk_paced_reports(None, "decode_light", 0);
        let (_, dec_uncal) =
            try_decide_coexec_prefill(&uncal, &enc_live, 1, 21, 8_192, strip).expect("uncal");
        assert_eq!(
            dec_uncal.expect("uncal coexec").per_rank_actions[0],
            DpEpRankAction::Prefill("coexec_prefill512".to_string())
        );
    }

    #[test]
    fn coexec_local_decode_fairness_yields_on_mixed_rank_but_never_on_dedicated_1p3d() {
        let enc_live = [4_096, 0, 0, 0];
        let mut reports = mk_paced_reports(None, "decode16", 0);
        let strip = EpStripPolicy::from_reports(&reports);
        let (elected, dec) =
            try_decide_coexec_prefill(&reports, &enc_live, 1, 30, 8_192, strip).expect("coexec");
        let dec = dec.expect("hetero coexec");

        // Dedicated 1P+3D (`rank 0` has 0 local decode/spec lanes): never yields even with
        // `coexec_prefill_streak >= 1` because no local decode lanes are parked on rank 0,
        // and `next_coexec_prefill_streak` stays strictly 0 when `has_local_decode == false`.
        assert_eq!(dec.next_coexec_prefill_streak(0, 0, false), 0);
        reports[0].coexec_prefill_streak = 4;
        assert!(!crate::dp_ep_schedule::should_defer_hetero_prefill(
            &reports,
            &elected,
            Some(&dec)
        ));

        // Mixed rank (`rank 0` owns ordinary unmasked local decode lanes):
        // step 0 runs (`streak == 0`), `next_coexec_prefill_streak` advances to 1
        // without requiring packed-mask grammar lanes, and step 1 yields 1 full-fleet
        // decode round (`streak >= 1`) so local decoders never starve.
        reports[0].decode_lanes = 8;
        reports[0].masked_prefill_streak = 0;
        reports[0].coexec_prefill_streak = 0;
        assert!(!crate::dp_ep_schedule::should_defer_hetero_prefill(
            &reports,
            &elected,
            Some(&dec)
        ));
        let next_streak = dec.next_coexec_prefill_streak(0, 0, true);
        assert_eq!(next_streak, 1);
        assert_eq!(
            dec.next_coexec_prefill_streak(1, 2, true),
            0,
            "sibling decode rank resets mixed coexec streak to 0"
        );
        reports[0].coexec_prefill_streak = next_streak;
        assert!(crate::dp_ep_schedule::should_defer_hetero_prefill(
            &reports,
            &elected,
            Some(&dec)
        ));
    }

    #[test]
    fn tbo_suffix_strip_signature_classifies_export1_prefill_catalog_and_blocks_layer20_deadlock() {
        let policy = EpStripPolicy {
            ep_ping_pong: false,
            ep_max_local_tokens: 1023,
            ep_tbo_hetero_recv_tokens: 8192,
            ep_prefill_tbo_min_tokens: 1024,
            ep_coexec_prefill_max_tokens: 2048,
        };
        let s11 = Some(PrefillStripSig {
            encoder: 1,
            suffix: 1,
        });
        let s21 = Some(PrefillStripSig {
            encoder: 2,
            suffix: 1,
        });
        let s22 = Some(PrefillStripSig {
            encoder: 2,
            suffix: 2,
        });
        let s20 = Some(PrefillStripSig {
            encoder: 2,
            suffix: 0,
        });

        // Single-strip full-main graphs (40 EP collectives).
        assert_eq!(
            policy.prefill_strip_sig("terminal_prefill512", 512, true),
            s11
        );
        assert_eq!(
            policy.prefill_strip_sig("packed-terminal-prefill-b4-w128-p512", 512, true),
            s11
        );
        assert_eq!(
            policy.prefill_strip_sig("coexec_prefill1024", 1024, true),
            s11
        );
        assert_eq!(
            policy.prefill_strip_sig("coexec_prefill2048", 2048, true),
            s11
        );

        // Two-strip encoder + one-strip decoder suffix (60 EP collectives).
        for (graph, cap) in [
            ("terminal_prefill1024", 1024),
            ("terminal_prefill2048", 2048),
            ("terminal_prefill3072", 3072),
            ("terminal_prefill4096", 4096),
            ("packed-terminal-prefill-b2-w1024-p2048", 2048),
            ("packed-terminal-prefill-b2-w2048-p4096", 4096),
            ("packed-terminal-prefill-b4-w512-p2048", 2048),
            ("packed-terminal-prefill-b4-w1024-p4096", 4096),
            ("terminal_packed_prefill4x1024", 1024),
        ] {
            assert_eq!(
                policy.prefill_strip_sig(graph, cap, true),
                s21,
                "{graph} must classify (2, 1)"
            );
        }

        // Two-strip encoder + two-strip decoder suffix (80 EP collectives).
        for (graph, cap) in [
            ("packed-terminal-prefill-b8-w128-p1024", 1024),
            ("packed-terminal-prefill-b16-w128-p1024", 1024),
            ("packed-terminal-prefill-b8-w256-p2048", 2048),
            ("packed-terminal-prefill-b16-w128-p2048", 2048),
            ("packed-terminal-prefill-b8-w512-p4096", 4096),
            ("packed-terminal-prefill-b16-w256-p4096", 4096),
            ("terminal_packed_prefill8x2048", 2048),
        ] {
            assert_eq!(
                policy.prefill_strip_sig(graph, cap, true),
                s22,
                "{graph} must classify (2, 2)"
            );
        }

        // Encoder-only two-strip graphs have no decoder suffix (`suffix == 0`).
        assert_eq!(policy.prefill_strip_sig("prefill1024", 1024, false), s20);
        assert_eq!(
            policy.prefill_strip_sig("packed-prefill-b8-w512-p4096", 4096, false),
            s20
        );

        let mk_tbo_report = || DpEpRankStepReport {
            generation: 1,
            continuous: true,
            ep_hetero_recv_tokens: 16_384,
            ep_max_local_tokens: 1023,
            ep_tbo_hetero_recv_tokens: 8192,
            ep_prefill_tbo_min_tokens: 1024,
            zero_live_full_main_graph: Some("terminal_prefill512".into()),
            zero_live_full_main_two_strip_graph: Some("terminal_prefill1024".into()),
            ..Default::default()
        };

        // Case 1 (exact C32 repro): `terminal_prefill1024` (2, 1) must NEVER mix with
        // `packed-terminal-prefill-b8-w128-p1024` (2, 2), while still allowing `(2, 1)`
        // `packed-terminal-prefill-b4-w512-p2048` on another sibling rank.
        let mut r0 = mk_tbo_report();
        r0.prefill_candidates.push(DpEpPrefillCandidate {
            graph: "terminal_prefill2048".into(),
            capacity: 2048,
            tokens: 1800,
            complete: true,
            native: true,
        });
        let mut r1 = mk_tbo_report();
        r1.prefill_candidates.push(DpEpPrefillCandidate {
            graph: "terminal_prefill1024".into(),
            capacity: 1024,
            tokens: 900,
            complete: true,
            native: true,
        });
        let mut r2 = mk_tbo_report();
        r2.packed_prefill = Some(DpEpPackedPrefill {
            graph: "packed-terminal-prefill-b4-w512-p2048".into(),
            batch: 4,
            capacity: 2048,
            tokens: 1600,
        });
        let mut r3 = mk_tbo_report();
        r3.packed_prefill = Some(DpEpPackedPrefill {
            graph: "packed-terminal-prefill-b8-w128-p1024".into(),
            batch: 8,
            capacity: 1024,
            tokens: 800,
        });
        let reports_single_anchor = vec![r0, r1, r2, r3];
        let dec = try_decide_hetero_prefill(
            &reports_single_anchor,
            1,
            3165,
            "terminal_prefill1024",
            1024,
            true,
            16_384,
            policy,
        )
        .expect("hetero (2, 1) decision");
        assert_eq!(
            dec.per_rank_actions,
            vec![
                DpEpRankAction::Prefill("terminal_prefill2048".into()),
                DpEpRankAction::Prefill("terminal_prefill1024".into()),
                DpEpRankAction::PackedPrefill("packed-terminal-prefill-b4-w512-p2048".into()),
                DpEpRankAction::ZeroLive("terminal_prefill1024".into()),
            ],
            "(2, 2) b8-w128-p1024 must NOT ride inside a (2, 1) terminal_prefill1024 wave"
        );

        // Case 2 (symmetric packed-anchor): `packed-terminal-prefill-b8-w128-p1024` (2, 2)
        // may overlap another (2, 2) packed prefill, MUST NOT mix (2, 1) `terminal_prefill1024`
        // or (2, 1) `b4-w512-p2048`, and MUST use `(2, 2)` `winner_graph` as ZeroLive fallback
        // (never `(2, 1)` `zero_live_full_main_two_strip_graph`).
        let mut p0 = mk_tbo_report();
        p0.packed_prefill = Some(DpEpPackedPrefill {
            graph: "packed-terminal-prefill-b8-w128-p1024".into(),
            batch: 8,
            capacity: 1024,
            tokens: 800,
        });
        let mut p1 = mk_tbo_report();
        p1.packed_prefill = Some(DpEpPackedPrefill {
            graph: "packed-terminal-prefill-b16-w128-p2048".into(),
            batch: 16,
            capacity: 2048,
            tokens: 1500,
        });
        let mut p2 = mk_tbo_report();
        p2.prefill_candidates.push(DpEpPrefillCandidate {
            graph: "terminal_prefill1024".into(),
            capacity: 1024,
            tokens: 900,
            complete: true,
            native: true,
        });
        p2.packed_prefill = Some(DpEpPackedPrefill {
            graph: "packed-terminal-prefill-b4-w512-p2048".into(),
            batch: 4,
            capacity: 2048,
            tokens: 1600,
        });
        let p3 = mk_tbo_report();
        let reports_packed_anchor = vec![p0, p1, p2, p3];
        let dec_packed = try_decide_hetero_packed_prefill(
            &reports_packed_anchor,
            1,
            3166,
            "packed-terminal-prefill-b8-w128-p1024",
            &[800, 0, 0, 0],
            16_384,
            policy,
        )
        .expect("hetero (2, 2) packed decision");
        assert_eq!(
            dec_packed.per_rank_actions,
            vec![
                DpEpRankAction::PackedPrefill("packed-terminal-prefill-b8-w128-p1024".into()),
                DpEpRankAction::PackedPrefill("packed-terminal-prefill-b16-w128-p2048".into()),
                DpEpRankAction::ZeroLive("packed-terminal-prefill-b8-w128-p1024".into()),
                DpEpRankAction::ZeroLive("packed-terminal-prefill-b8-w128-p1024".into()),
            ],
            "(2, 2) packed wave must pair only with (2, 2) graphs and fall back to (2, 2) ZeroLive"
        );

        // Case 3: when only one rank has a `(2, 2)` packed prefill and all siblings are `(2, 1)`
        // or idle, `try_decide_hetero_packed_prefill` falls back cleanly to homogeneous `None`.
        let mut h0 = mk_tbo_report();
        h0.packed_prefill = Some(DpEpPackedPrefill {
            graph: "packed-terminal-prefill-b8-w128-p1024".into(),
            batch: 8,
            capacity: 1024,
            tokens: 800,
        });
        let mut h1 = mk_tbo_report();
        h1.prefill_candidates.push(DpEpPrefillCandidate {
            graph: "terminal_prefill1024".into(),
            capacity: 1024,
            tokens: 900,
            complete: true,
            native: true,
        });
        let h2 = mk_tbo_report();
        let h3 = mk_tbo_report();
        assert!(
            try_decide_hetero_packed_prefill(
                &[h0, h1, h2, h3],
                1,
                3167,
                "packed-terminal-prefill-b8-w128-p1024",
                &[800, 0, 0, 0],
                16_384,
                policy,
            )
            .is_none(),
            "single (2, 2) rank with only (2, 1)/idle siblings must fall back to homogeneous"
        );
    }

    #[test]
    fn two_strip_tbo_terminal_prefill_upgrades_to_coexec_while_single_strip_and_homogeneous_stay_native(
    ) {
        use std::sync::Arc;

        let mk_tbo_report = || DpEpRankStepReport {
            generation: 1,
            continuous: true,
            ep_hetero_recv_tokens: 8_192,
            ep_max_local_tokens: 1_023,
            ep_tbo_hetero_recv_tokens: 8_192,
            ep_prefill_tbo_min_tokens: 1_024,
            ep_coexec_prefill_max_tokens: 2_048,
            zero_live_full_main_graph: Some(Arc::from("speculative1x1")),
            zero_live_full_main_two_strip_graph: Some(Arc::from("terminal_prefill1024")),
            ..Default::default()
        };
        let mk_decode_rank = || {
            let mut r = mk_tbo_report();
            r.decode_lanes = 64;
            r.decode_tokens = 64;
            r.decode_graph = Some("decode64".to_string());
            r
        };

        // 1. Two-strip TBO `terminal_prefill2048` on rank 0 + 3 active decoding
        //    siblings -> upgrades to `coexec_prefill*` + 3× `Decode` (0 ZeroLive).
        let mut r0 = mk_tbo_report();
        r0.prefill_candidates.push(DpEpPrefillCandidate {
            graph: "terminal_prefill2048".into(),
            capacity: 2_048,
            tokens: 1_800,
            complete: true,
            native: true,
        });
        for &(g, cap, toks) in &[
            ("coexec_prefill512", 512usize, 512usize),
            ("coexec_prefill1024", 1_024, 1_024),
            ("coexec_prefill2048", 2_048, 1_671),
        ] {
            r0.coexec_prefill_candidates.push(DpEpPrefillCandidate {
                graph: g.into(),
                capacity: cap,
                tokens: toks,
                complete: true,
                native: true,
            });
        }
        r0.prefill_waited = 2;
        let dec = crate::rank_group::decide_dp_ep_step(&[
            r0,
            mk_decode_rank(),
            mk_decode_rank(),
            mk_decode_rank(),
        ]);
        assert_eq!(dec.kind, DpEpStepKind::HeteroMain);
        assert!(
            matches!(
                &dec.per_rank_actions[0],
                DpEpRankAction::Prefill(g) if crate::prefill_policy::is_coexec_prefill(g.as_str())
            ),
            "rank 0 must sub-chunk two-strip terminal via coexec_prefill*, got {:?}",
            dec.per_rank_actions
        );
        for rank in 1..4 {
            assert_eq!(
                dec.per_rank_actions[rank],
                DpEpRankAction::Decode("decode64".into()),
                "sibling rank {rank} must keep decoding instead of freezing ZeroLive"
            );
        }

        // 2. All 4 ranks carry two-strip `terminal_prefill4096` (0 decoding siblings) ->
        //    stays 4-rank homogeneous `terminal_prefill4096` (no coexec downgrade).
        let hom_reports: Vec<DpEpRankStepReport> = (0..4)
            .map(|_| {
                let mut r = mk_tbo_report();
                r.prefill_candidates.push(DpEpPrefillCandidate {
                    graph: "terminal_prefill4096".into(),
                    capacity: 4_096,
                    tokens: 4_096,
                    complete: true,
                    native: true,
                });
                r.coexec_prefill_candidates.push(DpEpPrefillCandidate {
                    graph: "coexec_prefill2048".into(),
                    capacity: 2_048,
                    tokens: 2_048,
                    complete: true,
                    native: true,
                });
                r
            })
            .collect();
        let hom = crate::rank_group::decide_dp_ep_step(&hom_reports);
        assert_eq!(hom.kind, DpEpStepKind::Prefill);
        assert_eq!(hom.graph, "terminal_prefill4096");

        // 3. Single-strip `terminal_prefill512` on rank 0 + 3 decoding siblings ->
        //    stays native single-strip `HeteroMain` (`terminal_prefill512` + 3× `Decode`).
        let mut s0 = mk_tbo_report();
        s0.prefill_candidates.push(DpEpPrefillCandidate {
            graph: "terminal_prefill512".into(),
            capacity: 512,
            tokens: 400,
            complete: true,
            native: true,
        });
        s0.prefill_waited = 2;
        let single = crate::rank_group::decide_dp_ep_step(&[
            s0,
            mk_decode_rank(),
            mk_decode_rank(),
            mk_decode_rank(),
        ]);
        assert_eq!(single.kind, DpEpStepKind::HeteroMain);
        assert_eq!(
            single.per_rank_actions[0],
            DpEpRankAction::Prefill("terminal_prefill512".into())
        );
        for rank in 1..4 {
            assert_eq!(
                single.per_rank_actions[rank],
                DpEpRankAction::Decode("decode64".into())
            );
        }
    }

    #[test]
    fn coexec_terminal_prefill_costs_do_not_alias_non_sampling_chunks() {
        let tracker = Arc::new(Mutex::new(DpEpGraphDurationTracker::default()));
        {
            let mut g = tracker.lock().unwrap();
            g.record("decode16", 20_000, true);
            g.record_coexec_context("coexec_prefill512", 4000, 512, 20_000, None);
            g.record_coexec_context("coexec_terminal_prefill512", 4000, 400, 41_000, None);
            g.record_coexec_context("coexec_terminal_prefill256-no-mtp", 4000, 129, 16_000, None);
            assert_eq!(
                g.coexec_duration_us("coexec_prefill512", 4000),
                Some(20_000)
            );
            assert_eq!(
                g.coexec_duration_us("coexec_terminal_prefill512", 4000),
                Some(41_000)
            );
        }
        let reports = mk_paced_reports(Some(tracker), "decode16", 0);
        let strip = EpStripPolicy::from_reports(&reports);
        let pacer = CoexecItlPacer::from_reports(&reports, &[900, 0, 0, 0], strip);
        assert_eq!(
            pacer.estimate_us("coexec_terminal_prefill256-no-mtp", 256, 129, 4000),
            Some(16_000)
        );
        assert_eq!(
            pacer.estimate_us("coexec_terminal_prefill1024", 1024, 1024, 4000),
            Some(70_000)
        );
    }

    #[test]
    fn coexec_context_ema_separates_short_and_long_kv_buckets_and_resists_sibling_pollution() {
        let mut tracker = crate::rank_group::DpEpGraphDurationTracker::default();

        // 1. Bucket boundaries (`<16k`, `16k..48k`, `48k..96k`, `>=96k`).
        assert_eq!(coexec_ctx_bucket(0), 0);
        assert_eq!(coexec_ctx_bucket(16_383), 0);
        assert_eq!(coexec_ctx_bucket(16_384), 1);
        assert_eq!(coexec_ctx_bucket(49_151), 1);
        assert_eq!(coexec_ctx_bucket(49_152), 2);
        assert_eq!(coexec_ctx_bucket(98_303), 2);
        assert_eq!(coexec_ctx_bucket(98_304), 3);

        // 2. Fast 4k measurement latches `hetero_min_us` at 20 ms, while a 72k
        //    measurement (72 ms) is retained independently in bucket 2 instead
        //    of being discarded by the permanent minimum.
        tracker.record_coexec_context("coexec_prefill2048", 4_096, 2_048, 20_000, Some(18_000));
        tracker.record_coexec_context("coexec_prefill2048", 72_000, 2_048, 72_000, Some(22_000));
        assert_eq!(tracker.duration_us("coexec_prefill2048"), Some(20_000));
        assert_eq!(
            tracker.coexec_duration_us("coexec_prefill2048", 4_096),
            Some(20_000)
        );
        assert_eq!(
            tracker.coexec_duration_us("coexec_prefill2048", 72_000),
            Some(72_000)
        );
        // Monotonic lower-bucket fallback: unmeasured bucket 1 (32k) falls back
        // to bucket 0 (20 ms), NEVER upward to bucket 2 (72 ms); unmeasured
        // bucket 3 (120k) inherits bucket 2 (72 ms).
        assert_eq!(
            tracker.coexec_duration_us("coexec_prefill2048", 32_000),
            Some(20_000)
        );
        assert_eq!(
            tracker.coexec_duration_us("coexec_prefill2048", 120_000),
            Some(72_000)
        );

        // 3. Sibling-decode pollution guard: an exact sibling `Decode`/`SplitVerify`
        //    taking 60 ms (or 66 ms with +10% jitter) must NOT pull an established
        //    20 ms `coexec_prefill512` up.
        tracker.record_coexec_context("coexec_prefill512", 4_096, 512, 20_000, Some(18_000));
        tracker.record_coexec_context("coexec_prefill512", 4_096, 512, 60_000, Some(60_000));
        tracker.record_coexec_context("coexec_prefill512", 4_096, 512, 66_000, Some(60_000));
        assert_eq!(
            tracker.coexec_duration_us("coexec_prefill512", 4_096),
            Some(20_000),
            "sibling-dominated wave (including +10% jitter) must never inflate established faster coexec EMA"
        );
        // A genuinely faster wave (even sibling-dominated) still pulls downward.
        tracker.record_coexec_context("coexec_prefill512", 4_096, 512, 16_000, Some(18_000));
        assert!(
            tracker
                .coexec_duration_us("coexec_prefill512", 4_096)
                .unwrap()
                < 20_000,
            "faster observation must still pull EMA down"
        );

        // 4. Tiny partial-tail skip (`run_tokens < cap / 2`): an 80-token tail
        //    in `coexec_prefill512` must not pull down bucket 2's 30 ms estimate.
        tracker.record_coexec_context("coexec_prefill512", 72_000, 512, 30_000, Some(22_000));
        tracker.record_coexec_context("coexec_prefill512", 72_000, 80, 9_000, Some(9_000));
        assert_eq!(
            tracker.coexec_duration_us("coexec_prefill512", 72_000),
            Some(30_000),
            "tiny <cap/2 partial tail must not pull down full-chunk coexec EMA"
        );

        // 5. Winsorization bounds an isolated slow unguarded SplitVerify spike
        //    while allowing persistent slow waves to climb smoothly.
        let before = tracker
            .coexec_duration_us("coexec_prefill2048", 4_096)
            .unwrap();
        tracker.record_coexec_context("coexec_prefill2048", 4_096, 2_048, 120_000, None);
        let after_one = tracker
            .coexec_duration_us("coexec_prefill2048", 4_096)
            .unwrap();
        assert!(
            after_one <= before + (before / 4),
            "single 6x outlier must be winsorized: before={before} after={after_one}"
        );
    }

    #[test]
    fn coexec_itl_pacer_paces_64k_context_down_while_keeping_short_context_wide_and_updates_prefill_floor(
    ) {
        use std::sync::{Arc, Mutex};

        let tracker = Arc::new(Mutex::new(
            crate::rank_group::DpEpGraphDurationTracker::default(),
        ));
        {
            let mut g = tracker.lock().unwrap();
            // Sibling b6 decode runs ~22 ms -> ITL ceiling = max(27.5, 37, 30) = 37 ms.
            g.record("packed-verify6x16-drafts5-tokens24", 22_000, true);
            g.record("decode6", 22_000, true);
            // Bucket 0 (<16k): `coexec_prefill2048` takes 24 ms (fits <= 37 ms).
            g.record_coexec_context("coexec_prefill512", 4_096, 512, 16_000, Some(22_000));
            g.record_coexec_context("coexec_prefill1024", 4_096, 1_024, 20_000, Some(22_000));
            g.record_coexec_context("coexec_prefill2048", 4_096, 2_048, 24_000, Some(22_000));
            // Bucket 2 (48k..96k): `coexec_prefill2048` takes 74 ms, `1024` takes 46 ms,
            // `512` takes 29 ms (only `512` fits <= 37 ms!). Notice `hetero_min_us` for
            // `coexec_prefill2048` is STILL 24 ms from Bucket 0.
            g.record_coexec_context("coexec_prefill2048", 72_000, 2_048, 74_000, Some(22_000));
            g.record_coexec_context("coexec_prefill1024", 72_000, 1_024, 46_000, Some(22_000));
            g.record_coexec_context("coexec_prefill512", 72_000, 512, 29_000, Some(22_000));
        }

        let strip = EpStripPolicy {
            ep_max_local_tokens: 1_023,
            ep_tbo_hetero_recv_tokens: 8_192,
            ep_prefill_tbo_min_tokens: 1_024,
            ep_coexec_prefill_max_tokens: 2_048,
            ep_ping_pong: false,
        };
        let enc_live = [4_096usize, 0, 0, 0];

        let mk_reports = |kv_ctx: usize| {
            let mut reports = vec![DpEpRankStepReport::default(); 4];
            for r in &mut reports {
                r.generation = 1;
                r.continuous = true;
                r.ep_hetero_recv_tokens = 8_192;
                r.ep_coexec_prefill_max_tokens = 2_048;
                r.zero_live_full_main_graph = Some(Arc::from("speculative1x1"));
                r.dp_ep_graph_durations = Some(Arc::clone(&tracker));
            }
            for &(g, cap) in &[
                ("coexec_prefill512", 512usize),
                ("coexec_prefill1024", 1_024),
                ("coexec_prefill2048", 2_048),
            ] {
                reports[0]
                    .coexec_prefill_candidates
                    .push(DpEpPrefillCandidate {
                        graph: g.into(),
                        capacity: cap,
                        tokens: cap,
                        complete: true,
                        native: true,
                    });
                reports[0].coexec_prefill_candidate_waits.push(0);
                reports[0]
                    .coexec_prefill_candidate_kv_contexts
                    .push(kv_ctx.saturating_add(cap));
            }
            for r in &mut reports[1..] {
                r.decode_lanes = 6;
                r.decode_tokens = 6;
                r.decode_graph = Some("decode6".into());
            }
            reports
        };

        // Short 4k context: picks full `coexec_prefill2048` (24 ms <= 37 ms).
        let short_reps = mk_reports(4_096);
        let (_, short_dec) = try_decide_coexec_prefill(&short_reps, &enc_live, 1, 10, 8_192, strip)
            .expect("short coexec decision");
        assert_eq!(
            short_dec.expect("short hetero").per_rank_actions[0],
            DpEpRankAction::Prefill("coexec_prefill2048".into())
        );

        // Long 72k context: paces cleanly down to `coexec_prefill512` (29 ms <= 37 ms),
        // NOT fooled by `hetero_min_us = 24 ms` from the 4k bucket!
        let long_reps = mk_reports(72_000);
        let (_, long_dec) = try_decide_coexec_prefill(&long_reps, &enc_live, 1, 11, 8_192, strip)
            .expect("long coexec decision");
        assert_eq!(
            long_dec.expect("long hetero").per_rank_actions[0],
            DpEpRankAction::Prefill("coexec_prefill512".into())
        );

        // Same-bucket affine scaling: if bucket 3 (110k) only measured `2048` at 92 ms
        // (and never ran `512` or `1024` yet), `estimate_us` scales from bucket 3's
        // `(2048, 92 ms)` anchor instead of reusing bucket 0's `512 = 16 ms` or `1024 = 20 ms`.
        {
            let mut g = tracker.lock().unwrap();
            g.record_coexec_context("coexec_prefill2048", 110_000, 2_048, 92_000, Some(22_000));
        }
        let deep_reps = mk_reports(110_000);
        let pacer = CoexecItlPacer::from_reports(&deep_reps, &enc_live, strip);
        let est_1024 = pacer
            .estimate_us("coexec_prefill1024", 1_024, 1_024, 111_024)
            .expect("bucket 3 affine 1024");
        let est_512 = pacer
            .estimate_us("coexec_prefill512", 512, 512, 110_512)
            .expect("bucket 3 affine 512");
        assert_eq!(est_1024, 52_000, "12ms + (92-12)*1024/2048 = 52ms");
        assert_eq!(est_512, 32_000, "12ms + (92-12)*512/2048 = 32ms");

        // `HeteroSplitPhasePlan::prefill_floor_us` must report bucket 2's 29 ms
        // (`coexec_prefill512` at 72k) instead of bucket 0's stale 16 ms `hetero_min_us`.
        let verifier = crate::mtp_serve::NamedSpecGraph {
            name: "packed-verify6x16-drafts5-tokens24".into(),
            graph: ember_core::mtp::SpecGraph {
                batch: 6,
                width: 16,
                drafts: 5,
                packed: 24,
            },
            device_prefix: true,
            draft_bindings: false,
            state_rows_per_request: 8,
            draft_cursor_lag: Some(0),
        };
        let proposal = crate::mtp_serve::NamedSpecGraph {
            name: "packed-proposal6x6-drafts5".into(),
            graph: ember_core::mtp::SpecGraph {
                batch: 6,
                width: 6,
                drafts: 5,
                packed: 36,
            },
            device_prefix: true,
            draft_bindings: false,
            state_rows_per_request: 8,
            draft_cursor_lag: Some(0),
        };
        let verifiers: Arc<[crate::mtp_serve::NamedSpecGraph]> = Arc::from([verifier]);
        let proposals: Arc<[crate::mtp_serve::NamedSpecGraph]> = Arc::from([proposal]);
        let mut split_reps = mk_reports(72_000);
        split_reps[0].prefill_candidates.push(DpEpPrefillCandidate {
            graph: "prefill4096".into(),
            capacity: 4_096,
            tokens: 4_096,
            complete: false,
            native: true,
        });
        split_reps[0].prefill_waited = 2;
        for r in &mut split_reps[1..] {
            r.decode_lanes = 0;
            r.decode_tokens = 0;
            r.decode_graph = None;
            r.spec_lanes = 6;
            r.split_tokens = 24;
            r.hetero_split_verifiers = Some(Arc::clone(&verifiers));
            r.hetero_split_proposals = Some(Arc::clone(&proposals));
        }
        let split_dec = crate::rank_group::decide_dp_ep_step(&split_reps);
        assert_eq!(split_dec.kind, DpEpStepKind::HeteroSplit);
        assert_eq!(
            split_dec.per_rank_actions[0],
            DpEpRankAction::Prefill("coexec_prefill512".into())
        );
        assert_eq!(
            split_dec
                .hetero_split
                .as_ref()
                .and_then(|hs| hs.prefill_floor_us),
            Some(29_000),
            "HeteroSplit prefill_floor_us must reflect bucket 2 EMA (29 ms), not stale 4k hetero_min_us (16 ms)"
        );
    }

    #[test]
    fn hetero_tbo_and_packed_prefill_rescue_zero_live_ranks_via_compatible_upcast_candidates() {
        let policy = EpStripPolicy {
            ep_ping_pong: false,
            ep_max_local_tokens: 1_023,
            ep_tbo_hetero_recv_tokens: 8_192,
            ep_prefill_tbo_min_tokens: 1_024,
            ep_coexec_prefill_max_tokens: 2_048,
        };
        let mk_tbo = || DpEpRankStepReport {
            continuous: true,
            zero_live_full_main_graph: Some("terminal_prefill256".into()),
            zero_live_encoder_graph: Some("prefill256".into()),
            zero_live_full_main_two_strip_graph: Some("terminal_prefill1024".into()),
            zero_live_encoder_two_strip_graph: Some("prefill1024".into()),
            ..Default::default()
        };

        // 1. Two-strip TBO `terminal_prefill2048` on Rank 0; Rank 1 holds a ready
        //    320-token tool output whose native graph is 1-strip `terminal_prefill512`
        //    plus `!native` TBO upcast targets `terminal_prefill1024` and
        //    `terminal_prefill2048`. Rank 1 must rescue onto smallest fitting
        //    `terminal_prefill1024` instead of running `ZeroLive("terminal_prefill1024")`.
        //    Rank 2 holds only an incompatible `EncoderOnly` (`complete = false`)
        //    upcast and stays `ZeroLive`. Rank 3 has no candidates and stays `ZeroLive`.
        let mut r0 = mk_tbo();
        r0.prefill_candidates.push(DpEpPrefillCandidate {
            graph: "terminal_prefill2048".into(),
            capacity: 2_048,
            tokens: 1_800,
            complete: true,
            native: true,
        });
        let mut r1 = mk_tbo();
        r1.prefill_candidates.push(DpEpPrefillCandidate {
            graph: "terminal_prefill512".into(),
            capacity: 512,
            tokens: 320,
            complete: true,
            native: true,
        });
        r1.prefill_candidates.push(DpEpPrefillCandidate {
            graph: "terminal_prefill2048".into(),
            capacity: 2_048,
            tokens: 320,
            complete: true,
            native: false,
        });
        r1.prefill_candidates.push(DpEpPrefillCandidate {
            graph: "terminal_prefill1024".into(),
            capacity: 1_024,
            tokens: 320,
            complete: true,
            native: false,
        });
        let mut r2 = mk_tbo();
        r2.prefill_candidates.push(DpEpPrefillCandidate {
            graph: "prefill1024".into(),
            capacity: 1_024,
            tokens: 400,
            complete: false,
            native: false,
        });
        let r3 = mk_tbo();
        let dec = try_decide_hetero_prefill(
            &[r0, r1.clone(), r2, r3],
            1,
            4001,
            "terminal_prefill2048",
            2_048,
            true,
            16_384,
            policy,
        )
        .expect("two-strip TBO hetero decision");
        assert_eq!(
            dec.per_rank_actions,
            vec![
                DpEpRankAction::Prefill("terminal_prefill2048".into()),
                DpEpRankAction::Prefill("terminal_prefill1024".into()),
                DpEpRankAction::ZeroLive("terminal_prefill1024".into()),
                DpEpRankAction::ZeroLive("terminal_prefill1024".into()),
            ],
            "sibling holding <1024-tok TBO upcast must rescue onto smallest fitting terminal_prefill1024"
        );
        assert_eq!(dec.local_live_tokens, vec![1_800, 320, 0, 0]);

        // 2. Two-strip TBO packed terminal anchor (`(2, 1)` `packed-terminal-prefill-b4-w512-p2048`)
        //    also rescues Rank 1's `!native` `terminal_prefill1024` instead of running ZeroLive.
        let mut p0 = mk_tbo();
        p0.packed_prefill = Some(DpEpPackedPrefill {
            graph: "packed-terminal-prefill-b4-w512-p2048".into(),
            batch: 4,
            capacity: 2_048,
            tokens: 1_600,
        });
        let dec_packed = try_decide_hetero_packed_prefill(
            &[p0, r1.clone(), mk_tbo(), mk_tbo()],
            1,
            4002,
            "packed-terminal-prefill-b4-w512-p2048",
            &[1_600, 0, 0, 0],
            16_384,
            policy,
        )
        .expect("packed TBO hetero decision");
        assert_eq!(
            dec_packed.per_rank_actions,
            vec![
                DpEpRankAction::PackedPrefill("packed-terminal-prefill-b4-w512-p2048".into()),
                DpEpRankAction::Prefill("terminal_prefill1024".into()),
                DpEpRankAction::ZeroLive("terminal_prefill1024".into()),
                DpEpRankAction::ZeroLive("terminal_prefill1024".into()),
            ],
            "packed TBO hetero wave must rescue unassigned sibling via compatible !native upcast"
        );
        assert_eq!(dec_packed.local_live_tokens, vec![1_600, 320, 0, 0]);

        // 3. Single-strip `FullMainOnly` wave preserves `SplitVerify` ranks:
        //    Rank 1 (`spec_lanes > 0`, no width-1 graph) stays `ZeroLive` so
        //    `try_upgrade_hetero_to_split` can upgrade it to `SplitVerify`,
        //    while Rank 2 (`spec_lanes == 0`) rescues its `!native` single-strip upcast.
        let mut s0 = mk_tbo();
        s0.prefill_candidates.push(DpEpPrefillCandidate {
            graph: "terminal_prefill512".into(),
            capacity: 512,
            tokens: 420,
            complete: true,
            native: true,
        });
        let mut s1 = mk_tbo();
        s1.spec_lanes = 4;
        s1.prefill_candidates.push(DpEpPrefillCandidate {
            graph: "terminal_prefill256".into(),
            capacity: 256,
            tokens: 100,
            complete: true,
            native: false,
        });
        let mut s2 = mk_tbo();
        s2.prefill_candidates.push(DpEpPrefillCandidate {
            graph: "terminal_prefill256".into(),
            capacity: 256,
            tokens: 100,
            complete: true,
            native: false,
        });
        let dec_single = try_decide_hetero_prefill(
            &[s0, s1, s2, mk_tbo()],
            1,
            4003,
            "terminal_prefill512",
            512,
            true,
            16_384,
            policy,
        )
        .expect("single-strip hetero decision");
        assert_eq!(
            dec_single.per_rank_actions,
            vec![
                DpEpRankAction::Prefill("terminal_prefill512".into()),
                DpEpRankAction::ZeroLive("terminal_prefill256".into()),
                DpEpRankAction::Prefill("terminal_prefill256".into()),
                DpEpRankAction::ZeroLive("terminal_prefill256".into()),
            ],
            "single-strip wave must leave spec_lanes>0 rank for SplitVerify while rescuing idle prefill-only rank"
        );
        assert_eq!(dec_single.local_live_tokens, vec![420, 0, 100, 0]);
    }

    #[test]
    fn coexec_packed_terminal_prefill_overlaps_decode_and_preserves_homogeneous_tbo() {
        let coexec_graph = "coexec_packed_terminal_prefill-b2-w2048-p4096";
        let native_graph = "packed-terminal-prefill-b2-w2048-p4096";
        let policy = EpStripPolicy {
            ep_ping_pong: false,
            ep_max_local_tokens: 1_023,
            ep_tbo_hetero_recv_tokens: 4_096,
            ep_prefill_tbo_min_tokens: 1_024,
            ep_coexec_prefill_max_tokens: 4_096,
        };
        assert_eq!(
            policy.prefill_strips_for_graph(coexec_graph, 4_096),
            Some(1)
        );
        assert_eq!(
            policy.prefill_strip_sig(coexec_graph, 4_096, true),
            Some(PrefillStripSig {
                encoder: 1,
                suffix: 1,
            })
        );
        let tight_policy = EpStripPolicy {
            ep_coexec_prefill_max_tokens: 2_048,
            ..policy
        };
        assert_eq!(
            tight_policy.prefill_strips_for_graph(coexec_graph, 4_096),
            None,
            "coexec_packed_terminal_prefill must fail closed above ep_coexec_prefill_max_tokens"
        );

        let mk_rank = |coexec_max: usize| DpEpRankStepReport {
            continuous: true,
            ep_hetero_recv_tokens: 4_096,
            ep_max_local_tokens: 1_023,
            ep_prefill_tbo_min_tokens: 1_024,
            ep_tbo_hetero_recv_tokens: 4_096,
            ep_coexec_prefill_max_tokens: coexec_max,
            zero_live_full_main_graph: Some("terminal_prefill256".into()),
            zero_live_full_main_two_strip_graph: Some("terminal_prefill1024".into()),
            ..Default::default()
        };

        // 1. With active sibling decode and signed `coexec_packed_terminal_prefill-*`,
        //    downgrade 2-strip TBO packed terminal onto 1-strip coexec packed so
        //    siblings run Decode concurrently.
        let mut r0 = mk_rank(4_096);
        r0.packed_prefill = Some(DpEpPackedPrefill {
            graph: native_graph.into(),
            batch: 2,
            capacity: 4_096,
            tokens: 3_600,
        });
        r0.packed_prefill_candidates.push(DpEpPrefillCandidate {
            graph: coexec_graph.into(),
            capacity: 4_096,
            tokens: 3_600,
            complete: true,
            native: true,
        });
        let mut r1 = mk_rank(4_096);
        r1.decode_lanes = 16;
        r1.decode_tokens = 16;
        r1.decode_graph = Some("decode16".into());
        let dec = crate::rank_group::decide_dp_ep_prefill_step(
            &[r0.clone(), r1.clone(), mk_rank(4_096), mk_rank(4_096)],
            1,
            5001,
            None,
        )
        .expect("coexec packed hetero decision");
        assert_eq!(dec.kind, DpEpStepKind::HeteroMain);
        assert_eq!(
            dec.per_rank_actions,
            vec![
                DpEpRankAction::PackedPrefill(coexec_graph.into()),
                DpEpRankAction::Decode("decode16".into()),
                DpEpRankAction::ZeroLive("terminal_prefill256".into()),
                DpEpRankAction::ZeroLive("terminal_prefill256".into()),
            ]
        );
        assert_eq!(dec.local_live_tokens, vec![3_600, 16, 0, 0]);

        // 2. Without decode partners, keep native 2-strip TBO packed terminal.
        let dec_no_decode = crate::rank_group::decide_dp_ep_prefill_step(
            &[r0.clone(), mk_rank(4_096), mk_rank(4_096), mk_rank(4_096)],
            1,
            5002,
            None,
        )
        .expect("homogeneous/TBO decision without decode");
        assert_eq!(
            dec_no_decode.per_rank_actions[0],
            DpEpRankAction::PackedPrefill(native_graph.into())
        );

        // 3. When `ep_coexec_prefill_max_tokens < P`, fail closed: never elect
        //    `coexec_packed_terminal_prefill-*`; continuous mode defers the
        //    non-overlapping 2-strip wave to Decode, and a closed wave falls
        //    back to native 2-strip TBO `packed-terminal-prefill-*`.
        let mut r0_tight = r0;
        r0_tight.ep_coexec_prefill_max_tokens = 2_048;
        let mut r1_tight = r1;
        r1_tight.ep_coexec_prefill_max_tokens = 2_048;
        let dec_tight = crate::rank_group::decide_dp_ep_prefill_step(
            &[
                r0_tight.clone(),
                r1_tight.clone(),
                mk_rank(2_048),
                mk_rank(2_048),
            ],
            1,
            5003,
            None,
        )
        .expect("fail-closed continuous decision");
        assert!(
            dec_tight
                .per_rank_actions
                .iter()
                .all(|a| a.graph() != coexec_graph),
            "coexec_packed_terminal_prefill must never fire above ep_coexec_prefill_max_tokens"
        );
        assert_eq!(dec_tight.kind, DpEpStepKind::HeteroMain);
        assert_eq!(
            dec_tight.per_rank_actions[1],
            DpEpRankAction::Decode("decode16".into())
        );

        let mut closed = [r0_tight, r1_tight, mk_rank(2_048), mk_rank(2_048)];
        for r in &mut closed {
            r.continuous = false;
        }
        let dec_tight_closed = crate::rank_group::decide_dp_ep_prefill_step(&closed, 1, 5004, None)
            .expect("fail-closed TBO decision");
        assert_eq!(
            dec_tight_closed.per_rank_actions[0],
            DpEpRankAction::PackedPrefill(native_graph.into())
        );
    }
}
