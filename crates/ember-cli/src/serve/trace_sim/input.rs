//! Workload schema and deterministic token-sequence synthesis for `ember trace-sim`.
//!
//! `tools/agent-replay/predict_rung.py` loads `tools/agent-replay/traces/real-*.json.gz`,
//! applies `ladder.py`'s exact `replicate_traces` + `seeded_order` + `salt_messages`
//! ordering, and emits a compact `SimWorkload` JSON consumed here.
//!
//! Because every recorded agent trace is a strict prefix chain, each replicated
//! trace needs only ONE `Vec<u32>` of length `max(turn.prompt_tokens)` (~140 KB;
//! ~90 MB for all 656 C512 traces). Every turn `t` borrows `&tokens[..prompt_tokens]`
//! so Ember's real `CachedRing`, `ResidentChainIndex`, `BlockChain`, and
//! `cold_shared_head_key` operate on exact token-level prefix chains.

use std::collections::HashMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

/// Input workload prepared by `tools/agent-replay/predict_rung.py`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub(crate) struct SimWorkload {
    #[serde(default = "default_page_tokens")]
    pub(crate) page_tokens: usize,
    /// Aligned shared system+tools preamble length in tokens (17,792 on DSV41).
    #[serde(default = "default_shared_head_tokens")]
    pub(crate) shared_head_tokens: usize,
    /// Traces in exact `ladder.py::seeded_order`.
    pub(crate) traces: Vec<SimTrace>,
}

fn default_page_tokens() -> usize {
    128
}

fn default_shared_head_tokens() -> usize {
    17_792
}

/// One trace (base or salted replica) in the replicated pool.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub(crate) struct SimTrace {
    /// Exact trace ID (e.g. `"real-44~r7"`).
    pub(crate) id: String,
    /// `ladder.py::source_session(trace.id)` (e.g. `"real-44~r7"` or `"real-06~r2"`).
    pub(crate) source_session: String,
    /// Replica copy index (`0` for base, `1..copies` for salted replicas).
    #[serde(default)]
    pub(crate) replica_index: usize,
    /// True when the trace carries the standard shared system+tools head (79/82 traces).
    #[serde(default = "default_true")]
    pub(crate) shared_head: bool,
    /// Shared preamble boundary in tokens (`17_792` for Head #0, `0` for Head #1).
    #[serde(default)]
    pub(crate) session_boundary: usize,
    /// Whether the trace declares native tools (`true` for Head #0, `false` for `real-06-{f,g,l}`).
    #[serde(default = "default_true")]
    pub(crate) has_tools: bool,
    /// Optional intra-session prefix sharing key (e.g. `real-56-b` / `real-56-c`).
    #[serde(default)]
    pub(crate) shared_prefix_key: Option<String>,
    /// Tokens shared with other sibling traces sharing `shared_prefix_key` on the same replica.
    #[serde(default)]
    pub(crate) shared_prefix_tokens: usize,
    /// Ordered turns of this trace.
    pub(crate) turns: Vec<SimTurn>,
}

fn default_true() -> bool {
    true
}

/// One turn of a trace.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub(crate) struct SimTurn {
    pub(crate) turn_index: usize,
    /// Calibrated prompt length in tokens.
    pub(crate) prompt_tokens: usize,
    /// Recorded completion length in tokens (scaled by `--output-scale` at runtime,
    /// capped at `max_tokens`).
    pub(crate) output_tokens: usize,
    /// Agent request `max_tokens` cap (attached from `traces/index.json`
    /// `request_max_tokens`, typically 8,192 on DSV41 real traces).
    #[serde(default = "default_max_tokens")]
    pub(crate) max_tokens: usize,
    /// Recorded client think time before this turn (0 on turn 0 or absent).
    #[serde(default)]
    pub(crate) think_ms: f64,
    /// Whether this turn's prompt continues the previous turn's own generated reply
    /// (`false` under recorded-reply replay, `true` under `--own-replies`).
    #[serde(default)]
    pub(crate) own_reply_match: bool,
}

fn default_max_tokens() -> usize {
    8_192
}

/// Materialized trace ready for zero-allocation turn execution.
#[derive(Debug, Clone)]
pub(crate) struct PreparedTrace {
    #[allow(dead_code)]
    pub(crate) trace_idx: usize,
    pub(crate) id: String,
    pub(crate) source_session: String,
    pub(crate) affinity_hash: u64,
    pub(crate) shared_head: bool,
    pub(crate) session_boundary: usize,
    pub(crate) has_tools: bool,
    pub(crate) turns: Vec<PreparedTurn>,
    /// Full max-length token sequence; every turn `t` is an exact prefix
    /// `&full_tokens[..turns[t].prompt_tokens]`.
    pub(crate) full_tokens: Arc<Vec<u32>>,
}

/// One prepared turn with pre-sliced prompt length and scaled output budget.
#[derive(Debug, Clone)]
pub(crate) struct PreparedTurn {
    #[allow(dead_code)]
    pub(crate) turn_index: usize,
    pub(crate) prompt_tokens: usize,
    pub(crate) output_tokens: usize,
    pub(crate) max_tokens: usize,
    pub(crate) think_us: u64,
    pub(crate) own_reply_match: bool,
    /// Exact `shared_head` flag resolved via `serve::chat::shared_head_choice`.
    pub(crate) effective_shared_head: bool,
    /// Exact `session_boundary` resolved via `serve::chat::shared_head_choice`.
    pub(crate) effective_session_boundary: usize,
    /// Whether exact-end checkpointing is allowed (`has_tools` -> true for DSV41 traces).
    pub(crate) exact_end_ok: bool,
}

/// Deterministic FNV-1a 64-bit hash matching `world_proxy::dp_ep::request_affinity_hash`
/// when `X-Agent-Replay-Session` is supplied (`"hdr:" + trace_id`).
pub(crate) fn session_affinity_hash(trace_id: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in b"hdr:" {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    for &b in trace_id.trim().as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

pub(crate) fn tag_seed(tag: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in tag.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Fill `out[start..end]` with deterministic token IDs in `[1000, 120_000)`
/// derived from `(seed, position)`.
pub(crate) fn fill_tokens(out: &mut [u32], start: usize, end: usize, seed: u64) {
    let end = end.min(out.len());
    for (pos, slot) in out.iter_mut().enumerate().take(end).skip(start) {
        let v = mix64(seed ^ (pos as u64).wrapping_mul(0x517c_c1b7_2722_0a95));
        *slot = 1_000 + (v % 119_000) as u32;
    }
}

/// Synthesize deterministic reply token IDs for `keep_lane_reply` / `store_reply_row`.
///
/// Under recorded-reply replay (`own_reply_match == false`), reply tokens diverge
/// from the next turn's prompt tokens (matching the real card where recorded
/// assistant replies differ from newly sampled replies, exercising `#2138`'s
/// `ReplyContinueGate` backoff). Under `--own-replies`, reply tokens match the
/// next turn's prompt prefix so `note_hit()` triggers naturally.
pub(crate) fn synthesize_reply_tokens(
    trace: &PreparedTrace,
    turn_index: usize,
    fed_reply_len: usize,
) -> Vec<u32> {
    if fed_reply_len == 0 {
        return Vec::new();
    }
    let prompt_len = trace.turns[turn_index].prompt_tokens;
    if let Some(next_turn) = trace.turns.get(turn_index + 1) {
        if next_turn.own_reply_match && prompt_len + fed_reply_len <= next_turn.prompt_tokens {
            return trace.full_tokens[prompt_len..prompt_len + fed_reply_len].to_vec();
        }
    }
    let seed = tag_seed(&format!("reply:{}:{}", trace.id, turn_index));
    let mut out = vec![0u32; fed_reply_len];
    fill_tokens(&mut out, 0, fed_reply_len, seed);
    out
}

/// Convert a deserialized `SimWorkload` into `PreparedTrace`s with synthesized
/// token chains and `serve::chat::shared_head_choice` boundaries.
pub(crate) fn prepare_workload(
    workload: &SimWorkload,
    output_scale: f64,
    own_replies_override: bool,
) -> Vec<PreparedTrace> {
    let page = workload.page_tokens.max(1);
    let shared_head_len = (workload.shared_head_tokens / page) * page;
    let shared_head_seed = tag_seed("ember-trace-sim:shared-head-v1");
    let mut head_tokens = vec![0u32; shared_head_len];
    fill_tokens(&mut head_tokens, 0, shared_head_len, shared_head_seed);

    let mut sibling_cache: HashMap<(usize, String), u64> = HashMap::new();
    let mut out = Vec::with_capacity(workload.traces.len());

    for (trace_idx, tr) in workload.traces.iter().enumerate() {
        let max_prompt = tr.turns.iter().map(|t| t.prompt_tokens).max().unwrap_or(0);
        let mut tokens = vec![0u32; max_prompt];
        let mut cursor = 0usize;

        if tr.shared_head && shared_head_len > 0 {
            let copy_len = shared_head_len.min(max_prompt);
            tokens[..copy_len].copy_from_slice(&head_tokens[..copy_len]);
            cursor = copy_len;
        }

        if let Some(ref sp_key) = tr.shared_prefix_key {
            let sp_end = tr.shared_prefix_tokens.min(max_prompt);
            if sp_end > cursor {
                let seed = *sibling_cache
                    .entry((tr.replica_index, sp_key.clone()))
                    .or_insert_with(|| {
                        tag_seed(&format!("sibling:{}:{}", tr.replica_index, sp_key))
                    });
                fill_tokens(&mut tokens, cursor, sp_end, seed);
                cursor = sp_end;
            }
        }

        if cursor < max_prompt {
            let trace_seed = tag_seed(&format!("trace:{}", tr.id));
            fill_tokens(&mut tokens, cursor, max_prompt, trace_seed);
        }

        let base_boundary = if tr.shared_head {
            (tr.session_boundary.max(shared_head_len) / page) * page
        } else {
            0
        };

        let mut turns = Vec::with_capacity(tr.turns.len());
        for t in &tr.turns {
            let own_aligned = (t.prompt_tokens / page) * page;
            let first_turn = t.turn_index == 0;
            let shared_choice = if tr.shared_head && base_boundary > 0 {
                crate::serve::chat::shared_head_choice(Some(base_boundary), own_aligned, first_turn)
            } else {
                None
            };
            let (effective_shared_head, effective_session_boundary) = match shared_choice {
                Some(b) => (true, b),
                None => (false, own_aligned),
            };
            let scaled_out = ((t.output_tokens as f64) * output_scale).round().max(1.0) as usize;
            let output_tokens = scaled_out.min(t.max_tokens.max(1));
            turns.push(PreparedTurn {
                turn_index: t.turn_index,
                prompt_tokens: t.prompt_tokens,
                output_tokens,
                max_tokens: t.max_tokens.max(1),
                think_us: (t.think_ms.max(0.0) * 1_000.0).round() as u64,
                own_reply_match: own_replies_override || t.own_reply_match,
                effective_shared_head,
                effective_session_boundary,
                // Traces with native tools have DSV41 template render evidence;
                // bare single-turn compacted traces (`real-06-{f,g,l}`, tools=0)
                // match the 24 `no_render_evidence` reply skips observed on cards.
                exact_end_ok: tr.has_tools,
            });
        }

        out.push(PreparedTrace {
            trace_idx,
            id: tr.id.clone(),
            source_session: tr.source_session.clone(),
            affinity_hash: session_affinity_hash(&tr.id),
            shared_head: tr.shared_head,
            session_boundary: base_boundary,
            has_tools: tr.has_tools,
            turns,
            full_tokens: Arc::new(tokens),
        });
    }

    out
}

/// Expand or trim `traces` to hold `target_sessions` distinct returning-user
/// `source_session`s (matching `ladder.py --working-set-sessions N` and
/// `ladder_usability.py::trim_traces_to_session_count` for `c118601`
/// returning-user working-set overflow studies).
///
/// Every segment belonging to each admitted `source_session` is preserved whole
/// (never stopping mid-session when a pool holds multiple `PreparedTrace`
/// segments per session). Extra sessions preserve the shared system+tools
/// preamble up to `session_boundary` (when `shared_head == true`) and
/// deterministically salt every token beyond `session_boundary` so each
/// returning user owns a unique multi-turn KV tail while still sharing the
/// system preamble.
pub(crate) fn expand_working_set_traces(
    traces: &[PreparedTrace],
    target_sessions: usize,
) -> Vec<PreparedTrace> {
    if traces.is_empty() || target_sessions == 0 {
        return traces.to_vec();
    }
    let mut kept_sessions = std::collections::HashSet::new();
    let mut out = Vec::with_capacity(traces.len().max(target_sessions));
    for tr in traces {
        if !kept_sessions.contains(&tr.source_session) {
            if kept_sessions.len() >= target_sessions {
                continue;
            }
            kept_sessions.insert(tr.source_session.clone());
        }
        let mut copy = tr.clone();
        copy.trace_idx = out.len();
        out.push(copy);
    }
    if kept_sessions.len() >= target_sessions {
        return out;
    }

    let mut ws_copy: usize = 1;
    while kept_sessions.len() < target_sessions {
        let mut admitted_in_round = std::collections::HashSet::new();
        for base in traces {
            let new_source = format!("{}~ws{ws_copy}", base.source_session);
            if !admitted_in_round.contains(&new_source) {
                if kept_sessions.len() >= target_sessions {
                    continue;
                }
                if !kept_sessions.insert(new_source.clone()) {
                    continue;
                }
                admitted_in_round.insert(new_source.clone());
            }
            let new_id = format!("{}~ws{ws_copy}", base.id);
            let max_prompt = base.full_tokens.len();
            let mut tokens = vec![0u32; max_prompt];
            let keep_len = if base.shared_head {
                base.session_boundary.min(max_prompt)
            } else {
                0
            };
            if keep_len > 0 {
                tokens[..keep_len].copy_from_slice(&base.full_tokens[..keep_len]);
            }
            if keep_len < max_prompt {
                let seed = tag_seed(&format!("ws:{new_id}"));
                fill_tokens(&mut tokens, keep_len, max_prompt, seed);
            }
            out.push(PreparedTrace {
                trace_idx: out.len(),
                id: new_id.clone(),
                source_session: new_source,
                affinity_hash: session_affinity_hash(&new_id),
                shared_head: base.shared_head,
                session_boundary: base.session_boundary,
                has_tools: base.has_tools,
                turns: base.turns.clone(),
                full_tokens: Arc::new(tokens),
            });
        }
        ws_copy += 1;
    }
    out
}
