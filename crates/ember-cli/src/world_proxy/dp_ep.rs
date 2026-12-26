//! DP-Attention + EP-MoE world proxy: prefix-affinity single-rank request
//! routing over `W` independent rank servers.
//!
//! Under TP4, [`super::admission::run_continuous`] and
//! [`super::admission::run_wave`] broadcast every incoming request to all `W`
//! ranks and require byte-identical bodies across ranks. Under DP4-EP4
//! (`world.parallelism().is_dp_ep()`), each rank owns an independent KV pool
//! and serves disjoint conversations while all `W` ranks synchronize at every
//! MoE layer through `PCIeEpAllToAll`.
//!
//! This front therefore:
//! 1. Reuses [`super::admission::accept_loop`] for HTTP parsing, header
//!    sanitization, drain/self-test gates, shutdown handling, and `/health` +
//!    `/metrics` forwarding.
//! 2. Computes a deterministic prefix-affinity hash over the incoming prompt's
//!    leading system/user turns so multi-turn coding agents return to the DP
//!    rank whose local KV prefix cache already holds their prior context.
//! 3. Routes each generation request to **one** owner rank selected by
//!    [`crate::dp_ep_router::DpRankAssigner`], streaming both SSE and buffered
//!    HTTP responses directly from that rank without 4× broadcast duplication.
//! 4. Releases the rank's active lane slot via RAII [`crate::rank_group::DpLaneLease`]
//!    on every exit path (normal completion, error, or client disconnect).

#[cfg(not(target_os = "linux"))]
use std::io::Read;
use std::io::Write;
use std::net::TcpListener;
use std::sync::Arc;

use crate::dp_ep_router::DpLaneBid;

use super::dp_ep_queue::{DpEpAdmissionQueue, WarmSessionMark, WarmSessionTracker};
use super::json_scan::Fnv1a64;
#[cfg(test)]
use super::json_scan::{AFFINITY_SYSTEM_BYTES, AFFINITY_USER_BYTES};
use super::relay_mux::{
    ArcInflightGuard, BarrierJob, DpEpJoinGuard, DpEpRelayMux, LaneJob, WaveCompletion,
};
use super::*;

/// Streaming relay chunk size between owner rank and client socket.
pub(super) const RELAY_BUF_BYTES: usize = 16 * 1024;
/// Fallback per-rank KV page budget seeded into the rank router when the proxy
/// starts before per-rank capacity telemetry arrives.
const DEFAULT_ROUTER_PAGES_PER_RANK: usize = 16_384;
/// Bounded read poll slice for idle DP-EP barrier sockets so shutdown or world
/// abort wakes a parked barrier quickly while a healthy long-running continuous
/// epoch (> 1 hour) never false-aborts on `REQUEST_TIMEOUT`.
pub(super) const BARRIER_POLL_SLICE: Duration = Duration::from_millis(200);

/// Optional transport/tenant cache salt from `X-Ember-Cache-Salt` header.
pub(super) fn request_header_cache_salt(
    request: &Request,
) -> Option<crate::prefix_cache::CacheSalt> {
    for (name, value) in &request.headers {
        if name.eq_ignore_ascii_case(crate::serve::CACHE_SALT_HEADER) {
            return crate::prefix_cache::CacheSalt::from_raw(value.trim());
        }
    }
    None
}

fn hash_session_header_value(request: &Request, session_value: &str) -> u64 {
    let header_salt = request_header_cache_salt(request);
    let effective_salt = if let Some(cached) = &request.body_content_prefixes {
        crate::prefix_cache::CacheSalt::combine(header_salt, cached.body_cache_salt)
    } else {
        super::json_scan::scan_request_json_with_header_salt(&request.body, header_salt).cache_salt
    };
    let mut hasher = Fnv1a64::new();
    if let Some(salt) = effective_salt {
        hasher.update(b"salt:");
        hasher.update(salt.as_bytes());
    }
    hasher.update(b"hdr:");
    hasher.update(session_value.as_bytes());
    hasher.finish()
}

/// Replay-harness session override (`X-Agent-Replay-Session`), which takes
/// highest DP-EP routing precedence above JSON `prompt_cache_key` and
/// `X-Session-Id` so deterministic replay harnesses control placement cleanly.
fn replay_session_header_hash(request: &Request) -> Option<u64> {
    let session_value = request.headers.iter().find_map(|(name, value)| {
        let trimmed = value.trim();
        (!trimmed.is_empty() && name.eq_ignore_ascii_case("x-agent-replay-session"))
            .then_some(trimmed)
    })?;
    Some(hash_session_header_value(request, session_value))
}

/// Explicit session header (`X-Agent-Replay-Session`, `X-Session-Id`, or
/// fallback `X-DeepSeek-Harness-Session-Id`) hash, if supplied by the caller.
/// Scoped by the effective combined `X-Ember-Cache-Salt` header and JSON
/// `"cache_salt"` when present so identical session ids across distinct salt
/// namespaces never collide on rank affinity, while remaining bit-identical
/// when unsalted.
///
/// Precedence among headers is `X-Agent-Replay-Session` > `X-Session-Id` >
/// `X-DeepSeek-Harness-Session-Id`. Reuses the body-level `"cache_salt"`
/// cached during the single-pass accept JSON scan (`Request::body_content_prefixes`)
/// so explicit-session requests never re-scan large JSON bodies on the DP-EP
/// admission queue or router path.
fn explicit_session_header_hash(request: &Request) -> Option<u64> {
    let mut replay = None;
    let mut session = None;
    let mut dsh_fallback = None;
    for (name, value) in &request.headers {
        let trimmed = value.trim();
        if trimmed.is_empty() {
            continue;
        }
        if name.eq_ignore_ascii_case("x-agent-replay-session") {
            replay = Some(trimmed);
            break;
        }
        if session.is_none() && name.eq_ignore_ascii_case("x-session-id") {
            session = Some(trimmed);
        } else if dsh_fallback.is_none()
            && name.eq_ignore_ascii_case("x-deepseek-harness-session-id")
        {
            dsh_fallback = Some(trimmed);
        }
    }
    let session_value = replay.or(session).or(dsh_fallback)?;
    Some(hash_session_header_value(request, session_value))
}

/// Read progressive `ContentPrefixes`, legacy `affinity_hash`, whether
/// `affinity_hash` came from a cache key (`prompt_cache_key` or unenriched
/// `continuation_id`), and whether an explicit JSON `"prompt_cache_key"` was
/// supplied, with at most one JSON scan (zero scans on accepted requests whose
/// fields were populated by the parallel accept scanner).
#[inline]
fn request_prefixes_and_affinity(
    request: &Request,
) -> (
    crate::dp_ep_router::ContentPrefixes,
    Option<u64>,
    bool,
    bool,
) {
    match (&request.body_content_prefixes, request.body_affinity_hash) {
        (Some(cached), Some(aff)) => (
            cached.content_prefixes,
            aff,
            cached.has_prompt_cache_key,
            cached.has_explicit_prompt_cache_key,
        ),
        (None, Some(aff)) if request.body.is_empty() => (
            crate::dp_ep_router::ContentPrefixes::EMPTY,
            aff,
            false,
            false,
        ),
        _ => {
            let summary = super::json_scan::scan_request_json_with_header_salt(
                &request.body,
                request_header_cache_salt(request),
            );
            let (cp, has_pck, has_explicit_pck) = request.body_content_prefixes.as_ref().map_or(
                (
                    summary.content_prefixes,
                    summary.has_prompt_cache_key,
                    summary.has_explicit_prompt_cache_key,
                ),
                |c| {
                    (
                        c.content_prefixes,
                        c.has_prompt_cache_key,
                        c.has_explicit_prompt_cache_key,
                    )
                },
            );
            let aff = request.body_affinity_hash.unwrap_or(summary.affinity_hash);
            (cp, aff, has_pck, has_explicit_pck)
        }
    }
}

/// Canonical `(primary, optional_secondary)` keys to record in
/// [`WarmSessionTracker`] when a DP-EP request completes cleanly.
///
/// Precedence mirrors [`dp_lane_bid`]:
/// 1. `X-Agent-Replay-Session` header (replay override).
/// 2. Explicit JSON `"prompt_cache_key"` (stable conversation affinity across
///    shared process `X-Session-Id` headers and relaunch tag rotations).
/// 3. `X-Session-Id` / `X-DeepSeek-Harness-Session-Id` header.
/// 4. Progressive `content_prefixes` / legacy `affinity_hash`.
pub(super) fn request_warm_mark_keys(request: &Request) -> Option<(u64, Option<u64>)> {
    if let Some(hash) = replay_session_header_hash(request) {
        return Some((hash, None));
    }
    let (content_prefixes, affinity_hash, has_prompt_cache_key, has_explicit_prompt_cache_key) =
        request_prefixes_and_affinity(request);
    if has_explicit_prompt_cache_key {
        return affinity_hash.map(|h| (h, None));
    }
    if let Some(hash) = explicit_session_header_hash(request) {
        return Some((hash, None));
    }
    if has_prompt_cache_key {
        return affinity_hash.map(|h| (h, None));
    }
    if content_prefixes.len() > 1 {
        content_prefixes
            .as_slice()
            .last()
            .map(|&(deepest, _)| (deepest, None))
    } else if let Some(&(only_prefix, _)) = content_prefixes.as_slice().first() {
        let secondary = affinity_hash.filter(|&h| h != only_prefix);
        Some((only_prefix, secondary))
    } else {
        affinity_hash.map(|h| (h, None))
    }
}

/// Check whether `request` matches any warm key recorded in `contains` without
/// re-scanning an accepted JSON body.
///
/// Precedence mirrors [`dp_lane_bid`] and [`request_warm_mark_keys`].
#[inline]
pub(super) fn request_matches_warm_set(
    request: &Request,
    mut contains: impl FnMut(u64) -> bool,
) -> bool {
    if let Some(hash) = replay_session_header_hash(request) {
        return contains(hash);
    }
    let (content_prefixes, affinity_hash, has_prompt_cache_key, has_explicit_prompt_cache_key) =
        request_prefixes_and_affinity(request);
    if has_explicit_prompt_cache_key {
        return affinity_hash.is_some_and(contains);
    }
    if let Some(hash) = explicit_session_header_hash(request) {
        return contains(hash);
    }
    if has_prompt_cache_key {
        return affinity_hash.is_some_and(contains);
    }
    for &(prefix_hash, _) in content_prefixes.as_slice().iter().rev() {
        if contains(prefix_hash) {
            return true;
        }
    }
    affinity_hash.is_some_and(contains)
}

/// Deterministic 64-bit FNV-1a affinity key for an incoming HTTP request.
///
/// Follows [`dp_lane_bid`] precedence: `X-Agent-Replay-Session` > explicit JSON
/// `"prompt_cache_key"` > `X-Session-Id` / `X-DeepSeek-Harness-Session-Id` >
/// cached body affinity hash.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn request_affinity_hash(request: &Request) -> Option<u64> {
    if let Some(hash) = replay_session_header_hash(request) {
        return Some(hash);
    }
    let (_, affinity_hash, _, has_explicit_prompt_cache_key) =
        request_prefixes_and_affinity(request);
    if has_explicit_prompt_cache_key {
        return affinity_hash;
    }
    if let Some(hash) = explicit_session_header_hash(request) {
        return Some(hash);
    }
    affinity_hash
}

/// Deterministic 64-bit FNV-1a hash of the stable leading conversation prefix
/// in an OpenAI / Anthropic / Responses / Completions JSON body.
///
/// Multi-turn coding-agent requests append new assistant/user/tool turns while
/// keeping `system`/`instructions` and the opening user turn unchanged. Using
/// separate byte budgets for the system prompt and the first non-system turn
/// ensures both:
/// 1. Turns 2..N hash identically to Turn 1 (whether or not a system message
///    is present, because assistant replies are never hashed).
/// 2. Concurrent agents sharing an identical multi-kilobyte system prompt
///    still produce distinct affinity keys from their opening user prompt.
///
/// Delegates to [`super::json_scan::scan_request_json`], which skips long
/// trailing turns and tool definitions in place via an 8-byte SWAR RFC 8259
/// scanner without constructing a JSON DOM.
#[cfg(test)]
pub(super) fn prefix_affinity_hash(body: &[u8]) -> Option<u64> {
    super::json_scan::scan_request_json(body).affinity_hash
}

/// Conservative lower-bound estimate of KV pages needed by an incoming prompt
/// (~4 bytes/token, 128 tokens/page), including any expanded continuation
/// prefix tokens when `continuation_id` was resolved.
pub(super) fn estimate_prompt_pages_with_continuation(
    body: &[u8],
    continuation_prefix_tokens: usize,
) -> usize {
    let est_tokens = (body.len() / 4).saturating_add(continuation_prefix_tokens);
    est_tokens.div_ceil(128).max(1)
}

/// Resolve a request's compact proxy QoS priority tier (`0 = background`,
/// `1 = normal`, `2 = interactive`) with `X-Ember-Priority` header precedence
/// over cached JSON `"priority"` / `"service_tier"` fields (zero extra JSON
/// scan on accepted requests).
#[inline]
pub(super) fn request_priority_tier(request: &Request) -> u8 {
    for (name, value) in request.headers.iter().rev() {
        if name.eq_ignore_ascii_case("x-ember-priority") {
            // Explicit header takes precedence; unrecognized values fail closed
            // to Normal instead of silently falling back to JSON body fields.
            return super::json_scan::parse_proxy_priority_str(value)
                .unwrap_or(super::json_scan::PROXY_PRIORITY_NORMAL);
        }
    }
    if let Some(cached) = request.body_content_prefixes.as_ref() {
        return cached
            .body_priority_tier
            .unwrap_or(super::json_scan::PROXY_PRIORITY_NORMAL);
    }
    if request.body.windows(10).any(|w| w == b"\"priority\"")
        || request.body.windows(14).any(|w| w == b"\"service_tier\"")
    {
        if let Some(tier) =
            super::json_scan::scan_request_json_with_header_salt(&request.body, None).priority_tier
        {
            return tier;
        }
    }
    super::json_scan::PROXY_PRIORITY_NORMAL
}

/// Construct the DP-EP routing bid for one prepared request.
///
/// Precedence:
/// 1. `X-Agent-Replay-Session` header (replay override).
/// 2. Explicit JSON `"prompt_cache_key"` (survives shared process `X-Session-Id`
///    and relaunch tag rotations).
/// 3. `X-Session-Id` / `X-DeepSeek-Harness-Session-Id` header.
/// 4. Progressive `content_prefixes` (or legacy `body_affinity` for 1-message
///    prompts and unenriched `continuation_id` fallbacks).
pub(super) fn dp_lane_bid(request: &Request) -> DpLaneBid {
    let (content_prefixes, body_affinity, has_prompt_cache_key, has_explicit_prompt_cache_key) =
        request_prefixes_and_affinity(request);
    let prefix_hash = replay_session_header_hash(request)
        .or_else(|| {
            has_explicit_prompt_cache_key
                .then_some(body_affinity)
                .flatten()
        })
        .or_else(|| explicit_session_header_hash(request))
        .or_else(|| {
            // Multi-message chats without an explicit session header or
            // `prompt_cache_key` route through progressive `content_prefixes`
            // instead of the legacy 2-message `system + first_user` hash so
            // few-shot coding agents do not collide on a shared example turn.
            if !has_prompt_cache_key && content_prefixes.len() > 1 {
                None
            } else {
                body_affinity
            }
        });
    let continuation_tokens = request
        .body_content_prefixes
        .as_ref()
        .map_or(0, |meta| meta.continuation_prefix_tokens);
    let interactive =
        request_priority_tier(request) == super::json_scan::PROXY_PRIORITY_INTERACTIVE;
    DpLaneBid {
        prefix_hash,
        content_prefixes,
        estimated_pages: estimate_prompt_pages_with_continuation(
            &request.body,
            continuation_tokens,
        ),
        interactive,
        owner: None,
    }
}

/// Enrich a merged `/health` HTTP reply with DP-EP topology and live router
/// utilization when the world is running in DP-EP mode.
pub(super) fn enrich_health_reply(raw: &[u8], world: &RankWorld) -> Option<Vec<u8>> {
    let header_end = find_header_end(raw)?;
    let body = &raw[header_end + 4..];
    let mut doc = serde_json::from_slice::<serde_json::Value>(body).ok()?;
    let obj = doc.as_object_mut()?;
    obj.insert("parallelism".to_string(), world.parallelism().to_json());
    if let Some(snap) = world.dp_ep_router_snapshot() {
        let step_tel = world.dp_ep_step_telemetry();
        obj.insert(
            "dp_ep_router".to_string(),
            serde_json::json!({
                "active_lanes": snap.active_lanes,
                "wide_batch_buckets": snap.wide_batch_buckets,
                "total_assignments": snap.stats.total_assignments,
                "affinity_hits": snap.stats.affinity_hits,
                "secondary_affinity_hits": snap.stats.secondary_affinity_hits,
                "home_rebalances": snap.stats.home_rebalances,
                "skew_overrides": snap.stats.skew_overrides,
                "load_balanced": snap.stats.load_balanced,
                "refusals": snap.stats.refusals,
                "prefill_steps": step_tel.prefill_steps,
                "packed_prefill_steps": step_tel.packed_prefill_steps,
                "cp4_prefill_steps": step_tel.cp4_prefill_steps,
                "cp2_prefill_steps": step_tel.cp2_prefill_steps,
                "cp_prefill_tokens": step_tel.cp_prefill_tokens,
                "coexec_prefill_steps": step_tel.coexec_prefill_steps,
                "coexec_prefill_tokens": step_tel.coexec_prefill_tokens,
                "single_owner_prefill_steps": step_tel.single_owner_prefill_steps,
                "zero_live_prefill_participants": step_tel.zero_live_prefill_participants,
                "upcast_prefill_steps": step_tel.upcast_prefill_steps,
                "upcast_refused_steps": step_tel.upcast_refused_steps,
                "spec_steps": step_tel.spec_steps,
                "decode_steps": step_tel.decode_steps,
                "hetero_steps": step_tel.hetero_steps,
                "hetero_split_steps": step_tel.hetero_split_steps,
                "hetero_prefill_steps": step_tel.hetero_prefill_steps,
                "hetero_prefill_decode_steps": step_tel.hetero_prefill_decode_steps,
                "hetero_decode_participants": step_tel.hetero_decode_participants,
                "hetero_width_one_participants": step_tel.hetero_width_one_participants,
                "hetero_split_verify_participants": step_tel.hetero_split_verify_participants,
                "hetero_parked_decode_participants": step_tel.hetero_parked_decode_participants,
                "hetero_prefill_tokens": step_tel.hetero_prefill_tokens,
                "hetero_overlap_tokens": step_tel.hetero_overlap_tokens,
                "zero_live_participants": step_tel.zero_live_participants,
                "rank_local_launches": step_tel.rank_local_launches,
                "mid_wave_joins": step_tel.mid_wave_joins,
            }),
        );
    }
    if let Some(dm) = world.dual_mode() {
        obj.insert("dual_mode".to_string(), dm.health_snapshot().to_json());
    }
    if world.parallelism().is_dp_ep() {
        let rb = world.wide_rebalance();
        let rb_stats = rb.stats();
        let plans_by_reason: serde_json::Map<String, serde_json::Value> =
            crate::dual_mode::rebalance::WIDE_REBALANCE_REASON_LABELS
                .iter()
                .zip(rb_stats.plans_by_reason)
                .map(|(&label, count)| (label.to_string(), count.into()))
                .collect();
        let migrations_by_reason: serde_json::Map<String, serde_json::Value> =
            crate::dual_mode::rebalance::WIDE_REBALANCE_REASON_LABELS
                .iter()
                .zip(rb_stats.migrations_by_reason)
                .map(|(&label, count)| (label.to_string(), count.into()))
                .collect();
        obj.insert(
            "wide_rebalance".to_string(),
            serde_json::json!({
                "enabled": rb.is_enabled(),
                "checks_total": rb_stats.checks_total,
                "plans_total": rb_stats.plans_total,
                "plans_by_reason": plans_by_reason,
                "migrations_total": rb_stats.migrations_total,
                "migrations_by_reason": migrations_by_reason,
                "aborts_total": rb_stats.aborts_total,
                "p2p_bytes_total": rb_stats.p2p_bytes_total,
                "local_d2d_bytes_total": rb_stats.local_d2d_bytes_total,
                "dedup_saved_p2p_bytes_total": rb_stats.dedup_saved_p2p_bytes_total,
                "histogram_elided_bytes_total": rb_stats.histogram_elided_bytes_total,
            }),
        );
    }
    let rewritten = serde_json::to_vec(&doc).ok()?;
    health::rewrite_body(raw, &rewritten)
}

struct AssignedDpLane {
    incoming: Incoming,
    _lease: crate::rank_group::DpLaneLease,
}

/// Prepare and filter the collected wave before the router sees it. Only bids
/// enter the routing critical section; socket writes and capture stay outside.
fn assign_dp_ep_wave(
    mut wave: Vec<Incoming>,
    world: &Arc<RankWorld>,
    mut receive: impl FnMut(usize, AssignedDpLane),
) {
    wave.retain_mut(|incoming| {
        if incoming.stream.peer_closed() {
            super::client_capture::client_gone(incoming);
            return false;
        }
        if let Err(err) =
            prepare_rank_request(&mut incoming.request, world, incoming.capture.as_mut())
        {
            write_json_error(&mut incoming.stream, 400, "bad_request", &err);
            super::client_capture::mark(incoming, "bad_request", false);
            return false;
        }
        true
    });
    let bid = |incoming: &Incoming| dp_lane_bid(&incoming.request);
    let mut singleton;
    let mut batch;
    let bids = match wave.as_slice() {
        [] => return,
        [one] => {
            singleton = bid(one);
            std::slice::from_mut(&mut singleton)
        }
        many => {
            batch = many.iter().map(bid).collect::<Vec<_>>();
            batch.as_mut_slice()
        }
    };
    let mut prepared = wave.into_iter();
    world.dp_ep_assign_batch(bids, |lease| {
        let mut incoming = prepared.next().expect("one lease decision per bid");
        if let Some(lease) = lease {
            receive(
                lease.rank(),
                AssignedDpLane {
                    incoming,
                    _lease: lease,
                },
            );
        } else {
            write_capacity_full(&mut incoming.stream);
            super::client_capture::mark(&mut incoming, "capacity_full", false);
        }
    });
}

/// Serve a DP-Attention + EP-MoE world:
/// - In `AdmissionMode::Wave`: collect closed cohorts via `gather`, route each
///   request to one prefix-affine owner rank, send tagged zero-live barriers
///   to idle ranks, and wait for the wave to complete before starting the next.
/// - In `AdmissionMode::Continuous`: start an initial lockstep epoch when idle
///   and immediately forward subsequent arrivals directly to their prefix-affine
///   owner rank tagged with [`DP_EP_JOIN_HEADER`] so finished lanes refill at
///   the next step boundary without waiting for straggler drain (`#998` c95792).
pub(super) fn run_dp_ep(
    listener: TcpListener,
    internal_ports: Vec<u16>,
    world: Arc<RankWorld>,
    max_batch: usize,
    max_queue: usize,
    gather: GatherPolicy,
    admission: crate::continuous::AdmissionMode,
) -> anyhow::Result<()> {
    let degree = internal_ports.len();
    let lanes_per_rank = world.effective_max_batch().unwrap_or(max_batch).max(1);
    world.init_dp_ep_router(lanes_per_rank, DEFAULT_ROUTER_PAGES_PER_RANK);
    let fleet_capacity = lanes_per_rank.saturating_mul(degree).max(1);
    serve_out!(
        "[    OK    ] Admission.  {lanes_per_rank} lanes/rank · {fleet_capacity} fleet slots · \
         {max_queue} public queue slots"
    );
    let heads = Arc::new(HeadArrivals::default());
    let connections = Arc::new(AcceptedConnections::default());
    #[cfg(test)]
    let initial_cohort = super::cohort_gate::for_listener(&listener);

    let inflight = Arc::new(InflightBudget::new());
    let mut deferred: std::collections::VecDeque<Incoming> = std::collections::VecDeque::new();
    let mux = DpEpRelayMux::new(degree, Arc::clone(&world));

    let (mut accept, wave_rx, dp_queue) = if admission.is_continuous() {
        let warm_tracker = Arc::new(WarmSessionTracker::for_fleet_capacity(fleet_capacity));
        let (dp_tx, dp_queue) =
            DpEpAdmissionQueue::new(max_queue.max(1), Arc::clone(&warm_tracker));
        let accept = {
            let ports = internal_ports.clone();
            let world = Arc::clone(&world);
            let heads = Arc::clone(&heads);
            let connections = Arc::clone(&connections);
            Some(std::thread::spawn(move || {
                accept_loop(
                    listener,
                    ports,
                    world,
                    IncomingSink::DpEp(dp_tx),
                    Some(heads),
                    connections,
                )
            }))
        };
        #[cfg(test)]
        if let Some(gate) = &initial_cohort {
            gate.wait_for_initial_cohort();
        }
        // Always gather adaptively on idle (`gather_following_arrivals`),
        // never `SettleMode::Fixed`'s `while io.busy()`, which would stall
        // mid-wave refill joins until every earlier relay exits.
        let idle_gather = GatherPolicy {
            mode: SettleMode::Adaptive,
            ..gather
        };
        loop {
            if crate::serve::shutdown::requested() || world.abort_reason().is_some() {
                break;
            }
            if inflight.load() >= fleet_capacity {
                // Reap any disconnected clients while waiting for a free fleet
                // slot so dead sockets never occupy `--max-queue` slots or
                // cause spurious `429 queue_full` refusals on live arrivals.
                dp_queue.prune_closed();
                inflight.wait_below(fleet_capacity, SHUTDOWN_POLL);
                continue;
            }
            let Some(wave) = dp_queue.collect_continuous_wave(
                fleet_capacity,
                || inflight.load(),
                || world.dp_ep_epoch_active(),
                || world.abort_reason().is_some(),
                heads.as_ref(),
                idle_gather,
            ) else {
                break;
            };
            #[cfg(test)]
            if let Some(gate) = &initial_cohort {
                gate.close_collected_clients(&wave);
            }
            spawn_dp_ep_continuous_batch_with_tracker(
                &mux,
                wave,
                &internal_ports,
                &world,
                &inflight,
                Some(&warm_tracker),
            );
        }
        dp_queue.close();
        (accept, None, Some(dp_queue))
    } else {
        // --max-queue limits waiting requests at the public listener, not active
        // requests across independent rank slots. Do not multiply it by degree.
        let (tx, rx) = std::sync::mpsc::sync_channel::<Incoming>(max_queue.max(1));
        let accept = {
            let ports = internal_ports.clone();
            let world = Arc::clone(&world);
            let heads = Arc::clone(&heads);
            let connections = Arc::clone(&connections);
            Some(std::thread::spawn(move || {
                accept_loop(
                    listener,
                    ports,
                    world,
                    IncomingSink::Bounded(tx),
                    Some(heads),
                    connections,
                )
            }))
        };
        #[cfg(test)]
        if let Some(gate) = &initial_cohort {
            gate.wait_for_initial_cohort();
        }
        loop {
            if crate::serve::shutdown::requested() || world.abort_reason().is_some() {
                break;
            }
            let mut io = LiveWaveIo {
                rx: &rx,
                pending: inflight.count_ref(),
                heads: heads.as_ref(),
            };
            let Some(wave) = collect_wave(&mut io, &mut deferred, fleet_capacity, gather) else {
                break;
            };
            #[cfg(test)]
            if let Some(gate) = &initial_cohort {
                gate.close_collected_clients(&wave);
            }
            dispatch_dp_ep_wave_with_mux(&mux, wave, &internal_ports, &world);
        }
        (accept, Some(rx), None)
    };
    mux.finish();

    if let Some(handle) = accept.take() {
        let _ = handle.join();
    }
    connections.stop();
    if let Some(dp_queue) = dp_queue {
        deferred.extend(dp_queue.drain_all());
    }
    let (_empty_tx, empty_rx) = std::sync::mpsc::channel::<Incoming>();
    let rx = wave_rx.as_ref().unwrap_or(&empty_rx);
    if crate::serve::shutdown::requested() {
        let _ = drain_shutdown_lanes(&mut deferred, rx);
        return Ok(());
    }
    if let Some(reason) = world.abort_reason() {
        let _ = drain_aborted_lanes(&mut deferred, rx, &reason);
        anyhow::bail!("world aborted: {reason}");
    }
    for mut queued in deferred.drain(..) {
        write_json_error(
            &mut queued.stream,
            503,
            "server_stopped",
            "world front stopped before dispatching request",
        );
        super::client_capture::mark(&mut queued, "server_stopped", false);
    }
    while let Ok(mut queued) = rx.try_recv() {
        write_json_error(
            &mut queued.stream,
            503,
            "server_stopped",
            "world front stopped before dispatching request",
        );
        super::client_capture::mark(&mut queued, "server_stopped", false);
    }
    Ok(())
}

/// Stamp one DP-EP request and mirror its canonical stamp into the public-wire
/// capture so journaled records join their rank summaries.
fn stamp_dp_ep_incoming(incoming: &mut Incoming, wave_id: u64, lane: usize) {
    stamp_single_request(&mut incoming.request, wave_id, lane);
    if let Some(capture) = incoming.capture.as_mut() {
        let stamp = incoming
            .request
            .headers
            .iter()
            .rev()
            .find(|(name, _)| name.eq_ignore_ascii_case(STAMP_HEADER))
            .map(|(_, value)| value.as_str());
        capture.set_stamp(stamp);
    }
}

/// Non-blocking continuous DP-EP batch dispatch over the bounded O(1)-thread
/// [`DpEpRelayMux`]:
/// - If no epoch is active, transitions `Idle -> Running` atomically and submits
///   active lanes plus idle-rank barrier sentinels to their rank relay shards.
/// - If an epoch is already running, atomically increments `pending_joins` per
///   owner and submits ONLY assigned owner lanes tagged with
///   [`DP_EP_JOIN_HEADER`], returning immediately without spawning any OS thread.
#[cfg(test)]
pub(super) fn spawn_dp_ep_continuous_batch(
    mux: &DpEpRelayMux,
    wave: Vec<Incoming>,
    ports: &[u16],
    world: &Arc<RankWorld>,
    inflight: &Arc<InflightBudget>,
) -> usize {
    spawn_dp_ep_continuous_batch_with_tracker(mux, wave, ports, world, inflight, None)
}

fn spawn_dp_ep_continuous_batch_with_tracker(
    mux: &DpEpRelayMux,
    wave: Vec<Incoming>,
    ports: &[u16],
    world: &Arc<RankWorld>,
    inflight: &Arc<InflightBudget>,
    warm_tracker: Option<&Arc<WarmSessionTracker>>,
) -> usize {
    let degree = ports.len();
    let mut assigned: Vec<(usize, AssignedDpLane)> = Vec::with_capacity(wave.len());
    assign_dp_ep_wave(wave, world, |owner, item| assigned.push((owner, item)));
    if assigned.is_empty() {
        return 0;
    }

    let owners: Vec<usize> = assigned.iter().map(|(owner, _)| *owner).collect();
    let mut submitted = 0usize;
    match world.dp_ep_start_or_join_batch(&owners, || {
        NEXT_WAVE.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    }) {
        crate::rank_group::DpEpDispatchBatch::StartWave { wave_id } => {
            let mut per_rank: Vec<Vec<AssignedDpLane>> = (0..degree).map(|_| Vec::new()).collect();
            for (owner, item) in assigned {
                per_rank[owner].push(item);
            }
            let mut offset = 0usize;
            for (rank, mut lanes) in per_rank.into_iter().enumerate() {
                let port = ports[rank];
                if lanes.is_empty() {
                    mux.submit_barrier(BarrierJob {
                        rank,
                        port,
                        wave_id,
                        continuous: true,
                        _completion: None,
                    });
                    submitted += 1;
                    continue;
                }
                let lane_count = lanes.len();
                for (lane_idx, item) in lanes.iter_mut().enumerate() {
                    stamp_dp_ep_incoming(&mut item.incoming, wave_id, offset + lane_idx);
                }
                offset = offset.saturating_add(lane_count);
                for (lane_idx, item) in lanes.into_iter().enumerate() {
                    let warm_mark = warm_tracker.and_then(|tracker| {
                        request_warm_mark_keys(&item.incoming.request).map(
                            |(primary, secondary)| {
                                WarmSessionMark::new_with_secondary(
                                    Arc::clone(tracker),
                                    primary,
                                    secondary,
                                )
                            },
                        )
                    });
                    inflight.add(1);
                    mux.submit_lane(LaneJob {
                        rank,
                        owner_port: port,
                        wave_id,
                        lane_idx,
                        lane_count,
                        join_epoch: None,
                        lease: Some(item._lease),
                        warm_mark,
                        incoming: item.incoming,
                        join_guard: None,
                        inflight_guard: Some(ArcInflightGuard::new(Arc::clone(inflight))),
                        completion: None,
                    });
                    submitted += 1;
                }
            }
        }
        crate::rank_group::DpEpDispatchBatch::JoinEpoch {
            epoch_wave,
            join_wave_ids,
        } => {
            for ((owner, mut item), join_wave_id) in assigned.into_iter().zip(join_wave_ids) {
                let port = ports[owner];
                stamp_dp_ep_incoming(&mut item.incoming, join_wave_id, 0);
                let warm_mark = warm_tracker.and_then(|tracker| {
                    request_warm_mark_keys(&item.incoming.request).map(|(primary, secondary)| {
                        WarmSessionMark::new_with_secondary(Arc::clone(tracker), primary, secondary)
                    })
                });
                inflight.add(1);
                mux.submit_lane(LaneJob {
                    rank: owner,
                    owner_port: port,
                    wave_id: join_wave_id,
                    lane_idx: 0,
                    lane_count: 1,
                    join_epoch: Some(epoch_wave),
                    lease: Some(item._lease),
                    warm_mark,
                    incoming: item.incoming,
                    join_guard: Some(DpEpJoinGuard::new(Arc::clone(world), owner, join_wave_id)),
                    inflight_guard: Some(ArcInflightGuard::new(Arc::clone(inflight))),
                    completion: None,
                });
                submitted += 1;
            }
        }
    }
    submitted
}

/// Dispatch one closed lockstep DP-EP wave across all `W` ranks using a
/// caller-owned O(1)-thread [`DpEpRelayMux`], waiting for all lanes and idle
/// barriers in this wave to complete before returning.
pub(super) fn dispatch_dp_ep_wave_with_mux(
    mux: &DpEpRelayMux,
    wave: Vec<Incoming>,
    ports: &[u16],
    world: &Arc<RankWorld>,
) {
    let degree = ports.len();
    let mut per_rank: Vec<Vec<AssignedDpLane>> = (0..degree).map(|_| Vec::new()).collect();
    assign_dp_ep_wave(wave, world, |owner, item| per_rank[owner].push(item));
    if per_rank.iter().all(Vec::is_empty) {
        return;
    }

    let wave_id = NEXT_WAVE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let _forget = ForgetWaveOnDrop(world, wave_id);

    let total_tasks: usize = per_rank.iter().map(|lanes| lanes.len().max(1)).sum();
    let completion = WaveCompletion::new(total_tasks);

    let mut offset = 0usize;
    for (rank, mut lanes) in per_rank.into_iter().enumerate() {
        let port = ports[rank];
        if lanes.is_empty() {
            mux.submit_barrier(BarrierJob {
                rank,
                port,
                wave_id,
                continuous: false,
                _completion: Some(DpEpRelayMux::attach_completion(&completion)),
            });
            continue;
        }
        let lane_count = lanes.len();
        for (lane_idx, item) in lanes.iter_mut().enumerate() {
            stamp_dp_ep_incoming(&mut item.incoming, wave_id, offset + lane_idx);
        }
        offset = offset.saturating_add(lane_count);
        for (lane_idx, item) in lanes.into_iter().enumerate() {
            mux.submit_lane(LaneJob {
                rank,
                owner_port: port,
                wave_id,
                lane_idx,
                lane_count,
                join_epoch: None,
                lease: Some(item._lease),
                warm_mark: None,
                incoming: item.incoming,
                join_guard: None,
                inflight_guard: None,
                completion: Some(DpEpRelayMux::attach_completion(&completion)),
            });
        }
    }
    completion.wait();
}

#[cfg(not(target_os = "linux"))]
pub(super) fn send_dp_ep_barrier(
    port: u16,
    wave_id: u64,
    world: &RankWorld,
    continuous: bool,
) -> Result<(), String> {
    let mut upstream = connect_rank_lane(port)?;
    let _ = upstream.set_read_timeout(Some(BARRIER_POLL_SLICE));
    let _ = upstream.set_write_timeout(Some(LANE_WRITE_TIMEOUT));
    let barrier = Request {
        method: "POST".to_string(),
        path: crate::serve::dp_ep_wave::DP_EP_BARRIER_PATH.to_string(),
        headers: Vec::new(),
        body: Vec::new(),
        stream: false,
        body_affinity_hash: None,
        body_content_prefixes: None,
    };
    let wave = WaveHeaders {
        tag: crate::serve::WaveTag {
            id: wave_id,
            lane: 0,
            lanes: 1,
        },
        join_epoch: None,
        stamp_override: None,
    };
    write_rank_request(&mut upstream, port, &barrier, Some(wave), &mut Vec::new())
        .map_err(|e| format!("writing barrier request: {e}"))?;
    let started = Instant::now();
    let mut raw = Vec::new();
    let mut buf = [0u8; 512];
    loop {
        match upstream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => raw.extend_from_slice(&buf[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                if crate::serve::shutdown::requested() || world.abort_reason().is_some() {
                    return Ok(());
                }
                if !continuous && started.elapsed() >= REQUEST_TIMEOUT {
                    return Err(format!("reading barrier response: {e}"));
                }
            }
            Err(e) => return Err(format!("reading barrier response: {e}")),
        }
    }
    let head = String::from_utf8_lossy(&raw[..raw.len().min(64)]);
    if !head.starts_with("HTTP/1.1 200") && !head.starts_with("HTTP/1.0 200") {
        return Err(format_non_200_barrier_response(&raw));
    }
    Ok(())
}

/// Format a non-200 DP-EP idle barrier reply as a single-line diagnostic,
/// preserving the HTTP status line and surfacing `error.{code,message}` from
/// `write_barrier_error`'s JSON body when present.
pub(super) fn format_non_200_barrier_response(raw: &[u8]) -> String {
    let status_prefix = &raw[..raw.len().min(128)];
    let status_end = memchr::memchr2(b'\r', b'\n', status_prefix).unwrap_or(status_prefix.len());
    let status = String::from_utf8_lossy(&raw[..status_end]);
    let status = status.trim();
    let detail = find_header_end(raw).and_then(|header_end| {
        let body = &raw[header_end + 4..];
        let val: serde_json::Value = serde_json::from_slice(body).ok()?;
        let err = val.get("error")?;
        let msg = err.get("message").and_then(serde_json::Value::as_str)?;
        let code = err.get("code").and_then(serde_json::Value::as_str);
        let cleaned: String = msg
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .chars()
            .take(200)
            .collect();
        if cleaned.is_empty() {
            return None;
        }
        Some(match code {
            Some(c) if !c.is_empty() => format!("{c}: {cleaned}"),
            _ => cleaned,
        })
    });
    match detail {
        Some(detail) => format!("non-200 barrier response: {status} ({detail})"),
        None => format!("non-200 barrier response: {status}"),
    }
}

/// A clean TCP EOF alone does not prove an agent got a complete reply. This
/// runs only for a journaled request, on the bytes already captured at the
/// public socket; it adds no buffering or parsing to ordinary serving.
pub(super) fn captured_reply_end(path: &str, wire: &[u8]) -> (&'static str, bool) {
    let incomplete = ("incomplete", false);
    let Some(header_end) = find_header_end(wire) else {
        return incomplete;
    };
    let Ok(head) = std::str::from_utf8(&wire[..header_end]) else {
        return incomplete;
    };
    let mut lines = head.lines();
    let mut status = lines.next().unwrap_or_default().split_ascii_whitespace();
    match (status.next(), status.next()) {
        (Some("HTTP/1.1" | "HTTP/1.0"), Some("200")) => {}
        (Some("HTTP/1.1" | "HTTP/1.0"), Some(s)) if s.parse::<u16>().is_ok() => {
            return ("rank_error", false);
        }
        _ => return incomplete,
    }
    let body = &wire[header_end + 4..];
    let mut length = None;
    let mut ndjson = false;
    for (key, value) in lines.filter_map(|line| line.split_once(':')) {
        if key.eq_ignore_ascii_case("content-length") {
            length = value.trim().parse::<usize>().ok();
            if length != Some(body.len()) {
                return incomplete;
            }
        } else if key.eq_ignore_ascii_case("content-type") {
            ndjson = value
                .split(';')
                .next()
                .unwrap_or("")
                .trim()
                .eq_ignore_ascii_case("application/x-ndjson");
        }
    }
    let complete = if header_is_event_stream(head) {
        body.strip_suffix(b"\n\n").is_some_and(|frames| {
            let start = memchr::memmem::rfind(frames, b"\n\n").map_or(0, |at| at + 2);
            StreamCommit::of(path).closes(&body[start..])
        })
    } else if ndjson {
        body.strip_suffix(b"\n")
            .map(|lines| match memchr::memrchr(b'\n', lines) {
                Some(at) => &lines[at + 1..],
                None => lines,
            })
            .and_then(|line| serde_json::from_slice::<serde_json::Value>(line).ok())
            .is_some_and(|value| value["done"] == true)
    } else {
        length.is_some() && !body.is_empty()
    };
    if complete {
        ("complete", true)
    } else {
        incomplete
    }
}

#[test]
fn dp_ep_journal_requires_a_complete_owner_reply() {
    let path = "/v1/chat/completions";
    assert_eq!(
        captured_reply_end(path, b"HTTP/1.1 200 OK\r\nContent-Length: 9\r\n\r\n{}"),
        ("incomplete", false)
    );
    assert_eq!(
        captured_reply_end(
            path,
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: [DONE]\n"
        ),
        ("incomplete", false)
    );
    assert_eq!(
        captured_reply_end(
            path,
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: [DONE]\n\n"
        ),
        ("complete", true)
    );
    assert_eq!(
        captured_reply_end(
            path,
            b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\n\r\n{\"done\":true}\n"
        ),
        ("complete", true)
    );
    assert_eq!(
        captured_reply_end(
            path,
            b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\n\r\n{\"done\":false}\n{\"done\":true}\n"
        ),
        ("complete", true)
    );
    assert_eq!(
        captured_reply_end(
            path,
            b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\n\r\n{\"done\":true}\n\n"
        ),
        ("incomplete", false)
    );
    assert_eq!(
        captured_reply_end(
            path,
            b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\n\r\n{\"done\":true}"
        ),
        ("incomplete", false)
    );
}

/// Portable blocking relay fallback used on non-Linux targets.
#[cfg(not(target_os = "linux"))]
pub(super) fn relay_tagged_rank_blocking(
    job: &mut LaneJob,
    world: &RankWorld,
) -> Result<(), String> {
    relay_tagged_rank(
        &mut job.incoming,
        job.owner_port,
        job.wave_id,
        job.lane_idx,
        job.lane_count,
        job.join_epoch,
        job.lease.take(),
        job.warm_mark.take(),
        world,
    )
}

/// Forward one wave-tagged request to its assigned DP owner rank and stream
/// the HTTP response bytes directly back to the client with zero full-body
/// buffering. Returns `Err` only if the tagged request could not be delivered
/// to the owner rank (which would leave that rank's `await_announced_wave`
/// short of a lane unless the world aborts).
#[cfg(not(target_os = "linux"))]
#[allow(clippy::too_many_arguments)]
fn relay_tagged_rank(
    incoming: &mut Incoming,
    owner_port: u16,
    wave_id: u64,
    lane_idx: usize,
    lane_count: usize,
    join_epoch: Option<u64>,
    mut lease: Option<crate::rank_group::DpLaneLease>,
    mut warm_mark: Option<WarmSessionMark>,
    world: &RankWorld,
) -> Result<(), String> {
    let mut upstream = match connect_rank_lane(owner_port) {
        Ok(stream) => stream,
        Err(err) => {
            write_json_error(
                &mut incoming.stream,
                502,
                "dp_ep_rank_unreachable",
                &format!("assigned DP rank port {owner_port} unreachable: {err}"),
            );
            super::client_capture::mark(incoming, "world_abort", false);
            return Err(format!("rank port {owner_port} unreachable: {err}"));
        }
    };
    let _ = upstream.set_read_timeout(Some(REQUEST_TIMEOUT));
    let _ = upstream.set_write_timeout(Some(LANE_WRITE_TIMEOUT));

    let wave = WaveHeaders {
        tag: crate::serve::WaveTag {
            id: wave_id,
            lane: lane_idx,
            lanes: lane_count,
        },
        join_epoch,
        stamp_override: None,
    };
    if let Err(err) = write_rank_request(
        &mut upstream,
        owner_port,
        &incoming.request,
        Some(wave),
        &mut Vec::new(),
    ) {
        write_json_error(
            &mut incoming.stream,
            502,
            "dp_ep_rank_write_failed",
            &format!("write to assigned DP rank port {owner_port} failed: {err}"),
        );
        super::client_capture::mark(incoming, "world_abort", false);
        return Err(format!("write to rank port {owner_port} failed: {err}"));
    }

    incoming
        .stream
        .set_write_timeout(Some(STREAM_WRITE_TIMEOUT));
    let mut buf = [0u8; RELAY_BUF_BYTES];
    let mut client_alive = true;
    let mut client_write_failed = false;
    let mut dropped_upstream_bytes = false;
    let mut read_error = false;
    let mut reply_tracker = warm_mark
        .is_some()
        .then(|| super::dp_ep_queue::ReplyCompletenessTracker::new(&incoming.request.path));
    let signal_gone = |client_alive: &mut bool, upstream: &TcpStream| {
        if *client_alive {
            *client_alive = false;
            // Half-close the write half (TCP FIN) so the owner rank sees the
            // hang-up immediately (via `POLLRDHUP` in `StreamMux` or
            // `peer_closed` at its next boundary) and stops spending GPU on
            // this lane, while keeping the read half open until the rank
            // retires the lane and closes its socket so `DpLaneLease`,
            // `InflightGuard`, and `DpEpJoinGuard` stay aligned with the GPU
            // slot.
            let _ = upstream.shutdown(std::net::Shutdown::Write);
        }
    };
    if incoming.stream.peer_closed() {
        signal_gone(&mut client_alive, &upstream);
    }

    let mut use_blocking = true;
    #[cfg(unix)]
    if upstream.set_nonblocking(true).is_ok() {
        use std::os::fd::AsRawFd;
        use_blocking = false;
        #[cfg(target_os = "linux")]
        const CLIENT_EVENTS: libc::c_short = libc::POLLRDHUP;
        #[cfg(not(target_os = "linux"))]
        const CLIENT_EVENTS: libc::c_short = libc::POLLIN;
        #[cfg(target_os = "linux")]
        const CLIENT_GONE_REVENTS: libc::c_short =
            libc::POLLRDHUP | libc::POLLHUP | libc::POLLERR | libc::POLLNVAL;
        #[cfg(not(target_os = "linux"))]
        const CLIENT_GONE_REVENTS: libc::c_short = libc::POLLHUP | libc::POLLERR | libc::POLLNVAL;

        let mut last_progress = Instant::now();
        let mut watch_client_poll = true;
        'relay: loop {
            let elapsed = last_progress.elapsed();
            if elapsed >= REQUEST_TIMEOUT {
                read_error = true;
                if client_alive {
                    serve_err!(
                        "[  warn  ] DP-EP relay read error from rank port {owner_port}: timed out"
                    );
                }
                break;
            }
            let rem = REQUEST_TIMEOUT - elapsed;
            let wait = if client_alive {
                rem
            } else {
                rem.min(BARRIER_POLL_SLICE)
            };
            let timeout_ms = wait.as_millis().clamp(1, i32::MAX as u128) as libc::c_int;
            let mut pollfds = [
                libc::pollfd {
                    fd: upstream.as_raw_fd(),
                    events: libc::POLLIN,
                    revents: 0,
                },
                libc::pollfd {
                    fd: -1,
                    events: CLIENT_EVENTS,
                    revents: 0,
                },
            ];
            let nfds: libc::nfds_t = if client_alive && watch_client_poll {
                if let Some(client_fd) = incoming.stream.raw_tcp_fd() {
                    pollfds[1].fd = client_fd;
                    2
                } else {
                    1
                }
            } else {
                1
            };
            // SAFETY: `pollfds` has `nfds` initialized entries (`1` or `2`)
            // referencing `upstream` and (when `nfds == 2`) `incoming.stream`,
            // both of which remain open for the duration of this `poll` call.
            let ready = unsafe { libc::poll(pollfds.as_mut_ptr(), nfds, timeout_ms) };
            if ready < 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                read_error = true;
                if client_alive {
                    serve_err!(
                        "[  warn  ] DP-EP relay poll error on rank port {owner_port}: {err}"
                    );
                }
                break;
            }
            if ready == 0 {
                if !client_alive
                    && (crate::serve::shutdown::requested() || world.abort_reason().is_some())
                {
                    break;
                }
                continue;
            }
            if nfds == 2 && pollfds[1].revents != 0 {
                if (pollfds[1].revents & CLIENT_GONE_REVENTS) != 0 || incoming.stream.peer_closed()
                {
                    signal_gone(&mut client_alive, &upstream);
                } else {
                    watch_client_poll = false;
                }
            }
            if pollfds[0].revents != 0 {
                if (pollfds[0].revents & libc::POLLNVAL) != 0 {
                    read_error = true;
                    break;
                }
                for _ in 0..8 {
                    match upstream.read(&mut buf) {
                        Ok(0) => break 'relay,
                        Ok(n) => {
                            last_progress = Instant::now();
                            if let Some(tracker) = reply_tracker.as_mut() {
                                tracker.feed(&buf[..n]);
                            }
                            if client_alive {
                                if incoming.stream.write_all(&buf[..n]).is_err()
                                    || incoming.stream.flush().is_err()
                                {
                                    client_write_failed = true;
                                    signal_gone(&mut client_alive, &upstream);
                                }
                            } else if n > 0 {
                                dropped_upstream_bytes = true;
                            }
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                        Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                        Err(e) => {
                            read_error = true;
                            if client_alive {
                                serve_err!(
                                    "[  warn  ] DP-EP relay read error from rank port {owner_port}: {e}"
                                );
                            }
                            break 'relay;
                        }
                    }
                }
            }
        }
    }

    if use_blocking {
        loop {
            match upstream.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    if let Some(tracker) = reply_tracker.as_mut() {
                        tracker.feed(&buf[..n]);
                    }
                    if client_alive {
                        if incoming.stream.write_all(&buf[..n]).is_err()
                            || incoming.stream.flush().is_err()
                        {
                            client_write_failed = true;
                            signal_gone(&mut client_alive, &upstream);
                        }
                    } else if n > 0 {
                        dropped_upstream_bytes = true;
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    read_error = true;
                    if client_alive {
                        serve_err!(
                            "[  warn  ] DP-EP relay read error from rank port {owner_port}: {e}"
                        );
                    }
                    break;
                }
            }
        }
    }
    // Release the DP router lease BEFORE sending TCP FIN (`shutdown_write`) so
    // an immediate follow-up turn from the client observes the prior turn's
    // slot and active-prefix lease already released. Record clean, framing-
    // complete HTTP 2xx turn completion before FIN so immediate Turn-2 arrivals
    // are recognized as warm while relayed 4xx/5xx error responses and clean-EOF
    // truncated 2xx replies never mark a session warm.
    drop(lease.take());
    if !read_error
        && reply_tracker
            .as_ref()
            .is_some_and(super::dp_ep_queue::ReplyCompletenessTracker::is_complete)
        && (client_alive || (!client_write_failed && !dropped_upstream_bytes))
    {
        if let Some(mark) = warm_mark.take() {
            mark.record();
        }
    }
    incoming.stream.shutdown_write();
    if !client_alive {
        // A client that receives the terminal frame (`data: [DONE]\n\n` or full
        // `Content-Length` body) and closes its TCP socket immediately before
        // the owner rank finishes post-reply cleanup (`publish_lane_reply`)
        // still received the complete reply, not a cut stream.
        if !client_write_failed && !dropped_upstream_bytes && !read_error {
            if let Some(mut capture) = incoming.capture.take() {
                let captured = incoming.stream.take_captured();
                let (end, complete) = captured_reply_end(&incoming.request.path, &captured.0);
                if complete {
                    capture.mark(end, true);
                } else {
                    capture.mark("client_gone", false);
                }
                incoming.write_capture(capture, captured);
            }
        } else {
            super::client_capture::client_gone(incoming);
        }
    } else if read_error {
        super::client_capture::mark(incoming, "incomplete", false);
    } else if let Some(mut capture) = incoming.capture.take() {
        let captured = incoming.stream.take_captured();
        let (end, complete) = captured_reply_end(&incoming.request.path, &captured.0);
        capture.mark(end, complete);
        incoming.write_capture(capture, captured);
    }
    Ok(())
}

fn write_capacity_full(client: &mut ClientStream) {
    let body = serde_json::json!({
        "error": {
            "message": "all DP ranks are at active lane capacity; retry shortly",
            "type": "rate_limit_error",
            "code": "dp_ep_capacity_full",
        }
    })
    .to_string();
    let header = format!(
        "HTTP/1.1 429 Too Many Requests\r\n\
         Content-Type: application/json\r\n\
         Retry-After: 1\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    let _ = client.write_all(header.as_bytes());
    let _ = client.write_all(body.as_bytes());
    let _ = client.flush();
    client.shutdown_write();
}

#[cfg(test)]
mod tests;
