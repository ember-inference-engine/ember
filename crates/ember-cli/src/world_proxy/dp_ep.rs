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
    DpLaneBid {
        prefix_hash,
        content_prefixes,
        estimated_pages: estimate_prompt_pages_with_continuation(
            &request.body,
            continuation_tokens,
        ),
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
    let status_end = raw
        .iter()
        .position(|&b| b == b'\r' || b == b'\n')
        .unwrap_or(raw.len())
        .min(128);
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
            .and_then(|lines| lines.rsplit(|&b| b == b'\n').next())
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
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::net::TcpStream;
    use std::time::Duration;

    fn dp4_contract() -> ember_core::ParallelismContract {
        ember_core::ParallelismContract::dp_ep(
            4,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpExpertLayout::Interleaved,
            false,
        )
        .unwrap()
    }

    #[test]
    fn continuous_join_holds_only_its_lane_lease_and_releases_pending_join() {
        let world = RankWorld::new(vec![0, 1, 2, 3]).unwrap();
        world.install_parallelism(dp4_contract()).unwrap();
        world.init_dp_ep_router(64, 16_384);
        let _ = world.dp_ep_start_or_join_batch(&[0], || 99);
        let inflight = Arc::new(InflightBudget::new());
        let sink = TestSink::default();
        let incoming = Incoming {
            stream: ClientStream::Sink(sink.clone()),
            request: Request {
                method: "POST".into(),
                path: "/v1/chat/completions".into(),
                headers: Vec::new(),
                body: b"{}".to_vec(),
                stream: false,
                body_affinity_hash: None,
                body_content_prefixes: None,
            },
            head_at: Instant::now(),
            _lane: crate::serve::drain::Lane::untracked(),
            capture: None,
        };
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let ports = [listener.local_addr().unwrap().port(); 4];
        let reply = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}";
        let mux = DpEpRelayMux::new(ports.len(), Arc::clone(&world));
        #[cfg(target_os = "linux")]
        assert_eq!(
            Arc::strong_count(&world),
            1 + ports.len(),
            "caller plus mux shards"
        );
        let submitted =
            spawn_dp_ep_continuous_batch(&mux, vec![incoming], &ports, &world, &inflight);
        // Only start the reader once there really is a relay. The public
        // reply is withheld until its join and lease can be observed.
        assert_eq!(submitted, 1);
        let (sent, forwarded) = std::sync::mpsc::channel();
        let reader = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            socket
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let req = read_request(&mut socket).unwrap();
            sent.send((socket, req)).unwrap();
        });
        let (mut socket, req) = forwarded.recv_timeout(Duration::from_secs(5)).unwrap();
        reader.join().unwrap();
        assert_eq!(req.body, b"{}");
        assert_eq!(inflight.load(), 1);
        assert_eq!(world.dp_ep_pending_joins_for(0), 1);
        #[cfg(target_os = "linux")]
        assert_eq!(
            Arc::strong_count(&world),
            1 + ports.len() + 2,
            "caller plus mux shards plus DpLaneLease and DpEpJoinGuard"
        );
        socket.write_all(reply).unwrap();
        drop(socket);
        mux.finish();
        assert_eq!(sink.bytes(), reply);
        assert_eq!(inflight.load(), 0);
        assert_eq!(world.dp_ep_pending_joins_for(0), 0);
        assert_eq!(Arc::strong_count(&world), 1);
    }

    #[test]
    fn prefix_affinity_hash_is_stable_across_multi_turn_extensions() {
        // 1. OpenAI system + user -> multi-turn extension.
        let turn1 = br#"{"model":"dsv41","messages":[{"role":"system","content":"You are a coding agent."},{"role":"user","content":"Fix the DP-EP router bug."}]}"#;
        let turn2 = br#"{"model":"dsv41","messages":[{"role":"system","content":"You are a coding agent."},{"role":"user","content":"Fix the DP-EP router bug."},{"role":"assistant","content":"Checking now."},{"role":"user","content":"Run tests."}]}"#;
        let other = br#"{"model":"dsv41","messages":[{"role":"system","content":"Different agent prompt."},{"role":"user","content":"Summarize this PDF."}]}"#;

        let h1 = prefix_affinity_hash(turn1).expect("turn 1 hashes");
        let h2 = prefix_affinity_hash(turn2).expect("turn 2 hashes");
        let h_other = prefix_affinity_hash(other).expect("other hashes");
        assert_eq!(
            h1, h2,
            "multi-turn extension must keep identical prefix affinity"
        );
        assert_ne!(h1, h_other, "distinct conversations must not collide");

        // 2. No system message (messages[0] == user) -> assistant appended on turn 2.
        let nosys1 = br#"{"model":"dsv41","messages":[{"role":"user","content":"session-A"}]}"#;
        let nosys2 = br#"{"model":"dsv41","messages":[{"role":"user","content":"session-A"},{"role":"assistant","content":"ok"},{"role":"user","content":"next"}]}"#;
        assert_eq!(
            prefix_affinity_hash(nosys1),
            prefix_affinity_hash(nosys2),
            "systemless multi-turn must ignore assistant reply"
        );

        // 3. Large identical shared system prompt (4 KiB) + distinct user prompts must NOT collide!
        let big_sys = "S".repeat(4096);
        let agent_a = serde_json::json!({
            "model": "dsv41",
            "messages": [
                {"role": "system", "content": big_sys},
                {"role": "user", "content": "Refactor module alpha"}
            ]
        })
        .to_string();
        let agent_b = serde_json::json!({
            "model": "dsv41",
            "messages": [
                {"role": "system", "content": big_sys},
                {"role": "user", "content": "Debug module beta"}
            ]
        })
        .to_string();
        assert_ne!(
            prefix_affinity_hash(agent_a.as_bytes()),
            prefix_affinity_hash(agent_b.as_bytes()),
            "concurrent coding agents sharing a large system prompt must hash distinctly"
        );

        // 4. Anthropic top-level system + messages[0]=user stays stable on turn 2.
        let anth1 = br#"{"system":"Claude coding harness","messages":[{"role":"user","content":"Inspect PR 1559"}]}"#;
        let anth2 = br#"{"system":"Claude coding harness","messages":[{"role":"user","content":"Inspect PR 1559"},{"role":"assistant","content":"Done"},{"role":"user","content":"Merge it"}]}"#;
        assert_eq!(prefix_affinity_hash(anth1), prefix_affinity_hash(anth2));
    }

    #[test]
    fn responses_string_input_keeps_owner_when_history_becomes_an_array() {
        let mut router = crate::dp_ep_router::DpRankAssigner::new(4, 8, 1024, 2, 64);
        for text in ["Fix the crash.".to_owned(), "é".repeat(AFFINITY_USER_BYTES)] {
            let first = serde_json::json!({"instructions": "Review the code.", "input": text});
            let next = serde_json::json!({
                "instructions": "Review the code.",
                "input": [
                    {"role": "user", "content": [{"type": "input_text", "text": text}]},
                    {"role": "assistant", "content": "Found it."},
                    {"role": "user", "content": "Please patch it."}
                ]
            });
            let key = |body: &serde_json::Value| {
                prefix_affinity_hash(&serde_json::to_vec(body).unwrap()).unwrap()
            };
            let owner = router.assign(Some(key(&first)), 1).unwrap();
            router.release(owner);
            assert_eq!(router.assign(Some(key(&next)), 1), Some(owner));
            router.release(owner);
        }
        assert_eq!(router.stats().affinity_hits, 2);
    }

    /// Reference `serde_json::Value` DOM oracle matching the original
    /// `prefix_affinity_hash` definition byte-for-byte.
    fn prefix_affinity_hash_dom_oracle(body: &[u8]) -> Option<u64> {
        fn feed_dom(
            hasher: &mut Fnv1a64,
            value: &serde_json::Value,
            fed: &mut usize,
            limit: usize,
        ) {
            if *fed >= limit {
                return;
            }
            match value {
                serde_json::Value::String(s) => {
                    let take = s.len().min(limit - *fed);
                    hasher.update(&s.as_bytes()[..take]);
                    *fed += take;
                }
                serde_json::Value::Array(items) => {
                    for item in items {
                        if *fed >= limit {
                            break;
                        }
                        feed_dom(hasher, item, fed, limit);
                    }
                }
                serde_json::Value::Object(map) => {
                    if let Some(role) = map.get("role") {
                        feed_dom(hasher, role, fed, limit);
                    }
                    if let Some(content) = map.get("content") {
                        feed_dom(hasher, content, fed, limit);
                    } else if let Some(text) = map.get("text") {
                        feed_dom(hasher, text, fed, limit);
                    }
                }
                _ => {}
            }
        }

        if body.is_empty() {
            return None;
        }
        let parsed: serde_json::Value = serde_json::from_slice(body).ok()?;
        let obj = parsed.as_object()?;
        let mut hasher = Fnv1a64::new();

        if let Some(cache_key) = obj
            .get("prompt_cache_key")
            .and_then(serde_json::Value::as_str)
            .filter(|s| !s.is_empty())
        {
            hasher.update(b"key:");
            hasher.update(cache_key.as_bytes());
            return Some(hasher.finish());
        }

        let mut sys_fed = 0usize;
        if let Some(system) = obj.get("system").or_else(|| obj.get("instructions")) {
            feed_dom(&mut hasher, system, &mut sys_fed, AFFINITY_SYSTEM_BYTES);
        }

        let mut user_fed = 0usize;
        if let Some(messages) = obj
            .get("messages")
            .and_then(serde_json::Value::as_array)
            .or_else(|| obj.get("input").and_then(serde_json::Value::as_array))
        {
            for msg in messages {
                let is_system = msg
                    .get("role")
                    .and_then(serde_json::Value::as_str)
                    .is_some_and(|r| r == "system" || r == "developer");
                if is_system {
                    feed_dom(&mut hasher, msg, &mut sys_fed, AFFINITY_SYSTEM_BYTES);
                } else {
                    hasher.update(&[0xff]);
                    feed_dom(&mut hasher, msg, &mut user_fed, AFFINITY_USER_BYTES);
                    break;
                }
            }
        } else if let Some(prompt) = obj.get("prompt").or_else(|| obj.get("input")) {
            hasher.update(&[0xff]);
            if prompt.is_string() && !obj.contains_key("prompt") {
                let role = b"user";
                hasher.update(role);
                user_fed = role.len();
            }
            feed_dom(&mut hasher, prompt, &mut user_fed, AFFINITY_USER_BYTES);
        }

        (sys_fed > 0 || user_fed > 0).then(|| hasher.finish())
    }

    #[test]
    fn prefix_affinity_hash_matches_dom_oracle_across_edge_cases() {
        let long_sys = "S".repeat(600);
        let long_usr = "U".repeat(900);
        let mut multi_turn_msgs = Vec::with_capacity(64);
        multi_turn_msgs.push(serde_json::json!({
            "role": "system",
            "content": [{"type": "text", "text": "You are a systems engineer.\nHandle \"escapes\" \\u00e9."}]
        }));
        multi_turn_msgs.push(serde_json::json!({
            "content": [{"type": "input_text", "text": "Investigate DP4-EP4 wave latency."}],
            "role": "user"
        }));
        for i in 0..60 {
            multi_turn_msgs.push(serde_json::json!({
                "role": if i % 2 == 0 { "assistant" } else { "tool" },
                "content": format!("turn-{i}: {}", "payload_line\n".repeat(64)),
            }));
        }
        let multi_turn_body = serde_json::json!({
            "model": "dsv41",
            "tools": [{"type": "function", "function": {"name": "read_file", "description": "x".repeat(4096)}}],
            "messages": multi_turn_msgs,
            "temperature": 0.2,
            "stream": true,
        })
        .to_string();

        let long_both_body = serde_json::json!({
            "system": "top-sys-".repeat(15),
            "messages": [
                {"content": long_sys, "role": "developer"},
                {"text": "fallback-text", "content": long_usr, "role": "user"},
                {"role": "assistant", "content": "ignored"}
            ]
        })
        .to_string();

        let cases: Vec<(&str, Vec<u8>)> = vec![
            ("empty", Vec::new()),
            ("invalid_json", b"{not json".to_vec()),
            ("truncated_after_messages", br#"{"messages":[{"role":"user","content":"hi"}],"x":"#.to_vec()),
            ("trailing_garbage", br#"{"prompt":"hi"} trailing"#.to_vec()),
            ("non_object_array", br#"[{"role":"user","content":"hi"}]"#.to_vec()),
            ("non_object_string", br#""hello""#.to_vec()),
            ("non_object_null", b"null".to_vec()),
            ("empty_object", b"{}".to_vec()),
            ("prompt_cache_key_override", br#"{"prompt_cache_key":"sess-42","messages":[{"role":"user","content":"ignored"}]}"#.to_vec()),
            ("prompt_cache_key_empty_falls_through", br#"{"prompt_cache_key":"","messages":[{"role":"user","content":"hi"}]}"#.to_vec()),
            ("prompt_cache_key_non_string_falls_through", br#"{"prompt_cache_key":123,"prompt":"hi"}"#.to_vec()),
            ("prompt_cache_key_dup_overwrite_to_null", br#"{"prompt_cache_key":"a","prompt_cache_key":null,"prompt":"hi"}"#.to_vec()),
            ("prompt_cache_key_dup_overwrite_to_str", br#"{"prompt_cache_key":null,"prompt_cache_key":"b","prompt":"hi"}"#.to_vec()),
            ("system_null_shadows_instructions", br#"{"system":null,"instructions":"should-not-hash","messages":[{"role":"user","content":"u"}]}"#.to_vec()),
            ("instructions_before_system_null", br#"{"instructions":"should-not-hash","system":null,"messages":[{"role":"user","content":"u"}]}"#.to_vec()),
            ("instructions_used_without_system", br#"{"instructions":"inst-prefix","input":[{"role":"user","content":[{"text":"hello"}]}]}"#.to_vec()),
            ("content_null_shadows_text", br#"{"messages":[{"role":"user","content":null,"text":"shadowed"}]}"#.to_vec()),
            ("text_before_content_null", br#"{"messages":[{"role":"user","text":"shadowed","content":null}]}"#.to_vec()),
            ("text_used_without_content", br#"{"messages":[{"role":"user","text":"plain-text"}]}"#.to_vec()),
            ("reversed_keys_role_after_content", br#"{"messages":[{"content":"before-role","role":"system"},{"content":"user-turn","role":"user"}]}"#.to_vec()),
            ("duplicate_role_system_to_user", br#"{"messages":[{"role":"system","content":"abc","role":"user"},{"role":"user","content":"later"}]}"#.to_vec()),
            ("duplicate_role_user_to_system", br#"{"messages":[{"role":"user","content":"abc","role":"system"},{"role":"user","content":"later"}]}"#.to_vec()),
            ("non_array_messages_falls_back_to_input_array", br#"{"messages":"not-arr","input":[{"role":"user","content":"from-input"}]}"#.to_vec()),
            ("dup_messages_array_then_null_falls_back_to_prompt", br#"{"messages":[{"role":"user","content":"a"}],"messages":null,"prompt":"from-prompt"}"#.to_vec()),
            ("empty_messages_does_not_fall_back_to_prompt", br#"{"messages":[],"prompt":"should-not-use","system":"sys"}"#.to_vec()),
            ("empty_messages_no_system_is_none", br#"{"messages":[],"prompt":"should-not-use"}"#.to_vec()),
            ("input_array_precedes_prompt", br#"{"prompt":"p","input":[{"role":"user","content":"from-input"}]}"#.to_vec()),
            ("input_string_fallback", br#"{"input":"raw-input-string"}"#.to_vec()),
            ("input_empty_string_implicit_user_role", br#"{"input":""}"#.to_vec()),
            ("input_string_with_instructions", br#"{"instructions":"Review.","input":"Fix bug."}"#.to_vec()),
            ("prompt_string_no_implicit_user_role", br#"{"prompt":"raw-prompt","input":"ignored"}"#.to_vec()),
            ("input_object_fallback", br#"{"input":{"role":"user","content":"obj-input"}}"#.to_vec()),
            ("prompt_null_shadows_input_string", br#"{"system":"s","prompt":null,"input":"shadowed"}"#.to_vec()),
            ("non_object_first_msg_emits_domain_byte", br#"{"system":"sys-only","messages":[123,{"role":"user","content":"skipped"}]}"#.to_vec()),
            ("string_first_msg", br#"{"messages":["plain-string-elem",{"role":"user","content":"skipped"}]}"#.to_vec()),
            ("array_first_msg", br#"{"messages":[["nested","array"],{"role":"user","content":"skipped"}]}"#.to_vec()),
            ("multiple_system_and_developer_messages", br#"{"messages":[{"role":"system","content":"s1"},{"role":"developer","content":"s2"},{"role":"user","content":"u1"}]}"#.to_vec()),
            ("unicode_and_json_escapes", br#"{"system":"line1\nline2\t\"quoted\"\\u00e9","messages":[{"role":"user","content":"caf\u00e9 \uD83D\uDE80"}]}"#.to_vec()),
            ("nested_role_array_and_object", br#"{"messages":[{"role":["custom","role"],"content":{"role":"inner","text":"nested"}}]}"#.to_vec()),
            ("long_system_and_user_truncation", long_both_body.into_bytes()),
            ("large_multi_turn_agent_payload", multi_turn_body.into_bytes()),
        ];

        for (label, body) in &cases {
            let actual = prefix_affinity_hash(body);
            let expected = prefix_affinity_hash_dom_oracle(body);
            assert_eq!(
                actual, expected,
                "zero-DOM prefix_affinity_hash diverged from DOM oracle on case `{label}`"
            );
        }

        // Verify `read_request` populates `body_affinity_hash` in the same
        // single pass as `stream`, and `request_affinity_hash` honors the
        // cached value while keeping explicit session headers highest priority.
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind");
        let addr = listener.local_addr().unwrap();
        let payload = br#"{"model":"dsv41","messages":[{"role":"system","content":"sys"},{"role":"user","content":"usr"}],"stream":true}"#.to_vec();
        let payload_send = payload.clone();
        let client = std::thread::spawn(move || {
            let mut s = TcpStream::connect(addr).expect("connect");
            let raw = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n",
                payload_send.len()
            );
            s.write_all(raw.as_bytes()).unwrap();
            s.write_all(&payload_send).unwrap();
        });
        let (mut srv, _) = listener.accept().expect("accept");
        let mut req = read_request(&mut srv).expect("read_request");
        client.join().unwrap();
        let expected_hash = prefix_affinity_hash_dom_oracle(&payload);
        assert!(req.stream);
        assert_eq!(req.body_affinity_hash, Some(expected_hash));
        assert_eq!(request_affinity_hash(&req), expected_hash);
        // Header precedence wins even when `body_affinity_hash` is cached.
        req.headers
            .push(("X-Session-Id".into(), "sess-override".into()));
        assert_ne!(request_affinity_hash(&req), expected_hash);
    }

    /// Spawn one minimal mock rank HTTP server answering `/health`,
    /// `/internal/dp-ep-barrier` (requiring wave tags), and
    /// `/v1/chat/completions` (requiring wave tags) while counting generation
    /// and barrier hits separately.
    fn spawn_mock_rank(
        rank: usize,
        stop: Arc<std::sync::atomic::AtomicBool>,
        hits: Arc<AtomicUsize>,
        barriers: Arc<AtomicUsize>,
    ) -> (u16, std::thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock rank");
        listener.set_nonblocking(true).expect("nonblocking");
        let port = listener.local_addr().unwrap().port();
        let handle = std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                        let Ok(req) = read_request(&mut stream) else {
                            continue;
                        };
                        if req.path.starts_with("/health") {
                            let body = serde_json::json!({
                                "status": "ok",
                                "graphs_ready": true,
                                "graphs_seeded": 12,
                                "graphs_lazy": 0,
                                "graphs_lazy_reason": "none"
                            })
                            .to_string();
                            let resp = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                body.len(),
                                body
                            );
                            let _ = stream.write_all(resp.as_bytes());
                            continue;
                        }
                        // Every non-health request from the DP-EP world front must carry
                        // valid wave headers (`X-Ember-Wave-Id`, `-Lane`, `-Lanes`).
                        let has_wave_id = req
                            .headers
                            .iter()
                            .any(|(k, _)| k.eq_ignore_ascii_case(WAVE_ID_HEADER));
                        let has_wave_lane = req
                            .headers
                            .iter()
                            .any(|(k, _)| k.eq_ignore_ascii_case(WAVE_LANE_HEADER));
                        let has_wave_lanes = req
                            .headers
                            .iter()
                            .any(|(k, _)| k.eq_ignore_ascii_case(WAVE_LANES_HEADER));
                        assert!(
                            has_wave_id && has_wave_lane && has_wave_lanes,
                            "rank {rank} received untagged {} {}",
                            req.method,
                            req.path
                        );
                        if req.path == crate::serve::dp_ep_wave::DP_EP_BARRIER_PATH {
                            barriers.fetch_add(1, Ordering::SeqCst);
                            let resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}";
                            let _ = stream.write_all(resp.as_bytes());
                            continue;
                        }
                        hits.fetch_add(1, Ordering::SeqCst);
                        let is_stream =
                            String::from_utf8_lossy(&req.body).contains("\"stream\":true");
                        if is_stream {
                            let sse = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n\
                                 data: {{\"rank\":{rank},\"delta\":\"hi\"}}\n\n\
                                 data: [DONE]\n\n"
                            );
                            let _ = stream.write_all(sse.as_bytes());
                        } else {
                            let body = serde_json::json!({
                                "id": format!("rank-{rank}"),
                                "rank": rank,
                            })
                            .to_string();
                            let resp = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                body.len(),
                                body
                            );
                            let _ = stream.write_all(resp.as_bytes());
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });
        (port, handle)
    }

    fn http_post(port: u16, path: &str, body: &str) -> String {
        let mut s = TcpStream::connect(("127.0.0.1", port)).expect("connect proxy");
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let req = format!(
            "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        s.write_all(req.as_bytes()).unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).unwrap();
        out
    }

    fn http_get(port: u16, path: &str) -> String {
        let mut s = TcpStream::connect(("127.0.0.1", port)).expect("connect proxy");
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let req =
            format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
        s.write_all(req.as_bytes()).unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).unwrap();
        out
    }

    #[test]
    fn dp_ep_world_proxy_routes_disjoint_requests_and_streams_sse_across_four_ranks() {
        static PENDING: AtomicUsize = AtomicUsize::new(0);
        static DRAIN: crate::serve::drain::Drain = crate::serve::drain::Drain::new(&PENDING);
        let world = RankWorld::new(vec![0, 1, 2, 3]).unwrap();
        world.use_drain(&DRAIN);
        world.install_parallelism(dp4_contract()).unwrap();
        // Conflicting rank declaration must be refused fail-closed.
        assert!(world
            .install_parallelism(ember_core::ParallelismContract::tp_default(4))
            .is_err());

        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut ports = Vec::new();
        let mut hits = Vec::new();
        let mut barriers = Vec::new();
        let mut handles = Vec::new();
        for rank in 0..4 {
            let counter = Arc::new(AtomicUsize::new(0));
            let barrier_counter = Arc::new(AtomicUsize::new(0));
            let (p, h) = spawn_mock_rank(
                rank,
                Arc::clone(&stop),
                Arc::clone(&counter),
                Arc::clone(&barrier_counter),
            );
            ports.push(p);
            hits.push(counter);
            barriers.push(barrier_counter);
            handles.push(h);
        }

        let public_listener = TcpListener::bind("127.0.0.1:0").expect("bind public");
        let public_port = public_listener.local_addr().unwrap().port();
        let proxy_world = Arc::clone(&world);
        let proxy_ports = ports.clone();
        let gather = GatherPolicy {
            settle: Duration::ZERO,
            mode: SettleMode::Fixed,
            quiet_gap: Duration::ZERO,
            cap: Duration::ZERO,
        };
        let proxy = std::thread::spawn(move || {
            run_dp_ep(
                public_listener,
                proxy_ports,
                proxy_world,
                8,
                32,
                gather,
                crate::continuous::AdmissionMode::Wave,
            )
        });

        // 1. Send 8 distinct conversations (turn 1): must route each to ONE rank (not 4x!).
        let mut conv_owner: HashMap<usize, usize> = HashMap::new();
        for conv in 0..8 {
            let body = format!(
                "{{\"model\":\"dsv41\",\"messages\":[{{\"role\":\"user\",\"content\":\"session-{conv}-turn-1\"}}]}}"
            );
            let resp = http_post(public_port, "/v1/chat/completions", &body);
            assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
            let json_body = resp.split("\r\n\r\n").nth(1).unwrap();
            let v: serde_json::Value = serde_json::from_str(json_body).unwrap();
            let owner = v["rank"].as_u64().unwrap() as usize;
            conv_owner.insert(conv, owner);
        }
        let counts_after_t1: Vec<usize> = hits.iter().map(|h| h.load(Ordering::SeqCst)).collect();
        assert_eq!(
            counts_after_t1.iter().sum::<usize>(),
            8,
            "DP-EP must route each request to exactly one rank, got {counts_after_t1:?}"
        );
        assert_eq!(
            counts_after_t1,
            vec![2, 2, 2, 2],
            "8 distinct conversations should balance evenly across 4 DP ranks"
        );

        // 2. Send turn 2 for all 8 conversations (including streaming SSE on even turns):
        //    every follow-up must return to its warm prefix-affinity owner rank!
        for conv in 0..8 {
            let stream_flag = if conv % 2 == 0 { "true" } else { "false" };
            let body = format!(
                "{{\"model\":\"dsv41\",\"stream\":{stream_flag},\"messages\":[{{\"role\":\"user\",\"content\":\"session-{conv}-turn-1\"}},{{\"role\":\"assistant\",\"content\":\"ack\"}},{{\"role\":\"user\",\"content\":\"turn-2\"}}]}}"
            );
            let resp = http_post(public_port, "/v1/chat/completions", &body);
            assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
            let expected_rank = conv_owner[&conv];
            if conv % 2 == 0 {
                assert!(resp.contains("text/event-stream"), "{resp}");
                assert!(
                    resp.contains(&format!("\"rank\":{expected_rank}")),
                    "{resp}"
                );
                assert!(resp.contains("data: [DONE]"), "{resp}");
            } else {
                let json_body = resp.split("\r\n\r\n").nth(1).unwrap();
                let v: serde_json::Value = serde_json::from_str(json_body).unwrap();
                assert_eq!(v["rank"].as_u64().unwrap() as usize, expected_rank);
            }
        }
        let total_hits: usize = hits.iter().map(|h| h.load(Ordering::SeqCst)).sum();
        assert_eq!(
            total_hits, 16,
            "16 total requests must equal 16 total rank hits (zero 4x broadcast)"
        );
        // The client socket closes as soon as the owner rank finishes streaming,
        // while sibling mock ranks may still be finishing their final barrier
        // HTTP reply inside `dispatch_dp_ep_wave`'s scoped threads; wait briefly
        // for all 48 barriers to settle before asserting the exact count.
        let barrier_deadline = std::time::Instant::now() + Duration::from_secs(2);
        let mut total_barriers: usize = barriers.iter().map(|b| b.load(Ordering::SeqCst)).sum();
        while total_barriers < 48 && std::time::Instant::now() < barrier_deadline {
            std::thread::sleep(Duration::from_millis(5));
            total_barriers = barriers.iter().map(|b| b.load(Ordering::SeqCst)).sum();
        }
        assert_eq!(
            total_barriers, 48,
            "16 single-owner waves must send 3 tagged zero-live barriers per wave (48 total)"
        );

        // 3. `/health` merges rank readiness and reports DP4-EP4 telemetry + zero leaked lanes.
        world.wait_for_dp_ep_leases_to_drain();
        let health_resp = http_get(public_port, "/health");
        assert!(health_resp.starts_with("HTTP/1.1 200 OK"), "{health_resp}");
        let health_json: serde_json::Value =
            serde_json::from_str(health_resp.split("\r\n\r\n").nth(1).unwrap()).unwrap();
        assert_eq!(health_json["parallelism"]["attention_parallel"], "dp");
        assert_eq!(health_json["parallelism"]["expert_parallel"], "ep");
        assert_eq!(health_json["parallelism"]["dp_world_size"], 4);
        assert_eq!(health_json["dp_ep_router"]["affinity_hits"], 8);
        assert_eq!(health_json["dp_ep_router"]["secondary_affinity_hits"], 0);
        assert_eq!(health_json["dp_ep_router"]["home_rebalances"], 0);
        assert_eq!(health_json["dp_ep_router"]["load_balanced"], 8);
        assert_eq!(
            health_json["dp_ep_router"]["wide_batch_buckets"],
            serde_json::json!([])
        );
        assert_eq!(
            health_json["dp_ep_router"]["active_lanes"],
            serde_json::json!([0, 0, 0, 0])
        );

        // Clean stop via test abort (avoids setting process-wide SIGINT flag across parallel tests).
        world.abort(0, "test complete");
        let _ = proxy.join();
        stop.store(true, Ordering::Relaxed);
        for h in handles {
            let _ = h.join();
        }
    }

    #[test]
    fn dp_ep_world_lockstep_wave_coordinator_keeps_idle_ranks_in_ep_barrier() {
        let world = RankWorld::new(vec![0, 1, 2, 3]).unwrap();
        assert!(world.dp_ep_plan_wave(&[8, 0, 4, 0]).is_none());
        world.install_parallelism(dp4_contract()).unwrap();

        let plan = world
            .dp_ep_plan_wave(&[7, 0, 3, 0])
            .expect("coordinator installed")
            .expect("valid plan")
            .expect("active wave");
        assert_eq!(plan.graph_capacity, 8);
        assert_eq!(plan.active_ranks, 2);
        assert_eq!(plan.idle_ranks, 2);
        for rank in [1, 3] {
            let idle = plan.rank(rank).expect("idle rank participates");
            assert_eq!(idle.live_tokens, 0);
            assert!(idle.is_idle_participant);
        }
    }

    #[test]
    fn dp_ep_world_proxy_enforces_max_queue_backpressure() {
        static PENDING: AtomicUsize = AtomicUsize::new(0);
        static DRAIN: crate::serve::drain::Drain = crate::serve::drain::Drain::new(&PENDING);
        let world = RankWorld::new(vec![0, 1]).unwrap();
        world.use_drain(&DRAIN);
        world
            .install_parallelism(
                ember_core::ParallelismContract::dp_ep(
                    2,
                    ember_core::EpCodec::Mxfp8,
                    ember_core::EpCodec::Mxfp8,
                    ember_core::EpExpertLayout::Interleaved,
                    false,
                )
                .unwrap(),
            )
            .unwrap();

        // Hold mock ranks on a gate so wave 1 stays in flight while a burst
        // overflows `max_queue = 1` on the bounded intake channel.
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let release = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let in_flight = Arc::new(AtomicUsize::new(0));
        let mut ports = Vec::new();
        let mut handles = Vec::new();
        for _rank in 0..2 {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind slow mock rank");
            listener.set_nonblocking(true).expect("nonblocking");
            let port = listener.local_addr().unwrap().port();
            let stop_r = Arc::clone(&stop);
            let rel_r = Arc::clone(&release);
            let inflight_r = Arc::clone(&in_flight);
            let handle = std::thread::spawn(move || {
                while !stop_r.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            let _ = stream.set_nonblocking(false);
                            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                            let Ok(req) = read_request(&mut stream) else {
                                continue;
                            };
                            if req.path == crate::serve::dp_ep_wave::DP_EP_BARRIER_PATH {
                                let resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}";
                                let _ = stream.write_all(resp.as_bytes());
                                continue;
                            }
                            inflight_r.fetch_add(1, Ordering::SeqCst);
                            while !rel_r.load(Ordering::Relaxed) && !stop_r.load(Ordering::Relaxed)
                            {
                                std::thread::sleep(Duration::from_millis(5));
                            }
                            let resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}";
                            let _ = stream.write_all(resp.as_bytes());
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(5));
                        }
                        Err(_) => break,
                    }
                }
            });
            ports.push(port);
            handles.push(handle);
        }

        let public_listener = TcpListener::bind("127.0.0.1:0").expect("bind public");
        let public_port = public_listener.local_addr().unwrap().port();
        let proxy_world = Arc::clone(&world);
        let gather = GatherPolicy {
            settle: Duration::ZERO,
            mode: SettleMode::Fixed,
            quiet_gap: Duration::ZERO,
            cap: Duration::ZERO,
        };
        let proxy = std::thread::spawn(move || {
            run_dp_ep(
                public_listener,
                ports,
                proxy_world,
                1,
                1,
                gather,
                crate::continuous::AdmissionMode::Wave,
            )
        });

        let body = r#"{"model":"dsv41","messages":[{"role":"user","content":"hold"}]}"#;
        let first =
            std::thread::spawn(move || http_post(public_port, "/v1/chat/completions", body));
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while in_flight.load(Ordering::SeqCst) == 0 {
            assert!(
                std::time::Instant::now() < deadline,
                "first wave never reached rank"
            );
            std::thread::sleep(Duration::from_millis(5));
        }

        // Exactly one request waits at the public front while wave 1 is blocked.
        let (responded, responses) = std::sync::mpsc::channel();
        let mut burst = Vec::new();
        for i in 0..6 {
            let b = format!(
                "{{\"model\":\"dsv41\",\"messages\":[{{\"role\":\"user\",\"content\":\"burst-{i}\"}}]}}"
            );
            let responded = responded.clone();
            burst.push(std::thread::spawn(move || {
                let response = http_post(public_port, "/v1/chat/completions", &b);
                responded.send(()).unwrap();
                response
            }));
        }
        for _ in 0..5 {
            if responses.recv_timeout(Duration::from_secs(3)).is_err() {
                break;
            }
        }
        release.store(true, Ordering::SeqCst);

        let r0 = first.join().expect("first client");
        assert!(r0.starts_with("HTTP/1.1 200 OK"), "{r0}");
        let mut refused = 0;
        for h in burst {
            let r = h.join().expect("burst client");
            if r.starts_with("HTTP/1.1 429") && r.contains("queue_full") {
                refused += 1;
            } else {
                assert!(r.starts_with("HTTP/1.1 200 OK"), "{r}");
            }
        }
        assert_eq!(refused, 5, "--max-queue=1 is one public waiting slot");

        world.abort(0, "backpressure test complete");
        let _ = proxy.join();
        stop.store(true, Ordering::Relaxed);
        for h in handles {
            let _ = h.join();
        }
    }

    #[test]
    fn health_enrichment_names_the_signed_hetero_receive_budget() {
        let base_reply = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 14\r\n\r\n{\"ready\":true}";
        let health_json = |world: &RankWorld| {
            let out = enrich_health_reply(base_reply, world).expect("health");
            let body = &out[find_header_end(&out).unwrap() + 4..];
            serde_json::from_slice::<serde_json::Value>(body).unwrap()
        };

        // The C64 package signs zero. The key must still be present, or a
        // ladder cannot tell "no overlap budget" from "the field is absent".
        let zero = RankWorld::new(vec![0, 1, 2, 3]).unwrap();
        zero.install_parallelism(dp4_contract()).unwrap();
        zero.init_dp_ep_router(64, 16_384);
        assert_eq!(
            health_json(&zero)["parallelism"]["ep_hetero_recv_tokens"],
            0
        );

        // A funded world reports the signed budget unchanged.
        let funded = RankWorld::new(vec![0, 1, 2, 3]).unwrap();
        funded
            .install_parallelism(dp4_contract().with_ep_hetero_recv_tokens(2_048).unwrap())
            .unwrap();
        funded.init_dp_ep_router(64, 16_384);
        assert_eq!(
            health_json(&funded)["parallelism"]["ep_hetero_recv_tokens"],
            2_048
        );
    }

    #[test]
    fn health_enrichment_omits_dual_mode_on_wide_only_and_emits_it_on_dual_mode_world() {
        let base_reply = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 14\r\n\r\n{\"ready\":true}";

        // Wide-only DP-EP world: default path omits `dual_mode`.
        let wide_world = RankWorld::new(vec![0, 1, 2, 3]).unwrap();
        wide_world.install_parallelism(dp4_contract()).unwrap();
        wide_world.init_dp_ep_router(64, 16_384);
        let wide_out = enrich_health_reply(base_reply, &wide_world).expect("wide health");
        let wide_body = &wide_out[find_header_end(&wide_out).unwrap() + 4..];
        let wide_json: serde_json::Value = serde_json::from_slice(wide_body).unwrap();
        assert!(wide_json.get("dp_ep_router").is_some());
        assert!(
            wide_json.get("dual_mode").is_none(),
            "wide-only DP-EP packages must not emit dual_mode telemetry"
        );

        // Dual-mode DP-EP world (`dp_ep_narrow_lanes=24`): emits `dual_mode` telemetry.
        let dual_world = RankWorld::new(vec![0, 1, 2, 3]).unwrap();
        dual_world
            .install_parallelism(dp4_contract().with_dp_ep_narrow_lanes(24).unwrap())
            .unwrap();
        dual_world.init_dp_ep_router(64, 16_384);
        let dual_out = enrich_health_reply(base_reply, &dual_world).expect("dual health");
        let dual_body = &dual_out[find_header_end(&dual_out).unwrap() + 4..];
        let dual_json: serde_json::Value = serde_json::from_slice(dual_body).unwrap();
        assert_eq!(dual_json["parallelism"]["dp_ep_narrow_lanes"], 24);
        assert_eq!(dual_json["dual_mode"]["active_mode"], "narrow");
        assert_eq!(dual_json["dual_mode"]["policy"]["leave_above_lanes"], 24);
        assert_eq!(
            dual_json["dual_mode"]["wide_peer_hydration"]["recompute_avoided_tokens"],
            0
        );
        assert_eq!(
            dual_json["dual_mode"]["wide_peer_hydration"]["hydrated_tokens"],
            0
        );
        assert!(wide_json.get("wide_rebalance").is_some());
        assert_eq!(wide_json["wide_rebalance"]["migrations_total"], 0);
        assert_eq!(dual_json["wide_rebalance"]["aborts_total"], 0);
    }

    #[test]
    fn health_enrichment_exposes_wide_rebalance_and_wide_peer_hydration_telemetry() {
        let base_reply = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 14\r\n\r\n{\"ready\":true}";
        let world = RankWorld::new(vec![0, 1, 2, 3]).unwrap();
        world
            .install_parallelism(dp4_contract().with_dp_ep_narrow_lanes(24).unwrap())
            .unwrap();
        world.init_dp_ep_router(64, 16_384);

        let dm = world.dual_mode().expect("dual mode");
        let receipt = crate::dual_mode::p2p_transfer::PointToPointTransferReceipt {
            transfer_id: 1,
            src_rank: 0,
            dst_rank: 1,
            dst_page_table: vec![4, 10, 11],
            pinned_blocks: vec![(0, [1u8; 16], 4)],
            allocated_pages: vec![(1, None, 10), (2, None, 11)],
            kv_dma_ops: 1,
            kv_dma_bytes: 227_840,
            state_dma_bytes: 3_043_840,
            histogram_dma_bytes: 0,
            total_dma_ops: 2,
            total_dma_bytes: 3_271_680,
            sync: crate::dual_mode::p2p_transfer::PeerTransferSync::StreamSync,
        };
        dm.record_wide_peer_hydration_commit(&receipt, 2_048, 1_536);
        dm.record_wide_peer_hydration_decline(
            crate::dual_mode::runtime::WidePeerHydrationDeclineReason::NoCandidate,
        );
        world.wide_rebalance().record_commit(
            0,
            1,
            40,
            crate::dual_mode::rebalance::WideRebalanceReason::BucketDrop {
                bucket_before: 16,
                bucket_after: 8,
            },
            2,
        );

        let out = enrich_health_reply(base_reply, &world).expect("health");
        let body = &out[find_header_end(&out).unwrap() + 4..];
        let json: serde_json::Value = serde_json::from_slice(body).unwrap();
        let wh = &json["dual_mode"]["wide_peer_hydration"];
        assert_eq!(wh["hits"], 1);
        assert_eq!(wh["declines"], 1);
        assert_eq!(wh["declines_by_reason"]["no_candidate"], 1);
        assert_eq!(wh["declines_by_reason"]["insufficient_headroom"], 0);
        assert_eq!(wh["hydrated_tokens"], 2_048);
        assert_eq!(wh["recompute_avoided_tokens"], 1_536);
        assert_eq!(wh["bytes_copied"], 3_271_680);
        assert_eq!(wh["pages_copied"], 2);
        assert_eq!(wh["cached_blocks_reused"], 1);
        assert_eq!(wh["rollbacks"], 0);

        let rb = &json["wide_rebalance"];
        assert_eq!(rb["checks_total"], 0);
        assert_eq!(rb["plans_total"], 0);
        assert_eq!(rb["plans_by_reason"]["bucket_drop"], 0);
        assert_eq!(rb["migrations_total"], 2);
        assert_eq!(rb["migrations_by_reason"]["bucket_drop"], 2);
        assert_eq!(rb["migrations_by_reason"]["kv_pressure"], 0);
        assert_eq!(rb["aborts_total"], 0);
        assert_eq!(rb["p2p_bytes_total"], 0);
        assert_eq!(rb["dedup_saved_p2p_bytes_total"], 0);
    }

    #[test]
    fn health_enrichment_exposes_cp_prefill_and_hetero_split_telemetry() {
        use crate::mtp_serve::NamedSpecGraph;
        use crate::rank_group::{
            DpEpPrefillCandidate, DpEpRankAction, DpEpRankStepReport, DpEpStepKind,
        };

        let base_reply = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 14\r\n\r\n{\"ready\":true}";
        let health_json = |world: &RankWorld| {
            let out = enrich_health_reply(base_reply, world).expect("health");
            let body = &out[find_header_end(&out).unwrap() + 4..];
            serde_json::from_slice::<serde_json::Value>(body).unwrap()
        };

        let cp = ember_core::CpPrefillContract::new(16_384, &[2, 4], true).unwrap();
        let contract = dp4_contract()
            .with_ep_hetero_recv_tokens(8_192)
            .unwrap()
            .with_ep_coexec_prefill_max_tokens(2_048)
            .unwrap()
            .with_cp_prefill(Some(cp))
            .unwrap();
        let world = RankWorld::new(vec![0, 1, 2, 3]).unwrap();
        world.install_parallelism(contract).unwrap();
        world.init_dp_ep_router(64, 16_384);

        // Fresh world emits all CP-prefill and HeteroSplit counters initialized to 0.
        let before = health_json(&world);
        assert_eq!(before["dp_ep_router"]["cp4_prefill_steps"], 0);
        assert_eq!(before["dp_ep_router"]["cp2_prefill_steps"], 0);
        assert_eq!(before["dp_ep_router"]["cp_prefill_tokens"], 0);
        assert_eq!(before["dp_ep_router"]["coexec_prefill_steps"], 0);
        assert_eq!(before["dp_ep_router"]["coexec_prefill_tokens"], 0);
        assert_eq!(before["dp_ep_router"]["hetero_split_steps"], 0);
        assert_eq!(
            before["dp_ep_router"]["hetero_split_verify_participants"],
            0
        );

        // 1. Narrow CP4-EP4 prefill rung (16,384 tokens).
        world.note_dp_ep_narrow_cp4_prefill_step(16_384);

        // 2. Wide DP2-CP2-EP4 lockstep wave across pairs {0,1} and {2,3} (2 × 8,192 tokens).
        let cp2_reports: Vec<DpEpRankStepReport> = (0..4)
            .map(|r| {
                let mut rep = DpEpRankStepReport::default();
                rep.generation = 1;
                rep.continuous = true;
                rep.cp_prefill_enabled = true;
                rep.cp_prefill_max_tokens = 16_384;
                rep.cp_group_sizes_mask = ember_core::CP_GROUP_BIT_2 | ember_core::CP_GROUP_BIT_4;
                rep.cp_prefill_zigzag = true;
                if r == 0 || r == 2 {
                    rep.prefill_candidates.push(DpEpPrefillCandidate {
                        graph: "prefill4096".to_string(),
                        capacity: 4_096,
                        tokens: 4_096,
                        complete: false,
                        native: true,
                    });
                    rep.cp2_prefill_candidates.push(DpEpPrefillCandidate {
                        graph: "cp2_prefill8192".to_string(),
                        capacity: 8_192,
                        tokens: 8_192,
                        complete: false,
                        native: true,
                    });
                }
                rep
            })
            .collect();
        let cp2_dec = std::thread::scope(|scope| {
            let handles: Vec<_> = cp2_reports
                .into_iter()
                .enumerate()
                .map(|(r, rep)| {
                    let w = Arc::clone(&world);
                    scope.spawn(move || w.dp_ep_agree_step(r, rep).unwrap().0)
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap())
                .next()
                .unwrap()
        });
        assert_eq!(cp2_dec.kind, DpEpStepKind::Prefill);
        assert_eq!(cp2_dec.graph, "cp2_prefill8192");

        // 3. Wide 1P+3D HeteroSplit co-execution step (coexec_prefill2048 + 3× SplitVerify).
        let verifiers: Arc<[NamedSpecGraph]> = Arc::from([NamedSpecGraph {
            name: "packed-verify64x8-drafts7-tokens512".to_string(),
            graph: ember_core::mtp::SpecGraph {
                batch: 64,
                drafts: 7,
                width: 8,
                packed: 512,
            },
            device_prefix: true,
            draft_bindings: true,
            state_rows_per_request: 1,
            draft_cursor_lag: Some(0),
        }]);
        let hetero_reports: Vec<DpEpRankStepReport> = (0..4)
            .map(|r| {
                let mut rep = DpEpRankStepReport::default();
                rep.generation = 1;
                rep.continuous = true;
                rep.ep_hetero_recv_tokens = 8_192;
                rep.ep_coexec_prefill_max_tokens = 2_048;
                rep.zero_live_full_main_graph = Some(Arc::from("speculative1x1"));
                if r == 0 {
                    rep.prefill_candidates.push(DpEpPrefillCandidate {
                        graph: "prefill2048".to_string(),
                        capacity: 2_048,
                        tokens: 2_048,
                        complete: false,
                        native: true,
                    });
                    rep.coexec_prefill_candidates.push(DpEpPrefillCandidate {
                        graph: "coexec_prefill2048".to_string(),
                        capacity: 2_048,
                        tokens: 2_048,
                        complete: true,
                        native: true,
                    });
                    rep.prefill_waited = 2;
                } else {
                    rep.spec_lanes = 64;
                    rep.spec_graph = Some("packed-verify64x8-drafts7-tokens512".to_string());
                    rep.spec_batch = 64;
                    rep.spec_width = 8;
                    rep.spec_packed = 512;
                    rep.split_tokens = 480;
                    rep.split_submitted_lanes = 64;
                    rep.split_first_draft_floor = 128;
                    rep.split_bounds_shape = Some((8, 64));
                    rep.max_split_tokens = 512;
                    rep.hetero_split_verifiers = Some(Arc::clone(&verifiers));
                    rep.spec_width_one_graph = Some("speculative64x1".to_string());
                }
                rep
            })
            .collect();
        let hetero_dec = std::thread::scope(|scope| {
            let handles: Vec<_> = hetero_reports
                .into_iter()
                .enumerate()
                .map(|(r, rep)| {
                    let w = Arc::clone(&world);
                    scope.spawn(move || w.dp_ep_agree_step(r, rep).unwrap().0)
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap())
                .next()
                .unwrap()
        });
        assert_eq!(hetero_dec.kind, DpEpStepKind::HeteroSplit);

        let after = health_json(&world);
        assert_eq!(after["dp_ep_router"]["cp4_prefill_steps"], 1);
        assert_eq!(after["dp_ep_router"]["cp2_prefill_steps"], 1);
        assert_eq!(after["dp_ep_router"]["cp_prefill_tokens"], 32_768);
        assert_eq!(after["dp_ep_router"]["coexec_prefill_steps"], 1);
        assert_eq!(after["dp_ep_router"]["coexec_prefill_tokens"], 2_048);
        assert_eq!(after["dp_ep_router"]["hetero_steps"], 1);
        assert_eq!(after["dp_ep_router"]["hetero_split_steps"], 1);
        assert_eq!(after["dp_ep_router"]["hetero_prefill_steps"], 1);
        assert_eq!(after["dp_ep_router"]["hetero_prefill_decode_steps"], 1);
        assert_eq!(after["dp_ep_router"]["hetero_split_verify_participants"], 3);
        assert_eq!(after["dp_ep_router"]["hetero_prefill_tokens"], 2_048);
        assert_eq!(after["dp_ep_router"]["hetero_overlap_tokens"], 2_048);

        // 4. Two-strip TBO `terminal_prefill2048` (1,800 tok) with 3 sibling
        //    decoding ranks upgrades to `HeteroSplit` (`coexec_prefill2048`
        //    1,671 tok + 3× `SplitVerify`), incrementing `coexec_prefill_steps`
        //    and `coexec_prefill_tokens` with 0 `ZeroLive` decode freeze.
        let tbo_term_reports: Vec<DpEpRankStepReport> = (0..4)
            .map(|r| {
                let mut rep = DpEpRankStepReport::default();
                rep.generation = 1;
                rep.continuous = true;
                rep.ep_hetero_recv_tokens = 8_192;
                rep.ep_max_local_tokens = 1_023;
                rep.ep_tbo_hetero_recv_tokens = 8_192;
                rep.ep_prefill_tbo_min_tokens = 1_024;
                rep.ep_coexec_prefill_max_tokens = 2_048;
                rep.zero_live_full_main_graph = Some(Arc::from("speculative1x1"));
                if r == 0 {
                    rep.prefill_candidates.push(DpEpPrefillCandidate {
                        graph: "terminal_prefill2048".to_string(),
                        capacity: 2_048,
                        tokens: 1_800,
                        complete: true,
                        native: true,
                    });
                    rep.coexec_prefill_candidates.push(DpEpPrefillCandidate {
                        graph: "coexec_prefill2048".to_string(),
                        capacity: 2_048,
                        tokens: 1_671,
                        complete: true,
                        native: true,
                    });
                    rep.prefill_waited = 2;
                } else {
                    rep.spec_lanes = 64;
                    rep.spec_graph = Some("packed-verify64x8-drafts7-tokens512".to_string());
                    rep.spec_batch = 64;
                    rep.spec_width = 8;
                    rep.spec_packed = 512;
                    rep.split_tokens = 480;
                    rep.split_submitted_lanes = 64;
                    rep.split_first_draft_floor = 128;
                    rep.split_bounds_shape = Some((8, 64));
                    rep.max_split_tokens = 512;
                    rep.hetero_split_verifiers = Some(Arc::clone(&verifiers));
                    rep.spec_width_one_graph = Some("speculative64x1".to_string());
                }
                rep
            })
            .collect();
        let tbo_term_dec = std::thread::scope(|scope| {
            let handles: Vec<_> = tbo_term_reports
                .into_iter()
                .enumerate()
                .map(|(r, rep)| {
                    let w = Arc::clone(&world);
                    scope.spawn(move || w.dp_ep_agree_step(r, rep).unwrap().0)
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap())
                .next()
                .unwrap()
        });
        assert_eq!(tbo_term_dec.kind, DpEpStepKind::HeteroSplit);
        assert_eq!(
            tbo_term_dec.per_rank_actions[0],
            DpEpRankAction::Prefill("coexec_prefill2048".to_string())
        );
        for rank in 1..4 {
            assert!(
                matches!(
                    tbo_term_dec.per_rank_actions[rank],
                    DpEpRankAction::SplitVerify { .. }
                ),
                "sibling rank {rank} must decode via SplitVerify instead of freezing ZeroLive"
            );
        }
        let after_tbo = health_json(&world);
        assert_eq!(after_tbo["dp_ep_router"]["coexec_prefill_steps"], 2);
        assert_eq!(
            after_tbo["dp_ep_router"]["coexec_prefill_tokens"],
            2_048 + 1_671
        );
        assert_eq!(after_tbo["dp_ep_router"]["hetero_split_steps"], 2);
        assert_eq!(
            after_tbo["dp_ep_router"]["hetero_split_verify_participants"],
            6
        );
    }

    #[test]
    fn continuous_collect_rechecks_epoch_and_budget_after_wake() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        let make_incoming = |path: &str, tag: &str| Incoming {
            stream: ClientStream::Sink(TestSink::default()),
            request: Request {
                method: "POST".into(),
                path: path.into(),
                headers: Vec::new(),
                body: tag.as_bytes().to_vec(),
                stream: false,
                body_affinity_hash: None,
                body_content_prefixes: None,
            },
            head_at: Instant::now(),
            _lane: crate::serve::drain::Lane::untracked(),
            capture: None,
        };

        let idle_gather = GatherPolicy {
            settle: Duration::from_millis(20),
            mode: SettleMode::Adaptive,
            quiet_gap: Duration::from_millis(30),
            cap: Duration::from_millis(120),
        };

        // 1. Epoch was active and fleet nearly saturated (inflight=3/4 -> pre-wake budget=1)
        //    when the collector parked; while blocked waiting for the first arrival, all 3
        //    lanes drain and the epoch ends. A staggered C4 burst (+1 side-route request)
        //    must coalesce all 4 matching lanes on the shipped `DpEpAdmissionQueue` and
        //    leave the side-route queued.
        let tracker = Arc::new(WarmSessionTracker::with_capacity(64));
        let (tx, queue) = DpEpAdmissionQueue::new(16, Arc::clone(&tracker));
        let heads = Arc::new(HeadArrivals::default());
        let inflight = Arc::new(AtomicUsize::new(3));
        let active = Arc::new(AtomicBool::new(true));
        let producer = {
            let tx = tx.clone();
            let inflight = Arc::clone(&inflight);
            let active = Arc::clone(&active);
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(8));
                inflight.store(0, Ordering::SeqCst);
                active.store(false, Ordering::SeqCst);
                tx.try_push(make_incoming("/v1/chat/completions", "c0"))
                    .ok()
                    .unwrap();
                std::thread::sleep(Duration::from_millis(3));
                tx.try_push(make_incoming("/v1/messages", "other"))
                    .ok()
                    .unwrap();
                tx.try_push(make_incoming("/v1/chat/completions", "c1"))
                    .ok()
                    .unwrap();
                tx.try_push(make_incoming("/v1/chat/completions", "c2"))
                    .ok()
                    .unwrap();
                tx.try_push(make_incoming("/v1/chat/completions", "c3"))
                    .ok()
                    .unwrap();
            })
        };
        let wave = queue
            .collect_continuous_wave(
                4,
                || inflight.load(Ordering::SeqCst),
                || active.load(Ordering::SeqCst),
                || false,
                heads.as_ref(),
                idle_gather,
            )
            .expect("coalesced wave");
        producer.join().unwrap();
        let tags: Vec<&str> = wave
            .iter()
            .map(|w| std::str::from_utf8(&w.request.body).unwrap())
            .collect();
        assert_eq!(tags, vec!["c0", "c1", "c2", "c3"]);
        let remaining = queue.drain_all();
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].request.body, b"other");

        // 2. Active epoch stays true on wake: drain already-queued companions up to the fresh
        //    post-wake budget (inflight=1 -> width=3) immediately without sleeping on `quiet_gap`.
        let (tx_active, q_active) = DpEpAdmissionQueue::new(16, Arc::clone(&tracker));
        tx_active
            .try_push(make_incoming("/v1/chat/completions", "j0"))
            .ok()
            .unwrap();
        tx_active
            .try_push(make_incoming("/v1/chat/completions", "j1"))
            .ok()
            .unwrap();
        let long_gather = GatherPolicy {
            settle: Duration::from_millis(200),
            mode: SettleMode::Adaptive,
            quiet_gap: Duration::from_millis(200),
            cap: Duration::from_millis(400),
        };
        let t_active = Instant::now();
        let joined = q_active
            .collect_continuous_wave(4, || 1, || true, || false, heads.as_ref(), long_gather)
            .expect("active join wave");
        assert_eq!(joined.len(), 2, "must drain ready items without waiting");
        assert!(
            t_active.elapsed() < Duration::from_millis(80),
            "active epoch must not sleep on idle gather (elapsed={:?})",
            t_active.elapsed()
        );

        // 3. `--wave-settle-us 0` suppresses idle gather even when epoch is idle.
        let (tx_zero, q_zero) = DpEpAdmissionQueue::new(16, Arc::clone(&tracker));
        tx_zero
            .try_push(make_incoming("/v1/chat/completions", "z0"))
            .ok()
            .unwrap();
        let zero_settle = GatherPolicy {
            settle: Duration::ZERO,
            ..long_gather
        };
        let t_zero = Instant::now();
        let w_zero = q_zero
            .collect_continuous_wave(4, || 0, || false, || false, heads.as_ref(), zero_settle)
            .expect("zero-settle wave");
        assert_eq!(w_zero.len(), 1);
        assert!(t_zero.elapsed() < Duration::from_millis(80));

        // 4. `quiet_gap == 0` with non-zero `cap` still bridges in-flight companion heads.
        let (tx_bridge, q_bridge) = DpEpAdmissionQueue::new(16, Arc::clone(&tracker));
        let bridge_heads = Arc::new(HeadArrivals::default());
        bridge_heads.outstanding.store(1, Ordering::SeqCst);
        tx_bridge
            .try_push(make_incoming("/v1/chat/completions", "b0"))
            .ok()
            .unwrap();
        let bridge_producer = {
            let tx_bridge = tx_bridge.clone();
            let bridge_heads = Arc::clone(&bridge_heads);
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(8));
                tx_bridge
                    .try_push(make_incoming("/v1/chat/completions", "b1"))
                    .ok()
                    .unwrap();
                bridge_heads.outstanding.store(0, Ordering::SeqCst);
            })
        };
        let bridge_only = GatherPolicy {
            settle: Duration::from_millis(20),
            mode: SettleMode::Adaptive,
            quiet_gap: Duration::ZERO,
            cap: Duration::from_millis(150),
        };
        let w_bridge = q_bridge
            .collect_continuous_wave(
                4,
                || 0,
                || false,
                || false,
                bridge_heads.as_ref(),
                bridge_only,
            )
            .expect("head-bridged wave");
        bridge_producer.join().unwrap();
        assert_eq!(w_bridge.len(), 2);

        // 5. `cap == 0` exits immediately without even querying `epoch_active()`.
        let (tx_zcap, q_zcap) = DpEpAdmissionQueue::new(16, Arc::clone(&tracker));
        tx_zcap
            .try_push(make_incoming("/v1/chat/completions", "k0"))
            .ok()
            .unwrap();
        let seen_epoch = AtomicBool::new(false);
        let zero_cap = GatherPolicy {
            cap: Duration::ZERO,
            ..long_gather
        };
        let w_zcap = q_zcap
            .collect_continuous_wave(
                4,
                || 0,
                || {
                    seen_epoch.store(true, Ordering::SeqCst);
                    false
                },
                || false,
                heads.as_ref(),
                zero_cap,
            )
            .expect("zero-cap wave");
        assert_eq!(w_zcap.len(), 1);
        assert!(!seen_epoch.load(Ordering::SeqCst));
    }

    #[test]
    fn dp_ep_relay_marks_warm_only_on_http_2xx_not_5xx() {
        // #2234 rev=8649 Note [1]: a rank returning a relayed HTTP 503 error body
        // without transport failure must NOT mark the session warm, while a clean
        // HTTP 200 reply must mark it warm before TCP FIN.
        let world = RankWorld::new(vec![0, 1]).unwrap();
        world
            .install_parallelism(
                ember_core::ParallelismContract::dp_ep(
                    2,
                    ember_core::EpCodec::Mxfp8,
                    ember_core::EpCodec::Mxfp8,
                    ember_core::EpExpertLayout::Interleaved,
                    false,
                )
                .unwrap(),
            )
            .unwrap();
        world.init_dp_ep_router(4, 16_384);
        let inflight = Arc::new(InflightBudget::new());
        let tracker = Arc::new(WarmSessionTracker::with_capacity(64));

        let mut listeners = Vec::new();
        let mut ports = Vec::new();
        for _ in 0..2 {
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            ports.push(l.local_addr().unwrap().port());
            listeners.push(l);
        }
        let rank_handles: Vec<_> = listeners
            .into_iter()
            .map(|l| {
                std::thread::spawn(move || {
                    let (mut sock, _) = l.accept().unwrap();
                    let req = read_request(&mut sock).unwrap();
                    let sid = req
                        .headers
                        .iter()
                        .find(|(k, _)| k.eq_ignore_ascii_case("x-session-id"))
                        .map(|(_, v)| v.as_str())
                        .unwrap_or("");
                    let reply = if sid == "err-503" {
                        "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: 16\r\nConnection: close\r\n\r\n{\"error\":\"busy\"}"
                    } else {
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 11\r\nConnection: close\r\n\r\n{\"ok\":true}"
                    };
                    sock.write_all(reply.as_bytes()).unwrap();
                    sock.flush().unwrap();
                })
            })
            .collect();

        let make_req = |sid: &str| {
            let sink = TestSink::default();
            let req = Request {
                method: "POST".into(),
                path: "/v1/chat/completions".into(),
                headers: vec![("X-Session-Id".into(), sid.into())],
                body: format!("{{\"messages\":[{{\"role\":\"user\",\"content\":\"{sid}\"}}]}}")
                    .into_bytes(),
                stream: false,
                body_affinity_hash: None,
                body_content_prefixes: None,
            };
            let hash = request_affinity_hash(&req).unwrap();
            let incoming = Incoming {
                stream: ClientStream::Sink(sink.clone()),
                request: req,
                head_at: Instant::now(),
                _lane: crate::serve::drain::Lane::untracked(),
                capture: None,
            };
            (incoming, sink, hash)
        };

        let (inc_err, sink_err, hash_err) = make_req("err-503");
        let (inc_ok, sink_ok, hash_ok) = make_req("ok-200");
        let mux = DpEpRelayMux::new(2, Arc::clone(&world));
        let submitted = spawn_dp_ep_continuous_batch_with_tracker(
            &mux,
            vec![inc_err, inc_ok],
            &ports,
            &world,
            &inflight,
            Some(&tracker),
        );
        assert_eq!(submitted, 2);
        for h in rank_handles {
            h.join().unwrap();
        }
        mux.finish();

        assert!(String::from_utf8(sink_err.bytes())
            .unwrap()
            .starts_with("HTTP/1.1 503"));
        assert!(String::from_utf8(sink_ok.bytes())
            .unwrap()
            .starts_with("HTTP/1.1 200"));
        assert!(
            !tracker.is_warm(hash_err),
            "relayed HTTP 503 error response must NOT mark session warm"
        );
        assert!(
            tracker.is_warm(hash_ok),
            "clean HTTP 200 response must mark session warm"
        );
    }

    #[test]
    fn dp_ep_relay_does_not_mark_warm_on_truncated_http_200_eof() {
        // #2234 rev=8679 Note [1]: clean upstream TCP EOF after HTTP 200 headers
        // mid-body (truncated Content-Length or SSE stream missing terminal commit
        // frame) must NOT mark the session warm, while a complete SSE stream does.
        let world = RankWorld::new(vec![0, 1, 2]).unwrap();
        world
            .install_parallelism(
                ember_core::ParallelismContract::dp_ep(
                    3,
                    ember_core::EpCodec::Mxfp8,
                    ember_core::EpCodec::Mxfp8,
                    ember_core::EpExpertLayout::Interleaved,
                    false,
                )
                .unwrap(),
            )
            .unwrap();
        world.init_dp_ep_router(4, 16_384);
        let inflight = Arc::new(InflightBudget::new());
        let tracker = Arc::new(WarmSessionTracker::with_capacity(64));

        let mut listeners = Vec::new();
        let mut ports = Vec::new();
        for _ in 0..3 {
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            ports.push(l.local_addr().unwrap().port());
            listeners.push(l);
        }
        let rank_handles: Vec<_> = listeners
            .into_iter()
            .map(|l| {
                std::thread::spawn(move || {
                    let (mut sock, _) = l.accept().unwrap();
                    let req = read_request(&mut sock).unwrap();
                    let sid = req
                        .headers
                        .iter()
                        .find(|(k, _)| k.eq_ignore_ascii_case("x-session-id"))
                        .map(|(_, v)| v.as_str())
                        .unwrap_or("");
                    let reply = match sid {
                        "trunc-cl" => {
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 50\r\nConnection: close\r\n\r\n{\"short\":1}"
                        }
                        "trunc-sse" => {
                            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: {\"delta\":\"cut\"}\n\n"
                        }
                        _ => {
                            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: {\"delta\":\"ok\"}\n\ndata: [DONE]\n\n"
                        }
                    };
                    sock.write_all(reply.as_bytes()).unwrap();
                    sock.flush().unwrap();
                })
            })
            .collect();

        let make_req = |sid: &str, stream: bool| {
            let sink = TestSink::default();
            let req = Request {
                method: "POST".into(),
                path: "/v1/chat/completions".into(),
                headers: vec![("X-Session-Id".into(), sid.into())],
                body: format!("{{\"messages\":[{{\"role\":\"user\",\"content\":\"{sid}\"}}]}}")
                    .into_bytes(),
                stream,
                body_affinity_hash: None,
                body_content_prefixes: None,
            };
            let hash = request_affinity_hash(&req).unwrap();
            let incoming = Incoming {
                stream: ClientStream::Sink(sink.clone()),
                request: req,
                head_at: Instant::now(),
                _lane: crate::serve::drain::Lane::untracked(),
                capture: None,
            };
            (incoming, sink, hash)
        };

        let (inc_cl, _sink_cl, hash_cl) = make_req("trunc-cl", false);
        let (inc_sse, _sink_sse, hash_sse) = make_req("trunc-sse", true);
        let (inc_ok, _sink_ok, hash_ok) = make_req("full-sse", true);
        let mux = DpEpRelayMux::new(3, Arc::clone(&world));
        let submitted = spawn_dp_ep_continuous_batch_with_tracker(
            &mux,
            vec![inc_cl, inc_sse, inc_ok],
            &ports,
            &world,
            &inflight,
            Some(&tracker),
        );
        assert_eq!(submitted, 3);
        for h in rank_handles {
            h.join().unwrap();
        }
        mux.finish();

        assert!(
            !tracker.is_warm(hash_cl),
            "truncated Content-Length 200 EOF must NOT mark session warm"
        );
        assert!(
            !tracker.is_warm(hash_sse),
            "truncated SSE 200 EOF without [DONE] must NOT mark session warm"
        );
        assert!(
            tracker.is_warm(hash_ok),
            "complete SSE 200 stream with [DONE] must mark session warm"
        );
    }

    #[test]
    fn dp_ep_continuous_proxy_coalesces_post_wave1_idle_burst_and_fast_joins_active_epoch() {
        #[derive(Clone, Debug)]
        struct RecordedHit {
            rank: usize,
            wave_id: u64,
            join_epoch: Option<u64>,
            arrived_at: Instant,
        }

        static PENDING: AtomicUsize = AtomicUsize::new(0);
        static DRAIN: crate::serve::drain::Drain = crate::serve::drain::Drain::new(&PENDING);
        let world = RankWorld::new(vec![0, 1, 2, 3]).unwrap();
        world.use_drain(&DRAIN);
        world.install_parallelism(dp4_contract()).unwrap();

        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let hold_gate = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let recorded = Arc::new(Mutex::new(Vec::<RecordedHit>::new()));
        let barriers = Arc::new(AtomicUsize::new(0));
        let mut ports = Vec::new();
        let mut handles = Vec::new();

        for rank in 0..4 {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock rank");
            listener.set_nonblocking(true).expect("nonblocking");
            let port = listener.local_addr().unwrap().port();
            let stop_r = Arc::clone(&stop);
            let hold_r = Arc::clone(&hold_gate);
            let rec_r = Arc::clone(&recorded);
            let bar_r = Arc::clone(&barriers);
            handles.push(std::thread::spawn(move || {
                while !stop_r.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            let _ = stream.set_nonblocking(false);
                            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                            let Ok(req) = read_request(&mut stream) else {
                                continue;
                            };
                            if req.path == crate::serve::dp_ep_wave::DP_EP_BARRIER_PATH {
                                bar_r.fetch_add(1, Ordering::SeqCst);
                                let resp = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}";
                                let _ = stream.write_all(resp.as_bytes());
                                continue;
                            }
                            let wave_id = req
                                .headers
                                .iter()
                                .find(|(k, _)| k.eq_ignore_ascii_case(WAVE_ID_HEADER))
                                .and_then(|(_, v)| v.parse::<u64>().ok())
                                .expect("wave id header");
                            let join_epoch = req
                                .headers
                                .iter()
                                .find(|(k, _)| {
                                    k.eq_ignore_ascii_case(crate::serve::dp_ep_wave::DP_EP_JOIN_HEADER)
                                })
                                .and_then(|(_, v)| v.parse::<u64>().ok());
                            rec_r.lock().unwrap().push(RecordedHit {
                                rank,
                                wave_id,
                                join_epoch,
                                arrived_at: Instant::now(),
                            });
                            while hold_r.load(Ordering::SeqCst) && !stop_r.load(Ordering::Relaxed) {
                                std::thread::sleep(Duration::from_millis(1));
                            }
                            let body = format!("{{\"rank\":{rank}}}");
                            let resp = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                                body.len()
                            );
                            let _ = stream.write_all(resp.as_bytes());
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(1));
                        }
                        Err(_) => break,
                    }
                }
            }));
            ports.push(port);
        }

        let public_listener = TcpListener::bind("127.0.0.1:0").expect("bind public");
        let public_port = public_listener.local_addr().unwrap().port();
        let proxy_world = Arc::clone(&world);
        // Generous quiet gap so Wave 2's staggered C4 burst and Wave 3's
        // zero-gather active-epoch join do not flake under CI scheduler stalls.
        let quiet_gap = Duration::from_millis(200);
        let gather = GatherPolicy {
            settle: Duration::from_millis(200),
            mode: SettleMode::Adaptive,
            quiet_gap,
            cap: Duration::from_millis(1_000),
        };
        let proxy = std::thread::spawn(move || {
            run_dp_ep(
                public_listener,
                ports,
                proxy_world,
                8,
                32,
                gather,
                crate::continuous::AdmissionMode::Continuous,
            )
        });

        // Wave 1: hold active long enough for the collector to loop back and park in
        // `io.recv()` while `dp_ep_epoch_active()` is still `true`.
        let w1_client = std::thread::spawn(move || {
            http_post(
                public_port,
                "/v1/chat/completions",
                r#"{"model":"dsv41","messages":[{"role":"user","content":"wave1-warm"}]}"#,
            )
        });
        let deadline = Instant::now() + Duration::from_secs(5);
        while recorded.lock().unwrap().is_empty() {
            assert!(Instant::now() < deadline, "wave 1 never reached rank");
            std::thread::sleep(Duration::from_millis(2));
        }
        let w1_id = recorded.lock().unwrap()[0].wave_id;
        std::thread::sleep(Duration::from_millis(15));
        assert!(world.dp_ep_epoch_active(), "wave 1 must still be active");

        // Complete Wave 1 and drain the epoch back to idle while collector stays parked.
        hold_gate.store(false, Ordering::SeqCst);
        let w1_resp = w1_client.join().expect("wave 1 response");
        assert!(w1_resp.starts_with("HTTP/1.1 200 OK"), "{w1_resp}");
        while barriers.load(Ordering::SeqCst) < 3 {
            assert!(Instant::now() < deadline, "wave 1 barriers never settled");
            std::thread::sleep(Duration::from_millis(2));
        }
        world.dp_ep_clear_epoch(w1_id);
        world.wait_for_dp_ep_leases_to_drain();
        assert!(
            !world.dp_ep_epoch_active(),
            "epoch must be idle before wave 2"
        );
        recorded.lock().unwrap().clear();
        barriers.store(0, Ordering::SeqCst);

        // Wave 2: staggered C4 burst from idle (4 distinct sessions, 10 ms apart < 200 ms gap).
        // Pre-fix code stayed stuck on `zero_gather`, splitting this into 1 StartWave (+3
        // barriers) and 3 JoinEpoch requests.
        let mut w2_clients = Vec::new();
        for i in 0..4 {
            if i > 0 {
                std::thread::sleep(Duration::from_millis(10));
            }
            w2_clients.push(std::thread::spawn(move || {
                let body = format!(
                    "{{\"model\":\"dsv41\",\"messages\":[{{\"role\":\"user\",\"content\":\"burst-session-{i}\"}}]}}"
                );
                http_post(public_port, "/v1/chat/completions", &body)
            }));
        }
        for c in w2_clients {
            let r = c.join().expect("wave 2 response");
            assert!(r.starts_with("HTTP/1.1 200 OK"), "{r}");
        }
        let w2_hits = recorded.lock().unwrap().clone();
        assert_eq!(w2_hits.len(), 4, "all 4 C4 requests must reach ranks");
        let w2_id = w2_hits[0].wave_id;
        assert!(
            w2_hits
                .iter()
                .all(|h| h.wave_id == w2_id && h.join_epoch.is_none()),
            "post-wave-1 idle C4 burst must coalesce into one StartWave, got {w2_hits:?}"
        );
        let mut w2_ranks: Vec<usize> = w2_hits.iter().map(|h| h.rank).collect();
        w2_ranks.sort_unstable();
        assert_eq!(
            w2_ranks,
            vec![0, 1, 2, 3],
            "C4 burst must cover all 4 ranks"
        );
        assert_eq!(
            barriers.load(Ordering::SeqCst),
            0,
            "full 4-rank StartWave must emit zero idle barriers"
        );
        world.dp_ep_clear_epoch(w2_id);
        world.wait_for_dp_ep_leases_to_drain();
        recorded.lock().unwrap().clear();

        // Wave 3: hold one request active, then send a mid-epoch join and verify it bypasses
        // `quiet_gap` (dispatched immediately with `X-Ember-Dp-Ep-Join`).
        hold_gate.store(true, Ordering::SeqCst);
        let w3_first = std::thread::spawn(move || {
            http_post(
                public_port,
                "/v1/chat/completions",
                r#"{"model":"dsv41","messages":[{"role":"user","content":"w3-active"}]}"#,
            )
        });
        while recorded.lock().unwrap().is_empty() {
            assert!(Instant::now() < deadline, "wave 3 first never reached rank");
            std::thread::sleep(Duration::from_millis(2));
        }
        let w3_id = recorded.lock().unwrap()[0].wave_id;
        let join_sent = Instant::now();
        let w3_join = std::thread::spawn(move || {
            http_post(
                public_port,
                "/v1/chat/completions",
                r#"{"model":"dsv41","messages":[{"role":"user","content":"w3-joiner"}]}"#,
            )
        });
        while recorded.lock().unwrap().len() < 2 {
            assert!(Instant::now() < deadline, "wave 3 join never reached rank");
            std::thread::sleep(Duration::from_millis(1));
        }
        let join_hit = recorded.lock().unwrap()[1].clone();
        assert_eq!(join_hit.join_epoch, Some(w3_id));
        let join_latency = join_hit.arrived_at.saturating_duration_since(join_sent);
        assert!(
            join_latency < quiet_gap,
            "active-epoch join waited {join_latency:?} (should bypass {quiet_gap:?} idle gather)"
        );

        hold_gate.store(false, Ordering::SeqCst);
        assert!(w3_first.join().unwrap().starts_with("HTTP/1.1 200 OK"));
        assert!(w3_join.join().unwrap().starts_with("HTTP/1.1 200 OK"));
        world.dp_ep_clear_epoch(w3_id);

        world.abort(0, "test complete");
        let _ = proxy.join();
        stop.store(true, Ordering::Relaxed);
        for h in handles {
            let _ = h.join();
        }
    }

    #[test]
    fn assign_dp_ep_wave_skips_disconnected_client_without_claiming_router_slot() {
        let world = RankWorld::new(vec![0, 1, 2, 3]).unwrap();
        world.install_parallelism(dp4_contract()).unwrap();
        world.init_dp_ep_router(8, 16_384);

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();
        drop(client);
        let deadline = Instant::now() + Duration::from_secs(2);
        while !super::wave::peer_closed(&server) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(super::wave::peer_closed(&server));

        let incoming = Incoming {
            stream: ClientStream::tcp(server, false),
            request: Request {
                method: "POST".into(),
                path: "/v1/chat/completions".into(),
                headers: Vec::new(),
                body: br#"{"messages":[{"role":"user","content":"gone"}]}"#.to_vec(),
                stream: true,
                body_affinity_hash: None,
                body_content_prefixes: None,
            },
            head_at: Instant::now(),
            _lane: crate::serve::drain::Lane::untracked(),
            capture: None,
        };

        let mut received = 0usize;
        assign_dp_ep_wave(vec![incoming], &world, |_, _| {
            received += 1;
        });
        assert_eq!(
            received, 0,
            "disconnected client must be dropped before rank assignment"
        );
        let snap = world.dp_ep_router_snapshot().unwrap();
        assert_eq!(snap.stats.total_assignments, 0);
        assert_eq!(snap.active_lanes, vec![0, 0, 0, 0]);
    }

    #[test]
    fn relay_signals_rank_fin_on_silent_client_disconnect_and_holds_lease_until_rank_eof() {
        let world = RankWorld::new(vec![0, 1, 2, 3]).unwrap();
        world.install_parallelism(dp4_contract()).unwrap();
        world.init_dp_ep_router(8, 16_384);
        let _ = world.dp_ep_start_or_join_batch(&[0], || 77);
        let inflight = Arc::new(InflightBudget::new());

        let pub_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client_tcp = TcpStream::connect(pub_listener.local_addr().unwrap()).unwrap();
        let (pub_server, _) = pub_listener.accept().unwrap();

        let incoming = Incoming {
            stream: ClientStream::tcp(pub_server, false),
            request: Request {
                method: "POST".into(),
                path: "/v1/chat/completions".into(),
                headers: Vec::new(),
                body: br#"{"messages":[{"role":"user","content":"silent prefill"}],"stream":true}"#
                    .to_vec(),
                stream: true,
                body_affinity_hash: None,
                body_content_prefixes: None,
            },
            head_at: Instant::now(),
            _lane: crate::serve::drain::Lane::untracked(),
            capture: None,
        };

        let rank_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let ports = [rank_listener.local_addr().unwrap().port(); 4];

        let mux = DpEpRelayMux::new(ports.len(), Arc::clone(&world));
        let submitted =
            spawn_dp_ep_continuous_batch(&mux, vec![incoming], &ports, &world, &inflight);
        assert_eq!(submitted, 1);

        let (mut rank_sock, _) = rank_listener.accept().unwrap();
        rank_sock
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let req = read_request(&mut rank_sock).unwrap();
        assert!(req.stream);
        assert!(!crate::serve::peer_closed(&rank_sock));
        assert_eq!(inflight.load(), 1);

        // Disconnect the public client while the rank has written zero
        // response bytes (simulating silent prefill or buffered decode).
        drop(client_tcp);

        let deadline = Instant::now() + Duration::from_secs(2);
        while !crate::serve::peer_closed(&rank_sock) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(
            crate::serve::peer_closed(&rank_sock),
            "proxy relay must immediately half-close upstream on client disconnect"
        );
        // Lease and inflight budget stay held until the rank retires the
        // lane and closes its socket.
        assert_eq!(inflight.load(), 1);
        assert_eq!(
            world.dp_ep_router_snapshot().unwrap().active_lanes,
            vec![1, 0, 0, 0]
        );

        // Rank retires the lane and closes its socket -> relay exits and
        // releases lease/inflight/pending_join cleanly.
        drop(rank_sock);
        mux.finish();

        assert_eq!(inflight.load(), 0);
        assert_eq!(world.dp_ep_pending_joins_for(0), 0);
        assert_eq!(
            world.dp_ep_router_snapshot().unwrap().active_lanes,
            vec![0, 0, 0, 0]
        );
        assert!(world.abort_reason().is_none());
    }

    #[test]
    fn relay_records_complete_when_client_closes_after_done_before_rank_eof() {
        let temp = std::env::temp_dir().join(format!(
            "ember-dp-ep-done-close-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&temp).unwrap();
        let journal = Arc::new(crate::serve::journal::Journal::open_in(&temp).unwrap());

        let world = RankWorld::new(vec![0, 1, 2, 3]).unwrap();
        world.install_parallelism(dp4_contract()).unwrap();
        world.init_dp_ep_router(8, 16_384);
        let _ = world.dp_ep_start_or_join_batch(&[0], || 78);
        let inflight = Arc::new(InflightBudget::new());

        let pub_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client_tcp = TcpStream::connect(pub_listener.local_addr().unwrap()).unwrap();
        client_tcp
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let (pub_server, _) = pub_listener.accept().unwrap();

        let incoming = Incoming {
            stream: ClientStream::tcp(pub_server, true),
            request: Request {
                method: "POST".into(),
                path: "/v1/chat/completions".into(),
                headers: Vec::new(),
                body:
                    br#"{"messages":[{"role":"user","content":"done then close"}],"stream":true}"#
                        .to_vec(),
                stream: true,
                body_affinity_hash: None,
                body_content_prefixes: None,
            },
            head_at: Instant::now(),
            _lane: crate::serve::drain::Lane::untracked(),
            capture: Some(super::client_capture::IncomingCapture::new(
                Arc::clone(&journal),
                true,
                "/v1/chat/completions",
            )),
        };

        let rank_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let ports = [rank_listener.local_addr().unwrap().port(); 4];
        let done_payload = concat!(
            "HTTP/1.1 200 OK\r\n",
            "Content-Type: text/event-stream\r\n",
            "Connection: close\r\n\r\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n",
            "data: [DONE]\n\n"
        );

        let mux = DpEpRelayMux::new(ports.len(), Arc::clone(&world));
        let submitted =
            spawn_dp_ep_continuous_batch(&mux, vec![incoming], &ports, &world, &inflight);
        assert_eq!(submitted, 1);
        let (mut rank_sock, _) = rank_listener.accept().unwrap();
        rank_sock
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let _ = read_request(&mut rank_sock).unwrap();

        // Rank writes the full SSE stream including [DONE] but keeps the
        // rank socket open (simulating post-reply publish_lane_reply work).
        rank_sock.write_all(done_payload.as_bytes()).unwrap();
        rank_sock.flush().unwrap();

        let mut received = vec![0u8; done_payload.len()];
        client_tcp.read_exact(&mut received).unwrap();
        assert_eq!(received, done_payload.as_bytes());

        // Client immediately closes after reading [DONE], before rank EOF.
        drop(client_tcp);
        let deadline = Instant::now() + Duration::from_secs(2);
        while !crate::serve::peer_closed(&rank_sock) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(crate::serve::peer_closed(&rank_sock));

        // Rank closes cleanly with no further bytes.
        drop(rank_sock);
        mux.finish();

        drop(journal);
        let mut events: Vec<serde_json::Value> = Vec::new();
        for entry in std::fs::read_dir(temp.join("ember-request-records")).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().and_then(|e| e.to_str()) == Some("jsonl") {
                for line in std::fs::read_to_string(&path).unwrap().lines() {
                    if !line.trim().is_empty() {
                        events.push(serde_json::from_str(line).unwrap());
                    }
                }
            }
        }
        std::fs::remove_dir_all(&temp).ok();
        let body_event = events
            .iter()
            .find(|e| e["kind"] == "body")
            .expect("captured body record");
        assert_eq!(body_event["data"]["body_bytes"], 72);
        assert_eq!(
            body_event["data"]["body"],
            r#"{"messages":[{"role":"user","content":"done then close"}],"stream":true}"#
        );
        let reply = events
            .iter()
            .find(|e| e["kind"] == "reply")
            .expect("captured reply record");
        assert_eq!(reply["data"]["end"], "complete");
        assert_eq!(reply["data"]["complete"], true);
    }

    #[test]
    fn dp_ep_continuous_proxy_prioritizes_returning_warm_turns_and_prunes_dead_clients_under_saturation(
    ) {
        static PENDING: AtomicUsize = AtomicUsize::new(0);
        static DRAIN: crate::serve::drain::Drain = crate::serve::drain::Drain::new(&PENDING);
        let world = RankWorld::new(vec![0, 1, 2, 3]).unwrap();
        world.use_drain(&DRAIN);
        world.drain().set_world_front();
        world.install_parallelism(dp4_contract()).unwrap();

        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let hold_phase_a = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let hold_phase_b = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let recorded = Arc::new(Mutex::new(Vec::<String>::new()));
        let mut ports = Vec::new();
        let mut handles = Vec::new();

        for rank in 0..4 {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock rank");
            listener.set_nonblocking(true).expect("nonblocking");
            let port = listener.local_addr().unwrap().port();
            let stop_r = Arc::clone(&stop);
            let hold_a = Arc::clone(&hold_phase_a);
            let hold_b = Arc::clone(&hold_phase_b);
            let rec_r = Arc::clone(&recorded);
            handles.push(std::thread::spawn(move || {
                while !stop_r.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            let _ = stream.set_nonblocking(false);
                            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                            let Ok(req) = read_request(&mut stream) else {
                                continue;
                            };
                            if req.path == crate::serve::dp_ep_wave::DP_EP_BARRIER_PATH {
                                let resp =
                                    "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}";
                                let _ = stream.write_all(resp.as_bytes());
                                continue;
                            }
                            let session = req
                                .headers
                                .iter()
                                .find(|(k, _)| k.eq_ignore_ascii_case("x-session-id"))
                                .map(|(_, v)| v.clone())
                                .unwrap_or_default();
                            rec_r.lock().unwrap().push(session.clone());
                            // `hold-0` and `hold-1` release at Phase A; `hold-2`, `hold-3`,
                            // and any wave admitted into the first 2 freed slots hold until Phase B
                            // so `inflight` stays pinned at 4 until we assert the exact 2 winners.
                            if matches!(session.as_str(), "hold-0" | "hold-1") {
                                while hold_a.load(Ordering::SeqCst)
                                    && !stop_r.load(Ordering::Relaxed)
                                {
                                    std::thread::sleep(Duration::from_millis(1));
                                }
                            } else if hold_b.load(Ordering::SeqCst) {
                                while hold_b.load(Ordering::SeqCst)
                                    && !stop_r.load(Ordering::Relaxed)
                                {
                                    std::thread::sleep(Duration::from_millis(1));
                                }
                            }
                            let body = format!("{{\"rank\":{rank},\"session\":\"{session}\"}}");
                            let resp = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                                body.len()
                            );
                            let _ = stream.write_all(resp.as_bytes());
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(1));
                        }
                        Err(_) => break,
                    }
                }
            }));
            ports.push(port);
        }

        let public_listener = TcpListener::bind("127.0.0.1:0").expect("bind public");
        let public_port = public_listener.local_addr().unwrap().port();
        let proxy_world = Arc::clone(&world);
        let gather = GatherPolicy {
            settle: Duration::ZERO,
            mode: SettleMode::Adaptive,
            quiet_gap: Duration::ZERO,
            cap: Duration::ZERO,
        };
        // `max_batch = 1` across 4 ranks -> `fleet_capacity = 4`, `max_queue = 5`.
        let proxy = std::thread::spawn(move || {
            run_dp_ep(
                public_listener,
                ports,
                proxy_world,
                1,
                5,
                gather,
                crate::continuous::AdmissionMode::Continuous,
            )
        });

        let post_session = |port: u16, session: &str| -> String {
            let body = format!(
                "{{\"model\":\"dsv41\",\"messages\":[{{\"role\":\"user\",\"content\":\"{session}\"}}]}}"
            );
            let req = format!(
                "POST /v1/chat/completions HTTP/1.1\r\n\
                 Host: 127.0.0.1:{port}\r\n\
                 Content-Type: application/json\r\n\
                 X-Session-Id: {session}\r\n\
                 Content-Length: {}\r\n\
                 Connection: close\r\n\r\n{body}",
                body.len()
            );
            let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect proxy");
            stream
                .set_read_timeout(Some(Duration::from_secs(10)))
                .unwrap();
            stream.write_all(req.as_bytes()).unwrap();
            let mut resp = String::new();
            let _ = stream.read_to_string(&mut resp);
            resp
        };

        let deadline = Instant::now() + Duration::from_secs(10);

        // Phase 1: Complete Turn 0 for `warm-0` and `warm-1` so `WarmSessionTracker`
        // records both sessions before TCP FIN.
        for s in ["warm-0", "warm-1"] {
            let resp = post_session(public_port, s);
            assert!(resp.starts_with("HTTP/1.1 200 OK"), "{s}: {resp}");
        }
        world.wait_for_dp_ep_leases_to_drain();
        while world.drain().active_requests() != 0 {
            assert!(Instant::now() < deadline, "phase 1 drain stalled");
            std::thread::sleep(Duration::from_millis(2));
        }
        recorded.lock().unwrap().clear();

        // Phase 2: Saturate all 4 fleet slots (`inflight == fleet_capacity == 4`).
        hold_phase_a.store(true, Ordering::SeqCst);
        hold_phase_b.store(true, Ordering::SeqCst);
        let mut hold_clients = Vec::new();
        for i in 0..4 {
            hold_clients.push(std::thread::spawn(move || {
                post_session(public_port, &format!("hold-{i}"))
            }));
        }
        while recorded.lock().unwrap().len() < 4 {
            assert!(Instant::now() < deadline, "phase 2 saturation stalled");
            std::thread::sleep(Duration::from_millis(2));
        }
        // Ensure all 4 active slots are accounted in drain before queueing excess.
        while world.drain().active_requests() < 4 {
            assert!(Instant::now() < deadline, "phase 2 drain count stalled");
            std::thread::sleep(Duration::from_millis(2));
        }
        recorded.lock().unwrap().clear();

        // Phase 3: Enqueue 2 clients (`dead-0`, `dead-1`) that disconnect while
        // queued, plus 3 cold arrivals and 2 returning warm continuations (7 total
        // into `max_queue = 5` — succeeds ONLY because dead clients are pruned!).
        let mut dead_sockets = Vec::new();
        for i in 0..2 {
            let session = format!("dead-{i}");
            let body = format!(
                "{{\"model\":\"dsv41\",\"messages\":[{{\"role\":\"user\",\"content\":\"{session}\"}}]}}"
            );
            let req = format!(
                "POST /v1/chat/completions HTTP/1.1\r\n\
                 Host: 127.0.0.1:{public_port}\r\n\
                 Content-Type: application/json\r\n\
                 X-Session-Id: {session}\r\n\
                 Content-Length: {}\r\n\
                 Connection: close\r\n\r\n{body}",
                body.len()
            );
            let mut sock = TcpStream::connect(("127.0.0.1", public_port)).unwrap();
            sock.write_all(req.as_bytes()).unwrap();
            dead_sockets.push(sock);
        }
        while world.drain().active_requests() < 6 {
            assert!(Instant::now() < deadline, "dead sockets never enqueued");
            std::thread::sleep(Duration::from_millis(2));
        }
        // Disconnect both dead clients and verify `run_dp_ep` reaps them while saturated.
        drop(dead_sockets);
        while world.drain().active_requests() > 4 {
            assert!(
                Instant::now() < deadline,
                "saturated proxy must prune closed clients (active={})",
                world.drain().active_requests()
            );
            std::thread::sleep(Duration::from_millis(2));
        }

        // Enqueue 3 cold Turn-0 arrivals strictly BEFORE 2 returning warm continuations.
        let mut queued_clients = Vec::new();
        for (idx, session) in ["cold-0", "cold-1", "cold-2", "warm-0", "warm-1"]
            .into_iter()
            .enumerate()
        {
            let target = 5 + idx as u64;
            let s = session.to_string();
            queued_clients.push((
                s.clone(),
                std::thread::spawn(move || post_session(public_port, &s)),
            ));
            while world.drain().active_requests() < target {
                assert!(
                    Instant::now() < deadline,
                    "session {session} never enqueued"
                );
                std::thread::sleep(Duration::from_millis(2));
            }
        }

        // Phase 4a: Release ONLY `hold-0` and `hold-1` (2 slots open while `hold-2`/`hold-3`
        // and any newly admitted turns stay held on `hold_phase_b`), deterministically pinning
        // `inflight == 4` after exactly 2 admissions.
        hold_phase_a.store(false, Ordering::SeqCst);
        while recorded.lock().unwrap().len() < 2 {
            assert!(Instant::now() < deadline, "phase 4a warm dispatch stalled");
            std::thread::sleep(Duration::from_millis(2));
        }
        let first_two_vec = recorded.lock().unwrap().clone();
        assert_eq!(
            first_two_vec.len(),
            2,
            "exactly 2 slots must admit while hold_phase_b pins remaining slots: {first_two_vec:?}"
        );
        let first_two: std::collections::HashSet<&str> =
            first_two_vec.iter().map(String::as_str).collect();
        assert!(
            first_two.contains("warm-0") && first_two.contains("warm-1"),
            "expected warm-0 and warm-1 prioritized into first 2 freed slots, got {first_two_vec:?}"
        );

        // Phase 4b: Release remaining held turns and verify every queued cold turn completes 200 OK.
        hold_phase_b.store(false, Ordering::SeqCst);
        for h in hold_clients {
            let r = h.join().unwrap();
            assert!(r.starts_with("HTTP/1.1 200 OK"), "hold: {r}");
        }
        for (session, h) in queued_clients {
            let r = h.join().unwrap();
            assert!(r.starts_with("HTTP/1.1 200 OK"), "{session}: {r}");
        }

        let dispatched = recorded.lock().unwrap().clone();
        assert_eq!(dispatched.len(), 5, "all 5 live queued requests must run");
        assert!(
            !dispatched.iter().any(|s| s.starts_with("dead-")),
            "dead clients must never reach ranks: {dispatched:?}"
        );

        world.abort(0, "test complete");
        let _ = proxy.join();
        stop.store(true, Ordering::Relaxed);
        for h in handles {
            let _ = h.join();
        }
    }

    #[test]
    fn format_non_200_barrier_response_surfaces_json_error_and_stays_single_line() {
        let body = serde_json::json!({
            "error": {
                "message": "Engram prefetch did not finish within 10s",
                "type": "rank_world_error",
                "code": "dp_ep_wave_failed",
            }
        })
        .to_string();
        let wire = format!(
            "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\n\
             Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let formatted = format_non_200_barrier_response(wire.as_bytes());
        assert!(
            !formatted.contains('\r') && !formatted.contains('\n'),
            "diagnostic must be single-line: {formatted:?}"
        );
        assert_eq!(
            formatted,
            "non-200 barrier response: HTTP/1.1 503 Service Unavailable \
             (dp_ep_wave_failed: Engram prefetch did not finish within 10s)"
        );

        let plain = b"HTTP/1.1 503 Service Unavailable\r\nContent-Type: text/plain\r\n\r\nbusy";
        assert_eq!(
            format_non_200_barrier_response(plain),
            "non-200 barrier response: HTTP/1.1 503 Service Unavailable"
        );
    }

    #[test]
    fn explicit_session_header_hash_isolates_cache_salt_and_preserves_unsalted_identity() {
        let mk = |headers: Vec<(&str, &str)>, body: &[u8]| Request {
            method: "POST".to_string(),
            path: "/v1/chat/completions".to_string(),
            headers: headers
                .into_iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect(),
            body: body.to_vec(),
            stream: false,
            body_affinity_hash: None,
            body_content_prefixes: None,
        };
        let unsalted_body = br#"{"messages":[{"role":"user","content":"hi"}]}"#;
        let salt_a_body =
            br#"{"cache_salt":"tenant-a","messages":[{"role":"user","content":"hi"}]}"#;
        let salt_b_body =
            br#"{"cache_salt":"tenant-b","messages":[{"role":"user","content":"hi"}]}"#;

        let req_unsalted = mk(vec![("X-Session-Id", "sess-1")], unsalted_body);
        let req_a_body = mk(vec![("X-Session-Id", "sess-1")], salt_a_body);
        let req_a_hdr = mk(
            vec![
                ("X-Session-Id", "sess-1"),
                ("X-Ember-Cache-Salt", "tenant-a"),
            ],
            unsalted_body,
        );
        let req_b_body = mk(vec![("X-Session-Id", "sess-1")], salt_b_body);

        let h_u = explicit_session_header_hash(&req_unsalted).expect("unsalted session hash");
        let h_a_body = explicit_session_header_hash(&req_a_body).expect("salt A body hash");
        let h_a_hdr = explicit_session_header_hash(&req_a_hdr).expect("salt A header hash");
        let h_b = explicit_session_header_hash(&req_b_body).expect("salt B hash");

        assert_eq!(
            h_a_body, h_a_hdr,
            "single-source header and body salt match"
        );
        assert_ne!(h_u, h_a_body, "salted session must isolate from unsalted");
        assert_ne!(
            h_a_body, h_b,
            "distinct salts must isolate identical X-Session-Id"
        );

        // Native DeepSeek Harness (`dsh`) header matches `X-Session-Id`, keeps
        // salt isolation, and yields precedence to `X-Agent-Replay-Session` /
        // `X-Session-Id` regardless of header order.
        let req_dsh = mk(
            vec![("x-deepseek-harness-session-id", "sess-1")],
            unsalted_body,
        );
        let req_dsh_salted = mk(
            vec![("X-DeepSeek-Harness-Session-Id", "sess-1")],
            salt_a_body,
        );
        let req_dsh_blank = mk(
            vec![("x-deepseek-harness-session-id", "   ")],
            unsalted_body,
        );
        let req_override = mk(
            vec![
                ("x-deepseek-harness-session-id", "dsh-inner"),
                ("X-Agent-Replay-Session", "sess-1"),
            ],
            unsalted_body,
        );
        assert_eq!(
            explicit_session_header_hash(&req_dsh),
            Some(h_u),
            "x-deepseek-harness-session-id must match X-Session-Id hash"
        );
        assert_eq!(
            explicit_session_header_hash(&req_dsh_salted),
            Some(h_a_body),
            "x-deepseek-harness-session-id must respect body/header cache_salt"
        );
        assert_eq!(
            explicit_session_header_hash(&req_dsh_blank),
            None,
            "whitespace-only x-deepseek-harness-session-id must be ignored"
        );
        assert_eq!(
            explicit_session_header_hash(&req_override),
            Some(h_u),
            "X-Agent-Replay-Session must override x-deepseek-harness-session-id"
        );
    }

    #[test]
    fn explicit_session_header_hash_uses_cached_body_salt_without_rescanning_body() {
        let parse_wire = |headers: &[(&str, &str)], body: &[u8]| -> Request {
            let mut raw = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n",
                body.len()
            )
            .into_bytes();
            for &(k, v) in headers {
                raw.extend_from_slice(format!("{k}: {v}\r\n").as_bytes());
            }
            raw.extend_from_slice(b"\r\n");
            raw.extend_from_slice(body);
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let writer = std::thread::spawn(move || {
                let mut client = TcpStream::connect(addr).unwrap();
                client.write_all(&raw).unwrap();
                client.shutdown(std::net::Shutdown::Write).unwrap();
            });
            let (mut server, _) = listener.accept().unwrap();
            let req = read_request(&mut server).unwrap();
            writer.join().unwrap();
            req
        };

        let cases: &[(&[(&str, &str)], &[u8])] = &[
            (
                &[("X-Session-Id", "sess-1")],
                br#"{"messages":[{"role":"user","content":"hello"}]}"#,
            ),
            (
                &[("X-Agent-Replay-Session", "replay-7")],
                br#"{"cache_salt":"tenant-body","messages":[{"role":"user","content":"hello"}]}"#,
            ),
            (
                &[
                    ("X-Session-Id", "sess-1"),
                    ("X-Ember-Cache-Salt", "tenant-hdr"),
                ],
                br#"{"messages":[{"role":"user","content":"hello"}]}"#,
            ),
            (
                &[
                    ("X-Session-Id", "sess-1"),
                    ("X-Ember-Cache-Salt", "tenant-hdr"),
                ],
                br#"{"cache_salt":"tenant-body","messages":[{"role":"user","content":"hello"}]}"#,
            ),
            (&[("X-Session-Id", "sess-1")], b"not-valid-json"),
        ];

        for &(hdrs, body) in cases {
            let mut scanned = parse_wire(hdrs, body);
            assert!(
                scanned.body_content_prefixes.is_some(),
                "read_request must populate cached body_content_prefixes"
            );
            let unscanned = Request {
                method: scanned.method.clone(),
                path: scanned.path.clone(),
                headers: scanned.headers.clone(),
                body: scanned.body.clone(),
                stream: scanned.stream,
                body_affinity_hash: None,
                body_content_prefixes: None,
            };
            let h_cached = explicit_session_header_hash(&scanned).expect("cached hash");
            let h_uncached = explicit_session_header_hash(&unscanned).expect("uncached hash");
            assert_eq!(h_cached, h_uncached, "cached salt must match uncached scan");

            // Mutating `body` while preserving `body_content_prefixes` proves
            // `explicit_session_header_hash` does not re-scan `request.body`.
            scanned.body = br#"{"cache_salt":"tampered-would-change-hash"}"#.to_vec();
            assert_eq!(
                explicit_session_header_hash(&scanned),
                Some(h_cached),
                "scanned request must reuse cached body_cache_salt without re-scanning body"
            );

            // Adding a header salt after scan still combines accurately with the cached body salt.
            let mut after_hdr = scanned;
            let mut unscanned_after_hdr = unscanned;
            after_hdr
                .headers
                .push(("X-Ember-Cache-Salt".into(), "late-hdr".into()));
            unscanned_after_hdr
                .headers
                .push(("X-Ember-Cache-Salt".into(), "late-hdr".into()));
            // Note: request_header_cache_salt reads the first X-Ember-Cache-Salt header.
            assert_eq!(
                explicit_session_header_hash(&after_hdr),
                explicit_session_header_hash(&unscanned_after_hdr)
            );
        }

        // Gzip-compressed body with JSON `cache_salt`: `prepare_rank_request`
        // refreshes `body_content_prefixes.body_cache_salt` from the decoded JSON.
        use flate2::write::GzEncoder;
        use flate2::Compression;
        let plain =
            br#"{"cache_salt":"gz-tenant","messages":[{"role":"user","content":"compressed"}]}"#;
        let mut gz = GzEncoder::new(Vec::new(), Compression::fast());
        gz.write_all(plain).unwrap();
        let compressed = gz.finish().unwrap();

        let mut req = parse_wire(
            &[("X-Session-Id", "sess-gz"), ("Content-Encoding", "gzip")],
            &compressed,
        );
        let world =
            crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1], Duration::from_secs(5))
                .unwrap();
        world.install_request_auth(None);
        prepare_rank_request(&mut req, &world, None).unwrap();
        let expected_plain = parse_wire(&[("X-Session-Id", "sess-gz")], plain);
        assert_eq!(
            explicit_session_header_hash(&req),
            explicit_session_header_hash(&expected_plain),
            "decompressed request must cache decoded JSON body_cache_salt"
        );
        req.body = br#"{"cache_salt":"other"}"#.to_vec();
        assert_eq!(
            explicit_session_header_hash(&req),
            explicit_session_header_hash(&expected_plain),
            "decompressed request must not re-scan body after prepare_rank_request"
        );
    }

    #[test]
    fn progressive_warm_mark_keys_isolate_few_shot_templates_and_cover_long_histories() {
        let scan_req = |headers: Vec<(&str, &str)>, body: &str| -> Request {
            let hdrs: Vec<(String, String)> = headers
                .into_iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect();
            let mut req = Request {
                method: "POST".to_string(),
                path: "/v1/chat/completions".to_string(),
                headers: hdrs,
                body: body.as_bytes().to_vec(),
                stream: false,
                body_affinity_hash: None,
                body_content_prefixes: None,
            };
            let h_salt = request_header_cache_salt(&req);
            let (summary, body_cache_salt) =
                super::json_scan::scan_request_json_with_header_and_body_salt(&req.body, h_salt);
            super::wire::apply_request_json_scan(&mut req, summary, body_cache_salt);
            req
        };

        // 1. Few-shot coding agent (shared system + shared example user/assistant turn).
        let turn0_a = scan_req(
            vec![],
            r#"{"messages":[{"role":"system","content":"You are Aider."},{"role":"user","content":"Example edit"},{"role":"assistant","content":"Example diff"},{"role":"user","content":"Fix cache bug A"}]}"#,
        );
        let turn1_a = scan_req(
            vec![],
            r#"{"messages":[{"role":"system","content":"You are Aider."},{"role":"user","content":"Example edit"},{"role":"assistant","content":"Example diff"},{"role":"user","content":"Fix cache bug A"},{"role":"assistant","content":"Patching A."},{"role":"user","content":"Add tests for A"}]}"#,
        );
        let cold_b = scan_req(
            vec![],
            r#"{"messages":[{"role":"system","content":"You are Aider."},{"role":"user","content":"Example edit"},{"role":"assistant","content":"Example diff"},{"role":"user","content":"Implement feature B"}]}"#,
        );
        assert_eq!(
            request_affinity_hash(&turn0_a),
            request_affinity_hash(&cold_b),
            "legacy affinity_hash collides on shared few-shot preamble"
        );
        let tracker = WarmSessionTracker::with_capacity(64);
        let (p0, s0) = request_warm_mark_keys(&turn0_a).expect("turn0 warm key");
        assert!(s0.is_none(), "multi-message chat marks deepest prefix only");
        tracker.mark_warm_pair(p0, s0);
        assert!(
            tracker.is_warm_request(&turn1_a),
            "returning Turn-1 must match Turn-0 deepest prefix"
        );
        assert!(
            !tracker.is_warm_request(&cold_b),
            "cold sibling sharing few-shot preamble must NOT be misclassified as warm"
        );

        // 2. Shared >512 B first-user template prefix.
        let shared_tpl = "Repository instructions and coding guidelines. ".repeat(15);
        assert!(shared_tpl.len() > AFFINITY_USER_BYTES);
        let tpl_a0 = scan_req(
            vec![],
            &serde_json::json!({"messages":[
                {"role":"system","content":"Coder"},
                {"role":"user","content": format!("{shared_tpl} TASK_ALPHA")}
            ]})
            .to_string(),
        );
        let tpl_a1 = scan_req(
            vec![],
            &serde_json::json!({"messages":[
                {"role":"system","content":"Coder"},
                {"role":"user","content": format!("{shared_tpl} TASK_ALPHA")},
                {"role":"assistant","content":"Done alpha."},
                {"role":"user","content":"Now run clippy."}
            ]})
            .to_string(),
        );
        let tpl_b0 = scan_req(
            vec![],
            &serde_json::json!({"messages":[
                {"role":"system","content":"Coder"},
                {"role":"user","content": format!("{shared_tpl} TASK_BETA")}
            ]})
            .to_string(),
        );
        assert_eq!(
            request_affinity_hash(&tpl_a0),
            request_affinity_hash(&tpl_b0),
            "legacy 512-byte user cap collides on long shared user template"
        );
        let tracker_tpl = WarmSessionTracker::with_capacity(64);
        let (p, s) = request_warm_mark_keys(&tpl_a0).unwrap();
        tracker_tpl.mark_warm_pair(p, s);
        assert!(tracker_tpl.is_warm_request(&tpl_a1));
        assert!(!tracker_tpl.is_warm_request(&tpl_b0));

        // 3. Single-message Turn 0 -> 3-message Turn 1 transition.
        let single_0 = scan_req(
            vec![],
            r#"{"messages":[{"role":"user","content":"Start single-message thread"}]}"#,
        );
        let single_1 = scan_req(
            vec![],
            r#"{"messages":[{"role":"user","content":"Start single-message thread"},{"role":"assistant","content":"Reply"},{"role":"user","content":"Follow-up"}]}"#,
        );
        let single_other = scan_req(
            vec![],
            r#"{"messages":[{"role":"user","content":"Unrelated single-message thread"}]}"#,
        );
        let tracker_single = WarmSessionTracker::with_capacity(64);
        let (p, s) = request_warm_mark_keys(&single_0).unwrap();
        tracker_single.mark_warm_pair(p, s);
        assert!(tracker_single.is_warm_request(&single_1));
        assert!(!tracker_single.is_warm_request(&single_other));

        // 4. Long multi-turn conversation past `MAX_CONTENT_PREFIXES = 16` (40 -> 42 messages).
        let mut msgs: Vec<serde_json::Value> =
            vec![serde_json::json!({"role":"system","content":"Long session"})];
        for turn in 0..19 {
            msgs.push(serde_json::json!({"role":"user","content": format!("u-{turn}")}));
            msgs.push(serde_json::json!({"role":"assistant","content": format!("a-{turn}")}));
        }
        msgs.push(serde_json::json!({"role":"user","content":"u-19"}));
        let turn19 = scan_req(vec![], &serde_json::json!({"messages": msgs}).to_string());
        msgs.push(serde_json::json!({"role":"assistant","content":"a-19"}));
        msgs.push(serde_json::json!({"role":"user","content":"u-20"}));
        let turn20 = scan_req(vec![], &serde_json::json!({"messages": msgs}).to_string());
        let tracker_long = WarmSessionTracker::with_capacity(64);
        let (p, s) = request_warm_mark_keys(&turn19).unwrap();
        tracker_long.mark_warm_pair(p, s);
        assert!(
            tracker_long.is_warm_request(&turn20),
            "Turn 20 must hit Turn 19's deepest prefix inside the last-8 sliding window"
        );

        // 5. Cross-salt isolation for headerless multi-turn chats.
        let salted_a0 = scan_req(
            vec![("X-Ember-Cache-Salt", "tenant-a")],
            r#"{"messages":[{"role":"system","content":"Sys"},{"role":"user","content":"Task"}]}"#,
        );
        let salted_a1 = scan_req(
            vec![("X-Ember-Cache-Salt", "tenant-a")],
            r#"{"messages":[{"role":"system","content":"Sys"},{"role":"user","content":"Task"},{"role":"assistant","content":"Ok"},{"role":"user","content":"Next"}]}"#,
        );
        let salted_b1 = scan_req(
            vec![("X-Ember-Cache-Salt", "tenant-b")],
            r#"{"messages":[{"role":"system","content":"Sys"},{"role":"user","content":"Task"},{"role":"assistant","content":"Ok"},{"role":"user","content":"Next"}]}"#,
        );
        let tracker_salt = WarmSessionTracker::with_capacity(64);
        let (p, s) = request_warm_mark_keys(&salted_a0).unwrap();
        tracker_salt.mark_warm_pair(p, s);
        assert!(tracker_salt.is_warm_request(&salted_a1));
        assert!(
            !tracker_salt.is_warm_request(&salted_b1),
            "warm status must not leak across X-Ember-Cache-Salt namespaces"
        );

        // 6. `prompt_cache_key` and growing `/v1/completions` prompt (> 512 B).
        let pck_0 = scan_req(
            vec![],
            r#"{"prompt_cache_key":"pck-42","messages":[{"role":"user","content":"a"}]}"#,
        );
        let pck_1 = scan_req(
            vec![],
            r#"{"prompt_cache_key":"pck-42","messages":[{"role":"user","content":"b"}]}"#,
        );
        let tracker_pck = WarmSessionTracker::with_capacity(64);
        let (p, s) = request_warm_mark_keys(&pck_0).unwrap();
        tracker_pck.mark_warm_pair(p, s);
        assert!(tracker_pck.is_warm_request(&pck_1));

        let base_prompt = "def solve(x):\n    return x + 1\n".repeat(25);
        assert!(base_prompt.len() > AFFINITY_USER_BYTES);
        let cmpl_0 = scan_req(
            vec![],
            &serde_json::json!({"prompt": base_prompt}).to_string(),
        );
        let cmpl_1 = scan_req(
            vec![],
            &serde_json::json!({"prompt": format!("{base_prompt}\nprint(solve(41))")}).to_string(),
        );
        let tracker_cmpl = WarmSessionTracker::with_capacity(64);
        let (p, s) = request_warm_mark_keys(&cmpl_0).unwrap();
        tracker_cmpl.mark_warm_pair(p, s);
        assert!(tracker_cmpl.is_warm_request(&cmpl_1));
    }

    #[test]
    fn responses_string_to_array_turn2_keeps_owner_in_wide_and_narrow_through_production_bids() {
        let make_bid = dp_lane_bid;
        let scan_req = |body: String| -> Request {
            let (summary, body_cache_salt) =
                super::json_scan::scan_request_json_with_header_and_body_salt(
                    body.as_bytes(),
                    None,
                );
            let mut req = Request {
                method: "POST".to_owned(),
                path: "/v1/responses".to_owned(),
                headers: Vec::new(),
                body: body.into_bytes(),
                stream: false,
                body_affinity_hash: None,
                body_content_prefixes: None,
            };
            super::wire::apply_request_json_scan(&mut req, summary, body_cache_salt);
            req
        };

        for narrow in [false, true] {
            let mut router = crate::dp_ep_router::DpRankAssigner::new(4, 16, 100_000, 4, 256);
            for text in ["Fix the crash.".to_owned(), "é".repeat(AFFINITY_USER_BYTES)] {
                let t1 = scan_req(
                    serde_json::json!({"instructions": "Review the code.", "input": text})
                        .to_string(),
                );
                let t2 = scan_req(
                    serde_json::json!({
                        "instructions": "Review the code.",
                        "input": [
                            {"role": "user", "content": [{"type": "input_text", "text": text}]},
                            {"role": "assistant", "content": "Found it."},
                            {"role": "user", "content": "Please patch it."}
                        ]
                    })
                    .to_string(),
                );
                let t3 = scan_req(
                    serde_json::json!({
                        "instructions": "Review the code.",
                        "input": [
                            {"role": "user", "content": [{"type": "input_text", "text": text}]},
                            {"role": "assistant", "content": "Found it."},
                            {"role": "user", "content": "Please patch it."},
                            {"role": "assistant", "content": "Patched."},
                            {"role": "user", "content": "Run tests."}
                        ]
                    })
                    .to_string(),
                );
                let other = scan_req(
                    serde_json::json!({"instructions": "Review the code.", "input": "Different task."})
                        .to_string(),
                );

                let b1 = make_bid(&t1);
                let b2 = make_bid(&t2);
                let b3 = make_bid(&t3);
                assert!(b1.prefix_hash.is_some());
                assert!(
                    b2.prefix_hash.is_none(),
                    "production bid clears prefix_hash on multi-item array input"
                );

                let mut assign = |b: DpLaneBid| -> usize {
                    let r = if narrow {
                        router
                            .assign_narrow_balanced_with_content(
                                b.prefix_hash,
                                b.content_prefixes,
                                b.estimated_pages,
                            )
                            .unwrap()
                    } else {
                        router
                            .assign_with_slack_and_content(
                                b.prefix_hash,
                                b.content_prefixes,
                                b.estimated_pages,
                                true,
                            )
                            .unwrap()
                    };
                    router.release_with_hash(r, b.prefix_hash);
                    r
                };

                let owner = assign(b1);
                assert_eq!(
                    assign(b2),
                    owner,
                    "narrow={narrow}: Responses Turn-2 array input must route to Turn-1 string owner"
                );
                assert_eq!(
                    assign(b3),
                    owner,
                    "narrow={narrow}: Responses Turn-3 array input must stay on owner"
                );

                let tracker = WarmSessionTracker::with_capacity(64);
                let (p, s) = request_warm_mark_keys(&t1).expect("t1 warm key");
                tracker.mark_warm_pair(p, s);
                assert!(tracker.is_warm_request(&t2));
                assert!(!tracker.is_warm_request(&other));
            }
        }
    }

    #[test]
    fn shared_prompt_cache_key_and_session_header_preserve_subagent_content_affinity() {
        let make_bid = dp_lane_bid;
        let scan_req = |headers: Vec<(&str, &str)>, body: String| -> Request {
            let hdrs: Vec<(String, String)> = headers
                .into_iter()
                .map(|(k, v)| (k.to_owned(), v.to_owned()))
                .collect();
            let mut req = Request {
                method: "POST".to_owned(),
                path: "/v1/chat/completions".to_owned(),
                headers: hdrs,
                body: body.into_bytes(),
                stream: false,
                body_affinity_hash: None,
                body_content_prefixes: None,
            };
            let h_salt = request_header_cache_salt(&req);
            let (summary, body_cache_salt) =
                super::json_scan::scan_request_json_with_header_and_body_salt(&req.body, h_salt);
            super::wire::apply_request_json_scan(&mut req, summary, body_cache_salt);
            req
        };

        let sys_main = "Main coding agent system prompt. ".repeat(200);
        let sys_sub = "Subagent system prompt. ".repeat(150);

        for use_prompt_cache_key in [false, true] {
            let mut router = crate::dp_ep_router::DpRankAssigner::new(4, 128, 100_000, 32, 8_192);
            router.set_wide_batch_buckets([1, 2, 4, 8, 16, 32, 64, 128]);
            router.set_affinity_slack(8);

            // Warm both system prompts on all 4 ranks via concurrent cells
            // (holding active leases until all 4 ranks are warm, matching a
            // real multi-cell swarm).
            for (tag, sys) in [("m", &sys_main), ("s", &sys_sub)] {
                let mut held = Vec::new();
                for r in 0..16usize {
                    let req = scan_req(
                        vec![("X-Session-Id", &format!("warm-{tag}-{r}"))],
                        serde_json::json!({
                            "model": "dsv41",
                            "messages": [
                                {"role": "system", "content": sys},
                                {"role": "user", "content": format!("warm-{tag}-{r}")}
                            ]
                        })
                        .to_string(),
                    );
                    let b = make_bid(&req);
                    let owner = router
                        .assign_with_slack_and_content(
                            b.prefix_hash,
                            b.content_prefixes,
                            b.estimated_pages,
                            false,
                        )
                        .unwrap();
                    held.push((owner, b.prefix_hash));
                }
                for (owner, hash) in held {
                    router.release_with_hash(owner, hash);
                }
            }

            let build_req = |messages: serde_json::Value| -> Request {
                if use_prompt_cache_key {
                    scan_req(
                        vec![],
                        serde_json::json!({
                            "model": "dsv41",
                            "prompt_cache_key": "cell-006-shared-key",
                            "messages": messages,
                        })
                        .to_string(),
                    )
                } else {
                    scan_req(
                        vec![("X-Session-Id", "agent-swarm-006/run-1")],
                        serde_json::json!({
                            "model": "dsv41",
                            "messages": messages,
                        })
                        .to_string(),
                    )
                }
            };

            let main_t1 = build_req(serde_json::json!([
                {"role": "system", "content": sys_main},
                {"role": "user", "content": "Investigate cache drops on DP4-EP4."}
            ]));
            let sub_a_t1 = build_req(serde_json::json!([
                {"role": "system", "content": sys_sub},
                {"role": "user", "content": "Audit dp_ep_router.rs"}
            ]));
            let sub_b_t1 = build_req(serde_json::json!([
                {"role": "system", "content": sys_sub},
                {"role": "user", "content": "Audit snapshot_overflow.rs"}
            ]));
            let sub_c_t1 = build_req(serde_json::json!([
                {"role": "system", "content": sys_sub},
                {"role": "user", "content": "Audit wide_p2p_hydration.rs"}
            ]));

            let b_main1 = make_bid(&main_t1);
            assert!(
                b_main1.prefix_hash.is_some(),
                "explicit key must populate prefix_hash (pck={use_prompt_cache_key})"
            );
            assert!(
                !b_main1.content_prefixes.is_empty(),
                "explicit key must still retain content_prefixes (pck={use_prompt_cache_key})"
            );

            let main_rank = router
                .assign_with_slack_and_content(
                    b_main1.prefix_hash,
                    b_main1.content_prefixes,
                    b_main1.estimated_pages,
                    true,
                )
                .unwrap();
            router.release_with_hash(main_rank, b_main1.prefix_hash);

            // Launch 3 concurrent subagents sharing the same session key.
            let b_a1 = make_bid(&sub_a_t1);
            let b_b1 = make_bid(&sub_b_t1);
            let b_c1 = make_bid(&sub_c_t1);
            let r_a = router
                .assign_with_slack_and_content(
                    b_a1.prefix_hash,
                    b_a1.content_prefixes,
                    b_a1.estimated_pages,
                    true,
                )
                .unwrap();
            let r_b = router
                .assign_with_slack_and_content(
                    b_b1.prefix_hash,
                    b_b1.content_prefixes,
                    b_b1.estimated_pages,
                    true,
                )
                .unwrap();
            let r_c = router
                .assign_with_slack_and_content(
                    b_c1.prefix_hash,
                    b_c1.content_prefixes,
                    b_c1.estimated_pages,
                    true,
                )
                .unwrap();
            assert_ne!(r_c, main_rank);
            router.release_with_hash(r_a, b_a1.prefix_hash);
            router.release_with_hash(r_b, b_b1.prefix_hash);
            router.release_with_hash(r_c, b_c1.prefix_hash);

            // Returning Turn 2 of SubC (when alone!) MUST hit `r_c`, and Turn 2
            // of Main MUST hit `main_rank`.
            let sub_c_t2 = build_req(serde_json::json!([
                {"role": "system", "content": sys_sub},
                {"role": "user", "content": "Audit wide_p2p_hydration.rs"},
                {"role": "assistant", "content": "Reading file..."},
                {"role": "user", "content": "Tool output: 4000 lines"}
            ]));
            let main_t2 = build_req(serde_json::json!([
                {"role": "system", "content": sys_main},
                {"role": "user", "content": "Investigate cache drops on DP4-EP4."},
                {"role": "assistant", "content": "Spawned subagents."},
                {"role": "user", "content": "Subagents completed."}
            ]));
            let b_c2 = make_bid(&sub_c_t2);
            let b_m2 = make_bid(&main_t2);
            let got_c2 = router
                .assign_with_slack_and_content(
                    b_c2.prefix_hash,
                    b_c2.content_prefixes,
                    b_c2.estimated_pages,
                    true,
                )
                .unwrap();
            let got_m2 = router
                .assign_with_slack_and_content(
                    b_m2.prefix_hash,
                    b_m2.content_prefixes,
                    b_m2.estimated_pages,
                    true,
                )
                .unwrap();
            assert_eq!(
                got_c2, r_c,
                "SubC Turn 2 must stay pinned (pck={use_prompt_cache_key})"
            );
            assert_eq!(
                got_m2, main_rank,
                "Main Turn 2 must stay pinned (pck={use_prompt_cache_key})"
            );
            router.release_with_hash(got_c2, b_c2.prefix_hash);
            router.release_with_hash(got_m2, b_m2.prefix_hash);
        }
    }
}
