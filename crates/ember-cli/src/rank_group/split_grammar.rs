//! Schedule grammar-constrained DP-EP steps and select their signed split verifier.

use super::{
    dp_ep_step_fingerprint, DpEpRankAction, DpEpRankStepReport, DpEpStepDecision, DpEpStepKind,
    EpStripPolicy, HeteroSplitPhasePlan,
};
use crate::dp_ep_schedule::ElectedDpEpPrefill;
use crate::mtp_serve::NamedSpecGraph;

pub(super) fn baseline_verifier<'a>(
    ladder: &'a [NamedSpecGraph],
    reports: &[DpEpRankStepReport],
    max_spec_lanes: usize,
) -> Option<&'a NamedSpecGraph> {
    let (desired, max_packed) = verifier_bounds(reports);
    baseline_verifier_with_bounds(ladder, desired, max_packed, max_spec_lanes)
}

fn baseline_verifier_with_bounds(
    ladder: &[NamedSpecGraph],
    desired: usize,
    max_packed: usize,
    max_spec_lanes: usize,
) -> Option<&NamedSpecGraph> {
    // Cover the busiest owner (or serve the widest partial batch),
    // then pick the tightest P covering the greatest rank-local work.
    ladder
        .iter()
        .filter(|g| g.graph.packed <= max_packed)
        .max_by_key(|g| {
            let s = g.graph;
            let covers_b = s.batch >= max_spec_lanes;
            let covers_p = s.packed >= desired;
            (
                covers_b,
                if covers_b {
                    usize::MAX - s.batch
                } else {
                    s.batch
                },
                covers_p,
                if covers_p {
                    usize::MAX - s.packed
                } else {
                    s.packed
                },
                s.width,
                g.name.as_str(),
            )
        })
}

pub(super) fn elect_verifier_with_policy<'a>(
    ladder: &'a [NamedSpecGraph],
    reports: &[DpEpRankStepReport],
    max_spec_lanes: usize,
    world_step: u64,
    policy: Option<&mut crate::dp_ep_spec_policy::DpEpSpecPolicy>,
) -> Option<&'a NamedSpecGraph> {
    let (desired, max_packed) = verifier_bounds(reports);
    let incumbent = baseline_verifier_with_bounds(ladder, desired, max_packed, max_spec_lanes)?;
    Some(crate::dp_ep_spec_policy::elect_dp_ep_split_with_policy(
        ladder,
        incumbent,
        max_packed,
        reports,
        max_spec_lanes,
        world_step,
        policy,
    ))
}

/// Pre-Phase-1 forced-rung and steady-state chain detector for multi-rank
/// DP-EP split midpoint selection (`DpEpSplitWorldController::elect`).
///
/// Mirrors the exact host-known floor/ceiling pruning of
/// `prune_dp_ep_split_rungs` before Phase 1 launches:
/// 1. When rung pruning leaves exactly one reachable verifier (`kept_len == 1`:
///    `SingleCandidate` or `CeilingCap`), returns that forced verifier.
/// 2. When `kept_len > 1` and the current `RankWorld`'s `dp_ep_split`
///    controller has settled on a calibrated verifier for at least
///    `SPLIT_CHAIN_WARMUP_STREAK` consecutive identical midpoint waves (with
///    periodic audits every `SPLIT_CHAIN_AUDIT_INTERVAL` waves and
///    retrospective confidence validation after every bypassed wave), returns
///    that settled verifier so all `W` ranks skip the midpoint
///    `world.dp_ep_split.agree` barrier — and chain `packed-proposal` ->
///    `packed-verify` back-to-back on `self.stream` whenever unmasked.
pub(super) fn forced_midpoint_verifier<'a>(
    ladder: &'a [NamedSpecGraph],
    elected: &'a NamedSpecGraph,
    reports: &[DpEpRankStepReport],
) -> Option<&'a NamedSpecGraph> {
    let dp_ep_split = super::installed_ref().and_then(|world| {
        let matches_world = reports
            .iter()
            .find_map(|r| r.spec_policy.as_ref())
            .is_some_and(|p| std::sync::Arc::ptr_eq(p, &world.dp_ep_spec_policy));
        matches_world.then_some(&world.dp_ep_split)
    });
    forced_or_settled_midpoint_verifier_with(ladder, elected, reports, dp_ep_split)
}

pub(super) fn forced_or_settled_midpoint_verifier_with<'a>(
    ladder: &'a [NamedSpecGraph],
    elected: &'a NamedSpecGraph,
    reports: &[DpEpRankStepReport],
    dp_ep_split: Option<&crate::mtp_serve::DpEpSplitMidpointState>,
) -> Option<&'a NamedSpecGraph> {
    use crate::mtp_serve::dp_ep_split_depth::{prune_dp_ep_split_rungs, MAX_DP_EP_SPLIT_RUNGS};

    if let Some(split_state) = dp_ep_split {
        split_state.audit_in_flight_chain();
    }
    if !reports.iter().all(|r| r.spec_split_midpoint) {
        return None;
    }
    let g = elected.graph;
    if g.width <= 1 || g.drafts == 0 {
        return None;
    }
    let is_sa_family = g.width > g.drafts.saturating_add(1);
    let base_width = g.drafts.saturating_add(1);

    // Validate per-rank pre-Phase-1 bounds before scanning and sorting `ladder`:
    // steady waves without matching bounds fail closed here in O(W).
    let expected_shape = Some((g.width, g.lane_limit()));
    let mut fleet_lanes = 0usize;
    let mut active_mask = 0u64;
    let mut max_rank_lanes = 0usize;
    let mut min_packed = 0usize;
    let mut max_rank_ceiling = 0usize;
    let mut any_rank_sa_headroom = false;
    for (rank, r) in reports.iter().enumerate() {
        if r.spec_lanes == 0 {
            continue;
        }
        // Fail closed on partial-batch truncation (`spec_lanes > g.batch`),
        // missing/mismatched host bounds, or multi-lane `packed < width` clamp.
        if r.split_bounds_shape != expected_shape
            || r.spec_lanes > g.batch
            || (g.packed < g.width && r.split_submitted_lanes > 1)
        {
            return None;
        }
        let submitted = r.split_submitted_lanes;
        if submitted == 0 {
            continue;
        }
        if rank < 64 {
            active_mask |= 1u64 << rank;
        }
        fleet_lanes = fleet_lanes.saturating_add(submitted);
        let ceiling = if submitted == 1 {
            r.split_tokens.min(g.packed.max(1))
        } else {
            r.split_tokens
        };
        let floor = if submitted == 1 {
            1 + usize::from(ceiling > 1)
        } else {
            r.split_first_draft_floor
        };
        if is_sa_family {
            let base_tokens = submitted.saturating_mul(base_width);
            if submitted.saturating_add(base_width) <= g.packed && ceiling > base_tokens {
                any_rank_sa_headroom = true;
            }
        }
        max_rank_lanes = max_rank_lanes.max(submitted);
        min_packed = min_packed.max(floor);
        max_rank_ceiling = max_rank_ceiling.max(ceiling);
    }
    if max_rank_lanes == 0 {
        return None;
    }

    let mut family = [elected; MAX_DP_EP_SPLIT_RUNGS];
    let mut packeds = [0usize; MAX_DP_EP_SPLIT_RUNGS];
    let mut count = 0usize;
    for v in ladder {
        if v.graph.batch == g.batch
            && v.graph.width == g.width
            && v.graph.drafts == g.drafts
            && v.graph.packed <= g.packed
        {
            if !v.device_prefix || count >= MAX_DP_EP_SPLIT_RUNGS {
                return None;
            }
            family[count] = v;
            packeds[count] = v.graph.packed;
            count += 1;
        }
    }
    // Single-verifier families already bypass the midpoint barrier inside
    // `dp_ep_split_midpoint_verifiers`.
    if count <= 1 {
        return None;
    }
    // Sort ascending by `packed`, matching `SpeculativeCatalog::split_verifiers_for`.
    for i in 1..count {
        let mut j = i;
        while j > 0 && packeds[j - 1] > packeds[j] {
            packeds.swap(j - 1, j);
            family.swap(j - 1, j);
            j -= 1;
        }
    }

    let (kept, kept_len) = prune_dp_ep_split_rungs(
        &packeds[..count],
        max_rank_lanes,
        min_packed,
        max_rank_ceiling,
        g.packed,
    );
    if kept_len == 1 {
        return Some(family[kept[0]]);
    }
    // On SA-extended split families (`width > drafts + 1`), whenever any active
    // rank has packed-budget headroom above its Phase-1 proposal tokens, the
    // midpoint MUST sync to read `packed_grammar_drafts` and stage SA tail
    // extensions anyway; settling `V_settled` pre-Phase-1 would still pay the
    // full midpoint sync while freezing the verifier and hiding `sa_preview`
    // from `choose_split_verifier`. Conversely, when every active rank is
    // saturated (`submitted * (drafts + 1) >= g.packed`, e.g. steady C=1024
    // `B=256, P=1536`), headroom is zero so `predict_chained_packed` stays
    // enabled to preserve Phase-1 -> Phase-2 stream chaining.
    if is_sa_family && any_rank_sa_headroom {
        return None;
    }
    if let Some(split_state) = dp_ep_split {
        if let Some(settled_packed) = split_state.predict_chained_packed(
            g.batch,
            fleet_lanes,
            active_mask,
            &packeds[..count],
            max_rank_lanes,
            min_packed,
            max_rank_ceiling,
            g.packed,
        ) {
            if let Some(idx) = packeds[..count].iter().position(|&p| p == settled_packed) {
                return Some(family[idx]);
            }
        }
    }
    None
}

fn verifier_bounds(reports: &[DpEpRankStepReport]) -> (usize, usize) {
    let mut desired = 0usize;
    let mut max_packed = usize::MAX;
    for r in reports {
        if r.split_tokens > desired {
            desired = r.split_tokens;
        }
        if r.max_split_tokens > 0 && r.max_split_tokens < max_packed {
            max_packed = r.max_split_tokens;
        }
    }
    (desired, max_packed)
}

impl DpEpStepDecision {
    pub(crate) fn next_masked_prefill_streak(
        &self,
        rank: usize,
        streak: usize,
        masked_ready: bool,
    ) -> usize {
        if !masked_ready {
            return 0;
        }
        match self.kind {
            DpEpStepKind::Prefill | DpEpStepKind::PackedPrefill => streak.saturating_add(1),
            DpEpStepKind::HeteroMain | DpEpStepKind::HeteroSplit
                if matches!(
                    self.per_rank_actions.get(rank),
                    Some(DpEpRankAction::SpecWidthOne(_) | DpEpRankAction::SplitVerify { .. })
                ) =>
            {
                0
            }
            DpEpStepKind::HeteroMain | DpEpStepKind::HeteroSplit
                if self.per_rank_actions.iter().any(|a| {
                    matches!(
                        a,
                        DpEpRankAction::Prefill(_) | DpEpRankAction::PackedPrefill(_)
                    )
                }) =>
            {
                streak.saturating_add(1)
            }
            DpEpStepKind::HeteroMain | DpEpStepKind::HeteroSplit | DpEpStepKind::Decode => streak,
            _ => 0,
        }
    }
}

const INLINE_WORLD: usize = 64;
const INLINE_FAMILIES: usize = 32;
const INLINE_FLAT_RUNGS: usize = 256;

/// Small stack-backed buffer that avoids heap allocations for worlds up to `N`
/// entries while spilling cleanly to a `Vec` for larger synthetic inputs.
enum SmallBuf<T: Copy, const N: usize> {
    Inline { buf: [T; N], len: usize },
    Heap(Vec<T>),
}

impl<T: Copy, const N: usize> SmallBuf<T, N> {
    #[inline]
    fn new(fill: T) -> Self {
        Self::Inline {
            buf: [fill; N],
            len: 0,
        }
    }

    #[inline]
    fn filled(fill: T, len: usize) -> Self {
        if len <= N {
            Self::Inline {
                buf: [fill; N],
                len,
            }
        } else {
            Self::Heap(vec![fill; len])
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => *len,
            Self::Heap(vec) => vec.len(),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    fn clear(&mut self) {
        match self {
            Self::Inline { len, .. } => *len = 0,
            Self::Heap(vec) => vec.clear(),
        }
    }

    #[inline]
    fn truncate(&mut self, new_len: usize) {
        match self {
            Self::Inline { len, .. } => {
                if new_len < *len {
                    *len = new_len;
                }
            }
            Self::Heap(vec) => vec.truncate(new_len),
        }
    }

    #[inline]
    fn push(&mut self, value: T) {
        match self {
            Self::Inline { buf, len } => {
                if *len < N {
                    buf[*len] = value;
                    *len += 1;
                } else {
                    let mut vec = Vec::with_capacity(N * 2);
                    vec.extend_from_slice(&buf[..*len]);
                    vec.push(value);
                    *self = Self::Heap(vec);
                }
            }
            Self::Heap(vec) => vec.push(value),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[T] {
        match self {
            Self::Inline { buf, len } => &buf[..*len],
            Self::Heap(vec) => vec.as_slice(),
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [T] {
        match self {
            Self::Inline { buf, len } => &mut buf[..*len],
            Self::Heap(vec) => vec.as_mut_slice(),
        }
    }
}

fn sort_and_dedup_rungs(rungs: &mut SmallBuf<&NamedSpecGraph, INLINE_FLAT_RUNGS>, start: usize) {
    let slice = &mut rungs.as_mut_slice()[start..];
    if slice.len() <= 1 {
        return;
    }
    if slice.len() <= 32 {
        // Stable, zero-allocation insertion sort for small per-family ladders.
        for i in 1..slice.len() {
            let mut j = i;
            while j > 0
                && (slice[j - 1].graph.packed, slice[j - 1].name.as_str())
                    > (slice[j].graph.packed, slice[j].name.as_str())
            {
                slice.swap(j - 1, j);
                j -= 1;
            }
        }
    } else {
        slice.sort_by_key(|v| (v.graph.packed, v.name.as_str()));
    }
    let mut write = 1usize;
    for read in 1..slice.len() {
        if slice[read].graph.packed != slice[write - 1].graph.packed {
            slice[write] = slice[read];
            write += 1;
        }
    }
    rungs.truncate(start + write);
}

fn build_gate_label(actions: &[DpEpRankAction]) -> String {
    const PREFIX: &str = "hetero-split:";
    let mut cap = PREFIX.len() + actions.len().saturating_sub(1);
    for action in actions {
        cap += action.graph().len();
    }
    let mut out = String::with_capacity(cap);
    out.push_str(PREFIX);
    for (idx, action) in actions.iter().enumerate() {
        if idx > 0 {
            out.push('|');
        }
        out.push_str(action.graph());
    }
    out
}

/// Upgrade a `FullMainOnly` prefill-anchored heterogeneous step into a
/// two-phase [`DpEpStepKind::HeteroSplit`] wave when sibling decoding ranks
/// have signed split-speculative ladders (`packed-proposal` + `packed-verify`)
/// and leftover `ep_hetero_recv_tokens` budget can carry multi-token drafts
/// (`verify_budget > spec_lanes`) instead of downgrading to width-1
/// `SpecWidthOne` or sitting `ZeroLive`.
///
/// Safety invariants:
/// - Strictly refuses `EncoderOnly` prefills (`complete == false` or
///   non-terminal `packed_prefill*`), preventing collective-class deadlocks.
/// - Every `SplitVerify` verifier rung satisfies `ep_single_strip(packed, ep_ping_pong)`
///   (`ep_num_strips == 1`) and respects both `max_split_tokens` and `hetero_cap`.
/// - Total worst-case Phase-2 live tokens across all ranks stays `<= hetero_cap`.
/// - Returns `hetero` unchanged whenever no rank achieves `verify_budget > submitted`.
pub(super) fn try_upgrade_hetero_to_split(
    reports: &[DpEpRankStepReport],
    elected: &ElectedDpEpPrefill,
    hetero: Option<DpEpStepDecision>,
    generation: u64,
    world_step: u64,
    hetero_cap: usize,
    ep_ping_pong: bool,
) -> Option<DpEpStepDecision> {
    if hetero_cap == 0 || reports.is_empty() {
        return hetero;
    }
    let full_main_only = match elected {
        ElectedDpEpPrefill::Single { complete, .. } => *complete,
        ElectedDpEpPrefill::Packed { graph, .. } => {
            crate::prefill_policy::is_terminal_prefill(graph)
        }
    };
    if !full_main_only {
        return hetero;
    }
    let mut strip_policy = EpStripPolicy::from_reports(reports);
    strip_policy.ep_ping_pong |= ep_ping_pong;
    // Two-strip TBO HeteroMain waves (and clamped `ep_max_local_tokens > 0`
    // prefills) must never upgrade into single-strip `HeteroSplit`, except
    // wide `coexec_prefill{T}` graphs (`recipes#196`) which always execute on
    // a single EP strip and base wire codecs within `ep_coexec_prefill_max_tokens`.
    if strip_policy.ep_max_local_tokens > 0 || strip_policy.ep_prefill_tbo_min_tokens > 0 {
        let elected_win = match elected {
            ElectedDpEpPrefill::Single {
                graph, capacity, ..
            } => Some((graph.as_str(), *capacity)),
            ElectedDpEpPrefill::Packed { graph, .. } => reports.iter().find_map(|r| {
                r.packed_prefill
                    .as_ref()
                    .filter(|p| p.graph == *graph)
                    .map(|p| (graph.as_str(), p.capacity as usize))
                    .or_else(|| {
                        r.packed_prefill_candidates
                            .iter()
                            .find(|c| c.graph == *graph)
                            .map(|c| (graph.as_str(), c.capacity))
                    })
            }),
        };
        if elected_win
            .is_none_or(|(g, cap)| strip_policy.prefill_strips_for_graph(g, cap) != Some(1))
        {
            return hetero;
        }
    }

    // Fast path: reject non-HeteroMain decisions and waves with no split offer
    // before touching any base actions or ladders.
    if let Some(h) = hetero.as_ref() {
        if h.kind != DpEpStepKind::HeteroMain {
            return hetero;
        }
    }
    let any_split_offer = reports.iter().any(|r| {
        r.spec_lanes > 0
            && r.pending_only_batch == 0
            && r.split_tokens > r.spec_lanes
            && r.hetero_split_verifiers
                .as_ref()
                .is_some_and(|v| !v.is_empty())
    });
    if !any_split_offer {
        return hetero;
    }

    // Inspect the base wave by borrow without cloning `per_rank_actions` or
    // `local_live_tokens`; ownership is moved or constructed only after the
    // upgrade succeeds.
    enum BaseSource<'a> {
        HeteroMain,
        FullMainPrefill {
            winner_graph: &'a str,
            live_tokens: &'a [usize],
            is_packed: bool,
        },
    }
    let base_source = match hetero.as_ref() {
        Some(h) => {
            let has_prefill_owner = h.per_rank_actions.iter().any(|a| {
                matches!(
                    a,
                    DpEpRankAction::Prefill(_) | DpEpRankAction::PackedPrefill(_)
                )
            });
            if !has_prefill_owner {
                return hetero;
            }
            BaseSource::HeteroMain
        }
        None => {
            let Some((winner_graph, live_tokens, is_packed)) =
                base_full_main_prefill_info(reports, elected, hetero_cap, strip_policy)
            else {
                return hetero;
            };
            BaseSource::FullMainPrefill {
                winner_graph,
                live_tokens,
                is_packed,
            }
        }
    };

    let world = reports.len();
    let mut eligible_ranks: SmallBuf<usize, INLINE_WORLD> = SmallBuf::new(0);
    let mut elig_base_w1: SmallBuf<usize, INLINE_WORLD> = SmallBuf::new(0);
    let mut fixed_tokens = 0usize;
    let mut base_w1_total = 0usize;
    let mut max_eligible_lanes = 0usize;

    for (rank, r) in reports.iter().enumerate() {
        let (is_replaceable, is_w1, rank_live) = match base_source {
            BaseSource::HeteroMain => {
                let h = hetero.as_ref().unwrap();
                let act = &h.per_rank_actions[rank];
                (
                    matches!(
                        act,
                        DpEpRankAction::SpecWidthOne(_) | DpEpRankAction::ZeroLive(_)
                    ),
                    matches!(act, DpEpRankAction::SpecWidthOne(_)),
                    h.local_live_tokens[rank],
                )
            }
            BaseSource::FullMainPrefill { live_tokens, .. } => {
                let toks = live_tokens[rank];
                (toks == 0, false, toks)
            }
        };
        let max_cap = if r.max_split_tokens > 0 {
            r.max_split_tokens
        } else {
            usize::MAX
        };
        let split_eligible = is_replaceable
            && r.spec_lanes > 0
            && r.pending_only_batch == 0
            && r.split_tokens > r.spec_lanes
            && r.spec_lanes <= max_cap
            && r.hetero_split_verifiers
                .as_ref()
                .is_some_and(|v| !v.is_empty());
        if split_eligible {
            eligible_ranks.push(rank);
            let w1 = if is_w1 { rank_live } else { 0 };
            elig_base_w1.push(w1);
            base_w1_total += w1;
            if r.spec_lanes > max_eligible_lanes {
                max_eligible_lanes = r.spec_lanes;
            }
        } else {
            fixed_tokens = fixed_tokens.saturating_add(rank_live);
        }
    }
    if eligible_ranks.is_empty() || fixed_tokens >= hetero_cap {
        return hetero;
    }
    let available = hetero_cap.saturating_sub(fixed_tokens);
    if base_w1_total > available {
        return hetero;
    }

    // Collect distinct `(batch, width, drafts)` families declared on the first
    // eligible rank and pick the smallest covering family present across every
    // eligible rank with a paired proposal and at least one single-strip verifier.
    let first_rank = eligible_ranks.as_slice()[0];
    let first_verifiers_arc = reports[first_rank]
        .hetero_split_verifiers
        .as_ref()
        .expect("eligible rank has non-empty hetero_split_verifiers");
    let first_verifiers = first_verifiers_arc.as_ref();
    let mut families: SmallBuf<(usize, usize, usize), INLINE_FAMILIES> = SmallBuf::new((0, 0, 0));
    for v in first_verifiers {
        let s = v.graph;
        if !v.device_prefix
            || s.width <= 1
            || s.drafts == 0
            || !strip_policy.is_single_strip_non_prefill(s.packed)
        {
            continue;
        }
        let key = (s.batch, s.width, s.drafts);
        if !families.as_slice().contains(&key) {
            families.push(key);
        }
    }
    if families.is_empty() {
        return hetero;
    }
    // All `(batch, width, drafts)` entries are distinct, so `sort_unstable_by`
    // defines a strict total order without allocating merge scratch.
    families
        .as_mut_slice()
        .sort_unstable_by(|&(b_a, w_a, d_a), &(b_b, w_b, d_b)| {
            let cov_a = b_a >= max_eligible_lanes;
            let cov_b = b_b >= max_eligible_lanes;
            cov_b
                .cmp(&cov_a)
                .then_with(|| if cov_a { b_a.cmp(&b_b) } else { b_b.cmp(&b_a) })
                .then_with(|| w_b.cmp(&w_a))
                .then_with(|| d_b.cmp(&d_a))
        });

    let shared_proposals = reports
        .iter()
        .find_map(|r| r.hetero_split_proposals.as_deref());

    let n_elig = eligible_ranks.len();
    let dummy_graph = &first_verifiers[0];
    let mut flat_rungs: SmallBuf<&NamedSpecGraph, INLINE_FLAT_RUNGS> = SmallBuf::new(dummy_graph);
    let mut rank_spans: SmallBuf<(usize, usize), INLINE_WORLD> = SmallBuf::new((0, 0));
    let mut chosen_family: Option<(usize, usize, usize, Option<&NamedSpecGraph>)> = None;

    for &(batch, width, drafts) in families.as_slice() {
        let proposal_ref = match shared_proposals {
            Some(props) => match props.iter().find(|p| {
                p.graph.batch == batch
                    && p.graph.drafts == drafts
                    && (p.graph.width == width
                        || (width > p.graph.width && p.graph.width == drafts.saturating_add(1)))
            }) {
                Some(p) => Some(p),
                None => continue,
            },
            None => None,
        };

        flat_rungs.clear();
        rank_spans.clear();

        // Filter, sort, and deduplicate this family once on the first eligible
        // rank's ladder; sibling ranks sharing the same `Arc<[NamedSpecGraph]>`
        // slice `[0..first_family_len]` directly in O(log R).
        for v in first_verifiers {
            if v.device_prefix
                && v.graph.batch == batch
                && v.graph.width == width
                && v.graph.drafts == drafts
                && strip_policy.is_single_strip_non_prefill(v.graph.packed)
            {
                flat_rungs.push(v);
            }
        }
        sort_and_dedup_rungs(&mut flat_rungs, 0);
        let first_family_len = flat_rungs.len();
        if first_family_len == 0 {
            continue;
        }

        let mut all_valid = true;
        for &rank in eligible_ranks.as_slice() {
            let r = &reports[rank];
            let effective_lanes = r.spec_lanes.min(batch);
            let max_cap = if r.max_split_tokens > 0 {
                r.max_split_tokens
            } else {
                usize::MAX
            };
            let shares_first = r
                .hetero_split_verifiers
                .as_ref()
                .is_some_and(|arc| std::sync::Arc::ptr_eq(arc, first_verifiers_arc));
            if shares_first {
                let shared = &flat_rungs.as_slice()[..first_family_len];
                let lo = shared.partition_point(|v| v.graph.packed < effective_lanes);
                let hi = lo + shared[lo..].partition_point(|v| v.graph.packed <= max_cap);
                if lo >= hi {
                    all_valid = false;
                    break;
                }
                let cap_rel = shared[lo..hi].partition_point(|v| v.graph.packed < r.split_tokens);
                let end = if lo + cap_rel < hi {
                    lo + cap_rel + 1
                } else {
                    hi
                };
                rank_spans.push((lo, end));
            } else {
                let start = flat_rungs.len();
                let verifiers = r.hetero_split_verifiers.as_deref().unwrap_or(&[]);
                for v in verifiers {
                    if v.device_prefix
                        && v.graph.batch == batch
                        && v.graph.width == width
                        && v.graph.drafts == drafts
                        && v.graph.packed >= effective_lanes
                        && v.graph.packed <= max_cap
                        && strip_policy.is_single_strip_non_prefill(v.graph.packed)
                    {
                        flat_rungs.push(v);
                    }
                }
                sort_and_dedup_rungs(&mut flat_rungs, start);
                let end = flat_rungs.len();
                if start == end {
                    all_valid = false;
                    break;
                }
                let slice = &flat_rungs.as_slice()[start..end];
                let cap_rel = slice.partition_point(|v| v.graph.packed < r.split_tokens);
                let capped_end = if start + cap_rel < end {
                    start + cap_rel + 1
                } else {
                    end
                };
                flat_rungs.truncate(capped_end);
                rank_spans.push((start, capped_end));
            }
        }
        if all_valid {
            chosen_family = Some((batch, width, drafts, proposal_ref));
            break;
        }
    }

    let Some((batch, width, drafts, proposal_ref)) = chosen_family else {
        return hetero;
    };

    // Reserve base width-1 tokens already counted inside `hetero_cap`, then admit
    // eligible ranks busiest-first and water-fill remaining `hetero_cap` evenly
    // across admitted ranks by `alloc_packed / effective_lanes`.
    let mut extra_rem = available - base_w1_total;

    let mut elig_lanes: SmallBuf<usize, INLINE_WORLD> = SmallBuf::new(0);
    let mut order: SmallBuf<usize, INLINE_WORLD> = SmallBuf::new(0);
    for (idx, &rank) in eligible_ranks.as_slice().iter().enumerate() {
        elig_lanes.push(reports[rank].spec_lanes.min(batch));
        order.push(idx);
    }
    let elig_slice = eligible_ranks.as_slice();
    let lanes_slice = elig_lanes.as_slice();
    order.as_mut_slice().sort_unstable_by(|&a, &b| {
        lanes_slice[b]
            .cmp(&lanes_slice[a])
            .then_with(|| elig_slice[a].cmp(&elig_slice[b]))
    });

    let rungs_slice = flat_rungs.as_slice();
    let spans_slice = rank_spans.as_slice();
    let base_w1_slice = elig_base_w1.as_slice();
    let mut admitted_rung_idx: SmallBuf<usize, INLINE_WORLD> = SmallBuf::filled(usize::MAX, n_elig);
    {
        let admitted = admitted_rung_idx.as_mut_slice();
        for &idx in order.as_slice() {
            let (start, _) = spans_slice[idx];
            let min_p = rungs_slice[start].graph.packed;
            let base_c = base_w1_slice[idx];
            if min_p <= base_c {
                admitted[idx] = 0;
                extra_rem = extra_rem.saturating_add(base_c - min_p);
            } else {
                let need = min_p - base_c;
                if need <= extra_rem {
                    admitted[idx] = 0;
                    extra_rem -= need;
                }
            }
        }

        // Water-fill upgrades one rung at a time across admitted ranks.
        loop {
            let mut best: Option<(usize, usize, usize, usize)> = None; // (idx, alloc_p, lanes, delta)
            for idx in 0..n_elig {
                let cur = admitted[idx];
                if cur == usize::MAX {
                    continue;
                }
                let (start, end) = spans_slice[idx];
                if cur + 1 >= end - start {
                    continue;
                }
                let cur_p = rungs_slice[start + cur].graph.packed;
                let next_p = rungs_slice[start + cur + 1].graph.packed;
                let delta = next_p.saturating_sub(cur_p);
                if delta == 0 || delta > extra_rem {
                    continue;
                }
                let lanes = lanes_slice[idx].max(1);
                let better = match best {
                    None => true,
                    Some((b_idx, b_p, b_lanes, _)) => {
                        // Minimize `cur_p / lanes`, tie-break largest `lanes`, lowest rank.
                        let lhs = u128::from(cur_p as u64) * u128::from(b_lanes as u64);
                        let rhs = u128::from(b_p as u64) * u128::from(lanes as u64);
                        lhs < rhs
                            || (lhs == rhs
                                && (lanes > b_lanes
                                    || (lanes == b_lanes && elig_slice[idx] < elig_slice[b_idx])))
                    }
                };
                if better {
                    best = Some((idx, cur_p, lanes, delta));
                }
            }
            let Some((idx, _, _, delta)) = best else {
                break;
            };
            admitted[idx] += 1;
            extra_rem -= delta;
        }
    }

    // Require at least one rank to gain multi-token draft capacity over width-1,
    // and check the total Phase-2 budget before mutating or allocating actions.
    let admitted = admitted_rung_idx.as_slice();
    let mut any_draft_gain = false;
    let mut total_phase2_tokens = fixed_tokens;
    for idx in 0..n_elig {
        let r_idx = admitted[idx];
        if r_idx != usize::MAX {
            let packed = rungs_slice[spans_slice[idx].0 + r_idx].graph.packed;
            if packed > lanes_slice[idx] {
                any_draft_gain = true;
            }
            total_phase2_tokens = total_phase2_tokens.saturating_add(packed);
        } else {
            total_phase2_tokens = total_phase2_tokens.saturating_add(base_w1_slice[idx]);
        }
    }
    if !any_draft_gain || total_phase2_tokens > hetero_cap {
        return hetero;
    }

    let mut phase1_tokens: SmallBuf<usize, INLINE_WORLD> = SmallBuf::filled(0, world);
    let (mut per_rank_actions, mut local_live_tokens, mut active_ranks, parked_decode) =
        match base_source {
            BaseSource::HeteroMain => {
                let h = hetero.expect("HeteroMain source carries decision");
                (
                    h.per_rank_actions,
                    h.local_live_tokens,
                    h.active_ranks,
                    h.hetero_parked_decode,
                )
            }
            BaseSource::FullMainPrefill {
                winner_graph,
                live_tokens,
                is_packed,
            } => {
                let mut admitted_by_rank: SmallBuf<usize, INLINE_WORLD> =
                    SmallBuf::filled(usize::MAX, world);
                {
                    let map = admitted_by_rank.as_mut_slice();
                    for idx in 0..n_elig {
                        if admitted[idx] != usize::MAX {
                            map[elig_slice[idx]] = idx;
                        }
                    }
                }
                let mut actions = Vec::with_capacity(world);
                let mut live = Vec::with_capacity(world);
                for (rank, &toks) in live_tokens.iter().enumerate() {
                    if toks > 0 {
                        if is_packed {
                            actions.push(DpEpRankAction::PackedPrefill(winner_graph.to_owned()));
                        } else {
                            actions.push(DpEpRankAction::Prefill(winner_graph.to_owned()));
                        }
                        live.push(toks);
                    } else {
                        let elig_idx = admitted_by_rank.as_slice()[rank];
                        if elig_idx != usize::MAX {
                            let verifier =
                                rungs_slice[spans_slice[elig_idx].0 + admitted[elig_idx]];
                            let budget = verifier.graph.packed;
                            actions.push(DpEpRankAction::SplitVerify {
                                verify_graph: verifier.name.clone(),
                                verify_budget: budget,
                            });
                            live.push(budget);
                            phase1_tokens.as_mut_slice()[rank] = lanes_slice[elig_idx];
                        } else {
                            let idle = reports[rank]
                                .zero_live_full_main_graph
                                .as_deref()
                                .unwrap_or(winner_graph);
                            actions.push(DpEpRankAction::ZeroLive(idle.to_owned()));
                            live.push(0);
                        }
                    }
                }
                (actions, live, Vec::with_capacity(world), 0)
            }
        };

    if matches!(base_source, BaseSource::HeteroMain) {
        let p1 = phase1_tokens.as_mut_slice();
        for idx in 0..n_elig {
            let r_idx = admitted[idx];
            if r_idx == usize::MAX {
                continue;
            }
            let rank = elig_slice[idx];
            let verifier = rungs_slice[spans_slice[idx].0 + r_idx];
            let budget = verifier.graph.packed;
            per_rank_actions[rank] = DpEpRankAction::SplitVerify {
                verify_graph: verifier.name.clone(),
                verify_budget: budget,
            };
            local_live_tokens[rank] = budget;
            p1[rank] = lanes_slice[idx];
        }
    }

    let prefill_floor_us = reports
        .iter()
        .find_map(|r| r.dp_ep_graph_durations.as_ref())
        .and_then(|tracker| {
            let guard = tracker
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut floor_us = 0u64;
            let mut saw_prefill = false;
            for (rank, action) in per_rank_actions.iter().enumerate() {
                let g = match action {
                    DpEpRankAction::Prefill(g) | DpEpRankAction::PackedPrefill(g) => g.as_str(),
                    _ => continue,
                };
                saw_prefill = true;
                // Fail closed while any active prefill graph lacks a measured duration.
                let us = if crate::prefill_policy::is_coexec_prefill(g) {
                    let kv_ctx = reports
                        .get(rank)
                        .and_then(|r| {
                            r.coexec_prefill_candidates
                                .iter()
                                .position(|c| c.graph == g)
                                .and_then(|idx| {
                                    r.coexec_prefill_candidate_kv_contexts.get(idx).copied()
                                })
                        })
                        .unwrap_or(0);
                    guard.coexec_duration_us(g, kv_ctx)?
                } else {
                    guard.duration_us(g)?
                };
                floor_us = floor_us.max(us);
            }
            (saw_prefill && floor_us > 0).then_some(floor_us)
        });

    let proposal_graph = match proposal_ref {
        Some(p) => p.name.clone(),
        None => format!("packed-proposal{batch}x{width}-drafts{drafts}"),
    };
    let phase1_fingerprint =
        dp_ep_step_fingerprint(6, world_step, &proposal_graph, phase1_tokens.as_slice());
    let gate_label = build_gate_label(&per_rank_actions);
    active_ranks.clear();
    active_ranks.extend(local_live_tokens.iter().map(|&t| t > 0));
    let fingerprint = dp_ep_step_fingerprint(7, world_step, &gate_label, &local_live_tokens);

    Some(DpEpStepDecision {
        kind: DpEpStepKind::HeteroSplit,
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
        hetero_split: Some(Box::new(HeteroSplitPhasePlan {
            proposal_graph,
            phase1_fingerprint,
            prefill_floor_us,
        })),
        cp_prefill: None,
    })
}

fn base_full_main_prefill_info<'a>(
    reports: &[DpEpRankStepReport],
    elected: &'a ElectedDpEpPrefill,
    hetero_cap: usize,
    strip_policy: EpStripPolicy,
) -> Option<(&'a str, &'a [usize], bool)> {
    let (winner_graph, win_cap, live_tokens, is_packed) = match elected {
        ElectedDpEpPrefill::Single {
            graph,
            capacity,
            complete: true,
            local_live_tokens,
        } => (
            graph.as_str(),
            *capacity,
            local_live_tokens.as_slice(),
            false,
        ),
        ElectedDpEpPrefill::Packed {
            graph,
            local_live_tokens,
        } if crate::prefill_policy::is_terminal_prefill(graph) => {
            let cap = reports.iter().find_map(|r| {
                r.packed_prefill
                    .as_ref()
                    .filter(|p| p.graph == *graph)
                    .map(|p| p.capacity as usize)
                    .or_else(|| {
                        r.packed_prefill_candidates
                            .iter()
                            .find(|c| c.graph == *graph)
                            .map(|c| c.capacity)
                    })
            })?;
            (graph.as_str(), cap, local_live_tokens.as_slice(), true)
        }
        _ => return None,
    };
    if strip_policy.prefill_strips_for_graph(winner_graph, win_cap) != Some(1) {
        return None;
    }
    let total: usize = live_tokens
        .iter()
        .copied()
        .fold(0usize, usize::saturating_add);
    if total == 0 || total > hetero_cap {
        return None;
    }
    Some((winner_graph, live_tokens, is_packed))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    #[test]
    fn dp_ep_masked_owner_elects_signed_pair_for_the_busiest_peer() {
        use crate::mtp_serve::NamedSpecGraph;
        use crate::rank_group::{decide_dp_ep_step, DpEpRankStepReport, DpEpStepKind};
        let ladder: Arc<[_]> = [(1, 4), (4, 4), (4, 8), (4, 16), (8, 32)]
            .map(|(batch, packed)| NamedSpecGraph {
                name: format!("packed-verify{batch}x4-drafts3-tokens{packed}"),
                graph: ember_core::mtp::SpecGraph {
                    batch,
                    width: 4,
                    drafts: 3,
                    packed,
                },
                device_prefix: true,
                draft_bindings: false,
                state_rows_per_request: 4,
                draft_cursor_lag: None,
            })
            .into();
        let mut reports = [1, 3, 1, 0].map(|lanes| DpEpRankStepReport {
            spec_lanes: lanes,
            spec_width_one_graph: Some("speculative4x1".into()),
            spec_graph: Some("speculative4x4".into()),
            spec_batch: 4,
            spec_width: 4,
            spec_packed: 16,
            pending_only_batch: 4,
            split_tokens: lanes,
            ..Default::default()
        });
        assert_eq!(decide_dp_ep_step(&reports).graph, "speculative4x1");
        reports[0].masked_verifiers = Some(ladder);
        reports[1].split_tokens = 7;
        let split = decide_dp_ep_step(&reports);
        assert_eq!(split.kind, DpEpStepKind::Speculative);
        assert_eq!(split.graph, "packed-verify4x4-drafts3-tokens8");
        assert_eq!(split.active_ranks, [true, true, true, false]);
        reports[1].spec_lanes = 40;
        reports[1].split_tokens = 100;
        let partial = decide_dp_ep_step(&reports);
        assert_eq!(partial.graph, "packed-verify8x4-drafts3-tokens32");
        assert_eq!(partial.local_live_tokens, [4, 32, 4, 0]);
        reports[0].masked_verifiers = Some(Arc::from([]));
        assert_eq!(
            decide_dp_ep_step(&reports).kind,
            DpEpStepKind::UnavailableSpec
        );
    }

    #[test]
    fn continuous_prefill_yields_to_a_runnable_masked_verifier() {
        use crate::dp_ep_schedule::DP_EP_MAX_PREFILL_STREAK;
        use crate::rank_group::{
            decide_dp_ep_step, DpEpPrefillCandidate, DpEpRankAction, DpEpRankStepReport,
            DpEpStepKind,
        };

        const VERIFY: &str = "packed-verify1x8-drafts7-tokens8";
        let ladder: Arc<[_]> = [crate::mtp_serve::NamedSpecGraph {
            name: VERIFY.into(),
            graph: ember_core::mtp::SpecGraph {
                batch: 1,
                width: 8,
                drafts: 7,
                packed: 8,
            },
            device_prefix: true,
            draft_bindings: false,
            state_rows_per_request: 8,
            draft_cursor_lag: None,
        }]
        .into();
        let step = |reports: &mut [DpEpRankStepReport]| {
            let d = decide_dp_ep_step(reports);
            for (rank, r) in reports.iter_mut().enumerate() {
                r.prefill_streak = d.next_prefill_streak(r.prefill_streak);
                r.masked_prefill_streak = d.next_masked_prefill_streak(
                    rank,
                    r.masked_prefill_streak,
                    r.masked_verifiers.is_some(),
                );
            }
            d
        };
        for cap in [0, 8192] {
            let mut reports = [0, 1, 0, 0].map(|spec_lanes| DpEpRankStepReport {
                continuous: true,
                ep_hetero_recv_tokens: cap,
                spec_lanes,
                split_tokens: spec_lanes,
                zero_live_full_main_graph: Some("decode1".into()),
                ..Default::default()
            });
            reports[0].prefill_candidates.push(DpEpPrefillCandidate {
                graph: "prefill128".into(),
                tokens: 100,
                capacity: 128,
                native: true,
                complete: true,
            });
            reports[3].prefill_candidates = reports[0].prefill_candidates.clone();
            reports[1].masked_verifiers = Some(Arc::clone(&ladder));
            let prefill = if cap == 0 {
                DpEpStepKind::Prefill
            } else {
                DpEpStepKind::HeteroMain
            };
            if cap > 0 {
                let mut mixed = reports.clone();
                mixed[2].decode_graph = Some("decode1".into());
                mixed[2].decode_lanes = 1;
                for age in 1..=DP_EP_MAX_PREFILL_STREAK {
                    let d = step(&mut mixed);
                    assert_eq!(d.kind, DpEpStepKind::HeteroMain);
                    assert_eq!(d.active_ranks, [true, false, true, true]);
                    assert!(mixed.iter().all(|r| r.prefill_streak == 0));
                    assert_eq!(mixed[1].masked_prefill_streak, age);
                }
                let mut no_pair = mixed.clone();
                no_pair[1].masked_verifiers = Some(Arc::from([]));
                let mut no_demand = mixed.clone();
                no_demand[1].split_tokens = 0;
                assert_eq!(step(&mut no_demand).active_ranks, [true, false, true, true]);
                assert_eq!(step(&mut no_pair).active_ranks, [true, false, true, true]);
                assert_eq!(step(&mut mixed).graph, VERIFY);
                assert_eq!(step(&mut mixed).active_ranks, [true, false, true, true]);
            }
            for _ in 0..DP_EP_MAX_PREFILL_STREAK {
                let d = step(&mut reports);
                assert_eq!(d.kind, prefill);
                assert_eq!(d.active_ranks, [true, false, false, true]);
            }

            // Closed waves and non-runnable pairs keep the old prefill turn.
            let mut control = reports.clone();
            for r in &mut control {
                r.continuous = false;
            }
            assert_eq!(step(&mut control).kind, prefill);
            control = reports.clone();
            control[1].split_tokens = 0;
            if cap == 0 {
                assert_eq!(step(&mut control).kind, prefill);
            } else {
                // The independent fleet stall is due even without a masked
                // demand estimate. Do not suppress its runnable verifier.
                assert_eq!(step(&mut control).graph, VERIFY);
            }
            control = reports.clone();
            control[3].max_split_tokens = 7;
            assert_eq!(step(&mut control).kind, prefill);
            control = reports.clone();
            control[1].masked_verifiers = Some(Arc::from([]));
            assert_eq!(step(&mut control).kind, prefill);

            reports[2].decode_graph = Some("decode2".into());
            reports[2].decode_lanes = 2;
            reports[2].decode_tokens = 2;
            reports[2].decode_waited = 1;
            let dense = step(&mut reports);
            assert_eq!(dense.active_ranks, [false, false, true, false]);
            if cap == 0 {
                assert_eq!(dense.kind, DpEpStepKind::Decode);
            } else {
                assert_eq!(
                    dense.per_rank_actions[2],
                    DpEpRankAction::Decode("decode2".into())
                );
            }
            reports[2].decode_waited = 0;
            let split = step(&mut reports);
            assert_eq!(split.graph, VERIFY);
            assert_eq!(split.active_ranks, [false, true, false, false]);
            // The continuously offered prefill runs again after the paired turn.
            assert_eq!(step(&mut reports).kind, prefill);
        }
    }

    #[test]
    fn dp_ep_hetero_prefill_excludes_masked_spec_owner() {
        use crate::rank_group::{
            decide_dp_ep_step, DpEpPrefillCandidate, DpEpRankAction, DpEpRankStepReport,
        };
        let mut reports = [0, 1, 1].map(|spec_lanes| DpEpRankStepReport {
            spec_lanes,
            ep_hetero_recv_tokens: 1024,
            spec_width_one_graph: Some("speculative1x1".into()),
            zero_live_full_main_graph: Some("decode1".into()),
            ..Default::default()
        });
        reports[0].prefill_candidates.push(DpEpPrefillCandidate {
            graph: "prefill128".into(),
            tokens: 8,
            capacity: 128,
            native: true,
            complete: true,
        });
        reports[1].masked_verifiers = Some(Arc::from([]));
        reports[1].native_masked_spec = true;
        let mixed = decide_dp_ep_step(&reports);
        assert_eq!(
            mixed.per_rank_actions,
            [
                DpEpRankAction::Prefill("prefill128".into()),
                DpEpRankAction::ZeroLive("decode1".into()),
                DpEpRankAction::SpecWidthOne("speculative1x1".into()),
            ]
        );
    }

    fn c64_split_ladder() -> Arc<[crate::mtp_serve::NamedSpecGraph]> {
        [
            (1, 4),
            (1, 8),
            (2, 7),
            (2, 16),
            (4, 13),
            (4, 32),
            (6, 18),
            (6, 48),
            (8, 24),
            (8, 64),
            (12, 35),
            (12, 58),
            (12, 96),
            (16, 47),
            (16, 78),
            (16, 128),
        ]
        .map(|(batch, packed)| crate::mtp_serve::NamedSpecGraph {
            name: format!("packed-verify{batch}x8-drafts7-tokens{packed}"),
            graph: ember_core::mtp::SpecGraph {
                batch,
                width: 8,
                drafts: 7,
                packed,
            },
            device_prefix: true,
            draft_bindings: false,
            state_rows_per_request: 8,
            draft_cursor_lag: None,
        })
        .into()
    }

    struct DynamicSplitWorld {
        policy: Arc<std::sync::Mutex<crate::dp_ep_spec_policy::DpEpSpecPolicy>>,
        ladder: Arc<[crate::mtp_serve::NamedSpecGraph]>,
        rank_lanes: [crate::dp_ep_spec_policy::DpEpRankSpecLanes; 4],
        last_obs: [Option<crate::dp_ep_spec_policy::DpEpSpecStepObs>; 4],
        step: u64,
    }

    impl DynamicSplitWorld {
        fn new(ladder: Arc<[crate::mtp_serve::NamedSpecGraph]>) -> Self {
            Self {
                policy: Arc::new(std::sync::Mutex::new(
                    crate::dp_ep_spec_policy::DpEpSpecPolicy::default(),
                )),
                ladder,
                rank_lanes: Default::default(),
                last_obs: Default::default(),
                step: 1,
            }
        }

        fn run(
            &mut self,
            rank_lanes: [usize; 4],
            rounds: usize,
            hazards_by_batch: &[(usize, f64)],
            walls: &[(usize, usize, u64)],
        ) -> Vec<(usize, usize)> {
            use crate::dp_ep_spec_policy::{DpEpLaneHazard, DpEpLaneHazards, DpEpSpecStepObs};
            use crate::rank_group::{decide_dp_ep_step, DpEpRankStepReport, DpEpStepKind};

            fn draw(step: u64, rank: usize, slot: usize, depth: usize) -> f64 {
                let mut x =
                    (step << 24) ^ ((rank as u64) << 18) ^ ((slot as u64) << 6) ^ depth as u64;
                x = x.wrapping_add(0x9e3779b97f4a7c15);
                x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
                let x = x ^ (x >> 31);
                (x >> 11) as f64 / (1u64 << 53) as f64
            }

            let mut choices = Vec::with_capacity(rounds);
            for _ in 0..rounds {
                let reports: Vec<DpEpRankStepReport> = (0..4)
                    .map(|rank| {
                        let lanes = rank_lanes[rank];
                        let mut hazards = DpEpLaneHazards::default();
                        for slot in 0..lanes {
                            let (succ, trials) = self.rank_lanes[rank].get(slot as i64, 1);
                            hazards.push(DpEpLaneHazard::split(8, succ, trials));
                        }
                        DpEpRankStepReport {
                            world_step: self.step,
                            spec_lanes: lanes,
                            split_tokens: lanes.saturating_mul(8),
                            masked_verifiers: (rank == 0).then(|| Arc::clone(&self.ladder)),
                            spec_adaptive: true,
                            spec_lane_hazards: hazards,
                            last_spec_obs: self.last_obs[rank].take(),
                            spec_policy: (rank == 0).then(|| Arc::clone(&self.policy)),
                            ..Default::default()
                        }
                    })
                    .collect();
                let decision = decide_dp_ep_step(&reports);
                assert_eq!(decision.kind, DpEpStepKind::Speculative);
                let elected = self
                    .ladder
                    .iter()
                    .find(|g| g.name == decision.graph)
                    .expect("elected graph must be a signed split verifier");
                let batch = elected.graph.batch;
                let packed = elected.graph.packed;
                choices.push((batch, packed));

                let hazard = hazards_by_batch
                    .iter()
                    .find(|&&(b, _)| b == batch)
                    .map_or(0.72, |&(_, h)| h);
                let wall_us = walls
                    .iter()
                    .find(|&&(b, p, _)| b == batch && p == packed)
                    .expect("elected split wall")
                    .2;
                for (rank, &rank_count) in rank_lanes.iter().enumerate() {
                    let lanes = rank_count.min(batch);
                    let offered = if lanes > 0 {
                        (packed / lanes).saturating_sub(1).min(7)
                    } else {
                        0
                    };
                    let mut emitted = 0;
                    let mut accepted_sum = 0u64;
                    let mut trials_sum = 0u64;
                    for slot in 0..lanes {
                        let mut accepted = 0;
                        for depth in 0..offered {
                            if draw(self.step, rank, slot, depth) >= hazard {
                                break;
                            }
                            accepted += 1;
                        }
                        let (a, t) =
                            self.rank_lanes[rank].observe(slot as i64, 1, offered, accepted);
                        emitted += 1 + accepted;
                        accepted_sum += u64::from(a);
                        trials_sum += u64::from(t);
                    }
                    self.last_obs[rank] = Some(DpEpSpecStepObs {
                        world_step: self.step,
                        split: true,
                        batch,
                        packed,
                        executed_packed: None,
                        submitted_lanes: lanes,
                        emitted_tokens: emitted,
                        offered_trials: trials_sum as u32,
                        accepted_drafts: accepted_sum as u32,
                        wall_us,
                        steady: true,
                    });
                }
                self.step += 1;
            }
            choices
        }
    }

    #[test]
    fn dp_ep_split_b6_and_b8_escape_to_b12_when_native_acceptance_collapses() {
        let walls = [
            (6, 48, 23_100),
            (6, 18, 19_500),
            (8, 64, 22_900),
            (8, 24, 19_500),
            (12, 96, 26_600),
            (12, 58, 32_000),
            (16, 128, 34_000),
            (16, 78, 38_000),
        ];
        let collapsed = [(6, 0.40), (8, 0.45), (12, 0.73), (16, 0.73)];

        for (label, lanes, min_b12) in [
            ("C16 uniform B6", [6, 6, 6, 6], 260),
            ("C16 skewed 5-4-4-3", [5, 4, 4, 3], 255),
            ("C32 uniform B8", [8, 8, 8, 8], 260),
        ] {
            let mut world = DynamicSplitWorld::new(c64_split_ladder());
            let choices = world.run(lanes, 300, &collapsed, &walls);
            let b12_settled = choices[20..].iter().filter(|&&c| c == (12, 96)).count();
            let policy = world.policy.lock().unwrap();
            assert!(
                b12_settled >= min_b12,
                "{label}: expected >= {min_b12}/280 settled B12/P96 split escapes, got {b12_settled}"
            );
            assert!(
                policy.pop_hazard_for(true) > 0.65,
                "{label}: full-budget split B12 must repair split pop_h, got {}",
                policy.pop_hazard_for(true)
            );
            assert!(
                (policy.pop_hazard_for(false) - 0.80).abs() < 1e-9,
                "{label}: split rounds must not move fused pop_h, got {}",
                policy.pop_hazard_for(false)
            );
            let fleet: usize = lanes.iter().sum();
            let lb = crate::dp_ep_spec_policy::spec_load_bucket(fleet, 12, 4);
            assert!(policy.split_steady_samples(12, 96, lb) >= 4);
            assert_eq!(policy.steady_samples(12, 96, lb), 0);
        }
    }

    #[test]
    fn dp_ep_split_stays_on_healthy_native_b6_and_b8() {
        let walls = [
            (6, 48, 21_500),
            (6, 18, 19_500),
            (8, 64, 22_900),
            (8, 24, 19_500),
            (12, 96, 26_600),
            (12, 58, 32_000),
            (16, 128, 34_000),
            (16, 78, 38_000),
        ];
        let healthy = [(6, 0.72), (8, 0.72), (12, 0.72), (16, 0.72)];

        for (lanes, native) in [([6, 6, 6, 6], (6, 48)), ([8, 8, 8, 8], (8, 64))] {
            let mut world = DynamicSplitWorld::new(c64_split_ladder());
            let choices = world.run(lanes, 300, &healthy, &walls);
            let native_settled = choices[20..].iter().filter(|&&c| c == native).count();
            assert!(
                native_settled >= 260,
                "healthy native {native:?} must win >= 260/280 settled split steps, got {native_settled}"
            );
        }
    }

    #[test]
    fn dp_ep_split_c64_adaptive_p_selects_faster_tighter_verifier_rung() {
        let walls = [(16, 128, 55_000), (16, 78, 34_000), (16, 47, 24_000)];
        let moderate = [(16, 0.55)];
        let mut world = DynamicSplitWorld::new(c64_split_ladder());
        let choices = world.run([16, 16, 16, 16], 300, &moderate, &walls);
        let tighter_settled = choices[20..]
            .iter()
            .filter(|&&(b, p)| b == 16 && p < 128)
            .count();
        assert!(
            tighter_settled >= 250,
            "C64 masked split wave must elect tighter higher-rate P rung, got {tighter_settled}/280"
        );
    }

    #[test]
    fn dp_ep_split_and_fused_observations_stay_isolated_in_shared_policy() {
        use crate::dp_ep_spec_policy::{DpEpSpecPolicy, DpEpSpecStepObs};
        use crate::rank_group::DpEpRankStepReport;

        let mut policy = DpEpSpecPolicy::default();
        for step in 1..=8u64 {
            let is_split = step % 2 == 0;
            let wall_us = if is_split { 27_000 } else { 18_000 };
            let reports: [DpEpRankStepReport; 4] = std::array::from_fn(|_| DpEpRankStepReport {
                last_spec_obs: Some(DpEpSpecStepObs {
                    world_step: step,
                    split: is_split,
                    batch: 12,
                    packed: 96,
                    executed_packed: None,
                    submitted_lanes: 6,
                    emitted_tokens: 18,
                    offered_trials: 18,
                    accepted_drafts: 12,
                    wall_us,
                    steady: true,
                }),
                ..Default::default()
            });
            policy.ingest_observations(&reports);
        }
        assert_eq!(policy.steady_samples(12, 96, 2), 4);
        assert_eq!(policy.split_steady_samples(12, 96, 2), 4);
        assert_eq!(policy.median_wall_us(12, 96, 2), Some(18_000));
        assert_eq!(policy.split_median_wall_us(12, 96, 2), Some(27_000));

        // Mismatched split flags across ranks at one step are rejected without
        // polluting either fused or split medians.
        let mut mixed: [DpEpRankStepReport; 4] = std::array::from_fn(|rank| DpEpRankStepReport {
            last_spec_obs: Some(DpEpSpecStepObs {
                world_step: 9,
                split: rank == 0,
                batch: 12,
                packed: 96,
                executed_packed: None,
                submitted_lanes: 6,
                emitted_tokens: 18,
                offered_trials: 18,
                accepted_drafts: 12,
                wall_us: 99_000,
                steady: true,
            }),
            ..Default::default()
        });
        policy.ingest_observations(&mixed);
        assert_eq!(policy.steady_samples(12, 96, 2), 4);
        assert_eq!(policy.split_steady_samples(12, 96, 2), 4);
        mixed[0].last_spec_obs = None;
        policy.ingest_observations(&mixed);
        assert_eq!(policy.steady_samples(12, 96, 2), 4);
        assert_eq!(policy.split_steady_samples(12, 96, 2), 4);
    }

    #[test]
    fn dp_ep_split_respects_deterministic_cap_overflow_device_prefix_and_dense_due_guards() {
        use crate::dp_ep_schedule::DP_EP_MAX_PREFILL_STREAK;
        use crate::dp_ep_spec_policy::{DpEpLaneHazard, DpEpLaneHazards, DpEpSpecPolicy};
        use crate::rank_group::{
            decide_dp_ep_step, DpEpPrefillCandidate, DpEpRankStepReport, DpEpStepKind,
        };

        // Pre-train a policy where B12/P96 beats collapsed B6/P48 decisively.
        let walls = [
            (6, 48, 23_100),
            (6, 18, 19_500),
            (8, 64, 22_900),
            (12, 96, 26_600),
            (12, 58, 32_000),
        ];
        let mut trained = DynamicSplitWorld::new(c64_split_ladder());
        let _ = trained.run(
            [6, 6, 6, 6],
            40,
            &[(6, 0.35), (8, 0.40), (12, 0.75)],
            &walls,
        );

        let ladder = c64_split_ladder();
        let make_hazards = |lanes: usize| {
            let mut h = DpEpLaneHazards::default();
            for _ in 0..lanes {
                h.push(DpEpLaneHazard::split(8, 10.0, 20.0));
            }
            h
        };
        let make_c16 = |adaptive: bool, max_split: usize| -> [DpEpRankStepReport; 4] {
            std::array::from_fn(|rank| DpEpRankStepReport {
                world_step: 50,
                spec_lanes: 6,
                split_tokens: 48,
                max_split_tokens: max_split,
                masked_verifiers: (rank == 0).then(|| Arc::clone(&ladder)),
                spec_adaptive: adaptive,
                spec_lane_hazards: make_hazards(6),
                spec_policy: (rank == 0).then(|| Arc::clone(&trained.policy)),
                ..Default::default()
            })
        };

        // Sanity check: adaptive unbounded wave elects B12/P96.
        assert_eq!(
            decide_dp_ep_step(&make_c16(true, 0)).graph,
            "packed-verify12x8-drafts7-tokens96"
        );
        // 1. `--deterministic` / non-adaptive on any active rank stays on native B6/P48.
        let mut det = make_c16(true, 0);
        det[2].spec_adaptive = false;
        assert_eq!(
            decide_dp_ep_step(&det).graph,
            "packed-verify6x8-drafts7-tokens48"
        );
        // 2. Tight `max_split_tokens` cap prevents widening past the cap.
        let capped = decide_dp_ep_step(&make_c16(true, 64));
        assert_ne!(capped.graph, "packed-verify12x8-drafts7-tokens96");
        let capped_p = ladder
            .iter()
            .find(|g| g.name == capped.graph)
            .expect("capped verifier")
            .graph
            .packed;
        assert!(capped_p <= 64);
        // 3. Overflow (`max_spec_lanes > max_batch`) returns widest partial verifier
        //    without mutating a fresh policy.
        let fresh_overflow = Arc::new(std::sync::Mutex::new(DpEpSpecPolicy::default()));
        let overflow_reports: [DpEpRankStepReport; 4] =
            std::array::from_fn(|rank| DpEpRankStepReport {
                world_step: 1,
                spec_lanes: if rank == 0 { 20 } else { 4 },
                split_tokens: if rank == 0 { 160 } else { 32 },
                masked_verifiers: (rank == 0).then(|| Arc::clone(&ladder)),
                spec_adaptive: true,
                spec_lane_hazards: make_hazards(if rank == 0 { 20 } else { 4 }),
                spec_policy: (rank == 0).then(|| Arc::clone(&fresh_overflow)),
                ..Default::default()
            });
        assert_eq!(
            decide_dp_ep_step(&overflow_reports).graph,
            "packed-verify16x8-drafts7-tokens128"
        );
        {
            let p = fresh_overflow.lock().unwrap();
            assert!(!p.has_pending());
            assert_eq!(p.rung_count(), 0);
            assert_eq!(p.refresh_counter_count(), 0);
        }
        // 4. `MaskedDue && dense_due` serves dense Decode without advancing
        //    adaptive split policy state.
        let fresh_dense = Arc::new(std::sync::Mutex::new(DpEpSpecPolicy::default()));
        let mut dense_due_reports: [DpEpRankStepReport; 4] =
            std::array::from_fn(|rank| DpEpRankStepReport {
                world_step: 1,
                continuous: true,
                spec_lanes: 6,
                split_tokens: 48,
                masked_verifiers: (rank == 0).then(|| Arc::clone(&ladder)),
                masked_prefill_streak: if rank == 0 {
                    DP_EP_MAX_PREFILL_STREAK
                } else {
                    0
                },
                spec_adaptive: true,
                spec_lane_hazards: make_hazards(6),
                spec_policy: (rank == 0).then(|| Arc::clone(&fresh_dense)),
                ..Default::default()
            });
        dense_due_reports[1]
            .prefill_candidates
            .push(DpEpPrefillCandidate {
                graph: "prefill128".into(),
                tokens: 64,
                capacity: 128,
                native: true,
                complete: true,
            });
        dense_due_reports[2].decode_lanes = 2;
        dense_due_reports[2].decode_tokens = 2;
        dense_due_reports[2].decode_graph = Some("decode2".into());
        dense_due_reports[2].decode_waited = 1;
        let dense_dec = decide_dp_ep_step(&dense_due_reports);
        assert_eq!(dense_dec.kind, DpEpStepKind::Decode);
        {
            let p = fresh_dense.lock().unwrap();
            assert!(!p.has_pending());
            assert_eq!(p.rung_count(), 0);
            assert_eq!(p.refresh_counter_count(), 0);
        }
        // 5. Non-`device_prefix` tighter native split verifier is skipped during
        //    tighter-P exploration while batch-up remains eligible.
        let no_prefix_tight: Arc<[_]> = [(6, 18, false), (6, 48, true), (12, 96, true)]
            .map(
                |(batch, packed, device_prefix)| crate::mtp_serve::NamedSpecGraph {
                    name: format!("packed-verify{batch}x8-drafts7-tokens{packed}"),
                    graph: ember_core::mtp::SpecGraph {
                        batch,
                        width: 8,
                        drafts: 7,
                        packed,
                    },
                    device_prefix,
                    draft_bindings: false,
                    state_rows_per_request: 8,
                    draft_cursor_lag: None,
                },
            )
            .into();
        let mut world = DynamicSplitWorld::new(no_prefix_tight);
        let choices = world.run(
            [6, 6, 6, 6],
            40,
            &[(6, 0.40), (12, 0.73)],
            &[(6, 48, 23_100), (6, 18, 12_000), (12, 96, 26_600)],
        );
        assert!(
            choices.iter().all(|&c| c != (6, 18)),
            "non-device_prefix tighter verifier must never be explored"
        );
        assert!(
            choices[12..].iter().filter(|&&c| c == (12, 96)).count() >= 24,
            "full-budget batch-up must still escape collapsed B6/P48"
        );
    }

    #[test]
    fn coupled_dp_ep_split_outer_and_midpoint_eliminates_c64_p128_lockout_and_b6_thrash() {
        use crate::dp_ep_spec_policy::{DpEpLaneHazard, DpEpLaneHazards, DpEpSpecStepObs};
        use crate::mtp_serve::dp_ep_split_depth::{
            DpEpSplitMidpointBid, DpEpSplitRankOutcome, DpEpSplitWorldController,
        };
        use crate::mtp_serve::split_depth::{SplitDepthController, SplitLaneInput};
        use crate::rank_group::{decide_dp_ep_step, DpEpRankStepReport, DpEpStepKind};

        fn draw(seed: u64, step: u64, rank: usize, slot: usize, depth: usize) -> f64 {
            let mut x =
                seed ^ (step << 24) ^ ((rank as u64) << 18) ^ ((slot as u64) << 6) ^ depth as u64;
            x = x.wrapping_add(0x9e3779b97f4a7c15);
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
            let x = x ^ (x >> 31);
            (x >> 11) as f64 / (1u64 << 53) as f64
        }

        let ladder: Arc<[crate::mtp_serve::NamedSpecGraph]> = [
            (6, 7),
            (6, 18),
            (6, 48),
            (8, 9),
            (8, 24),
            (8, 64),
            (12, 13),
            (12, 35),
            (12, 58),
            (12, 96),
            (16, 17),
            (16, 28),
            (16, 47),
            (16, 78),
            (16, 128),
        ]
        .map(|(batch, packed)| crate::mtp_serve::NamedSpecGraph {
            name: format!("packed-verify{batch}x8-drafts7-tokens{packed}"),
            graph: ember_core::mtp::SpecGraph {
                batch,
                width: 8,
                drafts: 7,
                packed,
            },
            device_prefix: true,
            draft_bindings: false,
            state_rows_per_request: 8,
            draft_cursor_lag: None,
        })
        .into();

        #[allow(clippy::too_many_arguments)]
        fn simulate(
            ladder: &Arc<[crate::mtp_serve::NamedSpecGraph]>,
            rank_lanes: [usize; 4],
            rounds: usize,
            spec_split_midpoint: bool,
            batch_hazards: &[(usize, f64, f64)],
            walls: &[(usize, usize, u64)],
        ) -> (f64, std::collections::BTreeMap<(usize, usize), usize>) {
            let policy = Arc::new(std::sync::Mutex::new(
                crate::dp_ep_spec_policy::DpEpSpecPolicy::default(),
            ));
            let mut midpoint = DpEpSplitWorldController::new(4);
            let mut local_depth: [SplitDepthController; 4] =
                std::array::from_fn(|_| SplitDepthController::new());
            let mut rank_trackers: [crate::dp_ep_spec_policy::DpEpRankSpecLanes; 4] =
                Default::default();
            let mut last_obs: [Option<DpEpSpecStepObs>; 4] = Default::default();
            let mut total_tokens = 0usize;
            let mut total_wall_us = 0u64;
            let mut outer_counts: std::collections::BTreeMap<(usize, usize), usize> =
                Default::default();

            for step in 1..=rounds as u64 {
                let reports: Vec<DpEpRankStepReport> = (0..4)
                    .map(|rank| {
                        let lanes = rank_lanes[rank];
                        let mut hazards = DpEpLaneHazards::default();
                        for slot in 0..lanes {
                            let (succ, trials) = rank_trackers[rank].get(slot as i64, 1);
                            hazards.push(DpEpLaneHazard::split(8, succ, trials));
                        }
                        DpEpRankStepReport {
                            world_step: step,
                            spec_lanes: lanes,
                            split_tokens: lanes.saturating_mul(8),
                            masked_verifiers: (rank == 0).then(|| Arc::clone(ladder)),
                            spec_adaptive: true,
                            spec_split_midpoint,
                            spec_lane_hazards: hazards,
                            last_spec_obs: last_obs[rank].take(),
                            spec_policy: (rank == 0).then(|| Arc::clone(&policy)),
                            ..Default::default()
                        }
                    })
                    .collect();
                let decision = decide_dp_ep_step(&reports);
                assert_eq!(decision.kind, DpEpStepKind::Speculative);
                let elected = ladder.iter().find(|g| g.name == decision.graph).unwrap();
                let batch = elected.graph.batch;
                let outer_p = elected.graph.packed;
                let packeds: Vec<usize> = ladder
                    .iter()
                    .filter(|g| g.graph.batch == batch && g.graph.packed <= outer_p)
                    .map(|g| g.graph.packed)
                    .collect();
                let &(_, h_low, h_high) =
                    batch_hazards.iter().find(|&&(b, _, _)| b == batch).unwrap();
                let base_c = if draw(0x1234, step, 0, 0, 0) < 0.50 {
                    h_high
                } else {
                    h_low
                };
                let mut rank_confs: [Vec<[f32; 7]>; 4] = Default::default();
                let mut bids = Vec::with_capacity(4);
                for rank in 0..4 {
                    let lanes = rank_lanes[rank].min(batch);
                    if lanes == 0 {
                        bids.push(DpEpSplitMidpointBid::idle(batch, outer_p, true));
                        continue;
                    }
                    let mut confs = Vec::with_capacity(lanes);
                    for slot in 0..lanes {
                        let mut row = [0.0f32; 7];
                        for (d, dst) in row.iter_mut().enumerate() {
                            let jitter = (draw(0x5678, step, rank, slot, d) - 0.5) * 0.08;
                            *dst = (base_c + jitter).clamp(0.05, 0.99) as f32;
                        }
                        confs.push(row);
                    }
                    let inputs: Vec<SplitLaneInput<'_>> = (0..lanes)
                        .map(|slot| SplitLaneInput {
                            slot,
                            generation: 1,
                            ceiling: 8,
                            confidence: &confs[slot],
                        })
                        .collect();
                    let (expected_at, delta_e) =
                        local_depth[rank].causal_rung_matrix(&inputs, &packeds);
                    bids.push(DpEpSplitMidpointBid::active(
                        batch,
                        outer_p,
                        &inputs,
                        &packeds,
                        expected_at,
                        delta_e,
                    ));
                    rank_confs[rank] = confs;
                }
                let exec_p = midpoint.elect(&bids, step).packed;
                let wall_us = walls
                    .iter()
                    .find(|&&(b, p, _)| b == batch && p == exec_p)
                    .unwrap()
                    .2;
                let mut step_emit = 0usize;
                for rank in 0..4 {
                    let lanes = rank_lanes[rank].min(batch);
                    let offered_each = if lanes > 0 {
                        (exec_p / lanes).saturating_sub(1).min(7)
                    } else {
                        0
                    };
                    let mut rank_emit = 0usize;
                    let mut acc_sum = 0u64;
                    let mut tri_sum = 0u64;
                    let mut outcomes = Vec::with_capacity(lanes);
                    for (slot, conf_row) in rank_confs[rank].iter().enumerate().take(lanes) {
                        let mut acc = 0usize;
                        for (d, &c) in conf_row.iter().enumerate().take(offered_each) {
                            if draw(0x9abc, step, rank, slot, d) >= c as f64 {
                                break;
                            }
                            acc += 1;
                        }
                        let (a, t) = rank_trackers[rank].observe(slot as i64, 1, offered_each, acc);
                        acc_sum += u64::from(a);
                        tri_sum += u64::from(t);
                        rank_emit += 1 + acc;
                        outcomes.push(crate::mtp_serve::split_depth::SplitLaneOutcome {
                            slot,
                            generation: 1,
                            offered: offered_each,
                            accepted: acc,
                            confidence: &conf_row[..offered_each],
                            survival: None,
                        });
                    }
                    local_depth[rank].observe_round(
                        batch,
                        exec_p,
                        wall_us / 2,
                        100,
                        wall_us / 2,
                        true,
                        rank_emit,
                        &outcomes,
                    );
                    step_emit += rank_emit;
                    midpoint.record_outcome(
                        rank,
                        DpEpSplitRankOutcome {
                            world_step: step,
                            batch,
                            packed: exec_p,
                            submitted_lanes: lanes,
                            emitted_tokens: rank_emit,
                            wall_us,
                            steady: true,
                        },
                    );
                    last_obs[rank] = Some(DpEpSpecStepObs {
                        world_step: step,
                        split: true,
                        batch,
                        packed: outer_p,
                        executed_packed: (exec_p < outer_p).then_some(exec_p),
                        submitted_lanes: lanes,
                        emitted_tokens: rank_emit,
                        offered_trials: tri_sum as u32,
                        accepted_drafts: acc_sum as u32,
                        wall_us,
                        steady: true,
                    });
                }
                if step > 20 {
                    total_tokens += step_emit;
                    total_wall_us += wall_us;
                    *outer_counts.entry((batch, outer_p)).or_insert(0) += 1;
                }
            }
            (
                total_tokens as f64 / (total_wall_us as f64 * 1e-6),
                outer_counts,
            )
        }

        // 1. C64 bimodal confidence: midpoint-aware outer policy keeps full P128
        //    ceiling on 100% of rounds so midpoint never gets locked out of P128
        //    on high-confidence steps.
        let w_c64 = [
            (16, 17, 17_000),
            (16, 28, 18_500),
            (16, 47, 20_500),
            (16, 78, 25_000),
            (16, 128, 33_000),
        ];
        let (tok_old, outer_old) = simulate(
            &ladder,
            [16, 16, 16, 16],
            220,
            false,
            &[(16, 0.35, 0.90)],
            &w_c64,
        );
        let (tok_new, outer_new) = simulate(
            &ladder,
            [16, 16, 16, 16],
            220,
            true,
            &[(16, 0.35, 0.90)],
            &w_c64,
        );
        assert_eq!(outer_new.get(&(16, 128)).copied(), Some(200));
        assert!(
            outer_old.get(&(16, 128)).copied().unwrap_or(0) < 160,
            "control should exhibit P128 outer lockouts: {outer_old:?}"
        );
        assert!(
            tok_new > tok_old * 1.05,
            "midpoint-aware C64 should beat decoupled outer P narrowing: new={tok_new:.1} old={tok_old:.1}"
        );

        // 2. C16 [6,4,4,2]: escapes collapsed B6 to B12/P96 (>95% of steady steps)
        //    and holds healthy native B6/P48 (>90% of steady steps) without thrash.
        let w_b6_b12 = [
            (6, 7, 12_500),
            (6, 18, 15_000),
            (6, 48, 23_100),
            (8, 9, 13_000),
            (8, 24, 16_000),
            (8, 64, 22_900),
            (12, 13, 15_000),
            (12, 35, 20_000),
            (12, 58, 23_500),
            (12, 96, 26_600),
        ];
        let (_, collapsed_outer) = simulate(
            &ladder,
            [6, 4, 4, 2],
            220,
            true,
            &[(6, 0.30, 0.42), (8, 0.32, 0.45), (12, 0.50, 0.88)],
            &w_b6_b12,
        );
        assert!(
            collapsed_outer.get(&(12, 96)).copied().unwrap_or(0) >= 190,
            "collapsed B6 must cleanly escape to B12/P96: {collapsed_outer:?}"
        );
        let (_, healthy_outer) = simulate(
            &ladder,
            [6, 4, 4, 2],
            220,
            true,
            &[(6, 0.50, 0.88), (8, 0.50, 0.88), (12, 0.50, 0.88)],
            &w_b6_b12,
        );
        assert!(
            healthy_outer.get(&(6, 48)).copied().unwrap_or(0) >= 180,
            "healthy B6 must stay stable without cross-batch thrash: {healthy_outer:?}"
        );
    }

    #[test]
    #[ignore = "CPU microbenchmark; run in release mode"]
    fn dp_ep_split_election_cpu_cost() {
        use crate::dp_ep_spec_policy::{DpEpLaneHazard, DpEpLaneHazards};
        use crate::rank_group::{decide_dp_ep_step, DpEpRankStepReport};

        let ladder = c64_split_ladder();
        for (label, lanes, midpoint_aware, walls) in [
            (
                "C16 B6->B12 (non-midpoint)",
                6usize,
                false,
                &[
                    (6, 48, 23_100),
                    (6, 18, 19_500),
                    (8, 64, 22_900),
                    (12, 96, 26_600),
                    (12, 58, 32_000),
                ][..],
            ),
            (
                "C16 B6->B12 (midpoint-aware)",
                6usize,
                true,
                &[
                    (6, 48, 23_100),
                    (6, 18, 19_500),
                    (8, 64, 22_900),
                    (12, 96, 26_600),
                    (12, 58, 32_000),
                ][..],
            ),
            (
                "C64 B16 (non-midpoint 3-rung)",
                16usize,
                false,
                &[(16, 128, 55_000), (16, 78, 34_000), (16, 47, 24_000)][..],
            ),
            (
                "C64 B16 (midpoint-aware fast path)",
                16usize,
                true,
                &[(16, 128, 55_000), (16, 78, 34_000), (16, 47, 24_000)][..],
            ),
        ] {
            let mut world = DynamicSplitWorld::new(Arc::clone(&ladder));
            let _ = world.run(
                [lanes; 4],
                40,
                &[(6, 0.40), (8, 0.45), (12, 0.73), (16, 0.55)],
                walls,
            );
            let mut hazards = DpEpLaneHazards::default();
            for _ in 0..lanes {
                hazards.push(DpEpLaneHazard::split(8, 18.0, 25.0));
            }
            let reports: [DpEpRankStepReport; 4] = std::array::from_fn(|rank| DpEpRankStepReport {
                world_step: 100,
                spec_lanes: lanes,
                split_tokens: lanes * 8,
                masked_verifiers: (rank == 0).then(|| Arc::clone(&ladder)),
                spec_adaptive: true,
                spec_split_midpoint: midpoint_aware,
                spec_lane_hazards: hazards.clone(),
                spec_policy: (rank == 0).then(|| Arc::clone(&world.policy)),
                ..Default::default()
            });
            let iters = 100_000u64;
            let start = std::time::Instant::now();
            let mut acc = 0usize;
            for _ in 0..iters {
                let d = decide_dp_ep_step(&reports);
                acc = acc.wrapping_add(d.graph.len());
            }
            let ns = start.elapsed().as_nanos() as f64 / iters as f64;
            eprintln!("dp_ep_split_election_cpu_cost[{label}]: {ns:.1} ns/step (acc={acc})");
        }
    }

    #[test]
    fn pre_phase1_forced_midpoint_verifier_bypasses_single_candidate_and_ceiling_cap() {
        use crate::mtp_serve::dp_ep_split_depth::{DpEpSplitMidpointBid, DpEpSplitWorldController};
        use crate::mtp_serve::split_depth::{SplitLaneInput, SplitVerifyReason};
        use crate::mtp_serve::NamedSpecGraph;
        use crate::rank_group::{decide_dp_ep_step, DpEpRankStepReport, DpEpStepKind};

        let make_ladder = |rows: &[(usize, usize, bool)]| -> Arc<[NamedSpecGraph]> {
            rows.iter()
                .map(|&(batch, packed, device_prefix)| NamedSpecGraph {
                    name: format!("packed-verify{batch}x8-drafts7-tokens{packed}"),
                    graph: ember_core::mtp::SpecGraph {
                        batch,
                        width: 8,
                        drafts: 7,
                        packed,
                    },
                    device_prefix,
                    draft_bindings: false,
                    state_rows_per_request: 8,
                    draft_cursor_lag: None,
                })
                .collect::<Vec<_>>()
                .into()
        };

        // 1. C256 steady wave (`B=64`, `P in {65, 128}`): 64 drafting lanes/rank
        //    gives `first_draft_floor = 128 > 65`, pruning `P=65` before Phase 1.
        let c256_ladder = make_ladder(&[(64, 65, true), (64, 128, true)]);
        let c256_reports: [DpEpRankStepReport; 4] =
            std::array::from_fn(|rank| DpEpRankStepReport {
                spec_lanes: 64,
                split_tokens: 64 * 8,
                split_submitted_lanes: 64,
                split_first_draft_floor: 128,
                split_bounds_shape: Some((8, 8)),
                masked_verifiers: (rank == 0).then(|| Arc::clone(&c256_ladder)),
                spec_split_midpoint: true,
                ..Default::default()
            });
        let d_c256 = decide_dp_ep_step(&c256_reports);
        assert_eq!(d_c256.kind, DpEpStepKind::Speculative);
        assert_eq!(d_c256.graph, "packed-verify64x8-drafts7-tokens128");
        assert_eq!(
            d_c256.split_midpoint_verify.as_deref(),
            Some("packed-verify64x8-drafts7-tokens128")
        );
        // Verify exact match with `DpEpSplitWorldController::elect`.
        let mut ctrl = DpEpSplitWorldController::new(4);
        let conf = [0.5_f32; 7];
        let lanes64: Vec<SplitLaneInput<'_>> = (0..64)
            .map(|slot| SplitLaneInput {
                slot,
                generation: 1,
                ceiling: 8,
                confidence: &conf,
            })
            .collect();
        let bids: Vec<DpEpSplitMidpointBid> = (0..4)
            .map(|_| {
                DpEpSplitMidpointBid::active(
                    64,
                    128,
                    &lanes64,
                    &[65, 128],
                    [0.0; crate::mtp_serve::dp_ep_split_depth::MAX_DP_EP_SPLIT_RUNGS],
                    [0.0; crate::mtp_serve::dp_ep_split_depth::MAX_DP_EP_SPLIT_PAIRS],
                )
            })
            .collect();
        let elected = ctrl.elect(&bids, 1);
        assert_eq!(elected.packed, 128);
        assert_eq!(elected.reason, SplitVerifyReason::SingleCandidate);

        // 2. CeilingCap narrowing (`B=4`, `P in {5, 8, 16}`): 3 lanes with ceilings
        //    `[4, 2, 2]` (`total_ceiling=8`, `first_draft_floor=6`) prunes `P=5`
        //    and caps above `P=8`, forcing `P=8` before Phase 1 even if the outer
        //    elected graph is `tokens16`.
        let b4_ladder = make_ladder(&[(4, 5, true), (4, 8, true), (4, 16, true)]);
        let mut b4_reports: [DpEpRankStepReport; 4] =
            std::array::from_fn(|rank| DpEpRankStepReport {
                spec_lanes: if rank == 0 { 3 } else { 0 },
                split_tokens: if rank == 0 { 8 } else { 0 },
                split_submitted_lanes: if rank == 0 { 3 } else { 0 },
                split_first_draft_floor: if rank == 0 { 6 } else { 0 },
                split_bounds_shape: Some((8, 8)),
                masked_verifiers: (rank == 0).then(|| Arc::clone(&b4_ladder)),
                spec_split_midpoint: true,
                ..Default::default()
            });
        let forced_b4 =
            super::forced_midpoint_verifier(&b4_ladder, &b4_ladder[2], &b4_reports).unwrap();
        assert_eq!(forced_b4.name, "packed-verify4x8-drafts7-tokens8");

        // 3. Genuine multi-rung choice (`kept_len >= 2`): raising ceiling to 16
        //    leaves `{8, 16}` both eligible so midpoint confidence stays active.
        b4_reports[0].split_tokens = 16;
        assert!(super::forced_midpoint_verifier(&b4_ladder, &b4_ladder[2], &b4_reports).is_none());

        // 4. B=1 CeilingCap (`P in {2, 4, 8}`, 1 lane with ceiling=2 -> forced `P=2`).
        let b1_ladder = make_ladder(&[(1, 2, true), (1, 4, true), (1, 8, true)]);
        let mut b1_reports: [DpEpRankStepReport; 4] =
            std::array::from_fn(|rank| DpEpRankStepReport {
                spec_lanes: usize::from(rank == 0),
                split_tokens: if rank == 0 { 2 } else { 0 },
                split_submitted_lanes: usize::from(rank == 0),
                split_first_draft_floor: if rank == 0 { 2 } else { 0 },
                split_bounds_shape: Some((8, 8)),
                masked_verifiers: (rank == 0).then(|| Arc::clone(&b1_ladder)),
                spec_split_midpoint: true,
                ..Default::default()
            });
        let forced_b1 =
            super::forced_midpoint_verifier(&b1_ladder, &b1_ladder[2], &b1_reports).unwrap();
        assert_eq!(forced_b1.name, "packed-verify1x8-drafts7-tokens2");
        // Single lane with `ceiling=8` keeps `{2, 4, 8}` open -> `None`.
        b1_reports[0].split_tokens = 8;
        assert!(super::forced_midpoint_verifier(&b1_ladder, &b1_ladder[2], &b1_reports).is_none());

        // 5. Fail-closed checks: `!spec_split_midpoint`, partial-batch truncation,
        //    missing/mismatched `split_bounds_shape`, non-`device_prefix` rung,
        //    and single-verifier family all return `None`.
        let mut no_mid = c256_reports.clone();
        no_mid[3].spec_split_midpoint = false;
        assert!(decide_dp_ep_step(&no_mid).split_midpoint_verify.is_none());

        let mut partial = c256_reports.clone();
        partial[0].spec_lanes = 65; // > batch 64
        assert!(decide_dp_ep_step(&partial).split_midpoint_verify.is_none());

        let mut no_shape = c256_reports.clone();
        no_shape[1].split_bounds_shape = None;
        assert!(decide_dp_ep_step(&no_shape).split_midpoint_verify.is_none());

        let mut bad_shape = c256_reports.clone();
        bad_shape[1].split_bounds_shape = Some((4, 4));
        assert!(decide_dp_ep_step(&bad_shape)
            .split_midpoint_verify
            .is_none());

        let non_dev = make_ladder(&[(64, 65, false), (64, 128, true)]);
        assert!(super::forced_midpoint_verifier(&non_dev, &non_dev[1], &c256_reports).is_none());

        let single = make_ladder(&[(64, 128, true)]);
        assert!(super::forced_midpoint_verifier(&single, &single[0], &c256_reports).is_none());
    }

    #[test]
    fn masked_width_one_and_terminal_packed_prefill_hetero_overlap() {
        use crate::rank_group::{
            decide_dp_ep_step, DpEpPackedPrefill, DpEpPrefillCandidate, DpEpRankAction,
            DpEpRankStepReport, DpEpStepKind,
        };

        let ladder: Arc<[_]> = [crate::mtp_serve::NamedSpecGraph {
            name: "packed-verify8x8-drafts7-tokens32".into(),
            graph: ember_core::mtp::SpecGraph {
                batch: 8,
                width: 8,
                drafts: 7,
                packed: 32,
            },
            device_prefix: true,
            draft_bindings: false,
            state_rows_per_request: 8,
            draft_cursor_lag: None,
        }]
        .into();

        // 1. Masked sibling ranks stay zero-live when `width_one_masked_ok == false`,
        //    and overlap via `SpecWidthOne` once attested+armed (`width_one_masked_ok == true`).
        let mk_masked_single = |armed: bool| {
            let mut reports = [0, 8, 8, 8].map(|spec_lanes| DpEpRankStepReport {
                continuous: true,
                ep_hetero_recv_tokens: 8192,
                spec_lanes,
                split_tokens: spec_lanes * 4,
                masked_verifiers: (spec_lanes > 0).then(|| Arc::clone(&ladder)),
                native_masked_spec: spec_lanes > 0,
                spec_width_one_graph: (spec_lanes > 0 && armed).then(|| "speculative8x1".into()),
                width_one_masked_ok: spec_lanes > 0 && armed,
                zero_live_full_main_graph: Some("decode1".into()),
                ..Default::default()
            });
            reports[0].prefill_candidates.push(DpEpPrefillCandidate {
                graph: "terminal_prefill1024".into(),
                tokens: 1000,
                capacity: 1024,
                native: true,
                complete: true,
            });
            reports
        };

        let unarmed = decide_dp_ep_step(&mk_masked_single(false));
        assert_eq!(
            unarmed.kind,
            DpEpStepKind::Speculative,
            "unarmed masked low-occupancy prefill coalesces behind split verify"
        );
        let mut split_only_reports = mk_masked_single(false);
        for report in &mut split_only_reports {
            if report.spec_lanes > 0 {
                report.native_masked_spec = false;
                report.spec_width_one_graph = Some("speculative8x1".into());
            }
        }
        assert_eq!(
            decide_dp_ep_step(&split_only_reports).kind,
            DpEpStepKind::Speculative,
            "downgraded width-one riders coalesce behind split verify while wait budget remains"
        );
        split_only_reports[0].prefill_waited =
            crate::dp_ep_schedule::DP_EP_COALESCE_SINGLE_OWNER_DECODE_ROUNDS;
        let split_only = decide_dp_ep_step(&split_only_reports);
        assert_eq!(split_only.kind, DpEpStepKind::HeteroMain);
        assert_eq!(
            split_only.per_rank_actions,
            vec![
                DpEpRankAction::Prefill("terminal_prefill1024".into()),
                DpEpRankAction::SpecWidthOne("speculative8x1".into()),
                DpEpRankAction::SpecWidthOne("speculative8x1".into()),
                DpEpRankAction::SpecWidthOne("speculative8x1".into()),
            ],
            "split-only election is not native-mask demand and must retain width-one riders"
        );

        let mut armed_reports = mk_masked_single(true);
        assert_eq!(
            decide_dp_ep_step(&armed_reports).kind,
            DpEpStepKind::Speculative,
            "armed masked width-one riders coalesce behind split verify while wait budget remains"
        );
        armed_reports[0].prefill_waited =
            crate::dp_ep_schedule::DP_EP_COALESCE_SINGLE_OWNER_DECODE_ROUNDS;
        let armed = decide_dp_ep_step(&armed_reports);
        assert_eq!(armed.kind, DpEpStepKind::HeteroMain);
        assert_eq!(
            armed.per_rank_actions,
            vec![
                DpEpRankAction::Prefill("terminal_prefill1024".into()),
                DpEpRankAction::SpecWidthOne("speculative8x1".into()),
                DpEpRankAction::SpecWidthOne("speculative8x1".into()),
                DpEpRankAction::SpecWidthOne("speculative8x1".into()),
            ]
        );
        assert_eq!(armed.hetero_work(), (1, 0, 3, 1000, 1000));
        assert_eq!(armed.next_masked_prefill_streak(1, 2, true), 0);
        assert_eq!(armed.next_prefill_streak(1), 0);

        // 2. Complete `terminal_packed_prefill*` overlaps sibling complete single prefill,
        //    dense decode, and attested masked `SpecWidthOne` in one `HeteroMain` step.
        let mut packed = [0, 0, 0, 8].map(|spec_lanes| DpEpRankStepReport {
            continuous: true,
            ep_hetero_recv_tokens: 8192,
            spec_lanes,
            split_tokens: spec_lanes * 4,
            masked_verifiers: (spec_lanes > 0).then(|| Arc::clone(&ladder)),
            native_masked_spec: spec_lanes > 0,
            spec_width_one_graph: (spec_lanes > 0).then(|| "speculative8x1".into()),
            width_one_masked_ok: spec_lanes > 0,
            zero_live_full_main_graph: Some("decode1".into()),
            ..Default::default()
        });
        packed[0].packed_prefill = Some(DpEpPackedPrefill {
            graph: "terminal_packed_prefill4x1024".into(),
            batch: 4,
            capacity: 1024,
            tokens: 900,
        });
        packed[1].prefill_candidates.push(DpEpPrefillCandidate {
            graph: "terminal_prefill512".into(),
            tokens: 400,
            capacity: 512,
            native: true,
            complete: true,
        });
        packed[2].decode_lanes = 4;
        packed[2].decode_tokens = 4;
        packed[2].decode_graph = Some("decode4".into());

        let mixed = decide_dp_ep_step(&packed);
        assert_eq!(mixed.kind, DpEpStepKind::HeteroMain);
        assert_eq!(
            mixed.per_rank_actions,
            vec![
                DpEpRankAction::PackedPrefill("terminal_packed_prefill4x1024".into()),
                DpEpRankAction::Prefill("terminal_prefill512".into()),
                DpEpRankAction::Decode("decode4".into()),
                DpEpRankAction::SpecWidthOne("speculative8x1".into()),
            ]
        );
        assert_eq!(mixed.active_ranks, [true, true, true, true]);
        assert_eq!(mixed.hetero_work(), (2, 1, 1, 1300, 1300));
        assert_eq!(mixed.next_masked_prefill_streak(3, 2, true), 0);

        let mut split_only_packed = packed.clone();
        split_only_packed[3].native_masked_spec = false;
        split_only_packed[3].width_one_masked_ok = false;
        let split_only_mixed = decide_dp_ep_step(&split_only_packed);
        assert_eq!(split_only_mixed.kind, DpEpStepKind::HeteroMain);
        assert_eq!(
            split_only_mixed.per_rank_actions, mixed.per_rank_actions,
            "split-only signaling must not disable packed-prefill width-one overlap"
        );

        // 3. Non-terminal (EncoderOnly) `packed_prefill*` NEVER mixes with decode/spec.
        let mut enc_only = packed.clone();
        enc_only[0].packed_prefill = Some(DpEpPackedPrefill {
            graph: "packed_prefill4x1024".into(),
            batch: 4,
            capacity: 1024,
            tokens: 900,
        });
        enc_only[1].prefill_candidates.clear();
        enc_only[2].decode_lanes = 0;
        enc_only[2].decode_graph = None;
        enc_only[3].spec_lanes = 0;
        enc_only[3].masked_verifiers = None;
        enc_only[3].spec_width_one_graph = None;
        enc_only[3].width_one_masked_ok = false;
        let enc_step = decide_dp_ep_step(&enc_only);
        assert_eq!(enc_step.kind, DpEpStepKind::PackedPrefill);
        assert_eq!(enc_step.graph, "packed_prefill4x1024");

        // 4. Oversized `terminal_packed_prefill` exceeding `hetero_cap` stays homogeneous.
        let mut oversized = packed;
        for r in &mut oversized {
            r.ep_hetero_recv_tokens = 512;
            r.continuous = false;
        }
        let over_step = decide_dp_ep_step(&oversized);
        assert_eq!(over_step.kind, DpEpStepKind::PackedPrefill);
        assert_eq!(over_step.graph, "terminal_packed_prefill4x1024");
    }

    #[test]
    fn single_lock_decide_step_matches_direct_split_election() {
        use crate::dp_ep_spec_policy::{
            elect_dp_ep_split, DpEpLaneHazard, DpEpLaneHazards, DpEpSpecPolicy,
        };
        use crate::rank_group::{decide_dp_ep_step, DpEpRankStepReport};

        let ladder = c64_split_ladder();
        for (lanes, midpoint_aware, walls) in [
            (
                6usize,
                false,
                &[
                    (6, 48, 23_100),
                    (6, 18, 19_500),
                    (8, 64, 22_900),
                    (12, 96, 26_600),
                    (12, 58, 32_000),
                ][..],
            ),
            (
                6usize,
                true,
                &[
                    (6, 48, 23_100),
                    (6, 18, 19_500),
                    (8, 64, 22_900),
                    (12, 96, 26_600),
                    (12, 58, 32_000),
                ][..],
            ),
            (
                16usize,
                false,
                &[(16, 128, 55_000), (16, 78, 34_000), (16, 47, 24_000)][..],
            ),
            (
                16usize,
                true,
                &[(16, 128, 55_000), (16, 78, 34_000), (16, 47, 24_000)][..],
            ),
        ] {
            let mut world_a = DynamicSplitWorld::new(Arc::clone(&ladder));
            let _ = world_a.run(
                [lanes; 4],
                40,
                &[(6, 0.40), (8, 0.45), (12, 0.73), (16, 0.55)],
                walls,
            );
            let mut world_b = DynamicSplitWorld::new(Arc::clone(&ladder));
            let _ = world_b.run(
                [lanes; 4],
                40,
                &[(6, 0.40), (8, 0.45), (12, 0.73), (16, 0.55)],
                walls,
            );
            let mut hazards = DpEpLaneHazards::default();
            for _ in 0..lanes {
                hazards.push(DpEpLaneHazard::split(8, 18.0, 25.0));
            }
            let mk_reports = |policy: &Arc<std::sync::Mutex<DpEpSpecPolicy>>| {
                std::array::from_fn::<DpEpRankStepReport, 4, _>(|rank| DpEpRankStepReport {
                    world_step: 100,
                    spec_lanes: lanes,
                    split_tokens: lanes * 8,
                    masked_verifiers: (rank == 0).then(|| Arc::clone(&ladder)),
                    spec_adaptive: true,
                    spec_split_midpoint: midpoint_aware,
                    spec_lane_hazards: hazards.clone(),
                    spec_policy: (rank == 0).then(|| Arc::clone(policy)),
                    ..Default::default()
                })
            };
            let rep_a = mk_reports(&world_a.policy);
            let rep_b = mk_reports(&world_b.policy);
            for _ in 0..40 {
                let d_a = decide_dp_ep_step(&rep_a);
                let base = super::baseline_verifier(&ladder, &rep_b, lanes).unwrap();
                let direct = elect_dp_ep_split(&ladder, base, usize::MAX, &rep_b, lanes, 100);
                assert_eq!(d_a.graph, direct.name);
            }
        }
    }

    #[test]
    fn hetero_split_upgrades_full_main_prefill_waterfills_budget_and_enforces_safety_guards() {
        use crate::dp_ep_schedule::should_defer_hetero_prefill;
        use crate::mtp_serve::NamedSpecGraph;
        use crate::rank_group::{
            decide_dp_ep_step, DpEpGraphDurationTracker, DpEpPackedPrefill, DpEpPrefillCandidate,
            DpEpRankAction, DpEpRankStepReport, DpEpStepKind,
        };
        use std::sync::Mutex;

        let mk_verifiers = |batch: usize, packeds: &[usize]| -> Arc<[NamedSpecGraph]> {
            packeds
                .iter()
                .map(|&packed| NamedSpecGraph {
                    name: format!("packed-verify{batch}x8-drafts7-tokens{packed}"),
                    graph: ember_core::mtp::SpecGraph {
                        batch,
                        width: 8,
                        drafts: 7,
                        packed,
                    },
                    device_prefix: true,
                    draft_bindings: false,
                    state_rows_per_request: 8,
                    draft_cursor_lag: None,
                })
                .collect::<Vec<_>>()
                .into()
        };
        let mk_proposals = |batch: usize| -> Arc<[NamedSpecGraph]> {
            Arc::from([NamedSpecGraph {
                name: format!("packed-proposal{batch}x8-drafts7"),
                graph: ember_core::mtp::SpecGraph {
                    batch,
                    width: 8,
                    drafts: 7,
                    packed: batch,
                },
                device_prefix: true,
                draft_bindings: false,
                state_rows_per_request: 8,
                draft_cursor_lag: None,
            }])
        };

        let verifiers_256 = mk_verifiers(256, &[384, 512, 768, 1024, 1536, 2048]);
        let proposals_256 = mk_proposals(256);
        let durations = Arc::new(Mutex::new(DpEpGraphDurationTracker::default()));
        durations
            .lock()
            .unwrap()
            .record("prefill2048", 185_000, true);
        durations
            .lock()
            .unwrap()
            .record("terminal_packed_prefill4x1024", 120_000, true);

        let mk_c1024_reports = |hetero_cap: usize, ep_ping_pong: bool, complete: bool| {
            let mut reports = std::array::from_fn::<DpEpRankStepReport, 4, _>(|rank| {
                let is_decode = rank > 0;
                DpEpRankStepReport {
                    continuous: true,
                    ep_hetero_recv_tokens: hetero_cap,
                    ep_ping_pong,
                    spec_lanes: if is_decode { 256 } else { 0 },
                    split_tokens: if is_decode { 2048 } else { 0 },
                    spec_width_one_graph: is_decode.then(|| "speculative256x1".into()),
                    hetero_split_verifiers: is_decode.then(|| Arc::clone(&verifiers_256)),
                    hetero_split_proposals: is_decode.then(|| Arc::clone(&proposals_256)),
                    zero_live_full_main_graph: Some("decode1".into()),
                    zero_live_encoder_graph: Some("prefill512".into()),
                    dp_ep_graph_durations: (rank == 0).then(|| Arc::clone(&durations)),
                    ..Default::default()
                }
            });
            reports[0].prefill_candidates.push(DpEpPrefillCandidate {
                graph: "prefill2048".into(),
                tokens: 2048,
                capacity: 2048,
                native: true,
                complete,
            });
            reports
        };

        // 1. C1024 FullMainOnly (`hetero_cap = 12288`): upgrades all 3 decoding ranks from
        //    `SpecWidthOne` to full-width `SplitVerify` (budget 2048 each), preserves
        //    `prefill_floor_us = 185_000`, and does NOT defer behind coalescing.
        let full = mk_c1024_reports(12_288, false, true);
        let d_full = decide_dp_ep_step(&full);
        assert_eq!(d_full.kind, DpEpStepKind::HeteroSplit);
        let phase = d_full.hetero_split.as_deref().expect("phase-1 plan");
        assert_eq!(phase.proposal_graph, "packed-proposal256x8-drafts7");
        assert_eq!(phase.prefill_floor_us, Some(185_000));
        assert_eq!(
            d_full.per_rank_actions[0],
            DpEpRankAction::Prefill("prefill2048".into())
        );
        for rank in 1..4 {
            assert_eq!(
                d_full.per_rank_actions[rank],
                DpEpRankAction::SplitVerify {
                    verify_graph: "packed-verify256x8-drafts7-tokens2048".into(),
                    verify_budget: 2048,
                }
            );
        }
        assert_eq!(d_full.local_live_tokens, vec![2048, 2048, 2048, 2048]);
        assert_eq!(d_full.next_prefill_streak(2), 0);
        assert_eq!(d_full.next_masked_prefill_streak(1, 2, true), 0);
        let elected = crate::dp_ep_schedule::elect_dp_ep_prefill(&full, 12_288).unwrap();
        assert!(!should_defer_hetero_prefill(&full, &elected, Some(&d_full)));

        // 2. Tight budget (`hetero_cap = 4096`): water-fills remaining 2048 tokens across
        //    3 ranks (`768 / 768 / 512`), keeping total Phase-2 tokens strictly `<= 4096`.
        let tight = mk_c1024_reports(4096, false, true);
        let d_tight = decide_dp_ep_step(&tight);
        assert_eq!(d_tight.kind, DpEpStepKind::HeteroSplit);
        assert_eq!(d_tight.local_live_tokens, vec![2048, 768, 768, 512]);
        assert!(d_tight.local_live_tokens.iter().sum::<usize>() <= 4096);

        // 3. `ep_ping_pong = true` (`capacity < 2048` single-strip guard): caps each
        //    `SplitVerify` rank strictly below 2048 (`1536`).
        let mut ping_pong = mk_c1024_reports(12_288, true, true);
        ping_pong[0].prefill_candidates[0].capacity = 1024;
        ping_pong[0].prefill_candidates[0].tokens = 1024;
        ping_pong[0].prefill_candidates[0].graph = "prefill1024".into();
        let d_pp = decide_dp_ep_step(&ping_pong);
        assert_eq!(d_pp.kind, DpEpStepKind::HeteroSplit);
        assert_eq!(d_pp.local_live_tokens, vec![1024, 1536, 1536, 1536]);

        // 4. `EncoderOnly` (`complete: false`) NEVER upgrades to `HeteroSplit`.
        let encoder_only = mk_c1024_reports(12_288, false, false);
        let d_enc = decide_dp_ep_step(&encoder_only);
        assert_ne!(d_enc.kind, DpEpStepKind::HeteroSplit);

        // 5. Budget too tight for any draft (`hetero_cap = 2816`, `2048 + 3*256 = 2816`,
        //    zero room for `384`) stays on `HeteroMain` (`SpecWidthOne`) without upgrading.
        let mut no_draft_room = mk_c1024_reports(2816, false, true);
        for r in &mut no_draft_room {
            r.continuous = false;
        }
        let d_nodraft = decide_dp_ep_step(&no_draft_room);
        assert_eq!(d_nodraft.kind, DpEpStepKind::HeteroMain);
        assert!(matches!(
            d_nodraft.per_rank_actions[1],
            DpEpRankAction::SpecWidthOne(_)
        ));

        // 6. Terminal packed prefill (`terminal_packed_prefill4x1024`, `FullMainOnly`)
        //    also upgrades cleanly to `HeteroSplit`.
        let mut packed_reps = mk_c1024_reports(12_288, false, true);
        packed_reps[0].prefill_candidates.clear();
        packed_reps[0].packed_prefill = Some(DpEpPackedPrefill {
            graph: "terminal_packed_prefill4x1024".into(),
            batch: 4,
            capacity: 1024,
            tokens: 1024,
        });
        let d_packed = decide_dp_ep_step(&packed_reps);
        assert_eq!(d_packed.kind, DpEpStepKind::HeteroSplit);
        assert_eq!(
            d_packed.per_rank_actions[0],
            DpEpRankAction::PackedPrefill("terminal_packed_prefill4x1024".into())
        );
        assert_eq!(
            d_packed.hetero_split.as_deref().unwrap().prefill_floor_us,
            Some(120_000)
        );
    }

    #[test]
    fn forced_or_settled_midpoint_verifier_chains_settled_multi_rung_and_re_audits_on_drift() {
        use super::forced_or_settled_midpoint_verifier_with;
        use crate::mtp_serve::dp_ep_split_depth::{
            DpEpSplitMidpointBid, DpEpSplitMidpointState, DpEpSplitRankOutcome,
            MAX_DP_EP_SPLIT_PAIRS, MAX_DP_EP_SPLIT_RUNGS, SPLIT_CHAIN_WARMUP_STREAK,
        };
        use crate::mtp_serve::split_depth::{SplitLaneInput, SPLIT_COST_PROBE_SAMPLES};
        use crate::mtp_serve::NamedSpecGraph;
        use crate::rank_group::DpEpRankStepReport;

        let rungs = [384usize, 512, 1024, 2048];
        let ladder: Vec<NamedSpecGraph> = rungs
            .iter()
            .map(|&p| NamedSpecGraph {
                name: format!("packed-verify256x8-drafts7-tokens{p}"),
                graph: ember_core::mtp::SpecGraph {
                    batch: 256,
                    width: 8,
                    drafts: 7,
                    packed: p,
                },
                device_prefix: true,
                draft_bindings: false,
                state_rows_per_request: 8,
                draft_cursor_lag: None,
            })
            .collect();
        let elected = ladder.last().unwrap();
        let mut reports = vec![DpEpRankStepReport::default(); 4];
        for r in &mut reports {
            r.spec_split_midpoint = true;
            r.spec_lanes = 256;
            r.split_submitted_lanes = 256;
            r.split_bounds_shape = Some((8, 8));
            r.split_tokens = 2048;
            r.split_first_draft_floor = 512;
        }

        let state = DpEpSplitMidpointState::new(
            4,
            std::time::Duration::from_secs(5),
            crate::launch_plan::ProgressClock::new(4),
        );
        // Before calibration & warmup, multi-rung ladder must NOT bypass midpoint.
        assert!(
            forced_or_settled_midpoint_verifier_with(&ladder, elected, &reports, Some(&state))
                .is_none()
        );

        // Calibrate all 4 rungs and run 3 warmup elections settling on 1024.
        let mut packeds = [0usize; MAX_DP_EP_SPLIT_RUNGS];
        packeds[..4].copy_from_slice(&rungs);
        let pair_idx =
            |u: usize, v: usize| u * MAX_DP_EP_SPLIT_RUNGS - (u * (u + 1)) / 2 + (v - u - 1);
        let mut delta_e = [0.0f64; MAX_DP_EP_SPLIT_PAIRS];
        delta_e[pair_idx(0, 1)] = 90.0;
        delta_e[pair_idx(0, 2)] = 230.0;
        delta_e[pair_idx(0, 3)] = 240.0;
        delta_e[pair_idx(1, 2)] = 140.0;
        delta_e[pair_idx(1, 3)] = 150.0;
        delta_e[pair_idx(2, 3)] = 10.0;
        let mut expected_at = [0.0f64; MAX_DP_EP_SPLIT_RUNGS];
        expected_at[..4].copy_from_slice(&[350.0, 440.0, 580.0, 590.0]);
        let lanes: Vec<SplitLaneInput<'_>> = (0..256)
            .map(|slot| SplitLaneInput {
                slot,
                generation: 1,
                ceiling: 8,
                confidence: &[],
            })
            .collect();
        let bid = DpEpSplitMidpointBid::active(256, 2048, &lanes, &rungs, expected_at, delta_e);
        let bids = vec![bid.clone(); 4];
        let mut step = 1u64;
        for &(p, emitted, wall) in &[
            (384usize, 350usize, 80_000u64),
            (512, 440, 95_000),
            (1024, 580, 115_000),
            (2048, 590, 220_000),
        ] {
            for _ in 0..SPLIT_COST_PROBE_SAMPLES {
                for r in 0..4 {
                    state.record_outcome(
                        r,
                        DpEpSplitRankOutcome {
                            world_step: step,
                            batch: 256,
                            packed: p,
                            submitted_lanes: 256,
                            emitted_tokens: emitted,
                            wall_us: wall,
                            steady: true,
                        },
                    );
                }
                step += 1;
            }
        }
        {
            let mut ctrl = state.controller().lock().unwrap();
            for _ in 0..SPLIT_CHAIN_WARMUP_STREAK {
                assert_eq!(ctrl.elect(&bids, step).packed, 1024);
                step += 1;
            }
        }

        // Settled multi-rung wave must return the settled verifier (`tokens1024`) and arm
        // `in_flight_chain_rungs`.
        let settled =
            forced_or_settled_midpoint_verifier_with(&ladder, elected, &reports, Some(&state))
                .expect("settled multi-rung wave must bypass midpoint");
        assert_eq!(settled.name, "packed-verify256x8-drafts7-tokens1024");
        assert_eq!(
            state.in_flight_chain_rungs(256, 1024),
            Some((4, 2048, packeds))
        );

        // Submit agreeing retrospective bids; then confirm an early single-candidate exit
        // (`split_tokens = 384`, `split_first_draft_floor = 384`) audits & clears the prior
        // `in_flight` without leaking it.
        for r in 0..4 {
            state.record_chained_bid(r, bid.clone());
        }
        let mut single_reports = reports.clone();
        for r in &mut single_reports {
            r.split_tokens = 384;
            r.split_first_draft_floor = 384;
        }
        let forced = forced_or_settled_midpoint_verifier_with(
            &ladder,
            elected,
            &single_reports,
            Some(&state),
        )
        .expect("single-candidate ceiling cap must still bypass");
        assert_eq!(forced.name, "packed-verify256x8-drafts7-tokens384");
        assert_eq!(
            state.in_flight_chain_rungs(256, 1024),
            None,
            "single-candidate wave must audit & clear prior in-flight chained wave"
        );

        // Next full-ceiling wave chains again; a collapsed retrospective bid forces fallback.
        assert_eq!(
            forced_or_settled_midpoint_verifier_with(&ladder, elected, &reports, Some(&state))
                .map(|g| g.graph.packed),
            Some(1024)
        );
        let collapsed = DpEpSplitMidpointBid::active(
            256,
            2048,
            &lanes,
            &rungs,
            [350.0; MAX_DP_EP_SPLIT_RUNGS],
            [0.0; MAX_DP_EP_SPLIT_PAIRS],
        );
        for r in 0..4 {
            state.record_chained_bid(r, collapsed.clone());
        }
        assert!(
            forced_or_settled_midpoint_verifier_with(&ladder, elected, &reports, Some(&state))
                .is_none(),
            "retrospective confidence drift must force midpoint re-audit"
        );
    }

    #[test]
    fn try_upgrade_hetero_to_split_rejects_non_device_prefix_verifiers() {
        use crate::mtp_serve::NamedSpecGraph;
        use crate::rank_group::{
            decide_dp_ep_step, DpEpPrefillCandidate, DpEpRankStepReport, DpEpStepKind,
        };

        let bad_verifiers: Arc<[NamedSpecGraph]> = [384usize, 1024, 2048]
            .into_iter()
            .map(|p| NamedSpecGraph {
                name: format!("packed-verify256x8-drafts7-tokens{p}"),
                graph: ember_core::mtp::SpecGraph {
                    batch: 256,
                    width: 8,
                    drafts: 7,
                    packed: p,
                },
                device_prefix: false,
                draft_bindings: false,
                state_rows_per_request: 8,
                draft_cursor_lag: None,
            })
            .collect::<Vec<_>>()
            .into();
        let proposals: Arc<[NamedSpecGraph]> = Arc::from([NamedSpecGraph {
            name: "packed-proposal256x8-drafts7".into(),
            graph: ember_core::mtp::SpecGraph {
                batch: 256,
                width: 8,
                drafts: 7,
                packed: 256,
            },
            device_prefix: true,
            draft_bindings: false,
            state_rows_per_request: 8,
            draft_cursor_lag: None,
        }]);
        let mut reports = std::array::from_fn::<DpEpRankStepReport, 4, _>(|rank| {
            let is_decode = rank > 0;
            DpEpRankStepReport {
                continuous: true,
                ep_hetero_recv_tokens: 12_288,
                spec_lanes: if is_decode { 256 } else { 0 },
                split_tokens: if is_decode { 2048 } else { 0 },
                spec_width_one_graph: is_decode.then(|| "speculative256x1".into()),
                hetero_split_verifiers: is_decode.then(|| Arc::clone(&bad_verifiers)),
                hetero_split_proposals: is_decode.then(|| Arc::clone(&proposals)),
                zero_live_full_main_graph: Some("decode1".into()),
                zero_live_encoder_graph: Some("prefill512".into()),
                ..Default::default()
            }
        });
        reports[0].prefill_candidates.push(DpEpPrefillCandidate {
            graph: "prefill2048".into(),
            tokens: 2048,
            capacity: 2048,
            native: true,
            complete: true,
        });
        let decision = decide_dp_ep_step(&reports);
        assert_eq!(
            decision.kind,
            DpEpStepKind::HeteroMain,
            "verifiers with device_prefix=false must not upgrade HeteroMain to HeteroSplit"
        );
    }

    #[test]
    fn hetero_split_no_confidence_fallback_and_chain_stability_retrospective() {
        use crate::mtp_serve::dp_ep_split_depth::{
            SPLIT_CHAIN_AUDIT_INTERVAL, SPLIT_CHAIN_WARMUP_STREAK,
        };
        use crate::mtp_serve::split_depth::{
            SplitDepthController, SplitLaneInput, SplitVerifyReason,
        };
        use crate::mtp_serve::NamedSpecGraph;

        let verifiers: Vec<NamedSpecGraph> = [384usize, 768, 2048]
            .into_iter()
            .map(|p| NamedSpecGraph {
                name: format!("packed-verify256x8-drafts7-tokens{p}"),
                graph: ember_core::mtp::SpecGraph {
                    batch: 256,
                    width: 8,
                    drafts: 7,
                    packed: p,
                },
                device_prefix: true,
                draft_bindings: false,
                state_rows_per_request: 8,
                draft_cursor_lag: None,
            })
            .collect();
        let v_refs: Vec<&NamedSpecGraph> = verifiers.iter().collect();
        let mut ctrl = SplitDepthController::new();
        let dur = |g: &NamedSpecGraph| -> Option<f64> {
            match g.graph.packed {
                384 => Some(40_000.0),
                768 => Some(80_000.0),
                2048 => Some(250_000.0),
                _ => None,
            }
        };

        // 1. Makespan-aware `!have_confidence` fallback:
        //    - Short 50ms prefill -> picks 384 (hidden <= 50ms), NOT blind widest 2048.
        let c_short =
            ctrl.choose_hetero_verify_graph_no_confidence(256, &v_refs, Some(50_000.0), dur);
        assert_eq!(c_short.packed, 384);
        //    - Medium 100ms prefill -> picks widest hidden rung (768 <= 100ms).
        let c_med =
            ctrl.choose_hetero_verify_graph_no_confidence(256, &v_refs, Some(100_000.0), dur);
        assert_eq!(c_med.packed, 768);
        //    - Very short 20ms prefill (all rungs stretch past prefill) -> narrowest measured (384).
        let c_tiny =
            ctrl.choose_hetero_verify_graph_no_confidence(256, &v_refs, Some(20_000.0), dur);
        assert_eq!(c_tiny.packed, 384);
        //    - Unmeasured (`None`) -> falls back to widest under budget (2048).
        let c_unmeas =
            ctrl.choose_hetero_verify_graph_no_confidence(256, &v_refs, Some(50_000.0), |_| None);
        assert_eq!(c_unmeas.packed, 2048);

        // 2. Immediate `HeteroSplit` chaining on single candidate or ceiling cap.
        assert_eq!(
            ctrl.predict_hetero_chained_index(256, 384, Some(100_000), &verifiers[..1], 1024),
            Some((0, SplitVerifyReason::SingleCandidate))
        );
        assert_eq!(
            ctrl.predict_hetero_chained_index(256, 2048, Some(100_000), &verifiers, 384),
            Some((0, SplitVerifyReason::CeilingCap))
        );

        // 3. Multi-rung `HeteroSplit` chaining: 3-wave warmup -> 15 chained waves -> audit ->
        //    retrospective disagreement immediately resets stability.
        const HIGH_CONF: [f32; 7] = [0.95f32; 7];
        const LOW_CONF: [f32; 7] = [0.05f32; 7];
        let make_lanes = |conf: &'static [f32; 7]| -> Vec<SplitLaneInput<'static>> {
            (0..256)
                .map(|slot| SplitLaneInput {
                    slot,
                    generation: 1,
                    ceiling: 8,
                    confidence: conf,
                })
                .collect()
        };
        let high_lanes = make_lanes(&HIGH_CONF);
        let low_lanes = make_lanes(&LOW_CONF);

        let choice_768 =
            ctrl.choose_hetero_verify_graph_causal(256, &high_lanes, &v_refs, Some(100_000.0), dur);
        assert_eq!(choice_768.packed, 768);
        for _ in 0..SPLIT_CHAIN_WARMUP_STREAK {
            assert_eq!(
                ctrl.predict_hetero_chained_index(256, 2048, Some(100_000), &verifiers, 2048),
                None
            );
            ctrl.observe_hetero_midpoint_with_draft(
                256,
                2048,
                Some(100_000),
                0,
                &verifiers,
                choice_768,
            );
        }
        for _ in 0..SPLIT_CHAIN_AUDIT_INTERVAL {
            assert_eq!(
                ctrl.predict_hetero_chained_index(256, 2048, Some(100_000), &verifiers, 2048),
                Some((1, SplitVerifyReason::Dinkelbach))
            );
            assert!(ctrl.observe_hetero_chained_retrospective_with_draft(
                256,
                2048,
                Some(100_000),
                None,
                &v_refs,
                &high_lanes,
                768,
                true,
                dur,
            ));
        }
        // Wave 16 forces periodic audit.
        assert_eq!(
            ctrl.predict_hetero_chained_index(256, 2048, Some(100_000), &verifiers, 2048),
            None
        );
        // Re-arm and verify missing confidence resets stability immediately.
        ctrl.observe_hetero_midpoint_with_draft(
            256,
            2048,
            Some(100_000),
            0,
            &verifiers,
            choice_768,
        );
        assert_eq!(
            ctrl.predict_hetero_chained_index(256, 2048, Some(100_000), &verifiers, 2048),
            Some((1, SplitVerifyReason::Dinkelbach))
        );
        assert!(!ctrl.observe_hetero_chained_retrospective_with_draft(
            256,
            2048,
            Some(100_000),
            None,
            &v_refs,
            &low_lanes,
            768,
            false,
            dur,
        ));
        assert_eq!(
            ctrl.predict_hetero_chained_index(256, 2048, Some(100_000), &verifiers, 2048),
            None,
            "missing post-verify confidence must fail closed and reset stability"
        );
    }

    fn reference_base_full_main_prefill_actions(
        reports: &[crate::rank_group::DpEpRankStepReport],
        elected: &crate::dp_ep_schedule::ElectedDpEpPrefill,
        hetero_cap: usize,
        ep_ping_pong: bool,
    ) -> Option<(Vec<crate::rank_group::DpEpRankAction>, Vec<usize>)> {
        use crate::dp_ep_schedule::ElectedDpEpPrefill;
        use crate::rank_group::{ep_single_strip, DpEpRankAction};

        let world = reports.len();
        let (winner_graph, win_cap, live_tokens, is_packed) = match elected {
            ElectedDpEpPrefill::Single {
                graph,
                capacity,
                complete: true,
                local_live_tokens,
            } => (
                graph.as_str(),
                *capacity,
                local_live_tokens.as_slice(),
                false,
            ),
            ElectedDpEpPrefill::Packed {
                graph,
                local_live_tokens,
            } if crate::prefill_policy::is_terminal_prefill(graph) => {
                let cap = reports.iter().find_map(|r| {
                    r.packed_prefill
                        .as_ref()
                        .filter(|p| p.graph == *graph)
                        .map(|p| p.capacity as usize)
                        .or_else(|| {
                            r.packed_prefill_candidates
                                .iter()
                                .find(|c| c.graph == *graph)
                                .map(|c| c.capacity)
                        })
                })?;
                (graph.as_str(), cap, local_live_tokens.as_slice(), true)
            }
            _ => return None,
        };
        if !ep_single_strip(win_cap, ep_ping_pong) {
            return None;
        }
        let total: usize = live_tokens
            .iter()
            .copied()
            .fold(0usize, usize::saturating_add);
        if total == 0 || total > hetero_cap {
            return None;
        }
        let mut actions = Vec::with_capacity(world);
        for (rank, &toks) in live_tokens.iter().enumerate() {
            if toks > 0 {
                if is_packed {
                    actions.push(DpEpRankAction::PackedPrefill(winner_graph.to_owned()));
                } else {
                    actions.push(DpEpRankAction::Prefill(winner_graph.to_owned()));
                }
            } else {
                let idle = reports[rank]
                    .zero_live_full_main_graph
                    .as_deref()
                    .unwrap_or(winner_graph);
                actions.push(DpEpRankAction::ZeroLive(idle.to_owned()));
            }
        }
        Some((actions, live_tokens.to_vec()))
    }

    /// Verbatim pre-optimization `try_upgrade_hetero_to_split` preserved as a
    /// bit-exact differential parity oracle.
    fn reference_try_upgrade_hetero_to_split(
        reports: &[crate::rank_group::DpEpRankStepReport],
        elected: &crate::dp_ep_schedule::ElectedDpEpPrefill,
        hetero: Option<crate::rank_group::DpEpStepDecision>,
        generation: u64,
        world_step: u64,
        hetero_cap: usize,
        ep_ping_pong: bool,
    ) -> Option<crate::rank_group::DpEpStepDecision> {
        use crate::dp_ep_schedule::ElectedDpEpPrefill;
        use crate::mtp_serve::NamedSpecGraph;
        use crate::rank_group::{
            dp_ep_step_fingerprint, ep_single_strip, DpEpRankAction, DpEpStepDecision,
            DpEpStepKind, HeteroSplitPhasePlan,
        };

        if hetero_cap == 0 || reports.is_empty() {
            return hetero;
        }
        let full_main_only = match elected {
            ElectedDpEpPrefill::Single { complete, .. } => *complete,
            ElectedDpEpPrefill::Packed { graph, .. } => {
                crate::prefill_policy::is_terminal_prefill(graph)
            }
        };
        if !full_main_only {
            return hetero;
        }
        let any_split_offer = reports.iter().any(|r| {
            r.spec_lanes > 0
                && r.pending_only_batch == 0
                && r.split_tokens > r.spec_lanes
                && r.hetero_split_verifiers
                    .as_ref()
                    .is_some_and(|v| !v.is_empty())
        });
        if !any_split_offer {
            return hetero;
        }
        let (base_actions, base_live, parked_decode) = match hetero.as_ref() {
            Some(h) if h.kind == DpEpStepKind::HeteroMain => (
                h.per_rank_actions.clone(),
                h.local_live_tokens.clone(),
                h.hetero_parked_decode,
            ),
            Some(_) => return hetero,
            None => {
                let Some((actions, live)) = reference_base_full_main_prefill_actions(
                    reports,
                    elected,
                    hetero_cap,
                    ep_ping_pong,
                ) else {
                    return hetero;
                };
                (actions, live, 0)
            }
        };
        let has_prefill_owner = base_actions.iter().any(|a| {
            matches!(
                a,
                DpEpRankAction::Prefill(_) | DpEpRankAction::PackedPrefill(_)
            )
        });
        if !has_prefill_owner {
            return hetero;
        }
        let world = reports.len();
        let mut eligible_ranks: Vec<usize> = Vec::new();
        let mut fixed_tokens = 0usize;
        let mut base_w1_tokens: Vec<usize> = vec![0; world];
        for rank in 0..world {
            let r = &reports[rank];
            let max_cap = if r.max_split_tokens > 0 {
                r.max_split_tokens
            } else {
                usize::MAX
            };
            let is_replaceable = matches!(
                base_actions[rank],
                DpEpRankAction::SpecWidthOne(_) | DpEpRankAction::ZeroLive(_)
            );
            let split_eligible = is_replaceable
                && r.spec_lanes > 0
                && r.pending_only_batch == 0
                && r.split_tokens > r.spec_lanes
                && r.spec_lanes <= max_cap
                && r.hetero_split_verifiers
                    .as_ref()
                    .is_some_and(|v| !v.is_empty());
            if split_eligible {
                eligible_ranks.push(rank);
                if matches!(base_actions[rank], DpEpRankAction::SpecWidthOne(_)) {
                    base_w1_tokens[rank] = base_live[rank];
                }
            } else {
                fixed_tokens = fixed_tokens.saturating_add(base_live[rank]);
            }
        }
        if eligible_ranks.is_empty() || fixed_tokens >= hetero_cap {
            return hetero;
        }
        let max_eligible_lanes = eligible_ranks
            .iter()
            .map(|&rank| reports[rank].spec_lanes)
            .max()
            .unwrap_or(0);
        let first_verifiers = reports[eligible_ranks[0]]
            .hetero_split_verifiers
            .as_deref()
            .unwrap_or(&[]);
        let mut families: Vec<(usize, usize, usize)> = Vec::new();
        for v in first_verifiers {
            let s = v.graph;
            if !v.device_prefix
                || s.width <= 1
                || s.drafts == 0
                || !ep_single_strip(s.packed, ep_ping_pong)
            {
                continue;
            }
            let key = (s.batch, s.width, s.drafts);
            if !families.contains(&key) {
                families.push(key);
            }
        }
        families.sort_by(|&(b_a, w_a, d_a), &(b_b, w_b, d_b)| {
            let cov_a = b_a >= max_eligible_lanes;
            let cov_b = b_b >= max_eligible_lanes;
            cov_b
                .cmp(&cov_a)
                .then_with(|| if cov_a { b_a.cmp(&b_b) } else { b_b.cmp(&b_a) })
                .then_with(|| w_b.cmp(&w_a))
                .then_with(|| d_b.cmp(&d_a))
        });
        let shared_proposals = reports
            .iter()
            .find_map(|r| r.hetero_split_proposals.as_deref());
        let mut chosen_family: Option<(usize, usize, usize, String, Vec<Vec<&NamedSpecGraph>>)> =
            None;
        for (batch, width, drafts) in families {
            let proposal_name = match shared_proposals {
                Some(props) => match props.iter().find(|p| {
                    p.graph.batch == batch
                        && p.graph.drafts == drafts
                        && (p.graph.width == width
                            || (width > p.graph.width && p.graph.width == drafts.saturating_add(1)))
                }) {
                    Some(p) => p.name.clone(),
                    None => continue,
                },
                None => {
                    let prop_width = if width > drafts.saturating_add(1) {
                        drafts.saturating_add(1)
                    } else {
                        width
                    };
                    format!("packed-proposal{batch}x{prop_width}-drafts{drafts}")
                }
            };
            let mut per_eligible_rungs: Vec<Vec<&NamedSpecGraph>> =
                Vec::with_capacity(eligible_ranks.len());
            let mut all_valid = true;
            for &rank in &eligible_ranks {
                let r = &reports[rank];
                let effective_lanes = r.spec_lanes.min(batch);
                let max_cap = if r.max_split_tokens > 0 {
                    r.max_split_tokens
                } else {
                    usize::MAX
                };
                let verifiers = r.hetero_split_verifiers.as_deref().unwrap_or(&[]);
                let mut rungs: Vec<&NamedSpecGraph> = verifiers
                    .iter()
                    .filter(|v| {
                        v.device_prefix
                            && v.graph.batch == batch
                            && v.graph.width == width
                            && v.graph.drafts == drafts
                            && v.graph.packed >= effective_lanes
                            && v.graph.packed <= max_cap
                            && ep_single_strip(v.graph.packed, ep_ping_pong)
                    })
                    .collect();
                rungs.sort_by_key(|v| (v.graph.packed, v.name.as_str()));
                rungs.dedup_by_key(|v| v.graph.packed);
                if rungs.is_empty() {
                    all_valid = false;
                    break;
                }
                let cap_idx = rungs
                    .iter()
                    .position(|v| v.graph.packed >= r.split_tokens)
                    .unwrap_or(rungs.len() - 1);
                rungs.truncate(cap_idx + 1);
                per_eligible_rungs.push(rungs);
            }
            if all_valid {
                chosen_family = Some((batch, width, drafts, proposal_name, per_eligible_rungs));
                break;
            }
        }
        let Some((batch, _width, _drafts, proposal_graph, per_eligible_rungs)) = chosen_family
        else {
            return hetero;
        };
        let base_w1_total: usize = base_w1_tokens.iter().copied().sum();
        let available = hetero_cap.saturating_sub(fixed_tokens);
        if base_w1_total > available {
            return hetero;
        }
        let mut extra_rem = available - base_w1_total;
        let mut order: Vec<usize> = (0..eligible_ranks.len()).collect();
        order.sort_by(|&a, &b| {
            let ra = eligible_ranks[a];
            let rb = eligible_ranks[b];
            reports[rb]
                .spec_lanes
                .min(batch)
                .cmp(&reports[ra].spec_lanes.min(batch))
                .then_with(|| ra.cmp(&rb))
        });
        let mut admitted_rung_idx: Vec<Option<usize>> = vec![None; eligible_ranks.len()];
        for &idx in &order {
            let rank = eligible_ranks[idx];
            let min_p = per_eligible_rungs[idx][0].graph.packed;
            let base_c = base_w1_tokens[rank];
            if min_p <= base_c {
                admitted_rung_idx[idx] = Some(0);
                extra_rem = extra_rem.saturating_add(base_c - min_p);
            } else {
                let need = min_p - base_c;
                if need <= extra_rem {
                    admitted_rung_idx[idx] = Some(0);
                    extra_rem -= need;
                }
            }
        }
        loop {
            let mut best: Option<(usize, usize, usize, usize)> = None;
            for idx in 0..eligible_ranks.len() {
                let Some(cur) = admitted_rung_idx[idx] else {
                    continue;
                };
                if cur + 1 >= per_eligible_rungs[idx].len() {
                    continue;
                }
                let cur_p = per_eligible_rungs[idx][cur].graph.packed;
                let next_p = per_eligible_rungs[idx][cur + 1].graph.packed;
                let delta = next_p.saturating_sub(cur_p);
                if delta == 0 || delta > extra_rem {
                    continue;
                }
                let lanes = reports[eligible_ranks[idx]].spec_lanes.min(batch).max(1);
                let better = match best {
                    None => true,
                    Some((b_idx, b_p, b_lanes, _)) => {
                        let lhs = u128::from(cur_p as u64) * u128::from(b_lanes as u64);
                        let rhs = u128::from(b_p as u64) * u128::from(lanes as u64);
                        lhs < rhs
                            || (lhs == rhs
                                && (lanes > b_lanes
                                    || (lanes == b_lanes
                                        && eligible_ranks[idx] < eligible_ranks[b_idx])))
                    }
                };
                if better {
                    best = Some((idx, cur_p, lanes, delta));
                }
            }
            let Some((idx, _, _, delta)) = best else {
                break;
            };
            admitted_rung_idx[idx] = Some(admitted_rung_idx[idx].unwrap() + 1);
            extra_rem -= delta;
        }
        let any_draft_gain = (0..eligible_ranks.len()).any(|idx| {
            admitted_rung_idx[idx].is_some_and(|r_idx| {
                let rank = eligible_ranks[idx];
                let lanes = reports[rank].spec_lanes.min(batch);
                per_eligible_rungs[idx][r_idx].graph.packed > lanes
            })
        });
        if !any_draft_gain {
            return hetero;
        }
        let mut per_rank_actions = base_actions;
        let mut local_live_tokens = base_live;
        let mut phase1_tokens = vec![0usize; world];
        for idx in 0..eligible_ranks.len() {
            let Some(r_idx) = admitted_rung_idx[idx] else {
                continue;
            };
            let rank = eligible_ranks[idx];
            let verifier = per_eligible_rungs[idx][r_idx];
            let budget = verifier.graph.packed;
            per_rank_actions[rank] = DpEpRankAction::SplitVerify {
                verify_graph: verifier.name.clone(),
                verify_budget: budget,
            };
            local_live_tokens[rank] = budget;
            phase1_tokens[rank] = reports[rank].spec_lanes.min(batch);
        }
        let total_phase2_tokens: usize = local_live_tokens
            .iter()
            .copied()
            .fold(0usize, usize::saturating_add);
        if total_phase2_tokens > hetero_cap {
            return hetero;
        }
        let prefill_floor_us = reports
            .iter()
            .find_map(|r| r.dp_ep_graph_durations.as_ref())
            .and_then(|tracker| {
                let guard = tracker
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let mut floor_us = 0u64;
                let mut saw_prefill = false;
                for (rank, action) in per_rank_actions.iter().enumerate() {
                    let g = match action {
                        DpEpRankAction::Prefill(g) | DpEpRankAction::PackedPrefill(g) => g.as_str(),
                        _ => continue,
                    };
                    saw_prefill = true;
                    let us = if crate::prefill_policy::is_coexec_prefill(g) {
                        let kv_ctx = reports
                            .get(rank)
                            .and_then(|r| {
                                r.coexec_prefill_candidates
                                    .iter()
                                    .position(|c| c.graph == g)
                                    .and_then(|idx| {
                                        r.coexec_prefill_candidate_kv_contexts.get(idx).copied()
                                    })
                            })
                            .unwrap_or(0);
                        guard.coexec_duration_us(g, kv_ctx)?
                    } else {
                        guard.duration_us(g)?
                    };
                    floor_us = floor_us.max(us);
                }
                (saw_prefill && floor_us > 0).then_some(floor_us)
            });
        let phase1_fingerprint =
            dp_ep_step_fingerprint(6, world_step, &proposal_graph, &phase1_tokens);
        let gate_label = format!(
            "hetero-split:{}",
            per_rank_actions
                .iter()
                .map(DpEpRankAction::graph)
                .collect::<Vec<_>>()
                .join("|")
        );
        let active_ranks = local_live_tokens.iter().map(|&t| t > 0).collect();
        let fingerprint = dp_ep_step_fingerprint(7, world_step, &gate_label, &local_live_tokens);
        Some(DpEpStepDecision {
            kind: DpEpStepKind::HeteroSplit,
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
            hetero_split: Some(Box::new(HeteroSplitPhasePlan {
                proposal_graph,
                phase1_fingerprint,
                prefill_floor_us,
            })),
            cp_prefill: None,
        })
    }

    fn build_dsv41_split_catalog() -> (
        Arc<[crate::mtp_serve::NamedSpecGraph]>,
        Arc<[crate::mtp_serve::NamedSpecGraph]>,
    ) {
        use crate::mtp_serve::NamedSpecGraph;
        let batches = [1usize, 2, 4, 8, 16, 32, 64, 128];
        let mut verifiers = Vec::new();
        let mut proposals = Vec::new();
        for &batch in &batches {
            let width = 6usize;
            let drafts = 5usize;
            proposals.push(NamedSpecGraph {
                name: format!("packed-proposal{batch}x{width}-drafts{drafts}"),
                graph: ember_core::mtp::SpecGraph {
                    batch,
                    width,
                    drafts,
                    packed: batch * width,
                },
                device_prefix: true,
                draft_bindings: false,
                state_rows_per_request: 8,
                draft_cursor_lag: None,
            });
            for mult in [1usize, 2, 3, 4, 5, 6] {
                let packed = batch * mult;
                verifiers.push(NamedSpecGraph {
                    name: format!("packed-verify{batch}x{width}-drafts{drafts}-tokens{packed}"),
                    graph: ember_core::mtp::SpecGraph {
                        batch,
                        width,
                        drafts,
                        packed,
                    },
                    device_prefix: true,
                    draft_bindings: false,
                    state_rows_per_request: 8,
                    draft_cursor_lag: None,
                });
            }
        }
        (Arc::from(verifiers), Arc::from(proposals))
    }

    #[test]
    fn try_upgrade_hetero_to_split_randomized_differential_parity_against_reference() {
        use crate::dp_ep_schedule::ElectedDpEpPrefill;
        use crate::mtp_serve::NamedSpecGraph;
        use crate::rank_group::{
            dp_ep_step_fingerprint, DpEpPrefillCandidate, DpEpRankAction, DpEpRankStepReport,
            DpEpStepDecision, DpEpStepKind,
        };

        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || -> u64 {
            rng = rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };

        let (shared_verifiers, shared_proposals) = build_dsv41_split_catalog();
        // Second catalog with duplicate packed counts (different names) and non-device-prefix rows.
        let mut alt_vec = shared_verifiers.to_vec();
        alt_vec.push(NamedSpecGraph {
            name: "packed-verify16x6-drafts5-tokens32-alt".into(),
            graph: ember_core::mtp::SpecGraph {
                batch: 16,
                width: 6,
                drafts: 5,
                packed: 32,
            },
            device_prefix: true,
            draft_bindings: false,
            state_rows_per_request: 8,
            draft_cursor_lag: None,
        });
        alt_vec.push(NamedSpecGraph {
            name: "packed-verify16x6-drafts5-tokens48-nondev".into(),
            graph: ember_core::mtp::SpecGraph {
                batch: 16,
                width: 6,
                drafts: 5,
                packed: 48,
            },
            device_prefix: false,
            draft_bindings: false,
            state_rows_per_request: 8,
            draft_cursor_lag: None,
        });
        let alt_verifiers: Arc<[NamedSpecGraph]> = Arc::from(alt_vec);

        let mut upgraded_hetero_main = 0usize;
        let mut upgraded_from_none = 0usize;
        let mut rejected_hetero_main = 0usize;
        let mut asymmetric_waves = 0usize;
        let mut wide_spill_upgrades = 0usize;

        for trial in 0..1_200usize {
            let world = match trial % 20 {
                0 => 72, // > INLINE_WORLD (64): pins heap spill fallback
                1..=4 => 16,
                5..=10 => 8,
                11..=18 => 4,
                _ => 2,
            };
            let ep_ping_pong = (next() & 1) == 1;
            let use_asymmetric = (next() % 4) == 0;
            if use_asymmetric {
                asymmetric_waves += 1;
            }
            let use_proposals = (next() % 3) != 0;
            let prefill_owners = 1 + ((next() as usize) % (world.min(3)));
            let prefill_toks = [128usize, 256, 512, 1024, 2048][(next() as usize) % 5];
            let prefill_packed = (next() & 1) == 1;
            let prefill_complete = (next() % 10) != 0;

            let mut local_live = vec![0usize; world];
            let mut actions = Vec::with_capacity(world);
            let mut reports = Vec::with_capacity(world);
            let prefill_name = if prefill_packed {
                if prefill_complete {
                    format!("packed-terminal-prefill-b8-w128-p{prefill_toks}")
                } else {
                    format!("packed-prefill-b8-w128-p{prefill_toks}")
                }
            } else if prefill_complete {
                format!("terminal_prefill{prefill_toks}")
            } else {
                format!("prefill{prefill_toks}")
            };

            for (rank, live_slot) in local_live.iter_mut().enumerate() {
                let is_owner = rank < prefill_owners;
                let spec_lanes = if is_owner {
                    0
                } else {
                    [0usize, 1, 2, 4, 8, 12, 16, 24, 32, 64][(next() as usize) % 10]
                };
                let split_tokens = if spec_lanes == 0 {
                    0
                } else {
                    spec_lanes.saturating_mul(1 + ((next() as usize) % 6))
                };
                let max_split_tokens = match next() % 5 {
                    0 => 0,
                    1 => spec_lanes.saturating_mul(2),
                    2 => spec_lanes.saturating_mul(4),
                    _ => 0,
                };
                let v_arc = if use_asymmetric && (rank & 1) == 1 {
                    Arc::clone(&alt_verifiers)
                } else {
                    Arc::clone(&shared_verifiers)
                };
                let mut r = DpEpRankStepReport {
                    spec_lanes,
                    split_tokens,
                    max_split_tokens,
                    pending_only_batch: if (next() % 12) == 0 { 1 } else { 0 },
                    hetero_split_verifiers: Some(v_arc),
                    hetero_split_proposals: use_proposals.then(|| Arc::clone(&shared_proposals)),
                    zero_live_full_main_graph: Some("terminal_prefill256".into()),
                    ..Default::default()
                };
                if prefill_packed {
                    r.packed_prefill_candidates.push(DpEpPrefillCandidate {
                        graph: prefill_name.clone(),
                        tokens: if is_owner { prefill_toks } else { 0 },
                        capacity: prefill_toks,
                        native: is_owner,
                        complete: prefill_complete,
                    });
                }
                if is_owner {
                    *live_slot = prefill_toks;
                    actions.push(if prefill_packed {
                        DpEpRankAction::PackedPrefill(prefill_name.clone())
                    } else {
                        DpEpRankAction::Prefill(prefill_name.clone())
                    });
                } else if spec_lanes > 0 && (next() % 3) != 0 {
                    *live_slot = spec_lanes;
                    actions.push(DpEpRankAction::SpecWidthOne("speculative16x1".into()));
                } else {
                    actions.push(DpEpRankAction::ZeroLive("terminal_prefill256".into()));
                }
                reports.push(r);
            }

            let elected = if prefill_packed {
                ElectedDpEpPrefill::Packed {
                    graph: prefill_name.clone(),
                    local_live_tokens: (0..world)
                        .map(|r| if r < prefill_owners { prefill_toks } else { 0 })
                        .collect(),
                }
            } else {
                ElectedDpEpPrefill::Single {
                    graph: prefill_name.clone(),
                    capacity: prefill_toks,
                    complete: prefill_complete,
                    local_live_tokens: (0..world)
                        .map(|r| if r < prefill_owners { prefill_toks } else { 0 })
                        .collect(),
                }
            };

            let hetero_cap = match next() % 5 {
                0 => 0,
                1 => prefill_toks * prefill_owners + 8,
                2 => prefill_toks * prefill_owners + world * 16,
                _ => 12_288.max(prefill_toks * prefill_owners + world * 64),
            };
            let hetero_mode = next() % 10;
            let hetero_in = if hetero_mode < 6 {
                let fp = dp_ep_step_fingerprint(5, trial as u64, "hetero-main:test", &local_live);
                Some(DpEpStepDecision {
                    kind: DpEpStepKind::HeteroMain,
                    generation: 7,
                    world_step: trial as u64,
                    graph: "hetero-main:test".into(),
                    per_rank_actions: actions,
                    local_live_tokens: local_live.clone(),
                    active_ranks: local_live.iter().map(|&t| t > 0).collect(),
                    fingerprint: fp,
                    split_midpoint_verify: None,
                    hetero_parked_decode: trial % 4,
                    fleet_live_lanes: 0,
                    hetero_split: None,
                    cp_prefill: None,
                })
            } else if hetero_mode < 9 {
                None
            } else {
                let fp = dp_ep_step_fingerprint(1, trial as u64, &prefill_name, &local_live);
                Some(DpEpStepDecision {
                    kind: DpEpStepKind::Prefill,
                    generation: 7,
                    world_step: trial as u64,
                    graph: prefill_name,
                    per_rank_actions: actions,
                    local_live_tokens: local_live.clone(),
                    active_ranks: local_live.iter().map(|&t| t > 0).collect(),
                    fingerprint: fp,
                    split_midpoint_verify: None,
                    hetero_parked_decode: 0,
                    fleet_live_lanes: 0,
                    hetero_split: None,
                    cp_prefill: None,
                })
            };

            let was_hetero_main = hetero_in
                .as_ref()
                .is_some_and(|h| h.kind == DpEpStepKind::HeteroMain);
            let was_none = hetero_in.is_none();

            let got = super::try_upgrade_hetero_to_split(
                &reports,
                &elected,
                hetero_in.clone(),
                7,
                trial as u64,
                hetero_cap,
                ep_ping_pong,
            );
            let want = reference_try_upgrade_hetero_to_split(
                &reports,
                &elected,
                hetero_in,
                7,
                trial as u64,
                hetero_cap,
                ep_ping_pong,
            );

            match (&got, &want) {
                (None, None) => {}
                (Some(g), Some(w)) => {
                    assert_eq!(g.kind, w.kind, "trial={trial}");
                    assert_eq!(g.generation, w.generation, "trial={trial}");
                    assert_eq!(g.world_step, w.world_step, "trial={trial}");
                    assert_eq!(g.graph, w.graph, "trial={trial}");
                    assert_eq!(g.per_rank_actions, w.per_rank_actions, "trial={trial}");
                    assert_eq!(g.local_live_tokens, w.local_live_tokens, "trial={trial}");
                    assert_eq!(g.active_ranks, w.active_ranks, "trial={trial}");
                    assert_eq!(g.fingerprint, w.fingerprint, "trial={trial}");
                    assert_eq!(
                        g.hetero_parked_decode, w.hetero_parked_decode,
                        "trial={trial}"
                    );
                    assert_eq!(g.fleet_live_lanes, w.fleet_live_lanes, "trial={trial}");
                    match (&g.hetero_split, &w.hetero_split) {
                        (None, None) => {}
                        (Some(gs), Some(ws)) => {
                            assert_eq!(gs.proposal_graph, ws.proposal_graph, "trial={trial}");
                            assert_eq!(
                                gs.phase1_fingerprint, ws.phase1_fingerprint,
                                "trial={trial}"
                            );
                            assert_eq!(gs.prefill_floor_us, ws.prefill_floor_us, "trial={trial}");
                        }
                        _ => panic!("hetero_split presence mismatch at trial {trial}"),
                    }
                    if g.kind == DpEpStepKind::HeteroSplit {
                        if was_hetero_main {
                            upgraded_hetero_main += 1;
                        } else if was_none {
                            upgraded_from_none += 1;
                        }
                        if world > super::INLINE_WORLD {
                            wide_spill_upgrades += 1;
                        }
                    } else if was_hetero_main {
                        rejected_hetero_main += 1;
                    }
                }
                _ => panic!("Some/None mismatch at trial {trial}"),
            }
        }

        assert!(
            upgraded_hetero_main >= 150,
            "upgraded_hetero_main={upgraded_hetero_main}"
        );
        assert!(
            upgraded_from_none >= 50,
            "upgraded_from_none={upgraded_from_none}"
        );
        assert!(
            rejected_hetero_main >= 100,
            "rejected_hetero_main={rejected_hetero_main}"
        );
        assert!(
            asymmetric_waves >= 100,
            "asymmetric_waves={asymmetric_waves}"
        );
        assert!(
            wide_spill_upgrades >= 10,
            "wide_spill_upgrades={wide_spill_upgrades}"
        );
    }

    #[test]
    #[ignore = "CPU A/B microbenchmark; run with --release --ignored --nocapture --test-threads=1"]
    fn bench_split_grammar_hetero_upgrade_ab() {
        use crate::dp_ep_schedule::ElectedDpEpPrefill;
        use crate::rank_group::{
            dp_ep_step_fingerprint, DpEpRankAction, DpEpRankStepReport, DpEpStepDecision,
            DpEpStepKind,
        };
        use std::hint::black_box;
        use std::time::Instant;

        let (verifiers, proposals) = build_dsv41_split_catalog();

        let make_wave = |world: usize, owners: usize, lanes_per_rank: usize| {
            let mut reports = Vec::with_capacity(world);
            let mut actions = Vec::with_capacity(world);
            let mut local_live = vec![0usize; world];
            for (r, live_slot) in local_live.iter_mut().enumerate() {
                let is_owner = r < owners;
                let lanes = if is_owner { 0 } else { lanes_per_rank };
                reports.push(DpEpRankStepReport {
                    spec_lanes: lanes,
                    split_tokens: lanes * 6,
                    max_split_tokens: 0,
                    pending_only_batch: 0,
                    hetero_split_verifiers: Some(Arc::clone(&verifiers)),
                    hetero_split_proposals: Some(Arc::clone(&proposals)),
                    zero_live_full_main_graph: Some("terminal_prefill256".into()),
                    ..Default::default()
                });
                if is_owner {
                    *live_slot = 1024;
                    actions.push(DpEpRankAction::Prefill("terminal_prefill1024".into()));
                } else {
                    *live_slot = lanes;
                    actions.push(DpEpRankAction::SpecWidthOne("speculative64x1".into()));
                }
            }
            let elected = ElectedDpEpPrefill::Single {
                graph: "terminal_prefill1024".into(),
                capacity: 1024,
                complete: true,
                local_live_tokens: (0..world)
                    .map(|r| if r < owners { 1024 } else { 0 })
                    .collect(),
            };
            let fp = dp_ep_step_fingerprint(5, 42, "hetero-main:bench", &local_live);
            let hetero = DpEpStepDecision {
                kind: DpEpStepKind::HeteroMain,
                generation: 1,
                world_step: 42,
                graph: "hetero-main:bench".into(),
                per_rank_actions: actions,
                local_live_tokens: local_live.clone(),
                active_ranks: local_live.iter().map(|&t| t > 0).collect(),
                fingerprint: fp,
                split_midpoint_verify: None,
                hetero_parked_decode: 0,
                fleet_live_lanes: 0,
                hetero_split: None,
                cp_prefill: None,
            };
            (reports, elected, hetero)
        };

        let fold_decision = |acc: &mut u64, d: Option<&DpEpStepDecision>| {
            if let Some(dec) = d {
                *acc = acc
                    .wrapping_mul(0x1000_0000_01b3)
                    .wrapping_add(dec.kind as u64)
                    .wrapping_add(dec.graph.len() as u64);
                for &b in dec.graph.as_bytes() {
                    *acc = (*acc ^ u64::from(b)).wrapping_mul(0x1000_0000_01b3);
                }
                for &t in &dec.local_live_tokens {
                    *acc = (*acc ^ (t as u64)).wrapping_mul(0x1000_0000_01b3);
                }
                if let Some(hs) = dec.hetero_split.as_deref() {
                    for &b in hs.proposal_graph.as_bytes() {
                        *acc = (*acc ^ u64::from(b)).wrapping_mul(0x1000_0000_01b3);
                    }
                }
            }
        };

        let mut checksum = 0xcbf2_9ce4_8422_2325u64;
        let iters = 50_000usize;

        // 1. DP4 C256 HeteroMain -> HeteroSplit upgrade (1 prefill + 3 decode @ 64 lanes/rank).
        let (r4, e4, h4) = make_wave(4, 1, 64);
        let h4_pool: Vec<_> = (0..iters).map(|_| h4.clone()).collect();
        let t0 = Instant::now();
        for (i, h) in h4_pool.into_iter().enumerate() {
            let out =
                super::try_upgrade_hetero_to_split(&r4, &e4, Some(h), 1, i as u64, 12_288, false);
            fold_decision(&mut checksum, out.as_ref());
        }
        let dp4_upgrade_ns = t0.elapsed().as_secs_f64() * 1e9 / iters as f64;

        // 2. DP4 tight-cap rejection (no draft gain over width-1; returns HeteroMain untouched).
        let mut h4_rej = h4;
        let t1 = Instant::now();
        for i in 0..iters {
            let out = super::try_upgrade_hetero_to_split(
                &r4,
                &e4,
                Some(h4_rej),
                1,
                i as u64,
                1_216,
                false,
            );
            h4_rej = out.expect("tight cap returns original HeteroMain");
            fold_decision(&mut checksum, Some(&h4_rej));
        }
        let dp4_reject_ns = t1.elapsed().as_secs_f64() * 1e9 / iters as f64;

        // 3. DP4 None -> HeteroSplit direct upgrade (1 prefill + 3 ZeroLive decode @ 128 lanes/rank).
        let (r4n, e4n, _) = make_wave(4, 1, 128);
        let t2 = Instant::now();
        for i in 0..iters {
            let out =
                super::try_upgrade_hetero_to_split(&r4n, &e4n, None, 1, i as u64, 12_288, false);
            fold_decision(&mut checksum, out.as_ref());
        }
        let dp4_none_ns = t2.elapsed().as_secs_f64() * 1e9 / iters as f64;

        // 4. DP8 C1024 HeteroMain -> HeteroSplit upgrade (2 prefill + 6 decode @ 128 lanes/rank).
        let (r8, e8, h8) = make_wave(8, 2, 128);
        let h8_pool: Vec<_> = (0..iters).map(|_| h8.clone()).collect();
        let t3 = Instant::now();
        for (i, h) in h8_pool.into_iter().enumerate() {
            let out =
                super::try_upgrade_hetero_to_split(&r8, &e8, Some(h), 1, i as u64, 24_576, false);
            fold_decision(&mut checksum, out.as_ref());
        }
        let dp8_upgrade_ns = t3.elapsed().as_secs_f64() * 1e9 / iters as f64;

        black_box(checksum);
        println!(
            "SPLIT_GRAMMAR_AB checksum={checksum} dp4_upgrade_ns={dp4_upgrade_ns:.1} dp4_reject_ns={dp4_reject_ns:.1} dp4_none_upgrade_ns={dp4_none_ns:.1} dp8_upgrade_ns={dp8_upgrade_ns:.1}"
        );
    }

    #[test]
    fn hetero_split_refuses_two_strip_prefill_and_verify_tbo_verifiers() {
        use crate::dp_ep_schedule::ElectedDpEpPrefill;
        use crate::rank_group::{
            DpEpPrefillCandidate, DpEpRankAction, DpEpRankStepReport, DpEpStepKind,
        };

        let mk_verifiers = |packeds: &[usize]| -> Arc<[crate::mtp_serve::NamedSpecGraph]> {
            packeds
                .iter()
                .map(|&packed| crate::mtp_serve::NamedSpecGraph {
                    name: format!("packed-verify128x8-drafts7-tokens{packed}"),
                    graph: ember_core::mtp::SpecGraph {
                        batch: 128,
                        width: 8,
                        drafts: 7,
                        packed,
                    },
                    device_prefix: true,
                    draft_bindings: false,
                    state_rows_per_request: 8,
                    draft_cursor_lag: None,
                })
                .collect::<Vec<_>>()
                .into()
        };
        let proposals: Arc<[crate::mtp_serve::NamedSpecGraph]> =
            [crate::mtp_serve::NamedSpecGraph {
                name: "packed-proposal128x8-drafts7".into(),
                graph: ember_core::mtp::SpecGraph {
                    batch: 128,
                    width: 8,
                    drafts: 7,
                    packed: 128,
                },
                device_prefix: true,
                draft_bindings: false,
                state_rows_per_request: 8,
                draft_cursor_lag: None,
            }]
            .into();

        let verifiers = mk_verifiers(&[512, 1024]);
        let build_reports = |prefill_graph: &str,
                             prefill_cap: usize,
                             prefill_toks: usize,
                             max_local: usize,
                             tbo_recv: usize,
                             tbo_min: usize| {
            let mut reports = [0, 64, 64, 64].map(|spec_lanes| DpEpRankStepReport {
                continuous: true,
                ep_hetero_recv_tokens: 12_288,
                ep_max_local_tokens: max_local,
                ep_tbo_hetero_recv_tokens: tbo_recv,
                ep_prefill_tbo_min_tokens: tbo_min,
                spec_lanes,
                split_tokens: spec_lanes * 6,
                max_split_tokens: spec_lanes * 8,
                hetero_split_verifiers: (spec_lanes > 0).then(|| Arc::clone(&verifiers)),
                hetero_split_proposals: (spec_lanes > 0).then(|| Arc::clone(&proposals)),
                zero_live_full_main_graph: Some("terminal_prefill256".into()),
                zero_live_full_main_two_strip_graph: Some("terminal_prefill1024".into()),
                ..Default::default()
            });
            reports[0].prefill_candidates.push(DpEpPrefillCandidate {
                graph: prefill_graph.into(),
                tokens: prefill_toks,
                capacity: prefill_cap,
                native: true,
                complete: true,
            });
            let elected = ElectedDpEpPrefill::Single {
                graph: prefill_graph.into(),
                capacity: prefill_cap,
                complete: true,
                local_live_tokens: vec![prefill_toks, 0, 0, 0],
            };
            (reports, elected)
        };

        let (two_strip_reports, two_strip_elected) =
            build_reports("terminal_prefill2048", 2048, 2000, 1023, 8192, 1024);
        assert!(
            super::try_upgrade_hetero_to_split(
                &two_strip_reports,
                &two_strip_elected,
                None,
                1,
                1,
                12_288,
                false,
            )
            .is_none(),
            "two-strip TBO prefill must never upgrade into 1-strip HeteroSplit"
        );

        let (one_strip_reports, one_strip_elected) =
            build_reports("terminal_prefill512", 512, 400, 1023, 8192, 1024);
        let one_strip_split = super::try_upgrade_hetero_to_split(
            &one_strip_reports,
            &one_strip_elected,
            None,
            1,
            2,
            12_288,
            false,
        )
        .expect("single-strip terminal_prefill512 must still upgrade to HeteroSplit");
        assert_eq!(one_strip_split.kind, DpEpStepKind::HeteroSplit);

        let (verify_tbo_reports, verify_tbo_elected) =
            build_reports("terminal_prefill512", 512, 400, 626, 0, 0);
        let verify_tbo_split = super::try_upgrade_hetero_to_split(
            &verify_tbo_reports,
            &verify_tbo_elected,
            None,
            1,
            3,
            12_288,
            false,
        )
        .expect("single-strip 512 verifier must still fit under verify-TBO cap=626");
        assert_eq!(verify_tbo_split.kind, DpEpStepKind::HeteroSplit);
        for action in &verify_tbo_split.per_rank_actions[1..] {
            assert!(
                matches!(
                    action,
                    DpEpRankAction::SplitVerify { verify_graph, .. }
                        if verify_graph == "packed-verify128x8-drafts7-tokens512"
                ),
                "verify-TBO cap=626 must refuse 1024-token two-strip verifier and elect tokens512, got {action:?}"
            );
        }

        // recipes#196 coexec_prefill2048 executes 1 EP strip on base wire codecs
        // even on a --dp-ep-prefill-tbo package (`ep_max_local_tokens = 1023`),
        // so `1P coexec_prefill2048 + 3D SplitVerify` (split-only, no Decode/SpecWidthOne)
        // MUST upgrade to HeteroSplit!
        let mut coexec_tbo_reports = [0, 64, 64, 64].map(|spec_lanes| DpEpRankStepReport {
            continuous: true,
            ep_hetero_recv_tokens: 12_288,
            ep_max_local_tokens: 1023,
            ep_tbo_hetero_recv_tokens: 8192,
            ep_prefill_tbo_min_tokens: 1024,
            ep_coexec_prefill_max_tokens: 2048,
            spec_lanes,
            split_tokens: spec_lanes * 6,
            max_split_tokens: spec_lanes * 8,
            hetero_split_verifiers: (spec_lanes > 0).then(|| Arc::clone(&verifiers)),
            hetero_split_proposals: (spec_lanes > 0).then(|| Arc::clone(&proposals)),
            zero_live_full_main_graph: Some("terminal_prefill256".into()),
            zero_live_full_main_two_strip_graph: Some("terminal_prefill1024".into()),
            zero_live_encoder_two_strip_graph: Some("prefill1024".into()),
            ..Default::default()
        });
        coexec_tbo_reports[0]
            .prefill_candidates
            .push(DpEpPrefillCandidate {
                graph: "prefill2048".into(),
                tokens: 2048,
                capacity: 2048,
                native: true,
                complete: false,
            });
        coexec_tbo_reports[0]
            .coexec_prefill_candidates
            .push(DpEpPrefillCandidate {
                graph: "coexec_prefill2048".into(),
                tokens: 2048,
                capacity: 2048,
                native: true,
                complete: true,
            });
        let coexec_decision = crate::rank_group::decide_dp_ep_step(&coexec_tbo_reports);
        assert_eq!(
            coexec_decision.kind,
            DpEpStepKind::HeteroSplit,
            "1P coexec_prefill2048 + 3D SplitVerify must upgrade to HeteroSplit even on TBO package"
        );
        assert_eq!(
            coexec_decision.per_rank_actions[0],
            DpEpRankAction::Prefill("coexec_prefill2048".into())
        );
        for action in &coexec_decision.per_rank_actions[1..] {
            assert!(
                matches!(
                    action,
                    DpEpRankAction::SplitVerify { verify_graph, .. }
                        if verify_graph == "packed-verify128x8-drafts7-tokens512"
                ),
                "TBO package (max_local=1023) must pair coexec_prefill2048 with single-strip <=1023 SplitVerify, got {action:?}"
            );
        }

        // The signed sampling tail is also single-strip even though the
        // corresponding native terminal crosses the TBO threshold.
        coexec_tbo_reports[0].prefill_candidates[0] = DpEpPrefillCandidate {
            graph: "terminal_prefill1024".into(),
            tokens: 900,
            capacity: 1024,
            native: true,
            complete: true,
        };
        coexec_tbo_reports[0].coexec_prefill_candidates[0] = DpEpPrefillCandidate {
            graph: "coexec_terminal_prefill1024".into(),
            tokens: 900,
            capacity: 1024,
            native: true,
            complete: true,
        };
        let terminal = crate::rank_group::decide_dp_ep_step(&coexec_tbo_reports);
        assert_eq!(terminal.kind, DpEpStepKind::HeteroSplit);
        assert_eq!(
            terminal.per_rank_actions[0],
            DpEpRankAction::Prefill("coexec_terminal_prefill1024".into())
        );
        assert_eq!(terminal.local_live_tokens[0], 900);
        assert_eq!(
            terminal.per_rank_actions[1..],
            coexec_decision.per_rank_actions[1..]
        );
    }

    #[test]
    fn hetero_split_pairs_sa_extended_verifiers_with_d_plus_1_proposals() {
        use crate::mtp_serve::NamedSpecGraph;
        use crate::rank_group::{
            DpEpPrefillCandidate, DpEpRankAction, DpEpRankStepReport, DpEpStepKind,
        };
        let mk_spec =
            |name: &str, batch: usize, width: usize, drafts: usize, packed: usize| NamedSpecGraph {
                name: name.into(),
                graph: ember_core::mtp::SpecGraph {
                    batch,
                    width,
                    drafts,
                    packed,
                },
                device_prefix: true,
                draft_bindings: false,
                state_rows_per_request: width as u64,
                draft_cursor_lag: None,
            };
        let verifiers: Arc<[NamedSpecGraph]> = Arc::from(vec![
            mk_spec("packed-verify32x16-drafts5-tokens192", 32, 16, 5, 192),
            mk_spec("packed-verify32x16-drafts5-tokens512", 32, 16, 5, 512),
        ]);
        let proposals: Arc<[NamedSpecGraph]> =
            Arc::from(vec![mk_spec("packed-proposal32x6-drafts5", 32, 6, 5, 32)]);
        let mut reports: Vec<DpEpRankStepReport> = (0..4)
            .map(|rank| {
                let spec_lanes = if rank == 0 { 0 } else { 16 };
                DpEpRankStepReport {
                    continuous: true,
                    ep_hetero_recv_tokens: 12_288,
                    ep_max_local_tokens: 1023,
                    ep_tbo_hetero_recv_tokens: 8192,
                    ep_prefill_tbo_min_tokens: 1024,
                    ep_coexec_prefill_max_tokens: 2048,
                    spec_lanes,
                    split_tokens: spec_lanes * 16,
                    max_split_tokens: 512,
                    hetero_split_verifiers: (spec_lanes > 0).then(|| Arc::clone(&verifiers)),
                    hetero_split_proposals: (spec_lanes > 0).then(|| Arc::clone(&proposals)),
                    zero_live_full_main_graph: Some("terminal_prefill256".into()),
                    zero_live_full_main_two_strip_graph: Some("terminal_prefill1024".into()),
                    zero_live_encoder_two_strip_graph: Some("prefill1024".into()),
                    ..Default::default()
                }
            })
            .collect();
        reports[0].prefill_candidates.push(DpEpPrefillCandidate {
            graph: "prefill2048".into(),
            tokens: 2048,
            capacity: 2048,
            native: true,
            complete: false,
        });
        reports[0]
            .coexec_prefill_candidates
            .push(DpEpPrefillCandidate {
                graph: "coexec_prefill2048".into(),
                tokens: 2048,
                capacity: 2048,
                native: true,
                complete: true,
            });
        let decision = crate::rank_group::decide_dp_ep_step(&reports);
        assert_eq!(decision.kind, DpEpStepKind::HeteroSplit);
        assert_eq!(
            decision
                .hetero_split
                .as_ref()
                .map(|p| p.proposal_graph.as_str()),
            Some("packed-proposal32x6-drafts5")
        );
        for action in &decision.per_rank_actions[1..] {
            assert!(matches!(
                action,
                DpEpRankAction::SplitVerify { verify_graph, .. }
                    if verify_graph == "packed-verify32x16-drafts5-tokens512"
            ));
        }
    }

    #[test]
    fn hetero_split_combined_1216_allows_single_strip_p1024_p1536_while_verify_tbo_refuses() {
        use crate::mtp_serve::NamedSpecGraph;
        use crate::rank_group::{
            DpEpPrefillCandidate, DpEpRankAction, DpEpRankStepReport, DpEpStepKind,
        };

        let mk_spec =
            |name: &str, batch: usize, width: usize, drafts: usize, packed: usize| NamedSpecGraph {
                name: name.into(),
                graph: ember_core::mtp::SpecGraph {
                    batch,
                    width,
                    drafts,
                    packed,
                },
                device_prefix: true,
                draft_bindings: false,
                state_rows_per_request: width as u64,
                draft_cursor_lag: None,
            };
        let verifiers: Arc<[NamedSpecGraph]> = Arc::from(vec![
            mk_spec("packed-verify256x16-drafts5-tokens512", 256, 16, 5, 512),
            mk_spec("packed-verify256x16-drafts5-tokens768", 256, 16, 5, 768),
            mk_spec("packed-verify256x16-drafts5-tokens1024", 256, 16, 5, 1024),
            mk_spec("packed-verify256x16-drafts5-tokens1536", 256, 16, 5, 1536),
        ]);
        let proposals: Arc<[NamedSpecGraph]> = Arc::from(vec![mk_spec(
            "packed-proposal256x6-drafts5",
            256,
            6,
            5,
            256,
        )]);

        let build = |ep_max_local_tokens: usize| -> Vec<DpEpRankStepReport> {
            let mut reports: Vec<DpEpRankStepReport> = (0..4)
                .map(|rank| {
                    let spec_lanes = if rank == 0 { 0 } else { 256 };
                    DpEpRankStepReport {
                        continuous: true,
                        ep_hetero_recv_tokens: 16_384,
                        ep_max_local_tokens,
                        ep_tbo_hetero_recv_tokens: 8_192,
                        ep_prefill_tbo_min_tokens: 1_024,
                        ep_coexec_prefill_max_tokens: 2_048,
                        spec_lanes,
                        split_tokens: spec_lanes * 6,
                        max_split_tokens: 1_536,
                        hetero_split_verifiers: (spec_lanes > 0).then(|| Arc::clone(&verifiers)),
                        hetero_split_proposals: (spec_lanes > 0).then(|| Arc::clone(&proposals)),
                        zero_live_full_main_graph: Some("terminal_prefill256".into()),
                        zero_live_full_main_two_strip_graph: Some("terminal_prefill1024".into()),
                        zero_live_encoder_two_strip_graph: Some("prefill1024".into()),
                        ..Default::default()
                    }
                })
                .collect();
            reports[0].prefill_candidates.push(DpEpPrefillCandidate {
                graph: "prefill2048".into(),
                tokens: 2048,
                capacity: 2048,
                native: true,
                complete: false,
            });
            reports[0]
                .coexec_prefill_candidates
                .push(DpEpPrefillCandidate {
                    graph: "coexec_prefill2048".into(),
                    tokens: 2048,
                    capacity: 2048,
                    native: true,
                    complete: true,
                });
            reports
        };

        // 1. combined-1216 (`ep_max_local_tokens=1023`, `ep_prefill_tbo_min_tokens=1024`,
        //    `ep_coexec_prefill_max_tokens=2048`, verify TBO OFF): P=1024 & P=1536 are
        //    single-strip verifiers and must NOT be pruned below P=1536.
        let combined = crate::rank_group::decide_dp_ep_step(&build(1_023));
        assert_eq!(combined.kind, DpEpStepKind::HeteroSplit);
        for action in &combined.per_rank_actions[1..] {
            assert!(
                matches!(
                    action,
                    DpEpRankAction::SplitVerify { verify_graph, .. }
                        if verify_graph == "packed-verify256x16-drafts5-tokens1536"
                ),
                "combined-1216 must allow single-strip P=1536 verifier alongside coexec_prefill2048, got {action:?}"
            );
        }

        // 2. Verify-TBO package (`ep_max_local_tokens=626`, even with `coexec=2048`):
        //    must fail closed and refuse P=768/1024/1536 two-strip verifiers.
        let verify_tbo = crate::rank_group::decide_dp_ep_step(&build(626));
        assert_eq!(verify_tbo.kind, DpEpStepKind::HeteroSplit);
        for action in &verify_tbo.per_rank_actions[1..] {
            assert!(
                matches!(
                    action,
                    DpEpRankAction::SplitVerify { verify_graph, .. }
                        if verify_graph == "packed-verify256x16-drafts5-tokens512"
                ),
                "verify-TBO (max_local=626) must still refuse >626 verifiers, got {action:?}"
            );
        }
    }

    #[test]
    fn forced_or_settled_midpoint_verifier_respects_sa_headroom_and_preserves_c1024_chain() {
        use super::forced_or_settled_midpoint_verifier_with;
        use crate::mtp_serve::dp_ep_split_depth::{
            DpEpSplitMidpointBid, DpEpSplitMidpointState, DpEpSplitRankOutcome,
            MAX_DP_EP_SPLIT_PAIRS, MAX_DP_EP_SPLIT_RUNGS, SPLIT_CHAIN_WARMUP_STREAK,
        };
        use crate::mtp_serve::split_depth::{SplitLaneInput, SPLIT_COST_PROBE_SAMPLES};
        use crate::mtp_serve::NamedSpecGraph;
        use crate::rank_group::DpEpRankStepReport;

        let pair_idx =
            |u: usize, v: usize| u * MAX_DP_EP_SPLIT_RUNGS - (u * (u + 1)) / 2 + (v - u - 1);

        // Helper: calibrate & warm up a 4-rung SA verifier family so `predict_chained_packed`
        // would normally settle on rung index 1.
        let settle_family = |batch: usize, rungs: [usize; 4], max_p: usize| {
            let ladder: Vec<NamedSpecGraph> = rungs
                .iter()
                .map(|&p| NamedSpecGraph {
                    name: format!("packed-verify{batch}x16-drafts5-tokens{p}"),
                    graph: ember_core::mtp::SpecGraph {
                        batch,
                        width: 16,
                        drafts: 5,
                        packed: p,
                    },
                    device_prefix: true,
                    draft_bindings: false,
                    state_rows_per_request: 16,
                    draft_cursor_lag: None,
                })
                .collect();
            let state = DpEpSplitMidpointState::new(
                4,
                std::time::Duration::from_secs(5),
                crate::launch_plan::ProgressClock::new(4),
            );
            let mut delta_e = [0.0f64; MAX_DP_EP_SPLIT_PAIRS];
            delta_e[pair_idx(0, 1)] = 120.0;
            delta_e[pair_idx(0, 2)] = 140.0;
            delta_e[pair_idx(0, 3)] = 145.0;
            delta_e[pair_idx(1, 2)] = 20.0;
            delta_e[pair_idx(1, 3)] = 25.0;
            delta_e[pair_idx(2, 3)] = 5.0;
            let mut expected_at = [0.0f64; MAX_DP_EP_SPLIT_RUNGS];
            expected_at[..4].copy_from_slice(&[200.0, 320.0, 340.0, 345.0]);
            let lanes: Vec<SplitLaneInput<'_>> = (0..batch)
                .map(|slot| SplitLaneInput {
                    slot,
                    generation: 1,
                    ceiling: 6,
                    confidence: &[],
                })
                .collect();
            let bid =
                DpEpSplitMidpointBid::active(batch, max_p, &lanes, &rungs, expected_at, delta_e);
            let bids = vec![bid.clone(); 4];
            let mut step = 1u64;
            for &(p, emitted, wall) in &[
                (rungs[0], 200usize, 60_000u64),
                (rungs[1], 320, 70_000),
                (rungs[2], 340, 110_000),
                (rungs[3], 345, 160_000),
            ] {
                for _ in 0..SPLIT_COST_PROBE_SAMPLES {
                    for rank in 0..4 {
                        state.record_outcome(
                            rank,
                            DpEpSplitRankOutcome {
                                world_step: step,
                                batch,
                                packed: p,
                                submitted_lanes: batch,
                                emitted_tokens: emitted,
                                wall_us: wall,
                                steady: true,
                            },
                        );
                    }
                    step += 1;
                }
            }
            {
                let mut ctrl = state.controller().lock().unwrap();
                for _ in 0..SPLIT_CHAIN_WARMUP_STREAK {
                    assert_eq!(ctrl.elect(&bids, step).packed, rungs[1]);
                    step += 1;
                }
            }
            (ladder, state)
        };

        // 1. B=64 W=16 D=5 (`packeds=[256, 384, 768, 1024]`) with SA headroom
        //    (`64 * 6 = 384 < 1024`, `split_tokens = 1024 > 384`): MUST NOT freeze
        //    `V_settled = 384` — return `None` so `choose_split_verifier(..., sa_preview)` runs.
        let (ladder64, state64) = settle_family(64, [256, 384, 768, 1024], 1024);
        let elected64 = ladder64.last().unwrap();
        let mut reports64 = vec![DpEpRankStepReport::default(); 4];
        for r in &mut reports64 {
            r.spec_split_midpoint = true;
            r.spec_lanes = 64;
            r.split_submitted_lanes = 64;
            r.split_bounds_shape = Some((16, 6));
            r.split_tokens = 64 * 16;
            r.split_first_draft_floor = 128;
        }
        assert!(
            forced_or_settled_midpoint_verifier_with(
                &ladder64,
                elected64,
                &reports64,
                Some(&state64)
            )
            .is_none(),
            "SA-extended wave with packed headroom must not freeze V_settled pre-Phase-1"
        );

        // 2. Saturated C=1024 (`B=256 W=16 D=5, packeds=[512, 768, 1024, 1536]`,
        //    `256 + 6 <= 1536` and `split_tokens = 256 * 16 > 256 * 6`): unified host
        //    waterfill unlocks SA at C=1024 -> MUST return `None` so midpoint election runs.
        let (ladder256, state256) = settle_family(256, [512, 768, 1024, 1536], 1536);
        let elected256 = ladder256.last().unwrap();
        let mut reports256 = vec![DpEpRankStepReport::default(); 4];
        for r in &mut reports256 {
            r.spec_split_midpoint = true;
            r.spec_lanes = 256;
            r.split_submitted_lanes = 256;
            r.split_bounds_shape = Some((16, 6));
            r.split_tokens = 256 * 16;
            r.split_first_draft_floor = 512;
        }
        assert!(
            forced_or_settled_midpoint_verifier_with(
                &ladder256,
                elected256,
                &reports256,
                Some(&state256),
            )
            .is_none(),
            "saturated C=1024 with unified SA headroom (256+6<=1536) must not freeze V_settled"
        );

        // 3. When no lane can legally exceed `base_width` (`split_tokens == 256 * 6`),
        //    SA cannot extend any lane -> MUST keep settling on `V_settled` to preserve Chain.
        for r in &mut reports256 {
            r.split_tokens = 256 * 6;
        }
        let settled = forced_or_settled_midpoint_verifier_with(
            &ladder256,
            elected256,
            &reports256,
            Some(&state256),
        )
        .expect("SA-ineligible C=1024 (ceiling <= base_tokens) must preserve settled V_settled");
        assert_eq!(settled.graph.packed, 768);
    }
}
