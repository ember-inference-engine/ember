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
mod tests;
