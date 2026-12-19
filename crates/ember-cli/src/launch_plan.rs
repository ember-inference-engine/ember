//! One launch plan per step, decided once and executed by every rank.
//!
//! Ember's four ranks used to run the serving logic for themselves: each one
//! chose whether to snapshot, prefetch, restore a prefix or take the
//! speculative arm from its *own* cache/page/measurement state, so the ranks
//! stayed in step only while those states happened to be identical. #395 gave
//! every gated launch an identity and fails the world when they disagree; it
//! detects a desync, it does not prevent one.
//!
//! This module is the decision point. At every step boundary each rank submits
//! a [`StepReport`]: the lanes it holds, the prefix each lane could restore, the
//! checkpoints it could take, the successor launch it could prefetch, the
//! candidate decode cover, and the timing table it measured. One pure function,
//! [`plan_step`], turns those reports into one [`StepPlan`]: the world-agreed
//! live set, the per-lane prefix start, the checkpoint boundaries, the
//! successor launch, the arm and the cover. Every rank executes that plan; none
//! of them consults its own state for a gated decision.
//!
//! # Agreement rules
//!
//! The rules are deliberately conservative, because a launch cannot run on a
//! rank that lacks the state it names:
//!
//! * **lanes** — the intersection of every rank's live set. A lane one rank
//!   dropped is not launched by any rank; it goes to `retire` with
//!   [`RetireReason::Lost`], so every rank that still holds it — the rank
//!   carrying the local failure included — answers the same typed frame and
//!   finishes it at the same boundary instead of launching a shape their
//!   peers can no longer pair. A loss **every** rank reported is
//!   [`RetireReason::Failed`]: no survivor can answer for the world, so each
//!   rank keeps its own lane-local refusal and its typed code reaches the
//!   client. A pool shortage reported by any rank is the same world retirement
//!   with [`RetireReason::PoolExhausted`]:
//!   every rank ends the lane at this boundary and answers
//!   `finish_reason: "length"` + `ember.finish_detail:
//!   "kv_pool_pages_exhausted"`. A client event is [`RetireReason::Client`]
//!   and writes no frame: there is no client left.
//! * **state transfer** — a restore/init row and a snapshot checkpoint are
//!   read back after their launch, so the reporting rank carries each refusal
//!   in its **next step report**. A refused restore/init does **not** stop
//!   that rank's ladder: the rank keeps running exactly the launches the
//!   current plan names, but publishes nothing from the refused state, so its
//!   launch sequence stays lockstep with its peers and no peer's answer gains a
//!   byte the state did not own. The next plan retires the lane on every rank
//!   (no rank decodes a state a peer refused) and the world refusal replaces
//!   any suffix-local failure the refused state produced; a refused snapshot
//!   suppresses the checkpoint on every rank. The refusal never adds a second
//!   rendezvous: it travels in the same ordered plan stream every rank already
//!   follows.
//! * **prefetch** — the successor launch runs only when every rank's package
//!   verdict allows it and every rank names the same graph; its lanes are the
//!   world lanes every rank marks prefetchable.
//! * **prefix** — the step-0 report carries the span every rank *reserved*,
//!   and the plan carries the span that will actually run: it restores only
//!   when all ranks reserved the same non-zero length, otherwise the plan says
//!   zero for the demoted lane. The prefill ladder starts from the plan's
//!   value, not the local `resume.prefix_len`.
//! * **arm / cover / timing tables** — timing is measured on the leader only;
//!   its [`DenseFallbackPolicy`], acceptance estimate, speculative
//!   `RoundCosts` table and arm travel in the plan and replace every follower's
//!   copy. The cover is the leader's chosen group list — widths *and* rows, so
//!   a padded launch (`width > rows`) and a decomposition into exact groups
//!   both travel as data. A follower never measures a launch or a round into a
//!   decision, and the decode path stages [`StepPlan::cover_launches`], not its
//!   own copy of the policy.
//! * **decode partition** — the leader prices the complete wide partition at
//!   eight or more live lanes, or the historical full-live `RoundPlan` (its
//!   partial packed mask included) below eight, and the plan carries it
//!   verbatim. A boundary that reports joiners, retirements, or its own
//!   prefill-priced wave start carries no such decision: it asks for one
//!   actual-set fallback round on this same board. A steady mismatch is a
//!   typed [`StepFailure::WideState`] before any launch, never a second board
//!   or a rank-local re-price.
//!
//! # Cost
//!
//! One rendezvous per step (the [`PlanBoard`] mutex + condvar in a
//! same-process world; one all-gather of O(lanes) words per step if the world
//! is ever split across processes). It adds no device work and no copy of lane
//! state: the plan is shared as one `Arc`. The wave admission decision is part
//! of the step-0 plan, and a state-transfer or checkpoint refusal is part of
//! the next step plan, so there is exactly **one** plan stream per rank — no
//! admission board a rank can reach before or after a peer's step round.
//!
//! # Client-driven events
//!
//! A client disconnect is observed by whichever rank writes that lane's SSE
//! bytes. It does not change that rank's launch set directly: the rank reports
//! `retire` for the lane, and the next step plan retires it on every rank. The
//! same rule covers a cancellation. A disconnect can therefore delay a launch
//! decision by at most one step, and can never make two ranks run different
//! launches.
//!
//! # Idle and lost ranks
//!
//! A rank whose live set drains does not leave the wave: it keeps submitting
//! empty reports until [`StepPlan::world_idle`] says every rank is empty. A
//! lane-local failure is a `Lost` report, never a reason to stop reporting, so
//! one rank's failure cannot strand its peers on the board timeout.

use std::collections::{BTreeMap, BTreeSet};

use crate::mtp_serve::{AcceptanceEstimate, DenseFallbackPolicy, SpecArm};

mod board;
mod prefill;
mod prefill_costs;

pub(crate) use board::*;
pub(crate) use prefill::plan_step;
pub(crate) use prefill_costs::{PrefillCostTracker, PrefillRungCosts};
/// The generation of a direct client that carries no wave tag. The same value
/// [`crate::serve`] uses for an untagged dispatch.
pub(crate) const UNTAGGED_GENERATION: u64 = u64::MAX;

/// The stable identity of one request in one wave: the front's wave id and the
/// lane index inside it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct LaneKey {
    pub wave: u64,
    pub lane: usize,
}

impl LaneKey {
    pub(crate) const fn new(wave: u64, lane: usize) -> Self {
        Self { wave, lane }
    }
}

impl std::fmt::Display for LaneKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}:{}", self.wave, self.lane)
    }
}

/// One rank's restorable prefix for one request: `Some(tokens)` when this rank
/// could restore a cached prefix of `tokens` tokens, `None` when it would run a
/// full prefill.
///
/// The key is `(generation, physical request slot)`: the slot is stable across
/// the retirement of a sibling, so the step-0 decision can be applied after a
/// gone lane has been removed without shifting another lane's key.
///
/// The step-0 report carries every wave lane's reserved span; every later
/// boundary report carries the lanes **that boundary admitted**, because the
/// plan is also the join restore's decision point. A report that omitted a
/// joining lane would read as a miss and demote a world-wide hit.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct AdmissionReport {
    pub hits: BTreeMap<LaneKey, Option<usize>>,
    /// Only host-derived hits carry a stamp. Equal lengths alone cannot
    /// distinguish two publications of the same-sized checkpoint.
    pub host_origins: BTreeMap<LaneKey, [u8; 32]>,
    /// The speculative state a joining lane's staged ladder will restore.
    /// Empty for a dense ladder and for a lane whose MTP ladder has already
    /// completed. This is the draft-head state block, the Engram rows and the
    /// absolute positions the restored prefix hands the round; every rank must
    /// stage the same values or the world runs the miss, exactly as it does for
    /// a differing prefix length (`docs/442` §4.2).
    pub mtp: BTreeMap<LaneKey, Option<MtpState>>,
}

/// The MTP state a restored (or fresh) speculative ladder stages for one lane.
///
/// The plan owns the restore, so it also owns the three device values that make
/// the restore continuable: the draft-head state block (its base row and
/// execution rows hold the target and draft windows, the pending compression
/// state and `consumed_tokens`), the compact Engram rows the next rung stages,
/// and the absolute prompt positions that rung occupies. A rank that stages a
/// different block, row window or position would run a shape its peers cannot
/// pair; the plan demotes the lane before the first rung instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MtpState {
    /// Base row of the `execution_rows`-row speculative block.
    pub state_slot: i64,
    /// Rows in that block (`E`, the catalogue-wide maximum).
    pub execution_rows: u64,
    /// Compact Engram rows the next rung stages.
    pub engram_rows: usize,
    /// Absolute prompt positions `[start, end)` the next rung stages, taken
    /// from the staged ladder's rung at `next`. A lane whose ladder has
    /// completed reports no `MtpState` at all (`plan_report` maps
    /// `Live::mtp_prefill`), so this field never describes a finished ladder.
    pub positions: (usize, usize),
}

/// The admission decision every rank applies: `Some(tokens)` restores that
/// many tokens, `None` forces the miss path (a fresh page window and a full
/// prefill ladder).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct AdmissionPlan {
    pub restore: BTreeMap<LaneKey, Option<usize>>,
}

impl AdmissionPlan {
    /// The plan's decision for one request: `Some(Some(tokens))` restores,
    /// `Some(None)` forces the miss path, and `None` (the request was not in
    /// the leader's report) is treated by the caller as a forced miss, which is
    /// the decision every rank can execute.
    pub(crate) fn restore(&self, key: LaneKey) -> Option<Option<usize>> {
        self.restore.get(&key).copied()
    }
}

/// Decide every request's restore from the ranks' reports.
///
/// A hit is world-usable only when every rank reported the *same* non-zero
/// length. Any rank with a shorter hit, no hit, or a different length makes the
/// request a miss on every rank: the prefill ladder then starts at token zero
/// everywhere, which is exactly the ladder a rank without the prefix can run.
///
/// The decision is not a count. A lane a rank never named is demoted by the
/// same conservative rule but is retired `Lost` by [`plan_step`] and never
/// prefilled; a deferred re-stage keeps the same decision on two boundaries.
/// The serving path therefore counts a world miss once, where a rank actually
/// demotes a join's hit (`Serving::demote_wave_hit` /
/// `Serving::restage_demoted_join`), not here.
///
/// The rule covers both admissions a plan owns: the wave start (applied by
/// `apply_wave_restore` before the cohort is staged) and a continuous join
/// (decided by [`plan_work`], which demotes the join's already-staged ladder to
/// zero and re-stages it at the next boundary).
/// Inline bitset for physical request slots `0..512` with a lazy `BTreeSet`
/// fallback for out-of-range slots. Avoids per-step heap allocations on the
/// hot path while preserving exact `BTreeSet<i64>` semantics.
const INLINE_SLOT_SET_CAP: usize = 512;
const INLINE_SLOT_SET_WORDS: usize = INLINE_SLOT_SET_CAP / 64;

#[derive(Default)]
struct SlotSet {
    mask: [u64; INLINE_SLOT_SET_WORDS],
    overflow: Option<BTreeSet<i64>>,
}

impl SlotSet {
    #[inline]
    fn insert(&mut self, slot: i64) -> bool {
        if let Ok(bit) = usize::try_from(slot) {
            if bit < INLINE_SLOT_SET_CAP {
                let word = bit >> 6;
                let flag = 1u64 << (bit & 63);
                let fresh = self.mask[word] & flag == 0;
                self.mask[word] |= flag;
                return fresh;
            }
        }
        self.overflow.get_or_insert_with(BTreeSet::new).insert(slot)
    }

    #[inline]
    fn contains(&self, slot: i64) -> bool {
        if let Ok(bit) = usize::try_from(slot) {
            if bit < INLINE_SLOT_SET_CAP {
                return self.mask[bit >> 6] & (1u64 << (bit & 63)) != 0;
            }
        }
        self.overflow
            .as_ref()
            .is_some_and(|set| set.contains(&slot))
    }
}

/// Whether the unique set of `slots` equals the strictly ascending slice
/// `expected_sorted`. Fast-paths the common ascending order with zero
/// allocations, and uses an inline `[u64; 8]` bitmask for unsorted cohorts of
/// up to 512 lanes.
fn slots_set_eq_sorted<I>(slots: I, expected_sorted: &[i64]) -> bool
where
    I: Iterator<Item = i64> + Clone,
{
    if slots.clone().eq(expected_sorted.iter().copied()) {
        return true;
    }
    let len = expected_sorted.len();
    if len <= INLINE_SLOT_SET_CAP {
        let mut mask = [0u64; INLINE_SLOT_SET_WORDS];
        for slot in slots {
            let Ok(idx) = expected_sorted.binary_search(&slot) else {
                return false;
            };
            mask[idx >> 6] |= 1u64 << (idx & 63);
        }
        let full = len >> 6;
        let rem = len & 63;
        for &word in &mask[..full] {
            if word != u64::MAX {
                return false;
            }
        }
        if rem > 0 && mask[full] != (1u64 << rem) - 1 {
            return false;
        }
        return true;
    }
    let set: BTreeSet<i64> = slots.collect();
    set.iter().copied().eq(expected_sorted.iter().copied())
}

#[cfg(test)]
pub(crate) fn plan_admission(reports: &[AdmissionReport]) -> AdmissionPlan {
    plan_admission_by(reports, |report| report)
}

/// Borrowed form of [`plan_admission`] so [`plan_step`] never deep-clones each
/// rank's [`AdmissionReport`] on steady decode steps.
pub(crate) fn plan_admission_by<T>(
    reports: &[T],
    get: impl Fn(&T) -> &AdmissionReport,
) -> AdmissionPlan {
    if reports.is_empty()
        || reports.iter().all(|report| {
            let adm = get(report);
            adm.hits.is_empty() && adm.mtp.is_empty()
        })
    {
        return AdmissionPlan::default();
    }
    let first = get(&reports[0]);
    let any_mtp = reports.iter().any(|report| !get(report).mtp.is_empty());
    let any_host_origins = reports
        .iter()
        .any(|report| !get(report).host_origins.is_empty());
    if !any_mtp
        && !any_host_origins
        && reports.len() <= 16
        && reports[1..]
            .iter()
            .all(|peer| get(peer).hits.len() == first.hits.len())
    {
        let mut peers: [Option<std::collections::btree_map::Iter<'_, LaneKey, Option<usize>>>; 15] =
            [const { None }; 15];
        for (slot, peer) in peers.iter_mut().zip(&reports[1..]) {
            *slot = Some(get(peer).hits.iter());
        }
        let peer_count = reports.len() - 1;
        let mut restore = BTreeMap::new();
        let mut uniform = true;
        for (&key, &first_hit) in &first.hits {
            let hit = first_hit.filter(|n| *n > 0);
            let mut agreed = hit.is_some();
            for peer_iter in &mut peers[..peer_count] {
                let Some((&peer_key, &peer_hit)) = peer_iter.as_mut().and_then(Iterator::next)
                else {
                    uniform = false;
                    break;
                };
                if peer_key != key {
                    uniform = false;
                    break;
                }
                if agreed && peer_hit != hit {
                    agreed = false;
                }
            }
            if !uniform {
                break;
            }
            restore.insert(key, agreed.then_some(hit).flatten());
        }
        if uniform {
            return AdmissionPlan { restore };
        }
    }
    let mut restore = BTreeMap::new();
    let keys: BTreeSet<LaneKey> = reports
        .iter()
        .flat_map(|report| {
            let adm = get(report);
            adm.hits.keys().copied().chain(adm.mtp.keys().copied())
        })
        .collect();
    for key in keys {
        let hit = first.hits.get(&key).copied().flatten().filter(|n| *n > 0);
        let state = if any_mtp {
            first.mtp.get(&key).copied().flatten()
        } else {
            None
        };
        let origin = if any_host_origins {
            first.host_origins.get(&key)
        } else {
            None
        };
        let decision = hit.filter(|&len| {
            reports[1..].iter().all(|report| {
                let peer = get(report);
                peer.hits.get(&key) == Some(&Some(len))
                    && (!any_mtp || peer.mtp.get(&key).copied().flatten() == state)
                    && (!any_host_origins || peer.host_origins.get(&key) == origin)
            })
        });
        restore.insert(key, decision);
    }
    AdmissionPlan { restore }
}

/// One rank's view of one live lane at the next step boundary.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LaneReport {
    /// The lane takes part in this step on this rank.
    pub live: bool,
    /// A client event this rank observed makes the lane end at this boundary.
    pub retire: bool,
    /// This rank lost the lane locally (a lane-local failure). The world must
    /// retire it on every rank; the survivors answer with the typed
    /// [`RetireReason::Lost`] frame instead of a truncated success.
    pub lost: bool,
    /// The lane already produced its last token on this rank (adopted at this
    /// boundary after a `max_tokens` 1 or stopping prefill). It is answered
    /// after this plan (`sweep_done_lanes`) and never decoded, so no carried
    /// partition may cover it: its boundary takes the fallback board.
    pub finished: bool,
    /// This rank's KV pool could not fund the lane's next page after idle
    /// eviction. One rank's shortage is the world's shortage: every rank ends
    /// the lane at the same boundary with
    /// [`RetireReason::PoolExhausted`]; its siblings keep decoding.
    pub pool_exhausted: bool,
    /// Tokens this rank's prefix cache holds for the lane (0 = full prefill).
    pub prefix_len: usize,
    /// This rank can launch the successor dense step for the lane.
    pub prefetch: bool,
    /// The arm this lane's state block was written for, as this rank observed
    /// it: `Speculative` when the lane carries the sidecar its own prefill
    /// installed, `Dense` when it does not. `None` on a rank with no MTP
    /// catalog. The world-agreed per-lane arms are [`StepPlan::arms`]: a mixed
    /// cohort is legitimate, so the aggregate [`StepPlan::arm`] is only a
    /// floor and never a lane's own launch.
    pub arm: Option<crate::mtp_serve::SpecArm>,
    /// Accepted prompt-checkpoint span, or zero before prefill completes.
    pub cut_span: usize,
}

impl LaneReport {
    /// A lane this rank holds, takes part in the step, and can prefetch.
    #[cfg(test)]
    pub(crate) fn live(_slot: i64, prefix_len: usize) -> Self {
        Self {
            live: true,
            retire: false,
            lost: false,
            finished: false,
            pool_exhausted: false,
            prefix_len,
            prefetch: false,
            arm: None,
            cut_span: 0,
        }
    }
}

/// One live lane as a rank holds it at the boundary that prices a wide
/// partition. The plan is executable only when every rank reports the same
/// ordered identity and at least the planned legal ceiling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WideLaneReport {
    pub slot: i64,
    /// The sidecar's request generation, or the admission generation for a
    /// dense lane: the state row the launch will write.
    pub generation: i64,
    pub speculable: bool,
    /// This lane needs a width-one graph (grammar, retry pin). A host-stop
    /// lane is held to one row by `ceiling` instead.
    pub width_one: bool,
    /// The lane's legal speculative transition before any shape cap.
    pub ceiling: usize,
}

/// One rank's ordered wide-lane facts. A wide plan is world-voted only when
/// every report lists the same lanes in the same order with the same identity
/// and enough budget for every planned length.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct WideReport {
    pub lanes: Vec<WideLaneReport>,
}

/// Why the plan retires a lane at this boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RetireReason {
    /// Client left without a world-agreed prompt checkpoint. Release without a reply.
    Client,
    /// Every rank accepted this prompt endpoint before the client left.
    ClientWithCheckpoint(usize),
    /// At least one rank lost the lane (a lane-local failure or a lane that
    /// stopped being named) while another rank still holds it healthy. Every
    /// rank ends it; every rank that still holds it — including a rank whose
    /// lane already carries its own pending failure — answers the client with
    /// the typed `lane_retired` frame, so a world never publishes a truncated
    /// success and never answers one rank's local cause beside its peers'
    /// retirement.
    Lost,
    /// Every rank lost the lane locally at this boundary. There is no
    /// surviving rank to answer for the world, so each rank keeps its own
    /// lane-local refusal and its typed code reaches the client. The refusal
    /// is deterministic (a grammar, sampling or device code), so the bytes
    /// still agree across ranks; a rank that reported the loss without a
    /// cause answers the typed `lane_retired` rather than a truncated
    /// success.
    Failed,
    /// At least one rank's KV pool could not fund the lane's next page after
    /// idle-prefix eviction. Every rank ends the lane at this boundary and the
    /// client is told `finish_reason: "length"` with
    /// `ember.finish_detail: "kv_pool_pages_exhausted"`; the lane is not
    /// reported as failed and its siblings keep decoding.
    PoolExhausted,
    /// One rank read its admitted restore/init row back as not this request's.
    /// The row is only known after the state launch, so the rank keeps running
    /// the launches the current plan names, publishes nothing from the refused
    /// state, and reports the refusal in its next step report. The plan retires
    /// the lane on every rank at that boundary, before any rank decodes the
    /// refused state: the launch sequence stays lockstep and the siblings keep
    /// running. The typed client failure is the serving path's
    /// `WorldRestoreRefused`, which wins over any lane-local failure the
    /// refused state produced.
    RestoreRefused,
}

/// Reference-counted immutable slice replacing per-step `Vec<T>` clones across
/// [`StepReport`], [`StepPlan`], [`CoverGroup`], and [`PrefetchPlan`].
///
/// Empty slices stay `None` (zero heap allocations and zero atomic refcount
/// operations); non-empty slices clone in O(1) with zero heap allocations.
/// `Deref<Target = [T]>` and `PartialEq<Vec<T>>` keep indexing, iteration, and
/// assertions transparent.
#[derive(Clone)]
pub(crate) struct SharedSlice<T>(Option<std::sync::Arc<[T]>>);

impl<T> Default for SharedSlice<T> {
    #[inline]
    fn default() -> Self {
        Self(None)
    }
}

impl<T> SharedSlice<T> {
    #[inline]
    pub(crate) const fn empty() -> Self {
        Self(None)
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[T] {
        match &self.0 {
            Some(arc) => arc,
            None => &[],
        }
    }

    #[cfg(test)]
    pub(crate) fn ptr_eq(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (Some(a), Some(b)) => std::sync::Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        }
    }
}

impl<T: std::fmt::Debug> std::fmt::Debug for SharedSlice<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(self.as_slice(), f)
    }
}

impl<T> std::ops::Deref for SharedSlice<T> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T> AsRef<[T]> for SharedSlice<T> {
    #[inline]
    fn as_ref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: PartialEq> PartialEq for SharedSlice<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: Eq> Eq for SharedSlice<T> {}

impl<T: PartialEq> PartialEq<Vec<T>> for SharedSlice<T> {
    #[inline]
    fn eq(&self, other: &Vec<T>) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: PartialEq> PartialEq<SharedSlice<T>> for Vec<T> {
    #[inline]
    fn eq(&self, other: &SharedSlice<T>) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: PartialEq, const N: usize> PartialEq<[T; N]> for SharedSlice<T> {
    #[inline]
    fn eq(&self, other: &[T; N]) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: PartialEq> PartialEq<[T]> for SharedSlice<T> {
    #[inline]
    fn eq(&self, other: &[T]) -> bool {
        self.as_slice() == other
    }
}

impl<T> From<Vec<T>> for SharedSlice<T> {
    #[inline]
    fn from(v: Vec<T>) -> Self {
        if v.is_empty() {
            Self(None)
        } else {
            Self(Some(std::sync::Arc::from(v)))
        }
    }
}

impl<T: Clone> From<&[T]> for SharedSlice<T> {
    #[inline]
    fn from(s: &[T]) -> Self {
        if s.is_empty() {
            Self(None)
        } else {
            Self(Some(std::sync::Arc::from(s)))
        }
    }
}

impl<T, const N: usize> From<[T; N]> for SharedSlice<T> {
    #[inline]
    fn from(arr: [T; N]) -> Self {
        if N == 0 {
            Self(None)
        } else {
            Self(Some(std::sync::Arc::from(arr)))
        }
    }
}

impl<T> FromIterator<T> for SharedSlice<T> {
    #[inline]
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        Self::from(iter.into_iter().collect::<Vec<T>>())
    }
}

impl<'a, T> IntoIterator for &'a SharedSlice<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

/// One covered decode launch: the lane slots it stages and the captured width
/// its graph bakes. A padded launch stages a dead tail, so `width` can exceed
/// `slots.len()`; an exact-width group has `width == slots.len()`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CoverGroup {
    pub slots: SharedSlice<i64>,
    pub width: usize,
}

/// The policy class a joining lane's next prefill turn is priced under.
///
/// The order is the launch order: a resident-prefix hit is served before a
/// cold lane, and a cold lane before a giant that would otherwise hold the
/// machine for tens of seconds. The thresholds are policy, not measurements;
/// they are the ones in the track G design (`#456` comment 18379, §3.6):
/// 32 k resident tokens makes a hit, an 8 k suffix makes it interactive,
/// 256 k prompt (or 32 k uncached) makes a giant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum LaneClass {
    /// A resident prefix of at least 32 k with a suffix of at most 8 k.
    InteractiveHit,
    /// A resident prefix of at least 32 k with a longer suffix.
    BulkHit,
    /// A lane that is neither a resident-prefix hit nor a giant.
    Cold,
    /// A prompt over 256 k, or more than 32 k uncached tokens: background work
    /// that must not choose the step's shape.
    Giant,
}

/// Resident-prefix length that makes a lane a cache hit.
pub(crate) const HIT_PREFIX_TOKENS: usize = 32 * 1024;
/// Suffix length that makes a hit interactive.
pub(crate) const INTERACTIVE_SUFFIX_TOKENS: usize = 8 * 1024;
/// Prompt length that makes a cold lane a giant.
pub(crate) const GIANT_PROMPT_TOKENS: usize = 256 * 1024;
/// Uncached length that makes a cold lane a giant.
pub(crate) const GIANT_UNCACHED_TOKENS: usize = 32 * 1024;
/// The decode target a prefill turn may extend.
pub(crate) const PREFILL_TBT_TARGET_US: u64 = 150_000;
/// A prefill turn never buys a decode stall below this bound.
pub(crate) const PREFILL_MIN_STALL_US: u64 = 64_000;
/// Base-path upper bound on a single boundary's prefill stall budget (at
/// `decoding_rows + runnable_joiners <= PREFILL_WIDE_FLEET_LANES`). Wide fleets
/// scale beyond this up to [`PREFILL_WIDE_MAX_STALL_US`].
pub(crate) const PREFILL_MAX_STALL_US: u64 = 200_000;

/// Shared stall allowance for a priced decode step, before charging any prefill.
pub(crate) fn prefill_stall_us(decode_us: u64) -> u64 {
    PREFILL_TBT_TARGET_US
        .saturating_sub(decode_us)
        .clamp(PREFILL_MIN_STALL_US, PREFILL_MAX_STALL_US)
}

/// Wide-fleet threshold above which the prefill stall budget scales with queued
/// non-giant joiners instead of clamping to the 64 ms decode-time floor. At
/// `decoding_rows + runnable_joiners <= 64`, returns `prefill_stall_us(decode_us)`.
pub(crate) const PREFILL_WIDE_FLEET_LANES: usize = 64;
/// Per-joiner stall allowance for wide fleets (~one calibrated suffix turn).
pub(crate) const PREFILL_WIDE_STALL_PER_JOINER_US: u64 = 128_000;
/// Upper bound on a single wide-fleet boundary's prefill stall budget (~13.3x
/// [`PREFILL_TBT_TARGET_US`], matching the calibrated wide-fleet ceiling).
pub(crate) const PREFILL_WIDE_MAX_STALL_US: u64 = 2_000_000;

/// Shared stall allowance for a priced decode step, scaling with queued joiners
/// when the active fleet (`decoding_rows + runnable_joiners`) exceeds 64 lanes.
pub(crate) fn prefill_stall_us_for_fleet(
    decode_us: u64,
    decoding_rows: usize,
    runnable_joiners: usize,
) -> u64 {
    let base = prefill_stall_us(decode_us);
    if decoding_rows.saturating_add(runnable_joiners) <= PREFILL_WIDE_FLEET_LANES
        || runnable_joiners == 0
    {
        return base;
    }
    let queued_us = u64::try_from(runnable_joiners)
        .unwrap_or(u64::MAX)
        .saturating_mul(PREFILL_WIDE_STALL_PER_JOINER_US);
    base.max(queued_us.min(PREFILL_WIDE_MAX_STALL_US))
}

/// Every fourth boundary reserves one launch for a waiting giant.
pub(crate) const GIANT_TURN_EVERY: u64 = 4;
/// Rungs after the next one a report carries, so the plan can order a
/// joiner's consecutive rungs in one boundary. With online measured rung costs
/// (`PrefillRungCosts`), state transfers (`init`/`restore`/`snapshot`) and
/// short prefill chunks cost milliseconds rather than the legacy 36 ms floor,
/// so a multi-chunk ladder up to 8 rungs can fit inside one stall budget.
pub(crate) const PREFILL_AHEAD_RUNGS: usize = 7;

/// One staged prefill launch, as a rank reports it: the prompt positions the
/// rung stages and the modeled launch cost the budget charges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PrefillWindow {
    /// First prompt position the rung stages.
    pub start: usize,
    /// One past the last prompt position the rung stages.
    pub end: usize,
    /// The measured launch cost of this rung, from the shared table. A
    /// non-prefill rung (init, snapshot, an MTP helper) has an empty window and
    /// is charged the narrowest prefill cost, never zero.
    pub cost_us: u64,
}

impl PrefillWindow {
    /// Prompt tokens this rung stages.
    pub(crate) fn tokens(&self) -> usize {
        self.end.saturating_sub(self.start)
    }
}

/// The rank-local state of a deferred host-tier return for one joining lane.
///
/// A `Ready` rank has uploaded and fenced every image byte but has published
/// nothing: the all-rank plan vote is still the only authorisation to promote
/// the image into a resident checkpoint. `Failed` is terminal for this ticket
/// (its lease and row were rolled back); no `Ready` on any rank may be consumed
/// while another reports `Failed`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum HostRestorePhase {
    /// This lane is not a deferred host return.
    #[default]
    None,
    /// The image is still being fed in bounded slices between decode rounds.
    Pending,
    /// Every byte is uploaded and fenced; promotion waits for the world vote.
    Ready,
    /// The ticket failed and was rolled back; the lane must take the miss path
    /// on every rank.
    Failed,
}

/// One rank's prefill state for one joining lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PrefillReport {
    /// The lane's whole prompt, as this rank tokenised it.
    pub prompt_len: usize,
    /// Tokens this rank's ladder starts after.
    pub prefix_len: usize,
    /// The next rung this rank would launch; `None` when the ladder is done
    /// and the lane waits for the world to agree on its adoption.
    pub next: Option<PrefillWindow>,
    /// The rungs that follow `next`, in ladder order; `None` past the ladder's
    /// end or past the lookahead. The plan may order them behind `next` in the
    /// same boundary while their priced cost fits the stall budget, so they
    /// are part of the window every rank must agree on. Dense and MTP ladders
    /// both report them.
    pub ahead: [Option<PrefillWindow>; PREFILL_AHEAD_RUNGS],
    /// Rungs this ladder has already launched. Every rank executes the same
    /// turns, so this is a world-identical fairness key: a lane that has not
    /// advanced goes before one that has, which keeps a long ladder from
    /// monopolizing every boundary's single turn. A launched rung is also the
    /// line after which a prefix disagreement cannot be re-staged
    /// (`PrefillFailure::Prefix`).
    pub launched: usize,
    /// The speculative state the next rung stages, when this is an MTP ladder.
    /// The plan requires every rank to report the same block, Engram rows and
    /// positions; an unlaunched disagreement is a demotion, a launched one is
    /// a typed failure.
    pub mtp: Option<MtpState>,
    /// This rank is holding the lane for a world fact (a refused restore or
    /// snapshot). A completed but held lane is not `ready`: the fact decides
    /// its next step, and the peers may already have adopted it. The plan
    /// neither retires nor advances it.
    pub held: bool,
    /// How long this lane has been admitted (the plan's age key).
    pub waited_us: u64,
    /// The rank-neutral identity this lane's restore would publish. Only a
    /// host-tier return carries one; every rank must report the same value or
    /// the plan demotes the lane, exactly as the wave admission vote does.
    pub host_origin: Option<[u8; 32]>,
    /// Where this rank's deferred host return is. `None` keeps the ordinary
    /// joining-lane paths byte-identical.
    pub host_restore: HostRestorePhase,
}

/// One prefill launch the plan orders for this step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PrefillTurn {
    pub slot: i64,
    pub start: usize,
    pub end: usize,
    pub tokens: usize,
    pub cost_us: u64,
    pub class: LaneClass,
}

/// The budget the plan's prefill turns were chosen under.
///
/// `stall_us` is the decode stall the turns may add, derived from the target
/// inter-token time minus the priced decode step (`tbt_target_us - T(width)`),
/// clamped. It is a model over the measured launch table, not a wall-clock
/// measurement. The first turn is never skipped to fit the budget: at least
/// one turn runs whenever a joining lane has a rung, so every joiner advances.
/// Every later turn, a second lane's rung or a lane's following rung, fits it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WorkBudget {
    /// Decoding rows this step covers (the prefill is priced against them).
    pub decode_rows: usize,
    /// World-agreed runnable joiners before this boundary spends its budget.
    pub runnable_joiners: usize,
    /// Prompt tokens the planned turns stage in total.
    pub prefill_tokens: usize,
    /// Planned prefill launches.
    pub prefill_launches: usize,
    /// Decode stall the turns may add, in microseconds.
    pub stall_us: u64,
    /// The inter-token target the stall was derived from.
    pub tbt_target_us: u64,
}

/// The prefill work one step owns.
///
/// This is a field of [`StepPlan`], not a second decision: the leader chooses
/// it once from the same reports, and every rank executes the same turns. A
/// step with no joining lane carries `None`, so the no-joiner path is
/// byte-identical to #449's.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct StepWork {
    /// The turns every rank launches, in launch order. A joining lane may own
    /// several consecutive turns (its slice of this boundary); they are
    /// adjacent and in ladder order. The plan names the exact window each rank
    /// stages; a rank whose local rung disagrees fails the step before any
    /// launch.
    pub prefill: Vec<PrefillTurn>,
    /// Joining lanes every rank reported as prefill-complete. The plan orders
    /// no turn for them; the serving path may adopt them after this plan.
    pub ready: Vec<i64>,
    /// Joining lanes whose ladder is complete but for which one rank was
    /// holding a world fact when it reported (a refused snapshot checkpoint;
    /// a refused restore retires the lane at the same plan instead). The plan
    /// neither advances nor adopts them: this boundary's plan applies the
    /// fact, and the peers never held it, so no rank may decide from
    /// rank-local state. The serving path keeps every one of them in
    /// `joining` and waits for a later plan; once every report names the lane
    /// complete and none holds a fact, that plan names it `ready`. A lane that
    /// instead disappears from a rank's report is retired `Lost` by the
    /// partial pre-pass, never adopted. This is the plan-derived "wait",
    /// distinct from a completed lane the world never agreed it is ready:
    /// that lane is in neither list and the serving path fails the step typed.
    pub waiting: Vec<i64>,
    /// Joining lanes whose staged ladder the world refused: the ranks'
    /// restored prefixes disagreed, so the plan's prefix for the slot is zero
    /// (the miss every rank can run) while the ladder every rank staged starts
    /// at its own local span. No rung has launched for them (a divergence
    /// after a launch is [`PrefillFailure::Prefix`]), so the serving path
    /// demotes each to a fresh miss and re-stages its ladder from token zero
    /// after this plan; the **next** plan prices the miss ladder's first rung.
    /// That is the two-boundary handshake the staged-before-plan order forces.
    /// A slot here is neither a turn nor `ready`.
    pub restage: Vec<i64>,
    /// Joining lanes whose deferred host return every rank reported `Ready`.
    /// The spans and origins agreed, so this plan is the one world decision
    /// that authorises promotion: the serving path publishes each image,
    /// re-admits the resident hit and stages its ladder after this plan. The
    /// **next** plan prices the staged first rung. A slot here is neither a
    /// turn nor `ready`, so no rank may consume the restore before the world
    /// has voted on the staged ladder.
    pub stage_restore: Vec<i64>,
    /// The class every joining lane was priced under (diagnostic and the next
    /// plan's order).
    pub classes: BTreeMap<i64, LaneClass>,
    /// The budget the turns were chosen under.
    pub budget: WorkBudget,
    /// No rank has a decoding lane: every lane is still prefilling, so the
    /// whole ladder is the step and the budget does not bind (`budget` is
    /// zeroed). Every rank runs the plan's lanes in `prefill` order, whole
    /// ladder each.
    pub drained: bool,
}

/// A step plan the world cannot execute.
///
/// The decision is still taken once and handed to every rank: a rank must not
/// discover a broken cover after it has launched a shape its peers cannot
/// pair, and every rank must fail the same boundary with the same cause. The
/// serving path turns this into the step's typed failure before any launch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum StepFailure {
    /// The leader's cover is not a launch list this world can execute.
    Cover(CoverFailure),
    /// The ranks do not agree on a joining lane's next prefill launch.
    Prefill(PrefillFailure),
    /// A live peer cannot stage the leader's wide partition from its rows.
    WideState { rank: usize },
    /// A report disagrees about the boot's mask/fallback mode or its prefill
    /// pricing role. There is no world decision to carry; fail closed before a
    /// launch rather than let a rank enter a different board or shape.
    ReportMode { rank: usize },
}

impl StepFailure {
    /// Whether this refusal ends only the wave that asked for the plan: every
    /// rank read the same plan and fails the same step before any launch. A
    /// [`Self::ReportMode`] disagreement is already a desync and aborts.
    pub(crate) fn wave_scoped(&self) -> bool {
        !matches!(self, Self::ReportMode { .. })
    }
}

impl std::fmt::Display for StepFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cover(error) => write!(f, "cover: {error}"),
            Self::Prefill(error) => write!(f, "prefill: {error}"),
            Self::WideState { rank } => {
                write!(f, "wide partition disagrees with rank {rank}'s live rows")
            }
            Self::ReportMode { rank } => {
                write!(f, "rank {rank} reports a different mask/fallback mode")
            }
        }
    }
}

/// Why the reports cannot be turned into one prefill turn list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum PrefillFailure {
    /// A report that should name the lane's prefill does not. `plan_step`
    /// retires a partial lane before this point, so this is a defence against
    /// a future caller, not a reachable serving state.
    Missing { slot: i64 },
    /// The ranks tokenised different prompt lengths for the lane, so their
    /// ladders cannot describe the same rung.
    PromptLen { slot: i64 },
    /// The ranks' next rungs differ, so they would launch different shapes.
    Window { slot: i64 },
    /// The ranks restored different prefixes for a joining lane **after a rung
    /// had launched**. A ladder staged before its first launch can be demoted
    /// (the plan names zero and the serving path re-stages it from zero at the
    /// next staging boundary); one already in flight cannot, because every
    /// rank's subsequent launch would differ. There is no world-agreed shape
    /// left, so the step fails typed.
    Prefix { slot: i64 },
    /// The ranks staged different MTP state (block base, execution rows,
    /// Engram rows or positions) for the lane. Unlike a prefix disagreement,
    /// the ladder's token start may be identical while its device shape is
    /// not; after a rung has launched there is no repair.
    Mtp { slot: i64 },
    /// A deferred host return's ranks disagreed about its publication identity
    /// (span or rank-neutral origin) or one ticket failed **after** a rung had
    /// launched. The surviving ranks cannot silently drop bytes they already
    /// prefilled from, so the step fails typed instead of consuming a
    /// rank-local restore.
    HostRestore { slot: i64 },
}

impl std::fmt::Display for PrefillFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Missing { slot } => {
                write!(f, "a report does not name the prefill state of slot {slot}")
            }
            Self::PromptLen { slot } => write!(
                f,
                "the ranks report different prompt lengths for prefilling slot {slot}"
            ),
            Self::Window { slot } => write!(
                f,
                "the ranks report different next rungs for prefilling slot {slot}"
            ),
            Self::Prefix { slot } => write!(
                f,
                "the ranks restored different prefixes for prefilling slot {slot}"
            ),
            Self::Mtp { slot } => write!(
                f,
                "the ranks staged different speculative state for prefilling slot {slot}"
            ),
            Self::HostRestore { slot } => write!(
                f,
                "the ranks disagree on the deferred host restore of prefilling slot {slot} \
                 after a rung launched"
            ),
        }
    }
}

impl std::error::Error for PrefillFailure {}

impl std::error::Error for StepFailure {}

/// Why a cover is not a launch list for the rows the step stages.
///
/// These are the cases with no world-agreed execution: a group that names no
/// row or a width narrower than its rows, a duplicated row, a row the leader
/// did not report, a staged row the plan does not name, or a row order the
/// decode path cannot stage. A row the world retired at the boundary is not a
/// failure: [`plan_step`] builds the cover after that decision, so the row is
/// simply not in the plan's lane set (`retire` names it).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum CoverFailure {
    /// The leader reported a group with no rows.
    EmptyGroup { index: usize },
    /// A group's captured width is narrower than the rows it names.
    WidthBelowRows {
        index: usize,
        width: usize,
        rows: usize,
    },
    /// The same row appears twice in the cover.
    DuplicateSlot { slot: i64 },
    /// The cover names a row the leader's own report did not carry.
    UnreportedSlot { slot: i64 },
    /// This step stages a row the plan's cover does not name.
    UnplannedRow { slot: i64 },
    /// The plan's rows do not follow the order the decode path stages.
    OutOfOrder,
    /// A cover wave's plan names no cover for a non-empty cohort.
    NoCover,
}

impl std::fmt::Display for CoverFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyGroup { index } => write!(f, "cover group {index} names no rows"),
            Self::WidthBelowRows { index, width, rows } => {
                write!(
                    f,
                    "cover group {index} has captured width {width} for {rows} rows"
                )
            }
            Self::DuplicateSlot { slot } => write!(f, "the cover names slot {slot} twice"),
            Self::UnreportedSlot { slot } => write!(
                f,
                "the cover names slot {slot}, which the leader's report does not carry"
            ),
            Self::UnplannedRow { slot } => write!(
                f,
                "the step stages slot {slot}, which the plan's cover does not name"
            ),
            Self::OutOfOrder => write!(f, "the plan's cover does not follow the staged row order"),
            Self::NoCover => write!(f, "the plan names no cover for a cover wave"),
        }
    }
}

impl std::error::Error for CoverFailure {}

/// A plan round that did not reach every rank in time.
///
/// The round is a *wave*-scoped failure, not a world abort: a rank that opens
/// the next plan key while its peers are still in an earlier wave would
/// otherwise poison the whole board and stop the continuous front for good.
/// The board drops the undecided round, records this failure for its key, and
/// lets every rank that submitted (or submits late) fail the same wave typed.
/// The next key is a fresh round; ranks that were behind catch up with at most
/// one extra failed wave each.
///
/// The display text is deliberately independent of the key and the rank: the
/// same failure is answered to every lane of the wave, and the world front
/// compares those bytes across ranks. A key in the message would make two
/// ranks' refusals differ when they arrived at different keys.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PlanTimeout {
    /// The round that timed out. Diagnostic only; not part of the display.
    #[allow(dead_code)] // read by the typed tests, never by the display
    pub(crate) key: u64,
}

impl std::fmt::Display for PlanTimeout {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(
            "the launch plan board timed out waiting for every rank to reach the plan \
             boundary; the wave failed and the world continued",
        )
    }
}

impl std::error::Error for PlanTimeout {}

/// The successor dense launch the plan orders after this step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PrefetchPlan {
    pub graph: std::sync::Arc<str>,
    pub slots: SharedSlice<i64>,
}

/// Inline capacity of [`SlotMap`]: covers every steady narrow TP4 cohort up to
/// `C32` with zero heap allocations and zero cross-thread remote frees, while
/// transparently spilling to a contiguous `Vec` for wider cohorts.
pub(crate) const INLINE_SLOT_MAP_CAP: usize = 32;

/// Copy value type with a zero-cost sentinel element for inline [`SlotMap`]
/// storage (unused tail elements past `len` are never exposed).
pub(crate) trait SlotMapValue: Copy {
    const EMPTY: Self;
}

impl SlotMapValue for usize {
    const EMPTY: Self = 0;
}

impl SlotMapValue for SpecArm {
    const EMPTY: Self = SpecArm::Dense;
}

impl SlotMapValue for LaneReport {
    const EMPTY: Self = Self {
        live: false,
        retire: false,
        lost: false,
        finished: false,
        pool_exhausted: false,
        prefix_len: 0,
        prefetch: false,
        arm: None,
        cut_span: 0,
    };
}

#[derive(Clone)]
enum SlotMapStorage<V: SlotMapValue> {
    Empty,
    Inline {
        len: usize,
        entries: [(i64, V); INLINE_SLOT_MAP_CAP],
    },
    Heap(Vec<(i64, V)>),
}

/// Contiguous sorted slot-keyed map replacing scattered `BTreeMap<i64, V>`
/// nodes on per-step world reports and plans.
///
/// Steady decode waves up to [`INLINE_SLOT_MAP_CAP`] (32) lanes stay completely
/// inline with zero heap allocations, while wider cohorts spill seamlessly to a
/// contiguous sorted `Vec` — preserving exact ascending iteration order and
/// `BTreeMap`-compatible lookup/entry semantics.
#[derive(Clone)]
pub(crate) struct SlotMap<V: SlotMapValue> {
    storage: SlotMapStorage<V>,
}

impl<V: SlotMapValue> Default for SlotMap<V> {
    #[inline]
    fn default() -> Self {
        Self {
            storage: SlotMapStorage::Empty,
        }
    }
}

impl<V: SlotMapValue + PartialEq> PartialEq for SlotMap<V> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<V: SlotMapValue + Eq> Eq for SlotMap<V> {}

impl<V: SlotMapValue + std::fmt::Debug> std::fmt::Debug for SlotMap<V> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_map().entries(self.iter()).finish()
    }
}

#[cfg(test)]
pub(crate) enum SlotMapEntry<'a, V: SlotMapValue> {
    Occupied(&'a mut V),
    Vacant {
        map: &'a mut SlotMap<V>,
        index: usize,
        key: i64,
    },
}

#[cfg(test)]
impl<'a, V: SlotMapValue> SlotMapEntry<'a, V> {
    pub(crate) fn or_insert(self, default: V) -> &'a mut V {
        match self {
            Self::Occupied(v) => v,
            Self::Vacant { map, index, key } => {
                map.insert_at(index, (key, default));
                &mut map.as_mut_slice()[index].1
            }
        }
    }

    pub(crate) fn or_insert_with(self, f: impl FnOnce() -> V) -> &'a mut V {
        match self {
            Self::Occupied(v) => v,
            Self::Vacant { map, index, key } => {
                map.insert_at(index, (key, f()));
                &mut map.as_mut_slice()[index].1
            }
        }
    }
}

impl<V: SlotMapValue> SlotMap<V> {
    #[cfg(test)]
    #[inline]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub(crate) fn with_capacity(capacity: usize) -> Self {
        if capacity <= INLINE_SLOT_MAP_CAP {
            Self::default()
        } else {
            Self {
                storage: SlotMapStorage::Heap(Vec::with_capacity(capacity)),
            }
        }
    }

    #[inline]
    fn sort_and_dedup_last_wins_slice(entries: &mut [(i64, V)]) -> usize {
        if entries.len() <= 1 {
            return entries.len();
        }
        // Fast path: check uniqueness for slots in `0..1024` using a 128-byte
        // stack bitset. When all keys are distinct (the steady serving case),
        // an in-place unstable sort produces the exact same sorted sequence
        // with zero auxiliary heap allocation and no compaction pass.
        const UNIQUE_BITS: usize = 1024;
        let mut seen = [0u64; UNIQUE_BITS / 64];
        let mut all_unique = true;
        for &(k, _) in entries.iter() {
            if let Ok(bit) = usize::try_from(k) {
                if bit < UNIQUE_BITS {
                    let word = bit >> 6;
                    let mask = 1u64 << (bit & 63);
                    if seen[word] & mask != 0 {
                        all_unique = false;
                        break;
                    }
                    seen[word] |= mask;
                    continue;
                }
            }
            all_unique = false;
            break;
        }
        if all_unique {
            entries.sort_unstable_by_key(|&(k, _)| k);
            return entries.len();
        }
        // Fallback when duplicate keys or out-of-range keys are present:
        // stable sort keeps equal keys in insertion order so the last inserted
        // value sits last in its run.
        entries.sort_by_key(|&(k, _)| k);
        let mut write = 0usize;
        for read in 1..entries.len() {
            if entries[read].0 == entries[write].0 {
                entries[write].1 = entries[read].1;
            } else {
                write += 1;
                if write != read {
                    entries[write] = entries[read];
                }
            }
        }
        write + 1
    }

    #[inline]
    fn sort_and_dedup_first_wins_slice(entries: &mut [(i64, V)]) -> usize {
        if entries.len() <= 1 {
            return entries.len();
        }
        const UNIQUE_BITS: usize = 1024;
        let mut seen = [0u64; UNIQUE_BITS / 64];
        let mut all_unique = true;
        for &(k, _) in entries.iter() {
            if let Ok(bit) = usize::try_from(k) {
                if bit < UNIQUE_BITS {
                    let word = bit >> 6;
                    let mask = 1u64 << (bit & 63);
                    if seen[word] & mask != 0 {
                        all_unique = false;
                        break;
                    }
                    seen[word] |= mask;
                    continue;
                }
            }
            all_unique = false;
            break;
        }
        if all_unique {
            entries.sort_unstable_by_key(|&(k, _)| k);
            return entries.len();
        }
        // Stable sort places existing entries before equal-key incoming entries
        // and preserves the earliest incoming duplicate (`entry().or_insert()`).
        entries.sort_by_key(|&(k, _)| k);
        let mut write = 0usize;
        for read in 1..entries.len() {
            if entries[read].0 != entries[write].0 {
                write += 1;
                if write != read {
                    entries[write] = entries[read];
                }
            }
        }
        write + 1
    }

    /// Construct a `SlotMap` directly from a `Vec<(i64, V)>` built in arbitrary
    /// order, skipping sorting completely when `strictly_sorted` is true and
    /// otherwise sorting in-place with last-wins deduplication.
    #[inline]
    pub(crate) fn from_vec_last_wins(mut entries: Vec<(i64, V)>, strictly_sorted: bool) -> Self {
        if entries.is_empty() {
            return Self::default();
        }
        if !strictly_sorted {
            let new_len = Self::sort_and_dedup_last_wins_slice(&mut entries);
            entries.truncate(new_len);
        }
        Self {
            storage: SlotMapStorage::Heap(entries),
        }
    }

    /// Build a `SlotMap` from an iterator of `(key, value)` pairs in arbitrary
    /// order, reserving `capacity` upfront when spilling past
    /// [`INLINE_SLOT_MAP_CAP`]. Preserves exact `insert` semantics (ascending
    /// keys, last value wins on duplicate keys) in `O(L)` when already sorted
    /// and `O(L log L)` in-place when unsorted with distinct keys.
    #[inline]
    pub(crate) fn from_unsorted_with_capacity<I>(capacity: usize, iter: I) -> Self
    where
        I: IntoIterator<Item = (i64, V)>,
    {
        let iter = iter.into_iter();
        let cap = capacity.max(iter.size_hint().0);
        if cap > INLINE_SLOT_MAP_CAP {
            let mut entries = Vec::with_capacity(cap);
            let mut prev = i64::MIN;
            let mut strictly_sorted = true;
            for (i, (k, v)) in iter.enumerate() {
                if i > 0 && k <= prev {
                    strictly_sorted = false;
                }
                prev = k;
                entries.push((k, v));
            }
            return Self::from_vec_last_wins(entries, strictly_sorted);
        }
        let mut inline = [(0i64, V::EMPTY); INLINE_SLOT_MAP_CAP];
        let mut len = 0usize;
        let mut prev = i64::MIN;
        let mut strictly_sorted = true;
        let mut heap: Option<Vec<(i64, V)>> = None;
        for (i, (k, v)) in iter.enumerate() {
            if i > 0 && k <= prev {
                strictly_sorted = false;
            }
            prev = k;
            if let Some(vec) = heap.as_mut() {
                vec.push((k, v));
            } else if len < INLINE_SLOT_MAP_CAP {
                inline[len] = (k, v);
                len += 1;
            } else {
                let mut vec = Vec::with_capacity(INLINE_SLOT_MAP_CAP * 2);
                vec.extend_from_slice(&inline);
                vec.push((k, v));
                heap = Some(vec);
            }
        }
        if let Some(vec) = heap {
            return Self::from_vec_last_wins(vec, strictly_sorted);
        }
        if len == 0 {
            return Self::default();
        }
        if !strictly_sorted {
            len = Self::sort_and_dedup_last_wins_slice(&mut inline[..len]);
        }
        Self {
            storage: SlotMapStorage::Inline {
                len,
                entries: inline,
            },
        }
    }

    /// Insert any `(key, value)` pairs whose keys are not already present,
    /// preserving exact `entry(key).or_insert(value)` semantics (existing keys
    /// win over incoming keys; earlier incoming keys win over later duplicates)
    /// without `O(L^2)` `Vec::insert` shifts.
    pub(crate) fn extend_vacant_unsorted<I>(&mut self, iter: I)
    where
        I: IntoIterator<Item = (i64, V)>,
    {
        let mut iter = iter.into_iter();
        let Some(first) = iter.next() else {
            return;
        };
        let extra_hint = 1usize.saturating_add(iter.size_hint().0);
        let old_len = self.len();
        let mut strictly_sorted = true;
        let mut prev = self.as_slice().last().map(|&(k, _)| k);

        // Promote to Heap up front if the hinted total exceeds inline capacity.
        if old_len.saturating_add(extra_hint) > INLINE_SLOT_MAP_CAP {
            match &mut self.storage {
                SlotMapStorage::Empty => {
                    self.storage = SlotMapStorage::Heap(Vec::with_capacity(extra_hint));
                }
                SlotMapStorage::Inline { len, entries } => {
                    let mut vec = Vec::with_capacity(old_len.saturating_add(extra_hint));
                    vec.extend_from_slice(&entries[..*len]);
                    self.storage = SlotMapStorage::Heap(vec);
                }
                SlotMapStorage::Heap(vec) => {
                    vec.reserve(extra_hint);
                }
            }
        }

        for (k, v) in std::iter::once(first).chain(iter) {
            if let Some(p) = prev {
                if k <= p {
                    strictly_sorted = false;
                }
            }
            prev = Some(k);
            match &mut self.storage {
                SlotMapStorage::Empty => {
                    let mut entries = [(0i64, V::EMPTY); INLINE_SLOT_MAP_CAP];
                    entries[0] = (k, v);
                    self.storage = SlotMapStorage::Inline { len: 1, entries };
                }
                SlotMapStorage::Inline { len, entries } => {
                    if *len < INLINE_SLOT_MAP_CAP {
                        entries[*len] = (k, v);
                        *len += 1;
                    } else {
                        let mut vec = Vec::with_capacity(INLINE_SLOT_MAP_CAP * 2);
                        vec.extend_from_slice(entries);
                        vec.push((k, v));
                        self.storage = SlotMapStorage::Heap(vec);
                    }
                }
                SlotMapStorage::Heap(vec) => {
                    vec.push((k, v));
                }
            }
        }

        if !strictly_sorted {
            match &mut self.storage {
                SlotMapStorage::Empty => {}
                SlotMapStorage::Inline { len, entries } => {
                    *len = Self::sort_and_dedup_first_wins_slice(&mut entries[..*len]);
                }
                SlotMapStorage::Heap(vec) => {
                    let new_len = Self::sort_and_dedup_first_wins_slice(vec);
                    vec.truncate(new_len);
                }
            }
        }
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[(i64, V)] {
        match &self.storage {
            SlotMapStorage::Empty => &[],
            SlotMapStorage::Inline { len, entries } => &entries[..*len],
            SlotMapStorage::Heap(entries) => entries.as_slice(),
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [(i64, V)] {
        match &mut self.storage {
            SlotMapStorage::Empty => &mut [],
            SlotMapStorage::Inline { len, entries } => &mut entries[..*len],
            SlotMapStorage::Heap(entries) => entries.as_mut_slice(),
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.as_slice().len()
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.as_slice().is_empty()
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        match &mut self.storage {
            SlotMapStorage::Empty => {}
            SlotMapStorage::Inline { len, .. } => *len = 0,
            SlotMapStorage::Heap(entries) => entries.clear(),
        }
    }

    #[inline]
    fn insert_at(&mut self, index: usize, entry: (i64, V)) {
        match &mut self.storage {
            SlotMapStorage::Empty => {
                debug_assert_eq!(index, 0);
                let mut entries = [(0, V::EMPTY); INLINE_SLOT_MAP_CAP];
                entries[0] = entry;
                self.storage = SlotMapStorage::Inline { len: 1, entries };
            }
            SlotMapStorage::Inline { len, entries } => {
                if *len < INLINE_SLOT_MAP_CAP {
                    if index < *len {
                        entries.copy_within(index..*len, index + 1);
                    }
                    entries[index] = entry;
                    *len += 1;
                } else {
                    let mut heap = Vec::with_capacity(INLINE_SLOT_MAP_CAP * 2);
                    heap.extend_from_slice(&entries[..index]);
                    heap.push(entry);
                    heap.extend_from_slice(&entries[index..*len]);
                    self.storage = SlotMapStorage::Heap(heap);
                }
            }
            SlotMapStorage::Heap(entries) => {
                entries.insert(index, entry);
            }
        }
    }

    #[inline]
    pub(crate) fn insert(&mut self, key: i64, value: V) -> Option<V> {
        let slice = self.as_slice();
        if slice.last().is_none_or(|(last, _)| key > *last) {
            let index = slice.len();
            self.insert_at(index, (key, value));
            return None;
        }
        match slice.binary_search_by_key(&key, |(k, _)| *k) {
            Ok(idx) => Some(std::mem::replace(&mut self.as_mut_slice()[idx].1, value)),
            Err(idx) => {
                self.insert_at(idx, (key, value));
                None
            }
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn entry(&mut self, key: i64) -> SlotMapEntry<'_, V> {
        let slice = self.as_slice();
        if slice.last().is_none_or(|(last, _)| key > *last) {
            let index = slice.len();
            return SlotMapEntry::Vacant {
                map: self,
                index,
                key,
            };
        }
        match slice.binary_search_by_key(&key, |(k, _)| *k) {
            Ok(idx) => SlotMapEntry::Occupied(&mut self.as_mut_slice()[idx].1),
            Err(index) => SlotMapEntry::Vacant {
                map: self,
                index,
                key,
            },
        }
    }

    #[inline]
    pub(crate) fn get(&self, key: &i64) -> Option<&V> {
        self.as_slice()
            .binary_search_by_key(key, |(k, _)| *k)
            .ok()
            .map(|idx| &self.as_slice()[idx].1)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn get_mut(&mut self, key: &i64) -> Option<&mut V> {
        let idx = self
            .as_slice()
            .binary_search_by_key(key, |(k, _)| *k)
            .ok()?;
        Some(&mut self.as_mut_slice()[idx].1)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn remove(&mut self, key: &i64) -> Option<V> {
        let idx = self
            .as_slice()
            .binary_search_by_key(key, |(k, _)| *k)
            .ok()?;
        match &mut self.storage {
            SlotMapStorage::Empty => None,
            SlotMapStorage::Inline { len, entries } => {
                let value = entries[idx].1;
                entries.copy_within((idx + 1)..*len, idx);
                *len -= 1;
                Some(value)
            }
            SlotMapStorage::Heap(entries) => Some(entries.remove(idx).1),
        }
    }

    #[inline]
    pub(crate) fn contains_key(&self, key: &i64) -> bool {
        self.as_slice()
            .binary_search_by_key(key, |(k, _)| *k)
            .is_ok()
    }

    #[inline]
    pub(crate) fn iter(&self) -> impl DoubleEndedIterator<Item = (&i64, &V)> + ExactSizeIterator {
        self.as_slice().iter().map(|(k, v)| (k, v))
    }

    #[inline]
    pub(crate) fn keys(&self) -> impl DoubleEndedIterator<Item = &i64> + ExactSizeIterator {
        self.as_slice().iter().map(|(k, _)| k)
    }

    #[inline]
    pub(crate) fn values(&self) -> impl DoubleEndedIterator<Item = &V> + ExactSizeIterator {
        self.as_slice().iter().map(|(_, v)| v)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn values_mut(
        &mut self,
    ) -> impl DoubleEndedIterator<Item = &mut V> + ExactSizeIterator {
        self.as_mut_slice().iter_mut().map(|(_, v)| v)
    }

    #[cfg(test)]
    pub(crate) fn is_inline(&self) -> bool {
        !matches!(self.storage, SlotMapStorage::Heap(_))
    }
}

impl<V: SlotMapValue> std::ops::Index<&i64> for SlotMap<V> {
    type Output = V;

    #[inline]
    fn index(&self, key: &i64) -> &Self::Output {
        self.get(key).expect("no entry found for key")
    }
}

impl<V: SlotMapValue, const N: usize> From<[(i64, V); N]> for SlotMap<V> {
    fn from(items: [(i64, V); N]) -> Self {
        Self::from_unsorted_with_capacity(N, items)
    }
}

impl<V: SlotMapValue> FromIterator<(i64, V)> for SlotMap<V> {
    fn from_iter<T: IntoIterator<Item = (i64, V)>>(iter: T) -> Self {
        let iter = iter.into_iter();
        let hint = iter.size_hint().0;
        Self::from_unsorted_with_capacity(hint, iter)
    }
}

/// One rank's step inputs. The timing fields are read from the leader only;
/// they are present on every report so the type is the same on every rank.
///
/// 64-byte aligned so contiguous per-rank slots in `PlanBoard`'s fast banks
/// never false-share cache lines during concurrent TP4 arrivals.
#[repr(align(64))]
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct StepReport {
    /// The wave (or direct-request generation) every following launch belongs
    /// to. The board's rendezvous key is monotonic; this names the wave for
    /// the plan trace and a receipt.
    pub generation: u64,
    /// The step index inside the generation (diagnostic; the board key is the
    /// rendezvous).
    pub step: u64,
    pub lanes: SlotMap<LaneReport>,
    /// This rank's package verdict on a successor launch for the planned set.
    pub prefetch_allowed: bool,
    /// The graph this rank would prefetch, when allowed.
    pub prefetch_graph: Option<std::sync::Arc<str>>,
    /// The leader's chosen cover for this step.
    pub cover: SharedSlice<CoverGroup>,
    /// The arm a report that prices a prefill chooses for `arm_cohort`. A
    /// report that prices none is a decode step: this field is then the floor
    /// of the lanes' own arms — `Dense` when the cohort is wider than one or
    /// any lane is dense — and each lane's actual arm travels in
    /// [`LaneReport::arm`].
    pub arm: Option<SpecArm>,
    /// Why that arm was chosen. Carried so the planned admission trace names
    /// `probe-speculative`/`measured-dense` instead of collapsing every
    /// planned choice into `planned`.
    pub arm_reason: Option<crate::mtp_serve::ArmReason>,
    /// The cohort width `arm` was chosen for. A retirement at this boundary
    /// can change the width, so the arm is reused only at the same count.
    pub arm_cohort: Option<usize>,
    /// The measured dense/speculative table (leader only).
    pub costs: Option<std::sync::Arc<DenseFallbackPolicy>>,
    /// The measured whole-round cost per speculative graph (leader only). The
    /// speculative wave's graph and length choice reads this table, so it is a
    /// planned input, not a rank-local measurement.
    pub round_costs: Option<std::sync::Arc<crate::mtp_serve::RoundCosts>>,
    /// The one speculative round the leader will stage at this step, if any
    /// (leader only). The graph, width and lengths are decided once from the
    /// leader's live table; every rank executes the carried decision instead
    /// of re-deriving a rung from a rank-local copy.
    pub spec_round: Option<crate::mtp_serve::RoundPlan>,
    /// Leader-priced complete wide boundary, indexed by its ordered live slots.
    pub wide_round: Option<std::sync::Arc<crate::serve::CohortPlan>>,
    /// Leader's narrow-cohort historical decision, carrying the original
    /// full-live `RoundPlan` (including the partial mask's `None` rows). This
    /// is a leader-only report field; the plan carries it verbatim.
    pub legacy_round: Option<std::sync::Arc<crate::serve::LegacyRound>>,
    /// This rank's ordered decode-lane facts, one lane included. Every rank
    /// must report them at a boundary that can run a wide partition or a lone
    /// speculative round; the plan is only executable when all reports agree
    /// on order, generation, arm and ceiling.
    pub wide: Option<WideReport>,
    /// This report is the fallback round, not the boundary report. The world
    /// plan asks for it when a joiner can enter the decode set, a lane retires
    /// between the boundary report and the decode step, or the boundary report
    /// priced the wave's prefills. Every masked wave start is that last
    /// case, so it pays one extra board round before its first decode. The
    /// leader prices from the **actual** post-join/retire lanes and the plan
    /// carries exactly that round. A fallback round's own plan must not ask
    /// for another one.
    pub fallback_round: bool,
    /// Largest cohort this boot may mask (zero disables masking). All ranks
    /// report the boot limit, not a boolean derived from local occupancy:
    /// a peer may still be holding a lane the board is about to retire.
    pub mask_limit: usize,
    /// Already decoding rows with a published input, excluding joiners and
    /// completed lanes. Zero before wave-start prefill. Removing every world
    /// retirement from this count gives a lower bound, not a launch shape.
    pub ready_decode: usize,
    /// This report is the **wave-start** report submitted before the prefills
    /// it prices. No decode step runs from that report's own plan; the first
    /// decode step afterwards takes the world fallback round. A boundary
    /// report submitted after its joiners' prefills is false.
    pub prefill_priced: bool,
    /// The observed acceptance estimate (leader only).
    pub acceptance: Option<AcceptanceEstimate>,
    /// The pages this rank backs; the plan keeps the world minimum.
    pub backing_pages: Option<u64>,
    /// This rank's free pool pages after the boundary's ordinary growth
    /// (`None` without a page pool). The plan keeps the world minimum.
    pub free_pages: Option<usize>,
    /// This rank's wave-admission report, carried by the **step-0** report:
    /// the restore span it reserved for each physical request slot. Empty on
    /// every later step. The wave restore is therefore decided by the same
    /// ordered round every rank already enters, not by a second board a rank
    /// can reach in a different order.
    pub admission: AdmissionReport,
    /// Slots whose restore/init completion row this rank read back as not this
    /// request's since the previous step report. The rank kept running the
    /// ladders the current plan named but published nothing from the refused
    /// state; the plan retires the lanes on every rank at this boundary.
    pub restore_refused: BTreeSet<i64>,
    /// Slots whose snapshot checkpoint this rank refused since the previous
    /// step report. The plan suppresses the checkpoint on every rank, so no
    /// rank advertises an entry another rank cannot use.
    pub checkpoints_refused: BTreeSet<i64>,
    /// This rank's prefill state for every joining lane. A lane here is in
    /// this rank's joining set; a lane in `lanes` without an entry is
    /// decoding. The plan intersects the entries and turns them into the one
    /// turn list every rank launches.
    pub prefill: BTreeMap<i64, PrefillReport>,
    /// Online measured prefill and state-transfer rung wall medians (leader
    /// only; all zeros until the leader has observed real device launches).
    pub prefill_costs: PrefillRungCosts,
}

/// The one plan every rank executes for a step.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct StepPlan {
    pub generation: u64,
    pub step: u64,
    /// The world-agreed live slots, ascending.
    pub lanes: SharedSlice<i64>,
    /// Per-lane prefix start the ladder stages: the world minimum of the
    /// reserved spans for a lane the admission plan restores, or zero for a
    /// lane the world demoted to a full prefill.
    pub prefixes: SlotMap<usize>,
    /// Lanes that must end at this boundary, on every rank, with the reason
    /// the client's terminal frame follows.
    pub retire: BTreeMap<i64, RetireReason>,
    /// The successor launch every rank runs, if any.
    pub prefetch: Option<PrefetchPlan>,
    /// The cover every rank stages, in launch order.
    pub cover: SharedSlice<CoverGroup>,
    /// A typed refusal of this step's decision. Present on every rank's copy
    /// of the plan; the serving path fails the step with it before any launch.
    /// A plan with a failure carries no cover.
    pub failure: Option<StepFailure>,
    /// The arm every rank takes for `arm_cohort`. On a report that prices a
    /// prefill this is the arm those prefills run. On a decode step it is the
    /// floor of [`StepPlan::arms`] and never a lane's own launch.
    pub arm: Option<SpecArm>,
    /// The prefill arm each planned slot's state block was written with, when
    /// every rank reported the same arm for it. A mixed cohort is a supported
    /// shape. A lane can later demote to dense without changing which arm
    /// wrote its prefill checkpoint. A slot absent here has no world-agreed
    /// arm; a launch must not infer one from [`StepPlan::arm`].
    pub arms: SlotMap<SpecArm>,
    /// Why the world chose `arm`; the planned trace names this reason on every
    /// rank, so a receipt can tell a probe from a measured fallback.
    pub arm_reason: Option<crate::mtp_serve::ArmReason>,
    /// The cohort width `arm` was chosen for.
    pub arm_cohort: Option<usize>,
    /// The measured table every rank uses for the arm.
    pub costs: Option<std::sync::Arc<DenseFallbackPolicy>>,
    /// The measured round table every rank uses for the speculative graph and
    /// length choice.
    pub round_costs: Option<std::sync::Arc<crate::mtp_serve::RoundCosts>>,
    /// The one speculative round every rank stages at this step, decided by the
    /// leader and carried verbatim. On a lone-lane masked step `plan_step`
    /// admits it only when every rank's ordered lane facts name the same slot
    /// and sidecar generation and its ceiling fits the planned length; a
    /// disagreement is a typed `WideState`. `None` keeps the post-sync order
    /// (no rank stages a rung the plan did not name).
    pub spec_round: Option<crate::mtp_serve::RoundPlan>,
    /// The world-voted complete wide partition, carried verbatim and consumed
    /// by one decode step. `plan_step` drops it when any rank reports a
    /// different lane order, state generation, arm or legal ceiling, so every
    /// rank takes the same path.
    pub wide_round: Option<std::sync::Arc<crate::serve::CohortPlan>>,
    /// The world-voted narrow-cohort round, carried verbatim and executed in
    /// place with every live lane. Mutually exclusive with `wide_round`.
    pub legacy_round: Option<std::sync::Arc<crate::serve::LegacyRound>>,
    /// This boundary must take one fallback plan round before its decode
    /// step: a joiner may enter the live set, a lane retired or finished
    /// ([`LaneReport::finished`]), or the report priced the wave's prefills,
    /// so the boundary report's lane set is not the set
    /// the decode step will launch.
    /// The flag is a world plan fact (never a rank-local match), so every rank
    /// enters the fallback board round at the same ordinal and the leader
    /// prices the actual lanes. A steady boundary never sets it.
    pub fallback_round: bool,
    /// The agreed occupancy is inside the boot's mask limit or the opt-in
    /// measured-wide profile's explicit range. At two or more decode lanes
    /// this requires a carried partition; above every range the ordinary
    /// dense executor consumes the control's cover and prefetch.
    pub masked_decode: bool,
    /// The acceptance estimate every rank uses for the arm.
    pub acceptance: Option<AcceptanceEstimate>,
    /// The world minimum backing.
    pub backing_pages: Option<u64>,
    /// The world minimum of the reports' free pool pages after the boundary's
    /// ordinary growth; `None` when any rank has no page pool. Every rank's
    /// own count is at least this, so a lease of up to this many pages
    /// succeeds on every rank: the lone-lane successor pre-fund reads it
    /// instead of its own pool (#998).
    pub free_pages: Option<usize>,
    /// No rank in the world has a live lane at this boundary. A rank that has
    /// already drained keeps posting empty reports until this is true, so its
    /// peers never wait out the board timeout for a rank that left the wave.
    pub world_idle: bool,
    /// The wave-admission decision carried by the step-0 plan: the restore
    /// every rank executes, or the miss every rank runs. Empty on later steps.
    pub admission: AdmissionPlan,
    /// Slots every rank retires at this boundary because one rank's
    /// restore/init row was refused. `retire` names them with
    /// [`RetireReason::RestoreRefused`]; this set is the diagnostic ordering
    /// and is not read by the launch path.
    pub restore_refused: BTreeSet<i64>,
    /// Slots whose checkpoint every rank suppresses at this boundary. The
    /// union of every report: one rank's refused snapshot row removes the
    /// entry from the world's advertised set before a later restore can use
    /// it.
    pub checkpoints_refused: BTreeSet<i64>,
    /// The prefill work every rank executes this step, decided once from the
    /// reports. `None` when no rank is prefilling a joining lane; the no-join
    /// path then carries no extra decision and is byte-identical to #449's.
    pub work: Option<StepWork>,
}

/// A kind tag for one planned launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LaunchKind {
    Decode,
    Prefetch,
}

/// One gated launch the plan orders. `graph` is the package's name and `slots`
/// are the physical request rows the launch stages, so two ranks that execute
/// the same plan enter the launch gate with the same identity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PlannedLaunch {
    pub kind: LaunchKind,
    pub graph: String,
    pub slots: Vec<i64>,
}

impl StepPlan {
    /// Whether `slot` takes part in this step's launches.
    pub(crate) fn launches_lane(&self, slot: i64) -> bool {
        self.lanes.binary_search(&slot).is_ok()
    }

    /// Whether the world agreed to end `slot` at this boundary.
    pub(crate) fn retires(&self, slot: i64) -> bool {
        self.retire.contains_key(&slot)
    }

    /// Why the world ends `slot`, when it does.
    pub(crate) fn retire_reason(&self, slot: i64) -> Option<RetireReason> {
        self.retire.get(&slot).copied()
    }

    /// The prefix start every rank must use for `slot`.
    pub(crate) fn prefix(&self, slot: i64) -> Option<usize> {
        self.prefixes.get(&slot).copied()
    }

    /// The exact-width groups this step must launch, when the plan names a
    /// cover that partitions the live set. An empty result means the caller's
    /// policy decides (serial, per-lane and a wave with no live lanes).
    pub(crate) fn groups(&self) -> Vec<usize> {
        if self.cover.is_empty() {
            return Vec::new();
        }
        self.cover.iter().map(|group| group.width).collect()
    }

    /// The plan's cover as decode launches for the rows this step stages.
    ///
    /// `slots` are the physical rows the decode path stages, ascending. The
    /// plan's cover names the rows the plan was built for; a row it names but
    /// this step does not stage (a joining lane still prefilling, a lane the
    /// world retired at the boundary) is not launched, and its group keeps the
    /// captured width with fewer live rows — the padded shape the plan already
    /// ordered. This trims rows, never a width: while a plan exists, the local
    /// cover table is never consulted. A staged row the plan does not name, a
    /// duplicated row or a width narrower than its group is a
    /// [`CoverFailure`] the step fails with.
    ///
    /// `live` is the group's staged row count, so a padded launch keeps its
    /// captured width above its rows.
    pub(crate) fn cover_launches(
        &self,
        slots: &[i64],
    ) -> Result<Vec<crate::decode_cover::CoverLaunch>, CoverFailure> {
        let mut launches = Vec::with_capacity(self.cover.len());
        self.visit_cover_launches(slots, |launch| launches.push(launch))?;
        Ok(launches)
    }

    /// Zero-allocation counterpart to [`Self::cover_launches`] running the
    /// exact same cover validation and invoking `visit` for every live group.
    pub(crate) fn visit_cover_launches(
        &self,
        slots: &[i64],
        mut visit: impl FnMut(crate::decode_cover::CoverLaunch),
    ) -> Result<(), CoverFailure> {
        if self.cover.is_empty() {
            return Err(CoverFailure::NoCover);
        }
        let strictly_sorted = slots.windows(2).all(|pair| pair[0] < pair[1]);
        if strictly_sorted {
            // Fast path for steady single-group and multi-group waves: `slots`
            // is strictly ascending (hence duplicate-free), so contiguous slice
            // equality across `self.cover` proves non-empty groups, sufficient
            // width, global uniqueness, full membership, and exact order in one
            // pass without touching `SlotSet` or running a second scan.
            let mut pos = 0usize;
            let mut exact_cover = true;
            for group in self.cover.as_slice() {
                let g = group.slots.as_slice();
                if g.is_empty()
                    || group.width < g.len()
                    || slots.get(pos..pos.saturating_add(g.len())) != Some(g)
                {
                    exact_cover = false;
                    break;
                }
                pos += g.len();
            }
            if exact_cover && pos == slots.len() {
                for group in self.cover.as_slice() {
                    visit(crate::decode_cover::CoverLaunch {
                        width: group.width,
                        live: group.slots.len(),
                    });
                }
                return Ok(());
            }
            let mut planned = SlotSet::default();
            let mut match_pos = 0usize;
            let mut in_order = true;
            for (index, group) in self.cover.iter().enumerate() {
                if group.slots.is_empty() {
                    return Err(CoverFailure::EmptyGroup { index });
                }
                if group.width < group.slots.len() {
                    return Err(CoverFailure::WidthBelowRows {
                        index,
                        width: group.width,
                        rows: group.slots.len(),
                    });
                }
                let mut live = 0usize;
                for &slot in &group.slots {
                    if !planned.insert(slot) {
                        return Err(CoverFailure::DuplicateSlot { slot });
                    }
                    if in_order && slots.get(match_pos) == Some(&slot) {
                        match_pos += 1;
                        live += 1;
                    } else if slots.binary_search(&slot).is_ok() {
                        in_order = false;
                        live += 1;
                    }
                }
                if live > 0 {
                    visit(crate::decode_cover::CoverLaunch {
                        width: group.width,
                        live,
                    });
                }
            }
            for &slot in slots {
                if !planned.contains(slot) {
                    return Err(CoverFailure::UnplannedRow { slot });
                }
            }
            if !in_order || match_pos != slots.len() {
                return Err(CoverFailure::OutOfOrder);
            }
            return Ok(());
        }
        let staged: BTreeSet<i64> = slots.iter().copied().collect();
        let mut planned = SlotSet::default();
        let mut ordered = Vec::with_capacity(slots.len());
        for (index, group) in self.cover.iter().enumerate() {
            if group.slots.is_empty() {
                return Err(CoverFailure::EmptyGroup { index });
            }
            if group.width < group.slots.len() {
                return Err(CoverFailure::WidthBelowRows {
                    index,
                    width: group.width,
                    rows: group.slots.len(),
                });
            }
            let mut live = 0usize;
            for &slot in &group.slots {
                if !planned.insert(slot) {
                    return Err(CoverFailure::DuplicateSlot { slot });
                }
                if staged.contains(&slot) {
                    ordered.push(slot);
                    live += 1;
                }
            }
            if live > 0 {
                visit(crate::decode_cover::CoverLaunch {
                    width: group.width,
                    live,
                });
            }
        }
        for &slot in slots {
            if !planned.contains(slot) {
                return Err(CoverFailure::UnplannedRow { slot });
            }
        }
        if ordered.as_slice() != slots {
            return Err(CoverFailure::OutOfOrder);
        }
        Ok(())
    }

    /// The ordered gated launches of this step: every decode group, the
    /// successor prefetch, then one maintenance snapshot per checkpointed lane.
    ///
    /// The decode groups are the **dense projection** of the cover. A slot
    /// whose [`Self::arms`] entry is `Speculative` was *prefilled* by the
    /// publisher ladder; the step runs its own one-lane speculative group
    /// outside this list only while it is the step's only lane
    /// (`wave_runs_spec`, `docs/622` §3.2). In a mixed wave the whole cohort,
    /// that slot included, launches these dense graphs — its state block is the
    /// same `1 + slot · execution_rows` base either arm reads.
    ///
    /// `graph_for` resolves a captured width to the package's graph name; a
    /// width that resolves to `None` is omitted (the decode path refuses it by
    /// name on every rank, so no launch is planned for it).
    pub(crate) fn launches(
        &self,
        graph_for: impl Fn(usize) -> Option<String>,
    ) -> Vec<PlannedLaunch> {
        let mut launches = Vec::new();
        for group in &self.cover {
            if let Some(graph) = graph_for(group.width) {
                launches.push(PlannedLaunch {
                    kind: LaunchKind::Decode,
                    graph,
                    slots: group.slots.to_vec(),
                });
            }
        }
        if let Some(prefetch) = &self.prefetch {
            launches.push(PlannedLaunch {
                kind: LaunchKind::Prefetch,
                graph: prefetch.graph.to_string(),
                slots: prefetch.slots.to_vec(),
            });
        }
        launches
    }
}

/// Whether `lanes` has a leader-carried complete decision under this boot's
/// shipped mask cap.
///
/// Within the cap the leader always carries a complete partition (a whole-wave
/// dense group when no priced partition is feasible) so every rank demotes the
/// same sidecars and no rank re-prices.
fn in_carried_wide_range(mask_limit: usize, lanes: usize) -> bool {
    mask_limit != 0 && (1..=mask_limit).contains(&lanes)
}

/// Whether one rank's reported wide-lane facts admit the carried partition.
///
/// The report is the world vote: the rank's ordered live slots, each lane's
/// sidecar generation/presence, whether it is structurally width one, and the
/// legal ceiling. A partition is executable only when every rank lists the
/// same order and identity and every planned speculative length fits that
/// rank's ceiling; otherwise one rank would find `matches` false and take the
/// old cohort path while its peers launched the wide groups.
fn wide_report_admits_partition(wide: &crate::serve::CohortPlan, report: &StepReport) -> bool {
    let Some(vote) = report.wide.as_ref() else {
        return false;
    };
    if vote.lanes.len() != wide.lanes.len() {
        return false;
    }
    for (planned, fact) in wide.lanes.iter().zip(&vote.lanes) {
        if planned.slot != fact.slot
            || planned.generation != fact.generation
            || planned.speculable != fact.speculable
        {
            return false;
        }
    }
    for group in &wide.groups {
        let Some(plan) = group.spec.as_ref() else {
            continue;
        };
        for (row, &position) in group.lanes.iter().enumerate() {
            let Some(fact) = vote.lanes.get(position) else {
                return false;
            };
            let Some(length) = plan.lengths.get(row).copied().flatten() else {
                return false;
            };
            if length == 0
                || length > fact.ceiling
                || (fact.width_one && group.kind != crate::serve::CohortKind::WidthOne)
                || (group.kind == crate::serve::CohortKind::WidthOne && length != 1)
            {
                return false;
            }
        }
    }
    true
}

/// Validate the leader-invariant fields of a lone-lane speculative round once
/// across all ranks, then verify every rank's ordered lane facts. Returns `Ok(())`
/// when admitted or `Err(rank)` naming the first rejecting rank.
fn spec_round_admits_all(
    round: &crate::mtp_serve::RoundPlan,
    leader_wide: &WideReport,
    slot: i64,
    reports: &[StepReport],
) -> Result<(), usize> {
    if leader_wide.lanes.len() != 1 {
        return Err(0);
    }
    let planned = &leader_wide.lanes[0];
    if planned.slot != slot || !planned.speculable {
        return Err(0);
    }
    if round.lengths.len() != 1 || round.submitted.as_slice() != [0usize] {
        return Err(0);
    }
    let Some(length) = round.lengths[0] else {
        return Err(0);
    };
    if length == 0 {
        return Err(0);
    }
    if round.named.graph.width == 1 && length != 1 {
        return Err(0);
    }
    if !(round.named.device_prefix || round.total_rows <= round.named.graph.packed) {
        return Err(0);
    }
    for (rank, report) in reports.iter().enumerate() {
        let Some(vote) = report.wide.as_ref() else {
            return Err(rank);
        };
        if vote.lanes.len() != 1 {
            return Err(rank);
        }
        let fact = &vote.lanes[0];
        if fact.slot != slot
            || fact.generation != planned.generation
            || !fact.speculable
            || length > fact.ceiling
            || (fact.width_one && round.named.graph.width != 1)
        {
            return Err(rank);
        }
    }
    Ok(())
}

/// Validate the leader-invariant fields of a legacy narrow-cohort round once
/// across all ranks, then verify every rank's ordered lane facts. Returns `Ok(())`
/// when admitted or `Err(rank)` naming the first rejecting rank.
fn legacy_round_admits_all(
    round: &crate::serve::LegacyRound,
    leader_wide: &WideReport,
    reports: &[StepReport],
) -> Result<(), usize> {
    let lane_count = round.lanes.len();
    if leader_wide.lanes.len() != lane_count {
        return Err(0);
    }
    for (planned, leader) in round.lanes.iter().zip(&leader_wide.lanes) {
        if planned.slot != leader.slot
            || planned.generation != leader.generation
            || planned.speculable != leader.speculable
        {
            return Err(0);
        }
    }
    let Some(plan) = round.plan.as_ref() else {
        if round.kind != crate::serve::LegacyKind::Dense {
            return Err(0);
        }
        for (rank, report) in reports.iter().enumerate() {
            let Some(vote) = report.wide.as_ref() else {
                return Err(rank);
            };
            if vote.lanes.len() != lane_count {
                return Err(rank);
            }
            for (planned, fact) in round.lanes.iter().zip(&vote.lanes) {
                if planned.slot != fact.slot
                    || planned.generation != fact.generation
                    || planned.speculable != fact.speculable
                {
                    return Err(rank);
                }
            }
        }
        return Ok(());
    };
    if plan.lengths.len() != lane_count || plan.submitted.is_empty() {
        return Err(0);
    }
    let kind_ok = match round.kind {
        crate::serve::LegacyKind::Dense => false,
        crate::serve::LegacyKind::WidthOne => plan.named.graph.width == 1,
        crate::serve::LegacyKind::Packed => plan.named.graph.width > 1,
    };
    if !kind_ok || plan.submitted.len() > plan.named.graph.batch {
        return Err(0);
    }
    let mut seen_mask = 0u128;
    let mut seen_overflow = (lane_count > 128).then(|| vec![false; lane_count]);
    for &row in &plan.submitted {
        if row >= lane_count {
            return Err(0);
        }
        let already = if let Some(seen) = seen_overflow.as_mut() {
            let prev = seen[row];
            seen[row] = true;
            prev
        } else {
            let bit = 1u128 << row;
            let prev = seen_mask & bit != 0;
            seen_mask |= bit;
            prev
        };
        if already {
            return Err(0);
        }
    }
    let mut total = 0usize;
    let width_one_graph = plan.named.graph.width == 1;
    for (row, length) in plan.lengths.iter().enumerate() {
        let is_seen = if let Some(seen) = seen_overflow.as_ref() {
            seen[row]
        } else {
            seen_mask & (1u128 << row) != 0
        };
        let Some(length) = *length else {
            if is_seen {
                return Err(0);
            }
            continue;
        };
        if !is_seen || length == 0 || (width_one_graph && length != 1) {
            return Err(0);
        }
        total = match total.checked_add(length) {
            Some(total) => total,
            None => return Err(0),
        };
    }
    if total != plan.total_rows || !(plan.named.device_prefix || total <= plan.named.graph.packed) {
        return Err(0);
    }
    for (rank, report) in reports.iter().enumerate() {
        let Some(vote) = report.wide.as_ref() else {
            return Err(rank);
        };
        if vote.lanes.len() != lane_count {
            return Err(rank);
        }
        for (planned, fact) in round.lanes.iter().zip(&vote.lanes) {
            if planned.slot != fact.slot
                || planned.generation != fact.generation
                || planned.speculable != fact.speculable
            {
                return Err(rank);
            }
        }
        if round.kind != crate::serve::LegacyKind::WidthOne {
            for &row in &plan.submitted {
                if vote.lanes[row].width_one {
                    return Err(rank);
                }
            }
        }
        for (row, length) in plan.lengths.iter().enumerate() {
            let Some(length) = *length else {
                continue;
            };
            if length > vote.lanes[row].ceiling || (!width_one_graph && !vote.lanes[row].speculable)
            {
                return Err(rank);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "launch_plan_spec_tests.rs"]
mod spec_tests;

#[cfg(test)]
#[path = "launch_plan_slice_tests.rs"]
mod slice_tests;

#[cfg(test)]
#[path = "launch_plan_host_return_tests.rs"]
mod host_return_tests;

#[cfg(test)]
#[path = "launch_plan_retire_tests.rs"]
mod retire_tests;

#[cfg(test)]
#[rustfmt::skip]
mod tests;

#[cfg(test)]
#[path = "launch_plan_admission_vote_probe.rs"]
mod admission_vote_probe;
