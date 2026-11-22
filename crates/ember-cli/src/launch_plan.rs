//! One launch plan per step, decided once and executed by every rank.
//!
//! Ember's four ranks used to run the serving logic for themselves: each one
//! chose whether to snapshot, prefetch, restore a prefix or take the
//! speculative arm from its *own* cache/page/measurement state, so the ranks
//! stayed in step only while those states happened to be identical. gave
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
//!   [`RetireReason::Lost`], so the ranks that still hold it answer with the
//!   typed frame and finish it at the same boundary instead of launching a
//!   shape their peers can no longer pair. A pool shortage reported by any
//!   rank is the same world retirement with [`RetireReason::PoolExhausted`]:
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
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::mtp_serve::{AcceptanceEstimate, DenseFallbackPolicy, SpecArm};

/// The generation of a direct client that carries no wave tag. The same value
/// [`crate::serve`] uses for an untagged dispatch.
pub(crate) const UNTAGGED_GENERATION: u64 = u64::MAX;

/// The fixed identity of the opt-in measured-wide profile a rank loaded.
///
/// The width bitset is the profile's **complete-decision range** (`8..=32`
/// only where the file priced that exact width), never the profile's declared
/// maximum. A width outside the bitset keeps the stock ordinary dense path, so
/// a sparse profile never forces an unpriced wave through a dense wrapper with
/// mask-wide admission. The digest is fixed-size: a step report copies 32
/// bytes and allocates no string.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WideProfileTag {
    pub widths: u64,
    pub digest: [u8; 32],
}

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
    /// The speculative state a joining lane's staged ladder will restore.
    /// Empty for a dense ladder and for a lane whose MTP ladder has already
    /// completed. This is the draft-head state block, the Engram rows and the
    /// absolute positions the restored prefix hands the round; every rank must
    /// stage the same values or the world runs the miss, exactly as it does for
    /// a differing prefix length.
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
    /// Absolute prompt positions `[start, end` the next rung stages, taken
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
pub(crate) fn plan_admission(reports: &[AdmissionReport]) -> AdmissionPlan {
    let mut restore = BTreeMap::new();
    let keys: BTreeSet<LaneKey> = reports
        .iter()
        .flat_map(|report| {
            report
                .hits
                .keys()
                .copied()
                .chain(report.mtp.keys().copied())
        })
        .collect();
    for key in keys {
        let prefix: Vec<Option<usize>> = reports
            .iter()
            .map(|report| {
                report
                    .hits
                    .get(&key)
                    .copied()
                    .flatten()
                    .filter(|len| *len > 0)
            })
            .collect();
        let mtp: Vec<Option<MtpState>> = reports
            .iter()
            .map(|report| report.mtp.get(&key).copied().flatten())
            .collect();
        // Every rank must report the same span **and** the same MTP state. A
        // differing state block, Engram row count or position window is a
        // different restore, even when the token count agrees; the miss is the
        // one shape every rank can execute.
        let agreed = prefix.iter().all(|value| *value == prefix[0])
            && mtp.iter().all(|value| *value == mtp[0]);
        let decision = agreed.then_some(prefix[0]).flatten();
        restore.insert(key, decision);
    }
    AdmissionPlan { restore }
}

/// One rank's view of one live lane at the next step boundary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LaneReport {
    /// The lane takes part in this step on this rank.
    pub live: bool,
    /// A client event this rank observed makes the lane end at this boundary.
    pub retire: bool,
    /// This rank lost the lane locally (a lane-local failure). The world must
    /// retire it on every rank; the survivors answer with the typed
    /// [`RetireReason::Lost`] frame instead of a truncated success.
    pub lost: bool,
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
}

impl LaneReport {
    /// A lane this rank holds, takes part in the step, and can prefetch.
    #[cfg(test)]
    pub(crate) fn live(_slot: i64, prefix_len: usize) -> Self {
        Self {
            live: true,
            retire: false,
            lost: false,
            pool_exhausted: false,
            prefix_len,
            prefetch: false,
            arm: None,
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
    /// This lane is structurally width one (grammar, host stop, retry pin).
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
    /// The client is gone (a disconnect or a front cancel). There is no one to
    /// answer, so the lane finalizes without a frame.
    Client,
    /// One rank lost the lane (a lane-local failure or a lane that stopped
    /// being named). Every rank ends it; the ranks that still hold it answer
    /// the client with the typed `lane_retired` frame, so a world never
    /// publishes a truncated success for a lane another rank failed.
    Lost,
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

/// One covered decode launch: the lane slots it stages and the captured width
/// its graph bakes. A padded launch stages a dead tail, so `width` can exceed
/// `slots.len()`; an exact-width group has `width == slots.len()`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CoverGroup {
    pub slots: Vec<i64>,
    pub width: usize,
}

/// The policy class a joining lane's next prefill turn is priced under.
///
/// The order is the launch order: a resident-prefix hit is served before a
/// cold lane, and a cold lane before a giant that would otherwise hold the
/// machine for tens of seconds. The thresholds are policy, not measurements;
/// they are the ones in the design:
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
/// A prefill turn never buys a decode stall above this bound.
pub(crate) const PREFILL_MAX_STALL_US: u64 = 200_000;
/// Every fourth boundary reserves one launch for a waiting giant.
pub(crate) const GIANT_TURN_EVERY: u64 = 4;
/// Rungs after the next one a report carries, so the plan can order a
/// joiner's consecutive rungs in one boundary. The stall a boundary plans is
/// at most `PREFILL_TBT_TARGET_US` (150 ms; the clamp's `PREFILL_MAX_STALL_US`
/// is above it) and no launch is priced under 36 ms, so at most four launches
/// fit: the next rung and three more. A longer lookahead could not be spent;
/// under a cheaper price table this one would only shorten the slice.
pub(crate) const PREFILL_AHEAD_RUNGS: usize = 3;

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
    /// are part of the window every rank must agree on. An MTP ladder reports
    /// none and keeps one rung per boundary.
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
/// byte-identical to the.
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
    /// The class every joining lane was priced under (diagnostic and the next
    /// plan's order).
    pub classes: BTreeMap<i64, LaneClass>,
    /// The budget the turns were chosen under.
    pub budget: WorkBudget,
    /// Decode steps the serving loop runs after this plan's `prefill` turns and
    /// before the next boundary. `1` is the pre-change sequence (one rung, one
    /// step); the opt-in `EMBER_ADMISSION_DECODE_SHARE` raises it so the
    /// decoding lanes get their share of the rung's wall time
    /// ([`crate::decode_share::steps_for_rung`]). Every rank executes the same
    /// plan, so every rank runs the same count. The drained path also carries
    /// one; no decode step runs there because no lane is live. A boundary
    /// whose only decoding lane is world-agreed speculative carries one too:
    /// the round's graph and length come from the leader-only width controller,
    /// so a later stretch step could not be world-planned (`plan_work`).
    pub decode_steps: u64,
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
    pub graph: String,
    pub slots: Vec<i64>,
}

/// One rank's step inputs. The timing fields are read from the leader only;
/// they are present on every report so the type is the same on every rank.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct StepReport {
    /// The wave (or direct-request generation) every following launch belongs
    /// to. The board's rendezvous key is monotonic; this names the wave for
    /// the plan trace and a receipt.
    pub generation: u64,
    /// The step index inside the generation (diagnostic; the board key is the
    /// rendezvous).
    pub step: u64,
    pub lanes: BTreeMap<i64, LaneReport>,
    /// This rank's package verdict on a successor launch for the planned set.
    pub prefetch_allowed: bool,
    /// The graph this rank would prefetch, when allowed.
    pub prefetch_graph: Option<String>,
    /// The leader's chosen cover for this step.
    pub cover: Vec<CoverGroup>,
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
    pub costs: Option<DenseFallbackPolicy>,
    /// The measured whole-round cost per speculative graph (leader only). The
    /// speculative wave's graph and length choice reads this table, so it is a
    /// planned input, not a rank-local measurement.
    pub round_costs: Option<crate::mtp_serve::RoundCosts>,
    /// The one speculative round the leader will stage at this step, if any
    /// (leader only). The graph, width and lengths are decided once from the
    /// leader's live table; every rank executes the carried decision instead
    /// of re-deriving a rung from a rank-local copy.
    pub spec_round: Option<crate::mtp_serve::RoundPlan>,
    /// Leader-priced complete wide boundary, indexed by its ordered live slots.
    pub wide_round: Option<std::sync::Arc<crate::serve::CohortPlan>>,
    /// Leader's `< 8`-lane historical decision, carrying the original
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
    /// The opt-in measured-wide profile every rank loaded, when this boot
    /// enabled one. `widths` is the set of exact priced lane counts that take
    /// the leader's complete decision; every other width keeps the stock
    /// dense/mask rule. A world whose ranks loaded different files or width
    /// sets cannot agree a template price, and the plan refuses the step
    /// before a launch.
    pub wide_profile: Option<WideProfileTag>,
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
}

/// The one plan every rank executes for a step.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct StepPlan {
    pub generation: u64,
    pub step: u64,
    /// The world-agreed live slots, ascending.
    pub lanes: Vec<i64>,
    /// Per-lane prefix start the ladder stages: the world minimum of the
    /// reserved spans for a lane the admission plan restores, or zero for a
    /// lane the world demoted to a full prefill.
    pub prefixes: BTreeMap<i64, usize>,
    /// Lanes that must end at this boundary, on every rank, with the reason
    /// the client's terminal frame follows.
    pub retire: BTreeMap<i64, RetireReason>,
    /// The successor launch every rank runs, if any.
    pub prefetch: Option<PrefetchPlan>,
    /// The cover every rank stages, in launch order.
    pub cover: Vec<CoverGroup>,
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
    pub arms: BTreeMap<i64, SpecArm>,
    /// Why the world chose `arm`; the planned trace names this reason on every
    /// rank, so a receipt can tell a probe from a measured fallback.
    pub arm_reason: Option<crate::mtp_serve::ArmReason>,
    /// The cohort width `arm` was chosen for.
    pub arm_cohort: Option<usize>,
    /// The measured table every rank uses for the arm.
    pub costs: Option<DenseFallbackPolicy>,
    /// The measured round table every rank uses for the speculative graph and
    /// length choice.
    pub round_costs: Option<crate::mtp_serve::RoundCosts>,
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
    /// The world-voted `< 8`-lane historical round, carried verbatim and
    /// executed in place with every live lane. `None` on a `>= 8` wide
    /// boundary.
    pub legacy_round: Option<std::sync::Arc<crate::serve::LegacyRound>>,
    /// This boundary must take one fallback plan round before its decode
    /// step: a joiner may enter the live set, a lane retired, the report priced
    /// the wave's prefills, or a stretch step follows, so the boundary
    /// report's lane set is not the set the decode step will launch.
    /// The flag is a world plan fact (never a rank-local match), so every rank
    /// enters the fallback board round at the same ordinal and the leader
    /// prices the actual lanes. A steady boundary never sets it.
    pub fallback_round: bool,
    /// The agreed occupancy is inside the boot's mask limit or the opt-in
    /// measured-wide profile's explicit range. At two or more decode lanes
    /// this requires a carried partition; above every range the ordinary
    /// dense executor consumes the control's cover and prefetch.
    pub masked_decode: bool,
    /// Decode steps the boundary plan runs after its prefill turns
    /// ([`StepWork::decode_steps`], `1` when no work). A stretch boundary's
    /// later steps take one fallback plan round each; the step ordinal is the
    /// common plan fact, never a rank-local live-set sample.
    pub stretch_steps: u64,
    /// The acceptance estimate every rank uses for the arm.
    pub acceptance: Option<AcceptanceEstimate>,
    /// The world minimum backing.
    pub backing_pages: Option<u64>,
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
    /// path then carries no extra decision and is byte-identical to the.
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
        if self.cover.is_empty() {
            return Err(CoverFailure::NoCover);
        }
        let staged: BTreeSet<i64> = slots.iter().copied().collect();
        let mut planned = BTreeSet::new();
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
            for &slot in &group.slots {
                if !planned.insert(slot) {
                    return Err(CoverFailure::DuplicateSlot { slot });
                }
                if staged.contains(&slot) {
                    ordered.push(slot);
                }
            }
        }
        for &slot in slots {
            if !planned.contains(&slot) {
                return Err(CoverFailure::UnplannedRow { slot });
            }
        }
        if ordered.as_slice() != slots {
            return Err(CoverFailure::OutOfOrder);
        }
        Ok(self
            .cover
            .iter()
            .filter_map(|group| {
                let live = group
                    .slots
                    .iter()
                    .filter(|slot| staged.contains(slot))
                    .count();
                (live > 0).then_some(crate::decode_cover::CoverLaunch {
                    width: group.width,
                    live,
                })
            })
            .collect())
    }

    /// The ordered gated launches of this step: every decode group, the
    /// successor prefetch, then one maintenance snapshot per checkpointed lane.
    ///
    /// The decode groups are the **dense projection** of the cover. A slot
    /// whose [`Self::arms`] entry is `Speculative` was *prefilled* by the
    /// publisher ladder; the step runs its own one-lane speculative group
    /// outside this list only while it is the step's only lane
    /// . In a mixed wave the whole cohort,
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
                    slots: group.slots.clone(),
                });
            }
        }
        if let Some(prefetch) = &self.prefetch {
            launches.push(PlannedLaunch {
                kind: LaunchKind::Prefetch,
                graph: prefetch.graph.clone(),
                slots: prefetch.slots.clone(),
            });
        }
        launches
    }
}

/// Whether `lanes` has a leader-carried complete decision under this boot's
/// shipped mask cap or the opt-in measured-wide profile.
///
/// The two ranges are deliberately separate. `mask_limit` is the historical
/// one-to-four legacy mask; a profile may not widen it. The profile range is
/// exactly its explicit width bitset: an unpriced width keeps the stock
/// ordinary dense path (including the shipped admission rule) and never
/// receives a dense wrapper. Within a priced width the leader always carries a
/// complete partition (a whole-wave dense group when no measured template is
/// feasible) so every rank demotes the same sidecars and no rank re-prices.
fn in_carried_wide_range(mask_limit: usize, profile: Option<WideProfileTag>, lanes: usize) -> bool {
    (mask_limit != 0 && lanes >= 1 && lanes <= mask_limit)
        || profile.is_some_and(|tag| lanes < 64 && tag.widths & (1u64 << lanes) != 0)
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

/// Whether one rank's reported lone-lane facts admit the leader's carried
/// one-lane round.
///
/// A lone decode lane has no wide partition and no legacy round, but its
/// speculative round is still a launch shape: the graph and per-lane length
/// are the leader's, and every rank must list the same slot and sidecar
/// generation with a ceiling that fits the planned length. A follower whose
/// own lane state cannot stage that round would otherwise launch it and read
/// its own budget/context failure after the packed frame was staged; a
/// disagreement is `WideState` before any launch instead.
fn spec_round_admits(
    round: &crate::mtp_serve::RoundPlan,
    leader_wide: &WideReport,
    slot: i64,
    report: &StepReport,
) -> bool {
    let Some(vote) = report.wide.as_ref() else {
        return false;
    };
    if vote.lanes.len() != 1 || leader_wide.lanes.len() != 1 {
        return false;
    }
    let fact = &vote.lanes[0];
    let planned = &leader_wide.lanes[0];
    if fact.slot != slot
        || planned.slot != slot
        || fact.generation != planned.generation
        || !fact.speculable
        || !planned.speculable
    {
        return false;
    }
    if round.lengths.len() != 1 || round.submitted.as_slice() != [0usize] {
        return false;
    }
    let Some(length) = round.lengths[0] else {
        return false;
    };
    if length == 0 || length > fact.ceiling {
        return false;
    }
    if fact.width_one && round.named.graph.width != 1 {
        return false;
    }
    if round.named.graph.width == 1 && length != 1 {
        return false;
    }
    round.named.device_prefix || round.total_rows <= round.named.graph.packed
}

/// Whether one rank's reported wide-lane facts admit the leader's `< 8`-lane
/// legacy round.
///
/// The historical round is full-live: `plan.lengths` has one entry per lane in
/// admission order, `None` outside the reference's partial packed mask. Every
/// rank must name the same ordered identity and enough ceiling for every row
/// the leader submitted; the unsubmitted rows are the reference's own idle
/// lanes, not a residual launch or a plan error.
fn legacy_round_admits(
    round: &crate::serve::LegacyRound,
    leader_wide: &WideReport,
    report: &StepReport,
) -> bool {
    let Some(vote) = report.wide.as_ref() else {
        return false;
    };
    if vote.lanes.len() != round.lanes.len() || leader_wide.lanes.len() != round.lanes.len() {
        return false;
    }
    for ((planned, leader), fact) in round.lanes.iter().zip(&leader_wide.lanes).zip(&vote.lanes) {
        if planned.slot != leader.slot
            || planned.generation != leader.generation
            || planned.speculable != leader.speculable
            || planned.slot != fact.slot
            || planned.generation != fact.generation
            || planned.speculable != fact.speculable
        {
            return false;
        }
    }
    let Some(plan) = round.plan.as_ref() else {
        return round.kind == crate::serve::LegacyKind::Dense;
    };
    if plan.lengths.len() != round.lanes.len() || plan.submitted.is_empty() {
        return false;
    }
    let mut seen = vec![false; round.lanes.len()];
    for &row in &plan.submitted {
        if row >= round.lanes.len() || seen[row] {
            return false;
        }
        if round.kind != crate::serve::LegacyKind::WidthOne && vote.lanes[row].width_one {
            return false;
        }
        seen[row] = true;
    }
    let mut total = 0usize;
    for (row, length) in plan.lengths.iter().enumerate() {
        let Some(length) = *length else {
            if seen[row] {
                return false;
            }
            continue;
        };
        if !seen[row] || length == 0 || length > vote.lanes[row].ceiling {
            return false;
        }
        if plan.named.graph.width == 1 {
            if length != 1 {
                return false;
            }
        } else if !vote.lanes[row].speculable {
            return false;
        }
        total = match total.checked_add(length) {
            Some(total) => total,
            None => return false,
        };
    }
    if total != plan.total_rows || plan.submitted.len() > plan.named.graph.batch {
        return false;
    }
    let kind_ok = match round.kind {
        crate::serve::LegacyKind::Dense => false,
        crate::serve::LegacyKind::WidthOne => plan.named.graph.width == 1,
        crate::serve::LegacyKind::Packed => plan.named.graph.width > 1,
    };
    kind_ok && (plan.named.device_prefix || total <= plan.named.graph.packed)
}

/// Decide one step's plan from every rank's report.
///
/// Reports are in rank order; index 0 is the leader for every timing-derived
/// input. The lane rules are order-independent, so this function is also the
/// single-rank planner with a one-element slice.
pub(crate) fn plan_step(reports: &[StepReport]) -> StepPlan {
    let Some(leader) = reports.first() else {
        return StepPlan::default();
    };
    let mut every_slot = BTreeSet::new();
    for report in reports {
        every_slot.extend(report.lanes.keys().copied());
    }
    // A state-transfer refusal and a checkpoint refusal are world facts at
    // this boundary even when the reporting rank no longer names the lane as
    // live: the lane must retire (or lose its checkpoint) on every rank.
    let restore_refused: BTreeSet<i64> = reports
        .iter()
        .flat_map(|report| report.restore_refused.iter().copied())
        .collect();
    let checkpoints_refused: BTreeSet<i64> = reports
        .iter()
        .flat_map(|report| report.checkpoints_refused.iter().copied())
        .collect();
    let mut lanes = Vec::new();
    let mut retire: BTreeMap<i64, RetireReason> = BTreeMap::new();
    let note_retire =
        |slot: i64, reason: RetireReason, retire: &mut BTreeMap<i64, RetireReason>| {
            match (retire.get(&slot).copied(), reason) {
                // A lane one rank lost is never a quiet client retirement: the
                // survivors must answer with a typed frame.
                (Some(RetireReason::Lost), _) => {}
                (_, reason) => {
                    retire.insert(slot, reason);
                }
            }
        };
    for slot in every_slot {
        // A restore the world cannot use ends the lane before any rank stages
        // the suffix. The refusal is reported at this boundary, so every rank
        // applies the same retirement in the same launch stream.
        if restore_refused.contains(&slot) {
            note_retire(slot, RetireReason::RestoreRefused, &mut retire);
            continue;
        }
        let common = reports
            .iter()
            .map(|report| report.lanes.get(&slot))
            .collect::<Option<Vec<_>>>();
        let Some(reports_for_lane) = common else {
            // One rank does not name the lane: the ranks that do must retire
            // it at this boundary, never launch a shape a peer cannot pair.
            note_retire(slot, RetireReason::Lost, &mut retire);
            continue;
        };
        if reports_for_lane.iter().any(|lane| lane.lost || !lane.live) {
            note_retire(slot, RetireReason::Lost, &mut retire);
            continue;
        }
        // A pool shortage is a world fact: the page id must be backed on every
        // rank, so one rank that cannot fund the next page ends the lane
        // everywhere. It ranks above a client event because the client is still
        // there to receive the typed length.
        if reports_for_lane.iter().any(|lane| lane.pool_exhausted) {
            note_retire(slot, RetireReason::PoolExhausted, &mut retire);
            continue;
        }
        if reports_for_lane.iter().any(|lane| lane.retire) {
            note_retire(slot, RetireReason::Client, &mut retire);
            continue;
        }
        lanes.push(slot);
    }
    // A refused slot need not be in every report's live set (the reporting
    // rank may have stopped the ladder and another may have drained it): name
    // it in the retirement map regardless, so every rank finishes the lane.
    for &slot in &restore_refused {
        note_retire(slot, RetireReason::RestoreRefused, &mut retire);
    }
    lanes.sort_unstable();
    // A lane that is prefilling on only some ranks is one rank's ladder
    // already complete (or absent) while its peers still stage rungs. The
    // world cannot launch a turn for a row one rank does not launch, and
    // skipping it locally would leave the peers at the gate. The design's
    // remedy is the same as a lane one rank lost: retire it on every rank.
    let mut partial = Vec::new();
    lanes.retain(|slot| {
        let held = reports
            .iter()
            .any(|report| report.prefill.get(slot).is_some_and(|prefill| prefill.held));
        let prefilling = reports
            .iter()
            .filter(|report| report.prefill.contains_key(slot))
            .count();
        if held || prefilling == 0 || prefilling == reports.len() {
            true
        } else {
            partial.push(*slot);
            false
        }
    });
    for slot in partial {
        // A client event already recorded is not overwritten: there is no one
        // to answer, so the frame rule is the client's.
        retire.entry(slot).or_insert(RetireReason::Lost);
    }
    let world_idle = reports.iter().all(|report| report.lanes.is_empty());

    // The wave admission decision travels in the same plan, and it decides the
    // prefix the plan may name. Only the step-0 report carries a non-empty
    // admission; every later round decides an empty admission and leaves the
    // restore map untouched.
    let admission = plan_admission(
        &reports
            .iter()
            .map(|report| report.admission.clone())
            .collect::<Vec<_>>(),
    );

    // The plan's prefix is the span that will actually run, not the span this
    // rank reserved. A world miss demotes the lane to token zero on every rank
    // (`apply_wave_restore`) before its ladder is staged; naming the
    // pre-demotion minimum here made the plan keep a non-zero prefix the
    // demoted ladder could not start from, and `prefill_stage_ladder` failed
    // the wave. The demotion is a property of the plan, so it is applied here:
    // a rank that reserved a different non-zero span still runs the miss the
    // admission decision ordered.
    let mut prefixes = BTreeMap::new();
    for &slot in &lanes {
        let reserved = reports
            .iter()
            .filter_map(|report| report.lanes.get(&slot))
            .map(|lane| lane.prefix_len)
            .min()
            .unwrap_or(0);
        let key = LaneKey::new(leader.generation, slot as usize);
        let prefix = match admission.restore(key) {
            // Every rank reserved this span: the ladder starts from it.
            Some(Some(_)) => reserved,
            // The world demotes the lane: the plan must say zero, so every
            // rank stages the miss from token zero.
            Some(None) => 0,
            // A later report carries no admission; the reserved span is the
            // lane's prefix.
            None => reserved,
        };
        prefixes.insert(slot, prefix);
    }

    // Each lane's arm is a world fact: every rank's own prefill installed the
    // sidecar that lane's rounds read. Only a unanimous report is published;
    // a disagreement keeps the slot out of `arms` rather than letting a launch
    // infer an arm the peer does not run.
    let mut arms = BTreeMap::new();
    for &slot in &lanes {
        let reported: Vec<Option<SpecArm>> = reports
            .iter()
            .filter_map(|report| report.lanes.get(&slot).map(|lane| lane.arm))
            .collect();
        let Some(arm) = reported.first().copied().flatten() else {
            continue;
        };
        if reported.iter().all(|reported| *reported == Some(arm)) {
            arms.insert(slot, arm);
        }
    }

    let prefetch = plan_prefetch(reports, leader, &lanes);
    // The cover is built after the lane/retire decision: a row the world
    // retired at this boundary is not in `lanes`, so its group loses that row
    // instead of the whole cover being rejected. Any inconsistency left is a
    // typed refusal every rank receives (`StepPlan::failure`).
    let cover = plan_cover(leader, &lanes);
    let cover_failure = cover
        .as_ref()
        .err()
        .map(|error| StepFailure::Cover(error.clone()));
    let cover = cover.unwrap_or_default();
    // The prefill turns are chosen from the same reports and the plan's
    // prefixes. The cover is an input (its priced step time is what the
    // prefill budget may not stall), so this runs after `plan_cover`.
    let work = plan_work(reports, leader, &lanes, &prefixes, &cover, &arms);
    let (work, work_failure) = match work {
        Ok(work) => (work, None),
        Err(error) => (None, Some(StepFailure::Prefill(error))),
    };
    let failure = cover_failure.or(work_failure);
    let backing_pages = reports
        .iter()
        .filter_map(|report| report.backing_pages)
        .min();
    // Retirement is world-agreed: drop the previous partition and let the
    // remaining cohort use the ordinary rule. A live peer with inconsistent
    // slots, generations or ceilings is different: the local old rule is not
    // necessarily the same on that peer. Refuse on every rank before dispatch.
    let mut failure = failure;
    // The mask-off path allocates nothing here: the plan is the old dense
    // cover and never enters a wide/fallback decision.
    let mask_limit = leader.mask_limit;
    if let Some(rank) = reports
        .iter()
        .position(|report| report.mask_limit != mask_limit)
    {
        failure.get_or_insert(StepFailure::ReportMode { rank });
    }
    // The opt-in measured-wide profile is a boot identity, not a local
    // observation: every rank must carry the same priced-width bitset and the
    // same loaded-file digest. A world that disagrees cannot price one
    // template, so the step fails typed before any rank stages a group.
    let wide_profile = leader.wide_profile;
    if let Some(rank) = reports
        .iter()
        .position(|report| report.wide_profile != wide_profile)
    {
        failure.get_or_insert(StepFailure::ReportMode { rank });
    }
    if wide_profile.is_some_and(|tag| tag.widths == 0) {
        failure.get_or_insert(StepFailure::ReportMode { rank: 0 });
    }
    let fallback_mode = reports.iter().all(|report| report.fallback_round);
    if let Some(rank) = reports
        .iter()
        .position(|report| report.fallback_round != fallback_mode)
    {
        failure.get_or_insert(StepFailure::ReportMode { rank });
    }
    let prefill_priced = leader.prefill_priced;
    if let Some(rank) = reports
        .iter()
        .position(|report| report.prefill_priced != prefill_priced)
    {
        failure.get_or_insert(StepFailure::ReportMode { rank });
    }
    // If every rank retains more than the widest carried range even after
    // all retirements, no join outcome can make this decode eligible. Use the
    // control board and its dense cover without another rendezvous. Otherwise
    // a changing boundary needs the actual-set vote; a steady one already
    // has it.
    let carried_upper = wide_profile.map_or(mask_limit, |tag| {
        let widest = 63u32.saturating_sub(tag.widths.leading_zeros());
        mask_limit.max(widest as usize)
    });
    let fallback_round = carried_upper != 0
        && !fallback_mode
        && (prefill_priced || !retire.is_empty() || reports.iter().any(|r| !r.prefill.is_empty()))
        && reports
            .iter()
            .any(|r| r.ready_decode.saturating_sub(retire.len()) <= carried_upper);
    let masked_decode = in_carried_wide_range(mask_limit, wide_profile, lanes.len());
    let (wide_round, legacy_round) = if fallback_round || !masked_decode {
        (None, None)
    } else if let Some(round) = leader
        .legacy_round
        .as_ref()
        .filter(|_| lanes.len() <= mask_limit)
    {
        let slots: BTreeSet<i64> = round.lanes.iter().map(|lane| lane.slot).collect();
        let slots_ok = round.lanes.len() == lanes.len() && slots.iter().eq(&lanes);
        let leader_wide = leader.wide.as_ref();
        let admitted = leader_wide.is_some_and(|wide| {
            reports
                .iter()
                .all(|report| legacy_round_admits(round, wide, report))
        });
        if slots_ok && admitted {
            (None, Some(std::sync::Arc::clone(round)))
        } else {
            let rank = reports
                .iter()
                .position(|report| {
                    let Some(wide) = leader_wide else {
                        return true;
                    };
                    !legacy_round_admits(round, wide, report)
                })
                .unwrap_or(0);
            failure.get_or_insert(StepFailure::WideState { rank });
            (None, None)
        }
    } else if let Some(wide) = leader.wide_round.as_ref() {
        let slots: BTreeSet<i64> = wide.lanes.iter().map(|lane| lane.slot).collect();
        let slots_ok = slots.iter().eq(&lanes);
        if slots_ok {
            if let Some(rank) = reports
                .iter()
                .position(|report| !wide_report_admits_partition(wide, report))
            {
                failure.get_or_insert(StepFailure::WideState { rank });
                (None, None)
            } else {
                (Some(std::sync::Arc::clone(wide)), None)
            }
        } else {
            failure.get_or_insert(StepFailure::WideState { rank: 0 });
            (None, None)
        }
    } else if lanes.len() >= 2 {
        // A steady masked boundary has two or more decode lanes and no exact
        // decision. Fail closed on this board; a second board would hide the
        // missing plan rather than agree one.
        failure.get_or_insert(StepFailure::WideState { rank: 0 });
        (None, None)
    } else {
        (None, None)
    };
    // The carried lone-lane round is the one speculative launch shape with no
    // partition behind it, so it is voted against every rank's ordered lane
    // facts the same way a wide partition is. A fallback boundary carries no
    // decision: its next board prices the actual lanes.
    let spec_round = if masked_decode && !fallback_round && lanes.len() == 1 {
        match (leader.spec_round.as_ref(), leader.wide.as_ref()) {
            (Some(round), Some(wide)) => {
                match reports
                    .iter()
                    .position(|report| !spec_round_admits(round, wide, lanes[0], report))
                {
                    Some(rank) => {
                        failure.get_or_insert(StepFailure::WideState { rank });
                        None
                    }
                    None => Some(round.clone()),
                }
            }
            (Some(_), None) => {
                failure.get_or_insert(StepFailure::WideState { rank: 0 });
                None
            }
            (None, _) => None,
        }
    } else {
        leader.spec_round.clone()
    };
    StepPlan {
        generation: leader.generation,
        step: leader.step,
        lanes,
        prefixes,
        retire,
        prefetch,
        cover,
        failure,
        arm: leader.arm,
        arms,
        arm_reason: leader.arm_reason,
        arm_cohort: leader.arm_cohort,
        costs: leader.costs,
        round_costs: leader.round_costs.clone(),
        spec_round,
        wide_round,
        legacy_round,
        fallback_round,
        masked_decode,
        stretch_steps: work.as_ref().map_or(1, |work| work.decode_steps.max(1)),
        acceptance: leader.acceptance,
        backing_pages,
        world_idle,
        admission,
        restore_refused,
        checkpoints_refused,
        work,
    }
}

/// Price the decode cover the prefill budget may not stall.
///
/// A cover group is a captured launch, so its seed-table exact-width step time
/// is the plan's estimate; a step with no planned cover prices its decoding
/// rows at the nearest captured width. The value is a model, never a
/// rank-local measurement, so every rank reaches the same budget from the same
/// plan.
fn cover_step_us(cover: &[CoverGroup], decoding_rows: usize) -> u64 {
    if cover.is_empty() {
        return crate::decode_cover::seed_step_us(decoding_rows);
    }
    cover
        .iter()
        .map(|group| crate::decode_cover::seed_step_us(group.width))
        .sum()
}

/// Classify a joining lane from the world-agreed prompt and prefix.
fn classify_lane(prompt_len: usize, prefix_len: usize) -> LaneClass {
    let suffix_len = prompt_len.saturating_sub(prefix_len);
    if prefix_len >= HIT_PREFIX_TOKENS {
        if suffix_len <= INTERACTIVE_SUFFIX_TOKENS {
            LaneClass::InteractiveHit
        } else {
            LaneClass::BulkHit
        }
    } else if prompt_len > GIANT_PROMPT_TOKENS || suffix_len > GIANT_UNCACHED_TOKENS {
        LaneClass::Giant
    } else {
        LaneClass::Cold
    }
}

/// One joining lane the plan may advance, before the budget is applied.
struct PrefillCandidate {
    slot: i64,
    class: LaneClass,
    launched: usize,
    waited_us: u64,
    prefix_len: usize,
    turn: PrefillTurn,
    ahead: [Option<PrefillWindow>; PREFILL_AHEAD_RUNGS],
}

/// Choose the prefill turns every rank launches this step.
///
/// The policy is the design slice-1 rule:
///
/// * every decoding lane is covered before a turn is priced; the turns may
///   spend only the decode stall the target inter-token time leaves
///   (`tbt_target_us - T(width)`, clamped), so the budget is derived from the
///   planned cover rather than the fixed 200 ms cursor;
/// * turns are ordered by class: an interactive hit, a bulk hit, a cold lane,
///   a giant. Within a class the lane with the fewest launched rungs goes
///   first (so a long ladder cannot take every boundary's single turn), then
///   the oldest admitted lane, the longest resident prefix, and the lower
///   slot;
/// * every fourth boundary reserves one launch for a waiting giant, so a
///   stream of hits cannot starve it; otherwise a giant is served only after
///   the hits and cold lanes;
/// * a turn is never skipped entirely: the first candidate always runs, even
///   when its measured cost alone exceeds the stall budget, so every joiner
///   advances;
/// * the stall the lanes' next rungs left is spent on the selected lanes'
///   following rungs, in the same lane order: a lane's rungs are consecutive
///   launches of one boundary while their priced cost fits, and its slice
///   ends at the first rung that does not. A lane therefore launches the same
///   rungs in the same order as with one rung per boundary, in fewer
///   boundaries. A giant keeps its one reserved launch;
/// * with `EMBER_ADMISSION_DECODE_SHARE` set, the selected turns' summed cost
///   prices the decode steps before the next boundary
///   ([`StepWork::decode_steps`]); the turn budget is unchanged, so the rung
///   keeps its measured width. A boundary whose only decoding lane is
///   world-agreed speculative plans one step: that round's graph and length
///   come from the leader-only width controller, so a later stretch step could
///   not be world-planned. The guard reads the plan's post-retirement lane set
///   and per-lane arms, not the reports' aggregate `arm`, which predates the
///   retirement. The share's count is therefore a dense-wave count. A
///   candidate admitted for longer than
///   [`crate::decode_share::STARVATION_BOUND_US`] is selected even when the
///   budget is spent, because the decode stretch is the new starvation term;
/// * when no rank has a decoding lane the whole ladder is the step (the
///   drained fast path, so the budget does not bind and the plan carries
///   every joining lane in launch order.
/// * a completed ladder one rank is holding for a world fact is not a turn and
///   not `ready`; it goes to [`StepWork::waiting`], where the serving path
///   keeps it joining for the next plan. The decision is the plan's, so the
///   peers that never held the fact wait with the holding rank.
/// * a joining lane whose staged prefix the world refused is not a turn and
///   not `ready`: it goes to [`StepWork::restage`], where the serving path
///   demotes it to a fresh miss and re-stages the ladder from token zero. A
///   ladder that has already launched a rung cannot be re-staged and fails the
///   step typed instead.
fn plan_work(
    reports: &[StepReport],
    leader: &StepReport,
    lanes: &[i64],
    prefixes: &BTreeMap<i64, usize>,
    cover: &[CoverGroup],
    arms: &BTreeMap<i64, SpecArm>,
) -> Result<Option<StepWork>, PrefillFailure> {
    let mut join_slots = BTreeSet::new();
    for report in reports {
        for &slot in report.prefill.keys() {
            if lanes.binary_search(&slot).is_ok() {
                join_slots.insert(slot);
            }
        }
    }
    if join_slots.is_empty() {
        return Ok(None);
    }
    let decoding_rows = lanes
        .iter()
        .filter(|slot| !join_slots.contains(slot))
        .count();
    // A lone speculative round is priced from the leader-only width
    // controller, so a later step of a stretch could not be world-planned.
    // The report's aggregate `arm` predates this plan's retirement: two live
    // lanes report `Dense` even when this boundary retires the dense one and
    // leaves a lone speculative decoder. Ask the world-agreed per-lane arms
    // for exactly the post-retirement decoding slots instead.
    let speculative_step = decoding_rows == 1
        && lanes
            .iter()
            .filter(|slot| !join_slots.contains(slot))
            .all(|slot| arms.get(slot) == Some(&SpecArm::Speculative));
    let drained = decoding_rows == 0;
    let mut classes = BTreeMap::new();
    let mut ready = Vec::new();
    let mut waiting = Vec::new();
    let mut restage = Vec::new();
    let mut candidates = Vec::with_capacity(join_slots.len());
    for slot in join_slots {
        // A completed ladder one rank is holding for a world fact is not a
        // world-ready lane and not a turn: the peers may already have adopted
        // it, and the holding rank applies the fact at a later plan. Name it
        // `waiting` so the serving path can keep it joining without inferring
        // a wait from an empty `ready` — a completed lane the world never
        // agreed is still a typed step failure. `plan_step` also keeps it from
        // the partial-lane retirement.
        let available: Vec<PrefillReport> = reports
            .iter()
            .filter_map(|report| report.prefill.get(&slot).copied())
            .collect();
        if available
            .iter()
            .any(|view| view.held && view.next.is_none())
        {
            waiting.push(slot);
            continue;
        }
        // `plan_step` retires a lane that is prefilling on only some ranks
        // before this point, so every surviving prefill slot is reported by
        // every rank. Keep the zip total so a future caller cannot skip a
        // rank's view.
        let mut views = Vec::with_capacity(reports.len());
        for report in reports {
            let Some(view) = report.prefill.get(&slot).copied() else {
                return Err(PrefillFailure::Missing { slot });
            };
            views.push(view);
        }
        debug_assert!(!views.is_empty(), "plan_step refuses an empty report set");
        let leader_view = views[0];
        // The prompt defines the ladder: a rank that tokenised a different
        // length cannot describe the same rung.
        if views
            .iter()
            .any(|view| view.prompt_len != leader_view.prompt_len)
        {
            return Err(PrefillFailure::PromptLen { slot });
        }
        // The plan's prefix is the one the ladders stage. A rank that restored
        // a different span staged a different first rung. The plan cannot demote
        // it in *this* boundary (the ladder is already staged), but the world
        // demoted the lane to token zero in the admission decision, and a
        // ladder that has not launched starts nowhere the plan names: mark it
        // so the serving path re-stages it from zero after this plan. The next
        // plan then prices the miss ladder's first rung on every rank. A
        // disagreement after a rung launched has two in-flight shapes and no
        // repair; that is the typed failure.
        let prefix_len = prefixes.get(&slot).copied().unwrap_or(0);
        if views.iter().any(|view| view.prefix_len != prefix_len) {
            if views.iter().any(|view| view.launched > 0) {
                return Err(PrefillFailure::Prefix { slot });
            }
            classes.insert(slot, classify_lane(leader_view.prompt_len, prefix_len));
            restage.push(slot);
            continue;
        }
        // The MTP state is part of the restore: the same span on two ranks can
        // still stage a different block base, Engram row window or position
        // window. An unlaunched disagreement is demoted like a prefix miss; a
        // launched one has two in-flight device shapes and no repair.
        if views.iter().any(|view| view.mtp != leader_view.mtp) {
            if views.iter().any(|view| view.launched > 0) {
                return Err(PrefillFailure::Mtp { slot });
            }
            classes.insert(slot, classify_lane(leader_view.prompt_len, prefix_len));
            restage.push(slot);
            continue;
        }
        // The next rung, and the rungs a slice may order behind it, are the
        // unit the plan names. A disagreement is not a shape the world can
        // launch on every rank.
        if views
            .iter()
            .any(|view| view.next != leader_view.next || view.ahead != leader_view.ahead)
        {
            return Err(PrefillFailure::Window { slot });
        }
        let class = classify_lane(leader_view.prompt_len, prefix_len);
        classes.insert(slot, class);
        let Some(window) = leader_view.next else {
            // Every rank finished this ladder: the lane is ready to decode
            // after this plan, not a launch of this step. A held lane took the
            // early skip above.
            ready.push((
                class,
                leader_view.launched,
                leader_view.waited_us,
                prefix_len,
                slot,
            ));
            continue;
        };
        candidates.push(PrefillCandidate {
            slot,
            class,
            launched: leader_view.launched,
            waited_us: leader_view.waited_us,
            prefix_len,
            turn: PrefillTurn {
                slot,
                start: window.start,
                end: window.end,
                tokens: window.tokens(),
                cost_us: window.cost_us,
                class,
            },
            ahead: leader_view.ahead,
        });
    }
    ready.sort_unstable_by_key(|(class, launched, waited, prefix, slot)| {
        (
            *class,
            *launched,
            std::cmp::Reverse(*waited),
            std::cmp::Reverse(*prefix),
            *slot,
        )
    });
    let ready: Vec<i64> = ready.into_iter().map(|(_, _, _, _, slot)| slot).collect();
    candidates.sort_unstable_by_key(|candidate| {
        (
            candidate.class,
            candidate.launched,
            std::cmp::Reverse(candidate.waited_us),
            std::cmp::Reverse(candidate.prefix_len),
            candidate.slot,
        )
    });
    if drained {
        // No decode lane waits behind the turns, so the whole ladder is the
        // affordable work. The turns are ordered for TTFT parity, but the
        // serving path runs each lane's ladder whole, as wave mode does.
        let prefill: Vec<PrefillTurn> = candidates
            .into_iter()
            .map(|candidate| candidate.turn)
            .collect();
        let budget = WorkBudget {
            decode_rows: 0,
            prefill_tokens: 0,
            prefill_launches: 0,
            stall_us: 0,
            tbt_target_us: 0,
        };
        return Ok(Some(StepWork {
            prefill,
            ready,
            waiting,
            restage,
            classes,
            budget,
            decode_steps: 1,
            drained: true,
        }));
    }
    let priced_step = cover_step_us(cover, decoding_rows);
    let stall_us = PREFILL_TBT_TARGET_US
        .saturating_sub(priced_step)
        .clamp(PREFILL_MIN_STALL_US, PREFILL_MAX_STALL_US);
    // The opt-in share time-shares the rung with the decoding lanes. It does
    // not change the turn budget: the rung stays the measured one. It does add
    // a hard prefill bound below, so a lane admitted longer than the
    // starvation bound gets a turn even when the budget is spent.
    let share = crate::decode_share::decode_share_ppm();
    // Every fourth boundary gives a waiting giant one launch. It is charged
    // first, so the giant advances even when the hit queue is never empty; a
    // hit then waits at most that one boundary. The giant's turn may exceed
    // the stall budget on its own; the first turn is never skipped.
    let mut ordered = candidates;
    let mut selected: Vec<PrefillCandidate> = Vec::new();
    let mut spent_us = 0u64;
    if leader.step.is_multiple_of(GIANT_TURN_EVERY) {
        if let Some(index) = ordered
            .iter()
            .position(|candidate| candidate.class == LaneClass::Giant)
        {
            let giant = ordered.remove(index);
            spent_us = giant.turn.cost_us;
            selected.push(giant);
        }
    }
    for candidate in ordered {
        // With a share set, a lane admitted for longer than the starvation
        // bound is selected even when the budget is spent: the decode stretch
        // between boundaries is what can starve it, and that stretch is capped
        // at the same bound.
        let starved =
            share.is_some() && candidate.waited_us >= crate::decode_share::STARVATION_BOUND_US;
        // A turn that does not fit is skipped, not a stop: a later narrower
        // rung can still fit inside the same stall budget.
        if !selected.is_empty()
            && !starved
            && spent_us.saturating_add(candidate.turn.cost_us) > stall_us
        {
            continue;
        }
        spent_us = spent_us.saturating_add(candidate.turn.cost_us);
        selected.push(candidate);
    }
    // Every lane the budget reaches has its next rung. What is left of the
    // stall buys the same lanes' following rungs, first lane first: a rung
    // that runs here is one boundary (a decode step and the trip around it)
    // the joiner does not wait, and the decoders pay no more than the stall
    // the plan already allows. Only the charge is breadth first: the launch
    // list keeps a lane's slice together, so the first lane's following rungs
    // launch ahead of the second lane's next rung. A giant is background work
    // and keeps one launch.
    let mut turns: Vec<PrefillTurn> = Vec::with_capacity(selected.len());
    for candidate in &selected {
        turns.push(candidate.turn);
        if candidate.class == LaneClass::Giant {
            continue;
        }
        for window in candidate.ahead.iter().map_while(|window| *window) {
            if spent_us.saturating_add(window.cost_us) > stall_us {
                break;
            }
            spent_us = spent_us.saturating_add(window.cost_us);
            turns.push(PrefillTurn {
                slot: candidate.slot,
                start: window.start,
                end: window.end,
                tokens: window.tokens(),
                cost_us: window.cost_us,
                class: candidate.class,
            });
        }
    }
    let selected = turns;
    // The turns every rank executes are this boundary's join rung; their
    // measured cost is what the decode share is priced against. Unset keeps
    // one step, the pre-change sequence, even when no turn ran.
    //
    // A boundary whose only decoding lane is world-agreed speculative keeps
    // one round. That round's graph and length are the leader-only width
    // controller's, and its measured table moves on every commit:
    // `record_serial_spec_round` updates rank 0 only, and the next plan
    // installs its copy world-wide. A second step would therefore plan from
    // rank 0's fresh table and the followers' boundary copy — the C4 SHARE
    // abort, where step 1 launched `packed-speculative1x8-drafts7-tokens8` on
    // three ranks and `...tokens7` on one and the launch gate refused the
    // identity. The share exists for the dense wave's one
    // token per boundary and keeps `K` there; a speculative round already
    // commits up to the catalogue width.
    let rung_us: u64 = selected.iter().map(|turn| turn.cost_us).sum();
    let decode_steps = if speculative_step {
        1
    } else {
        crate::decode_share::steps_for_rung(rung_us, priced_step, share)
    };
    let budget = WorkBudget {
        decode_rows: decoding_rows,
        prefill_tokens: selected.iter().map(|turn| turn.tokens).sum(),
        prefill_launches: selected.len(),
        stall_us,
        tbt_target_us: PREFILL_TBT_TARGET_US,
    };
    Ok(Some(StepWork {
        prefill: selected,
        ready,
        waiting,
        restage,
        classes,
        budget,
        decode_steps,
        drained: false,
    }))
}

fn plan_prefetch(
    reports: &[StepReport],
    leader: &StepReport,
    lanes: &[i64],
) -> Option<PrefetchPlan> {
    let graph = leader.prefetch_graph.clone()?;
    if !reports.iter().all(|report| {
        report.prefetch_allowed && report.prefetch_graph.as_deref() == Some(graph.as_str())
    }) {
        return None;
    }
    let slots: Vec<i64> = lanes
        .iter()
        .copied()
        .filter(|slot| {
            reports.iter().all(|report| {
                report.lanes.get(slot).is_some_and(|lane| {
                    lane.live && lane.prefetch && !lane.retire && !lane.pool_exhausted
                })
            })
        })
        .collect();
    (!slots.is_empty()).then_some(PrefetchPlan { graph, slots })
}

fn plan_cover(leader: &StepReport, lanes: &[i64]) -> Result<Vec<CoverGroup>, CoverFailure> {
    if leader.cover.is_empty() {
        return Ok(Vec::new());
    }
    let planned: BTreeSet<i64> = lanes.iter().copied().collect();
    let reported: BTreeSet<i64> = leader.lanes.keys().copied().collect();
    let mut seen = BTreeSet::new();
    let mut cover = Vec::with_capacity(leader.cover.len());
    for (index, group) in leader.cover.iter().enumerate() {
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
        let mut slots = Vec::with_capacity(group.slots.len());
        for &slot in &group.slots {
            if !seen.insert(slot) {
                return Err(CoverFailure::DuplicateSlot { slot });
            }
            // A slot the world retired at this boundary is in the leader's
            // report but not in the plan's lane set: drop the row, keep the
            // group (the lead's chosen width). A slot the leader never
            // reported has no lane to drop it from; that is a broken report.
            if !reported.contains(&slot) {
                return Err(CoverFailure::UnreportedSlot { slot });
            }
            if planned.contains(&slot) {
                slots.push(slot);
            }
        }
        if !slots.is_empty() {
            cover.push(CoverGroup {
                slots,
                width: group.width,
            });
        }
    }
    // A joining lane is in the plan's lane set but not in this step's decode
    // cover; the cover names the decoding rows, not every live lane.
    Ok(cover)
}

/// Per-rank liveness epochs for a plan-boundary wait.
///
/// A rank that is inside a legitimate launch (a 164k-token prefill is tens of
/// seconds of ladder work) cannot submit a report. The boundary used to treat
/// that as a 30 s wall-clock failure, so every big wave answered 500 and the
/// continuous front spent its window failing cohorts. The clock is the
/// *progress* the wait is allowed to observe instead: every rank publishes an
/// epoch at its admission, prefill and decode seams, and a waiter resets its
/// bound whenever a rank that has not reported yet advances.
///
/// A dead rank is the only rank that never advances, and the bound is only a
/// dead-rank detector: it is not a step limit. The clock is per rank, not one
/// global counter, so a busy peer cannot hide a silent one.
pub(crate) struct ProgressClock {
    epochs: Vec<AtomicU64>,
}

impl ProgressClock {
    pub(crate) fn new(degree: usize) -> Arc<Self> {
        Arc::new(Self {
            epochs: (0..degree).map(|_| AtomicU64::new(0)).collect(),
        })
    }

    /// Publish one unit of progress for `rank`. Out-of-range ranks are ignored
    /// (a test world can ask about a rank it no longer owns).
    pub(crate) fn note(&self, rank: usize) {
        if let Some(epoch) = self.epochs.get(rank) {
            epoch.fetch_add(1, Ordering::Release);
        }
    }

    /// This rank's monotonic progress epoch.
    pub(crate) fn epoch(&self, rank: usize) -> u64 {
        self.epochs
            .get(rank)
            .map_or(0, |epoch| epoch.load(Ordering::Acquire))
    }
}

/// One rendezvous per step for the plan. Every rank submits its report for the
/// same step and receives the same `Arc<StepPlan>`; the decision is computed
/// once, when the last report arrives, and the round is removed only after
/// every rank has read it. A rank may not start step N+1 until every rank has
/// consumed step N, which is the same departure barrier the admission
/// boundary uses.
pub(crate) struct PlanBoard<R, P> {
    degree: usize,
    timeout: Duration,
    decide: fn(&[R]) -> P,
    /// `None` keeps the historical wall-clock submission bound (the pure
    /// planner and its tests). A serving world supplies the per-rank clock, so
    /// a rank that is still admitting or prefilling resets the bound instead
    /// of being called dead.
    progress: Option<Arc<ProgressClock>>,
    state: Mutex<BoardState<R, P>>,
    cv: Condvar,
}

struct BoardState<R, P> {
    aborted: Option<String>,
    /// The last round that timed out before every rank submitted. A report
    /// for this key (or an older one) gets the same typed failure; a newer key
    /// starts a fresh round. This is not `aborted`: the board stays usable.
    failed: Option<BoardFailure>,
    round: Option<BoardRound<R, P>>,
}

/// One timed-out round. Kept after the round's reports are dropped so every
/// rank that reaches the key late fails the same wave instead of waiting.
#[derive(Clone, Copy, Debug)]
struct BoardFailure {
    key: u64,
}

struct BoardRound<R, P> {
    key: u64,
    reports: Vec<Option<R>>,
    arrived: usize,
    plan: Option<Arc<P>>,
    readers: usize,
}

impl<R, P> PlanBoard<R, P>
where
    R: Clone,
{
    /// The historical wall-clock board, used by the pure planner's tests. A
    /// serving world installs [`PlanBoard::with_progress`] instead, so a rank
    /// inside a legitimate prefill is not called dead.
    #[cfg(test)]
    pub(crate) fn new(degree: usize, timeout: Duration, decide: fn(&[R]) -> P) -> Arc<Self> {
        Self::with_progress(degree, timeout, decide, None)
    }

    /// A board whose submission wait is a **no-progress** bound: a missing
    /// rank's advancing epoch resets the deadline, so a legitimate long
    /// admission or prefill is never mistaken for a dead rank. The consume
    /// (departure) wait stays wall-clock: no rank has work left to explain a
    /// late departure.
    pub(crate) fn with_progress(
        degree: usize,
        timeout: Duration,
        decide: fn(&[R]) -> P,
        progress: Option<Arc<ProgressClock>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            degree,
            timeout,
            decide,
            progress,
            state: Mutex::new(BoardState {
                aborted: None,
                failed: None,
                round: None,
            }),
            cv: Condvar::new(),
        })
    }

    pub(crate) fn abort(&self, reason: impl Into<String>) {
        if let Ok(mut state) = self.state.lock() {
            state.aborted.get_or_insert_with(|| reason.into());
            self.cv.notify_all();
        }
    }

    #[cfg(test)]
    pub(crate) fn is_aborted(&self) -> bool {
        self.state
            .lock()
            .map(|state| state.aborted.is_some())
            .unwrap_or(true)
    }

    /// The round a stuck world is waiting on: its key and the ranks whose
    /// report it has not received yet. `None` when no round is installed.
    /// SIM4's hang watchdog prints this next to each rank's last gate entry, so
    /// a bounded failure names the ranks that never arrived.
    #[cfg(test)]
    pub(crate) fn pending_round(&self) -> Option<(u64, Vec<usize>)> {
        let state = self.lock();
        let round = state.round.as_ref()?;
        let missing = round
            .reports
            .iter()
            .enumerate()
            .filter(|(_, report)| report.is_none())
            .map(|(rank, _)| rank)
            .collect();
        Some((round.key, missing))
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, BoardState<R, P>> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn aborted(&self, state: &BoardState<R, P>) -> Option<anyhow::Error> {
        state
            .aborted
            .as_ref()
            .map(|reason| anyhow::anyhow!("the launch plan aborted: {reason}"))
    }

    /// The one typed failure every rank answers for a timed-out round.
    fn timed_out(failure: BoardFailure) -> anyhow::Error {
        anyhow::Error::new(PlanTimeout { key: failure.key })
    }

    /// Submit `report` for `key` and return the plan every rank receives.
    pub(crate) fn report(&self, rank: usize, key: u64, report: R) -> anyhow::Result<Arc<P>> {
        if rank >= self.degree {
            anyhow::bail!("rank {rank} is outside the {}-rank plan board", self.degree);
        }
        let deadline = Instant::now() + self.timeout;
        let mut state = self.lock();
        loop {
            if let Some(error) = self.aborted(&state) {
                return Err(error);
            }
            // A round that timed out stays failed: a rank that reaches the key
            // late (or is one wave behind) fails that wave typed instead of
            // waiting out a second timeout. A newer key is a fresh round; the
            // record is a high-water mark and is not cleared, so ranks that
            // are several waves behind keep converging one key at a time.
            if let Some(failure) = state.failed {
                if key <= failure.key {
                    return Err(Self::timed_out(failure));
                }
            }
            match state.round.as_ref().map(|round| round.key) {
                Some(current) if current == key => break,
                Some(current) if key == current.saturating_add(1) => {
                    let drained = state
                        .round
                        .as_ref()
                        .is_some_and(|round| round.plan.is_some() && round.readers >= self.degree);
                    if drained {
                        state.round = None;
                        continue;
                    }
                    state = self.wait(state, deadline, "every rank to consume the step plan")?;
                }
                Some(current) if key < current => {
                    // A plan is a per-step decision: a rank that asks for a
                    // consumed step has left the lockstep the serving loop
                    // guarantees. Fail typed instead of handing it a plan for
                    // another step.
                    let reason = format!(
                        "rank {rank} asked for plan step {key} after the world consumed it; \
                         a rank fell behind a consumed step"
                    );
                    state.aborted.get_or_insert(reason.clone());
                    self.cv.notify_all();
                    anyhow::bail!(reason);
                }
                Some(current) => {
                    let reason = format!(
                        "rank {rank} called the plan board step {key} while the world was at \
                         step {current}; a rank skipped a plan boundary"
                    );
                    state.aborted.get_or_insert(reason.clone());
                    self.cv.notify_all();
                    anyhow::bail!(reason);
                }
                None => {
                    state.round = Some(BoardRound {
                        key,
                        reports: vec![None; self.degree],
                        arrived: 0,
                        plan: None,
                        readers: 0,
                    });
                    self.cv.notify_all();
                    break;
                }
            }
        }
        {
            let round = state.round.as_mut().expect("a round for this key");
            if round.plan.is_some() {
                let reason =
                    format!("rank {rank} submitted plan step {key} after the world decided it");
                state.aborted.get_or_insert(reason.clone());
                self.cv.notify_all();
                anyhow::bail!(reason);
            }
            if round.reports[rank].is_some() {
                // A second submission would double-count the arrival and leave
                // another slot empty, so the decision would panic on a missing
                // report. Refuse it while the plan is still undecided.
                let reason = format!(
                    "rank {rank} submitted plan step {key} twice before the world decided it"
                );
                state.aborted.get_or_insert(reason.clone());
                self.cv.notify_all();
                anyhow::bail!(reason);
            }
            round.reports[rank] = Some(report);
            round.arrived += 1;
        }
        if state
            .round
            .as_ref()
            .is_some_and(|round| round.arrived >= self.degree)
        {
            let reports: Vec<R> = state
                .round
                .as_ref()
                .expect("a full round")
                .reports
                .iter()
                .map(|report| report.clone().expect("every rank reported"))
                .collect();
            let plan = Arc::new((self.decide)(&reports));
            if let Some(round) = state.round.as_mut() {
                round.plan = Some(plan);
            }
            self.cv.notify_all();
        }
        loop {
            if let Some(error) = self.aborted(&state) {
                return Err(error);
            }
            // A decided round is never failed (see `fail_round`), so this
            // test must come first: a rank whose deadline expired while the
            // decider held the mutex reacquires it with the plan already
            // published and must read the plan like every peer, not the
            // failure record a stale waiter could have left for the key.
            let ready = state
                .round
                .as_ref()
                .filter(|round| round.key == key)
                .and_then(|round| round.plan.clone());
            if let Some(plan) = ready {
                if let Some(round) = state.round.as_mut() {
                    round.readers += 1;
                }
                self.cv.notify_all();
                return Ok(plan);
            }
            if let Some(failure) = state.failed {
                if key <= failure.key {
                    return Err(Self::timed_out(failure));
                }
            }
            // This rank has submitted; the only thing left is another rank's
            // report. A deadline here is a wave-scoped failure: drop the
            // undecided round so it cannot be planned from a partial set, then
            // answer this round's timeout to every rank that reaches it.
            state = self.wait_for_plan(state, deadline, key)?;
        }
    }

    /// Wait for the last report of an undecided round.
    ///
    /// Unlike [`PlanBoard::wait`], a deadline here does not abort the board:
    /// the round is a wave decision, and a wave may fail without taking the
    /// world with it. The next key is a fresh round.
    ///
    /// With a [`ProgressClock`] the bound is a **no-progress** bound, not a
    /// wall clock. A rank that has not reported yet is expected to be doing
    /// real work (parsing a 164k-token cohort, admitting its lanes, running a
    /// prefill ladder); every epoch it publishes resets its own deadline. Only
    /// a rank that publishes nothing for `timeout` is dead. The watch is per
    /// rank, so a busy missing rank cannot hide a silent one. Without a clock
    /// the historical wall-clock deadline is kept, which is what the pure
    /// planner and its tests use.
    fn wait_for_plan<'a>(
        &self,
        guard: std::sync::MutexGuard<'a, BoardState<R, P>>,
        deadline: Instant,
        key: u64,
    ) -> anyhow::Result<std::sync::MutexGuard<'a, BoardState<R, P>>> {
        if self.progress.is_some() {
            self.wait_for_progress_plan(guard, key)
        } else {
            self.wait_for_wall_plan(guard, deadline, key)
        }
    }

    /// The historical submission wait: one wall-clock deadline for the whole
    /// round. Used only by a board with no [`ProgressClock`].
    fn wait_for_wall_plan<'a>(
        &self,
        mut state: std::sync::MutexGuard<'a, BoardState<R, P>>,
        deadline: Instant,
        key: u64,
    ) -> anyhow::Result<std::sync::MutexGuard<'a, BoardState<R, P>>> {
        loop {
            if let Some(error) = self.aborted(&state) {
                return Err(error);
            }
            if let Some(failure) = state.failed {
                if key <= failure.key {
                    return Err(Self::timed_out(failure));
                }
            }
            if state
                .round
                .as_ref()
                .is_some_and(|round| round.key == key && round.plan.is_some())
            {
                return Ok(state);
            }
            let now = Instant::now();
            if now >= deadline {
                return self.fail_round(state, key);
            }
            let (next, timed) = self
                .cv
                .wait_timeout(state, deadline - now)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state = next;
            if timed.timed_out() && Instant::now() >= deadline {
                return self.fail_round(state, key);
            }
        }
    }

    /// A submission wait bounded by each missing rank's own progress.
    ///
    /// A rank is watched only while its report is missing. Its first observed
    /// epoch starts a full stall window; every later epoch restarts that rank's
    /// window. Any watched rank whose window expires is a dead rank and fails
    /// the wave typed. Ranks that arrive are dropped from the watch, so their
    /// continued work cannot extend a peer's window.
    fn wait_for_progress_plan<'a>(
        &self,
        mut state: std::sync::MutexGuard<'a, BoardState<R, P>>,
        key: u64,
    ) -> anyhow::Result<std::sync::MutexGuard<'a, BoardState<R, P>>> {
        /// How often a progress-aware wait samples the missing ranks. A dead
        /// rank is therefore detected within one poll of the stall bound; the
        /// poll adds no latency to a report arrival (the condvar wakes first).
        const PROGRESS_POLL: Duration = Duration::from_millis(50);
        // (rank, last observed epoch, deadline for its next progress)
        let mut watched: Vec<(usize, u64, Instant)> = Vec::new();
        loop {
            if let Some(error) = self.aborted(&state) {
                return Err(error);
            }
            if let Some(failure) = state.failed {
                if key <= failure.key {
                    return Err(Self::timed_out(failure));
                }
            }
            if state
                .round
                .as_ref()
                .is_some_and(|round| round.key == key && round.plan.is_some())
            {
                return Ok(state);
            }
            // The round this call is waiting for is gone (dropped by a failure
            // record this waiter has not read) or a newer key took its place.
            // Failing this key typed is the same answer `fail_round` would have
            // recorded; it never drops the newer round.
            if state.round.as_ref().is_none_or(|round| round.key != key) {
                return self.fail_round(state, key);
            }
            let now = Instant::now();
            let missing = self.missing_ranks(&state, key);
            watched.retain(|(rank, _, _)| missing.iter().any(|(missing, _)| missing == rank));
            for &(rank, epoch) in &missing {
                match watched.iter_mut().find(|(watched, _, _)| *watched == rank) {
                    Some((_, observed, deadline)) if *observed == epoch => {
                        if now >= *deadline {
                            return self.fail_round(state, key);
                        }
                    }
                    Some((_, observed, deadline)) => {
                        *observed = epoch;
                        *deadline = now + self.timeout;
                    }
                    None => watched.push((rank, epoch, now + self.timeout)),
                }
            }
            // A round with no missing rank is decided by the time the caller
            // re-reads it; a short wait keeps this loop from spinning when the
            // decision arrives through the condvar.
            let next = watched.iter().map(|(_, _, at)| *at).min();
            let Some(next) = next else {
                let (next_state, _) = self
                    .cv
                    .wait_timeout(state, PROGRESS_POLL)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                state = next_state;
                continue;
            };
            // SIM4 can make one rank read its own settle deadline as passed;
            // the stored deadlines stay on the real clock and the wave still
            // fails typed through `fail_round`.
            #[cfg(test)]
            let deadline_passed = crate::serve::sim4::clock_deadline_passed(now, next);
            #[cfg(not(test))]
            let deadline_passed = now >= next;
            if deadline_passed {
                return self.fail_round(state, key);
            }
            let (next_state, _) = self
                .cv
                .wait_timeout(state, (next - now).min(PROGRESS_POLL))
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state = next_state;
        }
    }

    /// The `(rank, epoch)` of every report this round is still missing. Empty
    /// when the board has no progress clock, or when the installed round is not
    /// this key (the caller's failure/ready checks handle that case).
    fn missing_ranks(&self, state: &BoardState<R, P>, key: u64) -> Vec<(usize, u64)> {
        let Some(clock) = self.progress.as_ref() else {
            return Vec::new();
        };
        let Some(round) = state.round.as_ref().filter(|round| round.key == key) else {
            return Vec::new();
        };
        round
            .reports
            .iter()
            .enumerate()
            .filter(|(_, report)| report.is_none())
            .map(|(rank, _)| (rank, clock.epoch(rank)))
            .collect()
    }

    /// Fail one undecided round without poisoning the board.
    ///
    /// A round the decider published while this waiter's deadline expired is
    /// **decided**: the guard is returned so the caller's read loop takes the
    /// same plan every peer takes. Failing it would make one rank answer
    /// `PlanTimeout` for a key another rank launches, which is the per-key
    /// desync the board exists to prevent. Only an undecided round is dropped
    /// (a plan from partial reports would be a decision missing a rank), the
    /// failure is recorded for this key so late arrivals fail the same wave,
    /// and every waiter is woken. The board keeps serving the next key;
    /// `aborted` is reserved for a rank that dies or a decision that was
    /// consumed by only part of the world.
    fn fail_round<'a>(
        &self,
        mut state: std::sync::MutexGuard<'a, BoardState<R, P>>,
        key: u64,
    ) -> anyhow::Result<std::sync::MutexGuard<'a, BoardState<R, P>>> {
        // The decider holds the state mutex through `decide` and notifies
        // before releasing it. A waiter whose deadline expired can therefore
        // reacquire the mutex after the plan exists for this key: that is a
        // decided round, and every rank must read the same plan.
        if state
            .round
            .as_ref()
            .is_some_and(|round| round.key == key && round.plan.is_some())
        {
            return Ok(state);
        }
        if state.round.as_ref().is_some_and(|round| round.key == key) {
            state.round = None;
        }
        // Keep the record monotone: a waiter starved across a newer key's
        // failure must not reopen an older key that an earlier peer already
        // failed (the peers advanced their per-rank keys, so that round could
        // never complete). The record is a high-water mark.
        state.failed = Some(match state.failed {
            Some(previous) if previous.key > key => previous,
            _ => BoardFailure { key },
        });
        self.cv.notify_all();
        Err(Self::timed_out(BoardFailure { key }))
    }

    fn wait<'a>(
        &self,
        guard: std::sync::MutexGuard<'a, BoardState<R, P>>,
        deadline: Instant,
        what: &str,
    ) -> anyhow::Result<std::sync::MutexGuard<'a, BoardState<R, P>>> {
        let now = Instant::now();
        if now >= deadline {
            let reason = format!(
                "the launch plan board timed out after {:?} waiting for {what}",
                self.timeout
            );
            let mut state = guard;
            state.aborted.get_or_insert_with(|| reason.clone());
            self.cv.notify_all();
            anyhow::bail!(reason);
        }
        let (state, timed) = self
            .cv
            .wait_timeout(guard, deadline - now)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if timed.timed_out() {
            let reason = format!(
                "the launch plan board timed out after {:?} waiting for {what}",
                self.timeout
            );
            let mut state = state;
            state.aborted.get_or_insert_with(|| reason.clone());
            self.cv.notify_all();
            anyhow::bail!(reason);
        }
        Ok(state)
    }
}

/// The step board: one rendezvous per decode step, carrying the wave's
/// admission decision on step 0 and every later step's lane decision.
pub(crate) type StepBoard = PlanBoard<StepReport, StepPlan>;

#[cfg(test)]
#[path = "launch_plan_spec_tests.rs"]
mod spec_tests;

#[cfg(test)]
#[path = "launch_plan_slice_tests.rs"]
mod slice_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    pub(super) const DEGREE: usize = 4;

    fn lane(slot: i64, prefix_len: usize) -> (i64, LaneReport) {
        (slot, LaneReport::live(slot, prefix_len))
    }

    fn report(step: u64, lanes: &[(i64, LaneReport)]) -> StepReport {
        StepReport {
            generation: 7,
            step,
            lanes: lanes.iter().cloned().collect(),
            backing_pages: Some(128),
            ..StepReport::default()
        }
    }

    /// A fixed, rank-independent event hash for the soak.
    fn soak_hash(mut x: u64) -> u64 {
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }

    /// The span `rank` reserved for `slot` in the soak. Slot 0 is the same
    /// non-zero span on every rank (a world hit), slot 1 is a miss, slot 2 is
    /// two **different** non-zero spans (the post-demotion prefix case), and
    /// the rest are rank-independent.
    fn soak_prefix(round: u64, slot: i64, rank: usize) -> usize {
        match slot % 4 {
            0 => 128 * (1 + (soak_hash(round.wrapping_add(slot as u64)) % 3) as usize),
            1 => 0,
            2 => {
                if rank.is_multiple_of(2) {
                    160
                } else {
                    128
                }
            }
            _ => 64 * (1 + (soak_hash(round ^ slot as u64) % 4) as usize),
        }
    }

    fn soak_hit(round: u64, slot: i64, rank: usize) -> Option<usize> {
        let prefix = soak_prefix(round, slot, rank);
        (prefix > 0).then_some(prefix)
    }

    /// The admission decision every rank will apply to `slot` this round.
    fn soak_decision(round: u64, slot: i64) -> Option<Option<usize>> {
        let reports: Vec<AdmissionReport> = (0..DEGREE)
            .map(|rank| AdmissionReport {
                hits: [(LaneKey::new(7, slot as usize), soak_hit(round, slot, rank))].into(),
                ..AdmissionReport::default()
            })
            .collect();
        plan_admission(&reports).restore(LaneKey::new(7, slot as usize))
    }

    /// The terminal decision the plan names for each retired lane, as the
    /// serving path's rank-independent bytes: a client retirement writes no
    /// frame, a lost lane and a refused state transfer have typed displays.
    /// The serving tests compare the real socket bytes; this is the same
    /// decision the soak compares on every rank.
    fn soak_terminal(plan: &StepPlan) -> Vec<(i64, &'static str)> {
        plan.retire
            .iter()
            .map(|(&slot, reason)| {
                let end = match reason {
                    RetireReason::Client => "",
                    RetireReason::Lost => "lane_retired",
                    RetireReason::RestoreRefused => "world_restore_refused",
                    RetireReason::PoolExhausted => "kv_pool_pages_exhausted",
                };
                (slot, end)
            })
            .collect()
    }

    /// The earlier check's prefetch bullet: rank 3's local lookahead verdict refuses
    /// the successor. The plan drops the prefetch for the whole world and every
    /// rank launches only the step's decode.
    #[test]
    fn a_divergent_prefetch_verdict_drops_the_successor_for_every_rank() {
        let mut reports = Vec::new();
        for rank in 0..DEGREE {
            let mut lane = LaneReport::live(0, 0);
            lane.prefetch = rank != 3;
            let mut report = report(9, &[(0, lane)]);
            report.prefetch_allowed = rank != 3;
            report.prefetch_graph = Some("decode1".to_string());
            reports.push(report);
        }
        let plan = plan_step(&reports);
        assert!(plan.prefetch.is_none(), "{plan:?}");
        // With the local refusal cleared, the successor is planned for all.
        reports[3].lanes.get_mut(&0).unwrap().prefetch = true;
        reports[3].prefetch_allowed = true;
        let plan = plan_step(&reports);
        let prefetch = plan.prefetch.as_ref().expect("a planned successor");
        assert_eq!(prefetch.graph, "decode1");
        assert_eq!(prefetch.slots, vec![0]);
    }

    /// The earlier check's prefix bullet: rank 1's cache lacks the prefix, so the
    /// world minimum is 0 and every rank runs the full prefill ladder.
    #[test]
    fn a_prefix_hit_is_world_wide_or_not_at_all() {
        let reports = vec![
            report(1, &[lane(0, 4096)]),
            report(1, &[lane(0, 0)]),
            report(1, &[lane(0, 4096)]),
            report(1, &[lane(0, 2048)]),
        ];
        let plan = plan_step(&reports);
        assert_eq!(plan.prefix(0), Some(0));

        let admission = plan_admission(&[
            AdmissionReport {
                hits: [(LaneKey::new(7, 0), Some(4096))].into(),
                ..AdmissionReport::default()
            },
            AdmissionReport {
                hits: [(LaneKey::new(7, 0), None)].into(),
                ..AdmissionReport::default()
            },
        ]);
        assert_eq!(admission.restore(LaneKey::new(7, 0)), Some(None));
        let admission = plan_admission(&[
            AdmissionReport {
                hits: [(LaneKey::new(7, 0), Some(4096))].into(),
                ..AdmissionReport::default()
            },
            AdmissionReport {
                hits: [(LaneKey::new(7, 0), Some(4096))].into(),
                ..AdmissionReport::default()
            },
        ]);
        assert_eq!(admission.restore(LaneKey::new(7, 0)), Some(Some(4096)));
    }

    /// A wave hit whose ranks reserved **different non-zero spans** is a world
    /// miss. The plan's prefix must be the span the demoted lane will execute
    /// (zero), not the pre-demotion world minimum: `apply_wave_restore` zeroes
    /// the lane, and `prefill_stage_ladder` refuses a plan that still names a
    /// positive span this rank no longer holds. The step-0 report is submitted
    /// before that demotion, so the planner applies it to the prefix map.
    #[test]
    fn a_demoted_wave_hit_plans_the_prefix_the_lane_will_execute() {
        let mut reports = Vec::new();
        for reserved in [4096usize, 2048] {
            let mut report = report(0, &[lane(0, reserved)]);
            report.admission = AdmissionReport {
                hits: [(LaneKey::new(7, 0), Some(reserved))].into(),
                ..AdmissionReport::default()
            };
            reports.push(report);
        }
        let plan = plan_step(&reports);
        assert_eq!(
            plan.admission.restore(LaneKey::new(7, 0)),
            Some(None),
            "different non-zero reservations are the world miss"
        );
        assert_eq!(
            plan.prefix(0),
            Some(0),
            "the plan names the span the demoted ladder will run, not the \
             pre-demotion minimum"
        );

        // A world-wide hit keeps its span: the plan is the executed restore.
        let mut reports = Vec::new();
        for _ in 0..DEGREE {
            let mut report = report(0, &[lane(0, 4096)]);
            report.admission = AdmissionReport {
                hits: [(LaneKey::new(7, 0), Some(4096))].into(),
                ..AdmissionReport::default()
            };
            reports.push(report);
        }
        let plan = plan_step(&reports);
        assert_eq!(plan.admission.restore(LaneKey::new(7, 0)), Some(Some(4096)));
        assert_eq!(plan.prefix(0), Some(4096));
    }

    /// The earlier check's placement bullet: rank 0 backs fewer pages than its peers.
    /// The plan carries the world minimum, and the cover is the leader's.
    #[test]
    fn a_rank_with_fewer_pages_sets_the_world_backing_and_the_leader_sets_the_cover() {
        let mut reports = Vec::new();
        for rank in 0..DEGREE {
            let mut report = report(3, &[lane(0, 0), lane(1, 0)]);
            report.backing_pages = Some(if rank == 1 { 94_045 } else { 94_063 });
            report.cover = vec![CoverGroup {
                slots: vec![0, 1],
                width: 2,
            }];
            reports.push(report);
        }
        let plan = plan_step(&reports);
        assert_eq!(plan.backing_pages, Some(94_045));
        assert_eq!(plan.groups(), vec![2]);
        assert_eq!(
            plan.launches(decode1),
            vec![PlannedLaunch {
                kind: LaunchKind::Decode,
                graph: "decode2".to_string(),
                slots: vec![0, 1],
            }]
        );
    }

    /// The restore is a decision per lane, not per cohort: two lanes every
    /// rank reserved restore even though a third lane is missing on one rank.
    /// Only the lane some rank cannot restore is demoted (and counted as a
    /// world miss). The pre-fix acceptance replay's 26 `plan` misses were the
    /// one-lane waves that never reached this planner at all; this test pins
    /// the planner half of the fix, and the front-tag test pins the dispatch
    /// half.
    // `AdmissionReport` gains fields only through its `Default`, so the test
    // stays a pure planner check.
    #[test]
    fn a_mixed_cohort_restores_every_lane_every_rank_reserved() {
        let lane0 = LaneKey::new(12, 0);
        let lane1 = LaneKey::new(12, 1);
        let lane2 = LaneKey::new(12, 2);
        let mut reports = Vec::new();
        for rank in 0..DEGREE {
            let mut hits = BTreeMap::from([(lane0, Some(4096)), (lane1, Some(8192))]);
            hits.insert(lane2, (rank != 3).then_some(2048));
            reports.push(AdmissionReport {
                hits,
                ..AdmissionReport::default()
            });
        }
        let admission = plan_admission(&reports);
        assert_eq!(admission.restore(lane0), Some(Some(4096)));
        assert_eq!(admission.restore(lane1), Some(Some(8192)));
        assert_eq!(admission.restore(lane2), Some(None));

        // A one-lane cohort is the same decision: the lane every rank
        // reserved restores and no other lane can suppress it.
        let only = LaneKey::new(13, 0);
        let admission = plan_admission(
            &(0..DEGREE)
                .map(|_| AdmissionReport {
                    hits: [(only, Some(163_968))].into(),
                    ..AdmissionReport::default()
                })
                .collect::<Vec<_>>(),
        );
        assert_eq!(admission.restore(only), Some(Some(163_968)));
    }

    /// The rebase question: the cover's choice of launch shape — one
    /// padded width or an exact decomposition — is a launch decision, so the
    /// leader's list travels in the plan and every rank stages *those* rows and
    /// widths. A padded group keeps `width > rows`, which `groups()` cannot
    /// express; `cover_launches` is the accessor the decode path reads.
    #[test]
    fn the_plan_carries_the_leaders_padded_cover_and_every_rank_stages_it() {
        let slots: Vec<i64> = (0..5).collect();
        let mut reports = Vec::new();
        for rank in 0..DEGREE {
            let lanes: Vec<(i64, LaneReport)> = slots.iter().map(|slot| lane(*slot, 0)).collect();
            let mut report = report(4, &lanes);
            // Rank 0's table prices one `decode16` launch for five rows; the
            // followers' tables would have preferred the exact decomposition.
            report.cover = if rank == 0 {
                vec![CoverGroup {
                    slots: slots.clone(),
                    width: 16,
                }]
            } else {
                vec![
                    CoverGroup {
                        slots: vec![0, 1, 2, 3],
                        width: 4,
                    },
                    CoverGroup {
                        slots: vec![4],
                        width: 1,
                    },
                ]
            };
            reports.push(report);
        }
        let plan = plan_step(&reports);
        assert_eq!(
            plan.cover,
            vec![CoverGroup {
                slots: slots.clone(),
                width: 16,
            }],
            "the leader's cover is the plan's"
        );
        assert_eq!(
            plan.cover_launches(&slots),
            Ok(vec![crate::decode_cover::CoverLaunch {
                width: 16,
                live: 5,
            }])
        );
        assert_eq!(plan.failure, None);
        assert_eq!(
            plan.launches(decode1),
            vec![PlannedLaunch {
                kind: LaunchKind::Decode,
                graph: "decode16".to_string(),
                slots,
            }]
        );
    }

    /// A plan names launch rows, not just widths. A decomposition keeps one
    /// ordered launch per group; a row the plan names but this step does not
    /// stage is trimmed at the group's planned width (a padded launch, never a
    /// locally priced one); a staged row the plan does not name is the typed
    /// failure the serving path fails the step with.
    #[test]
    fn a_cover_is_a_launch_list_only_for_the_rows_it_partitions() {
        let mut report = report(6, &[lane(0, 0), lane(1, 0), lane(2, 0)]);
        report.cover = vec![
            CoverGroup {
                slots: vec![0, 1],
                width: 2,
            },
            CoverGroup {
                slots: vec![2],
                width: 1,
            },
        ];
        let plan = plan_step(&[report.clone(), report.clone(), report.clone(), report]);
        assert_eq!(
            plan.cover_launches(&[0, 1, 2]),
            Ok(vec![
                crate::decode_cover::CoverLaunch { width: 2, live: 2 },
                crate::decode_cover::CoverLaunch { width: 1, live: 1 },
            ])
        );
        // A joining lane that has not finished prefilling, or a lane the world
        // retired at the boundary, leaves the plan's rows unlaunched. The
        // group keeps the lead's width; nothing prices the local table.
        assert_eq!(
            plan.cover_launches(&[0, 1]),
            Ok(vec![crate::decode_cover::CoverLaunch { width: 2, live: 2 }]),
            "the plan's group stages its present rows at the planned width"
        );
        assert_eq!(
            plan.cover_launches(&[0]),
            Ok(vec![crate::decode_cover::CoverLaunch { width: 2, live: 1 }]),
            "a padded group stays the plan's launch, not a width to re-partition"
        );
        assert_eq!(
            plan.cover_launches(&[0, 1, 2, 3]),
            Err(CoverFailure::UnplannedRow { slot: 3 }),
            "a staged row the plan does not name fails the step typed"
        );
    }

    /// The plan decision is typed: a cover the world cannot launch is a
    /// `StepFailure` on every rank's copy instead of an empty cover the caller
    /// fills from a local table.
    #[test]
    fn an_inconsistent_leader_cover_is_a_typed_plan_failure() {
        let build = |cover: Vec<CoverGroup>, lanes: &[(i64, LaneReport)]| {
            let mut report = report(9, lanes);
            report.cover = cover;
            plan_step(&[report.clone(), report.clone(), report.clone(), report])
        };
        let plan = build(
            vec![CoverGroup {
                slots: vec![0, 9],
                width: 16,
            }],
            &[lane(0, 0), lane(1, 0)],
        );
        assert_eq!(plan.cover, Vec::new());
        assert_eq!(
            plan.failure,
            Some(StepFailure::Cover(CoverFailure::UnreportedSlot { slot: 9 })),
            "a cover naming a row the leader did not report is refused"
        );

        let plan = build(
            vec![CoverGroup {
                slots: vec![0, 0],
                width: 2,
            }],
            &[lane(0, 0), lane(1, 0)],
        );
        assert_eq!(
            plan.failure,
            Some(StepFailure::Cover(CoverFailure::DuplicateSlot { slot: 0 }))
        );

        let plan = build(
            vec![CoverGroup {
                slots: vec![0, 1],
                width: 1,
            }],
            &[lane(0, 0), lane(1, 0)],
        );
        assert_eq!(
            plan.failure,
            Some(StepFailure::Cover(CoverFailure::WidthBelowRows {
                index: 0,
                width: 1,
                rows: 2
            }))
        );
    }

    /// The cover is built after the lane/retire decision. A row one rank
    /// retires at this boundary leaves the leader's group at the same width;
    /// the plan's cover names only the world's live rows, so the step still
    /// launches the lead's shape.
    #[test]
    fn a_retired_row_is_trimmed_before_the_plan_is_launched() {
        let mut reports = Vec::new();
        for rank in 0..DEGREE {
            let mut lanes = vec![lane(0, 0), lane(1, 0), lane(2, 0)];
            if rank == 1 {
                lanes[2].1.retire = true;
            }
            let mut report = report(5, &lanes);
            report.cover = vec![CoverGroup {
                slots: vec![0, 1, 2],
                width: 4,
            }];
            reports.push(report);
        }
        let plan = plan_step(&reports);
        assert_eq!(plan.failure, None);
        assert_eq!(
            plan.cover,
            vec![CoverGroup {
                slots: vec![0, 1],
                width: 4,
            }],
            "the retired row leaves the group; the group keeps the lead's width"
        );
        assert_eq!(
            plan.cover_launches(&[0, 1]),
            Ok(vec![crate::decode_cover::CoverLaunch { width: 4, live: 2 }])
        );
    }

    /// The plan carries the arm each lane runs, agreed across ranks. A mixed
    /// cohort is legitimate: a spec-prefilled lane and a dense lane fold to two
    /// arms while the aggregate `arm` stays the leader's floor. A rank that
    /// disagrees about one lane keeps that slot out of `arms` rather than
    /// publishing an arm its peer does not run.
    #[test]
    fn the_plan_carries_each_lanes_own_arm() {
        let mut reports = Vec::new();
        for _ in 0..DEGREE {
            let mut spec = LaneReport::live(0, 0);
            spec.arm = Some(SpecArm::Speculative);
            let mut dense = LaneReport::live(1, 0);
            dense.arm = Some(SpecArm::Dense);
            reports.push(report(11, &[(0, spec), (1, dense)]));
        }
        let plan = plan_step(&reports);
        assert_eq!(
            plan.arms,
            BTreeMap::from([(0, SpecArm::Speculative), (1, SpecArm::Dense)])
        );

        // Rank 2 saw the other state machine for slot 1: no world-agreed arm.
        reports[2]
            .lanes
            .get_mut(&1)
            .expect("rank 2 names slot 1")
            .arm = Some(SpecArm::Speculative);
        let plan = plan_step(&reports);
        assert_eq!(plan.arms.get(&0).copied(), Some(SpecArm::Speculative));
        assert!(!plan.arms.contains_key(&1), "a disagreement is not an arm");
    }

    /// The earlier check's arm bullet: rank 2 measured a slower dense step and would
    /// take the dense arm alone. The plan's table is the leader's, so both
    /// ranks take the same arm.
    #[test]
    fn the_arm_comes_from_the_leaders_measured_table() {
        let seeded = DenseFallbackPolicy::seeded(1, 6_000, 2, 7_000);
        let mut reports = Vec::new();
        for rank in 0..DEGREE {
            let mut report = report(2, &[lane(0, 0)]);
            report.acceptance = Some(AcceptanceEstimate::observed(4, 3));
            report.costs = Some(if rank == 2 {
                DenseFallbackPolicy::seeded(1, 9_000, 2, 5_000)
            } else {
                seeded
            });
            reports.push(report);
        }
        let mut leader_rounds = crate::mtp_serve::RoundCosts::new();
        leader_rounds.observe(
            "speculative2x8",
            9_000,
            3,
            crate::mtp_serve::RoundKind::Steady,
        );
        let mut follower_rounds = crate::mtp_serve::RoundCosts::new();
        follower_rounds.observe(
            "speculative2x8",
            30_000,
            3,
            crate::mtp_serve::RoundKind::Steady,
        );
        reports[0].round_costs = Some(leader_rounds.clone());
        reports[1].round_costs = Some(follower_rounds);
        let plan = plan_step(&reports);
        assert_eq!(plan.costs, Some(seeded));
        assert_eq!(plan.round_costs.as_ref(), Some(&leader_rounds));
        let arm = plan.costs.unwrap().arm(1, Some(1.0)).0;
        assert_eq!(arm, SpecArm::Speculative);
    }

    /// The earlier check's client-event bullet: rank 1 sees its client disconnect one
    /// step later. The plan retires the lane on every rank at the same
    /// boundary; no rank launches it and the request finishes.
    #[test]
    fn a_late_disconnect_retires_the_lane_on_every_rank() {
        let mut reports = Vec::new();
        for rank in 0..DEGREE {
            let mut lane = LaneReport::live(0, 0);
            lane.retire = rank == 1;
            reports.push(report(6, &[(0, lane)]));
        }
        let plan = plan_step(&reports);
        assert_eq!(plan.lanes, Vec::<i64>::new());
        assert_eq!(plan.retire_reason(0), Some(RetireReason::Client));
        assert!(plan.prefetch.is_none());
        assert!(plan.launches(decode1).is_empty());
    }

    /// A lane a rank stopped naming (it finished locally) is retired at the
    /// same boundary, so the peers do not launch a shape without it. The
    /// retirement is typed `Lost`: the survivors must not answer with a
    /// truncated success.
    #[test]
    fn a_lane_missing_from_one_report_is_retired_not_launched() {
        let mut reports = vec![report(4, &[lane(0, 0)]); DEGREE];
        reports[2].lanes.clear();
        let plan = plan_step(&reports);
        assert!(plan.lanes.is_empty());
        assert_eq!(plan.retire_reason(0), Some(RetireReason::Lost));
    }

    /// A lane-local failure is not a quiet client retirement: the plan retires
    /// it everywhere with `Lost`, and a report that also carries a client
    /// event cannot downgrade the reason.
    #[test]
    fn a_lane_one_rank_lost_is_a_typed_world_retirement() {
        let mut reports = Vec::new();
        for rank in 0..DEGREE {
            let mut lane = LaneReport::live(0, 0);
            lane.lost = rank == 2;
            lane.retire = rank == 2;
            reports.push(report(8, &[(0, lane)]));
        }
        let plan = plan_step(&reports);
        assert!(plan.lanes.is_empty());
        assert_eq!(plan.retire_reason(0), Some(RetireReason::Lost));
    }

    /// A lane one rank cannot fund is ended by the world at the same boundary,
    /// with the length reason, and its siblings stay live. The plan's cover
    /// trims the retired row and keeps the leader's chosen width, so every rank
    /// stages the same padded launch.
    #[test]
    fn one_ranks_pool_shortage_ends_the_lane_on_every_rank() {
        let mut reports = Vec::new();
        for rank in 0..DEGREE {
            let mut short = LaneReport::live(1, 0);
            short.pool_exhausted = rank == 1;
            let mut report = report(3, &[(0, LaneReport::live(0, 0)), (1, short)]);
            if rank == 0 {
                report.cover = vec![CoverGroup {
                    slots: vec![0, 1],
                    width: 2,
                }];
            }
            reports.push(report);
        }
        let plan = plan_step(&reports);
        assert_eq!(plan.lanes, vec![0], "only the funded sibling launches");
        assert_eq!(
            plan.retire_reason(1),
            Some(RetireReason::PoolExhausted),
            "one rank's shortage is the world's"
        );
        assert!(!plan.retires(0));
        assert_eq!(plan.cover.len(), 1, "the group survives the retirement");
        assert_eq!(plan.cover[0].slots, vec![0], "the retired row is trimmed");
        assert_eq!(plan.cover[0].width, 2, "the leader's chosen width is kept");
        assert_eq!(plan.prefixes.get(&0), Some(&0));
        assert!(!plan.prefixes.contains_key(&1));
    }

    /// The reason precedence keeps a lane another rank lost a typed failure:
    /// exhaustion must never turn it into a truncated success. A pool shortage
    /// outranks a client event, because the client is still there to receive
    /// the length.
    #[test]
    fn a_lost_lane_keeps_its_typed_retirement_over_pool_exhaustion() {
        let mut reports = Vec::new();
        for rank in 0..DEGREE {
            let mut lane = LaneReport::live(0, 0);
            lane.lost = rank == 1;
            lane.retire = rank == 2;
            lane.pool_exhausted = rank == 3;
            reports.push(report(4, &[(0, lane)]));
        }
        let plan = plan_step(&reports);
        assert_eq!(plan.retire_reason(0), Some(RetireReason::Lost));
        for (rank, entry) in reports.iter_mut().enumerate() {
            let mut lane = LaneReport::live(0, 0);
            lane.retire = rank == 2;
            lane.pool_exhausted = rank == 3;
            *entry = report(4, &[(0, lane)]);
        }
        let plan = plan_step(&reports);
        assert_eq!(plan.retire_reason(0), Some(RetireReason::PoolExhausted));
    }

    /// A wave where no rank names a lane is the world's idle boundary. The
    /// drained ranks keep posting this boundary until the last peer reaches
    /// it, so a lane-local empty set cannot strand the world on its timeout.
    #[test]
    fn the_plan_names_the_idle_boundary_only_when_every_rank_is_empty() {
        let empty = report(9, &[]);
        let plan = plan_step(&[empty.clone(), empty.clone()]);
        assert!(plan.world_idle);
        let mut busy = report(9, &[lane(0, 0)]);
        busy.lanes.get_mut(&0).unwrap().lost = true;
        let plan = plan_step(&[empty, busy]);
        assert!(!plan.world_idle, "one rank still holds a lane to retire");
    }

    fn decode1(width: usize) -> Option<String> {
        Some(format!("decode{width}"))
    }

    /// A four-rank wave that runs to completion. Every rank submits its own
    /// report each step; one of them is given a divergent local state at the
    /// step named by `divergence`. The ranks execute the returned plan's
    /// launches through the real launch gate with the plan's identities, so a
    /// plan that disagreed would poison the gate.
    fn run_wave(
        divergence: impl Fn(usize, u64, &mut StepReport) + Send + Sync + 'static,
        steps: u64,
    ) -> (Vec<Vec<PlannedLaunch>>, Arc<ember_cuda::LaunchGate>) {
        let divergence = Arc::new(divergence);
        let gate = ember_cuda::LaunchGate::new(DEGREE, Duration::from_secs(5));
        let board: Arc<StepBoard> = PlanBoard::new(DEGREE, Duration::from_secs(5), plan_step);
        let sequences = Arc::new(Mutex::new(vec![Vec::<PlannedLaunch>::new(); DEGREE]));
        let mut threads = Vec::new();
        for rank in 0..DEGREE {
            let gate = Arc::clone(&gate);
            let board = Arc::clone(&board);
            let sequences = Arc::clone(&sequences);
            let divergence = Arc::clone(&divergence);
            threads.push(std::thread::spawn(move || {
                let mut ordinal = 0u64;
                let mut launched = Vec::new();
                for step in 0..steps {
                    let mut report = report(step, &[lane(0, 0), lane(1, 0)]);
                    report.generation = 7;
                    for lane in report.lanes.values_mut() {
                        lane.prefetch = false;
                    }
                    report.cover = vec![CoverGroup {
                        slots: vec![0, 1],
                        width: 2,
                    }];
                    divergence(rank, step, &mut report);
                    let plan = board.report(rank, step, report).expect("a plan");
                    for launch in plan.launches(decode1) {
                        gate.wait(
                            rank,
                            ember_cuda::LaunchIdentity::new(
                                plan.generation,
                                ordinal,
                                &launch.graph,
                            ),
                            ember_cuda::BatchFingerprint::new_with_slots(
                                launch.slots.len(),
                                &[2],
                                &launch.slots,
                            ),
                        )
                        .expect("every rank executes the same planned launch");
                        ordinal += 1;
                        launched.push(launch);
                    }
                }
                sequences.lock().unwrap()[rank] = launched;
            }));
        }
        for thread in threads {
            thread.join().expect("a rank thread");
        }
        let sequences = sequences.lock().unwrap().clone();
        (sequences, gate)
    }

    /// Requirement 2 for the maintenance bullet: a rank given a divergent
    /// local snapshot state still executes exactly the same launches as its
    /// peers, the request's other lanes finish, and the identity check never
    /// fires.
    #[test]
    fn divergent_local_states_execute_one_planned_wave_and_finish() {
        let (sequences, gate) = run_wave(
            |rank, step, report| {
                if rank == 1 && step == 5 {
                    for lane in report.lanes.values_mut() {
                        lane.retire = true;
                    }
                }
                if rank == 3 {
                    report.backing_pages = Some(94_045);
                }
            },
            8,
        );
        assert!(!gate.is_aborted(), "the identity check must never fire");
        for sequence in &sequences {
            assert_eq!(sequence, &sequences[0]);
        }
        // The retirement at step 5 has no decode launch; every other step
        // launches one decode. A checkpoint is not a planned launch: the
        // session ladder's prefill split is staged outside the plan.
        assert_eq!(
            sequences[0]
                .iter()
                .filter(|launch| launch.kind == LaunchKind::Decode)
                .count(),
            7
        );
    }

    /// One report's divergence is not a request-level difference: the plan
    /// keeps the lanes and the request finishes even when a rank backs fewer
    /// pages and a rank's measured table is slower.
    #[test]
    fn a_slower_rank_and_a_fewer_page_rank_still_finish_the_wave() {
        let (sequences, gate) = run_wave(
            |rank, _step, report| {
                if rank == 0 {
                    report.backing_pages = Some(94_045);
                    report.costs = Some(DenseFallbackPolicy::seeded(1, 9_000, 2, 5_000));
                } else {
                    report.backing_pages = Some(94_063);
                    report.costs = Some(DenseFallbackPolicy::seeded(1, 6_000, 2, 7_000));
                }
            },
            4,
        );
        assert!(!gate.is_aborted());
        // One decode launch per step; a checkpoint is not a planned launch.
        assert_eq!(sequences[0].len(), 4);
        for sequence in &sequences {
            assert_eq!(sequence, &sequences[0]);
        }
    }

    /// The board is a departure barrier: step N+1 cannot start until every
    /// rank consumed step N. A rank that skips a step aborts with the typed
    /// reason instead of blocking the world until the timeout.
    #[test]
    fn the_board_orders_steps_and_refuses_a_skipped_one() {
        let board: Arc<StepBoard> = PlanBoard::new(2, Duration::from_secs(2), plan_step);
        let peer = {
            let board = Arc::clone(&board);
            std::thread::spawn(move || board.report(1, 0, report(0, &[lane(0, 0)])))
        };
        let first = board.report(0, 0, report(0, &[lane(0, 0)]));
        assert!(first.is_ok());
        peer.join().unwrap().expect("the peer reads step 0");
        let error = board
            .report(0, 2, report(2, &[lane(0, 0)]))
            .expect_err("step 1 was skipped");
        assert!(
            error.to_string().contains("skipped a plan boundary"),
            "{error}"
        );
        assert!(board.is_aborted());
    }

    /// An aborted board releases a waiter typed, never silently.
    #[test]
    fn an_abort_wakes_every_plan_waiter() {
        let board: Arc<StepBoard> = PlanBoard::new(2, Duration::from_secs(30), plan_step);
        let waiter = {
            let board = Arc::clone(&board);
            std::thread::spawn(move || board.report(0, 0, report(0, &[lane(0, 0)])))
        };
        std::thread::sleep(Duration::from_millis(20));
        board.abort("rank 1: CUDA_ERROR_ILLEGAL_ADDRESS");
        let error = waiter.join().unwrap().expect_err("the waiter is released");
        assert!(error.to_string().contains("rank 1"), "{error}");
    }

    /// A round nobody completes is a typed *wave* failure, not a board abort.
    /// The timed-out round's partial reports are dropped; a rank that reaches
    /// the key late answers the same typed failure instead of waiting out a
    /// second deadline; the next key is a fresh round decided once for every
    /// rank. This is what keeps the continuous front alive after one rank
    /// arrives at a wave boundary late (the acceptance replay's stop).
    #[test]
    fn a_plan_timeout_fails_one_wave_and_the_next_round_plans() {
        let board: Arc<StepBoard> = PlanBoard::new(2, Duration::from_millis(40), plan_step);
        let started = Instant::now();
        let timed_out = board
            .report(0, 7, report(7, &[lane(0, 0)]))
            .expect_err("rank 1 never reports wave 7");
        assert!(
            timed_out.downcast_ref::<PlanTimeout>().is_some(),
            "{timed_out}"
        );
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "the board deadline must fire: {:?}",
            started.elapsed()
        );
        assert!(
            !board.is_aborted(),
            "a wave timeout must not poison the world"
        );

        let late = board
            .report(1, 7, report(7, &[lane(0, 0)]))
            .expect_err("the failed round does not restart");
        assert!(late.downcast_ref::<PlanTimeout>().is_some(), "{late}");
        assert_eq!(
            late.to_string(),
            timed_out.to_string(),
            "every rank answers the same bytes for one wave"
        );

        let peer = {
            let board = Arc::clone(&board);
            std::thread::spawn(move || board.report(0, 8, report(8, &[lane(0, 0)])))
        };
        let plan = board
            .report(1, 8, report(8, &[lane(0, 0)]))
            .expect("the next key is a fresh round");
        let peer_plan = peer.join().unwrap().expect("the peer reads round 8");
        assert_eq!(*plan, *peer_plan, "one decision for the fresh round");
        assert!(!board.is_aborted());
    }

    /// A decided round is never failed for one rank. The decider holds the
    /// state mutex through `decide`, so a waiter whose deadline expires while
    /// the decision is running reacquires the mutex *after* the plan exists.
    /// The waiter must read that plan, not fail the round: otherwise rank A
    /// returns `PlanTimeout`, rank B launches the step for the same key, and
    /// the board aborts on the next key because A never incremented `readers`.
    ///
    /// This is the deterministic window: rank 0's 300 ms deadline fires while
    /// rank 1's 600 ms `decide` holds the mutex. Rank 1 has 290 ms to arrive,
    /// and a decision started in that time outlasts the deadline.
    #[test]
    fn a_decided_round_is_never_failed_for_a_late_waiter() {
        fn slow_plan_step(reports: &[StepReport]) -> StepPlan {
            std::thread::sleep(Duration::from_millis(600));
            plan_step(reports)
        }
        let board: Arc<StepBoard> = PlanBoard::new(2, Duration::from_millis(300), slow_plan_step);
        let first = {
            let board = Arc::clone(&board);
            std::thread::spawn(move || board.report(0, 7, report(7, &[lane(0, 0)])))
        };
        std::thread::sleep(Duration::from_millis(10));
        let second = {
            let board = Arc::clone(&board);
            std::thread::spawn(move || board.report(1, 7, report(7, &[lane(0, 0)])))
        };
        let first = first
            .join()
            .expect("the first rank thread")
            .expect("a decided round is read, not failed");
        let second = second
            .join()
            .expect("the deciding rank thread")
            .expect("the decider reads its own plan");
        assert_eq!(*first, *second, "one plan for the key on every rank");
        assert!(
            !board.is_aborted(),
            "a decided round is not a wave failure: {:?}",
            board.is_aborted()
        );

        // Both ranks consumed key 7, so key 8 is a fresh decided round rather
        // than the abort the pre-fix board reached (rank 0 never incremented
        // `readers`, so key 7 could not drain).
        let peer = {
            let board = Arc::clone(&board);
            std::thread::spawn(move || board.report(0, 8, report(8, &[lane(0, 0)])))
        };
        let plan = board
            .report(1, 8, report(8, &[lane(0, 0)]))
            .expect("the next key plans");
        let peer_plan = peer.join().expect("rank 0").expect("rank 0 reads key 8");
        assert_eq!(*plan, *peer_plan);
        assert!(!board.is_aborted());
    }

    /// The same rule with only the pre-fix API: a timed-out round must leave
    /// the board usable. This test compiles against current `main` (it names
    /// no new type) and fails there, because the first deadline sets the
    /// board's process-wide `aborted` flag and the next key cannot plan.
    #[test]
    fn a_board_deadline_leaves_the_next_round_usable() {
        let board: Arc<StepBoard> = PlanBoard::new(2, Duration::from_millis(40), plan_step);
        assert!(board.report(0, 7, report(7, &[lane(0, 0)])).is_err());
        assert!(
            !board.is_aborted(),
            "a wave timeout must not poison the board"
        );
        let peer = {
            let board = Arc::clone(&board);
            std::thread::spawn(move || board.report(1, 8, report(8, &[lane(0, 0)])))
        };
        let plan = board
            .report(0, 8, report(8, &[lane(0, 0)]))
            .expect("the next key is a fresh round");
        let peer_plan = peer.join().unwrap().expect("the peer reads round 8");
        assert_eq!(*plan, *peer_plan);
    }

    /// The same failure across the real four-rank world: a late rank costs its
    /// own wave, not the board. Every rank answers `PlanTimeout` for key 7 and
    /// the world plans key 8 together. On the pre-fix board rank 0's timeout
    /// aborted the board, so rank 1's key 7 and every later key returned
    /// "the launch plan aborted" and the front stopped.
    #[test]
    fn a_four_rank_world_plans_after_a_plan_timeout() {
        let world = crate::rank_group::RankWorld::with_gate_timeout(
            vec![0, 1, 2, 3],
            Duration::from_millis(40),
        )
        .expect("a four-rank test world");
        let timed_out = world
            .plan_step(0, 7, report(7, &[lane(0, 0)]))
            .expect_err("the other three ranks never reach wave 7");
        assert!(
            timed_out.downcast_ref::<PlanTimeout>().is_some(),
            "{timed_out}"
        );

        for rank in 1..DEGREE {
            let late = world
                .plan_step(rank, 7, report(7, &[lane(0, 0)]))
                .expect_err("the round already failed");
            assert!(late.downcast_ref::<PlanTimeout>().is_some(), "{late}");
            assert_eq!(late.to_string(), timed_out.to_string());
        }
        assert!(
            world.abort_reason().is_none(),
            "a plan timeout is not a world abort: {:?}",
            world.abort_reason()
        );

        let mut threads = Vec::new();
        for rank in 0..DEGREE {
            let world = Arc::clone(&world);
            threads.push(std::thread::spawn(move || {
                world.plan_step(rank, 8, report(8, &[lane(0, 0)]))
            }));
        }
        let plans: Vec<_> = threads
            .into_iter()
            .map(|thread| thread.join().unwrap().expect("round 8 plans"))
            .collect();
        for plan in &plans {
            assert_eq!(**plan, *plans[0], "every rank reads the same round 8 plan");
        }
        assert!(world.abort_reason().is_none());
    }

    /// The acceptance replay's shape: four ranks reach one boundary at
    /// staggered times while one rank is still inside a long prefill. The
    /// prefill is 164k tokens of ladder work (tens of seconds), not a step
    /// limit, so the peers must wait for its **progress**, not a 30 s clock.
    /// Every epoch the prefill publishes resets that rank's stall window; the
    /// wave plans, no rank answers `PlanTimeout`, and the world stays up.
    #[test]
    fn a_long_prefill_at_the_boundary_does_not_fail_the_wave() {
        let world = crate::rank_group::RankWorld::with_gate_timeout(
            vec![0, 1, 2, 3],
            Duration::from_millis(120),
        )
        .expect("a four-rank test world");
        let started = Instant::now();
        let mut threads = Vec::new();
        {
            let world = Arc::clone(&world);
            threads.push(std::thread::spawn(move || {
                // Rank 0 is inside the prefill when its peers reach the
                // boundary. Each tick is one rung of the ladder.
                for _ in 0..24 {
                    std::thread::sleep(Duration::from_millis(10));
                    world.progress(0);
                }
                world.plan_step(0, 7, report(7, &[lane(0, 0)]))
            }));
        }
        for rank in 1..DEGREE {
            let world = Arc::clone(&world);
            threads.push(std::thread::spawn(move || {
                // Staggered arrivals: the peers reach the boundary while rank
                // 0 is still prefilling, at 5/10/15 ms.
                std::thread::sleep(Duration::from_millis(5 * rank as u64));
                world.plan_step(rank, 7, report(7, &[lane(0, 0)]))
            }));
        }
        let plans: Vec<_> = threads
            .into_iter()
            .map(|thread| thread.join().expect("a rank thread"))
            .collect();
        let expected = plan_step(&vec![report(7, &[lane(0, 0)]); DEGREE]);
        for (rank, plan) in plans.into_iter().enumerate() {
            let plan = plan.unwrap_or_else(|error| {
                panic!("rank {rank} failed the boundary: {error:#}");
            });
            assert_eq!(*plan, expected);
        }
        assert!(
            started.elapsed() >= Duration::from_millis(200),
            "the boundary waited for the prefill: {:?}",
            started.elapsed()
        );
        assert!(
            world.abort_reason().is_none(),
            "a long prefill is not a world abort: {:?}",
            world.abort_reason()
        );
    }

    /// Sixty seconds of simulated serving at the plan seam. Six hundred
    /// boundaries stand for 100 ms each; every rank submits the same ordered
    /// step report, with a random 1-8-lane cohort, random local admission and
    /// prefill work, and five late-rank events of 0.2/0.5/0.9/1.5/2.5 s. The
    /// late rank publishes progress while it works, exactly as the serving
    /// seams do, so the bound is a dead-rank detector and not a step clock.
    ///
    /// Every round also carries the rank-local facts the one-plan-stream rule
    /// must world-agree: a lane the client abandoned on one rank, a restore
    /// one rank refused, and per-rank reserved spans (including two different
    /// non-zero spans for the same lane). Every rank must receive the same
    /// retirement set, the same **post-demotion** prefix for each surviving
    /// lane, and the same ordered launch list; the retirement set is the
    /// terminal decision (no frame for a client event, typed frames for a lost
    /// lane and a refused restore), compared on every rank.
    ///
    /// Wall time in CI is ~8 s (five real late events plus 600 rounds of 0-3 ms
    /// local work); the simulated window is 60 s. A `PlanTimeout`, a mismatched
    /// plan, or a world abort fails the test with the round and rank.
    #[test]
    fn a_sixty_second_soak_of_staggered_plan_rounds_has_no_timeout() {
        // The ordered plan a rank received: round, live slots, executed
        // prefixes, terminal decisions and launches.
        type Seen = (
            u64,
            Vec<i64>,
            BTreeMap<i64, usize>,
            Vec<(i64, &'static str)>,
            Vec<PlannedLaunch>,
        );
        const ROUNDS: u64 = 600;
        const SIMULATED_STEP_MS: u64 = 100;
        const LATE_MS: [u64; 5] = [200, 500, 900, 1_500, 2_500];
        let world = crate::rank_group::RankWorld::with_gate_timeout(
            vec![0, 1, 2, 3],
            Duration::from_millis(400),
        )
        .expect("a four-rank test world");
        let plans = Arc::new(std::sync::Mutex::new(vec![Vec::<Seen>::new(); DEGREE]));
        std::thread::scope(|scope| {
            for rank in 0..DEGREE {
                let world = Arc::clone(&world);
                let plans = Arc::clone(&plans);
                scope.spawn(move || {
                    // A fixed, rank-independent lane count per round: every
                    // rank reports the same cohort, as the front delivers it.
                    let late_at = |round: u64| {
                        (0..LATE_MS.len()).find(|index| round == 31 + *index as u64 * 113)
                    };
                    let mut seen = Vec::with_capacity(ROUNDS as usize);
                    for round in 0..ROUNDS {
                        let lanes = 1 + (soak_hash(round) % 8) as usize;
                        let lane_count = lanes as i64;
                        // Rank-local events, chosen with the same hash on
                        // every rank so each report names the same lane.
                        let gone_rank = (soak_hash(round ^ 0x51) as usize) % DEGREE;
                        let gone_slot = (soak_hash(round ^ 0x52) % lanes as u64) as i64;
                        let refused_rank = (soak_hash(round ^ 0x61) as usize) % DEGREE;
                        let refused_slot = (soak_hash(round ^ 0x62) % lanes as u64) as i64;
                        let mut lane_set: Vec<(i64, LaneReport)> = Vec::with_capacity(lanes);
                        let mut admission = AdmissionReport::default();
                        for slot in 0..lane_count {
                            let mut report_lane =
                                LaneReport::live(slot, soak_prefix(round, slot, rank));
                            if slot == gone_slot && rank == gone_rank {
                                report_lane.retire = true;
                            }
                            admission.hits.insert(
                                LaneKey::new(7, slot as usize),
                                soak_hit(round, slot, rank),
                            );
                            lane_set.push((slot, report_lane));
                        }
                        let mut step_report = report(round, &lane_set);
                        step_report.admission = admission;
                        if rank == refused_rank {
                            step_report.restore_refused.insert(refused_slot);
                        }
                        if rank == 0 {
                            // The leader's cover names every reported row; a
                            // retired row is trimmed from the group, not the
                            // whole cover.
                            step_report.cover = vec![CoverGroup {
                                slots: (0..lane_count).collect(),
                                width: lanes,
                            }];
                        }
                        let work_ms = soak_hash(round ^ (rank as u64 + 1)) % 3;
                        let late_ms = late_at(round).map_or(0, |index| {
                            if rank == DEGREE - 1 {
                                LATE_MS[index]
                            } else {
                                0
                            }
                        });
                        if late_ms > 0 {
                            // A long admission/prefill: publish an epoch every
                            // 5 ms. The peers' wait must follow this rank's
                            // progress, not fail at a clock.
                            let until = Instant::now() + Duration::from_millis(late_ms);
                            while Instant::now() < until {
                                std::thread::sleep(Duration::from_millis(5));
                                world.progress(rank);
                            }
                        } else {
                            std::thread::sleep(Duration::from_millis(work_ms));
                            if work_ms > 0 {
                                world.progress(rank);
                            }
                        }
                        // Staggered arrival at the boundary: a peer that is
                        // already there waits for this rank.
                        std::thread::sleep(Duration::from_millis(rank as u64));
                        let plan = world
                            .plan_step(rank, round + 1, step_report)
                            .unwrap_or_else(|error| {
                                panic!(
                                    "rank {rank} round {round} ({} ms simulated): {error:#}",
                                    round * SIMULATED_STEP_MS
                                )
                            });
                        // The admission decision and the executed prefix are
                        // world facts, even though only the reporting ranks
                        // reserved the spans.
                        for slot in 0..lane_count {
                            let decision = soak_decision(round, slot);
                            assert_eq!(
                                plan.admission.restore(LaneKey::new(7, slot as usize)),
                                decision,
                                "rank {rank} round {round} slot {slot}: admission"
                            );
                            if slot == gone_slot || slot == refused_slot {
                                continue;
                            }
                            assert_eq!(
                                plan.prefix(slot),
                                Some(decision.flatten().unwrap_or(0)),
                                "rank {rank} round {round} slot {slot}: the plan \
                                 names the post-demotion prefix"
                            );
                        }
                        let refused_reason = if gone_slot == refused_slot {
                            RetireReason::RestoreRefused
                        } else {
                            RetireReason::Client
                        };
                        assert_eq!(
                            plan.retire.get(&refused_slot),
                            Some(&RetireReason::RestoreRefused),
                            "rank {rank} round {round}: the refused restore retires"
                        );
                        assert_eq!(
                            plan.retire.get(&gone_slot),
                            Some(&refused_reason),
                            "rank {rank} round {round}: the client event retires"
                        );
                        assert!(
                            !plan.launches_lane(refused_slot) && !plan.launches_lane(gone_slot),
                            "rank {rank} round {round}: a retired lane is not launched"
                        );
                        let terminal = soak_terminal(&plan);
                        let launches = plan.launches(|width| Some(format!("decode{width}")));
                        // A cover names the leader's groups; a rank with no
                        // live row launches nothing, and every rank reads the
                        // same list.
                        assert_eq!(
                            launches
                                .iter()
                                .map(|launch| launch.slots.len())
                                .sum::<usize>(),
                            plan.lanes.len(),
                            "rank {rank} round {round}: the launch list covers every live row"
                        );
                        seen.push((
                            round,
                            plan.lanes.clone(),
                            plan.prefixes.clone(),
                            terminal,
                            launches,
                        ));
                    }
                    plans.lock().unwrap()[rank] = seen;
                });
            }
        });
        let plans = plans.lock().unwrap();
        for rank in 1..DEGREE {
            assert_eq!(
                plans[rank], plans[0],
                "rank {rank} executed a different ordered plan stream, prefix map, \
                 terminal decision or launch list"
            );
        }
        assert_eq!(plans[0].len(), ROUNDS as usize);
        assert!(
            world.abort_reason().is_none(),
            "the soak aborted the world: {:?}",
            world.abort_reason()
        );
        // The simulated window: 600 boundaries at 100 ms each.
        assert_eq!(ROUNDS * SIMULATED_STEP_MS, 60_000);
    }

    /// The stall bound still does its one job: a rank that publishes no
    /// progress for the window is dead, and the wave fails typed without
    /// poisoning the board.
    #[test]
    fn a_silent_rank_is_still_a_plan_timeout() {
        let world = crate::rank_group::RankWorld::with_gate_timeout(
            vec![0, 1, 2, 3],
            Duration::from_millis(40),
        )
        .expect("a four-rank test world");
        let started = Instant::now();
        let error = world
            .plan_step(0, 7, report(7, &[lane(0, 0)]))
            .expect_err("ranks 1-3 never report and never publish progress");
        assert!(error.downcast_ref::<PlanTimeout>().is_some(), "{error:#}");
        assert!(
            started.elapsed() >= Duration::from_millis(35),
            "the dead-rank bound must not fire early: {:?}",
            started.elapsed()
        );
        assert!(
            world.abort_reason().is_none(),
            "a dead-rank timeout is a wave failure, not a world abort"
        );
    }

    /// A progress clock is per rank: one missing rank that keeps prefilling
    /// must not extend a **different** missing rank's stall window and hide a
    /// dead rank.
    #[test]
    fn a_busy_peer_does_not_hide_a_dead_rank() {
        let clock = ProgressClock::new(DEGREE);
        let board: Arc<StepBoard> = PlanBoard::with_progress(
            DEGREE,
            Duration::from_millis(60),
            plan_step,
            Some(Arc::clone(&clock)),
        );
        let started = Instant::now();
        let busy = {
            let board = Arc::clone(&board);
            std::thread::spawn(move || {
                // Rank 3's report is missing, but it is still working.
                for _ in 0..30 {
                    std::thread::sleep(Duration::from_millis(10));
                    clock.note(3);
                }
                board.report(3, 7, report(7, &[lane(0, 0)]))
            })
        };
        let error = board
            .report(0, 7, report(7, &[lane(0, 0)]))
            .expect_err("rank 2 is silent; rank 3's progress cannot mask it");
        assert!(error.downcast_ref::<PlanTimeout>().is_some(), "{error:#}");
        assert!(
            started.elapsed() < Duration::from_millis(200),
            "the dead rank is caught at its own bound: {:?}",
            started.elapsed()
        );
        assert!(
            !board.is_aborted(),
            "the board stays usable after a dead-rank wave"
        );
        let _ = busy.join().expect("the busy rank thread");
    }

    /// A one-rank board is the single-rank planner: no world, no rendezvous.
    #[test]
    fn a_one_rank_board_matches_the_pure_planner() {
        let board: Arc<StepBoard> = PlanBoard::new(1, Duration::from_secs(1), plan_step);
        let one = report(0, &[lane(0, 0)]);
        let planned = board.report(0, 0, one.clone()).unwrap();
        assert_eq!(*planned, plan_step(&[one]));
    }

    /// `plan_step` is deterministic: submission order does not choose a
    /// different plan, so the same reports decide the same launches.
    #[test]
    fn the_plan_is_a_pure_function_of_the_reports() {
        let mut reports = Vec::new();
        for rank in 0..DEGREE {
            let mut lane = LaneReport::live(0, 0);
            lane.prefetch = rank % 2 == 0;
            let mut report = report(11, &[(0, lane)]);
            report.prefetch_graph = Some("decode1".to_string());
            report.backing_pages = Some(1000 + rank as u64);
            report.costs = Some(DenseFallbackPolicy::seeded(
                1,
                6_000 + rank as u64,
                2,
                7_000,
            ));
            reports.push(report);
        }
        let forward = plan_step(&reports);
        let mut reversed = reports.clone();
        reversed.reverse();
        let backward = plan_step(&reversed);
        assert_eq!(forward.lanes, backward.lanes);
        assert_eq!(forward.retire, backward.retire);
        assert_eq!(forward.prefixes, backward.prefixes);
        assert_eq!(forward.backing_pages, backward.backing_pages);
        // Order chooses the leader's timing inputs only.
        assert_ne!(forward.costs, backward.costs);
    }

    /// A joining lane is in the plan's lane set but not in the decode cover;
    /// the cover still names the decode groups and the plan can build the
    /// ordered launch list. The cover is a subset of the lanes, not all of
    /// them.
    #[test]
    fn a_joining_lane_does_not_remove_the_planned_cover() {
        let mut reports = Vec::new();
        for _ in 0..DEGREE {
            let mut decode = LaneReport::live(0, 0);
            decode.prefetch = false;
            let mut joining = LaneReport::live(2, 0);
            joining.prefetch = false;
            let mut report = report(2, &[(0, decode), (2, joining)]);
            report.cover = vec![CoverGroup {
                slots: vec![0],
                width: 1,
            }];
            reports.push(report);
        }
        let plan = plan_step(&reports);
        assert_eq!(plan.lanes, vec![0, 2]);
        assert_eq!(plan.groups(), vec![1]);
        assert_eq!(
            plan.launches(decode1),
            vec![PlannedLaunch {
                kind: LaunchKind::Decode,
                graph: "decode1".to_string(),
                slots: vec![0],
            }]
        );
    }

    /// A rank that submits twice for one undecided step is a typed protocol
    /// error, not a panic on the missing report.
    #[test]
    fn a_duplicate_report_is_refused_before_the_decision() {
        // A three-rank board with two silent ranks: the first submission stays
        // undecided, so the duplicate arrives before the decision.
        let board: Arc<StepBoard> = PlanBoard::new(3, Duration::from_secs(30), plan_step);
        let first = {
            let board = Arc::clone(&board);
            std::thread::spawn(move || board.report(0, 0, report(0, &[lane(0, 0)])))
        };
        std::thread::sleep(Duration::from_millis(20));
        let error = board
            .report(0, 0, report(0, &[lane(0, 0)]))
            .expect_err("a duplicate submission is refused");
        assert!(error.to_string().contains("twice"), "{error}");
        board.abort("test complete");
        assert!(first.join().expect("the first waiter").is_err());
    }

    /// The lane filter is the plan's: a slot in the plan is launched by every
    /// rank, a slot outside it is retired. This is the property the serving
    /// path applies to its local live vector.
    #[test]
    fn the_plan_names_the_rows_of_every_launch() {
        let plan = StepPlan {
            generation: 1,
            step: 2,
            lanes: vec![0, 3],
            cover: vec![CoverGroup {
                slots: vec![0, 3],
                width: 4,
            }],
            ..StepPlan::default()
        };
        assert!(plan.launches_lane(0));
        assert!(!plan.launches_lane(1));
        assert_eq!(
            plan.launches(decode1),
            vec![PlannedLaunch {
                kind: LaunchKind::Decode,
                graph: "decode4".to_string(),
                slots: vec![0, 3],
            },]
        );
        assert!(!plan.retires(0));
    }

    /// Attach a joining lane's prefill state to a report. `window` is the next
    /// rung's `[start, end`; the cost is the shared measured table's.
    fn prefilling(
        mut report: StepReport,
        entries: &[(i64, usize, usize, u64, Option<(usize, usize)>)],
    ) -> StepReport {
        for &(slot, prompt_len, prefix_len, waited_us, window) in entries {
            report
                .lanes
                .entry(slot)
                .or_insert_with(|| LaneReport::live(slot, prefix_len));
            report.prefill.insert(
                slot,
                PrefillReport {
                    prompt_len,
                    prefix_len,
                    launched: 0,
                    mtp: None,
                    held: false,
                    ahead: [None; PREFILL_AHEAD_RUNGS],
                    waited_us,
                    next: window.map(|(start, end)| PrefillWindow {
                        start,
                        end,
                        cost_us: crate::continuous::prefill_launch_cost_us(
                            end.saturating_sub(start),
                        ),
                    }),
                },
            );
        }
        report
    }

    /// One report per rank, with a one-lane decode cover on slot 0.
    fn covered_reports(
        step: u64,
        entries: &[(i64, usize, usize, u64, Option<(usize, usize)>)],
    ) -> Vec<StepReport> {
        (0..DEGREE)
            .map(|_| {
                let mut report = report(step, &[lane(0, 0)]);
                report.cover = vec![CoverGroup {
                    slots: vec![0],
                    width: 1,
                }];
                prefilling(report, entries)
            })
            .collect()
    }

    /// One report per rank with `rows` decoding lanes in one cover group and
    /// one joining lane at slot `rows`. The cover's exact width prices the
    /// step (1, 2 and 4 rows are seeded in `decode_cover`).
    pub(super) fn reports_with_decoding_rows(
        step: u64,
        rows: usize,
        window: (usize, usize),
    ) -> Vec<StepReport> {
        let join = rows as i64;
        (0..DEGREE)
            .map(|_| {
                let mut lanes: Vec<(i64, LaneReport)> = (0..join)
                    .map(|slot| (slot, LaneReport::live(slot, 0)))
                    .collect();
                lanes.push((join, LaneReport::live(join, 0)));
                let mut report = report(step, &lanes);
                report.cover = vec![CoverGroup {
                    slots: (0..join).collect(),
                    width: rows,
                }];
                prefilling(report, &[(join, window.1, 0, 9_000, Some(window))])
            })
            .collect()
    }

    /// The class order is the launch order: a 40 k-resident hit's turn is
    /// selected before a 400 k giant's, and the hit's smaller measured launch
    /// fits the decode stall budget the giant's does not.
    #[test]
    fn a_hit_turn_is_planned_before_a_cold_giant() {
        let reports = covered_reports(
            1,
            &[
                (1, 45_000, 40_000, 9_000, Some((40_000, 40_512))),
                (2, 400_000, 0, 1_000, Some((0, 2_048))),
            ],
        );
        let plan = plan_step(&reports);
        let work = plan.work.expect("a prefill decision");
        assert_eq!(work.classes.get(&1), Some(&LaneClass::InteractiveHit));
        assert_eq!(work.classes.get(&2), Some(&LaneClass::Giant));
        assert_eq!(work.prefill.len(), 1, "{work:?}");
        assert_eq!(work.prefill[0].slot, 1, "the hit is the one turn");
        assert_eq!(work.budget.prefill_tokens, 512);
        assert!(work.budget.stall_us < 150_000);
    }

    /// Every fourth boundary reserves one launch for a waiting giant, so a
    /// queue of hits cannot starve it; the other boundaries serve the hits.
    #[test]
    fn a_giant_is_served_once_every_four_boundaries() {
        for step in 0..8u64 {
            let reports = covered_reports(
                step,
                &[
                    (1, 45_000, 40_000, 9_000, Some((40_000, 40_512))),
                    (2, 400_000, 0, 1_000, Some((0, 2_048))),
                ],
            );
            let plan = plan_step(&reports);
            let work = plan.work.expect("a prefill decision");
            let slots: Vec<i64> = work.prefill.iter().map(|turn| turn.slot).collect();
            if step % GIANT_TURN_EVERY == 0 {
                assert_eq!(slots.first(), Some(&2), "step {step}: the giant's credit");
            } else {
                assert_eq!(
                    slots,
                    vec![1],
                    "step {step}: the hit advances, the giant waits"
                );
            }
        }
    }

    /// The share spends the rung's wall time on decode steps instead of
    /// narrowing the rung: the 1024-token turn stays and the plan carries
    /// 13/12/10 steps at s=0.5 and 41/36/30 at s=0.75 for 1/2/4 decoding rows.
    /// Unset is one step, the pre-change sequence.
    #[test]
    fn the_share_prices_decode_steps_after_the_same_1024_rung() {
        for (rows, half, three_quarters) in [(1, 13, 41), (2, 12, 36), (4, 10, 30)] {
            let reports = reports_with_decoding_rows(1, rows, (0, 1_024));
            let off = crate::decode_share::with_decode_share(None, || {
                plan_step(&reports).work.expect("a prefill decision")
            });
            assert_eq!(off.prefill.len(), 1, "{rows} rows: one join rung");
            assert_eq!(
                (off.prefill[0].start, off.prefill[0].end),
                (0, 1_024),
                "{rows} rows: the rung is not narrowed"
            );
            assert_eq!(off.decode_steps, 1, "{rows} rows: unset is one step");

            for (share, expected) in [(500_000u32, half), (750_000, three_quarters)] {
                let work = crate::decode_share::with_decode_share(Some(share), || {
                    plan_step(&reports).work.expect("a prefill decision")
                });
                assert_eq!(work.prefill.len(), 1, "{rows} rows, share {share}");
                assert_eq!(
                    (work.prefill[0].start, work.prefill[0].end),
                    (0, 1_024),
                    "{rows} rows, share {share}: the wide rung stays"
                );
                assert_eq!(
                    work.decode_steps, expected,
                    "{rows} rows, share {share}: the share's step count"
                );
            }
        }
    }

    /// The default cover also names the joining lane, so a four-row cohort
    /// plus one joiner prices a padded width-16 launch (17.65 ms), not the
    /// exact four-row 8.78 ms. The share stays a ceiling: five steps at s=0.5
    /// and fifteen at s=0.75. The step count is lower than the exact-cover
    /// table for the same reason the prefill budget is.
    #[test]
    fn a_cover_naming_the_joining_lane_prices_its_padded_step() {
        let rows = 4i64;
        let reports: Vec<StepReport> = (0..DEGREE)
            .map(|_| {
                let mut lanes: Vec<(i64, LaneReport)> = (0..rows)
                    .map(|slot| (slot, LaneReport::live(slot, 0)))
                    .collect();
                lanes.push((rows, LaneReport::live(rows, 0)));
                let mut report = report(1, &lanes);
                report.cover = vec![CoverGroup {
                    slots: (0..=rows).collect(),
                    width: 16,
                }];
                prefilling(report, &[(rows, 25_000, 0, 9_000, Some((0, 1_024)))])
            })
            .collect();
        for (share, expected) in [(500_000u32, 5), (750_000, 15)] {
            let work = crate::decode_share::with_decode_share(Some(share), || {
                plan_step(&reports).work.expect("a prefill decision")
            });
            assert_eq!(
                work.decode_steps, expected,
                "the width-16 cover prices 17.65 ms per step at share {share}"
            );
        }
    }

    /// A joiner admitted for the starvation bound gets a turn even when the
    /// selected hit already spent the stall budget. Unset share keeps the
    /// pre-change selection: only the first turn runs.
    #[test]
    fn a_two_second_joiner_is_selected_when_the_share_is_set() {
        let reports = covered_reports(
            1,
            &[
                (1, 45_000, 40_000, 9_000, Some((40_000, 40_512))),
                (
                    2,
                    20_000,
                    0,
                    crate::decode_share::STARVATION_BOUND_US,
                    Some((0, 1_024)),
                ),
            ],
        );
        let off = crate::decode_share::with_decode_share(None, || {
            plan_step(&reports).work.expect("a prefill decision")
        });
        assert_eq!(
            off.prefill.iter().map(|turn| turn.slot).collect::<Vec<_>>(),
            vec![1],
            "unset keeps the first turn only"
        );
        let on = crate::decode_share::with_decode_share(Some(500_000), || {
            plan_step(&reports).work.expect("a prefill decision")
        });
        assert_eq!(
            on.prefill.iter().map(|turn| turn.slot).collect::<Vec<_>>(),
            vec![1, 2],
            "the starved joiner's 1024 rung is not skipped"
        );
    }

    /// A lane that has already launched rungs yields to one that has not: a
    /// long ladder cannot take every boundary's single turn. Both lanes are
    /// cold here, so class order does not decide it.
    #[test]
    fn a_lane_that_has_not_advanced_goes_before_one_that_has() {
        let mut reports = covered_reports(
            1,
            &[
                (1, 20_000, 0, 9_000, Some((0, 1_024))),
                (2, 20_000, 0, 1_000, Some((0, 1_024))),
            ],
        );
        for report in &mut reports {
            report.prefill.get_mut(&2).unwrap().launched = 5;
        }
        let plan = plan_step(&reports);
        let work = plan.work.expect("a prefill decision");
        assert_eq!(work.prefill[0].slot, 1, "the less-advanced lane goes first");
        // The two 1024-token launches (178 ms) exceed the 1-lane stall budget,
        // so only the first is selected; the older lane waits its turn.
        assert_eq!(work.prefill.len(), 1);
    }

    /// A drained world has no decode lane to stall: every joining lane's whole
    /// ladder is the step, listed in class order, and the budget does not bind.
    #[test]
    fn a_drained_world_lists_every_ladder_in_class_order() {
        let reports: Vec<StepReport> = (0..DEGREE)
            .map(|_| {
                prefilling(
                    report(1, &[lane(1, 40_000), lane(2, 0)]),
                    &[
                        (1, 45_000, 40_000, 9_000, Some((40_000, 40_512))),
                        (2, 400_000, 0, 1_000, Some((0, 2_048))),
                    ],
                )
            })
            .collect();
        let plan = plan_step(&reports);
        let work = plan.work.expect("a prefill decision");
        assert!(work.drained);
        let slots: Vec<i64> = work.prefill.iter().map(|turn| turn.slot).collect();
        assert_eq!(
            slots,
            vec![1, 2],
            "the hit's ladder runs before the giant's"
        );
        assert_eq!(work.budget.stall_us, 0, "no decode lane is stalled");
        assert_eq!(work.budget.decode_rows, 0);
    }

    /// A ladder every rank finished is `ready`, never a turn: the serving path
    /// adopts it after this plan, and the plan names no launch for it.
    #[test]
    fn a_finished_ladder_is_ready_and_not_a_turn() {
        let reports: Vec<StepReport> = (0..DEGREE)
            .map(|_| {
                prefilling(
                    report(1, &[lane(1, 40_000)]),
                    &[(1, 45_000, 40_000, 9_000, None)],
                )
            })
            .collect();
        let plan = plan_step(&reports);
        let work = plan.work.expect("a readiness decision");
        assert!(work.prefill.is_empty());
        assert_eq!(work.ready, vec![1]);
        assert!(work.waiting.is_empty(), "a finished ladder is not waiting");
    }

    /// A step with no joining lane carries no work at all, so the no-join path
    /// is byte-identical to the plan.
    #[test]
    fn a_step_with_no_joining_lane_carries_no_work() {
        let mut reports = Vec::new();
        for _ in 0..DEGREE {
            let mut report = report(1, &[lane(0, 0)]);
            report.cover = vec![CoverGroup {
                slots: vec![0],
                width: 1,
            }];
            reports.push(report);
        }
        let plan = plan_step(&reports);
        assert!(plan.work.is_none());
    }

    /// The ranks must stage the same rung. One rank's different end is a typed
    /// step failure, never a turn on the peers.
    #[test]
    fn a_divergent_prefill_window_fails_the_step() {
        let mut reports = covered_reports(1, &[(1, 45_000, 40_000, 9_000, Some((40_000, 40_512)))]);
        reports[2]
            .prefill
            .get_mut(&1)
            .unwrap()
            .next
            .as_mut()
            .unwrap()
            .end = 40_510;
        let plan = plan_step(&reports);
        assert_eq!(
            plan.failure,
            Some(StepFailure::Prefill(PrefillFailure::Window { slot: 1 }))
        );
        assert!(plan.work.is_none(), "a failed plan carries no turn list");
    }

    /// A lane a rank does not report as prefilling has already been adopted
    /// there; a turn on the peers would launch a shape it cannot pair. The
    /// design's remedy is a world retirement, not a turn and not a wave
    /// failure: every rank ends the lane with the typed `lane_retired` frame.
    #[test]
    fn a_partial_prefill_lane_is_retired_on_every_rank() {
        let mut reports = covered_reports(1, &[(1, 45_000, 40_000, 9_000, Some((40_000, 40_512)))]);
        reports[3].prefill.remove(&1);
        let plan = plan_step(&reports);
        assert_eq!(plan.retire.get(&1), Some(&RetireReason::Lost));
        assert!(!plan.launches_lane(1));
        assert!(
            plan.work.is_none(),
            "no turn is planned for the retired lane"
        );
    }

    /// A ladder that completed on one rank while that rank holds a world fact
    /// is not a world-ready lane: the peers may already have adopted it. The
    /// plan neither retires it (the fact is applied at a later plan) nor names
    /// a turn for it; it names the slot as waiting so the serving path keeps
    /// it joining after it applies the fact.
    #[test]
    fn a_held_completed_lane_is_not_retired_and_not_ready() {
        let mut reports = covered_reports(1, &[(1, 45_000, 40_000, 9_000, None)]);
        reports[0].prefill.get_mut(&1).unwrap().held = true;
        for report in reports.iter_mut().skip(1) {
            report.prefill.remove(&1);
        }
        let plan = plan_step(&reports);
        assert!(!plan.retires(1), "a held lane is not lost");
        assert_eq!(plan.retire.get(&1), None);
        let work = plan.work.expect("a work decision");
        assert!(work.prefill.is_empty());
        assert!(work.ready.is_empty());
        assert_eq!(work.waiting, vec![1], "the plan names the wait explicitly");
    }

    /// A joining lane's ladder is staged before the plan. When the ranks
    /// reserved the same span, the plan restores it: the turn starts at the
    /// cache's prefix, so only the suffix is prefilled.
    #[test]
    fn a_hit_join_is_planned_from_the_cached_prefix() {
        let mut reports =
            covered_reports(1, &[(1, 165_000, 164_000, 9_000, Some((164_000, 164_512)))]);
        for report in &mut reports {
            report
                .admission
                .hits
                .insert(LaneKey::new(report.generation, 1), Some(164_000));
        }
        let plan = plan_step(&reports);
        assert_eq!(plan.failure, None);
        assert_eq!(
            plan.prefix(1),
            Some(164_000),
            "the world-agreed span is the ladder's start"
        );
        let work = plan.work.expect("a prefill decision");
        assert!(work.restage.is_empty());
        assert_eq!(work.prefill.len(), 1);
        assert_eq!(work.prefill[0].slot, 1);
        assert_eq!(
            (work.prefill[0].start, work.prefill[0].end),
            (164_000, 164_512),
            "only the suffix is staged"
        );
        assert_eq!(
            work.classes.get(&1),
            Some(&LaneClass::InteractiveHit),
            "a 1 k suffix on a 164 k resident prefix is the interactive class"
        );
    }

    /// A join no rank could restore runs the full ladder from token zero: the
    /// miss is the shape every rank can execute.
    #[test]
    fn a_miss_join_is_planned_from_token_zero() {
        let mut reports = covered_reports(1, &[(1, 165_000, 0, 9_000, Some((0, 1_024)))]);
        for report in &mut reports {
            report
                .admission
                .hits
                .insert(LaneKey::new(report.generation, 1), None);
        }
        let plan = plan_step(&reports);
        assert_eq!(plan.prefix(1), Some(0));
        let work = plan.work.expect("a prefill decision");
        assert_eq!(work.prefill[0].start, 0);
        assert!(work.restage.is_empty());
        assert_eq!(plan.admission.restore(LaneKey::new(7, 1)), Some(None));
    }

    /// One rank missed the prefix the others reserved. The world demotes the
    /// lane to token zero (`plan_admission`), and the plan marks it for a
    /// re-stage instead of launching a suffix rung its peers did not stage: the
    /// hit ranks' ladders start at 164 k, the miss rank's at zero. The next
    /// plan prices the miss ladder's first rung; that is the two-boundary
    /// handshake.
    #[test]
    fn a_disagreeing_restored_prefix_is_demoted_and_restaged() {
        let mut reports =
            covered_reports(1, &[(1, 165_000, 164_000, 9_000, Some((164_000, 164_512)))]);
        // The world's admission reports, then rank 1's local miss: the same
        // lane, a different reserved span.
        for (rank, report) in reports.iter_mut().enumerate() {
            let hit = (rank != 1).then_some(164_000);
            report
                .admission
                .hits
                .insert(LaneKey::new(report.generation, 1), hit);
            if rank == 1 {
                report.lanes.get_mut(&1).unwrap().prefix_len = 0;
                let view = report.prefill.get_mut(&1).unwrap();
                view.prefix_len = 0;
                view.next = Some(PrefillWindow {
                    start: 0,
                    end: 1_024,
                    cost_us: crate::continuous::prefill_launch_cost_us(1_024),
                });
            }
        }
        let plan = plan_step(&reports);
        assert_eq!(plan.failure, None, "a demotion is not a step failure");
        assert_eq!(
            plan.admission.restore(LaneKey::new(7, 1)),
            Some(None),
            "one rank's disagreement is the world miss"
        );
        assert_eq!(
            plan.prefix(1),
            Some(0),
            "the plan names the miss the re-staged ladder runs"
        );
        let work = plan.work.expect("a work decision");
        assert!(work.prefill.is_empty(), "no rank launches a divergent rung");
        assert_eq!(work.restage, vec![1]);
        assert!(work.ready.is_empty());
        assert_eq!(work.classes.get(&1), Some(&LaneClass::Giant));
    }

    /// The speculative restore state is part of the admission decision: the
    /// same token span on two ranks is not the same restore when the block
    /// base, Engram rows or positions differ. The world runs the miss and the
    /// serving path re-stages the lane, exactly as it does for a prefix miss.
    #[test]
    fn a_disagreeing_mtp_state_is_demoted_and_restaged() {
        let slot = 1i64;
        let state = MtpState {
            state_slot: 1,
            execution_rows: 8,
            engram_rows: 96,
            positions: (164_000, 164_512),
        };
        let mut reports = covered_reports(
            1,
            &[(slot, 165_000, 164_000, 9_000, Some((164_000, 164_512)))],
        );
        for (rank, report) in reports.iter_mut().enumerate() {
            let key = LaneKey::new(report.generation, slot as usize);
            report.admission.hits.insert(key, Some(164_000));
            // Rank 2 staged a different Engram row window for the same prefix:
            // the device shape, not the token count, disagrees.
            report.admission.mtp.insert(
                key,
                Some(MtpState {
                    engram_rows: if rank == 2 { 64 } else { 96 },
                    ..state
                }),
            );
            report.prefill.get_mut(&slot).unwrap().mtp = Some(state);
        }
        let plan = plan_step(&reports);
        assert_eq!(plan.failure, None, "an unlaunched mismatch is a demotion");
        assert_eq!(
            plan.admission.restore(LaneKey::new(7, slot as usize)),
            Some(None),
            "the MTP state disagreement is a world miss"
        );
        assert_eq!(plan.prefix(slot), Some(0));
        let work = plan.work.expect("a work decision");
        assert!(work.prefill.is_empty());
        assert_eq!(work.restage, vec![slot]);
    }

    /// A state disagreement the plan could not see before a rung launched has
    /// no repair: two in-flight device shapes cannot be re-staged.
    #[test]
    fn a_divergent_mtp_state_after_a_launch_fails_the_step() {
        let slot = 1i64;
        let state = MtpState {
            state_slot: 1,
            execution_rows: 8,
            engram_rows: 96,
            positions: (40_512, 41_024),
        };
        let mut reports =
            covered_reports(1, &[(slot, 45_000, 40_000, 9_000, Some((40_512, 41_024)))]);
        for report in reports.iter_mut() {
            let key = LaneKey::new(report.generation, slot as usize);
            report.admission.hits.insert(key, Some(40_000));
            report.admission.mtp.insert(key, Some(state));
            report.prefill.get_mut(&slot).unwrap().mtp = Some(state);
        }
        reports[1].prefill.get_mut(&slot).unwrap().mtp = Some(MtpState {
            state_slot: 9,
            ..state
        });
        for report in reports.iter_mut().skip(1) {
            report.prefill.get_mut(&slot).unwrap().launched = 1;
        }
        let plan = plan_step(&reports);
        assert_eq!(
            plan.failure,
            Some(StepFailure::Prefill(PrefillFailure::Mtp { slot }))
        );
        assert!(plan.work.is_none());
    }

    /// A prefix disagreement after a rung launched has two in-flight shapes and
    /// no repair: the step fails typed rather than re-staging a ladder the
    /// peers have already advanced.
    #[test]
    fn a_divergent_restored_prefix_after_a_launch_fails_the_step() {
        let mut reports = covered_reports(1, &[(1, 45_000, 40_000, 9_000, Some((40_512, 41_024)))]);
        reports[1].lanes.get_mut(&1).unwrap().prefix_len = 0;
        let view = reports[1].prefill.get_mut(&1).unwrap();
        view.prefix_len = 0;
        view.launched = 1;
        let plan = plan_step(&reports);
        assert_eq!(
            plan.failure,
            Some(StepFailure::Prefill(PrefillFailure::Prefix { slot: 1 }))
        );
        assert!(plan.work.is_none(), "a failed plan carries no turn list");
    }

    /// A demoted join keeps its class and its `ready` list is untouched: the
    /// re-stage is the only decision for that slot.
    #[test]
    fn a_demoted_join_leaves_a_ready_sibling_alone() {
        let mut reports = covered_reports(
            1,
            &[
                (1, 165_000, 164_000, 9_000, Some((164_000, 164_512))),
                (2, 20_000, 0, 1_000, None),
            ],
        );
        for (rank, report) in reports.iter_mut().enumerate() {
            report.admission.hits.insert(
                LaneKey::new(report.generation, 1),
                (rank != 3).then_some(164_000),
            );
            if rank == 3 {
                report.lanes.get_mut(&1).unwrap().prefix_len = 0;
                report.prefill.get_mut(&1).unwrap().prefix_len = 0;
            }
        }
        let plan = plan_step(&reports);
        let work = plan.work.expect("a work decision");
        assert_eq!(work.restage, vec![1]);
        assert_eq!(work.ready, vec![2], "the finished ladder still adopts");
    }

    /// The work is a pure function of the reports: the same inputs give the
    /// same ordered turns, the token sum is the budget, and the priced launches
    /// fit the stall budget (or the single progress turn does not).
    #[test]
    fn the_prefill_work_is_a_pure_function_of_the_reports() {
        let mut entries = Vec::new();
        for slot in 1..=16i64 {
            let prompt_len = 8_000 + slot as usize * 20_000;
            let prefix_len = if slot % 3 == 0 {
                0
            } else {
                40_000.min(prompt_len)
            };
            let start = prefix_len;
            let tokens = 128 * (1 + slot as usize % 8);
            entries.push((
                slot,
                prompt_len,
                prefix_len,
                slot as u64 * 1_000,
                Some((start, start + tokens)),
            ));
        }
        let reports = covered_reports(2, &entries);
        let forward = plan_step(&reports);
        let mut reversed = reports.clone();
        reversed.reverse();
        let backward = plan_step(&reversed);
        assert_eq!(
            forward.work, backward.work,
            "the order is a function of the inputs"
        );
        let work = forward.work.expect("a prefill decision");
        assert!(!work.classes.is_empty());
        assert_eq!(
            work.prefill.iter().map(|turn| turn.tokens).sum::<usize>(),
            work.budget.prefill_tokens
        );
        let spent: u64 = work.prefill.iter().map(|turn| turn.cost_us).sum();
        assert!(
            spent <= work.budget.stall_us || work.prefill.len() == 1,
            "{spent} > {} with {} turns",
            work.budget.stall_us,
            work.prefill.len()
        );
        let mut seen = BTreeSet::new();
        for turn in &work.prefill {
            assert!(
                seen.insert(turn.slot),
                "slot {} is planned twice",
                turn.slot
            );
        }
    }

    /// At least one turn always advances, even when its measured launch alone
    /// exceeds the whole stall budget.
    #[test]
    fn the_first_turn_runs_even_when_it_exceeds_the_stall_budget() {
        let reports = covered_reports(1, &[(1, 400_000, 0, 1_000, Some((0, 4_096)))]);
        let plan = plan_step(&reports);
        let work = plan.work.expect("a prefill decision");
        assert_eq!(work.prefill.len(), 1);
        assert!(work.prefill[0].cost_us > work.budget.stall_us);
    }
}

#[cfg(test)]
mod admission_vote_probe {
    use super::*;
    use ember_cuda::{BatchFingerprint, LaunchGate, LaunchIdentity};
    use std::sync::{Arc, Barrier};
    use std::time::{Duration, Instant};

    const RANKS: usize = 4;
    const ROUNDS: usize = 40;
    const SKEW: Duration = Duration::from_micros(2_500);

    fn median(mut values: Vec<u128>) -> u128 {
        values.sort_unstable();
        values[values.len() / 2]
    }

    /// Price the two admission exchanges: the launch-gate vote then the
    /// step-0 plan report, versus the report alone. One rank finishes its
    /// admission `SKEW` late, which is the shape one rank votes in
    /// 10 us, the others wait ~2.4 ms).
    #[test]
    #[ignore = "CPU price probe for slack row 11"]
    fn the_vote_wait_moves_to_the_admission_report() {
        let shape = BatchFingerprint::new(1, &[1]);
        let start = Arc::new(Barrier::new(RANKS));
        let round = Arc::new(Barrier::new(RANKS));
        let mut arms = Vec::new();
        for skew in [Duration::ZERO, SKEW] {
            for (label, vote) in [("vote+report", true), ("report only", false)] {
                let gate = LaunchGate::new(RANKS, Duration::from_secs(5));
                let board: Arc<PlanBoard<StepReport, StepPlan>> =
                    PlanBoard::new(RANKS, Duration::from_secs(5), |reports: &[StepReport]| {
                        plan_step(reports)
                    });
                // Per rank, per round.
                let mut gates = vec![vec![0u128; ROUNDS]; RANKS];
                let mut reports = vec![vec![0u128; ROUNDS]; RANKS];
                let mut done = vec![vec![0u128; ROUNDS]; RANKS];
                std::thread::scope(|scope| {
                    let mut handles = Vec::new();
                    for rank in 0..RANKS {
                        let gate = Arc::clone(&gate);
                        let board = Arc::clone(&board);
                        let start = Arc::clone(&start);
                        let round = Arc::clone(&round);
                        handles.push(scope.spawn(move || {
                            let mut gates = vec![0u128; ROUNDS];
                            let mut reports = vec![0u128; ROUNDS];
                            let mut done = vec![0u128; ROUNDS];
                            start.wait();
                            for key in 0..ROUNDS as u64 {
                                round.wait();
                                let round_start = Instant::now();
                                if rank == 0 {
                                    std::thread::sleep(skew);
                                }
                                if vote {
                                    let vote_start = Instant::now();
                                    gate.wait(rank, LaunchIdentity::new(7, key + 1, "vote"), shape)
                                        .expect("the admission gate pairs");
                                    gates[key as usize] = vote_start.elapsed().as_micros();
                                }
                                let report_start = Instant::now();
                                board
                                    .report(rank, key + 1, StepReport::default())
                                    .expect("the step-0 report pairs");
                                reports[key as usize] = report_start.elapsed().as_micros();
                                done[key as usize] = round_start.elapsed().as_micros();
                                round.wait();
                            }
                            (gates, reports, done)
                        }));
                    }
                    for (rank, handle) in handles.into_iter().enumerate() {
                        let (g, r, d) = handle.join().expect("a probe rank");
                        gates[rank] = g;
                        reports[rank] = r;
                        done[rank] = d;
                    }
                });
                // The cohort finishes each round when the last rank leaves the
                // report. That is the client-visible exchange; per-rank waits on
                // the fast ranks are idle, not latency.
                let cohort = median(
                    (0..ROUNDS)
                        .map(|key| (0..RANKS).map(|rank| done[rank][key]).max().unwrap())
                        .collect(),
                );
                eprintln!("arm skew {skew:?} {label}:");
                for rank in 0..RANKS {
                    eprintln!(
                        "  rank {rank}: gate {} us  report {} us",
                        median(gates[rank].clone()),
                        median(reports[rank].clone())
                    );
                }
                eprintln!("  cohort completion {cohort} us");
                arms.push((label, cohort));
            }
            let (vote_arm, report_arm) = (&arms[0], &arms[1]);
            eprintln!(
                "cohort delta at skew {skew:?}: {} us (vote+report - report only)",
                vote_arm.1 as i128 - report_arm.1 as i128
            );
            if skew > Duration::ZERO {
                // The report alone must pay the late rank's skew; if it does
                // not, the probe is not exercising the barrier it prices.
                assert!(
                    report_arm.1 >= SKEW.as_micros(),
                    "the report-only arm waited {} us for a {} us skew",
                    report_arm.1,
                    SKEW.as_micros()
                );
            }
            // Folding the vote may add the barrier's own wake, never the skew
            // a second time. A 2 ms bound is loose enough for a loaded host
            // and still catches a gate that waits out the deadline.
            assert!(
                vote_arm.1 <= report_arm.1 + 2_000,
                "the vote+report arm took {} us against {} us report-only",
                vote_arm.1,
                report_arm.1
            );
            arms.clear();
        }
    }
}
