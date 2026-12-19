//! #1032 card (c52980): an `--exact-continue` boot re-prefilled about three
//! times the off boot's tokens per turn at every width. The recorded
//! real-agent traces, in the ladder's seed-0 order, through the production
//! admission, store boundary and session store at the DSV41 cache geometry
//! (256 rows, 75,403 pages); only the device is stubbed.
use super::exact_resume::declare_resume_graph;
use super::reply_divergence::{
    markers, normalised_content, read_turns, turn_ids, Normalisation, TraceTurn,
};
use super::*;
use crate::serve::agent_conformance::{trace_bodies, trace_serving_at_dsv41, TRACE_BUDGET};
use serde_json::{json, Value};

const PAGE: usize = 128;

/// `tools/agent-replay/ladder.py` `seeded_order(real, seed 0)`: the order
/// every level's warm and measured pass hands sessions out in.
pub(super) const SEEDED: [&str; 40] = [
    "real-59", "real-47", "real-33", "real-07", "real-57", "real-51", "real-41", "real-17",
    "real-60", "real-56", "real-16", "real-49", "real-32", "real-61", "real-03", "real-26",
    "real-05", "real-34", "real-15", "real-02", "real-50", "real-44", "real-01", "real-14",
    "real-43", "real-64", "real-08", "real-62", "real-20", "real-45", "real-31", "real-55",
    "real-19", "real-58", "real-29", "real-25", "real-42", "real-63", "real-38", "real-48",
];

fn boot(exact_continue: bool) -> (Serving, PagePool) {
    boot_for(exact_continue, false, false)
}

/// [`boot`] on a speculative (`mtp`) boot, optionally with the
/// `--reply-continue` flag: its `chat_input` normalises replayed replies, so
/// the reply arm's traces and reply reconstructions render the way that boot
/// serves them.
pub(super) fn boot_for(exact_continue: bool, mtp: bool, reply: bool) -> (Serving, PagePool) {
    let (mut serving, pool) = trace_serving_at_dsv41(PAGE);
    declare_restore_graph(&mut serving);
    declare_resume_graph(&mut serving);
    serving.exact_resume = true;
    serving.exact_continue = exact_continue;
    serving.mtp = mtp;
    serving.reply_continue = reply;
    (serving, pool)
}

/// One trace's turns as the server parses them on `serving`'s flags.
pub(super) fn trace_inputs(serving: &Serving, id: &str) -> Vec<ChatInput> {
    trace_bodies(id)
        .iter()
        .map(|body| {
            chat_input(
                serving,
                serving.tokenizer.as_ref(),
                body,
                "/v1/chat/completions",
            )
            .unwrap_or_else(|error| panic!("{id}: the recorded turn admits: {error:#}"))
        })
        .collect()
}

/// Admit one turn. `ids` is the prompt as this session instance sends it
/// ([`Ladder::sent`]): the trace's own ids, or an own-replies instance's.
/// `Err` is the server's 503 `snapshot_capacity`.
pub(super) fn admit_turn(
    serving: &mut Serving,
    input: &ChatInput,
    ids: &[u32],
    cohort: usize,
) -> Result<PrefixAdmission, PrefixNoRow> {
    serving.prefix_admit_with_cohort(
        PrefixRoute::ChatCompletions,
        &[],
        0,
        ids,
        TRACE_BUDGET,
        false,
        input.reasoning_expected,
        &[],
        false,
        PrefixOwnership::Single,
        0,
        true,
        cohort,
    )
}

#[test]
fn an_exact_tool_return_publishes_the_chain_admission_verified() {
    let (mut serving, pool) = boot_for(true, true, true);
    for (turn, body) in trace_bodies("real-01").iter().take(2).enumerate() {
        let input = chat_input(&serving, &serving.tokenizer, body, "/v1/chat/completions")
            .expect("the recorded turn admits");
        let ids = &input.ids;
        let admission = admit_turn(&mut serving, &input, ids, 1).unwrap();
        let dest = admission.resume.snapshot_slot;
        let played = finish_turn(
            &mut serving,
            &pool,
            &input,
            ids,
            admission,
            true,
            None,
            false,
            1,
        );
        if turn == 1 {
            assert!(played.cached > 0);
            assert_eq!(played.store, ids.len());
            let child = serving.cached.iter().find(|e| e.slot == dest).unwrap();
            assert_eq!(child.key.prefix.tokens.as_slice(), ids.as_slice());
            let chain = serving
                .prompt_tokens
                .lock()
                .unwrap()
                .exact_chain(ids, PAGE, child.key.domain_digest())
                .unwrap();
            assert!(std::sync::Arc::ptr_eq(
                child.chain.as_ref().unwrap(),
                &chain
            ));
            assert_eq!(child.pages.len(), ids.len() / PAGE);
        }
    }
}

/// Admit both starts before either publishes H. One owns H's lease; the
/// other independently computed duplicate pages. Each exact return gets
/// its own endpoint without consuming the head or superseding its sibling.
#[test]
fn cold_shared_head_keeps_both_recorded_replies() {
    let names = &SEEDED[..2];
    let (frontend, _) = boot_for(true, true, true);
    let traces: Vec<_> = names.iter().map(|id| trace_inputs(&frontend, id)).collect();
    let replies = trace_reply_streams(&frontend, names, &traces, false);
    for keep in [false, true] {
        let (mut serving, pool) = boot_for(true, true, true);
        super::snapshot_overflow::install_overflow(&mut serving, 4, 0);
        let admissions: Vec<_> = traces
            .iter()
            .map(|trace| admit_turn(&mut serving, &trace[0], &trace[0].ids, 2).unwrap())
            .collect();
        let head = traces[0][0].session_boundary;
        for ((trace, reply), admission) in traces.iter().zip(&replies).zip(admissions) {
            let first = &trace[0];
            let g = reply[0].as_deref().unwrap();
            assert!(first.shared_head && first.exact_end_ok);
            assert_eq!(first.session_boundary, head);
            assert_eq!(admission.resume.prefix_len, 0);
            assert!(trace[1].ids.starts_with(&first.ids));
            assert!(trace[1].ids[first.ids.len()..].starts_with(g));
            let played = finish_turn(
                &mut serving,
                &pool,
                first,
                &first.ids,
                admission,
                true,
                Some(g),
                keep,
                2,
            );
            assert_eq!(played.store, head);
            assert_eq!(
                played.reply_end,
                if keep { first.ids.len() + g.len() } else { 0 }
            );
        }
        let root = serving.cached.iter().find(|e| e.is_head()).unwrap();
        let head_slot = root.slot;
        assert_eq!(root.key.span(), head);
        assert_eq!(
            serving.cached.iter().filter(|e| e.is_reply()).count(),
            if keep { 2 } else { 0 }
        );
        if keep {
            assert!(root.is_shared_or_forked());
            for leaf in serving.cached.iter().filter(|e| e.is_reply()) {
                assert_eq!(leaf.parent_slot(), Some(head_slot));
                assert_eq!(&leaf.pages[..root.stored_pages], root.pages.as_slice());
                assert_eq!(
                    leaf.lease.as_ref().unwrap().len(),
                    leaf.stored_pages - root.stored_pages
                );
            }
        }
        for ((name, trace), reply) in names.iter().zip(&traces).zip(&replies) {
            let next = &trace[1];
            let expected = trace[0].ids.len() + reply[0].as_ref().unwrap().len();
            let admission = admit_turn(&mut serving, next, &next.ids, 1).unwrap();
            let restored = admission.resume.prefix_len;
            eprintln!("cold_shared_head {name} keep={keep} head={head} restored={restored} expected_endpoint={expected} next_prompt={}", next.ids.len());
            assert_eq!(restored, if keep { expected } else { head });
            finish_turn(
                &mut serving,
                &pool,
                next,
                &next.ids,
                admission,
                true,
                None,
                false,
                1,
            );
            assert!(serving
                .cached
                .iter()
                .any(|e| e.slot == head_slot && e.is_head()));
        }
        // Neither a longer reply nor its folded child can match a retry of
        // just P. This cold start had no private P checkpoint.
        let first = &traces[0][0];
        let retry = admit_turn(&mut serving, first, &first.ids, 1).unwrap();
        assert_eq!(retry.resume.prefix_len, head);
        assert_eq!(retry.resume.prefix_slot, head_slot);
        assert_eq!(serving.reply_row_displacements, 0);
    }
}

/// What one turn restored, the checkpoint its ladder stored, and the span of
/// the decode-end reply row it kept (0 when it kept none, with the reason in
/// `reply_skip`).
pub(super) struct Played {
    pub(super) cached: usize,
    pub(super) store: usize,
    pub(super) reply_end: usize,
    reply_skip: Option<&'static str>,
    /// The stored reply leaf's ring row, for the admission rules' fate.
    leaf_slot: Option<i64>,
}

/// Free `want` pages the way admission does (`admit.rs`): evict idle
/// checkpoints until the pool can lease the turn's window. A no-op on every
/// ladder whose pool never fills.
fn make_room(serving: &mut Serving, pool: &PagePool, want: usize) {
    if pool.free_pages() < want {
        serving.evict_idle_prefixes_until(want);
    }
}

/// Finish an admitted turn the way a lane does: the store boundary the MTP
/// ladder snapshots (`mtp_store_boundary`), then the miss store or the hit's
/// session extension with the request's pool lease. `speculative` is the
/// lane's arm (a `--reply-continue` boot stores speculative rows so each
/// reply row's exact-P parent exists); `reply` is the turn's fed reply
/// G − 1, kept as a reply leaf under the just-stored exact end the way
/// `publish_lane_reply` does without the device snapshot; `store_reply` is
/// the admission rule's decision for this conversation.
#[allow(clippy::too_many_arguments)]
pub(super) fn finish_turn(
    serving: &mut Serving,
    pool: &PagePool,
    input: &ChatInput,
    ids: &[u32],
    admission: PrefixAdmission,
    speculative: bool,
    reply: Option<&[u32]>,
    store_reply: bool,
    cohort: usize,
) -> Played {
    let total = page_count_for(PAGE, ids.len(), TRACE_BUDGET);
    let resume = admission.resume;
    let exact_end_ok = serving.keeps_exact_end(
        input.exact_end_ok,
        input.shared_head,
        input.session_boundary,
        resume.prefix_len,
    );
    let store = serving.mtp_store_boundary(
        ids.len(),
        input.session_boundary,
        resume.prefix_len,
        serving.prefix_exact(exact_end_ok),
    );
    let arm = if speculative {
        StateArm::Speculative
    } else {
        StateArm::Dense
    };
    let mut leaf_slot: Option<i64> = None;
    let mut kept: Result<usize, &'static str> = Ok(0);
    if resume.prefix_len == 0 {
        make_room(serving, pool, total);
        let mut lease = pool.lease(total).expect("the prompt window");
        let pages: Vec<i32> = lease.pages().iter().map(|id| *id as i32).collect();
        let stored = serving.prefix_store_with_dense(
            ids,
            store,
            input.session_boundary,
            input.reasoning_expected,
            resume.snapshot_slot,
            resume.page_base,
            &pages,
            Some(&mut lease),
            total,
            arm,
            &[],
            false,
            cohort > 1 && !speculative,
        );
        serving.prefix_finish_miss(admission.ticket, stored, resume.snapshot_slot);
        if let Some(g) = reply {
            // `publish_lane_reply`'s turn clock: one finished speculative turn.
            serving.turn_clock += 1;
            kept = keep_reply_leaf(
                serving,
                input,
                ids,
                &resume,
                g,
                &pages,
                &mut lease,
                store_reply,
            )
            .map(|row| {
                leaf_slot = Some(row);
                ids.len() + g.len()
            });
        }
    } else {
        make_room(serving, pool, total - resume.prefix_len / PAGE);
        let mut lease = pool
            .lease(total - resume.prefix_len / PAGE)
            .expect("the turn's suffix pages");
        let mut lane_pages = serving
            .cached
            .iter()
            .find(|entry| entry.slot == resume.prefix_slot)
            .expect("the admitted hit's source is resident")
            .pages
            .clone();
        lane_pages.extend(lease.pages().iter().map(|id| *id as i32));
        serving.prefix_finish_hit_session_with_dense(
            admission.ticket,
            resume.prefix_len,
            resume.prefix_slot,
            resume.snapshot_slot,
            ids,
            store,
            input.session_boundary,
            &lane_pages,
            Some(&mut lease),
            input.reasoning_expected,
            false,
            arm,
            cohort > 1 && !speculative,
        );
        if let Some(g) = reply {
            serving.turn_clock += 1;
            kept = keep_reply_leaf(
                serving,
                input,
                ids,
                &resume,
                g,
                &lane_pages,
                &mut lease,
                store_reply,
            )
            .map(|row| {
                leaf_slot = Some(row);
                ids.len() + g.len()
            });
        }
    }
    Played {
        cached: resume.prefix_len,
        store,
        reply_end: kept.unwrap_or(0),
        reply_skip: kept.err(),
        leaf_slot,
    }
}

/// Store one finished turn's decode-end reply row: retire this conversation's
/// superseded reply leaves, take a ring row and store the leaf under the
/// exact-P entry the turn just stored. `store_reply` is the admission rule's
/// decision; a refused conversation still retires its stale leaves, so a
/// conversation the rule has given up on holds no row. Returns the leaf's
/// ring row, or the reason the lane keeps none (`publish_lane_reply`'s skip
/// reasons: a session's first turn keeps only the shared head, a replay hits
/// `equal_span`, a full ring of exact rows is `no_free_row`).
#[allow(clippy::too_many_arguments)]
fn keep_reply_leaf(
    serving: &mut Serving,
    input: &ChatInput,
    ids: &[u32],
    resume: &crate::contract_stage::Resume,
    reply: &[u32],
    lane_pages: &[i32],
    lease: &mut ember_core::PageLease,
    store_reply: bool,
) -> Result<i64, &'static str> {
    let turn = crate::serve::reply_continue::ReplyTurn {
        prompt: ids,
        reply,
        reasoning_expected: input.reasoning_expected,
        cache_salt: input.cache_salt,
        page_base: resume.page_base,
        pages: lane_pages,
    };
    if !input.exact_end_ok {
        return Err("no_render_evidence");
    }
    let parent_span = if serving.keeps_exact_end(
        input.exact_end_ok,
        input.shared_head,
        input.session_boundary,
        resume.prefix_len,
    ) {
        ids.len()
    } else {
        input.session_boundary
    };
    let plan = serving.reply_plan(&turn, parent_span)?;
    let stale = crate::serve::reply_continue::stale_reply_leaves(&serving.cached, plan.parent);
    serving.retire_reply_slots(&stale, "superseded");
    if !store_reply {
        return Err("admission");
    }
    let row = serving.reply_row(Some(plan.parent)).ok_or("no_free_row")?;
    serving.store_reply_row(row, &turn, plan, Some(lease))?;
    Ok(row)
}

/// The ladder's C1 level: sessions one after another. A cold boot's first
/// turn stores the shared harness head (as off does), every later session's
/// first turn restores that head and stores its own exact end, and every
/// next turn restores the previous prompt exactly. Before the fix the first
/// turn stored its exact end in place of the head, so each new session was a
/// full ~18k-token miss and the boot re-prefilled more than off.
#[test]
fn new_sessions_restore_the_shared_head_on_a_continue_boot() {
    let reprefilled = |exact_continue: bool| {
        let (mut serving, pool) = boot(exact_continue);
        let mut tokens = 0;
        for (session, id) in SEEDED[..3].iter().enumerate() {
            let turns = trace_inputs(&serving, id);
            let head = turns[0].session_boundary;
            assert!(
                turns[0].shared_head,
                "{id}: a first turn names the shared head"
            );
            assert!(
                head.is_multiple_of(PAGE) && head < turns[0].ids.len(),
                "{id}: the harness preamble's last whole page, {head}"
            );
            let mut previous = 0;
            for (turn, input) in turns.iter().enumerate() {
                let admission = admit_turn(&mut serving, input, &input.ids, 1)
                    .unwrap_or_else(|PrefixNoRow| panic!("{id} turn {turn} is admitted"));
                let played = finish_turn(
                    &mut serving,
                    &pool,
                    input,
                    &input.ids,
                    admission,
                    false,
                    None,
                    true,
                    1,
                );
                let len = input.ids.len();
                tokens += len - played.cached;
                if exact_continue {
                    assert!(
                        input.exact_end_ok,
                        "{id} turn {turn}: the render evidence holds"
                    );
                    let (cached, store) = match (session, turn) {
                        (0, 0) => (0, head),
                        (_, 0) => (head, len),
                        (0, 1) => (head, len),
                        _ => (previous, len),
                    };
                    assert_eq!(played.cached, cached, "{id} turn {turn} restores");
                    assert_eq!(played.store, store, "{id} turn {turn} checkpoints");
                }
                previous = len;
            }
        }
        tokens
    };
    let off = reprefilled(false);
    let on = reprefilled(true);
    assert!(on < off, "on re-prefills {on} tokens, off {off}");
}

/// Re-prefilled tokens per turn, by cause: `new` the boot never computed,
/// the rest it had (a served prompt or a decoded reply) and prefilled again.
#[derive(Clone, Copy, Default)]
pub(super) struct Classes {
    pub(super) turns: usize,
    pub(super) prompt: usize,
    pub(super) cached: usize,
    /// Tokens no earlier prompt or decode produced: the unavoidable prefill.
    pub(super) new: usize,
    /// A session's first turn: a new session, or a re-send of one.
    pub(super) first: usize,
    /// A next turn restored less than the checkpoint its session last left.
    pub(super) evicted: usize,
    /// Tokens of the previous reply the turn re-prefilled (the span
    /// `[|P_prev|, |P_prev| + |G| − 1)` the admission did not cover) where
    /// the boot keeps no reply row or the store was skipped for a reason
    /// other than `no_free_row`.
    pub(super) reply: usize,
    /// The same span where the previous turn's store found no free row.
    pub(super) reply_no_row: usize,
    /// The same span where the previous turn kept a leaf this admission did
    /// not restore past (evicted or superseded before it came back).
    pub(super) reply_dropped: usize,
    /// Any other next turn (a tail the store did not cover).
    pub(super) other: usize,
    /// Next turns whose admission restored the whole previous reply.
    pub(super) reply_hits: usize,
    /// Finished lanes that kept no reply row because every ring row held an
    /// exact checkpoint (`no_free_row`), and for any other reason.
    pub(super) no_free_row: usize,
    skipped: usize,
    /// Turns the admission refused (`snapshot_capacity`, a 503): the
    /// client's session ends there, as `ladder.py` ends one on any failure.
    pub(super) refused: usize,
}

impl Classes {
    fn add(&mut self, other: &Classes) {
        self.turns += other.turns;
        self.prompt += other.prompt;
        self.cached += other.cached;
        self.new += other.new;
        self.first += other.first;
        self.evicted += other.evicted;
        self.reply += other.reply;
        self.reply_no_row += other.reply_no_row;
        self.reply_dropped += other.reply_dropped;
        self.other += other.other;
        self.reply_hits += other.reply_hits;
        self.no_free_row += other.no_free_row;
        self.skipped += other.skipped;
        self.refused += other.refused;
    }
}

/// The boot's row counters, cumulative; a window's account is the
/// difference of two.
#[derive(Clone, Default)]
pub(super) struct Rows {
    /// `ember_reply_rows_stored_total`.
    pub(super) stored: u64,
    /// `ember_prefix_evictions_total`: exact checkpoints and reply leaves.
    pub(super) evictions: u64,
    /// `ember_reply_rows_evicted_total` by reason, `other` excluded.
    pub(super) reply_evicted: std::collections::BTreeMap<&'static str, u64>,
    /// Reply leaves released by any path.
    pub(super) released: u64,
    pub(super) taken_over: u64,
    pub(super) folded: u64,
    /// `ember_prefix_rows_evicted_total{kind}` and its never-hit half.
    row_evictions: std::collections::BTreeMap<&'static str, u64>,
    row_evictions_unused: std::collections::BTreeMap<&'static str, u64>,
    /// The age histograms behind those counters, in bucket order.
    ages: std::collections::BTreeMap<&'static str, crate::serve::metrics::RowReleaseAges>,
}

impl Rows {
    pub(super) fn of(serving: &Serving) -> Self {
        let hook = serving.prefix_hook.metrics();
        Self {
            stored: serving.metrics.reply_rows_stored,
            evictions: hook.evictions,
            reply_evicted: hook.reply_evictions,
            released: hook.reply_released,
            taken_over: serving.metrics.reply_rows_taken_over,
            folded: serving.metrics.reply_rows_folded,
            row_evictions: hook.row_evictions,
            row_evictions_unused: hook.row_evictions_unused,
            ages: serving.metrics.row_release_ages.clone(),
        }
    }

    fn since(&self, start: &Self) -> Self {
        let diff = |now: &std::collections::BTreeMap<&'static str, u64>,
                    before: &std::collections::BTreeMap<&'static str, u64>| {
            now.iter()
                .map(|(kind, count)| (*kind, count - before.get(kind).copied().unwrap_or(0)))
                .filter(|(_, count)| *count > 0)
                .collect()
        };
        let mut ages: std::collections::BTreeMap<&'static str, _> =
            std::collections::BTreeMap::new();
        for (kind, age) in &self.ages {
            let mut window = *age;
            if let Some(before) = start.ages.get(kind) {
                for (now, was) in window
                    .unused_alloc
                    .iter_mut()
                    .chain(window.used_alloc.iter_mut())
                    .chain(window.unused_turns.iter_mut())
                    .chain(window.used_turns.iter_mut())
                    .zip(
                        before
                            .unused_alloc
                            .iter()
                            .chain(before.used_alloc.iter())
                            .chain(before.unused_turns.iter())
                            .chain(before.used_turns.iter()),
                    )
                {
                    *now = now.saturating_sub(*was);
                }
            }
            ages.insert(kind, window);
        }
        Self {
            stored: self.stored - start.stored,
            evictions: self.evictions - start.evictions,
            reply_evicted: diff(&self.reply_evicted, &start.reply_evicted),
            released: self.released - start.released,
            taken_over: self.taken_over - start.taken_over,
            folded: self.folded - start.folded,
            row_evictions: diff(&self.row_evictions, &start.row_evictions),
            row_evictions_unused: diff(&self.row_evictions_unused, &start.row_evictions_unused),
            ages,
        }
    }

    /// Reply leaves that left through `ember_prefix_evictions_total` (the
    /// rest of that counter is exact checkpoints).
    pub(super) fn reply_in_evictions(&self) -> u64 {
        ["superseded", "reply_row", "capacity", "budget", "idle"]
            .iter()
            .map(|reason| self.reply_evicted.get(reason).copied().unwrap_or(0))
            .sum()
    }

    fn other(&self) -> u64 {
        self.released - self.reply_evicted.values().sum::<u64>()
    }
}

/// Every reply leaf the boot stored is resident, was continued (taken over
/// or folded into the next exact end), or was released by a named path or
/// `other`: the account the card's counters close.
fn assert_reply_account(serving: &Serving) {
    let rows = Rows::of(serving);
    let resident = serving
        .cached
        .iter()
        .filter(|entry| entry.is_reply())
        .count() as u64;
    assert_eq!(
        rows.stored,
        resident + rows.taken_over + rows.folded + rows.released,
        "stored = resident + taken over + folded + released"
    );
}

/// One lock-step round's (or one paced event's) overflow-tier use
/// (`--snapshot-overflow`): how many
/// admissions restored a virtual row (each through its own destination row)
/// and how many reply stores landed (each through the one transfer row). The
/// evidence for the carve's size (docs/1106-reply-ring.md §4).
#[derive(Clone, Copy, Default)]
pub(super) struct RoundUse {
    pub(super) restores: u32,
    pub(super) stores: u32,
}

/// One measured window: the re-prefill classes, the row account, and the
/// per-round transfer-row use.
pub(super) struct Level {
    pub(super) classes: Classes,
    pub(super) rows: Rows,
    /// Lanes that found no unplayed session (`--no-repeat`).
    exhausted: usize,
    /// One entry per lock-step round (warm passes included), or per paced
    /// admission or finish.
    pub(super) rounds: Vec<RoundUse>,
}

/// A lane's session in the ladder model.
struct Lane {
    trace: usize,
    turn: usize,
    /// This session instance's id range ([`Ladder::fresh_replies`]; 0 on a
    /// deterministic ladder).
    instance: u32,
    /// The span this session's last turn left resident (stored or restored).
    checkpoint: usize,
    /// The last turn's prompt length and decode-end reply row (0 when it kept
    /// none): the reply interval a next turn can restore past.
    prompt: usize,
    reply_end: usize,
    /// Why the last turn kept no reply row, when it kept none.
    reply_skip: Option<&'static str>,
    /// The last turn's prompt plus its decoded reply ([`Ladder::decoded`]),
    /// 0 when unknown: what the boot computed whether or not a row kept it.
    decoded_end: usize,
    /// The last stored reply leaf's ring row, and what became of it at this
    /// turn's admission (the admission rules' evidence).
    leaf_slot: Option<i64>,
    leaf_fate: Option<LeafFate>,
}

/// What a conversation's stored reply leaf met at its next turn: a restore
/// past it (`Continued`, the takeover or the fold), residency until the next
/// store superseded it (`CameBack`), or an eviction that took it first
/// (`Lost`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum LeafFate {
    Continued,
    CameBack,
    Lost,
}

/// The reply-row admission rules the replay compares (docs/1049 §Admission).
/// `Today` stores a leaf for every eligible finished turn; the others store
/// one only for a conversation whose last leaf came back within the ring's
/// lifetime — `CameBack` keeps storing while the row survived to the next
/// turn, `Continued` only while the next turn actually restored past it (a
/// recorded-replies client never continues one, so its conversations stop
/// after their first probe).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Rule {
    Today,
    CameBack,
    Continued,
}

impl Rule {
    fn stores(self, fate: Option<LeafFate>) -> bool {
        match self {
            Rule::Today => true,
            Rule::CameBack => fate != Some(LeafFate::Lost),
            Rule::Continued => fate == Some(LeafFate::Continued) || fate.is_none(),
        }
    }
}

fn common_prefix(left: &[u32], right: &[u32]) -> usize {
    left.iter().zip(right).take_while(|(a, b)| a == b).count()
}

/// What one ladder replays: the traces as the boot renders them, the
/// decode-end replies its lanes keep (`None`: no reply rows), and whether a
/// measured window hands out each session once (`ladder.py --no-repeat`).
#[derive(Clone, Copy)]
pub(super) struct Ladder<'a> {
    pub(super) speculative: bool,
    pub(super) replies: Option<&'a [Vec<Option<Vec<u32>>>]>,
    pub(super) traces: &'a [Vec<ChatInput>],
    pub(super) no_repeat: bool,
    pub(super) rule: Rule,
    /// The own-replies client (`ladder.py --own-replies`): each session
    /// instance starts with an empty reply map and the package samples, so
    /// two instances of one trace share its first prompt and nothing past
    /// it. Modelled by moving every id past the first prompt, and the
    /// replies, into the instance's own id range [INFERENCE: sampled
    /// replies diverge at their first token]. Off: every instance re-sends
    /// the trace's exact ids (a recorded-replies client).
    pub(super) fresh_replies: bool,
    /// The replies the lanes decode, kept or not: the span a next turn
    /// re-prefills when no row holds it (`None`: not counted).
    pub(super) decoded: Option<&'a [Vec<Option<Vec<u32>>>]>,
    /// Measured requests per level, C1 to C32.
    pub(super) requests: [usize; 5],
    /// The measured window runs on a clock, as `ladder.py`'s 60 s window
    /// does: each turn after a session's first waits its recorded think
    /// time ([`trace_think_ns`], per trace and turn), then lasts its
    /// `max_tokens` at one per-lane decode rate, fitted per level so the
    /// window completes `requests` turns; lanes admit and finish in time
    /// order (continuous batching). A lane whose turns decode fast completes
    /// more of them, so the window weights sessions by their pace — the
    /// lock-step rounds (`None`) weight every lane equally.
    pub(super) paced: Option<&'a [Vec<u64>]>,
}

/// The off boot's per-level request counts on the #1032 receipt.
pub(super) const RECEIPT_REQUESTS: [usize; 5] = [52, 84, 107, 182, 232];

/// A session instance's id range starts at this bit: DSV41's vocabulary
/// (129,280 ids) fits below it, and the instances stay below
/// [`matched_ladder`]'s DECODED and SENT bits.
const INSTANCE_SHIFT: u32 = 17;
const MAX_INSTANCES: u32 = 1 << 12;

impl<'a> Ladder<'a> {
    /// The prompt this lane's instance sends.
    fn sent(&self, lane: &Lane) -> std::borrow::Cow<'a, [u32]> {
        let traces: &'a [Vec<ChatInput>] = self.traces;
        let ids = &traces[lane.trace][lane.turn].ids;
        if lane.instance == 0 || lane.turn == 0 {
            return std::borrow::Cow::Borrowed(ids);
        }
        let first = traces[lane.trace][0].ids.len();
        std::borrow::Cow::Owned(instance_ids(ids, first, lane.instance))
    }

    /// The reply this lane's instance decodes and keeps a row for.
    fn reply(&self, lane: &Lane) -> Option<std::borrow::Cow<'a, [u32]>> {
        let replies: &'a [Vec<Option<Vec<u32>>>] = self.replies?;
        let reply = replies[lane.trace][lane.turn].as_deref()?;
        Some(if lane.instance == 0 {
            std::borrow::Cow::Borrowed(reply)
        } else {
            std::borrow::Cow::Owned(instance_ids(reply, 0, lane.instance))
        })
    }

    /// The length of the reply this lane's turn decodes (0 when unknown).
    fn decoded_len(&self, lane: &Lane) -> usize {
        self.decoded
            .and_then(|decoded| decoded[lane.trace][lane.turn].as_ref())
            .map_or(0, Vec::len)
    }
}

/// `ids` with every id from `from` on moved into `instance`'s range.
pub(super) fn instance_ids(ids: &[u32], from: usize, instance: u32) -> Vec<u32> {
    let range = instance << INSTANCE_SHIFT;
    ids.iter()
        .enumerate()
        .map(|(at, id)| if at >= from { id | range } else { *id })
        .collect()
}

/// Session-instance numbering: 0 on a deterministic ladder, else a new
/// number per session start (warm pass, measured pass and every handoff).
struct Instances {
    fresh: bool,
    last: u32,
}

impl Instances {
    fn next(&mut self) -> u32 {
        if !self.fresh {
            return 0;
        }
        self.last += 1;
        assert!(self.last < MAX_INSTANCES, "the instance id range");
        self.last
    }
}

/// Play one round: every lane admits before any finishes, as a wave does.
/// Returns the round's transfer-row use (`--snapshot-overflow`): a restore
/// from a virtual row stages through the turn's own destination row
/// (`stage_overflow_restore`), so it needs no transfer row and no wave can
/// contend for one; only the finish-time reply stores take the carve's one
/// row, sequentially on the scheduler thread (docs/1106-reply-ring.md §4).
fn play_round(
    serving: &mut Serving,
    pool: &PagePool,
    ladder: &Ladder<'_>,
    lanes: &mut [Lane],
    served: &mut Vec<Vec<u32>>,
    classes: Option<&mut Classes>,
) -> RoundUse {
    let traces = ladder.traces;
    let cohort = lanes.len();
    let sent: Vec<std::borrow::Cow<'_, [u32]>> =
        lanes.iter().map(|lane| ladder.sent(lane)).collect();
    let admissions: Vec<Result<PrefixAdmission, PrefixNoRow>> = lanes
        .iter()
        .zip(&sent)
        .map(|(lane, ids)| admit_turn(serving, &traces[lane.trace][lane.turn], ids, cohort))
        .collect();
    let mut round = RoundUse::default();
    for admission in admissions.iter().flatten() {
        if admission.resume.prefix_len > 0 && serving.overflow_virtual(admission.resume.prefix_slot)
        {
            round.restores += 1;
        }
    }
    let mut tally = Classes::default();
    for ((lane, admission), ids) in lanes.iter_mut().zip(admissions).zip(&sent) {
        let Ok(admission) = admission else {
            tally.refused += 1;
            // The session ends: the caller's turn advance retires the lane.
            lane.turn = traces[lane.trace].len() - 1;
            continue;
        };
        if play_lane(
            serving, pool, ladder, lane, admission, ids, served, &mut tally, cohort,
        ) {
            round.stores += 1;
        }
    }
    if let Some(classes) = classes {
        classes.add(&tally);
    }
    round
}

/// Finish one admitted turn on `lane` and tally its re-prefill classes.
/// Returns whether the turn stored its reply leaf on a virtual row (the
/// transfer row's one user, [`RoundUse::stores`]).
#[allow(clippy::too_many_arguments)]
fn play_lane(
    serving: &mut Serving,
    pool: &PagePool,
    ladder: &Ladder<'_>,
    lane: &mut Lane,
    admission: PrefixAdmission,
    ids: &[u32],
    served: &mut Vec<Vec<u32>>,
    tally: &mut Classes,
    cohort: usize,
) -> bool {
    let traces = ladder.traces;
    let input = &traces[lane.trace][lane.turn];
    let len = ids.len();
    let computed = served
        .iter()
        .map(|prompt| common_prefix(prompt, ids))
        .max()
        .unwrap_or(0);
    let reply = ladder.reply(lane);
    // What the previous turn's leaf met at this admission: the rules'
    // evidence, read before this turn's own store.
    if let Some(slot) = lane.leaf_slot {
        let continued =
            lane.reply_end > lane.prompt && admission.resume.prefix_len >= lane.reply_end;
        let resident = serving.cached.iter().any(|entry| entry.slot == slot);
        lane.leaf_fate = Some(match (continued, resident) {
            (true, _) => LeafFate::Continued,
            (false, true) => LeafFate::CameBack,
            (false, false) => LeafFate::Lost,
        });
    }
    let store_reply = ladder.rule.stores(lane.leaf_fate);
    let played = finish_turn(
        serving,
        pool,
        input,
        ids,
        admission,
        ladder.speculative,
        reply.as_deref(),
        store_reply,
        cohort,
    );
    let stored = played
        .leaf_slot
        .is_some_and(|slot| serving.overflow_virtual(slot));
    // The previous turn's reply: the tokens of that reply this turn
    // prefilled again, and whether the admission reached past them.
    let reply_to = lane.reply_end.max(lane.decoded_end).min(len);
    let reply_lost = reply_to.saturating_sub(played.cached.max(lane.prompt));
    // The baseline counts what the boot already computed: prompts it
    // served, and the reply the last turn decoded (the tokens a reply
    // leaf can spare).
    let lost = computed.max(reply_to).saturating_sub(played.cached);
    tally.turns += 1;
    tally.prompt += len;
    tally.cached += played.cached;
    tally.new += len - played.cached - lost;
    if lane.reply_end > lane.prompt && played.cached >= lane.reply_end {
        tally.reply_hits += 1;
    }
    match played.reply_skip {
        Some("no_free_row") => tally.no_free_row += 1,
        Some(_) => tally.skipped += 1,
        None => {}
    }
    if lane.reply_end > lane.prompt {
        tally.reply_dropped += reply_lost;
    } else if lane.reply_skip == Some("no_free_row") {
        tally.reply_no_row += reply_lost;
    } else {
        tally.reply += reply_lost;
    }
    let rest = lost - reply_lost;
    if lane.turn == 0 {
        tally.first += rest;
    } else if played.cached < lane.checkpoint {
        tally.evicted += rest;
    } else {
        tally.other += rest;
    }
    lane.checkpoint = played.cached.max(played.store);
    lane.prompt = len;
    lane.reply_end = played.reply_end;
    lane.reply_skip = played.reply_skip;
    let decoded = ladder.decoded_len(lane);
    lane.decoded_end = if decoded > 0 { len + decoded } else { 0 };
    lane.leaf_slot = played.leaf_slot;
    let key = lane.trace + lane.instance as usize * traces.len();
    if served.len() <= key {
        served.resize(key + 1, Vec::new());
    }
    if served[key].len() < len {
        served[key] = ids.to_vec();
    }
    stored
}

/// The ladder on one boot, C1 to C32: per level a warm pass (each lane's
/// first two turns of `SEEDED[..C]`), then a measured pass that restarts at
/// `SEEDED[0]` and hands the next session to a lane whose session ended,
/// until the request count for that level. Lanes move in lock-step rounds
/// unless the ladder is [`Ladder::paced`]; the per-class split is a model
/// [INFERENCE], the cache decisions are production code.
/// `speculative` stores MTP rows (the card's mtp-only package); `replies`
/// names the reply arm: its boot also keeps decode-end rows under them.
fn ladder_classes(exact_continue: bool, ladder: &Ladder<'_>) -> Vec<Level> {
    let (mut serving, pool) =
        boot_for(exact_continue, ladder.speculative, ladder.replies.is_some());
    let mut served: Vec<Vec<u32>> = vec![Vec::new(); ladder.traces.len()];
    run_ladder(&mut serving, &pool, &mut served, ladder)
}

/// [`ladder_classes`] on a boot an earlier ladder already used (the card runs
/// its own-replies ladder after the matched one, on the same boot).
pub(super) fn run_ladder(
    serving: &mut Serving,
    pool: &PagePool,
    served: &mut Vec<Vec<u32>>,
    ladder: &Ladder<'_>,
) -> Vec<Level> {
    let traces = ladder.traces;
    let mut instances = Instances {
        fresh: ladder.fresh_replies,
        last: 0,
    };
    let mut levels = Vec::new();
    for (width, requests) in [1usize, 4, 8, 16, 32].into_iter().zip(ladder.requests) {
        let mut lanes = fresh_lanes(width, &mut instances);
        let mut rounds = Vec::new();
        for _ in 0..2 {
            lanes.retain(|lane| lane.turn < traces[lane.trace].len());
            rounds.push(play_round(serving, pool, ladder, &mut lanes, served, None));
            for lane in &mut lanes {
                lane.turn += 1;
            }
        }
        let start = Rows::of(serving);
        let mut next = width;
        let mut classes = Classes::default();
        let mut exhausted = 0;
        if let Some(think) = ladder.paced {
            paced_window(
                serving,
                pool,
                served,
                ladder,
                think,
                (width, requests),
                &mut instances,
                &mut classes,
                &mut rounds,
            );
        } else {
            let mut lanes = fresh_lanes(width, &mut instances);
            while classes.turns + classes.refused < requests && !lanes.is_empty() {
                rounds.push(play_round(
                    serving,
                    pool,
                    ladder,
                    &mut lanes,
                    served,
                    Some(&mut classes),
                ));
                lanes.retain_mut(|lane| {
                    let more = hand_off(lane, ladder, &mut next, &mut instances);
                    exhausted += usize::from(!more);
                    more
                });
            }
        }
        // The invariant's per-window witness: no reply-driven release ever
        // took an exact or head row a restore had already admitted from.
        assert_eq!(
            serving.reply_row_displacements, 0,
            "a reply row displaced a hit prefix row"
        );
        assert_reply_account(serving);
        levels.push(Level {
            classes,
            rows: Rows::of(serving).since(&start),
            exhausted,
            rounds,
        });
    }
    levels
}

/// `ladder.py`'s measured window, seconds.
const WINDOW_S: f64 = 60.0;

/// Advance `lane` past its finished turn: the next turn, or — its session
/// over — the next session in pool order. `false`: `--no-repeat` handed out
/// every session this window, so the lane idles for the rest of it.
fn hand_off(
    lane: &mut Lane,
    ladder: &Ladder<'_>,
    next: &mut usize,
    instances: &mut Instances,
) -> bool {
    let traces = ladder.traces;
    lane.turn += 1;
    if lane.turn < traces[lane.trace].len() {
        return true;
    }
    if ladder.no_repeat && *next >= traces.len() {
        return false;
    }
    *lane = fresh_lane_at(*next % traces.len(), instances.next());
    *next += 1;
    true
}

/// One turn's decode time on the paced clock: its `max_tokens` (the
/// recorded completion length) at `rate` tokens per second per lane.
fn turn_ns(ladder: &Ladder<'_>, trace: usize, turn: usize, rate: f64) -> u64 {
    (ladder.traces[trace][turn].budget.max(1) as f64 / rate * 1e9) as u64
}

/// The paced schedule with no boot behind it: a lane ready at `ready` for
/// `(trace, turn)` finishes that turn after its think and decode time.
fn paced_end(
    ladder: &Ladder<'_>,
    think: &[Vec<u64>],
    (trace, turn): (usize, usize),
    ready: u64,
    rate: f64,
) -> u64 {
    ready + think[trace][turn] + turn_ns(ladder, trace, turn, rate)
}

/// The turns a paced window of `width` lanes completes at `rate`: the
/// schedule alone, which no cache decision moves (a refusal would end a
/// session early; the fit ignores that).
fn paced_turns(ladder: &Ladder<'_>, think: &[Vec<u64>], width: usize, rate: f64) -> usize {
    let traces = ladder.traces;
    let window = (WINDOW_S * 1e9) as u64;
    let mut at: Vec<(usize, usize)> = (0..width).map(|trace| (trace, 0)).collect();
    let mut clock: std::collections::BinaryHeap<std::cmp::Reverse<(u64, usize)>> = at
        .iter()
        .enumerate()
        .map(|(lane, &spot)| std::cmp::Reverse((paced_end(ladder, think, spot, 0, rate), lane)))
        .collect();
    let mut next = width;
    let mut done = 0;
    while let Some(std::cmp::Reverse((end, lane))) = clock.pop() {
        if end > window {
            continue;
        }
        done += 1;
        let (trace, turn) = &mut at[lane];
        *turn += 1;
        if *turn >= traces[*trace].len() {
            if ladder.no_repeat && next >= traces.len() {
                continue;
            }
            (*trace, *turn) = (next % traces.len(), 0);
            next += 1;
        }
        let end = paced_end(ladder, think, (*trace, *turn), end, rate);
        clock.push(std::cmp::Reverse((end, lane)));
    }
    done
}

/// The per-lane decode rate at which a paced window of `width` lanes
/// completes `requests` turns (bisection; the count rises with the rate).
fn paced_rate(ladder: &Ladder<'_>, think: &[Vec<u64>], width: usize, requests: usize) -> f64 {
    let (mut slow, mut fast) = (1.0_f64, 1.0e6_f64);
    for _ in 0..80 {
        let mid = (slow * fast).sqrt();
        if paced_turns(ladder, think, width, mid) < requests {
            slow = mid;
        } else {
            fast = mid;
        }
    }
    fast
}

/// [`Ladder::paced`]'s measured window: every lane admits its turn after the
/// turn's think time (from 0, or from its previous turn's finish) and
/// finishes it its decode time later; the boot sees the admissions and
/// finishes of all lanes in time order, each admitted turn holding its rows
/// and pins until its finish. A turn finished after the window still plays
/// (the server finishes it) but is not counted, as `ladder.py` counts only
/// in-window turns; no turn starts after the window. One [`RoundUse`] per
/// admission and per finish.
#[allow(clippy::too_many_arguments)]
fn paced_window(
    serving: &mut Serving,
    pool: &PagePool,
    served: &mut Vec<Vec<u32>>,
    ladder: &Ladder<'_>,
    think: &[Vec<u64>],
    (width, requests): (usize, usize),
    instances: &mut Instances,
    classes: &mut Classes,
    rounds: &mut Vec<RoundUse>,
) {
    let traces = ladder.traces;
    let rate = paced_rate(ladder, think, width, requests);
    let window = (WINDOW_S * 1e9) as u64;
    let mut lanes = fresh_lanes(width, instances);
    let mut admitted: Vec<Option<(PrefixAdmission, Vec<u32>)>> = (0..width).map(|_| None).collect();
    // Each lane's next event: its admission, or (once admitted) its finish.
    let mut clock: std::collections::BinaryHeap<std::cmp::Reverse<(u64, usize)>> = lanes
        .iter()
        .enumerate()
        .map(|(index, lane)| std::cmp::Reverse((think[lane.trace][lane.turn], index)))
        .collect();
    let mut next = width;
    let mut late = Classes::default();
    while let Some(std::cmp::Reverse((now, index))) = clock.pop() {
        let lane = &mut lanes[index];
        let ready = if let Some((admission, ids)) = admitted[index].take() {
            let tally = if now <= window {
                &mut *classes
            } else {
                &mut late
            };
            let stored = play_lane(
                serving, pool, ladder, lane, admission, &ids, served, tally, width,
            );
            rounds.push(RoundUse {
                restores: 0,
                stores: u32::from(stored),
            });
            now
        } else if now >= window {
            continue;
        } else {
            let ids = ladder.sent(lane).into_owned();
            match admit_turn(serving, &traces[lane.trace][lane.turn], &ids, width) {
                Ok(admission) => {
                    rounds.push(RoundUse {
                        restores: u32::from(
                            admission.resume.prefix_len > 0
                                && serving.overflow_virtual(admission.resume.prefix_slot),
                        ),
                        stores: 0,
                    });
                    admitted[index] = Some((admission, ids));
                    let end = now + turn_ns(ladder, lane.trace, lane.turn, rate);
                    clock.push(std::cmp::Reverse((end, index)));
                    continue;
                }
                Err(PrefixNoRow) => {
                    // A 503 answers at once and ends the session.
                    classes.refused += 1;
                    lane.turn = traces[lane.trace].len() - 1;
                    now
                }
            }
        };
        if hand_off(lane, ladder, &mut next, instances) {
            let start = ready + think[lane.trace][lane.turn];
            clock.push(std::cmp::Reverse((start, index)));
        }
    }
}

/// Per trace and turn, the think time `ladder.py` sleeps before sending the
/// turn: the trace's recorded `think_ms`, 0 on a session's first turn.
pub(super) fn trace_think_ns(ids: &[&str]) -> Vec<Vec<u64>> {
    ids.iter()
        .map(|id| {
            let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../tools/agent-replay/traces")
                .join(format!("{id}.json.gz"));
            let file = std::fs::File::open(&path)
                .unwrap_or_else(|error| panic!("open {}: {error}", path.display()));
            let trace: Value = serde_json::from_reader(flate2::read::GzDecoder::new(file))
                .unwrap_or_else(|error| panic!("parse {}: {error}", path.display()));
            trace["turns"]
                .as_array()
                .unwrap_or_else(|| panic!("{id}: turns"))
                .iter()
                .enumerate()
                .map(|(turn, record)| {
                    let ms = if turn == 0 {
                        0.0
                    } else {
                        record["think_ms"].as_f64().unwrap_or(0.0)
                    };
                    (ms * 1e6) as u64
                })
                .collect()
        })
        .collect()
}

/// The lanes one ladder level starts with: one per session slot.
fn fresh_lanes(width: usize, instances: &mut Instances) -> Vec<Lane> {
    (0..width)
        .map(|trace| fresh_lane_at(trace, instances.next()))
        .collect()
}

fn fresh_lane_at(trace: usize, instance: u32) -> Lane {
    Lane {
        trace,
        turn: 0,
        instance,
        checkpoint: 0,
        prompt: 0,
        reply_end: 0,
        reply_skip: None,
        decoded_end: 0,
        leaf_slot: None,
        leaf_fate: None,
    }
}

/// Per trace, per turn: the fed reply G − 1 — the tokens past the prompt a
/// finished lane's decode-end row holds — reconstructed from the recorded
/// history the way the divergence report does (`reply_divergence.rs`): the
/// conversation truncated right after the reply renders P + G + P's tail.
/// `None` when the trace has no next turn opening with an assistant reply.
/// `traces` must be rendered by the same `serving`. `rewrite` inverts the
/// recording-side rewrites by hand (a boot without the `--reply-continue`
/// normaliser); leave it off on the normalising boot, whose `chat_input`
/// already recovers the emitted text from every recorded shape.
pub(super) fn trace_reply_streams(
    serving: &Serving,
    ids: &[&str],
    traces: &[Vec<ChatInput>],
    rewrite: bool,
) -> Vec<Vec<Option<Vec<u32>>>> {
    let (_, eos, _) = markers(serving.tokenizer.as_ref());
    ids.iter()
        .zip(traces)
        .map(|(id, turns)| {
            let records = read_turns(id);
            assert_eq!(records.len(), turns.len(), "{id}: the trace's turns");
            (0..turns.len())
                .map(|i| {
                    let reply = recorded_reply(&records, i)?;
                    let mut truncated = records[i + 1].body.clone();
                    truncated["messages"] = json!(reply.history);
                    if rewrite {
                        truncated["messages"][reply.at]["content"] = json!(normalised_content(
                            &reply.content,
                            reply.has_calls,
                            reply.rule,
                        ));
                    }
                    let p = &turns[i].ids;
                    let g_full = turn_ids(serving, id, i + 1, &truncated);
                    assert_eq!(
                        &g_full[..p.len() - 2],
                        &p[..p.len() - 2],
                        "{id} turn {i}: the truncation keeps P"
                    );
                    assert_eq!(
                        &g_full[g_full.len() - 2..],
                        &p[p.len() - 2..],
                        "{id} turn {i}: the render tail"
                    );
                    let g = &g_full[p.len()..g_full.len() - 2];
                    assert_eq!(
                        g.last(),
                        Some(&eos),
                        "{id} turn {i}: G ends in the terminal EOS"
                    );
                    Some(g[..g.len() - 1].to_vec())
                })
                .collect()
        })
        .collect()
}

/// The reply message turn `i`'s next turn opens with, and the rewrite rule
/// that inverts what the client's recording kept.
struct RecordedReply {
    history: Vec<Value>,
    at: usize,
    content: String,
    has_calls: bool,
    rule: Normalisation,
}

fn recorded_reply(records: &[TraceTurn], i: usize) -> Option<RecordedReply> {
    if i + 1 >= records.len() {
        return None;
    }
    let prev = records[i].body["messages"].as_array().expect("messages");
    let next = records[i + 1].body["messages"]
        .as_array()
        .expect("messages");
    if next.len() <= prev.len() || next[prev.len()]["role"] != "assistant" {
        return None;
    }
    let at = prev.len();
    assert!(
        next[..at] == prev[..],
        "turn {i}: the next turn extends the history"
    );
    let content = next[at]["content"].as_str().unwrap_or("").to_owned();
    let has_calls = next[at]["tool_calls"]
        .as_array()
        .is_some_and(|calls| !calls.is_empty());
    let rule = if has_calls && content == "." {
        Normalisation::PlaceholderEmpty
    } else {
        Normalisation::ParserDrop
    };
    Some(RecordedReply {
        history: next[..=at].to_vec(),
        at,
        content,
        has_calls,
        rule,
    })
}

/// The card's matched ladder as the own-replies ladder after it sees it: the
/// same sessions, whose next turns carry the recorded replies where the own
/// ladder's carry the server's, so the two share each session's first prompt
/// and nothing past it. Modelled by moving every token past the first prompt
/// to a disjoint id range [INFERENCE]; the matched ladder's decode ends
/// (`replies`, moved to a second range) are never what its next turn sends,
/// as on the card, where matched reply rows hit nothing.
pub(super) fn matched_ladder(
    serving: &Serving,
    replies: &[Vec<Option<Vec<u32>>>],
) -> (Vec<Vec<ChatInput>>, Vec<Vec<Option<Vec<u32>>>>) {
    const SENT: u32 = 1 << 30;
    const DECODED: u32 = 1 << 29;
    let traces = SEEDED
        .iter()
        .map(|id| {
            let mut turns = trace_inputs(serving, id);
            let first = turns[0].ids.len();
            for turn in turns.iter_mut().skip(1) {
                for id in std::sync::Arc::make_mut(&mut turn.ids)
                    .iter_mut()
                    .skip(first)
                {
                    *id |= SENT;
                }
            }
            turns
        })
        .collect();
    let replies = replies
        .iter()
        .map(|turns| {
            turns
                .iter()
                .map(|reply| {
                    reply
                        .as_ref()
                        .map(|g| g.iter().map(|id| id | DECODED).collect())
                })
                .collect()
        })
        .collect();
    (traces, replies)
}

pub(super) fn print_levels(
    label: &str,
    levels: &[Level],
    rows: &mut Vec<String>,
    unused: &mut Vec<String>,
) {
    let hist = |buckets: &[u64; crate::serve::metrics::ROW_AGE_BUCKETS]| {
        buckets
            .iter()
            .map(|count| count.to_string())
            .collect::<Vec<_>>()
            .join("/")
    };
    for (width, level) in [1, 4, 8, 16, 32].iter().zip(levels) {
        let c = level.classes;
        println!(
            "| {label} | {width} | {} | {} | {} | {:.1} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
            c.turns,
            c.prompt,
            c.cached,
            (c.prompt - c.cached) as f64 / c.turns as f64,
            c.new,
            c.first,
            c.evicted,
            c.reply,
            c.reply_no_row,
            c.reply_dropped,
            c.other,
            c.reply_hits,
            c.no_free_row,
            c.skipped,
            level.exhausted,
            c.refused,
        );
        let r = &level.rows;
        let reason = |name: &str| r.reply_evicted.get(name).copied().unwrap_or(0);
        rows.push(format!(
            "| {label} | {width} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
            r.stored,
            r.evictions - r.reply_in_evictions(),
            reason("superseded"),
            reason("reply_row"),
            reason("ring"),
            reason("lease"),
            reason("capacity"),
            reason("budget"),
            reason("idle"),
            reason("invalidated"),
            r.other(),
            r.taken_over,
            r.folded,
        ));
        // The stored-never-used account: per kind, the evicted rows, the
        // never-hit share, and the never-hit age histograms (buckets
        // 0 / 1 / 2-3 / 4-7 / 8-15 / 16-31 / 32+ in ring allocations and
        // finished turns).
        for kind in crate::serve::metrics::ROW_EVICTION_KINDS {
            let evicted = r.row_evictions.get(kind).copied().unwrap_or(0);
            let never = r.row_evictions_unused.get(kind).copied().unwrap_or(0);
            if evicted == 0 && never == 0 && !r.ages.contains_key(kind) {
                continue;
            }
            let ages = r.ages.get(kind);
            let share = if evicted > 0 {
                format!("{:.0}%", 100.0 * never as f64 / evicted as f64)
            } else {
                "-".into()
            };
            unused.push(format!(
                "| {label} | {width} | {kind} | {evicted} | {never} | {share} | {} | {} |",
                ages.map_or_else(|| "-".to_string(), |a| hist(&a.unused_alloc)),
                ages.map_or_else(|| "-".to_string(), |a| hist(&a.unused_turns)),
            ));
        }
    }
}

/// The per-class report behind the #1032 and #1049 findings: re-prefilled
/// tokens the boot had already computed, per measured window, off vs
/// `--exact-continue` vs `--exact-continue --reply-continue`, then the
/// card's sequence (the matched ladder, then the own-replies ladder on the
/// same boot) with and without `--no-repeat`, and every window's row
/// account. `cargo test -p ember-cli exact_continue_ladder -- --ignored
/// --nocapture`.
#[test]
#[ignore = "report: replays the 40-session ladder model per arm"]
fn ladder_reprefill_by_class() {
    let (exact, _) = boot(true);
    let traces: Vec<Vec<ChatInput>> = SEEDED.iter().map(|id| trace_inputs(&exact, id)).collect();
    let (mtp_boot, _) = boot_for(true, true, false);
    let mtp_traces: Vec<Vec<ChatInput>> = SEEDED
        .iter()
        .map(|id| trace_inputs(&mtp_boot, id))
        .collect();
    let (reply_boot, _) = boot_for(true, true, true);
    let reply_traces: Vec<Vec<ChatInput>> = SEEDED
        .iter()
        .map(|id| trace_inputs(&reply_boot, id))
        .collect();
    let replies = trace_reply_streams(&reply_boot, &SEEDED, &reply_traces, false);
    // Whether the flag's normaliser moves the matched ladder's prompts: a
    // changed prompt is a different request, so the on and off boots would
    // not decode the same tokens.
    let (mut changed, mut turns, mut moved) = (0usize, 0usize, 0usize);
    for (off, on) in mtp_traces.iter().zip(&reply_traces) {
        for (off, on) in off.iter().zip(on) {
            turns += 1;
            if off.ids != on.ids {
                changed += 1;
                let same = common_prefix(&off.ids, &on.ids);
                moved += off.ids.len().max(on.ids.len()) - same;
            }
        }
    }
    println!(
        "normaliser: {changed} of {turns} matched-ladder prompts differ on the reply boot \
         ({moved} tokens past their first difference)\n"
    );
    fn plain(traces: &[Vec<ChatInput>]) -> Ladder<'_> {
        Ladder {
            speculative: false,
            replies: None,
            traces,
            no_repeat: false,
            rule: Rule::Today,
            fresh_replies: false,
            decoded: None,
            requests: RECEIPT_REQUESTS,
            paced: None,
        }
    }
    // The MTP arm without replies isolates the reply rows' own cost: the
    // reply arm's rows are speculative, the dense arms' are not.
    let arms = [
        ("off", false, plain(&traces)),
        ("--exact-continue", true, plain(&traces)),
        (
            "--exact-continue (MTP rows)",
            true,
            Ladder {
                speculative: true,
                ..plain(&traces)
            },
        ),
        (
            "--exact-continue --reply-continue",
            true,
            Ladder {
                speculative: true,
                replies: Some(replies.as_slice()),
                ..plain(&reply_traces)
            },
        ),
    ];
    println!(
        "| arm | C | turns | prompt | cached | re-prefilled/turn | new | first turn | evicted | \
         reply | reply no_free_row | reply dropped | other | reply hits | no_free_row | \
         other skips | idle lanes | refused |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    let mut rows = Vec::new();
    let mut unused = Vec::new();
    for (label, exact_continue, ladder) in &arms {
        print_levels(
            label,
            &ladder_classes(*exact_continue, ladder),
            &mut rows,
            &mut unused,
        );
    }
    // The card: the matched ladder, then the own-replies ladder on the same
    // boot, so the own ladder starts on a ring the matched one filled.
    let (matched_off, _) = matched_ladder(&mtp_boot, &replies);
    let (matched_on, matched_replies) = matched_ladder(&reply_boot, &replies);
    for no_repeat in [false, true] {
        let tag = if no_repeat { " --no-repeat" } else { "" };
        for on in [false, true] {
            let (mut serving, pool) = boot_for(true, true, on);
            let mut served: Vec<Vec<u32>> = vec![Vec::new(); SEEDED.len()];
            let matched = Ladder {
                speculative: true,
                replies: on.then_some(matched_replies.as_slice()),
                ..plain(if on { &matched_on } else { &matched_off })
            };
            let matched_levels = run_ladder(&mut serving, &pool, &mut served, &matched);
            print_levels(
                &format!(
                    "card {}: matched ladder{tag}",
                    if on { "on" } else { "off" }
                ),
                &matched_levels,
                &mut rows,
                &mut unused,
            );
            // The off boot's own ladder sends its own replies too; only the
            // reply rows are missing.
            let own = Ladder {
                speculative: true,
                replies: on.then_some(replies.as_slice()),
                no_repeat,
                fresh_replies: true,
                decoded: Some(replies.as_slice()),
                ..plain(&reply_traces)
            };
            let label = format!(
                "card {}: own ladder after matched{tag}",
                if on { "on" } else { "off" }
            );
            print_levels(
                &label,
                &run_ladder(&mut serving, &pool, &mut served, &own),
                &mut rows,
                &mut unused,
            );
        }
    }
    // The admission rules (docs/1049 §Admission): the card sequence per rule,
    // on boots only — the matched ladder shows what the rule spares a
    // recorded-replies client, the own ladder what it costs or lifts.
    for rule in [Rule::CameBack, Rule::Continued] {
        let (mut serving, pool) = boot_for(true, true, true);
        let mut served: Vec<Vec<u32>> = vec![Vec::new(); SEEDED.len()];
        let matched = Ladder {
            speculative: true,
            replies: Some(matched_replies.as_slice()),
            rule,
            ..plain(&matched_on)
        };
        print_levels(
            &format!("card on ({rule:?}): matched ladder"),
            &run_ladder(&mut serving, &pool, &mut served, &matched),
            &mut rows,
            &mut unused,
        );
        let own = Ladder {
            speculative: true,
            replies: Some(replies.as_slice()),
            rule,
            fresh_replies: true,
            decoded: Some(replies.as_slice()),
            ..plain(&reply_traces)
        };
        print_levels(
            &format!("card on ({rule:?}): own ladder after matched"),
            &run_ladder(&mut serving, &pool, &mut served, &own),
            &mut rows,
            &mut unused,
        );
    }
    println!(
        "\n| arm | C | reply rows stored | exact evicted | superseded | reply_row | ring | \
         lease | capacity | budget | idle | invalidated | other | taken over | folded |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for row in rows {
        println!("{row}");
    }
    println!("\n| arm | C | kind | rows evicted | never hit | share | never-hit ages: ring allocs | turns |");
    println!("|---|---:|---|---:|---:|---:|---|---|");
    for row in unused {
        println!("{row}");
    }
}
