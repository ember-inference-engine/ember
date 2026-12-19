//! #998 "SNAPSHOT OVERFLOW": the card's ladder replay
//! (`exact_continue_ladder`'s card arms: the matched ladder, then the
//! own-replies `--no-repeat` ladder on the same boot, flag off and on) at a
//! modelled snapshot-ring size, and — the `--snapshot-overflow` arms — the
//! package 256 hot tier beside an Ember overflow tier of N virtual rows
//! (`install_overflow`, as the server boots it): flag off is exact demotion
//! only (nothing carved), flag on also lands reply leaves in the tier and
//! carves the one transfer row off the top.
//! `trace_serving_at_dsv41` boots the DSV41 geometry's 256 rows; this report
//! widens the ring to 512, 1,024 and a size the replay cannot fill, on the
//! production 75,403-page pool — and, when an arm shows page-capacity
//! pressure, again on an unbounded pool, so the table separates the row bound
//! from the page bound. Writes `$EMBER_RING_REPORT` as CSV when set (the
//! unbounded-page arms beside it, `-pages` before the extension); the CSV's
//! ring labels are plain integers (`1024`, `unbounded`) and carry an
//! `overflow` column (0 for the shared-ring arms). The overflow arms also
//! print their tier account — demotions, restores, evictions, resident rows
//! and the tier's bytes per rank — and the per-round transfer-row use that
//! sizes the carve.
//! `cargo test -p ember-cli ring_size_prediction -- --ignored --nocapture`.
use super::exact_continue_ladder::{
    boot_for, matched_ladder, run_ladder, trace_inputs, trace_reply_streams, trace_think_ns,
    Ladder, Level, Rows, Rule, RECEIPT_REQUESTS, SEEDED,
};
use super::snapshot_overflow::install_overflow;
use super::*;

const PAGE: usize = 128;

/// A ring the replay cannot fill: forty traces at ~20 turns and at most two
/// rows a turn stay two orders of magnitude below this, and no structure in
/// `Serving` scales with `slot_hi` (the ring is a cursor over `slot_lo..=slot_hi`,
/// the entries a `VecDeque`), so a large ring only makes `free_ring_row`'s
/// cursor scan shorter than the ring it would have had to wrap.
const UNBOUNDED_ROWS: i64 = 100_000;

/// The DSV41 pool the fixture boots (`trace_serving_at_dsv41`).
const DSV41_PAGES: usize = 75_403;

/// Card c57916's arm (a) own-replies turns per level, C1 to C32.
const CARD_OWN_REQUESTS: [usize; 5] = [49, 89, 120, 173, 196];

/// The card's static inputs: the traces as the off and on boots render them,
/// the reply streams those boots' next turns carry, the matched ladder's
/// moved-range copies of both (`matched_ladder`), and the recorded think
/// times the client's paced window sleeps.
struct Card {
    matched_off: Vec<Vec<ChatInput>>,
    matched_on: Vec<Vec<ChatInput>>,
    matched_replies: Vec<Vec<Option<Vec<u32>>>>,
    replies: Vec<Vec<Option<Vec<u32>>>>,
    reply_traces: Vec<Vec<ChatInput>>,
    think: Vec<Vec<u64>>,
}

impl Card {
    fn load() -> Self {
        let (mtp_boot, _) = boot_for(true, true, false);
        let (reply_boot, _) = boot_for(true, true, true);
        let reply_traces: Vec<Vec<ChatInput>> = SEEDED
            .iter()
            .map(|id| trace_inputs(&reply_boot, id))
            .collect();
        let replies = trace_reply_streams(&reply_boot, &SEEDED, &reply_traces, false);
        let (matched_on, matched_replies) = matched_ladder(&reply_boot, &replies);
        let (matched_off, _) = matched_ladder(&mtp_boot, &replies);
        Card {
            matched_off,
            matched_on,
            matched_replies,
            replies,
            reply_traces,
            think: trace_think_ns(&SEEDED),
        }
    }
}

/// One boot's card sequence and the facts that name what bound it.
struct Arm {
    /// The matched ladder's measured windows (no reply rows can hit there).
    matched: Vec<Level>,
    /// The own-replies `--no-repeat` ladder's measured windows, on the boot
    /// the matched one already filled.
    own: Vec<Level>,
    /// The boot's whole row account (both ladders, warm passes included).
    rows: Rows,
    /// Resident rows and pages at boot end.
    resident: usize,
    resident_pages: u64,
    /// The pool's peak in-use pages and its capacity: how close the page
    /// bound came to binding.
    watermark: usize,
    pool_pages: usize,
    /// The overflow tier's own account at boot end (None: no tier installed).
    overflow: Option<OverflowMetrics>,
}

impl Arm {
    /// Whether the page pool, not the ring, capped this boot: reply leaves
    /// evicted for page capacity, or a pool that peaked at its last pages.
    fn page_pressure(&self) -> bool {
        self.rows
            .reply_evicted
            .get("capacity")
            .copied()
            .unwrap_or(0)
            > 0
            || self.watermark + 1 >= self.pool_pages
    }
}

/// [`boot_for`](super::exact_continue_ladder::boot_for) with the snapshot ring
/// widened to `rows` (rows `1..=rows`; the fixture boots `1..=256`, and only
/// the cursor's ceiling changes: `slot_lo`, `next_slot` and the empty
/// reservation and alias sets are what the fixture already set). With
/// `unbounded_pages`, the docs/88 page capacity comes off and the pool grows
/// fourfold with `backed` to match, so rows are the only bound.
/// `overflow_rows` installs the Ember overflow tier the server's
/// `--snapshot-overflow` boots (`install_overflow`): on a `--reply-continue`
/// boot the one transfer row comes off the top and the reply leaves key
/// virtual rows above it, so the hot tier the exact checkpoints see is
/// `rows - 1` deep; without the flag nothing is carved and the tier takes
/// exact demotions only.
fn ring_boot(
    on: bool,
    rows: i64,
    unbounded_pages: bool,
    overflow_rows: Option<i64>,
) -> (Serving, PagePool) {
    let (mut serving, pool) = boot_for(true, true, on);
    serving.slot_hi = rows;
    if let Some(overflow_rows) = overflow_rows {
        install_overflow(&mut serving, overflow_rows, 0);
    }
    if !unbounded_pages {
        return (serving, pool);
    }
    let pages = DSV41_PAGES * 4;
    serving
        .prefix_boot
        .as_mut()
        .expect("trace boot")
        .capacity_pages = None;
    serving.backed = Some(BackedPages {
        pages: pages as u64,
        page_bytes: 113_920,
    });
    let big = PagePool::new(pages);
    serving.kv_pool = Some(big.clone());
    (serving, big)
}

/// The card's sequence on one boot: the matched ladder, then the own-replies
/// `--no-repeat` ladder on the same boot (`ladder_reprefill_by_class`'s card
/// arms, `--no-repeat` as the card's client runs). The own ladder samples a
/// fresh reply stream per session instance, as `ladder.py --own-replies`
/// does, and measures card (a)'s own-replies request counts per level. Both
/// windows are paced ([`Ladder::paced`]): the card's client runs a 60 s
/// closed-loop window per level, not lock-step rounds.
fn card_arm(
    card: &Card,
    on: bool,
    rows: i64,
    unbounded_pages: bool,
    overflow_rows: Option<i64>,
) -> Arm {
    let (mut serving, pool) = ring_boot(on, rows, unbounded_pages, overflow_rows);
    let mut served: Vec<Vec<u32>> = vec![Vec::new(); SEEDED.len()];
    let matched = Ladder {
        speculative: true,
        replies: on.then_some(card.matched_replies.as_slice()),
        traces: if on {
            &card.matched_on
        } else {
            &card.matched_off
        },
        no_repeat: false,
        rule: Rule::Today,
        fresh_replies: false,
        decoded: None,
        requests: RECEIPT_REQUESTS,
        paced: Some(&card.think),
    };
    let matched = run_ladder(&mut serving, &pool, &mut served, &matched);
    let own = Ladder {
        speculative: true,
        replies: on.then_some(card.replies.as_slice()),
        traces: &card.reply_traces,
        no_repeat: true,
        rule: Rule::Today,
        fresh_replies: true,
        decoded: Some(card.replies.as_slice()),
        requests: CARD_OWN_REQUESTS,
        paced: Some(&card.think),
    };
    let own = run_ladder(&mut serving, &pool, &mut served, &own);
    Arm {
        matched,
        own,
        rows: Rows::of(&serving),
        resident: serving.cached.len(),
        resident_pages: serving.cached.iter().map(|entry| entry.pages(PAGE)).sum(),
        watermark: pool.watermark(),
        pool_pages: pool.capacity(),
        overflow: serving.overflow_gauge(),
    }
}

/// One CSV sink: the header once, one row per (`ring`, `overflow`, C, arm)
/// appended as the arms finish, so a later failure keeps the arms that ran.
struct Csv {
    path: Option<String>,
}

impl Csv {
    fn new(path: Option<String>) -> Self {
        Self { path }
    }

    fn row(&self, ring: &str, overflow: &str, arm: &Arm, on: bool, matched: &[Level]) {
        use std::io::Write as _;
        let Some(path) = self.path.as_deref() else {
            return;
        };
        let fresh = !std::path::Path::new(path).exists();
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .unwrap_or_else(|error| panic!("{path}: the ring report CSV admits: {error:#}"));
        if fresh {
            writeln!(
                file,
                "ring,overflow,c,arm,turns,reprefill_per_turn,matched_reprefill_per_turn,\
                 reply_hits,new,first,evicted,reply,reply_no_free_row,reply_dropped,other,refused"
            )
            .expect("the header writes");
        }
        for ((width, own), matched) in [1usize, 4, 8, 16, 32].iter().zip(&arm.own).zip(matched) {
            let c = own.classes;
            let m = matched.classes;
            let per = |tokens: usize| tokens as f64 / c.turns as f64;
            writeln!(
                file,
                "{ring},{overflow},{width},{},{},{:.1},{:.1},{},{:.1},{:.1},{:.1},{:.1},{:.1},{:.1},{:.1},{}",
                if on { "on" } else { "off" },
                c.turns,
                per(c.prompt - c.cached),
                (m.prompt - m.cached) as f64 / m.turns as f64,
                c.reply_hits,
                per(c.new),
                per(c.first),
                per(c.evicted),
                per(c.reply),
                per(c.reply_no_row),
                per(c.reply_dropped),
                per(c.other),
                c.refused,
            )
            .expect("the row writes");
        }
    }
}

/// The overflow arms' transfer-row account: per C, the restores from the
/// tier (reply leaves and demoted exact checkpoints alike, each staged
/// through its turn's own destination row — no transfer row) and the reply
/// stores (the only user of the carve's one row, sequentially on the
/// scheduler thread; 0 with the flag off, when nothing is carved), each as a
/// max and mean per [`Level::rounds`] entry (one admission or finish on the
/// paced card windows, so a store never shares an entry with another).
fn print_transfer_use(label: &str, arm: &Arm) {
    println!("\n| {label} | C | rounds | restores/round max / mean | stores/round max / mean |");
    println!("|---|---:|---:|---:|---:|");
    for (width, level) in [1usize, 4, 8, 16, 32].iter().zip(&arm.own) {
        let rounds = level.rounds.len();
        let mean = |select: fn(&super::exact_continue_ladder::RoundUse) -> u32| {
            level.rounds.iter().map(select).sum::<u32>() as f64 / rounds as f64
        };
        let max = |select: fn(&super::exact_continue_ladder::RoundUse) -> u32| {
            level.rounds.iter().map(select).max().unwrap_or(0)
        };
        println!(
            "| {width} | {rounds} | {} / {:.2} | {} / {:.2} |",
            max(|round| round.restores),
            mean(|round| round.restores),
            max(|round| round.stores),
            mean(|round| round.stores),
        );
    }
    if let Some(tier) = arm.overflow.as_ref() {
        println!(
            "{label}: {} store(s) skipped for the held transfer row; restores stage through \
             the destination row and contend for nothing",
            tier.no_scratch_stores,
        );
    }
}

/// The prediction table behind #998 item 3: re-prefilled tokens per turn the
/// boot had already computed, per ring size, on the card's own sequence.
#[test]
#[ignore = "report: replays the card's ladder model per ring size"]
fn ring_size_prediction() {
    let whole = std::time::Instant::now();
    let card = Card::load();
    println!(
        "traces and replies: {:.0} s\n",
        whole.elapsed().as_secs_f64()
    );
    let csv = Csv::new(
        std::env::var("EMBER_RING_REPORT")
            .ok()
            .filter(|path| !path.is_empty()),
    );
    let pages_csv = csv.path.as_deref().map(|path| {
        path.strip_suffix(".csv").map_or_else(
            || format!("{path}-pages"),
            |stem| format!("{stem}-pages.csv"),
        )
    });
    let pages_csv = Csv::new(pages_csv);
    // `EMBER_RING_ARMS` runs only the arms whose label contains it, so a
    // design change can refresh one arm's rows in an existing report CSV.
    let only = std::env::var("EMBER_RING_ARMS").ok();
    let wanted = |label: &str| {
        only.as_deref()
            .is_none_or(|fragment| label.contains(fragment))
    };
    // The shared-ring arms: the declared snapshot ring at modelled sizes, the
    // reply rows competing for the same rows (flag off = no reply rows).
    let sizes: [(i64, &str); 4] = [
        (256, "256"),
        (512, "512"),
        (1_024, "1024"),
        (UNBOUNDED_ROWS, "unbounded"),
    ];
    // The overflow arms: the package 256 hot tier beside an Ember tier of N
    // virtual rows (`--snapshot-overflow`), flag off (exact demotion only,
    // nothing carved) and on (the reply leaves share the tier and the one
    // transfer row comes off the top).
    let overflow_sizes: [(i64, &str); 2] = [(256, "256"), (768, "768")];
    println!(
        "| ring | overflow | pages | C | arm | turns | re-prefilled/turn (own) | reply \
         hits/turns | matched re-prefilled/turn | no_free_row | evicted ring/reply_row | \
         exact evicted |"
    );
    println!("|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|");
    let mut diagnostics = Vec::new();
    let mut pressure = false;
    for &(rows, label) in &sizes {
        if !wanted(label) {
            continue;
        }
        for on in [false, true] {
            let at = std::time::Instant::now();
            let arm = card_arm(&card, on, rows, false, None);
            csv.row(label, "0", &arm, on, &arm.matched);
            for ((width, own), matched) in [1usize, 4, 8, 16, 32]
                .iter()
                .zip(&arm.own)
                .zip(&arm.matched)
            {
                let c = own.classes;
                let r = &own.rows;
                let reason = |name: &str| r.reply_evicted.get(name).copied().unwrap_or(0);
                println!(
                    "| {label} | 0 | 75,403 | {width} | {} | {} | {:.1} | {} / {} | {:.1} | {} | \
                     {}/{} | {} |",
                    if on { "on" } else { "off" },
                    c.turns,
                    (c.prompt - c.cached) as f64 / c.turns as f64,
                    c.reply_hits,
                    c.turns,
                    (matched.classes.prompt - matched.classes.cached) as f64
                        / matched.classes.turns as f64,
                    c.no_free_row,
                    reason("ring"),
                    reason("reply_row"),
                    r.evictions - r.reply_in_evictions(),
                );
            }
            pressure |= arm.page_pressure();
            diagnostics.push(format!(
                "| {label} | 0 | 75,403 | {} | {} | {} | {} | {} | {} / {} | {} |",
                if on { "on" } else { "off" },
                arm.rows.stored,
                arm.resident,
                arm.resident_pages,
                arm.watermark,
                arm.pool_pages,
                arm.rows.reply_evicted.get("capacity").copied().unwrap_or(0),
                arm.rows
                    .reply_evicted
                    .get("no_scratch")
                    .copied()
                    .unwrap_or(0),
            ));
            println!(
                "ring {label} {}: {:.0} s\n",
                if on { "on" } else { "off" },
                at.elapsed().as_secs_f64()
            );
        }
    }
    let mut tier_rows = Vec::new();
    for &(rows, overflow) in &overflow_sizes {
        let label = format!("256+O{overflow}");
        if !wanted(&label) {
            continue;
        }
        for on in [false, true] {
            let at = std::time::Instant::now();
            let arm = card_arm(&card, on, 256, false, Some(rows));
            csv.row("256", overflow, &arm, on, &arm.matched);
            for ((width, own), matched) in [1usize, 4, 8, 16, 32]
                .iter()
                .zip(&arm.own)
                .zip(&arm.matched)
            {
                let c = own.classes;
                let r = &own.rows;
                let reason = |name: &str| r.reply_evicted.get(name).copied().unwrap_or(0);
                println!(
                    "| 256 | {overflow} | 75,403 | {width} | {} | {} | {:.1} | {} / {} | {:.1} | \
                     {} | {}/{} | {} |",
                    if on { "on" } else { "off" },
                    c.turns,
                    (c.prompt - c.cached) as f64 / c.turns as f64,
                    c.reply_hits,
                    c.turns,
                    (matched.classes.prompt - matched.classes.cached) as f64
                        / matched.classes.turns as f64,
                    c.no_free_row,
                    reason("ring"),
                    reason("reply_row"),
                    r.evictions - r.reply_in_evictions(),
                );
            }
            pressure |= arm.page_pressure();
            diagnostics.push(format!(
                "| 256 | {overflow} | 75,403 | {} | {} | {} | {} | {} | {} / {} | {} |",
                if on { "on" } else { "off" },
                arm.rows.stored,
                arm.resident,
                arm.resident_pages,
                arm.watermark,
                arm.pool_pages,
                arm.rows.reply_evicted.get("capacity").copied().unwrap_or(0),
                arm.rows
                    .reply_evicted
                    .get("no_scratch")
                    .copied()
                    .unwrap_or(0),
            ));
            if let Some(tier) = arm.overflow.as_ref() {
                tier_rows.push(format!(
                    "| 256+O{overflow} | {} | {} | {}/{} | {} | {}/{} | {} | {} | {} | {:.3} |",
                    if on { "on" } else { "off" },
                    tier.demotions,
                    tier.restores_exact,
                    tier.restores_reply,
                    tier.evicted_exact,
                    tier.resident_exact,
                    tier.resident_reply,
                    tier.rows,
                    tier.no_scratch_stores,
                    tier.scratch_admissions,
                    rows as f64 * crate::warm_restart::STATE_ROW_BYTES as f64
                        / (1_u64 << 30) as f64,
                ));
            }
            print_transfer_use(&label, &arm);
            println!(
                "arm {label} {}: {:.0} s\n",
                if on { "on" } else { "off" },
                at.elapsed().as_secs_f64()
            );
        }
    }
    if !pressure {
        println!(
            "the page pool never binds on this replay: no arm evicted a reply leaf for page \
             capacity or peaked at the pool's last pages, so the ring is the only bound and \
             the unbounded-page pass would repeat the table above"
        );
    } else {
        println!(
            "\n| ring | overflow | pages | C | arm | turns | re-prefilled/turn (own) | reply \
             hits/turns | matched re-prefilled/turn | no_free_row | evicted ring/reply_row | \
             exact evicted |"
        );
        println!("|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|");
        for &(rows, label) in &sizes {
            for on in [false, true] {
                let arm = card_arm(&card, on, rows, true, None);
                pages_csv.row(label, "0", &arm, on, &arm.matched);
                for ((width, own), matched) in [1usize, 4, 8, 16, 32]
                    .iter()
                    .zip(&arm.own)
                    .zip(&arm.matched)
                {
                    let c = own.classes;
                    let r = &own.rows;
                    let reason = |name: &str| r.reply_evicted.get(name).copied().unwrap_or(0);
                    println!(
                        "| {label} | 0 | unbounded | {width} | {} | {} | {:.1} | {} / {} | {:.1} | \
                         {} | {}/{} | {} |",
                        if on { "on" } else { "off" },
                        c.turns,
                        (c.prompt - c.cached) as f64 / c.turns as f64,
                        c.reply_hits,
                        c.turns,
                        (matched.classes.prompt - matched.classes.cached) as f64
                            / matched.classes.turns as f64,
                        c.no_free_row,
                        reason("ring"),
                        reason("reply_row"),
                        r.evictions - r.reply_in_evictions(),
                    );
                }
                diagnostics.push(format!(
                    "| {label} | 0 | unbounded | {} | {} | {} | {} | {} / {} | 0 |",
                    if on { "on" } else { "off" },
                    arm.rows.stored,
                    arm.resident,
                    arm.resident_pages,
                    arm.watermark,
                    arm.pool_pages,
                ));
            }
        }
    }
    println!(
        "\n| ring | overflow | pages | arm | reply rows stored | resident rows | resident pages | \
         pool peak / capacity | reply evicted `capacity`/`no_scratch` |"
    );
    println!("|---|---|---|---|---:|---:|---:|---:|---:|");
    for row in diagnostics {
        println!("{row}");
    }
    println!(
        "\n| overflow arm | flag | demotions | restores exact/reply | evicted exact | resident \
         exact/reply | tier rows | no-scratch stores | scratch admissions | tier GiB/rank |"
    );
    println!("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|");
    for row in tier_rows {
        println!("{row}");
    }
    println!(
        "\nring_size_prediction: {:.0} s",
        whole.elapsed().as_secs_f64()
    );
}

/// The overflow arm's attribution account (docs/1106-reply-ring.md §4 is the
/// reply-ring forerunner): where the reply hits the N-row overflow tier
/// loses against the shared ring went, and what the tier did for the exact
/// checkpoints. Replays only the contrasting arms — the shared 256 boot with
/// the flag on, the same boot with the one carved row and no tier (the
/// carve's cost), and the 256+O256 overflow arm with the flag on and off —
/// and prints, per C16/C32 window, the full reply-eviction reason map, the
/// exact-row evictions and the fold counts, then each overflow arm's tier
/// account. `cargo test -p ember-cli ring_eviction_attribution -- --ignored
/// --nocapture`.
#[test]
#[ignore = "report: attributes the overflow arms' evictions"]
fn ring_eviction_attribution() {
    let whole = std::time::Instant::now();
    let card = Card::load();
    println!(
        "traces and replies: {:.0} s\n",
        whole.elapsed().as_secs_f64()
    );
    let arms: [(&str, bool, i64, Option<i64>); 4] = [
        ("shared 256 on", true, 256, None),
        ("shared 255 on (the carve, no tier)", true, 255, None),
        ("256+O256 on", true, 256, Some(256)),
        ("256+O256 off", false, 256, Some(256)),
    ];
    for &(label, on, rows, overflow) in &arms {
        let at = std::time::Instant::now();
        let arm = card_arm(&card, on, rows, false, overflow);
        for (width, level) in [16usize, 32].iter().zip(&arm.own[3..]) {
            let r = &level.rows;
            let reasons = r
                .reply_evicted
                .iter()
                .map(|(reason, count)| format!("{reason} {count}"))
                .collect::<Vec<_>>()
                .join(", ");
            println!(
                "| {label} | C{width} own | turns {} | hits {} | stored {} | folded {} | \
                 taken over {} | reply evicted: {} | exact evicted {} |",
                level.classes.turns,
                level.classes.reply_hits,
                r.stored,
                r.folded,
                r.taken_over,
                if reasons.is_empty() { "-" } else { &reasons },
                r.evictions - r.reply_in_evictions(),
            );
        }
        for (width, level) in [16usize, 32].iter().zip(&arm.matched[3..]) {
            let m = level.classes;
            println!(
                "| {label} | C{width} matched | re-prefill/turn {:.1} |",
                (m.prompt - m.cached) as f64 / m.turns as f64,
            );
        }
        if let Some(tier) = arm.overflow.as_ref() {
            println!(
                "{label} tier: demotions {}, restores exact/reply {}/{}, evicted exact {}, \
                 resident exact/reply {}/{} of {} rows, {} no-scratch store(s)",
                tier.demotions,
                tier.restores_exact,
                tier.restores_reply,
                tier.evicted_exact,
                tier.resident_exact,
                tier.resident_reply,
                tier.rows,
                tier.no_scratch_stores,
            );
        }
        println!("{label}: {:.0} s\n", at.elapsed().as_secs_f64());
    }
    println!(
        "ring_eviction_attribution: {:.0} s",
        whole.elapsed().as_secs_f64()
    );
}
