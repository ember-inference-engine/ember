//! The `mtp` tests, moved out of `mtp.rs` unchanged.
mod ledger;
mod wide;
use super::*;

const EOS: u32 = 248044; // `<|im_end|>`, the reference package's own stop id
const EOS2: u32 = 248046;
const VOCAB: u32 = 248320;

fn limits(max_new: usize) -> Limits {
    Limits {
        max_new_tokens: max_new,
        context_tokens: 512,
        eos_ids: vec![EOS, EOS2],
        eos: EosPolicy::default(),
        lag_tokens: Some(1),
        vocab: VOCAB,
    }
}

/// A lane as the prefill admits it: 53 prompt tokens consumed, the
/// prefill's own sample `first` counted, published and pending.
fn lane(lim: &Limits, first: u32) -> Lane {
    Lane::admit(7, 53, first, lim)
}

fn words(r: &Record) -> Vec<i64> {
    let mut w = vec![0i64; RECORD_FIELD_WORDS + r.tokens.len()];
    w[0] = r.generation;
    w[1] = r.sequence;
    w[2] = r.consumed;
    w[3] = r.generated;
    w[4] = r.sampled;
    w[5] = r.status;
    w[6] = r.error;
    w[8] = r.emitted as i64;
    w[9] = r.offered as i64;
    w[10] = r.accepted as i64;
    w[11] = r.copy_mask as i64;
    w[12] = -1;
    w[13] = r.draft_cursor;
    w[15] = r.width as i64;
    w[RECORD_FIELD_WORDS..].copy_from_slice(&r.tokens);
    w
}

// ---- graph names -------------------------------------------------

#[test]
fn graph_names_parse_to_the_catalog_shape() {
    let g = SpecGraph::from_name("speculative1x3").unwrap();
    assert_eq!(
        (g.batch, g.drafts, g.width, g.packed),
        (1, 2, 3, 3),
        "1x3 verifies the pending token plus two drafts"
    );
    assert_eq!(g.lane_limit(), 3);
    let g = SpecGraph::from_name("speculative1x1").unwrap();
    assert_eq!(
        (g.drafts, g.lane_limit()),
        (0, 1),
        "width one draws nothing"
    );
    let g = SpecGraph::from_name("speculative16x1").unwrap();
    assert_eq!((g.batch, g.packed), (16, 16));
    let g = SpecGraph::from_name("speculative4x4").unwrap();
    assert_eq!(
        g.rows(),
        16,
        "the reference catalog caps aggregate rows at 16"
    );
    let g = SpecGraph::from_name("speculative2x3p5").unwrap();
    assert_eq!(
        (g.batch, g.drafts, g.width, g.packed),
        (2, 2, 3, 5),
        "payload-2 packed names carry their physical row capacity"
    );
    assert!(
        SpecGraph::from_name("speculative1x9").is_some(),
        "W=9 is within 1..=128"
    );
    assert!(
        SpecGraph::from_name("speculative1x129").is_none(),
        "W is 1..=128"
    );
    assert!(SpecGraph::from_name("decode1").is_none());
    assert!(SpecGraph::from_name("speculative2x").is_none());
    assert!(
        SpecGraph::from_name("speculative18446744073709551615x8").is_none(),
        "the packed extent must not overflow"
    );
}

#[test]
fn packed_graph_names_parse_all_four_extents() {
    assert_eq!(
        SpecGraph::from_name("packed-speculative16x8-drafts7-tokens61"),
        Some(SpecGraph {
            batch: 16,
            drafts: 7,
            width: 8,
            packed: 61,
        })
    );
    assert_eq!(
        SpecGraph::from_name("packed-speculative8x8-drafts7-tokens15"),
        Some(SpecGraph {
            batch: 8,
            drafts: 7,
            width: 8,
            packed: 15,
        })
    );
    assert!(
        SpecGraph::from_name("packed-speculative16x9-drafts7-tokens61").is_some(),
        "W=9 is within 1..=128"
    );
    assert!(
        SpecGraph::from_name("packed-speculative16x129-drafts7-tokens61").is_none(),
        "W is 1..=128"
    );
    assert!(
        SpecGraph::from_name("packed-speculative16x8-drafts9-tokens61").is_none(),
        "D must not exceed W"
    );
    assert!(
        SpecGraph::from_name("packed-speculative0x8-drafts7-tokens61").is_none(),
        "B must be positive"
    );
    assert!(
        SpecGraph::from_name("packed-speculative16x8-drafts7-tokens15").is_none(),
        "P must be at least B"
    );
    assert!(
        SpecGraph::from_name("packed-speculative16x8-drafts7-tokens129").is_none(),
        "P must not exceed B * W"
    );
    assert!(
        SpecGraph::from_name("packed-speculative16x8-drafts7").is_none(),
        "the tokens extent is required"
    );
}

#[test]
fn both_spellings_classify_as_speculative() {
    for name in [
        "speculative1x3",
        "speculative2x3p5",
        "packed-speculative16x8-drafts7-tokens61",
        "packed-speculative8x8-drafts7-tokens15",
    ] {
        assert!(is_speculative_name(name), "{name}");
    }
    for name in ["decode1", "prefill128", "speculated", "packed-speculation"] {
        assert!(!is_speculative_name(name), "{name}");
    }
}

#[test]
fn split_speculative_names_parse_and_reject_invalid_extents() {
    assert_eq!(
        SplitSpecGraph::from_name("packed-proposal1x8-drafts7"),
        Some(SplitSpecGraph {
            phase: SplitPhase::Proposal,
            graph: SpecGraph {
                batch: 1,
                drafts: 7,
                width: 8,
                packed: 1,
            },
        })
    );
    assert_eq!(
        SplitSpecGraph::from_name("packed-proposal16x8-drafts7"),
        Some(SplitSpecGraph {
            phase: SplitPhase::Proposal,
            graph: SpecGraph {
                batch: 16,
                drafts: 7,
                width: 8,
                packed: 16,
            },
        })
    );
    assert_eq!(
        SplitSpecGraph::from_name("packed-verify1x8-drafts7-tokens3"),
        Some(SplitSpecGraph {
            phase: SplitPhase::Verify,
            graph: SpecGraph {
                batch: 1,
                drafts: 7,
                width: 8,
                packed: 3,
            },
        })
    );
    assert_eq!(
        SplitSpecGraph::from_name("packed-verify16x8-drafts7-tokens61"),
        Some(SplitSpecGraph {
            phase: SplitPhase::Verify,
            graph: SpecGraph {
                batch: 16,
                drafts: 7,
                width: 8,
                packed: 61,
            },
        })
    );
    // Complete parser never accepts split half-graphs.
    assert!(SpecGraph::from_name("packed-proposal1x8-drafts7").is_none());
    assert!(SpecGraph::from_name("packed-verify1x8-drafts7-tokens3").is_none());
    assert!(!is_speculative_name("packed-proposal1x8-drafts7"));
    assert!(!is_speculative_name("packed-verify1x8-drafts7-tokens3"));
    assert!(is_split_speculative_name("packed-proposal1x8-drafts7"));
    assert!(is_split_speculative_name(
        "packed-verify1x8-drafts7-tokens3"
    ));
    assert!(is_any_speculative_name("packed-proposal1x8-drafts7"));
    assert!(is_any_speculative_name("packed-verify1x8-drafts7-tokens3"));
    assert!(crate::is_served_graph_name("packed-proposal1x8-drafts7"));
    assert!(crate::is_served_graph_name(
        "packed-verify1x8-drafts7-tokens3"
    ));

    for bad in [
        "packed-proposal0x8-drafts7",
        "packed-proposal1x1-drafts0",
        "packed-proposal1x8-drafts0",
        "packed-proposal1x8-drafts9",
        "packed-proposal1x8-drafts7-tokens8",
        "packed-verify0x8-drafts7-tokens8",
        "packed-verify4x8-drafts7-tokens3",
        "packed-verify4x8-drafts7-tokens33",
        "packed-verify4x8-drafts0-tokens4",
        "packed-verify4x8-drafts7",
    ] {
        assert!(
            SplitSpecGraph::from_name(bad).is_none(),
            "{bad} must be refused"
        );
    }
}

// ---- record parsing ----------------------------------------------

#[test]
fn record_roundtrip_and_structural_gates() {
    let lim = limits(32);
    let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
    let rec = dev.round(
        &SpecGraph::from_name("speculative1x6").unwrap(),
        &lim,
        &[10, 11, 12, 13, 14],
        3,
        20,
    );
    let parsed = Record::from_words(&words(&rec)).unwrap();
    assert_eq!(parsed, rec);
    assert_eq!(parsed.vector(), &[10, 11, 12, 20]);

    let mutate = |f: &dyn Fn(&mut Vec<i64>)| {
        let mut w = words(&rec);
        f(&mut w);
        Record::from_words(&w)
    };
    assert_eq!(
        mutate(&|w| w[12] = 0),
        Err(RecordFault::ReservedNotMinusOne(0))
    );
    assert_eq!(
        mutate(&|w| w[14] = 1),
        Err(RecordFault::ReservedNotZero(14, 1))
    );
    assert_eq!(
        mutate(&|w| w[15] = 9),
        Err(RecordFault::WidthExceedsCapacity {
            width: 9,
            capacity: 8
        })
    );
    assert_eq!(mutate(&|w| w[15] = 129), Err(RecordFault::BadWidth(129)));
    assert_eq!(
        mutate(&|w| w[9] = 6),
        Err(RecordFault::BadOffered(6)),
        "field 9 is bounded by width minus one"
    );
    assert_eq!(
        mutate(&|w| w[10] = 5),
        Err(RecordFault::BadAccepted(5)),
        "field 10 is bounded by the emitted count"
    );
    assert_eq!(
        mutate(&|w| w[11] = 1 << 5),
        Err(RecordFault::BadCopyMask(1 << 5)),
        "copy bits name offered drafts only (five offered here)"
    );
    assert_eq!(
        mutate(&|w| w[11] = 1 << 32),
        Err(RecordFault::CopyMaskOutOfRange(1 << 32)),
        "the int64 word must not lose a high bit to a u32 cast"
    );
    assert_eq!(
        mutate(&|w| w[11] = -1),
        Err(RecordFault::CopyMaskOutOfRange(-1)),
        "a negative mask is outside the 32-bit field"
    );
    assert_eq!(
        mutate(&|w| w[16] = -5),
        Err(RecordFault::BadToken { at: 0, token: -5 })
    );
    assert_eq!(
        mutate(&|w| w[16 + rec.emitted] = 5),
        Err(RecordFault::VectorNotPadded)
    );
    assert_eq!(
        mutate(&|w| w[4] = 12345),
        Err(RecordFault::SampledNotLastVector)
    );
    assert_eq!(
        mutate(&|w| w[13] = -2),
        Err(RecordFault::BadDraftCursor(-2))
    );
    assert_eq!(
        Record::from_words(&words(&rec)[..23]),
        Err(RecordFault::WrongWordCount(23))
    );
}

/// A directly constructed record (an oracle, a capture, a test) cannot
/// skip the structural gates: commit refuses it before looking at state.
#[test]
fn malformed_direct_records_are_refused() {
    let lim = limits(32);
    let g = SpecGraph::from_name("speculative1x6").unwrap();
    let mut ln = lane(&lim, 900);
    let before = ln.clone();
    let mut r = DeviceLane::new(7, 6, 53, 900, &lim).round(&g, &lim, &[10], 0, 11);
    r.tokens[5] = 4; // padding must stay -1
    assert_eq!(
        commit_round(&mut ln, &lim, &g, 6, &r, r.sampled),
        Err(RoundFault::Malformed(RecordFault::VectorNotPadded))
    );
    assert_eq!(ln, before);
}

// ---- admission ---------------------------------------------------

/// The prefill launch already emitted one token; the next round's record
/// counts it, and the lane must already have published it.
#[test]
fn admission_counts_and_publishes_the_prefill_token() {
    let lim = limits(4);
    let mut ln = lane(&lim, 900);
    assert_eq!((ln.consumed, ln.generated), (53, 1));
    assert_eq!(ln.text, vec![900], "the prefill's sample is content");
    assert_eq!(ln.remaining(&lim), 3, "the budget counts it");
    let g = SpecGraph::from_name("speculative1x3").unwrap();
    assert_eq!(lane_ceiling(&ln, &lim, &g), 3);

    // The device's first round advances generated from 1 to 1+t; a lane
    // that started at 0 would refuse this record.
    let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
    let rec = dev.round(&g, &lim, &[10, 11], 2, 12);
    assert_eq!((rec.consumed, rec.generated), (56, 4));
    let p = commit_round(&mut ln, &lim, &g, 3, &rec, rec.sampled).unwrap();
    assert_eq!(p.published, vec![10, 11, 12]);
    assert_eq!(ln.text, vec![900, 10, 11, 12]);
    assert_eq!((ln.consumed, ln.generated), (56, 4));
    assert!(ln.is_finished(), "4 of 4 published");
    assert_eq!(p.end, Some(End::Length), "the budget ended the lane");

    // A terminal first token is never content.
    let ln = lane(&lim, EOS);
    assert!(ln.is_finished());
    assert!(ln.text.is_empty());
    assert_eq!(ln.pending, Some(EOS));
}

// ---- the ticket's cases ------------------------------------------

/// A rejected draft never reaches text or committed state.
#[test]
fn rejected_draft_never_reaches_text_or_state() {
    let lim = limits(32);
    let g = SpecGraph::from_name("speculative1x6").unwrap();
    let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
    let mut ln = lane(&lim, 900);
    // All five drafts offered, none accepted: only the target's own
    // sample after the pending token is emitted.
    let rec = dev.round(&g, &lim, &[10, 11, 12, 13, 14], 0, 20);
    assert_eq!(rec.offered, 5);
    assert_eq!(rec.accepted, 0);
    let p = commit_round(&mut ln, &lim, &g, 6, &rec, rec.sampled).unwrap();
    assert_eq!(p.published, vec![20], "only the bonus token publishes");
    assert_eq!(p.accepted, 0);
    assert_eq!(p.end, None);
    assert_eq!(ln.text, vec![900, 20]);
    assert_eq!(ln.consumed, 54, "one input consumed: the pending token");
    assert_eq!(ln.generated, 2);
    assert_eq!(ln.pending, Some(20));
    for rejected in [10u32, 11, 12, 13, 14] {
        assert!(
            !ln.text.contains(&rejected),
            "draft {rejected} leaked into text"
        );
    }
    // And the committed cursor a snapshot would publish did not move past
    // the one accepted input either.
    assert_eq!(ln.snapshot_point(), 54);
    assert_eq!(ln.draft_cursor(&lim), 53, "max(consumed - lag, 0)");
}

/// A repeated published token is content, not a duplicate to collapse.
#[test]
fn repeated_published_token_is_preserved() {
    let lim = limits(32);
    let g = SpecGraph::from_name("speculative1x2").unwrap();
    let mut dev = DeviceLane::new(7, 6, 53, 30, &lim);
    let mut ln = lane(&lim, 30);
    // Round 1: draft 30 accepted, sample 30 -> [30, 30].
    let rec = dev.round(&g, &lim, &[30], 1, 30);
    commit_round(&mut ln, &lim, &g, 2, &rec, rec.sampled).unwrap();
    // Round 2: no drafts, sample 30 again -> [30].
    let rec = dev.round(&g, &lim, &[31], 0, 30);
    commit_round(&mut ln, &lim, &g, 2, &rec, rec.sampled).unwrap();
    assert_eq!(
        ln.text,
        vec![30, 30, 30, 30],
        "the admission token plus every emission is content"
    );
    assert_eq!(ln.generated, 4);
}

/// EOS inside the accepted prefix: accepted == emitted, terminal stays
/// pending, the control token itself never publishes.
#[test]
fn eos_clips_inside_the_accepted_prefix() {
    let lim = limits(32);
    let g = SpecGraph::from_name("speculative1x6").unwrap();
    let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
    let mut ln = lane(&lim, 900);
    // Drafts [10, EOS, 12, ...]: two accepted, the terminal second.
    let rec = dev.round(&g, &lim, &[10, EOS, 12, 13, 14], 2, 99);
    assert_eq!(rec.emitted, 2, "device clips at the terminal draft");
    assert_eq!(rec.accepted, 2, "accepted == emitted on an EOS clip");
    assert_eq!(rec.status, 2);
    let p = commit_round(&mut ln, &lim, &g, 6, &rec, rec.sampled).unwrap();
    assert_eq!(p.published, vec![10], "the terminal token is not content");
    assert_eq!(p.end, Some(End::Stop));
    assert!(ln.is_finished());
    assert_eq!(ln.pending, Some(EOS), "a terminal token remains pending");
    assert_eq!(ln.consumed, 55);
    assert_eq!(ln.generated, 3);
    // A finished lane executes no further transition.
    let again = dev.round(&g, &lim, &[1, 2, 3, 4, 5], 0, 8);
    assert_eq!(again.status, 0, "device suppresses queued rounds");
    assert_eq!(
        commit_round(&mut ln, &lim, &g, 6, &again, again.sampled),
        Err(RoundFault::NoTransition)
    );
    assert_eq!(ln.text, vec![900, 10], "nothing changed after finish");
}

/// `ignore_eos` and `min_tokens` on the speculative path: the terminal
/// stays pending as the next input, is counted, and never publishes as
/// content; the policy decides when it finishes (`docs/186`).
#[test]
fn eos_policy_suppresses_the_terminal_and_continues() {
    let g = SpecGraph::from_name("speculative1x6").unwrap();

    // ignore_eos at admission: the first token is terminal but the lane
    // keeps going with it pending.
    let mut ignore = limits(8);
    ignore.eos = EosPolicy::new(true, 0);
    let mut ln = lane(&ignore, EOS);
    assert_eq!(ln.end, None);
    assert!(ln.text.is_empty(), "a terminal is never content");
    assert_eq!(ln.pending, Some(EOS));
    assert_eq!(ln.generated, 1);

    let mut dev = DeviceLane::new(7, 6, 53, EOS, &ignore);
    let rec = dev.round(&g, &ignore, &[10], 1, EOS);
    assert_eq!(rec.emitted, 2, "the accepted draft plus the terminal");
    assert_eq!(
        rec.status, 1,
        "the policy tells the oracle this terminal does not finish the lane"
    );
    let p = commit_round(&mut ln, &ignore, &g, 3, &rec, rec.sampled).unwrap();
    assert_eq!(p.end, None, "ignore_eos continues");
    assert_eq!(p.published, vec![10]);
    assert_eq!(ln.pending, Some(EOS), "the terminal stays the next input");
    assert_eq!(ln.text, vec![10]);
    assert_eq!(ln.generated, 3);

    // min_tokens = 2: the first terminal (one token generated before it)
    // is suppressed; the next terminal (two generated before it) ends.
    let mut minimum = limits(8);
    minimum.eos = EosPolicy::new(false, 2);
    let mut ln = lane(&minimum, 900);
    let mut dev = DeviceLane::new(7, 6, 53, 900, &minimum);
    let rec = dev.round(&g, &minimum, &[], 0, EOS);
    let p = commit_round(&mut ln, &minimum, &g, 1, &rec, rec.sampled).unwrap();
    assert_eq!(p.end, None, "inside min_tokens");
    assert_eq!(ln.pending, Some(EOS));
    assert_eq!(ln.generated, 2);
    let rec = dev.round(&g, &minimum, &[], 0, EOS);
    let p = commit_round(&mut ln, &minimum, &g, 1, &rec, rec.sampled).unwrap();
    assert_eq!(p.end, Some(End::Stop), "two tokens preceded this terminal");
    assert_eq!(p.published, Vec::<u32>::new());
    assert_eq!(ln.generated, 3);
}

/// A terminal accepted as a draft is still a terminal: under `ignore_eos`
/// the device's stop count is zero, so the graph emits the draft and the
/// token after it as ordinary tokens. The host counts the terminal, never
/// publishes it as content, and the lane continues with the sample after
/// it pending.
#[test]
fn eos_policy_suppresses_an_accepted_draft_terminal() {
    let g = SpecGraph::from_name("speculative1x6").unwrap();
    let mut ignore = limits(8);
    ignore.eos = EosPolicy::new(true, 0);
    let mut ln = lane(&ignore, 900);
    let mut dev = DeviceLane::new(7, 6, 53, 900, &ignore);
    assert_eq!(
        device_eos_count(&ignore),
        0,
        "ignore_eos stages the official zero stop count"
    );
    // The graph emits the accepted draft, the terminal, and the sample.
    let rec = dev.round(&g, &ignore, &[10, EOS, 11], 2, 12);
    assert_eq!(rec.emitted, 3, "the terminal is an ordinary emitted token");
    assert_eq!(rec.status, 1, "the policy keeps the lane live");
    let p = commit_round(&mut ln, &ignore, &g, g.width, &rec, rec.sampled).unwrap();
    assert_eq!(p.published, vec![10, 12], "the terminal is not content");
    assert_eq!(p.end, None);
    assert_eq!(ln.pending, Some(12), "decoding continues past the terminal");
    assert_eq!(ln.text, vec![900, 10, 12]);
    assert_eq!(ln.generated, 4);
}

/// The reported GPU failure exactly: a suppressed stop is the next input.
/// Staging the full stop list makes the graph clip the verification vector
/// at element zero and answer `status 2, emitted 0`; the zero count the
/// official runtime uses for `ignore_eos` lets the round emit and the lane
/// continue.
#[test]
fn a_suppressed_terminal_is_not_a_zero_emission_terminal() {
    let g = SpecGraph::from_name("speculative1x6").unwrap();
    let mut ignore = limits(8);
    ignore.eos = EosPolicy::new(true, 0);
    let mut ln = lane(&ignore, 900);
    let mut dev = DeviceLane::new(7, 6, 53, 900, &ignore);

    // Round 1 samples the stop id and commits it as the next input.
    let rec = dev.round(&g, &ignore, &[], 0, EOS);
    let p = commit_round(&mut ln, &ignore, &g, 1, &rec, rec.sampled).unwrap();
    assert_eq!(p.end, None);
    assert_eq!(ln.pending, Some(EOS));
    assert_eq!(ln.generated, 2);
    assert_eq!(
        device_eos_count(&ignore),
        0,
        "a suppressed pending stop stages the official zero count"
    );

    // The pre-fix spelling: the full list is active, so the pending stop is
    // the first verified element and the round emits nothing.
    let clipped = dev.round_with_eos_count(&g, &ignore, &[20], 1, 21, ignore.eos_ids.len());
    assert_eq!(clipped.status, 2);
    assert_eq!(clipped.emitted, 0);
    assert_eq!(
        commit_round(&mut ln, &ignore, &g, 2, &clipped, clipped.sampled),
        Err(RoundFault::Suppressed {
            status: 2,
            emitted: 0
        }),
        "the pre-fix round is a rollback, never a publication"
    );
    assert_eq!(ln.generated, 2, "a refused round leaves the lane untouched");
    assert_eq!(ln.pending, Some(EOS));

    // The zero count: the stop id is ordinary, the round emits both tokens,
    // and decoding continues.
    let rec = dev.round(&g, &ignore, &[20], 1, 21);
    assert_eq!(rec.status, 1);
    assert_eq!(rec.emitted, 2);
    let p = commit_round(&mut ln, &ignore, &g, 2, &rec, rec.sampled).unwrap();
    assert_eq!(p.published, vec![20, 21]);
    assert_eq!(p.end, None, "ignore_eos continues");
    assert_eq!(ln.pending, Some(21));
    assert_eq!(ln.generated, 4);
}

/// The same sequence under `min_tokens`: the terminal is ordinary while the
/// window is unspent, then the device honours it once the count is reached.
#[test]
fn min_tokens_suppresses_a_pending_terminal_then_honours_it() {
    let g = SpecGraph::from_name("speculative1x6").unwrap();
    let mut minimum = limits(8);
    minimum.eos = EosPolicy::new(false, 3);
    let mut ln = lane(&minimum, 900);
    let mut dev = DeviceLane::new(7, 6, 53, 900, &minimum);

    // Position 2 is still inside the window; the device emits the stop as
    // an ordinary token and the lane continues.
    let rec = dev.round(&g, &minimum, &[10, EOS], 2, 11);
    assert_eq!(rec.emitted, 3);
    let p = commit_round(&mut ln, &minimum, &g, g.width, &rec, rec.sampled).unwrap();
    assert_eq!(p.published, vec![10, 11]);
    assert_eq!(p.end, None);
    assert_eq!(ln.pending, Some(11));
    assert_eq!(ln.generated, 4);

    // The window is spent; the device still emits the stop as an ordinary
    // token (its admission count is zero), and the host now honours it.
    let rec = dev.round(&g, &minimum, &[], 0, EOS);
    assert_eq!(rec.status, 1);
    assert_eq!(rec.emitted, 1);
    let p = commit_round(&mut ln, &minimum, &g, 1, &rec, rec.sampled).unwrap();
    assert_eq!(p.published, Vec::<u32>::new());
    assert_eq!(p.end, Some(End::Stop), "the host applies the spent window");
    assert_eq!(ln.generated, 5);
}

/// The #447 review's B1 probe: an honored stop in the middle of a
/// multi-token vector ends the lane at that element, and gated usage counts
/// only through it. `min_tokens = 1` lets a terminal at position 1 end the
/// request; the device (staged with `admission_eos_count = 0`) still emits
/// the two tokens after it. Usage is admission 900 + content `10` +
/// terminal = 3, never the device's 5 or the withheld `12`/`13`.
#[test]
fn an_honored_stop_counts_usage_to_the_stop_not_the_tail() {
    let g = SpecGraph::from_name("speculative1x6").unwrap();
    let mut minimum = limits(8);
    minimum.eos = EosPolicy::new(false, 1);
    let mut ln = lane(&minimum, 900);
    let mut dev = DeviceLane::new(7, 6, 53, 900, &minimum);

    let rec = dev.round(&g, &minimum, &[10, EOS, 12], 3, 13);
    assert_eq!(rec.vector(), &[10, EOS as i64, 12, 13]);
    assert_eq!(rec.emitted, 4);
    let p = commit_round(&mut ln, &minimum, &g, g.width, &rec, rec.sampled).unwrap();
    assert_eq!(
        p.published,
        vec![10],
        "only content before the stop is visible"
    );
    assert_eq!(p.end, Some(End::Stop));
    assert_eq!(p.usage, 2, "one content token plus the ending terminal");
    assert_eq!(
        ln.generated, 5,
        "the device counter keeps every committed token"
    );
    assert_eq!(
        ln.usage, 3,
        "admission 900 + content 10 + terminal; never the tail 12/13"
    );
}

/// A dense/MTP package can report `status == 2` with no terminal in the
/// token vector; the pending slot is the only carrier. The policy applies
/// there too, under `ignore_eos` and by default.
#[test]
fn eos_policy_reads_a_pending_only_terminal() {
    let g = SpecGraph::from_name("speculative1x1").unwrap();
    let rec = |lim: &Limits| {
        let mut r = DeviceLane::new(7, 6, 53, 900, lim).inactive_record(1);
        r.sequence = 7;
        r.status = 2;
        r.emitted = 1;
        r.tokens[0] = 42;
        r.sampled = 42;
        r.consumed = 54;
        r.generated = 2;
        r.draft_cursor = 53;
        r
    };

    let mut ignore = limits(8);
    ignore.eos = EosPolicy::new(true, 0);
    let mut ln = lane(&ignore, 900);
    let p = commit_round(&mut ln, &ignore, &g, 1, &rec(&ignore), EOS as i64).unwrap();
    assert_eq!(p.published, vec![42]);
    assert_eq!(p.end, None, "ignore_eos suppresses the pending terminal");
    assert_eq!(ln.pending, Some(EOS), "the pending terminal stays pending");
    assert_eq!(ln.generated, 2);

    let lim = limits(8);
    let mut ln = lane(&lim, 900);
    let p = commit_round(&mut ln, &lim, &g, 1, &rec(&lim), EOS as i64).unwrap();
    assert_eq!(p.end, Some(End::Stop), "default honours the pending EOS");
    assert_eq!(ln.pending, Some(EOS));
    assert_eq!(ln.generated, 2);
}

/// The output budget binds both the plan and the emitted vector; the lane
/// finishes at its cap with the end reported.
#[test]
fn output_budget_clips_the_round() {
    // Tight budget: the admission token leaves two, so the plan is two.
    let lim = limits(3);
    let g = SpecGraph::from_name("speculative1x6").unwrap();
    let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
    let mut ln = lane(&lim, 900);
    assert_eq!(lane_ceiling(&ln, &lim, &g), 2);
    let rec = dev.round(&g, &lim, &[10], 1, 11);
    let p = commit_round(&mut ln, &lim, &g, 2, &rec, rec.sampled).unwrap();
    assert_eq!(p.published, vec![10, 11], "both remaining tokens");
    assert!(ln.is_finished(), "generated == max_new_tokens");
    assert_eq!(
        p.end,
        Some(End::Length),
        "the budget is an end, so finish_reason says so"
    );
    assert_eq!(lane_ceiling(&ln, &lim, &g), 0);
    let idle = dev.round(&g, &lim, &[16, 17], 1, 18);
    assert_eq!(idle.status, 0, "no transition at the limit");
    assert_eq!(dev.consumed, 55, "device counters did not move");

    // A wider budget: the accepted prefix is clipped (accepted = t-1).
    let lim = limits(6);
    let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
    let mut ln = lane(&lim, 900);
    assert_eq!(lane_ceiling(&ln, &lim, &g), 5);
    let rec = dev.round(&g, &lim, &[10, 11, 12, 13], 4, 15);
    assert_eq!(rec.emitted, 5, "the budget caps the vector");
    assert_eq!(rec.accepted, 4, "clip inside the accepted prefix");
    let p = commit_round(&mut ln, &lim, &g, 5, &rec, rec.sampled).unwrap();
    assert_eq!(p.published, vec![10, 11, 12, 13, 15]);
    assert!(ln.is_finished());
    assert_eq!(p.end, Some(End::Length));
}

/// A pending word is the sample after the vector. On a round that spent
/// the budget it is beyond the request, so its value cannot change the
/// end or the pending input: a rank that copied a stale EOS there commits
/// what its peers commit (#998).
#[test]
fn a_pending_eos_past_the_budget_does_not_turn_length_into_stop() {
    let lim = limits(6);
    let g = SpecGraph::from_name("speculative1x6").unwrap();
    let rec = DeviceLane::new(7, 6, 53, 900, &lim).round(&g, &lim, &[10, 11, 12, 13], 4, 15);
    assert_eq!(
        (rec.status, rec.generated),
        (2, 6),
        "the round spent the budget"
    );
    let commit = |pending_word: i64| {
        let mut ln = lane(&lim, 900);
        let p = commit_round(&mut ln, &lim, &g, 5, &rec, pending_word).unwrap();
        (p.published, p.end, p.pending, p.usage, ln.pending, ln.usage)
    };
    let fresh = commit(rec.sampled);
    assert_eq!(fresh.1, Some(End::Length));
    assert_eq!(commit(EOS as i64), fresh, "a stale EOS changes nothing");
}

/// A successor queued behind a running round is planned for that round's
/// widest outcome: whatever the round accepts, the successor verifies no
/// row past the budget or the context tail.
#[test]
fn the_ceiling_after_a_running_round_holds_for_every_outcome() {
    let g = SpecGraph::from_name("speculative1x6").unwrap();
    for budget in 2..=14 {
        let lim = limits(budget);
        let ln = lane(&lim, 900);
        let reserved = lane_ceiling(&ln, &lim, &g);
        let after = lane_ceiling_after(&ln, &lim, &g, reserved);
        assert_eq!(lane_ceiling_after(&ln, &lim, &g, 0), reserved);
        for accepted in 0..reserved {
            let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
            let mut committed = lane(&lim, 900);
            let drafts: Vec<u32> = (0..accepted as u32).map(|i| 10 + i).collect();
            let rec = dev.round(&g, &lim, &drafts, accepted, 30);
            commit_round(&mut committed, &lim, &g, reserved, &rec, rec.sampled).unwrap();
            assert!(
                after <= lane_ceiling(&committed, &lim, &g),
                "budget {budget}, accepted {accepted}: queued {after} exceeds the serial plan"
            );
        }
    }
    // The context tail is reserved the same way.
    let mut lim = limits(64);
    lim.context_tokens = 53 + 7;
    let ln = lane(&lim, 900);
    assert_eq!(lane_ceiling(&ln, &lim, &g), 6);
    assert_eq!(lane_ceiling_after(&ln, &lim, &g, 5), 2);
    assert_eq!(lane_ceiling_after(&ln, &lim, &g, 7), 0);
}

/// A device `status == 2` with no terminal token still ends the lane and
/// is reported as an end.
#[test]
fn device_finished_status_ends_the_lane() {
    let lim = limits(32);
    let g = SpecGraph::from_name("speculative1x1").unwrap();
    let mut ln = lane(&lim, 900);
    let mut r = DeviceLane::new(7, 6, 53, 900, &lim).inactive_record(1);
    r.sequence = 7;
    r.status = 2;
    r.emitted = 1;
    r.tokens[0] = 42;
    r.sampled = 42;
    r.consumed = 54;
    r.generated = 2;
    r.draft_cursor = 53;
    let p = commit_round(&mut ln, &lim, &g, 1, &r, r.sampled).unwrap();
    assert_eq!(p.published, vec![42]);
    assert_eq!(p.end, Some(End::Device));
    assert_eq!(p.end.and_then(End::finish_reason), None);
    assert!(ln.is_finished());
}

/// Host stop strings force width one and cut publication, while the
/// device's committed counters keep their own truth.
#[test]
fn stop_string_forces_width_one_and_cuts_publication() {
    let lim = limits(16);
    let mut ln = lane(&lim, 900);
    ln.stop_strings = vec![vec![40, 41]];
    assert_eq!(choose_width(&ln, WidthPolicy::Fixed(6)), 1);
    let g = SpecGraph::from_name("speculative1x1").unwrap();
    let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
    let mut ends = Vec::new();
    for sample in [10u32, 40, 41, 42] {
        if ln.is_finished() {
            break;
        }
        assert_eq!(lane_ceiling(&ln, &lim, &g), 1);
        let rec = dev.round(&g, &lim, &[], 0, sample);
        let p = commit_round(&mut ln, &lim, &g, 1, &rec, rec.sampled).unwrap();
        ends.push(p.end);
    }
    assert_eq!(
        ends,
        vec![None, None, Some(End::Stop)],
        "the stop ends the third"
    );
    assert!(ln.is_finished());
    assert!(!ln.text.contains(&40), "the stop string is withheld");
    assert!(!ln.text.contains(&41), "the stop string is withheld");
    assert_eq!(ln.text, vec![900, 10], "publication stopped at the match");
    // The device had already committed the round that completed the stop:
    // its counters are ahead of publication, by design.
    assert_eq!(dev.consumed, 56);
    assert_eq!(ln.consumed, 56);
    assert_eq!(ln.text.len(), 2);
    // A finished lane is not revived.
    let idle = dev.round(&g, &lim, &[], 0, 43);
    assert_eq!(
        commit_round(&mut ln, &lim, &g, 1, &idle, idle.sampled),
        Err(RoundFault::NoTransition)
    );
}

/// Ordered matching: `earliest_stop` finds the first occurrence anywhere
/// in the stream (not just a suffix), and a stop-string lane can never be
/// wide enough for an in-round stop to be reachable in the first place.
#[test]
fn stop_matching_is_ordered_and_stop_lanes_stay_width_one() {
    let stream = [900u32, 10, 40, 41, 7, 40, 41];
    assert_eq!(earliest_stop(&stream, &[vec![40, 41]]), Some(2));
    assert_eq!(
        earliest_stop(&stream, &[vec![41, 7], vec![40, 41]]),
        Some(2),
        "the earliest occurrence wins across stop strings"
    );
    assert_eq!(
        earliest_stop(&stream, &[vec![]]),
        None,
        "empty stops match nothing"
    );
    assert_eq!(earliest_stop(&[900, 10], &[vec![40, 41]]), None);

    // The in-round case is unreachable by construction: a stop-string lane
    // plans one input and a wide record is refused.
    let lim = limits(16);
    let wide = SpecGraph::from_name("speculative1x4").unwrap();
    let mut ln = lane(&lim, 900);
    ln.stop_strings = vec![vec![5, 6]];
    assert_eq!(lane_ceiling(&ln, &lim, &wide), 1);
    let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
    let rec = dev.round(&wide, &lim, &[4, 5, 6], 3, 7);
    assert_eq!(
        commit_round(&mut ln, &lim, &wide, 4, &rec, rec.sampled),
        Err(RoundFault::WidthOne { emitted: 4 })
    );
    assert_eq!(ln.text, vec![900], "a refused wide round publishes nothing");
}

/// Grammar-constrained requests run width one; the committed grammar
/// advances only with committed tokens.
#[test]
fn grammar_forces_width_one() {
    let lim = limits(16);
    let mut ln = lane(&lim, 900);
    ln.grammar = true;
    assert_eq!(choose_width(&ln, WidthPolicy::Fixed(6)), 1);
    let g = SpecGraph::from_name("speculative1x1").unwrap();
    assert_eq!(lane_ceiling(&ln, &lim, &g), 1);
    let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
    let rec = dev.round(&g, &lim, &[], 0, 55);
    let p = commit_round(&mut ln, &lim, &g, 1, &rec, rec.sampled).unwrap();
    assert_eq!(p.published, vec![55]);
    assert_eq!(ln.consumed, 54, "one committed token advances the grammar");
    assert_eq!(ln.generated, 2);
}

/// A lane finishing early leaves its slot inactive and contributes
/// nothing to later rounds of the batch.
#[test]
fn lane_finishing_early_contributes_nothing() {
    let lim = limits(4);
    let g2 = SpecGraph::from_name("speculative2x6").unwrap();
    let mut dev_a = DeviceLane::new(7, 6, 53, 900, &lim);
    let mut dev_b = DeviceLane::new(8, 6, 40, 700, &lim);
    let mut ln_a = lane(&lim, 900);
    let mut ln_b = Lane::admit(8, 40, 700, &lim);
    // Round 1: A spends the whole budget (two accepted drafts plus the
    // sample); B accepts nothing and keeps going.
    let rec_a = dev_a.round(&g2, &lim, &[10, 11], 2, 12);
    let rec_b = dev_b.round(&g2, &lim, &[20, 21], 0, 22);
    commit_round(&mut ln_a, &lim, &g2, 3, &rec_a, rec_a.sampled).unwrap();
    commit_round(&mut ln_b, &lim, &g2, 3, &rec_b, rec_b.sampled).unwrap();
    assert!(ln_a.is_finished());
    assert!(!ln_b.is_finished());
    assert_eq!(ln_a.text, vec![900, 10, 11, 12]);
    // Round 2: A is not submitted; its slot reads inactive. The host
    // treats that as "no transition", never as content.
    let rec_a2 = dev_a.round(&g2, &lim, &[1, 2], 0, 9);
    assert_eq!(rec_a2.status, 0);
    assert_eq!(
        commit_round(&mut ln_a, &lim, &g2, 0, &rec_a2, rec_a2.sampled),
        Err(RoundFault::NoTransition)
    );
    assert_eq!(ln_a.text.len(), 4, "A published nothing more");
    let rec_b2 = dev_b.round(&g2, &lim, &[26, 27], 0, 28);
    commit_round(&mut ln_b, &lim, &g2, 3, &rec_b2, rec_b2.sampled).unwrap();
    assert_eq!(ln_b.text, vec![700, 22, 28], "B kept generating");
    assert!(!ln_b.is_finished());
}

/// Mixed batch widths: one graph, per-lane lengths bounded by each
/// lane's own ceiling and the graph's packed capacity.
#[test]
fn mixed_batch_widths_share_one_graph() {
    let lim = limits(16);
    let g = SpecGraph::from_name("speculative4x4").unwrap();
    let mut lanes = [
        lane(&lim, 900),
        Lane::admit(8, 53, 901, &lim),
        Lane::admit(9, 53, 902, &lim),
    ];
    lanes[1].generated = 14; // two tokens of budget left
    lanes[2].end = Some(End::Stop);
    let ceilings: Vec<usize> = lanes.iter().map(|l| lane_ceiling(l, &lim, &g)).collect();
    assert_eq!(
        ceilings,
        vec![4, 2, 0],
        "graph, budget and finish bound each lane"
    );
    let refs: Vec<&Lane> = lanes.iter().collect();
    assert_eq!(
        plan_round(&refs, &lim, &g),
        vec![Some(4), Some(2), None],
        "P = 16 leaves room for both"
    );
    let mut devs: Vec<DeviceLane> = lanes
        .iter()
        .map(|l| DeviceLane::new(l.generation, 6, l.prompt_tokens, l.pending.unwrap(), &lim))
        .collect();
    devs[1].generated = 14;
    // Lane 1 offers one draft (length 2), lane 0 three (length 4).
    let rec0 = devs[0].round(&g, &lim, &[10, 11, 12], 3, 13);
    let rec1 = devs[1].round(&g, &lim, &[20], 1, 21);
    commit_round(&mut lanes[0], &lim, &g, 4, &rec0, rec0.sampled).unwrap();
    commit_round(&mut lanes[1], &lim, &g, 2, &rec1, rec1.sampled).unwrap();
    assert_eq!(lanes[0].text, vec![900, 10, 11, 12, 13]);
    assert_eq!(lanes[1].text, vec![901, 20, 21]);
    assert!(lanes[1].is_finished(), "budget exhausted at 16");
    assert_eq!(
        lanes[2].text,
        vec![902],
        "the finished lane keeps only its admission token: nothing more publishes"
    );
}

/// `QUERY_LENGTH` totals must fit the graph's packed capacity, and a lane
/// past `B` is never named. A rectangular name cannot express `P < B*W`,
/// so the capacity rule is exercised on a packed descriptor.
#[test]
fn round_plan_respects_packed_capacity_and_batch() {
    let lim = limits(16);
    // 2x3: P = 6 = B*W, so only the batch bound can refuse a lane.
    let g = SpecGraph::from_name("speculative2x3").unwrap();
    let lanes = [lane(&lim, 900), lane(&lim, 901), lane(&lim, 902)];
    let refs: Vec<&Lane> = lanes.iter().collect();
    assert_eq!(
        plan_round(&refs, &lim, &g),
        vec![Some(3), Some(3), None],
        "the third lane is past B"
    );
    // A packed descriptor (P < B*W) leaves the second lane no row.
    let packed = SpecGraph {
        batch: 2,
        drafts: 2,
        width: 3,
        packed: 4,
    };
    let lanes = [lane(&lim, 900), lane(&lim, 901)];
    let refs: Vec<&Lane> = lanes.iter().collect();
    assert_eq!(
        plan_round(&refs, &lim, &packed),
        vec![Some(3), None],
        "3 + 3 > P = 4, so the second lane waits"
    );
    // A finished lane is skipped without consuming capacity.
    let mut lanes = [lane(&lim, 900), lane(&lim, 901)];
    lanes[0].end = Some(End::Stop);
    let refs: Vec<&Lane> = lanes.iter().collect();
    assert_eq!(plan_round(&refs, &lim, &packed), vec![None, Some(3)]);
}

// ---- refusal and rollback ----------------------------------------

#[test]
fn faulty_records_are_refused_and_the_lane_rolls_back() {
    let lim = limits(32);
    let g = SpecGraph::from_name("speculative1x6").unwrap();
    let mut ln = lane(&lim, 900);
    let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
    let good = dev.round(&g, &lim, &[10, 11], 2, 12);
    commit_round(&mut ln, &lim, &g, 6, &good, good.sampled).unwrap();
    let before = ln.clone();

    // A refusal never advances the oracle either: probe a clone so the
    // counters each case presents match the lane it is validated against.
    let probe = |dev: &DeviceLane, drafts: &[u32], accepted: usize, sample: u32| {
        let mut copy = dev.clone();
        copy.round(&g, &lim, drafts, accepted, sample)
    };

    // Width mismatch: the record must name the submitted graph's W.
    let mut r = probe(&dev, &[13], 1, 14);
    r.width = 4;
    r.tokens = padded_tokens(8, &[13, 14]);
    r.emitted = 2;
    r.sampled = 14;
    r.accepted = 1;
    assert_eq!(
        commit_round(&mut ln, &lim, &g, 6, &r, r.sampled),
        Err(RoundFault::Width {
            record: 4,
            graph: 6
        })
    );

    // Consumed advance must equal the emitted count.
    let mut r = probe(&dev, &[13], 1, 14);
    r.consumed += 1;
    assert!(matches!(
        commit_round(&mut ln, &lim, &g, 6, &r, r.sampled),
        Err(RoundFault::ConsumedDelta { .. })
    ));

    // A record may not carry rows the lane never reserved.
    let r = probe(&dev, &[13, 14, 15], 3, 16);
    assert_eq!(
        commit_round(&mut ln, &lim, &g, 2, &r, r.sampled),
        Err(RoundFault::BeyondPlan {
            emitted: 4,
            offered: 3,
            planned: 2
        })
    );

    // Accepted may never exceed offered: that is malformed, not a
    // scheduling mismatch.
    let mut r = probe(&dev, &[13], 1, 14);
    r.accepted = 2;
    assert_eq!(
        commit_round(&mut ln, &lim, &g, 6, &r, r.sampled),
        Err(RoundFault::Malformed(RecordFault::BadAccepted(2)))
    );

    // A stale epoch (slot reuse) is refused by generation.
    let mut r = probe(&dev, &[13], 1, 14);
    r.generation = 6;
    assert!(matches!(
        commit_round(&mut ln, &lim, &g, 6, &r, r.sampled),
        Err(RoundFault::Epoch { .. })
    ));

    // A replayed record must not advance state twice.
    let mut r = probe(&dev, &[13], 1, 14);
    r.sequence = ln.last_sequence.unwrap();
    assert!(matches!(
        commit_round(&mut ln, &lim, &g, 6, &r, r.sampled),
        Err(RoundFault::Sequence { .. })
    ));

    // The draft cursor is contract state, not decoration.
    let mut r = probe(&dev, &[13], 1, 14);
    r.draft_cursor += 1;
    assert!(matches!(
        commit_round(&mut ln, &lim, &g, 6, &r, r.sampled),
        Err(RoundFault::DraftCursor { .. })
    ));

    // A token outside the vocabulary never publishes.
    let mut r = probe(&dev, &[13], 1, VOCAB + 7);
    r.tokens[1] = (VOCAB + 7) as i64;
    r.sampled = r.tokens[1];
    assert_eq!(
        commit_round(&mut ln, &lim, &g, 6, &r, r.sampled),
        Err(RoundFault::OutOfVocab {
            token: VOCAB + 7,
            vocab: VOCAB
        })
    );

    assert_eq!(ln, before, "every refused round left the lane untouched");
}

/// Device error 6 (`INVALID_SPECULATION`) suppresses commit; the host
/// publishes nothing and narrows the next round.
#[test]
fn device_error_suppresses_the_round() {
    let lim = limits(32);
    let g = SpecGraph::from_name("speculative1x6").unwrap();
    let mut ln = lane(&lim, 900);
    let mut r = DeviceLane::new(7, 6, 53, 900, &lim).inactive_record(6);
    r.sequence = 7;
    r.status = 3;
    r.error = 6;
    r.emitted = 2;
    r.tokens[0] = 10;
    r.tokens[1] = 11;
    r.sampled = 11;
    r.offered = 2;
    r.accepted = 1;
    r.consumed = 55;
    r.generated = 3;
    r.draft_cursor = 54;
    assert_eq!(
        commit_round(&mut ln, &lim, &g, 6, &r, r.sampled),
        Err(RoundFault::Device { code: 6 })
    );
    assert_eq!(ln.text, vec![900]);
    assert_eq!(ln.consumed, 53, "state did not advance");
    // Recovery: the same lane runs a width-one round and continues.
    let g1 = SpecGraph::from_name("speculative1x1").unwrap();
    let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
    let rec = dev.round(&g1, &lim, &[], 0, 42);
    let p = commit_round(&mut ln, &lim, &g1, 1, &rec, rec.sampled).unwrap();
    assert_eq!(p.published, vec![42]);
    assert_eq!(ln.consumed, 54);
}

/// A submitted live lane answered with no emission and no error code is a
/// typed suppression, not `device error 0`: word 6 `0` is success. Both
/// ways the device expresses it (status 3 and a zero-emission running row)
/// must be the same recoverable fault, and the display must not name a
/// device code the record did not carry.
#[test]
fn a_suppressed_round_is_typed_and_never_device_error_zero() {
    let lim = limits(32);
    let g = SpecGraph::from_name("speculative1x6").unwrap();
    let mut ln = lane(&lim, 900);
    let before = ln.clone();
    let dev = DeviceLane::new(7, 6, 53, 900, &lim);

    // Status 3 (the device's error class) with an empty error word.
    let mut r = dev.inactive_record(6);
    r.sequence = 7;
    r.status = 3;
    assert_eq!(
        commit_round(&mut ln, &lim, &g, 6, &r, r.sampled),
        Err(RoundFault::Suppressed {
            status: 3,
            emitted: 0
        })
    );
    assert_eq!(ln, before, "a suppression is a rollback");
    let message = RoundFault::Suppressed {
        status: 3,
        emitted: 0,
    }
    .to_string();
    assert!(!message.contains("device error 0"), "{message}");
    assert!(message.contains("without an error code"), "{message}");

    // Status 1 (running) with zero emitted tokens is the other spelling.
    r.sequence = 8;
    r.status = 1;
    assert_eq!(
        commit_round(&mut ln, &lim, &g, 6, &r, r.sampled),
        Err(RoundFault::Suppressed {
            status: 1,
            emitted: 0
        })
    );
    assert_eq!(ln, before, "a suppression is a rollback");

    // A real nonzero code keeps the device fault and its code.
    r.sequence = 9;
    r.status = 3;
    r.error = 6;
    assert_eq!(
        commit_round(&mut ln, &lim, &g, 6, &r, r.sampled),
        Err(RoundFault::Device { code: 6 })
    );
}

// ---- snapshot / resume interaction --------------------------------

/// A prefix snapshot publishes only committed state; a round's rejected
/// rows never enter it, and the draft cache trails by the declared lag.
#[test]
fn snapshot_publishes_only_the_committed_prefix() {
    let lim = limits(32);
    let g = SpecGraph::from_name("speculative1x6").unwrap();
    let mut ln = lane(&lim, 900);
    let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
    // Round 1: two accepted, one rejected.
    let rec = dev.round(&g, &lim, &[10, 11, 12], 2, 13);
    commit_round(&mut ln, &lim, &g, 6, &rec, rec.sampled).unwrap();
    assert_eq!(ln.snapshot_point(), 56, "prompt + three committed tokens");
    assert!(
        !ln.text.contains(&12),
        "the rejected draft is not committed"
    );
    assert_eq!(ln.draft_cursor(&lim), 55);
    // Round 2 is still speculative when the snapshot is taken: the
    // snapshot names only the committed cursor, never the round in
    // flight (its pages are private suffix pages).
    let inflight = ln.snapshot_point();
    let rec = dev.round(&g, &lim, &[20, 21, 22], 0, 23);
    assert_eq!(
        ln.snapshot_point(),
        inflight,
        "before commit, nothing moved"
    );
    commit_round(&mut ln, &lim, &g, 6, &rec, rec.sampled).unwrap();
    assert_eq!(ln.snapshot_point(), 57);
    // A package without a draft cache reports -1, and any other cursor is
    // refused; the same record then commits under the no-cache contract.
    let mut nolag = lim.clone();
    nolag.lag_tokens = None;
    assert_eq!(ln.draft_cursor(&nolag), -1);
    let next = dev.round(&g, &lim, &[20], 0, 21);
    let mut stale = next.clone();
    stale.draft_cursor = 99;
    assert!(matches!(
        commit_round(&mut ln, &lim, &g, 6, &stale, stale.sampled),
        Err(RoundFault::DraftCursor { .. })
    ));
    let mut nocache = next;
    nocache.draft_cursor = -1;
    assert!(commit_round(&mut ln, &nolag, &g, 6, &nocache, nocache.sampled).is_ok());
}

// ---- oracle / commit agreement ------------------------------------

/// Every record the oracle produces commits, and the host's lane tracks
/// the device counters exactly across a mixed sequence.
#[test]
fn device_oracle_and_host_commit_agree() {
    let lim = limits(24);
    let g6 = SpecGraph::from_name("speculative1x6").unwrap();
    let g1 = SpecGraph::from_name("speculative1x1").unwrap();
    let mut dev = DeviceLane::new(3, 9, 53, 700, &lim);
    let mut ln = Lane::admit(3, 53, 700, &lim);
    // (graph, drafts, accepted, sample): accept-all, reject-all, partial,
    // width-one, and a terminal at the end.
    let script: Vec<(&SpecGraph, Vec<u32>, usize, u32)> = vec![
        (&g6, vec![5, 6, 7, 8, 9], 5, 10),
        (&g6, vec![11, 12, 13, 14, 15], 0, 16),
        (&g6, vec![17, 18, 19, 20, 21], 2, 22),
        (&g1, vec![], 0, 23),
        (&g6, vec![24, 25, 26, 27, 28], 1, EOS),
        (&g6, vec![30, 31, 32, 33, 34], 3, 35), // never runs: finished
    ];
    for (g, drafts, accepted, sample) in script {
        let rec = dev.round(g, &lim, &drafts, accepted, sample);
        let planned = lane_ceiling(&ln, &lim, g);
        match commit_round(&mut ln, &lim, g, planned, &rec, rec.sampled) {
            Ok(_) => {
                assert_eq!(ln.consumed as i64, rec.consumed);
                assert_eq!(ln.generated as i64, rec.generated);
                assert_eq!(ln.pending, Some(dev.pending));
            }
            Err(RoundFault::NoTransition) => {
                assert!(ln.is_finished(), "only a finished lane refuses");
                assert_eq!(rec.status, 0);
            }
            Err(e) => panic!("oracle record refused: {e}"),
        }
    }
    assert!(ln.is_finished());
    assert_eq!(ln.pending, Some(EOS), "the terminal token stays pending");
    assert!(!ln.text.contains(&EOS), "and never publishes");
    // 1 (admission) + 6 + 1 + 3 + 1 + 2 = 14 generated, 13 of them
    // content: only the terminal token is withheld.
    assert_eq!(ln.generated, 14);
    assert_eq!(ln.text.len(), 13);
}

// ---- admission, end reasons, width-one enforcement ----------------

/// B1: a budget the prefill token already spent ends the lane at
/// admission, with `length`, and no round may be planned or committed.
#[test]
fn max_tokens_one_finishes_at_admission() {
    let lim = limits(1);
    let g = SpecGraph::from_name("speculative1x3").unwrap();
    let mut ln = lane(&lim, 900);
    assert_eq!((ln.consumed, ln.generated, ln.remaining(&lim)), (53, 1, 0));
    assert_eq!(ln.end, Some(End::Length));
    assert_eq!(ln.end.and_then(End::finish_reason), Some("length"));
    assert_eq!(
            (ln.end, ln.text.clone()),
            (Some(End::Length), vec![900u32]),
            "the admission token is the answer of a max_tokens = 1 request: the              non-MTP path publishes it, so withholding it would answer empty"
        );
    assert_eq!(lane_ceiling(&ln, &lim, &g), 0, "nothing to plan");
    assert_eq!(plan_round(&[&ln], &lim, &g), vec![None]);
    // No record can advance it, so no path can report an end late.
    let rec = DeviceLane::new(7, 6, 53, 900, &lim).inactive_record(3);
    assert_eq!(
        commit_round(&mut ln, &lim, &g, 0, &rec, -1),
        Err(RoundFault::NoTransition)
    );
    // `max_tokens = 0` is unreachable from serve (the budget is clamped to
    // >= 1 there); modelled so `generated <= max_new_tokens` never lies.
    // Degenerate, so it publishes nothing — unlike the max_tokens = 1 case.
    let zero = limits(0);
    let ln0 = lane(&zero, 900);
    assert_eq!(
        (ln0.end, ln0.text.clone()),
        (Some(End::Length), Vec::<u32>::new())
    );
    assert_eq!(ln0.remaining(&zero), 0);
    // A terminal first token is still the only reason for empty text when
    // the budget is spent.
    assert!(lane(&lim, EOS).text.is_empty());
    assert_eq!(lane(&lim, EOS).end, Some(End::Stop));
}

/// B2: a grammar or stop-string lane is width one in the plan *and* in the
/// commit, not only in `choose_width`.
#[test]
fn width_one_is_structural_for_grammar_and_stops() {
    let lim = limits(32);
    let wide = SpecGraph::from_name("speculative1x3").unwrap();
    for configure in [
        (|l: &mut Lane| l.grammar = true) as fn(&mut Lane),
        |l: &mut Lane| l.stop_strings = vec![vec![40, 41]],
    ] {
        let mut ln = lane(&lim, 900);
        configure(&mut ln);
        assert_eq!(
            lane_ceiling(&ln, &lim, &wide),
            1,
            "the plan caps the lane at one input"
        );
        assert_eq!(plan_round(&[&ln], &lim, &wide), vec![Some(1)]);
        // A wide record is refused structurally even if the caller plans
        // three inputs itself (the W=3 graph really is loaded).
        let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
        let rec = dev.round(&wide, &lim, &[10, 11], 2, 12);
        assert_eq!(rec.emitted, 3);
        assert_eq!(
            commit_round(&mut ln, &lim, &wide, 3, &rec, rec.sampled),
            Err(RoundFault::WidthOne { emitted: 3 })
        );
        // Width one still commits.
        let g1 = SpecGraph::from_name("speculative1x1").unwrap();
        let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
        let rec = dev.round(&g1, &lim, &[], 0, 55);
        let p = commit_round(&mut ln, &lim, &g1, 1, &rec, rec.sampled).unwrap();
        assert_eq!(p.published, vec![55]);
    }
}

/// B3: `Publish.end` carries the reason S2 needs, for every end.
#[test]
fn end_reasons_are_explicit() {
    let lim = limits(32);
    let g = SpecGraph::from_name("speculative1x6").unwrap();
    // EOS in the vector -> stop.
    let mut ln = lane(&lim, 900);
    let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
    let rec = dev.round(&g, &lim, &[10, EOS], 2, 99);
    let p = commit_round(&mut ln, &lim, &g, 6, &rec, rec.sampled).unwrap();
    assert_eq!(p.end, Some(End::Stop));
    assert_eq!(p.end.and_then(End::finish_reason), Some("stop"));

    // Budget -> length.
    let lim2 = limits(3);
    let mut ln = lane(&lim2, 900);
    let mut dev = DeviceLane::new(7, 6, 53, 900, &lim2);
    let rec = dev.round(&g, &lim2, &[10], 1, 11);
    let p = commit_round(&mut ln, &lim2, &g, 2, &rec, rec.sampled).unwrap();
    assert_eq!(p.end, Some(End::Length));
    assert_eq!(p.end.and_then(End::finish_reason), Some("length"));

    // A stop string -> stop, even with budget left.
    let mut ln = lane(&lim, 900);
    ln.stop_strings = vec![vec![40, 41]];
    let g1 = SpecGraph::from_name("speculative1x1").unwrap();
    let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
    commit_round(&mut ln, &lim, &g1, 1, &dev.round(&g1, &lim, &[], 0, 40), 40).unwrap();
    let p = commit_round(&mut ln, &lim, &g1, 1, &dev.round(&g1, &lim, &[], 0, 41), 41).unwrap();
    assert_eq!(p.end, Some(End::Stop));
    assert!(p.published.is_empty());

    // A running round carries no end.
    let mut ln = lane(&lim, 900);
    let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
    let rec = dev.round(&g, &lim, &[10], 0, 11);
    let p = commit_round(&mut ln, &lim, &g, 6, &rec, rec.sampled).unwrap();
    assert_eq!(p.end, None);
    assert_eq!(p.end.and_then(End::finish_reason), None);
}

/// B4: grammar completion is a normal end (`docs/59`); only committed
/// tokens advance the grammar, so the note lands after the commit and the
/// next round is refused.
#[test]
fn grammar_completion_finishes_the_lane() {
    let lim = limits(32);
    let g1 = SpecGraph::from_name("speculative1x1").unwrap();
    let mut ln = lane(&lim, 900);
    ln.grammar = true;
    let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
    // The committed token is what the grammar consumed.
    let rec = dev.round(&g1, &lim, &[], 0, 42);
    let p = commit_round(&mut ln, &lim, &g1, 1, &rec, rec.sampled).unwrap();
    assert_eq!(
        p.end, None,
        "a grammar round does not end the lane by itself"
    );
    assert_eq!(ln.consumed, 54, "one committed token");
    ln.note_grammar_complete();
    assert_eq!(ln.end, Some(End::Grammar));
    assert_eq!(
            ln.end.and_then(End::finish_reason),
            None,
            "schema completion is stop and tool completion is tool_calls (docs/59:87):              the model cannot see the request, so S4 maps it"
        );
    assert_eq!(lane_ceiling(&ln, &lim, &g1), 0);
    let again = dev.round(&g1, &lim, &[], 0, 43);
    assert_eq!(
        commit_round(&mut ln, &lim, &g1, 1, &again, again.sampled),
        Err(RoundFault::NoTransition),
        "no round may publish positions the grammar already finished"
    );
    assert_eq!(ln.text, vec![900, 42]);
}

/// B3 precedence: `Grammar` upgrades `Length` (a grammar that completes on
/// the round which spends the budget is still a grammar completion) and
/// never replaces `Stop` or `Device`.
#[test]
fn grammar_upgrades_length_but_never_stop_or_device() {
    // Budget spent in the same round the grammar completes.
    let lim = limits(2);
    let g1 = SpecGraph::from_name("speculative1x1").unwrap();
    let mut ln = lane(&lim, 900);
    ln.grammar = true;
    let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
    let rec = dev.round(&g1, &lim, &[], 0, 42);
    let p = commit_round(&mut ln, &lim, &g1, 1, &rec, rec.sampled).unwrap();
    assert_eq!(p.end, Some(End::Length), "the budget ended the round");
    ln.note_grammar_complete();
    assert_eq!(
        ln.end,
        Some(End::Grammar),
        "grammar outranks length in the precedence"
    );

    // A stop string ended the lane: grammar never replaces it.
    let lim = limits(32);
    let mut ln = lane(&lim, 900);
    ln.grammar = true;
    ln.stop_strings = vec![vec![40, 41]];
    let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
    commit_round(&mut ln, &lim, &g1, 1, &dev.round(&g1, &lim, &[], 0, 40), 40).unwrap();
    let p = commit_round(&mut ln, &lim, &g1, 1, &dev.round(&g1, &lim, &[], 0, 41), 41).unwrap();
    assert_eq!(p.end, Some(End::Stop));
    ln.note_grammar_complete();
    assert_eq!(ln.end, Some(End::Stop), "stop outranks grammar");

    // A bare device finish is not upgraded either.
    let mut ln = lane(&lim, 900);
    let mut r = DeviceLane::new(7, 6, 53, 900, &lim).inactive_record(1);
    r.sequence = 7;
    r.status = 2;
    r.emitted = 1;
    r.tokens[0] = 42;
    r.sampled = 42;
    r.consumed = 54;
    r.generated = 2;
    r.draft_cursor = 53;
    commit_round(&mut ln, &lim, &g1, 1, &r, r.sampled).unwrap();
    assert_eq!(ln.end, Some(End::Device));
    ln.note_grammar_complete();
    assert_eq!(ln.end, Some(End::Device), "device outranks grammar");
}

/// Minor 1/2: context exhaustion is an end (`End::Length`), at admission
/// and after a round, and it bounds a width-one lane too.
#[test]
fn context_end_finishes_the_lane() {
    // Admission on a prompt that already fills the context: the pending
    // token has no slot, but it is still the answer that was sampled.
    let lim = Limits {
        max_new_tokens: 32,
        context_tokens: 53,
        eos_ids: vec![EOS, EOS2],
        eos: EosPolicy::default(),
        lag_tokens: Some(1),
        vocab: VOCAB,
    };
    let ln = lane(&lim, 900);
    assert_eq!((ln.end, ln.text.clone()), (Some(End::Length), vec![900u32]));
    let g = SpecGraph::from_name("speculative1x3").unwrap();
    assert_eq!(lane_ceiling(&ln, &lim, &g), 0);

    // A round that reaches the edge ends the lane as `length`.
    let lim = Limits {
        context_tokens: 54,
        ..limits(32)
    };
    let mut ln = lane(&lim, 900);
    let mut dev = DeviceLane::new(7, 6, 53, 900, &lim);
    let rec = dev.round(&g, &lim, &[10], 0, 11);
    let p = commit_round(&mut ln, &lim, &g, 3, &rec, rec.sampled).unwrap();
    assert_eq!(ln.consumed, 54);
    assert_eq!(p.end, Some(End::Length));
    assert_eq!(p.end.and_then(End::finish_reason), Some("length"));

    // Minor 2: a grammar lane at the context edge reserves nothing.
    let mut ln = lane(&lim, 900);
    ln.grammar = true;
    ln.consumed = 54;
    assert_eq!(lane_ceiling(&ln, &lim, &g), 0);
    assert_eq!(lane_ceiling(&lane(&lim, 900), &lim, &g), 1);
}

// ---- the fixture: catalog and a scripted transcript ---------------

/// The reference package's declared speculative catalog and a scripted
/// host transcript, both from `fixtures/mtp-catalog-and-rounds.json`.
#[test]
fn fixture_catalog_and_scripted_rounds() {
    let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
    let text = std::fs::read_to_string(format!("{base}/mtp-catalog-and-rounds.json")).unwrap();
    let doc: serde_json::Value = serde_json::from_str(&text).unwrap();

    // The catalog: every declared graph parses to its descriptor extents.
    // The artifact carries names only — D and P here are the name parser's
    // rectangular default, not measured descriptor fields (docs/55 §10 Q2).
    let graphs = doc["graphs"].as_array().unwrap();
    assert_eq!(
        graphs.len(),
        19,
        "the package declares 19 speculative graphs"
    );
    let max_rows = doc["package"]["max_rows"].as_u64().unwrap() as usize;
    let mut widest = 0;
    for g in graphs {
        let name = g["name"].as_str().unwrap();
        let spec = SpecGraph::from_name(name)
            .unwrap_or_else(|| panic!("{name} does not parse as a speculative graph"));
        assert_eq!(spec.batch as u64, g["batch"].as_u64().unwrap(), "{name} B");
        assert_eq!(spec.width as u64, g["width"].as_u64().unwrap(), "{name} W");
        assert_eq!(
            spec.drafts as u64,
            g["drafts"].as_u64().unwrap(),
            "{name} D"
        );
        assert_eq!(
            spec.packed as u64,
            g["packed"].as_u64().unwrap(),
            "{name} P"
        );
        assert_eq!(spec.rows(), spec.packed, "rectangular programs: P = B x W");
        assert!(spec.packed <= max_rows, "{name} exceeds the declared P");
        widest = widest.max(spec.drafts);
    }
    assert_eq!(widest, 5, "the captured widths top out at W=6");
    assert_eq!(
        doc["staging"]["copy_token_slots"].as_u64().unwrap(),
        7,
        "the copy row reserves seven slots, wider than the captured catalog"
    );

    // The capture: a round stages `query_lengths = W`, W rows of PLE
    // weights and scales, and the package's fixed copy-slot row.
    let st = &doc["staging"];
    let weight_row = st["ple_weight_row_bytes"].as_u64().unwrap();
    let scale_row = st["ple_scale_row_bytes"].as_u64().unwrap();
    for (w, weights, scales) in [
        (
            st["first_width"].as_u64().unwrap(),
            st["first_ple_weights_bytes"].as_u64().unwrap(),
            st["first_ple_scales_bytes"].as_u64().unwrap(),
        ),
        (
            st["second_width"].as_u64().unwrap(),
            st["second_ple_weights_bytes"].as_u64().unwrap(),
            st["second_ple_scales_bytes"].as_u64().unwrap(),
        ),
    ] {
        assert_eq!(weights, w * weight_row, "PLE weights are W rows");
        assert_eq!(scales, w * scale_row, "PLE scales are W rows");
    }

    // The transcript: run the oracle, commit through the host rules, and
    // compare every published token and counter with the script.
    for lane_doc in doc["lanes"].as_array().unwrap() {
        let lim = Limits {
            max_new_tokens: lane_doc["limits"]["max_new_tokens"].as_u64().unwrap() as usize,
            context_tokens: lane_doc["limits"]["context_tokens"].as_u64().unwrap() as usize,
            eos_ids: lane_doc["limits"]["eos_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect(),
            eos: EosPolicy::default(),
            lag_tokens: lane_doc["limits"]["lag_tokens"]
                .as_u64()
                .map(|v| v as usize),
            vocab: lane_doc["limits"]["vocab"].as_u64().unwrap() as u32,
        };
        let generation = lane_doc["generation"].as_i64().unwrap();
        let prompt = lane_doc["prompt_tokens"].as_u64().unwrap() as usize;
        let first = lane_doc["first_token"].as_u64().unwrap() as u32;
        let mut ln = Lane::admit(generation, prompt, first, &lim);
        ln.grammar = lane_doc["grammar"].as_bool().unwrap();
        ln.stop_strings = lane_doc["stop_strings"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| {
                s.as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as u32)
                    .collect()
            })
            .collect();
        let mut dev = DeviceLane::new(generation, 6, prompt, first, &lim);
        assert_eq!(dev.lag_tokens, lim.lag_tokens);

        for round in lane_doc["rounds"].as_array().unwrap() {
            let graph = SpecGraph::from_name(round["graph"].as_str().unwrap()).unwrap();
            let drafts: Vec<u32> = round["drafts"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let accepted = round["accepted"].as_u64().unwrap() as usize;
            let sample = round["sample"].as_u64().unwrap() as u32;
            let planned = lane_ceiling(&ln, &lim, &graph);
            let rec = dev.round(&graph, &lim, &drafts, accepted, sample);
            let expect = &round["expect"];
            if let Some(fault) = expect["fault"].as_str() {
                let got =
                    commit_round(&mut ln, &lim, &graph, planned, &rec, rec.sampled).unwrap_err();
                let named = match got {
                    RoundFault::NoTransition => "NoTransition",
                    RoundFault::Inactive => "Inactive",
                    other => panic!("unexpected fault {other}"),
                };
                assert_eq!(named, fault, "{fault}");
                continue;
            }
            let p = commit_round(&mut ln, &lim, &graph, planned, &rec, rec.sampled)
                .unwrap_or_else(|e| panic!("{} round refused: {e}", round["graph"]));
            let published: Vec<u32> = expect["published"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            assert_eq!(p.published, published);
            assert_eq!(ln.consumed as u64, expect["consumed"].as_u64().unwrap());
            assert_eq!(ln.generated as u64, expect["generated"].as_u64().unwrap());
            let want_end = match expect["end"].as_str() {
                Some("Stop") => Some(End::Stop),
                Some("Length") => Some(End::Length),
                Some("Grammar") => Some(End::Grammar),
                Some("Device") => Some(End::Device),
                None => None,
                other => panic!("unknown end {other:?}"),
            };
            assert_eq!(p.end, want_end);
            assert_eq!(ln.is_finished(), want_end.is_some());
            assert_eq!(ln.pending.map(u64::from), expect["pending"].as_u64());
        }

        let fin = &lane_doc["expect_final"];
        let text: Vec<u32> = fin["text"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        assert_eq!(ln.text, text);
        assert_eq!(ln.consumed as u64, fin["consumed"].as_u64().unwrap());
        assert_eq!(ln.generated as u64, fin["generated"].as_u64().unwrap());
        assert_eq!(ln.is_finished(), fin["end"].is_string());
        assert_eq!(ln.pending.map(u64::from), fin["pending"].as_u64());
        assert_eq!(ln.snapshot_point(), ln.consumed);
    }
}

#[test]
fn earliest_stop_fused_and_overflow_paths_match_naive_across_edge_cases() {
    fn naive(stream: &[u32], stops: &[Vec<u32>]) -> Option<usize> {
        let mut best: Option<usize> = None;
        for stop in stops {
            if stop.is_empty() || stop.len() > stream.len() {
                continue;
            }
            for start in 0..=stream.len() - stop.len() {
                if stream[start..start + stop.len()] == stop[..] {
                    best = Some(best.map_or(start, |b| b.min(start)));
                    break;
                }
            }
        }
        best
    }

    let streams: &[&[u32]] = &[
        &[],
        &[1],
        &[5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17],
        &[10, 20, 10, 21, 10, 22, 10, 23, 10, 24, 30, 31, 40, 41],
        &[1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 4],
    ];
    let stop_sets: Vec<Vec<Vec<u32>>> = vec![
        vec![],
        vec![vec![]],
        vec![vec![10, 24]],
        vec![vec![40, 41], vec![10, 22], vec![], vec![30]],
        vec![vec![1, 1, 2], vec![2, 3]],
        // >4 non-empty stops exercises the overflow path.
        vec![
            vec![99, 100],
            vec![30, 31],
            vec![10, 24],
            vec![10, 23],
            vec![10, 22],
            vec![40, 41],
        ],
    ];
    for stream in streams {
        for stops in &stop_sets {
            assert_eq!(
                earliest_stop(stream, stops),
                naive(stream, stops),
                "mismatch on stream={stream:?} stops={stops:?}"
            );
        }
    }
}

#[test]
fn describe_device_error_code_decodes_base_and_high_byte_subcodes() {
    assert_eq!(describe_device_error_code(0), None);
    assert_eq!(describe_device_error_code(-1), None);
    assert_eq!(describe_device_error_code(99), None);

    assert_eq!(
        describe_device_error_code(1).as_deref(),
        Some("INVALID_DISTRIBUTION")
    );
    assert_eq!(
        describe_device_error_code(2).as_deref(),
        Some("DUPLICATE_SLOT")
    );
    assert_eq!(
        describe_device_error_code(6).as_deref(),
        Some("INVALID_SPECULATION")
    );
    assert_eq!(
        describe_device_error_code(32).as_deref(),
        Some("PAGED_BATCH")
    );

    // Every single DIST_ERR_* bit over INVALID_DISTRIBUTION (1).
    let dist_cases = [
        ((1 << 8) | 1, "INVALID_DISTRIBUTION: liveness"),
        ((2 << 8) | 1, "INVALID_DISTRIBUTION: target_invalid"),
        ((4 << 8) | 1, "INVALID_DISTRIBUTION: target_mass"),
        ((8 << 8) | 1, "INVALID_DISTRIBUTION: draft_invalid"),
        ((16 << 8) | 1, "INVALID_DISTRIBUTION: draft_mass"),
        ((32 << 8) | 1, "INVALID_DISTRIBUTION: draft_prob"),
        ((64 << 8) | 1, "INVALID_DISTRIBUTION: draft_token"),
        ((128 << 8) | 1, "INVALID_DISTRIBUTION: no_winner"),
        (
            ((2 | 4) << 8) | 1,
            "INVALID_DISTRIBUTION: target_invalid|target_mass",
        ),
        (
            ((1 | 0x200) << 8) | 1,
            "INVALID_DISTRIBUTION: liveness|extra=0x200",
        ),
    ];
    for (code, expected) in dist_cases {
        assert_eq!(
            describe_device_error_code(code).as_deref(),
            Some(expected),
            "code={code}"
        );
    }

    // PAGED_BATCH (32) sub-reasons: 288, 544, 800, plus unknown higher bit.
    assert_eq!(
        describe_device_error_code(288).as_deref(),
        Some("PAGED_BATCH: validation")
    );
    assert_eq!(
        describe_device_error_code(544).as_deref(),
        Some("PAGED_BATCH: participation")
    );
    assert_eq!(
        describe_device_error_code(800).as_deref(),
        Some("PAGED_BATCH: validation|participation")
    );
    assert_eq!(
        describe_device_error_code((0x5 << 8) | 32).as_deref(),
        Some("PAGED_BATCH: validation|extra=0x4")
    );

    // Unknown high-byte details on other base codes stay informative.
    assert_eq!(
        describe_device_error_code((0x3 << 8) | 6).as_deref(),
        Some("INVALID_SPECULATION: detail=0x3")
    );
    assert_eq!(
        describe_device_error_code((0x2 << 8) | 99).as_deref(),
        Some("base=99 detail=0x2")
    );

    // Display keeps the existing `"device error {code} suppressed the round"` prefix intact.
    assert_eq!(
        RoundFault::Device { code: 1 }.to_string(),
        "device error 1 suppressed the round (INVALID_DISTRIBUTION)"
    );
    assert_eq!(
        RoundFault::Device { code: (4 << 8) | 1 }.to_string(),
        "device error 1025 suppressed the round (INVALID_DISTRIBUTION: target_mass)"
    );
    assert_eq!(
        RoundFault::Device { code: 288 }.to_string(),
        "device error 288 suppressed the round (PAGED_BATCH: validation)"
    );
    assert_eq!(
        RoundFault::Device { code: 99 }.to_string(),
        "device error 99 suppressed the round"
    );
}
