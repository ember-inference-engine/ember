//! The boundary that separates reasoning from the answer must not depend on publication cuts.

use ember_core::reasoning::{added_close_offsets, CloseScan, ReasoningClose};
use ember_core::Tokenizer;

const ASCII: &str = "</think>";
const UNICODE: &str = "<｜end▁of▁thinking｜>";

/// `before` and `marker` are the intended partition, not the result of searching the turn.
/// `release` is when a live consumer has enough evidence; `None` means only at EOF.
fn check_cuts(before: &str, marker: &str, after: &str, release: Option<usize>) {
    let text = [before, marker, after].concat();
    let want = ReasoningClose {
        at: before.len(),
        len: marker.len(),
    };
    let mut scalars = CloseScan::default();
    for cut in text.char_indices().map(|(i, _)| i).chain([text.len()]) {
        let prefix = &text[..cut];
        let live = release.filter(|&at| at <= cut).map(|_| want);
        assert_eq!(scalars.update(prefix, false, None), live, "{cut}: {text}");

        // Coalescing can put both a tool opener and a closing fence in the same update.
        let mut halves = CloseScan::default();
        assert_eq!(halves.update(prefix, false, None), live, "{cut}: {text}");
        assert_eq!(
            halves.update(&text, true, None),
            Some(want),
            "{cut}: {text}"
        );
    }
    assert_eq!(scalars.update(&text, true, None), Some(want), "{text}");
}

#[test]
fn first_unquoted_close_wins_at_every_publication_cut() {
    for (first, other) in [(UNICODE, ASCII), (ASCII, UNICODE)] {
        // An exact single-backtick citation before the real close is skipped,
        // while an open or inline triple-backtick fence in thinking does not
        // hold or suppress the real close even when the answer contains code
        // fences (#2008).
        let before = format!("cite `{other}`; example:\n```rust\nα");
        let after = format!("\n```rust\nβ{other}γ\n```\n");
        let release = before.len() + first.len();
        check_cuts(&before, first, &after, Some(release));

        // Inline code ending in a single backtick directly before the real
        // close, followed immediately by a fenced code block, settles as soon
        // as the second trailing backtick arrives.
        let before_bt = format!("cite `{other}`; edit `file.rs`");
        let after_bt = format!("```rust\n{other}\n```");
        let release_bt = before_bt.len() + first.len() + 2;
        check_cuts(&before_bt, first, &after_bt, Some(release_bt));

        // A stray single backtick before a real close settles on the first
        // non-backtick byte after the marker.
        let before_stray = "stray `";
        let after_stray = format!("α{other}");
        let release_stray = before_stray.len() + first.len() + 'α'.len_utf8();
        check_cuts(before_stray, first, &after_stray, Some(release_stray));

        // A stray single backtick at EOF settles at finalisation.
        check_cuts(before_stray, first, "", None);
    }
}

#[test]
fn identical_visible_bytes_split_differently_for_bpe_and_added_tokens() {
    let tokenizer = Tokenizer::from_json(
        r#"{"model":{"vocab":{"</":0,"think>":1}},"added_tokens":[
          {"id":2,"content":"</think>"},{"id":3,"content":"<｜end▁of▁thinking｜>"},
          {"id":4,"content":"α"},{"id":5,"content":"<hidden>","special":true}]}"#
            .as_bytes(),
    )
    .unwrap();
    let text = format!("α{ASCII}{UNICODE}{ASCII}");
    let cases = [(&[0, 1][..], "α</think>", UNICODE), (&[2][..], "α", ASCII)];
    for (first_ids, before, marker) in cases {
        let ids = [&[4, 5], first_ids, &[3, 2]].concat();
        assert_eq!(tokenizer.decode_visible(&ids).unwrap(), text);
        let want = ReasoningClose {
            at: before.len(),
            len: marker.len(),
        };
        let mut scan = CloseScan::default();
        for end in 0..=ids.len() {
            let ids = &ids[..end];
            let prefix = tokenizer.decode_visible(ids).unwrap();
            let offsets = added_close_offsets(&tokenizer, ids).unwrap();
            let live = (prefix.len() >= before.len() + marker.len()).then_some(want);
            assert_eq!(scan.update(&prefix, false, Some(&offsets)), live, "{ids:?}");
        }
        let offsets = added_close_offsets(&tokenizer, &ids).unwrap();
        assert_eq!(scan.update(&text, true, Some(&offsets)), Some(want));
    }
}
