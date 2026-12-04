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
        let before = format!("cite `{other}`; example:\n``````\nα");
        let inside = format!("\nβ{other}γ\n");
        for tool in ["<tool_call>", "<｜DSML｜"] {
            // The tool arrives first: the first fenced close is real, even though a
            // second candidate and the opening bytes of the tool arrived before release.
            let after = format!("{inside}{tool} call\n````\n{other}");
            let release = before.len() + first.len() + inside.len() + tool.len();
            check_cuts(&before, first, &after, Some(release));

            // The fence closes first: both fenced markers are citations, and a tool
            // opener later in the same publication must not retroactively accept them.
            let quoted = format!("{before}{first}{inside}````\n{tool} example\n");
            let release = quoted.len() + other.len();
            check_cuts(&quoted, other, first, Some(release));
        }
        check_cuts(&before, first, &inside, None);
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
