//! The declared context window and its page limits. Moved out of `contract_stage.rs` unchanged.
use super::{
    check_declared_context, check_page_window, page_window, validated_page_window,
    ContextLimit, ContextWindow,
};

/// The package's own page size from pkg31 and the store's flares: 128 tokens a
/// page. A tiny budget is what a low-free-VRAM boot produces, and the window it
/// can back is correspondingly short.
const PAGE_TOKENS: u32 = 128;

fn limit_of(err: &anyhow::Error) -> &ContextLimit {
    err.downcast_ref::<ContextLimit>()
        .unwrap_or_else(|| panic!("expected a context limit, got {err:#}"))
}

/// A request whose pages run past the mapping is refused, not truncated: a
/// window that stops early leaves the rest of the table at its old contents, so
/// every later page aliases whatever the previous request put there.
#[test]
fn a_request_past_the_backed_pages_is_refused() {
    // 683 pages of 128 tokens = 87,424 tokens; prompt + answer is one page more.
    let err = page_window(PAGE_TOKENS, 87_425, 16, 0, Some(683)).unwrap_err();
    let limit = limit_of(&err);
    assert_eq!(limit.first_page, 0);
    assert_eq!(limit.pages, 684);
    assert_eq!(limit.backed, 683);
    assert_eq!(limit.page_tokens, 128);
    let message = err.to_string();
    assert!(message.contains("684 pages"), "{message}");
    assert!(message.contains("683 pages"), "{message}");
    assert!(message.contains("context limit"), "{message}");
}

/// The same request at the same page count fits, and every id it emits is inside
/// the mapping - the last id is `backed - 1`, never `backed`.
#[test]
fn a_request_that_fits_names_only_backed_pages() {
    let pages = page_window(PAGE_TOKENS, 87_168, 0, 0, Some(683)).unwrap();
    assert_eq!(pages.len(), 681);
    assert_eq!(pages[0], 0);
    assert_eq!(*pages.last().unwrap(), 680);
    assert!(pages.iter().all(|&p| (p as u64) < 683));
}

/// A batch lane starts at its own page base, so the bound is on `base + count`:
/// lane 1 can be refused while lane 0 fits.
#[test]
fn a_lane_is_bounded_from_its_page_base() {
    // 24 pages backed; lane 0 owns 0..16, lane 1 would need 16..32.
    check_page_window(PAGE_TOKENS, 1_536, 512, 0, Some(24)).unwrap();
    let err = page_window(PAGE_TOKENS, 1_536, 512, 16, Some(24)).unwrap_err();
    let limit = limit_of(&err);
    assert_eq!((limit.first_page, limit.pages), (16, 16));
    assert!(err.to_string().contains("pages 16..32"), "{err}");
}

/// A boot that mapped no plane of its own (the reference layout, or `--no-cache`)
/// leaves the window unchanged: there is nothing to bound it against.
#[test]
fn no_backed_pages_keeps_the_unbounded_window() {
    let pages = page_window(PAGE_TOKENS, 100_000, 1_000, 0, None).unwrap();
    assert_eq!(pages.len(), 790, "ceil((100,000 + 1,000) / 128)");
    assert_eq!(pages[0], 0);
    assert!(check_page_window(PAGE_TOKENS, 1_000_000, 1_000, 0, None).is_ok());
}

/// A pool lease is the request's page list, not a contiguous range: the ids may
/// be in any order, and every id must name a mapped page. The lease must hold at
/// least the pages the prompt needs - decode appends the growth pages lazily at
/// page boundaries - so the prompt-only lease and the prompt + growth lease are
/// both valid, while a lease shorter than the prompt is refused instead of being
/// staged as a table with an aliased prompt tail.
#[test]
fn a_pooled_window_must_hold_at_least_the_prompt_pages() {
    // 200 prompt tokens at 128 tokens/page is two pages; prompt + 100 answer
    // tokens is three, so the two-page lease is shorter than the old exact count.
    let legacy = page_window(PAGE_TOKENS, 200, 100, 0, Some(100)).unwrap();
    assert_eq!(legacy, vec![0, 1, 2], "prompt + budget, contiguous");

    let lease = [9, 4];
    let prompt_only = validated_page_window(PAGE_TOKENS, 200, 100, 0, Some(100), &lease)
        .expect("two prompt pages are enough");
    assert!(matches!(prompt_only, std::borrow::Cow::Borrowed(_)));
    assert_eq!(prompt_only.as_ptr(), lease.as_ptr());
    assert_eq!(prompt_only.as_ref(), lease.as_slice());

    let growth =
        validated_page_window(PAGE_TOKENS, 200, 100, 0, Some(100), &[9, 4, 2]).unwrap();
    assert_eq!(growth, vec![9, 4, 2], "prompt + one growth page is valid");

    let short = validated_page_window(PAGE_TOKENS, 200, 100, 0, Some(100), &[9]).unwrap_err();
    let message = short.to_string();
    assert!(
        message.contains("needs at least 2 page(s)"),
        "the refusal names the prompt page count: {message}"
    );
    assert!(message.contains("200-token prompt"), "{message}");
    assert!(message.contains("128 tokens/page"), "{message}");

    let negative =
        validated_page_window(PAGE_TOKENS, 200, 100, 0, Some(100), &[9, -1]).unwrap_err();
    assert!(
        negative.to_string().contains("negative page -1"),
        "{negative}"
    );
    let past =
        validated_page_window(PAGE_TOKENS, 200, 100, 0, Some(100), &[9, 100]).unwrap_err();
    assert!(
        past.to_string().contains("outside this boot"),
        "an id at `backed` is still refused: {past}"
    );

    let empty = validated_page_window(PAGE_TOKENS, 200, 100, 0, Some(100), &[])
        .expect("the legacy empty-lease path");
    assert_eq!(
        empty, legacy,
        "no lease keeps the static prompt + budget window"
    );
}

/// The declared window is prompt + requested answer, not the prompt alone:
/// 131,048 + 24 fits a 131,072 context, one more prompt token does not, and a
/// package with no declared window (0) leaves the page bound to decide.
#[test]
fn declared_context_covers_prompt_plus_answer() {
    let declared = 131_072u64;
    check_declared_context(131_048, 24, declared).expect("the fitted full-context recipe");
    check_declared_context(131_071, 0, declared)
        .expect("a zero budget reserves the runtime's effective one token");
    let err = check_declared_context(131_072, 0, declared)
        .expect_err("the clamp boundary is one position past the window");
    assert!(format!("{err:#}").contains("max_tokens 1"));
    let err = check_declared_context(131_049, 24, declared)
        .expect_err("one token past the window is refused");
    let window = err
        .downcast_ref::<ContextWindow>()
        .expect("a typed context-window error");
    assert_eq!(
        (window.prompt, window.max_new, window.declared),
        (131_049, 24, declared)
    );
    let err = check_declared_context(131_072, 24, declared)
        .expect_err("the overflow case is a contract test");
    let text = format!("{err:#}");
    assert!(
        text.contains("exceeds this boot's 131072-token request window"),
        "{text}"
    );
    assert!(!text.contains("context_length_exceeded"), "{text}");
    check_declared_context(200_000, 24, 0).expect("no declared window");
}

/// The page table at the declared maximum is exact: the last prompt token and
/// the one decode position occupy the last page of the window, and one token
/// more needs exactly one more page. This is the arithmetic the declared
/// check then refuses; it must not be an off-by-one inside the table.
#[test]
fn max_length_page_boundaries_are_exact() {
    // The gate-v2 package: 16 tokens/page, declared 131,072.
    let max_prompt = page_window(16, 131_071, 1, 0, Some(8_192)).unwrap();
    assert_eq!(max_prompt.len(), 8_192, "131,071 + 1 at 16 tokens/page");
    assert_eq!(max_prompt[0], 0);
    assert_eq!(*max_prompt.last().unwrap(), 8_191);
    let fitted = page_window(16, 131_048, 24, 0, Some(8_192)).unwrap();
    assert_eq!(fitted.len(), 8_192, "the exact-fit recipe's window");
    assert_eq!(*fitted.last().unwrap(), 8_191);
    // One token past the window is a distinct page, and the page check with
    // that backing admits it; the declared check is the seam that refuses it.
    let past = page_window(16, 131_072, 1, 0, Some(8_193)).unwrap();
    assert_eq!(past.len(), 8_193);
    assert_eq!(*past.last().unwrap(), 8_192);
    let err = page_window(16, 131_072, 1, 0, Some(8_192)).unwrap_err();
    assert_eq!(limit_of(&err).pages, 8_193);
    assert!(err.to_string().contains("8193 pages"), "{err}");
    assert!(err.to_string().contains("8192 pages"), "{err}");
}

/// A package declaring a nonsense page size does not divide by zero, and the
/// answer still reports the page size it used.
#[test]
fn a_zero_page_size_is_treated_as_one_token() {
    let pages = page_window(0, 10, 2, 0, Some(12)).unwrap();
    assert_eq!(pages.len(), 12);
    let err = page_window(0, 10, 3, 0, Some(12)).unwrap_err();
    assert_eq!(limit_of(&err).page_tokens, 1);
}
