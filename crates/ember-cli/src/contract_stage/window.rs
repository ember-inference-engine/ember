//! The declared context window: page spans and the checks that refuse
//! a window the cache cannot back. Moved out of `contract_stage.rs` unchanged.
use super::*;
use std::borrow::Cow;
/// A request whose page window runs past the cache pages this boot mapped.
///
/// `page_window` is where a request's pages become physical ids, so it is the seam
/// that has to refuse a request that would name a page nobody backed. The HTTP seam
/// reports this as `400` / `context_limit` (`docs/35-http-error-contract.md`) and
/// `docs/43-cache-budget.md` records why the bound exists.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextLimit {
    /// First page id the request would own.
    pub first_page: u64,
    /// Pages prompt + answer need, starting there.
    pub pages: u64,
    /// Pages every KV plane in this boot backs.
    pub backed: u64,
    /// Tokens one page holds (the package's `cache.page_tokens`).
    pub page_tokens: u64,
}

impl std::fmt::Display for ContextLimit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let per = self.page_tokens.max(1);
        write!(
            f,
            "context limit: the request needs {} pages of {} tokens ({} tokens, pages \
             {}..{}), but this boot mapped {} pages ({} tokens); a page id is a physical \
             address, so a longer request would write past the cache - shorten the \
             prompt, lower max_tokens, or raise --cache-gib",
            self.pages,
            per,
            self.pages.saturating_mul(per),
            self.first_page,
            self.first_page.saturating_add(self.pages),
            self.backed,
            self.backed.saturating_mul(per),
        )
    }
}

impl std::error::Error for ContextLimit {}

/// The page span a request owns: `(first, count)`, not materialised.
pub(super) fn page_span(page_tokens: u32, prompt_len: usize, budget: u32, base: i64) -> (u64, u64) {
    let page_tokens = page_tokens.max(1) as u64;
    let count = (prompt_len as u64)
        .saturating_add(budget as u64)
        .div_ceil(page_tokens);
    (base.max(0) as u64, count)
}

/// Refuse a window that would name a page at or past the cache's backed pages.
///
/// `backed` is the page count every mapped KV plane holds (`Declared::pages`, which
/// is also what `memory_capacity` advertises). When it is `None` this boot mapped no
/// plane of its own (a reference-packed package, or `--no-cache`) and there is
/// nothing to bound against. Page ids are int32 entries in the package's table, so a
/// count past `i32::MAX` is not addressable either and is clamped to the same limit.
pub fn check_page_window(
    page_tokens: u32,
    prompt_len: usize,
    budget: u32,
    base: i64,
    backed: Option<u64>,
) -> Result<()> {
    let Some(backed) = backed else {
        return Ok(());
    };
    let (first, pages) = page_span(page_tokens, prompt_len, budget, base);
    let ceiling = backed.min(i32::MAX as u64 + 1);
    if first.saturating_add(pages) > ceiling {
        return Err(anyhow::Error::new(ContextLimit {
            first_page: first,
            pages,
            backed: ceiling,
            page_tokens: page_tokens.max(1) as u64,
        }));
    }
    Ok(())
}

/// A request whose prompt plus requested answer exceeds the sequence window
/// this boot can address. Ember refuses it with a typed `400`; the route's wire
/// code is `context_limit` on chat and `context_length_exceeded` on the
/// non-chat routes (`docs/35-http-error-contract.md`). The value is the
/// declared context bounded by the `page_tables` row when the package declares
/// one (`Serving::context_limit_tokens`), so the message names the request
/// window rather than claiming the package declared a smaller context. Ember's
/// page bound (`docs/43`) is physical cache memory, not the model contract, so
/// both checks are needed: pages can fit while the request window does not.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextWindow {
    pub prompt: u64,
    pub max_new: u64,
    /// The addressable request window: the declared context, bounded by the
    /// page ids one `page_tables` row can name.
    pub declared: u64,
}

impl std::fmt::Display for ContextWindow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "context window: prompt {} + max_tokens {} = {} tokens exceeds this \
             boot's {}-token request window (the declared context, bounded by \
             the page-table row when the package declares one; shorten the \
             prompt or lower max_tokens)",
            self.prompt,
            self.max_new,
            self.prompt.saturating_add(self.max_new),
            self.declared
        )
    }
}

impl std::error::Error for ContextWindow {}

/// A ladder whose single prefill window is wider than the package can stage.
/// The prompt itself may fit the declared context; the captured graph (or its
/// `token_ids` buffer) still cannot hold one window. It is a request error: the
/// same prompt is servable when the ladder cuts it into narrower chunks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextStage {
    pub prompt: u64,
    pub staged: u64,
    pub limit: u64,
}

impl std::fmt::Display for ContextStage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "context staging: the prompt is {} tokens and one prefill stages {}, but the \
             package's token buffer/context holds {} tokens; no declared prefill bucket can \
             cut the prompt into a window this package can stage",
            self.prompt, self.staged, self.limit
        )
    }
}

impl std::error::Error for ContextStage {}

/// Refuse a request whose prompt + requested answer exceeds the declared total
/// context, before any SSE header. `declared == 0` means the package states no
/// window and the check is skipped (the page bound still applies).
pub fn check_declared_context(prompt_len: usize, max_new: i64, declared: u64) -> Result<()> {
    // The runtime clamps the answer budget to at least one token
    // (`budget.max(1)`), so the check must reserve the same effective budget: a
    // zero budget still decodes one token, and checking zero would admit a
    // request that writes one position past the declared window.
    let max_new = max_new.max(1) as u64;
    let total = prompt_len as u64 + max_new;
    if declared > 0 && total > declared {
        return Err(anyhow::Error::new(ContextWindow {
            prompt: prompt_len as u64,
            max_new,
            declared,
        }));
    }
    Ok(())
}

/// The pages one request owns: `count` page ids starting at the request's base.
///
/// The window covers prompt **and** answer. A decode step writes its KV at
/// `position / page_tokens`, so a table sized for the prompt alone runs out after
/// `prompt_len` tokens and every later step writes through an index the table does not
/// have - measured on qwen3.5-4b (page_tokens 16), where a 27-token prompt repeated a
/// sentence from about token 60 while the official runtime, which sizes for the
/// request, answered coherently.
///
/// `backed` is the pages this boot actually mapped in each plane. It is a hard bound,
/// not a clamp: a request that does not fit is refused ([`ContextLimit`]) rather than
/// emitting an id the plane does not back, because a window that stops early aliases
/// every later page onto whatever the neighbouring entries hold.
pub fn page_window(
    page_tokens: u32,
    prompt_len: usize,
    budget: u32,
    base: i64,
    backed: Option<u64>,
) -> Result<Vec<i32>> {
    check_page_window(page_tokens, prompt_len, budget, base, backed)?;
    let (first, count) = page_span(page_tokens, prompt_len, budget, base);
    Ok((first..first + count).map(|p| p as i32).collect())
}

/// The request's page ids, from a pool lease when one was granted.
///
/// `leased` is [`Placement::pages`], in token order. Empty means the legacy
/// contiguous window from `page_base`, which still covers prompt + answer: a
/// static table never grows, so it has to name every page the whole request can
/// write.
///
/// A non-empty lease is the pooled path's lazily grown table. It must hold **at
/// least** the pages the prompt needs, `ceil(prompt_len / page_tokens)`, and
/// every id must be inside the mapped planes. It need not cover prompt +
/// answer: the prefill reserves the prompt's pages, and each decode step that
/// crosses a page boundary appends the growth page it is about to write, so the
/// page-table row is staged only as long as the pages actually leased and grows
/// at page boundaries. A lease shorter than the prompt is refused rather than
/// staged as a table whose missing prompt tail aliases onto another request's
/// pages. A lease longer than the prompt - the prompt plus one growth page, or
/// more - is valid and returned verbatim; the extra ids are pages a later decode
/// position writes, and a later request window may need them. The page-table row
/// width is checked at boot, before a listener exists, because the row is fixed
/// per package.
pub fn validated_page_window(
    page_tokens: u32,
    prompt_len: usize,
    budget: u32,
    base: i64,
    backed: Option<u64>,
    leased: &[i32],
) -> Result<Cow<'_, [i32]>> {
    if leased.is_empty() {
        return page_window(page_tokens, prompt_len, budget, base, backed).map(Cow::Owned);
    }
    let page_tokens = page_tokens.max(1);
    // Growth is lazy: the lease carries the prompt's pages and may carry the
    // pages decode appends as it crosses boundaries, so this is a floor, not an
    // exact count. `budget` does not bound it - a longer lease is legitimate.
    let needed = (prompt_len as u64).div_ceil(page_tokens as u64);
    if (leased.len() as u64) < needed {
        anyhow::bail!(
            "a pooled page lease holds {} page(s), but the {prompt_len}-token prompt \
             needs at least {needed} page(s) at {page_tokens} tokens/page",
            leased.len(),
        );
    }
    if let Some(&page) = leased.iter().find(|p| **p < 0) {
        anyhow::bail!("a pooled page lease names negative page {page}");
    }
    if let Some(backed) = backed {
        let ceiling = backed.min(i32::MAX as u64 + 1);
        if let Some(&page) = leased.iter().find(|p| **p as u64 >= ceiling) {
            anyhow::bail!(
                "a pooled page lease names page {page}, outside this boot's {ceiling} \
                 backed page(s)"
            );
        }
    }
    Ok(Cow::Borrowed(leased))
}

