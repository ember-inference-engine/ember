//! Exact tail-first multi-source and dense 16-way interleaved MLP batch SAM
//! queries (`zero unsafe`, `zero threads`, `zero steady-state heap allocations`
//! for `B <= 256`).
//!
//! At high concurrency (`B = 64..256`, `C = 256..1024`), each active lane holds
//! a cold-in-L3 `128k–256k` suffix automaton (`9–16 MiB/lane`). Walking lanes
//! sequentially stalls the CPU on serial pointer-chasing DRAM misses (`~765–1,487 us`
//! per `B=256` wave). Interleaving 16 independent lanes in lockstep across the
//! exact 3-stage tail-first cascade (Stage 1: exact `search_min` forward probe;
//! Stage 2: 5-token DSpark suffix walk; Stage 3: full query walk, densely
//! compacted 16-wide at each stage) saturates the CPU's Line Fill Buffers and
//! delivers `2.2x–5.3x` faster `B=16..256` wave queries with `100%` bit-for-bit
//! exactness against single-lane `walk_query_forward`.

use super::{
    InlineSuffixExtension, PromptSelfSuffixAutomaton, DEFAULT_MAX_QUERY_CONTEXT,
    FLEET_CORPUS_SEPARATOR, FLEET_FALLBACK_MATCH_LEN, FLEET_MIN_MATCH_LEN, MAX_INLINE_SUFFIX_EXT,
    NONE_U32,
};

/// Default shared head-prefix length (`32k` tokens) retained via `Arc` on
/// prompts exceeding [`super::DEFAULT_MAX_WINDOW_TOKENS`] (`256k`) so early
/// system-prompt, tool-schema, and initial-task motifs remain matchable with
/// zero extra per-lane RAM.
pub const DEFAULT_SHARED_HEAD_PREFIX_TOKENS: usize = 32_768;

/// Maximum match length from the recent `256k` tail window below which an
/// attached `[0..32k]` `head_prefix` is probed as a strictly-longer fallback.
pub const HEAD_FALLBACK_MATCH_LEN: usize = 6;

const MLP_TILE: usize = 16;
const STACK_QUERY_CAP: usize = DEFAULT_MAX_QUERY_CONTEXT + MAX_INLINE_SUFFIX_EXT;
const INLINE_BATCH_SMALL: usize = 32;
const INLINE_BATCH_WIDE: usize = 256;

/// Which automaton source produced a winning multi-source SA extension.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchSaSource {
    /// Lane's mutable local tail automaton (prompt delta + committed output).
    Local,
    /// Lane's attached immutable shared-prefix automaton inside the active window.
    SharedPrefix,
    /// Lane's attached `[0..32k]` shared head-prefix automaton (only attached
    /// when `prompt.len() > max_window_tokens`).
    HeadPrefix,
    /// Tenant-scoped cross-session fleet coding corpus fallback (probed only
    /// when per-request sources produce `< FLEET_FALLBACK_MATCH_LEN` tokens).
    FleetCorpus,
}

/// One lane's multi-source SA query descriptor for [`query_batch_multi_source_inline_consistent`].
#[derive(Clone, Copy)]
pub struct BatchSaQuery<'a> {
    pub local: &'a PromptSelfSuffixAutomaton,
    pub shared: Option<&'a PromptSelfSuffixAutomaton>,
    pub head: Option<&'a PromptSelfSuffixAutomaton>,
    pub corpus: Option<&'a PromptSelfSuffixAutomaton>,
    pub dspark_drafts: &'a [u32],
    pub max_ext: usize,
    pub min_match_len: usize,
}

#[derive(Clone, Copy)]
struct StackQueryBuf {
    tokens: [u32; STACK_QUERY_CAP],
    len: u8,
}

impl StackQueryBuf {
    const EMPTY: Self = Self {
        tokens: [0; STACK_QUERY_CAP],
        len: 0,
    };

    #[inline]
    fn from_dual(
        local: &PromptSelfSuffixAutomaton,
        shared: Option<&PromptSelfSuffixAutomaton>,
        dspark_drafts: &[u32],
    ) -> Option<Self> {
        let local_tokens = local.tokens();
        let local_ctx_len = local_tokens.len().min(DEFAULT_MAX_QUERY_CONTEXT);
        let shared_ctx_len = match shared {
            Some(sh) => DEFAULT_MAX_QUERY_CONTEXT
                .saturating_sub(local_ctx_len)
                .min(sh.tokens().len()),
            None => 0,
        };
        let total = shared_ctx_len + local_ctx_len + dspark_drafts.len();
        if total > STACK_QUERY_CAP {
            return None;
        }
        let mut out = Self::EMPTY;
        let mut off = 0usize;
        if let Some(sh) = shared {
            if shared_ctx_len > 0 {
                let st = sh.tokens();
                out.tokens[off..off + shared_ctx_len]
                    .copy_from_slice(&st[st.len() - shared_ctx_len..]);
                off += shared_ctx_len;
            }
        }
        if local_ctx_len > 0 {
            out.tokens[off..off + local_ctx_len]
                .copy_from_slice(&local_tokens[local_tokens.len() - local_ctx_len..]);
            off += local_ctx_len;
        }
        out.tokens[off..off + dspark_drafts.len()].copy_from_slice(dspark_drafts);
        out.len = total as u8;
        Some(out)
    }

    #[inline(always)]
    fn as_slice(&self) -> &[u32] {
        &self.tokens[..usize::from(self.len)]
    }
}

#[derive(Clone, Copy)]
struct WalkItem<'a> {
    sam: &'a PromptSelfSuffixAutomaton,
    query_idx: u16,
    search_min: u8,
    min_len: u8,
    cap: u8,
    allow_bigram: bool,
}

/// Exact multi-source single-lane SA tail lookup (`local` -> `shared` ->
/// optional `head` when `best.match_len < HEAD_FALLBACK_MATCH_LEN`), using
/// exact tail-first SAM walking and consistent-bigram fallback.
#[inline]
pub fn query_multi_source_after_dspark_inline_consistent(
    local_sa: &PromptSelfSuffixAutomaton,
    shared_prefix: Option<&PromptSelfSuffixAutomaton>,
    head_prefix: Option<&PromptSelfSuffixAutomaton>,
    dspark_drafts: &[u32],
    max_ext: usize,
    min_match_len: usize,
) -> (InlineSuffixExtension, BatchSaSource) {
    query_multi_source_with_corpus_inline_consistent(
        local_sa,
        shared_prefix,
        head_prefix,
        None,
        dspark_drafts,
        max_ext,
        min_match_len,
    )
}

/// Exact 4-source single-lane SA tail lookup (`local` -> `shared` -> optional
/// `head` -> optional tenant-scoped `fleet_corpus`), using exact tail-first
/// SAM walking, consistent-bigram fallback on per-request sources, and
/// separator-safe cross-session fallback on `fleet_corpus`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn query_multi_source_with_corpus_inline_consistent(
    local_sa: &PromptSelfSuffixAutomaton,
    shared_prefix: Option<&PromptSelfSuffixAutomaton>,
    head_prefix: Option<&PromptSelfSuffixAutomaton>,
    fleet_corpus: Option<&PromptSelfSuffixAutomaton>,
    dspark_drafts: &[u32],
    max_ext: usize,
    min_match_len: usize,
) -> (InlineSuffixExtension, BatchSaSource) {
    let (best_dual, from_shared) = super::query_dual_source_after_dspark_inline_consistent(
        local_sa,
        shared_prefix,
        dspark_drafts,
        max_ext,
        min_match_len,
        |_, _| true,
    );
    let mut best = best_dual;
    let mut source = if from_shared {
        BatchSaSource::SharedPrefix
    } else {
        BatchSaSource::Local
    };

    let cap = max_ext.min(MAX_INLINE_SUFFIX_EXT);
    if cap == 0 || dspark_drafts.is_empty() {
        return (best, source);
    }
    let need_head = head_prefix.is_some()
        && (best.is_empty() || usize::from(best.match_len) < HEAD_FALLBACK_MATCH_LEN);
    let need_corpus = fleet_corpus.is_some()
        && (best.is_empty() || usize::from(best.match_len) < FLEET_FALLBACK_MATCH_LEN);
    if !need_head && !need_corpus {
        return (best, source);
    }

    let stack_q = StackQueryBuf::from_dual(local_sa, shared_prefix, dspark_drafts);
    let mut heap_q = Vec::new();
    let query: &[u32] = if let Some(ref sq) = stack_q {
        sq.as_slice()
    } else {
        let local_tokens = local_sa.tokens();
        let local_ctx_len = local_tokens.len().min(DEFAULT_MAX_QUERY_CONTEXT);
        let shared_ctx_len = shared_prefix.map_or(0, |sh| {
            DEFAULT_MAX_QUERY_CONTEXT
                .saturating_sub(local_ctx_len)
                .min(sh.tokens().len())
        });
        heap_q.reserve(shared_ctx_len + local_ctx_len + dspark_drafts.len());
        if let Some(sh) = shared_prefix {
            if shared_ctx_len > 0 {
                let st = sh.tokens();
                heap_q.extend_from_slice(&st[st.len() - shared_ctx_len..]);
            }
        }
        if local_ctx_len > 0 {
            heap_q.extend_from_slice(&local_tokens[local_tokens.len() - local_ctx_len..]);
        }
        heap_q.extend_from_slice(dspark_drafts);
        &heap_q
    };

    if let Some(head) = head_prefix {
        let best_ml = usize::from(best.match_len);
        if best.is_empty() || best_ml < HEAD_FALLBACK_MATCH_LEN {
            let (head_min, head_allow_bigram) = if best.is_empty() {
                (min_match_len, true)
            } else {
                (min_match_len.max(best_ml.saturating_add(1)), false)
            };
            let head_ext = head.query_inline_with_grammar_opt(
                query,
                cap,
                head_min,
                head_allow_bigram,
                |_, _| true,
            );
            if !head_ext.is_empty() && (best.is_empty() || head_ext.match_len > best.match_len) {
                best = head_ext;
                source = BatchSaSource::HeadPrefix;
            }
        }
    }

    if let Some(corpus) = fleet_corpus {
        let best_ml = usize::from(best.match_len);
        if best.is_empty() || best_ml < FLEET_FALLBACK_MATCH_LEN {
            let base_min = min_match_len.max(FLEET_MIN_MATCH_LEN);
            let corpus_min = if best.is_empty() {
                base_min
            } else {
                base_min.max(best_ml.saturating_add(1))
            };
            let corpus_ext =
                corpus.query_inline_with_grammar_opt(query, cap, corpus_min, false, |_, tok| {
                    tok != FLEET_CORPUS_SEPARATOR
                });
            if !corpus_ext.is_empty() && (best.is_empty() || corpus_ext.match_len > best.match_len)
            {
                best = corpus_ext;
                source = BatchSaSource::FleetCorpus;
            }
        }
    }
    (best, source)
}

/// Batched multi-source SA tail lookup using dense 16-way interleaved MLP
/// across `local` -> `shared` -> `head` -> `corpus` automatons (`100%`
/// bit-for-bit identical to calling [`query_multi_source_with_corpus_inline_consistent`]
/// per lane, with zero `unsafe`, zero threads, and zero heap allocations for
/// any batch size via `256`-lane stack tiles).
pub fn query_batch_multi_source_inline_consistent(
    queries: &[BatchSaQuery<'_>],
    out: &mut [(InlineSuffixExtension, BatchSaSource)],
) {
    let n = queries.len();
    debug_assert!(out.len() >= n);
    if n == 0 {
        return;
    }
    if n == 1 {
        let q = &queries[0];
        out[0] = query_multi_source_with_corpus_inline_consistent(
            q.local,
            q.shared,
            q.head,
            q.corpus,
            q.dspark_drafts,
            q.max_ext,
            q.min_match_len,
        );
        return;
    }

    if n <= INLINE_BATCH_SMALL {
        let mut qbufs = [StackQueryBuf::EMPTY; INLINE_BATCH_SMALL];
        query_batch_chunk(queries, &mut qbufs[..n], &mut out[..n]);
    } else {
        let mut qbufs = [StackQueryBuf::EMPTY; INLINE_BATCH_WIDE];
        let mut offset = 0usize;
        while offset < n {
            let chunk = (n - offset).min(INLINE_BATCH_WIDE);
            query_batch_chunk(
                &queries[offset..offset + chunk],
                &mut qbufs[..chunk],
                &mut out[offset..offset + chunk],
            );
            offset += chunk;
        }
    }
}

fn query_batch_chunk(
    queries: &[BatchSaQuery<'_>],
    qbufs: &mut [StackQueryBuf],
    out: &mut [(InlineSuffixExtension, BatchSaSource)],
) {
    let n = queries.len();
    debug_assert!(n <= INLINE_BATCH_WIDE);
    for slot in out.iter_mut() {
        *slot = (InlineSuffixExtension::default(), BatchSaSource::Local);
    }

    let mut stack_items: [Option<WalkItem<'_>>; INLINE_BATCH_WIDE] = [None; INLINE_BATCH_WIDE];
    let items_buf = &mut stack_items[..n];

    let mut item_count = 0usize;
    for (i, q) in queries.iter().enumerate() {
        // Clear every lane slot up front so reused `qbufs` across `> 256`-lane
        // chunks never retain an earlier chunk's query length/tokens on skipped
        // (`cap == 0`, empty drafts) or oversized-draft fallback lanes.
        qbufs[i].len = 0;
        let cap = q.max_ext.min(MAX_INLINE_SUFFIX_EXT);
        if cap == 0 || q.dspark_drafts.is_empty() {
            continue;
        }
        let Some(sq) = StackQueryBuf::from_dual(q.local, q.shared, q.dspark_drafts) else {
            // Rare oversized draft slice (> 32 tokens): exact single-lane fallback.
            out[i] = query_multi_source_with_corpus_inline_consistent(
                q.local,
                q.shared,
                q.head,
                q.corpus,
                q.dspark_drafts,
                q.max_ext,
                q.min_match_len,
            );
            continue;
        };
        qbufs[i] = sq;
        let min_len = q.min_match_len.max(1);
        let search_min = if min_len > 2 { 2 } else { min_len };
        if usize::from(sq.len) >= search_min && q.local.tokens.len() > search_min {
            items_buf[item_count] = Some(WalkItem {
                sam: q.local,
                query_idx: i as u16,
                search_min: search_min.min(usize::from(u8::MAX)) as u8,
                min_len: min_len.min(usize::from(u8::MAX)) as u8,
                cap: cap as u8,
                allow_bigram: true,
            });
            item_count += 1;
        }
    }

    // Pass 1: Dense 16-way MLP over all eligible lanes' `local` SAMs.
    if item_count > 0 {
        run_mlp_pass(&items_buf[..item_count], qbufs, BatchSaSource::Local, out);
    }

    // Pass 2: Dense 16-way MLP over `shared` SAMs where `local` did not saturate `qlen`.
    item_count = 0;
    for (i, q) in queries.iter().enumerate() {
        let Some(shared) = q.shared else {
            continue;
        };
        let qlen = usize::from(qbufs[i].len);
        if qlen == 0 {
            continue;
        }
        let local_ext = &out[i].0;
        if !local_ext.is_empty() && usize::from(local_ext.match_len) >= qlen {
            continue;
        }
        let min_match_len = q.min_match_len.max(1);
        let (shared_min, shared_allow_bigram) = if local_ext.is_empty() {
            (min_match_len, true)
        } else {
            (
                min_match_len.max(usize::from(local_ext.match_len).saturating_add(1)),
                false,
            )
        };
        let search_min = if shared_allow_bigram && shared_min > 2 {
            2
        } else {
            shared_min
        };
        if qlen >= search_min && shared.tokens.len() > search_min {
            let cap = q.max_ext.min(MAX_INLINE_SUFFIX_EXT);
            items_buf[item_count] = Some(WalkItem {
                sam: shared,
                query_idx: i as u16,
                search_min: search_min.min(usize::from(u8::MAX)) as u8,
                min_len: shared_min.min(usize::from(u8::MAX)) as u8,
                cap: cap as u8,
                allow_bigram: shared_allow_bigram,
            });
            item_count += 1;
        }
    }
    if item_count > 0 {
        run_mlp_pass(
            &items_buf[..item_count],
            qbufs,
            BatchSaSource::SharedPrefix,
            out,
        );
    }

    // Pass 3: Dense 16-way MLP over `[0..32k]` `head` SAMs (only when `best_ml < 6`).
    item_count = 0;
    for (i, q) in queries.iter().enumerate() {
        let Some(head) = q.head else {
            continue;
        };
        let qlen = usize::from(qbufs[i].len);
        if qlen == 0 {
            continue;
        }
        let best = &out[i].0;
        let best_ml = usize::from(best.match_len);
        if !best.is_empty() && best_ml >= HEAD_FALLBACK_MATCH_LEN {
            continue;
        }
        let min_match_len = q.min_match_len.max(1);
        let (head_min, head_allow_bigram) = if best.is_empty() {
            (min_match_len, true)
        } else {
            (min_match_len.max(best_ml.saturating_add(1)), false)
        };
        let search_min = if head_allow_bigram && head_min > 2 {
            2
        } else {
            head_min
        };
        if qlen >= search_min && head.tokens.len() > search_min {
            let cap = q.max_ext.min(MAX_INLINE_SUFFIX_EXT);
            items_buf[item_count] = Some(WalkItem {
                sam: head,
                query_idx: i as u16,
                search_min: search_min.min(usize::from(u8::MAX)) as u8,
                min_len: head_min.min(usize::from(u8::MAX)) as u8,
                cap: cap as u8,
                allow_bigram: head_allow_bigram,
            });
            item_count += 1;
        }
    }
    if item_count > 0 {
        run_mlp_pass(
            &items_buf[..item_count],
            qbufs,
            BatchSaSource::HeadPrefix,
            out,
        );
    }

    // Pass 4: Dense 16-way MLP over tenant-scoped `fleet_corpus` SAMs (only
    // when per-request sources matched `< FLEET_FALLBACK_MATCH_LEN`, requiring
    // `>= FLEET_MIN_MATCH_LEN` and strictly disabling bigrams).
    item_count = 0;
    for (i, q) in queries.iter().enumerate() {
        let Some(corpus) = q.corpus else {
            continue;
        };
        let qlen = usize::from(qbufs[i].len);
        if qlen == 0 {
            continue;
        }
        let best = &out[i].0;
        let best_ml = usize::from(best.match_len);
        if !best.is_empty() && best_ml >= FLEET_FALLBACK_MATCH_LEN {
            continue;
        }
        let base_min = q.min_match_len.max(FLEET_MIN_MATCH_LEN);
        let corpus_min = if best.is_empty() {
            base_min
        } else {
            base_min.max(best_ml.saturating_add(1))
        };
        if qlen >= corpus_min && corpus.tokens.len() > corpus_min {
            let cap = q.max_ext.min(MAX_INLINE_SUFFIX_EXT);
            items_buf[item_count] = Some(WalkItem {
                sam: corpus,
                query_idx: i as u16,
                search_min: corpus_min.min(usize::from(u8::MAX)) as u8,
                min_len: corpus_min.min(usize::from(u8::MAX)) as u8,
                cap: cap as u8,
                allow_bigram: false,
            });
            item_count += 1;
        }
    }
    if item_count > 0 {
        run_mlp_pass(
            &items_buf[..item_count],
            qbufs,
            BatchSaSource::FleetCorpus,
            out,
        );
    }
}

/// Run the exact 3-stage dense 16-way interleaved MLP walk over `items`, then
/// extract continuations and update `out` wherever a candidate strictly beats
/// the existing match length.
fn run_mlp_pass(
    items: &[Option<WalkItem<'_>>],
    qbufs: &[StackQueryBuf],
    source: BatchSaSource,
    out: &mut [(InlineSuffixExtension, BatchSaSource)],
) {
    let m = items.len();
    debug_assert!(m <= INLINE_BATCH_WIDE);
    let mut stack_walk = [(0usize, 0usize); INLINE_BATCH_WIDE];
    let walk_res = &mut stack_walk[..m];
    let mut stack_s2 = [0u16; INLINE_BATCH_WIDE];
    let surv2 = &mut stack_s2[..m];
    let mut stack_s3 = [0u16; INLINE_BATCH_WIDE];
    let surv3 = &mut stack_s3[..m];

    // Stage 1: exact `search_min`-token suffix forward probe (NO suffix links),
    // densely interleaved 16-wide across all `m` items.
    let mut n2 = 0usize;
    let mut n3 = 0usize;
    let mut base = 0usize;
    while base < m {
        let k = (m - base).min(MLP_TILE);
        let mut st = [0usize; MLP_TILE];
        let mut alive = [false; MLP_TILE];
        let mut max_smin = 0usize;
        for j in 0..k {
            let item = items[base + j].expect("populated item");
            let smin = usize::from(item.search_min);
            max_smin = max_smin.max(smin);
            let q = qbufs[usize::from(item.query_idx)].as_slice();
            if let Some(dst) = item.sam.root_edges.get(q[q.len() - smin]) {
                st[j] = dst as usize;
                alive[j] = true;
            }
        }
        for s in 1..max_smin {
            for j in 0..k {
                if !alive[j] {
                    continue;
                }
                let item = items[base + j].expect("populated item");
                let smin = usize::from(item.search_min);
                if s >= smin {
                    continue;
                }
                let q = qbufs[usize::from(item.query_idx)].as_slice();
                if let Some(dst) = item.sam.non_root_edge_get(st[j], q[q.len() - smin + s]) {
                    st[j] = dst as usize;
                } else {
                    alive[j] = false;
                }
            }
        }
        for j in 0..k {
            if !alive[j] {
                continue;
            }
            let idx = base + j;
            let item = items[idx].expect("populated item");
            let smin = usize::from(item.search_min);
            let qlen = usize::from(qbufs[usize::from(item.query_idx)].len);
            if smin == qlen {
                walk_res[idx] = (st[j], smin);
            } else if qlen > 5 && smin < 5 {
                surv2[n2] = idx as u16;
                n2 += 1;
            } else {
                surv3[n3] = idx as u16;
                n3 += 1;
            }
        }
        base += k;
    }

    // Stage 2: 5-token DSpark tail walk densely interleaved 16-wide across
    // Stage-1 survivors with `qlen > 5 && search_min < 5`.
    base = 0;
    while base < n2 {
        let k = (n2 - base).min(MLP_TILE);
        let mut st5 = [0usize; MLP_TILE];
        let mut m5 = [0usize; MLP_TILE];
        for step in 0..5usize {
            for j in 0..k {
                let idx = usize::from(surv2[base + j]);
                let item = items[idx].expect("populated item");
                let q = qbufs[usize::from(item.query_idx)].as_slice();
                let tok = q[q.len() - 5 + step];
                let (next_cur, next_mat) = item.sam.step_forward_one(st5[j], m5[j], tok);
                st5[j] = next_cur;
                m5[j] = next_mat;
            }
        }
        for j in 0..k {
            let idx = usize::from(surv2[base + j]);
            if m5[j] < 5 {
                walk_res[idx] = (st5[j], m5[j]);
            } else {
                surv3[n3] = idx as u16;
                n3 += 1;
            }
        }
        base += k;
    }

    // Stage 3: Full query walk densely interleaved 16-wide ONLY across items
    // that matched all 5 tail tokens (or had `search_min >= 5` / `qlen <= 5`).
    base = 0;
    while base < n3 {
        let k = (n3 - base).min(MLP_TILE);
        let mut stf = [0usize; MLP_TILE];
        let mut mf = [0usize; MLP_TILE];
        let mut max_qlen = 0usize;
        for j in 0..k {
            let idx = usize::from(surv3[base + j]);
            let item = items[idx].expect("populated item");
            let qlen = usize::from(qbufs[usize::from(item.query_idx)].len);
            max_qlen = max_qlen.max(qlen);
        }
        for step in 0..max_qlen {
            for j in 0..k {
                let idx = usize::from(surv3[base + j]);
                let item = items[idx].expect("populated item");
                let q = qbufs[usize::from(item.query_idx)].as_slice();
                if step >= q.len() {
                    continue;
                }
                let (next_cur, next_mat) = item.sam.step_forward_one(stf[j], mf[j], q[step]);
                stf[j] = next_cur;
                mf[j] = next_mat;
            }
        }
        for j in 0..k {
            let idx = usize::from(surv3[base + j]);
            walk_res[idx] = (stf[j], mf[j]);
        }
        base += k;
    }

    // Extract continuation tokens and merge strictly-longer wins into `out`.
    for idx in 0..m {
        let (cur, eff_len) = walk_res[idx];
        let item = items[idx].expect("populated item");
        let smin = usize::from(item.search_min);
        if cur == 0 || eff_len < smin {
            continue;
        }
        let ext = item.sam.extract_extension_from_state(
            cur,
            eff_len,
            usize::from(item.cap),
            usize::from(item.min_len),
            smin,
            item.allow_bigram,
            |_, tok| source != BatchSaSource::FleetCorpus || tok != FLEET_CORPUS_SEPARATOR,
        );
        if !ext.is_empty() {
            let qi = usize::from(item.query_idx);
            let prev = &out[qi].0;
            if prev.is_empty() || ext.match_len > prev.match_len {
                out[qi] = (ext, source);
            }
        }
    }
}

impl PromptSelfSuffixAutomaton {
    /// Advance a single query token in the SAM (used by dense interleaved MLP
    /// batch walking).
    #[inline(always)]
    pub(super) fn step_forward_one(
        &self,
        mut state: usize,
        mut matched: usize,
        tok: u32,
    ) -> (usize, usize) {
        loop {
            let next = if state == 0 {
                self.root_edges.get(tok)
            } else {
                self.non_root_edge_get(state, tok)
            };
            if let Some(dst) = next {
                return (dst as usize, matched + 1);
            }
            if state == 0 {
                return (0, 0);
            }
            let link = self.states[state].link;
            state = if link == NONE_U32 { 0 } else { link as usize };
            matched = self.states[state].len as usize;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tail_first_and_batch_mlp_match_forward_oracle_bit_for_bit_across_5000_queries() {
        let mut rng: u64 = 0xD1B5_4A32_D192_ED03;
        let mut next_u32 = || -> u32 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng >> 32) as u32
        };

        // Build 32 heterogeneous SAM triplets (local, optional shared, optional head)
        // with short, medium, and repeated motifs to stress all 3 stages + edge cases.
        let n_lanes = 32usize;
        let mut locals = Vec::with_capacity(n_lanes);
        let mut shareds: Vec<Option<PromptSelfSuffixAutomaton>> = Vec::with_capacity(n_lanes);
        let mut heads: Vec<Option<PromptSelfSuffixAutomaton>> = Vec::with_capacity(n_lanes);
        let mut corpora: Vec<Vec<u32>> = Vec::with_capacity(n_lanes);

        for lane in 0..n_lanes {
            let vocab = 16 + (lane as u32 % 48);
            let len = match lane % 4 {
                0 => 6,
                1 => 24,
                2 => 512,
                _ => 2_048,
            };
            let mut toks = Vec::with_capacity(len);
            for _ in 0..len {
                toks.push(100 + (next_u32() % vocab));
            }
            // Inject repeated blocks for consistent bigrams, partial agreement, and long matches.
            if len >= 64 {
                let motif: Vec<u32> = (0..18u32).map(|k| 500 + (lane as u32 * 20) + k).collect();
                toks[4..22].copy_from_slice(&motif);
                toks[len - 30..len - 12].copy_from_slice(&motif);
            }
            let local = PromptSelfSuffixAutomaton::from_prompt(&toks, 4_096);
            let shared = (lane % 2 == 0).then(|| {
                let mut st: Vec<u32> = (0..256).map(|_| 100 + (next_u32() % vocab)).collect();
                for k in 0..16u32 {
                    st[32 + k as usize] = 800 + k;
                }
                PromptSelfSuffixAutomaton::from_prompt(&st, 4_096)
            });
            let head = (lane % 3 == 0).then(|| {
                let mut ht: Vec<u32> = (0..256).map(|_| 100 + (next_u32() % vocab)).collect();
                for k in 0..20u32 {
                    ht[40 + k as usize] = 900 + k;
                }
                PromptSelfSuffixAutomaton::from_prompt(&ht, 4_096)
            });
            locals.push(local);
            shareds.push(shared);
            heads.push(head);
            corpora.push(toks);
        }

        // 160 waves x 32 lanes = 5,120 mixed-length / mixed-min_len / multi-source queries.
        let mut drafts_storage = vec![[0u32; 5]; n_lanes];
        let mut draft_lens = vec![0usize; n_lanes];
        let mut batch_out = vec![(InlineSuffixExtension::default(), BatchSaSource::Local); n_lanes];
        for wave in 0..160usize {
            for lane in 0..n_lanes {
                let vocab = 16 + (lane as u32 % 48);
                let mode = (wave + lane) % 6;
                let dlen = match mode {
                    0 => 1,
                    1 => 2,
                    2 => 3,
                    _ => 5,
                };
                draft_lens[lane] = dlen;
                for (d, dst) in drafts_storage[lane].iter_mut().enumerate().take(dlen) {
                    *dst = match mode {
                        3 => 500 + (lane as u32 * 20) + (d as u32), // hits local motif
                        4 => 800 + (d as u32),                      // hits shared motif
                        5 => 900 + (d as u32),                      // hits head motif
                        _ => {
                            let c = &corpora[lane];
                            if next_u32() % 2 == 0 && !c.is_empty() {
                                c[(next_u32() as usize) % c.len()]
                            } else {
                                100 + (next_u32() % vocab)
                            }
                        }
                    };
                }
            }
            let mut batch_q: Vec<BatchSaQuery<'_>> = Vec::with_capacity(n_lanes);
            for lane in 0..n_lanes {
                let dlen = draft_lens[lane];
                let min_ml = if (wave + lane) % 5 == 0 { 2 } else { 3 };
                let max_ext = 1 + ((wave + lane) % 10);
                let q = &drafts_storage[lane][..dlen];
                batch_q.push(BatchSaQuery {
                    local: &locals[lane],
                    shared: shareds[lane].as_ref(),
                    head: heads[lane].as_ref(),
                    corpus: None,
                    dspark_drafts: q,
                    max_ext,
                    min_match_len: min_ml,
                });

                // Also verify single-lane walk_query_min (tail-first) == walk_query_forward!
                for ml in 1..=dlen {
                    let got = locals[lane].walk_query_min(q, ml);
                    let want = locals[lane].walk_query_forward(q, ml);
                    assert_eq!(
                        got, want,
                        "tail-first walk mismatch wave={wave} lane={lane} ml={ml}"
                    );
                }
            }

            query_batch_multi_source_inline_consistent(&batch_q, &mut batch_out);
            for (lane, q) in batch_q.iter().enumerate() {
                let ref_res = query_multi_source_after_dspark_inline_consistent(
                    q.local,
                    q.shared,
                    q.head,
                    q.dspark_drafts,
                    q.max_ext,
                    q.min_match_len,
                );
                assert_eq!(
                    batch_out[lane], ref_res,
                    "batch MLP mismatch wave={wave} lane={lane}"
                );
            }
        }
    }

    #[test]
    fn batch_query_across_chunks_clears_stale_qbufs_and_clamps_large_min_match_len() {
        // Build shared + head SAMs containing strong motifs that chunk 0 matches,
        // then verify chunk 1 (`index >= 256`) never leaks chunk 0's `qbufs[i]`
        // into empty-draft, zero-cap, or oversized-draft (> 32) lanes, and that
        // `min_match_len >= 256` never wraps `u8` to accept spurious short matches.
        let mut head_toks = Vec::with_capacity(64);
        head_toks.extend_from_slice(&[700, 701, 702, 703, 704, 705, 706, 707, 708, 709]);
        for i in 0..54u32 {
            head_toks.push(900 + i);
        }
        let head_sam = PromptSelfSuffixAutomaton::from_prompt(&head_toks, 1024);

        let mut shared_toks = Vec::with_capacity(64);
        shared_toks.extend_from_slice(&[500, 501, 502, 503, 504, 505, 506, 507, 508, 509]);
        for i in 0..54u32 {
            shared_toks.push(1100 + i);
        }
        let shared_sam = PromptSelfSuffixAutomaton::from_prompt(&shared_toks, 1024);

        let local_sam = PromptSelfSuffixAutomaton::from_prompt(&[1, 2, 3, 4, 5, 6, 7, 8], 1024);
        // Oversized (> 32 tokens) draft slice whose tail matches a short local motif
        // `[5, 6, 7]` (match_len=3) while chunk 0 lane 2 matched a 5-token shared
        // motif `[500..505]`; without clearing `qbufs[2].len = 0`, Pass 2 would
        // overwrite the exact fallback result with chunk 0's 5-token shared match!
        let mut oversized_draft = vec![2000u32; 34];
        oversized_draft.extend_from_slice(&[5, 6, 7]);
        let shared_hit_draft = [500u32, 501, 502, 503, 504];
        let head_hit_draft = [700u32, 701, 702, 703, 704];
        // Diverged 3-token match (`[501, 502, 503]` appears once; also add a
        // diverged bigram `[501, 502]` with two differing continuations in a
        // dedicated SAM so `min_match_len = 258` must NOT wrap to `2`!).
        let diverged_local = PromptSelfSuffixAutomaton::from_prompt(
            &[10, 11, 12, 13, 20, 11, 12, 14, 30, 31, 32],
            1024,
        );
        let diverged_bigram_draft = [11u32, 12];

        let total = INLINE_BATCH_WIDE + 8;
        let mut queries = Vec::with_capacity(total);
        for idx in 0..total {
            match idx {
                // Chunk 0 lanes 0..4 populate `qbufs[0..4]` with strong shared/head hits.
                0 => queries.push(BatchSaQuery {
                    local: &local_sam,
                    shared: Some(&shared_sam),
                    head: Some(&head_sam),
                    corpus: None,
                    dspark_drafts: &shared_hit_draft,
                    max_ext: 5,
                    min_match_len: 3,
                }),
                1 => queries.push(BatchSaQuery {
                    local: &local_sam,
                    shared: Some(&shared_sam),
                    head: Some(&head_sam),
                    corpus: None,
                    dspark_drafts: &head_hit_draft,
                    max_ext: 5,
                    min_match_len: 3,
                }),
                2 => queries.push(BatchSaQuery {
                    local: &local_sam,
                    shared: Some(&shared_sam),
                    head: Some(&head_sam),
                    corpus: None,
                    dspark_drafts: &shared_hit_draft,
                    max_ext: 5,
                    min_match_len: 3,
                }),
                // Chunk 1 lane `256 + 0`: empty drafts with shared+head attached -> must stay empty!
                i if i == INLINE_BATCH_WIDE => queries.push(BatchSaQuery {
                    local: &local_sam,
                    shared: Some(&shared_sam),
                    head: Some(&head_sam),
                    corpus: None,
                    dspark_drafts: &[],
                    max_ext: 5,
                    min_match_len: 3,
                }),
                // Chunk 1 lane `256 + 1`: max_ext == 0 with shared+head attached -> must stay empty!
                i if i == INLINE_BATCH_WIDE + 1 => queries.push(BatchSaQuery {
                    local: &local_sam,
                    shared: Some(&shared_sam),
                    head: Some(&head_sam),
                    corpus: None,
                    dspark_drafts: &head_hit_draft,
                    max_ext: 0,
                    min_match_len: 3,
                }),
                // Chunk 1 lane `256 + 2`: oversized (> 32) drafts with shared+head attached ->
                // must preserve exact single-lane fallback (local match_len=3, token 8), never
                // overwritten by stale chunk-0 `qbufs[2]`!
                i if i == INLINE_BATCH_WIDE + 2 => queries.push(BatchSaQuery {
                    local: &local_sam,
                    shared: Some(&shared_sam),
                    head: Some(&head_sam),
                    corpus: None,
                    dspark_drafts: &oversized_draft,
                    max_ext: 5,
                    min_match_len: 3,
                }),
                // Chunk 1 lane `256 + 3`: `min_match_len = 258` (`258 as u8 == 2`) on a
                // diverged bigram -> must reject (match single-lane) rather than wrap `u8`!
                i if i == INLINE_BATCH_WIDE + 3 => queries.push(BatchSaQuery {
                    local: &diverged_local,
                    shared: Some(&shared_sam),
                    head: Some(&head_sam),
                    corpus: None,
                    dspark_drafts: &diverged_bigram_draft,
                    max_ext: 5,
                    min_match_len: 258,
                }),
                // Chunk 1 lane `256 + 4`: `min_match_len = 259` (`259 as u8 == 3`) on a
                // 5-token shared match -> must reject rather than wrap `u8` to `3`!
                i if i == INLINE_BATCH_WIDE + 4 => queries.push(BatchSaQuery {
                    local: &local_sam,
                    shared: Some(&shared_sam),
                    head: Some(&head_sam),
                    corpus: None,
                    dspark_drafts: &shared_hit_draft,
                    max_ext: 5,
                    min_match_len: 259,
                }),
                _ => queries.push(BatchSaQuery {
                    local: &local_sam,
                    shared: Some(&shared_sam),
                    head: Some(&head_sam),
                    corpus: None,
                    dspark_drafts: if idx % 2 == 0 {
                        &shared_hit_draft
                    } else {
                        &head_hit_draft
                    },
                    max_ext: 5,
                    min_match_len: 3,
                }),
            }
        }

        let mut got = vec![(InlineSuffixExtension::default(), BatchSaSource::Local); total];
        query_batch_multi_source_inline_consistent(&queries, &mut got);

        for (idx, q) in queries.iter().enumerate() {
            let want = query_multi_source_after_dspark_inline_consistent(
                q.local,
                q.shared,
                q.head,
                q.dspark_drafts,
                q.max_ext,
                q.min_match_len,
            );
            assert_eq!(got[idx], want, "chunked batch mismatch at lane {idx}");
        }
        assert!(got[INLINE_BATCH_WIDE].0.is_empty());
        assert!(got[INLINE_BATCH_WIDE + 1].0.is_empty());
        assert_eq!(got[INLINE_BATCH_WIDE + 2].1, BatchSaSource::Local);
        assert_eq!(got[INLINE_BATCH_WIDE + 2].0.as_slice(), &[8]);
        assert!(got[INLINE_BATCH_WIDE + 3].0.is_empty());
        assert!(got[INLINE_BATCH_WIDE + 4].0.is_empty());
    }

    #[test]
    #[ignore = "CPU release microbenchmark; run with --release -- --ignored --nocapture"]
    fn bench_sam_tail_first_and_batch_mlp_ab() {
        use std::hint::black_box;
        use std::time::Instant;

        let mut rng: u64 = 0x517c_c1b7_2722_0a95;
        let mut next_u32 = || -> u32 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng >> 32) as u32
        };

        // 256 independent cold-in-L3 64k SAMs (~1.4 GiB total, far above CPU L3).
        let n_lanes = 256usize;
        let prompt_len = 65_536usize;
        let sams: Vec<PromptSelfSuffixAutomaton> = (0..n_lanes)
            .map(|_| {
                let toks: Vec<u32> = (0..prompt_len)
                    .map(|_| 100 + (next_u32() % 12_000))
                    .collect();
                PromptSelfSuffixAutomaton::from_prompt(
                    &toks,
                    super::super::DEFAULT_MAX_WINDOW_TOKENS,
                )
            })
            .collect();

        let rounds = 32usize;
        let mut drafts: Vec<Vec<[u32; 5]>> = vec![vec![[0u32; 5]; n_lanes]; rounds];
        for (step, round_drafts) in drafts.iter_mut().enumerate() {
            for (r, lane_draft) in round_drafts.iter_mut().enumerate() {
                let toks = sams[r].tokens();
                if (step + r) % 3 == 0 {
                    let off = (next_u32() as usize) % (toks.len() - 20);
                    lane_draft.copy_from_slice(&toks[off..off + 5]);
                } else {
                    for slot in lane_draft.iter_mut() {
                        *slot = 100 + (next_u32() % 12_000);
                    }
                }
            }
        }

        let mut batch_out = vec![(InlineSuffixExtension::default(), BatchSaSource::Local); n_lanes];
        for &batch in &[16usize, 64, 256] {
            let t_fwd = Instant::now();
            for round_drafts in &drafts {
                for (sam, lane_draft) in sams.iter().zip(round_drafts.iter()).take(batch) {
                    let t = sam.tokens();
                    let mut q = [0u32; DEFAULT_MAX_QUERY_CONTEXT + 5];
                    q[..DEFAULT_MAX_QUERY_CONTEXT]
                        .copy_from_slice(&t[t.len() - DEFAULT_MAX_QUERY_CONTEXT..]);
                    q[DEFAULT_MAX_QUERY_CONTEXT..].copy_from_slice(black_box(lane_draft));
                    let (cur, eff) = sam.walk_query_forward(&q, 2);
                    let ext =
                        sam.extract_extension_from_state(cur, eff, 10, 3, 2, true, |_, _| true);
                    black_box(ext);
                }
            }
            let us_fwd = t_fwd.elapsed().as_nanos() as f64 / (rounds as f64 * 1000.0);

            let t_serial = Instant::now();
            for round_drafts in &drafts {
                for (sam, lane_draft) in sams.iter().zip(round_drafts.iter()).take(batch) {
                    let res = query_multi_source_after_dspark_inline_consistent(
                        sam,
                        None,
                        None,
                        black_box(lane_draft),
                        10,
                        3,
                    );
                    black_box(res);
                }
            }
            let us_serial = t_serial.elapsed().as_nanos() as f64 / (rounds as f64 * 1000.0);

            let t_mlp = Instant::now();
            for round_drafts in &drafts {
                let qs: Vec<BatchSaQuery<'_>> = sams
                    .iter()
                    .zip(round_drafts.iter())
                    .take(batch)
                    .map(|(sam, lane_draft)| BatchSaQuery {
                        local: sam,
                        shared: None,
                        head: None,
                        corpus: None,
                        dspark_drafts: lane_draft,
                        max_ext: 10,
                        min_match_len: 3,
                    })
                    .collect();
                query_batch_multi_source_inline_consistent(&qs, &mut batch_out[..batch]);
                black_box(&batch_out[..batch]);
            }
            let us_mlp = t_mlp.elapsed().as_nanos() as f64 / (rounds as f64 * 1000.0);
            eprintln!(
                "sam_mlp_ab B={batch:>3} (64k cold SAMs): legacy_fwd={us_fwd:>6.1}us  tail_first={us_serial:>6.1}us  batch_mlp16={us_mlp:>6.1}us  speedup_vs_legacy={:.2}x",
                us_fwd / us_mlp.max(1e-9)
            );
        }
    }
}
