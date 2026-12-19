//! Paged decode attention (GQA), the shape Flare's `attention.paged` nodes use:
//! `[pages, page_size, kv_heads, head_dim]` K/V, a page table, and a visible
//! sequence length.
//!
//! The sibling's KDA work measured that decode attention must be split along the
//! key/value range (one CTA per head is latency-bound at 0.16 % DRAM). The
//! reference here is the plain single-pass form; it exists to check the split
//! kernel, not to be fast.

pub struct PagedKv<'a> {
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub pages: usize,
    pub page_size: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
}

impl<'a> PagedKv<'a> {
    fn offset(&self, page: usize, slot: usize, head: usize) -> usize {
        ((page * self.page_size + slot) * self.kv_heads + head) * self.head_dim
    }

    pub fn k_row(&self, page: usize, slot: usize, head: usize) -> &[f32] {
        let o = self.offset(page, slot, head);
        &self.k[o..o + self.head_dim]
    }
    pub fn v_row(&self, page: usize, slot: usize, head: usize) -> &[f32] {
        let o = self.offset(page, slot, head);
        &self.v[o..o + self.head_dim]
    }
}

/// `out[h] = softmax(q[h]·K^T / sqrt(D)) · V`, GQA (heads / kv_heads queries per
/// kv head), over `seq_len` visible tokens in page order.
pub fn decode_attention(
    q: &[f32],
    kv: &PagedKv<'_>,
    page_table: &[usize],
    seq_len: usize,
    scale: f32,
) -> Vec<f32> {
    let d = kv.head_dim;
    let heads = q.len() / d;
    let group = heads / kv.kv_heads;
    let mut out = vec![0.0f32; heads * d];
    if heads == 0 || d == 0 || seq_len == 0 {
        return out;
    }

    let work = heads.saturating_mul(seq_len).saturating_mul(d);
    let workers = if work >= 65_536 && heads >= 2 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(heads)
    } else {
        1
    };

    if workers <= 1 {
        let mut scores = Vec::new();
        decode_attention_heads(
            q,
            kv,
            page_table,
            seq_len,
            scale,
            group,
            0,
            &mut out,
            &mut scores,
        );
        return out;
    }

    // Keep each KV head's query group intact on one worker whenever there are
    // enough KV heads to keep every worker busy, maximizing K/V L1 reuse.
    let heads_per_worker = if kv.kv_heads >= workers && heads == kv.kv_heads * group {
        kv.kv_heads.div_ceil(workers) * group
    } else {
        heads.div_ceil(workers)
    };
    let chunk_floats = heads_per_worker * d;
    std::thread::scope(|scope| {
        for (worker_idx, out_chunk) in out.chunks_mut(chunk_floats).enumerate() {
            let head_lo = worker_idx * heads_per_worker;
            scope.spawn(move || {
                let mut scores = Vec::new();
                decode_attention_heads(
                    q,
                    kv,
                    page_table,
                    seq_len,
                    scale,
                    group,
                    head_lo,
                    out_chunk,
                    &mut scores,
                );
            });
        }
    });
    out
}

#[allow(clippy::too_many_arguments)]
fn decode_attention_heads(
    q: &[f32],
    kv: &PagedKv<'_>,
    page_table: &[usize],
    seq_len: usize,
    scale: f32,
    group: usize,
    head_lo: usize,
    out_chunk: &mut [f32],
    scores: &mut Vec<f32>,
) {
    let d = kv.head_dim;
    let head_count = out_chunk.len() / d;
    let head_hi = head_lo + head_count;
    let kv_stride = kv.kv_heads * d;
    let page_elems = kv.page_size * kv_stride;

    let mut h = head_lo;
    while h < head_hi {
        let kvh = h / group;
        let run_end = ((kvh + 1) * group).min(head_hi);
        let g_len = run_end - h;
        let kvh_off = kvh * d;

        scores.resize(g_len * seq_len, 0.0f32);
        let mut mx = vec![f32::NEG_INFINITY; g_len];
        let mut denom = vec![0.0f32; g_len];

        // Pass 1: page-wise Q·K^T across all query heads sharing `kvh` so each
        // K row is loaded once per group with zero `/` or `%` divisions.
        let mut t = 0usize;
        let mut page_idx = 0usize;
        while t < seq_len {
            let slots = (seq_len - t).min(kv.page_size);
            let page = page_table[page_idx];
            let mut base = page * page_elems + kvh_off;
            for _ in 0..slots {
                let k = &kv.k[base..base + d];
                for g in 0..g_len {
                    let qh = &q[(h + g) * d..(h + g + 1) * d];
                    let s: f32 = qh.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * scale;
                    mx[g] = mx[g].max(s);
                    scores[g * seq_len + t] = s;
                }
                base += kv_stride;
                t += 1;
            }
            page_idx += 1;
        }

        // Pass 2: softmax exponentiation and denominator per query head.
        for g in 0..g_len {
            let m = mx[g];
            let mut dn = 0.0f32;
            for s in &mut scores[g * seq_len..(g + 1) * seq_len] {
                *s = (*s - m).exp();
                dn += *s;
            }
            denom[g] = dn;
        }

        // Pass 3: page-wise weighted V accumulation preserving exact `w / denom`
        // and left-to-right IEEE-754 summation order.
        let out_base = (h - head_lo) * d;
        let mut t = 0usize;
        let mut page_idx = 0usize;
        while t < seq_len {
            let slots = (seq_len - t).min(kv.page_size);
            let page = page_table[page_idx];
            let mut base = page * page_elems + kvh_off;
            for _ in 0..slots {
                let v = &kv.v[base..base + d];
                for g in 0..g_len {
                    let w = scores[g * seq_len + t];
                    if w == 0.0 {
                        continue;
                    }
                    let n = w / denom[g];
                    let o = &mut out_chunk[out_base + g * d..out_base + (g + 1) * d];
                    for (oi, &vi) in o.iter_mut().zip(v) {
                        *oi += n * vi;
                    }
                }
                base += kv_stride;
                t += 1;
            }
            page_idx += 1;
        }

        h = run_end;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_token_returns_the_value() {
        let d = 4;
        let k = vec![1.0f32; d];
        let v: Vec<f32> = (0..d).map(|i| i as f32).collect();
        let kv = PagedKv {
            k: &k,
            v: &v,
            pages: 1,
            page_size: 8,
            kv_heads: 1,
            head_dim: d,
        };
        let q = vec![0.5f32; d];
        let out = decode_attention(&q, &kv, &[0], 1, 1.0 / (d as f32).sqrt());
        assert_eq!(out, v);
    }

    #[test]
    fn paging_order_is_honoured() {
        // Two pages of 2 slots; the page table swaps them. Attention over both
        // tokens must match a contiguous cache holding the same rows.
        let d = 2;
        let page_size = 2;
        // page 0 holds tokens 2,3; page 1 holds tokens 0,1
        let mut k = vec![0.0f32; 2 * page_size * d];
        let mut v = vec![0.0f32; 2 * page_size * d];
        let rows_k = [[1.0f32, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 0.0]];
        let rows_v = [[10.0f32, 0.0], [20.0, 0.0], [30.0, 0.0], [40.0, 0.0]];
        // logical tokens 0,1 -> page 1 slots 0,1 ; tokens 2,3 -> page 0
        for t in 0..4 {
            let page = if t < 2 { 1 } else { 0 };
            let slot = t % 2;
            let o = (page * page_size + slot) * d;
            k[o..o + d].copy_from_slice(&rows_k[t]);
            v[o..o + d].copy_from_slice(&rows_v[t]);
        }
        let kv = PagedKv {
            k: &k,
            v: &v,
            pages: 2,
            page_size,
            kv_heads: 1,
            head_dim: d,
        };
        let q = vec![1.0f32, 0.0];
        let out = decode_attention(&q, &kv, &[1, 0], 4, 1.0);
        assert!(
            out[0] > 20.0 && out[0] < 40.0,
            "weighted mean of 0..40: {}",
            out[0]
        );
    }

    const TOY_PAGE: usize = 16;
    const TOY_DIM: usize = 2;
    const TOY_VOCAB: u32 = 4_096;

    fn toy_row(token: u32, position: usize) -> ([f32; TOY_DIM], [f32; TOY_DIM]) {
        let x = token as f32 * 0.001_7 + position as f32 * 0.000_13;
        (
            [x.sin(), x.cos()],
            [(x * 0.5 + 0.25).sin(), (x * 0.5 + 0.25).cos()],
        )
    }

    /// A deterministic greedy "sampler" over a paged attention output. The exact
    /// function is irrelevant to the equivalence: both layouts run the same one.
    fn toy_next_token(out: &[f32]) -> u32 {
        let a = (out[0] * 10_000.0).round() as i64;
        let b = (out[1] * 10_000.0).round() as i64;
        (a.wrapping_mul(31)
            .wrapping_add(b)
            .rem_euclid(TOY_VOCAB as i64)) as u32
    }

    fn write_row(page_table: &[usize], k: &mut [f32], v: &mut [f32], position: usize, token: u32) {
        let page = page_table[position / TOY_PAGE];
        let slot = position % TOY_PAGE;
        let offset = (page * TOY_PAGE + slot) * TOY_DIM;
        let (kr, vr) = toy_row(token, position);
        k[offset..offset + TOY_DIM].copy_from_slice(&kr);
        v[offset..offset + TOY_DIM].copy_from_slice(&vr);
    }

    /// Run a toy autoregressive decode and return the generated token ids.
    /// `pooled` selects a fragmented `PagePool` lease instead of pages `0..n`.
    fn toy_generate(prompt_len: usize, pooled: bool) -> Vec<u32> {
        let steps = 6usize;
        let pages = (prompt_len + steps).div_ceil(TOY_PAGE);
        let mut pool_state: Option<(
            ember_core::PagePool,
            ember_core::PageLease,
            Vec<ember_core::PageLease>,
        )> = None;
        let page_table: Vec<usize> = if pooled {
            // Allocate every page as a one-page lease, free the odd ids, then
            // lease the request's pages. The pool's first-fit gives exactly the
            // odd ids: a non-contiguous table over the same physical storage.
            let pool = ember_core::PagePool::new(pages * 2);
            let mut held = Vec::new();
            for _ in 0..pages * 2 {
                held.push(pool.lease(1).expect("single page"));
            }
            let mut even = Vec::new();
            for (i, mut lease) in held.into_iter().enumerate() {
                if i % 2 == 1 {
                    lease.free().expect("free odd page");
                } else {
                    even.push(lease);
                }
            }
            let lease = pool.lease(pages).expect("the odd ids are free");
            let table: Vec<usize> = lease.pages().iter().map(|p| *p as usize).collect();
            assert!(
                table.windows(2).any(|w| w[1] != w[0] + 1),
                "the pooled table must be non-contiguous"
            );
            pool_state = Some((pool, lease, even));
            table
        } else {
            (0..pages).collect()
        };
        // A pool lease may name an id above the request's logical page count
        // (the test deliberately fragments the low ids), so the storage is
        // dimensioned by physical capacity, exactly like the mapped planes.
        let physical_pages = if pooled { pages * 2 } else { pages };
        let mut k = vec![0.0f32; physical_pages * TOY_PAGE * TOY_DIM];
        let mut v = vec![0.0f32; physical_pages * TOY_PAGE * TOY_DIM];

        let mut tokens: Vec<u32> = (0..prompt_len)
            .map(|t| ((t * 37 + 11) % TOY_VOCAB as usize) as u32)
            .collect();
        for (t, &token) in tokens.iter().enumerate() {
            write_row(&page_table, &mut k, &mut v, t, token);
        }
        let mut generated = Vec::with_capacity(steps);
        for _ in 0..steps {
            let last = *tokens.last().expect("a prompt token");
            let x = last as f32 * 0.001_7 + (tokens.len() - 1) as f32 * 0.000_13;
            let q = [x.cos(), -(x.sin())];
            let out = {
                let kv = PagedKv {
                    k: &k,
                    v: &v,
                    pages: physical_pages,
                    page_size: TOY_PAGE,
                    kv_heads: 1,
                    head_dim: TOY_DIM,
                };
                decode_attention(&q, &kv, &page_table, tokens.len(), 1.0)
            };
            let next = toy_next_token(&out);
            let position = tokens.len();
            write_row(&page_table, &mut k, &mut v, position, next);
            tokens.push(next);
            generated.push(next);
        }
        if let Some((pool, lease, even)) = pool_state {
            drop(lease);
            drop(even);
            assert_eq!(pool.free_pages(), pool.capacity());
        }
        generated
    }

    /// Token-id equality under a paged allocator: the same prompt and sampler
    /// produce the same ids whether the KV rows live in contiguous pages 0..n
    /// (the current build's window) or in a fragmented lease from a fixed pool.
    /// The two ticket sizes are the 14-token and 4,096-token prompts.
    #[test]
    fn pooled_pages_generate_the_same_token_ids_as_contiguous_pages() {
        for prompt_len in [14usize, 4_096] {
            let contiguous = toy_generate(prompt_len, false);
            let pooled = toy_generate(prompt_len, true);
            assert_eq!(
                contiguous, pooled,
                "a pooled lease changed the generated token ids for a {prompt_len}-token prompt"
            );
            assert_eq!(contiguous.len(), 6);
        }
    }

    #[test]
    fn parallel_gqa_decode_attention_is_bit_exact_with_scalar_reference() {
        fn scalar_ref(
            q: &[f32],
            kv: &PagedKv<'_>,
            page_table: &[usize],
            seq_len: usize,
            scale: f32,
        ) -> Vec<f32> {
            let heads = q.len() / kv.head_dim;
            let group = heads / kv.kv_heads;
            let mut out = vec![0.0f32; heads * kv.head_dim];
            for h in 0..heads {
                let kvh = h / group;
                let qh = &q[h * kv.head_dim..(h + 1) * kv.head_dim];
                let mut scores = Vec::with_capacity(seq_len);
                let mut mx = f32::NEG_INFINITY;
                for t in 0..seq_len {
                    let page = page_table[t / kv.page_size];
                    let slot = t % kv.page_size;
                    let k = kv.k_row(page, slot, kvh);
                    let s: f32 = qh.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * scale;
                    mx = mx.max(s);
                    scores.push(s);
                }
                let mut denom = 0.0f32;
                for s in scores.iter_mut() {
                    *s = (*s - mx).exp();
                    denom += *s;
                }
                for (t, w) in scores.iter().enumerate() {
                    if *w == 0.0 {
                        continue;
                    }
                    let page = page_table[t / kv.page_size];
                    let slot = t % kv.page_size;
                    let v = kv.v_row(page, slot, kvh);
                    let n = w / denom;
                    let o = &mut out[h * kv.head_dim..(h + 1) * kv.head_dim];
                    for (oi, vi) in o.iter_mut().zip(v) {
                        *oi += n * vi;
                    }
                }
            }
            out
        }

        // Work = 8 * 300 * 32 = 76,800 >= 65,536 -> exercises parallel GQA path
        // plus partial last page (300 % 16 = 12) and non-contiguous pages.
        let (heads, kv_heads, d, page_size, seq_len) = (8usize, 2usize, 32usize, 16usize, 300usize);
        let pages = seq_len.div_ceil(page_size);
        let phys_pages = pages + 5;
        let page_table: Vec<usize> = (0..pages).map(|p| (p * 7 + 3) % phys_pages).collect();
        let q: Vec<f32> = (0..heads * d)
            .map(|i| ((i as f32) * 0.13 - 2.0).sin() * 0.5)
            .collect();
        let k: Vec<f32> = (0..phys_pages * page_size * kv_heads * d)
            .map(|i| ((i as f32) * 0.07 + 0.3).cos() * 0.4)
            .collect();
        let v: Vec<f32> = (0..phys_pages * page_size * kv_heads * d)
            .map(|i| ((i as f32) * 0.11 - 0.5).sin() * 0.6)
            .collect();
        let kv = PagedKv {
            k: &k,
            v: &v,
            pages: phys_pages,
            page_size,
            kv_heads,
            head_dim: d,
        };
        let scale = 1.0 / (d as f32).sqrt();
        let got = decode_attention(&q, &kv, &page_table, seq_len, scale);
        let want = scalar_ref(&q, &kv, &page_table, seq_len, scale);
        let got_bits: Vec<u32> = got.iter().map(|x| x.to_bits()).collect();
        let want_bits: Vec<u32> = want.iter().map(|x| x.to_bits()).collect();
        assert_eq!(got_bits, want_bits);
        assert_eq!(
            decode_attention(&q, &kv, &page_table, 0, scale),
            vec![0.0; heads * d]
        );
    }
}
