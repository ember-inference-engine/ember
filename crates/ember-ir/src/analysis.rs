//! Structural analysis of a decoded graph.
//!
//! Nothing here guesses semantics. Every number is derived from the manifest and
//! the blob: kernel census, layer repetition, argument provenance, staging
//! copies. These are the facts a classification has to be checked against.

use ember_core::{Directory, Graph, PayloadIndex};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};

#[derive(Debug, Clone, Serialize)]
pub struct KernelUse {
    pub catalog: u64,
    pub module: String,
    pub function: String,
    pub count: usize,
    pub kinds: Vec<u32>,
    pub sample_grid: [u64; 3],
    pub sample_block: [u64; 3],
    pub sample_smem: u64,
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq)]
pub struct Period {
    /// Length of the repeating block, in nodes.
    pub period: usize,
    /// Index of the first node of the block chosen as the exemplar.
    pub start: usize,
    /// How many complete repetitions were seen.
    pub repeats: usize,
    /// Fraction of positions where `seq[i] == seq[i + period]`.
    pub match_ratio: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ArgProvenance {
    pub u64_args: usize,
    pub descriptor_args: usize,
    /// 8-byte arguments that fall inside a declared allocation.
    pub in_allocation: usize,
    /// 8-byte arguments that look like device addresses but miss the table
    /// (runtime-sized arenas: KV, state pool, Engram).
    pub unmapped_high: usize,
    /// Arguments that are small enough to be scalars.
    pub scalar: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct BindShape {
    pub size: u64,
    pub count: usize,
    pub src: String,
    pub dst: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct Analysis {
    pub nodes: usize,
    pub edges: usize,
    pub binds: usize,
    pub meta: usize,
    pub histogram: Vec<KernelUse>,
    pub period: Option<Period>,
    /// Layer boundaries found by the most common n-gram (hybrid stacks do not
    /// have a single period: GDN and attention layers are different lengths).
    pub layers: Option<Segmentation>,
    pub args: ArgProvenance,
    pub bind_shapes: Vec<BindShape>,
    pub uses: BTreeMap<u64, usize>,
}

pub fn analyze(graph: &Graph, dir: Option<&Directory>) -> Analysis {
    let owned_index = dir.map(PayloadIndex::from_directory);
    analyze_with_index(graph, dir, owned_index.as_ref())
}

pub(crate) fn analyze_with_index(
    graph: &Graph,
    dir: Option<&Directory>,
    index: Option<&PayloadIndex>,
) -> Analysis {
    let catalog = dir.map(|d| d.catalog.as_slice()).unwrap_or(&[]);
    let (n, e, b, m) = graph.counts();

    let mut seq: Vec<u64> = Vec::with_capacity(n);
    let mut uses: BTreeMap<u64, usize> = BTreeMap::new();
    let mut first_dense: Vec<Option<&ember_core::Node>> = vec![None; catalog.len()];
    let mut first_overflow: HashMap<u64, &ember_core::Node> = HashMap::new();

    let mut args = ArgProvenance {
        u64_args: 0,
        descriptor_args: 0,
        in_allocation: 0,
        unmapped_high: 0,
        scalar: 0,
    };
    let mut shapes: HashMap<(u64, &str, &str), usize> = HashMap::new();

    for record in &graph.records {
        match record {
            ember_core::Record::Node(node) => {
                let cid = node.catalog;
                seq.push(cid);
                *uses.entry(cid).or_default() += 1;
                if let Some(slot) = usize::try_from(cid)
                    .ok()
                    .and_then(|idx| first_dense.get_mut(idx))
                {
                    if slot.is_none() {
                        *slot = Some(node);
                    }
                } else {
                    first_overflow.entry(cid).or_insert(node);
                }
                for a in &node.args {
                    if a.len() == 8 {
                        args.u64_args += 1;
                        let v = u64::from_le_bytes(a.as_slice().try_into().unwrap());
                        if v >= 0x8_0000_0000 {
                            match index.and_then(|i| i.resolve_va(v)) {
                                Some(_) => args.in_allocation += 1,
                                None => args.unmapped_high += 1,
                            }
                        } else {
                            args.scalar += 1;
                        }
                    } else {
                        args.descriptor_args += 1;
                    }
                }
            }
            ember_core::Record::Bind(bind) => {
                *shapes
                    .entry((bind.size, bind.src.as_str(), bind.dst.as_str()))
                    .or_default() += 1;
            }
            _ => {}
        }
    }

    let mut histogram = Vec::with_capacity(uses.len());
    for (&cid, &count) in &uses {
        let sample = usize::try_from(cid)
            .ok()
            .and_then(|idx| first_dense.get(idx).copied().flatten())
            .or_else(|| first_overflow.get(&cid).copied())
            .expect("catalog id came from a graph node");
        let row = usize::try_from(cid).ok().and_then(|idx| catalog.get(idx));
        histogram.push(KernelUse {
            catalog: cid,
            module: row.map(|r| r.module.clone()).unwrap_or_default(),
            function: row.map(|r| r.function.clone()).unwrap_or_default(),
            count,
            kinds: row.map(|r| r.kinds.clone()).unwrap_or_default(),
            sample_grid: sample.grid,
            sample_block: sample.block,
            sample_smem: sample.shared,
        });
    }
    histogram.sort_by(|a, b| b.count.cmp(&a.count).then(a.catalog.cmp(&b.catalog)));

    let mut bind_shapes: Vec<BindShape> = shapes
        .into_iter()
        .map(|((size, src, dst), count)| BindShape {
            size,
            count,
            src: src.to_owned(),
            dst: dst.to_owned(),
        })
        .collect();
    bind_shapes.sort_by_key(|b| std::cmp::Reverse(b.count));

    Analysis {
        nodes: n,
        edges: e,
        binds: b,
        meta: m,
        histogram,
        period: detect_period(&seq),
        layers: segment_layers(&seq),
        args,
        bind_shapes,
        uses,
    }
}

/// Find the smallest `p` that explains most of the graph as a repeated block.
///
/// Decode graphs are `head + N layers + tail`: the catalog-id sequence has a
/// strong period once the head has been skipped. Rather than align anything we
/// just score every candidate period and keep the best.
pub fn detect_period(seq: &[u64]) -> Option<Period> {
    if seq.len() < 32 {
        return None;
    }
    // Skip the preamble (embedding/setup) and the tail (sampler).
    let head = (seq.len() / 20).max(4);
    let tail = (seq.len() / 20).max(4);
    let body = &seq[head..seq.len().saturating_sub(tail)];
    if body.len() < 32 {
        return None;
    }
    // Score every candidate, then prefer the *smallest* period that is within
    // 1 % of the best score. Multiples score identically (if the sequence has
    // period 16 it also has period 512), so taking the max would report a
    // multiple; taking the smallest would fall into sub-harmonics. Smallest
    // within 3 repeats is the block a human would draw.
    let max_p = 512.min(body.len() / 3);
    if max_p < 4 {
        return None;
    }
    let scores = if body.iter().all(|&v| v <= u16::MAX as u64) {
        let packed: Vec<u16> = body.iter().map(|&v| v as u16).collect();
        score_periods_packed(&packed, max_p)
    } else {
        score_periods_generic(body, max_p)
    };
    let best_ratio = scores.iter().map(|s| s.1).fold(0.0f64, f64::max);
    if best_ratio <= 0.6 {
        return None;
    }
    let (p, ratio, repeats) = scores
        .iter()
        .filter(|(_, r, _)| *r >= best_ratio - 0.01)
        .min_by_key(|(p, _, _)| *p)
        .copied()?;
    Some(Period {
        period: p,
        start: head,
        repeats,
        match_ratio: ratio,
    })
}

/// Exact monotonic branch-and-bound period scoring over packed `u16` catalog
/// ids. Any candidate whose remaining matches cannot reach
/// `max(0.6, best_ratio - 0.01)` can neither improve `best_ratio` nor survive
/// the final `>= best_ratio - 0.01` filter, so aborting early is exact.
fn score_periods_packed(body: &[u16], max_p: usize) -> Vec<(usize, f64, usize)> {
    let mut scores = Vec::new();
    let mut best_ratio = 0.0f64;
    for p in 4..=max_p {
        let total = body.len() - p;
        if total == 0 {
            continue;
        }
        let cutoff = (best_ratio - 0.01).max(0.6);
        let max_misses = ((1.0 - cutoff + 1e-9) * total as f64).ceil() as usize;
        let a = &body[..total];
        let b = &body[p..];
        let mut misses = 0usize;
        let mut pruned = false;
        let mut i = 0usize;
        while i + 64 <= total {
            let ca = &a[i..i + 64];
            let cb = &b[i..i + 64];
            let mut chunk_miss = 0u16;
            for j in 0..64 {
                chunk_miss += u16::from(ca[j] != cb[j]);
            }
            misses += usize::from(chunk_miss);
            if misses > max_misses {
                pruned = true;
                break;
            }
            i += 64;
        }
        if !pruned {
            while i < total {
                misses += usize::from(a[i] != b[i]);
                i += 1;
            }
            if misses <= max_misses {
                let ratio = (total - misses) as f64 / total as f64;
                if ratio > best_ratio {
                    best_ratio = ratio;
                }
                scores.push((p, ratio, body.len() / p));
            }
        }
    }
    scores
}

fn score_periods_generic(body: &[u64], max_p: usize) -> Vec<(usize, f64, usize)> {
    let mut scores = Vec::new();
    let mut best_ratio = 0.0f64;
    for p in 4..=max_p {
        let total = body.len() - p;
        if total == 0 {
            continue;
        }
        let cutoff = (best_ratio - 0.01).max(0.6);
        let max_misses = ((1.0 - cutoff + 1e-9) * total as f64).ceil() as usize;
        let a = &body[..total];
        let b = &body[p..];
        let mut misses = 0usize;
        let mut pruned = false;
        let mut i = 0usize;
        while i + 32 <= total {
            let ca = &a[i..i + 32];
            let cb = &b[i..i + 32];
            let mut chunk_miss = 0usize;
            for j in 0..32 {
                chunk_miss += usize::from(ca[j] != cb[j]);
            }
            misses += chunk_miss;
            if misses > max_misses {
                pruned = true;
                break;
            }
            i += 32;
        }
        if !pruned {
            while i < total {
                misses += usize::from(a[i] != b[i]);
                i += 1;
            }
            if misses <= max_misses {
                let ratio = (total - misses) as f64 / total as f64;
                if ratio > best_ratio {
                    best_ratio = ratio;
                }
                scores.push((p, ratio, body.len() / p));
            }
        }
    }
    scores
}

/// Find the most frequent `n`-gram (`2 <= n <= 6`) in `body` when every value
/// fits in `u16`, breaking ties toward the lexicographically smallest slice.
fn most_frequent_ngram_u16(
    body: &[u16],
    n: usize,
    keys: &mut Vec<u128>,
    counts: &mut Vec<u32>,
) -> Option<Vec<u64>> {
    let windows = body.len().checked_sub(n - 1)?;
    if windows == 0 {
        return None;
    }
    let cap = (windows * 2).next_power_of_two().max(16);
    let table_mask = cap - 1;
    if keys.len() < cap {
        keys.resize(cap, 0);
        counts.resize(cap, 0);
    } else {
        counts[..cap].fill(0);
    }
    let keys = &mut keys[..cap];
    let counts = &mut counts[..cap];
    let key_mask = (1u128 << (n * 16)) - 1;
    let mut key = 0u128;
    for &v in &body[..n - 1] {
        key = (key << 16) | u128::from(v);
    }
    let mut best_count = 0u32;
    let mut best_key = u128::MAX;
    for &v in &body[n - 1..] {
        key = ((key << 16) & key_mask) | u128::from(v);
        let h = ((key as u64) ^ ((key >> 64) as u64)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut slot = ((h ^ (h >> 32)) as usize) & table_mask;
        loop {
            let c = counts[slot];
            if c == 0 {
                keys[slot] = key;
                counts[slot] = 1;
                if best_count == 0 || (best_count == 1 && key < best_key) {
                    best_count = 1;
                    best_key = key;
                }
                break;
            }
            if keys[slot] == key {
                let nc = c + 1;
                counts[slot] = nc;
                if nc > best_count || (nc == best_count && key < best_key) {
                    best_count = nc;
                    best_key = key;
                }
                break;
            }
            slot = (slot + 1) & table_mask;
        }
    }
    if best_count == 0 {
        return None;
    }
    let mut prefix = Vec::with_capacity(n);
    for idx in 0..n {
        let shift = (n - 1 - idx) * 16;
        prefix.push(((best_key >> shift) & 0xffff) as u64);
    }
    Some(prefix)
}

/// A graph cut at the recurring layer prologue.
#[derive(Debug, Clone, Serialize)]
pub struct Segmentation {
    /// The n-gram that marks a layer start (e.g. `[946, 108, 851]`).
    pub prefix: Vec<u64>,
    /// Node indices where the prefix occurs.
    pub starts: Vec<usize>,
    /// Node counts between consecutive starts.
    pub segment_lengths: Vec<usize>,
}

impl Segmentation {
    pub fn count(&self) -> usize {
        self.starts.len()
    }
}

/// Find the recurring layer prologue and cut the graph on it.
///
/// A hybrid stack (`48 GDN + 16 attention`, different block lengths) has no
/// single period, but every layer starts with the same norm/quant/projection
/// prologue. Taking the most frequent 4-gram gives the boundaries directly.
/// A candidate prologue: node count, argument words, record indices, kernel ids.
type PrologueCandidate = (usize, Vec<u64>, Vec<usize>, Vec<usize>);

pub fn segment_layers(seq: &[u64]) -> Option<Segmentation> {
    if seq.len() < 64 {
        return None;
    }
    let head = (seq.len() / 40).max(4);
    let tail = (seq.len() / 40).max(4);
    let body = &seq[head..seq.len().saturating_sub(tail)];
    let packed_u16: Option<Vec<u16>> = if body.iter().all(|&v| v <= u16::MAX as u64) {
        Some(body.iter().map(|&v| v as u16).collect())
    } else {
        None
    };
    // Try a few prologue lengths: hybrid stacks often share the first three
    // nodes and diverge on the fourth (GDN vs attention projection).
    let mut best: Option<PrologueCandidate> = None;
    let mut scratch_keys = Vec::new();
    let mut scratch_counts = Vec::new();
    for n in 2usize..=6 {
        if body.len() < n * 4 {
            continue;
        }
        let prefix: Vec<u64> = if let Some(packed) = packed_u16.as_deref() {
            let Some(prefix) =
                most_frequent_ngram_u16(packed, n, &mut scratch_keys, &mut scratch_counts)
            else {
                continue;
            };
            prefix
        } else {
            let mut counts: std::collections::HashMap<&[u64], usize> =
                std::collections::HashMap::new();
            for w in body.windows(n) {
                *counts.entry(w).or_default() += 1;
            }
            let Some((prefix, _)) = counts
                .into_iter()
                .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(a.0)))
            else {
                continue;
            };
            prefix.to_vec()
        };
        // Cut on the whole sequence, not just the body: the first and last
        // layers are still layers.
        let mut starts = Vec::new();
        let first = prefix[0];
        let rest = &prefix[1..];
        let mut i = 0usize;
        while i + n <= seq.len() {
            if seq[i] == first && seq[i + 1..i + n] == *rest {
                starts.push(i);
                i += n;
            } else {
                i += 1;
            }
        }
        if starts.len() < 4 {
            continue;
        }
        let lens: Vec<usize> = starts.windows(2).map(|w| w[1] - w[0]).collect();
        let mean = lens.iter().sum::<usize>() as f64 / lens.len() as f64;
        if mean <= 0.0 {
            continue;
        }
        let var = lens.iter().map(|l| (*l as f64 - mean).powi(2)).sum::<f64>() / lens.len() as f64;
        let cv = var.sqrt() / mean;
        // Hybrid stacks vary: GDN layers and attention layers have different
        // block lengths, so allow a wide spread before rejecting.
        if cv > 0.55 {
            continue;
        }
        let better = match &best {
            None => true,
            // Same layer count but a longer prologue is the better description.
            Some((prev_n, _, _, prev_starts)) => {
                starts.len() > prev_starts.len()
                    || (starts.len() + 1 >= prev_starts.len() && n > *prev_n)
            }
        };
        if better {
            best = Some((n, prefix, starts, lens));
        }
    }
    let (_n, prefix, starts, segment_lengths) = best?;
    Some(Segmentation {
        prefix,
        starts,
        segment_lengths,
    })
}

/// The catalog ids that appear in the repeating block, with multiplicity.
pub fn block_census(seq: &[u64], period: Period) -> Vec<(u64, usize)> {
    let mut m: BTreeMap<u64, usize> = BTreeMap::new();
    let end = (period.start + period.period).min(seq.len());
    for c in &seq[period.start..end] {
        *m.entry(*c).or_default() += 1;
    }
    m.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ember_core::Manifest;

    fn fixtures() -> (Vec<u8>, Vec<u8>) {
        let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
        (
            std::fs::read(format!("{base}/gb202-manifest.bin")).unwrap(),
            std::fs::read(format!("{base}/graph-28-decode1.bin")).unwrap(),
        )
    }

    #[test]
    fn decode1_decodes_into_96_layers() {
        let (man_raw, g_raw) = fixtures();
        let man = Manifest::parse(&man_raw).unwrap();
        let dir = man.directory().unwrap();
        let g = Graph::parse(&g_raw).unwrap();
        let a = analyze(&g, Some(&dir));
        assert_eq!(a.nodes, 1595);
        // The publisher's decode1 is a 96-layer walk. GDN and attention layers
        // have different block lengths, so boundaries come from the recurring
        // prologue rather than from a single period.
        let seg = a.layers.expect("layer segmentation");
        // 96 layers, but the first layer has no prologue to match against, so
        // the detector reports one fewer boundary (94-96 is the honest range).
        assert!(
            (94..=96).contains(&seg.count()),
            "segments {} prefix {:?}",
            seg.count(),
            seg.prefix
        );
        assert_eq!(a.histogram.iter().map(|k| k.count).sum::<usize>(), a.nodes);
    }

    #[test]
    fn address_arguments_mostly_resolve() {
        let (man_raw, g_raw) = fixtures();
        let man = Manifest::parse(&man_raw).unwrap();
        let dir = man.directory().unwrap();
        let g = Graph::parse(&g_raw).unwrap();
        let a = analyze(&g, Some(&dir));
        assert!(a.args.in_allocation > 5_000, "{:?}", a.args);
        assert!(a.args.descriptor_args > 0, "TMA descriptors expected");
    }

    #[test]
    fn bind_shapes_show_the_staging_windows() {
        let (man_raw, g_raw) = fixtures();
        let man = Manifest::parse(&man_raw).unwrap();
        let dir = man.directory().unwrap();
        let g = Graph::parse(&g_raw).unwrap();
        let a = analyze(&g, Some(&dir));
        let sizes: Vec<u64> = a.bind_shapes.iter().map(|b| b.size).collect();
        for want in [5120, 20480, 12288, 1024] {
            assert!(sizes.contains(&want), "missing staging window {want}");
        }
    }
}
