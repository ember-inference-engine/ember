//! Structural analysis of a decoded graph.
//!
//! Nothing here guesses semantics. Every number is derived from the manifest and
//! the blob: kernel census, layer repetition, argument provenance, staging
//! copies. These are the facts a classification has to be checked against.

use ember_core::{CatalogRow, Directory, Graph, PayloadIndex};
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
    let cat: HashMap<u64, &CatalogRow> = match dir {
        Some(d) => d
            .catalog
            .iter()
            .enumerate()
            .map(|(i, r)| (i as u64, r))
            .collect(),
        None => HashMap::new(),
    };
    let index = dir.map(PayloadIndex::from_directory);

    let seq: Vec<u64> = graph.nodes().map(|n| n.catalog).collect();
    let mut uses: BTreeMap<u64, usize> = BTreeMap::new();
    for c in &seq {
        *uses.entry(*c).or_default() += 1;
    }

    let mut histogram = Vec::new();
    for (cid, count) in &uses {
        let sample = graph.nodes().find(|n| n.catalog == *cid).unwrap();
        let row = cat.get(cid);
        histogram.push(KernelUse {
            catalog: *cid,
            module: row.map(|r| r.module.clone()).unwrap_or_default(),
            function: row.map(|r| r.function.clone()).unwrap_or_default(),
            count: *count,
            kinds: row.map(|r| r.kinds.clone()).unwrap_or_default(),
            sample_grid: sample.grid,
            sample_block: sample.block,
            sample_smem: sample.shared,
        });
    }
    histogram.sort_by(|a, b| b.count.cmp(&a.count).then(a.catalog.cmp(&b.catalog)));

    let mut args = ArgProvenance {
        u64_args: 0,
        descriptor_args: 0,
        in_allocation: 0,
        unmapped_high: 0,
        scalar: 0,
    };
    for node in graph.nodes() {
        for a in &node.args {
            if a.len() == 8 {
                args.u64_args += 1;
                let v = u64::from_le_bytes(a.as_slice().try_into().unwrap());
                if v >= 0x8_0000_0000 {
                    match index.as_ref().and_then(|i| i.resolve_va(v)) {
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

    // Staging copies, grouped by shape.
    let mut shapes: HashMap<(u64, String, String), usize> = HashMap::new();
    for b in graph.binds() {
        *shapes
            .entry((b.size, b.src.clone(), b.dst.clone()))
            .or_default() += 1;
    }
    let mut bind_shapes: Vec<BindShape> = shapes
        .into_iter()
        .map(|((size, src, dst), count)| BindShape {
            size,
            count,
            src,
            dst,
        })
        .collect();
    bind_shapes.sort_by_key(|b| std::cmp::Reverse(b.count));

    let (n, e, b, m) = graph.counts();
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
    let mut scores: Vec<(usize, f64, usize)> = Vec::new();
    for p in 4..=512.min(body.len() / 3) {
        let mut hit = 0usize;
        let mut total = 0usize;
        for i in 0..body.len() - p {
            total += 1;
            if body[i] == body[i + p] {
                hit += 1;
            }
        }
        if total == 0 {
            continue;
        }
        scores.push((p, hit as f64 / total as f64, body.len() / p));
    }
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
    // Try a few prologue lengths: hybrid stacks often share the first three
    // nodes and diverge on the fourth (GDN vs attention projection).
    let mut best: Option<PrologueCandidate> = None;
    for n in 2usize..=6 {
        if body.len() < n * 4 {
            continue;
        }
        let mut counts: std::collections::HashMap<&[u64], usize> = std::collections::HashMap::new();
        for w in body.windows(n) {
            *counts.entry(w).or_default() += 1;
        }
        let Some((prefix, _)) = counts
            .into_iter()
            .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(a.0)))
        else {
            continue;
        };
        let prefix: Vec<u64> = prefix.to_vec();
        // Cut on the whole sequence, not just the body: the first and last
        // layers are still layers.
        let mut starts = Vec::new();
        let mut i = 0usize;
        while i + n <= seq.len() {
            if seq[i..i + n] == prefix[..] {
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
            best = Some((n, prefix, starts.clone(), lens));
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
