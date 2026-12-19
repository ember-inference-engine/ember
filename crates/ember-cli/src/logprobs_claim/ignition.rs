//! The official runtime's full-vocabulary generation-logprob producer
//! (`ignition/components/logprobs.py`), as the publisher compiles it into
//! every dense sampling graph.
//!
//! Four Triton kernels run after the sampler, in this order:
//!
//! | kernel | pointer arguments | grid |
//! |---|---|---|
//! | `_statistics` | `Logits, Records, Frame, Requested, Slots, Epochs, Live, Stats` | `(batch, width, tiles)` |
//! | `_normalization` | `Records, Frame, Requested, Slots, Epochs, Live, Stats, Lse` | `(batch, width, 1)` |
//! | `_candidates` | `Logits, Records, Frame, Requested, Slots, Epochs, Live, Lse, Keys` | `(batch, width, tiles)` |
//! | `_finish` | `Logits, Records, Frame, Requested, Slots, Epochs, Live, Lse, Keys, Output, TokenIds, Counts` | `(batch, width, 1)` |
//!
//! Triton appends two scratch pointers to every launch, so the signed
//! signatures are 10, 10, 11 and 14 eight-byte arguments. Shapes, the
//! vocabulary and the table geometry are compiled constants, not arguments;
//! what the node arguments do carry is enough to prove the chain:
//!
//! * every kernel reads the plan's request state (`completion_records`,
//!   `frame_index`, `logprob_requested`, `row_slot_ids`, `row_generations`,
//!   `live_rows`), so a lane that did not ask is never written;
//! * one logits row feeds the scan, the candidates and the chosen value, and
//!   the scratch it reduces through (`Stats` → `Lse`, `Keys`) is chained;
//! * `_finish` writes the declared `completion_logprobs` table and reads the
//!   declared `logprob_token_ids`/`logprob_token_id_counts` selection;
//! * the scan launches one program per [`VOCAB_TILE`] ids, so grid z equal
//!   to `ceil(vocabulary / 1024)` proves the normaliser covers the whole
//!   signed vocabulary. A tensor-parallel shard scan (the speculative graphs'
//!   vocabulary-parallel family; z = 32 for one 32,320-id shard of 129,280)
//!   is refused here: its local sum is not a log-softmax.

use super::{checked_args, checked_u64, SurfaceError};
use ember_core::logprobs::LogprobGeometry;

/// `_VOCAB_TILE` in the producer: the ids one `_statistics`/`_candidates`
/// program scans.
const VOCAB_TILE: u64 = 1024;

const STATISTICS: &str = "_statistics";
const NORMALIZATION: &str = "_normalization";
const CANDIDATES: &str = "_candidates";
const FINISH: &str = "_finish";

const STATISTICS_WIDTHS: [usize; 10] = [8; 10];
const NORMALIZATION_WIDTHS: [usize; 10] = [8; 10];
const CANDIDATES_WIDTHS: [usize; 11] = [8; 11];
const FINISH_WIDTHS: [usize; 14] = [8; 14];

/// Whether the signed catalog carries this producer's four kernels.
pub(super) fn declared(catalog: &[ember_core::manifest::CatalogRow]) -> bool {
    [STATISTICS, NORMALIZATION, CANDIDATES, FINISH]
        .iter()
        .all(|function| catalog.iter().any(|row| row.function == *function))
}

/// The plan addresses the producer must name, resolved through the signed
/// plan exactly as the executor resolves them.
#[derive(Debug, Clone, Copy)]
pub(super) struct Vas {
    pub records: u64,
    pub frame: u64,
    pub requested: u64,
    pub slots: u64,
    pub generations: u64,
    pub live: u64,
    pub out: u64,
    pub token_ids: u64,
    pub token_counts: u64,
}

struct Found<'a> {
    index: usize,
    node: &'a ember_core::Node,
    catalog: &'a ember_core::manifest::CatalogRow,
}

/// Validate one decrypted sampling graph against the full-vocabulary producer.
///
/// The uniqueness rule is the flarepack proof's: the executor launches every
/// node in the record stream, so a second node of any of the four functions
/// is a refusal rather than an unvalidated launch that also writes the table.
pub(super) fn validate_graph(
    graph_name: &str,
    nodes: &[&ember_core::Node],
    catalogs: &[ember_core::manifest::CatalogRow],
    geometry: &LogprobGeometry,
    vocabulary: u32,
    vas: &Vas,
) -> Result<(), SurfaceError> {
    let indexed: Vec<(usize, &ember_core::Node)> = nodes.iter().copied().enumerate().collect();
    validate_indexed(graph_name, &indexed, catalogs, geometry, vocabulary, vas)
}

/// Validate a pre-filtered `(node_index, node)` slice against the
/// full-vocabulary producer. Callers must already have verified that every
/// omitted node in the graph names an in-range catalog row and is not one of
/// the four producer kernels.
pub(super) fn validate_indexed(
    graph_name: &str,
    indexed_nodes: &[(usize, &ember_core::Node)],
    catalogs: &[ember_core::manifest::CatalogRow],
    geometry: &LogprobGeometry,
    vocabulary: u32,
    vas: &Vas,
) -> Result<(), SurfaceError> {
    let mut found: [Option<Found<'_>>; 4] = [None, None, None, None];
    for &(index, node) in indexed_nodes {
        let catalog = catalogs.get(node.catalog as usize).ok_or_else(|| {
            SurfaceError::unproven(format!(
                "{graph_name} names catalog {} outside the signed catalog",
                node.catalog
            ))
        })?;
        let slot = match catalog.function.as_str() {
            STATISTICS => 0,
            NORMALIZATION => 1,
            CANDIDATES => 2,
            FINISH => 3,
            _ => continue,
        };
        if let Some(first) = found[slot].replace(Found {
            index,
            node,
            catalog,
        }) {
            return Err(SurfaceError::unproven(format!(
                "{graph_name} has more than one {} node (records {} and {index}); the \
                 executor runs every node and the producer contract carries exactly one, so \
                 the writer graph is not proven",
                catalog.function, first.index
            )));
        }
    }
    let [Some(statistics), Some(normalization), Some(candidates), Some(finish)] = found else {
        return Err(SurfaceError::unproven(format!(
            "{graph_name} has no complete _statistics/_normalization/_candidates/_finish \
             producer chain"
        )));
    };
    if !(statistics.index < normalization.index
        && normalization.index < candidates.index
        && candidates.index < finish.index)
    {
        return Err(SurfaceError::unproven(format!(
            "{graph_name} runs its producer chain out of order (records {}, {}, {}, {})",
            statistics.index, normalization.index, candidates.index, finish.index
        )));
    }

    let what = |function: &str| format!("{graph_name} {function}");
    let pointers = |found: &Found<'_>, widths: &[usize]| -> Result<Vec<u64>, SurfaceError> {
        let what = what(&found.catalog.function);
        let args = checked_args(found.node, found.catalog, widths, &what)?;
        (0..args.len())
            .map(|index| checked_u64(&args, index, &what))
            .collect()
    };
    let stat = pointers(&statistics, &STATISTICS_WIDTHS)?;
    let norm = pointers(&normalization, &NORMALIZATION_WIDTHS)?;
    let cand = pointers(&candidates, &CANDIDATES_WIDTHS)?;
    let fin = pointers(&finish, &FINISH_WIDTHS)?;

    // The six request-state pointers every kernel gates its lane on.
    let state = [
        (vas.records, "completion_records"),
        (vas.frame, "frame_index"),
        (vas.requested, "logprob_requested"),
        (vas.slots, "row_slot_ids"),
        (vas.generations, "row_generations"),
        (vas.live, "live_rows"),
    ];
    for (function, args, first) in [
        (STATISTICS, &stat, 1),
        (NORMALIZATION, &norm, 0),
        (CANDIDATES, &cand, 1),
        (FINISH, &fin, 1),
    ] {
        for (offset, (expected, name)) in state.iter().enumerate() {
            let arg = args[first + offset];
            if arg != *expected {
                return Err(SurfaceError::unproven(format!(
                    "{graph_name} {function} {name} VA {arg:#x} is not the declared {expected:#x}"
                )));
            }
        }
    }
    for (arg, expected, name) in [
        (fin[9], vas.out, "completion_logprobs"),
        (fin[10], vas.token_ids, "logprob_token_ids"),
        (fin[11], vas.token_counts, "logprob_token_id_counts"),
    ] {
        if arg != expected {
            return Err(SurfaceError::unproven(format!(
                "{graph_name} _finish {name} VA {arg:#x} is not the declared {expected:#x}"
            )));
        }
    }

    // One logits row and one chained scratch set: the chosen value and the
    // alternatives are normalised by the sum this graph's own scan produced.
    let (logits, stats, lse, keys) = (stat[0], stat[7], norm[7], cand[8]);
    if cand[0] != logits || fin[0] != logits {
        return Err(SurfaceError::unproven(format!(
            "{graph_name} producer kernels read different logits rows"
        )));
    }
    if norm[6] != stats {
        return Err(SurfaceError::unproven(format!(
            "{graph_name} _normalization does not reduce the _statistics output"
        )));
    }
    if cand[7] != lse || fin[7] != lse {
        return Err(SurfaceError::unproven(format!(
            "{graph_name} _candidates/_finish do not read the _normalization log-sum-exp"
        )));
    }
    if fin[8] != keys {
        return Err(SurfaceError::unproven(format!(
            "{graph_name} _finish does not merge the _candidates keys"
        )));
    }
    // The package's `Keys` reuses the `Stats` scratch: `_normalization` has
    // consumed it before `_candidates` writes. Every other pair is live at the
    // same time (a kernel reads one while another is written), so it must not
    // alias.
    if [logits, stats, lse, keys].contains(&0)
        || [stats, lse, keys].contains(&logits)
        || lse == stats
        || lse == keys
    {
        return Err(SurfaceError::unproven(format!(
            "{graph_name} producer logits/stats/lse/keys are null or aliased"
        )));
    }

    let [batch, width, tiles] = statistics.node.grid;
    let full_scan = u64::from(vocabulary).div_ceil(VOCAB_TILE);
    if candidates.node.grid != statistics.node.grid
        || normalization.node.grid != [batch, width, 1]
        || finish.node.grid != [batch, width, 1]
    {
        return Err(SurfaceError::unproven(format!(
            "{graph_name} producer grids {:?}/{:?}/{:?}/{:?} are not one (batch, width) launch",
            statistics.node.grid, normalization.node.grid, candidates.node.grid, finish.node.grid
        )));
    }
    if batch == 0
        || batch > geometry.lanes as u64
        || width == 0
        || width > geometry.positions as u64
    {
        return Err(SurfaceError::unproven(format!(
            "{graph_name} producer launches {batch} rows x {width} positions; the table holds \
             {} lanes x {} positions",
            geometry.lanes, geometry.positions
        )));
    }
    if tiles != full_scan {
        return Err(SurfaceError::unproven(format!(
            "{graph_name} producer scans {tiles} vocabulary tiles; the signed vocabulary \
             {vocabulary} needs {full_scan}, so its log-sum-exp is not over the whole vocabulary"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rank 0's `decode32` of the official `2f5e650a` package: plan addresses
    /// from its signed load plan, scratch addresses and grids from its
    /// decrypted `_statistics`/`_normalization`/`_candidates`/`_finish` nodes.
    const LOGITS: u64 = 0x0800_30c0_0000;
    const STATS: u64 = 0x0800_31bc_8000;
    const LSE: u64 = 0x0800_32b9_0000;
    const VOCABULARY: u32 = 129_280;

    fn vas() -> Vas {
        Vas {
            records: 0x0800_0878_1000,
            frame: 0x0800_0000_0200,
            requested: 0x0800_0878_4000,
            slots: 0x0800_0008_2200,
            generations: 0x0800_0008_2000,
            live: 0x0800_0008_2400,
            out: 0x0800_0009_2800,
            token_ids: 0x0800_0878_4200,
            token_counts: 0x0800_0878_8200,
        }
    }

    fn geometry() -> LogprobGeometry {
        LogprobGeometry {
            frames: 2,
            lanes: 32,
            positions: 8,
            fields: 258,
            top_k: 20,
            selection_ids: true,
        }
    }

    fn catalogs() -> Vec<ember_core::manifest::CatalogRow> {
        [
            (STATISTICS, 10),
            (NORMALIZATION, 10),
            (CANDIDATES, 11),
            (FINISH, 14),
        ]
        .into_iter()
        .map(|(function, args)| ember_core::manifest::CatalogRow {
            module: "m".into(),
            function: function.into(),
            kinds: vec![8; args],
            attrs: Vec::new(),
        })
        .collect()
    }

    fn node(catalog: u64, grid: [u64; 3], pointers: &[u64], scratch: usize) -> ember_core::Node {
        ember_core::Node {
            catalog,
            grid,
            block: [128, 1, 1],
            shared: 0,
            args: pointers
                .iter()
                .copied()
                .chain(std::iter::repeat_n(0, scratch))
                .map(|value| value.to_le_bytes().to_vec())
                .collect(),
            slots: Vec::new(),
        }
    }

    fn decode32() -> Vec<ember_core::Node> {
        let v = vas();
        let state = [
            v.records,
            v.frame,
            v.requested,
            v.slots,
            v.generations,
            v.live,
        ];
        let with = |head: &[u64], tail: &[u64]| -> Vec<u64> {
            head.iter()
                .chain(state.iter())
                .chain(tail.iter())
                .copied()
                .collect()
        };
        vec![
            node(0, [32, 1, 127], &with(&[LOGITS], &[STATS]), 2),
            node(1, [32, 1, 1], &with(&[], &[STATS, LSE]), 2),
            node(2, [32, 1, 127], &with(&[LOGITS], &[LSE, STATS]), 2),
            node(
                3,
                [32, 1, 1],
                &with(&[LOGITS], &[LSE, STATS, v.out, v.token_ids, v.token_counts]),
                2,
            ),
        ]
    }

    fn check(nodes: &[ember_core::Node]) -> Result<(), SurfaceError> {
        let refs: Vec<&ember_core::Node> = nodes.iter().collect();
        validate_graph(
            "decode32",
            &refs,
            &catalogs(),
            &geometry(),
            VOCABULARY,
            &vas(),
        )
    }

    fn refused(nodes: &[ember_core::Node], needle: &str) {
        let error = check(nodes).expect_err("the producer chain must be refused");
        assert_eq!(error.code, "logprobs_writer_unproven");
        assert!(error.detail.contains(needle), "{}", error.detail);
    }

    fn put(node: &mut ember_core::Node, index: usize, value: u64) {
        node.args[index] = value.to_le_bytes().to_vec();
    }

    #[test]
    fn the_official_decode32_producer_chain_is_proven() {
        check(&decode32()).expect("the package's own decode32 chain");
        // A single-row prefill/resume launch is the same chain at batch 1.
        let mut single = decode32();
        for node in &mut single {
            node.grid[0] = 1;
        }
        check(&single).expect("the batch-1 terminal/prefill/resume chain");
    }

    #[test]
    fn a_vocabulary_shard_scan_is_not_a_log_softmax() {
        // The speculative graphs' vocabulary-parallel family scans one rank's
        // 32,320-id shard: 32 tiles. Under a full-vocabulary proof it is
        // refused, never read as a normalised row.
        let mut nodes = decode32();
        nodes[0].grid[2] = 32;
        nodes[2].grid[2] = 32;
        refused(&nodes, "needs 127");
    }

    #[test]
    fn every_address_the_table_depends_on_is_checked() {
        for (node, index, needle) in [
            (3, 9, "completion_logprobs"),
            (3, 10, "logprob_token_ids"),
            (3, 11, "logprob_token_id_counts"),
            (0, 3, "logprob_requested"),
            (1, 5, "live_rows"),
            (2, 1, "completion_records"),
            (3, 5, "row_generations"),
        ] {
            let mut nodes = decode32();
            put(&mut nodes[node], index, 0x1234);
            refused(&nodes, needle);
        }
        let mut nodes = decode32();
        put(&mut nodes[3], 0, LOGITS + 0x100);
        refused(&nodes, "different logits rows");
        let mut nodes = decode32();
        put(&mut nodes[1], 6, LSE);
        refused(&nodes, "_statistics output");
        let mut nodes = decode32();
        put(&mut nodes[3], 7, STATS);
        refused(&nodes, "log-sum-exp");
        let mut nodes = decode32();
        put(&mut nodes[3], 8, LSE);
        refused(&nodes, "_candidates keys");
        // Keys over Lse is chained but aliased: `_finish` reads both.
        let mut nodes = decode32();
        put(&mut nodes[2], 8, LSE);
        put(&mut nodes[3], 8, LSE);
        refused(&nodes, "aliased");
    }

    #[test]
    fn missing_duplicate_and_reordered_kernels_are_refused() {
        let mut nodes = decode32();
        nodes.remove(2);
        refused(&nodes, "no complete");
        let mut nodes = decode32();
        nodes.push(nodes[3].clone());
        refused(&nodes, "more than one _finish");
        let mut nodes = decode32();
        nodes.swap(1, 2);
        refused(&nodes, "out of order");
    }

    #[test]
    fn signatures_and_grids_must_be_the_signed_ones() {
        let mut nodes = decode32();
        nodes[3].args.pop();
        refused(&nodes, "13 args");
        let mut nodes = decode32();
        nodes[3].grid[2] = 127;
        refused(&nodes, "one (batch, width) launch");
        let mut nodes = decode32();
        for node in &mut nodes {
            node.grid[0] = 33;
        }
        refused(&nodes, "32 lanes");
    }

    #[test]
    fn the_catalog_declares_the_producer_only_with_all_four_kernels() {
        let mut rows = catalogs();
        assert!(declared(&rows));
        rows.remove(1);
        // The vocabulary-parallel family alone has no `_normalization`.
        assert!(!declared(&rows));
    }
}
